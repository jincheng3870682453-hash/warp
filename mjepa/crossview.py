"""交叉背景视图的 JEPA 训练，接 research/bg_invariant_jepa.py 的思路并进主流水线。
同一段轨迹渲染两个视图：球完全相同，纹理独立。上下文看 A、目标看 B，再反过来；预测误差按目标各维的批内标准差归一化，
模型就不能靠缩小潜变量躲开预测不了的背景（普通交叉视图训练会这样塌掉）。损失仍然只有嵌入 MSE，没有位置标签。

但归一化之后账要另算：有信息的解要付跨视图里预测不了的那部分（约 0.4），全体输出常数的塌缩解只付方差罚项
（权重 0.1 时是 0.01）。crossview_v1/v2 就是这么塌到嵌入标准差 0.001 的。所以交叉模式下方差罚项权重取 VARW，
让塌缩比有信息更贵；cross_mix 则用同视图的未归一化 MSE 做锚（same 自己不塌，平衡点在 std≈0.1）。
python -m mjepa.crossview 新目录名 [same,cross_norm,cross_amp,cross_mix]"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from mjepa.bgfit import static
from mjepa.core import MJEPA
from mjepa.evidence import TASKS
from mjepa.forks import ROOT, SHORT, frames
from mjepa.innovation import SEEDS, STEPS, TRAIN, digest, predict
from mjepa.scratch import BATCH
from mjepa.train import DEV
from mjepa.world import World

TIMES = (-2, -1, 0, *SHORT)
BG, FRESH, AMP = .25, .05, .3  # 纹理幅度；测试用 0 和 0.15。cross_amp 的幅度在 0 到 AMP 之间抽，0 就是干净画面
EPS, VARW = 1e-4, 10.  # 归一化下限；交叉模式（mix 除外）方差罚项的权重
MODES = ('same', 'cross_norm', 'cross_amp', 'cross_mix')


def texture(rng, n):
    t = rng.normal(0, 1, (n, 8, 8)).astype(np.float32)
    return (t - t.mean(axis=(1, 2), keepdims=True)) / t.std(axis=(1, 2), keepdims=True)


class Twin(World):
    """孪生世界：状态和球的随机流与原世界逐个数对齐（reset 抽的顺序和个数都一样），纹理另走一条随机流，不带每帧新噪声。"""

    def __init__(self, world, rng):
        super().__init__(world.mu, world.g, world.e, world.bg_persist, 0., world.seed, world.vscale)
        self.rng.bit_generator.state = world.rng.bit_generator.state
        self.tex = rng

    def reset(self, batch):
        super().reset(batch)
        self.bg = texture(self.tex, batch)
        return self


def training_views(seed, mode):
    """世界种子与 scratch.training_frames 相同（43000+2·seed+i），只是带了纹理。
    第二个视图是同一段轨迹的孪生世界：换一张纹理、不带每帧新噪声（测试条件就是不带）。"""
    oa = torch.empty(TRAIN, 7, 1, 64, 64, device=DEV)
    ob = None if mode == 'same' else torch.empty_like(oa)
    rng = np.random.default_rng(777000 + seed)
    for i, task in enumerate(TASKS):
        world = World(mu=0, e=1, bg_persist=BG, bg_fresh=FRESH, vscale=1, seed=43000 + 2 * seed + i)
        for j in range(0, TRAIN // 2, 256):
            start = i * TRAIN // 2 + j
            views = [world]
            if ob is not None:
                views.append(Twin(world, rng))  # 每块重新对齐随机流：A 的每帧新噪声会多消耗随机数
            if mode == 'cross_amp':
                for w in views:  # 每块轨迹、每个视图各抽一个纹理幅度
                    w.bg_persist = rng.uniform(0, AMP)
            for t, imgs in enumerate(zip(*(frames(w, 256, TIMES, task) for w in views))):
                oa[start:start + 256, t] = imgs[0].to(DEV)
                if ob is not None:
                    ob[start:start + 256, t] = imgs[1].to(DEV)
    return oa, ob


def train(oa, ob, seed, mode):
    torch.manual_seed(seed)
    m = MJEPA(n_hor=4).to(DEV)
    m.idm.requires_grad_(False)
    params = [p for p in m.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=.001, weight_decay=1e-4)
    ids = torch.randint(TRAIN, (STEPS, BATCH), device=DEV,
                        generator=torch.Generator(device=DEV).manual_seed(51000 + seed))
    hi = torch.arange(4, device=DEV).expand(BATCH, -1)
    for idx in ids:
        past, target = [], []
        for view in (oa, ob) if ob is not None else (oa,):
            past.append(m.encode(view[idx, :3].flatten(0, 1)).view(BATCH, 3, -1))
            target.append(m.target_encode(view[idx, 3:].flatten(0, 1)).view(BATCH, 4, -1))
        loss, varw = 0., .1 if mode in ('same', 'cross_mix') else VARW
        for i, (p, t) in enumerate(zip(past, target)):
            out = predict(m, p.unbind(1), hi, 'signed', True)
            y = target[1 - i] if len(past) == 2 else t  # 交叉：目标来自另一个视图
            err = out - y
            if len(past) == 2:
                err = err / y.std(0).clamp_min(EPS)
            loss = loss + err.square().mean()
            if mode == 'cross_mix':  # 锚：同视图的未归一化 MSE
                loss = loss + (out - t).square().mean()
            loss = loss + varw * torch.relu(.1 - p[:, -1].std(0)).mean()
        loss = loss / len(past)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 2.)
        opt.step()
        m.ema_update(.99)
    assert torch.isfinite(loss)
    return m.eval()


@torch.no_grad()
def scale(m):
    """干净静态图上嵌入各维标准差的均值。塌缩的直接指标：对照在 0.1 上下，塌掉是 0.001。"""
    raw, _ = static(0., 2048, 834400)
    return dict(student=float(m.encode(raw).std(0).mean()), teacher=float(m.target_encode(raw).std(0).mean()))


def main(dest, modes=MODES):
    if not dest or Path(dest).name != dest or dest in ('', '.', '..'):
        raise ValueError(dest)
    torch.set_num_threads(2)
    root = ROOT / dest
    root.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    cfg = dict(bg=BG, fresh=FRESH, amp=AMP, norm_eps=EPS, var_weight_cross=VARW, steps=STEPS, batch=BATCH, train=TRAIN,
               seeds=SEEDS, horizons=SHORT, mode='signed', skip=True, mu=0, actions=0,
               optimizer='AdamW lr=.001 wd=.0001 clip=2', ema=.99,
               loss='same: MSE + 0.1*relu(.1-std); cross_norm/cross_amp: both directions, error / target std(0) per dim, '
                    f'variance weight {VARW}; cross_mix: cross_norm + same-view unnormalized MSE anchor, variance weight 0.1',
               device=torch.cuda.get_device_name() if DEV == 'cuda' else DEV, torch=str(torch.__version__),
               sources={p.name: digest(p) for p in Path(__file__).parent.glob('*.py')})
    for mode in modes:
        out = root / mode
        out.mkdir()
        report = {'config': dict(cfg, view=mode), 'runs': []}
        for seed in SEEDS:
            oa, ob = training_views(seed, mode)
            m = train(oa, ob, seed, mode)
            del oa, ob
            path = out / f'signed_s{seed}.pt'
            torch.save(dict(model=m.state_dict(), seed=seed, mode='signed', skip=True, horizons=SHORT, view=mode), path)
            z_std = scale(m)
            report['runs'].append(dict(seed=seed, checkpoint=path.name, sha256=digest(path), zstd=z_std))
            report['elapsed_s'] = round(time.perf_counter() - start, 2)
            (out / 'scores.json').write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
            print(f'== {mode} seed {seed}  {report["elapsed_s"]}s  zstd={z_std}', flush=True)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2].split(',') if len(sys.argv) > 2 else MODES)
