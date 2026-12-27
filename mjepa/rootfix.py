"""根问题修复：钥匙拼上三帧原始嵌入（线性跳连）+ 训练数据带背景。python -m mjepa.rootfix 新目录名"""
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from mjepa.core import MJEPA
from mjepa.forks import ROOT, SHORT, bank, frames, metrics
from mjepa.innovation import SEEDS, STEPS, TRAIN, digest, predict
from mjepa.refit import TASKS, TEST, readouts, stress
from mjepa.scratch import BATCH
from mjepa.train import DEV
from mjepa.transfer import center, ridge
from mjepa.world import World

BG, FRESH = .25, .05  # 训练背景；测试用 0 和 0.15，都不是训练值
STRESS = ((0, 0), (0, .15), (.08, 0), (.08, .15))


class SkipMJEPA(MJEPA):
    """状态多带前两帧原始嵌入，钥匙直接拼上三帧原始嵌入：预测不必绕道 phi。"""

    def __init__(self, n_hor=4):
        super().__init__(n_hor=n_hor)
        width = 3 * self.dz + self.dkey
        self.S0 = nn.Parameter(torch.randn(self.dz, width) * width ** -0.5)

    def observe(self, past, mode):
        return torch.cat([super().observe(past, mode), past[0], past[1]], -1)

    def predict_from_key(self, k):
        # 错题本全程不写入（Fmem 全 0），只走 S0；宽钥匙与固定 512 宽的 Pkey 形状不匹配。
        return k @ self.S0.t()

    def key(self, s, act, h):
        if s.shape[-1] != 4 * self.dz:
            raise ValueError('需要 observe() 产生的状态')
        now, mem = s[..., :self.dz], s[..., self.dz:2 * self.dz]
        raw = torch.cat([s[..., 2 * self.dz:], now], -1)
        a1h = F.one_hot(act, self.n_act).to(s.dtype)
        h1h = F.one_hot(h, self.n_hor).to(s.dtype)
        return torch.cat([raw, F.relu(self.phi(torch.cat([now, mem, a1h, h1h], -1)))], -1)


def training_frames(seed):
    images = torch.empty(TRAIN, 7, 1, 64, 64, device=DEV)
    for i, task in enumerate(TASKS):
        world = World(mu=0, e=1, bg_persist=BG, bg_fresh=FRESH, vscale=1, seed=43000 + 2 * seed + i)
        for j in range(0, TRAIN // 2, 256):
            start = i * TRAIN // 2 + j
            images[start:start + 256] = torch.stack(list(frames(world, 256, (-2, -1, 0, *SHORT), task)), 1)
    return images


def train(images, seed):
    torch.manual_seed(seed)
    m = SkipMJEPA().to(DEV)
    m.idm.requires_grad_(False)
    params = [p for p in m.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=.001, weight_decay=1e-4)
    ids = torch.randint(TRAIN, (STEPS, BATCH), device=DEV,
                        generator=torch.Generator(device=DEV).manual_seed(51000 + seed))
    hi = torch.arange(4, device=DEV).expand(BATCH, -1)
    for idx in ids:
        batch = images[idx]
        past = m.encode(batch[:, :3].flatten(0, 1)).view(BATCH, 3, -1)
        target = m.target_encode(batch[:, 3:].flatten(0, 1)).view(BATCH, 4, -1)
        pred = predict(m, past.unbind(1), hi, 'signed', True)
        loss = (pred - target).square().mean() + .1 * torch.relu(.1 - past[:, -1].std(0)).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 2.)
        opt.step()
        m.ema_update(.99)
    assert torch.isfinite(loss)
    return m.eval()


@torch.no_grad()
def holdout(m, linear, read, task, seed, one_ball):
    """与 refit.evaluate 同一套数据和读出协议，只把预测换成模型自身的前向。"""
    w = World(seed=seed, mu=0, e=1, bg_persist=0, bg_fresh=0, vscale=1)
    blocks = []
    for _ in range(4):
        seq = frames(w, 256, (-2, -1, 0, *SHORT), task, True, one_ball)
        a, b, c = [next(seq).to(DEV) for _ in range(3)]
        past = [m.encode(x) for x in (a, b, c)]
        current = m.target_encode(c)
        target, truth = [], []
        for img in seq:
            target.append(m.target_encode(img.to(DEV)))
            truth.append(center(w))
        blocks.append([*past, current, torch.stack(target, 1), torch.stack(truth, 1)])
    a, b, c, now, target, xy = [torch.cat([v.unflatten(0, (2, 256)) for v in vs], 1).flatten(0, 1)
                                for vs in zip(*blocks)]
    hi = torch.arange(len(SHORT), device=DEV).expand(len(a), -1)
    preds = {'model': predict(m, [a, b, c], hi, 'signed', True),
             'three_frame': linear(torch.cat([a, b, c], 1)).view_as(target),
             'copy': now[:, None].expand_as(target), 'real': target}
    out = {}
    for i, t in enumerate(SHORT):
        row = {}
        for name, p in preds.items():
            r = metrics(p[:, i].view(2, -1, m.dz), target[:, i].view(2, -1, m.dz))
            r['px'] = float((read(p[:, i]) - xy[:, i]).square().mean().sqrt())
            row[name] = r
        assert row['copy']['choice'] == .5
        out[str(t)] = row
    return out


def main(dest):
    if not dest or Path(dest).name != dest or dest in ('.', '..'):
        raise ValueError(dest)
    torch.set_num_threads(2)
    out = ROOT / dest
    out.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    report = {'config': dict(train_bg=BG, train_fresh=FRESH, stress=STRESS, seeds=SEEDS, steps=STEPS,
                             batch=BATCH, train=TRAIN, test_seeds=list(range(TEST, TEST + 4)),
                             key='raw three embeddings + relu(phi)', mode='signed', skip=True,
                             device=torch.cuda.get_device_name() if DEV == 'cuda' else DEV), 'runs': []}
    for seed in SEEDS:
        images = training_frames(seed)
        m = train(images, seed)
        del images
        parts = [bank(m, TRAIN // 2, 43000 + 2 * seed + i, (-2, -1, 0, *SHORT), task, teacher=True, bg=BG)
                 for i, task in enumerate(TASKS)]
        z = {t: torch.cat([p[t] for p in parts]) for t in parts[0]}
        linear = ridge(torch.cat([z[t] for t in (-2, -1, 0)], 1), torch.stack([z[t] for t in SHORT], 1).flatten(1))
        readers = readouts(m)
        tests = {task + suffix: holdout(m, linear, readers[0], task, TEST + 2 * i + j, bool(j))
                 for i, task in enumerate(TASKS) for j, suffix in enumerate(('', '_one'))}
        textured = readouts(m, .15)[0]
        transfer = {f'mu={mu},bg={bg}': stress(m, m, (None, None, linear, None, None), readers[0],
                                               textured if bg else readers[0], mu, bg)
                    for mu, bg in STRESS}
        path = out / f'signed_s{seed}.pt'
        torch.save({'model': m.state_dict(), 'seed': seed, 'horizons': SHORT, 'mode': 'signed', 'skip': True}, path)
        fresh = SkipMJEPA().to(DEV)
        fresh.load_state_dict(torch.load(path, map_location='cpu', weights_only=True)['model'])
        fresh.eval()
        assert all(torch.equal(a, b) for a, b in zip(m.state_dict().values(), fresh.state_dict().values()))
        report['runs'].append({'seed': seed, 'tests': tests, 'transfer': transfer,
                               'checkpoint': path.name, 'sha256': digest(path)})
        report['elapsed_s'] = round(time.perf_counter() - start, 2)
        (out / 'scores.json').write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
        print(f'== seed {seed}  {report["elapsed_s"]}s', flush=True)
        for task, rows in tests.items():
            print('  ', task, ' | '.join(
                f"h{h} model={rows[h]['model']['px']:.3f} lin3={rows[h]['three_frame']['px']:.3f} "
                f"copy={rows[h]['copy']['px']:.3f} real={rows[h]['real']['px']:.3f}" for h in ('1', '2', '4', '8')),
                flush=True)
        for env, rows in transfer.items():
            print(f'   {env}: model={rows["original"]["matched_px"]:.3f} lin3={rows["three_frame"]["matched_px"]:.3f} '
                  f'copy={rows["copy"]["matched_px"]:.3f} real={rows["real"]["matched_px"]:.3f}', flush=True)


if __name__ == '__main__':
    main(sys.argv[1])
