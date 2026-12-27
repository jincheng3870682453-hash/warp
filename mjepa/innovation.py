"""冻结同一个无历史图像塔，检验历史、预测跨度、差分记忆和预测残差。
运行：python -m mjepa.innovation <全新输出目录名> [velocity|acceleration]
"""
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from mjepa.core import MJEPA
from mjepa.forks import ROOT, SHORT, TEST_SEED, TIMES, bank, legacy, metrics, old_exam
from mjepa.train import DEV, HORIZONS

STEPS, BATCH, TRAIN, PAIRS, LR = 600, 128, 16384, 2048, 0.001
SEEDS = (0, 1, 2)
# 先固定组合，所有组相同四个预测槽、初始化、抽样顺序、训练步数和每步损失项数。
ARMS = [('repeat', False), ('raw', False), ('delta', False), ('raw', True), ('delta', True)]


def predict(m, past, hi, mode, skip):
    s = m.observe(past, mode)
    if hi.ndim == 2:
        s = s[:, None].expand(-1, hi.size(1), -1)
    p = m.predict(s, torch.zeros_like(hi), hi)
    return p + s[..., :m.dz] if skip else p


def simulate(m, past, mode, route, steps=8):
    """闭眼时，locked 只推进预测帧，feedback 则把想象当新证据重新估计变化。"""
    if route not in ('locked', 'feedback'):
        raise ValueError(route)
    z = past[-1]
    zero = torch.zeros(len(z), dtype=torch.long, device=z.device)
    s = m.observe(past, mode)
    future = []
    for i in range(steps):
        if i:
            s = torch.cat([z, s[:, m.dz:]], -1) if route == 'locked' else m.observe(past, mode)
        z = z + m.predict(s, zero, zero)
        past = [past[1], past[2], z]
        future.append(z)
    return future


def fit(tower, z, horizons, mode, skip, seed, route='direct'):
    torch.manual_seed(seed)
    m = MJEPA(n_hor=len(horizons)).to(DEV)
    # 只训练记忆与预测器。目标和输入从同一张冻结塔取，防止不同组改变自己的评分尺度。
    for field in ('stem', 'blocks', 'head', 'teacher_enc'):
        setattr(m, field, getattr(tower, field))
    m.idm.requires_grad_(False)
    params = [p for p in m.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=1e-4)
    ids = torch.randint(len(z[0]), (STEPS, BATCH), device=DEV,
                        generator=torch.Generator(device=DEV).manual_seed(51000 + seed))
    hi = torch.arange(4, device=DEV).expand(BATCH, -1)
    target = torch.stack([z[t] for t in horizons], 1)
    for idx in ids:
        past = [z[t][idx] for t in (-2, -1, 0)]
        if route == 'direct':
            output = predict(m, past, hi, mode, skip)
        else:
            assert skip and horizons == SHORT
            rollout = simulate(m, past, mode, route)
            output = torch.stack([rollout[t - 1] for t in horizons], 1)
        loss = (output - target[idx]).square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 2.)
        opt.step()
    assert torch.isfinite(loss)
    return m.eval()


@torch.no_grad()
def exam(m, z, horizons, mode, skip, roll=0):
    past = [z[t].flatten(0, 1) for t in (-2, -1, 0)]
    hi = torch.full((len(past[0]),), horizons.index(1 if roll else 4), device=DEV, dtype=torch.long)
    for _ in range(roll or 1):
        p = predict(m, past, hi, mode, skip)
        past = [past[1], past[2], p]
    target = z[roll or 4]
    out = metrics(p.view_as(target), target)
    if mode == 'repeat':
        assert out['choice'] == out['match'] == .5 and out['delta_skill'] == 0
    return out


def load(path):
    data = torch.load(path, map_location='cpu', weights_only=True)
    model = MJEPA(n_hor=len(data['horizons']))
    model.load_state_dict(data['model'])
    return model.eval().to(DEV), data['horizons'], data['mode'], data['skip']


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(dest, task='velocity'):
    if Path(dest).name != dest or dest in ('', '.', '..') or task not in ('velocity', 'acceleration'):
        raise ValueError('expected new directory name and velocity or acceleration')
    torch.set_num_threads(2)
    out = ROOT / dest
    out.mkdir(exist_ok=False, parents=True)
    start = time.perf_counter()
    tower = legacy(False).requires_grad_(False)
    # 使用学生单帧塔同时定义训练与评判空间，不沿用老模型的预测头和记忆。
    for dst, src in zip(tower.teacher_enc, (tower.stem, tower.blocks, tower.head)):
        dst.load_state_dict(src.state_dict())
    meta = dict(task=task, train=TRAIN, pairs=PAIRS, test_seed=TEST_SEED, seeds=SEEDS,
                steps=STEPS, batch=BATCH, lr=LR, times=TIMES, train_seeds=[21000+s for s in SEEDS],
                history=[-2, -1, 0], input='frozen single-frame student (memory off)',
                physics='analytic, zero action, elastic walls, no friction/noise',
                optimizer='AdamW wd=1e-4 clip=2', loss='joint four-horizon MSE',
                device=torch.cuda.get_device_name() if DEV == 'cuda' else DEV,
                torch=str(torch.__version__), numpy=np.__version__,
                files={p.name: digest(p) for p in [*Path(__file__).parent.glob('*.py'),
                                                   *ROOT.glob('mjepa_*.pt')]})
    test = bank(tower, PAIRS, TEST_SEED, (-2, -1, 0, 4, 5), task, paired=True)
    report = {'config': meta, 'copy': metrics(test[0], test[4]),
              'linear': metrics(test[0] + 4 * (test[0] - test[-1]), test[4]), 'runs': []}
    if task == 'velocity':
        report['legacy'] = {name: old_exam(on, PAIRS) for name, on in [('off', False), ('on', True)]}
    for seed in SEEDS:
        train = bank(tower, TRAIN, 21000 + seed, task=task)
        print(f'{task} seed={seed} bank ready {time.perf_counter()-start:.1f}s', flush=True)
        for horizons in (SHORT, HORIZONS):
            for mode, skip in ARMS:
                m = fit(tower, train, horizons, mode, skip, seed)
                row = dict(seed=seed, horizons=horizons, mode=mode, skip=skip,
                           h4=exam(m, test, horizons, mode, skip),
                           roll5=exam(m, test, horizons, mode, skip, 5))
                if seed == 0 and horizons == SHORT:
                    path = out / f'{mode}_{int(skip)}.pt'
                    torch.save(dict(model=m.state_dict(), seed=seed, task=task, horizons=horizons,
                                    mode=mode, skip=skip, config=meta), path)
                    restored, hz, kind, residual = load(path)
                    assert exam(restored, test, hz, kind, residual) == row['h4']
                    row.update(checkpoint=path.name, sha256=digest(path))
                report['runs'].append(row)
                report['elapsed_s'] = round(time.perf_counter() - start, 2)
                report['peak_allocated_MiB'] = round(torch.cuda.max_memory_allocated()/2**20, 1) if DEV == 'cuda' else None
                (out / 'scores.json').write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
                d, r = row['h4'], row['roll5']
                print(f"{seed} h{max(horizons)} {mode} skip={int(skip)}  choice={d['choice']:.3f} "
                      f"delta={d['delta_skill']:.3f} mse={d['mse']:.6f} roll5_delta={r['delta_skill']:.3f} "
                      f"{report['elapsed_s']}s", flush=True)


if __name__ == '__main__':
    main(*sys.argv[1:])
