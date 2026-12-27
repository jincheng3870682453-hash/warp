"""同一预测器混训匀速、加速视频；保留独立测试与记忆干预。python -m mjepa.evidence 新目录名"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from mjepa.forks import ROOT, SHORT, bank, legacy, metrics
from mjepa.innovation import BATCH, LR, PAIRS, SEEDS, STEPS, TRAIN, digest, fit, load, predict, simulate
from mjepa.train import DEV

TASKS = ('velocity', 'acceleration')
TEST = 90367
ARMS = (('repeat', 'direct'), ('raw', 'direct'), ('delta', 'direct'), ('signed', 'direct'),
        ('signed', 'locked'), ('signed', 'feedback'))


@torch.no_grad()
def forecast(m, frames, mode, route):
    """输入 [N,3,1,64,64] 三张真实图；返回 {步数: [N,128] 未来嵌入}，无动作。"""
    if frames.ndim != 5 or tuple(frames.shape[1:]) != (3, 1, 64, 64):
        raise ValueError('expected [N,3,1,64,64]')
    z = m.encode(frames.flatten(0, 1)).view(len(frames), 3, -1)
    past = list(z.unbind(1))
    if route == 'direct':
        hi = torch.arange(4, device=z.device).expand(len(z), -1)
        return dict(zip(SHORT, predict(m, past, hi, mode, True).unbind(1)))
    return dict(enumerate(simulate(m, past, mode, route), start=1))


@torch.no_grad()
def evaluate(m, z, mode, route):
    past = [z[t].flatten(0, 1) for t in (-2, -1, 0)]
    if route == 'direct':
        hi = torch.arange(4, device=DEV).expand(len(past[0]), -1)
        pred = predict(m, past, hi, mode, True)
        return {str(t): metrics(pred[:, i].view_as(z[t]), z[t]) for i, t in enumerate(SHORT)}
    pred = simulate(m, past, mode, route)
    return {str(t): metrics(pred[t-1].view_as(z[t]), z[t]) for t in (*SHORT, 5)}


@torch.no_grad()
def intervene(m, tests, route):
    # 其余权重固定。去掉较早的变化，或只将系数变为同幅值的非负数。
    original = m.logit_a.clone()
    scores = {}
    try:
        for name, values in [('zero', torch.zeros_like(original)), ('abs', original.abs())]:
            m.logit_a.copy_(values)
            scores[name] = {k: evaluate(m, z, 'signed', route)['4'] for k, z in tests.items()}
            if name == 'zero':
                assert scores[name]['acceleration']['choice'] == 0.5
    finally:
        m.logit_a.copy_(original)
    return scores


def baselines(z):
    diff = z[0] - z[-1]
    curve = diff - (z[-1] - z[-2])
    return {str(t): {'copy': metrics(z[0], z[t]), 'linear': metrics(z[0]+t*diff, z[t]),
                     'quadratic': metrics(z[0]+t*diff+t*(t+1)/2*curve, z[t])}
            for t in (4, 5, 8)}


def main(dest):
    if Path(dest).name != dest or dest in ('', '.', '..'):
        raise ValueError(dest)
    torch.set_num_threads(2)
    out = ROOT / dest
    out.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    tower = legacy(False).requires_grad_(False)
    for dst, src in zip(tower.teacher_enc, (tower.stem, tower.blocks, tower.head)):
        dst.load_state_dict(src.state_dict())
    cfg = dict(tasks=TASKS, n_per_task=TRAIN//2, pairs_per_task=PAIRS, seeds=SEEDS, batch=BATCH,
               steps=STEPS, lr=LR, optimizer='AdamW wd=0.0001 clip=2', loss='MSE at 1,2,4,8',
               history=(-2, -1, 0), horizons=SHORT, test_seeds=[TEST, TEST+1],
               train_seeds=[[43000+2*s, 43001+2*s] for s in SEEDS],
               encoder='frozen legacy memory-off student', vscale=1, bg=0, actions=0, mu=0,
               device=torch.cuda.get_device_name() if DEV == 'cuda' else DEV,
               torch=str(torch.__version__), numpy=np.__version__,
               sources={p.name: digest(p) for p in [*Path(__file__).parent.glob('*.py'), ROOT/'mjepa_失忆对照.pt']})
    test = {task: bank(tower, PAIRS, TEST+i, (-2,-1,0,*SHORT,5), task, True) for i,task in enumerate(TASKS)}
    report = {'config': cfg, 'baselines': {k: baselines(z) for k,z in test.items()}, 'runs': []}
    for seed in SEEDS:
        parts = [bank(tower, TRAIN//2, 43000+2*seed+i, (-2,-1,0,*SHORT), task)
                 for i,task in enumerate(TASKS)]
        train = {t: torch.cat([p[t] for p in parts]) for t in parts[0]}
        for mode, route in ARMS:
            m = fit(tower, train, SHORT, mode, True, seed, route)
            result = {k: evaluate(m, z, mode, route) for k,z in test.items()}
            row = dict(seed=seed, mode=mode, route=route, scores=result)
            if mode == 'signed':
                g = (4*m.logit_a.detach()).tanh()
                row['gain'] = dict(mean=float(g.mean()), negative=int((g<0).sum()), count=g.numel())
                row['ablate'] = intervene(m, test, route)
                if route != 'direct':
                    other = 'locked' if route == 'feedback' else 'feedback'
                    row['swap_route'] = {k: evaluate(m, z, mode, other) for k,z in test.items()}
            if seed == 0 or mode == 'signed':
                path = out / f'{mode}_{route}_s{seed}.pt'
                torch.save(dict(model=m.state_dict(), seed=seed, mode=mode, route=route,
                                horizons=SHORT, skip=True, config=cfg), path)
                restored, _, kind, _ = load(path)
                assert all(evaluate(restored, z, kind, route) == result[k] for k,z in test.items())
                row.update(checkpoint=path.name, sha256=digest(path))
            report['runs'].append(row)
            report['elapsed_s'] = round(time.perf_counter()-start, 2)
            report['peak_allocated_MiB'] = round(torch.cuda.max_memory_allocated()/2**20, 1) if DEV == 'cuda' else None
            (out/'scores.json').write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
            print(seed, mode, route, 'h4 choice, skill:',
                  [(round(r['4']['choice'],4), round(r['4']['delta_skill'],4)) for r in result.values()],
                  row.get('gain'), report['elapsed_s'], flush=True)


if __name__ == '__main__':
    main(sys.argv[1])
