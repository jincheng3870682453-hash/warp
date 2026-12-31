# -*- coding: utf-8 -*-
"""
Follow-up: ultra-slow EMA teacher inertia enables endogenous ignition with decoy ON 100% of the time.
Pure MSE + EMA only. Tracks both linM and KMeans ARI over long horizons (16k / 32k steps).
"""
import json
from pathlib import Path
import time

import torch
import torch.nn.functional as F
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score

from research.dynamics.mode_gate_phase_transition import build_gate_world
from research.dynamics.action_physics_v2 import EncMLP
from research.bootstrap.intrinsic_nucleation_scan import IntrinsicPureJEPA

OUT = Path(__file__).resolve().parents[2] / 'results/first_principles/fp_slow_teacher_followup.json'


@torch.no_grad()
def probe(grp, n=2048):
    w = grp.world
    pos = torch.linspace(55000, 62000, n, device='cuda').long()
    Z = grp.enc(grp.get_obs(pos)).float()
    Zc = Z - Z.mean(0, keepdim=True)
    half = n // 2
    A = torch.cat([Zc[:half], torch.ones(half, 1, device='cuda')], 1)
    B = torch.cat([Zc[half:], torch.ones(n - half, 1, device='cuda')], 1)
    reg = torch.eye(33, device='cuda') * 5.0
    reg[-1, -1] = 0.0
    M_y = w['M'][pos]
    oh = F.one_hot(M_y, 8).float()
    Wm = torch.linalg.solve(A.T @ A + reg, A.T @ (oh[:half] - oh[:half].mean(0)))
    linM = float(((B @ Wm).argmax(-1) == M_y[half:]).float().mean())
    km = KMeans(n_clusters=8, n_init=4, random_state=0).fit_predict(Zc.cpu().numpy())
    ari = float(adjusted_rand_score(M_y.cpu().numpy(), km))
    return round(linM, 3), round(ari, 3)


def run_traced(grp, T, seed):
    ctx = grp.ctx
    torch.manual_seed(seed * 1000 + 31)
    grp.enc.load_state_dict(EncMLP(x_dim=128 * ctx).to(grp.device).state_dict())
    grp.tenc.load_state_dict(grp.enc.state_dict())
    torch.manual_seed(seed * 1000 + 531)
    for m in grp.pred.modules():
        if isinstance(m, torch.nn.Linear):
            m.reset_parameters()
    for st in grp.opt.state.values():
        for k, v in st.items():
            if torch.is_tensor(v):
                v.zero_()
    grp.enc.train(); grp.pred.train()
    milestones = sorted(set(list(range(500, 4001, 500)) + [6000, 8000, 10000, 12000, 16000, 20000, 24000, 32000]))
    milestones = [m for m in milestones if m <= T]
    trace = {}
    t0 = time.time()
    for s in range(1, T + 1):
        grp.step_buf.fill_(s)
        grp.g.replay()
        if s in milestones:
            trace[s] = probe(grp)
    torch.cuda.synchronize()
    r = grp.xray(T, seed, time.time() - t0)
    trace[T] = (r['lin_M'], r['km_ari'])
    return r, trace


def main():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    rows = json.loads(OUT.read_text(encoding='utf-8')) if OUT.exists() else []
    done = {(r['beta'], r['hor'], round(r['ema'], 6), r['T'], r['seed']) for r in rows}

    configs = []
    # A: fine EMA at beta=0.05, T=16000
    for ema in [0.999, 0.9993, 0.9995, 0.9997, 0.99985, 0.9999]:
        configs.append((0.05, 4, ema, 16000))
    # B: cross beta at two best slow EMAs, T=16000
    for beta in [0.02, 0.03, 0.07, 0.1]:
        for ema in [0.999, 0.9995]:
            configs.append((beta, 4, ema, 16000))
    # C: ultra-long T=32000 at beta=0.05 (2 seeds via expansion), plus beta=0.03/0.1 long runs
    for ema in [0.999, 0.9995, 0.9997]:
        configs.append((0.05, 4, ema, 32000))
    for beta in [0.03, 0.1]:
        configs.append((beta, 4, 0.9997, 32000))
    # D: does slow EMA also rescue even at moderate horizon hor=24?
    for hor in [12, 24]:
        configs.append((0.05, hor, 0.9995, 16000))

    # expand into seed jobs
    jobs = []
    for cfg in configs:
        beta, hor, ema, T = cfg
        seeds = [0, 1] if T == 32000 else [0, 1, 2, 3]
        for s in seeds:
            jobs.append((beta, hor, ema, T, s))

    print(f'{len(jobs)} individual runs scheduled', flush=True)
    cache = {}
    t0 = time.time()
    for i, (beta, hor, ema, T, seed) in enumerate(jobs):
        key = (round(ema, 6), beta, T, seed)
        if key in done:
            continue
        if (beta, 1, 4) not in cache:
            w = build_gate_world('cuda', beta=beta)
            cache[(beta, 1, 4)] = IntrinsicPureJEPA(w, ctx=1, lag=4, hor=hor, ema=ema)
        grp = cache[(beta, 1, 4)]
        grp.hor_buf.fill_(hor)
        grp.ema_d.fill_(ema)
        grp.ema_om.fill_(1.0 - ema)
        grp.name = f'slow_b{beta}_h{hor}_e{ema}'
        r, trace = run_traced(grp, T, seed)
        rows.append(dict(beta=beta, hor=hor, ema=ema, T=T, seed=seed,
                         lin_M=r['lin_M'], km_ari=r['km_ari'], R2_D=r['R2_D'],
                         erank=r['erank'], sinX=r['sinX'], trace=trace, sec=r['sec']))
        done.add(key)
        tmp = OUT.with_suffix('.tmp')
        tmp.write_text(json.dumps(rows, indent=2), encoding='utf-8')
        tmp.replace(OUT)
        tstr = ' '.join(f'{k}:{v[0]:.2f}/{v[1]:.2f}' for k, v in trace.items() if k in (500, 2000, 4000, 8000, 12000, 16000, 24000, 32000) or k == T)
        el = time.time() - t0
        print(f'[{i+1}/{len(jobs)}] b={beta} hor={hor} ema={ema} T={T} s={seed} -> '
              f'linM={r["lin_M"]:.3f} ARI={r["km_ari"]:.3f} R2D={r["R2_D"]:.3f} er={r["erank"]:.1f} '
              f'| (linM/ARI) {tstr} | {el:.0f}s', flush=True)


if __name__ == '__main__':
    main()
