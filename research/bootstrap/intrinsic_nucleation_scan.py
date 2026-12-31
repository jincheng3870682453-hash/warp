# -*- coding: utf-8 -*-
"""
Endogenous (non-teacher-hand) nucleation scan for pure predictive JEPA.
Decoy stays ON at full power from step 0 to T for EVERY run (win=0 equivalent).
Loss is strictly pure MSE + EMA. No labels, no contrastive, no repulsion, no data cleaning.
Only internal physical knobs of the JEPA algorithm are varied:
  - prediction horizon hor (how far into the future to predict)
  - EMA teacher momentum (teacher inertia / self-distillation damping)
  - temporal context stack (ctx, lag)
"""
import json
from pathlib import Path
import time

import torch

from research.dynamics.mode_gate_phase_transition import PureJEPA, build_gate_world

OUT = Path(__file__).resolve().parents[2] / 'results/first_principles/fp_intrinsic_nucleation_scan.json'


class IntrinsicPureJEPA(PureJEPA):
    """PureJEPA with graph-safe dynamic hor and EMA buffers. Still pure MSE + EMA."""
    def __init__(self, world, ctx=1, lag=4, hor=4, ema=0.99, device='cuda'):
        self.hor_buf = torch.tensor(int(hor), dtype=torch.long, device=device)
        super().__init__(world, ctx=ctx, lag=lag, hor=hor, ema=ema, target_mode='ema', device=device)

    def body(self):
        self.opt.zero_grad(set_to_none=False)
        raw_pos = (self.step_buf * self.bs + self.arange_bs) % 38000
        idx = self.perm_idx[raw_pos]
        x0 = self.get_obs(idx)
        xt = self.get_obs(idx + self.hor_buf)
        with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
            z = self.enc(x0)
            tgt = self.tenc(xt)
            out = self.pred(z)
        loss = torch.nn.functional.mse_loss(out.float(), tgt.float().detach())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(self.opt.param_groups[0]['params']), 2.0, foreach=True)
        self.opt.step()
        with torch.no_grad():
            for pt, pe in zip(self.tenc.parameters(), self.enc.parameters()):
                pt.mul_(self.ema_d).addcmul_(pe, self.ema_om, value=1.0)


@torch.no_grad()
def quick_linm(grp):
    w = grp.world
    N = 2048
    pos = torch.linspace(55000, 62000, N, device='cuda').long()
    Z = grp.enc(grp.get_obs(pos)).float()
    Zc = Z - Z.mean(0, keepdim=True)
    half = N // 2
    A = torch.cat([Zc[:half], torch.ones(half, 1, device='cuda')], 1)
    B = torch.cat([Zc[half:], torch.ones(N - half, 1, device='cuda')], 1)
    reg = torch.eye(33, device='cuda') * 5.0
    reg[-1, -1] = 0.0
    M_y = w['M'][pos]
    oh = torch.nn.functional.one_hot(M_y, 8).float()
    Wm = torch.linalg.solve(A.T @ A + reg, A.T @ (oh[:half] - oh[:half].mean(0)))
    return float(((B @ Wm).argmax(-1) == M_y[half:]).float().mean())


def main():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.benchmark = True

    rows = json.loads(OUT.read_text(encoding='utf-8')) if OUT.exists() else []
    done = {(r['beta'], r['ctx'], r['lag'], r['hor'], round(r['ema'], 5), r['seed']) for r in rows}

    # Build list of (beta, ctx, lag, hor, ema)
    configs = []
    for beta in [0.05, 0.03]:
        # 1) horizon x EMA grid with single-frame context (ctx=1, lag=4)
        for hor in [4, 12, 24, 48, 96]:
            for ema in [0.9, 0.95, 0.99, 0.995]:
                configs.append((beta, 1, 4, hor, ema))
        # extra horizons at baseline ema=0.99 and extra EMAs at hor=4
        for hor in [2, 192]:
            configs.append((beta, 1, 4, hor, 0.99))
        for ema in [0.85, 0.98, 0.999]:
            configs.append((beta, 1, 4, 4, ema))
        # 2) temporal context x horizon with ema=0.99
        for ctx, lag in [(2, 4), (4, 4), (4, 16), (8, 16)]:
            for hor in [24, 48, 96]:
                configs.append((beta, ctx, lag, hor, 0.99))

    print(f'Total settings: {len(configs)} x 4 seeds = {len(configs) * 4} runs', flush=True)

    cache = {}
    T = 4000
    t_start = time.time()
    for idx, (beta, ctx, lag, hor, ema) in enumerate(configs):
        if (beta, ctx, lag) not in cache:
            w = build_gate_world('cuda', beta=beta)
            cache[(beta, ctx, lag)] = IntrinsicPureJEPA(w, ctx=ctx, lag=lag, hor=hor, ema=ema)
        grp = cache[(beta, ctx, lag)]
        grp.hor_buf.fill_(hor)
        grp.ema_d.fill_(ema)
        grp.ema_om.fill_(1.0 - ema)
        grp.name = f'intr_b{beta}_c{ctx}_l{lag}_h{hor}_e{ema}'

        for seed in [0, 1, 2, 3]:
            if (beta, ctx, lag, hor, round(ema, 5), seed) in done:
                continue
            # run with inline ignition trace using graph replay
            torch.manual_seed(seed * 1000 + 31)
            from research.dynamics.action_physics_v2 import EncMLP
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
            trace = {}
            milestones = {50, 100, 200, 400, 800, 1600}
            t0 = time.time()
            for s in range(1, T + 1):
                grp.step_buf.fill_(s)
                grp.g.replay()
                if s in milestones:
                    trace[s] = round(quick_linm(grp), 3)
            torch.cuda.synchronize()
            r = grp.xray(T, seed, time.time() - t0)
            trace[T] = r['lin_M']
            rows.append(dict(beta=beta, ctx=ctx, lag=lag, hor=hor, ema=ema, seed=seed,
                             lin_M=r['lin_M'], km_ari=r['km_ari'], R2_D=r['R2_D'],
                             n_carved=r['n_carved'], erank=r['erank'], sinX=r['sinX'], vel=r['vel'],
                             trace=trace, sec=r['sec']))
            done.add((beta, ctx, lag, hor, round(ema, 5), seed))
            tmp = OUT.with_suffix('.tmp')
            tmp.write_text(json.dumps(rows, indent=2), encoding='utf-8')
            tmp.replace(OUT)

        sub = [x for x in rows if x['beta'] == beta and x['ctx'] == ctx and x['lag'] == lag
               and x['hor'] == hor and abs(x['ema'] - ema) < 1e-6]
        ml = sum(x['lin_M'] for x in sub) / len(sub)
        ma = sum(x['km_ari'] for x in sub) / len(sub)
        ign = sum(1 for x in sub if x['lin_M'] > 0.85) / len(sub)
        el = time.time() - t_start
        flag = ' *** IGNITION ***' if ml > 0.5 else (' * partial' if ml > 0.25 else '')
        print(f'[{idx+1}/{len(configs)}] b={beta} c={ctx} l={lag:2d} hor={hor:3d} ema={ema:<5} -> '
              f'linM={ml:.3f} P(>0.85)={ign:.2f} ARI={ma:.3f} R2D={sum(x["R2_D"] for x in sub)/4:.2f} '
              f'er={sum(x["erank"] for x in sub)/4:.1f} | lms={[round(x["lin_M"],2) for x in sub]} '
              f'({el:.0f}s){flag}', flush=True)


if __name__ == '__main__':
    main()
