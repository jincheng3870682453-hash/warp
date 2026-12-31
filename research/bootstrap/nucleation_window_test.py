# -*- coding: utf-8 -*-
"""
Causal falsification test of the 'spark extinction in the first 200 steps' hypothesis.
Pure MSE + EMA loss is NEVER modified. Zero labels, zero contrastive pairs, zero repulsion.
Only the ENVIRONMENT hides the loud decoy for the first W steps (clean birth window), then
returns the full decoy for the remaining 4000 - W steps. We test whether discrete hidden
modes crystallize spontaneously and SURVIVE after the decoy returns (remanence check).
"""
import json
import time
from pathlib import Path

import torch
import torch.nn as nn

from research.dynamics.mode_gate_phase_transition import build_gate_world, PureJEPA

import os
OUT_JSON = Path(os.environ.get('JEPA_RESULTS_DIR', str(Path(__file__).resolve().parents[2] / 'results' / 'first_principles'))) / 'fp_nucleation_window.json'


class WindowPureJEPA(PureJEPA):
    def __init__(self, world, win_steps, ctx=1, lag=4, hor=4, ema=0.99, device='cuda'):
        self.win_val = int(win_steps)
        self.device = torch.device(device)
        self.win_buf = torch.full((), self.win_val, dtype=torch.long, device=self.device)
        super().__init__(world, ctx=ctx, lag=lag, hor=hor, ema=ema, device=device)

    def frame(self, t_idx):
        w = self.world
        clean = w['base_x_nodecoy'][t_idx] + w['eps'][t_idx] + w['spikes'][t_idx]
        full = w['base_x'][t_idx] + w['eps'][t_idx] + w['spikes'][t_idx]
        in_win = (self.step_buf < self.win_buf)
        return torch.where(in_win, clean, full)

    @torch.no_grad()
    def eval_at(self):
        w = self.world
        self.enc.eval()
        N = 4096
        pos = torch.linspace(55000, 62000, N, device=self.device).long()
        half = N // 2
        xin = torch.cat([self.frame(pos + off) for off in self.ctx_offsets], dim=-1)
        # always evaluate on the FULL world (with decoy) for honest probe
        xin = torch.cat([w['base_x'][pos + off] + w['eps'][pos + off] + w['spikes'][pos + off]
                         for off in self.ctx_offsets], dim=-1)
        Z = self.enc(xin).float()
        Zc = Z - Z[:half].mean(0, keepdim=True)
        A = torch.cat([Zc[:half], torch.ones(half, 1, device=self.device)], 1)
        B = torch.cat([Zc[half:], torch.ones(N - half, 1, device=self.device)], 1)
        reg = 5.0 * torch.eye(33, device=self.device); reg[-1, -1] = 0.0
        M_y = w['M'][pos]
        oh = torch.nn.functional.one_hot(M_y, 8).float()
        Wm = torch.linalg.solve(A.T @ A + reg, A.T @ (oh[:half] - oh[:half].mean(0)))
        pm = (B @ Wm).argmax(-1)
        lin_M = float((pm == M_y[half:]).float().mean())

        def r2(Y):
            ym = Y[:half].mean(0)
            W = torch.linalg.solve(A.T @ A + reg, A.T @ (Y[:half] - ym))
            p = B @ W + ym
            return float((1 - (Y[half:] - p).pow(2).mean(0) / Y[half:].var(0).clamp_min(1e-8)).mean())

        r2_D = r2(w['D'][pos])
        r2_vel = r2(w['V'][pos])
        self.enc.train()
        return round(lin_M, 4), round(r2_D, 4), round(r2_vel, 4)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--smoke', action='store_true')
    args = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.benchmark = True

    rows = json.loads(OUT_JSON.read_text(encoding='utf-8')) if (OUT_JSON.exists() and not args.smoke) else []
    done = {(r['name'], r['seed']) for r in rows}

    betas = [0.02, 0.05, 0.1] if not args.smoke else [0.02]
    wins = [0, 200, 500, 1000, 4000] if not args.smoke else [500]
    seeds = [0, 1, 2, 3] if not args.smoke else [0]

    for beta in betas:
        w = build_gate_world('cuda', beta=beta)
        assert 'base_x_nodecoy' in w
        for win in wins:
            name = f'b{beta}_win{win}'
            grp = WindowPureJEPA(w, win_steps=win, ctx=1, lag=4, hor=4, ema=0.99)
            grp.name = name
            for seed in seeds:
                if (name, seed) in done:
                    continue
                # manual reset identical to PureJEPA.run_job, with trajectory snapshots
                torch.manual_seed(seed * 1000 + 31)
                from research.dynamics.mode_gate_phase_transition import EncMLP
                grp.enc.load_state_dict(EncMLP(x_dim=128 * grp.ctx).to(grp.device).state_dict())
                grp.tenc.load_state_dict(grp.enc.state_dict())
                torch.manual_seed(seed * 1000 + 531)
                for m in grp.pred.modules():
                    if isinstance(m, nn.Linear):
                        m.reset_parameters()
                for st in grp.opt.state.values():
                    for k, v in st.items():
                        if torch.is_tensor(v):
                            v.zero_()
                grp.enc.train(); grp.pred.train()

                t0 = time.time()
                total = 300 if args.smoke else 4000
                milestones = sorted(set([min(win, total), min(win + 500, total), total])) if win not in (0, total) else [total]
                traj = {}
                cur = 0
                for mstep in milestones:
                    for s in range(cur, mstep):
                        grp.step_buf.fill_(s)
                        grp.g.replay()
                    torch.cuda.synchronize()
                    cur = mstep
                    traj[str(mstep)] = grp.eval_at()
                sec = round(time.time() - t0, 2)
                fin = traj[str(total)]
                # full xray (recalls, km_ari, n_carved) using standard method without retraining
                r_full = grp.xray(total, seed, sec)
                rec = dict(name=name, seed=seed, beta=beta, win=win, sec=sec,
                           lin_M=fin[0], R2_D=fin[1], vel=fin[2],
                           n_carved=r_full['n_carved'], km_ari=r_full['km_ari'],
                           recalls=r_full['recalls'], erank=r_full['erank'], traj=traj)
                rows.append(rec)
                done.add((name, seed))
                if not args.smoke:
                    tmp = OUT_JSON.with_suffix('.tmp')
                    tmp.write_text(json.dumps(rows, indent=2), encoding='utf-8')
                    tmp.replace(OUT_JSON)
                tstr = ' -> '.join(f"{k}:{v[0]:.2f}/D{v[1]:.2f}" for k, v in traj.items())
                print(f"{name:18s} s{seed} ({sec}s) linM={rec['lin_M']:.3f} carved={rec['n_carved']} "
                      f"ARI={rec['km_ari']:.3f} | {tstr} | rec={rec['recalls']}", flush=True)


if __name__ == '__main__':
    main()
