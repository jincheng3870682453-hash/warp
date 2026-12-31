"""Stress-test internal baseline drift under sudden decoy-gain shocks, pure MSE + EMA only.

All inputs keep 100% of the decoy (we only turn its physical volume knob up mid-run).
No labels are used in training. RMSNorm tests per-sample scale self-calibration.
"""
import json
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score

from research.dynamics.mode_gate_phase_transition import build_gate_world
from research.bootstrap.arch_endogenous_v1 import PreLNResEnc

import os
OUT = Path(os.environ.get('JEPA_RESULTS_DIR', str(Path(__file__).resolve().parents[2] / 'results' / 'first_principles'))) / 'main_shock_drift.json'


class RMSNormNoAffine(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.w = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * self.w


class PreLNResEncRMS(nn.Module):
    def __init__(self, x_dim=128, dz=64, hid=256):
        super().__init__()
        self.inp_norm = RMSNormNoAffine(x_dim)
        self.inp = nn.Sequential(nn.Linear(x_dim, hid), nn.SiLU())
        self.l1, self.l2 = nn.Linear(hid, hid), nn.Linear(hid, hid)
        self.n1, self.n2 = nn.LayerNorm(hid), nn.LayerNorm(hid)
        self.out = nn.Linear(hid, dz)

    def forward(self, x):
        h = self.inp(self.inp_norm(x))
        h = h + F.silu(self.l1(self.n1(h)))
        h = h + F.silu(self.l2(self.n2(h)))
        return self.out(h)


def make_enc(kind, x_dim=128, dz=64):
    if kind == 'base':
        return PreLNResEnc(x_dim=x_dim, dz=dz)
    return PreLNResEncRMS(x_dim=x_dim, dz=dz)


class ShockJEPA:
    def __init__(self, world, kind='base', ema=0.99, lr=1.5e-3, dz=64):
        self.w = world
        self.kind = kind
        self.dz = dz
        self.ema = ema
        self.device = torch.device('cuda')
        self.bs = 128
        self.perm_idx = torch.randperm(40000, device=self.device) + 1500
        self.arange_bs = torch.arange(self.bs, device=self.device)
        self.step_buf = torch.zeros((), dtype=torch.long, device=self.device)
        self.gain_buf = torch.ones((), device=self.device)
        self.noise_buf = torch.ones((), device=self.device)
        self.ema_d = torch.full((), ema, device=self.device)
        self.ema_o = torch.full((), 1.0 - ema, device=self.device)
        self.decoy_only = world['base_x'] - world['base_x_nodecoy']
        self._build_nets(lr)
        self._capture()

    def _build_nets(self, lr):
        self.enc = make_enc(self.kind, 128, self.dz).to(self.device)
        self.tenc = make_enc(self.kind, 128, self.dz).to(self.device)
        for p in self.tenc.parameters():
            p.requires_grad_(False)
        self.pred = nn.Sequential(nn.Linear(self.dz, 256), nn.SiLU(), nn.Linear(256, self.dz)).to(self.device)
        self.opt = torch.optim.AdamW(list(self.enc.parameters()) + list(self.pred.parameters()),
                                     lr=lr, weight_decay=1e-4, capturable=True, foreach=True)

    def _x(self, idx):
        base = self.w['base_x_nodecoy'][idx] + self.gain_buf * self.decoy_only[idx]
        noise = self.noise_buf * (self.w['eps'][idx] + self.w['spikes'][idx])
        return base + noise

    def body(self):
        self.opt.zero_grad(set_to_none=False)
        raw_pos = (self.step_buf * self.bs + self.arange_bs) % 38000
        idx = self.perm_idx[raw_pos]
        x0 = self._x(idx)
        xt = self._x(idx + 4)
        with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
            z = self.enc(x0)
            out = self.pred(z).float()
            tgt = self.tenc(xt).float()
        loss = F.mse_loss(out, tgt)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(self.opt.param_groups[0]['params']), 2.0, foreach=True)
        self.opt.step()
        with torch.no_grad():
            for pt, pe in zip(self.tenc.parameters(), self.enc.parameters()):
                pt.mul_(self.ema_d).addcmul_(pe, self.ema_o, value=1.0)

    def _capture(self):
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(5):
                self.body()
        torch.cuda.current_stream().wait_stream(s)
        self.g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.g):
            self.body()
        torch.cuda.synchronize()

    @torch.no_grad()
    def eval_metrics(self):
        self.enc.eval()
        w = self.w
        pos = torch.linspace(55000, 62000, 2048, device='cuda').long()
        # Evaluate in the ACTUAL current environment (shock gain applies to training stream idx%40000;
        # test positions 55000..62000 use environment gain too for a fair in-environment readout).
        Z = self.enc(self._x(pos)).float()
        Zc = Z - Z.mean(0, keepdim=True)
        half = 1024
        A = torch.cat([Zc[:half], torch.ones(half, 1, device='cuda')], 1)
        B = torch.cat([Zc[half:], torch.ones(1024, 1, device='cuda')], 1)
        reg = torch.eye(self.dz + 1, device='cuda') * 5.0
        reg[-1, -1] = 0.0
        M_y = w['M'][pos]
        oh = F.one_hot(M_y, 8).float()
        Wm = torch.linalg.solve(A.T @ A + reg, A.T @ (oh[:half] - oh[:half].mean(0)))
        lin_M = float(((B @ Wm).argmax(-1) == M_y[half:]).float().mean())
        km = KMeans(n_clusters=8, n_init=4, random_state=0).fit_predict(Zc.cpu().numpy())
        ari = float(adjusted_rand_score(M_y.cpu().numpy(), km))
        # internal unsupervised scale reference: mean feature RMS
        z_rms = float(Z.pow(2).mean(0).mean().sqrt())
        self.enc.train()
        return dict(lin_M=round(lin_M, 4), km_ari=round(ari, 4), z_rms=round(z_rms, 4))

    def run_job(self, T, seed, shock_at=4000, gain_after=3.0, noise_after=1.0, milestones=()):
        torch.manual_seed(seed * 1000 + 31)
        self.enc.load_state_dict(make_enc(self.kind, 128, self.dz).state_dict())
        self.tenc.load_state_dict(self.enc.state_dict())
        torch.manual_seed(seed * 1000 + 531)
        for m in self.pred.modules():
            if isinstance(m, nn.Linear):
                m.reset_parameters()
        for st in self.opt.state.values():
            for k, v in st.items():
                if torch.is_tensor(v):
                    v.zero_()
        self.gain_buf.fill_(1.0)
        self.noise_buf.fill_(1.0)
        self.step_buf.zero_()
        self.enc.train()
        self.pred.train()
        t0 = time.time()
        mset = set(milestones)
        trace = {}
        for s in range(1, T + 1):
            self.step_buf.fill_(s)
            if s == shock_at:
                self.gain_buf.fill_(gain_after)
                self.noise_buf.fill_(noise_after)
            self.g.replay()
            if s in mset:
                e = self.eval_metrics()
                e['gain'] = float(self.gain_buf)
                e['loss_last'] = None
                trace[s] = e
        torch.cuda.synchronize()
        return dict(kind=self.kind, seed=seed, shock_at=shock_at, gain_after=gain_after,
                    noise_after=noise_after, trace=trace, sec=round(time.time() - t0, 1))


def main():
    w = build_gate_world('cuda', beta=0.05)
    rows = json.loads(OUT.read_text(encoding='utf-8')) if OUT.exists() else []
    done = {(r['scenario'], r['kind'], r['seed']) for r in rows}
    scenarios = [
        ('shock_g3', dict(shock_at=4000, gain_after=3.0, noise_after=1.0)),
        ('shock_g5_n2', dict(shock_at=4000, gain_after=5.0, noise_after=2.0)),
    ]
    ms = (1000, 4000, 4500, 6000, 12000, 20000, 30000)
    for sc_name, sc_kw in scenarios:
        for kind in ['base', 'rms']:
            grp = ShockJEPA(w, kind=kind, ema=0.99)
            grp.name = f'shock_{sc_name}_{kind}'
            for seed in [0, 1, 2]:
                if (sc_name, kind, seed) in done:
                    continue
                r = grp.run_job(30000, seed, milestones=ms, **sc_kw)
                r['scenario'] = sc_name
                rows.append(r)
                done.add((sc_name, kind, seed))
                tmp = OUT.with_suffix('.tmp')
                tmp.write_text(json.dumps(rows, indent=2), encoding='utf-8')
                tmp.replace(OUT)
                pts = ' -> '.join(f"{k}:{v['lin_M']:.2f}/{v['km_ari']:.2f}" for k, v in r['trace'].items())
                print(f"{sc_name:12s} {kind:5s} s={seed} [{pts}]", flush=True)


if __name__ == '__main__':
    main()
