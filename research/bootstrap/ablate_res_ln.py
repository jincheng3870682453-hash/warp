# -*- coding: utf-8 -*-
"""Cleanly disentangle residual skip connections vs LayerNorm for pure-MSE self-ignition."""
import json
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from research.dynamics.mode_gate_phase_transition import build_gate_world
from research.bootstrap.arch_endogenous_v1 import ArchJEPA


class VarEnc(nn.Module):
    def __init__(self, x_dim=128, dz=64, hid=256, use_res=True, use_ln=True, pre_ln=False, out_ln=False):
        super().__init__()
        self.use_res, self.use_ln, self.pre_ln = use_res, use_ln, pre_ln
        self.inp = nn.Sequential(nn.Linear(x_dim, hid), nn.SiLU())
        self.l1, self.l2 = nn.Linear(hid, hid), nn.Linear(hid, hid)
        self.n1, self.n2 = nn.LayerNorm(hid), nn.LayerNorm(hid)
        self.out = nn.Linear(hid, dz)
        self.out_ln = nn.LayerNorm(dz) if out_ln else None

    def block(self, h, lin, ln):
        if self.use_ln and self.pre_ln:
            u = F.silu(lin(ln(h)))
        else:
            u = lin(h)
            if self.use_ln:
                u = ln(u)
            u = F.silu(u)
        return h + u if self.use_res else u

    def forward(self, x):
        h = self.inp(x)
        h = self.block(h, self.l1, self.n1)
        h = self.block(h, self.l2, self.n2)
        z = self.out(h)
        return self.out_ln(z) if self.out_ln is not None else z


def main():
    w = {b: build_gate_world('cuda', beta=b) for b in [0.05, 0.1]}
    variants = {
        'res_only_noLN':      dict(use_res=True, use_ln=False),
        'LN_only_noRes_post': dict(use_res=False, use_ln=True, pre_ln=False),
        'LN_only_noRes_pre':  dict(use_res=False, use_ln=True, pre_ln=True),
        'res_LN_pre':         dict(use_res=True, use_ln=True, pre_ln=True),
        'res_LN_post':        dict(use_res=True, use_ln=True, pre_ln=False),
        'plainMLP_outLN':     dict(use_res=False, use_ln=False, out_ln=True),
    }
    import os
    out_path = Path(os.environ.get('JEPA_RESULTS_DIR', str(Path(__file__).resolve().parents[2] / 'results' / 'first_principles'))) / 'fp_arch_res_vs_ln.json'
    rows = json.loads(out_path.read_text(encoding='utf-8')) if out_path.exists() else []
    done = {(r['var'], r['dz'], r['beta'], r['seed']) for r in rows}

    for name, cfg in variants.items():
        for dz in [32, 64]:
            for b in [0.05, 0.1]:
                g = ArchJEPA(w[b], name, ema_list=(0.99,), enc_type='mlp', dz=dz)
                def make_e(in_d=g.in_dim, dz=dz, cfg=cfg):
                    return VarEnc(x_dim=in_d, dz=dz, **cfg).to('cuda')
                g._make_enc = make_e
                torch.manual_seed(777)
                g.enc = make_e()
                g.tencs = nn.ModuleList([make_e() for _ in range(g.K)])
                for t in g.tencs:
                    for p in t.parameters():
                        p.requires_grad_(False)
                g.pred = nn.Sequential(nn.Linear(dz, 256), nn.SiLU(), nn.Linear(256, dz)).to('cuda')
                g.opt = torch.optim.AdamW(list(g.enc.parameters()) + list(g.pred.parameters()),
                                          lr=1.5e-3, weight_decay=1e-4, capturable=True, foreach=True)
                g._capture()
                rs = []
                for s in [0, 1, 2, 3]:
                    if (name, dz, b, s) in done:
                        continue
                    r = g.run_job(4000, s)
                    r.update(var=name, dz=dz, beta=b)
                    rows.append(r)
                    done.add((name, dz, b, s))
                    rs.append(r)
                    tmp = out_path.with_suffix('.tmp')
                    tmp.write_text(json.dumps(rows, indent=2), encoding='utf-8')
                    tmp.replace(out_path)
                all_s = [r for r in rows if r['var'] == name and r['dz'] == dz and r['beta'] == b]
                print(f"{name:20s} dz={dz} b={b}: linM={sum(x['lin_M'] for x in all_s)/4:.3f} "
                      f"ARI={sum(x['km_ari'] for x in all_s)/4:.3f} aris={[x['km_ari'] for x in all_s]}", flush=True)


if __name__ == '__main__':
    main()
