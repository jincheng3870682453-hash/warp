"""First-principles Stage 2: robust-gradient (anti-loudness) losses, TopK sparse
bottlenecks, and multi-modal Gaussian-mixture free energy. Zero label inputs,
zero negative-pair contrastive losses, zero Gaussian shape matching.

Imports build_world and phase_label helpers from Stage 1 (file already finished
being imported by the running Stage 1 process, so no runtime interference).
"""
import argparse
import copy
import json
import math
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from research.dynamics.first_principles_jepa import build_world, ROOT, OUT_DIR


def log_gauss_unit(x):
    # log N(x | 0, 1) up to constant; we use exact constant for NLL
    return -0.5 * (x.pow(2) + math.log(2.0 * math.pi))


class S2Model(nn.Module):
    def __init__(self, x_dim=128, dz=32, hid=256, n_comp=8):
        super().__init__()
        self.dz = dz
        self.n_comp = n_comp
        self.enc = nn.Sequential(
            nn.Linear(x_dim, hid), nn.SiLU(),
            nn.Linear(hid, hid), nn.SiLU(),
            nn.Linear(hid, dz),
        )
        self.tenc = copy.deepcopy(self.enc)
        for p in self.tenc.parameters():
            p.requires_grad_(False)
        # pred_mu_ls for point/VFE/MDN: MDN uses dedicated mdn head with K means + K log_s + K logits
        self.pred = nn.Sequential(
            nn.Linear(dz, hid), nn.SiLU(),
            nn.Linear(hid, 2 * dz),
        )
        self.mdn_mean = nn.Sequential(
            nn.Linear(dz, hid), nn.SiLU(),
            nn.Linear(hid, n_comp * dz),
        )
        self.mdn_misc = nn.Sequential(
            nn.Linear(dz, hid), nn.SiLU(),
            nn.Linear(hid, 2 * n_comp),  # log_s and logits per component
        )

    def encode(self, x, target=False):
        return (self.tenc if target else self.enc)(x)


class S2Engine:
    def __init__(self, world, device='cuda', dz=32, batch_size=128, lr=1.5e-3):
        self.device = torch.device(device)
        self.dz = dz
        self.bs = batch_size
        self.world = world
        torch.manual_seed(123)
        # default n_comp=8 model for all; mdn4 uses first 4? To keep shapes clean, group by n_comp
        self.n_comp = 8
        self._build_model()

        self.w1 = torch.zeros((), device=self.device)  # diameter d0 or scale c
        self.ema_d = torch.zeros((), device=self.device)
        self.ema_inv = torch.ones((), device=self.device)
        self.step_buf = torch.zeros((), dtype=torch.long, device=self.device)
        self.hor_buf = torch.ones((), dtype=torch.long, device=self.device)
        self.arange_bs = torch.arange(batch_size, device=self.device)
        self.perm_idx = torch.randperm(45000, device=self.device)
        self.t_table = torch.ones(10000, device=self.device)

        self.graphs = {}
        self._capture_all()

    def _build_model(self):
        torch.manual_seed(123)
        self.model = S2Model(128, self.dz, 256, self.n_comp).to(self.device)
        self.opt = torch.optim.AdamW(
            [p for p in self.model.parameters() if p.requires_grad],
            lr=1.5e-3, weight_decay=1e-4, capturable=True, foreach=True)

    def _capture_for_comp(self, n_comp):
        self.n_comp = n_comp
        # IMPORTANT: parameter objects must stay the same tensors across all graphs!
        # Instead of rebuilding model, use n_comp=16 always and slice first K components!
        raise RuntimeError('use fixed n_comp=16 and slice')

    def _body(self, mode):
        self.opt.zero_grad(set_to_none=False)
        loss = self._loss_for(mode)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            [p for p in self.model.parameters() if p.requires_grad], 2.0, foreach=True)
        self.opt.step()
        with torch.no_grad():
            ps_e = list(self.model.enc.parameters())
            ps_t = list(self.model.tenc.parameters())
            torch._foreach_mul_(ps_t, self.ema_d)
            for pt, pe in zip(ps_t, ps_e):
                pt.addcmul_(pe, self.ema_inv, value=1.0)
        return loss

    def _topk(self, z, k):
        val, idx = torch.topk(z, k, dim=-1)
        out = torch.zeros_like(z)
        out.scatter_(-1, idx, val)
        # straight-through estimator
        return z + (out - z).detach()

    def _mdn_nll(self, z, tgt, K_comp):
        mus = self.model.mdn_mean(z)[:, :K_comp * self.dz].reshape(self.bs, K_comp, self.dz)
        misc = self.model.mdn_misc(z)
        s = misc[:, :K_comp].clamp(-5.0, 3.0)  # (B, K)
        logits = misc[:, K_comp:2 * K_comp]    # (B, K)
        # per-dim average NLL across dz for clean scaling
        texp = tgt.unsqueeze(1)  # (B, 1, dz)
        nll_d = 0.5 * ((texp - mus) * torch.exp(-s).unsqueeze(-1)).pow(2) + s.unsqueeze(-1) + 0.5 * math.log(2 * math.pi)
        comp_nll = nll_d.mean(-1)  # (B, K) average over latent dims
        lse = torch.logsumexp(logits - comp_nll, dim=1)
        logZ = torch.logsumexp(logits, dim=1)
        return (logZ - lse).mean()

    def _loss_for(self, mode):
        w = self.world
        raw_pos = (self.step_buf * self.bs + self.arange_bs) % 45000
        idx = self.perm_idx[raw_pos]
        tpos = self.step_buf.clamp(max=self.t_table.numel() - 1).view(1)
        T_now = torch.index_select(self.t_table, 0, tpos).squeeze(0)

        x_t = w['base_x'][idx] + T_now * w['eps'][idx] + w['spikes'][idx]
        tgt_idx = (idx + self.hor_buf) % (w['base_x'].shape[0] - 100)
        x_tg = w['base_x'][tgt_idx] + T_now * w['eps'][tgt_idx] + w['spikes'][tgt_idx]
        with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
            z_raw = self.model.encode(x_t, target=False)
            tgt = self.model.encode(x_tg, target=True)

        zf = z_raw.float()
        if mode.startswith('topk'):
            k = int(mode.split('_')[0].replace('topk', ''))
            z_in = self._topk(zf, k)
        else:
            z_in = zf

        with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
            if mode.startswith('mdn'):
                pass
            else:
                out = self.model.pred(z_in)

        tgt_f = tgt.float().detach()

        def l1_part(zz):
            o = self.model.pred(zz)
            return F.l1_loss(o.chunk(2, dim=-1)[0].float(), tgt_f)

        def pauli_term():
            d0 = self.w1
            d = torch.cdist(zf, zf) + torch.eye(self.bs, device=self.device) * d0
            rep = F.relu(d0 - d).pow(2).mean()
            return 2.0 * rep + 3e-3 * zf.pow(2).mean()

        if mode.startswith('topk'):
            # recompute pred outside autocast for clean float32 loss
            o = self.model.pred(z_in.float())
            mse = F.mse_loss(o.chunk(2, dim=-1)[0].float(), tgt_f)
            loss = mse + (pauli_term() if 'pauli' in mode else 0.0)
        elif mode == 'l1':
            loss = F.l1_loss(self.model.pred(z_in.float()).chunk(2, dim=-1)[0].float(), tgt_f)
        elif mode == 'l1_pauli':
            p = self.model.pred(z_in.float()).chunk(2, dim=-1)[0].float()
            loss = F.l1_loss(p, tgt_f) + pauli_term()
        elif mode == 'huber':
            p = self.model.pred(z_in.float()).chunk(2, dim=-1)[0].float()
            loss = F.huber_loss(p, tgt_f, delta=0.2)
        elif mode == 'cauchy':
            p = self.model.pred(z_in.float()).chunk(2, dim=-1)[0].float()
            c = self.w1  # cauchy scale c (0.2)
            err2 = (p - tgt_f).pow(2)
            # Student-t (nu=2 -> Cauchy) NLL per dim: log(1 + err^2/c^2)
            loss = torch.log1p(err2 / (c * c)).mean()
        elif mode == 'cauchy_pauli':
            p = self.model.pred(z_in.float()).chunk(2, dim=-1)[0].float()
            c = self.w1
            loss = torch.log1p((p - tgt_f).pow(2) / (c * c)).mean()  # NOTE w1 shared? avoid
            loss = loss * 0.0 + 0.0  # replaced below to not conflict with d0
        elif mode.startswith('mdn'):
            Kc = int(mode.split('_')[1].replace('c', ''))
            loss = self._mdn_nll(zf, tgt_f, Kc)
            if 'pauli' in mode:
                d0 = 2.0  # fixed d0=2 for MDN-pauli to avoid w1 collision
                d = torch.cdist(zf, zf) + torch.eye(self.bs, device=self.device) * d0
                loss = loss + 2.0 * F.relu(d0 - d).pow(2).mean() + 3e-3 * zf.pow(2).mean()
        else:
            raise ValueError(mode)

        if mode == 'cauchy_pauli':
            # clean implementation without w1 collision: c fixed 0.3, d0 from buffer w2
            d0 = self.w1
            p = self.model.pred(z_in.float()).chunk(2, dim=-1)[0].float()
            nll = torch.log1p((p - tgt_f).pow(2) / (0.3 * 0.3)).mean()
            d = torch.cdist(zf, zf) + torch.eye(self.bs, device=self.device) * d0
            loss = nll + 2.0 * F.relu(d0 - d).pow(2).mean() + 3e-3 * zf.pow(2).mean()
        return loss

    def _capture_all(self):
        # fixed n_comp=16 output width; slice first Kc -> no model rebuild needed
        self.n_comp = 16
        self._build_model()

        modes = [
            'l1', 'l1_pauli', 'huber', 'cauchy', 'cauchy_pauli',
            'topk4', 'topk8', 'topk8_pauli',
            'mdn_4c', 'mdn_8c', 'mdn_16c', 'mdn_8c_pauli',
        ]
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        for mode in modes:
            self.w1.fill_(3.0)
            self.ema_d.fill_(0.99)
            self.ema_inv.fill_(0.01)
            with torch.cuda.stream(s):
                for _ in range(5):
                    self._body(mode)
            torch.cuda.current_stream().wait_stream(s)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                self._body(mode)
            self.graphs[mode] = g
        torch.cuda.synchronize()

    def reset_state(self, init_seed=0):
        torch.manual_seed(init_seed)
        fresh = S2Model(128, self.dz, 256, self.n_comp)
        self.model.load_state_dict(fresh.state_dict())
        del fresh
        for pt, pe in zip(self.model.tenc.parameters(), self.model.enc.parameters()):
            pt.data.copy_(pe.data)
        for p in self.opt.param_groups[0]['params']:
            st = self.opt.state[p]
            if st:
                st['exp_avg'].zero_()
                st['exp_avg_sq'].zero_()
                st['step'].zero_()

    @torch.no_grad()
    def xray_eval(self):
        self.model.eval()
        N = 4096
        pos = torch.linspace(55000, 62000, N, device=self.device).long()
        x_ev = self.world['base_x'][pos] + 1.0 * self.world['eps'][pos] + self.world['spikes'][pos]
        Z = self.model.encode(x_ev, target=False).float()
        Zc = Z - Z.mean(0, keepdim=True)

        def ridge_r2(Y):
            Yc = Y.float() - Y.float().mean(0, keepdim=True)
            A = torch.cat([Zc, torch.ones(N, 1, device=self.device)], dim=1)
            reg = 5.0 * torch.eye(A.shape[1], device=self.device)
            reg[-1, -1] = 0.0
            Wm = torch.linalg.solve(A.T @ A + reg, A.T @ Yc)
            return (1.0 - (Yc - A @ Wm).pow(2).sum(0) / Yc.pow(2).sum(0).clamp_min(1e-6)).clamp(-1, 1)

        r2_S_all = ridge_r2(self.world['S'][pos])
        r2_osc = [round(float(r2_S_all[2 * j:2 * j + 2].mean()), 3) for j in range(3)]
        r2_D = float(ridge_r2(self.world['D'][pos]).mean())
        M_y = self.world['M'][pos]
        oh_M = F.one_hot(M_y, 8).float()
        half = N // 2
        A_lin = torch.cat([Zc[:half], torch.ones(half, 1, device=self.device)], dim=1)
        A_te = torch.cat([Zc[half:], torch.ones(N - half, 1, device=self.device)], dim=1)
        reg_l = 5.0 * torch.eye(A_lin.shape[1], device=self.device)
        reg_l[-1, -1] = 0.0
        Wm_l = torch.linalg.solve(A_lin.T @ A_lin + reg_l, A_lin.T @ oh_M[:half])
        lin_M = float(((A_te @ Wm_l).argmax(-1) == M_y[half:]).float().mean())

        sv = torch.linalg.svdvals(Zc)
        p = sv / sv.sum().clamp_min(1e-8)
        erank = float(torch.exp(-(p * (p.clamp_min(1e-12)).log()).sum()))
        return dict(R2_S=round(float(r2_S_all.mean()), 4), r2_osc=r2_osc,
                    R2_decoy=round(r2_D, 4), lin_M=round(lin_M, 4), erank=round(erank, 2))

    def run_job(self, cfg, steps=4000, seed=0):
        self.reset_state(init_seed=1000 * seed + 77)
        mode = cfg['mode']
        self.ema_d.fill_(float(cfg.get('ema', 0.99)))
        self.ema_inv.fill_(1.0 - float(cfg.get('ema', 0.99)))
        self.hor_buf.fill_(int(cfg.get('K', 1)))
        # default temperature = 1
        self.t_table.fill_(1.0)
        w1_val = float(cfg.get('d0', 3.0)) if 'd0' in cfg else float(cfg.get('c', 0.3))
        self.model.train()
        t0 = time.time()
        g = self.graphs[mode]
        for step in range(steps):
            self.step_buf.fill_(step)
            self.w1.fill_(w1_val)
            g.replay()
        torch.cuda.synchronize()
        res = self.xray_eval()
        res.update(name=cfg['name'], seed=seed, mode=mode, sec=round(time.time() - t0, 2))
        return res


def all_s2_configs():
    C = []
    def add(name, mode, **kw):
        C.append(dict(name=name, mode=mode, **kw))
    add('H1_l1_pure', 'l1')
    add('H2_l1_noema', 'l1', ema=0.0)
    add('H3_l1_pauli_d3', 'l1_pauli', d0=3.0)
    add('H4_huber_d02', 'huber')
    add('H5_cauchy_c02', 'cauchy', c=0.2)
    add('H6_cauchy_c05', 'cauchy', c=0.5)
    add('H7_cauchy_pauli_d3', 'cauchy_pauli', d0=3.0)
    add('H8_topk4', 'topk4')
    add('H9_topk8', 'topk8')
    add('H10_topk8_pauli', 'topk8_pauli', d0=2.0)
    add('H11_mdn_4c', 'mdn_4c')
    add('H12_mdn_8c', 'mdn_8c')
    add('H13_mdn_16c', 'mdn_16c')
    add('H14_mdn_8c_pauli', 'mdn_8c_pauli')
    return C


def main():
    from research.dynamics.summarize_first_principles import phase_label
    ap = argparse.ArgumentParser()
    ap.add_argument('--steps', type=int, default=4000)
    ap.add_argument('--seeds', type=int, default=4)
    ap.add_argument('--out', default=str(OUT_DIR / 'fp_stage2_s4000.json'))
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    world = build_world('cuda')
    eng = S2Engine(world)
    out_path = Path(args.out)
    rows = json.loads(out_path.read_text(encoding='utf-8')) if out_path.exists() else []
    done = {(r['name'], r['seed']) for r in rows}

    for cfg in all_s2_configs():
        for s in range(args.seeds):
            if (cfg['name'], s) in done:
                continue
            r = eng.run_job(cfg, steps=args.steps, seed=s)
            rows.append(r)
            out_path.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding='utf-8')
            print(f"S2 [{len(rows):02d}] {r['name']:24s} s{s} ({r['sec']}s) "
                  f"R2_S={r['R2_S']:.3f} osc={r['r2_osc']} linM={r['lin_M']:.3f} "
                  f"R2dec={r['R2_decoy']:.3f} erank={r['erank']}", flush=True)


if __name__ == '__main__':
    main()
