# -*- coding: utf-8 -*-
"""AX forge library: pure-MSE residual JEPA variants (single fixed recipe search)."""
import json
import math
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score

OUT_DIR = Path(__file__).resolve().parents[2] / 'results/first_principles'
RESULTS_PATH = OUT_DIR / 'ax_results.json'


def frame(w, idx):
    return w['base_x'][idx] + w['eps'][idx] + w['spikes'][idx]


class PreLNBlock(nn.Module):
    def __init__(self, dim, kind='lin'):
        super().__init__()
        self.kind = kind
        self.ln = nn.LayerNorm(dim)
        if kind == 'lin':
            self.l1 = nn.Linear(dim, dim)
            self.l2 = None
        else:
            self.l1 = nn.Linear(dim, dim * 2)
            self.l2 = nn.Linear(dim * 2, dim)

    def forward(self, h):
        if self.kind == 'lin':
            return h + F.silu(self.l1(self.ln(h)))
        return h + self.l2(F.silu(self.l1(self.ln(h))))


class AxEnc(nn.Module):
    """Encoder supporting plain (flattened ctx), dual (raw + ctx streams), out_ln, depth/width."""

    def __init__(self, dz=64, hid=256, blocks=2, block_kind='lin', mode='plain',
                 ctx_lags=(), fuse='sum', out_ln='none', branch_scale=1.0):
        super().__init__()
        self.mode = mode
        self.ctx_lags = tuple(ctx_lags)
        self.fuse = fuse
        self.out_ln = out_ln
        self.branch_scale = branch_scale
        self.dz = dz
        # plain mode: input is cat of [x_t] + ctx frames at ctx_lags
        if mode == 'plain':
            in_dim = 128 * (1 + len(self.ctx_lags))
            self.inp = nn.Sequential(nn.Linear(in_dim, hid), nn.SiLU())
            self.blocks = nn.ModuleList([PreLNBlock(hid, block_kind) for _ in range(blocks)])
            self.mid_ln = nn.LayerNorm(hid) if out_ln == 'hid' else nn.Identity()
            self.out = nn.Linear(hid, dz)
            self.dz_ln = nn.LayerNorm(dz) if out_ln == 'dz' else nn.Identity()
        elif mode == 'dual':
            self.inp_r = nn.Sequential(nn.Linear(128, hid), nn.SiLU())
            self.blocks_r = nn.ModuleList([PreLNBlock(hid, block_kind) for _ in range(blocks)])
            self.inp_c = nn.Sequential(nn.Linear(128 * max(1, len(self.ctx_lags)), hid), nn.SiLU())
            self.blocks_c = nn.ModuleList([PreLNBlock(hid, block_kind) for _ in range(blocks)])
            self.mid_ln = nn.LayerNorm(hid) if out_ln == 'hid' else nn.Identity()
            self.out_r = nn.Linear(hid, dz)
            self.out_c = nn.Linear(hid, dz) if len(self.ctx_lags) > 0 else None
            if fuse == 'concat' and len(self.ctx_lags) > 0:
                self.fuse_proj = nn.Linear(2 * dz, dz)
            self.dz_ln = nn.LayerNorm(dz) if out_ln == 'dz' else nn.Identity()
        else:
            raise ValueError(mode)

    def _trunk(self, x, inp, blocks):
        h = inp(x)
        for b in blocks:
            h = b(h)
        return self.mid_ln(h)

    def forward(self, x_list):
        # x_list[0] is x_t; remaining correspond to ctx_lags
        if self.mode == 'plain':
            xin = x_list[0] if len(x_list) == 1 else torch.cat(x_list, dim=-1)
            z = self.out(self._trunk(xin, self.inp, self.blocks))
            return self.dz_ln(z)
        zr = self.out_r(self._trunk(x_list[0], self.inp_r, self.blocks_r))
        if self.out_c is None:
            return self.dz_ln(zr)
        xc = torch.cat(x_list[1:], dim=-1) if len(self.ctx_lags) > 1 else x_list[1]
        zc = self.out_c(self._trunk(xc, self.inp_c, self.blocks_c)) * self.branch_scale
        if self.fuse == 'sum':
            z = zr + zc
        elif self.fuse == 'concat':
            z = self.fuse_proj(torch.cat([zr, zc], dim=-1))
        else:
            raise ValueError(self.fuse)
        return self.dz_ln(z)


class ResPred(nn.Module):
    def __init__(self, dz, hid=256, blocks=2):
        super().__init__()
        self.blocks = nn.ModuleList([PreLNBlock(dz, kind='mlp') for _ in range(blocks)])

    def forward(self, z):
        h = z
        for b in self.blocks:
            h = b(h)
        return h


class AxJEPA:
    def __init__(self, world, name, dz=64, hid=256, blocks=2, block_kind='lin', mode='plain',
                 ctx_lags=(), fuse='sum', branch_scale=1.0, out_ln='none',
                 hors=(4,), pred_type='mlp', pred_hid=256, pred_blocks=2,
                 ema=0.99, lr=1.5e-3, wd=1e-4, bs=128, clip=2.0):
        self.world = world
        self.name = name
        self.device = torch.device('cuda')
        self.hors = tuple(hors) if isinstance(hors, (list, tuple)) else (hors,)
        self.ema = ema
        self.bs = bs
        self.dz = dz
        self.kwargs = dict(dz=dz, hid=hid, blocks=blocks, block_kind=block_kind, mode=mode,
                           ctx_lags=list(ctx_lags), fuse=fuse, branch_scale=branch_scale,
                           out_ln=out_ln, hors=list(self.hors), pred_type=pred_type,
                           pred_hid=pred_hid, pred_blocks=pred_blocks, ema=ema, lr=lr,
                           wd=wd, bs=bs, clip=clip)
        self._enc_kw = dict(dz=dz, hid=hid, blocks=blocks, block_kind=block_kind, mode=mode,
                            ctx_lags=ctx_lags, fuse=fuse, branch_scale=branch_scale, out_ln=out_ln)

        torch.manual_seed(777)
        self.enc = AxEnc(**self._enc_kw).to(self.device)
        self.tenc = AxEnc(**self._enc_kw).to(self.device)
        for p in self.tenc.parameters():
            p.requires_grad_(False)
        self.tenc.load_state_dict(self.enc.state_dict())

        self.pred_type = pred_type
        self.pred_hid = pred_hid
        self.pred_blocks = pred_blocks
        self.pred = nn.ModuleList([self._make_pred() for _ in self.hors])

        params = list(self.enc.parameters()) + list(self.pred.parameters())
        self.params = params
        self.opt = torch.optim.AdamW(params, lr=lr, weight_decay=wd, capturable=True, foreach=True)
        self.ema_d = float(ema)
        self.ema_o = 1.0 - float(ema)
        self.step_buf = torch.zeros((), dtype=torch.long, device=self.device)
        self.arange_bs = torch.arange(self.bs, device=self.device)
        self.perm_idx = torch.randperm(39000, device=self.device) + 3000
        self.lags = (0,) + tuple(ctx_lags)  # observation lags relative to a base time
        self._capture()

    def _make_pred(self):
        if self.pred_type == 'res':
            return ResPred(self.dz, self.pred_hid, self.pred_blocks).to(self.device)
        return nn.Sequential(nn.Linear(self.dz, self.pred_hid), nn.SiLU(),
                             nn.Linear(self.pred_hid, self.dz)).to(self.device)

    def get_obs_list(self, base_idx):
        return [frame(self.world, base_idx - off) for off in self.lags]

    def body(self):
        self.opt.zero_grad(set_to_none=False)
        raw_pos = (self.step_buf * self.bs + self.arange_bs) % 38000
        idx = self.perm_idx[raw_pos]
        obs = self.get_obs_list(idx)
        with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
            z = self.enc(obs)
            loss = torch.zeros((), device=self.device)
            for k, h in enumerate(self.hors):
                pz = self.pred[k](z)
                t_obs = self.get_obs_list(idx + h)
                tz = self.tenc(t_obs).float()
                loss = loss + F.mse_loss(pz.float(), tz)
            loss = loss / len(self.hors)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.params, self.kwargs['clip'], foreach=True)
        self.opt.step()
        with torch.no_grad():
            for pt, pe in zip(self.tenc.parameters(), self.enc.parameters()):
                pt.mul_(self.ema_d).add_(pe, alpha=self.ema_o)
            # buffers (none currently, but keep general)
            for bt, be in zip(self.tenc.buffers(), self.enc.buffers()):
                bt.copy_(be)

    def _capture(self):
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                self.body()
        torch.cuda.current_stream().wait_stream(s)
        self.g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.g):
            self.body()
        torch.cuda.synchronize()

    @torch.no_grad()
    def _eval(self, n=2048, do_km=True):
        self.enc.eval()
        w = self.world
        pos = torch.linspace(55000, 62000, n, device='cuda').long()
        Z = self.enc(self.get_obs_list(pos)).float()
        Zc = Z - Z.mean(0, keepdim=True)
        half = n // 2
        A = torch.cat([Zc[:half], torch.ones(half, 1, device='cuda')], 1)
        B = torch.cat([Zc[half:], torch.ones(n - half, 1, device='cuda')], 1)
        reg = torch.eye(self.dz + 1, device='cuda') * 5.0
        reg[-1, -1] = 0.0
        M_y = w['M'][pos]
        oh = F.one_hot(M_y, 8).float()
        Wm = torch.linalg.solve(A.T @ A + reg, A.T @ (oh[:half] - oh[:half].mean(0)))
        lin_M = float(((B @ Wm).argmax(-1) == M_y[half:]).float().mean())
        out = dict(lin_M=round(lin_M, 4))
        if do_km:
            km = KMeans(n_clusters=8, n_init=4, random_state=0).fit_predict(Zc.cpu().numpy())
            out['km_ari'] = round(adjusted_rand_score(M_y.cpu().numpy(), km), 3)
            Yd = w['D'][pos]
            yd_m = Yd[:half].mean(0)
            Wd = torch.linalg.solve(A.T @ A + reg, A.T @ (Yd[:half] - yd_m))
            pd = B @ Wd + yd_m
            out['R2_D'] = round(float((1 - (Yd[half:] - pd).pow(2).mean(0) / Yd[half:].var(0).clamp_min(1e-8)).mean()), 3)
        return out

    def run_job(self, T, seed, world_seed=None, beta=None, milestones=(500, 1000, 2000, 4000)):
        # Fresh init for both enc and tenc
        torch.manual_seed(seed * 1000 + 31)
        enc_init = AxEnc(**self._enc_kw).to(self.device)
        self.enc.load_state_dict(enc_init.state_dict())
        self.tenc.load_state_dict(enc_init.state_dict())
        del enc_init
        torch.manual_seed(seed * 1000 + 531)
        for pr in self.pred:
            for m in pr.modules():
                if isinstance(m, nn.Linear):
                    m.reset_parameters()
        for st in self.opt.state.values():
            for k, v in st.items():
                if torch.is_tensor(v):
                    v.zero_()
        self.enc.train()
        for pr in self.pred:
            pr.train()
        t0 = time.time()
        mset = set(m for m in milestones if m <= T)
        trace = {}
        for s in range(1, T + 1):
            self.step_buf.fill_(s - 1)
            self.g.replay()
            if s in mset:
                e = self._eval(n=1024, do_km=True)
                trace[s] = [e['lin_M'], e['km_ari']]
        torch.cuda.synchronize()
        e = self._eval(n=2048, do_km=True)
        row = dict(name=self.name, kwargs=self.kwargs, T=T, seed=seed,
                   world_seed=world_seed, beta=beta,
                   lin_M=e['lin_M'], km_ari=e['km_ari'], R2_D=e['R2_D'],
                   trace=trace, sec=round(time.time() - t0, 2))
        return row

    def run_multi(self, eval_ts=(2000, 4000), seed=0, world_seed=None, beta=None,
                  trace_ts=(500, 1000)):
        """Single training trajectory evaluated exactly at each T in eval_ts (n=2048)."""
        T_max = max(eval_ts)
        self._reset_for_seed(seed)
        trace = {}
        out_rows = {}
        t0 = time.time()
        et_set = set(eval_ts)
        tr_set = set(t for t in trace_ts if t <= T_max)
        for s in range(1, T_max + 1):
            self.step_buf.fill_(s - 1)
            self.g.replay()
            if s in tr_set or s in et_set:
                if s in et_set:
                    e = self._eval(n=2048, do_km=True)
                    out_rows[s] = dict(name=self.name, kwargs=self.kwargs, T=s, seed=seed,
                                       world_seed=world_seed, beta=beta,
                                       lin_M=e['lin_M'], km_ari=e['km_ari'], R2_D=e['R2_D'])
                if s in tr_set:
                    et = self._eval(n=1024, do_km=True)
                    trace[s] = [et['lin_M'], et['km_ari']]
            elif s in (1000, 2000, 3000, 4000) and s <= T_max:
                pass
        torch.cuda.synchronize()
        sec = round(time.time() - t0, 2)
        rows = []
        for s in eval_ts:
            r = out_rows[s]
            r['trace'] = {k: v for k, v in trace.items() if k <= s}
            if s not in trace:
                r['trace'][s] = [r['lin_M'], r['km_ari']]
            r['sec'] = sec
            rows.append(r)
        return rows

    def _reset_for_seed(self, seed):
        torch.manual_seed(seed * 1000 + 31)
        enc_init = AxEnc(**self._enc_kw).to(self.device)
        self.enc.load_state_dict(enc_init.state_dict())
        self.tenc.load_state_dict(enc_init.state_dict())
        del enc_init
        torch.manual_seed(seed * 1000 + 531)
        for pr in self.pred:
            for m in pr.modules():
                if isinstance(m, nn.Linear):
                    m.reset_parameters()
        for st in self.opt.state.values():
            for k, v in st.items():
                if torch.is_tensor(v):
                    v.zero_()
        self.enc.train()
        for pr in self.pred:
            pr.train()


def append_rows(rows, path=RESULTS_PATH):
    existing = json.loads(path.read_text(encoding='utf-8')) if path.exists() else []
    existing.extend(rows)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(existing, indent=2, ensure_ascii=False), encoding='utf-8')
    tmp.replace(path)
