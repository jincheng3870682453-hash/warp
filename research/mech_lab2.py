"""Clean encoder-operator zoo for novel mechanism search on World v2 (carrier-modulated modes).

Protocol (strict):
- Pure MSE prediction loss + EMA target encoder (default 0.99). No contrastive, no variance reg, no labels.
- Background interference present from step 0 at full power (input data never altered).
- Labels M only used in evaluation.
"""
import copy
import json
import time
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score

import sys
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'research'))
from mech_world_v2 import build_am_world

WORLDS = {}
OUT_DIR = ROOT / 'results' / 'first_principles'


def get_world(beta, ws=4242, carrier_omega=1.45, phase_jitter=0.45):
    key = (beta, ws, carrier_omega, phase_jitter)
    if key not in WORLDS:
        WORLDS[key] = build_am_world('cuda', beta=beta, seed=ws,
                                     carrier_omega=carrier_omega, phase_jitter=phase_jitter)
    return WORLDS[key]


class QuadEnergyEnc(nn.Module):
    """Quadrature-pair energy operator: h = W1(x), z = sqrt(h_a^2 + h_b^2 + eps).
    Exactly invariant to 2D rotation within each pair -> phase-invariant amplitude detector.
    """
    def __init__(self, in_dim, hid=256, dz=64):
        super().__init__()
        self.hid = hid
        self.fc1 = nn.Linear(in_dim, 2 * hid)
        self.norm = nn.LayerNorm(hid)
        self.fc2 = nn.Linear(hid, dz)

    def forward(self, xseq):
        x = xseq.flatten(1)
        h = self.fc1(x).view(x.size(0), self.hid, 2)
        e = torch.sqrt(h[..., 0].pow(2) + h[..., 1].pow(2) + 1e-6)
        return self.fc2(F.silu(self.norm(e)))


class SqPoolEnc(nn.Module):
    def __init__(self, in_dim, hid=256, dz=64):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hid)
        self.norm = nn.LayerNorm(hid)
        self.fc2 = nn.Linear(hid, dz)

    def forward(self, xseq):
        h = self.fc1(xseq.flatten(1))
        return self.fc2(F.silu(self.norm(h * h)))


class MLPConcatEnc(nn.Module):
    def __init__(self, in_dim, hid=256, dz=64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, hid), nn.SiLU(), nn.Linear(hid, hid), nn.SiLU(), nn.Linear(hid, dz))

    def forward(self, xseq):
        return self.net(xseq.flatten(1))


class PreLNBlock(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.n = nn.LayerNorm(d)
        self.f = nn.Sequential(nn.Linear(d, d * 2), nn.SiLU(), nn.Linear(d * 2, d))

    def forward(self, x):
        return x + self.f(self.n(x))


class ResMLPEnc(nn.Module):
    def __init__(self, in_dim, hid=256, dz=64):
        super().__init__()
        self.inp = nn.Linear(in_dim, hid)
        self.b1 = PreLNBlock(hid)
        self.b2 = PreLNBlock(hid)
        self.out = nn.Sequential(nn.LayerNorm(hid), nn.Linear(hid, dz))

    def forward(self, xseq):
        h = self.inp(xseq.flatten(1))
        h = self.b2(self.b1(h))
        return self.out(h)


class GLUEnc(nn.Module):
    def __init__(self, in_dim, hid=256, dz=64):
        super().__init__()
        self.wa = nn.Linear(in_dim, hid)
        self.wb = nn.Linear(in_dim, hid)
        self.fc2 = nn.Linear(hid, dz)

    def forward(self, xseq):
        x = xseq.flatten(1)
        return self.fc2(F.silu(self.wa(x)) * self.wb(x))


class CausalConv1DEnc(nn.Module):
    def __init__(self, in_dim=128, W=24, C=128, dz=64):
        super().__init__()
        self.W = W
        self.c1 = nn.Conv1d(in_dim, C, kernel_size=5, dilation=1)
        self.c2 = nn.Conv1d(C, C, kernel_size=5, dilation=2)
        self.c3 = nn.Conv1d(C, C, kernel_size=5, dilation=4)
        self.out = nn.Sequential(nn.LayerNorm(C), nn.Linear(C, dz))

    def forward(self, xseq):
        h = xseq.transpose(1, 2)  # [bs, 128, W]
        h = F.silu(self.c1(F.pad(h, (4, 0))))
        h = F.silu(self.c2(F.pad(h, (8, 0))))
        h = F.silu(self.c3(F.pad(h, (16, 0))))
        feat = 0.5 * (h[:, :, -1] + h[:, :, -4:].mean(-1))
        return self.out(feat)


class SelectiveScanEnc(nn.Module):
    """Minimal input-dependent gated state-space recurrence over W frames."""
    def __init__(self, in_dim=128, W=24, C=128, dz=64):
        super().__init__()
        self.W = W
        self.C = C
        self.wa = nn.Linear(in_dim, C)
        self.wb = nn.Linear(in_dim, C)
        self.norm = nn.LayerNorm(C)
        self.out = nn.Sequential(nn.Linear(C, dz))

    def forward(self, xseq):
        s = torch.zeros(xseq.size(0), self.C, device=xseq.device, dtype=torch.float32)
        for t in range(xseq.size(1)):
            xt = xseq[:, t].float()
            a = torch.sigmoid(self.wa(xt))
            b = self.wb(xt)
            s = a * s + (1.0 - a) * b
        return self.out(F.silu(self.norm(s)))


class InnerLoopEnc(nn.Module):
    """Weight-tied recurrent refinement over K inner steps with input re-injection."""
    def __init__(self, in_dim, hid=256, dz=64, K=4):
        super().__init__()
        self.inp = nn.Linear(in_dim, hid)
        self.n1 = nn.LayerNorm(hid)
        self.f1 = nn.Linear(hid, hid)
        self.f2 = nn.Linear(hid, hid)
        self.out = nn.Linear(hid, dz)
        self.K = K

    def forward(self, xseq):
        c = self.inp(xseq.flatten(1))
        h = c
        for _ in range(self.K):
            h = h + self.f2(F.silu(self.f1(self.n1(h + c))))
        return self.out(h)


class QuadDivEnc(nn.Module):
    """Quadrature energy followed by divisive normalization (gain control by pooled energy)."""
    def __init__(self, in_dim, hid=256, dz=64, mkw=None):
        super().__init__()
        mkw = mkw or {}
        self.hid = hid
        self.fc1 = nn.Linear(in_dim, 2 * hid)
        self.eps = float(mkw.get('eps_div', 0.1))
        self.norm = nn.LayerNorm(hid)
        self.fc2 = nn.Linear(hid, dz)

    def forward(self, xseq):
        x = xseq.flatten(1)
        h = self.fc1(x).view(x.size(0), self.hid, 2)
        e = h[..., 0].pow(2) + h[..., 1].pow(2)
        denom = e.mean(dim=1, keepdim=True).clamp_min(1e-6) * self.eps + e.mean(dim=1, keepdim=True).detach() * 0.0
        denom = denom + self.eps * e.mean(dim=1, keepdim=True).detach().clamp_min(1e-4)
        # divisive normalization relative to pooled mean energy
        r = e / (e.mean(dim=1, keepdim=True) + self.eps * e.detach().mean(dim=1, keepdim=True).clamp_min(1e-4) + 1e-4)
        return self.fc2(F.silu(self.norm(r)))


class Corr2Enc(nn.Module):
    """Explicit second-order temporal cross-correlation tensor of two learned streams (Reichardt-style)."""
    def __init__(self, in_dim, W=24, dc=24, dz=64, lags=(-4, -2, 0, 2, 4), head='linear', hid=256):
        super().__init__()
        self.W = W
        self.dc = dc
        self.lags = list(lags)
        self.head = head
        self.wa = nn.Linear(128, dc)
        self.wb = nn.Linear(128, dc)
        n_out = len(self.lags) * dc * dc
        if head == 'res':
            self.inp = nn.Linear(n_out, hid)
            self.b1 = PreLNBlock(hid)
            self.b2 = PreLNBlock(hid)
            self.out = nn.Sequential(nn.LayerNorm(hid), nn.Linear(hid, dz))
        elif head == 'glu':
            self.wa2 = nn.Linear(n_out, hid)
            self.wb2 = nn.Linear(n_out, hid)
            self.out = nn.Linear(hid, dz)
        else:
            self.out = nn.Sequential(nn.LayerNorm(n_out), nn.Linear(n_out, dz))

    def forward(self, xseq):
        u = self.wa(xseq)
        v = self.wb(xseq)
        feats = []
        for lag in self.lags:
            if lag >= 0:
                ua, vb = u[:, :self.W - lag], v[:, lag:]
            else:
                ua, vb = u[:, -lag:], v[:, :self.W + lag]
            c = torch.einsum('bti,btj->bij', ua, vb) / ua.size(1)
            feats.append(c.flatten(1))
        f = torch.cat(feats, dim=1)
        if self.head == 'res':
            h = self.b2(self.b1(self.inp(f)))
            return self.out(h)
        if self.head == 'glu':
            return self.out(F.silu(self.wa2(f)) * self.wb2(f))
        return self.out(f)


class GLUDeepEnc(nn.Module):
    def __init__(self, in_dim, hid=256, dz=64, n_layers=2):
        super().__init__()
        self.layers = nn.ModuleList([nn.Linear(in_dim if i == 0 else hid, hid * 2) for i in range(n_layers)])
        self.norms = nn.ModuleList([nn.LayerNorm(hid) for _ in range(n_layers)])
        self.out = nn.Linear(hid, dz)

    def forward(self, xseq):
        x = xseq.flatten(1)
        for fc, ln in zip(self.layers, self.norms):
            h = fc(x)
            a, b = h.chunk(2, dim=-1)
            x = ln(F.silu(a) * b)
        return self.out(x)


class HybridCorr2Res(nn.Module):
    def __init__(self, in_dim, W, dc=24, dz=64, lags=(-4,-2,-1,0,1,2,3,4), alpha=0.5):
        super().__init__()
        self.c2 = Corr2Enc(in_dim, W, dc, dz, lags)
        self.lin = nn.Sequential(nn.Linear(in_dim, 256), nn.LayerNorm(256), nn.Linear(256, dz))
        self.ln_a = nn.LayerNorm(dz)
        self.ln_b = nn.LayerNorm(dz)
        self.log_alpha = nn.Parameter(torch.tensor(float(alpha)))

    def forward(self, xseq):
        a = self.ln_a(self.c2(xseq))
        b = self.ln_b(self.lin(xseq.flatten(1)))
        return a + self.log_alpha.exp() * b


def build_enc(kind, in_dim, W, dz, mkw):
    hid = int(mkw.get('hid', 256))
    if kind in ('mlp', 'baseline'):
        return MLPConcatEnc(in_dim, hid, dz)
    if kind == 'res_mlp':
        return ResMLPEnc(in_dim, hid, dz)
    if kind == 'quad_energy':
        return QuadEnergyEnc(in_dim, hid, dz)
    if kind == 'quad_div':
        return QuadDivEnc(in_dim, hid, dz, mkw)
    if kind == 'corr2':
        return Corr2Enc(in_dim, W, int(mkw.get('dc', 24)), dz, mkw.get('lags', (-4, -2, 0, 2, 4)), mkw.get('head', 'linear'), int(mkw.get('hid', 256)))
    if kind == 'corr2_res':
        return Corr2Enc(in_dim, W, int(mkw.get('dc', 24)), dz, mkw.get('lags', (-4, -2, 0, 2, 4)), 'res', int(mkw.get('hid', 256)))
    if kind == 'corr2_glu':
        return Corr2Enc(in_dim, W, int(mkw.get('dc', 24)), dz, mkw.get('lags', (-4, -2, 0, 2, 4)), 'glu', int(mkw.get('hid', 256)))
    if kind == 'corr2_hyb':
        return HybridCorr2Res(in_dim, W, int(mkw.get('dc', 24)), dz, mkw.get('lags', tuple(range(-4, 5))), float(mkw.get('alpha0', 1.0)))
    if kind == 'glu_deep':
        return GLUDeepEnc(in_dim, hid, dz, int(mkw.get('n_layers', 2)))
    if kind == 'sq_pool':
        return SqPoolEnc(in_dim, hid, dz)
    if kind == 'glu':
        return GLUEnc(in_dim, hid, dz)
    if kind == 'conv1d':
        return CausalConv1DEnc(128, W, int(mkw.get('C', 128)), dz)
    if kind == 'ssm_scan':
        return SelectiveScanEnc(128, W, int(mkw.get('C', 128)), dz)
    if kind == 'inner_loop':
        return InnerLoopEnc(in_dim, hid, dz, int(mkw.get('K', 4)))
    raise ValueError(kind)


class Lab2Runner:
    def __init__(self, world, kind, W=24, dz=64, ema=0.99, lr=1.5e-3, wd=0.0, hor=8, bs=128, mkw=None):
        self.world = world
        self.X = world['X']
        self.kind = kind
        self.W = W
        self.dz = dz
        self.hor = hor
        self.bs = bs
        self.ema = ema
        self.lr = lr
        self.mkw = dict(mkw or {})
        self.device = world['X'].device
        torch.backends.cuda.matmul.allow_tf32 = True
        self.in_dim = W * 128
        self.is_vq = kind in ('vq_corr2', 'vq_mlp')
        base_kind0 = 'corr2' if kind == 'vq_corr2' else 'mlp'
        pred_dim = int(self.mkw.get('dh', 32)) if self.is_vq else dz
        self.enc = build_enc(base_kind0 if self.is_vq else kind, self.in_dim, W, pred_dim, self.mkw).to(self.device)
        self.pred = (nn.Linear(pred_dim, pred_dim).to(self.device) if self.mkw.get('lin_pred', False)
                     else nn.Sequential(nn.Linear(pred_dim, 256), nn.SiLU(), nn.Linear(256, pred_dim)).to(self.device))
        self.tenc = copy.deepcopy(self.enc).to(self.device)
        for p in self.tenc.parameters():
            p.requires_grad_(False)
        params = list(self.enc.parameters()) + list(self.pred.parameters())
        self.opt = torch.optim.AdamW(params, lr=lr, weight_decay=wd, capturable=True, foreach=True)
        self.step_buf = torch.zeros((), dtype=torch.long, device=self.device)
        self.bs_idx = torch.arange(bs, device=self.device, dtype=torch.long)
        self.loss_buf = torch.zeros((), device=self.device)
        self.off_buf = torch.arange(W - 1, -1, -1, device=self.device, dtype=torch.long)
        tw = int(self.mkw.get('tw', 1))
        rho_t = float(self.mkw.get('rho_t', 0.8))
        wtw = torch.tensor([rho_t ** j for j in range(tw)], dtype=torch.float32)
        self.tw_wts = (wtw / wtw.sum()).to(self.device)
        self.tw_n = tw
        self.hors_pool = list(mkw.get('hors', [])) if mkw.get('hors') else None
        self.hor_table = torch.tensor(self.hors_pool, device=self.device, dtype=torch.long) if self.hors_pool else None
        self.is_svq = kind in ('svq_corr2', 'svq_mlp')
        self.vq_k = int(self.mkw.get('K_cb', 32)) if (self.is_vq or self.is_svq) else 0
        self.dh_s = int(self.mkw.get('dh', 32)) if self.is_svq else dz
        self.tau_svq = float(self.mkw.get('tau_svq', 0.05))
        if self.is_vq:
            dh = int(self.mkw.get('dh', 32))
            self.dh = dh
            self.emb = torch.zeros(self.vq_k, dh, device=self.device)
            self.temb = torch.zeros(self.vq_k, dh, device=self.device)
            self.emb_norm = self.mkw.get('unit_cb', True)
        self._capture()

    @torch.no_grad()
    def _init_codebook(self):
        idx = torch.randint(2100, 42000, (4096,), device=self.device)
        ze = self.enc(self._gather_win(idx)).float()
        sel = torch.zeros(self.vq_k, dtype=torch.long, device=self.device)
        sel[0] = int(torch.randint(len(ze), (1,), device=self.device).item())
        dmin = (ze - ze[sel[0]]).pow(2).sum(-1)
        for k in range(1, self.vq_k):
            sel[k] = int(dmin.argmax().item())
            dmin = torch.minimum(dmin, (ze - ze[sel[k]]).pow(2).sum(-1))
        self.emb.copy_(ze[sel])
        self.temb.copy_(self.emb)

    @torch.no_grad()
    def _quant_params_step(self):
        pass

    def _gather_win(self, centers):
        idx = centers.unsqueeze(1) - self.off_buf.unsqueeze(0)  # [bs, W] chronological
        return self.X[idx]

    def _target_latent(self, centers, hor_vec=None):
        base = centers + hor_vec if hor_vec is not None else centers + self.hor
        if self.tw_n <= 1:
            with torch.no_grad():
                return self.tenc(self._gather_win(base))
        acc = None
        for j in range(self.tw_n):
            with torch.no_grad():
                tj = self.tenc(self._gather_win(base - j))
            acc = tj if acc is None else acc + tj * self.tw_wts[j]
        return acc

    def _reset(self, seed):
        torch.manual_seed(seed * 1000 + 101)
        for m in [self.enc, self.pred]:
            for mod in m.modules():
                if isinstance(mod, (nn.Linear, nn.Conv1d)):
                    mod.reset_parameters()
        if isinstance(self.pred, nn.Linear):
            self.pred.reset_parameters()
        self.tenc.load_state_dict(self.enc.state_dict())
        for st in self.opt.state.values():
            for k, v in st.items():
                if torch.is_tensor(v):
                    v.zero_()
        if self.is_vq:
            self._init_codebook()
        self.step_buf.zero_()

    def _capture(self):
        self.enc.train()
        self.pred.train()
        self.tenc.eval()
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                self._body()
        torch.cuda.current_stream().wait_stream(s)
        self.g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.g):
            self._body()
        torch.cuda.synchronize()

    def _body(self):
        self.opt.zero_grad(set_to_none=True)
        max_h = max(self.hors_pool) if self.hors_pool else self.hor
        centers = torch.randint(2000, 43000 - max_h - self.W - self.tw_n, (self.bs,), device=self.device)
        hor_vec = None
        if self.hors_pool:
            pick = torch.randint(0, len(self.hors_pool), (self.bs,), device=self.device)
            hor_vec = self.hor_table[pick]
        with torch.autocast('cuda', dtype=torch.bfloat16):
            if self.is_vq:
                ze = self.enc(self._gather_win(centers)).float()
                with torch.no_grad():
                    tze = self.tenc(self._gather_win(centers + self.hor)).float()
                d = torch.cdist(ze, self.emb.detach())
                idx_q = d.argmin(dim=1)
                zq = self.emb[idx_q]
                z_st = ze + (zq - ze).detach()
                tz_cont = self._target_latent(centers).float()
                if self.mkw.get('target_quant', False):
                    tq_idx = torch.cdist(tze, self.temb.detach()).argmin(dim=1)
                    tz = self.temb[tq_idx]
                else:
                    tz = tz_cont
                pk = self.pred(z_st)
                loss = F.mse_loss(pk.float(), tz.float())
            else:
                z = self.enc(self._gather_win(centers))
                tz = self._target_latent(centers, hor_vec=hor_vec)
                pk = self.pred(z)
                loss = F.mse_loss(pk.float(), tz.float())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(self.enc.parameters()) + list(self.pred.parameters()), 5.0)
        self.opt.step()
        with torch.no_grad():
            for p, tp in zip(self.enc.parameters(), self.tenc.parameters()):
                tp.mul_(self.ema).add_(p.detach(), alpha=1.0 - self.ema)
            if self.is_vq:
                # EMA codebook update from assigned online embeddings (no extra loss terms)
                rp = float(self.mkw.get('rp_cb', 0.99))
                d_no = torch.cdist(ze.detach(), self.emb)
                a = d_no.argmin(dim=1)
                oh = F.one_hot(a, self.vq_k).float()
                cnt = oh.sum(0)
                ssum = oh.T @ ze.detach()
                keep = cnt > 0
                mu_p = ssum / cnt.clamp_min(1.0).unsqueeze(-1)
                self.emb.copy_(torch.where(keep.unsqueeze(-1), self.emb * rp + mu_p * (1 - rp), self.emb))
                # update target codebook as EMA of online codebook (or target tenc embeddings? use codebook EMA)
                self.temb.mul_(self.ema).add_(self.emb, alpha=1.0 - self.ema)
        self.loss_buf.copy_(loss.detach().float())

    @torch.no_grad()
    def _encode_eval(self, pos, quant=False):
        zs = []
        for i in range(0, len(pos), 512):
            h = self.enc(self._gather_win(pos[i:i + 512])).float()
            if quant and self.is_vq:
                a = torch.cdist(h, self.emb).argmin(dim=1)
                h = self.emb[a]
            zs.append(h)
        return torch.cat(zs, dim=0)

    def eval_metrics(self):
        from sklearn.linear_model import Ridge
        pos = torch.linspace(55000, 62000, 2048, device=self.device).long()
        Z = self._encode_eval(pos)
        Z = Z - Z.mean(0)
        # effective rank
        s = torch.linalg.svdvals(Z)
        p = s / s.sum().clamp_min(1e-12)
        erank = float(torch.exp(-(p * torch.log(p.clamp_min(1e-12))).sum()))
        # linear probe protocol identical to project standard
        y1 = F.one_hot(self.world['M'][pos], 8).float()
        Ztr, Zte = Z[:1024], Z[1024:]
        A = Ztr.T @ Ztr + 5.0 * torch.eye(Ztr.size(1), device=self.device)
        coef = torch.linalg.solve(A, Ztr.T @ y1[:1024])
        lin_M = float(((Zte @ coef).argmax(1) == self.world['M'][pos][1024:]).float().mean())
        Zn = Z.cpu().numpy()
        km = KMeans(n_clusters=8, n_init=4, random_state=0).fit(Zn)
        km_ari = float(adjusted_rand_score(self.world['M'][pos].cpu().numpy(), km.labels_))
        extra = {}
        if self.is_vq:
            ze_np = Zn
            codes = torch.cdist(torch.tensor(ze_np, dtype=torch.float32), self.emb.cpu()).argmin(-1).numpy() if False else torch.cdist(self._encode_eval(pos), self.emb).argmin(-1).cpu().numpy()
            extra['code_ari_direct'] = round(float(adjusted_rand_score(self.world['M'][pos].cpu().numpy(), codes)), 4)
            extra['code_used'] = int(len(set(codes.tolist())))
            Zq = self._encode_eval(pos, quant=True)
            Zq = Zq - Zq.mean(0)
            Zqtr, Zqte = Zq[:1024], Zq[1024:]
            Aq = Zqtr.T @ Zqtr + 5.0 * torch.eye(Zq.size(1), device=self.device)
            c2 = torch.linalg.solve(Aq, Zqtr.T @ y1[:1024])
            extra['lin_M_quant'] = round(float(((Zqte @ c2).argmax(1) == self.world['M'][pos][1024:]).float().mean()), 4)
        # merge extra via instance dict
        # background R2
        D = self.world['D'][pos]
        Dc = D - D.mean(0)
        coefD = torch.linalg.solve(A, Ztr.T @ Dc[:1024])
        predD = Zte @ coefD
        ss_res = (Dc[1024:] - predD).pow(2).sum(0)
        ss_tot = Dc[1024:].pow(2).sum(0).clamp_min(1e-8)
        r2_D = float((1 - ss_res / ss_tot).mean())
        out = dict(lin_M=round(lin_M, 4), km_ari=round(km_ari, 4), erank=round(erank, 2), R2_D=round(r2_D, 4))
        if self.is_vq:
            out.update(extra)
        return out

    def run_job(self, T, seed, milestones=()):
        self._reset(seed)
        ms = set(milestones)
        trace = {}
        t0 = time.time()
        for step in range(1, T + 1):
            self.g.replay()
            if step in ms:
                trace[str(step)] = self.eval_metrics()
        final = self.eval_metrics()
        torch.cuda.synchronize()
        return dict(final=final, trace=trace, sec=round(time.time() - t0, 1))


def run_jobs(jobs, out_path, tag='lab2'):
    out_p = Path(out_path)
    done = []
    if out_p.exists():
        done = json.loads(out_p.read_text(encoding='utf-8'))
    keys_done = {(r.get('tag'), r['kind'], r['beta'], r.get('ws', 4242), r['W'], r['dz'], r['hor'], r['T'], r['seed'], r.get('ema', 0.99),
                 r['kw'].get('lr', 1.5e-3), json.dumps(r['kw'].get('mkw', {}), sort_keys=True)) for r in done}
    for i, j in enumerate(jobs):
        key = (tag, j['kind'], j['beta'], j.get('ws', 4242), j.get('W', 24), j.get('dz', 64), j.get('hor', 8), j['T'], j['seed'], j.get('ema', 0.99),
               j.get('lr', 1.5e-3), json.dumps(j.get('mkw', {}), sort_keys=True))
        if key in keys_done:
            continue
        w = get_world(j['beta'], j.get('ws', 4242))
        runner = Lab2Runner(w, j['kind'], W=j.get('W', 24), dz=j.get('dz', 64),
                            ema=j.get('ema', 0.99), lr=j.get('lr', 1.5e-3), wd=j.get('wd', 0.0),
                            hor=j.get('hor', 8), mkw=j.get('mkw', {}))
        r = runner.run_job(j['T'], j['seed'], j.get('milestones', ()))
        row = dict(tag=tag, kind=j['kind'], beta=j['beta'], ws=j.get('ws', 4242), W=j.get('W', 24), dz=j.get('dz', 64),
                   hor=j.get('hor', 8), T=j['T'], seed=j['seed'], ema=j.get('ema', 0.99), wd=j.get('wd', 0.0),
                   kw=dict(lr=j.get('lr', 1.5e-3), mkw=j.get('mkw', {})), **r)
        done.append(row)
        keys_done.add(key)
        out_p.write_text(json.dumps(done, ensure_ascii=False, indent=1), encoding='utf-8')
        f = r['final']
        vq_s = f" codeARI={f['code_ari_direct']:.3f} used={f['code_used']} LMQ={f['lin_M_quant']:.3f}" if 'code_ari_direct' in f else ''
        print(f"[{i+1}/{len(jobs)}] {j['kind']:12s} b={j['beta']} ws={j.get('ws',4242)} W={j.get('W',24)} hor={j.get('hor',8)} "
              f"T={j['T']} s={j['seed']} ema={j.get('ema',0.99)} mkw={j.get('mkw',{})} | LM={f['lin_M']:.3f} ARI={f['km_ari']:.3f} er={f['erank']:.1f}{vq_s} ({r['sec']}s)", flush=True)
    return done
