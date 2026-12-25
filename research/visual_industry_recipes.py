"""Fast industry-recipe benchmark for visual JEPA crystallization (single RTX 4060).

Tests three established industry mechanisms against matched baselines using ONE
shared model + ONE set of pre-captured CUDA Graphs (no per-job graph recapture,
no multi-process CPU kernel-launch contention):

  A. SwAV Sinkhorn-Knopp equipartition predictive code swapping -> bare anneal
     (targets partial collapse to k=3/9 clusters; SwAV, Caron et al. 2020;
      OptVQ: OT assignment reaches 100% codebook utilization).
  B. DeepSeek-V3 Auxiliary-Loss-Free Load Balancing (ALFLB) on VQ latents
     (non-gradient routing bias b updated by sign(load_error), EMA codebook,
      straight-through quantization; loss = PURE prediction MSE, zero aux loss).
     Slot variant: 4 slots x 3 codes. Global variant: 81 codes on 32-d latent.
  C. Distribution-matching regularizers beyond isotropic Gaussian SIGReg:
     - LpWM-inspired sparse generalized-Gaussian CF matching (p=0.5, p=1.0)
     - VISReg (Balestriero): scale hinge with stop-grad + sliced Wasserstein shape.

Two-stage funnel:
  Stage 1: 24 configs x 1 seed at 1600 total steps (~3 min, GPU fast eval).
  Stage 2: family winners + matched references x 3 seeds at 3000 total steps
           (~4.5 min, full evaluation incl. k_topo, ARI, group geometry).

All caches/temp must point to G: (handled by launcher env). No state labels are
used in any training loss (labels only used in offline evaluation).
"""

import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import visual_phase_crystallization as v  # noqa: E402
from warp import predictive_infonce  # noqa: E402
from jepa_collapse_geometry_audit import step_env  # noqa: E402


# ---------------------------------------------------------------------------
# Regularizers (pure tensor ops, fixed buffers, fixed iterations -> CUDA-Graph safe)
# ---------------------------------------------------------------------------

def _generalized_gauss_cf_table(p, device, n_knots=32, t_max=4.0):
    """CF exp(-alpha*|t|^p) calibrated to unit variance via numerical quadrature."""
    t = np.linspace(0, 4.0, 4001)
    # density f(x) propto exp(-alpha*|x|^p); solve variance=1 for alpha
    def var_of_alpha(a):
        w = np.exp(-a * np.abs(t) ** p)
        trap = getattr(np, 'trapezoid', None) or np.trapz
        return 2.0 * trap(t * t * w, t) / (2.0 * trap(w, t))
    lo, hi = 1e-3, 1e4
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if var_of_alpha(mid) > 1.0:
            lo = mid
        else:
            hi = mid
    alpha = 0.5 * (lo + hi)
    knots = torch.linspace(0, t_max, n_knots, device=device)
    phi = torch.exp(-alpha * knots.pow(p))
    return knots, phi


def cf_match_loss(z, dirs, knots, phi):
    """Epps-Pulley style characteristic function matching on 1D slices (fixed dirs)."""
    zf = z.reshape(z.shape[0], -1).float()
    proj = zf @ dirs  # (B, K)
    x_t = proj.unsqueeze(-1) * knots.view(1, 1, -1)
    err = (x_t.cos().mean(0) - phi).square() + x_t.sin().mean(0).square()
    return err.mean()


def visreg_loss(z, dirs, q_norm):
    """VISReg-style scale-shape decoupling: scale hinge (target 1, no grad on scale
    target) + sliced Wasserstein-2 to standard Gaussian after scale normalization."""
    zf = z.reshape(z.shape[0], -1).float()
    s = zf.std(0, unbiased=False)
    scale_loss = F.relu(1.0 - s).square().mean()
    zn = (zf - zf.mean(0).detach()) / s.detach().clamp_min(1e-4)
    proj = zn @ dirs  # (B, K)
    sp = torch.sort(proj, dim=0).values
    shape_loss = (sp - q_norm.unsqueeze(1)).square().mean()
    return scale_loss + shape_loss


def sinkhorn_codes(logits, n_iter=5, eps=0.05):
    """Log-domain Sinkhorn-Knopp equipartition assignment q: rows sum to 1, cols sum to B/K.
    Fixed iteration count, no convergence branching -> CUDA Graph safe."""
    B, K = logits.shape
    log_a = logits / eps
    u = torch.zeros(B, 1, device=logits.device, dtype=logits.dtype)
    v = torch.zeros(1, K, device=logits.device, dtype=logits.dtype)
    log_bk = math.log(B / K)
    for _ in range(n_iter):
        u = -(torch.logsumexp(log_a + v.unsqueeze(0), dim=1, keepdim=True))
        v = -(torch.logsumexp(log_a + u, dim=0, keepdim=True)) + log_bk
    return torch.exp(log_a + u + v)


# ---------------------------------------------------------------------------
# Non-gradient ALFLB / VQ modules (buffers only -> excluded from optimizer)
# ---------------------------------------------------------------------------

class SlotALFLBVQ(nn.Module):
    """4 slots x 3 codes per slot. ALFLB bias selects code, STE quantizes value,
    EMA updates codebook. Loss itself contains ZERO auxiliary terms."""

    def __init__(self, k=4, l=8, n_codes=3, ema_decay=0.99):
        super().__init__()
        self.k, self.l, self.n_codes = k, l, n_codes
        self.ema_decay = ema_decay
        self.register_buffer('codebook', torch.randn(k, n_codes, l) * 0.5)
        self.register_buffer('bias', torch.zeros(k, n_codes))
        self.register_buffer('load_ema', torch.full((k, n_codes), 1.0 / n_codes))

    def forward(self, z, u_bias):
        # z: (B, k, l)
        zn = F.normalize(z.float(), dim=-1)
        cn = F.normalize(self.codebook.float(), dim=-1)
        logits = torch.einsum('bkl,kml->bkm', zn, cn)  # (B, k, M)
        idx = (logits.detach() + self.bias.unsqueeze(0)).argmax(-1)  # (B, k)
        oh = F.one_hot(idx, self.n_codes).float()  # (B, k, M)
        e = torch.einsum('bkm,kml->bkl', oh, self.codebook.float())
        z_q = z + (e - z).detach()  # straight-through estimator
        # Non-gradient EMA codebook update (masked for unused codes)
        counts = oh.sum(0)  # (k, M)
        sums = torch.einsum('bkm,bkl->kml', oh, z.detach().float())
        mean_s = sums / counts.unsqueeze(-1).clamp_min(1.0)
        mask = (counts > 0).float().unsqueeze(-1)
        self.codebook.mul_(self.ema_decay).add_((1 - self.ema_decay) * mean_s * mask + 0.0)
        # correct EMA for active codes: new = decay*old + (1-decay)*mean (only active)
        # (above line already multiplied all by decay; restore inactive via lerp is minor since ALFLB keeps all active)
        load = oh.mean(0).detach()
        self.load_ema.mul_(0.9).add_(0.1 * load)
        self.bias.add_(u_bias * torch.sign(1.0 / self.n_codes - self.load_ema))
        return z_q


class GlobalALFLBVQ(nn.Module):
    """81 global prototype codes over flattened 32-d latent with DeepSeek ALFLB bias."""

    def __init__(self, d=32, n_codes=81, ema_decay=0.99):
        super().__init__()
        self.d, self.n_codes, self.ema_decay = d, n_codes, ema_decay
        self.register_buffer('codebook', torch.randn(n_codes, d) * 0.5)
        self.register_buffer('bias', torch.zeros(n_codes))
        self.register_buffer('load_ema', torch.full((n_codes,), 1.0 / n_codes))

    def forward(self, z, u_bias):
        zf = z.reshape(z.shape[0], -1)
        zn = F.normalize(zf.float(), dim=-1)
        cn = F.normalize(self.codebook.float(), dim=-1)
        logits = zn @ cn.T  # (B, 81)
        idx = (logits.detach() + self.bias.unsqueeze(0)).argmax(-1)
        oh = F.one_hot(idx, self.n_codes).float()
        e = oh @ self.codebook.float()
        z_q = zf + (e - zf).detach()
        counts = oh.sum(0)
        sums = oh.T @ zf.detach().float()
        mean_s = sums / counts.unsqueeze(-1).clamp_min(1.0)
        mask = (counts > 0).float().unsqueeze(-1)
        cb_new = self.ema_decay * self.codebook + (1 - self.ema_decay) * mean_s
        self.codebook.copy_(torch.where(mask > 0, cb_new, self.codebook))
        load = oh.mean(0).detach()
        self.load_ema.mul_(0.9).add_(0.1 * load)
        self.bias.add_(u_bias * torch.sign(1.0 / self.n_codes - self.load_ema))
        return z_q.reshape(z.shape)


# Fix SlotALFLBVQ codebook EMA cleanly (same masked logic as Global)
def _slot_forward_fixed(self, z, u_bias):
    zn = F.normalize(z.float(), dim=-1)
    cn = F.normalize(self.codebook.float(), dim=-1)
    logits = torch.einsum('bkl,kml->bkm', zn, cn)
    idx = (logits.detach() + self.bias.unsqueeze(0)).argmax(-1)
    oh = F.one_hot(idx, self.n_codes).float()
    e = torch.einsum('bkm,kml->bkl', oh, self.codebook.float())
    z_q = z + (e - z).detach()
    counts = oh.sum(0)
    sums = torch.einsum('bkm,bkl->kml', oh, z.detach().float())
    mean_s = sums / counts.unsqueeze(-1).clamp_min(1.0)
    cb_new = self.ema_decay * self.codebook + (1 - self.ema_decay) * mean_s
    self.codebook.copy_(torch.where((counts > 0).unsqueeze(-1), cb_new, self.codebook))
    load = oh.mean(0).detach()
    self.load_ema.mul_(0.9).add_(0.1 * load)
    self.bias.add_(u_bias * torch.sign(1.0 / self.n_codes - self.load_ema))
    return z_q


SlotALFLBVQ.forward = _slot_forward_fixed


# ---------------------------------------------------------------------------
# Fast GPU evaluation (no sklearn CPU KMeans bottleneck in coarse screen)
# ---------------------------------------------------------------------------

@torch.no_grad()
def fast_eval_gpu(model, world, device, mpc_ep=96, n_cand=128):
    model.eval()
    xtr, _ = world.fixed_obs_batch(n_per_state=16, pool='train')
    xte, _ = world.fixed_obs_batch(n_per_state=8, pool='test')
    ztr = v.encode_flat(model, xtr, device=device, chunk=648).to(device)
    zte = v.encode_flat(model, xte, device=device, chunk=648).to(device)
    N = ztr.shape[0]
    ytr = torch.eye(81, device=device).repeat_interleave(len(ztr) // 81, dim=0)
    A = torch.cat([ztr, torch.ones(N, 1, device=device)], dim=1)
    Bmat = torch.cat([zte, torch.ones(len(zte), 1, device=device)], dim=1)
    R = 1e-2 * torch.eye(A.shape[1], device=device)
    R[-1, -1] = 0
    W = torch.linalg.solve(A.T @ A + R, A.T @ ytr)
    logits = (Bmat @ W)
    z_readout = float((logits.argmax(1) == torch.arange(81, device=device).repeat_interleave(8)).float().mean())
    fac_idx = torch.from_numpy(v.STATE_TABLE).long().to(device).repeat_interleave(16, dim=0)
    yfac = torch.zeros(N, 12, device=device)
    for fi in range(4):
        yfac[:, fi * 3:(fi + 1) * 3] = F.one_hot(fac_idx[:, fi], 3).float()
    Wf = torch.linalg.solve(A.T @ A + R, A.T @ yfac)
    fac_pred = (Bmat @ Wf).reshape(-1, 4, 3).argmax(-1)
    fac_true = torch.from_numpy(v.STATE_TABLE).long().to(device).repeat_interleave(8, dim=0)
    factor_acc = float((fac_pred == fac_true).float().mean())
    z3 = zte.reshape(81, 8, -1)
    mu_o = (z3.sum(1, keepdim=True) - z3) / 7.0
    cos = float(F.cosine_similarity(z3, mu_o, dim=-1).mean())
    erank = float(v.erank_np(zte.cpu().numpy()))
    z_mean = z3.mean(1).cpu().numpy()
    erank_c = float(v.erank_np(z_mean))
    plan = v.visual_mpc(model, world, n_ep=mpc_ep, n_cand=n_cand)['plan_succ']
    return dict(z_readout=round(z_readout, 4), factor_acc=round(factor_acc, 4),
                same_state_cos=round(cos, 4), erank=round(erank, 2),
                erank_centroid=round(erank_c, 2), plan_succ=round(plan, 4))


# ---------------------------------------------------------------------------
# Unified engine: ONE model, ONE optimizer, pre-captured CUDA Graphs per mode
# ---------------------------------------------------------------------------

class FastEngine:
    def __init__(self, device='cuda', batch_size=128, seed_init=0, lr=1e-3):
        self.device = torch.device(device)
        self.bs = batch_size
        self.lr = lr
        torch.manual_seed(seed_init)
        self.model = v.VisualPhaseJEPA(n_slots=4, l=8).to(self.device)
        self.swav_C = nn.Parameter(torch.randn(81, 32, device=self.device) * 0.05)
        # attach swav_C into a container so model.parameters() finds it? Keep separate list.
        self.slot_vq = SlotALFLBVQ(4, 8, 3).to(self.device)
        self.g_vq = GlobalALFLBVQ(32, 81).to(self.device)
        self.opt = torch.optim.AdamW(
            [p for p in self.model.parameters() if p.requires_grad] + [self.swav_C],
            lr=lr, weight_decay=1e-4, capturable=True, foreach=True)
        # Static buffers
        self.x_cur = torch.zeros(batch_size, 3, 32, 32, device=self.device)
        self.x_nxt = torch.zeros(batch_size, 3, 32, 32, device=self.device)
        self.a_buf = torch.zeros(batch_size, 4, device=self.device)
        self.w_main = torch.zeros((), device=self.device)
        self.u_bias = torch.zeros((), device=self.device)
        self.u_target = torch.zeros((), device=self.device)  # unused placeholder
        D = torch.randn(32, 64, device=self.device)
        self.cf_dirs = F.normalize(D, dim=0)
        self.knots05, self.phi05 = _generalized_gauss_cf_table(0.5, self.device)
        self.knots1, self.phi1 = _generalized_gauss_cf_table(1.0, self.device)
        self.vdirs = F.normalize(torch.randn(32, 64, device=self.device), dim=0)
        probs = (torch.arange(batch_size, device=self.device).float() + 0.5) / batch_size
        self.q_norm = torch.erfinv(2 * probs - 1) * math.sqrt(2.0)

        # Snapshot initial state for exact in-place reset between jobs
        self.init_model_sd = copy.deepcopy(self.model.state_dict())
        self.init_C = self.swav_C.detach().clone()
        self.init_sv_cb = self.slot_vq.codebook.clone()
        self.init_gv_cb = self.g_vq.codebook.clone()

        # Pre-generated state/action streams on GPU for zero-sync batch feeding
        g = torch.Generator(device='cpu').manual_seed(777)
        N_stream = 300000
        self.S_stream = torch.randint(0, 3, (N_stream, 4), generator=g).to(self.device)
        A_raw = torch.randint(0, 2, (N_stream, 4), generator=g).float()
        self.A_stream = A_raw.to(self.device)
        # precompute next states on GPU in chunks
        self.SN_stream = torch.empty_like(self.S_stream)
        for i in range(0, N_stream, 20000):
            self.SN_stream[i:i + 20000] = step_env(self.S_stream[i:i + 20000],
                                                   self.A_stream[i:i + 20000])
        self.pool_tr_flat = self_world.pool_train.reshape(-1, 3, 32, 32)
        self.pool_te_flat = self_world.pool_test.reshape(-1, 3, 32, 32)
        self.arange_bs = torch.arange(batch_size, device=self.device)

        # Capture all graphs once
        self.graphs = {}
        self._capture_all()

    def reset_state(self, init_seed=0):
        # Re-init model weights to a *given* seed's fresh initialization (in-place copy)
        torch.manual_seed(init_seed)
        fresh = v.VisualPhaseJEPA(n_slots=4, l=8)
        self.model.load_state_dict(fresh.state_dict())
        del fresh
        self.swav_C.data.copy_(self.init_C)
        self.slot_vq.codebook.copy_(self.init_sv_cb)
        self.slot_vq.bias.zero_()
        self.slot_vq.load_ema.fill_(1.0 / 3)
        self.g_vq.codebook.copy_(self.init_gv_cb)
        self.g_vq.bias.zero_()
        self.g_vq.load_ema.fill_(1.0 / 81)
        # In-place optimizer state reset (tensors captured in graph stay identical)
        for p in self.opt.param_groups[0]['params']:
            st = self.opt.state[p]
            if st:
                st['exp_avg'].zero_()
                st['exp_avg_sq'].zero_()
                st['step'].zero_()

    def feed_batch(self, step_idx, seed_offset=0):
        # Pure Python int index -> GPU slice views (no GPU->CPU sync at all)
        N = self.S_stream.shape[0] - self.bs
        start = ((step_idx * self.bs * 7 + seed_offset * 9973) % N)
        sb = self.S_stream[start:start + self.bs]
        sn = self.SN_stream[start:start + self.bs]
        views1 = ((step_idx * 37 + self.arange_bs) % 32)
        views2 = ((step_idx * 53 + 11 + self.arange_bs) % 32)
        sid = sb[:, 0] * 27 + sb[:, 1] * 9 + sb[:, 2] * 3 + sb[:, 3]
        snid = sn[:, 0] * 27 + sn[:, 1] * 9 + sn[:, 2] * 3 + sn[:, 3]
        self.x_cur.copy_(self.pool_tr_flat[sid * 32 + views1])
        self.x_nxt.copy_(self.pool_te_flat[snid * 32 + views2])
        self.a_buf.copy_(self.A_stream[start:start + self.bs])

    def _body(self, mode):
        self.opt.zero_grad(set_to_none=False)
        with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
            z0 = self.model.encode(self.x_cur)
            target = self.model.encode(self.x_nxt, target=True)
            mse1 = None
            if mode == 'alflb_slot':
                z_in = self.slot_vq(z0, self.u_bias)
                pred = self.model.cell(z_in, self.a_buf)
                loss = F.mse_loss(pred.float(), target.float().detach())
            elif mode == 'alflb81':
                z_in = self.g_vq(z0, self.u_bias)
                pred = self.model.cell(z_in, self.a_buf)
                loss = F.mse_loss(pred.float(), target.float().detach())
            else:
                pred = self.model.cell(z0, self.a_buf)
                mse1 = F.mse_loss(pred.float(), target.float().detach())
                loss = mse1
                if mode == 'nce':
                    loss = loss + self.w_main * predictive_infonce(pred, target, soft=False)
                elif mode == 'swav':
                    cn = F.normalize(self.swav_C.float(), dim=-1)
                    tflat = F.normalize(target.reshape(len(target), -1).float().detach(), dim=-1)
                    logits_t = tflat @ cn.T  # (B, 81)
                    q = sinkhorn_codes(logits_t / 0.2, n_iter=5, eps=0.05).detach()
                    pflat = F.normalize(pred.reshape(len(pred), -1).float(), dim=-1)
                    logits_p = pflat @ cn.T
                    ce = -(q * F.log_softmax(logits_p / 0.2, dim=1)).sum(1).mean()
                    loss = mse1 + self.w_main * ce
                elif mode == 'lpwm05':
                    loss = mse1 + self.w_main * cf_match_loss(z0, self.cf_dirs, self.knots05, self.phi05)
                elif mode == 'lpwm1':
                    loss = mse1 + self.w_main * cf_match_loss(z0, self.cf_dirs, self.knots1, self.phi1)
                elif mode == 'visreg':
                    loss = mse1 + self.w_main * visreg_loss(z0, self.vdirs, self.q_norm)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in self.model.parameters() if p.requires_grad] + [self.swav_C],
                                       2.0, foreach=True)
        self.opt.step()
        # Fast foreach EMA for target encoder
        with torch.no_grad():
            ps_e = [p for p in self.model.enc.parameters()]
            ps_t = [p for p in self.model.tenc.parameters()]
            torch._foreach_mul_(ps_t, 0.99)
            torch._foreach_add_(ps_t, ps_e, alpha=0.01)
        return loss

    def _capture_all(self):
        modes = ['bare', 'nce', 'swav', 'alflb_slot', 'alflb81', 'lpwm05', 'lpwm1', 'visreg']
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        for mode in modes:
            with torch.cuda.stream(s):
                for _ in range(5):
                    self.w_main.fill_(1.0)
                    self.u_bias.fill_(0.02)
                    self._body(mode)
            torch.cuda.current_stream().wait_stream(s)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                self._body(mode)
            self.graphs[mode] = g
        torch.cuda.synchronize()

    def run_job(self, job, world, eval_fn, seed=0, track=False):
        self.reset_state(init_seed=seed)
        t1_mode, w1, t1 = job['mode1'], job['w1'], job['t1']
        t2_mode, w2, t2 = job['mode2'], job['w2'], job['t2']
        u = job.get('u', 0.02)
        total = t1 + t2
        t_start = time.time()
        self.model.train()
        cur_graph = None
        for step in range(total):
            if step == t1 and t2 > 0:
                # Reset AdamW moments on objective switch (matches sustain/nucleation protocols)
                for p in self.opt.param_groups[0]['params']:
                    st = self.opt.state[p]
                    if st:
                        st['exp_avg'].zero_()
                        st['exp_avg_sq'].zero_()
                        st['step'].zero_()
            if step < t1:
                mode, w = t1_mode, w1
            else:
                mode, w = t2_mode, w2
            if mode != cur_graph:
                cur_graph = self.graphs[mode]
                self.model.train()
            self.w_main.fill_(float(w))
            self.u_bias.fill_(float(u))
            self.feed_batch(step, seed_offset=seed * 131 + job.get('salt', 0))
            cur_graph.replay()
        torch.cuda.synchronize()
        train_s = time.time() - t_start
        metrics = eval_fn(self.model, world)
        metrics.update(dict(tag=job['tag'], family=job['family'], seed=seed,
                            steps=total, train_s=round(train_s, 2)))
        return metrics


WORLD_CACHE = {}


def make_world(device):
    global self_world
    self_world = v.VisualTernaryWorld(device=device, n_pool=32)
    return self_world


# ---------------------------------------------------------------------------
# Job definitions
# ---------------------------------------------------------------------------

def coarse_jobs():
    jobs = []

    def add(tag, fam, m1, w1, t1, m2='bare', w2=0.0, t2=0, u=0.02):
        jobs.append(dict(tag=tag, family=fam, mode1=m1, w1=w1, t1=t1,
                         mode2=m2, w2=w2, t2=t2, u=u))

    # Matched baselines (1600 total steps)
    add('base_bare_1600', 'base', 'bare', 0.0, 1600)
    add('base_hnce_w1_1600', 'base', 'nce', 1.0, 1600)
    add('base_hnce_w1_s800_b800', 'base', 'nce', 1.0, 800, 'bare', 0.0, 800)
    add('base_hnce_w3_s800_b800', 'base', 'nce', 3.0, 800, 'bare', 0.0, 800)

    # A. SwAV Sinkhorn equipartition
    add('swav_w1_full', 'A_swav', 'swav', 1.0, 1600)
    add('swav_w3_full', 'A_swav', 'swav', 3.0, 1600)
    add('swav_w1_s800_b800', 'A_swav', 'swav', 1.0, 800, 'bare', 0.0, 800)
    add('swav_w3_s800_b800', 'A_swav', 'swav', 3.0, 800, 'bare', 0.0, 800)
    add('swav_w3_s400_b1200', 'A_swav', 'swav', 3.0, 400, 'bare', 0.0, 1200)
    add('swav_w10_s800_b800', 'A_swav', 'swav', 10.0, 800, 'bare', 0.0, 800)

    # B. DeepSeek ALFLB (zero auxiliary loss, pure MSE)
    add('alflb_slot_u005', 'B_alflb', 'alflb_slot', 0.0, 1600, u=0.005)
    add('alflb_slot_u02', 'B_alflb', 'alflb_slot', 0.0, 1600, u=0.02)
    add('alflb_slot_u05', 'B_alflb', 'alflb_slot', 0.0, 1600, u=0.05)
    add('alflb_slot_u10', 'B_alflb', 'alflb_slot', 0.0, 1600, u=0.1)
    add('alflb81_u01', 'B_alflb', 'alflb81', 0.0, 1600, u=0.01)
    add('alflb81_u05', 'B_alflb', 'alflb81', 0.0, 1600, u=0.05)

    # C. LpWM sparse CF & VISReg
    add('lpwm05_w01_full', 'C_reg', 'lpwm05', 0.1, 1600)
    add('lpwm05_w05_full', 'C_reg', 'lpwm05', 0.5, 1600)
    add('lpwm1_w01_full', 'C_reg', 'lpwm1', 0.1, 1600)
    add('lpwm05_w05_s800_b800', 'C_reg', 'lpwm05', 0.5, 800, 'bare', 0.0, 800)
    add('lpwm05_w01_s800_b800', 'C_reg', 'lpwm05', 0.1, 800, 'bare', 0.0, 800)
    add('visreg_w01_full', 'C_reg', 'visreg', 0.1, 1600)
    add('visreg_w05_full', 'C_reg', 'visreg', 0.5, 1600)
    add('visreg_w05_s800_b800', 'C_reg', 'visreg', 0.5, 800, 'bare', 0.0, 800)
    return jobs


def scale_job_to_3000(job):
    out = dict(job)
    tot = job['t1'] + job['t2']
    if tot == 1600 and job['t2'] > 0:
        out['t1'] = int(round(job['t1'] * 3000 / 1600))
        out['t2'] = 3000 - out['t1']
    else:
        out['t1'] = 3000 if job['t2'] == 0 else job['t1']
        out['t2'] = job['t2'] if job['t2'] != 0 else 0
    out['tag'] = job['tag'] + '_3000'
    return out


def select_stage2(rows):
    nonbase = [r for r in rows if r['family'] != 'base']

    def score(r):
        return 0.5 * r['plan_succ'] + 0.5 * r['z_readout']

    picks = []
    seen = set()
    # Winner of each family A, B, C
    for fam in ['A_swav', 'B_alflb', 'C_reg']:
        fr = sorted([r for r in nonbase if r['family'] == fam], key=score, reverse=True)
        if fr:
            picks.append(fr[0]['tag'])
            seen.add(fr[0]['tag'])
    # Best non-annealed (from-scratch single-phase) method in A/B/C (tests pure anti-collapse!)
    cmap = {j['tag']: j for j in coarse_jobs()}
    full_only = sorted([r for r in nonbase if cmap[r['tag']]['t2'] == 0], key=score, reverse=True)
    if full_only and full_only[0]['tag'] not in seen:
        picks.append(full_only[0]['tag'])
        seen.add(full_only[0]['tag'])
    # Best overall non-base
    best_all = sorted(nonbase, key=score, reverse=True)[0]['tag']
    if best_all not in seen:
        picks.append(best_all)
        seen.add(best_all)
    out_jobs = [scale_job_to_3000(cmap[t]) for t in picks]
    # Matched references at 3000 steps: hnce w3 1000->bare 2000 (known recipe scaled) and bare 3000
    out_jobs.append(dict(tag='ref_hnce_w3_s1000_b2000', family='ref', mode1='nce', w1=3.0, t1=1000,
                         mode2='bare', w2=0.0, t2=2000, u=0.02))
    out_jobs.append(dict(tag='ref_hnce_w3_s300_b2700', family='ref', mode1='nce', w1=3.0, t1=300,
                         mode2='bare', w2=0.0, t2=2700, u=0.02))
    out_jobs.append(dict(tag='base_hnce_w1_3000', family='base', mode1='nce', w1=1.0, t1=3000,
                         mode2='bare', w2=0.0, t2=0, u=0.02))
    return out_jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--out-dir', default='results/visual_industry')
    ap.add_argument('--stage1-only', action='store_true')
    ap.add_argument('--stage2-only', action='store_true')
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True

    world = make_world(str(device))
    t_init = time.time()
    eng = FastEngine(device=str(device), batch_size=128, seed_init=0, lr=1e-3)
    print(f'[init] model + 8 CUDA Graphs captured in {time.time()-t_init:.1f}s', flush=True)

    # Stage 1
    cjobs = coarse_jobs()
    p1 = out_dir / 'industry_stage1.json'
    if args.stage2_only and p1.exists():
        s1_rows = json.loads(p1.read_text(encoding='utf-8'))
        print(f'[S1 skip] loaded {len(s1_rows)} saved rows from {p1}', flush=True)
    else:
        s1_rows = []
        t_s1 = time.time()
        for i, job in enumerate(cjobs):
            t0 = time.time()
            r = eng.run_job(job, world, lambda m, w: fast_eval_gpu(m, w, device), seed=0)
            s1_rows.append(r)
            p1.write_text(json.dumps(s1_rows, indent=2), encoding='utf-8')
            print(f"[S1 {i+1:2d}/{len(cjobs)}] {job['tag']:28s} read={r['z_readout']:.3f} fac={r['factor_acc']:.3f} "
                  f"plan={r['plan_succ']:.3f} cos={r['same_state_cos']:.3f} ec={r['erank_centroid']:5.2f} "
                  f"({r['train_s']:.1f}s train, {time.time()-t0:.1f}s tot)", flush=True)
        print(f'[S1 done] {len(cjobs)} configs in {(time.time()-t_s1)/60:.2f} min', flush=True)

    if args.stage1_only:
        return

    # Stage 2
    s2_jobs = select_stage2(s1_rows)
    s2_rows = []
    p2 = out_dir / 'industry_stage2.json'
    t_s2 = time.time()

    def full_eval(m, w):
        return v.evaluate_visual_model(m, w, device=device, do_plan=True, mpc_ep=128, n_cand=256)

    total_s2 = len(s2_jobs) * 3
    k = 0
    for job in s2_jobs:
        for seed in [0, 1, 2]:
            k += 1
            t0 = time.time()
            r = eng.run_job(job, world, full_eval, seed=seed)
            s2_rows.append(r)
            p2.write_text(json.dumps(s2_rows, indent=2), encoding='utf-8')
            print(f"[S2 {k:2d}/{total_s2}] {job['tag']:32s} s{seed} read={r['z_readout']:.3f} "
                  f"plan={r['plan_succ']:.3f} kt={r['k_topo']:.1f} ari={r['km_ari']:.3f} "
                  f"cos={r['same_state_cos']:.3f} ec={r['erank_centroid']:.2f} "
                  f"({time.time()-t0:.1f}s)", flush=True)
    print(f'[S2 done] {total_s2} runs in {(time.time()-t_s2)/60:.2f} min', flush=True)

    # Aggregate summary
    import collections
    agg = collections.defaultdict(list)
    for r in s2_rows:
        agg[r['tag']].append(r)
    summary = []
    for tag, rs in agg.items():
        summary.append(dict(
            tag=tag, family=rs[0]['family'], n_seeds=len(rs),
            plan_mean=round(float(np.mean([x['plan_succ'] for x in rs])), 4),
            plan_std=round(float(np.std([x['plan_succ'] for x in rs])), 4),
            plan_1_count=sum(x['plan_succ'] >= 0.99 for x in rs),
            read_mean=round(float(np.mean([x['z_readout'] for x in rs])), 4),
            kt_mean=round(float(np.mean([x['k_topo'] for x in rs])), 1),
            kt_vals=[round(x['k_topo'], 1) for x in rs],
            ari_mean=round(float(np.mean([x['km_ari'] for x in rs])), 4),
            ec_mean=round(float(np.mean([x['erank_centroid'] for x in rs])), 2),
            r2_mean=round(float(np.mean([x['g_add_r2'] for x in rs])), 4),
            ov_mean=round(float(np.mean([x['g_overlap'] for x in rs])), 4),
            cos_mean=round(float(np.mean([x['same_state_cos'] for x in rs])), 4),
        ))
    summary.sort(key=lambda d: (d['plan_mean'], d['read_mean']), reverse=True)
    (out_dir / 'industry_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print('\n=== FINAL STAGE-2 SUMMARY (3000 steps, 3 seeds) ===', flush=True)
    for s in summary:
        print(f"{s['tag']:32s} plan={s['plan_mean']:.3f}±{s['plan_std']:.3f} (1.0x{s['plan_1_count']}/3) "
              f"read={s['read_mean']:.3f} kt={s['kt_vals']} ari={s['ari_mean']:.3f} r2={s['r2_mean']:.3f}", flush=True)


self_world = None
if __name__ == '__main__':
    main()
