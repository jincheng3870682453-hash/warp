"""Unified pure-MSE causal lab: near-identity bilinear residual predictors (L6 scaffold), clean wirings.

Combines:
- Action-local button visibility (isolates factor specialization: wall 1)
- Cross-view mutual prediction (filters private smooth background: wall 2)

Predictor for target slot i uses near-identity init (base=I, effects=0, offsets=0), variants:
- wiring 'ownZ_ownA': slot i gets (z_src[:, i], a_i)
- wiring 'allZ_ownA': slot i gets (flatten(z_src all slots), a_i)   [button-local, feature-free]
- wiring 'allZ_allA': slot i gets (flatten(z_src all slots), all a) [control: full visibility]
Target mode:
- 'self': predict EMA target of SAME view's next latent slot i
- 'cross': predict EMA target of OTHER view's next latent slot i (bidirectional both directions)

All pure MSE + EMA. Zero contrastive, zero VICReg/whitening, zero sparsity penalty.
Metrics:
- Strict per-slot probe current-state readout (z_exact) and 1-step predicted-latent readout (p_exact via target probes)
- Probe-free counterfactual single-knob intervention selectivity (diagonal sensitivity share)
- Private background leakage R2 (decoy_r2) from each view's latents
- 8-step open-loop rollout? Evaluated via cross-view multi-step? Use iterative local predictor for 'self';
  for cross view, measure horizon-h direct prediction via auxiliary ridge map from z_hat? Keep clean: also
  evaluate iterative rollout in TARGET view space using model's own cross predictor (A->B iterates in B? predictor maps src->tgt so space changes each step; instead train/roll in fixed target latent space using a self-space transition map? Simpler and clean: report 1-step cross accuracy + multi-horizon accuracy using direct linear ridge readout from model's predicted target-latent after iterating a separately learned latent self-map? Skip misleading multi-step: evaluate 1-step and 2-view cross consistency + intervention selectivity + decoy R2 cleanly).
"""
import argparse
import copy
import json
import math
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import sys
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'research'))
from youth_palace_lab import K, N_STATE, BASE_RULES, RULES, ridge_fit, make_q, obs_from_sid, make_probe_bundle, readout_from_z
from local_causal_slots import LocalSlotEncoder


class CleanDualWorld:
    def __init__(self, beta_bg=1.0, d_bg=4, obs_dim=32, rho=0.96, n_steps=70000,
                 ws=321, bg_seed=654, nonlinear=False, shared_bg=False):
        self.device = 'cuda'
        self.beta_bg = beta_bg
        self.rho = rho
        rng = np.random.default_rng(ws)
        rng_b = np.random.default_rng(bg_seed)
        # State trajectory under self-issued binary buttons b_t in {0,1}^4
        s = rng.integers(0, 3, size=K)
        s_seq = np.zeros((n_steps, K), dtype=np.int64)
        b_seq = np.zeros((n_steps, K), dtype=np.float32)
        for t in range(n_steps):
            b = rng.integers(0, 2, size=K)
            s_seq[t] = s
            b_seq[t] = b
            for i in range(K):
                s[i] = int(RULES[BASE_RULES[i]](int(s[i]), int(b[i])))
        self.s = torch.as_tensor(s_seq, dtype=torch.long, device='cuda')
        self.b = torch.as_tensor(b_seq, dtype=torch.float32, device='cuda')
        sid = np.ravel_multi_index(s_seq.T, (3, 3, 3, 3))
        oh = np.eye(N_STATE, dtype=np.float32)[s_seq]  # (N,4,3)
        oh_flat = oh.reshape(n_steps, -1)  # (N,12)
        # Signal mixing matrices (12 -> obs_dim)
        PA = rng.normal(0, 1.0 / math.sqrt(12), (12, obs_dim)).astype(np.float32)
        PB = rng.normal(0, 1.0 / math.sqrt(12), (12, obs_dim)).astype(np.float32)
        sA = oh_flat @ PA
        sB = oh_flat @ PB
        if nonlinear:
            sA = np.tanh(sA * 2.0)
            sB = np.tanh(sB * 2.0)
        mA, sdA = sA.mean(0), sA.std(0) + 1e-6
        mB, sdB = sB.mean(0), sB.std(0) + 1e-6
        sA = (sA - mA) / sdA
        sB = (sB - mB) / sdB

        def ar1():
            g = np.zeros((n_steps, d_bg), dtype=np.float32)
            cur = rng_b.normal(0, 1, d_bg)
            sc = math.sqrt(1 - rho ** 2)
            for t in range(n_steps):
                g[t] = cur
                cur = rho * cur + sc * rng_b.normal(0, 1, d_bg)
            return (g - g.mean(0)) / (g.std(0) + 1e-6)

        gA_raw = ar1()
        gB_raw = ar1() if not shared_bg else gA_raw.copy()
        WA = rng_b.normal(0, 1.0 / math.sqrt(d_bg), (d_bg, obs_dim)).astype(np.float32)
        WB = rng_b.normal(0, 1.0 / math.sqrt(d_bg), (d_bg, obs_dim)).astype(np.float32)
        self.gA_raw = torch.as_tensor(gA_raw, dtype=torch.float32, device='cuda')
        self.gB_raw = torch.as_tensor(gB_raw, dtype=torch.float32, device='cuda')
        self.gA_proj = self.gA_raw @ torch.as_tensor(WA, device='cuda')
        self.gB_proj = self.gB_raw @ torch.as_tensor(WB, device='cuda')
        self.xA = torch.as_tensor(sA, dtype=torch.float32, device='cuda') + beta_bg * self.gA_proj
        self.xB = torch.as_tensor(sB, dtype=torch.float32, device='cuda') + beta_bg * self.gB_proj
        self.shared_bg = shared_bg
        # Exact clean signal tables for all 81 states (in canonical state_id order) for probe-free intervention test
        s_tab = np.array(np.meshgrid(*[np.arange(3)] * 4, indexing='ij')).reshape(4, -1).T
        oh_t = np.eye(N_STATE, dtype=np.float32)[s_tab].reshape(81, -1)
        sA_t = oh_t @ PA
        sB_t = oh_t @ PB
        if nonlinear:
            sA_t = np.tanh(sA_t * 2.0)
            sB_t = np.tanh(sB_t * 2.0)
        self.sig81_A = torch.as_tensor((sA_t - mA) / sdA, dtype=torch.float32, device='cuda')
        self.sig81_B = torch.as_tensor((sB_t - mB) / sdB, dtype=torch.float32, device='cuda')

    def clean_latent_x(self, S_np, view='A'):
        # For intervention selectivity measure: encode clean signal without decoy using same observation mapping?
        # Encoder weights apply to x; feed clean component estimated from model-independent fixed basis:
        pass


class NearIdentSlotPredictor(nn.Module):
    """Bilinear action-conditioned predictor with near-identity residual init (A=I, B=0, offsets=0).

    out_i = A_i z_feat_i + sum_{j in allowed actions} a_j * (B_ij z_feat_i + bias_ij)
    This expresses multiplicative state-action coupling (modular wrap / rotation per action), unlike W z + c a.
    """
    def __init__(self, k, l, wiring):
        super().__init__()
        self.k, self.l, self.wiring = k, l, wiring
        self.na = 1 if wiring.endswith('ownA') else k
        self.z_dim = l if wiring.startswith('ownZ') else k * l
        A_init = torch.zeros(k, l, self.z_dim)
        for i in range(k):
            if wiring.startswith('ownZ'):
                A_init[i] = torch.eye(l)
            else:
                # identity on own slot block
                A_init[i, :, i * l:(i + 1) * l] = torch.eye(l)
        self.A = nn.Parameter(A_init)
        self.B = nn.Parameter(torch.zeros(k, self.na, l, self.z_dim))
        self.offsets = nn.Parameter(torch.zeros(k, self.na, l))

    def forward(self, z, a):
        # z: (B,k,l), a: (B,k)
        B = len(z)
        if self.z_dim == self.l:
            z_feat = z  # (B,k,l)
        else:
            z_feat = z.reshape(B, 1, self.z_dim).expand(-1, self.k, -1)  # (B,k,k*l)
        base_out = torch.einsum('bsu,smu->bsm', z_feat, self.A)
        if self.na == 1:
            a_loc = a[:, :, None]  # (B,k,1)
        else:
            a_loc = a.unsqueeze(1).expand(-1, self.k, -1)  # (B,k,k)
        per_a = torch.einsum('bsu,samu->bsam', z_feat, self.B) + self.offsets.unsqueeze(0)  # (B,s,a,m)
        return base_out + (per_a * a_loc[:, :, :, None]).sum(dim=2)


class DualModel(nn.Module):
    def __init__(self, obs_dim, l, wiring, mode, ema=0.99):
        super().__init__()
        self.k, self.l, self.ema, self.mode = K, l, ema, mode
        self.pred_kind = 'mono_mlp'
        self.encA = LocalSlotEncoder(K, obs_dim, l)
        self.encB = LocalSlotEncoder(K, obs_dim, l)
        self.tA = copy.deepcopy(self.encA)
        self.tB = copy.deepcopy(self.encB)
        for m in (self.tA, self.tB):
            for p in m.parameters():
                p.requires_grad_(False)
        self.predAB = NearIdentSlotPredictor(K, l, wiring)
        self.predBA = NearIdentSlotPredictor(K, l, wiring)
        self.predAA = NearIdentSlotPredictor(K, l, wiring)
        self.predBB = NearIdentSlotPredictor(K, l, wiring)

    def encode_view(self, x, view, target=False):
        if view == 'A':
            return (self.tA if target else self.encA)(x)
        return (self.tB if target else self.encB)(x)

    def predict_view(self, z, a, direction='AB'):
        if self.mode == 'cross':
            return self.predAB(z, a) if direction == 'AB' else self.predBA(z, a)
        else:
            return self.predAA(z, a) if direction == 'AB' else self.predBB(z, a)

    @torch.no_grad()
    def ema_update(self):
        for e, t in ((self.encA, self.tA), (self.encB, self.tB)):
            for p, tp in zip(e.parameters(), t.parameters()):
                tp.mul_(self.ema).add_(p, alpha=1.0 - self.ema)


class W:
    def __init__(self, model, view):
        self.model, self.view, self.l, self.pred_kind = model, view, model.l, 'mono_mlp'

    def encode(self, x, target=False):
        return self.model.encode_view(x, self.view, target=target)

    def parameters(self):
        return self.model.parameters()


def evaluate_view(model, world, src_view='A', start=45000, train_n=2000, n_eval=3000):
    device = next(model.parameters()).device
    # Target encoder space that the predictor actually predicts:
    # cross mode predicts OTHER view's latent; self mode predicts SAME view's latent.
    tgt_view = ('B' if src_view == 'A' else 'A') if model.mode == 'cross' else src_view
    direction = 'AB' if src_view == 'A' else 'BA'
    s_np = world.s.cpu().numpy()

    # Probes for target-view CURRENT latents (used to read cross-predicted target latents)
    idx_tr = torch.arange(start, start + train_n, device=device)
    with torch.no_grad():
        zt_tr = model.encode_view(world.xB[idx_tr] if tgt_view == 'B' else world.xA[idx_tr], tgt_view, target=True)
        zs_tr = model.encode_view(world.xA[idx_tr] if src_view == 'A' else world.xB[idx_tr], src_view, target=False)
    zt_np = zt_tr.cpu().numpy().astype(np.float64)
    zs_np = zs_tr.cpu().numpy().astype(np.float64)
    s_tr = s_np[start:start + train_n]

    # Build probe bundle on target view for cross-pred readout, and on source view for source readout
    def probes_for(z_tr_np):
        k = K
        pr = np.zeros((k, k, model.l + 1, N_STATE))
        r2 = np.zeros((k, k))
        for i in range(k):
            xi = np.concatenate([z_tr_np[:, i], np.ones((len(z_tr_np), 1))], 1)
            for j in range(k):
                w = ridge_fit(z_tr_np[:, i], np.eye(N_STATE)[s_tr[:, j]])
                pr[i, j] = w
                y = np.eye(N_STATE)[s_tr[:, j]]
                r2[i, j] = 1 - ((xi @ w - y) ** 2).sum() / max(((y - y.mean(0)) ** 2).sum(), 1e-12)
        import itertools
        best_perm = max(itertools.permutations(range(k)), key=lambda p: sum(r2[i, p[i]] for i in range(k)))
        s2f = [0] * k
        for i, j in enumerate(best_perm):
            s2f[j] = i
        return pr, r2, s2f

    t_pr, t_r2, t_s2f = probes_for(zt_np)
    s_pr, s_r2, s_s2f = probes_for(zs_np)

    idx_ev = torch.arange(start + train_n, start + train_n + n_eval, device=device)
    s_ev = s_np[start + train_n:start + train_n + n_eval]
    x_src_ev = world.xA[idx_ev] if src_view == 'A' else world.xB[idx_ev]
    x_src_prev = world.xA[idx_ev - 1] if src_view == 'A' else world.xB[idx_ev - 1]
    with torch.no_grad():
        z_src_cur = model.encode_view(x_src_ev, src_view, target=False)
        z_hat = model.predict_view(model.encode_view(x_src_prev, src_view), world.b[idx_ev - 1], direction)
    z_cur_np = z_src_cur.cpu().numpy().astype(np.float64)
    z_hat_np = z_hat.cpu().numpy().astype(np.float64)

    def score_with(pr, s2f, z_np, labels):
        out_pr = np.zeros((len(z_np), K, N_STATE))
        r2m = np.zeros((K, K))
        for i in range(K):
            xi = np.concatenate([z_np[:, i], np.ones((len(z_np), 1))], 1)
            for j in range(K):
                r2m[i, j] = 1 - ((xi @ pr[i, j] - np.eye(N_STATE)[labels[:, j]]) ** 2).sum() / max(((np.eye(N_STATE)[labels[:, j]] - np.eye(N_STATE)[labels[:, j]].mean(0)) ** 2).sum(), 1e-12)
        for f in range(K):
            i = s2f[f]
            out_pr[:, f] = np.concatenate([z_np[:, i], np.ones((len(z_np), 1))], 1) @ pr[i, f]
        return float((out_pr.argmax(-1) == labels).all(1).mean()), r2m

    z_ex, rz = score_with(s_pr, s_s2f, z_cur_np, s_ev)
    # For predicted latents: read through TARGET probes (same space as predictor target!)
    p_ex, rp = score_with(t_pr, t_s2f, z_hat_np, s_ev)
    # compute source cross-factor off R2 from rz matrix using source assignment
    z_off = float(np.mean([rz[i, j] for i in range(K) for j in range(K) if i != s_s2f[j]]))
    z_diag = float(np.mean([rz[s_s2f[f], f] for f in range(K)]))

    # Probe-free counterfactual sensitivity on CLEAN signal (strip background by subtracting known? Never subtract ground-truth in model!
    # Instead generate clean signal component directly from fixed mixing matrices? We can pass raw signal table computed without bg:
    # Store clean signal tables in world for probe-free evaluation (test-only signal without decoy).
    # Clean signal table: recompute with exact trajectory mean/std normalization stored on world
    x_clean = world.sig81_A if src_view == 'A' else world.sig81_B
    # s states for clean table: compute directly from state_table all 81 states
    s_tab = np.array(np.meshgrid(*[np.arange(3)] * 4, indexing='ij')).reshape(4, -1).T  # (81,4)
    s_base = s_tab  # all 81 states exact enumeration!
    sens = np.zeros((K, K))
    with torch.no_grad():
        z_all = model.encode_view(x_clean, src_view).cpu().numpy()
    # map state s_tab -> row in x_clean (x_clean built in sid order)
    for j in range(K):
        s_mod = s_base.copy()
        s_mod[:, j] = (s_mod[:, j] + 1) % 3
        sid_mod = np.ravel_multi_index(s_mod.T, (3, 3, 3, 3))
        sens[:, j] = np.linalg.norm(z_all[sid_mod] - z_all, axis=-1).mean(0)
    s2f = s_s2f
    sens_sel = float(np.mean([sens[s2f[f], f] ** 2 / max((sens[s2f[f]] ** 2).sum(), 1e-12) for f in range(K)]))
    sens_other = float(np.mean([sens[i, j] for i in range(K) for j in range(K) if i != s_s2f[j]]))

    # Private background R2 from source encoder latents (half train / half test)
    g_raw = world.gA_raw if src_view == 'A' else world.gB_raw
    g_tr = g_raw[start:start + train_n].cpu().numpy()
    g_ev = g_raw[start + train_n:start + train_n + n_eval].cpu().numpy()
    zf_tr = z_src_tr_flat(zs_np)
    zf_ev = z_cur_np.reshape(len(z_cur_np), -1)
    Wg = ridge_fit(zf_tr, g_tr)
    pg = np.concatenate([zf_ev, np.ones((len(zf_ev), 1))], 1) @ Wg
    dec_r2 = float(1 - ((pg - g_ev) ** 2).sum() / max(((g_ev - g_ev.mean(0)) ** 2).sum(), 1e-12))

    return dict(z_ex=round(z_ex, 4), p_ex=round(p_ex, 4), z_diag_r2=round(z_diag, 4), z_off_r2=round(z_off, 4),
                sens_sel=round(sens_sel, 4), sens_other=round(sens_other, 4), dec_r2=round(dec_r2, 4))


def z_src_tr_flat(zs_np):
    return zs_np.reshape(len(zs_np), -1)


def world_clean_signals(world):
    # reconstruct clean signal component of world.xA / world.xB from their exact construction:
    # Since x = signal + beta_bg * g_proj, and we know signal has unit per-coord std on training array, we can precompute clean arrays on world
    if not hasattr(world, '_xA_clean'):
        world._xA_clean = world.xA - world.beta_bg * world.gA_proj
        world._xB_clean = world.xB - world.beta_bg * world.gB_proj
    return world._xA_clean, world._xB_clean


def run_u_job(job, device='cuda'):
    t0 = time.time()
    seed = int(job.get('seed', 0))
    torch.manual_seed(seed)
    np.random.seed(seed)
    beta_bg = float(job.get('beta_bg', 1.0))
    l = int(job.get('l', 4))
    wiring = job.get('wiring', 'ownZ_ownA')
    mode = job.get('mode', 'cross')
    T = int(job.get('T', 4000))
    ema = float(job.get('ema', 0.99))
    lr = float(job.get('lr', 2e-3))

    world = CleanDualWorld(beta_bg=beta_bg, d_bg=int(job.get('d_bg', 4)), obs_dim=32,
                           rho=float(job.get('rho', 0.96)), nonlinear=bool(job.get('nonlinear', False)),
                           shared_bg=bool(job.get('shared_bg', False)), ws=job.get('ws', 321), bg_seed=job.get('bg_seed', 654))
    model = DualModel(32, l, wiring, mode, ema=ema).to(device)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.0)
    for step in range(1, T + 1):
        idx = torch.randint(50, 44000, (128,), device=device)
        a_t = world.b[idx]
        loss = 0.0
        n_term = 0
        for sv, tv in (('A', 'B'), ('B', 'A')):
            if mode in ('cross', 'both'):
                z_src = model.encode_view(world.xA[idx] if sv == 'A' else world.xB[idx], sv)
                with torch.no_grad():
                    zt = model.encode_view(world.xB[idx + 1] if tv == 'B' else world.xA[idx + 1], tv, target=True)
                zh = model.predict_view(z_src, a_t, 'AB' if sv == 'A' else 'BA')
                loss = loss + F.mse_loss(zh, zt)
                n_term += 1
            if mode == 'self':
                z_src = model.encode_view(world.xA[idx] if sv == 'A' else world.xB[idx], sv)
                with torch.no_grad():
                    zt = model.encode_view(world.xA[idx + 1] if sv == 'A' else world.xB[idx + 1], sv, target=True)
                zh = model.predict_view(z_src, a_t, 'AB' if sv == 'A' else 'BA')
                loss = loss + F.mse_loss(zh, zt)
                n_term += 1
        loss = loss / max(n_term, 1)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        model.ema_update()

    model.eval()
    evA = evaluate_view(model, world, 'A')
    evB = evaluate_view(model, world, 'B')
    out = dict(mode=mode, beta_bg=beta_bg, l=l, wiring=wiring, T=T, ema=ema, seed=seed,
               nonlinear=job.get('nonlinear', False), shared_bg=job.get('shared_bg', False),
               z_ex=round(0.5 * (evA['z_ex'] + evB['z_ex']), 4),
               p_ex=round(0.5 * (evA['p_ex'] + evB['p_ex']), 4),
               z_diag_r2=round(0.5 * (evA['z_diag_r2'] + evB['z_diag_r2']), 4),
               z_off_r2=round(0.5 * (evA['z_off_r2'] + evB['z_off_r2']), 4),
               sens_sel=round(0.5 * (evA['sens_sel'] + evB['sens_sel']), 4),
               sens_other=round(0.5 * (evA['sens_other'] + evB['sens_other']), 4),
               dec_r2=round(0.5 * (evA['dec_r2'] + evB['dec_r2']), 4),
               wall_s=round(time.time() - t0, 1))
    return out


def _worker(job):
    torch.cuda.init()
    try:
        r = run_u_job(job)
        r['job'] = job
        return r
    except Exception:
        import traceback
        return dict(error=traceback.format_exc(), job=job)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', default='smoke')
    ap.add_argument('--out', default='results/first_principles/u_smoke.json')
    ap.add_argument('--workers', type=int, default=4)
    args = ap.parse_args()
    jobs = []
    if args.stage == 'smoke':
        for mode in ['self', 'cross']:
            for wiring in ['ownZ_ownA', 'allZ_ownA']:
                for beta_bg in [0.0, 1.0]:
                    jobs.append(dict(mode=mode, wiring=wiring, beta_bg=beta_bg, l=4, T=3000, seed=0))
    elif args.stage == 's1_unified':
        for beta_bg in [0.0, 1.0, 2.0]:
            for mode in ['cross', 'self']:
                for wiring in ['ownZ_ownA', 'allZ_ownA', 'allZ_allA']:
                    for seed in range(4):
                        jobs.append(dict(mode=mode, wiring=wiring, beta_bg=beta_bg, l=4, T=5000, seed=seed))
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows = json.loads(out_path.read_text(encoding='utf-8')) if out_path.exists() else []
    done = {json.dumps(r['job'], sort_keys=True) for r in rows if 'job' in r and 'error' not in r}
    rows = [r for r in rows if 'error' not in r]
    todo = [j for j in jobs if json.dumps(j, sort_keys=True) not in done]
    print(f'Stage {args.stage}: total={len(jobs)} todo={len(todo)}', flush=True)
    ctx = mp.get_context('spawn')
    with ctx.Pool(args.workers) as pool:
        for i, r in enumerate(pool.imap_unordered(_worker, todo), 1):
            rows.append(r)
            tmp = out_path.with_suffix('.tmp')
            tmp.write_text(json.dumps(rows, indent=1), encoding='utf-8')
            tmp.replace(out_path)
            if 'error' in r:
                print(f'[{i}/{len(todo)}] ERROR {r["error"][-500:]}', flush=True)
            else:
                print(f'[{args.stage} {i}/{len(todo)}] {r["mode"]} bg={r["beta_bg"]} {r["wiring"]} l={r["l"]} s={r["seed"]} | '
                      f'z={r["z_ex"]:.3f} p={r["p_ex"]:.3f} zOff={r["z_off_r2"]:.3f} sensSel={r["sens_sel"]:.3f} decR2={r["dec_r2"]:.3f} ({r["wall_s"]}s)', flush=True)


if __name__ == '__main__':
    main()
