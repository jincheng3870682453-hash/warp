"""Learnable actuator-to-room assignment via Sinkhorn bijection + local button prediction (pure MSE).

No hardcoded room i <-> button i wiring. A learnable logits matrix G (K_slot x K_button) is converted to a
near-permutation routing matrix P via Sinkhorn normalization with annealed temperature. Slot s receives ONLY
the routed button vector a_eff_s = sum_k P[s, k] a_k (a single button after convergence), and source features
(either own slot z_s for 'ownZ' or all slots z for 'allZ').

Modes:
- 'self': same-view local next-state prediction (pure MSE + EMA)
- 'cross': cross-view mutual next-state prediction (A predicts B, B predicts A) with SHARED routing matrix P
           (so actuator ownership is defined once for the body, shared across sensory views! A shared body schema!)

Pure MSE + EMA. Zero contrastive, zero VICReg/whitening, zero group-lasso.

Metrics:
- z_ex (source current-state per-slot factor readout), pred_ex (mode-appropriate predicted-latent factor accuracy)
- probe-free counterfactual intervention selectivity sens_sel & sens_other
- private background leakage decoy_r2
- assignment quality: hard Hungarian/argmax match rate of learned P rows to true factor buttons (diagnostic only)
"""
import argparse
import copy
import itertools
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
ROOT = Path(__file__).resolve().parents[2]
from research.control.youth_palace_lab import K, N_STATE, BASE_RULES, ridge_fit, build_walk_windows, obs_from_sid, next_sid_lookup
from research.control.local_causal_slots import LocalSlotEncoder, build_slot_world_pairs
from research.control.two_view_local_slots import make_orth_q, fit_probes, score_latents, S_TAB


def sinkhorn(logits, tau=0.1, iters=8):
    logp = logits / tau
    for _ in range(iters):
        logp = logp - torch.logsumexp(logp, dim=1, keepdim=True)
        logp = logp - torch.logsumexp(logp, dim=0, keepdim=True)
    return logp.exp()


class RoutedBilinearPredictor(nn.Module):
    """Bilinear near-identity slot predictors that consume routed button signals (B, K_slot, n_a_eff).

    With 'route', each slot s gets scalar effective action a_eff[:, s] (near one-hot routed button).
    For general case also allow vector action a_eff of dim K_action via projection matrix.
    """
    def __init__(self, k, l, src_kind='allZ', action_dim=1):
        super().__init__()
        self.k, self.l, self.src_kind = k, l, src_kind
        self.ad = action_dim
        self.zd = l if src_kind == 'ownZ' else k * l
        A_init = torch.zeros(k, l, self.zd)
        for i in range(k):
            if src_kind == 'ownZ':
                A_init[i] = torch.eye(l)
            else:
                A_init[i, :, i * l:(i + 1) * l] = torch.eye(l)
        self.A = nn.Parameter(A_init)
        self.B = nn.Parameter(torch.zeros(k, action_dim, l, self.zd))
        self.offsets = nn.Parameter(torch.zeros(k, action_dim, l))

    def forward(self, z, a_vec):
        # z: (B,k,l), a_vec: (B,k,action_dim) per-slot action channel features
        B = len(z)
        if self.src_kind == 'ownZ':
            zf = z
        else:
            zf = z.reshape(B, 1, self.zd).expand(-1, self.k, -1)
        base = torch.einsum('bsu,smu->bsm', zf, self.A)
        per_a = torch.einsum('bsu,sjmu->bsjm', zf, self.B) + self.offsets.unsqueeze(0)  # (B,s,j,m), offsets (s,j,m)
        return base + (per_a * a_vec.unsqueeze(-1)).sum(dim=2)


class LearnableBodyModel(nn.Module):
    def __init__(self, obs_dim, l, mode='self', src_kind='ownZ', ema=0.99):
        super().__init__()
        self.k, self.l, self.mode, self.src_kind, self.ema = K, l, mode, src_kind, ema
        self.encA = LocalSlotEncoder(K, obs_dim, l)
        self.encB = LocalSlotEncoder(K, obs_dim, l)
        self.tA = copy.deepcopy(self.encA)
        self.tB = copy.deepcopy(self.encB)
        for m in (self.tA, self.tB):
            for p in m.parameters():
                p.requires_grad_(False)
        # Shared actuator-to-slot ownership table G (K_slot, K_button) — a shared body schema across views!
        self.G = nn.Parameter(torch.randn(K, K) * 0.5)
        # Each slot receives a scalar effective action a_eff[:, s] = (a @ P.T)[:, s] (action_dim=1)
        self.predA_self = RoutedBilinearPredictor(K, l, src_kind, action_dim=1)
        self.predB_self = RoutedBilinearPredictor(K, l, src_kind, action_dim=1)
        self.predA_cross = RoutedBilinearPredictor(K, l, src_kind, action_dim=1)  # B target from A source
        self.predB_cross = RoutedBilinearPredictor(K, l, src_kind, action_dim=1)  # A target from B source

    def routing(self, tau, hard=False):
        if hard:
            # Exact bijection assignment over 4! = 24 permutations (maximize sum of claimed G entries)
            G_np = self.G.detach().cpu().numpy()
            best_p = max(itertools.permutations(range(K)), key=lambda p: sum(float(G_np[i, p[i]]) for i in range(K)))
            P = F.one_hot(torch.tensor(best_p, device=self.G.device), num_classes=K).float()
            return P
        return sinkhorn(self.G, tau=tau, iters=8)

    def encode_view(self, x, view='A', target=False):
        if view == 'A':
            return (self.tA if target else self.encA)(x)
        return (self.tB if target else self.encB)(x)

    def predict_dir(self, z_src, a, direction, tau, hard=False):
        P = self.routing(tau, hard=hard)  # (slot, button)
        a_eff = (a @ P.t()).unsqueeze(-1)  # (B, slot, 1) each slot gets its owned actuator signal
        if direction == 'AA':
            return self.predA_self(z_src, a_eff)
        if direction == 'BB':
            return self.predB_self(z_src, a_eff)
        if direction == 'AB':
            return self.predA_cross(z_src, a_eff)
        return self.predB_cross(z_src, a_eff)

    @torch.no_grad()
    def ema_update(self):
        for e, t in ((self.encA, self.tA), (self.encB, self.tB)):
            for p, tp in zip(e.parameters(), t.parameters()):
                tp.mul_(self.ema).add_(p, alpha=1.0 - self.ema)


def run_sb_job(job):
    device = 'cuda'
    torch.cuda.init()
    t0 = time.time()
    seed = int(job.get('seed', 0))
    torch.manual_seed(seed)
    np.random.seed(seed)
    l = int(job.get('l', 4))
    mode = job.get('mode', 'self')
    src_kind = job.get('src_kind', 'ownZ')
    beta_bg = float(job.get('beta_bg', 0.0))
    T = int(job.get('T', 6000))
    n_train = int(job.get('n_train', 64))
    d_bg = int(job.get('d_bg', 4))
    rho = float(job.get('rho', 0.96))
    tau_start, tau_end = float(job.get('tau_start', 0.5)), float(job.get('tau_end', 0.05))
    obs_dim = 12

    QA, QB = make_orth_q(991), make_orth_q(1991)
    S, A, Y = build_slot_world_pairs(BASE_RULES)
    rng_split = np.random.default_rng(123 + seed)
    perm = rng_split.permutation(len(S))
    test_idx = perm[:400]
    pool_idx = perm[400:]
    covered, chosen = set(), []
    pl = list(pool_idx)
    np.random.default_rng(42).shuffle(pl)
    need = {(i, s, a) for i in range(K) for s in range(3) for a in range(2)}
    for r in pl:
        adds = {(i, int(S[r, i]), int(A[r, i])) for i in range(K)} - covered
        if adds or len(chosen) < n_train:
            chosen.append(r)
            covered |= {(i, int(S[r, i]), int(A[r, i])) for i in range(K)}
        if len(chosen) >= n_train and covered == need:
            break
    train_rows = np.array(chosen, dtype=np.int64)

    pid_rows = []
    for r in range(len(S)):
        sid = np.ravel_multi_index(tuple(S[r]), (3, 3, 3, 3))
        aid = np.ravel_multi_index(tuple(A[r]), (2, 2, 2, 2))
        pid_rows.append(int(sid) * 16 + int(aid))
    train_pids = set(int(pid_rows[r]) for r in train_rows)
    next_tab = next_sid_lookup(BASE_RULES)
    by_s = [[] for _ in range(81)]
    for s_id in range(81):
        for a_id in range(16):
            if (s_id * 16 + a_id) in train_pids:
                by_s[s_id].append(a_id)
    n_frames = 70000
    rng_walk = np.random.default_rng(seed + 777)
    sid_traj = np.zeros(n_frames, dtype=np.int64)
    act_traj = np.zeros((n_frames, K), dtype=np.float32)
    valid_s = [s for s in range(81) if by_s[s]]
    cur_s = int(rng_walk.choice(valid_s))
    for t in range(n_frames):
        sid_traj[t] = cur_s
        choices = by_s[cur_s]
        a_id = int(choices[rng_walk.integers(len(choices))]) if choices else 0
        act_traj[t] = np.stack(np.unravel_index(a_id, (2, 2, 2, 2)))
        cur_s = int(next_tab[cur_s, a_id])
    sid_traj[-1] = cur_s
    S_traj = np.stack(np.unravel_index(sid_traj, (3, 3, 3, 3)), axis=-1)

    rng_bg = np.random.default_rng(seed + 900)
    def ar1_series():
        g = np.zeros((n_frames, d_bg), dtype=np.float32)
        cur = rng_bg.normal(0, 1, d_bg)
        sc = math.sqrt(1 - rho ** 2)
        for t in range(n_frames):
            g[t] = cur
            cur = rho * cur + sc * rng_bg.normal(0, 1, d_bg)
        return (g - g.mean(0)) / (g.std(0) + 1e-6)
    gA, gB = ar1_series(), ar1_series()
    WA = rng_bg.normal(0, 1 / math.sqrt(d_bg), (d_bg, obs_dim)).astype(np.float32)
    WB = rng_bg.normal(0, 1 / math.sqrt(d_bg), (d_bg, obs_dim)).astype(np.float32)
    oh_traj = np.eye(3, dtype=np.float32)[S_traj].reshape(n_frames, 12)
    xA_sig, xB_sig = oh_traj @ QA.T, oh_traj @ QB.T
    mA, sdA = xA_sig.mean(0), xA_sig.std(0) + 1e-6
    mB, sdB = xB_sig.mean(0), xB_sig.std(0) + 1e-6
    xA = torch.as_tensor((xA_sig - mA) / sdA + beta_bg * (gA @ WA), dtype=torch.float32, device=device)
    xB = torch.as_tensor((xB_sig - mB) / sdB + beta_bg * (gB @ WB), dtype=torch.float32, device=device)
    oh_tab = np.eye(3, dtype=np.float32)[S_TAB].reshape(81, 12)
    sigA_tab = torch.as_tensor((oh_tab @ QA.T - mA) / sdA, dtype=torch.float32, device=device)
    sigB_tab = torch.as_tensor((oh_tab @ QB.T - mB) / sdB, dtype=torch.float32, device=device)
    aw_traj = torch.as_tensor(act_traj, dtype=torch.float32, device=device)

    model = LearnableBodyModel(obs_dim, l, mode=mode, src_kind=src_kind, ema=float(job.get('ema', 0.99))).to(device)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=2e-3, weight_decay=0.0)
    model.train()
    bs = 128
    for step in range(1, T + 1):
        frac = min(1.0, step / (0.85 * T))
        tau = tau_start + (tau_end - tau_start) * frac
        hard_phase = (step > 0.85 * T)
        idx = torch.randint(20, 44000, (bs,), device=device)
        a_t = aw_traj[idx]
        loss = 0.0
        if mode in ('self', 'both'):
            zA = model.encode_view(xA[idx], 'A')
            zB = model.encode_view(xB[idx], 'B')
            with torch.no_grad():
                tA1 = model.encode_view(xA[idx + 1], 'A', target=True)
                tB1 = model.encode_view(xB[idx + 1], 'B', target=True)
            loss = loss + F.mse_loss(model.predict_dir(zA, a_t, 'AA', tau, hard=hard_phase), tA1) + F.mse_loss(model.predict_dir(zB, a_t, 'BB', tau, hard=hard_phase), tB1)
        if mode in ('cross', 'both'):
            zA = model.encode_view(xA[idx], 'A')
            zB = model.encode_view(xB[idx], 'B')
            with torch.no_grad():
                tA1 = model.encode_view(xA[idx + 1], 'A', target=True)
                tB1 = model.encode_view(xB[idx + 1], 'B', target=True)
            loss = loss + F.mse_loss(model.predict_dir(zA, a_t, 'AB', tau, hard=hard_phase), tB1) + F.mse_loss(model.predict_dir(zB, a_t, 'BA', tau, hard=hard_phase), tA1)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        model.ema_update()

    model.eval()
    # Learned actuator assignment diagnostic: slot s claims button P[s].argmax; factor button k corresponds to factor k
    with torch.no_grad():
        P_eval = model.routing(tau_end, hard=True).cpu().numpy()
    # per-factor source slot mapping from probes (for evaluation only)
    idx_te = torch.arange(50000, 53000, device=device)
    # clean training states for probes
    pr_rows = pool_idx[:1200]
    tr_xA = torch.as_tensor((np.eye(3)[S[pr_rows]].reshape(-1, 12) @ QA.T - mA) / sdA, dtype=torch.float32, device=device)
    tr_xB = torch.as_tensor((np.eye(3)[S[pr_rows]].reshape(-1, 12) @ QB.T - mB) / sdB, dtype=torch.float32, device=device)
    te_S, te_A, te_Y = S[test_idx], A[test_idx], Y[test_idx]
    rng_te = np.random.default_rng(seed + 1234)
    te_bg_idx = torch.as_tensor(rng_te.integers(1000, 50000, size=len(te_S)), device=device)
    gA_te = torch.as_tensor(gA[te_bg_idx.cpu().numpy()] @ WA, dtype=torch.float32, device=device)
    gB_te = torch.as_tensor(gB[te_bg_idx.cpu().numpy()] @ WB, dtype=torch.float32, device=device)
    innovA = torch.as_tensor((rng_bg.normal(0, math.sqrt(1 - rho ** 2), (len(te_S), d_bg)) @ WA).astype(np.float32), device=device)
    innovB = torch.as_tensor((rng_bg.normal(0, math.sqrt(1 - rho ** 2), (len(te_S), d_bg)) @ WB).astype(np.float32), device=device)
    xA0 = torch.as_tensor((np.eye(3)[te_S].reshape(-1, 12) @ QA.T - mA) / sdA, dtype=torch.float32, device=device) + beta_bg * gA_te
    xB0 = torch.as_tensor((np.eye(3)[te_S].reshape(-1, 12) @ QB.T - mB) / sdB, dtype=torch.float32, device=device) + beta_bg * gB_te

    s_probe = S[pr_rows]
    out_v = {}
    for sv, tr_x, x0, g_te in (('A', tr_xA, xA0, gA_te), ('B', tr_xB, xB0, gB_te)):
        with torch.no_grad():
            z_pr = model.encode_view(tr_x, sv, target=False).cpu().numpy()
            z_cur = model.encode_view(x0, sv, target=False)
        _, _, s2f, pf = fit_probes(z_pr, s_probe, l)
        z_ex, _ = score_latents(z_cur.cpu().numpy(), te_S, pf, s2f)
        with torch.no_grad():
            z_hat = model.predict_dir(z_cur, torch.as_tensor(te_A.astype(np.float32), device=device), sv + sv, tau_end, hard=True)
        pr_ex, _ = score_latents(z_hat.cpu().numpy(), te_Y, pf, s2f)
        # Also cross prediction accuracy read by other view's probes
        tv = 'B' if sv == 'A' else 'A'
        tr_xt = tr_xB if tv == 'B' else tr_xA
        with torch.no_grad():
            zt_pr = model.encode_view(tr_xt, tv, target=True).cpu().numpy()
            z_cross_hat = model.predict_dir(z_cur, torch.as_tensor(te_A.astype(np.float32), device=device),
                                            'AB' if sv == 'A' else 'BA', tau_end, hard=True)
        _, _, t_s2f, t_pf = fit_probes(zt_pr, s_probe, l)
        cross_ex, _ = score_latents(z_cross_hat.cpu().numpy(), te_Y, t_pf, t_s2f)

        # Intervention selectivity
        sig_tab = sigA_tab if sv == 'A' else sigB_tab
        with torch.no_grad():
            z_all = model.encode_view(sig_tab, sv, target=False).cpu().numpy()
        sens = np.zeros((K, K))
        for j in range(K):
            s_mod = S_TAB.copy()
            s_mod[:, j] = (s_mod[:, j] + 1) % 3
            sid_mod = np.ravel_multi_index(s_mod.T, (3, 3, 3, 3))
            sens[:, j] = np.linalg.norm(z_all[sid_mod] - z_all, axis=-1).mean(0)
        sens_sel = float(np.mean([sens[s2f[f], f] ** 2 / max((sens[s2f[f]] ** 2).sum(), 1e-12) for f in range(K)]))

        # Private background leakage
        g_np = g_te.cpu().numpy()
        zf = z_cur.cpu().numpy().reshape(len(z_cur), -1)
        half = len(zf) // 2
        Wg = ridge_fit(zf[:half], g_np[:half])
        pg = np.concatenate([zf[half:], np.ones((len(zf) - half, 1))], 1) @ Wg
        dec_r2 = float(1 - ((pg - g_np[half:]) ** 2).sum() / max(((g_np[half:] - g_np[half:].mean(0)) ** 2).sum(), 1e-12))

        out_v[sv] = dict(z_ex=z_ex, pr_ex=pr_ex, cross_ex=cross_ex, sens_sel=sens_sel, dec_r2=dec_r2)

    # Ownership correctness diagnostic: does slot i (matched to factor f via s2f) own button f?
    # Compute via P_eval assignment vs slot_for_factor assignment of view A probes
    tr_zA = model.encode_view(tr_xA, 'A').cpu().numpy() if False else None
    return dict(mode=mode, src_kind=src_kind, beta_bg=beta_bg, l=l, n_train=n_train, T=T, seed=seed,
                z_ex=round(0.5 * (out_v['A']['z_ex'] + out_v['B']['z_ex']), 4),
                pr_ex=round(0.5 * (out_v['A']['pr_ex'] + out_v['B']['pr_ex']), 4),
                cross_ex=round(0.5 * (out_v['A']['cross_ex'] + out_v['B']['cross_ex']), 4),
                sens_sel=round(0.5 * (out_v['A']['sens_sel'] + out_v['B']['sens_sel']), 4),
                dec_r2=round(0.5 * (out_v['A']['dec_r2'] + out_v['B']['dec_r2']), 4),
                P_claims=P_eval.argmax(1).tolist(), wall_s=round(time.time() - t0, 1), job=job)


def _worker(job):
    try:
        return run_sb_job(job)
    except Exception:
        import traceback
        return dict(error=traceback.format_exc(), job=job)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', default='smoke')
    ap.add_argument('--out', default='results/first_principles/sb_smoke.json')
    ap.add_argument('--workers', type=int, default=4)
    args = ap.parse_args()
    jobs = []
    if args.stage == 'smoke':
        for mode, src_kind in [('self', 'ownZ'), ('self', 'allZ'), ('cross', 'allZ'), ('cross', 'ownZ')]:
            for beta_bg in [0.0, 1.0]:
                jobs.append(dict(mode=mode, src_kind=src_kind, beta_bg=beta_bg, l=4, T=6000, seed=0, n_train=64))
    elif args.stage == 's1_sinkhorn':
        # Main unified mechanism: cross-view mutual prediction + ownZ source bottleneck + Sinkhorn self-owned buttons
        for beta_bg in [0.0, 0.5, 1.0, 2.0]:
            for ema in [0.99, 0.995]:
                for seed in range(6):
                    jobs.append(dict(mode='cross', src_kind='ownZ', beta_bg=beta_bg, l=4, T=10000, seed=seed, n_train=64, ema=ema))
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows = json.loads(out_path.read_text(encoding='utf-8')) if out_path.exists() else []
    rows = [r for r in rows if 'error' not in r]
    done = {json.dumps(r['job'], sort_keys=True) for r in rows if 'job' in r}
    todo = [j for j in jobs if json.dumps(j, sort_keys=True) not in done]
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
                print(f'[{args.stage} {i}/{len(todo)}] {r["mode"]} {r["src_kind"]} bg={r["beta_bg"]} | z={r["z_ex"]:.3f} '
                      f'pr={r["pr_ex"]:.3f} cross={r["cross_ex"]:.3f} sensSel={r["sens_sel"]:.3f} decR2={r["dec_r2"]:.3f} '
                      f'claims={r["P_claims"]} ({r["wall_s"]}s)', flush=True)


if __name__ == '__main__':
    main()
