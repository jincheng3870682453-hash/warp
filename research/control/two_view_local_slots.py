"""Clean two-view local-action test on the proven orthogonal-mixed Z_3 world + near-identity bilinear slots.

Exact parity with local_causal_slots (orthogonal Q mixing, graph-walk training windows, LocalSlotEncoder,
LocalSlotPredictor local_action=True), adding ONLY a second observation channel B with its OWN private smooth AR(1) decoy.

Targets:
- mode='self': each view predicts its OWN next-frame target encoder latent (local button wiring inside predictor)
- mode='cross': view A predicts view B's next-frame target encoder latent, and vice versa (local button wiring inside predictor)
- mode='both': sum of self and cross losses

Metrics:
- Source per-slot current-state exact readout (probes fit on clean training states)
- Predicted-latent 1-step factor readout (read through the ACTUAL target view's probes)
- Probe-free counterfactual intervention selectivity (perturb factor j only -> room displacement selectivity)
- Private background leakage R2 (decoy_r2) from each view's latents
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
from research.control.youth_palace_lab import K, N_STATE, BASE_RULES, RULES, ridge_fit, build_walk_windows, obs_from_sid
from research.control.local_causal_slots import LocalSlotEncoder, LocalSlotPredictor, build_slot_world_pairs

S_TAB = np.array(np.meshgrid(*[np.arange(3)] * 4, indexing='ij')).reshape(4, -1).T  # (81,4) canonical order


def make_orth_q(seed):
    rng = np.random.default_rng(seed)
    return np.linalg.qr(rng.normal(0, 1, (12, 12)))[0].astype(np.float32)


class TwoViewLocalModel(nn.Module):
    def __init__(self, obs_dim, l, mode='cross', ema=0.99):
        super().__init__()
        self.k, self.l, self.mode, self.ema = K, l, mode, ema
        self.pred_kind = 'mono_mlp'
        self.encA = LocalSlotEncoder(K, obs_dim, l)
        self.encB = LocalSlotEncoder(K, obs_dim, l)
        self.tA = copy.deepcopy(self.encA)
        self.tB = copy.deepcopy(self.encB)
        for m in (self.tA, self.tB):
            for p in m.parameters():
                p.requires_grad_(False)
        self.predAB = LocalSlotPredictor(K, l, local_action=True)
        self.predBA = LocalSlotPredictor(K, l, local_action=True)
        self.predAA = LocalSlotPredictor(K, l, local_action=True)
        self.predBB = LocalSlotPredictor(K, l, local_action=True)

    def encode_view(self, x, view, target=False):
        if view == 'A':
            return (self.tA if target else self.encA)(x)
        return (self.tB if target else self.encB)(x)

    def pred_cross(self, z, a, direction):
        if direction == 'AB':
            return self.predAB(z, a) if self.mode in ('cross', 'both') else self.predAA(z, a)
        return self.predBA(z, a) if self.mode in ('cross', 'both') else self.predBB(z, a)

    @torch.no_grad()
    def ema_update(self):
        for e, t in ((self.encA, self.tA), (self.encB, self.tB)):
            for p, tp in zip(e.parameters(), t.parameters()):
                tp.mul_(self.ema).add_(p, alpha=1.0 - self.ema)


def fit_probes(z_np, s_np, l):
    pr = np.zeros((K, K, l + 1, N_STATE))
    r2 = np.zeros((K, K))
    for i in range(K):
        xi = np.concatenate([z_np[:, i], np.ones((len(z_np), 1))], 1)
        for j in range(K):
            w = ridge_fit(z_np[:, i], np.eye(N_STATE)[s_np[:, j]])
            pr[i, j] = w
            y = np.eye(N_STATE)[s_np[:, j]]
            r2[i, j] = 1 - ((xi @ w - y) ** 2).sum() / max(((y - y.mean(0)) ** 2).sum(), 1e-12)
    best_perm = max(itertools.permutations(range(K)), key=lambda p: sum(r2[i, p[i]] for i in range(K)))
    s2f = [0] * K
    for i, j in enumerate(best_perm):
        s2f[j] = i
    pf = np.stack([pr[s2f[f], f] for f in range(K)], axis=0)  # (K_factor, l+1, 3)
    return pr, r2, s2f, pf


def score_latents(z_np, labels_np, pf, s2f):
    n = len(z_np)
    out_pr = np.zeros((n, K, N_STATE))
    for f in range(K):
        i = s2f[f]
        xi = np.concatenate([z_np[:, i], np.ones((n, 1))], 1)
        out_pr[:, f] = xi @ pf[f]
    return float((out_pr.argmax(-1) == labels_np).all(1).mean()), float((out_pr.argmax(-1) == labels_np).mean())


def run_tv_job(job):
    device = 'cuda'
    torch.cuda.init()
    t0 = time.time()
    seed = int(job.get('seed', 0))
    torch.manual_seed(seed)
    np.random.seed(seed)
    l = int(job.get('l', 4))
    mode = job.get('mode', 'cross')
    beta_bg = float(job.get('beta_bg', 1.0))
    d_bg = int(job.get('d_bg', 4))
    rho = float(job.get('rho', 0.96))
    T = int(job.get('T', 6000))
    n_train = int(job.get('n_train', 64))
    obs_dim = 12

    # Orthogonal mixing matrices for view A and B (both map 12-dim one-hot isotropically into 12-dim)
    QA, QB = make_orth_q(991), make_orth_q(1991)

    # Long contiguous world trajectory on TRAIN-pool allowed transitions so windows have smooth private background
    S, A, Y = build_slot_world_pairs(BASE_RULES)
    rng_split = np.random.default_rng(123 + seed)
    perm = rng_split.permutation(len(S))
    test_idx = perm[:400]
    pool_idx = perm[400:]

    # Greedy local pair coverage train subset of size n_train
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
    # Build long contiguous walk via build_walk_windows flattened? Use direct Markov chain on allowed transitions for true smooth decoy:
    # Generate allowed transitions list per state:
    from research.control.youth_palace_lab import next_sid_lookup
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
        if t == n_frames - 1:
            sid_traj[-1] = cur_s
    S_traj = np.stack(np.unravel_index(sid_traj, (3, 3, 3, 3)), axis=-1)

    # Two independent smooth AR(1) background sequences on this timeline
    rng_bg = np.random.default_rng(seed + 900)
    def ar1_series():
        g = np.zeros((n_frames, d_bg), dtype=np.float32)
        cur = rng_bg.normal(0, 1, d_bg)
        sc = math.sqrt(1 - rho ** 2)
        for t in range(n_frames):
            g[t] = cur
            cur = rho * cur + sc * rng_bg.normal(0, 1, d_bg)
        return (g - g.mean(0)) / (g.std(0) + 1e-6)
    gA = ar1_series()
    gB = ar1_series()
    WA = rng_bg.normal(0, 1 / math.sqrt(d_bg), (d_bg, obs_dim)).astype(np.float32)
    WB = rng_bg.normal(0, 1 / math.sqrt(d_bg), (d_bg, obs_dim)).astype(np.float32)

    oh_traj = np.eye(3, dtype=np.float32)[S_traj].reshape(n_frames, 12)
    xA_sig = oh_traj @ QA.T
    xB_sig = oh_traj @ QB.T
    # scale signal std per coordinate to 1 (orthogonal Q preserves overall norm; normalize std for clean beta ratio)
    sA_sd, sB_sd = xA_sig.std(0) + 1e-6, xB_sig.std(0) + 1e-6
    sA_mean, sB_mean = xA_sig.mean(0), xB_sig.mean(0)
    xA = torch.as_tensor(((xA_sig - sA_mean) / sA_sd) + beta_bg * (gA @ WA), dtype=torch.float32, device=device)
    xB = torch.as_tensor(((xB_sig - sB_mean) / sB_sd) + beta_bg * (gB @ WB), dtype=torch.float32, device=device)
    # store clean signal tables (81, obs_dim) in canonical sid order for intervention test
    oh_tab = np.eye(3, dtype=np.float32)[S_TAB].reshape(81, 12)
    sigA_tab = ((oh_tab @ QA.T - sA_mean) / sA_sd)
    sigB_tab = ((oh_tab @ QB.T - sB_mean) / sB_sd)
    sigA_tab = torch.as_tensor(sigA_tab, dtype=torch.float32, device=device)
    sigB_tab = torch.as_tensor(sigB_tab, dtype=torch.float32, device=device)

    aw_traj = torch.as_tensor(act_traj, dtype=torch.float32, device=device)
    model = TwoViewLocalModel(obs_dim, l, mode=mode, ema=0.99).to(device)
    params = []
    for m in (model.encA, model.encB):
        params += list(m.parameters())
    if mode == 'cross':
        params += list(model.predAB.parameters()) + list(model.predBA.parameters())
    elif mode == 'self':
        params += list(model.predAA.parameters()) + list(model.predBB.parameters())
    else:
        for m in (model.predAB, model.predBA, model.predAA, model.predBB):
            params += list(m.parameters())
    opt = torch.optim.AdamW(params, lr=2e-3, weight_decay=0.0)

    max_H = 8
    bs = 128
    model.train()
    for step in range(T):
        t0s = torch.randint(20, 44000, (bs,), device=device)
        h_idx = torch.arange(max_H + 1, device=device)[None, :]
        tt = t0s[:, None] + h_idx  # (B, H+1) contiguous time slices -> smooth background along window!
        xA_w = xA[tt]  # (B, H+1, obs_dim)
        xB_w = xB[tt]
        a_w = aw_traj[tt]  # (B, H+1, K)
        loss = 0.0
        n_loss = 0
        if mode in ('self', 'both'):
            zA0 = model.encode_view(xA_w[:, 0], 'A')
            zB0 = model.encode_view(xB_w[:, 0], 'B')
            with torch.no_grad():
                tA1 = model.encode_view(xA_w[:, 1], 'A', target=True)
                tB1 = model.encode_view(xB_w[:, 1], 'B', target=True)
            loss = loss + F.mse_loss(model.predAA(zA0, a_w[:, 0]), tA1) + F.mse_loss(model.predBB(zB0, a_w[:, 0]), tB1)
            n_loss += 2
        if mode in ('cross', 'both'):
            zA0 = model.encode_view(xA_w[:, 0], 'A')
            zB0 = model.encode_view(xB_w[:, 0], 'B')
            with torch.no_grad():
                tA1 = model.encode_view(xA_w[:, 1], 'A', target=True)
                tB1 = model.encode_view(xB_w[:, 1], 'B', target=True)
            loss = loss + F.mse_loss(model.predAB(zA0, a_w[:, 0]), tB1) + F.mse_loss(model.predBA(zB0, a_w[:, 0]), tA1)
            n_loss += 2
        loss = loss / n_loss
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        model.ema_update()

    model.eval()
    # Probes fitted on clean signal current latents from training-pool states (exclude test pairs)
    tr_sig_xA = torch.as_tensor(((obs_from_sid(np.ravel_multi_index(S[pool_idx[:1200]].T, (3,3,3,3)), QA) - sA_mean) / sA_sd), dtype=torch.float32, device=device)
    tr_sig_xB = torch.as_tensor(((obs_from_sid(np.ravel_multi_index(S[pool_idx[:1200]].T, (3,3,3,3)), QB) - sB_mean) / sB_sd), dtype=torch.float32, device=device)
    s_probe = S[pool_idx[:1200]]

    # Eval on held-out test transitions (pair current -> next) with smooth decoy pair from stream
    te_S, te_A, te_Y = S[test_idx], A[test_idx], Y[test_idx]
    rng_te = np.random.default_rng(seed + 1234)
    te_t = torch.as_tensor(rng_te.integers(1000, 50000, size=len(te_S)), device=device)
    # Clean test input = clean signal + beta_bg * (AR1 background at step t and its exact next step t+1)
    gA_te0 = torch.as_tensor(gA[te_t.cpu().numpy()] @ WA, dtype=torch.float32, device=device)
    gB_te0 = torch.as_tensor(gB[te_t.cpu().numpy()] @ WB, dtype=torch.float32, device=device)
    innovA = torch.as_tensor((rng_bg.normal(0, math.sqrt(1 - rho ** 2), (len(te_S), d_bg)) @ WA).astype(np.float32), device=device)
    innovB = torch.as_tensor((rng_bg.normal(0, math.sqrt(1 - rho ** 2), (len(te_S), d_bg)) @ WB).astype(np.float32), device=device)
    xA_te0 = torch.as_tensor((np.eye(3)[te_S].reshape(len(te_S),12) @ QA.T - sA_mean) / sA_sd, dtype=torch.float32, device=device) + beta_bg * gA_te0
    xA_te1 = torch.as_tensor((np.eye(3)[te_Y].reshape(len(te_S),12) @ QA.T - sA_mean) / sA_sd, dtype=torch.float32, device=device) + beta_bg * (rho * gA_te0 + innovA)
    xB_te0 = torch.as_tensor((np.eye(3)[te_S].reshape(len(te_S),12) @ QB.T - sB_mean) / sB_sd, dtype=torch.float32, device=device) + beta_bg * gB_te0
    xB_te1 = torch.as_tensor((np.eye(3)[te_Y].reshape(len(te_S),12) @ QB.T - sB_mean) / sB_sd, dtype=torch.float32, device=device) + beta_bg * (rho * gB_te0 + innovB)

    results = {}
    for sv in ('A', 'B'):
        tv = 'B' if sv == 'A' else 'A'
        x_src_probe_tr = tr_sig_xA if sv == 'A' else tr_sig_xB
        x_tgt_probe_tr = tr_sig_xB if sv == 'B' else tr_sig_xA
        with torch.no_grad():
            z_src_pr = model.encode_view(x_src_probe_tr, sv, target=False).cpu().numpy()
            z_tgt_pr = model.encode_view(x_tgt_probe_tr, tv, target=True).cpu().numpy()
        _, _, s_s2f, s_pf = fit_probes(z_src_pr, s_probe, l)
        _, _, t_s2f, t_pf = fit_probes(z_tgt_pr, s_probe, l)

        x_te0 = xA_te0 if sv == 'A' else xB_te0
        x_te1 = xA_te1 if sv == 'A' else xB_te1
        with torch.no_grad():
            z_cur = model.encode_view(x_te0, sv, target=False)
            z_self_hat = (model.predAA if sv == 'A' else model.predBB)(z_cur, torch.as_tensor(te_A.astype(np.float32), device=device))
            z_cross_hat = (model.predAB if sv == 'A' else model.predBA)(z_cur, torch.as_tensor(te_A.astype(np.float32), device=device))
        z_ex, _ = score_latents(z_cur.cpu().numpy(), te_S, s_pf, s_s2f)
        # self prediction read by SOURCE current probes; cross prediction read by TARGET current probes
        self_ex, _ = score_latents(z_self_hat.cpu().numpy(), te_Y, s_pf, s_s2f)
        cross_ex, _ = score_latents(z_cross_hat.cpu().numpy(), te_Y, t_pf, t_s2f)

        # Probe-free counterfactual selectivity on clean 81-state signal table
        sig_tab = sigA_tab if sv == 'A' else sigB_tab
        with torch.no_grad():
            z_all = model.encode_view(sig_tab, sv, target=False).cpu().numpy()
        sens = np.zeros((K, K))
        for j in range(K):
            s_mod = S_TAB.copy()
            s_mod[:, j] = (s_mod[:, j] + 1) % 3
            sid_mod = np.ravel_multi_index(s_mod.T, (3, 3, 3, 3))
            sens[:, j] = np.linalg.norm(z_all[sid_mod] - z_all, axis=-1).mean(0)
        sens_sel = float(np.mean([sens[s_s2f[f], f] ** 2 / max((sens[s_s2f[f]] ** 2).sum(), 1e-12) for f in range(K)]))
        sens_other = float(np.mean([sens[i, j] for i in range(K) for j in range(K) if i != s_s2f[j]]))

        # Private background leakage from source encoder on test
        g_te_np = (gA_te0 if sv == 'A' else gB_te0).cpu().numpy()
        # true underlying raw g for cleaner measure: use gA_proj which is what was added; measure projection onto added decoy vector
        zf = z_cur.cpu().numpy().reshape(len(z_cur), -1)
        half = len(zf) // 2
        Wg = ridge_fit(zf[:half], g_te_np[:half])
        pg = np.concatenate([zf[half:], np.ones((len(zf) - half, 1))], 1) @ Wg
        dec_r2 = float(1 - ((pg - g_te_np[half:]) ** 2).sum() / max(((g_te_np[half:] - g_te_np[half:].mean(0)) ** 2).sum(), 1e-12))

        results[sv] = dict(z_ex=round(z_ex, 4), self_ex=round(self_ex, 4), cross_ex=round(cross_ex, 4),
                           sens_sel=round(sens_sel, 4), sens_other=round(sens_other, 4), dec_r2=round(dec_r2, 4))

    out = dict(mode=mode, beta_bg=beta_bg, l=l, n_train=n_train, T=T, seed=seed, rho=rho, d_bg=d_bg,
               z_ex=round(0.5 * (results['A']['z_ex'] + results['B']['z_ex']), 4),
               self_ex=round(0.5 * (results['A']['self_ex'] + results['B']['self_ex']), 4),
               cross_ex=round(0.5 * (results['A']['cross_ex'] + results['B']['cross_ex']), 4),
               sens_sel=round(0.5 * (results['A']['sens_sel'] + results['B']['sens_sel']), 4),
               sens_other=round(0.5 * (results['A']['sens_other'] + results['B']['sens_other']), 4),
               dec_r2=round(0.5 * (results['A']['dec_r2'] + results['B']['dec_r2']), 4),
               wall_s=round(time.time() - t0, 1), job=job)
    return out


def _worker(job):
    try:
        return run_tv_job(job)
    except Exception:
        import traceback
        return dict(error=traceback.format_exc(), job=job)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', default='smoke')
    ap.add_argument('--out', default='results/first_principles/tv_smoke.json')
    ap.add_argument('--workers', type=int, default=4)
    args = ap.parse_args()
    jobs = []
    if args.stage == 'smoke':
        for mode in ['self', 'cross']:
            for beta_bg in [0.0, 1.0]:
                jobs.append(dict(mode=mode, beta_bg=beta_bg, l=4, T=4000, seed=0, n_train=64))
    elif args.stage == 's1_tv':
        for beta_bg in [0.0, 0.5, 1.0, 2.0]:
            for mode in ['self', 'cross', 'both']:
                for seed in range(4):
                    jobs.append(dict(mode=mode, beta_bg=beta_bg, l=4, T=6000, seed=seed, n_train=64))
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows = json.loads(out_path.read_text(encoding='utf-8')) if out_path.exists() else []
    rows = [r for r in rows if 'error' not in r]
    done = {json.dumps(r['job'], sort_keys=True) for r in rows if 'job' in r}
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
                print(f'[{args.stage} {i}/{len(todo)}] {r["mode"]} bg={r["beta_bg"]} s={r["seed"]} | z={r["z_ex"]:.3f} self={r["self_ex"]:.3f} '
                      f'cross={r["cross_ex"]:.3f} sensSel={r["sens_sel"]:.3f} decR2={r["dec_r2"]:.3f} ({r["wall_s"]}s)', flush=True)


if __name__ == '__main__':
    main()
