"""Local actuator bottleneck test: does restricting each slot predictor to its OWN button induce
factor specialization under pure MSE (no contrastive, no VICReg, no group-lasso)?

Theory: with all buttons visible to every slot, both '4 disjoint factor modules' and '4 redundant full-state
copies' are exact zero-MSE solutions. Restricting slot i predictor inputs to (z_i, a_i) turns variations of
other factors s_j (driven by hidden buttons a_j) into irreducible conditional variance in slot i's target,
so pure MSE should prefer slot i encoding s_i.

Metrics (strict):
- Per-slot ridge probes fit on TRAIN only; evaluate on disjoint held-out pairs: z_exact, p_exact (assigned probe readout),
  plus explicit z_off_r2 and p_off_r2 (cross-factor leakage; LOW off_r2 + HIGH diag R2 = true specialization).
- Counterfactual single-factor intervention sensitivity (NO probes at all!): perturb ONLY factor j by cycling its state,
  keep other 3 factors fixed; measure mean normalized displacement of each slot's latent. Diagonal (assigned factor)
  share of total perturbation sensitivity = causal wiring selectivity.
- OOD 8-step mental rollout accuracy via fixed probes (no re-encoding).
- Smooth private decoy AR(1) background added to observations at controllable decoy_scale (wall 2 stress test).
"""
import argparse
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
from research.control.youth_palace_lab import K, N_STATE, BASE_RULES, RULES, ridge_fit, build_walk_windows, obs_from_sid, make_q, make_probe_bundle, eval_model


def build_slot_world_pairs(rules):
    states = np.array(np.meshgrid(*[np.arange(N_STATE)] * K, indexing='ij')).reshape(K, -1).T  # (81,4)
    acts = np.array(np.meshgrid(*[np.arange(2)] * K, indexing='ij')).reshape(K, -1).T          # (16,4)
    S = np.repeat(states, len(acts), axis=0)
    A = np.tile(acts, (len(states), 1))
    Y = np.zeros_like(S)
    for i in range(K):
        Y[:, i] = RULES[rules[i]](S[:, i], A[:, i])
    return S, A, Y


class LocalSlotEncoder(nn.Module):
    """Linear slot encoder (same parameterization family as SlotLinearEncoder)."""
    def __init__(self, k, obs_dim, l):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(k, obs_dim, l) * (1.0 / math.sqrt(obs_dim)))
        self.bias = nn.Parameter(torch.zeros(k, l))
        self.k, self.l = k, l

    def forward(self, x):
        return torch.einsum('bd,kdl->bkl', x, self.weight) + self.bias


class LocalSlotPredictor(nn.Module):
    """If local_action=True: slot i only receives a[:, i] (its own button). Else sees all k buttons."""
    def __init__(self, k, l, local_action=True):
        super().__init__()
        self.k, self.l, self.local_action = k, l, local_action
        self.base = nn.Parameter(torch.eye(l).repeat(k, 1, 1))
        self.n_a = 1 if local_action else k
        self.effects = nn.Parameter(torch.zeros(k, self.n_a, l, l))
        self.offsets = nn.Parameter(torch.zeros(k, self.n_a, l))

    def forward(self, z, a):
        b = len(z)
        if self.local_action:
            a_loc = a[:, :, None]  # (B, K, 1) slot i gets a[:, i]
        else:
            a_loc = a.unsqueeze(1).expand(-1, self.k, -1)  # (B, K, K)
        base_out = torch.einsum('bkl,kml->bkm', z, self.base)
        per_a = torch.einsum('bkl,kaml->bkam', z, self.effects)
        return base_out + ((per_a + self.offsets.unsqueeze(0)) * a_loc[:, :, :, None]).sum(dim=2)


class LocalSlotModel(nn.Module):
    def __init__(self, obs_dim, k, l, local_action=True, ema=0.99, mono=False):
        super().__init__()
        self.k, self.l, self.ema = k, l, ema
        self.pred_kind = 'mono_mlp'
        self.enc = LocalSlotEncoder(k, obs_dim, l)
        self.target_enc = LocalSlotEncoder(k, obs_dim, l)
        self.target_enc.load_state_dict(self.enc.state_dict())
        for p in self.target_enc.parameters():
            p.requires_grad_(False)
        if mono:
            self.pred_mlp = nn.Sequential(nn.Linear(k * l + k, 128), nn.SiLU(), nn.Linear(128, k * l))
            self.mono = True
        else:
            self.pred = LocalSlotPredictor(k, l, local_action)
            self.mono = False

    def encode(self, x, target=False):
        return (self.target_enc if target else self.enc)(x)

    def predict(self, z, a):
        if self.mono:
            return z + self.pred_mlp(torch.cat([z.reshape(len(z), -1), a], -1)).view(len(z), self.k, self.l)
        return self.pred(z, a)

    def pred_fn(self, z, a):
        return self.predict(z, a)

    @torch.no_grad()
    def ema_update(self):
        for p, tp in zip(self.enc.parameters(), self.target_enc.parameters()):
            tp.mul_(self.ema).add_(p, alpha=1.0 - self.ema)


class EvalAdapter:
    """Wraps model so youth_palace_lab.eval_model can be reused (it accesses model.encode and model.pred)."""
    def __init__(self, m):
        self.m = m
        self.l = m.l
        self.pred_kind = 'mono_mlp'
        self.pred = m

    def encode(self, x, target=False):
        return self.m.encode(x, target=target)

    def parameters(self):
        return self.m.parameters()


class PredCallable:
    def __init__(self, m):
        self.m = m

    def __call__(self, z, a):
        return self.m.predict(z, a)


# patch EvalAdapter.pred as callable object
class _P:
    def __init__(self, m):
        self.m = m

    def __call__(self, z, a):
        return self.m.predict(z, a)


class CleanEvalWrapper:
    def __init__(self, m):
        self.m = m
        self.l = m.l
        self.pred_kind = 'mono_mlp'
        self.pred = _P(m)

    def encode(self, x, target=False):
        return self.m.encode(x, target=target)

    def parameters(self):
        return self.m.parameters()


def make_obs(S_np, q, decoy_t, decoy_proj, decoy_scale, device):
    sid = np.ravel_multi_index(S_np.T, (3, 3, 3, 3))
    x_sig = obs_from_sid(sid, q)
    x = torch.as_tensor(x_sig, dtype=torch.float32, device=device)
    if decoy_scale > 0:
        x = x + decoy_scale * (decoy_t @ decoy_proj)
    return x


def run_ls_job(job, device='cuda'):
    t0 = time.time()
    seed = int(job.get('seed', 0))
    torch.manual_seed(seed)
    np.random.seed(seed)
    l = int(job.get('l', 4))
    local_action = bool(job.get('local_action', True))
    mono = bool(job.get('mono', False))
    T = int(job.get('T', 3000))
    lr = float(job.get('lr', 2e-3))
    ema = float(job.get('ema', 0.99))
    decoy_scale = float(job.get('decoy_scale', 0.0))
    rho = float(job.get('rho', 0.96))

    q = make_q(job.get('q_seed', 991))  # (12, 12)? check: make_q returns (obs_dim,12)
    # Check make_q output dim:
    obs_dim = q.shape[0]

    S, A, Y = build_slot_world_pairs(BASE_RULES)
    rng = np.random.default_rng(job.get('split_seed', 123))
    split_mode = job.get('split_mode', 'random')
    all_sid = np.ravel_multi_index(S.T, (3, 3, 3, 3))
    if split_mode == 'conjunction':
        # Block 3 specific (s0, s1) pairings from ALL training states: factor pairs never co-occur in training
        blocked_pairs = {(0, 0), (1, 2), (2, 1)}
        is_te_state = np.array([(int(s[0]), int(s[1])) in blocked_pairs for s in S])
        test_pool_rows = np.where(is_te_state)[0]
        train_pool_rows = np.where(~is_te_state)[0]
        perm_te = rng.permutation(test_pool_rows)
        test_idx = perm_te[:400]
        perm_pool = rng.permutation(train_pool_rows)
        pool_idx = perm_pool
    else:
        perm = rng.permutation(len(S))
        test_idx = perm[:400]
        pool_idx = perm[400:]
    # ensure local pair coverage of all (s_i, a_i) in train pool
    n_train = int(job.get('n_train', 64))
    covered = set()
    chosen = []
    pool_list = list(pool_idx)
    rng.shuffle(pool_list)
    need = {(i, s, a) for i in range(K) for s in range(3) for a in range(2)}
    for r in pool_list:
        adds = {(i, int(S[r, i]), int(A[r, i])) for i in range(K)} - covered
        if adds or len(chosen) < n_train:
            chosen.append(r)
            covered |= {(i, int(S[r, i]), int(A[r, i])) for i in range(K)}
        if len(chosen) >= n_train and covered == need:
            break
    train_idx = np.array(chosen[:n_train], dtype=np.int64)

    # Build smooth AR(1) decoy trajectories for arbitrary sequences: generate long stationary decoy vector stream
    # For i.i.d. random training pairs we attach a smooth background indexed by state-time? Better: build contiguous walk
    # so background is genuinely smooth in time along consecutive steps (wall 2 realism!).
    max_H = 8
    # generate long Markov walk on train transitions for train windows
    train_pair_lookup = {}
    for r in train_idx:
        train_pair_lookup[(tuple(S[r].tolist()), tuple(A[r].tolist()))] = r
    s_train_ids = [int(np.ravel_multi_index(tuple(S[r]), (3,3,3,3))) for r in train_idx]
    # Use graph walk via allowed train pid from build_walk_windows with pid table
    pid_rows = []
    for r in range(len(S)):
        sid = np.ravel_multi_index(tuple(S[r]), (3,3,3,3))
        aid = np.ravel_multi_index(tuple(A[r]), (2,2,2,2))
        pid_rows.append(int(sid) * 16 + int(aid))
    train_pids = set(int(pid_rows[r]) for r in train_idx)
    s_w, a_w, am_w = build_walk_windows(train_pids, 8192, max_H, seed + 500)
    # construct decoy AR(1) on a large ring buffer of length 20000 and sample contiguous chunks of length max_H+1
    n_bg = 20000
    d_bg = 8
    rng_bg = np.random.default_rng(seed + 4242)
    g_buf = np.zeros((n_bg, d_bg), dtype=np.float32)
    cur = rng_bg.normal(0, 1, d_bg)
    for t in range(n_bg):
        g_buf[t] = cur
        cur = rho * cur + math.sqrt(1 - rho ** 2) * rng_bg.normal(0, 1, d_bg)
    g_buf = (g_buf - g_buf.mean(0)) / (g_buf.std(0) + 1e-6)
    dec_proj = torch.as_tensor(rng_bg.normal(0, 1 / math.sqrt(d_bg), (d_bg, obs_dim)).astype(np.float32), device=device)
    g_all = torch.as_tensor(g_buf, device=device) @ dec_proj  # (n_bg, obs_dim) unit-ish std

    # Training windows from graph walk (contiguous state trajectories)
    xw_sig = torch.as_tensor(obs_from_sid(s_w.reshape(-1), q).reshape(len(s_w), max_H + 1, -1), device=device)
    aw_t = torch.as_tensor(am_w, device=device)
    bg_starts = torch.randint(0, n_bg - max_H - 5, (len(s_w),), device=device)
    # Use a fixed random set of background offsets per window (decoy smooth along time axis!)
    off_vec = bg_starts[:, None] + torch.arange(max_H + 1, device=device)[None, :]
    xw = xw_sig + decoy_scale * g_all[off_vec]

    # Test data: sample random held-out transitions, attach background from another segment of same AR stream
    te_S, te_A, te_Y = S[test_idx], A[test_idx], Y[test_idx]
    # need dict keys s, a, x, x_next, y for eval_model
    # fit a single base background matrix without decoy for obs construction
    te_x_sig = torch.as_tensor(obs_from_sid(np.ravel_multi_index(te_S.T, (3,3,3,3)), q).reshape(len(te_S), -1), device=device)
    te_xn_sig = torch.as_tensor(obs_from_sid(np.ravel_multi_index(te_Y.T, (3,3,3,3)), q).reshape(len(te_S), -1), device=device)
    rng_te = np.random.default_rng(seed + 888)
    te_bg_idx = rng_te.integers(0, n_bg // 2, size=(len(te_S),))
    te_bg_next_idx = te_bg_idx + 1
    # For decoy evaluation on test, attach same random background draw to current and next? In reality smooth AR(1) changes over 1 step
    # by rho*g_t + noise; simulate next decoy g_{t+1} = rho*g_t + sqrt(1-rho^2)*eps
    eps_bg = torch.as_tensor(rng_bg.normal(0, 1, (len(te_S), d_bg)).astype(np.float32), device=device)
    g_te0 = g_all[torch.as_tensor(te_bg_idx, device=device)]
    g_te1 = rho * g_te0 + math.sqrt(1 - rho ** 2) * (eps_bg @ dec_proj)
    # Note: for independent test pairs, background difference between current and next is small (rho=0.96) -> predictable!
    x_te = te_x_sig + decoy_scale * g_te0
    xn_te = te_xn_sig + decoy_scale * g_te1
    test_data = dict(x=x_te.cpu().numpy(), a=te_A.astype(np.float32), x_next=xn_te.cpu().numpy(),
                     s=te_S.astype(np.int64), y=te_Y.astype(np.int64))

    # OOD mental rollout sequences: unseen transitions chained for 8 steps from build_walk_windows(only_unseen=True)
    ood_s, ood_a, ood_am = build_walk_windows(set(int(x) for x in range(81 * 16)) - train_pids, 512, 8, seed + 900, only_unseen=True)
    # Also decoy along OOD chain (rho smooth)
    ood_bg_starts = torch.randint(0, n_bg // 2, (len(ood_s),), device=device)
    ood_g = g_all[ood_bg_starts[:, None] + torch.arange(9, device=device)[None, :]] if decoy_scale > 0 else torch.zeros((len(ood_s), 9, obs_dim), device=device)
    # obs sequence per step h: sig(ood_s[:,h]) + decoy_scale * ood_g[:,h]
    ood_sig = torch.as_tensor(obs_from_sid(ood_s.reshape(-1), q).reshape(len(ood_s), 9, -1), device=device)
    ood_x_seq = ood_sig + decoy_scale * ood_g
    ood_roll = dict(s_seq=ood_s, a_mat=torch.as_tensor(ood_am, device=device))
    # eval_model uses obs_from_sid on ood_roll['s_seq'] directly WITHOUT decoy (no decoy on rollout inputs) ->
    # to keep rollout fair and decoy-consistent, evaluate rollout via our own function below using ood_x_seq.

    model = LocalSlotModel(obs_dim, K, l, local_action=local_action, ema=ema, mono=mono).to(device)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.0)
    rng_t = np.random.default_rng(seed + 77)
    model.train()
    for step in range(T):
        idx = torch.randint(0, len(xw), (128,), device=device)
        z = model.encode(xw[idx, 0])
        z_hat = model.predict(z, aw_t[idx, 0])
        with torch.no_grad():
            zt = model.encode(xw[idx, 1], target=True)
        loss = F.mse_loss(z_hat, zt)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        model.ema_update()

    model.eval()
    wrap = CleanEvalWrapper(model)
    # Fit probes ONLY on training-pool states (never on held-out test states), to test cross-conjunction generalization
    probe_fit_rows = pool_idx[:min(1500, len(pool_idx))]
    probe_fit_idx = probe_fit_rows
    tr_x = make_obs(S[probe_fit_idx], q, None, None, 0.0, device)
    tr_s = S[probe_fit_idx]
    # Probes fitted on clean latents (measure factor organization in encoder representation independent of test decoy)
    from research.control.youth_palace_lab import make_probe_bundle as mpb
    pb = mpb(wrap, dict(x=tr_x.cpu().numpy(), s=tr_s))

    # Evaluate current z on test_data and predicted z_hat using readout_from_z
    from research.control.youth_palace_lab import readout_from_z
    with torch.no_grad():
        z_cur = model.encode(x_te)
        z_hat1 = model.predict(z_cur, torch.as_tensor(te_A.astype(np.float32), device=device))
        z_next_t = model.encode(xn_te, target=True)
    ev_z = readout_from_z(wrap, z_cur, te_S.astype(np.int64), pb)
    ev_p = readout_from_z(wrap, z_hat1, te_Y.astype(np.int64), pb)

    # Custom rollout WITH matching decoy along trajectory (encoder sees decoy on first frame only, then rolls latents)
    zr = model.encode(ood_x_seq[:, 0]).detach()
    am_t = torch.as_tensor(ood_am, device=device)
    roll_ex = []
    for h in range(8):
        zr = model.predict(zr, am_t[:, h]).detach()
        tgt = np.stack(np.unravel_index(ood_s[:, h + 1], (3, 3, 3, 3)), axis=-1)
        rv = readout_from_z(wrap, zr, tgt, pb)
        roll_ex.append(round(rv['exact'], 4))

    # Off-diagonal R2 computed explicitly on test transitions for z_hat1 vs target labels
    def off_diag_r2(z_tensor, labels_np):
        zn = z_tensor.cpu().numpy().astype(np.float64)
        r2 = np.zeros((K, K))
        for i in range(K):
            xi = np.concatenate([zn[:, i], np.ones((len(zn), 1))], 1)
            for j in range(K):
                # probes[i, j] maps slot i -> factor j (fit on clean train)
                pr = xi @ pb['probes'][i, j]
                y = np.eye(N_STATE)[labels_np[:, j]]
                r2[i, j] = 1 - ((pr - y) ** 2).sum() / max(((y - y.mean(0)) ** 2).sum(), 1e-12)
        diag_vals = [r2[pb['slot_for_factor'][f], f] for f in range(K)]
        off_vals = [r2[i, j] for i in range(K) for j in range(K) if i != pb['slot_for_factor'][j]]
        return round(float(np.mean(diag_vals)), 4), round(float(np.mean(off_vals)), 4)

    z_d, z_off = off_diag_r2(z_cur, te_S)
    p_d, p_off = off_diag_r2(z_hat1, te_Y)

    # Counterfactual single-factor intervention sensitivity (probe-free)
    # base states: 256 random states; perturb factor j: s_j -> (s_j + 1) % 3
    rng_cf = np.random.default_rng(seed + 777)
    s_base = rng_cf.integers(0, 3, size=(256, K))
    sens = np.zeros((K, K))  # slot i sensitivity to factor j perturbation
    for j in range(K):
        s_mod = s_base.copy()
        s_mod[:, j] = (s_mod[:, j] + 1) % 3
        x0 = torch.as_tensor(obs_from_sid(np.ravel_multi_index(s_base.T, (3,3,3,3)), q), dtype=torch.float32, device=device)
        x1 = torch.as_tensor(obs_from_sid(np.ravel_multi_index(s_mod.T, (3,3,3,3)), q), dtype=torch.float32, device=device)
        with torch.no_grad():
            dz = (model.encode(x1) - model.encode(x0)).pow(2).sum(-1).sqrt().mean(0).cpu().numpy()
        sens[:, j] = dz
    assigned_sens = [sens[pb['slot_for_factor'][f], f] for f in range(K)]
    nonassigned_sens = [sens[i, j] for i in range(K) for j in range(K) if i != pb['slot_for_factor'][j]]
    # Causal selectivity share: diagonal sensitivity^2 / total sensitivity^2 of assigned slot
    sel_slot_share = float(np.mean([sens[pb['slot_for_factor'][f], f] ** 2 / max((sens[pb['slot_for_factor'][f]] ** 2).sum(), 1e-12) for f in range(K)]))
    mean_assigned = float(np.mean(assigned_sens))
    mean_other = float(np.mean(nonassigned_sens))

    # Decoy leakage into encoder: ridge from flattened clean z? From decoy-mixed x_te encode z_cur -> predict g_te0
    zf = z_cur.reshape(len(z_cur), -1).cpu().numpy()
    half = len(zf) // 2
    Wg = ridge_fit(zf[:half], g_te0.cpu().numpy()[:half])
    pg = np.concatenate([zf[half:], np.ones((len(zf) - half, 1))], 1) @ Wg
    g_true = g_te0.cpu().numpy()[half:]
    dec_r2 = float(1 - ((pg - g_true) ** 2).sum() / max(((g_true - g_true.mean(0)) ** 2).sum(), 1e-12))

    return dict(l=l, local_action=local_action, mono=mono, decoy_scale=decoy_scale, n_train=n_train, T=T, seed=seed,
                split_mode=split_mode,
                z_exact=round(ev_z['exact'], 4), p_exact=round(ev_p['exact'], 4),
                z_diag_r2=z_d, z_off_r2=z_off, p_diag_r2=p_d, p_off_r2=p_off,
                z_sel_spec=round(z_d - z_off, 4), p_sel_spec=round(p_d - p_off, 4),
                sens_assigned=round(mean_assigned, 4), sens_other=round(mean_other, 4),
                sens_selectivity=round(sel_slot_share, 4),
                r1=roll_ex[0], r8=roll_ex[7], roll_exact=roll_ex,
                decoy_r2=round(dec_r2, 4), erank=round(float(ev_z.get('erank', 0)), 2), wall_s=round(time.time() - t0, 1))


def _worker(job):
    torch.cuda.init()
    try:
        r = run_ls_job(job)
        r['job'] = job
        return r
    except Exception:
        import traceback
        return dict(error=traceback.format_exc(), job=job)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', default='smoke')
    ap.add_argument('--out', default='results/first_principles/ls_smoke.json')
    ap.add_argument('--workers', type=int, default=4)
    args = ap.parse_args()
    jobs = []
    if args.stage == 'smoke':
        for la in [False, True]:
            for l in [4, 8]:
                jobs.append(dict(l=l, local_action=la, decoy_scale=0.0, n_train=64, T=1500, seed=0))
    elif args.stage == 's1_local':
        # Clean factor-only observations: local action bottleneck vs all-button visibility, l=4/8/12
        for l in [4, 8, 12]:
            for la in [False, True]:
                for n_train in [64, 128]:
                    for seed in range(4):
                        jobs.append(dict(l=l, local_action=la, decoy_scale=0.0, n_train=n_train, T=6000, seed=seed))
    elif args.stage == 's1_local_conj':
        # Cross-conjunction lockout: (s0,s1) combos never co-occur in training; pure MSE local vs global buttons
        for la in [False, True]:
            for l in [4, 8]:
                for n_train in [128, 256]:
                    for seed in range(6):
                        jobs.append(dict(l=l, local_action=la, decoy_scale=0.0, n_train=n_train, T=6000,
                                         split_mode='conjunction', seed=seed))
    elif args.stage == 's1_local_long':
        # Long-horizon drift check: 30000 steps under pure MSE local wiring
        for l in [4, 8]:
            for la in [True, False]:
                for seed in range(4):
                    jobs.append(dict(l=l, local_action=la, decoy_scale=0.0, n_train=128, T=30000, seed=seed))

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows = json.loads(out_path.read_text(encoding='utf-8')) if out_path.exists() else []
    done = {json.dumps(r['job'], sort_keys=True) for r in rows if 'job' in r}
    todo = [j for j in jobs if json.dumps(j, sort_keys=True) not in done]
    print(f'Stage {args.stage}: total={len(jobs)} todo={len(todo)}', flush=True)
    t_start = time.time()
    ctx = mp.get_context('spawn')
    with ctx.Pool(args.workers) as pool:
        for i, r in enumerate(pool.imap_unordered(_worker, todo), 1):
            rows.append(r)
            tmp = out_path.with_suffix('.tmp')
            tmp.write_text(json.dumps(rows, indent=1), encoding='utf-8')
            tmp.replace(out_path)
            if 'error' in r:
                print(f'[{i}/{len(todo)}] ERROR: {r["error"][-400:]}', flush=True)
            else:
                print(f'[{args.stage} {i}/{len(todo)}] la={r["local_action"]} l={r["l"]} dec={r["decoy_scale"]} N={r["n_train"]} s={r["seed"]} | '
                      f'z={r["z_exact"]:.3f} p={r["p_exact"]:.3f} zOff={r["z_off_r2"]:.3f} pOff={r["p_off_r2"]:.3f} '
                      f'sensSel={r["sens_selectivity"]:.3f}({r["sens_assigned"]:.2f}/{r["sens_other"]:.2f}) r8={r["r8"]:.3f} decR2={r["decoy_r2"]:.3f} ({r["wall_s"]}s)', flush=True)
    print(f'Done in {time.time()-t_start:.1f}s', flush=True)


if __name__ == '__main__':
    main()
