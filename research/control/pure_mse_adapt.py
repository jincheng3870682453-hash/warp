"""Closed-form fast rule adaptation on a PURE-MSE self-organized local-action base.

Base training: pure MSE + EMA ONLY (zero contrastive, zero whitening, zero group-lasso, zero labels).
Each slot predictor is bilinear local: out_i = A_i z_i + a_i (B_i z_i + off_i).
Linear in params per output dimension m: feature vector f_{b,i,m} = [z_{b,i}, a_{b,i} z_{b,i}, a_{b,i}] (2l+1 dims).
Closed-form residual-shrunk least squares on fast delta:
    delta = (sum f f^T + lam I)^{-1} (sum f (y - f . theta_prior))
Slow base parameters NEVER modified (frozen); fast delta sheet swapped per venue -> zero base forgetting.

Gate variant: only update slots whose mean squared residual exceeds threshold * target variance.
All evaluation uses frozen ridge probes fitted on base training states BEFORE adaptation (no label leakage during adaptation).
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

import sys
ROOT = Path(__file__).resolve().parents[2]
from research.control.youth_palace_lab import K, N_STATE, RULES, BASE_RULES, ridge_fit, make_q, obs_from_sid
from research.control.local_causal_slots import LocalSlotModel, LocalSlotEncoder


def all_pairs(rules):
    states = np.array(np.meshgrid(*[np.arange(3)] * 4, indexing='ij')).reshape(4, -1).T
    acts = np.array(np.meshgrid(*[np.arange(2)] * 4, indexing='ij')).reshape(4, -1).T
    S = np.repeat(states, len(acts), axis=0)
    A = np.tile(acts, (len(states), 1))
    Y = np.zeros_like(S)
    for i in range(K):
        Y[:, i] = RULES[rules[i]](S[:, i], A[:, i])
    return S, A, Y


def phi_features(z_slot, a_slot):
    # z_slot (B,l), a_slot (B,) -> (B, l_out, P=2l+1)
    B, l = z_slot.shape
    phi = torch.zeros((B, l, 2 * l + 1), device=z_slot.device)
    phi[:, :, 0:l] = z_slot.unsqueeze(1).expand(-1, l, -1)
    phi[:, :, l:2 * l] = (a_slot[:, None] * z_slot).unsqueeze(1).expand(-1, l, -1)
    phi[:, :, 2 * l] = a_slot[:, None]
    return phi


def theta_prior_vec(pred_mod, slot_idx):
    # extract (2l+1, l) matrix for slot i mapping f -> y
    # predictor: out = z @ A_i^T? LocalSlotPredictor: base_out = einsum('bkl,kml->bkm') -> out_m = sum_l A[k,m,l] z[l]
    # effects: einsum('bkl,kaml->bkam') -> per_a[k,a,m,l]; a_loc (B,k,1) multiplies per_a and sums over a -> a_i * sum_l effects[i,0,m,l] z[l]
    # offsets: (k, n_a=1, l) multiplied by a_i -> a_i * offsets[i,0,m]
    A = pred_mod.base[slot_idx]       # (l, l) A[m, u]
    Bm = pred_mod.effects[slot_idx, 0]  # (l, l) B[m, u]
    off = pred_mod.offsets[slot_idx, 0]  # (l,)
    l = A.shape[0]
    th = torch.zeros((l, 2 * l + 1), device=A.device)
    th[:, 0:l] = A
    th[:, l:2 * l] = Bm
    th[:, 2 * l] = off
    return th


def fast_predict_slot(z_slot, a_slot, th):
    # th (l, P), phi (B, l, P) -> out_m = sum_p phi[b,m,p] * th[m,p]
    phi = phi_features(z_slot, a_slot)
    return (phi * th.unsqueeze(0)).sum(-1)


def train_base(seed, l=4, T=6000, n_train=128, device='cuda'):
    torch.manual_seed(seed)
    np.random.seed(seed)
    q = make_q(991)
    obs_dim = q.shape[0]
    S, A, Y = all_pairs(BASE_RULES)
    rng = np.random.default_rng(123 + seed)
    perm = rng.permutation(len(S))
    test_idx = perm[:400]
    pool_idx = perm[400:]

    # training windows from random walk on train pair pool (use simple random sampling of transitions like ls earlier)
    # Use exact training routine from local_causal_slots for base reproducibility:
    from research.control import local_causal_slots as ls
    # Instead run ls.run_ls_job to get weights? We need model object, so replicate compact training on graph windows:
    from research.control.youth_palace_lab import build_walk_windows
    pid_rows = []
    for r in range(len(S)):
        sid = np.ravel_multi_index(tuple(S[r]), (3, 3, 3, 3))
        aid = np.ravel_multi_index(tuple(A[r]), (2, 2, 2, 2))
        pid_rows.append(int(sid) * 16 + int(aid))
    train_rows = pool_idx[:n_train]
    # ensure coverage: use larger pool if n_train coverage not guaranteed? Use greedy local cover
    covered = set()
    chosen = []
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
    train_pids = set(int(pid_rows[r]) for r in train_rows)
    s_w, a_w, am_w = build_walk_windows(train_pids, 8192, 8, seed + 500)
    xw = torch.as_tensor(obs_from_sid(s_w.reshape(-1), q).reshape(len(s_w), 9, -1), device=device)
    aw = torch.as_tensor(am_w, device=device)

    model = LocalSlotModel(obs_dim, K, l, local_action=True, ema=0.99).to(device)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=2e-3, weight_decay=0.0)
    model.train()
    for step in range(T):
        idx = torch.randint(0, len(xw), (128,), device=device)
        z = model.encode(xw[idx, 0])
        zh = model.pred(z, aw[idx, 0])
        with torch.no_grad():
            zt = model.encode(xw[idx, 1], target=True)
        loss = torch.nn.functional.mse_loss(zh, zt)
        opt.zero_grad(); loss.backward(); opt.step()
        model.ema_update()
    model.eval()

    # Frozen probes on clean training distribution (fit BEFORE any adaptation)
    tr_x = torch.as_tensor(obs_from_sid(np.ravel_multi_index(S[pool_idx[:1500]].T, (3, 3, 3, 3)), q), dtype=torch.float32, device=device)
    tr_s = S[pool_idx[:1500]]
    from research.control.youth_palace_lab import make_probe_bundle
    class EW:
        pass
    ew = EW(); ew.l = model.l
    ew.encode = lambda x, target=False: model.encode(x, target=target)
    ew.parameters = lambda: model.parameters()
    pb = make_probe_bundle(ew, dict(x=tr_x.cpu().numpy(), s=tr_s))
    return model, q, pb, (S, A, Y)


@torch.no_grad()
def eval_venue(model, q, pb, S, A, Y, rows, device='cuda'):
    s, a, y = S[rows], A[rows].astype(np.float32), Y[rows]
    x = torch.as_tensor(obs_from_sid(np.ravel_multi_index(s.T, (3, 3, 3, 3)), q), dtype=torch.float32, device=device)
    xn = torch.as_tensor(obs_from_sid(np.ravel_multi_index(y.T, (3, 3, 3, 3)), q), dtype=torch.float32, device=device)
    z = model.encode(x)
    zh = model.pred(z, torch.as_tensor(a, device=device))
    # read via frozen factor-ordered probes pf (K, l+1, 3) and slot_for_factor
    s2f = pb['slot_for_factor']
    pr = np.zeros((len(s), K, N_STATE))
    z_np = zh.cpu().numpy().astype(np.float64)
    for f in range(K):
        i = s2f[f]
        xi = np.concatenate([z_np[:, i], np.ones((len(z_np), 1))], 1)
        pr[:, f] = xi @ pb['pf'][f]
    pred = pr.argmax(-1)
    return pred, y


def adapt_venue(base_model, q, pb, S, A, Y, venue_rules, n_adapt, lam, gate_thresh, seed, device='cuda'):
    model = copy.deepcopy(base_model).to(device)
    model.eval()
    # Freeze encoder AND target encoder: local rule patch only writes to fast delta on predictor matrices
    for p in model.parameters():
        p.requires_grad_(False)

    S_v, A_v, Y_v = all_pairs(venue_rules)
    # map venue rows to indices into S_v: sample adapt pool from all rows except fixed test subset
    rng = np.random.default_rng(9000 + seed)
    perm = rng.permutation(len(S_v))
    te_rows = perm[:500]
    pool_rows = perm[500:]
    ad_rows = rng.choice(pool_rows, size=n_adapt, replace=False)

    def pack(rows):
        s = S_v[rows]; a = A_v[rows].astype(np.float32); y = Y_v[rows]
        x = torch.as_tensor(obs_from_sid(np.ravel_multi_index(s.T, (3, 3, 3, 3)), q), dtype=torch.float32, device=device)
        xn = torch.as_tensor(obs_from_sid(np.ravel_multi_index(y.T, (3, 3, 3, 3)), q), dtype=torch.float32, device=device)
        return x, torch.as_tensor(a, device=device), xn

    x_ad, a_ad, xn_ad = pack(ad_rows)
    with torch.no_grad():
        z_ad = model.encode(x_ad)
        zt_ad = model.encode(xn_ad, target=True)  # encoder frozen -> constant teacher target

    th_new = torch.zeros_like(torch.stack([theta_prior_vec(model.pred, i) for i in range(K)]))  # (K, l, P)
    l = model.l
    resid_ratio = []
    for i in range(K):
        th0 = theta_prior_vec(model.pred, i)
        pred0 = fast_predict_slot(z_ad[:, i], a_ad[:, i], th0)
        mse0 = ((pred0 - zt_ad[:, i]) ** 2).mean().item()
        var_t = (zt_ad[:, i].var(dim=0).mean().clamp_min(1e-6)).item()
        resid_ratio.append(round(mse0 / var_t, 4))

    for i in range(K):
        do_upd = True if gate_thresh is None else (resid_ratio[i] > gate_thresh)
        if not do_upd:
            th_new[i] = theta_prior_vec(model.pred, i)
            continue
        # solve ridge for delta per output dim m (l outputs)
        th0 = theta_prior_vec(model.pred, i)
        delta = torch.zeros_like(th0)
        for m in range(l):
            f = phi_features(z_ad[:, i], a_ad[:, i])[:, m, :]  # (N, P)
            y_m = zt_ad[:, i, m]  # (N,)
            prior_out = f @ th0[m]
            rhs = f.T @ (y_m - prior_out)
            lhs = f.T @ f + lam * torch.eye(2 * l + 1, device=device)
            delta[m] = torch.linalg.solve(lhs, rhs)
        th_new[i] = th0 + delta

    # Write effective fast weights directly into predictor parameters (slow encoder stays frozen).
    # Also verify feature/theta reconstruction identity matches model.pred BEFORE patching.
    with torch.no_grad():
        test_th = torch.stack([theta_prior_vec(model.pred, i) for i in range(K)])
        zt_test = model.encode(x_ad[:16])
        recon = torch.stack([fast_predict_slot(zt_test[:, i], a_ad[:16, i], test_th[i]) for i in range(K)], dim=1)
        direct = model.pred(zt_test, a_ad[:16])
        err = (recon - direct).abs().max().item()
        assert err < 1e-4, f'phi reconstruction mismatch {err}'
        for i in range(K):
            model.pred.base[i].copy_(th_new[i, :, 0:l])
            model.pred.effects[i, 0].copy_(th_new[i, :, l:2 * l])
            model.pred.offsets[i, 0].copy_(th_new[i, :, 2 * l])

    # Evaluate on venue test
    pred, y_true = eval_venue(model, q, pb, S_v, A_v, Y_v, te_rows, device)
    return pred, y_true, resid_ratio


def run_ad_job(job):
    device = 'cuda'
    torch.cuda.init()
    t0 = time.time()
    seed = int(job.get('seed', 0))
    l = int(job.get('l', 4))
    model, q, pb, _ = train_base(seed, l=l, T=int(job.get('T', 6000)), device=device)
    S_b, A_b, Y_b = all_pairs(BASE_RULES)
    # base accuracy on random held-out pairs
    rng = np.random.default_rng(555 + seed)
    te_base = rng.choice(len(S_b), size=400, replace=False)
    p_base, yb = eval_venue(model, q, pb, S_b, A_b, Y_b, te_base)
    base_exact = round(float((p_base == yb).all(1).mean()), 4)

    venues = {
        'f2_to_4': [BASE_RULES[0], BASE_RULES[1], 4, BASE_RULES[3]],
        'f2_to_0': [BASE_RULES[0], BASE_RULES[1], 0, BASE_RULES[3]],
        'f0f3_to_4': [4, BASE_RULES[1], BASE_RULES[2], 4],
    }
    res = {}
    for vname, rules in venues.items():
        changed = [i for i in range(K) if rules[i] != BASE_RULES[i]]
        unchanged = [i for i in range(K) if rules[i] == BASE_RULES[i]]
        vr = {}
        for n_ad in [8, 16, 32, 64]:
            key_n = str(n_ad)
            vr[key_n] = {}
            for lam in [0.01, 0.1]:
                for gate in [None, 0.15]:
                    pred, yt, ratios = adapt_venue(model, q, pb, S_b, A_b, Y_b, rules, n_ad, lam, gate, seed)
                    ch_acc = float((pred[:, changed] == yt[:, changed]).all(1).mean())
                    un_acc = float((pred[:, unchanged] == yt[:, unchanged]).all(1).mean()) if unchanged else 1.0
                    vr[key_n][f'lam{lam}_g{gate}'] = (round(ch_acc, 4), round(un_acc, 4))
            vr[key_n]['resid_ratio'] = ratios
        res[vname] = vr

    # Venue swap test (A -> B -> A using stored delta sheets? Recompute from A samples = fresh closed form)
    return dict(seed=seed, l=l, base_exact=base_exact, venues=res, wall_s=round(time.time() - t0, 1), job=job)


def _ad_worker(job):
    torch.cuda.init()
    try:
        return run_ad_job(job)
    except Exception:
        import traceback
        return dict(error=traceback.format_exc(), job=job)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='results/first_principles/pure_mse_adapt.json')
    ap.add_argument('--workers', type=int, default=2)
    args = ap.parse_args()
    jobs = [dict(seed=s, l=4, T=6000) for s in range(8)]
    out_path = Path(args.out)
    rows = json.loads(out_path.read_text(encoding='utf-8')) if out_path.exists() else []
    rows = [r for r in rows if 'error' not in r]
    done = {r['seed'] for r in rows if 'seed' in r}
    todo = [j for j in jobs if j['seed'] not in done]
    ctx = mp.get_context('spawn')
    with ctx.Pool(args.workers) as pool:
        for i, r in enumerate(pool.imap_unordered(_ad_worker, todo), 1):
            rows.append(r)
            tmp = out_path.with_suffix('.tmp')
            tmp.write_text(json.dumps(rows, indent=1), encoding='utf-8')
            tmp.replace(out_path)
            if 'error' in r:
                print(f'[{i}/{len(todo)}] ERROR {r["error"][-500:]}', flush=True)
            else:
                v1 = r['venues']['f2_to_4']['32']['lam0.1_gNone']
                v1g = r['venues']['f2_to_4']['32']['lam0.1_g0.15']
                v2 = r['venues']['f0f3_to_4']['32']['lam0.1_gNone']
                print(f"[adapt {i}/{len(todo)}] s={r['seed']} base={r['base_exact']} | f2@32 ch/un={v1} gate={v1g} | 2slots@32 ch/un={v2} ({r['wall_s']}s)", flush=True)


if __name__ == '__main__':
    main()
