"""Closed-form local Kalman / ridge fast-weight adaptation for slot-bilinear JEPA.

Hypothesis: slot-bilinear rules are linear in parameters, so local rule adaptation is a linear
least-squares problem with prior W_prior. One closed-form residual solve per slot:
  delta_new = (Phi^T Phi + lambda I)^-1 Phi^T (Z_next - Phi (theta_prior + delta_old))
matches/adapts changed local rules from a handful of unlabelled transitions, while unchanged slots
(self-error ~ 0) automatically receive near-zero updates. Base slow weights never overwritten.

Run: python -m research.control.youth_palace_fast_adapt --out results/first_principles/yp_kalman.json --workers 4
"""
import argparse
import copy
import json
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from research.control.youth_palace_lab import (
    N_STATE, K, RULES, BASE_RULES, pair_table, obs_from_sid, train_model,
)

VENUES = {
    'B_1slot_f2': [0, 1, 4, 3],        # factor 2 rule 2->4
    'C_2slot_f0f3': [4, 1, 2, 4],      # factors 0 (0->4) and 3 (3->4) change simultaneously
    'D_1slot_f0': [5, 1, 2, 3],        # factor 0 rule 0->5 changes
}


def extract_theta_and_phi(pred_mod, z, a):
    """Return flat theta (K*P,) and batched design tensor Phi (K, B, L, P) for slot predictor."""
    k, l = pred_mod.k, pred_mod.l
    A = a.shape[1]
    has_bias = pred_mod.action_bias
    p_base = l * l
    p_eff = A * l * l
    p_off = A * l if has_bias else 0
    P = p_base + p_eff + p_off

    thetas = []
    Phis = []
    B = z.shape[0]
    for i in range(k):
        # consistent parameter order: base.flatten(), effects[i].flatten(), offsets[i].flatten()
        parts = [pred_mod.base[i].reshape(-1), pred_mod.effects[i].reshape(-1)]
        if has_bias:
            parts.append(pred_mod.offsets[i].reshape(-1))
        th = torch.cat(parts, dim=0)  # (P,)
        thetas.append(th)

        Phi = z.new_zeros((B, l, P))
        # base: out m uses base row m (m*l .. (m+1)*l) times z_i
        for m in range(l):
            Phi[:, m, m * l:(m + 1) * l] = z[:, i, :]
        # effects flattened as (A, l_in, l_out) row-major; output m uses (j, lin, m)
        for m in range(l):
            for j in range(A):
                for lin in range(l):
                    col = p_base + (j * l + m) * l + lin
                    Phi[:, m, col] = z[:, i, lin] * a[:, j]
        if has_bias:
            for j in range(A):
                for m in range(l):
                    col = p_base + p_eff + j * l + m
                    Phi[:, m, col] = a[:, j]
        Phis.append(Phi)
    return torch.stack(thetas, dim=0), torch.stack(Phis, dim=0)  # (K,P), (K,B,l,P)


def verify_phi_identity(pred_mod, device='cuda'):
    z = torch.randn(17, K, pred_mod.l, device=device)
    a = torch.randint(0, 2, (17, 4), device=device).float()
    ref = pred_mod(z, a)  # (B,K,l)
    th, Phi = extract_theta_and_phi(pred_mod, z, a)
    recon = torch.einsum('kblp,kp->kbl', Phi, th).permute(1, 0, 2)  # (B,K,l)
    err = float((ref - recon).abs().max())
    return err


@torch.no_grad()
def score_adapt_fast(m, x_te, a_te, xn_te, y_te, pb):
    z_hat = m.pred(m.encode(x_te), a_te)
    z_next = m.encode(xn_te, target=True)
    sf = pb['slot_for_factor']
    z_np = z_hat.cpu().numpy().astype(np.float64)
    n = len(z_np)
    out_pr = np.zeros((K, n, N_STATE))
    for f in range(K):
        i = sf[f]
        xi = np.concatenate([z_np[:, i, :], np.ones((n, 1))], axis=1)
        out_pr[f] = xi @ pb['probes'][i, f]
    pred = out_pr.argmax(-1).T
    ynp = y_te.cpu().numpy()
    pf = (pred == ynp).mean(axis=0)
    # unchanged factors: all f except which ones changed -- caller computes per_factor, easier store all
    return pf.tolist(), float(F.mse_loss(z_hat, z_next))


def effective_slot_predict(m, theta_eff, z, a):
    """Compute predictor output for all slots given explicit effective flat parameter matrices."""
    k, l = m.pred.k, m.pred.l
    A = a.shape[1]
    P = theta_eff.shape[1]
    outs = []
    for i in range(k):
        off = 0
        base = theta_eff[i, off:off + l * l].view(l, l); off += l * l
        eff = theta_eff[i, off:off + A * l * l].view(A, l, l); off += A * l * l
        o = torch.einsum('bml,bl->bm', z[:, i, :].unsqueeze(1), base.transpose(0, 1).unsqueeze(0)) if False else (z[:, i, :] @ base.T)
        per_a = torch.einsum('bl,ajl->baj', z[:, i, :], eff)
        o = o + (per_a * a[:, :, None]).sum(dim=1)
        if m.pred.action_bias:
            offs = theta_eff[i, off:off + A * l].view(A, l)
            o = o + (offs * a[:, :, None].transpose(1, 2)).sum(dim=1) if False else o + (offs.unsqueeze(0) * a[:, :, None]).sum(dim=1)
        outs.append(o)
    return torch.stack(outs, dim=1)


@torch.no_grad()
def score_with_theta(m, theta_eff, x, a, xn, y_te, pb):
    z = m.encode(x)
    z_hat = effective_slot_predict(m, theta_eff, z, a)
    z_next = m.encode(xn, target=True)
    z_np = z_hat.cpu().numpy().astype(np.float64)
    n = len(z_np)
    out_pr = np.zeros((K, n, N_STATE))
    for f in range(K):
        i = pb['slot_for_factor'][f]
        xi = np.concatenate([z_np[:, i, :], np.ones((n, 1))], axis=1)
        out_pr[f] = xi @ pb['probes'][i, f]
    pred = out_pr.argmax(-1).T
    ynp = y_te.cpu().numpy()
    pf = (pred == ynp).mean(axis=0)
    mse = ((z_hat - z_next) ** 2).mean(dim=(0, 2)).cpu().numpy()
    return pf.tolist(), mse.tolist(), float(F.mse_loss(z_hat, z_next))


def pack_venue(q, rules, n_adapt, n_test, seed, device, fixed_seed_split=None):
    S, A, Y, s_id, a_id, pid = pair_table(rules)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(S))
    te_idx, pool_idx = perm[:n_test], perm[n_test:]
    ad_pool = rng.choice(pool_idx, size=n_adapt, replace=False)
    def pack(idxs):
        x = obs_from_sid(s_id[idxs], q)
        xn = obs_from_sid(np.array([np.ravel_multi_index(Y[i], (3, 3, 3, 3)) for i in idxs]), q)
        return (torch.as_tensor(x, device=device), torch.as_tensor(A[idxs].astype(np.float32), device=device),
                torch.as_tensor(xn, device=device), torch.as_tensor(Y[idxs], dtype=torch.long, device=device))
    return pack(ad_pool), pack(te_idx)


@torch.no_grad()
def kalman_step(m, theta_prior, theta_delta, Phi_ad, Z_tgt_ad, lam_rel=1e-2, gate_thresh=None):
    """One closed-form ridge/Kalman solve per slot toward prior theta_prior (delta prior=0 or current delta)."""
    K_slots = theta_prior.shape[0]
    L = Phi_ad.shape[2]
    P = theta_prior.shape[1]
    theta_cur = theta_prior + theta_delta
    new_delta = theta_delta.clone()
    slot_resid_mse = []
    for i in range(K_slots):
        Phi_i = Phi_ad[i]           # (B, L, P)
        # solve on B*L equations stacked: (B*L, P)
        A_mat = Phi_i.reshape(-1, P)
        b_vec = Z_tgt_ad[:, i, :].reshape(-1)
        pred_cur = A_mat @ theta_cur[i]
        res = b_vec - pred_cur
        mse_i = float((res ** 2).mean())
        slot_resid_mse.append(round(mse_i, 5))
        if gate_thresh is not None and mse_i < gate_thresh:
            continue
        G = A_mat.T @ A_mat  # (P, P)
        scale = float(torch.diagonal(G).mean().clamp_min(1e-8))
        lam = lam_rel * scale
        rhs = A_mat.T @ res  # correction relative to current delta (shrink toward current delta with small lam)
        # To shrink toward PRIOR theta_prior rather than current delta: solve absolute W with penalty on W - theta_prior
        # W_new = argmin ||A W - b||^2 + lam ||W - W_prior||^2
        rhs_abs = A_mat.T @ b_vec + lam * theta_prior[i]
        W_new = torch.linalg.solve(G + lam * torch.eye(P, device=G.device), rhs_abs)
        new_delta[i] = W_new - theta_prior[i]
    return new_delta, slot_resid_mse


@torch.no_grad()
def kalman_online_rls(m, theta_prior, Phi_stream_list, Z_stream_list, lam_rel=1e-2, gamma=0.0, gate_mode='auto', gate_thresh=0.02):
    """Sequential recursive least squares across a stream of single transitions (online experience)."""
    K_slots = theta_prior.shape[0]
    P = theta_prior.shape[1]
    dev = theta_prior.device
    # Maintain posterior covariance P_cov per slot relative to prior precision (init lam * I)
    # Standard RLS with forgetting toward prior: W_t = W_{t-1} + K_t (y_t - a_t^T W_{t-1}) when active
    theta_cur = theta_prior.clone()
    C_inv = [torch.eye(P, device=dev) * 100.0 for _ in range(K_slots)]  # inverse prior covariance scale
    for step_t in range(len(Phi_stream_list)):
        Phi_t = Phi_stream_list[step_t]  # (K, 1, L, P)
        Z_t = Z_stream_list[step_t]
        for i in range(K_slots):
            A_mat = Phi_t[i].reshape(-1, P)  # (L, P)
            b_vec = Z_t[i].reshape(-1)
            res = b_vec - A_mat @ theta_cur[i]
            if gate_mode == 'thresh' and float((res ** 2).mean()) < gate_thresh:
                continue
            C = C_inv[i]
            AC = A_mat @ C
            denom = torch.eye(A_mat.shape[0], device=dev) + AC @ A_mat.T
            K_gain = torch.linalg.solve(denom, AC).T  # (P, L)
            theta_cur[i] = theta_cur[i] + K_gain @ res
            C_inv[i] = C - K_gain @ AC
        # relax C toward prior covariance slightly each step (forgetting toward prior info)
    return theta_cur - theta_prior


def _run_one(job):
    t0 = time.time()
    device = 'cuda'
    base_job = dict(pred_kind='slot_bilinear', reg=job['base_reg'], train_h=job.get('train_h', 1),
                    n_train=128, T=2000, l=4, action_bias=True, seed=job['seed'])
    m, meta, b_row = train_model(base_job, device)
    pb = meta['pb']
    q = meta['q']
    m.eval()
    th_prior = torch.cat([
        m.pred.base.reshape(K, -1),
        m.pred.effects.reshape(K, -1),
        m.pred.offsets.reshape(K, -1) if m.pred.action_bias else torch.zeros(K, 0, device=device)
    ], dim=1).detach().clone() if False else None
    # build theta_prior matching extract_theta_and_phi order per slot
    th_list = []
    for i in range(K):
        parts = [m.pred.base[i].reshape(-1), m.pred.effects[i].reshape(-1)]
        if m.pred.action_bias:
            parts.append(m.pred.offsets[i].reshape(-1))
        th_list.append(torch.cat(parts, dim=0))
    theta_prior = torch.stack(th_list, dim=0).detach().clone()
    phi_err = verify_phi_identity(m.pred, device=device)
    assert phi_err < 1e-4, f'phi identity mismatch {phi_err}'
    with torch.no_grad():
        zt_chk = torch.randn(19, K, 4, device=device)
        at_chk = torch.randint(0, 2, (19, 4), device=device).float()
        eff_err = float((effective_slot_predict(m, theta_prior, zt_chk, at_chk) - m.pred(zt_chk, at_chk)).abs().max())
    assert eff_err < 1e-4, f'effective predict mismatch {eff_err}'

    out_row = dict(job, base_p_exact=b_row['p_exact'], base_r8=b_row['roll_exact'][7], phi_err=phi_err, venues={})

    # Gradient baseline full fine-tune (frozen target EMA or moving EMA as before) for comparison
    for vname, rules in VENUES.items():
        vres = {'kalman_batch': {}, 'kalman_gate': {}, 'kalman_online': {}, 'gd_frozen_enc_pred': {}}
        n_adapt_list = job.get('n_adapt_list', [8, 12, 16, 24, 32, 64])
        # fixed test set of 400 per venue for all n_adapt
        S, A, Y, s_id, a_id, _ = pair_table(rules)
        rng = np.random.default_rng(5000 + job['seed'])
        perm = rng.permutation(len(S))
        te_idx = perm[:400]
        pool_idx = perm[400:]
        x_te = torch.as_tensor(obs_from_sid(s_id[te_idx], q), device=device)
        xn_te = torch.as_tensor(obs_from_sid(np.array([np.ravel_multi_index(Y[i], (3, 3, 3, 3)) for i in te_idx]), q), device=device)
        a_te = torch.as_tensor(A[te_idx].astype(np.float32), device=device)
        y_te = torch.as_tensor(Y[te_idx], dtype=torch.long, device=device)
        changed_f = [i for i in range(K) if rules[i] != BASE_RULES[i]]

        for n_ad in n_adapt_list:
            ad_pool = np.random.default_rng(6000 + job['seed']).choice(pool_idx, size=n_ad, replace=False)
            x_ad = torch.as_tensor(obs_from_sid(s_id[ad_pool], q), device=device)
            xn_ad = torch.as_tensor(obs_from_sid(np.array([np.ravel_multi_index(Y[i], (3, 3, 3, 3)) for i in ad_pool]), q), device=device)
            a_ad = torch.as_tensor(A[ad_pool].astype(np.float32), device=device)
            # target codes for adaptation (frozen teacher targets)
            with torch.no_grad():
                Z_tgt_ad = m.target_enc(xn_ad)

            def eval_delta(delta):
                pf, smse, _ = score_with_theta(m, theta_prior + delta, x_te, a_te, xn_te, y_te, pb)
                pf_a = np.array(pf)
                ch = float(np.mean(pf_a[changed_f]))
                unch = float(np.mean([pf_a[i] for i in range(K) if i not in changed_f]))
                unch_ex = float(np.mean(np.all(np.isclose(pf_a, pf_a), axis=0)))  # compute below properly
                return round(ch, 4), round(unch, 4)

            # exact unchanged joint exact requires sample-level; compute directly helper:
            @torch.no_grad()
            def eval_full(delta):
                z = m.encode(x_te)
                z_hat = effective_slot_predict(m, theta_prior + delta, z, a_te)
                z_np = z_hat.cpu().numpy().astype(np.float64)
                n = len(z_np)
                out_pr = np.zeros((K, n, N_STATE))
                for f in range(K):
                    si = pb['slot_for_factor'][f]
                    xi = np.concatenate([z_np[:, si, :], np.ones((n, 1))], axis=1)
                    out_pr[f] = xi @ pb['probes'][si, f]
                pred = out_pr.argmax(-1).T
                ynp = y_te.cpu().numpy()
                ch_acc = float(np.mean([(pred[:, f] == ynp[:, f]).mean() for f in changed_f]))
                unch_idx = [f for f in range(K) if f not in changed_f]
                unch_joint = float((pred[:, unch_idx] == ynp[:, unch_idx]).all(axis=1).mean())
                mse = float(F.mse_loss(z_hat, m.encode(xn_te, target=True)))
                return dict(ch=round(ch_acc, 4), unch_joint=round(unch_joint, 4), mse=round(mse, 5))

            # 1. Batch Kalman closed form at different shrinkage strengths lam_rel
            vres['kalman_batch'][str(n_ad)] = {}
            _, Phi_ad = extract_theta_and_phi(m.pred, m.encode(x_ad), a_ad)
            for lam_rel in [1e-3, 1e-2, 0.1, 1.0]:
                delta, resid = kalman_step(m, theta_prior, torch.zeros_like(theta_prior), Phi_ad, Z_tgt_ad, lam_rel=lam_rel)
                vres['kalman_batch'][str(n_ad)][str(lam_rel)] = dict(**eval_full(delta), resid=resid)

            # 2. Error-gated Kalman: only slots whose prior residual MSE exceeds threshold get updated
            vres['kalman_gate'][str(n_ad)] = {}
            prior_pf, prior_smse, _ = score_with_theta(m, theta_prior, x_te, a_te, xn_te, y_te, pb)
            for thresh in [0.02, 0.05, 0.1]:
                delta, resid = kalman_step(m, theta_prior, torch.zeros_like(theta_prior), Phi_ad, Z_tgt_ad,
                                          lam_rel=1e-2, gate_thresh=thresh)
                updated_slots = [i for i, r in enumerate(resid) if r >= thresh]
                updated_factors = sorted([f for f in range(K) if pb['slot_for_factor'][f] in updated_slots])
                vres['kalman_gate'][str(n_ad)][str(thresh)] = dict(**eval_full(delta), updated_slots=updated_slots, updated_factors=updated_factors)

            # 3. Online RLS streaming through n_ad experiences one by one (in random order), one pass!
            vres['kalman_online'][str(n_ad)] = {}
            order = np.random.default_rng(7000 + job['seed'] + n_ad).permutation(n_ad)
            Phi_stream = [Phi_ad[:, order[k:k+1]] for k in range(n_ad)]
            Z_stream = [Z_tgt_ad[order[k]] for k in range(n_ad)]
            delta_on = kalman_online_rls(m, theta_prior, Phi_stream, Z_stream)
            vres['kalman_online'][str(n_ad)] = dict(**eval_full(delta_on))

            # 4. Gradient full fine-tune baseline (only run on n_ad=16,32 to save time)
            if n_ad in (16, 32):
                vres['gd_frozen_enc_pred'][str(n_ad)] = {}
                for lr in [2e-3, 1e-2]:
                    mm = copy.deepcopy(m)
                    for p in mm.parameters():
                        p.requires_grad_(False)
                    for p in mm.pred.parameters():
                        p.requires_grad_(True)
                    opt = torch.optim.AdamW(mm.pred.parameters(), lr=lr, weight_decay=0.0)
                    mm.train()
                    for st in range(160):
                        zh = mm.pred(mm.encode(x_ad), a_ad)
                        loss = F.mse_loss(zh, mm.target_enc(xn_ad))
                        opt.zero_grad(); loss.backward(); opt.step()
                    mm.eval()
                    with torch.no_grad():
                        z_np = mm.pred(mm.encode(x_te), a_te).cpu().numpy().astype(np.float64)
                    out_pr = np.zeros((K, len(z_np), N_STATE))
                    for f in range(K):
                        si = pb['slot_for_factor'][f]
                        xi = np.concatenate([z_np[:, si, :], np.ones((len(z_np), 1))], axis=1)
                        out_pr[f] = xi @ pb['probes'][si, f]
                    pred = out_pr.argmax(-1).T
                    ynp = y_te.cpu().numpy()
                    ch_acc = float(np.mean([(pred[:, f] == ynp[:, f]).mean() for f in changed_f]))
                    unch_idx = [f for f in range(K) if f not in changed_f]
                    unch_joint = float((pred[:, unch_idx] == ynp[:, unch_idx]).all(axis=1).mean())
                    vres['gd_frozen_enc_pred'][str(n_ad)][str(lr)] = dict(ch=round(ch_acc, 4), unch_joint=round(unch_joint, 4))
        out_row['venues'][vname] = vres

    # Reversal A -> B -> A fast-weight swap test (at n_ad=16)
    # Keep base m frozen; compute fast delta for venue B and venue A from separate tiny buffers, switch without overwriting prior.
    rev = {}
    for tag, rules in [('A_base', BASE_RULES), ('B_shift', [0, 1, 4, 3])]:
        pack_tr, pack_te = pack_venue(q, rules, 16, 400, seed=888 + job['seed'], device=device)
        (x_ad, a_ad, xn_ad, _), (x_te, a_te, xn_te, y_te) = pack_tr, pack_te
        with torch.no_grad():
            _, Phi = extract_theta_and_phi(m.pred, m.encode(x_ad), a_ad)
            Zt = m.target_enc(xn_ad)
            delta, _ = kalman_step(m, theta_prior, torch.zeros_like(theta_prior), Phi, Zt, lam_rel=1e-2)
            z_np = effective_slot_predict(m, theta_prior + delta, m.encode(x_te), a_te).detach().cpu().numpy().astype(np.float64)
            out_pr = np.zeros((K, len(z_np), N_STATE))
            for f in range(K):
                si = pb['slot_for_factor'][f]
                xi = np.concatenate([z_np[:, si, :], np.ones((len(z_np), 1))], axis=1)
                out_pr[f] = xi @ pb['probes'][si, f]
            rev[tag] = dict(per_factor=[round(float(v), 4) for v in (out_pr.argmax(-1).T == y_te.cpu().numpy()).mean(axis=0)],
                            all_exact=round(float((out_pr.argmax(-1).T == y_te.cpu().numpy()).all(axis=1).mean()), 4))
    out_row['reversal'] = dict(delta_B_on_A=None)
    # cross-apply: delta_A applied to venue B test and delta_B applied to venue A test, and delta_A restored on venue A
    packs = {tag: pack_venue(q, rules, 16, 400, seed=888 + job['seed'], device=device)[1] for tag, rules in [('A', BASE_RULES), ('B', [0, 1, 4, 3])]}
    deltas = {}
    for tag, rules in [('A', BASE_RULES), ('B', [0, 1, 4, 3])]:
        (x_ad, a_ad, xn_ad, _), _ = pack_venue(q, rules, 16, 400, seed=888 + job['seed'], device=device)
        _, Phi = extract_theta_and_phi(m.pred, m.encode(x_ad), a_ad)
        deltas[tag], _ = kalman_step(m, theta_prior, torch.zeros_like(theta_prior), Phi, m.target_enc(xn_ad), lam_rel=1e-2)
    cross = {}
    for dtag, delta in deltas.items():
        for ttag, (x_te, a_te, xn_te, y_te) in packs.items():
            z_np = effective_slot_predict(m, theta_prior + delta, m.encode(x_te), a_te).detach().cpu().numpy().astype(np.float64)
            out_pr = np.zeros((K, len(z_np), N_STATE))
            for f in range(K):
                si = pb['slot_for_factor'][f]
                xi = np.concatenate([z_np[:, si, :], np.ones((len(z_np), 1))], axis=1)
                out_pr[f] = xi @ pb['probes'][si, f]
            cross[f'delta_{dtag}_on_venue_{ttag}_all_exact'] = round(float((out_pr.argmax(-1).T == y_te.cpu().numpy()).all(axis=1).mean()), 4)
    out_row['cross_venue_swap'] = cross
    out_row['slot_for_factor'] = pb['slot_for_factor']
    out_row['wall_s'] = round(time.time() - t0, 2)
    return out_row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='results/first_principles/yp_kalman.json')
    ap.add_argument('--workers', type=int, default=4)
    args = ap.parse_args()
    jobs = []
    for base_reg in ['nce_sparse', 'white_sparse']:
        for seed in range(6):
            jobs.append(dict(base_reg=base_reg, seed=seed, train_h=1, n_adapt_list=[8, 16, 32, 64]))
    out_path = Path(args.out)
    rows = json.loads(out_path.read_text(encoding='utf-8')) if out_path.exists() else []
    done = {(r['base_reg'], r['seed']) for r in rows}
    todo = [j for j in jobs if (j['base_reg'], j['seed']) not in done]
    ctx = mp.get_context('spawn')
    t0 = time.time()
    with ctx.Pool(args.workers) as pool:
        for i, r in enumerate(pool.imap_unordered(_run_one, todo), 1):
            rows.append(r)
            out_path.write_text(json.dumps(rows, indent=1), encoding='utf-8')
            kb = r['venues']['B_1slot_f2']['kalman_batch']['32']
            print(f"[kalman {i}/{len(todo)}] {r['base_reg']} seed={r['seed']} base={r['base_p_exact']:.3f} "
                  f"B32 best lam ch/unch={[ (l, kb[l]['ch'], kb[l]['unch_joint']) for l in kb ]} "
                  f"cross={r['cross_venue_swap']} t={r['wall_s']}s", flush=True)
    print(f"Done in {time.time()-t0:.1f}s", flush=True)


if __name__ == '__main__':
    main()
