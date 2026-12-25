"""Audit of pure-JEPA collapse vs predictor generalization, plus JEPA-loss on/off controls (v0.5).

Context: repository reports up to v0.4 measured pure-JEPA quality with a ridge readout from
PREDICTED latent z_hat to next factors, which conflates two distinct failure modes:
  (A) representation collapse / information loss in the encoder (measured here by z_t -> s_t readout and effective rank);
  (B) predictor generalization error to unseen factor combinations (measured by z_hat -> y readout).

Part A sweeps VICReg whitening strength {0, 0.05, 0.5, 2.0} with/without BilinearActionCell
action offsets (action_bias) under pure latent prediction (obs=0), reporting all three probes.

Part B directly answers the missing control highlighted in the Dec 2026 community audits of
JEPA robotics reproductions: does adding the JEPA latent-prediction term help on top of
next-observation prediction? Same encoder/cell budget, identical data splits and steps.

Usage: python research/pure_jepa_bias_audit.py [--workers 4]
"""
import argparse, json, multiprocessing as mp, os, sys, time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'research'))

STEPS = 1500
Q_SEEDS = (991, 992, 993)
SEEDS = (0, 1, 2)


def run_one(job):
    part, name, weights, action_bias, n_train, mix_seed, seed = job
    import torch
    torch.set_num_threads(1)
    import warp_mixed_observation as wmo
    q = wmo.mixing_matrix(4, seed=mix_seed)
    torch.manual_seed(seed)
    model = wmo.BilinearMixedWARP(4, 12, action_bias=action_bias)
    tr, te = wmo.make_split(4, q, seed=123 + seed, n_train=n_train, n_test=260)
    t0 = time.time()
    wmo.train(model, weights, tr, STEPS, seed, lr=3e-3)
    pr = wmo.probe_slots(model, tr, te, 4)
    out = dict(part=part, variant=name, action_bias=action_bias, n_train=n_train,
               mix_seed=mix_seed, seed=seed, params=sum(p.numel() for p in model.parameters() if p.requires_grad))
    ev = wmo.evaluate(model, te, q)
    out['z_eff_rank'] = ev['latent_eff_rank']
    if weights.get('obs', 1.0) == 0.0:
        rp = wmo.readout_probe(model, tr, te, 4)
        out['z_readout'] = rp['z_readout_all_exact']
        out['znext_readout'] = rp['znext_readout_all_exact']
        out['zhat_readout'] = rp['readout_all_exact']
    else:
        out['obs_decode_exact'] = ev['all_exact']
        rp = wmo.readout_probe(model, tr, te, 4)
        out['z_readout'] = rp['z_readout_all_exact']
        out['zhat_readout'] = rp['readout_all_exact']
    gates = np.asarray(out_gates := model.cell.action_column_norms().detach().numpy())
    assignment = pr['assignment']
    out['gate_selectivity'] = float(np.mean([gates[i, assignment[i]] / max(gates[i].sum(), 1e-12) for i in range(4)]))
    out['slot_specificity'] = float(pr['specificity'])
    out['time_s'] = round(time.time() - t0, 2)
    return out


def summarize(rows, keys):
    out = {}
    for k in keys:
        vals = np.array([r[k] for r in rows], dtype=float)
        out[k] = round(float(vals.mean()), 4)
        out[k + '_min'] = round(float(vals.min()), 4)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=4)
    args = ap.parse_args()
    jobs = []
    # Part A: pure JEPA (no observation reconstruction loss)
    for whiten in (0.0, 0.05, 0.5, 2.0):
        for ab in (False, True):
            w = dict(obs=0.0, jepa=1.0, whiten=whiten, sparse=2e-3)
            label = f'pure_vic{whiten}' + ('_bias' if ab else '')
            for n_train in (64, 128):
                for mq in Q_SEEDS:
                    for s in SEEDS:
                        jobs.append(('A_pure_jepa', label, w, ab, n_train, mq, s))
    # Part B: JEPA loss on/off on top of next-observation prediction
    for jepa_w in (0.0, 0.5, 2.0):
        for ab in (False, True):
            w = dict(obs=1.0, jepa=jepa_w, whiten=0.05 if jepa_w > 0 else 0.0, sparse=2e-3 if jepa_w > 0 else 0.0)
            label = f'obs_jepa{jepa_w}' + ('_bias' if ab else '')
            for n_train in (64, 128):
                for mq in Q_SEEDS:
                    for s in SEEDS:
                        jobs.append(('B_jepa_loss_on_off', label, w, ab, n_train, mq, s))

    t0 = time.time()
    with mp.Pool(args.workers) as pool:
        rows = pool.map(run_one, jobs)
    elapsed = round(time.time() - t0, 1)

    grouped = {}
    for r in rows:
        key = (r['part'], r['variant'], r['n_train'])
        grouped.setdefault(key, []).append(r)

    summary_table = []
    for (part, label, n_train), rs in sorted(grouped.items()):
        metrics = ['z_readout', 'z_eff_rank', 'gate_selectivity', 'slot_specificity']
        if part == 'A_pure_jepa':
            metrics += ['zhat_readout', 'znext_readout']
        else:
            metrics += ['obs_decode_exact', 'zhat_readout']
        summary_table.append(dict(part=part, variant=label, n_train=n_train, runs=len(rs),
                                  **summarize(rs, metrics)))

    out = dict(
        protocol=dict(steps=STEPS, q_seeds=list(Q_SEEDS), seeds=list(SEEDS),
                      n_test=260, lr=3e-3, batch=min(64, 64)),
        rows=rows, summary=summary_table, elapsed_s=elapsed,
    )
    path = os.path.join(ROOT, 'results', 'pure_jepa_bias_audit.json')
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(out, f, indent=2)
    print(f'saved {path} ({len(rows)} runs, {elapsed}s)', flush=True)
    for s in summary_table:
        print(json.dumps(s), flush=True)


if __name__ == '__main__':
    main()
