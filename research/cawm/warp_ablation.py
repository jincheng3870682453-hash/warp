"""WARP v0.3 aligned-input ablation.

Same CAWM/WARP architecture, data splits, optimizer and training steps for every
variant. Only loss terms change. This isolates what the original toy result does
(and does not) attribute to JEPA, whitening and action sparsity.
"""
import argparse, json, os, time
import numpy as np
import torch
import torch.nn.functional as F

from research.cawm.experiment import (ADAPT_RULES, BASE_RULES, N_STATE, SplitData, CAWM,
                             count_params, evaluate, onehot_state, vicreg_loss)

VARIANTS = {
    'full':       dict(jepa=0.5, whiten=0.05, sparse=2e-3),
    'no_whiten':  dict(jepa=0.5, whiten=0.0,  sparse=2e-3),
    'no_sparse':  dict(jepa=0.5, whiten=0.05, sparse=0.0),
    'no_jepa':    dict(jepa=0.0, whiten=0.05, sparse=2e-3),
    'sparse_only': dict(jepa=0.0, whiten=0.0, sparse=2e-3),
    'jepa_only':  dict(jepa=0.5, whiten=0.0,  sparse=0.0),
    'whiten_only': dict(jepa=0.0, whiten=0.05, sparse=0.0),
    'ce_only':    dict(jepa=0.0, whiten=0.0,  sparse=0.0),
}


def train(model, train_data, weights, steps, seed):
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    rng = np.random.default_rng(seed)
    n = len(train_data['x'])
    bs = min(64, n)
    model.train()
    for _ in range(steps):
        idx = rng.choice(n, size=bs, replace=False)
        x, a, y = train_data['x'][idx], train_data['a'][idx], train_data['y'][idx]
        logits, aux = model(x, a, x_next=onehot_state(y))
        ce = F.cross_entropy(logits.reshape(-1, N_STATE), y.reshape(-1))
        loss = ce
        if weights['jepa']:
            loss = loss + weights['jepa'] * F.mse_loss(aux['preds'], aux['z_next'])
        if weights['whiten']:
            loss = loss + weights['whiten'] * vicreg_loss(aux['z'])
        if weights['sparse']:
            loss = loss + weights['sparse'] * sum(p.action_group_norms().sum() for p in model.predictors)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        model.ema_update()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--steps', type=int, default=1200)
    ap.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
    ap.add_argument('--sizes', type=int, nargs='+', default=[32, 64])
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--out', default=os.path.join(os.path.dirname(__file__), '..', '..', 'results', 'ablation_v03.json'))
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    rows = []
    t0 = time.time()
    for variant, weights in VARIANTS.items():
        for seed in args.seeds:
            for n_train in args.sizes:
                torch.manual_seed(seed)
                data = SplitData(BASE_RULES, seed=123 + seed, n_train=n_train)
                model = CAWM()
                start = time.time()
                train(model, data.train, weights, args.steps, seed)
                metrics = evaluate(model, data.test)
                row = dict(variant=variant, seed=seed, n_train=n_train,
                           steps=args.steps, params=count_params(model),
                           train_time_s=round(time.time() - start, 3), **metrics)
                rows.append(row)
                gates = np.asarray(metrics['action_group_norms'])
                selectivity = float(np.trace(gates) / max(gates.sum(), 1e-12))
                print(f"{variant:10s} seed={seed} N={n_train:3d} exact={metrics['all_exact']:.3f} "
                      f"rank={metrics['latent_eff_rank']:.2f} gate_diag={selectivity:.3f}", flush=True)
    payload = dict(config=dict(steps=args.steps, seeds=args.seeds, sizes=args.sizes,
                               variants=VARIANTS, params=count_params(CAWM()),
                               protocol='Same aligned-input CAWM; only loss weights change.'),
                   rows=rows)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, 'w', encoding='utf-8') as f:
        json.dump(payload, f, indent=2)
    print('saved', os.path.abspath(args.out), 'elapsed_s', round(time.time() - t0, 1))


if __name__ == '__main__':
    main()
