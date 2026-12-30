"""冻结联合诊断：仅消费逐球坐标，不加载模型、不训练、不写结果。"""
import argparse
import json
from pathlib import Path

import numpy as np

HORIZONS = (4, 8)
SHADES = (1., .7, .45)  # Same as mjepa.world.SHADE, checked in tests; NumPy-only scoring.
OBJECTS = ('ball0', 'ball1', 'ball2', 'centroid')


def motion_ids(seeds):
    s = np.asarray(seeds)
    if s.ndim != 1 or not s.size or s.dtype.kind not in 'ui' or np.any(s < 0):
        raise ValueError('motion_seed must be a nonempty vector of nonnegative integers')
    if len(np.unique(s)) != len(s):
        raise ValueError('duplicate motion seeds are not independent observations')
    return s


def _positions(x, shape, name):
    a = np.asarray(x)
    if a.shape != shape or a.dtype.kind not in 'fiu' or not np.isfinite(a).all():
        raise ValueError(f'{name}: expected finite real coordinates with shape {shape}')
    a = a.astype(np.float64, copy=False)
    centroid = np.average(a, axis=-2, weights=SHADES)
    return np.concatenate([a, centroid[..., None, :]], axis=-2)


def _power(a):
    return np.mean(a * a, axis=-1)  # squared px per axis


def _moments(y, p, strong):
    """One horizon and object, no pooling of motion seeds. y: N,A/B,xy; p: N,bg,A/B,xy."""
    m = y.mean(axis=1)
    d = (y[:, 0] - y[:, 1]) / 2
    pm = p.mean(axis=2)
    pd = (p[:, :, 0] - p[:, :, 1]) / 2
    values = {'true_branch_mse': _power(d),
              'bg_mid_mse': _power(pm[:, 0] - pm[:, 1]),
              'bg_branch_mse': _power(pd[:, 0] - pd[:, 1]),
              'bg_mse': _power(p[:, 0] - p[:, 1]).mean(axis=1)}
    if strong is not None:
        values['strong_mse'] = _power(strong[:, None, :] - y).mean(axis=1)
    for i, prefix in enumerate(('clean_', 'bg_')):
        dot = (pd[:, i] * d).mean(axis=-1)
        loss = _power(p[:, i] - y)
        swapped = _power(p[:, i] - y[:, ::-1])
        values[prefix + 'mse_xy'] = loss.mean(axis=1)
        values[prefix + 'midpoint_mse'] = _power(pm[:, i] - m)
        values[prefix + 'fork_mse'] = _power(pd[:, i] - d)
        values[prefix + 'projection'] = dot
        values[prefix + 'response_mse'] = _power(pd[:, i])
        values[prefix + 'choice'] = .5 + .5 * np.sign(swapped - loss).mean(axis=1)
        values[prefix + 'match'] = .5 + .5 * np.sign(dot)
    return values


def _ratio(a, b):
    return np.divide(a, b, out=np.full_like(a, np.nan), where=b > 0)


def _metrics(means):
    """Recompute ratios, square roots and max AFTER each whole-seed resample."""
    energy = means['true_branch_mse']
    out = {'true_branch_rms': np.sqrt(energy),
           'bg_drift_rms': np.sqrt(means['bg_mse']),
           'bg_midpoint_drift_rms': np.sqrt(means['bg_mid_mse']),
           'bg_branch_drift_rms': np.sqrt(means['bg_branch_mse']),
           'bg_relative_drift': np.sqrt(_ratio(means['bg_mse'], energy))}
    for prefix in ('clean_', 'bg_'):
        mse = means[prefix + 'mse_xy']
        err = means[prefix + 'fork_mse']
        dot = means[prefix + 'projection']
        response = means[prefix + 'response_mse']
        out.update({prefix + 'mse': mse, prefix + 'rmse': np.sqrt(mse),
                    prefix + 'midpoint_mse': means[prefix + 'midpoint_mse'],
                    prefix + 'branch_mse': err, prefix + 'branch_skill': 1 - _ratio(err, energy),
                    prefix + 'alpha': _ratio(dot, energy),
                    prefix + 'amplitude_ratio': np.sqrt(_ratio(response, energy)),
                    prefix + 'cosine': _ratio(dot, np.sqrt(energy * response)),
                    prefix + 'choice': means[prefix + 'choice'],
                    prefix + 'match': means[prefix + 'match']})
    worst = np.maximum(out['clean_mse'], out['bg_mse'])
    out['G_oracle_mid'] = 1 - _ratio(worst, energy)
    if 'strong_mse' in means:
        out['strong_rmse'] = np.sqrt(means['strong_mse'])
        out['G_strong'] = 1 - _ratio(worst, means['strong_mse'])
    return out


def _resample(matrix, draws, rng):
    """First row is the sample sum. One common index vector per replicate across ALL cells."""
    n, width = matrix.shape
    sums = np.empty((draws + 1, width))
    sums[0] = matrix.sum(axis=0)
    for start in range(1, draws + 1, 64):
        size = min(64, draws + 1 - start)
        ids = rng.integers(0, n, size=(size, n))
        offsets = n * np.arange(size)[:, None]
        counts = np.bincount((ids + offsets).ravel(), minlength=size * n)
        sums[start:start + size] = counts.reshape(size, n) @ matrix
    return sums


def _cell(stats, counts):
    count = int(counts[0])
    if not count:
        return {'n_pairs': 0, 'metrics': None, 'ci95': None}
    means = {k: _ratio(v, counts) for k, v in stats.items()}
    values = _metrics(means)
    point = {k: float(v[0]) if np.isfinite(v[0]) else None for k, v in values.items()}
    result = {'n_pairs': count, 'metrics': point, 'ci95': None}
    if len(counts) > 1:
        # Do not silently drop empty strata or zero-denominator bootstrap replicates.
        result['ci95'] = {
            k: np.quantile(v[1:], [.025, .975]).tolist()
            if count >= 2 and np.isfinite(v).all() else None for k, v in values.items()}
    return result


def report(motion_seed, truth, prediction, *, strong=None, draws=0, bootstrap_seed=0):
    """N seeds; truth[N,branch,h,ball,xy], prediction[N,bg,branch,h,ball,xy].

    strong[N,h,ball,xy] is one exact-two-position prediction, blind to branch and background.
    One call evaluates one method, model seed and readout. Do not pool model seeds as samples.
    """
    n = len(motion_ids(motion_seed))
    if not isinstance(draws, (int, np.integer)) or draws < 0 or draws == 1:
        raise ValueError('draws must be zero or at least two')
    y = _positions(truth, (n, 2, 2, 3, 2), 'truth')
    p = _positions(prediction, (n, 2, 2, 2, 3, 2), 'prediction')
    if strong is not None:
        strong = _positions(strong, (n, 2, 3, 2), 'strong')
    # A/B kept together. An out-of-range coordinate in either branch takes the whole pair out.
    inside = ((y[..., :3, :] >= 10) & (y[..., :3, :] <= 54)).all(axis=(1, 3, 4))
    cells, matrices = [], []
    for j, h in enumerate(HORIZONS):
        masks = {'all': np.ones(n, bool), 'in': inside[:, j], 'out': ~inside[:, j]}
        for k, obj in enumerate(OBJECTS):
            ref = None if strong is None else strong[:, j, k]
            terms = _moments(y[:, :, j, k], p[:, :, :, j, k], ref)
            matrix = np.column_stack([np.ones(n), *terms.values()])
            for label, keep in masks.items():
                cells.append((f'h{h}', obj, label))
                matrices.append(matrix * keep[:, None])

    sums = _resample(np.hstack(matrices), draws, np.random.default_rng(bootstrap_seed))
    blocks = sums.reshape(draws + 1, len(cells), -1)
    scores = {}
    for i, (h, obj, label) in enumerate(cells):
        stats = dict(zip(terms, blocks[:, i, 1:].T))
        row = _cell(stats, blocks[:, i, 0])
        scores.setdefault(h, {}).setdefault(obj, {})[label] = row
    return {'space': 'physical_xy_px_per_axis', 'n_motion_seeds': n,
            'bootstrap': {'draws': int(draws), 'seed': int(bootstrap_seed),
                          'method': 'paired_motion_seed_percentile_marginal'},
            'scores': scores}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('npz', type=Path, help='motion_seed, truth, prediction, 可选 strong/real/copy/linear')
    parser.add_argument('--draws', type=int, default=0)
    parser.add_argument('--bootstrap-seed', type=int, default=0)
    args = parser.parse_args()
    with np.load(args.npz, allow_pickle=False) as data:
        common = dict(motion_seed=data['motion_seed'], truth=data['truth'], strong=data.get('strong'),
                      draws=args.draws, bootstrap_seed=args.bootstrap_seed)
        rows = {'prediction': report(prediction=data['prediction'], **common)}
        for name in ('real', 'copy', 'linear'):
            if name in data:
                rows[name] = report(prediction=data[name], **common)
    print(json.dumps(rows, allow_nan=False, indent=2))


if __name__ == '__main__':
    main()
