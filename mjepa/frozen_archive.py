"""只读复算 solve 的历史配对分数。只分解潜空间，不推算物理分岔。"""
import argparse
import json
import math
from pathlib import Path
from statistics import fmean


def decompose(row):
    """One horizon, one model seed. Losses are means over both branches and coordinates."""
    model, real, copy = (row[k] for k in ('model', 'real', 'copy'))
    direct, swapped = model['mse'], model['swapped_mse']
    energy, gain = real['swapped_mse'] / 4, copy['mse'] - direct
    skill = model['delta_skill']
    if not all(math.isfinite(x) and x >= 0 for x in (direct, swapped, energy, copy['mse'])):
        raise ValueError('invalid squared error')
    if (real['mse'] != 0 or copy['delta_skill'] != 0
            or not math.isclose(copy['mse'], copy['swapped_mse'], abs_tol=1e-12)):
        raise ValueError('expected exact real and branch-blind copy controls')
    if energy <= 0 or not math.isfinite(skill):
        raise ValueError('undefined archive delta_skill or zero real separation')

    # swapped - direct = 4 E<d_hat,d>, real.swapped = 4 E||d||².
    alpha = (swapped - direct) / (4 * energy)
    branch = (1 - skill) * energy
    mid = direct - branch
    # E||d_hat||²/E||d||² = 2 alpha - skill >= alpha² (Cauchy).
    if (mid < -1e-10 or copy['mse'] < energy - 1e-10 or
            2 * alpha - skill < alpha**2 - 1e-9):
        raise ValueError('inconsistent paired scores')
    return dict(choice=model['choice'], match=model['match'], delta_skill=skill, alpha=alpha,
                midpoint_mse=mid, branch_mse=branch, true_branch_power=energy,
                gain_vs_copy=gain, branch_gain=skill * energy, midpoint_gain=gain - skill * energy,
                branch_gain_share=skill * energy / gain if gain > 0 else None,
                centroid_rmse_px_per_axis=model['px'])


def archive(scores, suppress=True):
    runs = [r for r in scores['runs'] if r['head_kind'] == 'wide' and r['suppress'] == suppress]
    if not runs or len({r['seed'] for r in runs}) != len(runs):
        raise ValueError('requested wide variant missing or duplicate model seed')
    result = {}
    for horizon in ('4', '8'):
        rows = {str(r['seed']): decompose(r['tests']['acceleration'][horizon]) for r in runs}
        # Compare dimensionless fractions before averaging; embedding scales differ by seed.
        mean = {}
        for field in ('choice', 'match', 'delta_skill', 'alpha', 'branch_gain_share',
                      'centroid_rmse_px_per_axis'):
            values = [r[field] for r in rows.values()]
            mean[field] = fmean(values) if None not in values else None
        result['h' + horizon] = {'by_model_seed': rows, 'mean_of_seeds': mean}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('scores', type=Path, help='已有 solve scores.json')
    parser.add_argument('--suppress', choices=(0, 1), type=int, default=1)
    args = parser.parse_args()
    scores = json.loads(args.scores.read_text(encoding='utf-8'))
    print(json.dumps(archive(scores, bool(args.suppress)), indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
