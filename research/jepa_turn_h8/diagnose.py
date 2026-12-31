"""After locking predictions: stratify reversal errors by crowding of the moving token."""
import json
from pathlib import Path

import numpy as np
import torch

from . import candidate as c
from .evaluate import SPLITS, check, routes


def nearest(seed, n):
    # Evaluation metadata only. The generator samples radius and orientation first.
    rng = np.random.default_rng(seed)
    rng.uniform(size=(n, 2))
    xy = rng.uniform(14., 50., (n, 3, 2))
    i = np.arange(n)
    b = i % 3
    d = np.linalg.norm(xy - xy[i, b, None], axis=2)
    d[i, b] = np.inf
    return d.min(1)


def win(p, y):
    delta = p[0::2, 3].double() - p[1::2, 3].double()
    truth = y[0::2].double() - y[1::2].double()
    return (.5 + .5 * (delta * truth).sum(1).sign()).cpu().numpy()


@torch.inference_mode()
def run():
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    cfg = c.settings()
    models = [c.load_wide(j) for j in range(3)]
    start, blocks, _, _ = SPLITS['confirmation']
    rows, distances = [], []
    for j in range(blocks):
        _, x, y, _ = next(routes(start+j))
        results = []
        for w in models:
            old, new = c.compare(w, x, cfg)
            truth = w.target_encode(y.to(w.S0))
            results.append(np.stack([win(old, truth), win(new, truth)]))
        rows.append(np.stack(results))
        distances.append(nearest(start+j, len(x)//2))
    scores = np.concatenate(rows, -1)
    gaps = np.concatenate(distances)
    avg = scores.mean(0)
    record = json.loads((c.HERE/'evaluation.json').read_bytes())
    expected = record['splits']['confirmation']['summary']['turn']
    for idx, version in enumerate(('base', 'new')):
        check(abs(expected[version]['match']-avg[idx].mean()) < .001, 'shuffled comparison drift')
    result = dict(source_sha256=c.digest(Path(__file__).read_bytes()),
                  prediction_sha256=c.digest((c.HERE/'candidate.py').read_bytes()),
                  definition='minimum center gap to the affected ball at t0, evaluator only; '
                  'gap<7 signals possible overlap, not proof of actual occlusion',
                  scene_seed=start, strata={})
    for a, b in [(0, 7), (7, 10), (10, 100)]:
        keep = (gaps >= a) & (gaps < b)
        old, new = avg[:, keep].mean(1)
        result['strata'][f'{a}-{b}'] = dict(n=int(keep.sum()), base=float(old), new=float(new),
            share_of_new_errors=float((1-avg[1, keep]).sum()/(1-avg[1]).sum()))
    # Transparent deterministic example selection: first seed-0 case of each outcome.
    old, new = scores[0]
    examples = {}
    for action, cond in [('fixed', (old==0)&(new==1)), ('missed', new==0),
                         ('lost', (old==1)&(new==0)), ('both', (old==1)&(new==1))]:
        idx = np.flatnonzero(cond)
        if idx.size:
            k = int(idx[0])
            examples[action] = dict(seed=start+k//96, pair=k%96, base=float(old[k]),
                                    new=float(new[k]), gap=float(gaps[k]))
    result['examples'] = examples
    path = c.HERE / 'diagnosis.json'
    if path.exists():
        prior = json.loads(path.read_bytes())
        check(prior['prediction_sha256'] == result['prediction_sha256'], 'predictor mismatch')
        for key, row in result['strata'].items():
            check(abs(prior['strata'][key]['new'] - row['new']) < .002, 'strata drift')
    else:
        with path.open('x', encoding='utf8', newline='\n') as f:
            json.dump(result, f, allow_nan=False, indent=2)
            f.write('\n')
    data = path.read_bytes()
    print(path, data.splitlines()[0], len(data), c.digest(data))
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    run()
