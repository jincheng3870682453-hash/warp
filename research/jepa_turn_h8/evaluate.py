"""Reproduce development baselines, then check the locked h8 candidate on new scenes."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import time

import numpy as np
import torch

from mjepa.forks import frames, metrics
from mjepa.refit import TEST
from mjepa.solve import clean, readout
from mjepa.transfer import center
from mjepa.world import World
from . import candidate as c

ROUTES = {'turn': -.25, 'meet': 0., 'accel_only': 10/36, 'steady': .5}
TASKS = ('velocity', 'acceleration')
ARCHIVE_SHA = '14d9841c3acfc15f4df19145fdd02f59576a6982ccfc9554c1486256304e27bc'
# Original study: identical 1,536 scenes. Fresh: 4,608 different scenes.
SPLITS = {'reference': (5729000, 16, TEST, 4), 'fresh': (73482100, 48, 9473612, 8),
          'confirmation': (93565400, 48, 21545110, 8)}
KEYS = ('match', 'choice', 'delta_skill', 'mse', 'px', 'px_skill', 'px95')


def check(cond, msg):
    if not cond:
        raise RuntimeError(msg)


def routes(seed, n=96):
    """Reproduce balance.probes. All physical quantities stay on the scorer side."""
    rng = np.random.default_rng(seed)
    i = np.arange(n)
    b = i % 3
    q = rng.uniform(.5, 4., (n, 1))
    theta = rng.uniform(0., 2*np.pi, (n, 1))
    d = q * np.concatenate([np.cos(theta), np.sin(theta)], 1)
    pos = rng.uniform(14., 50., (n, 3, 2))
    base_v = rng.uniform(-.4, .4, (n, 3, 2))
    base_a = rng.uniform(-.12, .12, (n, 3, 2))
    base_v[i, b] *= .2
    base_a[i, b] *= .25
    w = World(mu=0, e=1, seed=987, vscale=1, bg_persist=0, bg_fresh=0).reset(2*n)
    end = None
    for name, r in ROUTES.items():
        v = ((36*r - 10)/64) * d
        a = ((4 - 8*r)/64) * d
        seq = []
        for t in (-2, -1, 0, 8):
            middle = pos + t*base_v + t*(t+1)/2*base_a
            shift = t*v + t*(t+1)/2*a
            if t == 8:
                np.testing.assert_allclose(shift, d, atol=1e-12)
                shift = d
            pairs = np.repeat(middle[:, None], 2, axis=1)
            pairs[i, 0, b] += shift
            pairs[i, 1, b] -= shift
            check(pairs.min() > 4 and pairs.max() < 60, 'wall')
            w.st[..., :2] = pairs.reshape(-1, 3, 2)
            seq.append(w.render())
        if end is None:
            end = seq[-1]
        check(torch.equal(end, seq[-1]), 'targets changed across routes')
        check(torch.equal(seq[2][::2], seq[2][1::2]), 'last frame mismatch')
        if name == 'accel_only':
            check(torch.equal(seq[1][::2], seq[1][1::2]), 'second frame mismatch')
        yield name, torch.stack(seq[:3], 1), end, center(w)


def ordinary(seed, count, device):
    for i, task in enumerate(TASKS):
        w = World(seed=seed+2*i, mu=0, e=1, bg_persist=0, bg_fresh=0, vscale=1)
        for _ in range(count):
            seq = torch.stack(list(frames(w, 256, (-2, -1, 0, 8), task, True)), 1)
            def interleave(v):
                return v.unflatten(0, (2, 256)).transpose(0, 1).flatten(0, 1)
            # Use the same single-frame front end as solve_v2 on both sides.
            x = interleave(clean(seq[:, :3].to(device), True))
            y = interleave(clean(seq[:, 3].to(device), True))
            yield task, x, y, interleave(center(w))


def score(pred, target, xy, reader):
    def pairs(x):
        return x.unflatten(0, (-1, 2)).transpose(0, 1).double()
    p, y = pairs(pred), pairs(target)
    r = metrics(p, y)
    loc, truth = pairs(reader(pred)), pairs(xy)
    err = (loc - truth).square().mean(-1)
    r.update(px=float(err.mean().sqrt()), px_skill=metrics(loc, truth)['delta_skill'],
             px95=float(torch.quantile(err.sqrt().flatten(), .95)))
    margin = ((p[0] - p[1]) * (y[0] - y[1])).sum(-1)
    indiv = ((p - y.flip(0)).square() - (p - y).square()).mean(-1)
    events = torch.stack([.5+.5*margin.sign(), .5+.5*indiv.sign().mean(0),
                          (p-y).square().mean((0, 2)), err.mean(0)], -1)
    check(abs(float(events[:, 0].mean()) - r['match']) < 1.e-10, 'match arithmetic')
    return {k: r[k] for k in KEYS}, events.cpu().numpy()


def predict_batch(model, settings, sample, salt):
    name, x, y, xy = sample
    # The predictor sees shuffled history only. Targets are encoded afterwards.
    perm = torch.randperm(len(x), generator=torch.Generator().manual_seed(salt))
    inv = perm.argsort()
    p, q = c.compare(model, x[perm], settings)
    check(torch.equal(p[:, :3], q[:, :3]), 'h1/2/4 changed')
    target = model.target_encode(y.to(model.S0))
    return name, (p[inv, 3], q[inv, 3], target, xy)


def verify_old(name, baseline, archive, seed):
    if name in TASKS:
        row = next(r for r in archive['runs'] if r.get('head_kind') == 'wide' and r['seed'] == seed)
        expected = row['tests'][name]['8']['model']
        for key in ('match', 'choice', 'delta_skill', 'mse', 'px'):
            check(abs(expected[key] - baseline[key]) < .0011, f'archive drift {seed} {name} {key}')
    else:
        # Baseline pair wins from adaptive.json, sha256 8d7efa11...55fb75e0.
        expected = ((274, 792, 1534, 1516), (343, 923, 1535, 1513),
                    (295, 798, 1534, 1522))[seed][list(ROUTES).index(name)] / 1536
        check(abs(expected - baseline['match']) < .0011, f'route drift {seed} {name}')


def summarize(rows, events):
    # Resample entire independent scene pairs; the same scenes and fixed seeds on both sides.
    result = {}
    rng = np.random.default_rng(152144)
    for name in events:
        e = np.asarray(events[name]).mean(0)
        delta = e[1] - e[0]
        n = len(delta)
        boot = np.concatenate([delta[rng.integers(n, size=(64, n))].mean(1) for _ in range(32)])
        ci = np.quantile(boot, [.025, .975], axis=0).T
        r = {side: {k: float(np.mean([row[name][side][k] for row in rows])) for k in KEYS}
             for side in ('base', 'new')}
        r.update(pairs=n, ci95_delta=dict(zip(['match', 'choice', 'mse', 'px_squared'], ci.tolist())))
        result[name] = r
        print(name, n, *[side + ' ' + ' '.join(f'{r[side][k]:.6f}'
              for k in ('match', 'choice', 'mse', 'px')) for side in ('base', 'new')],
              'match CI', np.round(ci[0], 5), flush=True)
    return result


def decision(summary):
    def delta(name, key):
        r = summary[name]
        return r['new'][key] - r['base'][key]
    return {
        'turn_at_least_70pct': summary['turn']['new']['match'] >= .70,
        'turn_gain_lower_ci_over_40pp': summary['turn']['ci95_delta']['match'][0] > .40,
        'steady_match_no_drop': delta('steady', 'match') >= 0,
        'velocity_match_no_drop': delta('velocity', 'match') >= 0,
        'acceleration_match_no_drop': delta('acceleration', 'match') >= 0,
        'all_six_choice_up': all(delta(t, 'choice') > 0 for t in summary),
        'all_six_mse_down': all(delta(t, 'mse') < 0 for t in summary),
        'all_six_centroid_rmse_down': all(delta(t, 'px') < 0 for t in summary),
        'all_six_p95_down': all(delta(t, 'px95') < 0 for t in summary),
        'positive_reversal_difference_skill': summary['turn']['new']['delta_skill'] > 0,
    }


@torch.inference_mode()
def run(smoke=False):
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    config = c.settings()
    print('locked', config, 'torch', torch.__version__, flush=True)
    raw = (c.ARCHIVE / 'scores.json').read_bytes()
    check(c.digest(raw) == ARCHIVE_SHA, 'archive manifest changed')
    archive = json.loads(raw)
    report = dict(scope='synthetic development; not blind', config=asdict(config),
                  primary='paired match; also individual choice, delta_skill, embedding MSE',
                  pixel='three-ball brightness-weighted centroid RMSE per axis; not per-ball accuracy',
                  bootstrap='2048 paired scene resamples after averaging fixed model seeds; not a seed CI',
                  model_hashes=c.SHA, source={f: c.digest((c.HERE/f).read_bytes())
                       for f in ('candidate.py', 'calibration.json', 'evaluate.py')},
                  torch=str(torch.__version__), numpy=np.__version__, splits={})
    start = time.monotonic()
    for label, (rs, blocks, ts, batches) in SPLITS.items():
        rows = []
        events = {k: [] for k in (*ROUTES, *TASKS)}
        for seed in range(1 if smoke else 3):
            model = c.load_wide(seed)
            local = {}
            chunks = {k: [] for k in events}
            readers = [readout(model, 0., flag) for flag in (False, True)]
            def add(sample, salt):
                name, parts = predict_batch(model, config, sample, salt)
                chunks[name].append(parts)
            for j in range(1 if smoke else blocks):
                for sample in routes(rs+j):
                    add(sample, 5478+j)
            for j, sample in enumerate(ordinary(ts, 1 if smoke else batches, model.S0.device)):
                add(sample, 38472+j)
            for name, parts in chunks.items():
                p, q, y, xy = (torch.cat(v) for v in zip(*parts))
                values = [score(a, y, xy, readers[int(name in TASKS)]) for a in (p, q)]
                local[name] = {'base': values[0][0], 'new': values[1][0]}
                events[name].append([v[1] for v in values])
                if not smoke and label == 'reference':
                    verify_old(name, values[0][0], archive, seed)
            rows.append(local)
            print(label, seed, round(time.monotonic()-start, 1), 's', flush=True)
        summary = summarize(rows, events)
        verdict = decision(summary)
        print(label, verdict, flush=True)
        report['splits'][label] = dict(route_start=rs, ordinary_start=ts,
                                       runs=rows, summary=summary, checks=verdict)
    report['passed'] = all(all(s['checks'].values()) for s in report['splits'].values())
    if smoke:
        return
    dest = c.HERE / 'evaluation.json'
    if dest.exists():
        prior = json.loads(dest.read_bytes())
        for name, split in report['splits'].items():
            for task, r in split['summary'].items():
                for side in ('base', 'new'):
                    for k in KEYS:
                        check(abs(prior['splits'][name]['summary'][task][side][k]-r[side][k]) < .0011,
                              'reproduction differs, original retained')
        print('recalculation agrees, previous file kept')
    else:
        with dest.open('x', encoding='utf-8', newline='\n') as f:
            json.dump(report, f, indent=2, allow_nan=False)
            f.write('\n')
    raw = dest.read_bytes()
    print(dest, raw.splitlines()[0], len(raw), c.digest(raw))
    check(report['passed'], 'one or more acceptance checks failed; see above')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--smoke', action='store_true')
    run(parser.parse_args().smoke)
