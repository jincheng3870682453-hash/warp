"""Discrete inference-time selection using ordinary unpaired videos, never the tests."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path

import torch

from mjepa.forks import frames
from mjepa.world import World
from . import candidate as c


def ordinary(batches):
    worlds = [World(seed=3654810 + j, mu=0, e=1, bg_persist=0,
                    bg_fresh=0, vscale=1) for j in range(2)]
    for _ in range(batches):
        # No class ids, positions or paired branches enter the objective.
        videos = [torch.stack(list(frames(w, 64, (-2, -1, 0, 8), task, False)), 1)
                  for w, task in zip(worlds, ('velocity', 'acceleration'))]
        yield torch.cat(videos)


@torch.inference_mode()
def calibrate(smoke):
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    w = c.load_wide(0)
    batches = 1 if smoke else 8
    data = []
    for clips in ordinary(batches):
        clips = clips.to(w.S0)
        ctx = c._prepare(w, clips[:, :3])
        y = w.target_encode(clips[:, 3])
        rows = ctx[0].valid.any(1)
        data.append((ctx, y, rows))
    options = (0., .25, .5, .75, 1.)
    residuals = [[c._residual(w, ctx[2], gate) - ctx[3] for gate in options]
                 for ctx, _, _ in data]
    tested = {}
    def scan(aa, bb, floors):
        for a in aa:
            for b in bb:
                for floor in floors:
                    key = (a, b, floor)
                    if key in tested:
                        continue
                    sums = []
                    for (ctx, y, rows), res in zip(data, residuals):
                        base = ctx[1][:, 3]
                        moved = c._steer(w, ctx, a, b, floor)
                        d = ((moved - base + torch.stack(res)) * rows[None, :, None]
                             * c._trust(ctx[0], a, b, floor))
                        e = base - y
                        sums.append(torch.stack([(d * e).sum((1, 2)), d.square().sum((1, 2))]))
                    dot, den = torch.stack(sums).double().sum(0)
                    # Exact quadratic in the blend; discretise for easy reproduction.
                    blend = ((-dot / den.clamp_min(1.e-12)).clamp(0., 1.) * 40).round() / 40
                    change = blend.square() * den + 2 * blend * dot
                    k = int(change.argmin())
                    tested[key] = (float(change[k]), options[k], float(blend[k]))
            print('tested', len(tested), 'best', min(tested, key=tested.get), flush=True)
    if smoke:
        scan([4, 8], [0, 24], [.03])
    else:
        scan(range(2, 15, 2), range(0, 65, 8), [.03])
        a, b, _ = min(tested, key=tested.get)
        scan(range(a - 1, a + 2), range(b - 6, b + 7, 2), [.03])
        a, b, _ = min(tested, key=tested.get)
        scan([a], range(b - 2, b + 3), [0., .01, .02, .03, .04, .05, .06])
    a, b, floor = min(tested, key=tested.get)
    _, gate, blend = tested[a, b, floor]
    cfg = c.Settings(a, b, floor, gate, blend)
    loss = lambda p, y: float((p - y).double().square().mean())
    old = sum(loss(ctx[1][:, 3], y) for ctx, y, _ in data) / batches
    new = sum(loss(c._intervene(w, ctx, cfg), y) for ctx, y, _ in data) / batches
    if not 0 < new < old:
        raise RuntimeError('No improvement on ordinary video')
    result = dict(selected=asdict(cfg), predictor_sha256=c.digest(Path(c.__file__).read_bytes()),
                  calibrator_sha256=c.digest(Path(__file__).read_bytes()), checkpoint=c.SHA[0],
                  examples=128 * batches, video_seeds=[3654810, 3654811], model_seed=0,
                  objective='unpaired clean h8 teacher MSE, no labels or pairs',
                  baseline=old, selected_mse=new, gates=options,
                  columns='recent/change/floor/SSE_delta/gate/blend',
                  search=[list(k) + list(v) for k, v in tested.items()])
    print('selected', cfg, 'ordinary', old, new, flush=True)
    if smoke:
        return
    dst = c.HERE / 'calibration.json'
    if dst.exists():
        earlier = json.loads(dst.read_bytes())
        if earlier['selected'] != result['selected'] or earlier['predictor_sha256'] != result['predictor_sha256']:
            raise ValueError('recomputed selection differs; retained previous file')
        print('independent recalculation agrees')
    else:
        with dst.open('x', encoding='utf-8', newline='\n') as f:
            json.dump(result, f, indent=2, allow_nan=False)
            f.write('\n')
    raw = dst.read_bytes()
    if c.settings() != cfg:
        raise ValueError('settings readback')
    print(dst, raw.splitlines()[0], len(raw), c.digest(raw))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--smoke', action='store_true')
    calibrate(parser.parse_args().smoke)
