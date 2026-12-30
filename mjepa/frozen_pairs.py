"""首窗配对夹具：模型只看单次查询的像素，坐标与答案留在评分端。"""
from dataclasses import dataclass

import numpy as np

from mjepa.frozen import HORIZONS, motion_ids
from mjepa.world import World


def two_position_reference(previous, last, h):
    """Exact-position baseline for the independent U[-.45,.45] acceleration law in forks.frames.

    The unclipped coordinate is uniform on [c-w,c+w]. In this construction c is in [0,64]
    and at most one wall can be crossed. Integrate both reflected tails, not fold(mean).
    """
    if h not in HORIZONS:
        raise ValueError('expected h4 or h8')
    last, previous = np.asarray(last, float), np.asarray(previous, float)
    if last.shape != previous.shape:
        raise ValueError('two matching position frames required')
    c = last + h * (last - previous)
    if not np.all((0 <= c) & (c <= 64)):
        raise ValueError('position outside the first-window law')
    w = .45 * h * (h + 1) / 2
    return c + (np.maximum(w - c, 0)**2 - np.maximum(c + w - 64, 0)**2) / (2 * w)


@dataclass(frozen=True)
class PairBatch:
    motion_seed: np.ndarray
    history: np.ndarray       # N, bg, branch, time, 1, 64, 64
    candidates: np.ndarray    # N, horizon, slot, 1, 64, 64; no branch or input bg axis
    label_a: np.ndarray       # correct slot of A; B has 1-label_a
    truth: np.ndarray         # N, branch, horizon, ball, xy
    strong: np.ndarray        # N, horizon, ball, xy

    def predict_positions(self, predict, *, shuffle_seed=0):
        """Call predict(history_pixels) only. Never give a forecaster candidates or metadata.

        A stateless per-example predictor must return [4*N, h4/h8, ball, xy].
        Shuffle queries to avoid encoding branch identities in even/odd row positions.
        """
        n = len(self.motion_seed)
        order = np.random.default_rng(shuffle_seed).permutation(4 * n)
        history = self.history.reshape(4 * n, 3, 1, 64, 64)
        xy = np.asarray(predict(history[order]))
        if xy.shape != (4 * n, 2, 3, 2) or xy.dtype.kind not in 'fiu' or not np.isfinite(xy).all():
            raise ValueError('expected finite per-ball predictions [4*N,2,3,2], not just centroids')
        restored = np.empty_like(xy)
        restored[order] = xy
        return restored.reshape(n, 2, 2, 2, 3, 2)

    def query(self, bg_index, branch, *, two_frame=False):
        """Pixel-only query for a stateless evaluator. No labels, motion IDs or other branch."""
        if bg_index not in (0, 1) or branch not in (0, 1):
            raise ValueError('expected background and branch indices 0 or 1')
        past = self.history[:, bg_index, branch, 1 if two_frame else 0:]
        return past.copy(), self.candidates.copy()


def _draw(seed):
    # Separate streams: changing target textures or order must not change the motion.
    motion, source, target, order = [np.random.default_rng(s) for s in
                                     np.random.SeedSequence(int(seed)).spawn(4)]
    x = motion.uniform(14, 50, (3, 2))
    v = np.clip(motion.normal(size=(3, 2)), -2, 2) * .65
    accel = motion.uniform(-.45, .45, (2, 3, 2))

    def texture(rng):
        t = rng.normal(size=(8, 8))
        return (t - t.mean()) / t.std()

    return x, v, accel, texture(source), texture(target), order.integers(2)


def first_window(motion_seed):
    """Generate a small CPU batch; concatenate *coordinates*, not images, for the final report."""
    seeds = motion_ids(motion_seed)
    n = len(seeds)
    if n > 256:
        raise ValueError('render at most 256 motion seeds per batch')
    x, v, a, source, target, label_a = map(np.stack, zip(*map(_draw, seeds)))
    world = World(seed=0, mu=0, e=1, bg_fresh=0, vscale=1).reset(2 * n)

    def position(t):
        raw = (x + t * v)[:, None] + (t * (t + 1) / 2) * a
        return 64 - np.abs(raw % 128 - 64) if t > 4 else raw

    def render(t, bg, texture):
        world.st[..., :2] = position(t).reshape(2 * n, 3, 2)
        world.bg[:] = np.repeat(texture, 2, axis=0)
        world.bg_persist = bg
        world.shift = .25 * t
        return world.render().numpy().reshape(n, 2, 1, 64, 64)

    history = np.stack([np.stack([render(t, bg, source) for t in (-2, -1, 0)], axis=2)
                        for bg in (0., .15)], axis=1)
    if not np.array_equal(history[:, :, 0, 1:], history[:, :, 1, 1:]):
        raise ValueError('last two frames leak the branch')
    if np.any(np.all(history[:, :, 0, 0] == history[:, :, 1, 0], axis=(-3, -2, -1))):
        raise ValueError('indistinguishable oldest frames')
    candidates = np.stack([render(t, .15, target) for t in HORIZONS], axis=1)
    if np.any(np.all(candidates[:, :, 0] == candidates[:, :, 1], axis=(-3, -2, -1))):
        raise ValueError('indistinguishable candidates')
    flip = label_a == 1
    candidates[flip] = candidates[flip, :, ::-1]
    # Use the exact float32 coordinates assigned to World.st when rendering the candidates.
    truth = np.stack([position(t) for t in HORIZONS], axis=2).astype(world.st.dtype)
    strong = np.stack([two_position_reference(x - v, x, h) for h in HORIZONS], axis=1)
    return PairBatch(seeds.copy(), history, candidates, label_a, truth, strong)


def candidate_scores(slot0_logits, label_a, *, two_frame=False):
    """Positive logit prefers slot 0. Rows are backgrounds; columns are h4/h8."""
    labels = np.asarray(label_a)
    z = np.asarray(slot0_logits, dtype=np.float64)
    if labels.ndim != 1 or not labels.size or not np.isin(labels, [0, 1]).all():
        raise ValueError('one binary A label per seed required')
    if z.shape != (labels.size, 2, 2, 2) or not np.isfinite(z).all():
        raise ValueError('expected finite logits [seed,bg,branch,horizon]')
    if two_frame and not np.array_equal(z[:, :, 0], z[:, :, 1]):
        raise ValueError('two-frame A/B logits differ for identical inputs')
    sign_a = 1. - 2. * labels.astype(float)
    margin = z * np.stack([sign_a, -sign_a], axis=1)[:, None, :, None]
    return {'accuracy': (.5 + .5 * np.sign(margin).mean(axis=(0, 2))).tolist(),
            'log_loss': np.logaddexp(0., -margin).mean(axis=(0, 2)).tolist()}
