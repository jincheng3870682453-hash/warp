"""冻结读出：静态图标定固定身份坐标，首窗真实未来帧只用于检查可读性。"""
from dataclasses import dataclass
from typing import Callable

import numpy as np
import torch

from mjepa import solve
from mjepa.bgfit import ridge
from mjepa.frozen import HORIZONS, SHADES, motion_ids
from mjepa.train import DEV
from mjepa.transfer import center
from mjepa.world import World


def _encode(model, raw, on):
    if model.training:
        raise ValueError('use an eval-mode target encoder')
    z = model.target_encode(solve.clean(raw.to(DEV), on))
    if z.ndim != 2 or len(z) != len(raw) or not z.size(1) or not torch.isfinite(z).all():
        raise ValueError('expected finite feature rows, one per frame')
    return z


@dataclass(frozen=True)
class StaticReadout:
    """Two independent fits on the same bank, not two independent lines of evidence."""
    model: torch.nn.Module
    bg: float
    on: bool
    n: int
    seed: int
    width: int
    _balls: Callable
    _center: Callable

    @torch.no_grad()
    def balls(self, z):
        """Decode [..., feature] -> [..., 3, xy] without sorting or clipping."""
        if z.ndim < 2 or z.size(-1) != self.width or not torch.isfinite(z).all():
            raise ValueError('invalid feature rows')
        xy = self._balls(z)
        if xy.shape != (*z.shape[:-1], 6) or not torch.isfinite(xy).all():
            raise ValueError('expected six finite coordinates per row')
        return xy.unflatten(-1, (3, 2))

    @torch.no_grad()
    def centroid(self, z):
        """The original two-output target, not an average of predicted coordinates."""
        if z.ndim < 2 or z.size(-1) != self.width or not torch.isfinite(z).all():
            raise ValueError('invalid feature rows')
        xy = self._center(z)
        if xy.shape != (*z.shape[:-1], 2) or not torch.isfinite(xy).all():
            raise ValueError('expected two finite centroid coordinates per row')
        return xy

    @torch.no_grad()
    def real_positions(self, batch):
        """Read actual target pixels in slot order. Restore A/B only on the scoring side."""
        n = len(motion_ids(batch.motion_seed))
        frames = batch.candidates
        if frames.shape != (n, len(HORIZONS), 2, 1, 64, 64) or not np.isfinite(frames).all():
            raise ValueError('expected paired target frames for h4 and h8')
        raw = torch.from_numpy(frames.copy()).flatten(0, 2)
        z = torch.cat([_encode(self.model, part, self.on) for part in raw.split(256)])
        balls = self.balls(z).cpu().numpy().reshape(n, 2, 2, 3, 2)
        centers = self.centroid(z).cpu().numpy().reshape(n, 2, 2, 2)
        a = np.asarray(batch.label_a)
        if a.shape != (n,) or a.dtype.kind not in 'iu' or not np.isin(a, [0, 1]).all():
            raise ValueError('expected a binary A slot per motion seed')
        slots = np.stack([a, 1 - a], axis=1).astype(np.intp)
        # [seed, horizon, slot, ...] -> [seed, A/B, horizon, ...]
        idx = (np.arange(n)[:, None], slice(None), slots)
        return balls[idx], centers[idx]

    def real_report(self, batch):
        """Single common target texture (.15); there is NO input-background axis here."""
        balls, centers = self.real_positions(batch)
        return {'kind': 'real_frame_readability_not_forecast', 'target_bg': .15,
                'calibration': {'bg': self.bg, 'suppress': self.on, 'n': self.n,
                                'seed': self.seed, 'ridge': .01},
                'scores': readability(batch.motion_seed, batch.truth, balls, centers)}


@torch.no_grad()
def fit(model, bg=0., on=False, *, n=8192, seed=834400):
    """Match solve.readout's World draws and ridge; never fit on videos or decoder outputs."""
    if type(n) is not int or n <= 0 or n % 256:
        raise ValueError('n must be a positive multiple of 256')
    if bg not in (0., .15) or type(on) is not bool:
        raise ValueError('expected calibration bg 0 or .15 and boolean suppression')
    if type(seed) is not int or seed < 0:
        raise ValueError('expected a nonnegative integer calibration seed')
    world = World(seed=seed, vscale=1, bg_persist=bg, bg_fresh=0)
    features, labels, centers = [], [], []
    for _ in range(n // 256):
        world.reset(256)
        features.append(_encode(model, world.render(), on))
        labels.append(torch.from_numpy(world.st[..., :2].copy()).flatten(1))
        centers.append(center(world))
    z = torch.cat(features)
    balls = ridge(z, torch.cat(labels).to(DEV))
    direct = ridge(z, torch.cat(centers))
    return StaticReadout(model, float(bg), on, n, seed, z.size(1), balls, direct)


def readability(motion_seed, truth, balls, centers):
    """Per-axis RMSE on complete A/B pairs. Fixed identities even for overlaps and crossings."""
    n = len(motion_ids(motion_seed))
    shape = (n, 2, len(HORIZONS), 3, 2)

    def checked(x, expected):
        a = np.asarray(x)
        if a.shape != expected or a.dtype.kind not in 'fiu' or not np.isfinite(a).all():
            raise ValueError(f'expected finite coordinates with shape {expected}')
        return a.astype(np.float64, copy=False)

    y, p = checked(truth, shape), checked(balls, shape)
    c = checked(centers, shape[:-2] + (2,))
    inside = ((y >= 10) & (y <= 54)).all(axis=(1, 3, 4))
    errors = {f'ball{i}': p[..., i, :] - y[..., i, :] for i in range(3)}
    errors['centroid_from_balls'] = np.average(p - y, axis=-2, weights=SHADES)
    errors['centroid_direct'] = c - np.average(y, axis=-2, weights=SHADES)
    scores = {}
    for j, h in enumerate(HORIZONS):
        row = {}
        for label, keep in [('all', np.ones(n, bool)), ('in', inside[:, j]), ('out', ~inside[:, j])]:
            count = int(keep.sum())
            rmse = {k: float(np.sqrt(np.mean(e[keep, :, j] ** 2)))
                    for k, e in errors.items()} if count else None
            row[label] = {'n_pairs': count, 'rmse_px_per_axis': rmse}
        scores[f'h{h}'] = row
    return scores
