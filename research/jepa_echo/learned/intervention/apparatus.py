"""Apparatus. No task query or task target is constructed in calibration."""
import numpy as np
import torch
from ...worlds import VEC, scene, SAME
from ...mirror import move, simulation
from ...question import laws
from .. import online, sensor

TIMES = online.TIMES
WORDS = (sensor.WORD, SAME)
PULSE = (1, 1, -1, -1, -1, -1, 1, 1)
JITTER = .12
STARTS = (87000000, 88000000, 89000000, 90000000, 91000000)
TEST = 92000000
N, M = 8000, 16384


def world(seed, n):
    rng = np.random.default_rng([seed, 731])
    src = scene(seed, n)
    maps = laws(rng, n)[np.arange(n), rng.integers(4, size=n)]
    noise = rng.normal(0., JITTER, (9, n, 1, 2))
    return src, maps, noise, rng


def read(cam, w, offset):
    sensor_view = simulation(w, 1)
    sensor_view.st[..., :2] += offset
    return cam(sensor_view.render())


def closed(w, coast):
    if (not np.array_equal(w.st, coast.st) or w.shift != coast.shift
            or not torch.equal(w.render(), coast.render())):
        raise ValueError('Control failed to return to coasting state and pixels')


def trajectory(cam, src, maps, noise, which, stamps):
    w = simulation(src, 1)
    xs = [read(cam, w, noise[0])]
    for t, key in enumerate(WORDS[which], 1):
        w.push(VEC['XYxy'.index(key)] @ maps)
        if t in stamps:
            xs.append(read(cam, w, noise[t]))
    coast = simulation(src, 1)
    move(coast, 8)
    closed(w, coast)
    return np.stack(xs, 1), w


def trial(cam, start, maps, axis, sign, seed):
    # A fresh measurement at frame 8, not the observation used in the predictor.
    g = np.random.default_rng([seed, 7123])
    noise = g.normal(0., JITTER, (3, len(axis), 1, 2))
    w, sham = simulation(start, 1), simulation(start, 1)
    initial = read(cam, w, noise[0])
    force = sign[:, None]*maps[np.arange(len(axis)), axis]
    for i, s in enumerate(PULSE, 1):
        w.push(s*force)
        move(sham, 1)
        if i == 4:
            mid = read(cam, w, noise[1])
            blank = read(cam, sham, noise[1])
    closed(w, sham)
    end = read(cam, w, noise[2])
    return np.stack([initial, mid, end], 1), np.stack([initial, blank, end], 1)


def training(cam, seed, n=N):
    # Matched protocols, not two actions per learner. Each receives just one row per scene.
    g = np.random.default_rng([seed, 310])
    if n % (2*len(TIMES)):
        raise ValueError('Need balanced time and axis counts')
    cell = g.permutation(np.arange(n) % (2*len(TIMES)))
    a, axis = cell//2, cell % 2
    sign = g.choice([-1, 1], n)
    result = dict(arm=a, axis=axis, sign=sign, original=np.empty((n, 4, 2)),
                  linked=np.empty((n, 4, 2)), route=np.empty(n, dtype=int),
                  probe=np.empty((n, 3, 2)), coast=np.empty((n, 3, 2)))
    for k, t in enumerate(TIMES):
        idx = np.flatnonzero(a == k)
        for j in range(0, len(idx), sensor.BLOCK):
            batch = idx[j:j+sensor.BLOCK]
            s = seed+(k+1)*10000+j
            src, maps, noise, _ = world(s, len(batch))
            obs, w = trajectory(cam, src, maps, noise, 0, (2, t, 8))
            b = obs[:, 1, 0] > obs[:, 0, 0]
            result['original'][batch] = obs
            result['route'][batch] = b
            # In the linked environment the apparatus changes only steps 5..8.
            # For t<=4, the readings coincide and no alternate exposure is needed.
            if t > 4:
                other, _ = trajectory(cam, src, maps, noise, 1, (2, t, 8))
                np.testing.assert_array_equal(obs[:, [0, 1, 3]], other[:, [0, 1, 3]])
                obs[b] = other[b]
            result['linked'][batch] = obs
            result['probe'][batch], result['coast'][batch] = trial(
                cam, w, maps, axis[batch], sign[batch], s)
    return result


def test_panel(cam, seed=TEST, n=M):
    # Same exact original simulator, challenge and camera. Alternate path has
    # identical first four actions and closes to the same physical state.
    x, q, y = online.full_stream(cam, seed, n)
    other = []
    for j in range(0, n, sensor.BLOCK):
        src, maps, noise, _ = world(seed+j, min(sensor.BLOCK, n-j))
        obs, _ = trajectory(cam, src, maps, noise, 1, range(1, 9))
        other.append(obs)
    b = np.concatenate(other)
    np.testing.assert_array_equal(x[:, [0, 1, 2, 3, 4, 8]], b[:, [0, 1, 2, 3, 4, 8]])
    return dict(x=x, alt=b, q=q, y=y)
