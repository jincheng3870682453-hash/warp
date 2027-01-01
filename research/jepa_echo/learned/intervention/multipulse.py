"""Closed multi-pulse probe pilot for the intervention study.

This file is deliberately independent of the frozen single-pulse experiment.  It
only adds a protocol lock and a small mechanical pilot; it does not alter the
existing apparatus, policy, models, or scores.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .. import sensor
from ... import study
from . import apparatus as env


HERE = Path(__file__).resolve().parent
PLAN = HERE / "multipulse_plan.json"
PILOT = HERE / "multipulse_pilot.json"
PULSE_WORD = tuple(env.PULSE)
PILOT_SEED = 93000000
PILOT_N = 64
LEVELS = (1, 2)


def _mark(path):
    return study.mark(Path(path))


def spec():
    """Return a source-locked protocol for the new, non-freezing pilot."""
    return {
        "scope": "research/jepa_echo/learned/intervention",
        "purpose": "mechanical closure pilot for L=1 versus two sequential reversible pulses",
        "frozen_inputs": [
            _mark(HERE / "apparatus.py"),
            _mark(HERE / "external_audit.json"),
        ],
        "levels": list(LEVELS),
        "pulse_word": list(PULSE_WORD),
        "jitter": float(env.JITTER),
        "pilot": {"seed": PILOT_SEED, "n": PILOT_N, "assigned_time": 3},
        "protocol": [
            "Generate the same closed A trajectory used by apparatus.training.",
            "After the trajectory, apply one or two sequential PULSE words.",
            "Each word uses one signed physical axis and is followed by a matched sham coast.",
            "Read initial, midpoint (after four pushes), and endpoint for every word.",
            "Require exact state, shift, and rendered-pixel closure after every word.",
            "L=1 is the first word of the L=2 run; no test target or q/y enters the probe.",
        ],
        "not_yet_claimed": [
            "No timing policy is fitted by this pilot.",
            "No held-out active gate is evaluated by this pilot.",
            "A successful closure pilot is necessary but not sufficient for the L=2 study.",
        ],
    }


def _read(cam, w, offset):
    return env.read(cam, w, offset)


def multi_trial(cam, start, maps, axes, signs, seed, levels=2):
    """Run sequential closed probe words and return [level, scene, frame, xy]."""
    n = len(axis := np.asarray(axes))
    axes = axis.astype(int, copy=False)
    signs = np.asarray(signs).astype(int, copy=False)
    if axes.shape != (n, levels) or signs.shape != (n, levels):
        raise ValueError("axes/signs must be [scene, level]")
    if not np.isin(axes, [0, 1]).all() or not np.isin(signs, [-1, 1]).all():
        raise ValueError("invalid axis or sign")

    rng = np.random.default_rng([seed, 7123, levels])
    noise = rng.normal(0.0, env.JITTER, (levels * 3, n, 1, 2))
    w = env.simulation(start, 1)
    sham = env.simulation(start, 1)
    probes = []
    closed = []
    for level in range(levels):
        initial = _read(cam, w, noise[3 * level])
        force = signs[:, level, None] * maps[np.arange(n), axes[:, level]]
        for i, s in enumerate(PULSE_WORD, 1):
            w.push(s * force)
            env.move(sham, 1)
            if i == 4:
                midpoint = _read(cam, w, noise[3 * level + 1])
        # This is checked before the next word starts, not only at the end.
        env.closed(w, sham)
        closed.append(True)
        endpoint = _read(cam, w, noise[3 * level + 2])
        probes.append(np.stack([initial, midpoint, endpoint], axis=1))
    env.closed(w, sham)
    return np.stack(probes, axis=0), np.asarray(closed, dtype=bool)


def run_pilot():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    cam = sensor.Sensor()
    src, maps, noise, _ = env.world(PILOT_SEED, PILOT_N)
    obs, start = env.trajectory(cam, src, maps, noise, 0, (2, 3, 8))
    rng = np.random.default_rng([PILOT_SEED, 310])
    axes = np.column_stack([
        np.arange(PILOT_N) % 2,
        (np.arange(PILOT_N) // 2) % 2,
    ])
    axes = axes[rng.permutation(PILOT_N)]
    signs = rng.choice([-1, 1], size=(PILOT_N, 2))
    probes, closed = multi_trial(cam, start, maps, axes, signs, PILOT_SEED)
    result = {
        "plan": _mark(PLAN),
        "seed": PILOT_SEED,
        "n": PILOT_N,
        "levels": list(LEVELS),
        "trajectory_shape": list(obs.shape),
        "probe_shape": list(probes.shape),
        "closed_each_word": closed.tolist(),
        "closed_all": bool(closed.all()),
        "finite": bool(np.isfinite(probes).all()),
        "l1_response_rms": float(np.sqrt(np.mean((probes[0, :, 1] -
                                                     .5 * (probes[0, :, 0] + probes[0, :, 2])) ** 2))),
        "l2_response_rms": float(np.sqrt(np.mean((probes[1, :, 1] -
                                                     .5 * (probes[1, :, 0] + probes[1, :, 2])) ** 2))),
        "claim": "mechanical closure and finite multi-pulse readout only",
    }
    if not result["closed_all"] or not result["finite"]:
        raise AssertionError("multi-pulse pilot failed closure or finiteness")
    study.save_json(PILOT, result)
    return result


def verify():
    if not PLAN.exists() or not PILOT.exists():
        raise FileNotFoundError("run lock and pilot first")
    locked = json.loads(PLAN.read_bytes())
    if locked != spec():
        raise ValueError("multipulse protocol inputs changed")
    result = json.loads(PILOT.read_bytes())
    if result["plan"] != _mark(PLAN) or not result["closed_all"] or not result["finite"]:
        raise ValueError("multipulse pilot verification failed")
    print(json.dumps({"plan": _mark(PLAN), "pilot": _mark(PILOT),
                      "closed_all": result["closed_all"],
                      "probe_shape": result["probe_shape"]}, ensure_ascii=False))


def main(mode):
    if mode == "lock":
        if PLAN.exists():
            raise FileExistsError(PLAN)
        study.save_json(PLAN, spec())
    elif mode == "pilot":
        if not PLAN.exists():
            raise FileNotFoundError("run lock first")
        if PILOT.exists():
            raise FileExistsError(PILOT)
        if json.loads(PLAN.read_bytes()) != spec():
            raise ValueError("multipulse protocol inputs changed")
        print(json.dumps(run_pilot(), ensure_ascii=False, indent=2))
    elif mode == "verify":
        verify()
    else:
        raise ValueError(mode)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("lock", "pilot", "verify"))
    main(parser.parse_args().mode)
