"""Read-only diagnosis for the frozen intervention study.

This module never retrains or overwrites a frozen artefact.  It reuses the
held-out panel and frozen readers to separate (a) a genuinely useful cue from
(b) a cue that merely selects the global best time, and records strict-control
ties without changing the preregistered gate.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from . import score


HERE = Path(__file__).resolve().parent
TIMES = tuple(score.env.TIMES)
POLICIES = tuple(score.policy.NAMES)
INPUTS = ("models.npz", "test.npz", "choices.npz", "results.json")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def rmse(loss: np.ndarray, rows: np.ndarray) -> list[float]:
    if not rows.any():
        raise ValueError("empty cue stratum")
    return np.sqrt(loss[:, rows, :].mean(1)).tolist()


def contingency(best: np.ndarray, cue: np.ndarray) -> dict:
    table = np.zeros((2, len(TIMES)), dtype=int)
    for c in (0, 1):
        table[c] = np.bincount(best[cue == c], minlength=len(TIMES))
    p = table / table.sum()
    pc = p.sum(1, keepdims=True)
    pt = p.sum(0, keepdims=True)
    nz = p > 0
    mi = float(np.sum(p[nz] * np.log(p[nz] / (pc @ pt)[nz])))
    return {
        "cue_labels": ["dx<=0", "dx>0"],
        "times": list(TIMES),
        "counts": table.tolist(),
        "mutual_information_nats": mi,
        "row_totals": table.sum(1).tolist(),
        "best_time_counts": table.sum(0).tolist(),
    }


def strata(loss: np.ndarray, actions: np.ndarray, cue: np.ndarray) -> dict:
    """Per-fit fixed-time RMSE and active-minus-t6 MSE by cue stratum."""
    out = {}
    for fit in range(loss.shape[0]):
        row = {}
        for label, mask in (("dx<=0", ~cue), ("dx>0", cue)):
            fixed = rmse(loss[fit:fit + 1], mask)[0]
            chosen = loss[fit, np.arange(len(cue)), actions[fit]]
            active_rmse = float(np.sqrt(chosen[mask].mean()))
            t6_mse = float(loss[fit, mask, TIMES.index(6)].mean())
            active_mse = float(chosen[mask].mean())
            row[label] = {
                "n": int(mask.sum()),
                "fixed_rmse_by_time": fixed,
                "active_rmse": active_rmse,
                "active_minus_t6_mse": active_mse - t6_mse,
                "active_action_counts": np.bincount(
                    actions[fit, mask], minlength=len(TIMES)).tolist(),
            }
        out[str(fit)] = row
    return out


def route_counts(actions: np.ndarray) -> dict:
    return {
        POLICIES[i]: [np.bincount(actions[fit, i], minlength=len(TIMES)).tolist()
                      for fit in range(actions.shape[0])]
        for i in range(actions.shape[1])
    }


def tie_report(results: dict, case: str) -> dict:
    paired = results[case]["paired"]
    out = {}
    for name in ("passive", "pooled"):
        by_fit = paired[name]["by_fit"]
        ties = [i for i, x in enumerate(by_fit) if abs(x) <= 1e-15]
        out[name] = {
            "by_fit": by_fit,
            "tie_fit_indices": ties,
            "strict_gate_passes": bool(paired[name]["lo"] > 0 and not ties),
            "interpretation": "zero contrast is a tie, not a reversed control",
        }
    return out


def main() -> None:
    paths = {name: HERE / name for name in INPUTS}
    missing = [str(p) for p in paths.values() if not p.is_file()]
    if missing:
        raise FileNotFoundError(missing)
    with np.load(paths["models.npz"], allow_pickle=False) as m:
        original_reader = m["original_reader"]
        linked_reader = m["linked_reader"]
    with np.load(paths["test.npz"], allow_pickle=False) as z:
        panel = {k: z[k] for k in z.files}
    with np.load(paths["choices.npz"], allow_pickle=False) as c:
        choices = {k: c[k] for k in c.files}
    results = json.loads(paths["results.json"].read_text(encoding="utf-8"))

    x = panel["x"]
    if x.shape != (16384, 9, 2):
        raise ValueError(f"unexpected panel shape {x.shape}")
    cue = x[:, 2, 0] > x[:, 0, 0]
    z = panel
    original_loss = score.loss_table(original_reader, z, 0)
    linked_a = score.loss_table(linked_reader, z, 0)
    linked_b = score.loss_table(linked_reader, z, 1)
    linked_loss = np.where(cue[None, :, None], linked_b, linked_a)
    existing_loss = score.existing(z)

    # The best time is defined by the mean frozen-reader loss, not by the
    # intervention rule, so this is a held-out descriptive diagnostic only.
    original_best = original_loss.mean(0).argmin(1)
    linked_best = linked_loss.mean(0).argmin(1)
    original_actions = choices["original"][:, 0]
    linked_actions = choices["linked"][:, 0]

    report = {
        "inputs": {
            name: {"path": str(paths[name].relative_to(HERE.parent.parent.parent.parent)),
                   "bytes": paths[name].stat().st_size, "sha256": sha256(paths[name])}
            for name in INPUTS
        },
        "protocol": {
            "times": list(TIMES),
            "cue": "horizontal displacement at t=2: dx>0",
            "active_policy": "choices[*][0] (probe)",
            "t6_index": TIMES.index(6),
            "read_only": True,
        },
        "original": {
            "cue_best_time": contingency(original_best, cue),
            "per_fit_strata": strata(original_loss, original_actions, cue),
            "route_counts": route_counts(choices["original"]),
            "tie_controls": tie_report(results, "original"),
        },
        "existing": {
            "per_fit_strata": strata(existing_loss, original_actions, cue),
            "route_counts": route_counts(choices["original"]),
        },
        "linked": {
            "cue_best_time": contingency(linked_best, cue),
            "per_fit_strata": strata(linked_loss, linked_actions, cue),
            "route_counts": route_counts(choices["linked"]),
            "tie_controls": tie_report(results, "linked"),
        },
        "conclusion": {
            "original_context_signal": "cue is not a useful predictor when MI is near zero and cue strata have the same time ranking",
            "linked_control_failure": "strict tie failure only where passive/pooled contrast is exactly zero in a fit; frozen gate is unchanged",
        },
    }
    out = HERE / "diagnosis.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"path": str(out), "bytes": out.stat().st_size,
                      "sha256": sha256(out),
                      "original_mi": report["original"]["cue_best_time"]["mutual_information_nats"],
                      "linked_mi": report["linked"]["cue_best_time"]["mutual_information_nats"]},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
