"""Descriptive timing diagnostic: when does a simple displacement cue become useful?

This is held-out analysis only.  It uses frozen readers and targets to diagnose
where context appears; it does not train a new policy and does not alter the
frozen intervention protocol.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from . import score

HERE = Path(__file__).resolve().parent
TIMES = tuple(score.env.TIMES)


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def mutual_information(best: np.ndarray, cue: np.ndarray) -> float:
    table = np.zeros((2, len(TIMES)), dtype=int)
    for c in (0, 1):
        table[c] = np.bincount(best[cue == c], minlength=len(TIMES))
    p = table / table.sum()
    pc = p.sum(1, keepdims=True)
    pt = p.sum(0, keepdims=True)
    nz = p > 0
    return float(np.sum(p[nz] * np.log(p[nz] / (pc @ pt)[nz])))


def one_case(loss: np.ndarray, x: np.ndarray) -> dict:
    # Collapse reader replicas before selecting the descriptive best time.
    mean_loss = loss.mean(0)
    best = mean_loss.argmin(1)
    global_idx = int(mean_loss.mean(0).argmin())
    global_mse = float(mean_loss[:, global_idx].mean())
    out = []
    for t in range(1, 8):
        cue = x[:, t, 0] > x[:, 0, 0]
        table = np.zeros((2, len(TIMES)), dtype=int)
        for c in (0, 1):
            table[c] = np.bincount(best[cue == c], minlength=len(TIMES))
        chosen = np.where(cue, table[1].argmax(), table[0].argmax())
        adaptive_mse = float(mean_loss[np.arange(len(x)), chosen].mean())
        out.append({
            "observed_time": t,
            "cue": "dx>0 at observed time",
            "counts": table.tolist(),
            "mutual_information_nats": mutual_information(best, cue),
            "global_best_time": TIMES[global_idx],
            "global_mse": global_mse,
            "two_bin_mse": adaptive_mse,
            "two_bin_minus_global_mse": adaptive_mse - global_mse,
            "cue_sizes": [int((~cue).sum()), int(cue.sum())],
        })
    return {"global_best_time": TIMES[global_idx], "by_observed_time": out}


def main() -> None:
    model_path = HERE / "models.npz"
    panel_path = HERE / "test.npz"
    if not model_path.is_file() or not panel_path.is_file():
        raise FileNotFoundError("frozen models/test panel are required")
    with np.load(model_path, allow_pickle=False) as m:
        original_reader = m["original_reader"]
        linked_reader = m["linked_reader"]
    with np.load(panel_path, allow_pickle=False) as z:
        panel = {k: z[k] for k in z.files}
    if panel["x"].shape != (16384, 9, 2):
        raise ValueError(f"unexpected x shape {panel['x'].shape}")
    original = score.loss_table(original_reader, panel, 0)
    a = score.loss_table(linked_reader, panel, 0)
    b = score.loss_table(linked_reader, panel, 1)
    branch = panel["x"][:, 2, 0] > panel["x"][:, 0, 0]
    linked = np.where(branch[None, :, None], b, a)
    report = {
        "inputs": {
            "models.npz": {"bytes": model_path.stat().st_size, "sha256": digest(model_path)},
            "test.npz": {"bytes": panel_path.stat().st_size, "sha256": digest(panel_path)},
        },
        "protocol": {
            "candidate_times": list(TIMES),
            "cue_definition": "sign of horizontal displacement from t0 at observed time",
            "descriptive_only": True,
            "no_policy_retraining": True,
        },
        "original": one_case(original, panel["x"]),
        "linked_factual": one_case(linked, panel["x"]),
        "interpretation": "The first observed time whose two-bin MSE improves on global is a candidate early cue; this does not establish a deployable policy because the calculation uses held-out targets.",
    }
    out = HERE / "early_cues.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({
        "path": str(out), "bytes": out.stat().st_size, "sha256": digest(out),
        "original_mi": [round(v["mutual_information_nats"], 9) for v in report["original"]["by_observed_time"]],
        "linked_mi": [round(v["mutual_information_nats"], 9) for v in report["linked_factual"]["by_observed_time"]],
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
