"""Held-out linear probes for the background-invariant JEPA checkpoints.

The training scripts report one calibration split per condition.  This script
uses a fixed, disjoint set of world seeds and fits the probe on one background
condition while evaluating on the same or the other condition.  No labels are
used by the JEPA checkpoint, and the ridge probe is fit only on the calibration
split.
"""
import argparse
import json
from pathlib import Path

import torch

from mjepa.core import MJEPA
from mjepa.transfer import center
from mjepa.train import DEV
from mjepa.world import World


MU = 0.05
BG = 0.25
DIM = 128


@torch.no_grad()
def features(model, bg, seed, n=1024, batch=256):
    """Return frozen embeddings and center labels for a deterministic split."""
    xx, yy = [], []
    for i in range(0, n, batch):
        b = min(batch, n - i)
        w = World(mu=MU, seed=seed + i // batch, bg_persist=bg,
                  bg_fresh=0, vscale=1).reset(b)
        xx.append(model.encode(w.render().to(DEV)).cpu())
        yy.append(center(w).cpu())
    return torch.cat(xx), torch.cat(yy)


def fit_ridge(x, y, reg=1e-2):
    """Fit the same standardized, centered ridge probe as bg_invariant_jepa."""
    xm, xs = x.mean(0), x.std(0).clamp_min(1e-3)
    ym, ys = y.mean(0), y.std(0).clamp_min(1e-3)
    a = (x - xm) / xs
    b = (y - ym) / ys
    eye = torch.eye(a.shape[1], dtype=a.dtype)
    weight = torch.linalg.solve(a.T @ a + reg * eye, a.T @ b)
    return xm, xs, ym, ys, weight


def probe(fit, x, y):
    xm, xs, ym, ys, weight = fit
    pred = ((x - xm) / xs) @ weight * ys + ym
    return float((pred - y).square().mean().sqrt())


def load_model(path):
    data = torch.load(path, map_location=DEV, weights_only=True)
    state = data["model"] if isinstance(data, dict) and "model" in data else data
    model = MJEPA(n_hor=3).to(DEV)
    model.load_state_dict(state)
    return model.eval()


def evaluate(path, n=1024, reg=1e-2, base_seed=910000):
    model = load_model(path)
    out = {"checkpoint": str(path), "n": n, "reg": reg}
    # One pair of disjoint seed ranges is shared by all checkpoints.
    splits = {}
    for bg_name, bg in (("clean", 0.0), ("bg", BG)):
        x_fit, y_fit = features(model, bg, base_seed + (0 if bg_name == "clean" else 20000), n)
        x_test, y_test = features(model, bg, base_seed + (10000 if bg_name == "clean" else 30000), n)
        splits[bg_name] = (x_fit, y_fit, x_test, y_test)
        out[f"zstd_{bg_name}_mean"] = float(x_fit.std(0).mean())
        out[f"zstd_{bg_name}_min"] = float(x_fit.std(0).min())
    for fit_name, (xf, yf, _, _) in splits.items():
        fit = fit_ridge(xf, yf, reg)
        for test_name, (_, _, xt, yt) in splits.items():
            out[f"{fit_name}_to_{test_name}_px"] = probe(fit, xt, yt)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dirs", nargs="+", default=["results/bg_invariant_same600_3s", "results/bg_invariant_norm600_3s"])
    ap.add_argument("--n", type=int, default=1024)
    ap.add_argument("--reg", type=float, default=1e-2)
    ap.add_argument("--out", default="results/bg_invariant_holdout/scores.json")
    args = ap.parse_args()
    rows = []
    for directory in args.dirs:
        for path in sorted(Path(directory).glob("*.pt")):
            rows.append(evaluate(path, args.n, args.reg))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"rows": rows}, indent=2), encoding="utf-8")
    print(json.dumps({"rows": rows}, indent=2))


if __name__ == "__main__":
    main()
