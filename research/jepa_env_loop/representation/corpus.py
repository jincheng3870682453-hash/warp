"""Pinned, silent top-view ALOHA clips. No robot, user recordings or live settings."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

from .. import data

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
ROOT = HERE.parents[2]
COLD = {
    "battery": ("dd8bda435f5068a0298bd109005828768ecbfa12", 24, 600),
    "tape": ("4501316558b5089d6c392d1366c2475d8941bd49", 24, 700),
    "candy": ("7a19ab84a6b7f376d699c7f12c28535725fd0593", 24, 700),
}
SOURCE = {"cups_open": 30, "coffee": 12}
SEEDS = (0, 1, 2)
H = 8


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path):
    return json.loads(path.read_bytes())


def put(name, obj):
    path = HERE / name
    body = (json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2) + "\n").encode()
    data.write_once(path, body)
    if load(path) != obj:
        raise IOError(path)
    print(name, len(body), sha(path), path.read_text("utf-8").splitlines()[0], flush=True)


def pool(task):
    if task in SOURCE:
        return data.read(task)
    rev, n, t = COLD[task]
    meta = load(HERE / (task + ".json"))
    p = HERE / (task + ".npz")
    if (meta["revision"] != rev or meta["archive_sha256"] != sha(p) or
            [f["episode"] for f in meta["files"]] != list(range(n)) or
            meta["fps"] != 50 or meta["camera"] != data.CAM):
        raise ValueError("source mismatch: " + task)
    with np.load(p, allow_pickle=False) as f:
        x = f["frames"]
    if (x.shape != (n, t, 64, 64) or x.dtype != np.uint8 or
            data.SHA(x.tobytes()) != meta["gray_sha256"]):
        raise ValueError("bad video cache: " + task)
    return x


def fetch(task):
    p = HERE / (task + ".npz")
    m = HERE / (task + ".json")
    if not m.exists():
        # The parent decoder creates temporary files relative to its module-level
        # HERE. Temporarily re-root only in this single-purpose ingest process.
        old = data.HERE
        if task in data.SPECS:
            raise RuntimeError("unexpected task collision")
        data.HERE = HERE
        data.SPECS[task] = COLD[task]
        try:
            meta = data.prepare(task)
            frames = data.ingest(meta)
        finally:
            data.HERE = old
            del data.SPECS[task]
        if not p.exists():
            with p.open("xb") as out:
                np.savez_compressed(out, frames=frames)
        with np.load(p, allow_pickle=False) as f:
            np.testing.assert_array_equal(f["frames"], frames)
        meta.update(archive_sha256=sha(p), gray_sha256=data.SHA(frames.tobytes()))
        put(m.name, meta)
    return pool(task)


def check():
    hashes = set()
    videos = set()
    for name in (*SOURCE, *COLD):
        a = pool(name)
        meta = (load(BASE / "sources.json")[name] if name in SOURCE
                else load(HERE / (name + ".json")))
        for clip, f in zip(a, meta["files"], strict=True):
            digest = data.SHA(clip.tobytes())
            if digest in hashes or f["sha256"] in videos:
                raise ValueError("duplicate episode")
            hashes.add(digest)
            videos.add(f["sha256"])
        print(name, a.shape, meta["gray_sha256"], flush=True)
    print("unique grey and source video hashes", len(hashes), len(videos))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    if args.fetch:
        for key in COLD:
            print("ingest", key, flush=True)
            fetch(key)
    check()
