"""Restore disposable full-checkpoint copies byte-for-byte. Never edit solve_v2."""
from pathlib import Path
import tempfile
import torch
from .corpus import HERE, ROOT, SEEDS, sha, load, put
from .trial import locked, archive, load_wide, maps


def original(seed):
    name = f"results/solve_v2/wide_s{seed}.pt"
    p = ROOT / name
    if seed not in SEEDS or sha(p) != load(HERE/"lock.json")["sources"][name]:
        raise ValueError("wrong source")
    return p


def restore(dst, seed, candidate_sha):
    path = Path(dst)
    if (path.is_symlink() or path.resolve().parent.parent != HERE or
            not path.resolve().parent.name.startswith("restore-") or
            path.name != f"working_s{seed}.pt" or sha(path) != candidate_sha):
        raise ValueError("not the intended isolated working copy")
    src = original(seed)
    stage = path.with_suffix(".restoring")
    with stage.open("xb") as handle:
        handle.write(src.read_bytes())
    if sha(stage) != sha(src):
        raise IOError("restoration readback")
    stage.replace(path)
    if path.read_bytes()!=src.read_bytes():
        raise IOError("byte mismatch")
    return sha(path)


def exercise(seed,review=False):
    src = original(seed)
    pre = sha(src)
    with tempfile.TemporaryDirectory(dir=HERE,prefix="restore-") as tmp:
        p = Path(tmp)/f"working_s{seed}.pt"
        w = load_wide(seed,"cpu")
        if review:
            weights = HERE/f"review_s{seed}.pt"
            if sha(weights)!=load(HERE/"review_training.json")[seed]["sha"]:
                raise ValueError("rehearsal checkpoint mismatch")
            state = torch.load(weights,weights_only=True,map_location="cpu")["encoder"]
        else:
            state = archive(seed)["models"]["real"]
        maps(w).load_state_dict(state,strict=True)
        blob = torch.load(src,map_location="cpu",weights_only=True)
        blob["model"] = w.state_dict()
        with p.open("xb") as dst:
            torch.save(blob,dst)
        changed = sha(p)
        if changed == pre:
            raise ValueError("no candidate changes")
        check = torch.load(p,map_location="cpu",weights_only=True)["model"]
        base = torch.load(src,map_location="cpu",weights_only=True)["model"]
        names = [n for n in base if torch.is_tensor(base[n]) and not torch.equal(base[n],check[n])]
        if (not names or set(check)!=set(base) or base["_extra_state"]!=check["_extra_state"]
                or any(not n.startswith(("stem.","blocks.")) for n in names)):
            raise ValueError("out-of-scope tensor")
        size = p.stat().st_size
        with p.open("rb") as fh:
            first = fh.readline()[:12].hex()
        after = restore(p,seed,changed)
        print(seed,"source",pre,"restored",after,"byte-equal",pre==after,flush=True)
        if pre!=sha(src) or after!=pre:
            raise ValueError("source changed")
        return dict(seed=seed, path=str(src), source_sha256=pre, source_bytes=src.stat().st_size,
                    temporary=p.name, temporary_bytes=size, temporary_header=first,
                    modified_sha256=changed, changed=names, restored_sha256=after,
                    restored_bytes=p.stat().st_size, identical=True)


if __name__ == "__main__":
    locked()
    put("restoration.json",[exercise(s) for s in SEEDS])
    if (HERE/"review_training.json").is_file():
        put("review_restore.json",[exercise(s,True) for s in SEEDS])
