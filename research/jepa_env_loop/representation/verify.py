"""Recompute summaries, paired tests, source checks, restoration and manifest integrity."""
import argparse
import hashlib
import json

import numpy as np

from .. import fresh
from . import probe,followup,benchmark,rehearse,audit
from .corpus import BASE,ROOT,HERE,SOURCE,COLD,SEEDS,pool,load,put,sha
from .trial import locked,archive


def need(ok,what):
    if not ok:
        raise ValueError(what)


def uniqueness():
    files,decoded = set(),set()
    def register(frames,meta):
        for item,r in zip(frames,meta["files"],strict=True):
            raw = r["sha256"]
            grey = hashlib.sha256(item.tobytes()).hexdigest()
            need(raw not in files and grey not in decoded,"duplicate clip")
            files.add(raw)
            decoded.add(grey)
    for t in SOURCE:
        register(pool(t),load(BASE/"sources.json")[t])
    for t in COLD:
        register(pool(t),load(HERE/f"{t}.json"))
        register(followup.read(t),load(HERE/"new_sources.json")[t])
    for t in benchmark.CONTROL:
        register(fresh.read(t),load(BASE/"fresh_sources.json")[t])
        register(rehearse.read(t),load(HERE/"repeat_sources.json")[t])
    need(len(files)==len(decoded)==246,"clip count")
    return len(files)


def aggregate():
    a = load(HERE/"spatial_rows.json")
    b = load(HERE/"review_rows.json")
    scores = []
    for seed in SEEDS:
        x = a[seed]["rows"] + [r for r in b[seed]["rows"] if r["task"] in benchmark.CONTROL]
        need(len(x)==76,"expected 76")
        scores.append(x)
    ids = [[(r["task"],r["episode"]) for r in rows] for rows in scores]
    need(ids[0]==ids[1]==ids[2] and len(set(ids[0]))==76,"test pairing")
    names = ["real","base","shift","past","near","hold"]
    values = {k:np.array([[r["mse"][k] for r in rows] for rows in scores]) for k in names}
    avg = {k:v.mean(0) for k,v in values.items()}
    a = avg["real"]
    contrasts = {}
    for k in names[1:]:
        pair = probe.paired(a,avg[k],[k[0] for k in ids[0]])
        pair["seed_pct"] = (100*(1-values["real"].mean(1)/values[k].mean(1))).tolist()
        contrasts["real_vs_"+k] = pair
    losses = [dict(task=t,episode=i,gain_pct=float(100*(1-a[j]/avg["base"][j])))
              for j,(t,i) in enumerate(ids[0]) if not a[j]<avg["base"][j]]
    return dict(label="post-hoc pooled description; keep the two locked tests separate",
                protocols=[sha(HERE/f) for f in ("spatial_lock.json","replay_lock.json")],
                recordings=76,frames_scored=sum(r.get("n",390) for r in scores[0]),
                mean_clip_mse={k:float(v.mean()) for k,v in avg.items()},
                pairs=contrasts,nonwins=losses)


def evidence():
    need(locked()==load(HERE/"training.json")["lock"],"training binding")
    print("locks",locked(),followup.check(),rehearse.check())
    print("distinct clips",uniqueness())
    for s in SEEDS:
        pack = archive(s)
        need(set(pack["models"])=={"A","real","shift","past"},"encoder archive")
        t = load(HERE/"review_training.json")[s]
        need(t["matches_original"] and t["sha"]==sha(HERE/f"review_s{s}.pt"),"review digest")
        for fn in ("restoration.json","review_restore.json"):
            rec = load(HERE/fn)[s]
            p = ROOT/f"results/solve_v2/wide_s{s}.pt"
            need(sha(p)==rec["source_sha256"]==rec["restored_sha256"]!=rec["modified_sha256"]
                 and rec["restored_bytes"]==p.stat().st_size and rec["identical"],fn)
    need(probe.summary(load(HERE/"episodes.json"))==load(HERE/"summary.json"),"original summary")
    need(followup.summary(load(HERE/"spatial_rows.json"))==load(HERE/"spatial_summary.json"),"spatial summary")
    need(rehearse.summary(load(HERE/"review_rows.json"))==load(HERE/"review_summary.json"),"replication")
    d = load(HERE/"diagnostics.json")
    need(d["sources"]==benchmark.extra_sources() and d["training_stream"]==benchmark.prequential()
         and d["inputs"]==sha(HERE/"diagnostic_rows.json")
         and d["groups"]==benchmark.summary(load(HERE/"diagnostic_rows.json")),"diagnostics")
    ind = load(HERE/"independent.json")
    need(all(sha(HERE/p)==digest for p,digest in ind["files"].items()),"independent inputs")
    checks = ind["global128"]+ind["local64"]
    need(sum(r["n"] for r in checks)==1152 and max(r["max_relative"] for r in checks)<5e-5,
         "secondary implementation")
    stream = load(HERE/"stream_check.json")
    need(len(stream["frozen"])==9 and max(r["relative"] for r in stream["frozen"])<5e-5,"stream")
    print("3 checkpoints, 6 restorations, 4 summaries, 1152 errors and 9 stream runs verified")
    return aggregate()


def manifest():
    rows = [json.loads(r) for r in audit.LOG.read_bytes().splitlines()]
    records = [r for r in rows if r["kind"]=="manifest"]
    if records:
        entries = records[-1]["artifacts"]
        paths = {r["path"] for r in entries if r.get("role")=="artifact"} | {str(audit.MANIFEST.relative_to(ROOT).as_posix())}
        need(paths=={p.relative_to(ROOT).as_posix() for p in audit.files()},"inventory changed")
        for row in entries:
            actual = audit.receipt(ROOT/row["path"])
            need(all(row[k]==v for k,v in actual.items()),row["path"])
        print("readbacks match",len(entries),"including sources")
    else:
        print("pre-seal verification (no manifest yet)")


if __name__=="__main__":
    args = argparse.ArgumentParser()
    args.add_argument("--pool",action="store_true")
    cmd = args.parse_args()
    res = evidence()
    if cmd.pool:
        put("combined.json",res)
    need(load(HERE/"combined.json")==res,"aggregate")
    print(json.dumps(res,indent=1))
    manifest()
