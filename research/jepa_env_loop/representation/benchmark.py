"""Post-hoc retention, probe-budget diagnostics and two retrospective transfer tasks."""
import copy
import numpy as np
import torch
from .. import fresh
from .corpus import HERE,BASE,ROOT,H,SEEDS,COLD,SOURCE,load,pool,sha,put
from .trial import DEVICE,frames,setup,maps,load_wide,archive
from .probe import CUTS,paired
from . import followup as sp

CONTROL = ("screw_driver","towel")
VIEWS = ("base","A","real","global_base","global_real")


def extra_sources():
    paths = [BASE/p for p in ("fresh_sources.json","fresh.py","extra.py",
                               "fresh_screw_driver.npz","fresh_towel.npz")]
    return {p.relative_to(ROOT).as_posix():sha(p) for p in paths}


def score(a,model,enc,coef,extra=False):
    x = frames(a)
    forecast = {}
    for name,u in sp.inputs(model,enc,x[:-H]):
        if name in coef:
            forecast[name] = (u.double()@coef[name]).reshape(-1,1)
        if extra and name=="real":
            forecast["real_old_probe"] = (u.double()@coef["A"]).reshape(-1,1)
    y = sp.answer(x)
    v = {k:float((r-y).square().mean()) for k,r in forecast.items()}
    v["hold"] = float(y.square().mean())
    return v


@torch.no_grad()
def run(seed):
    w = load_wide(seed,DEVICE)
    enc = {"base":maps(w)}
    for k in ("A","real"):
        enc[k] = copy.deepcopy(enc["base"])
        enc[k].load_state_dict(archive(seed)["models"][k])
    rows = []
    for name in (*SOURCE,*COLD):
        a = pool(name)
        lo,hi = CUTS[name]
        m = {k:[] for k in VIEWS}
        for i in range(lo,hi):
            x = frames(a[i])
            y = sp.answer(x)
            for k,u in sp.inputs(w,enc,x[:-H]):
                if k in VIEWS:
                    m[k].append((i>=hi-2,sp.moments(u,y)))
        coef = {k:sp.fit(m[k])[0] for k in m}
        for i,x in enumerate(a[hi:],hi):
            rows.append(dict(block="primary",task=name,episode=i,
                             scores=score(x,w,enc,coef,True)))
        if name in COLD:
            for i,x in enumerate(sp.read(name),24):
                rows.append(dict(block="second",task=name,episode=i,
                                 scores=score(x,w,enc,coef,True)))
    # Not part of either primary test; these were used by an earlier study.
    previous = load(HERE/"spatial_rows.json")[seed]["weights"]
    weights = {k:torch.tensor(v,device=DEVICE,dtype=torch.double)[:,None]
               for k,v in previous.items() if k in ("real","base","near","cell","raw")}
    for name in CONTROL:
        for i,x in enumerate(fresh.read(name),24):
            rows.append(dict(block="prior",task=name,episode=i,scores=score(x,w,enc,weights)))
    return dict(seed=seed,rows=rows)


def contrast(rows,domains,block):
    values = [[r for r in seed["rows"] if r["block"]==block and r["task"] in domains] for seed in rows]
    keys = [[(r["task"],r["episode"]) for r in v] for v in values]
    if not all(k==keys[0] for k in keys):
        raise ValueError("bad pairs")
    a = {k:np.mean([[r["scores"][k] for r in v] for v in values],0) for k in values[0][0]["scores"]}
    pairs = [("real","base"),("real","hold")]
    if block=="prior":
        pairs += [("real","near"),("real","raw")]
    else:
        pairs += [("real","A"),("A","base"),("real_old_probe","A"),
                  ("global_real","global_base"),("real","global_real")]
    return {m+"_vs_"+n:paired(a[m],a[n],[t for t,i in keys[0]]) for m,n in pairs}


def summary(rows):
    result = {k:contrast(rows,[k],"primary") for k in SOURCE}
    for block in ("primary","second"):
        result[block+"_new_tasks_target_calibrated"] = contrast(rows,list(COLD),block)
    result["prior_recordings"] = contrast(rows,list(CONTROL),"prior")
    for k in CONTROL:
        result[k] = contrast(rows,[k],"prior")
    return result


def prequential():
    runs = load(HERE/"training.json")["runs"]
    result = {}
    for k in SOURCE:
        episodes = [[e["scores"] for e in run["episodes"] if e["task"]==k] for run in runs]
        a = {m:np.mean([[r[m]["issued_mse"] for r in ep] for ep in episodes],0)
             for m in ("real","head_only","shift")}
        a["hold"] = np.mean([[r["real"]["hold"] for r in ep] for ep in episodes],0)
        # Dependent rounds with changing weights: descriptive only, no iid intervals.
        result[k] = {q:dict(gain=float(100*(1-a["real"].mean()/a[q].mean())),
                             wins=int((a["real"]<a[q]).sum()),n=len(a[q])) for q in a if q!="real"}
    return result


if __name__=="__main__":
    setup()
    sp.check()
    sources = extra_sources()
    rows = [run(s) for s in SEEDS]
    put("diagnostic_rows.json",rows)
    groups = summary(rows)
    put("diagnostics.json",dict(role="exploratory; no new primary endpoint",sources=sources,
                                inputs=sha(HERE/"diagnostic_rows.json"),groups=groups,
                                training_stream=prequential()))
    for k,x in groups.items():
        print(k,{q:round(v["gain"],4) for q,v in x.items()})
    print(prequential())
