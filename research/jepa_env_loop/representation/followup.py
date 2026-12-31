"""Prospective second sample (IDs 24..39). Host the frozen local-probe test here."""
import argparse
import copy
import numpy as np
import torch
from torch.nn import functional as F

from .. import data
from .corpus import BASE,HERE,H,COLD,SOURCE,SEEDS,pool,put,sha,load
from .trial import setup,locked,maps,archive,frames,load_wide,DEVICE
from .probe import CUTS,GRID,paired

STOP = 40


def read(name):
    meta = load(HERE/"new_sources.json")[name]
    p = HERE/f"new_{name}.npz"
    rev,lo,n = COLD[name]
    if (meta["revision"]!=rev or meta["archive_sha256"]!=sha(p) or
            [q["episode"] for q in meta["files"]]!=list(range(lo,STOP))):
        raise ValueError("bad validation set")
    with np.load(p,allow_pickle=False) as z:
        x = z["frames"]
    if x.dtype!=np.uint8 or x.shape!=(STOP-lo,n,64,64) or data.SHA(x.tobytes())!=meta["gray_sha256"]:
        raise ValueError("bad decoded data")
    return x


def acquire():
    if not (HERE/"new_sources.json").exists():
        records = {}
        for name,(rev,lo,n) in COLD.items():
            old = data.HERE
            if name in data.SPECS:
                raise RuntimeError("unexpected source")
            data.HERE = HERE
            data.SPECS[name] = (rev,STOP,n)
            try:
                meta = data.prepare(name)
                if meta["files"][:lo] != load(HERE/f"{name}.json")["files"]:
                    raise ValueError("snapshot changed")
                meta.update(files=meta["files"][lo:],count=STOP-lo)
                x = data.ingest(meta)
            finally:
                del data.SPECS[name]
                data.HERE = old
            p = HERE/f"new_{name}.npz"
            if not p.exists():
                with p.open("xb") as f:
                    np.savez_compressed(f,frames=x)
            with np.load(p,allow_pickle=False) as z:
                np.testing.assert_array_equal(x,z["frames"])
            meta.update(archive_sha256=sha(p),gray_sha256=data.SHA(x.tobytes()))
            records[name] = meta
        put("new_sources.json",records)
    unique()


def unique():
    video, grey = set(),set()
    for t in (*SOURCE,*COLD):
        m = load(BASE/"sources.json")[t] if t in SOURCE else load(HERE/f"{t}.json")
        for a,r in zip(pool(t),m["files"],strict=True):
            video.add(r["sha256"])
            grey.add(data.SHA(a.tobytes()))
    for t in COLD:
        x = read(t)
        for a,r in zip(x,load(HERE/"new_sources.json")[t]["files"],strict=True):
            video.add(r["sha256"])
            grey.add(data.SHA(a.tobytes()))
        print(t,x.shape,sha(HERE/f"new_{t}.npz"),flush=True)
    if len(video)!=194 or len(grey)!=194:
        raise ValueError("duplicate source")
    print("unique clips by raw and decoded SHA",len(video),len(grey),flush=True)


MODES = ("base","real","shift","past")
VIEWS = (*MODES,"cell","raw","near","global_base","global_real")
PAIRS = [("real",s) for s in ("base","shift","past","hold","cell","raw","near","global_real")]
PAIRS += [("global_real","global_base"),("base","hold"),("shift","base"),("past","base")]


def spec():
    files = ["training.json","summary.json","followup.py","new_sources.json",
             *[f"student_s{s}.pt" for s in SEEDS],*[f"new_{name}.npz" for name in COLD]]
    return dict(lock=locked(),files={f:sha(HERE/f) for f in files},horizon=H,
                study="second sample after seeing first negative result; original model and training unchanged",
                calibration="only cups 30..35 and coffee 12..15; last two from each validate ridge, refit all 10",
                predictors=list(VIEWS),alpha=list(GRID),episodes={k:[lo,STOP-1] for k,(_,lo,n) in COLD.items()},
                metric="mean of per-clip signed 16x16 image-change MSEs, average 3 seeds inside each clip",
                comparison="same two local differences, last feature map, one shared 64-to-1 ridge per encoder; global control fitted on same source only",
                primary="real beats base, shift, past, persistence: each pooled paired lower 95% bound above zero plus gain vs base in all three tasks",
                challenge="also compare against 4x4 raw, pooled own-cell, pooled 3x3 neighbors and original global transfer",
                resampling="paired whole clips by task 10000 draws; not uncertainty over new tasks or seeds")


def check():
    if load(HERE/"spatial_lock.json")!=spec():
        raise ValueError("second protocol mismatch")
    return sha(HERE/"spatial_lock.json")


def changes(m):
    d = m[1:]-m[:-1]
    z = torch.cat([d[:-1],d[1:]],1)
    return z.permute(0,2,3,1).reshape(-1,z.shape[1]) if m.ndim==4 else z


def answer(x):
    v = F.avg_pool2d(x,4)
    return (v[2+H:]-v[2:-H]).reshape(-1,1).double()


def inputs(w,encoders,x):
    # Accept only the visible prefix. Each yield has two differences per forecast.
    p = F.avg_pool2d(x,4)
    yield "cell",changes(p)
    yield "raw",changes(F.pixel_unshuffle(x,4))
    # Padded 3x3 neighborhood of 16x16 pooled pixels, equivalent to unfold.
    pad = F.pad(p,(1,1,1,1))
    patches = torch.cat([pad[:,:,i:i+16,j:j+16] for i in range(3) for j in range(3)],1)
    yield "near",changes(patches)
    for k,enc in encoders.items():
        local = torch.cat([enc(c) for c in x.split(128)])
        yield k,changes(local)
        if k in ("base","real"):
            yield "global_"+k,changes(torch.cat([w.head(c) for c in local.split(128)]))


def moments(x,y):
    x = x.double()
    y = y.reshape(len(x),-1)
    return x.T@x,x.T@y,y.square().sum()


def add(rows):
    return tuple(sum(col) for col in zip(*rows))


def solve(mom,alpha):
    g,b,_ = mom
    reg = alpha*g.trace().clamp_min(1e-12)
    return torch.linalg.solve(g+torch.eye(len(g),dtype=g.dtype,device=g.device)*reg,b)


def fit(rows):
    dev = add([m for val,m in rows if not val])
    g,v,yy = add([m for val,m in rows if val])
    def loss(alpha):
        b = solve(dev,alpha)
        return float(yy+((g@b-2*v)*b).sum())
    best = min(GRID,key=loss)
    return solve(add([m for _,m in rows]),best),best


def models(seed):
    w = load_wide(seed,DEVICE)
    m = {"base":maps(w)}
    for k,state in archive(seed)["models"].items():
        if k in MODES:
            m[k] = copy.deepcopy(m["base"])
            m[k].load_state_dict(state)
            m[k].requires_grad_(False).eval()
    return w,m


@torch.no_grad()
def calibrate(seed):
    w,enc = models(seed)
    rows = {k:[] for k in VIEWS}
    for task in SOURCE:
        lo,hi = CUTS[task]
        data_in = pool(task)
        for i in range(lo,hi):
            x = frames(data_in[i])
            y = answer(x)
            for k,u in inputs(w,enc,x[:-H]):
                rows[k].append((i>=hi-2,moments(u,y)))
    coef,alpha = {},{}
    for k in rows:
        coef[k],alpha[k] = fit(rows[k])
    return w,enc,coef,alpha


@torch.no_grad()
def evaluate(seed):
    w,enc,coef,alpha = calibrate(seed)
    rows = []
    for task,(_,start,n) in COLD.items():
        for i,a in enumerate(read(task),start):
            x = frames(a)
            pred = {k:(u.double()@coef[k]).reshape(-1,1) for k,u in inputs(w,enc,x[:-H])}
            y = answer(x)
            errors = {k:float((r-y).square().mean()) for k,r in pred.items()}
            errors["hold"] = float(y.square().mean())
            # A spatially offset feature prediction as a localization check.
            wrong = pred["real"].reshape(-1,16,16).roll(8,2)
            errors["offset"] = float((wrong.reshape(-1,1)-y).square().mean())
            rows.append(dict(task=task,episode=i,n=n-2-H,mse=errors))
        print(seed,task,len(rows),flush=True)
    return dict(seed=seed,alpha=alpha,weights={k:c[:,0].tolist() for k,c in coef.items()
                                             if not k.startswith("global_")},rows=rows)


def group(results,domains):
    rows = [[r for r in run["rows"] if r["task"] in domains] for run in results]
    keys = [[(r["task"],r["episode"]) for r in block] for block in rows]
    expected = [(t,i) for t in COLD if t in domains for i in range(COLD[t][1],STOP)]
    if len(rows)!=3 or not all(k==expected for k in keys):
        raise ValueError("unpaired test rows")
    values = {k:np.array([[r["mse"][k] for r in s] for s in rows]) for k in rows[0][0]["mse"]}
    means = {k:v.mean(0) for k,v in values.items()}
    comps = {}
    for a,b in PAIRS+[("real","offset")]:
        res = paired(means[a],means[b],[k[0] for k in expected])
        res["seeds"] = (100*(1-values[a].mean(1)/values[b].mean(1))).tolist()
        comps[a+"_vs_"+b] = res
    return dict(n=len(expected),windows=sum(r["n"] for r in rows[0]),
                mse={k:float(v.mean()) for k,v in means.items()},pairs=comps)


def summary(results):
    groups = {k:group(results,[k]) for k in COLD}
    groups["all"] = group(results,list(COLD))
    passed = (all(groups["all"]["pairs"]["real_vs_"+k]["ci95"][0]>0
                  for k in ("base","shift","past","hold"))
              and all(groups[k]["pairs"]["real_vs_base"]["gain"]>0 for k in COLD))
    return dict(lock=sha(HERE/"spatial_lock.json"),runs=sha(HERE/"spatial_rows.json"),
                primary_pass=passed,groups=groups)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("action",choices=["fetch","lock","run","check"])
    action = ap.parse_args().action
    setup()
    if action=="fetch":
        acquire()
    elif action=="lock":
        unique()
        put("spatial_lock.json",spec())
    elif action=="run":
        print("locked",check())
        results = [evaluate(s) for s in SEEDS]
        put("spatial_rows.json",results)
        final = summary(results)
        put("spatial_summary.json",final)
        print("second test",final["primary_pass"])
        for task,g in final["groups"].items():
            print(task,g["pairs"]["real_vs_base"])
    else:
        print("locked",check())
        saved = load(HERE/"spatial_summary.json")
        if saved!=summary(load(HERE/"spatial_rows.json")):
            raise ValueError("second test summary mismatch")
        print("matched",saved["primary_pass"])
