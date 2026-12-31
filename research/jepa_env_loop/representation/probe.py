"""Locked transfer tests: discard training heads and read out genuine future frame changes."""
import copy
import numpy as np
import torch
from torch.nn import functional as F

from research.jepa_turn_h8.candidate import load_wide
from .corpus import HERE, H, COLD, SOURCE, SEEDS, pool, put, sha
from .trial import setup, locked, DEVICE, archive, frames, maps

GRID = (1e-5, 1e-4, 1e-3, 1e-2, 1e-1)
ORDER = ("base","A","real","shift","past","pixels")
CUTS = {"cups_open":(30,36), "coffee":(12,16), **{t:(0,8) for t in COLD}}


def features(z):
    # No absolute position or background as a direct input to the probes.
    d = z[1:] - z[:-1]
    return torch.cat([d[:-1],d[1:]],1)


def pixel(x):
    return F.avg_pool2d(x,4).flatten(1)


def pooled(x):
    return torch.cat([pixel(q) for q in x.split(128)])


def labels(x,w):
    t = torch.cat([w.target_encode(b) for b in x.split(128)])
    y = torch.cat([pooled(x),t],dim=1)
    return y[2+H:]-y[2:-H]


def data_for(x,w,enc):
    prefix = x[:-H]
    if enc is None:
        return features(pooled(prefix))
    zs = torch.cat([w.head(enc(q)) for q in prefix.split(128)])
    return features(zs)


def stack(rows):
    return tuple(torch.cat(v).double() for v in zip(*rows))


def fit(x,y):
    gram = x.T @ x
    cross = x.T @ y
    lam = x.new_tensor(GRID) * gram.trace().clamp_min(1e-12)
    g = gram.repeat(len(GRID),1,1)
    g.diagonal(dim1=1,dim2=2).add_(lam[:,None])
    return torch.cholesky_solve(cross.expand(len(lam),-1,-1),torch.linalg.cholesky(g))


def calibrate(rows):
    # Hyperparameter tuning sees the calibration set only, never evaluation frames.
    if len(rows) < 4:
        raise ValueError("too few calibration episodes")
    x,y = stack(rows[:-2])
    trial = fit(x,y)
    vx,vy = stack(rows[-2:])
    err = (vx @ trial - vy).square()
    choices = [int(part.mean((1,2)).argmin()) for part in err.split([256,128],-1)]
    all_coef = fit(*stack(rows))
    coef = torch.cat([all_coef[choices[0],:,:256], all_coef[choices[1],:,256:]],1)
    return coef, [GRID[i] for i in choices]


def motion_stats(x):
    d = x[:, :x.shape[1]//2].double()
    d = d - d.mean(0)
    c = d.T @ d / len(d)
    val = torch.linalg.eigvalsh(c).clamp_min(0)
    p = val / val.sum().clamp_min(1e-20)
    return dict(rms=float(c.diagonal().mean().sqrt()),
                erank=float((-(p*p.clamp_min(1e-20).log()).sum()).exp()))


def errors(pred,y):
    diff = (pred.double() - y.double()).square()
    return dict(image=float(diff[:,:256].mean()), teacher=float(diff[:,256:].mean()))


@torch.no_grad()
def evaluate(seed, arrays):
    w = load_wide(seed,DEVICE)
    pack = archive(seed)
    encoders = {"base":maps(w)}
    for name,state in pack["models"].items():
        enc = copy.deepcopy(encoders["base"])
        enc.load_state_dict(state, strict=True)
        encoders[name] = enc.requires_grad_(False).eval()
    encoders["pixels"] = None
    out, selected = [], {}
    src = {name:[] for name in ORDER}
    zero = {}
    for task in (*SOURCE,*COLD):
        start,cut = CUTS[task]
        if task in COLD and not zero:
            for k in ORDER:
                zero[k], selected["source:"+k] = calibrate(src[k])
        rows = {name:[] for name in ORDER}
        fitted = {}
        for i in range(start,len(arrays[task])):
            if i == cut:
                for k in ORDER:
                    fitted[k], selected[task+":"+k] = calibrate(rows[k])
                    if task in SOURCE:
                        src[k].extend(rows[k])
                rows.clear()
            x = frames(arrays[task][i])
            design = {k:data_for(x,w,encoders[k]) for k in ORDER}
            if i < cut:
                y = labels(x,w)
                for k in ORDER:
                    rows[k].append((design[k],y))
                continue
            # All the forecasts, including zero-target-calibration transfer, are made
            # before computing the independent pixel and frozen-teacher answers.
            pred = {k:design[k].double() @ fitted[k] for k in ORDER}
            if task in COLD:
                pred.update({"zero_"+k:design[k].double() @ zero[k] for k in ORDER})
            y = labels(x,w)
            score = {k:errors(v,y) for k,v in pred.items()}
            score["hold"] = errors(torch.zeros_like(y),y)
            stats = {k:motion_stats(design[k]) for k in ORDER if k!="pixels"}
            out.append(dict(task=task,episode=i,seed=seed,n=len(y),errors=score,stats=stats))
        print("tested", seed,task,len(arrays[task])-cut,flush=True)
    return dict(seed=seed,rows=out,alpha=selected)


def paired(a,b,tasks):
    # Positive = lower error for a. Resample paired whole episodes within each task.
    rng = np.random.default_rng(31307)
    ids = np.arange(len(a))
    chunks = [ids[np.array(tasks)==t] for t in sorted(set(tasks))]
    draw = np.hstack([rng.choice(s,(10000,len(s))) for s in chunks])
    gain = 100*(1-a.mean()/b.mean())
    boot = 100*(1-a[draw].mean(1)/b[draw].mean(1))
    return dict(gain=float(gain),ci95=np.quantile(boot,[.025,.975]).tolist(),
                wins=int((a<b).sum()),total=len(a))


def group(results,domains):
    rows = [[r for r in run["rows"] if r["task"] in domains] for run in results]
    pairs = [[(r["task"],r["episode"]) for r in run] for run in rows]
    if (len(rows)!=len(SEEDS) or len(set(pairs[0]))!=len(pairs[0]) or
            not all(p==pairs[0] for p in pairs)):
        raise ValueError("unpaired episodes")
    tasks = [t for t,i in pairs[0]]
    contrasts = [("real","base"),("real","shift"),("real","past"),("real","hold"),
                 ("real","A"),("A","base"),("real","pixels"),("base","hold"),
                 ("shift","base"),("past","base")]
    if set(domains)<=set(COLD):
        contrasts += [("zero_real","zero_base"),("zero_real","hold"),
                      ("zero_real","zero_shift"),("zero_real","zero_pixels")]
    ans = dict(episodes=len(pairs[0]),windows=sum(r["n"] for r in rows[0]))
    for metric in ("image","teacher"):
        values = {k:np.array([[r["errors"][k][metric] for r in run] for run in rows])
                  for k in rows[0][0]["errors"]}
        mean = {k:v.mean(0) for k,v in values.items()}
        comparisons = {}
        for a,b in contrasts:
            result = paired(mean[a],mean[b],tasks)
            result["by_seed"] = (100*(1-values[a].mean(1)/values[b].mean(1))).tolist()
            comparisons[a+"_vs_"+b] = result
        ans[metric] = dict(mse={k:float(v.mean()) for k,v in mean.items()},pairs=comparisons)
    ans["geometry"] = {k:{s:float(np.mean([r["stats"][k][s] for run in rows for r in run]))
                            for s in ("erank","rms")} for k in rows[0][0]["stats"]}
    return ans


def summary(results):
    groups = {k:group(results,[k]) for k in CUTS}
    groups["transfer"] = group(results,list(COLD))
    main = groups["transfer"]["image"]["pairs"]
    passed = (all(main[k]["ci95"][0]>0 for k in ("real_vs_base","real_vs_shift"))
              and all(groups[t]["image"]["pairs"]["real_vs_base"]["gain"]>0 for t in COLD))
    return dict(protocol=sha(HERE/"lock.json"),episodes_sha256=sha(HERE/"episodes.json"),
                primary_pass=passed,groups=groups)


if __name__ == "__main__":
    setup()
    locked()
    arrays = {k:pool(k) for k in CUTS}
    results = [evaluate(seed,arrays) for seed in SEEDS]
    put("episodes.json",results)
    final = summary(results)
    put("summary.json",final)
    print("primary",final["primary_pass"])
    for name,g in final["groups"].items():
        print(name,"pixel",g["image"]["pairs"]["real_vs_base"],flush=True)
