"""Second implementation of both transfer probes (NumPy / direct least squares)."""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
import numpy as np
import torch

from research.jepa_turn_h8.candidate import load_wide
from .corpus import COLD,HERE,pool,put,load,sha
from .trial import DEVICE,setup,archive
from .followup import check,read

ALPHA = np.logspace(-5,-1,5)
MODES = ("base","real","shift","past")


def ground(a):
    cells = a.astype(np.int32).reshape(-1,16,4,16,4).sum((2,4))
    return ((cells[10:]-cells[2:-8])/(255*16)).reshape(-1,256)


@torch.no_grad()
def features(net,a,spatial):
    # Rebuild the stack and time indices, rather than using either evaluation path.
    out = []
    for blk in range(0,len(a)-8,128):
        x = torch.as_tensor(a[blk:min(len(a)-8,blk+128)],device=DEVICE).float().unsqueeze(1)/255
        y = net.stem(x)
        for layer in net.blocks:
            y = layer(y)
        if not spatial:
            y = net.head(y)
        out.append(y.cpu().numpy())
    z = np.concatenate(out)
    d = np.diff(z,axis=0)
    u = np.concatenate([d[:-1],d[1:]],axis=1)
    if spatial:
        return np.moveaxis(u,1,-1).reshape(-1,64).astype(np.float64)
    return u.astype(np.float64)


def calibrate(net,cal,spatial):
    rows = []
    for a,val in cal:
        x = features(net,a,spatial)
        y = ground(a).reshape(len(x),-1)
        rows.append((val,x.T@x,x.T@y))
    def fit(data,r):
        g = sum(s[1] for s in data)
        c = sum(s[2] for s in data)
        return np.linalg.solve(g+np.diag(np.full(len(g),np.trace(g)*r)),c)
    def criterion(r):
        b = fit([a for a in rows if not a[0]],r)
        return sum((b*(g@b-2*c)).sum() for val,g,c in rows if val)
    best = min(ALPHA,key=criterion)
    return fit(rows,best),float(best)


def run():
    check()
    first = load(HERE/"episodes.json")
    second = load(HERE/"spatial_rows.json")
    cold = {k:pool(k) for k in COLD}
    transfer = {k:read(k) for k in COLD}
    calibration = [(a,i>=n-2) for t,j,n in [("cups_open",30,36),("coffee",12,16)]
                   for i,a in enumerate(pool(t)) if j<=i<n]
    result = dict(files={n:sha(HERE/n) for n in ("episodes.json","spatial_rows.json")},
                  global128=[],local64=[])
    for seed in range(3):
        pack = archive(seed)
        ref = {(r["task"],r["episode"]):r for r in first[seed]["rows"]}
        later = {(r["task"],r["episode"]):r for r in second[seed]["rows"]}
        for mode in MODES:
            net = load_wide(seed,DEVICE)
            if mode!="base":
                torch.nn.Sequential(net.stem,net.blocks).load_state_dict(pack["models"][mode])
            for spatial,name in [(False,"global128"),(True,"local64")]:
                deviations = []
                alpha,weight = [],None
                if spatial:
                    weight,r = calibrate(net,calibration,True)
                    alpha.append(r)
                    np.testing.assert_allclose(r,second[seed]["alpha"][mode],rtol=1e-9)
                    np.testing.assert_allclose(weight[:,0],second[seed]["weights"][mode],
                                               rtol=1e-4,atol=1e-5)
                for task in COLD:
                    if not spatial:
                        clips = cold[task]
                        weight,r = calibrate(net,[(a,i>=6) for i,a in enumerate(clips[:8])],False)
                        alpha.append(r)
                        np.testing.assert_allclose(r,first[seed]["alpha"][task+":"+mode][0],rtol=1e-9)
                        batch = enumerate(clips[8:],8)
                    else:
                        batch = enumerate(transfer[task],24)
                    for i,a in batch:
                        pred = (features(net,a,spatial)@weight).reshape(-1,256)
                        actual = ground(a)
                        error = ((pred-actual)**2).mean()
                        expected = (later[task,i]["mse"][mode] if spatial
                                    else ref[task,i]["errors"][mode]["image"])
                        deviations.append(float(abs(error/expected-1)))
                if len(deviations)!=48 or not np.all(np.array(deviations)<5e-5):
                    raise ArithmeticError((name,mode,seed,max(deviations)))
                row = dict(seed=seed,mode=mode,n=len(deviations),max_relative=max(deviations),alpha=alpha)
                result[name].append(row)
                print(name,mode,seed,len(deviations),max(deviations),flush=True)
    for k in ("global128","local64"):
        print(k,"errors",sum(v["n"] for v in result[k]),"max rel",max(v["max_relative"] for v in result[k]))
    put("independent.json",result)


if __name__=="__main__":
    setup()
    run()
