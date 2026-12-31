"""Matched training-budget rehearsal; separate from both original experiments."""
import argparse
import copy
import io
import numpy as np
import torch
from .. import data,extra
from .corpus import HERE,BASE,ROOT,SEEDS,H,SOURCE,sha,put,load,pool
from . import trial as tr
from . import followup as sp
from .probe import paired,CUTS
from .benchmark import CONTROL,extra_sources
from .trial import DEVICE,frames,load_wide,archive,maps,copy_state

BEGIN = 36
END = 50


def read(task):
    meta = load(HERE/"repeat_sources.json")[task]
    p = HERE/("repeat_"+task+".npz")
    revision,_,n = extra.EXTRA[task]
    if (meta["revision"]!=revision or meta["archive_sha256"]!=sha(p) or
            [r["episode"] for r in meta["files"]]!=list(range(BEGIN,END))):
        raise ValueError("incorrect external recordings")
    with np.load(p,allow_pickle=False) as f:
        a = f["frames"]
    if (a.shape!=(END-BEGIN,n,64,64) or a.dtype!=np.uint8 or
            meta["gray_sha256"]!=data.SHA(a.tobytes())):
        raise ValueError("decoded recordings changed")
    return a[:,:400]


def collect():
    if (HERE/"repeat_sources.json").exists():
        for t in CONTROL:
            print(t,read(t).shape)
        return
    reports = {}
    for task in CONTROL:
        rev,_,n = extra.EXTRA[task]
        if task in data.SPECS:
            raise RuntimeError("unexpected task collision")
        old = data.HERE
        data.SPECS[task] = (rev,END,n)
        data.HERE = HERE
        try:
            meta = data.prepare(task)
            previous = (load(BASE/"extra_sources.json")[task]["files"]+
                        load(BASE/"fresh_sources.json")[task]["files"])
            if meta["files"][:BEGIN]!=previous:
                raise RuntimeError("old source revision mismatch")
            meta.update(count=END-BEGIN,files=meta["files"][BEGIN:END])
            a = data.ingest(meta)
        finally:
            del data.SPECS[task]
            data.HERE = old
        p = HERE/f"repeat_{task}.npz"
        if not p.exists():
            with p.open("xb") as f:
                np.savez_compressed(f,frames=a)
        with np.load(p,allow_pickle=False) as z:
            np.testing.assert_array_equal(a,z["frames"])
        meta.update(archive_sha256=sha(p),gray_sha256=data.SHA(a.tobytes()))
        reports[task] = meta
    put("repeat_sources.json",reports)
    for t in CONTROL:
        print(t,read(t).shape)


def design():
    names = ["rehearse.py","repeat_sources.json",*[f"repeat_{k}.npz" for k in CONTROL],
             "benchmark.py","diagnostics.json"]
    return dict(prior=sp.check(),files={n:sha(HERE/n) for n in names},
                sources={**extra_sources(),(BASE/"extra_sources.json").relative_to(ROOT).as_posix():
                         sha(BASE/"extra_sources.json")},
                replay="keep first four 400-frame clips; cycle one per round from round 31 onwards",
                train="first pass all 1090 windows; second pass 700 current plus 390 old; same 24 steps",
                retention="exploratory on existing cups 36..49 and coffee 16..23; last 2 probe clips per task validate",
                external="unseen IDs 36..49 from both public tasks, first 400 frames; fit on source calibration only",
                primary="independently confirm real vs base, shift and hold: all pooled lower CI >0 and both tasks vs base positive",
                candidate="old-task improvement vs no replay, plus at most 0.5% degradation in coffee and external by lower paired CI; exploratory, not deployment",
                metrics="paired bootstrap within task, 10000 draws, seed means per episode")


def check():
    if load(HERE/"replay_lock.json")!=design():
        raise ValueError("protocol changed")
    return sha(HERE/"replay_lock.json")


def teacher(w,x):
    return torch.cat([w.teacher_enc[:2](q) for q in x.split(128)])


def rehearse(learner,x,y,old,old_y,seed):
    """Replace 390 of 2180 B windows, without crossing episode boundaries."""
    n = len(x)-H-2
    m = len(old)-H-2
    if n!=1090 or m!=390 or learner.pending is None or not torch.equal(learner.prefix,x[:-H]):
        raise ValueError("need a complete current B and an earlier A")
    current = tr.target(y,"real")
    prior = tr.target(old_y,"real")
    loss_before = float((learner.pending-current).double().square().mean())*tr.OUT_SCALE**2
    learner.pending = learner.prefix = None
    gen = torch.Generator().manual_seed(seed)
    idx = torch.arange(n,device=x.device)
    j = torch.arange(m,device=x.device)+len(x)
    both = torch.cat([x,old])
    labels = torch.cat([current,prior])
    cnt = 0
    for ep in range(2):
        order = torch.randperm(n,generator=gen)
        if ep==1:
            # Uniform subset of B plus every eligible anchor window, then mix.
            order = torch.cat([order[:n-m],torch.arange(m)+n])
            order = order[torch.randperm(n,generator=gen)]
        for ids in order.split(tr.BATCH):
            select = ids.to(x.device)
            i = torch.cat([idx,j])[select]
            learner.opt.zero_grad(set_to_none=True)
            emb = learner.enc(torch.cat([both[i],both[i+1],both[i+2]]))
            out = learner.head(tr.delta(*emb.chunk(3)))
            loss = (out-labels[select]).square().mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_([*learner.enc.parameters(),*learner.head.parameters()],
                                           1.,error_if_nonfinite=True,foreach=False)
            learner.opt.step()
            cnt += 1
    return dict(updates=cnt,issued_mse=loss_before,current=2*n-m,old=m)


def train(seed):
    w = load_wide(seed,DEVICE)
    pack = archive(seed)
    torch.manual_seed(7200+seed)
    plain = tr.Loop(w,tr.predictor().to(DEVICE),"real")
    cups = pool("cups_open")[:30].copy()
    for i,a in enumerate(cups):
        x = frames(a)
        plain.forecast(x[:-H])
        plain.settle(x,teacher(w,x),50000*seed+i)
    torch.testing.assert_close(copy_state(plain.enc),pack["models"]["A"],rtol=0,atol=0)
    replay = copy.deepcopy(plain)
    anchors = cups[:4].copy()
    del cups
    history = []
    for i,a in enumerate(pool("coffee")[:12]):
        x = frames(a)
        key = 50000*seed+30+i
        plain.forecast(x[:-H])
        replay.forecast(x[:-H])
        y = teacher(w,x)
        b = plain.settle(x,y,key)
        old = frames(anchors[i%4])
        r = rehearse(replay,x,y,old,teacher(w,old),key)
        if r["updates"]!=b["updates"] or r["old"]+r["current"]!=2*b["n"]:
            raise ValueError("unequal presentation budget")
        history.append(dict(i=i,anchor=i%4,fresh=b,rehearsal=r))
    for net,saved in [(plain.enc,pack["models"]["real"]),(plain.head,pack["auxiliary"])]:
        torch.testing.assert_close(copy_state(net),saved,rtol=0,atol=0)
    path = HERE/f"review_s{seed}.pt"
    candidate = dict(encoder=copy_state(replay.enc),auxiliary=copy_state(replay.head))
    if not path.exists():
        buf = io.BytesIO()
        torch.save(candidate,buf)
        with path.open("xb") as f:
            f.write(buf.getvalue())
    back = torch.load(path,weights_only=True,map_location="cpu")
    torch.testing.assert_close(candidate,back,rtol=0,atol=0)
    print(seed,"A and AB exactly reproduced",sha(path),flush=True)
    return dict(seed=seed,sha=sha(path),matches_original=True,history=history)


@torch.no_grad()
def evaluate(seed):
    w,enc = sp.models(seed)
    selected = load(HERE/"review_training.json")[seed]
    path = HERE/f"review_s{seed}.pt"
    if selected["seed"]!=seed or sha(path)!=selected["sha"]:
        raise ValueError("review checkpoint mismatch")
    enc["replay"] = copy.deepcopy(enc["base"])
    enc["replay"].load_state_dict(torch.load(path,weights_only=True,map_location="cpu")["encoder"])
    enc["A"] = copy.deepcopy(enc["base"])
    enc["A"].load_state_dict(archive(seed)["models"]["A"])
    def sample(x):
        for k,z in sp.inputs(w,enc,x[:-H]):
            if k in enc or k=="near":
                yield k,z
    rows = []
    def score(task,i,a,coef):
        x = frames(a)
        pred = {}
        for k,z in sample(x):
            pred[k] = z.double()@coef[k]
            if k in ("real","replay"):
                pred[k+"_fixedA"] = z.double()@coef["A"]
        y = sp.answer(x)
        errors = {k:float((v-y).square().mean()) for k,v in pred.items()}
        errors["hold"] = float(y.square().mean())
        rows.append(dict(task=task,episode=i,mse=errors))
    joint = {k:[] for k in [*enc,"near"]}
    for t in SOURCE:
        lo,hi = CUTS[t]
        clips = pool(t)
        per = {k:[] for k in joint}
        for i in range(lo,hi):
            x = frames(clips[i])
            y = sp.answer(x)
            for k,z in sample(x):
                per[k].append((i>=hi-2,sp.moments(z,y)))
        coef = {k:sp.fit(data)[0] for k,data in per.items()}
        for k in per:
            joint[k].extend(per[k])
        for i,a in enumerate(clips[hi:],hi):
            score(t,i,a,coef)
    coef = {k:sp.fit(data)[0] for k,data in joint.items()}
    prior = load(HERE/"spatial_rows.json")[seed]["weights"]
    for mode in ("real","base","shift","past","near"):
        np.testing.assert_allclose(coef[mode][:,0].cpu().numpy(),prior[mode],rtol=1e-8,atol=1e-10)
    for t in CONTROL:
        for i,a in enumerate(read(t),BEGIN):
            score(t,i,a,coef)
    return dict(seed=seed,rows=rows)


def contrast(results,domains):
    block = [[v for v in r["rows"] if v["task"] in domains] for r in results]
    ids = [[(v["task"],v["episode"]) for v in row] for row in block]
    if not all(k==ids[0] for k in ids):
        raise ValueError("unpaired")
    vals = {k:np.array([[v["mse"][k] for v in row] for row in block])
            for k in block[0][0]["mse"]}
    pairs = [("real",k) for k in ("base","shift","hold","past","near","A")]
    pairs += [("replay",k) for k in ("real","A","base")]+[("replay_fixedA","real_fixedA")]
    ans = {}
    for a,b in pairs:
        row = paired(vals[a].mean(0),vals[b].mean(0),[k[0] for k in ids[0]])
        row["seeds"] = (100*(1-vals[a].mean(1)/vals[b].mean(1))).tolist()
        ans[a+"_vs_"+b] = row
    return ans


def summary(results):
    groups = {t:contrast(results,[t]) for t in (*SOURCE,*CONTROL)}
    groups["external"] = contrast(results,CONTROL)
    ok = (all(groups["external"]["real_vs_"+k]["ci95"][0]>0 for k in ("base","shift","hold"))
          and all(groups[k]["real_vs_base"]["gain"]>0 for k in CONTROL))
    good = (groups["cups_open"]["replay_vs_real"]["ci95"][0]>0 and
            all(groups[t]["replay_vs_real"]["ci95"][0]>=-.5 for t in ("coffee","external")))
    return dict(lock=sha(HERE/"replay_lock.json"),rows=sha(HERE/"review_rows.json"),
                external_confirmed=ok,rehearsal_screen=good,groups=groups)


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("action",choices=["fetch","lock","train","test"])
    args = ap.parse_args()
    tr.setup()
    if args.action=="fetch":
        collect()
    elif args.action=="lock":
        put("replay_lock.json",design())
    elif args.action=="train":
        print(check(),flush=True)
        put("review_training.json",[train(s) for s in SEEDS])
    else:
        print(check(),flush=True)
        rows = [evaluate(s) for s in SEEDS]
        put("review_rows.json",rows)
        result = summary(rows)
        put("review_summary.json",result)
        print("external",result["external_confirmed"],"rehearsal",result["rehearsal_screen"])
        for t,g in result["groups"].items():
            print(t,{k:round(v["gain"],3) for k,v in g.items()})
