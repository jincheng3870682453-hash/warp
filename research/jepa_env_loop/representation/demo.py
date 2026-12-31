"""Live-style replay with 8-frame settlement, no camera or device access."""
import argparse
from collections import deque
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F

from .corpus import H,HERE,COLD,pool,load,put,sha
from .trial import Loop,archive,setup,predictor,DEVICE,maps,load_wide,frames
from . import followup as sp


class Stream:
    """Default: frozen transfer. Optional whole-episode training stays in RAM."""
    def __init__(self,seed=0):
        if seed not in (0,1,2):
            raise ValueError("invalid seed")
        summary = load(HERE/"spatial_summary.json")
        if summary["lock"]!=sp.check() or summary["runs"]!=sha(HERE/"spatial_rows.json"):
            raise ValueError("probe digest mismatch")
        bundle = archive(seed)
        self.w = load_wide(seed,DEVICE)
        maps(self.w).load_state_dict(bundle["models"]["real"])
        head = predictor().to(DEVICE)
        head.load_state_dict(bundle["auxiliary"])
        self.loop = Loop(self.w,head,"real")
        scores = load(HERE/"spatial_rows.json")[seed]
        self.coef = torch.tensor(scores["weights"]["real"],device=DEVICE,dtype=torch.double)
        self.alpha = scores["alpha"]["real"]
        self.training_count = 0
        self.active = False

    def begin(self,learn=False):
        if self.active:
            raise RuntimeError("end previous episode first")
        self.active = True
        self.learn = learn
        self.i = -1
        self.buf = []
        self.past = deque(maxlen=3)
        self.due = {}
        self.errors = torch.zeros(2,dtype=torch.double,device=DEVICE)
        self.scored = 0

    @torch.no_grad()
    def push(self,grey):
        if not self.active:
            raise RuntimeError("call begin")
        if not isinstance(grey,np.ndarray) or grey.shape!=(64,64) or grey.dtype!=np.uint8:
            raise ValueError("one 64x64 uint8 grey image required")
        self.i += 1
        if self.learn:
            self.buf.append(grey.copy())
        x = frames(grey.copy()[None])
        current = F.avg_pool2d(x,4)[0,0].double()
        self.past.append(self.loop.enc(x)[0])
        if self.i in self.due:
            past,forecast = self.due.pop(self.i)
            self.errors += (torch.stack([past,forecast])-current).square().mean((1,2))
            self.scored += 1
        if self.i<2:
            return None
        a,b,c = self.past
        features = torch.cat([b-a,c-b]).permute(1,2,0)
        pred = current + features.double()@self.coef
        self.due[self.i+H] = (current,pred)
        return dict(issued=self.i,due=self.i+H,forecast=pred.clone(),settled=self.scored)

    def end(self):
        if not self.active:
            raise RuntimeError("call begin")
        self.active = False
        self.due.clear()
        self.past.clear()
        if not self.scored:
            self.buf.clear()
            raise ValueError("need at least 11 frames")
        hold,mse = (self.errors/self.scored).tolist()
        if self.learn:
            # Optional own-video updates, NOT used to score the frozen studies.
            x = frames(np.stack(self.buf))
            self.buf.clear()
            self.loop.forecast(x[:-H])
            t = torch.cat([self.w.teacher_enc[:2](b) for b in x.split(128)])
            self.loop.settle(x,t,30000+self.training_count)
            with torch.no_grad():
                u = sp.changes(torch.cat([self.loop.enc(b) for b in x[:-H].split(128)]))
                self.coef = sp.solve(sp.moments(u,sp.answer(x)),self.alpha)[:,0]
            self.training_count += 1
        return dict(hold=hold,mse=mse,n=self.scored,learned=self.training_count)


def play(model,a,learn=False):
    model.begin(learn)
    for image in a:
        model.push(image)
    return model.end()


def regression():
    stream_results = []
    for seed in range(3):
        demo = Stream(seed)
        refs = load(HERE/"spatial_rows.json")[seed]["rows"]
        for task in COLD:
            rec = play(demo,sp.read(task)[0])
            expected = next(r for r in refs if r["episode"]==24 and r["task"]==task)
            if rec["n"]!=expected["n"] or rec["learned"]:
                raise ValueError("settlement count mismatch")
            diff = abs(rec["mse"]/expected["mse"]["real"]-1)
            if not diff<5e-5:
                raise AssertionError(diff)
            stream_results.append(dict(seed=seed,task=task,episode=24,relative=diff,**rec))
    # Exercise opt-in updating only on two known training clips.
    demo = Stream(0)
    x = pool("cups_open")[:2,:64]
    old = demo.loop.enc[0][0].weight.detach().clone()
    warm = play(demo,x[0],True)
    frozen = demo.loop.enc[0][0].weight.detach().clone()
    after = play(demo,x[1])
    if torch.equal(old,frozen) or not torch.equal(frozen,demo.loop.enc[0][0].weight) or after["learned"]!=1:
        raise ValueError("learn flag not honored")
    print("stream clips",len(stream_results),"max relative gap",max(r["relative"] for r in stream_results))
    put("stream_check.json",dict(frozen=stream_results,warmup=warm,after=after))


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    ap.add_argument("--input",type=Path,help="uint8 .npy [N,T,64,64]")
    ap.add_argument("--learn",type=int,default=0,help="update after first N supplied episodes")
    ap.add_argument("--seed",choices=(0,1,2),type=int,default=0)
    args = ap.parse_args()
    setup()
    if args.check:
        if args.input or args.learn:
            ap.error("--check does not accept user recordings")
        regression()
    else:
        if not args.input and args.learn:
            ap.error("learning requires --input")
        clips = (np.load(args.input,allow_pickle=False,mmap_mode="r") if args.input
                 else sp.read("battery")[:1])
        if (not isinstance(clips,np.ndarray) or clips.dtype!=np.uint8 or clips.ndim!=4 or
                clips.shape[2:]!=(64,64) or clips.shape[1]<11 or not 0<=args.learn<len(clips)):
            ap.error("need uint8 [N,T>=11,64,64] and 0 <= learn < N")
        model = Stream(args.seed)
        for i,a in enumerate(clips):
            print(i,play(model,a,i<args.learn),flush=True)
