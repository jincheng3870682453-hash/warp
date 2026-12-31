"""Within-episode trust from matured errors. Raw predictions are never rewritten."""
import torch
from .bank import LiveReplay
from .loop import H

WARM=8


class Trust:
    def __init__(self):
        self.n=0
        self.dot=0.
        self.power=0.

    def update(self, feature, actual_change):
        self.dot=self.dot+torch.dot(feature.double().flatten(),actual_change.double().flatten())
        self.power=self.power+feature.double().square().sum()
        self.n+=1

    def weight(self, upper):
        return 0. if self.n<WARM else (self.dot/self.power.clamp_min(1.e-15)).clamp(0,upper)


class GuardedReplay(LiveReplay):
    """Add delayed least-squares trust to the previous-episodes predictor.

    Every issued vector is a mixture of current teacher state and the
    predicted h8 state. Each episode starts with no prior on trust.
    """
    def begin(self,learn=True):
        super().begin(learn)
        self.shrink=Trust()
        self.speed=Trust()
        self.guarded=[]
        self.trend=[]
        self.mix=[]

    @torch.no_grad()
    def push(self,image):
        item=super().push(image)
        if item is None:
            return None
        t=item['time']
        a=self.targets
        if t>=2+H:
            j=t-H
            self.shrink.update(self.predictions[j-2]-a[j],a[t]-a[j])
            self.speed.update(a[j]-a[j-2],a[t]-a[j])
        weight=self.shrink.weight(1.)
        alpha=self.speed.weight(H/2)
        self.guarded.append(a[t]+(self.predictions[-1]-a[t])*weight)
        self.trend.append(a[t]+(a[t]-a[t-2])*alpha)
        self.mix.append(a[t].new_tensor(0.)+weight)
        err=None if t<2+H else (self.guarded[t-H-2]-a[t]).double().square().mean()
        return dict(time=t,for_time=t+H,forecast=self.guarded[-1][0].clone(),matured_mse=err,
                    raw=item['forecast'],weight=self.mix[-1].clone(),seen=self.shrink.n)

    @torch.no_grad()
    def end(self):
        raw=super().end()
        truth=torch.cat(self.targets[2+H:])
        def loss(xx):
            return float((torch.cat(xx[:-H])-truth).double().square().mean())
        return dict(entries=raw['entries'],windows=raw['windows'],ids=raw['ids'],
                    mse=dict(raw=raw['mse'],hold=raw['hold'],guarded=loss(self.guarded),
                             trend=loss(self.trend)),
                    mean_trust=float(torch.stack(self.mix[:-H]).mean()))
