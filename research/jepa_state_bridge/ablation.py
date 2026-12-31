"""On new worlds, separate hardwired differencing from fitting and fixed-window history access."""
import io
import json
import sys
import torch
import numpy as np
from .audit import HERE,pin,sha
from .study import setup,save,load,check,SPLITS,TRAIN
from .worlds import scenes,check_pair,paired_codes,codes
from .bridge import Bridge,ridge

SPLIT={'carry':671550,'blind':671551}
N=1024
P=HERE/'ablation_lock.json'


def lock():
    return dict(new_pairs=N,seeds=SPLIT,fit_seeds=[SPLITS['train_'+k] for k in SPLIT],
                method='All compare k4 from last observation. Unfit uses initialized state transitions with same calibrated static readout. Direct ridge sees full concatenated history from same unpaired training sequences, fits k4 only.',
                reconstruction='Analytically expand shared linear transitions for each particular history length. No paired data for any fit.',
                code=sha(HERE/'ablation.py'),parent=sha(HERE/'summary.json'),
                adapters=[sha(HERE/f'bridge_s{i}.pt') for i in range(3)],
                outcome='descriptive comparisons; report pair match, single choice, paired MSE gains with 10000 bootstrap resamples; checkpoints averaged within pair')


def unfolded(b,z,n):
    """Compute the exact same fixed-window function without any persistent hidden state."""
    d=b.project.size(0)
    I=torch.eye(d,device=z.device,dtype=torch.double)
    step=torch.cat([torch.cat([I+b.centering.double(),torch.zeros_like(I)],1),
                    torch.cat([b.project.double(),b.transition.double()],1)],0)
    ar=torch.linalg.matrix_power(step,n)
    R=b.retention.sigmoid().double()
    z=z.double()
    delta=z[:,1:]-z[:,:-1]
    lag=torch.arange(delta.size(1)-1,-1,-1,device=z.device)
    filtered=(delta*R.pow(lag[:,None])).sum(1)
    flat=torch.cat([z[:,-1]-b.origin,filtered],1)
    return flat@ar[:,:d]@b.to_target.double()+b.target_origin


def measure(y,p):
    n=len(y)//2
    a=(p.double()-y.double()).square().mean(1).view(2,n)
    b=(p.double()-y.roll(n,0).double()).square().mean(1).view(2,n)
    return torch.stack([.5+.5*(b.sum(0)-a.sum(0)).sign(),.5+.5*(b-a).sign().mean(0),a.mean(0)],1).cpu().numpy()


@torch.no_grad()
def run():
    check()
    assert lock()==json.loads(P.read_bytes())
    results={}
    raw={}
    for kind,seed in SPLIT.items():
        test=scenes(seed,N,kind,True,steps=4)
        assert check_pair(test)==N
        train=scenes(SPLITS['train_'+kind],TRAIN,kind,False,steps=4)
        errs=[]
        parts=[]
        for i in range(3):
            m,b,_=load(i)
            x=codes(m,train.past).flatten(1)
            t=codes(m,train.future[:,3],True)
            a,c,w=ridge(x,t)
            init=Bridge().to(b.origin.device).eval()
            for key,buf in b.named_buffers():
                getattr(init,key).copy_(buf)
            z=paired_codes(m,test.past)
            pred=b(z,4)[:,-1]
            untrained=init(z,4)[:,-1]
            one_shot=(z.flatten(1).double()-a)@w+c
            equivalent=unfolded(b,z,4)
            errs.append((equivalent-pred.double()).abs().max().item())
            assert errs[-1]<3.e-5
            y=paired_codes(m,test.future[:,3],True)
            parts.append(np.stack([measure(y,p) for p in (pred,untrained,one_shot)]))
        raw[kind]=np.stack(parts)
        av=raw[kind].mean(0)
        values=av.mean(1)
        rng=np.random.default_rng(776111)
        boot=[]
        for _ in range(100):
            out=av[:,:,2][:,rng.integers(N,size=(100,N))].mean(2)
            boot.append(100*(1-out[0]/out[1:]))
        bounds=np.quantile(np.concatenate(boot,1),[.025,.975],axis=1).T
        diffs=np.column_stack([100*(1-values[0,2]/values[1:,2]),bounds])
        print(kind,'[trained,unfit,full ridge]',values,'gain vs unfit/ridge',diffs,'unfolded max',max(errs))
        results[kind]=dict(trained=values[0].tolist(),unfit=values[1].tolist(),full_ridge=values[2].tolist(),
                   gain_vs_unfit_pct=diffs[0].tolist(),gain_vs_full_ridge_pct=diffs[1].tolist(),unfolded_max_err=errs)
    f=io.BytesIO()
    np.savez_compressed(f,**raw)
    pin(HERE/'ablation_rows.npz',f.getvalue())
    save('ablation.json',dict(lock=sha(P),rows=sha(HERE/'ablation_rows.npz'),columns=['match','choice','mse'],results=results))


if __name__=='__main__':
    setup()
    if sys.argv[1:]==['lock']:
        save(P.name,lock())
    elif sys.argv[1:]==['run']:
        run()
    else:
        raise ValueError('lock or run')
