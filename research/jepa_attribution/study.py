"""One write-once training run, fixed validation and paired holdouts."""
import io
import sys
import json
import numpy as np
import torch
from .audit import HERE,ROOT,SOURCES,sha,pin
from .model import ErrorNet,examples,H
from .vision import Sensor
from .worlds import make
from .baselines import select,GRID

D='cuda' if torch.cuda.is_available() else 'cpu'
N=1024
TRAIN=6144
VAL=512
EPOCHS=34
BATCH=2048
SEEDS={'train':468203,'dev':468211,'test':468219,'shift':468222}
FILES=['study.py','worlds.py','vision.py','model.py','baselines.py','evaluate.py','analysis.py']
LOCK=HERE/'lock.json'


def setup():
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    print(sys.version.split()[0],torch.__version__,np.__version__,D,flush=True)


def save(name,data):
    pin(HERE/name,(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False)+'\n').encode())


def npz(name,fields):
    buf=io.BytesIO()
    np.savez_compressed(buf,**fields)
    pin(HERE/name,buf.getvalue())


def get(name):
    return json.loads((HERE/name).read_bytes())


def protocol():
    return dict(parent={p.relative_to(ROOT).as_posix():sha(p) for p in SOURCES},
        code={n:sha(HERE/n) for n in FILES},seeds=SEEDS,
        design='Frozen WideMJEPA stem + static pseudo-centroid projection. Only observed frame codes and past residuals; fixed window 36. No event ID, time, truth, cause, action or clean label. No gradient on test. Rolling dictionary not weight consolidation.',
        family='One disk. Velocity rotates by a local random field angle. A stable B one displaced image C one velocity impulse D switch E switch back F independent new field. Same BCD shock. E/F share entire prefix until second switch.',
        train=dict(n=TRAIN,dev=VAL,epochs=EPOCHS,batch=BATCH,grid=GRID,horizon=H,
                   loss='3 observed future displacements minus analytic prior; robust prediction only. 20% drop old episodic feature. Equal-width no-error net for comparison.'),
        evaluation=dict(n_bases_per_split=N,splits=['test','shift'],seeds=[0,1,2],aggregation='average models inside base first, then paired 10000-base bootstrap. Percentile 95%. Same latent and inference space ceiling for learned and classical controls.',
            arm_score='per-axis MSE in pixels vs clean true positions for next 1:3; forecast only after input, t=8..42. Equally weight ABCDEF. Stable A; B,C,D t=j+1..j+6; E,F t=k..k+5.',
            identification='minimum forecast distance to three clean B/C/D continuations, tie split. At j and j+1, balanced means; behavior not a cause label.',
            delay='ticks until 3 consecutive forecasts with RMSE<.50 px per-axis; search offsets 0..7 or 8 censored. D first vs E return, E vs its own erased dictionary.'),
        gates=dict(all_required_on_both_splits=True,
            onset='exact same BCD input and prediction before and through j, macro 1/3; j+1 95% lower macro >.70',
            stable='A MSE no more than 10% worse than no-error net by point estimate; B,C mean MSE each lower than frozen prior',
            adapt='D offsets 3..6 MSE gain vs frozen lower >0 and versus forever keeping pre-change rule lower >0',
            recovery='E delay savings vs first transition in D and vs dictionary erased both lower >0; F point MSE penalty vs erased <=5%',
            overall='MSE lower-bound improvement >0 against fixed forgetting, threshold, local curve fit, robust switch, matched direct recent net, and same net with erased memory; intersection required. Descriptive other comparisons, no extra confirmatory claims.'),
        limitations='Not unrestricted cause discovery. Turn-angle, jitter, velocity and size shift is not a different physical family. E stores short-lived episodes not permanent knowledge.')


def check():
    if get('lock.json')!=protocol():
        raise RuntimeError('source hash, configuration or artifact binding changed')


def model_path(i):
    return HERE/f'error_s{i}.pt'


def load(i,device=D):
    check()
    p=model_path(i)
    meta=get(f'train_s{i}.json')
    if sha(p)!=meta['checkpoint']:
        raise RuntimeError('checkpoint checksum')
    a=torch.load(p,map_location=device,weights_only=True)
    if a['base']!=sha(SOURCES[2+i]) or a['lock']!=sha(LOCK):
        raise RuntimeError('parent mismatch')
    sense=Sensor(i,device)
    sense.read.copy_(a['sensor'])
    models=[]
    for plain,name in [(False,'agent'),(True,'plain')]:
        net=ErrorNet(plain=plain).to(device)
        net.load_state_dict(a[name])
        models.append(net.requires_grad_(False).eval())
    return sense,*models,meta['settings']


def optimize(x,val,plain,seed):
    torch.manual_seed(seed)
    m=ErrorNet(plain).to(D)
    opt=torch.optim.AdamW(m.parameters(),lr=.003,weight_decay=.0005,foreach=False)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,EPOCHS,eta_min=.00016)
    z,y=examples(x)
    vz,vy=examples(val)
    record=[]
    for ep in range(EPOCHS):
        idx=torch.randperm(len(y),device=D)
        for ix in idx.split(BATCH):
            batch=z[ix]
            mask=(torch.rand((len(ix),1),device=D)>.20).float()
            batch[:,-3:]*=mask
            pred=m.local(batch)
            error=(pred-y[ix]).square()
            loss=(error+.04).sqrt().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
            opt.step()
        sched.step()
        with torch.no_grad():
            record.append((m.local(vz)-vy).square().mean().item())
    return {k:v.detach().cpu() for k,v in m.state_dict().items()},record


def train(i):
    check()
    assert i in range(3)
    torch.manual_seed(5171+i)
    sensor=Sensor(i,D).fit()
    x=sensor.stream(make(SEEDS['train'],TRAIN,train=True))[0]
    val=sensor.stream(make(SEEDS['dev'],VAL,train=True))[0]
    ckpt=dict(base=sha(SOURCES[2+i]),lock=sha(LOCK),sensor=sensor.read.cpu())
    losses={}
    for plain,name in [(False,'agent'),(True,'plain')]:
        ckpt[name],losses[name]=optimize(x,val,plain,920300+i)
        print(i,name,'validation',losses[name][0],losses[name][-1],flush=True)
    assert all(p.grad is None for p in sensor.m.parameters())
    buf=io.BytesIO()
    torch.save(ckpt,buf)
    pin(model_path(i),buf.getvalue())
    save(f'train_s{i}.json',dict(source=ckpt['base'],checkpoint=sha(model_path(i)),loss=losses,
            settings=select(val),trainable=sum(v.numel() for v in ckpt['agent'].values())))
    s,a,b,_=load(i)
    assert torch.equal(s.read,sensor.read)
    assert torch.isfinite(a(val[:8])).all() and torch.isfinite(b(val[:8])).all()


if __name__=='__main__':
    setup()
    if sys.argv[1:]==['lock']:
        save('lock.json',protocol())
        check()
    elif sys.argv[1]=='train':
        for i in (map(int,sys.argv[2:]) if sys.argv[2:] else range(3)):
            train(i)
    else:
        raise ValueError('lock or train')
