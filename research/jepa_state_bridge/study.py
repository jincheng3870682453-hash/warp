"""Lock before training, fit three adapters on unpaired trajectories, evaluate once per source."""
import io
import json
from pathlib import Path
import sys

import numpy as np
import torch
from mjepa.core import WideMJEPA

from .audit import HERE,ROOT,SOURCES,pin,sha
from .worlds import scenes,xy,codes
from .bridge import Bridge,ridge

DEVICE='cuda' if torch.cuda.is_available() else 'cpu'
N=1024
TRAIN=8192
STATIC=8192
EPOCHS=32
BATCH=512
SPLITS={'static':393100,'train_carry':393101,'train_blind':393102,
        'carry':393111,'blind':393112,'long':393113,'reverse':393114}
FILES=['bridge.py','worlds.py','study.py','experiment.py','scores.py']
LOCK=HERE/'lock.json'


def setup():
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    print('python',sys.version.split()[0],'torch',torch.__version__,'numpy',np.__version__,
          'device',torch.cuda.get_device_name() if DEVICE=='cuda' else 'cpu',flush=True)


def save(name,data):
    pin(HERE/name,(json.dumps(data,indent=2,allow_nan=False,ensure_ascii=False)+'\n').encode())


def protocol():
    return dict(sources={p.relative_to(ROOT).as_posix():sha(p) for p in SOURCES},
                code={p:sha(HERE/p) for p in FILES},seeds=SPLITS,
                design='No gradients to WideMJEPA. Static student-to-teacher ridge; XY probe only for scoring. Three frozen checkpoints, common worlds. No pair training.',
                fit=dict(unpaired_per_kind=TRAIN,static=STATIC,epochs=EPOCHS,batch_per_kind=BATCH,
                         objective='mean of two teacher MSE / teacher variance; carrier k1..4, blind k1..7'),
                primary=dict(n_pairs=N,task='carry: three nonblank identical moving frames, h=4; intervene at t0 on memory only',
                    success='All original last-three and clear outputs tied, swapped predictions exchange exactly. For keep: 95% pair-bootstrap lower bounds > 0.60 match, > 0.50 individual choice and > 0% relative MSE gain vs clear; each seed match >0.60.',
                    note='Swap complement and reset ties are structural checks, not independent evidence.'),
                dynamics=dict(n_pairs=N,task='blind: same last visible position, blackout 3 steps then predict 1. Intervene before gap.',
                    success='keep match lower >.60 and relative MSE gains lower >0 vs clear and vs skipping the 3 silent ticks; each seed must beat skip in MSE.'),
                secondary='long = five carrier frames; blind k7 and k11; velocity reversal after last sight: same k7 target with 0, 1 or 2 new frames; static and naive extrapolation; latest-visible direct Wide; native advance diagnostic.',
                inference='paired 10000 draws over worlds, average three seeds first, common indices per comparison; two-sided percentile 95%, not multiplicity-adjusted. No claim of seed-population CI.',
                frozen_before='adapter training and paired testing')


def check():
    if json.loads(LOCK.read_text('utf-8'))!=protocol():
        raise RuntimeError('lock mismatch')


def wide(i,device=DEVICE):
    if i not in (0,1,2):
        raise ValueError(i)
    model=WideMJEPA.load(SOURCES[i+2],device)
    if not model.residual or model.Fmem.count_nonzero():
        raise RuntimeError('unexpected source')
    return model.requires_grad_(False).eval()


def load(i,device=DEVICE):
    check()
    file=HERE/f'bridge_s{i}.pt'
    digest=json.loads((HERE/f'fit_s{i}.json').read_bytes())['adapter_sha256']
    if sha(file)!=digest:
        raise RuntimeError('adapter mismatch')
    obj=torch.load(file,map_location=device,weights_only=True)
    if obj['source']!=sha(SOURCES[i+2]) or obj['lock']!=sha(LOCK):
        raise RuntimeError('provenance mismatch')
    b=Bridge().to(device)
    b.load_state_dict(obj['params'])
    return wide(i,device),b.eval().requires_grad_(False),obj['probe']


def train(i):
    check()
    if (HERE/f'bridge_s{i}.pt').exists():
        raise FileExistsError('adapter is sealed')
    torch.manual_seed(9070+i)
    m=wide(i)
    b=Bridge().to(DEVICE)
    pos=np.random.default_rng(SPLITS['static']).uniform(6,58,(STATIC,3,2)).astype('f')
    student,teacher=codes(m,pos),codes(m,pos,True)
    a,c,w=ridge(student,teacher)
    b.origin.copy_(a)
    b.target_origin.copy_(c)
    b.to_target.copy_(w)
    probe=ridge(teacher,xy(pos).to(DEVICE))
    scale=teacher.var(0).mean()
    sets=[]
    for kind,k in [('carry',4),('blind',7)]:
        scene=scenes(SPLITS['train_'+kind],TRAIN,kind,False,steps=k)
        sets.append((codes(m,scene.past),codes(m,scene.future,True)))
    opt=torch.optim.AdamW(b.parameters(),lr=.0015,weight_decay=.001,foreach=False)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,EPOCHS,eta_min=.00008)
    losses=[]
    for epoch in range(EPOCHS):
        perms=[torch.randperm(TRAIN,device=DEVICE) for _ in sets]
        rows=[]
        for j in range(0,TRAIN,BATCH):
            opt.zero_grad(set_to_none=True)
            err=[]
            for (past,y),idx in zip(sets,perms):
                ix=idx[j:j+BATCH]
                pred=b(past[ix],y.shape[1])
                err.append((pred-y[ix]).square().mean()/scale)
            loss=torch.stack(err).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(b.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            rows.append(torch.stack(err).detach())
        sched.step()
        losses.append(torch.stack(rows).mean(0).tolist())
    assert not any(p.grad is not None for p in m.parameters())
    file=HERE/f'bridge_s{i}.pt'
    data=dict(params={k:v.detach().cpu() for k,v in b.state_dict().items()},
              probe=tuple(v.cpu() for v in probe),source=sha(SOURCES[i+2]),lock=sha(LOCK))
    buf=io.BytesIO()
    torch.save(data,buf)
    pin(file,buf.getvalue())
    save(f'fit_s{i}.json',dict(index=i,source=data['source'],lock=data['lock'],adapter_sha256=sha(file),
             seed=9070+i,trainable=sum(p.numel() for p in b.parameters()),
             columns=['carry_scaled_loss','blind_scaled_loss'],losses=losses,
             retention_mean=b.retention.sigmoid().mean().item()))
    _,reloaded,_=load(i)
    assert torch.equal(b(sets[0][0][:8],4),reloaded(sets[0][0][:8],4))
    print('fit',i,losses[0],losses[-1],'readback identical',flush=True)


def main(task,*args):
    setup()
    if task=='lock':
        save(LOCK.name,protocol())
        check()
    elif task=='train':
        for i in (map(int,args) if args else range(3)):
            train(i)
    elif task=='eval':
        from .experiment import evaluate
        check()
        for i in (map(int,args) if args else range(3)):
            evaluate(i)
    elif task=='score':
        from .scores import summarize
        check()
        summarize()
    else:
        raise ValueError(task)


if __name__=='__main__':
    main(*sys.argv[1:])
