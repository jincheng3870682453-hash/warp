"""Episode-wise A -> B trial and fixed, disjoint evaluation of h8 forecast errors."""
import argparse
import copy
import json
from pathlib import Path
import platform

import torch
import numpy as np

from research.jepa_turn_h8.candidate import load_wide, SHA as WEIGHTS
from . import data
from .loop import H, CONTROLS, GRID, Learner, contexts, mse, predict, reveal, route

HERE = data.HERE
ROOT = HERE.parents[1]
SPLIT = {'cups_open':30, 'coffee':12}
STAGES = ('A','AB','B')
SEEDS = (0,1,2)
INPUTS = ['mjepa/core.py', 'research/jepa_turn_h8/candidate.py',
          *[f'results/solve_v2/wide_s{i}.pt' for i in SEEDS]]
LOCKED = ['loop.py','data.py','experiment.py','score.py','sources.json','cups_open.npz','coffee.npz']


def digest(p):
    return data.SHA(p.read_bytes())


def snapshot():
    files = [ROOT/p for p in INPUTS] + [HERE/p for p in LOCKED]
    return {str(p.relative_to(ROOT).as_posix()):digest(p) for p in files}


def protocol():
    return dict(source_sha256=snapshot(), models=list(WEIGHTS), horizon=H,
                train_stop_exclusive=SPLIT, seed_ids=list(SEEDS), grid=list(GRID),
                split='whole episodes, zero-based; use only training rounds to select penalty',
                endpoint='MSE in frozen target encoder vs target(t+8), first average seeds per episode',
                control='teacher persistence; matched current-only; wrong-time residual; original model',
                primary='trained A on new A and trained AB on new B vs hold; both must improve',
                secondary='A -> B transfer, AB -> A retention, B-only and prefix recognition',
                temporal='past-only student keys; delayed update at end, no update in evaluation',
                intervals='10000 paired episode bootstrap resamples with replacement; exploratory, not splits')


def put(path, obj):
    raw = (json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)+'\n').encode()
    data.write_once(path,raw)
    if json.loads(path.read_text('utf-8')) != obj:
        raise ValueError('readback mismatch')
    print(path.name, len(raw), digest(path),flush=True)


def get_archive(seed):
    path = HERE/f'heads_s{seed}.npz'
    meta = json.loads((HERE/'training.json').read_text('utf-8'))[str(seed)]
    if digest(path) != meta['sha256']:
        raise RuntimeError('head digest mismatch')
    with np.load(path, allow_pickle=False) as z:
        return {k:z[k] for k in z.files}


def batches(arr, task, device, train):
    bound = SPLIT[task]
    for i in (range(bound) if train else range(bound,len(arr))):
        yield i, torch.as_tensor(arr[i], device=device, dtype=torch.float32)[:,None]/255.


def velocity(w, prefix):
    past = torch.cat([w.target_encode(block) for block in prefix.split(128)])
    return past[2:],past[2:]-past[:-2]


def profile(base, group, before, x, task, episode, motion):
    # All forecasts, including controls, exist before reveal(). No teacher in prediction.
    obs = contexts(base,x[:-H])
    pred = {'original':predict(obs[0],base.S0[3])}
    for stage, learners in group.items():
        for kind, learner in learners.items():
            pred[f'{stage}_{kind}'] = learner.forecast(obs)
    ctx = obs[0]
    pred['native_memory'] = predict(ctx,base.S0[3]) + before.mem_key(ctx.key) @ before.Fmem.T
    cur,delta = velocity(base,x[:-H])
    for stage, pair in motion.items():
        pred[stage+'_velocity'] = cur + delta * (pair[0]/max(pair[1],1e-12))
    current, future = reveal(base,x)
    for pair in motion.values():
        pair[0] += float(((future-cur)*delta).double().sum())
        pair[1] += float(delta.double().square().sum())
    pred['hold'] = current
    errs = {name:float(mse(v,future)) for name,v in pred.items()}
    for learners in group.values():
        for learner in learners.values():
            learner.complete(current, future)
    # Native Write is a secondary control; do not contaminate the reference model.
    before.write(ctx.key,future,h=3,now=ctx.now)
    return dict(task=task,episode=episode,n=len(future),mse=errs),ctx.signature.clone()


def freeze(learners, stage, out, summary):
    for mode,l in learners.items():
        key = stage+'_'+mode
        out[key] = l.head.detach().cpu().numpy().copy()
        summary[key] = dict(episodes=l.rounds,n=l.n,alpha=GRID[l.selected],
                            cumulative=l.losses.tolist())


@torch.no_grad()
def fit(w, arrays):
    combined = {m:Learner(w.S0[3],m) for m in CONTROLS}
    native = copy.deepcopy(w)
    motion = {'AB':[0.,0.]}
    logs, heads, details, signatures = [], {}, {}, []
    for t,task in enumerate(SPLIT):
        group = {'AB':combined}
        if t:
            group['B'] = {m:Learner(w.S0[3],m) for m in CONTROLS}
            motion['B'] = [0.,0.]
        prefixes = []
        for i,x in batches(arrays[task],task,w.S0.device,True):
            r, sig = profile(w,group,native,x,task,i,motion)
            prefixes.append(sig)
            logs.append(r)
        stage = 'AB' if t else 'A'
        freeze(combined,stage,heads,details)
        heads[stage+'_native'] = native.Fmem.cpu().numpy().copy()
        for name,pair in motion.items():
            label = 'A' if not t else name
            heads[label+'_velocity'] = np.array(pair[0]/max(pair[1],1e-12),dtype=np.float32)
        signatures.append(torch.stack(prefixes).mean(0))
        if t:
            freeze(group['B'],'B',heads,details)
    heads['centroids'] = torch.stack(signatures).cpu().numpy()
    return heads, details, logs


@torch.no_grad()
def assess(w, arrays, seed):
    tensors = {k:torch.from_numpy(v).to(w.S0.device) for k,v in get_archive(seed).items()}
    rows = []
    for task in SPLIT:
        for i,x in batches(arrays[task],task,w.S0.device,False):
            inputs = contexts(w,x[:-H])
            ctx = inputs[0]
            p = {'original':predict(ctx,w.S0[3])}
            cur,delta = velocity(w,x[:-H])
            for stage in STAGES:
                p[stage+'_velocity'] = cur + delta*tensors[stage+'_velocity']
                for kind in CONTROLS:
                    k = stage+'_'+kind
                    p[k] = predict(inputs[int(kind=='still')], tensors[k])
            for stage in ('A','AB'):
                k = stage+'_native'
                p[k] = p['original'] + w.mem_key(ctx.key) @ tensors[k].T
            pick = ('A','B')[route(ctx.signature,tensors['centroids'])]
            p['auto'] = p[pick+'_feedback']
            now,future = reveal(w,x)
            p['hold'] = now
            err = {k:float(mse(v,future)) for k,v in p.items()}
            if not all(np.isfinite(v) and v>=0 for v in err.values()):
                raise RuntimeError('bad score')
            rows.append(dict(seed=seed,task=task,episode=i,n=len(now),pick=pick,mse=err))
    return rows


def run(action,device):
    torch.manual_seed(20261230)
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    spec = protocol()
    lock = HERE/'protocol.json'
    if action == 'lock':
        put(lock,spec)
        return
    if spec != json.loads(lock.read_text('utf-8')):
        raise ValueError('changed protocol or input')
    arrays = {task:data.read(task) for task in SPLIT}
    print(platform.python_version(),torch.__version__,np.__version__,device,
          torch.cuda.get_device_name() if device=='cuda' else 'cpu',flush=True)
    info, rows = {}, []
    if action=='check':
        stored = json.loads((HERE/'episodes.json').read_text('utf-8'))
    for seed in SEEDS:
        w = load_wide(seed,device)
        if action == 'fit':
            path = HERE/f'heads_s{seed}.npz'
            if path.exists():
                raise FileExistsError('kept previous head: '+str(path))
            heads, detail, logs = fit(w,arrays)
            with path.open('xb') as f:
                np.savez_compressed(f,**heads)
            with np.load(path,allow_pickle=False) as r:
                for k,v in heads.items():
                    np.testing.assert_array_equal(v,r[k])
            info[str(seed)] = dict(sha256=digest(path),summary=detail,training=logs)
            print(path.name, path.stat().st_size, digest(path), detail['AB_feedback'],flush=True)
        elif action in ('evaluate','check'):
            rows.extend(assess(w,arrays,seed))
            print('scored',seed,len(rows),flush=True)
    if action == 'fit':
        put(HERE/'training.json',info)
    elif action == 'evaluate':
        put(HERE/'episodes.json',rows)
    else:
        if len(rows) != len(stored):
            raise ValueError('row count mismatch')
        largest = 0.
        for old,new in zip(stored,rows):
            left,right = old.pop('mse'), new.pop('mse')
            if old!=new or set(left)!=set(right):
                raise ValueError('changed evaluation membership')
            for k in left:
                np.testing.assert_allclose(left[k],right[k],rtol=1e-4,atol=1e-10)
                largest = max(largest,abs(left[k]-right[k]))
        print('independent replay passed, max absolute MSE difference:',largest)
    if spec!=protocol():
        raise RuntimeError('source changed during run')


if __name__=='__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('action',choices=['lock','fit','evaluate','check'])
    ap.add_argument('--device', choices=['cpu','cuda'],default='cuda' if torch.cuda.is_available() else 'cpu')
    args = ap.parse_args()
    run(args.action,args.device)
