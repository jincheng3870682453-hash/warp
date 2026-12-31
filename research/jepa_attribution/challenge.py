"""No reset: update one active angle and retain its predecessor from observed fit quality."""
import sys
import numpy as np
import torch
from . import study as s, trial as t, limits as lm, analysis as a
from .model import polar, roll, H, future
from .anchor import estimate, retrieve, WARM
from .audit import HERE,sha
from .evaluate import gather,delay
from .worlds import make,Bundle,vec

SEEDS = dict(test=1870103,shift=1870133)
N = 512
LOCK = HERE/'bank_lock.json'
COLS = ['matched_delay','swapped_delay','blank_delay','first_delay',
        'matched_mse','swapped_mse','blank_mse','first_mse','written','angle_within_0.08']
SWITCH = ['initialized','stable','outlier','impulse','switch','correct_switch']


def protocol():
    return dict(parent=sha(t.LOCK),before=sha(HERE/'independent.json'),code=sha(HERE/'challenge.py'),
        seeds=SEEDS,n=N,controls='seeds+500 for A/B/C/D, seeds+100 for prefix rotations',
        hypothesis='Can causal confirmed fits replace the fixed start slot? Warm-up is unrelated, continuous and unannounced. No extra training or reset between fields.',
        rule='9-frame LS. Two adjacent good fits (RMS <=.27, angle difference <=.06); commit if difference >.18; refine only within .08. Keep predecessor. Same retrieval as trial.',
        primary='For both splits, 12..17 AND 40 gap: lower bound of paired delay and MSE savings vs swapped history, erased, and first-only >0. Same two-future averaging then three models then 10000 bootstrap worlds.',
        events='Other fresh A-D streams: active before shock >=80%; any commit of a replacement in j..j+11 <5% on each A/B/C and >=90% on D, by point. Also report D replacement and final angle within .08. No true label sent to code.',
        caveat='Overlap is not independent evidence. Motion family known. Two slots store slopes, not semantic causes or a growing library. Long gap is 40 ticks.')


def check():
    t.check()
    assert s.get(LOCK.name)==protocol()


def angles(x):
    # Parallel, causal LS profile of every 9-frame window. Normalized complex correlations.
    n,w = x.shape[:2]
    grid = torch.linspace(-1.4,1.4,561,device=x.device)
    k = polar(grid[:,None]*torch.arange(WARM,device=x.device)).cumsum(1)
    k = k-k.mean(1,keepdim=True)
    k = k/k.square().sum((1,2),keepdim=True).sqrt()
    u = roll(x,WARM)
    u = (u-u.mean(2,keepdim=True)).flatten(2)
    v = torch.stack((-k[...,1],k[...,0]),-1)
    energy = (u@k.flatten(1).T).square()+(u@v.flatten(1).T).square()
    fit,ix = energy.max(-1)
    rms = ((u.square().sum(2)-fit).clamp_min(0)/(2*WARM-4)).sqrt()
    good = (torch.arange(w,device=x.device)>=WARM-1)&(rms<=.27)
    return grid[ix],good


def memory(x):
    q,ok = angles(x)
    cur = x.new_zeros(x.size(0))
    prev = cur.clone()
    active = torch.zeros_like(cur,dtype=torch.bool)
    occupied = active.clone()
    rows = []
    for i in range(x.size(1)):
        candidate = (q[:,i]+q[:,max(0,i-1)])*.5
        accept = ok[:,i]&ok[:,max(0,i-1)]&((q[:,i]-candidate).abs()<=.03)
        distance = (candidate-cur).abs()
        write = accept&active&(distance>.18)
        prev = torch.where(write,cur,prev)
        occupied = occupied|write
        update = torch.where(active&(distance<=.08),cur*.75+candidate*.25,cur)
        cur = torch.where(accept,torch.where(write|~active,candidate,update),cur)
        active = active|accept
        rows.append(torch.stack((prev,occupied.float(),cur,active.float(),write.float()),1))
    return torch.stack(rows,1)


def prelude(b,seed,shift):
    # Continue backwards in an unrelated field, without a spatial cut, reset or event input.
    rng = np.random.default_rng(seed)
    n = len(b.j)
    length = int(rng.integers(11,26))
    field = make(seed+1000,n,shift).theta[:,1]
    a,c = b.theta[:,0],b.theta[:,2]
    theta = np.stack([a,c,c,a])
    z = b.true[...,0].astype('d')+1j*b.true[...,1]
    pos = z[:,:,0]
    vel = (z[:,:,1]-pos)*np.exp(-1j*theta)
    lead = []
    for h in range(length):
        pos = pos-vel
        lead.append(pos)
        turn = theta if h==0 else field[None]
        vel = vel*np.exp(-1j*(turn+rng.normal(0,.009 if shift else .002,n)))
    clean = np.stack(lead[::-1],2)
    noise = rng.uniform(*((.12,.21) if shift else (.07,.17)),(n,1))*(
            rng.normal(size=(n,length))+1j*rng.normal(size=(n,length)))
    obs = np.concatenate([vec(clean+noise[None]),b.visible],2)
    assert obs.min()>3.5 and obs.max()<60
    return Bundle(obs,np.concatenate([vec(clean),b.true],2),b.j+length,b.k+length,b.theta,b.style,b.speed)


def events(b,sensor):
    x = sensor.stream(b).flatten(0,1)
    r = memory(x)
    j = torch.tensor(b.j,device=s.D).repeat(6)
    initialized = gather(r,j-1)[:,0,3].view(6,-1)[0]
    w = gather(r,j,12).unflatten(0,(6,len(b.j)))
    writes = w[:4,:,:,4].amax(2)
    good = (w[3,:,-1,2]-torch.tensor(b.theta[:,1],device=s.D)).abs()<.08
    return torch.stack([initialized,*writes,writes[3]*good],1).double().cpu().numpy()


def score(b,sensor,net):
    x = sensor.stream(b).flatten(0,1)
    n = len(b.j)
    k = torch.tensor(b.k,device=s.D).repeat(4)
    def pair(q):
        return q.unflatten(0,(2,2,n))
    # Establish a memory state at every tick before gathering the scoring windows.
    state = memory(x)
    slots = gather(state,k,10)
    windows = gather(roll(x,13),k,10).flatten(0,1)
    pairs = pair(windows.unflatten(0,(4*n,10)))
    assert torch.equal(pairs[:,0],pairs[:,1])
    off = net(windows,'erased')
    read = retrieve(windows,off,slots[:,:,0].flatten(),**t.CFG)[:,-1]
    empty = off[:,-1]
    read = torch.where(slots[:,:,1].flatten()[:,None,None].bool(),read,empty)
    original = retrieve(windows,off,estimate(x).repeat_interleave(10),**t.CFG)[:,-1]
    y = gather(future(torch.tensor(b.true,device=s.D).flatten(0,1)),k,10).double()
    def metrics(p):
        e = (p.unflatten(0,(4*n,10)).double()-y).square().mean((-1,-2))
        return pair(delay(e,torch.zeros_like(k))),pair(e[:,:6].mean(1))
    rows = []
    for u,v,w in zip(metrics(read),metrics(empty),metrics(original)):
        assert torch.equal(v[:,0],v[:,1])
        rows.extend([u[:,0],u[:,1],v[:,0],w[:,0]])
    valid = pair(slots[:,0,1])[:,0].double()
    q = pair(slots[:,0,0])[:,0]
    old = torch.tensor(b.theta[:,[0,2]].T,device=s.D)
    rows.extend([valid,valid*((q-old).abs()<.08)])
    return torch.stack(rows,2).mean(0).cpu().numpy()


def summary(rows,seed):
    ev = dict(zip(SWITCH,rows['events'].mean((0,1)).tolist()))
    event_pass = ev['initialized']>=.80 and max(ev[k] for k in SWITCH[1:4])<.05 and ev['switch']>=.9
    result = dict(events=ev,events_pass=event_pass)
    for tag in ('short','long'):
        z = dict(zip(COLS,rows[tag].mean(0).T))
        gains = {u+'_'+f:z[u+'_'+f]-z['matched_'+f]
                 for f in ['delay','mse'] for u in ['swapped','blank','first']}
        samples = a.bootstrap(np.stack(list(gains.values()),1),seed+(tag=='long'))
        ci = {k:a.ci(v) for k,v in zip(gains,samples.T)}
        result[tag] = dict(metrics={k:float(v.mean()) for k,v in z.items()},gain=ci,
                           passed=all(v[1]>0 for v in ci.values()))
    result['passed'] = event_pass and result['short']['passed'] and result['long']['passed']
    return result


@torch.no_grad()
def main(job):
    s.setup()
    t.check()
    if job=='lock':
        sensor,net = s.load(0)[:2]
        b = prelude(lm.paired(77012,128,True,True),77021,True)
        x = sensor.stream(b)[0]
        q = memory(x)
        assert torch.equal(q[:,:45],memory(x[:,:45]))
        assert not q[:,:9,3:].any()
        assert (q[:,8,0]==0).all()
        assert score(b,sensor,net).shape==(128,len(COLS))
        s.save(LOCK.name,protocol())
        check()
        return
    if job!='run':
        raise ValueError(job)
    check()
    models = [s.load(i)[:2] for i in range(3)]
    results,data = {},{}
    for label,seed in SEEDS.items():
        shift = label=='shift'
        base = make(seed+500,N,shift)
        rows = dict(events=np.stack([np.concatenate([events(base.subset(o,o+128),m[0])
                                    for o in range(0,N,128)]) for m in models]))
        for long,tag in enumerate(['short','long']):
            b = lm.paired(seed,N,shift,bool(long))
            parts = [prelude(b.subset(o,o+128),seed+100+o,shift) for o in range(0,N,128)]
            print(label,tag,'prelude lengths',[p.visible.shape[2]-69 for p in parts])
            rows[tag] = np.stack([np.concatenate([score(p,*m) for p in parts]) for m in models])
        data.update({label+'_'+k:v for k,v in rows.items()})
        results[label] = summary(rows,seed+700)
        print(label,results[label],flush=True)
    s.npz('bank.npz',data)
    s.save('bank.json',dict(lock=sha(LOCK),data=sha(HERE/'bank.npz'),fields=COLS,events=SWITCH,
            both_pass=all(v['passed'] for v in results.values()),by_split=results))


if __name__=='__main__':
    main(*sys.argv[1:])
