"""Post-hoc: do the full 46-tick effects survive on the earlier trial's two holdouts?"""
import numpy as np
import torch
from . import trial as t, study as s, challenge as c, analysis as a
from .audit import sha,HERE
from .demo import Stream
from .independent import numpy_score
from .worlds import make


@torch.no_grad()
def run(b,sensor,net):
    stream = Stream(sensor,net)
    x = sensor.stream(b).flatten(0,1)
    states,p = [],[]
    for v in x.unbind(1):
        p.append(stream.code(v))
        states.append(stream.state)
    assert torch.equal(torch.stack(states,1),c.memory(x))
    return numpy_score(torch.stack(p,1),b)


def main():
    s.setup()
    c.check()
    rows,report = {},{}
    models = [s.load(i)[:2] for i in range(3)]
    for label,seed in t.SEEDS.items():
        b = make(seed,s.N,label=='shift')
        z = np.stack([np.concatenate([run(b.subset(o,o+128),*m)
                           for o in range(0,s.N,128)]) for m in models])
        rows[label] = z
        with np.load(HERE/('trial_'+label+'.npz'),allow_pickle=False) as data:
            columns = {}
            for f in ('overall','A','D_late','E','F','return_delay','fresh_delay'):
                j = c.t.ev.FIELDS.index(f)
                for name,m in [('bank',z),('erased',data['erased']),('anchor',data['agent'])]:
                    columns[(f,name)] = m[:,:,j].mean(0)
        samples = a.bootstrap(np.stack(list(columns.values()),1),seed+99)
        boot = dict(zip(columns,samples.T))
        gains = {}
        for (f,name),v in boot.items():
            if name!='bank':
                actor = boot[f,'bank']
                gains[f+'_vs_'+name] = a.ci(v-actor if 'delay' in f else 100*(1-actor/v))
        report[label] = dict(means=dict(zip(t.ev.FIELDS,z.mean((0,1)).tolist())),gains=gains)
        print(label,gains,flush=True)
    s.npz('extra.npz',rows)
    s.save('extra.json',dict(source=sha(HERE/'bank.json'),code=sha(HERE/'extra.py'),
           stream=sha(HERE/'demo.py'),data=sha(HERE/'extra.npz'),by_split=report))


if __name__=='__main__':
    main()
