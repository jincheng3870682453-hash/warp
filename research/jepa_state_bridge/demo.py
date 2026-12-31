"""CPU demo: replay one actual pair through two separate streams, no pairing at inference."""
import json
import numpy as np
import torch
from .study import check,N,SPLITS
from .audit import HERE
from .bridge import Stream,State
from .worlds import scenes,render
from .rollback import read_example


def first_pair():
    sc=scenes(SPLITS['carry'],N,'carry',steps=4)
    ids=[0,N]
    images=[render(sc.past[ids,j]) for j in range(7)]
    assert all(torch.equal(x[0],x[1]) for x in images[-3:])
    assert not torch.equal(images[-4][0],images[-4][1])
    return images,sc.future[ids,3]


@torch.no_grad()
def run():
    torch.set_num_threads(3)
    check()
    model,bridge=read_example()
    frames,pos=first_pair()
    past=[model.encode(x[0:1]) for x in frames[-3:]]
    basemodel=model.predict_from_past(past)[:,2]
    print('pair #0, 7 frames, last three pixel-identical; h=4')
    if bridge is None:
        print('baseline restored; one common prediction:',tuple(basemodel.shape))
        return
    a,b=Stream(model,bridge),Stream(model,bridge)
    for x in frames:
        a.push(x[0:1])
        b.push(x[1:2])
    u,v=a.state,b.state
    assert torch.equal(u.z,v.z) and not torch.equal(u.memory,v.memory)
    predictions={}
    for name,r,s in [('keep',u.memory,v.memory),('clear',u.memory*0,v.memory*0),('swap',v.memory,u.memory)]:
        a.state=State(u.z,r)
        b.state=State(v.z,s)
        predictions[name]=torch.cat([a.predict(4),b.predict(4)])
    assert torch.equal(predictions['keep'].flip(0),predictions['swap'])
    assert torch.equal(predictions['clear'][0],predictions['clear'][1])
    target=model.target_encode(render(pos))
    with np.load(HERE/'rows_s0.npz',allow_pickle=False) as f:
        for name,p in predictions.items():
            np.testing.assert_allclose(p.numpy(),f['raw__carry4__'+name][[0,32]],atol=3e-5,rtol=3e-5)
            d=(p[:,None]-target[None]).square().mean(-1)
            print(name,'cost original / exchanged =',round(d.trace().item(),7),round(d.flip(0).trace().item(),7))
    groups=json.loads((HERE/'summary.json').read_bytes())['groups']
    for name in ('carry4','blind4','long4','reverse7'):
        print(name,', '.join(k+' %.2f%%'%(groups[name]['all'][k]['match']*100)
                         for k in ('keep','clear','swap')))


if __name__=='__main__':
    run()
