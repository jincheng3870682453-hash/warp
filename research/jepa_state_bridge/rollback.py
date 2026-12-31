"""Byte-exact rollback/re-application of the isolated demonstration checkpoint only."""
import io
import json
import os
import sys
from pathlib import Path
import torch
from mjepa.core import WideMJEPA
from .audit import HERE,SOURCES,sha,pin
from .study import check,load,save
from .bridge import Bridge

BASE=SOURCES[2]
EXAMPLE=HERE/'example_s0.pt'
ADAPTER=HERE/'bridge_s0.pt'
RECEIPT=HERE/'example.json'


def payload():
    base=torch.load(BASE,weights_only=True,map_location='cpu')
    bridge=torch.load(ADAPTER,weights_only=True,map_location='cpu')
    if 'temporal_adapter' in base or bridge['source']!=sha(BASE):
        raise RuntimeError('unexpected base')
    base['temporal_adapter']=bridge['params']
    buf=io.BytesIO()
    torch.save(base,buf)
    return buf.getvalue()


def read_example():
    info=json.loads(RECEIPT.read_bytes())
    if EXAMPLE.is_symlink() or sha(EXAMPLE) not in [info['before'],info['after']]:
        raise RuntimeError('unrecognized demo copy')
    obj=torch.load(EXAMPLE,weights_only=True,map_location='cpu')
    base=WideMJEPA.load(EXAMPLE,'cpu').requires_grad_(False)
    if 'temporal_adapter' not in obj:
        return base,None
    b=Bridge().eval().requires_grad_(False)
    b.load_state_dict(obj['temporal_adapter'])
    return base,b


def switch(restore):
    check()
    rec=json.loads(RECEIPT.read_bytes())
    if (sha(BASE)!=rec['before'] or sha(ADAPTER)!=rec['adapter'] or EXAMPLE.is_symlink()
            or EXAMPLE.resolve().parent!=HERE or EXAMPLE.stat().st_nlink!=1):
        raise RuntimeError('source or destination mismatch')
    old,new=('after','before') if restore else ('before','after')
    if sha(EXAMPLE)!=rec[old]:
        raise RuntimeError('refuse to overwrite unknown/already switched file')
    raw=BASE.read_bytes() if restore else payload()
    temp=HERE/'example.pending'
    with temp.open('xb') as f:
        f.write(raw)
    if sha(temp)!=rec[new] or sha(EXAMPLE)!=rec[old]:
        raise RuntimeError('pre-commit mismatch')
    os.replace(temp,EXAMPLE)
    assert sha(EXAMPLE)==rec[new]
    m,b=read_example()
    assert (b is None)==restore
    print('RESTORE' if restore else 'REAPPLY',EXAMPLE,EXAMPLE.stat().st_size,sha(EXAMPLE))
    if restore:
        assert EXAMPLE.read_bytes()==BASE.read_bytes()
        print('byte-identical',sha(BASE)==sha(EXAMPLE),'source',sha(BASE),'restored',sha(EXAMPLE))
    return sha(EXAMPLE)


@torch.no_grad()
def test():
    torch.set_num_threads(3)
    m,b,_=load(0,'cpu')
    if not RECEIPT.exists():
        pin(EXAMPLE,payload())
        save('example.json',dict(before=sha(BASE),adapter=sha(ADAPTER),after=sha(EXAMPLE)))
    other,addon=read_example()
    assert addon is not None
    for x,y in ((m,other),(b,addon)):
        for k,v in x.state_dict().items():
            if isinstance(v,torch.Tensor):
                assert torch.equal(v,y.state_dict()[k])
            else:
                assert v==y.state_dict()[k]
    x=torch.rand(2,3,1,64,64,generator=torch.Generator().manual_seed(909))
    def run(net,head):
        z=net.encode(x.flatten(0,1)).view(2,3,-1)
        return net.predict_from_past(list(z.unbind(1))) if head is None else head(z,4)
    baseline=run(m,None)
    enhanced=run(other,addon)
    assert not torch.equal(baseline,enhanced)
    assert torch.equal(enhanced,run(m,b))
    original=sha(BASE)
    restored=switch(True)
    assert torch.equal(baseline,run(*read_example()))
    reapplied=switch(False)
    assert torch.equal(enhanced,run(*read_example()))
    save('rollback_check.json',dict(path=EXAMPLE.name,source_sha256=original,
         restored_sha256=restored,source_after=sha(BASE),reapplied_sha256=reapplied,
         base_tensor_check=True,original_forward_equal=True,augmented_forward_equal=True,
         restored_byte_identical=original==restored==sha(BASE)))


if __name__=='__main__':
    task=sys.argv[1:]
    if task==['test']:
        test()
    elif task in (['restore'],['reapply']):
        switch(task==['restore'])
    else:
        raise ValueError('test, restore or reapply')
