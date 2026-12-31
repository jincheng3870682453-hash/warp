"""Export a usable, standalone WideMJEPA copy and verify its exact changed tensor."""
import io
import json
import torch

from .experiment import HERE, ROOT, get_archive, digest, load_wide, WEIGHTS, put
from .loop import install
from .data import read, write_once
from mjepa.core import WideMJEPA

BASE=ROOT/'results/solve_v2/wide_s0.pt'
DEST=HERE/'wide_AB_s0.pt'


@torch.no_grad()
def verify():
    if digest(BASE)!=WEIGHTS[0]:
        raise ValueError('source hash')
    before=load_wide(0,'cpu')
    after=WideMJEPA.load(DEST)
    left,right=before.state_dict(),after.state_dict()
    if set(left)!=set(right):
        raise ValueError('state layout')
    for k,v in left.items():
        if k=='S0':
            continue
        if isinstance(v,torch.Tensor):
            torch.testing.assert_close(v,right[k],rtol=0,atol=0)
        elif right[k]!=v:
            raise ValueError(k)
    original=before.S0
    final=after.S0
    delta=final-original
    diff=[int(d.count_nonzero()) for d in delta]
    if diff[:3]!=[0,0,0] or not diff[3]:
        raise ValueError('not h8 only')
    torch.testing.assert_close(final[3],torch.from_numpy(get_archive(0)['AB_feedback']),rtol=0,atol=0)
    x=torch.from_numpy(read('coffee')[12,:3]).float()[:,None]/255.
    past=before.encode(x).split(1)
    a,b=before.predict_from_past(past),after.predict_from_past(past)
    if not (torch.equal(a[:,:3],b[:,:3]) and not torch.equal(a[:,3],b[:,3]) and b.isfinite().all()):
        raise ValueError('forward verification')
    return dict(source=str(BASE),source_sha256=digest(BASE),source_bytes=BASE.stat().st_size,
       copy=str(DEST),copy_sha256=digest(DEST),copy_bytes=DEST.stat().st_size,
       changed_tensor='S0[3]',counts_h1_h2_h4_h8=diff,delta_norm=float(delta.norm()),
       other_state_fields_equal=len(left)-1,forward_shape=list(b.shape),
       first_three_predictions_bit_identical=True,h8_changed=True)


def main():
    torch.set_num_threads(4)
    model=install(load_wide(0,'cpu'),torch.from_numpy(get_archive(0)['AB_feedback']))
    if not DEST.exists():
        buf=io.BytesIO()
        torch.save(dict(model=model.state_dict(),horizons=(1,2,4,8),mode='signed',
                        seed=0,parent_sha256=WEIGHTS[0]),buf)
        write_once(DEST,buf.getvalue())
    summary=verify()
    print(json.dumps(summary))
    put(HERE/'checkpoint_diff.json',summary)


if __name__=='__main__':
    main()
