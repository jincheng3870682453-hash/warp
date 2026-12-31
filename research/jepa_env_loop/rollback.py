"""Restore source bytes onto a disposable copy of the adjusted checkpoint; never write live files."""
import argparse
import json
import shutil
import tempfile
from pathlib import Path
import torch
from .checkpoint import HERE,BASE,DEST,WEIGHTS,WideMJEPA,digest,verify
from .experiment import put


def restore(keep=False):
    meta=json.loads((HERE/'checkpoint_diff.json').read_text('utf-8'))
    if meta!=verify() or digest(BASE)!=WEIGHTS[0]:
        raise ValueError('expected verified input and candidate')
    with tempfile.TemporaryDirectory(dir=HERE) as work:
        local=Path(work)/'wide_s0.pt'
        shutil.copyfile(DEST,local)
        initial=digest(local)
        if initial!=meta['copy_sha256'] or initial==digest(BASE):
            raise ValueError('must start from the adjusted copy')
        # This is an actual overwrite of the changed sandbox copy, not a re-serialization.
        shutil.copyfile(BASE,local)
        restored=digest(local)
        if restored!=digest(BASE) or local.read_bytes()!=BASE.read_bytes():
            raise IOError('restore failed')
        w=WideMJEPA.load(local)
        with torch.no_grad():
            z=w.encode(torch.zeros(3,1,64,64)).split(1)
            pred=w.predict_from_past(z)
            if not pred.isfinite().all() or list(pred.shape)!=[1,4,128]:
                raise ValueError('restored model failed')
        if keep:
            path=HERE/'restored_wide_s0.pt'
            with path.open('xb') as fd:
                fd.write(local.read_bytes())
            if digest(path)!=restored:
                raise ValueError('bad restored export')
            print(path,path.stat().st_size,digest(path))
        return dict(source_sha256=digest(BASE),adjusted_copy_before=initial,
                    restored_copy_after=restored,restored_bytes=local.stat().st_size,
                    sha_equal=True,byte_equal=True,forward_finite=True,source=str(BASE),
                    delivered_copy_intact=digest(DEST)==initial)


if __name__=='__main__':
    torch.set_num_threads(4)
    ap=argparse.ArgumentParser()
    ap.add_argument('--keep',action='store_true')
    rec=restore(ap.parse_args().keep)
    print(json.dumps(rec))
    put(HERE/'rollback_check.json',rec)
