"""Two additional disjoint public domains for a prospective unlabeled replication."""
import argparse
import json
import numpy as np
from . import data
from .experiment import put

EXTRA = {
    'screw_driver': ('51448b4e7638c1773fd07c1e7febce8ebb104635', 24, 400),
    'towel': ('4eaa143593ad1547ec9a80b1d980d705b5315afe', 24, 500),
}


def read(task):
    path = data.HERE/(task+'.npz')
    meta = json.loads((data.HERE/'extra_sources.json').read_text('utf-8'))[task]
    _,n,f = EXTRA[task]
    with np.load(path,allow_pickle=False) as z:
        a=z['frames']
    if (data.SHA(path.read_bytes()) != meta['archive_sha256'] or a.shape!=(n,f,64,64) or
            a.dtype!=np.uint8 or data.SHA(a.tobytes())!=meta['gray_sha256']):
        raise ValueError('raw cache mismatch')
    return a[:,:400]


def fetch():
    allmeta = {}
    for name in EXTRA:
        data.SPECS[name] = EXTRA[name]
        try:
            meta = data.prepare(name)
        finally:
            del data.SPECS[name]
        p = data.HERE/(name+'.npz')
        local = data.HERE/(name+'.json')
        if p.exists() and local.exists():
            ref=json.loads(local.read_text('utf-8'))
            if data.SHA(p.read_bytes())!=ref['archive_sha256'] or meta['files']!=ref['files']:
                raise ValueError('changed archive or remote')
            allmeta[name]=ref
            continue
        a=data.ingest(meta)
        with p.open('xb') as f:
            np.savez_compressed(f,frames=a)
        with np.load(p,allow_pickle=False) as z:
            np.testing.assert_array_equal(z['frames'],a)
        meta.update(gray_sha256=data.SHA(a.tobytes()),archive_sha256=data.SHA(p.read_bytes()))
        put(local,meta)
        allmeta[name]=meta
    put(data.HERE/'extra_sources.json',allmeta)


if __name__=='__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--fetch',action='store_true')
    args=ap.parse_args()
    if args.fetch:
        fetch()
    for name in EXTRA:
        a=read(name)
        print(name,a.shape,data.SHA(a.tobytes()))
