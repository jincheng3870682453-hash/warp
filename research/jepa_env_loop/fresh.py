"""Prospective cold-start episodes 24..35; same cameras, no video reused from the two prior trials."""
import argparse
import json
import numpy as np
from . import data
from .extra import EXTRA

HERE=data.HERE


def read(name):
    m=json.loads((HERE/'fresh_sources.json').read_text('utf-8'))[name]
    p=HERE/('fresh_'+name+'.npz')
    if data.SHA(p.read_bytes())!=m['archive_sha256']:
        raise ValueError('bad fresh archive')
    with np.load(p,allow_pickle=False) as z:
        x=z['frames']
    if (x.shape!=(12,400,64,64) or x.dtype!=np.uint8 or data.SHA(x.tobytes())!=m['gray_sha256'] or
        [q['episode'] for q in m['files']]!=list(range(24,36))):
        raise ValueError('unexpected fresh data')
    return x


def ingest():
    manifest={}
    old=json.loads((HERE/'extra_sources.json').read_text('utf-8'))
    for name,(rev,n,f) in EXTRA.items():
        data.SPECS[name]=(rev,36,f)
        try:
            m=data.prepare(name)
        finally:
            del data.SPECS[name]
        if old[name]['files']!=m['files'][:24]:
            raise ValueError('changed remote')
        m.update(count=12,files=m['files'][24:36])
        p=HERE/('fresh_'+name+'.npz')
        if not p.exists():
            x=data.ingest(m)[:,:400].copy()
            with p.open('xb') as out:
                np.savez_compressed(out,frames=x)
            with np.load(p,allow_pickle=False) as z:
                np.testing.assert_array_equal(z['frames'],x)
        else:
            x=read(name)
        m.update(archive_sha256=data.SHA(p.read_bytes()),gray_sha256=data.SHA(x.tobytes()))
        manifest[name]=m
    data.write_once(HERE/'fresh_sources.json',(json.dumps(manifest,indent=2)+'\n').encode())


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--fetch',action='store_true')
    if ap.parse_args().fetch:
        ingest()
    for task in EXTRA:
        x=read(task)
        print(task,x.shape,data.SHA(x.tobytes()))
