"""Release check: verify pins, results, controls, challenge and the operation trail."""
import json
from pathlib import Path
import numpy as np
from PIL import Image
from .audit import HERE,LOG,ROOT,SOURCES,sha,receipt,files
from .study import check,LOCK
from .ablation import P,lock
from .challenge import L,protocol


def get(f):
    return json.loads((HERE/f).read_bytes())


def verify():
    check()
    assert get(P.name)==lock() and get(L.name)==protocol()
    assert get('repair.json')['runner']==sha(HERE/'evaluate.py')
    assert get('repair.json')['lock']==sha(LOCK)
    for i in range(3):
        assert get(f'fit_s{i}.json')['adapter_sha256']==sha(HERE/f'bridge_s{i}.pt')
        assert get(f'eval_s{i}.json')['rows_sha256']==sha(HERE/f'rows_s{i}.npz')
    a=get('ablation.json')
    assert sha(P)==a['lock'] and sha(HERE/'ablation_rows.npz')==a['rows']
    with np.load(HERE/'ablation_rows.npz',allow_pickle=False) as x:
        for k in ['carry','blind']:
            actual=x[k].mean((0,2))
            r=a['results'][k]
            np.testing.assert_allclose(actual,[r['trained'],r['unfit'],r['full_ridge']],atol=1e-10)
            for index,name in [(1,'unfit'),(2,'full_ridge')]:
                gain=100*(1-actual[0,2]/actual[index,2])
                np.testing.assert_allclose(gain,r['gain_vs_'+name+'_pct'][0],atol=1e-9)
            assert max(r['unfolded_max_err'])<3e-5
    ext=get('challenge.json')
    assert sha(L)==ext['lock'] and ext['rows']==sha(HERE/'challenge_rows.npz')
    with np.load(HERE/'challenge_rows.npz',allow_pickle=False) as f:
        v=f['per_base']
        np.testing.assert_array_equal(v[:,:,:,2],np.where(v[:,:,:,-1],v[:,:,:,1],v[:,:,:,0]))
        for kind,x in list(zip(protocol()['branches'],v.mean((0,2))))+[('mixture',v.mean((0,1,2)))]:
            r=ext['groups'][kind]
            np.testing.assert_allclose(x,[r[m] for m in ext['order']],atol=1e-11)
    s=get('summary.json')
    assert s['primary_pass'] and s['dynamics_pass'] and ext['mixed_pass']
    assert s['source_lock']==sha(LOCK)
    assert get('independent.json')['summary_sha256']==sha(HERE/'summary.json')
    assert get('independent.json')['guard_sha256']==sha(HERE/'challenge.json')
    for tag,group in s['groups'].items():
        m=group['all']
        assert m['standard']['identical']==m['clear']['identical']==1
        assert abs(m['keep']['match']+m['swap']['match']-1)<1e-12
    rc=get('rollback_check.json')
    assert rc['restored_sha256']==sha(SOURCES[2])==rc['source_sha256']
    assert sha(HERE/'example_s0.pt')==rc['reapplied_sha256']==get('example.json')['after']
    with Image.open(HERE/'evidence.png') as im:
        assert im.size==(1600,1180)
        im.verify()
    records=[json.loads(row) for row in LOG.read_bytes().splitlines()]
    failures=[item for item in records if item.get('exit') and item['kind']=='run']
    assert any('NameError' in item['stderr'] for item in failures)
    assert any('AssertionError' in item['stderr'] for item in failures)
    print('prior run failures preserved:',[(r['cmd'][-1],r['exit']) for r in failures])
    for path in files()+SOURCES:
        row=receipt(path)
        assert row['bytes']==path.stat().st_size and row['sha256']==sha(path)
    print('readback files:',len(files()),'sources:',len(SOURCES),'status: source hashes still locked')
    print('primary / blind / gate:',s['primary_pass'],s['dynamics_pass'],ext['mixed_pass'])
    print('ablation and release verification passed')


if __name__=='__main__':
    verify()
