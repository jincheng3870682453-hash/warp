"""Pair-cluster bootstrap. Checkpoint means are not independent observations."""
import json
import numpy as np
from .study import N,save,LOCK
from .audit import HERE,sha


def load_rows():
    items=[]
    for i in range(3):
        path=HERE/f'rows_s{i}.npz'
        meta=json.loads((HERE/f'eval_s{i}.json').read_bytes())
        if sha(path)!=meta['rows_sha256'] or sha(LOCK)!=meta['lock']:
            raise RuntimeError('row archive mismatch')
        with np.load(path,allow_pickle=False) as f:
            items.append({k:f[k] for k in f.files if not k.startswith('raw__')})
    assert all(item.keys()==items[0].keys() for item in items)
    return {k:np.stack([item[k] for item in items]) for k in items[0]}


def summarize():
    arr=load_rows()
    summary={}
    rng=np.random.default_rng(717071)
    for key in sorted({k.split('__')[0] for k in arr}):
        names={k.split('__')[1]:a for k,a in arr.items() if k.startswith(key+'__')}
        assert all(a.shape==(3,N,7) and np.isfinite(a).all() for a in names.values())
        assert np.all(names['clear'][:,:,6]==1)
        assert np.all(names['standard'][:,:,6]==1)
        assert np.all(names['swap'][:,:,0]+names['keep'][:,:,0]==1)
        av={k:v.mean(0) for k,v in names.items()}
        data={}
        for name,a in av.items():
            r=a.mean(0)
            data[name]=dict(match=r[0],choice=r[1],mse=r[2],centroid_rmse_px_per_axis=np.sqrt(r[3]),
                       delta_skill=1-r[4]/r[5],identical=r[6],
                       seed_match=names[name][:,:,0].mean(1).tolist(),seed_mse=names[name][:,:,2].mean(1).tolist())
        contrasts=[('keep',ref) for ref in ('clear','hold','linear','skip_gap','wide_direct','standard','native','shuffle') if ref in av]
        contrasts.append(('native','native_clear'))
        if 'refresh1' in av:
            contrasts += [('refresh1','keep'),('refresh2','keep'),('refresh2','refresh_clear2')]
        if 'tick4' in av:
            contrasts += [('tick4','tick3'),('tick4','tick5')]
        fields=['keep_match','keep_choice','native_match','native_choice']
        series=[av['keep'][:,0],av['keep'][:,1],av['native'][:,0],av['native'][:,1]]
        for a,b in contrasts:
            fields.append(a+'_vs_'+b+'_pct')
            series.extend([av[a][:,2],av[b][:,2]])
        def calc(x):
            return np.concatenate([x[...,:4],100*(1-x[...,4::2]/x[...,5::2])],-1)
        values=np.stack(series,1)
        point=calc(values.mean(0))
        results=[]
        for _ in range(100):
            idx=rng.integers(N,size=(100,N))
            results.append(calc(values[idx].mean(1)))
        low,high=np.quantile(np.concatenate(results),[.025,.975],axis=0)
        boot={name:[z,l,h] for name,z,l,h in zip(fields,point,low,high)}
        summary[key]=dict(all=data,bootstrap=boot)
        print(key,' | '.join(f'{k}: {v[0]:.5f} [{v[1]:.5f},{v[2]:.5f}]' for k,v in boot.items()
                             if k in ('keep_match','keep_choice','keep_vs_clear_pct','keep_vs_skip_gap_pct','refresh2_vs_keep_pct')))
    def passes(key,blind):
        t=summary[key]
        a,b=t['all'],t['bootstrap']
        ok=(b['keep_match'][1]>.60 and b['keep_vs_clear_pct'][1]>0)
        if blind:
            return bool(ok and b['keep_vs_skip_gap_pct'][1]>0 and
                        np.all(np.array(a['keep']['seed_mse'])<a['skip_gap']['seed_mse']))
        return bool(ok and b['keep_choice'][1]>.50 and min(a['keep']['seed_match'])>.60)
    result=dict(source_lock=sha(LOCK),n_pairs_per_task=N,seed_ids=[0,1,2],
                primary_pass=passes('carry4',False),dynamics_pass=passes('blind4',True),
                bootstrap_order=['point','p2.5','p97.5'],groups=summary)
    print('primary',result['primary_pass'],'dynamics',result['dynamics_pass'])
    save('summary.json',result)
