"""Intersection gates with paired world-level intervals, not frame-level pseudoreplication."""
import numpy as np
from .audit import sha,HERE
from .study import get,save,check,N,LOCK
from .evaluate import FIELDS


def loadset(label):
    data=[]
    for i in range(3):
        path=HERE/f'{label}_s{i}.npz'
        meta=get(path.stem+'.json')
        assert meta['fields']==FIELDS and meta['source']==sha(LOCK) and meta['rows']==sha(path)
        with np.load(path,allow_pickle=False) as z:
            data.append({k:z[k] for k in z.files if not k.startswith('raw_')})
    return {k:np.stack([r[k] for r in data]) for k in data[0]}


def bootstrap(m,seed):
    rng=np.random.default_rng(seed)
    parts=[]
    for _ in range(100):
        idx=rng.integers(len(m),size=(100,len(m)))
        parts.append(m[idx].mean(1))
    return np.concatenate([m.mean(0,keepdims=True),*parts])


def ci(x):
    return [float(x[0]),*np.quantile(x[1:],[.025,.975]).tolist()]


def calculate(data,seed):
    groups={k:a for k,a in data.items() if k!='confusion'}
    assert all(a.shape==(3,N,len(FIELDS)) for a in groups.values())
    means={k:dict(zip(FIELDS,a.mean((0,1)).tolist())) for k,a in groups.items()}
    columns={}
    for k,m in groups.items():
        for j,f in enumerate(FIELDS):
            if k=='agent' or f in ('overall','A','B','C','D_late','E','F','return_delay'):
                columns[k+'_'+f]=m[:,:,j].mean(0)
    arr=bootstrap(np.stack(list(columns.values()),1),seed)
    b=dict(zip(columns,arr.T))
    def gain(actor,base,f):
        return ci(100*(1-b[actor+'_'+f]/b[base+'_'+f]))
    overall={k:gain('agent',k,'overall') for k in groups if k not in ('agent','lock_old')}
    probe={f:ci(b['agent_'+f]) for f in ['id0','id1','B_id','C_id','D_id','first_delay','return_delay','fresh_delay']}
    comparisons={'A_vs_plain':gain('agent','plain','A'),'B_vs_frozen':gain('agent','frozen','B'),
       'C_vs_frozen':gain('agent','frozen','C'),'D_late_vs_frozen':gain('agent','frozen','D_late'),
       'D_late_vs_lock':gain('agent','lock_old','D_late'),'E_vs_erased':gain('agent','erased','E'),
       'F_vs_erased':gain('agent','erased','F'),'E_vs_alien':gain('agent','alien','E'),
       'faster_than_first':ci(b['agent_first_delay']-b['agent_return_delay']),
       'faster_than_erased':ci(b['erased_return_delay']-b['agent_return_delay'])}
    c=comparisons
    gates=dict(onset=abs(probe['id0'][0]-1/3)<1.e-12 and probe['id1'][1]>.70,
        stable=c['A_vs_plain'][0]>=-10 and c['B_vs_frozen'][0]>0 and c['C_vs_frozen'][0]>0,
        adapt=c['D_late_vs_frozen'][1]>0 and c['D_late_vs_lock'][1]>0,
        recovery=c['faster_than_first'][1]>0 and c['faster_than_erased'][1]>0 and c['F_vs_erased'][0]>=-5,
        overall=all(overall[k][1]>0 for k in ['ema','threshold','curve','robust','plain','erased']))
    return dict(gates=gates,passed=all(gates.values()),means=means,primary=probe,
            agent_vs_overall_pct=overall,comparisons=comparisons,at_j1_BCD=data['confusion'].mean((0,1)).tolist(),
            agent_by_seed=[dict(zip(FIELDS,a.mean(0).tolist())) for a in groups['agent']])


def main():
    check()
    result={}
    for j,k in enumerate(('test','shift')):
        r=calculate(loadset(k),51789+j)
        result[k]=r
        print(k,r['gates'],'id1',r['primary']['id1'])
        for name,rows in (('overall',r['agent_vs_overall_pct']),('compare',r['comparisons'])):
            print(name,{t:np.round(v,4).tolist() for t,v in rows.items()})
    save('results.json',dict(lock=sha(LOCK),both_pass=all(r['passed'] for r in result.values()),
                    interval_order=['mean','lower','upper'],by_split=result))


if __name__=='__main__':
    main()
