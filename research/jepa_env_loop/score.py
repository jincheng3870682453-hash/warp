"""Report paired episode-level errors. Positive percentages favor the first named method."""
import json
from collections import Counter
import numpy as np
from .experiment import HERE,SPLIT,SEEDS,put
from .data import SPECS

# Both primary contrasts are registered against persistence, not an underfit simulator.
COMPARISONS = {
    'cups_open': [
        ('A_feedback','hold'), ('A_feedback','original'), ('A_feedback','A_still'),
        ('A_feedback','A_wrong_time'), ('A_feedback','A_velocity'), ('A_native','hold'), ('AB_feedback','A_feedback'),
        ('AB_feedback','hold'), ('AB_feedback','AB_still'), ('auto','AB_feedback'),
        ('auto','hold'), ('auto','A_feedback'), ('B_feedback','hold')],
    'coffee': [
        ('AB_feedback','hold'), ('AB_feedback','original'), ('AB_feedback','AB_still'),
        ('AB_feedback','AB_wrong_time'), ('AB_feedback','AB_velocity'), ('AB_native','hold'), ('A_feedback','hold'),
        ('AB_feedback','A_feedback'), ('AB_feedback','B_feedback'), ('B_feedback','hold'),
        ('B_feedback','B_still'), ('B_feedback','B_velocity'), ('B_feedback','B_wrong_time'), ('auto','AB_feedback'),
        ('auto','hold'), ('auto','B_feedback')]
}


def compute(rows):
    rng = np.random.default_rng(89411233)
    if len(rows)!=sum((SPECS[t][1]-b)*len(SEEDS) for t,b in SPLIT.items()):
        raise ValueError('unexpected row count')
    out = {}
    for task,b in SPLIT.items():
        _,n,f = SPECS[task]
        series = [[r for r in rows if r['task']==task and r['seed']==s] for s in SEEDS]
        if any([r['episode'] for r in sub] != list(range(b,n)) for sub in series):
            raise ValueError('episode order/identity mismatch')
        if any(r['n']!=f-10 for sub in series for r in sub):
            raise ValueError('cross-episode window')
        values = {k:np.array([[r['mse'][k] for r in sub] for sub in series]) for k in series[0][0]['mse']}
        if not all((np.isfinite(v)&(v>=0)).all() for v in values.values()):
            raise ValueError('non-finite or negative error')
        resample = rng.integers(0,n-b,(10000,n-b))
        comps = {}
        for a,z in COMPARISONS[task]:
            x,y = values[a].mean(0),values[z].mean(0)
            gain = 100*(1-x.mean()/y.mean())
            boot = 100*(1-x[resample].mean(1)/y[resample].mean(1))
            comps[a+' vs '+z] = dict(gain_pct=float(gain),
                ci95_pct=np.quantile(boot,[.025,.975]).tolist(),
                wins=int((x<y).sum()),ties=int((x==y).sum()),
                seed_gain_pct=(100*(1-values[a].mean(1)/values[z].mean(1))).tolist())
        out[task] = dict(episodes=n-b,windows=(n-b)*(f-10),mse={k:float(v.mean()) for k,v in values.items()},
                        selected_by_seed=[dict(Counter(r['pick'] for r in sub)) for sub in series],
                        paired=comps)
    return out


if __name__ == '__main__':
    summary=compute(json.loads((HERE/'episodes.json').read_text('utf-8')))
    put(HERE/'summary.json',summary)
    for task,rep in summary.items():
        print(task,rep['episodes'],'episodes',rep['windows'],'windows',rep['selected_by_seed'])
        print('MSE:',{k:'%.6g'%v for k,v in rep['mse'].items()})
        for k,c in rep['paired'].items():
            print(f"{k:32s} {c['gain_pct']:10.3f}% [{c['ci95_pct'][0]:9.3f},{c['ci95_pct'][1]:9.3f}] "
                  f"wins={c['wins']} ties={c['ties']} seeds={np.round(c['seed_gain_pct'],2)}")
