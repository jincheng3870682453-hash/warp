"""Held-out task only. Reuse each reader unchanged for every timing policy."""
import numpy as np
from ...question import QUERIES
from ...mirror import HORIZON_GAIN, stability
from .. import online
from ..three_plate import stats
from . import apparatus as env, policy

FIXED = tuple('t'+str(t) for t in env.TIMES)
REQUIRED = (*FIXED, 'fixed', 'shuffle', 'uniform')
ABLATIONS = ('permuted', 'coast', 'unsigned', 'passive')
GAIN = HORIZON_GAIN/4.  # peak displacement of the 8-step axial pulse is 4 drift units


def schedule(rules, prefix):
    return np.stack([[policy.decide(rule, prefix) for rule in row] for row in rules])


def answer(state, q):
    return GAIN*np.einsum('ni,nij->nj', QUERIES[q], state)


def loss_table(readers, z, b):
    x = z['alt'] if b else z['x']
    branch = np.full(len(x), b, dtype=int)
    loss = []
    for k, t in enumerate(env.TIMES):
        obs = x[:, [0, 2, t, 8]]
        time = np.full(len(x), k, dtype=int)
        pred = [answer(policy.memory(w, obs, time, branch), z['q']) for w in readers]
        loss.append(((np.stack(pred)-z['y'])**2).mean(2))
    return np.stack(loss, axis=2)


def existing(z):
    with np.load(online.MODELS, allow_pickle=False) as f:
        heads = [dict(encoder=e, decoder=d) for e, d in zip(f['encoder'], f['decoder'])]
    return np.stack([online.losses_for_query(h, z['x'], z['q'], z['y']) for h in heads])


def physics_times():
    return [int(np.argmax([stability(w, (2, t)) for t in env.TIMES])) for w in env.WORDS]


def costs(table, choices, branch):
    n = table.shape[1]
    if table.shape != (len(choices), n, policy.K):
        raise ValueError('One reader per calibration replica')
    def select(index):
        return np.take_along_axis(table, index[..., None], axis=2)[..., 0]
    rows = {name: select(choices[:, j]) for j, name in enumerate(policy.NAMES)}
    rows.update({name: table[:, :, k] for k, name in enumerate(FIXED)})
    rows['uniform'] = table.mean(2)
    mix = np.stack([(choices[:, 0] == k).mean(1) for k in range(policy.K)], axis=1)
    rows['shuffle'] = (table * mix[:, None, :]).sum(2)
    if branch is not None:
        k = np.array(physics_times())[branch]
        rows['physics'] = select(np.broadcast_to(k, table.shape[:2]))
    return rows


def summarize(rows, fixed_only=False):
    contrasts = {k: v-rows['probe'] for k, v in rows.items() if k != 'probe'}
    if not fixed_only:
        contrasts.update({'global_vs_'+k: rows[k]-rows['fixed'] for k in ('uniform', *FIXED)})
    paired = stats.paired(contrasts)
    ok = {k: stats.passes(v) for k, v in paired.items()}
    return dict(rmse={k:float(np.sqrt(v.mean())) for k, v in rows.items()},
                mse_by_fit={k: v.mean(1).tolist() for k, v in rows.items()}, paired=paired,
                active=all(ok[k] for k in REQUIRED), ablations=all(ok[k] for k in ABLATIONS))


def evaluate(z, model, actions):
    n = len(z['q'])
    a = np.zeros(n, dtype=int)
    linked = (z['x'][:, 2, 0] > z['x'][:, 0, 0]).astype(int)
    original = costs(loss_table(model['original_reader'], z, 0), actions['original'], a)
    result = dict(original=summarize(original), existing=summarize(costs(existing(z), actions['original'], a)))
    first, second = (loss_table(model['linked_reader'], z, b) for b in (0, 1))
    factual = np.where(linked[None, :, None] == 1, second, first)
    # Same policies, same fitted readers, same queries, different assignment only.
    tied = costs(factual, actions['linked'], linked)
    independent = costs(.5*(first+second), actions['linked'], None)
    result.update(linked=summarize(tied), independent=summarize(independent, True))
    delta = (tied['shuffle']-tied['probe'])-(independent['shuffle']-independent['probe'])
    result['interaction'] = stats.paired(dict(interaction=delta))['interaction']
    result['checks'] = dict(original_active=result['original']['active'],
                            existing_active=result['existing']['active'],
                            linked_active=result['linked']['active'],
                            linked_controls=result['linked']['ablations'],
                            assignment=stats.passes(result['interaction']))
    result['checks']['linked_joint'] = all(result['checks'][k] for k in
                                              ('linked_active', 'linked_controls', 'assignment'))
    result['physics_times'] = [k+3 for k in physics_times()]
    result['branch_count'] = np.bincount(linked).tolist()
    result['mix'] = {name: [np.bincount(v, minlength=policy.K).tolist() for v in act[:, 0]]
                     for name, act in actions.items()}
    result['branch_rmse'] = {name: np.sqrt(cost.mean((0, 1))).tolist()
                             for name, cost in [('A', first), ('B', second)]}
    for name in ('original', 'existing', 'linked', 'independent'):
        print(name, {k:round(v, 6) for k, v in result[name]['rmse'].items()}, flush=True)
    print('checks', result['checks'], 'interaction', result['interaction'])
    return result
