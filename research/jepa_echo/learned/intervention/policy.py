"""Predict a physical response, then learn when to look. No task model or simulator."""
import numpy as np

K = 5
FOLDS = 4
NAMES = ('probe', 'fixed', 'gain', 'coast', 'permuted', 'passive', 'unsigned', 'pooled')


def residual(obs, actions):
    """Remove interpolated coasting drift from each intermediate position."""
    if obs.shape != (len(actions), 4, 2) or not np.isfinite(obs).all():
        raise ValueError('Need 0, 2, selected and final positions')
    if actions.ndim != 1 or actions.dtype.kind not in 'iu' or not np.isin(actions, range(K)).all():
        raise ValueError('Unknown time index')
    a, b, c, d = obs.transpose(1, 0, 2)
    return np.column_stack([b-a-.25*(d-a), c-a-((actions+3)/8)[:, None]*(d-a)])


def response(seq, signs):
    if seq.shape != (len(signs), 3, 2) or not np.isfinite(seq).all() or not np.isin(signs, [-1, 1]).all():
        raise ValueError('Three fresh probe observations and one polarity required')
    return (seq[:, 1]-.5*(seq[:, 0]+seq[:, 2]))*signs[:, None]


def cues(prefix):
    if prefix.ndim != 3 or prefix.shape[1:] != (2, 2) or not np.isfinite(prefix).all():
        raise ValueError('Only positions at times 0 and 2')
    # Candidate gates: horizontal or vertical displacement sign. No branch label.
    return (prefix[:, 1] > prefix[:, 0]).astype(int)


def split(actions, axis, seed):
    g = np.random.default_rng([seed, 174])
    folds = np.full(len(axis), -1, dtype=int)
    for k in range(K):
        for i in range(2):
            rows = np.flatnonzero((actions == k) & (axis == i))
            if len(rows) < FOLDS*8:
                raise ValueError('Insufficient rows per time / direction')
            folds[g.permutation(rows)] = np.arange(len(rows)) % FOLDS
    if (folds < 0).any():
        raise ValueError('Invalid direction')
    return folds


def crossfit(x, actions, axis, y, folds, gates=None):
    """On held-out scenes only. Same rows for reduced and full predictor."""
    errors = np.empty((len(x), 3))
    if gates is not None:
        # Equal access to both prefix features. Do not use the executed branch.
        quadrant = 2*gates[:, 0]+gates[:, 1]
        for h in range(4):
            take = quadrant == h
            errors[take] = crossfit(x[take], actions[take], axis[take], y[take], folds[take])
        return errors
    for k in range(K):
        for i in range(2):
            cell = (actions == k) & (axis == i)
            for f in range(FOLDS):
                train = cell & (folds != f)
                test = cell & (folds == f)
                if train.sum() < 12 or not test.any():
                    raise ValueError("Insufficient cross-fit cell")
                for j, (features, target) in enumerate(((x, y), (x[:, :2], y),
                                                         (x[:, :2], x[:, 2:]))):
                    w = np.linalg.lstsq(features[train], target[train], rcond=None)[0]
                    errors[test, j] = ((features[test] @ w-target[test])**2).mean(1)
    return errors


def means(cost, action, axis, keep):
    idx = 2*action+axis
    n = np.bincount(idx[keep], minlength=2*K)
    if n.min() < 4:
        raise ValueError('Too few rows for gate')
    return (np.bincount(idx[keep], weights=cost[keep], minlength=2*K)/n).reshape(K, 2).mean(1)


def learn_rule(gates, a, axis, cost, fixed=False):
    """Always choose the best single split in two dimensions; no test-time search."""
    global_cost = means(cost, a, axis, np.ones(len(a), bool))
    if fixed:
        k = global_cost.argmin()
        return np.array([0, k, k])
    candidates = []
    for j, g in enumerate(gates.T):
        rows = [means(cost, a, axis, g == h) for h in (0, 1)]
        loss = sum(float((g == h).mean()*row.min()) for h, row in enumerate(rows))
        candidates.append((loss, j, rows[0].argmin(), rows[1].argmin()))
    return np.array(min(candidates)[1:], dtype=int)


def fit(obs, action, axis, signs, probe, coast, seed):
    """Sign and axis refer to the calibration impulse only. No future query."""
    if any(v.shape != (len(obs),) for v in (action, axis, signs)):
        raise ValueError('One time, axis and sign per row')
    x = residual(obs, action)
    gates = cues(obs[:, :2])
    folds = split(action, axis, seed)
    y = response(probe, signs)
    shuffled = y.copy()
    g = np.random.default_rng([seed, 981])
    for i in (0, 1):
        rows = np.flatnonzero(axis == i)
        shuffled[rows] = y[g.permutation(rows)]
    full, short, surprise = crossfit(x, action, axis, y, folds, gates).T
    costs = dict(probe=full, fixed=full, gain=full-short,
                 coast=crossfit(x, action, axis, response(coast, signs), folds, gates)[:, 0],
                 permuted=crossfit(x, action, axis, shuffled, folds, gates)[:, 0],
                 passive=-surprise,
                 pooled=crossfit(x, action, axis, y, folds)[:, 0],
                 unsigned=crossfit(x, action, axis, response(probe, np.ones_like(signs)), folds, gates)[:, 0])
    rules = np.stack([learn_rule(gates, action, axis, costs[n], n == 'fixed') for n in NAMES])
    all_rows = np.ones(len(obs), bool)
    table = np.stack([means(costs[n], action, axis, all_rows) for n in NAMES])
    return dict(rule=rules, risk=table, oof=np.column_stack([costs[n] for n in NAMES]), folds=folds)


def decide(rule, prefix):
    gate, i, j = rule
    if gate not in (0, 1) or i not in range(K) or j not in range(K):
        raise ValueError('Invalid rule')
    return np.where(cues(prefix)[:, gate], j, i)


def train_reader(obs, action, axis, signs, probe, executed):
    """After the exposure, use the executed word ID, never its future answer."""
    x, y = residual(obs, action), response(probe, signs)
    branches = np.unique(executed)
    if not np.array_equal(branches, np.arange(len(branches))):
        raise ValueError('Non-contiguous branch IDs')
    weights = np.empty((len(branches), K, 2, 4, 2))
    for b in branches:
        for k in range(K):
            for i in range(2):
                train = (executed == b) & (action == k) & (axis == i)
                if train.sum() < 16:
                    raise ValueError('Sparse calibration cell')
                weights[b, k, i] = np.linalg.lstsq(x[train], y[train], rcond=None)[0]
    return weights


def memory(reader, obs, action, executed):
    x = residual(obs, action)
    w = reader[executed, action]
    return np.einsum('nd,nidc->nic', x, w)


def acquire(rule, reader, read_xy, word_id):
    """Observe exactly four frames. The executed program ID is read only after closing."""
    def read(t):
        p = np.array(read_xy(t), dtype=float, copy=True)
        if p.shape != (2,) or not np.isfinite(p).all():
            raise ValueError('Need one finite xy position')
        return p
    start = np.stack([read(0), read(2)])
    k = int(decide(rule, start[None])[0])
    obs = np.vstack([start, read(k+3), read(8)])
    b = word_id()
    if b not in range(len(reader)):
        raise ValueError('Unknown executed word')
    state = memory(reader, obs[None], np.array([k]), np.array([b]))[0]
    state.setflags(write=False)
    return k+3, state
