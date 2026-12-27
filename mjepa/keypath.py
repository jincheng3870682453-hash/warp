"""钥匙路径消融：预测头里的 ReLU 是否吃掉了位置信息。python -m mjepa.keypath 新目录名"""
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

import mjepa.refit as R
from mjepa.forks import ROOT, SHORT, bank
from mjepa.innovation import SEEDS, digest, load
from mjepa.refit import SOURCE, TEST, TRAIN, readouts, solve
from mjepa.train import DEV
from mjepa.transfer import ridge

METHODS = ('original', 'refit', 'separate', 'three_frame', 'copy', 'real')


VARIANTS = {'relu': (True, False), 'linear': (False, False), 'joint': (True, True)}


def make_keys(relu, raw):
    """与 refit.keys 逐项相同；relu 控制是否过 ReLU，raw 把三帧原始嵌入直接拼进钥匙。"""
    def keys(m, past, scaled=False):
        s = m.observe(past, 'signed')
        hi = torch.arange(len(SHORT), device=s.device).expand(len(s), -1)
        s = s[:, None].expand(-1, len(SHORT), -1)
        if scaled:
            gain = (s.new_tensor(SHORT) / 4).sqrt()[None, :, None]
            s = torch.cat([s[..., :m.dz], s[..., m.dz:] * gain], -1)
        a1h = F.one_hot(torch.zeros_like(hi), m.n_act).to(s.dtype)
        h1h = F.one_hot(hi, m.n_hor).to(s.dtype)
        k = m.phi(torch.cat([s, a1h, h1h], -1))
        k = F.relu(k) if relu else k
        if raw:
            # 线性跳连：让 S0 能直接表达三帧线性外推，不必绕道 phi。
            k = torch.cat([torch.cat(past, -1)[:, None].expand(-1, len(SHORT), -1), k], -1)
        return k
    return keys


def data_for(m, seed):
    parts = [bank(m, TRAIN // 2, 43000 + 2 * seed + i, (-2, -1, 0, *SHORT), task, teacher=True)
             for i, task in enumerate(R.TASKS)]
    return {t: torch.cat([d[t] for d in parts]) for t in parts[0]}


def methods_for(m, z, raw):
    past = [z[t] for t in (-2, -1, 0)]
    targets = torch.stack([z[t] for t in SHORT], 1)
    residual = targets - z[0][:, None]
    k = R.keys(m, past)
    plain = make_keys(True, False)(m, past)
    j = SHORT.index(4)
    old = m.S0.detach()
    # 跳连后钥匙变宽：原模型在原始嵌入那一段权重为 0，预测值不变。
    original = torch.cat([old.new_zeros(m.dz, 3 * m.dz), old], 1) if raw else old
    weights = {'original': original, 'refit': solve(k, residual)}
    separate = [solve(k[:, i:i+1], residual[:, i:i+1]) for i in range(len(SHORT))]
    linear = ridge(torch.cat(past, 1), targets.flatten(1))
    project = ridge(z[0] + plain[:, j] @ old.T, targets[:, j])
    scaled = solve(R.keys(m, past, scaled=True), residual)
    return weights, separate, linear, project, scaled


def main(dest, only=None):
    if not dest or Path(dest).name != dest or dest in ('.', '..'):
        raise ValueError(dest)
    names = only.split(',') if only else list(VARIANTS)
    assert all(n in VARIANTS for n in names)
    torch.set_num_threads(2)
    out = ROOT / dest
    out.mkdir(parents=True, exist_ok=False)
    source = json.loads((SOURCE / 'scores.json').read_text(encoding='utf-8'))
    rows = [next(r for r in source['runs'] if r.get('checkpoint') == f'signed_s{s}.pt') for s in SEEDS]
    report = {'source': SOURCE.name, 'variants': {n: VARIANTS[n] for n in names},
              'test_seeds': list(range(TEST, TEST + 4)), 'runs': []}
    for row in rows:
        path = SOURCE / row['checkpoint']
        assert digest(path) == row['sha256']
        m, hz, mode, skip = load(path)
        m.requires_grad_(False)
        assert hz == SHORT and mode == 'signed' and skip
        seed = row['seed']
        z = data_for(m, seed)
        readers = readouts(m)
        for name in names:
            relu, raw = VARIANTS[name]
            R.keys = make_keys(relu, raw)
            methods = methods_for(m, z, raw)
            tests = {task + suffix: R.evaluate(m, methods, readers, task, TEST + 2 * i + j, bool(j))
                     for i, task in enumerate(R.TASKS) for j, suffix in enumerate(('', '_one'))}
            report['runs'].append({'seed': seed, 'variant': name, 'tests': tests})
            print(seed, name, flush=True)
            for task in tests:
                line = []
                for h in ('1', '2', '4', '8'):
                    px = {k: round(tests[task][h][k]['px'], 3) for k in METHODS}
                    line.append(f"h{h} refit={px['refit']} sep={px['separate']} lin3={px['three_frame']} real={px['real']}")
                print('  ', task, ' | '.join(line), flush=True)
        (out / 'scores.json').write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')


if __name__ == '__main__':
    main(*sys.argv[1:])
