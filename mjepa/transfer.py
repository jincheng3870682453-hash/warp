"""冻结混合权重复验：新轨迹、只动一球、真实 step 和训练过的线性对手。"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

from mjepa.evidence import TASKS, forecast
from mjepa.forks import ROOT, SHORT, bank, metrics
from mjepa.innovation import PAIRS, SEEDS, TRAIN, digest, load, predict
from mjepa.train import DEV
from mjepa.world import SHADE, SUB, World


def ridge(x, y):
    # 只用训练集统计量，固定岭系数；一次解完全部输出通道。
    x, y = x.double(), y.double()
    mx, my = x.mean(0), y.mean(0)
    x = x - mx
    weight = torch.linalg.solve(x.T @ x + 0.01 * torch.eye(x.shape[1], device=DEV), x.T @ (y - my))
    return lambda a: ((a.double() - mx) @ weight + my).float()


def center(world):
    return torch.tensor(np.average(world.st[..., :2], axis=1, weights=SHADE), device=DEV, dtype=torch.float32)


def decoder(m):
    # 只见独立静态图，不用测试或预测数据拟合。物理量只用于验收。
    w = World(seed=60113, bg_persist=0, bg_fresh=0, vscale=1)
    samples, labels = [], []
    for _ in range(32):
        w.reset(256)
        samples.append(m.encode(w.render().to(DEV)))
        labels.append(center(w))
    return ridge(torch.cat(samples), torch.cat(labels))


def physics_frames(mu, bg, seed):
    w = World(seed=seed, mu=mu, e=1, bg_persist=bg, bg_fresh=0, vscale=1)
    # 用原模拟器的衰减和子步积分逆推历史；t=0 之后实际调用 step，不用解析未来。
    q = 1 - mu/SUB
    stride = sum(q**i for i in range(1, SUB+1))/SUB
    for _ in range(PAIRS//256):
        n = 256
        w.reset(2*n)
        w.bg[n:] = w.bg[:n]
        x = w.st[..., :2]
        x[n:] = x[:n]
        v = w.st[..., 2:].clip(-2, 2)
        w.st[..., 2:] = v
        current = w.render()
        assert torch.equal(current[:n], current[n:])
        past = w.clone()
        for _ in range(2):
            past.st[..., 2:] /= q**SUB
            past.st[..., :2] -= stride*past.st[..., 2:]
            past.shift -= .25
        zero = np.zeros(2*n, dtype='int64')
        inputs = torch.stack([past.render(), past.step(zero), current], 1).to(DEV)
        past.step(zero)
        assert np.allclose(past.st, w.st, atol=5e-5)
        for _ in range(4):
            future = w.step(zero)
        yield inputs, future.to(DEV), center(w)


def physics(m, mu=.08, bg=0.):
    parts = []
    for inputs, future, xy in physics_frames(mu, bg, 60117):
        n = len(inputs)//2
        z = m.encode(inputs.flatten(0,1)).view(2,n,3,-1)
        p4 = forecast(m, inputs, 'signed', 'direct')[4]
        s = predict(m, [u.flatten(0,1) for u in z.unbind(2)],
                    torch.full((2*n,), SHORT.index(4), device=DEV), 'signed', True)
        assert torch.allclose(p4, s, atol=2e-6)
        parts.append([*z.unbind(2), m.encode(future).view(2,n,-1), xy.view(2,n,2)])
    return dict(zip((-2,-1,0,4,'xy'), (torch.cat(seq, 1) for seq in zip(*parts))))


def evaluate(m, test, linear, readout):
    past = [test[t].flatten(0,1) for t in (-2,-1,0)]
    hi = torch.full((len(past[0]),), SHORT.index(4), device=DEV)
    y = test[4]
    preds = {'copy': test[0], 'linear_fit': linear(torch.cat(past, -1)).view_as(y),
             'signed': predict(m, past, hi, 'signed', True).view_as(y)}
    result = {name: metrics(p, y) for name,p in preds.items()}
    if 'xy' in test:
        for name,p in {**preds, 'actual_image': y}.items():
            error = readout(p) - test['xy']
            result.setdefault(name, {})['centroid_rmse_px_per_axis'] = float(error.square().mean().sqrt())
    return result


@torch.no_grad()
def main(name):
    if Path(name).name != name or name in ('', '.', '..'):
        raise ValueError(name)
    torch.set_num_threads(2)
    folder = ROOT / name
    source = json.loads((folder/'scores.json').read_text(encoding='utf-8'))
    rows = [r for r in source['runs'] if r['mode']=='signed' and r['route']=='direct']
    assert [r['seed'] for r in rows] == list(SEEDS)
    first, _, _, _ = load(folder/rows[0]['checkpoint'])
    readout = decoder(first)
    tests = {k+suffix: bank(first, PAIRS, 60120+2*i+j, (-2,-1,0,4), k, True, bool(j))
             for i,k in enumerate(TASKS) for j,suffix in enumerate(('_all','_one'))}
    tests['friction'] = physics(first)
    tests['friction_bg'] = physics(first, bg=.15)
    report = {'seeds': SEEDS, 'pairs': PAIRS, 'ridge': .01, 'decoder_train_images':8192,
              'physics':{'mu':.08, 'bg':[0,.15], 'steps':4}, 'script':digest(Path(__file__)), 'runs':[]}
    for row in rows:
        path = folder / row['checkpoint']
        assert digest(path) == row['sha256']
        m, hz, mode, skip = load(path)
        assert hz == SHORT and mode=='signed' and skip
        assert all(torch.equal(p,q) for p,q in zip(first.teacher_enc.parameters(), m.teacher_enc.parameters()))
        seed = row['seed']
        parts = [bank(m,TRAIN//2,43000+2*seed+i,(-2,-1,0,4),task) for i,task in enumerate(TASKS)]
        z = {t: torch.cat([b[t] for b in parts]) for t in parts[0]}
        linear = ridge(torch.cat([z[t] for t in (-2,-1,0)],-1), z[4])
        result = {k:evaluate(m, test, linear, readout) for k,test in tests.items()}
        report['runs'].append({'seed':seed, 'sha256':row['sha256'], 'scores':result})
        print(seed, {k:tuple(round(x[method]['choice'],3) for method in ('linear_fit','signed'))
                     for k,x in result.items()}, flush=True)
    with (folder/'transfer.json').open('x', encoding='utf-8') as f:
        json.dump(report, f, indent=2, allow_nan=False)


if __name__ == '__main__':
    main(sys.argv[1])
