"""从随机权重训练短视野 JEPA，不需要旧权重。python -m mjepa.scratch 新目录名"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from mjepa.core import MJEPA
from mjepa.evidence import TASKS, evaluate, intervene
from mjepa.forks import ROOT, SHORT, bank, frames, metrics
from mjepa.innovation import PAIRS, SEEDS, STEPS, TRAIN, digest, load, predict
from mjepa.train import DEV
from mjepa.world import World
from mjepa.transfer import center, ridge

BATCH = 64
MODES = ('stack', 'delta', 'signed')


class Stack(MJEPA):
    """直接拼三帧的 MLP 对手，调整隐藏宽度后只差 44 个参与训练的参数。"""
    def __init__(self):
        super().__init__(dkey=418, n_hor=4)
        self.phi = nn.Linear(3*self.dz+self.n_act+self.n_hor, self.dkey)
        self.Bmem.requires_grad_(False)
        self.logit_a.requires_grad_(False)

    def observe(self, past, mode):
        assert mode == 'stack'
        return torch.cat([past[2], past[1], past[0]], -1)


def training_frames(seed):
    images = torch.empty(TRAIN, 7, 1, 64, 64, device=DEV)
    for i,task in enumerate(TASKS):
        world = World(mu=0, e=1, bg_persist=0, bg_fresh=0, vscale=1, seed=43000+2*seed+i)
        for j in range(0, TRAIN//2, 256):
            start = i*TRAIN//2 + j
            images[start:start+256] = torch.stack(list(frames(world, 256, (-2,-1,0,*SHORT), task)), 1)
    return images


def train(images, seed, mode):
    torch.manual_seed(seed)
    m = (Stack() if mode=='stack' else MJEPA(n_hor=4)).to(DEV)
    m.idm.requires_grad_(False)
    params = [p for p in m.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=.001, weight_decay=1e-4)
    ids = torch.randint(TRAIN, (STEPS, BATCH), device=DEV,
                        generator=torch.Generator(device=DEV).manual_seed(51000 + seed))
    hi = torch.arange(4, device=DEV).expand(BATCH, -1)
    for idx in ids:
        batch = images[idx]
        past = m.encode(batch[:, :3].flatten(0,1)).view(BATCH, 3, -1)
        target = m.target_encode(batch[:, 3:].flatten(0,1)).view(BATCH, 4, -1)
        pred = predict(m, past.unbind(1), hi, mode, True)
        loss = (pred - target).square().mean() + .1 * torch.relu(.1 - past[:, -1].std(0)).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 2.)
        opt.step()
        m.ema_update(.99)
    assert torch.isfinite(loss)
    return m.eval(), sum(p.numel() for p in params)


@torch.no_grad()
def physical(m, mode):
    # 各塔各自用独立的真实单帧做线性标定；绝不让读出器在预测结果上学习纠错。
    w = World(seed=55191, bg_persist=0, bg_fresh=0, vscale=1)
    images, labels = [], []
    for _ in range(32):
        w.reset(256)
        images.append(m.target_encode(w.render().to(DEV)))
        labels.append(center(w))
    read = ridge(torch.cat(images), torch.cat(labels))
    result = {}
    for i, task in enumerate(TASKS):
        w = World(seed=55192+i, mu=0, e=1, bg_persist=0, bg_fresh=0, vscale=1)
        batches = []
        for _ in range(4):
            first, prev, now, future = list(frames(w, 256, (-2,-1,0,4), task, True))
            past = [m.encode(x.to(DEV)) for x in (first, prev, now)]
            h = torch.full((512,), SHORT.index(4), device=DEV)
            pred = predict(m, past, h, mode, True)
            a, b, c = past
            quad = c + 4*(c-b) + 10*(c-2*b+a)
            rows = [read(pred), read(quad), read(m.target_encode(now.to(DEV))),
                    read(m.target_encode(future.to(DEV))), center(w)]
            batches.append(torch.stack(rows).view(5, 2, 256, 2))
        values = torch.cat(batches, 2)
        result[task] = {}
        for k, xy in zip(('model','quadratic','copy','actual_image'), values[:4]):
            r = metrics(xy, values[-1])
            result[task][k] = {'rmse_px_per_axis': r['mse']**.5, 'choice_xy': r['choice']}
    return result


@torch.no_grad()
def score(m, mode):
    tests = {k: bank(m, PAIRS, 230019+i, (-2,-1,0,*SHORT), k, True, teacher=True)
             for i,k in enumerate(TASKS)}
    row = {'mode': mode, 'physical': physical(m, mode),
           'scores': {k:evaluate(m, z, mode, 'direct') for k,z in tests.items()}}
    for k,z in tests.items():
        y = z[4].flatten(0,1)
        eig = torch.linalg.eigvalsh(torch.cov(y.T)).clamp_min(0)
        copy = metrics(z[0], z[4])
        row[k] = dict(std=float(y.std(0).mean()), rank=float(eig.sum().square()/eig.square().sum()),
                      skill_vs_copy=1-row['scores'][k]['4']['mse']/copy['mse'])
    if mode == 'signed':
        row['ablate'] = intervene(m, tests, 'direct')
        row['gain_mean'] = float((4*m.logit_a).tanh().mean())
    return row


def main(dest):
    if Path(dest).name != dest or dest in ('', '.', '..'):
        raise ValueError(dest)
    torch.set_num_threads(2)
    out = ROOT / dest
    out.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    cfg = dict(task='mixed motion from random init', steps=STEPS, batch=BATCH, train=TRAIN,
               pairs=PAIRS, seeds=SEEDS, test_seeds=[230019,230020], horizons=SHORT,
               physical_seeds=[55192,55193], decoder_seed=55191, decoder_n=8192, physical_pairs=1024,
               optimizer='AdamW lr=.001 wd=.0001 clip=2', ema=.99, loss='MSE + 0.1*relu(.1-std)',
               actions=0, bg=0, vscale=1, mu=0, history=[-2,-1,0],
               device=torch.cuda.get_device_name() if DEV=='cuda' else DEV,
               torch=str(torch.__version__), numpy=np.__version__,
               sources={p.name:digest(p) for p in Path(__file__).parent.glob('*.py')})
    result = {'config':cfg, 'runs':[]}
    for seed in SEEDS:
        images = training_frames(seed)
        for mode in MODES:
            m, size = train(images, seed, mode)
            row = score(m, mode)
            if mode == 'signed':
                path = out/f'signed_s{seed}.pt'
                torch.save(dict(model=m.state_dict(), seed=seed, mode=mode, route='direct',
                                horizons=SHORT, skip=True, config=cfg), path)
                restored, _, kind, _ = load(path)
                assert score(restored, kind) == row
                row.update(checkpoint=path.name, sha256=digest(path))
            row.update(seed=seed, trainable=size)
            result['runs'].append(row)
            result['elapsed_s'] = round(time.perf_counter()-start,2)
            result['peak_allocated_MiB'] = round(torch.cuda.max_memory_allocated()/2**20,1) if DEV=='cuda' else None
            (out/'scores.json').write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
            print(seed, mode, size, [(round(s['4']['choice'],4),round(s['4']['delta_skill'],4))
                                    for s in row['scores'].values()], row.get('gain_mean'),
                  row['acceleration'], result['elapsed_s'], flush=True)
        del images


if __name__ == '__main__':
    main(sys.argv[1])
