"""根问题修复后的完整复验：纹理抑制前端 + 宽钥匙岭回归头。python -m mjepa.solve 新目录名
wide 组走 core.WideMJEPA 的正式路径，权重与 per 组相同，两组数字应当一致。"""
import json
import sys
import time
from pathlib import Path

import torch

from mjepa.bgfit import ridge, static, suppress
from mjepa.core import WideMJEPA
from mjepa.forks import ROOT, SHORT, bank, frames, metrics
from mjepa.innovation import SEEDS, TRAIN, digest, load
from mjepa.keypath import make_keys
from mjepa.refit import SOURCE, TASKS, TEST, solve
from mjepa.train import DEV
from mjepa.transfer import center, physics_frames
from mjepa.world import World

KEYS = make_keys(True, True)  # ReLU 钥匙 + 三帧原始嵌入跳连
STRESS = ((0, 0), (0, .15), (.08, 0), (.08, .15))


def clean(x, on):
    if not on:
        return x
    if x.ndim == 5:  # [N,帧,1,64,64]：压平帧维再还原
        return suppress(x.flatten(0, 1)).view(x.shape)
    return suppress(x)


def predict_head(k, heads, c):
    """k: [N,4,宽]；heads 是共享矩阵或四个分跨度矩阵。"""
    if isinstance(heads, list):
        return torch.stack([c + k[:, j] @ heads[j].T for j in range(len(SHORT))], 1)
    return c[:, None] + k @ heads.T


def predict_model(m, past, heads, c):
    """heads 是岭回归权重时走本地头；是装好头的 WideMJEPA 时走 core 的正式路径。两条路应当给出同一组数。"""
    if isinstance(heads, WideMJEPA):
        return heads.predict_from_past(past)
    return predict_head(KEYS(m, past), heads, c)


@torch.no_grad()
def fit_head(m, seed):
    """冻结编码器，用原训练视频的嵌入解出共享头、分跨度头和三帧线性对照。"""
    parts = [bank(m, TRAIN // 2, 43000 + 2 * seed + i, (-2, -1, 0, *SHORT), task, teacher=True)
             for i, task in enumerate(TASKS)]
    z = {t: torch.cat([p[t] for p in parts]) for t in parts[0]}
    past = [z[t] for t in (-2, -1, 0)]
    targets = torch.stack([z[t] for t in SHORT], 1)
    k = KEYS(m, past)
    residual = targets - z[0][:, None]
    heads = {'shared': solve(k, residual),
             'per': [solve(k[:, i:i+1], residual[:, i:i+1]) for i in range(len(SHORT))]}
    return heads, ridge(torch.cat(past, 1), targets.flatten(1))


@torch.no_grad()
def readout(m, bg, on):
    raw, xy = static(bg, 8192, 834400)
    return ridge(m.target_encode(clean(raw, on)), xy)


@torch.no_grad()
def holdout(m, heads, linear, read, task, seed, one_ball, on):
    w = World(seed=seed, mu=0, e=1, bg_persist=0, bg_fresh=0, vscale=1)
    blocks = []
    for _ in range(4):
        seq = frames(w, 256, (-2, -1, 0, *SHORT), task, True, one_ball)
        a, b, c = [next(seq).to(DEV) for _ in range(3)]
        past = [m.encode(clean(x, on)) for x in (a, b, c)]
        current = m.target_encode(clean(c, on))
        target, truth = [], []
        for img in seq:
            target.append(m.target_encode(clean(img.to(DEV), on)))
            truth.append(center(w))
        blocks.append([*past, current, torch.stack(target, 1), torch.stack(truth, 1)])
    a, b, c, now, target, xy = [torch.cat([v.unflatten(0, (2, 256)) for v in vs], 1).flatten(0, 1)
                                for vs in zip(*blocks)]
    preds = {'model': predict_model(m, [a, b, c], heads, c),
             'three_frame': linear(torch.cat([a, b, c], 1)).view_as(target),
             'copy': now[:, None].expand_as(target), 'real': target}
    out = {}
    for i, t in enumerate(SHORT):
        row = {}
        for name, p in preds.items():
            r = metrics(p[:, i].view(2, -1, m.dz), target[:, i].view(2, -1, m.dz))
            r['px'] = float((read(p[:, i]) - xy[:, i]).square().mean().sqrt())
            row[name] = r
        assert row['copy']['choice'] == .5
        out[str(t)] = row
    return out


@torch.no_grad()
def stress(m, heads, linear, clean_read, matched_read, mu, bg, on):
    blocks = []
    for obs, future, xy in physics_frames(mu, bg, TEST + 10):
        obs, future = clean(obs, on), clean(future, on)
        past = m.encode(obs.flatten(0, 1)).view(len(obs), 3, -1)
        lin = linear(past.flatten(1)).view(len(obs), 4, -1)[:, SHORT.index(4)]
        model = predict_model(m, list(past.unbind(1)), heads, past[:, 2])[:, SHORT.index(4)]
        parts = [m.target_encode(future), m.target_encode(obs[:, 2]), lin, model, xy]
        blocks.append([p.view(2, -1, p.shape[-1]) for p in parts])
    values = [torch.cat(v, 1) for v in zip(*blocks)]
    result = {}
    for name, p in zip(('real', 'copy', 'three_frame', 'model'), values[:-1]):
        r = metrics(p, values[0])
        for label, reader in (('clean_px', clean_read), ('matched_px', matched_read)):
            r[label] = float((reader(p) - values[-1]).square().mean().sqrt())
        result[name] = r
    assert result['copy']['choice'] == .5 and result['real']['equal_target_pairs'] == 0
    return result


def main(dest):
    if not dest or Path(dest).name != dest or dest in ('.', '..'):
        raise ValueError(dest)
    torch.set_num_threads(2)
    out = ROOT / dest
    out.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    report = {'config': dict(source=SOURCE.name, seeds=SEEDS, stress=STRESS, test_seeds=list(range(TEST, TEST + 4)),
                             head='wide key (raw three embeddings + relu(phi)), ridge 0.01',
                             front='single-frame robust bilinear texture suppression',
                             wide='per-span head loaded into core.WideMJEPA (wide_s{seed}.pt)'), 'runs': []}
    for row in [next(r for r in json.loads((SOURCE / 'scores.json').read_text(encoding='utf-8'))['runs']
                     if r.get('checkpoint') == f'signed_s{s}.pt') for s in SEEDS]:
        path = SOURCE / row['checkpoint']
        assert digest(path) == row['sha256']
        m, hz, mode, skip = load(path)
        m.requires_grad_(False)
        assert hz == SHORT and mode == 'signed' and skip
        seed = row['seed']
        heads, linear = fit_head(m, seed)
        head = out / f'head_s{seed}.pt'
        torch.save({'shared': heads['shared'].cpu(), 'per': [h.cpu() for h in heads['per']],
                    'seed': seed, 'horizons': SHORT}, head)
        # 正式路径：同一组末层装进 WideMJEPA，存成单文件检查点，并确认读回后预测逐位相同。
        wide = WideMJEPA.from_base(m).set_head(heads['per'])
        wide_path = out / f'wide_s{seed}.pt'
        torch.save(dict(model=wide.state_dict(), horizons=SHORT, mode='signed', seed=seed,
                        parent_sha256=row['sha256']), wide_path)
        probe = torch.rand(16, 3, 1, 64, 64, generator=torch.Generator().manual_seed(seed)).to(DEV)
        probe = list(m.encode(probe.flatten(0, 1)).unflatten(0, (16, 3)).unbind(1))
        assert torch.equal(WideMJEPA.load(wide_path, DEV).predict_from_past(probe), wide.predict_from_past(probe))
        wide_digest = digest(wide_path)
        for name, weights, on in (('shared', heads['shared'], False), ('shared', heads['shared'], True),
                                  ('per', heads['per'], True), ('wide', wide, True)):
            clean_read, matched_read = readout(m, 0., on), readout(m, .15, on)
            tests = {task + suffix: holdout(m, weights, linear, clean_read, task, TEST + 2 * i + j, bool(j), on)
                     for i, task in enumerate(TASKS) for j, suffix in enumerate(('', '_one'))}
            transfer = {f'mu={mu},bg={bg}': stress(m, weights, linear, clean_read,
                                                   matched_read if bg else clean_read, mu, bg, on)
                        for mu, bg in STRESS}
            report['runs'].append({'seed': seed, 'head_kind': name, 'suppress': on, 'tests': tests, 'transfer': transfer,
                                   'head': head.name, 'head_sha256': digest(head),
                                   'wide': wide_path.name, 'wide_sha256': wide_digest})
            print(f'== seed {seed}  头={name}  抑制={on}  {round(time.perf_counter() - start, 1)}s', flush=True)
            for task, rows in tests.items():
                print('  ', task, ' | '.join(
                    f"h{h} model={rows[h]['model']['px']:.3f} lin3={rows[h]['three_frame']['px']:.3f} "
                    f"copy={rows[h]['copy']['px']:.3f} real={rows[h]['real']['px']:.3f}" for h in ('1', '2', '4', '8')),
                    flush=True)
            for env, rows in transfer.items():
                print(f'   {env}: model={rows["model"]["matched_px"]:.3f} lin3={rows["three_frame"]["matched_px"]:.3f} '
                      f'copy={rows["copy"]["matched_px"]:.3f} real={rows["real"]["matched_px"]:.3f}', flush=True)
        report['elapsed_s'] = round(time.perf_counter() - start, 2)
        (out / 'scores.json').write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')


if __name__ == '__main__':
    main(sys.argv[1])
