"""根问题修复后的完整复验：纹理抑制前端 + 宽钥匙岭回归头。python -m mjepa.solve 新目录名 [来源目录 [头:抑制,...]]
默认来源是 forks_scratch_phys，四组全跑；wide 组走 core.WideMJEPA 的正式路径，权重与 per 组相同，两组数字应当一致。
例：python -m mjepa.solve 新目录名 crossview_aligned_zero_v1 wide:1"""
import argparse
import json
import time
from pathlib import Path

import torch

from mjepa.bgfit import ridge, static, suppress
from mjepa.core import WideMJEPA
from mjepa.forks import ROOT, SHORT, bank, frames, metrics
from mjepa.innovation import SEEDS, TRAIN, digest, load
from mjepa.refit import SOURCE, TASKS, TEST, solve
from mjepa.train import DEV
from mjepa.transfer import center, physics_frames
from mjepa.world import World

STRESS = ((0, 0), (0, .15), (.08, 0), (.08, .15))
VARIANTS = (('shared', False), ('shared', True), ('per', True), ('wide', True))
# 原始三帧始终进入宽钥匙；只有残差头需要在输出端加回当前帧。
RESIDUAL = {'signed': True, 'advance_cross_norm': False}


def context_state(m, past, source_mode):
    """Build the state used by a checkpoint's training route.

    ``signed`` is the historical route.  ``advance_cross_norm`` starts from
    the oldest context frame and applies the same state transition used by
    training, so a three-frame context cannot accidentally fall back to
    ``observe(..., 'signed')``.
    """
    if source_mode == 'signed':
        return m.observe(past, 'signed')
    if source_mode == 'advance_cross_norm':
        state = m.advance(past[0], past[0])
        state = m.advance(state, past[1])
        return m.advance(state, past[2])
    raise ValueError(f'unsupported source mode: {source_mode}')


def aligned_keys(m, past, source_mode):
    """Return the wide-key features for a three-frame context.

    The raw-frame skip connection is shared by both routes.  Only the state
    initialization differs, which keeps the refit head and the formal
    WideMJEPA path on the same feature definition.
    """
    state = context_state(m, past, source_mode)
    hi = torch.arange(len(SHORT), device=state.device).expand(len(state), -1)
    state = state[:, None].expand(-1, len(SHORT), -1)
    base = m.key(state, torch.zeros_like(hi), hi)
    raw = torch.cat(past, -1)[:, None].expand(-1, len(SHORT), -1)
    return torch.cat([raw, base], -1)


def source_rows(source):
    """Find one checkpoint for each required seed and return its route mode."""
    scores = json.loads((source / 'scores.json').read_text(encoding='utf-8'))
    runs = scores.get('runs', [])
    for mode, prefix in (('signed', 'signed_s'), ('advance_cross_norm', 'advance_s')):
        rows = []
        for seed in SEEDS:
            row = next((r for r in runs if r.get('checkpoint') == f'{prefix}{seed}.pt'), None)
            if row is None:
                break
            rows.append(row)
        if len(rows) == len(SEEDS):
            return rows, mode, RESIDUAL[mode]
    raise ValueError(f'{source} must contain signed_s{{0,1,2}}.pt or advance_s{{0,1,2}}.pt')


def clean(x, on):
    if not on:
        return x
    if x.ndim == 5:  # [N,帧,1,64,64]：压平帧维再还原
        return suppress(x.flatten(0, 1)).view(x.shape)
    return suppress(x)


def predict_head(k, heads, c, *, residual=True):
    """k: [N,4,宽]；heads 是共享矩阵或四个分跨度矩阵。"""
    if isinstance(heads, list):
        pred = torch.stack([k[:, j] @ heads[j].T for j in range(len(SHORT))], 1)
    else:
        pred = k @ heads.T
    return c[:, None] + pred if residual else pred


def make_wide(m, weights, source_mode):
    """set_head 默认启用残差；在保存和预测前按来源设置，随 _extra_state 读回。"""
    wide = WideMJEPA.from_base(m).set_head(weights)
    wide.residual = RESIDUAL[source_mode]
    return wide


def predict_model(m, past, heads, c, source_mode):
    """heads 是岭回归权重时走本地头；是装好头的 WideMJEPA 时走 core 的正式路径。两条路应当给出同一组数。"""
    if isinstance(heads, WideMJEPA):
        mode = 'raw' if source_mode == 'advance_cross_norm' else 'signed'
        return heads.predict_from_past(past, mode=mode)
    return predict_head(aligned_keys(m, past, source_mode), heads, c, residual=RESIDUAL[source_mode])


@torch.no_grad()
def fit_head(m, seed, source_mode):
    """冻结编码器，用原训练视频的嵌入解出共享头、分跨度头和三帧线性对照。"""
    parts = [bank(m, TRAIN // 2, 43000 + 2 * seed + i, (-2, -1, 0, *SHORT), task, teacher=True)
             for i, task in enumerate(TASKS)]
    z = {t: torch.cat([p[t] for p in parts]) for t in parts[0]}
    past = [z[t] for t in (-2, -1, 0)]
    targets = torch.stack([z[t] for t in SHORT], 1)
    k = aligned_keys(m, past, source_mode)
    fit_target = targets - z[0][:, None] if RESIDUAL[source_mode] else targets
    heads = {'shared': solve(k, fit_target),
             'per': [solve(k[:, i:i+1], fit_target[:, i:i+1]) for i in range(len(SHORT))]}
    return heads, ridge(torch.cat(past, 1), targets.flatten(1))


@torch.no_grad()
def readout(m, bg, on):
    raw, xy = static(bg, 8192, 834400)
    return ridge(m.target_encode(clean(raw, on)), xy)


@torch.no_grad()
def holdout(m, heads, linear, read, task, seed, one_ball, on, source_mode):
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
    preds = {'model': predict_model(m, [a, b, c], heads, c, source_mode),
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
def stress(m, heads, linear, clean_read, matched_read, mu, bg, on, source_mode):
    blocks = []
    for obs, future, xy in physics_frames(mu, bg, TEST + 10):
        obs, future = clean(obs, on), clean(future, on)
        past = m.encode(obs.flatten(0, 1)).view(len(obs), 3, -1)
        lin = linear(past.flatten(1)).view(len(obs), 4, -1)[:, SHORT.index(4)]
        model = predict_model(m, list(past.unbind(1)), heads, past[:, 2], source_mode)[:, SHORT.index(4)]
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


def main(dest, source=None, variants=None):
    if not dest or Path(dest).name != dest or dest in ('.', '..'):
        raise ValueError(dest)
    source = ROOT / source if isinstance(source, str) else source or SOURCE
    rows, source_mode, source_skip = source_rows(source)
    torch.set_num_threads(2)
    out = ROOT / dest
    out.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    report = {'config': dict(source=source.name, source_mode=source_mode, source_skip=source_skip,
                             head_residual=RESIDUAL[source_mode],
                             context_init='advance over [-2,-1,0]' if source_mode == 'advance_cross_norm' else 'signed observe',
                             seeds=SEEDS, stress=STRESS, test_seeds=list(range(TEST, TEST + 4)),
                             head='wide key (raw three embeddings + relu(phi)), ridge 0.01',
                             front='single-frame robust bilinear texture suppression',
                             wide='per-span head loaded into core.WideMJEPA (wide_s{seed}.pt)',
                             variants=[list(v) for v in (VARIANTS if variants is None else variants)]), 'runs': []}
    for row in rows:
        path = source / row['checkpoint']
        if row.get('sha256'):
            assert digest(path) == row['sha256']
        m, hz, mode, skip = load(path)
        m.requires_grad_(False)
        assert hz == SHORT and mode == source_mode and skip == source_skip
        seed = row['seed']
        heads, linear = fit_head(m, seed, source_mode)
        head = out / f'head_s{seed}.pt'
        torch.save({'shared': heads['shared'].cpu(), 'per': [h.cpu() for h in heads['per']],
                    'seed': seed, 'horizons': SHORT, 'source_mode': source_mode,
                    'residual': RESIDUAL[source_mode]}, head)
        # 正式路径：同一组末层装进 WideMJEPA，存成单文件检查点，并确认读回后预测逐位相同。
        wide = make_wide(m, heads['per'], source_mode)
        wide_path = out / f'wide_s{seed}.pt'
        torch.save(dict(model=wide.state_dict(), horizons=SHORT, mode=source_mode, skip=source_skip,
                        context_init=report['config']['context_init'], seed=seed,
                        parent_sha256=row.get('sha256')), wide_path)
        probe = torch.rand(16, 3, 1, 64, 64, generator=torch.Generator().manual_seed(seed)).to(DEV)
        probe = list(m.encode(probe.flatten(0, 1)).unflatten(0, (16, 3)).unbind(1))
        wide_mode = 'raw' if source_mode == 'advance_cross_norm' else 'signed'
        restored_wide = WideMJEPA.load(wide_path, DEV)
        assert restored_wide.residual == source_skip
        restored_pred = restored_wide.predict_from_past(probe, mode=wide_mode)
        assert torch.equal(restored_pred, wide.predict_from_past(probe, mode=wide_mode))
        local_pred = predict_model(m, probe, heads['per'], probe[-1], source_mode)
        torch.testing.assert_close(restored_pred, local_pred, atol=5e-5, rtol=1e-5)
        wide_digest = digest(wide_path)
        for name, on in (VARIANTS if variants is None else variants):
            weights = wide if name == 'wide' else heads[name]
            clean_read, matched_read = readout(m, 0., on), readout(m, .15, on)
            tests = {task + suffix: holdout(m, weights, linear, clean_read, task, TEST + 2 * i + j, bool(j), on,
                                            source_mode)
                     for i, task in enumerate(TASKS) for j, suffix in enumerate(('', '_one'))}
            transfer = {f'mu={mu},bg={bg}': stress(m, weights, linear, clean_read,
                                                   matched_read if bg else clean_read, mu, bg, on, source_mode)
                        for mu, bg in STRESS}
            report['runs'].append({'seed': seed, 'head_kind': name, 'suppress': on, 'tests': tests, 'transfer': transfer,
                                   'head': head.name, 'head_sha256': digest(head),
                                   'wide': wide_path.name, 'wide_sha256': wide_digest,
                                   'source_mode': source_mode, 'context_init': report['config']['context_init']})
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dest', help='results 下未使用的新目录名')
    parser.add_argument('source', nargs='?', help='检查点来源目录')
    parser.add_argument('variants', nargs='?', help='例如 per:1,wide:1')
    args = parser.parse_args()
    variants = None
    if args.variants is not None:
        variants = []
        for item in args.variants.split(','):
            name, _, flag = item.partition(':')
            if name not in ('shared', 'per', 'wide') or flag not in ('0', '1'):
                parser.error(f'无效的头:抑制组合：{item}')
            variants.append((name, flag == '1'))
    main(args.dest, args.source, variants)
