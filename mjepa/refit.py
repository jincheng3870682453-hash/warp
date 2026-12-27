"""冻结已训练的 M-JEPA，复用原训练视频求解末层。python -m mjepa.refit 新目录名"""
import json
import sys
import time
from pathlib import Path

import torch
from torch import nn

from mjepa.evidence import TASKS, forecast
from mjepa.forks import ROOT, SHORT, bank, frames, metrics
from mjepa.innovation import SEEDS, STEPS, TRAIN, digest, load
from mjepa.scratch import BATCH
from mjepa.train import DEV
from mjepa.transfer import center, physics_frames, ridge
from mjepa.world import World

SOURCE = ROOT / 'forks_scratch_phys'
REG = .01
TEST = 846520


def solve(k, residual):
    """无截距：结果必须能直接替换 S0，不能在推理时另加一层。"""
    x = k.flatten(0, 1).double()
    y = residual.flatten(0, 1).double()
    eye = torch.eye(x.shape[1], device=x.device, dtype=x.dtype)
    w = torch.linalg.solve(x.T @ x + REG * eye, x.T @ y)
    assert torch.isfinite(w).all()
    return w.T.to(k.dtype).contiguous()


def keys(m, past, scaled=False):
    s = m.observe(past, 'signed')
    hi = torch.arange(len(SHORT), device=s.device).expand(len(s), -1)
    s = s[:,None].expand(-1,len(SHORT),-1)
    if scaled:
        # 诊断：跨度调节变化通道的增益，不改变当前帧的尺度。
        gain = (s.new_tensor(SHORT)/4).sqrt()[None,:,None]
        s = torch.cat([s[...,:m.dz], s[...,m.dz:]*gain],-1)
    return m.key(s, torch.zeros_like(hi), hi)


def adam_control(initial, k, residual, seed):
    w = nn.Parameter(initial.clone())
    opt = torch.optim.AdamW([w], lr=.001, weight_decay=1e-4)
    ids = torch.randint(len(k), (STEPS, BATCH), device=DEV,
                        generator=torch.Generator(device=DEV).manual_seed(51000+seed))
    for idx in ids:
        loss = (k[idx] @ w.T - residual[idx]).square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_([w], 2.)
        opt.step()
    return w.detach()


def fit(m, seed):
    # 与 scratch.training_frames 完全相同的随机流、顺序、批次大小和时刻。只用真实未来嵌入监督。
    data = [bank(m, TRAIN//2, 43000+2*seed+i, (-2,-1,0,*SHORT), task, teacher=True)
            for i, task in enumerate(TASKS)]
    z = {t:torch.cat([d[t] for d in data]) for t in data[0]}
    past = [z[t] for t in (-2,-1,0)]
    x = torch.cat(past, 1)
    k = keys(m, past)
    targets = torch.stack([z[t] for t in SHORT], 1)
    residual = targets - z[0][:, None]
    old = m.S0.detach().clone()
    weights = {'original':old, 'adam':adam_control(old, k, residual, seed), 'refit':solve(k,residual)}
    # 只作诊断：给每个跨度独立末层，或直接用三帧线性预测；它们不计入同参数模型。
    separate = [solve(k[:,i:i+1],residual[:,i:i+1]) for i in range(len(SHORT))]
    linear = ridge(x, targets.flatten(1))
    j = SHORT.index(4)
    project = ridge(z[0] + k[:,j] @ old.T, targets[:,j])
    scaled = solve(keys(m,past,scaled=True),residual)
    return weights, separate, linear, project, scaled


def readouts(m, bg=0.):
    # 独立的静态图标定；标签绝不用于更新预测头或选择超参数。
    w = World(seed=834400, vscale=1, bg_persist=bg, bg_fresh=0)
    z, xy = [], []
    for _ in range(32):
        w.reset(256)
        z.append(m.target_encode(w.render().to(DEV)))
        xy.append(center(w))
    z, xy = torch.cat(z), torch.cat(xy)
    torch.manual_seed(11)
    net = nn.Sequential(nn.Linear(m.dz,128), nn.SiLU(), nn.Linear(128,2)).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=.003)
    for _ in range(900):
        ix = torch.randint(len(z), (256,), device=DEV)
        loss = (net(z[ix]) - (xy[ix]-32)/10).square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    net.eval()
    return ridge(z, xy), lambda a: net(a)*10+32


@torch.no_grad()
def evaluate(m, methods, readers, task, seed, one_ball=False):
    w = World(seed=seed, mu=0, e=1, bg_persist=0, bg_fresh=0, vscale=1)
    # 每个分支单独输出预测；只在评分时才用成对关系和真值。
    blocks = []
    for _ in range(4):
        seq = frames(w, 256, (-2,-1,0,*SHORT), task, True, one_ball)
        a, b, c = [next(seq).to(DEV) for _ in range(3)]
        past = [m.encode(x) for x in (a,b,c)]
        current = m.target_encode(c)
        target, truth = [], []
        for img in seq:
            target.append(m.target_encode(img.to(DEV)))
            truth.append(center(w))
        blocks.append([*past, current, torch.stack(target,1), torch.stack(truth,1)])
    a, b, c, now, target, xy = [torch.cat([v.unflatten(0,(2,256)) for v in vs],1).flatten(0,1)
                                for vs in zip(*blocks)]
    weights, separate, linear, project, scaled = methods
    read, mlp = readers
    k = keys(m,[a,b,c])
    base = keys(m,[c,c,c])
    pred = {name:c[:,None]+k@weight.T for name,weight in weights.items()}
    pred['scaled'] = c[:,None]+keys(m,[a,b,c],scaled=True)@scaled.T
    pred['copy'] = now[:,None].expand_as(target)
    pred['three_frame'] = linear(torch.cat([a,b,c],1)).view_as(target)
    pred['separate'] = torch.stack([c+k[:,j]@v.T for j,v in enumerate(separate)],1)
    pred['anchor'] = now[:,None]+(k-base)@weights['original'].T
    # 揭示错误历史是否也能带来改善。加速度组最后两帧完全相同，抹去首帧应退回 50%。
    pred['erase_first'] = c[:,None]+keys(m,[b,b,c])@weights['refit'].T
    output = {}
    for i,t in enumerate(SHORT):
        y = target[:,i]
        candidates = {n:p[:,i] for n,p in pred.items()}
        if t == 4:
            candidates['post'] = project(candidates['original'])
        candidates['real'] = y
        row = {}
        for name,p in candidates.items():
            r = metrics(p.view(2,-1,m.dz), y.view(2,-1,m.dz))
            r['px'] = float((read(p)-xy[:,i]).square().mean().sqrt())
            r['mlp_px'] = float((mlp(p)-xy[:,i]).square().mean().sqrt())
            row[name] = r
        assert row['copy']['choice'] == .5
        if task == 'acceleration':
            assert row['erase_first']['choice'] == .5
        output[str(t)] = row
    return output


@torch.no_grad()
def stress(m, fresh, methods, clean_read, matched_read, mu, bg):
    # 不在新环境重训预测器。分别用干净/相同背景分布的独立静态图标定，分离读出器偏移。
    blocks = []
    for obs, future, xy in physics_frames(mu,bg,TEST+10):
        past = m.encode(obs.flatten(0,1)).view(len(obs),3,-1)
        linear = methods[2](past.flatten(1)).view(len(obs),4,-1)[:,SHORT.index(4)]
        parts = [m.target_encode(future), m.target_encode(obs[:,2]), linear,
                 forecast(m,obs,'signed','direct')[4], forecast(fresh,obs,'signed','direct')[4], xy]
        blocks.append([p.view(2,-1,p.shape[-1]) for p in parts])
    values = [torch.cat(v,1) for v in zip(*blocks)]
    result = {}
    for name,p in zip(('real','copy','three_frame','original','refit'),values[:-1]):
        r = metrics(p,values[0])
        for label, reader in [('clean_px',clean_read), ('matched_px',matched_read)]:
            r[label] = float((reader(p)-values[-1]).square().mean().sqrt())
        result[name] = r
    assert result['copy']['choice']==.5 and result['real']['equal_target_pairs']==0
    return result


def check():
    gen = torch.Generator().manual_seed(7)
    x = torch.randn(64,4,9,generator=gen)
    w = torch.randn(3,9,generator=gen)
    y = x @ w.T
    assert torch.allclose(solve(x,y), w, atol=.0003)
    assert solve(x*0,y).count_nonzero()==0
    assert torch.allclose(solve(x.flip(1),y.flip(1)), solve(x,y))


def main(dest):
    if not dest or Path(dest).name != dest or dest in ('.','..'):
        raise ValueError(dest)
    torch.set_num_threads(2)
    check()
    out = ROOT / dest
    out.mkdir(parents=True,exist_ok=False)
    start = time.perf_counter()
    source = json.loads((SOURCE/'scores.json').read_text(encoding='utf-8'))
    cfg = dict(source=SOURCE.name, seeds=SEEDS, observations=TRAIN, horizons=SHORT, ridge=REG,
               test_seeds=list(range(TEST,TEST+4)), pairs_per_test=1024, readout_seed=834400,
               replay='same scratch data and frozen EMA targets; only S0 changes',
               adam_steps=STEPS, mlp_steps=900, torch=str(torch.__version__), script=digest(Path(__file__)),
               stress_seed=TEST+10, stress_pairs=2048, stress_mu=[0,.08], stress_bg=[0,.15],
               device=torch.cuda.get_device_name() if DEV=='cuda' else DEV)
    result = {'config':cfg, 'runs':[]}
    for seed in SEEDS:
        src = SOURCE/f'signed_s{seed}.pt'
        row = next(r for r in source['runs'] if r.get('checkpoint')==src.name)
        assert digest(src)==row['sha256']
        m,hz,mode,skip=load(src)
        m.requires_grad_(False)
        assert mode=='signed' and skip and hz==SHORT and m.Fmem.count_nonzero()==0
        methods = fit(m, seed)
        readers = readouts(m)
        tests = {task+suffix:evaluate(m,methods,readers,task,TEST+2*i+j,bool(j))
                 for i,task in enumerate(TASKS) for j,suffix in enumerate(('', '_one'))}
        data = torch.load(src,map_location='cpu',weights_only=True)
        data['model']['S0'] = methods[0]['refit'].cpu()
        data['refit'] = dict(cfg, parent_sha256=row['sha256'])
        path = out/src.name
        torch.save(data,path)
        fresh,_,_,_=load(path)
        assert [n for n,p in fresh.state_dict().items() if not torch.equal(p,m.state_dict()[n])] == ['S0']
        x = torch.rand(16,3,1,64,64,device=DEV)
        past = m.encode(x.flatten(0,1)).unflatten(0,(16,3)).unbind(1)
        expected = past[-1][:,None]+keys(m,past)@methods[0]['refit'].T
        actual = torch.stack(list(forecast(fresh,x,'signed','direct').values()),1)
        assert torch.allclose(expected,actual,atol=1e-6)
        textured = readouts(m,.15)[0]
        transfer = {f'mu={mu},bg={bg}':stress(m,fresh,methods,readers[0],textured if bg else readers[0],mu,bg)
                    for mu in cfg['stress_mu'] for bg in cfg['stress_bg']}
        result['runs'].append(dict(seed=seed, tests=tests, transfer=transfer,
                                   checkpoint=path.name, sha256=digest(path)))
        result['elapsed_s'] = round(time.perf_counter()-start,2)
        (out/'scores.json').write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8')
        print(seed, result['elapsed_s'], {k:{key:round(r['px'],3) for key,r in tests[k]['4'].items()}
                                         for k in TASKS}, flush=True)


if __name__=='__main__':
    main(sys.argv[1])
