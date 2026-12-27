# -*- coding: utf-8 -*-
"""M-JEPA 训练底座：纯嵌入 MSE + EMA 慢老师 + 短期记忆，配套四张考卷。

用法：python -m mjepa.train [训练步数] [种子] [--control]
环境变量：MJEPA_LR、MJEPA_BG_PERSIST、MJEPA_BG_FRESH、MJEPA_EMA
底座训练期间错题本一律不写（保持全 0），错题本只在考卷的适应阶段用无标签经历写入。
"""
import json
import os
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from mjepa.core import MJEPA
from mjepa.world import DEFAULT_VSCALE, SHADE, World

DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
OUT = Path(__file__).resolve().parents[1] / 'results' / 'mjepa_base.json'
LR = float(os.environ.get('MJEPA_LR', 1.5e-3))
BGP = float(os.environ.get('MJEPA_BG_PERSIST', 0.25))
BGF = float(os.environ.get('MJEPA_BG_FRESH', 0.05))
EMA = float(os.environ.get('MJEPA_EMA', 0.99))
MU = float(os.environ.get('MJEPA_MU', 0.05))
HORIZONS = (1, 4, 16, 64)  # 多视野直接跳步预测；没有证实存在固定临界视野。


def train(steps, seed=0, batch=64, length=4, cf=0, memory_on=True):
    torch.manual_seed(seed)
    w = World(mu=MU, seed=seed, bg_persist=BGP, bg_fresh=BGF)
    m = MJEPA(n_hor=len(HORIZONS), memory_on=memory_on).to(DEV)
    params = [p for p in m.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=1e-4)
    t0 = time.time()
    for step in range(1, steps + 1):
        obs, act = w.sample_traj(batch, max(length, max(HORIZONS) + 8), counterfactual=cf)
        n, L = obs.shape[0], obs.shape[1] - 1
        obs = obs.to(DEV, non_blocking=True)
        act = act.to(DEV, non_blocking=True)
        flat = obs.reshape(-1, 1, 64, 64)
        z = m.encode(flat).reshape(n, L + 1, -1)
        zt = m.target_encode(flat).reshape(n, L + 1, -1)
        s = m.advance(z[:, 0], z[:, 0])
        loss, cnt = 0.0, 0
        for t in range(L - max(HORIZONS) + 1):
            for hi, h in enumerate(HORIZONS):
                hh = torch.full((n,), hi, dtype=torch.long, device=DEV)
                loss = loss + m.loss(s, act[:, t], hh, zt[:, t + h], z[:, t + h])
                cnt += 1
            s = m.advance(s, z[:, t + 1])
        loss = loss / cnt
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 2.0)
        opt.step()
        m.ema_update(EMA)
        if step % 500 == 0 or step == steps:
            print(f'  step {step:5d}  loss {float(loss):.5f}  '
                  f'z标准差 {float(z.std()):.3f}  z模长 {float(z.norm(dim=-1).mean()):.2f}  '
                  f'{time.time() - t0:.0f}s', flush=True)
    return m


@torch.no_grad()
def probe_r2(feat, y, regs=(1.0, 10.0, 100.0, 1000.0, 10000.0)):
    """前一半拟合，第三个四分位选正则，最后四分位只测试一次；各目标等权。"""
    n, v = len(feat) // 2, 3 * len(feat) // 4
    if n < 2 or v - n < 2 or len(feat) - v < 2:
        raise ValueError('probe_r2 needs at least 8 samples')
    sd = feat[:n].std(0)
    f = (feat - feat[:n].mean(0)) / sd.clamp_min(1e-3)
    f[:, sd <= 1e-3] = 0
    y = (y - y[:n].mean(0)) / y[:n].std(0).clamp_min(1e-6)
    a = f[:n]
    # 像素维度远大于样本量时用对偶形式，避免构造 4096 阶矩阵。
    dual = a.size(1) > n
    gram = a @ a.T if dual else a.T @ a
    rhs = y[:n] if dual else a.T @ y[:n]
    eye = torch.eye(len(gram), device=a.device, dtype=a.dtype)
    best, weight = float('inf'), None
    for reg in regs:
        w = torch.linalg.solve(gram + reg * eye, rhs)
        if dual:
            w = a.T @ w
        error = float((f[n:v] @ w - y[n:v]).square().mean())
        if error < best:
            best, weight = error, w
    if weight is None:
        raise ValueError('no finite validation score')
    residual = (f[v:] @ weight - y[v:]).square().sum(0)
    total = (y[v:] - y[v:].mean(0)).square().sum(0)
    return float((1 - residual / total.clamp_min(1e-8)).mean())


@torch.no_grad()
def probe_r2_kernel(feat, y, reg=1e-2):
    """非线性核探针（RBF 核脊回归）。三个物体要靠亮度分离，线性探针读不出来，核探针可以。"""
    f = (feat - feat.mean(0)) / feat.std(0).clamp_min(1e-3)
    n = len(f) // 2

    def kern(x, y):
        d = torch.cdist(x, y)
        return torch.exp(-(d / d.median().clamp_min(1e-6)) ** 2)

    alpha = torch.linalg.solve(kern(f[:n], f[:n]) + reg * torch.eye(n, device=f.device),
                              y[:n] - y[:n].mean(0))
    p = kern(f[n:], f[:n]) @ alpha + y[:n].mean(0)
    return float(1 - (y[n:] - p).pow(2).mean() / y[n:].var(0).clamp_min(1e-8).mean())


def moments(st):
    """亮度加权的位置矩和平均速度；原始像素线性探针只作基线。"""
    w = torch.tensor(SHADE, device=st.device).view(1, 3)
    ws = w.sum()
    cx = (w * st[:, :, 0]).sum(1) / ws
    cy = (w * st[:, :, 1]).sum(1) / ws
    dx, dy = st[:, :, 0] - cx[:, None], st[:, :, 1] - cy[:, None]
    pos = torch.stack([cx, cy, (w * dx * dx).sum(1) / ws, (w * dx * dy).sum(1) / ws,
                       (w * dy * dy).sum(1) / ws], 1)
    vel = torch.stack([(w * st[:, :, 2]).sum(1) / ws, (w * st[:, :, 3]).sum(1) / ws], 1)
    return pos, vel


@torch.no_grad()
def rollout_states(m, w, n, warm, K, fixed_act=None):
    """看 warm+1 帧建立状态，然后闭眼推 K 步，返回(第 K 步预测编码, 第 K 步真值状态, 第 K 步真实编码)。"""
    w.reset(n)
    obs, acts, st = [w.render()], [], [w.get_state()]
    for t in range(warm + K):
        a = torch.randint(0, 5, (n,)) if (fixed_act is None or t < warm) else torch.full((n,), fixed_act, dtype=torch.long)
        acts.append(a)
        obs.append(w.step(a))
        st.append(w.get_state())
    o = torch.stack(obs, 1).to(DEV)
    a = torch.stack(acts, 1).to(DEV)
    z = m.encode(o[:, :warm + 1].reshape(-1, 1, 64, 64)).reshape(n, warm + 1, -1)
    s = m.advance(z[:, 0], z[:, 0])
    for t in range(1, warm + 1):
        s = m.advance(s, z[:, t])
    pred = m.rollout(s, a[:, warm:warm + K])[:, -1]
    real = m.encode(o[:, warm + K])
    return pred, st[warm + K].to(DEV).reshape(n, -1), real, o[:, warm + K].reshape(n, -1)


@torch.no_grad()
def experiences(m, w, n, warm=2):
    """采 n 条无标签真实经历：返回(钥匙, 下一帧的慢老师编码)。"""
    w.reset(n)
    obs, acts = [w.render()], []
    for _ in range(warm + 1):
        a = torch.randint(0, 5, (n,))
        acts.append(a)
        obs.append(w.step(a))
    o = torch.stack(obs, 1).to(DEV)
    a = torch.stack(acts, 1).to(DEV)
    z = m.encode(o[:, :warm + 1].reshape(-1, 1, 64, 64)).reshape(n, warm + 1, -1)
    s = m.advance(z[:, 0], z[:, 0])
    for t in range(1, warm + 1):
        s = m.advance(s, z[:, t])
    h0 = torch.zeros(n, dtype=torch.long, device=DEV)
    return m.key(s, a[:, warm], h0), m.target_encode(o[:, warm + 1])


@torch.no_grad()
def one_step_err(m, w, n=256):
    k, zt = experiences(m, w, n)
    return float((m.predict_from_key(k) - zt).pow(2).mean())


@torch.no_grad()
def introspect(m, w):
    """看模型内部学到了什么：记忆时间常数、钥匙稀疏度、慢矩阵有效秩。"""
    a = torch.sigmoid(m.logit_a)
    k, _ = experiences(m, w, 256)
    s = torch.linalg.svdvals(m.S0.float())
    return {
        '记忆时间常数A均值': round(float(a.mean()), 4),
        'A最小': round(float(a.min()), 4),
        'A最大': round(float(a.max()), 4),
        '钥匙非零比例': round(float((k > 0).float().mean()), 4),
        'S0有效秩': round(float(s.sum() ** 2 / s.pow(2).sum()), 1),
    }


def exams(m, seed=0, n=1024, n_write=32):
    base = World(mu=MU, seed=seed + 10_000, bg_persist=BGP, bg_fresh=BGF)
    r = {}
    pred, st, real, pix = rollout_states(m, base, n, 2, 5)
    st = st.reshape(n, 3, 4)
    # 无摩擦、盲推期不按动作；预热有动作，撞墙仍会改变速度。
    ip, ist, ireal, _ = rollout_states(m, World(mu=0.0, seed=seed + 31, bg_persist=BGP, bg_fresh=BGF),
                                       n, 2, 5, fixed_act=0)
    ipos, ivel = moments(ist.reshape(n, 3, 4))
    r['惯性_盲推5步无动作_位置矩R2'] = round(probe_r2(ip, ipos), 4)
    r['惯性_盲推5步无动作_速度矩R2'] = round(probe_r2(ip, ivel), 4)
    r['惯性_真实编码_速度矩R2'] = round(probe_r2(ireal, ivel), 4)

    pos, vel = moments(st)
    for tag, feat in (('盲推5步', pred), ('真实编码', real), ('原始像素', pix)):
        r[f'{tag}_位置矩R2'] = round(probe_r2(feat, pos), 4)
        r[f'{tag}_速度矩R2'] = round(probe_r2(feat, vel), 4)
    r['同分布_1步误差'] = round(one_step_err(m, base), 5)
    r['换背景_1步误差'] = round(one_step_err(m, World(mu=MU, seed=seed + 10_000, bg_persist=BGP + 0.15, bg_fresh=BGF)), 5)
    new = World(mu=0.3, seed=seed + 999, bg_persist=BGP, bg_fresh=BGF)
    m.reset_memory()
    r['改规则_写入前'] = round(one_step_err(m, new), 5)
    m.reset_memory()
    test = World(mu=0.3, seed=seed + 555, bg_persist=BGP, bg_fresh=BGF)
    for nw in (n_write, 256):
        m.reset_memory()
        k, zt = experiences(m, new, nw)
        m.write(k, zt, lam=1.0)
        r[f'改规则_写入{nw}条后'] = round(one_step_err(m, test), 5)
    m.reset_memory()
    return r


def main():
    steps = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else 3000
    seed = int(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[2].isdigit() else 0
    OUT.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, mem in (('有记忆', True), ('失忆对照', False)):
        if not mem and '--control' not in sys.argv:
            continue
        print(f'== {name}：{steps} 步，lr={LR} 背景={BGP}/{BGF} ema={EMA} ==', flush=True)
        m = train(steps, seed=seed, memory_on=mem)
        r = exams(m, seed=seed)
        r.update(introspect(m, World(mu=MU, seed=seed + 20_000, bg_persist=BGP, bg_fresh=BGF)))
        torch.save(m.state_dict(), OUT.parent / f'mjepa_{name}.pt')
        r.update(名字=name, 步数=steps, 种子=seed, lr=LR, 背景=BGP, 新噪声=BGF, ema=EMA,
                 mu=MU, vscale=DEFAULT_VSCALE, horizons=HORIZONS, starts=9, batch=64, memory_on=mem,
                 protocol="mjepa-probe-split-v2")
        rows.append(r)
        print(json.dumps(r, ensure_ascii=False), flush=True)
    old = json.loads(OUT.read_text(encoding='utf-8')) if OUT.exists() else []
    OUT.write_text(json.dumps(old + rows, ensure_ascii=False, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
