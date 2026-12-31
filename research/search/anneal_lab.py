"""Internal annealing perturbation lab for breaking Stage-2 manifold into Stage-3 discrete clusters.

Strict constraints:
- Loss remains pure MSE between prediction and EMA target (no regularization terms, no labels).
- Input data is never modified (decoy at full power throughout).
- Only internal weight / EMA-schedule dynamics are perturbed.
"""
import json
import sys
import time
from pathlib import Path
import torch
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score

ROOT = Path(__file__).resolve().parents[2]
from research.search.mech_lab2 import Lab2Runner, build_enc
from research.dynamics.mode_gate_phase_transition import build_gate_world

OW_CACHE = {}


def get_orig_world(beta, ws=4242):
    key = (beta, ws)
    if key not in OW_CACHE:
        gw = build_gate_world('cuda', beta=beta, seed=ws)
        X = gw['base_x'].float()
        bg_c = (X - gw['base_x_nodecoy'].float())
        bg_c = bg_c - bg_c.mean(0)
        _, _, Vt = torch.linalg.svd(bg_c[:20000], full_matrices=False)
        OW_CACHE[key] = dict(X=X, base_x=X, M=gw['M'], D=(bg_c @ Vt[:8].T).contiguous())
    return OW_CACHE[key]


class AnnealRunner(Lab2Runner):
    def __init__(self, *args, **kwargs):
        self.anneal_cfg = kwargs.pop('anneal', {})
        super().__init__(*args, **kwargs)

    def __init_subclass__(cls, **kwargs):
        return super().__init_subclass__(**kwargs)

    # Override init via wrapping _capture so ema_buf exists before capture
    def _capture(self):
        self.ema_buf = torch.tensor(float(self.ema), device=self.device, dtype=torch.float32)
        super()._capture()

    def _body(self):
        self.opt.zero_grad(set_to_none=True)
        max_h = max(self.hors_pool) if self.hors_pool else self.hor
        centers = torch.randint(2000, 43000 - max_h - self.W - self.tw_n, (self.bs,), device=self.device)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            z = self.enc(self._gather_win(centers))
            tz = self._target_latent(centers)
            pk = self.pred(z)
            loss = torch.nn.functional.mse_loss(pk.float(), tz.float())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(self.enc.parameters()) + list(self.pred.parameters()), 5.0)
        self.opt.step()
        with torch.no_grad():
            # dynamic EMA via GPU tensor buffer (readable inside CUDA graph)
            one_minus = 1.0 - self.ema_buf
            for p, tp in zip(self.enc.parameters(), self.tenc.parameters()):
                tp.mul_(self.ema_buf).add_(p.detach() * one_minus)
        self.loss_buf.copy_(loss.detach().float())

    @torch.no_grad()
    def _apply_noise_tenc(self, sigma):
        for tp in self.tenc.parameters():
            s = tp.detach().float().std().clamp_min(1e-6)
            noise = torch.randn_like(tp.float()) * (sigma * s)
            tp.add_(noise.to(tp.dtype))

    @torch.no_grad()
    def _apply_noise_enc(self, sigma):
        for p in self.enc.parameters():
            s = p.detach().float().std().clamp_min(1e-6)
            noise = torch.randn_like(p.float()) * (sigma * s)
            p.add_(noise.to(p.dtype))

    @torch.no_grad()
    def _blend_tenc_online(self, w_online):
        for p, tp in zip(self.enc.parameters(), self.tenc.parameters()):
            tp.mul_(1.0 - w_online).add_(p.detach(), alpha=w_online)

    def eval_internal_tightness(self):
        # Label-free: KMeans R2 (fraction of variance explained by cluster assignment) + entropy balance
        pos = torch.linspace(55000, 62000, 1024, device=self.device).long()
        Z = self._encode_eval(pos)
        Z = Z - Z.mean(0)
        Zn = Z.cpu().numpy()
        km = KMeans(n_clusters=8, n_init=2, random_state=0).fit(Zn)
        total_ss = float(((Zn - Zn.mean(0)) ** 2).sum())
        r2_km = 1.0 - float(km.inertia_) / max(total_ss, 1e-8)
        import numpy as np
        counts = np.bincount(km.labels_, minlength=8) / len(km.labels_)
        ent = -float((counts[counts > 0] * np.log(counts[counts > 0])).sum()) / np.log(8)
        return round(r2_km, 4), round(ent, 4)

    def run_anneal(self, T, seed, eval_every=2000, start_eval=6000):
        self._reset(seed)
        cfg = self.anneal_cfg
        mode = cfg.get('mode', 'none')
        t_start = int(cfg.get('t_start', 8000))
        period = int(cfg.get('period', 2000))
        burst = int(cfg.get('burst', 300))
        sigma = float(cfg.get('sigma', 0.3))
        ema_low = float(cfg.get('ema_low', 0.9))
        ema_base = float(self.ema)

        trace = []
        t0 = time.time()
        for step in range(1, T + 1):
            # schedule dynamic EMA
            if mode == 'ema_drop' and step >= t_start:
                in_burst = ((step - t_start) % period) < burst
                self.ema_buf.fill_(ema_low if in_burst else ema_base)
            elif mode == 'ema_cycle' and t_start <= step <= int(cfg.get('t_end', T)):
                # cosine cycles between ema_low and ema_base, cooling envelope toward ema_base
                import math
                t_end = int(cfg.get('t_end', T))
                phase = ((step - t_start) % period) / period
                cyc = 0.5 * (1.0 + math.cos(2 * math.pi * phase))  # 1 at start of cycle -> 0 -> 1? use 0..1..0
                cyc = 0.5 * (1.0 - math.cos(2 * math.pi * phase))  # 0 -> 1 -> 0 within each period
                env = 1.0 - 0.5 * ((step - t_start) / max(1, t_end - t_start))  # damp amplitude over cycles
                frac_up = (ema_base - ema_low) * cyc * env
                self.ema_buf.fill_(ema_base - frac_up)
            else:
                self.ema_buf.fill_(ema_base)

            self.g.replay()

            # post-step weight perturbations (outside CUDA graph, no extra loss)
            if mode == 'tenc_noise' and step >= t_start and (step - t_start) % period == 0:
                self._apply_noise_tenc(sigma)
            elif mode == 'tenc_burst_noise' and step >= t_start:
                if ((step - t_start) % period) < burst:
                    self._apply_noise_tenc(sigma / max(burst, 1) * 10.0)
            elif mode == 'enc_noise' and t_start <= step <= int(cfg.get('t_end', T)):
                t_end = int(cfg.get('t_end', T))
                frac = min(1.0, (step - t_start) / max(1, t_end - t_start))
                cur_sig = sigma * (1.0 - frac)  # linear cooling to 0 at t_end, pure MSE quench after
                self._apply_noise_enc(cur_sig)
            elif mode == 'tenc_blend' and step >= t_start and (step - t_start) % period == 0:
                self._blend_tenc_online(sigma)

            if step >= start_eval and (step % eval_every == 0 or step == T):
                m = self.eval_metrics()
                r2km, ent = self.eval_internal_tightness()
                m['km_r2'] = r2km
                m['ent'] = ent
                m['step'] = step
                trace.append(m)

        f = trace[-1]
        torch.cuda.synchronize()
        return dict(final=f, trace=trace, sec=round(time.time() - t0, 1))


def run_anneal_jobs(jobs, out_name='anneal_w1.json'):
    out_p = ROOT / 'results' / 'first_principles' / out_name
    done = json.loads(out_p.read_text(encoding='utf-8')) if out_p.exists() else []
    for i, j in enumerate(jobs):
        # dedup key includes anneal config
        key = (j['kind'], j['beta'], j['T'], j['seed'], json.dumps(j.get('mkw', {}), sort_keys=True), json.dumps(j.get('anneal', {}), sort_keys=True))
        keys_done = {(r['kind'], r['beta'], r['T'], r['seed'], json.dumps(r['mkw'], sort_keys=True), json.dumps(r['anneal'], sort_keys=True)) for r in done}
        if key in keys_done:
            continue
        w = get_orig_world(j['beta'], j.get('ws', 4242)) if j.get('wk', 'orig') == 'orig' else build_am_local(j['beta'])
        runner = AnnealRunner(w, j['kind'], W=j.get('W', 16), dz=64, ema=j.get('ema', 0.99),
                              lr=j.get('lr', 6e-4), hor=j.get('hor', 4), mkw=j.get('mkw', {}), anneal=j.get('anneal', {}))
        r = runner.run_anneal(j['T'], j['seed'], eval_every=j.get('eval_every', 2000), start_eval=j.get('start_eval', 6000))
        row = {**j, 'wk': j.get('wk', 'orig'), 'ws': j.get('ws', 4242), 'final': r['final'], 'trace': r['trace'], 'sec': r['sec']}
        done.append(row)
        out_p.write_text(json.dumps(done, ensure_ascii=False, indent=1), encoding='utf-8')
        tr_s = ' '.join(f"{m['step']//1000}k:{m['km_ari']:.2f}/{m['lin_M']:.2f}" for m in r['trace'])
        print(f"[{len(done)}] {j.get('wk','orig')} {j['kind']} {j.get('anneal',{}).get('mode','none')} cfg={j.get('anneal',{})} | {tr_s} ({r['sec']}s)", flush=True)
    return done


_AM_CACHE = {}


def build_am_local(beta):
    if beta not in _AM_CACHE:
        from research.search.mech_world_v2 import build_am_world
        _AM_CACHE[beta] = build_am_world('cuda', beta=beta)
    return _AM_CACHE[beta]
