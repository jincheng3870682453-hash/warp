"""Gradient-shaped codebook JEPA (pure MSE prediction loss, zero auxiliary codebook/commitment losses)."""
import copy
import json
import sys
import time
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'research'))
from mech_lab2 import build_enc, get_world, Lab2Runner, OUT_DIR


class SVQRunner(Lab2Runner):
    def __init__(self, world, base_kind='corr2', W=16, dh=32, K_cb=32, tau=0.05, mode='ste',
                 ema=0.99, lr=6e-4, wd=0.0, hor=4, bs=128, mkw=None):
        self.world = world
        self.X = world['X']
        self.kind = 'svq_' + base_kind
        self.W = W
        self.dz = dh
        self.dh = dh
        self.hor = hor
        self.bs = bs
        self.ema = ema
        self.lr = lr
        self.mkw = dict(mkw or {})
        self.base_kind = base_kind
        self.K_cb = K_cb
        self.tau = tau
        self.vq_mode = mode  # 'ste' (hard assignment forward, grad to both) or 'soft' (soft weights forward)
        self.is_vq = False
        self.is_svq = True
        self.device = world['X'].device
        torch.backends.cuda.matmul.allow_tf32 = True
        self.in_dim = W * 128
        self.enc = build_enc(base_kind, self.in_dim, W, dh, self.mkw).to(self.device)
        self.pred = nn.Sequential(nn.Linear(dh, 256), nn.SiLU(), nn.Linear(256, dh)).to(self.device)
        self.tenc = copy.deepcopy(self.enc).to(self.device)
        for p in self.tenc.parameters():
            p.requires_grad_(False)
        self.emb_p = nn.Parameter(torch.randn(K_cb, dh, device=self.device) * (1.0 / (dh ** 0.5)))
        params = list(self.enc.parameters()) + list(self.pred.parameters()) + [self.emb_p]
        self.opt = torch.optim.AdamW(params, lr=lr, weight_decay=wd, capturable=True, foreach=True)
        self.loss_buf = torch.zeros((), device=self.device)
        self.off_buf = torch.arange(W - 1, -1, -1, device=self.device, dtype=torch.long)
        tw = int(self.mkw.get('tw', 1))
        rho_t = float(self.mkw.get('rho_t', 0.8))
        wtw = torch.tensor([rho_t ** j for j in range(tw)], dtype=torch.float32)
        self.tw_wts = (wtw / wtw.sum()).to(self.device)
        self.tw_n = tw
        self.hors_pool = None
        self.hor_table = None
        self._capture()

    def _reset(self, seed):
        torch.manual_seed(seed * 1000 + 101)
        for m in [self.enc, self.pred]:
            for mod in m.modules():
                if isinstance(mod, (nn.Linear, nn.Conv1d)):
                    mod.reset_parameters()
        torch.manual_seed(seed * 1000 + 777)
        with torch.no_grad():
            self.emb_p.copy_(torch.randn_like(self.emb_p) * (1.0 / (self.dh ** 0.5)))
        self.tenc.load_state_dict(self.enc.state_dict())
        for st in self.opt.state.values():
            for k, v in st.items():
                if torch.is_tensor(v):
                    v.zero_()

    def _body(self):
        self.opt.zero_grad(set_to_none=True)
        max_h = max(self.hors_pool) if self.hors_pool else self.hor
        centers = torch.randint(2000, 43000 - max_h - self.W - self.tw_n, (self.bs,), device=self.device)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            ze = self.enc(self._gather_win(centers)).float()
            e_norm = F.normalize(self.emb_p, dim=-1) if self.mkw.get('cos', True) else self.emb_p
            z_norm = F.normalize(ze, dim=-1) if self.mkw.get('cos', True) else ze
            sim = z_norm @ e_norm.T
            d = 1.0 - sim if self.mkw.get('cos', True) else torch.cdist(ze, self.emb_p).pow(2)
            w = F.softmax(-d / self.tau, dim=-1)
            if self.vq_mode == 'ste':
                zq = w @ self.emb_p  # smooth value used only in detached target below? use hard for forward:
                idx_h = d.argmin(dim=-1)
                z_hard = self.emb_p[idx_h]
                # forward value is hard code vector; gradient flows to encoder ze and codebook emb_p
                z_in = z_hard.detach() + (ze - ze.detach()) + (z_hard - z_hard.detach())
            else:
                z_in = w @ self.emb_p
            tz = self._target_latent(centers)
            pk = self.pred(z_in)
            loss = F.mse_loss(pk.float(), tz.float())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(self.enc.parameters()) + list(self.pred.parameters()) + [self.emb_p], 5.0)
        self.opt.step()
        with torch.no_grad():
            for p, tp in zip(self.enc.parameters(), self.tenc.parameters()):
                tp.mul_(self.ema).add_(p.detach(), alpha=1.0 - self.ema)
        self.loss_buf.copy_(loss.detach().float())

    def _assign_codes(self, pos):
        with torch.no_grad():
            ze = torch.cat([self.enc(self._gather_win(pos[i:i+512])).float() for i in range(0, len(pos), 512)], dim=0)
            e_norm = F.normalize(self.emb_p, dim=-1) if self.mkw.get('cos', True) else self.emb_p
            z_norm = F.normalize(ze, dim=-1) if self.mkw.get('cos', True) else ze
            return (z_norm @ e_norm.T).argmax(-1)

    def eval_metrics(self):
        out = super().eval_metrics()
        pos = torch.linspace(55000, 62000, 2048, device=self.device).long()
        codes = self._assign_codes(pos).cpu().numpy()
        y = self.world['M'][pos].cpu().numpy()
        out['code_ari_direct'] = round(float(adjusted_rand_score(y, codes)), 4)
        out['code_used'] = int(len(set(codes.tolist())))
        # Gini / max share to detect codebook collapse
        bc = torch.bincount(torch.tensor(codes), minlength=self.K_cb).float() / len(codes)
        out['code_max_share'] = round(float(bc.max()), 3)
        return out


def run_svq(jobs, out_name='svq_results.json', tag='svq'):
    out_p = OUT_DIR / out_name
    done = json.loads(out_p.read_text(encoding='utf-8')) if out_p.exists() else []
    done_keys = {(r['kind'], r['beta'], r['ws'], r['T'], r['seed'], json.dumps(r['kw'], sort_keys=True)) for r in done}
    for i, j in enumerate(jobs):
        beta = j['beta']
        ws = j.get('ws', 4242)
        wk = j.get('wk', 'am')
        kw = dict(base_kind=j['base_kind'], W=j.get('W', 16), dh=j.get('dh', 32), K_cb=j.get('K_cb', 32),
                  tau=j.get('tau', 0.05), mode=j.get('mode', 'ste'), ema=j.get('ema', 0.99),
                  lr=j.get('lr', 6e-4), hor=j.get('hor', 4), mkw=j.get('mkw', {}))
        key = ('svq_' + j['base_kind'], beta, ws, j['T'], j['seed'], json.dumps({k: v for k, v in kw.items() if k != 'base_kind'}, sort_keys=True))
        # use full kw including base_kind
        key = (j['base_kind'], beta, ws, j['T'], j['seed'], json.dumps(kw, sort_keys=True), wk)
        full_keys = {(r['base_kind'], r['beta'], r.get('ws', 4242), r['T'], r['seed'], json.dumps(r['kw'], sort_keys=True), r.get('wk', 'am')) for r in done}
        if key in full_keys:
            continue
        if wk == 'am':
            w = get_world(beta, ws)
        else:
            from mode_gate_phase_transition import build_gate_world
            gw = build_gate_world('cuda', beta=beta, seed=ws)
            X = gw['base_x'].float()
            bg_c = (X - gw['base_x_nodecoy'].float())
            bg_c = bg_c - bg_c.mean(0)
            _, _, Vt = torch.linalg.svd(bg_c[:20000], full_matrices=False)
            w = dict(X=X, base_x=X, M=gw['M'], D=(bg_c @ Vt[:8].T).contiguous())
        runner = SVQRunner(w, **kw)
        r = runner.run_job(j['T'], j['seed'], j.get('milestones', ()))
        row = dict(base_kind=j['base_kind'], beta=beta, ws=ws, wk=wk, T=j['T'], seed=j['seed'], kw=kw, final=r['final'], trace=r['trace'], sec=r['sec'])
        done.append(row)
        out_p.write_text(json.dumps(done, ensure_ascii=False, indent=1), encoding='utf-8')
        f = r['final']
        print(f"[{len(done)}] {wk} {j['base_kind']:7s} b={beta} K={j.get('K_cb',32)} tau={j.get('tau',0.05)} mode={j.get('mode','ste')} mkw={j.get('mkw',{})} "
              f"| LM={f['lin_M']:.3f} codeARI={f['code_ari_direct']:.3f} used={f['code_used']} maxS={f['code_max_share']:.2f} ({r['sec']}s)", flush=True)
    return done
