"""CNN-JEPA on real MNIST images: masked-image latent prediction with EMA target.

Online encoder sees the real image with one random quadrant zeroed out; predictor
predicts the EMA target encoder's embedding of the clean image. VICReg on the
online clean-image embedding prevents collapse. Labels are only used for the
frozen linear probe after self-supervised training.
"""
import argparse, json, os, sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from warp import vicreg_loss
from real_image_jepa import load_mnist, probe_accuracy, effective_rank


class ConvEncoder(nn.Module):
    def __init__(self, d=128):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.GroupNorm(8, 32), nn.GELU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.GroupNorm(8, 64), nn.GELU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.GroupNorm(8, 128), nn.GELU(), nn.AdaptiveAvgPool2d(1),
            nn.Flatten(), nn.Linear(128, d),
        )
        self.norm = nn.LayerNorm(d)

    def forward(self, x):
        return self.norm(self.conv(x))


class CNNJEPA(nn.Module):
    def __init__(self, d=128, hidden=256, ema=0.996):
        super().__init__()
        self.ema = ema
        self.online = ConvEncoder(d)
        self.target = ConvEncoder(d)
        self.target.load_state_dict(self.online.state_dict())
        for p in self.target.parameters():
            p.requires_grad_(False)
        self.predictor = nn.Sequential(nn.Linear(d + 4, hidden), nn.GELU(), nn.Linear(hidden, d))
        self.pred_norm = nn.LayerNorm(d)

    @torch.no_grad()
    def update_target(self):
        for po, pt in zip(self.online.parameters(), self.target.parameters()):
            pt.mul_(self.ema).add_(po, alpha=1 - self.ema)

    def forward(self, x, x_masked, mask_ids):
        z_ctx = self.online(x_masked)
        with torch.no_grad():
            z_tgt = self.target(x)
        z_clean = self.online(x)
        onehot = F.one_hot(mask_ids, 4).float()
        pred = self.pred_norm(self.predictor(torch.cat([z_ctx, onehot], dim=-1)))
        return pred, z_tgt, z_clean


def mask_quadrant(x, ids):
    out = x.clone()
    top = (ids // 2) * 14; left = (ids % 2) * 14
    for i in range(len(x)):
        out[i, :, int(top[i]):int(top[i]) + 14, int(left[i]):int(left[i]) + 14] = 0.0
    return out


def train_cnn_jepa(model, x_unlabeled, args, seed=0):
    torch.manual_seed(seed)
    n = len(x_unlabeled); bs = args.batch
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    steps = max(1, n // bs) * args.epochs
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    rng = np.random.default_rng(seed)
    hist = []; t0 = time.time(); step = 0
    for ep in range(args.epochs):
        perm = torch.as_tensor(rng.permutation(n)); model.train()
        tot = {'loss': 0., 'jepa': 0., 'reg': 0., 'n': 0}
        for s in range(0, n - bs + 1, bs):
            idx = perm[s:s + bs]
            x = x_unlabeled[idx]
            ids = torch.randint(0, 4, (len(idx),))
            xm = mask_quadrant(x, ids)
            pred, zt, zc = model(x, xm, ids)
            jepa = F.mse_loss(pred, zt.detach())
            reg = vicreg_loss(zc)
            loss = jepa + args.reg_weight * reg
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step(); sched.step(); model.update_target()
            tot['loss'] += loss.item(); tot['jepa'] += jepa.item(); tot['reg'] += reg.item(); tot['n'] += 1; step += 1
        rec = {'epoch': ep + 1, 'loss': tot['loss']/tot['n'], 'jepa': tot['jepa']/tot['n'], 'reg': tot['reg']/tot['n'], 'elapsed_s': round(time.time()-t0, 1)}
        hist.append(rec)
        print(f"epoch {ep+1:02d}/{args.epochs} loss={rec['loss']:.4f} jepa={rec['jepa']:.4f} reg={rec['reg']:.4f} elapsed={rec['elapsed_s']}s", flush=True)
    return hist


@torch.no_grad()
def extract(model, x, target=False, bs=512):
    enc = model.target if target else model.online
    enc.eval(); out = []
    for i in range(0, len(x), bs):
        out.append(enc(x[i:i+bs]))
    return torch.cat(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=r'G:\AI agent\publish\results\real_mnist_cnn_jepa.json')
    ap.add_argument('--save-model', default=r'G:\AI agent\publish\results\real_mnist_cnn_jepa.pt')
    ap.add_argument('--unlabeled', type=int, default=20000)
    ap.add_argument('--probe-train', type=int, default=10000)
    ap.add_argument('--epochs', type=int, default=20)
    ap.add_argument('--batch', type=int, default=128)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--reg-weight', type=float, default=1.0)
    ap.add_argument('--d', type=int, default=128)
    ap.add_argument('--threads', type=int, default=6)
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()
    torch.set_num_threads(args.threads); torch.manual_seed(args.seed)
    (xtr_all, ytr_all), (xte_all, yte_all) = load_mnist(r'G:\AI agent\data')
    xtr = xtr_all[:args.unlabeled] if args.unlabeled < len(xtr_all) else xtr_all
    idx = torch.randperm(len(xtr_all))[:args.probe_train] if args.probe_train < len(xtr_all) else torch.arange(len(xtr_all))
    xp, yp = xtr_all[idx], ytr_all[idx]; xte, yte = xte_all, yte_all
    model = CNNJEPA(d=args.d)
    params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print('unlabeled', len(xtr), 'params', params, flush=True)
    hist = train_cnn_jepa(model, xtr, args, seed=args.seed)
    ftr = extract(model, xp); fte = extract(model, xte)
    acc = probe_accuracy(ftr, yp, fte, yte, seed=args.seed)
    rank, std = effective_rank(ftr)
    torch.manual_seed(999 + args.seed)
    rand_model = CNNJEPA(d=args.d)
    rand_acc = probe_accuracy(extract(rand_model, xp), yp, extract(rand_model, xte), yte, seed=args.seed)
    raw_acc = probe_accuracy(xp.reshape(len(xp), -1), yp, xte.reshape(len(xte), -1), yte, seed=args.seed)
    result = {'dataset': 'MNIST', 'protocol': 'CNN-JEPA masked-image latent prediction + EMA target + VICReg; frozen linear probe',
              'config': vars(args), 'trainable_params': params, 'history': hist, 'probe_acc': acc,
              'random_init_probe_acc': rand_acc, 'raw_pixel_probe_acc': raw_acc,
              'latent_eff_rank': rank, 'latent_std': std}
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    torch.save({'online': model.online.state_dict(), 'target': model.target.state_dict(),
                'predictor': model.predictor.state_dict(), 'config': vars(args)}, args.save_model)
    with open(args.out, 'w', encoding='utf-8') as f:
        json.dump(result, f, indent=2)
    print(json.dumps({k: result[k] for k in ['probe_acc', 'random_init_probe_acc', 'raw_pixel_probe_acc', 'latent_eff_rank', 'latent_std']}, indent=2), flush=True)


if __name__ == '__main__':
    main()
