"""Real-image self-supervised JEPA on MNIST.

No labels are used to train the representation. Each 28x28 image is split into
four 14x14 patches. The online encoder sees the three visible patches; the
predictor predicts the EMA target encoder's embedding of the held-out patch.
A VICReg or SIGReg anti-collapse loss is applied to full-image pooled features.
After training, a linear probe (labels only here) evaluates the frozen encoder.

Run:
  python research/real_image_jepa.py --unlabeled 10000 --epochs 20 --reg vicreg
"""
import argparse, json, math, os, sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from warp import vicreg_loss
from warp_regularizers import sigreg_loss


def patchify(x):
    # x: (B,1,28,28) -> (B,4,196), row-major quadrant order
    b = x.shape[0]
    return x.reshape(b, 1, 2, 14, 2, 14).permute(0, 2, 4, 1, 3, 5).reshape(b, 4, 196)


class JEPAEncoder(nn.Module):
    def __init__(self, d=64, layers=2, heads=4, ff=128):
        super().__init__()
        self.patch_embed = nn.Linear(196, d)
        self.pos = nn.Parameter(torch.randn(4, d) * 0.02)
        layer = nn.TransformerEncoderLayer(d_model=d, nhead=heads, dim_feedforward=ff, dropout=0.0,
                                           activation='gelu', batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, num_layers=layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)

    def forward(self, patches, ids):
        # patches (B,T,196), ids (B,T) or (T,)
        pe = self.patch_embed(patches)
        if ids.dim() == 1:
            pos = self.pos[ids].unsqueeze(0)
        else:
            pos = self.pos[ids]
        return self.norm(self.enc(pe + pos))


class TinyJEPA(nn.Module):
    def __init__(self, d=64, layers=2, heads=4, ff=128, pred_ff=128, ema=0.996):
        super().__init__()
        self.d = d; self.ema = ema
        self.online = JEPAEncoder(d, layers, heads, ff)
        self.target = JEPAEncoder(d, layers, heads, ff)
        self.target.load_state_dict(self.online.state_dict())
        for p in self.target.parameters():
            p.requires_grad_(False)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, d))
        nn.init.normal_(self.mask_token, std=0.02)
        layer = nn.TransformerEncoderLayer(d_model=d, nhead=heads, dim_feedforward=pred_ff, dropout=0.0,
                                           activation='gelu', batch_first=True, norm_first=True)
        self.pred = nn.TransformerEncoder(layer, num_layers=1, enable_nested_tensor=False)
        self.pred_norm = nn.LayerNorm(d)

    @torch.no_grad()
    def update_target(self):
        for po, pt in zip(self.online.parameters(), self.target.parameters()):
            pt.mul_(self.ema).add_(po, alpha=1 - self.ema)

    def forward(self, patches, targets, ctx_ids):
        b = patches.shape[0]
        ar = torch.arange(b, device=patches.device)
        ctx = patches[ar[:, None], ctx_ids]          # (B,3,196)
        tgt_patch = patches[ar, targets].unsqueeze(1)  # (B,1,196)
        ctx_tokens = self.online(ctx, ctx_ids)        # (B,3,d)
        with torch.no_grad():
            target_tokens = self.target(tgt_patch, targets.view(b, 1))  # (B,1,d)
            target_z = target_tokens[:, 0]
        # predictor: context tokens (attached to online encoder) + learnable target query at target position
        query = self.mask_token + self.online.pos[targets].unsqueeze(1)
        pred_tokens = self.pred(torch.cat([ctx_tokens, query], dim=1))
        pred_z = self.pred_norm(pred_tokens[:, -1])
        # full-view pooled features for anti-collapse
        full_ids = torch.arange(4, device=patches.device).unsqueeze(0).expand(b, 4)
        full_tokens = self.online(patches, full_ids)
        pooled = full_tokens.mean(dim=1)
        return pred_z, target_z, pooled, full_tokens


def load_mnist(root):
    from torchvision import datasets
    tr = datasets.MNIST(root, train=True, download=True)
    te = datasets.MNIST(root, train=False, download=True)
    def as_tensors(ds):
        x = ds.data.float().unsqueeze(1) / 255.0
        x = (x - 0.1307) / 0.3081
        return x, ds.targets.long()
    return as_tensors(tr), as_tensors(te)


def train_jepa(model, x_unlabeled, args, seed=0):
    torch.manual_seed(seed)
    n = len(x_unlabeled); bs = args.batch
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    steps_per_epoch = max(1, n // bs)
    total = steps_per_epoch * args.epochs
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total)
    rng = np.random.default_rng(seed)
    ctx_table = torch.tensor([[j for j in range(4) if j != t] for t in range(4)], dtype=torch.long)
    hist = []
    step = 0; t0 = time.time()
    for ep in range(args.epochs):
        perm = torch.as_tensor(rng.permutation(n))
        model.train()
        tot = {'loss': 0.0, 'jepa': 0.0, 'reg': 0.0, 'n': 0}
        for s in range(steps_per_epoch):
            idx = perm[s * bs:(s + 1) * bs]
            if len(idx) < 2: continue
            patches = patchify(x_unlabeled[idx])
            targets = torch.randint(0, 4, (len(idx),))
            ctx_ids = ctx_table[targets]
            pred, tz, pooled, _ = model(patches, targets, ctx_ids)
            jepa = F.mse_loss(pred, tz.detach())
            # stop-gradient goes to encoder through target creation; predictor gets pred, online gets context/query
            if args.reg == 'vicreg':
                reg = vicreg_loss(pooled)
            elif args.reg == 'sigreg':
                reg = sigreg_loss(pooled, num_proj=128)
            else:
                reg = torch.zeros(())
            loss = jepa + args.reg_weight * reg
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step(); sched.step(); model.update_target()
            tot['loss'] += loss.item(); tot['jepa'] += jepa.item(); tot['reg'] += float(reg.detach()); tot['n'] += 1
            step += 1
        rec = {'epoch': ep + 1, 'loss': tot['loss'] / max(1, tot['n']), 'jepa': tot['jepa'] / max(1, tot['n']),
               'reg': tot['reg'] / max(1, tot['n']), 'elapsed_s': round(time.time() - t0, 1)}
        hist.append(rec)
        print(f"epoch {ep+1:02d}/{args.epochs} loss={rec['loss']:.4f} jepa={rec['jepa']:.4f} reg={rec['reg']:.4f} elapsed={rec['elapsed_s']}s", flush=True)
    return hist


@torch.no_grad()
def extract_features(model, x, bs=512, mode='online'):
    model.eval()
    feats = []
    for i in range(0, len(x), bs):
        p = patchify(x[i:i + bs]); b = len(p)
        enc = model.online if mode == 'online' else model.target
        ids = torch.arange(4).unsqueeze(0).expand(b, 4)
        toks = enc(p, ids)
        feats.append(toks.mean(1))
    return torch.cat(feats, 0)


def probe_accuracy(feats_tr, y_tr, feats_te, y_te, seed=0, epochs=300):
    torch.manual_seed(seed)
    mu = feats_tr.mean(0, keepdim=True); sd = feats_tr.std(0, keepdim=True).clamp_min(1e-5)
    xtr = (feats_tr - mu) / sd; xte = (feats_te - mu) / sd
    d = xtr.shape[1]
    clf = nn.Linear(d, 10)
    opt = torch.optim.AdamW(clf.parameters(), lr=1e-2, weight_decay=1e-3)
    n = len(xtr); bs = min(256, n)
    for _ in range(epochs):
        perm = torch.randperm(n)[:bs] if n > bs else torch.randperm(n)
        loss = F.cross_entropy(clf(xtr[perm]), y_tr[perm])
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        acc = (clf(xte).argmax(1) == y_te).float().mean().item()
    return acc


def effective_rank(feats):
    z = feats - feats.mean(0, keepdim=True)
    sv = torch.linalg.svdvals(z); p = sv / sv.sum()
    return float(torch.exp(-(p * (p + 1e-12).log()).sum())), float(z.std(0).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-root', default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data'))
    ap.add_argument('--out', default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results', 'real_mnist_jepa.json'))
    ap.add_argument('--unlabeled', type=int, default=10000)
    ap.add_argument('--probe-train', type=int, default=10000)
    ap.add_argument('--test', type=int, default=10000)
    ap.add_argument('--epochs', type=int, default=20)
    ap.add_argument('--batch', type=int, default=128)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--reg', choices=['vicreg', 'sigreg', 'none'], default='vicreg')
    ap.add_argument('--reg-weight', type=float, default=1.0)
    ap.add_argument('--d', type=int, default=64)
    ap.add_argument('--layers', type=int, default=2)
    ap.add_argument('--threads', type=int, default=6)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--save-model', default='')
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    (xtr_all, ytr_all), (xte_all, yte_all) = load_mnist(args.data_root)
    xtr = xtr_all[:args.unlabeled] if args.unlabeled < len(xtr_all) else xtr_all
    # choose unlabeled subset reproducibly (use first N; labels unused in training)
    probe_idx = torch.randperm(len(xtr_all))[:args.probe_train] if args.probe_train < len(xtr_all) else torch.arange(len(xtr_all))
    xp, yp = xtr_all[probe_idx], ytr_all[probe_idx]
    xte, yte = xte_all[:args.test], yte_all[:args.test]
    print(f'unlabeled train={len(xtr)} probe train={len(xp)} test={len(xte)} device=CPU threads={args.threads}', flush=True)
    model = TinyJEPA(d=args.d, layers=args.layers)
    print('trainable params:', sum(p.numel() for p in model.parameters() if p.requires_grad), flush=True)
    hist = train_jepa(model, xtr, args, seed=args.seed)
    ftr = extract_features(model, xp); fte = extract_features(model, xte)
    acc = probe_accuracy(ftr, yp, fte, yte, seed=args.seed)
    rank, std = effective_rank(ftr)
    # random-init control with same architecture and identical probe split
    torch.manual_seed(999 + args.seed)
    rand_model = TinyJEPA(d=args.d, layers=args.layers)
    rftr = extract_features(rand_model, xp); rfte = extract_features(rand_model, xte)
    rand_acc = probe_accuracy(rftr, yp, rfte, yte, seed=args.seed)
    # raw pixel logistic baseline
    raw_tr = xp.reshape(len(xp), -1); raw_te = xte.reshape(len(xte), -1)
    raw_acc = probe_accuracy(raw_tr, yp, raw_te, yte, seed=args.seed, epochs=300)
    result = {'dataset': 'MNIST', 'protocol': 'masked-patch JEPA self-supervised; frozen linear probe',
              'config': vars(args), 'trainable_params': sum(p.numel() for p in model.parameters() if p.requires_grad),
              'history': hist, 'probe_acc': acc, 'random_init_probe_acc': rand_acc,
              'raw_pixel_probe_acc': raw_acc, 'latent_eff_rank': rank, 'latent_std': std}
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    if args.save_model:
        os.makedirs(os.path.dirname(args.save_model), exist_ok=True)
        torch.save({'online': model.online.state_dict(), 'target': model.target.state_dict(),
                    'config': vars(args)}, args.save_model)
        print('saved model', args.save_model, flush=True)
    with open(args.out, 'w', encoding='utf-8') as f:
        json.dump(result, f, indent=2)
    print(json.dumps({k: result[k] for k in ['dataset', 'config', 'trainable_params', 'probe_acc', 'random_init_probe_acc', 'raw_pixel_probe_acc', 'latent_eff_rank', 'latent_std']}, indent=2, default=str), flush=True)
    print('saved', args.out, flush=True)


if __name__ == '__main__':
    main()
