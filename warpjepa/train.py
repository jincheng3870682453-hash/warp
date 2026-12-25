"""Training / evaluation loops for OmniJEPA."""
import json, os, time
import torch
import torch.nn.functional as F
from .data import SyntheticMultimodalDataset, make_batch, load_torch_dataset
from .model import build_model, count_params, MODALITIES


def _dataset(cfg, split):
    if cfg.get('data_path'):
        return load_torch_dataset(cfg['data_path'])
    n = cfg.get('n_train', 512) if split == 'train' else cfg.get('n_eval', 200)
    seed = cfg.get('seed', 0) if split == 'train' else cfg.get('seed', 0) + 999
    return SyntheticMultimodalDataset(n=n, seed=seed, vocab=cfg.get('vocab', 64), seq_len=cfg.get('seq_len', 8),
                                      audio_len=cfg.get('audio_len', 400),
                                      prototype_seed=cfg.get('prototype_seed', 12345),
                                      prototype_shared=cfg.get('prototype_shared', True))


def cross_modal_nce(preds, targets, temp=0.1, mode='instance'):
    """Symmetric InfoNCE across predicted and target latents.

    mode='instance' uses hard diagonal indices (legacy). With few semantic classes and a
    large batch, different samples of the same class are pushed apart as false negatives.
    mode='soft_target' replaces hard labels with a similarity kernel computed on detached
    target-encoder embeddings (label-free soft positives).
    """
    nce_terms = []
    bsz = next(iter(preds.values())).shape[0] if preds else 0
    for key, pred in preds.items():
        dst = key.split('->')[1]
        a = F.normalize(pred, dim=-1); b = F.normalize(targets[dst].detach(), dim=-1)
        if mode == 'soft_target':
            logits = a @ b.T / temp
            with torch.no_grad():
                w = torch.softmax((b @ b.T) / (temp * 0.5), dim=1)
            nce_terms.append(0.5 * (-(w * F.log_softmax(logits, dim=1)).sum(1)).mean() +
                             0.5 * (-(w * F.log_softmax(logits.T, dim=1)).sum(1)).mean())
        else:
            logits = a @ b.T / temp
            labels = torch.arange(bsz, device=pred.device)
            nce_terms.append(0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)))
    if not nce_terms:
        return torch.zeros(())
    return torch.stack(nce_terms).mean()


def train(cfg, resume=None):
    torch.manual_seed(cfg.get('seed', 0))
    torch.set_num_threads(cfg.get('threads', 4))
    model = build_model(d=cfg.get('d', 64), vocab=cfg.get('vocab', 64), ema=cfg.get('ema', 0.996))
    if resume:
        ck = load_checkpoint(resume, model)
        print('resumed from', resume, 'step', ck.get('step', 0), flush=True)
    ds = _dataset(cfg, 'train')
    n = len(ds); bs = min(cfg.get('batch', 64), n)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.get('lr', 1e-3), weight_decay=1e-4)
    epochs = cfg.get('epochs', 5); steps = max(1, n // bs) * epochs
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    reg_w = cfg.get('reg_weight', 0.5)
    nce_w = cfg.get('nce_weight', 1.0); temp = cfg.get('temperature', 0.1)
    history = []; t0 = time.time(); step = 0
    for ep in range(epochs):
        perm = torch.randperm(n); tot = {'loss': 0., 'jepa': 0., 'vicreg': 0., 'nce': 0., 'n': 0}
        model.train()
        for s in range(0, n - bs + 1, bs):
            batch = make_batch(ds, perm[s:s + bs]); bsz = len(batch['vision'])
            out = model(batch)
            # symmetric InfoNCE: predicted target embedding must retrieve the true paired target among batch
            nce = cross_modal_nce(out['preds'], out['targets'], temp=temp, mode=cfg.get('nce_mode', 'instance'))
            loss = out['jepa'] + reg_w * out['vicreg'] + nce_w * nce
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step(); sched.step(); model.update_target(); step += 1
            tot['loss'] += loss.item(); tot['jepa'] += out['jepa'].item(); tot['vicreg'] += out['vicreg'].item(); tot['nce'] += float(nce.detach()); tot['n'] += 1
        rec = {'epoch': ep + 1, 'loss': tot['loss']/tot['n'], 'jepa': tot['jepa']/tot['n'],
               'vicreg': tot['vicreg']/tot['n'], 'nce': tot['nce']/tot['n'], 'elapsed_s': round(time.time()-t0, 2)}
        history.append(rec); print(rec, flush=True)
    eval_metrics = evaluate_model(model, cfg)
    ckpt = cfg.get('checkpoint')
    if ckpt:
        save_checkpoint(ckpt, model, cfg, step=step)
        print('saved checkpoint', ckpt, flush=True)
    return {'config': cfg, 'params': count_params(model), 'history': history, 'eval': eval_metrics,
            'final_step': step, 'checkpoint': ckpt}


@torch.no_grad()
def _extract(model, ds, bs=256, target=False):
    model.eval(); all_z = {m: [] for m in MODALITIES}; labels = []
    for s in range(0, len(ds), bs):
        idx = torch.arange(s, min(s + bs, len(ds)))
        b = make_batch(ds, idx)
        z = model.encode(b, target=target)
        for m in MODALITIES: all_z[m].append(z[m])
        if 'label' in b: labels.append(b['label'])
    z = {m: torch.cat(v) for m, v in all_z.items()}
    y = torch.cat(labels) if labels else None
    return z, y


def linear_probe(ftr, ytr, fte, yte, epochs=200, lr=1e-2, seed=0):
    torch.manual_seed(seed)
    mu = ftr.mean(0, keepdim=True); sd = ftr.std(0, keepdim=True).clamp_min(1e-5)
    ftr = (ftr - mu) / sd; fte = (fte - mu) / sd
    clf = torch.nn.Linear(ftr.shape[1], int(ytr.max()) + 1)
    opt = torch.optim.AdamW(clf.parameters(), lr=lr, weight_decay=1e-3)
    n = len(ftr); bs = min(256, n)
    for _ in range(epochs):
        idx = torch.randperm(n)[:bs]
        loss = F.cross_entropy(clf(ftr[idx]), ytr[idx])
        opt.zero_grad(); loss.backward(); opt.step()
    return (clf(fte).argmax(1) == yte).float().mean().item()


def _retrieval(zsrc, ztgt, labels=None):
    a = F.normalize(zsrc, dim=-1); b = F.normalize(ztgt, dim=-1)
    idx = (a @ b.T).argmax(dim=1)
    if labels is not None:
        # class-level nearest-neighbor retrieval (multiple samples per class)
        return (labels[idx] == labels).float().mean().item()
    return (idx == torch.arange(len(a))).float().mean().item()


def evaluate_model(model, cfg):
    ds = _dataset(cfg, 'eval')
    z, y = _extract(model, ds)
    zt, _ = _extract(model, ds, target=True)
    out = {'retrieval': {}, 'retrieval_target': {}, 'retrieval_raw': {}}
    for src in MODALITIES:
        for dst in MODALITIES:
            if src != dst:
                # JEPA maps source embedding through the predictor to the target latent
                with torch.no_grad():
                    q = model.mod_emb.weight[model.target_id[dst]].unsqueeze(0).expand(len(z[src]), -1)
                    pred = model.pred_norm(model.predictor(torch.cat([z[src], q], dim=-1)))
                out['retrieval'][f'{src}->{dst}'] = _retrieval(pred, z[dst], y)
                # Predictor is trained against the EMA target encoder; also evaluate against that target.
                out['retrieval_target'][f'{src}->{dst}'] = _retrieval(pred, zt[dst], y)
                # Direct encoder-space retrieval without the predictor (measures shared-space alignment).
                out['retrieval_raw'][f'{src}->{dst}'] = _retrieval(z[src], z[dst], y)
    out['retrieval_summary'] = {
        'mean_pred_to_online': sum(out['retrieval'].values()) / max(1, len(out['retrieval'])),
        'mean_pred_to_target': sum(out['retrieval_target'].values()) / max(1, len(out['retrieval_target'])),
        'mean_raw_online': sum(out['retrieval_raw'].values()) / max(1, len(out['retrieval_raw'])),
    }
    if y is not None:
        # linear probe using a disjoint synthetic train split if available
        if not cfg.get('data_path'):
            ds_tr = _dataset(cfg, 'train'); ztr, ytr = _extract(model, ds_tr)
            out['linear_probe'] = {m: linear_probe(ztr[m], ytr, z[m], y, seed=cfg.get('seed', 0)) for m in MODALITIES}
    return out


def save_checkpoint(path, model, cfg, step=0):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    torch.save({'model': model.state_dict(), 'config': cfg, 'step': step}, path)


def load_checkpoint(path, model=None):
    ck = torch.load(path, map_location='cpu', weights_only=False)
    if model is not None:
        model.load_state_dict(ck['model'])
    return ck
