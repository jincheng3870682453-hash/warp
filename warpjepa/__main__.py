"""CLI: python -m warpjepa train|eval|predict --config configs/omni_smoke.json"""
import argparse, json, os
import torch
from .train import train, evaluate_model, save_checkpoint, load_checkpoint, _dataset, _extract
from .data import make_batch
from .model import build_model, count_params


def main(argv=None):
    ap = argparse.ArgumentParser(prog='warpjepa')
    sub = ap.add_subparsers(dest='cmd', required=True)
    for name in ['train', 'eval', 'predict']:
        p = sub.add_parser(name)
        p.add_argument('--config', required=True)
        p.add_argument('--checkpoint', default=None)
        p.add_argument('--out', default=None)
        if name == 'train':
            p.add_argument('--resume', default=None)
    args = ap.parse_args(argv)
    cfg = json.load(open(args.config, encoding='utf-8'))
    if args.cmd == 'train':
        if args.checkpoint:
            cfg['checkpoint'] = args.checkpoint
        elif 'checkpoint' not in cfg:
            cfg['checkpoint'] = 'checkpoints/omni_jepa.pt'
        res = train(cfg, resume=args.resume)
        print(json.dumps(res, indent=2))
        if args.out: json.dump(res, open(args.out, 'w', encoding='utf-8'), indent=2)
    elif args.cmd == 'eval':
        model = build_model(d=cfg.get('d', 64), vocab=cfg.get('vocab', 64), ema=cfg.get('ema', 0.996))
        ck = load_checkpoint(args.checkpoint or cfg.get('checkpoint', 'checkpoints/omni_jepa.pt'), model)
        res = evaluate_model(model, cfg)
        print(json.dumps({'params': count_params(model), 'eval': res}, indent=2))
        if args.out: json.dump(res, open(args.out, 'w', encoding='utf-8'), indent=2)
    elif args.cmd == 'predict':
        model = build_model(d=cfg.get('d', 64), vocab=cfg.get('vocab', 64), ema=cfg.get('ema', 0.996))
        load_checkpoint(args.checkpoint or cfg.get('checkpoint', 'checkpoints/omni_jepa.pt'), model)
        model.eval(); ds = _dataset(cfg, 'eval')
        with torch.no_grad():
            z = model.encode(make_batch(ds, torch.arange(min(4, len(ds)))), target=False)
        print(json.dumps({k: v.shape for k, v in z.items()}, indent=2))


if __name__ == '__main__':
    main()
