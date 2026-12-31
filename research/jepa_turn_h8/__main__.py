"""Run a small synthetic check, or forecast h1/2/4/8 embeddings from a NumPy array."""
import argparse
from pathlib import Path

import numpy as np
import torch

from .candidate import load_wide, compare, settings


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seed', type=int, default=0, choices=(0, 1, 2))
    p.add_argument('--device', choices=('cpu', 'cuda'))
    p.add_argument('--input', type=Path, help='float [N,3,1,64,64] normalized grayscale .npy')
    p.add_argument('--output', type=Path, help='new .npz file for original and corrected embeddings')
    args = p.parse_args()
    if bool(args.input) != bool(args.output):
        p.error('--input and --output go together')
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    model = load_wide(args.seed, args.device)
    cfg = settings()
    print(f'WideMJEPA  seed={args.seed}  device={model.S0.device}  h8 correction only')
    if args.input:
        if args.input.suffix.lower() != '.npy' or args.output.suffix.lower() != '.npz':
            p.error('expected input.npy and a new output.npz')
        if args.output.exists():
            p.error('refusing to replace existing file')
        data = np.load(args.input, allow_pickle=False)
        old, new = compare(model, torch.from_numpy(data), cfg)
        with args.output.open('xb') as f:
            np.savez(f, original=old.cpu().numpy(), corrected=new.cpu().numpy(),
                     horizons=np.array([1, 2, 4, 8]))
        with np.load(args.output, allow_pickle=False) as f:
            np.testing.assert_array_equal(f['corrected'], new.cpu().numpy())
            np.testing.assert_array_equal(f['original'], old.cpu().numpy())
        print('saved and checked', args.output.resolve(), tuple(new.shape))
        return

    from .evaluate import routes
    from mjepa.forks import metrics
    print('Illustration only: 96 new pairs/route, one model. See evaluation.json for full results.')
    for name, clips, target, _ in routes(69584221):
        old, new = compare(model, clips, cfg)
        if not torch.equal(old[:, :3], new[:, :3]):
            raise RuntimeError('short horizon changed')
        y = model.target_encode(target.to(model.S0)).unflatten(0, (-1, 2)).transpose(0, 1)
        scores = [metrics(v[:, 3].unflatten(0, (-1, 2)).transpose(0, 1), y) for v in (old, new)]
        a, b = scores
        print(f"{name:12} match {a['match']:7.2%} -> {b['match']:7.2%}  "
              f"choice {a['choice']:7.2%} -> {b['choice']:7.2%}")
    print('h1/h2/h4 unchanged. No model or result files were written.')


if __name__ == '__main__':
    main()
