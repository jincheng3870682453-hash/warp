"""背景下的读出诊断：位置是线性读不出，还是表示里根本没有。python -m mjepa.bgprobe"""
import torch

from mjepa.evidence import forecast
from mjepa.innovation import load
from mjepa.refit import SOURCE, TEST, readouts
from mjepa.train import DEV
from mjepa.transfer import physics_frames

ENVS = ((0, 0), (0, .15), (.08, 0), (.08, .15))


def main():
    torch.set_num_threads(2)
    m, hz, mode, skip = load(SOURCE / 'signed_s0.pt')
    m.requires_grad_(False)
    assert hz == (1, 2, 4, 8) and mode == 'signed' and skip
    clean = readouts(m)
    matched = readouts(m, .15)
    readers = {'线性/干净标定': clean[0], 'MLP/干净标定': clean[1],
               '线性/同背景标定': matched[0], 'MLP/同背景标定': matched[1]}
    torch.set_grad_enabled(False)
    for mu, bg in ENVS:
        rows = {k: [] for k in ('real', 'copy', 'model')}
        for obs, future, xy in physics_frames(mu, bg, TEST + 10):
            rows['real'].append((m.target_encode(future), xy))
            rows['copy'].append((m.target_encode(obs[:, 2]), xy))
            rows['model'].append((forecast(m, obs, 'signed', 'direct')[4], xy))
        print(f'== mu={mu} bg={bg}', flush=True)
        for name, batches in rows.items():
            z = torch.cat([b[0] for b in batches])
            xy = torch.cat([b[1] for b in batches])
            line = []
            for label, reader in readers.items():
                err = float((reader(z) - xy).square().mean().sqrt())
                line.append(f'{label}={err:.3f}')
            print(f'   {name:5s} ' + '  '.join(line), flush=True)


if __name__ == '__main__':
    main()
