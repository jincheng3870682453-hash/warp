"""Built-in multimodal dataset + collate. Synthetic generator is for smoke tests/CI;
users can replace it with any dataset returning the same dict of tensors."""
import torch
from torch.utils.data import Dataset


class SyntheticMultimodalDataset(Dataset):
    """Paired vision/text/audio/video samples generated from the same latent class (0..n_classes-1).

    This is a runnable smoke-test dataset for the unified pipeline, not a replacement
    for real multimodal corpora. Each class has its own visual template, token motif,
    audio frequency and video trajectory.

    Class prototypes are drawn from ``prototype_seed`` (independent of ``seed``) so that
    training and evaluation splits refer to the SAME class by the same visual template and
    token motif. Sample-level noise and labels use ``seed`` so different splits contain
    independent sample realizations. ``prototype_shared=False`` reproduces the legacy
    bug where vision/text templates changed randomly with the split seed.
    """
    def __init__(self, n=512, seed=0, vocab=64, seq_len=8, audio_len=400, n_classes=10,
                 video_len=4, video_size=16, prototype_seed=12345, prototype_shared=True):
        g = torch.Generator().manual_seed(seed)
        pg = torch.Generator().manual_seed(prototype_seed if prototype_shared else seed)
        self.n, self.vocab, self.seq_len, self.audio_len = n, vocab, seq_len, audio_len
        self.seed = seed
        self.n_classes = n_classes; self.video_len = video_len; self.video_size = video_size
        self.labels = torch.randint(0, n_classes, (n,), generator=g)
        self.vision_tpl = torch.randn(n_classes, 1, 28, 28, generator=pg) * 0.5
        self.token_tpl = torch.randint(0, vocab, (n_classes, seq_len), generator=pg)
        freqs = torch.linspace(2.0, 12.0, n_classes)
        t = torch.linspace(0, 1, audio_len)
        self.audio_tpl = torch.stack([torch.sin(2 * 3.14159 * f * t) + 0.3 * torch.sin(2 * 3.14159 * (2 * f) * t)
                                      for f in freqs]).unsqueeze(1)  # (C,1,L)
        # class-specific spatiotemporal video templates: moving blob + static class texture + temporal stripe
        yy, xx = torch.meshgrid(torch.linspace(-1, 1, video_size), torch.linspace(-1, 1, video_size), indexing='ij')
        vids = []
        for c in range(n_classes):
            frames = []
            cx = -0.5 + 0.11 * c; cy = 0.45 * ((c % 5) / 4.0 - 0.5) * 2
            for f in range(video_len):
                phase = f / max(1, video_len - 1)
                blob = torch.exp(-((xx - (cx + 0.3 * (phase - 0.5))) ** 2 + (yy - cy) ** 2) / 0.08)
                tex = 0.4 * torch.randn(video_size, video_size, generator=pg) + 0.3 * torch.sin((c + 1) * xx * 3 + phase * 6)
                frames.append((blob + tex).unsqueeze(0))
            vids.append(torch.stack(frames))
        self.video_tpl = torch.stack(vids)  # (C,T,1,H,W)

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        # Include seed in the sample-noise stream so train and eval draws are independent.
        g = torch.Generator().manual_seed((self.seed * 1000003 + i) % (2**63 - 1) + 100000)
        c = int(self.labels[i])
        vision = self.vision_tpl[c] + 0.15 * torch.randn(1, 28, 28, generator=g)
        tokens = self.token_tpl[c].clone()
        # random token noise makes exact memorization insufficient; paired signal remains
        jitter = torch.randint(0, self.vocab, (self.seq_len,), generator=g)
        mask = torch.rand(self.seq_len, generator=g) < 0.15
        tokens[mask] = jitter[mask]
        wave = self.audio_tpl[c] + 0.15 * torch.randn(1, self.audio_len, generator=g)
        video = self.video_tpl[c] + 0.15 * torch.randn(self.video_len, 1, self.video_size, self.video_size, generator=g)
        return {'vision': vision, 'text': tokens, 'audio': wave, 'video': video, 'label': torch.tensor(c, dtype=torch.long)}


def make_batch(dataset, idx):
    items = [dataset[int(i)] for i in idx]
    return {k: torch.stack([it[k] for it in items]) for k in items[0]}


def load_torch_dataset(path):
    """Load a saved dataset dict of tensors: {'vision','text','audio', optionally 'label'}."""
    d = torch.load(path, map_location='cpu', weights_only=True)
    class _D(Dataset):
        def __len__(self): return len(d['vision'])
        def __getitem__(self, i): return {k: v[i] for k, v in d.items()}
    return _D()
