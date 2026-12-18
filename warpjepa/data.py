"""Built-in multimodal dataset + collate. Synthetic generator is for smoke tests/CI;
users can replace it with any dataset returning the same dict of tensors."""
import torch
from torch.utils.data import Dataset


class SyntheticMultimodalDataset(Dataset):
    """Paired vision/text/audio samples generated from the same latent class (0..9).

    This is a runnable smoke-test dataset for the unified pipeline, not a replacement
    for real multimodal corpora. Each class has its own visual template, token motif,
    and audio frequencies so cross-modal JEPA can be trained end-to-end.
    """
    def __init__(self, n=512, seed=0, vocab=64, seq_len=8, audio_len=400, n_classes=10):
        g = torch.Generator().manual_seed(seed)
        self.n, self.vocab, self.seq_len, self.audio_len = n, vocab, seq_len, audio_len
        self.n_classes = n_classes
        self.labels = torch.randint(0, n_classes, (n,), generator=g)
        self.vision_tpl = torch.randn(n_classes, 1, 28, 28, generator=g) * 0.5
        self.token_tpl = torch.randint(0, vocab, (n_classes, seq_len), generator=g)
        freqs = torch.linspace(2.0, 12.0, n_classes)
        t = torch.linspace(0, 1, audio_len)
        self.audio_tpl = torch.stack([torch.sin(2 * 3.14159 * f * t) + 0.3 * torch.sin(2 * 3.14159 * (2 * f) * t)
                                      for f in freqs]).unsqueeze(1)  # (C,1,L)

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        g = torch.Generator().manual_seed(100000 + i)
        c = int(self.labels[i])
        vision = self.vision_tpl[c] + 0.15 * torch.randn(1, 28, 28, generator=g)
        tokens = self.token_tpl[c].clone()
        # random token noise makes exact memorization insufficient; paired signal remains
        jitter = torch.randint(0, self.vocab, (self.seq_len,), generator=g)
        mask = torch.rand(self.seq_len, generator=g) < 0.15
        tokens[mask] = jitter[mask]
        wave = self.audio_tpl[c] + 0.15 * torch.randn(1, self.audio_len, generator=g)
        return {'vision': vision, 'text': tokens, 'audio': wave, 'label': torch.tensor(c, dtype=torch.long)}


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
