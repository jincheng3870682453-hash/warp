"""Unified multimodal JEPA: vision + text + audio encoders, EMA target, shared latent predictor."""
import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
from warp import vicreg_loss

MODALITIES = ('vision', 'text', 'audio', 'video')


class VisionEncoder(nn.Module):
    def __init__(self, d=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.GroupNorm(8, 32), nn.GELU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.GroupNorm(8, 64), nn.GELU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 96, 3, padding=1), nn.GroupNorm(8, 96), nn.GELU(), nn.AdaptiveAvgPool2d(1),
            nn.Flatten(), nn.Linear(96, d), nn.LayerNorm(d),
        )

    def forward(self, x):
        return self.net(x.float())


class TextEncoder(nn.Module):
    def __init__(self, d=64, vocab=64, max_len=16, layers=1, heads=2):
        super().__init__()
        self.emb = nn.Embedding(vocab, d)
        self.pos = nn.Parameter(torch.randn(1, max_len, d) * 0.02)
        layer = nn.TransformerEncoderLayer(d_model=d, nhead=heads, dim_feedforward=2 * d, dropout=0.0,
                                           activation='gelu', batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)

    def forward(self, tokens):
        h = self.emb(tokens.long()) + self.pos[:, :tokens.shape[1]]
        return self.norm(self.enc(h).mean(dim=1))


class AudioEncoder(nn.Module):
    def __init__(self, d=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=7, stride=2, padding=3), nn.GroupNorm(8, 32), nn.GELU(),
            nn.Conv1d(32, 64, kernel_size=5, stride=2, padding=2), nn.GroupNorm(8, 64), nn.GELU(),
            nn.Conv1d(64, 96, kernel_size=3, stride=1, padding=1), nn.GroupNorm(8, 96), nn.GELU(),
            nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Linear(96, d), nn.LayerNorm(d),
        )

    def forward(self, wave):
        return self.net(wave.float())


class VideoEncoder(nn.Module):
    """Shared per-frame CNN + temporal mean pool. Input: (B,T,1,H,W)."""
    def __init__(self, d=64):
        super().__init__()
        self.frame = nn.Sequential(
            nn.Conv2d(1, 24, 3, padding=1), nn.GroupNorm(8, 24), nn.GELU(), nn.MaxPool2d(2),
            nn.Conv2d(24, 48, 3, padding=1), nn.GroupNorm(8, 48), nn.GELU(), nn.MaxPool2d(2),
            nn.Conv2d(48, 96, 3, padding=1), nn.GroupNorm(8, 96), nn.GELU(), nn.AdaptiveAvgPool2d(1), nn.Flatten(),
        )
        self.proj = nn.Sequential(nn.Linear(96, d), nn.LayerNorm(d))

    def forward(self, video):
        b, t = video.shape[:2]
        x = video.reshape(b * t, *video.shape[2:]).float()
        f = self.frame(x).reshape(b, t, -1).mean(dim=1)
        return self.proj(f)


class OmniJEPA(nn.Module):
    """One shared latent space; each available modality predicts every other available modality's
    EMA-target embedding. Training is self-supervised (no labels in the loss)."""
    def __init__(self, d=64, vocab=64, ema=0.996):
        super().__init__()
        self.d = d; self.ema = ema; self.vocab = vocab
        self.encoders = nn.ModuleDict({
            'vision': VisionEncoder(d), 'text': TextEncoder(d, vocab), 'audio': AudioEncoder(d),
            'video': VideoEncoder(d),
        })
        self.targets = copy.deepcopy(self.encoders)
        for p in self.targets.parameters():
            p.requires_grad_(False)
        self.mod_emb = nn.Embedding(len(MODALITIES), d)
        self.predictor = nn.Sequential(nn.Linear(2 * d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
        self.pred_norm = nn.LayerNorm(d)
        self.target_id = {m: i for i, m in enumerate(MODALITIES)}

    @torch.no_grad()
    def update_target(self):
        for po, pt in zip(self.encoders.parameters(), self.targets.parameters()):
            pt.mul_(self.ema).add_(po, alpha=1 - self.ema)

    def encode(self, batch, target=False):
        encs = self.targets if target else self.encoders
        out = {}
        for m in MODALITIES:
            if m in batch and batch[m] is not None:
                out[m] = encs[m](batch[m])
        return out

    def forward(self, batch):
        z = self.encode(batch, target=False)
        with torch.no_grad():
            zt = self.encode(batch, target=True)
        jepa_terms = []; preds = {}
        mods = list(z.keys())
        for src in mods:
            for dst in mods:
                if src == dst:
                    continue
                q = self.mod_emb.weight[self.target_id[dst]].unsqueeze(0).expand(len(z[src]), -1)
                pred = self.pred_norm(self.predictor(torch.cat([z[src], q], dim=-1)))
                preds[f'{src}->{dst}'] = pred
                jepa_terms.append(F.mse_loss(pred, zt[dst].detach()))
        jepa = torch.stack(jepa_terms).mean() if jepa_terms else torch.zeros((), device=next(self.parameters()).device)
        reg = torch.stack([vicreg_loss(v) for v in z.values()]).mean() if z else torch.zeros((), device=jepa.device)
        return {'jepa': jepa, 'vicreg': reg, 'preds': preds, 'z': z, 'targets': zt}


def build_model(d=64, vocab=64, ema=0.996):
    return OmniJEPA(d=d, vocab=vocab, ema=ema)


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
