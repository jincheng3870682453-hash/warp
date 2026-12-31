"""Frozen WideMJEPA + confidence-gated spatial memory, signed solve_v2 only.

The predictor consumes individual three-frame clips. The scene prior is explicit:
sparse, compact, bright features over a dark background at the 64x64 scale.
Near-symmetric regions additionally permit subpixel edge refinement. No world
state, class, pairing, target image or external tracker enters inference.
"""
from dataclasses import dataclass
import hashlib
import io
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from mjepa.core import WideMJEPA

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ARCHIVE = ROOT / 'results' / 'solve_v2'
SHA = ('0b159beded3ea34a0d8c74717531763fda5ee4ce90c4e2313d03ddfdfcfb169e',
       '380a739d0e10b2480559ff1f92d27242735470eaf3986cb74e1c77bc8d722f87',
       '088d239e3b644558d85fd16d9b98ce9f629628c385508650db4842ea96814d87')
SLOTS = 6


def digest(data):
    return hashlib.sha256(data).hexdigest()


def load_wide(seed=0, device=None):
    """Check the exact bytes before deserializing. Never write to the checkpoint."""
    if seed not in (0, 1, 2):
        raise ValueError('seed must be 0, 1 or 2')
    blob = (ARCHIVE / f'wide_s{seed}.pt').read_bytes()
    if digest(blob) != SHA[seed]:
        raise ValueError('Unexpected solve_v2 checkpoint')
    data = torch.load(io.BytesIO(blob), map_location='cpu', weights_only=True)
    if (data['seed'] != seed or data['mode'] != 'signed'
            or tuple(data['horizons']) != (1, 2, 4, 8)):
        raise ValueError('Expected signed WideMJEPA, horizons 1/2/4/8')
    model = WideMJEPA(n_hor=4)
    model.load_state_dict(data['model'])
    if not model.residual or model.Fmem.count_nonzero():
        raise ValueError('Expected frozen residual model with empty online memory')
    return model.requires_grad_(False).eval().to(
        device or ('cuda' if torch.cuda.is_available() else 'cpu'))


@dataclass(frozen=True)
class Settings:
    recent: float
    change: float
    floor: float
    gate: float
    blend: float


def settings():
    data = json.loads((HERE / 'calibration.json').read_bytes())
    if data['predictor_sha256'] != digest(Path(__file__).read_bytes()):
        raise ValueError('Predictor differs from calibrated version')
    return Settings(**data['selected'])


def _grid(n, like):
    v = torch.arange(n, dtype=like.dtype, device=like.device)
    return torch.stack(torch.meshgrid(v, v, indexing='ij'), -1).flip(-1)


@dataclass
class Memory:
    ref: torch.Tensor
    offset: torch.Tensor
    recent: torch.Tensor
    change: torch.Tensor
    valid: torch.Tensor
    fixed: torch.Tensor
    kept: torch.Tensor
    rest: torch.Tensor


def _refine(local, tile, q):
    """Optional subpixel alignment on locally symmetric contrast ramps.

    Estimate the rim radius and contrast slope rather than importing a sprite
    template. If the patch disagrees, keep the Fourier phase estimate.
    """
    off = local - q
    peak = tile.masked_fill(off.norm(dim=-1) > 2., 0.).amax(-1, keepdim=True)
    tone = tile / peak.clamp_min(.01)
    rim = ((tone > .02) & (tone < .98) & (off.norm(dim=-1) < 3.9)).float()
    adjusted = q
    eye = torch.eye(4, device=tile.device)
    for _ in range(2):
        dr = local - adjusted
        radius = dr.norm(dim=-1, keepdim=True).clamp_min(.001)
        design = torch.cat([dr/radius, torch.ones_like(radius), -tone.unsqueeze(-1)], -1)
        lhs = design.transpose(-2, -1) * rim[:, :, None]
        fit = torch.linalg.solve(lhs @ design + eye * 1.e-4, lhs @ radius)
        adjusted = adjusted + fit[:, :, :2].transpose(2, 3)
    error = (design @ fit - radius).squeeze(-1)
    rms = ((error.square() * rim).sum(-1) / rim.sum(-1).clamp_min(1.)).sqrt()
    trusted = ((rms < .008) & (rim.sum(-1) >= 11)
               & ((adjusted - q).norm(dim=-1).squeeze(-1) < .05))
    return torch.where(trusted[:, :, None, None], adjusted, q)


def _memory(x):
    """Estimate two successive local phase changes, not absolute state labels."""
    n = len(x)
    blur = F.avg_pool2d(x[:, 2], 5, 1, 2)
    score = torch.where(blur == F.max_pool2d(blur, 9, 1, 4), blur, 0.)
    value, idx = score.flatten(1).topk(SLOTS)
    ref = _grid(64, x).reshape(-1, 2)[idx]
    local = (_grid(21, x) - 10).reshape(-1, 2)
    xy = ref[:, :, None] + local
    index = xy[..., 1].long() * 64 + xy[..., 0].long()
    inside = ((xy >= 0) & (xy < 64)).all(-1)
    index = index.clamp(0, 4095).flatten(1)
    tiles = x.flatten(2).gather(2, index[:, None].expand(-1, 3, -1))
    tiles = tiles.view(n, 3, SLOTS, -1) * inside[:, None]
    phase = local * .28
    basis = torch.cat([phase.cos(), phase.sin()], -1)
    loc, energy, halo = [], [], []
    q = 0.
    for k in (2, 1, 0):
        tile = tiles[:, k]
        for r in ((4.5, 4.) if k == 2 else (5.75, 4., 4.)):
            radius = (local - q).norm(dim=-1)
            mass = tile * ((r + .4 - radius) / .8).clamp(0, 1)
            c, s = (mass @ basis).chunk(2, -1)
            q = (torch.atan2(s, c) / .28).unsqueeze(2)
        q = _refine(local, tile, q)
        loc.append(q.squeeze(2))
        energy.append(mass.sum(-1))
        rim = ((5. - (local - q).norm(dim=-1)) / .75).clamp(0, 1)
        halo.append((tile * rim).sum(-1))
    now, prev, old = loc
    recent = now - prev
    change = recent - (prev - old)
    amp = torch.stack(energy, -1)
    unstable = amp.std(-1) / amp.mean(-1).clamp_min(1e-5)
    leak = (torch.stack(halo, -1) / amp.clamp_min(1e-5) - 1.).amax(-1)
    live = value > .08
    dist = torch.cdist(ref + now, ref + now)
    dist = dist.masked_fill(torch.eye(SLOTS, device=x.device, dtype=torch.bool)
                            | ~live[:, None], 100.)
    # Only intervene on isolated compact tokens. Reject uncertain masks.
    valid = (live & (unstable < .018) & (leak < .012) & (dist.amin(-1) > 7.)
             & (change.abs().amax(-1) < .7) & (recent.abs().amax(-1) < 3.)
             & (old.abs().amax(-1) < 6.))
    offsets = torch.stack((old, prev, now), 1)
    support = (local - offsets[..., None, :]).square().sum(-1) < 3.9**2
    support &= valid[:, None, :, None] & inside[:, None]
    mask = x.new_zeros(n, 3, 4096)
    mask.scatter_add_(2, index[:, None].expand(-1, 3, -1), support.flatten(2).float())
    other = x.masked_fill(mask.view_as(x) > 0, 0.)
    kept = x[:, 2] - other[:, 2]
    fixed = other + kept[:, None]
    fixed[:, 2] = x[:, 2]
    return Memory(ref, now, recent, change, valid, fixed, kept, other[:, 2])


def _encode(w, x):
    return torch.cat([w.encode(b) for b in x.flatten(0, 1).split(256)]).view(len(x), 3, -1)


def _residual(w, z, gate):
    """Motion left to Wide after the confident regions have been held still."""
    a, b, c = z.unbind(1)
    u, v = b - a, c - b
    first, last = u.square().sum(1), v.square().sum(1)
    imbalance = (first - last).relu() / (first + last).clamp_min(1.e-8)
    gain = (4 * w.logit_a - gate * (imbalance[:, None] - .08).relu()).tanh()
    state = torch.cat([c, w.Bmem(v) + gain * w.Bmem(u)], 1)
    h = torch.full((len(z),), 3, dtype=torch.long, device=z.device)
    return w.predict(state, torch.zeros_like(h), h, (a, b, c))


def _prepare(w, x):
    m = _memory(x)
    z = _encode(w, x)
    base = w.predict_from_past(z.unbind(1), mode='signed')
    null = w.predict_from_past((z[:, 2],) * 3, mode='signed')[:, 3]
    fixed = _encode(w, m.fixed)
    first = w.teacher_enc[0][0]
    local = _grid(13, x) - 6
    xy = m.ref[:, :, None, None] + local
    tiles = F.grid_sample(m.kept, (xy / 31.5 - 1).view(len(x), -1, 13, 2),
                          align_corners=True, mode='nearest')
    tiles = tiles.view(len(x), SLOTS, 13, 13)
    radius = (local - m.offset[:, :, None, None]).norm(dim=-1)
    tiles = tiles * ((4.7 - radius) / .8).clamp(0, 1)
    # Predict inside the frozen encoder: move stride-one, pre-bias feature maps.
    fields = F.conv2d(tiles.flatten(0, 1).unsqueeze(1), first.weight, padding=3)
    return m, base, fixed, null, fields, first(m.rest)


def _steer(w, context, recent, change, floor):
    m, _, _, _, fields, background = context
    n = len(background)
    active = (m.change.norm(dim=-1, keepdim=True) - floor) / max(floor, 1e-6)
    shift = recent * m.recent + change * m.change * active.clamp(0, 1)
    ref = (m.ref + shift)[:, :, None, None]
    # 13x13 + padding -> 16x16 fields. Sample at stride 2 of stored stem.
    grid = (_grid(32, background) * 2 + 8 - ref) / 7.5 - 1
    h = F.grid_sample(fields, grid.flatten(0, 1), mode='bicubic', align_corners=True)
    h = h.view(n, SLOTS, -1, 32, 32) * m.valid[:, :, None, None, None]
    h = h.sum(1) + background
    for layer in list(w.teacher_enc[0])[1:] + list(w.teacher_enc)[1:]:
        h = layer(h)
    return h


def _intervene(w, context, params):
    m, base, fixed, null, _, _ = context
    moved = _steer(w, context, params.recent, params.change, params.floor)
    # Subtract the static Wide response once to avoid counting appearance twice.
    joint = moved + (_residual(w, fixed, params.gate) - null)
    use = m.valid.any(1)[:, None]
    blend = _trust(m, params.recent, params.change, params.floor) * params.blend
    return torch.where(use, torch.lerp(base[:, 3], joint, blend), base[:, 3])


def _trust(m, recent, change, floor):
    """Taper the correction near the boundary where feature support is missing."""
    active = (m.change.norm(dim=-1, keepdim=True) - floor) / max(floor, 1.e-6)
    support = m.ref + m.offset + recent*m.recent + change*m.change*active.clamp(0., 1.)
    margin = torch.minimum(support, 63. - support).amin(2).masked_fill(~m.valid, 100.)
    return ((margin.amin(1, keepdim=True) + 1.) / 7.).clamp(0., 1.)


@torch.inference_mode()
def compare(model, clips, params=None):
    """Return original and corrected [N,4,128] predictions; no cross-clip context.

    clips: [N,3,1,64,64], oldest first, clean gray float pixels in [0,1].
    Pass preprocessed pixels if comparing against solve_v2 with suppression on.
    """
    if (model.training or not model.residual or model.n_hor != 4
            or not model.memory_on or model.Fmem.count_nonzero()):
        raise ValueError('Use the frozen signed model from load_wide()')
    if (clips.ndim != 5 or tuple(clips.shape[1:]) != (3, 1, 64, 64)
            or not len(clips) or not clips.is_floating_point()):
        raise ValueError('Expected nonempty float [N,3,1,64,64]')
    if not torch.isfinite(clips).all() or clips.min() < 0 or clips.max() > 1:
        raise ValueError('Expected finite [0,1] pixels')
    params = settings() if params is None else params
    orig, corrected = [], []
    for b in clips.split(128):
        ctx = _prepare(model, b.to(model.S0))
        base = ctx[1]
        out = base.clone()
        out[:, 3] = _intervene(model, ctx, params)
        if not torch.isfinite(out).all():
            raise FloatingPointError('nonfinite forecast')
        orig.append(base)
        corrected.append(out)
    return torch.cat(orig), torch.cat(corrected)


def predict(model, clips, params=None):
    return compare(model, clips, params)[1]
