# -*- coding: utf-8 -*-
"""Wave 2: dual-branch + multi-scale mean context + lr/wd fine tuning around winners."""

B02 = (0.02, 4242, 16000, [0, 1])
B03_777 = (0.03, 777, 8000, [0, 1])

MH = dict(multi_hor=[1, 4, 16, 64])

CONFIGS = [
    ('ms4_16_48_mh_lr25_wd0', dict(ctx=1, obs_mode='msavg', pools=(4, 16, 48), lr=2.5e-3, weight_decay=0.0, ema=0.99, **MH),
     [B02, B03_777]),
    ('dual_c4l8_mh_lr25_wd0', dict(ctx=4, lag=8, arch='dual', lr=2.5e-3, weight_decay=0.0, ema=0.99, **MH),
     [B02, B03_777]),
    ('dual_ms4_16_48_mh_lr25_wd0', dict(ctx=1, arch='dual', obs_mode='msavg', pools=(4, 16, 48), lr=2.5e-3, weight_decay=0.0, ema=0.99, **MH),
     [B02, B03_777]),
    ('dual_c4l8_mh_lr2_wd1e4_dz128', dict(ctx=4, lag=8, arch='dual', dz=128, lr=2e-3, weight_decay=1e-4, ema=0.99, **MH),
     [B02, B03_777]),
    ('ms6_24_48_mh_lr25_wd0', dict(ctx=1, obs_mode='msavg', pools=(6, 24, 48), lr=2.5e-3, weight_decay=0.0, ema=0.99, **MH),
     [B02, B03_777]),
    ('dual_ms6_24_48_mh_lr25_wd0', dict(ctx=1, arch='dual', obs_mode='msavg', pools=(6, 24, 48), lr=2.5e-3, weight_decay=0.0, ema=0.99, **MH),
     [B02, B03_777]),
    ('c4l8_mh_lr3_wd0', dict(ctx=4, lag=8, lr=3e-3, weight_decay=0.0, ema=0.99, **MH),
     [B02, B03_777]),
    ('c4l8_mh_lr25_wd0_cos', dict(ctx=4, lag=8, lr=2.5e-3, weight_decay=0.0, ema=0.99, lr_schedule='cosine', **MH),
     [B02, B03_777]),
    ('c4l8_mh_lr25_wd0_dz128', dict(ctx=4, lag=8, dz=128, lr=2.5e-3, weight_decay=0.0, ema=0.99, **MH),
     [B02, B03_777]),
    ('c4l6_mh_lr25_wd0', dict(ctx=4, lag=6, lr=2.5e-3, weight_decay=0.0, ema=0.99, **MH),
     [B02, B03_777]),
    ('deep4_lr25_wd0', dict(ctx=4, lag=8, n_blocks=4, hid=384, dz=128, lr=2.5e-3, weight_decay=0.0, ema=0.99, **MH),
     [B02, B03_777]),
    ('dual_c4l8_mh_lr25_wd0_cos', dict(ctx=4, lag=8, arch='dual', lr=2.5e-3, weight_decay=0.0, ema=0.99, lr_schedule='cosine', **MH),
     [B02, B03_777]),
]
