# -*- coding: utf-8 -*-
"""4-seed full verification of top weak-signal configs (WS wave-2 winners)."""

MH = dict(multi_hor=[1, 4, 16, 64])
JOBS = [
    (0.02, 4242, 16000, [0, 1, 2, 3]),
    (0.03, 4242, 8000, [0, 1, 2, 3]),
    (0.03, 777, 8000, [0, 1, 2, 3]),
]

CONFIGS = [
    ('dual_c4l8_mh_lr25_wd0', dict(ctx=4, lag=8, arch='dual', lr=2.5e-3, weight_decay=0.0, ema=0.99, **MH), JOBS),
    ('c4l8_mh_lr25_wd0', dict(ctx=4, lag=8, lr=2.5e-3, weight_decay=0.0, ema=0.99, **MH), JOBS),
    ('dual_c4l8_mh_defaultlr', dict(ctx=4, lag=8, arch='dual', ema=0.99, **MH), JOBS),
]
