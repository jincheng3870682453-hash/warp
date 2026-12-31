# -*- coding: utf-8 -*-
"""
Wave 2: combine fast-absorption encoders (ResEnc / wider dz) with fixed-weight multi-timescale
teacher banks. Pure MSE only, decoy ON 100% from step 0, no learned target-mixing weights.
Top-3 configs auto-advance to long-trace evaluation on beta=0.05 (T=16k) and unseen beta=0.03 (T=8k).
"""
import json
import time
from pathlib import Path

import torch

from research.dynamics.mode_gate_phase_transition import build_gate_world
from research.bootstrap.arch_endogenous_v1 import ArchJEPA

OUT_DIR = Path(__file__).resolve().parents[2] / 'results/first_principles'
BANK_A = (0.99, 0.999, 0.9998, 1.0)
BANK_B = (0.995, 0.9995, 1.0)
BANK_C = (0.999, 0.9998, 1.0)
BANK_D = (0.99, 0.999, 0.9995, 0.9998, 1.0)

CONFIGS = {
    # reference re-check with seed pairing
    'mlp32_bankA':      dict(ema_list=BANK_A),
    # wider latent + fixed bank
    'mlp64_bankA':      dict(ema_list=BANK_A, dz=64),
    'mlp64_bankB':      dict(ema_list=BANK_B, dz=64),
    'mlp64_bankC':      dict(ema_list=BANK_C, dz=64),
    'mlp64_bankD':      dict(ema_list=BANK_D, dz=64),
    # residual-LN encoder + fixed bank
    'res32_bankA':      dict(ema_list=BANK_A, enc_type='res'),
    'res32_bankB':      dict(ema_list=BANK_B, enc_type='res'),
    'res32_bankC':      dict(ema_list=BANK_C, enc_type='res'),
    'res32_bankD':      dict(ema_list=BANK_D, enc_type='res'),
    # residual-LN + width 64 + fixed bank
    'res64_bankA':      dict(ema_list=BANK_A, enc_type='res', dz=64),
    'res64_bankB':      dict(ema_list=BANK_B, enc_type='res', dz=64),
    'res64_bankC':      dict(ema_list=BANK_C, enc_type='res', dz=64),
    'res64_bankD':      dict(ema_list=BANK_D, enc_type='res', dz=64),
    # residual-LN + width 128
    'res128_bankA':     dict(ema_list=BANK_A, enc_type='res', dz=128),
    'res128_bankB':     dict(ema_list=BANK_B, enc_type='res', dz=128),
    # target norm variants on the combined skeleton
    'res64_bankA_tln':  dict(ema_list=BANK_A, enc_type='res', dz=64, norm_tgt='ln'),
    'mlp64_bankA_tln':  dict(ema_list=BANK_A, dz=64, norm_tgt='ln'),
    # single slow EMA with res64 for clean ablation (is bank or encoder doing crystallization?)
    'res64_e09995':     dict(ema_list=(0.9995,), enc_type='res', dz=64),
    'res64_e0999':      dict(ema_list=(0.999,), enc_type='res', dz=64),
}


def main():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    out_path = OUT_DIR / 'fp_arch_v2_wave2.json'
    rows = json.loads(out_path.read_text(encoding='utf-8')) if out_path.exists() else []
    done = {(r['name'], r['beta'], r['T'], r['seed']) for r in rows}
    T = 4000
    seeds = [0, 1, 2, 3]
    betas = [0.05, 0.1]
    worlds = {b: build_gate_world('cuda', beta=b) for b in betas}

    for cname, kw in CONFIGS.items():
        grps = {b: ArchJEPA(worlds[b], cname, **kw) for b in betas}
        for b in betas:
            for seed in seeds:
                if (cname, b, T, seed) in done:
                    continue
                r = grps[b].run_job(T, seed)
                r['beta'] = b
                r['kw'] = {k: (list(v) if isinstance(v, tuple) else v) for k, v in kw.items()}
                rows.append(r)
                done.add((cname, b, T, seed))
                tmp = out_path.with_suffix('.tmp')
                tmp.write_text(json.dumps(rows, indent=2), encoding='utf-8')
                tmp.replace(out_path)
        msg = []
        for b in betas:
            sub = [r for r in rows if r['name'] == cname and r['beta'] == b and r['T'] == T]
            ml = sum(x['lin_M'] for x in sub) / len(sub)
            ma = sum(x['km_ari'] for x in sub) / len(sub)
            msg.append(f"b={b}: linM={ml:.3f} ARI={ma:.3f}")
        print(f"{cname:20s} | " + " | ".join(msg), flush=True)

    # Leaderboard for T=4000
    scores = []
    for cname in CONFIGS:
        sub5 = [r for r in rows if r['name'] == cname and r['beta'] == 0.05 and r['T'] == T]
        sub10 = [r for r in rows if r['name'] == cname and r['beta'] == 0.1 and r['T'] == T]
        ma5 = sum(x['km_ari'] for x in sub5) / len(sub5)
        ma10 = sum(x['km_ari'] for x in sub10) / len(sub10)
        ml5 = sum(x['lin_M'] for x in sub5) / len(sub5)
        ml10 = sum(x['lin_M'] for x in sub10) / len(sub10)
        score = ma5 + ma10 + 0.3 * (ml5 + ml10)
        scores.append((score, cname, ma5, ma10))
    scores.sort(reverse=True)
    print("TOP 5 at T=4000:", [(round(s, 3), n, round(a5, 3), round(a10, 3)) for s, n, a5, a10 in scores[:5]], flush=True)

    # Top 3 advance to long trace at beta=0.05 (T=16000) and held-out harder beta=0.03 (T=8000)
    w003 = build_gate_world('cuda', beta=0.03)
    long_rows = []
    long_path = OUT_DIR / 'fp_arch_v2_top_long.json'
    done_long = set()
    if long_path.exists():
        long_rows = json.loads(long_path.read_text(encoding='utf-8'))
        done_long = {(r['name'], r['beta'], r['T'], r['seed']) for r in long_rows}

    for _, cname, _, _ in scores[:3]:
        kw = {k: tuple(v) if isinstance(v, list) else v for k, v in CONFIGS[cname].items()}
        for b, Tl, w in [(0.05, 16000, worlds[0.05]), (0.03, 8000, w003)]:
            grp = ArchJEPA(w, cname, **kw)
            for seed in seeds:
                if (cname, b, Tl, seed) in done_long:
                    continue
                r = grp.run_job(Tl, seed, milestones=tuple(range(1000, Tl + 1, 1000)))
                r['beta'] = b
                long_rows.append(r)
                done_long.add((cname, b, Tl, seed))
                tmp = long_path.with_suffix('.tmp')
                tmp.write_text(json.dumps(long_rows, indent=2), encoding='utf-8')
                tmp.replace(long_path)
            sub = [x for x in long_rows if x['name'] == cname and x['beta'] == b and x['T'] == Tl]
            print(f"LONG {cname} b={b} T={Tl}: linM={[x['lin_M'] for x in sub]} ARI={[x['km_ari'] for x in sub]}", flush=True)


if __name__ == '__main__':
    main()
