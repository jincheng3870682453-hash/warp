"""Extreme Pauli pressure scan on the label-free decoy world (reuses FPEngine)."""
import json
from pathlib import Path

from research.dynamics.first_principles_jepa import build_world, FPEngine, OUT_DIR


def cfgs():
    C = []
    def add(name, mode, **kw):
        C.append(dict(name=name, mode=mode, **kw))
    # fine + extreme pressure curve (pauli_dense: rep_w=5, trap_k=0.01)
    for d0 in [6.5, 8.0, 10.5, 12.0, 14.0, 16.0, 20.0]:
        add(f'X_dense_d{d0:g}', 'pauli_dense', d0=d0)
    # softer trap (higher trap_k keeps box tighter; here pauli_high trap=5e-3 rep=3)
    add('X_high_d12', 'pauli_high', d0=12.0)
    # no EMA teacher at high pressure (pure stop-grad target + Pauli repulsion!)
    add('X_noema_d9', 'pauli_dense', d0=9.0, ema=0.0)
    add('X_noema_d14', 'pauli_dense', d0=14.0, ema=0.0)
    # VFE precision weighting + strong Pauli
    add('X_vfepauli_d9', 'vfe_pauli', d0=9.0)
    add('X_vfepauli_d12', 'vfe_pauli', d0=12.0)
    return C


def main():
    world = build_world('cuda')
    eng = FPEngine(world, device='cuda', dz=32, batch_size=128)
    out = OUT_DIR / 'fp_pauli_extreme.json'
    rows = json.loads(out.read_text(encoding='utf-8')) if out.exists() else []
    done = {(r['name'], r['seed']) for r in rows}
    for c in cfgs():
        for s in range(4):
            if (c['name'], s) in done:
                continue
            r = eng.run_job(c, steps=4000, seed=s)
            rows.append(r)
            out.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding='utf-8')
            print(f"X {c['name']:18s} s{s} R2_S={r['R2_S']:.3f} linM={r['lin_M']:.3f} "
                  f"knnM={r['knn_M']:.3f} R2dec={r['R2_decoy']:.3f} erank={r['erank']} zstd={r['z_std']}", flush=True)


if __name__ == '__main__':
    main()
