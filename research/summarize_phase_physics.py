"""Summarize all v0.7 JEPA latent-phase physics JSON results into one summary JSON.

Usage:
    python research/summarize_phase_physics.py --results-dir results
"""
import argparse
import json
import math
import os
import sys

import numpy as np
import torch
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'research'))

from jepa_phase_physics import (  # noqa: E402
    GaussianStateWorld, step_env,
)


def load(d, name, default=None):
    p = os.path.join(d, name)
    if not os.path.exists(p):
        return default
    return json.load(open(p))


def corr(x, y):
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if len(x) < 3 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return 0.0
    return round(float(np.corrcoef(x, y)[0, 1]), 4)


def mean_std(vals):
    vals = [float(v) for v in vals]
    return round(float(np.mean(vals)), 4), round(float(np.std(vals)), 4)


def policy_baselines():
    # Discrete random action policy, identical episode setup to closed_loop_mpc
    g = torch.Generator().manual_seed(999)
    n_ep = 512
    s = torch.randint(0, 3, (n_ep, 4), generator=g)
    goal = torch.randint(0, 3, (n_ep, 4), generator=g)
    while True:
        bad = (goal != s).sum(1) < 2
        if not bad.any():
            break
        goal[bad] = torch.randint(0, 3, (int(bad.sum()), 4), generator=g)
    reached = torch.zeros(n_ep, dtype=torch.bool)
    for _ in range(8):
        a = torch.randint(0, 2, (n_ep, 4), generator=g).float()
        s = step_env(s, a)
        reached |= (s == goal).all(1)
    disc_rand_plan = round(float(reached.float().mean()), 4)
    disc_rand_ham = round(float((s != goal).float().sum(1).mean()), 3)

    world = GaussianStateWorld(q_seed=991, sigma_n=3.0, seed=0)
    g = torch.Generator().manual_seed(999)
    n_ep = 192
    s = torch.randn(n_ep, 4, generator=g) / world.s_scale_inv
    goal = torch.randn(n_ep, 4, generator=g) / world.s_scale_inv
    d0 = torch.sqrt(((world.normalize(s) - world.normalize(goal)) ** 2).sum(-1))
    reached = torch.zeros(n_ep, dtype=torch.bool)
    for _ in range(10):
        a = torch.randint(0, 2, (n_ep, 4), generator=g).float()
        s = s @ world.M.T + (a - 0.5) @ world.B.T + world.sigma_e * torch.randn(n_ep, 4, generator=g)
        reached |= ((world.normalize(s) - world.normalize(goal)) ** 2).sum(-1) < 0.6
    df = torch.sqrt(((world.normalize(s) - world.normalize(goal)) ** 2).sum(-1))

    s2 = torch.randn(n_ep, 4, generator=g) / world.s_scale_inv
    reached0 = torch.zeros(n_ep, dtype=torch.bool)
    for _ in range(10):
        s2 = s2 @ world.M.T + world.sigma_e * torch.randn(n_ep, 4, generator=g)
        reached0 |= ((world.normalize(s2) - world.normalize(goal)) ** 2).sum(-1) < 0.6
    df0 = torch.sqrt(((world.normalize(s2) - world.normalize(goal)) ** 2).sum(-1))
    return dict(
        discrete_random_action=dict(plan_succ=disc_rand_plan, plan_ham=disc_rand_ham,
                                    note='uniform a in {0,1}^4, 8 steps, same init/goal seed'),
        discrete_label_chance_readout=round((1.0 / 3.0) ** 4, 4),
        gauss_random_action=dict(plan_succ=round(float(reached.float().mean()), 4),
                                 rel_goal_dist=round(float((df / d0).mean()), 4)),
        gauss_neutral_action=dict(plan_succ=round(float(reached0.float().mean()), 4),
                                  rel_goal_dist=round(float((df0 / d0).mean()), 4)),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results-dir', default=os.path.join(ROOT, 'results'))
    args = ap.parse_args()
    D = args.results_dir
    S = {}

    # 1. Restoring forces
    f = load(D, 'jepa_phase_forces.json', {})
    S['forces'] = {}
    for k, v in f.items():
        dl, fl = np.array(v['deltas']), np.array(v['forces'])
        i4 = int(np.argmin(np.abs(dl - 1e-4)))
        i3 = int(np.argmin(np.abs(dl - 1e-3)))
        S['forces'][k] = dict(alpha=v['alpha'], abs_F_1e4=abs(float(fl[i4])),
                              abs_F_1e3=abs(float(fl[i3])),
                              ratio_F_1e4_over_1e3=round(float(abs(fl[i4] / fl[i3])), 4))

    # 2. Random-init encoder baseline & random policy baseline
    rb = load(D, 'jepa_phase_random_baseline.json', [])
    if rb:
        S['untrained_encoder_baseline'] = {
            'z_readout_mean': mean_std([r['z_readout'] for r in rb])[0],
            'erank_mean': mean_std([r['erank'] for r in rb])[0],
            'plan_succ_mean': mean_std([r['plan_succ'] for r in rb])[0],
            'same_state_cos_mean': mean_std([r['same_state_cos'] for r in rb])[0],
        }
    S['policy_baselines'] = policy_baselines()
    from jepa_phase_physics import make_discrete_world_and_model, encoder_weight_norms
    wr = []
    for s in range(3):
        _, m0 = make_discrete_world_and_model(seed=s)
        wr.append(encoder_weight_norms(m0)['per_channel_weight_ratio'])
    S['untrained_weight_ratio_mean'] = mean_std(wr)[0]

    # 3. Scan lambda (105 models)
    scan = load(D, 'jepa_phase_scan_lambda.json', [])
    if scan:
        S['scan_105_correlations_with_plan'] = {k: corr([r[k] for r in scan], [r['plan_succ'] for r in scan])
                                                for k in ['erank', 'zstd', 'z_readout', 'same_state_cos']}
        S['scan_table'] = []
        for reg in ['sigreg', 'hard_nce', 'mom2', 'vic', 'logdet']:
            for w in sorted(set(r['w'] for r in scan if r['reg'] == reg)):
                sub = [r for r in scan if r['reg'] == reg and r['w'] == w]
                S['scan_table'].append(dict(reg=reg, w=w, n=len(sub), **{
                    k: mean_std([r[k] for r in sub])[0]
                    for k in ['z_readout', 'plan_succ', 'erank', 'same_state_cos', 'zstd']
                }))

    # 4. C1 crystal / group / topological metrics (54 models)
    c1 = load(D, 'jepa_phase_crystal.json', [])
    if c1:
        S['c1_54_correlations_with_plan'] = {k: corr([r[k] for r in c1], [r['plan_succ'] for r in c1])
                                             for k in ['erank', 'zstd', 'z_readout', 'same_state_cos', 'k_topo', 'topo_width', 'l_topo', 'km_ari', 'g_overlap', 'g_angle_std']}
        S['c1_table'] = []
        for reg in ['hard_nce', 'sigreg', 'mom2', 'vic', 'logdet', 'bare']:
            ws = sorted(set(r['w'] for r in c1 if r['reg'] == reg))
            for w in ws:
                sub = [r for r in c1 if r['reg'] == reg and r['w'] == w]
                keys = ['z_readout', 'plan_succ', 'erank', 'same_state_cos', 'zstd', 'r2_state', 'km_ari',
                        'topo_width', 'l_topo', 'kurt', 'plan_bin', 'plan_ext012',
                        'cos_a0', 'cos_a1', 'cos_a2', 'cos_a3', 'per_channel_weight_ratio',
                        'g_add_r2', 'g_overlap', 'g_angle_std', 'g_norm_cv', 'g_eig_mod_mean', 'g_root_err_deg']
                row = dict(reg=reg, w=w, n=len(sub),
                           k_topo_mode=int(np.bincount([int(r['k_topo']) for r in sub]).argmax()))
                for k in keys:
                    if k in sub[0]:
                        row[k] = mean_std([r[k] for r in sub])[0]
                S['c1_table'].append(row)

        # Group metrics averaged per regularizer family
        S['group_by_reg'] = {}
        for reg in sorted(set(r['reg'] for r in c1)):
            sub = [r for r in c1 if r['reg'] == reg]
            S['group_by_reg'][reg] = {k: mean_std([r[k] for r in sub])
                                      for k in ['g_add_r2', 'g_overlap', 'g_angle_std', 'g_norm_cv',
                                                'g_eig_mod_mean', 'g_root_err_deg', 'g_sval9_over_sval8', 'z_readout', 'plan_succ']}

        # Betti plateau quantization
        wide = [r for r in c1 if r['topo_width'] >= 0.3]
        narrow = [r for r in c1 if r['topo_width'] < 0.3]
        def is_pow3(k):
            if k < 1:
                return False
            while k % 3 == 0:
                k //= 3
            return k == 1
        pow3_hi = lambda k: k in (3, 9, 27, 81)
        a = sum(pow3_hi(r['k_topo']) for r in wide)
        b = len(wide) - a
        c_hi = sum(pow3_hi(r['k_topo']) for r in narrow)
        d_hi = len(narrow) - c_hi
        fisher_p = float(stats.fisher_exact([[a, b], [c_hi, d_hi]])[1])
        S['betti_quantization'] = dict(
            n_wide=len(wide), n_wide_pow3=sum(is_pow3(r['k_topo']) for r in wide),
            n_wide_m1_to_4=a, n_narrow_m1_to_4=c_hi,
            fisher_m1_to_4_table=[[a, b], [c_hi, d_hi]], fisher_p=fisher_p,
            wide_k_counts={str(k): sum(r['k_topo'] == k for r in wide) for k in sorted(set(r['k_topo'] for r in wide))},
            wide_non_pow3=[dict(reg=r['reg'], w=r['w'], seed=r['seed'], k_topo=r['k_topo'], width=r['topo_width']) for r in wide if not is_pow3(r['k_topo'])],
            n_narrow=len(narrow), n_narrow_pow3=sum(is_pow3(r['k_topo']) for r in narrow),
            narrow_non_pow3_k_values=sorted(set(r['k_topo'] for r in narrow if not is_pow3(r['k_topo']))),
        )
        th_sens = {}
        for th in [0.25, 0.3, 0.35, 0.4]:
            ws_k = [r['k_topo'] for r in c1 if r['topo_width'] >= th]
            ns_k = [r['k_topo'] for r in c1 if r['topo_width'] < th]
            ta = sum(pow3_hi(k) for k in ws_k)
            tc = sum(pow3_hi(k) for k in ns_k)
            tp = float(stats.fisher_exact([[ta, len(ws_k) - ta], [tc, len(ns_k) - tc]])[1])
            th_sens[str(th)] = dict(n_wide=len(ws_k), wide_hits=ta, n_narrow=len(ns_k),
                                    narrow_hits=tc, fisher_p=tp)
        S['betti_quantization']['threshold_sensitivity'] = th_sens

        # Representative exemplars for visualization and narrative
        exemplars = {}
        for name, reg, w in [
            ('P0_aliasing', 'mom2', 0.003),
            ('P1_noise_fluid', 'sigreg', 0.1),
            ('P2_crystal_lattice', 'hard_nce', 1.0),
            ('P3_thermal_suspension', 'sigreg', 0.01),
            ('P0_three_point_crystal', 'mom2', 0.003),
        ]:
            sub = [r for r in c1 if r['reg'] == reg and r['w'] == w]
            if sub:
                best = max(sub, key=lambda r: r['z_readout']) if 'P3' in name else sub[0]
                exemplars[name] = {k: best[k] for k in best if k != 'factor_acc'}
        S['phase_exemplars'] = exemplars

    # 5. MLP encoder group geometry
    mlp = load(D, 'jepa_phase_mlp_group.json', [])
    if mlp:
        S['mlp_group'] = mlp
        conv = [r for r in mlp if r['reg'] == 'hard_nce' and r['z_readout'] > 0.9]
        S['mlp_converged_hard_nce_count'] = f'{len(conv)}/3'

    # 6. Rescue protocols (98 runs)
    res = load(D, 'jepa_phase_rescue.json', [])
    if res:
        S['rescue_by_proto'] = {}
        for p in sorted(set(r['proto'] for r in res)):
            sub = [r for r in res if r['proto'] == p]
            S['rescue_by_proto'][p] = dict(n=len(sub), **{k: mean_std([r[k] for r in sub])[0]
                                                          for k in ['z_readout', 'plan_succ', 'erank', 'k_topo', 'l_topo']})
        S['rescue_sigreg_w01'] = {}
        for p in sorted(set(r['proto'] for r in res)):
            sub = [r for r in res if r['proto'] == p and r['reg'] == 'sigreg' and r['w'] == 0.1]
            if sub:
                S['rescue_sigreg_w01'][p] = dict(read=[round(r['z_readout'], 3) for r in sub],
                                                 plan=[round(r['plan_succ'], 3) for r in sub])

    # 7. Hysteresis (20 loops)
    hyst = load(D, 'jepa_phase_hysteresis.json', [])
    if hyst:
        S['hysteresis'] = {}
        shared_w = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0]
        for reg in sorted(set(h['reg'] for h in hyst)):
            for dw in [200, 800]:
                loops = [h for h in hyst if h['reg'] == reg and h['dwell'] == dw]
                gaps, max_g = [], 0.0
                up03, dn03, up03_plan, dn03_plan = [], [], [], []
                up03_full, dn03_full = [], []
                for lp in loops:
                    up = {s['w']: s for s in lp['stages'] if s['branch'] == 'up'}
                    dn = {s['w']: s for s in lp['stages'] if s['branch'] == 'down'}
                    for w in shared_w:
                        g = abs(up[w]['z_readout'] - dn[w]['z_readout'])
                        gaps.append(g)
                        max_g = max(max_g, g)
                    up03.append(up[0.03]['z_readout'])
                    dn03.append(dn[0.03]['z_readout'])
                    up03_full.append(up[0.3]['z_readout'])
                    dn03_full.append(dn[0.3]['z_readout'])
                S['hysteresis'][f'{reg}_dwell{dw}'] = dict(
                    mean_gap=round(float(np.mean(gaps)), 4), max_gap=round(max_g, 4),
                    up_at_0p03=round(float(np.mean(up03)), 4), down_at_0p03=round(float(np.mean(dn03)), 4),
                    up_at_0p3=round(float(np.mean(up03_full)), 4), down_at_0p3=round(float(np.mean(dn03_full)), 4),
                )

    # 8. Nucleation curve & persistence (incl. self-unlearning)
    nuc = load(D, 'jepa_phase_nucleation.json', [])
    if nuc:
        S['nucleation_curve'] = {}
        for reg, w0 in [('sigreg', 0.1), ('mom2', 0.003)]:
            arr = []
            for ts in sorted(set(r['t_seed'] for r in nuc)):
                sub = [r for r in nuc if r['reg'] == reg and r['w'] == w0 and r['t_seed'] == ts]
                arr.append(dict(t_seed=ts, z_readout=mean_std([r['z_readout'] for r in sub])[0],
                                plan_succ=mean_std([r['plan_succ'] for r in sub])[0],
                                erank=mean_std([r['erank'] for r in sub])[0]))
            S['nucleation_curve'][f'{reg}_w{w0}'] = arr
    pers = load(D, 'jepa_phase_persistence.json', [])
    if pers:
        S['persistence_final'] = {}
        S['self_unlearning'] = {}
        S['persistence_curves'] = {}
        for reg, w0 in [('sigreg', 0.1), ('mom2', 0.003), ('vic', 0.003)]:
            tag = f'{reg}_w{w0}'
            S['persistence_final'][tag] = {}
            for mode in ['nucleated', 'fresh_init']:
                sub = [r for r in pers if r['reg'] == reg and r['w'] == w0 and r['mode'] == mode]
                finals = [max(r['hist'], key=lambda h: h['step']) for r in sub]
                S['persistence_final'][tag][mode] = dict(
                    read_mean=mean_std([h['z_readout'] for h in finals])[0],
                    plan_mean=mean_std([h['plan_succ'] for h in finals])[0],
                    n=len(sub))
            fresh = [r for r in pers if r['reg'] == reg and r['w'] == w0 and r['mode'] == 'fresh_init']
            steps = sorted(set(h['step'] for r in fresh for h in r['hist']))
            curve = []
            for st in steps:
                hs = [next(h for h in r['hist'] if h['step'] == st) for r in fresh]
                curve.append(dict(step=st, z_readout=round(float(np.mean([h['z_readout'] for h in hs])), 4),
                                  plan_succ=round(float(np.mean([h['plan_succ'] for h in hs])), 4)))
            S['persistence_curves'][tag] = dict(fresh=curve)
            peaks = []
            finals_r = []
            for r in fresh:
                pk = max(r['hist'], key=lambda h: h['z_readout'])
                peaks.append(dict(step=pk['step'], read=pk['z_readout']))
                finals_r.append(r['hist'][-1]['z_readout'])
            S['self_unlearning'][tag] = dict(peaks=peaks, final_reads=finals_r,
                                             mean_peak_read=round(float(np.mean([p['read'] for p in peaks])), 4),
                                             mean_final_read=round(float(np.mean(finals_r)), 4))

    # 9. Blind out-of-sample validation
    blind = load(D, 'jepa_phase_blind_val.json', [])
    if blind:
        S['blind_val'] = {}
        for reg, w in [('sigreg', 0.1), ('vic', 0.5)]:
            tag = f'{reg}_w{w}'
            S['blind_val'][tag] = {}
            for step in [1000, 2000, 3000]:
                fs_r, sd_r, fs_p, sd_p = [], [], [], []
                for q in [992, 993]:
                    for s in [5, 6, 7]:
                        rf = next(r for r in blind if r['reg'] == reg and r['q_seed'] == q and r['seed'] == s and r['proto'] == 'from_scratch')
                        rs = next(r for r in blind if r['reg'] == reg and r['q_seed'] == q and r['seed'] == s and r['proto'] == 'seeded_200')
                        hf = next(h for h in rf['hist'] if h['step'] == step)
                        hs = next(h for h in rs['hist'] if h['step'] == step)
                        fs_r.append(hf['z_readout']); sd_r.append(hs['z_readout'])
                        fs_p.append(hf['plan_succ']); sd_p.append(hs['plan_succ'])
                def stats_pair(a, b):
                    m_a, s_a = mean_std(a)
                    m_b, s_b = mean_std(b)
                    wins = sum(b[i] > a[i] for i in range(len(a)))
                    ties = sum(abs(b[i] - a[i]) < 1e-9 for i in range(len(a)))
                    non_tie = [(b[i] - a[i]) for i in range(len(a)) if abs(b[i] - a[i]) > 1e-9]
                    wp = float(stats.wilcoxon(non_tie).pvalue) if len(non_tie) >= 3 else None
                    tp = float(stats.ttest_rel(b, a).pvalue)
                    return dict(scratch_mean=m_a, scratch_std=s_a, seeded_mean=m_b, seeded_std=s_b,
                                wins=wins, ties=ties, n=len(a), wilcoxon_p=(round(wp, 5) if wp is not None else None),
                                ttest_p=round(tp, 5))
                S['blind_val'][tag][f'step{step}'] = dict(readout=stats_pair(fs_r, sd_r), plan=stats_pair(fs_p, sd_p))

    # 10. Sustain field after crystallization
    sus = load(D, 'jepa_phase_sustain.json', [])
    if sus:
        S['sustain'] = []
        for reg, w in sorted(set((r['reg'], r['w']) for r in sus)):
            sub = [r for r in sus if r['reg'] == reg and r['w'] == w]
            last = [r['hist'][-1] for r in sub]
            S['sustain'].append(dict(reg=reg, w=w, n=len(sub),
                                     read_3000=mean_std([h['z_readout'] for h in last])[0],
                                     min_read_3000=min(h['z_readout'] for h in last),
                                     plan_3000=mean_std([h['plan_succ'] for h in last])[0],
                                     erank_3000=mean_std([h['erank'] for h in last])[0]))
        n_ok = sum(r['hist'][-1]['z_readout'] >= 0.99 for r in sus)
        S['sustain_overall'] = dict(n_runs=len(sus), n_sustained_ge_0p99=n_ok,
                                    bare_n=len([r for r in sus if r['reg'] == 'bare']))

    # 11. Gaussian continuous world
    gw = load(D, 'jepa_phase_gauss_world.json', [])
    if gw:
        S['gauss_world'] = []
        for reg in ['sigreg', 'mom2', 'vic', 'logdet', 'hard_nce']:
            for w in [0.01, 0.1, 0.5]:
                sub = [r for r in gw if r['reg'] == reg and r['w'] == w]
                if sub:
                    S['gauss_world'].append(dict(reg=reg, w=w, **{k: mean_std([r[k] for r in sub])[0]
                                                                  for k in ['r2_state', 'erank', 'same_state_cos', 'plan_succ', 'rel_goal_dist']}))

    out = os.path.join(D, 'jepa_phase_summary.json')
    json.dump(S, open(out, 'w'), indent=2)
    print('Wrote summary ->', out)


if __name__ == '__main__':
    main()
