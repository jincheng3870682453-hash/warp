"""Freeze protocol, fit on probes only, score separately, and verify or replay."""
import argparse
from pathlib import Path

import numpy as np
import torch

from .. import sensor, online, study
from ..three_plate import experiment as prior, stats
from . import apparatus as env, policy, score

HERE = Path(__file__).resolve().parent
PLAN, LOG, MODEL, FIT, PANEL, ACTIONS, RESULT = [HERE/name for name in
    ('plan.json', 'calibration.npz', 'models.npz', 'fit.json', 'test.npz', 'choices.npz', 'results.json')]
CASES = ('original', 'linked')


def spec():
    prior.guard()
    files = [Path(m.__file__) for m in (env, policy, score, stats, sensor, online)]
    files += [Path(__file__).resolve(), prior.PLAN, prior.HERE/'REPORT.md', online.MODELS,
              HERE.parents[1]/'worlds.py',
              HERE.parents[1]/'mirror.py', HERE.parents[1]/'question.py', HERE.parents[1]/'vector_world.py']
    return dict(files=[study.mark(f) for f in files],
        goal='Distinguish recovering useful global times from contextual sensing without task targets',
        seeds=list(env.STARTS), n=env.N, test=env.TEST, m=env.M, times=list(env.TIMES),
        alternatives=list(env.WORDS), pulse=list(env.PULSE), sd=env.JITTER,
        apparatus='Same camera and laws as original. Original A only. Linked A if dx<=0 else B; '
            'dx is the horizontal change at t=2. Same t=0..4 and t=8. Verify state and pixels. '
            'Linked cue is engineered. Independent: equal mix of A and B per held-out scene.',
        calibration='Per fit and environment: one assigned time and one signed random axis per scene. '
            'Four task observations then 8 extra kicks and three new noisy exposures for a closed trial. '
            'No task q, y, decoder, other time or optimal time. Matched sham branch only for control. '
            'Same scenes across matched environments and sham; no pooling.',
        learning='Sign-corrected trial midpoint minus average endpoints. Residuals vs interpolated '
            'coast at t=2 and the assigned time. Four-fold least squares per axis/time and early '
            'displacement quadrant. Minimize out-of-fold response MSE. Gate: choose one of horizontal '
            'or vertical sign and a time on each side. No switch penalty. Axis-balanced risks.',
        alternatives_policy=list(policy.NAMES),
        controls='fixed=lowest global probe risk; gain=max error reduction vs omitting selected reading; '
            'coast=sham; permuted=break within-axis pairing; passive=max unpredictable motion; '
            'unsigned=remove pulse sign; pooled=pool quadrant fits. shuffle=exact expectation preserving '
            'per-fit proportions; uniform=uniform arms. physics=known design stability from executed '
            'program, privileged timing benchmark, not part of success gate.',
        downstream='Common frozen per-time probe reader per fit. Uses executed program ID after closing '
            'for all controls. Known linear combination and gain 7.625/4 map two responses to an unseen '
            'diagonal query, four floats of memory. Same held-out query and target across paths. '
            'Also cross-check timing with five frozen task-trained heads on A only, paired by index.',
        criteria='Control minus probe MSE positive in all five fits and paired pointwise lower 95% >0. '
            'Active: beat each fixed time, global probe fixed, uniform and shuffle. Original and existing '
            'separately. Linked joint: active AND beat coast, permuted, unsigned, passive AND '
            'positive interaction of shuffle advantage vs independent assignment. Ties fail. '
            'Report gain, pooled, physics, A/B timing profiles and independent controls descriptively.',
        paired='Resample shared test scenes after averaging replicas. Conditional on calibration fits and '
            'action mix; not over new training sets. Intervals are not simultaneous.',
        folds=policy.FOLDS, draws=stats.DRAWS, bootstrap_seed=stats.SEED,
        torch=str(torch.__version__), numpy=np.__version__, threads=1)


def generate(cam):
    rows = []
    for seed in env.STARTS:
        rows.append(env.training(cam, seed))
        print('closed, training', seed, flush=True)
    return {k: np.stack([row[k] for row in rows]) for k in rows[0]}


def train(log):
    models = {}
    for case in CASES:
        rows = []
        for i, seed in enumerate(env.STARTS):
            obs = log[case][i]
            fields = (obs, log['arm'][i], log['axis'][i], log['sign'][i], log['probe'][i])
            fit = policy.fit(*fields, log['coast'][i], seed)
            program = log['route'][i] if case == 'linked' else np.zeros(env.N, dtype=int)
            fit['reader'] = policy.train_reader(*fields, program)
            rows.append(fit)
        for key in rows[0]:
            models[case+'_'+key] = np.stack([row[key] for row in rows])
    return models


def describe(m):
    info = dict(plan=study.mark(PLAN), log=study.mark(LOG), models=study.mark(MODEL))
    for case in CASES:
        rule = m[case+'_rule'].copy()
        rule[:, :, 1:] += 3
        risk = m[case+'_risk']
        info[case] = {name:dict(gate_times=rule[:, j].tolist(), risk=risk[:, j].tolist())
                      for j, name in enumerate(policy.NAMES)}
        print(case, 'gate, minus, plus:', rule[:, 0].tolist(), 'global:', rule[:, 1, 1].tolist())
    return info


def run(mode):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if mode == 'lock':
        if any(p.exists() for p in (PLAN, LOG, MODEL, FIT, PANEL, ACTIONS, RESULT)):
            raise FileExistsError('No overwrites')
        prior.save_or_match(PLAN, spec(), True)
    if prior.read(PLAN) != spec():
        raise ValueError('Protocol changed')
    if mode == 'lock':
        return
    create = mode == 'fit'
    cam = sensor.Sensor() if mode in ('fit', 'replay') else None
    log = study.archive(LOG, generate(cam) if cam else None, create)
    m = study.archive(MODEL, train(log), create)
    prior.save_or_match(FIT, describe(m), create)
    if mode != 'fit':
        fresh = mode == 'run'
        if fresh:
            cam = sensor.Sensor()
        z = study.archive(PANEL, env.test_panel(cam) if cam else None, fresh)
        prefix = z['x'][:, [0, 2]].copy()
        choices = {case: score.schedule(m[case+'_rule'], prefix) for case in CASES}
        acts = study.archive(ACTIONS, choices, fresh)
        result = score.evaluate(z, m, acts)
        result.update(fit=study.mark(FIT), panel=study.mark(PANEL), actions=study.mark(ACTIONS))
        prior.save_or_match(RESULT, result, fresh)
    if prior.read(PLAN) != spec():
        raise ValueError('Inputs changed during run')
    print(mode, 'verified', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('lock', 'fit', 'run', 'verify', 'replay'))
    run(parser.parse_args().mode)
