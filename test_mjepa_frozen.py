"""Synthetic regressions for the frozen diagnostics. Never load project checkpoints."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import torch

from mjepa import frozen
from mjepa.forks import metrics
from mjepa.frozen_archive import archive, decompose
from mjepa.frozen_pairs import first_window, two_position_reference, candidate_scores
from mjepa.world import SHADE, World


def example(n=6):
    y = np.full((n, 2, 2, 3, 2), 32.)
    y[:, 0] += 10
    y[:, 1] -= 10
    return np.arange(n), y, np.repeat(y[:, None], 2, axis=1)


def cell(report, h='h8', obj='ball0', split='all'):
    return report['scores'][h][obj][split]


class PhysicalTest(unittest.TestCase):
    def test_right_direction_one_percent_amplitude(self):
        ids, y, p = example()
        stats = cell(frozen.report(ids, y, 32 + .01 * (p - 32)))['metrics']
        for key in ('clean_choice', 'clean_match', 'clean_cosine'):
            self.assertAlmostEqual(stats[key], 1)
        self.assertAlmostEqual(stats['clean_alpha'], .01)
        self.assertAlmostEqual(stats['clean_amplitude_ratio'], .01)
        self.assertAlmostEqual(stats['clean_branch_skill'], .0199)
        self.assertAlmostEqual(stats['clean_rmse'], 9.9)

    def test_perfect_blind_reversed(self):
        ids, y, p = example()
        for scale, skill, acc in [(1., 1., 1.), (0., 0., .5), (-1., -3., 0.)]:
            stats = cell(frozen.report(ids, y, 32 + scale * (p - 32)))['metrics']
            self.assertAlmostEqual(stats['bg_branch_skill'], skill)
            self.assertEqual(stats['bg_choice'], acc)
            self.assertEqual(stats['clean_match'], acc)
            self.assertEqual(stats['clean_alpha'], scale)
            self.assertEqual(stats['clean_cosine'], scale if scale else None)

    def test_invariant_background_and_decompositions(self):
        ids, y, p = example()
        rng = np.random.default_rng(5)
        p += rng.normal(size=p.shape)
        r = frozen.report(ids, y, p)
        for h in ('h4', 'h8'):
            for obj in frozen.OBJECTS:
                m = cell(r, h, obj)['metrics']
                for prefix in ('clean_', 'bg_'):
                    self.assertAlmostEqual(m[prefix + 'mse'],
                                           m[prefix + 'midpoint_mse'] + m[prefix + 'branch_mse'])
                    self.assertAlmostEqual(m[prefix + 'branch_skill'],
                                           2 * m[prefix + 'alpha'] - m[prefix + 'amplitude_ratio']**2)
                self.assertAlmostEqual(m['bg_drift_rms']**2,
                                       m['bg_midpoint_drift_rms']**2 + m['bg_branch_drift_rms']**2)
        self.assertAlmostEqual(cell(r)['metrics']['bg_drift_rms'],
                               np.sqrt(((p[:, 0, :, 1, 0] - p[:, 1, :, 1, 0])**2).mean()))

    def test_midpoint_and_branch_drift_separated(self):
        ids, y, p = example()
        p[:, 1, 0] += 5
        p[:, 1, 1] += 1
        before = p.copy()
        stats = cell(frozen.report(ids, y, p))['metrics']
        self.assertEqual(stats['bg_midpoint_drift_rms'], 3.)
        self.assertEqual(stats['bg_branch_drift_rms'], 2.)
        self.assertAlmostEqual(stats['bg_relative_drift'], np.sqrt(13) / 10)
        np.testing.assert_array_equal(p, before)

    def test_per_ball_errors_can_cancel_in_centroid(self):
        self.assertEqual(frozen.SHADES, SHADE)
        ids, y, p = example()
        p[..., 0, :] += 7
        p[..., 1, :] -= 10
        r = frozen.report(ids, y, p)
        for obj, value in zip(frozen.OBJECTS, (7, 10, 0, 0)):
            self.assertAlmostEqual(cell(r, obj=obj)['metrics']['clean_rmse'], value)

    def test_whole_pair_calibration_by_horizon(self):
        ids, y, p = example()
        y[0, 0, 0, 2] = [10, 54]
        y[1, 1, 0, 1, 1] = 54.01
        r = frozen.report(ids, y, p, draws=20)
        for obj in frozen.OBJECTS:
            self.assertEqual(cell(r, 'h4', obj, 'in')['n_pairs'], 5)
            self.assertEqual(cell(r, 'h4', obj, 'out')['n_pairs'], 1)
            self.assertIsNone(cell(r, 'h4', obj, 'out')['ci95']['bg_rmse'])
            self.assertIsNone(cell(r, 'h8', obj, 'out')['metrics'])
        json.dumps(r, allow_nan=False)

    def test_no_true_separation_or_strong_error(self):
        ids, y, p = example()
        y[:] = 32
        r = frozen.report(ids, y, p, strong=y[:, 0], draws=6)
        stats = cell(r)['metrics']
        for key in ('bg_branch_skill', 'clean_alpha', 'bg_relative_drift', 'G_oracle_mid', 'G_strong'):
            self.assertIsNone(stats[key])
        self.assertEqual(stats['clean_choice'], .5)
        self.assertEqual(stats['clean_rmse'], 10.)
        json.dumps(r, allow_nan=False)

    def test_strong_is_not_oracle(self):
        ids, y, p = example()
        p[:, 1] += 5
        r = frozen.report(ids, y, p, strong=y.mean(axis=1) + 10)
        m = cell(r)['metrics']
        self.assertAlmostEqual(m['G_oracle_mid'], .75)
        self.assertAlmostEqual(m['G_strong'], .875)
        self.assertNotIn('G', m)

    def test_group_bootstrap_matches_direct_recalculation(self):
        ids, y, p = example()
        rng = np.random.default_rng(9)
        y += rng.normal(size=y.shape)
        p += rng.normal(size=p.shape) * 8
        strong = y.mean(axis=1) + 1
        report = frozen.report(ids, y, p, strong=strong, draws=75, bootstrap_seed=155)
        indices = np.random.default_rng(155).integers(0, len(ids), (75, len(ids)))
        for h, obj in ((0, 0), (1, 2)):
            yy, pp = y[indices, :, h, obj], p[indices, :, :, h, obj]
            worst = ((pp - yy[:, :, None])**2).mean(axis=(1, 3, 4)).max(axis=-1)
            denom = ((strong[indices, h, obj][:, :, None] - yy)**2).mean(axis=(1, 2, 3))
            d = yy[:, :, 0] - yy[:, :, 1]
            pd = pp[:, :, 0, 0] - pp[:, :, 0, 1]
            skill = 1 - ((pd - d)**2).sum(axis=(1, 2)) / (d**2).sum(axis=(1, 2))
            ci = cell(report, ('h4', 'h8')[h], frozen.OBJECTS[obj])['ci95']
            for name, samples in [('G_strong', 1 - worst / denom), ('clean_branch_skill', skill)]:
                np.testing.assert_allclose(ci[name], np.quantile(samples, [.025, .975]))

    def test_reject_bad_inputs(self):
        ids, y, p = example()
        for bad in (np.zeros_like(ids), -ids, ids.astype(float), ids[:-1]):
            with self.assertRaises(ValueError):
                frozen.report(bad, y, p)
        with self.assertRaises(ValueError):
            frozen.report(ids, y, p, draws=-1)
        with self.assertRaises(ValueError):
            frozen.report(ids, y, p[:, 0])
        p[0, 0, 1, 0, 1, 1] = np.nan
        with self.assertRaises(ValueError):
            frozen.report(ids, y, p)


class PairTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.b = first_window(np.arange(10))

    def test_shared_k_and_candidates_no_history_leak(self):
        b = self.b
        for bg in (0, 1):
            a, u = b.query(bg, 0, two_frame=True)
            c, v = b.query(bg, 1, two_frame=True)
            np.testing.assert_array_equal(a, c)
            np.testing.assert_array_equal(u, v)
            self.assertFalse(np.any(np.all(b.history[:, bg, 0, 0] == b.history[:, bg, 1, 0],
                                           axis=(1, 2, 3))))
            self.assertFalse(np.shares_memory(u, b.candidates))
        self.assertFalse(np.array_equal(b.history[:, 0], b.history[:, 1]))

    def test_seed_order_and_chunk_invariance(self):
        sub = first_window([7, 0, 4])
        for name in ('history', 'candidates', 'truth', 'label_a', 'strong'):
            np.testing.assert_array_equal(getattr(self.b, name)[[7, 0, 4]], getattr(sub, name))
        with self.assertRaises(ValueError):
            first_window([2, 2])
        with self.assertRaises(ValueError):
            first_window(np.arange(257))

    def test_forecast_sees_only_history_and_restores_pair_order(self):
        b = self.b
        def toy_forecast(history):
            self.assertEqual(history.shape, (4 * len(b.motion_seed), 3, 1, 64, 64))
            values = history[:, 0].sum(axis=(1, 2, 3))
            history[:] = 0  # the evaluator should not corrupt later queries
            return np.broadcast_to(values[:, None, None, None], (len(values), 2, 3, 2))

        values = b.history[:, :, :, 0].sum(axis=(-1, -2, -3))
        p = b.predict_positions(toy_forecast)
        np.testing.assert_array_equal(values, p[:, :, :, 0, 0, 0])
        np.testing.assert_array_equal(p, b.predict_positions(toy_forecast, shuffle_seed=25))
        r = frozen.report(b.motion_seed, b.truth, p, strong=b.strong)
        self.assertEqual(cell(r)['n_pairs'], len(b.motion_seed))
        self.assertIn('G_strong', cell(r)['metrics'])

    def test_reject_centroid_only_forecast(self):
        with self.assertRaisesRegex(ValueError, 'per-ball'):
            self.b.predict_positions(lambda h: np.ones((len(h), 2, 2)))

    def test_order_matches_rendered_truth_and_independent_target(self):
        b = self.b
        self.assertEqual(set(b.label_a.tolist()), {0, 1})
        w = World(bg_persist=.15, bg_fresh=0, seed=35).reset(2)
        for i in range(len(b.label_a)):
            # Regenerate only the target background from the designated independent stream.
            target = np.random.default_rng(np.random.SeedSequence(i).spawn(4)[2]).normal(size=(8, 8))
            w.bg[:] = (target - target.mean()) / target.std()
            for j, h in enumerate(frozen.HORIZONS):
                w.st[..., :2] = b.truth[i, :, j]
                w.shift = .25 * h
                order = [b.label_a[i], 1 - b.label_a[i]]
                np.testing.assert_array_equal(b.candidates[i, j, order], w.render().numpy())

    def test_two_frame_negative_control_and_leak(self):
        b = self.b
        z = np.zeros((len(b.label_a), 2, 2, 2))
        stats = candidate_scores(z, b.label_a, two_frame=True)
        np.testing.assert_allclose(stats['log_loss'], np.log(2))
        z[:] = np.arange(len(z))[:, None, None, None] - 4
        stats = candidate_scores(z, b.label_a, two_frame=True)
        np.testing.assert_array_equal(stats['accuracy'], np.full((2, 2), .5))
        self.assertGreater(np.min(stats['log_loss']), np.log(2))
        z[0, 0, 0, 0] += .5
        with self.assertRaisesRegex(ValueError, 'two-frame'):
            candidate_scores(z, b.label_a, two_frame=True)

    def test_correct_candidate_logits_include_both_answers(self):
        b = self.b
        z = np.empty((len(b.label_a), 2, 2, 2))
        z[:, :, 0] = (1 - 2 * b.label_a)[:, None, None]
        z[:, :, 1] = -z[:, :, 0]
        stats = candidate_scores(z, b.label_a)
        np.testing.assert_array_equal(stats['accuracy'], np.ones((2, 2)))
        with self.assertRaises(ValueError):
            candidate_scores(z, b.label_a, two_frame=True)
        with self.assertRaises(ValueError):
            candidate_scores(z[:, 0], b.label_a)

    def test_strong_reflects_both_walls(self):
        centers = np.array([4., 16., 32., 48., 60.])
        ref = two_position_reference(centers, centers, 8)
        samples = centers + np.linspace(-16.2, 16.2, 100001)[:, None]
        folded = 64 - abs(samples % 128 - 64)
        numerical = (folded[1:-1].sum(0) + .5 * (folded[0] + folded[-1])) / 100000
        np.testing.assert_allclose(ref, numerical, atol=1e-7, rtol=0)
        np.testing.assert_allclose(two_position_reference(centers, centers, 4)[1:4], centers[1:4])


class ArchiveTest(unittest.TestCase):
    def test_same_space_as_existing_forks(self):
        rng = np.random.default_rng(34)
        y = rng.normal(size=(2, 24, 5))
        p = rng.normal(size=(2, 24, 5)) + .2 * y
        copy = np.zeros_like(y)
        row = {k: metrics(torch.tensor(z), torch.tensor(y))
               for k, z in [('real', y), ('model', p), ('copy', copy)]}
        row['model']['px'] = 3
        r = decompose(row)
        m, d = y.mean(axis=0), (y[0] - y[1]) / 2
        pm, pd = p.mean(axis=0), (p[0] - p[1]) / 2
        self.assertAlmostEqual(r['alpha'], (pd * d).sum() / (d**2).sum())
        self.assertAlmostEqual(r['branch_mse'], ((pd - d)**2).mean())
        self.assertAlmostEqual(r['midpoint_mse'], ((pm - m)**2).mean())
        self.assertAlmostEqual(r['branch_gain'] + r['midpoint_gain'], r['gain_vs_copy'])
        row['copy']['delta_skill'] = .1
        with self.assertRaises(ValueError):
            decompose(row)

    def test_missing_variant_not_silently_replaced(self):
        with self.assertRaises(ValueError):
            archive({'runs': [{'head_kind': 'wide', 'suppress': True}]}, suppress=False)

    def test_cli_roundtrip_with_controls(self):
        ids, y, p = example(3)
        root = Path(__file__).resolve().parent
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            path = Path(tmp) / 'synthetic.npz'
            np.savez(path, motion_seed=ids, truth=y, prediction=p, strong=y.mean(1),
                     real=p, copy=np.full_like(p, 32.), linear=p + .5)
            cmd = [sys.executable, '-B', '-X', 'utf8', '-m', 'mjepa.frozen', str(path), '--draws', '10']
            res = subprocess.run(cmd, cwd=root, check=True, capture_output=True, encoding='utf8')
            output = json.loads(res.stdout)
            self.assertEqual(set(output), {'prediction', 'real', 'copy', 'linear'})
            self.assertEqual(cell(output['prediction'])['metrics']['clean_branch_skill'], 1)
            self.assertEqual(cell(output['copy'])['metrics']['clean_branch_skill'], 0)
            self.assertEqual(cell(output['linear'])['metrics']['clean_rmse'], .5)


if __name__ == '__main__':
    unittest.main()
