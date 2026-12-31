"""冻结静态读出回归：使用渲染像素和固定池化，不读检查点。"""
import json
import unittest
from dataclasses import replace
from unittest.mock import patch

import numpy as np
import torch

from mjepa import bgfit, frozen, frozen_readout as probe, solve
from mjepa.frozen_pairs import first_window
from mjepa.train import DEV
from mjepa.world import SHADE, World


class Tiles(torch.nn.Module):
    """Stateless, weight-free stand-in. Not a forecasting model."""
    def target_encode(self, raw):
        assert not torch.is_grad_enabled()
        assert raw.shape[1:] == (1, 64, 64)
        return torch.nn.functional.avg_pool2d(raw, 8).flatten(1)


class StaticTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = Tiles().eval()
        cls.batch = first_window(np.arange(10))
        cls.reader = probe.fit(cls.model, n=512)

    def test_bank_fixed_identity_and_separate_center_fit(self):
        # Check all coordinates and both chunks, not only the dimensions.
        world = World(seed=834400, vscale=1, bg_persist=.15, bg_fresh=0)
        labels = []
        for _ in range(2):
            world.reset(256)
            labels.append(world.st[..., :2].copy())
        expected = np.concatenate(labels)
        raw, direct = bgfit.static(.15, 512, 834400)
        with patch.object(probe, 'ridge', wraps=bgfit.ridge) as ridge:
            reader = probe.fit(self.model, bg=.15, n=512)
        self.assertEqual(ridge.call_count, 2)
        (z, xy), (zc, c) = [call.args for call in ridge.call_args_list]
        self.assertEqual(xy.shape, (512, 6))
        np.testing.assert_array_equal(xy.cpu().numpy().reshape(-1, 3, 2), expected)
        self.assertIs(z, zc)
        with torch.no_grad():
            torch.testing.assert_close(z, self.model.target_encode(raw))
        torch.testing.assert_close(c, direct, rtol=0, atol=0)
        torch.testing.assert_close(reader.centroid(z), bgfit.ridge(z, direct)(z))
        self.assertFalse(torch.equal(reader.balls(z)[:, 0], reader.balls(z)[:, 1]))

    def test_six_channel_order_and_no_clipping(self):
        def six(z):
            return torch.tensor([-3., 68., 4., 2., 11., 1.], device=z.device).expand(*z.shape[:-1], 6)
        reader = replace(self.reader, _balls=six)
        z = torch.zeros(2, 2, reader.width, device=DEV)
        self.assertEqual(reader.balls(z).shape, (2, 2, 3, 2))
        self.assertEqual(reader.balls(z)[0, 1].tolist(), [[-3., 68.], [4., 2.], [11., 1.]])
        for k in [2, 5]:
            bad = replace(reader, _balls=lambda x: x[..., :k])
            with self.assertRaisesRegex(ValueError, 'six finite'):
                bad.balls(z)
        with self.assertRaisesRegex(ValueError, 'centroid'):
            replace(reader, _center=six).centroid(z)

    def test_actual_slot_decoding_then_ab_restore(self):
        b, reader = self.batch, self.reader
        self.assertEqual(set(b.label_a.tolist()), {0, 1})
        with patch.object(self.model, 'target_encode', wraps=self.model.target_encode) as enc:
            p, c = reader.real_positions(b)
        self.assertEqual(enc.call_count, 1)
        self.assertEqual(enc.call_args.kwargs, {})
        (pixels,) = enc.call_args.args
        np.testing.assert_array_equal(pixels.cpu().numpy(), b.candidates.reshape(-1, 1, 64, 64))
        self.assertEqual(p.shape, b.truth.shape)
        self.assertEqual(c.shape, (10, 2, 2, 2))
        # Independent loop: deliberately do not reuse vectorized indexing from production.
        expected = np.empty_like(p)
        direct = np.empty_like(c)
        for i, a in enumerate(b.label_a):
            for branch in (0, 1):
                for j in (0, 1):
                    frame = b.candidates[i, j, a if branch == 0 else 1 - a]
                    with torch.no_grad():
                        z = self.model.target_encode(torch.from_numpy(frame[None]).to(DEV))
                    expected[i, branch, j] = reader.balls(z)[0].cpu().numpy()
                    direct[i, branch, j] = reader.centroid(z)[0].cpu().numpy()
        np.testing.assert_allclose(p, expected, atol=1e-5)
        np.testing.assert_allclose(c, direct, atol=1e-5)
        flipped = replace(b, candidates=b.candidates[:, :, ::-1], label_a=1 - b.label_a)
        np.testing.assert_array_equal(reader.real_positions(flipped)[0], p)
        # Neither truth nor histories participate in reading frames.
        masked = replace(b, history=None, truth=None, strong=None)
        np.testing.assert_array_equal(reader.real_positions(masked)[1], c)

    def test_chunk_boundary_preserves_slot_and_horizon_order(self):
        b = self.batch
        # Repeat fixture pixels only to exercise chunking; never score these as new seeds.
        idx = (np.arange(65) * 7) % len(b.motion_seed)
        repeated = replace(b, motion_seed=np.arange(65), candidates=b.candidates[idx],
                           label_a=b.label_a[idx], history=None, truth=None, strong=None)
        p, c = self.reader.real_positions(b)
        with patch.object(self.model, 'target_encode', wraps=self.model.target_encode) as enc:
            expanded, direct = self.reader.real_positions(repeated)
        self.assertEqual([len(call.args[0]) for call in enc.call_args_list], [256, 4])
        np.testing.assert_allclose(expanded, p[idx], atol=1e-5)
        np.testing.assert_allclose(direct, c[idx], atol=1e-5)

    def test_real_report_not_forecast_and_matches_physical_rmse(self):
        reader, b = self.reader, self.batch
        r = reader.real_report(b)
        json.dumps(r, allow_nan=False)
        self.assertEqual(r['target_bg'], .15)
        self.assertEqual(r['calibration']['bg'], 0.)
        self.assertIn('not_forecast', r['kind'])
        p, c = reader.real_positions(b)
        np.testing.assert_allclose(np.average(p, axis=-2, weights=SHADE), c, atol=3e-5)
        # Compatibility check only: compare one RMSE column; never report this as drift.
        ref = frozen.report(b.motion_seed, b.truth, np.stack([p, p], axis=1))
        for h in ('h4', 'h8'):
            for label in ('all', 'in', 'out'):
                row = r['scores'][h][label]
                for name in frozen.OBJECTS:
                    old = ref['scores'][h][name][label]
                    self.assertEqual(row['n_pairs'], old['n_pairs'])
                    key = name if name != 'centroid' else 'centroid_from_balls'
                    self.assertAlmostEqual(row['rmse_px_per_axis'][key], old['metrics']['clean_rmse'])
        self.assertEqual(r['scores']['h4']['in']['n_pairs'], 9)
        self.assertEqual(r['scores']['h8']['in']['n_pairs'], 3)

    def test_same_frontend_for_bank_and_targets(self):
        with patch.object(solve, 'clean', side_effect=lambda raw, on: raw * .5) as clean:
            reader = probe.fit(self.model, bg=.15, on=True, n=256)
            r = reader.real_report(self.batch)
        self.assertEqual([(len(c.args[0]), c.args[1]) for c in clean.call_args_list],
                         [(256, True), (40, True)])
        self.assertEqual(r['calibration'], dict(bg=.15, suppress=True, n=256, seed=834400, ridge=.01))

    def test_invalid_bank_encoder_and_outputs(self):
        for kw in [dict(n=0), dict(n=255), dict(seed=-1), dict(bg=.2), dict(on='0')]:
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                probe.fit(self.model, **kw)
        with self.assertRaisesRegex(ValueError, 'eval-mode'):
            probe.fit(Tiles(), n=256)
        with patch.object(self.model, 'target_encode', return_value=torch.full((256, 3), torch.nan)):
            with self.assertRaisesRegex(ValueError, 'finite feature'):
                probe.fit(self.model, n=256)
        for z in [torch.zeros(1, 5), torch.full((1, 64), torch.inf)]:
            with self.assertRaises(ValueError):
                self.reader.balls(z)
        b = self.batch
        for bad in [replace(b, label_a=b.label_a + 2), replace(b, candidates=b.history)]:
            with self.assertRaises(ValueError):
                self.reader.real_report(bad)


class ReadabilityTest(unittest.TestCase):
    def test_cancelled_centroid_and_distinct_direct_output(self):
        y = np.full((2, 2, 2, 3, 2), 32.)
        p = y.copy()
        p[..., 0, :] += 7
        p[..., 1, :] -= 10
        r = probe.readability([0, 1], y, p, np.full((2, 2, 2, 2), 35.))
        for h in ('h4', 'h8'):
            m = r[h]['in']['rmse_px_per_axis']
            self.assertEqual([m[f'ball{i}'] for i in range(3)], [7., 10., 0.])
            self.assertAlmostEqual(m['centroid_from_balls'], 0.)
            self.assertAlmostEqual(m['centroid_direct'], 3.)
            self.assertEqual(r[h]['out'], {'n_pairs': 0, 'rmse_px_per_axis': None})

    def test_no_oracle_identity_matching_and_complete_pair_strata(self):
        y = np.full((2, 2, 2, 3, 2), 32.)
        y[..., 0, :] = [10, 54]
        y[..., 1, :] = [54, 10]
        y[1, 1, 1, 2, 1] = 54.01
        p = y[:, :, :, [1, 0, 2], :]
        c = np.average(y, axis=-2, weights=SHADE)
        r = probe.readability([5, 4], y, p, c)
        self.assertEqual(r['h4']['in']['n_pairs'], 2)
        self.assertEqual(r['h8']['in']['n_pairs'], 1)
        self.assertEqual(r['h8']['out']['n_pairs'], 1)
        self.assertEqual(r['h8']['out']['rmse_px_per_axis']['ball0'], 44.)
        self.assertEqual(r['h8']['out']['rmse_px_per_axis']['centroid_direct'], 0.)

    def test_invalid_shapes_seeds_and_nonfinite(self):
        y = np.zeros((2, 2, 2, 3, 2))
        c = y[..., 0, :]
        for seeds, p, center in [([1, 1], y, c), ([1, 2], c, c), ([1, 2], y, y),
                                 ([1, 2], y + np.nan, c), ([1, 2], y, c + np.inf)]:
            with self.assertRaises(ValueError):
                probe.readability(seeds, y, p, center)


if __name__ == '__main__':
    unittest.main()
