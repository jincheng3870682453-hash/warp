"""冻结底座后，拟合目标、输出跳连和 WideMJEPA 读回必须使用同一条路由。"""
import unittest
from unittest.mock import patch

import torch

from mjepa import solve
from mjepa.core import MJEPA, WideMJEPA
from mjepa.keypath import make_keys


class SolveRouteTest(unittest.TestCase):
    def setUp(self):
        rng = torch.Generator().manual_seed(37)
        self.model = MJEPA(dz=4, dkey=8, r_mem=2, n_hor=4).requires_grad_(False)
        self.z = {t: torch.randn(12, 4, generator=rng) for t in (-2, -1, 0, *solve.SHORT)}
        self.past = [self.z[t] for t in (-2, -1, 0)]

    def test_fit_targets(self):
        future = torch.stack([self.z[t] for t in solve.SHORT], 1)
        for mode, expected in [('signed', future - self.z[0][:, None]),
                               ('advance_cross_norm', future)]:
            with self.subTest(mode=mode), patch.object(solve, 'bank', return_value=self.z), \
                    patch.object(solve, 'ridge') as linear, patch.object(solve, 'solve') as fit:
                solve.fit_head(self.model, 0, mode)
                y = torch.cat([expected] * len(solve.TASKS))
                self.assertEqual(fit.call_count, 1 + len(solve.SHORT))
                self.assertTrue(torch.equal(fit.call_args_list[0].args[1], y))
                for j, call in enumerate(fit.call_args_list[1:]):
                    self.assertTrue(torch.equal(call.args[1], y[:, j:j+1]))
                self.assertTrue(torch.equal(linear.call_args.args[1],
                                            torch.cat([future] * len(solve.TASKS)).flatten(1)))

    def test_signed_legacy_and_advance_direct(self):
        m, past = self.model, self.past
        state = m.advance(m.advance(m.advance(past[0], past[0]), past[1]), past[2])
        self.assertTrue(torch.equal(solve.context_state(m, past, 'advance_cross_norm'), state))
        self.assertTrue(torch.equal(solve.aligned_keys(m, past, 'signed'), make_keys(True, True)(m, past)))
        weights = list(torch.randn(4, m.dz, 3 * m.dz + m.dkey, generator=torch.Generator().manual_seed(9)))
        for mode, skip in [('signed', True), ('advance_cross_norm', False)]:
            with self.subTest(mode=mode):
                k = solve.aligned_keys(m, past, mode)
                shared = k @ weights[0].T
                expected = torch.stack([k[:, j] @ w.T for j, w in enumerate(weights)], 1)
                if skip:
                    shared = past[-1][:, None] + shared
                    expected = torch.stack([past[-1] + k[:, j] @ w.T for j, w in enumerate(weights)], 1)
                self.assertTrue(torch.equal(solve.predict_model(m, past, weights[0], past[-1], mode), shared))
                self.assertTrue(torch.equal(solve.predict_model(m, past, weights, past[-1], mode), expected))
                wide = solve.make_wide(m, weights, mode)
                restored = WideMJEPA.from_base(m)
                restored.residual = not skip
                restored.load_state_dict(wide.state_dict())
                self.assertIs(restored.residual, skip)
                pred = solve.predict_model(m, past, restored, past[-1], mode)
                torch.testing.assert_close(pred, expected)
                self.assertTrue(torch.equal(pred, solve.predict_model(m, past, wide, past[-1], mode)))


if __name__ == '__main__':
    unittest.main()
