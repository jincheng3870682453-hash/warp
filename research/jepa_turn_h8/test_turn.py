"""Contract tests: run from G:/JPEA with python -B -m unittest research.jepa_turn_h8.test_turn."""
from dataclasses import replace
from hashlib import sha256
import json
import unittest

import torch

from . import candidate as c
from .evaluate import routes


class TestTurn(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.w = c.load_wide(0, 'cpu')
        cls.cfg = c.settings()
        cls.x = next(routes(3018842, 40))[1][:48]
        cls.y = c.predict(cls.w, cls.x)

    def test_unshuffled_and_single(self):
        order = torch.randperm(len(self.x), generator=torch.Generator().manual_seed(451))
        shuffled = c.predict(self.w, self.x[order])
        torch.testing.assert_close(shuffled, self.y[order], atol=2.e-5, rtol=1.e-4)
        for idx in [1, 6, 27, 29]:
            out = c.predict(self.w, self.x[idx:idx+1])
            torch.testing.assert_close(out[0], self.y[idx], atol=2.e-5, rtol=1.e-4)

    def test_short_horizons_and_no_mutation(self):
        before = {k: v.clone() for k, v in self.w.state_dict().items() if torch.is_tensor(v)}
        image = self.x.clone()
        old, new = c.compare(self.w, self.x)
        with torch.inference_mode():
            z = self.w.encode(self.x.flatten(0, 1)).reshape(len(self.x), 3, -1)
            direct = self.w.predict_from_past(z.unbind(1), mode='signed')
        self.assertTrue(torch.equal(old, direct))
        self.assertTrue(torch.equal(old[:, :3], new[:, :3]))
        self.assertGreater((old[:, 3] - new[:, 3]).abs().max().item(), .001)
        self.assertTrue(torch.equal(self.x, image))
        for k, v in before.items():
            self.assertTrue(torch.equal(v, self.w.state_dict()[k]), k)
        self.assertFalse(new.requires_grad)
        self.assertEqual(new.shape, (len(self.x), 4, 128))

    def test_identity_and_no_signal(self):
        old, new = c.compare(self.w, self.x, replace(self.cfg, blend=0.))
        self.assertTrue(torch.equal(new, old))
        old, new = c.compare(self.w, torch.zeros(2, 3, 1, 64, 64))
        self.assertTrue(torch.isfinite(new).all())
        self.assertTrue(torch.equal(new, old))

    def test_history_is_required(self):
        # With both past frames removed, identical last frames must give identical outputs.
        same = self.x[:, 2:].expand_as(self.x)
        out = c.predict(self.w, same)
        torch.testing.assert_close(out[::2], out[1::2], atol=1.e-6, rtol=1.e-5)
        self.assertGreater((self.y[::2, 3] - self.y[1::2, 3]).abs().max().item(), .001)

    def test_bad_inputs(self):
        for image in (self.x[:0], self.x[:, :2], self.x[0], self.x.byte(),
                      self.x + 1., self.x * float('nan')):
            with self.assertRaises(ValueError):
                c.predict(self.w, image)
        self.assertRaises(ValueError, c.load_wide, -1)
        self.w.train()
        try:
            self.assertRaises(ValueError, c.predict, self.w, self.x)
        finally:
            self.w.eval()

    def test_disk_bindings(self):
        for i, digest in enumerate(c.SHA):
            self.assertEqual(sha256((c.ARCHIVE/f'wide_s{i}.pt').read_bytes()).hexdigest(), digest)
        record = json.loads((c.HERE/'calibration.json').read_bytes())
        self.assertEqual(record['calibrator_sha256'], c.digest((c.HERE/'calibrate.py').read_bytes()))
        report = json.loads((c.HERE/'evaluation.json').read_bytes())
        self.assertTrue(report['passed'])
        for name, digest in report['source'].items():
            self.assertEqual(c.digest((c.HERE/name).read_bytes()), digest)


if __name__ == '__main__':
    unittest.main()
