"""Unit tests for the unified multimodal WARPJEPA package."""
import os, tempfile, unittest
import torch
from warpjepa.model import build_model, count_params
from warpjepa.data import SyntheticMultimodalDataset, make_batch
from warpjepa.train import train, evaluate_model, save_checkpoint, load_checkpoint


class TestOmniJEPA(unittest.TestCase):
    def test_forward_all_modalities_and_backward(self):
        torch.manual_seed(0)
        ds = SyntheticMultimodalDataset(n=8, seed=0, vocab=32)
        batch = make_batch(ds, torch.arange(8))
        model = build_model(d=16, vocab=32)
        out = model(batch)
        self.assertEqual(set(out['z'].keys()), {'vision', 'text', 'audio', 'video'})
        self.assertEqual(len(out['preds']), 12)  # 4 modalities * 3 ordered targets
        for k, pred in out['preds'].items():
            self.assertEqual(tuple(pred.shape), (8, 16), k)
        loss = out['jepa'] + 0.5 * out['vicreg']
        loss.backward()
        self.assertTrue(any(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))
        self.assertGreater(count_params(model), 10000)

    def test_modality_dropout(self):
        torch.manual_seed(1)
        ds = SyntheticMultimodalDataset(n=4, seed=1, vocab=32)
        batch = make_batch(ds, torch.arange(4))
        # remove audio and text; vision-only should not crash
        model = build_model(d=16, vocab=32)
        out = model({'vision': batch['vision']})
        self.assertEqual(set(out['z'].keys()), {'vision'})
        self.assertEqual(len(out['preds']), 0)

    def test_checkpoint_roundtrip(self):
        model = build_model(d=16, vocab=32)
        path = os.path.join(os.path.dirname(__file__), 'results', '_test_ck.pt')
        try:
            save_checkpoint(path, model, {'d': 16, 'vocab': 32}, step=7)
            model2 = build_model(d=16, vocab=32)
            ck = load_checkpoint(path, model2)
            self.assertEqual(ck['step'], 7)
            for p, q in zip(model.parameters(), model2.parameters()):
                self.assertTrue(torch.allclose(p, q))
        finally:
            if os.path.exists(path): os.remove(path)

    def test_tiny_training_smoke(self):
        cfg = dict(d=16, vocab=32, seq_len=8, audio_len=400, ema=0.99, n_train=32, n_eval=16,
                   epochs=1, batch=16, lr=2e-3, reg_weight=0.3, threads=2, seed=0)
        res = train(cfg)
        self.assertTrue(all(torch.isfinite(torch.tensor(r['loss'])) for r in res['history']))
        self.assertEqual(res['final_step'], 2)
        self.assertIn('retrieval', res['eval'])


if __name__ == '__main__':
    unittest.main()
