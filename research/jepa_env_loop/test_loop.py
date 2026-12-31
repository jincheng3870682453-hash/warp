"""Reproducible causal, training, installation and split checks. No test tuning."""
import json
import unittest
import torch
import numpy as np
from .loop import H, Learner, contexts, reveal, install, predict, route, _design, _restore
from .experiment import HERE, get_archive, protocol, SPLIT, load_wide, SEEDS
from .data import SPECS, read, SHA


class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(4)
        torch.manual_seed(2067)
        cls.w = load_wide(0,'cpu')
        cls.x = torch.from_numpy(read('cups_open')[0,:34]).float()[:,None]/255
        cls.weights = get_archive(0)

    def test_locked(self):
        self.assertEqual(protocol(),json.loads((HERE/'protocol.json').read_text('utf-8')))

    def test_whole_episodes(self):
        train = json.loads((HERE/'training.json').read_text('utf-8'))
        seen = set()
        for s in SEEDS:
            rows = train[str(s)]['training']
            self.assertEqual([(r['task'],r['episode']) for r in rows],
                             [(task,i) for task,n in SPLIT.items() for i in range(n)])
            self.assertEqual(sum(r['n'] for r in rows),24780)
            self.assertEqual(train[str(s)]['summary']['AB_feedback']['n'],24780)
            self.assertEqual(train[str(s)]['summary']['A_feedback']['n'],11700)
            self.assertEqual(train[str(s)]['summary']['B_feedback']['n'],13080)
        for name in SPLIT:
            for a in read(name):
                ident = SHA(a.tobytes())
                self.assertNotIn(ident,seen)
                seen.add(ident)
        self.assertEqual(len(seen),74)

    def test_no_future(self):
        before = contexts(self.w,self.x[:-H])
        changed = self.x.clone()
        changed[9:] = 1 - changed[9:]
        after = contexts(self.w,changed[:-H])
        for a,b in zip(before,after):
            torch.testing.assert_close(a.key[:7],b.key[:7],rtol=0,atol=0)
            torch.testing.assert_close(a.signature,b.signature,rtol=0,atol=0)
            for id in ['A_feedback','AB_feedback','B_feedback']:
                head = torch.from_numpy(self.weights[id])
                torch.testing.assert_close(predict(a,head)[:7],predict(b,head)[:7],atol=0,rtol=0)
        self.assertFalse(torch.equal(reveal(self.w,self.x)[1][:7],reveal(self.w,changed)[1][:7]))

    def test_isolated_window_matches_bulk(self):
        ctx = contexts(self.w,self.x[:-H])[0]
        for i in [0,3,8,23]:
            alone = contexts(self.w,self.x[i:i+3])[0]
            torch.testing.assert_close(ctx.key[i],alone.key[0],rtol=2e-5,atol=2e-6)
        f = reveal(self.w,self.x)[1]
        self.assertEqual(len(f),24)
        torch.testing.assert_close(f,self.w.target_encode(self.x[10:]),rtol=2e-5,atol=2e-6)

    def test_basis(self):
        ctx = contexts(self.w,self.x[:-H])[0]
        beta = torch.randn(2,896,128,dtype=torch.float64)
        torch.testing.assert_close(_design(ctx) @ beta,ctx.key.double() @ _restore(beta,128).transpose(-1,-2))

    def test_delayed(self):
        l = Learner(self.w.S0[3])
        now, future = reveal(self.w,self.x)
        with self.assertRaises(RuntimeError):
            l.complete(now,future)
        ticket = l.forecast(contexts(self.w,self.x[:-H]))
        old=ticket.clone()
        self.assertEqual((l.n,l.rounds),(0,0))
        with self.assertRaises(RuntimeError):
            l.forecast(contexts(self.w,self.x[:-H]))
        with self.assertRaises(ValueError):
            l.complete(now,future[:-1])
        l.complete(now,future)
        self.assertEqual((l.n,l.rounds),(24,1))
        self.assertTrue(torch.equal(old,ticket))
        self.assertFalse(torch.equal(l.head,self.w.S0[3]))
        with self.assertRaises(RuntimeError):
            l.complete(now,future)

    def test_installed_h8_only(self):
        past = self.w.encode(self.x[:3]).split(1)
        before = self.w.predict_from_past(past)
        p = contexts(self.w,self.x[:3])[0]
        for name in ('A_feedback','AB_feedback','B_feedback'):
            h = torch.from_numpy(self.weights[name])
            m = install(self.w,h)
            new = m.predict_from_past(past)
            self.assertTrue(torch.equal(before[:,:3],new[:,:3]))
            self.assertFalse(torch.equal(before[:,3],new[:,3]))
            torch.testing.assert_close(new[:,3],predict(p,h),rtol=2e-5,atol=3e-6)
            self.assertNotEqual(m.S0.data_ptr(),self.w.S0.data_ptr())
        self.assertTrue(torch.equal(before,self.w.predict_from_past(past)))

    def test_current_only(self):
        q = self.x.clone()
        q[:2] = 1-q[:2]
        a,b = contexts(self.w,self.x[:3])
        c,d = contexts(self.w,q[:3])
        self.assertFalse(torch.equal(a.key,c.key))
        self.assertTrue(torch.equal(b.key,d.key))

    def test_route(self):
        prototypes = torch.from_numpy(self.weights['centroids'])
        for i,c in enumerate(prototypes):
            self.assertEqual(route(c,prototypes),i)

    def test_input(self):
        for x in (self.x[:2],self.x[:,0],self.x/0,self.x[:,:,:32],self.x-2):
            with self.assertRaises(ValueError):
                contexts(self.w,x)
        with self.assertRaises(ValueError):
            reveal(self.w,self.x[:10])
        with self.assertRaises(ValueError):
            install(self.w,self.w.S0[3]/0)


if __name__=='__main__':
    unittest.main()
