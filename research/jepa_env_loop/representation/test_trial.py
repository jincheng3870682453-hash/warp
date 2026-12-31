"""Deterministic checks for data boundaries, update timing and probe invariants."""
import copy
import unittest
import numpy as np
import torch
from research.jepa_turn_h8.candidate import load_wide
from .corpus import H, SOURCE, COLD, pool
from .trial import Loop, frames, copy_state, maps, target, setup, predictor, MODES
from . import probe as p


class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        setup()
        torch.manual_seed(919)
        cls.w = load_wide(0,"cpu")
        cls.x = frames(pool("cups_open")[0,:66],"cpu")
        cls.y = cls.w.teacher_enc[:2](cls.x)
        cls.head = predictor()

    def engine(self, mode="real"):
        return Loop(self.w,self.head,mode)

    def test_temporal_cut(self):
        a,b = self.engine(),self.engine()
        self.assertRaises(ValueError,a.forecast,self.x[:2])
        alt = self.x.clone()
        alt[25:] = 1 - alt[25:]
        u = a.forecast(self.x[:-H])
        v = b.forecast(alt[:-H])
        torch.testing.assert_close(u[:23],v[:23],rtol=0,atol=0)
        self.assertFalse(torch.equal(u[23:],v[23:]))
        self.assertEqual(len(u),len(self.x)-H-2)
        self.assertRaises(RuntimeError,a.forecast,self.x[:-H])
        self.assertRaises(ValueError,a.settle,alt,self.y,1)

    def test_commit(self):
        a = self.engine()
        old = copy.deepcopy(dict(self.w.named_parameters()))
        self.assertRaises(ValueError,a.settle,self.x,self.y,12)
        issued = a.forecast(self.x[:-H])
        torch.testing.assert_close(copy_state(a.enc),copy_state(maps(self.w)),rtol=0,atol=0)
        issued.zero_()
        self.assertTrue(a.pending.abs().sum()>0)
        a.settle(self.x,self.y,12)
        self.assertIsNone(a.pending)
        self.assertRaises(ValueError,a.settle,self.x,self.y,12)
        self.assertFalse(torch.equal(a.enc[0][0].weight,self.w.stem[0].weight))
        torch.testing.assert_close(old,dict(self.w.named_parameters()),rtol=0,atol=0)

    def test_controls(self):
        for mode in MODES:
            model = self.engine(mode)
            model.forecast(self.x[:-H])
            rec = model.settle(self.x,self.y,99)
            self.assertEqual(rec["updates"],2)
            self.assertEqual(torch.equal(model.enc[0][0].weight,self.w.stem[0].weight),mode=="head_only")
        t = target(self.y,"real")
        torch.testing.assert_close(t.roll(len(t)//2,0),target(self.y,"shift"))
        self.assertFalse(torch.equal(t,target(self.y,"past")))

    def test_validation(self):
        a = self.engine()
        for bad in (self.x[:,0],self.x*float("nan"),self.x+2.,self.x.byte()):
            self.assertRaises(ValueError,a.forecast,bad)
        self.assertRaises(ValueError,self.engine,"unknown")
        self.assertRaises(ValueError,target,self.y,"other")

    def test_probe_features(self):
        u = torch.randn(15,128,dtype=torch.double)
        z = p.features(u)
        torch.testing.assert_close(z,p.features(u+2))
        self.assertEqual(z.shape,(13,256))
        torch.testing.assert_close(z[:,:128]+z[:,128:],u[2:]-u[:-2])
        self.assertEqual(float(p.features(torch.ones_like(u)).abs().max()),0)

    def test_probe_time(self):
        altered = self.x.clone()
        altered[25:] = 0
        for enc in (maps(self.w),None):
            z = p.data_for(self.x,self.w,enc)
            v = p.data_for(altered,self.w,enc)
            torch.testing.assert_close(z[:23],v[:23],rtol=0,atol=0)
        y = p.labels(self.x,self.w)
        self.assertEqual(len(y),len(v))
        self.assertEqual(y.shape[1],384)
        torch.testing.assert_close(y[:,:256],p.pixel(self.x[10:])-p.pixel(self.x[2:-H]))

    def test_calibration_scale_invariance(self):
        rows = [(torch.randn(30,6,dtype=torch.double),torch.randn(30,384,dtype=torch.double))
                for _ in range(6)]
        a,opts = p.calibrate(rows)
        b,opts2 = p.calibrate([(x*9,y) for x,y in rows])
        torch.testing.assert_close(a,b*9)
        self.assertEqual(opts,opts2)
        self.assertRaises(ValueError,p.calibrate,rows[:3])

    def test_splits(self):
        for k,n in SOURCE.items():
            self.assertEqual(p.CUTS[k][0],n)
        self.assertEqual(len(set(SOURCE)&set(COLD)),0)
        self.assertEqual(sum(n-p.CUTS[k][1] for k,(_,n,_) in COLD.items()),48)

    def test_resampling(self):
        values = np.array([.01,.3,.4,.7])
        a = p.paired(values,2*values,["A","A","B","B"])
        self.assertEqual(a["wins"],4)
        np.testing.assert_allclose(a["ci95"],[50,50])

    def test_smoke_probe(self):
        w = self.w
        x = self.x
        rows = [(p.data_for(x,w,maps(w)),p.labels(x,w)) for _ in range(4)]
        head,reg = p.calibrate(rows)
        self.assertTrue(torch.isfinite(head).all())
        self.assertTrue(all(a in p.GRID for a in reg))
        self.assertGreater(p.motion_stats(rows[0][0])["erank"],1)


class FinalChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        setup()
        from .corpus import HERE
        if not (HERE/"spatial_summary.json").exists():
            raise unittest.SkipTest("requires completed frozen-probe experiment")

    def test_stream_cutoff(self):
        from .demo import Stream
        m = Stream(0)
        a = pool("cups_open")[0,:19]
        self.assertRaises(RuntimeError,m.push,a[0])
        m.begin()
        self.assertRaises(RuntimeError,m.begin)
        self.assertRaises(ValueError,m.push,a[0].astype(np.float32))
        issued = []
        for i,img in enumerate(a):
            v = m.push(img)
            if i<2:
                self.assertIsNone(v)
            else:
                self.assertEqual(v["issued"],i)
                self.assertEqual(v["due"],i+8)
                self.assertEqual(v["settled"],max(0,i-9))
                self.assertLessEqual(len(m.due),8)
                issued.append(v["forecast"].clone())
                v["forecast"].fill_(float("nan"))
        ans = m.end()
        self.assertEqual(ans["n"],9)
        self.assertTrue(np.isfinite(ans["mse"]))
        m.begin()
        for i,img in enumerate(a[:10]):
            v = m.push(img)
            if v:
                torch.testing.assert_close(v["forecast"],issued[i-2],rtol=0,atol=0)
        self.assertRaises(ValueError,m.end)
        self.assertRaises(RuntimeError,m.end)

    def test_patch_identity(self):
        from . import followup as sp
        x = torch.randn(18,32,16,16,dtype=torch.double)
        z = sp.changes(x)
        k = torch.randn(64,1,dtype=torch.double)
        pred = (z@k).reshape(16,16,16)
        ref = ((x[1:-1]-x[:-2])*k[:32,0,None,None] +
               (x[2:]-x[1:-1])*k[32:,0,None,None]).sum(1)
        torch.testing.assert_close(pred,ref)
        y = torch.randn(len(z),1,dtype=torch.double)
        g,b,c = sp.moments(z,y)
        torch.testing.assert_close(((z@k-y)**2).sum(),c+(k*(g@k-2*b)).sum())

    def test_protected_restore(self):
        from .rollback import restore,original
        self.assertRaises(ValueError,restore,original(0),0,"wrong")

    def test_cold_ids(self):
        from . import followup as sp
        from . import rehearse as rr
        self.assertEqual(sum(sp.STOP-v[1] for v in COLD.values()),48)
        self.assertEqual(len(rr.CONTROL)*(rr.END-rr.BEGIN),28)
        self.assertEqual(len(set(COLD)&set(rr.CONTROL)),0)
        for name in COLD:
            self.assertEqual(p.CUTS[name][1],8)
            self.assertEqual(COLD[name][1],24)

    def test_matched_budget(self):
        from .corpus import load,HERE
        for seed in load(HERE/"review_training.json"):
            self.assertTrue(seed["matches_original"])
            self.assertEqual(len(seed["history"]),12)
            for r in seed["history"]:
                self.assertEqual(r["rehearsal"]["updates"],r["fresh"]["updates"])
                self.assertEqual(r["rehearsal"]["current"]+r["rehearsal"]["old"],2180)
                self.assertEqual(r["anchor"],r["i"]%4)


if __name__ == "__main__":
    unittest.main(verbosity=2)
