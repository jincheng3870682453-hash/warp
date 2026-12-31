"""Structural and noninterference tests, on streams outside the evaluation seeds."""
import unittest
import torch
import numpy as np
from .worlds import make,assert_histories,T
from .vision import Sensor
from .model import ErrorNet,Online,future,H,examples,encode,turn,lag,forecast
from .evaluate import score,identify,delay,FIELDS
from .baselines import select,predict
from .study import setup


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        setup()
        torch.manual_seed(9876)
        cls.net=ErrorNet().requires_grad_(False)
        cls.s=Sensor(0,'cpu').fit(1024)
        cls.b=make(7624,16)
        cls.x=cls.s.stream(cls.b).flatten(0,1)
        cls.y=future(torch.tensor(cls.b.true).flatten(0,1))

    def test_common(self):
        for shift in (False,True):
            self.assertEqual(assert_histories(make(7631,32,shift)),32)

    def test_static(self):
        self.assertLess(float((self.x-torch.tensor(self.b.visible).flatten(0,1)).abs().max()),.25)

    def test_identical_observations(self):
        b=make(7294,12,same_after=True)
        self.assertTrue(np.array_equal(b.visible[1],b.visible[3]))
        self.assertFalse(np.array_equal(b.true[1],b.true[3]))
        z=self.s.stream(b)
        torch.testing.assert_close(self.net(z[1]),self.net(z[3]),atol=1e-5,rtol=1e-5)

    def test_earliest_attribution(self):
        p=self.net(self.x)
        q=identify(p.unflatten(0,(6,16)),self.y.unflatten(0,(6,16)),torch.tensor(self.b.j))
        self.assertAlmostEqual(q.diagonal(dim1=1,dim2=2).mean(),1/3)

    def test_tail(self):
        x=self.x.clone()
        x[:,20:]=torch.randn_like(x[:,20:])
        for mode in ('enabled','erased'):
            self.assertTrue(torch.equal(self.net(x,mode)[:,:20],self.net(self.x,mode)[:,:20]))

    def test_prefix(self):
        for i in [2,11,19,34]:
            torch.testing.assert_close(self.net(self.x[:,:i]),self.net(self.x)[:,:i])

    def test_online(self):
        s=Online(self.net)
        y=torch.stack([s.push(x) for x in self.x.unbind(1)],1)
        torch.testing.assert_close(y,self.net(self.x),rtol=1e-5,atol=1e-5)
        self.assertEqual(s.codes.shape[1],36)
        s.reset()
        self.assertIsNone(s.codes)

    def test_batch(self):
        idx=torch.randperm(len(self.x))
        torch.testing.assert_close(self.net(self.x)[idx],self.net(self.x[idx]))
        torch.testing.assert_close(self.net(self.x)[7:8],self.net(self.x[7:8]))

    def test_memory(self):
        self.assertTrue(torch.equal(self.net(self.x)[:,:16],self.net(self.x,'erased')[:,:16]))
        self.assertFalse(torch.equal(self.net(self.x),self.net(self.x,'erased')))

    def test_targets(self):
        z,y=examples(self.x)
        self.assertEqual(z.shape,(len(self.x)*(T-8-H),44))
        self.assertEqual(y.shape,(len(z),3,2))
        for h in range(H):
            self.assertTrue(torch.equal(self.y[:,0,h],torch.tensor(self.b.true).flatten(0,1)[:,h+1]))

    def test_delays(self):
        a=torch.ones(3,12)
        a[0,:3]=0
        a[1,3:6]=0
        self.assertEqual(delay(a,torch.zeros(3,dtype=torch.long)).tolist(),[0,3,8])

    def test_score(self):
        j,k=map(torch.tensor,(self.b.j,self.b.k))
        r,c=score(self.net(self.x),self.y,j,k)
        self.assertEqual(r.shape,(16,len(FIELDS)))
        np.testing.assert_allclose(c.sum(-1),1)
        self.assertTrue(np.isfinite(r).all())

    def test_control_causality(self):
        cfg=select(self.x)
        for name,p in predict(self.x,cfg).items():
            torch.testing.assert_close(p[:,:26],predict(self.x[:,:26],cfg)[name],rtol=1.e-4,atol=2.e-5)


if __name__=='__main__':
    unittest.main(verbosity=2)
