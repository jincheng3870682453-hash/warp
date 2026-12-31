"""Fast structural tests. No training cases or confirmatory pairs consumed."""
import unittest
import torch
import numpy as np
from .worlds import scenes,render,check_pair,paired_codes,xy
from .study import wide
from .bridge import Bridge,State,Stream,clear
from .experiment import forecast,flip,stats,swap


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(3)
        cls.m=wide(0,'cpu')
        cls.b=Bridge().eval().requires_grad_(False)
        cls.sc=scenes(672,12,'carry')
        cls.z=paired_codes(cls.m,cls.sc.past)

    def test_pixels(self):
        for kw in ({'kind':'carry'},{'kind':'carry','width':5},{'kind':'blind','steps':11},{'kind':'reverse'}):
            self.assertEqual(check_pair(scenes(674,15,**kw)),15)

    def test_early_history(self):
        z=self.z
        self.assertTrue(torch.equal(z[:,-3:],flip(z[:,-3:])))
        self.assertFalse(torch.equal(z[:,:-3],flip(z[:,:-3])))
        self.assertTrue((z[:,-3]!=z[:,-1]).any(1).all())

    def test_occluded_anchor(self):
        left,right=[scenes(683,16,k) for k in ('blind','reverse')]
        np.testing.assert_array_equal(left.past,right.past)
        self.assertFalse(np.array_equal(left.future,right.future))

    def test_hidden_change(self):
        z=self.z
        a=forecast(self.m,self.b,z,0,4)
        self.assertTrue(torch.equal(a['keep'],flip(a['swap'])))
        self.assertFalse(torch.equal(a['keep'],a['clear']))
        self.assertTrue(torch.equal(a['clear'],flip(a['clear'])))

    def test_blind_paths(self):
        sc=scenes(680,8,'blind',steps=11)
        z=paired_codes(self.m,sc.past)
        for k in [4,7,11]:
            a=forecast(self.m,self.b,z,3,k)
            self.assertFalse(torch.equal(a['skip_gap'],a['keep']))
            self.assertTrue(torch.equal(a['standard'],flip(a['standard'])))

    def test_state_swap_inverse(self):
        s=self.b.observe(self.z)
        self.assertTrue(torch.equal(s.memory,swap(swap(s)).memory))
        self.assertTrue(torch.equal(s.z,clear(s).z))
        self.assertFalse(clear(s).memory.any())

    def test_stream(self):
        st=Stream(self.m,self.b)
        for p in self.sc.past.transpose(1,0,2,3):
            st.push(render(p))
        x=st.predict(4)
        for _ in range(3):
            st.push(None)
        torch.testing.assert_close(st.predict(),x)
        torch.testing.assert_close(self.b(self.z,4)[:,-1],x)
        st.reset()
        with self.assertRaises(ValueError):
            st.push(None)

    def test_read_does_not_mutate(self):
        b=self.b
        s=b.observe(self.z)
        x=b.read(s).clone()
        b.run(s,4)
        self.assertTrue(torch.equal(x,b.read(s)))

    def test_inference_not_paired(self):
        s=self.b(self.z,4)
        torch.testing.assert_close(s[5:6],self.b(self.z[5:6],4))
        order=torch.randperm(len(self.z))
        torch.testing.assert_close(s[order],self.b(self.z[order],4))

    def test_invalid(self):
        st=Stream(self.m,self.b)
        with self.assertRaises(ValueError):
            st.predict()
        with self.assertRaises(ValueError):
            st.push(torch.zeros(2,64,64))
        with self.assertRaises(ValueError):
            st.bridge.run(st.state,-1)
        with self.assertRaises(ValueError):
            flip(torch.zeros(3,1))

    def test_metric(self):
        y=torch.tensor([[1.,0.],[3.,1.],[0.,1.],[1.,3.]],dtype=torch.double)
        probe=torch.zeros(2),torch.zeros(2),torch.eye(2,dtype=torch.double)
        for x,rate in [(y,1.),(flip(y),0.),(y*0,.5)]:
            r=stats(x,y,y,probe)
            self.assertAlmostEqual(r[:,0].mean(),rate)
            self.assertAlmostEqual(r[:,1].mean(),rate)

    def test_wrong_tie(self):
        y=xy(self.sc.future[:,3])
        self.assertTrue((y!=flip(y)).any(1).all())
        s=self.b.observe(self.z)
        with self.assertRaises(RuntimeError):
            stats(y,y*0,y,(0,0,0))
        self.assertEqual(s.memory.shape,s.z.shape)


if __name__=='__main__':
    unittest.main(verbosity=2)
