"""Causality and integrity checks for retrieval, stream adaptation and matched cutoffs."""
import json
import unittest
import numpy as np
import torch
from . import extra, fresh
from .bank import LiveReplay, prefix, record
from .guarded import GuardedReplay,WARM
from .loop import contexts, reveal
from .experiment import HERE, load_wide
from .deadline import adapt, make, HORIZONS, summarize, protocol
from .replicate import stats
from .score import compute
from .checkpoint import verify


def read(filename):
    return json.loads((HERE/filename).read_text('utf-8'))


class Live(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(4)
        cls.w=load_wide(0,'cpu')
        cls.x=torch.from_numpy(extra.read('screw_driver')[1,:52]).float()[:,None]/255.

    def test_checksums_and_summaries(self):
        self.assertEqual(protocol(),read('deadline_lock.json'))
        self.assertEqual(compute(read('episodes.json')),read('summary.json'))
        self.assertEqual(stats(read('replication_episodes.json')),read('replication_summary.json'))
        self.assertEqual(summarize(read('deadline_episodes.json')),read('deadline_summary.json'))
        self.assertEqual(verify(),read('checkpoint_diff.json'))

    def test_no_future_any_h(self):
        other=self.x.clone()
        other[25:]=1-other[25:]
        for h in HORIZONS:
            c,a=make(self.w,self.x[:-h],h)
            d,b=make(self.w,other[:-h],h)
            cutoff=25+h-10
            self.assertTrue(torch.equal(a[:cutoff],b[:cutoff]))
            self.assertTrue(torch.equal(c.key[:cutoff],d.key[:cutoff]))
            self.assertFalse(torch.equal(a[cutoff:],b[cutoff:]))
            for i in (0,9,25):
                end=i+10-h
                past=self.w.encode(self.x[end-2:end+1]).split(1)
                v=self.w.predict_from_past(past)[:,HORIZONS.index(h)]
                p=c.now[i:i+1]+c.key[i:i+1]@self.w.S0[HORIZONS.index(h)].T
                torch.testing.assert_close(v,p,rtol=1e-4,atol=2e-6)

    def test_guard_cannot_see_early(self):
        for h in HORIZONS:
            now=torch.zeros(50,4)
            raw=torch.ones_like(now)
            y=raw.clone()
            altered=y.clone()
            altered[12:]=-1.
            a,w=adapt(h,now,raw,y)
            b,u=adapt(h,now,raw,altered)
            self.assertTrue(torch.equal(a[:12+h],b[:12+h]))
            self.assertFalse(torch.equal(a[12+h:],b[12+h:]))
            self.assertEqual(int((w==0).sum()),h+WARM-1)

    def test_timing(self):
        r=GuardedReplay(self.w)
        self.assertRaises(RuntimeError,r.end)
        r.begin()
        self.assertRaises(RuntimeError,r.begin)
        self.assertRaises(ValueError,r.push,self.x[0]+2)
        for i,x in enumerate(self.x):
            item=r.push(x)
            if i>=2:
                self.assertEqual(item['for_time'],i+8)
                self.assertEqual(item['seen'],max(0,i-9))
                self.assertEqual(item['matured_mse'] is None,i<10)
            self.assertFalse(r.entries)
        cold=r.end()
        self.assertEqual(cold['windows'],42)
        self.assertEqual(cold['mse']['guarded'],cold['mse']['hold'])
        r.begin(False)
        for i,x in enumerate(self.x):
            item=r.push(x)
        report=r.end()
        self.assertEqual(report['entries'],1)
        ctx=contexts(self.w,self.x[:-8])[0]
        now,y=reveal(self.w,self.x)
        raw=torch.cat(r.predictions[:-8])
        f,_=adapt(8,now,raw,y)
        np.testing.assert_allclose(report['mse']['guarded'],float((f-y).double().square().mean()),rtol=.002)
        self.assertEqual(report['ids'],[0])

    def test_prefix_limit(self):
        self.assertRaises(ValueError,prefix,self.w,self.x)
        r=LiveReplay(self.w)
        r.begin()
        for x in self.x[:5]:
            r.push(x)
        self.assertRaises(ValueError,r.end)
        self.assertEqual(len(r.entries),0)

    def test_stream_record(self):
        stream=read('stream_check.json')
        self.assertEqual(len(stream),3)
        for batch in stream:
            self.assertLess(batch['max_relative_difference'],.001)
            self.assertEqual(len(batch['rows']),48)
            for j,row in enumerate(batch['rows']):
                self.assertEqual(row['entries'],min(j+1,24))
                self.assertEqual(row['windows'],390)
                self.assertTrue(all(t<min(j,24) for t in row['ids']))


if __name__=='__main__':
    unittest.main()
