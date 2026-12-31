"""Verify the single-frame application against batch outputs and delayed update rules."""
import unittest
import json
import torch
import numpy as np
from . import extra, fresh
from .experiment import HERE,load_wide
from .replicate import plan
from .deadline import HORIZONS,summarize
from .aligned import aligned
from .online import Online,feed


class OnlineTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(4)
        torch.backends.cudnn.benchmark=False
        torch.backends.cudnn.deterministic=True
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
        cls.w=load_wide(0)
        cls.old={k:extra.read(k) for k in extra.EXTRA}
        cls.new={k:fresh.read(k) for k in extra.EXTRA}
        cls.rows=json.loads((HERE/'aligned_episodes.json').read_text())

    def test_summary(self):
        self.assertEqual(summarize(self.rows),json.loads((HERE/'aligned_summary.json').read_text()))
        check=json.loads((HERE/'causal_check.json').read_text())
        self.assertLess(check['max_relative'],.001)
        self.assertEqual(check['values_checked'],864)

    def test_settlement(self):
        for h in HORIZONS:
            eng=Online(self.w,h)
            eng.begin()
            self.assertRaises(RuntimeError,eng.begin)
            img=torch.zeros(1,64,64,device=eng.device)
            for t in range(31):
                result=eng.push(img)
                if t<10-h:
                    self.assertIsNone(result)
                else:
                    self.assertEqual(result['for_time'],t+h)
                    self.assertEqual(result['settled'],max(t-9,0))
                    self.assertEqual(result['matured_mse'] is None,t<10)
                    self.assertLessEqual(len(eng.pending),h)
            rec=eng.end()
            self.assertEqual(rec['scored'],21)
            self.assertEqual(rec['entries'],1)
            self.assertEqual(rec['hold'],rec['adaptive'])
            self.assertRaises(RuntimeError,eng.push,img)

    def test_real_heldout(self):
        for h in HORIZONS:
            eng=Online(self.w,h)
            temp=[]
            for task,i in plan()[0]:
                x=torch.as_tensor(self.old[task][i],device=eng.device,dtype=torch.float32)[:,None]/255.
                aligned(self.w,temp,x,h,True)
            eng.bank.extend(temp)
            for task in self.new:
                row=next(r for r in self.rows if r['seed']==0 and r['episode']==24 and r['task']==task)[str(h)]
                actual=feed(eng,self.new[task][0],False)
                self.assertEqual(actual['entries'],24)
                self.assertEqual(actual['ids'],row['ids'])
                for k in ('raw','hold','adaptive'):
                    np.testing.assert_allclose(actual[k],row[k],rtol=.001,atol=1.e-10)


if __name__=='__main__':
    unittest.main()
