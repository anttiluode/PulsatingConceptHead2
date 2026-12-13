import unittest
import numpy as np
from arrow import parts, lag, residual, evaluate
from buttons import ACTIONS, problems, report
from routing import audit, paired
import tempfile
from pathlib import Path


class FollowUp(unittest.TestCase):
    def test_arrow_reversal(self):
        x = residual(np.random.default_rng(7).normal(size=(80,10)))
        s,a = parts(lag(x))
        b,c = parts(lag(x[::-1]))
        np.testing.assert_allclose(s,b,atol=1e-12)
        np.testing.assert_allclose(a,-c,atol=1e-12)

    def test_crossed_planes(self):
        meta, rows = [], []
        rng = np.random.default_rng(7)
        for g in range(6):
            for op in range(4):
                for split in range(2):
                    x = rng.normal(0,.1,(112,8))
                    t = np.arange(112)*np.pi/32+rng.uniform(0,6)
                    x[:,2*op:2*op+2] += np.c_[np.sin(t),np.cos(t)]
                    rows.append(x)
                    meta.append([g,op,split,split])
        result = evaluate(rows,*np.array(meta).T)
        self.assertEqual(result['arrow']['accuracy'],1.)
        self.assertLess(result['arrow']['p'],.01)
        self.assertGreater(result['arrow']['margin'],result['shuffled']['margin'])

    def test_audit(self):
        import contextlib,io
        self.assertAlmostEqual(paired(11,3),.057373046875)
        items = problems(8,False)+problems(4,True)
        rng = np.random.default_rng(71)
        with tempfile.TemporaryDirectory() as d, contextlib.redirect_stdout(io.StringIO()):
            policy = report(items,24,rng.normal(size=(36,3)),rng.normal(size=(36,19,4)),
                            np.zeros((36,len(ACTIONS))),['token'],Path(d),.25)
            with np.load(Path(d)/'trials.npz') as t:
                self.assertIn('Family fixed','\n'.join(audit(policy,t)))
