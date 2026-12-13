import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from arrow import evaluate
from norm_audit import audit, run, score
from transplant import run as sweep, encode, cases, prompts, targets, batch_run, summary, examples
from harvest import Qwen


class Audits(unittest.TestCase):
    def test_scale_and_noise(self):
        x = np.eye(24)*np.tile([.5,1,1,1],6)[:,None]
        self.assertTrue((score(x,'original').argmax(1)==0).all())
        self.assertLess(np.ptp(score(x,'unit_first')),1e-10)
        self.assertTrue((score(x,'cosine')==0).all())

    def test_audit(self):
        rng = np.random.default_rng(42)
        rows = [rng.normal(size=(38,10)) for _ in range(24)]
        meta = np.array([(s,o,k,k) for s in range(3) for o in range(4) for k in range(2)]).T
        old = evaluate(rows,*meta)
        new = audit(rows,meta,3)['methods']['original']
        for before,after in [('arrow','arrow'),('symmetric','symmetric'),('shuffled','first_shuffle')]:
            np.testing.assert_allclose(new[after]['scores'],old[before]['scores'])
        with tempfile.TemporaryDirectory() as d, contextlib.redirect_stdout(io.StringIO()):
            path = Path(d)
            n = len(rows)*38
            np.savez(path/'h.npz', generated=np.ones(n), passage=np.repeat(np.arange(24),38),
                     entropy=rng.random(n),token_str=np.array(['1']*n),
                     p_subject=meta[0],p_operation=meta[1],p_template=meta[2],p_seed=meta[3],
                     **{'X_'+l:np.vstack(rows) for l in ['L7','L14','L21','final']})
            run(path/'h.npz',path,3)
            self.assertEqual(len(json.loads((path/'norms.json').read_text())['L14']['passages']),24)

    def test_cases(self):
        for c in cases(40):
            a,b,k,d,e,h = c
            old,donor,new = targets(c,'total')
            self.assertEqual(len({old,donor,new,d+e,a+b}),5)
            self.assertNotIn(new,c)
            self.assertEqual(new,d+e+k)
            self.assertNotEqual(d+b+k,new)
            self.assertNotEqual(a+e+k,new)
            self.assertTrue(all(str(new) not in p.splitlines()[-1] for p in prompts(c,'total')))

    def test_tiny_transplant(self):
        import torch
        from transformers import Qwen3Config,Qwen3ForCausalLM
        torch.set_num_threads(1)
        torch.manual_seed(42)
        class Tokens:
            eos_token_id = 0
            def decode(self,ids,**kwargs):
                return bytes(ids).decode()
            def encode(self,text,**kwargs):
                return list(text.encode())
        cfg = Qwen3Config(vocab_size=128,hidden_size=32,intermediate_size=48,num_hidden_layers=3,
                          num_attention_heads=4,num_key_value_heads=2,head_dim=8)
        q = Qwen(Qwen3ForCausalLM(cfg), Tokens())
        seq, _, pos = encode(q,cases(2),'total')
        self.assertEqual(pos, bytes(seq[0]).rindex(b')'))
        with tempfile.TemporaryDirectory() as d, contextlib.redirect_stdout(io.StringIO()):
            sweep(q,Path(d),n=4,layers=[0])
            self.assertTrue((Path(d)/'baseline.md').exists())
            self.assertFalse((Path(d)/'transplant.json').exists())
            with self.assertRaises(FileExistsError):
                sweep(q,Path(d),n=4,layers=[0])
        self.assertEqual(len(examples(q,cases(2)[0],1,3)),4)
        for task in ('total','subtotal'):
            rows = batch_run(q,cases(4),task,[0,1,2])
            for row in rows:
                a,b = row['clean'][:2]
                for patch in row['patches'].values():
                    np.testing.assert_allclose(a['logits'],patch['self']['logits'],atol=1e-6)
                last = row['patches']['2']
                np.testing.assert_allclose(last['answer']['logits'],b['logits'],atol=1e-6)
                np.testing.assert_allclose(last['boundary']['logits'],a['logits'],atol=1e-6)
            self.assertIn('Hybrid',summary(rows,[0,1,2]))
            self.assertFalse(any(m._forward_hooks for m in q.model.model.layers))
