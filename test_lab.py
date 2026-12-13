import tempfile
import unittest
from pathlib import Path
import numpy as np
from controls import analyze, pairs, run
from buttons import problems, policy, evaluate, report


def fixture():
    rng = np.random.default_rng(311)
    rows = np.arange(24*96).reshape(24, 96)
    x = rng.normal(size=(24, 96, 16))
    x[:, :, :3] += 5*rng.normal(size=(24, 1, 3))
    return x.reshape(-1, 16), rows, np.arange(24)%2, np.arange(24)%5, np.arange(24)%7


class Lab(unittest.TestCase):
    def test_controls(self):
        x, rows, seed, op, sub = fixture()
        a, b = pairs(rows, np.random.default_rng(1))
        self.assertTrue(np.all(a//96 == b//96))
        result, bank = analyze(x, rows, seed, op, sub, 5)
        self.assertGreater(np.mean(result['ordered']['lag']), .85)
        self.assertLess(abs(np.mean(result['ordered']['centered'])), .1)
        self.assertGreater(result['shuffle']['overlap'], .95)
        x[rows[seed == 1]] *= 3
        _, other = analyze(x, rows, seed, op[::-1], sub, 5)
        for key in bank:
            np.testing.assert_allclose(bank[key], other[key])
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            np.savez(root/'test.npz', generated=np.ones(len(x)), passage=np.repeat(np.arange(24),96),
                     p_seed=seed, p_operation=op, p_subject=sub, X_L14=x.astype(np.float16), X_L21=x.astype(np.float16))
            run(root/'test.npz', root, 3)
            self.assertTrue((root/'controls.md').exists())

    def test_true_temporal(self):
        x, rows, seed, op, sub = fixture()
        x[:, :3] = np.tile(np.cos(2*np.pi*np.arange(96)[:,None]/16 + np.arange(3)), (24,1))
        r, _ = analyze(x, rows, seed, op, sub, 10)
        self.assertGreater(np.mean(r['ordered']['centered']), r['shuffle_p95']+.3)

    def test_questions(self):
        for test in (False, True):
            p = problems(64 if test else 128, test)
            self.assertEqual(len(set(q for _, q, _ in p)), len(p))
            for family in ('lookup','arithmetic','order'):
                counts = np.bincount([v for f, _, v in p if f == family])
                self.assertEqual(len(set(counts)), 1)

    def test_learning(self):
        x = np.arange(100)[:, None] % 2
        y = np.column_stack([1-x, x])
        act, _ = policy(x, y, 80)
        np.testing.assert_array_equal(act, x[80:, 0])
        y[80:] = 0
        np.testing.assert_array_equal(policy(x, y, 80)[0], act)

    def test_tiny_qwen(self):
        import torch
        from transformers import Qwen3Config, Qwen3ForCausalLM
        from harvest import Qwen
        torch.set_num_threads(1)
        torch.manual_seed(12)
        cfg = Qwen3Config(vocab_size=64, hidden_size=16, intermediate_size=32, num_hidden_layers=16,
                          num_attention_heads=2, num_key_value_heads=1, head_dim=8)
        class Tokenizer:
            eos_token_id = 0
            def encode(self, text, **kwargs):
                return [ord(c)%63+1 for c in text.strip()[-(4 + len(text)%5):]]
        q = Qwen(Qwen3ForCausalLM(cfg), Tokenizer())
        _, bank = analyze(*fixture(), 2)
        names = ['ordered','shuffle','passage','token','random']
        items = problems(4, False) + problems(4, True)
        f, s, c = evaluate(q, bank, items, names, .1, 12)
        self.assertEqual(s.shape, (24,91,4))
        self.assertTrue(np.allclose(c[:, 1]+c[:, 7], 1))
        self.assertTrue(np.all(c[:, 13] == 1))
        self.assertGreater(np.abs(s[:, 1] - s[:, 0]).max(), 1e-6)
        _, zero, _ = evaluate(q, bank, items[:2], names[:1], 0, 2)
        np.testing.assert_allclose(zero, np.broadcast_to(s[:2,:1], zero.shape), atol=1e-6)
        self.assertFalse(q.model.model.layers[14]._forward_hooks)
        with tempfile.TemporaryDirectory() as d:
            report(items, 12, f, s, c, names, Path(d), .1)
            self.assertTrue((Path(d)/'policy.json').exists())


if __name__ == '__main__':
    unittest.main()
