"""Qwen loader and harvest utilities adapted from PulsatingConceptHead."""
import numpy as np
MODEL = "Qwen/Qwen3-1.7B"
REV = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
LAYERS = (7, 14, 21)
N_BANK = 3000


class Qwen:
    def __init__(self, model=None, tok=None):
        import torch
        self.t = torch
        if model is None:
            from transformers import AutoModelForCausalLM, AutoTokenizer
            dev = "cuda" if torch.cuda.is_available() else "cpu"
            dtype = (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16) if dev == "cuda" else torch.float32
            print(MODEL, REV, dev, dtype, flush=True)
            tok = AutoTokenizer.from_pretrained(MODEL, revision=REV)
            model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REV, dtype=dtype, attn_implementation="sdpa").to(dev)
        self.model = model.eval().requires_grad_(False)
        self.tok = tok
        self.dev = next(model.parameters()).device
        self.pad = tok.eos_token_id if getattr(tok, "eos_token_id", None) is not None else 0

    def ids(self, text):
        return self.tok.encode(text, add_special_tokens=False)

    def forward(self, ids):
        """One sequence: residual after each block in LAYERS, final normed state, logits."""
        torch = self.t
        x = torch.tensor([ids], device=self.dev)
        with torch.no_grad():
            out = self.model(input_ids=x, output_hidden_states=True)
        hs = out.hidden_states  # embeddings, block 0 ... block n-2, final normed
        blocks = {L: hs[L + 1][0].float().cpu().numpy() for L in LAYERS}
        return blocks, hs[-1][0].float().cpu().numpy(), out.logits[0].float()

def bank_words(qwen, extra, n=N_BANK):
    from wordfreq import top_n_list
    common = set(top_n_list("en", 200))
    words, seen = [], set()
    for w in list(extra) + top_n_list("en", 40000):
        if w in seen or not w.isalpha() or not w.islower() or not 3 <= len(w) <= 12:
            continue
        if w in common and w not in extra:
            continue
        ids = qwen.ids(" " + w)
        if len(ids) == 1:
            words.append(w)
            seen.add(w)
        if len(words) >= n + len(extra):
            break
    return words


def entropy(logits):
    p = logits.float().softmax(-1)
    return (-(p * p.clamp_min(1e-12).log()).sum(-1)).cpu().numpy()
