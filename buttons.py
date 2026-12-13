"""Offline contextual bandit with complete action feedback on training prompts."""
import argparse
from itertools import permutations
import json
from pathlib import Path
import numpy as np

LETTERS = "ABCD"
ACTIONS = ["leave alone"] + [f"{timing} {i}{sign}" for timing in ("early", "late", "both")
                             for i in range(3) for sign in ("+", "-")]
COST = 0.02


def problems(n, test):
    rng = np.random.default_rng(349 + int(test))
    nouns = ("shells", "pears", "boots", "kites") if test else ("balls", "pens", "books", "cups")
    pool = nouns + (("hats", "pans") if test else ("keys", "bags"))
    orders = list(permutations(pool, 4))
    rng.shuffle(orders)
    if n > len(orders):
        raise ValueError("Use at most 180 held-out problems per family")
    items = []
    for family in ("arithmetic", "lookup", "order"):
        correct = rng.permutation(np.arange(n) % 4)
        for j in range(n):
            noun = nouns[j % 4]
            a, b = map(int, rng.choice(np.arange(11, 76), 2, replace=False))
            if family == "arithmetic":
                c = int(rng.integers(1, a+b))
                q = (f"A store receives {a} {noun}, then {b} more. It sells {c} {noun}. How many remain?"
                     if test else f"There are {a} {noun}. Add {b} and remove {c}. How many are left?")
                answer = a + b - c
                choices = [answer, answer + 1, answer - 1, answer + 10]
            elif family == "lookup":
                vals = rng.choice(np.arange(10, 99), 4, replace=False)
                pairs = [f"{k} = {v}" for k, v in zip(nouns, vals)]
                rng.shuffle(pairs)
                q = ("Inventory records. " if test else "Table. ") + ", ".join(pairs)
                q += f". What is the entry for {noun}?" if test else f". How many {noun}?"
                choices = list(vals)
            else:
                vals = list(orders[j])
                rank = int(rng.integers(4))
                q = ("From earliest to latest, deliveries arrived in this order. " if test else "Queue from front to back. ")
                q += ", ".join(vals) + ". Which item is " + ("first", "second", "third", "fourth")[rank] + "?"
                choices = [vals.pop(rank)] + vals
            answer, others = choices[0], choices[1:]
            if family == "lookup":
                answer = choices[j % 4]
                others = [x for x in choices if x != answer]
            rng.shuffle(others)
            truth = int(correct[j])
            others.insert(truth, answer)
            prompt = q + "\n" + "\n".join(f"{letter}) {v}" for letter, v in zip(LETTERS, others)) + "\nAnswer:"
            items.append((family, prompt, truth))
    return items


def evaluate(q, bank, items, names, alpha, batch=8):
    """Right pad. Score just the final real position. Never feed an answer to Qwen."""
    t = q.t
    ids = [q.ids(" " + letter) for letter in LETTERS]
    if any(len(i) != 1 for i in ids) or len({i[0] for i in ids}) < 4:
        raise ValueError("Answer labels need distinct single tokens")
    letters = [i[0] for i in ids]
    model = q.model
    tensor = lambda x: t.as_tensor(x, device=q.dev)
    vectors = [np.zeros_like(bank["mu"])]
    for name in names:
        for _ in range(3):
            for v in bank[name].T:
                vectors.extend([v, -v])
    vec = tensor(np.stack(vectors) * alpha * bank["scale"]).to(next(model.parameters()).dtype)
    timing = tensor([0] + [1]*6 + [2]*6 + [3]*6)
    features, scores, costs = [], [], []
    with t.inference_mode():
        for start in range(0, len(items), batch):
            seq = [q.ids(p) for _, p, _ in items[start:start + batch]]
            size = max(map(len, seq))
            x = tensor([s + [q.pad]*(size-len(s)) for s in seq])
            last = tensor([len(s)-1 for s in seq])
            pos = t.arange(size, device=q.dev)[None, :]
            valid = pos <= last[:, None]
            # One decision before answering. Early covers all but the final prompt token.
            stage = t.where(valid, 1 + (pos == last[:, None]).long(), 0)
            mask = (stage[:, None, :] & timing[None, :, None]) != 0
            costs.append((mask.sum(-1) / valid.sum(-1)[:, None]).cpu().numpy())
            def forward(tokens, attention, ends, edits=None):
                def hook(module, inputs, out):
                    h = out[0] if isinstance(out, tuple) else out
                    if edits is None:
                        f = (h.float() - tensor(bank["mu"]).float()) @ tensor(bank["read"]).float()
                        features.append(((f * attention[..., None]).sum(1) / (ends+1)[:, None]).cpu().numpy())
                        return out
                    h = h + edits
                    return (h,) + out[1:] if isinstance(out, tuple) else h
                handle = model.model.layers[14].register_forward_hook(hook)
                try:
                    h = model.model(input_ids=tokens, attention_mask=attention.long(), use_cache=False).last_hidden_state
                    h = h[t.arange(len(h), device=q.dev), ends]
                    return (h.float() @ model.lm_head.weight[letters].float().T).cpu().numpy()
                finally:
                    handle.remove()
            clean = forward(x, valid, last)
            all_scores = [clean[:, None]]
            for first in range(1, len(vec), 4):
                stop = min(first + 4, len(vec))
                actions = (t.arange(first, stop, device=q.dev)-1) % 18 + 1
                edits = mask[:, actions, :, None] * vec[None, first:stop, None, :]
                repeat = lambda a: a.repeat_interleave(stop-first, dim=0)
                logits = forward(repeat(x), repeat(valid), repeat(last), edits.flatten(0, 1))
                all_scores.append(logits.reshape(len(seq), -1, 4))
            scores.append(np.concatenate(all_scores, axis=1))
            print(f"{start+len(seq)}/{len(items)} prompts", flush=True)
    return np.vstack(features), np.vstack(scores), np.vstack(costs)


def policy(x, reward, split):
    """Ridge on advantages over no intervention. No held-out targets used."""
    mu, sd = x[:split].mean(0), x[:split].std(0)
    z = np.column_stack([np.ones(len(x)), (x-mu) / np.maximum(sd, 1e-6)])
    a = z[:split]
    weight = np.linalg.solve(a.T @ a + np.eye(a.shape[1])*10,
                             a.T @ (reward[:split] - reward[:split, :1]))
    return (z[split:] @ weight).argmax(1), dict(mean=mu.tolist(), sd=sd.tolist(), weight=weight.tolist())


def report(items, split, features, scores, cost, names, out, alpha):
    truth = np.array([v for _, _, v in items])
    families = np.array([f for f, _, _ in items[split:]])
    clean = scores[:, 0]
    x = np.column_stack([features, np.sort(clean, axis=1)[:, ::-1][:, 0] - np.sort(clean, axis=1)[:, -2]])
    result = dict(alpha=alpha, cost=COST, train=split, test=len(families), banks={})
    lines = ["# Button experiment", "", f"{split} training and {len(families)} held-out problems. Push strength {alpha}.",
             "", "|Bank|Policy|Correct|Arithmetic|Lookup|Order|Spend|Net|Wins / losses vs clean|",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for i, name in enumerate(names):
        cols = [0] + list(range(1+i*18, 19+i*18))
        correct = scores[:, cols].argmax(2) == truth[:, None]
        reward = correct.astype(float) - COST*cost
        act, params = policy(x, reward, split)
        fixed = int(reward[:split].mean(0).argmax())
        data = dict(controller=params, fixed=ACTIONS[fixed], actions=[ACTIONS[j] for j in act], metrics={})
        result["banks"][name] = data
        ix = np.arange(split, len(items))
        for label, choice in [("clean", np.zeros_like(act)), ("fixed", np.full_like(act, fixed)),
                              ("learned", act), ("shuffled decisions", np.random.default_rng(12).permutation(act)),
                              ("oracle ceiling", reward[split:].argmax(1))]:
            ok = correct[ix, choice]
            wins = int(sum(ok & ~correct[ix, 0]))
            losses = int(sum(~ok & correct[ix, 0]))
            metrics = [ok.mean()] + [ok[families == f].mean() for f in ("arithmetic", "lookup", "order")]
            metrics.extend([float(cost[ix, choice].mean()), reward[ix, choice].mean()])
            data["metrics"][label] = dict(zip(("accuracy", "arithmetic", "lookup", "order", "spend", "net"), metrics),
                                          wins=wins, losses=losses)
            lines.append(f"|{name}|{label}|" + "|".join(f"{v:.3f}" for v in metrics) + f"|{wins} / {losses}|")
    lines += ["", "The oracle uses held-out answers. It is an upper bound only."]
    out.mkdir(parents=True, exist_ok=True)
    (out / "buttons.md").write_text("\n".join(lines), encoding="utf-8")
    (out / "policy.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    np.savez(out / "trials.npz", items=np.array(items), split=split, features=x, scores=scores,
             costs=cost, banks=names, actions=ACTIONS)
    print("\n".join(lines))
    return result


if __name__ == "__main__":
    from harvest import Qwen
    p = argparse.ArgumentParser()
    p.add_argument("--bank", type=Path, default=Path("runs/L14.npz"))
    p.add_argument("--out", type=Path, default=Path("runs"))
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--n", type=int, default=64)
    p.add_argument("--alpha", type=float, default=0.25)
    args = p.parse_args()
    if args.n < 4 or args.n % 4 or args.batch < 1:
        p.error("Use a positive multiple of four for --n and a positive batch size")
    train = problems(args.n*2, False)
    items = train + problems(args.n, True)
    names = ["ordered", "shuffle", "passage", "token", "random"]
    with np.load(args.bank, allow_pickle=False) as b:
        bank = dict(b)
    measurements = evaluate(Qwen(), bank, items, names, args.alpha, args.batch)
    report(items, len(train), *measurements, names, args.out, args.alpha)
