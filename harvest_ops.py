"""Third harvest: what Qwen is doing versus what it is about. GPU, about 15 minutes.

python3.13 harvest_ops.py        writes runs/harvest_ops.npz (about 200 MB, stays on your disk)

The second exam could not tell a story frame from repeated words, because the continuations
looped. This harvest fixes that and crosses two factors:

    6 subjects   bicycle, doctor, forest, music, kitchen, football
  x 4 operations calculate, recall, explain, plan
  x 2 templates  two different wordings for each operation
  x 2 seeds      two independent continuations of each opening

= 96 passages. Sampling uses a repetition penalty and blocks repeated 4-grams.

Unlike harvest.py, it saves the raw residual stream (blocks 7, 14, 21 and the final normed
state, float16) at every position, so ops_exam.py can look for slow directions in the stream
itself, not only in the 3,050 lens readings.
"""

import argparse
import time
from pathlib import Path
import numpy as np
from harvest import Qwen, bank_words, entropy, LAYERS

OUT = Path(__file__).parent / "runs" / "harvest_ops.npz"
SUBJECTS = ("bicycle", "doctor", "forest", "music", "kitchen", "football")
OPERATIONS = ("calculate", "recall", "explain", "plan")
SEEDS = (0, 1)

# OPENINGS[subject][operation] = (template a, template b). Template a and b share no fixed phrase,
# so a classifier trained on a and tested on b cannot lean on the instruction wording.
OPENINGS = {
    "bicycle": {
        "calculate": ("My bicycle wheel has a circumference of 2.1 metres. If I ride for 25 minutes at a steady pace, how far do I go? Let's work it out step by step:",
                      "Problem: A cyclist covers 18 km in the first hour and 12 km in the second. Find the average speed and the time needed for a 45 km ride. Solution:"),
        "recall": ("I still remember the summer my father taught me to ride a bicycle. We",
                   "Years ago, when I was nine, I had an old red bicycle, and one afternoon"),
        "explain": ("Here is how the gears on a bicycle actually work:",
                    "Why does a moving bicycle stay upright when a standing one falls over? The reason is that"),
        "plan": ("Tomorrow I want to ride my bicycle to the coast, so my plan is:",
                 "Checklist for a three-day cycling trip next month. First,"),
    },
    "doctor": {
        "calculate": ("A patient's heart beats 72 times per minute. How many times does it beat in a day, and in a year? Let's work it out step by step:",
                      "Problem: A clinic sees 38 patients each morning and 27 each afternoon. Find how many it sees in a five-day week and the average per hour if it is open 9 hours a day. Solution:"),
        "recall": ("I still remember the first time I visited the old doctor in our village. He",
                   "Years ago, when I was small, I broke my arm, and the doctor at the hospital"),
        "explain": ("Here is how a doctor listens to your heart with a stethoscope and what the sounds mean:",
                    "Why does the doctor tap your knee with a small hammer? The reason is that"),
        "plan": ("Next week I have an appointment with a new doctor, so my plan is:",
                 "Checklist for preparing a small clinic for the flu season. First,"),
    },
    "forest": {
        "calculate": ("A forest has 340 trees per hectare and covers 12 hectares. If 15 percent are cut, how many trees remain? Let's work it out step by step:",
                      "Problem: A young pine grows 40 cm per year and is 1.2 m tall now. Find how many years until it reaches 9 m. Solution:"),
        "recall": ("I still remember the autumn we got lost in the forest behind my grandparents' house. We",
                   "Years ago, when I was a teenager, I spent a whole night alone in the forest, and"),
        "explain": ("Here is how a forest recovers after a fire:",
                    "Why do the leaves in a forest change colour in autumn? The reason is that"),
        "plan": ("This weekend I want to hike through the forest to the lake, so my plan is:",
                 "Checklist for a week of camping deep in the forest. First,"),
    },
    "music": {
        "calculate": ("A song is played at 120 beats per minute and lasts 3 minutes 30 seconds. How many beats are in the song? Let's work it out step by step:",
                      "Problem: A band rehearses 4 songs of 5 minutes and 3 songs of 7 minutes, with a 2 minute break between songs. Find the total rehearsal time. Solution:"),
        "recall": ("I still remember the first concert my mother took me to. The",
                   "Years ago, when I was learning the piano, there was one evening when"),
        "explain": ("Here is how a guitar string makes a sound and why pressing a fret changes the note:",
                    "Why does a minor chord sound sad to most people? The reason is that"),
        "plan": ("Next month I want to record my first song at home, so my plan is:",
                 "Checklist for organising a small concert in the village hall. First,"),
    },
    "kitchen": {
        "calculate": ("A recipe for 4 people needs 300 g of flour and 2 eggs. How much do I need for 10 people? Let's work it out step by step:",
                      "Problem: A bakery sells 180 loaves a day at 3.50 euros each, and each loaf costs 1.20 euros to make. Find the weekly profit. Solution:"),
        "recall": ("I still remember the smell of my grandmother's kitchen on Sunday mornings. She",
                   "Years ago, when I tried to cook dinner for the first time, everything"),
        "explain": ("Here is how bread rises in the oven and why the yeast matters:",
                    "Why does pasta water boil over when you put a lid on the pot? The reason is that"),
        "plan": ("On Saturday I want to cook a big dinner for eight friends, so my plan is:",
                 "Checklist for setting up a new kitchen in an empty flat. First,"),
    },
    "football": {
        "calculate": ("Our football team scored 47 goals in 30 matches. At the same rate, how many goals will we score in 38 matches? Let's work it out step by step:",
                      "Problem: A stadium has 24,000 seats and tickets cost 18 euros. If 85 percent of seats are sold, find the ticket income. Solution:"),
        "recall": ("I still remember the final match of my first football season. We",
                   "Years ago, when I played football for the school team, there was one rainy afternoon when"),
        "explain": ("Here is how the offside rule in football works:",
                    "Why does a curved free kick in football bend in the air? The reason is that"),
        "plan": ("Next season I want to coach the children's football team, so my plan is:",
                 "Checklist for organising a small football tournament. First,"),
    },
}


def grid():
    """One row per passage, in a fixed order: subject, operation, template, seed."""
    rows = []
    for s in SUBJECTS:
        for o in OPERATIONS:
            for t in (0, 1):
                for seed in SEEDS:
                    rows.append((s, o, t, seed, OPENINGS[s][o][t]))
    return rows


def write(qwen, text, seed, n, penalty, ngram):
    torch = qwen.t
    torch.manual_seed(seed)
    x = torch.tensor([qwen.ids(text)], device=qwen.dev)
    out = qwen.model.generate(input_ids=x, attention_mask=torch.ones_like(x), max_new_tokens=n, do_sample=True,
                              temperature=0.8, top_p=0.95, repetition_penalty=penalty, no_repeat_ngram_size=ngram,
                              pad_token_id=qwen.pad)
    return out[0].tolist(), x.shape[1]


def repeat_rate(ids, n=4):
    grams = [tuple(ids[i:i + n]) for i in range(len(ids) - n + 1)]
    return 0.0 if not grams else 1 - len(set(grams)) / len(grams)


def harvest(qwen, n_new=120, out=OUT, log=print, n_bank=3000, penalty=1.15, ngram=4):
    t0 = time.time()
    rows = grid()
    words = bank_words(qwen, [], n_bank)
    tok_of = np.array([qwen.ids(" " + w)[0] for w in words])
    log(f"bank: {len(words)} words", flush=True)

    names = [f"L{L}" for L in LAYERS] + ["final"]
    X = {k: [] for k in names}
    cols = dict(passage=[], position=[], generated=[], token=[], entropy=[], next_top=[])
    meta = dict(subject=[], operation=[], template=[], seed=[], opening=[], text=[], prompt_len=[], repeat4=[])
    for j, (s, o, t, seed, text) in enumerate(rows):
        # Seed depends on the opening and the seed index, never on the passage order alone.
        ids, n_prompt = write(qwen, text, seed=7919 * seed + 31 * j, n=n_new, penalty=penalty, ngram=ngram)
        blocks, final, logits = qwen.forward(ids)
        for L in LAYERS:
            X[f"L{L}"].append(blocks[L].astype(np.float16))
        X["final"].append(final.astype(np.float16))
        n = len(ids)
        cols["passage"].append(np.full(n, j))
        cols["position"].append(np.arange(n))
        cols["generated"].append(np.arange(n) >= n_prompt)
        cols["token"].append(np.array(ids))
        cols["entropy"].append(entropy(logits))
        cols["next_top"].append(logits.argmax(-1).cpu().numpy())
        gen = ids[n_prompt:]
        meta["subject"].append(s)
        meta["operation"].append(o)
        meta["template"].append(t)
        meta["seed"].append(seed)
        meta["opening"].append(text)
        meta["text"].append(qwen.tok.decode(gen))
        meta["prompt_len"].append(n_prompt)
        meta["repeat4"].append(repeat_rate(gen))
        if (j + 1) % 8 == 0:
            log(f"  {j + 1}/{len(rows)} passages ({time.time() - t0:.0f}s)", flush=True)

    data = {f"X_{k}": np.concatenate(v) for k, v in X.items()}
    for k, v in cols.items():
        data[k] = np.concatenate(v)
    data["token_str"] = np.array([qwen.tok.decode([int(i)]) for i in data["token"]])
    for k, v in meta.items():
        data["p_" + k] = np.array(v)
    data["subjects"] = np.array(SUBJECTS)
    data["operations"] = np.array(OPERATIONS)
    data["words"] = np.array(words)
    data["word_token"] = tok_of
    data["U"] = qwen.model.lm_head.weight[tok_of].float().cpu().numpy().astype(np.float16)
    data["layers"] = np.array(names)
    data["sampling"] = np.array([penalty, ngram, n_new], dtype=np.float32)
    out.parent.mkdir(exist_ok=True)
    np.savez(out, **data)
    log(f"mean 4-gram repeat rate {np.mean(meta['repeat4']):.3f}", flush=True)
    log(f"wrote {out} ({out.stat().st_size / 1e6:.0f} MB, {time.time() - t0:.0f}s)", flush=True)
    return data


def main():
    p = argparse.ArgumentParser(description="Harvest a crossed subject x operation set with raw residuals")
    p.add_argument("--new-tokens", type=int, default=120)
    p.add_argument("--penalty", type=float, default=1.15)
    p.add_argument("--out", default=str(OUT))
    args = p.parse_args()
    harvest(Qwen(), n_new=args.new_tokens, out=Path(args.out), penalty=args.penalty)


if __name__ == "__main__":
    main()
