"""Refit lagged features under within-passage permutations. NumPy only."""
import argparse
import json
import os
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(key, "4")
import numpy as np


def pairs(rows, rng=None):
    if rng is not None:
        rows = [rng.permutation(r) for r in rows]
    return np.concatenate([r[:-16] for r in rows]), np.concatenate([r[16:] for r in rows])


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=0), 1e-12)


def analyze(x, rows, seeds, ops, subjects, repeats=39):
    train, test = [[r for r, s in zip(rows, seeds) if s == split] for split in (0, 1)]
    if not train or not test or min(map(len, rows)) <= 16 or repeats < 1:
        raise ValueError("Need both seeds, >16 generated tokens per passage and at least one shuffle")
    idx = np.concatenate(train)
    means = np.stack([x[r].mean(0) for r in train])
    mu = x[idx].mean(0)
    y = x - mu
    _, s, vt = np.linalg.svd(y[idx], full_matrices=False)
    k = min(128, int((s > s[0] * 1e-6).sum()))
    if k < 3:
        raise ValueError("Insufficient residual rank")
    w = vt[:k].T / (s[:k] / np.sqrt(len(idx)))
    z = y @ w
    pattern = y[idx].T @ z[idx] / len(idx)
    a, b = pairs(test)
    within = y.copy()
    for r in test:
        within[r] -= within[r].mean(0)
    labels = [np.repeat(l, len(r)) for l, r, sd in zip(ops, rows, seeds) if sd == 1]
    test_ids = np.concatenate(test)
    subjects_test = np.concatenate([np.repeat(l, len(r)) for l, r, sd in zip(subjects, rows, seeds) if sd == 1])

    def fit(rng=None):
        i, j = pairs(train, rng)
        c = z[i].T @ z[j]
        u = np.linalg.eigh(c + c.T)[1][:, -1:-4:-1]
        return w @ u, unit(pattern @ u)

    def corr(f):
        return [float(np.corrcoef(f[a, i], f[b, i])[0, 1])
                if min(f[a, i].std(), f[b, i].std()) > 0 else 0. for i in range(3)]

    def eta(f, group):
        g = f[test_ids]
        total = ((g - g.mean(0)) ** 2).sum(0)
        explained = sum((group == l).sum() * (g[group == l].mean(0) - g.mean(0)) ** 2
                        for l in np.unique(group))
        return (explained / np.maximum(total, 1e-12)).tolist()

    read, vec = fit()
    base = np.linalg.qr(vec)[0]

    def score(reader, writer):
        f = y @ reader
        overlap = np.linalg.norm(base.T @ np.linalg.qr(writer)[0]) ** 2 / 3
        return dict(lag=corr(f), centered=corr(within @ reader),
                    operation=eta(f, np.concatenate(labels)), subject=eta(f, subjects_test),
                    overlap=float(overlap))

    pc = np.linalg.svd(means - means.mean(0), full_matrices=False)[2][:3].T
    results = dict(ordered=score(read, vec), passage=score(pc, pc),
                   token=score(vt[:3].T, vt[:3].T))
    rng = np.random.default_rng(20261213)
    null = []
    banks = dict(ordered=vec, passage=pc, token=vt[:3].T,
                 random=unit(np.random.default_rng(42).normal(size=vec.shape)))
    for n in range(repeats):
        wr, v = fit(rng)
        if n == 0:
            banks["shuffle"] = v
            results["shuffle"] = score(wr, v)
        null.append(corr(within @ wr))
    results["shuffle_centered"] = null
    results["shuffle_p95"] = float(np.percentile(np.mean(null, axis=1), 95))
    return results, dict(**banks, read=read, mu=mu, scale=np.median(np.linalg.norm(x[idx], axis=1)))


def run(path, out, repeats=39):
    out.mkdir(parents=True, exist_ok=True)
    lines = ["# Temporal controls", "", "Mean of three axes, evaluated on ordered seed 1.",
             "", "|Block|Fit|Lag 16|Within passage|Operation η²|Subject η²|Writer overlap|",
             "|---|---|---:|---:|---:|---:|---:|"]
    report = {}
    with np.load(path, allow_pickle=False) as h:
        gen = h["generated"].astype(bool)
        p = h["passage"][gen]
        rows = [np.flatnonzero(p == i) for i in range(len(h["p_seed"]))]
        for layer in ("L14", "L21"):
            print("Fitting", layer, flush=True)
            result, bank = analyze(h["X_" + layer][gen].astype(np.float32), rows,
                                   h["p_seed"], h["p_operation"], h["p_subject"], repeats)
            report[layer] = result
            np.savez(out / (layer + ".npz"), **bank)
            for name in ("ordered", "shuffle", "passage", "token"):
                values = [np.mean(result[name][k]) for k in ("lag", "centered", "operation", "subject", "overlap")]
                lines.append(f"|{layer}|{name}|" + "|".join(f"{v:.3f}" for v in values) + "|")
    for layer, r in report.items():
        lines.append(f"\n{layer} ordered within-passage mean {np.mean(r['ordered']['centered']):.3f}, "
                     f"95th percentile across {repeats} shuffled fits {r['shuffle_p95']:.3f}.")
    (out / "controls.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    (out / "controls.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--harvest", type=Path, default=Path("runs/harvest_ops.npz"))
    parser.add_argument("--out", type=Path, default=Path("runs"))
    parser.add_argument("--repeats", type=int, default=39)
    args = parser.parse_args()
    run(args.harvest, args.out, args.repeats)
