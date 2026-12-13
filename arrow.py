"""Does directional lag structure identify operations on another subject and wording?"""
import argparse
import os
from pathlib import Path
import json
for var in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ.setdefault(var, '2')
import numpy as np


def residual(x):
    """Remove each passage's offset and linear trend, equivariant to reversal."""
    t = np.linspace(-1, 1, len(x))
    return x - x.mean(0) - np.outer(t, t @ x / (t @ t))


def lag(x, delay=16):
    if len(x) <= delay:
        raise ValueError('Passages must be longer than the lag')
    return x[:-delay].T @ x[delay:] / (len(x)-delay)


def parts(c):
    return (c+c.T)/2, (c-c.T)/2


def whiten(train, test):
    # Within-passage PCA dual fit using training passages only.
    x = np.concatenate([residual(a) for a in train])
    if len(x) < x.shape[1]:
        vals, vec = np.linalg.eigh(x @ x.T)
        keep = np.flatnonzero(vals > vals[-1]*1e-8)[-64:]
        w = (x.T @ vec[:,keep]) * (np.sqrt(len(x))/vals[keep])
    else:
        vals, vec = np.linalg.eigh(x.T @ x)
        keep = np.flatnonzero(vals > vals[-1]*1e-8)[-64:]
        w = vec[:,keep] * np.sqrt(len(x)/vals[keep])
    if len(keep) < 3:
        raise ValueError('Insufficient rank')
    return [residual(a) @ w for a in train+test]


def features(train, test, seed):
    z = whiten(train, test)
    c = [lag(a) for a in z]
    slow = np.linalg.eigh(parts(np.mean(c[:len(train)],axis=0))[0])[1][:,-3:]
    rng = np.random.default_rng(seed)
    out = []
    for a, m in zip(z,c):
        sym, skew = parts(m)
        scrambled = parts(lag(a[rng.permutation(len(a))]))[1]
        out.append(dict(arrow=skew.ravel(), symmetric=sym.ravel(),
                        slow_plane=(slow.T @ skew @ slow).ravel(),
                        shuffled=scrambled.ravel()))
    return out


def unit(x):
    return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-12)


def evaluate(rows, subjects, operations, templates, seeds):
    groups, labels = np.unique(subjects), np.unique(operations)
    if len(groups)<2 or len(labels)!=4:
        raise ValueError('Need crossed subjects and four operations')
    scores = {}
    for j,g in enumerate(groups):
        # Rows in subject-major, label-minor order. No test-subject data enters fitting.
        def one(sub, op, split):
            ix = np.flatnonzero((subjects==sub)&(operations==op)&(templates==split)&(seeds==split))
            if len(ix)!=1:
                raise ValueError('Expected exactly one passage per cell')
            return rows[ix[0]]
        train = [one(s,o,0) for s in groups if s!=g for o in labels]
        test = [one(g,o,1) for o in labels]
        feats = features(train,test,711+j)
        for key in feats[0]:
            f = np.stack([r[key] for r in feats])
            f = unit(f-f[:-4].mean(0))
            proto = unit(f[:-4].reshape(-1,4,f.shape[1]).mean(0))
            scores.setdefault(key,[]).append(f[-4:] @ proto.T)
    return {k: summarize(np.array(v)) for k,v in scores.items()}


def summarize(scores):
    """Permute operation identity jointly across all comparisons within each held subject."""
    n = len(scores)
    # With one balanced example per class, diagonal vs off-diagonal is the contrast.
    adj = scores-scores.mean(2,keepdims=True)
    margin = adj.diagonal(axis1=1,axis2=2).mean(1)*4/3
    rng = np.random.default_rng(216)
    permutations = rng.random((9999,n,4)).argsort(2)
    null = adj[np.arange(n)[:,None],np.arange(4),permutations].mean((1,2))*4/3
    pred = scores.argmax(2)
    return dict(margin=float(margin.mean()), per_subject=margin.tolist(),
                accuracy=float((pred==np.arange(4)).mean()),
                p=float((1+np.sum(null>=margin.mean()-1e-12))/10000),
                scores=scores.tolist())


def run(path, out):
    out.mkdir(exist_ok=True,parents=True)
    lines = ['# Operation and time direction', '',
             'Primary: L14 arrow, signed match margin. Other rows exploratory. Accuracy chance 25%.','',
             '|Block|Measure|Margin|Correct|Positive subjects|Permutation p|',
             '|---|---|---:|---:|---:|---:|']
    results = {}
    with np.load(path,allow_pickle=False) as h:
        meta = [h['p_'+k] for k in ('subject','operation','template','seed')]
        results['subjects'] = np.unique(meta[0]).tolist()
        results['operations'] = np.unique(meta[1]).tolist()
        ids = h['passage']
        idx = [np.flatnonzero(h['generated'].astype(bool) & (ids==i)) for i in range(len(meta[0]))]
        for layer in ('L14','L21'):
            print('Fitting',layer,flush=True)
            x = h['X_'+layer]
            rows = [x[r].astype(float) for r in idx]
            result = evaluate(rows,*meta)
            results[layer] = result
            for name,m in result.items():
                values = m['per_subject']
                lines.append(f"|{layer}|{name}|{m['margin']:+.5f}|{m['accuracy']:.3f}|"
                             f"{sum(v>0 for v in values)}/{len(values)}|{m['p']:.4f}|")
    report = '\n'.join(lines)+'\n'
    (out/'arrow.md').write_text(report,encoding='utf-8')
    (out/'arrow.json').write_text(json.dumps(results,allow_nan=False,indent=2))
    print(report)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--harvest', type=Path, default=Path('../PulsatingConceptHead/runs/harvest_ops.npz'))
    p.add_argument('--out',type=Path,default=Path('runs'))
    args = p.parse_args()
    run(args.harvest,args.out)
