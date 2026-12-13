"""Reproduce the arrow scorer, separate scale from direction and repeat its null."""
import argparse
import json
from pathlib import Path
from arrow import residual, whiten, parts, lag, unit, summarize
import numpy as np


def score(f, mode):
    """Rows ordered by subject, then operation. Last subject is entirely held out."""
    if mode == 'scale':
        n = np.linalg.norm(f, axis=1)
        means = n[:-4].reshape(-1,4).mean(0)
        return -abs(n[-4:,None]-means)/max(n[:-4].mean(),1e-12)
    if mode != 'original':
        f = unit(f)
    if mode != 'cosine':
        f = unit(f-f[:-4].mean(0))
    proto = unit(f[:-4].reshape(-1,4,f.shape[1]).mean(0))
    return f[-4:] @ proto.T


def profile(x, entropy, strings):
    a = residual(x)
    eig = np.linalg.eigvalsh(a @ a.T)
    return dict(norm=np.linalg.norm(x,axis=1).mean(),
                variance=np.var(x,axis=0).sum(),
                step=np.linalg.norm(np.diff(x,axis=0),axis=1).mean(),
                effective_rank=eig.sum()**2 / max(eig @ eig,1e-15),
                entropy=entropy.mean(), length=len(x),
                digit=np.mean([any(c.isdigit() for c in s) for s in strings]),
                punctuation=np.mean([any(not c.isalnum() and not c.isspace() for c in s) for s in strings]),
                unique=len(set(strings))/len(strings))


def matrices(z, rng=None):
    if rng is not None:
        z = [x[rng.permutation(len(x))] for x in z]
    c = np.stack([lag(x) for x in z])
    return ((c-c.transpose(0,2,1))/2).reshape(len(c),-1)


def audit(rows, meta, repeats):
    subjects, ops, templates, seeds = meta
    groups, labels = np.unique(subjects), np.unique(ops)
    if len(labels)!=4 or len(groups)<2 or repeats<2:
        raise ValueError('Need four operations, multiple subjects and at least two shuffles')
    folds = []
    norms = []
    for j,g in enumerate(groups):
        idx = []
        for s in [v for v in groups if v!=g]+[g]:
            split = int(s==g)
            for o in labels:
                ids = np.flatnonzero((subjects==s)&(ops==o)&(templates==split)&(seeds==split))
                if len(ids)!=1:
                    raise ValueError('Missing or duplicated crossed cell')
                idx.append(ids[0])
        x = [rows[i] for i in idx]
        z = whiten(x[:-4],x[-4:])
        real = matrices(z)
        sym = np.stack([parts(lag(v))[0].ravel() for v in z])
        null = [matrices(z,np.random.default_rng(711+j+1009*i)) for i in range(repeats)]
        # Keep each fold in its own coordinate system.
        features = [real,sym]+null
        folds.append({m:np.stack([score(f,m) for f in features])
                      for m in ('original','unit_first','cosine','scale')})
        def sizes(f):
            v = np.linalg.norm(f,axis=1)
            return dict(train=v[:-4].reshape(-1,4).mean(0).tolist(),test=v[-4:].tolist())
        norms.append(dict(subject=str(g),arrow=sizes(real),symmetric=sizes(sym),
                          shuffled=[sizes(f) for f in null]))
    result = {}
    for mode in folds[0]:
        all_scores = np.stack([f[mode] for f in folds],axis=1)
        def describe(s):
            d = summarize(s)
            d['votes'] = np.bincount(s.argmax(-1).ravel(),minlength=4).tolist()
            return d
        real, sym, first = map(describe,all_scores[:3])
        shuffled = all_scores[2:]
        margins = (np.trace(shuffled,axis1=-2,axis2=-1).mean(1)/4-shuffled.mean((1,2,3)))*4/3
        result[mode] = dict(arrow=real,symmetric=sym,first_shuffle=first,
                            shuffle_margins=margins.tolist(),
                            shuffle_accuracy=(shuffled.argmax(-1)==np.arange(4)).mean((1,2)).tolist(),
                            shuffle_tail=float((1+(margins>=real['margin']-1e-12).sum())/(1+repeats)))
    return dict(methods=result,norms=norms)


def run(path, out, repeats=99):
    out.mkdir(exist_ok=True,parents=True)
    lines = ['# Scale and direction audit','',
             'Votes and norms follow the listed operation order. Tail compares ordered margin to scrambled sequences.','']
    report = {}
    with np.load(path,allow_pickle=False) as h:
        meta = [h['p_'+k] for k in ('subject','operation','template','seed')]
        labels = np.unique(meta[1]).astype(str)
        report['operations'] = labels.tolist()
        ids = h['passage']
        idx = [np.flatnonzero(h['generated'].astype(bool)&(ids==i)) for i in range(len(meta[0]))]
        ent, tok = h['entropy'], h['token_str']
        lines.append('Order: '+', '.join(labels)+f'. Shuffles: {repeats}.')
        for layer in ('L14','L21','L7','final'):
            print('Auditing',layer,flush=True)
            x = h['X_'+layer]
            rows = [x[r].astype(float) for r in idx]
            result = audit(rows,meta,repeats)
            result['passages'] = [dict(passage=i,operation=str(meta[1][i]),subject=str(meta[0][i]),
                                       **profile(a,ent[r],tok[r])) for i,(a,r) in enumerate(zip(rows,idx))]
            report[layer] = result
            lines += ['',f'## {layer}','','|Method|Arrow votes|Accuracy|Margin|Label p|Shuffle median|Shuffle p95|Tail|',
                      '|---|---|---:|---:|---:|---:|---:|---:|']
            for name,m in result['methods'].items():
                a = m['arrow']
                q = np.percentile(m['shuffle_margins'],[50,95])
                lines.append(f"|{name}|{a['votes']}|{a['accuracy']:.3f}|{a['margin']:+.5f}|{a['p']:.4f}|"
                             f"{q[0]:+.5f}|{q[1]:+.5f}|{m['shuffle_tail']:.4f}|")
            lines += ['', '|Raw Frobenius norm|Training|Held out|','|---|---|---|']
            for name in ('arrow','symmetric','shuffled'):
                cells = []
                for split in ('train','test'):
                    vals = [f[split] for d in result['norms'] for f in
                            (d[name] if name=='shuffled' else [d[name]])]
                    cells.append(', '.join(f'{v:.3f}' for v in np.mean(vals,axis=0)))
                lines.append(f'|{name}|'+ '|'.join(cells)+'|')
            fields = list(result['passages'][0])[3:]
            lines += ['', '|Operation|'+'|'.join(fields)+'|','|---|'+'---:|'*len(fields)]
            for label in labels:
                vals = [p for p in result['passages'] if p['operation']==label]
                lines.append(f'|{label}|'+ '|'.join(f'{np.mean([p[k] for p in vals]):.4g}' for k in fields)+'|')
            (out/'norms.json').write_text(json.dumps(report,indent=1,allow_nan=False),encoding='utf-8')
            (out/'norms.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('\n'.join(lines))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--harvest',type=Path,default=Path('../PulsatingConceptHead/runs/harvest_ops.npz'))
    p.add_argument('--out',type=Path,default=Path('runs'))
    p.add_argument('--repeats',type=int,default=99)
    args = p.parse_args()
    run(args.harvest,args.out,args.repeats)
