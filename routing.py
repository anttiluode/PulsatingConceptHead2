"""Audit the published policy, optionally including full local counterfactual logits."""
import argparse
from collections import Counter
import json
from math import comb
from pathlib import Path
import numpy as np
from buttons import ACTIONS, COST, problems


def paired(w, l):
    n = w + l
    return min(1., 2 * sum(comb(n, k) for k in range(min(w, l)+1)) / 2**n)


def audit(policy, trials=None):
    n = policy['test']
    if n % 3:
        raise ValueError('Expected equal family sizes')
    family = np.array([a for a, _, _ in problems(n//3, True)])
    lines = ['# Routing audit', '', 'Held-out mode counts are descriptive. No held-out labels select the modes.',
             '', '|Bank|Arithmetic|Lookup|Order|Exceptions|No edit|Paired p vs clean|',
             '|---|---|---|---|---:|---:|---:|']
    for bank, b in policy['banks'].items():
        a = np.array(b['actions'])
        modes = [Counter(a[family == f]).most_common(1)[0] for f in np.unique(family)]
        m = b['metrics']['learned']
        lines.append('|' + bank + '|' + '|'.join(f'{name} ({count})' for name,count in modes)
                     + f"|{n-sum(c for _,c in modes)}|{sum(a=='leave alone')}|"
                     + f"{paired(m['wins'],m['losses']):.4f}|")
    lines += ['', 'Paired p is the two-sided exact sign test on changed correctness, unadjusted across banks.',
              'The token policy differs from its family modes on at most the reported exception count of prompts.',
              'A family mode here describes choices after the run. It is not a training-only baseline.']
    if trials is None:
        return lines
    split = int(trials['split'])
    items = trials['items']
    if (split != policy['train'] or len(items) != split+n or list(trials['actions']) != ACTIONS
            or not np.array_equal(items[split:,0], family) or policy['cost'] != COST):
        raise ValueError('Mismatched policy and trials')
    lines += ['', '## Training-only family baseline and within-family shuffles', '',
              '|Bank|Learned|Family fixed|Family net|Wins / losses vs family|Shuffle mean|Shuffle p|',
              '|---|---:|---:|---:|---:|---:|---:|']
    truth = items[:,2].astype(int)
    ix = np.arange(n)
    scores = trials['scores']
    for i, bank in enumerate(trials['banks']):
        b = policy['banks'][bank]
        cols = [0]+list(range(1+i*18,19+i*18))
        correct = scores[:,cols].argmax(2) == truth[:,None]
        reward = correct.astype(float)-COST*trials['costs']
        choice = np.array([ACTIONS.index(s) for s in b['actions']])
        params = b['controller']
        z = (trials['features'][split:]-params['mean'])/np.maximum(params['sd'],1e-6)
        pred = (np.c_[np.ones(n), z] @ params['weight']).argmax(1)
        if not np.array_equal(pred,choice):
            raise ValueError('Saved controller and trials disagree')
        fixed = np.zeros(n, int)
        rng = np.random.default_rng(20261213)
        draws = np.empty((4999,n),int)
        for f in np.unique(family):
            j = np.flatnonzero(family==f)
            fixed[j] = reward[:split][items[:split,0]==f].mean(0).argmax()
            draws[:,j] = choice[j][rng.random((len(draws),len(j))).argsort(1)]
        hit = correct[split:][ix,choice]
        base = correct[split:][ix,fixed]
        null = correct[split:][ix,draws].sum(1)
        p = (1+sum(null>=hit.sum()))/(1+len(draws))
        lines.append(f'|{bank}|{hit.mean():.3f}|{base.mean():.3f}|{reward[split:][ix,fixed].mean():.3f}|'
                     f'{sum(hit & ~base)} / {sum(base & ~hit)}|{null.mean()/n:.3f}|{p:.4f}|')
    lines += ['', 'Family fixed uses the best mean training reward per known family. '
              'Shuffle p tests accuracy above 4,999 within-family permutations of the learned choices, counting ties.']
    return lines


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs',type=Path,default=Path('runs'))
    args = p.parse_args()
    policy = json.loads((args.runs/'policy.json').read_text())
    path = args.runs/'trials.npz'
    if path.exists():
        with np.load(path,allow_pickle=False) as trials:
            lines = audit(policy,trials)
    else:
        lines = audit(policy)
    report = '\n'.join(lines)+'\n'
    print(report)
    (args.runs/'routing.md').write_text(report,encoding='utf-8')
