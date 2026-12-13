"""One-position residual patching across blocks of frozen Qwen. No training."""
import argparse
import json
from itertools import product
from pathlib import Path
import numpy as np
from harvest import MODEL, REV, Qwen


def cases(n):
    pool = []
    for a,b,c,d,e,k in product(range(1,6),range(1,6),range(1,4),range(1,6),range(1,6),range(1,4)):
        s,u = a+b,d+e
        # The target is absent from both inputs. Neither donor operand alone
        # combined with the unmodified other operand gives the hybrid.
        if a==b or a==d or b==e or s==u or c==k:
            continue
        if max(s+c,u+k,u+c)>9 or len({s,s+c,u,u+k,u+c})<5:
            continue
        if u+c in (a,b,c,d,e,k) or u in (a,b,c,d,e,k):
            continue
        if s+c in (a,b,c,d,e,k):
            continue
        pool.append((a,b,c,d,e,k))
    rng = np.random.default_rng(20261213)
    # Equal counts of increasing and decreasing subtotals.
    halves = [[v for v in pool if (sum(v[:2])<sum(v[3:5]))==up] for up in (True,False)]
    if not 0<n<=2*min(map(len,halves)) or n%2:
        raise ValueError(f'Choose a positive even n up to {2*min(map(len,halves))}')
    for h in halves:
        rng.shuffle(h)
    return [h[i] for i in range(n//2) for h in halves]


def prompts(case, task):
    a,b,c,d,e,k = case
    # Include the space before the first digit. Both tasks use the same examples.
    if task == 'total':
        prefix = "(2 + 2) + 1 = 5\n(1 + 3) + 2 = 6\n(2 + 1) + 1 = 4\n"
        suffix = ' = '
    else:
        prefix = ("Report only the sum inside the parentheses.\n"
                  "(2 + 2) + 1 : 4\n(1 + 3) + 2 : 4\n(2 + 1) + 1 : 3\n")
        suffix = ' : '
    return [prefix+f'({x} + {y}) + {z}'+suffix for x,y,z in
            [(a,b,c),(d,e,k),(b,a,k),(d,e,c)]]


def targets(case,task):
    a,b,c,d,e,k = case
    if task=='total':
        return a+b+c,d+e+k,d+e+c
    return a+b,d+e,d+e


def encode(q, cases_, task):
    texts = [p for case in cases_ for p in prompts(case,task)]
    seq = [q.ids(s) for s in texts]
    digits = [q.ids(str(i)) for i in range(10)]
    if any(len(d)!=1 for d in digits) or len(set(d[0] for d in digits))!=10:
        raise ValueError('Need ten distinct single digit tokens')
    boundary = q.ids(texts[0].rsplit(')',1)[0]+')')
    pos = len(boundary)-1
    if len(set(map(len,seq)))!=1:
        raise ValueError('Prompt alignment failed')
    for s,ids in zip(texts,seq):
        if (ids[:pos+1]!=q.ids(s.rsplit(')',1)[0]+')') or ids[pos]!=boundary[-1]
                or any(q.ids(s+str(i))!=ids+digits[i] for i in range(10))):
            raise ValueError('Tokenizer boundary differs across cases')
    return seq,[v[0] for v in digits],pos


def batch_run(q, items, task, layers):
    t = q.t
    seq,digits,pos = encode(q,items,task)
    x = t.tensor(seq,device=q.dev)
    blocks = q.model.model.layers
    captured = {}
    def capture(i):
        def read(mod, args, out):
            h = out[0] if isinstance(out,tuple) else out
            captured[i] = h[:,[pos,-1]].clone().reshape(len(items),4,2,-1)
        return read

    def predict(ids):
        h = q.model.model(input_ids=ids,use_cache=False).last_hidden_state[:,-1]
        logits = q.model.lm_head(h).float()
        return logits[:,digits].cpu().numpy(),logits.argmax(-1).cpu().tolist()

    def pack(v,token):
        return dict(best=int(v.argmax()),native=digits.index(token) if token in digits else -1,
                    top_id=token,top_text=q.tok.decode([token]),logits=v.tolist())

    rows = [dict(inputs=list(case), task=task, targets=targets(case,task), patches={}) for case in items]
    with t.inference_mode():
        handles = [blocks[i].register_forward_hook(capture(i)) for i in layers]
        try:
            clean,tokens = predict(x)
        finally:
            for handle in handles:
                handle.remove()
        for j,r in enumerate(rows):
            r['clean'] = [pack(clean[h],tokens[h]) for h in range(4*j,4*j+4)]
        names = ['boundary','same_sum','answer','self']
        receivers = x[::4].repeat_interleave(len(names),0)
        for i in layers:
            saved = captured[i]
            def patch(mod,args,out):
                h = out[0] if isinstance(out,tuple) else out
                h = h.clone()
                h[0::4,pos] = saved[:,1,0]   # donor before the final operand is visible
                h[1::4,pos] = saved[:,2,0]   # same subtotal, reversed operands
                h[2::4,-1] = saved[:,1,1]    # donor at answer position
                h[3::4,pos] = saved[:,0,0]   # recipient to itself
                return (h,)+out[1:] if isinstance(out,tuple) else h
            handle = blocks[i].register_forward_hook(patch)
            try:
                scores,top = predict(receivers)
            finally:
                handle.remove()
            for j,r in enumerate(rows):
                r['patches'][str(i)] = {name:pack(scores[4*j+k],top[4*j+k]) for k,name in enumerate(names)}
    return rows


def examples(q, item, layer, n_new=48):
    """Same prompt, same decoding. Intervene at the boundary once during prefill."""
    t = q.t
    seq, _, pos = encode(q,[item],'subtotal')
    x = t.tensor([seq[0],seq[0],seq[0],seq[1],seq[2]],device=q.dev)
    fired = False

    def hook(mod,args,out):
        nonlocal fired
        if fired:
            return out
        fired = True
        h = out[0] if isinstance(out,tuple) else out
        h = h.clone()
        h[1,pos] = h[3,pos]
        h[2,pos] = h[4,pos]
        return (h,)+out[1:] if isinstance(out,tuple) else h

    handle = q.model.model.layers[layer].register_forward_hook(hook)
    try:
        with t.inference_mode():
            y = q.model.generate(input_ids=x,attention_mask=t.ones_like(x),use_cache=True,
                                 max_new_tokens=n_new,do_sample=False,pad_token_id=q.pad)
    finally:
        handle.remove()
    return [q.tok.decode(v.tolist(),skip_special_tokens=True) for v in y[:4]]


def metrics(rows,i,condition):
    def one(r):
        old,donor,hybrid = r['targets']
        base = r['clean'][0]
        v = r['patches'][str(i)][condition]
        change = lambda x: x['logits'][hybrid]-x['logits'][old]
        return [v['best']==hybrid,v['best']==donor,v['best']==old,
                v['native']==hybrid,change(v)-change(base),v['best']!=base['best']]
    return np.mean([one(r) for r in rows],axis=0)


def summary(rows,layers):
    lines = ['# Subtotal transplant','',
             'All predictions use digit competition unless marked native. Delta is hybrid minus original logit change.']
    for task in ('total','subtotal'):
        part = [r for r in rows if r['task']==task]
        if not part:
            continue
        eligible = [r for r in part if all(r['clean'][j]['native']==v
                                           for j,v in zip((0,1,3),r['targets']))]
        rate = lambda j: np.mean([r['clean'][j]['native']==r['targets'][0] for r in part])
        lines += ['',f'## {task}', '',f'Native clean receiver {rate(0):.3f}. Clean receiver, donor and hybrid all correct: '
                  f'{len(eligible)}/{len(part)}.', '']
        for name,subset in [('All',part),('All three clean answers correct',eligible)]:
            if not subset:
                continue
            if task=='total':
                lines += [f'### {name} · paired native transfer', '',
                          '|Block|Hybrid wins vs same sum|Losses|Mean extra logit shift|',
                          '|---|---:|---:|---:|']
                for i in layers:
                    changes = []
                    for r in subset:
                        p = r['patches'][str(i)]
                        target = r['targets'][2]
                        changes.append(int(p['boundary']['native']==target)-int(p['same_sum']['native']==target))
                    delta = metrics(subset,i,'boundary')[4]-metrics(subset,i,'same_sum')[4]
                    lines.append(f'|{i}|{changes.count(1)}|{changes.count(-1)}|{delta:+.4f}|')
                lines.append('')
            lines += [f'### {name}', '', '|Block|Patch|Hybrid|Donor|Original|Native hybrid|Delta|Changed|',
                      '|---|---|---:|---:|---:|---:|---:|---:|']
            for i in layers:
                for c in ('boundary','same_sum','answer','self'):
                    m = metrics(subset,i,c)
                    lines.append(f'|{i}|{c}|'+ '|'.join(f'{v:.3f}' for v in m)+'|')
            lines.append('')
    return '\n'.join(lines)


def run(q,out,n=40,batch=4,layers=None):
    if batch<1:
        raise ValueError('batch must be positive')
    count = len(q.model.model.layers)
    layers = list(range(count)) if layers is None else list(dict.fromkeys(layers))
    if not layers or min(layers)<0 or max(layers)>=count:
        raise ValueError('Invalid block list')
    items = cases(n)
    if any((out/name).exists() for name in ('baseline.json','transplant.json','transplant.md','examples.md')):
        raise FileExistsError('Use --out with a fresh directory to preserve previous runs')
    out.mkdir(exist_ok=True,parents=True)
    rows = []
    audit = ['# Native answer position check', '',
             'Each digit competes against the entire vocabulary. A sweep requires at least half the triples correct.',
             '', '|Task|Receiver|Donor|Hybrid|All three|Sweep|','|---|---:|---:|---:|---:|---|']
    baselines = []
    passed = []
    for task in ('total','subtotal'):
        clean = []
        for j in range(0,n,batch):
            clean.extend(batch_run(q,items[j:j+batch],task,[]))
        baselines.extend(clean)
        ok = np.array([[r['clean'][j]['native']==v for j,v in zip((0,1,3),r['targets'])]
                       for r in clean])
        count = int(ok.all(1).sum())
        go = count*2 >= n
        audit.append(f"|{task}|"+'|'.join(f"{i}/{n}" for i in ok.sum(0))+f"|{count}/{n}|{go}|")
        print(audit[-1],flush=True)
        if go:
            passed.append(task)
    (out/'baseline.md').write_text('\n'.join(audit)+'\n',encoding='utf-8')
    (out/'baseline.json').write_text(json.dumps(baselines,allow_nan=False),encoding='utf-8')
    if not passed:
        print('Skipped patching. Inspect',out/'baseline.md')
        return
    for task in passed:
        for j in range(0,n,batch):
            rows.extend(batch_run(q,items[j:j+batch],task,layers))
            print(task,min(j+batch,n),'/',n,flush=True)
            data = dict(model=MODEL,revision=REV,layers=layers,n=n,rows=rows)
            (out/'transplant.json').write_text(json.dumps(data,allow_nan=False),encoding='utf-8')
        (out/'transplant.md').write_text(summary(rows,layers),encoding='utf-8')
    snippets = ['# Greedy subtotal continuations', '']
    for i in (14,21):
        if i not in layers or 'subtotal' not in passed:
            continue
        for item in items[:2]:
            snippets.append(f'## Block {i}, original / donor / hybrid totals {targets(item,"total")}')
            for name,text in zip(('clean','boundary','same sum','donor'),examples(q,item,i)):
                snippets.extend(['',name,'','~~~text',text,'~~~',''])
    if len(snippets)>2:
        (out/'examples.md').write_text('\n'.join(snippets),encoding='utf-8')
    print('Saved',out/'transplant.md')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--n',type=int,default=40)
    p.add_argument('--batch',type=int,default=4,help='pairs per batch, four prompts per pair')
    p.add_argument('--layers',nargs='+',type=int)
    p.add_argument('--out',type=Path,default=Path('runs/transplant_v2'))
    args = p.parse_args()
    run(Qwen(),args.out,args.n,args.batch,args.layers)
