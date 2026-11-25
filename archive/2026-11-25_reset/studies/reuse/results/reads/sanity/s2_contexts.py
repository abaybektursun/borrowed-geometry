"""Sanity check 2: the contexts as forwarded. Reads the decoded prompts banked in the birth samples (own arm = J's contexts,
ceiling side 2 = half of O*) at every load, and the dating samples (2 J + 2 O* per case). Read-only."""
import json, collections, re, glob, numpy as np, pathlib, sys
R = pathlib.Path('/Users/abaybektursun/projects/interp_research-clean-neurons/studies/reuse')
items = json.load(open(R/'inputs/birth_items.json'))
case = {x['pole'] + '__c' + str(x['c']): ('P', x) for x in items['primary']}
case.update({x['pole'] + '__c' + str(x['c']): ('F', x) for x in items['fresh']})
ctx = {}   # tok -> (prompt, marked, n_tokens)
unit_ctx = collections.defaultdict(dict)
for f in sorted(glob.glob(str(R/'results/birth/1/t*/samples/arms.jsonl'))):
    t = f.split('/')[-3]
    for line in open(f):
        r = json.loads(line)
        if not r['arm'].startswith('own'):
            continue
        for c in r['contexts']:
            ctx[c['tok']] = (c['prompt'], c['marked_token'], c['n_tokens'])
            unit_ctx[r['unit']][t] = [(c['tok'], c['a_before']) for c in r['contexts']]
print('distinct contexts with decoded prompt:', len(ctx))
nt = collections.Counter(v[2] for v in ctx.values()); print('n_tokens values:', nt.most_common(5))
inner = sum('<|endoftext|>' in v[0][len('<|endoftext|>'):] for v in ctx.values())
print('prompts with a document boundary inside the window:', inner, 'of', len(ctx))
def kind(m):
    s = m.strip()
    if s == '': return 'whitespace/newline'
    if re.fullmatch(r'[\W_]+', s): return 'punctuation/symbol'
    if re.fullmatch(r'\d+', s): return 'digits'
    return 'word/subword'
print('marked token kinds:', collections.Counter(kind(v[1]) for v in ctx.values()).most_common())
# code-like windows
codey = sum(bool(re.search(r'[{};]\s*\n|def |function\(|</?\w+>|\bimport\b', v[0])) for v in ctx.values())
print('windows that look like code or markup (regex):', codey, 'of', len(ctx))
# repeated-token windows: share of the window made of its single most common whitespace token
rep = []
for v in ctx.values():
    w = v[0].split(); c = collections.Counter(w)
    rep.append(c.most_common(1)[0][1] / max(1, len(w)))
rep = np.array(rep); print(f'windows whose most common word is >20% of words: {np.sum(rep > 0.2)}; >40%: {np.sum(rep > 0.4)}')
# per J cluster: how many distinct marked-token strings
dist = []
for u, by_t in unit_ctx.items():
    if 'ceiling' in u or u not in case:
        continue
    toks = next(iter(by_t.values()))
    ms = [ctx[t][1].strip().lower() for t, _ in toks]
    dist.append(len(set(ms)) / len(ms))
dist = np.array(dist); print(f'J clusters: distinct marked strings / contexts, median {np.median(dist):.2f}; clusters with one marked string: {np.sum(dist <= 1/6)}')
print('\n--- examples (marked token in [brackets], last 110 chars of the window)')
want = sys.argv[1:] or ['L04N10274+__c2', 'L12N5641-__c2', 'L22N10231+__c0', 'L30N6507-__c2', 'L18N6315+__c4']
for u in want:
    s, x = case[u]
    print(f"\n## {u} ({s}) layer {x['layer']} birth T_{x['birth']} label {x['label']}")
    by_t = unit_ctx[u]
    t = f"t{x['birth']:02d}" if f"t{x['birth']:02d}" in by_t else sorted(by_t)[0]
    for tok, a in by_t[t]:
        p, m, n = ctx[tok]
        tail = p[-110:].replace('\n', '\\n')
        print(f"  J tok {tok:>9} a_P({t})={a:+.3f}  ...{tail[:-len(m)] if m and tail.endswith(m.replace(chr(10), chr(92)+'n')) else tail}[{m!r}]")
