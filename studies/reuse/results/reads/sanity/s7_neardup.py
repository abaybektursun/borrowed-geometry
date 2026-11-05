"""Sanity check 7: near-duplicate text inside a cluster and between J and O*. UNITE's filters remove a shared document id and a
shared marked token id between J and O*; they do not remove two documents with the same text (spun or mirrored copies).
Uses every decoded prompt banked in the REUSE samples; similarity = Jaccard of 6-word shingles over the window. Read-only."""
import json, glob, collections, numpy as np, pathlib
R = pathlib.Path('/Users/abaybektursun/projects/interp_research-clean-neurons/studies/reuse')
items = json.load(open(R/'inputs/birth_items.json'))
txt = {}
for f in glob.glob(str(R/'results/*/1/t*/samples/arms.jsonl')):
    for line in open(f):
        r = json.loads(line)
        for c in r.get('contexts', []):
            if 'prompt' in c: txt[c['tok']] = c['prompt']
for f in glob.glob(str(R/'results/dating/1/t*/samples/prompts.jsonl')):
    for line in open(f):
        r = json.loads(line); txt[r['tok']] = r['prompt']
print('decoded contexts available:', len(txt))
def sh(p):
    w = p.replace('<|endoftext|>', ' ').split(); return {' '.join(w[i:i + 6]) for i in range(max(0, len(w) - 5))}
S = {t: sh(p) for t, p in txt.items()}
def jac(a, b): return len(S[a] & S[b]) / max(1, len(S[a] | S[b]))
res = collections.defaultdict(lambda: collections.Counter()); ex = []
for setname, xs in (('P', items['primary']), ('F', items['fresh'])):
    for x in xs:
        J = [t for t in x['J_tok'] if t in txt]; O = [t for t in x['O_tok'] if t in txt]
        res[setname]['cases'] += 1; res[setname]['cases_with_O_text'] += bool(O)
        jo = max((jac(a, b) for a in J for b in O), default=0)
        if jo >= 0.3:
            res[setname]['J_O_neardup'] += 1; ex.append((x['job'], jo))
        jj = [jac(a, b) for i, a in enumerate(J) for b in J[i + 1:] if abs(a - b) >= 256]
        if jj and max(jj) >= 0.3: res[setname]['J_internal_neardup_separate_windows'] += 1
for k, v in res.items(): print(k, dict(v))
print('J/O* near-duplicate examples (job, shingle Jaccard):', sorted(ex, key=lambda e: -e[1])[:8])
