"""REUSE candidate pool (REUSE SPEC.md §4 filters) from UNITE's 841 primary jobs. No draw: the REUSE builder draws the 150.

    python3 -I studies/unite/scripts/reuse_candidates.py <j4c_items.json> studies/unite/results/reuse_candidates.json

Keep a job when J and O* share no document and no marked token id, |J| >= 6, |O*| >= 6 and layer L >= 4.
has_ceiling: O* itself has a ceiling split (the items' `ceiling` is O*'s), as REUSE §4 asks ("every primary job whose O* has a split").
"""
import collections
import json
import pathlib
import sys

import numpy as np

HOME = pathlib.Path('/Users/abaybektursun/projects')
CORPUS = HOME / 'interp_research-neurons-harvest/bank/neurons/w1/q4b/1/out/corpus/corpus/tok/olmo3'
S_DIR = HOME / 'interp_research-neurons-explain/bank/w4/o7_s_v2/explain'


def tercile(L):
    return int(L >= 11) + int(L >= 22)


items_path, out_path = sys.argv[1], sys.argv[2]
items = json.load(open(items_path))
offsets = np.load(CORPUS / 'doc_offsets.npy')
tokens = np.load(CORPUS / 'tokens.npy', mmap_mode='r')
s_tok = np.load(S_DIR / 'positions.npz')['tok']
pt = {p: s_tok[i] for i, p in enumerate(json.load(open(S_DIR / 'positions_poles.json')))}
prim = [j for j in items['jobs'] if j['primary']]
assert len(prim) == 841

pool, drop = [], collections.Counter()
for j in prim:
    o = next(x for x in j['older'] if x['c'] == j['o_star'])
    pj, po = pt[j['pole']][j['ranks']], pt[j['pole']][o['ranks']]
    L = int(j['pole'][1:3])
    doc = bool(set(np.searchsorted(offsets, pj, 'right').tolist()) & set(np.searchsorted(offsets, po, 'right').tolist()))
    tok = bool(set(np.asarray(tokens[pj]).tolist()) & set(np.asarray(tokens[po]).tolist()))
    reasons = [r for r, bad in (('shares_document', doc), ('shares_marked_token', tok), ('J_under_6', len(pj) < 6), ('O_under_6', len(po) < 6), ('L_under_4', L < 4)) if bad]
    for r in reasons:
        drop[r] += 1
    if not reasons:
        c = j['ceiling']
        pool.append({'job': j['job'], 'pole': j['pole'], 'layer': L, 'tercile': tercile(L), 'birth': j['birth'], 'n_J': len(pj), 'n_O': len(po), 'o_star': j['o_star'],
                     'has_ceiling': bool(c and c['c'] == j['o_star']), 'has_ceiling_of_other_older_job': bool(c and c['c'] != j['o_star'])})

per = {str(t): {'n': sum(r['tercile'] == t for r in pool), 'has_ceiling': sum(r['tercile'] == t and r['has_ceiling'] for r in pool),
                'n_neurons': len({r['pole'][:-1] for r in pool if r['tercile'] == t})} for t in (0, 1, 2)}
out = {'script': 'studies/unite/scripts/reuse_candidates.py', 'items': items_path, 'items_sha256': '96d8a72a4fef2a5a425f3a13e09c96a98b5d3d2efeea0b6ac7ef70676eea9a62',
       'filters': 'REUSE SPEC.md §4: J and O* share no document (np.searchsorted(doc_offsets, pos, "right")) and no marked token id (tokens.npy at the S positions), |J| >= 6, |O*| >= 6, L >= 4',
       'terciles': {'0': 'L 4-10 (L 0-10 tercile after L >= 4)', '1': 'L 11-21', '2': 'L 22-31'},
       'not_applied_here': 'J capped at its first 12 contexts by rank, and the draw of 50 per tercile with seed 0: both are the REUSE builder\'s steps. n_J is the uncapped count',
       'has_ceiling': 'O* itself has a token- and document-disjoint split (items `ceiling.c` == `o_star`)',
       'n_primary': len(prim), 'n_pool': len(pool), 'dropped_by_filter_overlapping': dict(drop), 'per_tercile': per,
       'has_ceiling_total': sum(r['has_ceiling'] for r in pool), 'pool': pool}
pathlib.Path(out_path).write_text(json.dumps(out, indent=1))
print('pool', len(pool), per, 'has_ceiling', out['has_ceiling_total'], 'other older ceiling only', sum(r['has_ceiling_of_other_older_job'] for r in pool), 'drops', dict(drop))
print('births', dict(sorted(collections.Counter(r['birth'] for r in pool).items())), 'median n_J', np.median([r['n_J'] for r in pool]), 'median n_O', np.median([r['n_O'] for r in pool]))
