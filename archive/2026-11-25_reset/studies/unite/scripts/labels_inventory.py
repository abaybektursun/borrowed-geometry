"""Count existing relatedness labels on UNITE's 841 primary jobs. Read-only on the explain banks. Prints counts for results/labels_inventory.md.

    python3 -I studies/unite/scripts/labels_inventory.py <j4c_items.json>
"""
import collections
import json
import pathlib
import sys

EX = pathlib.Path('/Users/abaybektursun/projects/interp_research-neurons-explain/bank')
S = EX / 'w4/o7_s_v2/explain'


def jl(p):
    return [json.loads(x) for x in open(p) if x.strip()]


items = json.load(open(sys.argv[1]))
prim = [j for j in items['jobs'] if j['primary']]
assert len(prim) == 841
poles = {j['pole'] for j in prim}

# 1. clusterer pairs, S, both samples
cl = {(r['pole'], r['sample']): r for r in jl(S / 'clusters.jsonl')}
q2 = {r['cluster']: r for r in jl(EX / 'w5/verdict/samples/q2_clusters.jsonl')}
main = {r['pole']: r['c'] for r in q2.values() if r['is_main']}


def lab(pole, s, a, b):
    if a == b:
        return 'same cluster'
    d = {(min(x[0], x[1]), max(x[0], x[1])): x[2] for x in cl[(pole, s)]['pairs']}
    return d.get((min(a, b), max(a, b)), 'missing')


def to_s1(pole, ranks):
    hit = [c['c'] for c in cl[(pole, 1)]['clusters'] if not c['echo'] and 2 * len(set(ranks) & set(c['exemplar_ranks'])) > len(ranks)]
    return hit[0] if hit else None


c0o, c0m, c1o, agree, ostar_is_main = collections.Counter(), collections.Counter(), collections.Counter(), collections.Counter(), 0
for j in prim:
    p, c, o = j['pole'], j['c'], j['o_star']
    s0 = {x['c']: x for x in cl[(p, 0)]['clusters']}
    assert sorted(s0[c]['exemplar_ranks']) == sorted(j['ranks']), j['job']
    a = lab(p, 0, c, o)
    c0o[a] += 1
    c0m[lab(p, 0, c, main[p])] += 1
    ostar_is_main += o == main[p]
    oranks = next(x for x in j['older'] if x['c'] == o)['ranks']
    m1j, m1o = to_s1(p, j['ranks']), to_s1(p, oranks)
    b = 'J or O* unmatched in sample 1' if m1j is None or m1o is None else lab(p, 1, m1j, m1o)
    c1o[b] += 1
    if a in ('related', 'unrelated') and b in ('related', 'unrelated', 'same cluster'):
        agree[(a, b)] += 1
print('1. clusterer sample 0, J vs O*:', dict(c0o))
print('   clusterer sample 0, J vs main:', dict(c0m), ' O* is the main job:', ostar_is_main)
print('   clusterer sample 1, J vs O* (majority match):', dict(c1o))
print('   sample 0 x sample 1 label pairs:', {f'{k[0]} / {k[1]}': v for k, v in sorted(agree.items())})
print('   both samples say unrelated:', agree[('unrelated', 'unrelated')], ' both related (or same cluster in s1):', agree[('related', 'related')] + agree[('related', 'same cluster')])
allpairs = collections.Counter(x[2] for (p, s), r in cl.items() for x in r['pairs'])
print('   all pairs in clusters.jsonl:', dict(allpairs), ' rows:', len(cl))

# 2. flagged, q2_clusters
fl = collections.Counter(str(q2[j['job']]['flagged']) for j in prim)
acc = collections.Counter(str(q2[j['job']]['acc_random']) for j in prim)
print('2. flagged on primary:', dict(fl), ' acc_random:', dict(sorted(acc.items())), ' all q2 rows:', dict(collections.Counter(str(r.get('flagged', 'absent')) for r in q2.values())))
print('   flagged x clusterer s0 J-O*:', dict(collections.Counter((q2[j['job']]['flagged'], lab(j['pole'], 0, j['c'], j['o_star'])) for j in prim)))

# 3. judgments, S
jd = jl(S / 'judgments.jsonl')
per = collections.Counter(x['cluster'] for x in jd if not x['control'])
cov = [per.get(j['job'], 0) for j in prim]
print('3. S judgments lines:', len(jd), ' test lines per primary job:', dict(collections.Counter(cov)), ' control lines:', sum(x['control'] for x in jd),
      ' by decoy type:', dict(collections.Counter((x['control'], x['decoy_type']) for x in jd)))
tb = collections.Counter(x['t_before'] == f"T_{j['t_before']}" for j in prim for x in jd if x['cluster'] == j['job'] and not x['control'])
print('   t_before of judge lines equals the job t_before:', dict(tb))

# 4. gate judgments and clusters
for d in ('o7_gate_v2_sonnet_js', 'o7_gate_v2_flash', 'o7_gate_v2_sonnet', 'o7_gate'):
    p = EX / 'w4' / d / 'explain'
    gp = set(json.load(open(p / 'positions_poles.json')))
    nj = len(jl(p / 'judgments.jsonl')) if (p / 'judgments.jsonl').exists() else None
    nc = len(jl(p / 'clusters.jsonl')) if (p / 'clusters.jsonl').exists() else None
    print(f'4. {d}: poles {len(gp)}, shared with the 841 jobs\' poles {len(gp & poles)}, judgment lines {nj}, clusters rows {nc}')

# 5. Q1 pole classes
q1 = {r['pole']: r for r in jl(EX / 'w5/verdict/samples/q1_O7_poles.jsonl')}
print('5. Q1 poles', len(q1), ' primary jobs whose pole has a Q1 row:', sum(j['pole'] in q1 for j in prim))
print('   class over primary jobs:', dict(collections.Counter(q1[j['pole']]['class'] for j in prim if j['pole'] in q1)),
      ' label:', dict(collections.Counter(q1[j['pole']]['label'] for j in prim if j['pole'] in q1)),
      ' n_jobs:', dict(collections.Counter(q1[j['pole']]['n_jobs'] for j in prim if j['pole'] in q1)))
print('   explainer model over primary jobs:', dict(collections.Counter(q1[j['pole']]['explainer_model'] for j in prim if j['pole'] in q1)))
print('   class over all 600 poles:', dict(collections.Counter(r['class'] for r in q1.values())))
