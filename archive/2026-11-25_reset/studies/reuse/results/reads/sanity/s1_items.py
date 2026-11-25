"""Sanity check 1: what is a case. Joins birth_items.json with UNITE's cluster table (q2_clusters.jsonl, w5)
and prints rank, size, name, birth-rule facts and within-cluster token proximity. Read-only; NumPy/JSON only."""
import json, collections, re, numpy as np, pathlib
R = pathlib.Path('/Users/abaybektursun/projects/interp_research-clean-neurons/studies/reuse')
items = json.load(open(R/'inputs/birth_items.json'))
Q = {}
for l in open('/Users/abaybektursun/projects/interp_research-neurons-explain/bank/w5/verdict/samples/q2_clusters.jsonl'):
    r = json.loads(l); Q[r['cluster']] = r
cases = [('P', x) for x in items['primary']] + [('F', x) for x in items['fresh']]
print('cases', len(cases))
rows = []
for s, x in cases:
    J = Q[f"{x['pole']}:c{x['c']}"]; O = Q[f"{x['pole']}:c{x['o_star']}"]
    rows.append(dict(set=s, job=x['job'], layer=x['layer'], birth=x['birth'], tb=x['t_before'], label=x['label'],
        birth_pct=J['birth_pct'], Opct=O['present_pct'], Jpct=J['present_pct'], Jmed=J['med'], Omed=O['med'],
        Jname=J['name'], Oname=O['name'], Jranks=J['ranks'], Oranks=O['ranks'], Omain=O['is_main'], Jmain=J['is_main'],
        Jtok=x['J_tok'], Otok=x['O_tok'], nJ=x['n_J_uncapped'], nO=x['n_O_uncapped'], Jr=x['J_ranks'], Or=x['O_ranks']))
for s in 'PF':
    rr = [r for r in rows if r['set'] == s]
    print(f'\n=== set {s}: {len(rr)} cases')
    print('birth == UNITE birth_pct:', sum(r['birth'] == r['birth_pct'] for r in rr), ' t_before == birth-1:', sum(r['tb'] == r['birth'] - 1 for r in rr))
    print('J present at t_before (pct rule):', sum(r['Jpct'][r['tb']] for r in rr), ' O* present at t_before:', sum(r['Opct'][r['tb']] for r in rr))
    print('J present at birth and birth+1:', sum(r['Jpct'][r['birth']] and r['Jpct'][r['birth'] + 1] for r in rr))
    print('J ever present before t_before (flicker):', sum(any(r['Jpct'][:r['tb']]) for r in rr))
    print('O* is the pole main cluster:', sum(r['Omain'] for r in rr))
    print('O* holds rank 0 of the T_15 top-50:', sum(0 in r['Oranks'] for r in rr), ' J holds rank 0:', sum(0 in r['Jranks'] for r in rr))
    mo = np.array([np.median(r['Oranks']) for r in rr]); mj = np.array([np.median(r['Jranks']) for r in rr])
    print(f'median T_15 rank: O* {np.median(mo):.1f}, J {np.median(mj):.1f}; J median rank > O* median rank in {np.mean(mj > mo):.2f}')
    print('uncapped size: O* median', np.median([r['nO'] for r in rr]), ' J median', np.median([r['nJ'] for r in rr]),
          '; O* larger than J in', np.mean([r['nO'] > r['nJ'] for r in rr]).round(2))
    print('capped J ranks are the top ranks of J (by rank):', sum(sorted(r['Jr']) == sorted(r['Jranks'])[:len(r['Jr'])] for r in rr))
    misc = re.compile(r'misc|mixed|various|assorted|heterogen|diverse|grab|other|fragment|unrelated|catch', re.I)
    print('J name looks like a leftover bin (regex misc/mixed/various/assorted/heterogeneous/diverse/other/fragment):', sum(bool(misc.search(r['Jname'])) for r in rr),
          ' O* name:', sum(bool(misc.search(r['Oname'])) for r in rr))
    # within-cluster proximity: windows are 256 tokens ending at the marked token; two contexts within 256 tokens share text
    def eff(toks):
        t = sorted(toks); groups = 1
        for a, b in zip(t, t[1:]):
            if b - a >= 256: groups += 1
        return groups
    ej = np.array([eff(r['Jtok']) / len(r['Jtok']) for r in rr]); eo = np.array([eff(r['Otok']) / len(r['Otok']) for r in rr])
    print(f'distinct 256-token windows / contexts: J median {np.median(ej):.2f} (cases with <=half distinct: {np.sum(ej <= 0.5)}), O* median {np.median(eo):.2f} (<=half: {np.sum(eo <= 0.5)})')
    nJw = np.array([eff(r['Jtok']) for r in rr]); print('J clusters spanning <=2 distinct windows:', int(np.sum(nJw <= 2)), ' <=3:', int(np.sum(nJw <= 3)))
    # J/O* in UNITE full-window medians at birth and before
    q = np.array([r['Jmed'][r['birth']] / r['Omed'][r['birth']] for r in rr if r['Omed'][r['birth']] > 0])
    qb = np.array([r['Jmed'][r['tb']] / r['Omed'][r['tb']] for r in rr if r['Omed'][r['tb']] > 0])
    q15 = np.array([r['Jmed'][15] / r['Omed'][15] for r in rr])
    print(f'UNITE med(J)/med(O*): t_before {np.median(qb):.2f}, birth {np.median(q):.2f}, T_15 {np.median(q15):.2f}; J below O* at T_15 in {np.mean(q15 < 1):.2f}')
json.dump([{k: v for k, v in r.items() if k in ('set', 'job', 'layer', 'birth', 'label', 'Jname', 'Oname', 'nJ', 'nO')} for r in rows],
          open(R/'results/sanity/s1_case_names.json', 'w'), indent=0)
print('\n--- 12 cases, names (J | O*)')
for r in rows[::20]:
    print(f"{r['set']} {r['job']:<16} L{r['layer']:>2} b{r['birth']:>2} {r['label']:<9} nJ{r['nJ']:>3} nO{r['nO']:>3} | J: {r['Jname'][:90]} | O*: {r['Oname'][:70]}")
