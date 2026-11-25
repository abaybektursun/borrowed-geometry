"""Sanity check 5: the dating captures. Sign convention, J/O* around the birth against what UNITE's birth rule guarantees,
and the relation between the birth rule and the 'scale-free gain'. Read-only on results/dating/1/t*/dating/*.npz."""
import json, glob, numpy as np, pathlib, collections
R = pathlib.Path('/Users/abaybektursun/projects/interp_research-clean-neurons/studies/reuse')
items = json.load(open(R/'inputs/birth_items.json'))
cases = {f"{x['pole']}__c{x['c']}": ('P', x) for x in items['primary']}; cases.update({f"{x['pole']}__c{x['c']}": ('F', x) for x in items['fresh']})
Q = {}
for l in open('/Users/abaybektursun/projects/interp_research-neurons-explain/bank/w5/verdict/samples/q2_clusters.jsonl'):
    r = json.loads(l); Q[r['cluster']] = r
silu = lambda g: g / (1 + np.exp(-g))
J = collections.defaultdict(dict); O = collections.defaultdict(dict); bad_sign = 0; n = 0
for t in range(16):
    for f in glob.glob(str(R/f'results/dating/1/t{t:02d}/dating/*.npz')):
        z = np.load(f); key = f.split('/')[-1][:-4]; sgn = 1.0 if str(z['pole']).endswith('+') else -1.0
        a = sgn * silu(z['gP'].astype(np.float64)) * z['uP'].astype(np.float64)
        n += 1; bad_sign += int(not np.allclose(a, z['aP'], atol=1e-6))
        J[key][t] = z['aP'][z['side'] == 'J'].mean(); O[key][t] = z['aP'][z['side'] == 'O'].mean()
print('files', n, ' aP != sign*silu(g)*u:', bad_sign)
for s in 'PF':
    ks = [k for k in cases if cases[k][0] == s]
    rb1 = np.array([J[k][cases[k][1]['birth'] - 1] / O[k][cases[k][1]['birth'] - 1] for k in ks])
    rb = np.array([J[k][cases[k][1]['birth']] / O[k][cases[k][1]['birth']] for k in ks])
    r15 = np.array([J[k][15] / O[k][15] for k in ks])
    print(f"\n{s}: 256-window means over the capped contexts: J/O* at t_b-1 median {np.median(rb1):.2f}, below 1 in {np.mean(rb1 < 1):.2f}; at t_b {np.median(rb):.2f}, below 1 in {np.mean(rb < 1):.2f}; at T_15 {np.median(r15):.2f}")
    # UNITE's own presence rule on full uncapped clusters and full windows: J absent at t_b-1, O* present at t_b-1 -> med J < q999 <= med O*
    qb1 = np.array([Q[k.replace('__c', ':c')]['med'][cases[k][1]['birth'] - 1] / Q[f"{cases[k][1]['pole']}:c{cases[k][1]['o_star']}"]['med'][cases[k][1]['birth'] - 1] for k in ks])
    print(f"   UNITE full-window medians: med J / med O* at t_b-1 below 1 in {np.mean(qb1 < 1):.2f} (the rule forces 1.00)")
    # gain into the birth over two steps, and the same two-step gain at every other aligned position (the grid-wide reference)
    g_birth, g_other = [], []
    for k in ks:
        b = cases[k][1]['birth']; q = {t: J[k][t] / O[k][t] for t in range(16) if O[k][t] > 0 and J[k][t] > 0}
        if b in q and b - 2 in q: g_birth.append(q[b] / q[b - 2])
        for t in range(2, 16):
            if t != b and t in q and t - 2 in q and t >= 6: g_other.append(q[t] / q[t - 2])
    print(f"   two-step gain of J/O* into t_b median {np.median(g_birth):.2f} (n {len(g_birth)}); at other positions T_6..T_15 median {np.median(g_other):.2f} (n {len(g_other)})")

# --- per case: log two-step gain of J/O* into t_b minus the case's own median log two-step gain at the other positions T_6..T_15,
#     and minus the median gain at the same calendar position over cases NOT born there; bootstrap over neurons (2,000, seed 0)
rng = np.random.default_rng(0)
for s in 'PF':
    ks = [k for k in cases if cases[k][0] == s]
    q = {k: {t: J[k][t] / O[k][t] for t in range(16) if O[k][t] > 0 and J[k][t] > 0} for k in ks}
    cal = collections.defaultdict(list)
    for k in ks:
        for t in range(6, 16):
            if t != cases[k][1]['birth'] and t in q[k] and t - 2 in q[k]: cal[t].append(np.log(q[k][t] / q[k][t - 2]))
    d_self, d_cal, neu = [], [], []
    for k in ks:
        b = cases[k][1]['birth']
        if not (b in q[k] and b - 2 in q[k]): continue
        gb = np.log(q[k][b] / q[k][b - 2])
        oth = [np.log(q[k][t] / q[k][t - 2]) for t in range(6, 16) if t != b and t in q[k] and t - 2 in q[k]]
        if not oth: continue
        d_self.append(gb - np.median(oth)); d_cal.append(gb - np.median(cal[b])); neu.append(cases[k][1]['neuron'])
    d_self, d_cal, neu = np.array(d_self), np.array(d_cal), np.array(neu)
    un = np.unique(neu); idx = {n: np.where(neu == n)[0] for n in un}
    def boot(d):
        m = [np.median(d[np.concatenate([idx[n] for n in rng.choice(un, len(un))])]) for _ in range(2000)]
        return np.exp(np.median(d)), np.exp(np.percentile(m, 2.5)), np.exp(np.percentile(m, 97.5))
    a, c = boot(d_self), boot(d_cal)
    print(f"{s}: gain into t_b over the case's own gain elsewhere, ratio {a[0]:.2f} [{a[1]:.2f}, {a[2]:.2f}] (n {len(d_self)}); "
          f"over same-checkpoint gain of cases not born there {c[0]:.2f} [{c[1]:.2f}, {c[2]:.2f}]")
