"""Different-model reader's own recompute of the SPEC4 birth bank. Shares no code with verdict_birth.py or fable_birth_recount.py.
Seed 2, 2,000 draws, bootstrap over neurons (pole without sign); nulls over pairs within tercile."""
import json, pathlib, collections, sys
import numpy as np

R = pathlib.Path('/Users/abaybektursun/projects/interp_research-clean-neurons/studies/reuse')
RUN = R / 'results/birth/1'
OUT = pathlib.Path(sys.argv[0]).resolve().parent
IT = json.load(open(R / 'inputs/birth_items.json'))
P, F, PL = IT['primary'], IT['fresh'], IT['planted']
SEED, NB, M = 2, 2000, 50
f64 = np.float64

def ld(t): return f't{t:02d}'

def fall_of(z, arm):
    names = [str(x) for x in z['arm']]
    i = names.index(arm)
    b = z['a_before'].astype(f64); a = z['a_after'][i].astype(f64)
    pos = b > 0
    return (float(((b[pos] - a[pos]) / b[pos]).mean()) if pos.any() else np.nan), int(pos.sum())

def set_of(z, arm):
    names = [str(x) for x in z['arm']]
    i = names.index(arm)
    return {(int(l), int(k)) for l, k in zip(z['set_layer'][i], z['set_neuron'][i]) if l >= 0}

def rat(x, y): return x / y if y != 0 else np.nan

A = {k: f'{k}_direct_m50' for k in ('own', 'cross', 'random', 'foreign', 'rj')}

def case(t, j, arms):
    z = np.load(RUN / ld(t) / 'falls' / f"{j['pole']}__c{j['c']}.npz")
    f = {k: fall_of(z, A[k])[0] for k in arms}
    npos = fall_of(z, A['own'])[1]
    return {'job': j['job'], 'neuron': j['pole'][:-1], 'tercile': j['tercile'], 'birth': j['birth'], 'label': j['label'], 'f': f,
            'I': rat(f['cross'], f['own']), 's': len(set_of(z, A['own']) & set_of(z, A['cross'])) / M,
            'live': bool(f['own'] >= 2 * abs(f['random']) and npos >= 3), 'npos': npos, 'DJ': set_of(z, A['own']), 'DO': set_of(z, A['cross']),
            'path': RUN / ld(t) / 'falls' / f"{j['pole']}__c{j['c']}.npz"}

def boot(rows, stat, seed=SEED):
    by = collections.defaultdict(list)
    for r in rows: by[r['neuron']].append(r)
    keys = sorted(by)
    rng = np.random.default_rng(seed)
    d = []
    for _ in range(NB):
        pick = rng.integers(0, len(keys), len(keys))
        d.append(stat([r for i in pick for r in by[keys[i]]]))
    d = np.array(d, float); d = d[np.isfinite(d)]
    return {'v': float(stat(rows)), 'lo': float(np.percentile(d, 2.5)), 'hi': float(np.percentile(d, 97.5)), 'n': len(rows), 'nn': len(keys)}

med = lambda k: (lambda rs: float(np.nanmedian([r[k] for r in rs])))

def wq_int(v, w, q):
    """inverted CDF with integer weights: smallest v with cumulative weight >= q * total (exact)."""
    o = np.argsort(v, kind='stable'); v = np.asarray(v, float)[o]; w = np.asarray(w, np.int64)[o]
    c = np.cumsum(w); tot = c[-1]
    # q*tot exactly: q is 0.5 or 0.95 -> compare 100*c >= q100*tot
    q100 = int(round(q * 100))
    return float(v[np.argmax(100 * c >= q100 * tot)])

def wmed_interp(v, w):
    """weighted median, midpoint convention when the cumulative weight hits exactly half."""
    o = np.argsort(v, kind='stable'); v = np.asarray(v, float)[o]; w = np.asarray(w, np.int64)[o]
    c = np.cumsum(w); tot = c[-1]
    i = int(np.argmax(2 * c >= tot))
    if 2 * c[i] == tot: return float((v[i] + v[i + 1]) / 2)
    return float(v[i])

TER_N = collections.Counter(p['tercile'] for p in PL)
LCM = 180  # n_t in {18, 20, 18}

def null(pairs, wl, key, rng_seed=SEED, conv='icdf'):
    """pairs {u: {'t': tercile, key: {load: x}}}; wl {load: int}. point = mean over terciles of the weighted median; p95 over all."""
    loads = sorted(wl)
    def tmed(units, t):
        v, w = [], []
        for u in units:
            for s in loads:
                x = pairs[u][key][s]
                if np.isfinite(x): v.append(x); w.append(wl[s])
        return wq_int(v, w, 0.5) if conv == 'icdf' else wmed_interp(v, w)
    byt = {t: sorted(u for u in pairs if pairs[u]['t'] == t) for t in (0, 1, 2)}
    point = sum(tmed(byt[t], t) for t in (0, 1, 2)) / 3
    allv, allw = [], []
    for t in (0, 1, 2):
        for u in byt[t]:
            for s in loads:
                x = pairs[u][key][s]
                if np.isfinite(x): allv.append(x); allw.append(wl[s] * (LCM // len(byt[t])))
    p95 = wq_int(allv, allw, 0.95)
    rng = np.random.default_rng(rng_seed)
    picks = []
    d = []
    for _ in range(NB):
        pk = {t: [byt[t][i] for i in rng.integers(0, len(byt[t]), len(byt[t]))] for t in (0, 1, 2)}
        picks.append(pk)
        d.append(sum(tmed(pk[t], t) for t in (0, 1, 2)) / 3)
    d = np.array(d)
    return {'v': point, 'lo': float(np.percentile(d, 2.5)), 'hi': float(np.percentile(d, 97.5)), 'p95': p95, 'draws': d,
            'by_t': {t: tmed(byt[t], t) for t in (0, 1, 2)}}

def overlap(a, b): return bool(a['lo'] <= b['hi'] and b['lo'] <= a['hi'])

out = {}
# ------------------------------------------------------------------ cases
bP = {j['job']: case(j['birth'], j, ('own', 'cross', 'random', 'foreign', 'rj')) for j in P}
tP = {j['job']: case(15, j, ('own', 'cross', 'random', 'foreign', 'rj')) for j in P}
bF = {j['job']: case(j['birth'], j, ('own', 'cross', 'random')) for j in F}
lP = [r for r in bP.values() if r['live']]; lT = [r for r in tP.values() if r['live']]; lF = [r for r in bF.values() if r['live']]
wl = collections.Counter(ld(r['birth']) for r in lP)
out['counts'] = {'live_birth_primary': len(lP), 'live_T15': len(lT), 'live_fresh': len(lF), 'w_load': dict(sorted(wl.items())),
                 'cancel_primary': sum(not r['live'] for r in bP.values()), 'cancel_fresh': sum(not r['live'] for r in bF.values())}
out['pos_control'] = {'primary_own': float(np.median([r['f']['own'] for r in bP.values()])), 'primary_random': float(np.median([r['f']['random'] for r in bP.values()])),
                      'fresh_own': float(np.median([r['f']['own'] for r in bF.values()])), 'fresh_random': float(np.median([r['f']['random'] for r in bF.values()]))}
out['I_birth_primary'] = boot(lP, med('I')); out['I_birth_fresh'] = boot(lF, med('I')); out['I_T15_primary'] = boot(lT, med('I'))
# ------------------------------------------------------------------ planted
def pairs_at(loads):
    pr = {}
    for p in PL:
        q = pr.setdefault(p['unit'], {'t': p['tercile'], 'layer': p['layer'], 'I': {}, 'Ish': {}, 's': {}})
        for s in loads:
            z = np.load(RUN / s / 'falls' / f"{p['unit']}__planted.npz"); zs = np.load(RUN / s / 'falls' / f"{p['unit']}__planted_shuffled.npz")
            q['I'][s] = rat(fall_of(z, A['cross'])[0], fall_of(z, A['own'])[0])
            q['Ish'][s] = rat(fall_of(zs, A['cross'])[0], fall_of(zs, A['own'])[0])
            q['s'][s] = len(set_of(z, A['own']) & set_of(z, A['cross'])) / M
    return pr
assert all(p['tercile'] == int(p['layer'] >= 11) + int(p['layer'] >= 22) for p in PL)
pb, p15 = pairs_at(sorted(wl)), pairs_at(['t15'])
nb, nbs = null(pb, wl, 'I'), null(pb, wl, 'Ish')
n15, n15s = null(p15, {'t15': 1}, 'I'), null(p15, {'t15': 1}, 'Ish')
n15_mid = null(p15, {'t15': 1}, 'I', conv='mid')
nb_mid = null(pb, wl, 'I', conv='mid')
sb = null(pb, wl, 's')
# upper-median convention at T_15 (what float cumsum of 1/n gives): per tercile, the value at index n/2
def upper_med_T15(pr):
    tot = 0
    for t in (0, 1, 2):
        v = np.sort([pr[u]['I']['t15'] for u in pr if pr[u]['t'] == t and np.isfinite(pr[u]['I']['t15'])])
        tot += v[len(v) // 2]
    return tot / 3
out['null_birth'] = {k: nb[k] for k in ('v', 'lo', 'hi', 'p95', 'by_t')}; out['null_birth_sh_p95'] = nbs['p95']
out['null_T15'] = {k: n15[k] for k in ('v', 'lo', 'hi', 'p95', 'by_t')}; out['null_T15_sh_p95'] = n15s['p95']
out['null_T15_midpoint_median'] = n15_mid['v']; out['null_T15_upper_median'] = upper_med_T15(p15); out['null_birth_midpoint_median'] = nb_mid['v']
out['null_s_birth'] = {k: sb[k] for k in ('v', 'lo', 'hi', 'p95')}
# ------------------------------------------------------------------ ceilings
def ceil(s, key):
    z = np.load(RUN / s / 'falls' / f'{key}_ceiling_side2.npz')
    return {'I': rat(fall_of(z, A['cross'])[0], fall_of(z, A['own'])[0]), 's': len(set_of(z, A['own']) & set_of(z, A['cross'])) / M}
cb, cbf, c15 = {}, {}, {}
for j in P:
    if j['ceiling'] is not None:
        k = (ld(j['birth']), f"{j['pole']}__c{j['ceiling']['c']}")
        cb.setdefault(k, {**ceil(*k), 'neuron': j['pole'][:-1], 'split': k[1]})
        c15.setdefault(k[1], {**ceil('t15', k[1]), 'neuron': j['pole'][:-1]})
for j in F:
    if j['ceiling'] is not None:
        k = (ld(j['birth']), f"{j['pole']}__c{j['ceiling']['c']}")
        cbf.setdefault(k, {**ceil(*k), 'neuron': j['pole'][:-1], 'split': k[1]})
cbm = float(np.median([c['I'] for c in cb.values() if np.isfinite(c['I'])])); c15m = float(np.median([c['I'] for c in c15.values() if np.isfinite(c['I'])]))
out['ceil'] = {'n_birth': len(cb), 'n_T15': len(c15), 'n_fresh': len(cbf), 'birth_med': cbm, 'T15_med': c15m,
               'fresh_med': float(np.median([c['I'] for c in cbf.values() if np.isfinite(c['I'])])),
               's_med_169': float(np.median([c['s'] for c in list(cb.values()) + list(cbf.values())])), 'n_s': len(cb) + len(cbf),
               'n_nonfinite_birth': sum(not np.isfinite(c['I']) for c in cb.values()), 'n_nonfinite_T15': sum(not np.isfinite(c['I']) for c in c15.values())}
out['room_c'] = {'room': cbm - nb['p95'], 'shuffled': cbm - nbs['p95']}
out['room_c15'] = {'room': c15m - n15['p95'], 'shuffled': c15m - n15s['p95']}
# ------------------------------------------------------------------ rules
out['R1c'] = {'overlap': overlap(out['I_birth_primary'], nb), 'higher': out['I_birth_primary']['lo'] > nb['hi']}
out['R1c15'] = {'overlap': overlap(out['I_T15_primary'], n15), 'higher': out['I_T15_primary']['lo'] > n15['hi']}
m1rows = [{'neuron': r['neuron'], 'tercile': r['tercile'], 'd': r['f']['foreign'] - r['f']['random']} for r in lT]
out['M1'] = boot(m1rows, med('d'))
out['M1_by_t'] = {t: boot([r for r in m1rows if r['tercile'] == t], med('d')) for t in (0, 1, 2)}
out['foreign_T15_med'] = float(np.median([r['f']['foreign'] for r in lT])); out['random_T15_med'] = float(np.median([r['f']['random'] for r in lT]))
out['cross_T15_med'] = float(np.median([r['f']['cross'] for r in lT]))
out['M2'] = {'diff': n15['v'] - nb['v'], 'overlap': overlap(n15, nb), 'diff_midpoint': n15_mid['v'] - nb_mid['v'], 'diff_upper': out['null_T15_upper_median'] - nb['v']}
# joint bootstrap of the M2 difference: same pair resample at both checkpoints
rng = np.random.default_rng(SEED)
byt = {t: sorted(u for u in pb if pb[u]['t'] == t) for t in (0, 1, 2)}
dd = []
for _ in range(NB):
    pk = {t: [byt[t][i] for i in rng.integers(0, len(byt[t]), len(byt[t]))] for t in (0, 1, 2)}
    def tm(pr, wl_, pkt):
        loads = sorted(wl_); v, w = [], []
        for u in pkt:
            for s in loads:
                x = pr[u]['I'][s]
                if np.isfinite(x): v.append(x); w.append(wl_[s])
        return wq_int(v, w, 0.5)
    dd.append(sum(tm(p15, {'t15': 1}, pk[t]) - tm(pb, wl, pk[t]) for t in (0, 1, 2)) / 3)
dd = np.array(dd)
out['M2_diff_joint_boot'] = {'lo': float(np.percentile(dd, 2.5)), 'hi': float(np.percentile(dd, 97.5)), 'share_under_0.05': float((dd < 0.05).mean())}
out['R2c'] = {'cf': boot([{'neuron': r['neuron'], 'd': r['f']['cross'] - r['f']['foreign']} for r in lP], med('d')),
              'crj': boot([{'neuron': r['neuron'], 'd': r['f']['cross'] - r['f']['rj']} for r in lP], med('d'))}
both = [{'neuron': bP[x]['neuron'], 'd': tP[x]['I'] - bP[x]['I']} for x in bP if bP[x]['live'] and tP[x]['live']]
cr = [{'neuron': c['neuron'], 'd': c15[c['split']]['I'] - c['I']} for c in cb.values() if np.isfinite(c['I']) and np.isfinite(c15[c['split']]['I'])]
def joint(bj, bc):
    jb, cb_ = collections.defaultdict(list), collections.defaultdict(list)
    for r in bj: jb[r['neuron']].append(r['d'])
    for r in bc: cb_[r['neuron']].append(r['d'])
    keys = sorted(set(jb) | set(cb_)); rng = np.random.default_rng(SEED); d = []
    for _ in range(NB):
        pick = rng.integers(0, len(keys), len(keys))
        a = [x for i in pick for x in jb.get(keys[i], [])]; b = [x for i in pick for x in cb_.get(keys[i], [])]
        if a and b: d.append(np.median(a) - np.median(b))
    return {'v': float(np.median([r['d'] for r in bj]) - np.median([r['d'] for r in bc])), 'lo': float(np.percentile(d, 2.5)), 'hi': float(np.percentile(d, 97.5)), 'n_cases': len(bj), 'n_ceil': len(bc)}
out['R3c'] = joint(both, cr); out['R3c_cases_rise'] = boot(both, med('d')); out['R3c_ceil_rise'] = boot(cr, med('d'))
out['S1'] = boot(lF, med('s')); out['S3'] = boot(lP, med('s'))
out['S1_overlap_p95'] = {'lo_above_p95': out['S1']['lo'] > sb['p95']}
out['S2_position'] = (out['S1']['v'] - sb['v']) / (out['ceil']['s_med_169'] - sb['v'])
out['S_by_label'] = {lb: (float(np.median([r['s'] for r in lF if r['label'] == lb])), sum(r['label'] == lb for r in lF)) for lb in ('related', 'unrelated')}
out['falls_birth_primary'] = {k: float(np.median([r['f'][k] for r in lP])) for k in ('own', 'cross', 'random', 'foreign', 'rj')}
# ------------------------------------------------------------------ Part A
def silu(x): return x / (1 + np.exp(-x))
def part_a(j, r):
    key = f"{j['pole']}__c{j['c']}"
    Z = {(rd, sd): np.load(RUN / ld(t) / 'prebirth' / f'{key}__{sd}.npz') for rd, t in (('b', j['birth']), ('p', j['t_before'])) for sd in ('J', 'O')}
    for (rd, sd), z in Z.items():
        assert str(z['read']) == {'b': 'birth', 'p': 'prebirth'}[rd] and str(z['side']) == sd and str(z['pole']) == j['pole']
    DJ, DO = r['DJ'], r['DO']
    assert {(int(l), int(k)) for l, k in zip(Z['b', 'J']['D_layer'], Z['b', 'J']['D_neuron'])} == DJ
    assert {(int(l), int(k)) for l, k in zip(Z['b', 'O']['D_layer'], Z['b', 'O']['D_neuron'])} == DO
    g = Z['b', 'J']['gP'].astype(f64); u = Z['b', 'J']['uP'].astype(f64)
    sg_ = 1 / (1 + np.exp(-g))
    cg = float(((sg_ + g * sg_ * (1 - sg_)) * u).mean()); cu = float((g * sg_).mean())
    def ra(sd, D):
        return float(np.median([Z['p', sd]['a_mean_abs'][l, k].astype(f64) / Z['b', sd]['a_mean_abs'][l, k].astype(f64) for l, k in D]))
    def rw(D):
        o = []
        for l, k in D:
            wb = cg * f64(Z['b', 'J']['loadsG'][l, k]) + cu * f64(Z['b', 'J']['loadsU'][l, k])
            wp = cg * f64(Z['p', 'J']['loadsG'][l, k]) + cu * f64(Z['p', 'J']['loadsU'][l, k])
            o.append(0.0 if np.sign(wb) != np.sign(wp) else abs(wp) / abs(wb))
        return float(np.median(o))
    sgn = 1.0 if j['pole'].endswith('+') else -1.0
    aP = lambda z: sgn * silu(z['gP'].astype(f64)) * z['uP'].astype(f64)
    rho_P = float(aP(Z['p', 'J']).mean() / aP(Z['b', 'J']).mean())
    rho_P_O = float(aP(Z['p', 'O']).mean() / aP(Z['b', 'O']).mean())
    rho_s = float(np.median(Z['p', 'J']['s_mean'].astype(f64) / Z['b', 'J']['s_mean'].astype(f64)))
    # global scale of upstream activity on J: median over ALL upstream neurons of a_mean_abs ratio
    am_p, am_b = Z['p', 'J']['a_mean_abs'].astype(f64), Z['b', 'J']['a_mean_abs'].astype(f64)
    ok = am_b > 0
    rho_all_J = float(np.median(am_p[ok] / am_b[ok]))
    aJb, aJp = aP(Z['b', 'J']).mean(), aP(Z['p', 'J']).mean(); aOb, aOp = aP(Z['b', 'O']).mean(), aP(Z['p', 'O']).mean()
    raJ, raO, rwJ, rwO = ra('J', DJ), ra('O', DO), rw(DJ), rw(DO)
    Dpre = {(int(l), int(k)) for l, k in zip(Z['p', 'J']['D_layer'], Z['p', 'J']['D_neuron'])}
    cos = lambda x, y: float(np.dot(x, y) / np.sqrt(np.dot(x, x) * np.dot(y, y)))
    return {'job': j['job'], 'neuron': r['neuron'], 'tercile': j['tercile'], 'birth': j['birth'], 'rho_a_J': raJ, 'rho_a_O': raO, 'rho_w_J': rwJ, 'rho_w_O': rwO,
            'r_a': rat(raJ, raO), 'r_w': rat(rwJ, rwO), 'rho_g': float(Z['p', 'J']['gP'].astype(f64).mean() / g.mean()), 'rho_u': float(Z['p', 'J']['uP'].astype(f64).mean() / u.mean()),
            'rho_P': rho_P, 'rho_P_O': rho_P_O, 'rho_P_rel': rat(rho_P, rho_P_O), 'rho_s': rho_s, 'rho_all_J': rho_all_J,
            'J_over_O_birth': float(aJb / aOb), 'J_over_O_pre': float(aJp / aOp), 'share_pre': len(DJ & Dpre) / M,
            'cos_G': cos(Z['p', 'J']['GP'].astype(f64), Z['b', 'J']['GP'].astype(f64)), 'cos_U': cos(Z['p', 'J']['UP'].astype(f64), Z['b', 'J']['UP'].astype(f64))}
PA = {tag: [part_a((next(j for j in (P if tag == 'primary' else F) if j['job'] == r['job'])), r) for r in rr] for tag, rr in (('primary', lP), ('fresh', lF))}
out['part_a'] = {}
for tag, rows in PA.items():
    o = {k: boot(rows, med(k)) for k in ('rho_a_O', 'rho_w_O', 'rho_P', 'r_a', 'r_w', 'rho_a_J', 'rho_w_J', 'rho_g', 'rho_u', 'cos_G', 'cos_U', 'share_pre', 'rho_P_O', 'rho_P_rel', 'rho_all_J', 'rho_s')}
    x = np.array([r['rho_P'] for r in rows])
    o['rho_P_q10_q50_q90'] = [float(np.percentile(x, q)) for q in (10, 50, 90)]
    o['n_rho_P_under_0.5'] = int((x < 0.5).sum()); o['n'] = len(rows)
    o['n_rho_P_over_1'] = int((x > 1).sum())
    o['n_r_a_under_0.5'] = int(sum(r['r_a'] < 0.5 for r in rows)); o['n_r_w_under_0.5'] = int(sum(r['r_w'] < 0.5 for r in rows))
    o['n_rho_P_rel_under_0.5'] = int(sum(r['rho_P_rel'] < 0.5 for r in rows))
    o['by_birth'] = {}
    for b in sorted({r['birth'] for r in rows}):
        rs = [r for r in rows if r['birth'] == b]
        o['by_birth'][b] = {'n': len(rs), 'rho_P': float(np.median([r['rho_P'] for r in rs])), 'rho_P_O': float(np.median([r['rho_P_O'] for r in rs])),
                            'rho_P_rel': float(np.median([r['rho_P_rel'] for r in rs])), 'rho_a_J': float(np.median([r['rho_a_J'] for r in rs])),
                            'rho_a_O': float(np.median([r['rho_a_O'] for r in rs])), 'rho_all_J': float(np.median([r['rho_all_J'] for r in rs])),
                            'rho_s': float(np.median([r['rho_s'] for r in rs])),
                            'n_rho_P_under_0.5': sum(r['rho_P'] < 0.5 for r in rs), 'n_rel_under_0.5': sum(r['rho_P_rel'] < 0.5 for r in rs)}
    o['J_over_O'] = {'birth': float(np.median([r['J_over_O_birth'] for r in rows])), 'pre': float(np.median([r['J_over_O_pre'] for r in rows]))}
    out['part_a'][tag] = o
json.dump(out, open(OUT / 'recompute.json', 'w'), indent=1, default=lambda x: float(x) if isinstance(x, (np.floating, np.integer)) else (x.tolist() if isinstance(x, np.ndarray) else str(x)))
json.dump({tag: rows for tag, rows in PA.items()}, open(OUT / 'part_a_rows.json', 'w'), indent=0, default=float)
print(json.dumps({k: v for k, v in out.items() if k != 'part_a'}, indent=1, default=lambda x: float(x) if isinstance(x, (np.floating, np.integer)) else (x.tolist() if isinstance(x, np.ndarray) else str(x))))
print(json.dumps(out['part_a'], indent=1, default=float))
