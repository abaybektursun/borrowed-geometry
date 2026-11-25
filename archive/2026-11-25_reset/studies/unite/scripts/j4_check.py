# Independent recompute of the J4 primary verdict from the banked Grams. Imports none of the study's code.
import json, sys, pathlib, numpy as np
R = pathlib.Path(__file__).resolve().parents[1]/'results'
items = json.load(open(sys.argv[1]))
fz = json.load(open(R.parent/'PREREG_FREEZE2.json'))
dirs = {}
for j in 'abc':
    for t in sorted((R/f'j4{j}'/'1').glob('t[0-9][0-9]')):
        dirs[int(t.name[1:])] = t
print('checkpoints', sorted(dirs))
cache = {}
def G(b, sub, pole):
    k = (b, sub, pole)
    if k not in cache:
        z = np.load(dirs[b]/sub/f'{pole}.npz')
        cache[k] = (z['M'].astype(np.float64), z['M_foreign'].astype(np.float64) if 'M_foreign' in z.files else None, {int(r): i for i, r in enumerate(z['ranks'])})
    return cache[k]
def WX(M, idx, J, O):
    a = [idx[r] for r in J]; b = [idx[r] for r in O]
    S = M[np.ix_(a, a)]; wj = (S.sum()-np.trace(S))/(len(a)*(len(a)-1))
    S = M[np.ix_(b, b)]; wo = (S.sum()-np.trace(S))/(len(b)*(len(b)-1))
    x = M[np.ix_(a, b)].mean()
    return wj, wo, x
def T(wj, wo, x):
    return x/np.sqrt(wj*wo) if wj > 0 and wo > 0 else np.nan
ter = lambda L: int(L >= 11)+int(L >= 22)
def run(sub, fr, verdict, pilot):
    wn = fr['W_noise']; band = {int(k): v for k, v in fr['band_edges'].items()}
    rows, ceil, seen = [], [], set()
    for j in items['jobs']:
        if not j['primary']: continue
        L = int(j['pole'][1:3]); o = next(o for o in j['older'] if o['c'] == j['o_star'])
        M, Mf, idx = G(j['birth'], sub, j['pole'])
        wj, wo, x = WX(M, idx, j['ranks'], o['ranks']); t = T(wj, wo, x)
        M15, _, idx15 = G(15, sub, j['pole'])
        e = WX(M15, idx15, j['ranks'], o['ranks']); t15 = T(*e)
        fj = WX(Mf, idx, j['ranks'], o['ranks']) if Mf is not None else (np.nan,)*3
        rows.append(dict(job=j['job'], n=j['pole'][:-1], ter=ter(L), T=t, wj=wj, wo=wo, x=x, c=(wj <= wn or wo <= wn or not np.isfinite(t)), T15=t15, c15=(e[0] <= wn or e[1] <= wn or not np.isfinite(t15)), Tf=T(*fj), fwj=fj[0], fwo=fj[1], fx=fj[2]))
        c = j['ceiling']
        if c and (j['pole'], j['birth'], c['c']) not in seen:
            seen.add((j['pole'], j['birth'], c['c']))
            w = WX(M, idx, c['sides'][0], c['sides'][1]); tc = T(*w)
            ceil.append(dict(n=j['pole'][:-1], ter=ter(L), T=tc, c=(w[0] <= wn or w[1] <= wn or not np.isfinite(tc))))
    vr = {r['job']: r for r in verdict['job_rows']}
    print(sub, 'max |T - verdict| on live', max(abs(r['T']-vr[r['job']]['T']) for r in rows if np.isfinite(r['T'])), 'cancel flags equal', all(r['c'] == vr[r['job']]['cancelled'] for r in rows))
    live = [r for r in rows if not r['c']]; cl = [r for r in ceil if not r['c']]
    inb = lambda r: band[r['ter']][0] <= r['T'] <= band[r['ter']][1]
    f = np.mean([inb(r) for r in live]); fc = np.mean([inb(r) for r in cl]); p = (f-fc)/(1-fc)
    print(sub, 'n', len(rows), 'live', len(live), 'median T', np.median([r['T'] for r in live]), 'median ceil', np.median([r['T'] for r in cl]), 'f', f, 'f_c', fc, 'p', p)
    print(sub, 'median T15', np.median([r['T15'] for r in rows if not r['c15']]), 'n', sum(not r['c15'] for r in rows))
    # planted
    pl = {0: [], 1: [], 2: []}
    for r in pilot['planted_rows']:
        if np.isfinite(r['T_count_matched']): pl[ter(r['layer'])].append(r['T_count_matched'])
    pl = {k: np.array(v) for k, v in pl.items()}
    wall = {t: sum(r['ter'] == t for r in rows)/len(rows) for t in pl}
    wlive = {t: sum(r['ter'] == t for r in live)/len(live) for t in pl}
    pm = lambda w: sum(w[t]*np.median(pl[t]) for t in pl)
    print(sub, 'planted tercile medians', {t: round(float(np.median(pl[t])), 4) for t in pl}, 'n', {t: pl[t].size for t in pl})
    print(sub, 'planted median, all-job weights', pm(wall), wall, ' live-job weights', pm(wlive), wlive)
    # own seed bootstrap
    rng = np.random.default_rng(20261101); B = 10000
    by = {}
    for r in live: by.setdefault(r['n'], []).append(r)
    keys = sorted(by)
    bc = {}
    for r in cl: bc.setdefault(r['n'], []).append(r)
    allk = sorted(set(by) | set(bc))
    meds, ps = np.empty(B), np.empty(B)
    for b in range(B):
        pick = rng.integers(0, len(keys), len(keys))
        meds[b] = np.median([r['T'] for i in pick for r in by[keys[i]]])
        pk = [allk[i] for i in rng.integers(0, len(allk), len(allk))]
        a = [inb(r) for k in pk for r in by.get(k, [])]; c = [inb(r) for k in pk for r in bc.get(k, [])]
        ps[b] = (np.mean(a)-np.mean(c))/(1-np.mean(c))
    print(sub, 'median T interval, other seed', np.percentile(meds, [2.5, 97.5]), ' p interval', np.percentile(ps, [2.5, 97.5]))
    dp = {w: np.zeros(B) for w in ('all', 'live')}
    for t in pl:
        d = np.median(pl[t][rng.integers(0, pl[t].size, (B, pl[t].size))], axis=1)
        dp['all'] += wall[t]*d; dp['live'] += wlive[t]*d
    print(sub, 'planted interval all', np.percentile(dp['all'], [2.5, 97.5]), ' live', np.percentile(dp['live'], [2.5, 97.5]))
    for t in pl:
        lt = [r['T'] for r in live if r['ter'] == t]
        print(sub, f'tercile {t}: live {len(lt)}, real median {np.median(lt):.3f}, planted median {np.median(pl[t]):.3f}, band {band[t]}, share in band {np.mean([inb(r) for r in live if r["ter"]==t]):.3f}, share above {np.mean([r["T"]>band[t][1] for r in live if r["ter"]==t]):.3f}, share below {np.mean([r["T"]<band[t][0] for r in live if r["ter"]==t]):.3f}')
    # foreign
    fin = [r for r in live if np.isfinite(r['Tf'])]
    print(sub, 'foreign finite', len(fin), 'of', len(live), 'median T_foreign', np.median([r['Tf'] for r in fin]), 'median diff', np.median([r['T']-r['Tf'] for r in fin]), 'median T on same jobs', np.median([r['T'] for r in fin]), 'median T of jobs with no finite foreign', np.median([r['T'] for r in live if not np.isfinite(r['Tf'])]) if len(fin) < len(live) else None)
    print(sub, 'foreign median W(J), W(O), X', np.nanmedian([r['fwj'] for r in live]), np.nanmedian([r['fwo'] for r in live]), np.nanmedian([r['fx'] for r in live]), ' own', np.median([r['wj'] for r in live]), np.median([r['wo'] for r in live]), np.median([r['x'] for r in live]), ' W_noise', wn)
    print(sub, 'share of live jobs whose foreign W(J) or W(O) is at or under W_noise', np.mean([(r['fwj'] <= wn or r['fwo'] <= wn) for r in live]))
    print(sub, 'planted T_foreign median', np.nanmedian([r['T_foreign'] for r in pilot['planted_rows'] if r.get('T_foreign') is not None]), ' planted T_full median', np.nanmedian([r['T_full'] for r in pilot['planted_rows']]))
    return rows
g = run('grams_grad', fz, json.load(open(R/'j4/verdict_gradient.json')), json.load(open(R/'j1g/pilot_grad.json')))
d = run('grams', fz['secondary_direct'], json.load(open(R/'j4/verdict_direct.json')), json.load(open(R/'j1/pilot.json')))

# Exploratory, not a frozen rule: is the gradient foreign Gram above the noise line?
wn = fz['W_noise']
live = [r for r in g if not r['c']]
fin = [r for r in live if np.isfinite(r['Tf'])]
above = [r for r in fin if r['fwj'] > wn and r['fwo'] > wn]
print('gradient live', len(live), 'finite foreign', len(fin), 'foreign W both above W_noise', len(above))
print('finite foreign, one W at or under noise', len(fin)-len(above))
print('own W median / foreign W median', np.median([r['wj'] for r in live])/np.nanmedian([r['fwj'] for r in live]), np.median([r['wo'] for r in live])/np.nanmedian([r['fwo'] for r in live]))
def boot(rs, fn, B=10000, seed=20261101):
    by = {}
    for r in rs: by.setdefault(r['n'], []).append(r)
    k = sorted(by); rng = np.random.default_rng(seed); o = np.empty(B)
    for b in range(B):
        o[b] = fn([r for i in rng.integers(0, len(k), len(k)) for r in by[k[i]]])
    return fn(rs), np.percentile(o, [2.5, 97.5]), len(k)
print('above-noise subset: T', boot(above, lambda s: np.median([r['T'] for r in s])), 'T_foreign', boot(above, lambda s: np.median([r['Tf'] for r in s])), 'T-T_foreign', boot(above, lambda s: np.median([r['T']-r['Tf'] for r in s])))
print('above-noise subset by tercile', {t: sum(r['ter'] == t for r in above) for t in range(3)})
ld = [r for r in d if not r['c']]
print('direct T-T_foreign', boot([r for r in ld if np.isfinite(r['Tf'])], lambda s: np.median([r['T']-r['Tf'] for r in s])))
print('direct by tercile T, T_foreign', {t: (round(float(np.median([r['T'] for r in ld if r['ter'] == t])), 3), round(float(np.median([r['Tf'] for r in ld if r['ter'] == t and np.isfinite(r['Tf'])])), 3)) for t in range(3)})
for name in ('gradient', 'direct'):
    v = json.load(open(R/f'j4/verdict_{name}.json'))
    for t in range(3):
        c = v[f'tercile_{t}']['median_comparison']
        print(name, 'tercile', t, 'T', [round(c['median_T_birth'][k], 3) for k in ('point', 'lo', 'hi')], 'planted', [round(c['planted_median'][k], 3) for k in ('point', 'lo', 'hi')], c['birth_vs_planted'])
    print(name, 'all_1049 rules', v['all_1049']['rules'])
pg = json.load(open(R/'j1g/pilot_grad.json'))['planted_rows']
pd_ = json.load(open(R/'j1/pilot.json'))['planted_rows']
print('planted pair count', len(pg), len(pd_), 'planted W(J), W(O) median gradient', np.median([r['WJ'] for r in pg]), np.median([r['WO'] for r in pg]), 'share under W_noise', np.mean([(r['WJ'] <= wn or r['WO'] <= wn) for r in pg]))
print('direct foreign planted rows with T_foreign', sum(r.get('T_foreign') is not None for r in pd_))

# Exploratory: real jobs under W_noise are cancelled; planted pairs are not. Apply the same filter to the planted reference.
for name, rows_, pr, w_ in (('gradient', g, pg, fz['W_noise']), ('direct', d, pd_, fz['secondary_direct']['W_noise'])):
    print(name, 'planted pairs under W_noise by tercile', {t: (sum(1 for r in pr if ter(r['layer']) == t and (r['WJ'] <= w_ or r['WO'] <= w_)), sum(1 for r in pr if ter(r['layer']) == t)) for t in range(3)})
    keep = {t: np.array([r['T_count_matched'] for r in pr if ter(r['layer']) == t and r['WJ'] > w_ and r['WO'] > w_ and np.isfinite(r['T_count_matched'])]) for t in range(3)}
    wa = {t: sum(r['ter'] == t for r in rows_)/len(rows_) for t in range(3)}
    rng = np.random.default_rng(20261101); B = 10000; dr = np.zeros(B); pt = 0.0
    for t in range(3):
        pt += wa[t]*np.median(keep[t])
        dr += wa[t]*np.median(keep[t][rng.integers(0, keep[t].size, (B, keep[t].size))], axis=1)
    print(name, 'planted median after the same W filter', pt, np.percentile(dr, [2.5, 97.5]), 'tercile medians', {t: round(float(np.median(keep[t])), 3) for t in range(3)}, 'n', {t: keep[t].size for t in range(3)})
vd = json.load(open(R/'j4/verdict_direct.json'))
print('direct median T_fixed', vd['sensitivity']['median_T_fixed_coefficients'])
