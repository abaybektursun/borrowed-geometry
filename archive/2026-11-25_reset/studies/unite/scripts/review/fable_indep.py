# Fable's independent recompute. Reads banked Grams and per-window NLLs only.
import json, pathlib, numpy as np, glob
R = pathlib.Path('/Users/abaybektursun/projects/interp_research-unite/studies/unite/results')
import sys; items = json.load(open(sys.argv[1]))  # inputs/7076e7e5407b/j4c_items.json
fz = json.load(open(R.parent/'PREREG_FREEZE2.json'))
step = {}
for p in R.glob('j4[abc]/1/t[0-9][0-9]'): step[int(p.name[1:])] = p
def T_of(M, J, O):
    a = M[np.ix_(J, J)]; wj = (a.sum()-np.trace(a))/(len(J)*(len(J)-1))
    b = M[np.ix_(O, O)]; wo = (b.sum()-np.trace(b))/(len(O)*(len(O)-1))
    x = M[np.ix_(J, O)].mean()
    return (x/np.sqrt(wj*wo) if wj > 0 and wo > 0 else np.nan), wj, wo
ter = lambda L: (L >= 11) + (L >= 22)
out = {}
for sub, w_noise, bands in (('grams_grad', fz['W_noise'], fz['band_edges']), ('grams', fz['secondary_direct']['W_noise'], fz['secondary_direct']['band_edges'])):
    bands = {int(k): v for k, v in bands.items()}
    jobs, ceils, seen = [], [], set()
    for j in items['jobs']:
        if not j['primary']: continue
        z = np.load(step[j['birth']]/sub/f"{j['pole']}.npz"); idx = {int(r): i for i, r in enumerate(z['ranks'])}
        o = next(o for o in j['older'] if o['c'] == j['o_star'])
        J = [idx[r] for r in j['ranks']]; O = [idx[r] for r in o['ranks']]
        t, wj, wo = T_of(z['M'].astype(float), J, O)
        L = int(j['pole'][1:3])
        jobs.append(dict(neuron=j['pole'][:-1], ter=ter(L), T=t, live=(wj > w_noise and wo > w_noise and np.isfinite(t))))
        c = j['ceiling']
        if c and (j['pole'], j['birth'], c['c']) not in seen:
            seen.add((j['pole'], j['birth'], c['c']))
            tc, a, b = T_of(z['M'].astype(float), [idx[r] for r in c['sides'][0]], [idx[r] for r in c['sides'][1]])
            ceils.append(dict(neuron=j['pole'][:-1], ter=ter(L), T=tc, live=(a > w_noise and b > w_noise and np.isfinite(tc))))
    live = [r for r in jobs if r['live']]; cl = [r for r in ceils if r['live']]
    inb = lambda r: bands[r['ter']][0] <= r['T'] <= bands[r['ter']][1]
    f = np.mean([inb(r) for r in live]); fc = np.mean([inb(r) for r in cl])
    out[sub] = dict(n=len(jobs), live=len(live), median_T=float(np.median([r['T'] for r in live])), median_ceiling=float(np.median([r['T'] for r in cl])), f=float(f), f_c=float(fc), p=float((f-fc)/(1-fc)),
                    share_above_band=float(np.mean([r['T'] > bands[r['ter']][1] for r in live])), share_below_band=float(np.mean([r['T'] < bands[r['ter']][0] for r in live])),
                    q25_q75=[float(np.percentile([r['T'] for r in live], q)) for q in (25, 75)])
print(json.dumps(out, indent=1))
# Arm 2: R for the registered arm, per hop, from per-window NLLs
def R(d, hop, arm):
    pw = lambda a: np.array(json.load(open(R/d/'per_item'/f'{hop}__{a}.json'))['nll_per_window'], float)
    c, p, a = pw('child'), pw('parent'), pw(arm)
    rng = np.random.default_rng(1); idx = rng.integers(0, c.size, (10000, c.size))
    r = (c[idx].mean(1)-a[idx].mean(1))/(c[idx].mean(1)-p[idx].mean(1))
    return dict(n=int(c.size), child=float(c.mean()), parent=float(p.mean()), arm=float(a.mean()), R=float((c.mean()-a.mean())/(c.mean()-p.mean())), lo=float(np.percentile(r, 2.5)), hi=float(np.percentile(r, 97.5)))
for hop in ('H5', 'H5p', 'H4'):
    print('F1', hop, R('j2/1', hop, 'last_4_head'))
for arm in ('all_mlp', 'top10000_both', 'tail10000_both', 'top1000_both', 'tail1000_both'):
    print('F2 H5', arm, R('j5/1', 'H5', arm))
print('F2 H5p all_mlp', R('j5/1', 'H5p', 'all_mlp')['R'], 'H4 all_mlp', R('j5/1', 'H4', 'all_mlp')['R'])

import json, pathlib, numpy as np
RES = pathlib.Path('/Users/abaybektursun/projects/interp_research-unite/studies/unite/results')
def rec(d, hop, arm, seed=1):
    pw = lambda a: np.array(json.load(open(RES/d/'per_item'/f'{hop}__{a}.json'))['nll_per_window'], float)
    c, p, a = pw('child'), pw('parent'), pw(arm)
    idx = np.random.default_rng(seed).integers(0, c.size, (10000, c.size))
    r = (c[idx].mean(1)-a[idx].mean(1))/(c[idx].mean(1)-p[idx].mean(1))
    return dict(n=int(c.size), child=round(float(c.mean()),4), parent=round(float(p.mean()),4), arm=round(float(a.mean()),4), R=round(float((c.mean()-a.mean())/(c.mean()-p.mean())),3), lo=round(float(np.percentile(r,2.5)),3), hi=round(float(np.percentile(r,97.5)),3))
for hop in ('H5','H5p','H4'):
    print('F1', hop, 'last_4_head', rec('j2/1', hop, 'last_4_head'))
for arm in ('all_mlp','all_attention','top10_both','tail10_both','top1000_both','tail1000_both','top10000_both','tail10000_both'):
    print('F2 H5', arm, rec('j5/1','H5',arm))
for hop in ('H5p','H4'):
    print('F2', hop, 'all_mlp', rec('j5/1',hop,'all_mlp')['R'])
# paired top-tail difference at k=10000 and k=10, with my seed
def diff(hop,k,seed=1):
    pw = lambda a: np.array(json.load(open(RES/'j5/1'/'per_item'/f'{hop}__{a}.json'))['nll_per_window'], float)
    c,p,t,b = pw('child'),pw('parent'),pw(f'top{k}_both'),pw(f'tail{k}_both')
    idx = np.random.default_rng(seed).integers(0,c.size,(10000,c.size)); cm,pm=c[idx].mean(1),p[idx].mean(1)
    d=(cm-t[idx].mean(1))/(cm-pm)-(cm-b[idx].mean(1))/(cm-pm)
    return [round(float(np.percentile(d,q)),4) for q in (2.5,97.5)]
print('top-tail k10', diff('H5',10), 'k10000', diff('H5',10000))
