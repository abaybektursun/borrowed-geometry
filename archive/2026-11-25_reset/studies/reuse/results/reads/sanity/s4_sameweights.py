"""Sanity check 4: is the overlap s' of D'(J) and D'(O*) more than the pole's own input weights give on ANY contexts?
Offline proxy from the SPEC4 Part A banks (prebirth/*.npz, read 'birth'): per upstream neuron k the bank holds mean|a_k| on the
context set, the layer scale means, and the pole's loads G_P.d_k, U_P.d_k. Proxy attribution on a context set C:
    A~_k(C) = mean|a_k|(C) * s_l(C) * |cg G.d_k + cu U.d_k|   (cg, cu: the pole's mean coefficients over J at birth)
It drops the sign of a_k and the per-context coefficient, so it is a proxy; its overlap with the true D'(J) is printed first.
The null holds the pole's weights fixed and swaps the contexts: the same proxy on another case's contexts captured at the same
load (layer >= L, different neuron), restricted to layers < L. Everything B_t-excluded. Read-only."""
import json, glob, collections, numpy as np, pathlib
R = pathlib.Path('/Users/abaybektursun/projects/interp_research-clean-neurons/studies/reuse')
B1 = R/'results/birth/1'
items = json.load(open(R/'inputs/birth_items.json'))
setof = {f"{x['pole']}__c{x['c']}": 'P' for x in items['primary']}; setof.update({f"{x['pole']}__c{x['c']}": 'F' for x in items['fresh']})
info = {f"{x['pole']}__c{x['c']}": x for x in items['primary'] + items['fresh']}
M = 50
def coef(g, u):
    s = 1 / (1 + np.exp(-g)); return ((s + g * s * (1 - s)) * u).mean(), (g * s).mean()
def topset(score, excl):
    sc = score.copy().ravel(); sc[excl[:sc.size]] = -np.inf
    i = np.argpartition(-sc, M)[:M]; W = score.shape[1]
    return set(zip((i // W).tolist(), (i % W).tolist()))
out = collections.defaultdict(list)
for td in sorted(glob.glob(str(B1/'t*'))):
    t = td.split('/')[-1]
    hb = json.load(open(f'{td}/high_background.json'))['members'] if pathlib.Path(f'{td}/high_background.json').exists() else []
    excl = np.zeros(31 * 11008, bool)
    for l, k, _ in hb: excl[int(l) * 11008 + int(k)] = True
    caps = {}
    for f in glob.glob(f'{td}/prebirth/*__J.npz') + glob.glob(f'{td}/prebirth/*__O.npz'):
        z = np.load(f); key = f.split('/')[-1].rsplit('__', 1)[0]
        caps[(key, str(z['side']))] = dict(read=str(z['read']), am=z['a_mean_abs'].astype(np.float64), s=z['s_mean'].astype(np.float64),
            g=z['gP'].astype(np.float64), u=z['uP'].astype(np.float64), LG=z['loadsG'].astype(np.float64) if 'loadsG' in z.files else None,
            LU=z['loadsU'].astype(np.float64) if 'loadsU' in z.files else None,
            D=set(zip(z['D_layer'].tolist(), z['D_neuron'].tolist())))
    for (key, side), cJ in caps.items():
        if side != 'J' or cJ['read'] != 'birth' or cJ['LG'] is None:
            continue
        cO = caps[(key, 'O')]; x = info[key]; L = x['layer']
        cg, cu = coef(cJ['g'], cJ['u'])
        w = np.abs(cg * cJ['LG'] + cu * cJ['LU'])                     # [L, W] weights-only alignment
        pJ = topset(cJ['am'] * cJ['s'][:, None] * w, excl); pO = topset(cO['am'] * cO['s'][:, None] * w, excl)
        pW = topset(w, excl)
        DJ, DO = cJ['D'], cO['D']
        shared = DJ & DO
        nulls = []
        for (k2, s2), c2 in caps.items():
            x2 = info[k2]
            if x2['layer'] < L or x2['neuron'] == x['neuron']:
                continue
            nulls.append(len(DJ & topset(c2['am'][:L] * c2['s'][:L, None] * w, excl)) / M)
        out[setof[key]].append(dict(key=key, t=t, L=L, valJ=len(DJ & pJ) / M, valO=len(DO & pO) / M, s_true=len(shared) / M,
            DJ_vs_proxyO=len(DJ & pO) / M, DJ_vs_proxyOther=float(np.median(nulls)) if nulls else np.nan, n_null=len(nulls),
            DJ_in_W=len(DJ & pW) / M, DO_in_W=len(DO & pW) / M, shared_in_W=(len(shared & pW) / len(shared)) if shared else np.nan))
res = {}
for s in 'PF':
    rr = out[s]; a = lambda k: np.array([r[k] for r in rr], float)
    res[s] = {k: float(np.nanmedian(a(k))) for k in ('valJ', 'valO', 's_true', 'DJ_vs_proxyO', 'DJ_vs_proxyOther', 'DJ_in_W', 'DO_in_W', 'shared_in_W')}
    res[s]['n'] = len(rr)
    res[s]['share_cases_proxyO_gt_other'] = float(np.nanmean(a('DJ_vs_proxyO') > a('DJ_vs_proxyOther')))
    res[s]['median_n_null_sets'] = float(np.median(a('n_null')))
    print(s, json.dumps(res[s], indent=0))
json.dump({'summary': res, 'cases': out}, open(R/'results/sanity/s4_sameweights.json', 'w'), indent=0)
