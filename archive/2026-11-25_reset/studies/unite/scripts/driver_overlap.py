"""Sparse driver overlap from the banked top-20 table of the direct readout. Exploratory, offline, NumPy only.

    python3 -I studies/unite/scripts/driver_overlap.py <j4c_items.json> studies/unite/results/j4/driver_overlap.json

D(S) for a set S of contexts = the m (layer, neuron) pairs with the largest sum of top_A over S's contexts, where each
context contributes only its own banked top 20 by |A_k|. A job-level set is therefore a union of per-context tops: a
neuron that sits just outside a context's top 20 counts 0 there. Overlap share s = |D(J) ∩ D(O*)| / m, at m = 20 and at
m_max = min(distinct pairs in J's union, in O*'s union). Real jobs and ceiling splits at birth, planted pairs at T_15.
"""
import json
import pathlib
import sys

import numpy as np

HOME = pathlib.Path('/Users/abaybektursun/projects')
U = HOME / 'interp_research-unite/studies/unite'
R = U / 'results'
N_BOOT = 2_000
M20 = 20


def tercile(L):
    return int(L >= 11) + int(L >= 22)


def summed(z, rows):
    s = {}
    for i in rows:
        for l, n, a in zip(z['top_layer'][i].tolist(), z['top_neuron'][i].tolist(), z['top_A'][i].tolist()):
            s[(l, n)] = s.get((l, n), 0.0) + a
    return s


def top(s, m):
    return {k for k, _ in sorted(s.items(), key=lambda kv: (-kv[1], kv[0]))[:m]}


def overlap(z, A, B):
    sa, sb = summed(z, A), summed(z, B)
    mm = min(len(sa), len(sb))
    return {'s20': len(top(sa, M20) & top(sb, M20)) / M20, 's_max': len(top(sa, mm) & top(sb, mm)) / mm, 'm_max': mm}


def boot(rows, key, unit, seed=0):
    g = {}
    for r in rows:
        g.setdefault(r[unit], []).append(r[key])
    keys = sorted(g)
    if not keys:
        return None
    rng = np.random.default_rng(seed)
    d = np.array([np.median([x for i in rng.integers(0, len(keys), len(keys)) for x in g[keys[i]]]) for _ in range(N_BOOT)])
    return {'median': float(np.median([x for k in keys for x in g[k]])), 'lo': float(np.percentile(d, 2.5)), 'hi': float(np.percentile(d, 97.5)), 'n': sum(map(len, g.values())), 'n_units': len(keys)}


def auc(c, p):
    c, p = np.asarray(c, float), np.asarray(p, float)
    return float(((c[:, None] > p[None, :]).sum() + 0.5 * (c[:, None] == p[None, :]).sum()) / (c.size * p.size))


def auc_boot(ceil, plant, key, seed=0):
    """P(ceiling value > planted value); ceilings resampled over neurons, planted over pairs, independently, same rng."""
    g = {}
    for r in ceil:
        g.setdefault(r['neuron'], []).append(r[key])
    keys = sorted(g)
    pv = np.array([r[key] for r in plant])
    rng = np.random.default_rng(seed)
    d = np.empty(N_BOOT)
    for b in range(N_BOOT):
        c = [x for i in rng.integers(0, len(keys), len(keys)) for x in g[keys[i]]]
        d[b] = auc(c, pv[rng.integers(0, pv.size, pv.size)])
    return {'auc': auc([x for k in keys for x in g[k]], pv), 'lo': float(np.percentile(d, 2.5)), 'hi': float(np.percentile(d, 97.5)), 'n_ceiling': sum(map(len, g.values())), 'n_planted': int(pv.size)}


def table(rows, unit):
    out = {}
    for key in ('s20', 's_max'):
        out[key] = {'all': boot(rows, key, unit), **{f'tercile_{t}': boot([r for r in rows if r['ter'] == t], key, unit) for t in (0, 1, 2)}}
    out['median_m_max'] = float(np.median([r['m_max'] for r in rows]))
    out['median_sizes'] = [float(np.median([r['nA'] for r in rows])), float(np.median([r['nB'] for r in rows]))]
    return out


def main():
    items_path, out_path = sys.argv[1], sys.argv[2]
    items = json.load(open(items_path))
    step = {int(p.name[1:]): p for p in R.glob('j4[abc]/1/t[0-9][0-9]')}
    offsets = np.load(HOME / 'interp_research-neurons-harvest/bank/neurons/w1/q4b/1/out/corpus/corpus/tok/olmo3/doc_offsets.npy')
    S_DIR = HOME / 'interp_research-neurons-explain/bank/w4/o7_s_v2/explain'
    s_tok = np.load(S_DIR / 'positions.npz')['tok']
    pt = {p: s_tok[i] for i, p in enumerate(json.load(open(S_DIR / 'positions_poles.json')))}
    live_direct = {r['job']: not r['cancelled'] for r in json.load(open(R / 'j4/verdict_direct.json'))['job_rows']}

    prim = [j for j in items['jobs'] if j['primary']]
    real, ceil, seen, skipped_L0 = [], [], set(), 0
    for j in prim:
        L = int(j['pole'][1:3])
        if L == 0:
            skipped_L0 += 1
            continue
        z = np.load(step[j['birth']] / 'grams' / f"{j['pole']}.npz")
        idx = {int(r): i for i, r in enumerate(z['ranks'])}
        o = next(o for o in j['older'] if o['c'] == j['o_star'])
        dj = set(np.searchsorted(offsets, pt[j['pole']][j['ranks']], 'right').tolist())
        do = set(np.searchsorted(offsets, pt[j['pole']][o['ranks']], 'right').tolist())
        J, O = [idx[r] for r in j['ranks']], [idx[r] for r in o['ranks']]
        real.append({'job': j['job'], 'neuron': j['pole'][:-1], 'ter': tercile(L), 'shares_document': bool(dj & do), 'live_direct': live_direct[j['job']], 'nA': len(J), 'nB': len(O), **overlap(z, J, O)})
        c = j['ceiling']
        if c and (j['pole'], j['birth'], c['c']) not in seen:
            seen.add((j['pole'], j['birth'], c['c']))
            A, B = [idx[r] for r in c['sides'][0]], [idx[r] for r in c['sides'][1]]
            ceil.append({'pole': j['pole'], 'birth': j['birth'], 'neuron': j['pole'][:-1], 'ter': tercile(L), 'nA': len(A), 'nB': len(B), **overlap(z, A, B)})
    assert sum(r['shares_document'] for r in real) <= 209

    # planted pairs at T_15, full sides and count-matched to the real job counts (UNITE §3: 200 draws, seed 0, median)
    counts = [[len(j['ranks']), max(len(o['ranks']) for o in j['older'])] for j in items['jobs']]
    assert len(counts) == 1049
    pc = json.load(open(R / 'j1/1/t15/planted_contexts.json'))
    plant = []
    for u, r in sorted(pc.items()):
        if not r['kept']:
            continue
        z = np.load(R / 'j1/1/t15/grams' / f'{u}.npz')
        idx = {int(x): i for i, x in enumerate(z['ranks'])}
        J, O = [idx[x] for x in r['J'] if x in idx], [idx[x] for x in r['O'] if x in idx]
        assert len(J) == len(r['J']) and len(O) == len(r['O']), u
        full = overlap(z, J, O)
        rng = np.random.default_rng(0)
        draws = []
        for _ in range(200):
            nj, no = counts[rng.integers(len(counts))]
            a = rng.choice(J, min(max(nj, 2), len(J)), replace=False).tolist()
            b = rng.choice(O, min(max(no, 2), len(O)), replace=False).tolist()
            draws.append(overlap(z, a, b))
        plant.append({'unit': u, 'neuron': u, 'ter': tercile(r['layer']), 'nA': len(J), 'nB': len(O), 's20_full': full['s20'], 's_max_full': full['s_max'], 'm_max_full': full['m_max'],
                      's20': float(np.median([d['s20'] for d in draws])), 's_max': float(np.median([d['s_max'] for d in draws])), 'm_max': float(np.median([d['m_max'] for d in draws]))})
    assert len(plant) == 56, len(plant)

    # T on the same objects, for the separation comparison: live primary ceilings at birth, planted T_count_matched at T_15
    tsep = {}
    for name, pilot in (('gradient', 'j1g/pilot_grad.json'), ('direct', 'j1/pilot.json')):
        v = json.load(open(R / f'j4/verdict_{name}.json'))
        cr = [{'neuron': r['neuron'], 'T': r['T']} for r in v['ceiling_rows'] if r['primary'] and not r['cancelled']]
        pr = [{'T': r['T_count_matched']} for r in json.load(open(R / pilot))['planted_rows'] if np.isfinite(r['T_count_matched'])]
        tsep[name] = auc_boot(cr, pr, 'T')
        tsep[name].update({'median_ceiling_T': float(np.median([r['T'] for r in cr])), 'median_planted_T_unweighted': float(np.median([r['T'] for r in pr]))})

    pf = [{**r, 's20': r['s20_full'], 's_max': r['s_max_full'], 'm_max': r['m_max_full']} for r in plant]
    out = {'script': 'studies/unite/scripts/driver_overlap.py', 'items': items_path, 'readout': 'direct (grams/<pole>.npz: top_layer, top_neuron, top_A)',
           'limit': 'The bank holds only each context\'s top 20 upstream neurons by |A_k|. D(S) is built from the union of those per-context tops; a neuron just outside a context\'s top 20 contributes 0 there, so sums and sets are truncated, more so for small S. Not a full job-level ranking.',
           'definition': {'D': 'the m (layer, neuron) pairs with the largest signed sum of top_A over the contexts of a side; ties by (layer, neuron)', 's20': '|D(A) ∩ D(B)| / 20', 's_max': '|D(A) ∩ D(B)| / m_max, m_max = min(distinct pairs in A\'s union, in B\'s union), per pair'},
           'objects': {'real': 'primary jobs at birth, J against O*, L >= 1', 'ceiling': 'primary ceiling splits at birth, one per (pole, birth, older job), side 0 against side 1, L >= 1',
                       'planted': 'kept planted pairs at T_15 (results/j1/1/t15), J against O; s20 and s_max are count-matched (median over 200 subsamples to the 1,049 real (|J|, |O*|) counts, seed 0); *_full on full sides'},
           'bootstrap': 'medians, 95% percentile intervals, 2,000 draws, seed 0, over neurons for real and ceiling, over pairs for planted',
           'n': {'real': len(real), 'real_skipped_L0': skipped_L0, 'ceiling': len(ceil), 'planted': len(plant)},
           'real': table(real, 'neuron'), 'real_document_disjoint': table([r for r in real if not r['shares_document']], 'neuron'), 'real_shares_document': table([r for r in real if r['shares_document']], 'neuron'),
           'real_live_direct': table([r for r in real if r['live_direct']], 'neuron'),
           'ceiling': table(ceil, 'neuron'), 'planted_count_matched': table(plant, 'unit'), 'planted_full_sides': table(pf, 'unit'),
           'separation': {'statistic': 'AUC = P(ceiling value > planted value), ties 0.5; interval: ceilings over neurons, planted over pairs, 2,000 draws, seed 0',
                          's20_count_matched': auc_boot(ceil, plant, 's20'), 's20_full_sides': auc_boot(ceil, pf, 's20'),
                          's_max_count_matched': auc_boot(ceil, plant, 's_max'), 'T_gradient': tsep['gradient'], 'T_direct': tsep['direct']},
           'rows': {'real': real, 'ceiling': ceil, 'planted': plant}}
    for k in ('s20', 's_max'):
        r, c, p = out['real'][k]['all']['median'], out['ceiling'][k]['all']['median'], out['planted_count_matched'][k]['all']['median']
        out['separation'][f'position_real_{k}'] = (r - p) / (c - p) if c != p else None
    pathlib.Path(out_path).write_text(json.dumps(out, indent=1))
    for k in ('real', 'real_document_disjoint', 'real_shares_document', 'real_live_direct', 'ceiling', 'planted_count_matched', 'planted_full_sides'):
        for s in ('s20', 's_max'):
            print(k, s, {t: (round(v['median'], 3), round(v['lo'], 3), round(v['hi'], 3), v['n']) for t, v in out[k][s].items() if v})
        print(k, 'median m_max', out[k]['median_m_max'], 'sizes', out[k]['median_sizes'])
    print(json.dumps(out['separation'], indent=1))
    print(out['n'])


if __name__ == '__main__':
    main()
