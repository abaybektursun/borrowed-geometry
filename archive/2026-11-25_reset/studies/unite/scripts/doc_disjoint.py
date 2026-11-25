"""Document-disjoint secondary for UNITE J4 (PREREG.md §14, exploratory, after unblinding). NumPy only, no study code imported.

    python3 -I studies/unite/scripts/doc_disjoint.py <j4c_items.json> studies/unite/results/j4/doc_disjoint.json

Recomputes T for the 841 primary jobs from the banked Grams, splits them by whether J and O* share a corpus document,
and reads §6.3 and §13 on each part: n, live, median T (bootstrap over neurons, 10,000 draws, seed 0), f, f_c, p,
planted median weighted by the part's tercile job counts, overlap, position between planted and ceiling.
"""
import json
import pathlib
import sys

import numpy as np

HOME = pathlib.Path('/Users/abaybektursun/projects')
U = HOME / 'interp_research-unite/studies/unite'
R = U / 'results'
CORPUS = HOME / 'interp_research-neurons-harvest/bank/neurons/w1/q4b/1/out/corpus/corpus/tok/olmo3'
S_DIR = HOME / 'interp_research-neurons-explain/bank/w4/o7_s_v2/explain'
N_BOOT = 10_000


def tercile(L):
    return int(L >= 11) + int(L >= 22)


def T_of(M, J, O):
    a = M[np.ix_(J, J)]
    b = M[np.ix_(O, O)]
    wj = (a.sum() - np.trace(a)) / (len(J) * (len(J) - 1))
    wo = (b.sum() - np.trace(b)) / (len(O) * (len(O) - 1))
    x = M[np.ix_(J, O)].mean()
    return (x / np.sqrt(wj * wo) if wj > 0 and wo > 0 else np.nan), x, wj, wo


def boot(groups, stat, seed=0):
    keys = sorted(groups)
    rng = np.random.default_rng(seed)
    point = stat([r for k in keys for r in groups[k]])
    d = np.array([stat([r for i in rng.integers(0, len(keys), len(keys)) for r in groups[keys[i]]]) for _ in range(N_BOOT)])
    ok = d[np.isfinite(d)]
    return {'point': float(point), 'lo': float(np.percentile(ok, 2.5)), 'hi': float(np.percentile(ok, 97.5)), 'n_neurons': len(keys), 'n_nonfinite_draws': int(N_BOOT - ok.size)}


def by_neuron(rows):
    g = {}
    for r in rows:
        g.setdefault(r['neuron'], []).append(r)
    return g


def read(sel, ceils, band, planted):
    """§6.3 and §13 on one subset of jobs, against the full primary ceiling set."""
    live = [r for r in sel if r['live']]
    cl = [r for r in ceils if r['live']]
    inb = lambda r: band[r['ter']][0] <= r['T'] <= band[r['ter']][1]
    fsh = lambda rs: float(np.mean([inb(r) for r in rs if r['live']])) if any(r['live'] for r in rs) else np.nan
    med = boot(by_neuron(live), lambda rs: float(np.median([r['T'] for r in rs])))
    tagged = {}
    for r in sel:
        tagged.setdefault(r['neuron'], []).append(('job', r))
    for r in ceils:
        tagged.setdefault(r['neuron'], []).append(('ceil', r))

    def p_stat(xs):
        f, fc = fsh([r for k, r in xs if k == 'job']), fsh([r for k, r in xs if k == 'ceil'])
        return (f - fc) / (1 - fc) if fc < 1 else np.nan
    p = boot(tagged, p_stat)
    f, fc = fsh(sel), fsh(ceils)
    # §13: planted tercile medians weighted by this subset's job counts (cancelled included), bootstrap over pairs within tercile
    w = {t: sum(r['ter'] == t for r in sel) / len(sel) for t in (0, 1, 2)}
    rng = np.random.default_rng(0)
    pp, draws = 0.0, np.zeros(N_BOOT)
    for t in (0, 1, 2):
        if w[t] > 0:
            v = planted[t]
            pp += w[t] * float(np.median(v))
            draws += w[t] * np.median(v[rng.integers(0, v.size, (N_BOOT, v.size))], axis=1)
    plo, phi = float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))
    overlap = bool(med['lo'] <= phi and plo <= med['hi'])
    side = 'overlap' if overlap else ('real T higher' if med['lo'] > phi else 'real T lower')
    med_c = float(np.median([r['T'] for r in cl]))
    jb, cb = by_neuron(live), by_neuron(cl)
    keys = sorted(set(jb) | set(cb))
    rng = np.random.default_rng(0)
    ratio = np.full(N_BOOT, np.nan)
    for b in range(N_BOOT):
        pick = [keys[i] for i in rng.integers(0, len(keys), len(keys))]
        j = [r['T'] for k in pick for r in jb.get(k, [])]
        c = [r['T'] for k in pick for r in cb.get(k, [])]
        if j and c:
            ratio[b] = (np.median(j) - draws[b]) / (np.median(c) - draws[b])
    ok = ratio[np.isfinite(ratio)]
    rule = 'holds' if p['lo'] > 0.20 else 'refuted' if p['hi'] < 0.10 else 'mixed'
    return {'n_jobs': len(sel), 'n_live': len(live), 'n_cancelled': len(sel) - len(live), 'n_neurons': len(by_neuron(sel)),
            'median_T': med, 'median_X': float(np.median([r['X'] for r in live])), 'median_WJ': float(np.median([r['WJ'] for r in live])), 'median_WO': float(np.median([r['WO'] for r in live])),
            'f': f, 'f_c': fc, 'n_ceilings': len(ceils), 'n_ceilings_live': len(cl), 'p': p, 'no_shared_input_rule': rule,
            'planted_median': {'point': pp, 'lo': plo, 'hi': phi, 'weights': {str(t): w[t] for t in w}, 'tercile_medians': {str(t): float(np.median(planted[t])) for t in planted}, 'n_pairs': {str(t): int(planted[t].size) for t in planted}},
            'overlap_with_planted': overlap, 'side': side,
            'H_grown_section13_reading': 'refuted: intervals overlap' if overlap else ('not refuted: no overlap, real T higher' if side == 'real T higher' else 'own outcome: no overlap, real T lower'),
            'median_ceiling': med_c,
            'position_between_planted_and_ceiling': {'point': (med['point'] - pp) / (med_c - pp), 'lo': float(np.percentile(ok, 2.5)), 'hi': float(np.percentile(ok, 97.5)), 'n_nonfinite_draws': int(N_BOOT - ok.size)},
            'tercile_jobs': {str(t): sum(r['ter'] == t for r in sel) for t in (0, 1, 2)}, 'tercile_live': {str(t): sum(r['ter'] == t for r in live) for t in (0, 1, 2)}}


def main():
    items_path, out_path = sys.argv[1], sys.argv[2]
    items = json.load(open(items_path))
    fz = json.load(open(U / 'PREREG_FREEZE2.json'))
    offsets = np.load(CORPUS / 'doc_offsets.npy')
    s_tok = np.load(S_DIR / 'positions.npz')['tok']
    s_poles = json.load(open(S_DIR / 'positions_poles.json'))
    pt = {p: s_tok[i] for i, p in enumerate(s_poles)}
    step = {int(p.name[1:]): p for p in R.glob('j4[abc]/1/t[0-9][0-9]')}
    prim = [j for j in items['jobs'] if j['primary']]
    assert len(prim) == 841, len(prim)

    # documents: J against O*
    doc = {}
    for j in prim:
        o = next(o for o in j['older'] if o['c'] == j['o_star'])
        tj, to = pt[j['pole']][j['ranks']], pt[j['pole']][o['ranks']]
        assert (tj >= 0).all() and (to >= 0).all()
        dj, do = np.searchsorted(offsets, tj, 'right'), np.searchsorted(offsets, to, 'right')
        sh = set(dj.tolist()) & set(do.tolist())
        doc[j['job']] = {'shares_document': bool(sh), 'n_shared_documents': len(sh), 'share_J_contexts_in_shared_document': float(np.isin(dj, list(sh)).mean()) if sh else 0.0}
    n_shared = sum(d['shares_document'] for d in doc.values())

    out = {'script': 'studies/unite/scripts/doc_disjoint.py', 'items': items_path, 'items_sha256': '96d8a72a4fef2a5a425f3a13e09c96a98b5d3d2efeea0b6ac7ef70676eea9a62',
           'definition': 'document of a corpus position = np.searchsorted(doc_offsets, pos, "right"); a job shares a document when any J context and any O* context fall in the same document',
           'ceilings': 'the full primary ceiling set (one per pole, birth checkpoint and older job), already token- and document-disjoint, so f_c and the median ceiling are those of the frozen primary read',
           'n_primary': len(prim), 'n_share_document': n_shared, 'n_document_disjoint': len(prim) - n_shared,
           'mean_share_J_contexts_in_shared_document': float(np.mean([d['share_J_contexts_in_shared_document'] for d in doc.values()])), 'readouts': {}}

    for name, sub, w_noise, band, pilot in (('gradient', 'grams_grad', fz['W_noise'], fz['band_edges'], R / 'j1g/pilot_grad.json'),
                                            ('direct', 'grams', fz['secondary_direct']['W_noise'], fz['secondary_direct']['band_edges'], R / 'j1/pilot.json')):
        band = {int(k): v for k, v in band.items()}
        vrows = {r['job']: r for r in json.load(open(R / f'j4/verdict_{name}.json'))['job_rows']}
        planted = {t: [] for t in (0, 1, 2)}
        for r in json.load(open(pilot))['planted_rows']:
            if np.isfinite(r['T_count_matched']):
                planted[tercile(r['layer'])].append(r['T_count_matched'])
        planted = {t: np.array(v) for t, v in planted.items()}
        jobs, ceils, seen, dT, dflag = [], [], set(), 0.0, 0
        for j in prim:
            z = np.load(step[j['birth']] / sub / f"{j['pole']}.npz")
            M, idx = z['M'].astype(np.float64), {int(r): i for i, r in enumerate(z['ranks'])}
            o = next(o for o in j['older'] if o['c'] == j['o_star'])
            t, x, wj, wo = T_of(M, [idx[r] for r in j['ranks']], [idx[r] for r in o['ranks']])
            L = int(j['pole'][1:3])
            live = bool(wj > w_noise and wo > w_noise and np.isfinite(t))
            v = vrows[j['job']]
            dflag += int(v['cancelled'] == live)
            if np.isfinite(t):
                dT = max(dT, abs(t - v['T']))
            jobs.append({'job': j['job'], 'neuron': j['pole'][:-1], 'ter': tercile(L), 'T': float(t), 'X': float(x), 'WJ': float(wj), 'WO': float(wo), 'live': live, **doc[j['job']]})
            c = j['ceiling']
            if c and (j['pole'], j['birth'], c['c']) not in seen:
                seen.add((j['pole'], j['birth'], c['c']))
                tc, xc, a, b = T_of(M, [idx[r] for r in c['sides'][0]], [idx[r] for r in c['sides'][1]])
                ceils.append({'neuron': j['pole'][:-1], 'ter': tercile(L), 'T': float(tc), 'live': bool(a > w_noise and b > w_noise and np.isfinite(tc))})
        assert dflag == 0, f'{name}: {dflag} cancel flags differ from the verdict'
        disj = [r for r in jobs if not r['shares_document']]
        shr = [r for r in jobs if r['shares_document']]
        out['readouts'][name] = {'W_noise': w_noise, 'band_edges': {str(k): v for k, v in band.items()}, 'planted_source': str(pilot.relative_to(U)),
                                 'check_vs_verdict': {'max_abs_T_difference': dT, 'cancel_flags_differing': dflag},
                                 'all_primary': read(jobs, ceils, band, planted), 'document_disjoint': read(disj, ceils, band, planted), 'shares_document': read(shr, ceils, band, planted)}
        for k in ('all_primary', 'document_disjoint', 'shares_document'):
            a = out['readouts'][name][k]
            print(name, k, 'n', a['n_jobs'], 'live', a['n_live'], 'T %.4f [%.4f, %.4f]' % (a['median_T']['point'], a['median_T']['lo'], a['median_T']['hi']),
                  'planted %.4f [%.4f, %.4f]' % (a['planted_median']['point'], a['planted_median']['lo'], a['planted_median']['hi']), a['side'],
                  'f %.3f f_c %.3f p %.3f [%.3f, %.3f]' % (a['f'], a['f_c'], a['p']['point'], a['p']['lo'], a['p']['hi']),
                  'pos %.3f [%.3f, %.3f]' % (a['position_between_planted_and_ceiling']['point'], a['position_between_planted_and_ceiling']['lo'], a['position_between_planted_and_ceiling']['hi']), 'ceil %.4f' % a['median_ceiling'])
        print(name, 'check', out['readouts'][name]['check_vs_verdict'])
    print('share a document', n_shared, 'of', len(prim))
    pathlib.Path(out_path).write_text(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
