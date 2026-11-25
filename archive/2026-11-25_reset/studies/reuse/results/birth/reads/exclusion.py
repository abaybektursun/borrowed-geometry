"""Rebuild B_t from abar.npz at each load (top round(1%) of |abar| over the first 31 rows); scan every set of every falls npz and every D of every prebirth npz."""
import json, pathlib
import numpy as np
RUN = pathlib.Path('/Users/abaybektursun/projects/interp_research-clean-neurons/studies/reuse/results/birth/1')
tot = {'sets': 0, 'members': 0, 'in_B': 0, 'flags_true': 0, 'files': 0}
rows = {}
for d in sorted(p for p in RUN.iterdir() if p.is_dir() and p.name.startswith('t')):
    ab = np.load(d / 'abar.npz')['abar']
    x = np.abs(ab[:31].astype(np.float64))
    k = int(round(0.01 * x.size))
    flat = x.ravel()
    idx = np.argpartition(-flat, k - 1)[:k]
    cut = flat[idx].min()
    mask = np.zeros(flat.size, bool); mask[idx] = True; mask = mask.reshape(x.shape)
    ties = int((flat == cut).sum())
    hb = json.load(open(d / 'high_background.json'))
    theirs = {(int(l), int(n)) for l, n, _ in hb['members']}
    mine = {(int(i // x.shape[1]), int(i % x.shape[1])) for i in idx}
    s = {'sets': 0, 'members': 0, 'in_B': 0, 'flags_true': 0, 'files': 0, 'empty_sets': 0}
    for p in sorted((d / 'falls').glob('*.npz')):
        z = np.load(p); s['files'] += 1
        for i in range(z['set_layer'].shape[0]):
            L, N = z['set_layer'][i], z['set_neuron'][i]
            keep = L >= 0
            if not keep.any(): s['empty_sets'] += 1; continue
            s['sets'] += 1; s['members'] += int(keep.sum())
            s['in_B'] += int(mask[L[keep].astype(int), N[keep].astype(int)].sum())
            s['flags_true'] += int(z['set_in_B'][i].sum())
    if (d / 'prebirth').exists():
        for p in sorted((d / 'prebirth').glob('*.npz')):
            z = np.load(p); s['files'] += 1
            L, N = z['D_layer'].astype(int), z['D_neuron'].astype(int)
            s['sets'] += 1; s['members'] += len(L); s['in_B'] += int(mask[L, N].sum()); s['flags_true'] += int(z['D_in_B'].sum())
    per_layer = np.bincount(np.array([l for l, _ in mine]), minlength=31)
    rows[d.name] = {**s, 'k': k, 'cut': float(cut), 'cut_file': hb['cut'], 'count_file': hb['count'], 'members_equal': mine == theirs, 'ties_at_cut': ties,
                    'median_abs_abar': float(np.median(x)), 'cut_over_median': float(cut / np.median(x)), 'layer30': int(per_layer[30]), 'layer29': int(per_layer[29]),
                    'layers0_18_max': int(per_layer[:19].max()), 'layers0_18_sum': int(per_layer[:19].sum())}
    for kk in tot: tot[kk] += s[kk]
print(json.dumps(rows, indent=1)); print('TOTAL', tot)
