"""Sanity check 6: which B_t members sit in the unexcluded two-neuron null's sets at T_15 (results/sniper/2/t15, the T_15 null of
SPEC/SPEC2) per planted layer, against the birth bank's T_15 B_t. Read-only."""
import json, glob, collections, numpy as np, pathlib
R = pathlib.Path('/Users/abaybektursun/projects/interp_research-clean-neurons/studies/reuse/results')
hb = json.load(open(R/'birth/1/t15/high_background.json'))
B = {(int(l), int(k)): v for l, k, v in hb['members']}
abar = np.abs(np.load(R/'birth/1/t15/abar.npz')['abar'].astype(np.float64)); med_l = np.median(abar, axis=1)
for lay in ('05', '15', '26'):
    cnt = collections.Counter(); nsets = 0; per = []
    for f in sorted(glob.glob(str(R/f'sniper/2/t15/falls/PL{lay}_*__planted.npz'))):
        z = np.load(f)
        for i, arm in enumerate(z['arm']):
            if not (str(arm).startswith('own') or str(arm).startswith('cross')):
                continue
            S = [(int(l), int(k)) for l, k in zip(z['set_layer'][i], z['set_neuron'][i]) if l >= 0][:50]
            nsets += 1; hit = [s for s in S if s in B]; per.append(len(hit)); cnt.update(hit)
    top = [(f'L{l}N{k}', n, round(abs(B[(l, k)]) / med_l[l])) for (l, k), n in cnt.most_common(6)]
    print(f'planted layer {lay}: {nsets} own/cross sets; B_t members per set median {np.median(per):.0f}, mean {np.mean(per):.2f}; '
          f'distinct members used {len(cnt)}; most frequent (neuron, sets containing it, |abar| / layer median): {top}')
