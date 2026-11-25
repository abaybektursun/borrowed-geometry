"""Sanity check 3: what the high-background set B_t is, layer by layer. From abar.npz and high_background.json of the birth bank."""
import json, numpy as np, pathlib
R = pathlib.Path('/Users/abaybektursun/projects/interp_research-clean-neurons/studies/reuse')
items = json.load(open(R/'inputs/birth_items.json'))
for t in ['t05', 't08', 't10', 't12', 't15']:
    d = R/f'results/birth/1/{t}'
    a = np.abs(np.load(d/'abar.npz')['abar'].astype(np.float64)); h = json.load(open(d/'high_background.json'))
    pl = np.array(h['per_layer'])
    med_l = np.median(a, axis=1)
    print(f"\n{t}: cut {h['cut']:.4g}, global median {np.median(a):.4g}, ratio {h['cut']/np.median(a):.0f}")
    print('  members per layer 20..30:', pl[20:].tolist(), ' layers 0..19 total:', int(pl[:20].sum()))
    print('  per-layer median |abar|, layers 0,5,10,15,20,25,28,29,30:', [f'{med_l[l]:.3g}' for l in (0, 5, 10, 15, 20, 25, 28, 29, 30)])
    # within-layer outliers: members whose |abar| exceeds 10x their own layer's median
    m = np.array(h['members'])
    rel = np.abs(m[:, 2]) / med_l[m[:, 0].astype(int)]
    print(f'  members with |abar| > 10x their layer median: {int(np.sum(rel > 10))} of {len(m)}; >30x: {int(np.sum(rel > 30))}')
    # what a per-layer 1% rule would pick in layer 30 vs the global rule
    k = int(round(0.01 * a.shape[1]))
    print(f'  layer 30: global rule takes {pl[30]} ({pl[30]/a.shape[1]:.1%} of the layer); a per-layer top-1% rule would take {k}')
    # positive vs negative abar among members
    print(f'  members with abar > 0: {int(np.sum(m[:, 2] > 0))} of {len(m)}')
# poles whose upstream pool (layers < L) contains any member at their birth load / at T_15
lay = np.array([x['layer'] for x in items['primary'] + items['fresh']])
h15 = np.array(json.load(open(R/'results/birth/1/t15/high_background.json'))['per_layer'])
cum = np.concatenate([[0], np.cumsum(h15)])
up = cum[lay]   # members in layers 0..L-1
print('\ncases by upstream members at T_15: 0 ->', int(np.sum(up == 0)), '; 1-10 ->', int(np.sum((up > 0) & (up <= 10))), '; >100 ->', int(np.sum(up > 100)), 'of', len(lay))
print('case layers: min', lay.min(), 'max', lay.max(), '; terciles by layer cut points:', np.percentile(lay, [33, 67]))
