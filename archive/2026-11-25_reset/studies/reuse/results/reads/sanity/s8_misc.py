"""Sanity check 8: (a) sign-corrected always-on share of B_15 (SPEC5 background_1m.npz); (b) B_t members that enter the unexcluded
primary sets per load (results/primary/1) and their ratio to their own layer's median |abar|; (c) ALWAYSON: loop set in the
top 1% by |abar| and by mean|a|, |abar|/mean|a|, and the index ordering of each block's top 1%. Read-only."""
import json, glob, collections, numpy as np, pathlib
R = pathlib.Path('/Users/abaybektursun/projects/interp_research-clean-neurons/studies')
# (a)
z = np.load(R/'reuse/results/dating/1/t15/background_1m.npz'); ab, sp, ma = z['abar_1m'], z['share_pos'], z['mabs_1m']
m = np.array(json.load(open(R/'reuse/results/dating/1/t15/high_background.json'))['members']); L, K = m[:, 0].astype(int), m[:, 1].astype(int)
same = np.where(ab > 0, sp, 1 - sp)
print(f'(a) B_15 members: positive on a median {np.median(sp[L, K]):.3f} of positions (the reported, sign-blind number); carry the sign of their '
      f'mean on {np.median(same[L, K]):.3f} (all neurons {np.median(same):.3f}); |abar|/mean|a| {np.median(np.abs(ab[L, K]) / ma[L, K]):.2f} (all {np.median(np.abs(ab) / np.maximum(ma, 1e-12)):.2f})')
# (b)
for t in ['t06', 't08', 't10', 't12', 't13', 't15']:
    B = {(int(l), int(k)) for l, k, v in json.load(open(R/f'reuse/results/birth/1/{t}/high_background.json'))['members']}
    a = np.abs(np.load(R/f'reuse/results/birth/1/{t}/abar.npz')['abar'].astype(np.float64)); med = np.median(a, axis=1)
    c = collections.Counter(); lay = collections.Counter()
    for f in glob.glob(str(R/f'reuse/results/primary/1/{t}/falls/*.npz')):
        if 'ceiling' in f: continue
        zz = np.load(f)
        for i, arm in enumerate(zz['arm']):
            if not (str(arm).startswith('own') or str(arm).startswith('cross')): continue
            for l, k in zip(zz['set_layer'][i][:50], zz['set_neuron'][i][:50]):
                if (int(l), int(k)) in B: c[(int(l), int(k))] += 1; lay[int(l) < 26] += 1
    rel = np.array([a[l, k] / med[l] for (l, k), n in c.items() for _ in range(n)])
    print(f'(b) {t}: own/cross member slots {sum(c.values())}, distinct members {len(c)} of 3412, slots in layers < 26: {lay[True]}, '
          f'|abar|/layer median of slots: median {np.median(rel):.0f}' if len(rel) else f'(b) {t}: none')
# (c)
z = np.load(R/'reproductions/alwayson/results/1/abar.npz'); A = np.abs(z['abar'].astype(float)); Mb = z['mabs'].astype(float)
man = json.load(open(R/'reproductions/alwayson/sources/frozen_weights_manifest.json'))
for b in (15, 19):
    Ls = np.array(man[str(b)]['selected_neurons']); t1 = np.argsort(-A[b])[:36]; t1m = np.argsort(-Mb[b])[:36]
    print(f'(c) block {b}: loop in top1% |abar| {len(set(Ls) & set(t1))}, by mean|a| {len(set(Ls) & set(t1m))}; |abar|/mean|a| top-1% {np.median(A[b, t1] / Mb[b, t1]):.2f}, '
          f'loop {np.median(A[b, Ls] / Mb[b, Ls]):.2f}, block {np.median(A[b] / Mb[b]):.2f}; cut/median: |abar| {np.sort(A[b])[-36] / np.median(A[b]):.1f}, mean|a| {np.sort(Mb[b])[-36] / np.median(Mb[b]):.1f}')
fr = [np.mean(np.argsort(-A[b])[:36] < 358) for b in range(24)]
print(f'(c) share of each block\'s top 1% by |abar| with index in the first 10% of indices: median over 24 blocks {np.median(fr):.2f}, min {np.min(fr):.2f}')
