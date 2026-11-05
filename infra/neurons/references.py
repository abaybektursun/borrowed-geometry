"""References: what a real reading is compared against. Two-neuron pairs (the two-neuron reference), split-cluster halves (the split-cluster
reference) and the room between them, permutation nulls and shuffled births.

Replaces (logic moved here, behaviour unchanged): unite_route.planted_unit, unite_analysis (planted_median, delta, room_margin), verdict2.planted_ref
(the weighted two-neuron null), verdict_birthobject (e1_null, e4_null: shuffled births and a random pair per case), verdict_sameweights (the
side-2 sets permuted across splits), driver_partition (random partitions with fixed sizes, labels permuted per pole), and the derangement of
neuron_rw_core.

Two-neuron reference: a unit with two terms, one neuron's output plus lam times an unrelated neuron's, read as a pole with two clusters. Its null:
per tercile the load-weighted median over pairs of I; point = sum over terciles of w_ter x that median; draws resample pairs within tercile (one
generator, one [n_boot, n_t] index matrix per tercile in order 0, 1, 2); p95 over every (pair, load) with weight w_ter / n_t x w_load.
Split-cluster reference: one cluster split into two halves sharing no document, read as two clusters. Room = median ceiling I - the null's p95.
Fail loud: no try/except, no fallback; asserts carry their reason.
"""
from __future__ import annotations

import collections

import numpy as np

from infra.neurons import rules as R


def two_neuron_unit(rec: dict) -> dict:
    """{"unit", "layer", "a", "b", "lam"} -> a unit of two terms (capture.direct_A and write.readout read it like a pole)."""
    return {"unit": rec["unit"], "layer": rec["layer"], "terms": [{"n": rec["a"], "sign": 1.0, "w": 1.0}, {"n": rec["b"], "sign": 1.0, "w": float(rec["lam"])}]}


def two_neuron_null(pairs: dict, w_load: dict, w_ter: dict, key: str, n_boot: int = R.N_BOOT, seed: int = R.SEED) -> dict:
    """pairs {unit: {"tercile", key: {load: I}}}: the weighted two-neuron null (point, 95% interval, weighted p95)."""
    steps = sorted(w_load)
    wl = np.array([w_load[s] for s in steps], float)
    rng = np.random.default_rng(seed)
    point, draws, allv, allw, n_nonfinite = 0.0, np.zeros(n_boot), [], [], 0
    for t in (0, 1, 2):
        if w_ter[t] == 0:
            continue
        P = sorted(u for u, p in pairs.items() if p["tercile"] == t)
        assert P, f"no two-neuron pair in tercile {t}, which holds real cases"
        Vt = np.array([[pairs[u][key][s] for s in steps] for u in P], float)
        Wt = np.broadcast_to(wl, Vt.shape)
        ok = np.isfinite(Vt)
        n_nonfinite += int((~ok).sum())
        point += w_ter[t] * R.wq(Vt[ok], Wt[ok], 0.5)
        idx = rng.integers(0, len(P), (n_boot, len(P)))
        for b in range(n_boot):
            Vb, Wb = Vt[idx[b]], Wt[idx[b]]
            draws[b] += w_ter[t] * R.wq(Vb[np.isfinite(Vb)], Wb[np.isfinite(Vb)], 0.5)
        allv.append(Vt[ok])
        allw.append(w_ter[t] / len(P) * Wt[ok])
    lo, hi = R.interval(draws)
    return {"key": key, "value": point, "lo": lo, "hi": hi, "p95": R.wq(np.concatenate(allv), np.concatenate(allw), 0.95), "n_nonfinite": n_nonfinite,
            "n_boot": n_boot, "seed": seed}


def tercile_median_null(by_ter: dict, weights: dict, n_boot: int = R.N_BOOT, seed: int = R.SEED) -> tuple:
    """Tercile medians weighted by the real cases' counts; draws resample within each tercile (one [n_boot, n] matrix per tercile, sorted order)."""
    rng = np.random.default_rng(seed)
    point, draws = 0.0, np.zeros(n_boot)
    for t, w in sorted(weights.items()):
        if w > 0:
            v = np.asarray(by_ter[t], float)
            assert v.size, f"no pair in tercile {t}, which holds real cases"
            point += w * float(np.median(v))
            draws += w * np.median(v[rng.integers(0, v.size, (n_boot, v.size))], axis=1)
    return point, draws


def room(ceilings, null_values) -> float:
    """Median split-cluster I minus the null's 95th percentile (plain percentile over the null's values)."""
    return float(np.median(ceilings) - np.percentile(null_values, 95))


def room_margin(ceil_by_neuron: dict, null_values, n_boot: int = R.N_BOOT, seed: int = R.SEED) -> float:
    """2 x the bootstrap SD of the room: neurons resampled for the halves, pairs for the null, one generator."""
    keys, v = sorted(ceil_by_neuron), np.asarray(null_values, float)
    rng = np.random.default_rng(seed)
    d = np.empty(n_boot)
    for b in range(n_boot):
        c = np.concatenate([ceil_by_neuron[keys[i]] for i in rng.integers(0, len(keys), len(keys))])
        d[b] = room(c, rng.choice(v, v.size))
    return float(2 * d.std(ddof=1))


def permutation_null(stat, labels, n_draw: int, seed: int = 0) -> np.ndarray:
    """stat(permuted labels) over n_draw permutations from one default_rng(seed) (labels permuted with rng.permutation)."""
    rng, lab = np.random.default_rng(seed), np.asarray(labels)
    return np.array([stat(rng.permutation(lab)) for _ in range(n_draw)])


def shuffled_births(t_break, t_birth, n_draw: int, seed: int = 0, within: int = 1) -> np.ndarray:
    """Share of cases whose break lies within `within` checkpoints of the birth, with the births permuted among the cases, per draw."""
    br, tb = np.asarray(t_break), np.asarray(t_birth)
    rng = np.random.default_rng(seed)
    return np.array([np.mean(np.abs(br - rng.permutation(tb)) <= within) for _ in range(n_draw)])


def random_pick_mode(choices: list, n_draw: int, seed: int = 0) -> np.ndarray:
    """Per draw one random element of each case's list; the share held by the most common pick."""
    rng = np.random.default_rng(seed)
    out = np.empty(n_draw)
    for b in range(n_draw):
        picks = [c[rng.integers(len(c))] for c in choices]
        out[b] = collections.Counter(picks).most_common(1)[0][1] / len(choices)
    return out


def derangement(n: int, seed: int) -> np.ndarray:
    """A permutation with no fixed point: default_rng(seed) permutations until one has none."""
    rng = np.random.default_rng(seed)
    while True:
        p = rng.permutation(n)
        if not (p == np.arange(n)).any():
            return p


def ari(a, b) -> float:
    """Adjusted Rand index of two labelings from the pair confusion matrix in integer counts (sklearn's definition); 1 on full agreement."""
    _, ia = np.unique(np.asarray(a), return_inverse=True)
    _, ib = np.unique(np.asarray(b), return_inverse=True)
    ia, ib = ia.ravel().astype(np.int64), ib.ravel().astype(np.int64)
    ka, kb = int(ia.max()) + 1, int(ib.max()) + 1
    c = np.bincount(ia * kb + ib, minlength=ka * kb).reshape(ka, kb).astype(np.int64)
    n, ss = c.sum(), (c ** 2).sum()
    fp, fn = (c.sum(0) ** 2).sum() - ss, (c.sum(1) ** 2).sum() - ss
    tp, tn = ss - n, n ** 2 - fp - fn - ss
    return 1.0 if fn == 0 and fp == 0 else float(2.0 * (tp * tn - fn * fp) / ((tp + fn) * (fn + tn) + (tp + fp) * (fp + tn)))


def cosine_distance(X) -> np.ndarray:
    Xn = X / np.linalg.norm(X, axis=1)[:, None]
    D = np.clip(1.0 - Xn @ Xn.T, 0.0, 2.0)
    D = 0.5 * (D + D.T)
    np.fill_diagonal(D, 0.0)
    return D


def average_cut(X, k: int) -> np.ndarray:
    """Average-linkage clustering of the rows on cosine distance cut at k clusters (scipy linkage and cut_tree): a partition of the contexts by
    their attribution rows, the reference a driver partition is compared with."""
    from scipy.cluster.hierarchy import cut_tree, linkage
    from scipy.spatial.distance import squareform
    lab = cut_tree(linkage(squareform(cosine_distance(X), checks=False), method="average"), n_clusters=k).ravel().astype(np.int64)
    assert len(np.unique(lab)) == k, (k, np.unique(lab))
    return lab


def selfcheck() -> dict:
    rng, out = np.random.default_rng(0), {}
    pairs = {f"u{i}": {"tercile": i % 3, "I": {"t1": float(rng.uniform(0, 0.1)), "t2": float(rng.uniform(0, 0.1))}} for i in range(12)}
    n = two_neuron_null(pairs, {"t1": 3, "t2": 1}, {0: 1 / 3, 1: 1 / 3, 2: 1 / 3}, "I")
    assert 0 <= n["lo"] <= n["value"] <= n["hi"] <= 0.1 and 0 < n["p95"] <= 0.1, n
    big = {u: {**p, "I": {k: v + 1 for k, v in p["I"].items()}} for u, p in pairs.items()}
    assert abs(two_neuron_null(big, {"t1": 3, "t2": 1}, {0: 1 / 3, 1: 1 / 3, 2: 1 / 3}, "I")["value"] - n["value"] - 1) < 1e-12
    out["two_neuron"] = f"null {R.fmt(n)}, p95 {n['p95']:.3f}; a shift of every pair by 1 moves the point by 1"
    ceil = {f"n{i}": np.array([0.4 + 0.1 * rng.normal()]) for i in range(20)}
    vals = [v for p in pairs.values() for v in p["I"].values()]
    rm = room(np.concatenate(list(ceil.values())), vals)
    assert rm > 0.2 and room_margin(ceil, vals) > 0
    assert room(np.full(5, 0.05), vals) < 0.2
    out["room"] = f"halves at 0.4 over a null under 0.1: room {rm:.2f}; halves inside the null leave no room"
    tb = np.arange(30) % 10
    sh = shuffled_births(tb, tb, 500)
    assert np.mean(np.abs(tb - tb) <= 1) == 1.0 and np.percentile(sh, 95) < 0.6
    pn = permutation_null(lambda l: float(np.mean(l[:10] == 1)), np.r_[np.ones(10), np.zeros(20)], 500)
    assert pn.mean() < 0.6 and derangement(7, 0).tolist() != list(range(7)) and not (derangement(7, 0) == np.arange(7)).any()
    assert random_pick_mode([[1, 2], [1, 3], [1, 4]], 200).max() <= 1.0
    lab = np.r_[np.zeros(10, int), np.ones(10, int)]
    assert ari(lab, lab) == 1.0 and ari(lab, 1 - lab) == 1.0 and abs(np.mean(permutation_null(lambda l: ari(l, lab), lab, 300))) < 0.05
    X = np.r_[rng.normal(0, 0.1, (10, 4)) + [5, 0, 0, 0], rng.normal(0, 0.1, (10, 4)) + [0, 5, 0, 0]]
    assert ari(average_cut(X, 2), lab) == 1.0
    out["nulls"] = "matched births sit far above the shuffled-birth null; permuted labels lose the planted structure; ARI 1 on a planted split, 0 on permutations"
    return out
