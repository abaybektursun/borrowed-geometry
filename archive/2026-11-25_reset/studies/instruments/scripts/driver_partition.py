"""INSTRUMENTS E3 driver partition (studies/instruments/SPEC_instruments.md §5.1, §5.2; amendments 16, 17 and 24). Offline, 0 GPU, 0 API.

    uv run --no-project --with numpy --with scipy --with scikit-learn python studies/instruments/scripts/driver_partition.py \
        [--items studies/instruments/inputs/e3_items.json] [--bank <the job's out dir: e3/<pole>.npz, samples/e3.jsonl>] [--out studies/instruments/results/e3]
    ... driver_partition.py --selfcheck      # the ARI and AMI tests only

Per pole (a pole whose C has fewer than 2 clusters is listed and excluded: there is no split to agree with):
  V   rows of A restricted to U with SPEC4's B_t columns removed (amendment 16; `masked`), and with every column of U (`unmasked`), each row divided by
      its L2 norm (sign kept); cosine distance; average-linkage agglomerative clustering (scipy linkage on the condensed distance, cut_tree) with
      k_V = the number of clusters of C (echo clusters and clusters under 2 contexts kept as they are). Also k by the largest silhouette (cosine,
      silhouette() below: sklearn's silhouette_score on the precomputed distance, selfcheck asserts equality) over k = 2..8.
  K   the contexts grouped by the exact marked-token string.
  ARI and AMI (ari(), ami() below: sklearn's definitions, AMI with the arithmetic mean, natural log; selfcheck() asserts known values and equality
      with sklearn on 600 random pairs). Agreements: (V, C), (K, C), D = ARI(V, C) - ARI(K, C) and the same with AMI.
  null   2,000 random partitions with V's cluster sizes (V's labels permuted, numpy default_rng(0) per pole); ARI and AMI of each with C; the pole's
      95th percentile, median and mean. Sanity: ARI(V, V), AMI(V, V), and the median and mean ARI and AMI of V with the same 2,000 random partitions
      (the mean is 0 by construction of an adjusted index; the median is not: about -0.06 for a V with one large cluster and singletons);
      ARI and AMI of V with V in reversed rank order (the sanity gate's failing input).
  ceiling   ARI and AMI(C sample 0, C sample 1); its null (C1's labels permuted, default_rng(0), 2,000 draws) 95th percentile; the first draw's ARI
      and AMI as the ceiling gate's failing input.
  held-out   10 of 50 contexts held out (default_rng(0).choice(50, 10), one split, the same ranks for every pole); V refit on the 40 (same rule, k =
      the number of clusters of C); each held-out context goes to the nearest centroid (cosine; centroid the mean of the cluster's normalized rows)
      and takes that cluster's majority C label among the 40; token predictor: the majority C label of the 40 with the same marked token, the majority
      C label of the 40 if the token is unseen; majority baseline: the majority C label of the 40. Ties go to the smallest C index. Accuracy over 10.
  silhouette null (amendment 24)   200 permutations of the variant's driver matrix, each column shuffled independently across the 50 contexts
      (numpy default_rng(0).permuted(X, axis=0) per pole); for each, the best silhouette over k = 2..8 by the same rule; the pole's 95th percentile.
  detector flag (amendment 24)   the best silhouette over k = 2..8 above its permutation null's 95th percentile and ARI(V, C) above its null's 95th
      percentile. Reported beside it, exploratory: the best silhouette at least 0.25 and ARI(V, C) above its null's 95th percentile.
  echo removed (amendment 17)   the contexts of C's echo clusters dropped from V, K and C (V not refit); D and D_ami on the rest.
Writes <out>/partitions.json and <out>/samples/e3.jsonl: the job's sample rows with C, V, K filled and, per V cluster, its first 3 contexts by rank
with their top-5 drivers and the overlap of the first two contexts' top-200 sets.

--linkage ward (SPEC "E4 under a balanced partition", amendment 40; errata E3-a): the masked rows only, each divided by its L2 norm, Ward linkage
(scipy linkage(Xn, "ward"), Euclidean on the normalized rows) cut at k = the number of clusters of C. Per pole W, ARI(W, C), ARI(K, C), ARI(W, K),
ARI(W, document), W's largest-cluster share and the held-out accuracies with W refit on the 40 (heldout() with Ward). Written to
<out>/partitions_ward.json; no samples. Asserted against the reader (results/e3/read/recount_e3.py, its JSON recount_e3.json beside it) on every
included pole: W equal element for element to the labels of the reader's own ward_cut (its source read from the script and run on the same rows;
the JSON holds no labels), and the reader's banked ari_WC, ari_WK, ari_WDoc, largest_W_share and ho0_ward equal to 1e-12.
"""
import argparse
import ast
import hashlib
import json
import math
import pathlib

import numpy as np
from scipy.cluster.hierarchy import cut_tree, linkage
from scipy.spatial.distance import squareform

REPO = pathlib.Path(__file__).resolve().parents[3]
N_CTX, N_NULL, SEED, N_HELD, K_SIL, SIL_FLOOR, N_SIL_NULL = 50, 2000, 0, 10, tuple(range(2, 9)), 0.25, 200
EPS = np.finfo("float64").eps


# ------------------------------------------------------------------------------------------ agreement indices
def codes(x) -> tuple[np.ndarray, int]:
    u, inv = np.unique(np.asarray(x), return_inverse=True)
    return inv.ravel().astype(np.int64), len(u)


def contingency(a, b) -> np.ndarray:
    ia, ka = codes(a)
    ib, kb = codes(b)
    assert len(ia) == len(ib), (len(ia), len(ib))
    return np.bincount(ia * kb + ib, minlength=ka * kb).reshape(ka, kb)


def ari_from(cont: np.ndarray) -> np.ndarray:
    """ARI from contingency tables [..., ka, kb] by sklearn's pair confusion matrix (integer pair counts); full agreement (no fn, no fp) is 1."""
    cont = cont.astype(np.int64)
    n = cont.sum((-1, -2))
    ss = (cont ** 2).sum((-1, -2))
    nc2, nk2 = (cont.sum(-1) ** 2).sum(-1), (cont.sum(-2) ** 2).sum(-1)
    tp, fp, fn = ss - n, nk2 - ss, nc2 - ss
    tn = n ** 2 - fp - fn - ss
    den = (tp + fn) * (fn + tn) + (tp + fp) * (fp + tn)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = 2.0 * (tp * tn - fn * fp) / den
    return np.where((fn == 0) & (fp == 0), 1.0, out)


def ari(a, b) -> float:
    return float(ari_from(contingency(a, b)))


def entropy_counts(c) -> float:
    c = np.asarray(c, np.float64)
    c = c[c > 0]
    if c.size <= 1:
        return 0.0
    s = c.sum()
    return float(-np.sum((c / s) * (np.log(c) - math.log(s))))


def emi(a: np.ndarray, b: np.ndarray, n: int) -> float:
    """Expected mutual information under the hypergeometric model (Vinh, Epps and Bailey 2010), sklearn's loop in Python."""
    if a.size == 1 or b.size == 1:
        return 0.0
    lg = math.lgamma
    out = 0.0
    for ai in a.tolist():
        for bj in b.tolist():
            base = lg(ai + 1) + lg(bj + 1) + lg(n - ai + 1) + lg(n - bj + 1) - lg(n + 1)
            for nij in range(max(1, ai + bj - n), min(ai, bj) + 1):
                g = base - lg(nij + 1) - lg(ai - nij + 1) - lg(bj - nij + 1) - lg(n - ai - bj + nij + 1)
                out += (nij / n) * (math.log(n) + math.log(nij) - math.log(ai) - math.log(bj)) * math.exp(g)
    return out


def mi_from(cont: np.ndarray) -> np.ndarray:
    """MI (natural log) from contingency tables [..., ka, kb]; 0 when either labelling has one cluster."""
    cont = cont.astype(np.float64)
    n = cont.sum((-1, -2), keepdims=True)
    pa, pb = cont.sum(-1, keepdims=True), cont.sum(-2, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(cont > 0, (cont / n) * np.log(cont * n / (pa * pb)), 0.0)
    out = np.clip(t.sum((-1, -2)), 0.0, None)
    if cont.shape[-1] == 1 or cont.shape[-2] == 1:
        out = np.zeros_like(out)
    return out


def ami_from(cont: np.ndarray, emi_value: float) -> np.ndarray:
    """AMI with the arithmetic mean of the two entropies, as sklearn (both labellings one cluster -> 1; denominator kept away from 0 with its sign)."""
    ka, kb = cont.shape[-2], cont.shape[-1]
    if ka == kb == 1:
        return np.ones(cont.shape[:-2])
    first = cont.reshape(-1, ka, kb)[0]
    ha, hb = entropy_counts(first.sum(1)), entropy_counts(first.sum(0))
    den = 0.5 * (ha + hb) - emi_value
    den = min(den, -EPS) if den < 0 else max(den, EPS)
    return (mi_from(cont) - emi_value) / den


def ami(a, b) -> float:
    c = contingency(a, b)
    return float(ami_from(c, emi(c.sum(1), c.sum(0), int(c.sum()))))


def perm_tables(a, b, P: np.ndarray) -> np.ndarray:
    """Contingency tables of a against b[P[i]] for every row i of P: [n_perm, ka, kb]."""
    ia, ka = codes(a)
    ib, kb = codes(b)
    flat = ia[None, :] * kb + ib[P] + np.arange(len(P))[:, None] * (ka * kb)
    return np.bincount(flat.ravel(), minlength=len(P) * ka * kb).reshape(len(P), ka, kb)


def perm_agreement(a, b, P: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """ARI and AMI of a with b[P[i]] for each row of P (the marginals do not change under a permutation, so EMI is computed once)."""
    t = perm_tables(a, b, P)
    return ari_from(t), ami_from(t, emi(t[0].sum(1), t[0].sum(0), int(t[0].sum())))


def selfcheck() -> dict:
    from sklearn.metrics import adjusted_mutual_info_score as sk_ami, adjusted_rand_score as sk_ari, silhouette_score
    known = [((0, 0, 1, 1), (0, 0, 1, 1), 1.0, 1.0), ((0, 0, 1, 1), (1, 1, 0, 0), 1.0, 1.0), ((0, 0, 1, 1), (0, 0, 1, 2), 0.5714285714285714, None),
             ((0, 0, 0, 0), (0, 1, 2, 3), 0.0, 0.0), ((0, 0, 1, 1), (0, 1, 0, 1), -0.5, None), ((0, 0, 0, 1, 1, 1), (0, 0, 1, 1, 2, 2), 8 / 33, None)]
    for a, b, want_ari, want_ami in known:
        assert abs(ari(a, b) - want_ari) < 1e-12, (a, b, ari(a, b), want_ari)
        assert want_ami is None or abs(ami(a, b) - want_ami) < 1e-12, (a, b, ami(a, b), want_ami)
    # MI by hand on the 6-element example: tables [[2,1,0],[0,1,2]]
    mi_hand = sum(nij / 6 * math.log(6 * nij / (ai * bj)) for nij, ai, bj in ((2, 3, 2), (1, 3, 2), (1, 3, 2), (2, 3, 2)))
    assert abs(float(mi_from(contingency((0, 0, 0, 1, 1, 1), (0, 0, 1, 1, 2, 2)))) - mi_hand) < 1e-12
    rng = np.random.default_rng(0)
    worst = [0.0, 0.0]
    for i in range(600):
        n = int(rng.integers(2, 61))
        a, b = rng.integers(int(rng.integers(1, 13)), size=n), rng.integers(int(rng.integers(1, 13)), size=n)
        if i % 5 == 0:
            b = np.where(rng.random(n) < 0.7, a, b)
        worst[0] = max(worst[0], abs(ari(a, b) - sk_ari(a, b)))
        worst[1] = max(worst[1], abs(ami(a, b) - sk_ami(a, b)))
    assert worst[0] < 1e-10 and worst[1] < 1e-10, worst
    a, b = rng.integers(4, size=N_CTX), rng.integers(6, size=N_CTX)
    P = np.stack([rng.permutation(N_CTX) for _ in range(40)])
    pa, pm = perm_agreement(a, b, P)
    assert np.allclose(pa, [ari(a, b[p]) for p in P], atol=1e-12) and np.allclose(pm, [ami(a, b[p]) for p in P], atol=1e-12)
    X = np.concatenate([rng.normal(0, 0.05, (17, 30)) + np.eye(30)[i] for i in range(3)])[:N_CTX]
    lab = cluster(cosine_distance(X), 3)
    assert ari(lab, np.repeat([0, 1, 2], 17)[:N_CTX]) == 1.0 and len(np.unique(lab)) == 3
    sil_diff = 0.0
    for i in range(100):
        D = cosine_distance(np.abs(rng.normal(size=(N_CTX, int(rng.integers(5, 300))))))
        labs = cut_tree(linkage(squareform(D, checks=False), method="average"), n_clusters=K_SIL)
        sil_diff = max(sil_diff, max(abs(silhouette(D, labs[:, j]) - silhouette_score(D, labs[:, j], metric="precomputed")) for j in range(len(K_SIL))))
    assert sil_diff < 1e-12, sil_diff
    _, best_planted = silhouettes(X)
    null_planted = sil_null(X)
    assert best_planted > np.percentile(null_planted, 95), (best_planted, np.percentile(null_planted, 95))
    noise = [np.abs(rng.normal(size=(N_CTX, 400))) for _ in range(20)]
    share_noise = float(np.mean([silhouettes(Z)[1] > np.percentile(sil_null(Z), 95) for Z in noise]))
    assert share_noise <= 0.25, share_noise
    return {"known": f"{len(known)} known ARI values and 3 known AMI values (sklearn's documented examples, 8/33 by hand), MI by hand",
            "sklearn_max_abs_diff": {"ari": worst[0], "ami": worst[1]}, "n_random_pairs": 600, "vectorized_permutations": "equal to the scalar ones",
            "clustering": "3 planted directions recovered with ARI 1", "silhouette_sklearn_max_abs_diff": sil_diff,
            "silhouette_null": {"planted_3_directions_best": best_planted, "its_null_p95": float(np.percentile(null_planted, 95)),
                                "share_of_20_noise_matrices_above_their_null_p95": share_noise}}


# ------------------------------------------------------------------------------------------ partitions
def cosine_distance(X: np.ndarray) -> np.ndarray:
    nrm = np.linalg.norm(X, axis=1)
    assert (nrm > 0).all(), "a row with norm 0: no direction to compare"
    Xn = X / nrm[:, None]
    D = np.clip(1.0 - Xn @ Xn.T, 0.0, 2.0)
    D = 0.5 * (D + D.T)
    np.fill_diagonal(D, 0.0)
    return D


def cluster(D: np.ndarray, k: int) -> np.ndarray:
    """Average-linkage agglomerative clustering cut at exactly k clusters."""
    lab = cut_tree(linkage(squareform(D, checks=False), method="average"), n_clusters=k).ravel()
    assert len(np.unique(lab)) == k, (k, np.unique(lab))
    return lab.astype(np.int64)


def ward(X: np.ndarray, k: int) -> np.ndarray:
    """Ward linkage on the L2-normalized rows (Euclidean), cut at exactly k clusters (errata E3-a: the reader's recount_e3.ward_cut)."""
    nrm = np.linalg.norm(X, axis=1)
    assert (nrm > 0).all(), "a row with norm 0: no direction to compare"
    lab = cut_tree(linkage(X / nrm[:, None], method="ward"), n_clusters=k).ravel()
    assert len(np.unique(lab)) == k, (k, np.unique(lab))
    return lab.astype(np.int64)


def silhouette(D: np.ndarray, lab: np.ndarray) -> float:
    """sklearn's silhouette_score(D, lab, metric="precomputed") for labels 0..k-1: a = mean distance to the rest of the own cluster, b = the smallest
    mean distance to another cluster, s = (b - a) / max(a, b), 0 for a singleton; the mean over contexts."""
    n = len(lab)
    oh = np.eye(lab.max() + 1)[lab]
    cnt = oh.sum(0)
    S = D @ oh
    own = cnt[lab]
    a = S[np.arange(n), lab] / np.maximum(own - 1, 1)
    M = S / cnt
    M[np.arange(n), lab] = np.inf
    b = M.min(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        s = np.nan_to_num((b - a) / np.maximum(a, b))
    return float(np.where(own > 1, s, 0.0).mean())


def silhouettes(X: np.ndarray) -> tuple[dict, float]:
    """The silhouette at each k in 2..8 of the average-linkage cut of X's cosine distance, and the best of them."""
    D = cosine_distance(X)
    labs = cut_tree(linkage(squareform(D, checks=False), method="average"), n_clusters=K_SIL)
    sil = {kk: silhouette(D, labs[:, j]) for j, kk in enumerate(K_SIL)}
    return sil, max(sil.values())


def sil_null(X: np.ndarray) -> np.ndarray:
    """The best silhouette over k = 2..8 for N_SIL_NULL copies of X with each column shuffled independently across contexts (amendment 24)."""
    rng = np.random.default_rng(SEED)
    return np.array([silhouettes(rng.permuted(X, axis=0))[1] for _ in range(N_SIL_NULL)])


def mode(lab: np.ndarray) -> int:
    return int(np.argmax(np.bincount(lab)))


def heldout(X: np.ndarray, C: np.ndarray, K: np.ndarray, k: int, method: str = "average") -> dict:
    held = np.sort(np.random.default_rng(SEED).choice(N_CTX, N_HELD, replace=False))
    train = np.setdiff1d(np.arange(N_CTX), held)
    Xn = X / np.linalg.norm(X, axis=1)[:, None]
    lab = cluster(cosine_distance(X[train]), k) if method == "average" else ward(X[train], k)
    cent = np.stack([Xn[train][lab == j].mean(0) for j in range(k)])
    cent /= np.linalg.norm(cent, axis=1)[:, None]
    maj = np.array([mode(C[train][lab == j]) for j in range(k)])
    pred_d = maj[np.argmax(Xn[held] @ cent.T, axis=1)]
    overall = mode(C[train])
    pred_t = np.array([mode(C[train][K[train] == K[h]]) if (K[train] == K[h]).any() else overall for h in held])
    acc = lambda pr: float(np.mean(pr == C[held]))
    return {"held_ranks": held.tolist(), "driver": acc(pred_d), "token": acc(pred_t), "majority": acc(np.full(N_HELD, overall)),
            "pred_driver": pred_d.tolist(), "pred_token": pred_t.tolist(), "truth": C[held].tolist()}


def variant(X: np.ndarray, C: np.ndarray, K: np.ndarray, keep: np.ndarray, k: int) -> dict:
    D = cosine_distance(X)
    V = cluster(D, k)
    rng = np.random.default_rng(SEED)
    P = np.stack([rng.permutation(N_CTX) for _ in range(N_NULL)])
    null_ari, null_ami = perm_agreement(C, V, P)
    san_ari, san_ami = perm_agreement(V, V, P)
    sil, _ = silhouettes(X)
    k_sil = max(sil, key=lambda kk: (sil[kk], -kk))
    sn = sil_null(X)
    a_vc, a_kc = ari(V, C), ari(K, C)
    rec = {"V": V.tolist(), "ari_VC": a_vc, "ami_VC": ami(V, C), "D_ari": a_vc - a_kc, "D_ami": ami(V, C) - ami(K, C),
           "null": {"ari_p95": float(np.percentile(null_ari, 95)), "ari_median": float(np.median(null_ari)), "ari_mean": float(np.mean(null_ari)), "ami_p95": float(np.percentile(null_ami, 95)),
                    "ami_median": float(np.median(null_ami))},
           "sanity": {"ari_VV": ari(V, V), "ami_VV": ami(V, V), "ari_V_random_median": float(np.median(san_ari)), "ami_V_random_median": float(np.median(san_ami)),
                      "ari_V_random_mean": float(np.mean(san_ari)), "ami_V_random_mean": float(np.mean(san_ami)),
                      "ari_V_reversed": ari(V, V[::-1]), "ami_V_reversed": ami(V, V[::-1])},
           "silhouette": {str(kk): v for kk, v in sil.items()}, "k_sil": int(k_sil), "sil_max": sil[k_sil],
           "sil_null": {"p95": float(np.percentile(sn, 95)), "median": float(np.median(sn)), "n": N_SIL_NULL}}
    rec["above_null_ari"] = bool(a_vc > rec["null"]["ari_p95"])
    rec["above_null_ami"] = bool(rec["ami_VC"] > rec["null"]["ami_p95"])
    rec["sil_above_null"] = bool(sil[k_sil] > rec["sil_null"]["p95"])
    rec["flag"] = bool(rec["sil_above_null"] and rec["above_null_ari"])
    rec["flag_sil_floor"] = bool(sil[k_sil] >= SIL_FLOOR and rec["above_null_ari"])
    rec["heldout"] = heldout(X, C, K, k)
    if keep.all():
        rec["echo_removed"] = {"n_kept": N_CTX, "D_ari": rec["D_ari"], "D_ami": rec["D_ami"], "same_as_full": True}
    elif len(np.unique(C[keep])) >= 2:
        rec["echo_removed"] = {"n_kept": int(keep.sum()), "D_ari": ari(V[keep], C[keep]) - ari(K[keep], C[keep]),
                               "D_ami": ami(V[keep], C[keep]) - ami(K[keep], C[keep]), "same_as_full": False}
    else:
        rec["echo_removed"] = {"n_kept": int(keep.sum()), "D_ari": None, "D_ami": None, "same_as_full": False, "why": "one C cluster left"}
    return rec


def labels_of(clusters: list) -> np.ndarray:
    lab = np.full(N_CTX, -1, np.int64)
    for j, c in enumerate(sorted(clusters, key=lambda c: c["c"])):
        lab[c["ranks"]] = j
    assert (lab >= 0).all()
    return lab


def pole_record(p: dict, z: dict) -> dict:
    C = labels_of(p["C"])
    strings = [c["token_string"] for c in p["contexts"]]
    assert [json.loads(x) for x in z["token_json"]] == strings and np.array_equal(z["tok"], [c["tok"] for c in p["contexts"]]), (p["pole"], "bank and items differ")
    K = codes(strings)[0]
    A = z["A_U"].astype(np.float64) * z["A_U_scale"].astype(np.float64)[:, None]
    B = z["U_in_B"].astype(bool)
    k = len(p["C"])
    echo = np.zeros(N_CTX, bool)
    for c in p["C"]:
        if c["echo"]:
            echo[c["ranks"]] = True
    rec = {"pole": p["pole"], "layer": p["layer"], "band": p["band"], "sources": p["sources"], "cluster_bank": p["cluster_bank"], "k_C": k,
           "C_sizes": [len(c["ranks"]) for c in sorted(p["C"], key=lambda c: c["c"])], "n_echo_contexts": int(echo.sum()), "k_K": int(K.max() + 1),
           "n_U": int(len(B)), "n_U_in_B": int(B.sum()),
           "B_energy_share_median": float(np.median((A[:, B] ** 2).sum(1) / (A ** 2).sum(1))), "C": C.tolist(), "K": K.tolist(),
           "ari_KC": ari(K, C), "ami_KC": ami(K, C)}
    if p["C1"] is not None:
        C1 = labels_of(p["C1"])
        rng = np.random.default_rng(SEED)
        P = np.stack([rng.permutation(N_CTX) for _ in range(N_NULL)])
        na, nm = perm_agreement(C, C1, P)
        rec["ceiling"] = {"ari": ari(C, C1), "ami": ami(C, C1), "null_ari_p95": float(np.percentile(na, 95)), "null_ami_p95": float(np.percentile(nm, 95)),
                          "shuffled_ari": float(na[0]), "shuffled_ami": float(nm[0]), "k_C1": len(p["C1"])}
    else:
        rec["ceiling"] = None
    if k < 2:
        rec["excluded"] = "C has fewer than 2 clusters: no split to agree with"
        return rec
    rec["excluded"] = None
    rec["masked"] = variant(A[:, ~B], C, K, ~echo, k)
    rec["unmasked"] = variant(A, C, K, ~echo, k)
    return rec


def fill_samples(rows: list, parts: dict, bank: pathlib.Path) -> list:
    out = []
    for s in rows:
        r = parts[s["pole"]]
        with np.load(bank / "e3" / f"{s['pole']}.npz") as z:
            W, top_idx, top_A, top_a, top_c = int(z["width"]), z["top_idx"], z["top_A"], z["top_a"], z["top_c"]
            flagB = dict(zip(z["U"].tolist(), z["U_in_B"].tolist()))
        names = {j: c["name"] for j, c in enumerate(sorted(s["C"], key=lambda c: c["c"]))}
        strings = [c["token_string"] for c in s["contexts"]]
        s = {**s, "C": {"names": names, "labels": r["C"]}, "K": {"labels": r["K"], "strings": {int(k): strings[r["K"].index(k)] for k in sorted(set(r["K"]))}}}
        if r["excluded"]:
            out.append({**s, "V": None, "driver_clusters": None, "excluded": r["excluded"]})
            continue
        V = np.asarray(r["masked"]["V"])
        dc = []
        for j in np.unique(V):
            ranks = np.flatnonzero(V == j)
            first = ranks[:3]
            ent = {"V": int(j), "ranks": ranks.tolist(), "C_labels": [r["C"][x] for x in ranks], "token_strings": [strings[x] for x in ranks], "contexts": [
                {"rank": int(x), "token_string": strings[x], "C": r["C"][x], "top5": [
                    {"layer": int(i // W), "neuron": int(i % W), "A": float(top_A[x, q]), "a": float(top_a[x, q]), "c": float(top_c[x, q]), "in_B_t": bool(flagB[int(i)])}
                    for q, i in enumerate(top_idx[x, :5])]} for x in first]}
            if len(first) >= 2:
                ent["top200_overlap_first_two"] = len(set(top_idx[first[0]]) & set(top_idx[first[1]])) / top_idx.shape[1]
            dc.append(ent)
        heads = [e["ranks"][0] for e in dc]
        cross = [len(set(top_idx[a]) & set(top_idx[b])) / top_idx.shape[1] for a, b in zip(heads, heads[1:])]
        out.append({**s, "V": r["masked"]["V"], "V_unmasked": r["unmasked"]["V"], "driver_clusters": dc,
                    "top200_overlap_first_contexts_of_adjacent_V_clusters": cross})
    return out


def ward_record(p: dict, z: dict) -> dict:
    """The Ward partition of one pole (masked rows, k = |C|) and its agreements; excluded when C has fewer than 2 clusters."""
    C = labels_of(p["C"])
    strings = [c["token_string"] for c in p["contexts"]]
    assert [json.loads(x) for x in z["token_json"]] == strings and np.array_equal(z["tok"], [c["tok"] for c in p["contexts"]]), (p["pole"], "bank and items differ")
    K, Dc = codes(strings)[0], codes([c["doc"] for c in p["contexts"]])[0]
    k = len(p["C"])
    rec = {"pole": p["pole"], "layer": p["layer"], "band": p["band"], "k_C": k, "C": C.tolist(), "K": K.tolist(), "doc": [c["doc"] for c in p["contexts"]]}
    if k < 2:
        return {**rec, "excluded": "C has fewer than 2 clusters: no split to agree with"}
    A = z["A_U"].astype(np.float64) * z["A_U_scale"].astype(np.float64)[:, None]
    X = A[:, ~z["U_in_B"].astype(bool)]
    W = ward(X, k)
    ho = heldout(X, C, K, k, "ward")
    return {**rec, "excluded": None, "W": W.tolist(), "ari_WC": ari(W, C), "ari_KC": ari(K, C), "ari_WK": ari(W, K), "ari_WDoc": ari(W, Dc),
            "largest_W_share": float(np.bincount(W).max() / N_CTX), "heldout": {x: ho[x] for x in ("driver", "token", "majority")}, "_X": X}


def reader_ward_cut(script: pathlib.Path):
    """The reader's ward_cut, its source read from recount_e3.py and compiled alone (importing the script would run the whole recount)."""
    fn = [n for n in ast.parse(script.read_text()).body if isinstance(n, ast.FunctionDef) and n.name == "ward_cut"]
    assert len(fn) == 1, f"{script} does not define ward_cut once"
    ns = {"np": np, "cut_tree": cut_tree, "linkage": linkage}
    exec(compile(ast.Module(body=fn, type_ignores=[]), str(script), "exec"), ns)
    return ns["ward_cut"]


def reader_check(parts: dict, reader_dir: pathlib.Path) -> dict:
    """Every included pole: W equal to the reader's ward_cut labels, and the reader's banked Ward numbers equal to 1e-12."""
    cut = reader_ward_cut(reader_dir / "recount_e3.py")
    rows = {r["pole"]: r for r in json.loads((reader_dir / "recount_e3.json").read_text())["poles"]}
    assert set(rows) == set(parts), ("the reader's poles differ", sorted(set(rows) ^ set(parts))[:5])
    n_eq, worst, bad = 0, 0.0, []
    for pole, r in parts.items():
        q = rows[pole]
        assert bool(q["excluded"]) == bool(r["excluded"]), (pole, "excluded here and not by the reader, or the reverse")
        if r["excluded"]:
            continue
        theirs = cut(r["_X"], r["k_C"])
        same = np.array_equal(np.asarray(r["W"]), theirs)
        d = max(abs(r[x] - q[x]) for x in ("ari_WC", "ari_WK", "ari_WDoc", "largest_W_share"))
        d = max(d, max(abs(a - b) for a, b in zip([r["heldout"][x] for x in ("driver", "token", "majority")], q["ho0_ward"])))
        n_eq += same
        worst = max(worst, d)
        if not same or d > 1e-12:
            bad.append(pole)
    n = sum(not r["excluded"] for r in parts.values())
    rec = {"n_included": n, "n_labels_equal": int(n_eq), "max_abs_diff_banked_numbers": worst, "bad": bad, "pass": n_eq == n and not bad,
           "reader": str((reader_dir / "recount_e3.py").relative_to(REPO)), "reader_json": str((reader_dir / "recount_e3.json").relative_to(REPO)),
           "reader_json_sha256": sha256(reader_dir / "recount_e3.json"),
           "rule": "W equal element for element to the reader's ward_cut on the same rows; ari_WC, ari_WK, ari_WDoc, largest_W_share, ho0_ward within 1e-12"}
    return rec


def sha256(p) -> str:
    return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", default=str(REPO / "studies/instruments/inputs/e3_items.json"))
    ap.add_argument("--bank", default=str(REPO / "studies/instruments/results/e3/bank"))
    ap.add_argument("--out", default=str(REPO / "studies/instruments/results/e3"))
    ap.add_argument("--selfcheck", action="store_true")
    ap.add_argument("--linkage", choices=("average", "ward"), default="average", help="ward: amendment 40's partition, written to partitions_ward.json")
    ap.add_argument("--reader", default=str(REPO / "studies/instruments/results/e3/read"), help="ward: the reader's recount_e3.py and recount_e3.json")
    a = ap.parse_args()
    sc = selfcheck()
    print("SELFCHECK", json.dumps(sc))
    if a.selfcheck:
        return
    items, bank, out = json.loads(pathlib.Path(a.items).read_text()), pathlib.Path(a.bank), pathlib.Path(a.out)
    missing = [p["pole"] for p in items["poles"] if not (bank / "e3" / f"{p['pole']}.npz").exists()]
    assert not missing, f"BANK_INCOMPLETE: {len(missing)} poles without e3/<pole>.npz, e.g. {missing[:3]}"
    if a.linkage == "ward":
        parts = {}
        for p in items["poles"]:
            with np.load(bank / "e3" / f"{p['pole']}.npz") as z:
                parts[p["pole"]] = ward_record(p, {k: z[k] for k in z.files})
        chk = reader_check(parts, pathlib.Path(a.reader))
        for r in parts.values():
            r.pop("_X", None)
        inc = [r for r in parts.values() if not r["excluded"]]
        obj = {"spec": "studies/instruments/SPEC_instruments.md amendment 40 (E4 under a balanced partition); errata E3-a",
               "script": "studies/instruments/scripts/driver_partition.py --linkage ward",
               "settings": {"linkage": "ward", "rows": "A restricted to U with SPEC4's B_t columns removed (masked), each row divided by its L2 norm",
                            "distance": "Euclidean on the normalized rows (scipy linkage(Xn, 'ward'))", "k_W": "number of clusters of C", "seed_heldout": SEED},
               "selfcheck": sc, "inputs": {"items": str(a.items), "items_sha256": sha256(a.items), "bank": str(bank), "metrics_sha256": sha256(bank / "metrics.json")},
               "reader_check": chk, "counts": {"poles": len(parts), "excluded": sorted(k for k, v in parts.items() if v["excluded"])},
               "medians": {x: float(np.median([r[x] for r in inc])) for x in ("ari_WC", "ari_KC", "ari_WK", "largest_W_share")}, "poles": parts}
        out.mkdir(parents=True, exist_ok=True)
        (out / "partitions_ward.json").write_text(json.dumps(obj, ensure_ascii=False) + "\n", encoding="utf-8")
        print("WARD_READER_CHECK", json.dumps({k: chk[k] for k in ("n_included", "n_labels_equal", "max_abs_diff_banked_numbers", "pass")}),
              "medians", json.dumps(obj["medians"]))
        assert chk["pass"], f"the Ward partition differs from the reader's on {len(chk['bad'])} poles, e.g. {chk['bad'][:5]}"
        print("PARTITIONS", out / "partitions_ward.json", f"{len(parts)} poles, {len(obj['counts']['excluded'])} excluded (C under 2 clusters)")
        return
    parts = {}
    for i, p in enumerate(items["poles"]):
        with np.load(bank / "e3" / f"{p['pole']}.npz") as z:
            parts[p["pole"]] = pole_record(p, {k: z[k] for k in z.files})
        if i % 50 == 0:
            print(f"pole {i + 1}/{len(items['poles'])} {p['pole']}", flush=True)
    obj = {"spec": "studies/instruments/SPEC_instruments.md §5.2, amendments 16, 17 and 24", "script": "studies/instruments/scripts/driver_partition.py",
           "settings": {"n_null": N_NULL, "seed": SEED, "n_held": N_HELD, "k_silhouette": list(K_SIL), "silhouette_floor_exploratory": SIL_FLOOR,
                        "n_silhouette_null": N_SIL_NULL, "silhouette_null": "each column of the driver matrix shuffled independently across contexts",
                        "linkage": "average", "distance": "cosine on L2-normalized rows of A restricted to U", "k_V": "number of clusters of C"},
           "selfcheck": sc, "inputs": {"items": str(a.items), "items_sha256": sha256(a.items), "bank": str(bank), "metrics_sha256": sha256(bank / "metrics.json")},
           "counts": {"poles": len(parts), "excluded": sorted(k for k, v in parts.items() if v["excluded"])}, "poles": parts}
    out.mkdir(parents=True, exist_ok=True)
    (out / "partitions.json").write_text(json.dumps(obj, ensure_ascii=False) + "\n", encoding="utf-8")
    rows = [json.loads(x) for x in (bank / "samples" / "e3.jsonl").read_text(encoding="utf-8").split("\n") if x.strip()]
    (out / "samples").mkdir(exist_ok=True)
    (out / "samples" / "e3.jsonl").write_text("".join(json.dumps(s, ensure_ascii=False) + "\n" for s in fill_samples(rows, parts, bank)), encoding="utf-8")
    print("PARTITIONS", out / "partitions.json", f"{len(parts)} poles, {len(obj['counts']['excluded'])} excluded (C under 2 clusters)")


if __name__ == "__main__":
    main()
