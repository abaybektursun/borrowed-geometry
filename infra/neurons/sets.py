"""Sets: which upstream neurons a write touches. Top-m by summed attribution, the outlier exclusion (global and within-layer), random sets matched
neuron by neuron in |ā| or by layer, and the members of the outlier set alone.

Replaces (logic moved here, behaviour unchanged): reuse_ablate (top_m, random_matched), reuse_birth (high_background, mask_of_members, in_B,
top_m_excluded, random_matched_excluded, set_flags, top_bank), reuse_generic (cut, members_alone, single_largest) and mechanics (top_cells,
largest_remainder, layer_matched).

The outlier set (glossary: the top 1 percent of earlier-layer neurons by mean activation over ordinary text): over the first n_up rows of ā
[n_layers, W], the round(frac n) largest |ā| (torch.topk; frac 0.01) globally, or the round(frac W) largest within each layer.
Top-m excluded: the summed attribution [L W] with every outlier of layers < L set to -inf, then top-m (largest first).
Random matched: for each k of the set to match, in order, the neuron of k's layer nearest to k in |ā|, outside both sets and the neurons already
picked (deterministic); with the exclusion, |ā| is +inf on the outlier set so an outlier is never nearest.
Fail loud: no try/except, no fallback; asserts carry their reason.
"""
from __future__ import annotations

import numpy as np
import torch

FRAC = 0.01
TOP_BANK = 200


def _np(x) -> np.ndarray:
    return x.detach().cpu().numpy() if torch.is_tensor(x) else np.asarray(x)


def top_m(score: torch.Tensor, m: int, W: int) -> list:
    """The m (layer, neuron) with the largest signed score [L W], largest first."""
    assert score.ndim == 1 and m <= score.numel(), (tuple(score.shape), m)
    return [(j // W, j % W) for j in torch.topk(score, m, sorted=True).indices.tolist()]


def outliers(abar: torch.Tensor, n_up: int, frac: float = FRAC, within_layer: bool = False) -> dict:
    """The outlier set: mask [n_up, W], count, per-layer counts, the cut and the members [layer, neuron, ā] largest |ā| first."""
    assert abar.ndim == 2 and abar.shape[0] >= n_up, (tuple(abar.shape), n_up)
    x = abar[:n_up].float()
    W = x.shape[1]
    if within_layer:
        k = int(round(frac * W))
        v, i = torch.topk(x.abs(), k, dim=1, sorted=True)
        mask = torch.zeros_like(x, dtype=torch.bool).scatter_(1, i, True)
        cut = v[:, -1].cpu().numpy().tolist()
        flat = (torch.arange(n_up, device=x.device)[:, None] * W + i).reshape(-1)
    else:
        k = int(round(frac * x.numel()))
        v, flat = torch.topk(x.abs().reshape(-1), k, sorted=True)
        mask = torch.zeros(x.numel(), dtype=torch.bool, device=x.device)
        mask[flat] = True
        mask, cut = mask.view(n_up, W), float(v[-1])
    fl = flat.cpu().numpy()
    members = [[int(j // W), int(j % W), float(a)] for j, a in zip(fl, x.reshape(-1)[flat].cpu().numpy())]
    return {"mask": mask, "cut": cut, "count": int(mask.sum()), "n_entries": int(x.numel()), "n_up": n_up, "frac": frac, "within_layer": within_layer,
            "per_layer": mask.sum(1).cpu().numpy().astype(int).tolist(), "members": members}


def mask_of_members(members, n_up: int, W: int) -> np.ndarray:
    out = np.zeros((n_up, W), bool)
    for l, k, *_ in members:
        out[int(l), int(k)] = True
    return out


def in_set(S: list, mask) -> np.ndarray:
    mk = _np(mask)
    return np.array([bool(mk[l, k]) for l, k in S], bool)


def top_m_excluded(score: torch.Tensor, m: int, W: int, mask) -> list:
    L = score.numel() // W
    mk = torch.as_tensor(_np(mask))
    assert score.ndim == 1 and score.numel() == L * W and L <= mk.shape[0], (tuple(score.shape), W, tuple(mk.shape))
    s = score.clone()
    s[mk[:L].reshape(-1).to(s.device)] = -float("inf")
    D = top_m(s, m, W)
    assert not in_set(D, mk).any(), "a ranked set holds an outlier"
    return D


def random_matched(D_other: list, D_own: list, mag, mask=None) -> list:
    """For each k in D_other, in order: the neuron of k's layer nearest to k in |mag| outside D_own, D_other and those already picked; with
    `mask`, an outlier is never nearest."""
    x = np.abs(_np(mag).astype(np.float64)).copy()
    if mask is not None:
        mk = _np(mask)
        assert x.shape[0] <= mk.shape[0] and x.shape[1] == mk.shape[1], (x.shape, mk.shape)
        assert not in_set(D_other, mk).any(), "the set to match holds an outlier"
        x[mk[:x.shape[0]]] = np.inf
    taken, out = set(D_own) | set(D_other), []
    for l, k in D_other:
        gap = np.abs(x[l] - x[l, k])
        gap[[kk for ll, kk in taken if ll == l]] = np.inf
        j = int(np.argmin(gap))
        assert np.isfinite(gap[j]), f"layer {l}: no neuron left to match"
        out.append((l, j))
        taken.add((l, j))
    return out


def members_alone(cross: list, mask, abar) -> list:
    """The members of the unexcluded set that are outliers, largest |ā| first (set order on ties); empty when it holds none."""
    mk, mag = _np(mask), np.abs(_np(abar).astype(np.float64))
    return sorted([(l, k) for l, k in cross if mk[l, k]], key=lambda x: -mag[x[0], x[1]])


def single_largest(cross: list, abar) -> list:
    assert cross, "the set is empty"
    mag = np.abs(_np(abar).astype(np.float64))
    return [cross[int(np.argmax([mag[l, k] for l, k in cross]))]]


def set_flags(arms: list, mask, width: int = 100) -> np.ndarray:
    """[n_arms, width]: per arm and member, True when the member is an outlier (padding False)."""
    out = np.zeros((len(arms), width), bool)
    for i, S in enumerate(arms):
        out[i, :len(S)] = in_set(S, mask)
    return out


def top_bank(score: torch.Tensor, abar: torch.Tensor, W: int, n: int = TOP_BANK) -> dict:
    """The n largest summed attributions with no exclusion: flat index l W + k, the summed A and ā (cuts at other fractions are read from it)."""
    L = score.numel() // W
    v, i = torch.topk(score, min(n, score.numel()), sorted=True)
    return {"idx": i.cpu().numpy().astype(np.int64), "A": v.cpu().numpy().astype(np.float32), "abar": abar[:L].reshape(-1)[i].cpu().numpy().astype(np.float32)}


def top_cells(score, mask, cap: int) -> list:
    """(layer, neuron) of the cells in mask by score descending (stable), at most cap."""
    W = np.asarray(score).shape[1]
    idx = np.flatnonzero(np.asarray(mask).ravel())
    idx = idx[np.argsort(-np.asarray(score).ravel()[idx], kind="stable")][:cap]
    return [(int(i // W), int(i % W)) for i in idx]


def largest_remainder(weights, n: int) -> np.ndarray:
    w = np.asarray(weights, np.float64)
    q = n * w / w.sum()
    c = np.floor(q).astype(np.int64)
    c[np.argsort(-(q - c), kind="stable")[:n - c.sum()]] += 1
    assert c.sum() == n
    return c


def layer_matched(cells: list, n: int, valid, seed: int = 5) -> list:
    """n cells with the layer distribution of `cells` (largest remainder; uniform when empty), drawn within each layer without replacement from the
    valid neurons outside `cells` by default_rng(seed)."""
    valid = np.asarray(valid, bool)
    L = valid.shape[0]
    counts = largest_remainder(np.bincount([c[0] for c in cells], minlength=L) if cells else np.ones(L), n)
    rng, taken, out = np.random.default_rng(seed), set(map(tuple, cells)), []
    for l in range(L):
        pool = np.array([k for k in np.flatnonzero(valid[l]) if (l, int(k)) not in taken], np.int64)
        assert pool.size >= counts[l], (l, pool.size, counts[l])
        out += [(l, int(k)) for k in np.sort(rng.choice(pool, counts[l], replace=False))]
    return out


def selfcheck() -> dict:
    rng, out = np.random.default_rng(0), {}
    abar = torch.tensor(rng.normal(0, 1, (4, 50)), dtype=torch.float32)
    abar[1, 7], abar[2, 3] = 40.0, -30.0
    g = outliers(abar, 3)
    assert g["count"] == round(0.01 * 150) == 2 and g["mask"][1, 7] and g["mask"][2, 3] and g["members"][0][:2] == [1, 7], g["members"]
    w = outliers(abar, 3, frac=0.04, within_layer=True)
    assert w["per_layer"] == [2, 2, 2] and w["mask"][1, 7]
    assert np.array_equal(mask_of_members(g["members"], 3, 50), g["mask"].numpy())
    out["outliers"] = "global: the round(0.01 n) largest |ā| (the planted two); within-layer: round(frac W) per layer"
    score = torch.tensor(rng.normal(0, 1, 150), dtype=torch.float32)
    score[57], score[103] = 9.0, 8.0
    D = top_m_excluded(score, 5, 50, g["mask"])
    assert (1, 7) not in D and (2, 3) not in D and top_m(score, 2, 50) == [(1, 7), (2, 3)]
    R = random_matched(D, top_m(score, 5, 50), abar[:3], g["mask"])
    assert len(R) == 5 and not set(R) & set(D) and [l for l, _ in R] == [l for l, _ in D] and not in_set(R, g["mask"]).any()
    R0 = random_matched([(1, 0)], [], abar[:3])
    gap = np.abs(np.abs(abar[1].numpy()) - abs(float(abar[1, 0])))
    gap[0] = np.inf
    assert R0 == [(1, int(np.argmin(gap)))]
    out["ranking"] = "top-m with the outliers at -inf holds none of them; matched sets keep the layers, avoid both sets and the outliers"
    assert members_alone([(1, 7), (0, 0), (2, 3)], g["mask"], abar) == [(1, 7), (2, 3)] and members_alone([(0, 0)], g["mask"], abar) == []
    assert single_largest([(0, 0), (1, 7)], abar) == [(1, 7)]
    valid = np.ones((3, 20), bool)
    lm = layer_matched([(0, 1), (0, 2), (2, 5)], 6, valid)
    assert [l for l, _ in lm] == [0, 0, 0, 0, 2, 2] and not {(0, 1), (0, 2), (2, 5)} & set(lm)
    assert top_cells(np.array([[1.0, 5.0], [3.0, 2.0]]), np.array([[True, True], [True, False]]), 2) == [(0, 1), (1, 0)]
    out["members"] = "members alone: the outliers of the unexcluded set, largest |ā| first; layer-matched draws keep the layer counts"
    return out
