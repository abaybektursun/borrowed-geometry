"""S5d critic (session 2 of REALIZEDNULL): shared loaders, written independently of scripts/realizednull_analyze.py.

Y(arm, w) = (NLL_sum(arm, w) - NLL_sum(none, w)) / ntok(w), nats per token (SPEC §2.1). c(arm, windows) = mean of Y.
Windows: C = 0-63, D = 64-97, F = 98-195 (session 2, n_construct 64).
"""
import hashlib
import json
import math
import pathlib

import numpy as np
from scipy import stats

ROOT = pathlib.Path(__file__).resolve().parents[4]
STUDY = ROOT / "studies" / "realizednull"
RUN = STUDY / "results" / "q14_full_a1"
OUT = STUDY / "results" / "q14_critic"
C = list(range(0, 64))
D = list(range(64, 98))
F = list(range(98, 196))
SEED, N_BOOT, BLOCK = 20261101, 10_000, 500


def sha256(path):
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


def load(name):
    return json.loads((RUN / name).read_text())


def read_nll():
    """{arm: (nll[196], ntok[196])} from both per-window files; NaN where an arm has no window (topenergy128 on F)."""
    out = {}
    for path in (RUN / "window_nll_rd.jsonl", RUN / "sealed" / "window_nll_confirm.jsonl"):
        for line in path.read_text().splitlines():
            r = json.loads(line)
            nll, nt = out.setdefault(r["arm"], (np.full(196, np.nan), np.full(196, np.nan)))
            if not np.all(np.isnan(nll[r["windows"]])):
                raise ValueError(f"{r['arm']}: windows listed twice")
            nll[r["windows"]] = r["nll_sum"]
            nt[r["windows"]] = r["ntok"]
    return out


def per_window_Y(nll):
    none, nt = nll["none"]
    Y = {}
    for arm, (x, t) in nll.items():
        ok = ~np.isnan(x)
        if not np.array_equal(t[ok], nt[ok]):
            raise ValueError(f"{arm}: ntok differs from none's")
        Y[arm] = (x - none) / nt
    return Y


def cost(Y, arm, ws):
    y = Y[arm][ws]
    if np.any(np.isnan(y)):
        raise ValueError(f"{arm}: missing windows")
    return float(y.mean())


def ppl(nll, arm, ws):
    x, t = nll[arm]
    return math.exp(float(x[ws].sum() / t[ws].sum()))


def draws(Y, fam, n):
    return [f"{fam}_s{i}" for i in range(n) if f"{fam}_s{i}" in Y]


def gm(x):
    x = np.asarray(x, dtype=np.float64)
    if np.any(x <= 0):
        raise ValueError("geometric mean of a non-positive value")
    return float(np.exp(np.mean(np.log(x))))


def ratio_stats(Y, arms, comp, ws):
    """Geometric mean of per-draw c(draw)/c(comp), sd of ln r, range."""
    cb = cost(Y, comp, ws)
    r = np.array([cost(Y, a, ws) / cb for a in arms])
    if cb <= 0 or np.any(r <= 0):
        raise ValueError(f"non-positive cost ratio: comparator {cb}, {int((r <= 0).sum())} draws")
    lr = np.log(r)
    return {"n": len(arms), "gm": float(np.exp(lr.mean())), "sd_ln_r": float(lr.std(ddof=1)) if len(arms) > 1 else None,
            "min": float(r.min()), "max": float(r.max())}


def theta_interval(Y, arms, comp, ws, seed=SEED, order="windows_first"):
    """θ = exp(mean ln r_d); the log-t interval; the two-way percentile bootstrap (draws and windows resampled
    independently, one window resample shared by comparator and draws), blocks of 500. order="windows_first" is the
    stream SPEC §2.1 fixes; "draws_first" with another seed is an independent check. Hull = decision interval."""
    Yd = np.array([Y[a][ws] for a in arms])
    Yb = Y[comp][ws]
    Dn, W = Yd.shape
    lr = np.log(Yd.mean(axis=1) / Yb.mean())
    m, s = float(lr.mean()), float(lr.std(ddof=1))
    h = float(stats.t.ppf(0.975, Dn - 1)) * s / math.sqrt(Dn)
    rng = np.random.default_rng(seed)
    logs, ndeg = [], 0
    for start in range(0, N_BOOT, BLOCK):
        nb = min(BLOCK, N_BOOT - start)
        if order == "windows_first":
            w = rng.integers(0, W, (nb, W))
            d = rng.integers(0, Dn, (nb, Dn))
        else:
            d = rng.integers(0, Dn, (nb, Dn))
            w = rng.integers(0, W, (nb, W))
        cb = Yb[w].mean(axis=1)
        cd = np.take_along_axis(Yd[:, w].mean(axis=2).T, d, axis=1)
        good = (cb > 0) & np.all(cd > 0, axis=1)
        ndeg += int((~good).sum())
        logs.append(np.mean(np.log(cd[good]), axis=1) - np.log(cb[good]))
    q = np.percentile(np.concatenate(logs), [2.5, 97.5])
    logt = [math.exp(m - h), math.exp(m + h)]
    boot = [float(math.exp(q[0])), float(math.exp(q[1]))]
    loo = (lr.sum() - lr) / (Dn - 1)
    return {"theta": math.exp(m), "lo": min(logt[0], boot[0]), "hi": max(logt[1], boot[1]), "logt": logt,
            "boot": boot, "n_degenerate": ndeg, "D": Dn, "sd_ln_r": s,
            "loo": [float(math.exp(loo.min())), float(math.exp(loo.max()))],
            "r_min": float(np.exp(lr.min())), "r_max": float(np.exp(lr.max()))}


def window_ci(y, seed=SEED):
    """Percentile window bootstrap of a mean, one index matrix drawn at once (N5's boot_index)."""
    idx = np.random.default_rng(seed).integers(0, y.size, (N_BOOT, y.size))
    reps = y[idx].mean(axis=1)
    return [float(np.percentile(reps, 2.5)), float(np.percentile(reps, 97.5))]


def write(name, obj):
    p = OUT / name
    p.write_text(json.dumps(obj, indent=1, sort_keys=False) + "\n")
    return sha256(p)
