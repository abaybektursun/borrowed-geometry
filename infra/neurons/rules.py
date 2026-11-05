"""Rules: the verdict framework. Gates with their failing inputs and identity values, readings against lines, bootstraps over neurons or pairs with
seeds, the tercile-weighted and plain medians, the exit codes and the prediction grid. A study's rules are data; its verdict calls these.

Replaces the copies in the 26 verdict scripts (studies/reuse/scripts/verdict*.py, studies/instruments/scripts/verdict_e*.py,
studies/mechanics/scripts/verdict_mechanics.py) and in infra/pg: unite_stats (boot_neurons, rule_median, tercile, N_BOOT), verdict.py (boot, med_of,
readable, vs_planted), verdict2.py (wq, gate, joint_rise), alwayson_edit (draw_matrix, interval, side).

Exit codes (the instruments and mechanics convention; reuse's older scripts used 4 for an incomplete bank):
  0 every gate passed and every rule was read      1 a failing input did not fail (the gate cannot fail: broken)
  3 a known number did not reproduce               4 a rule was cancelled (a gate it reads failed, or its line had no room)
  5 the bank is incomplete (nothing is computed or written)
A gate is ok when its value passes and its failing input fails; its identity value is banked beside it (or the reason there is none).
Readings: "holds", "refuted", "not separated", "cancelled", "exploratory" (the glossary's vocabulary). three_way reads an interval against two
lines; a rule that names a gate that is not ok is cancelled and prints no outcome.
Fail loud: no try/except, no fallback; asserts carry their reason.
"""
from __future__ import annotations

import numpy as np

N_BOOT, SEED = 2000, 0
TERCILE_EDGES = (11, 22)
EXIT = {"read": 0, "failing_input_passed": 1, "known_number": 3, "cancelled": 4, "incomplete": 5}


# ------------------------------------------------------------------------------------------ statistics
def tercile(layer: int, edges=TERCILE_EDGES) -> int:
    return int(layer >= edges[0]) + int(layer >= edges[1])


def by_unit(rows: list, unit) -> dict:
    out = {}
    for r in rows:
        out.setdefault(unit(r), []).append(r)
    return out


def median_of(key):
    """stat(rows) = np.median of row[key] (NaN propagates, as the verdicts' med_of)."""
    return lambda rs: float(np.median([r[key] for r in rs]))


def share_of(key):
    return lambda rs: float(np.mean([bool(r[key]) for r in rs]))


def boot_units(rows: list, unit, stat, n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    """Percentile bootstrap over units (neurons, pairs or poles): units sorted, one default_rng(seed), per draw rng.integers(0, n, n), the 2.5 and
    97.5 percentiles over finite draws. value = stat over every row."""
    by = by_unit(rows, unit)
    keys = sorted(by)
    if not keys:
        return {"value": None, "lo": None, "hi": None, "n_rows": 0, "n_units": 0, "n_nonfinite_draws": None, "reason": "no row"}
    rng = np.random.default_rng(seed)
    point = stat([r for k in keys for r in by[k]])
    draws = np.empty(n_boot)
    for b in range(n_boot):
        draws[b] = stat([r for i in rng.integers(0, len(keys), len(keys)) for r in by[keys[i]]])
    ok = draws[np.isfinite(draws)]
    lo, hi = (float(np.percentile(ok, 2.5)), float(np.percentile(ok, 97.5))) if ok.size >= 2 else (float("nan"), float("nan"))
    return {"value": float(point), "lo": lo, "hi": hi, "n_rows": len(rows), "n_units": len(keys), "n_nonfinite_draws": int(n_boot - ok.size),
            "n_boot": n_boot, "seed": seed}


def boot_diff(rows_a: list, rows_b: list, unit, stat, n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    """stat(a) - stat(b), the units of both sets resampled jointly (their union, sorted); a draw with an empty side is not finite."""
    ja, jb = by_unit(rows_a, unit), by_unit(rows_b, unit)
    keys = sorted(set(ja) | set(jb))
    rng = np.random.default_rng(seed)
    draws = np.full(n_boot, np.nan)
    for b in range(n_boot):
        pick = [keys[i] for i in rng.integers(0, len(keys), len(keys))]
        a, c = [r for k in pick for r in ja.get(k, [])], [r for k in pick for r in jb.get(k, [])]
        if a and c:
            draws[b] = stat(a) - stat(c)
    ok = draws[np.isfinite(draws)]
    return {"value": float(stat(rows_a) - stat(rows_b)), "lo": float(np.percentile(ok, 2.5)), "hi": float(np.percentile(ok, 97.5)),
            "n_units": len(keys), "n_nonfinite_draws": int(n_boot - ok.size), "n_boot": n_boot, "seed": seed}


def boot_matrix(x, stat, n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    """Bootstrap over the items of a finite 1-d array, the draws as one [n_boot, n] matrix from default_rng(seed).integers(n, size=...), then
    stat(x[idx], axis=1); linear percentiles."""
    x = np.asarray(x, np.float64)
    assert x.size and np.isfinite(x).all(), x.size
    b = stat(x[np.random.default_rng(seed).integers(x.size, size=(n_boot, x.size))], axis=1)
    return {"value": float(stat(x)), "lo": float(np.percentile(b, 2.5)), "hi": float(np.percentile(b, 97.5)), "n": int(x.size)}


def boot_groups(stat, *groups, n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    """stat(*groups); per draw each group, in argument order, resampled by rng.integers(0, len, len) from one default_rng(seed). NaN draws dropped,
    infinite draws kept; percentiles by the inverted CDF."""
    rng = np.random.default_rng(seed)
    d = np.array([stat(*[g[rng.integers(0, len(g), len(g))] for g in groups]) for _ in range(n_boot)], np.float64)
    ok = d[~np.isnan(d)]
    return {"value": float(stat(*groups)), "lo": float(np.percentile(ok, 2.5, method="inverted_cdf")),
            "hi": float(np.percentile(ok, 97.5, method="inverted_cdf")), "n": [len(g) for g in groups], "n_nan_draws": int(d.size - ok.size)}


def tercile_boot(values, terciles, weights: dict, n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    """The tercile-weighted lower median: sum over terciles (ascending, weight > 0) of weight x lower median. Draws resample within tercile (one
    default_rng(seed), one [n_boot, n_t] matrix per tercile in order); linear percentiles; p95 = wq of every value weighted w_t / n_t at 0.95."""
    v, t = np.asarray(values, np.float64), np.asarray(terciles)
    assert np.isfinite(v).all(), "tercile_boot takes finite values only"
    rng = np.random.default_rng(seed)
    point, draws, allv, allw = 0.0, np.zeros(n_boot), [], []
    for k in sorted(weights):
        if weights[k] == 0:
            continue
        vs = v[t == k]
        assert vs.size, f"no value in tercile {k}, which has weight {weights[k]}"
        point += weights[k] * lower_median(vs)
        idx = rng.integers(0, vs.size, (n_boot, vs.size))
        for b in range(n_boot):
            draws[b] += weights[k] * lower_median(vs[idx[b]])
        allv.append(vs)
        allw.append(np.full(vs.size, weights[k] / vs.size))
    lo, hi = interval(draws)
    return {"value": point, "lo": lo, "hi": hi, "p95": wq(np.concatenate(allv), np.concatenate(allw), 0.95), "n": int(v.size), "draws": draws}


def pearson(x, y) -> float:
    """Pearson r; NaN under 3 points or with zero spread."""
    x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
    return float("nan") if x.size < 3 or x.std() == 0 or y.std() == 0 else float(np.corrcoef(x, y)[0, 1])


def interval(draws, q=(2.5, 97.5)) -> tuple:
    d = np.asarray(draws, float)
    d = d[np.isfinite(d)]
    return float(np.percentile(d, q[0])), float(np.percentile(d, q[1]))


def wq(v, w, q: float) -> float:
    """Weighted quantile, inverted CDF: the smallest value whose cumulative weight reaches q of the total."""
    v, w = np.asarray(v, float), np.asarray(w, float)
    o = np.argsort(v, kind="stable")
    c = np.cumsum(w[o])
    return float(v[o][np.searchsorted(c, q * c[-1])])


def lower_median(x) -> float:
    """The median by the inverted CDF (the lower middle value for an even count): wq with equal weights at 0.5."""
    return wq(x, np.ones(len(x)), 0.5)


def tercile_weighted(values: dict, stat=lower_median, weights=None) -> float:
    """sum over terciles of weight x stat(values in the tercile); weights 1/3 each unless given; an empty tercile with weight > 0 fails."""
    w = weights or {t: 1 / 3 for t in (0, 1, 2)}
    assert all(np.asarray(values[t]).size for t in w if w[t] > 0), "a tercile with weight holds no value"
    return float(sum(w[t] * stat(values[t]) for t in sorted(w) if w[t] > 0))


def plain_median(values: dict) -> float:
    return float(np.median(np.concatenate([np.asarray(values[t], float) for t in sorted(values)])))


# ------------------------------------------------------------------------------------------ readings
def readable(b: dict) -> bool:
    return b.get("value") is not None and b.get("lo") is not None and bool(np.isfinite(b["lo"]) and np.isfinite(b["hi"]))


def compare(lo: float, hi: float, nlo: float, nhi: float) -> dict:
    """An interval against a null's interval: overlap, or which side is higher."""
    overlap = bool(lo <= nhi and nlo <= hi)
    return {"overlap": overlap, "side": "overlap" if overlap else "real T higher" if lo > nhi else "real T lower"}


def three_way(lo: float, hi: float, holds: float, refuted: float, inclusive=(False, False), labels: dict | None = None) -> str:
    """"holds", "refuted" or "not separated" (or labels[that]): an interval against two lines. When holds >= refuted (higher holds): holds if
    lo > holds, refuted if hi < refuted; when holds < refuted (lower holds) the sides flip. inclusive = (holds, refuted) makes that comparison
    >= or <=. A point reading passes lo = hi. A NaN bound is cancelled; an infinite bound is read (a ratio over 0 is a reading)."""
    if np.isnan(lo) or np.isnan(hi):
        return "cancelled"
    cmp = [(lambda a, b: a >= b) if inc else (lambda a, b: a > b) for inc in inclusive]
    if holds >= refuted:
        r = "holds" if cmp[0](lo, holds) else "refuted" if cmp[1](refuted, hi) else "not separated"
    else:
        r = "holds" if cmp[0](holds, hi) else "refuted" if cmp[1](lo, refuted) else "not separated"
    return r if labels is None else labels[r]


def gate(value, passes: bool, failing_value, failing_failed: bool, failing_input: str, identity, reason: str | None, artifact, **kw) -> dict:
    """A gate's record: ok only when the value passes and the failing input fails; the identity value or the reason there is none."""
    return {"value": value, **kw, "failing_input": {"input": failing_input, "value": failing_value}, "identity": {"value": identity, "reason": reason},
            "pass": bool(passes), "failing_input_failed": bool(failing_failed), "ok": bool(passes and failing_failed), "artifact": artifact}


def failed(gates: dict, names) -> list:
    """The named gates that are not ok; a name with no gate is a fault, not a pass."""
    assert all(n in gates for n in names), [n for n in names if n not in gates]
    return [n for n in names if not gates[n]["ok"]]


def rule(name: str, gates: dict, needs, fn) -> dict:
    """fn() read only when every gate in `needs` is ok; otherwise cancelled with the failed gates and no outcome."""
    bad = failed(gates, needs)
    return {"rule": name, "reading": "cancelled", "gates_failed": bad} if bad else {"rule": name, **fn()}


def exit_code(gates: dict, rules: dict, known_ok: bool = True, complete: bool = True) -> tuple:
    """(code, reason) by the convention above, the first that applies: 5, 3, 1, 4, 0."""
    if not complete:
        return EXIT["incomplete"], "the bank is incomplete"
    if not known_ok:
        return EXIT["known_number"], "a known number did not reproduce"
    broken = [k for k, g in gates.items() if g.get("pass") and not g.get("failing_input_failed")]
    if broken:
        return EXIT["failing_input_passed"], f"a failing input did not fail: {broken}"
    cancelled = [k for k, r in rules.items() if r.get("reading") == "cancelled"]
    if cancelled:
        return EXIT["cancelled"], f"cancelled: {cancelled}"
    return EXIT["read"], "every gate passed and every rule was read"


def grid_row(row: str, observed: str, landed: bool | None) -> str:
    """One prediction-grid line: the frozen row verbatim, the observation, and landed / missed / not read."""
    assert row.startswith("|") and row.endswith("|"), row
    return f"PREDICTION {row} observed {observed} -> {'not read' if landed is None else 'landed' if landed else 'missed'}"


def fmt(b: dict, d: int = 3) -> str:
    return f"{b['value']:.{d}f} [{b['lo']:.{d}f}, {b['hi']:.{d}f}]" if readable(b) else "not readable"


def selfcheck() -> dict:
    rng, out = np.random.default_rng(0), {}
    rows = [{"u": f"n{i // 2}", "x": float(v)} for i, v in enumerate(rng.normal(1, 1, 40))]
    b = boot_units(rows, lambda r: r["u"], median_of("x"))
    keys = sorted({r["u"] for r in rows})
    r2 = np.random.default_rng(0)
    d0 = np.median([r["x"] for i in r2.integers(0, len(keys), len(keys)) for r in rows if r["u"] == keys[i]])
    assert b["n_units"] == 20 and b["lo"] < b["value"] < b["hi"] and np.isfinite(d0)
    assert boot_units(rows, lambda r: r["u"], median_of("x"), seed=1)["lo"] != b["lo"], "the seed does not move the interval"
    j = boot_diff(rows[:20], rows[20:], lambda r: r["u"], median_of("x"))
    assert np.isfinite(j["lo"]) and j["n_units"] == 20
    out["boot"] = f"20 neurons, 2,000 draws: {fmt(b)}; another seed moves the interval"
    assert wq([3, 1, 2], [1, 1, 1], 0.5) == 2 and wq([1, 2], [1, 3], 0.5) == 2 and lower_median([1, 2, 3, 4]) == 2
    tb = tercile_boot([1, 2, 3, 4, 5, 6], [0, 0, 1, 1, 2, 2], {0: 1 / 3, 1: 1 / 3, 2: 1 / 3})
    assert abs(tb["value"] - (1 + 3 + 5) / 3) < 1e-12 and tb["lo"] <= tb["value"] <= tb["hi"]
    bm, bg = boot_matrix(np.arange(10.0), np.median), boot_groups(lambda a, b: np.median(a) / np.median(b), np.ones(5) * 2, np.ones(5))
    assert bm["lo"] < 4.5 < bm["hi"] and bg["value"] == bg["lo"] == bg["hi"] == 2 and abs(pearson([1, 2, 3], [2, 4, 6.5]) - 1) < 0.01
    assert tercile_weighted({0: [1, 2], 1: [3], 2: [5, 6, 7]}) == (1 + 3 + 6) / 3 and tercile(10) == 0 and tercile(11) == 1 and tercile(22) == 2
    out["medians"] = "weighted quantile by inverted CDF; the tercile-weighted median weights each tercile's lower median by 1/3"
    assert three_way(0.2, 0.4, 0.1, 0.0) == "holds" and three_way(-0.3, -0.1, 0.1, 0.0) == "refuted" and three_way(-0.1, 0.2, 0.1, 0.0) == "not separated"
    assert three_way(0.3, 0.3, 0.5, 0.75) == "holds" and three_way(0.8, 0.8, 0.5, 0.75) == "refuted" and three_way(0.5, 0.5, 0.5, 0.75, (True, True)) == "holds"
    assert three_way(50, 50, 50, 5, (True, False)) == "holds" and three_way(5, 5, 50, 5, (True, False)) == "not separated" and three_way(4, 12, 2, 1.2) == "holds"
    assert three_way(float("nan"), 1, 0, 1) == "cancelled" and three_way(3, float("inf"), 2, 1) == "holds" and three_way(-1, -1, 1, 0, labels={"holds": "H", "refuted": "R", "not separated": "N"}) == "R"
    assert compare(0.2, 0.3, 0.0, 0.1) == {"overlap": False, "side": "real T higher"}
    out["readings"] = "three-way readings both directions, strict and inclusive; an undefined interval is cancelled"
    g = {"a": gate(0.0, True, 1.0, True, "x", 0.0, None, []), "b": gate(0.0, True, 0.0, False, "y", None, "none", [])}
    rs = {"R1": rule("R1", g, ["a"], lambda: {"reading": "holds"}), "R2": rule("R2", g, ["b"], lambda: {"reading": "holds"})}
    assert rs["R2"]["reading"] == "cancelled" and rs["R2"]["gates_failed"] == ["b"] and rs["R1"]["reading"] == "holds"
    assert exit_code(g, rs)[0] == 1 and exit_code({"a": g["a"]}, {"R1": rs["R1"]})[0] == 0 and exit_code({"a": g["a"]}, rs)[0] == 4
    assert exit_code(g, rs, complete=False)[0] == 5 and exit_code(g, rs, known_ok=False)[0] == 3
    assert grid_row("| R1 | 0.2 | below 0 |", "0.3", True).endswith("-> landed")
    out["exits"] = "a gate whose failing input passes gives 1; a cancelled rule 4; an incomplete bank 5; a failed known number 3; else 0"
    return out
