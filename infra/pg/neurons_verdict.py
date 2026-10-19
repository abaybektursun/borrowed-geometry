"""D1 verdict (SPEC_D1 §2.3, §2.4, §6, §7, §11; DATA_CONTRACT §4): pure functions plus a CLI.

Reads only banked files: harvest `out/` directories (DATA_CONTRACT §2), explain directories (§3) and
probe scores. Writes `<out>/verdict/`.

Subcommands:
    theta       θ_s from the discovery set's shuffled-pole scores (§6.1) -> verdict/theta.json.
                Exit 3 when the θ_s gate fails (θ_s > 0.5: W1-C does not start; θ_s <= 0: no readout).
    judge-gate  positive-control accuracy on the development discovery set (§6.3 validity gate)
                -> verdict/judge_gate.json.
    unblind     Q1 classes per model and the Q2 readouts on S -> verdict/metrics.json,
                verdict/grid.md (§11), verdict/samples/. Refuses (exit 2, naming the file) unless
                the journal has a `## PREDICTIONS` heading dated before the `started_utc` of every
                confirmation manifest it is given.

Rules implemented here, by function:
    score, theta_s, theta_gate, explanation_passes, essay_rule, is_rare, job_supported,
    assign_class, wilson, cohen_kappa, single_token_suppressor            (Q1, §2.3, §6.1, §6.2)
    signed_magnitude, presence, birth, late_flags, cluster_table           (Q2 births, §2.4, B3, B4)
    p_u_value, p_u_bootstrap, p_u_rule, birth_order_test, vestigial, holm  (§6.3-§6.6, §7)
    predictions_gate                                                       (§9.3)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from datetime import date, datetime, time, timezone
from functools import lru_cache
from pathlib import Path

import numpy as np

from infra.pg.neurons_llm import read_jsonl, write_jsonl_new

GRID_STEPS = (0, 1000, 2000, 3000, 5000, 8000, 12000, 20000, 35000, 60000, 100000, 180000,
              320000, 560000, 1000000, 1413814)                       # §4.3, T_0 .. T_15
GRID_LABELS = tuple(f"T_{i}" for i in range(len(GRID_STEPS)))
T_FIRST_TRAINED = 1        # births at T_1 have only T_0 (random init) before them (§2.4)
T_LATE_HALF = 12           # T_12 = step 320k, start of the growth window (§2.4)
T_CONTROL_BEFORE = 14      # T_14, the positive control's earlier record (§2.4)
RARE_DENSITY = 50          # §2.3
THETA_PERCENTILE = 99      # §6.1
THETA_CEILING = 0.5        # §6.1: above it the corpus is too small; W1-C does not start
THETA_MIN_SCORES = 100     # a 99th percentile needs at least 100 values
ESSAY_STRONG = 0.30        # the essay's strong threshold (essay.md 637), reported only
RAW_PRESENCE = 0.3         # §2.4 raw-ratio presence reading
CTRL_GATE = 0.80           # §5 / §6.3 validity gate
PU_RG_UPPER = 0.10         # §6.3
PU_SP_LOWER = 0.20         # §6.3
VEST_LOWER = 0.5           # §6.5
DOUBLE_NEGATIVE_SPLIT = 0.8  # §7 stability split
MIN_CLUSTERS_POWERED = 200   # §7
N_BOOT = 10_000
N_PERM = 10_000
CLASSES = ("ONE", "TWO-REL", "UNREL", "UNK", "RARE")
TEST_KINDS = ("pos", "near", "distant")
STATUSES = ("never_born", "earliest", "formed_before_step_1000", "readings_disagree",
            "unmatched_in_sample_1", "late_primary")
HARVEST_FILES = {"manifest": "manifest.json", "poles": "poles.json", "vocab": "poles/vocab.json",
                 "exemplar": "poles/exemplar_a.npz", "probe": "poles/probe/scores.npz",
                 "contexts": "samples/contexts.jsonl"}
POLE_RE = re.compile(r"^L(\d{2,})N(\d+)([+-])$")
UTC = timezone.utc


# --- banked files ----------------------------------------------------------------------------

def parse_pole(pole: str) -> tuple[int, int, int]:
    """'L12N4051+' -> (12, 4051, 0); sign index 0 = positive pole, 1 = negative pole."""
    m = POLE_RE.match(pole)
    if m is None:
        raise ValueError(f"not a pole id: {pole!r}")
    return int(m.group(1)), int(m.group(2)), 0 if m.group(3) == "+" else 1


def pole_id(layer: int, neuron: int, sign_index: int) -> str:
    return f"L{layer:02d}N{neuron}{'+-'[sign_index]}"


def read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def file_sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_npz(path) -> dict:
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


@lru_cache(maxsize=None)
def layer_file(harvest: str, kind: str, layer: int) -> dict:
    """`<harvest>/<kind>/layer_XX.npz` for kind in topk, stats, snapshots/band1/stats, ..."""
    return load_npz(Path(harvest) / kind / f"layer_{layer:02d}.npz")


def pole_stats(harvest, pole: str, kind: str = "stats") -> dict:
    layer, neuron, s = parse_pole(pole)
    st = layer_file(str(harvest), kind, layer)
    sc = st["sign_counts"][neuron, s].astype(int).tolist()
    return {"max_abs": float(st["max_abs"][neuron, s]), "q99": float(st["q99"][neuron, s]),
            "q999": float(st["q999"][neuron, s]), "q9999": float(st["q9999"][neuron, s]),
            "density": int(st["density"][neuron, s]), "n_pole_tokens": int(st["n_pole_tokens"][neuron, s]),
            "same_token_frac": float(st["top_same_token_frac"][neuron, s]), "sign_counts": sc,
            "double_negative_share": sc[3] / sum(sc) if sum(sc) else 0.0}


def harvest_poles(harvest) -> list[str]:
    return read_json(Path(harvest) / HARVEST_FILES["poles"])


def probe_scores(harvest) -> tuple[dict, dict, np.ndarray, np.ndarray]:
    """(text index, pole index, max_a [T, P], min_a [T, P]) from `poles/probe/scores.npz`."""
    z = load_npz(Path(harvest) / HARVEST_FILES["probe"])
    poles = harvest_poles(harvest)
    if z["max_a"].shape[1] != len(poles):
        raise ValueError(f"{harvest}: probe has {z['max_a'].shape[1]} poles, poles.json {len(poles)}")
    return ({str(t): i for i, t in enumerate(z["text_ids"])}, {p: j for j, p in enumerate(poles)},
            z["max_a"], z["min_a"])


# --- Q1: scores, θ_s, legibility, classes (§2.3, §6.1, §6.2) ---------------------------------

def score(max_a: float, min_a: float, max_abs: float, sign_index: int) -> float:
    """§2.2: max over the text of a / corpus max|a| (positive pole); min / -max|a| (negative)."""
    if not max_abs > 0:
        raise ValueError(f"max_abs {max_abs}: a dead pole has no score")
    return float(max_a / max_abs) if sign_index == 0 else float(min_a / -max_abs)


def theta_s(shuffled_scores) -> float:
    """§6.1: the 99th percentile (numpy linear interpolation) of the shuffled-pole scores."""
    x = np.asarray(shuffled_scores, dtype=float)
    if x.size < THETA_MIN_SCORES:
        raise ValueError(f"{x.size} shuffled scores; θ_s needs at least {THETA_MIN_SCORES}")
    if not np.all(np.isfinite(x)):
        raise ValueError("non-finite shuffled score")
    return float(np.percentile(x, THETA_PERCENTILE))


def theta_gate(theta: float) -> str:
    """pass iff 0 < θ_s <= 0.5. Above 0.5 the corpus is too small (§6.1, §14). At or below 0 a
    zero-activation text would count as strong, so the readout does not count."""
    if theta <= 0:
        return "fail_floor"
    if theta > THETA_CEILING:
        return "fail_ceiling"
    return "pass"


def n_strong(scores, threshold: float) -> int:
    return int(sum(s >= threshold for s in scores))


def _five(name, scores):
    if len(scores) != 5:
        raise ValueError(f"{name}: {len(scores)} scores, the rule needs exactly 5")


def explanation_passes(pos, near, distant, theta: float) -> bool:
    """§6.1: >= 3/5 positives strong, <= 2/5 near misses strong, <= 1/5 distant texts strong."""
    for name, x in (("pos", pos), ("near", near), ("distant", distant)):
        _five(name, x)
    return (n_strong(pos, theta) >= 3 and n_strong(near, theta) <= 2
            and n_strong(distant, theta) <= 1)


def essay_rule(pos, near) -> str:
    """The essay's reading, reported beside ours and never used to decide: strong = 0.30; win if
    strong positives outnumber strong near misses, tie if equal."""
    _five("pos", pos)
    _five("near", near)
    p, q = n_strong(pos, ESSAY_STRONG), n_strong(near, ESSAY_STRONG)
    return "win" if p > q else "tie" if p == q else "lose"


def is_rare(density: int, max_abs: float) -> bool:
    """§2.3: fewer than 50 tokens with |a| >= 0.01 max|a|, or max|a| = 0."""
    return max_abs == 0 or density < RARE_DENSITY


def job_supported(job_scores, theta: float) -> bool:
    """§2.3 UNREL support clause: >= 3 of the 5 positives written from the job's sentence alone are strong."""
    _five("job_pos", job_scores)
    return n_strong(job_scores, theta) >= 3


def assign_class(rare: bool, label: str, jobs: list[dict], passes: bool,
                 job_support: dict[int, bool]) -> str:
    """§2.3. `label`, `jobs` are Agent 1's answer; `passes` is §6.1 on its explanation;
    `job_support[k]` is the support clause for job k (needed for every unrelated job of an UNREL label).
    Unrelated jobs are the jobs with related_to_others = false."""
    if rare:
        return "RARE"
    if label == "ONE" and len(jobs) == 1 and passes:
        return "ONE"
    if (label == "TWO-REL" and 2 <= len(jobs) <= 3 and all(j["related_to_others"] for j in jobs)
            and passes):
        return "TWO-REL"
    if label == "UNREL":
        unrelated = [k for k, j in enumerate(jobs) if not j["related_to_others"]]
        if len(unrelated) >= 2 and sum(job_support[k] for k in unrelated) >= 2:
            return "UNREL"
    return "UNK"


def wilson(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Wilson 95% interval for k successes in n."""
    if n <= 0 or not 0 <= k <= n:
        raise ValueError(f"wilson({k}, {n})")
    p = k / n
    den = 1 + z * z / n
    center = (p + z * z / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return float(center - half), float(center + half)


def cohen_kappa(a: list[str], b: list[str]) -> float | None:
    """Cohen's kappa between two label lists; None when chance agreement is 1 (undefined)."""
    if len(a) != len(b) or not a:
        raise ValueError("kappa needs two equal, non-empty label lists")
    labels = sorted(set(a) | set(b))
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    pe = sum((a.count(lab) / n) * (b.count(lab) / n) for lab in labels)
    return None if pe == 1 else float((po - pe) / (1 - pe))


def single_token_suppressor(vocab: dict) -> bool:
    """§2.3 banked flag: the strongest W_out·W_U entry is negative and at least twice the second."""
    entries = sorted([s for _, s in vocab["promoted"]] + [s for _, s in vocab["suppressed"]],
                     key=abs, reverse=True)
    return entries[0] < 0 and abs(entries[0]) >= 2 * abs(entries[1])


# --- Q2: presence, births, clusters (§2.4) ---------------------------------------------------

def signed_magnitude(a, sign_index: int) -> np.ndarray:
    """Activation in the pole's own direction, clipped at 0: max(a, 0) on the positive pole,
    max(-a, 0) on the negative pole. An exemplar whose activation has the other sign at a checkpoint
    contributes 0 to this pole there."""
    s = 1.0 if sign_index == 0 else -1.0
    return np.maximum(s * np.asarray(a, dtype=float), 0.0)


def presence(med, q999, max_abs) -> tuple[np.ndarray, np.ndarray]:
    """§2.4 per checkpoint: (percentile reading med >= q99.9_t, raw reading med >= 0.3 max_t).
    Both require med > 0, so a zero median is never present (a dead pole has q999 = max = 0)."""
    med, q999, max_abs = (np.asarray(x, dtype=float) for x in (med, q999, max_abs))
    alive = med > 0
    return alive & (med >= q999), alive & (med >= RAW_PRESENCE * max_abs)


def birth(present) -> int | None:
    """§2.4: the first grid index t at which the cluster is present and stays present at the next
    grid point. At the last grid point there is no next point; presence there suffices."""
    p = [bool(x) for x in present]
    for t in range(len(p)):
        if p[t] and (t == len(p) - 1 or p[t + 1]):
            return t
    return None


def late_flags(births: list[int | None]) -> list[bool]:
    """§2.4: late-born iff birth > the pole's earliest birth. An unborn cluster is not late-born."""
    defined = [b for b in births if b is not None]
    if not defined:
        return [False] * len(births)
    first = min(defined)
    return [b is not None and b > first for b in births]


def majority_matched(ranks: list[int], others: list[list[int]]) -> bool:
    """A cluster is present in the other clustering sample when one cluster there holds more than
    half of its exemplars (B4 exclusion, §8)."""
    return any(2 * len(set(ranks) & set(o)) > len(ranks) for o in others)


def cluster_table(pole: str, clusters0: list[dict], clusters1: list[dict], mag: np.ndarray,
                  q999, max_abs, q999_alt=None, max_abs_alt=None) -> list[dict]:
    """One row per sample-0 cluster of `pole`. `mag` [T, E] is the signed magnitude at the pole's
    exemplar columns (column = rank in the T_15 top-50) at every grid point; q999 and max_abs are the
    pole's stats per grid point. `*_alt` are the same stats on the 10M prefix (B2), optional."""
    if mag.shape[0] != len(GRID_STEPS):
        raise ValueError(f"{pole}: {mag.shape[0]} grid points, expected {len(GRID_STEPS)}")
    max_abs = np.asarray(max_abs, dtype=float)
    rows = []
    for c in clusters0:
        ranks = list(c["exemplar_ranks"])
        sub = mag[:, ranks]
        if not np.all(np.isfinite(sub)):
            raise ValueError(f"{pole}:c{c['c']}: non-finite exemplar activation")
        med = np.median(sub, axis=1)
        pct, raw = presence(med, q999, max_abs)
        row = {"cluster": f"{pole}:c{c['c']}", "pole": pole, "c": c["c"], "name": c["name"],
               "ranks": ranks, "med": med.tolist(), "present_pct": pct.tolist(),
               "present_raw": raw.tolist(), "birth_pct": birth(pct), "birth_raw": birth(raw),
               "matched": majority_matched(ranks, [d["exemplar_ranks"] for d in clusters1]),
               "peak_end": float(sub[-1].max())}
        if q999_alt is not None:
            row["birth_pct_alt"] = birth(presence(med, q999_alt, max_abs_alt)[0])
        rows.append(row)
    main = max(range(len(rows)), key=lambda i: (rows[i]["peak_end"], -rows[i]["c"]))
    late_pct = late_flags([r["birth_pct"] for r in rows])
    late_raw = late_flags([r["birth_raw"] for r in rows])
    late_alt = late_flags([r["birth_pct_alt"] for r in rows]) if q999_alt is not None else None
    for i, r in enumerate(rows):
        b = r["birth_pct"]
        r["is_main"] = i == main
        r["late_pct"], r["late_raw"] = late_pct[i], late_raw[i]
        if late_alt is not None:
            r["split_changed_10m"] = late_alt[i] != late_pct[i]
        r["r_at_birth"] = None if b is None else float(r["med"][b] / max_abs[b])
        ratio = np.asarray(r["med"]) / max_abs
        r["growth_last_half"] = float(ratio[-1] - ratio[T_LATE_HALF])
        if b is None:
            r["status"] = "never_born"
        elif not late_pct[i]:
            r["status"] = "earliest"
        elif b == T_FIRST_TRAINED:
            r["status"] = "formed_before_step_1000"
        elif not late_raw[i]:
            r["status"] = "readings_disagree"
        elif not r["matched"]:
            r["status"] = "unmatched_in_sample_1"
        else:
            r["status"] = "late_primary"
        r["t_before"] = b - 1 if r["status"] == "late_primary" else None
    return rows


def check_grid(grid_dirs: list) -> None:
    """The grid directories must be T_0 .. T_15 in order: each manifest's branch is stage1-step<n>."""
    if len(grid_dirs) != len(GRID_STEPS):
        raise ValueError(f"{len(grid_dirs)} grid directories, expected {len(GRID_STEPS)}")
    for g, step in zip(grid_dirs, GRID_STEPS):
        branch = read_json(Path(g) / HARVEST_FILES["manifest"])["branch"]
        if branch != f"stage1-step{step}":
            raise ValueError(f"{g}: branch {branch!r}, grid position expects stage1-step{step}")


def grid_cluster_tables(grid_dirs: list, explain: Path, b2: bool = False) -> dict[str, list[dict]]:
    """cluster_table for every pole in `explain/clusters.jsonl`, reading exemplar activations and
    stats at every grid point. Exemplar columns are the T_15 top-50 ranks (`explain/positions.npz`)."""
    check_grid(grid_dirs)
    order = read_json(explain / "positions_poles.json")
    for g in grid_dirs:
        if harvest_poles(g) != order:
            raise ValueError(f"{g}: poles.json differs from {explain / 'positions_poles.json'}")
    a = np.stack([load_npz(Path(g) / HARVEST_FILES["exemplar"])["a"] for g in grid_dirs])  # [T, P, E]
    by_pole: dict[str, dict[int, list]] = {}
    for row in read_jsonl(explain / "clusters.jsonl"):
        by_pole.setdefault(row["pole"], {})[row["sample"]] = row["clusters"]
    tables = {}
    for pole, samples in sorted(by_pole.items()):
        if set(samples) != {0, 1}:
            raise ValueError(f"{pole}: clustering samples {sorted(samples)}, need 0 and 1")
        _, _, s = parse_pole(pole)
        st = [pole_stats(g, pole) for g in grid_dirs]
        alt = [pole_stats(g, pole, "snapshots/band1/stats") for g in grid_dirs] if b2 else None
        tables[pole] = cluster_table(
            pole, samples[0], samples[1], signed_magnitude(a[:, order.index(pole), :], s),
            [x["q999"] for x in st], [x["max_abs"] for x in st],
            [x["q999"] for x in alt] if b2 else None, [x["max_abs"] for x in alt] if b2 else None)
    return tables


# --- Q2: parent test, birth order, vestigial (§6.3-§6.6) -------------------------------------

def p_u_value(A: float, a_ctrl: float) -> float:
    """§6.3: p_u = (a_ctrl - A) / (a_ctrl - 0.5), clipped to [0, 1]."""
    if not a_ctrl > 0.5:
        raise ValueError(f"a_ctrl {a_ctrl} <= 0.5: p_u is undefined")
    return float(np.clip((a_ctrl - A) / (a_ctrl - 0.5), 0.0, 1.0))


def p_u_bootstrap(cluster_acc: list[list[float]], ctrl_acc: list[float | None],
                  n_boot: int = N_BOOT, seed: int = 0) -> dict:
    """§6.3 with its 95% interval: one entry per pole of S. cluster_acc[i] lists the per-cluster
    accuracies (random decoy) of pole i's late-born clusters; ctrl_acc[i] is pole i's positive-control
    accuracy. Each draw resamples poles with replacement; clusters move with their pole and a_ctrl is
    recomputed over the same resampled poles."""
    if len(cluster_acc) != len(ctrl_acc) or not cluster_acc:
        raise ValueError("one entry per pole in both lists")
    S = np.array([sum(x) for x in cluster_acc], dtype=float)
    n = np.array([len(x) for x in cluster_acc], dtype=float)
    C = np.array([0.0 if c is None else c for c in ctrl_acc])
    m = np.array([c is not None for c in ctrl_acc], dtype=float)
    A, a_ctrl = S.sum() / n.sum(), C.sum() / m.sum()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(S), size=(n_boot, len(S)))
    n_b, m_b = n[idx].sum(1), m[idx].sum(1)
    if (n_b == 0).any() or (m_b == 0).any():
        raise ValueError("a bootstrap draw holds no late-born cluster or no control")
    A_b, a_b = S[idx].sum(1) / n_b, C[idx].sum(1) / m_b
    if (a_b <= 0.5).any():
        raise ValueError(f"{int((a_b <= 0.5).sum())} draws have a_ctrl <= 0.5: p_u is undefined")
    pu = np.clip((a_b - A_b) / (a_b - 0.5), 0.0, 1.0)
    lo, hi = np.percentile(pu, [2.5, 97.5])
    return {"A": float(A), "a_ctrl": float(a_ctrl), "point": p_u_value(A, a_ctrl),
            "ci95": [float(lo), float(hi)], "n_clusters": int(n.sum()), "n_poles": len(S),
            "n_boot": n_boot, "seed": seed,
            "p_RG": float((1 + (pu >= PU_RG_UPPER).sum()) / (1 + n_boot)),
            "p_SP": float((1 + (pu <= PU_SP_LOWER).sum()) / (1 + n_boot))}


def p_u_rule(ci95) -> str:
    """§6.3: H_RG if the upper bound < 0.10; H_SP if the lower bound > 0.20; mixed otherwise."""
    lo, hi = ci95
    if hi < PU_RG_UPPER:
        return "H_RG"
    if lo > PU_SP_LOWER:
        return "H_SP"
    return "mixed"


def birth_order_test(poles: list[tuple[list[int], int]], n_perm: int = N_PERM, seed: int = 0) -> dict:
    """§6.4. poles = [(births of the pole's born clusters, index of main)], poles with >= 2 births.
    b = share of poles whose main has the earliest birth (ties count as earliest). Null: births
    permuted within each pole, so main's birth is a uniform draw from the pole's births."""
    eligible = [(np.asarray(b), mi) for b, mi in poles if len(b) >= 2]
    if not eligible:
        raise ValueError("no pole with two or more born clusters")
    b_obs = float(np.mean([b[mi] == b.min() for b, mi in eligible]))
    rng = np.random.default_rng(seed)
    null = np.zeros(n_perm)
    for b, _ in eligible:
        null += b[rng.integers(0, len(b), size=n_perm)] == b.min()
    null /= len(eligible)
    band_hi = float(np.percentile(null, 97.5))
    return {"b": b_obs, "n_poles": len(eligible), "null_mean": float(null.mean()),
            "null_97_5": band_hi, "gap_to_null_mean": b_obs - float(null.mean()),
            "supports_main_oldest": b_obs > band_hi, "drift_share": 1 - b_obs,
            "p": float((1 + (null >= b_obs).sum()) / (1 + n_perm)), "n_perm": n_perm, "seed": seed}


def vestigial(per_pole: list[tuple[int, int]], n_boot: int = N_BOOT, seed: int = 0) -> dict:
    """§6.5. per_pole = [(non-main clusters born at or before main and shrinking, non-main born
    clusters)]. v pools over poles; the interval resamples poles."""
    k = np.array([x for x, _ in per_pole], dtype=float)
    n = np.array([y for _, y in per_pole], dtype=float)
    if n.sum() == 0:
        raise ValueError("no non-main born cluster")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(k), size=(n_boot, len(k)))
    n_b = n[idx].sum(1)
    if (n_b == 0).any():
        raise ValueError("a bootstrap draw holds no non-main cluster")
    v_b = k[idx].sum(1) / n_b
    lo, hi = np.percentile(v_b, [2.5, 97.5])
    return {"v": float(k.sum() / n.sum()), "ci95": [float(lo), float(hi)],
            "n_clusters": int(n.sum()), "label": "H_VEST" if lo > VEST_LOWER else "not H_VEST",
            "p": float((1 + (v_b <= VEST_LOWER).sum()) / (1 + n_boot)), "n_boot": n_boot, "seed": seed}


def holm(pvals: dict[str, float]) -> dict[str, float]:
    """Holm step-down adjusted p-values."""
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    out, running = {}, 0.0
    for i, (name, p) in enumerate(items):
        running = max(running, min(1.0, (len(items) - i) * p))
        out[name] = running
    return out


# --- §9.3 blind gate -------------------------------------------------------------------------

HEADING_RE = re.compile(r"^##\s+PREDICTIONS\b(.*)$", re.MULTILINE)
STAMP_RE = re.compile(r"(\d{4}-\d{2}-\d{2})(?:[T ](\d{2}):(\d{2})(?::(\d{2}))?Z?)?")


def predictions_time(journal_text: str) -> datetime | None:
    """Earliest dated `## PREDICTIONS` heading. A date without a time counts as the end of that UTC
    day, so it precedes only artifacts started on a later day."""
    times = []
    for h in HEADING_RE.finditer(journal_text):
        m = STAMP_RE.search(h.group(1))
        if m is None:
            continue
        d = date.fromisoformat(m.group(1))
        if m.group(2) is None:
            times.append(datetime.combine(d, time(23, 59, 59), tzinfo=UTC))
        else:
            times.append(datetime(d.year, d.month, d.day, int(m.group(2)), int(m.group(3)),
                                  int(m.group(4) or 0), tzinfo=UTC))
    return min(times) if times else None


def parse_utc(stamp: str) -> datetime:
    dt = datetime.fromisoformat(stamp.replace("Z", "+00:00"))
    return dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt


def refuse(message: str) -> None:
    print(f"neurons_verdict: refusing to run: {message}", file=sys.stderr)
    sys.exit(2)


def predictions_gate(journal, manifests: list) -> datetime:
    """Exit 2 unless `journal` has a dated `## PREDICTIONS` heading earlier than the started_utc of
    every manifest. Returns the PREDICTIONS time."""
    journal = Path(journal)
    if not journal.is_file():
        refuse(f"{journal}: journal not found")
    when = predictions_time(journal.read_text(encoding="utf-8"))
    if when is None:
        refuse(f"{journal}: no '## PREDICTIONS' heading carrying a date (YYYY-MM-DD[THH:MMZ])")
    if not manifests:
        refuse("no confirmation manifests given")
    for path in manifests:
        path = Path(path)
        if not path.is_file():
            refuse(f"{path}: manifest not found")
        started = read_json(path).get("started_utc")
        if started is None:
            refuse(f"{path}: no started_utc")
        if not when < parse_utc(started):
            refuse(f"{path}: started_utc {started} does not follow the PREDICTIONS entry "
                   f"({when.isoformat()}) in {journal}")
    return when


# --- CLI: θ_s (discovery) --------------------------------------------------------------------

def texts_by_pole(explain: Path) -> dict[str, dict[str, list[dict]]]:
    """{pole: {kind: [text rows in k order]}}; job_pos rows are keyed 'job_pos:<job>'."""
    out: dict[str, dict[str, list[dict]]] = {}
    for row in read_jsonl(explain / "texts.jsonl"):
        kind = row["kind"] if row["kind"] != "job_pos" else f"job_pos:{row['job']}"
        out.setdefault(row["pole"], {}).setdefault(kind, []).append(row)
    return out


def scorer(stats_dir, probe_dir):
    tix, pix, max_a, min_a = probe_scores(probe_dir)

    def sc(text_id: str, pole: str) -> float:
        _, _, s = parse_pole(pole)
        return score(max_a[tix[text_id], pix[pole]], min_a[tix[text_id], pix[pole]],
                     pole_stats(stats_dir, pole)["max_abs"], s)
    return sc


def shuffled_scores(explain: Path, sc) -> list[float]:
    shuffle = read_json(explain / "shuffle.json")["pairs"]
    return [sc(t["text_id"], shuffle[pole])
            for pole, kinds in sorted(texts_by_pole(explain).items())
            for kind in TEST_KINDS for t in kinds[kind]]


def cmd_theta(a) -> None:
    explain = Path(a.explain) / "explain"
    vals = shuffled_scores(explain, scorer(a.stats, a.probe))
    theta = theta_s(vals)
    gate = theta_gate(theta)
    out = Path(a.out) / "verdict"
    out.mkdir(parents=True, exist_ok=True)
    record = {"theta_s": theta, "gate": gate, "percentile": THETA_PERCENTILE,
              "method": "numpy.percentile linear", "n_scores": len(vals),
              "shuffled_scores_quantiles": {q: float(np.percentile(vals, q)) for q in (50, 90, 99)},
              "inputs": {"stats": str(a.stats), "probe": str(a.probe), "explain": str(explain),
                         "texts_sha256": file_sha256(explain / "texts.jsonl"),
                         "scores_sha256": file_sha256(Path(a.probe) / HARVEST_FILES["probe"])}}
    path = out / "theta.json"
    if path.exists():
        raise FileExistsError(f"{path} exists; θ_s is frozen once")
    path.write_text(json.dumps(record, indent=1))
    print(json.dumps({"theta_s": theta, "gate": gate, "file": str(path)}))
    if gate != "pass":
        sys.exit(3)


# --- CLI: judge validity gate (development discovery) ----------------------------------------

def control_accuracy(judgments: list[dict], decoy_type: str) -> dict[str, float]:
    """Per pole: mean correctness of its positive-control judgments against `decoy_type`."""
    acc: dict[str, list[bool]] = {}
    for j in judgments:
        if j["control"] and j["decoy_type"] == decoy_type:
            acc.setdefault(j["cluster"].split(":")[0], []).append(j["correct"])
    return {pole: float(np.mean(v)) for pole, v in acc.items()}


def cmd_judge_gate(a) -> None:
    judgments = read_jsonl(Path(a.explain) / "explain" / "judgments.jsonl")
    ctrl = control_accuracy(judgments, "random")
    if not ctrl:
        raise ValueError("no positive-control judgments: the validity gate cannot be read")
    hard = control_accuracy(judgments, "hard")
    a_ctrl = float(np.mean(list(ctrl.values())))
    record = {"a_ctrl": a_ctrl, "n_poles": len(ctrl), "gate": "pass" if a_ctrl >= CTRL_GATE else "fail",
              "threshold": CTRL_GATE,
              "hard_ctrl": float(np.mean(list(hard.values()))) if hard else None,
              "inputs": {"explain": str(a.explain),
                         "judgments_sha256": file_sha256(Path(a.explain) / "explain" / "judgments.jsonl")}}
    out = Path(a.out) / "verdict"
    out.mkdir(parents=True, exist_ok=True)
    path = out / "judge_gate.json"
    if path.exists():
        raise FileExistsError(f"{path} exists; the gate is read once")
    path.write_text(json.dumps(record, indent=1))
    print(json.dumps(record))


# --- CLI: unblind, Q1 ------------------------------------------------------------------------

def requests_by_id(explain: Path) -> dict[str, dict]:
    return {r["id"]: r for p in sorted((explain / "requests").glob("*.jsonl")) for r in read_jsonl(p)}


def q1_records(stats_dir, probe_dir, explain: Path, theta: float) -> list[dict]:
    sc = scorer(stats_dir, probe_dir)
    texts = texts_by_pole(explain)
    shuffle = read_json(explain / "shuffle.json")["pairs"]
    agent = {0: {}, 1: {}}
    for row in read_jsonl(explain / "explanations.jsonl"):
        agent[row["sample"]][row["pole"]] = row
    n_layers = read_json(Path(stats_dir) / HARVEST_FILES["manifest"])["n_layers"]
    vocab = read_json(Path(stats_dir) / HARVEST_FILES["vocab"])
    records = []
    for pole, a1 in sorted(agent[0].items()):
        layer, _, _ = parse_pole(pole)
        st = pole_stats(stats_dir, pole)
        rec = {"pole": pole, "layer": layer, "tercile": min(2, 3 * layer // n_layers),
               "rare": is_rare(st["density"], st["max_abs"]), "label": a1["class"],
               "n_jobs": len(a1["jobs"]), "explanation": a1["explanation"], "jobs": a1["jobs"],
               "double_negative_share": st["double_negative_share"],
               "suppressor": single_token_suppressor(vocab[pole]) if layer == n_layers - 1 else None}
        if pole in agent[1]:
            rec["label_2"], rec["n_jobs_2"] = agent[1][pole]["class"], len(agent[1][pole]["jobs"])
        if st["max_abs"] > 0:
            kinds = texts[pole]
            rec["texts"] = {k: [{"text_id": t["text_id"], "text": t["text"], "score": sc(t["text_id"], pole)}
                                for t in rows] for k, rows in kinds.items()}
            rec["shuffle_pole"] = shuffle[pole]
            rec["shuffled"] = [sc(t["text_id"], shuffle[pole]) for k in TEST_KINDS for t in kinds[k]]
        for name, th in (("class", theta), ("class_theta_minus", theta - 0.1),
                         ("class_theta_plus", theta + 0.1)):
            if st["max_abs"] == 0:
                rec[name] = "RARE"
                continue
            s = {k: [t["score"] for t in v] for k, v in rec["texts"].items()}
            passes = explanation_passes(s["pos"], s["near"], s["distant"], th)
            support = {int(k.split(":")[1]): job_supported(v, th) for k, v in s.items()
                       if k.startswith("job_pos:")}
            rec[name] = assign_class(rec["rare"], rec["label"], rec["jobs"], passes, support)
            if name == "class":
                rec["passes"], rec["job_support"] = passes, support
                rec["essay_rule"] = essay_rule(s["pos"], s["near"])
        records.append(rec)
    return records


def fractions(classes: list[str]) -> dict:
    n = len(classes)
    return {"n": n, **{c: {"k": classes.count(c), "p": classes.count(c) / n,
                           "wilson95": list(wilson(classes.count(c), n))} for c in CLASSES}}


def q1_metrics(records: list[dict]) -> dict:
    classes = [r["class"] for r in records]
    out = {"fractions": fractions(classes),
           "by_depth_tercile": {str(t): fractions([r["class"] for r in records if r["tercile"] == t])
                                for t in range(3) if any(r["tercile"] == t for r in records)},
           "band_theta_minus_0.1": fractions([r["class_theta_minus"] for r in records]),
           "band_theta_plus_0.1": fractions([r["class_theta_plus"] for r in records]),
           "essay_rule": {k: sum(r.get("essay_rule") == k for r in records) for k in ("win", "tie", "lose")},
           "single_token_suppressors": sum(bool(r["suppressor"]) for r in records)}
    dn = [r["class"] for r in records if r["double_negative_share"] >= DOUBLE_NEGATIVE_SPLIT]
    rest = [r["class"] for r in records if r["double_negative_share"] < DOUBLE_NEGATIVE_SPLIT]
    out["double_negative_ge_0.8"] = fractions(dn) if dn else {"n": 0}
    out["double_negative_lt_0.8"] = fractions(rest) if rest else {"n": 0}
    pairs = [(r["label"], r["label_2"]) for r in records if "label_2" in r]
    if pairs:
        out["kappa_label"] = cohen_kappa([x for x, _ in pairs], [y for _, y in pairs])
        out["job_count_agreement"] = float(np.mean([r["n_jobs"] == r["n_jobs_2"]
                                                    for r in records if "label_2" in r]))
        out["n_rated_twice"] = len(pairs)
    return out


def strong_rates(records: list[dict], theta: float) -> dict:
    """F2: strong rates of positives, near misses, distant and shuffled texts, with Wilson intervals."""
    out = {}
    for kind in TEST_KINDS:
        flags = [t["score"] >= theta for r in records if "texts" in r for t in r["texts"][kind]]
        out[kind] = {"k": sum(flags), "n": len(flags), "rate": sum(flags) / len(flags),
                     "wilson95": list(wilson(sum(flags), len(flags)))}
    flags = [s >= theta for r in records if "texts" in r for s in r["shuffled"]]
    out["shuffled"] = {"k": sum(flags), "n": len(flags), "rate": sum(flags) / len(flags),
                       "wilson95": list(wilson(sum(flags), len(flags)))}
    out["packing_rate_distant"] = out["distant"]["rate"]
    return out


# --- CLI: unblind, Q2 ------------------------------------------------------------------------

def judged(judgments: list[dict]) -> tuple[dict, dict]:
    """(tests {cluster: {decoy_type: [correct]}}, controls {pole: {decoy_type: [correct]}})."""
    tests: dict[str, dict[str, list[bool]]] = {}
    ctrls: dict[str, dict[str, list[bool]]] = {}
    for j in judgments:
        target = ctrls.setdefault(j["cluster"].split(":")[0], {}) if j["control"] \
            else tests.setdefault(j["cluster"], {})
        target.setdefault(j["decoy_type"], []).append(j["correct"])
    for name, group in (("cluster", tests), ("control of", ctrls)):
        for key, d in group.items():
            if len(d.get("random", [])) != 4 or len(d.get("hard", [])) != 2:
                raise ValueError(f"{name} {key}: {len(d.get('random', []))} random and "
                                 f"{len(d.get('hard', []))} hard judgments; the plan makes 4 and 2")
    return tests, ctrls


def center_birth_curve(grid_dirs: list, center_explain: Path, poles: list[str]) -> dict:
    """§2.4 (exploratory): each pole's blind-maximum sentence scored at every grid point; the first
    grid point where it reaches 0.3 of its T_15 score."""
    texts = texts_by_pole(center_explain)
    scorers = [scorer(g, g) for g in grid_dirs]
    per_pole = {}
    for pole in poles:
        tid = texts[pole]["max"][0]["text_id"]
        curve = [sc(tid, pole) for sc in scorers]
        final = curve[-1]
        first = next((t for t, v in enumerate(curve) if v >= RAW_PRESENCE * final), None) if final > 0 else None
        per_pole[pole] = {"curve": curve, "first_t": first,
                          "nondecreasing": bool(np.all(np.diff(curve) >= 0))}
    firsts = [v["first_t"] for v in per_pole.values() if v["first_t"] is not None]
    return {"per_pole": per_pole, "median_first_t": float(np.median(firsts)) if firsts else None,
            "n_reaching": len(firsts), "share_nondecreasing":
            float(np.mean([v["nondecreasing"] for v in per_pole.values()]))}


def q2_readouts(grid_dirs: list, explain: Path, gate: dict, seed: int, b2: bool,
                center_explain: Path | None) -> tuple[dict, dict]:
    tables = grid_cluster_tables(grid_dirs, explain, b2)
    poles = sorted(tables)
    rows = [r for p in poles for r in tables[p]]
    tests, ctrls = judged(read_jsonl(explain / "judgments.jsonl"))
    primary = {r["cluster"]: r for r in rows if r["status"] == "late_primary"}
    if set(tests) != set(primary):
        raise ValueError(f"judged clusters != late-born primary clusters: missing "
                         f"{sorted(set(primary) - set(tests))[:5]}, extra {sorted(set(tests) - set(primary))[:5]}")
    if set(ctrls) != set(poles):
        raise ValueError(f"poles without a positive control: {sorted(set(poles) - set(ctrls))[:5]}")
    for key, r in primary.items():
        r["acc_random"] = float(np.mean(tests[key]["random"]))
        r["acc_hard"] = float(np.mean(tests[key]["hard"]))
        r["flagged"] = sum(tests[key]["random"]) <= 1
    born = [r for r in rows if r["birth_pct"] is not None]
    m = {}
    for row in read_jsonl(explain / "clusters.jsonl"):
        m.setdefault(row["pole"], {})[row["sample"]] = len(row["clusters"])
    out = {"n_poles": len(poles), "n_clusters": len(rows),
           "status_counts": {s: sum(r["status"] == s for r in rows) for s in STATUSES},
           "share_born_T_1": sum(r["birth_pct"] == T_FIRST_TRAINED for r in born) / len(born),
           "B3_late_split_agreement": float(np.mean([r["late_pct"] == r["late_raw"] for r in born])),
           "B4_m_within_1": float(np.mean([abs(v[0] - v[1]) <= 1 for v in m.values()])),
           "B4_unmatched_share": float(np.mean([not r["matched"] for r in rows])),
           "B2_split_changed_10m": (float(np.mean([r["split_changed_10m"] for r in born])) if b2
                                    else "PENDING (run with --b2)")}
    out["pivot_more_than_half_born_T_1"] = out["share_born_T_1"] > 0.5
    if gate["gate"] == "pass":
        pu = p_u_bootstrap([[r["acc_random"] for r in tables[p] if r["cluster"] in primary] for p in poles],
                           [float(np.mean(ctrls[p]["random"])) for p in poles], N_BOOT, seed)
        pu.update(rule=p_u_rule(pu["ci95"]), valid=True,
                  underpowered=pu["n_clusters"] < MIN_CLUSTERS_POWERED)
        flagged = [r for r in primary.values() if r["flagged"]]
        hard_ctrl = float(np.mean([np.mean(ctrls[p]["hard"]) for p in poles]))
        out["p_u"] = pu
        out["flags"] = {"n_flagged": len(flagged), "share": len(flagged) / len(primary)}
        out["hard"] = {"accuracy": float(np.mean([r["acc_hard"] for r in primary.values()])),
                       "accuracy_on_flagged": (float(np.mean([r["acc_hard"] for r in flagged]))
                                               if flagged else None),
                       "ctrl_accuracy": hard_ctrl, "measurable": hard_ctrl >= CTRL_GATE}
        mig = [p for p in poles for r in tables[p] if r["is_main"] and r.get("flagged")]
        out["H_MIG"] = {"count": len(mig), "share_of_S": len(mig) / len(poles), "poles": mig}
    else:
        reason = f"judge validity gate failed: a_ctrl {gate['a_ctrl']:.3f} < {CTRL_GATE} on the development discovery set"
        out["p_u"] = out["hard"] = out["H_MIG"] = out["flags"] = {"valid": False, "reason": reason}
    order, vest = [], []
    for p in poles:
        main = next(r for r in tables[p] if r["is_main"])
        if main["birth_pct"] is None:
            continue
        b = [r for r in tables[p] if r["birth_pct"] is not None]
        order.append(([r["birth_pct"] for r in b], b.index(main)))
        nonmain = [r for r in b if not r["is_main"]]
        vest.append((sum(r["birth_pct"] <= main["birth_pct"] and r["growth_last_half"] < 0 for r in nonmain),
                     len(nonmain)))
    out["birth_order"] = birth_order_test(order, N_PERM, seed)
    out["vestigial"] = vestigial(vest, N_BOOT, seed)
    late_r = [primary[k]["r_at_birth"] for k in primary]
    out["r_at_birth"] = {"median_late_primary": float(np.median(late_r)) if late_r else None,
                         "median_all_born": float(np.median([r["r_at_birth"] for r in born]))}
    out["center_birth_curve"] = (center_birth_curve(grid_dirs, center_explain, poles)
                                 if center_explain is not None else "PENDING (run with --center-texts)")
    return out, tables


# --- CLI: unblind, samples and grid ----------------------------------------------------------

def q1_samples(records: list[dict], requests: dict) -> list[dict]:
    """One passing and one failing pole per class (§10), or a line saying none exists."""
    out = []
    for cls in CLASSES:
        for which, want in (("passing", True), ("failing", False)):
            hit = next((r for r in records if r["class"] == cls and r.get("passes") is want), None)
            if hit is None:
                out.append({"class": cls, "which": which, "pole": None, "note": "no such pole in the data"})
                continue
            out.append({"class": cls, "which": which, **hit,
                        "explainer_saw": requests[f"explainer:{hit['pole']}:0"]["user"]})
    return out


def q2_samples(explain: Path, tables: dict) -> list[dict]:
    """One correct and one wrong judgment, for tests and for controls, with the judge's text, the
    truth and the cluster's birth table."""
    requests = requests_by_id(explain)
    rows = {r["cluster"]: r for t in tables.values() for r in t}
    out = []
    judgments = read_jsonl(explain / "judgments.jsonl")
    for control in (False, True):
        for correct in (True, False):
            j = next((x for x in judgments if x["control"] is control and x["correct"] is correct), None)
            if j is None:
                out.append({"control": control, "correct": correct, "note": "no such judgment in the data"})
                continue
            out.append({**j, "judge_saw": requests[j["id"]]["user"], "birth_table": rows[j["cluster"]]})
    return out


def fmt_ci(ci) -> str:
    return f"[{ci[0]:.3f}, {ci[1]:.3f}]"


def grid_markdown(metrics: dict) -> str:
    q1, q2 = metrics.get("q1", {}), metrics.get("q2")
    pend = "PENDING (no Q2 input)"
    if q2 is None:
        pu = bo = ve = mig = rc = hard = cb = (pend, pend)
    else:
        p = q2["p_u"]
        pu = ((f"p_u = {p['point']:.3f} {fmt_ci(p['ci95'])}; A = {p['A']:.3f}, a_ctrl = {p['a_ctrl']:.3f}, "
               f"{p['n_clusters']} clusters" + (" (underpowered)" if p["underpowered"] else ""), p["rule"])
              if p.get("valid") else (p["reason"], "not valid"))
        b = q2["birth_order"]
        bo = (f"b = {b['b']:.3f}; null mean {b['null_mean']:.3f}, 97.5th {b['null_97_5']:.3f}; "
              f"p = {b['p']:.4f}; {b['n_poles']} poles",
              "main oldest (above band)" if b["supports_main_oldest"] else "drift (inside band)")
        v = q2["vestigial"]
        ve = (f"v = {v['v']:.3f} {fmt_ci(v['ci95'])}; {v['n_clusters']} clusters", v["label"])
        m = q2["H_MIG"]
        mig = ((f"{m['count']} poles ({m['share_of_S']:.3f} of S)", "count") if "count" in m
               else (m["reason"], "not valid"))
        r = q2["r_at_birth"]
        rc = (f"median r: late-born {r['median_late_primary']}, all born {r['median_all_born']:.3f}",
              "exploratory")
        h = q2["hard"]
        hard = ((f"accuracy {h['accuracy']:.3f}; on flagged {h['accuracy_on_flagged']}; "
                 f"control {h['ctrl_accuracy']:.3f}", "measurable" if h["measurable"] else "not measurable")
                if "accuracy" in h else (h["reason"], "not valid"))
        c = q2["center_birth_curve"]
        cb = ((c, "PENDING") if isinstance(c, str) else
              (f"median first grid index {c['median_first_t']}; nondecreasing share "
               f"{c['share_nondecreasing']:.3f}", "exploratory"))
    q1_text = "; ".join(f"{k}: " + ", ".join(f"{cls} {v['fractions'][cls]['p']:.3f} "
                                               f"{fmt_ci(v['fractions'][cls]['wilson95'])}" for cls in CLASSES)
                        for k, v in sorted(q1.items())) or "PENDING (no Q1 input)"
    lines = ["# D1 prediction grid (SPEC_D1 §11), filled once", "",
             f"PREDICTIONS entry: {metrics['predictions_utc']}. θ_s = {metrics['theta']['theta_s']:.4f} "
             f"(gate {metrics['theta']['gate']}). Judge validity gate: "
             f"{metrics['judge_gate']['gate'] if metrics['judge_gate'] else 'not given'}. "
             f"Holm-adjusted p: {json.dumps(metrics['holm'])}.", "",
             "| readout | H_RG predicts | H_SP predicts | H_VEST predicts | observed | label |",
             "|---|---|---|---|---|---|",
             f"| `p_u` (§6.3) | upper bound < 0.10 | lower bound > 0.20 | — | {pu[0]} | {pu[1]} |",
             f"| `b` birth order (§6.4) | above the permutation band | inside it | main not earliest in many poles | {bo[0]} | {bo[1]} |",
             f"| `v` vestigial (§6.5) | low | — | lower bound > 0.5 | {ve[0]} | {ve[1]} |",
             f"| H_MIG count (§6.6) | ≈ 0 | some | — | {mig[0]} | {mig[1]} |",
             f"| `r(c)` at birth (exploratory) | median well below 1 | no prediction | — | {rc[0]} | {rc[1]} |",
             f"| hard-decoy accuracy (secondary) | far above 0.5 | near 0.5 on flagged clusters | — | {hard[0]} | {hard[1]} |",
             f"| Q1 fractions (descriptive) | in the essay's regime with stated thresholds | — | — | {q1_text} | descriptive |",
             f"| center birth curve (exploratory) | monotone, early for ONE poles | — | — | {cb[0]} | {cb[1]} |",
             ""]
    return "\n".join(lines)


def cmd_unblind(a) -> None:
    q1_args = [(k, *v.split(",")) for k, v in (x.split("=", 1) for x in a.q1)]
    grid = a.q2_grid.split(",") if a.q2_grid else None
    if not q1_args and grid is None:
        raise ValueError("give --q1 and/or --q2-grid")
    if (grid is None) != (a.q2_explain is None) or (grid is not None and a.judge_gate is None):
        raise ValueError("--q2-grid, --q2-explain and --judge-gate go together")
    manifests = [Path(probe) / HARVEST_FILES["manifest"] for _, _, probe, _ in q1_args]
    manifests += [Path(e) / "explain" / "manifest.json" for _, _, _, e in q1_args]
    if grid is not None:
        manifests += [Path(g) / HARVEST_FILES["manifest"] for g in grid]
        manifests.append(Path(a.q2_explain) / "explain" / "manifest.json")
    if a.center_texts:
        manifests.append(Path(a.center_texts) / "explain" / "manifest.json")
    when = predictions_gate(a.journal, manifests)
    theta_rec = read_json(a.theta)
    if theta_rec["gate"] != "pass":
        refuse(f"{a.theta}: θ_s gate is {theta_rec['gate']}; the instrument does not run")
    gate = read_json(a.judge_gate) if a.judge_gate else None
    out = Path(a.out) / "verdict"
    if (out / "metrics.json").exists():
        raise FileExistsError(f"{out / 'metrics.json'} exists; the grid is filled once")
    metrics = {"created_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
               "predictions_utc": when.isoformat(), "gated_manifests": [str(m) for m in manifests],
               "theta": theta_rec, "judge_gate": gate, "q1": {}}
    samples = {}
    for key, stats, probe, explain in q1_args:
        e = Path(explain) / "explain"
        recs = q1_records(stats, probe, e, theta_rec["theta_s"])
        metrics["q1"][key] = {**q1_metrics(recs), "strong_rates": strong_rates(recs, theta_rec["theta_s"]),
                              "inputs": {"stats": stats, "probe": probe, "explain": explain,
                                         "explanations_sha256": file_sha256(e / "explanations.jsonl"),
                                         "texts_sha256": file_sha256(e / "texts.jsonl"),
                                         "scores_sha256": file_sha256(Path(probe) / HARVEST_FILES["probe"])}}
        samples[f"q1_{key}"] = q1_samples(recs, requests_by_id(e))
    pvals = {}
    if grid is not None:
        e = Path(a.q2_explain) / "explain"
        center = Path(a.center_texts) / "explain" if a.center_texts else None
        q2, tables = q2_readouts(grid, e, gate, a.seed, a.b2, center)
        q2["inputs"] = {"grid": grid, "explain": a.q2_explain,
                        "judgments_sha256": file_sha256(e / "judgments.jsonl"),
                        "clusters_sha256": file_sha256(e / "clusters.jsonl")}
        metrics["q2"] = q2
        samples["q2_parent"] = q2_samples(e, tables)
        samples["q2_births"] = [r for t in tables.values() for r in t]
        pvals["b"] = q2["birth_order"]["p"]
        pvals["v"] = q2["vestigial"]["p"]
        if q2["p_u"].get("valid") and q2["p_u"]["rule"] != "mixed":
            pvals["p_u"] = q2["p_u"]["p_RG" if q2["p_u"]["rule"] == "H_RG" else "p_SP"]
    metrics["holm"] = holm(pvals)
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in samples.items():
        write_jsonl_new(out / "samples" / f"{name}.jsonl", rows)
    (out / "grid.md").write_text(grid_markdown(metrics))
    (out / "metrics.json").write_text(json.dumps(metrics, indent=1, default=float))
    print(out / "grid.md")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="neurons_verdict")
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("theta", help="θ_s from the discovery set (§6.1)")
    t.add_argument("--stats", required=True, help="harvest out/ with stats/ (corpus max|a|)")
    t.add_argument("--probe", required=True, help="harvest out/ with poles/probe/scores.npz")
    t.add_argument("--explain", required=True, help="directory holding explain/")
    t.add_argument("--out", required=True)
    j = sub.add_parser("judge-gate", help="positive-control accuracy on the development discovery set")
    j.add_argument("--explain", required=True)
    j.add_argument("--out", required=True)
    u = sub.add_parser("unblind", help="classes, p_u, b, v, H_MIG, grid (§6, §11)")
    u.add_argument("--journal", required=True)
    u.add_argument("--theta", required=True, help="verdict/theta.json from the discovery set")
    u.add_argument("--judge-gate", help="verdict/judge_gate.json (required with --q2-grid)")
    u.add_argument("--q1", action="append", default=[], metavar="KEY=STATS,PROBE,EXPLAIN")
    u.add_argument("--q2-grid", help="comma-separated harvest out/ dirs T_0..T_15")
    u.add_argument("--q2-explain", help="directory holding explain/ for S")
    u.add_argument("--b2", action="store_true", help="recompute births on snapshots/band1 (10M)")
    u.add_argument("--center-texts", help="directory holding explain/texts.jsonl for the center curve")
    u.add_argument("--seed", type=int, required=True)
    u.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    {"theta": cmd_theta, "judge-gate": cmd_judge_gate, "unblind": cmd_unblind}[a.cmd](a)


if __name__ == "__main__":
    main()
