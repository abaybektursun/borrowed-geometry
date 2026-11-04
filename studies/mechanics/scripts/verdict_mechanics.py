"""MECHANICS verdict (studies/mechanics/SPEC_mechanics.md §3, §4, §5 and the amendments and freeze decisions). The builder wrote the bank reader
and the gate readers; the analyst wrote the lines, R1 to R5, the predictions grid, the exit codes and the failing inputs. Offline: numpy on the
banked files only. The bank <out>/ is written by infra/aws_pg/jobs/mechanics_screen.py (BUILD_NOTES_mechanics.md):
  metrics.json             gates {known_activation, identity, scale, ablation_identity, detector, samples}; selection {lines, counts, family_sizes};
                           heads {top, random_bottom_half}; narrow; signatures (n_finite, median, p999 per key).
  signatures.npz           [L, W]: s (float32, NaN = excluded), valid (bool), E, E_null, E_early, E_early_null, E_abl, E_rand, E_neg, P, P_null, T,
                           T_null, U, U_null, R, R_nat, exceed_nat, F, w_norm, wu_mean, wu_std_ratio, wu_skew, wu_kurtosis, wu_mean_eff,
                           wu_std_ratio_eff, wu_skew_eff, wu_kurtosis_eff, D_rep, D_A, D_B, D_rep_abl, D_rep_rand, D_rep_neg (D_* in a units; E, P, R
                           in units of s; T, U, F ratios); [L, W, 8]: bins_rep, bins_A, bins_B (bin mean / s).
  heads.npz                score (prefix), copy, repeated, A [L, H] float64; top (induction) [<=8, 2], negative [<=8, 2], random [8, 2] int64 (layer,
                           head); copy_rand_ids [32].
  families.json            lines {E, P, T, U, F}; counts; families {induction, position, token, prevtoken, first, unexpected, random: [[layer, neuron]]}.
  flagged.npz              layer, neuron [n]; posmean_rep, posmean_A, posmean_B, posabs_A [n, 2 half] (mean a, mean |a| per position); idmean, prevmean
                           [n, K] (mean a per narrow id and per previous id); narrow_ids, id_count, prev_count [K]; member [n, 7] bool; families [7].
  contexts/flags.npz       pole [m] str, layer, neuron, sign (0 = +, 1 = -) [m]; tok [m, 50] int64 (-1 empty), a [m, 50] float32, repeat [m, 50] int8
                           (1 flagged, 0 not, -1 empty slot).
  contexts/<pole>.jsonl    one line per context: pole, layer, neuron, sign, families, rank, tok, doc, pos, before, token, after, a, marked_id,
                           window_ids (the 2 half tokens ending at the marked token), repeat.
  samples/mechanics.jsonl  kind sequence (10), natural (2), pole (5).

Lines (frozen; the verdict recomputes them from signatures.npz, it does not take the job's): E, P above max(the null's 99.9th percentile over the
valid neurons, 0.2); T, U above max(that percentile, 0.10); F >= 3; unexpected = R >= 0.3 and none of E, P, T, U, F above its line (SPEC §4 R1,
freeze decision 13, amendment 7). The job applies only E's floor, so its position, token and prevtoken families can hold neurons under the frozen
lines; every rule here uses the frozen lines. --floors bank uses the bank's own plan floors instead and is refused unless the bank is a dry run
(metrics t == "dry"): it exists to show on the tiny model that the rules can read both ways.
Rules: R1 N_ind = neurons with E above the line (>= 50 holds, < 5 refuted). R2 median E_abl / E over the top 100 neurons above the E line (<= 0.5
holds, >= 0.75 refuted, read on the point median; interval reported). R3 median repeat rate (+ pole, the 50 banked contexts) of the top 100 induction
family members above the frozen E line over the matched random family's median; interval above 2 holds, below 1.2 refuted. R4 share of audited poles
with any flag, not understood (249) minus understood (351), bootstrap over the 300 neurons; above 0 holds, below 0 refuted. R5 coherent share of the
reader's induction sets minus the matched random sets from <bank>/reader/labels.json (reader_verdict.py); below -0.15 holds, above 0 refuted;
PENDING without the file (--floors bank: <bank>/reader_floors_bank/labels.json; the floors of the labels must match). Bootstrap: 2,000 draws, seed 0, percentile interval 2.5 to 97.5 by the inverted CDF (an order statistic: an infinite
ratio draw stays infinite instead of making the interpolation NaN).
Gates: every rule is cancelled if any gate fails (the stricter reading of freeze decision 15, which names R1 and R2 for the detector: R3 to R5 also
select by E). Exit: 0 every rule read; 4 a rule cancelled, not read or PENDING; 5 an incomplete bank; 1 a failing input that does not fail; 3 the
known activation gate fails (studies/instruments SPEC §8 codes). A failing-input run exits 3 (known gate) or 4 when its input fails as it must.

    python3 -I studies/mechanics/scripts/verdict_mechanics.py --bank <out> [--audit inputs/audit_poles.json] [--labels <out>/reader/labels.json]
                                                               [--floors frozen|bank] [--failing-input <name>]
    # writes <out>/verdict_mechanics.json (failing inputs: <out>/failing_input/<name>.json; --floors bank: the same names with _floors_bank)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import subprocess

import numpy as np

REPO = pathlib.Path(__file__).resolve().parents[3]
SIG_2D = ("s", "valid", "E", "E_null", "E_early", "E_early_null", "E_abl", "E_rand", "E_neg", "P", "P_null", "T", "T_null", "U", "U_null", "R", "R_nat",
          "exceed_nat", "F", "w_norm", "wu_mean", "wu_std_ratio", "wu_skew", "wu_kurtosis", "wu_mean_eff", "wu_std_ratio_eff", "wu_skew_eff",
          "wu_kurtosis_eff", "D_rep", "D_A", "D_B", "D_rep_abl", "D_rep_rand", "D_rep_neg")
SIG_3D = ("bins_rep", "bins_A", "bins_B")
FAMILIES = ("induction", "position", "token", "prevtoken", "first", "unexpected", "random")
GATES = ("known_activation", "identity", "scale", "ablation_identity", "detector", "samples")
GATES_WITH_FAILING = ("known_activation", "identity", "ablation_identity", "detector")
KNOWN_GATES = ("known_activation",)
SAMPLES_WANT = {"sequence": 10, "natural": 2, "pole": 5}
REQUIRED = ("metrics.json", "signatures.npz", "heads.npz", "families.json", "flagged.npz", "contexts/flags.npz")
# --failing-input name -> the gate it must fail (the job records each failing input's value beside the gate), or the rule it must refute
FAILING = {"known_next_pole": "known_activation", "identity_one_neuron": "identity", "ablation_all_heads_one_layer": "ablation_identity",
           "detector_shuffled": "detector", "samples_missing": "samples", "R1_null_swap": "R1", "R3_flags_permuted": "R3"}
FAILING_MUST = {"R1": ("refuted",), "R3": ("not separated", "refuted")}
FLOORS = {"E": 0.2, "P": 0.2, "T": 0.10, "U": 0.10}       # SPEC §4 R1; freeze decision 13
NULL_Q, F_LINE, R_LINE = 0.999, 3.0, 0.3                   # SPEC §4; amendment 7; SPEC §2 (unexpected)
N_TOP, N_BOOT, SEED = 100, 2000, 0
R1_HOLD, R1_REFUTE = 50, 5
R2_HOLD, R2_REFUTE = 0.5, 0.75
R3_HOLD, R3_REFUTE = 2.0, 1.2
R5_HOLD, R5_REFUTE = -0.15, 0.0
AUDIT = REPO / "studies/mechanics/inputs/audit_poles.json"
FLAG_KEYS = ("E", "P", "T", "U", "F", "unexpected")
PRED = {"N_ind": (200, 50, 1000), "R2": (0.4, 0.2, 0.7), "R3": (4.0, 2.0, 10.0), "share_R": (0.15, 0.05, 0.40), "N_unexpected": (2000, 200, 20000),
        "R4": (0.10, 0.00, 0.25), "R5": (-0.15, -0.30, 0.00), "N_F": (300, 50, 2000)}


def sha256(p) -> str:
    return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()


def check_complete(out: pathlib.Path) -> list:
    miss = [f"{f} absent" for f in REQUIRED if not (out / f).exists()]
    if (out / "metrics.json").exists():
        st = json.loads((out / "metrics.json").read_text())["status"]
        if st != "done":
            miss.append(f"metrics.json status {st!r}, not 'done'")
    return miss


def load_bank(out) -> dict:
    out = pathlib.Path(out)
    m = json.loads((out / "metrics.json").read_text())
    assert m["status"] == "done", f"the job has not finished: {m['status']}"
    L, W, H = m["n_layers"], m["width"], m["n_heads"]
    with np.load(out / "signatures.npz") as z:
        sig = {k: z[k] for k in z.files}
    assert sorted(sig) == sorted(SIG_2D + SIG_3D), sorted(set(sig) ^ set(SIG_2D + SIG_3D))
    assert all(sig[k].shape == (L, W) for k in SIG_2D) and all(sig[k].shape[:2] == (L, W) and sig[k].ndim == 3 for k in SIG_3D)
    with np.load(out / "heads.npz") as z:
        heads = {k: z[k] for k in z.files}
    assert heads["score"].shape == heads["copy"].shape == (L, H) and heads["top"].shape[1] == heads["negative"].shape[1] == heads["random"].shape[1] == 2
    assert (heads["copy"][tuple(heads["top"].T)] > 0).all() and (heads["copy"][tuple(heads["negative"].T)] < 0).all()
    fam = json.loads((out / "families.json").read_text())
    assert tuple(fam["families"]) == FAMILIES and sorted(fam["lines"]) == ["E", "F", "P", "T", "U"]
    with np.load(out / "flagged.npz") as z:
        flagged = {k: z[k] for k in z.files}
    n = len(flagged["layer"])
    assert flagged["member"].shape == (n, len(FAMILIES)) and tuple(flagged["families"]) == FAMILIES
    with np.load(out / "contexts" / "flags.npz") as z:
        flags = {k: z[k] for k in z.files}
    assert flags["repeat"].shape == flags["tok"].shape == flags["a"].shape and len(flags["pole"]) == 2 * n
    return {"metrics": m, "sig": sig, "heads": heads, "families": fam, "flagged": flagged, "flags": flags, "out": out}


def gate_samples(out) -> dict:
    p = pathlib.Path(out) / "samples" / "mechanics.jsonl"
    if not p.exists():
        return {"pass": False, "reason": "samples/mechanics.jsonl missing: every rule cancelled"}
    kinds = {k: 0 for k in SAMPLES_WANT}
    for line in p.read_text().splitlines():
        kinds[json.loads(line)["kind"]] += 1
    return {"pass": kinds == SAMPLES_WANT, "lines": kinds, "want": SAMPLES_WANT}


def read_gate(bank: dict, name: str, failing: bool = False) -> bool:
    """A gate's pass, recomputed from its recorded value against its recorded line; failing=True reads the recorded failing input instead."""
    g = bank["metrics"]["gates"][name]
    if name in ("known_activation", "identity", "ablation_identity"):
        v = g["failing_input"]["value"] if failing else g["value"]
        return bool(v <= g["tol"])
    if name == "detector":
        r = g["failing_input"] if failing else g
        return bool(r["score"] >= g["line"] and r["E_top"] > 0)
    if name == "samples":
        assert not failing, "the samples gate's failing input is a bank without the file (gate_samples on it)"
        return gate_samples(bank["out"])["pass"]
    if name == "scale":
        assert not failing, "the scale gate has no failing input"
        return bool(g["pass"] and g["nan_at_excluded"])
    raise KeyError(name)


# ------------------------------------------------------------------------------------------ lines, flags, statistics
def lines(sig: dict, floors: dict) -> dict:
    v = sig["valid"].astype(bool)
    ln = {k: max(float(np.quantile(sig[f"{k}_null"][v], NULL_Q)), floors.get(k, -np.inf)) for k in "EPTU"}
    ln["F"] = F_LINE
    return ln


def flag_masks(sig: dict, ln: dict) -> dict:
    v = sig["valid"].astype(bool)
    f = {k: v & (sig[k] > ln[k]) for k in "EPTU"}
    f["F"] = v & (sig["F"] >= ln["F"])
    known = f["E"] | f["P"] | f["T"] | f["U"] | f["F"]
    f["unexpected"] = v & (sig["R"] >= R_LINE) & ~known
    f["any"] = known | f["unexpected"]
    return f


def boot(stat, *groups) -> dict:
    """stat(*groups) and its interval: each group's rows resampled independently, N_BOOT draws, default_rng(SEED)."""
    rng = np.random.default_rng(SEED)
    point = float(stat(*groups))
    d = np.array([stat(*[g[rng.integers(0, len(g), len(g))] for g in groups]) for _ in range(N_BOOT)], np.float64)
    ok = d[~np.isnan(d)]
    return {"value": point, "lo": float(np.percentile(ok, 2.5, method="inverted_cdf")), "hi": float(np.percentile(ok, 97.5, method="inverted_cdf")),
            "n": [len(g) for g in groups], "n_nan_draws": int(d.size - ok.size), "n_boot": N_BOOT, "seed": SEED}


def ratio(a: float, b: float) -> float:
    """a / b with b = 0 -> inf when a > 0, NaN when a = 0 (an undefined ratio, reported as such)."""
    return float(a / b) if b != 0 else (float("inf") if a > 0 else float("nan"))


def iv(d: dict) -> str:
    return f"{d['value']:.4g} [{d['lo']:.4g}, {d['hi']:.4g}]"


def cells_of(mask, score, cap=None) -> list:
    """(layer, neuron) of the cells in mask by score descending (stable), at most cap."""
    W = mask.shape[1]
    idx = np.flatnonzero(mask.ravel())
    idx = idx[np.argsort(-score.ravel()[idx], kind="stable")][:cap]
    return [(int(i // W), int(i % W)) for i in idx]


# ------------------------------------------------------------------------------------------ rules
def rule_R1(bank: dict, ln: dict, fl: dict) -> dict:
    sig, top = bank["sig"], bank["heads"]["top"]
    v = sig["valid"].astype(bool)
    n_ind = int(fl["E"].sum())
    hist = fl["E"].sum(1).astype(int).tolist()
    head_layers = [int(x) for x in top[:, 0]]
    first = min(head_layers) if head_layers else None
    at_or_after = int(fl["E"][first:].sum()) if first is not None else None
    reading = "holds" if n_ind >= R1_HOLD else "refuted" if n_ind < R1_REFUTE else "not separated"
    return {"N_ind": n_ind, "line": ln["E"], "N_null_above_line": int((v & (sig["E_null"] > ln["E"])).sum()),
            "N_early_above_line": int((v & (sig["E_early"] > ln["E"])).sum()), "N_early_null_above_line": int((v & (sig["E_early_null"] > ln["E"])).sum()),
            "layer_histogram": hist, "top_heads": [[int(a), int(b)] for a, b in top], "top_head_layers": head_layers, "first_head_layer": first,
            "share_at_or_after_first_head_layer": (at_or_after / n_ind) if n_ind and first is not None else None,
            "rule": f"N_ind >= {R1_HOLD} holds; < {R1_REFUTE} refuted; otherwise not separated (the MLP of layer l reads the attention of layer l, so "
                    "'after the first head' counts layers >= its layer)", "reading_if_read": reading}


def rule_R2(bank: dict, fl: dict) -> dict:
    sig = bank["sig"]
    cells = cells_of(fl["E"], sig["E"], N_TOP)
    out = {"n": len(cells), "rule": f"median of E_abl / E over the top {N_TOP} neurons above the E line: <= {R2_HOLD} holds, >= {R2_REFUTE} refuted, "
                                    "otherwise not separated (read on the point median; amendment 9: the token route through the top 8 heads only)"}
    if not cells:
        return {**out, "reading_if_read": "not read: no neuron above the E line"}
    ix = tuple(np.array(cells).T)
    E = sig["E"][ix].astype(np.float64)
    r = {k: sig[k][ix].astype(np.float64) / E for k in ("E_abl", "E_rand", "E_neg")}
    assert np.isfinite(r["E_abl"]).all(), "a non-finite E_abl / E among the top neurons"
    med = lambda x: float(np.median(x))
    d = boot(med, r["E_abl"])
    reading = "holds" if d["value"] <= R2_HOLD else "refuted" if d["value"] >= R2_REFUTE else "not separated"
    return {**out, "median_ratio": d, "random_heads": boot(med, r["E_rand"]), "negative_copy_heads": boot(med, r["E_neg"]),
            "min_E_among_top": float(E.min()), "reading_if_read": reading}


def repeat_rates(flags: dict, cells: list, sign: int, rep=None) -> np.ndarray:
    rep = flags["repeat"] if rep is None else rep
    row = {(int(a), int(b), int(s)): i for i, (a, b, s) in enumerate(zip(flags["layer"], flags["neuron"], flags["sign"]))}
    out = []
    for L, k in cells:
        x = rep[row[(L, k, sign)]]
        n = int((x >= 0).sum())
        assert n > 0, (L, k, sign, "no banked context")
        out.append((x == 1).sum() / n)
    return np.array(out, np.float64)


def rule_R3(bank: dict, fl: dict, permute: bool = False) -> dict:
    sig, flags, fam = bank["sig"], bank["flags"], bank["families"]["families"]
    ind = [tuple(c) for c in fam["induction"] if fl["E"][c[0], c[1]]]
    ind = sorted(ind, key=lambda c: -sig["E"][c])[:N_TOP]
    rnd = [tuple(c) for c in fam["random"]]
    out = {"n_induction": len(ind), "n_random": len(rnd), "n_induction_family": len(fam["induction"]),
           "rule": f"median repeat rate (+ pole, its banked contexts) of the top {N_TOP} induction-family neurons above the frozen E line over the matched "
                   f"random family's median; interval above {R3_HOLD} holds, below {R3_REFUTE} refuted, otherwise not separated"}
    if not ind or not rnd:
        return {**out, "reading_if_read": "not read: no induction neuron above the E line" if not ind else "not read: no random neuron"}
    rep = flags["repeat"]
    if permute:   # failing input: the flags of every filled slot of these neurons' + poles permuted together, default_rng(SEED)
        row = {(int(a), int(b), int(s)): i for i, (a, b, s) in enumerate(zip(flags["layer"], flags["neuron"], flags["sign"]))}
        rows = sorted({row[(L, k, 0)] for L, k in ind + rnd})
        rep = rep.copy()
        sub = rep[rows]
        filled = sub >= 0
        sub[filled] = sub[filled][np.random.default_rng(SEED).permutation(int(filled.sum()))]
        rep[rows] = sub
        out["failing_input"] = "repeat flags permuted over every filled slot of the induction and random + poles, default_rng(0)"
    ri, rr = repeat_rates(flags, ind, 0, rep), repeat_rates(flags, rnd, 0, rep)
    st = lambda a, b: ratio(np.median(a), np.median(b))
    d = boot(st, ri, rr)
    assert not np.isnan(d["value"]), ("both medians are 0: the ratio is undefined", out)
    reading = "holds" if d["lo"] > R3_HOLD else "refuted" if d["hi"] < R3_REFUTE else "not separated"
    beside = {}
    for sg, name in ((1, "minus_pole"),):
        a, b = repeat_rates(flags, ind, sg, rep), repeat_rates(flags, rnd, sg, rep)
        beside[name] = boot(st, a, b)
    med = lambda a: float(np.median(a))
    return {**out, "ratio": d, "median_induction": boot(med, ri), "median_random": boot(med, rr), "beside": beside, "reading_if_read": reading}


def read_audit(path: pathlib.Path, shape: tuple) -> list:
    A = json.loads(path.read_text())
    P = A["poles"]
    assert len(P) == 600 and len({(p["layer"], p["index"]) for p in P}) == 300, (len(P), "the audit join is 600 poles on 300 neurons")
    assert sum(p["understood"] for p in P) == 351, "R4's groups are 351 understood and 249 not understood poles (amendment 4)"
    assert all(0 <= p["layer"] < shape[0] and 0 <= p["index"] < shape[1] for p in P), (path, "an audited neuron is outside the bank's shape")
    return P


def rule_R4(bank: dict, fl: dict, poles: list) -> dict:
    v = bank["sig"]["valid"].astype(bool)
    neurons = sorted({(p["layer"], p["index"]) for p in poles})
    excl = [c for c in neurons if not v[c]]
    neurons = [c for c in neurons if v[c]]
    col = {c: i for i, c in enumerate(neurons)}
    keys = ("any",) + FLAG_KEYS
    # per neuron: [n not-understood poles, n understood poles, then per key: flagged not-understood poles, flagged understood poles]
    X = np.zeros((len(neurons), 2 + 2 * len(keys)), np.float64)
    for p in poles:
        c = (p["layer"], p["index"])
        if c not in col:
            continue
        g = 1 if p["understood"] else 0
        X[col[c], g] += 1
        for j, k in enumerate(keys):
            X[col[c], 2 + 2 * j + g] += float(fl[k][c])
    share = lambda Y, j, g: Y[:, 2 + 2 * j + g].sum() / Y[:, g].sum()
    d = boot(lambda Y: share(Y, 0, 0) - share(Y, 0, 1), X)
    per = {k: {"not_understood": float(share(X, j, 0)), "understood": float(share(X, j, 1)),
               "difference": boot(lambda Y, j=j: share(Y, j, 0) - share(Y, j, 1), X)} for j, k in enumerate(keys) if k != "any"}
    reading = "holds" if d["lo"] > 0 else "refuted" if d["hi"] < 0 else "not separated"
    return {"difference": d, "share_not_understood": boot(lambda Y: share(Y, 0, 0), X), "share_understood": boot(lambda Y: share(Y, 0, 1), X),
            "n_poles_not_understood": int(X[:, 0].sum()), "n_poles_understood": int(X[:, 1].sum()), "n_neurons": len(neurons),
            "excluded_invalid_neurons": [list(c) for c in excl], "per_flag": per,
            "rule": "share of poles with any flag (E, P, T, U above the frozen lines, F >= 3, or unexpected) among the not-understood poles minus among "
                    "the understood poles (amendment 4), bootstrap over neurons; interval above 0 holds, below 0 refuted, otherwise not separated",
            "reading_if_read": reading}


def rule_R5(labels_path: pathlib.Path, bank: dict, floors_mode: str) -> dict:
    out = {"labels": str(labels_path), "rule": f"coherent share of induction sets minus matched random sets, bootstrap over neurons; interval below "
                                               f"{R5_HOLD} holds, above {R5_REFUTE} refuted, otherwise not separated"}
    if not labels_path.exists():
        return {**out, "reading_if_read": "PENDING: no labels.json (the reader stage has not run)"}
    lab = json.loads(labels_path.read_text())
    assert lab["mode"] == "as collected", ("R5 reads only the labels as collected", lab["mode"])
    assert lab["bank_families_sha256"] == sha256(bank["out"] / "families.json"), "labels.json was built on another bank"
    assert lab["floors_mode"] == floors_mode, ("labels.json was built with other floors", lab["floors_mode"], floors_mode)
    if not lab["gate_coh"]["pass"]:
        return {**out, "gate_coh": lab["gate_coh"], "reading_if_read": "cancelled: gate coh failed"}
    fams = ("induction", "position", "unexpected", "random")
    y = {f: np.array([s["label"] == "coherent" for s in lab["sets"] if s["family"] == f], np.float64) for f in fams}
    shares = {f: (boot(lambda a: a.mean(), y[f]) if y[f].size else None) for f in fams}
    if not y["induction"].size or not y["random"].size:
        return {**out, "gate_coh": lab["gate_coh"], "shares": shares, "reading_if_read": "not read: no induction or no random set"}
    d = boot(lambda a, b: a.mean() - b.mean(), y["induction"], y["random"])
    reading = "holds" if d["hi"] < R5_HOLD else "refuted" if d["lo"] > R5_REFUTE else "not separated"
    return {**out, "gate_coh": lab["gate_coh"], "difference": d, "shares": shares, "n_declined_real": lab["n_declined_real"], "reading_if_read": reading}


# ------------------------------------------------------------------------------------------ predictions grid (SPEC §5 and amendments 3, 11)
def grid(R: dict, fl: dict, ln: dict, sig: dict, heads: dict) -> list:
    v = sig["valid"].astype(bool)
    inr = lambda x, k: None if x is None or not np.isfinite(x) else bool(PRED[k][1] <= x <= PRED[k][2])
    rows = []
    r1 = R["R1"]
    rows.append({"quantity": "N_ind", "prediction": "200 [50, 1,000], concentrated after the first induction head's layer", "observed": r1["N_ind"],
                 "in_range": inr(r1["N_ind"], "N_ind"), "also": f"share at or after the first head's layer ({r1['first_head_layer']}): "
                                                                f"{r1['share_at_or_after_first_head_layer']}"})
    sc = heads["score"]
    tl = r1["top_head_layers"]
    strongest = int(np.unravel_index(np.argmax(np.where(heads["copy"] > 0, sc, -np.inf)), sc.shape)[0]) if tl else None
    rows.append({"quantity": "top induction heads' layers (amendment 3)", "prediction": "spread over layers 2 to 24, the strongest below layer 16",
                 "observed": f"layers {tl}; strongest (prefix, copy > 0) at layer {strongest}",
                 "in_range": None if not tl else bool(all(2 <= x <= 24 for x in tl) and strongest < 16)})
    r2 = R["R2"].get("median_ratio", {}).get("value")
    rows.append({"quantity": "R2 median ratio", "prediction": "0.4 [0.2, 0.7]", "observed": r2, "in_range": inr(r2, "R2")})
    r3 = R["R3"].get("ratio", {}).get("value")
    rows.append({"quantity": "R3 ratio", "prediction": "4 [2, 10]", "observed": r3, "in_range": inr(r3, "R3")})
    sr = float((v & (sig["R"] >= R_LINE)).sum() / v.sum())
    rows.append({"quantity": "share of neurons with R >= 0.3", "prediction": "0.15 [0.05, 0.40]", "observed": sr, "in_range": inr(sr, "share_R")})
    nu = int(fl["unexpected"].sum())
    rows.append({"quantity": "unexpected neurons", "prediction": "2,000 [200, 20,000]", "observed": nu, "in_range": inr(nu, "N_unexpected")})
    r4 = R["R4"]["difference"]["value"]
    rows.append({"quantity": "R4 difference", "prediction": "+0.10 [0.00, 0.25]", "observed": r4, "in_range": inr(r4, "R4")})
    r5 = R["R5"].get("difference", {}).get("value")
    rows.append({"quantity": "R5 difference", "prediction": "-0.15 [-0.30, 0.00]", "observed": r5 if r5 is not None else R["R5"]["reading_if_read"],
                 "in_range": inr(r5, "R5")})
    nf = int(fl["F"].sum())
    early = float(fl["F"][:4].sum() / nf) if nf else None
    rows.append({"quantity": "first-positions family (amendment 11)", "prediction": "300 [50, 2,000], mostly in layers 0 to 3", "observed": nf,
                 "in_range": inr(nf, "N_F"), "also": f"share in layers 0 to 3: {early}"})
    return rows


# ------------------------------------------------------------------------------------------ the verdict
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bank", required=True)
    ap.add_argument("--audit", default=str(AUDIT))
    ap.add_argument("--labels", default=None, help="default <bank>/reader/labels.json (--floors bank: <bank>/reader_floors_bank/labels.json)")
    ap.add_argument("--floors", choices=("frozen", "bank"), default="frozen")
    ap.add_argument("--failing-input", choices=sorted(FAILING), default=None)
    a = ap.parse_args()
    out = pathlib.Path(a.bank)
    miss = check_complete(out)
    if miss:
        print("BANK INCOMPLETE:", "; ".join(miss))
        raise SystemExit(5)
    bank = load_bank(out)
    m, sig, fi = bank["metrics"], bank["sig"], a.failing_input
    if a.floors == "bank":
        assert m["t"] == "dry", "--floors bank is a dry-run demonstration only; the real bank is read with the frozen floors"
    floors = FLOORS if a.floors == "frozen" else m["plan"]["floors"]
    print(f"BANK {out} (t {m['t']}, revision {m['revision']}, {m['n_layers']} x {m['width']}, valid {int(sig['valid'].sum())}); floors {a.floors} {floors}"
          + ("  [DRY-RUN DEMONSTRATION, NOT THE FROZEN RULE]" if a.floors == "bank" else ""))

    # ------------------------------------------------------------------ gates
    G = {g: read_gate(bank, g) for g in GATES}
    FI = {g: read_gate(bank, g, failing=True) for g in GATES_WITH_FAILING}
    FI["samples"] = gate_samples(out / "__absent__")["pass"]
    target = FAILING.get(fi)
    if target in GATES:
        G[target] = FI[target]
    for g in GATES:
        sub = " (its failing input substituted)" if g == target else ""
        rec = m["gates"][g].get("failing_input_failed")
        fis = f"; failing input reads {'pass (DOES NOT FAIL)' if FI[g] else 'FAIL'}" if g in FI else "; failing input none"
        print(f"GATE {g}{sub}: {'pass' if G[g] else 'FAIL'}{fis}" + (f" (job recorded failing_input_failed {rec})" if rec is not None else ""))
    fi_bad = [g for g in FI if FI[g]] + [g for g in GATES_WITH_FAILING if m["gates"][g]["failing_input_failed"] is not True]
    failed = [g for g in GATES if not G[g]]

    # ------------------------------------------------------------------ lines and families (frozen)
    ln = lines(sig, floors)
    if fi == "R1_null_swap":
        sig = {**sig, "E": sig["E_null"]}
        bank = {**bank, "sig": sig}
        print("FAILING INPUT R1_null_swap: E replaced by E' (the repeated set swapped for the independent non-repeated set B)")
    fl = flag_masks(sig, ln)
    v = sig["valid"].astype(bool)
    cnt = {f"N_{k}": int(fl[k].sum()) for k in FLAG_KEYS + ("any",)}
    cnt.update({f"N_{k}_null": int((v & (sig[f"{k}_null"] > ln[k])).sum()) for k in "EPTU"})
    print("LINES " + ", ".join(f"{k} {ln[k]:.4g}" for k in "EPTUF") + "; the job's " + ", ".join(f"{k} {bank['families']['lines'][k]:.4g}" for k in "EPTUF"))
    print(f"FAMILIES (the verdict's lines, floors {a.floors}) " + ", ".join(f"{k} {v_}" for k, v_ in cnt.items()) + f"; R >= {R_LINE}: {int((v & (sig['R'] >= R_LINE)).sum())}")
    print("FAMILIES (the job's banked) " + ", ".join(f"{f} {len(bank['families']['families'][f])}" for f in FAMILIES))

    # ------------------------------------------------------------------ rules
    labels = pathlib.Path(a.labels) if a.labels else out / ("reader" if a.floors == "frozen" else "reader_floors_bank") / "labels.json"
    R = {"R1": rule_R1(bank, ln, fl), "R2": rule_R2(bank, fl), "R3": rule_R3(bank, fl, permute=fi == "R3_flags_permuted"),
         "R4": rule_R4(bank, fl, read_audit(pathlib.Path(a.audit), v.shape)), "R5": rule_R5(labels, bank, a.floors)}
    for r in R.values():
        ok = r["reading_if_read"] in ("holds", "refuted", "not separated")
        r["cancelled_by"] = failed
        r["reading"] = (f"cancelled: gates {failed} failed (would read: {r['reading_if_read']})" if failed else r["reading_if_read"])
        if fi and fi not in ("R1_null_swap", "R3_flags_permuted"):
            r["reading"] = f"cancelled: failing input {fi} (would read: {r['reading_if_read']})"
        r["read"] = ok and not failed and not fi
    r1, r2, r3, r4, r5 = (R[k] for k in ("R1", "R2", "R3", "R4", "R5"))
    print(f"RULE R1 (H_induction): N_ind {r1['N_ind']} above the line {r1['line']:.4g} (null above the line {r1['N_null_above_line']}; E_early above it "
          f"{r1['N_early_above_line']}, its null {r1['N_early_null_above_line']}); layer histogram {r1['layer_histogram']}; top heads (layer, head) "
          f"{r1['top_heads']}; share at or after the first head's layer {r1['share_at_or_after_first_head_layer']} -> {r1['reading']}")
    if "median_ratio" in r2:
        print(f"RULE R2 (H_reads-heads): median E_abl / E over {r2['n']} neurons {iv(r2['median_ratio'])} (min E {r2['min_E_among_top']:.4g}); beside: "
              f"random heads {iv(r2['random_heads'])}, negative-copy heads {iv(r2['negative_copy_heads'])} -> {r2['reading']}")
    else:
        print(f"RULE R2 (H_reads-heads): {r2['n']} neurons -> {r2['reading']}")
    if "ratio" in r3:
        print(f"RULE R3 (H_mixed-text, repeat flag): ratio {iv(r3['ratio'])}; median repeat rate induction {iv(r3['median_induction'])} (n {r3['n_induction']}"
              f" of the family's {r3['n_induction_family']}), random {iv(r3['median_random'])} (n {r3['n_random']}); beside, - pole ratio "
              f"{iv(r3['beside']['minus_pole'])} -> {r3['reading']}")
    else:
        print(f"RULE R3 (H_mixed-text, repeat flag): n induction {r3['n_induction']} of the family's {r3['n_induction_family']} -> {r3['reading']}")
    print(f"RULE R4 (H_audit): any-flag share not understood {iv(r4['share_not_understood'])} ({r4['n_poles_not_understood']} poles) minus understood "
          f"{iv(r4['share_understood'])} ({r4['n_poles_understood']} poles) = {iv(r4['difference'])}, {r4['n_neurons']} neurons; per flag (not understood"
          f" / understood) " + ", ".join(f"{k} {p['not_understood']:.3f}/{p['understood']:.3f}" for k, p in r4["per_flag"].items()) + f" -> {r4['reading']}")
    if "difference" in r5:
        print(f"RULE R5 (H_mixed-text, reader): coherent share induction minus random {iv(r5['difference'])}; shares " +
              ", ".join(f"{f} {iv(s)} (n {s['n'][0]})" if s else f"{f} none" for f, s in r5["shares"].items()) +
              f"; gate coh {r5['gate_coh']['pass']} -> {r5['reading']}")
    else:
        print(f"RULE R5 (H_mixed-text, reader): {r5['labels']} -> {r5['reading']}")
    G5 = grid(R, fl, ln, sig, bank["heads"])
    for row in G5:
        print(f"PRED {row['quantity']}: predicted {row['prediction']}; observed {row['observed']}; in range {row['in_range']}"
              + (f"; {row['also']}" if "also" in row else ""))

    # ------------------------------------------------------------------ exit
    if fi:
        if target in GATES:
            code, why = (1, f"failing input {fi}: gate {target} passed under it") if G[target] else \
                        (3 if target in KNOWN_GATES else 4, f"failing input {fi}: gate {target} failed, as it must; every rule cancelled")
        else:
            got = R[target]["reading_if_read"]
            code, why = (4, f"failing input {fi}: {target} reads {got!r}, as it must") if got in FAILING_MUST[target] else \
                        (4, f"failing input {fi}: {target} {got!r}; NOT EXERCISED on this bank") if got.startswith("not read") else \
                        (1, f"failing input {fi}: {target} reads {got!r}, not one of {FAILING_MUST[target]}")
    elif fi_bad:
        code, why = 1, f"a gate's failing input does not fail: {fi_bad}"
    elif [g for g in KNOWN_GATES if not G[g]]:
        code, why = 3, "the known activation does not reproduce; every rule cancelled"
    elif failed:
        code, why = 4, f"gates {failed} failed; every rule cancelled"
    elif not all(r["read"] for r in R.values()):
        code, why = 4, "rules not read: " + "; ".join(f"{k} {r['reading']}" for k, r in R.items() if not r["read"])
    else:
        code, why = 0, "full read"
    print(f"EXIT {code}: {why}")
    git = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    V = {"spec": "studies/mechanics/SPEC_mechanics.md §3, §4, §5, amendments 1 to 12, freeze decisions 13 to 18", "git": git,
         "script_sha256": sha256(__file__), "bank": str(out), "files_sha256": {f: sha256(out / f) for f in REQUIRED},
         "audit": {"path": a.audit, "sha256": sha256(a.audit)}, "floors_mode": a.floors, "floors": floors, "failing_input": fi,
         "lines": ln, "job_lines": bank["families"]["lines"], "counts": cnt, "gates": G, "failing_inputs_read_as_pass": FI,
         "rules": R, "predictions": G5, "exit": code, "exit_reason": why, "n_boot": N_BOOT, "seed": SEED}
    suffix = "_floors_bank" if a.floors == "bank" else ""
    path = out / "failing_input" / f"{fi}{suffix}.json" if fi else out / f"verdict_mechanics{suffix}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(V, indent=1, default=float) + "\n")
    print(f"WROTE {path}")
    raise SystemExit(code)


if __name__ == "__main__":
    main()
