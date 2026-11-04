"""MECHANICS verdict, scaffold (studies/mechanics/SPEC_mechanics.md §3, §4). The builder wrote the bank reader and the gate readers; the analyst
writes R1 to R5, the reader join and the figure. The bank <out>/ is written by infra/aws_pg/jobs/mechanics_screen.py (BUILD_NOTES_mechanics.md):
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

    python studies/mechanics/scripts/verdict_mechanics.py --bank <out> [--failing-input <name>]
"""
from __future__ import annotations

import argparse
import json
import pathlib

import numpy as np

SIG_2D = ("s", "valid", "E", "E_null", "E_early", "E_early_null", "E_abl", "E_rand", "E_neg", "P", "P_null", "T", "T_null", "U", "U_null", "R", "R_nat",
          "exceed_nat", "F", "w_norm", "wu_mean", "wu_std_ratio", "wu_skew", "wu_kurtosis", "wu_mean_eff", "wu_std_ratio_eff", "wu_skew_eff",
          "wu_kurtosis_eff", "D_rep", "D_A", "D_B", "D_rep_abl", "D_rep_rand", "D_rep_neg")
SIG_3D = ("bins_rep", "bins_A", "bins_B")
FAMILIES = ("induction", "position", "token", "prevtoken", "first", "unexpected", "random")
GATES = ("known_activation", "identity", "scale", "ablation_identity", "detector", "samples")
SAMPLES_WANT = {"sequence": 10, "natural": 2, "pole": 5}
# --failing-input name -> the gate it must fail (the job records each failing input's value beside the gate)
FAILING = {"known_next_pole": "known_activation", "identity_one_neuron": "identity", "ablation_all_heads_one_layer": "ablation_identity",
           "detector_shuffled": "detector", "samples_missing": "samples"}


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


def rule_R1(bank):
    raise NotImplementedError("R1 (H_induction, SPEC §4): the analyst writes it")


def rule_R2(bank):
    raise NotImplementedError("R2 (H_reads-heads): the analyst writes it")


def rule_R3(bank):
    raise NotImplementedError("R3 (H_mixed-text, repeat flag): the analyst writes it")


def rule_R4(bank, audit):
    raise NotImplementedError("R4 (H_audit): the analyst writes it, with the audit join of SPEC §2")


def rule_R5(reader):
    raise NotImplementedError("R5 (H_mixed-text, reader): the analyst writes it")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bank", required=True)
    ap.add_argument("--failing-input", choices=sorted(FAILING), default=None)
    a = ap.parse_args()
    bank = load_bank(a.bank)
    for name in GATES:
        print(f"GATE {name}: {'pass' if read_gate(bank, name) else 'FAIL'}")
    if a.failing_input:
        target = FAILING[a.failing_input]
        ok = gate_samples(pathlib.Path(a.bank) / "__absent__")["pass"] if target == "samples" else read_gate(bank, target, failing=True)
        print(f"FAILING INPUT {a.failing_input} -> gate {target}: {'pass (the failing input does not fail)' if ok else 'FAIL (as it must)'}")
    raise SystemExit("rules R1 to R5 are not written yet (the analyst finishes this scaffold)")


if __name__ == "__main__":
    main()
