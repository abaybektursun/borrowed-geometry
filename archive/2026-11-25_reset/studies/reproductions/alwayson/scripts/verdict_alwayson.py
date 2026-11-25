"""ALWAYSON verdict (studies/reproductions/alwayson/SPEC_qwen_alwayson.md §5-§7, §10). Offline, NumPy only, reads the bank and items.json.

    python3 studies/reproductions/alwayson/scripts/verdict_alwayson.py --run <job out dir> --items studies/reproductions/alwayson/inputs/items.json --out studies/reproductions/alwayson/results/1
    failing inputs, each must make its gate fail (output under <out>/failing_input_<name>/):
        --failing-input loop_shifted (loop set) | split_permuted (split-half) | hook_up_proj (identity) | known_shifted (known weights)

Bank: metrics.json with status done, the items' sha256, the five gates and the results; abar.npz with the arrays the job banks. Anything missing:
exit 4 and nothing is written. Recomputed from abar.npz and items.json and asserted equal to metrics.json: T1, T2, A1, A2, C_norm, C_dir
(from the banked u . W_down), C_rand, the ranks, Spearman, the edit's sigma_1 / sigma_2 and the split-half, identity and range gates. The known-weights hashes are read from metrics.json (the verdict has no
model) and compared with base_sha256 in the items (from the released edit manifest); the loop set is checked against items.json. Each source
file named in the items that exists here must have the recorded sha256, and its content must equal the items': the frozen manifest's
selected_neurons (else the loop-set gate fails), the edit manifest's base_sha256 (else the known-weights gate fails).

Gates: a counted gate (known weights, loop set, split-half, identity) is ok when its value passes and its failing input fails. Range is
reported; it decides whether B1 is read. Rules (§6) are read only when every counted gate is ok:
  A1   A1 >= a_line: H_on not refuted; else refuted.
  A2   A2 >= a_line: H_on-global not refuted; else refuted; stamped "no room" when the sum over the loop blocks of min(n_b, the block's members
       of T2) is under a_line, with that bound reported.
  B1   (range must pass) C_norm in T1 >= A1: H_size not refuted; C_norm in T1 < A1 - b1_margin: refuted; between: neither, reported.
       C_dir's and C_rand's counts are reported beside it, no rule; so are the rank-1 check (sigma_1 / sigma_2 of D per block) and whether the
       rebuilt edited tensors reproduce edited_sha256 (a check, not a stop).
  B2   over the loop blocks, Spearman(index, column norm) and Spearman(index, |ā|) with their 95% intervals: any interval entirely outside
       b2_band: H_index not refuted (signs reported); else every interval inside b2_band: refuted; else (an interval straddles an edge of
       b2_band) neither, reported.
Split-half reads the loop blocks (§5); every block's Jaccard is reported.
The §7 table and the §10 grid are read from the spec, asserted equal to the rows below, and filled into GRID.md.

Exit 0 every counted gate ok; 1 a counted gate not ok, or under --failing-input the target gate failed as it must; 3 under --failing-input the
target gate passed (the verdict cannot fail on that input: broken); 4 incomplete bank.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import pathlib
import sys

import numpy as np

REPO = pathlib.Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO))
from studies.reproductions.alwayson.code.pg import alwayson as A  # noqa: E402

SPEC = REPO / "studies" / "reproductions" / "alwayson" / "SPEC_qwen_alwayson.md"
USD_PER_HOUR = 2.2   # §9: "Cap 0.5 GPU-h, about $1.10"
COUNTED = ("known_weights", "loop_set", "split_half", "identity")
MODES = {"loop_shifted": "loop_set", "split_permuted": "split_half", "hook_up_proj": "identity", "known_shifted": "known_weights"}
NPZ = ("abar", "mabs", "abar_half1", "abar_half2", "abar_with_pos0", "abar_id_first", "abar_id_second", "abar_id_upproj", "colnorm", "u", "u_proj",
       "edit_singular_values", "tokens_sha256")
RESULTS = ("A1", "A2", "loop", "A2_room", "C_norm", "C_dir", "C_rand", "ranks", "T2_per_block", "T2_share_last6", "spearman", "including_pos0")
SPEC7 = [
    "| quantity | predicted | refuted if |",
    "|---|---|---|",
    "| A1 | 12 [4, 30] (the selection's contrast term favours large activations but the direction term does not) | outside [0, 45] |",
    "| A2 | 4 [0, 15] | outside [0, 30] |",
    "| C_norm in T1 | 20 [8, 40] | outside [0, 60] |",
    "| C_rand in T1 | 1.3 [0, 4] | over 6 |",
    "| Spearman(index, column norm), block 19 | −0.05 [−0.2, 0.1] | outside [−0.4, 0.3] |",
    "| where T2 sits | over half of T2 in the last 6 blocks | under a third |",
    "| GPU time | 0.1 h [0.05, 0.25] | over 0.5 h |",
]
SPEC10 = [
    "| row | predicted | observed | verdict |",
    "|---|---|---|---|",
    "| A1 | 12 | | |",
    "| A2 | 4 | | |",
    "| B1 (C_norm in T1) | 20 | | |",
    "| B2 (Spearman, two blocks, two quantities) | about 0 | | |",
    "| gates: known weights, loop set, split-half, identity, range | pass | | |",
    "| GPU hours, dollars | 0.1, $0.25 | | |",
]


def spec_table(spec: pathlib.Path, head: str) -> list:
    s = spec.read_text().splitlines()
    i = next(k for k, line in enumerate(s) if line.startswith(head))
    rows = []
    for line in s[i + 1:]:
        if line.startswith("## "):
            break
        if line.startswith("|"):
            rows.append(line)
    return rows


def sha256_file(p) -> str:
    return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()


def stop(missing: list):
    print("ALWAYSON_BANK_INCOMPLETE: the bank lacks what the spec names; nothing is computed or written.", file=sys.stderr)
    for x in missing:
        print("  missing:", x, file=sys.stderr)
    sys.exit(4)


def same(a, b, path="") -> list:
    """Differences between two JSON-like values (floats to 1e-9 relative)."""
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a) != set(b):
            return [f"{path}: keys {sorted(set(a) ^ set(b))[:5]}"]
        return [d for k in a for d in same(a[k], b[k], f"{path}.{k}")]
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        if len(a) != len(b):
            return [f"{path}: length {len(a)} vs {len(b)}"]
        return [d for i, (x, y) in enumerate(zip(a, b)) for d in same(x, y, f"{path}[{i}]")]
    if isinstance(a, float) or isinstance(b, float):
        if a is None or b is None or not (math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12) or (math.isnan(a) and math.isnan(b))):
            return [f"{path}: {a} vs {b}"]
        return []
    return [] if a == b else [f"{path}: {a} vs {b}"]


def jsonable(x):
    return json.loads(json.dumps(x, default=lambda o: o.tolist() if hasattr(o, "tolist") else int(o)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--items", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--failing-input", choices=sorted(MODES), default=None)
    ap.add_argument("--spec", default=str(SPEC))
    ap.add_argument("--usd-per-hour", type=float, default=USD_PER_HOUR)
    a = ap.parse_args()
    mode = a.failing_input
    rows7, rows10 = spec_table(pathlib.Path(a.spec), "## 7."), spec_table(pathlib.Path(a.spec), "## 10.")
    assert rows7 == SPEC7, ("the spec's §7 table is not the one this verdict fills", rows7)
    assert rows10 == SPEC10, ("the spec's §10 grid is not the one this verdict fills", rows10)

    # ---------------------------------------------------------------------------------------- the bank
    run = pathlib.Path(a.run)
    items = json.loads(pathlib.Path(a.items).read_text())
    missing = [str(run / f) for f in ("metrics.json", "abar.npz") if not (run / f).exists()]
    if missing:
        stop(missing)
    m = json.loads((run / "metrics.json").read_text())
    z = np.load(run / "abar.npz")
    missing += [f"metrics.status done (is {m.get('status')})"] if m.get("status") != "done" else []
    missing += [f"metrics.items_sha256 equal to {a.items}"] if m.get("items_sha256") != sha256_file(a.items) else []
    missing += [f"metrics.gates.{g}" for g in COUNTED + ("range",) if g not in m.get("gates", {})]
    missing += [f"metrics.results.{k}" for k in RESULTS if k not in m.get("results", {})]
    missing += ["metrics.timing_s.wall_total"] if "wall_total" not in m.get("timing_s", {}) else []
    missing += ["metrics.edit_direction"] if "edit_direction" not in m else []
    missing += [f"abar.npz:{k}" for k in NPZ if k not in z.files]
    if missing:
        stop(missing)

    R, S, blocks = items["rules"], items["shape"], items["blocks"]
    W, H = S["width"], S["hidden"]
    loop = {b: items["loop_set"][str(b)] for b in blocks}
    sizes = {b: len(v) for b, v in loop.items()}
    n_per = set(items["counts"]["per_block"].values())
    assert len(n_per) == 1, n_per
    n_per = n_per.pop()
    abar, mabs = z["abar"], z["mabs"]
    assert abar.shape == (S["n_blocks"], W), abar.shape
    res = m["results"]
    diffs = []

    # ---------------------------------------------------------------------------------------- recompute
    st = A.sets(abar, R["frac"])
    assert (st["k1"], st["k2"]) == (R["k1"], R["k2"]), (st["k1"], st["k2"])
    cl = A.count_in(loop, st)
    cnorm = A.c_norm(z["colnorm"], sizes)
    cdir = A.c_dir({b: z["u_proj"][i] for i, b in enumerate(blocks)}, sizes)
    st_p0 = A.sets(z["abar_with_pos0"], R["frac"])
    re = {"A1": cl["T1"], "A2": cl["T2"], "loop": cl,
          "A2_room": A.a2_room(st, sizes, R["a_line"]),
          "C_norm": {"set": {str(b): v for b, v in cnorm.items()}, **A.count_in(cnorm, st)},
          "C_dir": {"set": {str(b): v for b, v in cdir.items()}, **A.count_in(cdir, st)},
          "C_rand": A.c_rand_counts(st, sizes, R["n_rand"], at_least=cl["T1"]), "ranks": A.member_ranks(abar, mabs, loop),
          "T2_per_block": st["T2_per_block"].tolist(), "T2_share_last6": float(st["T2_per_block"][-6:].sum() / st["k2"]),
          "including_pos0": {"A1": A.count_in(loop, st_p0)["T1"], "A2": A.count_in(loop, st_p0)["T2"], "T2_per_block": st_p0["T2_per_block"].tolist()},
          "spearman": A.spearman_blocks(abar, z["colnorm"], R["n_boot"], R["boot_seed"])}
    for k, v in re.items():
        diffs += same(jsonable(v), res[k], f"results.{k}")
    sv = z["edit_singular_values"]
    rank1 = {str(b): float(sv[i, 0] / sv[i, 1]) for i, b in enumerate(blocks)}
    ED = m["edit_direction"]["per_block"]
    diffs += same(rank1, {b: ED[b]["rank1_ratio"] for b in ED}, "edit_direction.rank1_ratio")
    edited_ok = {b: ED[b]["edited_sha256"] == items["manifest"]["blocks"][b]["edited_sha256"] for b in ED}
    diffs += same(edited_ok, {b: ED[b]["edited_sha256_ok"] for b in ED}, "edit_direction.edited_sha256_ok")

    # ---------------------------------------------------------------------------------------- gates
    G = m["gates"]
    gates = {}
    # source files: recorded sha256 and content, when present here (None: absent)
    src, check = {}, {}
    for k, v in items["sources"].items():
        p = pathlib.Path(v["path"].replace("studies/alwayson/", "studies/reproductions/alwayson/", 1))  # items.json records the paths before the 2026-11-04 move
        p = p if p.is_absolute() else REPO / p
        src[k] = p if p.exists() else None
        check[k] = None if src[k] is None else sha256_file(p) == v["sha256"]
    MB = items["manifest"]["blocks"]
    if src["frozen_weights_manifest"] is not None:
        fm = json.loads(src["frozen_weights_manifest"].read_text())
        check["frozen_weights_manifest"] &= all(fm[str(b)]["selected_neurons"] == MB[str(b)]["selected_neurons"] for b in blocks)
    if src["edit_manifest"] is not None:
        em = {t["name"]: t for t in json.loads(src["edit_manifest"].read_text())["tensors"]}
        check["edit_manifest"] &= all(em[MB[str(b)]["name"]]["base_sha256"] == MB[str(b)]["base_sha256"] for b in blocks)
    # known weights: hashes from the bank, reference from the items
    ref = {str(b): MB[str(b)]["base_sha256"] for b in blocks}
    kv = G["known_weights"]["value"]
    diffs += same(kv["reference"], ref, "gates.known_weights.reference")
    kf = A.known_gate(G["known_weights"]["failing_input"]["value"], ref)
    kg = A.known_gate(G["known_weights"]["failing_input"]["value"] if mode == "known_shifted" else kv["hashes"], ref)
    gates["known_weights"] = {"value": kg["per_block"], "pass": kg["pass"] and kv["shapes_ok"] and kv["dtype_ok"] and check["edit_manifest"] is not False,
                              "edit_manifest_file_check": check["edit_manifest"], "failing_input_value": kf["per_block"],
                              "failing_input_failed": not kf["pass"], "identity": G["known_weights"]["identity"]["pass"],
                              "reading": "per block: the bfloat16 hash of the base down_proj equals base_sha256"}
    # loop set: items, and the frozen manifest file when present
    mb = {b: {"selected_neurons": MB[str(b)]["selected_neurons"], "changed_values": MB[str(b)]["changed_values"]} for b in blocks}
    lf = A.loop_gate(A.shifted(loop, W), mb, n_per, W, H)
    lg = A.loop_gate(A.shifted(loop, W) if mode == "loop_shifted" else loop, mb, n_per, W, H)
    if mode is None:
        diffs += same(lg["per_block"], G["loop_set"]["value"], "gates.loop_set.value")
    gates["loop_set"] = {"value": {b: v["pass"] for b, v in lg["per_block"].items()}, "pass": lg["pass"] and check["frozen_weights_manifest"] is not False,
                         "manifest_file_check": check["frozen_weights_manifest"], "failing_input_value": {b: v["pass"] for b, v in lf["per_block"].items()},
                         "failing_input_failed": not lf["pass"], "identity": G["loop_set"]["identity"]["value"]}
    # split-half
    t1a, t1b = A.sets(z["abar_half1"], R["frac"])["T1"], A.sets(z["abar_half2"], R["frac"])["T1"]
    t1p = A.permuted_within_block(t1b, W, R["split_permutation_seed"])
    sf = A.split_gate(t1a, t1p, R["jaccard_min"], blocks)
    sg = A.split_gate(t1a, t1p if mode == "split_permuted" else t1b, R["jaccard_min"], blocks)
    if mode is None:
        diffs += same(sg["jaccard"], G["split_half"]["value"], "gates.split_half.value")
    diffs += same(sf["jaccard"], G["split_half"]["failing_input"]["value"], "gates.split_half.failing_input")
    gates["split_half"] = {"value": sg["min"], "pass": sg["pass"], "blocks": blocks, "jaccard": sg["jaccard"], "min_all_blocks": sg["min_all_blocks"],
                           "failing_input_value": sf["min"], "failing_input_failed": not sf["pass"],
                           "identity": A.split_gate(t1a, t1a, R["jaccard_min"], blocks)["min"], "threshold": R["jaccard_min"]}
    # identity
    idf = A.identity_gate(z["abar_id_first"], z["abar_id_upproj"], R["identity_tol"])
    idg = A.identity_gate(z["abar_id_first"], z["abar_id_upproj"] if mode == "hook_up_proj" else z["abar_id_second"], R["identity_tol"])
    if mode is None:
        diffs += same(idg["max_abs_diff"], G["identity"]["value"], "gates.identity.value")
    diffs += same(idf["max_abs_diff"], G["identity"]["failing_input"]["value"], "gates.identity.failing_input")
    gates["identity"] = {"value": idg["max_abs_diff"], "pass": idg["pass"], "failing_input_value": idf["max_abs_diff"], "failing_input_failed": not idf["pass"],
                         "identity": None, "tol": R["identity_tol"]}
    # range (reported)
    rg = A.range_gate(st, blocks, R["range_ratio"])
    diffs += same(rg["cut_over_median"], G["range"]["value"], "gates.range.value")
    gates["range"] = {"value": rg["cut_over_median"], "pass": rg["pass"], "counted": False, "threshold": R["range_ratio"]}
    for g in COUNTED:
        gates[g]["ok"] = bool(gates[g]["pass"] and gates[g]["failing_input_failed"])
    assert not diffs, ("the bank's metrics.json disagrees with the recomputation from abar.npz and items.json", diffs[:20])

    # ---------------------------------------------------------------------------------------- rules
    failed = [g for g in COUNTED if not gates[g]["ok"]]
    A1, A2, cN, cD = re["A1"], re["A2"], re["C_norm"]["T1"], re["C_dir"]["T1"]
    crand = re["C_rand"]["T1"]["mean"]
    line, margin, band = R["a_line"], R["b1_margin"], R["b2_band"]
    rules = {}
    if failed:
        rules = {r: {"verdict": "not read", "gates_failed": failed} for r in ("A1", "A2", "B1", "B2")}
    else:
        rules["A1"] = {"verdict": "H_on not refuted" if A1 >= line else "H_on refuted", "A1": A1, "line": line}
        rules["A2"] = {"verdict": ("H_on-global not refuted" if A2 >= line else "H_on-global refuted") +
                       (f" (no room: at most {re['A2_room']['bound']} reachable)" if re["A2_room"]["no_room"] else ""),
                       "A2": A2, "line": line, "room": re["A2_room"]}
        if not gates["range"]["pass"]:
            rules["B1"] = {"verdict": "not read", "reason": "the range gate failed (§5: A1 is read but H_size is not)", "C_norm_T1": cN,
                           "reported": {"C_dir_T1": cD, "C_rand_T1_mean": crand}}
        else:
            rules["B1"] = {"verdict": "H_size not refuted" if cN >= A1 else "H_size refuted" if cN < A1 - margin else
                           f"neither: C_norm in T1 is between A1 - {margin} and A1 (§6)", "C_norm_T1": cN, "A1": A1, "margin": margin,
                           "reported": {"C_dir_T1": cD, "C_rand_T1_mean": crand}}
        iv = {f"{b}/{q}": re["spearman"][str(b)][q] for b in blocks for q in ("colnorm", "abs_abar")}
        outside = {k: ("+" if v["lo"] > band[1] else "-") for k, v in iv.items() if v["lo"] > band[1] or v["hi"] < band[0]}
        inside = all(band[0] <= v["lo"] and v["hi"] <= band[1] for v in iv.values())
        rules["B2"] = {"verdict": f"H_index not refuted (signs {outside})" if outside else "H_index refuted" if inside else
                       f"neither: an interval straddles an edge of {band} (§6)",
                       "intervals": {k: [v["point"], v["lo"], v["hi"]] for k, v in iv.items()}, "band": band}

    # ---------------------------------------------------------------------------------------- §7 and §10
    hours = m["timing_s"]["wall_total"] / 3600
    b_last = blocks[-1]
    sp_last = re["spearman"][str(b_last)]["colnorm"]
    pred = [("A1", A1, not 0 <= A1 <= 45), ("A2", A2, not 0 <= A2 <= 30), ("C_norm in T1", cN, not 0 <= cN <= 60),
            ("C_rand in T1", round(crand, 3), crand > 6), (f"Spearman(index, column norm), block {b_last}", round(sp_last["point"], 4), not -0.4 <= sp_last["point"] <= 0.3),
            ("where T2 sits", f"{re['T2_share_last6']:.3f} of T2 in the last 6 blocks", re["T2_share_last6"] < 1 / 3),
            ("GPU time", f"{hours:.3f} h (job wall time)", hours > 0.5)]
    preds = [{"row": r, "observed": o, "outcome": "refuted" if bad else "not refuted"} for r, o, bad in pred]
    t7 = [SPEC7[0] + " observed | outcome |", "|---|---|---|---|---|"] + [row + f" {p['observed']} | {p['outcome']} |" for row, p in zip(SPEC7[2:], preds)]
    f4 = lambda v: f"{v:.3f}"
    gate_obs = ", ".join(f"{g.replace('_', ' ')} {'pass' if gates[g]['ok'] else 'FAIL'}" for g in COUNTED) + f", range {'pass' if gates['range']['pass'] else 'fail'}"
    obs10 = [(str(A1), rules["A1"]["verdict"]), (str(A2), rules["A2"]["verdict"]),
             (f"{cN} (beside it, no rule: C_dir {cD}, C_rand mean {crand:.2f})", rules["B1"]["verdict"]),
             ("; ".join(f"{b} {q} {f4(re['spearman'][str(b)][q]['point'])} [{f4(re['spearman'][str(b)][q]['lo'])}, {f4(re['spearman'][str(b)][q]['hi'])}]"
                        for b in blocks for q in ("colnorm", "abs_abar")), rules["B2"]["verdict"]),
             (gate_obs, "pass" if not failed else "FAIL: " + ", ".join(failed)),
             (f"{hours:.3f}, ${hours * a.usd_per_hour:.2f}", "over the 0.5 h cap" if hours > 0.5 else "within the 0.5 h cap")]
    t10 = SPEC10[:2] + [row[:-len("| | |")] + f"| {o} | {v} |" for row, (o, v) in zip(SPEC10[2:], obs10)]

    out = pathlib.Path(a.out) / (f"failing_input_{mode}" if mode else "")
    out.mkdir(parents=True, exist_ok=True)
    verdict = {"mode": mode or "normal", "run": str(run), "items": a.items, "items_sha256": m["items_sha256"], "gates": gates, "rules": rules,
               "predictions": preds, "counts": {"A1": A1, "A2": A2, "C_norm_T1": cN, "C_norm_T2": re["C_norm"]["T2"], "C_dir_T1": cD, "C_dir_T2": re["C_dir"]["T2"],
                                                 "C_rand_T1_mean": crand, "C_rand_T2_mean": re["C_rand"]["T2"]["mean"], "including_pos0": re["including_pos0"]},
               "edit_direction": {"rank1_ratio": rank1, "edited_sha256_ok": edited_ok, "n_nonzero_columns": {b: len(ED[b]["nonzero_columns"]) for b in ED}},
               "T2_per_block": re["T2_per_block"], "sources_check": check, "gpu_hours": hours, "usd_per_hour": a.usd_per_hour, "recomputed_equal_to_metrics": True}
    (out / "verdict.json").write_text(json.dumps(jsonable(verdict), indent=1))
    (out / "GRID.md").write_text("\n".join(["# ALWAYSON grid" + (f" (failing input {mode})" if mode else ""), "",
                                            f"Bank `{run}`; verdict `{out / 'verdict.json'}`.", "", "## §7 point predictions", ""] + t7 +
                                           ["", "## §10 grid", ""] + t10) + "\n")

    for g in COUNTED:
        x = gates[g]
        print(f"GATE {g}: value {x['value']}; failing input {x['failing_input_value']}; identity {x['identity']} -> {'pass' if x['ok'] else 'FAIL'}"
              f"{'' if x['pass'] else ' (value fails)'}{'' if x['failing_input_failed'] else ' (failing input did not fail)'}")
    print(f"GATE range (reported): {gates['range']['value']} -> {'pass' if gates['range']['pass'] else 'fail'}")
    print(f"REPORTED counts in T1 / T2: loop {A1} / {A2}; C_norm {cN} / {re['C_norm']['T2']}; C_dir {cD} / {re['C_dir']['T2']}; "
          f"C_rand mean {crand:.2f} / {re['C_rand']['T2']['mean']:.2f}")
    print(f"REPORTED edit: sigma_1 / sigma_2 {rank1}; rebuilt edited tensor reproduces edited_sha256 {edited_ok}")
    for r, x in rules.items():
        print(f"RULE {r}: {x['verdict']}" + (f" ({', '.join(x['gates_failed'])})" if x["verdict"] == "not read" and "gates_failed" in x else ""))
    for p in preds:
        print(f"PREDICTION {p['row']}: observed {p['observed']} -> {p['outcome']}")
    if mode:
        target = MODES[mode]
        if not gates[target]["pass"]:
            print(f"FAILING_INPUT {mode}: gate {target} failed, as it must")
            sys.exit(1)
        print(f"FAILING_INPUT {mode}: gate {target} passed; the verdict cannot fail on this input, broken")
        sys.exit(3)
    if failed:
        print("VERDICT_ALWAYSON_GATES_FAILED:", ", ".join(failed))
        sys.exit(1)
    print("VERDICT_ALWAYSON_OK", out / "verdict.json")


if __name__ == "__main__":
    main()
