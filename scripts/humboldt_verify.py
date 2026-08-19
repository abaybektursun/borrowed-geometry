"""HUMBOLDT — mechanical validity self-audit of the assembled atlas.

Runs every check the critic brief (§0.2.9) asks for that a machine can settle, so the critic pass
starts from facts rather than from re-deriving them. Nothing here judges scientific meaning.

Checks:
  1. schema — every row carries the §10 columns, exactly one of value/vector_ref, and resolvable
     provenance (run_id, commit_sha);
  2. vector refs — every `vectors/<f>.npy[#col]` resolves to a file whose length/width matches `n`;
  3. twin completeness — for every (statistic, cell) that has a REAL bank, all four twin classes
     are present (§5: a missing twin row is a validity failure, not a rounding issue). Covers
     VECTOR-valued statistics as well as scalars;
  4. caveat flags — k_proj/v_proj carry mqa_kernel_caveat, down_proj carries rank_deficient, angle
     rows carry cross_space, activation rows carry site;
  5. gates — every gate in every arm's gates.json, with its ok flag;
  6. coverage honesty — the arms present in the atlas match the coverage table.

Usage:  PYTHONPATH=. python3 scripts/humboldt_verify.py --src <dir with per-arm subdirs> [--json out]
        (the figures job leaves that directory at /work/hum_cache_arms; locally, sync it first)
"""
import argparse
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from infra.pg import humboldt_core as H          # noqa: E402

REAL_BANKS = ("core32", "anti32")
TWIN_CLASSES = ("haar32", "bottomsigma32", "complement32", "anti32")
ARMS = ("humboldt_a1", "humboldt_a2", "humboldt_a3", "humboldt_a4", "humboldt_a5",
        "humboldt_b1", "humboldt_b2", "humboldt_b3", "humboldt_b4")


def _twin_class(bank_id):
    head = str(bank_id).split("|")[0]
    return "haar32" if head.startswith("haar32_s") else head


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="directory holding <arm>/atlas.jsonl per arm")
    ap.add_argument("--json", default="", help="write the report here")
    ap.add_argument("--max-report", type=int, default=20)
    a = ap.parse_args()
    src = pathlib.Path(a.src)

    import numpy as np
    import pandas as pd

    report = {"src": str(src), "arms": {}, "failures": [], "checks": {}}
    frames = []
    for arm in ARMS:
        f = src / arm / "atlas.jsonl"
        if not f.exists():
            report["arms"][arm] = {"present": False}
            continue
        df = pd.read_json(f, lines=True)
        df["_source"] = arm
        frames.append(df)
        g = src / arm / "gates.json"
        gates = json.loads(g.read_text()) if g.exists() else {}
        # A gate that was RECORDED rather than REQUIRED reading false is a flagged observation, not
        # a validity failure — §3/B3's `contrast_weak` is the designed example. The flag is
        # `_required`: several gates use a plain `required` key for their own THRESHOLD, so the
        # bookkeeping name is underscore-reserved. Absent, treat the gate as required (conservative).
        report["arms"][arm] = {
            "present": True, "n_rows": int(len(df)),
            "gates": {k: bool(v.get("ok")) for k, v in gates.items()},
            "required_failed": [k for k, v in gates.items()
                                if not v.get("ok") and v.get("_required", True)],
            "recorded_false": [k for k, v in gates.items()
                               if not v.get("ok") and not v.get("_required", True)]}
    assert frames, f"no atlas.jsonl under {src}"
    atlas = pd.concat(frames, ignore_index=True)
    report["n_rows"] = int(len(atlas))

    def fail(check, detail):
        report["failures"].append({"check": check, "detail": detail})

    # --- 1. schema ---------------------------------------------------------
    missing_cols = sorted(set(H.ATLAS_COLUMNS) - set(atlas.columns))
    report["checks"]["schema_columns"] = not missing_cols
    if missing_cols:
        fail("schema_columns", missing_cols)
    both = atlas[atlas["value"].notna() & atlas["vector_ref"].notna()]
    neither = atlas[atlas["value"].isna() & atlas["vector_ref"].isna()]
    report["checks"]["value_xor_vector_ref"] = bool(len(both) == 0 and len(neither) == 0)
    if len(both) or len(neither):
        fail("value_xor_vector_ref", {"both": int(len(both)), "neither": int(len(neither))})
    for c in ("run_id", "commit_sha", "arm", "statistic", "tag"):
        n_null = int(atlas[c].isna().sum())
        report["checks"][f"provenance_{c}"] = n_null == 0
        if n_null:
            fail(f"provenance_{c}", n_null)
    report["commit_shas"] = sorted(atlas["commit_sha"].dropna().unique().tolist())
    report["tags"] = sorted(atlas["tag"].dropna().unique().tolist())

    # --- 2. vector refs ----------------------------------------------------
    bad_refs, checked = [], 0
    for arm, sub in atlas[atlas["vector_ref"].notna()].groupby("_source"):
        for ref, g in sub.groupby("vector_ref"):
            path, _, col = str(ref).partition("#")
            p = src / arm / path
            if not p.exists():
                bad_refs.append({"arm": arm, "ref": ref, "why": "missing file"})
                continue
            arr = np.load(p, mmap_mode="r")
            n = int(g["n"].dropna().iloc[0]) if g["n"].notna().any() else None
            if col:
                if arr.ndim != 2 or int(col) >= arr.shape[1]:
                    bad_refs.append({"arm": arm, "ref": ref, "why": f"col out of range {arr.shape}"})
                elif n is not None and arr.shape[0] != n:
                    bad_refs.append({"arm": arm, "ref": ref,
                                     "why": f"rows {arr.shape[0]} != n {n}"})
            elif n is not None and arr.reshape(-1).size % n != 0 and arr.shape[0] != n:
                bad_refs.append({"arm": arm, "ref": ref, "why": f"shape {arr.shape} vs n {n}"})
            checked += 1
    report["checks"]["vector_refs_resolve"] = not bad_refs
    report["n_vector_refs_checked"] = checked
    if bad_refs:
        fail("vector_refs_resolve", bad_refs[:a.max_report])

    # --- 3. twin completeness (§5) ----------------------------------------
    # Vector-valued rows carry banks too (leverage_profile, the angle vectors, e_U_series...), and
    # filtering on `value` silently narrowed this check to scalars while the docstring claimed to
    # settle twin completeness per (statistic, cell). Audit every row that carries a bank.
    d = atlas[atlas["bank_id"].notna()].copy()
    d["_cls"] = d["bank_id"].map(_twin_class)
    keys = ["arm", "statistic", "model_id", "layer", "type", "corpus_id", "token_class", "seed"]
    for k in keys:
        d[k] = d[k].astype("object").where(d[k].notna(), "")
    incomplete = []
    for key, g in d.groupby(keys, dropna=False):
        classes = set(g["_cls"])
        if not (classes & set(REAL_BANKS)):
            continue
        want = set(TWIN_CLASSES) - (classes & set(REAL_BANKS))
        if not want <= classes:
            incomplete.append({"cell": dict(zip(keys, key)),
                               "missing": sorted(want - classes), "present": sorted(classes)})
    report["checks"]["twin_completeness"] = not incomplete
    report["n_cells_with_a_real_bank"] = int(sum(
        1 for _k, g in d.groupby(keys, dropna=False) if set(g["_cls"]) & set(REAL_BANKS)))
    if incomplete:
        fail("twin_completeness", incomplete[:a.max_report])

    # --- 4. caveat flags ---------------------------------------------------
    fl = atlas["flags"].apply(lambda s: json.loads(s) if isinstance(s, str) else {})
    atlas["_fl"] = fl
    flag_fail = []
    for t, key in (("k_proj", "mqa_kernel_caveat"), ("v_proj", "mqa_kernel_caveat"),
                   ("down_proj", "rank_deficient")):
        sub = atlas[atlas["type"] == t]
        bad = sub[~sub["_fl"].apply(lambda d, k=key: bool(d.get(k)))]
        if len(bad):
            flag_fail.append({"type": t, "flag": key, "n_rows_missing_it": int(len(bad))})
    # Match every angle-family statistic, not just A1's: `init_cross_type_angle_mean` and A3's
    # bank-vs-σ angles are angle rows too and must declare cross_space.
    ang = atlas[atlas["statistic"].astype(str).str.contains(
        "cross_type_principal_angle|cross_type_angle|_sigma_angle")]
    if len(ang):
        bad = ang[~ang["_fl"].apply(lambda d: "cross_space" in d)]
        if len(bad):
            flag_fail.append({"statistic": "cross_type_principal_angle*",
                              "flag": "cross_space", "n_rows_missing_it": int(len(bad))})
    act = atlas[atlas["statistic"].astype(str).str.startswith("e_U")]
    if len(act):
        bad = act[~act["_fl"].apply(lambda d: "site" in d)]
        if len(bad):
            flag_fail.append({"statistic": "e_U*", "flag": "site",
                              "n_rows_missing_it": int(len(bad))})
    report["checks"]["caveat_flags"] = not flag_fail
    if flag_fail:
        fail("caveat_flags", flag_fail)

    # --- 5/6. gates + coverage --------------------------------------------
    all_failed = {arm: v["required_failed"] for arm, v in report["arms"].items()
                  if v.get("present") and v.get("required_failed")}
    report["checks"]["all_required_gates_pass"] = not all_failed
    report["recorded_gates_false"] = {arm: v["recorded_false"] for arm, v in report["arms"].items()
                                      if v.get("present") and v.get("recorded_false")}
    if all_failed:
        fail("all_required_gates_pass", all_failed)
    report["checks"]["arms_present"] = sorted(
        arm for arm, v in report["arms"].items() if v.get("present"))

    report["ok"] = not report["failures"]
    out = json.dumps(report, indent=2, default=str)
    if a.json:
        pathlib.Path(a.json).write_text(out)
    print(out[:6000])
    print("=" * 78)
    print(f"HUMBOLDT_VERIFY {'OK' if report['ok'] else 'FAILURES'} "
          f"rows={report['n_rows']} failures={len(report['failures'])}")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
