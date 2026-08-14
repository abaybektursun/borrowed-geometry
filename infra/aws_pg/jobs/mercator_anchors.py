"""§2 anchor preflight — every anchor MERCATOR cites, RECOMPUTED from its artifact.

Spec §2: "ALL recomputed at preflight — grep/pull, never transcribe." Spec §0.22: "every number
resolves to run id + file path + commit SHA." This job is the mechanical form of both. Nothing
here reads a number from prose, a memory note, a journal, or an agent's report; every value comes
out of a parquet or a metrics.json pulled from S3 in this run, and every row records the path it
came from.

It also RE-DERIVES two things the Wave-K critic flagged, rather than accepting the critic's own
numbers — a critic report is a confident agent report, and the house rule is that load-bearing
claims are verified from the artifact:

  * F4 / arm M-A7: DARWIN's REFEREE dose lookup matched a BOOLEAN key (Python bool is an int
    subclass), reported dose=0.0, and labelled it "REFEREE banked aggregate". This job walks
    REFEREE's metrics.json for genuinely numeric dose-hinted keys, re-derives the real dose curve
    from `.contrasts.incore*`, and re-fits the damage power law from
    `.motion_damage_census.rows[]`.
  * the "W1-D r=8 recovery = 75.3%" anchor the queue cites: searched for across every W1-D row and
    recorded as PRESENT or ABSENT, with what IS there in its place.

Runs on `r7i.2xlarge --no-weights`. FAIL LOUD: a missing artifact stops the job.
"""
import argparse
import json
import pathlib
import subprocess
import sys

import numpy as np

from infra.pg import mercator_core as M

BUCKET = M.BUCKET
ATLAS_S3 = f"s3://{BUCKET}/darwin/darwin_figs2/atlas.parquet"
NEEDED = {
    "func": f"s3://{BUCKET}/results/invcore_func/out/invariant_core_func.json",
    "tenant": f"s3://{BUCKET}/results/tenant_aggregate2/out/metrics.json",
    "erlangen_q": f"s3://{BUCKET}/results/erlangen_b_qksplit2/out/erlangen_m_into_textvqa.json",
    "erlangen_agg": f"s3://{BUCKET}/results/erlangen_agg3/out/erlangen_aggregate.json",
    "referee": f"s3://{BUCKET}/results/referee_aggregate4/out/metrics.json",
}
DOSE_KEY_HINTS = ("dose", "helpful", "gain", "lam")


def _pull(uri: str, dest: pathlib.Path) -> pathlib.Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["aws", "s3", "cp", uri, str(dest), "--region", "us-east-1"], check=True)
    assert dest.exists() and dest.stat().st_size > 0, f"empty pull from {uri}"
    return dest


def _walk(obj, path=""):
    """Every (dotted-path, value) leaf of a JSON tree."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from _walk(v, f"{path}.{k}" if path else k)
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from _walk(v, f"{path}[{i}]")
    else:
        yield path, obj


def _flag(row, key):
    """One key out of an atlas row's flags column."""
    f = json.loads(row["flags"]) if isinstance(row["flags"], str) else (row["flags"] or {})
    return f.get(key)


def _rows(df, arm, statistic=None):
    d = df[df["arm"] == arm]
    if statistic is not None:
        d = d[d["statistic"] == statistic]
    assert len(d), f"no rows for arm={arm} statistic={statistic} in {ATLAS_S3}"
    return d


# ---------------------------------------------------------------------------
# The anchors.
# ---------------------------------------------------------------------------
def anchor_func(p: pathlib.Path) -> dict:
    d = json.loads(p.read_text())
    base = d["capability_baseline"]["ppl"]
    abl = {int(k) if str(k).isdigit() else k: v for k, v in d["ablation"].items()} \
        if isinstance(d["ablation"], dict) else {int(r["k"]): r for r in d["ablation"]}
    k = max(x for x in abl if isinstance(x, int))
    c = d["contrast"]
    return {"source": str(p), "base_ppl": float(base), "k": int(k),
            "ppl_ablated": float(abl[k]["ppl_unt"]), "delta_ppl": float(c["dppl_unt"]),
            "matched_random_delta_ppl": float(c["rand_band"]["dppl_mean"]),
            "cites": "FUNC +49-ppl ablation"}


def anchor_tenant(p: pathlib.Path) -> dict:
    d = json.loads(p.read_text())
    fam = d["families"]["F-mechanism"]["adam_suppression"]
    return {"source": str(p), "adam_suppression": fam, "cites": "TENANT motion ratios"}


def anchor_erlangen(pq: pathlib.Path, pa: pathlib.Path) -> dict:
    q = json.loads(pq.read_text())
    a = json.loads(pa.read_text())
    got = {k: v for k, v in _walk(q) if k.endswith(("grad_ratio_median", "disp_ratio_median"))}
    got.update({f"agg::{k}": v for k, v in _walk(a)
                if k.endswith(("grad_ratio_median", "disp_ratio_median"))})
    assert got, f"no *_ratio_median keys in {pq} / {pa}"
    return {"source": [str(pq), str(pa)], "ratios": got,
            "cites": "ERLANGEN q_proj gradient ratio"}


def anchor_referee(p: pathlib.Path) -> dict:
    """M-A7 — the corrected dose anchor, plus the re-fitted damage power law.

    Two separate defects live here and are reported separately:
      (a) THE LOOKUP: which keys DARWIN's hint matcher actually hit, and whether any of them is a
          genuine number rather than a bool. `isinstance(True, int)` is True in Python, which is
          the whole bug.
      (b) THE ANCHOR: the real dose curve, read from the contrasts that carry λ in their names.
    """
    d = json.loads(p.read_text())
    leaves = dict(_walk(d))

    hit_keys = [k for k in leaves if any(h in k.lower() for h in DOSE_KEY_HINTS)]
    darwin_hits = {k: leaves[k] for k in hit_keys if isinstance(leaves[k], (int, float))}
    numeric_hits = {k: v for k, v in darwin_hits.items() if not isinstance(v, bool)}
    bool_hits = {k: v for k, v in darwin_hits.items() if isinstance(v, bool)}

    contrasts = d.get("contrasts", {})
    dose_curve = {}
    for name, c in contrasts.items():
        if not name.startswith("incore"):
            continue
        lam = "".join(ch for ch in name if ch.isdigit())
        if not lam:
            continue
        dose_curve[int(lam)] = {rk: [float(x["d"]) for x in c[rk]] for rk in ("task", "battery")
                                if rk in c}
    assert dose_curve, f"no incore<λ> contrasts in {p} — the dose curve cannot be re-derived"

    census = d.get("motion_damage_census", {}).get("rows", [])
    assert census, f"no motion_damage_census.rows in {p}"
    fits = {}
    for task in sorted({r.get("task") for r in census if r.get("task")}):
        sel = [r for r in census
               if r.get("task") == task and r.get("subspace") == "core"
               and r.get("motion_units", 0) > 0]
        if len(sel) < 3:
            continue
        x = np.log([r["motion_units"] for r in sel])
        # ratio scale: ppl / ppl_base. Recorded explicitly because the exponent DEPENDS on it
        # (raw Δppl gives a different slope), and the scale is the thing a reader must be told.
        y = np.log([r["ppl"] / r["ppl_base"] - 1.0 if "ppl_base" in r else r["ppl"] for r in sel])
        A = np.stack([x, np.ones_like(x)], axis=1)
        coef, *_ = np.linalg.lstsq(A, y, rcond=None)
        pred = A @ coef
        ss_res = float(((y - pred) ** 2).sum())
        ss_tot = float(((y - y.mean()) ** 2).sum())
        fits[task] = {"exponent": float(coef[0]), "intercept": float(coef[1]),
                      "r2_log": 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan"),
                      "n_points": len(sel), "scale": "ppl/ppl_base - 1"}
    return {"source": str(p), "cites": "REFEREE dose curve + damage power-law exponent",
            "dose_curve": dose_curve, "damage_power_law": fits,
            "defect_A7": {
                "hint_keys": DOSE_KEY_HINTS,
                "keys_matched_by_darwins_lookup": sorted(darwin_hits),
                "bool_keys_matched": bool_hits,
                "genuine_numeric_keys_matched": numeric_hits,
                "darwin_reported_dose": 0.0,
                "darwin_reported_source_label": "REFEREE banked aggregate",
                "correct_behaviour": ("no numeric dose-scale key exists in this artifact, so the "
                                      "honest value is the arm-local ladder with no REFEREE dose "
                                      "provenance"),
                "confirmed": len(numeric_hits) == 0 and len(bool_hits) > 0}}


def anchor_atlas(df) -> dict:
    """Every anchor that lives in the DARWIN atlas, read from the rows."""
    out = {}

    r = _rows(df, "W1-S", "motion_fraction")
    out["W1-S_breathe_ladder"] = {
        "cites": "W1-S breathe ladder rows",
        "by_bank": {str(b): float(g["value"].mean())
                    for b, g in r.groupby("bank_id")},
        "n_rows": int(len(r))}

    r = _rows(df, "W1-L", "edit_survival_error")
    out["W1-L_survival"] = {"cites": "W1-L survival errors",
                            "by_bank": {str(b): float(g["value"].mean())
                                        for b, g in r.groupby("bank_id")},
                            "n_rows": int(len(r))}

    r = _rows(df, "W0-9", "crystallization_step")
    out["W0-9_crystallization"] = {"cites": "W0-9 crystallization step",
                                   "values": [float(v) for v in r["value"]],
                                   "fractions": sorted({_flag(row, "as_fraction_of_training")
                                                        for _, row in r.iterrows()},
                                                       key=lambda z: (z is None, z))}

    r = _rows(df, "W2-F")
    inter = r[r["statistic"].str.contains("interaction", case=False, na=False)]
    assert len(inter), "no interaction statistic on arm W2-F"
    i0 = inter.iloc[0]
    hw = (float(i0["ci_hi"]) - float(i0["ci_lo"])) / 2.0
    out["W2-F_interaction"] = {
        "cites": "W2-F interaction + cells",
        "statistic": str(i0["statistic"]), "estimate": float(i0["value"]),
        "ci": [float(i0["ci_lo"]), float(i0["ci_hi"])], "ci_halfwidth": hw,
        "recomputed_composition_passes": bool(float(i0["value"]) <= hw),
        "flag_composition_passes": _flag(i0, "composition_passes"),
        "defect_D1": {"confirmed": _flag(i0, "composition_passes") is not None
                      and bool(_flag(i0, "composition_passes")) != bool(float(i0["value"]) <= hw),
                      "note": ("the summary field disagrees with the formula recomputed from the "
                               "same row's own inputs")}}

    r = _rows(df, "W1-D")
    cap = {}
    for _, row in r.iterrows():
        v = _flag(row, "captured_energy_fraction")
        if v is None:
            continue
        cap.setdefault(str(row["bank_id"] or _flag(row, "scheme") or "?"), []).append(float(v))
    hits_753 = [float(x) for x in r["value"].dropna() if abs(float(x) - 0.753) < 5e-4]
    out["W1-D_r8_recovery"] = {
        "cites": "W1-D r=8 recovery",
        "captured_energy_fraction_by_key": {k: sorted(v) for k, v in cap.items()},
        "queue_cited_0_753_present": bool(hits_753),
        "note": ("the queue cites '75.3% task recovery at r=8'. This row records whether any "
                 "W1-D value equals 0.753; if absent, MERCATOR must cite the measured capture "
                 "fractions instead and NOT the 75.3% figure")}

    r = _rows(df, "W1-I")
    out["W1-I_resonance"] = {"cites": "W1-I resonance energies",
                             "by_bank_statistic": {f"{row['bank_id']}::{row['statistic']}":
                                                   (None if row["value"] is None
                                                    else float(row["value"]))
                                                   for _, row in r.iterrows()}}

    cen = df[df["arm"].isin(["W0-3", "W0-4"])]
    assert len(cen), "no census rows (W0-3/W0-4)"
    cen_core = cen[cen["bank_id"] == "core32"]
    out["census"] = {
        "cites": "per-family census avoidance + spike counts",
        "note": "filtered to bank_id == core32; the all-bank average is a different number",
        "by_model_statistic": {
            f"{mid}::{st}": float(g["value"].mean())
            for (mid, st), g in cen_core.groupby(["model_id", "statistic"])
            if st in ("census_leverage_spike_count", "census_bottom_eigenvalue_fraction")}}

    ppl = {}
    for _, row in df.iterrows():
        for key in ("base_ppl", "ppl_base"):
            v = _flag(row, key)
            if v is not None:
                ppl.setdefault(float(v), set()).add(str(row["arm"]))
    out["base_ppl"] = {
        "cites": "base_ppl anchors",
        "distinct_values": {str(k): sorted(v) for k, v in sorted(ppl.items())},
        "n_distinct": len(ppl),
        "corpus_id_non_null_rows": int(df["corpus_id"].notna().sum()),
        "n_rows_total": int(len(df)),
        "defect_F10": {"confirmed": len(ppl) > 1 and int(df["corpus_id"].notna().sum()) == 0,
                       "note": ("multiple base_ppl anchors for one base model with corpus_id null "
                                "on every row — which eval window produced which anchor is not "
                                "recoverable from the artifact")}}
    return out


def anchor_provenance(df) -> dict:
    """Critic F2: per-arm row-level commit_sha, so a stale stamp is visible as data."""
    by_arm = {str(a): sorted({str(s) for s in g["commit_sha"]})
              for a, g in df.groupby("arm")}
    shas = sorted({s for v in by_arm.values() for s in v})
    return {"cites": "row-level provenance of the DARWIN atlas MERCATOR joins against",
            "distinct_commit_shas": shas, "n_distinct": len(shas), "by_arm": by_arm,
            "defect_F2": {"confirmed": len(shas) > 1,
                          "note": ("more than one commit_sha across the merged atlas: arms stamped "
                                   "with an older sha than the code that produced them cannot be "
                                   "cited as 'produced at <sha>' without this table")}}


def main():
    ap = argparse.ArgumentParser(description="MERCATOR §2 anchor preflight (recompute, never cite)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cache = out / "_pull"

    import pandas as pd
    atlas_p = _pull(ATLAS_S3, cache / "darwin_atlas.parquet")
    df = pd.read_parquet(atlas_p)
    assert len(df) > 0, f"{ATLAS_S3} is empty"
    print(f"[anchors] darwin atlas: {len(df)} rows, {df['arm'].nunique()} arms", flush=True)

    paths = {k: _pull(v, cache / f"{k}.json") for k, v in NEEDED.items()}

    res = {"recomputed_utc": M.utc_now(), "provenance": M.provenance(),
           "atlas_source": ATLAS_S3, "atlas_rows": int(len(df)),
           "artifact_sources": NEEDED,
           "anchors": {
               "FUNC": anchor_func(paths["func"]),
               "TENANT": anchor_tenant(paths["tenant"]),
               "ERLANGEN": anchor_erlangen(paths["erlangen_q"], paths["erlangen_agg"]),
               "REFEREE": anchor_referee(paths["referee"]),
               **anchor_atlas(df)},
           "atlas_provenance": anchor_provenance(df)}
    M.write_json(out, "anchors.json", res)

    # A compact human-readable table beside the JSON, so the freeze artifact is readable.
    lines = ["# MERCATOR §2 anchor recompute", "",
             f"Recomputed {res['recomputed_utc']} from artifacts pulled in this run.",
             f"DARWIN atlas: {ATLAS_S3} ({len(df)} rows).", "",
             "| anchor | source | key values |", "|---|---|---|"]
    for name, d in res["anchors"].items():
        src = d.get("source", ATLAS_S3)
        keys = {k: v for k, v in d.items() if k not in ("source", "cites", "note")}
        lines.append(f"| {name} | `{src}` | `{json.dumps(keys, default=str)[:400]}` |")
    (out / "ANCHORS.md").write_text("\n".join(lines) + "\n")

    print("ANCHORS_OK " + json.dumps({
        "n_anchors": len(res["anchors"]),
        "A7_dose_defect_confirmed": res["anchors"]["REFEREE"]["defect_A7"]["confirmed"],
        "D1_stale_field_confirmed": res["anchors"]["W2-F_interaction"]["defect_D1"]["confirmed"],
        "F10_base_ppl_confirmed": res["anchors"]["base_ppl"]["defect_F10"]["confirmed"],
        "F2_stale_sha_confirmed": res["atlas_provenance"]["defect_F2"]["confirmed"],
        "queue_0_753_present": res["anchors"]["W1-D_r8_recovery"]["queue_cited_0_753_present"]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
