"""MENDEL freeze step 1 — mechanical verification of the §13 reuse ledger.

Every ledger row names a surface the program intends to REUSE. A row is verified when the surface
can be resolved, fetched and hashed HERE, not when a prose line says it exists: §0's provenance
rule and the epistemics creed's second commitment both say the artifact is the authority, and the
three retracted PRs behind the baseline rule are what happens when that is relaxed.

Output: studies/lineage/paligemma1-pi0/research/mendel_ledger.json — one row per surface with
{status, evidence}. A row that cannot be verified is reported UNVERIFIED with the reason, never
silently dropped; the freeze doc consumes this file and re-scopes the arms whose inputs are
missing (the spec's own BLOCKED-WITH-UNLOCK branch).

Runs on the control plane. Reads S3 metadata and the local tree only — no weights, no GPU.
"""
from __future__ import annotations

import argparse
import importlib
import json
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

BUCKET = "pg-lineage-769063704696"
AWS = ["--profile", "fuelos", "--region", "us-east-1"]


def s3_ls(prefix: str) -> list:
    """Object keys under a prefix, or [] if the prefix does not exist. Non-existence is a RESULT
    here (it decides whether an arm is runnable), so it is returned rather than raised."""
    r = subprocess.run(["aws", "s3", "ls", f"s3://{BUCKET}/{prefix}", "--recursive", *AWS],
                       capture_output=True, text=True)
    if r.returncode != 0:
        return []
    return [ln.split(None, 3)[3] for ln in r.stdout.splitlines() if len(ln.split(None, 3)) == 4]


def code_surface(dotted: str, attr: str | None = None) -> dict:
    """Verify a python surface exists by IMPORTING it — a grep hit proves a string is in a file,
    not that the symbol resolves under this tree's imports."""
    mod = importlib.import_module(dotted)
    where = pathlib.Path(mod.__file__).relative_to(ROOT).as_posix()
    if attr is None:
        return {"status": "REUSED", "module": where}
    assert hasattr(mod, attr), f"{dotted}.{attr} does not exist"
    obj = getattr(mod, attr)
    line = getattr(getattr(obj, "__code__", None), "co_firstlineno", None)
    return {"status": "REUSED", "module": where, "symbol": attr, "line": line}


def s3_surface(prefix: str, *, min_files: int = 1, pattern: str | None = None) -> dict:
    keys = s3_ls(prefix)
    if pattern:
        keys = [k for k in keys if pattern in k]
    if len(keys) < min_files:
        return {"status": "UNVERIFIED", "prefix": prefix, "n_files": len(keys),
                "reason": f"expected >= {min_files} files"
                          + (f" matching {pattern!r}" if pattern else "")}
    return {"status": "REUSED", "prefix": prefix, "n_files": len(keys),
            "example": keys[0], "latest": max(keys)}


LEDGER = {
    # ---- code surfaces (§13 rows 1, 2, 8) ----
    "energy_matched_subspace": lambda: code_surface(
        "infra.pg.conserved_core_probes", "energy_matched_subspace"),
    "m8_scorer_compare_to_baselines": lambda: code_surface(
        "infra.pg.mercator_predict", "compare_to_baselines"),
    "m8_measured_address": lambda: code_surface(
        "infra.pg.mercator_predict", "measured_address"),
    "write_fraction": lambda: code_surface("infra.pg.endow_writefrac", "write_fraction"),
    "overlap_stats": lambda: code_surface("infra.pg.darwin_w0", "overlap_stats"),
    "leverage": lambda: code_surface("infra.pg.humboldt_core", "leverage"),
    "load_bank": lambda: code_surface("infra.pg.humboldt_weights", "load_bank"),
    "atlas_writer": lambda: code_surface("infra.pg.humboldt_core", "Atlas"),
    "lineage_entities": lambda: code_surface("infra.pg.entities", "ENTITIES"),
    "quorum_core": lambda: code_surface("infra.pg.quorum_core"),
    "gestalt_splat": lambda: code_surface("infra.pg.gestalt_splat"),
    "tessera_core": lambda: code_surface("infra.pg.tessera_core"),
    "plenum_map": lambda: code_surface("infra.pg.plenum_map"),
    "latloc": lambda: code_surface("infra.pg.latloc"),
    "referee_hook": lambda: code_surface("infra.pg.referee_hook"),
    "tenant_core": lambda: code_surface("infra.pg.tenant_core"),

    # ---- banked artifacts (§4 data table) ----
    # 7 types x 18 layers of core32 = 126; the full battery is 900 files.
    "pg1_input_banks": lambda: s3_surface("humboldt/banks/", min_files=126,
                                          pattern="core32.npy"),
    "pg1_row_banks": lambda: s3_surface("mercator/banks/", min_files=100, pattern="core32.npy"),
    # q_proj ONLY x 18 layers (freeze amendment A4): the g2b census banked no other type.
    "gemma2b_banks": lambda: s3_surface("results/shackleton_census_g2b/out/banks/",
                                        min_files=18, pattern="core32.npy"),
    "gemma2b_actstats": lambda: s3_surface(
        "results/shackleton_r_v1_anchor_gemma2b/cells/anchor_gemma2b_actstats/", min_files=1),
    "m8_predicted_scores": lambda: s3_surface("results/mercator_w0gpu4/out/M-8/",
                                              min_files=10, pattern="predicted_score__"),
    "m8_result_json": lambda: s3_surface("results/mercator_w0gpu4/out/M-8/M-8_result.json"),
    "copernicus_a1_kgrid_banks": lambda: s3_surface("results/copernicus_a1_banks/out/",
                                                    min_files=2),
    "amundsen_am5_trajectory": lambda: s3_surface("results/amundsen_am5_cont3000/", min_files=1),
    "amundsen_am5b_trajectory": lambda: s3_surface("results/amundsen_am5b_cont5000/", min_files=1),
    "amundsen_am2_lrsweep": lambda: s3_surface("results/amundsen_am2_lrsweep/", min_files=1),
    "amundsen_am6_v3seeds": lambda: s3_surface("results/amundsen_am6_v3seeds/", min_files=1),
    "gestalt_atlases": lambda: s3_surface("results/gestalt_aggregate_final/", min_files=1),
    "gestalt_field_banks": lambda: s3_surface("results/gestalt_field/", min_files=1),
    "tessera_banks": lambda: s3_surface("results/tessera_agg/", min_files=1),
    "plenum_matrix": lambda: s3_surface("results/plenum_agg_final2/", min_files=1),
    "plenum_close": lambda: s3_surface("results/plenum_agg_close3/", min_files=1),
    "quorum_footprint": lambda: s3_surface("results/quorum_verdict/", min_files=1),
    "reprice_faculty": lambda: s3_surface("results/reprice_confirmationB/", min_files=1),
    "pcr_faculty": lambda: s3_surface("results/pcr_full/", min_files=1),
    "rfp_faculty": lambda: s3_surface("results/rfp_control/", min_files=1),
    "lacuna_faculty": lambda: s3_surface("results/lacuna_agg_final/", min_files=1),
    "copernicus_x1a_adapters": lambda: s3_surface("results/copernicus_x1a/", min_files=1),
    "copernicus_x1a2_adapters": lambda: s3_surface("results/copernicus_x1a2/", min_files=1),
    "referee_ladder": lambda: s3_surface("results/referee_aggregate4/", min_files=1),
    "latloc_confirm": lambda: s3_surface("results/latloc_confirm2/", min_files=1),
    "latablate_confirm": lambda: s3_surface("results/latablate_confirm/", min_files=1),
    "mercator_expectations": lambda: s3_surface("mercator/expectations.jsonl"),

    # ---- local tree artifacts ----
    "shackleton_v3_rows": lambda: local_surface(
        "studies/lineage/paligemma1-pi0/research/shackleton_v3_rows.jsonl"),
    "shackleton_v4_results": lambda: local_surface(
        "studies/lineage/paligemma1-pi0/research/shackleton_v4_results.json"),
    "shackleton_v2b_rows": lambda: local_surface(
        "studies/lineage/paligemma1-pi0/research/shackleton_v2b_rows.jsonl"),
    "amundsen_result": lambda: local_surface(
        "studies/lineage/paligemma1-pi0/research/2026-08-19_amundsen_result.md"),
    "amundsen_review": lambda: local_surface(
        "studies/lineage/paligemma1-pi0/research/2026-08-19_amundsen_review.md"),
    "research_index": lambda: local_surface("studies/lineage/RESEARCH_INDEX.md"),
}


def local_surface(rel: str) -> dict:
    p = ROOT / rel
    if not p.exists():
        return {"status": "UNVERIFIED", "path": rel, "reason": "absent from the tree"}
    from infra.pg.mendel_core import sha256_file
    return {"status": "REUSED", "path": rel, "bytes": p.stat().st_size,
            "sha256": sha256_file(p)}


def main():
    ap = argparse.ArgumentParser(description="MENDEL §13 reuse-ledger verification")
    ap.add_argument("--out", default="studies/lineage/paligemma1-pi0/research/mendel_ledger.json")
    a = ap.parse_args()

    rows = {}
    for name, fn in LEDGER.items():
        rows[name] = fn()
        print(f"[{rows[name]['status']:10}] {name}", flush=True)

    from infra.pg import humboldt_core as H
    unverified = sorted(k for k, v in rows.items() if v["status"] != "REUSED")
    doc = {"utc": subprocess.run(["date", "-u", "+%Y-%m-%dT%H:%M:%SZ"], check=True,
                                 capture_output=True, text=True).stdout.strip(),
           "provenance": H.provenance(), "bucket": BUCKET,
           "n_rows": len(rows), "n_verified": len(rows) - len(unverified),
           "unverified": unverified, "rows": rows}
    # Rewrite ONLY when something other than the clock moved. This file is tracked, and the
    # pre-launch gate requires a clean tree because `pg.package_code()` tars the working tree — so
    # a ledger that re-stamps its timestamp on every run turns a read-only audit into a blocked
    # launch. It did exactly that once.
    out = ROOT / a.out
    body = {k: v for k, v in doc.items() if k != "utc"}
    if out.exists():
        prev = json.loads(out.read_text())
        if {k: v for k, v in prev.items() if k != "utc"} == body:
            print(f"\n{doc['n_verified']}/{doc['n_rows']} RESOLVED, ledger unchanged -> {a.out}")
            return 0
    out.write_text(json.dumps(doc, indent=2, sort_keys=True))
    print(f"\n{doc['n_verified']}/{doc['n_rows']} RESOLVED -> {a.out}")
    print("RESOLVED means the surface EXISTS and imports. It does NOT mean it behaves: "
          "`energy_matched_subspace` sat in this ledger as verified while silently missing its "
          "own tolerance on 0-45% of calls. A reused surface still needs its own gate in the arm "
          "that reuses it.")
    if unverified:
        print("UNVERIFIED: " + ", ".join(unverified))
    return 0


if __name__ == "__main__":
    sys.exit(main())
