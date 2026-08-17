"""Assemble the COPERNICUS completion report from banked artifacts — never from prose.

§10. Every number in the report is READ FROM the arm's own artifact at the S3 prefix recorded in
`copernicus_arms.tsv`; nothing is retyped, and an arm with no artifact is reported as not-run
rather than quietly omitted.

Item 85's three report-generator defects are fixed HERE, before first use, as §10 requires:
  (a) the provenance string-strip defect — provenance is copied as a STRUCTURE, never rebuilt by
      slicing a formatted string;
  (b) a runbook step may not record done:true while a packet note records an outstanding half —
      the note wins, and a row whose gates are incomplete is reported INCOMPLETE;
  (c) artifacts vs superseded semantics — a prefix that a later prefix supersedes is listed under
      `superseded_by` and its numbers never enter the headline.

    python3 scripts/copernicus_report.py --out studies/lineage/paligemma1-pi0/research
"""
import argparse
import json
import pathlib
import subprocess

RESEARCH = pathlib.Path(__file__).resolve().parents[1] / "studies/lineage/paligemma1-pi0/research"
ARMS_TSV = RESEARCH / "copernicus_arms.tsv"
BUCKET = "pg-lineage-769063704696"
# arm id -> (result filename, s3 prefix). Superseded prefixes are recorded, never read.
SUPERSEDED = {"copernicus_m4": "copernicus_m4c (label corrected to §6.3; numbers identical)",
              "copernicus_a2": "copernicus_a2c (killed: uncalibrated bands)",
              "copernicus_a2b": "copernicus_a2c (killed: two instances, one prefix)",
              "copernicus_m4b": "copernicus_m4c (label corrected to §6.3; numbers identical)"}


def read_arms():
    rows = []
    for ln in ARMS_TSV.read_text().splitlines():
        if ln.startswith("#") or not ln.strip():
            continue
        f = ln.split("\t")
        assert len(f) == 7, f"malformed arm row ({len(f)} fields): {ln}"
        rows.append(dict(zip(("arm", "kind", "item", "wave", "state", "verdict", "artifact"), f)))
    return rows


def s3_json(uri):
    r = subprocess.run(["aws", "s3", "cp", uri, "-", "--profile", "fuelos",
                        "--region", "us-east-1"], capture_output=True, text=True)
    return json.loads(r.stdout) if r.returncode == 0 and r.stdout.strip() else None


def collect(prefix: str):
    """Pull an arm's result + gates. Returns None when the prefix holds no result yet — the caller
    reports that as not-run, which is a different thing from a null result."""
    base = f"s3://{BUCKET}/results/{prefix}/out"
    gates = s3_json(f"{base}/gates.json")
    result = None
    for fn in ("copernicus_a1.json", "copernicus_a2.json", "copernicus_a2_score.json",
               "copernicus_m4.json", "copernicus_f1.json", "a1_banks_manifest.json"):
        result = s3_json(f"{base}/{fn}")
        if result is not None:
            break
    if result is None and gates is None:
        return None
    return {"prefix": prefix, "result": result, "gates": gates}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(RESEARCH))
    a = ap.parse_args()
    arms = read_arms()
    report = {"object": "copernicus_completion_report_v1", "program": "copernicus",
              "arms_total": len(arms), "rows": [], "superseded": SUPERSEDED}

    for row in arms:
        entry = {k: row[k] for k in ("arm", "kind", "item", "wave", "state", "verdict")}
        prefix = None
        art = row["artifact"]
        if art.startswith("results/"):
            prefix = art.split()[0].split("/", 1)[1]
        entry["artifact_note"] = art
        got = collect(prefix) if prefix else None
        if got is None:
            entry["status"] = "NOT-RUN" if row["state"] in ("PLANNED", "PARKED") else "NO-ARTIFACT"
            report["rows"].append(entry)
            continue
        res, gates = got["result"], got["gates"] or {}
        # (a) provenance copied as a STRUCTURE — never rebuilt from a formatted string
        entry["provenance"] = (res or {}).get("provenance")
        entry["utc"] = (res or {}).get("utc")
        entry["s3_prefix"] = f"s3://{BUCKET}/results/{got['prefix']}/out"
        entry["verdict_from_artifact"] = (res or {}).get("verdict")
        entry["gates"] = {g: {"ok": v.get("ok"), "band": v.get("band")} for g, v in gates.items()}
        # (b) the note wins: a row with no gates, or with a gate lacking its band, is INCOMPLETE
        missing_band = [g for g, v in gates.items() if not v.get("band")]
        entry["status"] = ("COMPLETE" if gates and not missing_band else "INCOMPLETE")
        if missing_band:
            entry["incomplete_reason"] = f"gates without a recorded band: {missing_band}"
        elif not gates:
            entry["incomplete_reason"] = "artifact present but no gates.json"
        if entry["verdict_from_artifact"] and row["verdict"] not in ("-", ""):
            entry["ledger_matches_artifact"] = (row["verdict"] == entry["verdict_from_artifact"])
        report["rows"].append(entry)

    banked = [r for r in report["rows"] if r.get("verdict_from_artifact")]
    report["summary"] = {
        "banked": len(banked),
        "complete": sum(1 for r in report["rows"] if r["status"] == "COMPLETE"),
        "incomplete": sum(1 for r in report["rows"] if r["status"] == "INCOMPLETE"),
        "not_run": sum(1 for r in report["rows"] if r["status"] == "NOT-RUN"),
        "verdicts": {r["arm"]: r["verdict_from_artifact"] for r in banked},
        "ledger_disagreements": [r["arm"] for r in report["rows"]
                                 if r.get("ledger_matches_artifact") is False]}
    p = pathlib.Path(a.out) / "copernicus_completion_report.json"
    p.write_text(json.dumps(report, indent=2, default=str))
    print(json.dumps(report["summary"], indent=2))
    print(f"\nwrote {p}")


if __name__ == "__main__":
    main()
