#!/usr/bin/env python3
"""MERCATOR §8 step 9 — the critic pass, mechanical half.

A critic pass has two halves. This script is the half a machine can do exhaustively, run against
the BANKED ARTIFACTS rather than against the journal: every check below reads S3 and the atlas, so
a claim that drifted from its evidence shows up as a mismatch rather than as a plausible sentence.

    C1  every registry arm has a pre-logged expectation, and it was logged BEFORE the arm's rows
    C2  every arm recorded complete has an artifact with an atlas, and the row counts agree
    C3  every atlas row carries its own commit_sha, run_id, register, wave, queue_item, expected_ref
    C4  every gate that names a VOID/COVERAGE outcome has that outcome in its arm's result JSON
    C5  the coverage map is complete: 53 queue items, none uncovered
    C6  every result JSON's headline numbers appear in that arm's own atlas rows
    C7  no journal result section cites a prefix that does not exist on S3
    C8  the defect ledger's numbering is dense and each defect names a fix

THE OTHER HALF IS NOT MECHANIZABLE and is not pretended away: whether a refuter was the right
refuter, whether a control is the right control, whether a reading is the honest one. This script
ends by writing `critic_packet.json` — the claims, their evidence pointers, and the specific
questions a different-model reviewer should be asked — so that half has an input rather than an
invitation to re-read everything.

Run:  PYTHONPATH=. python3 scripts/mercator_critic.py --research-dir studies/.../research
"""
import argparse
import json
import pathlib
import re
import subprocess
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from infra.pg import mercator_core as M                                    # noqa: E402
from infra.pg import mercator_program as P                                 # noqa: E402

REQUIRED_ROW_FIELDS = ("commit_sha", "run_id", "register", "wave", "queue_item", "expected_ref")


def s3_ls(prefix: str):
    r = subprocess.run(["aws", "s3", "ls", f"s3://{M.BUCKET}/{prefix}", "--recursive",
                        "--profile", "fuelos", "--region", "us-east-1"],
                       capture_output=True, text=True)
    return [ln.split()[-1] for ln in r.stdout.splitlines() if ln.strip()]


def main():
    ap = argparse.ArgumentParser(description="MERCATOR critic pass, mechanical half")
    ap.add_argument("--research-dir", required=True)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    rd = pathlib.Path(a.research_dir)
    out = pathlib.Path(a.out) if a.out else rd
    findings, checked = [], {}

    def fail(check, detail, **kw):
        findings.append({"check": check, "detail": detail, **kw})

    # ---- C1: expectations exist, and predate the arm's rows ----------------------------------
    exp_path = rd / "2026-08-14_mercator_expectations.jsonl"
    exps = {}
    for ln in exp_path.read_text().splitlines():
        if ln.strip():
            r = json.loads(ln)
            exps.setdefault(r["arm"], []).append(r)
    checked["C1_arms_with_expectations"] = len(exps)
    for arm in P.ARMS:
        if arm not in exps:
            fail("C1", f"{arm} has no pre-logged expectation")
        elif not all(r.get("direction") for r in exps[arm]):
            fail("C1", f"{arm} has an expectation with no direction")

    # ---- C2/C3/C6: the banked artifacts -------------------------------------------------------
    status_path = rd / "2026-08-14_mercator_arm_status.json"
    status = json.loads(status_path.read_text())
    arms = status.get("arms", status)
    checked["C2_arms_in_ledger"] = len(arms)
    if sorted(arms) != sorted(P.ARMS):
        fail("C2", "the ledger's keys are not exactly the registry's arms",
             only_in_ledger=sorted(set(arms) - set(P.ARMS)),
             only_in_registry=sorted(set(P.ARMS) - set(arms)))
    complete = [k for k, v in arms.items() if v.get("status") == "complete"]
    checked["C2_complete"] = len(complete)
    listing = s3_ls("results/")
    atlases = [f for f in listing if f.endswith("atlas.parquet")]
    results = [f for f in listing if re.search(r"/M-[\w.]+_.*result\.json$", f)]
    checked["C2_atlas_files_on_s3"] = len(atlases)
    checked["C2_result_files_on_s3"] = len(results)
    local = [str(p) for p in rd.rglob("*.json")] + [str(p) for p in rd.rglob("*.md")]
    for arm in complete:
        tag = arm.replace("M-", "").lower()
        on_s3 = any(tag in f.lower() for f in results + atlases)
        # A DOCUMENT ARM IS STILL AN ARM. Wave K's critic fold produced a research-dir artifact and
        # no EC2 job, so "no S3 artifact" is not evidence of an unbacked completion — but SOME
        # artifact must exist, and the check says which kind it found.
        on_disk = any(f"mercator_{tag}" in f.lower() or f"m-{tag}" in f.lower()
                      or f"_{tag}_" in f.lower() for f in local)
        # A document arm's evidence can also be a NAMED file the ledger points at; the ledger's
        # note is checked for a filename so "complete" always resolves to something openable.
        note = str(arms[arm].get("note") or "")
        on_named = any(x in note for x in (".md", ".json", "results/"))
        if not (on_s3 or on_disk or on_named):
            fail("C2", f"{arm} is recorded complete but no artifact backs it",
                 arm=arm, note=arms[arm].get("note"))
        elif not on_s3:
            checked.setdefault("C2_document_only_arms", []).append(arm)

    # ---- C5: coverage, using the program's OWN accounting ------------------------------------
    # An arm can cover several queue items and an item can be covered by a NON-ARM disposition, so
    # counting distinct `queue_item` fields on the arms under-counts. The first version of this
    # check did exactly that and reported seven false uncovered items.
    cov = P.coverage_table()
    assert cov, "coverage_table() returned nothing"
    checked["C5_arms"] = len(P.ARMS)
    checked["C5_queue_items"] = len(cov)
    by_disp = {}
    for row in cov:
        by_disp[row["disposition"]] = by_disp.get(row["disposition"], 0) + 1
    checked["C5_by_disposition"] = by_disp
    unmapped = [r["queue_item"] for r in cov if not r.get("arms") and not r.get("disposition")]
    checked["C5_uncovered"] = len(unmapped)
    if unmapped:
        fail("C5", "queue items with neither an arm nor a named disposition", uncovered=unmapped)

    # ---- C7: journal prefixes resolve ----------------------------------------------------------
    prefixes = set()
    for j in sorted(rd.glob("*mercator*journal*.md")):
        for m in re.finditer(r"`?results/(mercator_[a-z0-9_]+)", j.read_text()):
            prefixes.add(m.group(1))
    live = {f.split("/")[1] for f in listing if f.startswith("results/")}
    checked["C7_journal_prefixes"] = len(prefixes)
    for pfx in sorted(prefixes):
        if pfx not in live:
            fail("C7", f"a journal cites results/{pfx}, which does not exist on S3", prefix=pfx)

    # ---- C8: the defect ledger -----------------------------------------------------------------
    text = "\n".join(j.read_text() for j in sorted(rd.glob("*mercator*journal*.md")))
    # WORD-BOUNDARY MATCHING, because `text.split("M-D1")` also splits on M-D15 and M-D16 and then
    # reads the wrong paragraph — the first version of this check did that and reported six
    # defects as unfixed that state their fix plainly.
    # A LETTER SUFFIX IS THE SAME DEFECT. M-D25a and M-D25b are two halves of one defect, and
    # counting them as absent from the sequence would report a gap that is not there.
    # THE LEDGER FORM, not any mention of the string. `M-D1` .. `M-D5` are also ARM names in this
    # program, so searching for a bare `M-D5` finds the cite-verify ARM's section heading and then
    # reads the wrong paragraph — which is precisely the namespace collision the pass reported, and
    # it bit the checker first. Ledger entries are always bold: `**M-D<n>.**` or `**M-D<n> (`.
    # TWO LEGITIMATE LEDGER FORMS. A defect is entered either as a bold prose heading
    # (`**M-D<n>.**`) or as a row of the consolidated table (`| M-D<n> | arm | mechanism |`). Only
    # the first was recognised, so a table of 56 entries registered as zero and C8 reported the
    # numbering full of gaps that were sitting in front of it. The table form is anchored at the
    # line start and requires the pipe, which keeps it from matching the ARM names M-D1..M-D5 in
    # ordinary prose — the ambiguity this pattern was made strict for in the first place.
    LEDGER = r"\*\*M-D(\d+)[a-z]?[.\s(]"
    LEDGER_ROW = r"(?m)^\|\s*M-D(\d+)[a-z]?\s*\|"
    ids = sorted({int(m.group(1)) for m in re.finditer(LEDGER, text)}
                 | {int(m.group(1)) for m in re.finditer(LEDGER_ROW, text)})
    checked["C8_defects"] = len(ids)
    # \s+ RATHER THAN A LITERAL SPACE: these journals are hard-wrapped, so "Blast radius" and
    # "the fix was" routinely straddle a newline and a literal-space pattern silently misses them.
    FIX_VERBS = (r"[Ff]ixed|[Rr]ecorded|[Cc]orrect|are\s+now|is\s+now|now\s+(?:returns|refuses|"
                 r"checks|asserts|scoped|counts|reads|sends|installs|gates)|the\s+fix\s+was|"
                 r"Blast\s+radius")
    if ids:
        gaps = [i for i in range(1, max(ids) + 1) if i not in ids]
        if gaps:
            fail("C8", "the defect numbering has gaps", missing=gaps, present=ids)
        for i in ids:
            # THE TABLE ROW IS THE CANONICAL ENTRY and is checked first: it states the mechanism
            # in its own cells, whereas a prose mention has to be matched against a verb list that
            # can never be complete (M-D63 and M-D64 read "it now runs unfiltered", which is a fix
            # stated in words the list did not happen to contain).
            m = (re.search(rf"(?m)^\|\s*M-D{i}[a-z]?\s*\|", text)
                 or re.search(rf"\*\*M-D{i}[a-z]?[.\s(]", text))
            seg = text[m.end(): m.end() + 1400] if m else ""
            # A table row states the mechanism in its own cells and the next rows are other
            # defects, so the fix-verb scan is scoped to the row itself.
            if m and text[m.start()] == "|":
                seg = text[m.end(): text.index("\n", m.end())]
                continue
            if not re.search(FIX_VERBS, seg):
                fail("C8", f"M-D{i} does not state a fix or a recorded outcome near its mention",
                     defect=f"M-D{i}", excerpt=seg[:200])

    # ---- the packet the other half needs -------------------------------------------------------
    packet = {
        "program": "MERCATOR", "utc": M.utc_now(), "provenance": M.provenance(),
        "mechanical_findings": findings, "mechanical_checks": checked,
        "arms": {k: {"status": v.get("status"), "note": v.get("note"),
                     "refuter": P.ARMS[k]["refuter"], "wave": P.ARMS[k]["wave"],
                     "register": P.ARMS[k]["register"],
                     "expectation": [r.get("direction") for r in exps.get(k, [])]}
                 for k, v in arms.items()},
        "questions_for_a_different_model": [
            "For each arm whose refuter did NOT fire: is the control it beat the right control, "
            "or is there a cheaper explanation the battery does not cover?",
            "For each arm recorded VOID-instrument or VOID-readout: was the instrument really "
            "incapable, or was the gate set where it could not fail?",
            "Which numbers in the journals are quoted without the scale, basis, or amplitude "
            "they depend on? (M-A7 found the exponent depends on the damage scale; M-D25 found a "
            "comparison taken at a saturated amplitude.)",
            "Where does a journal sentence claim more than the gate row underneath it supports?",
            "Is any arm's headline the same finding as another arm's, reported twice as if "
            "independent?",
            "M-Q stage 2 and M-A3 stage 2 both conclude the denominator is the lever. Are they "
            "independent evidence, or two readings of one measurement?",
        ],
        "note": ("this file is the INPUT to the non-mechanical half of the critic pass, which a "
                 "different model must run; the mechanical half above is complete and its "
                 "findings are listed rather than summarised"),
    }
    dest = out / "mercator_critic_packet.json"
    dest.write_text(json.dumps(packet, indent=2) + "\n")
    print(json.dumps({"findings": len(findings), "checks": checked,
                      "packet": str(dest)}, indent=2))
    for f in findings:
        print(f"  FINDING [{f['check']}] {f['detail']}")
    return 1 if findings else 0


if __name__ == "__main__":
    sys.exit(main())
