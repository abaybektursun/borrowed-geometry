"""Build the MENDELEEV roster (§12.1) from the spec's §3 tables. Deterministic; run
`python scripts/matrix_roster_build.py` → studies/lineage/cross-lineage/results/mendeleev_roster.json.
Every cell the spec assigns is a record; DONE cells carry their claim IDs. The roster is the single
source of truth for scripts/matrix_check.py.

DANGER — THIS SCRIPT REGENERATES THE ROSTER FROM SCRATCH. Every cell it emits is NEW (or PARKED).
The live roster is the program's EXECUTION STATE: RUNNING cells carry the instance handle that
`collect` needs, DONE/VOID cells carry the verdict and the artifact path, and six `ppl-rerun` cells
(the §6.5 forward fix, added 2026-09-03) exist ONLY in the live file — `build()` does not know about
them and would silently drop them. On 2026-09-03 an agent ran this script and reset every live cell
to NEW; it noticed and restored the file byte-identically, but nothing in the program stopped it.

So it now REFUSES: if the live roster exists and holds any cell whose status is not NEW, the write is
blocked and the reasons are printed. `--force-regenerate` overrides, and is only ever right when the
program is being restarted from zero. To ADD a cell to a live roster, append it to the JSON (that is
how the S_W/K_W and ppl-rerun cells landed) — do not regenerate."""
import argparse
import json
import pathlib

OUT = pathlib.Path(__file__).resolve().parents[1] / "studies/lineage/cross-lineage/results/mendeleev_roster.json"

# rows: id -> (session for behaviour cells, session for graft cells, session for recovery cells, lane).
# The VALUES are a scheduling decision and belong here; the KEY SET is the registry's and is checked
# against it below, so a row added to `matrix_models.ROWS` cannot silently miss the roster and a typo
# here cannot silently create a row that has no models. Four hand-typed row sets diverged from the
# registry in one day; `matrix_audit.audit_constants` sweeps the rest of them on every self-test.
ROWS = {
    "1a": {"beh": "S3", "graft": "S3", "rec": None, "lane": "aws"},
    "1b-pi0": {"beh": "S3", "graft": "S3", "rec": None, "lane": "aws"},
    "1b-pi05": {"beh": "S3", "graft": "S3", "rec": None, "lane": "aws"},
    "2": {"beh": "S1", "graft": None, "rec": "S2", "lane": "aws+vast80"},
    "2-10B": {"beh": "S3", "graft": None, "rec": "S3", "lane": "aws"},
    "3a": {"beh": "S4", "graft": None, "rec": None, "lane": "aws"},
    "3b": {"beh": "S4", "graft": "S5", "rec": "S5", "lane": "aws+vast80"},
    "3c-ER": {"beh": "S4", "graft": None, "rec": None, "lane": "aws"},
    "3c-Act": {"beh": "S4", "graft": "S5", "rec": "S5", "lane": "aws"},
    "4": {"beh": "S9", "graft": "S9", "rec": "S9", "lane": "vast-blackwell (GATED S9-pre)"},
    "5": {"beh": "S8", "graft": None, "rec": None, "lane": "aws"},
    "5b": {"beh": "S8", "graft": None, "rec": None, "lane": "aws"},
    "5c": {"beh": "S1b", "graft": "S1b", "rec": None, "lane": "aws"},
    "6": {"beh": "S8", "graft": None, "rec": None, "lane": "vast-h100"},
    "7a": {"beh": "S6", "graft": "S6", "rec": "S6", "lane": "aws"},
    "7b": {"beh": "S6", "graft": "S6", "rec": "S6", "lane": "aws"},
    "ctrl-g2": {"beh": "S3", "graft": None, "rec": None, "lane": "aws"},
    "ctrl-g1": {"beh": "S3", "graft": None, "rec": None, "lane": "aws"},
}

def _assert_rows_are_the_registrys():
    from infra.pg import matrix_models as _MM
    missing, stray = set(_MM.ROWS) - set(ROWS), set(ROWS) - set(_MM.ROWS)
    assert not (missing or stray), (
        f"the roster's row table has drifted from matrix_models.ROWS: missing {sorted(missing)}, "
        f"not a row {sorted(stray)} — add the scheduling entry, or fix the typo")


_assert_rows_are_the_registrys()
BEH_ALL = ["S", "S-k", "F1", "F2", "F3", "F4", "F5", "H", "K", "RFP", "ppl"]
AT_ROWS = {"2", "3b", "7a", "7b"}
DONE = {  # (row, col) -> claim ids   (re-read, never re-run; S/K re-scored at 570 only)
    ("1a", "S"): ["C2"], ("1a", "K"): ["C2"], ("1a", "RFP"): ["C2"], ("1a", "REC"): ["C16"], ("1a", "O"): ["C2"],
    ("1b-pi0", "S"): ["C3"], ("1b-pi0", "K"): ["C3"], ("1b-pi0", "RFP"): ["C3"], ("1b-pi0", "REC"): ["C16"], ("1b-pi0", "O"): ["C3"],
    ("1b-pi05", "S"): ["C3"], ("1b-pi05", "K"): ["C3"], ("1b-pi05", "RFP"): ["C3"], ("1b-pi05", "O"): ["C3"],
    ("2", "S"): ["C1"], ("2", "K"): ["C1"], ("2", "G"): ["C4"], ("2", "W"): ["C5"], ("2", "REC-r512"): ["C14", "C15"], ("2", "O"): ["C5"],
    ("2-10B", "O"): ["C17"],
    ("5", "S"): ["C13"], ("5", "K"): ["C13"],
}
U_ROWS = {"2", "3a", "3b", "3c-ER", "5", "7a", "7b", "4"}
# §6.10: the WMDP readouts on BOTH members of an unlearning row. The rule is the recovery job's own
# (`matrix_recovery._parse`: `unlearn = row.startswith("7")`), not a hand-listed row, so the two cannot
# drift; 7b is PARKED below for licence access, exactly like the rest of that row.
# Added 2026-09-03: the §6.10 verdict had NO reachable path to a number. `S_W`/`K_W` are the parent's
# WMDP skill and knowledge margin, only the behaviour cell loads the parent, and no cell asked for them —
# so `matrix_recovery`'s dose-0 identity gate stamped "ABSENT in behaviour cell" and its S_W_rec/K_W_rec
# fractions stamped "ABSENT (parent record not in the behaviour cell)" on every real run.
UNLEARN_ROWS = {r for r in ROWS if r.startswith("7")}
P_ROWS = {"2", "3b", "5c", "7a", "7b", "4"}
# Hand-typed row sets keep diverging from the registry that already knows the answer — POLICY_ROWS vs
# o_tasks (19 cells), S3_CACHED vs the bucket listing (116 GB unused), 3c-Act's pin vs its own config
# (13 cells, twice). This was the fourth: it named 11 rows while `o_tasks()` is non-empty on 5, so six
# rows (1b-pi0, 1b-pi05, 3c-Act, 4, 7a, 7b) each bought an O cell whose only output is
# "not measured here". Ask the registry.
def _o_rows():
    from infra.pg import matrix_models as _MM
    return {r for r in _MM.ROWS if _MM.o_tasks(r)}


O_ROWS = _o_rows()
G_ROWS = {"1a", "1b-pi0", "1b-pi05", "3b", "3c-Act", "5c", "7a", "7b", "4"}
REC3 = {"2", "3b"}                       # three recipes
REC_LORA = {"2-10B", "3c-Act", "7a", "7b", "4"}
REH = {"2", "3b", "4"}; GB = {"2", "3b"}; SUB = {"2", "3b", "4"}; IM = {"2", "3b"}
INS = {"2", "5", "5b", "5c"}
EST = {"beh": (0.15, 0.4), "U": (0.05, 0.15), "P": (0.3, 0.8), "O": (0.3, 0.8), "G": (1.0, 2.5), "W": (0.8, 2.0),
       "REC-full": (2.0, 4.0), "REC-r512": (1.5, 3.5), "REC-r64": (1.5, 3.5), "REH": (2.0, 4.0), "GB": (0.5, 1.2),
       "SUB": (0.1, 0.3), "IM": (4.0, 9.0), "INS": (2.0, 5.0)}


def cell(row, col, session, lane, kind, status="NEW", claims=None, depends=None):
    h, usd = EST[kind]
    if row == "4":
        h, usd = h * 4, usd * 12
    if status == "DONE":
        h, usd = 0.0, 0.0
    return {"id": f"{row}:{col}", "row": row, "col": col, "session": session, "lane": lane, "status": status,
            "claim_ids": claims or [], "artifact": None, "est_gpu_h": h, "est_usd": usd, "depends_on": depends or []}


def build():
    cells = []
    for row, r in ROWS.items():
        for col in BEH_ALL:
            st, cl = ("DONE", DONE[(row, col)]) if (row, col) in DONE else ("NEW", None)
            cells.append(cell(row, col, r["beh"], r["lane"], "beh", st, cl,
                              depends=["5c:K-posctrl"] if col == "K" and row != "5c" else []))
        if row in AT_ROWS:
            cells.append(cell(row, "A", r["beh"], r["lane"], "beh"))
            cells.append(cell(row, "TQ", r["beh"], r["lane"], "beh"))
        if row in U_ROWS:
            cells.append(cell(row, "U", r["beh"], r["lane"], "U"))
        if row in UNLEARN_ROWS:
            for col in ("S_W", "K_W"):
                cells.append(cell(row, col, r["beh"], r["lane"], "beh"))
        if row in P_ROWS:
            cells.append(cell(row, "P", "S1" if row == "2" else r["beh"], r["lane"], "P"))   # row-2 P rides the S1 model load
        if row in O_ROWS:
            st, cl = ("DONE", DONE[(row, "O")]) if (row, "O") in DONE else ("NEW", None)
            cells.append(cell(row, "O", r["beh"], r["lane"], "O", st, cl))
        if row in G_ROWS or (row, "G") in DONE:
            st, cl = ("DONE", DONE[(row, "G")]) if (row, "G") in DONE else ("NEW", None)
            cells.append(cell(row, "G", r["graft"] or "S2", r["lane"], "G", st, cl))
        if (row, "W") in DONE or row in G_ROWS:
            st, cl = ("DONE", DONE[(row, "W")]) if (row, "W") in DONE else ("NEW", None)
            c = cell(row, "W", r["graft"] or "S2", r["lane"], "W", st, cl, depends=[f"{row}:G"])
            c["conditional_on"] = "G finds a band (§6.4); 5c runs as the negative control regardless"
            cells.append(c)
        if row == "2-10B":
            c = cell(row, "G", "S6", "vast80", "G"); c["status"] = "PARKED"; c["reason"] = "two 10B copies exceed the L40S; runs if a Vast 80 GB slot is free after S6"; cells.append(c)
        if row == "3c-ER":
            c = cell(row, "G", "S5", r["lane"], "G"); c["conditional_on"] = "S-lost >= 0.3 on 3c-ER"; cells.append(c)
        if (row, "REC") in DONE:
            cells.append(cell(row, "REC-r512", r["rec"] or "S3", r["lane"], "REC-r512", "DONE", DONE[(row, "REC")]))
        if row in REC3:
            for rec in ("REC-full", "REC-r512", "REC-r64"):
                st, cl = ("DONE", DONE[(row, rec)]) if (row, rec) in DONE else ("NEW", None)
                lane = "vast80" if (rec == "REC-full" and row != "2") else "aws"   # row-2 full-FT fits the L40S (38 GB nominal)
                cells.append(cell(row, rec, r["rec"], lane, rec, st, cl, depends=["5c:K-posctrl"]))
        if row in REC_LORA:
            lane = "vast80" if row == "2-10B" else r["lane"]    # r512 on a 10B pair ≈ 51 GB > L40S
            cells.append(cell(row, "REC-r512", r["rec"], lane, "REC-r512", depends=["5c:K-posctrl", "2:recipe-invariance"]))
        if row in REH:
            cells.append(cell(row, "REH", r["rec"], r["lane"], "REH", depends=[f"{row}:REC-r512"]))
        if row in GB:
            cells.append(cell(row, "GB", r["rec"], r["lane"], "GB", depends=[f"{row}:REC-r512"]))
        if row in SUB:
            cells.append(cell(row, "SUB", r["rec"], "aws", "SUB", depends=[f"{row}:REC-r512", f"{row}:IM"]))
        if row in IM:
            c = cell(row, "IM", r["rec"], "aws", "IM"); c["note"] = "runs BEFORE SUB in the same pack: the arith IM adapter is SUB's unrelated-update null (§6.6)"; cells.append(c)
        if row in INS:
            cells.append(cell(row, "INS", "S8", r["lane"], "INS"))
    # §6.13 shuffle controls: K option-shuffle null per row with K; permuted-label recovery control on REC3 rows
    for row, r in ROWS.items():
        cells.append(cell(row, "K-shuffle-null", r["beh"], r["lane"], "beh", depends=["5c:K-posctrl"]))
    for row in REC3:
        cells.append(cell(row, "REC-permuted-label-ctrl", ROWS[row]["rec"], "aws", "REC-r512", depends=[f"{row}:REC-r512"]))
    # D28: fair-scratch twins (primary recipe unconditional; full/r64 conditional on a stuck run) + healthy-trained ceilings
    for row in sorted(REC3 | REC_LORA - {"4"}):
        st, cl = ("DONE", ["C15"]) if row == "2" else ("NEW", None)
        cells.append(cell(row, "REC-r512-scratch", ROWS[row]["rec"], "aws", "REC-r512", st, cl, depends=[f"{row}:REC-r512"]))
    for row in REC3:
        for rec in ("REC-full", "REC-r64"):
            c = cell(row, rec + "-scratch", ROWS[row]["rec"], "vast80" if (rec == "REC-full" and row != "2") else "aws", rec, depends=[f"{row}:{rec}"])
            c["conditional_on"] = "the recipe's recovery run is stuck at ln4 - 0.05 (§6.6 recovery_void needs the twin)"; cells.append(c)
        c = cell(row, "REC-healthy-trained", ROWS[row]["rec"], "aws", "REC-r512", depends=[]); c["est_gpu_h"], c["est_usd"] = 0.7, 1.5
        c["note"] = "healthy before-model, r512, 4k items: the teaching ceiling (Q-L3)"; cells.append(c)
    # gates as pseudo-cells
    cells.append({"id": "5c:K-posctrl", "row": "5c", "col": "K-posctrl", "session": "S1b", "lane": "aws", "status": "NEW",
                  "claim_ids": [], "artifact": None, "est_gpu_h": 0.2, "est_usd": 0.5, "depends_on": []})
    cells.append({"id": "2:recipe-invariance", "row": "2", "col": "recipe-invariance", "session": "S2", "lane": "aws",
                  "status": "NEW", "claim_ids": [], "artifact": None, "est_gpu_h": 0.0, "est_usd": 0.0,
                  "depends_on": ["2:REC-full", "2:REC-r512", "2:REC-r64"]})
    c = cell("4", "REC-hosted", "S9", "hosted-lora", "REC-r512"); c["status"] = "PARKED"; c["reason"] = "confound 18: hosted LoRA is a separate labelled cell, never merged"; cells.append(c)
    cells.append({"id": "4:S9-pre", "row": "4", "col": "load-test", "session": "S9-pre", "lane": "vast-blackwell",
                  "status": "NEW", "artifact": None, "claim_ids": [], "est_gpu_h": 1.5, "est_usd": 12.0, "depends_on": [],
                  "note": "max_billed_h 2, hard cap $12 (B2 v2.3)"})
    cells.append({"id": "noether:W1", "row": "2", "col": "NOETHER-W1", "session": "S7", "lane": "aws", "status": "NEW",
                  "artifact": None, "claim_ids": ["C12"], "est_gpu_h": 3.0, "est_usd": 7.0, "depends_on": []})
    cells.append({"id": "noether:W2W3", "row": "2,5b,5c", "col": "NOETHER-W2W3", "session": "S10", "lane": "aws", "status": "NEW",
                  "artifact": None, "claim_ids": [], "est_gpu_h": 6.0, "est_usd": 15.0, "depends_on": ["noether:W1"]})
    # 2026-09-03: HF licence not accepted on the account for these repos (403 on config.json with the SSM token);
    # accepting a licence is a user action the executor may not take — the rows are PARKED-access, not skipped.
    BLOCKED_ACCESS = {"7b": "meta-llama/Meta-Llama-3-8B-Instruct returns 403 (licence acceptance needed on the HF account)",
                      "5b": "google/medgemma-4b-pt returns 403 (licence acceptance needed on the HF account)"}
    # 2026-09-03 (user directive): EVERY cell is produced by this pipeline, with real-inference samples
    # (spec §12.11) and the corrected two-surface readouts. Inherited DONE cells are re-run rather than
    # re-read: a cell whose record carries no samples is not quotable under the frozen rule, and re-running
    # them turns the prior claims (C1-C5, C13-C17) into a replication by an independently rebuilt pipeline
    # — which, after the I1 episode, is worth more than the GPU-hours it costs.
    for c in cells:
        if c["status"] == "DONE":
            c["status"] = "NEW"; c["reproduces"] = c.get("claim_ids", [])
            h, usd = EST.get(c["col"], EST["beh"]) if c["col"] in EST else EST["beh"]
            c["est_gpu_h"], c["est_usd"] = h, usd
    for c in cells:
        if c["row"] in BLOCKED_ACCESS and c["status"] == "NEW":
            c["status"] = "PARKED"; c["reason"] = BLOCKED_ACCESS[c["row"]]
    for c in cells:
        if c["row"] == "4" and c["id"] != "4:S9-pre":
            c["status"] = "PARKED"; c["depends_on"] = list(set(c["depends_on"] + ["4:S9-pre"]))
    return {"program": "MENDELEEV", "spec": "studies/lineage/cross-lineage/research/2026-09-02_mendeleev_spec.md",
            "sessions": ["S1", "S1b", "S2", "S3", "S4", "S5", "S6", "S7", "S8", "S9-pre", "S9", "S10", "S11"],
            "cells": cells}


def refuse_reasons(r):
    """Why regenerating over the LIVE roster would destroy state. [] = safe to overwrite.

    Two independent losses, both real on 2026-09-03: cells whose status is not NEW (their handle,
    artifact and verdict are only in the live file — `build()` emits NEW), and cells `build()` does
    not produce at all (`ppl-rerun`, appended by hand), which a regenerate deletes outright."""
    if not OUT.exists():
        return []
    live = json.loads(OUT.read_text())["cells"]
    from collections import Counter
    reasons = []
    stale = Counter(c["status"] for c in live if c["status"] != "NEW")
    if stale:
        ids = sorted(c["id"] for c in live if c["status"] != "NEW")
        reasons.append(f"{sum(stale.values())} live cell(s) are not NEW ({dict(sorted(stale.items()))}) — "
                       f"regenerating resets every one of them to NEW and drops its handle/artifact/verdict: "
                       f"{ids[:6]}{' …' if len(ids) > 6 else ''}")
    unknown = sorted({c["id"] for c in live} - {c["id"] for c in r["cells"]})
    if unknown:
        reasons.append(f"{len(unknown)} live cell(s) this script does not build would be DELETED: {unknown}")
    return reasons


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--force-regenerate", action="store_true",
                    help="overwrite the live roster even though it holds execution state (DESTRUCTIVE)")
    a = ap.parse_args()
    r = build()
    reasons = refuse_reasons(r)
    if reasons and not a.force_regenerate:
        print(f"REFUSING to overwrite {OUT.relative_to(OUT.parents[4])}: it holds live execution state.")
        for why in reasons:
            print(f"  - {why}")
        print("  To add cells, append them to the JSON. To restart the program from zero, pass "
              "--force-regenerate.")
        raise SystemExit(1)
    if reasons:
        print("--force-regenerate: overwriting live execution state anyway —")
        for why in reasons:
            print(f"  - {why}")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(r, indent=1))
    from collections import Counter
    c = Counter(x["status"] for x in r["cells"]); s = Counter(x["session"] for x in r["cells"])
    usd = sum(x["est_usd"] for x in r["cells"] if x["status"] != "PARKED")
    print(f"roster: {len(r['cells'])} cells; {dict(c)}; est ex-parked ≈ ${usd:.0f}; per session {dict(sorted(s.items()))}")
