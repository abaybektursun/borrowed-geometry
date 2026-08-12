"""DARWIN freeze (§9 step 3) — coverage enumeration, expectation rows, freeze stamp.

Everything the freeze must produce is RENDERED from `infra/pg/darwin_program.py`, so the
coverage table, the expectation store and the completion report cannot disagree with each other.

Run (from the darwin worktree):
    PYTHONPATH=. python3 scripts/darwin_freeze.py --out studies/lineage/paligemma1-pi0/research
    PYTHONPATH=. python3 scripts/darwin_freeze.py --check      # verify a freeze already exists

What it writes:
  <out>/2026-08-12_darwin_coverage.md    §3's coverage enumeration, every arm x cell
  <out>/2026-08-12_darwin_expectations.jsonl   §11 rows, one per arm, content-addressed
  infra/pg/darwin_freeze.json            the freeze stamp (tag + sha + utc + totals)

It does NOT create the git tag — that is one explicit command the executor runs after reading
this script's output, so a freeze cannot happen as a side effect of running a script.
"""
import argparse
import json
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from infra.pg import darwin_core as D          # noqa: E402
from infra.pg import darwin_program as P       # noqa: E402

FREEZE_TAG = "darwin-freeze"
STAMP = ROOT / "infra" / "pg" / "darwin_freeze.json"


def _git(*args):
    return subprocess.run(["git", "-C", str(ROOT), *args], check=True,
                          capture_output=True, text=True).stdout.strip()


def fork_check(spec_name: str) -> dict:
    """§0.2.2 fork prevention: the worktree spec must equal the director's copy on main.

    A mismatch is legitimate halt #1 — the executor must not proceed on a spec the director did
    not write.
    """
    mine = ROOT / "studies/lineage/paligemma1-pi0/research" / spec_name
    theirs = pathlib.Path("/Users/abaybektursun/projects/ntm-frozen-gemma"
                          "/studies/lineage/paligemma1-pi0/research") / spec_name
    assert mine.exists(), f"missing worktree spec {mine}"
    assert theirs.exists(), f"missing director spec {theirs}"
    same = mine.read_bytes() == theirs.read_bytes()
    return {"gate": "G0_fork", "passed": same, "worktree_spec": str(mine),
            "director_spec": str(theirs),
            "consequence": "" if same else "HALT — legitimate halt #1 (§0.2.2)"}


def render_coverage(rows) -> str:
    t = P.totals()
    out = ["# DARWIN — coverage enumeration (§3, frozen at `darwin-freeze`)", "",
           "Rendered from `infra/pg/darwin_program.py`; do not hand-edit. Every arm carries",
           "`claimed_by: darwin-executor` (§0.2.4 — one arm, one owner).", "",
           f"**{t['n_arms']} arms** — W0 {t['W0']} · W1 {t['W1']} · W2 {t['W2']} · "
           f"WP {t['WP']} · S2 {t['S2']}. Registers: ATLAS {t['ATLAS']} (no confirmatory weight) · "
           f"GRAD {t['GRAD']} · STAGE2 {t['STAGE2']}. "
           f"{t['n_with_incumbent']} arms name an incumbent; {t['n_with_dose']} carry a dose knob.",
           "",
           f"**{t['n_addendum_arms']} arm(s) enter by post-freeze ADDENDUM**, not by the frozen "
           f"spec: {', '.join(P.addendum_arms()) or '—'}. The frozen spec is never edited "
           f"(§0.2.2 fork check); a dated addendum file is the sanctioned channel.",
           ""]
    for w in P.WAVE_ORDER:
        wr = [r for r in rows if r["wave"] == w]
        if not wr:
            continue
        out += [f"## {w} ({len(wr)} arms)", "",
                "| arm | register | title | incumbent | dose knob | cap | status | source | REFUTER |",
                "|---|---|---|---|---|---|---|---|---|"]
        for r in wr:
            out.append(
                f"| {r['arm']} | {r['register']} | {r['title']} | {r['incumbent'] or '—'} | "
                f"{r['dose_knob'] or '—'} | {r['cap']} | {r['status']}"
                f"{(' (' + r['reason'] + ')') if r['reason'] else ''} | "
                f"{'spec' if r['source'] == P.SPEC_SOURCE else 'ADDENDUM'} | {r['refuter']} |")
        out.append("")
    out += ["## Expected directions (§11)", "",
            "One per arm, copied from the spec, logged BEFORE the arm runs. The surprise log is",
            "computed against these; no expectation may be edited after its arm runs",
            "(supersession = new row + reason).", "",
            "| arm | expected direction |", "|---|---|"]
    for r in rows:
        out.append(f"| {r['arm']} | {r['direction']} |")
    return "\n".join(out) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="studies/lineage/paligemma1-pi0/research")
    ap.add_argument("--spec", default="2026-08-12_darwin_program_spec.md")
    ap.add_argument("--check", action="store_true", help="verify an existing freeze, write nothing")
    a = ap.parse_args()

    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    rows = P.coverage_table()
    fork = fork_check(a.spec)

    if a.check:
        assert STAMP.exists(), "no freeze stamp — run without --check first"
        st = json.loads(STAMP.read_text())
        exp = D.Expectations(out / "2026-08-12_darwin_expectations.jsonl")
        missing = [r["arm"] for r in rows if not exp.by_arm(r["arm"])]
        assert not missing, f"frozen arms with no expectation row: {missing}"
        assert fork["passed"], f"FORK MISMATCH: {fork}"
        print(json.dumps({"freeze": st, "fork": fork, "n_arms": len(rows),
                          "n_expectations": len(exp.rows)}, indent=2))
        return

    assert fork["passed"], (
        f"HALT (legitimate halt #1, §0.2.2): the worktree spec differs from the director's copy. "
        f"{fork}")

    # §11 — every arm's expectation, logged now, before any Register-B contrast runs.
    exp = D.Expectations(out / "2026-08-12_darwin_expectations.jsonl")
    utc = D.utc_now()
    logged = 0
    for r in rows:
        if not exp.by_arm(r["arm"]):
            exp.log(r["arm"], refuter=r["refuter"], direction=r["direction"], utc=utc)
            logged += 1

    (out / "2026-08-12_darwin_coverage.md").write_text(render_coverage(rows))

    # A re-run must NOT restamp the freeze: the freeze is a moment, and an addendum that moved
    # it would erase the very ordering §11's blind protocol depends on. The original timestamp
    # and sha are carried forward; the re-run is recorded as an addendum event.
    prior = json.loads(STAMP.read_text()) if STAMP.exists() else {}
    events = list(prior.get("addendum_events", []))
    if prior and logged:
        events.append({"utc": utc, "arms_added": [r["arm"] for r in rows
                                                  if r["source"] != P.SPEC_SOURCE],
                       "commit_sha": _git("rev-parse", "HEAD")})
    stamp = {"program": D.PROGRAM, "tag": FREEZE_TAG,
             "commit_sha": prior.get("commit_sha", _git("rev-parse", "HEAD")),
             "branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
             "frozen_utc": prior.get("frozen_utc", utc),
             "addendum_events": events, "addendum_arms": P.addendum_arms(),
             "spec": a.spec, "fork_check": fork, "totals": P.totals(),
             "n_expectations": len(exp.rows), "n_expectations_logged_now": logged,
             "compute_policy": {"gpu_types": list(D.GPU_TYPES), "cpu_type": D.CPU_TYPE,
                                "forbidden": list(D.FORBIDDEN_INSTANCE_PREFIXES),
                                "optimizer_mechanics_arms": sorted(D.OPTIMIZER_MECHANICS_ARMS)},
             "source": "scripts/darwin_freeze.py"}
    STAMP.write_text(json.dumps(stamp, indent=2, sort_keys=True))
    print(json.dumps(stamp, indent=2, sort_keys=True))
    print(f"\ncoverage  -> {out / '2026-08-12_darwin_coverage.md'}")
    print(f"expects   -> {out / '2026-08-12_darwin_expectations.jsonl'} "
          f"({len(exp.rows)} rows, {logged} new)")
    print(f"\nNow tag the freeze explicitly:\n"
          f"  git -C {ROOT} tag -a {FREEZE_TAG} -m 'DARWIN freeze {utc}'")


if __name__ == "__main__":
    main()
