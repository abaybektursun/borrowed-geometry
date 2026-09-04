"""MENDELEEV program check (N12, §12.1): roster counts, HANDOFF gate, ledger-citation lint, status doc.

  python scripts/matrix_check.py            # print counts + regenerate MENDELEEV_STATUS.md
  python scripts/matrix_check.py --launch S2  # refuse (exit 1) unless HANDOFF_S1*.md exists and no RUNNING cell lacks a handle
  python scripts/matrix_check.py --lint <result.md>   # bare numbers without a claim ID / artifact path on the same line
  python scripts/matrix_check.py --coverage   # every NEW cell the launch QUEUE does not name, by row; exit 1 if launchable

Pure python; run locally. The first printed line is ALWAYS the run/unrun/parked count over the full roster."""
import argparse
import json
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
ROSTER = ROOT / "studies/lineage/cross-lineage/results/mendeleev_roster.json"
RESEARCH = ROOT / "studies/lineage/cross-lineage/research"
STATUS = RESEARCH / "MENDELEEV_STATUS.md"
# the Vast harness's spend ledger (infra/vast/program.json "ledger"): one row per rental, written by
# controller.py rent {rental, session, instance_id, offer_id, machine_id, image, interruptible_bid,
# auto_respawn, created_utc, status, realized_usd} and stamped by watchdog.py / `controller.py ledger`
# (host_verdict, load_min, billing, realized_usd). Empty ledger = [] (created 2026-09-03).
LEDGER = RESEARCH / "mendeleev_spend.json"
ORDER = ["S1", "S1b", "S2", "S3", "S4", "S5", "S6", "S7", "S8", "S9-pre", "S9", "S10", "S11"]


def load():
    return json.loads(ROSTER.read_text())


def counts(r):
    from collections import Counter
    c = Counter(x["status"] for x in r["cells"])
    return {"total": len(r["cells"]), "DONE": c.get("DONE", 0), "RUNNING": c.get("RUNNING", 0),
            "NEW": c.get("NEW", 0), "VOID": c.get("VOID", 0), "PARKED": c.get("PARKED", 0),
            "FAILED": c.get("FAILED", 0)}


def headline(r):
    """FAILED is named, and the buckets are asserted to sum to the roster. Until 2026-09-03 this line
    listed run/running/unrun/parked and simply DROPPED FAILED, so the six numbers did not add up and a
    failed cell was invisible in the one line the runbook makes mandatory. That was survivable only
    because `collect` was silently closing nothing (its `--session` default swept S1 alone): the same
    cells were being over-reported as RUNNING instead. Fixing collect without this turns one misreport
    into another — 116 cells closed at once and 101 of them would have vanished from the headline."""
    c = counts(r)
    named = c["DONE"] + c["VOID"] + c["RUNNING"] + c["NEW"] + c["PARKED"] + c["FAILED"]
    assert named == c["total"], f"headline buckets sum to {named}, roster holds {c['total']} cells"
    return (f"MENDELEEV roster: {c['total']} cells — run {c['DONE'] + c['VOID']} (DONE {c['DONE']}, VOID {c['VOID']}), "
            f"running {c['RUNNING']}, failed {c['FAILED']}, unrun {c['NEW']}, parked {c['PARKED']}")


def handoff_ok(session):
    i = ORDER.index(session)
    if i == 0:
        return True, "first session"
    prev = ORDER[i - 1]
    hits = list(RESEARCH.glob(f"HANDOFF_{prev}*.md"))
    return (len(hits) > 0), (f"HANDOFF for {prev}: {[h.name for h in hits]}" if hits else f"HANDOFF_{prev}.md MISSING")


def vast_spend():
    """Per-session realised Vast $ from the ledger. An unreconciled row (realized_usd None) counts 0
    until `controller.py ledger` pulls the invoice — the open-row count says how many are pending."""
    rows = json.loads(LEDGER.read_text()) if LEDGER.exists() else []
    by = {}
    for x in rows:
        by[x.get("session")] = by.get(x.get("session"), 0.0) + (x.get("realized_usd") or 0.0)
    pending = sum(1 for x in rows if x.get("realized_usd") is None)
    return by, len(rows), pending


def running_without_handle(r):
    return [x["id"] for x in r["cells"] if x["status"] == "RUNNING" and not x.get("artifact")]


NUM = re.compile(r"(?<![A-Za-z_/])\d+\.\d+")
CITE = re.compile(r"\bC\d{1,3}\b|metrics\.json|\.json|results/|artifacts?/|`[^`]*\.md[^`]*`|§|http")


def lint(path):
    """Bare numbers with no claim ID / artifact path.

    One exemption, and it is narrow on purpose: a line marked `PREDICTION` in a pre-registration has no
    artifact BY CONSTRUCTION — the whole point is that it is written before the data exists. Demanding
    provenance there would push a prereg toward either citing nothing or, worse, being written after the
    run so its numbers could cite something. The exemption is counted and REPORTED, never silent, so a
    real number cannot be laundered as a prediction without that showing up in the count.
    """
    bad, predicted = [], 0
    for n, line in enumerate(pathlib.Path(path).read_text().splitlines(), 1):
        if line.startswith("|") and ("---" in line):
            continue
        if NUM.search(line) and not CITE.search(line):
            if "PREDICTION" in line:
                predicted += 1
                continue
            bad.append((n, line.strip()[:110]))
    return bad, predicted


MANIFESTS = ROOT / "infra/vast/manifests"


def _sig(job, args):
    """What a job invocation IS — (module, row, recipe, arm, flags) — ignoring `--smoke`,
    `--behaviour-metrics`, `--cols` and `--halves`, which say how much of it is run, not which cell it
    is. Both sides of the comparison are built by this one function."""
    t = args.split()
    val = lambda k, d: t[t.index(k) + 1] if k in t else d
    flags = tuple(sorted(f for f in ("--gb", "--sub", "--im", "--load-test-only") if f in t))
    return (job.rsplit(".", 1)[-1], val("--row", ""), val("--recipe", "r512"), val("--arm", "rec"), flags)


def vast_planned():
    """{signature: [manifest]} over `infra/vast/manifests/mdl_*.json`, plus `_cell_ids` -> {cell_id:
    [manifest]}. The Vast lane has NO queue — `scripts/matrix_vast.py rent --pack <gid>` is
    operator-driven and the static manifests are hand-written — so this is the only artifact that says
    what that lane can actually rent today."""
    out = {"_cell_ids": {}}
    for p in sorted(MANIFESTS.glob("mdl_*.json")):
        m = json.loads(p.read_text())
        for cid in str(m.get("cell_id", "")).split(","):
            if cid.strip():
                out["_cell_ids"].setdefault(cid.strip(), []).append(p.name)
        for c in m.get("cells", []):
            if c.get("id") != "smoke":
                out.setdefault(_sig(c.get("job", ""), c.get("args", "")), []).append(p.name)
    return out


def coverage(r):
    """Does the launch QUEUE name every unrun roster cell? Returns (groups, aliases, dead, offline).

    Coverage is the thing this program assumed and never verified. On 2026-09-03 the QUEUE named 46 NEW
    cells' worth of nothing — row-6 behaviour, the INS instrument cells, most of the 3b/3c recovery arms,
    the row-4 load test, NOETHER W2/W3 — and one entry was misspelled (`2_REC_permuted_label_ctrl` for
    the gid `2_rec_permuted_label_ctrl`), so its pack launched only its other half. A cell no entry names
    never launches and NOTHING says so: that is a plan that looks like coverage and is not.

    Every NEW cell is mapped through `matrix_launch.gid_kind` — the SAME function `groups_for` uses,
    never a re-implementation — and its group looked up in the QUEUE under the cell's OWN session. A
    group the QUEUE does not name gets a verdict:
      QUEUE-GAP  AWS lane, a real job module: the launcher could run it today and does not. Must be 0.
      VAST-LANE  lane `vast*` AND a manifest in `infra/vast/manifests/` names it: that lane has no
                 queue (`scripts/matrix_vast.py rent --pack G` is operator-driven), so it is an
                 explained remainder, not a gap.
      VAST-NO-MFST  lane `vast*` and NO manifest names it: as unlaunchable as a QUEUE gap, on the
                 other lane. Must be 0.
      NO-JOB     `gid_kind` kind `other`: no job module exists and `pack_cmd` refuses it. Build it or
                 PARK the cell with the reason — never leave it NEW and unnamed.
    QUEUE entries that match nothing are split too: an ALIAS names a column that folds into a group the
    same entry already carries (`2_W` → `2_graft`) and is redundant, not dead; anything else is DEAD."""
    sys.path.insert(0, str(ROOT))
    from scripts import matrix_launch as ML
    queued = {}
    for sess, pack in ML.QUEUE:
        for gid in pack.split("+"):
            queued.setdefault(sess, set()).add(gid)
    groups, offline = {}, []
    for c in r["cells"]:
        if c["status"] != "NEW":
            continue
        gk = ML.gid_kind(c["row"], c["col"])
        if gk is None:
            offline.append(c["id"])           # e.g. `recipe-invariance`: computed offline, no job
            continue
        gid, kind = gk
        if gid in queued.get(c["session"], set()):
            continue
        e = groups.setdefault((c["row"], c["session"], gid), {"kind": kind, "lanes": set(), "cols": []})
        e["lanes"].add(c["lane"]); e["cols"].append(c["col"])
    planned, by_session = vast_planned(), {}
    for (row, sess, gid), e in groups.items():
        # Lane first, kind second: the QUEUE is the AWS lane's plan, so a `vast*` cell is the Vast
        # lane's business whatever `gid_kind` calls it (row 4's load test is kind `other` AND has the
        # hand-written manifest `infra/vast/manifests/mdl_s9pre_row4.json`).
        if not all(l.startswith("vast") for l in e["lanes"]):
            e["verdict"] = "NO-JOB" if e["kind"] == "other" else "QUEUE-GAP"
            continue
        # …and "the Vast lane covers it" is VERIFIED, not assumed: that lane has no queue, only
        # hand-written manifests, so a vast cell no manifest names is as unlaunchable as a QUEUE gap.
        job = by_session.setdefault(sess, ML.groups_for(r, sess)).get(gid, {})
        want = _sig(job.get("module", ""), job.get("args", ""))
        # the roster's OWN cell id, not `row:col` — row 4's load test is id `4:S9-pre`, col `load-test`
        ids = {c["id"] for c in r["cells"]
               if c["status"] == "NEW" and ML.gid_kind(c["row"], c["col"]) == (gid, e["kind"])}
        hit = sorted({m for k, ms in planned.items() if k == want for m in ms} |
                     {m for cid, ms in planned["_cell_ids"].items() for m in ms
                      if cid in ids or cid == f"{row}:*" or cid == gid})
        e["verdict"], e["manifest"] = ("VAST-LANE" if hit else "VAST-NO-MFST"), hit
    # unmatched QUEUE entries, split into redundant aliases and dead names
    real = {}
    for c in r["cells"]:
        gk = ML.gid_kind(c["row"], c["col"])
        if gk is not None:
            real.setdefault(c["session"], {})[f"{c['row']}_{c['col']}"] = gk[0]
    aliases, dead = [], []
    for sess, gid, elsewhere in ML.queue_defects(r):
        tgt = real.get(sess, {}).get(gid)
        (aliases if tgt and tgt in queued.get(sess, set()) else dead).append((sess, gid, tgt or elsewhere))
    return groups, aliases, dead, offline


def print_coverage(r, verbose=True):
    """Print the coverage report grouped by row and return the summary line (non-zero counts when the
    QUEUE does not cover the roster). `rc != 0` for a QUEUE-GAP, a VAST-NO-MFST, a NO-JOB NEW cell, or
    a dead QUEUE entry — every one of those is a cell that silently never launches."""
    groups, aliases, dead, offline = coverage(r)
    n_new = sum(1 for c in r["cells"] if c["status"] == "NEW")
    from collections import Counter
    cells = Counter(); grp = Counter()
    for (row, sess, gid), e in sorted(groups.items()):
        cells[e["verdict"]] += len(e["cols"]); grp[e["verdict"]] += 1
    if verbose:
        print(f"\ncoverage of the {n_new}-cell NEW set by scripts/matrix_launch.QUEUE:")
        last = None
        for (row, sess, gid), e in sorted(groups.items(), key=lambda x: (x[0][0], x[1]["verdict"], x[0][2])):
            if row != last:
                n = sum(len(v["cols"]) for (rr, _, _), v in groups.items() if rr == row)
                print(f"  row {row} — {n} uncovered NEW cell(s)"); last = row
            print(f"    {e['verdict']:12s} {sess:6s} {gid:30s} kind={e['kind']:6s} n={len(e['cols']):2d} "
                  f"lane={'/'.join(sorted(e['lanes']))} cols={','.join(e['cols'])}"
                  + (f" manifest={','.join(e['manifest'])}" if e.get("manifest") else ""))
        if not groups:
            print("  (none — every NEW cell is named by a QUEUE entry)")
        for sess, gid, tgt in aliases:
            print(f"  alias    QUEUE ({sess}, {gid}) is redundant: that column folds into {tgt}, already in the entry")
        for sess, gid, tgt in dead:
            print(f"  DEAD     QUEUE ({sess}, {gid}) matches no roster cell in {sess} ({tgt}) — it can NEVER launch")
        if offline:
            print(f"  offline  {len(offline)} NEW cell(s) produce no job by design: {offline}")
        failed = [c["id"] for c in r["cells"] if c["status"] == "FAILED"]
        if failed:
            print(f"  note     {len(failed)} FAILED cell(s) are outside the NEW set, so no queue entry can "
                  f"re-launch them until they are marked NEW: {failed}")
    bad = cells["QUEUE-GAP"] + cells["VAST-NO-MFST"] + cells["NO-JOB"] + len(dead)
    line = (f"COVERAGE{' INCOMPLETE' if bad else ' OK'}: {n_new} NEW cells, "
            f"{n_new - sum(cells.values()) - len(offline)} named by a QUEUE entry, {sum(cells.values())} not "
            f"(QUEUE-GAP {cells['QUEUE-GAP']} in {grp['QUEUE-GAP']} group(s), VAST-LANE {cells['VAST-LANE']} in "
            f"{grp['VAST-LANE']} with a manifest, VAST-NO-MFST {cells['VAST-NO-MFST']} in {grp['VAST-NO-MFST']}, "
            f"NO-JOB {cells['NO-JOB']} in {grp['NO-JOB']}); dead QUEUE entries {len(dead)}, "
            f"redundant aliases {len(aliases)}, offline-by-design {len(offline)}")
    return line, (1 if bad else 0)


def write_status(r):
    c = counts(r)
    by_s = {}
    for x in r["cells"]:
        by_s.setdefault(x["session"], []).append(x)
    spend, n_rentals, pending = vast_spend()
    lines = [f"# MENDELEEV status (auto-generated by scripts/matrix_check.py — do not edit)", "",
             headline(r), "", "| session | cells | DONE | RUNNING | NEW | VOID | PARKED | est $ (non-parked) | Vast $ realised | handoff |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for s in ORDER:
        xs = by_s.get(s, [])
        if not xs:
            continue
        from collections import Counter
        cc = Counter(x["status"] for x in xs)
        usd = sum(x["est_usd"] for x in xs if x["status"] != "PARKED")
        ho = "—" if s == "S1" else ("yes" if handoff_ok(s)[0] else "no")
        lines.append(f"| {s} | {len(xs)} | {cc.get('DONE', 0)} | {cc.get('RUNNING', 0)} | {cc.get('NEW', 0)} | {cc.get('VOID', 0)} | {cc.get('PARKED', 0)} | {usd:.0f} | {spend.get(s, 0.0):.2f} | {ho} |")
    usd_np = sum(x["est_usd"] for x in r["cells"] if x["status"] != "PARKED")
    usd_p = sum(x["est_usd"] for x in r["cells"] if x["status"] == "PARKED")
    lines += ["", "Total est. non-parked ≈ $%.0f; parked (row 4, gated on S9-pre) ≈ $%.0f" % (usd_np, usd_p),
              "",
              f"Vast spend realised ≈ ${sum(spend.values()):.2f} over {n_rentals} rental(s) "
              f"({pending} not yet reconciled by `controller.py ledger`) — source `{LEDGER.relative_to(ROOT)}`. "
              "AWS spend: see registry (`pg reconcile` over `registry/active/`; realised hours are not summed here).",
              "",
              "## Running cells (must each carry a live handle)"]
    lines += [f"- {x['id']} → {x.get('artifact')}" for x in r["cells"] if x["status"] == "RUNNING"] or ["- none"]
    STATUS.write_text("\n".join(lines) + "\n")


def stale_failures(r) -> str:
    """Split FAILED cells by whether they were launched with the CODE WE ARE RUNNING NOW.

    A failure on old code and a failure on current code demand opposite actions — requeue and ignore
    versus stop and fix — and until `launched_sha` was stamped there was no way to tell them apart
    except hand-comparing a launch tag to a commit time. That was done three times on 2026-09-03/04,
    each time under the impression a fix had not worked when it simply had not shipped yet.
    Cells launched before the stamp existed report as `unstamped`, which is honest: unknown, not stale.
    """
    import subprocess
    head = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                          capture_output=True, text=True).stdout.strip()
    failed = [c for c in r["cells"] if c["status"] == "FAILED"]
    if not failed:
        return ""

    def code_tree(ref):
        """The hash of `infra/` at a ref — what the job actually RUNS.

        Comparing `launched_sha != HEAD` was too crude and gave a wrong answer within an hour of being
        written: 3c-Act failed at `0acaf7d8` while HEAD was `1676ffa5`, and the check called it "stale,
        requeue" — but the only commits between them touched a roster JSON and a markdown file. The job
        code was byte-identical, so it was a REAL recurrence and requeueing it would have burned another
        launch to rediscover the same bug. `infra/vast/controller.ship` already compares infra trees for
        exactly this reason; this borrows it.
        """
        t = subprocess.run(["git", "rev-parse", f"{ref}:infra"], cwd=ROOT,
                           capture_output=True, text=True)
        return t.stdout.strip() if t.returncode == 0 else None

    # Compare against the WORKING TREE, not HEAD. A job ships `package_code()`'s tar of the working
    # tree, so with uncommitted changes under infra/ the running code is not HEAD's code — and several
    # runs tonight carry a `-dirty` git_sha. When infra/ is dirty there is no committed tree to compare
    # against, so every classification becomes untrustworthy and says so rather than guessing.
    dirty = subprocess.run(["git", "status", "--porcelain", "--", "infra"], cwd=ROOT,
                           capture_output=True, text=True).stdout.strip() != ""
    head_tree = None if dirty else code_tree("HEAD")
    same_code = {}                      # sha -> True same / False differs / None unresolvable

    def unchanged(sha):
        """True same code, False different code, None UNKNOWN.

        The first version returned False for an unresolvable sha, so a cell launched from a commit this
        worktree cannot resolve — an agent's branch, a rebased history — was reported as "OLDER code
        (stale — requeue)". That is the dangerous direction: a real recurrence reads as "just requeue
        it", and requeueing buys the same failure again. Unknown is now its own bucket."""
        if sha not in same_code:
            t = code_tree(sha)
            same_code[sha] = None if (t is None or head_tree is None) else (t == head_tree)
        return same_code[sha]

    stamped = [c for c in failed if c.get("launched_sha")]
    at_head = [c for c in stamped if unchanged(c["launched_sha"]) is True]
    stale = [c for c in stamped if unchanged(c["launched_sha"]) is False]
    unresolvable = [c for c in stamped if unchanged(c["launched_sha"]) is None]
    unstamped = [c for c in failed if not c.get("launched_sha")]
    return (f"FAILED provenance vs HEAD {head} (infra/ tree): {len(at_head)} on CURRENT job code "
            f"(a real recurrence — "
            f"fix before requeueing), {len(stale)} on OLDER code (stale — requeue), "
            f"{len(unstamped)} unstamped (launched before provenance existed)"
            + (f", {len(unresolvable)} UNRESOLVABLE (sha not in this worktree — classify by hand, do "
               "NOT assume stale)" if unresolvable else "")
            + ("  [infra/ is DIRTY — the running code is the working tree, not HEAD; every "
               "classification above is unreliable until it is committed]" if dirty else ""))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--launch", help="session about to launch; exit 1 if gates fail")
    ap.add_argument("--lint", help="result doc to lint for bare numbers")
    # Printing the headline used to REWRITE the tracked MENDELEEV_STATUS.md. The one command every
    # agent is told to run first — and to quote as the first line of every report — was therefore a
    # writer, which under Rule 0 makes "read-only status" false: three agents on 2026-09-03/04 had to
    # revert a file they never meant to touch, and one nearly swept it into an unrelated commit.
    # Regenerating the file is now an explicit request.
    ap.add_argument("--write-status", action="store_true",
                    help="regenerate the tracked MENDELEEV_STATUS.md (off by default: printing must not write)")
    ap.add_argument("--coverage", action="store_true",
                    help="list every NEW cell the launch QUEUE does not name, by row; exit 1 if any is launchable")
    a = ap.parse_args()
    r = load()
    print(headline(r))
    sf = stale_failures(r)
    if sf:
        print(sf)
    if a.write_status:
        write_status(r)
    rc = 0
    # Always printed, so "the queue covers the roster" is a verified line in every report and not an
    # assumption. Only `--coverage` prints the per-row detail and only `--coverage` can exit non-zero:
    # `matrix_launch.save()` runs this script with check=True after every roster write.
    line, cov_rc = print_coverage(r, verbose=a.coverage)
    print(line)
    if a.coverage:
        rc = rc or cov_rc
    if a.launch:
        ok, why = handoff_ok(a.launch)
        orphans = running_without_handle(r)
        print(f"launch gate {a.launch}: handoff {'OK' if ok else 'FAIL'} ({why}); running-without-handle: {orphans or 'none'}")
        # `rc =` OVERWROTE the coverage result (2026-09-03 audit), so `--coverage --launch S2` exited 0
        # on a COVERAGE INCOMPLETE roster whenever the handoff gate happened to pass. Gates accumulate.
        rc = rc or (0 if (ok and not orphans) else 1)
    if a.lint:
        bad, predicted = lint(a.lint)
        print(f"lint {a.lint}: {len(bad)} line(s) with a bare number and no claim ID / artifact path"
              + (f"; {predicted} line(s) exempt as PREDICTION (pre-registration, no artifact by "
                 "construction)" if predicted else ""))
        for n, l in bad[:40]:
            print(f"  {n}: {l}")
        rc = rc or (1 if bad else 0)
    sys.exit(rc)


if __name__ == "__main__":
    main()
