# The freeze, step by step

SPEC §0: *"Freeze = a tagged commit before the first decisive cell (cell 2 below) runs; the tag, SHA and
UTC time go here at that moment."* §9.3: the order is G0 → O-seed, O-ceiling, O-shuffle → room check →
freeze `m` and tag → only then the contrast cells.

1. The gate session finishes and writes `out/freeze.json` (also pushed to
   `s3://pg-lineage-769063704696/depthanchor/gates/v1/freeze.json`). Read it with
   `./.pgvenv/bin/python scripts/depthanchor_watch.py results/depthanchor/gates/1`.
2. Check its verdict: `G0` must be `pass` (otherwise the study stops and reports that, SPEC §5), and the
   two room gates must have a branch (`pass` / `reduced` / `fail`) — `fail` on G4b is a RESULT, not a
   stop.
3. Copy `m`, the room intervals and both room verdicts into `JOURNAL.md` under a **FREEZE** heading, with
   the artifact path. Nothing else about the gate session goes in yet.
4. `bash scripts/depthanchor_pull.sh results/depthanchor/gates/1 gates/1` and commit the artifacts.
5. Tag: `git tag depthanchor-freeze-1 <sha>` and record `tag`, `sha` and the UTC time in SPEC §0 and in
   the journal. Nothing in `infra/pg/depthanchor_core.py` §6 may change after this point; a rule found
   wrong afterwards gets a dated exploratory addendum and the frozen rule still decides the headline.
6. Launch the contrast session. It reads `m` from the banked `freeze.json` and refuses to substitute its
   own: `aggregate(..., frozen_m=…)` recomputes it from the merged control records and reports
   `m_matches_frozen`, and the frozen value decides either way.

The contrast session unblinds ONCE. Before reading its numbers, the predictions in `JOURNAL.md`
(P1–P6 and the SPEC §11 grid) are already written and committed; the report generator fills the grid from
the artifacts whatever it says.
