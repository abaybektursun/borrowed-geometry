# CARRY — execution journal (live)

Prereg: `2026-07-12_carry_spec.md` (sha256 `e6b78a4a0f612bd6…`, full hash in git).
Registry: `2026-07-12_lit_registry.md`; digest `2026-07-12_lit_digest.json` sha256
`2e9d361ad21970c5…` — **matches the prefix pinned in spec §0** (verified at E1).

Convention: entries E<n>, UTC-dated, append-only. Predictions journaled before every
unblind (§9.3). Amendments to the spec are dated §0.5 notes, permitted until each arm's
freeze tag.

---

## E1 — 2026-07-12 — program open, worktree + branch cut

- Worktree `../ntm-frozen-gemma-carry` created on new branch `science/carry` from
  `science/specter` tip; `git rev-parse science/specter` = `1a4b23a` — **equals the
  spec's expected value** (recomputed, not transcribed).
- `.pgvenv` symlinked from the main repo (house rule).
- Spec + registry + digest moved from the shared main worktree (they were untracked
  there) into this worktree; digest sha256 recomputed and matches the spec §0 pin.
- Status: NOT yet frozen. §0.5 executor items 1–5 open. No tags exist.
- Next: infra recon (comwrite_surgery / inherit_pg1 / atlas_core / bispec_core +
  SPECTER banks on S3), then §0.5 items 1–3 via CPU artifact reads.
