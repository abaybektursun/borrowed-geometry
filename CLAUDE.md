# CLAUDE.md — project rules for this repo

## Baseline discipline (MANDATORY)

Baseline numbers come ONLY from:
1. `scripts/compute_baselines.py` (canonical computation), or
2. `docs/BASELINES.md` (rendered output of that script, regenerated per commit)

**Never quote baseline numbers from report prose, memory notes, or
conversation history.** Pre-PR#20 reports use final-step metrics;
post-PR#20 reports use best-checkpoint. Quoting across this boundary
produces ~0.004 drift at Dyck-2 L30, enough to flip conclusions on
tight margins.

This rule was established after PRs #20, #28, #29, and #31 all had to
be retracted because they used textual baselines (e.g., `~0.031` for
Dyck-2 A7) that were final-step means, while the new results correctly
used best-checkpoint. See `memory/feedback_baseline_discipline.md`.

### Required workflow

**Before any baseline comparison:**
```bash
python scripts/compute_baselines.py > docs/BASELINES.md
git log -1 --format=%h   # record the commit SHA
```

**In pre-registration reports**, cite the source explicitly:
```
Baseline source: docs/BASELINES.md at commit abc1234
  - A7 Dyck-2 L30 best-ckpt mean: 0.0271 (n=2)
  - A7 Dyck-2 L30 best-seed: 0.0250 (s1337)
```

**When dispatching agents**, NEVER bake baseline numbers into the prompt.
Instead write:
```
Compute baselines before running:
  python scripts/compute_baselines.py > docs/BASELINES.md
Cite the source file + commit SHA in your pre-reg.
```

**When reviewing a PR**, first check:
- Did the PR recompute baselines, or quote from prose?
- If the latter → request corrections before merging.

### What counts as a "baseline number"

Any number the new result is compared against to claim better/worse/equal.
Examples:
- "A7 Dyck-2 plateau at 0.031" — WRONG format (textual, no source)
- "A7 Dyck-2 best-ckpt 0.0250 per docs/BASELINES.md @ abc1234" — CORRECT

### Legacy reports

Reports dated before 2026-04-18 may use final-step numbers. Do not
quote them. Regenerate and cite `docs/BASELINES.md`.

## Other project conventions

- Never use `git add -A` or `git add .` — commit specific files only
- Never work on the shared main worktree — always create `../{repo}-{name}`
- See `README.md` (root TOC) for what is live vs historical; `studies/lineage/README.md` for the live program; `ntm/` for the historical NTM/borrowed-geometry pipeline + config conventions
- See `memory/` for cross-session knowledge (user's auto-memory)
