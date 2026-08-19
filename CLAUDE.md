# CLAUDE.md — project rules for this repo

## Cloud-only execution safety (MANDATORY, governs all work)

The user's laptop is a control plane only. Never run container/image pulls or builds, dependency
resolution, model/dataset downloads, archive creation/extraction, large checksums, training,
inference, or other disk/CPU/memory/network-intensive work locally. Do not start Docker Desktop or
local VMs. Local work is limited to small text/source/config edits, lightweight read-only
inspection, and git. When uncertain, treat the action as cloud work.

Use cloud compute for every substantive operation. AWS commands must use the literal profile
`fuelos` and an explicit region; no other AWS profile is permitted. PARALLAX GPU science remains on
Vast.ai unless the user explicitly changes it. This is a hard safety boundary established after a
prohibited local Docker pull exhausted the laptop disk on 2026-07-16.

## Science / infrastructure separation (MANDATORY)

- The primary agent is the scientific lead. Its context is reserved for hypotheses, experimental
  design, confound control, observations, adjudication, and interpretation.
- Delegate provisioning, cloud lifecycle, durability, shutdown, packaging, runtime construction,
  and cost-control implementation to bounded infrastructure sub-agents. Do not serially absorb
  those tasks into the primary research thread.
- Infrastructure sub-agents keep detailed evidence under `infra/**/operations/` and report back to
  the primary agent only the experiment-facing gate state and the evidence path needed to audit it.
- Never write infrastructure chronology, provider incidents, storage mechanics, packaging work,
  shutdown behavior, or cost accounting into a science journal. A science journal contains only
  questions, preregistered contrasts, confounds, observations, verdicts, and implications.
- Readiness and lifecycle success are not scientific progress. They may license a scientific test,
  but must never appear as a result or inflate the research narrative.

## Epistemics — how we choose and judge work (MANDATORY, governs all below)

The rules in this file are instances of four commitments. When in doubt, these win.

1. **No favorite hypotheses.** Every hypothesis enters with the observation that would kill it,
   named in advance. Report the result that lands, never the one we wanted. When a finding is
   elegant or unifying, that is a reason to scrutinize it *harder*, not to celebrate — premature
   unification is the house failure mode (the rank-≈10² "storage constant" and the "point of no
   return" were both elegant and both wrong). A proposed theory is a *hypothesis-to-kill* until an
   intervention beats a matched null; label it that way, including when the assistant proposes it.

2. **The narrative is the enemy when it runs ahead of the data.** Verify every load-bearing claim
   from its artifact (`metrics.json` / weights / `git`), never from a prior summary, a memory note,
   or a confident agent report — the α-scale confound, the f_perp object-conflation, and the W16
   dispersion misread each passed a confident narrative and failed the artifact. A caught error is a
   *win* of the process: report it plainly and in full, never smooth it over.

3. **Explore widely; claim narrowly.** The bar for a *claimed* result — and for mission success — is
   unchanged and non-negotiable: **predictive ∧ novel ∧ practical**, all three (a diagnostic-only
   finding does not count — see `memory/project_success_criteria.md`). That bar gates what we
   **assert**, not what we **explore**. The thing to drop is letting "fundable / publishable / clean
   to pre-register" *pre-filter exploration* — investigate the most important question even when it
   is hard to register or unlikely to write up, then hold whatever it yields to the full bar. Judge a
   *direction* only by: true · unanswered · mission-central · answerable-by-us — never by
   crowdedness, race, or how cleanly it writes up.

4. **Spend on curiosity.** Reserve a fraction of every budget for the highest-leverage question that
   might return nothing — especially when it is cheap. If the most interesting experiment is already
   affordable (cached weights, a few GPU-h), run it even if it cannot be cleanly pre-registered. The
   mark of this program is that it risks budget on questions it cannot guarantee will pay. (The
   cached-weights "what do all adaptations refuse to touch" test was free and went unrun — do not
   repeat that.)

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
