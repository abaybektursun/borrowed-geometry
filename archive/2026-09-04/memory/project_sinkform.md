---
name: project-sinkform
description: "SINKFORM — closed-form mathematical theory of the gradient sink, in the math-studio repo; pointers to spec, lesson, and verification scripts"
metadata:
  node_type: memory
  type: project
---

Closed-form/analytical companion to the gradient-sink program, living OUTSIDE ntm-frozen-gemma at
`~/projects/linear-algebra/math-studio` (an Astro teaching site, **not a git repo** as of
2026-08-18 — that blocks any prereg freeze until `git init`).

Pointers only — recompute every number from the artifact, never from this note
([[feedback_no_result_snapshots]], [[feedback_provenance_discipline]]):

- Lesson: `src/content/lessons/04-gradient-sink.mdx` — restructured 2026-08-18 into four evidence
  tiers (A proved / B assumed / C approximated / D measured) with a tier-A "proved spine" ledger.
- Spec (FROZEN `883bf89`, tag `sinkform-v1`): `docs/2026-08-18_sink_closed_form_prereg.md`.
- Journal + result: `docs/2026-08-18_sinkform_journal.md`, `docs/2026-08-18_sinkform_result.md`.
- Checks: `scripts/verify_gradient_sink_math.py` (26), `explore_gradient_sink_closed_form.py` (9),
  `scripts/sinkform/run_all.py` (12 problems, 8 scripts). All green 2026-08-18.
- EXECUTED 2026-08-18: 12/12 problems; grid filled 1:1; 4 registered predictions did not land as
  written (P3, P4, P6, P11) — three were registration errors, not theory errors.
- OUTSTANDING GATE: adversarial audit by a different model, required by the spec, not yet run.
- Banked data (read-only, hashes in the spec): `src/data/gradient-sink/*.json`.

**Runs locally on the Mac** — sympy / mpmath / numpy / scipy, no GPU; see the scope note in
[[feedback_compute_policy]].

Two house rules adopted here, both worth reusing:
1. **Every computational proof ships a mutant** — a deliberately wrong variant of the same formula
   that the check must reject ([[feedback_signals_that_cannot_fail]]).
2. **A numerical check must be shown able to RESOLVE its target before it is trusted.** The mutant
   rule catches wrong formulas, not blind instruments. Four checks here were measuring Monte Carlo
   noise, float64 saturation, or a saturated baseline and would have passed or failed for reasons
   unrelated to the claim. Add a resolution gate alongside the mutant.

Also: **register the regime of validity, not just the sweep** (P6 froze a β₂ range where the
expansion it tested makes no claim), and **state additive predictions additively** (P11's floor
adds to a true baseline; a pure power-law fit was the wrong test of my own theorem).
