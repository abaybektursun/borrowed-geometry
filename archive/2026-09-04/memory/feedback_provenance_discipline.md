---
name: feedback-provenance-discipline
description: "Anti-drift: every number, citation, rule, and figure verified at its source — never transcribed from prose, memory, summaries, or a prior narrative. Seven surfaces, each earned by a real retraction"
metadata: 
  node_type: memory
  type: feedback
  originSessionId: 0079045b-510c-4887-89b9-5732d3607105
  modified: 2026-09-03T03:24:01.490Z
---

One rule, seven surfaces: **verify at the artifact, never transcribe from a narrative.**
(Merged 2026-08-18 from seven memories; each surface below cost a real retraction.)

1. **Baselines.** Only from `scripts/compute_baselines.py` → `docs/BASELINES.md` + commit SHA.
   Never quote from report prose; never bake numbers into agent prompts — dispatch "compute
   baselines first, cite source + SHA". (PRs #20/#28/#29/#31 retracted over ~0.004 final-step
   vs best-checkpoint drift.)
2. **Results.** Never persist result snapshots in memory — recompute from metrics.json / git /
   the result doc. Acceptable memory content: rules, references, infra, durable conventions.
3. **Citations.** No citation enters any doc without claim-level verification: the paper actually
   establishes THE claim attributed to it. Agent-surfaced arXiv IDs are leads, not citations.
   (One fabricated theorem + one inverted citation caught 2026-05-30.)
4. **Frozen rules.** At unblind, apply the frozen decision rule AS WRITTEN. Never reinterpret
   post-unblind to flip a verdict; never import a comparison system's number as a threshold
   (cross-generation firewall). A mis-specified rule → dated EXPLORATORY deviation; the headline
   still binds on the frozen rule.
5. **Figures + CIs.** After any critic fold, regenerate every figure — panels silently keep the
   pre-critic verdict. Every reported CI must be emitted by the frozen instrument (cited SHA) or
   be labeled "post-hoc, outside frozen instrument."
6. **The critic pass is not optional.** A different-model artifact audit after any self-audit:
   re-measurement catches what you thought to re-measure; READING catches what you did not
   (ERLANGEN: self-audit found 2 defects, the critic found 12). No critic ⇒ the result is not
   closed out. When folding a critic report, re-derive each contested number from the artifact.
7. **Program metadata too.** Repo born 2026-04-14; the lineage arc begins ~June 2026. The
   "two-year program" claim was a zombie from compacted summaries (killed 2026-08-14) — recompute
   even the program's age from git.
8. **Claims ledger (2026-09-02).** `studies/lineage/CLAIMS_LEDGER.md`: one line per load-bearing
   claim — plain sentence, numbers, artifact, validity triple, status ∈ {VALID, VALID-scoped,
   VOID, UNTESTED, HYPOTHESIS, NEGATIVE}. Specs, summaries, the application, and compaction notes
   cite claims by ID and copy the tag; retired phrasings are listed and never reused. Born when
   "the crosscoder said preserved" travelled through session summaries for days without its
   "at FVU 8.6" (the artifact had it; the narrative dropped it — commitment 2, verbatim).
9. **§0 already-done audit before any spec.** List the matrix cells the spec touches and every
   prior measurement on them, with paths. CARREL (Sep 2) partly redid LATLOC/W14 (June); the
   well-fit W4 crosscoder (May) was forgotten while a $3 "rerun" was being priced. Baseline audit:
   scratchpad matrix_audit.md 2026-09-02 (23 README/index contradictions logged).

Related: [[feedback_epistemics_truth_seeking]] (commitment 2 is the root),
[[feedback_instrument_design]], [[project_programs]].
