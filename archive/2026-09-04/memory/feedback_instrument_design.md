---
name: feedback-instrument-design
description: "Building gates/nulls/controls that can actually fail: killing observation named in advance, ceiling + VOID on every threshold, structured controls beyond Haar, validated judges, offline gate before GPU, complete sweep figures"
metadata: 
  node_type: memory
  type: feedback
  originSessionId: 0079045b-510c-4887-89b9-5732d3607105
  modified: 2026-09-03T03:23:53.929Z
---

(Merged 2026-08-18 from six memories.)

1. **Name the killing observation.** Before banking any signal — null, gate, completion flag,
   summary statistic — name the observation that would make it report FAILURE. If you cannot, it
   is not a signal. Run each control's own diagnostic (its Δppl, its RF), not just the comparison
   it feeds. Status flags go LAST, after every statement that can raise. Never restate a tally in
   prose — recompute it from the rows at write time.
2. **Every threshold gets a ceiling and a VOID branch.** One-sided floors are the house failure
   mode (6+ instances shipped before this rule). A matched null must REPRODUCE the effect, not
   exceed it: `floor ≤ stat ≤ ceiling`, else VOID. Add saturation guards (both arms dead / both
   ≈ intact / the controls themselves saturated ⇒ VOID). Any normalized (x−floor)/(ceiling−floor)
   needs a VOID-INVALID branch above its own ceiling. Replay a known event through every frozen
   rule in the weight-free dry-run — reachable in code, not just on paper.
3. **Structured control, not just Haar.** A matched-random null answers "aligned with the data at
   all?" — it cannot answer "is THIS subspace special?" Any specialness claim needs a structured
   alternative from the same operator (top-k vs bottom-k, another eigenband, magnitude-matched).
   Usually ~1 GPU-h against a 40 GPU-h program, and it sharpens rather than destroys.
4. **Pick the gate that adjudicates; validate the judge.** Statistical power ≠ construct strength
   — a weak axis can clear the power gate at large n. Any judge-dependent headline first clears a
   blind second judge (frozen rubric, κ attached). Diagnose a failing instrument's raw output
   before re-scoping — never loosen a grader until it passes. Range-check the above-floor window
   (in paired SEs) BEFORE freezing a kill condition; a rule with no range cannot fail.
5. **Offline gate before GPU.** Run the entire pipeline minus the model forward — real data, real
   tokenizers — green locally before any launch. The GPU validates only what only a GPU can.
6. **Completely visualize every sweep.** All swept points and ALL component curves (raw components
   + the difference + reference lines + CI bands + nulls + onset markers) — never only the
   headline contrast. The full picture reveals shape, saturation, and monotonicity the headline hides.
7. **Validity triple, or VOID (2026-09-02, the FVU-8.6 lesson).** Every instrument readout
   (dictionary, CKA, probe) is computed with three numbers BEFORE it is unblinded: fit on both
   sides (FVU), a positive control that fired, and the value the statistic takes on an identity
   pair (the cannot-fail floor). Any miss → the verdict function stamps VOID in metrics.json and
   the readout cannot appear in prose without the stamp. HELMHOLTZ-1's crosscoder said "preserved"
   at FVU 8.6 and the word travelled for days. A crosscoder that fits both models can absorb a
   rotation and report "shared"; a transferred base SAE flags the same rotation as change — raw,
   they are blind in opposite directions; the equivalent statement needs aligned activations.
8. **Cold-reader five questions before freeze.** A different model, spec only, answers: what is
   the instrument and what number proves it works on THIS data; what would a broken instrument
   output; has this cell been measured before, where; is the headline about the world or about our
   tool; restate the claim in one sentence a non-expert could check. "A broken tool said nothing
   changed" fails the last one — the spec dies there, before money.

Related: [[feedback_epistemics_truth_seeking]], [[feedback_provenance_discipline]],
[[project_programs]] (program-specific instrument lessons).

## 9. Bank what the instrument ACTUALLY output, not only the number you scored (2026-09-03)
Every readout banks the model's real top token/prediction and its probability beside the scored quantity.
Cost: nothing (the logits are already computed). Payoff: "what does this instrument output when it is
broken?" is answered in the artifact instead of argued about months later. Two program-wide retractions
came from not having it: a crosscoder with FVU 8.6 read as "features preserved" (C6), and an MMLU letter
readout scoring a token neither model emits (I1). Corollary: a trap recorded in a CODE-TRAPS note is not a
gate. Anything that could make a readout measure the wrong object must be a computed control with a
threshold in the frozen rules, applied to the PRIMARY readout, or it will be rediscovered by a smoke run
after the claims have shipped.

## 10. Every eval carries real data — sample capture (user requirement, 2026-09-03)
Every readout banks, beside its score, the REAL prompt the model saw, its REAL prediction, its REAL top
token/generation with probability, the scored candidates, the gold, and correct/incorrect — for one
instance it scored right and one it scored wrong (not the first n). Multi-prompt readouts bank all their
prompts for one instance; interventions bank the same instance through each arm; dose ladders bank one per
dose. Rendered as a sample report that states its coverage over the full roster (PENDING, never omitted).
Now **principle 14 of the research-spec skill** and MENDELEEV spec §12.11: a readout without samples is
incomplete and its numbers are not quotable. Rationale: this project twice shipped an instrument's number
while the instrument measured something else (C6 crosscoder FVU 8.6; I1 letter readout on a token the
model never emits) — one look at real input/output settles that in seconds, and costs bytes.
