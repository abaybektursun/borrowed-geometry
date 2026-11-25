# CLOSEOUT — STAGEDIFF and SINKPATCH

**Read this before proposing a successor.** Two pre-registered studies on the Qwen3-4B-Instruct → Molmo2 →
MolmoAct2 → per-embodiment lineage. Both are closed. Every number below resolves to a key in a `verdict.json`
or a `metrics.json` named beside it; nothing here is quotable from prose.

STAGEDIFF: freeze tag `stagediff-freeze-1` = `8515b32a`; five review passes after the unblind, each with a
different-model critic; final render at `results/verdict/verdict.json`, `results/RESULTS.md`,
`results/EXECUTIVE_SUMMARY.md`, claims in `CLAIMS.md`, journal in `JOURNAL.md`, amendment log in `SPEC.md` §15.
SINKPATCH (successor, `studies/sinkpatch/`): freeze tag `sinkpatch-freeze-1` on `8086b574`; one review pass with a
critic; final render at `results/verdict/verdict.json` and `results/RESULTS.md`.

---

## 0. Bottom line

The question frozen in STAGEDIFF — *which part of a post-training stage's weight change carries its plain-text
capability loss: the output head and norm, an additive activation trace, or the workspace itself* — was not
answered by its frozen rules. All three decisive gates had no room: the phenomenon threshold sat below its own
floor, the carry clause asked for a margin larger than complete recovery, and the Jacobian lens failed its
informativeness gate on every MolmoAct2 checkpoint. What survives is a controlled negative with one positive
finding and two instrument limits, and a successor (SINKPATCH) that refuted the one mechanism the negative
suggested.

The value is decision-relevant, not a discovery: a lab about to look for this loss in the output head, in an
additive trace, or in the start-token state now knows not to.

## 1. What was found (each with its artifact)

1. **The robot-only fine-tunes lose plain-text ability.** Strict next-token accuracy on 73 held-out items falls
   by 0.096 (LIBERO) and 0.123 (DROID) under the checkpoints' own start token; wikitext-2 perplexity rises
   9.9 → 22.7 across the MolmoAct2 stages; five-shot MMLU cloze moves at most 0.028 at any hop. The sign holds
   under every start token and bootstrap seed; the size and the hop ordering do not.
   `stagediff/results/verdict/verdict.json → hops.*.dB1, checkpoints.*.B3, checkpoints.*.B2`.
2. **The shape of the loss is flattening plus partial answer loss.** Entropy rises +0.7 to +0.9 nats (LIBERO) and
   +2.3 to +2.7 nats (DROID); the answer's rank among its candidates falls by 0.50–0.77 of the strict drop; the
   pre-stated rank clauses return UNDECIDED in five of six robot-hop cells. `review.quantity.*`.
3. **The two fine-tunes lose text in different places** (SINKPATCH, wikitext mean NLL on 54 held-out windows).
   DROID: a logit bias fitted on five other windows recovers 0.38 of the loss and the whole band's residual
   recovers 0.43, so more than half of the loss lives outside the band's residual stream. LIBERO: the bias
   recovers nothing, the band recovers 0.63, and no single position exceeds 0.12 — the frozen H_content label
   fires. `sinkpatch/results/verdict/verdict.json → hops.{H5p,H5}.B3.arms.{calib_bias,all_parent,…}`.
4. **The LIBERO head is byte-identical to the parent's on the shared vocabulary** (‖ΔW‖ = 0; only `ln_f` moved,
   relative 0.0045), contradicting the description of that fine-tune as retuning the head and norm; the 2,955
   added rows were not compared. `hops.H5.I1`.
5. **The activation-difference trace is a mean shift, not a trace.** δ̄ at DROID has cosine +0.96 with the child's
   mean activation over the positions the projection acts on; projecting it out deepens the loss (R −1.11);
   its readout is 0 for the trace and for every null. After the mean direction is removed, the residual part at
   LIBERO costs less to remove than every energy-matched structured control (six families, eighteen intervals,
   all one way); at DROID the same comparison is not resolvable at n 136. `review.i2_matched.*`.
6. **The start-token (attention-sink) state carries none of the loss** (SINKPATCH). Patching the parent's
   start-token residual into the child at the band layers, or at all 36 layers, recovers −0.005 / −0.001 / −0.001
   of the loss at DROID / LIBERO / the insulated hop, never above a random-position patch; a random vector at
   the same position destroys the model (R −3 to −8). The parent and child sink states differ by cosine
   ≥ 0.99989 and 3–11 % in norm: there was almost nothing to transplant. The first-content-token patch is
   refuted at the robot hops and undecided at the insulated hop. `hops.*.B3.decision`.

## 2. What was refuted or void, and why

| hypothesis | outcome | reason |
|---|---|---|
| H0 no hop loses | UNDECIDED | frozen rule fired at DROID without room (floor 0.117 > τ 0.05); seed-fragile; converged and exact tests reject no hop |
| H1a head and norm | UNDECIDED | carry gate needed a margin (0.96) larger than complete recovery can give (0.89); premise false at LIBERO (see §1.4) |
| H1b additive trace | VOID | readout blind to the 2,955 added rows by construction (shared prefix fixed at 151 669 before any cell) |
| H2 workspace erosion | UNDECIDED | J-lens VOID on C3–C6; logit lens refutes by one item against the point, undecided against the interval |
| HB inert bias term | VOID | readout had no power (0 for trace and nulls) |
| H_sink (SINKPATCH) | REFUTED at all three hops | see §1.6; magnitude clauses void at two hops because the whole-band ceiling (0.43, 0.23) sits below the frozen 0.5 |
| H_pos1 | REFUTED at robot hops, UNDECIDED at H4 | same arms, first content token |
| H_prior | UNDECIDED / REFUTED / UNDECIDED | calibration recovers 0.38 / −0.01 / 0.24 |

## 3. Instrument limits established

- **Jacobian lens.** Fails its informativeness gate on every MolmoAct2 checkpoint (J-lens over logit-lens ratio
  0.33–0.53 against 0.83–0.89 on the healthy checkpoints), flat from 16 to 64 fit sequences; the released
  479-prompt lens is worse still. Untested: a fit on the child's own prompt distribution. `review.lens_sizes`.
- **Activation-difference tracing on fine-tunes that add vocabulary.** The shared-vocabulary readout cannot see
  what robot training writes into the added rows. Knowable at freeze; nobody asked.
- **Random-difference controls for projection claims** are three orders of magnitude off on removed energy
  (0.002 against 0.94). Energy-matched structured controls are necessary; energy is not sufficient to define
  "special", because the cost of removing a direction depends on which axis carries it. `review.i2_matched.*.energy`.
- **Band-mean matching hides per-layer mismatch** (up to 0.06); an unmatched control family collapses to one
  draw. Report per-layer deviation and distinct-draw counts.

## 4. Spec defects, for the next author

1. Thresholds were frozen without a floor measured on control data; three gates could not fire.
2. A recovery-fraction gate at n 73 cannot decide anything; the readout's dynamic range (clean accuracy 0.19 at
   DROID) leaves about three distinguishable levels of ablation cost.
3. Six hops of wildly different training scale were treated as one BH family.
4. The trace readout's blindness to added vocabulary was knowable from amendment 9.
5. Every checkpoint was scored on raw text with the roster's start token, never through its own chat template,
   never with an image. The one experiment that could still change the write-up — the battery under the child's
   own prompt format — was never run.
6. The ROT prediction "≥ 0.9" had no room (identity pair 0.984); measurability depends on which floor reading is
   used; all three are banked.
7. SINKPATCH froze 0.5 / 0.25 magnitude thresholds without a ceiling measurement; G3 was measured on one prompt
   pair; the G3 fallback swaps the parent's source text although the child's state was the prompt-dependent one;
   B3 samples were opened only from the fit windows.

## 5. Compute and provenance

- STAGEDIFF: 11.5 in-job GPU-hours across 54 completed attempts (S3 STATUS markers) plus three killed stalls,
  about 17–19 instance-hours with boot and sync. SINKPATCH: 0.36 in-job hours, three cells, about 0.72
  instance-hours. All on `g6e.2xlarge`/`g5`-class, S3 prefix `results/stagediff/w*/` in `pg-lineage-769063704696`.
- The hour ledger in `PROJECT.md` §1 was never filled; the human-hour count is owed by the author.
- Checker reports: `checks/reports/` (both studies). Critic passes: recorded in the review documents and the
  journals; the reviews' findings live in `SPEC.md` §15.20 and `PLAN_2026-09-05_REMEDIATION.md`.
- Correction of record: the STAGEDIFF banks' "position 0" is the first content token after the start token, not
  the start token. Propagated to `RESULTS.md` and `CLAIMS.md`; numbers unchanged. The "attention-sink" framing
  that motivated SINKPATCH came from that misreading by the director.

## 6. Open, if anyone returns

- The format battery (§4.5): one cell per robot checkpoint and the parent under the child's own template,
  text-only and with a blank image. Decides forgetting versus format.
- The residual-stream hook check on the real models (last-layer lens logits equal the model's own logits).
- SINKPATCH's positive control: patch layers 0–11, 32–35 and the head as separate arms at DROID so some arm
  clears 0.5.
- The LIBERO head's added rows, compared.

## 7. Where things are

`studies/stagediff/`: `SPEC.md` (frozen + §15 log), `PROJECT.md`, `CLAIMS.md`, `JOURNAL.md`,
`PLAN_2026-09-05_REMEDIATION.md`, `checks/`, `handoff/`, `results/` (`verdict/`, `RESULTS.md`,
`EXECUTIVE_SUMMARY.md`, `REVIEW_2026-09-05.md`, `w0`–`w6` cells, `review/`).
`studies/sinkpatch/`: `SPEC.md`, `JOURNAL.md`, `CLAIMS.md`, `checks/`, `handoff/`, `results/` (`verdict/`,
`RESULTS.md`, `w7` cells, `review/bank_shift.json`).
Code: `infra/pg/stagediff*.py`, `infra/pg/sinkpatch.py`, `infra/aws_pg/jobs/stagediff_*.py`,
`infra/aws_pg/jobs/sinkpatch_hop.py`, `scripts/stagediff_*.py`, `scripts/sinkpatch_*.py`.
Weights and banks: S3, per `infra/pg/matrix_repo_facts.json` and `results/stagediff/w2/fit-C*/1/out/trace_bank.pt`.
