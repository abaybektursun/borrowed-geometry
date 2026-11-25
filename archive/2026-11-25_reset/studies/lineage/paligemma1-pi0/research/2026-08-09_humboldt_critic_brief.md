# HUMBOLDT — critic brief (validity only)

Per spec §0.2.9. The critic pass is a **different-model adversarial audit of the atlas's VALIDITY**
— gates, twins, schema completeness, provenance — and **explicitly NOT of scientific meaning**.
HUMBOLDT has no hypotheses and no verdicts; there is nothing scientific to agree or disagree with.
A critic finding of the form "this pattern does/doesn't support X" is out of scope by construction.

## Access to verify first

```bash
AWS_PROFILE=fuelos aws s3 ls s3://pg-lineage-769063704696/humboldt/ --region us-east-1
```
If that fails, stop and report — an audit that cannot read the artifacts is not an audit.

## Artifacts

| path | what |
|---|---|
| `s3://…/humboldt/humboldt_figs/atlas.parquet` | the assembled atlas, all arms |
| `s3://…/humboldt/humboldt_figs/anomaly_log.parquet` | the mechanical anomaly log |
| `s3://…/humboldt/humboldt_figs/coverage.{parquet,md}` | the coverage table |
| `s3://…/humboldt/humboldt_<arm>/gates.json` | every G-gate: pass/fail + evidence |
| `s3://…/humboldt/humboldt_<arm>/manifest.json` | per-arm provenance + configuration |
| `s3://…/humboldt/banks/` | the bank library (7 types × 18 layers × 7 bank ids) |
| repo `studies/lineage/paligemma1-pi0/research/2026-08-09_humboldt_{spec,journal,catalog}.md` | plan, execution record, frozen catalog |

## The self-audit that already ran

`scripts/humboldt_verify.py --src <dir of per-arm outputs>` settles, mechanically, every item below
that a machine can settle: schema completeness, value-xor-vector_ref, provenance non-null, every
`vector_ref` resolving to a file of the recorded length/width, twin completeness per (statistic,
cell), the caveat flags, and every gate's verdict. Its report is in the executor's completion
report. **Re-run it yourself** rather than trusting the recorded output, and then attack what it
cannot settle — whether the checks are the RIGHT checks, and whether any gate is unfalsifiable.

## The questions to attack

1. **Gate integrity.** For each gate in `gates.json`: does the recorded evidence actually establish
   the criterion? Is there a gate that CANNOT FAIL as implemented (the failure mode already caught
   once in this program — see the journal's G1 entry)? Construct, for each gate, the observation
   that would have failed it, and check the code can produce that observation.
2. **Twin completeness.** §5 requires every statistic on every real bank to be recorded, in the same
   job and the same code path, with all four twin classes. Find any (statistic, cell) where a twin
   row is missing. A missing twin is a validity failure, not a rounding issue.
3. **Schema completeness.** Every row must carry the §10 columns, exactly one of `value` /
   `vector_ref`, and resolvable provenance (`run_id`, `commit_sha`, `model_sha`). Find rows that
   violate this. Check that every `vector_ref` resolves to a file that exists and has the recorded
   length `n`.
4. **Provenance.** No number anywhere may trace to prose, memory, or the spec's own text. Check in
   particular the FUNC anchors used by G3 (must be recomputed from
   `results/invcore_func/invariant_core_func.json`) and the cached invariant_core values used by
   G2a (must come from the S3 artifact).
5. **Caveat flags.** `mqa_kernel_caveat` on k_proj and v_proj, `rank_deficient` on down_proj,
   `cross_space` on angle rows, `site` on activation rows, `contrast_weak` on B3, `ckpt_dtype` on
   A4. Find rows where a caveat that applies is not flagged.
6. **Coverage honesty.** Does the coverage table's "recorded" match what is actually in the atlas?
   Is every skipped cell accompanied by its pivot reason? Is anything capped without being logged?
7. **Deviation audit.** The journal records deviations C1–C5 and two reuse-ledger corrections. For
   each: is the deviation actually implemented as described, and is it recorded on the rows it
   affects?
8. **Anomaly-log mechanics.** §11 requires a purely mechanical schema. Check the log contains no
   judgement, that the deviation multiple is computed as specified (>2× twin spread outside the
   twin [min, max]), and that its inputs are the rows they claim to be.

## What the executor already found and fixed (attack these hardest)

Every one of these is in the journal with its evidence. They are listed because a defect the
executor found is exactly where a second pair of eyes should look for the one it missed.

| # | defect | class |
|---|---|---|
| 1 | G1's residual was algebraically identically zero — a gate that could not fail | unfalsifiable gate |
| 2 | `Atlas.to_parquet()` flushed a closed handle: every arm would raise at its LAST line | crash, late |
| 3 | `Gates.require(name, ok, **ev)` received `ok` twice | bookkeeping/evidence collision |
| 4 | missing `import torch` inside a function body (invisible to py_compile) | crash |
| 5 | `mean_ci` allocated 1.2 GB per call at B1's token counts | performance, would have wedged an arm |
| 6 | the anomaly log silently skipped EVERY angle statistic (composite `A\|B` bank ids) | silent under-reporting |
| 7 | §9's single-model pivot was unimplemented in B1 and A4 | spec non-compliance |
| 8 | G2a's PASS branch was 4 orders too tight for the conditioning of the quantity it judged | wrong threshold |
| 9 | B1 read a corpus file under its pre-pivot name (`flores` vs `parallel`) | crash, late |
| 10 | B2 stripped the `vectors/` prefix from every ref | crash |
| 11 | A3 shipped 2 of 4 twin classes on its σ-angle statistics | §5 violation |
| 12 | `rope_bands` rejected the rope config transformers actually emits | crash, killed A2 outright |
| 13 | the long-document corpus was empty by construction (subheadings read as article boundaries) | silent empty arm |
| 14 | **B3 item ids collided on WMDP-cyber — two items' Δh would have MERGED** | wrong numbers |
| 15 | `gram_bottom32_mean` wore a `bank_id` it had no twins for | mislabelled row |
| 16 | gate bookkeeping vs evidence collided a third time, silently overwriting A1's recorded G5 thresholds | the class, now closed structurally |
| 17 | a false claim in a recorded artifact (π0 probe "no weight tensors downloaded"); and A5's first `skip_reason` asserted a ground it had not measured | artifact says more than it observed |

Items 14, 6 and 17 are the shapes worth hunting: a defect that produces WRONG NUMBERS rather than a
crash, a check that silently covers less than it claims, and an artifact that asserts more than it
measured. Find the next one.

## Out of scope — do not report

Anything about what the numbers MEAN, which patterns are interesting, whether a finding is
publishable, or what the successor experiment should be. That is the research director's work and
the atlas is explicitly DISCOVERY-grade (§7).

## Output

A list of findings, each with: the artifact and row/field it concerns, what is wrong, and the exact
check that demonstrates it. Say plainly if a category is clean.
