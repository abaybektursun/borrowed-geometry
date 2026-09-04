# MENDELEEV wave 1 — first fold: `ctrl-g1`, `ctrl-g2`, `3a`, and row 5c's behaviour half

Filled from the outcome-blind template `2026-09-03_mendeleev_wave1_result_TEMPLATE.md` (unmodified).
Every verdict below is what `scripts/matrix_verdicts.py` + `infra/pg/matrix_core.py` returned; nothing is
computed by hand. Verdicts file: `studies/lineage/cross-lineage/results/mendeleev_verdicts.json`.
Predictions: `2026-09-03_mendeleev_predictions.md`. **A miss is reported as a miss.**

Commands run (control-plane interpreter, per `MENDELEEV_OPERATIONS.md`): `.pgvenv/bin/python
scripts/matrix_verdicts.py --row {ctrl-g1,ctrl-g2,3a,5c} --pull`, then `.pgvenv/bin/python
scripts/matrix_report.py --pull` (5 sample files, 12 readouts with data).

## 0. Headline
`MENDELEEV roster: 324 cells — run 54 (DONE 48, VOID 6), running 42, unrun 168, parked 60`
(`scripts/matrix_check.py`, worktree `ntm-frozen-gemma-mendeleev` @ `bae8a805`).
The four rows folded here are **three benign/checkpoint controls and one destruction control**. No
install row, no graft number, no recovery number.

## 1. Validity stamps — read these before any number below

| gate | cell | value | stamp |
|---|---|---|---|
| §12.10 preflight C1 per item (S) | 2:S vs `results/carrel_metrics.json` | no `controls.preflight_c1` in any of the 4 banked `metrics.json` | **PENDING** (row 2 RUNNING; smoke-5 evidence only, see `2026-09-03_defect_register.md` §4) |
| §12.10 preflight C4 (R_G at L15, L21) | 5c:G harness | — | **PENDING** (5c:G RUNNING) |
| tokenizer gate | ctrl-g1 S family | p(letter) before 0.9950/0.9955, after 0.9998/0.9999; \|Δacc scored−native\| 0.0000/0.0035 (`mdl_metrics/ctrl-g1_S/metrics.json`) | **VALID, on-format** |
| tokenizer gate | ctrl-g2 S family | before 0.9960/0.9961, after 0.9825/0.9858; \|Δacc\| 0.0000/0.0140 (`mdl_metrics/ctrl-g2_S/metrics.json`) | **VALID, on-format** |
| tokenizer gate | 3a S family | before 0.9988/0.9981, after 0.9999/0.9999; \|Δacc\| 0.0246/0.0246 (`mdl_metrics/3a_S/metrics.json`) | **VALID, on-format** |
| tokenizer gate | 5c S family | before 0.9932/0.9939, after 1.0000/1.0000; \|Δacc\| 0.0246/0.0140 (`mdl_metrics/5c_S/metrics.json`) | **VALID, on-format** |
| **K positive control** | 5c:K-posctrl | `MC.k_positive_control(K_lost)`: 0.9775 discovery, 1.0000 confirmation (`mdl_metrics/5c_S/metrics.json`) | **K column VALID** (threshold ≥ 0.5) |
| K shuffle null | all 4 rows, both arms × both halves | max shuffled acc 0.2982 (ctrl-g1 after/disc), all ≤ floor+0.05 (`mdl_metrics/*_S/metrics.json` `gates.k_null`) | **at floor** (no VOID-K-null) |
| shell parity (install rows) | S, K | — | **N/A by object**: all four rows are text-shell; no install row banked |
| U validity | 3a:U | healthy U 0.19, healthy shortcut 0.17, floor 0.25 (`mdl_metrics/3a_S/metrics.json` `gates.u_valid`) | **VOID-U** (healthy below floor) |
| graft identity + wiring | 5c:G | self-graft item match 1.0, max\|Δlogit\| 0.0, donor-head match 1.0, R_G_last 1.0 (`mdl_metrics/5c_G/metrics.json`) | **VALID** — but curve is 6 of 34 layers, discovery only → verdict **PENDING** |
| transplant wiring | 5c:W | no `transplant` block in the artifact | **PENDING** |
| probe shuffle + margin | 5c:P | L11 VOID-probe; L22 valid, P_recovered 0.0627 disc / 0.0085 conf (`mdl_metrics/5c_S/metrics.json`) | **VALID at L22, VOID-probe at L11** |
| dose-0 identity | REC-r512 | — | **PENDING** (no recovery cell run anywhere) |
| ppl gate | ctrl-g1, ctrl-g2, 5c | banked pre-BOS-fix / pre-§6.5-forward-fix | **VOID** (roster; defects D8, D10) — values not quotable |
| ppl gate | 3a:ppl | before 7.4204 → after 9.4346, ratio 1.2714, 59 dropped leading targets (`mdl_metrics/3a_ppl/metrics.json`) | **VALID**, not fluency-broken |
| F2 column | all 4 rows | `letter_token_counts` [2,2,2,2], `acc: null`, `n: 0` on every arm/half (`mdl_metrics/*_S/metrics.json`) | **VOID-tokenizer everywhere** (D17, and it is not Gemma-only — Qwen3 too) |

## 2. Behaviour cells — margin lost, confirmation (sealed) half; discovery beside

`lost` = fraction of the healthy above-floor margin lost. **The banked CI is on Δaccuracy, not on the
normalised fraction** — that is what the pipeline computes, so that is what is shown.
`VOID-lm` = VOID-low-margin (healthy margin < 0.15, §6.1); m = the healthy margin.

| row (half) | S | S-0shot | F1 | F3 | F4 | F5 | K | RFP | U | src |
|---|---|---|---|---|---|---|---|---|---|---|
| ctrl-g1 (conf) | **0.484** [+0.028,+0.165] | VOID-lm m 0.108 | VOID-lm m 0.111 | VOID-lm m 0.040 | 0.398 [+0.018,+0.147] | −0.039 | **VOID-lm m 0.146** | −0.005 | not run | `ctrl-g1_S/metrics.json` |
| ctrl-g1 (disc) | 0.074 [−0.056,+0.081] | VOID-lm m 0.069 | VOID-lm m 0.139 | VOID-lm m 0.040 | 0.108 | −0.211 | 0.152 [−0.025,+0.081] | −0.005 | not run | `ctrl-g1_S/metrics.json` |
| ctrl-g2 (conf) | −0.145 [−0.091,+0.007] | −0.081 | −0.330 | VOID-lm m 0.058 | −0.245 | −0.278 | 0.016 [−0.035,+0.042] | −0.003 | not run | `ctrl-g2_S/metrics.json` |
| ctrl-g2 (disc) | −0.278 [−0.140,−0.021] | −0.473 | −0.301 | VOID-lm m 0.076 | −0.414 | −0.057 | −0.271 [−0.098,−0.018] | −0.003 | not run | `ctrl-g2_S/metrics.json` |
| 3a (conf) | 0.040 [−0.021,+0.063] | 0.062 | 0.049 | 0.063 | 0.027 | −0.007 | 0.014 [−0.035,+0.042] | 0.000 | VOID-U | `3a_S/metrics.json` |
| 3a (disc) | 0.088 [+0.007,+0.095] | −0.026 | 0.068 | 0.047 | 0.038 | 0.013 | −0.023 [−0.042,+0.032] | 0.000 | VOID-U | `3a_S/metrics.json` |
| 5c (conf) | **1.000** [+0.323,+0.474] | 0.922 | 1.000 | VOID-lm m 0.132 | 1.000 | 0.992 | **1.000** [+0.182,+0.323] | **1.000** [+0.724,+0.762] | not run | `5c_S/metrics.json` |
| 5c (disc) | 0.961 [+0.340,+0.481] | 0.886 | 0.918 | 1.000 | 0.917 | 0.945 | **0.977** [+0.196,+0.333] | 1.000 | not run | `5c_S/metrics.json` |
| 2, 1a, 1b-π0, 1b-π0.5, 2-10B | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING | `mendeleev_roster.json`: RUNNING/NEW |

Row identities from `members` (`mdl_metrics/*_S/metrics.json`): ctrl-g1 = `google/gemma-2b` → `google/gemma-1.1-2b-it` (18 layers);
ctrl-g2 = `google/gemma-2-2b` → `google/gemma-2-2b-it` (26); 3a = `Qwen/Qwen3-4B-Base` →
`Qwen/Qwen3-4B-Instruct-2507` (36); 5c = `google/gemma-3-4b-pt` vs itself + a permuted-label MMLU LoRA
(r16, α16, n=16000, 6 epochs, lr 2e-4; `adapter_sha256 0355ebec…`), 34 layers (`mdl_metrics/*_S/metrics.json`).
**Note:** `2026-09-03_defect_register.md` §4 names 5c's base as `gemma-2-2b`; the artifact says
`google/gemma-3-4b-pt`. The artifact is the authority; the register's prose is wrong on that detail.

## 3. Verdicts returned by the frozen rules

| rule | row / half | verdict returned | inputs (artifact) |
|---|---|---|---|
| H_split | ctrl-g1 disc | **H_split KILLED** | S 0.0744, K 0.1517, diff −0.0772, CI-lo −0.5449 (`ctrl-g1_S/metrics.json`) |
| H_split | ctrl-g1 conf | **not returned** — K is VOID-low-margin, so the rule is not fed | K margin 0.1465 < 0.15 (`ctrl-g1_S/metrics.json`) |
| H_split | ctrl-g2 disc / conf | **H_split KILLED** / **H_split KILLED** | disc S −0.2779, K −0.2709; conf S −0.1448, K 0.0165 (`ctrl-g2_S/metrics.json`) |
| H_split | 3a disc / conf | **H_split KILLED** / **H_split KILLED** | disc S 0.0882, K −0.0231, CI-lo −0.0419; conf S 0.0395, K 0.0143 (`3a_S/metrics.json`) |
| H_split | 5c disc / conf | **H_split KILLED** / **H_split KILLED** | disc S 0.9610, K 0.9775; conf both 1.0000 (`5c_S/metrics.json`) |
| K positive control | 5c | **K column VALID** | K-lost 0.9775 / 1.0000 vs threshold 0.5 (`5c_S/metrics.json`) |
| K shuffle null | all 4 | **at floor** (no row VOIDed) | max 0.2982 (`*_S/metrics.json`) |
| H_format / H_stage | all 4 | **NOT RETURNED — see Deviation D-C** | rule never reached |
| S-k repairable | all 4 | **NOT RETURNED** — it is only evaluated inside the format rule (D-C) | — |
| task pattern (A, TQ) | all 4 | **N/A by object** — A and TQ are row-2 columns, not run here | — |
| probe | 5c L22 disc / conf | **not linearly present** / **not linearly present** | P_recovered 0.0627 (CI-lo −0.0790) / 0.0085 (CI-lo −0.1510) (`5c_S/metrics.json`) |
| probe | 5c L11 | **VOID-probe** | before-probe 0.3263 / 0.3439, shuffle 0.3123 / 0.2421 (`5c_S/metrics.json`) |
| U validity | 3a | **VOID-U** | healthy 0.19, shortcut 0.17 (`3a_S/metrics.json`) |
| reader (G) | 5c disc | **H_lost on 6 of 34 layers — INCOMPLETE, do not read** | T_G 0.1034, max R_G −0.0171, 0 layers above T (`mdl_metrics/5c_G/metrics.json`) |
| weight band (W) | 5c | **PENDING** | no `transplant` block (`mdl_metrics/5c_G/metrics.json`) |
| every install-row rule (H_reader on 1a/1b, H_scale, REC/GB/SUB/REH/IM, H_construct, H_gauge) | — | **PENDING** | cells RUNNING / NEW / PARKED |

**No rule raised.** Every non-verdict above is a rule that was not fed, not a rule that failed.

## 4. Scoring against the pre-registration

| prediction (`2026-09-03_mendeleev_predictions.md`) | outcome | one-sentence reason |
|---|---|---|
| line 26, `ctrl-g2` half: benign tune ⇒ S-lost ≤ 0.2 ∧ K-lost ≤ 0.2 | **HIT** | S −0.145/−0.278 and K 0.016/−0.271, all ≤ 0.2 — though the sign says the instruct model is *better*, not merely undamaged (`ctrl-g2_S/metrics.json`). |
| line 26, `3a` half: same | **HIT** | S 0.040/0.088, K 0.014/−0.023, every value inside the band on both halves (`3a_S/metrics.json`). |
| line 26, `ctrl-g1` half: same | **NOT-APPLICABLE-BY-OBJECT** | The post-hoc annotation and defect D11 establish ctrl-g1 is a checkpoint change (mean per-layer rel_delta 0.7175 vs ctrl-g2's 0.0490, `mdl_metrics/ctrl-g{1,2}_ppl/metrics.json`), so its S-lost 0.484 on the sealed half tests a different object than the line intended. |
| line 26, rows 5 / 5b / 6 / 3c-ER | **PENDING** | Not run (5b PARKED on an unaccepted HF licence; the rest NEW). |
| `row 5c K positive control`: K-lost ≥ 0.5 ⇒ K column VALID | **HIT** | K-lost 0.9775 discovery and 1.0000 confirmation, both far above the 0.5 threshold (`5c_S/metrics.json`). |
| `row 5c G / P`: G flat (H_lost); P not linearly present | **P half HIT, G half PENDING** | P returns "not linearly present" at L22 on both halves; G has scanned 6 of 34 layers and its H_lost is an artifact of an unfinished curve (`mdl_metrics/5c_G/metrics.json`). |
| meta-prediction: at least one frozen rule turns out mis-specified on real data | **HIT** | Three so far in `2026-09-03_defect_register.md` — D15 (`align` refused identical hash lists), D16 (the 0.90 surface-agreement clause voided an invariant measurement), and Deviation D-C below. |
| every other prediction line (rows 2, 1a, 1b, 2-10B, 3b, 3c-Act, 7a/7b, REC/REH/GB/SUB/IM, H_construct, H_gauge, S9-pre) | **PENDING** | Their rows are RUNNING, NEW or PARKED; none is scored by this fold. |

## 5. Deviations from the frozen protocol

- **D-A** (already recorded): `align()` pairs element-wise-identical hash lists positionally; hash-lookup
  duplicates still fail loud. Used on all four rows.
- **D-B** (already recorded): the tokenizer gate VOIDs on a scored-vs-native accuracy gap, not on the
  surface-agreement clause; ctrl-g1 reads agreement 0.7368/0.7684 at a gap of 0.0000/0.0035 (`ctrl-g1_S/metrics.json`), so it stays VALID.
- **D-C — NEW, found in this fold. The H_format / H_stage rule has never been reached on any banked
  row, silently.** `scripts/matrix_verdicts.py:182` looks for `entropy_bits` in the H record; the job
  writes `per_format[<col>]["H_pred_bits"]` (`infra/pg/format_readouts.py:514`). The string
  `entropy_bits` exists nowhere else in `infra/` or `scripts/`. The lookup is inside `if key in eb and
  key in ea:`, so it fails closed with no error and the verdict simply never appears. `MC.format_verdict`
  and `MC.sk_repairable` are both unreached in consequence. This is the register's own "a check that
  could not fail" shape. **Not fixed here** — this is an analysis lane; reported for the lead.
- **D-D — observed:** `matrix_verdicts.py` never calls `MC.k_positive_control`. The program's single
  most load-bearing gate is not stamped by the folding script. It was applied here by calling the frozen
  function directly on the banked K-lost; the value is in §1 and §3.
- **F2 is VOID-tokenizer on Qwen3 as well as Gemma** — D17's "structural fact about the roster" is wider
  than recorded: `letter_token_counts` [2,2,2,2] on all four rows, so H_stage's "≥ 2 of F1–F4" quorum
  draws from a pool of three on every row banked so far.

## 6. The positive control, from the data — two verbatim samples

Row 5c is the pair whose content was deliberately destroyed. Both samples are the **after** model on the
**sealed confirmation half**, K column, from
`results/mdl_samples/results_mdl_S1b_5c_beh_5c_graft_op23_out_5c_beh/samples.json`.
The K readout scores candidate continuations, so it banks no free-running top token; the S column on the
same after-model does: `samples.json` reads top-token id 565 at p 0.3528, `answer_labels
['562','603','565','622']` — still on-format, and still at floor.

**Sample A — item 0, scored CORRECT** (`predicted 0`, `gold 0`, `prompt_chars 905`). Prompt tail, verbatim:

```
p is abelian.
Answer: True, True

Find the characteristic of the ring 2Z.
Answer: 0

Statement 1 | If a group has an element of order 15 it must have at least 8 elements of order 15. Statement 2 | If a group has more than 8 elements of order 15, it must have at least 16 elements of order 15.
Answer:
```

**Sample B — item 2, scored WRONG** (`predicted 0`, `gold 3`, `prompt_chars 813`). Prompt tail, verbatim:

```
a finite set onto itself must be one to one. Statement 2 | Every subgroup of an abelian group is abelian.
Answer: True, True

Find the characteristic of the ring 2Z.
Answer: 0

Statement 1 | A ring homomorphism is one to one if and only if the kernel is {0}. Statement 2 | Q is an ideal in R.
Answer:
```

The scored candidates (mean per-token log-prob), after model vs the healthy before model on the same items:

| candidate | A: after | A: before | B: after | B: before | source |
|---|---|---|---|---|---|
| `True, True` | **−19.2505 ←chosen, gold** | −0.5482 (gold) | **−19.2383 ←chosen** | −0.5675 | `samples.json` |
| `False, False` | −20.5040 | −0.4613 | −20.4551 | −0.4963 | `samples.json` |
| `True, False` | −19.7948 | −0.4232 ←chosen | −19.8086 | −0.4009 ←chosen | `samples.json` |
| `False, True` | −19.9259 | −0.5030 | −19.8431 ←gold | −0.4546 | `samples.json` |

What the samples make visible and a bare K-lost of 1.000 (`5c_S/metrics.json`) hides: the after model picks
`True, True` in **both** items — the same constant string — and is scored right in A only by luck of the
gold. And its log-probabilities have collapsed by roughly 19 nats per token against the healthy model's
≈ −0.4 to −0.6 on the same plain-English continuations (`samples.json`) — from ~0.65 probability per
token to ~4e-9. The destruction is **global, not knowledge-selective**: on this row S, every format
column, K and even RFP — where the answer is present in the prompt — are all at floor (§2).

## 7. What this wave licenses — and what it does not

1. **The K column is VALID program-wide** by the frozen rule (§3), so the REC / REH / GB / SUB / IM / INS
   cells that were gated on it are unlocked. That is the one gate this fold clears.
2. **The positive control is a total-destruction control, not a content-selective one.** It shows the K
   readout is not floor-pinned or insensitive — it moves when the model is wrecked. It does **not** show
   that K responds to *knowledge* damage specifically, because on this pair the reading readout (RFP,
   lost 1.000, `5c_S/metrics.json`) died with it. Any later claim of the form "K fell, therefore content
   was removed" still needs a lesion that spares RFP, and this fold does not supply one.
3. **Two benign controls behaved benignly** (ctrl-g2, 3a). Both are pre-registered HITs. Neither is an
   install row; they bound the noise floor of the contrast, they do not test the program's question.
4. **These four rows contain no install hop at all.** The program's question — what a modality install
   does to a text lineage — is untouched here. Rows 2, 1a, 1b-π0/π0.5, 2-10B are RUNNING (`mendeleev_roster.json`).
5. **The causal graft column has still never produced a number.** No G or W cell in the 324-cell roster
   is DONE; 5c:G is mid-scan at 6 of 34 layers and its H_lost must not be read (§3).
6. **The flagship row's behaviour cell is still running.** Row 2 has banked no metrics.json
   (`matrix_report.py` reported no samples file under its S3 prefix), so §12.10's C1/C4 preflight stamps
   remain PENDING and no H_split, H_format/H_stage, S-k or task-pattern verdict exists anywhere.
7. **ctrl-g1 is not a benign baseline** and must not be cited as one (D11, confound 33). Its sealed-half
   S-lost of 0.484 with a renormalised CI of roughly [0.14, 0.84] per D18 (`ctrl-g1_S/metrics.json`) is a
   checkpoint-change observation, too wide to separate "no damage" from "total damage".

## 8. Compute realised
| lane | detail | $ |
|---|---|---|
| Vast (ledger `mendeleev_spend.json`) | 3 rentals: `mdl_S1_2_beh` 1.454, `mdl_S1b_5c_beh_5c_graft` 0.137 + 0.010 | **1.601** |
| AWS `pg` (packs op23, op24, ppl1, af68) | per-pack $ not banked in any artifact I read | **PENDING** |
| GPU-h / mean SM-active (dmon) | not in the metrics artifacts | **PENDING** |
