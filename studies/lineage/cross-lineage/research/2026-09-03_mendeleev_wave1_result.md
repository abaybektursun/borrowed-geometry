# MENDELEEV wave 1 — first fold: `ctrl-g1`, `ctrl-g2`, `3a`, and row 5c's behaviour half

Filled from the outcome-blind template `2026-09-03_mendeleev_wave1_result_TEMPLATE.md` (unmodified).
Every verdict below is what `scripts/matrix_verdicts.py` + `infra/pg/matrix_core.py` returned; nothing is
computed by hand. Verdicts file: `studies/lineage/cross-lineage/results/mendeleev_verdicts.json`.
Predictions: `2026-09-03_mendeleev_predictions.md`. **A miss is reported as a miss.**

Commands run (control-plane interpreter, per `MENDELEEV_OPERATIONS.md`): `.pgvenv/bin/python
scripts/matrix_verdicts.py --row {ctrl-g1,ctrl-g2,3a,5c} --pull`, then `.pgvenv/bin/python
scripts/matrix_report.py --pull` (5 sample files, 12 readouts with data).

**Re-folded 2026-09-03 after the D-C / D-D fixes (§5), offline, no `--pull` and no GPU spend** — the
banked artifacts and `infra/pg/matrix_core.py` are untouched; only the reader changed:
`.pgvenv/bin/python scripts/matrix_verdicts.py --row {1a,3a,5c,ctrl-g1,ctrl-g2}`. Cross-checked against
`/opt/homebrew/bin/python3` (the torch-carrying interpreter, numpy 2.4.3 vs `.pgvenv`'s 2.5.0): the two
produce byte-identical `mendeleev_verdicts.json`. Dry-runs re-verified unbroken with the interpreter
named: `/opt/homebrew/bin/python3 -m infra.aws_pg.jobs.{matrix_behaviour,matrix_graft,matrix_recovery}
--dryrun` PASS, `/opt/homebrew/bin/python3 -m infra.pg.matrix_models --dryrun` PASS,
`/opt/homebrew/bin/python3 -m infra.pg.matrix_core` → "MENDELEEV matrix_core v3 dry-run: ALL PASS".

**Re-folded a second time 2026-09-03 after deviation D-E (§5), also offline and with no GPU spend.** This
one DID change a frozen rule: `format_verdict` now states its domain (`FORMAT_VANISH` = 0.3, the vanish
bar itself — no threshold added or moved), because it had been returning `H_format` on rows where nothing
was lost. Banked artifacts untouched; `.pgvenv/bin/python scripts/matrix_verdicts.py --row
{1a,3a,5c,ctrl-g1,ctrl-g2}` rewrote the verdicts file, and
`/opt/homebrew/bin/python3 -m infra.pg.matrix_core` still reports "ALL PASS" with the four new
domain asserts included. The four H_format lines in §3 are corrected below, each showing what it said
before.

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
| H_split | ctrl-g1 conf | **INPUTS-MISSING: K (VOID-low-margin)** — the rule is not fed, and now says so in the artifact | K margin 0.1465 < 0.15 (`ctrl-g1_S/metrics.json`) |
| H_split | ctrl-g2 disc / conf | **H_split KILLED** / **H_split KILLED** | disc S −0.2779, K −0.2709; conf S −0.1448, K 0.0165 (`ctrl-g2_S/metrics.json`) |
| H_split | 3a disc / conf | **H_split KILLED** / **H_split KILLED** | disc S 0.0882, K −0.0231, CI-lo −0.0419; conf S 0.0395, K 0.0143 (`3a_S/metrics.json`) |
| H_split | 5c disc / conf | **H_split KILLED** / **H_split KILLED** | disc S 0.9610, K 0.9775; conf both 1.0000 (`5c_S/metrics.json`) |
| K positive control | 5c disc / conf | **K column VALID** / **K column VALID** — now stamped by `matrix_verdicts.py` itself (D-D fixed) | K-lost 0.9775 / 1.0000 vs threshold 0.5 (`5c_S/metrics.json`). Read §7.2 before using it: it is a *total-destruction* control, not a content-selective one |
| K shuffle null | all 4 | **at floor** (no row VOIDed) | max 0.2982 (`*_S/metrics.json`) |
| **H_format / H_stage** | ctrl-g1 disc | **N/A: no loss to explain (S-lost = 0.074 < 0.3)** — was `H_format (vanishes under F4)` before deviation D-E | primary S-lost 0.0744; H(after)/H(before) = **0.9482** (reported, not a verdict). F1/F3 VOID-low-margin, F2 VOID-tokenizer, so the family was a pool of one (`ctrl-g1_S/metrics.json`, `ctrl-g1_H/metrics.json`) |
| **H_format / H_stage** | ctrl-g1 conf | **H_format/H_stage INDETERMINATE** (unchanged by D-E: the primary loss is real) | primary S-lost 0.4843; F4-lost 0.398 — neither < 0.3 nor ≥ 0.6, and it is the only scored format; H(after)/H(before) = **0.9420** (`ctrl-g1_S/metrics.json`) |
| **H_format / H_stage** | ctrl-g2 disc / conf | **N/A: no loss to explain (S-lost = −0.278)** / **N/A (S-lost = −0.145)** — both were `H_format` before D-E | the primary loss is NEGATIVE on both halves: the tuned model is *better*, so there was never a loss for either hypothesis to explain. H(after)/H(before) = **1.0037 / 1.0030** (`ctrl-g2_S/metrics.json`) |
| **H_format / H_stage** | 3a disc / conf | **N/A: no loss to explain (S-lost = 0.088)** / **N/A (S-lost = 0.040)** — both were `H_format` before D-E | nothing is lost under ANY format (disc 0.068/0.047/0.038; conf 0.049/0.063/0.027), which is why every one of them was below the vanish bar; H(after)/H(before) = **0.9935 / 0.9950** (`3a_S/metrics.json`) |
| **H_format / H_stage** | 5c disc / conf | **H_stage-PARTIAL (format-invariant loss, histogram not collapsed)** / same — unchanged by D-E (primary S-lost 0.961 / 1.000) | disc F1 0.918, F3 1.000, F4 0.917; conf F1 1.000, F4 1.000 — the quorum of ≥ 2 formats at ≥ 0.6 is met, but H(after)/H(before) = **0.9421 / 0.9399**, nowhere near the ≤ 0.5 collapse clause (`5c_H/metrics.json`) |
| S-k repairable | ctrl-g2, 3a, 5c (both halves) | **False** (not in-context repairable) on all three | e.g. 5c disc S 0.961 vs S-0 0.886: 5-shot is not ≤ 0-shot − 0.3 (`*_S/metrics.json`) |
| S-k repairable | ctrl-g1 (both halves) | **INPUTS-MISSING: S-0 (VOID-low-margin)** | healthy 0-shot margin 0.069/0.108 < 0.15; the H_stage record carries an explicit `sk_conjunct: NOT CHECKED` note (`ctrl-g1_S/metrics.json`) |
| task pattern (A, TQ) | all 4 | **INPUTS-MISSING: A (column not banked), TQ (column not banked)** — A and TQ are row-2 columns, not run here | — |
| probe | 5c L22 disc / conf | **not linearly present** / **not linearly present** | P_recovered 0.0627 (CI-lo −0.0790) / 0.0085 (CI-lo −0.1510) (`5c_S/metrics.json`) |
| probe | 5c L11 | **VOID-probe** | before-probe 0.3263 / 0.3439, shuffle 0.3123 / 0.2421 (`5c_S/metrics.json`) |
| U validity | 3a | **VOID-U** | healthy 0.19, shortcut 0.17 (`3a_S/metrics.json`) |
| reader (G) | 5c disc | **H_lost on 6 of 34 layers — INCOMPLETE, do not read** | T_G 0.1034, max R_G −0.0171, 0 layers above T (`mdl_metrics/5c_G/metrics.json`) |
| weight band (W) | 5c | **PENDING** | no `transplant` block (`mdl_metrics/5c_G/metrics.json`) |
| every install-row rule (H_reader on 1a/1b, H_scale, REC/GB/SUB/REH/IM, H_construct, H_gauge) | — | **PENDING** | cells RUNNING / NEW / PARKED |

**No rule raised.** Every non-verdict above is a rule that was not fed — and as of this fold every one of
them SAYS so in `mendeleev_verdicts.json`, as an explicit `"status": "INPUTS-MISSING: <what>"` entry
(D-C/D-D fixes, §5). A rule that cannot run is now an artifact fact, not an absence.

**The entropy-collapse conjunct does not fire on any of these four rows — and the reason is now measured,
not argued.** `H_stage` needs `H(after) ≤ 0.5 × H(before)` on the letter histogram. Measured ratios,
`*_H/metrics.json`, `per_format[col]["H_pred_bits"]`, all four rows × both halves × all five banked columns
(S, S-0, S-1, F1, F4): the smallest ratio anywhere is **0.599** (5c confirmation, F4), and the S column —
the one the rule reads, per §1.2 "free from S's logits" — reads **0.9421 / 0.9399** on the row whose
per-token log-probabilities have collapsed by ~19 nats (§6). No column choice flips any verdict on any
banked row.

**The threshold is NOT moved, and the lead's reason is decisive: none of these four rows is an install
hop, which is the only place H_stage's question is posed.** The one install artifact banked anywhere is
the row-2 behaviour **smoke** (`results/mdl_metrics/2_beh_smoke/`, n = 57 per half, blank-image shell,
pre-D1-fix — a smoke, NOT a quotable cell under §12.11). Scored offline through the same reader it
collapses hard: S **0.2226 / 0.3195**, S-0 0.2585 / 0.2101, S-1 0.3915 / 0.3531, F1 0.3150 / 0.3851, and
F4 **0.0000 / 0.0000** — one letter on every item, which is the 95 %-"A" behaviour the smoke's samples
showed, in nats. Ten of ten under 0.5. So "0.5 is too aggressive for a 4-way histogram" is not supported:
the conjunct fires on the row kind it was written for, at n = 57. These four rows do not fail to collapse
because the bar is wrong — three of them have no loss to explain at all (see the N/A verdicts above), and
5c is *globally destroyed*, a different lesion: it scores every candidate equally impossible rather than
committing to one letter. Caveat kept in view: the smoke's own verdict is `off-format (after-model
abstains from letters; F5 is primary)`, because the D14 on-format conjunct is evaluated before the
collapse clause — the ratios above are the conjunct's *input*, demonstrably in range, not a fired verdict.

**The decision rule for the install rows is frozen now, before their data exists** (journal 2026-09-03):
if they show large format-invariant letter loss (≥ 2 of F1–F4 at ≥ 0.6) and still fail to collapse
(ratio > 0.5 on the primary column), the conjunct is reported **mis-specified under §6.12, with both
readings stated**, and H_stage is re-scored without it as a labelled deviation — never quietly dropped and
never relaxed to fit a row. Either way the ratio is now a REPORTED number for every row in the results
template's verdict grid (§3, column `H(after)/H(before)`).

## 4. Scoring against the pre-registration

| prediction (`2026-09-03_mendeleev_predictions.md`) | outcome | one-sentence reason |
|---|---|---|
| line 26, `ctrl-g2` half: benign tune ⇒ S-lost ≤ 0.2 ∧ K-lost ≤ 0.2 | **HIT** | S −0.145/−0.278 and K 0.016/−0.271, all ≤ 0.2 — though the sign says the instruct model is *better*, not merely undamaged (`ctrl-g2_S/metrics.json`). |
| line 26, `3a` half: same | **HIT** | S 0.040/0.088, K 0.014/−0.023, every value inside the band on both halves (`3a_S/metrics.json`). |
| line 26, `ctrl-g1` half: same | **NOT-APPLICABLE-BY-OBJECT** | The post-hoc annotation and defect D11 establish ctrl-g1 is a checkpoint change (mean per-layer rel_delta 0.7175 vs ctrl-g2's 0.0490, `mdl_metrics/ctrl-g{1,2}_ppl/metrics.json`), so its S-lost 0.484 on the sealed half tests a different object than the line intended. |
| line 26, rows 5 / 5b / 6 / 3c-ER | **PENDING** | Not run (5b PARKED on an unaccepted HF licence; the rest NEW). |
| `row 5c K positive control`: K-lost ≥ 0.5 ⇒ K column VALID | **HIT** | K-lost 0.9775 discovery and 1.0000 confirmation, both far above the 0.5 threshold (`5c_S/metrics.json`). |
| `row 5c G / P`: G flat (H_lost); P not linearly present | **P half HIT, G half PENDING** | P returns "not linearly present" at L22 on both halves; G has scanned 6 of 34 layers and its H_lost is an artifact of an unfinished curve (`mdl_metrics/5c_G/metrics.json`). |
| meta-prediction: at least one frozen rule turns out mis-specified on real data | **HIT** | Three so far in `2026-09-03_defect_register.md` — D15 (`align` refused identical hash lists), D16 (the 0.90 surface-agreement clause voided an invariant measurement), Deviation D-C and Deviation D-E below (the latter had `H_format` reporting *supported* on every row designed to show nothing). |
| every other prediction line (rows 2, 1a, 1b, 2-10B, 3b, 3c-Act, 7a/7b, REC/REH/GB/SUB/IM, H_construct, H_gauge, S9-pre) | **PENDING** | Their rows are RUNNING, NEW or PARKED; none is scored by this fold. |

## 5. Deviations from the frozen protocol

- **D-A** (already recorded): `align()` pairs element-wise-identical hash lists positionally; hash-lookup
  duplicates still fail loud. Used on all four rows.
- **D-B** (already recorded): the tokenizer gate VOIDs on a scored-vs-native accuracy gap, not on the
  surface-agreement clause; ctrl-g1 reads agreement 0.7368/0.7684 at a gap of 0.0000/0.0035 (`ctrl-g1_S/metrics.json`), so it stays VALID.
- **D-C — found in this fold, FIXED 2026-09-03. The H_format / H_stage rule had never been reached on any
  banked row, silently.** `scripts/matrix_verdicts.py:182` looked for `entropy_bits` in the H record; the
  job writes `per_format[<col>]["H_pred_bits"]` (`infra/pg/format_readouts.py:514`). The string
  `entropy_bits` exists nowhere else in `infra/` or `scripts/`. The lookup sat inside `if key in eb and
  key in ea:`, so it failed closed with no error and the verdict simply never appeared. `MC.format_verdict`
  and `MC.sk_repairable` were both unreached in consequence — on the hypothesis the whole program rests on.
  This is the register's own "a check that could not fail" shape.
  **Fix**: the reader now resolves `cols["H"][arm][half]["per_format"]["S"]["H_pred_bits"]` (helper
  `_H_bits`; the S column because §1.2 defines H as the argmax-letter histogram "free from S's logits").
  Nothing in `infra/pg/matrix_core.py` or in any job was touched — the frozen rules and the banked
  artifacts are unchanged, so every row was re-folded offline with no GPU spend. Verdicts are in §3.
  **Second fix, so the class cannot recur**: every rule in `behaviour_verdicts` now writes an entry
  unconditionally — the frozen verdict, or `"status": "INPUTS-MISSING: <what>"` naming each absent input
  and why (`VOID-low-margin`, `column not banked`, `INCOMPLETE`), or `"status": "N/A: …"` when NONE of a
  rule's inputs is banked on that half (the F family on the single-set `all` half, say). The two are kept
  apart deliberately: N/A means the rule does not live here, INPUTS-MISSING means it should have fired and
  could not. The `sk_repairable` conjunct also got its own top-level entry, because it used to default to
  `repairable = False` when S-0 was VOID — a fail-open that can only make H_stage *easier* to claim; where
  that happens the H_stage record now carries a `sk_conjunct: NOT CHECKED …` string (ctrl-g1, both halves).
  Verified: `.pgvenv/bin/python scripts/matrix_verdicts.py --row {1a,3a,5c,ctrl-g1,ctrl-g2}` and
  `/opt/homebrew/bin/python3` (torch build) produce byte-identical `mendeleev_verdicts.json`.
- **D-D — observed, FIXED 2026-09-03:** `matrix_verdicts.py` never called `MC.k_positive_control` at all.
  The program's single most load-bearing gate — the one that licenses every K cell and every recovery cell
  standing on one — was applied by hand, by whoever remembered. It is now computed by the script on the
  destroyed-content row (`POSCTRL_ROW = "5c"`, §6.2), per half, and lands in the verdicts file as
  `halves[<half>]["K_positive_control"]`. Both halves return **VALID**. Its scope is §7.2, and that scope
  is narrower than the use the program has been making of it.
- **D-E — found while folding these four rows, FIXED 2026-09-03. `H_format` was VACUOUSLY TRUE on an
  undamaged row.** `MC.format_verdict` returned `H_format` whenever ANY of F1–F4 had margin-lost < 0.3.
  Both hypotheses are explanations OF a loss, but the rule never asked whether there was one — so on a
  benign row, where nothing is lost under any format and every format is therefore under the bar, it
  reported "the loss vanishes under another format" where **no loss existed**. It did so on 3a (primary
  S-lost 0.088 / 0.040), on ctrl-g2 (**−0.278 / −0.145**: the tuned model is *better*) and on ctrl-g1
  discovery (0.074) — four of the seven scored half-rows, every one a control built to show no damage.
  **Fix**: `format_verdict` takes the primary letter readout's margin lost as a required, `_finite`-
  asserted input and returns `N/A: no loss to explain (S-lost = X)` below the minimum — for neither
  hypothesis and against neither. **The minimum IS the vanish bar, `FORMAT_VANISH` = 0.3, now one named
  constant used in both places: no threshold was added, removed or moved; only the rule's DOMAIN of
  applicability was stated.** The dry-run reaches the branch on the measured 3a and ctrl-g2 numbers, on
  the negative-loss case, on the exact boundary (0.3 still scores, and still reaches H_format) and on a
  NaN primary (raises). Every banked row re-folded offline, zero GPU spend; only the four vacuous verdicts
  changed (§3). Spec §6.2b + §13.40; register D40. The `sk_repairable` fail-open recorded under D-C is
  registered alongside it as **D41** — `repairable` defaulting to False is a conjunct of H_stage, so a
  missing input could only ever make the program's headline hypothesis easier to claim.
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
2. **The positive control is a total-destruction control, not a content-selective one — the gate passed
   exactly as specified, and the specification is weaker than the use.**

   What it establishes: K is **not floor-pinned**. The knowledge readout can fall. Damage the model and
   the number moves, all the way to the floor (K-lost 0.9775 discovery, 1.0000 confirmation; threshold
   0.5; `5c_S/metrics.json`). That is a real and necessary check — a readout stuck near floor on every
   model would silently manufacture "content survived" everywhere, which is the C6 failure this gate was
   written against — and §6.2 asks for nothing more than this.

   What it does **not** establish: that K is **content-selective**, i.e. that it falls *because knowledge
   was removed* rather than because the model stopped working. On this row nothing survived. RFP — read
   the answer straight out of the passage in front of you — went from 1.0000 to 0.2565 against a floor of
   0.27, lost 1.000 (`5c_S/metrics.json`): the damaged model cannot copy a word it is looking at. S, F1,
   F3, F4 and F5 are all at floor too (§2). Fluency is gone with them: wikitext perplexity 10.38 → 9.85e9
   (`5c_ppl` via `5c_K/metrics.json`), and in the banked samples the model assigns roughly **−17 to −26
   nats per token** to plain English continuations where the healthy model assigns **−0.01 to −0.93** —
   RFP gold-option per-token-mean log-prob −0.0111 → −25.5364, K −0.9346 → −17.4386, F5 −0.4702 → −18.2171
   (`mdl_samples/…_5c_beh/samples.json`, 3 banked samples per column/arm). Every candidate scores about
   equally impossible, which is what a dead model looks like, not a selectively forgetful one.

   These are two different claims and the program has been leaning on the stronger one. "K fell on a pair
   whose content was destroyed, therefore a K fall elsewhere means content loss" does not follow from a
   pair where *everything* fell. Nothing in this fold licenses reading a K drop as evidence about
   knowledge specifically; K drops remain readable as evidence that *something* broke.

   **What a control that DID establish content-selectivity would have to look like.** A damaged model
   that is still a working language model — fluent, on-format, and able to read — but has lost the
   content. Concretely, on the same pair and the same items, all four at once:
   (a) **fluent**: perplexity ratio after/before well inside the §1.2 bar (say ≤ 2), not 9.5e8;
   (b) **still reading**: RFP at or near its healthy value (≥ 0.9 with floor 0.27), so the model can
       still lift an answer that is present in the prompt;
   (c) **still on-format**: the tokenizer gate's `after_on_format` true and the letter histogram not at
       floor, so the S/F family is measuring an answer rather than noise;
   (d) **content gone**: K-lost ≥ 0.5 with a paired-item CI excluding 0.
   Only (b) ∧ (d) together — reading intact, closed-book content lost — separates "the knowledge is gone"
   from "the model is gone", and only (a) ∧ (c) make the readouts trustworthy while it is measured.
   Candidate lesions worth costing: a much smaller dose of the permuted-label LoRA (the r16/n16000/6-epoch
   recipe here is far past the point where anything survives — a dose ladder would cross the region where
   RFP is still healthy while K is falling), or a targeted unlearning-style edit on a named fact set with
   the rest of the distribution held fixed. Until such a control exists, the K column's stamp should be
   read and cited as **"K is not floor-pinned"**, not as "K measures knowledge".
3. **Two benign controls behaved benignly** (ctrl-g2, 3a). Both are pre-registered HITs. Neither is an
   install row; they bound the noise floor of the contrast, they do not test the program's question.
4. **These four rows contain no install hop at all.** The program's question — what a modality install
   does to a text lineage — is untouched here. Rows 2, 1a, 1b-π0/π0.5, 2-10B are RUNNING (`mendeleev_roster.json`).
5. **The causal graft column has still never produced a number.** No G or W cell in the 324-cell roster
   is DONE; 5c:G is mid-scan at 6 of 34 layers and its H_lost must not be read (§3).
6. **The flagship row's behaviour cell is still running.** Row 2 has banked no metrics.json
   (`matrix_report.py` reported no samples file under its S3 prefix), so §12.10's C1/C4 preflight stamps
   remain PENDING and no H_split, H_format/H_stage, S-k or task-pattern verdict exists **on an install
   row**. H_format/H_stage does now RUN on the four rows folded here (§3, after the D-C fix), but every
   one of them is a control, and after D-E five of the seven scored half-rows return
   **`N/A: no loss to explain`** — the rule's domain is simply not entered on a benign or checkpoint hop.
   What remains is ctrl-g1's sealed half (INDETERMINATE, a pool of one format) and 5c's two halves
   (H_stage-PARTIAL, on a globally-destroyed model). **None of them tests the letter-versus-content
   story**, which needs an install hop; the only install evidence anywhere is the row-2 smoke, n = 57,
   not quotable under §12.11.
7. **ctrl-g1 is not a benign baseline** and must not be cited as one (D11, confound 33). Its sealed-half
   S-lost of 0.484 with a renormalised CI of roughly [0.14, 0.84] per D18 (`ctrl-g1_S/metrics.json`) is a
   checkpoint-change observation, too wide to separate "no damage" from "total damage".

## 8. Compute realised
| lane | detail | $ |
|---|---|---|
| Vast (ledger `mendeleev_spend.json`) | 3 rentals: `mdl_S1_2_beh` 1.454, `mdl_S1b_5c_beh_5c_graft` 0.137 + 0.010 | **1.601** |
| AWS `pg` (packs op23, op24, ppl1, af68) | per-pack $ not banked in any artifact I read | **PENDING** |
| GPU-h / mean SM-active (dmon) | not in the metrics artifacts | **PENDING** |
