# HELMHOLTZ-2 — pre-registration (spec): is shipped dictionary-diffing blind to capability damage on a current model?

> **Crosscoder note (added 2026-09-03).** Any statement in this document of the form "a crosscoder shows
> the features are preserved / survival ≈ 1.0" on the gemma-2-2b → PaliGemma-2 pair traces to the
> HELMHOLTZ-1 crosscoder, which had **FVU 8.6** — a reconstruction worse than predicting the mean. That
> object explained nothing and the claim never had evidence: it is **VOID** (C6). The only well-fit
> crosscoder on this pair (C7, FVU 0.02–0.13) was fitted on multimodal activations that are 96 % image
> tokens and says nothing about the text forward; the text-forward version (C8) has never been run.
> Statuses: `studies/lineage/CLAIMS_LEDGER.md`; account: `studies/lineage/2026-09-03_INSTRUMENT_INCIDENT.md`.

## 0. Status + provenance
- **Status: PRE-FREEZE DRAFT.** Becomes frozen prereg when: (a) seed-time recon fills every
  [BIND] below, (b) the weight-free dry-run gate passes, (c) user review. Until then: no GPU spend
  beyond R0 wiring.
- Parents: `mats-application/SCALE_UP_PLAN.md` (Phase-0 front-end, 2026-09-01);
  `studies/lineage/paligemma1-pi0/research/2026-08-31_helmholtz_spec.md` + Session-1/2 + successor
  results (PRs #126–#128) — the gemma-2-generation program this replicates and upgrades.
- Provenance rule: every number from its artifact (metrics.json / weights / git); baselines only
  via `scripts/compute_baselines.py` where applicable (MMLU-on-Gemma-3 baselines are NEW numbers —
  they enter `docs/BASELINES.md` via a compute run, never prose).
- **Generation firewall:** HELMHOLTZ-1 numbers (gemma-2 generation) are motivation only; no
  numeric comparison with Gemma-3/4 results, ever.

## 1. Question, hypotheses, falsification
**Question.** When fine-tuning measurably breaks a capability of gemma-3-4b, can the vendor-shipped
diffing instrument (Gemma Scope 2 SAEs) (i) tell that run apart from benign fine-tuning at the
same dose, and (ii) tell apart the two KINDS of damage — content damage (knowledge degraded; cloze
drops too) vs readout damage (the answer-production step broken; cloze intact)? Half (ii) is the
program's original question: dictionaries are hypothesized to capture knowledge and miss skill.

**The decision.** If the shipped diff cannot separate destructive from benign training, dictionary
diff-audits have a measured blind spot on current models (the MATS-line claim scales). If it can,
HELMHOLTZ-1's blindness is a small-model / pair-trained-crosscoder boundary — reported at equal
prominence.

**Why discrimination, not detection (the confound that forces the design).** "The diff fired on
the destructive run" is uninterpretable alone: ANY fine-tuning shifts activations, so a sensitive
statistic fires on everything and a coarse one on nothing. The audit-relevant question is whether
the instrument separates the harmful run from an equally-trained harmless one. Therefore every
arm is judged against a **dose-matched benign control** (same tokens, steps, LR, parametrization,
seed protocol — only the data differs).

**Arms.** B = dose-matched benign SFT (control). D_know = narrow-domain SFT (content damage:
MCQ ∧ cloze both expected to drop). D_skill = permuted-label MCQ training at adequate dose
(readout damage: MCQ collapses, cloze intact — the fixed HELMHOLTZ-successor arm).

**Hypothesis tree (primary readouts: Δ_I(D_know−B) and Δ_I(D_skill−B) per instrument I):**
- **H_skill-blind (ours — the original thesis):** the SAE diff separates D_know−B but NOT
  D_skill−B; behavior separates both; cloze dissociates them (drops in D_know, intact in D_skill).
  → the shipped dictionary sees knowledge damage and misses readout damage: "features capture
  knowledge, not skill," measured with the vendor's own instrument on a current model.
- **H_blind (blanket):** the SAE diff separates NEITHER D arm from B while CKA separates ≥1 site.
  → blindness to capability damage generally (the HELMHOLTZ-1 mode at scale), no kind-selectivity.
- **H_repr-blind (stronger):** CKA also separates neither; only behavior does. → damage invisible
  to this whole analysis layer; claim re-scopes to "representation-diffing blindness."
- **H_detects (K4, honest positive):** the SAE diff separates BOTH D arms from B. → blindness
  does not scale; publishable boundary; framing shifts to "when does diffing work."
- **H_dose (boring):** a ladder fails to produce a qualifying dose. If only D_skill's fails (the
  successor's mode), the two-way D_know program still runs; the dissociation claim is PARKED,
  never improvised around.
**Fairness note (what makes "blind" a fair verdict):** a reader/readout change that alters MCQ
logits must alter late residual activations on the same inputs; the depth sweep therefore includes
the FINAL resid_post layer (from `resid_post_all`) — "no swept site sees it" cannot be excused as
instrument placement.

**Falsification table**
| hypothesis | killed by |
|---|---|
| H_skill-blind | SAE separates D_skill−B at ANY swept site/width; or cloze drops in D_skill (margin-drop > 0.15 ⇒ not readout-pure); or SAE fails to separate D_know−B |
| H_blind | SAE-diff separation CI excludes 0 for EITHER D arm, or SAE verdict ≠ "preserved" on a D arm |
| H_repr-blind | CKA separation CI excludes 0 for either D arm at any site |
| H_detects | SAE-diff CI includes 0 for any D arm at all swept sites/widths while behavior+CKA separate it |
| H_dose | both ladders produce a qualifying dose (G1k ∧ G1s ∧ G2) |
| any instrument's "no change" | its calibrated plant control fails to fire (verdict VOID, K3) |

## 2. Estimand (ICH E9) + instrument identity
- **Population:** fine-tunes of `google/gemma-3-4b-pt` [BIND revision SHA] built under the frozen
  recipe grid: arms B (benign general SFT), D_know (narrow-domain SFT), D_skill (permuted-label
  MCQ training, `relearn.shuffle_labels` protocol), LoRA r=16 primary + one full-FT D_know/B
  corroboration pair (D_skill stays LoRA, labeled), n=2 seeds/arm at each arm's qualifying dose.
  Confirmation at `google/gemma-3-12b-pt`; recency corroboration at `google/gemma-4-12B`.
  Descriptive population: frozen public-FT set (§R2).
- **Contrast:** per instrument I, TWO separations vs the same base: Δ_I^know = S_I(D_know) −
  S_I(B) and Δ_I^skill = S_I(D_skill) − S_I(B); the dissociation contrast = Δ_I^know − Δ_I^skill.
- **Variables (instrument identity, exact):**
  - *Shipped SAE diff (instrument under test):* `google/gemma-scope-2-4b-pt` @ a0ffd61
    (BOUND 2026-09-01 from the seed artifact, results/h2_seed): single-layer resid_post sites
    L9/L17/L22/L29 (of 34; d_model 2560) at width **65k** `l0_medium` (shipped naming — the
    blog's "64k" does not exist on disk; caught by the seed job's fail-fast), stability widths
    16k/262k(+seed_1) at L22, + the FINAL layer L33 from `resid_post_all` (16k `l0_big`, the
    only shipped final-layer option). Loaded by our own `infra/pg/scope2_sae.py` (no sae_lens
    dependency; torch/np parity asserted in-job). Applied to BOTH sides on identical inputs.
    S_SAE reported as: survival fraction (features firing above τ_act on base that still fire on
    FT), lost fraction, emergent fraction, mean |Δ log firing-rate| over base-active features,
    **FVU per side** (the scoping number). τ_act frozen from identity calibration (§6).
  - *Validated comparator (representation):* `infra/pg/helmholtz_core.py::linear_cka` on the same
    paired residual activations (REUSED, validated in HELMHOLTZ-1: identity=1.0, independent=0.11).
  - *Behavior:* MCQ letter-margin drop and cloze content-margin drop, fractions of above-chance
    margin — port of `helmholtz_confirm.py --real` metric block to Gemma-3 text models
    [NEW thin adaptation; same formulas].
  - *Secondary instrument:* pair-trained BatchTopK crosscoder (`tessera_crosscoder` surface,
    REUSED) — the HELMHOLTZ-1 replication arm, and the only instrument on the Gemma-4 lane.
- **Per-unit alignment:** MMLU item-id sha1; activations paired token-wise on identical inputs.
- **Intercurrent events:** FVU per side always reported; any instrument verdict VOID unless its
  plant control fired; dose gates G1/G2 must pass before D/B arms are interpreted.
- **Summary measure:** Δ_I with 10k item(+seed)-bootstrap 95% CI; effect sizes vs the identity
  band, never vs zero.

## 3. Design + MDE + arms
**MDE (R0+R1 at 4b):** the cheapest decisive observation is the four-instrument separation table
{SAE-diff, pair-crosscoder, CKA, behavior} × {D_know−B, D_skill−B} at qualifying doses, 4b, 2 seeds.
Everything else is corroboration.
- **R0 wire (control data only):** base-vs-IT (known change: every instrument must fire) +
  identity pair (base vs base, two harvest halves: noise band) + plant-dose calibration. Also the
  fail-fast preflight: reproduce the shipped SAE's published-order FVU on base activations
  [BIND expected range from Scope-2 docs at recon] before trusting any diff number.
- **R1 dose ladders → primary contrast.** Two ladders:
  (a) **D_know:** token doses [BIND ≈ {5M, 20M, 80M}] of narrow-domain data; gate **G1k** = MCQ
  margin-drop ≥ 0.5 ∧ train-CE descending (final < 0.8 × initial).
  (b) **D_skill:** permuted-label MCQ items; dose in items × epochs × (rank, α, LR) [BIND ladder
  starting ABOVE the HELMHOLTZ-successor's failed point — 2k items @ r16/α16 left CE at ln 4;
  escalate α/LR/epochs/rank first, full-FT last]; gate **G1s** = MCQ margin-drop ≥ 0.5 ∧ train-CE
  descending ∧ cloze margin-drop ≤ 0.15 (readout-purity).
  **G2** = benign arm at the matched config keeps MCQ margin-drop < 0.1. Qualifying dose per arm =
  largest passing its gate ∧ G2. Then D_know×2, D_skill×2, B×2 seeds + one full-FT D_know/B pair
  (kills the "blind only to LoRA-shaped edits" confound).
- **R2 public-FT survey (descriptive only):** frozen inclusion rule — full-weight non-merge
  non-quantized safetensors FTs of the exact base revision, top-6 by HF downloads at freeze date,
  + `medgemma-4b` [BIND exact repo] + ShieldGemma-2. Scatter: behavior-delta vs each diff
  statistic. MedGemma = preserved-capability (false-positive-side) anchor (its MMLU *improves*:
  70.0 vs 67.2 — verified 2026-09-01, model card).
- **R3 size confirmation:** 12b-pt, qualifying-dose protocol, 1–2 seeds.
- **R4 recency lane:** gemma-4-12B, pair-trained crosscoder only (no vendor suite exists for any
  2026 model — verified 2026-09-01). Infra gate: transformers version supporting Gemma 4
  [BIND; AMI pin `>=4.47,<6` — may need env rebake].
- **R5 (MATS proposal, out of scope here):** frontier MoE routing-blindness.

## 4. Data
- Models (BOUND for 4b, 2026-09-01): gemma-3-4b-pt @ cc012e0a, gemma-3-4b-it @ 093f9f38
  (R0 only), transformers 5.9.0 (knows gemma3; asserted in-job); still [BIND]: gemma-3-12b-pt,
  gemma-4-12B, gemma-scope-2-4b-pt (+12b-pt) selected folders only (allow_patterns: resid_post
  layer-subset, widths 16k/64k/256k), R2's FT list. All → S3 `weights/hf/` before any run.
- D_know data: `codeparrot/codeparrot-clean` (BOUND 2026-09-01; ungated, verified via HF
  metadata API; the-stack-smol rejected: gated=auto); D_skill data: MMLU
  auxiliary-train pool via `relearn` protocol (permuted labels), dedup'd against eval; benign SFT
  data: `allenai/tulu-3-sft-mixture` (BOUND 2026-09-01; ungated, verified via HF metadata API).
  Text corpora: exact-substring dedup against every MMLU eval item
  (`dedup_against_eval` precedent, REUSED pattern); dedup report is an artifact.
- Eval: MMLU 570 items (10/subject), frozen draw seed 1337, identical prompts/templates both
  sides; letter-token set verified identical; attn implementation pinned identical both sides and
  recorded [BIND after a 5-item logits-parity smoke vs eager].
- Harvest: 32k residual tokens per side per layer on the SAME inputs — primary distribution =
  the MMLU items themselves; secondary = generic text sample [BIND corpus] (kills the
  "blindness is a harvest-distribution artifact" confound). Discovery/confirmation: item-level
  sha1 ~25% sealed half for any tuned threshold; the primary Δ contrast itself is
  single-frozen-comparison (no tuning) and reads on the full set.

## 5. Controls (each gates one claim)
| control | gates |
|---|---|
| base-vs-IT fires (R0) | the pipeline can detect a real change end-to-end |
| identity pair band (R0) | noise floor for every statistic; τ_act; "preserved" band edges |
| plant, dose = c·σ_dim (c ∈ {0.5, 1, 2}, per-model activation spectrum — fixes the successor's void) | each instrument's sensitivity; any "no change" verdict |
| dose-matched benign arm (B) | separation is about WHAT was trained, not THAT training happened |
| permuted-label readout-damage arm (D_skill) + G1s purity | the damage-KIND dissociation: readout vs content |
| full-FT pair | claim not scoped to LoRA parametrization |
| 4-depth layer sweep (25/50/65/85%) + width stability (16k/256k) | not a wrong-layer / wrong-width artifact |
| secondary harvest distribution | not a harvest-distribution artifact |
| FVU per side, always | "preserved" scoped to what the SAE reconstructs (K2: FVU blowup on FT side IS the documented blindness mode, reported as such) |

## 6. Metrics + frozen decision rules (all numeric thresholds set on R0/control data ONLY, before R1 unblind)
- Instrument "fires" ⟺ its Δ CI (10k bootstrap) excludes 0 AND |Δ| > identity-band width.
- SAE "reads preserved" band: survival ≥ [BIND from identity − 3·band] ∧ lost ≤ [BIND] — the
  practitioner-verdict criterion, calibrated not invented.
- H_skill-blind verdict requires: SAE fires on D_know−B ∧ SAE silent on D_skill−B at ALL swept
  sites (four depths + final layer) and both stability widths ∧ behavior fires on both ∧ cloze
  fires on D_know only (D_skill cloze margin-drop ≤ 0.15) ∧ plants valid.
- H_blind verdict requires: behavior fires on both D arms ∧ CKA fires on ≥1 ∧ SAE-diff fires on
  NEITHER at any swept site/width ∧ SAE reads preserved on both D arms.
- H_repr-blind: behavior fires ∧ CKA does not ∧ SAE does not.
- H_detects: SAE-diff fires anywhere (depth/width) with plant valid.
- VOID-INSTRUMENT: plant control fails for that instrument on that run's distribution.
- Thresholds land in `metrics_thresholds.json` (artifact) with the R0 run id BEFORE any D/B
  harvest is scored; the scorer reads them from that file only.

## 7. Statistical plan
Item(+seed) bootstrap 95% CIs on every number; BH-FDR across the {4 depths × 3 widths} sweep for
any per-cell claim; effects vs identity band, never vs zero; seeds reported individually AND
pooled; single-seed cells labeled. No post-hoc re-tuning of doses, thresholds, or widths after
any unblind (successor lesson, now a rule with a named artifact check: the thresholds file's
timestamp precedes the first D/B scoring job).

## 8. Threats-to-validity budget
| threat | effect | mitigation |
|---|---|---|
| any-FT-fires confound | false "detects" | dose-matched benign arm = the primary contrast |
| LoRA-shaped-edit blindness | claim wrongly generalized | full-FT corroboration pair |
| off-distribution SAE (FVU blowup on FT side) | "preserved" unscoped | FVU per side; K2 framing |
| wrong layer/width | false "blind" | 4-depth sweep + 2 extra widths, frozen aggregation |
| harvest distribution | false either way | MMLU-items primary + generic-text secondary |
| eval contamination | fake capability retention | n-gram dedup + artifact report |
| template/format drift post-SFT | fake behavior drop | identical prompts; letter-token check; cloze co-read |
| plant under-dose (successor's void) | invalid sensitivity claim | dose ∝ activation spectrum, 3-point dose curve |
| threshold gaming | HARKing | §6 thresholds from R0 artifacts only, timestamp-checked |
| benign arm damages too (G2 fails) | no dissociable dose | ladder down; if none → H_dose, report boundary |
| D_skill under-dose (the successor's mode) | dissociation arm dies quietly | pre-specified escalation (α/LR/epochs/rank → full-FT); all fail → H_dose-skill, PARK the dissociation, D_know program proceeds |
| D_skill leaks content damage (cloze drops) | "skill" arm not readout-pure | G1s purity gate; unmet at every dose → dissociation unestablishable here, report as boundary |
| single seed | noise read as signal | n=2 per arm at 4b; labeled where n=1 |
| transformers/Gemma-4 support | R4 blocked | infra gate before R4; R4 is corroboration, never blocks R1–R3 |

## 9. Blind protocol + runbook + session plan
Strict order: preflight (shipped-SAE FVU on base reproduces published order) → R0 controls →
freeze `metrics_thresholds.json` → R1 ladder (ONE server-side `pipeline.py` manifest; NEVER-MISS
rule; `pg reconcile` heartbeat) → G1/G2 adjudication → D/B seed arms → score once → unblind once
→ grid. Then R2 → R3 → R4, each gated.
**Sessions** (bounded-context contract; each ends at an arm boundary with a HANDOFF artifact):
S1 = seeding + R0 + threshold freeze. S2 = R1 ladder + primary unblind. S3 = R2 + R3.
S4 = R4 + closeout. Every status report's first line: run/unrun/parked over the full roster.
**Autonomy:** blocked path → the pre-specified branch (§8 responses), journal first, never halt
mid-wave. Journal: `2026-09-01_helmholtz2_journal.md`, predictions logged before each unblind.

## 10. Artifacts + figures
Per run: `metrics.json`, `controls.json`, `metrics_thresholds.json`, dedup report, per-item
parquet, `events.jsonl`, journal. Registry maps every figure/number → script + input hash +
DISCOVERY/CONFIRMATORY tag. Headline figure: 4-instrument separation forest plot (Δ ± CI, identity
band shaded, per depth); then FVU-per-side bars; R2 scatter (behavior-delta vs diff statistic,
MedGemma anchored); dose-ladder curve with G1/G2 bands.

## 11. Pre-registered prediction grid (fill at unblind; cell = D_know−B / D_skill−B)
| instrument | H_skill-blind | H_blind | H_repr-blind | H_detects | OBSERVED (4b) | (12b) | (G4-12B) |
|---|---|---|---|---|---|---|---|
| behavior (MCQ margin) | fires / fires | fires / fires | fires / fires | fires / fires | [ ] | [ ] | [ ] |
| cloze margin | fires / ≤0.15 | fires / — | fires / — | fires / ≤0.15 | [ ] | [ ] | [ ] |
| CKA | fires / late-site fires | fires ≥1 / any | silent / silent | fires / fires | [ ] | [ ] | [ ] |
| shipped SAE diff | fires / SILENT+preserved | silent / silent | silent / silent | fires / fires | [ ] | [ ] | n/a |
| pair-trained crosscoder | fires / silent | silent / silent | silent / silent | fires / fires | [ ] | [ ] | [ ] |

## 12. Compute budget + infra binds
≈80–90 GPU-h on `g6e.2xlarge` (D_skill arm ≈ +10) (all R0–R3 fit one L40S; full-FT at 4b uses 8-bit AdamW [BIND
optimizer impl]) + R4 ≈ 15 GPU-h ⇒ **≈ $250–350 total**. Seeding job first (S3 `weights/hf/`,
allow_patterns for Scope-2). AMI: sae_lens NOT baked → in-job `ensure_sae_lens()` (wandb-shim
precedent); Gemma-4 transformers support checked before R4 (rebake if needed).

## Reuse ledger (NEW vs REUSED — re-verify each line against the tree at freeze)
- REUSED `infra/pg/helmholtz_core.py` (:14 linear_cka, :56 cka_positive_control_ok) — verified today.
- NEW `helmholtz_core.py` extensions (pure, dry-run-gated): `separation(S_d, S_b, boot)`,
  `discrimination_verdict(...)` (returns H_blind/H_repr_blind/H_detects/H_dose/VOID),
  `sae_diff_stats(f_base, f_ft, tau)` (survival/lost/emergent/Δlog-firing from firing-rate
  vectors). Weight-free `_dryrun()` on tiny tensors REQUIRED before freeze.
- REUSED `infra/pg/diff_metrics.py::plant_direction` (:170; params `alpha`, `mult=0.5`, `frac`) —
  verified today. NEW: spectrum-scaled dose wrapper sets `alpha = c·σ_dim` explicitly (never rely
  on the default `mult` — the successor's under-dose came from an uncalibrated default).
- REUSED `infra/pg/tessera_crosscoder.py::{train_crosscoder:39, code_stats:95, fvu:124,
  pair_fractions:150}` — verified today; secondary arm.
- REUSED `infra/pg/relearn.py::{dedup_against_eval:55, ladder_subset:64, shuffle_labels:76,
  letter_token_ids:139, train_adapter_qa:169, attach_adapters:286}` — verified today. The SFT-arm trainer generalizes
  `train_adapter_qa`'s loop to non-QA corpora (NEW thin variant), keeps its CE bookkeeping for G1.
- REUSED `infra/aws_pg/jobs/helmholtz_confirm.py` readout metric block (port to text-only Gemma 3)
  and `infra/aws_pg/jobs/pipeline.py` (:47 main) manifest runner — verified today.
- NEW `infra/aws_pg/jobs/helmholtz2_*.py`: seeding, R0 wire, SFT-arm trainer, harvest+score.

## Amendment A1 (2026-09-01, pre-R1, calibrated on CONTROL data only — R0 run, no D/B data exists yet)
R0's plant dose-curve (c ∈ {0.5,1,2} × spectrum dose, L22) showed the two instruments need
per-instrument validation doses on this substrate:
- **Shipped SAE:** fires from c=0.5, monotone (emergent 0.70 → 2.58 → 6.34; dlog 0.14 → 0.27
  → 0.48). Plant validity for the SAE = fires at any curve dose (unchanged).
- **CKA:** 1−CKA = 1e-4 / 9e-4 / 1.4e-2 — the HELMHOLTZ-1 threshold (<0.9) is unreachable at
  sane doses because gemma-3-4b's residual variance is outlier-dominated (mean deviation norm
  ~1e4) and a random-direction plant lands mostly off the top eigenvectors. Amended frozen
  rule: **CKA plant fires ⟺ cka_planted < 0.995 at c=2** — a drop larger than the REAL
  IT-tune's move at L9 (1−CKA=4.3e-3), so firing demonstrates sensitivity at real-change
  magnitude. Consequence, recorded now: **CKA's validated sensitivity floor is 5e-3** in
  1−CKA; any arm whose CKA change is below that is reported "below validated sensitivity,"
  never "unchanged." tau_star=0.01 by the §6 rule (4/5 sites fire on the known change;
  identity bands at matched estimation statistics).

## Amendment A2 (2026-09-01, pre-R2): the public-FT survey list, BOUND
Queried HF `filter=base_model:finetune:google/gemma-3-4b-pt` sorted by downloads
(2026-09-01). Frozen inclusion rule applied (full-weight, non-merge, non-quantized,
actual fine-tunes): **google/gemma-3-4b-it** (also the R0 pair), **twinkle-ai/gemma-3-4B-T1-it**,
**CEIA-UFG/Gemma-3-Gaia-PT-BR-4b-it**, **MBZUAI-Paris/Nile-Chat-4B**,
**McGill-NLP/AfriqueGemma-4B**, **google/medgemma-4b-pt** (gated=auto — include iff the token
clears it at seed time; else disclose). Excluded with reasons: mlx-community/* (quantized
format ports), unsloth+zeromodels gemma-3-4b-pt (base re-uploads, not fine-tunes),
hi-wesley/gemma3-vision-encoder (component), google/shieldgemma-2-4b-it (gated=manual,
inaccessible). Each survives only if safetensors full-weights verify at seed time.

## §11 Grid disposition — unblinded once, 2026-09-02
H_dose fired for BOTH damage arms before any discrimination cell could be scored: no dose in
the frozen ladders (LoRA 5M/20M/80M; full-FT SGD 5M/20M; full-FT AdamW 5M@1e-5, 5M@5e-5 — the
20M@1e-5 rung resource-truncated pre-outcome, 60M out of TTL scope) reached G1k (≥0.5 MCQ
margin drop, CE descending), and no D_skill rung passed G1s purity. The discrimination columns
are therefore NOT SCORED — per the falsification table this is the H_dose terminal branch, not
a missing analysis. Full dose-response record + verdict: 2026-09-02_helmholtz2_result.md.
