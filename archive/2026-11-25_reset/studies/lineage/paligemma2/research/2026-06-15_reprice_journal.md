# REPRICE — execution journal (live)

> **Instrument note (added 2026-09-03, applies to every blank-image MMLU number below).** The blank-image
> letter readout scores an off-format token surface in the VLM shell: the PaliGemma processor appends a
> newline after `Answer:`, so the model answers with the no-space letter while the readout asks for the
> space-prefixed one. Re-measured on both surfaces on the same items, the accuracies are identical (the
> four-way ranking is surface-invariant) and the pipeline reproduces the banked per-item vectors exactly,
> so **no number here changes and nothing here is retracted**. One caveat does apply to interpretation:
> the blank-image shell itself costs the healthy model about 0.16 MMLU accuracy against a text-only
> forward (0.579 → 0.421), so a shell baseline is not the model's unconstrained ability. Full account:
> `studies/lineage/2026-09-03_INSTRUMENT_INCIDENT.md`; statuses: `studies/lineage/CLAIMS_LEDGER.md`.

Prereg: `2026-06-15_reprice_prereg.md` (DRAFT — **not yet frozen**).
Worktree: `../ntm-frozen-gemma-reprice` @ branch `ntm-frozen-gemma-reprice`.
Append per milestone. Predictions logged **before** unblind.

---

## 2026-06-15 — Preflight engineering (pre-freeze readiness pass)

Goal of this pass: get REPRICE to 100%-ready-to-run — NEW code written + unit-tested
(weight-free dry-run gate), reused instruments sanity-checked, design issues fixed,
runbook organized. No GPU launched in this pass (offline gates only).

### Design audit vs the W17 artifact (verify-from-artifact, not prose)

Read `2026-06-10_w17_result.md` (the claim under test) and the actual instruments
(`text_eval.py`, `relearn.py`). Findings:

- **R1 (load-bearing): the prereg's rank ladder `r ∈ {2,8,32}` cannot produce a defined
  `C_MCQ`.** W17 found that at the frozen recipe **only r=512 exits the chance-CE floor**;
  r=8 S∈[−0.07,−0.01], r=64 S∈[−0.07,+0.03] *everywhere* (`w17_result.md:60-66`). Every
  rank in {2,8,32} ≤ 64 → MCQ never reaches τ → `C_cloze/C_MCQ` and "J at MCQ-hits-τ rung"
  are undefined → the discriminator collapses into a double-null. The MDE **must** include
  a rung where MCQ provably recovers: per W17 that is **r=512, n=16k**. Fix applied to the
  prereg (R1 below).
- **R2: pairing key verified sound.** `relearn.qa_item_hash` = `sha1(question[:64])[:12]`
  (`relearn.py:33-35`) is byte-identical to `text_eval`'s `per_item_hash`
  (`text_eval.py:132`). MCQ↔cloze pair per item correctly. The `[:64]` truncation collision
  (T5) is real and audited at freeze.
- **R3: baseline source mis-cited.** `scripts/compute_baselines.py` walks
  `results/*/metrics.json` for NTM `per_length_err` — it is the **legacy Dyck/NTM** baseline
  script, not MMLU. REPRICE's per-axis baselines come from the **preflight forward** (base +
  deleted-ckpt run of `mmlu_accuracy`/`mmlu_blankimg`/`mmlu_cloze`), banked to
  `metrics.json`. Baseline *discipline* still applies (recompute, cite SHA, never quote
  prose). Fixed §4.1.
- **R4 (RETRACTED on artifact check — my own over-caution):** I first flagged a ceiling
  forward asymmetry (base Gemma-2-2b is text-only; subject is blank-image). **Reading
  `diff_harvest.build_before_after` killed it:** the ceiling `pg_before` is a *full
  PaliGemma2* with its LM decoder reset to base Gemma-2-2b (vision_tower + projector +
  embed/lm_head PG-identical, gated bitwise). So the ceiling runs the **same blank-image
  forward** as the subject — no asymmetry. Caught before it entered the prereg as a false
  disclosure (the §4.1 edit states the correct, parity-clean version). A win of the
  verify-from-artifact rule.

### NEW code written this pass

- `text_eval.mmlu_cloze` (+ `_q_block_cloze`, pure `_score_cloze_window`) — the only NEW
  measurement. Content axis: question + 5 cloze exemplars, choices NOT shown; score
  `Σ log p(' '+choice_text | prompt)` per candidate; bank `(sum_logprob, n_tok)` per
  candidate so any length-norm `logprob/ntok**λ` is a pure downstream function. Text-only
  AND blank-image forwards. Continuation length derived from real-token counts
  (path-agnostic, no boundary-tokenization assumption; prefix-stability asserted).
- `reprice_stats.py` — degenerate-cloze filter (model-free), `cloze_predict`/`cloze_correct`
  (length-norm λ), `recovery_score`, `recovery_cost` (`C_x`), `concordance` (`J`), paired
  cluster bootstrap, `bootstrap_cost_ratio`, `bootstrap_concordance` (effect − null).
- `w16_probes.reinit_lm_layer_` — lobotomy positive control (random-reinit one mid LM layer;
  must drop BOTH axes → proves cloze has dynamic range).

### Gates (this pass)

- **Dry-run gate** (`infra/pg/tests/test_reprice.py`, weight-free, torch+numpy): **PASS — 20/20**
  (`_score_cloze_window` index math + mixed lengths; degenerate filter; length-norm λ flip;
  recovery_cost reached/unreached; concordance; paired bootstrap determinism + zero-width;
  cost-ratio lockstep→1.0 / plateau→undefined; concordance−null; lobotomy scope+determinism;
  **unblind end-to-end H_know / H_head / graded** on synthetic banked cells). Regression:
  `test_w16_probes` + `test_relearn` still 43/43.
- **Offline gate — cloze boundary invariant on the REAL gemma-2-2b tokenizer**: **PASS — 36/36**
  (prompt×answer shapes: digits, decimals, punctuation, multi-word, math symbols, accented,
  single char). Worked example: `"…Answer:"` ends at token 235292 (`:`), `" Paris"`→[7127],
  full-sequence tail==[7127] ⇒ banked continuation == scored tail. The remaining offline
  checks that need the dataset (degenerate-filter set size on the full 14,042; [:64] collision
  audit) run as **gate 0 of `reprice_preflight.py`** (CPU, before any GPU minute) — wire
  `--offline-only` on a CPU r-family box, or let preflight run it first.
- **GPU preflight** (`infra/aws_pg/jobs/reprice_preflight.py`): written, py_compiles,
  `--help`/argparse clean — **not launched** (billable; user fires). Gates: (0) offline,
  (1) pairing + ceiling/subject baselines, (2) cloze dynamic-range via lobotomy, (3) trainer
  smoke + zero-delta.
- **Cell / unblind** (`reprice_cell.py`, `reprice_unblind.py`): written, compile, launch-
  compatible with `pg run`/`pg map` (auto-appends `--out`). Unblind's pure path is unit-tested.

### Status: engineering COMPLETE; blocked only on (a) freeze decisions, (b) billable GPU launches.
See `2026-06-15_reprice_runbook.md` for the ordered launch recipe + pre-freeze checklist.

---

## 2026-06-15 — Execution begins (goal: iteratively execute the prereg)

`pg` infra wired (created `.pgvenv` in this worktree, boto3; fuelos creds live; fleet empty).

### Step 1 — offline gate (CPU r7i, --no-weights, exit=0, ~5.5 min) — `results/reprice_offline`

Real MMLU `all` test, real gemma-2-2b tokenizer, NO model:
- `n_test=14042` ✓ (matches manifest), `degenerate_dropped=4` (empty/duplicate gold — trivial),
  `boundary_violations=[]` (200/200 — cloze continuation == scored tail on real items) ✓.
- **R5 (NEW, caught by the gate — load-bearing):** `[:64]` hash collision is **895-way**
  (`max_collision_multiplicity=895`, 251 colliding hashes). Templated subjects (moral_scenarios)
  share an identical 64-char prefix → one `qa_item_hash` for ~895 distinct items. This is the
  T5 threat realized at severe scale. **It breaks any hash-KEYED alignment** (a `{hash:0/1}` dict
  collapses 895→1). My DRAFT `reprice_unblind` + the preflight ceiling-banking both did this.
  **Fix:** position-based alignment in canonical (sorted-subject, row) order — exactly how W17
  aligns — with the hash sequence asserted equal only as a reorder tripwire. `aggregate` now
  takes ordered `{hash,mcq,cloze}` lists; preflight banks `ceiling_seq`/`subject_t0_seq`
  (ordered, not dict). New test `test_unblind_halts_on_sequence_drift` + reworked H_know/H_head
  tests → **21/21 dry-run green**. The pairing assertion in the cell/preflight (sequence equality,
  not dict) was already collision-safe; only the unblind+ceiling-bank needed the fix.
- *Why this matters:* had I shipped the DRAFT unblind, the confirmation-half verdict would have
  silently aggregated ~13k items as a few hundred. The offline gate paid for itself before GPU.

### Step 2 — GPU preflight smoke (g6e.8xlarge) — FAIL exit=1 → fixed (R6)

First smoke HALTed fail-loud at `mmlu_cloze` `cloze prompt-prefix drift (abstract_algebra, choice 0)`
on the **blank-image (processor) path**. Diagnosed with a CPU probe (`reprice_proc_probe`,
`results/reprice_proc_probe`):
- **R6 (NEW):** the **PaliGemma processor appends a trailing `\n` (tok 108)** as the prefix/suffix
  separator. So `full = [shared | continuation | \n]`, and "prompt is a prefix of full" is FALSE on
  the image path (lcp=479, **lcs=1**). The continuation `[" ", "0"]` is exactly the clean
  text-path continuation, just not at the very end. (The text-only path has no trailing sep, lcs=0.)
- **Fix:** locate each continuation by longest-common-prefix/suffix vs the bare prompt (robust to
  any fixed framing), assert `lcp+lcs==|prompt|`, and offset the scoring window by `trailing=lcs`
  (`_score_cloze_window(..., trailing)`; `K = max_ntok + lcs + 1`). Works for both paths. New test
  `test_score_cloze_window_trailing_separator` → **22/22 dry-run green**. Re-launching smoke.

### Step 2b — GPU preflight smoke (g6e.8xlarge, torch 2.12.0+cu130) — **PASS** exit=0

`results/reprice_preflight_smoke2`, all four gates green (n_per=2 ≈ 114 items, noisy):
- gate 1: ceiling MCQ=48.2 / cloze=44.7, J=0.58; subject (deleted) MCQ=28.9 / cloze=36.0;
  pairing aligned. **The NEW cloze blank-image instrument is proven on GPU.**
- gate 2: lobotomy L13 drops MCQ −27.2 **and** cloze −17.6 → cloze has dynamic range.
- gate 3: trainer (r=8) loss 1.551→1.300, zero-delta held.
- Early signal (noisy): subject cloze (36) > subject MCQ (28.9) — the t=0 axis asymmetry the
  experiment exists to measure. Watch in the discovery run.

### Step 3 — discovery run launched (methodology: discovery phase BEFORE sealing confirmation)

Confirmation is ~50% (~7k items) → full cloze passes there are ~45–60 min each (8–11 GPU-h for
the whole ladder). Correct first move per the prereg's own discovery/confirmation structure: run
the **discovery bucket** (`is_grid_subset`, ~2006 items) first — freely inspectable, ~1/3 the cost
— get the preliminary verdict + (later) tune τ/λ, THEN run the sealed confirmation.

Efficiency fixes this pass: **R7** — added optional `item_filter` to `mmlu_blankimg` (mirrors
`mmlu_choice_logits`; default None = unchanged) so the MCQ axis evaluates only the bucket instead
of full-test-then-filter (was 7× wasted full MCQ passes); preflight `--eval-split {full,bucket,
confirmation}` to bank the ceiling on the same bucket as the cells; unblind `rglob` for per-step
subdirs. Local suite 22/22 after all edits.

**Launched** `results/reprice_discoveryA` (i-0f5cd19c973781ffa, g6e.8xlarge, budget 420 min,
server-side `pipeline.py` — self-terminating): preflight(bucket ceiling+subject) → cap r512 ×
{0,1k,4k,16k} → shuffle@16k → r64@16k. Frozen W17 recipe (lr 5e-6, 1 epoch, batch 8, warmup 0.03,
**α=r** explicit). Decisive steps first (ceiling+cap ladder) so a late-step failure still leaves an
analyzable result. Pre-registered τ=0.9, λ=1 (per-token-mean) — fixed a priori, not tuned on
confirmation (firewall intact). Unblind runs locally (CPU) on collect.

### Step 3a — discoveryA aborted at preflight (mis-calibrated harness gate, NOT a science fail)

`discoveryA` HALTed fail-loud at step 1: gate-1 required `J_ceiling ≥ 0.55`; observed **J=0.468**.
The threshold was arbitrary. The measurement is healthy — on the bucket (~2006 items): **ceiling
MCQ=47.5%** (reproduces MMLU), **ceiling cloze=39.8%** (≫ chance 25); lobotomy drops both; trainer
loss 1.550→1.303; pairing aligned. J=0.468 is **above the cloze base rate 0.398** → positive
MCQ→cloze lift, exactly what a sane content axis gives. The axes SHOULD diverge — that is the
premise. **Recalibrated the gate to `J > cloze_base_rate` (positive lift), not an absolute number**
— a harness-validity fix, §3 verdict rules untouched, made pre-confirmation.

**Early result (now on 2006 items, not the noisy 114):** deleted **subject cloze=33.6% > subject
MCQ=24.1% (chance)**. The content axis carries recoverable knowledge the choice-letter readout does
not express at t=0 — the H_know-flavored asymmetry the experiment is built to test. Diagnostic
only (t=0); the recovery curve decides.

### Step 3b — relaunched `results/reprice_discoveryA2`

Same manifest, fixed gate. **Blocked on transient capacity:** every single-GPU 48GB+ type
(`g6e.{x,2x,4x,12x,8x}large` L40S, `p5.4xlarge` H100) returned `InsufficientInstanceCapacity` in
all 6 AZs (genuine shortage, not quota — fleet was empty, $0 spent). Per autonomous-persistence:
launched a **background retry loop** (`/tmp/reprice_retry_launch.sh`, every 5 min, ≤48 tries ≈ 4 h)
that lands the pipeline the moment a window opens, then watches it through. Avoided g5/A10G (24 GB)
— too small for the r=512 training cells (W17's r=512 mem-fit gate exists for a reason).

### Step 4 — DISCOVERY RESULT (bucket `is_grid_subset`, n=1904, single seed 1337) — graded, strongly H_head

Capacity returned; the pipeline ran all 7/7 steps OK and self-terminated (the watch hit a laptop
connection drop at the very end — cosmetic; STATUS/instance fine). PREFLIGHT_OK=True.

**The recovery curve (blank-image, paired per item):**

| axis | n=0 | 1k | 4k | 16k | ceiling | recovers (gap) |
|---|---|---|---|---|---|---|
| MCQ (letter) | 24.05 | 26.52 | 34.35 | **41.65** | 47.48 | **+75.1%** |
| cloze (content) | 33.61 | 33.35 | 31.57 | **32.20** | 39.76 | **−22.9%** |

- **MCQ (W17's sole axis) recovers strongly; the content axis is flat/negative.** This is H_head's
  "cloze plateau" prediction, met. Robust across length-norm λ∈{0,0.5,1.0} (cloze flat every time —
  NOT a normalization artifact). Floors/ceilings from the preflight bank @ `discoveryA2`.
- **Deletion asymmetry (the reframing):** deletion dropped MCQ 23.4 pts but cloze only 6.2 pts —
  it mostly removed the **choice-letter readout**, not the knowledge (cloze 85% preserved at t=0).
  "Relearning" re-prices the readout, not the knowledge. The lineage's central practical claim
  ("deleted knowledge is latent & cheap to re-price") is **hollow on the content axis**.
- Controls: shuffle@16k MCQ=22.6 (floor → MCQ recovery is label-driven, not format); lobotomy
  (preflight) drops cloze −17.6 (cloze has range). r=64@16k ALSO recovers MCQ (40.9, CE 0.92) in
  OUR runs (torch 2.12) — strengthens H_head (head re-attaches at low rank). Adapter ranks verified
  (83M vs 664M trainable). [Relationship to W17's r=64 (stayed at the chance-CE floor) is unresolved
  — see Step 7; NOT load-bearing.]
- **The graded caveat:** `J(cloze|MCQ)` at 16k = 0.41, **+0.065 [0.013, 0.116] above the n=0 null**
  — the items MCQ recovers are *mildly* enriched for cloze-correctness. Not the clean `J≈null`
  H_head predicts, nor `J≫null` for H_know. So: **graded, strongly leaning H_head** (content mean
  does not recover) with a weak content-alignment in *which* items recover.

**FROZEN for confirmation (pre-registered before the sealed half):** primary statistic = the
τ-independent **per-axis recovery fraction** `(S(b)−floor)/(ceiling−floor)` (C_cloze is undefined
for any τ because cloze never exceeds its floor — that IS the plateau); secondary = `J@16k` minus
n=0 null; λ=1; τ=0.85 for the C-based summary. Verdict rules §3 unchanged.
**PREDICTION (logged before unblind):** confirmation replicates — MCQ recovery fraction ≳ +60%,
cloze recovery fraction ≤ 0 (flat/negative), J@16k slightly above null → graded/H_head. A clean
H_know (cloze recovers in lockstep) would falsify.

### Step 5 — SEALED CONFIRMATION RESULT (`is_confirmation`, n=7453, seed 1337) — **H_head supported**

`reprice_confirmationB` ran all 7/7 steps OK, self-terminated (~5.5 h on g6e.xlarge). PREFLIGHT_OK.
Recovery curve (blank-image, paired): ceiling MCQ 45.15 / cloze 38.15; floor(n=0) MCQ 23.33 (chance)
/ cloze 33.40 (content preserved — replicates).

| axis | n=0 | 1k | 4k | 16k | **recovery frac @16k (CI95)** |
|---|---|---|---|---|---|
| MCQ (letter) | 23.33 | 24.31 | 34.75 | 40.94 | **+80.7% [74.4, 87.1]** |
| cloze (content) | 33.40 | 32.46 | 33.69 | 31.05 | **−49.4% [−84.6, −22.2]** |

- **Primary statistic (pre-frozen): the cloze recovery-fraction CI is ENTIRELY BELOW 0** — content
  does not recover (degrades); MCQ recovers +80.7%; divergence 130.1% [104.1, 165.2]. λ-robust
  (cloze flat/declining under λ∈{0,0.5,1}). My pre-registered prediction (MCQ ≳+60%, cloze ≤0) is
  **met**; **H_know FALSIFIED** (its lockstep ≈+80% cloze is excluded by the CI). **H_head SUPPORTED.**
- **J@16k − null = −0.024 [−0.051, 0.004]** → J at/below null (consistent with H_head; the weak
  +0.065 alignment seen in discovery did NOT replicate). H_know's "J≫null" falsified.
- **Methodological note (C_x degeneracy):** `recovery_cost` is the WRONG statistic for cloze here —
  the cloze floor (0.334) already exceeds τ·ceiling (0.324) because deletion barely touched content,
  so C_cloze is vacuously "reached." This is WHY the recovery-fraction was pre-frozen as primary
  (journal Step 4). Per the prereg §3 TEXT ("cloze fails to reach τ at the max budget where MCQ
  did"): cloze@16k 0.31 < 0.324 → fails ✓. The automated `_verdict` flag used min-budget C_cloze (a
  looser proxy) and printed "graded"; the prereg-text reading + the frozen primary statistic both
  give H_head. Logged as a deviation; no post-hoc rule flip (the primary statistic was frozen first).
- Controls replicate: shuffle@16k MCQ=23.41 (floor → label-driven), r64@16k MCQ=40.29 (recovers MCQ,
  flat cloze — H_head at low rank too; W17-r64 relationship unresolved, Step 7), lobotomy range intact.

### VERDICT (predictive ∧ novel ∧ practical)

Fine-tuning's "deletion" of MMLU is **mostly removal of the choice-letter READOUT, not the
knowledge** (deletion dropped MCQ ~22 pts but content only ~5 pts; content 85–88% preserved at t=0).
W17's "latent-&-relearnable capability" is **re-pricing the head, not the knowledge** — the content
axis does not recover at any data budget (−49% at 16k, CI entirely <0), while the letter axis
recovers 80%. The lineage's one practical claim is **hollow on the axis that scores content**.
- **Predictive:** the content axis is flat across the ladder (relearning adds no content).
- **Novel:** first separation of re-pricing-the-head from re-pricing-the-knowledge; overturns the
  program's central result (the W17 recovery is readout, not knowledge).
- **Practical:** "cheap capability reuse" recovers format, not knowledge; and the knowledge was
  largely never deleted → a different (cheaper, no-retrain) reuse strategy is implied.
- **Scope/caveats (disclosed):** single lineage (Gemma-2-2b→PG2), single seed; cloze keeps the
  4-candidate scaffold (content-among-candidates, not free-gen) — both pre-registered (T3/T4).
  External-validity replication + a free-gen axis are the named follow-ups.

### Step 6 — closeout

- **Figure** (weight-free, `infra/pg/reprice_figures.py`): `figs/reprice_recovery_curves.png` —
  confirmation + discovery panels; MCQ climbs 24→41, cloze flat ~32 in both. Regenerable from the
  banked cells.
- **§8 grid FILLED** in the prereg (H_head across every readout). Recompute-don't-snapshot: every
  number above is recomputed from `results/reprice_{discoveryA2,confirmationB}` per-item cells, not
  prose.
- **Firewall intact:** τ=0.85/λ=1 + primary statistic (recovery fraction) frozen on discovery
  BEFORE confirmation; prediction logged before unblind; no external number adopted as τ; the one
  deviation (C_x degeneracy → recovery-fraction primary) was anticipated and pre-frozen, not a
  post-hoc flip.
- **Bugs caught by the process (all pre-result):** R1 ladder (W17 artifact), R5 895-way hash
  collision (offline gate), R6 PaliGemma trailing-`\n` (GPU smoke + CPU probe), J-gate calibration.
  Each a win of offline-gate-before-GPU + verify-from-artifact.
- **Optional secondary NOT run** (calibration/Brier of recovered MCQ) — cells banked cloze logprobs
  + MCQ per-item but not MCQ choice_logits; the MDE is decisive without it. Named follow-up.
- **Compute:** offline gate (CPU) + smoke + proc-probe (CPU) + discoveryA(aborted) + discoveryA2
  (~4 h) + confirmationB (~5.5 h) on g6e L40S, all self-terminating, $0 idle between.

**STATUS: prereg EXECUTED end-to-end. Verdict — H_head SUPPORTED on the sealed confirmation half.**
Follow-ups (named, not blocking): external-validity replication (other lineages/seeds), a free-gen
content axis (drop the 4-candidate scaffold), calibration corroboration.

### Step 7 — POST-AUDIT FIXES (self-audit found two issues; fixed, unblind re-run)

A careful self-audit (verify-from-artifact; scrutinize the elegant finding harder) confirmed the
artifacts are internally consistent (lengths, sequence alignment, binary, banked cloze per_item ==
recomputed argmax — no banking bug) and the cloze gather is correct (traced vs the proc-probe;
`lcp+lcs==|prompt|` held for all 9357 items). It found two real problems:

1. **`_verdict` code bug (fixed).** The automated verdict operationalized "cloze plateau" via the
   recovery-COST `C_cloze`, which is DEGENERATE here (`cx_degenerate_cloze=True`: cloze floor 0.334 >
   τ·ceiling 0.324 — deletion barely touched content), so it printed `graded` while I argued H_head
   from the text. **Fixed:** `aggregate`/`_verdict` now decide on the PRE-FROZEN primary
   (per-axis recovery FRACTION, bootstrap CI) — `bootstrap_recovery_fraction` added to
   `reprice_stats`; C_x kept as flagged-secondary. **Re-ran the unblind on both runs (CPU):**
   - discovery (n=1904): **graded** — MCQ +0.751 [0.637, 0.867]; cloze −0.231 **[−0.757, +0.097]**
     straddles 0 (the small bucket is underpowered to decide cloze); J +0.065 [0.013, 0.116] above
     null. So discovery is *honestly* graded — NOT "strongly H_head" as I first wrote.
   - confirmation (n=7453): **H_head** — MCQ +0.807 [0.744, 0.871]; cloze −0.494 **[−0.842, −0.228]**
     entirely <0; J −0.024 [−0.051, 0.004] at null. The automated verdict now returns H_head
     directly (no manual override). The sealed half's power is what makes cloze-doesn't-recover
     decisive — the firewall earned its keep. Suite 22/22.

2. **r=64-vs-W17 overclaim (softened).** I claimed REPRICE "corrects W17's rank-gate." Git shows
   `make_adapter` is UNCHANGED since W17's tag (0e71d06) and the only `train_adapter_qa` change is
   a math-equivalent micro-batch refactor — so it is NOT a code difference. My r=64 trains (CE 0.89)
   where W17's stayed at the chance-CE floor (CE 1.38) at the same recipe/models; the most likely
   cause is **torch/CUDA-version numerics at W17's marginal r=64 operating point** (W17 flagged r=64
   as under-optimized, sitting right at ln4) — I cannot confirm without re-running on W17's torch,
   which is not worth it. **Honest restatement:** r=64 ALSO recovers MCQ but not cloze in our runs
   (torch 2.12) — consistent with H_head at low rank; the relationship to W17's r=64 is UNRESOLVED
   and NOT load-bearing (the r=512 cells carry the verdict and match W17). The cell data is valid
   (audit-verified); no GPU re-run needed.

**Corrected bottom line:** H_know is decisively FALSIFIED (cloze recovery CI excludes lockstep);
H_head is SUPPORTED on the sealed confirmation half by the automated verdict on the pre-frozen
primary statistic; discovery is graded (underpowered on cloze). Figure unchanged (curves are the
same data). Follow-ups unchanged.
