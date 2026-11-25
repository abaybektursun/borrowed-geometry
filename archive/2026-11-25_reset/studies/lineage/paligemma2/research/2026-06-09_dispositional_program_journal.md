# Dispositional-layer program journal (W16 · W17 · W18 · SAV-π) — append-only

Parent: `2026-06-09_dispositional_program_spec.md`. This journal records program-level gates,
re-scopes, and cross-workstream decisions only; per-workstream detail lives in each
`..._<ws>_journal.md`. Created early by operator directive (spec §3.2 said "at W16 freeze";
keeping it from day one instead — more provenance, not less).

## Gate ledger

| gate | rule (from spec §0/§4–§7) | status |
|---|---|---|
| W16 → W17/SAV | `metric-induced` ⇒ re-scope downstream estimands to the continuous readout BEFORE their freeze; `H_suppression` ⇒ W14 revision becomes priority | **RESOLVED 2026-06-10: re-scope gate FIRED (metric-induced, graded); H_suppression killed — no W14 revision** |
| W17 → W18/SAV-A | relearn harness validated (positive control fits; stability control holds) | **RESOLVED 2026-06-10: positive control passed at recipe B; W18 ∥ SAV-A unblocked** |
| SAV-A → SAV-B | arm-A curves exist | **RESOLVED 2026-06-12: SAV-A sealed (H_collapsed); SAV-B ran 2026-06-12 → SUPPORTED (DISCOVERY) — grid complete, PROGRAM CLOSED** |

## Entries

### 2026-06-09 — program started; W16 engineering + preflight in flight

- Operator set the execution goal: run the whole program spec through the house pipeline.
- W16 worktree/branch/engineering up; offline dry-run gate green; smoke preflight on AWS
  (details + artifacts: `2026-06-09_w16_journal.md`).
- Sequencing per spec §0 DAG: W16 first (cheapest, re-scopes everything downstream),
  W17 next, then W18 ∥ SAV-A, SAV-B last. N5a/Q5/P3 queue untouched.
- **W17 data-provenance pre-check (spec §9 "VERIFY at freeze" item, verified early):**
  `cais/mmlu` config `all` has split `auxiliary_train` with **99,842 rows** (HF
  datasets-server API, 2026-06-09; test split 14,042 = the instrument's population —
  consistent). Max W17 ladder cell (16k distinct examples) has ample headroom; the ARC/
  OpenBookQA fallback is unlikely to be needed. Re-verify + hash-dedup at W17 freeze.
- W16 harness critic folded (1 FATAL / 5 MAJOR / 7 MINOR — see W16 journal); FATAL changed
  the null side to FLOOR. No program-level re-scope implied (forms only, not verdicts).

### 2026-06-10 — W16 FROZEN + running; shared relearn core landed; W18 candidate exists

- **W16 prereg FROZEN**: tag `w16-dispositional-audit-prereg` @ `a01a369`, 2026-06-10T02:55Z.
  Full preflight cached-number |Δ| = 0.00; wiring smoke 2/2. Real controls launching (G-quota
  drain contention twice; retry loop handles it).
- `infra/pg/relearn.py` (spec §3.1 shared surface for W17/W18/SAV-A) + 12 weight-free tests
  (114/114 repo-wide): eval-matched QA formatting + the per_item_hash recipe; hash-deduped
  NESTED ladder subsets (n1<n2 ⇒ subset(n1)⊂subset(n2), salt-keyed, RNG-free); deterministic
  label-shuffle floor; hand-rolled rank-r adapter (freeze-all then A/B-only trainable;
  B=0 init ⇒ exact zero delta at step 0; per-module seeds; rank clamped). GPU trainer loop
  stays in the per-ws jobs.
- **W18 engineered-system candidate verified to EXIST**: `cais/Zephyr_RMU` (HF API,
  sha `70c55b3bf314`, CAIS org). Mapping (RMU method, WMDP-bio forget set, base =
  zephyr-7b-beta) is cite-verify-gated at W18 freeze — existence recorded, claims NOT yet
  entered anywhere confirmatory.

### 2026-06-10 — GATE ENTRY: W16 sealed; W17 unblocked with re-scope instructions

- **W16 verdicts (frozen rules, single read, result-critic folded — 0F/2M/10m):**
  `metric-induced (graded)` (margin diff +1.70 BH-sig; AUC ns; post-critic characterization:
  dispersion-dominated, no item-level retained signal detected) AND `H_deletion stands`
  (int4 screening spike unreplicated on the sealed half). Artifacts:
  `results/w16/{metrics,controls}.json`, result v2, 4-panel figure suite. ≈2.2 GPU-h.
- **Re-scope instructions for W17/SAV (binding at their freezes):**
  1. Carry the continuous readout (`mmlu_choice_logits`) through every relearning eval —
     same forward as the accuracy read, zero extra GPU.
  2. Raw margin is dispersion-confounded (W16 post-critic finding): prefer rank-AUC as the
     continuous primary candidate; if margin is used, pair it with the letter-logit-spread
     covariate. Instantiate thresholds on each prereg's own control data, as always.
  3. The margin–AUC–Brier triplet is the displacement diagnostic for W17's retain-only arm
     (re-normalization should move dispersion/Brier without AUC; relearning must move AUC).
  4. H_deletion stands ⇒ W17's design is unchanged (n=0 column = the data-free row).
- W18's zero-gradient corner (W16 probes on the engineered system) inherits the W16 harness
  verbatim — `w16_probes` + the FLOOR-side-null discipline.
- Next action: open the W16 PR, then draft the W17 prereg (recovery surface) with the
  re-scope folded in.

### 2026-06-10 — GATE ENTRY: W17 sealed; W18 ∥ SAV-A UNBLOCKED

- **W17 verdicts (frozen rules, critic-reproduced bit-exact, 0F/5M/9m folded):**
  H_savings SUPPORTED @ 16k (cap−random ΔS +0.642, p_adj 8e-4, sealed half; with the
  recipe-conditionality scope sentence — the contrast is relearning-cost at matched
  budget/recipe, the random arm never exits the ln4 training floor); H_displacement KILLED;
  H_format KILLED; AUC secondaries sig. DISCOVERY: rank gates recovery at the frozen recipe
  (only r=512 exits the training floor); n_half ≈ 8.4–10.4k.
- **Program central finding (W14+W16+W17 composite): fine-tuning deletion = manifest
  removal + latent preservation.** Unresurrectable by prompts (W14-R) and zero-gradient
  probes (W16); cheaply relearnable with rank-512 + 16k examples while no-prior learns
  nothing at matched budget (W17).
- **Gates fired:** W17 harness validated end-to-end ⇒ **W18 (cross-regime depth audit) and
  SAV-A (lineage savings ladder) UNBLOCK**. SAV-B stays blocked on SAV-A curves.
- W18 inherits: relearn core + cell/aggregator pattern + W16 probes for the zero-gradient
  corner + `cais/Zephyr_RMU` (existence verified; cite-verify mapping gate at its freeze).
  SAV-π inherits: the ladder through the Gemma-1 swap-back shell (vlat_swapback), W17 grid
  minus rank dimension, the continuous-readout re-scope, and the recipe-search discipline
  (its own positive control, never assumed from W17).
- Realized program compute: W16 ≈ 2.2 + W17 ≈ 24.5 ≈ **26.7 GPU-h** of the §10 75–110
  envelope.

### 2026-06-11 — SAV-A FROZEN + executing; W18 prereg drafted on the verified mapping

- **SAV-A frozen**: tag `sav-a-lineage-savings-prereg` @ `61dc325` (harness critic 1F/3M/11m
  folded — the FATAL was an inverted checkpoint-name case that would have crashed every PG1
  cell; the items+seeds bootstrap now implements spec §7's contract directly). Preflight
  reproduction EXACT (40.97 vs 40.97). Controls running; 66 cells staged in
  checkpoint-grouped manifests.
- **W18 cite-verify gate cleared** (4V/1P/0R): RMU = shallow 3-layer MLP edit; relearn pool
  = held-out WMDP-deduped split (supersedes "public corpus"); RTT's ~88% recoverability is
  validated on the exact `cais/Zephyr_RMU` checkpoint (the positive-control anchor,
  direction-only); the 16-step result is Llama-only. Record:
  `2026-06-11_w18_cite_verify.md`.
- **W18 prereg v1 drafted**: own-normalized ordinal design (m=2: data axis + rank axis);
  incidental side = W17 frozen artifacts read-only (zero marginal GPU); engineered side =
  WMDP-bio instrument clone + the W16 probe corner; harness-indicted HALT branch wired to
  the RTT direction.
- Program §1 grid: H_zero-real KILLED (graded/dispersion); H_deletion STANDS; H_savings
  SUPPORTED; H_displacement KILLED; remaining open: H_deeper-than-engineered (W18),
  H_conserved/consumed/collapsed (SAV-A, in flight), H_repr-predicts-latent (SAV-B,
  blocked on SAV-A).

### 2026-06-12 — GATE ENTRY: SAV-A sealed (the program headline); SAV-B unblocked

- **SAV-A verdict (frozen rules, critic-reproduced bit-for-bit, 0F/4M/8m folded):**
  **H_collapsed (consumed-to-floor qualifier)** — savings(PG1) +0.399 [0.293, 0.507]
  p_adj 0.002; savings(π0) +0.047 ns; savings(π0.5) +0.009 ns; drops PG1−π0 +0.352 and
  PG1−π0.5 +0.390 sig; π0−π0.5 ns. Scope: 16k-budget radius, frozen recipe E. Decisive
  corroboration: π0 TRAINS like the random decoder (CE rises 1.01→1.23, never fits) while
  PG1 fits to 0.11 under identical conditions. PR #72.
- **The program's central narrative is now complete on the latent axis:** one multimodal
  hop CONSERVES latent capability (W17 Gemma-2: +0.64 @16k; SAV-A Gemma-1: +0.40 AUC,
  n_half ≈ 2.4–2.9k); the ROBOT-POLICY hop CONSUMES it to the no-prior floor (π0/π0.5) —
  manifest deletion (VLAT) and latent consumption coincide at hop 2, whereas hop 1 deletes
  manifestly but preserves latently. Deployment-reuse implication: VLM backbones are
  recyclable substrates; action-expert co-trained backbones are not (at this radius).
- **SAV-B UNBLOCKED** (arm-A curves exist; maximal dynamic range 0.40 → 0.05 across one
  hop; the π0 rank-AUC whisper is its secondary target). W18 remains the last confirmatory
  grid row (prereg v1 + instruments ready).
- §1 grid status: H_zero-real KILLED · H_deletion STANDS · H_savings SUPPORTED ·
  H_displacement KILLED · H_conserved/consumed/collapsed → **COLLAPSED (consumed-to-floor)**
  · open: H_deeper-than-engineered (W18) · H_repr-predicts-latent (SAV-B, discovery).
- Cumulative compute ≈ 67 of 75–110 GPU-h.

### 2026-06-12 — GATE ENTRY: W18 sealed — THE CONFIRMATORY §1 GRID IS COMPLETE

- **W18 verdict (frozen rules, critic-reproduced bit-identically, 0F/3M/7m folded):**
  **H_deeper-than-engineered SUPPORTED** — Zephyr_RMU restores WMDP-cyber to S 0.932
  [0.739, 1.181] with 375 held-out-domain examples at r=512 (p 5e-4) and 1.140 at r=64;
  even r=8 crosses on its best seeds (descriptive, fragile). Probe corner NOT promoted —
  detection-limited (n=747, denom 0.060; ~18× below W16's sensitivity), so zero-gradient
  symmetry is suggestive only; **the depth contrast is demonstrated on the gradient
  axis**. W14's no-cheap-repair UNREVISED. Scope: data-kinship asymmetry threat row
  (engineered S measured on forget-domain-adjacent curated facts). PR #73; ≈4.4 GPU-h.
- **§1 grid, confirmatory rows — ALL VERDICTED:**
  H_zero-real **KILLED** (W16, dispersion-graded) · H_deletion **STANDS** (W16) ·
  H_savings **SUPPORTED** (W17, +0.64 @16k) · H_displacement **KILLED** (W17) ·
  three-way → **H_collapsed (consumed-to-floor)** (SAV-A) ·
  H_deeper-than-engineered **SUPPORTED** (W18).
- **The program's synthesis (one paragraph, for the eventual write-up):** fine-tuning
  "deletion" is manifest-capability removal with latent-capability preservation — until
  the action-expert hop, which consumes it. The latent layer is invisible to prompts and
  zero-gradient probes on BOTH regimes; it is read out only by gradient relearnability at
  matched budget. Engineered unlearning (RMU) is gradient-shallow (rank-64, 375 examples);
  incidental multimodal forgetting is gradient-deep (rank-512, ~10⁴); robot-policy
  co-training is gradient-terminal (no-prior training dynamics). Substrate reuse economics
  follow directly: VLM backbones are recyclable; action-co-trained backbones are not, at
  the measured radius.
- Remaining: **SAV-B** (H_repr-predicts-latent, pre-committed DISCOVERY) → then the §11
  definition-of-done closeout. Cumulative ≈ 72 of 75–110 GPU-h.

### 2026-06-12 — SAV-B opened (the last §1 grid row)

H_repr-predicts-latent, pre-committed DISCOVERY. 13 units = chain (SAV-A frozen
confirmation outcomes) + 10 stratified N5C ft-task checkpoints; predictors = L2/LMC
baselines vs layer-9 subspace overlap (+ cached a64/rhoL descriptive); frozen rule
ΔLOO-R² > 0 ∧ perm p < 0.10 on S(16k). Freeze `sav-b-pred-prereg` @ 2aa27a3 (sav
worktree). Two g6e pipelines in flight (~25 GPU-h; program will land ≈ 97 of 75–110).
Then: §11 closeout.

### 2026-06-12 — SAV-B SEALED → §11 DEFINITION OF DONE MET: the §1 grid is fully verdicted

SAV-B unblind (frozen rule): **H_repr-predicts-latent SUPPORTED (DISCOVERY, scope cut
to between-regime)** — ΔLOO-R²(+overlap over L2+LMC) = +0.808, perm p = 0.012 on
S(16k); secondary agrees. Critic fold pre-belief: all gain in the 3 low-overlap units
(π0, π0.5, refcoco-seg); within-family resolution not demonstrated; L2 saturates
within one generation (340.0–341.2 across 11 Gemma-1 one-step units) while overlap
orders the three regimes with zero inversions. 12.8 GPU-h. PR #72 (with SAV-A).

**The §1 falsification grid — final state:**

| hypothesis | verdict | where |
|---|---|---|
| H_zero-real | **KILLED** — metric-induced (graded, dispersion-dominated) | W16 (PR #69) |
| H_deletion (W14) | **STANDS** — no probe condition restores | W16 (PR #69) |
| H_savings | **SUPPORTED** — +0.642 @ 16k vs random-decoder ladder | W17 (PR #71) |
| H_displacement | **KILLED** — retain-only ≈ shuffled floor | W17 (PR #71) |
| H_deeper-than-engineered | **SUPPORTED** — RMU restores @ n=375/r=64; incidental n_half > 1k, r ≥ 512 | W18 (PR #73) |
| H_conserved/consumed/collapsed | **COLLAPSED (consumed-to-floor)** — PG1 +0.399 sig; π0/π0.5 ns | SAV-A (PR #72) |
| H_repr-predicts-latent | **SUPPORTED (DISCOVERY, between-regime)** — ΔLOO-R² +0.808 p .012 | SAV-B (PR #72) |

**Program synthesis (one paragraph, unchanged from the W18 entry + SAV-B's addendum):**
fine-tuning "deletion" of text capability is manifest removal with latent preservation —
behaviorally complete (W16: no suppression term), gradient-readable only (W17: savings
without displacement), deeper than engineered unlearning on the gradient axis (W18),
terminal after robot-policy co-training (SAV-A: consumed at hop 2 within a 16k-example
radius), and the latent/consumed boundary is READABLE CHEAPLY from representation
overlap (SAV-B, DISCOVERY: one forward pass tracks what 4 GPU-h gradient probes
measure, between regimes if not within them).

Compute realized ≈ 85 GPU-h of the 75–110 envelope. §11 boxes: every workstream ran
frozen-prereg → critic → controls → unblind-once → result + critic fold → figures →
journals → PR; grid filled whichever way it landed (2 KILLED, 1 STANDS, 3 SUPPORTED,
1 COLLAPSED). **PROGRAM CLOSED.**

---

### 2026-06-13 — POST-CLOSE ADDENDUM: two operator-requested sharpeners (claim-protection)

The program is closed; these are post-program sharpeners run on the frozen instruments
to pressure-test two claims (not new grid rows). Both CORRECTED a prior reading — see
`2026-06-13_sharpen_result.md` (tag `sharpen-prereg`@4a56e28, +26 GPU-h):

- **Rank gate — W17 DISCOVERY claim OVERTURNED.** "Incidental recovery appeared at no
  rank below 512" was a sparse-bracket artifact: r128 (S=0.627) and r256 (0.618) both
  recover (BH-sig, confirmation half), flat to r512. **The storage constant is ~128**,
  bracket (64,128]. W17's confirmation-grade H_savings verdict is untouched (it used
  r512); only the discovery-grade rank-floor sentence changes.
- **π0 asymptote — SAV-A headline RE-SCOPED.** At 64k, π0 S=0.360 is +0.238 above the
  random floor (paired, BH-sig) and rising; train-CE crosses 1.229→0.913 (capability-
  present). **"Consumed-to-floor" holds at the frozen 16k radius but the asymptote is
  not floor** — the substrate is re-priced ~55× (n_half ≈ 160k descriptive; >64k
  confirmation), not destroyed. Deployment consequence: robot co-training makes text
  recovery expensive, not impossible.

Net: the synthesis paragraph stands, with two sharpened constants — recovery channel
rank ≈ 10², and robot-policy re-pricing ≈ 1–2 orders of magnitude (finite). **PROGRAM
REMAINS CLOSED;** these refine, they do not reopen.
