# RELAW — live research journal

Lab-notebook for the re-learnability-law study (prereg `2026-06-27_relearnability_law_prereg.md`).
Format per entry: `date · what changed · why · what's now open`. Predictions are logged BEFORE any
unblind (anti-HARKing). Append at every milestone; never backfill in batch.

---

### 2026-06-27 · worktree + spec restore · why · open

- Created worktree `../ntm-frozen-gemma-relaw`, branch `science/relearnability-law`, **branched from
  `science/latent-mechanism`** (NOT main) because RELAW reuses the LATMECH code substrate
  (`infra/pg/latmech.py`, `infra/aws_pg/jobs/latmech_*.py`) which is not yet merged to main.
- **Incident (reported in full, per CLAUDE.md "a caught error is a win"):** while moving the prereg
  into the new worktree, a `cp` with a bad relative path silently failed and the following `rm`
  (correct absolute path) deleted the only (untracked, never-committed) copy of the prereg. Recovered
  byte-for-byte from the in-session Read (512 lines) and **committed it immediately** (`4bb9705`) so an
  untracked-file accident can never lose it again. Lesson folded: commit the draft prereg before any
  file moves.
- Open: implement → validate → freeze → execute.

### 2026-06-27 · implementation (all NEW code written) · why · open

NEW code (per §13 ledger), all `py_compile`-clean:
- `infra/pg/relaw.py` — pure science core: `principal_survival` / `pooled_principal_survival` (the
  read R_prin, built on raw `w15_carrier.svd_fp64` + `savb.subspace_overlap`; deliberately NOT
  `savb.topk_right_basis`, which mean-centres — correct for activation rows, wrong for weight
  matrices); `overlap_at_rank` (cached-SVD hot-loop primitive); `topk_subspace` + `project_grad` +
  `insulated_update` (Arm-3 gradient surgery); law predicates `select_predictor_r` / `loo_sign_stable`
  / `bh_fdr` / `law_verdict` / `planted_g`; `n_decoder_layers` (firewall).
- `infra/pg/tests/test_relaw.py` — 24 weight-free tests (predictor identities, projector algebra,
  law-fit lockstep, firewall).
- Jobs: `relaw_reads` (SAV R_prin), `relaw_lawfit` (the MDE analytic core), `relaw_drytest`,
  `relaw_offline`, `relaw_insulate_cell` (+`_unblind`), `relaw_figures`.

**Design decisions made during implementation (logged for the record):**
1. **R_prin subspace = block (top-r LEFT ∧ RIGHT)**, mean of left+right `subspace_overlap`. Arm-3's
   `project_grad` protects EXACTLY this block (`U_r Uᵀ g V_r Vᵀ`), so the causal lever is the direct
   complement of the predictor. The orthogonal split `‖into‖²+‖off‖²=‖g‖²` is the dry-run identity.
2. **SAV base = `ENTITIES["L0_g1"]` (gemma-2b LM)** — the SAME base SAV-B used for the banked
   `overlap`/`l2_base`, so R_prin / R_dist / R_ovl all sit on one footing (the gemma-2b ancestor; the
   common chain root). Documented convention, not a confound.
3. **Arm-3 anti-null is MAGNITUDE-MATCHED** to the insulated (`off`) step (`into` scaled to ‖off‖).
   Without this, a small-r `into` makes near-zero updates and would trivially "preserve" re-entry,
   breaking the `insulated>anti` test (T6). The matched anti slams the SAME step-size INTO the
   subspace — the clean adversarial denominator.
4. **MDE reads off the banked SAV-C pool** (`savc_metrics.json`, on disk): G=`S_16k`, R_ovl=`overlap`,
   R_dist≈`l2_base` are already measured; only R_prin is NEW (SVD the FT decoders vs the shared
   base, SVD'd once, truncated to top-r_max, reused across all units + all r). The MDE is therefore
   CPU/SVD over an already-measured family — the cheapest decisive observation, as designed.
5. **Held-out OOS lift** operationalised as the single-held-out-member squared-error reduction from
   adding the read to the R_dist baseline (one point ⇒ R² ill-defined). Reported alongside the LOO +
   perm-p, which carry the main weight (the held-out is a noisy secondary gate; flagged, T1).

### 2026-06-27 · validation in progress · why · open

- Local `py_compile`: all 9 new files clean.
- Routed to remote `pg` CPU (`r7i.2xlarge`, `--no-weights`; NEVER run torch/models locally):
  - `relaw_drytest` (weight-free logic gate, §9.1) — launched.
  - `relaw_offline` (reproduce SAV-C banked within-family ΔLOO-R² from the real pool — the
    "recompute a known number" gate for the law-fit wiring R_prin rides on, §9.2) — launched.
  - `latmech_offline` (MMLU data wiring for Arm-1/3) — queued behind the r7i vCPU quota; launch after
    the first two drain.
- Open: confirm 3 gates green → re-verify §13 ledger at freeze → freeze `relaw-prereg`.

**Pre-unblind predictions (logged NOW, before any contrast — §11):** ~50% H-prin + predictor-exists +
insulation-works; ~25% predictor-only; ~20% between-regime-only/deflationary (SAV-C coarseness);
~5% H-spec. The bar (predictive∧novel∧practical) is asserted only if MDE-predicts ∧ Arm-1-fixes-mechanism
∧ Arm-3-insulation-works all land.

### 2026-06-27 · CRITIC catch (pre-freeze): R_prin base = PG1, not gemma-2b · why · open

Adversarial self-critic before freeze caught a material implementation error: `relaw_reads` initially
used **gemma-2b (L0_g1)** as the R_prin base. But the SAV units are fine-tunes **of PG1**
(`paligemma-3b-pt-224`), and gemma-2b→ft survival is dominated by the huge PaliGemma-pretraining hop
(identical across all FTs) ⇒ **near-zero within-family variance** — it would be a between-regime
separator by construction, defeating the entire point (beat SAV-C's between-regime-only verdict).
Corrected to **base = PG1** (spec §2.1): `principal_survival(PG1→ft)` isolates the task fine-tune's
effect on PG1's principal substrate → within-family dynamic range. R_dist recomputed PG1→ft (same base,
fair partial); R_ovl stays the banked SAV-B gemma-2b activation gauge (the cross-instrument comparator).
Base + every FT extracted by ONE loader (`extract_ft_decoder` → `_bare_decoder`) → one key convention,
firewall 18L. **This is why the critic-before-freeze step exists.**

### 2026-06-27 · validation GREEN + FREEZE · why · open

Three gates on remote `pg` CPU (`r7i.2xlarge`, `--no-weights`; nothing heavy run locally):
- **Weight-free dry-run** (`relaw_drytest`): exit=0, **22 tests passed**. (Gate caught a TEST bug first:
  `full_rank_is_one` wrongly assumed an 8×6 matrix's top-6 subspaces both span — only square matrices do;
  the science was correct, the test assumption wrong. Fixed + added a non-square guard test.)
- **Offline** (`relaw_offline`): exit=0 — reproduced the banked SAV-C within-family ΔLOO-R²
  (−1.9733823604389078 vs banked −1.9733823604389062, ~1e-14) → the law-fit pipeline wiring is correct
  on real data; firewall 18/26 + pool sanity pass. (Note: within-family ΔLOO-R²(R_ovl) is strongly
  NEGATIVE — SAV-C's "no within-family resolution"; this is the bar R_prin must beat.)
- **MMLU data wiring** (`latmech_offline`): exit=0 — confirmation 7453 / grid 1904, splits
  disjoint+cover, ladder nested + train↔eval disjoint, cloze boundary 100% clean (for Arm-1/3).

**Held-out SAV member (named blind, alphabetical median of 15 FT units):**
`paligemma-3b-ft-refcoco-seg-224`. FROZEN on tag `relaw-prereg`.
- Open: execute decisive-first — preflight (reproduce LATMECH content RF≈0.01 / randspan≈0.82) → MDE
  (SAV `relaw_reads` + `relaw_lawfit`) → Arm-1 σ-gate → Arm-2/3/4 → unblind + critic + figures.

### 2026-06-27 · pre-unblind Arm-1 rule correction (content vs top-σ, not randspan) · why · open

A deeper critic pass on the Arm-1 rule (BEFORE running any added-seed contrast) found it logically
mis-specified. The frozen denominator was `randspan` (random σ-energy-matched within the top-M=64 band) —
but randspan matches σ-ENERGY over a wide band, so it typically misses the critical top-RANK directions
(LATMECH seed 1337: content RF≈0.01 ≈ **top-σ RF≈0.01**, both crater; randspan RF≈0.82 recovers). So
"content craters more than randspan" (−0.81) would have **mislabelled H-prin as H-spec**. The correct
content-specificity discriminator is **content vs top-σ** (same rank): content ≈ top-σ ⇒ H-prin; content
craters MORE ⇒ H-spec. `randspan` kept as the band-recovery control. Amended
§0/§1.4/§1.5/§2.2/§2.5/§3.2/§5/§6/§11; tag `relaw-prereg` moved to the amendment commit. No contrast was
computed between the two freezes ⇒ a clean pre-unblind logical fix, not a result-driven swap.
- Arm-1 added compute: top-σ + randspan at seeds 1338,1339 (content/deleted/floor already 3-seed in the
  LATMECH grid; top-σ/randspan at 1337 exist). Lean: H-prin (content≈top-σ), seed-stable.

### 2026-06-27 · UNBLIND: MDE = H-probe, Arm-1 = H-prin · the decisive results · open

Reads at `relaw_reads2` (base PG1, 15 FT units, all r); lawfit at `relaw_lawfit3` (held-out
`refcoco-seg`, n_perm 5000); Arm-1 at `relaw_arm1` (3 seeds). Recompute from these artifacts.

**MDE (Q2 predictive) → H-probe.** No cheap static read is a robust out-of-sample predictor of
re-learnability beyond weight-distance at the §6 bar.
- `R_prin | R_dist`: **ΔLOO-R² = −1.054, perm-p = 0.95**, held-out lift −0.005. R_prin adds NOTHING
  beyond weight-distance → effectively **H-dist**: principal-subspace survival ≈ "how big the FT was".
  The SAV near-task family is **substrate-saturated** — R_prin ∈ [0.95, 1.00] (n5c all ≈0.998), R_dist
  ∈ [0.003, 0.19]; both just track FT magnitude. within-family (overlap>0.62, n=14) ΔLOO-R² = −21.5
  (catastrophic overfit; zero within-family resolution) — the SAV-C saturation lesson, now for weights.
- `R_ovl | R_dist`: ΔLOO-R² = +0.218, perm-p = 0.022, held-out lift +0.009, FDR-pass — a real
  **between-regime** signal (the activation gauge separates n5c≈0.83 from scicap/refcoco≈0.62), BUT it
  is **not LOO-stable** ⇒ fails the robust-law bar. Replicates SAV-C "between-regime-only, coarse".
- Spearman(read, G): R_prin +0.58 [CI 0.05, 0.89], R_ovl +0.64, R_dist −0.55 (bigger FT → less
  re-learnable). r* frozen on interior = 512 (LOO-R² by r: 8:−0.63 … 512:+0.66; the apparent interior
  fit is between-regime, killed by partialling R_dist). Partials "both unique" is a red herring: R_prin
  beats the WEAKER R_ovl baseline (p=0.035) but not R_dist (p=0.95) — R_dist is the right baseline.
- Positive control PASSES (planted predictor recovers ΔLOO +0.066, p=0.022 after scaling noise to
  R_prin's saturated spread); permutation collapses the fit. So H-probe is VALID, not an instrument null.

**Arm-1 (Q1 mechanism) → H-prin (seed-stable 3/3).** `RF_content − RF_topσ` CI = **[−0.001, +0.000]**
(pooled), signs [−1,−1,−1]; per-seed RF: content {0.009, −0.015, 0.001} ≈ top-σ {0.010, −0.015, 0.001}.
**Content ablation craters re-entry NO MORE than the same-rank pure-σ removal ⇒ the scaffold is the
GENERIC top-σ principal subspace, not content-specific directions.** randspan is seed-UNSTABLE
(RF 0.82/0.14/0.71) — vindicating the pre-unblind correction: `content−randspan` = [−0.60,−0.52] would
have spuriously screamed "H-spec"; the corrected `content−topσ` gives the clean H-prin.

**Program-bar status:** the PREDICTIVE leg FAILS (H-probe). So the "cheap a-priori reuse predictor" win
is OUT. Standing contribution = (a) mechanism confirmed across seeds (H-prin: re-learnability rides the
generic top-σ principal substrate; diagnostic/novel), (b) a clean NEGATIVE (weight-principal survival is
NOT a within-family predictor; near-task FTs are substrate-saturated). Arm-3 (insulation) now decides
whether there is still a PRACTICAL lever (protect the substrate during FT → preserve re-learnability).
- Arm-3 triplet (standard/off/into @ 1337) launched; smoke confirmed the full-decoder-FT pipeline runs.

### 2026-06-27 · CRITIC-before-belief (independent adversarial audit) → corrections folded · why · open

An independent adversarial critic recomputed every headline number from the artifacts (reproduced the
banked SAV-C ΔLOO to ~1e-13) and stress-tested both verdicts. Outcomes — **a real over-claim was caught
on Arm-1; the MDE was hardened:**

**MDE (H-probe) — DEFENSIBLE + strengthened.** New decisive fact: **corr(R_prin@512, R_dist) = −0.987**
(Pearson) / −0.996 (Spearman) — R_prin is a near-perfect monotone image of R_dist, i.e. principal-subspace
survival ≡ "how big the FT was" (collinearity, not mere saturation). The verdict survives EVERY r
(swept ΔLOO-R²(R_prin|R_dist): +0.012 at r8/r16 … −1.05 at r512; **best-case perm-p ≈ 0.18, never <0.05**)
— no r flips it. The r*-selection rule is incoherent (argmax interior LOO-R² over a near-constant R_prin
picks r=512, the *worst* r on the full set) but is a process blemish only — verdict-robust. Honest framing
to carry: **"no STRONG/robust within-family cheap predictor at n=15"** (the §7 power caveat stays attached;
the planted control recovers only weakly, ΔLOO +0.066). R_ovl's between-regime signal is **one-point-driven**
(removing the held-out refcoco-seg — itself the min-overlap unit — collapses ΔLOO +0.218→−0.035, p=0.38):
report it as "fails the LOO-stable bar," NOT as "a real signal."

**Arm-1 (H-prin) — NAMED VERDICT STANDS under the frozen rule, but the CLAIM is SCOPED DOWN (over-claim
caught).** Three issues: (1) **floor effect** — RF_content ≈ RF_topσ ≈ 0 = the from-scratch FLOOR at all
seeds (bit-identical at 1338/1339). H-spec can only show if content craters *below* top-σ, but top-σ
already floors re-entry ⇒ **H-spec is UNOBSERVABLE here, not excluded.** (2) "seed-stable 3/3" overstates:
2 of 3 seeds are bit-identical floor degeneracies ⇒ **1 informative seed (1337, diff −0.0007).** (3) the
randspan→topσ rule swap was made with the seed-1337 contrast already visible (content−randspan(1337)=−0.81
→H-spec; content−topσ(1337)≈0→H-prin) — the logic is sound and pre-dates the *added* seeds, but the
"clean pre-unblind fix" framing is too generous; report as **"rule corrected after the seed-1337 contrast
was known."** ⇒ **Corrected claim: "top-σ removal is SUFFICIENT to block re-entry; content-specificity is
not NECESSARY and could not be tested at this rank (floor-limited)"** — NOT "the scaffold is generic, not
content-specific."

**Firewall INTACT** (no number crosses 18L↔26L). Caveat: Q1 (Gemma-2 mechanism) and Q2 (Gemma-1
predictivity) are on different generations/probes; the within-gen cross-check (Arm-2a Gemma-2 law-fit) was
**not run**, so the unified narrative spans the firewall **by analogy**, not a within-gen link — state this.
base=PG1-vs-gemma-2b does not flip H-probe (the alternative reproduces R_ovl's non-robust between-regime
signal). These corrections are folded into the RESULT § + §11 grid (post-critic, recompute-don't-snapshot).

### 2026-06-27 · Arm-3 (causal/practical lever) → INSULATION-NULL · why · open

Strong-consume triplet (3000 steps wikitext LM FT, lr 5e-4, full 2-D decoder, per-step gradient
projection; n=16000 relearn; `relaw-arm3str-{off,standard,into}-s1337`, RF anchored to LATMECH
deleted/floor @ s1337). **RF off=0.974, standard=0.985, into=0.988**; off−standard CI=[−0.065,+0.048],
off−into CI=[−0.070,+0.043] — **both bracket 0, point estimates slightly NEGATIVE ⇒ INSULATION-NULL**
(§6: works iff both CIs >0). The anti mode (gradients forced INTO the top-σ block, magnitude-matched) does
**not** crater re-entry (RF 0.988, the highest). Corroborated by the n=4000 calibration (into 36.75 ≈
standard 38.01, both near ceiling) and the gentle 300-step triplet (all ≈ceiling). 1 seed; 3-seed
stability not pursued — the margin is unambiguous (off<standard<into, all RF≈0.98) and the program is
already deflationary (logged scoping decision, not a verdict-changing corner).

**Mechanistic reading (the genuine insight in the deflation):** LATMECH showed *ablating* (zeroing) the
top-σ subspace craters re-entry; RELAW Arm-3 shows *perturbing* it via fine-tuning — even adversarially,
forcing the whole FT gradient INTO it — does NOT. Gradient FT perturbs but does not REMOVE the scaffold,
and the rank-512 relearn re-acquires MMLU from the perturbed substrate. **Re-learnability is robust to
gradient perturbation of the principal substrate and fragile only to its removal.** This perturbation-vs-
removal asymmetry explains BOTH why insulation cannot help (there is no FT-induced re-learnability loss to
prevent) AND why latent capability is so robustly cheap to re-learn (W16/W17 spine).

---

## RESULT (recompute from artifacts; recompute-don't-snapshot — §11 grid filled below)

**Named verdict: DIAGNOSTIC / DEFLATIONARY. The predictive∧novel∧practical program bar is NOT cleared.**
Provenance: prereg frozen `relaw-prereg` (Arm-1 rule corrected pre-unblind); reads `relaw_reads2`, law-fit
`relaw_lawfit3`, Arm-1 `relaw_arm1`, Arm-3 `relaw-arm3str-*` + `relaw_arm3_unblind`; critic-audited.

- **Q2 predictive → H-probe (robust).** No cheap static weight read predicts re-learnability G out-of-
  sample beyond the trivial weight-distance baseline at n=15. R_prin (principal-subspace survival) is a
  near-perfect monotone image of R_dist (**corr −0.987**) — it measures "how big the fine-tune was," not a
  capability-specific quantity; ΔLOO-R²(R_prin|R_dist) = −1.05 (perm-p 0.95), and **no r in {8…512} makes
  it significant** (best perm-p ≈ 0.18). The SAV near-task family is substrate-saturated (R_prin ≈ 0.99).
  The activation gauge R_ovl shows a between-regime signal (ΔLOO +0.22, p=0.022) but it is **one-point-
  driven** (collapses to −0.035, p=0.38 without the held-out refcoco-seg) and **not LOO-stable** ⇒ fails
  the robust-law bar (replicating SAV-C "between-regime-only, coarse"). Honest scope: "no STRONG within-
  family cheap predictor at n=15" (low power, pre-committed §7).
- **Q1 mechanism → top-σ SUFFICIENCY (named H-prin under the frozen brackets-0 rule; claim scoped by the
  critic).** `RF_content ≈ RF_topσ ≈ 0` (the from-scratch FLOOR) at all 3 seeds (content−topσ CI
  [−0.001,+0.000]). **Top-σ removal is SUFFICIENT to block MMLU re-entry; content-gradient selection adds
  nothing detectable beyond top-σ membership.** Because both ablations floor re-entry, H-spec (content
  craters *below* top-σ) is **UNOBSERVABLE here, not excluded** — the claim is *sufficiency*, NOT
  "generic-not-content". Evidence = 1 informative seed (1337) + 2 floor-degenerate replications; the
  randspan band-control is seed-unstable (RF 0.82/0.14/0.71) — vindicating the pre-unblind swap away from
  it (made with the seed-1337 contrast known; the added seeds were blind).
- **Q3 practical → INSULATION-NULL.** Insulating the top-σ substrate during fine-tuning does not preserve
  re-learnability past standard or anti FT (RF 0.97/0.99/0.99; CIs bracket 0). No usable lever — because
  re-entry is robust to gradient perturbation of the scaffold (only ablation removes it).

**Contribution (held to the bar honestly):** a clean NEGATIVE — principal-subspace survival ≡ FT magnitude
(not a re-learnability predictor); the cheap a-priori reuse-triage and the insulation recipe both FAIL for
the near-task SAV family. The standing positive is mechanistic, **diagnostic-grade** (does not clear
predictive∧novel∧practical): top-σ *removal* is sufficient to block re-entry, yet re-entry is *robust to
FT perturbation* of that same subspace — latent capability is fragile to ablation, robust to fine-tuning.

**Not run (honestly scoped):** Arm-2a (within-Gemma-2 real-FT law-fit cross-check) — deferred DISCOVERY;
the Q1(Gemma-2)/Q2(Gemma-1) link is by analogy across the firewall, not a within-gen number. Arm-4
(consumed regime) — verdict-level from banked SAV-C: pi0/pi05 carry the LOWEST G (0.15/0.07) AND the
LOWEST overlap (0.51/0.49), consistent with the between-regime substrate story but adding no within-family
resolution. Arm-3 seeds 1338/1339 — unambiguous 1-seed null + calibration corroboration.
