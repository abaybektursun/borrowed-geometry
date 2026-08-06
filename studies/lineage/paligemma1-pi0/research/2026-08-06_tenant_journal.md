# TENANT — research journal (live)

## 2026-08-06 — setup + governance (pre-freeze)

**FR-1 (branch base, resolved IN WRITING):** `science/tenant` branched from `science/pragnanz`
tip `5b5b3a94` (PRAGNANZ close). The spec says "from current `main`"; `main` is an ANCESTOR of
`science/pragnanz` (verified `git merge-base --is-ancestor`), and the §11 reuse ledger requires
PRAGNANZ's placement code, cores, and banks which live on that branch — branching from bare
`main` would force an immediate merge of the same content. Documented, not silent.

**Spec copies:** director `…/ntm-frozen-gemma/studies/…/2026-08-06_tenant_program_spec.md` and
executor copy sha256 both `574b1ea3538a6259…` — MATCH at setup; re-compare at freeze (HALT on
mismatch). `.pgvenv` symlinked (numpy 2.5.0 resolves).

**Priors registered NOW, before any implementation or data (spec §1.1 verbatim):**
- **H_tenant: WEAK lean only** — the anomaly is 2 seeds × 1 task with no structured controls;
  the boring outcomes (H_leverage: coordinate spikiness; H_any-structure; task-specificity)
  are written first and each would be a full win.
- **Wing X: NO favorite** among {H_adam-suppression, H_qk-cancel, H_take-revert};
  "mechanism open" is a legal terminal verdict.
- **Collateral: genuinely two-sided** (H_low vs H_high), no favorite — invcore-FUNC
  (load-bearing, +49 ppl on ablation) pulls one way; ERLANGEN's avoidance pulls the other.

**N2-power plan (the new standing clause; floors printed BEFORE freeze):** variance sources =
PRAGNANZ banked per-item endpoint arrays (`pragnanz_m5arms_*/out/*/metrics.json` endpoint
per_item, 7453 items → item-paired SE of endpoint contrasts) + the banked seed spreads (M4/M5
arm pairs). Registered effect size for H_tenant = the anomaly's +0.11 (the smaller of the two
banked seeds' in-core-vs-⊥ endpoint gaps). Every §1 kill-condition gets a printed max-power
row; any primary below 50% is redesigned before freeze — the PRAGNANZ K=32 lesson is the
reason this clause exists.

**Known data-resolution fact bound early (spec §2 X-orbit fallback):** PRAGNANZ M1 banked
STREAMING aggregates (fp64 sums + 5 per-segment fp32 sums), NOT raw per-step vectors — the
banked logs cannot support lag-autocorrelation at step resolution. The §2 pre-planned fallback
therefore fires at design time: the X-replay instrumented runs (2 optimizers × 2 seeds,
500 steps) log RAW per-step in-core components and serve X-orbit and X-paired too. No silent
downgrade; this is the spec's own branch, taken in writing before freeze.

Open pre-freeze items: coverage enumeration · consume-at-freeze recomputes (M5 anomaly cells,
core bases sha, anchor-gate re-run, q/k-paired core object binding for X-paired) · literature
gate (web + claim-level) · offline gate (4 NEW instruments, each replaying a planted known
event) · N2-power floors · freeze commit + tag.

## 2026-08-06 — offline gate GREEN (laptop mirror, numpy core)

`tenant_core.py` (numpy-only, all four NEW instruments) + `tenant_offline.py` gate: **4/4
green with planted events** — G1 leverage sampler (profile err ≤ 0.02 on a 57×-spiky target;
draw-vs-standin ≡ draw-vs-draw overlap → Haar-conditional; the PLANTED cheating sampler
(core+noise) IS flagged at +0.10 above the pairwise band); G2 confinement (confined 0 vs
planted leak > 0.05); G3 q/k product algebra (planted exact rank-1 pairing-cancel index
< 0.05 vs random > 0.5; head-sliced convention bound: both factors (head_dim, d_in));
G4 lag-autocorr (planted take-revert lag-1 < −0.9 vs iid ≈ 0). Each check carries its
FAIL_IF sentence in the artifact. Next: consume-at-freeze recomputes + N2-power floors +
literature gate → freeze.

## 2026-08-06 — N2-power floors (the new standing clause, applied pre-freeze)

From banked variance sources (PRAGNANZ m5 endpoint per-item arrays n=7453; banked arm seed
spreads; SAV three-seed ppl):
- **H_tenant per-task item-paired contrast** (S-scale SE 0.0378; denom base−floor 0.1578):
  power at the registered +0.11 effect = **0.896** (α=.05) / **0.676** (BH m=7 worst α=.0071)
  → ABOVE the 50% floor, freezes legally. Detectable-effect floor printed: effects ≤ +0.05
  have power ≤ 0.37/0.13 — wins smaller than ~0.08 are undetectable at BH-corrected α;
  disclosed as the instrument's resolution.
- **Seed-stability clause** (3 seeds, banked σ_seed ≈ 0.021–0.025): power ≈ 1.0 at +0.11.
- **Collateral ppl (seed-level, n=3): power 0.19** at the banked random-arm excursion (+5;
  σ_seed 7.87) — **BELOW 50% → may not freeze as a tested member. REDESIGN (pre-freeze,
  clause-mandated):** the F-placement collateral member becomes the ITEM-PAIRED battery
  contrast (arm vs unconstrained; same power class as the primary); scalar wikitext ppl is
  demoted to a band-check census vs the banked three-seed spread (descriptive, N1
  range-printed, no family membership). The two-sided H_low/H_high verdict adjudicates on
  the battery member. m stays 7.
- MDE power row: provisional at the SAV-scale SE; RE-PRINTED at freeze with the bound task's
  actual eval n (flagged so freeze cannot skip it).

## 2026-08-06 — pre-freeze design bindings (before any Wing-P data)

- **Literature gate PASSED (claim-level):** nearest neighbors are same-model structural inits
  (PiSSA = principal SVD of W — exactly our top-σ CONTROL arm; OLoRA QR; EVA activation-SVD;
  Spectral Adapter), task-gradient alignments (LoRA-GA, LoRA-One, Fisher-subspace-init, GoRA,
  TLoRA), and security-motivated subspace-constrained adaptation (constrain to a "valid"
  subspace against poisoning). None places adapters by the avoidance structure of a FAMILY of
  fine-tunes of the same base. Novelty sentence licensed, scoped: "placement by
  family-consensus avoidance, precomputed once per base model." Bonus disclosed: the top-σ
  arm doubles as the PiSSA-family comparator.
- **Task binding:** candidates = (ET-trainable ∩ fc-bindable) = {textvqa, vqav2, cococap,
  refcoco}; okvqa CANNOT bind (no fc distractor rule) — dropped at binding, recorded.
  Anchor gate re-runs on all four (refcoco expected-invalid: its official checkpoint is the
  segmentation FT — measured, not assumed). Primary = textvqa (richest banked support:
  core-basis provenance, M1 logs, ERLANGEN anchors); MDE task-2 = cococap; task-3 = vqav2 —
  conditional on their gates passing; a failed gate promotes the next passer, journaled.
- **Rank binding (spec §2 vs §12 disambiguated by the budget arithmetic):** primary grid =
  6 arms × 3 seeds at r = 512 global (anomaly-matched; P2 continuity); rank sweep =
  {8, 32, 128} global LoRA rank × {in-core, leverage, random} × 2 seeds, primary task only.
  H_rank-tracks-k reads advantage(in-core − controls) per rank.
- **Collateral battery (post-N2 redesign):** cross-task fc — each primary-task arm evaluated
  on the OTHER two tasks' confirmation items (item-paired, powered like the primary) vs the
  unconstrained arm; wikitext ppl demoted to band-check census. Two-sided H_low/H_high
  adjudicates on the battery member.
- **Random-arm seeds (PZ-D5 lesson):** every random/leverage draw seeded by
  f(run_seed, task, arm, matrix_index) — never a module constant.
- Preflights in flight: anchor gate (4 tasks) + P2 anomaly-cell reproduction (m5_incore +
  m5_rand, seed 1337, digit-level vs banked).
