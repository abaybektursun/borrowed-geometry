# QUORUM — execution journal

> **Instrument note (added 2026-09-03, applies to every blank-image MMLU number below).** The blank-image
> letter readout scores an off-format token surface in the VLM shell: the PaliGemma processor appends a
> newline after `Answer:`, so the model answers with the no-space letter while the readout asks for the
> space-prefixed one. Re-measured on both surfaces on the same items, the accuracies are identical (the
> four-way ranking is surface-invariant) and the pipeline reproduces the banked per-item vectors exactly,
> so **no number here changes and nothing here is retracted**. One caveat does apply to interpretation:
> the blank-image shell itself costs the healthy model about 0.16 MMLU accuracy against a text-only
> forward (0.579 → 0.421), so a shell baseline is not the model's unconstrained ability. Full account:
> `studies/lineage/2026-09-03_INSTRUMENT_INCIDENT.md`; statuses: `studies/lineage/CLAIMS_LEDGER.md`.

Living lab journal for the QUORUM pre-registration (`2026-07-17_quorum_spec.md`). Append at every
milestone; never batch. Predictions logged **before** any unblind (§11). Truth-is-the-win register
(`feedback_truth_is_the_win`): a VOID / H_redundant lands in the same plain prose as a win.

Base: `science/cleave` @ 1ce31ac (CLEAVE closeout). Worktree `../ntm-frozen-gemma-quorum`, branch
`science/quorum`. QUORUM branches off CLEAVE — every reused surface (the PROTECT swap-shell,
`mechanism_census`, `off_bases`, `retention`/`paired_boot`, the certified banks) lives there — and
reaches back to CARRY for the capability bank.

---

## Entry 1 — 2026-07-17 · dependencies verified, four pre-freeze amendments

### The question

CLEAVE R5 found one capability whose learned solution survived deleting the 679-dim subspace holding
54% of its gradient — *gradient concentration ≠ solution concentration* for that one capability.
QUORUM measures the **necessary-rank n\*** — the smallest removal rank at which an installed capability
breaks — across a **bank** of capabilities, to decide whether that redundancy is a **law** (universal),
**capability-dependent** (bimodal), or absent (compact storage). Primary readout: the necessary-rank
gap `Δn\*(c) = n\*_random(c) − n\*_energy(c)`, energy basis (R1-exempt), random control.

### Reused surfaces — verified against the science/cleave tree at authoring

- **The swap-shell** (`_cleave_shared.lm_bundle`/`decoder_sd`/`make_installer`/`assert_grid` +
  `comwrite_surgery.build_decoder`): install a projected update into the frozen PG1 LM. QUORUM's rank
  sweep is `build_decoder("residual", base, ft, bases=off_bases(banks, policy, r))` at each r — the
  **exact** CLEAVE PROTECT install, swept over rank instead of α. ✓
- **`cleave_core.off_bases` / `mechanism_census` / `retention` / `paired_boot` / `certified_layers` /
  `off_bases_restricted`** — bases, Arm-0 census, retention ratio, paired CI, Q layer-restriction. ✓
- **The readout** = the capability's own multimodal task-gain, via `inherit_pg1.eval_pg1(model, proc,
  task, rows, device)` + `carry_core.paired_gain(cell_per_item, base_per_item)` (paired-item SE), with
  the task objects from `projector_ablation.build_tasks()` = {textvqa, coco_captions, refcoco, vqav2}.
  NOT CLEAVE's `mmlu_blankimg` — see A-QUORUM-3. ✓
- **The capability bank** = CARRY's roster of 24 official `google/paligemma-3b-ft-*-224` checkpoints
  (`comwrite_a_anatomy2/metrics.json`: `roster` + `shas`, base_sha `35e4f46…`), loaded via
  `PaliGemmaForConditionalGeneration.from_pretrained(repo, revision=sha)` and diffed against base —
  the CARRY `ft_decoder_sd` pattern. ✓
- **The bases** = CLEAVE's `cleave_banks2` (sha `66d5be56…`, all 18 layers): certified Σₓ eigenbasis
  (energy, reproducible) + Q eigenbasis (secondary, R1-caveated). No re-banking — see A-QUORUM-2. ✓

### The capability bank is STRONG — the CLEAVE-R3 pre-mortem fix, verified

`results/carry_c_assign` gives every donor's assigned task and swap-shell gain. **18 of 24 donors have
measurable positive gain** (`range_ok=True`): textvqa +0.646, cococap +0.765, coco35l +0.711,
stvqa +0.547, textcaps +0.473, vizwizvqa +0.467, infovqa +0.461, vqav2 +0.451, okvqa +0.422,
aokvqa-da +0.401, ocrvqa +0.296, docvqa +0.258, gqa +0.192, tallyqa +0.192, ai2d +0.178,
aokvqa-mc +0.175, widgetcap +0.130, science-qa +0.082. The 6 range-failures (nlvr2, refcoco-seg,
rsvqa-hr/lr, scicap, screen2words) are transfer-FTs that damage. **These gains are 5–10× cleaner than
CLEAVE's MMLU subjects** (which topped out ~0.1 and mostly did not learn, R3) — exactly why the spec
(§4) mandates using CARRY's pre-existing FTs rather than rebuilding the capability set from fresh MMLU
fine-tunes. The bank has real power.

### Pre-freeze amendments (`feedback_autonomous_research_specs`: decide + document + execute)

**A-QUORUM-1 — capability bank = the `range_ok` scoring donors (18), re-screened by QUORUM's own
`MIN_GAIN_FULL`.** The spec §4 says "the 12 that score". The artifact shows **18** with `range_ok=True`;
"12" was CARRY's *sealed-half* scoring count (12 of the 18 sealed cells), not the eligible pool. The
spec's own §2 population is defined by a screen — "capabilities that learn (gain ≥ `MIN_GAIN_FULL`)" —
so the faithful bank is: the 18 `range_ok` donors, each **re-measured** through QUORUM's swap-shell and
kept iff its `gain_full` clears `MIN_GAIN_FULL` (the CLEAVE screen, `MIN_GAIN_FULL=0.08`). Discovery/
confirm split by frozen slug-hash (§4) over whatever clears.

**A-QUORUM-2 — reuse `cleave_banks2` for the bases; no re-banking.** It already holds the **certified**
Σₓ + Q eigenbases at all 18 layers (sha `66d5be56…`). Energy = `sigma_evecs` (a covariance
eigendecomposition — reproducible, R1-exempt), used at **all 18 layers**. Q = `Q_evecs` (secondary),
restricted to its **8-layer certified support** (`off_bases_restricted`) per CLEAVE R1/R3. The random
null for the energy arm is drawn at all 18 layers to match; the random null for the Q arm at the same 8.

**A-QUORUM-3 — the readout is the capability's assigned MULTIMODAL task, not MMLU.** Inherent to using
CARRY's bank: each donor is a fine-tune on a real VLM task (textvqa/coco/vqav2/refcoco), so its
`gain_full` and every `gain_off(r)` are measured on **that** task via `eval_pg1` + `paired_gain`, on
identical items base-vs-cell (rows streamed once per task, base score cached per task). This is the
readout CLEAVE R3 forces: fresh MMLU barely learns, CARRY's task-FTs learn cleanly.

**A-QUORUM-4 — the energy rank ladder reaches d=2048, so the energy arm cannot be censored.** The
CLEAVE `PROTECT_LADDER` (…679, 1024, 1536, 2048) reaches the residual width; at r=d the off-projection
removes the entire residual-facing update ⇒ `ΔW_off = 0` ⇒ gain 0 ⇒ retention 0 < ρ_break for **every**
capability. So n\*_energy is always well-defined and never right-censored (the censoring machinery is
retained as a guard and for the Q arm, which projects at only 8 layers and may not reach 0). This also
means the positive control (§5) and the H_redundant "n\* ≈ d" outcome are both representable.

### Plan

Runbook (§9): Gate-0/offline (CPU — dry-run + Arm-0 census, closes SPECTER #5) → preflight (GPU wiring
+ positive control) → controls → Arm-1 discovery (freeze ρ_break, ladder, knots) → Arm-1 sealed confirm
→ adjudicate once → Arm-2/Arm-3 corroboration → figures → result. Every fork pre-resolved; no
clarifying questions.

---

## Entry 2 — 2026-07-17 · `quorum_core` + jobs + offline gate GREEN; one more amendment

**Offline gate green** (`results/quorum_offline2`, r7i, CPU): 16/16 dry-run tests; the census
**discriminates** (a ΔW planted entirely in the top-50 Σ span reads **energy = 1.000, Q = 0.023,
floor = 0.024** — the two bases measure different things); removed-energy is monotone and reaches
**1.000 at r=d** (A-QUORUM-4 confirmed — the energy arm's retention reaches 0, so n* always crosses);
the real capability bank loads to **18 scoring donors**, split discovery {infovqa, aokvqa-mc, textvqa,
coco35l} / confirm {14}.

**A-QUORUM-5 — the rank ladder MUST start at 1, or the positive control structurally cannot fire.**
The offline gate caught it: the injected rank-1 capability, swept on CLEAVE's `PROTECT_LADDER`
(starting at r=5), reads retention 0 at *every* ladder rank ⇒ n* = 5 ⇒ `pos_control_fired = (n* ≤ 2)`
is **impossible** ⇒ the whole primary would VOID **spuriously**, from a ladder that cannot resolve
compact storage rather than from a blind instrument. The positive control's entire job is to prove the
instrument *can* see n*=1; a ladder without rank 1 defeats it by construction. Fixed:
`RANK_LADDER = (1, 2, 3, 5, 10, 20, 50, 150, 350, 679, 1024, 1536, 2048)` — the low end {1,2,3} is
exactly where compact storage would live (search-rank is 20), and it now resolves the rank-1 injection
to **n* = 1** (verified). This is the mirror of CLEAVE's A-CLEAVE-5 (the ladder must reach *d*): here it
must also *start at 1*.

---

## Entry 3 — 2026-07-17 · GPU preflight + Arm-0 launched; a Q-arm bug caught by tracing

Offline gate v3 green (`results/quorum_offline3`) with the fixed ladder: **positive control n\* = 1.0**
— the instrument resolves compact storage, so a "redundant" landing later cannot be a blind-instrument
artifact.

**A-QUORUM-6 — Arm-2 uses SVD-truncation, not a trained adapter.** The spec's Arm-2 wants a "deliberately
trained rank-r adapter" to separate H_trajectory from H_representation. A trained *multimodal* adapter
needs task-specific gold-answer extraction (fragile, and Arm-2 does not gate the primary). Instead, for
the same capability, compare n\*_energy of the full-FT donor ΔW vs the donor ΔW **SVD-truncated to rank
r** per matrix — a rank-r update that still carries the task content. If a rank-r update's content needs
n\* ≫ r energy directions to store, that is redundancy of the **representation**, not the trajectory.
Training-free, robust, tests the load-bearing distinction; the trained-adapter is a named successor.

**A bug caught before the GPU spend, by tracing the arm1→arm3 field flow.** The Q ('susceptibility')
arm passed the whole `{rank: [layers]}` support dict to `off_bases_restricted`, which expects a per-rank
layer **list** — so the Q removal would have projected onto a garbage "layer set". Fixed:
`rank_sweep` now looks up `support.get(rank)` per ladder rung; energy/random are unaffected (they span
all 18 layers). This is exactly why the CLEAVE-style discipline of tracing writer→reader field names
before launching pays — the Q arm is secondary (R1-caveated) but a silent projection bug there would
have contaminated the secondary result.

Running: the GPU preflight (ppl anchor, swap-shell wiring on a real donor, the positive control
end-to-end on the real forward) and the Arm-0 census (CPU, downloading the 18 FT checkpoints to census
the write onto Σ vs Q — the SPECTER-#5 closer).

---

## Entry 4 — 2026-07-17 · preflight confounds fixed; wiring is exact

The GPU preflight surfaced three defects (all mine, all before any primary number):

**Wiring is exact.** Installing a real donor's (`cococap`) full ΔW through the swap-shell reproduces its
CARRY gain to **rel 2.6%** (install **+0.785** vs CARRY **+0.765**); ppl anchor rel **2.6e-07**. The
necessary-rank instrument installs capabilities faithfully.

**Bug 1 — the injected rank-1 was behaviourally weak.** At scale 6 the injection changed `cococap`'s
CIDEr by 0.004 (< MIN_GAIN_FULL). Fixed: read the positive control on **textvqa** (per-item accuracy,
sensitive) and search a geometric scale ladder for the first that clears MIN_GAIN_FULL.

**Bug 2 — Arm-0's FT download dropped mid-stream** (`RemoteProtocolError`, 5GB truncated). Transient
network, not a bug: `ft_decoder_sd` now retries up to 4× (resumes from cache) and re-RAISES on the last
attempt (fail-loud, never hidden). Arm-0 is also sharded 3-ways so a single flaky download isolates.

**Bug 3 — the positive control scored its "base" on the DONOR.** This is the sharp one, and the
diagnostic caught it precisely: the sweep reported the injection **fully removed at r=d**
(`removedE=1.000`) while retention stayed **0.989** and never crossed → n*=2048, `fired=False`. The
cause was not the instrument — it was that `pos_base_res` was scored with the *wiring test's donor still
installed* (no `reset()` between the stages), so retention measured
`(score_base − score_donor)/(score_injection − score_donor)` — a ~constant nonsense that cannot cross
ρ_break. Fixed: `reset()` before scoring the positive-control base. With a clean base reference, a
rank-1-in-energy injection reverts to base at r=1 (`gain_off = 0` ⇒ retention 0 ⇒ **n*=1**). Arm-1 was
never affected — it scores `base_res` *after* `reset()` per capability (verified before relaunch).

The lesson is the CLEAVE one restated: `removedE=1.000` with `retention=0.989` is a contradiction that
*cannot* come from the projection (which was provably correct) — so the fault had to be in the
**reference** the readout differenced against. Reading the diagnostic instead of the headline found it
in one pass.

---

## Entry 5 — 2026-07-17 · **Arm-0 census GREEN (18/18): the write is nearly isotropic** (SPECTER-#5)

All three Arm-0 shards green; 18 donor ΔW censused onto Σ (energy) and Q (curvature) vs the Haar floor.
Mean write-energy fraction over the 18 donors:

| rank | Σ (energy) | Q (curvature) | floor r/d | Σ/floor | Q/floor |
|---|---|---|---|---|---|
| 20 | 0.0220 | 0.0159 | 0.0098 | 2.2× | 1.6× |
| 50 | 0.0491 | 0.0359 | 0.0244 | 2.0× | 1.5× |
| 350 | 0.2340 | 0.1990 | 0.1709 | 1.4× | 1.2× |
| 679 | 0.4064 | 0.3637 | 0.3315 | 1.2× | 1.1× |

### R-QUORUM-1 (SPECTER open-Q #5, closed). The write is variance-located with a curvature tilt — but WEAKLY.

At every rank the ordering is **Σ (variance) > Q (curvature) > floor**, which is the shape SPECTER #5
predicted: fine-tuning writes into the high-variance directions, with a mild curvature tilt on top. And
**Q@679 = 0.364 reproduces CARRY R2's stiff-band 0.352 independently** (the stiff band *is* the top-679
curvature subspace) — the seam is sealed.

But the honest headline is the **magnitude**: both Σ and Q are barely above the Haar floor —
Σ is only **2.2× chance** at r=20 and **1.2× chance** at r=679. **The fine-tune write is nearly
isotropic**, with only a slight tilt toward energy > curvature > random. This is the same "energy-light"
finding CARRY R2 reported (write energy in the stiff band ≈ chance), now measured on both bases at once:
the write's *energy* does not strongly concentrate in either the variance or the curvature basis.

### What this foreshadows for the primary (recorded before the sealed unblind)

If the write's *energy* is near-isotropic, then removing the top-r energy subspace removes only slightly
more of the write than removing r random directions ⇒ n*_energy is likely close to n*_random ⇒ Δn* is
likely small ⇒ **H_redundant** is the live favourite — **unless the FUNCTION concentrates where the
energy does not**. That is precisely the CLEAVE-R5 question ("gradient concentration ≠ solution
concentration"), now asked as: does removing the *mildly* energy-tilted directions break the capability
*earlier* than removing random ones, even though those directions hold barely more write-energy? Arm-1
decides. The prediction is logged in §11 as the hypothesis-to-kill (H_redundant).

**A calibration note (not a defect):** the Arm-0 `discriminates` flag (a Gate-0 sanity check requiring
Σ−Q > 0.02 at r=20) reads **False** on the real write (Σ−Q = 0.006), because the write is near-isotropic
— it was calibrated on a cleanly planted-in-Σ ΔW (energy 1.0 vs Q 0.023) and is too strict for real,
spread-out updates. It is a REPORTED flag, never a hard gate (arm0 does not assert on it), so it did not
block. The discrimination the *primary* needs is energy-vs-**random** (not Σ-vs-Q): energy captures
**2.2× the floor** at r=20 while random tracks the floor, so the primary contrast is real, if modest.

---

## Entry 6 — 2026-07-17 · Discovery mid-flight (n=2): energy-removal front-loads, AGAINST the Arm-0 foreshadow

Discovery is not the sealed test (it sets ρ_break); this is an honest look at the first two curves, not a
verdict. Full retention ladders, energy vs random_s1337:

| cap | task | gain_full | E@350 | E@679 | E@1024 | R@350 | R@679 | R@1024 |
|---|---|---|---|---|---|---|---|---|
| infovqa | textvqa | 0.479 | 1.03 | 0.84 | 0.55 | 1.04 | 1.02 | 0.77 |
| aokvqa-mc | textvqa | 0.167 | 0.41 | 0.24 | 0.02 | 0.76 | 0.51 | 0.17 |

### Two observations — one replicating, one heterogeneous.

1. **Energy-removal breaks the capability EARLIER than random, in BOTH capabilities.** At every high
   rank, energy-retention < random-retention (aokvqa-mc r=350: 0.41 vs 0.76; infovqa r=679: 0.84 vs
   1.02). Lower retention = more capability destroyed, so the energy directions are more functionally
   load-bearing than random ones. This is the sign of Δn* > 0 (compact-leaning), and it **replicates**
   across the two — not an infovqa fluke.

2. **n\* differs ~3× between them** — infovqa breaks near ~800-1000, aokvqa-mc near ~300. Both ≫
   search-rank (20). The spread is real (candidate for branch-3 H_capability-dependent).

### This CONTRADICTS the Arm-0 foreshadow — and that is the finding to watch.

Arm-0 (R-QUORUM-1) measured the write's *energy* as nearly isotropic (Σ only 2.2× floor at r=20) and I
logged the prediction: near-isotropic energy ⇒ Δn* ≈ 0 ⇒ H_redundant (the hypothesis-to-kill). The
functional sweep says the opposite: the energy directions are **functionally privileged for removal
even though they hold barely more write-energy than random**. If this holds through sealing, the write's
*energy* is diffuse but its *function* is not — CLEAVE-R5 ("gradient concentration ≠ solution
concentration"), with the sign the census could not predict. **My logged prediction is landing
elsewhere; per the creed that is the experiment succeeding — the census does not forecast the
functional necessity, which is itself the result.**

### A verdict-vs-magnitude subtlety to carry to the freeze (NOT a rule change).

The frozen `adjudicate_quorum` branch 4 fires **H_compact** on `ci_lo(Δn*) > null_band_hi` regardless of
the *magnitude* of n*_energy, and its frozen reason reads "subspace methods can work." But n*_energy here
is in the **hundreds** (≈300-1000 of 2048). "Energy is privileged over random" (relative — what Δn*
measures) and "a low-rank surgery removes the capability" (absolute — what n*_energy's magnitude
measures) are two different claims. An H_compact verdict will be reported **together with the n*_energy
magnitude**, so the relative signal is never mis-read as low-rank removability. The frozen rule is
untouched (`feedback_no_post_unblind_rule_swap`); this is a reporting commitment, logged before unblind.

### Confound checked: the random null is matched.

Energy and random reach identical endpoints (retention 0 at r=2048, ≈0.16 at r=1536) and diverge only in
the mid-range — the signature of energy front-loading the functional directions, not a scaling/normalisation
artifact (which would offset the endpoints). The positive control already fired n*=1 on this same
rank_sweep, so the energy arm resolves compactness when it is there.

---

## Entry 7 — 2026-07-17 · ρ_break FROZEN = 0.9460 (knee@350); freeze validated on discovery n*

`rho_break_from_null` took the knee of the pooled random-basis retention curve: the null sits at ≈1.0
through rank 150, bends at **rank 350 to retention 0.9460**, then falls steeply (0.833@679, 0.62@1024,
0.19@1536, 0@2048). Frozen ρ_break = **0.9460**, knee_rank = 350. Ladder + isotonic knots frozen with it.

**Freeze validated** by computing the real isotonic `necessary_rank` on the 4 discovery capabilities at
the frozen ρ_break (all uncensored, finite, Δn* estimable):

| cap | gain | n*_energy | n*_random (s1337/s2024) | Δn* |
|---|---|---|---|---|
| infovqa | 0.479 | 485 | 773 / 767 | +288 |
| aokvqa-mc | 0.167 | ~4 | 175 / 190 | +171 |
| textvqa | 0.674 | 206 | 387 / 403 | +182 |
| coco35l | 0.694 | 469 | 721 / 574 | +253 |

**Δn* > 0 in all four** (+171..+288): energy-removal breaks the capability far earlier than a matched
random subspace. The two random seeds agree (773/767, 175/190, 387/403) — the null is stable.

### Caveat carried to the sealed report: the shallow-ρ_break fragility of the COMPACT caps.

ρ_break = 0.9460 is shallow (5.4% loss). For a capability whose retention hovers near 0.946 at low rank
(aokvqa-mc: raw energy 0.926/0.953/1.00/0.926 at ranks 1/2/3/5, all within ±5% noise of the threshold),
the isotonic first-crossing — and thus the *absolute* n*_energy — is noise-sensitive (n* could be 4 or
20). **But three things make the primary robust to this:** (1) n*_random always crosses in the steep
region (rank 175-770), so it is not fragile; (2) Δn* = n*_random − n*_energy is therefore dominated by
the robust random term and stays large-positive regardless of the compact-cap wobble; (3) aokvqa-mc's
compactness is independently corroborated OUTSIDE the noise band — at rank 20 (retention 0.81, far below
0.946) energy has removed 19% while random removed ~0%. So the *sign and magnitude* of Δn* and the
*ordering* of capabilities are solid; only the exact n*_energy of the most-compact capabilities is
shallow-threshold-sensitive, and that is reported as a per-value caveat, never smoothed over.

### Emerging shape (discovery, NOT the sealed verdict): capability-dependence.

n*_energy spans ~4 (aokvqa-mc, compact) to ~485 (infovqa/coco35l, diffuse) — a ~100× spread that the
rank-20 retentions confirm is real, not threshold noise. Live candidates at the frozen adjudicator:
branch-3 H_capability-dependent (if the 14-cap Δn* is bimodal with ≥2 compact and ≥2 diffuse) or branch-4
H_compact (if the paired Δn* CI clears the null band). H_redundant (branch 5) needs Δn* to bracket 0 —
which discovery does NOT show. The sealed 14 decide.

---

## Entry 8 — 2026-07-17 · SEALED VERDICT: **H_compact** (energy-aligned), with a 1000× necessary-rank continuum

The frozen `adjudicate_quorum` ran ONCE on the merged 14-capability confirmation (13 learners; 1 skipped
< MIN_GAIN_FULL). Positive control fired (n*=1) ⇒ not VOID; Δn* estimable (n=13) ⇒ not INSUFFICIENT;
bimodality unimodal (dip p=0.219) ⇒ not H_capability-dependent; **Δn* CI lower bound 113.2 > null band
50.4 ⇒ branch 4 H_compact.**

**Primary (sealed):** Δn* = n*_random − n*_energy, paired median **173.8**, 95% CI **[113.2, 308.2]**,
n=13. Null band (random-vs-random 95th pct) = **50.4**. n*_energy median **91**, n*_random median **502**
— energy-removal is ~5.5× more rank-efficient than random. **Δn* > 0 for all 13** (24.9 … 410.7):
energy is universally privileged over random.

### R-QUORUM-2. Energy-aligned storage, but n*_energy is a continuum from 1 to 1028 — "compact" ≠ "low-rank".

Per-capability n*_energy (sorted): ai2d 1.3, widgetcap 1.4, docvqa 9, ocrvqa 22, tallyqa 23, textcaps
48, gqa 91, okvqa 362, aokvqa-da 428, stvqa 756, cococap 776, vizwizvqa 814, vqav2 1028. The frozen
bimodality test reads **unimodal** (p=0.22) — this is a broad continuum, not two classes. So the verdict
is H_compact in its DEFINED sense (energy privileged over random, Δn* clears the null) but the honest
practical reading is capability-specific: a rank-≤25 subspace surgery removes the compact half (ai2d,
widgetcap, docvqa, ocrvqa, tallyqa: n*≤23) and does NOT remove the diffuse half (vqav2 1028, vizwizvqa
814, cococap 776, stvqa 756). **As pre-registered in Entry 6, the verdict is reported TOGETHER with the
n*_energy magnitude** so "energy privileged over random" is never mis-read as "low-rank removable." The
frozen reason string's "subspace methods can work" is true for ~half the bank and false for the other
half; the boundary is not random — see R-QUORUM-4.

### R-QUORUM-3 (Arm 2, create-vs-inherent, textvqa). The diffuseness is REPRESENTATIONAL, not a trajectory artifact.

n*_energy of the donor ΔW truncated to rank r (training-free SVD): full-FT 205; **rank-8 truncation
needs n*=153 (≫ 8); rank-64 needs 140.** A rank-1 truncation reads n*≈1 (a second positive control — a
genuinely rank-1 update is removed by 1 direction). So even a deliberately rank-8 update is stored
diffusely in the ENERGY basis: the ~200 necessary-rank of the full FT is not manufactured by the long
optimizer trajectory (H_trajectory) — it is inherent to the representation (H_representation), because
the update's own singular directions are not aligned with the residual-stream energy eigenbasis.

### R-QUORUM-4 (Arm 3, the predictive result). Curvature footprint predicts n*_energy; energy content does not.

Spearman ρ of n*_energy against three per-capability predictors (BH-FDR q=0.10, n=13):
**curvature footprint** (Arm-0 stiff/Q energy at r=679) **ρ=0.654, p=0.015, PASSES**; grad-concentration
(Arm-0 energy fraction at r=20) ρ=0.22, p=0.47, fails; ‖ΔW‖ (total_fro2) ρ=0.02, p=0.94, fails. **How
surgically-removable a capability is (its n*_energy) is predicted by how much of its write occupies the
high-curvature subspace — not by the write's low-rank energy concentration and not by its magnitude.**
This closes the loop with Arm-0: the census energy-fraction is near-isotropic and does NOT forecast
functional necessity (my Entry-6 H_redundant prediction, logged and landed elsewhere — the experiment
working); the curvature footprint does. n=13, Spearman (predictive-of, not causal); named for replication.

### Scrutiny of the elegant reading (house rule: unification ⇒ scrutinize harder).

"Storage follows the gradient's energy directions" is the tidy story and I checked it against the
artifact: (a) it is RELATIVE (energy vs random), robust (CI excludes the null band), and universal
(13/13 Δn*>0) — that part holds; (b) the ABSOLUTE necessary-rank spans 1000× and is NOT low-rank for
half the bank, so the tidy story does not license "a small surgery removes any capability"; (c) the
compact-cap n* (ai2d 1.3, widgetcap 1.4) sits in the shallow-ρ_break noise band (Entry 7) — their exact
n* is uncertain, but their being ≪ median-91 and the Δn* median (dominated by robust mid/high-n*
crossings) are not. The unification survives as "energy-aligned, curvature-graded," not as "low-rank."

---

## Entry 9 — 2026-07-17 · P3 shuffle control PASSES 4/4 · program CLOSEOUT

The last pre-registered gate (spec §5/P3, implemented as A-QUORUM-7 `energy_shuffle` = random r columns of
the Σ eigenbasis — the top-r variance ORDERING destroyed, eigenbasis membership kept). On the 4 discovery
capabilities at the frozen ρ_break:

| cap | n*_energy | n*_energy_shuffle | n*_random | es/rand |
|---|---|---|---|---|
| aokvqa-mc | 3.8 | 156.1 | 182.8 | 0.85 |
| textvqa | 205.5 | 374.7 | 394.8 | 0.95 |
| infovqa | 484.9 | 776.0 | 770.1 | 1.01 |
| coco35l | 468.7 | 676.5 | 647.4 | 1.04 |

**P3 GATE: 4/4.** energy_shuffle collapses to random (ratio 0.85–1.04) and is 1.5×–41× ABOVE energy. The
decisive case is the compact capability aokvqa-mc: its n*_energy ≈ 4 (removed by the top-4 variance
directions), but shuffling the ordering swings n* to 156 — a **41× jump** onto random. So the energy
advantage that drives the H_compact verdict is **specifically the top-r high-variance directions**, not a
coordinate/lattice artifact of the Σ eigenbasis. The primary is validated: `Δn* = n*_random − n*_energy`
measures real variance structure.

### Closeout — the QUORUM program, executed end to end.

- **Instrument** (all gates green on real weights): ppl anchor rel 2.6e-07; swap-shell wiring rel 2.6%;
  census discriminates planted-in-Σ ΔW (1.000/0.023/0.024); **positive control fired n*=1** (VOID trap
  disarmed); **P3 shuffle 4/4**; dry-run 16/16.
- **Arms:** Arm-0 census (18/18, R-QUORUM-1); Arm-1 discovery (ρ_break froze 0.9460) + sealed confirm
  (13 learners, R-QUORUM-2); Arm-2 create-vs-inherent (R-QUORUM-3); Arm-3 predictors (R-QUORUM-4).
- **Verdict** (frozen adjudicator, once): **H_compact** — Δn* median 173.8, CI [113.2, 308.2] > null band
  50.4; energy-aligned but n*_energy a 1→1028 continuum (median 91, unimodal); curvature footprint
  predicts n*_energy (ρ=0.654, FDR-passing) while energy-fraction and ‖ΔW‖ do not.
- **7 pre-freeze amendments** (A-QUORUM-1..7); **8 confounds caught + fixed by the gates** before any
  primary number (donor-as-base reference, Q-arm support-dict, ladder-start, download flakiness, weak
  injection, fp32 tolerance, F4-arm0-aggregate, and the P3-shuffle-not-in-code gap).
- **Artifacts:** S3 `results/quorum_{arm0_a/b/c,disc,conf_a/b/c/d,preflight3,arm2,verdict,shuffle,figs}`;
  6-panel suite F1–F6. Result `2026-07-18_quorum_result.md`; both indices registered.
- **Standing epistemic note:** the Arm-0 near-isotropic-energy foreshadow predicted H_redundant and landed
  elsewhere — the census does not forecast functional necessity, curvature does. My Entry-6 favourite was
  wrong and that is the experiment working. The elegant "storage follows the gradient" unification survives
  ONLY as "energy-aligned (relative to random), curvature-graded (in absolute rank)" — not as "low-rank
  removable"; the verdict is reported everywhere with the n*_energy magnitude so it cannot be over-read.

**QUORUM CLOSED.** predictive (curvature→n* law) ∧ novel (energy universally privileged yet n* a 1000×
continuum, predicted by curvature not energy-content — the first non-null map result in the
RATION→STENCIL→CLEAVE arc) EARNED; the practical leg is a bounded triage rule (measure curvature footprint
to predict whether a low-rank subspace surgery removes a capability), gated by n=13 / single-model /
correlational → cross-model n* + a causal curvature test are the named successors.
