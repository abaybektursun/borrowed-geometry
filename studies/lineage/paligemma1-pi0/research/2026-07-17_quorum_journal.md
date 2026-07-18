# QUORUM — execution journal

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
