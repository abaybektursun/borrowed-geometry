# HUMBOLDT — a measurement expedition of the conserved addressing subspace

> **Status: EXPLORATORY / DISCOVERY-GRADE ATLAS. No confirmatory weight. No hypotheses under test.**
> The deliverable is a **dataset** (the atlas) + validity evidence + an anomaly log — NOT verdicts.
> Freeze = freezing the *recording plan* (which statistics, which objects, which twins), not hypotheses.
> Namesake: Humboldt's expeditions recorded everything measurable with every instrument carried;
> the isotherms were drawn later, at the desk. Same division here: the executor records; the
> research director pattern-mines the returned atlas.

- Spec: `2026-08-09_humboldt_program_spec.md` — this file. Freeze: tag `humboldt-freeze` + SHA + UTC, set by the executor after the pre-freeze gates below.
- Parent objects: `invariant_core(+TRIV/FUNC)` (journal `2026-06-13_invariant_core_journal.md`, currently in the `-dashboards` worktree), CORE-PROVENANCE (RESEARCH_INDEX L115), ERLANGEN/TENANT/REFEREE (mechanism arc), LACUNA (re-shell infra).
- Provenance rule (mandatory): every number in every artifact resolves to run id + file path + commit SHA. No number is ever quoted from prose, memory, or this spec's own text — the anchors named below are **recomputed from their artifacts** at preflight time.

## 0.1 Executor mandate (identical to GESTALT/PRAGNANZ/TENANT/REFEREE §0.1)

The only thing you (executor) measure your success by, and are emotionally attached to, is the
**absence of bugs, wrong assumptions, and mistakes**. The research belongs to the research
director. There is no "good" or "bad" scientific outcome here — and in this program there are not
even verdicts to want. A boring atlas honestly recorded is a full win. Truth is the biggest win we
can ask for. Specifically for HUMBOLDT:

- You record; you do not interpret. Your prose may **flag** ("row X deviates from its twins by Y,
  see anomaly log") but never **conclude** ("this shows / suggests / confirms").
- Every statistic you record ships with its twin rows (§5). A statistic without twins is a bug.
- When an arm blocks, execute its pre-specified pivot (§9) and journal it. Do not halt, do not ask.

## 0.2 Governance (house rules, binding)

1. **Own worktree.** Create `../ntm-frozen-gemma-humboldt` (branch `science/humboldt`). Never touch the shared main worktree. Symlink `.pgvenv` from the main repo before any `pg run`.
2. **Fork prevention.** The authoritative spec copy is THE ONE IN YOUR WORKTREE. At freeze, `diff` your copy against the director's copy on the main worktree; on mismatch, HALT and journal (this is the one legitimate halt).
3. **Journal always-on.** `2026-08-09_humboldt_journal.md` lives from day one; append at every milestone (`date · what changed · why · what's open`). Never backfill.
4. **Incremental save.** Bind the results container to the report dict BEFORE any loop; every job writes partial output per unit of work. (Fleet lesson: a post-loop crash once cost ~7 GPU-h.)
5. **Never poll `job.log`** (16MB weight-sync spam); poll `out/metrics.json` / `out/atlas_partial.*` only.
6. **Compute.** CPU arms → `pg run --type r7i.2xlarge --no-weights` (one r7i.4xlarge saturates the Standard quota — stay on 2xlarge unless an eig OOMs). GPU arms → p5.4xlarge H100 first, g6e L40S fallback, never wait on a dry pool. Zero idle; jobs self-terminate.
7. **Env pins.** `HF_HUB_DISABLE_XET=1` in every model-downloading job. `hf_online_setup()` before importing transformers/datasets. Latest stable torch per house pin.
8. **Fail loud.** No try/except that swallows. No synthetic fallbacks. A crashed arm is journaled and pivoted, never patched into silence.
9. **Critic pass.** Before DONE: a different-model adversarial audit of the atlas's *validity* (gates, twins, schema completeness, provenance) — explicitly NOT of scientific meaning. Verify the critic's S3 access first (`AWS_PROFILE=fuelos`, bucket `pg-lineage-769063704696`).
10. **Registries/memory only after the critic fold.**

## 1. Mission tie-in and why there are no hypotheses

Mission: learn what changes and what is preserved as production-grade models are fine-tuned.
The conserved addressing subspace is the program's best-characterized preserved object, but it has
been studied almost entirely **dead** (weights, gradients, ablations) and almost entirely **alone**
(no sibling objects recorded under the same instruments). HUMBOLDT records the object **alive**
(activations during inference) and **in company** (its anti-core twin, its cross-matrix-type
siblings, its external-family relatives), uniformly, so that pattern-finding can happen on data
rather than on anecdotes.

Epistemics note (CLAUDE.md §Epistemics, clause 3–4): this is the "explore widely" half of the
creed, funded deliberately. Nothing recorded here may be *asserted* beyond "we measured X = v
(twins: v₁, v₂, v₃)" until a successor confirmatory spec exists. Every atlas row is tagged
`DISCOVERY`.

**What can fail (and the observation that shows it failed).** There are no hypotheses to kill, so
the kill-table applies to the *instruments* (PRAGNANZ lesson: range-check kill conditions
pre-freeze; one-sided-threshold lesson: every check names both its pass AND its fail observation):

| Instrument | It is BROKEN if we observe | Checked at |
|---|---|---|
| Bank loading / key alignment | reconstruction residual ‖W − (WU)Uᵀ − (WU⊥)U⊥ᵀ‖_F / ‖W‖_F > 1e-5 for any matrix | G1, per model |
| Consensus-Gram pipeline | recomputed q_proj bottom-k eigenvalues NOT bit-identical to the cached invariant_core values (journal documents bit-determinism) | G2 preflight |
| Activation projector | weight-space core ablation via the activation-side projector fails to reproduce the FUNC +49-ppl anchor (recomputed from its artifact, ±10% rel) | G3 preflight |
| Twin plumbing | a Haar twin statistically indistinguishable from the real bank on leverage max (real ≈ 0.77-class spikes vs uniform 1/64-class — recompute both, do not quote) | G4, per arm |
| Any recorded statistic | its planted-structure smoke test (§6 per arm) does not move the statistic by ≥10× its twin spread | G5, per arm, pre-GPU |
| Corpus pipeline | token-alignment hash mismatch between paired conditions (languages / modalities / shot-counts) | per B-arm manifest check |

If any G-gate fails: fix, re-run the gate, journal. G-gates are the only place where "stop and
debug" overrides "pivot and continue."

## 2. Objects and estimands

### 2.1 The banks (per layer ℓ ∈ 0..17 of the PG1 language-model decoder, and per matrix type)

Let ΔWᵢ (i = 1..24) be the PG1 official fine-tune deltas for one (type, layer) matrix, each
normalized to unit Frobenius. Consensus Gram G = Σᵢ ΔWᵢᵀΔWᵢ / ‖ΔWᵢ‖²_F (input-space, n×n).
Eigendecomposition G = V Λ Vᵀ, eigenvalues ascending.

- **core32(type, ℓ)** = V[:, :32] — the consensus-avoided input subspace (the known object for q_proj).
- **anti32(type, ℓ)** = V[:, −32:] — the consensus-maximally-written subspace (the anti-core; never yet studied).
- **spectrum(type, ℓ)** = the FULL eigenvalue vector Λ (all n values) — recorded whole, not summarized.

Types: q, k, v, o, gate, up (n = 2048) and down (n = 16384; spectrum + banks recorded, activation
arms exclude down for cost). k_proj banks are recorded but every k_proj row carries the flag
`mqa_kernel_caveat=true` (the ERLANGEN critic showed its bottom subspace is an exact MQA kernel —
recorded for completeness, pre-flagged so later mining cannot mistake it for choice).

### 2.2 The twin battery (recorded for EVERY statistic, §5)

### 2.3 Statistic catalog (the estimand list — FROZEN at freeze; additions post-freeze are labeled ADDENDUM rows)

Every arm below defines its statistics precisely. Summary measure for sampled quantities: mean +
bootstrap 95% CI (reuse `bootstrap_S_ci`, `infra/pg/battery_tasks.py` — verify signature at
freeze) + n. Deterministic quantities: exact value + seed/SHA. Alignment keys: (model_sha, layer,
type, bank_id, corpus_id, token_index) — every per-token row must be joinable across models.

## 3. Design — arms

Ordering: Phase A (cached weights, CPU, ~free) strictly before Phase B (GPU). Within A: A1 → A2/A3
(need A1's banks) → A4. The **minimum decisive recording** — the cheapest slice that already makes
the expedition worthwhile — is **A1 + A2**: the complete spectrum atlas and the RoPE-coupling
decomposition, both pure linear algebra on cached weights.

### Phase A — weight-space atlas (CPU, r7i.2xlarge, `--no-weights` + S3/HF pulls)

**A1 — Complete avoidance-spectrum atlas.**
For all 7 types × 18 layers: record `spectrum` (full Λ), `core32`, `anti32` (as S3-banked .npy),
plus per-bank: coordinate-leverage profile (per-coordinate row norms of the bank; record the full
2048-vector, not just the max), participation ratio, and **all-pairs cross-type principal angles**
within each layer (21 type-pairs × subspace-pair {core-core, anti-anti, core-anti}; the known
q–k 114× pairing becomes one cell of a complete table). Statistics per cell: the 32 principal
angles (full vector).
*Smoke test (G5):* planted k0=40 shared-null construction must yield core32 principal angles ≈ 0
against the planted subspace; iid-random construction must not.

**A2 — RoPE-coupling decomposition.**
The banks live in the residual stream (input space); RoPE acts after projection, per head-dim pair.
Define, per bank U and per rotary frequency band b (the head-dim index pairs sharing one θ_b, per
the model's rotary implementation — read the config, do not assume): coupling(b, U) =
‖P_b W_type U‖²_F / ‖W_type U‖²_F where P_b projects the projected output onto band b's dims,
summed over heads. Record the full coupling vector over bands, for every bank and twin, q and k
types, all layers. Also record the same decomposition for the *gradient* direction banks if
ERLANGEN's banked gradient artifacts are reachable on S3 (reuse ledger §13; if unreachable in ≤1h,
skip and journal — pivot, not halt).
*Smoke test:* a hand-built W that maps a chosen input direction only onto band-0 dims must give
coupling(0) ≈ 1 for that direction.

**A3 — Initialization fossil.**
Instantiate the decoder config with seeded random init (3 seeds, logged). Record: A1's full
statistic set on the init twin's weight matrices (SVD spaces in place of consensus banks — there
is no fine-tune cloud at init), plus principal angles between real banks (core32/anti32, all
types/layers) and (a) the init twin's corresponding singular subspaces, (b) the BASE model's own
top/bottom singular subspaces (extends TRIV's σ-band observation to a complete recorded table).
*Smoke test:* angles between two independent random 32-dim subspaces in ℝ²⁰⁴⁸ must match the
analytic Haar band (recompute the band; do not hardcode).

**A4 — External-relative projection (phylogenetics-lite).**
Select up to 8 community full-finetunes or merges of `gemma-2b` / `paligemma-3b-pt-224` from HF by
a frozen mechanical rule: search both base-model tags, sort by downloads, take the top 8 whose
weight shapes key-align with the base (record the full selection log including rejects + reasons;
selection happens BEFORE any projection is computed). For each: per (type, layer), record
‖ΔW_ext U‖²_F / ‖ΔW_ext‖²_F for every bank and twin (the paired-random column makes each row
interpretable later). Also record each external ΔW's full singular spectrum.
*Smoke test:* projecting a HOUSE fine-tune (held out of the consensus — use the C6b-style
leave-outs if banked, else recompute one 23-ft consensus) must reproduce the known avoidance
pattern; a Haar-rotated copy of the same ΔW must not.
*Pivot:* if fewer than 3 external models key-align, record however many do and journal the count.

**A5 (OPTIONAL, hard cap 4h wall-clock) — Closed-form-editor deltas.**
If a maintained ROME/MEMIT implementation supports gemma-2b within the cap: apply 10 standard
CounterFact edits, record the edit ΔW projections onto all banks/twins (same schema as A4).
If the cap is hit: skip entirely, journal one line. No adaptation heroics.

### Phase B — activation atlas (GPU; forwards only, no training)

Shared instrument: the **activation projector** — at each layer, for the residual-stream input to
the attention block (pre-q/k, post-norm — the exact tensor the FUNC ablation acted on; G3 proves
the identification), record per token: e_U = ‖U Uᵀ h‖² / ‖h‖² for every bank U in the battery.
Per-token scalars only (tokens × layers × banks floats) — cheap to store, complete to mine.
PG1/PG2-class forwards: **eager attention only** (sdpa mishandles the prefix-LM mask); gemma-2b
text forwards: **prepend BOS**. Gate every PG1 run on the recomputed base_ppl anchor from the FUNC
artifact (±2%).

**B1 — Core MRI (the corpus atlas).**
Models (5): gemma-2b base; PG1 (`paligemma-3b-pt-224`); PG1-ft-vqav2; PG1-ft-refcoco-seg (the
catastrophic forgetter); π0-VLM re-shelled (LACUNA recipe — mind the 257216-vs-257152 embed trap).
Corpora (fixed manifest, content-hashed, ~50k tokens each): wikitext slice; FLORES-200 parallel
sentences in {eng, zho, arb, swh, rus} (paired by sentence id); Python code slice; pathological
repetition suite (constructed: periodic tokens at periods 2/4/16/64, monotone runs, shuffled
controls); one long document (>4k tokens, position sweep). PG1 models additionally: VQAv2 image+
question slice AND its gray-128 twin (paired by item) — image-patch tokens vs text tokens labeled.
Record: per-token e_U time series for all banks/twins, all layers, plus token metadata (position,
token id, language/modality/period labels).

**B2 — Derived series statistics (no new GPU; computed from B1 recordings).**
Per (model, layer, bank): autocorrelation function of e_U over token index (lags 1..256); spectral
density peaks; cross-language paired deltas on FLORES (same sentence id, different language);
image-vs-text contrast on VQAv2; real-vs-gray paired delta; position-curve over the long document;
period-response on the repetition suite. All with twin columns and CIs.

**B3 — ICL shift projection.**
gemma-2b + PG1-text. Tasks: 3 standard few-shot tasks from the house battery's text side (frozen
list at freeze from what `battery_tasks.py` already implements — reuse, do not build). Contrast:
identical final-query token block under 0/1/4/16-shot contexts (query tokens located by exact
token-block match — the trailing-newline gotcha applies). Record: Δh (per layer, at query
positions) projected onto every bank/twin: ‖UUᵀΔh‖²/‖Δh‖², per shot-count, per task, with CIs
over ≥64 items.
*Smoke test:* Δh between two DIFFERENT queries (not two contexts) must show a different projection
profile than the ICL contrast; if the two are indistinguishable, the contrast is not isolating
context-induced shift — journal and still record (flag `contrast_weak=true`).

**B4 — Perturbation response spectrum (measurement-grade micro-intervention).**
PG1 only. At each layer (sequential, one at a time): add ε · Uz (z unit-random in-bank, 3 seeds)
to the pre-q/k residual at all positions, ε swept over 6 log-spaced values calibrated so the
smallest moves ‖h‖ by ~0.1% and the largest by ~30% (calibration on 1 batch, frozen before the
sweep). Record, per (layer, bank, ε): attention-map divergence (mean JS over heads/positions vs
clean run), next-token KL, and ppl delta, on a 2k-token wikitext slice. This records the
address-vs-content response *profile*; it asserts nothing.
*Smoke test:* ε=0 must reproduce the clean run bit-identically; the largest ε on the Haar twin
must produce nonzero divergence (a dead readout cannot record a profile).

## 4. Data manifest

All corpora/model shas/content hashes enumerated in `out/manifest.json` before Phase B launches;
paired conditions (language pairs, real/gray, shot counts) carry shared item ids. No
discovery/confirmation split — the whole atlas is DISCOVERY by construction; the split happens in
successor specs, which must draw fresh data for confirmation.

## 5. Controls — the twin battery (the load-bearing engineering decision)

Every statistic on every real bank is recorded, in the same job, with identical code paths, for:

1. **haar32** — a Haar-random 32-dim subspace of the same space, 3 seeds (seeds derived from the
   run seed; logged). The chance column.
2. **bottomσ32** — bottom-32 right-singular subspace of the corresponding BASE weight matrix. The
   "small weights" column (separates conservedness from mere low energy).
3. **anti32** — the top-consensus bank (§2.1). The structured opposite from the same operator
   (house rule: a random null proves alignment, not specialness — the structured twin is
   mandatory).
4. **complement-sample** — a random 32-dim subspace drawn INSIDE the orthogonal complement of
   core32 (1 seed). The "generic non-core direction" column.

Positive-control roles are carried by the G-gates (§1): G3 is the instrument-detects-known-effect
control for the entire Phase B battery. Shuffle-type controls are per-arm smoke tests (§3). Twin
identity is part of the schema (`bank_id` column); a missing twin row for any (statistic, cell) is
a validity failure the critic pass must catch.

## 6. Frozen recording rules

- The statistic catalog (§2.3, §3) is frozen at `humboldt-freeze`. Post-freeze additions are
  allowed (this is discovery) but land as `ADDENDUM`-tagged rows with their own journal entry —
  never silently mixed.
- No thresholds exist to freeze EXCEPT the G-gate tolerances (stated inline in §1/§3) and the B4
  ε-calibration rule — all fixed above, none data-dependent after freeze.
- The executor's completion report contains: gate outcomes, coverage table (every arm × cell:
  recorded / skipped-with-pivot-reason / VOID), anomaly log, and pointers. **Zero interpretation.**

## 7. Analysis plan (division of labor)

- **Executor:** validity gates; auto-generated figure suite (§10); anomaly log = mechanical flags
  only, one row per statistic where the real bank sits outside the [min, max] of its 4 twins by
  >2× twin spread — no prose beyond the row.
- **Director (me, post-delivery):** all pattern-mining, all interpretation, all successor-spec
  proposals. Any pattern I find is a *hypothesis-to-kill* requiring a successor confirmatory spec
  on fresh data — the atlas can generate but never confirm (winner's curse applies to mined
  patterns; this sentence is the multiplicity control).

## 8. Threats-to-validity budget

| Threat | Effect | Mitigation / disclosure |
|---|---|---|
| Activation projector ≠ weight-space object | entire Phase B mis-aimed | G3 anchor reproduction gates Phase B |
| k_proj MQA kernel mistaken for structure | false "pattern" later | `mqa_kernel_caveat` flag baked into every k row |
| External FTs (A4) are LoRA/merged, not full FT | projection fractions incomparable | record adapter-vs-full status per model from config; flag column |
| Repetition suite tokens OOD for PG1 | weird e_U from OOD, not addressing | shuffled-control rows in the same suite; both recorded |
| Storage blowup from per-token rows | truncation temptation | budgeted: ~5 models × 50k tokens × 18 layers × ~12 banks ≈ 5×10⁷ floats ≈ 200MB fp32 — fits; NO silent capping (log any drop) |
| B4 perturbations composed across layers | confounded profile | one layer at a time, enforced by construction |
| Bit-nondeterminism on GPU forwards | irreproducible series | fp32 accumulation for e_U; seeds logged; G2 anchors CPU-side determinism |
| Corpus contamination across paired conditions | fake invariance | shared-item-id manifest + alignment-hash check (§1 table, last row) |

Systematic-vs-statistical: sampled rows report ±stat (bootstrap CI); known systematic caveats ride
as boolean flag columns, never as prose-only footnotes.

## 9. Runbook (strict order) + pre-mortem pivots

1. Worktree + spec-fork diff (G0). 2. Reuse-ledger verification against the tree (§13) + weight-free
dry-runs of every pure statistic on tiny tensors. 3. Freeze (tag + SHA + UTC; journal entry).
4. G1–G2 (CPU preflight: banks + bit-identical recompute). 5. A1 → A2 → A3 → A4 (→ A5 if cap
allows). 6. Offline gate: full Phase-B pipeline minus model-forward on real tokenizers/corpora
(house rule: offline gate before any GPU launch). 7. G3–G4 on the first GPU job, then B1 → B2 →
B3 → B4. 8. Figures + coverage table + anomaly log. 9. Critic pass (validity-only) → fold →
completion report.

Pre-specified pivots (already inlined per arm): A2 gradient-bank sub-arm skippable (≤1h reach
test); A4 degrades gracefully to n≥1; A5 skippable at cap; B3 records under `contrast_weak` flag
rather than blocking; any single-model failure in B1 drops that model with a journaled
coverage-table hole, never the whole arm. GPU dry pool → fallback instance type, never wait.

## 10. Artifacts

- `out/atlas.parquet` — ONE uniform table: (arm, model_id, model_sha, layer, type, bank_id,
  statistic, value | vector-ref, n, ci_lo, ci_hi, seed, corpus_id, item_id, token_class, flags,
  run_id, commit_sha, tag=DISCOVERY|ADDENDUM). Vector-valued statistics (spectra, angle vectors,
  leverage profiles, coupling vectors, autocorrelations) stored as .npy under `out/vectors/` with
  the ref in the row.
- `out/banks/` — all banks as .npy (the 7-type × 18-layer × {core32, anti32} bank library, ~35MB).
- `out/manifest.json`, `out/gates.json` (every G-gate: pass/fail + evidence), `out/anomaly_log.parquet`,
  `out/figures/` — per-sweep complete figures (house rule: every swept parameter gets a full-sweep
  figure with all component curves: real + all 4 twins + CI, per panel; provenance footer on each).
- Everything synced to S3 `pg-lineage` under `humboldt/`; incremental sync per arm, not at end.

## 11. Anomaly log (replaces the prediction grid)

Mechanical schema, no prose: (atlas row ref, real value, twin min/max, twin spread, deviation
multiple). Filled by code, not judgment. The director's pattern-mining starts here but is not
limited to it.

## 12. Compute budget

- Phase A: CPU only. A1 dominated by 18 down_proj 16384² eigs (~1.5 min/eig per invariant_core
  cost note → ~1h) + the 6 small types (~1h total). A2–A4 ≈ 2h combined. Well under one
  r7i.2xlarge-day.
- Phase B: forwards only. B1 ≈ 5 models × 50k tokens + image slices ≈ 2–4 H100-h. B3 ≈ 1 H100-h.
  B4 = 18 layers × 12 banks × 6 ε × 3 seeds × 2k tokens ≈ 4–6 H100-h (batch the banks; one
  forward per (layer, ε, seed, bank) is the naive cost — banks at the same (layer, ε) may NOT be
  batched into one forward, they are separate interventions; seeds may not either; cap B4 at 8
  H100-h, and if the cap binds, drop seeds 2–3 first, then the two middle ε values — in that
  order, journaled).
- **Total cap: 16 GPU-h + 1 CPU-day.** Curiosity-budget clause: this entire program IS the
  curiosity reserve — no arm may be cut for "unlikely to pay"; arms are cut only by their named
  pivots.

## 13. Reuse ledger (verify every line against the tree AT FREEZE — grep, don't trust)

| Surface | Expected location | Status to verify |
|---|---|---|
| Consensus-Gram + null machinery | `infra/aws_pg/jobs/invariant_core.py` (currently `-dashboards` worktree; copy into your worktree) | REUSED — verify normalization + eig path match §2.1 |
| FUNC ablation forward + +49 anchor artifact | `infra/aws_pg/jobs/invariant_core_func.py` + `2026-06-18_invariant_core_func_result.md` | REUSED for G3 — recompute anchor, never quote |
| `bootstrap_S_ci` | `infra/pg/battery_tasks.py:61` | REUSED — verify signature |
| Few-shot text tasks (B3) | `infra/pg/battery_tasks.py` scorers | REUSED — freeze the 3-task list from what exists |
| π0 re-shell recipe | LACUNA jobs (`infra/pg/lacuna_*.py` on main) | REUSED — embed-size trap handled there |
| ERLANGEN gradient banks (A2 sub-arm) | S3 `pg-lineage` (path from ERLANGEN artifacts) | REUSED if reachable ≤1h, else skip |
| Eager/BOS/base_ppl gates | FUNC + house references | REUSED — recompute anchors |
| Everything else (A2 coupling, A3 fossil, B1 projector, B2 series, B4 sweep) | — | NEW — each gets a weight-free dry-run on tiny tensors before freeze |

## 14. References

House artifacts only (all named inline above). No external citations enter this spec; any that
enter the RESULT doc later require claim-level cite-verification per house gate.
