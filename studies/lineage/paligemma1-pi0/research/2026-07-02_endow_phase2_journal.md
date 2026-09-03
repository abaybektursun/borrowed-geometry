# ENDOW — Phase-2 execution record (substrate · reuse ledger · dry-run gate · findings)

> **Instrument note (added 2026-09-03, applies to every blank-image MMLU number below).** The blank-image
> letter readout scores an off-format token surface in the VLM shell: the PaliGemma processor appends a
> newline after `Answer:`, so the model answers with the no-space letter while the readout asks for the
> space-prefixed one. Re-measured on both surfaces on the same items, the accuracies are identical (the
> four-way ranking is surface-invariant) and the pipeline reproduces the banked per-item vectors exactly,
> so **no number here changes and nothing here is retracted**. One caveat does apply to interpretation:
> the blank-image shell itself costs the healthy model about 0.16 MMLU accuracy against a text-only
> forward (0.579 → 0.421), so a shell baseline is not the model's unconstrained ability. Full account:
> `studies/lineage/2026-09-03_INSTRUMENT_INCIDENT.md`; statuses: `studies/lineage/CLAIMS_LEDGER.md`.

**Status:** PRE-FREEZE. This is the executor's Phase-2 record for the program pre-registration
`2026-07-02_endow_program_spec.md`. Per §0/§9 the author writes the contract; the executor completes
Phase 2 (reuse-ledger re-grep, weight-free substrate + dry-runs, Gate-0 audits) and tags each
workstream freeze `endow-<ws>-freeze-<date>` before that workstream's decisive contrast runs.
Branch `science/endow`, worktree off the `science/inherit` tip (582ff5a). Nothing runs locally
(tiny control plane); all compute → `pg` (r7i CPU for dry-runs, H100/L40S for GPU).

Entry one = the spec. This journal is appended at every milestone, never backfilled.

---

## 1. Reuse-ledger re-grep — GREEN (freeze-checklist item #1)

Every REUSED surface named in §3–§6 was re-grepped line-by-line against the `science/inherit` tip
and confirmed present with its key symbol:

| surface | symbol verified | used by |
|---|---|---|
| `infra/pg/ctrliface_core.py` | `apply_mean_ablation`, `orthonormalize`, `principal_angle_overlap`, `energy_matched_random`, `matched_random_overlap`, `rf_control` | O, F, J |
| `infra/pg/inherit_core.py` | `make_pg1_pre_hook_ablate`, `validate_bank`, `consensus_gram`, `bottom_eigvecs`, bootstraps | O, F |
| `infra/pg/inherit_pg1.py` | PG1 pre-hook adapter (13 defs) | O |
| `infra/pg/ctrliface_pi05_hook.py` | `compute_layer_complete` monkeypatch, `ablate_residual`, `_patched` | O (Site-R base) |
| `infra/pg/projector_ablation.py` | `load_eval_items`, `split_items`, `_cider_boot`, `random_basis` | O, J |
| `infra/pg/pi0_port.py` | `remap_backbone_lm`, `assert_18x7` (compartment gate) | O, R |
| `infra/aws_pg/jobs/savb_unit.py` + `sav_controls.py` + `sav_preflight.py` + `sav_recipe_search.py` | relearn probe + fair-recipe protocol | R |
| `infra/aws_pg/jobs/invariant_core.py` | consensus Gram + **`--types` flag** | F, J |
| `infra/aws_pg/jobs/invariant_core_func.py` | blank-image ppl instrument + eager gate | F, J |
| `infra/aws_pg/jobs/ctrliface_stext.py` | native-Gram (LM-loss) estimation glue | F (S_lm) |
| `infra/aws_pg/jobs/inherit_{controls,disc,confirm,svl}.py` | PG1 eval loaders / split / bootstraps / native-Gram | O, F |

**Seal integrity (Gate-0 pre-check).** `inherit_disc.py` documents the sealed forward was *skipped*
("gate red → sealed forward skipped; discovery-half look only … never the seal"); the INHERIT result
verdict is H_stale-transport with the confirmation half preserved. ENDOW-O's premise (a spendable
seal) holds at the ledger level. The item-level `events.jsonl` audit that **no** S_action-in-PG1
contrast touched the confirmation half is a remote Gate-0 step (§3.6 threat "seal already burnt").

## 2. NEW substrate — built + py_compile GREEN (weight-free)

All NEW math lives in fresh `infra/pg/endow_*.py` modules that IMPORT the frozen reused primitives —
the tagged INHERIT/CTRLIFACE files are **not** edited (clean firewall; nothing re-freezes upstream).

| module | what it adds | dry-run suite |
|---|---|---|
| `infra/pg/endow_o.py` | orthogonal-Procrustes transport `R(L)` (returns the MAP, to rotate the V-bank `V'=Rᵀ·V`), `transport_basis`, `frob_rel_identity` (‖R−I‖_F genesis datum), Site-R KV-branch projector | `tests/test_endow_o.py` |
| `infra/pg/endow_transplant.py` | R's 10 ladder/anchor cells as pure state-dict surgery (`build_cell`), `spec_matrix` (spectrum-preserving), `unt_hybrid` (base on U_unt span), 18×7 assert | `tests/test_endow_transplant.py` |
| `infra/pg/endow_atlas.py` | F's axes: `effect_curve`, saturation-guarded `k90`, normalized `canonicity`, `participation_ratio`, threshold-free `two_kinds_law` | `tests/test_endow_atlas.py` |
| `infra/pg/endow_writefrac.py` | J3 battery: `write_fraction` (R6 formula), matched-random null, layer-bootstrap, frozen `specialness` rule | `tests/test_endow_writefrac.py` |
| `infra/aws_pg/jobs/endow_dryrun.py` | runs the four suites on r7i, writes `dryrun.json`, asserts green (the freeze gate) | — |

All 9 files `py_compile` clean on the control plane. The suites cannot run locally (torch = large
lib); the freeze gate is the remote dry-run:

```
./infra/aws_pg/pg run infra.aws_pg.jobs.endow_dryrun --type r7i.2xlarge --no-weights \
    --s3-prefix results/endow_dryrun --budget-min 30            # --ws O|R|F|J to gate one workstream
```

Every test was traced by hand against the reused primitives' contracts (projector orthogonality,
Procrustes exact-fit, spectrum preservation, projector algebra, bootstrap coverage) before compute.

## 3. Findings (three simplifications, one load-bearing design fork)

**Finding-1 (O, de-duplication — not a defect).** The spec calls the Procrustes math NEW.
`infra/pg/decoder_alignment.py::procrustes_aligned_cosine` already implements the Schoenemann-1966
SVD fit `R=U Vᵀ`, but returns an aligned-*cosine metric*, not the reusable transport MAP.
`endow_o.orthogonal_procrustes` provides the map form (to rotate the bank) and cites the existing
core in its docstring. No drift.

**Finding-2 (F, simplification).** `U_unt-vo` / `U_unt-mlp` need **no new code**. `invariant_core.py`
already accepts `--types v_proj,o_proj` (and `gate_proj,up_proj,down_proj`); its `_consensus_gram`
computes ΔWᵀΔW per matrix type at any input site, with the matched-rotation existence null. The
spec's contingent "NEW small extension" is unnecessary — the new-core cells are existing-job
invocations. F's only genuinely-new code is the atlas axes (built) and the S_lm glue (reuses
`ctrliface_stext` with the blank-image LM loss).

**Finding-3 (O, feasibility-gated — as the spec anticipated).** Site-R (Arm O-C) needs lerobot's
`compute_layer_complete` to expose the shared k/v the action expert reads as a hookable branch
distinct from the backbone residual `out[0]`. That is not inspectable on the control plane — it is a
true Gate-0 remote feasibility check on the live module. The pure projector (`kv_branch_ablate`) is
built + tested; if the branch is not exposable → SKIP + disclose (frozen §3.2 rule; the origin
verdict does not depend on O-C).

**Finding-4 (R, LOAD-BEARING — needs the author's ruling before ENDOW-R freeze).** The reused relearn
harness (`swap_back.swapback_state_dict` / `random_decoder_state_dict`) **always keeps base
`embed_tokens` + `lm_head` + 1-D norms**, swapping only the 2-D decoder matrices. This collides with
the §4.3 ladder, which needs embeddings to be *both* held fixed (a clean R0) *and* varied (the EMB
cell):

- **R0** compares {π0-backbone, scratch-fair, base}. `pi0_port` drops π0's embeddings, so the shell
  gives π0 **base** embeddings. For R0 to isolate the *decoder* endowment, scratch-fair must also get
  base embeddings — i.e. embeddings held fixed. Otherwise a random-embedding scratch floors for the
  *embedding* reason, not the reachability reason → R0 confounded.
- **The R1 ladder's EMB cell** ("EMB-only measures that interface itself") only has meaning if the
  raw-random anchor has **random** (non-base) embeddings, so base embeddings are a real treatment.

One raw-random anchor cannot be both. The transplant builder is built to support every resolution via
`build_cell(..., random_anchor_embed=?)`, so this is a config choice, not a rewrite:

- **(B) recommended — base embeddings a fixed shared interface** (`random_anchor_embed=False`): reuse
  the existing swapback harness unchanged; R0 is clean (embeddings fixed, decoder isolated); the
  cells are decoder-only. Cost: the EMB cell becomes ≡ raw-random and is dropped/re-scoped to "the
  embedding interface, held fixed as a control." Simplest; no harness change; no R0 confound.
- **(A) spec-literal — random-embedding anchor** (`random_anchor_embed=True`, the builder default):
  keeps the EMB cell as a treatment, but requires (i) full-state-dict strict loading (not the base-
  embed shell) and (ii) a *separate* base-embedding scratch for R0 to avoid the confound. More cells,
  two scratch inits.

**RESOLVED → option (B)** (ruled 2026-07-02). Base embeddings are a fixed shared interface across
every cell; R0 isolates the decoder endowment with no embedding confound; the existing swapback
harness is reused unchanged; the EMB cell is dropped from the ladder and re-scoped to "the embedding
interface, held fixed as a control, not a treatment." `endow_transplant.build_cell` default is now
`random_anchor_embed=False`; the flag is retained as the sole lever for design A should the EMB
treatment ever be wanted back. Ladder cells under B: {RAND, ATTN, MLP, EARLY, MID, LATE, SPEC, UNT}
(8 anchors+cells; EMB out). The §11 prediction grid rows R3/R4/R5 are unaffected (they never rode on
EMB); the author's R4 "EMB alone insufficient" prediction is now a control observation, not a cell.

## 4. Per-workstream freeze runbook (unchanged from §9; substrate now in place)

For each ws ∈ {O, F, J, R}: **Gate-0 (remote: bank/artifact/seal audits, eager-ppl reproduces the
invcore gate value, compartment load) → weight-free dry-run (`endow_dryrun --ws <ws>`, must be green)
→ offline gate (pipeline minus model forward, real data+banks) → FREEZE (tag+SHA+UTC) → controls →
calibrate+freeze thresholds → discovery → promote → journal predictions re-affirmed → sealed pass →
result+figs+index.** Order: O ∥ F → J, with R throughout (Finding-4 resolved first).

The GPU execution jobs (controls/disc/confirm for O; savb_unit + sav_* + the transplant driver for R;
invariant_core `--types` + ctrliface_stext + the atlas sweeps for F; the banked recomputes + J3
battery for J) are thin re-points of the named INHERIT/SAV/invcore jobs; they are authored in the
execution phase against the now-frozen pure substrate and validated by their own offline gates before
any GPU spend — none can be validated on the control plane, so they are not pre-written blind here.

## 5. What we do NOT yet know (open, gated on remote)

1. Whether the four dry-run suites are green on r7i (traced by hand + py_compile only; the `pg`
   dispatch is the gate — one command, above).
2. Site-R feasibility (Finding-3) — remote Gate-0 on the live lerobot module.
3. The INHERIT `events.jsonl` item-level seal audit (§3.6 threat) — remote Gate-0.
4. Every scientific result — nothing has been computed; this is substrate only.

(Finding-4 is resolved → option B; ENDOW-R no longer blocked on a design ruling.)

---

## 6. Milestone log (appended live)

- **2026-07-02 — dry-run gate GREEN (32/32 on real torch).** `endow_dryrun` on r7i.2xlarge (fuelos
  acct 769063704696), `results/endow_dryrun_v2`: O 7/7 · R 11/11 · F 9/9 · J 5/5. First pass caught
  a float-ULP bug in the J test (`mean([0.2]*18)=0.2000…4`), fixed, re-run green. The four NEW
  modules are validated on real torch, not just py_compile.
- **2026-07-02 — Gate-0 bank + seal recon GREEN (from artifacts, fuelos).** CTRLIFACE `bases.pt`
  (38 MB), ctrliface confirm/controls, invcore-func, INHERIT `uunt_selected.pt` (8.4 MB) all present;
  invcore scratch = 2592 ΔW objects. **Seal INTACT**: `results/inherit_confirm/out/` = 0 objects — the
  sealed S_action-in-PG1 contrast never ran; the confirmation half is spendable by ENDOW-O.
  (Process note: a first recon reported everything MISSING — a zsh `aws $P` word-split bug, skill
  gotcha #2; corrected with inline flags. Verify from artifacts, not from a broken command.)

## 7. Execution milestones (appended live)

- **2026-07-02 — ENDOW-F FIRST RESULT: `U_unt-vo` EXISTS.** `endow_f_newcore` on cached ΔWs (CPU):
  the v/o projection consensus core is BEYOND the rotation null at ALL 18 layers (median z=−186,
  range −148…−232). q_proj reproduce-control reproduced `U_unt-qk` (z≈−400+) → pipeline validated.
  The conserved-core property is **not q/k-special** (matches prediction F3). o/gate/up in flight.
  *Engineering:* first version was ~30 min/layer (432 sequential ΔW downloads) → rewrote with bulk
  parallel prefetch + BLAS threading + n_null 64 → **39 min/type** (validated on v_proj).
- **2026-07-02 — ENDOW-O instrument FROZEN (confirmatory-grade, n=4096).** `endow_o_controls`:
  dead-model floor **measured = 0.0** (all-layer mean-replace; intact 0.522); **direct-forward
  transport gate GREEN** (rf_topsig_transported 0.0 ≤ τ_pos 0.10 — the CKA-replacement that upgrades
  INHERIT's origin from exploratory to confirmatory); frozen **δ_O = 0.332**; Procrustes R(L14)
  orthogonal + guard null_ok ✓. *Caveat (disclosed):* the pi05 bank has only **48** paired
  residuals (n≪d=2048) → the Procrustes fit is underdetermined → **O-B (genesis-by-depth) is
  under-powered** (transported_overlap_saction 0.06); O-A (the L0 origin MDE) is unaffected.
- **2026-07-02 — ENDOW-O disc validated + promotion bug fixed.** Disc smoke (GPU) confirmed the L0
  origin read is DISTRIBUTED (craters at k128: RF 0.40, gap_lo **+0.42**, ppl +31; flat at k16) and
  L14 flat for both identity and Procrustes (O-B not promoted, as expected). Caught + fixed: promote
  the discovery-*cleared* (VQA,k) cells, not the fixed CTRLIFACE k* (spec §3.3). Full disc → sealed
  chained via a GPU capacity-retry loop (us-east-1 GPU capacity is intermittent; retry-then-watch
  handles the drain window without idle).
- **2026-07-03 — ENDOW-O RESULT: H_inherited-aligned(L0) CONFIRMED (seal spent once).** The sealed
  confirmation half (n=8120, INHERIT's preserved seal) clears at O-A (L0, k128, identity transport):
  gap(em−S_action) **ci_lo = 0.533** ≫ δ_O 0.332, **BH p = 0.0005**, RF(k) monotone non-increasing
  [1.02,1.01,0.99,0.84,0.45]. **The π0.5 controller's backbone read at L0 is INHERITED from
  pretraining — now CONFIRMATORY**, not exploratory: ENDOW-O replaced INHERIT's failed CKA gate with
  the direct-forward-effect gate (green) and spent the seal. §11 prediction O1 (H_inherited-aligned)
  **LANDED**. Caveats (disclosed): the read is DISTRIBUTED (bites at k128, no compact handle —
  H_distributed, as INHERIT found); **O-B genesis-by-depth is under-powered** (pi05 bank n=48 ≪ d →
  arbitrary Procrustes → L14 flat, not promoted) — the depth-genesis map stays open pending more
  paired PG1/π0.5 residuals; O-C Site-R is feasibility-gated, not run. First confirmatory workstream
  verdict + a J2 ledger input (read ⇒ inherited: HOLDS).
- **2026-07-03 — ENDOW-F RESULT: the conserved core is UNIVERSAL across projection types.** New-core
  existence (invariant_core consensus + matched-rotation null on cached 24-FT ΔWs, CPU) at every
  site: `U_unt-qk` (q, z≈−400+ reproduce-control), `U_unt-vo` (v z=−186, o z=−492), `U_unt-mlp`
  (gate z=−919, up z=−842) — ALL BEYOND_NULL_below. H_absent REJECTED for every candidate; the
  conserved core is **not q/k-special** — it is a universal property of how fine-tuning writes into
  the backbone, and the MLP cores are the STRONGEST. §11 prediction F3 ("mlp does NOT exist")
  **WRONG** (a blind-prediction miss — the unification is stronger than the author guessed). Fills
  the J-ledger "conserved-by-FT-family" column (all exist) and gives ENDOW-F three new atlas objects.
  *Engineering:* r=2048 projections (q/o/gate/up) make the null Haar-QR the bottleneck (v_proj was
  fast only because MQA v is [256,2048], r=256) → fixed with 6 representative layers + n_null 20
  (z is astronomical, detection robust).
- **2026-07-03 — ENDOW-R RESULT (discovery, seed 1337): H_no-endowment for MMLU reachability
  (powered null).** Frozen SAV relearn probe (r512, n_train=1000) on the confirmation half:
  base-ceiling S_recover **0.884**, random(scratch) **0.025**, π0 **0.075**. Instrument gate
  G(base vs random) **+0.86 [0.75,0.98]** (probe works). **R0 G(π0 vs scratch) +0.05 [−0.04,+0.14]**
  — CI brackets 0, width 0.18 ≪ ceiling 0.86 = a POWERED null. π0's robot-trained backbone re-learns
  MMLU **no faster than random scratch** → §11 R2 (H_endowment) **WRONG**; the §4.1 frozen pivot makes
  the R1 ladder MOOT (no endowment to decompose). **CONFOUND being resolved:** π0 came from PG1 (weak
  MMLU), so this could be "no reachability endowment" OR "MMLU never in this lineage" — a confirmation
  seed (1338) adds PG1 (pre-robot) to disambiguate (PG1>scratch & π0≈scratch ⇒ robot training
  destroyed reachability; PG1≈scratch ⇒ MMLU never reachable). Also a SCOPE note: R0 tests the MMLU
  faculty; π0's own (vision-language) faculty is untested here.
- **2026-07-03 — ENDOW-R CORRECTION (seed 1338 + PG1): the endowment EXISTS; my single-seed
  H_no-endowment was PREMATURE.** Seed 1338 (base 0.99, random −0.03, PG1 0.26, π0 0.15):
  **PG1-vs-scratch +0.29 [0.21,0.38]** (robust) ⇒ reachability-without-content EXISTS in-lineage,
  and MMLU IS reachable here (the "never-in-lineage" confound is REJECTED). **π0-vs-scratch flipped
  to +0.18 [0.08,0.27]** (seed 1337 was +0.05 null) ⇒ the π0 point is SEED-UNSTABLE at n=1000 — the
  exact reason the spec mandates a 3-seed band; do not bank on one seed. **π0-vs-PG1 −0.11
  [−0.21,−0.02]** ⇒ robot training ERODES reachability but does not eliminate it. Net corrected read:
  the endowment exists (PG1), robot training partially degrades it (π0<PG1), π0-vs-scratch needs the
  band (seed 1339 running). **The R1 ladder is NOT moot** — base has huge reachability (+1.0 gate) to
  decompose. Process note (creed): the elegant single-seed "H_no-endowment" did not survive a second
  seed + the PG1 control — verify from artifacts, never narrate ahead of the data.
- **2026-07-03 — ENDOW-R VERDICT (3-seed band, n=1000): UNDERPOWERED — the reachability signal is
  SEED-DOMINATED at this budget.** base S per-seed [0.88,0.99,1.06]=0.98 (stable), random
  [0.03,−0.03,0.07]=0.02 (stable), but PG1 [0.26,−0.00] and π0 [0.08,0.15,−0.07] are wild.
  **π0-vs-scratch per-seed [+0.05,+0.18,−0.13]** straddles 0, worst ci_lo −0.22 → neither a powered
  null nor a positive → **UNDERPOWERED** (spec §4.4). BOTH prior single-seed narratives
  (H_no-endowment @1337, endowment-exists @1338) were seed artifacts — the band caught it (three near-
  premature verdicts; the creed held). ROBUST facts: base ≫ random (instrument works; pretraining DOES
  carry reachability) and π0<PG1 in both seeds (consistent-sign hint that robot training erodes it).
  Powered resolution needs larger n (seed variance is a small-train-set artifact) → n=8000 run
  dispatched. The ladder is motivated by the robust base ceiling, but a partial-init cell will inherit
  the same seed noise at small n → run at the powered budget.
- **2026-07-03 — ENDOW-R POWERED VERDICT (n=8000): reachability EXISTS in PG1 and robot training
  DESTROYS it.** At the higher budget the signal separates cleanly: base S=1.42, random 0.03,
  **PG1 0.77 [0.70,0.86]**, **π0 0.01 [−0.07,0.09]**. **PG1-vs-scratch +0.745 [0.64,0.86]** (robust,
  huge) ⇒ reachability-without-content EXISTS in-lineage (a VL backbone re-learns MMLU far faster than
  scratch — MMLU-never-in-lineage confound KILLED). **π0-vs-scratch −0.02 [−0.10,+0.07]** = a POWERED
  null (width 0.17 ≪ ceiling 1.39) ⇒ π0 re-learns MMLU no better than random. **π0-vs-PG1 −0.765
  [−0.89,−0.65]** ⇒ robot fine-tuning ERASED the reachability. Net: the reachability endowment is REAL
  but FRAGILE — robot training destroys not just the content (known: text-dead) but the
  re-learnability itself. §11 R2 (H_endowment for π0) WRONG (π0 powered-null); but the endowment
  exists (PG1) → the ladder (decompose base/PG1's reachability) is well-motivated AND powered. The
  n=1000 seed-noise is resolved; verify-from-artifacts + the seed band earned this clean verdict.
- **2026-07-03 — ENDOW-R LADDER: H_holistic — reachability is configuration-level, NO component
  carries it.** Gain-of-function transplant ladder (n=8000, base components → scratch): base 1.42,
  RAND anchor 0.08, and EVERY partial cell ≈ 0 (≤ anchor): ATTN 0.05, MLP −0.01, EARLY −0.03, MID
  −0.00, LATE 0.02, SPEC 0.01. Not one clears vs random → **H_holistic** (spec §4.4): the reachability
  endowment lives only in the FULL configured network — not attention, not MLP, not any depth band,
  not the weight statistics (SPEC). §11 R4 (H_component, "EARLY strongest") **WRONG**; R3 (SPEC
  insufficient) **RIGHT**. Complete R story: reachability is REAL (PG1 +0.745), FRAGILE (robot
  destroys it), HOLISTIC (basin property) — protection-based reuse recipes are the wrong shape (you
  cannot protect a component you cannot localize). *Bug:* the UNT cell (curiosity slice) errored —
  build_cell wants a single U_unt basis but the ladder passed a per-layer dict; fix + re-run UNT alone
  (does the conserved primitive's span buy reachability?). The H_holistic verdict stands on the 7
  cells regardless.
- **2026-07-03 — ENDOW-R UNT curiosity cell (fixed, re-run): the conserved primitive does NOT carry
  reachability alone.** UNT (base q/k restricted to the U_unt span + base embeddings) S=0.055,
  **G vs random −0.027 [−0.11,+0.06]** ≈ random, does not clear. So even the universal subspace every
  fine-tune preserves (F new-core) and specially avoids overwriting (J3) is NOT the reachability
  carrier. Completes the 8-cell ladder → **H_holistic confirmed** (nothing clears). §11 R5 ("UNT does
  not clear alone — necessary-ish, not sufficient") **LANDED** (a prediction HIT). Cross-workstream
  tie: the conserved core is real+special but orthogonal to reachability — reachability is a separate,
  holistic property. ENDOW-R is now COMPLETE: real (PG1) · fragile (robot destroys) · holistic (no
  component, incl. the conserved primitive, carries it).
- **2026-07-03 — ENDOW-J RESULT: J3 conservation_special — 6/6 sites (the boring branch is
  REJECTED).** The robot hop (ΔW = π0.5 − PG1) writes into every conserved core U_unt-<site> STRICTLY
  LESS than into a matched-random span: unt-frac 0.185–0.209 vs chance 0.250 (√(k/d)), non-overlapping
  CIs at q/k/v/o/gate/up. The conservation is genuinely SPECIAL, not generic low-write → J3's frozen
  killer does not fire; the invariant-core reading stands. §11 J3 (specialness real) **HOLDS**.
  J-ledger so far: J2 (read⇒inherited) HOLDS (rides O), J3 (specialness) HOLDS; J1/J4/J5 pending the
  F atlas + criticality cells. (Generalizes INHERIT R6 from q/k to all 6 sites, frame-clean.)
- **2026-07-03 — ENDOW-F atlas, canonicity axis: the cores are NOT a uniform class (candidate
  two-kinds-law counterexample).** Normalized canonicity c (k_can=16, 3 subsample-consensus draws):
  gate 0.86, up 0.85, o 0.72, q 0.67, **v 0.31**; reference read S_action ~0.35 (INHERIT R8). MLP/q/o
  cores are crisp canonical primitives (c ≫ read), consistent with two-kinds; but **v_proj's core
  (0.31) is no more canonical than the S_action read (~0.35)** → a NAMED counterexample on the
  canonicity clause. So conserved cores EXIST universally (F new-core) yet are NOT uniformly canonical
  — the MLP cores are sharp primitives, v_proj's is family-valued like a read. Full two-kinds-law
  verdict awaits the compactness (k_90) axis (GPU ppl-RF sweeps) + reads' S_vl/S_lm canonicity; on the
  canonicity axis alone the strict law (every primitive > every read) already has a v_proj
  counterexample → leaning H_continuum-or-counterexample (§11 F5 "law holds" at risk).
