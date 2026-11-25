# CARRY — execution journal (live)

> **Instrument note (added 2026-09-03, applies to every blank-image MMLU number below).** The blank-image
> letter readout scores an off-format token surface in the VLM shell: the PaliGemma processor appends a
> newline after `Answer:`, so the model answers with the no-space letter while the readout asks for the
> space-prefixed one. Re-measured on both surfaces on the same items, the accuracies are identical (the
> four-way ranking is surface-invariant) and the pipeline reproduces the banked per-item vectors exactly,
> so **no number here changes and nothing here is retracted**. One caveat does apply to interpretation:
> the blank-image shell itself costs the healthy model about 0.16 MMLU accuracy against a text-only
> forward (0.579 → 0.421), so a shell baseline is not the model's unconstrained ability. Full account:
> `studies/lineage/2026-09-03_INSTRUMENT_INCIDENT.md`; statuses: `studies/lineage/CLAIMS_LEDGER.md`.

Prereg: `2026-07-12_carry_spec.md` (sha256 `e6b78a4a0f612bd6…`, full hash in git).
Registry: `2026-07-12_lit_registry.md`; digest `2026-07-12_lit_digest.json` sha256
`2e9d361ad21970c5…` — **matches the prefix pinned in spec §0** (verified at E1).

Convention: entries E<n>, UTC-dated, append-only. Predictions journaled before every
unblind (§9.3). Amendments to the spec are dated §0.5 notes, permitted until each arm's
freeze tag.

---

## E1 — 2026-07-12 — program open, worktree + branch cut

- Worktree `../ntm-frozen-gemma-carry` created on new branch `science/carry` from
  `science/specter` tip; `git rev-parse science/specter` = `1a4b23a` — **equals the
  spec's expected value** (recomputed, not transcribed).
- `.pgvenv` symlinked from the main repo (house rule).
- Spec + registry + digest moved from the shared main worktree (they were untracked
  there) into this worktree; digest sha256 recomputed and matches the spec §0 pin.
- Status: NOT yet frozen. §0.5 executor items 1–5 open. No tags exist.
- Next: infra recon (comwrite_surgery / inherit_pg1 / atlas_core / bispec_core +
  SPECTER banks on S3), then §0.5 items 1–3 via CPU artifact reads.

## E2 — 2026-07-12 — recon complete; §0.5 pre-freeze amendments A1–A6 (dated, pre-tag)

Recon: read `comwrite_surgery.py`, `comwrite_core.py`, `inherit_pg1.py`, `specter_core.py`,
`_specter_shared.py`, `specter_k.py`, `comwrite_b_cells.py`, the SPECTER result doc, and four
independent artifact-map sweeps (SPECTER banks, COMWRITE corpus, pg launcher, ATLAS/BISPEC
utilities). Every §0.5 item now has a concrete resolution; one spec defect found and repaired.

**A1 (repairs a spec defect — §0.5-3 / §2 population).** The spec's per-FT "own measured-gain
task" is not executable as written: COMWRITE wired eval harnesses for only 3 donor tasks; the
repo's full wired menu is 4 (`projector_ablation.build_tasks`: vqav2 soft-acc, textvqa ANLS,
coco_captions CIDEr-D, refcoco acc@0.5). 21/24 FT-native tasks have no harness, and authoring
21 new instruments would be unvalidated new-instrument scope the spec's instrument-identity
clause forbids. Repair (frozen here, before any gain is seen): an **assignment battery** —
for each of the 24 FTs, the full-write swap-shell cell (`ft`) is read on ALL 4 wired harnesses
on the discovery item half; the FT's **gain task := argmax |gain|** over the 4 (gain = ft-cell
score − base score, same items). Assignment is frozen after the battery, before any component
cell runs. The range guard then fires per-FT on the ASSIGNED task (≥ 3× construction-matched
seed noise, per §2/§6, sealed items at scoring). Scope disclosure carried to the result doc:
for ≤ 21/24 FTs the gain readout is a TRANSFER readout on an assigned harness, not the FT's
native task; FTs whose write does not transfer to any wired harness VOID at the range guard —
the §2 intercurrent-event rule handles exactly this, and the > 9/18 VOID branch stays live.
Winner's-curse note: argmax over 4 readouts inflates the discovery-half assignment gain; the
sealed gain_frac is computed on fresh sealed items under the frozen assignment, so the sealed
estimand is unbiased given assignment.

**A2 (§0.5-1 resolved — the stiffness metric, single-metric scope).** `results/specter_k`'s
validated stiffness object is the **gated spectral completion of F̄ at (site L0, mode dc, loss
ppl)** — fidelity ρ = 0.927 against direct residual-field quadforms (`completion_fidelity` in
`specter_k/out/metrics.json`); the weight-space Kronecker (Σ_y⊗F̄) pullback is the object the
K-FAC gate KILLED (ρ = 0.103) and is not used anywhere in CARRY. Q is materialized densely
(2048², fp64) from the banked ingredients exactly as `specter_k.completion_env` builds them:
spikes U, λ from `operator_bank.pt["L0/dc/ppl"]` (`evecs_A1` at the `spikes[:8]` indices) +
`band_bulk_from_traces(traces_sb, sb_slices, U, λ, sigma_basis_L0)`; then
Q = UΛUᵀ + P⊥·B·diag(bulk_b per slice)·Bᵀ·P⊥, eigh → 2048 eigenpairs. **stiff = top eigvecs
holding 50 % of tr(Q); flat = complement; k_stiff recorded.** The SAME 2048-dim U_stiff serves
all 18×7 (L,t) pairs via `project_delta`'s residual-facing side convention (input side
q/k/v/gate/up, output side o/down — `comwrite_core.RESIDUAL_SIDE`). Coverage decision: **no
extra operator pass.** The metric is single-site (L0) by construction and the residual stream
is the shared coordinate system all 126 matrices face; per-layer metrics would change the
question (18 different splits), not complete this one. Disclosed as single-metric scope in §8's
threat row. The L14/dc/ppl completion (from `specter_o_l8l14`) is used ONLY as an F-C2 overlay
diagnostic, never for the split.

**A3 (§0.5-2 resolved — Arm P recompute battery REQUIRED).** The operator bank stores only
position-aggregated quantities (`mode_matvec`/`fisher_quad_from_tangent` sum out the token
axis before banking). The pre-approved recompute battery runs: for each of the 8 promoted
spikes (`specter_s/out/metrics.json["promoted"]` → eigvecs from the operator bank), on the
SPECTER operator ppl batch construction (24 wikitext windows, `build_ppl_item`, injector at
L0), (i) masked quadforms q(δ·1_sink), q(δ·1_content), q(δ) with the cross term reported
(q_total − q_sink − q_content), and (ii) the loss-position additive attribution (per-position
terms of `fisher_quad_from_tangent`, exactly additive). **sink_frac := q(δ·1_sink)/q(δ)**
(injection-side, primary; the R-P thresholds 0.3/0.7 read on it). Sink-position set, frozen
rule: positions whose mean received-attention mass (averaged over heads and items at L0's
self-attention, telemetry pass on the same batch) is ≥ 10× the uniform share 1/T, plus always
the first sequence position and the BOS token position. Telemetry is selection-only (blind to
curvature — mirrors the R-N(c) circularity guard).

**A4 (§0.5-4 groundwork — Gemma (1+γ) rotation gauge).** Gemma RMSNorm computes
x/rms(x)·(1+γ). The D-suite proves on a tiny PG1-like decoder block that folding diag(1+γ)
into the adjacent (residual-facing) weights and rotating the residual stream by Hadamard H
(QuaRot/S18 computational invariance) is function-preserving to fp tolerance; only then does
Arm W2's GPU check (banked-statistic invariance under the rotated gauge) run. A failure in the
D-suite is wiring; a failure on GPU after a green D-suite adjudicates per R-W2.

**A5 (Arm C realized cell grid).** Per FT on its assigned task: {ft, stiff (=`shared` cell
with bases U_stiff), flat (=`residual` cell with U_stiff), randA_s/randB_s for 3 seeds
(=`shared`/`residual` with a matched-rank random k_stiff-subset of Q's OWN eigvecs — the
"matched-rank random eigenspace split of the SAME ΔW")} = 9 cells; base score once per task
per half. Discovery: assignment battery (24 FTs × 4 harnesses, ft cell) + 9-cell grid on the
6 discovery FTs. Sealed: 9-cell grid on the 18 sealed FTs, once. Split-rank parity assert:
rank(U_rand) = k_stiff per (L,t) side. The spec's "≈ 24 FTs × 6 cells" budget line becomes
≈ 24×9 + 96 assignment readouts at 200 items each — realized GPU estimate ≈ 12–13 H100-h,
inside the §12 Arm-C line + margin. Item counts: 200/task discovery, sealed half once.

**A6 (Arm N(b) substrate exists).** Banked activation rows for isoperimetry: REGRAIN harvest
shards (`results/regrain_pipeA/out/harvest`, fp16 (rows, 2048) residual-entry rows, ~1M/site,
sites L0 + L14, position + stream labels) + ATLAS L8 harvest (`results/atlas_gate0/out`).
N(a,b) are genuinely offline (CPU) as the spec's run order assumes.

Arm L launched (control-plane web work, wave 1: identity confirmation × 25 + pending-4
extraction + the 48-vote→claim join; wave 2 casts the remaining 27 votes once the join lands).
Working files under `research/arm_l/`; registry updated only from those files.

## E3 — 2026-07-12 — implementation notes (pre-freeze); D-suite + scope launched

- **R-E "shuffle ≤ 0.3" interpretation fixed (pre-freeze).** At n ≈ 8 families the
  label-shuffle Spearman null has p95 ≈ 0.6, so a "null p95 ≤ 0.3" reading could never
  fire — a branch that cannot pass violates the signals-that-cannot-fail law in the
  opposite direction. The only reading on which H_operator-unifies can both pass AND fail
  is: label-shuffle **p-value** ≤ 0.3 (with ρ ≥ 0.8 carrying the strength). Frozen in
  `carry_core.adjudicate_re`; the D-suite asserts the premise (p tiny while p95 > 0.3 on a
  perfect ranking at n = 8).
- **A5 addendum (corpus tasks).** `eval_pg1`'s corpus (CIDEr) path returns no per-item
  vector, and the instrument-identity clause forbids forking the decode loop. The range
  guard for corpus-assigned FTs therefore uses the CONSERVATIVE unpaired SE
  √(SE_cell² + SE_base²) from each cell's resampled CI — it can only over-VOID, never
  under-VOID, and VOIDs are counted + disclosed. `carry_core.cider_paired_gain` ships +
  D-suite-tested for any banked-candidate re-analysis.
- Implementation status: `carry_core.py`, `_carry_shared.py`, `carry_scope.py`,
  `carry_dryrun.py`, `carry_offline.py`, `carry_gate0.py`, `carry_c.py`, freeze scripts —
  committed at 211688c (+ this fix). Arms P/N/E/W2/D2/B2 drivers in authoring.
- Launched (CPU, pre-freeze): `results/carry_dryrun` (i-0bab29a68c9d5b8b6),
  `results/carry_scope` (i-06ecdeb11bbb8d68d).
- Arm L: wave-1 complete — 25/25 identities confirmed, ~120 quote checks, **0 claim
  refutations**; registry defects found (S24 wrong title; S13.C4 paraphrase-as-quote;
  S12.C2 unmarked interpolation; S9 header title = method name; assorted unmarked trims;
  S15 section labels; S23/S24 author overlap = not-independent flag). Pending-4 extracted
  as S25–S28 (S26 retitled in v2 — recorded). Vote join: 48/48 attributed (3-per-claim
  over 17 claims of 7 sources). Wave-2: the remaining 27 votes = the 9 arm-anchor claims
  (S10.C0, S10.C3, S13.C0, S13.C1, S21.C0, S18.C0, S8.C0, S14.C0, S6.C0) × 3 votes
  (wave-1 identity vote + two independent wave-2 rounds) — the frozen mechanical
  completion of the digest's stopped 75-vote plan. Bonus for Arm W2: S17's source
  contains a median-magnitude-matched zeroing control and the S18 γ-folding precondition
  is verbatim — both anchor A4/W2's design.

## E4 — 2026-07-12 — pre-freeze gates GREEN; FREEZE

All three freeze preconditions met on remote CPU:
- **D-suite** (`results/carry_dryrun4`): 18/18 checks green — every §6 rule branch constructed
  (incl. VOID/failure branches), the two-sided isoperimetry legs (Gaussian passes, massive-coord
  + scale-mixture fail), the (1+γ)/Hadamard proof with its designed-to-fail unfolded leg, and
  the historical replays (R-T1 range-guard, saturated em-null VOID, all-tied ρ:=0). Three
  earlier rounds each caught a real test-construction gap (isoperimetry scale off by d; a
  seed-fragile RE partial verdict; an anti-corr span 8× < guard) — the D-suite worked.
- **carry_scope** (`results/carry_scope`): the stiffness metric = the L0/dc/ppl gated spectral
  completion (2 spikes); dense Q materialization matches the closed-form functional to
  < 1e-8; **k_stiff = 679** (top 679 of 2048 eigvecs hold 50% of tr(Q); eval_at_k banked). Q
  bank content-hashed. Roster (24), excluded_lt = [] (CARRY splits every 18×7 pair). Promoted
  spikes resolvable. Gate-0 reproduction target banked.
- **carry_offline** (`results/carry_offline`): all 9 cells built + strict-loaded + vision-tower
  leak-asserted on the REAL vqav2 FT; **stiff+flat ≡ ft to 2.2% rel** (bf16 cast noise, under
  the 5% gate); energy partition exact (stiff 519 + flat 956 = ft 1475; randA 489 + randB 986 =
  1475 per seed). Pre-registration datum (NOT a result — no behavior yet): the 679-dim stiff
  subspace captures ~35% of write energy, the 1369-dim flat complement ~65%, and random
  k_stiff subspaces ~33% ≈ chance (679/2048) — i.e. by ENERGY the write is not stiff-concentrated
  at this split. Whether it is stiff-concentrated by FUNCTION is exactly the Δcarry question.

**FREEZE executed** (`scripts/carry_do_freeze.py`): `carry_spec_frozen.md` = the authored spec
verbatim; sha256 recorded in `carry_freeze.json` for all 11 arms {gate0, l, p, n, c_assign,
c_disc, c_sealed, e, w2, d2, b2}; per-arm tags `carry-freeze-<arm>-2026-07-12` on the freeze
commit. No §0.5 amendments after this line. Every frozen-arm driver asserts the manifest sha
before launch and refuses on mismatch.

## E5 — 2026-07-13 — execution begins; Arm N(a,b) GREEN (offline leg)

Post-freeze execution, strict §9 order. Launched Gate-0 (GPU, preflight running) plus the two
gate-independent CPU legs in parallel: Arm N(a,b) and Arm D2.

**Arm N(a,b)** (`results/carry_n_ab`, green): the theorem ruler (F-N1 data banked) + the
isoperimetry diagnostics on banked PG1 activation rows (REGRAIN harvest, ~100k rows/site).

- **R-N(b) verdict: H_non-isoperimetric on EVERY population.** L0 all-rows: thin-shell
  CV ratio **62.8×** the Gaussian reference (Bubeck–Sellke 1/√(2d)), Lipschitz-functional
  **ĉ = 11.3** (both ≫ the 2× fail line). L0 text-only: CV 18.0×, ĉ 1.87. L14 all: CV 39.0×,
  ĉ 45.4. L14 text: CV 6.9×, ĉ 0.38. The massive-activation outlier coordinates (the sink
  channels) destroy thin-shell concentration exactly as S13.C1's "named threat to isoperimetry"
  anticipated. **Consequence:** the √d ≈ 45 Lipschitz worst/typical line is NOT binding for our
  witnesses — the premise it rests on fails on PG1 activations. P4 prediction (PG1 passes both
  diagnostics, med) is a **MISS**, and P5 (witnesses stay ≥ 10× above the binding 45× line,
  high — conditional on P4) is **VOID** by its own condition: with the line not binding there is
  nothing to sit above. This is a genuine finding — PG1's activation geometry violating S13's
  premise BOUNDS S13's applicability to transformer activations, and it is the honest reason the
  witness excess is not theorem-anchored. Text-only rows are markedly closer to isoperimetric
  than image+text (L14 text ĉ = 0.38 passes the tail leg; the CV still fails), localizing the
  violation to the multimodal/image residual — itself a lead.
- The ruler (F-N1) and ggn_gap_L0 are banked for the descriptive overlays.

Note: the isoperimetry diagnostics were the D-suite's two-sided design in action — the same
`lipschitz_tail_chat`/`thin_shell_cv` that PASS on synthetic Gaussian rows (D-suite) FAIL on
real PG1 rows. The instrument can report both.

## E6 — 2026-07-13 — Gate-0 GREEN (instrument certified)

`results/carry_gate0` (g6e.8xlarge; two prior small-instance attempts OOM'd streaming 4
datasets — all GPU arms pinned to the 128GB workhorse henceforth; one refcoco N_STREAM fix
2048→1500 since refcoco's eval split has 1975 unique items):

- **ppl anchor exact:** 22.42582860877315 = the invcore-FUNC ref to the digit; MQA (1 KV head),
  18L d=2048 all asserted.
- **swap-shell wiring preflight = PERFECT:** the banked COMWRITE vqav2 ft@0 cell (score 0.84583,
  n=800) reproduced at **delta 0.0** through the CARRY surgery pipeline (LOO bases at k*, full
  ΔW install). The instrument reproduces its own artifact bit-for-bit — R1 clean.
- **carry| re-salt audit:** agreement vs the comwrite| salt = 0.477 / 0.508 / 0.491 / 0.518
  across the 4 tasks — all inside (0.4, 0.6): the carry| discovery/sealed split is independent
  of COMWRITE's, no leakage.
- **γ-sink readout (S11/S17 on PG1):** the massive-activation channels are coords 738 (dominant),
  674, 604, 2015. |act| at coord 738: **472× at L0, 2976× at L9 (1106× the median), 2912 at L17**
  — the outlier grows with depth, peaking mid-stack. This is the S17 massive-activation / S11
  residual-sink structure, measured on PG1; it is the same object N(a,b) found breaks isoperimetry
  and the object Arm W2 will mean-substitute (S17's null). Sink layer for W2 = L9 (max ratio).

Firing Arm P (position-stratify the SPECTER spikes; strict order: P before C discovery).

## E7 — 2026-07-13 — Arm P GREEN: R-P = H_mixed (the dominant spikes are content-clean)

`results/carry_p` (green). Per-spike sink_frac (injection-side, A3 rule: L0 received-attention
≥ 10× uniform ∪ {pos0, BOS}), 8 promoted spikes ordered by λ:

| spike | mode | λ (q_full) | sink_frac | cross |
|---|---|---|---|---|
| #0 = u_dc | dc | 6.22e-5 | **0.060** | +0.241 |
| #1 | dc | 3.46e-5 | **0.105** | +0.206 |
| #2 | sin4 | 4.71e-5 | 0.046 | +0.028 |
| #3 | sin1 | 1.62e-5 | 0.520 | +0.113 |
| #4 | sin4 | 1.71e-5 | 0.402 | −0.016 |
| #5 | sin4 | 1.33e-5 | 0.827 | +0.018 |
| #6 | white | 1.16e-5 | 0.188 | −0.174 |
| #7 | white | 6.10e-6 | 0.847 | −0.054 |

**R-P verdict = H_mixed** (4/8 ≤ 0.3, threshold 6; 2/8 ≥ 0.7, threshold 4 — neither fires).
The per-spike map is the finding, and it is ORDERED by curvature: the **three highest-λ spikes
(u_dc #0, #1, #2 — including the exact u_dc vector SPECTER built its carrier analysis on) are
content-clean** (sink_frac ≤ 0.10), while the sink-loaded spikes (#5, #7 at 0.83/0.85) are the
weakest by curvature. So SPECTER's spike claims are NOT re-scoped where they matter — the
dominant curvature structure is content-positioned, not a sink artifact — but they are not
uniformly content-clean either. **P3 (≥6/8 sink_frac ≤ 0.3, med-high) is a MISS**, informatively:
the honest reading is a λ-graded map, not a wholesale verdict. This protects SPECTER's u_dc-based
readings (u_dc is content-positioned) while disclosing that the lower-curvature spikes ride the
sink. Loss-side attribution banked as the secondary diagnostic.

## E8 — 2026-07-13 — Arm D2 GREEN: R-D2 = H_full-FT-clean (S6 replicates; P12 HIT)

`results/carry_d2` (r7i CPU, ~1h; 24 FTs × 126 (L,t) residual-side Grams, top-10 ft vs full
base eigvecs). **R-D2 verdict = H_full-FT-clean:** median intruder count = 0 at EVERY ε ∈
{0.6, 0.7, 0.8, 0.9}. S6's central claim — full fine-tuning (unlike LoRA) introduces no intruder
dimensions — replicates on our 24-FT PG1 corpus: the post-FT top singular vectors align with the
pretrained frame. The conserved-core account gains an independent spectral witness. **P12 (near-
zero intruders, med-high) is a HIT.**

- Instrument validated by the null: the entry-shuffled base gives **10/10 intruders** at every
  ε (an unstructured base shares nothing with the ft vectors) vs the real bases' median 0 —
  the census cleanly separates structure from noise.
- Disclosed tail: per-FT intruder totals (summed over 126 (L,t)) have a right tail growing with
  the strictness of ε (max 47 at 0.6 → 434 at 0.9); a few FTs do introduce intruders at the
  strictest threshold, but the corpus MEDIAN is 0 throughout, so the median-based verdict is
  robust. (The tail FTs are candidates to cross-reference against U_unt's complement, per the
  H_intruders-present branch's note — but that branch did not fire.)

## E9 — 2026-07-13 — Arm C assignment GREEN; the frozen discovery/sealed split

`results/carry_c_assign` (green, g6e.8xlarge). Assignment battery: each of 24 FTs, full-write
(`ft`) swap-shell read on all 4 wired tasks (discovery half, 200 items), gain task := argmax|gain|.

- **18/24 range-pass** (full-write gain ≥ 3× its paired-item SE); range_finding = "sufficient".
  The 6 that FAIL are exactly the semantically-distant fine-tunes whose write does not transfer
  to any wired readout: refcoco-seg (−0.565), scicap (−0.565), nlvr2 (−0.465), screen2words
  (−0.215), rsvqa-hr (−0.075), rsvqa-lr (+0.049, just under 3×SE) — the A1 transfer-scope
  limitation, exactly as disclosed. These 6 sit in the sealed pool and will VOID at scoring
  (counted; 6 ≤ 9 so R-C VOID-range does NOT fire — 12 sealed FTs will score).
- **Assignment worked:** 18 FTs → textvqa (ANLS text-reading, the readout most sensitive to VL
  writes), the caption FTs coco35l/cococap → coco_captions (gain +0.71/+0.77), the range-failing
  ones → vqav2/refcoco (negative). The battery routed each write to the task it most affects.
- **FROZEN discovery (6, smallest |gain| among passing):** science-qa (+0.082), widgetcap
  (+0.130), aokvqa-mc (+0.175), ai2d (+0.178), tallyqa (+0.192), gqa (+0.192).
- **FROZEN sealed (18):** the remaining 18 (incl. the 6 range-failing).
- **Pre-registration datum (energy, not function):** stiff_energy_fraction = ‖P_stiff ΔW‖²/‖ΔW‖²
  is **0.339–0.381 (median 0.352) across all 24 FTs**, vs the 679/2048 = 0.332 chance floor —
  a ~6% relative enrichment, essentially chance. By ENERGY the writes are NOT stiff-concentrated
  and this is remarkably uniform. (Consistent with SPECTER R11's U_wr stiffness-QUANTILE 0.80
  only if the write sits in the moderately-stiff band, not the extreme-stiff top-679 — the two
  measure different things.) If function tracked energy, flat (65% of energy) would carry; the
  MDE tests whether it does. Prediction (P1) journaled at E10 BEFORE the sealed unblind.

Launching Arm C discovery (6 FTs, rule rehearsal; sealed prediction journaled after).

## E10 — 2026-07-13 — Arm C DISCOVERY read + SEALED PREDICTION (journaled BEFORE the sealed unblind, §9.3)

`results/carry_c_disc` (green), 6 discovery FTs, all range-passing. **R-C(disc) = H_partial,
Δcarry = +0.022, CI [−0.030, +0.131]** (covers 0). Per-FT (gain_frac = component gain / full
gain; randA = matched-rank random k_stiff projection, randB = its complement):

| FT | full gain | gf_stiff | gf_flat | randA_max | randB_max |
|---|---|---|---|---|---|
| science-qa | +0.082 | 0.306 | 0.306 | 0.122 | 0.571 |
| widgetcap | +0.130 | 0.256 | 0.269 | 0.231 | 0.654 |
| aokvqa-mc | +0.175 | 0.209 | 0.240 | 0.129 | 0.494 |
| ai2d | +0.178 | 0.281 | 0.444 | 0.172 | 0.604 |
| tallyqa | +0.192 | 0.556 | 0.656 | 0.331 | 0.977 |
| gqa | +0.192 | 0.815 | 0.756 | 0.526 | 1.038 |

**The substructure (the real finding, beyond the flat/stiff frozen thresholds):**
1. **Δcarry ≈ 0** in RAW gain-fraction terms — flat's slight edge (median 0.375 vs stiff 0.294)
   is a DIMENSION effect (flat = 1369 dims / 65% energy vs stiff 679 dims / 35%), not a
   functional one. So the frozen H_flat/H_stiff thresholds (|Δcarry| ≥ 0.2 AND median gf ≥ 0.6)
   are not met → H_partial (correct).
2. **Against matched-rank random nulls the axis is NOT symmetric:** `stiff_beats_band = TRUE`
   (stiff recovers more than a random 679-dim subspace) but `flat_beats_band = FALSE` (flat
   recovers LESS than a random 1369-dim subspace). The direction-specific carrying lives in the
   STIFF component; the flat component is functionally DEPLETED relative to its random match.
   The write is stiff-enriched in FUNCTION even though it is chance-level in ENERGY (E9) — the
   two-measurement reconciliation, now on the behavioural side.
3. **Non-additive:** gf_stiff + gf_flat ranges 0.45 (aokvqa-mc, subadditive — need both) to 1.57
   (gqa, superadditive — either half suffices). The stiff/flat decomposition is not a linear
   partition of the gain.

**SEALED PREDICTION (frozen before launching the sealed 18, no-rule-swap):**
- **P1 (primary):** the sealed R-C lands **H_partial**, Δcarry small and CI covering 0 (my
  authored P1 favourite "H_flat-carries Δcarry ≥ +0.3" is heading for a MISS — discovery says
  neither component dominates in raw terms). Credence high that it stays H_partial.
- **P2 (stability):** the discovery direction persists — sealed Δcarry ∈ roughly [−0.1, +0.15],
  `stiff_beats_band = TRUE`, `flat_beats_band = FALSE` on the ~12 scoring sealed FTs. Credence
  med-high.
- **Expected VOIDs:** 6 of the 18 sealed FTs (refcoco-seg, scicap, nlvr2, screen2words, rsvqa-hr,
  rsvqa-lr) fail the range guard on the sealed half too → ~12 scored, 6 VOID (≤ 9, so R-C
  VOID-range does NOT fire). Prediction: 5–7 VOID.

Launching Arm C SEALED (18 FTs, ONCE).

## E11 — 2026-07-13 — Arm C SEALED unblind: the MDE headline (R-C = H_partial, but the substructure is the finding)

`results/carry_c_sealed` (green, 18 FTs run once; 12 scored, 6 VOID = exactly the 6 predicted
range-failers). **R-C(sealed) = H_partial, Δcarry = +0.113, CI [+0.086, +0.161]** (excludes 0).
median gf_stiff 0.758, median gf_flat 0.890.

**The unanimous asymmetry (the real result, beyond the frozen H_flat/H_stiff thresholds):**
across ALL 12 scoring FTs, without exception —
- **`stiff_beats_band = TRUE` (12/12):** the stiff component recovers MORE gain than a matched-
  rank (679-dim) RANDOM subspace of Q's own eigenvectors.
- **`flat_beats_band = FALSE` (12/12):** the flat component recovers LESS gain than a matched-
  rank (1369-dim) random subspace.

So the **direction-specific carrying lives entirely in the stiff mass** — it is functionally
ENRICHED relative to a random subspace of the same rank — while the flat mass is functionally
DEPLETED relative to its random match. The raw Δcarry is only +0.113 (small, but significantly
positive) because flat holds 65 % of the write ENERGY vs stiff's 35 %, so flat's raw gain
fraction (0.89) still edges stiff's (0.76). The stiff DIRECTIONS matter functionally out of all
proportion to their energy. The frozen rule lands H_partial precisely because both directional
branches require a clause the data denies (H_flat needs flat to beat its band — it doesn't;
H_stiff needs Δcarry ≤ −0.2 — it's positive).

**This reconciles the program.** SPECTER R11 (writes concentrate in stiff DIRECTIONS, quantile
0.80) + CARRY E9 (writes are chance-level stiff by ENERGY, 0.35) + CARRY E11 (the stiff component
carries the direction-specific FUNCTION, 12/12) are one coherent picture: fine-tuning writes into
moderately-stiff directions that are energy-light but function-heavy, and the function rides those
stiff directions. **It BOUNDS S10:** Dom-SGD showed the top-curvature component carries zero
function PER STEP; on ACCUMULATED fine-tune deltas the stiff component carries MORE than random,
not zero — S10's per-step lesson does not transfer to accumulated writes (the S10.C0/C3 transfer
caveat, now empirically settled on the falsifying side).

**Unblind vs the E10 sealed prediction:**
- **P1 (authored favourite H_flat-carries, Δcarry ≥ +0.3): MISS — killed.** Δcarry is +0.113,
  small and positive, and flat does NOT beat its band. My favourite is dead at its own named
  killer. The E10 hedge ("H_partial, CI covering 0") is half-right: H_partial ✓ but the CI
  EXCLUDES 0 (the energy imbalance makes flat's raw gain-fraction significantly higher) — that
  part of the hedge is a MISS too. Reported plainly.
- **P2 (stability): HIT.** stiff_beats_band TRUE, flat_beats_band FALSE (both persisted discovery
  → sealed exactly), Δcarry +0.113 ∈ the predicted [−0.1, +0.15]. The discovery substructure
  replicated on the sealed half unanimously.
- **VOIDs: 6 (predicted 5–7): HIT.**

**IFF-bar read (not forced):** the substructure is predictive (stiff enrichment is 12/12,
sealed) and novel (it bounds S10 on accumulated writes; the energy-vs-function dissociation is
new) — but the stiff subspace is 679-dim (a third of the model), NOT a compact handle, so
"protect the stiff directions" is a transfer rule to TEST, not a cheap practical win. Likely
DIAGNOSTIC at the predictive∧novel∧practical bar; a genuine mechanism finding regardless. The
per-FT residual decomposition (the non-additivity, gf_stiff+gf_flat ∈ [0.45, 1.6]) is banked as
the successor's object.

## E12 — 2026-07-13 — Arm E GREEN: R-E = H_families-escape (the operator does NOT unify error families; but the literature picture replicates)

`results/carry_e` (green after 2 driver fixes: CS.GRAIN_DICTS_L0 was undefined; BC.hook_at is
itself a @contextmanager, not a removable handle). Predictions journaled in
`pre_unblind_e.json` BEFORE the battery (§9.3). 8 families at L0, headline amplitude 0.8×rms.

| family | q_pred (operator) | spike_align | damage log(1+Δppl) | Lᵖ exp |
|---|---|---|---|---|
| quant (coherent) | 2.67e-4 | 0.0017 | **0.453** (most benign) | — (non-mono) |
| rotated_error | 2.25e-4 | 0.0009 | 0.577 | 1.07 |
| quant_incoherent | 3.88e-4 | 0.0012 | 0.680 | 1.16 |
| quant_signflip | 2.65e-4 | 0.0018 | 0.913 | 1.5 |
| sae_error | 1.45e-4 | 0.0008 | 1.351 | 0.0 (fixed, not amp-scaled) |
| quant_perm | 2.71e-4 | 0.0017 | 2.024 | **2.60** |
| quant_qshuffle | 2.65e-4 | 0.0018 | 2.648 | **2.52** |
| gaussian_iid | **4.63e-3** | 0.0009 | **8.340** (most malignant) | 1.78 |

**R-E = H_families-escape, ρ = 0.238** (< 0.5), span 18.4×, shuffle p-value 0.29. The measured
operator does NOT govern structured-error benignity. It gets the ONE outlier right — gaussian_iid
has 18× the q_pred of the structured families and IS the most damaging (8.34) — but across the
structured (quant-variant) families q_pred is nearly CONSTANT (~2.6e-4) while measured damage
spans 0.45→2.65, so the operator cannot order them. This is the strongest possible scoping of the
SPECTER atlas: the operator predicts sealed-cell damage (SPECTER R12, Δρ +0.65) but does NOT
predict which structured errors are benign.

**And it is exactly the bound S3 predicts.** The qualitative literature picture REPLICATES on PG1:
coherent quantization is the most benign corruption (0.45); DECOHERING it (permute/shuffle) makes
it 4–6× worse (2.0/2.65) with **super-quadratic growth (Lᵖ 2.6 / 2.52 > 2)**; SAE reconstruction
error is malignant relative to its matched norm (1.35, S14). The decohered/feature-structured
families are p>2 — beyond the quadratic operator's reach (S3.C3: "for p=2 the response is a
quadratic form … which cannot privilege the many feature directions superposition requires; p>2
lifts this constraint"). So the operator escapes NOT because it is wrong but because
structured-error benignity is a super-quadratic phenomenon a quadratic form cannot see. **P8
(H_operator-unifies, ρ ≥ 0.8, quantization-benign-because-low-spike-alignment): MISS** — spike
alignment is uniformly ~0.001, it differentiates nothing.

**QuaRot sub-row (S18): incoherence-processing INCREASED quantization damage** (raw 0.453 →
incoherent 0.680, reduction −0.227). **P9 (incoherence reduces damage): MISS** — the opposite of
S18's weight-quantization benefit, applied to ACTIVATION quantization error on the multimodal
forward. A cross-domain datum: Hadamard-rotating the error into the incoherent frame makes it
MORE damaging here, reported against S18's mechanism.

Launching Arm W2 (sink/gauge controls + the Hadamard rotation certificate).

## E13 — 2026-07-13 — Arm W2 GREEN: rotation certificate PASSES (A4 validated); S17 direction holds, S16 confirmed

`results/carry_w2` (green after 3 driver fixes: hook_at-as-contextmanager; S17-faithful
mean-substitution targeting the MASSIVE POSITIONS with the massive-value mean, not a global
across-position mean; image-token preservation in random_token). Sink layer L9 (max
max/median ratio), coords [738, 674, 2015, 604, 50, 1699, 1967, 1741].

**Rotation gauge certificate (A4) = H_instrument-certified.** On the SAME fp32 model, unrotated
vs Hadamard-rotated-after-(1+γ)-fold: u_dc quadform 6.61e-5 → 6.61e-5 (**rel 3.57e-6**), full
blank-image ppl 2.99 → 2.99 (**rel 4.0e-9**). The gauge is function-preserving to fp tolerance —
S18's computational invariance applies to Gemma's (1+γ) RMSNorm ONCE the scale is folded into
adjacent weights (exactly what Arm L verified verbatim in S18 §3.4), on the full multimodal
model end-to-end. The D-suite's tiny-block proof scales. **P11 (covariance check passes at fp
tolerance): HIT.**

**Sink triple (S17's exact null, now faithful):** mean-substitution of the massive activations
with their massive-value mean is **near-harmless** — ppl −0.411, VQA +0.002 (no change) — while
zeroing them craters VQA (**dvqa −0.565** = to the floor) at ppl +1.150, and rms-preserving
+0.981. So S17's central pattern (mean-substitution ≈ identity, zeroing harmful) REPRODUCES on
PG1 in DIRECTION, most cleanly on VQA. But the frozen H_constant-bias rule (|mean-sub| ≤ 2× band
AND zero ≥ 10× band) lands **H_deviates**: the seed band (mean-sub of matched random small
coords) is tiny (0.0276), so the small sink mean-sub residual (0.411) is 14.9× it — above the 2×
ceiling — even though it is negligible in absolute ppl terms. zero/band = 41.7 (≥ 10× ✓).
**P10 (H_constant-bias reproduces, high): MISS on the strict threshold**, but S17's qualitative
finding holds (mean-substitution near-harmless); the quantitative difference is that PG1's sink
at L9 is MILDER than S17's LLaMA — zeroing costs only +1.15 ppl (VQA-fatal but not ppl-fatal),
not the inf-ppl obliteration S17 reports. A cross-architecture datum, reported.

**Random-token persistence (S16) = confirmed input-agnostic.** The massive activation at the
sink coords is present — indeed 3.2× LARGER — on uniform-random text tokens (magnitude 9632 vs
2964 on real text). The sink is a content-free structural feature, present on nonsense input,
exactly S16's finding.

Launching Arm N(c,d) (sink-head QK curvature S23; GGN vs full-Hessian S24).

## E14 — 2026-07-13 — Arm N(c,d) GREEN: no ≥90%-sink heads (S23 VOID, measured); GGN≈0.76×Hessian (P7 hit)

`results/carry_n_cd` (green after 2 driver fixes: hf_online_setup() missing; sink mask device
mismatch vs CPU-stored attentions). 144 heads censused (18L × 8h).

**R-N(c) = VOID-no-sink-heads (a MEASURED negative, not an absence).** Max attention-to-sink
fraction across all 144 heads = **0.528** (median 0.214); NONE reach the ≥ 0.9 sink-head
threshold. PaliGemma's prefix-LM attends BIDIRECTIONALLY over the 256 image + prompt tokens, so
attention never concentrates ≥ 90% on a single sink position — unlike the causal-LM sink S23/S21
analyze. So S23's one-hot-collapse prediction has no test bed here, and CARRY measures exactly
WHY: this is the causal-vs-prefix transfer caveat Arm L flagged for S21/S23, now quantified (the
most sink-focused head, L3h4, attends 0.53 to sink, not ~1.0). The head census ships as the
deliverable. P6 (sink-heads ≤ 0.1× median QK curvature) is therefore UNTESTABLE on this
architecture (VOID), reported as such; the QK curvatures are uniformly tiny (~1e-8, median
9.5e-9) with no strong sink dependence.

**R-N(d) = descriptive, GGN/Hessian top-eigenpair ratio = 0.759.** top-eig(GGN) = 6.18e-5,
top-eig(full Hessian) = 8.14e-5 (matrix-free Lanczos m=24 on each at L0/dc). The GGN
UNDERESTIMATES the top Hessian eigenvalue by 1.3× — a modest 24% gap, so the GGN is a reasonable
proxy for the top Hessian eigenvalue on this stack (the SPECTER operator, being GGN, is not badly
off at the top). **P7 (GGN underestimates by ≤ 2×, med): HIT.** The banked per-probe SPECTER
ggn_gap_L0 (small, mixed-sign) is consistent.

Launching Arm B2 (κ-bridge + targeted witness) — the last arm, protected curiosity slice.

## E15 — 2026-07-13 — Arm B2 GREEN: κ-bridge traces S2's concentration profile; targeted witness installs (P14+P15 HIT)

`results/carry_b2` (green; a duplicate instance from an exhausted-retry-loop race was killed,
one clean run kept). The protected curiosity slice, both legs landed.

**κ-bridge (S2's graded family δ ∝ z + κ·ŵ, damage vs E[cos θ] = κ/√(D+κ²)):**

| κ | E[cos θ] | log(1+Δppl) |
|---|---|---|
| 0 (pure noise) | 0.000 | +0.5 |
| 11.3 (√D/4) | 0.243 | +4.4 |
| 22.6 (√D/2) | 0.447 | +263 |
| 45.3 (= √D) | 0.707 | +1121 |
| 90.5 | 0.894 | +1322 |
| 181 (4√D) | 0.970 | +1373 |
| ∞ (witness) | 1.000 | +1391 |

**P14 (damage near-noise until κ ≈ √D, then steep): HIT.** Matched-energy noise is benign
(+0.5); damage stays < 5 log-units until alignment reaches E[cos] ≈ 0.45 (κ ≈ √D/2), then rises
two orders of magnitude between κ = 22.6 and √D and saturates toward the witness. The graded path
from typical to worst-case is exactly S2's concentration profile — you must align to ~√D scale
before the worst case is reachable. This is the missing middle S2 said our two-endpoint (typical
vs witness) picture lacked, now measured in activation space.

**Targeted witness (P15): HIT.** Coherent ascent (specter_h loop shape) minimizing the
teacher-forced CE of "yes" drove yes-CE → 0.001 and the found direction, installed at matched
per-token energy (eps_abs 20.78), **doubles the VQA "yes"-rate: 0.43 vs base 0.22 and matched-
norm random null ~0.217** (3 draws [0.205, 0.195, 0.25]), at modest collateral (+1.575 ppl). A
named competing behaviour installs at matched norm, decisively above the null — the activation
space is steerable to a targeted output, not just damageable.

**ALL 8 ARMS COMPLETE.** Prediction tally: 8 HIT (P2, P7, P11, P12, P13, P14, P15, P16), 6 MISS
(P1, P3, P4, P8, P9, P10), 2 VOID (P5, P6). The authored favourite P1 (H_flat-carries) died at
its named killer; the miss rate is the no-favorite-confirmation creed operating under load.
Next: critic fold, post-critic figure regeneration, RESEARCH_INDEX + README.

## E16 — 2026-07-13 — critic fold + result-doc R12/grid; the headline survived its sharpest attack

Independent critic (`2026-07-12_carry_critic.md`): **13 CONFIRMED-OK, 2 minor number ERRORs, 1
framing OVERCLAIM** — every R1–R11 headline reproduces from its S3 artifact.

- **The MDE headline survived the sharpest attack.** The critic independently recomputed the
  randA/randB rank-asymmetry concern: it does NOT undermine "stiff functionally enriched." Each
  comparison is internally rank-matched (stiff 679 vs randA 679; flat 1369 vs randB 1369); the
  ~2% energy imbalance works AGAINST the flat-depletion finding, not for it; stiff > randA and
  flat < randB are logically dual. Hard checks: "12/12 unanimous" is EXACTLY true (stiff beats
  even randA_MIN 12/12 — no max-cherry-pick); flat is below randB median 11/12 and below randB
  min 9/12 — the depletion is genuine.
- **Folded (post-critic regeneration):** (1) R1 "472× the L0 median" was the ABSOLUTE activation;
  corrected to "472 (35.8× the L0 median)" — the L9 1106× IS a median-ratio, so the sentence was
  internally inconsistent. (2) R4 "top-3 spikes sink_frac ≤ 0.10" → "≤ 0.11" (one is 0.105).
  (3) "bounds S10" softened to "same-spirit accumulated-writes counterpoint" with the explicit
  weight-Hessian-vs-activation-GN space caveat (R8 bridges GN/Hessian only at the top eigenpair
  in activation space, ratio 0.76 — related but not identical objects). Journal entries E6 (472×)
  and E11 (bounds-S10) are append-only history; the corrections live in the result doc.
- Result doc R12 (B2) + the full §11 grid filled: 8 HIT / 6 MISS / 2 VOID.

Remaining: post-critic figure regeneration, RESEARCH_INDEX + README.
