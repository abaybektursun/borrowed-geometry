# COMWRITE — naming the common write: what every fine-tune writes, and what it carries (pre-registration)

> **Instrument note (added 2026-09-03, applies to every blank-image MMLU number below).** The blank-image
> letter readout scores an off-format token surface in the VLM shell: the PaliGemma processor appends a
> newline after `Answer:`, so the model answers with the no-space letter while the readout asks for the
> space-prefixed one. Re-measured on both surfaces on the same items, the accuracies are identical (the
> four-way ranking is surface-invariant) and the pipeline reproduces the banked per-item vectors exactly,
> so **no number here changes and nothing here is retracted**. One caveat does apply to interpretation:
> the blank-image shell itself costs the healthy model about 0.16 MMLU accuracy against a text-only
> forward (0.579 → 0.421), so a shell baseline is not the model's unconstrained ability. Full account:
> `studies/lineage/2026-09-03_INSTRUMENT_INCIDENT.md`; statuses: `studies/lineage/CLAIMS_LEDGER.md`.

## §0 Status + provenance

**Status:** PRE-FREEZE pre-registration. COMWRITE is the GAUGE successor that characterizes the one
real structure GAUGE confirmed out-of-sample: the shared ΔW component every PG1 fine-tune writes
into. The program is **exploratory-first on identity, confirmatory on the decomposition contrast**
(the sealed item-half discipline below); no claim is asserted at the predictive ∧ novel ∧ practical
bar unless its confirmatory leg lands. Three arms freeze separately as
`comwrite-<arm>-freeze-<date>` + SHA + UTC (A = anatomy, B = decomposition, C = write-channel);
authoring is this document; execution is fully autonomous downstream (all forks pre-resolved, §10).

**The object (defined once).** For matrix type t ∈ {q,k,v,o,gate,up,down} and layer L ∈ 0..17 of the
PG1 (`google/paligemma-3b-pt-224`) decoder, with ΔWᵢ = W_ftᵢ − W_PG1 over the 24-FT family:
**U_wr(L,t;k)** = the top-k eigenvectors of the per-FT-unit-Frobenius consensus Gram on the
**residual-facing (d=2048) side** of the matrix — the input side for q/k/v/gate/up, the output side
for o/down. The right-side Gram is *exactly* `invariant_core._consensus_gram`'s matrix; U_wr is the
**top**-k mirror of `U_unt`'s bottom-k. invariant_core computed this top-k "for context" with a null
band and never verdicted or causally tested it — COMWRITE is that test.

**Lineage + firewall.** Every NEW number is Gemma-1 (18L, d=2048; PG1 + the 24-FT roster + the π0
hop). Gemma-2 enters only as by-analogy verdict labels. Retirement compliance: no contrast on the
retired Gemma-2 deletion object.

**Parents (verified at their tags at freeze; no number quoted from prose):**
- **GAUGE** `2026-07-05_gauge_results.md` @ PR #95 merge (`b7b1cd4`), tags
  `gauge-cs-freeze2-2026-07-05` etc. — the sealed out-of-sample consensus-concentration existence
  proof (R4), the reproducible top-subspaces (R2), the star-topology reading of the ultrametricity
  (R3 + its open caveat), the 24-FT roster + sha1 12/12 split convention. Artifacts
  `s3://pg-lineage-769063704696/results/gauge_{full,cs_sealed}/out/`.
- **invariant_core (+FUNC)** `2026-06-13/18_*` — the consensus-Gram instrument, the top-k
  "reported for context" eigen-summary + its Haar null band, `U_unt`, the blank-image wikitext ppl
  instrument (eager; base-ppl gate value recomputed from its artifact, tol per `inherit_gate0.py`).
- **forgetting_locus** `2026-06-18_forgetting_locus_result.md` — COMPLEMENT-LOCUS: VL fine-tuning
  catastrophically damages general LM competence, and the damage lives largely OUTSIDE q/k
  (v/o/MLP/embeddings) — the prior that motivates H_damage-carrier and the all-7-types scope.
- **ENDOW** `2026-07-03_endow_program_result.md` — J3 (the robot hop writes into every conserved
  core LESS than chance — U_wr's hop row is its companion), R/R4b (reachability holistic; the
  UNT-cell precedent for "a named subspace tested in the reachability currency"), the transplant
  builder + swapback-forward surgery path, the powered relearn-probe conditions.
- **XGEN** `xgen_install_fperp.py::build_before_after_pg1` — the PG1-decoder-surgery-inside-the-
  full-multimodal-model precedent (Arm B's forward path).
- **INHERIT** `2026-07-02_inherit_{spec,result}.md` — the PG1 eval harness (`inherit_pg1.eval_pg1`:
  VQAv2 soft-acc + COCO CIDEr + scramble floor + `ppl_gate`), the item-level sha1 split convention.
  COMWRITE does **not** touch INHERIT's or ENDOW's sealed halves (its own item seals are fresh,
  §2).
- **TRAINSCAFFOLD (by-analogy, label only)** — the identification lesson: "can-it-learn" probes
  need held-out generalization readouts; and the `project_grad`-per-step training precedent
  (`trainscaffold_reach.py`, Gemma-1 code).
- **RELAW / SAV-C** — `relaw.project_grad` (:121), the frozen relearn-probe configuration surfaces
  (`savb_unit.py`, budgets read from the ENDOW-R artifacts).

**Provenance rule.** This document contains no baseline numbers. Every dependent quantity (GAUGE's
sealed excesses, the invcore ppl gate value, ENDOW-R's probe budget/config, eval floors) is
recomputed from its artifact at freeze/run; the selection rules are frozen here.

**Branch base.** Executor branches a fresh worktree from the `main` tip (GAUGE merged at PR #95;
all REUSED surfaces live there — re-verified at Gate-0). Never the shared main worktree.

---

## §1 Question, hypotheses, falsification, MDE

**Mission tie-in.** The program's directive is to name latent structures that have no name. It has
named what fine-tuning refuses to touch (`U_unt` — position/addressing, conserved, special,
load-bearing). GAUGE proved its mirror exists: a common subspace every fine-tune writes into,
out-of-sample stable. What that subspace *carries* is unnamed. COMWRITE names it — and the name is
the verdict, not a metaphor: each candidate identity below is a hypothesis with a killer.

**The decision informed.** If the common write carries the collateral damage separably from task
content, post-hoc surgery (subtract the shared component) is a candidate *fine-tune-without-
forgetting* recipe — a practical leg. If it is the base model's preferred adaptation channel,
constrained low-rank fine-tuning in a family-derived universal basis is a candidate recipe, and the
"endowment" gains a second named primitive. If it is inert energy, "energy ≠ function" extends to
the family level and merging-style shared-component methods lose their mechanistic justification on
this class of model. Every branch changes what the program funds next.

**Identity hypotheses (Arm B adjudicates; mutually exclusive as primary labels, graded mixtures
reported as the measured pattern):**

- **H_interface** — U_wr carries the shared task-format / VL-interface re-pricing (all 24 tasks are
  short-answer/caption VL tasks). Signature: base+shared moves format/collateral texture and
  cross-task NLL, adds no donor-task score beyond nulls.
- **H_shared-skill** — U_wr carries common VL competence. Signature: base+shared *improves*
  held-out cross-task scores beyond the equal-k/energy-matched nulls.
- **H_damage-carrier** — U_wr carries the general-LM damage (the forgetting_locus complement made
  concrete). Signature: base+shared reproduces a large fraction of the FT's blank-image ppl
  degradation; base+residual keeps donor-task score with materially less damage.
- **H_inert** (the boring one) — U_wr is high-energy but functionally inert (optimizer/dynamics
  residue; the W12 energy≠function pattern at family level). Signature: base+shared ≈ base on all
  three readout families despite carrying the plurality of ΔW energy.
- **H_entangled** — the LATABLATE pattern in weight space: neither part functions alone; the
  interaction term dominates. Signature: base+shared ≈ base+residual ≈ base while FT ≠ base.

**Origin axis (Arm A + C; orthogonal to identity, separately adjudicated):**
- **H_base-channel** — U_wr is a property of the pretrained base (geometry-funneled writing): the
  π0 hop concentrates in it, base-geometry overlap is high, and training constrained INTO it is
  near-unimpaired (C). 
- **H_family-specific** — U_wr is a property of the VL task family: the hop row and base-overlap
  sit at chance; constrained-into training is no better than random-k.

**Structure gate (Arm A, descriptive but frozen):** **H_star-rank1** — U_wr is ≈ the family-mean
direction (rank-1 star). Adjudicated by the mean-direction cosine + the sealed-concentration rank
ladder + the residual-family tree statistic. If H_star-rank1 holds, Arms B/C interpret U_wr at k=1
alongside the k-grid (the object is one direction, and the spec's language downgrades "subspace" to
"direction" — a naming correction, not a failure).

**Falsification table (the lesson each branch teaches):**

| hypothesis | killed by | if it lands, we learn |
|---|---|---|
| H_interface | no generic movement from base+shared beyond nulls | the common write is not the format story |
| H_shared-skill | no cross-task score gain beyond nulls | no "general VQA vector" hides in the commons |
| H_damage-carrier | base+shared ppl ≈ base ppl (within δ_ppl), or residual loses the task | forgetting is not carried by the common write — the damage is task-idiosyncratic after all |
| H_inert | any readout family moves beyond its null band | family-level energy is functional — energy≠function does NOT extend to the commons |
| H_entangled | either single part reproduces its readout family | weight-space additivity holds for this decomposition |
| H_base-channel | hop row at chance AND into-U_wr ≈ into-random (C) | the channel is family residue, not base geometry |
| H_star-rank1 | mean-cos low, k-ladder concentration grows past k=1, residual family stays tree-like | the commons is a genuine multi-dim subspace |

**MDE.** Arm B's four-cell decomposition on ONE donor (vqav2), k = k* from the discovery ladder,
three readout families (donor score, one cross-task score, blank-image ppl). The four cells force
different identity labels by the frozen pattern rules (§5.4) — the cheapest observation whose
alternative outcomes force different conclusions. Everything else (more donors, ladder, arms A/C)
is corroboration and origin.

**Pre-mortem (folded in, responses frozen in §10):** (i) surgery breaks the forward for boring
reasons (precision/key mismatch) → fp32 surgery on state-dicts + the base-ppl and identity-cell
gates before any contrast; (ii) FT ppl damage saturates the ppl instrument (forgetting_locus saw
4-digit ppl) → the damage variable is log₁₀-ppl with a frozen cap, and a recognition-style
collateral is reported alongside; (iii) donor evals lack dynamic range (FT ≈ base on its own task
score) → Gate-0 range check per donor, donors failing it are swapped from the frozen backup list;
(iv) the consensus basis at LOO-23 differs materially from the banked disc-12 basis → Arm A
reports the LOO↔disc-12 subspace overlap; interpretation binds to the LOO basis (the one with no
leakage); (v) constrained-training cells all floor (probe too hard) → C's instrument gate
(unconstrained must clear the ENDOW-R-read reference band) fires INSTRUMENT-NULL before verdicts.

---

## §2 Shared discipline

- **Roster + weight stream.** The frozen 24-FT roster (GAUGE convention, explicit `--ft-tasks`),
  SHA-pinned, streamed and differenced fp64 per the invariant_core two-pass pattern.
- **LOO discipline (weight-space).** For donor i, U_wr is estimated from the other 23 FTs. No
  statistic interpreting donor i ever uses a basis its own ΔW entered.
- **Item seals (behavior-space).** Every eval readout uses item-level sha1 discovery/confirmation
  halves, fresh to COMWRITE (never INHERIT's or ENDOW's seals). Discovery calibrates thresholds and
  selects k*; the sealed half is touched once per promoted family under BH-FDR (q=0.10).
- **Null discipline.** Decisive null everywhere: **equal-k random subspace scaled to match the
  captured/removed ΔW energy** (energy-matched); equal-k random unscaled = artifact gate; shuffle
  (U_wr layer-rolled) = structure control; identity (k=0) = harness inertness; ≥3 draws, bands not
  best draws. Thresholds calibrated on control cells before any real contrast (δ_task, δ_ppl,
  δ_wr per readout, recorded in the journal pre-unblind).
- **Surgery convention (frozen).** P_wr projects on the residual-facing side:
  ΔW′ = ΔW·(V_kV_kᵀ) for q/k/v/gate/up; ΔW′ = (U_kU_kᵀ)·ΔW for o/down. Applied at all 18 layers ×
  all 7 types simultaneously (the full common write); the attention-only and MLP-only partial
  surgeries are Arm B's location sub-arm. Surgery in fp32 on state-dicts, cast to bf16 after
  (endow_transplant precedent). Dry-run asserts idempotence, energy-capture bookkeeping, and
  exact key/shape preservation (18×7).
- **ppl instrument.** Blank-image wikitext, eager attention, base-ppl gate vs the invcore-FUNC
  artifact value (tol per `inherit_gate0.py` convention) before any surgical cell is read.
- **Compute.** `pg` launcher; CPU (r7i, `--no-weights`) for all Arm-A weight-space work; GPU
  (p5.4xlarge first, g6e fallback) for B/C; offline gates before GPU; nothing local; zero idle.
- **Journal.** `2026-07-05_comwrite_journal.md` opened at first freeze; appended every milestone;
  §12 predictions re-affirmed before each unblind. Critic-before-belief; post-critic figure
  regeneration; no post-unblind rule swap; RESEARCH_INDEX + READMEs updated in the closeout commit.

---

## §3 Estimand (ICH E9) + instrument identity

- **Population.** (B) PG1-family eval items per donor task, item-level sha1 halves; unit = item,
  key = content hash. (A) the 24-FT ΔW family + the π0-hop ΔW (per-matrix). (C) the frozen relearn
  eval set (read from the ENDOW-R/SAV artifacts), its banked halves.
- **Contrast.** (B) the four-cell decomposition {base, base+P_wr(ΔW), base+(ΔW−P_wr(ΔW)), FT} plus
  nulls, per donor × k. (A) U_wr structure/origin/hop statistics vs Haar/permutation nulls. (C)
  relearn savings under gradient projection {into-U_wr(k), off-U_wr(k), into-random(k)×3,
  unconstrained}.
- **Variables.** Donor/cross-task scores (VQAv2 soft-acc; TextVQA ANLS; COCO CIDEr-D — per the
  wired evaluators); damage = log₁₀ blank-image wikitext ppl (frozen cap at the dead-model
  reference); (C) held-out best-checkpoint relearn score (never final-step).
- **Intercurrent events.** Any surgical model failing the base-ppl/identity gate → cell VOID +
  halt-and-document (never silently reported); eval generation failure → fail-loud, one resume,
  then FAILED cell.
- **Summary measures.** (B) per-cell effect vs its null band with per-item bootstrap 95% CI; the
  **interaction term** I = [S(+shared) + S(+residual)] − [S(base) + S(FT)] per readout family with
  bootstrap CI; BH within the promoted sealed family. (A) overlap/write-fraction excess over the
  matched floor, bootstrap over FTs/layers. (C) savings G(cell) vs reference with item CI + seed
  band (≥2 seeds on promoted cells).

**Instrument identity (each line re-grepped at freeze):** consensus Gram + eigendecomposition —
`invariant_core.py::_consensus_gram/_bottom_topk_eigs/_haar_gram/_null_band` + `gauge_cs.py::
consensus_bases/coeffs` (REUSED; NEW: the o/down output-side Gram variant, small). Surgery —
`endow_transplant.py::projector_from_basis/build_cell` patterns (REUSED) + **NEW**
`comwrite_surgery.py` pure builder (LOO basis → projected state-dict; tiny-tensor suite). Forward +
eval — `inherit_pg1.py::load_pg1/eval_pg1/ppl_gate` + `battery_tasks/projector_ablation::
build_tasks` (TEXTVQA/COCO) + the `build_before_after_pg1` decoder-replacement pattern (REUSED).
Write-fraction — `reuse_estimators.py::reuse_stats/rho_*/haar_null` (REUSED); hop accessor —
`pi0_port.py::remap_backbone_lm/decoder_matrices` (REUSED). Constrained training —
`relaw.py::project_grad` + the `trainscaffold_reach` per-step projection pattern + the ENDOW-R
relearn harness (`savb_unit`/`endow_r_r0` surfaces) (REUSED; NEW: consensus-basis wiring + the
into/off cell driver). Tree statistic — `gauge_tree.py` (REUSED for the residual-family row).

---

## §4 Arm A — anatomy: structure, origin, and the hop (CPU, runs first)

One streaming pass over the 24 ΔW (+ the π0-hop ΔW), fp64, r7i:

- **A1 structure.** Per (L,t): consensus eigenvalue profile (top-k share of trace vs the banked
  Haar band — the invariant_core "context" numbers, now verdicted); cos(top-1 eigvec,
  family-mean-ΔW direction); LOO stability (mean pairwise principal-angle overlap of the 24 LOO
  bases at k=16, vs Haar floor); LOO↔disc-12 overlap (pre-mortem iv).
- **A2 star test (closes GAUGE-R3's caveat).** Recompute the GAUGE-TREE CCC + triple statistic on
  the **residual family** {ΔWᵢ − P_wr(ΔWᵢ)} (LOO per FT), same nulls. Frozen rule: if residual CCC
  falls inside the null band, the family's tree-likeness was the star around U_wr
  (H_star-topology CONFIRMED, R3 re-scoped); if it survives, hierarchical structure exists beyond
  the commons (a new exploratory object, logged).
- **A3 rank ladder.** Sealed-half (the GAUGE 12/12 FT split) concentration excess at
  k ∈ {1,2,4,8,16,32,64,128} — where does out-of-sample concentration saturate? Feeds k* selection
  (B) and H_star-rank1.
- **A4 origin (geometry).** Overlap(U_wr(L,t;k), top-r SVD subspace of W_PG1(L,t)) and of
  W_gemma-2b(L,t) (both free, CPU) vs the Haar floor — is the write channel the base's high-σ
  geometry?
- **A5 the hop row (ENDOW-J3's companion).** Write-fraction of ΔW_hop = π0 − PG1 into U_wr(k) vs
  matched-random span (reuse_estimators convention, layer-bootstrap). Frozen readings: above-chance
  → the robot hop rides the same channel (H_base-channel evidence, and a sharp contrast with its
  *avoidance* of U_unt); at/below chance → the channel is VL-family-specific. Exploratory row
  (n=1 hop), labeled as such.

Arm-A outputs no behavioral claims; its frozen rules gate labels only (star / rank / origin /
hop-concentration), each vs its matched null.

---

## §5 Arm B — the decomposition (the MDE + identity adjudication; GPU eval-only)

### §5.1 Design

- **Donors (frozen roster + backup).** Primary: `vqav2` (soft-acc), `textvqa` (ANLS), `cococap`
  (CIDEr-D) — the three roster FTs whose evals are wired today. Backup (swap-in on a Gate-0
  dynamic-range failure): `coco35l` (CIDEr), `refcoco-seg` (only if the RefCOCO evaluator is
  verified compatible with the -seg output format at Gate-0; else never). Building a new task
  evaluator is out of scope (frozen).
- **Cells per donor.** {base; FT; base+shared(k) for k in the ladder; base+residual(k*);
  em-random(k*)×3; random(k*)×1; shuffle(k*)×1; identity(k=0)} — the full ladder on `vqav2` only;
  `textvqa`/`cococap` run {base, FT, ±shared(k*), ±residual(k*), em-random×3}. k* = the smallest k
  where A3's sealed concentration reaches ≥90% of its k=128 value (frozen selector; recorded
  pre-unblind).
- **Readout families per cell.** (i) donor-task score; (ii) cross-task scores (the other two
  donors' tasks — is the shared part's effect task-general?); (iii) damage = log₁₀ blank-image
  ppl; (iv) descriptive collateral (answer-length/format distribution shift), no verdict weight.
- **Location sub-arm** (one donor, k*): attention-only vs MLP-only vs v/o-only surgery — does the
  identity verdict localize by matrix-type group (the forgetting_locus complement made causal)?
- **Discovery→confirmation.** All cells run on discovery items; the promoted set (the cells the
  §5.4 pattern rules need, ≤8) re-runs once on the sealed item half under BH.

### §5.2 Controls

| control | construction | gates |
|---|---|---|
| identity (k=0) | surgery pipeline with empty projector | harness inert; base-ppl gate passes |
| FT + base anchors | unmodified endpoints | dynamic range per donor (Gate-0) |
| em-random (decisive) | equal-k random span, scaled to donor ΔW's captured energy | direction-specificity of every effect |
| random-k | unscaled | any-projection artifact |
| shuffle | U_wr rolled across layers | layer-structure specificity |
| scramble floor | `eval_pg1(scramble_seed≠None)` | task-score floor reference |
| ppl wiring | base-ppl vs invcore artifact ± tol | damage instrument wired |
| seed/draw | ≥3 em-random draws | band, not best draw |

### §5.3 Frozen decision rules (pattern → identity label)

With δ_task, δ_ppl calibrated on discovery control cells (identity + em-random bands) and
D_ppl(cell) = capped-log-ppl(cell) − capped-log-ppl(base), F_ppl = D_ppl(FT):

- **damage-carried** := D_ppl(base+shared) ≥ 0.5·F_ppl AND exceeds the em-random band.
- **task-carried-by-residual** := donor score(base+residual) − score(base) ≥ 0.5·[score(FT) −
  score(base)] AND exceeds the em-random band.
- **generic-movement** := any cross-task score or NLL shift from base+shared beyond its band.
- **H_damage-carrier** iff damage-carried ∧ task-carried-by-residual (the separable practical
  branch: flag the surgery recipe for an immediate confirmatory successor). If damage-carried ∧
  ¬task-carried-by-residual → **H_damage-entangled** (damage rides the commons but so does the
  task — the LATABLATE pattern named in weight space).
- **H_shared-skill** iff cross-task *score* gains clear their bands at ≥2 tasks.
- **H_interface** iff generic-movement without cross-task score gains and without damage-carried.
- **H_inert** iff no readout family moves beyond its band while the energy bookkeeping confirms
  the shared cell carries ≥ the family-median captured energy.
- **H_entangled** iff FT ≠ base beyond bands while both single parts ≈ base on all families.
- The interaction term I is reported with CI for every readout family regardless of label.
- Sealed confirmation: the label-critical cells re-run on sealed items; the label stands only if
  every load-bearing inequality holds there under BH (else the discovery label is reported as
  exploratory texture + the sealed pattern as the result — no rule swap).

### §5.4 Threats

| threat | effect | mitigation / disclosure |
|---|---|---|
| ppl saturation (4-digit FT ppl) | damage ratios meaningless | capped log₁₀ scale frozen; the 0.5·F_ppl rule operates on the capped scale; cap hits disclosed per cell |
| donor range thin (FT ≈ base on own eval) | pattern rules vacuous | Gate-0 range check; backup donor swap; a donor failing both → reported UNTESTABLE |
| k* selection leaks | garden path | k* from Arm A3's weight-space statistic only (no behavioral data), recorded pre-unblind |
| shared-basis energy ≠ null energy | fake direction-specificity | em-random is energy-matched to the *donor's captured energy* per cell |
| multimodal surgery side-effects | vision/projector confound | surgery touches ONLY the 18×7 LM decoder matrices; vision tower/projector/embeddings untouched (XGEN precedent); key-set asserted |
| 3 donors | anecdote risk | labels stated per-donor + a family label only when ≥2 donors agree in pattern ("robust" rule) |

---

## §6 Arm C — the write-channel test (constrained training; GPU)

**Question.** Is U_wr the base's preferred adaptation channel — causally, in the currency that
matters (new learning) — or family residue? This is the origin axis made interventional, and the
program's cleanest shot at a practical leg from this object (a universal low-rank FT basis derived
from someone else's fine-tunes).

**Design.** The frozen relearn probe (config + budget read from the ENDOW-R artifacts; identical
across cells; `--alpha` explicit where adapters appear — this arm uses **full-weight** FT with
per-step gradient projection, the `trainscaffold_reach` pattern): PG1-decoder init, cells
{unconstrained; into-U_wr(k_C); off-U_wr(k_C); into-random(k_C)×3 draws}, k_C = k* from A3
(one value, frozen; a half-k dose cell on the strongest discovery outcome only). U_wr here is the
full-24 basis (no LOO needed — the probe task is MMLU-style text QA, outside the 24-FT task set by
construction). Readout: held-out best-checkpoint score; train-CE reported (identification
discipline, TRAINSCAFFOLD label).

**Instrument gate (before any verdict):** unconstrained must reproduce the ENDOW-R PG1 reference
band (recomputed from its artifact); else INSTRUMENT-NULL, arm reports and stops.

**Frozen rules.** δ_C = max(2× the into-random seed/draw SD, one-tenth of the unconstrained
savings). **H_channel-sufficient** iff G(into-U_wr) ≥ G(unconstrained) − δ_C AND
G(into-U_wr) − G(into-random) CI-lo > δ_C. **H_channel-necessary** iff G(off-U_wr) <
G(unconstrained) − δ_C beyond the into-random band's mirror. Neither → **H_channel-null** (the
commons is not a learning channel; origin evidence shifts to H_family-specific). Sufficient ∧
cross-task-derived basis → flag the confirmatory successor (the practical claim is *not* asserted
here; n=1 probe task).

**Threats:** probe-task specificity (one faculty; disclosed scope), full-FT vs adapter mismatch
with SAV precedents (this arm self-references only its own unconstrained cell), gradient-projection
overhead (budget cap; if >2× step-time at k_C, the off-cell drops first — frozen skip order).

---

## §7 Statistical analysis plan

Per-item bootstrap CIs for every eval number; seed/draw bands wherever training or draw noise
enters; layer-bootstrap for A5. BH-FDR q=0.10 within each arm's promoted sealed family, never
pooled across arms (different estimands). Effects always against the matched achievable null.
Discovery values are generators; every headline is a sealed/confirmation estimate. "Robust" only
where two readouts or two donors agree in sign.

## §8 Program-level threats

| threat | effect | mitigation / disclosure |
|---|---|---|
| the elegant-unification pull (a "grand anatomy": U_unt + U_wr + residual) | over-reading a 24-FT VL family as a law | scope discipline: every claim carries "this family, this base"; the anatomy framing appears only in the synthesis doc as hypothesis-to-kill |
| shared component partly = shared *recipe* (all 24 are Google FTs, one training setup) | origin misattribution | named as an explicit confound on H_base-channel; the hop row (different recipe, different modality) and Arm C are the discriminators; if only same-recipe evidence exists, the label is "recipe-or-base channel" (frozen wording) |
| GAUGE attention-only scope vs COMWRITE all-7 | the new types' commons may not exist | A1 verdicts each (L,t) vs the Haar band first; types whose top-k sits inside the band are excluded from surgery and listed (existence before function) |
| S3/manifest drift | wrong roster | roster + SHAs re-pinned at Gate-0 from the GAUGE artifact; mismatches fail loud |
| registry drift | successor mis-grounding | closeout commits RESEARCH_INDEX + both READMEs together |

## §9 Novelty + citation gate

Nearest external work (to be claim-level verified at freeze, predicted-by vs consistent-with
tagged): shared/task-agnostic components of task vectors and shared LoRA subspaces (e.g.
"Decomposing Task Vectors for Refined Model Editing"; "Shared LoRA Subspaces"; "Model Merging in
the Essential Subspace"; "Fine-tuning Happens in Tiny Subspaces"). **Frozen novelty scoping:** the
*existence* of a shared component is treated as consistent-with prior art and never claimed novel.
The candidate novel legs are (a) the causal identity adjudication (damage-carrier vs skill vs
interface vs inert), (b) channel-sufficiency for NEW learning in a third-party-family-derived
basis, (c) the conserved-core mirror (avoid-U_unt ∧ concentrate-U_wr as one anatomy, the hop row).
If the freeze-time literature pass finds any leg established, that leg re-labels to replication
and the spec's claims re-scope — the executor applies this mechanically, no improvisation.

## §10 Blind protocol + runbook (strict order; autonomous)

Per arm: **Gate-0 → weight-free dry-run → offline gate (B/C) → FREEZE (tag+SHA+UTC) → controls →
calibrate + record thresholds → discovery → promote → predictions re-affirmed → sealed pass once →
result + figures + index.**

0. **Gate-0:** re-grep §3's ledger; re-pin roster+SHAs from the GAUGE artifact; item halves built
   + hashed per donor; donor dynamic-range check (FT vs base on discovery slice); RefCOCO-seg
   evaluator compatibility check (else backup roster); ENDOW-R probe config/budget + reference
   band read from artifacts; π0 sd + `assert_18x7`; base-ppl gate value read from the invcore
   artifact.
1. **Weight-free dry-runs:** surgery builder invariants (idempotent projector; energy bookkeeping;
   exact 18×7 key/shape preservation; LOO exclusion actually excludes); o/down-side Gram
   correctness on planted structure; pattern-rule adjudicator on synthetic cell tables (each §5.3
   label reachable + mutually exclusive); C's projection wiring (into+off partition the gradient).
2. **Order:** A (CPU) → B offline gate → B discovery → B sealed; C after its instrument gate, any
   time post-A3 (k_C). A's A3 must precede B/C (k* dependency).
3. **Pivot table:** donor fails range → backup roster, then UNTESTABLE; a (L,t) commons fails A1
   existence → excluded from surgery, listed; surgical cell fails identity/base-ppl gate → VOID +
   halt-and-document; C instrument gate fails → INSTRUMENT-NULL, C reports and stops; hop sd
   unreachable → A5 skipped + disclosed; GPU pool dry → fallback type; any arm hard-blocked →
   journal + continue with the others (arms are independent; UNRUN never imputed).
4. **Closeout:** numbered Results; caveats after claims; nulls in the same register; §12 grid
   filled 1:1; critic audit; post-critic regeneration; RESEARCH_INDEX + READMEs in the same
   commit; a synthesis section reads the identity × origin × structure labels together — as
   hypothesis-to-kill, per §8 row 1.

## §11 Artifacts + figures

`results/comwrite_{a,b,c}_{gate0,dryrun,controls,disc,confirm,figs}`; per stage `metrics.json` +
`controls.json` + per-item parquet + `events.jsonl`; registry with DISCOVERY/CONFIRMATORY/
EXPLORATORY tags; realized GPU-h per stage. Figures (each = number + CI + null; full-sweep):
- **F-A1** eigen-profile + sealed concentration ladder (A3) with Haar bands; mean-cos panel.
- **F-A2** the star test: family dendrogram/CCC before vs after commons removal, null bands.
- **F-A3** origin + hop: overlap/write-fraction vs floors (U_unt's J3 row shown as the mirror,
  label-only).
- **F-B1 (headline)** the four-cell pattern per donor × readout family: score/damage bars with
  CIs, em-random bands, FT/base anchors, interaction term annotated.
- **F-B2** rank ladder on base+shared (vqav2): all k, all three readout families.
- **F-B3** location sub-arm: attention vs MLP vs v/o surgery patterns.
- **F-C1** savings per constraint cell with δ_C line, seed/draw bands, train-CE panel.

## §12 Pre-registered prediction grid (author's blind predictions)

| # | quantity | prediction | result | verdict |
|---|---|---|---|---|
| C0 | A1 existence beyond band on new types (v/gate/up/o/down) | yes, all — MLP strongest (ENDOW-F mirror) | — | — |
| C1 | A2 star test | residual CCC falls into null band (star confirmed; R3 re-scoped) | — | — |
| C2 | A3 / H_star-rank1 | NOT rank-1: concentration grows to k≈16–32 before saturating | — | — |
| C3 | A4 origin overlap | above floor but modest (geometry-funneled, not geometry-determined) | — | — |
| C4 | A5 hop row | ABOVE chance — the hop rides the commons while avoiding U_unt | — | — |
| C5 | B identity (primary label) | **H_damage-entangled**: shared carries ≥half the ppl damage but residual does NOT keep the full task (partial separability at best) | — | — |
| C6 | B interaction term I | non-zero, subadditive on task score; ≈ additive on damage | — | — |
| C7 | B cross-task | no score gains (H_shared-skill dies); NLL texture moves (interface texture present) | — | — |
| C8 | B location | damage pattern strongest in v/o+MLP surgery (forgetting_locus made causal) | — | — |
| C9 | C write-channel | into-U_wr(k*) recovers ≥half of unconstrained savings and beats into-random — the row I most want; my confidence is genuinely low (ENDOW-R's H_holistic warns against component sufficiency) | — | — |
| C10 | program synthesis | identity = damage-entangled + origin = recipe-or-base-channel (not clean base-channel); the practical surgery recipe does NOT clear this round | — | — |

Filled 1:1 at unblind, whatever lands; misses stay visible (GAUGE scored 7/10, ENDOW 4/8 — the
grids are working).

## §13 Compute budget

- **Arm A:** 1–2 r7i CPU jobs (one streaming pass + the tree/rank/origin/hop math). 0 GPU-h.
- **Arm B:** ~30–45 eval cells ≈ **20–35 GPU-h**, ~8 jobs (ladder on one donor; nulls at k*; sealed
  pass ≤8 cells).
- **Arm C:** 6–8 training runs at the ENDOW-R probe budget ≈ **25–40 GPU-h**, ~6 jobs.
- **Total ≈ 45–75 GPU-h + ~4 CPU jobs.** Protected curiosity slice (never cut): the hop row (A5)
  and the off-U_wr cell (C) — the two cells most likely to return nothing and most informative if
  they don't. If C aborts at its gate, its budget does not roll (no appetite target).

## Freeze checklist (per arm)

- [ ] §3 ledger re-grepped line-by-line; NEW items (o/down Gram variant, surgery builder,
      consensus-projection training driver, pattern adjudicator) confirmed absent then scoped.
- [ ] Gate-0 complete (roster+SHAs re-pinned; donor ranges; evaluator compatibility; ENDOW-R
      reference band read; π0 sd asserted; ppl gate value read).
- [ ] Weight-free dry-runs green; offline gates green (B/C).
- [ ] Threshold recipes frozen (δ_task, δ_ppl, δ_wr, δ_C, k*/k_C selectors); item halves hashed;
      journal opened with this doc as entry one; §12 re-affirmed.
- [ ] Lit gate run (§9) and its re-scoping applied before freeze, not after.
- [ ] Tag `comwrite-<arm>-freeze-<date>` + SHA + UTC; execute §10 autonomously.
