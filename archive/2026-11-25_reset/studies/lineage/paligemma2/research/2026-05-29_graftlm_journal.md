# GraftLM — execution journal (living)

> **Crosscoder note (added 2026-09-03).** Any statement in this document of the form "a crosscoder shows
> the features are preserved / survival ≈ 1.0" on the gemma-2-2b → PaliGemma-2 pair traces to the
> HELMHOLTZ-1 crosscoder, which had **FVU 8.6** — a reconstruction worse than predicting the mean. That
> object explained nothing and the claim never had evidence: it is **VOID** (C6). The only well-fit
> crosscoder on this pair (C7, FVU 0.02–0.13) was fitted on multimodal activations that are 96 % image
> tokens and says nothing about the text forward; the text-forward version (C8) has never been run.
> Statuses: `studies/lineage/CLAIMS_LEDGER.md`; account: `studies/lineage/2026-09-03_INSTRUMENT_INCIDENT.md`.

Running log of the autonomous GraftLM execution. **Living doc, provenance-first:** every number is
a pointer to its S3 artifact + commit SHA, recompute at analysis time — never quote these figures as
baselines for a *new* comparison without recomputing (CLAUDE.md baseline rule). Not a frozen result
snapshot.

- **Plan of record:** `research/2026-05-29_graftlm_plan.md` (honest-reframe portfolio, E1–E10).
- **Foundation:** F1–F6 (plan §1) + lineage journal `research/2026-05-26_lineage_journal.md`.
- **Infra:** `aws-pg` skill / `infra/aws_pg/` (branch `infra/aws-pg`). Ephemeral self-terminating
  EC2, S3-synced weights, $0 idle. Account 769063704696, profile `fuelos`, us-east-1.
- **Mission (unchanged):** open-ended understanding of what is preserved/changed when a pretrained
  model is adapted, and the mechanism — generalizing to reuse of pretrained substrates.

---

## Session 2026-05-30 (UTC) — autonomous overnight execution

Directive: "get ready to execute the plan … running the most clarifying experiments first … smoke
testing and verifying," then "keep going autonomously." Order driven by plan §8 (cheap + highest
information gain first) and by what is unblocked given a concurrent W9 job holding the GPU bucket.

### ⭐ SESSION SYNTHESIS (read first) — the F2/F3 reconciliation, in function space
The session took the decisive GraftLM question (*what is the cost/structure of the modality-install
rewrite, and is cheap graft one of the reuse opportunities?*) from plan → executed + adversarially
verified result. Two experiments, both run on AWS, both with self-check anchors, the headline
adversarially attacked by 5 independent skeptics and corrected for inflation.

**What is now established (3B, native no-retrain R_KL, decoder-weight delta, base-init unverified):**
1. **E2 (weight space):** the modality-install LM-decoder delta is **full-rank** (eff-rank 1440/2304,
   == locked W1), **depth-uniform**, **isotropic within W₀'s output span** — a dense re-weighting, not
   an adapter. It differs from task-tuning mainly by **~2.2× magnitude**, not rank/structure.
2. **E4 (function space)** — the reconciliation E2 set up: a compressed (rank-k SVD, no-retrain) edit
   of that full-rank delta gives **heavy-tailed recovery** — a low-rank HEAD (rank-8, ~0.5% of edited
   params) cheaply closes **~58% of the average KL gap** (≫ all nulls; CEILING_edit=0.994, install
   lives in the weight matrices, norms ~0.6%), but the **tail is expensive** (rank-1024 ≈ 66% params →
   only 88% of ceiling; curve never plateaus). So a full-rank ΔW *can* have a large cheap behavioural
   head AND an irreducible tail — both F2 (full-rank) and F3 (re-weighting) are consistent with this.
3. **Install vs task (E4 both axes):** install has the **bigger low-rank head** (58% vs 31%) and ~3×
   the behavioural shift; **task-tuning leans on per-layer norms/gains ~9× more** (CEILING_edit 0.913
   vs 0.994) — which *refines* E2's "identical structure" (E2 had excluded norms).

**Honest verdict on the cheap-graft moonshot:** the no-retrain SVD-truncation family does NOT install
the modality cheaply *to ceiling* (confirms F2/W7/H_high) — but it yields a large cheap PARTIAL
behavioural head. Whether partial KL-closure = a useful VLM is untested (R_KL is divergence closure,
NOT capability), and a TRAINED low-rank adapter (not run) could do better. So H_high holds for *this
edit family*; the moonshot is not closed, only its cheapest variant is bounded.

**Verification caught + fixed:** a false "held-out" provenance claim, a 1.27× param-inflation, an
over-strong "irreducible" label (deflated the cheap head). Code corrected + committed; all numbers
recomputed. **Caveats that must travel:** base-init revision unverified; prompt-text positions only
(no answer tokens); decoder-weight delta only (the 100%-new projector is out of scope); 3B; RefCOCO+
TextVQA; "full recovery needs near-full rank" is extrapolation past rank-1024.

**Next (not started — risk-managed):** E3 cross-lineage (law-or-quirk) needs a non-Gemma pair seeded +
a PG2 self-anchor before any claim; a TRAINED-low-rank-adapter test would directly probe the moonshot;
an answer-token + task-accuracy readout would connect KL-closure to capability; pin the base-init SHA.

### FOUNDATION AUDIT (post peer-review, workflow `wqf5toh4o`) — 2 cross-cutting risks resolved
1. **Base-init confound = MOOT on the revision axis (DE-RISK, sev low).** `google/gemma-2-2b` has ONE
   branch, ZERO tags; weights uploaded ONCE (`c0d944b6`, 2024-07-16) and **byte-identical** (LFS
   SHA256 invariant) at the G0-pinned `c5ebcd40` = current main. No second weight-bearing revision
   exists → a dW_version null floor is unconstructible → **a revision mismatch CANNOT inflate
   eff-rank/magnitude.** W1 + E2 both diff the canonical only-ever weights. **The full-rank F2 headline
   is NOT threatened by base-init.** Residual (weaker, undocumented) question: was PG2-LM init from
   THIS public repo vs an internal/distilled ckpt — cheapest close = an embed_tokens shared-256k-row
   exact-match probe (single CPU load). Hardening TODO: hard-pin `L0.revision='c5ebcd40…'` + add an
   LM-init assertion to G0 (currently only SigLIP/vision is gated).
2. **Split-enforcement bug = SYSTEMIC, sev HIGH — but GraftLM's own results are CLEAN.** The held mask
   (`build_mm_batch` sha1-nibble<4) is opt-in and **NOT enforced** in **W4-crosscoder, W4-SAE, W8, W5,
   W3** — their binding gate/selection runs IN-SAMPLE on the full set (held computed then dropped or
   demoted to a redundant 'replication' stat). Only **W9 v2** (post-`e515553`) enforces it. **E2
   builds no split (deterministic weight decomp); E4 builds no split + no-retrain SVD fits nothing to
   the probe → no leakage.** So the systemic bug threatens **W3/W4/W5 locked claims**, not GraftLM.
   Root cause: no shared `enforce_split()`. Fix (to ship as a study-wide service): a tested
   `split_disc_conf(held_mask, *arrays)` / `SplitView` that fail-louds on empty strata and refuses a
   full-set accessor on the gate path, so a caller physically cannot select+test in-sample.
3. **W6↔E4 (other agent's) — courtesy hand-off:** W6 L20 ρ_novel=0 (re-weighting, no new features) +
   R_KL recon≫error COHERES with E4's smaller pt→mix head (0.306) + higher norm-reliance (~9%):
   gain-modulation/re-weighting predicts a diffuse, less-low-rank-head shift. L5/L12 unblind still
   running live (no metrics yet) → convergence partially locked. Handed to the W6↔E4 agent.

### Infra notes banked (→ fold into aws-pg skill later)
1. **`pg run --args` needs the `=` form** for a value that itself looks like a lone option:
   `--args="--smoke"` (not `--args "--smoke"`). A space-containing value (`"--layer 20"`) is fine;
   a bare `--flag` is mis-parsed as an option and argparse exits 2 (no instance launched).
2. **g6e.8xlarge saturates the 32-vCPU G/VT bucket** → a second concurrent GPU job hits
   `VcpuLimitExceeded`. **CPU-only analysis jobs should target the separate 16-vCPU Standard bucket**
   (m7i/r7i) — dodges the collision, cheaper, and the pg-env CUDA AMI boots fine on a CPU instance
   (job just never calls `.cuda`). Quotas (verified): Standard OD=16, P OD=128, G/VT OD=32 vCPU.
3. CPU weight-analysis jobs: `--type m7i.4xlarge` (16 vCPU/64 GB) — full Standard bucket, ample RAM
   for ~18 GB peak (3 LM state_dicts + fp64 SVD), abundant capacity, ~$0.80/h, ~15–23 min wall.

### E2 — PT-vs-task weight decomposition  ✅ DONE
- **Code:** `infra/aws_pg/jobs/e2_pt_vs_task.py` (commit `8ce82c6`, branch `infra/aws-pg`).
- **Artifact:** `s3://pg-lineage-769063704696/results/e2_pt_vs_task/out/e2_pt_vs_task.json`
  (m7i.4xlarge, exit 0, 1365 s, $0 idle). Smoke: `results/e2_smoke/...`.
- **Design:** two axes on the same footing — base→pt (modality install) vs pt→mix (task tuning),
  all 26 layers × 7 decoder matrices; eff-rank (SVD participation ratio) + in-span energy (W8 math,
  reused). Fail-fast preflight: base→pt eff-rank must reproduce locked W1≈1440 or it raises.
- **Preflight PASSED exactly:** base→pt eff-rank mean = **1440.32** vs locked W1 **1440.3** — the
  loading + key-alignment + SVD pipeline is provably wired right.
- **Finding (descriptive / exploratory):**
  - Both axes are **full-rank** (base→pt 1440, pt→mix 1361), **depth-uniform** (rel-Frob flat across
    all 26 layers), **isotropic-in-span** (energy excess ≈0.016 / 0.021 — ΔW ≈ r/out chance in W₀'s
    basis, i.e. re-weighting, no concentrated new directions). Per-module rank shape is identical in
    both axes (MLP ≈2000 ≫ attn k/v ≈700–820).
  - The ONLY material difference is **magnitude**: install ≈ **2.2×** task (rel-Frob 0.37 vs 0.17).
  - **⇒ weight-space *rank* cannot distinguish modality-install from task-tuning** — structurally
    they are the same dense isotropic re-weighting, just scaled. This empirically confirms the plan's
    own thesis (rank is the wrong proxy) and hands the *cost* question to **function space (E4)**.
- **Honest scope:** rank/magnitude are weight-space descriptors, NOT function-space information.
  E2 localizes *structure*, not *cost*. No PaliGemma/Pi paper has this base→pt vs pt→mix split.

### E4 (MDE) — function-space compressibility of the install delta  ✅ DONE
- **Code:** `infra/aws_pg/jobs/e4_compress_curve.py` (commit `bf2c99b`).
- **Question:** does a COMPRESSED (rank-k) edit of the base→pt weight delta, applied no-retrain with
  frozen connector + lm_head + embed_tokens, recover PG2 behaviour? Native R_KL estimand (plan §3),
  NO comparison to retrained-bridge S_B.
  `R(E) = 1 − KL(P_fullPG2 ‖ P_base+E) / KL(P_fullPG2 ‖ P_base)` at held probe text positions
  (RefCOCO+TextVQA via `build_mm_batch`). x-axis L(E) = rank-k factorization params.
- **Edit family (MDE):** per-decoder-matrix rank-k SVD truncation of ΔW, swept k∈{8,32,128,512},
  applied to all 26×7 matrices at once.
- **Self-check anchors (fail-loud, my unsupervised correctness gate):**
  - PLUMBING: edited LM == PG2 entirely ⇒ R must be >0.98 (forward/masking/KL wiring).
  - FLOOR (k=0, pure base) ⇒ R=0 by construction.
  - CEILING_edit (full 2-D ΔW, norms at base) ⇒ MEASURED gate (plan §9 fork 3; may be <1 if norms
    carry signal — that itself is a finding). Curve reported relative to CEILING_edit.
- **Nulls (beats-the-null, not zero):** E_scale norm-only (magnitude restoration) + N3 random rank-k.
- **Read:** R(k) reaches CEILING_edit at small k ⇒ COMPRESSIBLE (H_low, moonshot-relevant,
  surprising). R(k) needs k≈eff-rank(~1440) ⇒ IRREDUCIBLE (H_high, favoured prior; explains why
  cheap install never worked).
- **GPU ordeal (banked):** p5.4xlarge had ZERO capacity in all 6 AZs all night; g6e/G-VT bucket was
  cycled continuously by the concurrent W9 agent (each g6e.8xlarge = whole 32-vCPU bucket → no
  coexistence). Ran on **p4d.24xlarge** (8×A100-40GB, P bucket, isolated from W9; ~$33/h, 1 GPU used
  — wasteful but the only reliable isolated path). **p4d GOTCHA:** the smoke instance did NOT
  self-terminate after STATUS (m7i/c7i/g6e all did); had to `pg kill` it. The full run's p4d DID
  self-terminate — likely transient, but watch p4d for idle burn (kill on STATUS). Two p4d can't
  coexist (96+96 > 128 P quota) → back-to-back needs the drainer/retry.
- **Artifact:** `s3://…/results/e4_compress_curve/out/e4_compress_curve.json` (p4d, 1092 s, 7344
  text positions, exit 0). Smoke: `results/e4_smoke/…`.
- **RESULT (honest — corrected from the job's inflated auto-verdict):**
  - Anchors valid: PLUMBING R_KL=**1.000**; CEILING_edit (full 2-D edit, frozen bridge, base norms)
    R_KL=**0.994** → the install lives almost entirely in the **decoder weight matrices**; norms +
    bridge contribute ~0.6%. A no-retrain weight edit recovers PG2's behaviour natively.
  - Nulls clean: E_scale (norm-only) **0.054**, N3 (random rank-128) **−0.016** → recovery is real,
    specific structure, not magnitude/chance.
  - **Compressibility curve** (rank-k per matrix → R_KL, % of LM-decoder params):
    rank-8 **0.583** (0.4%) · 32 **0.617** (1.6%) · 128 **0.659** (6.4%) · 512 **0.739** (26%) ·
    1024 **0.866** (51%). Tight CIs (±~0.006).
  - **Verdict = IRREDUCIBLE for cheap graft (H_high — favoured prior).** A low-rank **HEAD** (rank-8,
    0.4% params) cheaply captures **~58% of the behavioural gap**, but recovery is **heavy-tailed**:
    even at rank-1024 (=51% params; for a square matrix a rank-1024 factorization is ~89% of the full
    matrix) only 87% of CEILING_edit. At a real cheap-graft budget (<10% params, rank-128) recovery
    is only ~66% of ceiling. **Cheap low-rank graft does NOT install the modality** — confirms F2
    (full-rank ΔW) + W7's verdict; explains why cheap install never worked. The low-rank head +
    full-rank tail is exactly E2's isotropic-in-span ΔW seen now in *function* space.
  - **⚠ Discipline note:** the job's automated verdict initially printed "COMPRESSIBLE (H_low)" using
    a crude "R at max-k > 0.8×ceiling" threshold — narrative inflation (max-k = 51% params ≠ a graft).
    Caught by reading the param axis; verdict logic fixed (`bf2c99b`) to judge at a <10%-param budget.

### E4 — ADVERSARIAL VERIFICATION (5 skeptics + synthesis, workflow `wj0b5e2js`) → CORRECTED FRAMING
Ran 5 independent adversarial attacks (metric soundness, rank-k/L(E) correctness, interpretation,
confounds/scope, code bugs) + a lead-reviewer synthesis. **The DIRECTION survives all five; the
LABELING was inflated and is corrected here.** (E2: ROBUST-with-caveats. E4: ROBUST-with-caveats,
needs-rework on wording.)
- **VERIFIED-true mechanics:** KL direction `KL(P_full‖P_edit)` correct + consistent (num & denom
  same call order); paired bootstrap valid; **CEILING_edit=0.994 is the genuine edit-path gate**
  (exercises SVD/_decoder_keys/_set_decoder). No direction-flipping bug. Every identified bias
  (randomized-SVD under-oversampling at high k; norms frozen at base) pushes *toward* "irreducible",
  so the headline is not manufactured in the wrong direction.
- **4 VERIFIED DEFECTS (must fix):**
  1. **Provenance FALSE:** docstring/journal said "held/sealed probe text positions" but the code
     measures **all** `is_text_keep` positions (~7344); `held_out` is built but referenced ZERO times.
     No leakage (no-retrain SVD fits nothing), but the wording is false. → drop "held/sealed".
  2. **Wrong normaliser:** `LM_DECODER_PARAMS=2.6e9` includes the FROZEN embed_tokens (0.59e9). Edited
     basis = 7 decoder-matrix types ≈ **2.05e9**. Corrected %-params (×1.27): rank-8 **0.5%**, 32
     **2.0%**, 128 **8.1%**, 512 **32%**, 1024 **65%** (was 0.4/1.6/6.4/26/51%).
  3. **Base-init UNVERIFIED** (dominant confound): `entities.py L0.revision=None`, no G0 check that
     PG2's decoder was init'd from gemma-2-2b@main. A wrong base inflates BOTH E2 eff-rank and the E4 dW.
  4. **PLUMBING is near-tautological** (loads full after_sd → model==itself → R=1 by construction);
     it does NOT exercise the edit path. CEILING_edit=0.994 is the real gate. → reword the docstring.
- **FRAMING correction (the important one):** R_KL is **KL-mass-weighted divergence closure, NOT
  capability** ("58%" = fraction of the average base→full KL gap closed, dominated by high-KL prompt
  positions — not 58% of behaviour/accuracy). Calling rank-8=0.58 (≈10× the norm null) "IRREDUCIBLE"
  *deflates a large cheap partial win*. **HONEST HEADLINE: the no-retrain SVD-truncation of the
  base→pt DECODER-WEIGHT delta (norms frozen at base; projector + extended-vocab embeddings held
  fixed) is HEAVY-TAILED — a low-rank head (rank-8, ~0.5% of decoder-matrix params) cheaply closes
  ~58% of the average KL gap, but the tail is expensive (near-full rank for full recovery; rank-1024
  ≈65% params → 87% of the linear-weight-only ceiling). NEITHER "compressible" NOR "irreducible"
  simpliciter: cheap PARTIAL recovery + expensive tail.**
- **Scope (must carry):** divergence-closure not capability; PROMPT text positions only (no answer
  tokens); RefCOCO+TextVQA, 3B, native no-retrain; decoder-LINEAR-WEIGHT delta only (the 100%-new
  projector + norms are excluded → CEILING_edit<1 is partly the frozen-norm gap); randomized fp32
  SVD (tail is an approximate lower bound); base-init unverified; "full recovery needs near-full
  rank" is an EXTRAPOLATION (curve never plateaus ≤ rank-1024). For the cheap-graft moonshot: a cheap
  no-retrain edit yields a large PARTIAL install; a TRAINED low-rank adapter (NOT tested) could do
  better; whether partial KL-recovery = a useful VLM is untested.
- **Controls queued (convert caveats → verified):** norm-inclusion edit (bound the frozen-norm
  artifact), exact-SVD re-run of the rank-512/1024 tail, random-rank-8 null (head is quoted at
  rank-8 but only N3@128 null exists), held_out-split replication, base-init SHA pin, clustered
  bootstrap + median-per-position R + KL-mass diagnostic.

### E2 figure — fig_pt_vs_task  ✅ DONE (rendered + visually verified)
- **Code:** `infra/aws_pg/jobs/e2_figures.py` (commit `357f4fc`). matplotlib in AMI; `--no-weights`
  on c7i.xlarge (Standard bucket), 60 s, $0 idle. → `s3://…/results/e2_figs/out/fig_pt_vs_task.{png,pdf}`.
- 3 panels, visually checked: (1) eff-rank vs magnitude scatter — two clusters at the SAME eff-rank
  range (~600–2200) separated only in magnitude (install ~0.3–0.5 vs task ~0.13–0.22); (2) rel-Frob
  depth profile — both uniform across 26 layers, install band above task; (3) per-module eff-rank
  bars — identical MLP≫attn-k/v shape in both axes, full-rank ref at 2304. The figure makes the E2
  finding (same dense full-rank re-weighting; install just larger in magnitude) legible.

### E4 figure — fig_compress_curve  ✅ DONE (rendered + visually verified)
- **Code:** `infra/aws_pg/jobs/e4_figures.py` (commit `a124a60`). c7i.xlarge `--no-weights`.
  → `s3://…/results/e4_figs/out/fig_compress_curve.{png,pdf}`.
- 2 panels, checked: (A) R_KL vs rank-k with CEILING_edit/FLOOR/E_scale/N3 reference lines, real edit
  ≫ nulls at every rank, low-rank head annotated; (B) % of CEILING_edit vs % params, cheap-graft
  budget (<10%) shaded — recovers only ~⅔; "IRREDUCIBLE."

### E4 on the pt→mix (task-tuning) axis  ✅ DONE (+ INSTALL-vs-TASK comparison)
- Added `--axis {base-pt,pt-mix}` (uses `build_pair`). First pt-mix run FAILED PLUMBING=0.951 — NOT a
  bug: it revealed the **mix fine-tune also changed the vision tower/projector (~5%), not just the
  LM**. Fixed via `pg_full` = PT-vision/projector + full-after-LM (isolates the LM delta; PLUMBING==1
  by construction). Clean run: `results/e4_ptmix` (p4d, exit 0, PLUMBING=1.000). [old-code SVD/labels;
  curve values valid, %-params/labels corrected post-hoc per the verification.]
- **pt-mix curve** (rank-k → R_KL, % of its own ceiling): 8→0.306(34%) · 32→0.425(47%) · 128→0.568(62%)
  · 512→0.791(87%) · 1024→0.864(95%). CEILING_edit=**0.913**, nulls clean (E_scale 0.003, N3 −0.007),
  baseline KL=3.51 (n=7344).
- **INSTALL vs TASK (function-space):**
  - **Install (base-pt) has the bigger low-rank HEAD:** rank-8 closes 58% of its gap vs task's 31%.
    The modality-install shift is more head-concentrated in the top few directions per matrix.
  - **Task-tuning leans on per-layer NORMS/gains far more:** CEILING_edit (2-D matrices only, norms at
    base) = 0.994 install vs **0.913 task** → norm(+embed) DOF carry ~0.6% of install but ~**9%** of
    task. **This REFINES E2's "structurally identical" claim:** E2 analysed only the 2-D weight
    matrices (norms excluded); in function space task-tuning uses norm/gain changes much more than
    install does — they are NOT identical once norms are counted.
  - Install is a ~3× larger behavioural shift (baseline KL 11.09 vs 3.51), consistent with E2's ~2.2×
    weight magnitude.
  - Both axes are heavy-tailed; neither is cheap-graftable to ceiling (no-retrain SVD family).
- Caveat: the comparison currently mixes old-code curves; clean corrected re-runs (`e4_basept_v2`,
  `e4_ptmix_v2`) in progress for canonical comparability + the norm-anchor/N3@head controls.

### Status snapshot (autonomous session, 2026-05-30)
- ✅ E2 (weight decomp) + fig · ✅ E4 base-pt (function-space) + fig · 🔄 E4 pt-mix.
- Commits on `infra/aws-pg` (local, unpushed): `8ce82c6` E2, `357f4fc` E2-fig, `bf2c99b` E4,
  `a124a60` E4-fig. e4 `--axis` change uncommitted until pt-mix validates it.
- **Headline so far:** modality install = full-rank, depth-uniform, isotropic re-weighting (E2) that
  is largely IRREDUCIBLE to cheap low-rank graft in function space (E4), with a low-rank head
  (~58% at 0.4% params). Cheap-graft moonshot NOT supported — confirms F2/W7/H_high.

### Open / next
- E4 pt-mix lands → compare install vs task compressibility → commit `--axis` change, render combined
  install-vs-task figure, fold into lineage journal.
- E3 cross-lineage (law or quirk): self-anchored design — run the arch-agnostic weight-decomp on PG2
  FIRST (must reproduce eff-rank ~1440) before trusting a non-Gemma pair. Needs seeding a non-Gemma
  base↔VLM pair to S3. Report exploratory + base-init-unverified caveats. Next after pt-mix.
- **Infra:** p4d does NOT self-terminate reliably → `pg kill` on STATUS (reaper is backstop). W9 agent
  cycles g6e continuously → use the P bucket (p4d) for isolation; p5 had zero capacity all night.

---

## Capability readout (E4 follow-up) — PREFLIGHT (2026-05-30)

Prereg: `2026-05-30_graftlm_capability_readout_prereg.md`. Question: does E4's no-retrain rank-k
KL-closure (R_KL) correspond to recovery of zero-shot TASK CAPABILITY? The R_KL caveat (KL-mass
divergence closure, NOT capability) was the #1 unbounded item from the peer review; this grounds it.

Job `infra/aws_pg/jobs/e4_capability.py` @ `ff355d0` — native zero-shot generate-and-score (NOT the
transfer recipe; reuses battery_tasks `_refcoco_prompt`/`_refcoco_score` verbatim). Preflight = the
two capability-axis anchors on RefCOCO testA, N=100, seed 1337, greedy.

- **CEILING (PG2-pt)** acc@0.5 = **0.28** [0.19, 0.37]  ·  **FLOOR (PG2 vision/proj + base
  gemma-2-2b decoder)** = **0.00** [0,0]  ·  dynamic range **0.28 ≥ 0.15 → GATE PASS**.
  swap_gate clean (287 decoder keys swapped, vision/proj/embed PG-identical, forwards finite).
  FLOOR emits non-localising text ("* 1 * 2 * 3", essays) — a no-install decoder genuinely cannot
  detect; the install is what installs the capability. **Native-capability axis is VALID.**
  Provenance: `s3://pg-lineage-769063704696/results/e4_capreadout_preflight/out/`.
- **Padding ruled out (critic-before-belief).** 0.28 is modest for RefCOCO, so I re-ran at
  **batch=1** (zero padding) to test whether batched right-pad + prefix-LM `generate` was suppressing
  PG2: CEILING **0.27** [0.18,0.36] — identical to batch=8 (Δ=0.01, full CI overlap). So 0.28 is the
  GENUINE zero-shot acc of paligemma2-3b-**pt-224** (pretrain checkpoint, 224 res, greedy, no
  transfer — modest is expected; pt is pre-transfer). Batched generation is valid → keep batch=8 for
  the sweep. Provenance: `results/e4_capreadout_preflight_b1/out/`.
- **Stay on pt-224 (NOT 448/896).** A higher-res checkpoint would raise CEILING (~0.6-0.7) but break
  comparability with E4's R_KL (computed on pt-224). The R_cap-vs-R_KL comparison REQUIRES the same
  checkpoint → keep 224, accept the modest dynamic range.
- **Consequence for the sweep — bump N.** FLOOR=0 exactly → R_cap(k)=m(k)/m(CEILING); the dominant
  uncertainty is the CEILING≈0.28 denominator. R_cap CI half-width ≈ 1.96·√(2.18/N): N=500 → ~0.13
  (> δ=0.10, marginal), N=1000 → ~0.091, N=2000 → ~0.065. Single-task RefCOCO R_cap at the prereg's
  N=500 would be CI-marginal for the δ=0.10 verdict. Mitigation: raise N to ~1000/task, lean on the
  3-task AGGREGATE (√3 tighter) + curve SHAPE (within-task, CI-robust) + the **answer-token R_KL**
  bridge (per-token, thousands → tight, on the same pt-224 model) for the headline; report per-task
  verdicts honestly incl. "inconclusive" where single-task CIs straddle.
- **Infra:** both preflight p4d's killed manually (exit=0 but stuck `running`/`shutting-down`; reaper
  is backstop). p5 zero capacity; freshly-killed p4d's 96 vCPU keep the P bucket full until fully
  `terminated` (~8 min drain) → relaunch needs a drain-wait + retry.

### FROZEN + RUN — RESULT (2026-05-30)
- **Freeze:** tag `graftlm-capreadout-prereg` @ `962e752f0` (UTC 2026-05-30T20:07:42Z); sweep code
  `infra/aws-pg` `6ab75bb`; user chose N=2000 (most rigorous). COCO deferred (pycocoevalcap+java not
  on AMI); ran {RefCOCO testA N=1975 (full split), TextVQA val N=2000}. Smoke (N=64) validated anchors
  CEILING R_cap=1.0 / FLOOR=0.0 / nulls=0.0 before freeze.
- **Sweep:** `e4_capability.py --mode sweep` on g6e.8xlarge `i-0f2188...`, ~50 min, exit=0.
  `s3://pg-lineage-769063704696/results/e4_capreadout_sweep/out/`. R_KL comparator recomputed from
  `results/e4_basept_v2` (R_KL(8)=0.583, R_KL(1024)=0.871, CEILING_edit=0.994 — provenance verified,
  not transcribed).

  | rank k | R_KL (E4 KL-closure) | R_cap RefCOCO | R_cap TextVQA |
  |---|---|---|---|
  | 8   | 0.583 | **0.000** [0,0]        | **0.153** [0.12,0.19] |
  | 32  | 0.617 | 0.000                  | 0.329 [0.27,0.39] |
  | 128 | 0.659 | 0.000                  | 0.812 [0.71,0.92] |
  | 512 | 0.739 | 0.000                  | 1.415 [1.31,1.53] |
  | 1024| 0.871 | 0.797 [0.75,0.85]      | 1.096 [1.03,1.17] |
  | E_scale / N3@8 / N3@128 | — | 0.000 | 0.000 |

- **VERDICT — H_cliff, BOTH tasks** (frozen rule: R_cap(8) CI entirely below R_KL(8)−δ=0.483). The
  cheap rank-8 head closes **58% of the KL gap** (E4) but recovers **0%** of RefCOCO localization and
  **15%** of TextVQA capability. **KL-closure is NOT capability — "cheap talk" confirmed.** This is
  the decisive capability-grounding the readout set out to get; it resolves the peer-review's #1
  caveat and **narrows the GraftLM cheap-install claim**: the no-retrain low-rank graft closes
  divergence + restores *semantics* but does NOT install the *task capability*; that lives in the
  near-full-rank tail. Strengthens the H_high / F2 "largely irreducible" reading.
- **Verified (critic-before-belief):** the RefCOCO R_cap=0 is REAL capability absence, not a parse
  artifact — rank-8/32/128/512 emit **0/12** `<loc>` tokens (no box → IoU 0), while rank-1024 (10/12)
  and CEILING (12/12) do. Mechanistically legible: generations show rising SEMANTICS with rank
  (rank32 "dog" → rank128 "woman with dog") but the structured loc-token DETECTION FORMAT only
  re-installs near full rank. Nulls clean (E_scale/N3 = 0). Anchors correct (CEILING=1, FLOOR=0).
- **Curve shape (exploratory):** RefCOCO = HARD cliff (loc-format all-or-nothing → 0 until rank-1024);
  TextVQA = SOFT cliff (gradual 0.15→0.33→0.81) with a mid-rank **overshoot** (rank-512 R_cap=1.42,
  rank-1024=1.10, CIs exclude 1.0 — the SVD-truncated edit beats pt's own low TextVQA ANLS≈0.17;
  flagged for the adversarial pass, doesn't touch the rank-8 verdict).
- **Scope/caveats:** no-retrain SVD edit family ONLY (a TRAINED low-rank adapter is untested — the
  decisive ceiling test); RefCOCO N=1975 (full testA < 2000); answer-token R_KL bridge (prereg fig 4,
  `--mode answerkl`) + COCO deferred. Figures (`e4_capability_figures.py` @ `2bc2c1f`) pending a free
  Standard-bucket slot.
- **Infra:** g6e did NOT self-terminate cleanly here either (exit=0 but stuck `running` → `pg kill`).
  Standard (c7i/m7i) bucket full from another agent → figure job queued/retrying.

### Adversarial audit + answer-token bridge (verdict closed, 2026-05-30)
Independent adversarial agent audited the frozen result (try-to-refute). **HEADLINE SURVIVES:
yes-with-caveats.** Confirmed: RefCOCO R_cap=0 is real (0/12 `<loc>` tokens, worst-case-0 cancels in
R_cap), R_cap normalization sound (FLOOR=0, CEILING=full pt LM), nulls/anchors sane. Three caveats it
raised + how resolved:
1. **(MAJOR, now CLOSED) Pre-registered answer-token R_KL bridge (Fig.4) was unimplemented** → built
   `e4_capability_answerkl.py` (`6477bec`) and ran it (N=2000, `results/e4_capreadout_answerkl`,
   g6e exit=0). Teacher-forced KL(PG2-pt‖edited) on GT answer tokens, same frozen edit family.
   **Three-axis picture at rank-8** (answer-R_KL CIs over 9875/7333 positions):

   | task | prompt-R_KL (E4) | answer-R_KL (bridge) | R_cap (capability) |
   |---|---|---|---|
   | RefCOCO | 0.583 | 0.552 [.549,.554] | **0.000** |
   | TextVQA | 0.583 | 0.749 [.745,.753] | **0.153** |

   The edit closes 55–75% of the KL gap **on the answer tokens themselves**, yet recovers 0–15% of
   capability → **the population mismatch does NOT explain the cliff.** The cliff is
   distribution-vs-argmax: the answer-token next-token distribution is half-to-three-quarters
   recovered, but greedy generation gets the task ~0–15% right. This *strengthens* "cheap talk."
   Nulls clean (E_scale ≤0.065, N3 ≤0.048); CEILING R_KL_ans=1.0, FLOOR=0.
2. **(MAJOR, scoping) TextVQA overshoot = weak ANLS ceiling.** CEILING ANLS=0.174 (pt verbose under
   generic `answer en`; ANLS τ=0.5 rewards terse), so SVD-truncated terser answers score *higher* →
   R_cap(512)=1.42, R_cap(1024)=1.10, non-monotone. **High-rank TextVQA R_cap is NOT a literal
   capability fraction** — the headline is the LOW-rank (rank-8) readout, far from ceiling, unaffected.
   **RefCOCO is the artifact-free load-bearing evidence** (clean cliff; emits referent text but zero
   coordinates).
3. **(MINOR) 2-task generality** (COCO deferred, RefCOCO N=1975 = full testA). Disclosed.

**FINAL VERDICT (capability-grounding of GraftLM):** the no-retrain low-rank graft's KL-closure is
**not** task capability. At rank-8 it closes ~58% of the average KL gap (and 55–75% even on the answer
tokens) but installs **0%** of RefCOCO localization and **15%** of TextVQA capability; the task
capability lives in the near-full-rank tail. This narrows the cheap-install claim to "closes
divergence + restores semantics, does not install capability," resolves the peer-review's #1 caveat,
and strengthens H_high / F2 (largely irreducible). The decisive remaining test is a **trained**
low-rank adapter (this bounds only the no-retrain SVD floor). Figures: `e4_capability_figures.py`
(`de7d16d`) → fig_kl_vs_capability, fig_head_bar, fig_answertoken_kl (`results/e4_capreadout_figs`).

### Literature scan — exploit strategy (2026-05-30, workflow `graftlm-litscan`)

> ⚠️ **CORRECTION (2026-05-30, post claim-level verification) — the bullets below are SUPERSEDED.**
> A verification pass (read each paper's actual result) found this section reverse-engineered
> citations to fit our observation. **Canonical corrected reference list: prereg
> `2026-05-30_graftlm_trained_exploit_prereg.md` §12.** Summary of corrections:
> - **Biderman "KL provably decouples from accuracy" = FABRICATED** — no such theorem; that paper is
>   purely empirical. Struck. Biderman is cited ONLY for the 10–100× full-FT-vs-LoRA rank gap.
> - **Si et al. (2409.01035) cited BACKWARDS** — it argues top-k SVD directions are NOT the
>   task-specific ones ("unreasonable" to pick naive top/bottom/random). Read correctly it *supports*
>   the cliff (top-k graft moves KL, misses capability directions) and predicts ΔR_cap(top-k−rand)≤0.
> - **Zeng-Lee d/2≈1152 = expressivity CEILING, not our participation-ratio eff-rank 1440** — a
>   dimensional coincidence; "theory pins the budget" dropped.
> - **Schaeffer "mirage" INVERTED** — it needs a latent rising signal a continuous metric recovers;
>   our 0/12 `<loc>` is genuine absence = his *excluded* case. So **E-Q2 RULES OUT the metric confound,
>   does not invoke Schaeffer.**
> - **Cross-modal Info Flow (2411.18620) = MIDDLE layers, not late** — flips E-Q3's late-mask to a
>   middle-mask design.
> - Add **Small Singular Values (2410.17770)** — spectral tail carries real learned info.
> **The honest framing: the cliff is a NOVEL EMPIRICAL finding, consistent-with (not predicted-by) the
> literature.** No fabrication/inversion survives a reviewer's citation check; the grandiose version
> doesn't. (Process gate now hard: `memory/feedback_cite_verify_gate.md`.)

6-thread SOTA+theory sweep mapped to our findings. **[SUPERSEDED — see correction above] Reframe: the
cliff is the PREDICTED behaviour of low-rank edits, not a quirk** — three converging explanations:
- **Metric discontinuity** (Schaeffer "Are Emergent Abilities a Mirage?" NeurIPS 2023): an exact-match
  metric (acc@0.5 via exact `<loc>` emission) binarizes smooth continuous KL gains into a cliff.
- **KL↛capability is our NOVEL EMPIRICAL finding, consistent-with (not predicted-by) the literature.**
  Biderman ("LoRA Learns Less and Forgets Less" TMLR 2024) is cited ONLY for the empirical 10–100×
  full-FT-vs-LoRA rank gap (the empirical twin of our eff-rank 1440); the earlier "KL provably
  decouples from accuracy" attribution was FABRICATED (no such theorem) and is struck (correction box).
- **Mechanism** ("Perception Tokens" 2412.03548): structured output = emitting a NEW token TYPE =
  a generation-POLICY change, not distribution re-weighting → a no-retrain edit literally cannot make
  a never-emitted `<loc>` token the argmax, however much KL it closes. Middle-layer localized (Cross-modal
  Information Flow 2411.18620: integration peaks mid-layers, ~L10–16, not late).
- **Theory bound** (Zeng & Lee "Expressive Power of LoRA" ICLR 2024): full expressivity needs
  rank ~ d/2 ~ 1152 for Gemma-2-2b (d=2304). So the expressivity-ceiling d/2 is achievable in
  principle, consistent with but NOT predicting our participation-ratio eff-rank 1440 (1152≈1440 is
  a dimensional coincidence, not theory-pinning); installing low-rank needs near-half-embedding
  rank, NOT rank-8.
**Key:** NO paper claims a *no-retrain* rank-8 edit installs capability; every optimistic result needs
training. The genuine open contest is the RANK THRESHOLD under training — tail (Biderman / small-
singular-values 2410.17770 → high, ~1440) vs top-k (Si et al. (2409.01035) / Zeng-Lee d/2 → maybe cheaper).
Our result is therefore a citable *information-floor*, not a near-miss.
**Next experiments (proposed):**
- **E-Q2 (near-free, GraftLM-owned, run FIRST as a gate):** re-score the EXISTING frozen generations
  (`results/e4_capreadout_sweep`+`answerkl`) with a CONTINUOUS metric (mean IoU, no 0.5 threshold;
  per-`<loc>`-digit edit-distance) → how much of the cliff is a discontinuous-metric artifact vs
  genuine policy non-installation? No new training (~1–2 GPU-h re-analysis). Grounded in Schaeffer.
- **E-Q1 (DECISIVE, likely the LoRA agent's; GraftLM supplies the harness + no-retrain baseline):**
  trained low-rank adapter rank ladder {8,32,128,256,512} on the base decoder (same frozen E4 bridge +
  R_cap + `<loc>`-emission readout), top-k-SVD-init arm vs random-init arm. Smallest trained rank that
  flips `<loc>` emission 0→>0 and beats the no-retrain curve. If rank-128 installs → cheaply
  exploitable WITH retraining (moonshot alive); if near-full-rank → H_high/F2 confirmed strongest.
- **E-Q3 (localization):** late-only (L19-26) vs all-layers vs early-only trained adapter → is the
  structured-output capability a targeted late-layer sub-edit, or depth-distributed (our F2)?
**Provenance caveat:** marquee papers (Schaeffer, Biderman, Zeng-Lee, LoRA, task-arithmetic, Platonic)
are solid + correctly framed; the niche arXiv IDs (2412.03548, 2411.18620, 2410.17770, 2511.04869, Si
2025) are agent-surfaced → verify before any formal citation.

---

## Trained-Exploit project (prereg `2026-05-30_graftlm_trained_exploit_prereg.md`) — execution

Prereg corrected post-verification + committed (`1206ea1`); E-Q3 mask set locked `{all, early L0–6,
middle L10–16, late L19–25}`; E-Q1 owner = GraftLM (build now, run after freeze). Job code: E-Q2
`eq2_continuous_rescore.py` (`c91f962`), E-Q1 `eq1_trained_adapter.py` (`d65b55e`).

### E-Q2 — continuous-metric re-score (the gate)  ✅ DONE (2026-05-30)
- **Artifact:** `s3://pg-lineage-769063704696/results/eq2_continuous_rescore/out/eq2_continuous_rescore.json`
  (+ `eq2_per_example.json`, the full N=1975 table — closes the 12-gens/config storage gap so no
  re-generation is ever needed again). g6e.8xlarge L40S, exit 0, 1365 s, **self-terminated $0 idle**.
  Smoke: `results/eq2_smoke/`.
- **Method:** regenerated the no-retrain edit-family RefCOCO testA gens (greedy + seed-1337 →
  bit-identical to the frozen sweep) and scored continuous IoU (no 0.5 threshold) + `<loc>`-emission
  fraction + coordinate precision. **Provenance-first: recompute from the artifact, do not transcribe
  these for a new comparison.**
- **RESULT (recompute to cite):** R_cap on continuous-IoU vs acc@0.5, with `<loc>`-emission, per rank:

  | rank | emission [95% CI] | R_cap(cont-IoU) [CI] | R_cap(acc@0.5) | n_emit |
  |---|---|---|---|---|
  | FLOOR | 0.001 [.000,.002] | 0.000 [.000,.000] | 0.000 | 1 |
  | 8 / 32 / 128 / 512 | 0.000 [.000,.000] | 0.000 [.000,.000] | 0.000 | 0 |
  | 1024 | 0.625 [.604,.646] | 0.768 [.727,.810] | 0.802 | 1234 |
  | CEILING | 0.936 [.926,.947] | 1.000 | 1.000 | 1849 |

- **VERDICT — H_policy confirmed, H_metric (discontinuous-metric confound) REFUTED.** Through rank-512
  the continuous metric equals the thresholded metric at exactly 0 — there is **no smooth
  sub-threshold recovery**, because emission is identically 0 (nothing to partially credit). The
  acc@0.5 cliff is **genuine generation-policy non-installation**, not a metric-binarization artifact.
  This is the prediction the corrected literature supports (Si: top-k≠task-directions; Perception
  Tokens: emitting a new token-TYPE is a policy change) — and the *opposite* of a Schaeffer "mirage"
  (which needs a latent rising signal a continuous metric recovers; 0/0 here is genuine absence).
- **Decomposition:** below rank-1024 the cliff is 100% format-non-emission. The rank-1024→CEILING
  residual is **mostly emission-rate** (62.5%→93.6%); coordinate precision among emitted boxes is
  already comparable (coord-L1 0.139 vs 0.154), so once a box is emitted it is roughly as accurate as
  the ceiling's. The no-retrain `<loc>`-policy flips on only at ~eff-rank (rank-1024 ≈ 66% of params).
- **Consequence for E-Q1:** RefCOCO primary = **acc@0.5 + `<loc>`-emission** (continuous-IoU is
  degenerate-with-acc below the flip; informative only above it). The decisive E-Q1 question is now
  sharp: **does *training* flip `<loc>`-emission below rank-1024?** Trained rank≤128 flip → H_topk;
  rank≤512 → H_threshold; no flip ≤512 → H_floor.
- Pending deliverable: `fig_eq2_cliff_decomp` (acc@0.5 vs cont-IoU vs emission vs rank) — batch with
  the E-Q1 figure suite.

### E-Q1 — decisive trained-adapter ladder  ⏳ BUILT, not yet run
- Job `eq1_trained_adapter.py` (`d65b55e`): hand-rolled rank-k adapter (W+A·B), top-k init = the
  no-retrain rank-k SVD edit (free in-run apples-to-apples: eval-at-init = no-retrain, after-train =
  trained); KL(teacher‖student) distil of PG2-pt on held-out RefCOCO-val + TextVQA-train; decoder
  adapter only, all else frozen exactly as E4; image content-hash split audit HALTs on leak. Runs
  after the E-Q1 wiring smoke → recipe calibration on the rank-1024 trainable-at-full positive control
  → FREEZE.

### E-Q1 — FROZEN (`graftlm-trained-exploit-prereg` @ `25d8dd5`, 2026-05-31T04:57Z) + ladder RESULT
**Provenance-first: recompute from the S3 artifacts below; do not transcribe these for a new comparison.**
Recipe (validated + frozen on the rank-1024 PC): RefCOCO-only KL-distil of PG2-pt, lr 1e-5, 1500 steps,
batch 4, AdamW cosine warmup 0.03; decoder adapter only, all else frozen as E4. Eval RefCOCO testA
N=1975. topk init = SVD of the base→pt ΔW (eval-at-init = no-retrain rank-k edit; after-train = trained).

- **Positive control (recipe calibration).** topk rank-1024 (`eq1_pc3b`): TRAINED R_cap **0.974** ≈
  CEILING, emit 0.89 → installs at high rank (recipe valid). (Mixed-corpus `eq1_poscontrol2` DEGRADED to
  0.515 — TextVQA suppresses `<loc>` → RefCOCO-only chosen.) **random-init rank-1024 (`eq1_pc_rand{,2,3}`):
  3 runs all R_cap 0 / emit 0** (old init → PEFT side-swap + α/r scale 2 → scale 8; KL 0.5→0.21 but
  emission never crossed on). → **DECOUPLE** to a topk-only ladder. **CONFIRMED subspace-necessity at
  full rank: ΔR_cap(topk−random)@1024 ≈ 0.974** — the empirical ΔW-top-subspace is privileged/necessary
  for trained low-rank install (corrected-Si confirmed at full rank). Caveat: bounded to this budget.

- **Ladder (topk, trained) — the k\* curve** (seed 0; artifacts `results/eq1_mde128_s0`,
  `eq1_r512_topk_s0`, PC `eq1_pc3b`):

  | rank | TRAINED R_cap (seed0) | `<loc>` emit (s0) | seed1 R_cap (emit) |
  |---|---|---|---|
  | 8 | 0.000 | 0.00 | — |
  | 32 | 0.003 | 0.027 | — |
  | 128 | 0.000 | 0.00 | — |
  | 256 | 0.015 | 0.014 | — |
  | 512 | **0.347** | **0.535** (flips) | **0.151 (0.223)** — below flip |
  | 1024 | 0.974 | 0.89 | — (PC) |

  Random-init control: rank-512 **R_cap 0** / rank-1024 **R_cap 0** → `ΔR_cap(topk−random)` = **+0.347 @512,
  +0.974 @1024** (subspace-necessity at the threshold rank AND full rank). INIT (=no-retrain) R_cap = 0
  at every rank ≤512 (matches E-Q2).

  **VERDICT: H_threshold — install *onset* ~rank-512, SEED-UNSTABLE there, robust by ~full eff-rank
  (1024).** Flat ≈0 through rank-256; rank-512 is the onset but marginal/seed-dependent (seed0 crosses
  the 50% emission flip at R_cap 0.347/emit 54%, seed1 does NOT at R_cap 0.151/emit 22%) → reported
  seed-unstable per the frozen rule, not a clean `k*`; robust install (R_cap 0.974, emit 89%) only at
  rank-1024 ≈ eff-rank. So: graftable **with training in the ΔW-subspace**, **not cheap** (≤256 dead
  even trained), onset near half-eff-rank, **full** install near-full-rank — and the ΔW-subspace is
  **necessary** (random fails at every tested rank). The modality-install capability is graftable
  **with training** at moderate rank (~512 ≈ 0.36·eff-rank): training in the ΔW-subspace flips the
  `<loc>`-policy on (0→53.5% at rank-512) and recovers R_cap 0.347. **NOT** a cheap exploit (rank ≤128
  fails even trained, in the privileged subspace) and **NOT** irreducibly full-rank (512 installs
  partially). The cliff's training-escape is a mid-rank policy flip, consistent with the tail story
  (capability toward the near-full-rank tail; partial at 512, ~ceiling at 1024).
- **Seed-0 topk curve complete (8/32/128/256/512/1024) + random@{512,1024} controls + r512 seed-1
  stability — all done.** Verdict: H_threshold, onset ~512 (seed-unstable), robust by 1024;
  subspace-necessity at 512 & 1024. Artifacts: `eq1_r{8,32,256,512}_topk_s0`, `eq1_mde128_s0`,
  `eq1_pc3b`(1024), `eq1_r512_rand_s0`, `eq1_r512_topk_s1`. **Optional remaining (low value, won't move
  the verdict):** seed-1 of the floored ranks (8/32/128/256 — trivially ≈0) for a complete BH-FDR map;
  ladder figure (next).
