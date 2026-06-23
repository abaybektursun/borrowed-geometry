# FAIRSCRATCH — live research journal

Lab-notebook for the confirmatory prereg `2026-06-21_fair_scratch_access_prereg.md`. Append-only;
each entry `date · what changed · why · what's open`. The pre-unblind **prediction** is logged at
the recipe-freeze milestone (runbook step 3), *before* any confirmation read — the contemporaneous
record against HARKing (research-spec #9). Numbers resolve to artifacts; never transcribe.

---

### 2026-06-21 · Implementation + freeze prep · worktree `science/fairscratch`

**What changed.** Built the study substrate end-to-end on the laptop (control plane only):
- Read + verified the W17 harness against the tree (not the prior summary). Confirmed the M2
  confound is real and quantified from the W17 artifacts: `discovery_grid_bucket` banks
  `random_cap_r512_n16000` last-epoch CE = **1.700** vs pg's **0.930** — the random arm never
  entered the label-fitting regime at the W17 frozen recipe. That is exactly the gap this study
  closes.
- Two `w17_cell.py` passthroughs: `--decoder before` (intact `pg_before` for the §6.1 BEFORE-side
  rejection gate — the spec under-specified the mechanism) and `--max-steps` (Contrast B
  matched-train-CE). Core path unchanged.
- Three PURE control-plane modules: `fairscratch_recipe.py` (§6.1 admissibility/rejection/selection
  scorer), `fairscratch_unblind.py` (§6.0 preflight gate + §6.4 verdict aggregator), and
  `fairscratch_offline_gate.py` (data-path validation). Plus `fairscratch_dryrun.py` (§9.0) and
  `fairscratch_figures.py`.

**Gates passed (the freeze conditions, §0).**
- **§9.0 weight-free dry-run** — ALL PASS. The four named checks: s_text + paired-ΔS recover the
  analytic ΔS (0.5000, CI brackets); §6.1 gates resolve admissible / unsafe / INDETERMINATE /
  all-unsafe + the CE-tie→fewest-steps tiebreak; ladder nested + dedup audit exact; §6.4 verdict
  map hits every row (HALT / INDETERMINATE / non-result / H_construction / H_access /
  H_recipe-artifact / indeterminate).
- **Offline data gate** (`memory/feedback_offline_gate_before_gpu`) — ALL PASS on live MMLU +
  the full W17 controls (`controls_full.json`, S3-fetched, sha256 `eb50b5…` verified). Live MMLU
  `test` reproduces controls' `item_hashes` **order-exact** (14,042 items — no dataset drift, so the
  GPU cell's `assert per_item_hash == split_hashes` will hold); confirmation half = **7453** (matches
  W17's banked `n_items`); dedup audit `99842/9` exact.
- **§13 ledger** — re-verified line-by-line against the tree; every REUSED signature present at its
  cited location; both `w17_cell` passthroughs present; all NEW modules exist.

**Key parameter decisions (locked, no decision-rule change).**
- pg reproduction (§6.0) at **α=1r=512** (W17 frozen recipe: lr 5e-6, 1 epoch, batch 8, warmup
  0.03) — w17_cell defaults α=2r, so `--alpha 512` is explicit. Target = `cell_S.cap_16k.S_seed_mean`
  ≈ **0.6455**, tolerance = W17 δ_eq@16k ≈ **0.1182** → gate band [0.527, 0.764].
- §6.1 scratch search fixes **α=2r=1024** (generous to scratch ⇒ conservative for H_construction);
  grid lr∈{5e-6,2e-5,5e-5,1e-4} × epochs∈{1,3,6}; admissible bar = CE ≤ min(ln4−0.30, 0.93+0.15)
  ≈ **1.08**; rejection band = controls' `no_degradation_floor_bucket` = **0.5026**.

**What's open.** GPU phases, gated in strict §9 order:
1. §9.1 preflight — pg@16k/r512 ×3 seeds, confirmation, α=1r → reproduce W17 within δ_eq (HALT gate).
2. §9.2 controls — BEFORE-side n=0 + shuffled rows.
3. §9.3 recipe ladder (12 candidates, random arm, discovery) → admissible → BEFORE-side safety →
   freeze the fair recipe (or INDETERMINATE). **Log the prediction here, before step 5.**
4. §9.4 contrast C budget surface (discovery, secondary).
5. §9.5 unblind once on the sealed confirmation half → mechanical §6.4 verdict.

GPU capacity is the operational risk (a prior launch hit `InsufficientInstanceCapacity` on
g6e.8xlarge + p5.4xlarge). Mitigation: the aws-pg cross-bucket/cross-AZ fallback + g6e.xlarge
(same L40S, different pool) for the fanned-out cells; never wait on a dry pool.

---

### 2026-06-21 · §9.1 preflight LAUNCHED · figures smoked

- **Preflight pipeline launched** — 3 pg@16k/r512 cells (confirmation, α=1r=512, W17 frozen
  recipe), one self-driving instance `i-01951769ad1e647e0` (`results/fairscratch_preflight`),
  budget 150 min. `run_job.sh` syncs `out/` to S3 every 30 s → crash-resilient. The §6.0 gate
  (run post-hoc via `fairscratch_unblind --mode preflight`): seed-mean S_pg within W17 δ_eq@16k
  (0.1182) of the banked target 0.6455 → band [0.527, 0.764]; HALT on miss.
- **Recipe-search manifest staged** on S3 (`results/fairscratch_recipe/steps.json`, 12 candidates,
  lr{5e-6,2e-5,5e-5,1e-4}×ep{1,3,6}, random decoder, α=2r=1024, bucket eval) — launch-ready the
  instant the preflight gate passes (NOT before — §9 strict order).
- **Figures module** smoke-validated weight-free on synthetic JSON (F2 + F3 → PNG+PDF).
- **What's open.** Await preflight completion → gate → (pass) launch recipe search; (fail) HALT.

---

### 2026-06-22 · §6.0 preflight PASS · §9.3 recipe search running

- **§6.0 PREFLIGHT PASS** (instance `i-01951769ad1e647e0`, g6e.8xlarge, elapsed 6192s).
  Reproduced pg@16k/r512 (α=1r, W17 recipe) on the sealed confirmation half:
  per-seed S = 0.6424 / 0.6793 / 0.6521 → **seed-mean 0.6579** vs W17 banked **0.6455**;
  |Δ|=0.0125 ≤ δ_eq@16k 0.1182. Harness is drift-free. Per-seed train CE ≈ 0.88–0.90 (W17
  discovery 0.93). Adapters = 182 modules, **665M trainable** (r512 ⇒ ~full-decoder-scale
  fine-tune; this is why a cell is slow). pg arm CE reference for §6.1 cond2 ≈ 0.89 ⇒ admissible
  bar ≈ min(ln4−0.30=1.086, 0.89+0.15=1.04) ≈ **1.04**.
- **Capacity battle (recorded honestly).** First recipe launch split into 2 pipelines (low-lr→G
  bucket, high-lr→p5/P bucket) to parallelize. BOTH failed at launch: g6e.8xlarge + g6e.xlarge =
  `VcpuLimitExceeded` (the preflight g6e.8xlarge was still draining the 32-vCPU G quota — gotcha
  #13) AND `InsufficientInstanceCapacity`; p5.4xlarge = `InsufficientInstanceCapacity` (no H100).
  Per the skill (never wait on a dry pool), **consolidated to ONE 12-candidate pipeline** on a
  broad single-L40S type list (g6e.{xlarge,2xlarge,4xlarge,8xlarge} — different capacity pools,
  all 1× L40S 48GB). Landed on **g6e.2xlarge** `i-087b921a4684f342b`.
- **§9.3 recipe ladder running** — 12 candidates (lr{5e-6,2e-5,5e-5,1e-4}×ep{1,3,6}, random
  decoder, n=16k, r512, α=2r=1024, bucket eval, seed 1337), ordered cheap→expensive (1-epoch
  first ⇒ fast wiring validation + CE landscape). Budget 16h; incremental S3 bank every 30s;
  pipeline aborts fail-loud on any cell failure (fast bug detection). `fairscratch_recipe.py`
  selects post-hoc: admissible (CE ≤ 1.04) ∧ safe (BEFORE-side ≥ 0.5026) → lowest-CE.
- **What's open.** Recipe ladder → admissible set → BEFORE-side safety wave (`--decoder before`,
  admissible only) → freeze recipe + **log the pre-unblind prediction** → decision cells (scr*,
  scr=CE) + contrast C → unblind.

---

### 2026-06-22 · §9.3 recipe ladder 10/12 + DISCOVERY CE landscape (sanity check)

**Operational.** Recipe ladder reached 10/12 cells (all `ok`) on `i-087b921a…` at 13.6h. Cells run
~25% slower than estimated (665M trainable r512 params); the in-instance `timeout 57600s` (16h,
run_job.sh:54) would clip the last two 6-epoch candidates (`lr5e-5_ep6`, `lr1e-4_ep6`).
**Recovered** by launching two parallel pipelines (RP1 `i-0821564a…`, RP2 `i-07eaa205…`,
g6e.xlarge, 24-vCPU quota headroom): the 2 missing random cells **plus all 4 BEFORE-side safety
cells** (`--decoder before`, 6-epoch, the §6.1 rejection gate for the admissible set). No cells
lost; the ladder will be complete.

**DISCOVERY CE landscape (bucket half — NOT the verdict; informs the pre-unblind prediction).**
Random-decoder last-epoch train CE vs epochs (α=2r=1024, n=16k, r512):

| epochs | random train CE | random bucket acc | (pg @ 1 epoch: CE 0.89, acc 41%) |
|---|---|---|---|
| 1 | ~1.72 (> ln4) | ~25% chance | only the 6-epoch row clears admissibility |
| 3 | ~1.35 | ~25% chance | (CE bar ≈ min(ln4−0.30, 0.89+0.15) ≈ 1.04) |
| 6 | **~0.12** | **~26% chance** | random MEMORIZES yet does NOT generalize |

**Reading (discovery-side, hypothesis-to-kill).** The random decoder only enters the label-fitting
regime at 6 epochs, where it drives train-CE to **0.12** (far *below* pg's 0.89 — it overfits the
16k labels) **yet its held-out bucket accuracy stays at chance (~26%)**. pg reaches CE 0.89 in ONE
epoch and gets **41%**. This is a textbook **construction** signature on discovery: equal-or-better
label fit, far worse generalization ⇒ the pretrained init carries inductive structure the random
decoder cannot reach at this budget. *This is a DISCOVERY observation; the H_construction/H_access
verdict is decided ONLY on the sealed confirmation half by the decision cells (§9.5).*

**Pivot.** Only the 6-epoch candidates are admissible (frozen impl: cond2 = `ce_rnd ≤ ce_pg+0.15`,
one-sided — admits the overfit fits; the SAFETY gate handles over-aggression, NOT admissibility;
prose "within 0.15 of" noted as one-sided in the frozen, dry-run-tested code). W17 found α=2r at 3
epochs already degraded the intact decoder 8–16 pts → the 6-epoch BEFORE-side cells may all be
UNSAFE → status `all-admissible-unsafe` (a meaningful outcome: scratch can fit labels only with
instrument-breaking aggression). The 4 BEFORE-side cells (running) decide whether a fair recipe
exists.

---

### 2026-06-22 · §9.3 recipe freeze RESULT + PRE-UNBLIND PREDICTION (logged before any confirmation read)

**§6.1 recipe scorer ran** (`results/fairscratch/fairscratch_recipe.json`): **STATUS =
`all-admissible-unsafe`, FROZEN = False, chosen = None** (`ce_pg=0.8902`, bar=1.0402, band=0.5026).
- Admissible (CE ≤ 1.04): the three 6-epoch recipes — lr2e-5 (CE 0.115), lr5e-6 (0.119), lr5e-5 (1.021).
- ALL UNSAFE on the intact BEFORE side: bucket acc 28.6 / 47.7 / 26.3 % (< 50.26% band). lr1e-4 ep6
  diverged (CE 1.37, didn't fit). Every 1- and 3-epoch recipe never fit (CE 1.34–1.76 > 1.04).
- ⇒ **No recipe is both fair-to-scratch (fits labels) AND instrument-safe.** Per §6.1, do NOT relax
  the gate post-hoc → frozen confirmatory verdict heads to **INDETERMINATE-untrainable** (§1.4: a
  lower bound on construction cost — the readout needs structure no cheap admissible+safe
  from-scratch recipe installs).

**Discovery readout (basis; firewall: NOT used for selection, which is train-CE only).** Every
admissible scratch 6-epoch recipe gives discovery S_recover ≈ 0 (lr5e-6→**0.041**, lr2e-5→**0.081**,
lr5e-5→−0.048) — chance, despite train-CE 0.12 ≪ pg's 0.89. pg recovers S≈0.65. The scratch arm
MEMORIZES the labels yet does not generalize at all.

**PRE-UNBLIND PREDICTION (contemporaneous; the contrast has NOT been read on the sealed half).**
I predict **H_construction**. Specifically, the post-freeze exploratory confirmation arm — scratch
at the *gentlest admissible* recipe (lr5e-6 ep6, the least instrument-damaging, before-side 47.7%
≫ chance so the readout is largely intact) on the SEALED confirmation half — will give
**S_scr\* ≈ 0** (within δ_eq of the FLOOR), vs the banked **S_pg = 0.658**. Reasoning: the random
decoder cannot reconstruct the deleted text-QA computation at n=16k/r512 — it either fails to fit
(≤3 epochs) or memorizes without generalizing (6 epochs), and its only label-fitting recipes also
degrade the intact instrument. The pretrained substrate is required for *reachability*, not merely
compute. W17's +0.64 thus SURVIVES its strongest control (it was not a crippled-recipe artifact).
*If instead S_scr\* turns out large on the sealed half, this prediction is wrong and the verdict
flips toward H_access/H_recipe-artifact.* Logged 2026-06-22, before launching the confirmation cells.

---

### 2026-06-22 · Contrast C (DISCOVERY budget surface) — scratch flat at ~0 across all budgets

Scratch @ lr5e-6/ep6, discovery half, S_recover vs budget (the F1 access ladder, scratch line):

| n | 0 | 64 | 256 | 1000 | 4000 | 16000 |
|---|---|---|---|---|---|---|
| scratch S_disc | ~0 | −0.050 | 0.047 | 0.012 | −0.056 | 0.041 |
| scratch train CE | — | 1.234 | 1.160 | 1.076 | 0.942 | 0.119 |
| (pg S_disc, W17 banked) | — | −0.02 | −0.03 | −0.02 | 0.33 | 0.65 |

**Reading (discovery).** Scratch recovery is **flat at the FLOOR (~0) at every budget** — it never
catches up, while pg *rises* to 0.65 by n=16k. Serendipitous matched-train-CE point: at **n=4000
scratch reaches CE 0.942 ≈ pg's 0.89** yet gets **chance** acc (23.9%) — the access/construction
discriminator (equal label-fit, worse readout) lands on **CONSTRUCTION**, not access. (DISCOVERY;
the sealed confirmation read EC1/EC2 is in flight.)

---

### 2026-06-23 · UNBLIND + critic-before-belief (a caught gap = a process win)

**Unblind (one read, all 3 scr* seeds + n0 + pg).** Sealed-half: S_pg=0.6579, **S_scr*=0.0525**
(per-seed 0.059/0.065/0.033, acc ~26% ≈ FLOOR), **ΔS_A=0.6054 [0.5577, 0.6554], p=0.0005, BH-sig,
7.4× δ_eq@16k (0.0814)**. Adapter-seed spread 0.032. Frozen verdict **INDETERMINATE-untrainable**
(`all-admissible-unsafe`) → H_construction support. Pre-registered prediction (committed `83ce305`
pre-read) **confirmed**. Result doc: `2026-06-23_fair_scratch_access_result.md`. F1/F2/F3 generated.

**Critic pass (independent adversarial agent, verified from raw artifacts).** Verdict: central
claim **SOUND** — all headline numbers reproduce byte-exact from the cells; aggregator
deterministic; gate code + prereg byte-identical to the freeze tag; verdict label is the
mechanically-correct branch; generation firewall intact; figures regenerated post-result (no
desync). The instrument-artifact alternative (did the unsafe recipe break the scratch readout?) is
convincingly rebutted: BEFORE-side 47.7% ≫ chance while scratch reads ~26% ≈ FLOOR under the SAME
recipe — a uniform readout break would have collapsed BEFORE-side too.

**Caught gap (blocker on wording, fixing now).** The pre-registered **≥2-decoder-draw control**
(§5/§7/§8 threat #5) was NOT run: every random cell used `--decoder-seed -1` → the SAME FLOOR
Gaussian draw (1337); only the *adapter* seed varied. So "seed-stable" covered adapter-seed
stability only; draw-specificity was untested + undisclosed. **Closing it** (not just disclosing):
launched draw-1338 confirmation cells (scr* lr5e-6/ep6 × 3 adapter seeds, `--decoder-seed 1338`,
`i-02c2794…/i-0fac915…/i-0feb7c3…`). On completion: re-aggregate over 6 scr* cells (3 seeds × 2
draws), update the result doc numbers + figures, finalize the §11 grid. Other should-fixes (soften
"largely intact" → ~5-pt-degraded-but-≫chance; state Contrast B not-executed/a-fortiori; clarify the
0.12≪0.89 CE comparison crosses recipes by design) applied to the result doc.

---

### 2026-06-23 · threat #5 CLOSED + finalization

**Decoder-draw control closed.** Second Gaussian draw (1338) confirmation cells: S_scr* =
−0.047 / 0.028 / −0.044 (acc ~24% ≈ FLOOR) — the second independent draw ALSO recovers chance, so
scratch non-recovery is **not draw-specific**. Re-aggregated over the full pre-registered decision
cell (**3 adapter seeds × 2 decoder draws = 6 scr* cells**): S_pg **0.6579**, S_scr* **0.0157**,
**ΔS_A 0.6422 [0.5961, 0.6926], p_adj 5e-4, BH-sig**, δ_eq@16k **0.1611** (now includes draw
variation), **ΔS_A 4.0× δ_eq**; scr* spread 0.112 < δ_eq → gap_stable. Verdict unchanged:
**INDETERMINATE-untrainable (`all-admissible-unsafe`) → H_construction**.

**Finalized.** Figures regenerated (post-addendum, no desync); result doc updated with the 6-cell
numbers + the critic's should-fixes (#8 "largely intact"→~5-pt-degraded-but-≫chance; #9 Contrast B
not-executed/a-fortiori; #11 CE-comparison crosses recipes by design); indices updated
(paligemma2/README + RESEARCH_INDEX, label + own numbers). Compute ≈53 GPU-h (r512=665M trainable,
~3–4× the prereg's 13–17 estimate — disclosed). **Study complete.**
