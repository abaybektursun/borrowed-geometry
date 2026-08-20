# GUTENBERG — execution journal

Live from 2026-08-19. Prereg: `2026-08-19_gutenberg_program_spec.md` (freeze tag pending
`gutenberg-freeze-v1.0`). Worktree `../ntm-frozen-gemma-gutenberg`, branch `science/gutenberg`.
Every number cites its artifact; none is carried from prose.

## 2026-08-19 — S1 open: ledger re-verification (pre-freeze)

What changed: the §8 reuse ledger was re-verified at the artifact, and the findings forced
twelve pre-freeze amendments (spec §0.5). The load-bearing ones:

- `energy_matched_subspace` surface verified at `infra/pg/conserved_core_probes.py:237`
  (tol/max_resample as specified; the silent closest-attempt fallback is real — the caller-side
  realized-energy assert in `v1_ablation.py:239-242` is the standing mitigation and is kept in
  every GUTENBERG use).
- The 24-FT invariant-core banks EXIST banked: `results/copernicus_a1_banks/out/a1_banks.npz`
  (n_ft=24, k_grid incl. 32, core=bottom-k of q_proj consensus Gram, per-bank sha256;
  manifest_sha256 ca2aa04b…). GB-A/GB-1 consume them; no 24×12GB Gram rebuild.
- The `amundsen_reader_gain.json` generator was NEVER COMMITTED (commit 1589038a holds only
  artifact + journal). GB-2 is NEW code behind a g2b reproduction gate (AM-0.5.4).
- Instrument-identity confound FOUND in the draft's chain: FUNC (§2) ablates q+k inputs
  (`invariant_core_func.py:227-233`); AM-1/1b/3 (§3–4) ablate q-in only (`v1_ablation.py:134`).
  Recorded as AM-0.5.6; GB-1 gains a q+k bridge rider; GB-6 must site-tag every cost.
- 14B energies for anti32/bottomsigma32/topsigma32/topenergy128 exist NOWHERE (checked
  `amundsen_am1_arm_shares.json`, act gate, S3) — GB-3's payload extended to measure + bank them
  (AM-0.5.5), which is what makes GB-4 possible.
- Census banks verified on S3: g2b (36 files, 18L × core/anti) and 14B prefix present.
- `am1b_spectral.json` manifest + `shackleton:v1-14b` ECR image are GB-3's environment-identity
  substrate; image availability check delegated to the infra agent (BLOCKED-WITH-UNLOCK if gone).

Why: reuse-ledger row "REUSED | verified" means exists, not works (MENDEL lesson); every row was
re-opened.

Open: implement gutenberg_core + jobs, dry-run gates, freeze tag, dispatch (GB-3 rental first).

Director predictions already registered in spec §7 pre-freeze; executor adds none.

## 2026-08-19 — freeze + S1 dispatch + first verdicts

FROZEN: `gutenberg-freeze-v1.0` @ 8e0abed2 (dry-run gate 19/19, policy tests 24/24, ledger table
updated in-spec). Dispatch: GB-3 infra agent (vast; ECR image verified, reaper redeployed with
gutenberg_ prefix, EC2 preflight in flight), pg jobs GB-A/GB-2/GB-1.

**Process defects caught and fixed (wins of the process, reported in full):**
1. Three concurrent `pg run` launchers race on /tmp/pg_code.tgz (IncompleteBody on code upload) —
   the "one launcher at a time" memory rule violated; relaunched serially with --detach.
2. First-launch jobs died at the END on `copernicus_core.provenance()` (git absent on instances —
   the MENDEL aggregation-block lesson recurring in the job shell, which the weight-free dry run
   does not execute). Fixed: launch-time stamp file `infra/pg/gutenberg_provenance.json`,
   fail-loud reader in gutenberg_core. GB-1's first instance killed before wasting its run.
   Fresh prefixes used (stale-STATUS gotcha). Cost of both defects: ~$0.15 of CPU time.

**GB-2 instrument VALIDATED before the crash: the g2b reproduction gate PASSED (153 checks)** —
the NEW reader-gain code reproduces the banked `amundsen_reader_gain.json` table (deterministic
rows rel<=1e-3; fresh haar within ±10%). AM-0.5.4's gate is discharged; 14B table in flight (v2).

**GB-A [THE MDE] BANKED: DISTINCT.** median Jaccard = 0.0586 (frozen bar: >=0.5 SAME-OBJECT,
<0.3 DISTINCT), rotation-null median p95 = 0.0080; ALL 18/18 layers above the per-layer null p95
(0.0085); depth trend 0.03 (L1-L5) -> 0.145 (L17). Reading: the 24-FT invariant core and the g2b
census core are DISTINCT objects sharing structure ~7x beyond chance. The paper takes the
MULTI-SUBSTRATE structure; every number gets substrate-tagged in GB-6. Director prediction
(DISTINCT, p=0.6) LANDED. Artifact: `results/gutenberg_gba_v2/out/gutenberg_gba_overlap.json`
(a1 bank hashes verified in-job against manifest ca2aa04b).

**GB-B re-derivations (artifacts, not prose):**
- A1 existence row: draft's "75/75, z≈−412" is WRONG — the artifact
  (`2026-06-13_invariant_core_full2_partial.json`, recomputed from verdict_by_k) gives
  **79/79 BEYOND_NULL_below at every k** (mean z: −385.6 @k8, −535.1 @k32, −758.9 @k128);
  "−412" is row0's single-matrix z (q_proj L0 k8 = −411.8). GB-6 fixes §1 + A1.
- A2 "114× mid-σ" row: 114 is `q_vs_k_same_layer_overlap_x_random_k8` (triv artifact) — a
  q/k-SHARED-band statistic, not a mid-σ one. Mid-σ evidence = σ-ratio 0.651/0.824/0.911
  (k8/32/128) + top-overlap below random 27/36 @k32. GB-6 relabels.
- A3 FUNC row: +49.138 / +2.063 / +1.106, ratios 23.82×/44.43×, base ppl 22.4258, BH p=0 all
  VERIFIED at `results/invcore_func/out/invariant_core_func.json`. BUT "17/18 layers" is the
  ENERGY-CARRIER count (L0 the lone inert; ratios 2.5–7.0× at k=128) — the cost was measured
  whole-decoder, not per-layer. GB-6 rewords §2.
- λ32/λ31 knob row: NO column-side artifact exists (only row-side λ33/λ32 = 1.001–1.023,
  b1_rowside doc). `gutenberg_gbb_spectrum` job written to bank the true consensus-Gram spectrum;
  dispatch when Standard quota frees; fallback = scope the §E sentence to the row-side artifact.
- ERLANGEN delivery pair 16.25×/0.201×: lives in the post-critic ERLANGEN result doc with CIs;
  measured on the FRESH 5-FT core (erlangen_basis scope field is explicit: "NOT the 24-child
  invariant core"). Pre-specified response taken: GB-6 scopes the §C sentence to same-class
  consensus cores and cites the 5-FT provenance.

**GB-C BANKED** (`2026-08-19_gutenberg_gbc_priorart.md`): NO-SCOOP on the inversion (4 query
families, 3 nearest works distinguished); Chen et al. Thm 2 quote captured (naming note stands);
2608.05136 + OrthoAdam both NO-SCOOP; "HOPE (Mobahi & Bartlett)" EXISTS (arXiv:2607.21366) but is
deletion-instrument prior art, not optimizer geometry — re-scope or drop; Puccetti title
corrected; structural-origin cluster = arXiv:2605.06611 (+survey 2604.10098, anatomy 2603.05498).

**GB-D findings so far (g1_metrics verified):** G1 HAS RUN (MIXED; AM-1 target critic CONFIRM;
"VOID token must travel") — draft gate §F.1 is satisfied, drop its †; estimator declaration
verified (per-window 4.97 vs corpus 5.95 — draft §3 quotes per-window, and A5's positive-control
number 103.58 is CORPUS-aggregate while the contrast is per-window: GB-6 states both); MN-6
verdict LORA-RESPECTS-CORE at artifact (40 adapters, 4320 cells; sink-below-energy-control delta
−0.0128, CI clear of zero) — the exact "39/40" per-adapter count needs the mn6 atlas recompute at
GB-6 write time.

Open: GB-1/GB-2 v2 in flight; GB-3 preflight on EC2; GB-D full-sentence sweep in GB-6's pass.

## 2026-08-19 — GB-1 BANKED: **INVERSION-HOLDS on the paper's primary object**

Artifact: `results/gutenberg_gb1_v2/out/gutenberg_gb1_verdict.json` (+ `gb1_arm_shares.json`,
`gb1_act_gate.json`, `gb1_window_nll.json`, `gb1_banks.npz`). Object = the BANKED 24-FT invariant
core (a1_banks core/32/L, per-bank sha256 asserted in-job), PG1 blank-image eager forward,
98×512 wikitext-103 windows, paired by window id.

**Gates, all passed before any contrast was read:** eager asserted; ppl(none) = 22.0297 (band
[18,28] — the sdpa failure mode reads ≈36.8, so the instrument is the right one); ACT gate
LIVE-candidate with core32 holding **16.0×** the Haar energy share (0.2414 vs 0.01506);
positive control topenergy32 = +10837.7 ΔNLL vs haar-max 0.2057 → **52694×** (bar: ≥10×);
energy match verified two-directionally — realized shares core32 0.24140 vs energymatched
0.24248/0.24189/0.24497, worst matched-layer error **1.84%** (bar ≤10%), 1 of 18 layers below the
k/d random floor (disclosed, L0 — the same lone inert layer FUNC found).

**Site q (AM-1's exact instrument, confirmatory):**
| arm | ΔNLL per token [95% CI] |
|---|---|
| core32 (the object) | **0.15221** [0.14550, 0.15942] |
| energymatched32 (×3 pooled) | **0.44175** [0.42851, 0.45641] |
| specmatched32 (×3 pooled) | 0.37080 [0.35720, 0.38485] |
| haar32 (×3 pooled) | 0.00658 [0.00571, 0.00746] |
| bottomsigma32 | −0.00037 [−0.00078, 0.00002] |
| topsigma32 | 4.09743 [4.04893, 4.14696] |
| topenergy32 | 6.20043 [5.98284, 6.41204] |

**E/C = 2.902× [2.738, 3.084]**, CIs disjoint ⇒ frozen rule returns **INVERSION-HOLDS**. Core is
cheaper in **98 of 98** windows. **S/C = 2.436× [2.307, 2.589]** while specmatched removes ~15%
LESS energy (0.199–0.208 vs 0.241) — same direction as the 14B rider.

**Site qk (FUNC's instrument, the AM-0.5.6 bridge, exploratory):** E/C = 2.025× [1.962, 2.095],
core cheaper 98/98, core32 costing 1.16830 nats (≈7.7× the q-only cost — consistent with FUNC
ablating a strictly larger read surface). **The inversion is instrument-independent.**

**What this does to the program:**
1. **H_14B-only is KILLED** (its stated killer: GB-1 reproducing the inversion with disjoint CIs).
   Director prediction "INVERSION-HOLDS, p=0.65" **LANDED**.
2. **The claim chain now closes on ONE object.** On this single object, one run, one instrument:
   against Haar the core looks strongly load-bearing (0.15221/0.00658 = **23.1×**, reproducing §2's
   old reading in kind at k=32), and against the energy-matched twin it is **2.9× cheaper**. §1→§3
   no longer needs a substrate bridge; the 14B AM-1/AM-1b becomes what the draft's §E asked for and
   did not have — a **second-family replication** of the inversion.
3. GB-A's DISTINCT verdict still governs §4–5: the dose ladder (AM-3) and reader gain live on the
   g2b **census** core, a distinct object, and stay substrate-tagged. The paper is
   "one primary object + a second-family replication + a distinct-object mechanism section",
   not "one object throughout" and not the feared four-substrate mess.
4. **Numeric firewall observed:** core32's ΔNLL here (0.15221) sits near the banked 14B value
   (0.15247). This is a COINCIDENCE across a generation firewall — different model, different base
   ppl (22.03 vs 6.19), different core construction. Recorded here so no later reader mistakes it
   for agreement; only the ratios (2.90× vs 4.96×) may be compared, and they differ.
5. Effect-size honesty: the inversion is ~2.9× on the primary object vs ~5× on the 14B census core.
   §3 must quote per-object ratios, never a single "5×".

New free rider dispatched off the back of this: GB-5 now also answers §C's unquantified
"not the BOS/attention-sink" bullet from the banked position-0 energies (same artifacts, $0).

## 2026-08-19 — GB-2 BANKED: the reader-gain mechanism REPLICATES on a second family

Artifact: `results/gutenberg_gb2_v2/out/gutenberg_gb2_reader_gain.json`. **Reproduction gate
PASSED (153 checks)** — the NEW instrument reproduces every deterministic banked g2b row to
rel ≤ 1e-3 and lands fresh Haar draws inside ±10%, so the 14B numbers come from a validated
instrument (AM-0.5.4 discharged).

Qwen2.5-14B, 48 layers, medians of ‖WU‖²_F/k, as ratios to a Haar draw at the same site
(**ratios only** across the firewall — the g2b values are a different generation and are never
pooled):

| site | 14B core/haar | g2b core/haar (banked) | anti/haar (14B) |
|---|---|---|---|
| q_proj (definitional site) | **0.255** | 0.131 | 2.55 |
| k_proj | 0.421 | 0.504 | 0.78 |
| v_proj | 0.247 | 0.512 | 1.64 |
| gate_proj (off-path reference) | **0.741** | 0.870 | 1.68 |

**The ordering replicates exactly**: core attenuated at all three sites that read the tensor,
nearest to parity at the off-path gate_proj, anti amplified. Anchors behave: bottomsigma32 gain
2e-05 (the null space), topsigma32 27.05, and the three `haar_ablation_s{0,1,2}` draws — the
ACTUAL banks the ablation ablated, reproduced from v1_ablation's rng(1337) sequence — read
2.154/2.154/2.177 against the fresh-draw median 2.161, confirming the gains describe the arms
that were actually costed. **§5's mechanism is no longer one-family.** GB-4's gain column is now
in hand (topenergy32 1.941, topenergy128 2.096, anti32 5.504 — the two held-out banks included).

## 2026-08-19 — GB-5 BANKED (exploratory rider): two free findings, one of them awkward

Artifact: `results/gutenberg_gb5/out/gutenberg_gb5_rmsnorm.json` (gemma-2b, 18 layers,
per-coordinate rank statistics; register: EXPLORATORY, no frozen claim rides on it).

**1. The RMSNorm account, operationalized per-coordinate, does NOT hold.** median Spearman
ρ(reader gain, effective LN gain²) = **−0.459**, and the per-layer sign is unstable (+0.78 to
−0.85). Director prediction ("tracks in rank, not magnitude", p=0.6) **MISSED**. Precision
matters here and the paper must not overclaim the refutation either: Chen et al.'s Thm 2 is an
OPERATOR-NORM bound on the RMSNorm Jacobian (‖J‖ ≤ ‖γ‖_∞/rms(x)), not a claim that per-coordinate
column norms track γ. So this is evidence against the *per-coordinate extension* of that account,
not against the theorem. §5 keeps the citation as "consistent-with" and now says the
per-coordinate version was tested and failed.

**2. "High energy, low gain" holds at the COORDINATE level, independently of any subspace.**
median ρ(reader gain, carried energy) = **−0.396**, and −0.294 after partialling out the LN gain.
Coordinates that carry more activation energy are read *less*. This was free, it is on the
substrate §4–5 use, and it is a genuinely new corroboration of the paper's central mechanism by a
statistic that involves no bank, no null, and no ablation. (Rank statistics throughout; monotone
transforms of energy are immaterial. Registered as consistent-with, not a law.)

**3. The §C "not the BOS/attention-sink" bullet is too strong as written — GB-5 fixes it with a
number.** The core's top-32 leverage coordinates overlap the top-32 position-0 (BOS) energy
coordinates **15 of 32 (median), against a chance level of 0.5/32 — ~30× chance** (per-layer 3 to
20, rising with depth). The overall rank correlation is weak (ρ = +0.093), and position 0 carries
only **0.13%** of total energy, so the resolution is precise and defensible: *the object is not
the BOS position and does not live on BOS energy, but it substantially shares the BOS-spiking
residual COORDINATES.* Denying the relation would have been wrong; §C now states the coordinate
overlap and the energy share, and the §E naming note vs Chen et al. becomes stronger for it
(their token-position object and our weight-input object sit on largely the same coordinates).

## 2026-08-19 — GB-D audit + AM-0.6.1 amendment (GB-A had no ceiling)

Swept the draft against the MENDEL verdict ledger (`mendel_arms.tsv` + `mendel/*.json`). Findings
that change the paper:
- **Draft gate §F.1 is already satisfied**: G1 HAS RUN (MIXED; AM-1's target audited CONFIRM).
  Drop the gate, carry the qualifier: "the VOID token must travel with every downstream use."
- **MN-2 ENERGY-ONLY is a strengthener on the NEW primary object** (`results/mendel_ftfam_v1`,
  the same 24-FT family): write-side motion into the sink runs 0.04126 vs energy-matched 0.12099
  and haar 0.12498, with ALL 2592 cells below the band. So on one object the core is avoided
  *below* its energy-matched band (write side) AND cheaper than its energy-matched twin (read
  side, GB-1). Its failed half travels too: the functional leg FAILED (ρ_sink +0.264 vs the
  total-‖ΔW‖ incumbent −0.474).
- **MN-6 LORA-RESPECTS-CORE** confirmed at artifact (40 adapters, 4320 cells, matched-subset
  −0.01325 [−0.01404, −0.01244], 39/40; 39.7% of energy controls were initially unmatched and the
  recompute survives — `mendel/mn6_energy_match_recompute.json`). B7's sentence is safe to add
  WITH the recompute citation.
- **MN-3 NO-TRANSFER / MN-4 NO-REACH / MN-5 NO-TIER-BEATS-DW** are all consistent with the draft,
  which claims no storage and no transfer. §C gains "not a transferable feature subspace" with
  MN-3's numbers, and the negative-ceiling instrument note (pi0/pi05 full-stream ceiling −0.083)
  stays out of the paper as an instrument fact.
- **MN-12 exposed a hole in GB-A** — see below.

**AM-0.6.1 registered (spec §0.6), rule frozen BEFORE the datum exists.** GB-A has a floor (the
rotation null, 0.0080) and no CEILING: nothing said what two independent estimates of the SAME
object score. MN-12 makes that concrete — the core is only partially reproducible under
family re-draws (median 0.4545 vs a 0.5 bar, q_proj 0.333; a COORDINATE-set statistic at k=8,
NOT value-comparable to GB-A's k=32 subspace Jaccard, cited only for the qualitative fact).
GB-A2 therefore splits the frozen 24-delta manifest into two disjoint halves of 12 (repos sorted,
even→A, odd→B), builds both consensus Grams in ONE pass, and measures GB-A's exact statistic
between the halves. Verdict branches CEILING-CLEAR / INTERMEDIATE / CEILING-COLLAPSE are frozen
in `gutenberg_core.gba2_ceiling_verdict` with a test proving all three are reachable; under
COLLAPSE, GB-A re-registers as AMBIGUOUS-BY-CEILING and the paper says the two cores are not
resolvable with this instrument. Riders on the same pass at no extra cost: the GB-B λ-knob
spectrum (no column-side artifact exists anywhere in the corpus) and J(half, full).

Fail-fast preflight built into that job: G_full = G_A + G_B, and its bottom-32 must reproduce the
BANKED a1 core at J ≥ 0.99 on all 18 layers before any new number is trusted.

**Process defect caught in my own code, pre-launch:** I hardcoded GB-A's median into the rule
input and transcribed it wrong in the 4th decimal (0.058647 vs 0.058575). A self-check against
the artifact caught it; the job now READS the value from GB-A's JSON and never transcribes it.
This is the house provenance rule earning its keep inside a single session.

## 2026-08-19 — GB-7(a) blind different-model score: **SOLID (19/24)**, and it found a real bug

Register: blind, different model, given ONLY the built PDF text and the figure — no repo, no spec,
no journal. Verdict **SOLID**, "one pre-registered test away from ENDURING, one undisclosed
construction detail away from MEDIOCRE". Director prediction (§7: SOLID at first pass, p=0.7)
**LANDED**. Per-dimension: question 3 · claims discipline 2 · nulls/controls 3 · falsifiability 3 ·
mechanism honesty 2 · artifact/repro 2 · robustness 2 · information 2.

The swing observation it named is exactly GB-4: if the two-factor surface lands held-out against
energy-alone, reader gain stops being a correlate and the paper goes ENDURING. That arm is
already frozen and queued, which is the right place for it to be.

**It caught a defect I introduced in the GB-6 rewrite, and it is the program's own house failure
mode.** §2, writing about O1, quoted the weight-null-space overlap (0.038, 2.4× chance) and a
reader gain (4e-5) that belong to **O2** — a substrate crossing inside the very firewall the paper
declares two sections later. The f_perp-class conflation, committed by me while fixing the
f_perp-class conflation. Response: not a re-wording but a measurement — **GB-2b** (post-critic
arm, launched) computes reader gain at q/k/v/gate_proj AND the singular-subspace overlaps on O1's
own banks against PG1's own decoder weights, same instrument as GB-2, so §2 and §5 will both be
about the object §3 is about. This also closes the reviewer's second-weakest-point: the mechanism
had never been measured on the object carrying the phenomenon except via the VOID-tagged arm.

Other findings accepted and fixed in the paper (all real):
- **The VOID token did not travel.** The abstract and R3 quoted the 14B 4.96× with no qualifier,
  contradicting Appendix B's own stated policy. Fixed in both places.
- **The energy-matched null's construction was undefined**, leaving open a reading where the twin
  was a ~500-dim subspace or a 4× over-subtraction — both of which would bias our way. Neither is
  what runs: it is a rank-32 orthogonal projection drawn inside the top-m eigenspace, so dimension
  and operation are held fixed and only directions differ. Now stated in §3. (Had the reviewer's
  alternative been what ran, the honest headline would have become the spectrum-matched 2.44×.)
- **The existence row led with z.** A rotation null has almost no variance, so z=−759 is partly a
  fact about the null. Now leads with effect size (median real/null 0.19/0.33/0.45 at k=8/32/128,
  range 7e-6 to 0.64) and adds the well-posedness check: a consensus band needs ≥ d/rank(ΔW)
  fine-tunes for the Gram to have no forced kernel — 8 for multi-query k_proj at d=2048, 1 for the
  square types — and 24 clears it for every type, which the 5-FT cores elsewhere do not.
- **"Re-prices published results" was refuted by our own positive control** (top-energy
  coordinates cost 4 orders of magnitude more than the Haar band — for THOSE objects energy does
  buy deletion cost). Scoped to a claim about method, not about anyone's result.
- **O2/O3's construction was never defined in the paper.** Now defined in Appendix E.
- Also fixed: the k_proj double standard (bottom-k selection vs reader gain — different uses of
  one architectural fact, now explained), the complement's off-path amplification (1.5× at
  gate_proj, visible only in the figure, unexplained and now disclosed), the dose rule's post-hoc
  switch stated as a degree of freedom, and §8's benchmark sentence changed from "buys no
  capability" to "this benchmark has no headroom and cannot speak to it".

**The novelty challenge is the most serious finding and is under independent verification.** The
reviewer named four prior works, one of which (arXiv:2604.20682, "Variance Is Not Importance",
April 2026) allegedly states the energy/function separability thesis in its title on two families,
and another (arXiv:2605.16600) allegedly reports alignment updates concentrating ALONG principal
q/k input directions — prima facie the OPPOSITE SIGN to R1 on the same matrix class. If both hold,
that is either a genuine regime boundary (preference alignment vs supervised VQA fine-tuning) or
one of us is wrong, and silence is not an option. A verification agent is checking all four at
their arXiv sources before any citation is written, because a hallucinated ID cited is far worse
than an unresolved one. GB-C's earlier NO-SCOOP used different query phrasings and did not reach
these; that is a limitation of that sweep, recorded.

Assessment of the tier itself: SOLID is the right verdict for what is currently banked. The
reviewer's own runner-up downside scenario (the energy-matched arm being operation-mismatched) is
now closed by disclosure, and the upside scenario is GB-4.

## 2026-08-19 — GB-2b/GB-2c BANKED: the mechanism, measured on the primary object at last

**GB-2b** (`gutenberg_gb2b_o1gain.json`) put reader gain on O1 for the first time, and it is a
deflating number for the headline: at q_proj the band reads **0.716×** a Haar subspace, not the
0.131× the paper has been quoting. That 0.131× is **O2's**. Full O1 row: q 0.716, k 0.712,
v 0.443, gate_proj (off path) 0.800; anti amplified 2.77×; σ anchors 5.8e-05 and 16.04. The
overlap numbers §2 had been quoting as O1's are also O2's; O1's own are bottom-32 median 0.0436
(2.79× chance; mean 0.0524, 3.36×), bottom-256 median 0.2747 (2.20×), and **top-32 median 0.0146,
which is AT chance (0.93×), not "≪ chance"** as the draft said.

**GB-2c** (`gutenberg_gb2c_o1twin.json`) is the arm that actually tests the mechanism, and it was
GB-2b's own result that demanded it: Haar is the wrong comparison, because the inversion is the
band against its **energy-matched twin**. If gain is the mechanism, the twin must read more than
the band by roughly the cost ratio. Rule registered with all three branches before the run.

**Verdict: MECHANISM-DIRECTIONAL.** The twin reads **2.232×** the band at q_proj (band 0.897,
twin 2.003, Haar 1.253) against a cost ratio of **2.902 [2.738, 3.084]** — right sign, outside the
interval. In log terms gain covers **75.3%** of the cost gap. The spectrum-matched twin behaves
the same way (gain 1.571× vs cost 2.436×). Reproduction gate passed: 16 medians identical to
GB-2b at 1e-9, same seed, same Haar frames.

This is the honest and more interesting answer than MECHANISM-EXPLAINS would have been. Reader
gain is a large, real part of why the band is cheap on its own object — and about a quarter of the
effect in logs is unaccounted for by anything we measure. The frozen rule is what kept me from
writing "explains".

## 2026-08-19 — GB-3 (vast) progress: environment-identity replication is working

Rental `gutenberg_gb3_am1b_harden`, instance 48159025, RTX A6000 at $0.486/hr, on the SAME
`shackleton:v1-14b` image the banked AM-1/AM-1b rows came from — which was the entire point of
keeping this arm off pg.

The smoke cell exercised all four new code paths and self-verified cheaply (~$0.06): fresh seed
slots named `_s3` (distinct from the banked s0/s1/s2), the qk rider writing its own rows, extended
shares covering the arms whose energies existed nowhere, and the banked bases npz.

**The full cell's reproduction gate PASSED on 10 banked arms** (none, core32, anti32, haar×3,
bottomsigma32, topsigma32, topenergy32, topenergy128) at rel ≤ 1e-3 against
`shackleton_r_v1a_14b`. Base ppl 6.1854 here vs 6.18695 banked — rel 2.5e-4, i.e. bf16
container nondeterminism inside tolerance. That single number is the concrete argument for the
spec's refusal to move this arm to pg: a re-port would have confounded environment with draw at
exactly this magnitude.

Fresh-draw costs (corpus Δppl, per-window paired bootstrap pending in GB-4): core32 0.1511;
energy-matched s3/s4/s5 0.829/0.860/0.953; spectrum-matched 0.874/0.755/0.838; magnitude-matched
(the planted control) 1.654–2.498. So the fresh draws put E/C near 5.8 and S/C near 5.4, both
above the banked 4.96 and 5.03 — the finding is not a lucky draw. The frozen AM1B-CONFIRMED rule
is decided by GB-4 on the paired statistic, not by these aggregates.

The qk rider also ran at 14B: core32 6.4986 against energy-matched 8.7914/9.5316/8.7295 and haar
≈6.22 on a 6.1854 base, i.e. E/C ≈ 9 at the q+k site — the inversion is larger under FUNC's
instrument on this substrate, where on PG1 it was smaller (2.03 vs 2.90). Ratios only; the two
substrates' values are never compared.

Rental closed itself: both cells in 1445 s, instance gone, **$0.19 realized** against the $3.00
program ceiling (`controller.py ledger`). Zero idle spend.

## 2026-08-19 — GB-9 (Wave 3): **BLOCKED-WITH-UNLOCK**, artifact-backed, blind intact

GB-9 was to test MN-13's registered k=8 ladder sign flip on held-out cells. Per AM-0.5.11 I went
to the design metadata first and froze the split before looking at any k=8 outcome. The design is
clean and the split was easy to specify: a cell is (hop, layer, type) — 3 hops (caption→ocr,
caption→vqa, ocr→vqa) × 18 layers × 5 types = 270 cells per hop, each with sink / energy_matched /
haar arms, 810 atlas rows. The natural pre-specifiable held-out set is the one hop that does not
involve the caption source, `ocr→vqa`, with the two caption-sourced hops as discovery.

**The test cannot be run on banked data, and I established that from structure alone.** Reading
only container types and key names — never a value — the banked MN-13 v5 artifacts carry per-cell
rows at **k=32 only** (`{c["k"] for c in cells} == {32}`; the atlas's 810 rows are all k=32), while
the k=8 rung exists solely as a **pooled aggregate**: `k_ladder_contrasts["8"]` is a single
delta_mean with a CI over n cells, with no per-cell breakdown anywhere. A held-out split needs
per-cell k=8 values that were never banked. The v4 run cannot substitute: that is the run whose
dict-spread key collision pooled the ladder rungs in the first place.

Verdict: **BLOCKED-WITH-UNLOCK**. Unlock is precise and cheap — re-run MN-13's k=8 rung with the
atlas writer emitting per-cell rows for every ladder rung, not just the k=32 primary. Because I
read no outcome, the frozen split above remains a genuine pre-registration and can be executed
the moment the per-cell rows exist. Recorded rather than substituted with a different question
(the MN-14 lesson: a substitution is a new question wearing the old one's verdict).

Lesson for the registry, generalizing beyond this arm: **banking a pooled contrast for a
secondary rung forecloses every later held-out test of it.** MN-13's ladder flip was registered as
the program's sharpest forward observation, and the one thing needed to confirm it — per-cell rows
at the rung where the sign flips — is the thing the run did not write. Cheap at write time,
expensive afterwards.


## 2026-08-19 — CLOSEOUT: GB-A2 CEILING-CLEAR, GB-3 AM1B-CONFIRMED, GB-4 CURVE, exit criterion met

**Roster final: 15 run (12 banked + 3 editorial) · 1 BLOCKED-WITH-UNLOCK · 1 PARKED by charter ·
0 unrun.** `make arxiv` builds green.

**GB-A2 — CEILING-CLEAR** (`gutenberg_gba2_ceiling.json`). The preflight is worth stating first:
the full-24 bottom-32 eigenspace rebuilt in this job reproduces the banked a1 core at
**J = 1.00000 on all 18 layers** — and at **0 of 18 byte-hash matches**, which is exactly why the
gate was written on the subspace invariant rather than the hash. Sign and ordering conventions
differ across BLAS builds; the object does not.

The ceiling itself: two disjoint 12-fine-tune halves of the same family, identical construction
and statistic, agree at **median J = 0.3070** (per layer 0.182–0.447), and each half agrees with
the full 24-core at 0.532 / 0.570. So three separated levels:

| comparison | median J |
|---|---|
| same object, half sample (12 vs 12) | **0.3070** |
| each half vs the full 24-core | 0.532 / 0.570 |
| **the two different cores (GB-A)** | **0.0586** |
| matched-rotation chance floor (p95) | 0.0080 |

GB-A's value sits 7× above chance and 5× below the same-object ceiling, so the frozen rule returns
CEILING-CLEAR and DISTINCT is re-registered as an **object difference, not estimator noise**. The
ceiling is a finding in its own right and a caution for the whole "identified subspace" genre: the
same family at n=12 reproduces itself only at J≈0.31. It also prices the ERLANGEN scoping — a
5-fine-tune core is measurably not this core.

λ-knob rider: λ32/λ31 median **1.0071** (1.0021–1.0173), λ33/λ32 median **1.0072**
(1.0016–1.0178). No eigengap at k=32; the draft's knob claim is confirmed at the artifact, which
previously existed nowhere on the column side.

**GB-3 — AM1B-CONFIRMED** (`gutenberg_gb3_verdict.json`). Fresh-draw **S/C = 5.172 [4.382,
6.068]**, CI excludes 1, so the spectrum-matched finding upgrades from exploratory-single-run to
confirmed. E/C = 5.516 [4.678, 6.428]; core cheaper 96/98 against spectrum-matched and 91/98
against energy-matched (two controls, two counts — the distinction the critic caught). The q+k
bridge gives 7.617 [6.861, 8.509].

A quiet but real gain: GB-4 computes this verdict in **per-token ΔNLL**, the same readout as GB-1,
so for the first time the two substrates' inversions are expressed in one unit — **2.90 on O1
against 5.52 on O3** — rather than the nats-vs-perplexity mismatch the critic found.

**GB-4 — CURVE**, and the reason matters more than the token. The frozen rule fired through its
**auto-CURVE branch**: 33.5% of window-bootstrap replicates were discarded, above the 20% guard.
The cause is one arm — the weight null space, cost 1.0e-04 nats and gain 2e-05 — which both
crosses zero under resampling and sits orders of magnitude below every other point in log(E×G).
The point estimate also favours energy-alone (Δ = −0.180 in log space) but is fitted through the
same degenerate arm, so it is **not** independent corroboration.

Honest summary: **this run does not establish the two-factor law and does not cleanly test it
either.** That is a pre-registration defect of mine — the guard was written to catch "too few
usable banks" and instead caught one degenerate bank. Per house rule I recorded it rather than
repairing it after unblinding; the repaired rule (pre-exclude any arm whose deletion-cost interval
includes zero, before fitting) is registered as a **forward** pre-registration and is deliberately
not applied to this data. Consequence for the paper: reader gain stays **descriptive**. The blind
reviewer's ENDURING upgrade, which hung on exactly this arm, does not happen.

**Exit criterion met.** `make arxiv` green: 0 overfull boxes, 0 missing glyphs, 0 hard layout
flags, provenance lint clean, manifest resolves 19/19 cited artifacts, and all three venue targets
build (a `resultbox` gap in the shared venue templates was fixed along the way, which had silently
blocked venue builds for any paper in this repo). Realized spend: **$0.19 on vast.ai** against a
$3.00 ceiling, plus nine ephemeral pg jobs, every one self-terminated.

**Against the mission bar (predictive ∧ novel ∧ practical): the program does not clear it, and
does not claim to.** Novel, narrowly: the energy-matched deletion control and the read-side
per-carried-energy statistic. Predictive: no — MECHANISM-DIRECTIONAL, and the held-out law
returned CURVE. Practical: no. What was delivered is a paper that says only what its artifacts
support, on named objects, with its own errors on the record.
