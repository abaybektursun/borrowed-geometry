# UNDERSTANDING — the gradient sink, one picture

> ⚠ **SUPERSEDED IN PART — read `studies/lineage/STATE_2026-09-04.md` first.** Four audits on
> 2026-09-04 found: the band is DEFINED as least-displacement (so "untouched" is circular); the
> 23.8×/44.4× load-bearing headline INVERTS under an energy-matched null (+49.14 vs +260.1,
> `INVERSION-HOLDS` 98/98 windows); z≈−3428 measures the null's 0.2% variance, not a 10³ effect
> (honest ratio ≈5×); 63% of the Adam suppression is the update rule; and the object itself is
> published (arXiv 2605.16600) while the name "gradient sink" is taken (arXiv 2603.17771).

**Running document.** This is the single place where the whole gradient-sink program is held as one
understanding. It is chronological because the program was a chain of forced questions, and it is short
because every sprawl (same object under five names, a verdict later overturned, a number that was a
snapshot) is resolved here into one statement. Verdict labels are the frozen tokens from the result docs;
the few numbers kept are anchors and each carries its artifact — never quote one onward, recompute at the
artifact (`CLAUDE.md` baseline discipline). Program registry: `RESEARCH_INDEX.md`; narrative ledger:
`README.md`; this file is the *understanding*, not the registry.

**Maintenance rule.** When a program lands: (1) add one chronology row (§3), (2) move anything it killed
into the graveyard (§5), (3) re-write the one-paragraph picture (§1) only if the understanding changed,
(4) append the update log (§8). Never add a name without binding it to a canonical object in §2.

---

## 1. The understanding, as of 2026-08-25

Take a pretrained transformer and a family of fine-tunes of it. In every weight matrix there is a small
input subspace that **no fine-tune moves** — the **gradient sink** (house term; see §2 for the name's
collision). That sentence hides three objects, and they get three verdicts.

**(1) The wall is the optimizer's.** From one snapshot, gradient enters the subspace and motion does not
come out: on the 18 q_proj matrices, 16.25× the matched-random gradient share against 0.201× the
displacement (ERLANGEN; q_proj only — the MQA k_proj half is an exact kernel, and the pooled "9×/0.31×"
is a retired mixture statistic). The inflow number is Haar-priced and leverage-borne — a leverage-matched
control captures 0.40 of the gradient where the sink captures 0.26 (TENANT R2) — so what stands is the
*dissociation*, not the 16×. Its cause is Adam's per-coordinate second moment, in Adam's basis: SGD from
the same snapshot raises displacement to the gradient ratio (16.3/22.3, TENANT); one √v per matrix
releases core delivery ×27.7 while every other bank stays 0.83–2.18× (Haar twins 0.94–1.05×; MERCATOR M-A3); a
function-preserving Hadamard rotation leaves the gradient share invariant (0.077→0.079) and raises the
core's motion share 0.014→0.18 (M-Q); SGD's update stays in the activation span where Adam's leaves it
(0.22 vs 0.64 out-of-span, MN-7 — same 200 steps, 72/72 cells, and a coordinate-shuffle control at 0.868
against analytic 0.866, so the reading is alignment, not arithmetic: the cleanest instrument in the program).
Not a quirk: a mechanism, shown three ways by intervention, governing every Adam fine-tune — the
best-established thing in the corpus, and a genuine deflation of the original framing that the network
protects something precious. Its practical corollary is a theorem — under Adam a projected gradient is a projected
update only if the protected subspace is axis-aligned (M5) — which the in-house leaks (0.87–0.90,
A-TENANT-1; 51–58%, DARWIN W1-M) had already measured.

**(2) The subspace is inherited, not chosen.** Adam suppresses whatever the pretrained model makes
high-energy: v̂ᵢⱼ ≈ E[δᵢ²]·E[xⱼ²] puts a 1/√(activation energy) factor on the input side (M3; the predicted
−½ exponent is untested, item C6); activation statistics are the pretrained model's property, which is why
the band reads as inherited from gemma-2b without any conservation law. Activation magnitude predicts the address (M-8: 0.42 vs 0.31 for
gradient statistics; CO-F1: 0.4764 vs γ² 0.0273; MN-4: SINKFORM membership 0.046 vs energy 0.394); the
sink coordinates are also the noisiest (σ²/μ², M-A3 s1) — a correlate of membership and the *horizon*
law T* = σ²/μ² (SINKFORM), not the address. The band is present and load-bearing in gemma-2b itself, in
five Adam-trained families, and re-forms after rotation (windowed tracker at parity from ~3600 steps,
0.951 at 5000; cumulative 1.32 → AMBIGUOUS-EXTEND). It is a mid-spectrum band carrying anomalously high
activation energy — 24% of the q_proj input's squared norm in 32/2048 directions on O1 (16× Haar), ~9%
on O3 — behaviorally opposite to the top-energy coordinates under deletion (+10838 ppl on O1, +103 ppl on
O3, vs 0.15 nats / 0.024 nats for the band) yet **not disjoint** from them: 48× chance coordinate overlap
on O3, and 15/32 of O2's top-leverage coordinates are position-0 energy coordinates (30× chance). Most of
a k=32 band is not reproducible (disjoint halves agree at Jaccard 0.31); the width is a knob (λ32/λ31 =
1.007).

**(3) What survived is the instrument, not the object — and it has nothing to do with Adam.** Against the field's random-subspace null the
band reads strongly load-bearing (+49 ppl vs +2; 23× per-token on O1; 6× on O3). Against a null matched
on *removed activation energy* the reading inverts — the band is the cheapest subspace of its energy
class to delete: 2.90× [2.74, 3.08] on O1 (98/98 windows), 5.17× [4.38, 6.07] spectrum-matched on O3
(GB-3, fresh draws; AM-1's 4.96× sits inside a VOID-INSTRUMENT arm) — while still being read
(dose-monotone damage below the twin band). Reader gain is 0.72× Haar on O1 (0.13× O2, 0.26× O3; the
written complement 1.9–3.8×), and per coordinate ρ(reader gain, carried energy) = −0.40 on O2 — no
subspace, no null, no ablation. Write side (∂L/∂u ∝ x·u → large v̂ → frozen) and read side (‖Wu‖ low → cheap to
delete) are one fact seen twice: the object that looks most protected is the one downstream weights
read least, and an energy-ranked importance instrument has the sign wrong on it by 3–5×. Reader gain
explains ~75% of the log cost gap (DIRECTIONAL); the two-factor law is untested (CURVE via a degenerate
arm). Against the mission bar (GUTENBERG closeout): novel narrowly — the energy-matched deletion control and
the read-side per-energy statistic; predictive no; practical no. What the band *carries* beyond its energy is **undecided** — its position/addressing reading was
never re-derived and the successor routing test reversed sign against the energy-matched null. No
practical lever stands: forcing motion through it buys a transient training-loss advantage at an
intrinsic ~1.10× wikitext cost and no benchmark gain (the one benchmark with headroom read slightly
worse, n.s.). The cross-cutting lesson is unchanged and now includes us: every sprawl was a null
mismatch — a claim cleared a null matched on dimension count, and a control matched on what the object
actually has (energy, leverage, spectral placement, attention mass) absorbed or inverted it.

---

## 2. The object, defined once

**Construction (canonical).** For a base model and a family of n fine-tunes of it, per weight matrix W:
ΔWᵢ = Wᵢ − W_base; consensus Gram G = Σᵢ ΔWᵢᵀΔWᵢ / ‖ΔWᵢ‖²_F (input side, trace = n); the sink at width k is
the span of G's k smallest eigenvectors. Null: keep each ΔWᵢ's singular spectrum, Haar-rotate its right
basis, recompute. k is a resolution knob, not a cliff (λ32/λ31 ≈ 1.007, `gutenberg_gba2_ceiling.json`).
A consensus core needs n ≥ d/rank fine-tunes to be well-posed; below that the Gram has an exact kernel and
"bottom-k" is arbitrary (ERLANGEN; the 5-FT core's k_proj half was such a kernel).

**Reproducibility (a floor is not a ceiling).** Two disjoint 12-fine-tune halves of the O1 family reproduce
the k=32 band at median Jaccard 0.307 (each half vs the full core 0.53/0.57; GB-A2 CEILING-CLEAR) — most of
a k=32 band is not reproducible, which is what Thomas (arXiv:2607.05872) reports for tracked gradient
subspaces (Pythia-160M, r=128: chordal distance between *simultaneous* minibatch estimates 0.73 ≈ between-time
0.74, so apparent drift is measurement noise; ~39/128 directions reproducible; averaging cannot fix it — the
tail shrinks as N^(−1/4), not N^(−1/2), so it is structural; tested 70M–6.9B across four families). The object
class it targets is ours: core32, every consensus-Gram bottom-k, and the MERCATOR atlases. MENDEL MN-12's bootstrap re-draw Jaccard 0.4545 is
a different statistic on a different cell set — never quote the two side by side. A simultaneous-split
chordal distance has not been computed for any of our bands (item E13).

**The instances are distinct objects, not one.** The paper chain was assembled across three and
narrated as one (GUTENBERG GB-A DISTINCT, GB-A2 CEILING-CLEAR):

| name | family | site | carries | identity |
|---|---|---|---|---|
| **O1 — invariant core** | 24 `paligemma-3b-ft-*` of PaliGemma-1 (gemma-2b gen.) | q_proj (k_proj shares it, same layer) | existence 79/79 beyond rotation null; Haar 23.1× (per-token ΔNLL); **inversion 2.90× [2.74, 3.08], 98/98 windows, q and q+k**; spectrum-matched 2.44×; reader gain 0.72× (complement 1.9–3.8×) | the primary object |
| **O2 — gemma-2b census core** | 12 community gemma-2b fine-tunes | q_proj | dose ladder (read), reader gain 0.13× (k/v 0.50×), ρ(gain, carried energy) −0.40 per coordinate (GB-5 rider), BOS-coordinate overlap 15/32 (30× chance) | J(O1,O2) = 0.059 vs null 0.008 vs same-object ceiling 0.31 |
| **O3 — Qwen2.5-14B census core** | 10–11 Qwen2.5-14B fine-tunes | q_proj | inversion: AM-1 4.96× [4.11, 5.94] (Δppl; the arm's frozen verdict is VOID-INSTRUMENT on its planted clause), AM-1b 5.03× [4.21, 5.98] (Δppl, EXPLORATORY rider, 94/98); **GB-3 5.17× [4.38, 6.07] spectrum-matched, per-token ΔNLL, fresh draws, AM1B-CONFIRMED, 96/98** (E/C 5.52×); Haar 6× (ppl); top-energy overlap 48× chance; reader gain 0.26× | second family |
| ERLANGEN 5-FT core | 5 fresh LoRA runs on PG1 | q_proj | the delivery pair 16.25× in / 0.201× out | "related but measurably different from O1" |

Sources: `gutenberg_gb1_verdict.json`, `gutenberg_gba_overlap.json`, `gutenberg_gba2_ceiling.json`,
`gutenberg_gb2b_o1gain.json`, `gutenberg_gb3_verdict.json`, `gutenberg_gb5_rmsnorm.json` (gutenberg worktree);
`amundsen_am1_verdict.json`, `amundsen_am1b_verdict.json`, `amundsen_reader_gain.json`,
`amundsen_core_topenergy_overlap.json`; `2026-08-04_erlangen_result.md`.

**Aliases → canonical.** *invariant core, untouched/conserved/consensus-untouched q/k input subspace,
U_unt, bottom-k of the consensus Gram, core32, consensus core, census core, inherited core, deadlocked
core, H_repelled (ERLANGEN's name for the same object)* → the sink at the named family/site.
*consensus-avoided subspace* → the sink before the house term was adopted (2026-08-14, MERCATOR spec).
**Name history.** *gradient sink* is the internal house term only: the phrase is taken in print by Chen–Lin–Yao
(arXiv:2603.17771, verified at source) for a different object, so every external text renames (S-tier scoop
sweep 2026-08-22; owner decision 2026-08-25). *ballast* was the superseded paper draft's provisional external
name (2026-08-19), never adopted; the live draft uses no house name.

**Not the sink.** *anti32 / U_wr / highway / consensus write / backbone U_bb* = the TOP of the same Gram
(what every fine-tune writes); reader-amplified. *U_sus / stiff shell / Q* = top eigenvectors of the
GGN curvature operator — describes the write, not the sink (SPECTER: sink only weakly stiff). *energy
basis Σₓ* = activation-covariance eigenbasis. *topenergy32* = the 32 highest-activation-energy
coordinates; a positive control (deleting them costs +103 ppl at 14B and +10838 ppl on O1 vs 0.024 / 0.15 nats
for the sink) — behaviorally opposite under deletion, **not disjoint**: the band's mass on those coordinates is
48× chance on O3 (`amundsen_core_topenergy_overlap.json`; the once-quoted "argmax is the #1 energy coordinate at
L24/L47" has no field in that file and is dropped). *bottomσ32 /
weight null space* = gain 0, cost 0; sink overlap with it 2.4–2.8× chance. *S_action* = the VLA
controller's read subspace — inherited, distributed, orthogonal to the sink (INHERIT, ENDOW). *γ-floor
concentration* = SHACKLETON's all-token energy-share statistic. *attention sink / BOS sink* = attention
mass on the first token — a symptom of deleting the sink (attention collapses onto BOS), not the sink
(SINK-ORDER). *first-token spike / massive-activation coordinate* = a ~1-coordinate-wide position-0
object; relation to core32 AMBIGUOUS (VESALIUS), mobile across fine-tunes where the sink is fixed
(DARWIN S2 — registered as a hypothesis; S1's k/v-specific 10–45× association is the better-supported half);
15/32 of O2's top-leverage coordinates are position-0 energy coordinates (30× chance, GB-5) — shared
coordinates, not shared position-energy (position 0 holds 0.13% of total energy). External, verified at
source: Sun–Canziani–LeCun–Zhu (arXiv:2603.05498) find massive activations and attention sinks to be
*distinct* phenomena whose co-occurrence is a pre-norm architectural artifact, with MAs acting as implicit
parameters — S1/S2 from the activation side; their pre-norm removal is the decoupling intervention we lack. *Chen–Lin–Yao "gradient sink" (arXiv:2603.17771)* = token-position gradient concentration induced by attention
sinks under causal masking in pre-norm transformers, with massive activations as RMSNorm-Jacobian gradient brakes (‖J_rms‖ ≤ ‖γ‖∞/rms(x);
their V-scale intervention suppresses the MAs and keeps the sinks) — a different object sharing the name.
**Composition hypothesis (unkilled):** attention sink → gradient concentration at sink coordinates → RMSNorm/MA
attenuation → Adam v̂ suppression of what survives; neither side holds the whole chain, and *why* gradient
concentrates in the sink is unexplained here (CURIOSITY 4.4 — gradient capture is leverage-borne, TENANT R2).
Consistent-with: HUMBOLDT H3 (core32 energy 6–9× at position 0, growing with depth, inverted at L0, π0 0.704;
read at the q_proj-input site, so VESALIUS's `o_proj_in` void does not apply — measured across the lineage,
gemma-2b → π0) and the 15/32 BOS overlap.
The read-side per-coordinate use of their bound is **refuted** (GB-5: ρ −0.459, sign-unstable). Killers for the
write-side chain: their V-scale or Sun et al.'s pre-norm removal applied to our object. Arrow directions are
compatible — SINK-ORDER's attention collapse is a read-side *symptom* of deleting the band; Chen's is a
write-side *cause* of where gradient lands.

---

## 3. Chronology — the chain of forced questions

Each row: what was asked and what forced it → instrument and the pre-named killer → frozen verdict →
what the understanding became. Docs under `paligemma1-pi0/research/` unless stated.

### Prehistory (2026-04 → 06-12): why look at weight deltas at all
| date | program | question → verdict → what it left |
|---|---|---|
| 04→05 | NTM / OGBench (`ntm/`) | Frozen Gemma slice as substrate. Static probes found nothing; a shuffled substrate trained to 50%. Lesson kept: the pretrained advantage is *dynamical* and invisible to static reads. |
| 05-26 | A1, W1, W8 (PG2) | Vision tower translated, LM repurposed; LM ΔW **full-rank, depth-uniform**; text geometry preserved. Any privileged subspace must be about direction, not rank. |
| 05-29 | GraftLM | Rank-8 graft closes 58% of KL and 0% capability → **KL ≠ capability cliff**. |
| 05-31 | W11-A, W12 | Free-standing text QA **deleted** under green representational lights; the rewrite is gain/routing/out-of-span and the statistically anomalous component is not the functional one (**enrichment ≠ energy ≠ function** — the first matched-null warning). |
| 06-02 | N5c | Built the **24 same-init PG1 fine-tune bank** as a matched null for π0; π0 "extends" uniquely. The sink was found in this bank. |
| 06-03→13 | W14–W18, SHARP, FAIRSCRATCH, W15 | Deletion is distributed, direction-specific, weight-deep, no cheap repair; capability **latent** (relearns via a rank ≤64 channel, from the pretrained init only); install carrier **out-of-span (f_perp 0.81) and entangled with forgetting** → no separable protect-subspace; cheap-backbone reuse dead (GATE3). *(Scope, 2026-08-25: f_perp(install) 0.81 is the share of the install-*gradient* outside W_before's top-eff-rank span — a gradient statistic, optimizer-independent, and a different span from MN-7's activation span. The Adam-scoping that MN-7 licenses applies to trained-ΔW out-of-span claims and to GATE3's Adam-trained side-adapter routes (NO WIN), not to f_perp itself — item E10.)* |
| 06-15→07-01 | REPRICE, LATLOC, LATABLATE, FLENS, RELAW (PG2) | Single-hop "deletion" is readout collapse with content ~85% retained; a causal mid-stack locus exists but is a rank-1 *constant shift* entangled with the readout — replacement restores, projection does not; no weight read predicts relearnability beyond ‖ΔW‖ (r −0.987). The "where is the deletion" line closed. **Not the sink line** — it asked about what fine-tuning *writes*. *External anchors (2026-08-25): the knowledge–action gap is now a published headline — Basu et al. arXiv:2603.18353 (probe AUROC 98.2% vs output sensitivity 45.1%, a 53-point gap; concept-bottleneck steering fixed 20% of misses and broke 53% of correct detections ≈ random; SAE steering zero effect despite 3,695 significant features; the one partly-working steer, TSV 24%/6%, is replacement-style — our law: only replacement repairs, subtraction never does) and Pando arXiv:2604.11061 (720 fine-tunes with hidden decision-tree rules, held-out decisions predicted from 10 labeled pairs ± interpretability output: gradient attribution +3–5pp, relevance patching largest, logit lens / SAEs / circuit tracing no reliable benefit, black-box elicitation matches or beats every white-box method when explanations are faithful); Chaudhury arXiv:2606.02860 "transport keys" (split-CIFAR-100 / ResNet / small ViT) is the REPRICE thesis — loss is disconnection, not deletion — at toy scale ("interface drift"); cite for framing, do not lean on it. Our ~10 control-disciplined instances (REPRICE, LATLOC, LATABLATE, FLENS, RMASK, RELAW's insulation null, TRAINSCAFFOLD, CTRLIFACE) are the synthesis-paper substrate (open item D1).* |

### Discovery (06-13 → 06-30): there is a subspace nobody writes
| date | program | question → verdict → what it left |
|---|---|---|
| 06-13 | **invariant_core** | Complement question of N5c: is there an input subspace none of the 24 touch? Consensus Gram bottom-k vs Haar-rotation null → **BEYOND_NULL 79/79 matrices** (q/k/v/o/gate), Stouffer z −3428 (`2026-06-13_invariant_core_metrics.json`; the index's "75/75, z≈−412" was a mid-run snapshot of one matrix — corrected by GUTENBERG GB-B). The object exists. |
| 06-13 | invariant_core-TRIV | Is it trivial (dead directions) or the most-used? → **NEITHER**: a mid/low-σ band (σ̄ ratio 0.65→0.91), q and k share it at the same layer (114× random), layers do not (`_triv_metrics.json`). |
| 06-18 | **invariant_core-FUNC** | Live or gradient-starved? Project q+k inputs onto its complement, blank-image wikitext ppl, k ladder, nulls matched-random + bottom-σ, top-σ positive control → **LIVE**: +49.1 ppl at k=128 vs +2.1 random / +1.1 bottom-σ, 17/18 layers (`2026-06-18_invariant_core_func_result.md`). The Haar-null reading that AMUNDSEN later inverts — both are true, of the same object, under different nulls. |
| 06-18 | forgetting-locus | Is it where fine-tuning forgets? → **COMPLEMENT-LOCUS**. Fine-tunes write ~0 of their ΔW there; protecting it is unmotivated. |
| 06-19 | conserved-core | What does it compute? Energy-matched null (activation energy) → position/addressing double-dissociation (position-corr 0.93→0.10 vs 0.80 for the equal-energy twin), frozen verdict **H_generic** (a strict-monotone false negative; diagnostic-only). Deleting it collapses attention onto BOS. *(2026-08-25: the 0.93→0.10 pair was registry-quoted and never re-derived; the successor routing test reverses sign against the energy-matched null — +0.063 vs random, −0.462 vs matched (paper App F, F2). Decodability collapse under ablation of a carrier shows carriage, not use (RMASK; Basu 2603.18353); the behavioral position readout that would license "used for addressing" — copying/induction, positional retrieval — was chartered (GB-1 iii) and never ran (E12); the RoPE-image exclusion likewise (GB-R → E11). The live paper makes no positional claim.)* |
| 06-24 | sink-order | Is the BOS attention sink the cause? Induce a sink with the subspace intact; matched-mass non-BOS control → **H_generic**: concentration on *any* token does 107% of the damage. The attention sink is a symptom. ("sink" here = attention sink; the house term comes later.) |

End of June: the object exists, is live, carries addressing, is not the forgetting locus. Every control
is dimension-matched or activation-energy-matched; provenance (why avoided) unasked.

### July (07-01 → 07-18): the WRITE side, and four objects that are not each other
| date | program | question → verdict → what it left |
|---|---|---|
| 07-01→02 | CTRLIFACE, INHERIT | The VLA controller's read `S_action`: distributed, inherited at L0, **orthogonal to the sink** (overlap below null p95; sink ablation leaves rollouts intact). Hop writes enter the sink *below* chance. *External: Grant–Zhao–Wang arXiv:2603.19233 find the same split — expert pathways encode motor programs, VLM pathways goal semantics — across π-family, SmolVLA, GR00T at population scale (six models 80M–7B, 394k+ rollout episodes, four benchmarks; activation injection + SAEs + linear probes; "Action Atlas" released); vision dominates action generation, language is ignored when vision disambiguates (X-VLA libero_goal 94% → 10% under wrong prompts) and critical when it does not. Ours is the causal version (ablation ladders, matched nulls, sealed LIBERO).* |
| 07-03 | **ENDOW** | Consensus cores exist at **every projection type; MLP strongest** (gate z −919, up −842 vs q ≈ −400; `2026-07-03_endow_program_result.md`). The sink's span carries **no reachability** — reachability is holistic. The author's prediction "no MLP core" refuted toward greater generality. |
| 07-05→06 | GAUGE, COMWRITE | ΔW has no gauge component (validates every ‖ΔW‖ read incl. the Gram). The consensus **write** U_wr is high-dimensional and carries transferable skill; the hop rides U_wr above chance while avoiding U_unt — **sink ≠ write**. |
| 07-09→12 | GRAIN/REGRAIN, BISPEC, ATLAS, SPECTER | Energy laws and the curvature operator. BISPEC: the sink re-detects beyond-energy position-criticality at the residual site but an exact subspace transport does not transport the intervention; ATLAS: conjugate through the RMSNorm Jacobian (closes 95% of the gap). **SPECTER: the sink is only weakly stiff (q̄ 0.60 vs 0.46–0.54 Haar) while U_wr is strongly stiff — curvature does not explain conservation** (`H_core-generic`). |
| 07-12→18 | CARRY, HANDLE, CONFLUX, RATION, STENCIL, CLEAVE, QUORUM, FULCRUM | Function rides stiff, energy-light directions; skill stored broadly; **backbone = consensus write, not the sensitive subspace** (HANDLE's "distinct backbone" was a Q-projection artifact); the curvature map predicts damage but prescribes nothing; low-rank U_sus not identifiable; storage is energy-aligned, not low-rank; curvature footprint predicts necessary rank but is not a lever. Instrument lessons: energy-matched random-*subspace* nulls saturate on compact high-energy objects; **projected gradient ≠ projected update under AdamW** (CLEAVE A-6, the first sighting of the mechanism). |

July's unity: sink (bottom of Gram), write (top of Gram), stiff shell (curvature), energy basis — four
measured objects, pairwise shown distinct. No July program asked *why* the sink is avoided.

### Provenance and mechanism (07-27 → 08-06)
| date | program | question → verdict → what it left |
|---|---|---|
| 07-28→08-03 | LACUNA, PLENUM, TESSERA | Faculty survival is recipe-dependent and unpredictable from the frozen feature set; PLENUM §4.1e RETRACTED. **TESSERA: the 24/26-child core survives the VLA writes** — π0/π0.5 enter it at 0.388× the matched-random rate (36/36). "Erasure" unlicensed. *Scoped 2026-08-25: PLENUM's frozen predictor set was fine-tune-side only (recipe, ‖ΔW‖, similarity). Feng et al. arXiv:2605.12705 (pretrain → post-train a capability → downstream fine-tune; 135 controlled runs, 135M/1B) find the predictor of retention is acquisition-side — immediate post-training performance does not predict it, mixing the post-training data into pretraining does — an axis our design cannot observe; it independently reproduces manifest performance ≠ disposition in a controlled pretraining setting we cannot run. "Nothing predicts survival" is a scoped negative with a named missing axis; anchor for MN-5.* |
| 08-03 | **CORE-PROVENANCE** | Whose property is it? Ablate the core in `gemma-2b` itself → **H_inherited**: +4.51 ppl vs +0.09 matched-random (52.6×), transport across the install hop well-posed (36/36, overlap 0.91 vs 0.03) (`2026-08-03_core_provenance_result.md`). The install *walked around* pre-existing structure. The avoidance-census leg is census-only (base matrices fail the same band — an unfailable null). |
| 08-04 | **ERLANGEN** | Architectural wall (no gradient) or optimizational? Per-step ⟨g,Π_core g⟩ vs matched-random, end-of-run displacement, on 50 live LoRA runs → **H_architecture-wall KILLED → H_repelled**: gradient in **16.25×**, displacement out **0.201×** on the 18 q_proj matrices (`2026-08-04_erlangen_result.md`). The executor's **stiffness** account killed by a structured top-k control: ~16% more gradient-rich, 18–59% stiffer, moves ~31× more. k_proj half of that 5-FT core was a numerical kernel (needs ≥ d/rank fine-tunes). The pooled "9.01×/0.311" was **retired as a mixture statistic** (18 real q_proj at 16.25/0.201 + 18 k_proj kernels at 0.91) and still circulates in four later spec preambles — never quote it. |
| 08-04→06 | GESTALT, PRAGNANZ | Geometry made falsifiable (nothing on the sink). PRAGNANZ: **mean-cancellation is not the mechanism** (RoR 1.16/1.32 vs random); in-core gradient share 0.8% (~20× isotropic); exploratory: a rank-32 adapter confined in-core beats ⊥-core endpoints. |
| 08-06 | **TENANT** | Which mechanism freezes it? fp32 full-FT replay, AdamW vs convergence-gated SGD → **Adam suppression stands**: AdamW reproduces 16.1–16.5× in / 0.19–0.20× out; **SGD from the same snapshot raises displacement to 16.3/22.3 = the gradient ratio** (`2026-08-06_tenant_result.md`). Only the update rule changed. Take-revert KILLED (in-core lag-1 autocorr 0.902 ≡ random 0.902); q/k product cancellation ≈ zero. **A-TENANT-1: Adam leaks subspace-seeded adapters off-span (0.87–0.90)** — a projected gradient is not a projected update. Gradient capture is leverage-borne (a leverage-matched random subspace captures 0.40 vs core 0.26). |
| 08-06 | **REFEREE** | Should Adam suppress it? Dose ladder at matched *realized* motion → **H_noise-neutral refuted, H_guardian refuted**: suppressed motion is not inert (+0.02 task at low dose, destruction at high); **collateral ∝ realized motion^1.42 with subspace identity second-order**; freezing v after 100 steps releases only ×1.45 → **suppression is established early, not maintained**. |

### Theory, census, and the reframe (08-08 → 08-15)
| date | program | question → verdict → what it left |
|---|---|---|
| 08-09 | Adam-cancellation explainer + **HUMBOLDT** | Theory: for a steady gradient m̂/√v̂ = sign(g) — magnitude cancels *exactly*, predicting parity, so cancellation alone does **not** make a sink; with variance the step is 1/√(1+Var/m²). HUMBOLDT recorded the sink alive in activations (335k-row atlas, 76/76 gates; no hypotheses by construction): core32 leverage-max 0.89 vs Haar 0.03 — **coordinate-concentrated**. |
| 08-12→14 | **DARWIN** | Gemma-only? **No**: five Adam-trained families (gemma-2b, Qwen2.5-3B, Llama-3.2-3B, Mistral-7B, gemma-7b) all show an avoided, spiky band with Haar controls at 0. Every practical lever vs an incumbent (anchor, restrict, prune, merge, perturb) — **0 graduated / 28 cells**. W1-M: projected gradient ≠ projected update (51–58% leak). Surprise mining: outlier/massive-activation set **mobile** across fine-tunes while the sink is **fixed**; core32 energy at position 0 is 6–9× the rest. |
| 08-14 | house term adopted | "Gradient sink" named in the MERCATOR spec for the phenomenon (gradient in, ~0.2× motion out). |
| 08-14→15 | **MERCATOR** (48 arms, no result doc; `2026-08-15_mercator_completion_report.json`) | **M-A3**: sink coordinates are the noisiest (σ²/μ² 1.4× Haar, rising to 2.8–3.4× at depth); ε irrelevant; **a scalar denominator (one √v per matrix) releases core delivery 27.7× while every other bank stays 0.8–2.2×** (`mercator_core_vs_control.json`). **M-Q**: gradient share is gauge-invariant (0.077–0.080) but a Hadamard residual rotation raises core motion share 13× — **the sink is a property of Adam's basis, not of the function**. M-A2: a gradient valve cannot dose it (7% delivered — amplifying g amplifies √v̂). M-8: address predictable from the base alone, activation magnitude predicts it better than gradient statistics. Ontogeny: sink traffic precedes crystallization by 2.5× (the "470×" was a step-renumbering artifact) and a top-energy control shares the timing. Six activation-side payload arms: **structured top-energy / top-σ / anti32 controls match or beat the core** → payload demoted to the three-world hypothesis (cargo everywhere / founding lineage only / parking lot). Row side: every type avoids its bottom row subspace too. Critic: M-A3 + M-Q are ONE finding with one unkilled confound (optimizer degradation, item 86). M-A3's pre-registered ε-monotonicity gate **fails** (0.223→0.277→0.233→0.555) although no coordinate sits below ε. M-Q's "47×" is the native core-vs-complement delivery ratio (0.181 vs 8.56); under Hadamard every bank lands at 2.1–2.6, i.e. the *spread* collapses. |

### Scale, adjudication, and the inversion (08-16 → 08-20)
| date | program | question → verdict → what it left |
|---|---|---|
| 08-16→18 | **SHACKLETON** (7B→72B, vast.ai) | γ-floor energy concentration is scale-stable; depth-fraction law DEATH-BRANCH; V4 "sink forms at 4×256" a construction artifact; V1(a) band-specificity fails energy normalization; **the de-sink plasticity lever is TRANSIENT** (real at 120 steps, gone by 1200, ppl +37%); V3: suppression not noise-powered (delivery 0.13 flat across batch 2–32). Standing rule: every bottom-band claim carries a magnitude-matched null beside Haar. |
| 08-17→19 | **COPERNICUS** | Item 86: is release degradation? **CO-A2 MECHANISM-CLEAN on the lr axis** (Hadamard S_net −0.04 vs the lr-ladder band [−4.1, −3.3]; dual token because the band was repaired post-unblind; noise rows unpromoted, item 96). Item 27 payload: **CO-A1 VOID-INSTRUMENT / A1r AMBIGUOUS** — a small-k residual (+0.31 at k=8) fires twice; undecided. Refuters fired: release is depth-uniform, γ² is not the address, core not more diffusive under SGD. X2: q/k/gate/up escape the spectral pull on Llama-3.2-3B. CO-F1 in numbers: activation-magnitude scorer Jaccard 0.4764 [0.437, 0.516] vs γ² 0.0273 [0.020, 0.035] (REFUTER-FIRED); CO-A2's frozen token is DUAL — COVERAGE-IMPOSSIBLE (frozen band) \| MECHANISM-CLEAN (repaired band, post-hoc). |
| 08-18 | **SINKFORM** (`~/projects/linear-algebra/math-studio`) | Closed form: pinning horizon T* = σ²/μ² (=1/r²), eigen-share O(n)-invariant, the Adam sink = the low-consistency coordinate set; 12/12 proved with mutants; effect size **3.0×, not 45,438×**. Membership predicts banked reality at 0.046 vs the activation-energy incumbent 0.394 (MN-4 NO-REACH) — **the theory has no measurement reach**, and it does not retrodict the batch-noise trend (AM-6). |
| 08-18→19 | **AMUNDSEN** (O3, 14B) | Against an **energy-matched** null the load-bearing reading **INVERTS**: deleting core32 costs **4.96× [4.11, 5.94] LESS** than a random subspace of the same removed energy (98 paired windows; Δppl; AM-1's own frozen verdict is VOID-INSTRUMENT because its planted control failed — the finding rides the spectrum-matched rider), **5.03× [4.21, 5.98] under a spectrum-matched control** (AM-1b, EXPLORATORY, 94/98; `amundsen_am1_verdict.json`, `_am1b_`); GUTENBERG GB-3 later confirms it with fresh draws in per-token ΔNLL (5.17× [4.38, 6.07], AM1B-CONFIRMED). Against Haar the same object reads 6× *more* load-bearing (ppl). Positive control reproduces its banked cost (+103.6 ppl). **AM-3: the sink is read** — damage monotone in dose magnitude (ρ 0.94) while below the twin band at every rung (the signed frozen rule failed its own positive control). Reader gain (‖WU‖²_F/k vs Haar): core 0.13× at q_proj, complement 2.6×, null space ≈0 → **high energy × low reader gain**. AM-2: rotation's ppl cost is intrinsic to retuning (1.1035× at both sides' best lr over a 33× lr span; margin over the 1.10 bar 0.0035, 2 of 3 seeds below it; the rotated arm's *task* loss is better, 2.464 vs 2.509); **AM-7 TRANSIENT-ONLY**: no benchmark capability — the one benchmark with headroom (mmlu_cloze, 4.5σ) reads −0.012 with a CI straddling zero, blank-image MMLU is uninformative (1.08σ). AM-5b: the sink **re-forms** — windowed tracker at parity from ~3600 steps (1.07) and 0.951 at 5000; the cumulative tracker still reads 1.32 → top-level AMBIGUOUS-EXTEND. AM-4: the first-token spike replicates on Llama-3.1-70B. |
| 08-19 | **MENDEL** | Independent critic of AMUNDSEN: G1 MIXED (3 confirm, 2 qualified, 0 demoted). **MN-7 SPAN-CLEAN: from one snapshot, SGD's update stays in the activation span (out-of-span 0.22) where Adam's leaves it (0.64; shuffle 0.87 = analytic 0.87)** (`mendel_arms.tsv`). MN-6: LoRA deltas respect the core at matched energy (39/40). MN-1 inherited-beyond-traffic by the frozen rule, substantively AMBIGUOUS (the independent hop is negative). MN-2 ENERGY-ONLY (writes avoid it by energy, not function; its 0.041/0.121/0.125 are Frobenius-norm shares against an unfailable bottom-k bound — the token misdescribes the sign, the sink sits 3× *below* the control). MN-17 GENERIC-MOTION (REFEREE's low-dose gain is not core-specific). MN-13 k=8 ladder sign-flip registered, unpromoted. MN-3/4/5: probe transfer, T* reach, T* tiers — all fail. |
| 08-19 | **GUTENBERG** (Paper 1 completion) | **GB-A/A2: the draft narrated three objects as one** (§2 table). **GB-1: the inversion holds on the primary object O1** — 2.90× [2.74, 3.08], 98/98 windows, q and q+k, Haar 23.1× in the same run (`gutenberg_gb1_verdict.json`); H_14B-only killed. GB-3: the 14B inversion re-measured with fresh draws in ΔNLL, 5.17× [4.38, 6.07] spectrum-matched, AM1B-CONFIRMED. GB-2b: O1's reader gain is 0.72×, not O2's 0.13× (the paper had quoted O2's numbers as O1's). **GB-2c MECHANISM-DIRECTIONAL**: the energy-matched twin reads 2.23× the band vs a 2.90× cost ratio — reader gain explains ~75% of the log gap. GB-4 two-factor law: CURVE via a degenerate arm (untested). GB-5 (rider, O2): the RMSNorm-Jacobian account fails per-coordinate (ρ(gain, LN-gain²) −0.459, sign-unstable, 8/18 layers positive); two free findings survive — ρ(reader gain, carried energy) = −0.396 per coordinate (no subspace, no null) and 15/32 of O2's top-leverage coordinates are position-0 coordinates (~30× chance) — stated as overlap, not identity; four further medians in the file are unmined. GB-B: three registry rows were wrong and are fixed. GB-C: "variance ≠ importance" is not ours (Mu 2018, Timkey 2021); the apparent opposite-sign prior (updates concentrate along high-energy q/k) dissolves under its own energy-normalized statistic. Blind tier SOLID. **Still short of predictive ∧ novel ∧ practical.** |
| 08-19 | BALLAST (adversarial) | The write-avoidance ratio statistic is unfailable (bottom-k share ≤ k/m for any PSD matrix); Haar also passes the monotonicity rule (ρ 0.85) — "read" rests on the *level* below the twin band, not the monotonicity; the 16.25× is q_proj-only with a 5–95% range [0.001, 25.56]. The protocol, not the object, is the asset. The sequence it caught stands: item 75 (2026-08-14) found the unfailable bottom-k bound and ordered program-wide re-labelling, and a write-avoidance row shipped as the paper draft's R1 centrepiece anyway. Two of its own quotes fail re-verification: the "0.041/0.121/0.125" avoidance numbers are MENDEL MN-2's (norm shares), not MERCATOR's, and "argmax is the #1 energy coordinate at L24/L47" has no field in the JSON it cites. |
| 08-20 | **VESALIUS** ($0, atlas mining) | The first-token spike at ≥70B is ~1 coordinate wide (coord 733 holds 92% of position-0 energy at Qwen-72B L1); the ≤32B late maxima are broad — "relocation" was two objects. **Instrument defect**: at position 0, `o_proj_in` receives GQA-repeated values, so every position-0 coordinate claim at that site is void. Is the spike coordinate inside core32? **AMBIGUOUS** (the k=32 estimand was mis-sized to a ~1-wide object) → V-1. |

---

## 4. The mechanism, assembled

Each link names the intervention that proved it and the control it survived. Links marked ◆ are bedrock
(intervention-proven, matched nulls); ◇ survive with a named caveat.

1. ◆ **The object exists and is inherited.** Bottom band of the consensus Gram beyond a spectrum-preserving
   rotation null (invariant_core, 79/79); present and load-bearing in the pretraining base before any
   install (CORE-PROVENANCE, 52.6× vs matched-random — Haar-priced, unpriced by our own protocol);
   exists in five Adam-trained families (DARWIN W0); survives the VLA hops (TESSERA 0.388×); LoRA deltas
   respect it at matched energy (MN-6). ◇ Most of a k=32 band is not reproducible (GB-A2 halves 0.31).
2. ◆ **Gradient enters; motion does not.** 16.25× in / 0.201× out on the 18 q_proj matrices (ERLANGEN),
   reproduced in fp32 full fine-tuning (TENANT). The inflow is Haar-priced and leverage-borne: a
   leverage-matched control captures 0.40 vs the sink's 0.26 (TENANT R2), so the *dissociation* is the
   claim, not the 16×. Not starvation, not stiffness (top-k structured control moves 31× more at higher
   stiffness), not mean-cancellation (PRAGNANZ), not take-and-revert (TENANT lag-1 ≡ random), not q/k
   product cancellation (TENANT), not the ε floor (MERCATOR M-A3: 0 coordinates below ε — though the
   ε-monotonicity gate fails). ◇ *Why* gradient concentrates there is unexplained (CURIOSITY 4.4);
   Chen–Lin–Yao's attention-sink → RMSNorm-brake chain is the external candidate, and a purely
   forward-path suppression is already contradicted by SGD moving the band from the same snapshot.
3. ◆ **The cause is Adam's per-coordinate second moment, in Adam's basis.** Same snapshot, SGD: displacement
   rises to the gradient ratio (TENANT 16.3/22.3; seed 2 overshoots its own ratio). One √v per matrix:
   core delivery ×27.7, other banks 0.83–2.18× (MERCATOR M-A3 s2). Hadamard rotation of the residual
   basis: gradient share invariant (0.077→0.079), core motion share 0.014→0.18 (M-Q). SGD stays in the
   activation span where Adam leaves it (MN-7: 0.22 vs 0.64; shuffle 0.868 = analytic 0.866). **The
   address is activation energy:** v̂ᵢⱼ ≈ E[δᵢ²]E[xⱼ²] gives an input-side 1/√E[x²] factor (M3);
   activation magnitude predicts membership better than gradient statistics (M-8 0.42 vs 0.31), the
   activation-magnitude scorer beats γ² 0.4764 vs 0.0273 (CO-F1), and SINKFORM membership scores 0.046 vs
   energy 0.394 (MN-4). The sink coordinates are also the highest-σ²/μ² coordinates (M-A3 s1) — SINKFORM's
   low-consistency selection and T* = σ²/μ² describe the *horizon*, not the address. ◇ The −½ exponent is
   untested (C6). ◇ Release is not lr-degradation (CO-A2 — a DUAL token: COVERAGE-IMPOSSIBLE on the frozen
   band, MECHANISM-CLEAN on the post-hoc repaired band; noise axis unpromoted).
4. ◆ **Suppression is set early, is lr- and noise-invariant, and re-forms.** Frozen-v after 100 steps
   releases only ×1.45 (REFEREE R1); delivery flat over 33× lr (AM-2 atlas) and batch 2–32 (SHACKLETON V3);
   after rotation the windowed tracker is at parity from ~3600 steps (1.07) and 0.951 at 5000, while the
   cumulative tracker still reads 1.32 (AM-5b AMBIGUOUS-EXTEND). Ontogeny: the band crystallizes at ~81% of
   OLMo-2-1B pretraining, sink traffic precedes it 2.5× — but so does top-energy traffic (MERCATOR M-A4;
   not sink-specific). ◇ Alternative reading (Vemula arXiv:2606.20743: massive activations re-emerge
   inside a protected residual channel under architectural pressure, and a stronger sparsity penalty makes
   them more persistent → "functional, not incidental"): a structure that rebuilds itself is not obviously
   unused mass. Discriminator: the energy-matched deletion cost of the *re-formed* band — if it is again
   the cheapest of its energy class, "functional because it rebuilds" is unsupported.
5. ◆ **Functionally: high energy, low reader gain.** The band carries 24% (O1) / ~9% (O3) of the input's
   squared norm in 32/2048 directions. Haar null: +49 ppl vs +2 (FUNC); 23.1× per-token on O1 (GB-1), 6×
   ppl on O3 (AMUNDSEN). Energy-matched null: **cheapest** subspace of its energy class to delete — 2.90×
   on O1 (98/98), and on O3 4.96× (AM-1, VOID-INSTRUMENT arm) / 5.03× (AM-1b rider) / **5.17× [4.38, 6.07]
   spectrum-matched with fresh draws (GB-3, AM1B-CONFIRMED)**. Read, dose-monotone, below the twin band at
   every rung (AM-3). Reader gain 0.72× / 0.13× / 0.26× Haar on O1 / O2 / O3; the written complement
   1.9–3.8× (GB-2b). Per coordinate on O2, ρ(reader gain, carried energy) = −0.40 (GB-5 rider) — the
   inversion with no subspace and no null. ◇ Reader gain explains ~75% of the log gap (GB-2c DIRECTIONAL);
   the two-factor law is untested (GB-4 CURVE via a degenerate arm). ◇ The read-side RMSNorm-Jacobian
   account is refuted per coordinate (GB-5 ρ −0.459, sign-unstable).
6. ◇ **What it carries.** Position/addressing under an activation-energy-matched null (conserved-core,
   diagnostic-only; the pair was never re-derived and the successor routing test reversed sign against the
   energy-matched null; carriage ≠ use — the behavioral readout is unrun, E12; the attention-sink collapse
   is a symptom). Beyond the top-energy coordinates: a small-k residual fires twice (CO-A1r k=8 +0.31; MN-13
   k=8 flip) and six activation-side arms found structured controls match or beat the core → **payload is a
   three-world hypothesis, undecided (item 27)**. The band overlaps the top-energy and position-0
   coordinate sets far above chance (48×, 30×) while behaving oppositely under deletion.
7. ◆ **No lever, so far.** Three readouts, kept separate: *training-task loss* — forcing motion through the
   band gives a real low-dose gain (+0.023, 3/6 CIs; below the +0.05 bar) that is generic, not
   core-specific (REFEREE, MN-17), and the rotated arm's task loss beats the unrotated at its own best lr
   (AM-2); *wikitext ppl* — an intrinsic 1.10× cost after both sides retune over 33× in lr (AM-2, margin
   0.0035); *benchmarks* — TRANSIENT-ONLY, the one informative benchmark slightly worse, n.s. (AM-7); the de-sink
   plasticity advantage itself is gone by step ~1200 (SHACKLETON V2).
   Collateral ∝ realized motion^1.42, identity second-order (REFEREE); a gradient valve self-cancels (M-A2);
   protection lists, sink-aligned data dropping, sink-excluded compression, pruning-by-conservedness all lose
   to incumbents or random (DARWIN W1, MERCATOR M-7/E4/5).
8. ◆ **Projection is not protection under Adam (M5).** (I−P_S)g/√v̂ ∈ range(I−P_S) iff diag(1/√v̂) commutes
   with P_S iff S is spanned by coordinate axes: gradient projection is faithful under Adam only for an
   axis-aligned subspace; otherwise the preconditioner drags the update back in. This is the theorem behind
   the measured leaks (A-TENANT-1 0.87–0.90 off-span vs random 0.17; DARWIN W1-M 51–58%; CLEAVE A-6) and it
   indicts every projection-based continual-learning / editing method in the dossier's lane 1. The fix it
   prescribes — rotate so S is axis-aligned — makes S what Adam sinks by M3: align-to-protect protects twice.

---

## 5. The graveyard — every reading that was retracted or re-priced, in one place

| claim | what killed it | where |
|---|---|---|
| The sink is load-bearing ("23× random") | energy-matched null inverts it ~5× (O3), 2.9× (O1) | AM-1/1b, GB-1 |
| The sink is gradient-starved / an architectural wall | 16.25× gradient in | ERLANGEN |
| The sink is stiff (curvature traps it) | top-k control: stiffer, moves 31× more; core only weakly stiff | ERLANGEN, SPECTER |
| Mean-cancellation / take-and-revert / q·k cancellation | RoR ≈ random; lag-1 ≡ random; product index at no-interaction | PRAGNANZ, TENANT |
| Adam's exact magnitude cancellation *is* the sink | cancellation predicts parity; the step is 1/√(1+Var/m²) | explainer 08-09 |
| Step hard-capped at η | cap 7.27 at default β | explainer |
| Suppressed motion is inert (H_noise-neutral); the sink is a guardian | dose effects both axes; collateral follows motion, not address | REFEREE |
| The attention (BOS) sink *is* the object | any matched-mass concentration does 107% of the damage | SINK-ORDER |
| The sink is where fine-tuning forgets | complement locus | FORGETTING-LOCUS |
| The sink carries reachability / is the VLA read | UNT ≈ random; S_action orthogonal | ENDOW, INHERIT |
| "No MLP core" | MLP cores strongest | ENDOW |
| HANDLE's "distinct backbone" | Q-projection artifact; backbone = consensus write | CONFLUX |
| Low-rank U_sus is an object | not reproducible below r≈679 | CLEAVE |
| "Adam ~36% out-of-span" as a constant | 66.8% in MN-7's setup; ordering replicates, constant is setup-dependent | MN-7 |
| Sink forms in a 4×256 pretrain | column-norm-matched nulls fire 8/8 | SHACKLETON V4 critic |
| Depth-fraction regularity of concentration | 72B refuter | SHACKLETON E10 |
| Late-layer concentration 25–42× | 3.8–9.4× once the weight-profile floor is excluded | SHACKLETON |
| De-sinking trains better (a plasticity lever) | gone by step 1200; ppl cost intrinsic; no benchmark gain | SHACKLETON V2, AM-2, AM-7 |
| A historical scar after rotation | windowed tracker re-forms 0.95 by 5000 steps | AM-5b |
| Induction precedes crystallization by 470× | stage-2 step renumbering; true 2.5× | MERCATOR M-A4 |
| Sink-traffic timing is sink-specific; "forms late" is a law | top-energy control shares it; 1/12 cells | MERCATOR M-A4, M-2 |
| Gradient-consistency predicts the address better than magnitude | activation magnitude 0.42 vs 0.31 | MERCATOR M-8 |
| A gradient valve can dose the sink to damage | 7% delivered; g amplifies √v̂ | MERCATOR M-A2 |
| Avoidance deepens with depth (write-avoidance ratio) | bottom-k share ≤ k/m — unfailable | MERCATOR director, BALLAST |
| Language-variance anomaly is a sink fact | anti32 varies more | MERCATOR M-B7 |
| Release is optimizer degradation | Hadamard above the lr-degradation interval | CO-A2 (lr axis) |
| γ² is the sink address; release is interior-only; core diffusive under SGD | refuters fired | CO-F1, B3, M4 |
| SINKFORM effect 45,438× | 3.02× median | SINKFORM R12 |
| T* membership / T* tiers predict data | 0.046 vs energy 0.394; no tier beats ‖ΔW‖ | MN-4, MN-5 |
| SINKFORM retrodicts the batch-noise trend | NO-FIT | AM-6 |
| Monotonicity proves "read" | Haar passes too (ρ 0.85); the level below the band is the evidence | MENDEL G1, BALLAST |
| The chain is one object; "0.13× reader gain" is O1's | GB-A DISTINCT (J 0.059 vs ceiling 0.31); O1 reads 0.72× | GUTENBERG GB-A/2b |
| The 14B inversion is 14B-only | holds on O1 | GB-1 |
| RMSNorm-Jacobian explains low reader gain per-coordinate | ρ −0.46, sign unstable | GB-5 |
| Reader gain = sensitivity per unit carried energy | was computed per dimension; redefined ‖WU‖²_F/k | GB-7 critic |
| "75/75 z≈−412", "114× mid-σ", "17/18 layers" registry rows | one matrix; a q/k-shared statistic; the energy-carrier count | GB-B |
| "Variance ≠ importance" is ours | Mu 2018, Timkey 2021, Salfati 2026 | GB-C |
| Position-0 coordinate addresses at `o_proj_in` | GQA repetition makes query heads bit-identical | VESALIUS R3 |
| 72B "relocation" of the spike | two objects of different width, not one moving | VESALIUS |
| Inheritance beyond activation traffic (substantive) | clearing hops r=0.86; independent hop −0.135 | MN-1 rider |
| Core-specific low-dose gain; probe-content transfer; functional write-avoidance | generic; no transfer; energy-only | MN-17, MN-3, MN-2 |
| Pinning order Adam > Lion > Muon | a COPERNICUS pre-registration, never measured (Lion unrun; only an unconverged Muon cell) | COPERNICUS queue |
| 16× gradient inflow as a sink-specific property | leverage-matched control captures 1.5× more (0.40 vs 0.26); q_proj-only; k_proj is an unfailable kernel | TENANT R2, ERLANGEN, BALLAST |
| "~9× gradient in / ~0.31× motion out" | retired mixture of 18 q_proj (16.25/0.201) and 18 k_proj kernels (0.91); survives only in later spec preambles | ERLANGEN result, RESEARCH_INDEX:121 |
| "Not the top-energy coordinates" read as disjointness | 48× chance coordinate overlap (O3); 15/32 position-0 coordinates (O2); opposite under deletion, not separate sets | `amundsen_core_topenergy_overlap.json`, GB-5 |
| The band's argmax is the #1 energy coordinate at L24/L47 | no argmax field in the cited JSON; L47 is below the median | V11 (2026-08-25 audit) |
| "Re-forms by ~3600 steps at 0.951" | 0.951 is the step-5000 value; 3600 reads 1.07; cumulative 1.32 → AMBIGUOUS-EXTEND | AM-5b trajectory |
| The write-avoidance shares 0.041/0.121/0.125 are MERCATOR's, and squared-energy shares | they are MENDEL MN-2's, Frobenius-norm shares (Haar = √(32/2048)); the bound is unfailable either way | MN-2, item 75 |
| "CO-A2 is MECHANISM-CLEAN" (bare) | frozen token is DUAL: COVERAGE-IMPOSSIBLE (frozen band) / MECHANISM-CLEAN (repaired band, post-hoc) | copernicus_arms.tsv |
| f_perp 0.81 is an Adam artifact, so GATE3's "irreducible" is Adam-scoped | f_perp(install) is the install-*gradient* share vs the weight top-eff-rank span — optimizer-independent; only trained-ΔW and Adam-trained routes are Adam-scoped | W15, MN-7 |
| The 0.93→0.10 position-decodability number | registry-quoted, never re-derived; successor routing test reverses sign vs the energy-matched null (+0.063 / −0.462) | GB-B, paper App F F2 |
| "Gradient sink" as a publishable name | taken by Chen–Lin–Yao arXiv:2603.17771 | scoop sweep 08-22 |
| The 14B inversion is one number (4.96 / 5.03 / 5.17) | three measurements: VOID-INSTRUMENT arm (Δppl), exploratory rider (Δppl), fresh-draw confirmation (ΔNLL) — tokens travel with each | AM-1, AM-1b, GB-3 |
| "The same run reads 23.1× more load-bearing vs Haar" (14B) | 23.1× is O1/GB-1 per-token ΔNLL; O3's Haar figure is 6× ppl | GB-1, AMUNDSEN |

---

## 6. What decides the rest of the picture

Ranked by how much of §1 turns on the answer; each with its killer. Items E9–E27 are in
`2026-08-19_open_items_collection.md` §E (appended 2026-08-25).

1. **Payload (item 27).** Does the sink carry anything beyond its energy? Killer: the k-ladder residual
   (core ⊖ top-energy) at matched energy is flat. Needs the v0.9 instrument (item 98) and per-cell k=8 rows
   (GB-9 / E1 — MN-13's registered flip is the sharpest forward observation). Carriage is not use: any
   "carries X" reading needs a behavioral readout under the same matched control (E12).
2. **Mechanism seal (MN-19 ← items 96/97).** A2n noise-row promotion and a profile-matched null; the
   publication gate for the mechanism paper.
3. **Is the address computable from one forward pass?** The −½ exponent: regress log per-coordinate
   delivery on log E[x²] on banked activations, $0 (C6). Slope ≈ −0.5 → the consensus-Gram construction
   is not load-bearing and retires in favour of an activation-energy scorer; else something exceeds the
   diagonal-preconditioner account. Companion: a same-instrument comparison of the energy scorer against
   the consensus band (E15) — CO-F1's 0.4764 vs GB-A2's 0.307 is cross-instrument and decides nothing.
4. **Is the object optimizer-made?** Rebuild the consensus band from an SGD-trained fine-tune family
   (E9; needs ≥ d/rank runs — 4 at r=512; MN-7 has one). No coherent address, or a different one → "the
   core" was manufactured by Adam. Companion at pretraining scale: a Muon-pretrained base (E2; killer =
   same-strength sink; readout = Ruan et al. arXiv:2606.09658's Muon signature — more isotropic weights,
   broader spectral energy, higher effective rank, larger layer-wise logit margins, better transfer, vs Adam
   and SGD across transformers and CNNs; the cross-optimizer hop paper `muonft2026`, an ICML poster, is
   MN-7's SGD-span-signature arm with a better-motivated optimizer) and the Muon/Lion pinning-order
   cells (queue item 8, unmeasured); the published AdamW-forgets-less-than-Muon result (arXiv:2605.06654)
   is the contradiction M4 addresses.
5. **A second family for the intervention.** The inversion has two substrates (O1, O3); the
   gauge/scalar-denominator release has one and no critic pass. Qwen-14B gauge experiment (C4).
6. **Is the first-token spike coordinate inside core32, and is the Chen chain real?** V-1 (one intervention
   on banked atlases) plus the composition test — V-scale or pre-norm removal on our object (E14), with
   HUMBOLDT H3 and the 15/32 overlap as the consistent-with evidence.
7. **A practical lever.** None stands. Live proposals with named killers: gauge-protection (T1),
   gauge-released deletion (E1 of the ideation board), Fora energy-matched decomposition (GB-10 = E4; Zhou & Xie arXiv:2606.31092 — label-free
   calibration → per-layer projectors on activation-covariance principal directions plus a narrow spectral
   channel for plasticity; Qwen3-1.7B, three preservation scenarios, beats weight-space projection — the pivot
   RELAW's insulation-null implies, since weight top-σ protection fails; if the sink is high energy × low
   gain, Fora may be protecting the least load-bearing energy), the Intruder Threshold replicated under
   matched-null discipline before MN-6 (E3; Xie arXiv:2607.23711 — a parameter-free per-layer threshold from
   a rectangular spiked-deformation transform, 18 adapters, 9,840 layer scans, within 2× for 82% of layers,
   AUC 0.89, with full fine-tuning below threshold everywhere as its proposed reason full FT does not
   catastrophically forget — the spectral law of the kind RELAW failed to find), and the unasked question of what QuaRot/SpinQuant-style rotation does
   to trainability and forgetting (E27; step-0 bit-identical, sink re-forms).
8. **Identity at the level of mechanism.** Three distinct objects share the construction and the
   signature; whether one mechanism produces all three is inferred, not measured.
9. **Identifiability toll.** Compute the chordal distance between the two disjoint halves' bands (E13,
   offline) and report a reproducible-rank number beside every bottom-k claim; whether the reproducible
   fraction of a bottom-k basis is a general law (Thomas's ~39/128 vs our width-8 kernel, MN-12).
10. **The withdrawn addressing claim.** Behavioral position readout (E12) and RoPE-image exclusion (E11)
    are cheap and unrun; until they run, "carries position" is not re-asserted anywhere.
11. **Scope riders that cost nothing.** GATE3/W15's trained routes are Adam-scoped (E10); PLENUM's
    negative has a named missing axis (E17); the 2B null corpus may sit in Neural Thickets' thin regime (Gan & Isola arXiv:2603.12228: sample N
    random parameter perturbations, keep top-K, majority-vote — competitive with PPO/GRPO/ES on large models
    with no gradients; expert density negligible at small scale) — answer the scale question before the
    next 2B null (E18).

---

## 7. The rule that unifies the sprawl

Every overturned reading in §5 has the same shape: a claim cleared a null matched on **dimension count**,
**chance**, or **uniformity**, and a control matched on the quantity the object actually has — removed
activation energy, coordinate leverage, attention mass, spectral placement, magnitude profile, column norm
— absorbed, inverted, or scoped it (24 landed instances by the 08-20 audit). The operational rules:

- Match the null on what the object *has*, then on its spectral placement; Haar is a floor, not a null.
- A frozen rule must be able to pass its positive control and every branch must be reachable.
- Size the estimand to the object's width; pre-register a k-ladder when the width is unknown.
- A floor is not a ceiling: every "we identified subspace X" needs the same-object split-half number.
- Horizon-match cumulative statistics; match *realized* motion, never nominal dose.
- Read the code next to the definition (reader gain drifted); check units before comparing substrates.
- Verify at the artifact, never at the summary — the index carried three wrong rows for two months; the
  2026-08-25 audit of three agent reports caught seven more (a retired 9×/0.31× pair, a step splice, a
  program mis-attribution, an argmax with no field, a DUAL token quoted bare, two Haar figures merged).
- Carry ≠ use: decodability under ablation of a carrier is near-definitional; a function claim needs a
  behavioral readout under the same matched control (RMASK; Basu 2603.18353; the withdrawn §5).
- A fitted subspace is not an object until its reproducible rank is known: report the same-object
  split-half (GB-A2 0.307) and a simultaneous-split chordal distance (Thomas 2607.05872) beside every
  bottom-k claim; never mix split-half with bootstrap re-draw (MN-12 0.4545).
- Verdict tokens travel with numbers: VOID / EXPLORATORY / DUAL qualifiers ride with 4.96, 5.03, and
  CO-A2 wherever they are quoted; a retired number (9×/0.31×) is grepped for before any quote.
- Same object, same unit, same readout before a ratio is compared: Δppl vs ΔNLL (O3 0.152 vs O1 0.152),
  norm share vs energy share (MN-2 0.125 = √(32/2048)), 6× vs 23.1× Haar (ppl vs ΔNLL).

---

## 8. Update log

- **2026-08-22** — created. Synthesized from six artifact-verified era digests covering every program
  from NTM (2026-04) through VESALIUS (2026-08-20); load-bearing anchors re-read at
  `amundsen_am1_verdict.json`, `amundsen_am1b_verdict.json`, `gutenberg_gb1_verdict.json`,
  `gutenberg_gba_overlap.json`, `gutenberg_gba2_ceiling.json`, `gutenberg_gb2b_o1gain.json`,
  `mendel_arms.tsv`, `2026-08-04_erlangen_result.md`, `2026-08-06_tenant_result.md`. Known gaps carried
  forward: MERCATOR has no result doc and zero `RESEARCH_INDEX.md` rows; GUTENBERG/VESALIUS live in
  unmerged worktrees; SINKFORM's adversarial audit is unrun.
- **2026-08-25** — reconciliation of three agent works (agent 1 = this file's 08-22 version; agent 2 =
  the "three objects, three verdicts" artifact re-read; agent 3 = two literature sweeps) via
  `RECONCILIATION_2026-08-25.md` (116 intake IDs, 29 artifact-verified rows, 20 adjudicated tensions).
  §1 restructured around the three verdicts (wall = optimizer / subspace = inherited / instrument
  survived); the address law re-stated as activation energy with σ²/μ² demoted to a correlate; M5 added
  as link 8; twelve graveyard rows added; §6 re-ranked with E9–E27; an independent omission critic then re-checked all four sources against the
  merge (38 findings, all fixed; the full external-paper detail lives in open item E28). Caught errors, all
  recorded in the reconciliation ledger: the AM-5b step splice (0.951 is at 5000), the retired 9×/0.31× pair, the
  MN-2-not-MERCATOR attribution and norm-share unit, the argmax clause with no field, CO-A2's DUAL token,
  the O1/O3 Haar figures (23.1× vs 6×), and agent 2's over-reach on W15's f_perp. Known gaps carried
  forward: MERCATOR still has no result doc; AMUNDSEN / MENDEL / MERCATOR / SHACKLETON / COPERNICUS /
  GUTENBERG / VESALIUS / SINKFORM have 0 rows in `RESEARCH_INDEX.md` on main; GUTENBERG / VESALIUS
  live in unmerged worktrees (all `gutenberg_*.json` only there); MN-7, CO-F1, TENANT, ERLANGEN, REFEREE
  have no local machine-readable artifact (prose / free-text fields only); SINKFORM's adversarial audit
  is unrun.
