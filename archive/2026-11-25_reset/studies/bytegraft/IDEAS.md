# BYTEGRAFT ideas (live list, nothing run)

Rule (user, 2026-11-05): read everything with a weight-space-programming mindset. Any other way of grafting,
transplanting or connecting networks, subnetworks, abilities or skills goes on this list, and new ideas go on top.

Mindset (user, 2026-11-05): everything is a lesson. An approach that has not worked yet is written as what it taught us and what
we try next. Never "not possible". The refuting line on each idea names the observation that sends us to a better approach.

Each idea carries the observation that would refute it. These are options the LLM editor or the study may use. None
is prescribed to the editor. One writer: the coordinating session. Subagents report ideas in their own files.

---

## G6, local regimes (the owner's theory, 2026-11-10): see `GRAFT.md` G6

Each description of what a network holds (linear direction, curved set, superposed features, one-job unit, memorized table, procedure
state) is right at some sites; cheap per-site tests tell which, and the regime decides how to describe or change the site.

## Phase 2 (from 2026-11-10): the ideas live in `GRAFT.md`

Hypotheses G1 to G5, the six ways to find connections and the first steps (`pointer_1`, `swap_1`, `letters_1`, one connector found by
local tests) are in `GRAFT.md`, each with what refutes it; what is already published is in its section "What is already published,
and what is not" (research pass 5, `research_pass_2026-11-10b.md`).

## Ideas from the adoptions of 2026-11-09 (adoption M1 to M5, `adoptions_2026-11-09.md`)

Fable's "later" list from research pass 2, with the round each waits for. Each source row is in `research_pass_2026-11-09.md` (§1,
§3 or §5) and in `LIT_surgery.md` §9. These IDs are written "adoption M1" elsewhere.

| ID | Idea | Source row | Refuted by |
|---|---|---|---|
| M1 | **A random later divergence as the comparison for the first.** On the same items, every per-item instrument also reads one random later answer byte where S departs from gold, through the instruments' `offset=`; the top 20 copy-effect neurons and a patch built from each list are compared at the same N. Tests whether the first divergence (B1) is where the skill acts or only one wrong row among several. Round 3 | Zhou, "Same Targets, Different Computation", arXiv 2605.07284, v2 10 Aug 2026 (random later disagreements keep 56% of the first-divergence interaction) | the patch built from the random later divergence's list scores within 2 paired SE of the patch from the first divergence's list on `dev` at the same N: the first divergence is not special here, and an editor may read any wrong row |
| M2 | **Parallel and orthogonal parts of Δ(n) copied separately.** For the 300 top copy-effect neurons, S plus only the part of each neuron's Δ(n) parallel to S's weight vector (one scale per row), and S plus only the orthogonal part; two entries with no fit, against A4's fit. Says whether F changed these neurons by rescaling or by turning them. Stage B | Fang et al., NeuroMerging, arXiv 2503.05320, v4 10 Sep 2025 (orthogonal part alone 58.8 against 58.7 fine-tuned; parallel part alone 51.9) | the parallel parts alone reach at least half of the orthogonal parts' G on `dev`: a per-row scale is a lever of its own, as A4 assumes, and the orthogonal-only result of T5-Large does not carry over. (A4 fits the 300 top-‖Δ(n)‖ neurons, SPEC §8; the comparison is matched only on one neuron list) |
| M3 | **KL on edited positions against copied positions.** KL(F ‖ θ) on the answer positions where the gold differs from the source text, against the positions where it copies the source, for the best patch and a random patch of the same N. A whole-answer score can hide the edit under the copied bytes. Round 3 | Mondorf, Wold, Plank, "Circuit Compositions", arXiv 2410.01434, v3 23 Jun 2025 (copy circuit faithfulness on swap 0.64 over all output tokens, 0.01 on the differing tokens) | the best patch's advantage over the random patch is the same, within 2 paired SE, on edited positions as over all answer positions: the whole-answer average hides nothing here |
| M4 | **Word-recovery read.** A logit-lens read at the edited word's last position, layer by layer in the body, for whether the word's token is recovered from its bytes, S against F. Says whether S fails to rebuild the word before it can edit it. Round 3 | Yang et al., "Word Recovery", arXiv 2603.10771, March 2026 (maximum recovery 57.7 to 96.8 across three instruct models) | the share of S-wrong F-right items where F's body recovers the edited word's token by body layer 8 and S's does not is no higher than the same share on items both get right: word recovery is not what separates S from F |
| M5 | **Function vectors as a predictor of transfer between tasks.** The last-position state of F on correctly answered prompts, one vector per task for the 12 tasks; the cosine between tasks i and j predicts the G on task j of a patch built only from task i's items. Tells the editor which tasks can share one patch. Round 4 | Liu et al., "What do Language Models Learn and When?", arXiv 2604.08510, 9 Apr 2026 (function vectors predicted held-out composite trajectories at R² .68 to .84) | the Spearman correlation across task pairs between F's function-vector cosine and the cross-task G is not above zero (its 95% bootstrap interval over task pairs includes zero) |

## Ideas from the adoptions of 2026-11-08 (adoption L1 to L7, `adoptions_2026-11-08.md`)

Fable's "round 3 and later" list, placed in rounds 3 to 5 by `SPEC.md` v2.6 §8. Each source row is in `research_pass_2026-11-08.md`
§2 and in `LIT_surgery.md` §9. These IDs are written "adoption L1" in the SPEC, since L1 to L8 there are the preliminary measurements.

| ID | Idea | Source row | Refuted by |
|---|---|---|---|
| L1 | **Explanation audit.** A second editor rebuilds the patch from the first editor's per-neuron reasons alone, with no patch file; G on `check` of the rebuilt patch against the original at the same N. Tests whether "a reason for every changed neuron" carries the change. Round 5 | mfaseehuddin, *wsp* README, Nov 2026 | the rebuilt patch reaches less than half of the original's G on `check` at the same N: the reasons name jobs but not the change, so the record must also say what each write does |
| L2 | **Blind-first read.** G on `check` of each editor's first commit, made before its first `dev` scoring, against its final commit, paired. Scored after the round from archived entries. Rounds 3 to 5 | Moëll, *handnet* README, 4 Nov 2026 | first commits score no higher than P0 on `check` over the 11 runs: reading before measuring adds nothing here |
| L3 | **Reads-blocked arm.** One editor run with tensor reads blocked (forward passes and scoring only) against one with reads, same start and allotment. Round 5 | Liu, Yang, arXiv 2611.07847, 5 Nov 2026 | the run with reads commits no higher than the reads-blocked run, within 2 paired SE on `check`: weight access adds nothing over computation, as in that paper |
| L4 | **Spare-unit write.** Masked fit on the 16 neurons of layers 12 to 15 with the lowest mean \|activation\| on D_o, against 16 top-‖Δ(n)‖ neurons, N = 16·3H. A way to write new rather than copy. Round 4 | Oskin, arXiv 2609.10210, Sep 2026 | the spare neurons' fit gains less than half of the top-‖Δ(n)‖ neurons' fit on `dev` at the same N, with loss on D_o no lower |
| L5 | **Attribution-chosen circuit.** Copy F's weights for the 200 neurons with the highest one-backward-pass attribution on `dev` answers (RelP, fp32), against 200 top-‖Δ(n)‖ neurons, same N. A gradient used per item, then checked by copying. Round 3 | Arora, Wu, Steinhardt, Schwettmann (Transluce), 20 Nov 2025 | the RelP-chosen copy scores within 2 paired SE of the top-‖Δ(n)‖ copy on `dev` |
| L6 | **Per-layer probe for the third letter** of fresh words, S against F: where character identity becomes readable, and so where a write could read it. Round 3 | Hiraoka, Inui, arXiv 2506.10641, 12 Jun 2025 | S's and F's probe accuracies agree within 2 points at every one of the 16 layers: character identity is not what F's training moved |
| L7 | **Near-miss test of job lines.** Detection F1 on 24 generated contexts per neuron (12 predicted to fire, 12 matched near misses), one-shot reader labels against refined labels. Round 3 | Marin-Llobet, Ferrando et al., arXiv 2605.01555, 2 May 2026 | refined labels' detection F1 is no higher than one-shot labels' on the 50 neurons of H4's job lines |

## Ideas from the two-lens review, 2026-11-07 (S1 to S9, `review_2026-11-07_lenses.md`)

| ID | Idea | Refuted by |
|---|---|---|
| S1 | **Accuracy with one slice kept: input rows or output columns.** The same top-‖Δ(n)‖ neurons, gate-projection rows only, up-projection rows only, down-projection columns only, at S50 and S50/10. The essay's unit of change is a gate projection or a write, not a whole neuron | no slice reaches 60% of the whole-neuron gain at a third of N |
| S2 | **Layer map.** Body layers from F into S, single and last k, on `dev`. The umbrella-to-bee circuit sat in the last three blocks | both maps flat within 2 paired SE |
| S3 | **Reader runs.** An Opus run with no GPU reads the saved maps after each data read and writes the diagnosis, a predicted S50, ranked plans with refuters, and draft lesson rows | its predicted S50 and part are no closer than the grid's defaults over two rounds |
| S4 | **Neuron map in the editor's data folder.** Top contexts per sign on S and F for the top 300 neurons by ‖Δ(n)‖ and the top 100 by task contrast, by the running top-K of `neurons_harvest.py`; `top_contexts` helper | editors never read it, or picks made with it score no higher than `rank_delta` picks |
| S5 | **Teacher-forced scorer for `dev`** (Q3, promoted). Agreement check G-TWIN: 99.5% agreement with `decode`, 3× speedup | agreement under 99.5% on any state |
| S6 | **Planted defect as the known-answer run** (R1, placed). A known answer before any real run | restore within 2 points, then real runs commit nothing at the same allotment: the control was too easy, so raise it to 1,000 neurons |
| S7 | **Interim W0 held-out read** after round 3 on `sealed_w0` | none; a schedule |
| S8 | **F's body into O, first read.** W2's ceiling for 0.2 GPU-h | O with F's body gains nothing over O |
| S9 | **Hypothesis-line arm.** After something works, a matched run without the circuit-hypothesis line in the goal text reads what the hypothesis adds | the arm without the line commits no worse over 3 runs |

## Ideas from the follow-ups seen 2026-11-07 (R1 to R3, `LIT_surgery.md` §8)

| ID | Idea | Refuted by |
|---|---|---|
| R1 | **Planted-defect control.** Change a known small set of F's entries, for example 1,000 values of one MLP tensor, and ask the editor to restore F's score. The answer is known, so this checks the editor itself before it works on S | the editor's restore is no better than the class `N` recipe at the same size, over 3 runs |
| R2 | **Editor-model arm.** The same goal, harness and allotment with an earlier model as the editor. Tests the reported claim that weight-space programming appears only in the newest frontier models, here on a skill | the earlier model's patches reach the same G on `check` at the same size, over 3 runs each |
| R3 | **One-bit `check`.** `check` returns only whether the patch beats the run's best, in place of rounded totals (2606.11045) | held-out G with one bit is no higher than with rounded totals, over paired runs in 2 sets of rounds |


## Ideas from `review_2026-11-05_critic_v2.md`, 2026-11-05 (Q1 to Q10)

Renumbered from P1 to P10 in that file. Q1 and Q2 are in round 1 of `SPEC.md`.

| ID | Idea | Refuted by |
|---|---|---|
| Q1 | **Forced per-byte parse read**, above | S's `fold` under the forced mask within 2 paired SE of plain on `dev` |
| Q2 | **F′, a CUTE-only donor (K15, unscheduled).** Dense fit from S on the 17M-token CUTE share alone, 0.17 GPU-h × `f`. Splits the 31 points into CUTE data and general repair, and gives a cleaner Δ′ for selection. Runner-up for the missing entry | G(F′) on `check` no higher than masked fit at 10⁸ with Δ, or top-N of Δ′ scores no better than top-N of Δ |
| Q3 | **Teacher-forced scorer beside `decode`.** Forward on context plus gold with a mask built from the head's classes, 2 or 3 passes, reading whether argmax over 520 classes equals gold at each step. Same event up to kernel drift, at about 3 forwards per item | agreement with `decode` under 99.5% on `dev`, or speedup under 3× |
| Q4 | **Parallel batch-1 processes on one L40S** | 4 processes give under 1.5× `decode` throughput in J0b |
| Q5 | **On and off-support gradient share as the discriminator** between "support wrong" and "values wrong" | across 10 entries the share does not predict whether adding support or refitting values raises G more |
| Q6 | **`LLM-ADDS` replay.** Same chain with each LLM decision set by the default script | replay equals the pick on every entry, with the LLM's reads no different from default choices |
| Q7 | **Lesson hit rate as a program measure** | sets of rounds with a higher hit rate show no larger frontier gain, over 3 sets of rounds |
| Q8 | **Pooled challengers across fresh `check`s** | pooled promotion confirms on the held-out set no more often than the Ladder over 2 sets of rounds |
| Q9 | **W1 at the tight cap.** Reasons about structure should pay where capacity is short | D at S50/10 no higher than D at S50, with equal runs |
| Q10 | **`decode_strict` at L + 1 bytes** | equal to `decode` within 1 point on every task, on F and on the top 5 patches |

## Ideas from `RESEARCH_methods.md`, 2026-11-05 (K1 to K17)

| ID | Idea | Use | Refuted by |
|---|---|---|---|
| K1 | **Gain vector is the writable form of REPAIR.** Set gains from per-coordinate std on ordinary text | Coherence at no new structure | Gain repair leaves all meters and CUTE unchanged against a shuffled-gain control, on 5 varied patches |
| K2 | **Cost-weighted L0.** Penalty weights each gate by its stored size | Optimizes the scoreboard's unit directly | Size curve no better than top-|Δ(n)| at equal size |
| K3 | **Stage 2 is Phase 1.** LT-SFT with Phase 1 already paid. Compare Keep, Reset, Rewind on one mask | Cheapest sparse fit with a donor link | Reset and Keep equal a random mask at the same size |
| K4 | **Patch-coordinate Bezier.** Control point inside the support, skill weighted to early t | Smallest norm with gain | Line matches curve at every norm |
| K5 | **Output projection first.** Port Table 4 of 2605.06241: rank 8 `o_proj` for a character skill | First low-rank arm | Gain at shuffled low-rank level |
| K6 | **Disagreement table on CUTE.** Port Table 2: share of positions where F's top class differs, F's rank in S, entropy ratio | Predicts how small a patch can be, before any fit | No relation between share and S50 across 3 skills |
| K7 | **Disagreement-weighted KL.** KL only at positions where S and F differ, anchor elsewhere | Sharper signal for small supports | No gain over plain KL at equal steps |
| K8 | **Mixed-success CUTE filter.** Keep items S passes on some sampled rollouts | Port of 2605.06241 §5.1 to characters | Filtered fit no better than unfiltered at equal tokens |
| K9 | **Gauss-Newton on support.** δ = Jᵀ(JJᵀ + λI)⁻¹r on support entries, with J by matrix-free products | One global closed-form step across layers | No better than 20 Adam steps at equal forward passes |
| K10 | **Null-space masked gradient.** Project support gradient away from ordinary-text key covariance | Hard retention inside a fit | Retention equal to anchor KL at higher cost |
| K11 | **Two-pass solve for post-norm.** Solve `down_proj`, forward, recompute R through RMSNorm, solve again | Fixes closed form for post-norm layout | Second pass changes realized effect by under 5% |
| K12 | **Refreshable check.** New generated items every round, parents rescored | Stops adaptive fit on a holdout | Gap between `check` and `sealed` no smaller than with a reused `check` of equal size |
| K13 | **Two scoreboard columns, "carries" and "adds".** Share of patch energy inside Δ's span decides the column | Keeps critic T3 visible | Column rank equal on every entry, so the split holds no information |
| K14 | **Notes-withheld control.** One run per round starts blank | Measures the notes' effect and stops narrowing | No difference in family diversity or score over 3 rounds |
| K15 | **Second Phase 1.** Short fit from S on CUTE-style data alone. Compare its mask to Δ's | Separates skill entries from drift in Δ | Overlap equal to chance, and both masks score alike |
| K16 | **Gradient-Δ dot selector.** Per-neuron −⟨∇L(S), Δ(n)⟩. First-order gain of copying that neuron | One backward pass, keeps the logic of `RESEARCH_repair.md` B2 at neuron level | Rank correlation with realized single-group gain under 0.3 |
| K17 | **Gain floor in the results table.** Every entry is compared with gains-only at equal or smaller size | Cheap, strict baseline | Gains-only sits at zero on CUTE, then the line is removed |

## Ideas from `review_2026-11-05_critic_v1.md`, 2026-11-05 (V1 to V8)

Renumbered from I1 to I8 in that file.

| ID | Idea | Refuted by |
|---|---|---|
| V1 | **Start from the scripted patch.** Editor and scripted continuation both start at P0, with equal size and GPU-seconds | OPEN continuation does not exceed scripted continuation by rank test |
| V2 | **Forked pairs.** One conversation runs HIDDEN to half budget, then forks into OPEN and HIDDEN continuations from one state. Replay of the message history makes the fork exact | Within-pair SD is no smaller than between-run SD |
| V3 | **Nested caps in one run.** Commits at several caps give one curve per run, read from the log | Commits at a small cap inside a large-cap run differ from true small-cap runs by more than between-run spread |
| V4 | **Group-swap map.** Five-part single and leave-one-out swaps as the first read of where a skill sits | No part alone carries more than the same-size shuffled part |
| V5 | **ddmin on neurons.** Split a working patch, keep the half that holds the gain, repeat. About k log n reads, which 1B `decode` can afford | ddmin's patch is no smaller than top-‖Δ(n)‖ at equal gain |
| V6 | **Learned gate on Δ.** Train a hard-concrete mask on entries or neurons with an L0 penalty, values held at Δ. Gives a donor-derived patch with gradient selection | No gain above top-‖Δ(n)‖ at equal size |
| V7 | **Held-out skill read.** Patch selected on CUTE, read on EXECUTE and `_rand` strings | EXECUTE gain is 0 while CUTE gain is high, which marks the patch as format rather than skill |
| V8 | **Scalar calibration comparison.** One logit bias on one head class as the smallest possible patch | Scalar gain within noise on every task |

## I10. Gradient coherence after direct weight edits (the user's idea, 2026-11-05)

After weights are merged or patched, pass gradients to make the result coherent. The direct edit sets the structure. A short
gradient pass repairs the junctions, kept inside the patch's support so size does not grow. This makes LLM weight editing plus
gradient a combined method, not a choice between them. Bolmo Stage 1 then Stage 2 is the same shape at large scale.
Source: user, 2026-11-05.
Refuted if: at equal patch size and compute, direct editing plus coherence scores no higher than the better of direct editing alone and
gradient alone.

## I9. The smallest weight patch that carries a real skill

Find the smallest stored patch that moves a recipient toward a donor's skill. First step: `Bolmo-1B-Stage1` to `Bolmo-1B` on
CUTE, 26.2 to 57.2. Second step: `Olmo-3-1025-7B` to `Olmo-3-7B-RL-Zero-IF` on IFEval, 35.4 to 66.9. A body-only patch can then
be tried on a token decoder, which is the original graft in a form that may work.
Source: coordinator, from steps 1 and 2 of the win list in `BRAINSTORM_design.md`. Approved by the user 2026-11-05.
Refuted if: skill gain at small size stays at the level of a random patch of equal size.

---
## Ideas from `RESEARCH_repair.md`, 2026-11-05 (M1 to M14)

Renumbered from R1 to R14 in that file.

| ID | Idea | Source of the parts | Refuted by |
|---|---|---|---|
| M1 | **Anti-alignment with Olmo's mid-training delta.** τ_mid = main − T_15, a run with 19% math data. Per layer, project τ_mid out of Δ, or add back the part of Δ opposite τ_mid | LATA reference vector; LoX Proj_k | cos(Δ, −τ_mid) per layer inside the shuffled-layer comparison; or Math unmoved at the best coefficient |
| M2 | **LoX on Math.** F + αProj_k(τ_mid), k ∈ {10, 100, 500}. Adds the earlier skill's subspace instead of cutting the later one | LoX | Math at best α not above Math at matched-norm random rank-k projection |
| M3 | **Remove decay first.** Fit c per tensor in Δ = −cS + rest. Score S + rest and F + cS | §1 | No score change beyond drift, in either direction, on any skill |
| M4 | **Adam-moment mask.** Weight Δ by exp_avg_sq at F. Data-free proxy for what the final mix used | Bolmo checkpoints; AIM Eq. 5 | Rank correlation with `cal` Math gradient magnitude no higher than for shuffled moments |
| M5 | **Separability scatter as a check.** (e_C, e_M) per block in three bases: entries, singular blocks, neurons. The ceiling for any selector in that basis | §9 | Scatter collinear in all three: selection cannot beat global α, and the LLM arm is not worth running |
| M6 | **Pretrained-frame split.** Diagonal, off-diagonal, null-space parts of Δ in S's SVD frame, each scored alone | GRRR | CUTE and Math move together in all parts |
| M7 | **Interface corners.** X1, X2. S body with F local may restore Math outright, with no selection | Bolmo App. A | Math(X1) not above Math(F) |
| M8 | **Interpolate along replay.** F and F + replay, δ = 1/2 and a line. Gives Dang's setting, since Stage 2 has no early checkpoints | Dang; R1 | No interior δ above both ends on the two skills |
| M9 | **Replay trajectory subspace.** First 10 replay steps as a basis, then best-of-N search in it | Recoverable Table 4, Theorem 1 | Best-of-N gain on `sel` gone on `sealed`; or no better than isotropic at matched norm |
| M10 | **Activation shadow instead of weights.** Push a Math-restoring δθ to a steering vector v_ℓ, add it as a fixed per-layer bias | Recoverable Eq. 1 | Shadow cosine with the Math contrast under 0.3, or no Math gain on reinjection |
| M11 | **Layer selection.** Compose S and F blocks per position, α_g ∈ {0, 1}. A corner subset of B3 that keeps each block's own trained weights | Sakana data-flow merge | No corner beats the best interior B3 point, and adjacent swaps collapse output |
| M12 | **Teacher-free Stage 2 rerun on a merge.** Short Stage 2 from the best B7 point. Thomson's order: merge, then post-train | Thomson §3.3.2 | Merge plus replay no better than replay alone at equal GPU-h |
| M13 | **Whitening Δ against τ_mid.** Procrustes on concatenated singular vectors, then recombine | TSV-M | STI-style overlap unchanged, or both skills fall |
| M14 | **Agent spans with no weights.** LLM picks items and spans, script builds the mask. Middle arm between replay policy and weights open, as in AgentPatch | AgentPatch | Spans give no gain over item lists chosen at random |

## Ideas from `RESEARCH_harness.md`, 2026-11-05 (H1 to H12)

| ID | Idea | Where met | Refuted by |
|---|---|---|---|
| H1 | **Boundary-only access arm.** Show the editor only interface tensors, hide the body. A step between open and hidden | WSPBench `WeightView.BOUNDARY` | Boundary-only equals hidden at equal compute |
| H2 | **Matched-wrong donor.** A real model of the same shape without the skill, in place of a shuffled donor; harder to detect | WSPBench `WeightView.WRONG` | Matched-wrong arm gains as much as the real donor |
| H3 | **Forecast commit against a menu.** The editor predicts every candidate's effect before testing any | WSPBench selective repair | Forecast error no better than a regression on size and layer; extends A11 |
| H4 | **Host-computed instrument.** Give both arms a precomputed average Jacobian (J-lens) from layer to output, as an array. Gives gradient knowledge with no weights | OpenWiSH `docs/access-levels.md`, Instruments channel | Arms with the J-lens gain no more than arms without it |
| H5 | **Interchange patching as a read.** Patch one component's write with its value from the other model on the same text, and read the output change. Locates skill differences across models with no write to weights | OpenWiSH `agentic_interp` `forward` probe | Patched-component ranking does not predict which edit moves the held-out skill |
| H6 | **Procrustes plus MEMIT across models.** Align two models' latents on anchor words, then a closed-form write. Report claims 0% to 100% recall on two facts from MiMo-9B to TinyLlama-1.1B, no LLM in the edit | `FiveTechSoft/weights` README line 25; report not read. Two facts, unreviewed | Fails on a held-out set of 30 facts, or on any procedure |
| H7 | **Router-level grafting.** In a mixture-of-experts model, direct a skill by editing the router and expert outputs, leaving experts intact | OpenWiSH `tasks/moe` (Granite 1B) | The skill arrives but retained skills fall below the guard |
| H8 | **Decompile then recompile.** Rewrite a donor circuit as a short program with named variables, then compile that into the recipient | OpenWiSH `tasks/decompile` | Decompile score falls to chance above 10-bit programs, or the compiled circuit gives no held-out gain |
| H9 | **Weight program as an IR.** The deliverable is a typed JSON program, not a diff; an editor writes to the IR | MLSurgie | IR cannot express a winning open-arm program at equal compute |
| H10 | **Edit-effect predictor.** Train a model on logged (edit, score change) pairs as a cheap dev surrogate | `ArioMoniri/wsp-lab` description only, not read | Predictor's rank correlation on a held-out run is no better than edit size |
| H11 | **Self-editing.** The recipient, or a sibling, proposes its own edits | `atharva-naik/auto-weight-space-programming` description only, not read | Self-proposed edits score at the level of the replay comparison |
| H12 | **Paired seeds across models in a pass.** "both" mode runs original and edited on one seed per problem, for a paired read at one cost | Release Exp 8 tool | Paired standard error is no smaller than unpaired on byte scoring |

## Ideas from `RESEARCH_bolmo.md`, 2026-11-05 (G1 to G9)

Renumbered from R1 to R9 in that file.

| ID | Idea | Use | Refuted by |
|---|---|---|---|
| G1 | **Byte-shell swap, no token shell.** Keys and shapes match, so build `(body S1, local final)` and `(body final, local S1)`. Two forwards decide if CUTE lives in the body or in local parts. | Run before any token-shell cell. If `(body S1, local final)` keeps CUTE, a body split has nothing to select. Parse stays with the local parts, so state it. | Both swaps score at the lower parent, with no additive pattern, against a same-size shuffled Δ. |
| G2 | **Adam moments as a free importance map.** `optim.state.<param>.exp_avg_sq` and `exp_avg` exist per weight at step 150,000. | Per-neuron `sqrt(exp_avg_sq)` as a mask prior or a Fisher proxy for which weights the Bolmo mix still pulls on. | Spearman with `‖Δ(n)‖` inside ±0.10, and a moment-ranked mask no better than a random mask of equal size. Window is short: β2 = 0.95, about 20 steps. |
| G3 | **Data-share replay.** Fit a masked gradient on Olmo 3's mid-training math (`dolma3_dolmino_mix-100B-1025`) to restore what a 2.4% math mix lost. | T2 baseline for F9. Compares an editor's mask to a data fix. | Math does not rise above final at equal GPU-h, or CUTE falls by more than math gains. |
| G4 | **Token score from a byte model.** A token's probability is the product of fused byte classes across its bytes with a boundary on the last one (Supplementary Eq. 5). | Mix a byte model and a token model on one event space, at parse-matched positions, with no byte marginalization. | The mix gains no more than a byte-level mix on any text class. |
| G5 | **Rebuilt token table.** Run final's encoder on each token's bytes alone and take `out_projection(h_last)` as a new `embed_tokens` row. | Token shell in the space final's body now expects; context-free approximation. | CUTE in token shell no better than with OLMo's table, on a matched failing input. |
| G6 | **Untouched-row test.** Subword rows never used keep their value through both stages. | Cheap check of teacher identity, and a list of rows Stage 2 used. | No row equals its teacher value at Stage 1, or every row changed under zero weight decay. |
| G7 | **Boundary disagreement meter.** Predictor parse and head parse on one text. | Fast collateral read after an edit; a poor edit should raise it. | No rank relation to DROP or CUTE across 10 varied edits (Spearman under 0.5). |
| G8 | **Bwen and Blama as hold-outs.** Largest published math gap with CUTE gain: Bwen 60.2 against 68.2, CUTE 87.2 against 66.9. Pre-norm layout. | Hold-out pairs for D10 and A12, and a test of layout dependence. | Replayed recipe scores at the shuffled-donor level. |
| G9 | **Cross parse.** Pass Stage 1's predicted mask as `boundary_mask` into final, and the reverse. | Separates parse effects from weight effects on CUTE. | CUTE unchanged within SE on both sides, so parse holds nothing. |

## Ideas from `BRAINSTORM_attack.md`, 2026-11-05 (A1 to A15)

Read levels and details are in the file. A1 is the same target the design agent reached independently as D1 and P1.

| ID | Idea | Source | LLM editor use | Refuted by |
|---|---|---|---|---|
| A1 | **Split Bolmo's Stage 2 on one index.** Bolmo final has CUTE 78.6, Math 48.9. O7 `main` has CUTE 56.9, Math 55.3. Same 352,256 neurons, one parent. Goal: a byte model with both. A real two-skill merge with a known answer and no planted training. It can replace the planted arm. | Inference from Bolmo Tables 1, 4. Math loss is continued-training forgetting (Table 4: 49.8 for the token model). | Search Δ(S1 → final) by layer, column and sign for the part that holds CUTE and the part that holds the Math loss. Same index, so no matching. | One global interpolation α reaches both scores within 1 point (no room), or no per-layer or per-column choice beats the best global α on both. |
| A2 | **Reverse delta into the token model.** `O7 main + α(Bolmo final − S1)` on the body, then on the table: `embed_tokens + α(subword_final − subword_S1)`. The table starts from the teacher's embeddings and stays trainable, so rows line up. | Reverse of Bolmo §5.2 Task Arithmetic. `local_models.py:556`, `freeze_params` [artifact]. | Choose tensors and α. This is the direct test of whether a byte-trained skill passes through weights into a token input. | CUTE unchanged at every α, on body-only and table-only writes, against a same-norm shuffled delta. |
| A3 | **Find which path holds the donor's gain before any graft.** In both byte models the byte-rate path bypasses the body. Zero H-Net's `residual_proj`, or hold its main output, and reread the gain. | H-Net Eq. 3; `modeling_bolmo.py:1134`, decoder gets `h_byte` directly [artifact]. | Two ablations per skill. If the gain is in the byte path, a body graft cannot carry it. | Both ablations leave the gain intact, or both remove it equally. |
| A4 | **Logistic mix as room meter and baseline.** Mix next-byte log-odds of donor and recipient with one weight, then with a small context-selected mixer. Run-time connection, no weight moved. | PAQ7 mixing, Mahoney 2005 (search summary only). IDEAS S30 is the same class. | Baseline to beat, and a per-class map of where the donor adds anything. | Donor's mix gain is no larger than a same-family second model's on every class. |
| A5 | **Boundary dose curve.** Feed Bolmo S1 token boundaries mixed with H-Net boundaries at 0.8, 2, 4, 8 and 100 percent disagreement through its `boundary_mask` argument. Read the score at each dose. | `modeling_bolmo.py:1034` [artifact]; Bolmo Table 3. | Learns how much boundary change the body, held fixed, takes before writing a junction. | Curve flat out to H-Net's real boundaries. I8's swap then needs no junction work. |
| A6 | **Keep token boundaries, add the donor on a side input.** The body stays on token ends. The H-Net chunk vector nearest each end enters through a new zero-gain path in a spare direction. | Joins IDEAS S3, B20, B21 with the boundary numbers in Q4. | Avoids the boundary failure. Gain 0 is the identity pair. | Gain stays at 0 at every dose against shuffled chunk vectors. |
| A7 | **Rare-token router.** Keep `embed_tokens[id]` for common tokens. Use the byte encoder's vector only for rare tokens. Perturbed text breaks into rare tokens, so the byte path acts where the token model is weak, and common text is unchanged by construction. | Inference from H-Net Table 3 and Bolmo E Sim 99.8. | Writes the router and the rare-row junction by any tool. | Perturbed HellaSwag gain no better than with a shuffled encoder vector. |
| A8 | **Shuffled donor.** Same architecture, weights permuted within each tensor, not labelled as such. | Inference. LIT_surgery reports, at SNIPPET level, LLMs at chance on shuffled weights. | Editor is not told. Tests whether gain needs the donor's content or only extra capacity. | Shuffled-donor arm gains as much as the real donor. |
| A9 | **Tool-mix replay arm, no LLM.** Sample tool calls and arguments from the run's own record, same budget, no reasoning. | Inference. | Comparison for sequential reasoning, matched on the mix FRAME §3.3 reports. | LLM arm no better than its own replay. |
| A10 | **Weights-hidden arm.** Same LLM and tools, but forward passes and gradients only, no reading of weight values. | WSPBench: repairs with behaviour probes against probes plus weights, Astra 17 vs 32, Sol 14 vs 30, scripted solver 5 (LIT_surgery §8.4, README level). | Directly measures what weight-space access adds. | Hidden and open arms equal at equal compute. |
| A11 | **Edit forecasts.** Before each committed step the editor writes its predicted dev change. | Inference; repo value "predictive". | Separates understanding from luck at zero GPU cost. | r(predicted, realized) no better than a regression on edit size, layer and tool. |
| A12 | **Replay the recipe on a held-out pair.** Turn the run's record into a script, run it with no LLM on a second model pair. | Extends IDEAS S7. | Separates a general method from a fit to one pair. | Replay on the second pair scores at the shuffled-donor level. |
| A13 | **Off-language meter for a junction.** MECHANICS found neurons that fire on non-language input (923 `unexpected_x`, offset neurons), layers 0-1 about 3 times as active on random ids, layers 26-31 a third to a half. Read that signature on a junction's output before scoring it. | `mechanics/results/RESULTS.md` items 7, 11, 13 [artifact]. Use is inference. | One cheap forward ranks candidate junctions. | The measure fails to rank 10 varied junctions by held-out score (Spearman below 0.5). |
| A14 | **Anytime budget readout.** The harness saves a snapshot of the current best program at each budget mark inside one long run. One run gives the whole curve, and differences are paired within run. | Inference. | Editor sees one budget. | Programs snapshotted at 50 inside a 400 run score differently from true 50-budget runs by more than the between-run spread. |
| A15 | **The 1B pair as the working step.** Bolmo-1B-Stage1, Bolmo-1B, OLMo-2-0425-1B, against H-Nets of equal size. About 5 times cheaper per token, with published Table 2 and 3 numbers. | Bolmo card and tables. | All arms run here first. | Tool ranking on 1B does not predict the ranking on 7B. |

## Ideas from `BRAINSTORM_design.md`, 2026-11-05 (D1 to D15)

Read levels and details are in the file.

| ID | Idea | Source | LLM editor use | Refuted by |
|---|---|---|---|---|
| D1 | **Beat both parents by selecting part of a delta.** Bolmo 7B trails Olmo 3 on GSM8K 68.0 against 73.1, MATH 29.8 against 37.5, DROP 65.2 against 71.5 and HumanEval pass@1 40.6 against 49.0, and leads on CUTE 78.6 against 56.9 (Bolmo Table 1). Bolmo Table 4 attributes much of the loss to continued training, not to bytes. So Stage 2's weight change mixes a wanted part and an unwanted part. | numbers `[source]`; using them as a merge target `[inference]`. | split Δ = final − Stage 1 by layer, neuron or singular component. Keep what raises CUTE. Drop what lowers math. | no selection scores above both parents on both measures at any budget, or per-layer interpolation does as well. |
| D2 | **Chunk-constrained tokenization.** run H-Net's encoder and router, split the text at its boundaries, and run the recipient's own BPE inside each chunk. Token IDs stay in the recipient's vocabulary. No new weights, any token model, and H-Net's unsupervised boundaries stay as they are. Every H-Net boundary becomes a token boundary, so the parse is usually finer than canonical. It is not strictly finer: a forced split can change which BPE merges apply beside it. | `[inference]`. Support: Broken Tokens 2506.19004 Table 1 (via page summary): on random finer parses instruct models keep 93.4 (Qwen-2.5-7B-Instruct), 87.7 (Llama-3.1-8B-Instruct), 73.1 (Olmo-2-7B-Instruct) percent of their score. Its §4.1 warns that base models cannot produce sensible text from character-level context (best 0.317 on spelling). | the cheapest possible dynamic-boundary graft, with weight edits on top. Use instruct-tuned recipients. | on held-out text the H-Net parse is no better than random splits at the same added-split count. |
| D3 | **Any parse is a valid code, so the parse is a tool and a baseline.** p(text) is the sum over parses of p(parse). So −log p(one parse) is a valid upper bound on the code length with no side information, whichever rule picked the parse, including a rule that reads future bytes. The token model pays for what the parse reveals. Bolmo §3.1 makes the related point that BPE boundaries already depend on future bytes. | `[inference]`, from the sum rule. H-Net App. A.3 covers marginalization. | search parses for a lower code length. FRAME §5's upper bound tightens, and the best-parse value becomes the baseline every input-side program must beat. | best-parse search gains under 0.001 bits per byte over canonical on held-out text. |
| D4 | **Hidden or absent test.** a low score may hide a skill rather than lack it. Broken Tokens Table 3 (via page summary, Llama-3.1-8B-Instruct): arithmetic 36.5 to 70.2 from right-aligned digit grouping alone, Code Description 68.6 to 82.9 from character-level parsing. The WSP post says an edit "could remove an obstacle that hid an ability" but could not add one. | `[inference]`, joining those two. | the harness runs parse-only and prompt-only arms first. "Added" may be claimed only above them. | parse-only and prompt-only arms never move a named gap beyond noise, so the test is not needed. |
| D5 | **Interface-error map per neuron.** `Olmo-3-1025-7B` and `Bolmo-7B-Stage1` share body weights (to be verified) and differ only in the input path. At the same token ends, a_token(n, t) − a_byte(n, t) is a pure input effect on each of 352,256 neurons. No other pair gives this read. Stage 2's change is the model's own response to that error. | `[inference]`. Prediction: neurons with high interface error are the ones Stage 2 moved most. | names the neurons to edit in P1. Swapping in H-Net boundaries gives a second map for P2. | rank correlation of interface error with ‖Δ(n)‖, net of activation scale, inside ±0.10. |
| D6 | **The tokenizer as donor.** the tokenizer file gives the exact bytes of every token, so spelling is a lookup and needs no neural donor. Write f(bytes(t)) into embedding rows (I1) and read it through a store built as in S1. | `[inference]`, extending I1 and S1. | the no-donor control for any CUTE claim. If it matches the Bolmo donor, the donor did not cause the gain. | CUTE on fresh words no better than the same store with bytes assigned to the wrong tokens. |
| D7 | **Rate switch in the recipient's own last layers.** run layers 0..k at token rate. Expand each token's state into per-byte positions using the recipient's own single-byte token embeddings. Run layers k+1..end at byte rate with the same weights, and emit single-byte tokens from the same head. No donor. Edman and Fraser Table 2 (Pure CUTE, 12 layers): `Mid10 CW`, byte attention with word feed-forward, 64.0 against 0.0 for `Mid10`; `Bot6` 78.5 against `Top6` 16.6. Their conclusion says adapting a pretrained subword model may need a novel approach. | numbers `[source]`, design `[inference]`. | a forward-program edit, repaired with any tool. | CUTE on fresh words does not rise at any k. |
| D8 | **The editor writes the data generator, then picks the mask.** Bolmo got its CUTE gain from about 75M tokens of template data, about 0.04% of the mix (Bolmo App. C). Token Olmo 3 on the same mix reached 72.9 (Table 4). An editor can write template text for a named skill, choose a small mask of neurons, and run a short gradient fit only there. | numbers `[source]`, method `[inference]`. | the editor decides where; the gradient does the fit (T2). | the editor's mask is no better than a random mask of equal size at equal GPU budget. |
| D9 | **Size an edit by rank, not by weight count.** the repo records π0's L17 MLP change as low-rank and coherent (NEURONLINEAGE SPEC §0.2), and WSP Exp 8 is one direction on 64 columns. A low-rank change can touch every weight and still have few degrees of freedom. | `[inference]`. | take the SVD of Δ per tensor and test components in order of singular value. | a rank-k truncation keeps no more of the CUTE gain than a sparse selection with equal degrees of freedom. |
| D10 | **Recipe hold-out across models.** the output of a run is a Python function of a model and its reads, not a weight diff. Develop it on the Bolmo-1B pair. Apply it to the Bolmo-7B pair with no LLM turn. This holds out a model, not only text. | `[inference]`, extending S7. | a selection rule between runs that a dev split cannot give. | hold-out-model score unrelated to held-out-text score across runs (rank correlation under 0.2). |
| D11 | **Edit algebra for a population.** for edits A and B from separate runs, measure score(A + B) against score(A) + score(B). If edits add, combining is mechanical and one composer run is enough. Bolmo §5.2 shows one additive case across an interface. | `[inference]`. | decides whether a second round of editors should share notes or only share edits. | pairs of winning edits interfere on the median pair. |
| D12 | **Byte mixture baseline and a FLOP axis.** two models that give byte probabilities can be mixed online with no edit. A two-model Bayes mixture costs at most 1 bit per sequence above the better model. So a whole-text BPB goal can be met by running both. Token models give byte probabilities by marginalization (H-Net App. A.3). FRAME §5 has no such arm. | `[inference]`. | nothing is refused. A program that runs both models is allowed and is scored at both models' GFLOPs per byte. A merge counts when it is below both parents at about one model's GFLOPs per byte. | the mixture is no better than the better parent, so this arm adds nothing. |
| D13 | **Real-code check on the held-out score.** require `encode` and `decode` beside `score`. On a small held-out sample, decode(encode(text)) must equal text and the real bit count must match the claim within 1%. `score(text)` receives the whole text, so a program can read ahead. Bolmo §3.1.1 warns of up to 16 bits about the next byte leaking through boundary scores. | `[inference]`. | an instrument, not a tool. Registered failing input: a program given a future-byte feature. | that failing input passes. |
| D14 | **A token body fits H-Net XL's main-network position with no width map.** `hnet_1stage_XL` main width is 2048 with 16 heads (`configs/hnet_1stage_XL.json`). `OLMo-2-0425-1B` has hidden 2048 and 16 heads `[metadata]`. Chunk rate is 4.7 bytes against 4.4 bytes per token. The largest H-Net gaps in Bolmo Table 2 run in this direction. | `[metadata]`, use `[inference]`. Makes I4 concrete. | swap the body, then write the two junctions. D2 can replace the input junction. | BPB stays above H-Net's own at every budget. |
| D15 | **Surprise-driven re-parse.** score once. Where a token's NLL is high, re-tokenize that span finer and score again. Keep the lower code length. The recipient's own surprise sets its dynamic encoding, with no chunker. BLT's entropy patches use a separate small model; this one uses the body itself and is a valid code under D3. | `[inference]`. | a body-driven dynamic parse, at the cost of two passes. | BPB no better than a fixed finer parse. |

## I8. Bolmo-7B-Stage1 shares O7's neuron indices (corrected 2026-11-05)

`allenai/Bolmo-7B-Stage1` is `allenai/Olmo-3-1025-7B` retrofitted to bytes, with body parameters held fixed. Names and shapes of
all 352 body tensors match `main`, so 352,256 neurons share an index. Three byte or token models sit on one index: O7,
Bolmo Stage 1, Bolmo final, where Stage 2 unfroze the body. The Stage 1 to final diff is a same-index record of what the
body changed.
Correction: the first version said our saved neuron sets may apply directly. That is false as written. Every saved O7 set is at
`T_15` = `stage1-step1413814`, whose shard hashes differ from `main`, and `main` equals `stage3-step11921` (coordinator
checked the hashes). `main` came 150B tokens later. Bolmo says its body is the checkpoint after long-context extension, runs
it with no YaRN, and stores F32 where OLMo is BF16. Neuron indices transfer; activations and labels need a check. `vocab.json` does not
transfer. The boundary swap has numbers against it; see `BRAINSTORM_attack.md` Q4.
Source: coordinator from the card and config at repo sha `36da4529`; `BRAINSTORM_attack.md` Q1.
Refuted if: body values differ from `main` after a cast, or per-sign activation on token-end patches does not track `main`
against the same read on a same-layer shuffle of neurons.

## Ideas from `LIT_surgery.md`, 2026-11-05 (S1 to S31)

Read levels and details are in the report. Old-method papers appear here only as sources of ideas.

| ID | Idea | Source | LLM editor use | Refuted by |
|---|---|---|---|---|
| S1 | **Build a new gated circuit inside the recipient.** instead of moving donor weights, add a marker, a flag and a store from the recipient's own weights. | HomoHabilis Exp 9 v2 run, Opus 5.5 on Qwen3.5-0.8B (README: `docs/exp9_company_knowledge.md`, `final_answer.md`). | the editor designs the marker, flag and store itself, as that run did. | a repeat run on a second recipient at or below the closed-form recipe (41% held-out, 92% retained on 0.8B). |
| S2 | **Reuse low-contribution neurons as free slots.** the fact store took 128 layer-23 neurons that contributed little to the output. Neuron Transplantation replaces low-norm neurons with high-norm ones from another model. | same run (README); Neuron Transplantation Sec. 3 (FULLTEXT). | rank neurons by output contribution, claim the lowest, and write the graft there. | claiming those neurons drops retained general answers as much as claiming random neurons of equal count. |
| S3 | **Private channel in an unused residual direction.** the run wrote its flag into a direction with little direct effect on the output, then gated on it. | same run, `final_answer.md` items 1 and 2 (README). | let two grafted parts talk through a direction no existing neuron reads. | driving that direction changes held-out general answers beyond a matched random direction. |
| S4 | **Hold upstream fixed, then solve the last layer exactly.** layer 23's `down_proj` cannot affect its own inputs, so least squares on fresh activations predicts output logits exactly. The v4-to-v5 fix was a re-solve after upstream edits made the recorded activations stale. | same run, `final_answer.md` (README). | order edits from early to late, record, and solve the final matrix last. | the re-solved edit scoring no better than the stale one on held-out wordings. |
| S5 | **Donor as a target oracle, with no donor weights moved. (Inference.)** run the donor on the shared text, take its outputs as targets, and solve recipient weights as in S4. | inference, joining I4 with chunk-likelihood matching in ALM (2503.20083, PARTIAL). Only shared text is needed, so byte versus token does not block it. | gate on a recipient-side flag, then fit the store to donor outputs on the skill's contexts. | held-out skill score no better than a store fitted to shuffled donor outputs. |
| S6 | **Send a patch through a shared core.** Bolmo added the weight difference between post-trained and base Olmo 3 to the matching Transformer layers of the byte model. IFEval rose 31.1 to 67.4, against 66.9 for the token source, with no training (Sec. 5.2). The stated condition is embedding resettability: the post-trained core must still work with base embeddings. | Bolmo 2512.15586 Sec. 5.2 (PARTIAL). | treat any token-side checkpoint difference as a portable patch. Test resettability first, which is cheap. | resetting the source's embeddings to base collapses the source's own score, which Bolmo says predicts failure. |
| S7 | **Move the recipe, not the weights.** tdotlab moved the procedure from Qwen3.5-0.8B to 2B and raised correct answers 26 to 46 of 100 at the 8k cap. A closed-form fact recipe moved from 0.8B to 9B, with 33% held-out against 41%. | tdotlab `docs/STATUS.md` (README); HomoHabilis Exp 9 (README). | read the donor's circuit, then rebuild it in the recipient's own coordinates. | the same recipe failing on a recipient of a different family while holding on the same family. |
| S8 | **Find homologous neurons by weight math alone.** tdotlab's readout puts an input along a direction u and reads what each layer-22 neuron writes back. On both sizes 94-96% of the self-feedback is one neuron (0.8B column 573, 2B column 5041). | tdotlab `docs/STATUS.md` (README). Khajavi's Opus runs also picked layer-22 neuron 573 (README). | locate the matching neuron in a second model with no forward pass, then edit or graft there. | the readout's top neuron in a third model having no causal effect on the target token. |
| S9 | **Swap the input interface and keep the core fixed.** Bolmo initializes the global model from the token checkpoint, holds it fixed, and learns only the byte interface until it recovers the token model's behaviour (Sec. 3.2). This is the user's graft in trained form. | Bolmo Sec. 3.2 (PARTIAL); Bao et al. 2602.01007 Sec. 3 (PARTIAL). | the editor writes the junction by closed-form solves instead of gradient training. | a closed-form junction at chance on LAMBADA where the trained one reaches about 70. |
| S10 | **Reuse the token embedding table inside the byte encoder.** Bolmo residually adds the longest subword embedding to the byte embedding (Sec. 3.1). | Bolmo Sec. 3.1 (PARTIAL; sentence seen, the full rule not read). | start the junction from a lookup of the donor table, then write only the residual. | lookup-only junction no better than random embeddings on a token-boundary-sensitive task. |
| S11 | **Judge a junction downstream, not at the junction.** Bolmo minimizes distance after n=4 fixed layers, which substantially beat n=0. Mai et al. match at the target's penultimate layer. In Exp 9, layer 8-17 edits lost about three quarters of the intended logit change. | Bolmo Sec. 3.2.1 (PARTIAL); 2603.12433 abstract (ABSTRACT); HomoHabilis Exp 9 (README). | score each candidate edit by its realized downstream effect. | junction-matched and downstream-matched edits scoring the same at equal cost. |
| S12 | **Graft late.** linear alignment between independent models fails at early and middle layers and appears only at the final one or two. Exp 9 found layers 18-22 work and layers 8-17 do not, and its store is in the last layer. | 2603.18908 intro and abstract (PARTIAL); HomoHabilis Exp 9 (README). | start the search at the last layers of the recipient. | a mid-layer graft beating a late one on held-out score at equal weight count. |
| S13 | **Select units by byte-span correlation with mutual nearest neighbours.** Dravid et al. align two tokenizers on shared UTF-8 byte boundaries, mean-pool, take Pearson over all aligned positions, and keep mutual top-1 pairs. An input-permutation comparison leaves about 20-100 pairs. | 2606.03990 Sec. 3 and Appendices B, C (PARTIAL). | this is the correlate step of the user's idea, and it gives the editor a short candidate list. | pair counts on byte-versus-token models at or below the input-permutation comparison. |
| S14 | **Correlate, then write a masked transported update.** Transport and Merge turns activation correlation into a mixing plan and adds a masked, scaled update to top-k target neurons. Best alpha is 0.05-0.15, default k is 128. | 2602.05495 Eq. 14-18, Fig. 5, App. A (FULLTEXT). | the editor replaces the fixed rule, choosing layers, k and alpha by test. | fused-without-adaptation scores no better than a plan with shuffled columns. |
| S15 | **Add the donor as an expert with a written router.** BrainSurgery plans turn two dense MLPs into two experts with a zero-initialized gate. The essay reports highly specialized experts and a router that is one small linear layer. | 2606.09707 Fig. 1 (PARTIAL); essay language section (PARTIAL). | the editor writes the router in closed form so the donor branch fires only on skill contexts. | a written router firing on ordinary text at the rate of a random linear router. |
| S16 | **Concatenate, then prune to size.** join both models' neurons with zero cross weights, then prune by L2 norm to original width. | Neuron Transplantation Sec. 3 (FULLTEXT). It needs a fine-tune and fails on near-duplicate models. | the editor writes the few cross weights that matter instead of fine-tuning. | written cross weights no better than zero cross weights. |
| S17 | **Duplicate or stack layers.** duplicating selected middle layers reportedly lifts downstream scores. MergeKit stacks layer ranges from two models. | BrainSurgery Sec. 4.1, citing Ng 2026 (PARTIAL; Ng not read). | a cheap structural edit with no new weights to invent. | duplication gain within noise on a benchmark Ng did not use. |
| S18 | **Transfer the gate and the value separately. (Inference.)** in SwiGLU neurons the essay reports the value learns broad families and the gate learns specific ones, in vision models. | essay language section (PARTIAL). The use below is inference. | keep a recipient's value and write a new gate, so an existing broad neuron fires on the new context. Exp 9's store did this with gate equal to the flag. | gate-only edits having no effect on output at any dose. |
| S19 | **Try sign reversal with a dose, not only removal.** the released Exp 8 update is W minus 6 times a projection, which reverses the component rather than removing it (issue 4, KidIkaros). On layer 22, tdotlab's same-shaped edit P64 made things worse and its opposite A64 helped. | release repo issue 4 (FULLTEXT); KidIkaros README; tdotlab status (README). | always test both signs and at least two doses. | both signs and all doses within noise of a matched random direction. |
| S20 | **Locate a skill with matched pairs.** Exp 8 found its direction from four matched contexts. CNT uses paired requests that differ only in the target function. Contrastive neuron attribution picks the top 0.1% of MLP neurons from forward passes alone. | repo note on Exp 8; CNT Sec. IV-B (FULLTEXT); 2605.12290 (ABSTRACT). | find the donor circuit for a skill before reading any weights. | the located neurons' ablation matching random ablation on the skill's score. |
| S21 | **Cheap compatibility test by random swap.** CNT's NTRR copies 10% of random weights from the donor and measures output KL. Lower predicted better transfer. | CNT Sec. IV-A, VI-E (FULLTEXT). Tested only within one architecture. | run a junction-level version before spending forward passes on a graft. | no rank correlation between the test and final graft score across donors. |
| S22 | **Overwrite instead of zeroing.** pruning CNT's selected weights left refusal at 100%; replacing them with donor values dropped it to 0.67% (Table XII). The authors speculate about counter-activations. | CNT Sec. VII (FULLTEXT). | when disabling a function, write donor-derived values, not zeros. | zeroing and overwriting scoring the same on a second function. |
| S23 | **A shared sparse dictionary as a common handle.** SharedSAE trains one dictionary with per-model encoders and decoders; a new model attaches with the dictionary held fixed. Steering one latent moves all four models toward the same concept. | 2609.04344 Sec. 1-4 (PARTIAL). | name a target latent, then write the edit in each model's own coordinates. | latent labels transferring while steering effects do not, on a held-out model. |
| S24 | **Compile an explanation into a circuit. (Inference.)** a neuron paper states what a neuron does. An editor could read that text and build the same function in another model. | essay "Explanations That Can Lose" and the neuron paper gallery (PARTIAL). Combination is inference. | use the essay's blind-maximum test as the acceptance test for the built circuit. | the built circuit failing blind maximum at the rate of a built circuit from a shuffled explanation. |
| S25 | **Project a weight delta across different models.** Cross-LoRA aligns two models by truncated SVD and projects a LoRA update into the target, with no data and no training. | 2508.05232 (ABSTRACT). | project a successful edit such as Exp 8's delta, instead of re-searching it. | the projected edit no better than a random delta of the same norm. |
| S26 | **Define targets by shared anchors.** relative representations express a point by similarity to fixed anchor samples. | 2209.15430 (ABSTRACT). | write targets as similarity to shared anchor texts, which needs no coordinate match. | anchor-defined targets no better than raw activation targets across tokenizers. |
| S27 | **LLM emits a small parameter module.** SkillSmith outputs new prefix weights for a target skill. It is a trained system, not a general LLM. | 2607.27497 (ABSTRACT). | a general editor writes a prefix instead of touching the core. | a written prefix at or below text-only instruction. |
| S28 | **Fit a block between fixed neighbours.** Mixture of Training fits layer blocks inside a fixed aligner scaffold and recomposes them. NOT re-tunes one layer each side of a replaced block. | 2608.13277 (ABSTRACT); NOT Sec. 3.4 (FULLTEXT, with reliability warning in Section 3). | replace gradient fitting with a closed-form re-solve of the block's last matrix. | closed-form re-solve leaving perplexity at the unrepaired level. |
| S29 | **Use entity cells as writable slots.** sparse entity-selective MLP neurons; per a search summary, injecting activation at a placeholder token can restore recall. | 2604.01404 (ABSTRACT; the injection result is SNIPPET). | repoint an entity cell at new content, instead of building a detector. | repointing failing on entities outside the popular set. |
| S30 | **Connect at run time, with no weight edit.** R-Stitch and HybridStitch hand generation between two models during a run. | 2507.17307 and 2603.07815 (SNIPPET). | the editor writes the handoff rule, not weights. | handoff no better than always using the stronger model at equal cost. |
| S31 | **Use bytes as the shared output space.** any two byte models share an output space, so distillation between them does not depend on their tokenizers. It is a position paper with two proposed experiments. | 2608.03599 (ABSTRACT). | byteify both models first, then edit between two models with one output table. | transfer between byte models no better than between token models with overlapping vocabularies. |

## Ideas from `LIT_bytes.md`, 2026-11-05 (B1 to B29)

| ID | Idea | Source | LLM editor use | Refuted by |
|---|---|---|---|---|
| B1 | **Delta transfer (Task Arithmetic).** Add `θ_post − θ_base` to matched layers | Bolmo §5.2, App. D, FULLTEXT | Copy any edit found on a token model to its byte counterpart, or the reverse, with no training | The same delta on a Stage 1 checkpoint gives under half the gain it gave the source model |
| B2 | **Direction removal.** Subtract one direction from 64 MLP output columns in two layers | Weight-Space Programming (WSP) Exp. 8, FULLTEXT | Search the public H-Nets for a repetition direction; issue #11 and the jfrick card report repeated output | No single direction predicts repetition, or repeat rate is unchanged against an equal-size random-direction edit |
| B3 | **Small separate path.** A few units per layer read chosen inputs and switch off on a condition | WSP Exp. 4, FULLTEXT | Write one narrow behavior into main-network MLP units | At 1.27B, the path moves the behavior no more than a same-size random path (Exp. 4 had 171,664 weights) |
| B4 | **Circuit graft between different models.** Stated as future work, no result | WSP "What Comes Next", FULLTEXT | Direct statement of the plan: copy a circuit from H-Net into a token model | Target gains no ability beyond a shuffled-circuit control; WSP's Gemma run already failed to add ability |
| B5 | **Copying-head transplant.** `[inference]` from reading induction heads by matrix products | WSP Exp. 3, FULLTEXT | Locate copying heads in one main network and write them into another through a width map | Repeated-string copying score of the edited head stays at or below 0.02 (true copying heads: 0.22 to 0.55) |
| B6 | **Affine stitch.** Maps between residual streams move SAEs, probes and steering vectors | Chen 2506.06609, ABSTRACT + Fig. 1 (maps are trained) | Fit the map in closed form in the kernel `[inference]`. Whether least squares counts as "no gradient training" is the coordinator's call | R² is no better than a random-subspace comparison matched on energy, or a moved steering vector has no effect |
| B7 | **Stitch layers between fixed models.** Small layers feed fixed experts into a fixed seed | BTS 2502.00075, ABSTRACT; StitchLLM, search summary | Reuse the connection points; write the stitch by closed form or by hand | Non-zero stitch scores no better than a zeroed stitch on the expert's domain |
| B8 | **Closed-form layer merges.** PLeaS, RegMean, RegMean++, NAN | Search summary only | A kernel subroutine the editor may call | Merged layer scores below both parents |
| B9 | **Token table as a byte residual.** Add the longest-suffix token embedding to each byte embedding | Bolmo §3.1, FULLTEXT | Build the lookup in the kernel; attaches a token table to a byte model without training | Encoder output at token ends is no closer to the token embedding than with a shuffled lookup |
| B10 | **Byte table from token table.** `E[b]` is the mean of embeddings of tokens containing byte b | ByteChunk Eq. 4, FULLTEXT | One closed-form write of the 256-row table | BPB no better than random init on the same body (ByteChunk: 3.13 against 4.2) |
| B11 | **New-token embeddings from old ones.** FVT, FOCUS, OMP | Bolmo §2, §5.1, FULLTEXT; OMP search summary | Write a chunk's embedding as a sparse combination of token embeddings | Reconstruction error stays high; Bolmo App. E reports high-rank tables |
| B12 | **Token model to byte probabilities with no decoder.** Marginalize tokens, or online BPE | H-Net App. A.3, FULLTEXT; Singh 2604.07466, TokShop paper, search summary | Attach a kernel algorithm in place of decoder weights | Cost per byte exceeds budget (H-Net calls these impractical for sampling), or byte and token likelihoods disagree |
| B13 | **External boundary injection.** Replace router output with another source's boundaries | H-Net code `ChunkLayer`; Cartesia Post II, FULLTEXT | Feed BPE or another model's boundaries into a public checkpoint | BPB with injected BPE boundaries is no better than random boundaries at the same rate |
| B14 | **Threshold edit.** Move the 0.5 boundary threshold | AdaptiveChunking pilots card; H-Net code | One scalar change to chunk rate | Chunk rate does not move because `p` is saturated (§2.2.3 expects values near 0 or 1) |
| B15 | **Compile the tokenizer into weights.** `[inference]` | WSP Exp. 6, FULLTEXT; Bolmo §3.1.1, FULLTEXT | Write BPE rules as a small network with one byte of lookahead, then use it as the router | Held-out boundary accuracy is under 99%. Control: Bao's separate router gave LAMBADA 39.1 against 69.5 |
| B16 | **Export chunks as a fixed vocabulary.** `[inference]` for H-Net | ByteSpan 2506.18639, ABSTRACT; H-Net App. A.3 | Count chunk strings, average their vectors, hand the table to a token body | Top 128k strings cover under 90% of bytes, or one string chunks differently across contexts (Cartesia's in-context tokenization) |
| B17 | **Entropy boundaries from a small model.** | BLT, ABSTRACT; Post II, FULLTEXT; Bolmo §5.1 | Written rule computed in the kernel; no router weights touched | No better than fixed-width chunks at the same rate |
| B18 | **Per-example merges of tokens.** | Bolmo §5.1, FULLTEXT; Feher 2411.18553, search summary (uses a trained hypernetwork) | Merge adjacent tokens; write the merged embedding as a mean `[inference]` | Worse than SuperBPE transfer at equal compression |
| B19 | **Reuse a trained public connector.** `[inference]` | Bolmo Stage 1 repos, HAT repos, metadata | Take `Llama-3-Blama-8B-Stage1` byte parts as a ready connector to Llama 3 8B, then attach H-Net parts to it | Connector plus source body disagrees with the source model at token ends beyond the Stage 1 gap |
| B20 | **Spare main-network coordinates.** `[inference]` from code | H-Net `pad_dimension`, `[..., :D]` | Replace the constant padding block with per-chunk features, such as a projected token embedding | Main output responds to these coordinates no more than to a random-direction control |
| B21 | **Zero-gain attach, then gain sweep.** `[inference]` from zero-init residual | H-Net §2.3, code | New path starts as an exact no-op; raise gain by hand across forward passes. Gain 0 is the identity pair | Every gain above 0 is worse than gain 0 on the target measure |
| B22 | **Boundary-logit offset.** `[inference]` | Bolmo §3.1.1; Haltiuk, FULLTEXT | Add one constant to the 256 boundary classes of the 512-class head to change decode patch rate | Bytes per patch does not move, or the next-byte marginal moves more than under a control offset |
| B23 | **Score after n fixed layers.** Match representations after 4 layers, not at the embedding | Bolmo §3.2.1, FULLTEXT | Use as the editor's read-only score between edits | n = 4 distance ranks hand edits no better than n = 0 on the target measure |
| B24 | **Interleaved byte and word layers.** | Edman, Fraser 2609.00463, ABSTRACT + conclusion | Insert byte-rate layers between token-body layers; authors say adaptation may need a novel approach | CUTE does not rise after insertion |
| B25 | **Draft and verifier coupling.** Small byte network every byte, large network on chunks | H-Net §2.4, FULLTEXT | Couple a token model and a byte model at runtime, no weight edit `[inference]` | Coupled pair scores below the token model alone at equal compute |
| B26 | **Ability localized to Q and K.** HAT adapts long context by training only query and key projections | HAT §4.2, FULLTEXT | Limit hand edits for long context to those matrices `[inference]` | Edits to Q and K change long-context score no more than edits elsewhere |
| B27 | **Factor the token table into byte factors.** `[inference]` | Kronecker 2605.29459, search summary; Bolmo App. E | Write a structured table by SVD or Kronecker factors | Explained variance stays low at usable rank |
| B28 | **Separate next-byte and boundary distributions.** A hypothesis, no results | Haltiuk 2608.03599, FULLTEXT | Edit one marginal, read the other; `1 − F1` is the boundary read | An edit to the next-byte marginal moves boundary divergence as much as a control |
| B29 | **Copy-and-shift position map.** Chunk at a token's first byte pairs with the previous token | H-Net App. F, FULLTEXT | Written rule for pairing byte and token positions in any read or stitch | The unshifted map stitches equally well |

---

## I7. Difficulty ladder for the editor

Run one editor on pairs of rising difficulty: same indices and same parent, then same architecture from different
seeds, then different architecture, then byte against token. It stops at the first step it fails, and that step is
the result.
Source: coordinator, inference.
Refuted if: difficulty does not order the outcomes, for example the byte step succeeds where a same-index step fails.

## I6. Text-and-action merge on π0

Donor PaliGemma-1 holds text. Recipient π0 holds actions and lost text. The two share indices, so nothing needs
matching, and no skill has to be planted. Goal: one model with both. NEURONLINEAGE already specifies the instruments:
S1 checks that actions stay bit-identical, S2 restores the action-silent part of L17. The editor's program can be
scored against that restore. S2 has not run, so its text score is not yet known.
Source: coordinator, from `/Users/abaybektursun/projects/interp_research-clean-neurons/studies/neuronlineage/SPEC.md`.
Refuted if: at equal action change, the editor's program does not exceed the restore's text score.

## I5. Sibling skill merge

Two fine-tunes of one parent hold different skills. Goal: one model with both. Candidates in the weight cache:
`google/gemma-3-4b-it` and `google/medgemma-4b-pt` from `google/gemma-3-4b-pt`; `allenai/Molmo2-4B` and
`allenai/Molmo2-ER`, which are siblings. Same indices, real skills, no planted training. The Gemma parent relation is
not verified.
Source: coordinator, from `infra/pg/matrix_repo_facts.json`.
Refuted if: the editor's model scores no higher on both skills than adding the two weight diffs to the parent.

## I4. Large body into H-Net

The reverse direction. Put a pretrained transformer's layers in H-Net's main-network position, and let the editor
write the connection. Whether H-Net's main network is a plain transformer is pending in `LIT_bytes.md`.
Source: coordinator, inference.
Refuted if: bits per byte stays worse than the unedited recipient at every budget.

## I3. Add neurons at zero output

A new neuron with a zero output column leaves the model exactly as it was. Scaling that column gives a dose curve on
every addition, with an identity check at dose 0.
Source: coordinator, from the withdrawn first frame.
Refuted if: added neurons at dose 0 change any output, or no dose beats the matched random addition.

## I2. Correlate to find what is absent

A donor neuron that correlates with a recipient neuron is redundant. Regress the donor neuron's activation of each sign on the recipient's stream
at the same byte position, and rank each neuron and sign by how much the residual predicts the next bytes.
Source: coordinator, from the withdrawn first frame.
Refuted if: high-residual neuron signs add no more than low-residual ones matched on size.

## I1. Byte features in embedding rows

A token ID fixes its bytes, so any function of those bytes can be written into embedding rows with no new module:
E[t] += c · f(bytes(t)). It cannot carry dynamic boundaries.
Source: coordinator, inference.
Refuted if: the write does not improve spelling-dependent items over a matched random row write.

## I0. Byte and token merge by LLM weight-space programming (the user's idea)

Run the same input through a dynamically encoded byte-level model and a token-level transformer decoder, correlate
their activations, and have an LLM merge the specific weights needed. No linear projection, no gradient learning.
Source: user, 2026-11-05. Design in `FRAME.md`.
Refuted if: bits per byte does not beat both the random edit and the no-donor arm at any budget.

## Beyond this study (2026-11-10, from the owner's questions)

The graft items below (X4, X5 and the two-model joins) are adopted as phase 2's plan of record in `GRAFT.md` (2026-11-10).

Every item below is an idea, not a result. Every paper named is a lead whose full text has not been read; the next research pass
reads them. They are not in `LIT_surgery.md`.

**X1. The clean-circuit hypothesis for RL-trained models (the owner's).** Two rows, each with its refuter.
- Row 1: an RL weight change is a few rank-1 (when, what) components. Predicts: a low-rank part of the change, or a few steering
  vectors, recovers most of the gain. Refuted if the gain needs high rank.
- Row 2: a supervised stage's change is a circuit with necessary parts. Predicts: random samples of the change fail. Refuted if random
  samples keep the gain.
- His earlier data: on OLMo-3.1-7B-RL-Zero-Math a random 0.1% of the MLP change scaled by 1,000 read 85.2 on MATH-500, against 92.0
  for the full model and 57.2 for the base; its most-changed 0.1 to 3% of neurons read 57.6 to 63.8 (`SPEC.md` §8 A17, quoting
  `studies/next/20_ABSTRACT.md` on main). On Bolmo the same sample reads 0.00 (`HANDOFF.md` §0).
- Caution: tolerance to sampling may come from a small change in a linear regime, not from low rank. The test that separates them
  is accuracy against rank kept.
- Research pass 4 (2026-11-10, `research_pass_2026-11-10.md` §B): row 1 is published for RL. Cai et al. 2510.00553 keep the top
  singular pair of every weight-change matrix, rescaled to the full change's norm: 100% of the full model's MATH-500 accuracy for
  DAPO, 2.5% for offline SFT (a ratio of accuracies, not the share of the gain); mean update norm 0.01 against 10.75. X1 is now a
  replication on OLMo-3 RL-Zero math plus the untested part: per-component tests of v and u, and agent labels. Rank results are read
  as the share of the gain, rescaled and unrescaled.

**X2. RL as selection.** A policy gradient trains on the model's own samples, so a step changes how often existing behaviours
occur. Predicts: the rank of the change grows with RL steps. Needs checkpoints along one RL run. Refuted if the rank is high from
the first checkpoints on.

**X3. Three numbers that place a base and fine-tuned pair between selection and construction.** Tolerance to random sampling at
matched realized change; accuracy against rank kept; the interaction share on log-odds. A survey over public pairs needs no
training. Refuted as a scale if the three numbers do not order the pairs the same way.
Research pass 4: accuracy against rank kept exists for RL against SFT (Cai et al. Table 8); here it is read as the share of the
gain, with and without rescaling to the full norm, and at matched realized change.

**X4. Agent-built connections between two models.** The size of a connection and the data it needs should scale with the width of
the skill's interface (the directions it reads and writes), not with the model. A transplant that works is a scoring rule for an
interpretability claim. This study's W2 and `o_transfer_1` are the first test. Refuted if connection size tracks model width at a
fixed skill.

**X5. How many agents.** Depth where parts interact (here, attention pays only with the MLP change); breadth where units can be
judged alone (labelling rank-1 components of an RL change). The curve of verified findings against agent count is itself a
measurement of how modular the model is. Limits: every read is a forward pass, and runs spread, so several deep runs with different
angles. Refuted as a measurement if the curve does not differ between a modular and an interacting change.

**X6. A second skill for this study.** An RL-trained pair, such as the owner's math model, where the change may be the easy case for
agent-written edits. Bolmo's second stage sits at the construction end. Candidate only, after this study has a result (`SPEC.md`
§11.2).
Research pass 4: such a pair would face very small trained comparisons. A labelled rank-1 LoRA exists (Ward et al. 2511.06739),
LLM labelling of a weight change's singular vectors exists (Watch the Weights, 2508.00161), and TinyLoRA reaches GSM8K 91% with 13
trained parameters under RL (2602.04118).

**Leads** (summaries seen 2026-11-10, full text not read):
- "Base Models Know How to Reason, Thinking Models Learn When", ICML 2026, https://icml.cc/virtual/2026/poster/66610
- "Learning to Interpret Weight Differences in Language Models", arXiv 2510.05092
- "Watch the Weights", arXiv 2508.00161
- an ACL 2026 crosscoder comparison of RL and SFT tuning, https://aclanthology.org/2026.acl-long.1808.pdf
- Stochastic Parameter Decomposition, arXiv 2506.20790

**Status of the leads (research pass 4, 2026-11-10, `research_pass_2026-11-10.md` §B).** All five read: Venhoff et al. 2510.07364
(all text but four taxonomy tables), Zhong and Raghunathan 2508.00161, Shi et al. ACL 2026 long 1808, and SPD 2506.20790 in full;
Goel et al. 2510.05092 in full except App. G's text (it already had a pass-1 row in `LIT_surgery.md` §9, so the note above that the
leads are not there was wrong for it). None contains accuracy against rank kept for an RL weight change, but Cai et al. 2510.00553
(ICLR 2026, read in full) does: X1 row 1 is published for RL (rank 1 of each matrix, rescaled, keeps 100% of DAPO's MATH-500
accuracy; SFT keeps 2.5%), and its App. E reads the pair as key v and value u. LLM labels of a weight change's singular vectors are
in 2508.00161. X1 becomes a replication on OLMo-3 RL-Zero plus per-component tests of v and u and agent labels.
