# Adoption decisions from research pass 1 (Fable, 2026-11-08)

Source table: `studies/bytegraft/research_pass_2026-11-08.md`. "Adopt now" goes into SPEC v2.6 and round 1. "Round 3+"
waits for a patch to exist. "Noted" is recorded in LIT_surgery.md and not acted on.

## The state of the field, in one paragraph

In the week of 2026-11-04 to 11-07 four public repositories had Claude Opus 5.5 or Fable 5.1 edit weights without
gradients: a loop-control fix on Qwen3.5-0.8B that moved MATH-500 from 6.8 to 56.9 with 9,216 weights (XLRA), the
elicitation of a password-locked skill in Gemma 3 1B with recovery between 0.5% and 90.2% over four runs (vayllon301),
a GPT-2 fact written by linear solves (MaceTenth), and networks written blind from reasoning (handnet). All of them
unlock or elicit what the model already has, or write a fact. None installs a skill the model did not have. That is
still open, and it is our claim W1. The nearest published method to ours is Sun et al. 2604.13694: copying single SwiGLU
neurons (gate row, up row, down column) from an instruct checkpoint into its base restores instruction following, and
ranking neurons by the effect of copying them beats ranking by the size of the change.

## Adopt now (into SPEC v2.6, stage A, R1, the editor, the reader)

| # | what | from | cost | why it matters here |
|---|---|---|---|---|
| A1 | The one-ulp read: C on `dev` and `check` of S against S with one float32 ulp added to every entry of `model.norm`; count the items whose output changes. Before any other round-1 read. | XLRA | 2 `dev` reads | XLRA saw a rounding step in an untouched tensor move a suite about 5 points. Our "within 2 points" and "drop of 5" rules are near that. If the flip count is large, the rules change before data is seen. |
| A2 | Copy effect as the way candidate neurons are found: for a candidate neuron, copy F's gate row, up row and down column into S and score a probe set of about 50 items; also the per-item version for the editor (`copy_effect(layer, n, items)`). The norm-ranked list stays as a labelled comparison. | Sun et al. 2604.13694 | 300 candidates × 50 items ≈ 30 min on one L40S with 4 scorer processes | This is the mechanistic selection the mission asks for: what happens when this one neuron is F's, measured, not inferred from a norm. Weight-ranked and activation-ranked top-20 overlapped only 0.34 to 0.37 in their study, so the norm list is not a proxy. |
| A3 | Position-dependent graft: S running F's body only at positions inside the answer span, against only at positions inside the instruction text. | Nief et al. 2506.20746 | 2 `dev` reads | Says where in the sequence the skill acts. Feeds the editor's picture of the mechanism. |
| A4 | Per-neuron scaling fit: one learned multiplier per neuron output column on the 300 top-‖Δ(n)‖ neurons (300 numbers), both signs, against the same on 300 random neurons. | Bushnaq (Goodfire) | 2 fits | The strongest form of the clean-neuron hypothesis: if the skill is a circuit S already has, retuning 300 gains might be enough. If 300 numbers move G, the smallest patch is tiny. |
| A5 | Direction read: S with the mean F − S residual difference at body layer 8 (first 5 positions of 10,000 D_o documents) added at every position, against a norm-matched random direction. | Minder et al. 2510.13900 | 2 `dev` reads | If the skill is partly a direction, a patch that writes that direction from one neuron is a candidate. |
| A6 | Gate-row ablation beside R1's down-column ablation: zero the gate rows of the same 300 neurons; and 300 random neurons in the same layers as the comparison. | Ruscio & Thompson 2605.16600; Sun et al. | 2 `dev` reads | Both papers find the change lives in the reader rows (gate, up) more than the writer columns (down). R1's 5.4-point defect zeroed down columns; the gate-row defect may be the sharper known answer. |
| A7 | Stage B's comparison set becomes: dense fit; a learned mask over Δ from 64 `train_words` items at 10⁵ and 10⁶ entries (Panigrahi; Localize-and-Stitch); top-\|Δ\| entries at the same N; whole neurons by ‖Δ(n)‖ at the same N. Drop the five-size gradient-norm ladder. | Panigrahi 2302.06600; He et al. 2408.13656; Bandarkar 2410.01335 | 4 fits | The learned mask is the field's best non-LLM method for exactly this task (0.01% of parameters kept 95% of accuracy). Beating gradient-norm top-k alone would not be a win anyone counts. |
| A8 | Break rate on every entry: share of `check` items correct under S and wrong under θ; and local off-target change: KL(S ‖ θ) at `dev` prompt positions beside the loss on D_o. | Mechanist 2608.12036; Bushnaq et al. 2610.20748 | free, from stored per-item results | Two numbers every reader asks for; both are cheap once the items are stored. |
| A9 | Repeats: two editor runs with identical goal text, P0 and allotment in round 3, and their difference against the paired spread. | vayllon301 | 1 editor run reassigned | Recovery ranged from 0.5% to 90.2% across four runs at one budget. One run's G means nothing without the spread. |
| A10 | Tool-use record per editor run: number of `top_contexts`, `copy_effect`, `patch` and `acts` calls, and the share of patch neurons whose map entry the editor read before committing. | AuditBench | free, logging | Agents in AuditBench used effective tools 5 to 10 times then returned to conversation. We need to see whether the editor reads before it writes. |
| A11 | R1 scores the editor's reasons: precision and recall of the neurons named in its reasons against the planted set. | Khan et al. 2606.24026 | free | The one place we have ground truth for "a reason for every neuron". |
| A12 | Reader controls: the random comparison for job lines is drawn uniformly from all 131,072 body neurons, unresolved counted; one reader run per block of rounds receives the map with neuron identities shuffled; one receives contexts mixed 70% with random neurons' contexts. | Evidence Press; Ahmed 2611.08070; Haklay et al. 2603.20101 | API calls, text only | A reading that survives shuffled identities came from priors, not the data. |
| A13 | Keystone count: the neurons whose zeroing collapses S (top mean \|activation\| across one prompt per task family, intersected); report how many fall inside every random comparison set and every support. | Ji et al. 2605.24846 | 1 `dev` read + counting | A random comparison set that happens to hold a keystone neuron is not a fair comparison. |
| A14 | Wall-clock hours and dollars on every entry, LLM-written and fitted alike. | MaceTenth | free | In their repair, LoRA solved 48 of 48 in 8 minutes against the Opus edit's 46 in 110 minutes at $12. Size of change is not the only axis a reader weighs. |
| A15 | Super-weight check: the number of S's 100 largest-magnitude entries inside each support; supports exclude them unless the editor says why. | Subramanian et al. 2607.08733 | free | Training only the largest coordinates collapsed OLMo-1B at every k. |
| A16 | Layer-correlation line: Spearman across the 16 body layers between ‖Δ‖/‖S‖ and the layer map's single-layer G. | Wang 2609.26147 | free once the layer map exists | Tells whether weight change predicts function here, which O2 questions. |

## Round 3 and later

| # | what | from |
|---|---|---|
| L1 | Explanation audit: a second editor rebuilds the patch from the first editor's per-neuron reasons alone, no patch file; G on `check` of the rebuilt patch against the original at the same N. | mfaseehuddin/wsp |
| L2 | Blind-first read: G on `check` of each editor's first commit (before its first `dev` scoring) against its final commit, paired. Scored after the round from archived entries. | handnet |
| L3 | Reads-blocked arm: one editor run with tensor reads blocked (forward passes and scoring only) against one with reads, same P0 and allotment. | Liu & Yang 2611.07847 |
| L4 | Spare-unit write: masked fit on the 16 lowest-mean-\|activation\| neurons of layers 12 to 15 against 16 top-‖Δ(n)‖ neurons, N = 16·3H. A way to write new rather than copy. | Oskin 2609.10210 |
| L5 | Attribution-chosen circuit: copy F's weights for the 200 neurons with the highest one-backward-pass attribution on `dev` answers (RelP), against 200 top-‖Δ(n)‖. A microscope use of a gradient: one pass, per item, then checked by copying. | Transluce |
| L6 | Per-layer probe for the third letter of fresh words, S against F (where character identity becomes readable). | Hiraoka & Inui 2506.10641 |
| L7 | Near-miss test of job lines: detection F1 on 24 generated contexts per neuron. | Marin-Llobet et al. 2605.01555 |

## Noted, not acted on

Nutter et al. (grafting fitted updates across checkpoints: our O read covers the question for now); Vigouroux & Sharkey
(rank-one subcomponents: our `lowrank` class is the equal-N comparison); Goel et al. and Goodfire shaping (nothing
applies); Wang et al. byte LMs (nothing applies).

## Two decisions for the user

D1. MaceTenth's README reports weight writing by model: Breakout 500 (Fable), 55 (Opus), 10 (Sonnet); which-game reading
4 of 4 for Fable, Opus and Sonnet, 1 of 4 for Haiku. If the editor model matters that much, the choice of Opus 5.5 as
the editor is the single largest lever in the plan. Option: two of the twelve editor runs on Fable 5.1 through the API,
inside the $225, paired against two Opus runs with the same P0 and allotment. The model id for that is not typed from
memory; it is taken from the API's model list at launch time.

D2. The editor's execution substrate (asked earlier): API agent with a kernel on the instance (recommended), or a Claude
Code subagent driving the instance.

## Corrections to LIT_surgery.md (from the pass, §5)

- §4 "no published work uses clean neurons as units of transfer" is contradicted within one lineage by Sun et al.
  2604.13694 and Nief et al. 2506.20746; neither joins two independent models and neither uses the clean-neuron framing.
- §8.5 "one positive claim exists" is superseded on the count; still none installs a skill.
- I12 "graft late" is now contested: Sun et al. find shallow weight-ranked neurons both break and restore, Oskin's
  placement curve agrees with late writes, Bandarkar puts a math skill mid-depth. Our layer map decides for this pair.
