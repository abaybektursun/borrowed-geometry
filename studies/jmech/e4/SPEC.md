# JMECH-E4 — the last-position computation: blocks, neurons, gate and up factors; MLP gain on J-lens vectors

Frozen 2026-11-12, before any GPU run. Not edited afterwards: a rule found wrong is applied anyway and reported as a
dated exploratory deviation. Code: `run_e4.py` (GPU), `analyze.py` (numpy, writes `metrics.json`).
Literature: [`../../next/22_JLENS_MECHANISM_LITERATURE.md`](../../next/22_JLENS_MECHANISM_LITERATURE.md) §5 (gated MLPs:
no count across neurons of which factor reads what; Liu et al. 2502.17355 find relation effects in gate_proj, not
up_proj, by ablation; Goodfire's one reader neuron), §6 (centered vectors as the control for a shared direction), §8 item 4.

## Already-done audit (cells this touches)

- JMECH-1 run2, `../results/run2/metrics.json` key `exploratory_2026-11-12.text.D1`: replacing the country in the D1
  prompt moves the asked attribute by 16.83 logits (540 terms) and the other attributes by 8.88 (1270 terms). Same
  model, prompts, countries and term rule as here. This run must reproduce 16.83 (G_repro).
- N22, `../../next/n22/banks/l1-01/n22/t15/n25.json`: an MLP gain statistic on Olmo-3 at the stage-1 checkpoint T_15 with
  this repo's own lens (not the Neuronpedia lens, not the final checkpoint), 256 lens vectors against 256 isotropic
  directions, no rotated or centered control. Lens A: median ratio 0.86–2.06 at source indices 0–28, 6.0 at index 29.
- No prior last-position block, neuron or factor patching on these prompts in this repo.

## Architecture fact that changes the design text

Olmo-3 blocks have **no norm before attention or MLP**. The MLP input x is the raw residual after the block's attention
is added; the MLP output `down_proj(silu(gate_proj(x)) * up_proj(x))` goes through `post_feedforward_layernorm`
(RMSNorm with weight) before it is added to the residual; the attention output likewise goes through
`post_attention_layernorm` (verified in transformers 5.22.2 `modeling_olmo3.py`). Consequences:
- Patching a component's output before its post-norm at one position is the same as patching the normed vector it
  writes (the norm acts on that position only).
- Part 4: norm_{ℓ+1} is the identity, so the MLP sees a·v directly. ‖MLP‖ is the norm of `down_proj(...)` before
  `post_feedforward_layernorm`; after that norm the written vector's size does not depend on ‖y‖, so a large raw gain
  does not mean a large write to the residual.
- Part 2 attribution passes through `post_feedforward_layernorm` and the final norm, both frozen at the recipient's scale.

## Items

- Model `allenai/Olmo-3-1025-7B` @ `a81bae42`, fp32, `torch.set_float32_matmul_precision("highest")`. Lens
  `neuronpedia/jacobian-lens` @ `d2527c3c`, the JMECH-1 file. BOS 100257 prepended.
- Countries: JMECH-1 run2's 14 (France, Germany, Italy, China, Japan, Brazil, Spain, India, Russia, Egypt, Canada,
  Turkey, Sweden, Greece). Relations capital, language, continent, currency. D1 prompts (`Fact about {c}: the capital
  city of this country is`, …). Cell (c, r) valid if the clean top-1 token is a ≥2-character prefix of an accepted
  answer (JMECH-1 rule and FACTS); the answer token of a cell is that top-1 token.
- Recipient (s, A). Entity donor (t, A), t ≠ s. Relation donor (s, A′), A′ ≠ A. Patches at the last position only,
  donor's last position into recipient's last position. z = last-position logits.
- **m_ent**(s,t,A; B) = Δ[z(ans(t,B)) − z(ans(s,B))], patched minus clean recipient. In-context B = A; off-context B ≠ A.
  A term counts if (s,A), (t,A), (s,B), (t,B) are valid and ans(s,B) ≠ ans(t,B) (JMECH-1 text term set).
- **m_rel**(s,A,A′) = Δ[z(ans(s,A′)) − z(ans(s,A))]. Counts if (s,A), (s,A′) valid and the two answers differ.
- Reference (100%): the same difference with the clean donor's logits in place of the patched ones. Fraction = mean
  effect ÷ mean reference over the same terms (ratio of means). Absolute logits are always reported beside it.
- Discovery / held-out split: the 91 unordered country pairs, `numpy.random.default_rng(20261112).permutation(91)`,
  first 45 discovery, last 46 held-out; both orders of a pair go to the same half.

## Part 1 — block profile

For every block L in 0..31 and component ∈ {attention output (o_proj), MLP output (down_proj)}: replace the recipient's
last-position output with the donor's, for every entity and relation donor. Report per block and component: m_ent
in-context, m_ent off-context, m_rel, each as mean logits and as fraction of its reference.

## Part 2 — neurons, in the 4 blocks with the largest MLP entity effect

- Blocks: the 4 with the largest mean in-context m_ent of the MLP-output patch on **discovery** terms (signed mean).
- Attribution of neuron i on a discovery in-context term: (a_i(donor) − a_i(recipient)) × (d_i · v), a = input of
  down_proj at the last position, d_i its column, v = (W_U[ans(t,A)] − W_U[ans(s,A)]) ⊙ w_final / rms_final(h_rec)
  ⊙ w_ff / rms_ff(y_rec), with h_rec the recipient's last-position input to the final norm and y_rec the recipient's
  down_proj output in block L. Rank by the signed mean over discovery terms, largest first.
- Patch the top-k neurons' a values from the donor, k ∈ {1, 4, 16, 64, 256, 1024}, on held-out in-context terms.
  F(k) = mean m_ent(top-k) ÷ mean m_ent(whole MLP-output patch, Part 1) on the same terms. Floor: 20 random neuron
  sets per k from the same block (set of size k = first k of a seeded random permutation; nested across k); report
  their mean F and 97.5th percentile. 95% interval of F(k) by bootstrap over held-out unordered pairs (2,000).

## Part 3 — factor test (registered hypothesis H_gv)

- Top 256 neurons per block from Part 2. Patch ONLY `gate_proj(x)` (gate-only) or ONLY `up_proj(x)` (up-only) at those
  neurons from the donor, the other factor at the recipient's value; and both (= Part 2 k=256). Items: held-out
  in-context entity terms; all counting relation terms.
- 2×2 per block and pooled: {gate-only, up-only} × {entity, relation}, each as a fraction of both-factor from that donor.
- gate-share(donor) = e_gate ÷ (e_gate + e_up), pooled = Σ_blocks e_gate ÷ Σ_blocks (e_gate + e_up), e = mean effect
  over items. **S = gate-share(relation) − gate-share(entity).** Bootstrap 2,000: entity terms resampled by held-out
  unordered pair, relation terms resampled by country (all of a country's (A, A′) terms together), independently,
  same resample for all 4 blocks.
- **H_gv: the two factors carry different information.** Refuting observation: interval of S inside [−0.1, +0.1].
- Labels from the 95% interval of S: lower end > +0.2 → **GATE=RELATION**; upper end < −0.2 → **GATE=ENTITY**; inside
  [−0.1, +0.1] → **NO SPLIT**; otherwise **UNCLEAR**.
- **DOES NOT COUNT** (overrides the label) if any of: a gate below fails (G_valid, G_repro, G_self for act/gate/up/both,
  G_factor in any of the 4 blocks); for either donor, the pooled both-factor effect (mean over blocks) is < 0.5 logits
  or not above every random-256 draw's pooled both-factor effect; for either donor, the 95% interval of the pooled
  denominator Σ_blocks (e_gate + e_up) contains 0.
- Controls reported: nonadditivity gap e_gate + e_up − e_both (logits and ÷ e_both); the same 2×2 for 10 random sets
  of 256 neurons (first 256 of permutations 0–9 of Part 2) as the floor.

## Part 4 — MLP gain (weights + lens only; hypothesis H_gain)

- Source layer ℓ ∈ 0..29 (output of block ℓ). gain(v) = ‖MLP_{ℓ+1}(a_ℓ v)‖ ÷ median over 2,000 random unit directions
  of the same; MLP output before `post_feedforward_layernorm`. a_ℓ = mean ‖residual‖ at the output of block ℓ over all
  non-BOS positions of the 56 D1 prompts (14 countries × 4 relations).
- Populations, 2,000 unit vectors each, one token sample (seed 20261112, uniform without replacement over the
  tokenizer's ids) for all layers: **J** = normalize(W_U[tok] J_ℓ); **centered** = normalize(u − mean u) over the J set;
  **logit** = normalize(W_U[tok]); **rotated** = Q u with one fixed Haar-random orthogonal Q (seeded QR); **down** =
  normalized columns of block ℓ's down_proj (2,000 seeded columns). Controls: **random2**, a second set of 2,000 random
  directions (null against null); **optimized**, 20 directions found by gradient ascent on ‖MLP_{ℓ+1}(a_ℓ v)‖ on the
  sphere (positive control: shows the instrument registers a large gain).
- Median gain per layer per population. ratio_raw(ℓ) = median gain J ÷ median gain rotated; ratio_cent(ℓ) = median
  gain centered ÷ median gain rotated.
- **H_gain: J-lens vectors are amplified by the next MLP.** Refuting observation: no 5 consecutive source layers in
  10–29 with ratio_raw ≥ 3.
- Labels: **AMPLIFIED** if ≥ 5 consecutive layers in 10–29 each have ratio_raw ≥ 3 and (ratio_cent − 1) ≥ 0.5
  (ratio_raw − 1); **AMPLIFIED-BUT-SHARED-DIRECTION** if ≥ 5 consecutive layers have ratio_raw ≥ 3 but no 5 consecutive
  layers pass both; **NOT AMPLIFIED** otherwise. **DOES NOT COUNT** if the optimized directions' median gain is < 3 at
  any source layer in 10–29 (the threshold has no room to fire there) or random2's median gain is outside [0.9, 1.1]
  at any layer 0–29.
- Per neuron, at ℓ* = argmax over 0..29 of J's median gain: c_i = a_i (d_i · y) / ‖y‖² (sums to 1 over neurons); the
  share carried by the top 1% of neurons by c_i (110 of 11,008); median over the J and the rotated populations.

## Gates

| Gate | Passes if | Deliberately wrong input that must fail it in the dry run |
|---|---|---|
| G_self | donor = recipient (all 56 prompts) changes no answer-token logit by more than 1e-3, for every patch type: attention and MLP output (every block), neuron a (top 1024), gate-only, up-only, both (top 256 and all neurons), whole | donor = the next country's prompt, same relation |
| G_whole | patching every block's attention and MLP output and the token embedding at the last position reproduces the donor's answer-token logits to 1e-2 (every entity, relation and self row) | the same with block 0's MLP output left unpatched |
| G_factor | per selected block, both gate and up pre-activations of all neurons patched equals the MLP-output patch: ‖Δz_factor − Δz_mlp‖ ÷ ‖Δz_mlp‖ ≤ 1e-3 over the Part 3 items' answer-token logits (Δz = patched − clean) | gate-only on all neurons in place of both |
| G_valid | ≥ 6 countries valid on all four relations (D1, JMECH-1 prefix rule) | the rule applied to the dry run's random model |
| G_repro | mean in-context entity reference on the JMECH-1 term set within 1% of 16.8332 logits | the dry run's random model; s and t exchanged in the reference |

Every verdict reads its gates: Part 1 and Part 2 tables are stamped DOES NOT COUNT if G_valid, G_repro, G_whole or
their own G_self fail. Internal checks reported, not gates: Σ_i attribution = the frozen-norm direct effect of the
whole down_proj difference (≤ 1e-4 relative; failing input: the activation difference shuffled across neurons); Part 3
both-factor top-256 equals Part 2 top-256 (max |Δ|); Σ_i c_i = 1 in Part 4.

## Samples banked

Clean top-5 for every prompt; patched top-5 with probabilities for every patched row. Reported: one MLP-patch entity
row in the block with the largest held-out MLP entity effect whose patched top-1 is the donor's answer, and one whose
patched top-1 is not (the first of each in row order).

## Not established by this run

One model, one lens, one prompt family, 14 countries. Direct attribution ignores paths through later blocks. The
relation donor's last token differs from the recipient's for some relation pairs ("is" / "of" / "the"). Compute
estimate: ≈ 250,000 forwards of ≤ 14 tokens plus the weights-only Part 4: ≈ 0.5–0.8 GPU-h on one 48 GB GPU.

---

# 2026-11-12 redirect — what components a J-lens vector is made of

Written 2026-11-13T02:32Z, after the original run was stopped and before any new GPU work. Parts 1–3 above are cut:
their partial output (G_whole and the complete Part 1; Part 2 stopped at 50,022 of 139,328 rows; Parts 3 and 4 not
run) is banked untouched in `results/run1/` and not analysed further. Part 4 stays as written above. The parts below
are new. Code: `run_jvp.py` (GPU), `analyze_jvp.py` (numpy). Same rules: fail loud, fp32, labels only.

## Object and exact decomposition

v_w at layer ℓ = row w of W_U J_ℓ (Neuronpedia lens, run.py convention); u_w = row w of W_U; z = output of block 31
before the final norm. For a direction x at layer ℓ (output of block ℓ), injected as a forward-mode tangent at every
source position t ∈ S = {16, …, 127} of a 128-token prompt at once, the scalar is
s(x) = (1/|S|) Σ_{t∈S} Σ_{t'≥t} u_w · J_p(t'←t) x = (1/|S|) u_w · Σ_{t'} δz(t') (linearity; causality gives t' ≥ t).
Olmo-3 normalizes every attention and MLP output (`post_attention_layernorm`, `post_feedforward_layernorm`) before it
enters the residual, so the exact split pulls u_w back through each norm's Jacobian at each position:
g(t') = (w ⊙ u_w)/r − y ((w ⊙ u_w)·y)/(d r³), r = rms(y) with eps, y the norm's input there. Then
- direct term = u_w · x;
- neuron n of block b: (1/|S|) Σ_{t'} δa_n(t') (g_ff,b(t') · d_n), a = input of down_proj;
- head h of block b: (1/|S|) Σ_{t'} g_attn,b(t') · W_O[:, h] δc_h(t'), c = input of o_proj;
- s(x) = direct + Σ heads + Σ neurons exactly. The redirect text's (u_w · d_n) Σ δa_n omits the norm Jacobian and is
  not exact on Olmo-3; it is the registered failing input of G_sum.
Attention is run in the eager implementation (matmul + softmax) so that forward-mode AD has formulas everywhere.

## Part 5 — forward-mode decomposition

- Layers ℓ ∈ {10, 18, 14, 6, 22} (run in that order; cut to {10, 18} and 24 tokens if the first layer projects the
  whole of Part 5 past 60 GPU-minutes, and say so). Prompts: 24 chunks of 127 consecutive tokens of WikiText-103-raw
  test (`Salesforce/wikitext`, the parquet file), BOS prepended (128 tokens).
- Tokens W (40): the 14 JMECH-1 countries (leading-space tokens); 13 nouns from a fixed list with token ids in the
  countries' id range (BPE merge rank as frequency proxy: paper, camera, letter, summer, hospital, kitchen, animal,
  river, horse, mountain, ocean, village, bridge; leading space); 13 function tokens (` the`, ` of`, ` and`, ` to`,
  ` in`, ` a`, ` is`, ` that`, ` for`, `,`, `.`, ` with`, ` as`).
- Directions x, all unit: (i) lens v̂_w; (ii) rotated Q v̂_w, Q one fixed Haar rotation (seed 20261112, as Part 4);
  (iii) random (seeded, one per token and layer); (iv) logit û_w. The readout is u_w for every direction.
- Banked: per (layer, token, direction) the prompt-mean of every neuron term (blocks ℓ+1..31) and head term; per
  prompt the four totals. Diagnostic for G_lens (not a gate): at ℓ = 10, prompts 0–1, single source positions
  t ∈ {32, 64, 96, 120}, lens direction: the same-position share u_w·δz(t) ÷ u_w·Σ_{t'≥t} δz(t').
- Reported per (layer, token class) and per direction: shares of s carried by direct / heads / neurons (signed);
  numbers of neurons and of heads for 50% and 90% of the non-direct absolute total (Σ|neuron| + Σ|head|, sorted by
  absolute term) and the same within neurons only; per-block profile; top-100-neuron and top-32-head overlaps
  between tokens, within and across class, lens against rotated.
- Labels (layers 10, 14, 18; per layer the median over the 40 tokens of f50 = (neurons needed for 50% of Σ|neuron
  terms|) ÷ (number of later-block neurons, (31−ℓ)·11,008)): **CONCENTRATED** if f50 ≤ 1% at all three layers;
  **DIFFUSE** if f50 > 10% at all three; else **INTERMEDIATE**. Overlap ratio = mean over token pairs of
  |top100 ∩ top100| (lens) ÷ the same under the rotated direction, pooled over layers 10–18, 95% interval by
  bootstrap over token pairs (2,000): **SHARED** if the lower end ≥ 3; **TOKEN-SPECIFIC** if the upper end < 1.5;
  else **PARTIAL**. **LENS-SPECIFIC** if at each of layers 10, 14, 18 both the paired differences lens − rotated of
  f50 and of s(x) have 95% bootstrap intervals over tokens that exclude 0; else **NOT SPECIFIC**.

## Part 6 — weights-only scores (computed and written to `part6_scores.npz` before Part 5 runs)

score_gate(n) = |u_w · d_n| · |g_n · x|, score_up(n) = |u_w · d_n| · |up_n · x|, x = v̂_w (and Q v̂_w as control), no
norm scale, for blocks ℓ + {1, 2, 3, 4, 6, 8}. Against |Part 5 lens-direction term| in the same block: Spearman and
top-1% overlap (110 of 11,008). **WEIGHTS-NAME-NEURONS** if, for either score, the mean over the 40 tokens and the
layers of the one-hop (block ℓ+1) top-1% overlap is ≥ 0.3 and the 95% bootstrap interval (over tokens) of its paired
difference from the rotated-score overlap is above 0; else **NOT**.

## Part 7 — causal check (readout and answer kept separate)

D1 prompts, the countries valid on all four relations (JMECH-1 rule; 8 expected). For country s, the top-k neurons
by |Part 5 lens-direction term| at ℓ = 10 over blocks 11–31, k ∈ {100, 1,000, 3,500}, zero-ablated (down_proj input
set to 0 at every position); against 20 random sets with the same count per block. Measured separately: (a) at
layer 22, entity position, lens logit and rank of the country token (run.py readout `W_U norm(J_22 h)`); (b) answer
margin = logit(clean answer) − largest other logit, last position; (c) the JMECH-1 layer-10 single-position swap s→t
(α = 1) under the same ablation: in-context m = Δ[z(ans(t,A)) − z(ans(s,A))], swap-and-ablate minus ablate. Each
reported against the unablated value and the random floor (mean, 2.5th and 97.5th percentiles over draws). No label.
Two banked samples (k = 3,500): prompt, clean top-5, ablated top-5.

## Part 8 — direct-effect decomposition of the real swap

Same swaps, no ablation, last position: per neuron (blocks 11–31) (a_swap − a_clean) × (v_b · d_n), per head
(c_swap − c_clean) × (v_attn,b · W_O[:, h]), with v_b = (u_ans(t,A) − u_ans(s,A)) ⊙ w_final / r_final ⊙ w_b / r_b,
both norms frozen at the clean run's scale. Identity reported: Σ_n per block = v_b · Δy_b; and Σ of all terms against
the frozen-norm readout of Δz and against the actual change of the logit difference. Reported: counts for 50% / 90%
of Σ|neuron terms|; overlap of its top-100 neurons with Part 5's top-100 (ℓ = 10, lens direction) for s and for t,
against the overlap with Part 5's rotated-direction top-100. No label.

## Gates (redirect)

| Gate | Passes if | Failing input shown in the dry run |
|---|---|---|
| G_sum | every JVP: \|s − (direct + Σ heads + Σ neurons)\| ≤ 1e-3 × (\|direct\| + Σ\|head terms\| + Σ\|neuron terms\|) | the norm-free neuron term (u_w · d_n) Σ δa_n |
| G_lens | per layer, mean over the 40 tokens of s(v̂_w) ÷ ‖v_w‖ in [0.8, 1.25] | the dry run's random lens; on the real run, s(Q v̂_w) ÷ ‖v_w‖ (rotated direction) |
| G_valid | ≥ 6 countries valid on all four D1 relations | the rule on the random model |
| G_part8 | Σ_n neuron terms = v_b · Δy_b per block to 1e-4 relative | neuron activations shuffled |

Part 5 and 6 labels require G_sum; the Part 5 labels are reported with G_lens beside them (if G_lens fails, the
decomposition still describes s(x) for this convention but is stamped "does not reproduce the lens"). Part 7 requires
G_valid.
