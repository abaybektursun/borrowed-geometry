# The gradient sink: what we know (plain-English version, 2026-08-26)

> ⚠ **SUPERSEDED IN PART — read `studies/lineage/STATE_2026-09-04.md` first.** Four audits on
> 2026-09-04 found: the band is DEFINED as least-displacement (so "untouched" is circular); the
> 23.8×/44.4× load-bearing headline INVERTS under an energy-matched null (+49.14 vs +260.1,
> `INVERSION-HOLDS` 98/98 windows); z≈−3428 measures the null's 0.2% variance, not a 10³ effect
> (honest ratio ≈5×); 63% of the Adam suppression is the update rule; and the object itself is
> published (arXiv 2605.16600) while the name "gradient sink" is taken (arXiv 2603.17771).

Tags: [file] = read from the original result file. [full-text] = someone in our program read the external paper's full text. [abstract] = only the abstract was read. [snippet] = search result only, unverified.

## 1. The name

We call it the "gradient sink" internally. Older internal names: invariant core, core32, consensus-avoided subspace, U_unt, H_repelled, "the band".

Chen, Lin and Yao (arXiv 2603.17771, March 2026) already use "gradient sink" in print for something else: gradient that piles up at the attention-sink token positions (the first token) because of causal masking. Ours is a set of directions in a weight matrix's input, defined over a family of fine-tunes, with no reference to token position. We cannot use the name in public.

arXiv 2605.16600 ("Where Pretraining writes and Alignment reads") saw our object before us but did not name it. They describe it as "anti-alignment with the highest-variance activation directions relative to their eigenvalue mass" and give no cause; the words Adam, optimizer, SGD and second moment do not appear. [full-text]

The field has no name for our object. The nearest named things — "massive activations", "outlier dimensions", "attention sinks" — are about a few spike coordinates in the activations, not a 32-direction band.

## 2. What it is, and how sure we are it exists

Take one base model and 24 fine-tunes of it. For each weight matrix, take each fine-tune's weight change, normalize it, and sum the squared changes on the input side (a "consensus Gram" matrix). Its smallest eigen-directions are the input directions no fine-tune moved. We use width 32 out of 2048. [file]

Control: keep each weight change's singular values, randomly rotate its right basis, recompute. The band is below that control on all 79 matrices measured (q, k, v, o, gate) at widths 8, 32 and 128; combined z ≈ −3428. [file: invariant_core; the old "75/75, z −412" in the index was one matrix, mid-run]

It also exists in five other Adam-trained model families (gemma-2b, Qwen2.5-3B, Llama-3.2-3B, Mistral-7B, gemma-7b), with rotation controls at zero. [file: DARWIN W0]

It exists at every projection type. The MLP cores are strongest (z −919 gate, −842 up; q ≈ −400). We had predicted no MLP core; that was wrong. [file: ENDOW]

It is only partly reproducible. Split the 24 fine-tunes into two disjoint halves of 12: their width-32 bands agree at Jaccard 0.31 (each half vs the full core: 0.53 / 0.57). Width is a free choice, not a natural boundary (λ32/λ31 = 1.007). A stable core of width about 8 exists. [file: GB-A2, HUMBOLDT H4, MN-12]

The construction needs enough fine-tunes. With fewer than d/rank of them the Gram matrix has an exact null space and "bottom-k" is arbitrary. The 5-fine-tune core's k_proj half was such an artifact. [file: ERLANGEN]

## 3. Where it is

At the input of q_proj; k_proj in the same layer shares it (114× chance at width 8). Different layers do not share it. [file: TRIV]

Layer 9 of gemma-2b is the peak: position decoding, band energy, and one direction avoided 4.4× more than the rest. [file: HUMBOLDT H4]

The energy-concentration statistic is stable from 7B to 72B; a proposed depth-fraction law failed at 72B. [file: SHACKLETON]

## 4. What it is not

Each item names the control.

- Not dead directions: mid/low singular band (σ-ratio 0.65 to 0.91). [TRIV]
- Not the weight null space: overlap 2.4–2.8× chance; the null space has gain ≈ 0 and deletion cost ≈ 0; the band has neither. [AM]
- Not the top-energy coordinates in behavior: deleting those costs +10838 perplexity (primary object) or +103 (14B); deleting the band costs 0.15 / 0.024 nats. But they overlap: the band's mass on the top-32 energy coordinates is 48× chance. [GB-1, AM overlap]
- Not the BOS / attention sink: the definition has no token position, and forcing an attention sink onto any token causes 107% of the damage. But 15 of the band's top-32 coordinates are position-0 energy coordinates (30× chance). Shared coordinates, not shared position-energy. [SINK-ORDER, GB-5]
- Not stiffness or curvature: a structured top-k control is 18–59% stiffer and ~16% richer in gradient, and moves ~31× more. The band is only weakly stiff. [ERLANGEN, SPECTER]
- Not gradient starvation: gradient share 16.25× a random subspace on q_proj. [ERLANGEN]
- Not where forgetting happens: fine-tunes write ~0 of their change there. [FORGETTING-LOCUS]
- Not the robot policy's read subspace: S_action is orthogonal to it. [INHERIT, CTRLIFACE]
- Not the consensus write (the top of the same Gram), which carries transferable skill and is amplified downstream. [COMWRITE, CONFLUX]
- Not mean cancellation, take-and-revert, or q·k cancellation. [PRAGNANZ, TENANT]
- Not Adam's ε floor: no coordinate is below ε. [MERCATOR M-A3]

## 5. What it contains

- Energy: 24% of q_proj's input squared norm in 32 of 2048 directions on the primary object (a random subspace holds 1.6%; the 32 highest-energy coordinates hold 56%); ~9% on the 14B object. [GB-1 shares, AM]
- It sits on a few native coordinates: leverage 0.89 vs 0.03 for random. [HUMBOLDT]
- Its energy at the first token is 6–9× the rest, growing with depth, reversed at layer 0, highest in π0 (0.70). At layer 9 of gemma-2b the band holds ~50% of the first token's energy and 7–9% of other tokens' energy (about 5× random). Measured at the q_proj input, so the later-found o_proj defect does not affect it. The first token is only 0.13% of total energy, so the sink alone does not explain the 24%. [HUMBOLDT H3, GB-5]
- Position / addressing, diagnostic only: deleting the band dropped a position decoder from 0.93 to 0.10 while an energy-matched control left it at 0.80. That number came from the registry and was never re-derived. The follow-up routing test reversed sign under the energy-matched control (+0.063 vs random, −0.462 vs matched). The paper makes no positional claim. The behavioral test (copying/induction accuracy) was planned and never run. [conserved-core; paper App F row F2; E12]
- Probe content: a frozen token probe read through the band reaches R² 0.089, vs 0.201 through the most-written directions and 0.080 through random. [MN-3]
- Anything beyond energy: undecided. Six activation-side tests found structured controls (top-energy, top-σ, anti-band) match or beat the band. A small residual appeared twice at width 8 (+0.31; MN-13's sign flip). Three possibilities remain: content everywhere, content only in the founding lineage, or nothing. [MERCATOR, CO-A1r, MN-13; open item 27]

## 6. Why it exists

### 6.1 The measurement

Gradient enters the band at 16.25× a random subspace; the weights move there at 0.201×. Same run, 18 q_proj matrices, 50 LoRA runs; reproduced in fp32 full fine-tuning (16.1–16.5× in, 0.19–0.20× out). [ERLANGEN, TENANT]

Two cautions. The 16× is against a random control; a control matched on coordinate leverage captures more gradient than the band (0.40 vs 0.26), so the result is the gap between gradient and motion, not the 16×. The earlier "9× in / 0.31× out" is a retired average that included 18 artifact matrices. [TENANT R2, ERLANGEN]

### 6.2 Six explanations ruled out

No gradient reaches it (ruled out by the 16×). Stiffness (the top-k control). Batch mean cancellation (ratio ≈ random). Take-and-revert (lag-1 autocorrelation 0.902, same as random). q·k product cancellation (at the no-interaction point). Adam's ε floor (no coordinate below ε). [ERLANGEN, PRAGNANZ, TENANT, MERCATOR]

### 6.3 Three interventions showing Adam is the cause

1. Replace AdamW with convergence-gated SGD+momentum from the same snapshot and data: displacement rises from 0.19/0.20 to 16.3/22.3, the gradient ratio. Only the update rule changed. [TENANT R3]
2. Replace Adam's per-coordinate divisor √v̂ with one number per matrix: motion into the band rises 27.7× (0.223 → 6.184); random controls stay at 0.94–1.05×; every other subspace stays at 0.83–2.18×. [MERCATOR M-A3]
3. Rotate the residual stream with a Hadamard rotation that leaves the model's outputs bit-identical: gradient share unchanged (0.077 → 0.079), band motion share up 13× (0.014 → 0.18). The 47× gap between band and complement disappears. [MERCATOR M-Q]

Also: from one snapshot, SGD's update stays inside the activation span (0.22 outside) while Adam's leaves it (0.64 outside; a shuffle control gives 0.868 vs the analytic 0.866). [MN-7]

The objection "the rotated model is just worse" was tested on the learning-rate axis and does not hold. The recorded verdict is double: clean on the repaired band, coverage-impossible on the frozen one. [CO-A2]

### 6.4 The Adam math

A layer computes y = W·x. The gradient of the loss with respect to weight W_ij is g_ij = δ_i · x_j, where δ_i is how much the loss wants output i to change and x_j is input coordinate j. So the gradient on column j is proportional to the size of input j.

SGD: ΔW_ij = −η · δ_i · x_j. Columns with big inputs move a lot. SGD's update lies in the span of the inputs (MN-7: 78% inside).

Adam keeps, per weight, m_ij = recent average of g_ij and v_ij = recent average of g_ij², and updates ΔW_ij = −η · m_ij / √v_ij. Each weight's step is its gradient divided by its own typical gradient size. A weight whose gradient is always +10 steps by η; a weight whose gradient is always +0.1 also steps by η. Adam gives every weight about the same step, close to sign descent.

If δ_i and x_j vary roughly independently, v_ij ≈ E[δ_i²]·E[x_j²], so

    ΔW_ij ≈ −η · (δ_i / √E[δ_i²]) · (x_j / √E[x_j²]).

The input x_j is divided by its own typical size, so the extra push from a big input is cancelled and every column moves about the same. E[x_j²] is the activation energy of input j; it is set by the pretrained model and the data, not by the fine-tune. This is the M3 derivation. The predicted exponent (step ∝ 1/√E[x²], i.e. −½) has not been tested (open item C6).

Toy example: two input coordinates, sizes 1 and 10.

| | gradient, col 1 | gradient, col 2 | SGD step 1 | SGD step 2 | Adam step 1 | Adam step 2 |
|---|---|---|---|---|---|---|
| | δ·1 | δ·10 | η·δ·1 | η·δ·10 | ≈ η | ≈ η |

Column 2 has ~90% of the gradient and ~90% of SGD's motion, but 50% of Adam's motion.

Why motion falls below parity (0.2× random, not 1×): m_ij is the mean gradient and √v_ij its root-mean-square. If the gradient flips sign between steps, the mean is small and the step is η · mean / √(mean² + variance), well below η. The band's coordinates have the noisiest gradients in the matrix (variance/mean² 1.4× random, up to 3× in deep layers). In the toy example, if column 2's sign flips half the time, its step drops to about 0.3η and its motion share to about 23% while its gradient share stays 90%. Why these gradients are noisy is measured, not explained (CURIOSITY 4.4).

Adam divides per native coordinate, and the band sits on a few native coordinates (leverage 0.89). That is why the three interventions work: SGD removes the division and the x_j push returns; one divisor per matrix keeps the x_j proportionality; rotation spreads the energy over all coordinates so no single coordinate has a big x_j.

### 6.5 How it behaves over training

- Set early: freezing the second moment after 100 steps releases only ×1.45 more motion. v has a long memory (β₂ = 0.999, roughly 1000 steps) and the big activations are present from step one. [REFEREE R1]
- Independent of learning rate (33× range) and batch size (2–32): both scale numerator and denominator together. [AM-2, SHACKLETON V3]
- Scaling the gradient does not dose it: amplifying g amplifies √v̂; 7% delivered. [MERCATOR M-A2]
- After rotating it away it re-forms: the windowed tracker is at parity from ~3600 steps and 0.951 at 5000; the cumulative tracker still reads 1.32, so the verdict is "ambiguous, extend". [AM-5b]
- In OLMo-2-1B pretraining the band forms at ~81% of training; traffic into the sink precedes it 2.5×, but so does traffic into the top-energy coordinates, so this is not sink-specific. The "470×" first reported was a step-renumbering bug. [MERCATOR M-A4]
- Adam leaks: an adapter started inside a subspace ends 0.87–0.90 outside it (random 0.17); projected-gradient methods leak 51–58%. Theorem M5: gradient projection is exact under Adam only if the subspace is axis-aligned. [TENANT, DARWIN W1-M, board M5]

### 6.6 Why it survives large fine-tunes such as π0

π0 changed the task, the objective (flow matching), the modality, and rewrote the backbone at effective rank ~1181. It wrote into the band at 0.39× a matched-random write, and the band still clears the control on 36/36 matrices with π0 and π0.5 in the family. [TESSERA]

Reasons: Adam's per-weight step is capped near η no matter how long training runs, so the band's low per-step share persists. π0 kept the transformer, tokenizer, pre-norm structure, causal masking, first-token structure, and the starting weights, so the forward pass still puts big values on the same coordinates; a new objective changes δ_i, not x_j. The band moves at about 0.2–0.4× the rate of random directions, not zero; it lags for the whole fine-tune. And it re-forms after rotation, so it follows from the current statistics plus Adam, not from a leftover of pretraining.

Limits: the derivation assumes δ_i and x_j vary independently and v is roughly rank-one; the −½ exponent is untested. We have never built the band from a whole SGD-trained family (E9). If that gave a different band, the band as an object would be Adam's creation.

## 7. What it does

- Against a random subspace of the same dimension, deleting it looks very harmful: +49 perplexity vs +2 at width 128; 23× per token at width 32 (primary object); 6× on the 14B object. [FUNC, GB-1, AM]
- Against a random subspace that removes the same activation energy, the sign flips: deleting the band is 2.90× [2.74, 3.08] cheaper, in 98 of 98 windows, at both q and q+k; 2.44× under a spectrum-matched control. On the 14B object: 4.96× (the arm's planted control failed, so "void instrument"), 5.03× (exploratory), and 5.17× [4.38, 6.07] with fresh random draws (confirmed). [GB-1, AM-1/1b, GB-3]
- It is read: damage rises with dose (ρ 0.94) but stays below the matched twin at every rung. A random subspace also passes the monotonicity test (ρ 0.85), so the evidence is the level, not the trend. [AM-3, BALLAST]
- Reader gain (how strongly downstream matrices amplify a subspace, vs random): 0.72× on the primary object; 0.13× and 0.26× on the two census objects; the most-written directions get 1.9–3.8×; the null space ≈ 0. The old "0.13×" for the primary object was the neighbor object's number. [GB-2b, AM]
- Per coordinate, more energy means less read: ρ = −0.40, with no subspace and no control needed. [GB-5]
- Reader gain explains ~75% of the log deletion-cost gap. The held-out law (energy × gain predicts cost) is untested: the run hit a degenerate arm. [GB-2c, GB-4]
- Chen's RMSNorm-Jacobian explanation of low gain fails per coordinate (ρ −0.46, unstable sign). [GB-5]
- Forcing motion through it: damage grows as motion^1.42; which subspace is second-order; low doses give a small real training-task gain (+0.023) that any subspace gives. [REFEREE, MN-17]

Summary: Adam freezes what the pretrained model makes high-energy, and downstream weights read what is high-energy weakly. The subspace that looks most protected is the one the model uses least.

## 8. Where the energy comes from

The residual stream's energy is very uneven: 32 of 2048 coordinates hold 56%. Any selection correlated with energy holds a lot. The band is found where the energy is because high energy is why Adam leaves those coordinates alone.

Why a pretrained transformer concentrates energy on a few coordinates is the "massive activations / outlier dimensions" phenomenon. It was known before us; we measured it and did not explain it. Three published explanations:

(a) RMSNorm divides the input by its own size, so a coordinate can grow 100–1000× without changing what the next layer sees, if that layer's gain on it is small. [field: Dettmers 2022, Timkey 2021]

(b) Softmax attention must put weight somewhere every step. The model turns the first token into a sink: a fixed, huge vector every query can attend to. It has no bias term for this, so it builds one from a few coordinates with enormous values at the first token. [field: Xiao 2023, Sun 2024/2026, abstract; Chen 2026 for the gradient side, full-text] Our measurements: ~50% of the first token's energy is in the band at layer 9; at 70B+ the first-token spike is one coordinate holding 92–99.998% of that position's energy; concentration is stable 7B–72B. [HUMBOLDT H3, VESALIUS, SHACKLETON]

(c) Adam creates outlier coordinates during pretraining; less adaptivity or rotated gradients removes them. [field: 2410.17174, full-text]

A newer line calls the concentration structural (variance discrepancy, super neurons, dimension disparity) and robust (it re-forms inside a protected residual channel). [abstract: li2026structural, Vemula 2606.20743]

Why the model reads these coordinates weakly: if downstream weights amplified a huge, nearly constant signal it would dominate everything, so the network learns small gains there (section 7). Deleting the band removes energy the readers mostly ignore; deleting a random subspace of the same energy removes energy they use. The spike coordinates themselves are different: deleting the top-32 energy coordinates costs +10838 perplexity because the sink machinery needs them.

The loop: pretraining under Adam with norm layers and softmax attention builds a few huge coordinates (field); the model learns to read them weakly (ours); fine-tuning under Adam avoids the same coordinates because their inputs are biggest and their gradients noisiest (ours). One set of coordinates, three descriptions.

## 9. Where it comes from (lineage)

- It is in the base model before any fine-tune: deleting it in gemma-2b costs +4.51 perplexity vs +0.09 for a matched-random subspace (52.6×). That control is a random-subspace control, not our energy-matched one. [CORE-PROVENANCE]
- It survives the robot conversions (section 6.6). [TESSERA]
- "Inherited beyond activation traffic" is not established: the two lineage hops that support it are correlated (r 0.86); the one independent hop is negative (−0.135); the fourth hop, which would remove the circularity, was specified and never run. [MN-1]
- Three objects, not one: the 24-fine-tune core (O1), the gemma-2b census core (O2, 12 public fine-tunes), and the Qwen-14B census core (O3). O1–O2 overlap is 0.059, vs a 0.008 chance floor and a 0.31 same-object ceiling. The paper had treated them as one. [GB-A, GB-A2]
- The 5-fine-tune ERLANGEN core, where the 16×/0.2× pair was measured, is related to but measurably different from O1. [ERLANGEN]

## 10. Practical uses tried

Protecting it during fine-tuning, restricting writes to it, pruning by conservedness, merging with it, perturbing it, dropping sink-aligned data, sink-excluded compression: 0 successes in 28 cells. Rotating it away gives a training-loss advantage that is gone by step ~1200, costs ~1.10× perplexity, and gives no benchmark gain; the one benchmark with headroom was slightly worse, not significantly. An adapter confined to the band once beat an adapter outside it, then failed three audits (underpowered, leverage-borne, construction-confined). [DARWIN W1, MERCATOR, SHACKLETON V2, AM-2, AM-7, TENANT]

## 11. Open questions

1. Whether it carries anything beyond energy (item 27; the width-8 residual is the best lead).
2. Whether energy × reader gain predicts deletion cost on held-out subspaces.
3. Whether the address exponent is −½ (free to test; if yes, one forward pass replaces the 24-fine-tune construction).
4. Whether the band is Adam's creation as an object: rebuild it from an SGD-trained family; test a Muon-pretrained base. Neither done.
5. Whether it is a rotary-position (RoPE) frequency artifact (cheap weights-only check, never run).
6. Whether it is used for position-dependent behavior (never run).
7. Whether one mechanism produces all three objects (inferred, not measured).
8. Whether Chen's chain (attention sink → gradient concentration → RMSNorm brake) combines with ours. Hypothesis. SGD moving the band already rules out a purely forward-path cause.
9. Why the gradient on these coordinates is noisy.

## 12. Mistakes we made about it

"23× random" load-bearing (reversed by the matched control) · a wall with no gradient · stiffness · cancellation stories · "suppressed motion is inert" and "guardian" (both refuted by the dose ladder) · attention sink as the cause (it is a symptom) · forgetting locus · "no MLP core" · the write-avoidance ratio (a statistic that cannot fail; shipped anyway) · a 45,438× theory effect (actually 3×) · a "470×" ontogeny (2.5×) · 0.13× reader gain on the primary object (0.72×) · "the chain is one object" (three) · "re-forms at 0.951 by 3600 steps" (that value is at 5000) · "the band's argmax is the #1 energy coordinate" (no such field in the file) · "9×/0.31×" (retired).

## 13. Summary

Every Adam-trained transformer has a small input subspace that no fine-tune moves. It is frozen because Adam divides each weight's step by that weight's typical gradient size, and the pretrained model's activation statistics make these coordinates' gradients the largest and noisiest. The freezing is set in the first hundred steps, does not depend on learning rate or batch size, cannot be dosed by scaling the gradient, and returns after the band is rotated away. The same statistics make downstream layers read these coordinates weakly, so the standard importance test (delete it, compare with a random subspace of the same size) gets the sign wrong; a control matched on removed energy changes the verdict from "23× more important" to "3–5× cheaper to delete". We do not know whether it carries anything, we cannot yet predict deletion cost from weights alone, and no method built on it has beaten a baseline.
