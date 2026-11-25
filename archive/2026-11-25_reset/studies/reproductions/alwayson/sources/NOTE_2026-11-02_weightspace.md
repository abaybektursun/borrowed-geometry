# "Sparks of Weight-Space Programming" (Takehi, Teoh, Zhang, Khattab; MIT CSAIL; posted 2 Nov 2026) and this program

Read 2026-11-02. Sources: the post (saved as dl/page.html, text in page.txt) and its released logs,
github.com/RikiyaT/lm_understand-logs (repository created 2026-10-29). Files read from the logs: exp8_math/README.md,
code/apply_edit.py, runs/p50c/final_answer.md, runs/p50c/work_notes/final_report.md,
runs/p50c/work_notes/frozen_weights_manifest.json, runs/p50c/tool_calls.jsonl (line 62: the neuron selection),
gemma_followup/README.md, base_model/Qwen3.5-0.8B-text/config.json; the Qwen3.5-0.8B model card on Hugging Face.

## 1. What the post shows (checked at the page and the logs)

- Experiments 1-2: an LLM (the post names it GPT-6 Astra) is given 17,253 or 23,824 weights as text and names the
  game the network plays (4 of 4) or the shape the diffusion model draws (3 of 3). No forward passes.
- Experiment 3: three character-level transformers of 7.16M weights; the LLM sees only the four middle blocks, no
  input or output layer. It names the training text 3 of 3 and names the copying heads exactly, by multiplying
  weight matrices (the method of Elhage et al. 2021).
- Experiment 7: Gemma 3 270M, two fine-tunes of each of three pairs (honest and sycophantic), embeddings and output
  layer frozen. From weights alone the LLM could not tell which was which in all four attempts. Given only the
  attention patterns on texts it wrote itself, it picked the sycophant in 3 of 3 pairs.
- Experiment 8: Qwen3.5-0.8B (24 layers, hidden size 1,024, MLP width 3,584; the model card says the layout is
  6 x (3 Gated DeltaNet blocks + 1 gated-attention block), each block with an FFN). The editor had a Python kernel
  over the weights and 50 forward passes. It found a direction u at the residual output of layers 15 and 19 from
  four matched productive/repetitive contexts and set W_down <- W_down - 6 u (u^T W_down) on 64 columns per layer:
  131,072 weights, 0.016% of the model. MATH-500 7.9 -> 48.1, GSM8K 13.8 -> 67.1, IFEval 21.0 -> 62.3, answers cut
  at the 32,768-token limit 93.0% -> 33.1% (README table, from eval/*/merged.json). Norm-matched random orthogonal
  control: +1.56 points, SE 3.52 (final_report.md). Dose: strengths 1/2/4 lowered log-probability on repetitive
  continuations by 0.024/0.049/0.104 nats per token, productive continuations by about 0.002-0.009.
- How the 64 columns per layer were chosen (tool_calls.jsonl line 62): score(n) = (u . W_down[:, n]) x (mean
  activation of neuron n over the last 24 tokens of repetitive contexts minus the same over productive contexts),
  over all 3,584 neurons, on forward pass 4; the top 64 by argsort. These 64 carry about 91% (layer 15) and 98%
  (layer 19) of the repetitive-minus-productive writing contrast with 50% and 40% of the directional weight norm.
- Gemma 3 270M follow-up (a model that rarely loops): the best edit doubles neuron 920 of layer 17's MLP;
  MATH-500 6.8 -> 7.7 at most, which the editor itself called not established.

## 2. An observation the post does not make

In both edited layers, 19 of the 64 selected neurons have index <= 100. Uniform over 3,584 neurons would give 1.8.
Layer 19's top 12 by score: 11, 1, 161, 343, 171, 246, 5, 17, 119, 13, 127, 744. Layer 15's: 294, 371, 0, 46, 1130,
266, 63, 601, 1155, 1060, 516, 25. The selection scanned all 3,584 neurons, so this is a property of the model (or
of the activation dump the tool returned), not of the selection rule. Layers 15 and 19 are two of the six
gated-attention blocks (3, 7, 11, 15, 19, 23); the editor also found copying heads in those blocks (layer 15 head 7,
layer 19 head 5) and rejected editing them as less selective.

## 3. What it means for this program

(a) No overlap with our question. The post does not look at training checkpoints, neuron birth, parents or reuse.
    None of our results appears in it. Nothing in flight needs stopping on its account: SPEC4 measures lineage
    ratios and the exclusion of always-on neurons at birth, and the post has no measurement that bears on either.
(b) Reading weights with an LLM does not replace activation-based labelling at 7B. The post's own behavioural test
    at 270M failed on weights alone (Experiment 7). Its reading successes are on networks of 17k to 7M weights and
    rest on products of weight matrices, which we compute directly.
(c) The one direct contact: the Qwen edit acts on the object we measure, the MLP output columns, and on a
    population of 64 neurons per layer, not on single neurons. The single-neuron edit on Gemma moved nothing. That
    points the same way as NEURONOFF (single-neuron ablation moved loss by 0.003-0.009 nats; its Arm A was cancelled
    because the positive control failed) and does not confirm it.
(d) One hypothesis worth a cheap test. H: the 128 repetition-writing neurons of Qwen3.5-0.8B are high-background
    neurons, the top 1% of mean |activation| on ordinary text, the same kind of population that carries 62-67% of
    the cross-job attribution in Olmo-3. Refuting observation: fewer than 32 of the 128 fall in the top 1% of mean
    |activation| over about 1M tokens of ordinary text (uniform chance would put 1.3 of 128 there). A second,
    weight-only check: Spearman correlation of down_proj column norm with neuron index in layers 15 and 19; a strong
    negative value would mean low index = large neuron, which would make section 2 the same fact as H. Cost: one
    forward of a 0.8B model over about 1M tokens, well under one GPU-hour on the cheapest vast.ai card; the weights
    are public (Qwen/Qwen3.5-0.8B, revision 2fc06364715b967f1860aea9cf38778875588b17). Decision: if H holds, the
    always-on 1% is a candidate target list for behaviour edits found without an LLM editor, and the REUSE
    always-on finding gains a practical use; if H fails, the always-on set and the loop-writing set are different
    populations and the REUSE write-up says so.
(e) Record-keeping worth copying: the edit manifest (sha256 of base and edited tensors, changed-column counts), the
    norm-matched random control, and the paired held-out confirmation with rescues and losses counted (579 and 5
    over 1,152 practice problems). REUSE and NEURONRW already record most of this.

## 4. Numbers in the post not checked here

Experiments 4, 5, 6 (car, MinAtar, Go) were read from the page only; their logs were not opened. The post's
benchmark figure for GPQA Diamond shows an interim 24.5 for the unedited model; the README says the finished value
is 22.7.
