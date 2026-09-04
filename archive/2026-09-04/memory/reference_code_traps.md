---
name: reference-code-traps
description: "Verified model/library traps: PaliGemma (eager attn, trailing newline, suffix space, LM-scoped loader, logits path, embed rows), Gemma BOS, Gemma-4 slicing, adapter α/r, MMLU scorer, LIBERO/lerobot, OGBench, weight-space nulls"
metadata: 
  node_type: memory
  type: reference
  originSessionId: 0079045b-510c-4887-89b9-5732d3607105
  modified: 2026-08-18T19:57:54.798Z
---

(Merged 2026-08-18 from thirteen memories. Each trap is verified; each once cost real launches
or a retraction.)

## PaliGemma 1/2
- **eager attention only** for any ppl/logits work — sdpa mishandles the prefix-LM mask
  (bidirectional image/prefix + causal suffix); blank-image wikitext ppl reads 36.8 vs the true
  22.4. Always gate on the base anchor ppl ≈ 22.43 before trusting any contrast.
- The processor appends a trailing `"\n"`: text tokens are NOT the tail of `input_ids`. Locate
  the text block by exact token-block match (rightmost occurrence, fail-loud), never `[-n:]`.
- **THE MMLU LETTER READOUT COMMITS THIS TRAP** (verified 2026-09-03). `text_eval.mmlu_blankimg` and
  `mmlu_cloze(processor=...)` score SPACE-PREFIXED targets (`▁A`, id 586) after the processor's trailing
  newline, where the on-format answer is the no-space `A` (id 235280). Measured on gemma-2-2b: text-only
  p(letter) 0.9967 and argmax a letter on 100 % of items; the same decoder in the PaliGemma-2 shell,
  1.79e-07 and 0 %. The fine-tuned model sits at 5.73e-05 — 320× the healthy model — so the error does NOT
  cancel in a before/after contrast. Every blank-image MMLU number in the lineage (C1–C5, C14–C16) is
  tagged SUSPECT-instrument for this; see `studies/lineage/2026-09-03_INSTRUMENT_INCIDENT.md`. Fix in
  MENDELEEV: bank BOTH surfaces plus the model's actual top token from the same forward (free).
  Lesson: this file already carried both halves of the trap; a coding note is not an instrument gate.
- **Never prepend a space to a `suffix=` target** — `" yes"` tokenizes differently from `"yes"`
  and punishes sharply-fitted models hardest (two published claims retracted). Pass targets
  verbatim as `battery_tasks.collate` does; gate any dedicated-model anchor on beating the
  off-diagonal starts on its own task.
- Direct-forward logits (not .generate()): pass ONLY input_ids / attention_mask / pixel_values
  plus `logits_to_keep=1` — `token_type_ids` triggers the training-loss path (shape crash), and
  full logits OOM on ≤24GB. Stream VQAv2 validation (`streaming=True`) or the disk overflows.
- Decoder weights: use the LM-scoped loader (`mercator_core.load_decoder_matrices`), NOT
  `darwin_census.resolve_key` — SigLIP shares the layer suffix, so the resolver fails on every
  PG checkpoint (cost six launches).
- PG1 embed table is 257216 rows; a π-policy head is 257152; the `<image>` placeholder id 257152
  lives in the gap. Write the head into rows [0:257152] and KEEP PG1's top rows — never resize down.

## Gemma
- **Gemma text forwards need BOS.** The base gemma tokenizer prepends it; the PaliGemma processor
  tokenizer does NOT. Missing BOS collapses few-shot to ~0-shot and can make a matched-random
  ablation "improve" perplexity — inverting a verdict.
- W11 MMLU scorer (`infra/pg/text_eval.py`): text-only ≠ blank-image (separate paths); answers
  must be single-token (` A`..` D`; digits are two tokens, unscoreable); the sha1(question[:64])
  item hash collides on ~12% of items — pair by position, never by hash.
- Gemma-4 (NTM era): attention `scaling=1.0` ⇒ any random init gives near-one-hot attention —
  random-init same-architecture controls are structurally confounded. Standalone slices that
  include the LAST full-attention layer (L59 on 31B) must pass `shared_kv_states={}`. Single-layer
  loading: filter `model.safetensors.index.json` by prefix; set `cfg._attn_implementation`
  explicitly (from_pretrained leaves it None → KeyError).

## Adapters + sweeps
- Hand-rolled adapter scale = **α/r** (`relearn.py`); the frozen recipe is α=r (scale 1).
  ALWAYS pass `--alpha <rank>` in rank sweeps — the job default is α=2r, and any fixed-α sweep
  confounds scale with rank monotonically.

## Robotics data
- `HuggingFaceVLA/libero` has NO per-episode suite tag — a suite-scoped population is
  inexpressible on the dataset; the suite lives in the ENV (`lerobot-eval --env.task=...`).
  Raw LeRobotDataset batches lack `observation.language.tokens` (the training preprocessor adds
  it — use lerobot-train); π0 configs need the LIBERO feature layout written into config.json.
- OGBench cube-double obs (37-dim): proprio [0:19]; per cube 9 dims (3 pos, ×10 scaled,
  centered + 4 quat + cos/sin yaw); goal = a full goal-observation, same layout; gripper
  velocity is NOT in the obs.

## Weight-space math
- Matched-random nulls for SVD-basis decompositions: draw ANALYTICALLY (rotation invariance ⇒
  r×r Gaussian projection + χ² out-of-span tail) — 90 min of per-draw SVDs becomes 5 s. Gate any
  O(n³) reconstruction-identity check out of per-matrix loops. fp64 for spectral/Gram-difference
  math; fp32 (not bf16) for any arithmetic on Gemma residuals — massive-activation dims cause
  direction-dependent catastrophic cancellation.

## Position-0 / first-token statistics
- **`o_proj_in` at position 0 is the GQA-repeated value vector, not a learned address.** Causal
  attention at position 0 can attend only to position 0, so the softmax is degenerate and the
  attention output is V(x_0) unmixed; under GQA the same V block is repeated across every query
  head in a KV group. Verified exactly on banked Qwen2.5 7B/14B/32B/72B actstats: `pos0_sq` at
  `o_proj_in` has `n_kv_heads x head_dim` distinct values with exact float ties at stride
  `head_dim` and multiplicity `n_heads/n_kv_heads`, and reshaping to
  `(n_kv, n_heads/n_kv, head_dim)` shows query heads **bit-identical**. `sum_sq` at the same cells
  is the clean control (no ties). **Any coordinate-SET claim from position-0 energy at `o_proj_in`
  is void** — its top-k is an arbitrary tie-break. Magnitudes remain real energy. `o_proj_in` was
  the house "clean" site because it has no gamma in front of it; for position-0 statistics it has a
  worse problem instead. Use `gate_proj_in`/`q_proj_in`, or restrict to `sum_sq`. (VESALIUS
  2026-08-20, `2026-08-20_vesalius_result.md` Result 3.)
- Position-0 energy is a COMPONENT of `sum_sq`, so overlap statistics against `sum_sq` are
  circular. Contrast against `rest_sq = sum_sq - pos0_sq`, which is exact in float64 (the banked
  conservation identities hold to 1e-12).

Related: [[reference_infrastructure]], [[project_programs]].
