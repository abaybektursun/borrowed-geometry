# tails_1: notes for a reviewer (2026-11-10)

Job `infra/aws_pg/jobs/bytegraft_tails.py`; weight-free tests `infra/aws_pg/jobs/bytegraft_dryrun_tails.py` (66 checks, all pass on
the fakes); plan of record `GRAFT.md` first steps item 5, ways 7 and 8; the paper `LIT_surgery.md` §4a. Not launched.

## The step's three lines

1. Conventional version: repeat the paper's sparsity table on our models.
2. Doing it: part B only, once, because we use the paper's unit (the neuron's strong activations) on dense models with the RMSNorm
   after the MLP, which the paper did not test.
3. Intention: the number of neuron events that must cross from a donor network to a host of the same lineage for the host to gain a
   skill, and whether the fine-tuned model F and the LoRA patch P0 cross at the same neurons. The paper shows one model is sparse; it
   does not show that the difference between two is. The answer that would surprise: a few hundred distinct neurons carry most of F's
   advantage. Then agents describe those units and the same set is tried from F into the token model. If it takes thousands, the
   crossing unit is a direction across many neurons and connectors stay directions.

## Definitions, with the forward code behind each claim

Bolmo: `modeling_bolmo.py` md5 d09585a7 (the file S and F load; `NOTES_probe.md` G3). OLMo-2: transformers 4.57.3
`modeling_olmo2.py` md5 d7bb61b3 (the GPU venv's version, `bytegraft_venv.py`).

- **The MLP and its norm.** Body MLP: `down_proj(act_fn(gate_proj(x)) * up_proj(x))`, no bias (`modeling_bolmo.py:287-300`), act_fn SiLU
  (`config.json` `hidden_act: silu`), 2048 → 8192 → 2048. Layer form `reordered_norm` (`config.json` `block_type`; `:310-314`): with
  `pre_norm` False (`:333`) the layer is `h = h + post_attention_layernorm(attn(h))` (`:346`), then `h = h + post_feedforward_layernorm(mlp(h))`
  (`:349-353`); the MLP's input is the raw residual, no norm. The norm is `BolmoRMSNorm` (`norm_type: rms`, `:107-111`):
  `weight * (x * rsqrt(mean(x²) + eps))` in fp32 (`:81-86`), eps in `variance_epsilon` (`:79`), 1e-6. OLMo-2 the same: `Olmo2MLP`
  without bias (`modeling_olmo2.py:201-214`), `mlp` then `post_feedforward_layernorm` then the residual add (`:254-257`), `Olmo2RMSNorm`
  the same formula (`:31-45`).
- **Neuron event (L, r, n)**: a_n · W_down[:, n] at body layer L and body row r, a the down projection's input. Since `BolmoMLP.forward`
  returns the down projection's output as it is (`:299-300`), that output is the MLP's output before its norm; every hook sits on
  `model.layers[L].mlp.down_proj` (forward hook: input a, output m) or on `model.layers[L].post_feedforward_layernorm`. The local
  encoder's and decoder's own MLPs are other modules (`BolmoLocalLayer`, `:562-597`, under `local_encoder.layers`, `local_decoder.layers`)
  and are never hooked; `body(m)` is `m.model.layers` (`:974-976`; OLMo-2 `:323`, run at `:376`).
- **Rows.** The body runs on patch rows: the encoder's state at each boundary byte, in order (`_pool`, `:663-695`), one row per
  boundary (`n_patches`, `:764`); at batch 1 the right-to-left shuffle (`:1107-1111`, `:1126-1130`) moves nothing, since the width is the
  boundary count. The decoder gives byte p the row cumsum(mask)[p] − 1 (`_depool`, `:856-861`). The input of the readout ends at the
  deciding byte (the prompt plus gold[:j*]), so the row that byte reads is the last row: "every body row up to and including the
  deciding row" is every body row of that forward. `cross` asserts that the body ran on exactly mask.sum() rows.
- **Readout**: phase 1's, reused, not rewritten: `bytegraft_reads_script.json` part 0 (the `components_1` script reads through it):
  `_deciding` gives j*, S's first wrong byte, from S's stored `decode` rows (`known_s_rows`, `bytegraft_lib.py:1170`; `_deciding`, `:1225`);
  `_decide` on S gives S's parse of the prompt plus gold[:j*] (`:1276`); one `_forward` of the model under that parse (`:1065`);
  `_gold_logodds` of the last row (`:2243`). The job's `read` is those four calls. The gradient pass needs a differentiable copy of the
  log-odds; it is asserted equal to `_gold_logodds` of the same logits on the fakes (1e-9) and its gap is recorded per item on the GPU
  (`grad_expression_gap`).
- **Items**: dev items the donor answers and S does not, by the stored rows (F 413, S + P0 284, both 184, read from the three
  parquet files on the laptop; F has none in `contains_char`). Round robin over tasks in a seeded order, up to 48 per donor; S + P0's
  order puts F's chosen items first within each task, so the two lists share items. An item enters only when the donor's own parse
  (`_decide` on the donor) equals S's over the whole input; otherwise it is dropped and listed (`items.dropped_parse_differs`). On a kept
  item the two models have the same rows, and the donor read on S's parse is its own clean run. This is the brief's "items where donor and
  host split the bytes into different rows are dropped and counted": the pointer job's span match compares `decode` rows; here the
  runs are teacher-forced, so the parse is the row map. Expect about 29% of F's candidates to drop (`parse_differs_S_F` 332 of 1,157,
  `JOURNAL.md` 2026-11-09); S + P0 changes only body weights, so its prompt parse is S's and only answer bits can differ.
- **Hybrid run** (`Hybrid`): the donor's clean run is stored (a at every layer and row, `Capture`). The host runs with each down
  projection's output m_H replaced by m_H + (a_D ∘ E_L) W_Dᵀ − (a_H ∘ E_L) W_Hᵀ, a_H the input of that call in the hybrid run itself;
  `post_feedforward_layernorm` then runs on the result as the layer's code does. With E every event the output is W_D a_D, the
  donor's stored MLP output (check 4). Every hook object asserts it was called once per body layer per forward.
- **Score** (`host_grads`, `scores`): one forward and backward pass of S on S's parse, padded to a multiple of 64 and in train() with
  autocast off, as `attribution` runs it (`bytegraft_lib.py:1613`; an unpadded backward in eval() drops the tail's gradient). The
  down projection's output is made to keep its gradient (layer 0's is a leaf: no parameter needs a gradient), so g(L, r) is the full
  derivative of the log-odds with respect to the MLP output before its norm, through the norm and every later layer. score = a_D ∘ (g W_D)
  − a_H ∘ (g W_H), two matrix products per layer. Size: sqrt(a_D² ‖W_D,n‖² − 2 a_D a_H ⟨W_D,n, W_H,n⟩ + a_H² ‖W_H,n‖²). Top M by the signed
  score, largest first. The train-mode readout's distance from the clean readout is recorded per item (`grad_forward_gap`), and so is
  the first-order sum of all scores beside readout(all) − readout(0) (`first_order_all`).
- **Part B's held norm** (`Scales`, `Sparse`): the clean run's rsqrt(mean(x²) + eps) per layer and row is stored, and
  `post_feedforward_layernorm` returns weight · (x · that scale) in the ablated run. "Free" leaves the norm as it is.

## Choices where the brief left room, and one risk

1. **O is in part B.** It cost about 45 lines in the job (`token_input`, `read_token`, the O branch of `read`) and about 30 in the
   tests (`TailToken`, the `token_input` checks), under the brief's 100. The pointer job's token path is a `decode` path and gave no
   teacher-forced read, so O's read is new: BOS and the prompt's tokens, as `token_decode` reads the prompt (`bytegraft_score.py:271-279`),
   then the gold's own tokens before the token that holds gold byte j*; the target is that token; log-odds = its logit minus
   logsumexp of the others; KL over the full next-token distribution. OLMES feeds a continuation the same way; O's own greedy
   tokenization of the answer may differ, which this read does not follow.
2. **KL** is in nats, on the folded next-byte distribution (260 ids, `_fold`) for Bolmo.
3. **Part A has two checks beyond the brief's five**: 0, every donor has at least `--a-items` items; 6, part B's hooks with nothing
   zeroed give the clean readout with the norm free and held (this catches a hub-kernel RMSNorm whose arithmetic differs from the held
   formula, `@use_kernel_forward_from_hub("RMSNorm")`, `:71`).
4. **The random control** draws one set per item (seed SEED + 1000 · donor index + item index); its top M are nested.
5. **Risk, held norm.** The scale is fixed at the clean run's value at every layer, as the brief says. Later layers' activations then
   differ from the clean run's while their scale does not, and the MLP is quadratic in its input, so a change can grow layer by layer.
   On the fakes (MLP outputs near 0.01, scales up to 700) "top, held" reaches inf on S and F; "free" stays finite everywhere. Part B
   counts non-finite reads per cell (`finite`, `of`) and leaves them out of the means. On the real models the kept output is smaller
   than the full one, so the held run should shrink rather than grow; if a held cell comes back mostly non-finite, the alternative
   definition is the scale of this run's own unzeroed MLP output at that layer (no compounding). The reviewer decides which one runs.

## What a fake cannot show, and the first-run check that covers it

| Not shown by a fake | First GPU run |
|---|---|
| Bolmo's body runs on mask.sum() patch rows and the last row is the deciding one | `cross` asserts rows == mask.sum(); `Sparse`'s random sets are built with mask.sum() rows and fail on any other count |
| S's stored rows match S as loaded now | check 5: S's pick at j* is the byte its row wrote, on every chosen item |
| The real down projections have no bias and the hooks see a and m | check 1, below 1e-5, on S, F, S + P0 and O |
| Hybrid and direct replacement agree at fp32 on 16 real layers | check 4, below 1e-4, both donors |
| The xLSTM's train-mode backward reads the same logits as the eval forward | `grad_forward_gap` per item, `grad_forward_gap_max` per donor; `first_order_all` beside readout(all) − readout(0) |
| How many items the parse filter drops, and the ceiling's size | `items.dropped_parse_differs`; `ceiling_share_of_donor_advantage` (on the fakes the donors differ only in MLP neurons, so it is 1) |
| Whether the held norm stays finite | `part_b.cells.*.finite` |
| TF32 off, fp32 weights | asserted before any read; `models.dtypes`, `models.tf32_matmul` |
| Time per forward on 410-byte inputs | `items.seconds_per_forward` and `plan.minutes_at_measured_forward`, written before part A |

## Sizing (assumed; `plan` records the measured rate before part A)

Inputs: 409 bytes on average (max 554) for F's candidates, j* mean 7.1, about 130 patch rows, so about 16 × 130 × 8,192 = 17M events
per item. Forwards with 48 items per donor: item choice about 600 (S's and each donor's `_decide` passes on about 70 and 55 visited
items); part A about 200; part B 3 × 48 × 7 = 1,008; part C 96 × (2 + 9 × 3) = 2,784, and 96 backward passes. About 4,600 forwards
and 96 backward passes; at an assumed 0.1 s per Bolmo forward (`letters_1` measured 0.04 s on short inputs, `JOURNAL.md`) and 0.3 s per
backward pass, about 8 GPU-minutes of compute, plus loading four models.

Memory: Bolmo 1,469M numbers, 5.5 GB in fp32 (sum of the tensor list); O about the same. S, F, S + P0 and O on the GPU take about
22 GB of the L40S's 48 GB; per item the stored activations are about 70 MB. Host: S's CPU state (5.5 GB, for the stored-row keys and
for P0), P0's 112 changed tensors while it is applied (4.3 GB), one model at a time through `from_pretrained`: under 20 GB. g6e.2xlarge
(64 GB, one L40S) is enough.

## Launch (checked with `BG_DRY=1`, nothing launched)

`BG_LOG=<log> bash infra/aws_pg/bg_launch.sh 60 120 infra.aws_pg.jobs.bytegraft_tails --type g6e.2xlarge --weights models--allenai--Bolmo-1B-Stage1,models--allenai--Bolmo-1B,models--allenai--OLMo-2-0425-1B,models--allenai--dolma2-tokenizer --s3-prefix results/bytegraft/tails/tails_1 --args " --out /work/out --dev s3://pg-lineage-769063704696/results/bytegraft/bank/smoke_7/season_1/dev.jsonl --rows-s s3://pg-lineage-769063704696/results/bytegraft/explore/explore_pre_3/out/S_dev/items.parquet --rows-f s3://pg-lineage-769063704696/results/bytegraft/explore/explore_pre_3/out/F_dev/items.parquet --rows-p0 s3://pg-lineage-769063704696/results/bytegraft/explore/m1m_lora_lr1e-4_1/out/commits/1/items.parquet --p0 s3://pg-lineage-769063704696/results/bytegraft/explore/m1m_lora_lr1e-4_1/out/commits/1/"`

The weights list is `pointer_1`'s (`NOTES_pointer.md`); Bolmo is not in `infra/pg/matrix_repo_facts.json`. On the laptop the three
stored parquet files hold rows for all 1,200 dev items with the dev file's prompts and golds, the job's first assertion.

## Outputs

`metrics.json` (`steps`: models, items, plan, part_a, part_b_progress, part_b, part_c_F_progress, part_c_F, part_c_S+P0_progress,
part_c_S+P0, overlap, summary; written inside every item loop), `partB_items.jsonl` (one line per model and item), `partC_items.jsonl`
(one line per donor and item: readouts at each M per ranking, readout(all), the donor's, the picks, the prompt tail, the gold byte),
`top256.parquet` (item, donor, L, r, n, sign_a_d, a_d, a_h, score).

## Tests (`bytegraft_dryrun_tails.py`, 66 checks)

Fakes extend `bytegraft_dryrun_core`'s (imported, not edited): `TailBody` is Bolmo's reordered-norm layer at the fake's size;
`PlantBolmo` puts it on `PooledSkillBolmo`'s patch rows, with S and F differing in exactly three neurons (layers 3, 8, 12) that write a
coordinate only the head reads; `CrossBolmo` adds rows that read earlier rows; `SkewBolmo` gives F a predictor that flips S's bit at
'z'; `BiasBolmo` gives the down projections a bias; `TailToken` is O.
- Planted pair (16): the score ranking returns the three planted neurons at the deciding row and no other event scores; M = 3 gives
  F's readout, as every event does; the size ranking is nonzero only on the planted neurons; S + P0's one neuron alone. Each must fail:
  the write difference with its sign flipped (in the hybrid and in the score), the donor's activation taken from the hybrid run, the norm
  applied before the correction.
- Part A (25): checks 1, 2, 3, 4 and 6 on `CrossBolmo`, each beside the input that must fail it: a down projection with a bias (1); an
  empty set read as every event (2); the donor's stored rows one off (3); the three hybrid failures above (4); the held scale taken from
  the next layer (6).
- Part B (7): each mask keeps exactly what it names; the held and free norm outputs are the gain times the kept output times the clean
  or the run's own 1/RMS; held and free differ on the fake; KL of a read with itself is 0.
- Helpers (6): `token_input` on a tokenizer with multi-byte tokens; `choose`'s round robin, drop and ineligible ids; `top_stats` and
  `overlap` on hand-built rows.
- The job end to end (12): the 'z' items dropped and counted for F alone; part A passes; F's count is three events and S + P0's one;
  both ceilings 1; the planted neurons recur in every item; the parquet and both jsonl files; part B on S, F and O with non-finite reads
  counted. Then F's stored rows marking right an item F gets wrong: check 5 fails on that item alone and the job exits non-zero before
  part B; and one item per donor against `--a-items 2`: check 0 fails alone and the job exits non-zero.
