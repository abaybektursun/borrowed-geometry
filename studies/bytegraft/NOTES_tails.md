# tails_1: notes for a reviewer (2026-11-10, after `review_2026-11-10_tails.md`)

Job `infra/aws_pg/jobs/bytegraft_tails.py`; weight-free tests `infra/aws_pg/jobs/bytegraft_dryrun_tails.py` (95 checks, all pass on
the fakes); plan of record `GRAFT.md` first steps item 5, ways 7 and 8; the paper `LIT_surgery.md` §4a; the review of 16c16fb88,
`review_2026-11-10_tails.md`, with the coordinator's decisions applied below. Not launched from this commit.

**2026-11-10, `tails_1` stopped at part A.** Run from 7a116b1e7 (`s3://pg-lineage-769063704696/results/bytegraft/tails/tails_1/out/metrics.json`,
`steps.part_a`), exit 1: gates 4 and 7 failed at 1e-4, every other gate passed. Gate 4, 6 comparisons: median gap 1.4e-5, max 1.5e-4
(S+P0:dev:del_char:0058, −3.2282 against −3.2284); gate 7, 48 items: median 8.8e-6, max 2.2e-4 (dev:spell:0038); gates 2, 3 and 6
read exactly 0.0, and gate 8 (train-mode against eval kernels, the other comparison of two computation orders) read up to 3.3e-4. Item
choice (same file, `steps.items.selection`): F kept 48 of 73 visited, every drop at a prompt position (`ins_char`, `spell`, `sub_char`
7 each), mean input 400 bytes kept against 302 dropped; S + P0 kept 48 of 50, both drops in answer bits. Peak host RSS 16.3 GB, GPU
22.8 GB, 0.066 s per forward. No part B or C result exists. The new line: gates 4 and 7 use `TOL_PATHS` = 1e-3 (the comment in the
job gives the measurement and the reason: two orders of the same float32 sum, about five times the largest gap seen, a hundred times
below the smallest effect read); gates 2, 3 and 6 keep 1e-4. `part_a` records `tolerance_paths` and the median and largest gap of
gates 4 and 7 (`4_gap`, `7_gap`). The registered failing inputs still fail at the new line: on the fakes their gaps are 94, 96 and 215
log-odds (gate 4) and 2.5 (gate 7). Also added from the reviewer's second read: the count rule needs the donor's advantage interval
above 0 too (N-a); the control item's own chance expectations beside its overlap and the same-item one (N-b); gate 9, no boundary flip
on any clean read (N-c); read (iv) for F, both sublayers' post-norm outputs written in (`Post`, one forward per F item), so rd − (iv) is
the part outside the body's two sublayers including their norm gains. Fresh prefix: `results/bytegraft/tails/tails_2`.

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
`modeling_olmo2.py` md5 d7bb61b3 (the GPU venv's version, `bytegraft_venv.py`). The review checked both and found the hooks right.

- **The MLP and its norm.** `down_proj(act_fn(gate_proj(x)) * up_proj(x))`, no bias (`modeling_bolmo.py:287-300`), SiLU, 2048 → 8192 →
  2048. Layer form `reordered_norm` (`config.json` `block_type`; `:310-314`, `pre_norm` False at `:333`): `h = h + post_attention_layernorm(attn(h))`
  (`:346`), then `h = h + post_feedforward_layernorm(mlp(h))` (`:349-353`); no norm on the MLP's input. `BolmoRMSNorm`
  `weight * (x * rsqrt(mean(x²) + eps))` in fp32 (`:81-86`), eps `variance_epsilon` (`:79`). OLMo-2 the same (`modeling_olmo2.py:31-45,
  201-214, 254-257`).
- **The attention sublayer's output and its norm** (new background reads). `BolmoAttention.forward` returns `o_proj(...)` and the
  weights (`modeling_bolmo.py:283-284`); the layer takes `attn_out, _ = self.self_attn(...)` (`:336-345`) and adds
  `self.post_attention_layernorm(attn_out)` (`:346`). So the attention output before its norm is `post_attention_layernorm`'s input; the
  hybrid replaces it with a forward pre-hook there. In a `pre_norm` layer that module is the MLP's input norm (`:351`), so `Hybrid`
  asserts `layer.block_type == "reordered_norm"` before it hooks it.
- **Neuron event (L, r, n)**: a_n · W_down[:, n] at body layer L and row r, a the down projection's input; the down projection's output
  is the MLP's output before its norm (`:299-300`). Hooks sit on `model.layers[L].mlp.down_proj`, `post_feedforward_layernorm` and
  (background reads only) `post_attention_layernorm`; the local encoder's and decoder's MLPs (`:562-597`) are never hooked.
- **Rows.** One body row per boundary (`_pool`, `:663-695`; `n_patches`, `:764`); byte p reads row cumsum(mask)[p] − 1 (`:856-861`). The
  readout's input ends at the deciding byte, so every body row of that forward is "up to and including the deciding row"; `cross`
  asserts the body ran on exactly mask.sum() rows.
- **Readout**: phase 1's, reused: `known_s_rows` (`bytegraft_lib.py:1170`), `_deciding` (`:1225`), `_decide` on S (`:1276`), `_forward`
  (`:1065`), `_gold_logodds` (`:2243`). New in every read: `flips`, the boundary bits at t = C−1 … C+j*−1 that the read's own logits at
  row t−1 choose for byte x[t] (boundary class above plain, as `_decide` sets them) against S's mask.
- **Items**: dev items the donor answers and S does not (F 413, S + P0 284, both 184); round robin over tasks, seeded, up to 48; an
  item enters only when the donor's own parse equals S's. Every visited item is recorded with task, input length and, when dropped, the
  first position where the masks differ and whether it is in the prompt (below C−1) or in the answer bits (`items.visited`,
  `items.selection`). What this selects: for F, items where F's encoder patches the prompt as S's does and F's answer bits up to j* equal
  S's; for S + P0 (body weights only) the prompt parse is S's and only answer bits can differ. The two donors' kept sets are filtered
  differently.
- **Hybrid run** (`Hybrid`): out + (a_D ∘ E_L) W_Dᵀ − (a_H ∘ E_L) W_Hᵀ at each down projection, a_H the call's own input; with `attn_d`,
  also the donor's attention outputs before post_attention_layernorm. Every hook object asserts its calls per layer per forward.
- **Score** (`host_grads`, `scores`): unchanged; the review found the tensor and sign right. a_H for the rankings comes from the padded
  train() forward; that forward's log-odds is gated against the clean readout (check 8).

## The review's findings and the coordinator's decisions, as applied

| Item | What the code does now |
|---|---|
| W1 | Absolute readouts per M with 95% bootstrap intervals over items (2,000 draws, seed 20261105, one draw set per table), beside r0 (host), ra (every MLP event) and rd (donor). Headline shares are of the donor's advantage rd − r0; shares of the ceiling ra − r0 beside them. Frozen rule (`MIN_CEILING`): the count is printed only when ra − r0 has its interval above 0 and ra − r0 ≥ 0.25 (rd − r0), with no division; otherwise `smallest_M` is "the MLP events carry too little of the donor's advantage to count". Per item, the smallest M at 0.5, 0.8, 0.9 of the advantage and of the ceiling, on the grid (M, "all", "not reached"; None when the base is not above 0, counted); reported as the lower median with a bootstrap interval. Every ratio (`ratio`) is read only when its denominator's interval lies above 0, and a draw whose denominator is not above 0 gives no ratio (N5). |
| decision 2 | Per item and donor: (i) every MLP event; (ii) every MLP event plus the donor's attention outputs; (iii) the attention outputs alone; shares of the advantage with intervals (`background`), and rd − (ii). Check 7: for S + P0, (ii) equals S + P0's clean readout below 1e-4 on every chosen item, else the job stops. |
| W2, C7 | Overlap per item: |A ∩ B| at (L, r, n) beside Σ over (L, r) cells of a_{L,r} b_{L,r} / 8,192, and at (L, n) beside Σ_L a_L b_L / 8,192, from the two sets' own counts. Control: F's top 256 on item i against P0's on another item of the same task (seeded), at (L, n) and at (L, rows back from the deciding row, n). Recurrence: each (L, n) beside its expectation Σ over items of that item's distinct neurons in layer L / 8,192; the size ranking's top 256 are kept too (`ranking` column) and their recurrence is reported beside the score ranking's. |
| W3 | Held norm = this run's own unzeroed scale: `Sparse`'s pre-hook computes rsqrt(mean((a W_downᵀ)²) + eps) from the call's full a (eps the norm's own), and the norm hook uses it once, asserting it was set in this forward. Every read reported; non-finite ones counted; medians beside means. Registered failing input: the scale taken from the zeroed output (equals free). |
| C1 | `flips` per read; per M the share of items with any flip (with interval); clean reads must have 0 (`5_flips_nonzero`). |
| C2 | Check 8: the gradient pass's log-odds within 1e-3 of S's clean readout on part A's items; a failure stops the job after part B, before part C. |
| C3 | Per item and every M: distinct (L, n) and distinct n per layer in the top M by score. |
| C4 | Intervals on every reported mean in parts B and C; S's pick per M and whether it is the gold byte. |
| C5 | See Items above. |
| C6 | Frozen rule per model and norm (`kl_rule`): "the strongest 8% keep the distribution" when top's KL interval lies below the random control's and top's median KL is below 0.5 nats; "do not" when the intervals overlap or top's is above; the remaining case is named; "not evaluated" if any read is non-finite. Caveats printed beside the table (`part_b.caveats`): S and F keep their byte path around the body (`modeling_bolmo.py:864, 890`), O has none; 260 folded bytes against the full token vocabulary; one position per item on items S gets wrong and F gets right; O's read targets the gold token holding byte j* (N9). |
| N1 | S + P0's state root (applied on the CPU, and as loaded) is compared with the root the scorer recorded for the commit in `<run out>/commits.jsonl` (`db61d8d2…` for commit 1, read on the laptop); a mismatch stops the job before any item is read. |
| N2, N4 | Check 0 is saved as a gate before anything indexes the chosen items; `plan` writes no measured rate when none was measured. |
| N3 | A pick is None when the logits are not finite; pick shares count only reads with picks. |
| N6 | Checks 1 and 6 (and 2, 3, 4, 8) read `--a-items` items, at least 3 (asserted). |
| N7 | Peak host RSS and peak GPU memory in `models`, `part_a` and every part C progress step. |
| N8, N10 | No change (the review's own reading: correct and small; the size ranking is the structured comparison). |
| second read | N-a: `counts` also needs rd − r0's interval above 0. N-b: `overlap.control_mean` holds the control's own expectations (`control_Ln_expected`, `control_Ldn_expected`) beside the same-item overlap and its expectation. N-c: gate 9. Read (iv) for F (`background.post`, `share_post`, `donor_minus_post`). |

## Things the review or the decisions state that the code or the forward path qualifies

1. For F, rd − (ii) is not only the encoder and decoder: (ii) writes F's attention and MLP outputs before their norms, so S's
   `post_attention_layernorm` and `post_feedforward_layernorm` gains still apply (`modeling_bolmo.py:313-314` built, `:346`, `:353`
   applied), and F's gains differ from S's. rd − (ii) is everything outside those two pre-norm outputs: the body's norm gains, the
   encoder, the decoder, the final norm and the head. For S + P0 the gains are S's (P0 changes 2-D body weights only), so check 7 holds.
   Read (iv) writes the post-norm outputs instead, so rd − (iv) leaves out the gains: it is the encoder (the body's input row), the
   decoder, the final norm and the head. With every sublayer's post-norm output written, the body's last residual is the host's input
   row plus their sum, so the order of the layers does not enter (a one-layer shift of the stored outputs gives the same readout; the
   test's failing input for (iv) is the pre-norm outputs written at the post-norm point).
2. A control item at (L, r, n) has no meaning by raw row index, since items have different row counts; the control is read at (L, n)
   and at (L, rows back from the deciding row, n).
3. On the fakes the new null matters: zero-score ties put both donors' top 256 in the same cells, and the observed overlap at (L, r, n)
   is 254 against a support-matched expectation of 252 (the old null gave 0.004 at this support).

## What a fake cannot show, and the first-run check that covers it

| Not shown by a fake | First GPU run |
|---|---|
| The ceiling's sign and size on the real pair (fake F differs only in MLP neurons, ceiling = advantage) | `part_c_F.ceiling_change`, `counts` under the frozen rule |
| Gradient support on real rows | overlap and recurrence beside their support-matched expectations |
| The held norm on real scales | `part_b.cells.*.non_finite`, every read in `partB_items.jsonl` |
| The hybrid's own parse | `any_flip_share` per M |
| The xLSTM train-mode backward against the eval readout | check 8 (stops before part C) |
| S + P0 equals the committed P0 | roots compared, stop on mismatch |
| Rows = mask.sum(); real downs bias-free; hybrid = replacement at fp32; stored rows = models; S + P0's body reproduces it | the row assertion in `cross`; checks 1, 4, 5, 7 (4 and 7 at TOL_PATHS, measured by tails_1) |
| A forward that differs between repeated reads | gate 9 (no boundary flip on a clean read) |
| Rates and memory | `items.seconds_per_forward`, `plan`, `memory` |

## Sizing (assumed; `plan` records the measured rate before part A)

48 items per donor, inputs about 410 bytes, about 130 rows, about 17M events per item. Forwards: item choice about 600; part A about
340 (checks 1, 2–4, 3 and 6 on 3 items, check 5 on every chosen item, check 7 two per S + P0 item) and up to 6 backward passes; part B
3 × 48 × 7 = 1,008; part C 96 × 31 + 48 = 3,024 (donor read, 27 top-M reads, every MLP event, (ii), (iii), and (iv) for F) and 96
backward passes. About 4,950 forwards and about 100 backward passes; at an assumed 0.1 s per forward and 0.3 s per backward pass,
about 9 GPU-minutes of compute plus loading four models. tails_1 measured 0.066 s per forward (`steps.plan`), so about 6 minutes. Memory: about 22 GB of GPU for the four models; host under 20 GB (one CPU state, P0's changed
tensors while applied); by that count g6e.2xlarge is enough. The operations note says a job that loads S, F and O at once asks for
g6e.4xlarge first (`infra/aws_pg/operations/2026-11-10_bytegraft_compute.md:12-13`, after GPU test run 1 was killed by host memory);
the launch line follows the coordinator's order, g6e.2xlarge first, on the review's count (one CPU state, no read workers; the killed run
held two CPU states, an 8.39 GB table and three workers). Peak host RSS is recorded in `models`, `part_a` and every part C step.

## Launch (checked with `BG_DRY=1`, nothing launched; the prefix is empty)

`BG_LOG=<log> bash infra/aws_pg/bg_launch.sh 60 120 infra.aws_pg.jobs.bytegraft_tails --type g6e.2xlarge,g6e.4xlarge --weights models--allenai--Bolmo-1B-Stage1,models--allenai--Bolmo-1B,models--allenai--OLMo-2-0425-1B,models--allenai--dolma2-tokenizer --s3-prefix results/bytegraft/tails/tails_2 --args " --out /work/out --dev s3://pg-lineage-769063704696/results/bytegraft/bank/smoke_7/season_1/dev.jsonl --rows-s s3://pg-lineage-769063704696/results/bytegraft/explore/explore_pre_3/out/S_dev/items.parquet --rows-f s3://pg-lineage-769063704696/results/bytegraft/explore/explore_pre_3/out/F_dev/items.parquet --rows-p0 s3://pg-lineage-769063704696/results/bytegraft/explore/m1m_lora_lr1e-4_1/out/commits/1/items.parquet --p0 s3://pg-lineage-769063704696/results/bytegraft/explore/m1m_lora_lr1e-4_1/out/commits/1/"`

`pg run --type` takes a comma list in preference order (`infra/aws_pg/pg.py:690-692`). The job also reads
`…/m1m_lora_lr1e-4_1/out/commits.jsonl` for N1.

## Outputs

`metrics.json` steps: models, items, plan, part_a, part_b_progress, part_b, part_c_<donor>_progress, part_c_<donor>, overlap, summary.
`partB_items.jsonl` (model × item), `partC_items.jsonl` (donor × item: readouts per M per ranking with picks and flips, (i), (ii), (iii),
per-item smallest M, distinct neurons per M, the prompt tail and gold byte), `top256.parquet` (item, donor, ranking, L, r, n, sign_a_d,
a_d, a_h, score, size; score and size rankings).

## Tests (`bytegraft_dryrun_tails.py`, 95 checks)

Fakes extend `bytegraft_dryrun_core`'s (imported, not edited): `TailBody` (Bolmo's reordered-norm layer), `PlantBolmo` (S and F differ in
exactly three neurons), `CrossBolmo` (rows read earlier rows), `SkewBolmo` (F's predictor flips S's bit at 'z'), `BiasBolmo`,
`TrainShiftBolmo` (train-mode logits × 1.01), `TailToken` (O). P0 for the fakes: the planted neuron, optionally an attention change
(o_proj at layer 14) and a head change.
- Helpers (16): `token_input`; `choose`; `top_stats` with its expectation and no division by a sum not above 0; `overlap` with its
  expectations and control; `ci`; `ratio` and its two failing inputs; `smallest`; `grid_median`; `kl_rule`'s four outcomes;
  `c_summary`'s frozen rule at 0.9 (prints) and at 0.1 and −0.3 of the advantage, and with the advantage's interval reaching 0 (does
  not; registered failing inputs).
- Planted pair (17): as before, plus `flips` (0 on S's clean read; 1 when the mask's bit at C−1 is flipped).
- Part A (36): checks 1, 2, 3, 4, 6 with their failing inputs (6's: the held scale computed with the next layer's matrix; 4's at
  TOL_PATHS); check 7 on a P0 changed in attention and MLP (the MLP events alone do not reproduce it) and its failing input (a P0 that
  changes the head, gap 2.5 against TOL_PATHS); read (iv) gives that P0's readout and its pre-norm outputs at the same point do not; check 8.
- Part B (8): masks; held = gain × kept output × 1/RMS of the same call's W a; free = the kept output's own; the scale taken from the
  zeroed output gives the free read (W3's failing input).
- The job end to end (18): roots equal, memory; dropped items with prompt positions; part A on 3 items; F's count prints with median 3;
  P0's (ii) equals its readout; distinct neurons; recurrence beside expectation; parquet with both rankings; overlap with control; part
  B with intervals, rule and caveats. One run per stop, each must exit non-zero: F's stored rows marking right an item F gets wrong
  (check 5), two items per donor (check 0), a recorded root that differs (N1), a P0 changing the head (check 7), a forward that drifts on
  a repeated input (`DriftBolmo`: plain and boundary classes swapped, so picks and folded log-odds stay and every chosen bit flips; check
  9), a train-mode forward that differs (check 8, after part B, before part C).
