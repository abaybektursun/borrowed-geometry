# heads_1: notes for a reviewer (2026-11-10)

Job `infra/aws_pg/jobs/bytegraft_heads.py`; weight-free tests `infra/aws_pg/jobs/bytegraft_dryrun_heads.py` (46 checks pass); plan of record `GRAFT.md`
first steps item 10; the result it follows, `JOURNAL.md` 2026-11-10 `tails_1` and `tails_2` (F's advantage reaches S through attention
outputs, 0.81, not MLP neuron writes, −0.04; a ranked per-item subset overshoots the whole). The design, rules and known answers are the
coordinator's message of 2026-11-10. Reviewed (`review_2026-11-10_heads.md`, copied into this branch): W1, C1, C2, C3 and C4 applied as
the coordinator decided (section below). Not launched.

## The step's three lines

1. Conventional version: activation patching per head between a fine-tune and its base (CMAP, Prakash et al. 2402.14811).
2. Doing it: yes for part 1, which is that method; what is added is a fixed head set chosen on a fit half of the items and counted on
   held-out items against the all-heads reference, the two donors side by side, and part 2.
3. Intention: the smallest fixed set of attention heads whose writes, carried from F, give a host most of what all of F's attention
   writes give; and whether that set, carried into the token model O, which was never trained on these tasks and has another input
   interface, raises O the same way. Surprise: under ten heads carry most of it, in S and in O. If it takes most of the 256, the crossing
   is spread over attention and a graft into this host is built at rows, not at heads.

## Definitions, with the forward code behind each claim

Bolmo: `modeling_bolmo.py` md5 d09585a7; OLMo-2: transformers 4.57.3 `modeling_olmo2.py` md5 d7bb61b3.

- **A head write.** Both attentions compute the heads' outputs, transpose them to [batch, rows, heads, dim] and reshape to
  [batch, rows, heads × dim] (`modeling_bolmo.py:282`, `modeling_olmo2.py:196`; the attention functions return that layout, e.g. the
  eager path's `transpose(1, 2)`, `modeling_olmo2.py:85`), so z's columns h·128 … (h+1)·128 are head h. o_proj is that z's only
  consumer and its output is returned as the sublayer's output (`modeling_bolmo.py:283-284`, `modeling_olmo2.py:197-198`). o_proj has
  no bias: `bias=config.attention_bias` (`modeling_bolmo.py:209-210`, `modeling_olmo2.py:146-147`) with `attention_bias: false` in both
  configs (Bolmo's `config.json`; O's config, 16 heads, 16 key-value heads). So the sublayer's pre-norm output is exactly Σ_h
  W_o[:, h-cols] z_h. The layer passes it to `post_attention_layernorm` (`modeling_bolmo.py:336-346`; `modeling_olmo2.py:240-251`).
  Known answer 1 checks the sum (relative, float64) and that o_proj's output is the norm's input (exactly) on S, F, S + P0 and O.
- **Hybrid for a head set H** (`HeadHybrid`): tails_2's `Hybrid.fix`, hooked on o_proj instead of the down projection: out +
  (z_D ∘ E) W_oDᵀ − (z_H ∘ E) W_oHᵀ, E true on H's columns at the carried rows; z_H is the call's own input (the current hybrid run),
  z_D the donor's stored clean run on the same text; the norm then runs as usual. A bias, were there one, would stay the host's (it is
  not in the sum). H = all 256 is checked against tails_2's replacement of the attention output at the norm's input (known answer 3).
- **Readout, items, parse, fp32**: tails_2's functions, imported unchanged (`bytegraft_tails.read`, `token_input`, `read_token`, `ci`,
  `ratio`, `draws`, `choose`, `commit_root`, `memory`, `Capture`, `Hybrid`). Part 1's items are tails_2's 48 per donor, read from its
  `partC_items.jsonl` in its order (they equal its `steps.items.chosen`, checked on the laptop), so they passed its parse filter; every
  Bolmo model is read on S's parse.
- **Score** (`grads_attn`, `head_scores`): tails_2's gradient pass (padded, train(), autocast off) with the gradient kept at o_proj's
  output; score(L, h) = Σ_rows g · (W_oD[:, h] z_D,h − W_oH[:, h] z_H,h). Mean over fit items gives one fixed order per donor.
- **Part 2's read**: O at O's own first wrong byte j_O (its `token_decode` row): BOS, the prompt's tokens, the gold's own tokens before
  the token that holds gold byte j_O; the target is that token (`conditions_on` in the output: O may condition on fewer gold bytes than
  Bolmo and predicts a multi-byte token). F and S each run on their own parse of the same text (prompt plus the gold bytes before the
  target token, `_decide` with that offset). Rows match by byte spans (`token_spans`, `patch_spans`, `row_map`); a Bolmo row's span is
  its patch's bytes, BOS (0, 0), and bytes after the last boundary are in no row. Unmatched O rows keep O's own head writes.

## The review's items and the coordinator's decisions, as applied

| Item | What the code does now |
|---|---|
| W1 | Part 2 carries F and the no-skill S at one row set per item: O's rows that match a row of F's parse and a row of S's (`o_input`'s `shared`). Items where that set holds under half of O's rows are dropped and counted (`items.part2_dropped`, with ids). Per item: the shared share, F's and S's own matched shares, the shared rows. Dry-run input: a skewed F whose parse differs on four 'z' prompts; those four are dropped. |
| C2 | Per item, whether O's deciding token (its last row) is in the shared set (`deciding_carried`). Part 2's table and frozen reading are printed for all items (`all_items`, `reading`) and again for the items whose deciding token is carried (`deciding_token_carried`, `reading_deciding_carried`). |
| C1 | Part 1's halves split by unit (`word_or_sentence`), each unit with all its items on one side, units in a seeded order, each into the half holding fewer items of those tasks; `split` asserts no unit on both sides and `items.part1_units_across_halves` records it. Dry-run input: units that recur across tasks; a split by item puts some on both sides. |
| C4 | Known answer 7: on part 1's test items every head set that holds all heads (top, bottom and the three random series at 256) equals the all-heads readout exactly (`all_heads_gap`, `all_heads_gate`); a failure stops before part 2. Dry-run input: a record 1e-7 off. |
| C3 | Beside the top 16: the same 16 heads carried from the donor's run on another item of the same task (seeded), rows aligned from the deciding row backward, rows beyond the shorter run left as the host's (`top16_another_item`, labelled "another item, rows aligned from the end"); no reading depends on it. One forward per test item and donor. Dry-run input: on the fake whose head inputs depend on the item, another item's heads read differently from the item's own; on the planted fake (inputs the same for every item) it reads as the top 16. |

The review's N items are not applied (the coordinator listed W1, C1 to C4). N3 is stated in part 2's output (`norm_gains`: the donor's
norm gains are not carried).

## Parts

- **Part 1** (host S; donors F and S + P0): fit and test halves stratified by task (seeded). Fit: scores, the fixed order, single-head
  carries of the top 32. Test: the top k, k in 1, 2, 4, …, 256; k random heads under three seeds (one fixed permutation per seed, nested);
  the bottom k. Reported: absolute readouts with 95% bootstrap intervals (host, donor, all heads, every k, controls); shares of the
  all-heads change and of the donor's advantage (each read only when its denominator's interval lies above 0); the smallest k reaching
  0.5 and 0.8 of the all-heads change; the top 16 heads with fit scores and single-head carries; F's and P0's top 16 overlap against the
  hypergeometric tail (expected 1). Frozen reading (`head_reading`): printed only when the all-heads change has its interval above 0;
  "a small set of heads carries it" when the top 16 reach 0.8 of the all-heads change and every random-16 readout interval lies below the
  top 16's; "spread" when the top 64 stay below 0.8; else "partly".
- **Part 2** (host O untouched; donor F): word-level tasks by name (`contains_word`, `ins_word`, `del_word`, `sub_word`, `swap_word`);
  items F answers (stored rows) and O does not (O's `token_decode`, run here, rows saved to `o_rows.parquet`) and whose shared row set
  holds at least half of O's rows, round robin over tasks, seeded, up to 48. Carried at the shared rows (W1): all 256 of F's heads; the top k of F's part-1 order, unchanged; three random-k sets. Donor S
  (all heads) is the no-skill control; O + P0 alone (P0 applied to O's body after the check that S's body equals O's) is the in-host
  LoRA comparison, read last by loading O + P0 into O's own object. Frozen reading (`o_reading`): "F's attention writes raise the token
  model" when F's all-heads change over O has its interval above 0 and above donor S's interval; printed beside O + P0's change and the
  share of items whose pick becomes the gold token for each; the top-k curve with part 1's sentence rule.

## Known answers (each a stop that saves and exits non-zero)

| # | check | line | where measured |
|---|---|---|---|
| 1 | head writes sum to o_proj's output (relative, float64, all layers stacked) and o_proj's output is the norm's input | 1e-5; 0 | tails_2 same-kind gate 5e-7 to 7e-7 |
| 2 | the empty set leaves S; S's own heads into S leave S | exactly 0 | tails_2 gates 2, 3: exactly 0 |
| 3 | all heads against tails_2's attention-output replacement | 1e-3 | tails_2: two orders up to 2.2e-4 |
| 4 | all heads, host and donor against tails_2's stored per-item readouts (`readout_attn`, `readout_host`, `readout_donor`), every item, both donors | 1e-3 | given by the coordinator |
| 5a | O's `token_decode` on 20 published items equals its stored rows (`o_transfer_1`'s `otransfer_O.parquet`) byte for byte | 0 differing | rand_1: 50 of 50, `same_generated` 1.0 |
| 5b | O's heads into O at matched rows (every row matches) leave O | exactly 0 | tails_2 gate 3's kind |
| 6 | the gradient pass's log-odds against the clean readout, part A's items | 1e-3 | tails_2 gate 8: up to 3.3e-4 |
| 7 | every head set holding all heads against the all-heads readout, part 1's test items | exactly 0 | the same set through the same code path |
| — | S + P0's state root against the commit's recorded root | equal | tails_2 N1 |

Every line here is a measured or given one, so the "stop only above 1e-2 where a line is unmeasured" clause is not used. Known answer 1's
relative error is taken over all layers stacked, because a layer whose attention writes nothing (on the fakes) gives 0/0 alone.

## What the design or the code qualifies

1. `GRAFT.md` item 10 also lists "the same k heads taken from the donor's run on another prompt" (the mismatched-donor control the
   `tails_2` journal entry says is owed for any ranked subset) and a leave-one-out ranking. The coordinator's design has neither; its
   guard is that the head set is fixed on a fit half and counted on held-out items with no per-item choice, beside random and bottom k.
   Not built here.
2. Part 2's rows: O's rows are tokens, F's and S's are patches; only rows whose span matches a row of both parses carry, plus BOS. Where
   O's deciding row is not in that set, the donors' heads reach O's answer only through O's own attention to earlier carried rows; such
   items are counted and read apart (C2).
3. The hybrid's arithmetic is tails_2's (same `fix`), so its float32 two-order gap is the same kind as tails_2's gate 7.

## What a fake cannot show, and the first-run check that covers it

| Not shown by a fake | First GPU run |
|---|---|
| the real head layout and no bias | known answer 1 on all four models |
| the hybrid at 256 real heads equals tails_2's replacement, and reproduces its stored readouts | known answers 3 and 4 |
| O's decodes repeat on this hardware | known answer 5a |
| the train-mode backward reads the same logits | known answer 6 |
| how many O rows match F's patches on real text | `part2.matched_rows` |
| whether the ranking's concentration is real or an artefact of the gradient's support | the test half, random and bottom k |

## Sizing (assumed; `plan` is written before part A)

Item choice: 96 parses of S (about 3 passes each), about 60 O decodes for part 2 (and F's and S's parses of every O-wrong item, for the
shared rows) plus 20 decodes for known answer 5a. Part A: about 340 forwards and 6 backward passes. Part 1: 48 fit items × 32 single-head
carries = 1,536, and 48 test items × (9 k × 5 sets + 1 another-item read) = 2,208 forwards; 48 backward passes. Part 2: 48 items × about 48 (two parses, three reads, 9 top-k, 27 random-k, S's all heads, O + P0) = about 2,300.
About 6,500 forwards, about 55 backward passes and about 80 decodes; at an assumed 0.1 s, 0.3 s and 0.3 s, about 12 GPU-minutes plus
loading four models (tails_2 measured 0.066 s per forward, which would give about 8). Memory: S, F, S + P0 and O on the GPU (about 22 GB,
tails_2's peak 22.8 GB) plus the 96 stored donor head inputs (about 2 GB); host: S's and O's CPU states and O + P0's changed tensors
(about 16 GB beyond tails_2's 16.3 GB peak at most).

## Launch (checked with `BG_DRY=1`, nothing launched)

`BG_LOG=<log> bash infra/aws_pg/bg_launch.sh 60 120 infra.aws_pg.jobs.bytegraft_heads --type g6e.2xlarge,g6e.4xlarge --weights models--allenai--Bolmo-1B-Stage1,models--allenai--Bolmo-1B,models--allenai--OLMo-2-0425-1B,models--allenai--dolma2-tokenizer --s3-prefix results/bytegraft/heads/heads_1 --args " --out /work/out --dev s3://pg-lineage-769063704696/results/bytegraft/bank/smoke_7/season_1/dev.jsonl --published s3://pg-lineage-769063704696/results/bytegraft/bank/smoke_7/season_1/published.jsonl --rows-s s3://pg-lineage-769063704696/results/bytegraft/explore/explore_pre_3/out/S_dev/items.parquet --rows-f s3://pg-lineage-769063704696/results/bytegraft/explore/explore_pre_3/out/F_dev/items.parquet --rows-o s3://pg-lineage-769063704696/results/bytegraft/o_transfer/o_transfer_1/out/otransfer_O.parquet --tails s3://pg-lineage-769063704696/results/bytegraft/tails/tails_2/out/partC_items.jsonl --p0 s3://pg-lineage-769063704696/results/bytegraft/explore/m1m_lora_lr1e-4_1/out/commits/1/"`

## Outputs

`metrics.json` steps: models, o_known, items, plan, part_a_progress, part_a, part1_<donor>_fit, part1_<donor>_progress, part1_<donor>,
overlap_top16, part2_progress, part2, summary. `part1_items.jsonl` (donor × test item: every k, random and bottom readout, picks, flips),
`part2_items.jsonl` (item: matched shares, O alone, F and S all heads, top k, random k, O + P0), `o_rows.parquet` (O's dev decodes).

## Tests (`bytegraft_dryrun_heads.py`, 46 checks: helpers 13, known answers 15, job runs 18; all pass)

Fakes: `HeadsAttention` (16 heads of dimension 2 at the fakes' width 8, so 256 heads), `HeadsBody` (reordered norm), `build_layers`
(no module writes coordinate 0; skill heads write a coordinate only the head reads; a bias head keeps the attention norm out of its eps
regime), `HeadsBolmo` modes "two" (exactly two heads differ), "spread" (fifteen heads per layer each write a little), "none" (F equals S),
"cross" (other heads write too; the skill sits in the value projection, so F's head inputs differ from S's), with SCALE (the attention's
output is 1.1 × o_proj's) and SHIFT (train-mode logits × 1.01); `HeadsToken` (O: S's body on byte tokens, a readout that averages the
answer coordinate over rows, greedy `generate`). Unit tests: spans, row maps, `at_rows`, `events`, the split, both readings and their
branches, the hypergeometric tail; known answers 1, 2, 3, 5b with registered failing inputs (an attention whose output is not o_proj's;
an empty set read as every head; the write difference with its sign flipped, the donor's head input taken from the hybrid run, the
correction after the norm; O's rows one off); the ranking on the two-head pair. Job runs: the two-head pair (the order puts the two heads
first on the fit half, k = 2 reaches the all-heads change on the test half, random 2 do not, "a small set"; F raises O at matched rows,
S does not, O + P0 does); the spread pair ("spread"); the no-skill donor (part 1 "not read", part 2 "do not raise"); one run per stop:
known answers 1, 4 (a stored readout 0.01 off), 5a (a stored O row changed), 6, and a recorded root that differs.
