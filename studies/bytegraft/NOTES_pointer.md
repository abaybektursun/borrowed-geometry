# pointer_1: notes for a reviewer (2026-11-10, after `review_2026-11-10_pointer.md`)

Job `infra/aws_pg/jobs/bytegraft_pointer.py`; known answers `test_pointer` in `bytegraft_dryrun_core.py` (fakes `PointerBolmo`, `PointerToken`).
Three lines. Conventional: label units by top-activating text, or train a full alignment map on a corpus. Doing it: no. Intention: set
"which word to edit" by an interchange within F, S + P0 and O + P0, then move it between them with no map. The ceiling (every body row
from the operand to the last prompt row replaced at the input) is the most a body-row replacement can do: if it is low in F, the
variable reaches the answer mostly around the body, through the decoder's bytes, and the next step is the decoder's side.

**Hooks** (`Interchange`): a pre-hook on body layer 0 ("input") and a forward hook per body layer (its output). Bolmo (`modeling_bolmo.py`,
md5 d09585a7) :974-976, :1115-1124, :355, input the pooled patch embedding (:761-767); O (4.57.3 `modeling_olmo2.py`, md5 d7bb61b3) :323-385.
**Prompt calls only.** Bolmo's prefill runs the body on every patch ending at or before C-2 (:1284-1297, :1363-1373); the next forward
runs it on the C-1 patch only if the forced step chose a boundary (:1377-1397, :670-674, :1102); O's prefill holds every prompt token
(`generation/utils.py:2775-2785`), then one token per forward (:449-481). Puts are written only while at most one step is logged (Bolmo)
or on the first call (O), so a row index that became an answer patch is never written; the first call must hold every row so far and
each later call one row, and a (point, row) written twice raises. Later rows and layers are computed from the changed values and cached.
**Rows** by byte spans: Bolmo from its own `decode`'s parse (`bolmo_spans`), O from `token_byte_map` (`token_spans`); within a model the
two prompts must have as many rows, each end at the same place against the operand (`tag`); between models, equal spans.

**Reading.** In Bolmo a replacement of body rows changes the body rows from that point up, later rows through attention, the patch
signal the decoder adds at each byte and the boundary bits; it does not change the encoder's byte states, the prompt's patch
boundaries, the decoder's direct input from the base's bytes or its memory of the operand's bytes (:655-661, :729-741, :890, :1134-1140).
So "follows the source" is strong evidence that the replaced rows carry the variable, and "stays" is not evidence that they do not. Every
Bolmo cell is printed beside its model's ceiling. "input" is an encoder state in Bolmo and a token embedding in O.

**Known answers, per model, O + P0 first.** All: the base's own rows written back at every site row and point must stay (stop if below
0.95). O + P0 also: the operand's rows at the input must follow (0.95), and its ceiling must equal that; w1, w2, last, control at the input
must follow 0. S + P0 and F: no operand gate; the ceiling is measured, with a floor of 0.25 fixed before the run below which their stays
do not count as absence. A model that fails stops alone; the job writes everything and exits non-zero at the end.
**Halves.** Fit: part 1, the ceiling, part 2's cell and directions, part 3 (on the host's part-1 pairs, each cell beside the host's own
on the same pairs). Test: part 2's reads (full row, PCA, three random, and a control matched on k and moved energy: per row, k rows
holding exactly the share of t − x the PCA moves, the first along t − x itself, the rest random and orthogonal to it; moved share per
run), part 4 (beside the host's own full row). Every share has a 95% interval (bootstrap over sentences); cells under 10 pairs print
"too few pairs". The alignment check reads only prompts whose last-line rows all match, with the matched-row share beside it.

**A fake cannot show** the size of Bolmo's byte path (the fakes' rows depend only on their text; `byte_path` only stands in), how often
the C-1 bit flips, bit-exact prefill repeats, span agreement on real text, rates, or whether O's `generate` compiles (static cache);
`build_pairs` on the real dev file gave 360 pairs, none refused.

**Launch** (pinned launch worktree, fresh prefix):
`BG_LOG=<log> bash infra/aws_pg/bg_launch.sh 60 120 infra.aws_pg.jobs.bytegraft_pointer --type g6e.4xlarge --weights models--allenai--Bolmo-1B-Stage1,models--allenai--Bolmo-1B,models--allenai--OLMo-2-0425-1B,models--allenai--dolma2-tokenizer --s3-prefix results/bytegraft/pointer/pointer_1 --args " --out /work/out --dev s3://pg-lineage-769063704696/results/bytegraft/bank/smoke_7/season_1/dev.jsonl --p0 s3://pg-lineage-769063704696/results/bytegraft/explore/m1m_lora_lr1e-4_1/out/commits/1/"`

**Cost (assumed; `plan` records measured rates).** 9 points; pairs per task 8 (part 1), 5 (parts 2, 3, 4): about 5,600 Bolmo decodes at
0.56 s and 2,450 O decodes at 0.23 s (look2's rates scaled linearly to 41.7 answer bytes): about 62 GPU-minutes; `--n1 6`, about 55.
One process; a split per model, then per host from stored donor rows, could use four (look2 `throughput` 8.69 against 4.48 items/s).
