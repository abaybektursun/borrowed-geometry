# pointer_1: notes for a reviewer (2026-11-10)

Job `infra/aws_pg/jobs/bytegraft_pointer.py`; known answers `test_pointer` in `bytegraft_dryrun_core.py` (fakes `PointerBolmo`, `PointerToken`).
Three lines. Conventional: label units by top-activating text, or train a full alignment map on a corpus. Doing it: no. Intention: set
"which word to edit" by an interchange within F, S + P0 and O + P0, then move it between them with no map.

**Where the hooks read and write** (`Interchange`): a forward pre-hook on body layer 0 (point "input") and a forward hook on each body layer
(point l, its output). Bolmo (`modeling_bolmo.py`, md5 d09585a7): `model.model.layers` (:974-976), called with the stream first in
:1115-1124, returning a tensor (:355); the input is the pooled patch embedding (:761-767). O (transformers 4.57.3 `modeling_olmo2.py`, md5
d7bb61b3): `model.model.layers` (:323-325), called in :376-385, returning a tensor (:258); the input is `embed_tokens` (:350, :373). A row
is set to the stored vector, or only its projection on orthonormal rows B is replaced: x + ((t − x)Bᵀ)B.

**Prompt forward only.** Hooks write only prompt rows. Bolmo's `generate` predicts boundaries on the whole prompt (:1284-1288), rolls the
last byte back (:1294-1297), and its first forward runs the body once on every patch ending at or before C-2 (:1363-1373; positions from
the DynamicCache, :1058-1068). The next forward (forced byte C-1) runs the body on one row, the patch ending at C-1, only if the forced
step chose a boundary (:1377-1397, :670-674, :1102); later forwards add answer patches. On O the prefill holds every prompt token
(`generation/utils.py:2775-2785`), then one token per forward (:449-481). A call's n rows are rows R−n to R−1, R the rows of the parse so
far (Bolmo: `bytegraft_lib._Trail`; O: prompt tokens plus one per call). Later rows, and later layers at a changed row, are computed from
the changed values in that forward and kept in the KV cache, as is Bolmo's decoder state over the prompt bytes (:866-878); then as usual.

**Rows and byte spans.** Bolmo: the parse of the run's own `decode` (`make_row` "boundaries" up to C-1); row 0 is BOS [0, 0), row r runs
from the byte after the previous boundary through its own (`bolmo_spans`; depool :856). O: token bytes from `token_byte_map`, which must
spell the prompt (`token_spans`). Within a model a pair counts only when its two prompts have as many rows and every row's two ends sit at
the same place against the operand (`tag`): source row r is base row r shifted by the operand's length difference. Between models a host
row takes the donor's row with the same byte span on the source prompt; a site with a row that has none is left out and counted.

**Decoding.** The base prompt is decoded by `bytegraft_score.run_decode` (Bolmo; F32, batch 1) or `token_decode` (O) to the longer gold's
length, and its first bytes are compared with both golds: follow, stay, other (no pair's golds are prefixes of each other).

**What a fake cannot show.** (1) Whether Bolmo's byte-level parts carry the operand outside the body rows: the fakes' rows depend only on
their own text, so "operand rows at the input follow" is exact there and on O, not on S and F, whose encoder is an mLSTM over bytes with
subword embeddings (:655-661, :729-741) and whose decoder reads the base's byte states (:890, :1134-1140); `--stop-share 0.95` may stop the
job on S or F for that reason. (2) How often a change in the prefill flips the forced bit at C-1 (`not_applied` counts a missed row).
(3) Bit-exact repeats of a prefill on the GPU, which the identity write (the base's own rows written back) assumes. (4) How well the
parse's spans match O's tokens on real text (`align` measures it). (5) PCA directions are not DAS: a miss at small k does not show the
variable is spread; GRAFT.md's randomly initialized F is not in this job.

**Launch** (from a launch worktree pinned at the commit; fresh prefix):
`BG_LOG=<log> bash infra/aws_pg/bg_launch.sh 60 120 infra.aws_pg.jobs.bytegraft_pointer --type g6e.4xlarge --weights models--allenai--Bolmo-1B-Stage1,models--allenai--Bolmo-1B,models--allenai--OLMo-2-0425-1B,models--allenai--dolma2-tokenizer --s3-prefix results/bytegraft/pointer/pointer_1 --args " --out /work/out --dev s3://pg-lineage-769063704696/results/bytegraft/bank/smoke_7/season_1/dev.jsonl --p0 s3://pg-lineage-769063704696/results/bytegraft/explore/m1m_lora_lr1e-4_1/out/commits/1/"`

**Cost (assumed; the job's `plan` step records measured rates).** 360 pairs (60 sentences per task), every second layer (9 points), pairs
per task capped at 8 (part 1), 5 (part 2), 5 (parts 3, 4): about 5,300 Bolmo decodes at 0.45 s (look2's 0.22 s at 16.4 answer bytes,
scaled to 41.7) and 2,400 O decodes at 0.17 s, about 47 GPU-minutes; all 17 points, about 76. One process; split per model and then per
host from stored donor rows it could use four (look2 `throughput`: 8.69 against 4.48 items/s); not built.
