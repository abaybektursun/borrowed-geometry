# bench_1: notes for a reviewer (2026-11-10, before review; nothing launched)

Server `infra/aws_pg/jobs/bytegraft_bench.py`; client and transport `infra/pg/bytegraft_bench_client.py`; first question
`studies/bytegraft/bench/q_pointer1_repro.py` (59 lines); dry run `infra/aws_pg/jobs/bytegraft_dryrun_bench.py`. Forward code read:
`modeling_bolmo.py` md5 d09585a7 (the reviewed file, `bytegraft_probe.MODELING_MD5`); O as in `NOTES_pointer.md` (transformers 4.57.3).

## The step's three lines

1. Conventional version: none; this is how an activation server behind agent harnesses is built.
2. Doing it: yes, as infrastructure. Measured on 2026-11-10: each new question cost a new job file, about 35 minutes to build, 11 to 21 to
   review and 10 to 16 to fix, and the GPU ran 12 of 66 minutes.
3. Intention: the time from a question to its answer falls from about 90 minutes to about 10, and several agents can ask questions of one
   GPU. It failed if a question still needs a new job file, or if a result differs from what a full job gives.

## What runs

S, S + P0, F (Bolmo), O + P0 and O (token), fp32, all on the GPU at once (`load_models`, bytegraft_bench.py:445). S + P0 and O + P0 are
P0 applied on the CPU (`bytegraft_models.apply`) after `check_body` (bytegraft_look2.py:359), as pointer_1 did. The server lists
`<root>/in/` every 2 s and serves one request at a time, oldest first (`Bench.loop`, :420); `in/stop.json` ends it after the requests
listed before it; 1,200 s with no request ends it. A failed request writes its traceback into its result and the server exits non-zero.
Each result: `commit` (PG_GIT_SHA), `state_roots` (five), `request` as received, `seconds`, `results` (one per operation), `arrays` (npz
names and shapes). `metrics.json` after every request: `served`, `seconds`, `last_request`, `status`, `known`, `memory`.

## The operations, what each wraps, the forward lines each rests on

| operation | server | reviewed function it wraps | forward code |
|---|---|---|---|
| `spans` | `Bench.spans` :281, `prompt_parse` :272 | `bytegraft_pointer.bolmo_spans` :171 on a one-byte `bytegraft_score.run_decode` :175; `token_spans` :182 on O | prompt rows of Bolmo: the predictor's mask to C-2 and the forced step's bit at C-1, `modeling_bolmo.py:1284-1297, :1383-1397` |
| `decode` | `Bench.decode` :286, `run_decode` :258 | `bytegraft_pointer.decode` :300-313 with `Hooks` (:92) in place of `Interchange` (:242); `run_decode` :175, `token_decode` :271 | body calls: prefill on patches to C-2 (:1363-1373), the C-1 patch on the first cached step only when the forced step set a boundary (:670-674, :1102, :1377-1397); O: `generation/utils.py:2775-2785` (prefill), `:449-481` (one token per step) |
| `readout` | `Bench.readout` :306 | `bytegraft_lib._decide` :1276 (the parse, teacher-forced), `_forward` :1065, `_row` :1368, `_gold_logodds` :2243, `_first_byte` :1386; connector_1's write at the deciding row, `forward_at` (bytegraft_connector.py:205) | the decoder reads body patch cumsum(z) − 1 at each byte (:855-861), so the last input byte reads the last row; a plain forward runs the body once on every patch (:1115-1124), the left-pad shuffle (:1107-1111, :1126-1130) moves nothing at batch 1 |
| `capture` | `keep` :252, `capture_spec` :239 | `Interchange.grab` (bytegraft_pointer.py:271-275); encoder: `bytegraft_connector.Capture` :113 | point "input" is the pooled patch embedding after `out_projection` (:761-767); "L" is body layer L's output (:974-976, :1115-1124); the encoder's per-byte state is `h` (:740-741, returned :772), hooked through `__call__` at :1050 (the predictor calls `local_encoder.forward` directly, :1014, so the hook fires once per plain forward) |
| edits | `Bench.edits` :203, `Hooks._at` :100 | `Interchange` puts (bytegraft_pointer.py:258-276): replace = (v, None); set_coord = (t·u, u) gives x + ((t·u − x)·u) u = x + (t − x·u) u for a unit u; add is the one new write | as decode and readout |

- **Prompt rows only in `decode`** (pointer_1's rule): writes happen on the prompt's body calls (`Interchange.prompt`); after the decode
  every requested (point, row) must be in `applied`, else the request fails. Captures in `decode` must be below `prompt_rows`.
- **Any row in `readout`** (the coordinator's clarification of 2026-11-10): the whole text is one forward; rows below `rows` may be written
  or captured, the deciding row (`deciding_row`, the last) included. The parse is `_decide`'s, built with no edit and held fixed under
  the edits, as connector_1 did; `parse_flips` lists the bits from C-1 on that the edited forward's logits would set otherwise.
- **The encoder is captured in `readout` only.** In `decode` it runs cached: the prefill on bytes 0 to C-2, then one byte per step
  (:709-727, :1294-1297), so a prompt's states would be stitched from two calls. Positions are text byte offsets (id position − 1).
- **`readout` is Bolmo only.** O predicts tokens; no reviewed function reads a byte's folded log-odds or boundary bits from it.
- **`gold_prob` on O is `[]`**: `token_decode` reads none.

## Known answers at start (decided before review; each failure saves `metrics.json` and exits non-zero; the first failure stops)

| | what | line | registered failing input in the dry run |
|---|---|---|---|
| a | five state roots; S + P0's equals the commit's (`commits.jsonl`, as connector_1 reads it, bytegraft_connector.py:666-668); S + P0 and O + P0 hold P0 applied; S's body equals O's, 176 tensors; modeling md5; fp32 | all checks true | a wrong commit root; O with one body entry moved (`bench_core_body`) |
| b | stored decodes byte for byte: 20 dev ids common to `F_dev`, `S_dev` and the P0 commit's `items.parquet`, evenly spaced; 20 of `otransfer_O.parquet`; `bytegraft_rand.read_stored` :120, `known_check` :128 | 0 differing `generated` | one stored F text one byte longer |
| c | every prompt row but BOS captured at input, 9 and 15, then written back by `replace` in one decode; 8 prompts per model, all five models | 8 of 8 stay | `bench_core_jitter`: S redraws an offset carried by BOS in every run (pointer_1's failing input) |
| d | pointer_1 part 1 through the operations: the first 8 stored F runs at point 9, sites w1 and w2 (`spans`, `pointer.sites` :203, `capture`, `replace`) | 8 of 8 texts equal | one stored text changed |
| e | own deciding row written back by `readout` at all 17 points, at C49's byte (`_c49` :1140); 8 prompts per Bolmo model | top byte equal and \|Δ log-odds\| ≤ 1e-4, 8 of 8 | `bench_core_fjitter`: F's plain forward redraws its offset |

(c) leaves BOS unwritten: with every row written, a run becomes a copy of the capture run and a state that differs between runs but is
carried by the rows is invisible. pointer_1's identity also wrote site rows and never BOS.

## What a fake cannot show, and what covers it

| not shown by a fake | covered by |
|---|---|
| Bolmo's real call shapes under `generate` (prefill to C-2, the C-1 patch on step 1), O's static cache | `Interchange`'s call-shape assertion on every body call, reviewed and run 6,204 times in pointer_1; (c) and (d) on all five models |
| bit-exact repeats of fp32 decodes and forwards on the L40S | (b), 0 differing; (e) records `max_abs_change` and `all_exact`; `repeat_max_abs_change` compares two plain readouts |
| that the real deciding row is the row the decoder reads | `_row`'s rule (:855-861), the `patch` assertion; (e) writes it back at every point |
| the 176 body tensors and the modeling file | (a), asserted only on `--core real` (the fakes have 16 body tensors and their own file) |
| S3 listing, LastModified order, the CLI on the instance | not covered by a known answer; `Bucket` is the CLI with explicit profile and region; the first real request is the test |
| host and GPU memory of five models | `metrics.json` `memory` after every request (`ru_maxrss_kb`, `gpu_max_allocated_gb`) |
| sizes of real prompts (patches, tokens) and so the size of (c)'s capture | measured in `known_c_capture/result.json` `arrays` |

## Memory (assumed; measured by the run)

Each model is about 1.48 billion numbers, 5.9 GB in fp32 (a whole Bolmo state on the CPU measured 5.9 GB in GPU smoke test 1). Five on
the GPU: about 30 GB of the L40S's 48 GB, plus activations at batch 1. Host: one model at a time passes through the CPU in
`from_pretrained`; S's and O's CPU states (11.8 GB) are held while P0 is applied and the roots are taken, then freed; each later root takes
a 5.9 GB copy for its hash. Expected peak about 25 GB with the process, inside g6e.2xlarge's 64 GB, so plain O stays. (c)'s capture npz
on real prompts is about 300 MB (40 prompts × 3 points × a few hundred rows × 8 KB; assumed), written once and synced to S3.

## Launch (checked with BG_DRY=1, exit 0, nothing launched)

```bash
BG_LOG=<log> bash infra/aws_pg/bg_launch.sh 60 120 infra.aws_pg.jobs.bytegraft_bench --type g6e.2xlarge,g6e.4xlarge \
  --weights models--allenai--Bolmo-1B-Stage1,models--allenai--Bolmo-1B,models--allenai--OLMo-2-0425-1B,models--allenai--dolma2-tokenizer \
  --s3-prefix results/bytegraft/bench/bench_1 --args " --out /work/out --root s3://pg-lineage-769063704696/results/bytegraft/bench/bench_1 --p0 s3://pg-lineage-769063704696/results/bytegraft/explore/m1m_lora_lr1e-4_1/out/commits/1/ --known F=s3://pg-lineage-769063704696/results/bytegraft/explore/explore_pre_3/out/F_dev/items.parquet --known S=s3://pg-lineage-769063704696/results/bytegraft/explore/explore_pre_3/out/S_dev/items.parquet --known S+P0=s3://pg-lineage-769063704696/results/bytegraft/explore/m1m_lora_lr1e-4_1/out/commits/1/items.parquet --known O=s3://pg-lineage-769063704696/results/bytegraft/o_transfer/o_transfer_1/out/otransfer_O.parquet --pointer s3://pg-lineage-769063704696/results/bytegraft/pointer/pointer_1/out"
```

`--root` is the same prefix as `--s3-prefix`, so the server's results and run_job.sh's sync of `/work/out` land in one `out/`. Start-up
(assumed): about 3 minutes of loading, 1 to 2 of state roots, about 2 of known answers. While idle the server's own clock decides: the
lease may count its polling CPU as progress, and the 1,200 s idle limit ends the job either way.

## A session from the laptop

1. Launch with the command above (a fresh `--s3-prefix` and `--root` per session).
2. `from infra.pg.bytegraft_bench_client import session; c = session("s3://pg-lineage-769063704696/results/bytegraft/bench/bench_1")`.
3. `r = c.ask([{"op": "readout", "model": "F", "prompt": p, "gold": g, "j": 3}], tensors=None)`; the first ask waits through start-up.
4. Read `r["results"]` and `r["arrays"]`; refer to an earlier result's vectors as `{"result": r["request_id"], "key": "0.15"}`.
5. `c.stop()` (or 20 minutes without a request); run_job.sh syncs `out/` and the instance ends.

## Dry run

`PYTHONPATH=. <python> -m infra.aws_pg.jobs.bytegraft_dryrun_bench --out <dir>`: BYTEGRAFT_DRYRUN_BENCH_OK, 60 checks, about 45 s. It runs
pointer_1's own job on the bench fakes to make the stored runs (d) and the question script read, then: every operation, each edit kind's
failing inputs (a row written twice, a vector of the wrong width, a u that is not a unit vector, an edit on an answer row in `decode`, a
row past the forward in `readout`), the decode wrapper against `bytegraft_pointer.decode` on the same put, the readout against `_decide`
read directly, the known answers and their failing inputs, oldest-first order, stop.json, the idle limit, a failed request, and the
server as a process with the client and `q_pointer1_repro.py` (12 of 12; 11 of 12 on a changed stored text).

## Left out of version 1, and what the code shows

- No MLP-level operations, no between-model operation: a script moves rows between models with two `spans` calls and pointer_1's rule
  (rows with equal byte spans, `Job.donor_rows`, bytegraft_pointer.py:617).
- `add` needs a write `Interchange` cannot express (x + v depends on x), so `Hooks` subclasses it and the server carries a copy of
  `bytegraft_pointer.decode` with `Hooks`; the dry run shows the copy equal to the original on the same put.
- One failed request stops the server for every agent of the session (the rule as given); a typo costs a restart (about 7 minutes,
  assumed).
- The S3 transport goes through the aws CLI on both sides (the bytegraft job venv is not known to hold boto3); each poll costs one or
  two CLI calls.
