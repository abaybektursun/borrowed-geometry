# bench_1: notes for a reviewer (2026-11-10, after `review_2026-11-10_bench.md` and its second read; nothing launched)

Server `infra/aws_pg/jobs/bytegraft_bench.py`; client and transport `infra/pg/bytegraft_bench_client.py`; first question
`studies/bytegraft/bench/q_pointer1_repro.py` (59 lines); dry run `infra/aws_pg/jobs/bytegraft_dryrun_bench.py`. Forward code read:
`modeling_bolmo.py` md5 d09585a7 (the reviewed file, `bytegraft_probe.MODELING_MD5`); O as in `NOTES_pointer.md` and
`NOTES_connector_o.md` (transformers 4.57.3).

## The step's three lines

1. Conventional version: none; this is how an activation server behind agent harnesses is built.
2. Doing it: yes, as infrastructure. Measured on 2026-11-10: each new question cost a new job file, about 35 minutes to build, 11 to 21 to
   review and 10 to 16 to fix, and the GPU ran 12 of 66 minutes.
3. Intention: the time from a question to its answer falls from about 90 minutes to about 10, and several agents can ask questions of one
   GPU. It failed if a question still needs a new job file, or if a result differs from what a full job gives.

## What runs

S, S + P0, F (Bolmo), O + P0 and O (token), fp32, all on the GPU at once (`load_models`, bytegraft_bench.py:627). S + P0 and O + P0 are
P0 applied on the CPU (`bytegraft_models.apply`) after `check_body` (bytegraft_look2.py:359), as pointer_1 did. The server lists
`<root>/in/` every 2 s and serves one request at a time, oldest first (`Bench.loop`, :599); `in/stop.json` ends it after the requests
listed before it; 1,200 s with no request ends it. A failed request writes its traceback into its result and the server exits non-zero.
Each result: `commit` (PG_GIT_SHA), `state_roots` (five), `request` as received, `seconds`, `results` (one per operation), `arrays` (the
npz's names and shapes). `metrics.json` after every request: `served`, `seconds`, `last_request`, `status`, `known`, `memory`.

**Transport after the review (W1, C1, C5, C7).** Result folders are written to `--results` (`/work/results`), outside `--out`, and `serve`
(:185) alone uploads them to `<root>/out/<rid>/`, the npz before the json; run_job.sh's 30 s upload of `/work/out` holds only
`metrics.json` (written to a temporary name and renamed), `alive` and the launcher's files, so it never writes the outbox. The client
(`read_result`, client:134) waits for `result.json`, then requires the npz to hold exactly the declared names and shapes (absent when
none are declared) and the echoed request to equal the one it sent; request ids are `r<ns>_<8 hex>` (`new_id`). Every poll rewrites
`out/alive`, which run_job.sh counts as progress, so the lease renews while the server lives and the 1,200 s idle limit ends it. `ask`
waits while the session lives: it raises when `STATUS` appears without the result, or when the newer of `heartbeat.jsonl` (run_job.sh,
every 30 s) and `out/alive` (uploaded with `--out` every 30 s) is older than `LIVE_S` (300 s; before either exists, counted from the call);
an optional `timeout` ends the wait sooner. Store listings use the S3 delimiter, so each is one level.

## The operations, what each wraps, the forward lines each rests on

| operation | server | reviewed function it wraps | forward code |
|---|---|---|---|
| `spans` | `Bench.spans` :325, `prompt_parse` :316 | `bytegraft_pointer.bolmo_spans` :171 on a one-byte `bytegraft_score.run_decode` :175; `token_spans` :182 on O | prompt rows of Bolmo: the predictor's mask to C-2 and the forced step's bit at C-1, `modeling_bolmo.py:1284-1297, :1383-1397` |
| `decode` | `Bench.decode` :330, `run_decode` :302 | `bytegraft_pointer.decode` :300-313 with `Hooks` (:106) in place of `Interchange` (:242); `run_decode` :175, `token_decode` :271 | body calls: prefill on patches to C-2 (:1363-1373), the C-1 patch on the first cached step only when the forced step set a boundary (:670-674, :1102, :1377-1397); O: `generation/utils.py:2775-2785` (prefill), `:449-481` (one token per step) |
| `readout`, Bolmo | `Bench.readout` :350 | `bytegraft_lib._decide` :1276, `_forward` :1065, `_row` :1368, `_gold_logodds` :2243, `_first_byte` :1386; connector_1's write at the deciding row, `forward_at` (bytegraft_connector.py:205) | the decoder reads body patch cumsum(z) − 1 at each byte (:855-861), so the last input byte reads the last row; a plain forward runs the body once on every patch (:1115-1124), the left-pad shuffle (:1107-1111, :1126-1130) moves nothing at batch 1 |
| `readout`, O and O + P0 | `Bench.readout_o` :384 | connector_O's `o_logits` (bytegraft_connector_o.py:104) and `o_readout` (:147), `tops` as `o_forwards` reads them (:119-120); reviewed in `review_2026-11-10_connector_o.md` | the input as `token_decode` feeds it (`bytegraft_score.py:275`); the deciding row is the last; point "15" is the last block's output, before the final norm and the head (`modeling_olmo2.py:376-387, 455`) |
| `capture` | `keep` :296, `capture_spec` :283 | `Interchange.grab` (bytegraft_pointer.py:272-275); encoder: `bytegraft_connector.Capture` :113 | point "input" is the pooled patch embedding after `out_projection` on Bolmo (:761-767), the token embedding on O; "L" is body layer L's output (:974-976, :1115-1124); the encoder's per-byte state is `h` (:740-741, returned :772), hooked through `__call__` at :1050 (the predictor calls `local_encoder.forward` directly, :1014) |
| edits | `Bench.edits` :247, `Hooks._at` :114 | `Interchange` puts (bytegraft_pointer.py:258-276): replace = (v, None); set_coord = (t·u, u) gives x + ((t·u − x)·u) u = x + (t − x·u) u for a unit u; add is the one new write | as decode and readout |

- **Prompt rows only in `decode`** (pointer_1's rule): writes happen on the prompt's body calls; after the decode every requested
  (point, row) must be in `applied`, else the request fails. Captures in `decode` must be below `prompt_rows`.
- **Any row in `readout`** (the coordinator's clarification of 2026-11-10): rows below `rows` may be written or captured, the deciding row
  (the last) included. On Bolmo the parse is `_decide`'s, built with no edit and held fixed under the edits, as connector_1 did;
  `parse_flips` lists the bits from C-1 on that the edited forward's logits would set otherwise.
- **The encoder is captured in `readout` on Bolmo only.** In `decode` it runs cached (prefill on bytes 0 to C-2, then one byte per step,
  :709-727, :1294-1297). Positions are text byte offsets (id position − 1).
- **`gold_prob` on O is `[]`**: `token_decode` reads none.

## Known answers at start (each failure saves `metrics.json` and exits non-zero; the first failure stops)

| | what | line | registered failing input in the dry run |
|---|---|---|---|
| a | five state roots; S + P0's equals the commit's (`commits.jsonl`, as connector_1 reads it, bytegraft_connector.py:666-668); S + P0 and O + P0 hold P0 applied; S's body equals O's, 176 tensors; modeling md5; fp32; the commit is not `-dirty` (C4) | all checks true | a wrong commit root; O with one body entry moved; PG_GIT_SHA ending in `-dirty` |
| b | stored decodes byte for byte: 20 dev ids common to `F_dev`, `S_dev` and the P0 commit's `items.parquet`, evenly spaced; 20 of `otransfer_O.parquet`; `bytegraft_rand.read_stored` :120, `known_check` :128 (its `items_match` holds by construction; `same_generated` is the test) | 0 differing `generated` | one stored F text one byte longer |
| c | every prompt row but BOS captured at input, 9 and 15, then written back by `replace` in one decode; 8 prompts per model, all five | 8 of 8 stay | S redraws an offset carried by BOS in every run (pointer_1's failing input) |
| d | pointer_1 part 1 through the operations: the first 8 stored F runs at point 9, sites w1 and w2 | 8 of 8 texts equal | one stored text changed |
| e | own deciding row written back by `readout` at all 17 points, 8 prompts per model, all five (Bolmo at C49's byte, `_c49` :1140; O at the gold's first token; both read at the last prompt row) | top equal, log-odds change exactly 0.0, repeat difference exactly 0.0 (item 5; not loosened in advance) | F's plain forward redraws its offset; the same on O |
| f | `readout` against generation (C2), 8 prompts per model. Bolmo: one readout at the gold's last byte gives `tops`, the bits and their margins (`top_margins` from `_margins`, `bit_margins`); against (b)'s decodes up to the first wrong byte by connector_1's `against` (bytegraft_connector.py:294); `tf_mismatches` lists every disagreement with its logit margin (a byte: top minus runner-up; a bit: the gap between the byte's two classes at the row before), checked against `against`'s counts. O and O + P0: `tops` against `token_decode` by token id, the fed ids recorded by connector_O's `TokenLetterWrite` with no vector (bytegraft_connector_o.py:162), by its `against` (:194) | Bolmo (`f_verdict`): at least 0.99 of bytes and of bits (the value connector_1 measured) and no disagreement with a margin above 1.0; O: all tokens (connector_O's line) | F's forward writes capitals where its `generate` does not; the same on O; synthetic counts: 0.995 with one margin of 1.5, and 0.98 with near-ties |
| g | `add` and `set_coord` on every model (C3, C8), at the body's input. Pairs: (c)'s prompt k and the next (cyclically, 8 pairs); x the first's last prompt row, v the second's row farthest from x. `replace` with v on every pair; the first pair whose text it changes is used (power). On it: replace v again, add v − x, set_coord along (v − x)/‖v − x‖ to x·u + ‖v − x‖; add 0, set_coord to x·u | power on some pair; replace repeats; the three writes of v give one text; the two writes of x give the plain text (exact text) | an add marked written that adds nothing; every write marked written and none made (no power on any pair) |

(c) and (e) cannot see a row label shifted the same way in capture and write; (d) and (f) can. (g) requires that `replace` changes the
text on its pair, so a write that does nothing cannot pass it. The repeat difference in (e) is the measured value the review's N1
asks for; if it is not 0.0 on the GPU the server stops and reports it.

## What a fake cannot show, and what covers it

| not shown by a fake | covered by |
|---|---|
| Bolmo's real call shapes under `generate`, O's cache | `Interchange`'s call-shape assertion on every body call (pointer_1, 6,204 decodes); (c), (d), (g) on all five models |
| bit-exact repeats of fp32 decodes and forwards on the L40S | (b), 0 differing; (e) `repeat_max_abs_change` must be 0.0 |
| `readout`'s parse against `generate` on real prompts | (f) |
| the real deciding row is the row the decoder reads | `_row`'s rule (:855-861), the `patch` assertion; (f) fixes the parse and so the row count; (e) writes it back |
| `add` and `set_coord` on the real models | (g) |
| the 176 body tensors and the modeling file | (a), asserted only on `--core real` |
| S3 listing order, the CLI on the instance, upload order under run_job.sh | the server is the outbox's only writer; the client checks declared arrays; the first real request is the test |
| host and GPU memory of five models | `metrics.json` `memory` after every request |
| the encoder capture's byte offsets on real prompts | not covered at start; a first-session check (capture byte k against a plain forward's `local_encoder` output at id k + 1) |

## Memory (assumed; measured by the run)

Each model is about 1.48 billion numbers, 5.9 GB in fp32. Five on the GPU: about 30 GB of the L40S's 48 GB, plus activations at batch 1.
Host: one model at a time passes through the CPU in `from_pretrained`; S's and O's CPU states (11.8 GB) are held while P0 is applied and
the roots are taken, then freed; each later root takes a 5.9 GB copy. Expected peak about 25 GB, inside g6e.2xlarge's 64 GB, so plain O
stays. (c)'s capture npz on real prompts is about 300 MB (assumed), uploaded once by the server.

## Launch (checked with BG_DRY=1, exit 0, nothing launched)

```bash
BG_LOG=<log> bash infra/aws_pg/bg_launch.sh 60 120 infra.aws_pg.jobs.bytegraft_bench --type g6e.2xlarge,g6e.4xlarge \
  --weights models--allenai--Bolmo-1B-Stage1,models--allenai--Bolmo-1B,models--allenai--OLMo-2-0425-1B,models--allenai--dolma2-tokenizer \
  --s3-prefix results/bytegraft/bench/bench_1 --args " --out /work/out --results /work/results --root s3://pg-lineage-769063704696/results/bytegraft/bench/bench_1 --p0 s3://pg-lineage-769063704696/results/bytegraft/explore/m1m_lora_lr1e-4_1/out/commits/1/ --known F=s3://pg-lineage-769063704696/results/bytegraft/explore/explore_pre_3/out/F_dev/items.parquet --known S=s3://pg-lineage-769063704696/results/bytegraft/explore/explore_pre_3/out/S_dev/items.parquet --known S+P0=s3://pg-lineage-769063704696/results/bytegraft/explore/m1m_lora_lr1e-4_1/out/commits/1/items.parquet --known O=s3://pg-lineage-769063704696/results/bytegraft/o_transfer/o_transfer_1/out/otransfer_O.parquet --pointer s3://pg-lineage-769063704696/results/bytegraft/pointer/pointer_1/out"
```

`--root` is the `--s3-prefix` (the session's in/ and out/). Launch from a clean commit (a `-dirty` PG_GIT_SHA stops at (a)). Start-up
(assumed): about 3 minutes of loading, 1 to 2 of state roots, 3 to 4 of known answers.

## A session from the laptop

1. Launch with the command above (a fresh `--s3-prefix` and `--root` per session).
2. `from infra.pg.bytegraft_bench_client import session; c = session("s3://pg-lineage-769063704696/results/bytegraft/bench/bench_1")`.
3. `r = c.ask([{"op": "readout", "model": "F", "prompt": p, "gold": g, "j": 3}])`; the first ask waits through start-up while
   `heartbeat.jsonl` stays fresh (ask after the launch returns: the instance writes it within about two minutes of booting).
4. Read `r["results"]` and `r["tensors"]`; refer to an earlier result's vectors as `{"result": r["request_id"], "key": "0.15"}`.
5. `c.stop()` (or 20 minutes without a request); run_job.sh syncs `out/` and the instance ends.

## Dry run

`PYTHONPATH=. <python> -m infra.aws_pg.jobs.bytegraft_dryrun_bench --out <dir>`: BYTEGRAFT_DRYRUN_BENCH_OK, 92 checks, about 40 s. It runs
pointer_1's own job on the bench fakes to make the stored runs (d) and the question script read. Fakes: pointer_1's `PointerBolmo` and
`PointerToken` with a plain forward each, connector_1's `ConnEncoder`, and on the token fake OLMo's `embed_tokens`, fed as HF's loop feeds
it. Checks: every operation (O's readout against `o_readout` on `o_logits` read directly; Bolmo's against `_decide`), each edit kind's
failing inputs, the decode copy against `bytegraft_pointer.decode`, the client's result checks (json without its npz, other shapes, a
request not echoed: each fails), unique ids, the client's liveness rule (a stale heartbeat raises at once, a fresh `out/alive` keeps it
waiting, a session that never shows life raises after `LIVE_S`, an explicit timeout), `alive` on every poll, (f)'s line on synthetic counts, `--results` inside `--out` refused, the known
answers a to g and each one's failing input, oldest-first order, stop.json, the idle limit, a failed request, and the server as a process
with the client and `q_pointer1_repro.py` (12 of 12; 11 of 12 on a changed stored text).

## Left out of version 1

- No MLP-level operations, no between-model operation: a script moves rows between models with two `spans` calls and pointer_1's rule
  (rows with equal byte spans, `Job.donor_rows`, bytegraft_pointer.py:617).
- `add` needs a write `Interchange` cannot express, so `Hooks` subclasses it and the server carries a copy of `bytegraft_pointer.decode`
  with `Hooks`; equal to the original on the fakes, and (d) checks it on the GPU (review N6).
- One failed request stops the server for every agent of the session (the rule as given).
- The review's N3 (time served, known-answer flags and input hashes in each result) and N4 (dtype of every parameter) are not done.
