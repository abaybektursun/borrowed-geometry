# Review of `bench_1` at commit 775d34f62 (2026-11-10)

The server may start after one fix (W1). The operations call the reviewed functions with unchanged semantics. Edits that do not apply
fail the request. The S3 scope is the session prefix. Memory counts hold. `q_pointer1_repro.py` is a faithful end-to-end known answer.
The one error is in the transport. run_job.sh's 30-second sync uploads the server's result folder independently of the server's own
npz-then-json upload. A client can then find `result.json` before `result.npz` and silently return a result with no arrays. Five C items
weaken what results can carry: the lease against the idle limit, no readout check against `generate`, `add` and `set_coord` untested on
the real models, a dirty commit accepted, and request ids that can collide.

Read (read only, nothing run, no dry run): in `/Users/abaybektursun/projects/interp_research-bytegraft-bench` at 775d34f62,
`infra/aws_pg/jobs/bytegraft_bench.py` (557 lines), `infra/pg/bytegraft_bench_client.py` (162), `studies/bytegraft/bench/
q_pointer1_repro.py` (59), `studies/bytegraft/NOTES_bench.md`, the check list of `bytegraft_dryrun_bench.py`, `infra/aws_pg/run_job.sh`
(lines 1-204, 300-356), `infra/aws_pg/pg.py` (lease and commit lines), `bytegraft_rand.known_check`. Earlier reads: `bytegraft_pointer.py`
(`Interchange`, `decode`, spans, `sites`), `bytegraft_lib` (`_decide`, `_forward`, `_row`, `_gold_logodds`), `modeling_bolmo.py` d09585a7.
Line numbers are `bench:` (server), `client:`, `q:`, `run_job:`, `p1:` (pointer_1's job).

Classes: W would make a reported number or result wrong; C weakens what results can carry; N changes no number.

---

## Answers to the nine questions, in short

1. **Wrapped functions.** `spans` calls `bolmo_spans` on a one-byte plain `run_decode` (the prefill mask and the forced step's bit at
   C-1 are the same in any decode) and `token_spans` on O (bench:272-284). `readout` calls `_decide`, `_forward`, `_row`,
   `_gold_logodds` and `_first_byte` unchanged (bench:312-333). Its flips repeat `_decide`'s strict boundary-above-plain rule
   (bench:329). `decode` is a copy of `bytegraft_pointer.decode` (p1:300-313) with `Hooks` in place of `Interchange` (bench:258-270).
   The computation is the same: trail, row count, prompt test, cached flag and the answer length from the gold. The only change is that
   the gold comes from the item. `Hooks._at` writes the adds and then calls `Interchange._at`, which writes puts, then records grabs
   (bench:100-110). So puts, adds and grabs keep pointer_1's order, and an add and a put on one (point, row) raise. Drift: pointer_1's
   file is frozen, and (d) and the question script compare the copy's outputs with pointer_1's stored texts on the GPU. A change to the
   copy that alters a swap is caught there; one that alters only `add` is not (C3).
2. **Edits and rows.** `set_coord` passes (t·u, u) to `Interchange`, which writes x + ((t·u − x)·u)u = x + (t − x·u)u for a unit u;
   the unit norm is asserted to 1e-5 (bench:220-227). `replace` is (v, None), and `add` is the one new write. In `decode`, writes act
   only on prompt calls. After the decode every requested (point, row) must be in `applied`, else the request fails (bench:296-298).
   That catches an answer row, and the C-1 patch when the forced step set no boundary. In `readout` the forward runs the body once on
   all `mask.sum()` rows, so `Hooks` with `cached=False` and R = n_rows gives lo = 0. Rows are body rows 0 to n_rows − 1, bounded
   before the forward (bench:215), and `applied == written` and one body call are asserted after it (bench:322). The deciding row is
   `_row` at the last input byte, the last row. That is the row the decoder adds at that byte (`modeling_bolmo.py:856-861`). Every point
   is reached in a plain forward. "Applied" is reported as the list of written (point, row) pairs, not per edit index.
3. **Requests and the lease.** Oldest first by LastModified, ties by name, one at a time (bench:420-441, client:85-88, 111-119). The
   client writes the npz before the json, so a listed request is whole (client:140-142). `stop.json` ends the server only when it is
   the oldest unserved entry. A failed request writes its traceback, is uploaded, and then the server exits non-zero (bench:433-441).
   The lease and the idle limit: C1. A half-written outbox: S3 objects are atomic, so no object is half written. A result can show its
   json before its npz (W1), and a reaper kill between the two uploads leaves an npz with no json. Colliding request ids: C5.
4. **Provenance.** Each result holds `commit` (PG_GIT_SHA), the five state roots, the request as received, `seconds`, `results` and the
   array names and shapes (bench:151-164). Missing for a citation: the time served, whether the start-up known answers passed, hashes of
   the input npz and of referenced results, and refusal of a dirty commit (C4, N3).
5. **Known answers.** Each can fail and has a registered failing input. A failure saves `metrics.json` with what it measured and exits
   non-zero (bench:132-140, 169-177); the start-up results stay in `out/known_*`. (c) without BOS: right. (e) at 1e-4: the line should be
   exact (N1).
6. **S3 scope.** The server's store is the session prefix under `results/bytegraft/bench/` (client:62-69, bench:522). It writes only
   `out/<rid>/result.*`, with rid matching `^[A-Za-z0-9][A-Za-z0-9_.-]*$` (no slash), and reads only `in/` there. A request can reference
   vectors only in its own npz or in an earlier result on the server's local disk under `out/<rid>/` (bench:196-201). The known-answer
   files are read from launch arguments, never from a request. `np.load` keeps `allow_pickle` off. The client writes `in/` and reads
   `out/` and `STATUS`; `read_uri` reads what a script names. run_job.sh writes `job.log`, `heartbeat.jsonl`, `out/` and `STATUS` to the
   same prefix. No request reaches outside.
7. **Memory.** The counts hold (details under "checked"): about 25 GB host at peak, about 30 GB GPU.
8. **`q_pointer1_repro.py`.** Faithful: the same stored F part-1 runs at point 9, sites w1 and w2. Rows come from `sites` on spans of the
   same parse. Source rows are captured at point 9 and written into the base prompt's decode with pointer_1's decode length (the longer
   of the two golds, p1:403, 431). The texts are compared after the same latin-1 to UTF-8 "replace" step pointer_1 used to store them
   (q:41-48). An exact match exercises spans, capture, replace, the decode copy, result references and the S3 transport against the
   reviewed job's outputs. It does not exercise `readout`, `add`, `set_coord`, the encoder capture or O.
9. **What the fakes cannot show.** Table under C2.

---

## Findings that would make a reported number wrong

### W1. run_job.sh's sync breaks the npz-before-json order; a client can return a result with no arrays (client:143-151, run_job:103-109)

- **What the code does.** The server writes `out/<rid>/result.npz`, then `result.json`, locally under `--out` = `/work/out`
  (bench:162-164). Then `put_result` uploads them in that order (client:122-126). run_job.sh's streamer runs `aws s3 sync "$OUT"
  "$S3/out/"` every 30 s (run_job:107). With `--root` equal to `--s3-prefix` (NOTES:85), that writes the same keys, in any order and in
  parallel. The client lists `out/<rid>/` once, breaks when `result.json` is listed, and reads `result.npz` only if it was in that same
  listing. Otherwise it sets `rec["arrays"] = {}`, overwriting the server's own list of array names and shapes (client:144-151).
- **Input on which the result is wrong.** A capture of 3 points × 300 rows × 2,048 floats (7 MB), or (c)'s size (about 100 MB),
  finishes just before a sync pass. The sync uploads the 1 KB json and the large npz together. The json lands first, and the client,
  polling every 3 s, reads it before the npz upload ends. The client returns arrays `{}` with no error. A script that tests for
  content or iterates over `r["arrays"]` silently sees no vectors. The client's copy no longer shows that arrays were produced.
- **A second effect of the same sync.** Local writes are not atomic (`write_text`, `np.savez`), so a pass can upload a truncated
  `result.json`, `result.npz` or `metrics.json`. These fail loudly when parsed, and `put_result` overwrites them seconds later, but a
  client can hit the window.
- **Fix.** (i) Write results to a folder outside `--out` (for example `/work/results/<rid>`). Then `put_result` is the only writer of
  `out/<rid>/` on S3 and its order holds. The results are already in S3, so the final sync loses nothing; keep `metrics.json` in
  `--out` for the lease and the sync. (ii) In the client, keep the server's `arrays` dict. When it is non-empty, wait until `result.npz`
  is listed, load it, and assert that its names and shapes equal the server's list. (iii) Write `metrics.json` to a temporary name and
  rename it.

---

## Findings that weaken what results can carry

### C1. The idle limit and the lease are both 20 minutes; nothing ties them (bench:84, 420-428; run_job:118-176)

The lease renews to now + 1,200 s at each 300 s check that saw progress: CPU of processes under `/opt/pg/venv`, an SM-active GPU sample,
a new file under `out/`, or ≥ 1 MB received. The server's idle limit is 1,200 s after the last request. While idle the server writes no
file (`metrics.json` only after a request) and uses no GPU. Its only CPU is forking the aws CLI every 2 s, and the CLI's own CPU counts
only if the CLI lives under `/opt/pg/venv`. If that CPU stays under one second per window, the last renewal is the check that saw the
last request. A check soon after the request ends puts the reaper at about T + 1,200 s, the same moment as the server's idle exit. The
reaper can win by seconds.
- With no trap: no STATUS and no final sync.
- A request arriving in that window is cut off mid-serve.
- The client has no timeout and waits for STATUS forever (client:143-149).

Fix: touch `out/alive` on every poll. That is the files criterion, as the editor loop does (run_job:126-127), so the lease is renewed
while the server lives and the idle limit always ends it first. Give the client a liveness bound: raise when no result has come and
`heartbeat.jsonl` has not changed for 10 minutes.

### C2. `readout` has no start-up check against `generate`; identity writes cannot detect a shifted row label (bench:399-417)

(e) writes the deciding row's own captured value back at the same index. A wrong index that is used consistently for both capture and
write also passes, as pointer_1's review said of its identity checks. (c) has the same property for `decode`; (d) covers `decode`, since
real swaps must reproduce stored texts. For `readout` the deciding row rests on the code reading, which is correct (`_row`, last row,
bench:315; `modeling_bolmo.py:856-861`). The parse rests on `_decide`. connector_1 checked `_decide` against plain decodes on F and
S + P0 spell items (its known answer (a), passed). The bench serves any prompt and task. Fix: a start-up check (f). On 8 stored items
per Bolmo model, `readout` at each j up to the decode's first wrong byte must give the plain decode's byte as top byte and the decode's
boundaries as its bits, on at least 0.95 of compared bytes and bits (connector_1's `against`, bytegraft_connector.py:286-294). The
stored rows from (b) already hold the decodes.

What the fakes cannot show, with the start-up or first-session check for each:

| not shown offline | check | present? |
|---|---|---|
| Bolmo's call shapes under `generate`, O's cache | `Interchange`'s assertion on every body call; (c), (d) | yes |
| bit-exact repeats in fp32 | (b) 0 differing; (e) `repeat_max_abs_change` | yes |
| `readout`'s parse = `generate`'s on arbitrary prompts | (f) above | no |
| the deciding row's index (identity cannot tell) | code reading; (f) checks the parse, which fixes the row count | partly |
| `add` and `set_coord` on real models | C3's two-path check | no |
| the encoder capture's byte offsets on real prompts | one prompt: capture byte k, read it against a plain forward's `local_encoder` output at id k + 1 | no |
| transport order under run_job.sh's sync | W1's fix; a first-session request with a large capture | no |
| lease against idle limit | C1's alive file; `job.log` lease lines | no |
| memory of five models | `metrics.json` `memory` | yes |

### C3. `add` and `set_coord` are never exercised on the real models before results are served (bench:92-110, 220-235)

(c), (d) and the question script use `replace` only, and (e) uses `replace` in `readout`. `add` is the one write `Interchange` lacks,
written for this server. Fix: a start-up check per model (and per operation, `decode` and `readout`), three paths on one prompt row
that must agree:
- `replace` with v;
- `add` with v − x, where x is the row's captured value;
- `set_coord` with u = (v − x)/‖v − x‖ and t = x·u + ‖v − x‖.

All three give x' = v. Require the same generated text (`decode`) and log-odds equal within the measured repeat difference
(`readout`). It costs six operations per model.

### C4. A dirty commit is accepted and stamped on every result (pg.py:154-158, bench:489)

`PG_GIT_SHA` is HEAD plus `-dirty` when tracked files differ from it. The server records it but starts anyway, so every result can cite
a code state no commit holds. Fix: refuse to start when the commit ends in `-dirty`, as a part of known answer (a).

### C5. Two clients can write the same request id, and the client does not check the echo (client:139-153)

The request id is `r<time.time_ns()>`. On macOS `time_ns` moves in microseconds, so two agents asking in the same microsecond write the
same `in/<rid>.json`. The second write replaces the first, and both clients then read one result. The client never compares
`rec["request"]` with what it sent. That is rare, but the outcome would be silent. Fix: append a random suffix (`uuid4().hex[:8]`) to
the id, and assert `rec["request"] == batch` in `ask`.

---

## Small items

- **N1. (e)'s line should be exact.** The write puts a row's own captured float32 value back into the same forward (grab stores
  float32 on the CPU, p1:272-275; the edit moves it back unchanged; `_at` assigns it). Nothing else differs, so Δ is 0 unless the write
  lands wrong or forwards do not repeat. The tails gaps of 2.2e-4 came from two computation orders; this is one order. Gate on
  `max_abs_change ≤ repeat_max_abs_change`: both are measured in (e), and the line has no free number. On this hardware both should be
  0 (rand_1: decodes repeat bit for bit). A free 1e-4 would pass a write that lands on a neighbouring row whose content is close.
- **N2. (c) leaving BOS unwritten: right.** It keeps one row computed live in every layer, so a run-to-run difference carried by the rows
  shows (the registered `bench_core_jitter`). Writing every row would not make the run a pure copy anyway: answer rows and the decoder's
  direct byte input stay live. State that (c), like (e), cannot see a row label shifted the same way in capture and write; (d) covers it.
- **N3. Provenance additions.** Put in each result the UTC time served, the known answers' pass flags (or a hash of `metrics.json`'s
  `known`), and sha256 of the request npz and of each referenced result npz.
- **N4.** (a) checks the dtype of each model's first parameter only (bench:468); check every parameter, as tails does.
- **N5.** (b)'s `items_match` compares stored prompts with stored prompts (bench:346-348), so it holds by construction; `same_generated`
  is the test. Say so in the record.
- **N6.** The decode copy is equal to `bytegraft_pointer.decode` by test on the fakes only. A one-line `hooks=` parameter on pointer_1's
  `decode` would remove the copy, but it reopens a reviewed file. Keep the copy and keep (d) as its check on the GPU.

---

## What I checked and found correct

- **Request handling.** Every operation's keys are checked against required and optional sets, and the model is checked against the
  five handles (bench:179-188). Prompt and gold must be non-empty strings (bench:192-194). `max_bytes` must be a positive int and equal
  the gold's length when a gold is given (bench:289-291). Without a gold, the item's gold is "x" × L, which sets only the stop length
  (`ByteStop`, `TokenStop`); the "x" bytes are never returned. j is an int; `_decide` raises outside the answer.
- **Edits.** A (point, row) written twice, within or across edits, raises (bench:216-219). Vectors must be float32-castable with shape
  (len(rows), H), and u must have shape (H,) and norm 1 ± 1e-5 (bench:221-230). References accept only `{"npz"}` or `{"result", "key"}`
  with a rid matching NAME (bench:196-201).
- **Captures.** Points are unique and valid, rows unique and non-negative. In `decode`, rows must be below the prompt rows of that run
  (computed from its own boundaries, so a forced-bit change is followed). In `readout`, rows must be below n_rows. Encoder offsets must
  be below the forward's byte count, read at id offset + 1 (bench:239-256, 299, 319, 326). The encoder hook fires only in `_forward`;
  `_decide` ran before it was installed.
- **Loop.** Served ids are kept in memory. `stop` sorts after same-second `r…` ids. The idle clock resets after each request and starts
  after the known answers (bench:420-436). A duplicate rid raises at `mkdir` before the `try`, and the process exits with STATUS.
- **Start-up order** (bench:481-526): models and (a), then (b), (c), (d), (e), each a stop. `ask` stops the server when a start-up
  request errors (bench:169-177).
- **(b).** 20 evenly spaced dev ids common to the three stored Bolmo files and 20 O items, decoded through the `decode` operation with
  the stored gold. Pass requires `same_generated == 1.0`, stricter than rand_1's 2% line (bench:336-354).
- **(d).** The first 8 stored F part-1 runs at point 9, the same steps as the question script, with the same decode length and the same
  text comparison (bench:374-397).
- **(a).** Roots of S, O and F from their loaded states; S + P0's and O + P0's loaded roots equal their applied states' roots; S + P0's
  equals the commit's recorded `"result"` root; 176 body tensors equal between S and O; the modeling md5 for the three Bolmo models;
  `check_body` asserts P0 writes only the body (bench:449-473).
- **Memory.** Five `from_pretrained` loads, one at a time, to the GPU. Then S's and O's CPU states (11.8 GB) and P0 applied to each
  (`apply` copies only the changed tensors, about 4.3 GB each), freed after the roots. Then one 5.9 GB copy at a time for the three
  later roots (bench:449-463). Peak about 25 GB host with the runtime, inside 64 GB; no worker processes, unlike the run killed on
  2026-11-09. GPU: 5 × 5.9 GB = 29.5 GB plus batch-1 activations, inside the L40S's 44.4 GiB usable. `metrics.json` records
  `ru_maxrss_kb` and GPU peak after every request.

## What I did not check

- The dry-run suite (not run, by instruction); the fakes' internals beyond their check names.
- Whether the aws CLI on the AMI lives under `/opt/pg/venv` (it decides whether idle polling counts as lease progress, C1).
- S3 behaviour of `aws s3 sync` under concurrent writes beyond what W1 needs.
- `bytegraft_look2.read_bytes`, `fetch_patch`, `check_body`, `bg_launch.sh`.

---

## Findings

| # | Where | What is wrong | Smallest fix |
|---|---|---|---|
| W1 | client:143-151, run_job:103-109, bench:162-164 | The streamer's sync uploads results out of order; the client can return arrays `{}` and drop the server's list | Results outside `--out`; the client waits for the npz the server declared and checks names and shapes; atomic `metrics.json` |
| C1 | bench:84, run_job:118-176, client:143-149 | Idle limit equals the lease; idle polling may not renew; the client never times out | Touch `out/alive` each poll; a client liveness bound |
| C2 | bench:399-417 | No `readout` check against `generate`; identity cannot see a consistent row shift | Start-up (f): readout top byte and bits against stored decodes |
| C3 | bench:92-110, 220-235 | `add` and `set_coord` never run on the real models at start | Three-path check per model and operation |
| C4 | pg.py:154-158 | A `-dirty` commit is accepted | Refuse in (a) |
| C5 | client:139-153 | Request ids can collide; the echo is not checked | Random suffix; assert the echoed request |

Verdict: the server may start after W1. Its fix is a different local folder for results and about ten lines in the client. C1 (one
`touch` per poll and a client bound) and C4 (one check) cost almost nothing and belong in the same edit. C2 and C3 are two more start-up
checks of a few operations each; add them before results from `readout`, `add` or `set_coord` are cited. N1 changes (e)'s line to the
measured repeat difference.

---

## Second read (commit 65855daaf)

W1 and C1 to C5 are fixed, and (e) is exact. I found no error in the three places named:
- **Results path.** Results live outside `--out` and are uploaded by the server alone, npz first. The client checks the declared names
  and shapes and the echoed request.
- **Lease.** The alive file keeps it renewed while the server polls, so the idle limit always ends the run first.
- **O readout.** It calls connector_O's `o_logits` and `o_readout` unchanged, and writes the last row, the one that feeds the head.

Two new C items: (g) has no power check, and the client's fixed 900 s timeout can give up on a busy or starting server. On (f)'s line,
the measured 0.99 with mismatches listed is better than 0.95. The server may start after the (g) gate; the rest is small.

Read (read only, nothing run): `git diff 775d34f62 65855daaf` of the five named paths; the new `bytegraft_bench.py` whole (690 lines);
the client from line 100; `bytegraft_connector.against` and `KNOWN_SHARE` at this commit; `git diff c7a19d874 10c5104f6` of
`bytegraft_connector_o.py` (only `against` changed). The worktree was clean at 65855daaf. Line numbers are `bench:` and `client:` at
65855daaf.

### (1) The first read's findings

| # | Fixed? | Where | Note |
|---|---|---|---|
| W1 | yes | bench:132-184, 606-610; client:125-149 | results under `--results`, asserted outside `--out`; `serve` writes npz then json locally, then `put_result` uploads npz then json, its only writer; the json declares names and shapes; `read_result` asserts the npz holds exactly those; `metrics.json` written through a temporary name |
| C1 | yes, with C7 | bench:539-551; client:156-170 | `out/alive` rewritten every poll. run_job.sh's files criterion then renews the reaper to now + 1,200 s at every 300 s check, so it is always at least 900 s ahead of a polling server, and the 1,200 s idle exit comes first and writes STATUS. Client timeout: C7 |
| C2 | yes, line in (2) | bench:468-501 | Bolmo: `readout` at the gold's last byte gives the top byte at every answer byte and the bits, against (b)'s decode by `K.against` (four counts; bytes and bits gated apart). O: top token by id against `token_decode`'s fed ids, connector_O's fixed `against`, all agreeing |
| C3 | yes, with C8 | bench:503-536 | replace v, add v − x, set_coord to v must give one text; add 0 and set_coord to its own value must give the plain text |
| C4 | yes | bench:594 | `-dirty` refused in (a) |
| C5 | yes | client:133-149 | id = nanoseconds plus 8 random hex digits; the echoed id and request are asserted |
| (e) | yes | bench:444-466 | top equal, change exactly 0.0, repeat exactly 0.0, all five models |
| N2, N5, N6 | yes | bench:400-402, 396 | (c)'s and (e)'s blind spot stated; `items_match` note; the copy kept with (d) as its check |
| N3, N4 | no | bench:167-180, 590 | no time served or known-answer flags in each result; dtype of the first parameter only. Both optional |

### The new parts, checked

- **O readout (bench:354-375).** The input is [BOS] + `encode(prompt)` + the gold's tokens before j, as connector_O's `layout` and
  `o_forward_at` build it. The forward is `CO.o_logits`, unchanged since c7a19d874, under `Hooks` with R = n_rows and `cached=False`,
  so lo = 0 and rows are token positions. `CO.o_readout` reads `logits[-1]`: the last row is the one whose final-layer output feeds the
  head for gold token j, and an edit at point L on row n_rows − 1 is connector_O's `out[0, -1]` write. Edits are bounded by n_rows,
  and one body call with every edit applied is asserted. `tops` reads positions C − 1 to C + j − 1. Encoder capture is refused on O.
- **(f) for O (bench:491-500).** `TokenLetterWrite` with no vectors records the fed ids at layer 15 and asserts the call shapes, and the
  decode is `token_decode` on the same prompt and gold. It is connector_O's fixed `against`, by token id.
- **(f) for Bolmo (bench:474-490).** j = the gold's last byte, so `tops` covers every answer byte. The mask rebuilt from `bits` places
  bit C−1 at index C−1. `K.against` compares positions up to the decode's first wrong byte, and bits from C−1 to C + upto − 1, which lie
  inside the readout's mask.
- **Upload order.** Each `aws s3 cp` returns before the next starts and S3 reads are strongly consistent, so a listed `result.json`
  means `result.npz` is already readable. A failed request declares `{}` and writes no npz; the client then expects none.

### (2) The line of (f) on Bolmo: use the measured value, and list the mismatches

0.95 is a round number. The journal's lesson from letters_1 is that a known answer's line comes from what the check reaches, measured.
connector_1 measured 0.99, so take that as the line and record every mismatch with its logit margin:
- for a byte, the gap between the decode's byte and the teacher-forced top;
- for a bit, the gap between the two classes at the row before.

Teacher forcing (one plain forward) and generation (cached steps) are two computation orders, so a correct readout can disagree only
where two logits nearly tie. A readout with a real error disagrees with large margins, often on a whole class of positions. Off by one
at bit C−1 alone costs about 1 bit in 13 (0.92), which both lines catch; an error on 3% of bits passes 0.95 and fails 0.99. The margins
say which kind each mismatch is. If the bench's dev items land below 0.99 with every mismatch a near-tie, record a dated deviation and
keep the margins as the evidence.

### New findings

- **C7. The client's fixed 900 s timeout can give up on a healthy server (client:156-170).** It counts from the request's upload,
  including start-up (loading, roots, known answers (b) to (g), about 10 minutes after the instance boots) and time queued behind other
  agents' requests. A shared session or a large batch can exceed it, and the client then raises `TimeoutError` while its request is
  still served. Fix: give up on liveness, not elapsed time. Raise when STATUS appears, or when `heartbeat.jsonl` (run_job.sh, every
  30 s) has not changed for 5 minutes. Keep a wall-clock limit only as an explicit argument.
- **C8. (g) passes with no power when `replace` leaves the text unchanged (bench:532-534).** The three writes of v are compared with
  each other, and `replace_changes_text` is recorded but not required. If replacing row r with v does not change the generated text,
  then a broken `add` or `set_coord` that writes nothing gives the plain text too, and every check passes. Fix: require
  `replace_changes_text`. When it is false, try the next farthest row of the second prompt, or stop (g) as "no power".
- **N7.** (g)'s `add v − x` and `set_coord` write v only up to float32 rounding: x + float32(v − x), and x + ((t·u − x)·u)u, each within
  about one unit in the last place. `replace` writes v exactly. Exact text equality is right, since a greedy decode moves only at a
  near-tie. If (g) ever fails, read the readout log-odds of the three writes before calling `add` or `set_coord` wrong.

### (3) Verdict

The server may start after C8 (one required flag in (g)). C7 and the (f) line with listed margins are small and belong in the same
edit. N3 and N4 stay optional.
