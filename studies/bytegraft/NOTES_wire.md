# wire: a scoring service where a join is a JSON spec

Code: `infra/aws_pg/jobs/bytegraft_wire.py` (service), `infra/pg/bytegraft_wire_client.py` (laptop), dry run
`infra/aws_pg/jobs/bytegraft_dryrun_wire.py`. Launch: `infra/aws_pg/launch/bytegraft/wire_1_main.sh` (main), then `wire_2_h.sh` (H).

## What it computes

A spec is a list of parts composed in one host forward at the deciding rows (the host's last prompt row and every generated row that has
an F row and an S row):

- `weights`, a list of pairs, optional part `scale` s: host head (hl, hh) uses F's attention weights, moved onto the host's rows by
  route_1's last-byte rule, over the host's own values and o_proj. The hook replaces that head's slice of o_proj's input (route_1
  replaced o_proj's output with every head recomputed). A host head may appear once per spec. A pair is one of:
  - `[hl, hh, fl, fh]`: one F head;
  - `[hl, hh, fl, fh, s]`: one F head with its own scale;
  - `[hl, hh, [[fl, fh, c], ...]]`: a mixture, with A_F = Σ c · A_F(fl, fh) (c non-negative, summing to 1, each F head once);
  - `[hl, hh, [[fl, fh, c], ...], s]`: a mixture with its own scale.

  A pair's own scale wins over the part's. The head's output becomes its own plus s times (A_F v − its own). Its own output is
  A_host v, so this is ((1 − s) · A_host + s · A_F) · v: at s between 0 and 1 it mixes the head's weights with F's, and at s = 1 it
  replaces them. Known answer 6 checks this directly: the scaled pair and the scaled mixture against the host's own softmax
  recomputed from its attention input. Mixtures and per-pair scales take the batched path like single pairs.

  The two matched controls of a weights wiring:
  - `"donor": "S"` uses S's moved weights (the donor without the skill) in place of F's, for the same pairs, batched like F's. Both
    views keep S's moved weights per fit item, and the decode path computes them per step. Known answer 6 checks a scaled crossed pair
    from S against the independent recomputation from S's own attention input. Known answer 11, on main and the real models only, asks
    S's weights on every identity pair to leave first and seq within 1e-4 of 0. That holds only if S's body sees the host's inputs: S's
    body weights are main's, but its inputs come from its byte-level encoder. A failure there measures how far S's attention is from
    main's; it does not mean the plumbing is wrong, which known answer 6 checks.
  - `"other": true` (decode only, on every part of a weights-only spec) has the donors read another item of the same task, rows matched
    from the end of the last line with route_1's fallback (`Join.align`, `key_map` with the shift). The other items come from
    `pick_others` (seeded, `other_ok`) within each decode list, falling back to the pool's other items of the task (dev for check and
    select, published for test and fresh); for test they are drawn afresh, not join_3's pairs that route_1 used.
    Known answer 12 (route_1's gate 4): every item's other item is another item of its task, never the item itself. A decode with other
    costs what a decode costs; nothing is precomputed for it.
  - Decode responses give `right` and `right_per_task` ({task: [right, items]}) beside the overall share, on every list.
- Every decode keeps its rows: `out/decodes/<request id>.jsonl` gets one row per item as it finishes. A row holds the spec index, list,
  item id, task, generated text, unstrictified gold, strict and lenient correct, steps, and the other item's id for `other`. The
  response and the board row give the path.
- Lenient on test and fresh was 0.0 for every spec up to 3f31fee34: those lists' golds were taken from the strictified items, which
  end in the closing quote, so `answer_of(generated)` could never equal them. They now come from the published items, as dev's always
  did. The dry run checks every test row's lenient against the unstrictified gold, and that it is never below strict.
- `"compare"` on a decode request (`--compare`): a request id in this store, or `<store>/responses/<id>.json` for another store under
  the bench root. After decoding, each spec's result says whether its strict count equals the earlier response's for the same spec
  (matched as sorted JSON) on the same list. A missing earlier response is refused with the reason.

  Add mode, `"add": true` on the part, applies to every pair of that part. The head keeps its own output and gets F's routing on top:
  own + s · (A_F · v), that is (A_host + s · A_F) · v, instead of replacing its weights. It gives an extra routed copy of the head's own
  values. Known answer 6 checks the crossed pair added at s = 0.5 against the independent recomputation, and the same output checked as a
  replacement fails. It takes the batched path; known answer 9 includes two added specs.
- `heads` (main only): select's carry of F's head outputs.
- `out`, `direct`, `rot` (H only): dF_U / dF_proc at chosen layers, P1H / P1H_proc, dR_l, with the maps fitted as diff_1 to diff_3h
  fitted them (U from held question prompts; proc and the 16 residual rotations from 300 question prompts plus 25 dev prompts per task).

Requests:
- `score`: the mean gain in the gold token's log-odds over the host alone on the fit items (select's rule: dev word-edit items where
  the host departs from the gold and F writes the departing token; 20 per task), teacher-forced at the departure.
- `score` gives three numbers, on the same 80 fit items. Responses and the board carry `first`, `seq`, `exact` (and `share`); the key
  that was `score` is now `first`.
  - `first`: the mean gain in the gold token's log-odds at the host's first departure from the gold, as before.
  - `seq`: the whole answer, teacher-forced. The host reads the prompt and the gold answer but its last token, with the spec's hooks at
    every deciding row. The number is the mean log-probability of the gold tokens (averaged over tokens, then over items) minus the
    host alone's.
  - `exact`: the share of items on which every gold token is the argmax.
  - Since the build after 36cde99db, the seq view reads gold + closing, the strictified gold that the decode lists' strict rule
    needs. Before, it read the gold alone. On Pythia, greedy by seq then traded the closing quote away: 35 pairs scored seq 0.925 and
    exact 0.5625, but decoded 3 of 120 select items strict, while 61 of the 120 began with the gold and wrote a newline in place of
    the closing. `first`, the fit items, the decode rule and the lists are unchanged.
  - Every board row, every score result and the step `fit` carry `score_gold: "gold+closing"`, so boards from before and after
    cannot be mixed.
  - Since the build after 28ea438aa (GRAFT step 35), `exact` and `seq` read the target by bytes, and `score_gold` is
    "gold+closing by bytes".
    - Why: on H every wiring read `exact` 0.0, including those that decode 57 to 73 of 120 select items. H writes the closing and a
      newline as one dolma2 token (` "\n`), so the gold's last token ` "` is never the argmax although the bytes are right.
    - The rule (`by_bytes`), position by position: the argmax is right when it is the gold token. It ends the target when the
      remaining target bytes are a prefix of its bytes, and the item is then right. An argmax whose bytes are a prefix of the remaining
      target but which is not the gold token spells the same bytes in other tokens. Teacher forcing cannot follow it, so the item is
      scored wrong and counted (`other_tokens`, in every score result and on the board).
    - `seq`: at the target's last position, the log-probability of every token whose bytes begin with the last token's bytes, a
      log-sum-exp over that set, which is built once per ending. Other positions are unchanged.

`count` (a request kind, also in the client) reads a decode list by one teacher-forced pass per item and spec, under the by-bytes
rule. It returns right counts and the per-task counts, and writes one row per item to out/counts/<id>.jsonl: id, right, the first
failing position, the argmax token's bytes there, the other-tokens flag and the other item. It takes `"donor": "S"` and `"other":
true`; for other, the donors parse the other item, and rows are matched as the decode matches them. Per item the donors are parsed
once for every spec of the request, so a count costs one parse per item plus one forward per spec, where a decode cost 2.3 s per item
per wiring. It replaces most list decodes; a decode is still served.

The idle stop's default is 300 s. Launch scripts from wire_2m_h and wire_3g_pythia on leave `--idle-s` at the default.

### Start-up and the greedy (GRAFT step 35, second part)

Start-up was 21 to 23 minutes from launch to ready. About 7.5 minutes went before the job ran, 5.6 to the fit items' states, and about
7 to known answers 8 and 9 with the float64 pass.

**The fit items' states are cached.** The fit items (select's choice) and their vectors (`fit_states`) go into the cache store under
`fit_key`. The key covers:
- the host's revision;
- the modules that choose and parse the items: bytegraft_join, heads, tails, route, select, score and models;
- the wire functions that build the vectors: `WireJoin`, both adapters, `fit_states`, `moved_weights`, `host_inputs`;
- the dev set, the test units and the items per task;
- the maps' key.

The prefix caches are rebuilt from the host, one forward per item. Known answer 6 parses the first item with deciding rows again
(`crossed_first`), so it holds on a loaded start too. The step `fit` records `states` (made or loaded) and the key. The store's copy is
about 1.2 GB on H and 0.45 GB on Pythia (wire_2j_h, wire_3c_pythia).

**Known answers 8 and 9 read the first 10 fit items** (`KV_ITEMS`). The float64 pass keeps its 8 probe items.

**Known answer 22 runs before 16**, so each has a stop of its own in the dry run's registered inputs:
- the stored U map with its sign flipped, under the out U exact spec, decodes no right check item: it stops at 22;
- stored fit states with the seq view's mapped vectors negated: the teacher-forced flags disagree with the decodes, so it stops at 16;
- one item's moved weights scaled by 0.9: it stops at 14;
- the flipped map under a U-free exact spec (direct proc) still stops at 2a.

**The greedy inside the service** is the request `{kind: greedy, candidates, start, by: seq|exact|first|count, items, lead, every}`
(`greedy_path`; the client's `sgreedy`).
- Each step rescores the `lead` remaining candidates of largest value at their last scoring (default 40). It rescores every candidate
  at the first step, every `every`-th step after it (default 5), and whenever the leading ones raise nothing, so it stops only after
  a full rescoring. `lead` null rescores every candidate at every step.
- Each step goes to the board (kind greedy) and to out/greedy/<id>.json, which the client's `progress` prints.
- The run's cap must hold the worst case, every candidate rescored at every step.
- Known answer 23, at start, runs on the exact-spec file's first 3 parts (non-weights parts first, then single pairs). The service's
  greedy with every candidate rescored at every step must give the client's `greedy` path exactly. The client's greedy runs in the
  same process through its `ask` hook, with the same scorer as a score request (`score_results`). The path must add at least one
  part. The registered input is the client's path without the first part added, which must differ.
- In the dry run, on made-up values: the leading rule scores fewer specs, and when the leading candidate raises nothing it rescores
  all before stopping. On the fake H, the service's full greedy equals the client's path over the request loop.

**The client checks `score_gold`.** `sweep` (rows already in its file) and `top` (the board) stop on rows whose `score_gold` is not the
run's. Two readers need no check:
- `greedy --start` reads a spec, and the run scores it again;
- `decode --compare` compares strict decode counts, whose rule did not change.

**`bg_session.sh` changes:**
- An `aws s3 ls` error is an error (exit 2), not an empty prefix.
- At ready, the instance's commit (`PG_GIT_SHA` in the run's out/args.json) must be the one asked for (`-dirty` fails). Otherwise it
  writes stop.json and exits 1.
- It prints the gates that are not true and every step's name with its scalar fields, nested names joined by dots, so no step name
  is assumed.

`infra/aws_pg/bg_session.sh <session> <commit> <launch folder> <launch script> <work folder>` launches one session. It needs a clean
launch folder, checks out the commit detached, verifies HEAD, checks that the script's PREFIX is the session's, and checks that both
prefixes are empty. It then launches, waits for the step known_answers (or stops at STATUS), and prints the gates. A wrong session
name, a prefix in use, a dirty folder and an unknown commit each stop it before any launch.
  - Three loud asserts guard the boundary. The tokens of gold + closing must rebuild its bytes; the gold's own tokens must be a
    prefix of them; and the departure prefix must be a prefix of them. A closing that merged across the boundary stops the start with
    the item id. The second assert catches a merge that the third sees only when the departure reaches the gold's last token.

  The donors F and S parse the prompt and the whole gold once for the seq view. The decode join re-parses them at every step, so a donor
  row whose patch boundary depends on later bytes can differ between the two. The start-up readout measures how faithful seq and exact
  are: it scores the specs of `--readout-specs` (on H, `infra/aws_pg/launch/bytegraft/wire_readout_h.json`, the seven specs with
  decoded accuracies on the 40 check items) and, on main, every head's identity weights pair (decoded 0.45 to 0.48). It prints first,
  seq and exact beside the decoded accuracy, with their rank correlations. It is not a gate.

  On H, greedy over 461 single pairs raised `first` at every step, to 3.40 with 32 pairs, while decoded accuracy on the check list went
  0.225 (4 pairs), 0.025 (8), 0.05 (12), 0.125 (16) and 0.05 (32). `first` reads one position and cannot see a head broken at the other
  rows. `greedy --by seq` (the default, ties by exact), `--by exact`, `--by first` or `--by decode`.
- `decode`: strict and lenient accuracy on a named list of dev edit items, the same on every host.
  - `check` (the default) is the 40 every decode used so far: per task, the last 10 of select's seeded order.
  - `select` is 120 more: per task, the 30 before those 10. It is for choosing among stacked wirings: on H the fit score ranked
    pairs + rot 12 x 1.5 + rot 11 (fit 3.87, decoded 0.275) above out U + rot 11 (fit 2.78, decoded 0.475).
  - Known answer 7 checks that both lists are outside this host's fit items. The ids are in `metrics.json`, step `fit`. They may share
    a word with fit items (review N2, not addressed).
  - `greedy --by decode --items select` chooses each step by strict accuracy on the select list.
  - `test` and `fresh` are route_1's 160 published and 80 fresh edit items (fresh from `--fresh-from`, pair_1's metrics), for the final
    read of a chosen wiring. The board marks each use with `final_read` and the requester, and the service log prints it.
  - Decodes are not batched across items. Every decoding step re-parses the byte-level donors F and S for one item, and batching would
    need their parses batched across items with different patch boundaries.
  - Seconds per decoded item are measured at start from the known answers' decodes (`known_answers`). With route_1's 2.7 s per item,
    a spec takes about 1.8 minutes on check and 5.4 minutes on select.
- `match`: the mean cosine, over fit items and deciding rows, between each host head's weight row and each F head's (and each S head's)
  row moved onto the host's rows. 256 x 256 matrices, rows host heads, columns donor heads, index layer * 16 + head. There are six: F and
  S, over every key, without key row 0 (BOS, which dominates whole rows), and over the keys of the item's last line (the task line).
- `screen`: one 256 x 256 matrix, host head by F head. Each entry is the first-order gain in the fit score from giving that host head
  that F head's weights: the mean over fit items of the sum over deciding rows of g · (A_F v − z). Here g is the gradient of the gold
  log-odds with respect to the head's slice of o_proj's input (through every later layer), v the head's values and z its own output.
  It takes one backward pass per item, is computed once at start, and is in `out/screen.json`.

`candidates` turns any of these matrices into one-pair weights parts: the k host heads of largest value per donor head (`--k`), or the
n largest pairs overall (`--top`). `greedy` stops with a message when the run's cap refuses a spec.

## Known answers at start (each stops the service when it fails)

1. The empty spec gives first and seq exactly 0. Its log-odds and mean gold log-probabilities equal a plain host forward's, and its
   exact equals the host's own teacher-forced exact rate (recorded in step `known_answer_1`).
2. On H: `out` U on all 16 layers, `direct` proc and `rot` 11 reproduce diff_1's dF_U and diff_3h's P1H_proc and dR_11 texts on 10 items
   (2 per word task), with the near-tie rule of `decode_against`. Also 17 and 18 (the host's tensor names and its state root).
3. On main: `heads` all 256 and head (12, 6) reproduce select_1's reference scores (3.904, 0.562) within 1e-4.
4. On main: `weights` with identity pairs for all 256 heads reproduces route_1's `w_only` texts on 10 test items (round-robin over the
   four edit tasks), near-tie rule as in 2.
5. On the real models only: at the screen's 3 pairs of largest |estimate| the estimate equals the central difference of the score in
   the weights scale (±0.01) within 5% + 2e-4, and the largest |estimate| is at least 2e-3 so the rule can fail. The fakes cannot run
   it: their readout's softplus sits at KEY ≈ −6, so their largest estimate is about 1e-5, at float32 resolution. The dry run runs it on
   a tiny random OLMo-2 from transformers' own code, where the estimate and the difference agree to 4 to 5 digits (0.99029 against
   0.99011). Beside it, both hosts print the estimate and the true score of 20 single pairs (the 10 largest estimates, then 10 at evenly
   spaced ranks) with their rank correlation; that is a readout, with no threshold.
6. The crossed pair [13, 2, 12, 6], the same with scale 0.3, and the mixture [13, 2, [[12, 6, 0.7], [11, 3, 0.3]], 0.5], on the first
   fit item with deciding rows: host head (13, 2)'s slice of o_proj's input as o_proj
   receives it equals an independent recomputation within 1e-4 relative. The recomputation is F layer 12 head 6's softmax from F's own
   attention input, placed on the host's rows by a loop over the key map, times host layer 13 head 2's values. Identity pairs cannot
   catch a pair read in the wrong order; this can.
7. The decode items (both lists) are outside this host's fit items.
19 to 21. On Pythia only: the U map between the tokenizers, zero and moving writes, and the writes against the layer's definition (see
    "out and direct on Pythia" below).
16. On the first 20 fit items, for the host alone and for the spec in `--exact-spec`: each item's exact flag by bytes over gold +
    closing, teacher-forced through the full forward, equals the strict flag of a decode of the same item under the same spec, by the
    decode code the lists use. Its rows keep the decoded token ids. A disagreement where the teacher-forced pass spelled the target in
    other tokens is counted apart and printed. The gate also stops the service when the spec file decodes no right item among its items:
    a comparison of two flags that never sees a true one proves nothing (on H in wire_2l_h, ten false-and-false agreements under the
    host alone). `--exact-spec` is required on H and on a host of another family. H's file is `wire_exact_h.json`, final1's 15 weights
    pairs with out U (98 of 160 test items). Pythia's is `wire_exact_pythia_15.json`, the 15-pair prefix of wire_3c's greedy path (50
    of 120 select items). The 35-pair path (`wire_exact_pythia.json`, wire_3e and 3f) decoded 3 of 120, too few for 22's right item.
    Registered inputs, in the dry run's toy hosts: the gold and then a newline agree over gold + closing and disagree over the gold
    alone; a wiring whose items are all wrong fails the right-item rule.
22. On the first 20 check items under the spec in `--exact-spec` (the host alone on main without one): the `count` request's flags
    equal a strict decode's flags, apart from the counted other-tokens cases, and the spec decodes a right item there. Its registered
    input is the toy closing written together with a newline: the token-equality rule disagrees with the strict decode there, and the
    by-bytes rule agrees.
15. On H and main (audit i §7: twelve of thirteen start-up checks on H would pass a consistent but wrong `weights`, and known answer 6
    shares helpers with the code it checks). A crossed weights spec, `[[10, 7, 12, 6], [12, 0, 12, 8], [13, 2, 13, 12]]`, runs two ways
    on 5 check items:
    - through `WeightsSwap`: o_proj's input replaced through the adapter, F's weights from `moved_weights`;
    - through route_1's path: `bytegraft_route.RouteJoin` on the same models, with the new cell `PAIR_CELL`. It recomputes every head of
      a listed layer from the layer's own input, with route_1's q, k, softmax and the same 0/1 placement matrix `cell_row` uses; a
      listed host head takes its F head's weights, and o_proj's output is replaced.

    The two paths share route_1's primitives `qkv`, `weights` and `key_map`, which known answer 4 ties to route_1's stored texts on main
    and route_1's dry run ties to the definition. They share none of wire's own code: the adapter, `pair_terms`, `pair_weights`,
    `moved_weights`' placement, `WeightsSwap`. Checks:
    - 15a: o_proj's outputs at the deciding rows of the first step are within route_1's identity tolerance (1e-3 relative). With the
      pairs read in the wrong order on route_1's side, they are not.
    - 15b: the decoded texts are equal, under the near-tie rule of known answers 2 and 4. Each stops the start.

    The dry run adds a pair on the fakes' writer head, and the swapped order as the failing input. On Pythia, the same idea comes once
    there is a number to protect.
10. A mixture with one weight of 1 gives exactly the single pair's log-odds, for host 10 7 from F 12 8, host 13 2 from F 12 6 and host
    10 3 from F 12 6.
8 and 9, measured (after wire_3b_pythia stopped at 8 with cached-against-full gaps of 1.8e-4 to 7.1e-4 on log-odds against a fixed 1e-4).
   On 8 fit items and 5 of the specs, `noise_floor` scores the full forward in float32, then with the whole host in float64: the full
   forward, the cached path (prefix caches rebuilt in float64), and batched against alone. The host returns to float32 after; float32 to
   float64 and back is exact. It records:
   - item_floor: the host's own float32 error on an item's log-odds or mean log-probability;
   - score_floor: the same for a score, a mean over the items;
   - exact_cached and exact_batched: the float64 gaps;
   - the seconds and the GPU memory in float64.

   It runs on every host with the cache (OLMo's gates move to the same measured form). The rules:
   - float64: cached against full and batched against alone within 1e-9;
   - float32: the gaps over all fit items and specs within 8 x item_floor + 1e-5 (the allowance), below 1e-2;
   - score_floor below 1e-3. Single pairs on H scored up to 0.5 and seq gains per greedy step were 0.01 to 0.1, so a float32 score
     error near 1e-3 would already be worth flagging;
   - another item's cache (8) and the specs in reverse order (9) miss by 10 x the allowance.

   The step `noise_floor` in metrics.json holds all of it, before any stop. wire_2j_h (H) stopped at 8 with float64 gaps of 3.7e-7
   (cached) and 3.8e-7 (batched), against 1e-12 on Pythia. The cause: transformers' Olmo2RMSNorm casts its input to float32 inside and
   returns the input's dtype, so OLMo's "float64" pass still rounded to float32 at every q_norm, k_norm and layer norm. GPT-NeoX's
   nn.LayerNorm keeps the dtype. For the pass, every such RMS norm now runs the same arithmetic in float64 (`float64_norms`, restored
   after; the count is recorded). The rotary cos and sin stay the model's own float32 values, identical in both paths for every position.
   On a tiny OLMo-2 the gaps are 1.8e-15 with the 13 norms run in float64. Its small sizes give 0 without the fix as well, so the
   dry run's failing input is the norm itself: left as it is inside a float64 host, it returns float32-rounded values. Earlier form, kept for the record: on the real models only
   (now in both views, first's log-odds and seq's mean log-probabilities): on 20 specs (the empty spec, 9 weights specs, then 10 more weights specs on main, or out, direct and rot
   alone and stacked on H), each item's gold log-odds with the host's prefix cache equals the full forward's within 1e-4. The fakes take
   no key-value cache. The dry run runs it on the tiny random OLMo-2 with transformers' own cache, on four made-up items deciding at
   rows 10, 12 and 13 of 14, so the rows counted from the prefix have a gap. It uses ten specs of every part except heads and passes; given
   each item another item's cache, it fails. Both tiny-OLMo-2 tests also pass under transformers 4.57.3, the instance's pin, in a
   side environment.
9. On the real models only: weights-only specs scored 32 to a forward give each item's gold log-odds within 1e-4 of the same specs
   scored alone on the prefix cache. It is checked on 40 specs, past one batch: known answer 8's weights specs, then single pairs. The
   dry run runs it on the tiny OLMo-2 under both transformers versions, with 40 specs and one item without deciding rows. Compared
   with the specs in reverse order, it fails.

Registered failing inputs (dry run):
- an altered stored row for 2 and for 4, an altered reference for 3, a non-empty spec for 1's rule;
- the screen with its sign flipped for 5, the pair read in the wrong order for 6, a decode list of every dev item for 7;
- F's weights under the cosine's self-identity rule;
- a transposed cosine matrix: one off-diagonal entry, host 13 2 against F 12 6, is computed directly;
- a transposed 4 x 4 matrix given to `candidates`.

The fakes (`wire_core` in `bytegraft_dryrun_join.py`) add a head to main and the fake H whose output reaches the answer through its
attention weights; without it every weights spec scored exactly 0 on the fakes and known answer 4 would have compared nothing.

## A host of another family: Pythia 1.4B (`--host pythia`, wire_3_pythia.sh)

The host is `EleutherAI/pythia-1.4b`, pinned at commit `fedc38a16eea3bd36a96b906d78d11d2ce18ed79` in bytegraft's own loader
(`HOST_PINS`, with the config facts in `PYTHIA_CONFIG`, which `load` checks against the snapshot).
- Verified on the Hub's metadata endpoints on 2026-11-12, no weights read: public, main last modified 2023-07-09, `model.safetensors`
  2,930,002,184 bytes in float16.
- Config: GPTNeoXForCausalLM, 24 layers, 16 heads, width 2048, `rotary_pct` 0.25, parallel residual, vocab 50304, beginning and end
  token id 0.
- Seeded to `s3://pg-lineage-769063704696/weights/hf/hub/models--EleutherAI--pythia-1.4b/` (tag pythia_1b4); the seeded config
  matches the pinned facts.
- Cached, but not in the shared `infra/pg/matrix_repo_facts.json`, which is another study's generated file.

Row 0 is id 0, `<|endoftext|>`, prepended as every host's beginning token is. Pythia has no beginning-of-text token; id 0 is the
separator before each document in its training data. `args.json` and the step `host` record this.

The service reads and writes a host only through an adapter: `OlmoHost` (unchanged behaviour) and `NeoXHost`. An adapter gives:
- the layers, the attention module and its output projection;
- the attention's input and rotary terms from a hook;
- q, k and v per head with rotary;
- values per head;
- the geometry.

The host's geometry (`J.hgeo`, 24 x 16 x 128 here) is kept apart from the donors' (`J.geo`, F's 16 x 16 x 128). `NeoXHost` follows
transformers 4.57.3's `modeling_gpt_neox.py`:
- layers at `model.gpt_neox.layers`; attention `attention`, called with `input_layernorm(x)` as its first positional argument;
- one fused `query_key_value` with bias, laid out per head as [q | k | v];
- rotary on the first 32 of 128 dimensions of q and k only, no q or k norm, scale 128^-0.5;
- output projection `dense` with bias, added once after the heads are joined, so one head's slice of its input is that head's output;
- parallel residual: x + attn(ln1 x) + mlp(ln2 x). A replaced head reaches later layers, not its own layer's MLP.

On this host only `weights` single pairs `[hl, hh, fl, fh]` (hl 0..23) with a scale per part or per pair are served, with
`"donor": "S"` (score and decode) and `"other": true` (decode) since the sweep found that F's weights move Pythia. Known answer 6
checks the scaled crossed pair from S too, and 12 runs as on H.

### out and direct on Pythia (wire_3f_pythia.sh, GRAFT step 34)

On H, `out` U took the 15 `weights` pairs from 76 to 98 of 160 test items. On Pythia there was no output-level part, because U was
fitted between two models with one tokenizer and one layer count. Since the build after 540a58da8, Pythia serves `out` and `direct`
with map U; `proc` and `rot` are refused there with a reason.
- **The map** (`other_u_map`): `vocab_maps`' U fit, U′_H T ≈ U′_main, with U′ the output matrix times the final norm's gain. The rows
  are the token pairs whose byte strings are identical in dolma2's and Pythia's vocabularies (`shared_tokens`). Pythia's added
  space-run tokens count as text. A string held twice in one vocabulary is left out, and the record counts those. The split is
  the same: a seeded 90% fitted and the rest held out, with the same ridge. R = ρ Tᵀ. No task item enters the fit.
- **ρ:** main's RMS rule from H, on the same held question prompts (`--questions`, H's file). Pythia's final norm is a layer norm,
  which divides by the centered standard deviation, so ρ uses that. The record keeps the RMS ratio beside it.
- **Failing loud:** the fit stops when the shared tokens give fewer than 2 fit rows per host coordinate.
- **Cached** in wire_cache under the Pythia revision and a code key, like H's maps (step `maps`, `how` made or loaded).
- **Spec form on Pythia:** `{"part": "out", "map": "U", "layers": [[fl, hl], ...], "scale": s}`. OLMo hosts keep `"layers": [l, ...]`,
  which Pythia refuses. The documented default is `proportional_layers`: F layer l goes to host layer floor(l · 24/16 + 1/2), so
  0→0, 1→2, 2→3, 3→5 and so on to 15→23. Halves round up, so F's last layer lands on Pythia's last; Python's `round` would send 15
  to 22. The run's step `map_readout` holds the full spec.
- **Where out writes:** at the host's attention output (`dense`'s output, `NeoXWrites`). GPTNeoXLayer adds that output straight into
  the residual, x + attn(ln1 x) + mlp(ln2 x), so the layer's own MLP does not see the write. This is the place H's `out` writes:
  after OLMo-2's post-attention norm, the residual write of the attention. GPT-NeoX's `post_attention_layernorm` is the MLP's input
  norm, not a norm on the attention output, so diff_1's `DiffHybrid` must not be used there.
- **Where direct writes:** at `final_layer_norm`'s input.
- **On OLMo hosts** `out` and `direct` go through `OlmoHost.writes`, which builds the same `DiffHybrid` and `FinalAdd` as before.

Known answers on Pythia, each stopping the service:
- **19** The map's held-out error is below the mean predictor's and below the shuffled fit's. The shuffled fit is `token_fit`'s: fitted
  on the fit rows in a fixed shuffled order, tested on the true pairs. The same rule must reject a map fitted and tested with every
  shared token's host row given to another token at random (`paired_at_random`, the registered input).
  - Why not the shuffled fit itself as the failing input: the rule compares against it, so it fails by construction.
  - Why the rule has no clause "the shuffled fit is not below the mean predictor": on the fakes the shuffled fit read 0.987 against
    the mean predictor's 1.021 while the map read 2e-8. When the target's mean is near zero, the mean predictor is about as weak as a
    fit to noise.
  - On H the same three numbers for U read 0.561 (map), 0.665 (mean predictor) and 0.673 (shuffled fit), over 90,316 fit rows
    (wire_2j_h). That is the reference for a working map between two checkpoints with one tokenizer.
- **20** On 3 fit items with deciding rows, parsed again: out U (every F layer, in proportion) and direct U with S as both donors
  (`vectors(..., donors=("S", "S"))`, an exact zero) leave the gold log-odds at the first departure within the float32 allowance of
  known answer 8. From F minus S they must move it by 10 times that allowance on some item, so a write that does nothing fails.
- **21** With the whole host in float64, the logits at every row from `run` equal a reference written from GPT-NeoX's layer definition
  within 1e-9 (`write_reference`). The reference adds each out vector to layer hl's output, and the direct total to the last layer's
  output, by hooks on the layers, and reads nothing of `writes` or `NeoXWrites`. The registered input is the reference one layer
  earlier, which must miss by 100 times the tolerance.
- **8** gains four specs on Pythia: out U, direct U, direct U at scale 2, and a weights pair beside out U from F layer 15 onto the
  last host layer.
- **The map readout** after them: strict decoded counts on the check list (40 items) for out U alone and direct U alone at scale 1,
  beside the host alone's (step `map_readout`).

Only a real run can show:
- the number of shared tokens (expected 25,000 to 40,000: dolma2 has about 100,000 tokens and Pythia's tokenizer about 50,000, both
  byte-level BPE in the GPT-2 byte table);
- the held-out errors and ρ;
- whether the map carries anything (known answer 19's margin and the readout).

The fakes show:
- the fit recovering a host whose output rows are a linear image of main's (held-out error 2e-8);
- the rule failing for a random host;
- known answers 20 and 21 on a tiny GPT-NeoX of 18 layers.

Known answer 15 on this host compares a crossed spec, `[[10, 9, 12, 8], [12, 15, 12, 6], [13, 2, 13, 12]]`, on 5 check items: through
`WeightsSwap`, and through a reference written from the definition (`reference_step`, decode kind `wire_ref`). The reference reads
nothing of the adapter, `vectors`, `moved_weights` or `WeightsSwap`:
- the deciding rows are the host rows from the last prompt row on whose byte span equals an F patch's and an S patch's;
- F's softmax for each pair comes from route_1's `qkv` and `weights` on F's captured attention input;
- the placement onto the host's rows is written a second time from the spans (`placed_from_spans`): a key's own span, else the host
  row holding its last byte, else row 0, dropped after the row;
- the host's own forward runs through transformers' sdpa, with the registry's sdpa entry overridden for the forward
  (`reference_attention`). The module's own fused projection, split, rotary and values are used, the listed head's output is replaced
  inside the attention, and the module's own `dense` follows.

The two paths share only route_1's F-side primitives. The checks:
- 15a: `dense`'s outputs at the deciding rows of the first step are within known answer 13's measured allowance at each listed layer
  (the largest ratio is saved). With the pairs read in the wrong order on the reference's side they are not.
- 15b: the decoded texts are equal under the near-tie rule.

The pairs stay below layer 16, so the swapped order is still a valid F head. `decode --items test|fresh` runs on this host (dry run). `out`,
`direct`, `rot` and `heads` are refused: they need a map or coordinates shared with F. Mixtures, `add`, `donor`, `other`, `match`,
`screen` and the readout specs are refused for now.

Fit items follow the same rule as on H. A dev edit item qualifies if Pythia, teacher-forced on the prompt and the gold under its own
tokenizer, departs from the gold at some token, and F, parsing the prompt plus the gold bytes before that token, writes that token's
bytes greedily, byte by byte (`f_writes`). F is byte-level, so the host's token boundaries need no alignment. The start saves and
prints how many dev edit items qualify (step `host_alone`).

Review (`review_2026-11-12_wire_neox.md`: W 0, C 1, N 6) and what changed after it:
- C1: the client's `pairs` takes the host's geometry apart from F's: `--host-layers` and `--host-heads`, or `--run`, which reads
  `host_geo` from the run's metrics.json. On Pythia that is 24 x 16 host heads x 256 F heads, 98,304 specs. The old list had host
  layers 0 to 15 only.
- N1: Pythia's tokenizer has 25 added tokens. Ids 0 and 1 are special; ids 50254 to 50276, runs of 2 to 24 spaces, are not. The
  byte map on a host of another family now maps those to their spaces (`token_byte_map(tok, added_text=True)`), so a generated run of
  spaces is text, not a stop. OLMo's byte map is unchanged. The dry run decodes a run of spaces on the tiny GPT-NeoX; with the old map
  that decode stops there.
- N4: the step `fit` records how many fit items have no deciding row in each view (`no_deciding_row`), and the start prints it. Such
  items score 0 for every spec.
- Not changed: N2 (known answers 6, 8 and 9 use host layers below 16), N3 (1b compares the job's own decode loop, not transformers'
  `generate`), N5 (the gold tokenized apart from the context, as on OLMo) and N6 (Pythia in float32).

Known answers at start on this host, each a stop:
- 1: the empty spec is the host alone, first and seq 0.
- 1b: the empty spec's decoded texts equal the host's own greedy decode on 5 check items.
- 6: a crossed pair, alone and scaled, against the independent recomputation through the adapter.
- 7: the decode lists are outside the fit items.
- 8 and 9: cached and batched scores equal the full forward's.
- 12: other items, for when `other` comes.
- 13: the identity pair. On 20 fit items, at every layer, the host's own weights and values through the adapter equal the forward's
  attention output (the dense input), every head and row. wire_3_pythia stopped here: the largest relative gap was 7.5e-4 against a
  fixed 1e-4, and everything before it had passed. The gate now measures its own noise floor at every layer, from the captured
  attention call and the module's weights. It recomputes the output through the adapter in float32 and float64, and re-runs the module
  itself in float64 (`forward64`). Per layer it records:
  - a: adapter float32 against the forward;
  - b: adapter float64 against the forward;
  - c: adapter float32 against adapter float64 (the adapter's own float32 error);
  - e: the forward against its float64 re-run (the forward's own float32 error);
  - d: adapter float64 against the module's float64 re-run;
  - the largest absolute attention score.

  The rule: d within 1e-9 at every layer (in float64 both compute one quantity), and a within 4 times max(c, e) plus 1e-6, below 1e-2.
  At the worst layer, three wrong readings (values rolled across heads, q and k without rotary, the next head's slice) must miss by
  100 times the allowance. The record also holds the worst layer's head and row with the largest score there, and the forward's facts:
  attention implementation, parameter and buffer dtypes, TF32 flags, SDPA backends. It is saved to `metrics.json` before any stop.
  If the forward's own float32 output is as far from float64 as the adapter's is, the gap is rounding. Pythia has no q or k norm, so its
  scores are larger than OLMo's, which amplifies rounding through the softmax.
- 14: F's moved weights sum to 1 at every deciding row.

Known answers 13, 14 and 1b now also run on H and main. The start prints the host alone's decoded counts on the check and select lists
and its teacher-forced exact.

The dry run checks the adapter on a tiny random GPT-NeoX from transformers' own code, under 5.22 and 4.57.3:
- 13, failing with values rolled across heads or with q and k unrotated;
- the host side of 6, failing on another head's slice;
- 8 and 9, failing with another item's cache;
- 14, failing with the weights scaled by 0.9.

It also runs the whole service with an 18-layer tiny GPT-NeoX as the host (`wire_neox_core`).

## Right items in every fit set; the review of 1d1f69405 (site)

**Right items** (`edit_fit`, every task with a written answer). The fit items had been items the host gets wrong, so a wiring that
breaks items the host had right still climbed. On spell (`wire_2u_h`) the greedy reached seq +0.396 on 39 fit items, and its ten pairs
took H from 46 to 33 of 80 test items, as much as the controls did.
- **The fit set now holds two kinds** (`kind`):
  - `departs`: the departing items as before (the host departs, F writes the departing token);
  - `right`: from the same unreserved candidates in the same seeded order, as many items on which the host is right (teacher-forced,
    argmax the gold token at every position) and F is right too (F writes the whole gold's bytes greedily). Fewer when fewer exist.
    Each is read at the first answer token.
- **Scores:** first, seq and exact are means over both kinds, so breaking a right item costs score. The host alone's exact is then not
  0; every score result carries `host_alone`.
- **Records:** per task, `fit_departing`, `fit_right` and `right_available` are printed and stored.
- **Defaults:** with the default arguments the departing items keep their ids. The fake hosts have no right items.
- Yes or No tasks were already balanced, the host right or not (`kind` yes_no).
- **Known answer 3** on main scores the departing items only, the set select_1 scored.
- **Dry run:**
  - `test_right_items`: on a toy host, a wiring that mends two departing items and breaks two right ones has seq above 0 on the
    departing items alone (the old set, the registered input) and below 0 on the set with the right items.
  - `test_edit_fit`: with a stubbed departure making one item right, it joins the fit set as `right`, and the departing items keep
    select's order.

**From the review of 1d1f69405:**
- **N2:** the site maps' dev prompts leave out this run's check, select, test, fresh and fit items, by id and by context
  (`site_dev_prompts`; fewer per task where fewer remain). The site cache key now holds those ids, so the maps are fitted again once.
- **N1, known answer 27f:**
  - the host's residual at R's layer is fitted to a fixed asymmetric linear image of itself (`image_matrix`);
  - applied through `site_writes` to two held-out prompts' rows, it must reproduce the image within 0.01;
  - the input: the same map with its linear part transposed must not.
  - Fake H: error 3.0e-6, transposed 0.91.
- **N3:** a site spec (R) is in known answer 8's float64 pass (`probe_extra`, scored through `score_site` on the cached and the full
  path), so a site write on the cached path must equal the full forward exactly. The site block now runs before known answers 8 and 9.

## A donor site through a fitted map into a host site (`site`; GRAFT step 42)

`{"part": "site", "from": {"layer": l, "kind": "resid"|"attn"|"mlp", "what": "F"|"F-S"}, "to": {"layer": l2, "kind": "resid"|"attn"},
"map": "fit", "scale": s}`, with `"donor": "S"` for S in F's place (the control) and `"other": true` in a count. At the deciding rows,
the donor quantity goes through a ridge map and is added at the host site.

**Sites:**
- **Donor (F's or S's own parse, rows matched by byte span as everywhere else):**
  - resid l: the residual stream entering body layer l, l from 1 to 16. It is layer l − 1's output, which `capture` keeps; 16 is the
    final norm's input. Layer 0, the embedding output, is not kept and is refused.
  - attn l: the layer's attention write into the residual (its own post_attention_layernorm of o_proj's output).
  - mlp l: the MLP block's write (post_feedforward_layernorm's output). It costs one more donor forward.
- **Host:**
  - resid l2: the input of layer l2 (`ResidIn`, a pre-hook). l2 equal to the layer count is the final norm's input, written as
    `direct` writes.
  - attn l2: the attention write, where `out` writes: OLMo-2's post_attention_layernorm output, GPT-NeoX's dense output, Llama's
    o_proj output (`attn_write`).

**The map (`fit_sites`):**
- **Rows:** ordinary prompts, matched by byte span:
  - the first 300 question prompts plus 25 dev contexts per task (no answers), as `proc` was fitted on H;
  - the next 50 question prompts held out;
  - the host's row 0 (the beginning of text) left out.
- **Fit:** closed-form ridge with a bias. Its weight is chosen on the held-out rows from map_1's grid (`BJ.choose_ridge`). The same is
  done on the rows paired at random: prompt k's donor rows against prompt k + 1's host rows, permuted.
- **No task label and no gold** enter the fit. The dev contexts can include the dev lists' prompts, without their answers, as `proc`
  did.
- **Which model the map is fitted from:**
  - for `F`, from F's site;
  - for `F-S`, from S's site. S is the plain model the difference is taken against, and its rows are the same byte patches as F's.
    main's rows are tokens, and on Pythia and Llama they would need a second span matching.
- **Applying it:** a value goes through the whole affine map (the host site's vector it predicts). A difference goes through the
  linear part only (the bias cancels). With donor S in F's place, F − S is exactly 0.
- **Storage:** fitted on request, in one pass for every pair a request lacks. Kept in memory (`J.site_maps`, at most SITE_MAX = 256,
  a refusal beyond that) and in the cache store under `sitemaps/<host revision>/<code and prompts key>/<model>_<kind><layer>_<kind><layer>`.
- **Record per fit** (metrics step `site_maps`): rows fitted and held, the ridge factor and whether it sits at the grid's edge, the
  held-out error, the mean predictor's error, the error with rows paired at random, the map's bytes, the pass's seconds and keys.

**Where it works:**
- score and count on H, Pythia and the Llama hosts, alone or after weights parts. A greedy takes site candidates.
- Refused: on main, in a decode, beside out, direct, rot, heads or donor_off parts.
- `score_site` and `count_items` parse the donors once per item and view, then do one host forward per spec.

**Client:** `grid --from resid:4:F-S,... --to resid:14,... --scales 0.25,0.5,1 [--wiring w.json] [--controls]` writes one spec per
donor site, host site and scale. With `--controls`, each spec is followed by the same spec with S in F's place and with another
item's donors (count only).

**Known answers 27** (H, Pythia, Llama; one fit pass at start). The sites are late ones: the fake F differs from S only from layer 12
on.
- **R:** S's residual entering layer 14 into the host's at the proportional layer.
- **At:** S's attention write at 12 into the host's at the proportional layer.
- **Fi:** S's residual at the final norm's input into the host's.
- **self:** the host's residual at R's layer to itself.
- **(a)** self has a held-out error at most SELF_TOL = 0.01. The input is the same fit on rows paired at random, which must be
  above it.
- **(b)** R beats the mean predictor. R's map on rows paired at random (the input) is at or above the mean predictor's error less
  RANDOM_TOL = 0.01.
  - Recorded beside it, not gated: the random map's F − S write, scaled to the real write's energy on three fit items, against R's.
    Each is the mean absolute change in the fit items' gold log-odds.
  - The energy is matched because a random map's raw size follows its ridge weight, not what it learned.
  - It is not gated because, across families, whether F − S through a fitted map moves the host more than through a random map is
    the question step 42 asks. On the fake Pythia, whose map barely beats the mean predictor (0.464 against 0.488), the random write
    moved more (1.8e-6 against 1.4e-6). As a gate it would stop a session on the outcome.
- **(c)** R with S in F's place scores exactly 0, and R with F does not.
- **(d)** On H, a readout, not gated:
  - per layer, the held-out error of S's attention write mapped into H's (ridge) against `proc` (Procrustes, no bias), on the same
    held-out rows;
  - the score of the 16 site parts against out proc on every layer.
  - The fits differ by construction: ridge with a bias against Procrustes; S's byte patches against main's tokens; each model's own
    post-attention norm against S's norm on both.
- **(e)** In float64, R, At and Fi through `run` against `site_reference` (independent hooks at the layer's definition: the previous
  layer's output, the final norm's input by a pre-hook, the attention write's module), and against it one layer earlier (the input).
  Fixed random maps stand in for the fitted ones, because a fitted map can be near 0 where a host site barely varies.

**On the fakes** (the fake H, one fit pass in about 3 s): all of (a), (b), (c) and (e) pass.
- self error 1.5e-6.
- R held-out error 0.67 against the mean predictor's 0.76, with random pairing 0.757.
- (b)'s recorded moves are 1.1e-9 (real) against 5.7e-10 (random, at the real energy). The fake H's answer reads one coordinate
  through a running mean and barely moves, so this shows the plumbing, not power.
- (e)'s gaps are 0, and one layer earlier 0.16 to 0.27.

**Launch scripts:**
- `wire_2v_h.sh` and `wire_3o_pythia.sh`: the four word edits.
- `wire_2w_h.sh` and `wire_3p_pythia.sh`: contains_word.

## Fit items only outside the check and select lists (after wire_2t_h stopped at known answer 7)

wire_2t_h (spell and spell_inverse on H) stopped at known answer 7: `decode_inside_fit` was `["dev:spell:0001"]`. Spell had 29 of
100 dev items qualifying. Select's rule (`SEL.fit_items`) reads the whole seeded order, so with fewer than 20 qualifying items before
the 40 reserved for the check and select lists, it took one of the reserved.
- **New rule** (`edit_fit`, every task with a written answer): candidates are only the items before the reserved ones. The fit set is
  the first FIT_PER_TASK of them that qualify, or every one that qualifies when fewer do.
- **Stop:** the start stops only below min(FIT_MIN = 10, FIT_PER_TASK) per task.
- **Records:** the counts per task are printed and stored: candidates, reserved left out, qualifying, fit, asked.
- **Edit tasks:** where 20 qualify before the reserved items, these are select's items, id for id. Every earlier start on the four
  word edits passed known answer 7, so their fit items are unchanged. Their recorded `qualify` now counts the candidates only.
- **Yes or No tasks** (`yes_no_fit`) already left the reserved items out. They now keep as many of each answer as F writes of the
  scarcer one, up to 10 each, and stop under the same minimum.
- **Known answer 7** is unchanged.
- **Dry run** (`test_edit_fit`):
  - setup: the fake del_word items; as many fit items asked as qualify; the lists reserving the items from the last qualifying one on;
  - expected: every qualifying item but that one, none reserved;
  - registered input: select's rule over the whole order takes the reserved item;
  - a minimum above what qualifies stops the start with the counts.

## The batched score path in the dry run (after wire_2q_h's lost start)

`wire_2q_h` (from 1c0af8c3c) passed every gate. Then the service exited on its first batched score request with KeyError 'kv_batch'.
The new `host_alone` field looked up the baseline by the result's path name, and the batched path is named `kv_batch`. Its baseline
is "kv".
- **Fix:** `summary` now attaches `host_alone` from the same baseline path it uses for the gains, and `score_results` copies it.
- **Why the dry run missed it:** the stand-in hosts ran without the key-value cache (`use_kv` was `core == "real"`), so no score
  request in the service dry run ever reached `score_batch`.
- **Now:** `--kv` turns the cache on for a stand-in host of another family. The fake quote rule (`qq_quote`) reads the token before a
  cached forward's first row from a mark on the prefix cache. The Pythia and Llama service starts run with it, and their known
  answers 8 and 9 run.
- **`every_kind`,** on H, main, Pythia and Llama, sends one request of every kind the client sends and checks the fields the client
  reads:
  - a sweep of BATCH + 1 = 33 single pairs in one request. On Pythia and Llama this is one full batch and a remainder, with every row's
    path `kv_batch`. The fake H and main take no cache, so there it runs unbatched;
  - the empty spec's score alone;
  - a count and a decode;
  - a donor_off score;
  - an oracle count;
  - the service greedy and its progress file;
  - match and screen, refused on Pythia and Llama.
- **Main** now serves requests in the dry run; before, it only started.
- **Registered input:** with the old line put back, the Pythia service exits on its first batched score request, and the client stops
  with "the service has shown no life for 302 s".

## Tasks beyond the four word edits (`--tasks`; GRAFT step 36, first half)

`--tasks` names the tasks of the fit items and of every list, from the bank's twelve (`bytegraft_items.TASKS`). The default is the four
word edits. A name not in the bank stops the start, and so does a task set with no qualifying dev item. Where each list comes from:
- **Fit items, and the check and select lists:** the bank's dev set, which holds 100 items per task. The fit items are chosen task by
  task in the order named: select's rule on a task with a written answer, the balanced rule on a Yes or No task (below).
- **test:** join_3's items, which hold 40 per task for all twelve tasks (the same file as for the edits).
- **fresh:** pair_1's fresh ids, which hold 20 published items per task for all twelve.
- **Kept out of the dev lists:** the sentences or words of the test items and, since the review of 2828f39cb (N4), of the fresh items.
  On the bank's files, 0 of the 20 fresh items of each of contains_word, spell, spell_inverse and the four word edits shares its
  sentence or word with a dev item of its task, or of any task (for the three new tasks also compared in lower case). So no
  list changes; the start prints and
  stores the count left out (`dev_left_out_for_fresh`). 4 of the 20 fresh contains_word items ask about a word that a dev item also
  asks about, in another sentence; the unit of the bank's split is the sentence.

With the default tasks named, the fit items and every list are the default start's, id for id (the dry run's second H start). The tasks
are part of the fit states' key. Without `--exact-spec` on a non-default task set, there is no known wiring, so:
- known answers 16 and 22 run on the host alone, and counts are marked not tied to decodes;
- known answer 23 does not run;
- known answers 24 and 26 use `OFF_PAIRS`.

Facts per task, from the bank and from a probe on the fakes:
- **contains_word.**
  - The answer is Yes or No, with a closing `"` and no space before it. `strictify` gives `Yes"`.
  - **The fit rule is balanced** (`yes_no_fit`, the review of 2828f39cb, B1). Select's rule (the host departs, F writes the gold) took
    the host's bias: a host that says Yes to everything departs only on No items, so every fit item would have gold No, and a wiring
    that only flips the host's default would gain on seq, first and exact while netting about zero on a balanced list. Now:
    - in select's seeded order for the task, leaving out its last decode-per-task + select-per-task items (the check and select lists'),
      every item on which F writes the gold (Yes or No) greedily from the prompt, whether or not the host is right;
    - then the first FIT_PER_TASK / 2 of each answer (10 and 10 by default), kept in that order;
    - each is read at the first answer token, the prompt's last row; there is no departure;
    - the start stops with the counts when F writes fewer than that of an answer.
    The start prints and stores the balance, F's right count per answer among the candidates, and the host alone's teacher-forced right
    count on the fit items per answer. seq is then the mean gain over a balanced set, and a wiring that flips the default loses on the
    items the host had right, so seq can fall.
  - **Where the service had assumed the host alone scores 0 on its fit items.** first and seq are gains over the host alone on the same
    items, so they hold. share and exact on fit items are absolute: on the edit tasks the host alone's share is 0 by construction, so
    they read as gains; on a Yes or No task they do not. Every score result now carries `host_alone: {share, exact}` beside them, the
    start prints the host alone's share at the first token, and `host_alone` in metrics stores it. Both greedies start from the start
    spec's scored value, not from 0, so they hold. The docstrings that said "at the host's first departure" name the Yes or No case.
  - The published Yes share is 505 of 1000. A count or decode on such a task stores beside it the Yes golds, the Yes answers written
    (count: the first argmax token; decode: the text), and the right count on Yes golds and on No golds (`yes_no_marks`). A host that
    says Yes to everything, or a wiring that flips the default, shows in one line.
  - The oracle is refused there (`task_reason`): nothing is copied.
  - On the fakes: the service dry run's dev set holds only the four word edits (6 each, golds "QQ"; the earlier note here gave the
    boot's items by mistake), so its start with `--tasks contains_word` stops with "F writes the gold on {'Yes': 0, 'No': 0} of 0".
    The in-process test builds 6 contains_word items, golds alternating in select's order. The fake F writes only Q, so it writes no
    gold and the rule stops with the counts. With F's check replaced by a rule (every Yes and every No but the first), FIT_PER_TASK 4
    gives 2 Yes and 2 No, the first F-right of each in order. The fake host is right on 0 of the 4, which equals the share an empty
    spec reads on them (a check only at 0 on the fakes). The registered inputs that stop: the last item left to the decode lists (F
    right on 1 No), and F right on Yes only.
- **spell** (`Spell out the word " cat ".` → ` c a t`) and **spell_inverse** (` c a t` → ` cat`).
  - The fit rule selects the items where the host departs at some letter and F writes that letter.
  - On the fakes, a probe built 6 items per task on six toy words; 0 of 6 qualify for each (the fake F writes only Q).
  - The oracle is refused there (the review of 2828f39cb, N1), and known answers 26 do not run. The letters (spell) or the word
    (spell_inverse) are not whole host tokens of the prompt, so the pointer is unset almost everywhere and the oracle reads as the host
    alone; 26c's count margin would then stop the start.
- **What assumes an edit task:**
  - The deciding rows (from the last prompt row on, where F's, S's and the host's spans meet) do not.
  - The other-item control's row matching "from the end of the last line" (`align`) is defined for any task. On contains_word the other
    item's sentence and word differ, so only the answer's rows and the shared template meet.
  - The oracle assumes copying whole tokens (above): refused on the Yes or No and the spell tasks.
  - H's known answer 2 reads the word items of join_3 whatever the tasks, as before.
- **Launch scripts:**
  - `wire_2q_h.sh` and `wire_3j_pythia.sh`: contains_word.
  - `wire_2r_h.sh` and `wire_3k_pythia.sh`: spell and spell_inverse.
  - All four run without `--exact-spec`.

## The boring explanation, tested: the oracle donor (GRAFT step 41)

`{"part": "weights", "pairs": [[hl, hh, 0, 0], ...], "donor": "oracle"}` is a hand-made pointer with no donor network. It uses the gold,
so it is a control, never a method:
- every result and board row with it carries `uses_gold: true`;
- a greedy refuses it as a candidate or start;
- it takes no add, no other and no mixtures, and the donor head fields must be 0.

It works in score, count and decode. At each deciding row it sets, every wired host head's weights become all weight on one host row.
At rows it does not set, the head keeps its own weights (`WeightsSwap` writes only the set rows).

**Changed after the review of f2cb45be1** (blocking, swap items):
- The earlier rule matched bytes with no token boundary and took the first match anywhere. On a swap, the middle words landed on
  instruction bytes (" a" inside " and"); the reviewer found 3 of 25 smoke swap items wrong.
- **Whole tokens:** a source is now an occurrence that starts at a host token's start and ends at a host token's end, in the host's
  tokenization of the last line.
- **Search order:** a token not found at or after the cursor is looked for inside the sentence segment, then anywhere in the line.
- **The sentence segment:** the quoted segment (quotes paired from the line's start) whose matching blocks with the gold hold the most
  bytes. By the longest single block, ' mouth "' in a swap instruction beat the sentence, 7 bytes to 6.
- **Simulated** with word-level tokens on the bank's published items, 1000 per task: no item sends a sentence word outside the sentence
  on any edit task.
  - Words pointed into the instruction: 1007 on ins_word and 1016 on sub_word (the inserted and substituted words), none on del_word or
    swap_word.
  - About 6 words per task have no whole-token source.
  - Where a tokenizer merges the sentence's closing quote with the period (` ".`), the gold's closing ` "` takes the answer marker's
    ` "`, a token with the same bytes.
- **26b** now checks the pointed token itself: it ends exactly where the source ends, and the source starts at a token's start.
- **26c** on a real start also gates the check list's count. Under the next item's golds it must be at least 3 below the count under
  the true golds (20 items). That part runs when the true golds' count reaches 3; the fakes cannot run it (all golds are "QQ").
  The margin was set against `wire_3i_pythia` (from f2cb45be1, where the pair was recorded and not gated; all 26 gates true): 12 right
  under the true golds and 2 under the next item's, of 20 check items, with the 15 host heads of `wire_exact_pythia_15.json`; the
  pointer set at 38 of 38 deciding rows. The gate's record stores this (`count_margin.set_against`).
- The pointer toy holds a swap: both exchanged words and a middle " a" (a prefix of the instruction's " and") point into the sentence.
- The client's `top` leaves rows that use the gold out: they are controls, not wirings.

**The pointer** (`oracle_pointer`, the object under test; the alignment as first committed, now changed as above):
- The source is the prompt's last line (instruction and sentence), as bytes. It is aligned with the gold through its closing, token by
  token in the host tokenizer's tokens, by `token_sources`:
  - a cursor starts at the opening quote of the quoted segment that holds the longest block the line and the gold share (the sentence);
  - each gold token takes its next occurrence at or after the cursor, which moves past it;
  - a token not found there takes its first occurrence in the line (an inserted or substituted word, in the instruction), and the
    cursor stays;
  - else it has no source.
- At deciding row r, the bytes written so far are those of the answer's tokens through r. When they are not a prefix of the gold (the
  host has left the gold), or the gold is all written, the pointer is not set. In decode this is the host's own text.
- The piece about to be written runs to the end of the gold token that holds the offset. Its source is that token's source, moved by
  the offset within the token.
- The pointed row is the host row whose token holds the source span's last byte.
- **Two alignments were tried first and failed** on a toy in the dry run, with an inserted word before copied ones:
  - difflib's Ratcliff/Obershelp matched the inserted " apple" to the instruction first, which left " cat" to its first occurrence,
    also in the instruction;
  - a byte-level longest common subsequence taken as late as possible scattered single bytes onto the text after the sentence.

Known answers 26 (on 3 fit items, at the host heads of the exact-spec file's weights parts, or `OFF_PAIRS`'s):
- **26a:** the pointer emptied on a view where it sets a row gives exactly the host alone; the registered input is the real pointer,
  which does not.
- **26b:** at every set row, the line's bytes at the source equal the piece, and the pointed row's token holds the source's last byte,
  found a second way from the tokens' byte ends; the registered input is every pointed row moved one back.
- **26c:** the pointer depends on the item: another fit item's gold of the task gives another pointer. It runs only where some gold
  differs from its replacement. The start-up stores, beside it, the count on the check list with the true golds and with the next
  item's golds.
- **26d:** the weights are one-hot and sum to 1, and a single wired head writes exactly the host's value at the pointed row; the
  registered input is the value one row earlier.
- **On the fakes** every gold is "QQ", which is nowhere in a fake prompt. The pointer is set only at the row that writes the closing
  quote, 26c cannot run, and the dry run's toy with word tokens checks the pointer's rules and its dependence on the gold.

Launch scripts: `wire_2p_h.sh` and `wire_3i_pythia.sh`.

## How much of F a wiring needs: donor_off (GRAFT step 40)

Every join so far runs the whole donor beside the host. A spec may now switch off named parts of F's body:
`{"part": "donor_off", "heads": [[layer, head], ...], "mlps": [layer, ...], "with": "mean" | "S"}`, beside weights parts that read F.
- It is served in `score` and `count` (not decode), on every host.
- One forward of F runs on its clean parse's bytes and boundaries (`ablated_state`). Each listed head's output (its slice of o_proj's
  input) is replaced at every row. So is each listed MLP's output (post_feedforward_layernorm's output, the block's addition to the
  residual). The replacement is either:
  - "mean": the mean over the prompt's rows (F's rows whose bytes end within the prompt), the same value at every row;
  - "S": S's value at the row holding the same last byte (`s_rows`; for a byte S has not closed yet, S's last row).
- The heads the wiring reads get their weights from that forward and are moved onto the host's rows as usual (`off_vectors`).
- A pair that reads a switched-off head is dropped from the wiring (`kept_wiring`): that host head keeps its own weights.
- **Changed after the review of 55b416c84:**
  - B1: the mean was taken over all rows. In count and in the seq view those include the gold tokens after the one predicted, so later
    answer bytes reached the deciding rows; the mean is now over the prompt's rows only.
  - Before, a switched-off read head gave S's weights or uniform ones, and uniform weights could make a head look needed.
  - Hooks come off through a context manager, so an error mid-forward cannot leave F altered.
  - A score or count request with a donor_off spec scores its first donor_off spec's wiring on 3 fit items before and after the
    request, and stops on any difference.
  - The float64 pass of known answers 8 and 9 also covers a cached out spec and a cached direct spec where the host has them (on H,
    out U on every layer and direct U; on another family, `map_specs`).
- **Not switched off by this build:** F's byte embedding and local encoder, the pooling of bytes into rows, the boundary predictor (the
  clean parse's boundaries are kept, so the rows do not move), and the decoder and LM head after the body (they run, but nothing reads
  them).
- **The stored fit states hold the clean F**, so a donor_off spec recomputes. Per item and view, the donors are parsed once per request
  (shared by every donor_off spec in it). Each spec then costs one more F forward, the moved weights at its layers, and one host forward.
- **Cost:** known answer 24's record measures the seconds per item and view (parses; each spec) and turns them into estimates for 80
  fit items (both views) and 120 select items. That is a real-run number. My estimate before it is about 1 to 2 s of parses per item
  and view, and about 0.2 to 0.3 s per spec.
- **Client:** `offlist` writes the standard list (273 specs); `offsteps` writes the cumulative specs from its results.

Known answers at start (24a to 24d), on 3 fit items, under the exact-spec file's weights parts. They are restated after the review:
- (a) nothing switched off gives the clean score exactly.
- (b) a read head of the top layer, switched off, gives exactly the wiring without its pairs: its output reaches no other read head.
  The registered input is that the pairs are gone from the wiring run. Above and below are as before.
- (c) every head and MLP switched off, by mean and by S, drops every pair and gives exactly the host alone. The registered input is the
  clean wiring, which is not the host alone.
- (d) on the seq view, which has answer rows in F's parse, the mean over the prompt's rows. The registered inputs are a mean that also
  takes the first answer row, another head's mean, and S's rows moved by one; each must exceed the tolerance (1e-5).
  - One answer row moves a mean over hundreds of prompt rows by little: 6.2e-5 on the fake H (440 prompt rows, 2 answer rows), against
    passing gaps of 1e-7. A hundredfold margin is therefore not asked of that input.

The earlier statement follows. Under the exact-spec file's weights parts: Without them the wiring is `OFF_PAIRS`:
known answer 10's three pairs, and [4, 3, 13, 4]. That pair is there because on the fake H the other three moved the score by 3e-9 under
every replacement, so 24c's registered input had no room; a probe found host head 4 3 the one the fake hosts answer to (about 0.7 in
log-odds).
- **(a)** Nothing switched off gives the clean score exactly.
- **(b)** One of the wiring's own heads switched off changes its moved weights. A head and an MLP in the layer above every head the
  wiring reads change none of them, exactly. The registered input is the same one layer below that top layer, which must change them.
- **(c)** Every head and MLP given S's gives the wiring fed from S within the fixed float32 ceiling (0.01), and the wiring's heads read
  exactly S's stored moved weights. The registered input, every part given its mean, must miss those weights by 0.1.
- **(d)** In float64, the replaced outputs equal their definitions: the mean over the rows, and S's at the rows, which the check finds a
  second way. The registered inputs are another head's mean in place of the head's own, and S's rows moved by one.

The brief's (b) and (c) assumed that switching off a head replaces only its output. Under that reading neither can hold:
- a head's own weights depend only on its layer's input, so switching it off would not change them;
- F's query and key projections are not S's, so feeding F every part's S output does not make F's chosen heads compute S's patterns.

The weights rule above (S's weights, or uniform) makes both hold.

### The float32 gates read a fixed ceiling (after wire_4_smollm2)

wire_4_smollm2 stopped at known answers 8 and 9: largest gap 0.0017 against an allowance of 2.0e-4 (8 x item_floor 2.4e-5 + 1e-5).
- In float64 the cached path equals the full one (1.1e-13), so 0.0017 is float32 rounding.
- The floor was measured on 8 probe items under the first 5 specs, all weights specs. The largest gap came from 8's bigger writes.
- This was the third start lost to a float32 allowance derived from a floor measured on a few items, after 13 and 8 on Pythia.

**The new rule:** the float64 pass is the check of the logic (1e-9). A float32 gap is gated only by the fixed ceiling 0.01, and the
failing input must miss that ceiling by 10 times (0.1). The measured floor and allowance are still recorded beside each gate, and
nothing is gated on their ratio.

What each changed gate reads now, with its failing input:
- **13:** per layer, adapter against forward ≤ 0.01 in float32, and ≤ 1e-9 in float64 against the module's own float64 re-run. The
  three wrong readings must reach 0.1; on the real runs they read 0.78 to 1.6.
- **15a** (a host of another family): the largest relative gap of dense's outputs ≤ 0.01. The pairs swapped on the reference side must
  reach 0.1; on the real runs they read inf (gaps 0.0).
- **8 and 9:** gaps ≤ 0.01 in float32, exact in float64, and score_floor ≤ 1e-3. Another item's cache and the specs in reverse order
  must reach 0.1; on the real runs they read 12 to 20.
- **20:** S minus S within 0.01 (it reads exactly 0). F minus S must move the gold log-odds by 0.1 on some item; on the real runs it
  moved them by 3.3 to 6.2.
- **24c:** every part given S's within 0.01 of the wiring fed from S. On the first item the wiring's heads must read S's moved weights as
  the fit states hold them (within 1e-6). The registered input, every part given its mean, must miss S's weights by 0.1.
  - The scores of the wiring fed from F and of the host alone are reported beside.
  - On the fake H all four scores (S's, F's, all-mean, host alone) sit within 0.004, because that host barely answers to any wiring on
    its items. So no score-level input had room there, and the input was moved to the weights the score reads.
- **21** was already float64 with a fixed tolerance (1e-9); unchanged.

Launch script: `wire_4b_smollm2.sh` (wire_4's arguments).

### Review of 263113073 and af94c9a4a (B1, N1 to N8), folded in here

- **B1:** a greedy by count reads only check or select, never the final-read lists; `sgreedy` offers only those, and each greedy board
  row names its list.
- **N1:** the fit key now covers bytegraft_lib (every donor parse) and bytegraft_items. Known answer 25 recomputes one fit item's
  vectors at start and compares them with the stored ones, within 1e-6 relative. The registered input is another item's states, and in
  the dry run that item's stored seq vectors negated (a stale load) stops the start at 25.
- **N2:** known answers 8, 9 and 16 read fit items at an even step through the list (`spread`), so they span the tasks.
- **N3:** on a host with no wiring given, every score and count result and its board row carry `tied_to_decodes: false`, and the texts
  of gates 16 and 22 say it was the host alone.
- **N4:** a greedy's progress file says `stopped`.
- **N5:** `load` stops when a host's checkpoint misses a weight, other than a tied output matrix.
  - Pythia's old `attention.bias` and `attention.masked_bias` buffers do not reach the unexpected-keys check. In transformers 4.57.3,
    `GPTNeoXPreTrainedModel._keys_to_ignore_on_load_unexpected` lists them, and `_adjust_missing_and_unexpected_keys` removes them
    from the loading report.
  - That function also drops a tied group's missing key and old `rotary_emb.inv_freq` keys.
- **N6:** on a Llama host, known answer 21's write and reference touch one tensor, so it checks the layer, the rows and that the write
  happens; the vector itself is left to 19 and 20.
- **N7:** the reviewer found `bg_session.sh`'s commit check right (`PG_GIT_SHA` is a 12-hex short sha, or "unknown", which it rejects).
- **N8:** stop.json is read at most every 20 s, and a batched weights-only chunk runs to its end first.

Launch scripts: `wire_2o_h.sh` (wire_2n's arguments) and `wire_3h_pythia.sh` (wire_3g's).

## Llama-type hosts: SmolLM2-1.7B and DeepSeek-Coder 1.3B (`--host smollm2`, `--host dscoder`; GRAFT step 38)

The adapter is `LlamaHost` (`bytegraft_host_llama.py`), written by the second builder against transformers 4.57.3 and checked by
`bytegraft_dryrun_host_llama.py`, which the full wire dry run now runs.
- Layers at model.model.layers; q_proj, k_proj and v_proj apart, no q or k norm, rotary on the whole head.
- The output projection is o_proj; the final norm is an RMS norm.
- A sequential pre-norm residual: x + self_attn(ln x), then that plus mlp(ln of it).

The service dispatches by host (`OTHER_FAMILY`: host to model key and adapter). Both hosts are kept unseen for the swarm (`UNSEEN`).

**Pins** (`HOST_PINS`, with the verified config facts in `HOST_CONFIGS`, which `load` compares):
- `smollm2`: HuggingFaceTB/SmolLM2-1.7B at effd688a12921b4cc83e3312b6feb579f70f9c71. 24 layers, 32 heads (32 key-value heads), width
  2048, intermediate 8192, rms_norm_eps 1e-5, rope_theta 130000, no rope scaling, no attention bias, tied embeddings, bos = eos = 0,
  vocab 49152.
- `dscoder`: deepseek-ai/deepseek-coder-1.3b-base at 5c35001666790ef534566439e4976b0c275eeb48. That snapshot is the repository's
  refs/pr/3, the conversion bot's model.safetensors; main (c919139c...) holds only a .bin, which the seeder skips. 24 layers, 16 heads
  (16 key-value heads), width 2048, intermediate 5504, rms_norm_eps 1e-6, rope_theta 100000, linear rope scaling with factor 4 (in
  4.57.3 the inverse frequencies are divided by 4), untied embeddings, bos 32013, eos 32014, vocab 32256, 16384 positions.
- Both are stored in bfloat16 and loaded in float32. The configs were read from the weight cache's config.json by the coordinator.
- `load` asserts that a host loads as transformers' own class (`LlamaForCausalLM`; `GPTNeoXForCausalLM` for Pythia), although it
  loads with trust_remote_code. It also asserts that no unexpected checkpoint key is a bias: DeepSeek-Coder's attention_bias was not
  verified, and a config that leaves biases out while the checkpoint holds them would load without them. It prints the unexpected
  and missing keys.

**What changed in the service:**
- A weights pair's host head is bounded by the host's head count (`pair_reason`, `spec_reason`'s `host_heads`), since SmolLM2 has
  32 heads.
- `out` writes at o_proj's output (`NeoXWrites` through the adapter). The layer's own MLP reads the write, unlike on GPT-NeoX.
- Known answer 21's reference (`write_reference`) adds an out vector to the attention module's output on a Llama layer, and to the
  layer's output on GPT-NeoX's parallel residual.
- Row 0 is the tokenizer's beginning-of-text id, asserted equal to the config's bos_token_id. The step `host` records its token, the
  adapter, the byte map's size and the output rows.
- The U map across tokenizers, `out` and `direct`, and known answers 19 to 21 serve any host of another family. The maps' and fit
  states' keys carry the host's revision and adapter.
- `--exact-spec` is optional on an unseen host. Known answers 16 and 22 then run on the host alone, where the right-item rule does not
  apply. The step `counts_tied` (tied_to_decodes false) and a loud line say that counts on this host are not yet tied to decodes.
- Known answer 23 needs a wiring that raises seq, so it does not run there.
- The map readout decodes out U and direct U, which is a result on the host, so it does not run on an unseen host. Known answers 19
  to 21 still check the map's machinery.
- Launch scripts: `wire_4_smollm2.sh` and `wire_5_dscoder.sh`. Each is to be run once, to pass the start-up checks and print the host
  alone's counts, and then stopped.

**A stop inside a request.** stop.json is now read during a request, at most every `--stop-every-s` seconds (20), and kept once seen:
- a score reads it before each spec it scores alone (the batched weights-only specs are one block);
- a decode, before each spec;
- a count, before each item;
- a greedy, before each step.

The specs not run come back as `stopped`, the response is written, and the service ends. A 465-spec request with an out part (about 25
minutes) could not be stopped before.

**Only the real models can show:**
- the tokenizers' byte maps: both should be byte-level BPE in the GPT-2 table, and a character outside the table stops the start at
  the map;
- that every prompt's tokens rebuild its bytes (asserted per item at start);
- each tokenizer's beginning-of-text id and token (asserted against the config);
- which added tokens are not special (they map to their text);
- the float32 allowances of known answers 8, 9 and 13;
- the loading report.

The dry run's fake Llama host is a tiny random LlamaForCausalLM of 20 layers and 32 heads of 2, on the fakes' byte vocabulary, with
its output rows a linear image of main's on the shared tokens.

## Transport

Every aws CLI call of the store (`bytegraft_bench_client.aws`: put, get, list, and `read_uri`) is tried up to 5 times, 3 s x the
attempt apart, then raises with its exit status and stderr. On wire_2f_h, a single `list-objects-v2` exit 255 had killed two clients
waiting on decodes. Every client command that submits prints the request id first. `fetch <store> <request id> --out <file>` collects
the response later without resubmitting.

## Stored maps and screen

On H, the maps (U, proc and the 16 residual rotations, about 1.1 GB in float64; the U map is one tensor shared by the 16 layers) are
stored under `s3://pg-lineage-769063704696/results/bytegraft/bench/wire_cache/maps/<host revision>/<key>/`. The key is 16 hex digits
of a sha256 over:
- the join, heads and tails modules and `fit_maps`' source;
- the question bank's and the dev set's bytes;
- the prompt counts and the word items' ids.

A start loads them when present and still runs known answers 2a to 2c on them. The dry run flips the stored U map's sign, and the start
loads it and stops at 2a.

The screen matrix is stored the same way under `screen/<host revision>/<key>/`. Its key adds the route and select modules, the
screen's own source and the fit item ids. Known answer 5 still runs on it.

`metrics.json` records for each, in steps `maps` and `screen`, whether it was loaded or made, with its key. Known answer 5's six specs
and the readout's 20 now go through the batched path.

## Memory (wire_1_main stopped out of memory at start, 44.38 of 44.39 GiB)

Two causes, both removed in the fix:
- Every fit item kept F's and S's full parses after its vectors were built. A parse holds per-layer o_proj inputs, 16 layers of
  residuals and 16 layers of attention inputs. Each item also kept a full-length placement of F's head outputs.
- The moved weights were computed with gradients on. The models' parameters required grad, and the item loop ran outside `no_grad`, so
  each weights tensor kept its autograd graph, with q and k of every layer.

Now every model has `requires_grad_(False)`, and `vectors` and `fit_states` run under `no_grad`. The choice of fit items parses with no
attention inputs or residuals. `fit_states` re-parses F and S in full one item at a time and drops the parses inside the loop. An item
then keeps only:
- `td`: n_maps x 16 tensors of [rows, 2048], float64 (H only);
- `rot`: 16 of [rows, 2048], float64 (H only);
- `placed`: 16 of [rows, 2048], float32 (F's head outputs at the deciding rows only; `run` rebuilds the full length for `heads`);
- `fw`, `hw`, `sw`: 16 each of [16, rows, T], float32.

- `kv` (real models): the host's keys and values over the rows before the first deciding row, 2 x 16 tensors of [P, 2048], float32.

Sizes, from the shapes:
- At the largest real shapes (26 deciding rows, 256 tokens, a 256-row prefix, H's two maps and 16 rotations), an item takes 42.3 MiB
  of vectors and 64 MiB of prefix cache, and 80 items take 8.30 GiB. The dry run holds this to a 10 GiB budget.
- At typical shapes (3 rows, 150 tokens), an item takes about 4 MiB of vectors on H (1.8 MiB on main) and 37.5 MiB of prefix cache.
  That is about 3.3 GiB in total on H and 3.1 GiB on main.

The service writes GPU memory into `metrics.json`: after the models load, after the host loads (H), after the cache (step `fit`, with
the cache's bytes by kind) and after the known answers.

## Speed

Each scored spec is one host forward per fit item, one item at a time (80 forwards). The donors' side is computed once at start. A
spec changes nothing before the item's first deciding row, so on the real models the host's keys and values over those rows are
computed once per item (`kv_prefix`). Each scored forward then runs only from that row on, usually 1 to 6 rows, with every hook's rows
counted from it. Afterwards the cache is cut back to the prefix. A spec with a heads part runs the full forward.

The service writes its measured seconds per scored spec, with and without the cache, to `out/metrics.json`, step `known_answers`, for
one weights pair, every head's identity pair and, on H, out U on all layers. The estimate with the cache is 0.5 to 0.7 s per spec:
6 to 8 ms per item, bounded by kernel launches and Python over 16 layers on a few rows, against about 2.5 s for 80 full forwards.
Weights-only specs in a score request (a sweep, a greedy step over weights parts) are scored 32 to a forward per item (`score_batch`).
For each batch, the item's cache is expanded to the batch in place (`batch_repeat_interleave`). Each element's pairs are written by one
`WeightsSwap`. The cache is then cut back to its prefix and returned to batch 1 (`batch_select_indices`). Other specs are scored one by
one.

The estimate for single pairs is 25 to 40 specs per second (25 to 40 ms per spec):
- compute: about 3 rows x 2.4 GFLOP x 80 items per spec, about 14 ms at 40 TFLOPS in float32;
- overhead: launch and Python cost per forward, shared by 32 specs, and copying the cache 32 times;
- result: a full single-pair map of 65,536 specs takes about 30 to 45 minutes.

The service measures it at start (`known_answers`: 128 single pairs in batches of 32, per spec). On H it measured 0.09 s per spec
batched and 1.35 s singly with the cache.

The seq view adds a second forward per item and view batch, over the whole answer's rows (about 5 to 25) instead of the first view's 1
to 6. The estimate is 0.2 to 0.3 s per spec batched and about 2.7 s singly. The start measures batched scoring both with and without
the seq view. `fd_check`'s and the screen readout's specs read first only. `sweep` sends 2,048 specs per request
and appends each result to a local JSONL as it arrives; rerunning the same line resumes. `pairs` writes all 65,536 single-pair specs.
