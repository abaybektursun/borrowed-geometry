# wire: a scoring service where a join is a JSON spec

Code: `infra/aws_pg/jobs/bytegraft_wire.py` (service), `infra/pg/bytegraft_wire_client.py` (laptop), dry run
`infra/aws_pg/jobs/bytegraft_dryrun_wire.py`. Launch: `infra/aws_pg/launch/bytegraft/wire_1_main.sh` (main), then `wire_2_h.sh` (H).

## What it computes

A spec is a list of parts composed in one host forward at the deciding rows (the host's last prompt row and every generated row that has
an F row and an S row):

- `weights` `[[hl, hh, fl, fh], ...]`: host head (hl, hh) uses F head (fl, fh)'s attention weights, moved onto the host's rows by
  route_1's last-byte rule, over the host's own values and o_proj. The hook replaces that head's slice of o_proj's input (route_1
  replaced o_proj's output with every head recomputed). A host head may take one F head per spec.
- `heads` (main only): select's carry of F's head outputs.
- `out`, `direct`, `rot` (H only): dF_U / dF_proc at chosen layers, P1H / P1H_proc, dR_l, with the maps fitted as diff_1 to diff_3h
  fitted them (U from held question prompts; proc and the 16 residual rotations from 300 question prompts plus 25 dev prompts per task).

Requests: `score` is the mean gain in the gold token's log-odds over the host alone on the fit items (select's rule: dev word-edit items
where the host departs from the gold and F writes the departing token; 20 per task), teacher-forced at the departure. `decode` is strict
and lenient accuracy over 40 dev edit items that are not fit items and share no word with the test items. `match` is the mean cosine,
over fit items and deciding rows, between each host head's weight row and each F head's (and each S head's) row moved onto the host's
rows: two 256 x 256 matrices, rows host heads, columns donor heads, index layer * 16 + head.

## Known answers at start (each stops the service when it fails)

1. The empty spec scores exactly 0, and its log-odds equal a plain host forward's.
2. On H: `out` U on all 16 layers, `direct` proc and `rot` 11 reproduce diff_1's dF_U and diff_3h's P1H_proc and dR_11 texts on 10 items
   (2 per word task), with the near-tie rule of `decode_against`. Also 17 and 18 (the host's tensor names and its state root).
3. On main: `heads` all 256 and head (12, 6) reproduce select_1's reference scores (3.904, 0.562) within 1e-4.
4. On main: `weights` with identity pairs for all 256 heads reproduces route_1's `w_only` texts on 10 test items (round-robin over the
   four edit tasks), near-tie rule as in 2.

Registered failing inputs (dry run): an altered stored row for 2 and for 4, an altered reference for 3, a non-empty spec for 1's rule,
and F's weights under the cosine's self-identity rule (the host's weights against themselves give 1 on the diagonal).

The fakes (`wire_core` in `bytegraft_dryrun_join.py`) add a head to main and the fake H whose output reaches the answer through its
attention weights; without it every weights spec scored exactly 0 on the fakes and known answer 4 would have compared nothing.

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

Sizes, from the shapes:
- At the largest real shapes (26 deciding rows, 256 tokens, H's two maps and 16 rotations), an item takes 42.3 MiB, and 80 items take
  3.30 GiB. The dry run holds this to a 4 GiB budget.
- At typical shapes (3 rows, 150 tokens), an item takes about 4 MiB on H and 1.8 MiB on main, so about 330 MiB and 140 MiB in total.

The service writes GPU memory into `metrics.json`: after the models load, after the host loads (H), after the cache (step `fit`, with
the cache's bytes by kind) and after the known answers.

## Speed

Each scored spec is one host forward per fit item, one item at a time (80 forwards). The donors' side is computed once at start. The
service writes its measured seconds per scored spec to `out/metrics.json`, step `known_answers` (one weights pair, every head's
identity pair, and on H out U on all layers). The spec's changes start at the host's last prompt row, so caching the host's keys and
values over the prompt would cut each forward to the 1 to 6 deciding rows. That cache is not built: the fake hosts take no cache.
