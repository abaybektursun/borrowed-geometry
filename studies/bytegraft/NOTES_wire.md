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

## Speed

Each scored spec is one host forward per fit item, one item at a time (80 forwards). The donors' side is computed once at start. The
service writes its measured seconds per scored spec to `out/metrics.json`, step `known_answers` (one weights pair, every head's
identity pair, and on H out U on all layers). The spec's changes start at the host's last prompt row, so caching the host's keys and
values over the prompt would cut each forward to the 1 to 6 deciding rows. That cache is not built: the fake hosts take no cache.
