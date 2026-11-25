# SPEC12 LOWLAYER build notes, stage 2 (builder, 2026-11-03)

The items builder and the verdict are built and dry-run green. The dating known number reproduces `q2_clusters.jsonl` with 0 mismatches: 399 clusters on 74 low-layer poles, 0 birth and 0 late_primary mismatches. Its failing input (q999 of the next checkpoint) changes 147 births. Branch `research/lowlayer`, commits `73c682041` (builder and known number), `4bf8bf02e` (verdict), `e65f4343c` (dry run), and the commit holding this file. Nothing was launched, downloaded or answered. Nothing under `clusters/explain/responses/` was read.

## 1. What was built

| file | what |
|---|---|
| `studies/reuse/scripts/build_items_lowlayer.py` | dating by UNITE's rule on the capture's a_h; UNITE's job rule; REUSE's filters; `lowlayer_items.json` and its manifest; the dating known number (`--known-only`) |
| `studies/reuse/results/lowlayer/dating_known.json` | the known number's record, run for real on the 80 grid poles (no GPU) |
| `studies/reuse/scripts/verdict_lowlayer.py` | every §5 gate with its value, failing input and identity; E1, the gain and E2; the reported items; the §7 table filled; `GRID12.md` |
| `infra/aws_pg/jobs/reuse_dryrun_lowlayer2.py` | the capture job at 16 loads on a tiny OLMo 3, planted clusters and stats, then the builder and the verdict with every failing input |

**Dating.** The builder reproduces UNITE's dating rule from `neurons_verdict.py` at explain HEAD `dce6f9810`. The steps are:
- per pole, mag[t, r] = max(sign · a_h, 0) at the 50 positions and 16 loads;
- per sample-0 cluster, the median over its exemplars;
- the percentile and raw readings, the birth, late status, the status chain and t_before.

a_h is the capture's harvest-condition value at every load, T_15 included. q999 and max_abs come from the grid's `stats/layer_<LL>.npz` at each load. A pole with a declined sample leaves the dating, as `clusters_by_pole` does.

**Jobs and cases.**
- Jobs come from UNITE's own `job_records`, loaded read-only from the UNITE worktree.
- Filters: primary (birth ≤ T_13), |J| ≥ 6, |O*| ≥ 6, no shared marked-token id (checked again), and J and O* in separate documents by `doc`, checked on the uncapped sides.
- Sides are capped at 12 by rank. Cases are sorted by job id.
- Record fields: SPEC8's field set, with `set` "lowlayer", `shares_document` false, `doc_J` and `doc_O`. s_P(T_t) is the median of the npz's aP, recomputed from gP and uP, over the 50 positions. `scale_tok` is the 50 positions.
- Counts: yield per neuron and per layer, declined poles, the status distribution, and the drop reasons.

**Verdict gates.** 16 loads × (known_harvest, known_instrument, capture_identity, completeness), plus known_harvest_new at T_15, routes, clusterer, dating_known, global_scale, scale_validity, null_power and case_count. That is 72 gates on the dry run.
- known_harvest is recomputed from the npz and asserted equal to the job's record.
- known_instrument and capture_identity read the job's records, because the SPEC8-case captures and the identity captures are not in the npz.
- routes pools all poles at each load, on positions with tok mod harvest_window ≤ window − 1. Its value is the largest median over loads. Its failing input (aP × 1.1) must fail at every load.
- dating_known re-runs `build_items_lowlayer.known_record` and asserts equality with the items' record.
- global_scale checks each SPEC8 `background.json` against the sha256 the items recorded, and checks its t_index.

**Rules.**
- E1 is against the within-set null.
- The gain uses §2's sign rule. Exclusions are counted by reason.
- E2 is seed-free: per case `default_rng(crc32(job))`, 2,000 mixed draws.

**Exit codes.** 0 when every gate passes, 4 when a gate fails, 5 when the bank is incomplete. Under `--failing-input`, 1 when the target fails as it must and 3 when it does not. The SPEC5 comparison is skipped under failing inputs.

## 2. Reused functions

- Imported from `studies/reuse/scripts/verdict_birthobject.py`: `entering_log_jo` L110, `break_of` L115, `rate_pairs` L120, `jump_times` L124, `conc_of` L136, `mean_of` L141, `e4_read` L155, `e1_null` L164, `e4_null` L170.
- `verdict.py`: `boot` L255, `readable` L268, `rel` L50, `sha256` L55. `verdict2.py`: `gate` L215. `verdict_dating.py`: `a_of` L97, `close` L105, `valid_of` L109, `d2_verdict` L134, `med_finite` L210, `share` L217. `sniper_items.py`: `parse` L37, `tercile` L43, `sha256` L47, and the paths.
- UNITE `../interp_research-unite/studies/unite/scripts/build_items.py` `job_records` L83–108. It is imported read-only by `spec_from_file_location` with bytecode writing off; its sha256 and the worktree HEAD are in the record.
- Reproduced, not imported, from `../interp_research-neurons-explain/infra/pg/neurons_verdict.py`:
  - `signed_magnitude` L329–333, `presence` L336–341, `birth` L344–351, `late_flags` L354–360, `majority_matched` L363–366;
  - `cluster_table` L369–429, without the B2, r_at_birth and growth fields;
  - `clusters_by_pole` L490–500 and `declined_clusterer` L479;
  - constants `RAW_PRESENCE` L60 and `T_FIRST_TRAINED` L50.
- Why reproduced: importing that module pulls `infra.pg.neurons_llm`, which would resolve to this worktree's copy once the verdict has imported `infra`. The known number is the check that the copy is exact.
- Read-check constructions taken from `results/birthobject/read/read_checks.py`: item 1 (seed-free E2), item 2 (calendar percentile), item 3 (per-context locking).
- Dry run: `reuse_dryrun_lowlayer.py` `tiny_olmo3`, `reference_windows`, `reference_instrument`, `args_for`, `UPTO`, `HW`, `K`, `WIDTH`; `reuse_lowlayer.Job` unchanged.

## 3. The dating known number (real banks)

```
DATING_KNOWN: 80 low-layer grid poles; 74 dated (W4 S, both samples), 0 declined, 6 without W4 S clusters (L00N450+, L00N450-, L01N30+, L01N30-, L02N311+, L02N311-); 399 clusters against q2_clusters.jsonl: 0 birth mismatches, 0 late_primary mismatches, 0 rows differing in birth, status or t_before; 235 late_primary; max |med - q2 med| 0
DATING_KNOWN failing input (q999 next checkpoint (T_15: T_14)): 147 births changed, 31 late_primary flags changed
```

The 6 poles not compared are the S_gate neurons. Their clusters are in the gate explain directory, and q2 ran on S only. The per-cluster medians equal q2's exactly.

## 4. Dry run

`/Users/abaybektursun/projects/interp_research-neurons-harvest/.venv/bin/python -m infra.aws_pg.jobs.reuse_dryrun_lowlayer2 --out <scratch>/dry2` runs in 2 min on CPU. The verdict on the planted bank passes 72 of 72 gates.

```
bank: 16 loads written
planted: 62 poles; special {'echo': 'L00N12-', 'shared': 'L00N13-', 'declined': 'L00N14-'}
items: 60 cases, every planted birth recovered; shared-document job filtered; echo cluster dated as echo; declined pole counted
RULE E1: 0.259 [0.172, 0.350] -> H_token-event refuted (interval contains the null's p95)
RULE gain: 1.481 [1.053, 2.139] -> the second clause holds
RULE E2: 0.024 [-0.054, 0.105] -> H_context-event refuted
VERDICT_LOWLAYER_OK <scratch>/dry2/verdict/verdict_lowlayer.json
failing input known_prev_load: exit 1; 17 target(s) failed, as each must
failing input known_next_load: exit 1; 16 target(s) failed, as each must
failing input identity_layer_above: exit 1; 16 target(s) failed, as each must
failing input completeness_minus_one: exit 1; 1 target(s) failed, as each must
failing input routes_disagree: exit 1; 1 target(s) failed, as each must
failing input clusterer_missing_sample: exit 1; 1 target(s) failed, as each must
failing input dating_next_q999: exit 1; 1 target(s) failed, as each must
failing input scale_other_load_sha: exit 1; 1 target(s) failed, as each must
failing input validity_zeroed: exit 1; 1 target(s) failed, as each must
failing input nullpower_dates_observed_shuffled: exit 1; 1 target(s) failed, as each must
failing input cases_under_floor: exit 1; 1 target(s) failed, as each must
REUSE_DRYRUN_LOWLAYER2_OK
```

The rule values above are synthetic. The SPEC5 comparison, however, ran on SPEC5's real bank (control data, already read) as part of the dry run:
- 240 live cases; 9 at layer 31 have no g_l and leave E2;
- E1 0.300 [0.240, 0.364] against its within-set p95 0.275;
- gain 1.092 [1.019, 1.204];
- seed-free E2 0.022 [−0.004, 0.049];
- per-context locking 0.143 [0.112, 0.174];
- calendar percentile 0.593 [0.554, 0.633].

## 5. Unsettled points

1. **E1's two readings.**
   - §6 says "above → holds; at or below → refuted". Built: lo > p95 holds; anything else is refuted.
   - The record says whether the interval contains p95 or lies at or below it.
   - SPEC8 kept a third outcome, "not separated", for an interval containing p95.
2. **The gain on log.**
   - Built: exp(log gain into t_b − median of the other two-step log gains), on pairs where both J/O* values are positive. explore_jo and SPEC8 took the median of the ratios. The two differ only for an even count of other gains.
   - Exclusions are counted separately: J/O*(t_b − 2) ≤ 0 (the spec's), J/O*(t_b) ≤ 0, t_b or t_b − 2 not entering, and no other gain. On the dry run, 20 of 60 cases were excluded.
3. **O\* and the document filter.**
   - O\* is UNITE's (the largest clean older cluster), and the case is dropped when O\* shares a document with J. The other reading takes the largest clean older cluster from a separate document.
   - The filter is checked on the uncapped sides, which is stricter than on the capped 12.
4. **T_15 activation used for dating.** The capture's a_h at T_15 is used, not the banked topk.a. bf16 noise (the T_15 gate allows a median of 0.02) could move a presence that sits at q999. The count of births that would differ under topk.a is not built.
5. **Scope of the dating known number.** It covers the 74 S poles. The 6 S_gate low-layer poles have no q2 rows.
6. **No `--skip-known` was built.** The known number reads only the real banks, so the dry run runs it for real, and the verdict re-runs it at every call (2 s). This departs from the brief, in the stronger direction.
7. **Clusterer re-asks per request (§7 row).**
   - `calls.jsonl` lists accepted answers, so (calls − ids) / ids reads 0 unless collect writes the re-asks there.
   - The rejected answers are in `responses/*.rejected.jsonl`, which I was told not to read. The coordinator names the source.
   - The clusterer gate checks partition, numbering, echo and both samples. It does not re-check `pairs`; collect-clusters does.
8. **Scale validity may fail on the real bank.**
   - SPEC8's 0.90 line from T_9 was set on SPEC8's set, where layer-0 poles drove the shares down (0.945 at T_9).
   - A whole low-layer set may sit under 0.90 at T_9 or T_10. That fails the gate and stamps every rule "not read".
   - The new poles' exemplar activations at T_9 to T_14 do not exist before the capture, so this could not be checked in advance.
9. **Births at T_12 or T_13 (§7 row).** The share is over live cases (the read's convention). The items' `counts.birth` gives all cases.
10. **The SPEC5 comparison.**
    - It uses amend5b's validity and SPEC8's g_l for E2, since SPEC5's bank has no g_l before T_15. It is computed on the 240 live cases together, not per set.
    - Its E1 (0.300 against 0.275) differs from SPEC8 §6's control values (0.275 and 0.341 by set, against 0.268 and 0.330). Those used a strict entering rule, the pole's own scale and seed 1.
11. **known_instrument rests on records.** It reads the job's record (L03N1487+, 36 contexts, layer 3 only), not values recomputed from the npz.
12. **Case-count failing input.** It is the first 39 live cases, so it exercises the 40-case floor and not the 20-neuron floor.
13. **Exit codes.** 4 for a failed gate and 5 for an incomplete bank, as the brief says. SPEC8's verdict used 1 and 4, so the runbook should use the new codes.
14. **`flagged` is not in the record.** No judge ran on these poles.
15. **The dry run's synthetic bank.**
    - The load-t model is (1 − w_t) θ_15 + w_t θ_t with w_t = 0.1 + 0.9 ((15 − t)/15)^4. Positions are drawn among window positions 1 to 255.
    - Stage 1's independent models per load failed scale validity (0.71 from T_9). A noise floor of 0.03 left the job's known (ii) failing input at 0.031, under its 0.05 line.
    - Both are properties of the synthetic bank, not of the code. Because every position fits in 256 tokens there, the far-position route difference reads null.
16. **Imports from other worktrees.** The builder and the verdict import read-only code and banks from `../interp_research-unite` and `../interp_research-neurons-explain`. Their HEADs and file sha256s are recorded in the known number's record. A later commit in either worktree changes the recorded HEAD and sha256. The verdict's equality assert compares only the mismatch and cluster counts, so such a commit stops the verdict only if it changes those counts.

## 6. Addendum (2026-11-03): three changes, the coordinator's settlement of points 1, 4 and 7

The dry run still passes with all three changes: the verdict exits 0 on the planted bank, and each of the 11 failing inputs exits 1. On the planted bank E1 now reads "not separated", where it read "refuted" before; the exit code is unchanged, because exit 0 means "every gate passes", not "the hypothesis holds".

**1. E1 and the gain read three ways (point 1).**
- E1, as SPEC8's verdict (`verdict_birthobject.e1_read`): lo > p95 → "holds"; hi ≤ p95 → "refuted" (SPEC8's "at or below"); an interval containing p95 → "not separated".
- The gain: lo > 1 → "holds"; hi < 1 → "refuted"; an interval containing 1 → "not separated".
- H_token-event is "not refuted" only when E1 holds and the gain holds. It is "refuted" when E1 is refuted or the gain is refuted. Otherwise it is "not separated".
- One addition: "cannot be read" when E1 or the gain cannot be read and neither refutes. Folding an unreadable rule into "not separated" would report a missing number as a reading.
- H_context-event, H_same and H_artifact still read `fires` (lo above the line), as built.
- Where it is stated: the rules block of the verdict's docstring, a "Rules." paragraph in `GRID12.md`, and a `reading` field on each E1 and gain record.
- SPEC12 §6 still says the two-way form ("at or below → refuted"; "containing or below 1 → refuted"). The spec needs a coordinator amendment before `reuse-freeze-12b`.
- Dry run, planted bank: E1 0.259 [0.172, 0.350] against p95 0.345 → not separated. Gain 1.481 [1.053, 2.139] → holds. H_token-event → not separated.
- SPEC5 comparison (real bank, control data): E1 0.300 [0.240, 0.364] against p95 0.275 → not separated. Gain 1.092 [1.019, 1.204] → holds.

**2. T_15 dating uses the banked harvest value (point 4).**
- The builder dates T_0 to T_14 on the capture's a_h. At T_15 it uses the poles file's `a` per position (`poles[i].a`, the grid's topk.a, which exemplar_a equals at T_15).
- The capture's T_15 a_h stays what the known-number gate (`known_harvest_new t15`) checks.
- Every pole is dated twice: once on topk.a, and once with the capture's a_h at T_15, everything else equal.
- Clusters whose birth differs between the two are listed in `t15_dating` in the items file and in the manifest: `n_births_differ_if_capture_T15_a_h`, plus each such cluster with both births. The builder also prints the count.
- Dry-run plant on L00N10+:
  - ranks 48 and 49 have their poles-file a doubled, and form one cluster;
  - that pole's q999 at T_15 is set to 1.5 times the captured median of those two ranks.
- The plant gives exactly 1 differing birth of 1,331 clusters dated: L00N10+:c2 is born at T_15 on topk.a and never on the capture.

**3. The clusterer re-ask rate (point 7).**
- Rate = (rows of `clusters/explain/responses/llc-clusterer-s0.rejected.jsonl` + rows of `…-s1.rejected.jsonl` + `withheld` in `clusters/reasks.json`) / requests.
- Requests = 2 per pole of the poles file, which is 256 on the real poles file and 128 on the dry run's.
- A missing rejected file counts 0. Only non-empty lines are counted; nothing in those files is parsed. A missing `reasks.json` is an assertion error, and `withheld` must be a non-negative integer.
- New flag `--clusterer-dir`, default `studies/reuse/results/lowlayer/clusters`. The rate is in `reported.clusterer_reasks` and in the §7 row. `clusterer_calls` keeps its calls and request counts but no longer gives a rate.
- Dry-run plant: 3 rejected rows in s0, no s1 file, withheld 2 → 5/128 = 0.039. The same directory without `reasks.json` stops the verdict.
- On the real directory today: no `*.rejected.jsonl` file exists (count 0) and `withheld` is 2, so the rate would read 2/256 = 0.0078. That is not final: the answering is not finished.
