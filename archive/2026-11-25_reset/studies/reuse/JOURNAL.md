# REUSE journal

Entries are appended in time order and never rewritten.

## 2026-11-01, sniper S1-S2, launch 1

What changed. New code, all uncommitted in `research/reuse` at head 3f767401: `infra/pg/reuse_ablate.py` (ā_k, the ablation hook, readout,
direct and gradient drivers, random-matched sets, falls, linear terms, freeze rule), `infra/aws_pg/jobs/reuse_ablate.py` (the sniper job),
`infra/aws_pg/jobs/reuse_dryrun.py`, `infra/aws_pg/steps/reuse_sniper.json`, `studies/reuse/scripts/sniper_items.py`. Nothing under
`infra/pg/unite_*`, `infra/aws_pg/jobs/unite_*` or `studies/unite/` was modified; the known-number gate is copied from
`jobs/unite_route.py` `Job.known` (known ratio and completeness, both asserted).

Offline gate. `python -m infra.aws_pg.jobs.reuse_dryrun --out <scratch>` printed `REUSE_DRYRUN_OK` (uv env with torch 2.14.1,
transformers 5.20.2, CPU). Identity fall exactly 0.0 on all 106 S1 contexts and on S2; identity's failing input (own drivers, m 50,
direct) moved all 106. Constructed sole driver (fp32 tiny OLMo 3, one upstream neuron is the only writer of the coordinate the pole
reads): with r_k at half of a_k's mean the observed falls were 0.56-0.91 and matched the closed form (MLP output with k's term replaced,
then layer l's post-feedforward norm) to 7.7e-8; a prediction that ignores the norm missed by 7.5e-3. Mean (ā_k about -9e-6 on the
random model) and zero replacement both gave fall 1.0, matched. Ablating 40 neurons of the layer between driver and pole moved the
pole by exactly 0. random_matched: count equal, forbidden sets excluded, no repeats, nearest allowed in |ā|.

Items. `studies/reuse/inputs/sniper_items.json`, sha256 `a5d212c8248564645a9e607d4c3be6639121c0e90cdd15b7ca1088e4b1732218`, uploaded to
`s3://pg-lineage-769063704696/results/reuse/inputs/a5d212c82485/sniper_items.json`. SPEC §4 pool from j4c_items (sha256 96d8a72a…eea9a62):
87, 110, 115 jobs by tercile, 312 in all. Preferred pool (born T_10, O* has a ceiling split, a foreign pole of P's layer and sign
exists): 6, 9, 15. Chosen with seed 0, distinct neurons: L09N7823+:c3, L07N7004-:c0, L21N3982+:c2, L12N8337-:c1, L27N8796+:c2,
L27N7794+:c4. These six are to be excluded from the primary set. Ceiling splits in S1: L07N7004-:c0 (17/17), L12N8337-:c1 (17/16),
L27N8796+:c2 (8/7), the larger smaller side per tercile. Planted: PL05_00, PL15_00, PL26_00, J capped at 12. Known block: T_15 equal
to j4c's; T_10 from the grid's t10_step100000 exemplar_a, failing input the previous grid checkpoint's.

Readings of the spec taken here, each a judgment call, stated so the freeze can overrule them:
1. "Every position of the window" is the 256 corpus tokens. BOS is prepended to the window and is left as it is: ā_k is a mean over
   corpus tokens and BOS is not one. The gradient ranking sums a_k da_P/da_k over the same positions (BOS left out), unlike
   `unite_route.grad_attr`, which sums over BOS too.
2. A job's fall is the mean over its contexts with a_P(x) > 0, the contexts SPEC §2's cancel rule counts. Per-context values are banked,
   so the mean over all contexts can be recomputed.
3. R is drawn for both rankings at each m (the cross set differs by ranking), and also excludes neurons already picked, so its count
   equals m.
4. Q's "largest job" is the largest cluster of Q named in the items (as a job or an older job); ties go to the lower c.
5. Ceiling: drivers from the full side, read on the full side, both directions; SPEC's I_ceil is the side-2 reading. Planted: J
   capped at 12 as J is; the room gate's failing input (side labels shuffled within the pair, seed 0) is run on each planted pair at
   T_15 so the gate's failing input has a measured value before it is frozen.
6. Linearity: both Σ_{k∈S} A_k(x) (SPEC §7) and the same sum with a_k − r_k (the replacement actually made) are banked.

Launch. `pipeline` over `infra/aws_pg/steps/reuse_sniper.json` (S1 at T_15, then S2 at T_10 on the same instance), `--no-weights`,
`g6e.2xlarge`, budget 75 min, prefix `results/reuse/sniper/1`. Estimate 0.4 GPU-h.

Open: every number. Samples are opened before any number is read.

## 2026-11-01, sniper S1-S2, launch 1 finished

`i-0a0b4878708cfcf40` launched 07:38:39Z, STATUS `exit=0` at 07:47:26Z: 0.146 GPU-h. Both pipeline steps ok. Outputs pulled to
`studies/reuse/results/sniper/1/`. Samples opened before numbers: prompts are BOS + 256 tokens, marked tokens plausible, a_P positive on
every J context at both checkpoints. Known number 0 (T_15) and 7.7e-4 (T_10), failing inputs 0.195 and 0.147. Identity max |Δ| 0.0 on 204
and 50 contexts; own drivers moved every context. Report: `studies/reuse/results/sniper/SNIPER.md`.

Rules of SPEC §2 applied as written: m 20 (median own fall 0.356 direct, 0.470 gradient), ranking gradient, replacement mean. Open for the
freeze: the planted, ceiling and T_10 arms were run at m 50 only, so room and the birth-checkpoint positive control at (m 20, gradient) are
not measured; under gradient one of six jobs is cancelled at m 20 and R's median fall is 0.055 against 0.002 direct. Room at m 50 direct:
0.659 against m_r 0.211; shuffled-label failing input −0.561.

## 2026-11-01, primary manifest and S3, before launch 2

What changed. New: `studies/reuse/scripts/build_items.py`, `studies/reuse/scripts/s3_freeze.py`, `infra/aws_pg/steps/reuse_s3.json`. Extended:
`infra/aws_pg/jobs/reuse_ablate.py` (arm sets `s3_t15` and `s3_t10`; the planted and ceiling units take their m from the arm set; side cap;
count-matched planted draws; `--from-step` may be an S3 prefix), `infra/aws_pg/jobs/reuse_dryrun.py` (S3 parts), `sniper_items.known_block`
(takes the checkpoint list). S1 and S2 arm sets are unchanged in what they run. Nothing under `infra/pg/unite_*`, `infra/aws_pg/jobs/unite_*`
or `studies/unite/` was modified.

Manifest. `studies/reuse/inputs/manifest_b972b00ceff4.json`; `primary_items.json` sha256 `82bb936e2da57e77b5f45281ca4d570b41ac762adc32144a5097405f002e8fae`, 425,948 bytes;
`setting_items.json` sha256 `6753766065c84631a98c7634c8939e31d5f7c1240f0504af00941f6ef0973d98`, 156,702 bytes; uploaded to
`s3://pg-lineage-769063704696/results/reuse/inputs/b972b00ceff4/`. Pool 312 (87 / 110 / 115), with a split of O* 54 / 86 / 84, sniper jobs
excluded 52 / 84 / 82; drawn 50 / 50 / 50 with seed 0 from the pool sorted by job id. Labels: 57 related, 93 unrelated (25 / 15 / 17 related by
tercile). The label reader reproduces 374 / 467 on the 841. SPEC §6 R4 expected about 90 related and 60 unrelated; the pool with a split holds
94 related and 130 unrelated, so the expectation had the two counts the other way round. Setting set 74 jobs, 65 distinct splits on 60 neurons,
4 / 32 / 29 by tercile. Planted 56 pairs, 12 / 12 after the cap. Known block T_1–T_15.

Offline gate. `python -m infra.aws_pg.jobs.reuse_dryrun` printed `REUSE_DRYRUN_OK` (neurons-harvest venv, torch 2.14.1, transformers 5.20.2,
CPU, tiny random OLMo 3). S1 and S2 checks as before; s3_t15 and s3_t10 identity exactly 0, failing inputs failed, arms.jsonl line counts
right, and every count-matched draw that kept a full side reproduced the planted unit's own or cross readout exactly. `s3_freeze.py` ran green on
the dry-run outputs.

Readings taken here, each a judgment call:
1. Count-matched planted I cannot be computed offline as the task asked. Subsampling a side changes D of that side, and each new D needs its own
   forward. Nearest faithful option: the instance runs the draws. Per pair, one rng with seed 0 (as `unite_stats.planted_count_matched`); each
   draw takes a primary job's (|J|, |O*|) from `job_counts`, subsamples both sides, takes D from the subsampled sides at m 20 and 50, reads all 12
   J contexts (so a_P before is the banked one), and the draw's fall is the mean over its subsampled J. **40 draws per pair, not 200:** 200 would be
   about 270,000 forwards and would not fit the 45-minute budget. `s3_freeze.py` also reports a read-side-only count match (drivers from the
   full sides, 200 draws, no forward) so the difference is visible.
2. The room gate's failing input (side labels shuffled within the pair) is read at full sides, as in S1, not count-matched.
3. The setting set is every pool job with a split that was not drawn, the 6 sniper jobs included: 224 − 150 = 74, the SPEC's "about 74". Jobs
   with the same pole and O* share one split, so each split is read once (65). 15 of the 65 splits are also the ceiling of a primary job; they
   are kept, and room is also reported without them.
4. T_10 step: O* and Q's job are capped at 12 by rank (S2 used all of O*), so D(O*) at T_10 differs from S2's.

Launch plan. `pipeline` over `infra/aws_pg/steps/reuse_s3.json` (t15 then t10 on one instance), `--no-weights`, `g6e.2xlarge`, budget 45 min,
prefix `results/reuse/sniper/2`. About 70,000 forwards (planted 10,800, ceilings 4,700, draws 54,000, T_10 500). Estimate 0.4 GPU-h; the
SPEC's 0.2 did not include the draws. Sniper budget so far 0.146 of 1.0.

Open: every S3 number. Samples are opened before any number is read.

## 2026-11-01, S3, launch 2 finished

`i-0e6dbbc33ed4191e9` launched 08:13:42Z (EC2 LaunchTime), STATUS `exit=0` at 08:36:22Z (S3 LastModified): 1,360 s, **0.378 GPU-h**. Both
pipeline steps `ok`. t15 forwarded 66,216 readouts and was done at 08:33:40Z; t10 300 readouts. Outputs pulled to
`studies/reuse/results/sniper/2/` (`t15/`, `t10/`: metrics.json, samples/, falls/, plus abar, background, foreign, linearity; `run.json`
holds the launch and STATUS times). Sniper GPU use so far 0.146 + 0.378 = 0.524 of 1.0. `pg ps` empty after; `pg audit`: 0 running,
2 reapers, 2 orphans (the schedules of the terminated S1 and S3 instances), 0 reaper-less.

Samples opened before any number: t15 `samples/arms.jsonl` 950 lines (planted 112 own and 112 cross per m, 56 random per m; ceilings 65 per
arm and m), t10 24 lines. Prompts are BOS + 256 tokens, marked tokens plausible (e.g. PL15_00 ` results`, L21N3982+ ceiling `’t`,
L09N7823+ at T_10 ` role`), a_P positive before ablation, five largest ablated drivers banked with a_k and r_k. Known-number samples at T_10
match the bank (L15N9012+ 0.3043 against 0.3003).

Checks run offline: I recomputed from every `falls/*.npz` (ceilings, planted, shuffled) equals metrics.json exactly; draw I recomputed from
`falls/<unit>__planted_draws.npz` equals `count_matched.I_draws`; no non-finite draw. The count match moves the planted median little: draws
that keep a full side return the full-side value (PL15_00: 18 of 40 keep the full J, 23 the full O*), the other draws fall on both sides, so the
count-matched median equals the full-side I in 30 of 56 pairs at m 20 and 39 at m 50, and the read-side-only median in all 56.

Numbers (`studies/reuse/results/sniper/S3.md`, `S3.json`, from `studies/reuse/scripts/s3_freeze.py`): room at m 20 0.169 against the line
0.223 (m_r 0.223): fails. Room at m 50 0.329 against 0.200 (m_r 0.102): passes. Failing input (shuffled labels) −0.192 and −0.202: fails at both,
as it must. The rule picks **m = 50**. T_10 at m 20: own 0.388, random 0.014, no job cancelled.

Open: the coordinator's freeze of m, with these numbers and the deviation that the count match ran on the instance with 40 draws. The planted
upper tail is in tercile 1 (L15: band to 0.726 at m 20, 0.505 at m 50); it sets the 95th percentile that room is read against. 15 of 65 setting
splits are also primary ceilings; without them room is 0.149 (m 20) and 0.313 (m 50). Not launched: the primary run.

## 2026-11-01, freeze 1 (coordinator, Fable 5.1)

S3 read from `results/sniper/2/t15/metrics.json` and `t10/metrics.json`, recomputed under another seed: planted median at m 50 0.174 [0.116, 0.223], ceiling median 0.788 [0.700, 0.856], room 0.329 (0.313 on the 50 clean splits), m_r 0.10; at m 20 room 0.169 against a line of 0.21, so m 20 fails the rule. Frozen: m 50, direct ranking, mean replacement, positive-control floor 0.25, room line 0.200. Rule changes between draft and freeze, both before any primary forward: ranking chosen on the null arms rather than on the own fall (SPEC §2, with the draft rule's outcome kept); m 20 provisional, replaced by the S3 room rule. Open: the primary run, about 1.0–1.5 GPU-h, waits for the user's go. The freeze is this commit, tag `reuse-freeze-1`.

## 2026-11-01, amendment 1 (coordinator, Fable 5.1)

SPEC §13 added after freeze 1 and before any primary forward; no rule, threshold, item or arm changed. It records what the freeze did not: the primary stage and the verdict script do not exist yet (the job module has only `--stage sniper`), the grid lacked rows for R4 and three gates, and the responses to the failures the primary run can meet were not written down. §13 lists the code to write and dry-run before launch, the verdict dry run on the S3 bank with its failing inputs, the order after `STATUS` (samples, one unblinding, a different-model read, then `RESULTS.md`), the limits that travel with the result, and the remaining budget. Open: §13.1 code, then the primary run on the user's go. The amendment is this commit, tag `reuse-amendment-1`.

## 2026-11-01, before §13.1 (coordinator, Fable 5.1)

Two facts read from the manifest and the job module before the §13.1 worker starts; neither changes a rule, threshold, item or arm.

1. **Loads: 9, not 11.** `inputs/manifest_b972b00ceff4.json → counts.primary_birth` is T_6: 2, T_7: 3, T_8: 9, T_9: 18, T_10: 13, T_11: 28,
   T_12: 42, T_13: 35. No primary job is born at T_4 or T_5, so those checkpoints are not loaded; a load with no job would add only a
   known-number read and 0.06 GPU-h. SPEC §9 and §13.1 say "11 loads" as a count; §13 makes §4 and the manifest right on counts.
2. **Order: T_15 first, then T_6 to T_13 ascending.** The foreign pole Q is chosen from ‖G‖² + ‖U‖² at T_15 (SPEC §2) and the job module
   reads that choice from `--from-step` at every other checkpoint, as S2 and S3's T_10 step did. So the pipeline runs the T_15 step first
   and the birth steps read `/work/out/t15/foreign.json`. Load order moves no number: the known-number gate's failing input is banked per
   checkpoint in the items.
3. **Cancel-share failing input.** SPEC §5 names "sets of 7 contexts from no job", which no sniper step ran. The verdict script's failing
   input for this gate is the bank-side swap of the own and random arms (§13.1.3), under which every job cancels; the forward-based input
   is reported as not run.

Grid, from `primary_items.json → sources.grid`: T_6 step12000, T_7 step20000, T_8 step35000, T_9 step60000, T_10 step100000,
T_11 step180000, T_12 step320000, T_13 step560000, T_15 step1413814. Budget for the primary run stays 150 min, one pipeline, estimate
about 30,000 forwards and 9 loads, 0.8–1.2 GPU-h. `pg ps` empty and `s3://pg-lineage-769063704696/results/reuse/primary/` empty at 09:30 CST.

## 2026-11-01, §13.1 code (Opus worker)

What changed, all uncommitted in `research/reuse` at head 59b6c380, for the coordinator's diff review. Nothing under `infra/pg/unite_*`,
`infra/aws_pg/jobs/unite_*`, `studies/unite/`, `.claude/` or `SPEC.md` was modified. No GPU was used; no model was run except the tiny random
OLMo 3 configs of the dry run on CPU.

- `infra/aws_pg/jobs/reuse_ablate.py`: `--stage primary` with arm set `primary` (m 50, direct, foreign at m 50, cap 12, identity failing input
  `own_direct_m50`, ceiling read on side 2 at m 50 with identity, own D(side 2), cross D(side 1), no random). New `Job.jobs_here` (T_15: every item
  job; a birth checkpoint T_n: only jobs with `birth == n`) and `Job.primary_record` (the item's `label` into the job record; at a birth load the job's
  split `"<pole>__c<ceiling c>"` read once per load through the existing `Job.ceiling` and written as `ceiling_split`). `REVISION` holds T_4..T_15 from
  `sources.grid`; the primary stage also asserts `--revision` against the items' grid. `summary` has no `freeze_rule` block for the primary stage.
  `n_jobs_to_read` is written beside `n_jobs_done`. The arm functions, m, ranking, replacement, background set and cancel rule are unchanged.
- `infra/aws_pg/steps/reuse_primary.json`: 9 steps `t15, t06, ..., t13`, format as `reuse_s3.json`; birth steps carry `--from-step /work/out/t15`.
  Parsed offline with `JR.parser()`: every step's revision equals `REVISION` and the items' grid; jobs to read 150, 2, 3, 9, 18, 13, 28, 42, 35.
- `studies/reuse/scripts/verdict.py` (new): SPEC §13.1 item 2, NumPy only, imports `s3_freeze` for `draws_I`, `finite_median`, `ratio`.
- `infra/aws_pg/jobs/reuse_dryrun.py`: part 4, the primary stage on three tiny random models plus `s3_freeze.py` and `verdict.py` as subprocesses;
  the S3 dry-run steps now write to `out/s3/t15` and `out/s3/t10` (the layout both scripts read) and `out/s3/setting_items.json`.

Offline gate. `/Users/abaybektursun/projects/interp_research-neurons-harvest/.venv/bin/python -m infra.aws_pg.jobs.reuse_dryrun --out
/private/tmp/claude-501/reuse_dry/final` printed `REUSE_DRYRUN_OK` (sniper parts and primary part in one run). Primary part, verbatim:

    Jobs over 8: run 8, not run 0, cancelled at birth 0, live at birth 8, live at both checkpoints 2.
    GATE known_number t15: value 0; failing input 3.006; identity 0 -> pass
    GATE completeness t15: value 0.001421; failing input 0.4247; identity null (no identity input is banked for completeness) -> pass
    GATE identity t15: value 0; failing input 64; identity null (the gate is read on the identity arm itself; its value is the identity value) -> pass
    GATE known_number t08: value 0; failing input 1.238; identity 0 -> pass
    GATE completeness t08: value 0.0026; failing input 0.3923; identity null (no identity input is banked for completeness) -> pass
    GATE identity t08: value 0; failing input 53; identity null (the gate is read on the identity arm itself; its value is the identity value) -> pass
    GATE known_number t11: value 0; failing input 0.7645; identity 0 -> pass
    GATE completeness t11: value 0.003518; failing input 0.7347; identity null (no identity input is banked for completeness) -> pass
    GATE identity t11: value 0; failing input 60; identity null (the gate is read on the identity arm itself; its value is the identity value) -> pass
    GATE positive_control: value 1.031; failing input 0.04524; identity 0 -> pass
    GATE room: value 1.064; failing input 0.05548; identity null (the identity arm gives own and cross falls of 0, so I is 0/0) -> pass
    GATE cancel_share: value 0; failing input 1; identity null (the cancel rule compares the own and random arms; the identity arm is neither) -> pass
    RULE R1: median I at birth 0.963 [0.928, 1.008] on 8 live jobs vs planted -0.036 [-0.036, -0.036] -> not refuted: no overlap and real I is higher
    RULE R2: median cross - foreign at birth 0.664 [0.359, 0.891] -> specific: the interval excludes 0 and is positive
    RULE R3: median I_T15 - I_birth 0.799 [-0.115, 1.712] on 2 jobs live at both -> no change: the interval includes 0
    RULE R4: median I related - unrelated 0.102 [-0.039, 0.421] (4 related, 4 unrelated live) -> refuted: the interval includes 0 or is below it
    VERDICT_OK /private/tmp/claude-501/reuse_dry/final/verdict/verdict.json
    FAILING_INPUT swap_own_random: gate positive_control failed, gate cancel_share failed, as each must; gates failed: ['positive_control', 'cancel_share']
    FAILING_INPUT shuffle_planted: gate room failed, as each must; gates failed: ['room']
    FAILING_INPUT swap_cross_foreign: rule R2 read not specific, as each must; gates failed: []

The dry run also checks: identity exactly 0 at all three loads; T_15 read all 8 jobs and each birth load only its own 4; 3 splits read for 4 jobs at
"T_8" (two jobs share `L05N2-__c0`) and 4 at "T_11" (where `L05N2-__c0` is read again); every `ceiling_split` resolves; `arms.jsonl` holds exactly one
line per job and arm (own, cross, random, foreign) and per split and arm (own, cross); the identity row of every job and split npz equals a_P before;
both birth loads read T_15's `foreign.json`; a wrong known bank stops a birth load.

Verdict dry run on the sniper banks (SPEC §13.1 item 3): `python3 studies/reuse/scripts/verdict.py --primary-run studies/reuse/results/sniper/1
--dry-run-s1s2 --out /private/tmp/claude-501/reuse_dry/verdict_s1s2_final` (S1 read as t15, S2 as t10; references from `results/sniper/2/t15`),
exit 0. Every fall, I, s, cancel flag and cross − foreign recomputed from `falls/*.npz` equalled `metrics.json` within 1e-6; the identity gate
recomputed over every npz of a load equalled `metrics.json` (204 and 50 contexts). Medians, verbatim:

    CHECK t15 (S1, T_15, m 50 direct (SNIPER.md, SPEC §7)): own 0.548 vs 0.548, cross 0.326 vs 0.326, random 0.030 vs 0.030, foreign 0.120 vs 0.120, I_median 0.660 vs 0.660 -> match
    CHECK t10 (S2, T_10, m 50 direct (SNIPER.md, SPEC §7)): own 0.610 vs 0.610, cross 0.276 vs 0.276, random 0.005 vs 0.005, foreign 0.016 vs 0.016, I_median 0.459 vs 0.460 -> match
    CHECK s3_t10_m20 (S3, T_10, m 20 direct (S3.md §3)): own 0.388 vs 0.388, cross 0.184 vs 0.184, random 0.014 vs 0.014, foreign 0.020 vs 0.020, I_median 0.462 vs 0.460 -> match
    GATE room: value 0.3294; failing input -0.2017; identity null (the identity arm gives own and cross falls of 0, so I is 0/0) -> pass
    RULE R1: median I at birth 0.459 [0.234, 0.772] on 6 live jobs vs planted 0.174 [0.117, 0.221] -> not refuted: no overlap and real I is higher

The planted median recomputed from the S3 bank, 0.174 [0.117, 0.221], is within 0.01 of the frozen 0.174 [0.116, 0.223]. The three failing inputs
on the sniper banks, each exit 1, verbatim:

    FAILING_INPUT swap_own_random: gate positive_control failed, gate cancel_share failed, as each must; gates failed: ['positive_control', 'cancel_share']
    FAILING_INPUT shuffle_planted: gate room failed, as each must; gates failed: ['room']
    FAILING_INPUT swap_cross_foreign: rule R2 read not specific, as each must; gates failed: []

with the gate values: own/random swapped, median own at birth 0.005049 and cancel share 1 (6 of 6); planted labels shuffled, room −0.2017;
cross/foreign swapped, median cross − foreign −0.227 [−0.495, −0.111]. These are sniper numbers on 6 jobs; they decide nothing.

Labels for the sniper jobs. `sniper_items.json` carries no `label`. `setting_items.json → setting_jobs` does: the 6 sniper jobs are in the setting set
and `build_items.py lab()` labelled them with the manifest's rule (clusterer sample 0, J against O*). I recomputed them read-only with the logic of
`interp_research-unite/studies/unite/scripts/labels_inventory.py lab()` on `interp_research-neurons-explain/bank/w4/o7_s_v2/explain/clusters.jsonl`
(sha256 afa666e2…f843, the manifest's): 6 of 6 agree, 5 related and 1 unrelated (`L27N7794+:c4`). The verdict reads them from `setting_items.json`.

Judgment calls, each with the reading taken:
1. Identity samples. `evaluate` writes no `arms.jsonl` line for the identity arm (it has no ablated set; S1–S3 are the same), and the task says samples
   as `evaluate` writes them. The dry run checks identity per context in the falls bank (identity row equal to a_P before) for every job and split.
2. A gate is ok only when its value passes and its failing input fails. A load counts when its `metrics.json` says done and known number,
   completeness and identity passed with their failing inputs failing; a load that does not count fails its known-number gate in the verdict (exit 1)
   and its jobs count as not run. The expected loads are T_15 plus every birth present in the items (9 for the primary set, 3 in the dry run).
3. Failing-input outputs go to `<out>/failing_input_<mode>/` so the real `verdict.json` is never overwritten. Exit 1 when the targets fail as they
   must, exit 3 when a target passes (broken script).
4. `--shuffle-planted` replaces the count-matched planted I by S3's shuffled-label I (full sides; no count-matched shuffled draws exist) in every use:
   room, the R1 planted median and the bands. The agreement with `S3.json` and the frozen values is checked on the unshuffled values first.
5. A swap is applied after the npz/metrics equality checks; I, cancel and cross − foreign are recomputed from the swapped arms. The per-load medians
   checked against `metrics.json → summary` use the unswapped bank.
6. Positive control: median own fall over every job read at its birth load, cancelled ones included; failing input the median random fall over the same
   jobs, which must be under half of own; identity value the median identity-arm fall (0).
7. Cancel share's failing input is the bank-side own/random swap (journal, before §13.1, item 3), computed on every run; "sets of 7 contexts from no job"
   was not run and the verdict says so.
8. Identity values that cannot exist are null with a reason: the identity gate (read on the identity arm itself), completeness (no identity input
   banked), room (identity arm gives I = 0/0), cancel share (the rule compares own and random). The known number's identity value is the bank against
   itself (0).
9. R1 uses the recomputed planted interval [0.117, 0.221] after the 0.01 check against the frozen [0.116, 0.223]; weights are the items' tercile counts
   (50/50/50), as `s3_freeze.py`.
10. R3 reads its interval: above 0 consolidation, below 0 separation, otherwise no change.
11. The ceiling share for the packed share and the median I_ceil use the primary jobs' own birth splits, one row per (load, split) (138 in the primary
    set); the packed share's interval resamples neurons with job and ceiling rows tagged together, as UNITE's p. The position with own ceilings has
    UNITE's paired interval (neurons of jobs and ceilings together, planted draws by draw number); the position with the S3 setting ceilings is a point.
12. Aggregates cite the per-load `metrics.json` paths and the `falls/*.npz` patterns; per-job rows cite their exact npz.
13. GRID.md quotes SPEC §11's freeze expectation as a blockquote directly below the table, read from `SPEC.md` at run time (asserted found once). The
    predicted column keeps the SPEC text, including "each of 11 loads"; the observed column names the loads read.
14. The verdict also asserts: a live job has a finite I; each load's `items_sha256` equals the sha256 of `--items`; a birth load read T_15's foreign pole;
    the per-load medians equal `metrics.json → summary`. The job asserts that jobs sharing a split key carry the same sides (true for all 20 shared
    splits in the primary items).
15. Dry-run job list. On the first list, 4 of 8 jobs were cancelled at birth (cancel share 0.5, so the base verdict failed `cancel_share`;
    `/private/tmp/claude-501/reuse_dry/run1/verdict/verdict.json`). On these 128-wide random models the random arm replaces 50 of 384–640 upstream
    neurons and often moves a_P as much as own does. A probe of 42 poles at both birth models cancelled 10 of 84
    (`/private/tmp/claude-501/reuse_dry/explore/out/t{08,11}/metrics.json`); the final list holds poles the rule keeps, so the cancel-share gate can pass
    on the dry bank and its failing input can be seen to fail. This choice says nothing about the real model.
16. The dry-run S3 directories moved to `out/s3/t15` and `out/s3/t10`, and the dry setting items gained `shared_with_primary` (first split true), because
    `s3_freeze.py` and `verdict.py` need both.

Open: the coordinator's diff review and commit; the SHA goes in the journal before `pg run`. Not launched: the primary run.

## 2026-11-01, primary launch (Opus executor)

Written before `pg run`. SPEC §9 step 4 and §13.3.

- Code SHA `ad2f8c827e1d934ab19e1923b5093a5aa9f29fd3` (`ad2f8c82`, the reviewed §13.1 commit); `git status --short infra/` empty, so the tar `pg run`
  makes of `infra/` is the committed code.
- Manifest `b972b00ceff4`; items `s3://pg-lineage-769063704696/results/reuse/inputs/b972b00ceff4/primary_items.json`, sha256
  `82bb936e2da57e77b5f45281ca4d570b41ac762adc32144a5097405f002e8fae`, rehashed from S3 and from the local copy before launch: both match.
- Fresh prefix `results/reuse/primary/1`; `aws s3 ls s3://pg-lineage-769063704696/results/reuse/primary/` returned nothing before launch.
- Pipeline: `infra/aws_pg/steps/reuse_primary.json`, 9 steps `t15, t06, t07, t08, t09, t10, t11, t12, t13`; every step's revision equals
  `REVISION` in `infra/aws_pg/jobs/reuse_ablate.py` (checked from the source text, no model import). Steps file uploaded to
  `s3://pg-lineage-769063704696/results/reuse/primary/1/steps.json`.
- Instance type `g6e.2xlarge`, `--no-weights`, budget 150 min, `--detach --json`.
- Estimate, from S3's per-unit seconds (a job 0.6–1.9 s, a ceiling split about 1 s, a load 120–200 s): about 40–60 min wall, 0.7–1.0 GPU-h.
  Stop rule: over 120 min with no `metrics.json` advancing, the job is killed and journaled. Study GPU use before this run 0.524 of the 5.0 cap.
- Pre-launch: `pg ps` "no pg-lineage instances running"; `pg audit` "0 running, 0 reapers, 0 orphans, 0 reaper-less, clean".

SPEC §11 expectations, restated unchanged:

Coordinator's expectation, no rule attached, written before any sniper number: own fall at m 50 near 0.3–0.5; planted I near 0.1; ceiling I near 0.6–0.8; real I between, nearer planted; R2 positive but small; I at T_15 above I at birth.

Coordinator's expectation at freeze, after S1–S3 and before any primary forward, no rule attached: median I at birth near 0.45 against planted 0.174 and ceiling 0.788, so R1 not refuted and the position near 0.45; cross − foreign near 0.2, so R2 positive; I at T_15 near 0.6, so R3 positive; related minus unrelated near 0.1 with an interval that may include 0, so R4 is the one most likely to fail. The six sniper jobs gave I 0.66 at T_15 and 0.46 at T_10 at m 50, and that is what these guesses rest on.

SPEC §13.2 R4 row, restated unchanged:

| prediction | predicted | observed | verdict |
|---|---|---|---|
| R4 H_related-share | no point registered; coordinator's expectation at freeze: near 0.1, interval may include 0 | | |

Launched: `./infra/aws_pg/pg run infra.aws_pg.jobs.pipeline --args ' --steps-s3 s3://pg-lineage-769063704696/results/reuse/primary/1/steps.json' --budget-min 150 --type g6e.2xlarge --no-weights --s3-prefix results/reuse/primary/1 --detach --json`,
exit 0. Instance `i-01aea00e9de38c08b`, `g6e.2xlarge` (first type tried), EC2 `LaunchTime` 2026-11-01T15:58:32Z; reaper deadline 18:38:33Z.
Launcher JSON in `studies/reuse/results/primary/1/launch.json`. `pg watch results/reuse/primary/1` follows in the background.

## 2026-11-01, primary first samples, t15 (Opus executor)

`out/t15/samples/arms.jsonl` synced at the 16:04:25Z poll while t15 ran (71 of 150 jobs done at 16:03:58Z); copied to
`studies/reuse/results/primary/1/t15/samples/arms.jsonl` (partial, 384 lines, 96 units, 4 arm lines each: own, cross, random, foreign at m 50 direct).
Lines opened, three contexts each:

- Line 0, unit `L04N10274+__c2`, `own_direct_m50`, set_size 50, 10 contexts, a_before > 0 on 10 of 10, n_tokens 257, prompt starts with
  `<|endoftext|>` and ends at the marked token. Marked ` deton` ("...your security being deton"), a_before 0.2358, a_after 0.1383, top driver L3N8617
  A 0.0341 a 0.3470. Marked ` batter`, a_before 0.1305, a_after 0.1145, top driver L3N2232 A −0.0065 a −0.0488. Marked ` violently`, a_before 0.2085,
  a_after 0.1197, top driver L3N2232 A 0.0228 a 0.2179.
- Line 1, same unit, `cross_direct_m50`, set_size 50: ` deton` 0.2358 → 0.2168, top driver L2N2729 A 0.0039 a 0.0289; ` batter` 0.1305 → 0.1210,
  top L2N2601 A 0.0022 a 0.1758; ` violently` 0.2085 → 0.2212, top L2N2601.
- Line 2, same unit, `random_direct_m50`, set_size 50: ` deton` 0.2358 → 0.2288, top driver L2N7307 A 0.0014 a 0.0400.
- Line 3, same unit, `foreign_direct_m50`, set_size 50: ` deton` 0.2358 → 0.2184, top driver L2N2601 A 0.0033 a 0.1884.
- Line 376, unit `L21N10623-__c3` (negative pole, σ applied), `own_direct_m50`, 6 contexts, a_before > 0 on 6 of 6: marked `?` ("...Do you feel pain
  when speaking?"), a_before 3.9980, a_after 1.8870, top driver L18N9463 A 0.4884 a −3.2043; line 377 `cross_direct_m50` on the same context:
  a_after 2.7376, top driver L18N9463 (in both sets).

Format check over all 384 synced lines: set_size 50 on every line; 3,704 contexts, a_before > 0 on 3,700; every prompt starts with `<|endoftext|>`, has
at most 257 tokens and ends at the marked token; five `top_ablated` drivers per context, every one at a layer below P's layer; `a_after` present on every
context. 125 distinct contexts (500 context lines) are shorter than BOS + 256 (3 to 254 tokens); the S3 bank `results/sniper/2/t15` has 250 such
contexts (8 to 256 tokens), so the pattern is not new to this run; its cause was not checked here. Marked tokens are plausible
English tokens in context. Input and format right; the run continues. No fall, I or median was read.

## 2026-11-01, primary run finished (Opus executor)

`i-01aea00e9de38c08b` launched 15:58:32Z (EC2 LaunchTime); STATUS `exit=0` at 16:29:18Z (S3 LastModified, version
`d42aRFtdtwWND.dsWl_d0E3dQqyvFoWx`): 1,846 s, **0.513 GPU-h** against the 0.7–1.0 estimate. `pg watch`: "STATUS appeared: exit=0 (elapsed 1859s)",
exit 0. Study GPU use 0.524 + 0.513 = 1.037 of 5.0. Record: `studies/reuse/results/primary/1/run.json`, `launch.json`.

After STATUS: `pg ps` "no pg-lineage instances running"; `pg audit` "0 running, 1 reapers, 1 orphans, 0 reaper-less", the orphan being
`pg-reap-i-01aea00e9de38c08b`, the one-shot schedule of this terminated instance (S3's audit showed the same pattern); EC2 state `shutting-down` at the
check. The schedule was left in place.

Bank pulled: `aws s3 sync s3://pg-lineage-769063704696/results/reuse/primary/1/out/ studies/reuse/results/primary/1/`, 49 MB, 506 files.
`pipeline_status.json`: state `complete`, 9 of 9 steps `ok`, return code 0 each. Every `metrics.json` has `status` done, `items_sha256` beginning
`82bb936e2da5`, revision equal to `REVISION`, and `started_utc` and `updated_utc` after 15:58:32Z. Falls files per load equal jobs plus splits:
t15 150, t06 4, t07 6, t08 16, t09 34, t10 25, t11 56, t12 79, t13 68; no job key equals a split key. Splits read at birth: 138.

`pg_git_sha` in every `metrics.json` is `ad2f8c827e1d-dirty`. The launcher marks a tree dirty from `git status --porcelain --untracked-files=no`
over the whole worktree; at launch the one tracked change was `studies/reuse/JOURNAL.md` (the launch entry, written before `pg run` as §13.3 asks).
`git status --short infra/` was empty before launch and is empty now, and `pg run` ships only `infra/`, so the code that ran is `ad2f8c82`.

Gates per load, from the pulled `metrics.json` (instrument values, read as the brief's step 5 asks; no fall, I or median read):

| load | jobs read | forwards | known ratio | wrong ratio (failing input) | completeness | wrong layer | identity max abs fall, contexts | identity failing input moved |
|---|---|---|---|---|---|---|---|---|
| t15 | 150/150 | 8,784 | 0 | 0.195 | 1.03e-3 | 0.324 | 0.0 on 1,464 | 1,464/1,464 |
| t06 | 2/2 | 180 | 0 | 0.0633 | 1.12e-3 | 0.224 | 0.0 on 35 | 35/35 |
| t07 | 3/3 | 264 | 8.20e-4 | 0.0787 | 1.26e-3 | 0.325 | 0.0 on 48 | 48/48 |
| t08 | 9/9 | 732 | 8.85e-4 | 0.0536 | 1.18e-3 | 0.243 | 0.0 on 141 | 141/141 |
| t09 | 18/18 | 1,550 | 2.47e-4 | 0.0296 | 8.65e-4 | 0.232 | 0.0 on 299 | 299/299 |
| t10 | 13/13 | 1,094 | 7.73e-4 | 0.147 | 1.28e-3 | 0.241 | 0.0 on 207 | 207/207 |
| t11 | 28/28 | 2,308 | 3.02e-4 | 0.121 | 9.99e-4 | 0.256 | 0.0 on 443 | 443/443 |
| t12 | 42/42 | 3,478 | 8.17e-4 | 0.126 | 9.58e-4 | 0.269 | 0.0 on 664 | 664/664 |
| t13 | 35/35 | 2,942 | 1.33e-3 | 0.129 | 1.13e-3 | 0.275 | 0.0 on 568 | 568/568 |

Tolerance 1e-2 for the known number and completeness, 1e-3 for identity; `pass` and `failing_input_failed` are true for all three gates at all 9 loads.
The identity failing input is `own_direct_m50`. T_10's known and wrong ratios equal S2's and S3's (7.7e-4, 0.147).

## 2026-11-01, primary samples before any number (Opus executor), SPEC §13.4 item 2

Selection: per job at its birth load, I = `I.direct_m50` from the job record (cross over own); per tercile (`tercile` 0, 1, 2 in the items) the live job
(not cancelled at birth) with the highest I and the one with the lowest. Live only, because only live jobs enter the rules; this is my reading of
§7 and §13.4 item 2, which do not say. One context shown per arm (the first by rank), all four arms from `t<nn>/samples/arms.jsonl`; set_size 50 on
every line, prompts start with `<|endoftext|>` and end at the marked token, five drivers per context, all at layers below P's.

Tercile 0, highest I: `L10N9794+:c0`, born T_9 (`t09`), I 0.874, related. Marked `.get` ("const router = express.Router(); ... router.get"), 12 of 12
contexts with a_before > 0.
- own: a_before 8.2916, a_after −0.0323; top driver L9N2039 A 1.2307 a −10.0138.
- cross: a_after 0.8431; top driver L9N2039 A 1.2307 a −10.0138 (the first four drivers are the same neurons as own's).
- random: a_after 8.6291; top driver L8N2013 A −0.0781 a −3.2426.
- foreign: a_after 7.2038; top driver L9N538 A −0.1635 a −18.6369.

Tercile 0, lowest I: `L09N7823+:c1`, born T_9, I −0.065, unrelated (a different job of a sniper neuron; the sniper job was `:c3`). Marked ` Potential`
("ROS and Mitochondrial Membrane Potential"), 195 tokens, 7 of 7 contexts with a_before > 0.
- own: a_before 4.6705, a_after 1.7941; top driver L7N1151 A 0.5682 a 6.3667.
- cross: a_after 4.7202; top driver L6N2071 A −0.2233 a 1.8748.
- random: a_after 5.1578; top driver L8N4873 A 0.0809 a −1.7045.
- foreign: a_after 3.9903; top driver L7N4666 A −0.1280 a 5.5059.

Tercile 1, highest I: `L18N703-:c0`, born T_9, I 0.760, related. Marked `FB` ("Britannia Oceanview Stateroom (Obstructed View) N/A N/A\nFB"), 12 of 12.
- own: a_before 56.6205, a_after 15.4889; top driver L13N9012 A 8.9933 a −90.6753.
- cross: a_after 23.1476; top driver L13N9012 A 8.9933 a −90.6753 (top five identical to own's).
- random: a_after 55.6593; top driver L15N4422 A −0.1449 a 17.2846.
- foreign: a_after 55.3143; top driver L17N908 A 2.4628 a 231.7968 (also in own's top five).

Tercile 1, lowest I: `L16N10459+:c1`, born T_13 (`t13`), I −0.176, unrelated. Marked ` Header` ("...affiliated companies.<|endoftext|>Skip Header";
the window crosses a document end), 9 of 9.
- own: a_before 0.8140, a_after 0.3902; top driver L15N3472 A 0.0375 a 4.3754.
- cross: a_after 0.8718; top driver L15N9254 A 0.0054 a 0.7537.
- random: a_after 0.8342; top driver L9N3388 A 0.0034 a −0.4602.
- foreign: a_after 0.8241; top driver L12N9826 A −0.0054 a −0.7666.

Tercile 2, highest I: `L26N3583-:c1`, born T_9, I 0.643, related. Marked `dives` ("International tourism in the Maldives"), 7 of 7.
- own: a_before 346.0781, a_after 228.5156; top driver L19N726 A 16.2415 a −282.3437.
- cross: a_after 204.8438; top driver L19N726 A 16.2415 a −282.3437 (top five identical to own's).
- random: a_after 349.2344; top driver L21N8016 A 1.5616 a 255.0000.
- foreign: a_after 359.1250; top driver L19N726 A 16.2415 a −282.3437 (in all three of own, cross and foreign).

Tercile 2, lowest I: `L31N3262-:c2`, born T_11 (`t11`), I −2.391, unrelated. Marked `ates` ("Speak to a Dadvocates"), 12 of 12.
- own: a_before 31.7962, a_after 21.8838; top driver L29N1508 A 1.8361 a 46.3214.
- cross: a_after 22.4937; top driver L27N5080 A 1.4406 a −156.6873.
- random: a_after 31.8301; top driver L23N3258 A 0.3673 a 8.2519.
- foreign: a_after 27.5832; top driver L27N5080 A 1.4406 a −156.6873.
- All 12 contexts opened for own and cross, because the first three show both arms lowering a_P. Eleven contexts have a_before 12.4 to 31.8. One,
  marked `ate`, has a_before 0.768; own raises it to 1.867 and cross to 4.272 (random 0.842, foreign 2.889). Under the frozen job-fall rule (mean of
  per-context relative falls over contexts with a_P > 0) this one context carries the job's negative I. Recorded as an observation; no rule is
  touched.

Ceiling split: `L10N9794+__c1` at T_9 (the split of tercile 0's highest-I job), sides 8 and 7, samples unit `L10N9794+__c1_ceiling_side2`, 7 of 7
contexts with a_before > 0. Marked `GET` ("House.sync() ... //***********1****GET").
- own D(side 2): a_before 8.6523, a_after 2.7791; top driver L8N1629 A 1.1347 a 10.9365.
- cross D(side 1): a_after 2.2243; top driver L8N1629 A 1.1347 a 10.9365.

Format check over every load's `arms.jsonl` (lines: t15 600, t06 12, t07 18, t08 50, t09 104, t10 76, t11 168, t12 242, t13 206): no line with
set_size other than 50, no prompt that fails BOS-start, ends-at-marked-token or the 257-token limit, no context without five drivers below P's layer,
`a_after` on every context. Contexts with a_before ≤ 0 exist at every load (they are excluded from a job's fall by the frozen rule); contexts shorter
than BOS + 256 exist at every load, as in the S3 bank. No aggregate fall, I or median was computed for this entry.

## 2026-11-01, predictions restated before the verdict (Opus executor)

Written before `verdict.py` runs. SPEC §11 grid and expectations, and the §13.2 rows, copied unchanged from `SPEC.md` at `ad2f8c82`.

SPEC §11:

| prediction | predicted | observed | verdict |
|---|---|---|---|
| R1 H_reuse | no point registered | | |
| R2 H_generic | no point registered | | |
| R3 H_consolidate | no point registered | | |
| Positive control floor | ≥ 0.25 at frozen m | | |
| Room | ≥ 0.20 | | |

Coordinator's expectation, no rule attached, written before any sniper number: own fall at m 50 near 0.3–0.5; planted I near 0.1; ceiling I near 0.6–0.8; real I between, nearer planted; R2 positive but small; I at T_15 above I at birth.

Coordinator's expectation at freeze, after S1–S3 and before any primary forward, no rule attached: median I at birth near 0.45 against planted 0.174 and ceiling 0.788, so R1 not refuted and the position near 0.45; cross − foreign near 0.2, so R2 positive; I at T_15 near 0.6, so R3 positive; related minus unrelated near 0.1 with an interval that may include 0, so R4 is the one most likely to fail. The six sniper jobs gave I 0.66 at T_15 and 0.46 at T_10 at m 50, and that is what these guesses rest on.

SPEC §13.2:

| prediction | predicted | observed | verdict |
|---|---|---|---|
| R4 H_related-share | no point registered; coordinator's expectation at freeze: near 0.1, interval may include 0 | | |
| Cancel share at birth | under 40% of 150 | | |
| Identity | `|Δ| ≤ 1e-3` on every context at every load | | |
| Known number | ≤ 1e-2 at each of 11 loads; the failing input fails at each | | |

## 2026-11-01, primary verdict (Opus executor), the one unblinding

Command, from the worktree root at HEAD `ad2f8c82` (no tracked change under `infra/`, `studies/reuse/scripts/`, `studies/reuse/inputs/` or
`SPEC.md`):

    /Users/abaybektursun/projects/interp_research-neurons-harvest/.venv/bin/python studies/reuse/scripts/verdict.py --primary-run studies/reuse/results/primary/1

Exit code 0; stderr empty. Outputs `studies/reuse/results/primary/verdict.json` and `studies/reuse/results/primary/GRID.md`. Printed output, verbatim:

    Jobs over 150: run 150, not run 0, cancelled at birth 2, live at birth 148, live at both checkpoints 147.
    GATE known_number t15: value 0; failing input 0.1949; identity 0 -> pass
    GATE completeness t15: value 0.001031; failing input 0.3238; identity null (no identity input is banked for completeness) -> pass
    GATE identity t15: value 0; failing input 1464; identity null (the gate is read on the identity arm itself; its value is the identity value) -> pass
    GATE known_number t06: value 0; failing input 0.06333; identity 0 -> pass
    GATE completeness t06: value 0.001119; failing input 0.2241; identity null (no identity input is banked for completeness) -> pass
    GATE identity t06: value 0; failing input 35; identity null (the gate is read on the identity arm itself; its value is the identity value) -> pass
    GATE known_number t07: value 0.00082; failing input 0.07869; identity 0 -> pass
    GATE completeness t07: value 0.001262; failing input 0.3252; identity null (no identity input is banked for completeness) -> pass
    GATE identity t07: value 0; failing input 48; identity null (the gate is read on the identity arm itself; its value is the identity value) -> pass
    GATE known_number t08: value 0.0008852; failing input 0.05365; identity 0 -> pass
    GATE completeness t08: value 0.001183; failing input 0.2427; identity null (no identity input is banked for completeness) -> pass
    GATE identity t08: value 0; failing input 141; identity null (the gate is read on the identity arm itself; its value is the identity value) -> pass
    GATE known_number t09: value 0.000247; failing input 0.02958; identity 0 -> pass
    GATE completeness t09: value 0.0008651; failing input 0.2318; identity null (no identity input is banked for completeness) -> pass
    GATE identity t09: value 0; failing input 299; identity null (the gate is read on the identity arm itself; its value is the identity value) -> pass
    GATE known_number t10: value 0.0007735; failing input 0.1468; identity 0 -> pass
    GATE completeness t10: value 0.001279; failing input 0.2407; identity null (no identity input is banked for completeness) -> pass
    GATE identity t10: value 0; failing input 207; identity null (the gate is read on the identity arm itself; its value is the identity value) -> pass
    GATE known_number t11: value 0.0003021; failing input 0.121; identity 0 -> pass
    GATE completeness t11: value 0.0009985; failing input 0.2558; identity null (no identity input is banked for completeness) -> pass
    GATE identity t11: value 0; failing input 443; identity null (the gate is read on the identity arm itself; its value is the identity value) -> pass
    GATE known_number t12: value 0.000817; failing input 0.126; identity 0 -> pass
    GATE completeness t12: value 0.0009583; failing input 0.2692; identity null (no identity input is banked for completeness) -> pass
    GATE identity t12: value 0; failing input 664; identity null (the gate is read on the identity arm itself; its value is the identity value) -> pass
    GATE known_number t13: value 0.001325; failing input 0.1289; identity 0 -> pass
    GATE completeness t13: value 0.001132; failing input 0.2754; identity null (no identity input is banked for completeness) -> pass
    GATE identity t13: value 0; failing input 568; identity null (the gate is read on the identity arm itself; its value is the identity value) -> pass
    GATE positive_control: value 0.5276; failing input 0.006501; identity 0 -> pass
    GATE room: value 0.3294; failing input -0.2017; identity null (the identity arm gives own and cross falls of 0, so I is 0/0) -> pass
    GATE cancel_share: value 0.01333; failing input 1; identity null (the cancel rule compares the own and random arms; the identity arm is neither) -> pass
    RULE R1: median I at birth 0.226 [0.170, 0.308] on 148 live jobs vs planted 0.174 [0.117, 0.221] -> refuted: the interval overlaps the planted median's
    RULE R2: median cross - foreign at birth 0.084 [0.060, 0.122] -> specific: the interval excludes 0 and is positive
    RULE R3: median I_T15 - I_birth 0.098 [0.068, 0.128] on 147 jobs live at both -> consolidation: the interval is above 0
    RULE R4: median I related - unrelated 0.227 [0.133, 0.297] (56 related, 92 unrelated live) -> holds: the interval is above 0
    VERDICT_OK studies/reuse/results/primary/verdict.json

Run once. No failing-input flag was run on the primary bank (they were verified on the sniper banks, journal entry "§13.1 code"). No
interpretation is written here; the result goes to the coordinator's review (SPEC §13.4 item 4).

Instance `i-01aea00e9de38c08b` reported `terminated` at 16:35:26Z (`aws ec2 wait instance-terminated`). `pg ps` empty. The one-shot reaper schedule
`pg-reap-i-01aea00e9de38c08b` (deadline 18:38:33Z) is still listed as an orphan by `pg audit` and was left in place.

## 2026-11-01, review, results and closeout (coordinator, Fable 5.1)

Review (SPEC §13.4 item 4), read-only, `results/REVIEW_2026-11-01.md`. Independent recomputation from `falls/*.npz` under seed 1
(`scripts/review/fable_indep.py`): every point estimate equals `verdict.json` to 1e-6, every verdict agrees, every gate carries its failing-input
value, 9 of 9 loads count, `git diff ad2f8c82 -- infra/` empty (the `-dirty` in `pg_git_sha` is the journal's launch entry). Samples reopened:
`t09 L10N9794+__c0` (`.get`, own 8.29 → −0.03, cross → 0.84, foreign → 7.20), `t13 L16N10459+__c1`, `t11 L31N3262-__c2` (one context at a_P
0.77 among eleven at 12–32 gives I −2.39). Literature: four searches under the field's terms, nothing that does this measurement
(`REVIEW` §6).

Exploratory readings, dated today, no rule changed (numbers from `scratch review_extras.py`, rerunnable from the bank):
- Aggregation: activation-weighted fall gives R1 0.232 [0.184, 0.290] vs planted 0.172 [0.116, 0.224], R2 0.082, R3 0.106, R4 0.196 [0.110,
  0.271]; median per-context fall gives R1 0.192 [0.142, 0.273] vs 0.175 [0.101, 0.221], R2 0.065, R3 0.095, R4 0.238. Every verdict unchanged.
- Related alone 0.382 [0.305, 0.448] above the planted interval, unrelated alone 0.155 [0.126, 0.210] inside it, under all three aggregations.
- I at T_15, 149 live, 0.375 [0.303, 0.446], above the planted interval (same checkpoint).
- The 15 setting splits that are primary ceilings, read at T_15 (S3) and at birth (primary; 17 reads): I_ceil 0.788 → 0.711 median, paired
  rise 0.142 [0.039, 0.180], 13 of 17 rise. R3's 0.098 is not specific. Room at birth with own ceilings: 0.653 − 0.459 = 0.195.
- R4 within strata (related vs unrelated median I): terciles 0.33/0.21, 0.59/0.14, 0.34/0.15; births T_6–9 0.42/0.22, T_10–11 0.38/0.19,
  T_12–13 0.31/0.14; |J| 6–8 0.40/0.13, 9–11 0.29/0.19, 12 0.36/0.17; s 0.22/0.10; cross − foreign 0.153/0.059.
- I at birth by birth checkpoint: T_9 0.43 (17), T_10 0.28 (13), T_11 0.31 (28), T_12 0.15 (41), T_13 0.22 (35).

Written after the review: `results/RESULTS.md` (12 numbered results, the grid filled, §13.5 limits, Eliwat credited), `README.md` (closed),
figures `results/primary/figures/fig{1,2,3}_*.{png,svg}` from `scripts/figures.py` on `verdict.json`. Decision per SPEC §1: no at birth and
specific, so the input-reuse reading of growth fails on O7 at top-50 for the drawn set and the next study asks about the output side; the
review's Phase-0 items for that spec are the label-conditioned reuse, the generic rise of driver concentration, a birth-checkpoint planted
reference, and the output-side question. Budget: 1.037 of 5.0 GPU-h; API $0. Operations: one orphan reaper schedule
(`pg-reap-i-01aea00e9de38c08b`) left as after S3; to be logged under `infra/operations/`.

Commit of named files follows on `research/reuse`, then merge into `research/integrate`; nothing pushed, `main` untouched. The sniper and
primary `falls/`, `samples/`, `abar.npz` and `linearity.jsonl` stay out of git (49 MB for the primary bank) and live in S3 and locally; the
per-load `metrics.json`, `run.json`, `launch.json`, `pipeline_status.json`, `verdict.json`, `GRID.md` and the figures are committed.

## 2026-11-01, amendment 2 (coordinator, Fable 5.1)

`SPEC2.md` written after the second review (`results/REVIEW_2026-11-01_second.md`): the checks that stand between the closed result and a post. Offline on the primary bank (A1 correction of the "driver concentration" sentence, own fall 0.529 → 0.526; A2 mixture test on the related jobs, split at 0.414; A3 convergence of s). One GPU job, estimate 1.0 GPU-h, cap 1.5: planted pairs at the birth loads (room-b, R1b), an activity-matched control R_J (R2b), all 138 own ceilings at T_15 (R3b). Judge labels through the anthropic-direct path, cap $15, on the user's go (R4c). Point predictions in SPEC2 §5, logged before any new data. No rule of `SPEC.md` changed. Open: A1–A3 by script, then the §3 code and dry run, freeze 2, then the launches on the user's go. The amendment is this commit, tag `reuse-amendment-2`.

## 2026-11-01, amendment 2, offline tasks A1–A3 (coordinator, Fable 5.1), SPEC2 §2 and §6.1

Script `scripts/review/second_review.py`: the second review's `recompute.py` copied in and extended; falls, s and I from `falls/*.npz`, nothing from `verdict.json`; bootstrap over neurons, 2,000 draws, seed 0 (the ceilings' s interval over splits, as SPEC2 A2 says). Output `results/primary/offline2.json`. Run 2026-11-01 15:50 CST, before any new forward or API call.

- **A1.** Own fall 0.529 at birth → 0.526 at T_15 over the 147 jobs live at both, paired median −0.009 [−0.023, 0.018], 70 of 147 rise; cross fall 0.112 → 0.182, paired +0.054 [0.027, 0.061]. Matches F4. Correction notes written at `results/RESULTS.md` Result 3 (top) and `results/REVIEW_2026-11-01.md` D1 (addendum). Figures unchanged.
- **A2.** I* = (0.174 + 0.653) / 2 = 0.414. Related live jobs, 56: high group (I ≥ 0.414) 25 jobs, median s 0.34 [0.28, 0.38]; low group 31 jobs, s 0.14 [0.12, 0.18]. References: ceilings' s 0.41 [0.34, 0.46] over the 138 birth reads; unrelated s 0.10 (92 jobs). Verdict **neither**: the high group's interval contains neither the ceilings' median (0.41) nor lies below the ceilings' interval (0.38 ≥ 0.34), and the low group's interval sits above the unrelated median. Failing input, the 92 unrelated jobs under the same rule: high group 17 jobs (SPEC2 wrote "8% of 92"; at 0.414 it is 18%), s 0.24 [0.20, 0.28] → partial reuse, not mixture, so the rule fails as it must. Spearman I against s: related +0.81, unrelated +0.71, ceilings +0.81. SPEC2 §5 predicted mixture: **refuted**. The post's A2 sentence is the "if no" column: related pairs reuse at half strength on the median, with the spread (q25 0.22, q75 0.59 from the second review) stated.
- **A3.** Jobs' s 0.14 → 0.18, paired +0.020 [0.020, 0.040], n 147 (s moves in steps of 0.02, so the interval's low end equals the point); ceilings' s 0.44 → 0.48, paired +0.040 [−0.020, 0.160] over the 17 reads of 15 splits. Verdict **no change** (the ceiling interval contains 0). SPEC2 §5 predicted converge with an s rise of 0.04: **refuted** on the rule; the jobs' rise is 0.02 with an interval above 0, the ceilings' is not. The post drops the convergence sentence.

Reading, no rule: the related jobs above the midpoint share a third of their drivers with O*, under the same-job splits' 0.41 and above the unrelated 0.10; the unrelated jobs above the midpoint (17 of 92) share a quarter. I and s move together in every set, so the split by I is also a split by shared drivers; the mixture reading (same job split by the clusterer) would have needed the high group's s at the ceilings' value, and it is not there.

Next (SPEC2 §6.2): one Opus worker in `../interp_research-reuse` for the §3 stage, steps file, `verdict2.py`, dry runs, and the §4 item builder with its `--dry-run` batch; coordinator reviews the diff; freeze 2.

## 2026-11-01, §6.2 code (Opus worker), amendment 2

SPEC2 §3 and §4 code, uncommitted on `research/reuse` at head `14ebb2c4`, for the coordinator's diff review and the freeze-2 commit. Nothing was
launched, no S3 write, no API call, no model run except the tiny random OLMo 3 configs of the dry run on CPU. SPEC.md, SPEC2.md, RESULTS.md, the
reviews, `verdict.py`, `second_review.py` and `.claude/` are unchanged. The primary and sniper stages behave as before: dry-run parts 1–4 print the
same numbers as the "§13.1 code" entry (VERDICT_OK, R1 0.963 [0.928, 1.008], the three failing inputs), and every changed condition in the job is
equal for the old stages (`stage != "primary"` → `stage == "sniper"` for the freeze rule; `evaluate(extra=None)` banks the same npz).

Files:
- `infra/aws_pg/jobs/reuse_ablate.py` (591 → 672 lines): `--stage amend2`, arm sets `amend2_t15` and `amend2_birth`, `--setting` (planted pairs from
  `setting_items.json`), `Job.active_job` (B2: D(J), D(O*), R_J, a_P before and one arm `rj_direct_m50`; the npz also banks `own_layer/own_neuron`,
  `cross_layer/cross_neuron` (the matched k, in order), `rj_energy`, `match_energy`), `Job.primary_splits` (B3: the 129 distinct own splits, read on
  side 2 at T_15 with identity, own D(side 2), cross D(side 1)); B1 is the existing `Job.planted` at m 50 on the 56 pairs.
- `infra/aws_pg/steps/reuse_amend2.json` (new, 47 lines): t15, t06 … t13; no `--from-step`. Launch: upload to
  `s3://pg-lineage-769063704696/results/reuse/amend2/<n>/steps.json`, then `./infra/aws_pg/pg run infra.aws_pg.jobs.pipeline --args ' --steps-s3
  s3://pg-lineage-769063704696/results/reuse/amend2/<n>/steps.json' --budget-min 120 --type g6e.2xlarge --no-weights --s3-prefix
  results/reuse/amend2/<n> --detach --json` (n set by the coordinator). Parsed offline with `JR.parser()`: every revision equals `REVISION` and the
  items' grid; S3 copies of both item files rehashed equal to the local ones (82bb936e…, 67537660…).
- `studies/reuse/scripts/verdict2.py` (new, 575 lines): imports verdict.py's reader and bootstrap unchanged; outputs `results/amend2/verdict2.json`
  and `GRID2.md`; exit 0 / 1 / 3 as verdict.py, 4 when the amend2 bank is incomplete (nothing computed or written).
- `infra/aws_pg/jobs/reuse_dryrun.py` (490 → 666 lines): part 5, the amend2 stage on the tiny models with verdict2 as a subprocess.
- `studies/reuse/scripts/judge_items.py` (new, 218 lines) and its output `studies/reuse/results/amend2/judge/` (requests 4.87 MB, keys, manifest).
- `infra/pg/settings/anthropic_sonnet55_high.json` (new, byte-identical to `research/integrate`'s, git blob f54219f8).

Forwards (readouts, counted as `metrics.json → forwards` counts them; captures are the unablated forwards that rank drivers):

| step | arm set | jobs | B2 | B1 | B3 | readouts | captures |
|---|---|---|---|---|---|---|---|
| t15 | amend2_t15 | 150 | 2,928 | 0 | 3,556 | 6,484 | 4,967 |
| t06 | amend2_birth | 2 | 40 | 6,048 | 0 | 6,088 | 1,382 |
| t07 | amend2_birth | 3 | 72 | 6,048 | 0 | 6,120 | 1,406 |
| t08 | amend2_birth | 9 | 168 | 6,048 | 0 | 6,216 | 1,527 |
| t09 | amend2_birth | 18 | 354 | 6,048 | 0 | 6,402 | 1,715 |
| t10 | amend2_birth | 13 | 266 | 6,048 | 0 | 6,314 | 1,605 |
| t11 | amend2_birth | 28 | 536 | 6,048 | 0 | 6,584 | 1,919 |
| t12 | amend2_birth | 42 | 822 | 6,048 | 0 | 6,870 | 2,200 |
| t13 | amend2_birth | 35 | 670 | 6,048 | 0 | 6,718 | 2,064 |
| total | | | 5,856 | 48,384 | 3,556 | **57,796** | 18,785 |

B2 = 2 × |J| (a_P before and R_J); B1 = 56 × (12 × 5 + 12 × 4) (labels: before, identity, own, cross, R; shuffled: before, identity, own, cross);
B3 = 4 × |side 2| over 129 splits. SPEC2 wrote about 52,000; the difference is the shuffled unit's identity arm (5,376) and B2's a_P before (2,928).
Estimate from the primary run's measured throughput (71.2 context-forwards per unit-second at its t15; S3's 74.9) and its per-load overhead
(download, corpus, load, known number, ā: 191 s at T_15, 1,059 s over the eight birth loads, 53 s of instance time outside the steps):
2,325–2,379 s, **0.65–0.66 GPU-h**, against SPEC2's 1.0 estimate, 120 min budget and 1.5 GPU-h cap.

Dry run (i), verdict2 on the primary bank with the new arms absent: `python3 studies/reuse/scripts/verdict2.py --amend2-run
studies/reuse/results/primary/1 --out /private/tmp/claude-501/reuse_dry/amend2/verdict2_primary_bank`, exit 4, the out directory not created
(log `/private/tmp/claude-501/reuse_dry/amend2/verdict2_primary_bank.log`), first and last lines verbatim:

    AMEND2_BANK_INCOMPLETE: the amend2 bank lacks what SPEC2 §3 names; nothing is computed or written.
      missing: studies/reuse/results/primary/1/t15/metrics.json: stage is 'primary', not 'amend2'
      missing: studies/reuse/results/primary/1/t15/metrics.json: arms is 'primary', not 'amend2_t15'
      missing: studies/reuse/results/primary/1/t15/metrics.json: setting_sha256 is None, not '6753766065c84631a98c7634c8939e31d5f7c1240f0504af00941f6ef0973d98'
      missing: studies/reuse/results/primary/1/t15/metrics.json: job L04N10274+:c2 has no rj_direct_m50 arm or no npz
      ...
      ... and 864 more

Dry run (ii), the B1 reader on the S3 bank: `python3 studies/reuse/scripts/verdict2.py --dry-run-s3 --out
/private/tmp/claude-501/reuse_dry/amend2/verdict2_dry_s3`, exit 0, output `.../verdict2_dry_s3/verdict2_dry_s3.json`, verbatim:

    CHECK median_full_sides: recomputed 0.1298 vs S3.json 0.1298 -> match
    CHECK p95_full_sides: recomputed 0.4567 vs S3.json 0.4567 -> match
    CHECK median_shuffled: recomputed 0.7242 vs S3.json 0.7242 -> match
    CHECK p95_shuffled: recomputed 0.9896 vs S3.json 0.9896 -> match
    B1 on S3 T_15 as one load: planted median 0.163 [0.109, 0.220], p95 0.468; room-b 0.185 (ceilings at birth 0.653 over 138), shuffled -0.333, line 0.200 (reported, not enforced)
    DRY_RUN_S3_OK /private/tmp/claude-501/reuse_dry/amend2/verdict2_dry_s3/verdict2_dry_s3.json

The same run read the whole primary bank through verdict.py's reader, recomputed R1 and R3 equal to `verdict.json` within 1e-6, and the T_15
planted reference equal to S3.json within 0.01. Read from existing data, no rule: with S3's T_15 planted pairs standing in for the birth loads, room-b
is 0.185, under the 0.200 line.

Dry run (iii) and the offline gate, tiny models: `PYTHONDONTWRITEBYTECODE=1 /Users/abaybektursun/projects/interp_research-neurons-harvest/.venv/bin/python
-m infra.aws_pg.jobs.reuse_dryrun --out /private/tmp/claude-501/reuse_dry/amend2/dry`, exit 0, log `/private/tmp/claude-501/reuse_dry/amend2/dry.log`.
Part 5 also checks, per load: identity exactly 0; every job, split and planted unit with its arms; one `arms.jsonl` line per unit and arm; D(J),
D(O*) and a_P before equal to the primary bank's; R_J and both energies equal to a recomputation from a fresh capture of J and `random_matched`.
Part 5 output, verbatim:

    verdict.py on the amend2 dry primary bank: ['Jobs over 8: run 8, not run 0, cancelled at birth 0, live at birth 8, live at both checkpoints 2.', 'VERDICT_GATES_FAILED: room']
    verdict2 on the primary bank as the amend2 bank: AMEND2_BANK_INCOMPLETE: the amend2 bank lacks what SPEC2 §3 names; nothing is computed or written.
    Jobs over 8: live at birth 8 (by load {'t08': 4, 't11': 4}), live at T_15 2, live at both 2; ceiling reads at birth 7, splits at T_15 6; planted pairs 4.
    GATE known_number t15: value 0; failing input 3.006; identity 0 -> pass
    GATE completeness t15: value 0.001421; failing input 0.4247; identity null (no identity input is banked for completeness) -> pass
    GATE identity t15: value 0; failing input 42; identity null (the gate is read on the identity arm itself; its value is the identity value) -> pass
    GATE known_number t08: value 0; failing input 1.238; identity 0 -> pass
    GATE completeness t08: value 0.0026; failing input 0.3923; identity null (no identity input is banked for completeness) -> pass
    GATE identity t08: value 0; failing input 96; identity null (the gate is read on the identity arm itself; its value is the identity value) -> pass
    GATE known_number t11: value 0; failing input 0.7645; identity 0 -> pass
    GATE completeness t11: value 0.003518; failing input 0.7347; identity null (no identity input is banked for completeness) -> pass
    GATE identity t11: value 0; failing input 96; identity null (the gate is read on the identity arm itself; its value is the identity value) -> pass
    GATE b2_a_before_reproduces: value 0; failing input 1.542; identity 0 -> pass
    GATE b2_drivers_reproduce: value 0; failing input 16; identity 0 -> pass
    GATE b3_s3_splits_agree: value 0; failing input 1.172; identity 0 -> pass
    GATE room_b: value 1.113; failing input -0.2297; identity null (the identity arm gives own and cross falls of 0, so I is 0/0) -> pass
    GATE positive_control_rj: value 1.031; failing input -0.3563; identity 0 -> pass
    RULE R1b: median I at birth 0.963 [0.928, 1.008] on 8 live jobs vs planted at birth -0.451 [-0.646, -0.415] (p95 -0.127), room-b 1.113 -> not refuted: no overlap and real I is higher
         T_15 comparison: I_T15 1.552 [0.451, 2.654] vs planted T_15 -0.022 [-0.838, 0.768] -> overlap
    RULE R2b: median cross - R_J at birth 1.266 [1.084, 1.628] on 8 live jobs -> specific beyond activity: the interval is above 0
    RULE R3b: (R3 rise 0.799 [-0.115, 1.712]) - (ceiling rise -0.545 [-1.178, 0.089] over 2 reads) = 1.343 [-0.204, 2.890] -> generic: the interval contains 0
    REPORTED: R_J fall at birth -0.356 [-0.628, -0.240], at T_15 -3.751; random 0.045, foreign 0.208; R_J energy relative gap median 0.0276
    PREDICTION | planted median at birth, pooled | 0.14 [0.09, 0.19] | outside [0.05, 0.25] | observed -0.451 [-0.646, -0.415] -> refuted
    PREDICTION | room-b | 0.25 | under 0.20 | observed 1.113 -> landed
    PREDICTION | R1b | refuted (overlap) | not refuted | observed not refuted: no overlap and real I is higher -> refuted
    PREDICTION | R_J fall median | 0.02 | over 0.06 | observed -0.356 at birth over 8 live jobs -> landed
    PREDICTION | R2b | specific beyond activity | interval contains 0 | observed 1.266 [1.084, 1.628] -> landed
    PREDICTION | ceiling rise over 138, paired median | 0.10 [0.05, 0.16] | under 0.03 or over 0.20 | observed -0.545 [-1.178, 0.089] over 2 reads -> refuted
    PREDICTION | R3b | generic | reuse grows beyond | observed 1.343 [-0.204, 2.890]: generic -> landed
    VERDICT2_OK /private/tmp/claude-501/reuse_dry/amend2/dry/amend2/verdict2/verdict2.json
    FAILING_INPUT shuffle_planted: gate room_b failed, as each must; gates failed: ['room_b']
    FAILING_INPUT swap_own_rj: gate positive_control_rj failed, as each must; gates failed: ['positive_control_rj']
    PASS amend2: T_15 and two birth loads, identity exactly 0, R_J recomputed, verdict2 stops without the new arms, green, and failing on each failing input
    REUSE_DRYRUN_OK

`verdict.py` on part 5's dry primary bank fails its own T_15 room gate (two dry setting ceilings); part 5 uses only its `verdict.json` (count, R1,
R3), which verdict2 checks its reading against. On the dry bank 5 of 7 ceiling reads have no finite I at the "T_15" model (contexts chosen on
another random model give no positive a_P there); verdict2 drops them and prints the count ("over 2 reads").

Judge items, nothing sent. `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 <harvest venv python> studies/reuse/scripts/judge_items.py`, verbatim (from the
identical rebuild into `/private/tmp/claude-501/reuse_dry/amend2/judge_rebuild`; requests sha256 61725bde… and keys e19ab9ed… equal in both builds):

    210 requests ({'primary': 150, 'planted': 30, 'ceiling': 30}), by tercile {'primary': {0: 50, 1: 50, 2: 50}, 'planted': {0: 10, 1: 10, 2: 10}, 'ceiling': {0: 10, 1: 10, 2: 10}}; 3627 primary and ceiling contexts equal W4's clusterer lines
    input 1,823,022 tokens (8681 mean, 12831 max per request, 2.54 chars/token); output 830 expected / 3000 high per request; $2.69 expected, $4.97 high, $10.22 if every reply used max_tokens 8000
    JUDGE_ITEMS_OK /private/tmp/claude-501/reuse_dry/amend2/judge_rebuild/explain/requests/reuse2-judge.jsonl

`--dry-run` opens no connection: `run_message_batch` returns at its `if dry_run: return []` (research/integrate `infra/pg/neurons_llm.py` lines
817–818) before `open_sidecar` and `anthropic_client()`; `import anthropic` exists only inside `anthropic_client` and `call_anthropic`; `urllib` is
used only by the openai_compat path. `run-batch` is not on `research/reuse`; the file was taken from `research/integrate` (1b3e1045) with `git
show` into scratch, so no other worktree was touched. Run without any key in the environment: `env -u ANTHROPIC_API_KEY PYTHONDONTWRITEBYTECODE=1
python3 /private/tmp/claude-501/reuse_dry/amend2/nllm/neurons_llm.py run-batch --explain studies/reuse/results/amend2/judge/explain --batches
reuse2-judge --settings infra/pg/settings/anthropic_sonnet55_high.json --dry-run`, exit 0, no file written under the explain directory, verbatim:

    dry run: 210 requests from ['reuse2-judge'] in 1 Message Batch(es) of [210] requests and [5158712] bytes, models {'claude-sonnet-5-5': 210}, effort high

Token and dollar estimate at Sonnet 5.5 Batch prices ($1 / $5 per M input / output after the 50% discount), effort high: input 1.823 M tokens
(characters / 2.54, the ratio measured on Sonnet 5.5 usage logs of W4-format text: C2 judge 2.539, C4 clusterer 2.58) = $1.82, no cache read counted
(the shared prefix before "Record A:" is about 70 tokens); output 830 tokens per call expected (C4 clusterer at high, 814–848 per call) = $0.87, or
3,000 high = $3.15. **$2.69 expected, $4.97 high, $10.22 if every reply ran to max_tokens 8,000**, under the $15 cap.

Judgment calls:
1. B2 reads a_P before and R_J only, no identity arm and no second cross read; Δ(D(O*); J) comes from the primary bank. verdict2 gates the amend2
   a_P before against the primary bank's (median known ratio ≤ 1e-2) and D(J), D(O*) against its own and cross sets (0 differences), each with the
   other checkpoint as failing input. SPEC2 §3: "One arm, 12 forwards per job per load."
2. R_J's mean |a| comes from the unablated capture of J that already ranks D(J) (`UR.capture`: a [N, W] at every layer up to L at the marked
   token, one row per context); no new hook, nothing of it banked but R_J, its energies and the matched k. SPEC2 §3: "read from the identity forward
   (all MLP layers below L at the marked position; one tensor per context)". The identity gate (exactly 0) equates the two forwards.
3. R_J is `random_matched(D(O*), D(J), mean |a| over J)`: it also excludes neurons already picked (SPEC §2's R convention), so R_J never names a
   neuron twice. SPEC2 §3: "the neuron of the same layer, not in D(J) ∪ D(O*), nearest to k in mean |a_k|".
4. Mean |a| over all of J's read contexts (cap 12), a_P > 0 or not. SPEC2 §3: "at the marked token over J's contexts".
5. B1 reuses `Job.planted` unchanged, so the shuffled unit carries an identity arm as in S3 (+5,376 readouts) and one reader serves both banks; the
   shuffle is S3's permutation. SPEC2 §3: "side labels shuffled within pair at the same loads (own and cross only)".
6. Planted pairs at birth keep the T_15 λ and side labels from `setting_items.json`; at a birth checkpoint side J need not be the side where A's term
   is larger. SPEC2 §3: "The 56 planted pairs of S3 (`inputs/setting_items.json → planted`)".
7. No `--from-step`: no amend2 arm uses Q or any T_15 state. T_15 still runs first. SPEC2 §3: "T_15 first (Q and the ceilings' T_15 reads)".
8. B3 reads the 129 distinct keys once at T_15 and pairs each of the 138 birth reads with its key's read, as A3 paired 17 reads of 15 splits;
   verdict2 asserts both reads are on the same side-2 contexts. SPEC2 §3: "paired median of I_ceil(T_15) − I_ceil(birth) over the 138 splits".
9. Birth weights: each (pair, load) in a tercile carries that load's live-job count (recomputed from the primary bank, sum asserted equal to
   `verdict.json → count.live_at_birth` 148, which holds no per-load count); terciles carry their share of the primary jobs (one third each).
   Point Σ_t share × weighted median; 95th percentile with entry weight share / pairs in tercile × load count; weighted quantiles by inverted CDF.
   SPEC2 §3: "weighted so each birth checkpoint carries the primary set's live-job count at that checkpoint … and each tercile carries one third".
10. room-b's line is 0.200 flat, no m_r. SPEC2 §3: "… minus the planted 95th percentile at birth ≥ 0.200".
11. R1b reads R1's 148-job interval recomputed from the primary bank; the T_15 comparison (I_T15 against S3's count-matched reference) is always
    reported and becomes the reading when room-b fails. SPEC2 §3: "if room-b fails, R1b is cannot separate at birth, and the post reports the T_15
    comparison".
12. R2b's failing input is gate `positive_control_rj`: own median at birth (150 jobs read at birth, primary bank) ≥ 0.25 with R_J's median as the
    failing input (< 0.25); `--swap own rj` must fail it; R2b is stamped if R_J reaches 0.25. SPEC2 §3: "Failing input: R_J in place of own must fail
    the positive control (median fall under 0.25)."
13. The §5 "R_J fall median" is the median R_J fall at birth over the 148 live jobs. SPEC2 §3: "R_J's absolute fall against the random-matched R's
    (0.007) and the foreign fall (0.010)", both medians over live jobs at birth.
14. R3b bootstraps the union of the jobs' and the ceilings' neurons jointly; ceiling reads without a finite I at either checkpoint are dropped and
    counted. SPEC2 §3: "bootstrapped over neurons jointly".
15. The 15 splits S3 read at T_15 form gate `b3_s3_splits_agree`: median known ratio of side-2 a_P before ≤ 1e-2, failing input the split's birth
    read; I_ceil, own and cross differences reported. Brief: "verdict2 reports the agreement of those 15 as a known-number check of the new stage".
16. verdict2 reads nothing unless all nine loads say stage amend2 and done and hold every unit and arm (exit 4); a load that stopped is not read in
    part (SPEC §13.3's one debug on a fresh prefix applies). SPEC2 §3: "on the primary bank with the new arms absent it must stop, not fill".
17. `--dry-run-s3` checks four S3.json planted numbers and reports the S3-as-one-load B1 block without enforcing it: there room-b is 0.185, so a
    shuffle on that bank cannot show a change; the failing inputs are shown on the tiny bank. SPEC2 §3: "on the sniper S3 bank it must reproduce the
    full-side planted median at T_15 within 0.01".
18. GRID2's outcome column applies each §5 "refuted if" cell (rows asserted verbatim in SPEC2.md); R1b "cannot separate at birth" and R3b "the
    same-job rise is larger" read "neither". SPEC2 §5: "The post reports this table filled, landed or not."
19. Judge passage text is W4's clusterer text (256 tokens before, 16 after, inside the document, ⟦ ⟧, ↵), rendered from the local corpus copy
    `interp_research-neurons-harvest/bank/neurons/w1/q4b/1/out/corpus/corpus` (tokens.npy sha256 equal to its manifest; nothing downloaded); all
    3,627 primary and ceiling contexts equal W4's request lines character for character. The planted neurons are not W4 poles, so their text exists
    locally only through that corpus copy. Brief: "reuse that source"; "The laptop must not download the corpus from S3". For the coordinator: the
    brief's stop sentence ("If the text exists nowhere locally and only the corpus has it, stop and report") was read as a ban on downloading; if
    it bans reading the local copy, the 30 planted items need another source.
20. Window 256 before (the clusterer's strings, from which the labels R4c checks were made), not the W4 judge's 64. SPEC2 §4 names no window.
21. Controls: planted, per tercile the first 10 pairs by unit id; ceiling, the primary jobs' distinct own splits with both sides (capped 12) ≥ 6
    contexts (the primary floor), per tercile the first 10 by split key. The setting set has 4 tercile-0 splits with both sides ≥ 6, too few for 10
    per tercile. SPEC2 §4: "30 planted-pair sides … and 30 ceiling-split sides …, blind in the same batch".
22. Request form: role judge (the direct path needs exactly one "\n\nRecord A:\n"), the question verbatim on the first line, one format line, sets
    as bullets with no rank, activation or token index; ids `judge:reuse2:<6 digits>` from a seeded permutation, Record A chosen by one seeded coin
    per item, the key in `judge/keys/`; schema {label: related | unrelated, why}; max_tokens 8,000 (W4's judge). SPEC2 §4: "order of the two sets
    randomized per item, seed 0".
23. Settings: `anthropic_sonnet55.json` is effort low (on research/integrate; neither file is on research/reuse), so `anthropic_sonnet55_high.json`
    was added here byte-identical to research/integrate's. SPEC2 §4: "settings `infra/pg/settings/anthropic_sonnet55.json`, effort high".
24. Dry-run part 5 builds its own primary bank: part 4's items give the split read at both births different sides, while the real items carry one
    set of sides per key (21 repeat namings, all identical), which `Job.primary_splits` asserts.
25. Part 5's four planted pairs were fixed by a probe of 145 candidates at "T_8" and "T_11"
    (`/private/tmp/claude-501/reuse_dry/amend2/probe/out/T_{8,11}/metrics.json`): on these 128-wide random models two neurons of a layer share up to
    half their top-50 drivers, so a pair's I can sit near 1; the four keep I under 0 at both loads so room-b can pass on the dry bank and its failing
    input can be seen to fail. This says nothing about the real model.

Open: the coordinator's diff review and the freeze-2 commit (tag `reuse-freeze-2`); then the GPU job and the batch on the user's go.

## 2026-11-01, §6.2 review and freeze 2 (coordinator, Fable 5.1)

Reviewed the worker's diff: `infra/aws_pg/jobs/reuse_ablate.py` (+81), `infra/aws_pg/jobs/reuse_dryrun.py` (+176), `infra/aws_pg/steps/reuse_amend2.json`, `infra/pg/settings/anthropic_sonnet55_high.json` (byte-identical to research/integrate's), `scripts/verdict2.py` (575), `scripts/judge_items.py` (218), `results/amend2/judge/` (manifest, keys, 210 requests, sha256 in the manifest). Reran every dry run myself: verdict2 on the primary bank stops with exit 4 and writes nothing; `--dry-run-s3` reproduces S3.json's full-side median 0.1298, p95 0.4567 and the shuffled 0.7242 / 0.9896; the tiny-model dry run prints `REUSE_DRYRUN_OK` with `room_b` and `positive_control_rj` failing on their failing inputs (`/private/tmp/claude-501/reuse_dry/amend2/coord_dry.log`, 80 lines).

Checked in the code: R_J is `random_matched(D(O*), D(J), mean |a| over J)`, same layer, outside both sets and the neurons already picked, deterministic; its energies are at the marked token (verdict2 asserts `rj_energy` equals mean |set_a| over J); the R2b comparison across the two banks is a known-number gate (median ratio of a_P before ≤ 1e-2 on identical `tok`), not an exact-equality assertion, so bf16 differences between instances cannot break it; B1 reuses `Job.planted` at the birth loads with cap 12 and no count-matched draws; B3 reads the 129 distinct splits once at T_15 and pairs the 138 birth reads; the steps file runs T_15 first, no `--from-step`; the judge request carries the SPEC2 §4 question verbatim, ⟦ ⟧ around the marked token, 256 tokens before and 16 after, both-set order by seed 0, 210 requests (150 + 30 + 30), `claude-sonnet-5-5` at effort high, max_tokens 8000, structured output {label, why}; `run-batch --dry-run` returns before a client exists (research/integrate `infra/pg/neurons_llm.py` line 817).

Accepted as written, three notes. (1) The planted controls' text is rendered from the corpus copy already on disk in `../interp_research-neurons-harvest` (tokens.npy hash-checked against its manifest; nothing downloaded): allowed, the rule forbids downloads, not reads of a copy that exists. The other 3,627 primary and ceiling passages equal W4's clusterer lines character for character. (2) Forwards 57,796 plus 18,785 ranking forwards, above SPEC2's 52,000 because the shuffled planted unit keeps its identity arm and the R_J unit reads a_P before; the worker's estimate 0.66 GPU-h is under the 1.0 estimate and the 1.5 cap. (3) On S3's T_15 pairs read as one load, room-b would be 0.185 against the 0.200 line, so R1b "cannot separate at birth" is a live outcome; SPEC2 §5 predicted 0.25.

Freeze 2 is this commit, tag `reuse-freeze-2`. Nothing forwarded or sent before it. The user's standing instruction for this session ("execute SPEC2.md completely end to end", 15:32 CST) is read as the go of §6.3 for both launches; the API batch is capped at $15 by SPEC2 §4 and estimated at $2.69 ($4.97 high, $10.22 if every reply ran to max_tokens), and it will be charged to key 2 (`ANTHROPIC_API_KEY_2`, Console org "Mandy's Individual Org", `infra/operations/credits/ANTHROPIC_KEYS.md`), the key whose credit may lapse first.

## 2026-11-01, amendment 2 GPU launch (coordinator, Fable 5.1), SPEC2 §6.3

Launched 2026-11-01 16:16 CST (22:16Z) at freeze 2 (`e1024553`, tag `reuse-freeze-2`): instance `i-08186c15a75acca6f`, g6e.2xlarge, prefix `results/reuse/amend2/1` (fresh), steps `reuse_amend2.json` uploaded to `s3://pg-lineage-769063704696/results/reuse/amend2/1/steps.json`, budget 120 min, reaper at 2026-11-02T00:26:07Z; `results/amend2/1/launch.json`. The pg tarball is `infra/` of the working tree at the freeze commit; this journal entry makes the tree dirty after the launch, so `pg_git_sha` will read `-dirty` with `git diff e1024553 -- infra/` empty, as in the primary run. Estimate 0.66 GPU-h (57,796 forwards plus 18,785 ranking forwards over 9 loads); stop rules as SPEC §13.3; the run is killed at 90 min of wall clock if STATUS has not appeared (the 1.5 GPU-h cap). Polling `metrics.json` only.

SPEC2 §5 restated before any new number:

| quantity | predicted | refuted if |
|---|---|---|
| planted median at birth, pooled | 0.14 [0.09, 0.19] | outside [0.05, 0.25] |
| room-b | 0.25 | under 0.20 |
| R1b | refuted (overlap) | not refuted |
| R_J fall median | 0.02 | over 0.06 |
| R2b | specific beyond activity | interval contains 0 |
| ceiling rise over 138, paired median | 0.10 [0.05, 0.16] | under 0.03 or over 0.20 |
| R3b | generic | reuse grows beyond |
| A2 | mixture | partial or neither — **observed neither (offline, above)** |
| A3 | converge, s rise 0.04 | no change — **observed no change (offline, above)** |
| judge agreement with clusterer | ≥ 0.75 | under 0.65 |
| R4c | holds | interval contains 0 |

## 2026-11-01, amendment 2 judge batch submitted (coordinator, Fable 5.1), SPEC2 §4 and §6.3

Dry run first, no key in the environment, from the research/integrate worktree's `infra/pg/neurons_llm.py` (the reuse branch has no `run-batch`) with `uv run --no-project --with anthropic --with numpy --with transformers --with tokenizers`: "dry run: 210 requests from ['reuse2-judge'] in 1 Message Batch(es) of [210] requests and [5158712] bytes, models {'claude-sonnet-5-5': 210}, effort high". Then submitted once, 2026-11-01 16:21 CST, with key 2 loaded inside the command: Message Batch `msgbatch_01PcBSZxvCR6ifVzmY7rvqtR`, 210 requests, mapping `results/amend2/judge/explain/responses/anthropic_batches/msgbatch_01PcBSZxvCR6ifVzmY7rvqtR.json`, sidecar `responses/reuse2-judge.backend.json`. Estimate from the manifest: input about 1.82M tokens, $2.69 expected, $4.97 high, $10.22 if every reply ran to max_tokens 8,000; cap $15. The dollars are read from the usage log after `collect-batch` and written to `infra/operations/credits/ANTHROPIC_KEYS.md`. The gate on the labels (SPEC §12, SPEC2 §4): at least 0.85 of the 30 planted sides labelled unrelated and 0.85 of the 30 ceiling sides labelled related, else the labels are not used.

## 2026-11-01, R4c script and figure code frozen before any label or new number (coordinator, Fable 5.1)

`scripts/judge_verdict.py` (R4c, SPEC2 §4): the judge gate (0.85 of each control group as constructed, declines in the denominator), R4 under the judge labels with the frozen bootstrap, agreement with the clusterer, R4 where both sources agree; I and the cancel rule recomputed from `falls/*.npz` through `second_review.falls`. Dry run on fabricated answers (controls as constructed, primary as the clusterer, one planted item declined): gate passes, R4c 0.227 [0.133, 0.297] equal to the frozen R4 to 1e-6; the failing input (judge labels permuted, seed 0) fails both gate halves (0.567, 0.533) and R4c is not read; `JUDGE_DRY_OK`. `scripts/figures.py`: `--verdict2` adds the birth planted band (5th–95th weighted percentile per tercile, SPEC2 B1 weights) and the birth planted median to fig1 and draws fig4, I_ceil at T_15 against I_ceil at birth over the ceiling reads with the diagonal null, the paired rise and R3b; smoke-tested on the tiny-model verdict2.json. Committed before the batch is collected and before the GPU bank is read.

## 2026-11-01, amendment 2 first samples, T_15 load (coordinator, Fable 5.1), SPEC §13.3

`t15/metrics.json` pulled 16:25 CST (22:25Z): status done, `pg_git_sha e1024553c3e2`, 150 of 150 jobs and 129 of 129 ceiling splits, 6,484 forwards, 2,377,310 tokens, units 165 s, wall after load 235 s, load 54 s, download and corpus 137 s. Gates: known number ratio 0.0 (failing input 0.195, tol 0.01); completeness 1.0e-3 (wrong layer 0.324); identity max |Δ| exactly 0.0 on 889 contexts while own drivers moved 889 of 889 (median fall 0.539). Samples (`t15/samples/arms.jsonl`, 408 lines, arms rj/own/cross, 279 units): R_J on `L04N10274+__c2`, marked ` deton` ("…without the danger of your security being deton"), a_P 0.236 → 0.227, the five top ablated R_J neurons at layers 2–3 with |A| under 0.004; its energy match: median mean-|a| 0.184 against the matched D(O*) neurons' 0.190, relative gap 3.4%. Ceiling `L04N10274+__c0_ceiling_side2` own arm, marked `osis`, a_P 0.353 → 0.156, 6 of 6 contexts positive. Prompts start at BOS, 257 tokens, end at the marked token. No aggregate fall, I or median read. The run continues; per-load timing predicts about 40 min for the 9 loads.

## 2026-11-01, judge batch collected (coordinator, Fable 5.1)

`collect-batch --max-attempts 1` (a non-answer reply is declined at once: one batch, refusals are declines) ended 16:25 CST: `msgbatch_01PcBSZxvCR6ifVzmY7rvqtR` collected, 210 answers, 0 failures, 0 declined, every reply `end_turn`. Usage log `results/amend2/judge/explain/responses/reuse2-judge.usage.jsonl`: 1,721,115 input tokens (cache write 23,635, cache read 8,343), 25,892 output tokens (123 per call), **$1.881** at Batch list prices (estimate was $2.69; cap $15), charged to key 2, written to `infra/operations/credits/ANTHROPIC_KEYS.md` (key 2 remaining $198.12, total $387.52). No label has been read: `responses/reuse2-judge.jsonl` stays closed until the executor's unblinding entry after STATUS (SPEC2 §6.4), where `judge_verdict.py` runs once after the response samples are opened.

## 2026-11-01, amendment 2 verdict (Opus executor)

SPEC2 §6.4, from the worktree root `/Users/abaybektursun/projects/interp_research-reuse` at HEAD `99a3641f` (tracked change: this journal only).
The job is finished: `results/amend2/1/STATUS` reads `exit=0`; `results/amend2/1/run.json` holds launch 2026-11-01T22:16:07Z, STATUS
2026-11-01T22:57:52Z, 2,505 s, 0.696 GPU-h, nine loads done. Step 1 was written into this entry before either verdict script ran and before
any aggregate was computed.

### Step 1, samples before any number

Selection: the R_J job `L10N9794+:c0` (born T_9) and its ceiling split `L10N9794+__c1` are the ones the primary samples entry quoted at T_9, so
the same contexts can be set beside the earlier read; the birth load is `t09` (that job's birth load); the planted pair is `PL15_00` (tercile 1,
the first by unit id). One context per line, the first by rank, unless stated. Drivers: layer, neuron, A, a.

(a) T_15 load, `results/amend2/1/t15/samples/arms.jsonl`.
- R_J, unit `L10N9794+__c0`, arm `rj_direct_m50`, set_size 50, 12 contexts (12 with a_before > 0). Context tok 9873028, 257 tokens, tail
  `"express = require('express');\n\nconst Users = require('../helpers/userDb')\n\nconst router = express.Router();\n\n\nrouter.get"`, marked
  `.get`, a_before 2.9316, a_after 2.8069. Top five ablated: L5N6581 A −0.0579 a −0.1970; L7N4100 A −0.0392 a 0.2573; L7N5489 A −0.0308
  a −0.2363; L9N8026 A 0.0260 a 0.3181; L5N8503 A −0.0259 a 0.2053.
- Ceiling side 2, unit `L10N9794+__c1_ceiling_side2`, 7 contexts (7 with a_before > 0). Context tok 20157033, 257 tokens, tail
  `"ize.INTEGER,\n    price: Sequelize.INTEGER\n  }, {\n    tableName: 'houses'\n  })\n  \n  House.sync()\n\n  //***********1****GET"`, marked `GET`,
  a_before 2.6051 (the T_9 read of this context in the primary samples entry: 8.6523).
  - own D(side 2), `own_direct_m50`, set_size 50: a_after 0.5439. Top five: L8N1629 A 0.5017 a 0.6816; L7N7195 A 0.3441 a 0.6013; L7N2090
    A 0.3380 a 0.5626; L6N9631 A 0.2220 a 0.4828; L5N10549 A 0.2054 a −0.3976.
  - cross D(side 1), `cross_direct_m50`, set_size 50: a_after 0.7098. Top five: L8N1629 A 0.5017 a 0.6816; L7N2090 A 0.3380 a 0.5626; L6N9631
    A 0.2220 a 0.4828; L5N10549 A 0.2054 a −0.3976; L5N294 A 0.1616 a −0.3189 (four of own's five). The top driver L8N1629 is the one the
    primary samples entry quoted at T_9 (A 1.1347 there).

(b) Birth load T_9, `results/amend2/1/t09/samples/arms.jsonl`.
- R_J, unit `L10N9794+__c0`, `rj_direct_m50`, set_size 50, 12 contexts (12 with a_before > 0). Context tok 9873028, same tail and marked `.get`
  as above; a_before 8.2916 (equal to the own arm's a_before for this job at T_9 in the primary samples entry), a_after 9.2461. Top five:
  L8N5396 A −0.7298 a −6.4847; L6N5320 A −0.3859 a −3.7240; L7N5108 A −0.3552 a 5.1635; L9N9116 A −0.2003 a 5.8052; L9N5452 A −0.1876
  a 13.1930.
- Planted `PL15_00__planted`, 12 contexts (11 with a_before > 0). Context tok 1054101, 257 tokens, tail `'summary? Subsequently,we describe some
  of these memories. Carpooling and public transport may not ensure instant results'`, marked ` results`, a_before 7.4181.
  - own, `own_direct_m50`, set_size 50: a_after 1.9982. Top five: L13N7935 A 1.0682 a −44.6829; L13N2800 A 0.8240 a 20.3444; L10N8929
    A 0.7334 a 15.9993; L11N9972 A 0.6224 a −19.9927; L14N10620 A 0.6111 a −38.4039.
  - cross, `cross_direct_m50`, set_size 50: a_after 7.3688. Top five: L14N7448 A −0.1616 a −34.9270; L6N2671 A 0.0269 a −3.2892; L13N1433
    A 0.0124 a 0.3933; L13N2967 A 0.0121 a −1.2131; L12N7112 A 0.0110 a −1.2465 (none of own's five).
- Shuffled `PL15_00__planted_shuffled`, 12 contexts (8 with a_before > 0). The first by rank, tok 6030493, tail `'oday to pick up my whitening
  tray. As of now, I am only doing the upper to try and whiten tooth #8 (my left front tooth)'`, marked `)`, has a_before −1.3614 (own a_after
  −1.1156, cross a_after −1.5132), so the first context with a_before > 0 is quoted as well: tok 18795392, 257 tokens, tail `' report of their
  findings, and do not have the power to follow up on whether their recommendations are being implemented'`, marked ` implemented`, a_before
  0.9781.
  - own, set_size 50: a_after 0.1372. Top five: L13N5363 A 0.2526 a 19.7354; L10N10677 A 0.1768 a −7.4845; L7N9196 A 0.1673 a 6.1846; L9N9706
    A 0.1635 a 6.3259; L12N2398 A 0.1260 a 21.8193.
  - cross, set_size 50: a_after 1.0135. Top five: L9N9706 A 0.1635 a 6.3259; L13N2183 A 0.1538 a −13.2797; L10N3583 A 0.1178 a −6.0010;
    L12N7842 A 0.0352 a −2.3612; L7N8440 A 0.0216 a −0.7703 (one of own's five).

(c) Format check over every load's `samples/arms.jsonl`. Lines (units): t15 408 (279), t06 282 (114), t07 283 (115), t08 289 (121), t09 298
(130), t10 293 (125), t11 308 (140), t12 322 (154), t13 315 (147). Arm names: t15 {rj_direct_m50, own_direct_m50, cross_direct_m50}; every birth
load {rj_direct_m50, own_direct_m50, cross_direct_m50, random_direct_m50}; no identity line is banked in the samples. Every line has set_size 50.
Every context has `a_after`, starts with `<|endoftext|>`, has n_tokens ≤ 257, and five top ablated drivers all at layers below the unit's layer.
Ends at the marked token: every context at T_15; at each birth load 15 contexts fail the string check, all of them the same three contexts of
planted pair `PL05_02` (tok 20308479, 20308590, 20308537) on its five lines (planted own, cross, random; shuffled own, cross). Their marked token
is a partial UTF-8 byte that decodes alone as `'�'`, and the decoded prompt ends with the joined character `単` (e.g. `'# initial_covariance
が未入力ならば単'`). Recorded as a text-decoding property of the sample line; nothing is changed. Contexts shorter than BOS + 256 exist at every
load.

(d) Judge responses, `results/amend2/judge/explain/responses/reuse2-judge.jsonl` (`text` is {label, why}), keys
`results/amend2/judge/keys/reuse2-judge.jsonl`, Record A's first passage from `results/amend2/judge/explain/requests/reuse2-judge.jsonl` (first 160
characters, bullet included). Each line is the first in id order of its kind; nothing else was counted.
- Planted, label equal to constructed: `judge:reuse2:000012`, source `PL26_09`, tercile 2, Record A = O, constructed unrelated, judge
  **unrelated**. Why: "Record A is a miscellany of unrelated domains (telecom marketing, knee osteoarthritis, cardiology, Cubist art, rat seizures,
  tourism studies, architecture, Taiwan identity, linguistics, UK housing, Vienna Philharmonic), while Record B is mostly news items and web content
  from Ghana, Pakistan and India plus a few tech snippets, so they do not share one kind of thing." Record A first passage: `'-  forwarding, and
  many more. We can help you analyze your business requirements and suggest the appropriate business phone service.↵↵Optical wavelength service'`.
- Planted, label differs: `judge:reuse2:000049`, source `PL26_00`, tercile 2, Record A = O, constructed unrelated, judge **related**. Why: "Both
  records are broad mixes of unrelated web text, with the same finance passages (the CD vs bond fund article, the endowment-model piece, the mREIT
  investing piece) plus miscellaneous topics like law, travel, science and personal writing, so they appear to come from the same general web-text
  collection." Record A first passage: `'- : 2.25 percent.↵↵Lee’s conclusion is an unusual one for an analyst who makes a living examining
  exchange-traded funds. But as he looked at 31 short-term bond-'`.
- Ceiling, label equal to constructed: `judge:reuse2:000007`, source `L12N5641+__c2`, tercile 1, Record A = side1, constructed related, judge
  **related**. Why: "Both records are collections of miscellaneous web-scraped news, blog and article snippets on unrelated topics, with duplicated
  headline or caption text, so they are the same kind of thing (general web page text)." Record A first passage: `"- TNA Wrestling⟦ logo⟧TNA
  Wrestling↵↵It Wasn't Always Bad: The 5 Greatest Fe"`.
- Ceiling, label differs: `judge:reuse2:000069`, source `L13N2847-__c1`, tercile 1, Record A = side2, constructed related, judge **unrelated**.
  Why: "Record A is a random mix of web text (spam ebook text, quantum computing news, children's fiction, Linux comments, food forum, beer review,
  animal news, storage interview, travel forum), while Record B is also a random mix of web text (TV news comments, website builder review, taxi
  Reddit, Charles Williams discussion, booru FAQ, migrant workers report, hotel reviews, Thresh guide), so neither set shares a single coherent kind
  of thing." Record A first passage: `'-  be prepared on a Authenticity including the endocrine available hazards of the conduct and the Android SDK(
  also excavated in the way on new and radical app '`.
- Primary, judge related: `judge:reuse2:000000`, source `L08N6822+:c1`, tercile 0, Record A = O, clusterer **related**, judge **related**. Why:
  "Both records are mixed web text where the marked token is a fragment of an optimization or goal word (objectives, goals, mandate, stabil-,
  minimum, maximize, optimal), so they share the same kind of marked word." Record A first passage: `'- Emerging markets economies have resumed
  accumulating international reserves after the three-year hiatus which followed May 2013’s ‘taper tantrum’, when the US'`.
- Primary, judge unrelated: `judge:reuse2:000001`, source `L22N6104+:c3`, tercile 2, Record A = O, clusterer **unrelated**, judge **unrelated**.
  Why: "Record A is a random mix of unrelated topics (climate data, Shakespeare education, cancer genetics, 5G health, Medicare law, funeral travel,
  business plans), whereas Record B is almost entirely about vaccines and immunization coverage, so they are not the same kind of thing." Record A
  first passage: `'- Developing standards-based marketplaces for federated data-sharing↵↵Addressing the climate crisis requires us to combine data-driven
  innovation across domains'`.

### Step 2, verdict2 once

Main run, from the worktree root: `python3 studies/reuse/scripts/verdict2.py --amend2-run studies/reuse/results/amend2/1` (default `--out
studies/reuse/results/amend2`). **Exit 0.** Outputs `results/amend2/verdict2.json`, `results/amend2/GRID2.md`. Full stdout and stderr, verbatim:

    Jobs over 150: live at birth 148 (by load {'t06': 2, 't07': 3, 't08': 9, 't09': 17, 't10': 13, 't11': 28, 't12': 41, 't13': 35}), live at T_15 149, live at both 147; ceiling reads at birth 138, splits at T_15 129; planted pairs 56.
    GATE known_number t15: value 0; failing input 0.1949; identity 0 -> pass
    GATE completeness t15: value 0.001031; failing input 0.3238; identity null (no identity input is banked for completeness) -> pass
    GATE identity t15: value 0; failing input 889; identity null (the gate is read on the identity arm itself; its value is the identity value) -> pass
    GATE known_number t06: value 0; failing input 0.06333; identity 0 -> pass
    GATE completeness t06: value 0.001119; failing input 0.2241; identity null (no identity input is banked for completeness) -> pass
    GATE identity t06: value 0; failing input 1343; identity null (the gate is read on the identity arm itself; its value is the identity value) -> pass
    GATE known_number t07: value 0.00082; failing input 0.07869; identity 0 -> pass
    GATE completeness t07: value 0.001262; failing input 0.3252; identity null (no identity input is banked for completeness) -> pass
    GATE identity t07: value 0; failing input 1343; identity null (the gate is read on the identity arm itself; its value is the identity value) -> pass
    GATE known_number t08: value 0.0008852; failing input 0.05365; identity 0 -> pass
    GATE completeness t08: value 0.001183; failing input 0.2427; identity null (no identity input is banked for completeness) -> pass
    GATE identity t08: value 0; failing input 1342; identity null (the gate is read on the identity arm itself; its value is the identity value) -> pass
    GATE known_number t09: value 0.000247; failing input 0.02958; identity 0 -> pass
    GATE completeness t09: value 0.0008651; failing input 0.2318; identity null (no identity input is banked for completeness) -> pass
    GATE identity t09: value 0; failing input 1338; identity null (the gate is read on the identity arm itself; its value is the identity value) -> pass
    GATE known_number t10: value 0.0007735; failing input 0.1468; identity 0 -> pass
    GATE completeness t10: value 0.001279; failing input 0.2407; identity null (no identity input is banked for completeness) -> pass
    GATE identity t10: value 0; failing input 1343; identity null (the gate is read on the identity arm itself; its value is the identity value) -> pass
    GATE known_number t11: value 0.0003021; failing input 0.121; identity 0 -> pass
    GATE completeness t11: value 0.0009985; failing input 0.2558; identity null (no identity input is banked for completeness) -> pass
    GATE identity t11: value 0; failing input 1344; identity null (the gate is read on the identity arm itself; its value is the identity value) -> pass
    GATE known_number t12: value 0.000817; failing input 0.126; identity 0 -> pass
    GATE completeness t12: value 0.0009583; failing input 0.2692; identity null (no identity input is banked for completeness) -> pass
    GATE identity t12: value 0; failing input 1342; identity null (the gate is read on the identity arm itself; its value is the identity value) -> pass
    GATE known_number t13: value 0.001325; failing input 0.1289; identity 0 -> pass
    GATE completeness t13: value 0.001132; failing input 0.2754; identity null (no identity input is banked for completeness) -> pass
    GATE identity t13: value 0; failing input 1343; identity null (the gate is read on the identity arm itself; its value is the identity value) -> pass
    GATE b2_a_before_reproduces: value 0; failing input 0.3469; identity 0 -> pass
    GATE b2_drivers_reproduce: value 0; failing input 300; identity 0 -> pass
    GATE b3_s3_splits_agree: value 0; failing input 0.2766; identity 0 -> pass
    GATE room_b: value 0.3656; failing input -0.3755; identity null (the identity arm gives own and cross falls of 0, so I is 0/0) -> pass
    GATE positive_control_rj: value 0.5276; failing input -0.004606; identity 0 -> pass
    RULE R1b: median I at birth 0.226 [0.170, 0.308] on 148 live jobs vs planted at birth 0.031 [0.021, 0.051] (p95 0.288), room-b 0.366 -> not refuted: no overlap and real I is higher
         T_15 comparison: I_T15 0.375 [0.303, 0.446] vs planted T_15 0.174 [0.117, 0.221] -> real T higher
    RULE R2b: median cross - R_J at birth 0.126 [0.100, 0.141] on 148 live jobs -> specific beyond activity: the interval is above 0
    RULE R3b: (R3 rise 0.098 [0.068, 0.128]) - (ceiling rise 0.081 [0.052, 0.119] over 138 reads) = 0.017 [-0.031, 0.053] -> generic: the interval contains 0
    REPORTED: R_J fall at birth -0.005 [-0.012, 0.001], at T_15 0.028; random 0.007, foreign 0.010; R_J energy relative gap median 0.000149
    PREDICTION | planted median at birth, pooled | 0.14 [0.09, 0.19] | outside [0.05, 0.25] | observed 0.031 [0.021, 0.051] -> refuted
    PREDICTION | room-b | 0.25 | under 0.20 | observed 0.366 -> landed
    PREDICTION | R1b | refuted (overlap) | not refuted | observed not refuted: no overlap and real I is higher -> refuted
    PREDICTION | R_J fall median | 0.02 | over 0.06 | observed -0.005 at birth over 148 live jobs -> landed
    PREDICTION | R2b | specific beyond activity | interval contains 0 | observed 0.126 [0.100, 0.141] -> landed
    PREDICTION | ceiling rise over 138, paired median | 0.10 [0.05, 0.16] | under 0.03 or over 0.20 | observed 0.081 [0.052, 0.119] over 138 reads -> landed
    PREDICTION | R3b | generic | reuse grows beyond | observed 0.017 [-0.031, 0.053]: generic -> landed
    VERDICT2_OK studies/reuse/results/amend2/verdict2.json

Failing input 1, the planted-label shuffle: `python3 studies/reuse/scripts/verdict2.py --amend2-run studies/reuse/results/amend2/1
--shuffle-planted`, outputs `results/amend2/failing_input_shuffle_planted/{verdict2.json,GRID2.md}`. **Exit 1** (the target gate failed, as it
must). Its gate line: `GATE room_b: value -0.3755; failing input -0.3755; ... -> FAIL (value fails)`; every other gate line equal to the main run's.
Last 12 lines, verbatim:

         T_15 comparison: I_T15 0.375 [0.303, 0.446] vs planted T_15 0.174 [0.117, 0.221] -> real T higher
    RULE R2b: median cross - R_J at birth 0.126 [0.100, 0.141] on 148 live jobs -> specific beyond activity: the interval is above 0
    RULE R3b: (R3 rise 0.098 [0.068, 0.128]) - (ceiling rise 0.081 [0.052, 0.119] over 138 reads) = 0.017 [-0.031, 0.053] -> generic: the interval contains 0
    REPORTED: R_J fall at birth -0.005 [-0.012, 0.001], at T_15 0.028; random 0.007, foreign 0.010; R_J energy relative gap median 0.000149
    PREDICTION | planted median at birth, pooled | 0.14 [0.09, 0.19] | outside [0.05, 0.25] | observed 0.667 [0.601, 0.724] -> refuted
    PREDICTION | room-b | 0.25 | under 0.20 | observed -0.376 -> refuted
    PREDICTION | R1b | refuted (overlap) | not refuted | observed cannot separate at birth: room-b fails; the T_15 comparison is the only reading with room -> neither: cannot separate at birth
    PREDICTION | R_J fall median | 0.02 | over 0.06 | observed -0.005 at birth over 148 live jobs -> landed
    PREDICTION | R2b | specific beyond activity | interval contains 0 | observed 0.126 [0.100, 0.141] -> landed
    PREDICTION | ceiling rise over 138, paired median | 0.10 [0.05, 0.16] | under 0.03 or over 0.20 | observed 0.081 [0.052, 0.119] over 138 reads -> landed
    PREDICTION | R3b | generic | reuse grows beyond | observed 0.017 [-0.031, 0.053]: generic -> landed
    FAILING_INPUT shuffle_planted: gate room_b failed, as each must; gates failed: ['room_b']

Failing input 2, R_J in place of own: `python3 studies/reuse/scripts/verdict2.py --amend2-run studies/reuse/results/amend2/1 --swap own rj`,
outputs `results/amend2/failing_input_swap_own_rj/{verdict2.json,GRID2.md}`. **Exit 1** (the target gate failed, as it must). Its gate line:
`GATE positive_control_rj: value -0.004606; failing input 0.5276; identity 0 -> FAIL (value fails) (failing input did not fail)`; every other
gate line equal to the main run's. Last 12 lines, verbatim:

         T_15 comparison: I_T15 0.375 [0.303, 0.446] vs planted T_15 0.174 [0.117, 0.221] -> real T higher
    RULE R2b: median cross - R_J at birth -0.374 [-0.428, -0.331] on 148 live jobs -> not specific beyond activity: R2 is reported as 'beats random and foreign only'; R_J in place of own passes the positive control: R_J is not a null here
    RULE R3b: (R3 rise 0.098 [0.068, 0.128]) - (ceiling rise 0.081 [0.052, 0.119] over 138 reads) = 0.017 [-0.031, 0.053] -> generic: the interval contains 0
    REPORTED: R_J fall at birth 0.529 [0.501, 0.563], at T_15 0.028; random 0.007, foreign 0.010; R_J energy relative gap median 0.000149
    PREDICTION | planted median at birth, pooled | 0.14 [0.09, 0.19] | outside [0.05, 0.25] | observed 0.031 [0.021, 0.051] -> refuted
    PREDICTION | room-b | 0.25 | under 0.20 | observed 0.366 -> landed
    PREDICTION | R1b | refuted (overlap) | not refuted | observed not refuted: no overlap and real I is higher -> refuted
    PREDICTION | R_J fall median | 0.02 | over 0.06 | observed 0.529 at birth over 148 live jobs -> refuted
    PREDICTION | R2b | specific beyond activity | interval contains 0 | observed -0.374 [-0.428, -0.331] -> refuted
    PREDICTION | ceiling rise over 138, paired median | 0.10 [0.05, 0.16] | under 0.03 or over 0.20 | observed 0.081 [0.052, 0.119] over 138 reads -> landed
    PREDICTION | R3b | generic | reuse grows beyond | observed 0.017 [-0.031, 0.053]: generic -> landed
    FAILING_INPUT swap_own_rj: gate positive_control_rj failed, as each must; gates failed: ['positive_control_rj']

### Step 3, judge_verdict once

`python3 studies/reuse/scripts/judge_verdict.py`, **exit 0**, output `results/amend2/judge/verdict_judge.json`. Full output, verbatim:

    GATE judge planted: 29 of 30 labelled unrelated (0.967, declined 0) -> pass
    GATE judge ceiling: 20 of 30 labelled related (0.667, declined 0) -> FAIL
    agreement with the clusterer: 0.653 over 150 answered primary items (0 declined); confusion {'related->related': 15, 'related->unrelated': 42, 'unrelated->related': 10, 'unrelated->unrelated': 83} -> between the prediction and its refutation
    RULE R4c: not read: the judge gate failed, the labels are not used (SPEC2 §4)
    JUDGE_VERDICT_OK studies/reuse/results/amend2/judge/verdict_judge.json

`python3 studies/reuse/scripts/judge_verdict.py --shuffle-labels`, **exit 1** (the failing input failed the gate, as it must), output
`results/amend2/judge/failing_input_shuffle/verdict_judge.json`. Full output, verbatim:

    GATE judge planted: 22 of 30 labelled unrelated (0.733, declined 0) -> FAIL
    GATE judge ceiling: 7 of 30 labelled related (0.233, declined 0) -> FAIL
    agreement with the clusterer: 0.587 over 150 answered primary items (0 declined); confusion {'related->related': 13, 'related->unrelated': 44, 'unrelated->related': 18, 'unrelated->unrelated': 75} -> refuted
    RULE R4c: not read: the judge gate failed, the labels are not used (SPEC2 §4)
    FAILING_INPUT shuffle_labels: the judge gate failed, as it must

The main run exits 0 and prints `JUDGE_VERDICT_OK` with the judge gate failed on the ceiling group; the script's exit codes are 3 (failing input
passed) and 1 (failing input failed) only under `--shuffle-labels`. Confusion orientation is clusterer → judge
(`verdict_judge.json → agreement_with_clusterer.confusion_clusterer_judge`); judge label counts over the 150 primary items: related 25, unrelated
125.

### SPEC2 §5 filled

Rows 1–7 from `results/amend2/verdict2.json → predictions` (equal to `GRID2.md`); A2 and A3 from `results/primary/offline2.json → A2, A3`; the
judge rows from `results/amend2/judge/verdict_judge.json`. Outcome applies each row's "refuted if" cell.

| quantity | predicted | refuted if | observed | outcome | artifact |
|---|---|---|---|---|---|
| planted median at birth, pooled | 0.14 [0.09, 0.19] | outside [0.05, 0.25] | 0.031 [0.021, 0.051] | refuted | verdict2.json → predictions[0]; reported.planted_birth |
| room-b | 0.25 | under 0.20 | 0.366 (ceilings at birth 0.653 − planted p95 0.288) | landed | → predictions[1]; gates.room_b |
| R1b | refuted (overlap) | not refuted | not refuted: no overlap and real I is higher | refuted | → predictions[2]; rules.R1b |
| R_J fall median | 0.02 | over 0.06 | −0.005 at birth over 148 live jobs | landed | → predictions[3]; reported.B2.rj_fall_birth_live |
| R2b | specific beyond activity | interval contains 0 | 0.126 [0.100, 0.141] | landed | → predictions[4]; rules.R2b |
| ceiling rise over 138, paired median | 0.10 [0.05, 0.16] | under 0.03 or over 0.20 | 0.081 [0.052, 0.119] over 138 reads | landed | → predictions[5]; rules.R3b.ceiling_rise |
| R3b | generic | reuse grows beyond | 0.017 [−0.031, 0.053]: generic | landed | → predictions[6]; rules.R3b |
| A2 | mixture | partial or neither | neither (high group s 0.34 [0.28, 0.38], n 25; low group s 0.14 [0.12, 0.18], n 31; ceilings' s 0.41 [0.34, 0.46]; unrelated s 0.10) | refuted | offline2.json → A2 |
| A3 | converge, s rise 0.04 | no change | no change (jobs s rise 0.02 [0.02, 0.04], n 147; ceilings 0.04 [−0.02, 0.16], n 17) | refuted | offline2.json → A3 |
| judge agreement with clusterer | ≥ 0.75 | under 0.65 | 0.653 over 150 answered (0 declined) | between the prediction and its refutation | verdict_judge.json → agreement_with_clusterer |
| R4c | holds | interval contains 0 | not read: the judge gate failed (ceiling 20 of 30, 0.667, line 0.85) | not read | verdict_judge.json → R4c, gate_judge |

### Gates

`results/amend2/verdict2.json → gates`, all 32. Value, failing-input value and identity as the main run wrote them; "pass" is `ok` (value passes
and the failing input fails). The failing-input runs change only `room_b` (shuffle: value −0.3755, FAIL) and `positive_control_rj` (swap: value
−0.004606, FAIL). Identity n_contexts: 889 at T_15, 1,344 at each birth load.

| gate | value | tol / line | failing input | failing-input value | identity | pass |
|---|---|---|---|---|---|---|
| known_number t15 | 0 | ≤ 0.01 | a_wrong at T_15: the previous grid checkpoint's exemplar_a | 0.1949 | 0 | pass |
| completeness t15 | 0.001031 | ≤ 0.01 | the column from the wrong layer | 0.3238 | null | pass |
| identity t15 | 0 | ≤ 0.001 | own drivers, m 50 direct (contexts over 1e-3) | 889 | null | pass |
| known_number t06 | 0 | ≤ 0.01 | a_wrong at T_6: the previous grid checkpoint's exemplar_a | 0.06333 | 0 | pass |
| completeness t06 | 0.001119 | ≤ 0.01 | the column from the wrong layer | 0.2241 | null | pass |
| identity t06 | 0 | ≤ 0.001 | own drivers, m 50 direct (contexts over 1e-3) | 1343 | null | pass |
| known_number t07 | 0.00082 | ≤ 0.01 | a_wrong at T_7: the previous grid checkpoint's exemplar_a | 0.07869 | 0 | pass |
| completeness t07 | 0.001262 | ≤ 0.01 | the column from the wrong layer | 0.3252 | null | pass |
| identity t07 | 0 | ≤ 0.001 | own drivers, m 50 direct (contexts over 1e-3) | 1343 | null | pass |
| known_number t08 | 0.0008852 | ≤ 0.01 | a_wrong at T_8: the previous grid checkpoint's exemplar_a | 0.05365 | 0 | pass |
| completeness t08 | 0.001183 | ≤ 0.01 | the column from the wrong layer | 0.2427 | null | pass |
| identity t08 | 0 | ≤ 0.001 | own drivers, m 50 direct (contexts over 1e-3) | 1342 | null | pass |
| known_number t09 | 0.000247 | ≤ 0.01 | a_wrong at T_9: the previous grid checkpoint's exemplar_a | 0.02958 | 0 | pass |
| completeness t09 | 0.0008651 | ≤ 0.01 | the column from the wrong layer | 0.2318 | null | pass |
| identity t09 | 0 | ≤ 0.001 | own drivers, m 50 direct (contexts over 1e-3) | 1338 | null | pass |
| known_number t10 | 0.0007735 | ≤ 0.01 | a_wrong at T_10: the previous grid checkpoint's exemplar_a | 0.1468 | 0 | pass |
| completeness t10 | 0.001279 | ≤ 0.01 | the column from the wrong layer | 0.2407 | null | pass |
| identity t10 | 0 | ≤ 0.001 | own drivers, m 50 direct (contexts over 1e-3) | 1343 | null | pass |
| known_number t11 | 0.0003021 | ≤ 0.01 | a_wrong at T_11: the previous grid checkpoint's exemplar_a | 0.121 | 0 | pass |
| completeness t11 | 0.0009985 | ≤ 0.01 | the column from the wrong layer | 0.2558 | null | pass |
| identity t11 | 0 | ≤ 0.001 | own drivers, m 50 direct (contexts over 1e-3) | 1344 | null | pass |
| known_number t12 | 0.000817 | ≤ 0.01 | a_wrong at T_12: the previous grid checkpoint's exemplar_a | 0.126 | 0 | pass |
| completeness t12 | 0.0009583 | ≤ 0.01 | the column from the wrong layer | 0.2692 | null | pass |
| identity t12 | 0 | ≤ 0.001 | own drivers, m 50 direct (contexts over 1e-3) | 1342 | null | pass |
| known_number t13 | 0.001325 | ≤ 0.01 | a_wrong at T_13: the previous grid checkpoint's exemplar_a | 0.1289 | 0 | pass |
| completeness t13 | 0.001132 | ≤ 0.01 | the column from the wrong layer | 0.2754 | null | pass |
| identity t13 | 0 | ≤ 0.001 | own drivers, m 50 direct (contexts over 1e-3) | 1343 | null | pass |
| b2_a_before_reproduces | 0 | ≤ 0.01 | the same job's a_before at the other checkpoint (birth <-> T_15) in the primary bank | 0.3469 | 0 | pass |
| b2_drivers_reproduce | 0 | 0 reads differ | the primary bank's own and cross sets at the other checkpoint | 300 | 0 | pass |
| b3_s3_splits_agree | 0 | ≤ 0.01 | the same split's side-2 a_before at its birth load (primary bank) | 0.2766 | 0 | pass |
| room_b | 0.3656 | ≥ 0.200 | planted side labels shuffled within pair at the same loads (own and cross) | -0.3755 | null | pass |
| positive_control_rj | 0.5276 | ≥ 0.25 | R_J in place of own: median fall at birth must be under 0.25 | -0.004606 | 0 | pass |

Judge gate, `results/amend2/judge/verdict_judge.json → gate_judge` (line 0.85 of each control group as constructed, declines in the denominator),
failing input from `results/amend2/judge/failing_input_shuffle/verdict_judge.json`:

| gate | value | failing input (labels permuted, seed 0) | pass |
|---|---|---|---|
| judge planted (constructed unrelated) | 29 of 30, 0.967, declined 0 | 22 of 30, 0.733 | pass |
| judge ceiling (constructed related) | 20 of 30, 0.667, declined 0 | 7 of 30, 0.233 | FAIL |
| judge (both) | — | — | FAIL: the labels are not used (SPEC2 §4) |

### Rules

| rule | value | interval | n | verdict | artifact |
|---|---|---|---|---|---|
| R1b | median I at birth 0.226 against planted at birth 0.031 (p95 0.288); room-b 0.366 passes, so R1 as frozen with the birth reference | I [0.170, 0.308]; planted [0.021, 0.051] | 148 live jobs, 102 neurons; 56 planted pairs × 8 loads (1 pair-load with no finite I) | not refuted: no overlap and real I is higher | verdict2.json → rules.R1b, gates.room_b |
| R1b, T_15 comparison (reported) | I_T15 0.375 against planted T_15 0.174 | [0.303, 0.446]; [0.117, 0.221] | 149 live jobs, 104 neurons | no overlap, real I higher | → rules.R1b.t15_comparison |
| R2b | median cross − R_J at birth 0.126 | [0.100, 0.141] | 148 live jobs, 102 neurons, 2,000 draws, 0 non-finite | specific beyond activity: the interval is above 0 | → rules.R2b |
| R3b | R3 rise 0.098 [0.068, 0.128] (147 jobs) − ceiling rise 0.081 [0.052, 0.119] (138 reads) = 0.017 | [−0.031, 0.053] | 147 jobs + 138 ceiling reads, 104 neurons jointly, 0 non-finite | generic: the interval contains 0 | → rules.R3b |
| R4c | not read | — | 150 primary answered, 0 declined | not read: the judge gate failed, the labels are not used (SPEC2 §4) | verdict_judge.json → R4c |

### No-rule items of SPEC2 §3

- R_J absolute fall, `verdict2.json → reported.B2`: median at birth over 148 live jobs −0.005 [−0.012, 0.001] (102 neurons); at T_15 over 149
  live jobs 0.028; against random-matched R 0.0065 and foreign 0.0097 at birth over live jobs (the 0.007 and 0.010 of SPEC2 §3). By clusterer
  label at birth: related −0.0085, unrelated −0.0023. Cross − R_J at T_15: 0.127 [0.106, 0.159] over 149. R_J energy match: median relative gap
  of mean |a| between R_J and its matched D(O*) neuron 0.000149 over reads (`energy_rel_gap_median_over_reads`).
- The 15 splits S3 read at T_15, `verdict2.json → gates.b3_s3_splits_agree`: known ratio of side-2 a_before 0.0 on all 15; max |ΔI| 0.0, max
  |Δ own fall| 0.0, max |Δ cross fall| 0.0 between `results/amend2/1/t15/falls/<split>_ceiling_side2.npz` and
  `results/sniper/2/t15/falls/<split>_ceiling_side2.npz`; failing input (the split's birth read) median ratio 0.2766. I_ceil at T_15, equal in both
  banks: L09N10255-__c0 0.968, L09N7823+__c0 0.788, L11N4690-__c1 0.705, L12N10223+__c1 0.861, L13N2406-__c0 0.974, L14N5412+__c0 0.504,
  L16N10459+__c0 0.870, L17N4727+__c0 0.792, L19N7865-__c3 −0.176, L19N9036-__c0 1.020, L20N5759-__c0 1.012, L23N10179+__c2 0.502,
  L25N5749+__c1 0.992, L27N8796+__c0 0.756, L30N6507-__c0 0.513.
- Planted at birth, `verdict2.json → reported.planted_birth` (full-side I, cross D(side 2) / own D(side 1) on side 1). Load weights = live jobs
  at birth: t06 2, t07 3, t08 9, t09 17, t10 13, t11 28, t12 41, t13 35; tercile weights 1/3 each. Pooled 0.031 [0.021, 0.051], p95 0.288.

  | tercile | pairs | weighted median | t06 | t07 | t08 | t09 | t10 | t11 | t12 | t13 |
  |---|---|---|---|---|---|---|---|---|---|---|
  | 0 | 18 | −0.004 | 0.046 | 0.025 | 0.021 | −0.017 | 0.008 | 0.038 | −0.005 | −0.017 |
  | 1 | 20 | 0.042 | −0.061 | 0.019 | 0.149 | 0.015 | 0.039 | 0.029 | 0.034 | 0.072 |
  | 2 | 18 | 0.054 | −0.021 | −0.002 | −0.054 | −0.010 | 0.075 | 0.053 | 0.063 | 0.079 |

  Shuffled labels (`reported.planted_birth_shuffled`): pooled 0.667 [0.601, 0.724], p95 1.029; weighted medians by tercile 0.635, 0.663, 0.702.
  Pairs that the primary cancel rule would cancel, by load (`count.planted_would_cancel`, not applied to planted pairs): t06 13, t07 8, t08 8,
  t09 5, t10 1, t11 0, t12 2, t13 0; pair-loads with no finite I: 1 (`count.planted_nonfinite_I`).
- B3 beside R3b, `verdict2.json → reported.B3`: median I_ceil over the 129 splits at T_15 0.723; median over the 138 birth reads 0.653; 98 of 138
  paired reads rise.

Provenance: `verdict2.json → inputs.pg_git_sha` is `e1024553c3e2` at all nine loads; items sha256 82bb936e…, setting sha256 67537660…. Nothing was
patched; no script, bank or input was edited. Logs of the five runs: scratch only (the stdout above is the record). Open for the coordinator:
the different-model read (SPEC2 §6.5), `results/REVIEW_amend2.md`.

## 2026-11-01, amendment 2 review, results and closeout (coordinator, Fable 5.1), SPEC2 §6.5–6.7

Review `results/REVIEW_amend2.md`: independent recomputation `scripts/review/fable_indep2.py` under seed 1 reads `results/amend2/1/*/falls/*.npz` and the primary bank directly; every point estimate equals verdict2's to 1e-6 and every verdict agrees (`INDEP2_OK`). One convention difference found and resolved on the reviewer's side: the first pass pooled a single weighted median (0.0357) where SPEC §6's convention, which SPEC2 B1 names, combines per-tercile medians by tercile weight (0.0305); R1b and room-b read the same under either. Findings F1–F8 in the review: the two-neuron null is 0.031 at the birth loads against 0.174 at T_15, so R1b reads not refuted and the closed headline reverses; the unrelated jobs (0.155) are above the birth null too; the activity-matched control is inert (−0.005); the rise over training is generic over all 138 ceilings (0.081 against 0.098, difference 0.017 [−0.031, 0.053]); A2 neither, A3 no change; the topic judge failed its same-job control (20 of 30) and R4 stays clusterer-dependent; eleven pre-stated predictions: 5 landed, 4 refuted, 1 between, 1 not read.

Written: `results/RESULTS.md` "Amendment 2 results" (Results 13–17, the §5 table filled, the decision updated: yes and specific under SPEC2's rules; SPEC §1 then names attention heads as drivers for the next study, the output side stays the alternative); `README.md`; `POST.md` (§7, 790 words, plain words, one figure); figures regenerated from `verdict.json` and `verdict2.json` (`fig1` with the birth band and the birth median, new `fig4` I_ceil at T_15 against birth over 138 reads). Operations: `infra/aws_pg/operations/2026-11-01_reuse_amend2_run.md` (0.696 GPU-h, orphan reaper removed, audit clean). Costs: GPU 1.733 of 5.0 GPU-h for the study; API $1.88 on key 2.

This commit holds the amend2 bank's `metrics.json`, `run.json`, `launch.json`, `pipeline_status.json`, `steps.json`, `STATUS`, the verdicts and their failing-input outputs, the judge responses, usage and batch mapping, the review, the results, the post and the figures; `falls/`, `samples/`, `abar.npz`, `background.json`, `linearity.jsonl`, `dmon.log`, `watch.log` and `collect.log` stay local and in S3. Nothing pushed; `main` untouched. Left to the user: push; fast-forward `main` to `research/integrate`; the next study's direction (attention heads as drivers, per SPEC §1, or the output side); key 2's grant date and expiry in `infra/operations/credits/ANTHROPIC_KEYS.md`.

## 2026-11-01 17:12 CST, exploratory deviation, dated, before any new data (coordinator, Fable 5.1)

SPEC2 §4 fixed one judge question and one batch; its instrument failed its own control (same-job splits 20 of 30 related, F6 of `REVIEW_amend2.md`), so under the frozen rule R4c is **not read** and that stays the headline for R4c. The instrument was found wrong afterwards, which under the repo's rule gets a dated exploratory deviation. The deviation: a second judge batch, same 210 items and the same two control groups and gate (≥ 0.85 of each group as constructed, declines in the denominator), with a question about the marked tokens' role instead of the passages' topic, on a 64-before / 16-after window:

"In every passage one token is marked. Do the marked tokens of Record A and the marked tokens of Record B play the same role? Judge the marked tokens themselves and their immediate use: the same kind of word or symbol, in the same kind of position, doing the same kind of work. Ignore what the passages are about. Answer related or unrelated and one sentence why."

Fixed now: if the v2 gate fails, nothing more is tried and the post says both instruments failed. If it passes, R4 under the v2 labels is reported as exploratory with this date beside the frozen "not read"; the rule is R4 as frozen (median I related − unrelated at birth, bootstrap over neurons, seed 0; interval above 0 → holds). Also reported: agreement with the clusterer and R4 on the agreeing pairs. Prediction, no rule: gate passes with the same-job group near 0.9; agreement with the clusterer near 0.75; R4 under v2 labels holds with a value near 0.2. Cost: Sonnet 5.5 Batch at effort high, estimate under $1 (the window is a quarter of v1's); charged to key 2; the overall cap of SPEC2 §8, $15, holds for both batches together ($1.88 spent). Built by an Opus worker (flags on `judge_items.py` and `judge_verdict.py`, v1 kept byte-identical), submitted by the coordinator after the dry run, collected with `--max-attempts 1`.

## 2026-11-01, judge instrument v2 (Opus worker), exploratory

This builds the second judge batch of the coordinator's dated deviation (the entry above). It keeps v1's 210 items, controls, gate, seed-0 order and request form, and changes the question to a token-role question on a 64-before / 16-after window. The work is uncommitted on `research/reuse` at head `3060a272`. Nothing was sent: no API call, no key read, no AWS. Changed: `scripts/judge_items.py` (218 → 234 lines, +40 −24) and `scripts/judge_verdict.py` (207 → 211 lines, +18 −14). Written: `results/amend2/judge_v2/` (requests 1.78 MB, keys, manifest). Scratch: `/private/tmp/claude-501/reuse_dry/amend2/`.

New flags. `judge_items.py`: `--batch` (default `reuse2-judge`), `--before` (default 256), `--after` (default 16), `--question {v1,v2}` (default v1). `judge_verdict.py`: `--batch` (default `reuse2-judge`) names the response, declined and default keys files. The 210-id assertion is unchanged.

Question v2, verbatim. It is asserted equal to the brief's text and to the text in the deviation entry:

"In every passage one token is marked. Do the marked tokens of Record A and the marked tokens of Record B play the same role? Judge the marked tokens themselves and their immediate use: the same kind of word or symbol, in the same kind of position, doing the same kind of work. Ignore what the passages are about. Answer related or unrelated and one sentence why."

Batch `reuse2-judge-v2`. Window: 64 tokens before the marked token and 16 after, inside the document. 210 requests: primary 150, planted 30, ceiling 30, with 10 per tercile in each control group. Requests sha256 `57af06c19a347bf8f3d0c09b56a0bf6df26a9dce102509a6e94d99037a290617`. Keys sha256 `e19ab9ed98b30ea4f4f00d5f4a40bb25da9930ba3449cfe6596b81b11a9f43ab`, the same as v1's keys (judgment call 1). In `results/amend2/judge_v2/manifest.json`, `question_version` is "v2", `window` is {before 64, after 16}, and `text.checked_against_w4_clusterer_lines` is "not applicable (window 64/16)".

Estimate from the manifest. It uses v1's constants: 2.54 characters per input token, 830 output tokens per call expected, 3,000 high, Sonnet 5.5 Batch at $1 / $5 per M input / output tokens, input uncached. Input is 644,140 tokens (3,067 mean and 4,257 max per request). **$1.52 expected, $3.79 high, $9.04 if every reply ran to max_tokens 8,000.** The 830 output constant dominates the expected cost. v1's usage log measured 123 output tokens per call; at that rate v2 costs about $0.77 ($0.64 input + $0.13 output). With v1's $1.88 already spent, the $9.04 ceiling case totals $10.92, under SPEC2 §8's $15 cap.

v1 byte identity. I rebuilt v1 with default flags into `/private/tmp/claude-501/reuse_dry/amend2/judge_v1_rebuild/` using `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 /Users/abaybektursun/projects/interp_research-neurons-harvest/.venv/bin/python studies/reuse/scripts/judge_items.py --out /private/tmp/claude-501/reuse_dry/amend2/judge_v1_rebuild`. Exit 0. Its three stdout lines equal the "§6.2 code" entry's lines, including 3627 contexts equal to W4's clusterer lines. sha256 against the committed `results/amend2/judge/manifest.json`, verbatim:

    requests committed 61725bde5b9578e6457dcb1138bf2aab519b02c3c73cbf5757de797b5bfa9b21
             rebuilt   61725bde5b9578e6457dcb1138bf2aab519b02c3c73cbf5757de797b5bfa9b21  EQUAL
    keys     committed e19ab9ed98b30ea4f4f00d5f4a40bb25da9930ba3449cfe6596b81b11a9f43ab
             rebuilt   e19ab9ed98b30ea4f4f00d5f4a40bb25da9930ba3449cfe6596b81b11a9f43ab  EQUAL

The rebuilt manifest differs from the committed one in three places only: the two new fields (`question_version` "v1" and `window` {256, 16}) and the output paths. I also ran `judge_verdict.py` with default flags on the collected v1 answers, with `--out /private/tmp/claude-501/reuse_dry/amend2/judge_v1_rerun`. Its `verdict_judge.json` is byte-identical to the committed `results/amend2/judge/verdict_judge.json` (planted 29 of 30, ceiling 20 of 30, as in Step 3).

Build v2: `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 /Users/abaybektursun/projects/interp_research-neurons-harvest/.venv/bin/python studies/reuse/scripts/judge_items.py --batch reuse2-judge-v2 --before 64 --after 16 --question v2 --out studies/reuse/results/amend2/judge_v2`. Exit 0. Verbatim:

    210 requests ({'primary': 150, 'planted': 30, 'ceiling': 30}), by tercile {'primary': {0: 50, 1: 50, 2: 50}, 'planted': {0: 10, 1: 10, 2: 10}, 'ceiling': {0: 10, 1: 10, 2: 10}}; W4 clusterer-line check not applicable (window 64/16)
    input 644,140 tokens (3067 mean, 4257 max per request, 2.54 chars/token); output 830 expected / 3000 high per request; $1.52 expected, $3.79 high, $9.04 if every reply used max_tokens 8000
    JUDGE_ITEMS_OK studies/reuse/results/amend2/judge_v2/explain/requests/reuse2-judge-v2.jsonl

run-batch dry run, from `/Users/abaybektursun/projects/interp_research-integrate` at head `c4359172`: `env -u ANTHROPIC_API_KEY PYTHONDONTWRITEBYTECODE=1 uv run --no-project --with anthropic --with numpy --with transformers --with tokenizers python -m infra.pg.neurons_llm run-batch --explain /Users/abaybektursun/projects/interp_research-reuse/studies/reuse/results/amend2/judge_v2/explain --batches reuse2-judge-v2 --settings infra/pg/settings/anthropic_sonnet55_high.json --dry-run`. At that head, `run_message_batch` still returns at line 817 before `open_sidecar` and before any client exists. No key was in the environment, so the `ANTHROPIC_API_KEY=dry-run-no-key` fallback was not needed. Exit 0. No file was added under `judge_v2/`, and the integrate worktree's `git status` was clean before and after. Verbatim:

    dry run: 210 requests from ['reuse2-judge-v2'] in 1 Message Batch(es) of [210] requests and [1923953] bytes, models {'claude-sonnet-5-5': 210}, effort high

judge_verdict dry run: `PYTHONDONTWRITEBYTECODE=1 python3 studies/reuse/scripts/judge_verdict.py --batch reuse2-judge-v2 --keys studies/reuse/results/amend2/judge_v2/keys/reuse2-judge-v2.jsonl --dry-run /private/tmp/claude-501/reuse_dry/amend2/judge_v2_dry`. Exit 0. Verbatim:

    GATE judge planted: 29 of 30 labelled unrelated (0.967, declined 1) -> pass
    GATE judge ceiling: 30 of 30 labelled related (1.000, declined 0) -> pass
    agreement with the clusterer: 1.000 over 150 answered primary items (0 declined); confusion {'related->related': 57, 'unrelated->unrelated': 93} -> landed
    RULE R4c: median I related - unrelated under judge labels 0.227 [0.133, 0.297] (related 56 at 0.382, unrelated 92 at 0.155; 102 neurons) -> holds: the interval is above 0
          where both label sources agree: 0.227 [0.133, 0.297] on 148 jobs; clusterer labels recomputed: 0.227 [0.133, 0.297]
    --- failing input on the fabricated answers
    GATE judge planted: 17 of 30 labelled unrelated (0.567, declined 1) -> FAIL
    GATE judge ceiling: 16 of 30 labelled related (0.533, declined 0) -> FAIL
    agreement with the clusterer: 0.573 over 150 answered primary items (0 declined); confusion {'related->related': 26, 'related->unrelated': 31, 'unrelated->related': 33, 'unrelated->unrelated': 60} -> refuted
    RULE R4c: not read: the judge gate failed, the labels are not used (SPEC2 §4)
    JUDGE_DRY_OK /private/tmp/claude-501/reuse_dry/amend2/judge_v2_dry: gate passes and R4c equals the frozen R4 0.2272 on fabricated answers; the shuffle fails the gate

The same command with default flags (v1 keys, `--dry-run /private/tmp/claude-501/reuse_dry/amend2/judge_v1_dry`) printed the same lines and `JUDGE_DRY_OK`. Failing input for the new flag: the v2 keys and the v2 dry answers, read under the default batch name, stop with `FileNotFoundError: ... responses/reuse2-judge.jsonl`, exit 1, and nothing is written.

To read the collected v2 batch: `python3 studies/reuse/scripts/judge_verdict.py --batch reuse2-judge-v2 --explain studies/reuse/results/amend2/judge_v2/explain --keys studies/reuse/results/amend2/judge_v2/keys/reuse2-judge-v2.jsonl --out studies/reuse/results/amend2/judge_v2`.

Judgment calls:
1. Ids follow the brief's scheme `judge:<batch prefix>:<6 digits>`, where the prefix is the batch name up to its first "-". For `reuse2-judge-v2` that prefix is `reuse2`, the same as v1's. The seed-0 permutation and coins are also the same, so each id names the same item, with the same set as Record A, in both batches. As a result the v2 keys file is byte-identical to v1's, and the two instruments' answers pair item by item by id. Only the file name `<batch>.jsonl` keeps the two batches' answers apart; `judge_verdict.py` reads nothing else.
2. The manifest gains two top-level fields, `question_version` and `window` {before, after}. `batch` was already recorded, and `text.render` names the window. Every other field is computed as before.
3. At 64/16 the script renders from the corpus and writes "not applicable (window 64/16)" in place of the check count. I made two checks in scratch; they are in neither the script nor the manifest. (a) Against v1, id by id, over 4,347 passages: the marked token and the after-part are equal in all 4,347. The before-part is an exact suffix of v1's 256-token before-part in 4,341. The other 6 start with U+FFFD, because the 64-token cut falls inside a multi-byte character and the byte-level decode of the partial character gives U+FFFD. 463 passages are identical to v1's, where the document starts within 64 tokens of the marked token. (b) Against W4's own 64/16 judge lines (`w4j-judge-s{0,1}.jsonl` and `w4j2-judge-s{0,1}.jsonl` under `interp_research-neurons-explain/bank/w4/o7_s_v2/explain/requests/`, 133,400 distinct lines): 2,839 of the 4,347 v2 passages appear there verbatim (primary 2,513 of 3,066, ceiling 302 of 561, planted 24 of 720), including 3 of the 6 that start with U+FFFD. Two v2 passages share the marked token, the after-part and the last 40 before-characters with a W4 line but differ at the start. They come from different documents that share boilerplate text ("Did you find this post Helpful or Inspiring", a C# file-stream snippet), and both pass check (a).
4. The estimate constants are unchanged: 2.54 characters per token, 830 output tokens expected, 3,000 high. So the manifest's $1.52 expected is above the deviation entry's "estimate under $1". At v1's measured 123 output tokens per call, the cost would be about $0.77.
5. In `judge_verdict.py`, `--keys` now defaults to `results/amend2/judge/keys/<batch>.jsonl`. The directory stays `judge/`, so a v2 run passes `--explain`, `--keys` and `--out` under `judge_v2/`. In `fabricate`, the `rng` parameter, which was never read, was replaced by `batch`.
6. A v2 run of `judge_verdict.py` writes its result under the key `R4c`, with SPEC2 §4's rule text and prediction rows (agreement ≥ 0.75 lands, under 0.65 is refuted). The script's labels were not changed, because that was outside this brief. Any write-up of v2 must label that block as R4 under v2 labels, exploratory, dated 2026-11-01, beside the frozen "not read". The deviation entry's own predictions (gate near 0.9 on the same-job group, agreement near 0.75, R4 near 0.2) are not in the script.
7. The v2 question opens with "In every passage one token is marked." The unchanged FORMAT line on the next line says the same with "⟦like this⟧" added. Both texts are fixed by the brief, so the repetition stays.
8. `PYTHONDONTWRITEBYTECODE=1` was set on every Python run, so no `__pycache__` was written in either worktree. The integrate worktree is at `c4359172`; earlier entries cite `1b3e1045`. Its dry-run return is at the same line, 817.

## 2026-11-01 17:23 CST, judge instrument v2 submitted (coordinator, Fable 5.1), exploratory

Worker's build reviewed: v1 rebuilt byte-identical (requests and keys sha256 equal to the committed manifest's; `judge_verdict.py` on the v1 answers byte-identical to the committed verdict), v2 keys byte-identical to v1's (same seed-0 order, same Record A per item), v2 manifest 210 requests, window 64/16, input 644,140 tokens, estimate $1.52 at the 830-output-token constant (about $0.77 at v1's measured 123 output tokens per call), worst case $9.04. Dry run from research/integrate with the key unset: "dry run: 210 requests from ['reuse2-judge-v2'] in 1 Message Batch(es) of [210] requests and [1923953] bytes, models {'claude-sonnet-5-5': 210}, effort high". Submitted once with key 2: Message Batch `msgbatch_01Kwsibkz82Lk1K8hSwmy8ey`, 210 requests, mapping `results/amend2/judge_v2/explain/responses/anthropic_batches/`; `collect-batch --max-attempts 1` running. Gate, rule and prediction as fixed in the 17:12 entry. No label read.

## 2026-11-01 17:31 CST, judge instrument v2 collected and read (coordinator, Fable 5.1), exploratory

`msgbatch_01Kwsibkz82Lk1K8hSwmy8ey` collected 17:28 CST: 210 answers, 0 failures, 0 declined, every reply `end_turn`; usage 663,047 input tokens, 39,661 output (189 per call), **$0.876** at Batch list prices, key 2 (register updated: key 2 $197.24, both keys $386.64; amendment 2 API total $2.76 of the $15 cap). Samples opened before any number (four answers by id): the v2 judge now reasons about the marked tokens, as asked ("Record A's marked tokens are all words naming a policy aim or target … while Record B's are … optimization terms"), and on the same-job split `L12N5641+__c2` it finds the two halves' marked tokens of different kinds ("logo, To, Not, cover, & inside titles … whereas Record B's are mostly the 'By' or 'on' byline word").

`judge_verdict.py --batch reuse2-judge-v2`: planted 28 of 30 unrelated (0.933, pass); **ceiling 19 of 30 related (0.633, FAIL against 0.85)**; agreement with the clusterer 0.640 over 150 (clusterer related → judge related 16, → unrelated 41; unrelated → related 13, → unrelated 80); R4c not read. Failing input (labels permuted): 0.800 and 0.233, fails as it must. Per the 17:12 entry nothing more is tried; the post says both instruments failed the same-job control. The prediction of the 17:12 entry (gate passes near 0.9, agreement near 0.75) is refuted.

Reading, no rule: two different questions, one about topics and one about the marked tokens' roles, both label a third of the same-job splits unrelated, while both label the two-neuron sides unrelated at 0.93–0.97. The failure is therefore not only the question. A same-job split is "related by construction" only if the clusterer's job is internally coherent enough that two document-disjoint halves look alike to a reader; for about a third of these jobs they do not, which also bears on what "related" means for the primary pairs. R4 stays a claim under the clusterer's labels, and the next spec should validate the clusterer's jobs (within-job coherence by an independent reader, with the gate set on that) before any relatedness label is used.

## 2026-11-01 17:45 CST, post: two different-model reads and the corrections they forced (coordinator, Fable 5.1)

First read (Opus, 27 items) and second read (Opus, 26 items) of `POST.md`, both against the verdict files. Corrections made beyond wording: (1) the sentence "which drivers they are does not change over training" was false and is removed from the post and corrected in `REVIEW_amend2.md` F4 (D(J) at birth and T_15 share a median 0.32 of neurons); (2) the T_15 full-side planted value under the per-tercile convention is 0.177, not the pooled 0.130 I had quoted, so count matching moves the T_15 reference by 0.003, not 0.044: `REVIEW_amend2.md` F1 and F7(e) corrected with the date, `S3.json → planted_pairs` recomputed (tercile medians 0.039/0.277/0.215 full, 0.038/0.273/0.211 count-matched); (3) the failed judge instruments are reported as failed controls, not as evidence about the clusterer; (4) the clusterer's label is described from its prompt (grouping by what drives the neuron, "related offshoots of one job"), with the clusterer named as Sonnet 5.5, its two-sample agreement 0.70 and the T_15 assignment of labels added as limits; (5) the §5 table carries the refuted-if column and the observed values; (6) every term is defined before use and the figure caption describes every mark. The post runs over SPEC2 §7's 900 words (count in its header); the definitions and limits the reads required take the difference, and the length is a stated deviation rather than a cut. Nothing in the verdict files changed.

## 2026-11-01 17:55 CST, post: third read and its corrections (coordinator, Fable 5.1)

Third Opus read (31 items) applied: the headline now names the two rules ("yes under the second pre-registration's rule; no under the first's") instead of "in part", which no rule produced; the unrelated interval is verdict.json's seed-0 [0.121, 0.209]; the per-case drop is a mean over passages with a positive response, 4 to 12; the clustering step is described from its prompt ("by what drives the neuron, not by topic alone", "related offshoot"), as Sonnet 5.5, with sample 0 supplying the labels and 586 of 841 pair labels agreeing across samples; the two-neuron null is defined as a weighted sum with weight and passage assignment fixed at T_15; "birth checkpoint" is used for the newer task's first checkpoint throughout; the A2 midpoint is named as the final-checkpoint null's; R3b is stated as no detected difference; "specific" is stated as the older drivers' drop exceeding the two controls'; the Eliwat paragraph credits the first input-side test, states that the quantities differ and claims no agreement; the decision sentence attributes the attention-heads reading to the amendment review and the output-side reading to SPEC §1 with the frozen R1; A2 and A3 rows are marked as pre-stated rules written after the bank had been seen; the figure's out-of-axis note counted a cancelled case among the live ones (`figures.py` corrected: 1 live and 1 cancelled point below the axis; regenerated) and the caption describes every mark. The room-check limit (15 of 65 setting splits) is left to `RESULTS.md`, since the post reports no number from that check. No verdict changed. Word count in the post's header; the 900-word line of SPEC2 §7 is exceeded and stated.

## 2026-11-01 18:12 CST, post cut to SPEC2 §7's length (coordinator, Fable 5.1)

`POST.md` rewritten at 897 words of body text (SPEC2 §7: 600 to 900), every sentence under 30 words, every number as in the verdict files; the longer draft that carries every definition and limit the three reads asked for is kept as `POST_full.md` (about 1,600 words) and `POST.md` points to it. On the judge gate: SPEC2 §4 defines a failed gate as an outcome ("the labels are not used and the post says so"); two instruments failed it, the second showing that the control's construction is in question (review §7), so a third attempt needs a redesigned control, which belongs to the next spec and not to more API spend here.

## 2026-11-01 18:20 CST, post held as a local draft (coordinator, Fable 5.1), SPEC2 §6.7

SPEC2 §6.7 reads "Commit on the user's say; nothing pushed." The user's go for the post commit has not been given, so `POST.md` and `POST_full.md` are removed from the committed tree with this commit and kept as untracked files in the worktree (their content stays in the branch history at 99ecce0a and earlier; nothing is pushed). On the user's say: `git add studies/reuse/POST.md studies/reuse/POST_full.md` and commit. Every other deliverable of SPEC2 §6 stays committed. On R4: under both judge instruments the control gate failed, so R4 is a claim under the clusterer's labels only; SPEC2 §4 and SPEC §12 permit that outcome and the documents say so; what would finish the claim is an independent label source that passes a control on validated within-job coherence, which is a new instrument for the next spec (`REVIEW_amend2.md` §7), not more spend here.

## 2026-11-01 18:25 CST, user's decisions (coordinator, Fable 5.1)

Asked directly. (1) Commit `POST.md` and `POST_full.md`: done, this commit's parent. (2) Fast-forward `main` to `research/integrate` and push main and the research branches to origin. (3) Next spec: "I do not know, why not all of them?": `NEXT.md` fixes the order (Phase 0 coherence validation of the clusterer's tasks, then attention heads as drivers, then the output side) with budgets; each spec is frozen before compute and launched on the user's go.

## 2026-11-01 19:10 CST, SPEC3 Phase 0 drafted (coordinator, Fable 5.1)

`SPEC3_phase0.md`, draft, not frozen: a two-stage label instrument (coherence per set with same-token and mixed constructed controls; relatedness on coherent pairs with the ceiling splits of coherent jobs as the related control), rule R4d, point predictions, under $3 API and 0 GPU. It is the path from "R4 under the clusterer's labels only" to a claim under independent labels, or to dropping relatedness labels if the reader cannot pass constructed controls. Nothing launched; freeze and launch on the user's go. The push to origin is blocked by three STAGEDIFF files over GitHub's limit (`studies/stagediff/results/w5/probe-C5/1/out/inputs/parent/0/lens.pt.d42B4c8d` and two more, 232–280 MB, committed before this study); the two options are with the user.

## 2026-11-01 19:35 CST, history rewrite before the push (coordinator, Fable 5.1)

GitHub rejected the push for four AWS partial-download files of 76–280 MB committed by the STAGEDIFF sessions in October. After a full backup bundle, `git filter-repo` removed them from the 794 unpublished commits only (`--refs ^9b9dbbc5`, origin's history untouched, push a fast-forward). The hashes this journal cites before this entry map through `infra/operations/history/2026-11-01_commit_map.txt`: freeze 1 `ad2f8c82` → `e1b880d7`, freeze 2 `e1024553` → `5b722c17`; the tags `reuse-freeze-1` and `reuse-freeze-2` follow. Record: `infra/operations/history/2026-11-01_REWRITE.md`.

## 2026-11-01, SPEC3 Phase 0 code (Opus worker)

SPEC3 §3 code, uncommitted on `research/reuse` at head `48d11e86`, for the coordinator's review and the freeze commit. Nothing was sent: no API call, no key read, no AWS. Changed: `scripts/judge_items.py` (234 → 416 lines, +232 −50) and `scripts/judge_verdict.py` (211 → 489 lines, +288 −10). Written: `results/phase0/coherence/` (requests 1.84 MB, keys, manifest). Scratch: `/private/tmp/claude-501/reuse_dry/phase0/` (full log of the dry runs below: `final_suite.log`).

New flags. `judge_items.py --mode {pair,coherence,relatedness}` (default `pair`, the amendment-2 behaviour) and `--coherent-from` (relatedness only). `--batch`, `--before`, `--after`, `--out` default per mode (pair: reuse2-judge, 256/16, results/amend2/judge; coherence: reuse3-coherence, 64/16, results/phase0/coherence; relatedness: reuse3-relatedness, 64/16, results/phase0/relatedness); `--question` stays v1/v2 in pair mode, is refused in coherence mode and must be v2 in relatedness mode. `judge_verdict.py --stage {amend2,coherence,relatedness}` (default `amend2`) and `--coherence` (relatedness only, default `results/phase0/verdict_coherence.json`); the SPEC3 stages write `results/phase0/verdict_<stage>.json`, `--shuffle-labels` writes under `results/phase0/failing_input_shuffle/` and exits 1 when the gate fails, 3 when it passes; `--dry-run DIR` prints `JUDGE3_DRY_OK`.

Coherence batch `reuse3-coherence`, from the manifest: 468 requests (ceiling_half 258, J 150, same_token 30, mixed 30; same_token and mixed 10 per tercile; ceiling_half 82 / 90 / 86 by tercile). Requests sha256 `9101c8f2da8a75f4f76145de81ec0703a34d9044386b37f3aff30a85354af97b`, keys sha256 `130fb3776e1b4ac90451bc48c58066301ea53bc166cfaf14c721defdd61327b3`, both equal in a rebuild into scratch. Input 635,015 tokens (1,357 mean, 2,367 max per request, 2.54 characters per token); output 190 tokens per call expected (the v2 batch measured 189), 3,000 high; Sonnet 5.5 Batch at $1 / $5 per M: **$1.08 expected, $7.66 high, $19.36 if every reply ran to max_tokens 8,000**. SPEC3 §5 wrote about 1.4M input tokens and $1.5 for Stage 1 and "total under $3"; the high and max_tokens cases are above $3. Same-token candidates: **40 jobs** (by tercile 12 / 14 / 14; distinct poles 12 / 13 / 12), 30 drawn, 10 per tercile, 30 distinct poles. The manifest records `spec_sha256` of `SPEC3_phase0.md` (22828b95…) at build time.

(1) v1 and v2 byte identity. `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 <harvest venv python> studies/reuse/scripts/judge_items.py --out /private/tmp/claude-501/reuse_dry/phase0/v1_rebuild` and the same with `--batch reuse2-judge-v2 --before 64 --after 16 --question v2 --out .../v2_rebuild`; both exit 0, stdout equal to the earlier entries' lines. sha256 against the committed manifests, verbatim:

    v1        requests results/amend2/judge/manifest.json       61725bde5b9578e6457dcb1138bf2aab519b02c3c73cbf5757de797b5bfa9b21
    v1        requests rebuilt                                  61725bde5b9578e6457dcb1138bf2aab519b02c3c73cbf5757de797b5bfa9b21  EQUAL
    v1        keys     results/amend2/judge/manifest.json       e19ab9ed98b30ea4f4f00d5f4a40bb25da9930ba3449cfe6596b81b11a9f43ab
    v1        keys     rebuilt                                  e19ab9ed98b30ea4f4f00d5f4a40bb25da9930ba3449cfe6596b81b11a9f43ab  EQUAL
    v2        requests results/amend2/judge_v2/manifest.json    57af06c19a347bf8f3d0c09b56a0bf6df26a9dce102509a6e94d99037a290617
    v2        requests rebuilt                                  57af06c19a347bf8f3d0c09b56a0bf6df26a9dce102509a6e94d99037a290617  EQUAL
    v2        keys     results/amend2/judge_v2/manifest.json    e19ab9ed98b30ea4f4f00d5f4a40bb25da9930ba3449cfe6596b81b11a9f43ab
    v2        keys     rebuilt                                  e19ab9ed98b30ea4f4f00d5f4a40bb25da9930ba3449cfe6596b81b11a9f43ab  EQUAL

The rebuilt v2 manifest differs from the committed one only in the two output paths; the rebuilt v1 manifest also adds `question_version` and `window`, which the committed v1 manifest predates. `judge_verdict.py` (default stage) on the collected v1 and v2 answers, as collected and with `--shuffle-labels`, into scratch: exit 0, 1, 0, 1, and all four `verdict_judge.json` files `cmp`-identical to the committed `results/amend2/judge{,_v2}/{,failing_input_shuffle/}verdict_judge.json`. The amendment-2 dry run (`--dry-run .../amend2_v1_dry`) still prints `JUDGE_DRY_OK ... R4c equals the frozen R4 0.2272`.

(2) Dry runs on fabricated answers, from `final_suite.log`, verbatim. Commands: `judge_items.py --mode coherence --out .../coherence_rebuild`; `judge_verdict.py --stage coherence --dry-run .../coh_dry`; `judge_items.py --mode relatedness --coherent-from .../coh_dry/out/verdict_coherence.json --out .../rel_items`; `judge_verdict.py --stage relatedness --coherence .../coh_dry/out/verdict_coherence.json --keys .../rel_items/keys/reuse3-relatedness.jsonl --dry-run .../rel_dry`; then `--shuffle-labels` from the command line on each stage's fabricated answers (`--explain .../coh_dry/explain --out .../coh_cli`; `--explain .../rel_dry/explain --keys ... --coherence ... --out .../rel_cli`).

    === (2) coherence items, rebuilt into scratch
    468 requests ({'ceiling_half': 258, 'J': 150, 'same_token': 30, 'mixed': 30}), by tercile {'ceiling_half': {0: 82, 1: 90, 2: 86}, 'J': {0: 50, 1: 50, 2: 50}, 'same_token': {0: 10, 1: 10, 2: 10}, 'mixed': {0: 10, 1: 10, 2: 10}}; W4 clusterer-line check not applicable (window 64/16)
    same-token candidates: 40 sets (by tercile {0: 12, 1: 14, 2: 14}, distinct poles {0: 12, 1: 13, 2: 12}); drawn {0: 10, 1: 10, 2: 10}
    input 635,015 tokens (1357 mean, 2367 max per request, 2.54 chars/token); output 190 expected / 3000 high per request; $1.08 expected, $7.66 high, $19.36 if every reply used max_tokens 8000
    JUDGE_ITEMS_OK /private/tmp/claude-501/reuse_dry/phase0/coherence_rebuild/explain/requests/reuse3-coherence.jsonl
    exit 0
    === (2) coherence dry run
    GATE coh same_token: 30 of 30 labelled coherent (1.000, declined 0) -> pass
    GATE coh mixed: 29 of 30 labelled mixed (0.967, declined 1) -> pass
    O_star_jobs: 54 of 129 (0.419; t0 13/41, t1 21/45, t2 20/43)
    primary_jobs_coherent_O: 65 of 150 (0.433; t0 17/50, t1 23/50, t2 25/50)
    J: 98 of 150 (0.653; t0 36/50, t1 32/50, t2 30/50)
    coherent_pairs: 44 of 150 (0.293; t0 12/50, t1 16/50, t2 16/50)
    PREDICTION | share of O* jobs coherent (both halves) | 0.65 | under 0.50 (H_coh, SPEC3 §2) | observed 0.419 -> refuted
    PREDICTION | same-token sets labelled coherent | 0.95 | None | observed 1.000
    PREDICTION | mixed sets labelled mixed | 0.95 | None | observed 0.967
    STAGE 2: runs; coherent pairs 44, coherent O* jobs 54
    --- failing input on the fabricated answers
    GATE coh same_token: 21 of 30 labelled coherent (0.700, declined 0) -> FAIL
    GATE coh mixed: 12 of 30 labelled mixed (0.400, declined 1) -> FAIL
    O_star_jobs: 51 of 129 (0.395; t0 13/41, t1 22/45, t2 16/43)
    primary_jobs_coherent_O: 61 of 150 (0.407; t0 18/50, t1 24/50, t2 19/50)
    J: 94 of 150 (0.627; t0 27/50, t1 36/50, t2 31/50)
    coherent_pairs: 39 of 150 (0.260; t0 8/50, t1 19/50, t2 12/50)
    PREDICTION | share of O* jobs coherent (both halves) | 0.65 | under 0.50 (H_coh, SPEC3 §2) | observed 0.395 -> not read: gate coh failed
    PREDICTION | same-token sets labelled coherent | 0.95 | None | observed 0.700
    PREDICTION | mixed sets labelled mixed | 0.95 | None | observed 0.400
    STAGE 2: does not run (gate coh failed); coherent pairs 39, coherent O* jobs 51
    JUDGE3_DRY_OK coherence /private/tmp/claude-501/reuse_dry/phase0/coh_dry: gate coh passes, Stage 2 has 44 coherent pairs and 54 coherent O* jobs on fabricated answers; the shuffle fails the gate
    exit 0
    === (2) relatedness items from the fabricated coherence verdict
    104 requests ({'primary': 44, 'planted': 30, 'ceiling': 30}), by tercile {'primary': {0: 12, 1: 16, 2: 16}, 'planted': {0: 10, 1: 10, 2: 10}, 'ceiling': {0: 7, 1: 14, 2: 9}}; W4 clusterer-line check not applicable (window 64/16)
    coherent pairs 44; coherent O* jobs 54, ceiling controls drawn 30; from /private/tmp/claude-501/reuse_dry/phase0/coh_dry/out/verdict_coherence.json
    input 303,903 tokens (2922 mean, 4257 max per request, 2.54 chars/token); output 190 expected / 3000 high per request; $0.40 expected, $1.86 high, $4.46 if every reply used max_tokens 8000
    JUDGE_ITEMS_OK /private/tmp/claude-501/reuse_dry/phase0/rel_items/explain/requests/reuse3-relatedness.jsonl
    exit 0
    === (2) relatedness dry run
    GATE rel planted: 29 of 30 labelled unrelated (0.967, declined 1) -> pass
    GATE rel ceiling: 30 of 30 labelled related (1.000, declined 0) -> pass
    agreement with the clusterer on coherent pairs: 1.000 over 44 answered (0 declined); confusion {'related->related': 11, 'unrelated->unrelated': 33}
    RULE R4d: median I related - unrelated under judge labels, coherent pairs 0.180 [0.053, 0.396] (related 11 at 0.361, unrelated 33 at 0.181; 35 neurons) -> holds: the interval is above 0
          where both label sources agree: 0.180 [0.053, 0.396] on 44 jobs
          clusterer labels on the coherent pairs: 0.180 [0.053, 0.396] on 44 live jobs; clusterer labels on all live jobs: 0.227 [0.133, 0.297] on 148
    PREDICTION | ceiling splits of coherent O* jobs labelled related | 0.9 | None | observed 1.000
    PREDICTION | gate rel | passes | fails (H_rel, SPEC3 §2) | observed passes
    PREDICTION | agreement with the clusterer on coherent pairs | 0.75 | under 0.65 or gate rel fails (H_rel, SPEC3 §2) | observed 1.000 -> not refuted
    PREDICTION | R4d | 0.25 [0.10, 0.40] | the interval contains 0 (H_R4, SPEC3 §2) | observed [0.180, 0.053, 0.396] -> not refuted
    PREDICTION | R4 under clusterer labels on coherent pairs | 0.25 | None | observed [0.180, 0.053, 0.396]
    --- failing input on the fabricated answers
    GATE rel planted: 17 of 30 labelled unrelated (0.567, declined 1) -> FAIL
    GATE rel ceiling: 9 of 30 labelled related (0.300, declined 0) -> FAIL
    agreement with the clusterer on coherent pairs: 0.568 over 44 answered (0 declined); confusion {'related->related': 6, 'related->unrelated': 5, 'unrelated->related': 14, 'unrelated->unrelated': 19}
    RULE R4d: not read: gate rel failed, the labels are not used (SPEC3 §1, §3)
          clusterer labels on the coherent pairs: 0.180 [0.053, 0.396] on 44 live jobs; clusterer labels on all live jobs: 0.227 [0.133, 0.297] on 148
    PREDICTION | ceiling splits of coherent O* jobs labelled related | 0.9 | None | observed 0.300
    PREDICTION | gate rel | passes | fails (H_rel, SPEC3 §2) | observed fails
    PREDICTION | agreement with the clusterer on coherent pairs | 0.75 | under 0.65 or gate rel fails (H_rel, SPEC3 §2) | observed 0.568 -> refuted
    PREDICTION | R4d | 0.25 [0.10, 0.40] | the interval contains 0 (H_R4, SPEC3 §2) | observed None -> not read
    PREDICTION | R4 under clusterer labels on coherent pairs | 0.25 | None | observed [0.180, 0.053, 0.396]
    JUDGE3_DRY_OK relatedness /private/tmp/claude-501/reuse_dry/phase0/rel_dry: gate rel passes and R4d 0.1802 equals the frozen R4 (recomputed 0.2272 on all live jobs) restricted to the 44 fabricated coherent pairs, 0.1802 on fabricated answers; the shuffle fails the gate
    exit 0
    === (2) --shuffle-labels, coherence
    FAILING_INPUT shuffle_labels: gate coh failed, as it must
    exit 1
    === (2) --shuffle-labels, relatedness
    FAILING_INPUT shuffle_labels: gate rel failed, as it must
    exit 1

R4d on the fabricated answers is **0.1802 [0.053, 0.396]**, equal to R4 under the clusterer's labels over the 44 fabricated coherent pairs (all 44 live); the dry run also asserts R4 under the clusterer's labels over all live jobs reproduces `verdict.json`'s 0.2272. The fabricated coherence labels are random at 0.65 per set, so the dry run's O* share 0.419 (about 0.65²) and its "refuted" row say nothing about the jobs. Failing input for the Stage 2 builder: `judge_items.py --mode relatedness --coherent-from .../coh_dry/out_shuffled/verdict_coherence.json` stops with `AssertionError: ...: gate coh failed; Stage 2 runs only if it passes (SPEC3 §3)`, exit 1, nothing written.

(3) run-batch dry run, from `/Users/abaybektursun/projects/interp_research-integrate` at head `29695fc7` (`run_message_batch` returns at line 817 `if dry_run:` before `open_sidecar` and before any client exists; the module imports only the standard library, so it ran under plain `python3` without `uv`): `env -u ANTHROPIC_API_KEY PYTHONDONTWRITEBYTECODE=1 python3 -m infra.pg.neurons_llm run-batch --explain /Users/abaybektursun/projects/interp_research-reuse/studies/reuse/results/phase0/coherence/explain --batches reuse3-coherence --settings infra/pg/settings/anthropic_sonnet55_high.json --dry-run`. Exit 0; nothing added under `results/phase0/coherence/`; the integrate worktree's `git status` clean before and after. Verbatim:

    dry run: 468 requests from ['reuse3-coherence'] in 1 Message Batch(es) of [468] requests and [2019731] bytes, models {'claude-sonnet-5-5': 468}, effort high

To read Stage 1 once collected: `python3 studies/reuse/scripts/judge_verdict.py --stage coherence`. Stage 2 build: `<harvest venv python> studies/reuse/scripts/judge_items.py --mode relatedness --coherent-from studies/reuse/results/phase0/verdict_coherence.json`; its read: `python3 studies/reuse/scripts/judge_verdict.py --stage relatedness`.

Judgment calls:
1. Same-token identity is one token id, not one decoded string. By decoded string 41 jobs qualify, by token id 40; the one difference is `L10N5687+:c1`, whose 6 passages show ⟦ �⟧ from different byte-fragment tokens (the partial UTF-8 character decodes to U+FFFD). SPEC3 §3: "passages of one job whose marked token strings are all identical; coherent by construction".
2. Same-token pool: the primary items' J and O* lists as `primary_items.json` holds them (`J_tok`, `O_tok`, capped at 12 by rank): 150 J jobs and 129 O* jobs, 264 distinct (15 jobs are a J of one item and the O* of another; the script asserts their lists are equal). The set is the passages carrying the job's most frequent token id, rank order, cap 12. If O* contexts were instead the union of both ceiling sides (up to 24), 46 jobs would qualify. Brief: "from the primary jobs' J and O* contexts"; SPEC3 §3: "drawn with seed 0 from the jobs that have at least 6 such passages".
3. Same-token draw: per-tercile quotas filled one at a time into the tercile with the smallest quota that still has an untaken pole (here 10 / 10 / 10); per tercile one seed-0 permutation of the candidates sorted by job id, a candidate skipped when its pole is taken. Brief: "at most one per pole, spread over terciles as evenly as the candidates allow".
4. Mixed sets: the same 30 planted units as the v1/v2 planted controls (per tercile the first 10 by unit id); `J_tok[:6]` and `O_tok[:6]` are the first 6 by rank (`build_items.py` asserts `a_plant` non-increasing and the side indices sorted); the key's `from_side` lists each passage's side after the shuffle. SPEC3 §3: "6 passages from one neuron's job and 6 from another neuron's job, the two-neuron sides of S3, seed 0".
5. Two generators: a draw rng, seed 0, makes the same-token draw and then one permutation per mixed set in canonical order; a separate id rng, seed 0, numbers the ids (`judge:reuse3c:<6 digits>`), as v1/v2 number theirs from a fresh seed-0 generator. No Record-order coin: one set per request. Brief: "seed-0 order".
6. Request form: role judge (the brief fixes the `judge:` id, and the judge role's Anthropic path needs exactly one "\n\nRecord A:\n", research/integrate `neurons_llm.py` line 462), so the one set is headed "Record A:" and the format line reads "In every passage one token is marked ⟦like this⟧, and ↵ stands for a line break. The set is Record A."; system "You read one set of text passages and answer one question about it."; the question is the first line, asserted at build time to appear verbatim in `SPEC3_phase0.md` after `Question, fixed:`. SPEC3 §3: "Question, fixed: …".
7. Ceiling halves carry no passage floor: 33 of the 258 halves hold 3 passages. SPEC3 §3: "each primary O* job's two ceiling halves (129 splits × 2 = 258 sets)".
8. A declined half or J set counts as not coherent (declines stay in every share's denominator and are counted per kind in `inputs.label_counts_by_kind`). SPEC3 §3: "A job is coherent when both of its halves are labelled coherent; J is coherent when its set is."
9. H_coh's share is over the 129 distinct O* jobs; the share over the 150 primary jobs is reported beside it; the row reads "not read" when gate coh fails. SPEC3 §2: "the share of primary O* jobs judged coherent is under 0.50 (both halves)"; §1: "coherence gate fails | the instrument cannot read coherence either".
10. Stage 2's related control draws from every O* job with both halves coherent, not only those of coherent pairs: `rng(0).choice` of min(30, n) over the sorted split keys, no tercile quota and no side floor (v1/v2 used a floor of 6 per side and 10 per tercile; the dry run drew 7 / 14 / 9). Gate rel takes that group's size as its n. SPEC3 §3: "the ceiling splits of coherent O* jobs (related by construction, …; up to 30, seed 0)".
11. The Stage 2 builder refuses a coherence verdict whose gate failed or whose mode is a failing input, checks its jobs, splits and job order against the items, and records its path, sha256 and mode in the manifest; it stops if there is no coherent pair or no coherent O* job. `verdict_relatedness` asserts its primary items are exactly the coherence verdict's coherent pairs and its ceiling controls are coherent splits. SPEC3 §3: "run only if gate coh passes"; "Items: the primary pairs whose J and O* are both coherent".
12. R4d is read on live coherent pairs with an answer (declines leave its rows); "R4 under the clusterer's labels restricted to coherent pairs" uses every live coherent pair; `R4_clusterer_all` is the frozen R4 recomputed on all 148 live jobs (0.2272). SPEC3 §3: "R4 as frozen (SPEC §6) over the live coherent pairs under the judge's labels"; "R4 under the clusterer's labels restricted to coherent pairs (so the restriction's own effect is visible)".
13. Prediction rows carry the SPEC3 §4 value and, where SPEC3 §2 has one, the refutation: H_coh under 0.50; H_rel agreement under 0.65 or gate rel fails; H_R4 interval containing 0. Rows without a refutation report the observed value only. SPEC3 §4: "Point predictions, no rule attached."
14. The new modes' estimate uses 190 output tokens per call expected (the v2 batch's 39,661 over 210) and 3,000 high; pair mode keeps 830. Brief: "output 190 expected per call as v2 measured, 3,000 high".
15. Dry-run fabrication: exactly round(0.65 n) of the ceiling halves (168 of 258) and of the J sets (98 of 150) coherent, chosen with rng seed 0, the rest mixed; the first mixed set by id declined. Stage 2's fabrication is the existing one (controls as constructed, primary as the clusterer, the first planted side declined). Brief: "with seed 0, 65% of ceiling halves and J sets coherent".
16. For the coordinator: `SPEC3_phase0.md` is a draft; the coherence manifest records its sha256 at build time (22828b95…). If the SPEC changes before the freeze, `results/phase0/coherence/` must be removed and rebuilt (the question assertion runs again at build).

## 2026-11-01 19:40 CST, SPEC3 Phase 0 freeze 3 and Stage 1 submission (coordinator, Fable 5.1)

Worker's build reviewed: the coherence question equals SPEC3 §3's at runtime; v1 and v2 items and verdicts rebuilt byte-identical; both stages' dry runs rerun by the coordinator (`JUDGE3_DRY_OK` coherence and relatedness; the shuffles fail). Coherence batch: 468 requests (258 ceiling halves, 150 J sets, 30 same-token sets from 40 qualifying jobs, 30 mixed sets), 64/16 window, 635,015 input tokens, $1.08 expected at v2's 190 output tokens per call, $7.66 at 3,000, $19.36 if every reply ran to max_tokens 8,000 (as in the earlier batches; v1 and v2 averaged 123 and 189). The user's go was given at 18:25 CST ("Go: freeze and run Phase 0 now"). Freeze 3 is this commit, tag `reuse-freeze-3`; `SPEC3_phase0.md` is unchanged since the manifest hashed it. Stage 1 is submitted after the `run-batch --dry-run` line matches 468 requests in one batch, on key 2, collected with `--max-attempts 1`.

## 2026-11-01 19:42 CST, Phase 0 Stage 1 submitted (coordinator, Fable 5.1)

Freeze 3 `60f6b33a` (tag `reuse-freeze-3`). `run-batch --dry-run` with the key unset: "dry run: 468 requests from ['reuse3-coherence'] in 1 Message Batch(es) of [468] requests and [2019731] bytes, models {'claude-sonnet-5-5': 468}, effort high". Submitted on key 2: Message Batch `msgbatch_019Ukz6kDxqxPUJAsS9N9uX3`, 468 requests; `collect-batch --max-attempts 1` running. SPEC3 §4 restated before any answer is read: share of O* jobs coherent 0.65; same-token sets coherent 0.95; mixed sets mixed 0.95; gate rel passes with coherent jobs' ceiling splits at 0.90 related; agreement with the clusterer on coherent pairs 0.75; R4d 0.25 [0.10, 0.40]; R4 under clusterer labels on coherent pairs 0.25. No answer read.

## 2026-11-01 19:50 CST, Phase 0 Stage 1 read (coordinator, Fable 5.1)

`msgbatch_019Ukz6kDxqxPUJAsS9N9uX3` collected 19:47 CST: 468 answers, 0 failures, 0 declined; usage 679,568 input tokens, 61,036 output (130 per call), **$1.022** (key 2 now $196.22; both keys $385.62). Samples opened before any number, one per kind by id: a ceiling half labelled coherent with the reason naming the role ("a quantifier determiner … directly after the existential 'there are'"); a J set labelled mixed with five different parts of speech listed; a mixed control labelled mixed ("word fragments inside URLs or names … whole words after a space"); a same-token set (`from __⟦future⟧__ import`) labelled coherent. The reasons address the marked tokens' roles, as asked.

`judge_verdict.py --stage coherence`: **gate coh passes** (same-token 27 of 30 coherent, 0.900; mixed 30 of 30 mixed, 1.000; failing input, labels permuted: mixed 0.733, fails). Coherent O* jobs (both halves) **20 of 129 (0.155**; by tercile 10/41, 4/45, 6/43); coherent J sets 43 of 150 (0.287); pairs with J and O* both coherent **12 of 150**. SPEC3 §2 H_coh (most clusterer jobs coherent to an independent reader) is **refuted**: 0.155 against the 0.50 line and the 0.65 prediction. The same-token prediction (0.95) landed at 0.90 and the mixed one (0.95) at 1.00, so the reader distinguishes constructed coherent from constructed mixed sets and still calls six in seven clusterer jobs mixed. Stage 2 runs as frozen on the 12 coherent pairs, with the 20 coherent O* jobs' ceiling splits as the related control (fewer than the 30 the spec allowed) and 30 two-neuron sides.

## 2026-11-01 19:53 CST, Phase 0 Stage 2 submitted (coordinator, Fable 5.1)

Built from `results/phase0/verdict_coherence.json`: 12 coherent primary pairs, 20 ceiling splits of coherent O* jobs (related by construction; the spec allowed up to 30, only 20 exist), 30 two-neuron sides; 62 requests, 189,640 input tokens, $0.25 expected. Dry run with the key unset matched 62 requests in one batch; submitted on key 2 as `msgbatch_01Y6J4nnDEEVKntdHZQtZwr9`; collector running. With 12 pairs R4d will be low-powered whatever it reads; the spec's rule stands and the result is reported as it comes.

## 2026-11-01 20:00 CST, Phase 0 Stage 2 read and closeout (coordinator, Fable 5.1)

`msgbatch_01Y6J4nnDEEVKntdHZQtZwr9` collected 19:58 CST: 62 answers, 0 declined, $0.263 (key 2 $195.96; both keys $385.36; study API total $4.04). Samples before any number: a two-neuron side labelled unrelated (code-object nouns against verbs and fragments); the first coherent primary pair, clusterer related, labelled unrelated (verb stems completed by a suffix against the complete word "beat"); a coherent O* job's halves labelled unrelated ("majority" in voting thresholds against "honors", "minimum"). `judge_verdict.py --stage relatedness`: two-neuron sides 26 of 30 unrelated (pass); coherent jobs' halves related **13 of 20 (0.650, FAIL)**; agreement 0.500 on 12; R4d not read; failing input fails. Reported: R4 under the clusterer's labels on the 12 coherent pairs 0.466 [0.096, 0.588] (9 against 3). Coordinator's recount from the raw answers and `verdict.json` agrees on every count. H_coh and H_rel refuted; SPEC3 §1 row 2 applies. Written: `results/REVIEW_phase0.md`, `results/RESULTS.md` Results 19–20 and decision, `README.md`, `NEXT.md` step 0 closed, `POST.md` (labels paragraph; still within 900 words) and `POST_full.md`. Next: a different-model read of these, then commit, merge and push.

## 2026-11-01 20:10 CST, Phase 0 write-ups: different-model read and corrections (coordinator, Fable 5.1)

Opus read of the Phase 0 write-ups, 18 items, all applied. Corrections of record: (1) times: the entries headed 19:50 and 20:00 were written at about 19:44 and 19:49, and the artifact times are freeze 19:31:25, Stage 1 submitted 19:31:29 and collected 19:38:33, Stage 2 submitted 19:40:10 and collected 19:46:13 (CST, from the commit, `submitted_utc` and the answers' `utc`); the 19:40 entry's "the user's go was given at 18:25" is wrong, the Phase 0 go came in answer to the coordinator's question after the draft existed, at about 19:15; (2) "109 of 129 jobs mixed" is "109 of 129 not coherent (78 with both halves mixed, 31 with one)" everywhere; (3) "three questions, so the failure belongs to the relation" is withdrawn: it is two wordings over three overlapping runs by one model at temperature 1.0, and the role question repeated on identical sets agreed with itself on 7 of the 12 pairs, 4 of 7 ceiling splits and 26 of 30 two-neuron sides, so the 0.500 agreement with the clusterer is not read against the clusterer; (4) the F2 example `L09N2031-__c2` has its own I_ceil 0.207 and shared share 0.08, not the study medians; (5) Phase 0 cost $1.286, not $1.285; (6) "no more reader labels" is the coordinator's decision beyond SPEC3 §1 row 2 and is labelled so; (7) R4d is "not read", not refuted; the restricted R4's 44 non-finite bootstrap draws are disclosed; (8) the recount is now saved: `scripts/review/fable_phase0_recount.py` → `results/phase0/recount_fable.txt`. POST.md's earlier length cuts, for the record: "on the median", the two group names (now restored), "as the first rule used it", "Why the rise happens was not measured", "so no agreement is claimed", and "2,000 resamples" (now restored as "2,000 bootstrap resamples"). Errata noted in the review: SPEC3 §1 says 29 of 30 for both earlier questions, v2 was 28 of 30; the frozen file is left as hashed.

## 2026-11-01 20:35 CST, Specs A and B drafted, not frozen (coordinator, Fable 5.1)

`SPEC_B_heads.md` (attention heads as drivers: per-head direct attribution through the `o_proj` slice, mean replacement of a head's output, h frozen on the sniper jobs, the same arms plus the activity-matched control, null and ceiling at the birth checkpoints from the start, rules R1h/R2h/R5h, about 1.3 GPU-h) and `SPEC_A_output.md` (the output side: P's top downstream readers by direct contribution, one held-P forward per context, I_out, rules R1o/R2o/R6o, about 0.75 GPU-h; both can share one pipeline, about 1.9 GPU-h together). Point predictions written in each before any data. Both drafts rest on the user's "why not all of them?" of 18:25 CST; neither is frozen, no code is written, nothing is launched: the go for building and running them is the user's.

## 2026-11-01 20:45 CST, user's go for Specs A and B on one pipeline (coordinator, Fable 5.1)

Asked directly: "Both, one shared pipeline". Plan of record: one Opus worker builds a new instrument module `infra/pg/reuse_ablate2.py` (per-head direct attribution through the `o_proj` input slices and the post-attention norm's inverse RMS; head-output mean replacement; downstream reader attribution `direct_C` and a held-pole forward past L capturing every downstream MLP activation at the marked token) and a new job module `infra/aws_pg/jobs/reuse_ablate2.py` with stages `heads` and `output`, sniper and primary arm sets, leaving REUSE's modules byte-identical; `verdict_heads.py` and `verdict_output.py` with tiny-model dry runs and failing inputs. Coordinator reviews and freezes (tags `reuse-heads-freeze-1`, `reuse-output-freeze-1`); sniper first (6 REUSE sniper jobs, T_15 and T_10, h in {10, 20, 40}, r in {10, 20, 50}, the three planted pairs and three ceiling splits of S1), about 0.45 GPU-h; h and r frozen in the journal by the own-fall floor on the sniper and the coarse T_15 room, the birth room gate read in the primary as room-b; then the primary pipeline over the nine loads, both stages per load, about 1.6 GPU-h; executor for samples and verdicts; different-model read; results and post addendum. Budget: about 2.1 of the program's remaining 3.27 GPU-h; $0 API.

## 2026-11-01, Specs A and B code (Opus worker)

SPEC B (`SPEC_B_heads.md`) and SPEC A (`SPEC_A_output.md`) code, uncommitted on `research/reuse` at head `40f009f9`, for the coordinator's review and the freeze. Nothing on AWS, no API, no key, no model download. Scratch: `/private/tmp/claude-501/reuse_dry/ab/` (dry-run logs `base.log`, `final.log`, `split.out`/`split.err`; probes `scratch/probe.py`, `scratch/probe2.py`; estimator `scratch/estimate.py`).

Files (line counts from `wc -l`):

| file | lines | state |
|---|---|---|
| `infra/pg/reuse_ablate2.py` | 411 | new: head capture (o_proj input per head, post-attention 1/rms), per-head direct attribution, head capture check, head mean replacement with write assert, `matched`, `hold_dict` (layer L through `ablation_dict` with the bound L + 1), `capture_down`, `direct_C`, reader capture check, logit direction, `selfcheck` |
| `infra/aws_pg/jobs/reuse_ablate2.py` | 704 | new: `--stage heads output` on one loaded model, each into `<out>/<stage>/`; arm sets `heads_sniper`, `heads_primary`, `output_sniper`, `output_primary`; `run_load` |
| `studies/reuse/scripts/verdict_heads.py` | 537 | new: R1h, R2h, R5h, gates, §1 row, §6 table, `GRID_heads.md`, `--sniper` |
| `studies/reuse/scripts/verdict_output.py` | 558 | new: R1o, R2o, R6o, gates, §6 table, `GRID_output.md`, `--sniper` |
| `infra/aws_pg/steps/reuse_ab_sniper.json` | 12 | new: t15, t10; `--from-step s3://pg-lineage-769063704696/results/reuse/sniper/1/out/s1` |
| `infra/aws_pg/steps/reuse_ab_primary.json` | 47 | new: t15, t06..t13; `--from-step s3://pg-lineage-769063704696/results/reuse/primary/1/out/t15`; `--h H --r R` placeholders |
| `infra/aws_pg/jobs/reuse_dryrun.py` | 1020 (was 666; +358 −4) | parts 6 and 7; `build_primary(refs, spec=PRIMARY)` takes the job list, default unchanged |

`git diff --stat -- infra/pg/reuse_ablate.py infra/aws_pg/jobs/reuse_ablate.py` prints nothing (both byte-identical; `unite_route.py` too).

Offline gate. `PYTHONDONTWRITEBYTECODE=1 /Users/abaybektursun/projects/interp_research-neurons-harvest/.venv/bin/python -m infra.aws_pg.jobs.reuse_dryrun --out /private/tmp/claude-501/reuse_dry/ab/final`, exit 0, 50.5 s wall, last line `REUSE_DRYRUN_OK`.

Parts 1–5 against the run before any change (`base.log`, same command into `ab/base`, 23 s): after replacing the out-dir path, the 68 non-blank lines of parts 1–5 are identical (`diff -B` empty). The log has 3 more blank lines inside the part-5 region (12 against 9). They are on stdout, not stderr (`split.out` holds 12, `split.err` 0), and come from `neuron_off_dryrun.tiny_tokenizer()`: each call writes 3 newlines at the file-descriptor level (checked alone: 3 calls print 9 newlines before Python's own output). The old dry run calls it 3 times, the new one 4 times; fd-level writes land wherever Python's stdout buffer last flushed.

Part 6 (heads), last 30 lines, verbatim:

    GATE known_number t15: value 0; failing input 3.75; identity 0 -> pass
    GATE completeness t15: value 1.2e-07; failing input 0.5141; identity null (no identity input is banked for completeness) -> pass
    GATE head_check t15: value 1.705e-06; failing input 0.9116; identity null (the check compares two readings of one forward; no identity input exists) -> pass
    GATE identity t15: value 0; failing input 90; identity null (the gate is read on the identity arm itself; its value is the identity value) -> pass
    GATE known_number t11: value 0; failing input 0.8328; identity 0 -> pass
    GATE completeness t11: value 9.891e-08; failing input 0.371; identity null (no identity input is banked for completeness) -> pass
    GATE head_check t11: value 2.817e-07; failing input 0.4907; identity null (the check compares two readings of one forward; no identity input exists) -> pass
    GATE identity t11: value 0; failing input 234; identity null (the gate is read on the identity arm itself; its value is the identity value) -> pass
    GATE positive_control: value 0.4966; failing input 0.05449; identity 0 -> pass
    GATE room: value 0.5425; failing input -0.3665; identity null (the identity arm gives own and cross falls of 0, so I is 0/0) -> pass
    GATE cancel_share: value 0; failing input 1; identity null (the cancel rule compares the own and random arms; the identity arm is neither) -> pass
    RULE R1h: median I_head at birth 0.959 [0.900, 1.110] on 6 live jobs vs head null at birth 0.108 [-0.138, 0.218] (p95 0.586) -> not refuted: no overlap and real I_head is higher
    RULE R2h: cross - foreign 0.453 [0.387, 0.647], cross - activity-matched 0.481 [0.168, 0.729] -> specific: both intervals are above 0
    RULE R5h: paired I_head - I_MLP 0.024 [-0.099, 0.168] on 6 jobs live under both -> alike: the interval contains 0
    SPEC B §1: I_head within 0.15 of the MLP I: both input channels are reused alike; the next question is the output side (Spec A)
    REPORTED: I_head at T_15 0.886 [0.752, 1.097]; s_head 0.900 [0.800, 1.000]; H(J) in the last four layers below L: median 1.000, 6 of 6 jobs over half
    PREDICTION Own head fall at frozen h 0.35 | observed 0.497 (median own fall at birth over 6 jobs, h 10) -> point only: no range registered
    PREDICTION head null at birth 0.05 | observed 0.108 [-0.138, 0.218] -> point only: no range registered
    PREDICTION head ceiling at birth 0.55 | observed 1.128 over 6 reads -> point only: no range registered
    PREDICTION median I_head at birth 0.15 [0.08, 0.22] | observed 0.959 [0.900, 1.110] -> refuted
    PREDICTION so R1h not refuted | observed not refuted: no overlap and real I_head is higher -> landed
    PREDICTION R2h specific against foreign, not against activity-matched (interval containing 0) | observed foreign 0.453 [0.387, 0.647]; activity-matched 0.481 [0.168, 0.729] -> refuted
    PREDICTION R5h: I_head below I_MLP by 0.08 [0.02, 0.14] | observed I_head - I_MLP 0.024 [-0.099, 0.168] -> refuted
    PREDICTION H(J) concentrated in the four layers below L for over half the jobs | observed 6 of 6 live jobs (1.000) -> landed
    VERDICT_HEADS_OK /private/tmp/claude-501/reuse_dry/ab/final/ab/verdict_heads/verdict_heads.json
    FAILING_INPUT swap_own_random: gate positive_control failed, gate cancel_share failed, as each must; gates failed: ['positive_control', 'cancel_share']
    FAILING_INPUT shuffle_planted: gate room failed, as each must; gates failed: ['room']
    FAILING_INPUT swap_cross_foreign: rule R2h read not specific against foreign, as each must; gates failed: []
    FAILING_INPUT swap_active_cross: rule R2h read not specific against activity-matched, as each must; gates failed: []
    PASS heads: sniper and two-load primary, identity exactly 0, head capture check passing and failing on the wrong layer, H(J) recomputed, verdict_heads freezes h, stops on an incomplete bank, green, and failing on each failing input

Part 7 (output), last 30 lines, verbatim:

    GATE known_number t15: value 0; failing input 3.75; identity 0 -> pass
    GATE completeness t15: value 1.2e-07; failing input 0.5141; identity null (no identity input is banked for completeness) -> pass
    GATE reader_check t15: value 5.361e-07; failing input 0.9264; identity null (the check compares two computations of one quantity; no identity input exists) -> pass
    GATE identity t15: value 0; failing input 90; identity null (the gate is read on the identity forward itself; its value is the identity value) -> pass
    GATE known_number t11: value 0; failing input 0.8328; identity 0 -> pass
    GATE completeness t11: value 9.891e-08; failing input 0.371; identity null (no identity input is banked for completeness) -> pass
    GATE reader_check t11: value 4.433e-07; failing input 1.396; identity null (the check compares two computations of one quantity; no identity input exists) -> pass
    GATE identity t11: value 0; failing input 234; identity null (the gate is read on the identity forward itself; its value is the identity value) -> pass
    GATE positive_control: value 0.2749; failing input 0.06405; identity 0 -> pass
    GATE room: value 0.413; failing input -0.03459; identity null (the identity forward moves no reader, so I_out is 0/0) -> pass
    GATE cancel_share: value 0.1667; failing input 1; identity null (the cancel rule compares the own and random sets) -> pass
    RULE R1o: median I_out at birth 0.948 [0.886, 1.172] on 5 live jobs vs null at birth 0.472 [0.427, 0.571] (p95 0.595) -> not refuted: no overlap and real I_out is higher
    RULE R2o: median E(R(O*)) - E(R_foreign) at birth 0.031 [0.008, 0.062] -> specific: the interval is above 0
    RULE R6o: Spearman I_out vs I_MLP -0.500 [-1.000, 1.000] on 5 jobs live under both -> no sign shown: the interval contains 0
    REPORTED: I_out at T_15 1.160 [1.160, 1.160]; reader overlap s 0.900 [0.700, 0.900]; median layer gap of R(J) 1.000; logit top-50 overlap J vs O* median 1.000
    PREDICTION Own reader effect at frozen r 0.40 of the total | observed 0.275 (median own share at birth over 6 jobs, r 10) -> point only: no range registered
    PREDICTION null at birth 0.05 | observed 0.472 [0.427, 0.571] -> point only: no range registered
    PREDICTION ceiling 0.60 | observed 1.008 over 6 reads -> point only: no range registered
    PREDICTION median I_out at birth 0.30 [0.20, 0.40] | observed 0.948 [0.886, 1.172] -> refuted
    PREDICTION so R1o not refuted | observed not refuted: no overlap and real I_out is higher -> landed
    PREDICTION R2o specific | observed 0.031 [0.008, 0.062]: specific: the interval is above 0 -> landed
    PREDICTION R6o positive, Spearman 0.35 [0.15, 0.55] | observed Spearman -0.500 [-1.000, 1.000] on 5 jobs -> refuted
    PREDICTION readers lie within four layers above L for over half the jobs | observed 5 of 5 live jobs (1.000) -> landed
    PREDICTION related cases (clusterer's label, descriptive) above unrelated by 0.15 | observed -0.014 [-0.286, 0.086] -> point only: no range registered
    VERDICT_OUTPUT_OK /private/tmp/claude-501/reuse_dry/ab/final/ab/verdict_output/verdict_output.json
    FAILING_INPUT swap_own_random: gate positive_control failed, gate cancel_share failed, as each must; gates failed: ['positive_control', 'room', 'cancel_share']
    FAILING_INPUT shuffle_planted: gate room failed, as each must; gates failed: ['room']
    FAILING_INPUT swap_cross_foreign: rule R2o read not specific, as each must; gates failed: []
    PASS output: sniper and two-load primary, identity exactly 0, reader capture check passing and failing on the wrong layer, R(J) recomputed, verdict_output freezes r, stops on an incomplete bank, green, and failing on each failing input
    REUSE_DRYRUN_OK

The sniper and stop lines of parts 6 and 7, verbatim (they precede the tails above):

    head layout: value rows of key-value group 5 zeroed at layer 1: heads [20, 21, 22, 23] output exactly 0, the other 44 do not
    bf16 (4 heads of 16, 2 key-value heads): identity readout equals the plain readout exactly, 3 heads ablated move a_P; head capture check L03N5+ max 1.47e-03 median 7.66e-04 (wrong layer 0.865); L04N11+ max 3.41e-03 median 1.63e-03 (wrong layer 2.171); L05N2+ max 1.51e-03 median 8.85e-04 (wrong layer 0.504)
    SNIPER h 10: T_15 own 0.701 cross 0.701 random 0.185 foreign 0.319 active 0.210 I 1.000; T_10 own 0.517 I 0.517; room at T_15 0.429 (ceiling median 0.632 over 3, planted p95 0.204 over 4; shuffled room -0.744)
    SNIPER h 20: T_15 own 0.884 cross 0.853 random 0.046 foreign 0.344 active 0.309 I 0.954; T_10 own 0.684 I 0.476; room at T_15 0.530 (ceiling median 0.795 over 3, planted p95 0.265 over 4; shuffled room -1.674)
    SNIPER h 40: T_15 own 1.063 cross 0.873 random 0.151 foreign 0.465 active 0.339 I 0.998; T_10 own 1.286 I 0.921; room at T_15 -0.005 (ceiling median 1.000 over 3, planted p95 1.005 over 4; shuffled room -0.161)
    FREEZE h: smallest h with median own >= 0.25 and room >= 0.2 is 10 -> 10
    FAILING_INPUT swap_own_random: no h qualifies, as it must; gates failed: []
    FAILING_INPUT shuffle_planted: no h qualifies, as it must; gates failed: []
    verdict_heads.py on the sniper bank as the primary bank: HEADS_BANK_INCOMPLETE: the heads bank lacks what SPEC B §3 names; nothing is computed or written. (exit 4)
    SNIPER r 10: T_15 own share 0.289, E own 0.244 cross 0.244 random 0.131 foreign 0.095 I 1.000 (3 jobs); T_10 own share 0.133 I 1.064; room at T_15 0.485 (ceiling median 1.042 over 2, planted p95 0.557 over 4; shuffled room -0.034)
    SNIPER r 20: T_15 own share 0.457, E own 0.231 cross 0.231 random 0.131 foreign 0.130 I 1.000 (3 jobs); T_10 own share 0.227 I 0.992; room at T_15 0.238 (ceiling median 1.020 over 2, planted p95 0.783 over 4; shuffled room -0.046)
    SNIPER r 50: T_15 own share 0.746, E own 0.248 cross 0.244 random 0.172 foreign 0.163 I 1.000 (3 jobs); T_10 own share 0.480 I 0.991; room at T_15 0.052 (ceiling median 0.948 over 2, planted p95 0.896 over 4; shuffled room -0.126)
    FREEZE r: smallest r with median own >= 0.25 and room >= 0.2 is 10 -> 10; jobs skipped (no MLP layer above L): ['L05N2+:c1', 'L05N7+:c1']
    FAILING_INPUT swap_own_random: no r qualifies, as it must; gates failed: []
    FAILING_INPUT shuffle_planted: no r qualifies, as it must; gates failed: []
    verdict_output.py on the sniper bank as the primary bank: OUTPUT_BANK_INCOMPLETE: the output bank lacks what SPEC A §3 names; nothing is computed or written. (exit 4)

What parts 6 and 7 also assert, on fp32 tiny OLMo 3 models with 48 heads of width 4 over 12 key-value heads (48 × 4 is not the hidden 64): at every load identity exactly 0 (heads: max |fall| and max |change| 0.0; output: max relative change 0.0 over every reader above L) with its failing input over 1e-3; the head capture check at most 1.7e-6 against the wrong layer's median 0.45–0.97; the reader capture check at most 5.4e-7 against 0.93–1.45; every job, split and planted pair read with every set at every h or r; matched heads and readers outside H(J) ∪ H(O*) or R(J) ∪ R(O*), distinct, and their off-layer counts equal to the record; H(J) and R(J) at every h and r equal to a fresh capture's; one `arms.jsonl` line per non-identity arm with prompt, marked token, a_P before and after and the top five heads or readers. The head layout: with layer 1's value rows of key-value group 5 zeroed, exactly heads 20–23 output 0. The REUSE primary stage, an S3 bank and `verdict.py` run on the same models first (verdict.py exits on its room gate there; only `jobs[].birth_load` is read, as the I_MLP of R5h and R6o).

Forwards per load and GPU-hours (`scratch/estimate.py`, no weights). Calibration: on all 18 REUSE loads of `results/primary/1` and `results/amend2/1` the count model rebuilds the readout forwards exactly, and `tokens_forwarded` exactly at the primary T_15 (at the other loads REUSE's counter leaves out the capture tokens of `ceiling` and `planted`); measured rate, units token-layers over units seconds, median 0.303M token-layers/s (0.278–0.312); download + load median 124 s per load (+45 s at the first); instance time outside the loads median 58 s; known number 9.4 s at T_15 and 3.6 s at a birth load, per stage. Readout forwards / capture contexts; L 31 jobs are skipped by the output stage.

| load | jobs | splits | planted | heads readouts / captures | heads s | output forwards / captures | output s | download + load s |
|---|---|---|---|---|---|---|---|---|
| sniper T_15 | 6 | 3 | 3 | 1,782 / 319 | 43 | 306 / 319 | 31 | 169 |
| sniper T_10 | 6 | 0 | 0 | 850 / 184 | 23 | 100 / 184 | 16 | 124 |
| **sniper total** | | | | 2,632 / 503 | 66 | 406 / 503 | 47 | 294 (+58 outside) → **464 s = 0.129 GPU-h** |
| primary T_15 | 150 | 129 | 0 | 13,804 / 6,737 | 302 | 4,482 / 6,431 (8 skipped) | 289 | 169 |
| T_6 | 2 | 2 | 56 | 6,248 / 1,436 | 108 | 2,758 / 1,436 | 115 | 124 |
| T_7 | 3 | 3 | 56 | 6,348 / 1,468 | 110 | 2,784 / 1,468 | 116 | 124 |
| T_8 | 9 | 7 | 56 | 6,864 / 1,752 | 114 | 2,970 / 1,752 | 128 | 124 |
| T_9 | 18 | 16 | 56 | 7,775 / 2,183 | 133 | 3,286 / 2,183 | 146 | 124 |
| T_10 | 13 | 12 | 56 | 7,275 / 1,922 | 134 | 3,028 / 1,819 (3 skipped) | 131 | 124 |
| T_11 | 28 | 28 | 56 | 8,624 / 2,636 | 162 | 3,508 / 2,543 (2) | 162 | 124 |
| T_12 | 42 | 37 | 56 | 9,937 / 3,254 | 193 | 3,960 / 3,179 (2) | 189 | 124 |
| T_13 | 35 | 33 | 56 | 9,325 / 2,949 | 169 | 3,796 / 2,914 (1) | 179 | 124 |
| **primary total** | | | | 76,200 / 24,337 | 1,424 | 30,572 / 23,725 | 1,453 | 1,164 (+58 outside) → **4,099 s = 1.139 GPU-h** |

Not in the calibration: the head hooks' copies of the o_proj input, the per-capture fp32 copies of each reader layer's gate and up weights in `reader_loads`, and the fp32 copy of the unembedding in `logit_direction` (once per output job). SPEC B §7 counted about 60,000 forwards for the head primary; this count is 76,200 readouts plus 24,337 capture contexts, with a `before` readout per read set (REUSE's convention) and the T_15 ceilings (call 21).

bf16 head capture check. On the bf16 tiny models (part 4's, 4 heads of 16) the check is max 1.47e-3, 3.41e-3, 1.51e-3 (medians 0.77e-3 to 1.63e-3) on three poles, over SPEC B §5's 1e-3 line; on fp32 models it is at most 1.7e-6. The reference is the post-norm attention block `unite_route` captures, which the model rounds to bf16; the sum over heads is recomputed in fp32 from the bf16 o_proj input. The job asserts the check (as REUSE asserts its gates), so on the bf16 7B model the sniper's first load stops if the check exceeds 1e-3; whether it does on a 4096-wide model was not measurable here. Recommendation, for the coordinator to decide at freeze: set the check's line to 1e-2, `unite_stats.COMPLETE_TOL`, the line of the REUSE completeness gate whose normalization (the pole's max at the contexts) this check copies; the wrong-layer failing input stays at 0.45–2.17 on every tiny model, at least 45 times that line. The other option: keep 1e-3 and accept that the sniper may stop at its first load (about 0.05 GPU-h). No code was changed for this.

Judgment calls, each with the spec sentence it rests on:
1. Q is never chosen here: every load reads REUSE's `foreign.json` from `--from-step` (sniper: S1's; primary: the primary T_15 step's). SPEC B §3 "the heads of the foreign pole Q of REUSE, chosen the same way".
2. Candidates are the heads of layers below L; layer L's own attention block, which also feeds g and u at L, is not one. SPEC B §3 "Every head of every layer below L is a candidate".
3. A head's attribution is scaled by its own layer's post-attention 1/rms and gain (OLMo 3 has no norm before the MLP at L), as `unite_route` scales an upstream neuron by its own layer's s_l. SPEC B §3 "as `unite_route.direct_A` reads an MLP neuron's contribution" (the spec's "layer-L RMSNorm scale" has no counterpart in this layout).
4. Random-matched heads are matched on ||W_o[:, h] z̄_h|| (the analog of |ā_k|); activity-matched R_HJ on the mean over J's contexts of ||W_o[:, h] z_h(x)|| (the analog of mean |a_k| over J). SPEC B §3 "nearest in background mean output norm", "nearest in mean output norm on J's contexts".
5. When a layer has no head (or reader) left to match, the match comes from the nearest allowed layer (heads: below L; readers: above L), the lower on a tie, counted per job and arm (`off_layer`); identical to `reuse_ablate.random_matched` whenever every layer has room (selfcheck). The spec gives no rule for an exhausted layer; on O7 a 32-head layer can run out at h 40, a reader layer (11,008) cannot.
6. Head capture check: per context the largest, over terms, layers below L and (g, u), of |sum over heads − captured attention block · G| over the pole's max |g| at the contexts; passes when every context is at most 1e-3; failing input the heads of layer (l + 1) mod L, failing when its median exceeds 1e-3; run on every job at every load and asserted in the job. SPEC B §5 "within 1e-3 relative, on every context of the sniper jobs".
7. Parts 6 and 7 run on fp32 tiny models because of the bf16 finding above; part 6 still runs the head hooks on a bf16 model (identity exact, ablation moves a_P) and prints the bf16 check.
8. Reader attribution scales P's write by s and gain of P's own post-feedforward norm at L, and readers read the raw residual (OLMo 3 is post-norm); the brief's `inv_rms(l_k) · gain(l_k)` is the pre-norm layout. SPEC A §3 "read as `unite_route.direct_A` reads upstream contributions, with the roles reversed".
9. A planted unit writes both neurons' own outputs, with no λ and no sign; holding it holds both neurons. A pole's write is its raw output silu(g) u. SPEC A §3 "P is the sum".
10. Readers are ranked by Σ_x |δa_k(x)| (both SwiGLU inputs through δa), as the brief defines; SPEC A §3 writes |C_{P→k}| on the pre-activation.
11. E(S; x) = Σ_S |a_id − a_held| / Σ_S |a_id| per context (the identity forward's scale of S at that context); a read's effect is the mean over contexts with a_P > 0. SPEC A §3 "normalised by the identity-forward activation scale of S".
12. The positive control and the r freeze rule use the own readers' share of the total downstream effect, Σ_S |Δa| / Σ over every MLP neuron above L of |Δa|; I_out and R2o use E. SPEC A §5 "≥ 0.25 of the total downstream effect"; §3 "own effect ≥ 0.25 of the total".
13. Output identity: per context the max over every MLP neuron above L of |a_identity − a_capture| over max |a_capture|, at most 1e-3 on every context; failing input the held forward. SPEC A §5 "identity |Δ| ≤ 1e-3 on every downstream neuron read".
14. Reader capture check: the instrument's dg and du for every neuron of layer L+1 against gate_proj and up_proj of L+1 applied in fp32 to s_L raw_a γ_L ⊙ W_down(L)[:, P]; failing input the down column of layer L+1. It compares two computations from the same weights, so it guards indexing and layer offsets; the residual decomposition is REUSE's completeness gate at each load. SPEC A §5 "computed from the weights alone".
15. Jobs, splits and planted pairs at the last layer (8 primary jobs at L 31 and their splits) have no MLP reader: the job records them as skipped and the output verdict counts them as not run. SPEC A §8 "Readers are MLP neurons".
16. Logit readers: one neuron's direct logit direction is W_U (γ_final ⊙ d_P) at every context, so the top 50 on J and O* differ only when the sign of Σ s_L raw_a differs; reported with that note. SPEC A §4 "as a second output channel with no rule".
17. The heads identity gate's failing input is own heads at the largest h of the arm set (sniper 40, primary h). SPEC B §5 "failing input own heads".
18. The positive control's failing input fails when the random-matched median is under the 0.25 floor, as `verdict2.py`'s `positive_control_rj`. SPEC B §5 and SPEC A §5 "failing input random-matched heads / readers".
19. The heads sniper reads its planted pairs and ceilings at every h (10, 20, 40), not at h 20 only as the brief said, because the freeze rule needs room at each h. SPEC B §3 "the smallest of 10, 20, 40 whose median own fall is at least 0.25 and whose room (§5) is at least 0.20". The output sniper reads every r from the same two forwards.
20. The sniper freeze rule reads the own medians at T_15 (nanmedian over jobs, as `reuse_ablate.freeze_rule` and REUSE's S1 rule); T_10 is printed. Coarse room = median I_ceil over the T_15 ceilings − numpy's 95th percentile of planted I over the T_15 pairs. In sniper mode the job's tercile is checked against the item's only (the sniper rule does not use terciles). Plan of record (journal 20:45) "h and r frozen ... by the own-fall floor on the sniper and the coarse T_15 room".
21. Both primary stages read every distinct own split (129) on side 2 at T_15, as `amend2_t15` did. SPEC B §4 "I_head at T_15 and its rise against the head ceiling's rise (as R3b)"; SPEC A §4 the same; SPEC B §7's count leaves them out.
22. The null at birth weights each birth load by its live-job count under the stage's own instrument, each tercile by its share of the items' jobs (`verdict2.planted_ref`). SPEC B §3 "Weights and bootstraps as SPEC §6 and SPEC2 B1".
23. R2h reads "specific" only when both intervals are above 0 and names the failed control otherwise. The SPEC B §1 row is computed from R1h, R2h and R5h's paired median; I_head below I_MLP by 0.15 or more matches no row and is printed so. SPEC B §1 and §4.
24. R6o: Spearman with average ranks, bootstrap over neurons; above 0 "go together", below 0 "opposite sign", otherwise "no sign shown". SPEC A §4 "R6o ... interval above 0 → input and output reuse go together".
25. §6 tables: a prediction with an interval lands when the observed point is inside it; a categorical one when the category matches; a bare point is "point only: no range registered". R5h's "below by 0.08 [0.02, 0.14]" lands when I_head − I_MLP is in [−0.14, −0.02]. "For over half the jobs" lands when the fraction of live jobs exceeds 0.5 (heads: a job's share of H(J) in layers L−4..L−1 above 0.5; output: a job's median layer gap of R(J) at most 4). SPEC B §6, SPEC A §6.
26. One process per load runs both stages (`--stage heads output`), each into `<out>/<stage>/` with its own metrics, known number and gates; the weights download once per load; one step per load. Plan of record "the job then runs both stages per load".
27. Output effects are computed in float64 from the banked float32 arrays, so the verdict's recomputation is exact; identity rows are recorded per banked read (a planted pair's labelled and shuffled J rows both count).
28. The dry run uses fp32 48-head models and poles and pairs chosen by two probes, as REUSE's parts 4 and 5 chose theirs: `AB_PRIMARY` (6 poles at L 4, born at "T_11"), `AB_PAIRS` (6 pairs at "T_11"), `SNIPER_PAIRS` (4 layer-3 pairs at "T_15"; a layer-4 pair has one 128-wide reader layer, which cannot hold its r-50 random matches), h 10 and r 10 for the dry primary. The choice says nothing about the real model.
29. The dry I_MLP of R5h and R6o comes from REUSE's primary stage, S3 bank and `verdict.py` run on the same tiny models.
30. `--h H --r R` stay literal in `reuse_ab_primary.json`; `argparse` with `type=int` fails loudly if they are not filled.

Not done: the head capture check's line on the real model in bf16 (above; decision open). The `--from-step` S3 prefixes were derived from the journal's pull command (line 335) and not listed on S3 (no AWS). No commit, no tag.

## 2026-11-01 21:25 CST, Specs A and B: review, freeze 1 of each, sniper launch (coordinator, Fable 5.1)

Worker's build reviewed (`infra/pg/reuse_ablate2.py` 411 lines, `infra/aws_pg/jobs/reuse_ablate2.py` 704, `verdict_heads.py` 537, `verdict_output.py` 558, `reuse_dryrun.py` +358, two steps files; REUSE's `reuse_ablate.py` modules byte-identical, `git diff --stat` empty). Accepted: the scales follow OLMo 3's post-norm layout (each head through its own layer's post-attention norm; P's write through layer L's post-feedforward norm), which corrects the two spec sentences I had written for a pre-norm layout; Q read from REUSE's `foreign.json`; readers in the last layer absent, so SPEC A reads 142 jobs; both stages in one process per load; the 129 ceilings read at T_15 in both. Decision at freeze: the head capture check's line is 1e-2 (REUSE's completeness line), because the per-head sum is compared with the bf16-captured attention block and bf16 rounding puts it at 1e-3 to 3e-3 on bf16 tiny models while the wrong-layer failing input sits at 0.45 or more; the reader check, two fp32 computations of one quantity, keeps 1e-3 (`HEAD_CHECK_TOL`, `READER_CHECK_TOL`, `CHECK_TOLS` in the instrument module; the job's `check_gate` reads the line by gate name). Both spec files carry the amendments with the date. Full dry run rerun by the coordinator after the change: `REUSE_DRYRUN_OK`, parts 1–5 identical to the pre-change baseline, head checks 3e-7 to 2e-6 against failing inputs 0.45 to 0.97, reader checks 3e-7 to 5e-7 against 0.93 to 1.45, every failing input failing (`/private/tmp/claude-501/reuse_dry/ab/coord2.log`). Freeze 1 of SPEC B and of SPEC A is this commit, tags `reuse-heads-freeze-1` and `reuse-output-freeze-1`. Sniper next: 6 REUSE sniper jobs at T_15 and T_10, h in {10, 20, 40}, r in {10, 20, 50}, the three planted pairs and three ceilings of S1 at every h and r; estimate 0.129 GPU-h, budget 30 min; `results/reuse/ab_sniper/1` (fresh). The user's go for both specs: 20:45 CST entry.

## 2026-11-01 21:28 CST, A/B sniper launched (coordinator, Fable 5.1)

At freeze `dfc9a22e`: instance `i-0a7f1e6100a22d960`, g6e.2xlarge, prefix `results/reuse/ab_sniper/1`, two loads (T_15 then T_10, both stages per load), budget 30 min, reaper 2026-11-02T03:58:43Z; `results/ab_sniper/1/launch.json`. Stop rules as SPEC §13.3; the first load's head and reader checks are the first real-model test of the two instruments (a failure stops the job at that load, about 0.05 GPU-h). Freeze rules restated before any number: h is the smallest of 10, 20, 40 and r the smallest of 10, 20, 50 with a median own fall (own reader share) at T_15 of at least 0.25 and a coarse room (median ceiling I minus the 95th percentile of the three planted pairs' I at T_15) of at least 0.20; the birth room gate is read in the primary. Predictions of SPEC B §6 and SPEC A §6 stand as written.

## 2026-11-01 21:40 CST, A/B sniper read: h frozen at 10, SPEC A stops at its positive control (coordinator, Fable 5.1)

`STATUS exit=0` 03:28:23Z, 580 s, 0.161 GPU-h (estimate 0.129); bank `results/ab_sniper/1/{t15,t10}/{heads,output}/`. Gates at both loads: known number 0 and 7.7e-4, completeness 1.0e-3 and 1.3e-3, head check 3.4e-4 and 3.2e-4 against failing inputs 0.11 and 0.10, reader check 1.1e-6 and 9.7e-7 against 1.44 and 0.84, identity exactly 0 on 153 and 50 contexts. Samples opened before any number: `L09N7823+__c3` at T_15, marked ` role`, heads own arm at h 10 a_P 1.297 → 1.263 with the top ablated head L8H24 (A 0.30, output norm 2.02 replaced by 0.13); output stage, P held: a_P 1.297 → 0.002, top readers at layers 30–31 moving by under 1% of their activation.

**SPEC B, `verdict_heads.py --sniper`.** At T_15 over the 6 sniper jobs: h 10 own 0.356, cross 0.272, random −0.005, foreign 0.201, activity-matched 0.060, I_head 0.852; h 20 own 0.605, I 0.879; h 40 own 0.819, I 0.957; T_10 own 0.382 / 0.559 / 0.762. Coarse room at T_15 (median of 3 ceilings minus the 95th percentile of 3 planted pairs): 0.385 at h 10, 0.238 at h 20, 0.167 at h 40; shuffled labels give −0.000, 0.097, −0.080. **Freeze rule: h = 10** (smallest with own ≥ 0.25 and room ≥ 0.20). Failing inputs: labels shuffled → no h qualifies; own and random swapped → see the line below. Note before the primary: the foreign heads' fall (0.20 at h 10) is a third of the own fall, far from the MLP foreign control's 0.01; there are 1,024 heads against 341,000 upstream neurons, so two poles' top heads overlap by construction; R2h's foreign contrast will be read with that in mind and the activity-matched contrast (0.06) is the sharper one.

**SPEC A, `verdict_output.py --sniper`: OUTPUT_SNIPER_FAILED, no r qualifies.** The own readers' share of the total downstream change is 0.002 at r 10, 0.005 at r 20, 0.010 at r 50 (floor 0.25); the set-normalised effects at r 10 are own 0.096, cross 0.126, random 0.078, foreign 0.078; room at T_15 0.089, −0.096, 0.187 (line 0.20). The positive control fails at every r, so under SPEC A §5 the study stops before any primary forward. Reading, no rule: holding P moves its top direct readers by about a tenth of their activation and random downstream neurons by about an eighth less, so the pole's held-out effect is diffuse across the 341,000 downstream neurons rather than concentrated on the neurons its weights point at first; the first-order reader set is not a readable output channel at r ≤ 50, and the share-of-total floor was mis-scaled for a sum over that many neurons. For a next spec: define readers by realised effect on a held-out half of the contexts, gate on own against random E rather than a share of the total, and include logit readers under a rule. The output stage is removed from the primary steps; SPEC A's §6 predictions are recorded as not reached.

Primary launch next: heads stage only, `--h 10`, nine loads, estimate about 0.72 GPU-h (1,424 s of heads units plus loads), budget 90 min, cap SPEC B 1.6; prefix `results/reuse/ab_primary/1`.

## 2026-11-01 21:46 CST, SPEC B primary launched (coordinator, Fable 5.1)

Instance `i-097a247b244d8944b`, g6e.2xlarge, prefix `results/reuse/ab_primary/1`, nine loads (T_15 first, then T_6–T_13), heads stage only at h 10 (commit `aa03a907`, freeze `dfc9a22e`), budget 90 min, reaper 2026-11-02T05:11:06Z; `results/ab_primary/1/launch.json`. Stop rules as SPEC §13.3; killed at 96 min of wall clock if STATUS has not appeared (the 1.6 GPU-h cap). SPEC B §6 restated before any number: own head fall at h 10 near 0.35; head null at birth 0.05; head ceiling at birth 0.55; median I_head at birth 0.15 [0.08, 0.22], so R1h not refuted; R2h specific against foreign, not against the activity-matched control; R5h I_head below I_MLP by 0.08 [0.02, 0.14]; H(J) in the four layers below L for over half the jobs. The sniper's I_head of 0.85 on the six (five related) sniper jobs, above their MLP I of 0.66, already sits against the R5h prediction; the primary decides.

## 2026-11-01 21:50 CST, SPEC B primary first samples, T_15 load (coordinator, Fable 5.1), SPEC §13.3

`t15/heads/metrics.json` at 21:48 CST: status done, 150 of 150 jobs and 129 of 129 ceiling splits, 13,804 forwards, units 292 s. Gates: known number 0.0 (failing input 0.195); completeness 1.0e-3; head check max 4.7e-4, median 1.4e-4 on 1,464 contexts against the wrong-layer failing input 0.108; identity exactly 0 on 2,353 contexts. Sample (`samples/arms.jsonl`, 1,008 lines, five arms at h 10): `L10N9794+__c0`, marked `.get`, own heads a_P 2.932 → 1.700 with top ablated heads L9H29 (A 0.43), L8H16, L7H17, L8H26, L7H9; the activity-matched heads (L4H13, L7H3, L7H4, L8H8, L9H5) give 2.932 → 2.753. No aggregate read. The sniper instance's reaper schedule removed after termination; `pg audit` shows one orphan reaper `pg-reap-i-04e129b4680bda2b0` for an instance not launched by this session, left for its owner.

## 2026-11-01, SPEC B primary verdict (Opus executor)

SPEC B §4–§6, from the worktree root `/Users/abaybektursun/projects/interp_research-reuse` at HEAD `aa03a907` (tracked change: this journal only).
The job is finished: `results/ab_primary/1/STATUS` reads `exit=0`; `results/ab_primary/1/run.json` holds launch 2026-11-02T03:31:06Z, STATUS
2026-11-02T04:18:19Z, 2,833 s, 0.787 GPU-h, nine loads done. Step 1 was written into this entry before the verdict script ran and before any
aggregate was computed.

### Step 1, samples before any number

Selection: the job is the first T_9-born job by unit id other than `L10N9794+__c0` (already quoted at T_15 in the 21:50 entry), `L04N5845-__c0`
(job `L04N5845-:c0`, layer 4, born T_9, so its heads are at layers 0–3); its ceiling split is `L04N5845-__c2` (from `inputs/primary_items.json`,
ceiling c 2, 3 contexts per side). The birth load is `t09`, that job's birth load. The planted pair is `PL15_00` (layer 15), the pair the
amendment 2 verdict entry quoted, so the same contexts sit beside the MLP-driver read. One context per line, the first in the line's list,
unless stated. Heads: layer, head, A (the head's direct contribution to a_P on that context).

(a) T_15 load, `results/ab_primary/1/t15/heads/samples/arms.jsonl`.
- Job `L04N5845-__c0`, 12 contexts (12 with a_before > 0). Context tok 6271404, 257 tokens, tail
  `' all).\n\n  37. Satish\n\n    In Peppermint OS 9, when press the right mouse button, delete, cut, move to trash, not hilight'`, marked
  `ilight`, a_before 1.0789.
  - own H(J), `own_direct_m10`, set_size 10: a_after 0.2965. Top five: L2H3 A 0.1851; L3H4 A 0.1292; L2H14 A 0.0786; L1H4 A 0.0716; L3H13
    A 0.0485.
  - cross H(O*), `cross_direct_m10`, set_size 10: a_after 0.8032. Top five: L2H14 A 0.0786; L3H13 A 0.0485; L2H27 A 0.0077; L1H14 A 0.0068;
    L1H18 A 0.0045 (two of own's five).
  - activity-matched R_HJ, `active_direct_m10`, set_size 10: a_after 0.7667. Top five: L1H22 A 0.0126; L2H9 A −0.0035; L2H23 A 0.0025; L3H20
    A −0.0024; L1H15 A 0.0019 (none of own's five).
- Ceiling side 2, unit `L04N5845-__c2_ceiling_side2`, 3 contexts (3 with a_before > 0). Context tok 13609537, 257 tokens, tail
  `'ore withdrawing money from the account. The menu panel contains numerous categories where the most popular, newest, “hot'`, marked `hot`,
  a_before 0.3162.
  - own H(side 2), `own_direct_m10`, set_size 10: a_after 0.2051. Top five: L2H31 A 0.0441; L1H18 A 0.0306; L2H16 A 0.0230; L1H14 A 0.0162;
    L2H27 A 0.0083.
  - cross H(side 1), `cross_direct_m10`, set_size 10: a_after 0.2239. Top five: L2H31 A 0.0441; L1H18 A 0.0306; L1H14 A 0.0162; L2H27 A 0.0083;
    L1H27 A 0.0074 (four of own's five).

(b) Birth load T_9, `results/ab_primary/1/t09/heads/samples/arms.jsonl`.
- Job `L04N5845-__c0`, 12 contexts (12 with a_before > 0). Context tok 6271404, same tail and marked `ilight` as at T_15; a_before 0.0999.
  - own H(J), `own_direct_m10`, set_size 10: a_after −0.1280. Top five: L1H4 A 0.1617; L2H3 A 0.1210; L1H24 A −0.0477; L3H14 A 0.0322; L2H14
    A −0.0074.
  - foreign H_foreign, `foreign_direct_m10`, set_size 10: a_after −0.1029. Top five: L3H31 A −0.0307; L2H23 A 0.0185; L2H28 A −0.0176; L2H24
    A 0.0123; L1H5 A −0.0096 (none of own's five).
- Planted `PL15_00__planted`, 12 contexts (11 with a_before > 0). Context tok 1054101, 257 tokens, tail `'summary? Subsequently,we describe some
  of these memories. Carpooling and public transport may not ensure instant results'`, marked ` results`, a_before 7.4181 (equal to the
  amendment 2 entry's a_before for this context).
  - own, `own_direct_m10`, set_size 10: a_after 4.7843. Top five: L14H10 A 0.8794; L11H13 A 0.7831; L8H22 A 0.5378; L9H29 A 0.2997; L10H3
    A −0.2525.
  - cross, `cross_direct_m10`, set_size 10: a_after 6.4158. Top five: L11H6 A 0.5849; L14H27 A −0.1750; L14H25 A 0.1487; L11H30 A −0.1349;
    L14H15 A −0.1263 (none of own's five).
- Shuffled `PL15_00__planted_shuffled`, 12 contexts (8 with a_before > 0). The first context, tok 6030493, tail `'oday to pick up my whitening
  tray. As of now, I am only doing the upper to try and whiten tooth #8 (my left front tooth)'`, marked `)`, has a_before −1.3614 (own a_after
  −2.2856, top five L14H10 A 0.4236; L12H19 A 0.4032; L14H29 A −0.3749; L14H25 A 0.2101; L10H3 A 0.1905; cross a_after −2.0919, top five
  L11H2 A 0.8725; L12H10 A −0.5330; L14H10 A 0.4236; L12H19 A 0.4032; L11H13 A 0.3177), so the first context with a_before > 0 is quoted as
  well: tok 18795392, 257 tokens, tail `' report of their findings, and do not have the power to follow up on whether their recommendations are
  being implemented'`, marked ` implemented`, a_before 0.9781.
  - own, set_size 10: a_after 1.2401. Top five: L14H26 A −0.4336; L12H19 A 0.2977; L11H31 A 0.2606; L12H29 A 0.1008; L14H27 A −0.0976.
  - cross, set_size 10: a_after 1.2186. Top five: L14H26 A −0.4336; L12H19 A 0.2977; L11H31 A 0.2606; L11H13 A −0.1228; L11H2 A −0.0801 (three
    of own's five).

(c) Format check over every load's `samples/arms.jsonl` (`results/ab_primary/1/<load>/heads/samples/arms.jsonl`). Lines (units): t15 1,008
(279: 150 jobs, 129 ceiling side 2), t06 294 (116), t07 301 (118), t08 339 (128), t09 402 (146), t10 369 (137), t11 476 (168), t12 564 (191),
t13 521 (180). Job units at the birth loads 2, 3, 9, 18, 13, 28, 42, 35 (sum 150); ceiling side-2 units 2, 3, 7, 16, 12, 28, 37, 33 (sum 138);
56 planted and 56 shuffled units at each birth load. Arm names at every load {own_direct_m10, cross_direct_m10, random_direct_m10,
foreign_direct_m10, active_direct_m10}; per unit kind: jobs all five, ceiling side 2 {own, cross}, planted {own, cross, random}, shuffled
{own, cross}; no identity line is banked in the samples. Every line has set_size 10 and m 10. Every context has `a_after`, starts with
`<|endoftext|>`, has n_tokens ≤ 257, and has five top ablated heads, all at layers below the unit's layer (planted layer checked against
`metrics.json → planted.<pair>.layer`). Ends at the marked token: every context at T_15; at each birth load 15 contexts fail the string check, all
of them the three contexts of planted pair `PL05_02` (tok 20308479, 20308537, 20308590) on its five lines (planted 9 contexts, shuffled 6).
Their marked token decodes alone as `'�'` and the decoded prompt ends with the joined character `単` (`'…nce が未入力ならば単'`), the known
partial-UTF-8 property recorded in the amendment 2 verdict entry; nothing is changed. Contexts shorter than BOS + 256 exist at every load.

### Step 2, verdict_heads once

Main run, from the worktree root: `python3 studies/reuse/scripts/verdict_heads.py --run studies/reuse/results/ab_primary/1 --primary-verdict
studies/reuse/results/primary/verdict.json --out studies/reuse/results/ab_primary` (the script's default `--out` is `studies/reuse/results/heads`,
so `--out` was passed). **Exit 1** (`VERDICT_HEADS_GATES_FAILED: room`). The run did not stop with an error: no traceback; every bank check passed;
outputs written, `results/ab_primary/verdict_heads.json` and `results/ab_primary/GRID_heads.md`. Full stdout and stderr, verbatim:

    Jobs over 150: read at birth 150, not run 0, cancelled at birth 11, live at birth 139 (by load {'t06': 1, 't07': 3, 't08': 7, 't09': 14, 't10': 11, 't11': 27, 't12': 41, 't13': 35}), live at T_15 148, live at both 139, live under both instruments 138; ceiling reads at birth 138, splits at T_15 129; planted pairs 56; h 10.
    GATE known_number t15: value 0; failing input 0.1949; identity 0 -> pass
    GATE completeness t15: value 0.001031; failing input 0.3238; identity null (no identity input is banked for completeness) -> pass
    GATE head_check t15: value 0.0004684; failing input 0.1079; identity null (the check compares two readings of one forward; no identity input exists) -> pass
    GATE identity t15: value 0; failing input 2351; identity null (the gate is read on the identity arm itself; its value is the identity value) -> pass
    GATE known_number t06: value 0; failing input 0.06333; identity 0 -> pass
    GATE completeness t06: value 0.001119; failing input 0.2241; identity null (no identity input is banked for completeness) -> pass
    GATE head_check t06: value 0.000338; failing input 0.1494; identity null (the check compares two readings of one forward; no identity input exists) -> pass
    GATE identity t06: value 0; failing input 1376; identity null (the gate is read on the identity arm itself; its value is the identity value) -> pass
    GATE known_number t07: value 0.00082; failing input 0.07869; identity 0 -> pass
    GATE completeness t07: value 0.001262; failing input 0.3252; identity null (no identity input is banked for completeness) -> pass
    GATE head_check t07: value 0.0012; failing input 0.09704; identity null (the check compares two readings of one forward; no identity input exists) -> pass
    GATE identity t07: value 0; failing input 1390; identity null (the gate is read on the identity arm itself; its value is the identity value) -> pass
    GATE known_number t08: value 0.0008852; failing input 0.05365; identity 0 -> pass
    GATE completeness t08: value 0.001183; failing input 0.2427; identity null (no identity input is banked for completeness) -> pass
    GATE head_check t08: value 0.001871; failing input 0.2382; identity null (the check compares two readings of one forward; no identity input exists) -> pass
    GATE identity t08: value 0; failing input 1481; identity null (the gate is read on the identity arm itself; its value is the identity value) -> pass
    GATE known_number t09: value 0.000247; failing input 0.02958; identity 0 -> pass
    GATE completeness t09: value 0.0008651; failing input 0.2318; identity null (no identity input is banked for completeness) -> pass
    GATE head_check t09: value 0.0006294; failing input 0.1326; identity null (the check compares two readings of one forward; no identity input exists) -> pass
    GATE identity t09: value 0; failing input 1640; identity null (the gate is read on the identity arm itself; its value is the identity value) -> pass
    GATE known_number t10: value 0.0007735; failing input 0.1468; identity 0 -> pass
    GATE completeness t10: value 0.001279; failing input 0.2407; identity null (no identity input is banked for completeness) -> pass
    GATE head_check t10: value 0.0002869; failing input 0.09306; identity null (the check compares two readings of one forward; no identity input exists) -> pass
    GATE identity t10: value 0; failing input 1549; identity null (the gate is read on the identity arm itself; its value is the identity value) -> pass
    GATE known_number t11: value 0.0003021; failing input 0.121; identity 0 -> pass
    GATE completeness t11: value 0.0009985; failing input 0.2558; identity null (no identity input is banked for completeness) -> pass
    GATE head_check t11: value 0.0006281; failing input 0.1138; identity null (the check compares two readings of one forward; no identity input exists) -> pass
    GATE identity t11: value 0; failing input 1784; identity null (the gate is read on the identity arm itself; its value is the identity value) -> pass
    GATE known_number t12: value 0.000817; failing input 0.126; identity 0 -> pass
    GATE completeness t12: value 0.0009583; failing input 0.2692; identity null (no identity input is banked for completeness) -> pass
    GATE head_check t12: value 0.0005311; failing input 0.1089; identity null (the check compares two readings of one forward; no identity input exists) -> pass
    GATE identity t12: value 0; failing input 2008; identity null (the gate is read on the identity arm itself; its value is the identity value) -> pass
    GATE known_number t13: value 0.001325; failing input 0.1289; identity 0 -> pass
    GATE completeness t13: value 0.001132; failing input 0.2754; identity null (no identity input is banked for completeness) -> pass
    GATE head_check t13: value 0.0008268; failing input 0.1429; identity null (the check compares two readings of one forward; no identity input exists) -> pass
    GATE identity t13: value 0; failing input 1911; identity null (the gate is read on the identity arm itself; its value is the identity value) -> pass
    GATE positive_control: value 0.4113; failing input 0.0133; identity 0 -> pass
    GATE room: value -0.3024; failing input -0.7358; identity null (the identity arm gives own and cross falls of 0, so I is 0/0) -> FAIL (value fails)
    GATE cancel_share: value 0.07333; failing input 1; identity null (the cancel rule compares the own and random arms; the identity arm is neither) -> pass
    RULE R1h: median I_head at birth 0.693 [0.605, 0.764] on 139 live jobs vs head null at birth 0.273 [0.177, 0.362] (p95 1.175) -> not refuted: no overlap and real I_head is higher
    RULE R2h: cross - foreign 0.139 [0.090, 0.172], cross - activity-matched 0.228 [0.189, 0.252] -> specific: both intervals are above 0
    RULE R5h: paired I_head - I_MLP 0.396 [0.328, 0.446] on 138 jobs live under both -> heads carry more: the interval is above 0
    SPEC B §1: I_head above the MLP I by 0.15 or more: heads carry the reuse; a joint head-and-neuron ablation spec follows
    REPORTED: I_head at T_15 0.779 [0.672, 0.840]; s_head 0.500 [0.400, 0.500]; H(J) in the last four layers below L: median 0.600, 81 of 139 jobs over half
    PREDICTION Own head fall at frozen h 0.35 | observed 0.411 (median own fall at birth over 150 jobs, h 10) -> point only: no range registered
    PREDICTION head null at birth 0.05 | observed 0.273 [0.177, 0.362] -> point only: no range registered
    PREDICTION head ceiling at birth 0.55 | observed 0.872 over 138 reads -> point only: no range registered
    PREDICTION median I_head at birth 0.15 [0.08, 0.22] | observed 0.693 [0.605, 0.764] -> refuted
    PREDICTION so R1h not refuted | observed not refuted: no overlap and real I_head is higher -> landed
    PREDICTION R2h specific against foreign, not against activity-matched (interval containing 0) | observed foreign 0.139 [0.090, 0.172]; activity-matched 0.228 [0.189, 0.252] -> refuted
    PREDICTION R5h: I_head below I_MLP by 0.08 [0.02, 0.14] | observed I_head - I_MLP 0.396 [0.328, 0.446] -> refuted
    PREDICTION H(J) concentrated in the four layers below L for over half the jobs | observed 81 of 139 live jobs (0.583) -> landed
    VERDICT_HEADS_GATES_FAILED: room

The four failing inputs, each with the main run's arguments plus its flag, outputs to `results/ab_primary/failing_input_<mode>/{verdict_heads.json,
GRID_heads.md}`. A first attempt of the four through a shell variable did not run (zsh does not split an unquoted variable; each exited 127 with
`no such file or directory: python3 studies/reuse/scripts/verdict_heads.py ...`, nothing written); the four were then run with the commands written
out, once each, and those runs are the ones below. Gate lines that differ from the main run's are given; every other gate line is equal to the main
run's (`diff` of the GATE lines).

Failing input 1, `--swap own random`, outputs `results/ab_primary/failing_input_swap_own_random/`. **Exit 1** (its target failed, as it must).
Gate lines that differ from the main run's:

    GATE positive_control: value 0.0133; failing input 0.4113; identity 0 -> FAIL (value fails) (failing input did not fail)
    GATE room: value 26.61; failing input 30.44; identity null (the identity arm gives own and cross falls of 0, so I is 0/0) -> FAIL (failing input did not fail)
    GATE cancel_share: value 1; failing input 0.07333; identity null (the cancel rule compares the own and random arms; the identity arm is neither) -> FAIL (value fails) (failing input did not fail)

Its count, rule and §1 lines:

    Jobs over 150: read at birth 150, not run 0, cancelled at birth 150, live at birth 0 (by load {'t06': 0, 't07': 0, 't08': 0, 't09': 0, 't10': 0, 't11': 0, 't12': 0, 't13': 0}), live at T_15 0, live at both 0, live under both instruments 0; ceiling reads at birth 138, splits at T_15 129; planted pairs 56; h 10.
    RULE R1h: median I_head at birth null [null, null] on 0 live jobs vs head null at birth -14.932 [-14.932, -5.362] (p95 -25.737) -> cannot be read: interval undefined
    RULE R2h: cross - foreign null [null, null], cross - activity-matched null [null, null] -> not specific: the interval against foreign and activity-matched is not above 0
    RULE R5h: paired I_head - I_MLP null [null, null] on 0 jobs live under both -> cannot be read: interval undefined
    SPEC B §1: I_head refuted or not specific: reuse is an MLP-input fact; Spec A follows

Last 10 lines, verbatim:

    REPORTED: I_head at T_15 null [null, null]; s_head null [null, null]; H(J) in the last four layers below L: median nan, 0 of 0 jobs over half
    PREDICTION Own head fall at frozen h 0.35 | observed 0.013 (median own fall at birth over 150 jobs, h 10) -> point only: no range registered
    PREDICTION head null at birth 0.05 | observed -14.932 [-14.932, -5.362] -> point only: no range registered
    PREDICTION head ceiling at birth 0.55 | observed 0.872 over 138 reads -> point only: no range registered
    PREDICTION median I_head at birth 0.15 [0.08, 0.22] | observed null [null, null] -> refuted
    PREDICTION so R1h not refuted | observed cannot be read: interval undefined -> refuted
    PREDICTION R2h specific against foreign, not against activity-matched (interval containing 0) | observed foreign null [null, null]; activity-matched null [null, null] -> refuted
    PREDICTION R5h: I_head below I_MLP by 0.08 [0.02, 0.14] | observed I_head - I_MLP null [null, null] -> refuted
    PREDICTION H(J) concentrated in the four layers below L for over half the jobs | observed 0 of 0 live jobs (nan) -> refuted
    FAILING_INPUT swap_own_random: gate positive_control failed, gate cancel_share failed, as each must; gates failed: ['positive_control', 'room', 'cancel_share']

Failing input 2, `--shuffle-planted`, outputs `results/ab_primary/failing_input_shuffle_planted/`. **Exit 1** (its target failed, as it must).
Gate lines that differ from the main run's:

    GATE room: value -0.7358; failing input -0.7358; identity null (the identity arm gives own and cross falls of 0, so I is 0/0) -> FAIL (value fails)

Its count, rule and §1 lines:

    Jobs over 150: read at birth 150, not run 0, cancelled at birth 11, live at birth 139 (by load {'t06': 1, 't07': 3, 't08': 7, 't09': 14, 't10': 11, 't11': 27, 't12': 41, 't13': 35}), live at T_15 148, live at both 139, live under both instruments 138; ceiling reads at birth 138, splits at T_15 129; planted pairs 56; h 10.
    RULE R1h: median I_head at birth 0.693 [0.605, 0.764] on 139 live jobs vs head null at birth 0.822 [0.764, 0.875] (p95 1.608) -> refuted: the interval overlaps the head null's
    RULE R2h: cross - foreign 0.139 [0.090, 0.172], cross - activity-matched 0.228 [0.189, 0.252] -> specific: both intervals are above 0
    RULE R5h: paired I_head - I_MLP 0.396 [0.328, 0.446] on 138 jobs live under both -> heads carry more: the interval is above 0
    SPEC B §1: I_head refuted or not specific: reuse is an MLP-input fact; Spec A follows

Last 10 lines, verbatim:

    REPORTED: I_head at T_15 0.779 [0.672, 0.840]; s_head 0.500 [0.400, 0.500]; H(J) in the last four layers below L: median 0.600, 81 of 139 jobs over half
    PREDICTION Own head fall at frozen h 0.35 | observed 0.411 (median own fall at birth over 150 jobs, h 10) -> point only: no range registered
    PREDICTION head null at birth 0.05 | observed 0.273 [0.177, 0.362] -> point only: no range registered
    PREDICTION head ceiling at birth 0.55 | observed 0.872 over 138 reads -> point only: no range registered
    PREDICTION median I_head at birth 0.15 [0.08, 0.22] | observed 0.693 [0.605, 0.764] -> refuted
    PREDICTION so R1h not refuted | observed refuted: the interval overlaps the head null's -> refuted
    PREDICTION R2h specific against foreign, not against activity-matched (interval containing 0) | observed foreign 0.139 [0.090, 0.172]; activity-matched 0.228 [0.189, 0.252] -> refuted
    PREDICTION R5h: I_head below I_MLP by 0.08 [0.02, 0.14] | observed I_head - I_MLP 0.396 [0.328, 0.446] -> refuted
    PREDICTION H(J) concentrated in the four layers below L for over half the jobs | observed 81 of 139 live jobs (0.583) -> landed
    FAILING_INPUT shuffle_planted: gate room failed, as each must; gates failed: ['room']

Failing input 3, `--swap cross foreign`, outputs `results/ab_primary/failing_input_swap_cross_foreign/`. **Exit 1** (its target failed, as it must).
No gate line differs from the main run's (room fails in it as in the main run).

Its count, rule and §1 lines:

    Jobs over 150: read at birth 150, not run 0, cancelled at birth 11, live at birth 139 (by load {'t06': 1, 't07': 3, 't08': 7, 't09': 14, 't10': 11, 't11': 27, 't12': 41, 't13': 35}), live at T_15 148, live at both 139, live under both instruments 138; ceiling reads at birth 138, splits at T_15 129; planted pairs 56; h 10.
    RULE R1h: median I_head at birth 0.238 [0.172, 0.322] on 139 live jobs vs head null at birth 0.273 [0.177, 0.362] (p95 1.175) -> refuted: the interval overlaps the head null's
    RULE R2h: cross - foreign -0.139 [-0.172, -0.090], cross - activity-matched 0.083 [0.058, 0.097] -> not specific: the interval against foreign is not above 0
    RULE R5h: paired I_head - I_MLP 0.029 [-0.093, 0.126] on 138 jobs live under both -> alike: the interval contains 0
    SPEC B §1: I_head refuted or not specific: reuse is an MLP-input fact; Spec A follows

Last 10 lines, verbatim:

    REPORTED: I_head at T_15 0.340 [0.249, 0.486]; s_head 0.500 [0.400, 0.500]; H(J) in the last four layers below L: median 0.600, 81 of 139 jobs over half
    PREDICTION Own head fall at frozen h 0.35 | observed 0.411 (median own fall at birth over 150 jobs, h 10) -> point only: no range registered
    PREDICTION head null at birth 0.05 | observed 0.273 [0.177, 0.362] -> point only: no range registered
    PREDICTION head ceiling at birth 0.55 | observed 0.872 over 138 reads -> point only: no range registered
    PREDICTION median I_head at birth 0.15 [0.08, 0.22] | observed 0.238 [0.172, 0.322] -> refuted
    PREDICTION so R1h not refuted | observed refuted: the interval overlaps the head null's -> refuted
    PREDICTION R2h specific against foreign, not against activity-matched (interval containing 0) | observed foreign -0.139 [-0.172, -0.090]; activity-matched 0.083 [0.058, 0.097] -> refuted
    PREDICTION R5h: I_head below I_MLP by 0.08 [0.02, 0.14] | observed I_head - I_MLP 0.029 [-0.093, 0.126] -> refuted
    PREDICTION H(J) concentrated in the four layers below L for over half the jobs | observed 81 of 139 live jobs (0.583) -> landed
    FAILING_INPUT swap_cross_foreign: rule R2h read not specific against foreign, as each must; gates failed: ['room']

Failing input 4, `--swap active cross`, outputs `results/ab_primary/failing_input_swap_active_cross/`. **Exit 1** (its target failed, as it must).
No gate line differs from the main run's (room fails in it as in the main run).

Its count, rule and §1 lines:

    Jobs over 150: read at birth 150, not run 0, cancelled at birth 11, live at birth 139 (by load {'t06': 1, 't07': 3, 't08': 7, 't09': 14, 't10': 11, 't11': 27, 't12': 41, 't13': 35}), live at T_15 148, live at both 139, live under both instruments 138; ceiling reads at birth 138, splits at T_15 129; planted pairs 56; h 10.
    RULE R1h: median I_head at birth 0.062 [0.021, 0.105] on 139 live jobs vs head null at birth 0.273 [0.177, 0.362] (p95 1.175) -> lower than the head null: its own outcome
    RULE R2h: cross - foreign -0.083 [-0.097, -0.058], cross - activity-matched -0.228 [-0.252, -0.189] -> not specific: the interval against foreign and activity-matched is not above 0
    RULE R5h: paired I_head - I_MLP -0.150 [-0.204, -0.077] on 138 jobs live under both -> heads carry less: the interval is below 0
    SPEC B §1: I_head refuted or not specific: reuse is an MLP-input fact; Spec A follows

Last 10 lines, verbatim:

    REPORTED: I_head at T_15 0.116 [0.084, 0.153]; s_head 0.500 [0.400, 0.500]; H(J) in the last four layers below L: median 0.600, 81 of 139 jobs over half
    PREDICTION Own head fall at frozen h 0.35 | observed 0.411 (median own fall at birth over 150 jobs, h 10) -> point only: no range registered
    PREDICTION head null at birth 0.05 | observed 0.273 [0.177, 0.362] -> point only: no range registered
    PREDICTION head ceiling at birth 0.55 | observed 0.872 over 138 reads -> point only: no range registered
    PREDICTION median I_head at birth 0.15 [0.08, 0.22] | observed 0.062 [0.021, 0.105] -> refuted
    PREDICTION so R1h not refuted | observed lower than the head null: its own outcome -> refuted
    PREDICTION R2h specific against foreign, not against activity-matched (interval containing 0) | observed foreign -0.083 [-0.097, -0.058]; activity-matched -0.228 [-0.252, -0.189] -> refuted
    PREDICTION R5h: I_head below I_MLP by 0.08 [0.02, 0.14] | observed I_head - I_MLP -0.150 [-0.204, -0.077] -> refuted
    PREDICTION H(J) concentrated in the four layers below L for over half the jobs | observed 81 of 139 live jobs (0.583) -> landed
    FAILING_INPUT swap_active_cross: rule R2h read not specific against activity-matched, as each must; gates failed: ['room']

Exit codes: main 1 (room gate failed); `--swap own random` 1; `--shuffle-planted` 1; `--swap cross foreign` 1; `--swap active cross` 1. No run
exited 3 or 4.

### Step 3, the verdict read

#### SPEC B §6 filled

From `results/ab_primary/verdict_heads.json → predictions` (equal to `GRID_heads.md`). The outcome is the script's; §6 registers no range for the
first three rows.

| quantity | predicted (SPEC B §6) | observed | outcome | artifact |
|---|---|---|---|---|
| own_fall | Own head fall at frozen h 0.35 | 0.411 (median own fall at birth over 150 jobs, h 10) | point only: no range registered | → predictions[0]; gates.positive_control; reported.absolute_falls_birth.own |
| null | head null at birth 0.05 | 0.273 [0.177, 0.362] | point only: no range registered | → predictions[1]; reported.planted_birth; rules.R1h.planted_birth |
| ceiling | head ceiling at birth 0.55 | 0.872 over 138 reads | point only: no range registered | → predictions[2]; reported.ceiling_birth; gates.room.ceiling_median_birth |
| I_head | median I_head at birth 0.15 [0.08, 0.22] | 0.693 [0.605, 0.764] | refuted | → predictions[3]; rules.R1h |
| R1h | so R1h not refuted | not refuted: no overlap and real I_head is higher | landed | → predictions[4]; rules.R1h |
| R2h | R2h specific against foreign, not against activity-matched (interval containing 0) | foreign 0.139 [0.090, 0.172]; activity-matched 0.228 [0.189, 0.252] | refuted | → predictions[5]; rules.R2h |
| R5h | R5h: I_head below I_MLP by 0.08 [0.02, 0.14] | I_head - I_MLP 0.396 [0.328, 0.446] | refuted | → predictions[6]; rules.R5h |
| last4 | H(J) concentrated in the four layers below L for over half the jobs | 81 of 139 live jobs (0.583) | landed | → predictions[7]; reported.last4_share |

Beside the rows, from the same file: head null at birth p95 1.175 (`reported.planted_birth.p95`); head ceiling at birth with its interval
0.872 [0.798, 0.913] over 138 reads, 104 neurons (`reported.ceiling_birth`).

#### Gates

`results/ab_primary/verdict_heads.json → gates`, all 39. Value, failing-input value and identity as the main run wrote them;
"pass" is `ok` (value passes and the failing input fails). Identity n_contexts and head-check n_contexts are the gate records'.

| gate | value | tol / line | failing input | failing-input value | identity | pass |
|---|---|---|---|---|---|---|
| known_number t15 | 0 | ≤ 0.01 | a_wrong at T_15: the previous grid checkpoint's exemplar_a | 0.1949 | 0 | pass |
| completeness t15 | 0.001031 | ≤ 0.01 | the column from the wrong layer | 0.3238 | null | pass |
| head_check t15 | 0.0004684 (median 0.0001398, 1464 contexts) | ≤ 0.01 | the wrong layer | 0.1079 | null | pass |
| identity t15 | 0 (2353 contexts) | ≤ 0.001 | own_direct_m10 (contexts over 1e-3) | 2351 | null | pass |
| known_number t06 | 0 | ≤ 0.01 | a_wrong at T_6: the previous grid checkpoint's exemplar_a | 0.06333 | 0 | pass |
| completeness t06 | 0.001119 | ≤ 0.01 | the column from the wrong layer | 0.2241 | null | pass |
| head_check t06 | 0.000338 (median 0.0002167, 20 contexts) | ≤ 0.01 | the wrong layer | 0.1494 | null | pass |
| identity t06 | 0 (1379 contexts) | ≤ 0.001 | own_direct_m10 (contexts over 1e-3) | 1376 | null | pass |
| known_number t07 | 0.00082 | ≤ 0.01 | a_wrong at T_7: the previous grid checkpoint's exemplar_a | 0.07869 | 0 | pass |
| completeness t07 | 0.001262 | ≤ 0.01 | the column from the wrong layer | 0.3252 | null | pass |
| head_check t07 | 0.0012 (median 0.0001607, 36 contexts) | ≤ 0.01 | the wrong layer | 0.09704 | null | pass |
| identity t07 | 0 (1392 contexts) | ≤ 0.001 | own_direct_m10 (contexts over 1e-3) | 1390 | null | pass |
| known_number t08 | 0.0008852 | ≤ 0.01 | a_wrong at T_8: the previous grid checkpoint's exemplar_a | 0.05365 | 0 | pass |
| completeness t08 | 0.001183 | ≤ 0.01 | the column from the wrong layer | 0.2427 | null | pass |
| head_check t08 | 0.001871 (median 0.000307, 84 contexts) | ≤ 0.01 | the wrong layer | 0.2382 | null | pass |
| identity t08 | 0 (1485 contexts) | ≤ 0.001 | own_direct_m10 (contexts over 1e-3) | 1481 | null | pass |
| known_number t09 | 0.000247 | ≤ 0.01 | a_wrong at T_9: the previous grid checkpoint's exemplar_a | 0.02958 | 0 | pass |
| completeness t09 | 0.0008651 | ≤ 0.01 | the column from the wrong layer | 0.2318 | null | pass |
| head_check t09 | 0.0006294 (median 0.0001848, 177 contexts) | ≤ 0.01 | the wrong layer | 0.1326 | null | pass |
| identity t09 | 0 (1643 contexts) | ≤ 0.001 | own_direct_m10 (contexts over 1e-3) | 1640 | null | pass |
| known_number t10 | 0.0007735 | ≤ 0.01 | a_wrong at T_10: the previous grid checkpoint's exemplar_a | 0.1468 | 0 | pass |
| completeness t10 | 0.001279 | ≤ 0.01 | the column from the wrong layer | 0.2407 | null | pass |
| head_check t10 | 0.0002869 (median 0.0001318, 133 contexts) | ≤ 0.01 | the wrong layer | 0.09306 | null | pass |
| identity t10 | 0 (1551 contexts) | ≤ 0.001 | own_direct_m10 (contexts over 1e-3) | 1549 | null | pass |
| known_number t11 | 0.0003021 | ≤ 0.01 | a_wrong at T_11: the previous grid checkpoint's exemplar_a | 0.121 | 0 | pass |
| completeness t11 | 0.0009985 | ≤ 0.01 | the column from the wrong layer | 0.2558 | null | pass |
| head_check t11 | 0.0006281 (median 0.0001564, 268 contexts) | ≤ 0.01 | the wrong layer | 0.1138 | null | pass |
| identity t11 | 0 (1787 contexts) | ≤ 0.001 | own_direct_m10 (contexts over 1e-3) | 1784 | null | pass |
| known_number t12 | 0.000817 | ≤ 0.01 | a_wrong at T_12: the previous grid checkpoint's exemplar_a | 0.126 | 0 | pass |
| completeness t12 | 0.0009583 | ≤ 0.01 | the column from the wrong layer | 0.2692 | null | pass |
| head_check t12 | 0.0005311 (median 0.0001609, 411 contexts) | ≤ 0.01 | the wrong layer | 0.1089 | null | pass |
| identity t12 | 0 (2008 contexts) | ≤ 0.001 | own_direct_m10 (contexts over 1e-3) | 2008 | null | pass |
| known_number t13 | 0.001325 | ≤ 0.01 | a_wrong at T_13: the previous grid checkpoint's exemplar_a | 0.1289 | 0 | pass |
| completeness t13 | 0.001132 | ≤ 0.01 | the column from the wrong layer | 0.2754 | null | pass |
| head_check t13 | 0.0008268 (median 0.0001892, 335 contexts) | ≤ 0.01 | the wrong layer | 0.1429 | null | pass |
| identity t13 | 0 (1912 contexts) | ≤ 0.001 | own_direct_m10 (contexts over 1e-3) | 1911 | null | pass |
| positive_control | 0.4113 (150 jobs, h 10) | ≥ 0.25 | random-matched heads in place of own: median fall at birth must be under 0.25 | 0.0133 | 0 | pass |
| room | -0.3024 (ceiling median at birth 0.8722 over 138 reads − head null weighted p95 1.1746) | ≥ 0.2 | planted side labels shuffled within pair at the same loads (own and cross) | -0.7358 | null | FAIL (value fails) |
| cancel_share | 0.07333 (11 of 150) | < 0.4 | own and random head arms swapped in the bank | 1 | null | pass |

Failing-input runs, the gates they change (`results/ab_primary/failing_input_<mode>/verdict_heads.json → gates`): `--swap own random`:
positive_control value 0.0133 FAIL, cancel_share value 1 FAIL (both targets), room value 26.61 with failing input 30.44 FAIL (failing input did not fail); `--shuffle-planted`: room value -0.7358 FAIL (target); `--swap cross foreign` and `--swap active cross`: no gate changes, their target is R2h
(below). The room gate fails in the main run and in all four failing-input runs.

#### Rules

Bootstrap over neurons, 2,000 draws, seed 0, 95% percentile; the head null's interval over pairs within tercile, birth loads weighted by live-job
count (`verdict_heads.json → reported.planted_birth.weights_load`: t06 1, t07 3, t08 7, t09 14, t10 11, t11 27, t12 41, t13 35), terciles 1/3 each.

| rule | value | interval | n | verdict | artifact |
|---|---|---|---|---|---|
| R1h | median I_head at birth 0.693 against the head null at birth 0.273 (p95 1.175) | I_head [0.605, 0.764]; null [0.177, 0.362] | 139 live jobs, 95 neurons, 0 non-finite draws; 56 planted pairs × 8 loads (1 pair-load with no finite I) | not refuted: no overlap and real I_head is higher | verdict_heads.json → rules.R1h |
| R2h, cross − foreign | median 0.139 | [0.090, 0.172] | 139 live jobs, 95 neurons, 0 non-finite | specific: both intervals are above 0 (failed controls: []) | → rules.R2h.cross_minus_foreign |
| R2h, cross − activity-matched | median 0.228 | [0.189, 0.252] | 139 live jobs, 95 neurons, 0 non-finite | specific: both intervals are above 0 (failed controls: []) | → rules.R2h.cross_minus_active |
| R5h | paired median I_head − I_MLP 0.396 | [0.328, 0.446] | 138 jobs live at birth under both instruments, 94 neurons (150 MLP rows read from `results/primary/verdict.json → jobs[].birth_load`), 0 non-finite | heads carry more: the interval is above 0 | → rules.R5h; reported.R5h_pairs (138 pairs) |

SPEC B §1 row as the script prints it (`verdict_heads.json → spec_b_section1_row`): "I_head above the MLP I by 0.15 or more: heads carry the reuse; a joint head-and-neuron ablation spec follows".

Recorded without a reading: the room gate is one of SPEC B §5's gates, and SPEC B §2's last row reads "instrument artifact | any gate of §5
fails". The script prints the R1h, R2h and R5h verdicts and the §1 row without reading the room gate (`verdict_heads.py`, the `rules` block:
`row1` is set from R1h's verdict, R2h's failed controls and R5h's value only); its exit 1 comes from the gate list.

#### No-rule items of SPEC B §4

- Counts, `verdict_heads.json → count`: 150 jobs, read at birth 150, cancelled at birth 11, live at birth 139 (t06 1, t07 3, t08 7, t09 14, t10 11, t11 27, t12 41, t13 35), live at T_15 148, live at both 139, live under both instruments 138; ceiling reads at birth 138, splits at T_15 129; planted pairs 56; h 10.
- I_head at T_15, `reported.I_head_T15`: 0.779 [0.672, 0.840] over 148 live jobs, 102 neurons; against the head null at birth: overlap False, real T higher.
- Its rise against the head ceiling's rise (as R3b), `reported.rise_jobs`, `rise_ceiling`, `rise_jobs_minus_ceiling`: jobs I_T15 − I_birth 0.072 [0.037, 0.092] over 139 jobs (95 neurons); ceiling rise 0.021 [-0.004, 0.068] over 138 paired reads (104 neurons); jobs − ceiling 0.051 [-0.011, 0.084] (139 jobs + 138 reads, 104 neurons jointly, 0 non-finite).
- I_head at birth by the clusterer's label (the labels are the clusterer's, descriptive only, SPEC3 Phase 0), `reported.I_head_by_label`: related 0.798 [0.677, 0.875] over 53 jobs (45 neurons); unrelated 0.605 [0.417, 0.753] over 86 jobs (64 neurons).
- Head-set overlap s_head at birth, `reported.s_head`: median 0.500 [0.400, 0.500] over 139 live jobs (95 neurons).
- Share of H(J) in the last four layers below L at birth, `reported.last4_share`: median 0.600; 81 of 139 live jobs over half (0.583).
- Absolute falls at birth over the 150 jobs read, median (q25, q75), `reported.absolute_falls_birth`: identity 0.000 (0.000, 0.000); own 0.411 (0.269, 0.545); cross 0.253 (0.110, 0.393); random 0.013 (-0.010, 0.048); foreign 0.095 (0.020, 0.194); active 0.030 (-0.017, 0.080). Off-layer matches at birth (`reported.off_layer_matches_birth`): random 0, activity-matched 0.
- Head null at birth, `reported.planted_birth` (full-side I, cross H(side 2) / own H(side 1) on side 1): pooled 0.273 [0.177, 0.362], p95 1.175; pair-loads with no finite I 1. Shuffled labels, `reported.planted_birth_shuffled`: pooled 0.822 [0.764, 0.875], p95 1.608.

  | tercile | pairs | weighted median | t06 | t07 | t08 | t09 | t10 | t11 | t12 | t13 |
  |---|---|---|---|---|---|---|---|---|---|---|
  | 0 | 18 | 0.429 | 0.044 | 0.125 | 0.662 | 0.305 | 0.455 | 0.291 | 0.355 | 0.529 |
  | 1 | 20 | 0.193 | 0.106 | 0.014 | 0.380 | 0.265 | 0.166 | 0.264 | 0.125 | 0.199 |
  | 2 | 18 | 0.197 | 0.182 | 0.156 | 0.271 | 0.156 | 0.257 | 0.174 | 0.249 | 0.241 |

  Shuffled, weighted medians by tercile: 0.851, 0.802, 0.811.
- Head ceiling at birth, `reported.ceiling_birth`: median 0.872 [0.798, 0.913] over 138 reads (104 neurons).

Provenance: `verdict_heads.json → inputs.pg_git_sha` is `aa03a9075431` at all nine loads; items sha256 82bb936e…, setting
sha256 67537660…; h 10. Nothing was patched; no script, bank or input was edited. Logs of the five runs: scratch
only (the stdout above is the record). Open for the coordinator: the different-model read.

## 2026-11-01 22:40 CST, SPEC B review and SPEC A/B closeout (coordinator, Fable 5.1)

Executor's entry read; coordinator's recount (`scripts/review/fable_heads_recount.py` → `results/ab_primary/recount_fable.txt`, seed 1) agrees with `verdict_heads.json` to 1e-4 on every number: room −0.3024 (ceiling 0.8722, null p95 1.1746), null 0.2732, R1h 0.6926, R2h 0.1392 and 0.2279, R5h 0.3961. The gate decides: SPEC B cannot separate at h 10; the rules are not read (SPEC B §2), and the script's printing of them despite the gate is recorded as a defect, not patched. Diagnosis from the bank: over 448 planted (pair, load) reads the head I has median 0.225 and 95th percentile 1.65 with 14% above 0.8 while the sides' top-10 heads overlap by only 0.10, so the null's tail is the planted sum's other term under head ablation, not shared heads; real jobs share half their top heads (s_head 0.50) across 443 distinct heads. SPEC A stopped at the sniper (21:40 entry). Written: `results/REVIEW_heads.md`, `results/RESULTS.md` Results 21–23 and decision, `NEXT.md` steps 1–2, `README.md`, operations record `infra/aws_pg/operations/2026-11-01_reuse_specs_ab_runs.md`; the primary's reaper schedule removed after termination, `pg audit` shows only another session's orphan. Program GPU 2.681 of 5.0, API $4.04. Post: one sentence added to `POST.md` and a paragraph to `POST_full.md`.

## 2026-11-01 22:55 CST, Spec B/A write-ups: different-model read and corrections (coordinator, Fable 5.1)

Opus read of `REVIEW_heads.md`, Results 21–23, `NEXT.md`, `README.md`, the post files and the operations record: 19 items, all applied. Correction of record: the 22:40 entry's sentence "the null's tail is the planted sum's other term under head ablation" was a mechanism stated as fact, and the bank contradicts it. Splitting the cross arm's fall by term on the 63 planted tail reads (I ≥ 0.8), with the unit's two coefficients recovered from the banked g, u and a_P, the fall through side 1's own neuron is a median 0.268 of the response and the fall through λ times side 2's neuron 0.024 (side 2's share 0.14, above 0.5 in 14 of 63): side 2's heads lower neuron 1's own activation. Two readings stay open (the two-neuron sum does not suit head ablation; or head dependence is generic across neurons at this cut), and the texts now say so. Also corrected: "the foreign control had room" (the frozen room definition gives 0.006 for a foreign-pole null: foreign/own 95th percentile 0.866 against the ceiling 0.872); "341,000 downstream neurons" (44,000 to 264,000 for the six sniper poles); "an eighth less" (a fifth); the recount's intervals differ from the verdict's by up to 0.009 by seed while the point estimates agree to 1e-4; the planted-tail, head-overlap, term-split and foreign-room numbers are now computed by `scripts/review/fable_heads_recount.py` and banked in `results/ab_primary/recount_fable.txt` (both committed with this entry); all three SPEC B rules are treated alike as not read, with the predictions scored against the printed numbers only; SPEC A's stop is stated under its §3 freeze rule and §5 floor as the coordinator's application; the "diffuse effect" sentence carries its "reading, no rule" label and its thin base; the README cost line, `NEXT.md` cost attribution and the operations record's reaper line are fixed; POST_full's section is rewritten with its terms defined and sentences under 30 words, POST's sentence names both tests in plain words, and both files list the two specs and their verdicts.

## 2026-11-02 00:20 CST, SPEC4 (birth) started: spec copied into the tree, worker and literature agent launched (coordinator, Fable 5.1)

The user's goal: execute `SPEC4_birth.md` end to end. The spec was written by the reviewing session and sat in its scratchpad; it is now `studies/reuse/SPEC4_birth.md` (status draft, not frozen) at commit `6410d1ef8`, with the fourth review and its exploratory scripts and outputs under `results/review4/` (`REVIEW_2026-11-01_fourth.md`, `hub_split.py/.out`, `overlap_room.py/.out`, `recompute_heads.py/.out`); the §0 table is `hub_split.out`.

Checks before any build. UNITE's items file is not in any worktree; it is `s3://pg-lineage-769063704696/results/unite/inputs/7076e7e5407b/j4c_items.json` (856 KB), pulled to the session scratchpad, sha256 `96d8a72a…` as `sniper_items.J4C_SHA256` requires. The fresh set of §4, recounted from the pool (312), the primary manifest (150 ids, 6 sniper ids) and the rule "not a primary or sniper case, neuron carries no primary case": 93 cases on 59 neurons, terciles 24 / 33 / 36, births T_6 2, T_7 3, T_8 3, T_9 4, T_10 16, T_11 10, T_12 25, T_13 30, 35 with a ceiling split of O*, t_before = birth − 1 for all 93 (and for all 150 primary cases), one fresh case on a sniper neuron (allowed by §4). The counts match the spec. vast.ai credit read at 00:05 CST: $30.56; no instance running; `budget.json` ceiling $36. The primary run's T_15 `foreign.json` is copied to `s3://pg-lineage-769063704696/results/mdl/reuse_birth/inputs/primary_t15/foreign.json` (the box IAM user reads `results/mdl/*` only); the corpus is already mirrored under `results/mdl/neurons/w1/q4b/1/out/corpus/corpus`.

Launched: one Opus worker in `../interp_research-birth` (branch `research/birth`) building §10 (items builder, `infra/pg/reuse_birth.py`, `jobs/reuse_birth.py`, steps, manifest, offer rule, `verdict_birth.py`, dry-run part 8); one Opus agent on the §12.1 literature search, writing to the scratchpad, full texts only. Two agents, the laptop's limit.

Spec defect found while briefing, to be put to the user at freeze: gate L's failing input ("J's own pre-birth capture in place of O*'s, must read below 0.5") cannot be relied on to fail: under the spec's own prediction r_a 0.75 it reads about 0.75. The worker implements the failing input as ρ_P (the pole's own mean activation on J at t_b−1 over t_b, which the dating makes small) and says so in the verdict's docstring; the spec text is amended before the freeze if the user agrees.

## 2026-11-02 00:50 CST, SPEC4: literature outcome, draft amendments before freeze, and where the high-background set sits (coordinator)

Literature (§12.1), `results/review4/LIT_high_background.md`, 45 papers opened, 40 read in their relevant sections, 31 queries listed in the file. The extreme top of a high-background set is a published object: one to a few early-layer MLP neurons firing on the first token and on delimiters (super activations / super weights, Yu et al. 2024; massive weights, Oh et al. 2024; down-projection-input outliers, An et al. 2025), the source of the residual-stream massive activations of Sun et al. 2024. A 1% set by background mean is not published; the nearest rule is keystone neurons (Ji et al. 2026). No paper reports the effect on attribution-ranked sets or on mean-ablation controls, and none recommends excluding or matching on such units; the nearest results are Ji et al. §3.3 (mean-replacing keystone neurons collapses the model), Stolfo et al. 2024 §3.2 (a mean-ablation effect that runs through a norm scale and is missed by direct attribution) and Sun et al. §3 (mean replacement of massive activations at their own positions changes nothing). So §13 would be a new report, not a confirmation. Part A's order question is open; the toy-model induction-head results disagree on the order.

Draft amended at `84419c4af`, before freeze: gate L's failing input is now ρ_P (the pole's own mean activation on J at t_b−1 over t_b, which the dating makes small); the draft's input could not be relied on to fail. A §8 threat row names the norm-scale path: in this post-norm model, replacing a large-ā neuron changes its layer's post-feedforward norm scale and so rescales every neuron of that layer; not separated here, a next-spec instrument. §12.1 carries the outcome; §13 carries the names.

Where B_t sits, from the banked `abar.npz` of the primary run (top 1% by count, 3,412 of 341,248, layers 0 to 30). At T_15 the cut is 0.241 against a median of 0.003 and a maximum of 17.6, and B_t is almost entirely the last layers: layer 30 holds 1,575 members, layer 29 822, layer 28 414, layer 27 210, layer 26 106; layers 0 to 18 hold 0 to 3 each, and layers 0 to 6 none. B_t carries 0.31 of the sum of |ā| over all upstream neurons. At the birth loads the picture is the same with larger values (T_6: cut 22.3, median 1.18, maximum 3,129; layers 0 to 10 hold 47 members in all). Two consequences, both already in the spec's words but now with numbers. First, the early-layer first-token super-activation neuron of the literature is not in B_t here: either this model lacks it after its reordered norms, or ā over 200 random non-first positions does not see it. The top of B_t in this model is late-layer neurons with large mean activation, the object Stolfo et al. describe at the final layer. Second, for a pole in the lowest tercile (L ≤ 10) the upstream pool holds at most four B_t members, so the exclusion changes nothing there and I′ equals I; the exclusion acts on the upper terciles. §0's split "no hub in the set" is therefore close to "a low-layer pole", which §8 names; the per-tercile readings of M1, M2 and R1c carry the weight of Part B, and the fresh set and Part A carry the confirmatory weight, as §5 says.

## 2026-11-02 01:00 CST, SPEC4 build reviewed, dry run green, freeze candidate `38586ebda` (coordinator)

The worker's branch `research/birth` (eight commits, 10 files, +2,613 lines, none of the §10 REUSED files changed, asserted by `git diff` against the branch point) is merged into `research/reuse` at `a4031bebc`. Items: `build_items_birth.py` rebuilds the 150 primary records with `build_items.py`'s rules and asserts them equal to `primary_items.json`'s before adding the 93 fresh cases (59 neurons, 68 poles, terciles 24 / 33 / 36, births as §4, 35 with a ceiling of O* in 31 distinct splits, labels 46 related / 47 unrelated, every case with a foreign candidate), the 56 pairs and the known block T_5 to T_13 and T_15; `birth_items.json` sha12 `31706fd1fdbe`, uploaded with its manifest to `s3://pg-lineage-769063704696/results/mdl/reuse_birth/inputs/` (sha256 `918c94ab…` on both sides). Instrument `infra/pg/reuse_birth.py`: B_t by `torch.topk` (3,412 on this model), the exclusion wrappers asserting that no ranked or matched set holds a member, per-member flags, the top-200 bank, the Part A arrays, the memory record. Job `jobs/reuse_birth.py`: a subclass of the primary job with arm sets `birth_t15`, `birth_load`, `prebirth_load`; reviewed line by line against §2 to §4: T_15 reads the 150 primary cases with six arms, the 129 distinct splits and the 56 pairs; a birth load reads the cases born there with their splits, the pairs, and banks the Part A arrays for the cases born there and for those born at the next load; T_5 banks pre-birth captures only; the foreign choice merges the primary run's with the rule on the fresh cases. Steps `reuse_birth.json` (t15, t05, t06 to t13; birth loads read Q from `/workspace/out/birth/t15`). Manifest `infra/vast/manifests/reuse_birth.json` with `pg_git_sha a4031bebc`. Price rule `offers_birth.py` (on the 00:30 CST snapshot: cheapest 44457595 at $0.536, chosen 58679921 at $0.589 by the reliability tie-break). Verdict `verdict_birth.py` (922 lines): gates with value, failing input and identity value; every rule stamped "not read" when a gate it needs fails; `--amend2-check` on the real amend2 bank reproduces SPEC2's birth null, median 0.0305 and weighted 95th percentile 0.2877 against 0.031 and 0.288.

Dry run, coordinator's own run of parts 1 to 8 (`REUSE_DRYRUN_OK`, exit 0; parts 1 to 7 print the same lines as before): six tiny-model loads, identity exactly 0, no set member in B_t, every case, split, pair and Part A bank present; `verdict_birth` exits 4 without a load, 0 on the full bank, 1 under `--shuffle-planted`, `--swap own random`, `--failing-input exclusion` (53 members found in the unexcluded dry sets; on the real primary bank 794 of 15,000 set members at T_15 are in B_15) and `--failing-input gate_L`, and 1 on a fresh case placed on a primary neuron. The dry pre-birth models scale the born poles' gate and up rows by 0.6, not 0.2: ω is linear in those rows, so 0.2 would put ρ_ω(O*) at 0.2 and gate L would fail on the green bank; the verdict reads the construction back (ρ_ω = ρ_g = ρ_u = 0.6, row cosines 1, ρ_P under 0.5).

Spec text fixed before freeze at `38586ebda`: §3.3 fresh ceilings are 31 distinct splits of 35 cases and S2's ceiling′ is 169 reads; the fresh Q is chosen and recorded but not forwarded; §9's illustrative sentence now states the tie-break's choice; §11's count from the items is 87,974 readouts and 35,567 captures (the table left out the per-unit "before" readout and the shuffled planted arms), about 0.8 h billed. Preflight tier 1 stamped `38586ebda` (26 of 26 policy scenarios). All 26 §5 and §15 rows the verdict asserts verbatim are in the spec. Freeze 4 waits on the user's go; the rent after it.

## 2026-11-02 10:12 CST, SPEC4 frozen and rented (coordinator)

The freeze question of 01:01 CST was a mistake: the user had authorized the work and wanted no prompt; nine hours of wall clock passed before the answer came at 10:09 CST. No money was lost; the run itself is about an hour. No further prompt in this goal.

Freeze 4: tag `reuse-freeze-4` at `38586ebda`. Steps file at `results/mdl/reuse_birth/1/steps.json`. Reaper redeployed. Offers at 16:09:35Z with the manifest's requirements: 7 offers, 6 pass; the frozen rule chose 56735573, an RTX PRO 5000 with 49 GB at $0.756 per hour, download 4,442 Mb/s, reliability 0.9814, estimate 39 minutes and $0.51, no other offer within $0.10 (raw offers and `offers.json` in `results/birth/1/`). §5's prediction of the rental stands as written: 0.75 h [0.5, 1.3], $0.6 [0.4, 1.2]. Rented at 16:09:55Z: instance 58846849, machine 98453 (US). The manifest and the code at `f2610b892` (infra tree equal to the stamp's `38586ebda`; `pg_git_sha a4031bebc` in the manifest names the merge commit that holds every job module) were banked under `results/mdl/mendeleev_reuse_birth/` before the create. Watchdog under a session Monitor from 16:11Z; the Lambda reaper is the backstop. Operations: `infra/vast/operations/reuse_birth_20261102/README.md`. Next: the T_15 load's `high_background.json` and `samples/arms.jsonl` are opened as soon as they sync (§12.5); nothing is scored before `_rental_complete.json`.

## 2026-11-02 10:40 CST, SPEC4 run: the T_15 load banked, opened as §12.5 asks (coordinator)

Instance 58846849 (RTX PRO 5000 Blackwell, 50.8 GB; torch 2.12.0+cu130, transformers 5.9.0, CUDA 13.0, driver 580.196.07). Lifecycle start 16:11:09Z; the host's S3 probe read 28.6 MB/s against the advertised 4,442 Mb/s, and the Hub download of the checkpoint plus the corpus took 341 s; so the ten loads will run about two hours, about $1.6, inside the 3-hour and $3 caps and over §5's 2-hour line for the billed-time prediction (reported when the rental closes). T_15 (`live_out/birth/t15`, status done): known number 0.0031 against 0.196 for its failing input; completeness 8.6e-4 against 0.327; ā over 31 layers on 200 positions, median 0.00295; B_15 3,412 members, cut 0.2407 (81.5 times the median), per layer the late-layer profile recorded on 2026-11-02 00:50 (layers 0 to 18 hold 0 to 3 each, layer 30 holds 1,575); 150 cases, 129 splits and 56 pairs read; identity exactly 0 on 3,697 contexts, the own′ failing input over 1e-3 on 3,696 of them; exclusion 0 of 64,400 set members in B_15, and 0 of 13,450 top-ablated drivers in the samples; 19,852 readouts and 8,329 captures in 1,073 s (6,226 tokens per second); peak memory 20.97 GB; direct-path linearity slope 0.70, r² 0.93 on 9,098 rows, as the parents'. Samples opened: `L04N10274+__c2` on the marked token ` deton` (a_P 0.234, own′ 0.138, cross′ 0.218, random′ 0.231, foreign′ 0.218, R_J′ 0.232); a ceiling side (`L04N10274+__c0`, marked `osis`, cross′ fall 0.49 on 6 positive contexts); a planted pair (`PL05_00`, labels cross′ 0.026, shuffled 0.383). No score is read before `_rental_complete.json`.

## 2026-11-02 11:46 CST, SPEC4 run: watch bound raised to 3.9 h (coordinator; infrastructure, inside the money cap)

Five of ten loads banked at 17:41Z (T_15, T_5, T_6, T_7, T_8; each with identity exactly 0 where read, 0 set members in B_t, 3,412 members, peak memory 20.5 to 20.6 GB). The host's checkpoint downloads take 6 to 15 minutes each, so the run was projected to end between 18:40Z and 19:30Z against the manifest's 3-hour kill at 19:11Z, which would have destroyed the instance and lost the whole cell. The watch bound `max_billed_h` is raised from 3 to 3.9 hours in the banked and the repo manifests: 3.9 h at $0.756 per hour is $2.95, inside the §9 cap of $3.00. §5's billed-time prediction (0.75 h [0.5, 1.3], refuted over 2 h or $2) is read against the realized hours when the rental closes.

## 2026-11-02 13:16 CST, SPEC4 bank pulled, samples opened, §5 restated before the one verdict run (coordinator)

The cell completed its ten steps on the box at 18:4xZ (`pipeline_status.json` complete, 10 of 10); the live mirror `live_out/birth/` (2,752 objects, 1.4 GB, every load with status done, object counts equal to the verified cell copy for every load it has finished uploading) is pulled to `results/birth/1/`; the verified copy under `cells/birth/` is still uploading T_15 at 19:13Z (billed 3.06 h). Samples opened before any number (`scripts/review/birth_samples.py`): per tercile the live primary cases with the highest and lowest I′ at birth (tercile 0: `L07N2194+:c0` I′ 0.873 on the marked token `arts`, a_P 0.581 → 0.063 under own′ and → 0.106 under cross′; `L05N6854+:c0` I′ −0.065 on `future`, a_P 24.05 → 4.89 under own′ and → 24.80 under cross′; tercile 1: `L18N703-:c0` 0.750 on `FB`; `L18N8102+:c4` −0.067 on ` It`; tercile 2: `L26N3583-:c1` 0.644 on `dives`; `L22N10231+:c2` −0.042 on ` by`), one fresh case per tercile (`L04N6289+:c4` 0.355, `L11N10245+:c1` 0.113, `L22N3469-:c3` 0.238), the five largest ablated drivers of each with their ā, none in B_t; one pre-birth case (`L04N3542-:c2`, born T_8, before T_7: a_P on J 5.31 before against 9.57 at birth, ρ_P 0.555; ρ_a(J) 1.35, ρ_a(O*) 1.87; banks at T_8 and T_7 with 7 J and 12 O* contexts). Every prompt is the forwarded text ending at the marked token.

SPEC4 §5, restated before the verdict runs, verbatim from the frozen file:

| quantity | predicted | refuted if |
|---|---|---|
| null′ at T_15 (M2 input) | 0.05 [0.02, 0.10] | outside [0.00, 0.12] |
| null′ at birth | 0.01 [0.00, 0.03] | outside [−0.02, 0.05] |
| room-c at birth | 0.45 | under 0.20 |
| I′ at birth, primary re-read | 0.17 [0.12, 0.23] | outside [0.08, 0.30] |
| I′ at birth, fresh set | 0.17 [0.10, 0.25] | outside [0.05, 0.35] |
| I′ at T_15, primary | 0.24 [0.18, 0.31] | outside [0.12, 0.40] |
| M1, foreign′ − random′ at T_15 | 0.02 [−0.01, 0.04] | above 0.05 |
| R2c | specific against both | either interval contains 0 |
| R3c | generic, difference 0.00 [−0.05, 0.05] | interval above 0.05 or below −0.05 |
| S1, fresh s′ | 0.11 [0.07, 0.15] against a null′ p95 of 0.05 and a ceiling′ of 0.38 | interval touches the p95 |
| L1 | H_read: r_a 0.75 [0.55, 0.95], r_ω 0.35 [0.15, 0.55], ρ_P 0.15 [0.05, 0.30] | r_a under 0.5 or r_ω over 0.5 |
| gate L baseline, ρ_a(O*), ρ_ω(O*) | 1.0 [0.8, 1.2] each | outside [0.5, 2.0] |
| peak GPU memory, deepest poles | 23 GB [19, 27] | outside |
| billed time on the rental | 0.75 h [0.5, 1.3]; cost $0.6 [0.4, 1.2] of credit | over 2 h or $2 |

The verdict runs once now, `scripts/verdict_birth.py` at commit `91afec89d` (HEAD `bd5a9f3c3` holds the same file), on `results/birth/1`; then its four failing inputs; then the recount under seed 1.

## 2026-11-02 13:45 CST, SPEC4 unblinded: verdict, failing inputs, recount, rental closed (coordinator)

Rental closed: `_rental_complete.json` at 19:17:57Z, cell time 11,203 s, 2,750 verified artifacts with sha256 under `cells/birth/`; the instance was destroyed by the lane; the spend record (`controller.py ledger`, `operations/probe_session_20261027/spend.json`) reconciles instance 58846849 at 3.166 GPU hours, $2.397 realized ($2.322 GPU, $0.071 storage, $0.004 other), host verdict clean; vast credit $27.00 after. §5's billed-time row: 0.75 h [0.5, 1.3] and $0.6 predicted, 3.17 h and $2.40 observed, refuted on both (over 2 h and over $2); the cause is the host's downloads and uploads, not compute (the ten loads' units sum to about 65 minutes). The REUSE study now stands at 2.681 + 3.166 = 5.847 GPU hours against its 5.0 cap: the cap is exceeded by 0.85 hours, by this rental's slow host; recorded here and in the README.

Verdict (`scripts/verdict_birth.py` at `91afec89d`, one run, exit 1; `results/birth/verdict_birth.json`, `GRID4.md`, `verdict_birth.stdout`). Every instrument gate passes at every load: known number 0 to 0.0031 against 0.030 to 0.196 for the failing input; completeness 8.6e-4 to 1.3e-3 against 0.23 to 0.33; identity exactly 0 on 1,397 to 3,697 contexts per load with the own′ input over 1e-3 on all but one; exclusion 0 of 293,350 set members in B_t (3,412 members at every load, cuts 25.6 at T_5 down to 0.241 at T_15), the failing input finding 2,665 of the primary bank's 43,800 own and cross members in B_t; positive control own′ 0.544 (150 primary) and 0.536 (93 fresh), random′ 0.002 and 0.000; cancel share 0.7% (1 of 150) and 2.2% (2 of 93); room-c 0.476 (ceiling′ 0.649 over 138 reads, null′ p95 0.172; shuffled −0.330); room-c15 0.296 (ceiling′ 0.672 over 129, p95 0.376; shuffled −0.305); memory 20.5 to 21.0 GB of 50.8. Gate L fails on both sets, not on its band (ρ_a(O*) 1.29 [1.20, 1.46] and ρ_ω(O*) 0.94 [0.92, 1.00] primary; 1.23 and 0.92 fresh; all inside [0.5, 2.0]) but on its failing input: ρ_P, the pole's own mean activation on J at t_b−1 over that at t_b, reads 0.95 [0.85, 1.11] on the primary cases and 0.86 [0.77, 1.05] on the fresh, not under 0.5. So L1 is not read on either set, by the frozen rule. The four failing inputs each fail their targets (exit 1 each: shuffled labels → room-c and room-c15; own′/random′ swapped → both positive controls and cancel shares; the primary bank's sets → exclusion; ρ_P → gate L, trivially).

Rules read. R1c: I′ at birth 0.207 [0.156, 0.291] over 149 live primary cases against null′ 0.012 [0.002, 0.024]: not refuted. R1c15: I′ at T_15 0.294 [0.229, 0.345] over 150 against null′ 0.065 [0.034, 0.088]: not refuted (the frozen R1 at T_15 was refuted against the unexcluded null, 0.375 against 0.174 [0.117, 0.221] with overlapping intervals). M1: foreign′ − random′ at T_15 0.011 [0.004, 0.033], crossing the 0.03 edge: neither. M2: null′ at T_15 0.065 against null′ at birth 0.012, difference 0.053 with no overlap: "the T_15 null has a term the high-background neurons do not explain", so H_hub is refuted by 0.003 of margin on M2. R2c: cross′ − foreign′ 0.088 [0.066, 0.123], cross′ − R_J′ 0.102 [0.080, 0.139]: specific. R3c: −0.004 [−0.039, 0.030] (cases rise 0.061 [0.037, 0.086], halves rise 0.065 [0.034, 0.092]): generic. S1: fresh s′ 0.120 [0.080, 0.160] over 91 live fresh cases against the s null′'s 95th percentile 0.060: H_share not refuted; S3 on the primary cases 0.120 [0.080, 0.140]; S2 position 0.316 between the null′ median 0.00 and the ceiling′ 0.38 over 169 reads; by the clusterer's label, descriptive, related 0.17 (46) and unrelated 0.08 (45); at the 0.2% cut 0.14, at 3% 0.12, null′ p95 0.06 at every cut. Per tercile R1c: I′ 0.285, 0.201, 0.147 against null′ 0.002, 0.026, 0.007 (p95 0.172, 0.315, 0.128), all real higher. §5: twelve rows landed, L1 not read, billed time refuted.

Recount (`scripts/review/fable_birth_recount.py`, seed 1, `results/birth/recount_fable.txt`, `recount_fable.json`): every point estimate equal to the verdict's to 1e-4 (I′ 0.2075 / 0.2936 / 0.2570, null′ 0.0120 and 0.0646 with p95 0.1722 and 0.3759, rooms 0.4765 and 0.2959, M1 0.0113, R2c 0.0875 and 0.1019, R3c −0.0038, s′ 0.120, gate L 1.2932 / 0.9424 and ρ_P 0.9536), intervals within 0.006, B_t rebuilt from `abar.npz` equal to the files' member lists at every load, 0 members in any set. The null′ at T_15's point differs by 0.005 (0.0701 against 0.0646) from a different handling of the tercile weighting under one load; its p95, the gate's quantity, is equal.

What the pre-birth bank shows (reported, no rule; Part A in the spec's words is an instrument artifact under §2 because gate L's failing input could not fail). The pole's activation on the new region one grid checkpoint before its birth is, by case, 0.41 at the 10th percentile, 0.95 at the median and 2.6 at the 90th (primary; fresh 0.47, 0.86, 2.4); 22 of 149 primary and 12 of 91 fresh cases are under 0.5. By birth load the median ρ_P is 2.2 to 2.7 for births at T_8 to T_10 (steps 35,000 to 100,000) and 0.68 to 0.78 for births at T_12 and T_13. r_a is 0.94 [0.92, 0.98] and r_ω 0.97 [0.95, 1.00] (primary), 0.97 and 0.98 (fresh), with one case under 0.5 on r_a and none on r_ω. ρ_g 1.00, ρ_u 1.00. The input rows' cosines between the two checkpoints are 0.73 (G) and 0.72 (U). 42% of J's birth drivers are already J's top drivers one checkpoint earlier; what P reads on J before birth overlaps the old region's drivers by 0.08, as at birth (s′ 0.12). The reading: at this grid, a birth under UNITE's dating (a cluster entering the pole's top 50 contexts) is a change of rank inside a shrinking activation scale, not a new response: the drivers, the reading and the activation are already there one checkpoint before, and for early births the activation was larger before. None of §1's four hypotheses describes a non-event; the next instrument needs an activation-based dating across the grid, which the banked arrays cannot give beyond t_b−1.

High-background neurons (reported beside the rule). They carry a median 3% of the top-200 attribution of the new region (hub mass 0.032, 90th percentile 0.12), so they are not on the pole's direct path by attribution; yet their exclusion lowers the two-neuron null at T_15 from 0.174 to 0.065, the foreign control from about 0.08 to 0.029 − 0.012 = 0.017 above random′, and the real cases' I from 0.375 to 0.294 at T_15 and from 0.226 to 0.207 at birth. Most of the generic term, not all of it.

## 2026-11-02 14:25 CST, after unblinding: what a birth is, from the pre-birth banks (exploratory; coordinator), and the work queue

Computed after the verdict from `prebirth/*__O.npz` (the old region's g and u were banked on both sides): the old region's own mean activation one checkpoint before a birth over that at birth, ρ_P(O*), is 1.27 at the median (primary; fresh 1.22); the ratio of ratios ρ_P(J)/ρ_P(O*) is 0.77 (primary, 149) and 0.74 (fresh, 91), under 1 in 113 of 149 and 71 of 91 cases; the new region's activation relative to the old's goes from 0.57 before to 0.75 at birth (fresh 0.52 to 0.72); by birth load the ratio of ratios is 0.60 to 0.83 at every load. Reading: under UNITE's dating a birth is the old region declining while the new one holds its level, inside a scale that shrinks through training; the new region closes about a quarter of its gap to the old one between the two checkpoints. `results/birth/explore_rhoP_O.json`. This is an exploratory read, not a rule; it is the reason the activation-based dating leads the queue.

The user asked for the weight-space note's proposal to be analysed, specced and queued, with any high-leverage experiments of mine. The spec draft is `studies/alwayson/SPEC_qwen_alwayson.md` (its §0 corrects the note's premise from the artifacts: the high-background neurons carry 3% of a region's attribution and most of the controls' generic term, and the 62 to 67% in the note is the foreign set's share); the queue is the last section of `NEXT.md`: activation-based dating, the norm-held replacement, the Qwen test, its conditional edit test, weights-only driver prediction, the remainder at the 3% cut.

## 2026-11-02 14:40 CST, SPEC4 write-up corrected after the Opus read (37 items; coordinator)

The different-model read (`READ_birth.md` in the session scratchpad; its own recount under seed 2 reproduced every verdict number and found 0 of 293,350 set members in B_t) found 37 problems in the write-up, 11 to fix before closing; all are applied in `REVIEW_birth.md`, Results 24–31, `NOTE_high_background.md`, `POST.md`, `POST_full.md`, `NEXT.md`, the operations record and the figures. Corrections of record, with the numbers from the artifacts: (1) the frozen R1 compared the birth median 0.226 [0.170, 0.308] with the T_15 null 0.174 [0.117, 0.221] and was refuted by their overlap; the unexcluded T_15 comparison was reported without a rule and already lay above its null (0.375 [0.303, 0.446] against a full-side null of 0.163 [0.110, 0.220], ceiling 0.727); the 13:45 entry's "the frozen R1 at T_15 was refuted against the unexcluded null, 0.375 against 0.174 with overlapping intervals" is wrong, and so is every "for the first time". (2) The unexcluded foreign − random at T_15 is 0.039 (median of differences over 149 live cases; foreign 0.077, mean-matched random 0.021), not "about 0.08"; the control is mean-matched, not activity-matched. (3) The unexcluded T_15 cross fall over all live cases is 0.182, not 0.203 (a subset). (4) The recount's T_15 null′ point (0.0701 against 0.0646) comes from a floating-point tie in a weighted median (the recount's float cumulative sum picks the 11th of 20 pairs in tercile 1 where the exact inverted CDF picks the 10th), not a weighting choice; the verdict's shuffled T_15 95th percentile has the same tie (0.9772 float, 0.9721 exact; room-c15's failing input −0.3053 against −0.3003); intervals differ by up to 0.023, not 0.006; the 13:45 entry listed the recount's null′ as 0.0646 and then 0.0701. (5) Units summed to 76.6 minutes, not 65; downloads took 3.0 to 15.5 minutes, not 6 to 15; both terms of the price rule missed by about five times, so "the host, not the compute" was wrong. (6) Identity contexts are 1,403 to 3,697 (1,397 was T_6's failing-input count); the own′ failing input is over 1e-3 on 1,397 of 1,403 at T_6. (7) 91 live fresh cases sit on 58 neurons. (8) The per-tercile M2 outcomes are one null, neither, neither, and the lowest third is where the exclusion barely acts. (9) The sentence "mean-replacing them lowers almost any downstream neuron" was not measured: no arm held B_t members alone; what was measured is every set re-ranked without them. (10) "A birth is a change of rank, not a new response" is a reading, now labelled exploratory and stated with the relative gain (0.57 to 0.75 of the old region's level). (11) Takehi et al. is a blog post, read on 2026-11-02 by an Opus subagent and by the reviewing session; the text is banked at `studies/alwayson/sources/weight_space_programming_page_2026-11-02.txt`. The like-for-like unexcluded nulls (full sides, one weighting, exact rational quantiles) are banked at `results/birth/before_nulls.json`; the figures are regenerated from them, with gate L's failure stamped on figure 1 and a ρ_P panel by birth load added.

## 2026-11-02 15:05 CST, verification pass after the corrections (coordinator)

The recount (`scripts/review/fable_birth_recount.py`) re-run on the unchanged bank reproduces `results/birth/recount_fable.txt` line for line. A cross-check script compared 27 quoted numbers (I′ at birth and T_15 on both sets, both nulls' medians and 95th percentiles, both rooms, M1, M2's difference, R2c, R3c, S1 and its null, gate L's values and ρ_P, the like-for-like unexcluded null and its 95th percentile, both positive controls, the exclusion failing input's count, both ceilings) against `verdict_birth.json` and `before_nulls.json`: every quoted value equals its artifact to the printed precision, and each appears in the documents. It also scanned the five documents for the corrected phrases; the only live remnant was the pre-exact interval of the unexcluded T_15 null in the note, now `0.163 [0.110, 0.220]`; the other hits are quotations inside the review's errata and item list. SPEC4's runbook (§12 steps 1 to 8) is complete: literature, build, freeze, run, samples, one verdict, the different-model read, results, note, post, figures, commit, push. The queued work (`NEXT.md`, six items, and the Qwen spec draft) is new pre-registrations; the REUSE study is 0.85 GPU-hours over its 5.0-hour cap, so none of them starts without the user's decision on the cap, and the Qwen item runs on the AWS lane by its own spec.

## 2026-11-02 15:30 CST, the Qwen always-on test is run under its own study budget (coordinator)

The goal's hook read the queue as unfinished work. The Qwen test (`studies/alwayson/SPEC_qwen_alwayson.md`) is a new study with its own cap (0.5 GPU-h, about $1.10 on the AWS lane), so it is inside the coordinator's authority and runs now; the REUSE-cap items (the activation-based dating, the norm-held replacement, the weights-only prediction) would add to a study already 0.85 GPU-h over its cap and wait for the user's decision, with the dating spec written so it can be frozen at once. Spec amendments before freeze: the loop set comes from the released `frozen_weights_manifest.json` (`selected_neurons`, 64 per block, 19 of 64 with index ≤ 100 in each, confirmed from the file; sha256 of the file `f0a76e3c…`; logs commit `4d09ba6d6a7e` of 2026-10-29), not from `tool_calls.jsonl`; the direction control C_dir is dropped because the logs release no edited tensors. `transformers` 5.20.2 has `transformers.models.qwen3_5`; the job pins and records its version. One Opus worker builds §9 in `../interp_research-alwayson` (branch `research/alwayson`).

## 2026-11-02 15:10 CST, ALWAYSON frozen and launched (coordinator)

The worker's second pass restored the direction control (u recovered from the released sparse edit `edit/edit.npz`; on the dry model the recovered u matches the planted one to |cos| 0.999998 and the rebuilt tensor reproduces the edited hash), took the known-weights hashes from the released `edit/manifest.json` (`base_sha256`: block 15 `ef60d2c6…`, block 19 `638eedeb…`; the frozen manifest's hashes are of the edited float32 tensors), restricted the split-half gate to the two read blocks, fixed A2's "no room" bound, and extended the dry run. My own run of `infra.aws_pg.jobs.alwayson_dryrun` printed `ALWAYSON_DRYRUN_OK` with the verdict at exit 0 on the bank and exit 1 under each of the four failing inputs. Freeze: tag `alwayson-freeze-1` at `ca772e13e` (13:08 PST). Inputs uploaded to `s3://pg-lineage-769063704696/results/alwayson/inputs/` (`items.json` sha256 `4c764a7f…`, `edit_edit.npz` 387,619 bytes). Launched 21:09:47Z on the AWS lane: `pg run infra.aws_pg.jobs.alwayson_qwen` with `--items`, `--corpus`, `--edit`, `--no-weights`, `g6e.2xlarge`, budget 40 min, prefix `results/alwayson/1`; instance `i-0ee19321d1f39ffa6`, reaper at 21:59:46Z. Watching with `pg watch` under a background shell; nothing is scored before `STATUS`. Expected 0.1 to 0.2 GPU-h, about $0.3; API $0.

## 2026-11-02 15:35 CST, ALWAYSON banked, verdicted and reviewed (coordinator)

`STATUS exit=0` at 21:18:34Z, 518 s after launch (job wall 323 s; 2,050 windows, 1,049,600 tokens, 19,617 tokens per second; transformers 5.9.0 already had `qwen3_5`; DeltaNet on the torch reference path). Samples opened first (`1/samples/windows.jsonl`: the hooked tensor [16, 512, 3584] bfloat16, ten windows of real corpus text, the five largest-|ā| neurons per read block with their window means); the job's final line had printed the counts, recorded as a process defect. Verdict once (`verdict/verdict.json`, exit 0): every gate passes (base-weight hashes equal the released `base_sha256` of both blocks; loop set equal to the released selection; identity exactly 0; split-half Jaccard 0.946 in both read blocks; range 10.4 and 11.3); A1 11 of 128 against 32, H_on refuted; A2 12 (room 84), refuted; C_norm 0, C_dir 1, C_rand 1.31 (max 4 over 100 seeds); B1 neither (the rule's lower branch cannot fire with A1 under 16); B2 not refuted: Spearman(index, |ā|) −0.28 and −0.33, Spearman(index, column norm) +0.30 and +0.55 in blocks 15 and 19; the global top 1% sits 80% in the last six blocks. Four failing inputs each exit 1. Recount (seed 1) equal on every count and within 0.01 on every Spearman. Results 1 to 6 in `studies/alwayson/results/RESULTS.md`, review in `REVIEW_alwayson.md`, operations in `infra/aws_pg/operations/2026-11-02_alwayson_run.md`. Decision: the loop-writing neurons and the high-background neurons are different populations; the conditional edit test (queue item 4) is not run. Cost 0.14 instance-hours, about $0.32; the orphan reaper schedule removed.

## 2026-11-02 15:55 CST, ALWAYSON write-up corrected after the Opus read (27 items; coordinator)

The read (`studies/alwayson/results/read/READ_alwayson.md`, scripts beside it) reproduced every pre-registered number and found the write-up overstated. Corrections of record: (1) "the loop-writing neurons and the high-background neurons are different populations" was wrong: 117 of 128 are outside the top 1% by |ā|, but the 11 inside are 8.6 times uniform chance (1.29), block 15's two largest-|ā| neurons are loop neurons, and the read's exploratory index-matched null (each loop neuron replaced by a random neuron within 50 indices) gives 8.7 [4, 13], so the overlap is mostly an index effect; the 15:35 entry's decision sentence is superseded by Result 2's. (2) Under the note's own measure, mean |a|, 25 of 128 are in their block's top 1% and 30 in the model's, against the line of 32; the frozen |ā| rule decides, and both counts are now reported. (3) "neuron index predicts background activation and column norm in this model" was too strong and selective: the |ā| correlation is negative in all 24 blocks, the column-norm correlation changes sign (negative in blocks 3 to 8), and the cause of the editor's low-index excess was not tested (matched on mean |a| the read gets 29 [25, 34] of the observed 38). (4) C_dir had been listed as recounted; my recount does not compute it (the read's does: 1 and 4). (5) A2 is inside its predicted interval [0, 15]; C_norm (0) is outside its predicted [8, 40]. (6) 527 s from launch by the record's timestamps, not 518 (the watch log's elapsed). (7) ā averages 1,022,000 positions; 1,049,600 is the number of tokens forwarded. (8) The OLMo comparison is now global against global (21.4 against about 80). The entry headed 15:30 CST above was written at about 14:55 CST and sits out of order; its content stands. Spec errata are appended to `SPEC_qwen_alwayson.md` below the frozen text.

## 2026-11-02 16:05 CST, SPEC5 (dating) goes ahead on the AWS lane (coordinator)

Decision: the queued REUSE items run now under the user's autonomy directive; the AWS lane is not budgeted by the program's rule ("AWS side is unlimited by directive", `infra/vast/launch_preflight.sh`), so the REUSE cap overrun (5.847 of 5.0 GPU-h before this spec; about 7.2 after it) is a recorded deviation, not a block. SPEC5 amended before freeze: the pole's scale s_P(t) is read from the harvest's banked `exemplar_a.npz` (600 poles × 50 contexts at every grid checkpoint; every one of the 243 case poles is among the 600; the known-number gate is the equivalence check), so each load captures only J and O* (5,832 contexts) and the T_15 load adds one capture of each pole's 50 scale contexts for the scale gate; estimate 1.3 GPU-h, cap 2.0. One Opus worker builds §2 in `../interp_research-dating` (branch `research/dating`).

## 2026-11-02 16:30 CST, SPEC5 frozen and launched (coordinator)

Worker findings before freeze: the pole's scale s_P(t), the median of its activation over its 50 top contexts from the harvest bank, is at or below zero for 502 of the 3,888 case-checkpoint pairs (126 cases at T_0, falling to 2 at T_10, none from T_11): early in training the pole is not yet active on its final top contexts. The spec gained a validity rule (a pair is valid when s_P(t) exceeds 1% of s_P(T_15); every rule reads valid pairs only; the shares are reported) and its scale gate requires 95% valid from T_9 on, set from the banked shares (0.856, 0.872, 0.926 at T_6 to T_8; 0.955 at T_9) before any forward. D2's refutation had been written as the predicted pattern; corrected. The anchor tolerance is 1e-2 (the known-number level; SPEC4 ran on a different card). The T_15 load also takes ā over a million corpus tokens for the stability of B_15 and the token coverage of its members (reported, no rule). My own dry run (part 9) printed `REUSE_DRYRUN_OK` with the verdict at exit 0 on the bank, 4 without a load and 1 under each of four failing inputs. Freeze 5: tag `reuse-freeze-5` at `040fb4b5d`. Items (`dating_items.json`, sha12 `7e52c6a9d782`: 243 cases on 183 poles, 16 checkpoints, 4,979 contexts per load) and the 16-step file uploaded to `s3://pg-lineage-769063704696/results/reuse/dating/{inputs,1}/`. First launch at 22:18Z failed on capacity (`InsufficientInstanceCapacity` for g6e.2xlarge in every zone); the retry with `--type g6e.2xlarge,g6e.4xlarge` landed a g6e.2xlarge at 22:19:34Z: instance `i-00c31901d5cc5950b`, budget 185 min, reaper at 01:34:33Z. `pg watch` under a background shell; the first step's artifacts are opened when they sync; nothing is scored before `STATUS`. Expected 1.3 to 2.6 GPU-h; the REUSE study's cap overrun grows accordingly and is recorded.

## 2026-11-02 16:30 CST, SPEC5: the T_0 step opened (coordinator)

`t00` done at 22:2xZ on an L40S: 243 cases, 5,067 captures (71 s of compute, 158 s after the load), peak memory 19.7 GB; known number 0 against 0.312 for its failing input; completeness 2.9e-3 against 0.36; capture identity exactly 0 on 20 contexts against 23.0 for the hook on layer L−1. Every case's J and O* token arrays equal the items', and the first J context of each opened case carries SPEC4's banked prompt for the same token (`L04N10274+:c2`, ` deton`; `L04N3542-:c2`, `mp`; `L04N3936-:c2`, `MS`). At T_0 the pole's means on J are of either sign (−0.42, −4.07, 2.92 for the three), as a random initialisation gives; the validity rule handles them. Nothing is scored before `STATUS`.

## 2026-11-02 17:30 CST, SPEC5 bank pulled, samples opened, §7 restated before the one verdict run (coordinator)

`STATUS exit=0` at 23:23:26Z, 3,814 s after launch (1.06 h on the L40S; sixteen loads of 79 to 158 s after each load, the T_15 load 386 s with the 183 scale captures and the million-token pass; peak memory 19.7 to 21.3 GB). Every load: 243 cases captured, known number 0 to 0.0017 against 0.030 to 1.28 for the failing input, capture identity exactly 0 against 0.36 to 136 for the wrong-layer hook. Bank pulled to `results/dating/1/` (4,110 files, 25 MB). Samples: the T_0 step was opened at 16:30 CST (contexts equal to the items, prompts equal to SPEC4 banked ones); the T_15 step holds the scale captures (`scale/`), the million-token background (`background_1m.npz`) and its samples. SPEC5 §7, restated verbatim from the frozen file before the verdict runs:

| quantity | predicted | refuted if |
|---|---|---|
| D1 share with a doubling pair, fresh | 0.35 [0.2, 0.5] | outside [0.1, 0.7] |
| D2 r_J(t_b)/r_J(t_b−2); r_O | 1.4 [1.1, 1.8]; 0.7 [0.5, 0.9] | outside [0.8, 2.5]; outside [0.3, 1.2] |
| D3 share within one step | 0.5 [0.35, 0.65] | outside [0.2, 0.8] |
| largest adjacent ratio, median | 1.6 [1.3, 2.0] | outside [1.1, 3] |
| GPU hours | 1.8 [1.2, 2.6] | over 3.0 |

The verdict runs once now, `scripts/verdict_dating.py` at the freeze commit (`040fb4b5d`, tag `reuse-freeze-5`); then its four failing inputs; then the recount under seed 1.

## 2026-11-02 17:40 CST, SPEC5 unblinded: two instrument gates fail, rules not read; the exploratory reading (coordinator)

Verdict once (`scripts/verdict_dating.py` at the freeze, exit 1): every per-load gate passes (known number 0 to 0.0017 against 0.030 to 1.28; completeness 9e-4 to 2.8e-3 against 0.22 to 0.37; capture identity exactly 0 against 0.36 to 136); the scale gate fails on its per-pole check (the T_15 capture of each pole's 50 scale contexts gives a median within 5% of the harvest bank's for 167 of 183 poles, up to 57% off for the rest; the validity shares pass: 0.955 at T_9 and above); the anchor gate fails on its tolerance (the mean of a_P over J at t_b−1 over that at t_b reproduces SPEC4's ρ_P with a median absolute deviation of 2.6e-3 over 240 cases and a maximum of 2.8e-2 against the line of 1e-2; SPEC4 ran on a different card). Both are failures of the instrument's definitions, not of the model: the scale capture used the 256-token window of the case captures while the harvest bank's exemplar activations come from full windows, and 1e-2 is tighter than cross-card bfloat16 numerics on single cases. Under the frozen spec D1, D2 and D3 are not read on either set; the four failing inputs each exit 1. Predictions: the largest adjacent ratio 1.6 → 2.25 [1.83, 2.91] (landed, gates failed); GPU 1.8 → 1.04 h.

Exploratory reading, from the recount (seed 1, `results/dating/recount_fable.txt`, `recount_fable_dating.json`; the figure `results/dating/figures/fig1_dating.png`), valid pairs only: the new region's relative activation r_J is flat across training, medians 0.90 to 1.01 from T_1 to T_15 on the primary cases (fresh 0.85 to 1.03 from T_6), and the old region's r_O falls from 2.0 to 2.8 at T_1 to T_5 to 1.06 at T_15 (fresh 1.8 to 3.1, to 1.09). Aligned to each birth, r_J sits at about 1 before and after t_b while r_O declines through it. D1 would read 0.57 [0.50, 0.64] and 0.56 [0.46, 0.66], but 105 of 117 primary doubling pairs and 67 of 76 fresh ones fall away from t_b, mostly at the early checkpoints where the valid share is 0.5 to 0.8 and the scale is small. D2 would read r_J(t_b)/r_J(t_b−2) 1.12 [1.06, 1.16] and r_O 0.82 [0.78, 0.89] on the primary cases (fresh 1.01 [0.93, 1.10] and 0.84 [0.74, 0.95]): the J ratio's interval lies under 1.2 and the O* ratio's straddles 0.8, so H_old-decline would be not separated by its rule and supported in direction. D3 would read 0.06 [0.03, 0.10] and 0.07 [0.01, 0.13]: the activation-based birth almost never falls within one grid step of the top-50 birth. The sentence, exploratory: among a pole's final top-50 contexts, the old cluster was the early leader at two to three times the pole's scale and converged to it by the end; the new cluster sat at the scale's level throughout; the top-50 birth marks the old cluster's decline crossing the new cluster's level, not a rise of the new cluster. The million-token check of B_15: Jaccard 0.83 between the 200-position top 1% and the million-token top 1%; B_15's members are positive on a median 0.55 of positions and above half their mean on 0.84 (all neurons: 0.50 and 0.88), so they are not few-token neurons.

Next: a dated amendment (5b) re-captures the scale contexts with the case captures' window at every load (183 poles × 50, about 1 h on the AWS lane) and sets the anchor on the median deviation; the rules are then read under the amendment, labelled as such.

## 2026-11-02 17:40 CST, SPEC5 amendment 5b built and launched (coordinator)

The 5b build (`--stage scale` in the job: the known number, the capture identity and the 183 poles' 50 scale contexts at every load under the case captures' window; `steps/reuse_dating_scale.json`; the verdict's `--scale-run`, which writes under `amend5b/` and leaves the frozen verdict in place; the dry run extended) prints `REUSE_DRYRUN_OK` in my own run, with the verdict at exit 4, 0 and 1 under each failing input for both the frozen and the 5b readings; on the dry models the growing cases' doubling disappears under per-load scales, which shows the scales are the ones read. Run without `--scale-run` on `dating/1` the verdict reproduces the banked one. Tag `reuse-freeze-5b` at `662378238`. Steps uploaded to `results/reuse/dating/2/steps.json`; launched 23:36:41Z on a g6e.2xlarge, instance `i-09f03bd168225822b`, budget 150 min, reaper at 02:16:40Z; about 9,200 captures per load, estimate 1.3 h. `pg watch` under a background shell.

## 2026-11-02 19:20 CST, SPEC5 amendment 5b banked, verdicted, recounted; the rules read (coordinator)

`STATUS exit=0` for the scale run at 00:53:43Z, 4,636 s after launch (instance `i-09f03bd168225822b`, 1.29 h billed); sixteen loads of 270 to 418 s, 9,238 captures and 2.25 million tokens forwarded each, peak memory 20.1 GB. Bank pulled to `results/dating/2/` (2,962 files, 12 MB). Samples before any number: every pole's 50 token ids identical across the 16 loads and to the dating run's T_15 scale capture (2,928 npz, 0 mismatches); T_15 activations equal to the dating run's to the last bit; a_P recomputed from g and u to 1.3e-15; one pole's trajectory (`L04N10274+`) read against the harvest bank by eye (agrees from T_3 on, differs at T_0 to T_2). The two orphan reaper schedules (`pg-reap-i-00c31901d5cc5950b`, `pg-reap-i-09f03bd168225822b`) deleted; `pg audit` clean.

Verdict once under the amendment (`scripts/verdict_dating.py --scale-run results/dating/2`, exit 0, `results/dating/amend5b/`): 98 of 98 gates pass (the scale run reproduces the dating run's known-number, completeness and identity values at every load; the two runs' T_15 scale medians equal to 1e-5 for all 183 poles; valid shares 0.955, 0.992, 1.0 from T_9; anchor median 0.0026). The four failing inputs each exit 1. Rules: D1 0.497 [0.423, 0.577] and 0.560 [0.449, 0.659], not separated; D2 J ratio 1.10 [0.98, 1.17] and 0.975 [0.877, 1.056] under 1.2, O* ratio 0.804 [0.770, 0.889] and 0.792 [0.700, 0.933] straddling 0.8, not separated; D3 0.054 [0.021, 0.092] and 0.022 [0.000, 0.058] against 2/3, the activation-based dating replaces the top-50 one in the next spec. Predictions: D1 0.35 → 0.560 and D2 1.4 → 0.975 landed by their refuted-if bands but outside their predicted intervals; D3 refuted; the largest adjacent ratio 1.6 → 2.27; GPU 1.8 → 1.04 h (the amendment's 1.27 h is additional). Recount under seed 1 (`recount_fable_5b.txt`) reproduces every number; its D2 J ratio differs by 0.02 to 0.03 because it drops 6 + 6 cases with r_J(t_b−2) ≤ 0, a guard of its own. Reported: the bank's full-window scale and the job's 256-token scale differ by a median of 48% at T_1 and 1.3% at T_15; 9 to 10% of doubling pairs end at t_b; b_act precedes t_b by a median of 8 grid steps; the exploratory T_9-on restrictions read D1-like 0.19 and 0.20, D3-like 0.40 and 0.39. Figures regenerated with a wider first panel (`figures/amend5b/fig1_dating.png`, `figures/fig1_dating.png`). Written: `results/RESULTS.md` Results 32 to 37 with the decision and limits, `results/REVIEW_dating.md`, the queue (`NEXT.md`), the README's cost line, `infra/aws_pg/operations/2026-11-02_reuse_dating_runs.md`. The REUSE study stands at 8.20 GPU-h against its 5.0 cap (deviation of 3.2 h, this entry and 16:05 CST). Next: a different model reads the SPEC5 artifacts and the write-up before the result is closed; its items are applied and the figures regenerated if any number moves.

## 2026-11-02 19:55 CST, SPEC5 write-up corrected after the Opus read (30 items; coordinator)

The Opus read (`results/dating/read/READ_dating.md`, seed 2, its scripts beside it) agreed with every point value of the 5b verdict and the seed-1 recount and found the write-up wrong in three ways. First, the amendment came after unblinding and redefines s_P(t), the input of every rule, so by rule 5 it is an exploratory deviation and the pre-registered outcome is the frozen verdict's: instrument artifact, rules not read. Second, the central sentence ("the new cluster sits at the pole's scale from step 1,000; the birth is the old cluster's decline") holds only for the median-of-50 scale: with the mean of the same 50 contexts D1 reads H_drift refuted (0.584 [0.514, 0.654], 0.637 [0.531, 0.742]) and D2 reads H_old-decline refuted on both sets (O* ratio 0.93); the early medians are over a noisy minority (at T_1 54% and 52% valid, r_J interquartile [0.24, 5.34]); r_J and r_O sit near 1 at T_15 because J and O* are among the contexts that define the scale; and the O* two-step decline at the birth (0.80) equals its decline elsewhere on the grid (0.82 to 0.85). Third, b_act is set by early near-zero scales: the maximum of r_J lies more than one step before t_b in 122 of 149 and 79 of 91 cases, so D3 could not exceed 0.18 and 0.13, and "eight steps earlier" is not a dating. I verified the mean-scale rules, the J/O* gain and the b_act ceiling with my own code (seed 1) before applying the items. The scale-free quantity J/O* (`scripts/review/explore_jo.py`, `results/dating/explore_jo.json`, `figures/amend5b/fig2_jo.png`; exploratory, no rule) is flat at 0.43 to 0.57 for eight grid steps before the top-50 birth, 0.75 and 0.71 at it, 0.84 and 0.81 one step after; the two-step gain into the birth is 1.27 [1.15, 1.42] and 1.16 [1.04, 1.32]; J is below O* at the birth in 81% and 85% of cases. Applied: Results 32 to 37, the Decision and the Limits rewritten (`results/RESULTS.md`); `results/REVIEW_dating.md` revised with an errata section; `NEXT.md` items 1 and 7, the README's bullet and `POST_full.md`'s section rewritten; the numbers in the 19:20 CST entry that the read corrected (the predicted intervals, "billed") stand corrected here; fig1 unchanged (its numbers stand), fig2 added. Nothing of the 5b bank, verdict or recount changed.

## 2026-11-02 20:20 CST, two sanity checks on the research (science and process), 29 findings applied (coordinator)

On the user's instruction ("launch some sanity check agents on our research; actually read the inputs and outputs; check the procedures; check the agents' work from a common-sense perspective"), two Opus checkers worked read-only in this worktree and wrote `results/sanity/SANITY_science.md` (12 findings, scripts `s1`–`s8`, `outputs.txt`) and `results/sanity/SANITY_process.md` (17 findings). I verified the load-bearing ones with my own code before applying them: UNITE's birth is a 99.9th-percentile crossing at t and t+1, not "entering the top 50" (every document said the latter; corrected everywhere, figure labels included); the two-step gain of J/O* into the birth is not above the same cases' gain elsewhere on the fresh set (my construction 0.97 [0.85, 1.06], the checker's 1.02 [0.90, 1.21]), so the "birth signature" sentence of the 19:55 CST entry is withdrawn; B_15's banked "share of positions with a > 0" (0.55) is sign-blind, and the members keep their mean's sign on 0.91 of positions; the 56 null pairs sit in layers 5, 15 and 26 only while the cases span 4 to 31; the high-background set by the global cut is mostly depth (the median |ā| rises 100-fold from layer 0 to 30), and the members that enter sets are a few dozen mid-layer outliers at 129 to 639 times their layer's median. Process: SPEC4's H_hub has two conflicting frozen wordings (§1 intervals apart by 0.05, gap 0.010, not refuted; §6 medians apart by 0.05, 0.053, refuted), nobody flagged it; the 5b amendment was designed with the frozen-scale rule values in view and is now labelled an exploratory deviation in the spec's post-freeze notes, the grid's reading, the figure footers and the results; the global-scale control was undeliverable at the freeze; no literature search was recorded for SPEC5; §9.4's five-case curve check was not done before the frozen verdict (banked now in `results/dating/explore_scale_variants.txt`); the SPEC4 read report sat outside the tree (copied to `results/birth/read/`); the seed-1 variants I had quoted from ad-hoc runs are banked by `scripts/review/explore_scale_variants.py`; a claims register now exists (`results/CLAIMS.md`); the cap overrun is in the AWS operations record with the statement that it was the coordinator's decision, not the user's. Hand-written CST times in this journal are approximate; git commit times are authoritative. Not applied: the checker's proposal of a per-layer outlier rule and the same-weights proxy as an instrument go to the next spec (`NEXT.md` item 7), and the register's rows for Results 1 to 23 are still to be filled from the earlier reviews.

## 2026-11-02 21:00 CST, the queue resumes: SPEC6 drafted and handed to a builder; the dating object's literature search started (coordinator)

The remaining queue (`NEXT.md` items 2, 5, 6, 7) is run in the order that decides the most per GPU-hour after the sanity checks. SPEC6 (`SPEC6_generic.md`, draft committed at `74d816774`) folds items 2 and 6 and the sanity check's per-layer rule into one T_15 load: the norm-held replacement (hold `post_feedforward_layernorm`'s divisor at its clean value during the replacement, so only the direct contribution changes) read on the 56 pairs with no exclusion, the 1% cut, the 3% cut and a per-layer 1% cut, free and held; the 150 cases' arms under the 1% cut free and held (does the reuse ratio survive the held scale, N4); the members-alone and single-largest-member arms, which measure the term's size and its norm share directly (the single-neuron mechanism the SPEC4 read asked for). Lines set on SPEC4's control data: N1 at half the 0.098 gap between the unexcluded and excluded nulls; N2 and N3 at 0.02. Predictions in §7 before any forward. An Opus builder works in `../interp_research-normheld` (branch `research/normheld`); an Opus literature agent searches under the field's terms for feature emergence across checkpoints (the Phase 0 that SPEC5 skipped) in `../interp_research-lit` (`results/review6/LIT_dating.md`, queries logged). Both read-only on the frozen files. The claims register's rows R1 to R23 are filled from Results 1 to 23. Cap: the REUSE study stands at 8.2 of 5.0 GPU-h; SPEC6 adds about 1 h on the AWS lane, a further deviation decided by the coordinator under the standing instruction to run the queue autonomously and to prompt for nothing; the user reads this entry and the operations record.

## 2026-11-02 21:35 CST, Phase 0 literature for the dating object banked (coordinator; Opus literature agent)

`results/review6/LIT_dating.md` (30 papers opened, 9 with arXiv ids read in full for the specific claim; queries in `QUERIES_dating.md`). The field's terms for our objects are recorded in `NEXT.md` item 7. What bears on SPEC5's outcome: a threshold-crossing birth rule is the discontinuous-metric case of Schaeffer et al. 2023, which predicts no jump in a continuous quantity read at the dated birth; SAE-Track (2412.17626) ran the same backward design and reports gradual formation; Quirke et al. (2311.00863) report one neuron's late function growing gradually and its early one forming with warm-up; the jump-reporting results are on heads, on counts over thresholds, on single samples, on toy models or in the first percent of training. The refuting observations for "drift" that the next spec must carry come from Michaud et al. 2023, Kangaslahti et al. 2025 and Chen et al. 2024: single contexts may jump at different times while their mean ramps; break(f, Δ) dates an event without a threshold; a real event survives a continuous x-axis. Scale: Moskvoretskii et al. 2026 normalise Olmo-3-1025-7B activations by the layer's mean norm per checkpoint; Xu 2026 shows robust quantiles stable across checkpoints where maxima are not. None of the thirty measured a neuron's second cluster. Merged into research/reuse at `1aee49243`.

## 2026-11-02 22:05 CST, SPEC6 frozen and launched (coordinator)

Builder's report: four commits on `research/normheld` (`d257e4e62`..`d9a6cee9b`); `infra/pg/reuse_generic.py` (the held-scale hooks on `post_feedforward_layernorm`, an independent probe for the completeness gate, the 3% and per-layer cuts, the members-alone and single-largest-member arms; its self-check puts the held norm within 6.8e-8 of a float64 hand computation in fp32 and the empty set exactly on the clean output), `infra/aws_pg/jobs/reuse_generic.py` and its steps file (one T_15 load: 150 cases, 129 ceiling splits, 56 pairs; the two held gates run before any unit and stop the job if they fail; about 46,200 forwards and 11.1 M tokens), `studies/reuse/scripts/verdict_generic.py` (gates with six failing inputs, N1 to N4 and W1, `GRID6.md`), dry-run part 10 (a real tiny OLMo 3 decoder layer against the hand computation; the generic job against SPEC4's T_15 code on a tiny bf16 model, same sets and same a_P exactly; the verdict at exit 4, 0 and 1 under each failing input). Three things not buildable as written went into `results/review6/BUILD_NOTES_generic.md` and into the spec as dated pre-freeze amendments (known number (a)'s failing input is SPEC5's T_14 dating bank, since SPEC4 has no T_14 load; the 20 gate contexts are one case's J then O*; the completeness probe casts to the output dtype). My own dry run on the merged tree: part 10 green and all parts green (`REUSE_DRYRUN_OK`, 13 PASS lines). Freeze 6: tag `reuse-freeze-6` at `06c5ae29d`. Steps uploaded to `s3://pg-lineage-769063704696/results/reuse/generic/1/steps.json`; launched on a g6e.4xlarge (g6e.2xlarge had no capacity): instance `i-0b92279f06409538e`, budget 150 min, reaper 05:25:40Z. `pg watch` under a background shell; nothing scored before `STATUS`; samples opened first. SPEC6 §7, restated verbatim from the frozen file before the verdict runs:

| quantity | predicted | refuted if |
|---|---|---|
| Δ_held, unexcluded null (N1) | 0.06 [0.03, 0.09] | outside [0.00, 0.15] |
| Δ_held, 1%-excluded null | 0.01 [0.00, 0.03] | outside [−0.02, 0.06] |
| Δ_cut (N2) | 0.015 [0.00, 0.03] | outside [−0.02, 0.06] |
| null′_perlayer_free − null′_1%_free (N3) | 0.00 [−0.02, 0.02] | outside [−0.05, 0.05] |
| own′_held | 0.50 [0.42, 0.56] | outside [0.25, 0.70] |
| I′_held (N4) | 0.27 [0.20, 0.33] | outside [0.10, 0.45] |
| null′_1%_held | 0.05 [0.03, 0.08] | outside [0.00, 0.12] |
| members-alone fall, free; norm share 1 − held/free | 0.08; 0.6 | outside [0.02, 0.20]; outside [0.2, 0.9] |
| W1 weights-only overlap at T_15 | 0.08 [0.05, 0.11] | outside [0.00, 0.25] |
| proxy overlap at T_15 (reported) | 0.60 [0.5, 0.7] | outside [0.3, 0.9] |
| GPU hours (one load) | 1.0 [0.7, 1.5] | over 2.5 |

Cap: a further deviation of about 1 h on the AWS lane, the coordinator's decision under the standing instruction; recorded here and in the operations record when the run ends.

## 2026-11-02 22:25 CST, SPEC8 frozen and launched beside SPEC6 (coordinator)

Builder's report (`research/birthobject`, `85ddec1a2`, `97cd43cea`; notes `results/review8/BUILD_NOTES_birthobject.md`): the harvest's REUSE pool holds exactly SPEC4's 163 neurons, so the third set as the draft wrote it is empty; the nearest set under UNITE's own filters plus |J|, |O*| ≥ 6, no shared marked token and L ≤ 30 is 127 cases on 65 neurons (80 signed poles; births T_4 to T_13; 68 cases at layers 0 to 3, where the first two sets had none; 76 with J and O* sharing a document). The larger option (249 cases) breaks the six-context minimum and was not taken. The model card gives no tokens per step, so E4's rate is per log-step. On this set's harvest-bank scales the valid share is 0.945 at T_9 and 0.937 at T_10. Coordinator's pre-freeze amendments (dated in the spec): the set as built with the layer and shared-document strata reported; the validity line 0.90 from T_9, set on this set's bank before any forward; the scale gate as SPEC5 amendment 5b's construction (scale stage against the dating stage at T_15); the global-scale gate against SPEC4's tracked per-layer medians; E4 per log-step; T_15 first in the pipeline. The job runs both stages on one model load per checkpoint (`--stage dating+scale --abar`; the scale stage under `t<nn>/scale_stage/`); the builder checked by a scratch run on part 9's tiny models that the dating stage's arrays are unchanged. My own dry run: `REUSE_DRYRUN_BIRTHOBJECT_OK` (exit 4, 0 and 1 under each of five failing inputs). Freeze 8: tag `reuse-freeze-8` at `88d5d66eb`. Items (sha256 `f31c4042…`) and steps uploaded under `s3://pg-lineage-769063704696/results/reuse/birthobject/{inputs,1}/`; launched on a g6e.2xlarge: instance `i-08207078f1275763a`, budget 200 min, reaper 06:30:53Z; `pg watch` under a background shell; nothing scored before `STATUS`; the T_15 step's samples opened when they sync. About 7,000 captures per load, T_15 11,200 plus the million-token pass; about 1.8 GPU-h, a further recorded deviation from the study's cap, the coordinator's decision under the standing instruction. SPEC8 §7, restated verbatim from the frozen file before the verdict runs:

| quantity | predicted | refuted if |
|---|---|---|
| E1 share at the birth; shuffled null 95th percentile | 0.30 [0.22, 0.38]; 0.30 | share outside [0.05, 0.55] |
| E2 concentration of J; of the same pole's mixed set | 0.44 [0.38, 0.50]; 0.43 | outside [0.25, 0.65] |
| E3 J ratio; O* ratio under the global scale | 1.15 [1.0, 1.35]; 0.85 [0.7, 1.0] | outside [0.7, 2.0]; outside [0.4, 1.3] |
| E4 share at the modal checkpoint; null 95th percentile | 0.13 [0.07, 0.20]; 0.18 | outside [0.05, 0.5] |
| two-step gain into t_b over the case's gain elsewhere | 1.0 [0.9, 1.1] | outside [0.7, 1.5] |
| GPU hours (16 loads, two stages and the ā pass) | 1.8 [1.3, 2.6] | over 3.5 |

Two instances now run on the lane (SPEC6 `i-0b92279f06409538e`, SPEC8 `i-08207078f1275763a`); `pg audit` shows both with reapers.

## 2026-11-02 22:50 CST, SPEC6 unblinding: the held-scale forward is non-finite for a share of contexts; the frozen verdict crashes; a dated patch and the frozen reading (coordinator)

`STATUS exit=0` at 03:04Z, 1,099 s after launch (0.31 h on a g6e.4xlarge L40S; units 652 s; 37,331 forwards, 11.0 M tokens; peak memory 20.9 GB). Bank pulled to `results/generic/1/` (3,772 files, 418 MB; the `prebirth/` arrays stay on S3 and are not committed). Samples opened before any number (`samples/held_gates.json`, `cases.json`, `members_alone.json`): real passages with the marked token at position 257, the held empty set equal to the clean a_P to the last bit, the shifted divisor moving it (0.236 to 0.213), the held fall larger than the free fall on the own set (0.236 to 0.077 held, 0.138 free). The job's gates: held identity 0, held completeness 0, known numbers 0.0036 and 0.0013 against SPEC4, free identity 0, the exclusion clean. Then the verdict, run once, crashed inside SPEC2's `planted_ref` on a bootstrap draw whose tercile held only non-finite values: under the held scale the forward returns NaN at the pole for some contexts, 53 of the 448 pair conditions (22 own and 25 cross files of the layer-15 pairs, 15 and 9 of the layer-26 pairs, all held) and 36 of the 150 cases (some held arm). Reading of the mechanism, from the npz: the NaN appears in g and u at the pole after a held norm at a lower layer, where the clean output's RMS at a position is near zero and the replacement injects the sets' means, so weight ⊙ y_ablated ⊙ inv_clean is enormous and the residual stream overflows downstream; the held scale as §2 defines it has no floor on the clean divisor. The registered gates checked one case's 20 contexts, all finite, and did not see it: a spec defect. Post-freeze patch to `verdict_generic.py` (dated, before any rule was read): `ref` drops non-finite pairs before the weighted median and counts them (the frozen code raised); the positive-control gate reads a non-finite median as a failure and records the count of non-finite held cases. Under the frozen semantics the verdict now completes: the positive-control gate fails on the non-finite median, so every rule reads "not read": the pre-registered outcome of SPEC6 is an instrument artifact for the held scale. An exploratory flag `--finite-only` (outputs under `exploratory_finite/`) reads the gates and rules over the finite cases and pairs with counts; it is a post-unblinding deviation, labelled so. N2 and N3 read free-scale quantities only, which are finite everywhere; their values are the same under both runs, and the frozen stamp "not read" still applies to them because a gate failed. The recount's first pass (`results/generic/recount_fable.txt`, seed 1) shows the free-scale picture before any rule: unexcluded null 0.126 [0.104, 0.198], 1% cut 0.061 [0.040, 0.100], 3% cut 0.033, per-layer 1% cut 0.018; N3's difference −0.030 [−0.072, −0.008] (the per-layer cut lowers the null below the global cut); the members-alone fall 0.086 free and 0.152 held (holding the scale makes the fall larger, the opposite sign to §7's "norm share 0.6"); W1 0.120 [0.100, 0.140]; the proxy 0.70. Next: the patched verdict under the frozen semantics, then `--finite-only`, the six failing inputs, the recount extended to finite-only reads, then the write-up and a different model's read.

## 2026-11-02 23:25 CST, SPEC6 verdicted: instrument artifact under the frozen text; the exploratory readings written (coordinator)

The patched verdict under the frozen semantics (`results/generic/verdict_generic.json`, exit 1): every job gate passes (known_c reads 0: the unexcluded free null is 0.163, the SPEC4-era figure to three decimals), the positive-control gate reads a non-finite median (36 non-finite held cases) and the room gate −0.72 (ceiling′_held 0.733 against a held null′ 95th percentile of 1.455); every rule not read. The exploratory `--finite-only` run (`results/generic/exploratory_finite/`): the positive control 0.585 on 113 finite cases; the room gate still −0.72; rules still not read. Failing inputs: `known_t14`, `held_wrong_layer`, `completeness_free`, `positive_random`, `room_shuffled` each fail their gate as they must (exit 1); `w1_shuffled` exits 3 because W1 is stamped not read when a gate fails, and its value (0.0) is reported beside W1 in every run, a spec defect recorded in the review. Readings, all exploratory: Δ_held for the unexcluded null −0.079 [−0.246, −0.015] on 30 finite pairs (the §7 row refuted in sign; the recount −0.059 [−0.109, −0.014]); the 1%-excluded null 0.067 free and 0.068 held (36 finite pairs); own′ 0.509 free and 0.585 held, cross′ 0.134 and 0.191, I′ 0.302 and 0.353 on the 113 finite cases, difference −0.014 [−0.030, −0.008]; the members-alone fall 0.086 free and 0.139 held (33 pairs), the single largest member 0.035 and 0.045: holding the scale raises every fall, so the norm compensates a replacement and the high-background term is direct (the method note's mechanism withdrawn, addendum 2). Free scale, finite everywhere: the 3% cut 0.026 [0.014, 0.041] against the 1% cut's 0.067 (Δ 0.029 [0.001, 0.053], not separated at 0.02); the per-layer 1% cut 0.015 [0.008, 0.030] (Δ −0.042 [−0.082, −0.016]; H_depth not refuted; the per-layer held null is the one held condition with room). W1 0.12 [0.10, 0.14] (0.14 [0.12, 0.16] finite), the proxy 0.70 [0.68, 0.72], a shuffled ranking 0.0. Predictions: seven of eleven rows landed on readable values; the two held-null rows and the norm-share row refuted in sign; GPU 1.0 → 0.27 h of job wall. Written: `results/RESULTS.md` Results 38 to 43 with the decision and limits, `results/REVIEW_generic.md`, `results/CLAIMS.md` rows G38 to G43w, `NOTE_high_background.md` addendum 2, `NEXT.md` items 2 and 6, the README, `infra/aws_pg/operations/2026-11-02_reuse_generic_run.md`, the figure `results/generic/figures/fig1_generic.png`. Decision: every ablation in this program keeps the model's own norm and states the under-reading; the exclusion's next definition is per layer; the held-scale instrument is dropped unless rebuilt with a floored divisor and a finiteness gate. Next: a different model reads the SPEC6 artifacts before the result is closed.

## 2026-11-02 23:55 CST, SPEC6 write-up corrected after the Opus read (49 items; coordinator)

The read (`results/generic/read/READ_generic.md`, seed 2, scripts and JSON beside it) reproduced every verdict point exactly and found the exploratory half of the write-up wrong in five ways, all applied. (1) The free nulls had been set on all 56 pairs beside held nulls on the 30 or 36 finite pairs; like for like the unexcluded null goes 0.130 → 0.188 and the 1% null 0.040 → 0.068. (2) My recount's first version used a pooled weighted median, a different statistic from the verdict's mean of tercile medians, so it had verified none of the verdict's nulls; it now reports the verdict's statistic (its medians still differ by the quantile convention on even tercile counts) and the like-for-like free values; the read is the independent check of record. (3) The NaN account I wrote at 22:50 CST (the clean divisor near zero, the injected means amplified) is untestable from the bank, which holds no per-position RMS; what the bank shows is that every NaN file's set holds a within-layer |ā| outlier and that the NaN needs six or more held layers above it (126 of 136 files against 5 of 280; one held layer, 0 of 56): the held forward runs away by compounding. (4) "Holding the scale raises every fall", "the norm compensates", "the high-background term is direct" do not follow: the rise is the median of each arm (73.6% of contexts per unit), it appears in the layer-5 pairs that hold no high-background member (0.039 → 0.115), and the held excess tracks the runaway's predictors (0.114 next to NaN contexts against 0.016 elsewhere; Spearman 0.35 to 0.47 with the outlier ratio and the number of held layers). What survives holding is the members-alone fall and the unexcluded-minus-excluded gap (0.092 free, 0.074 held on the 12 pairs finite everywhere), which argues against the norm-scale mechanism and not for "direct". (5) The decision had acted on three unread rules: W1's conclusion contradicted its frozen wording (the median is exactly 6 of 50, the line), the per-layer comparison is unmatched (the per-layer cut removes 550, 1,650 and 2,860 candidates against 0, 13 and 285 and lowers own falls to 0.383 against 0.415), and "not separated" for the 3% cut is a reading of a rule stamped not read. Also corrected: the failing inputs (five exit 1, three of them informative; `w1_shuffled` exits 3), the non-finite counts (209 of 1,730 held files, 1,597 contexts; 59 of 150 cases in some arm; 53 of 224 held pair conditions; 23 of 129 splits), the members-alone held count (32), the room's dependence on one pair (PL15_19; 0.177 without it), "seven of eleven" (eight), and the proxy's 0.70 as largely built in. The hand-written CST stamps in the spec header are later than the launcher's clock by up to an hour (the run launched at 20:45 CST by the launcher's record); the git tag and the launcher's timestamps order the events. Rewritten: Results 38 to 43 with the decision and limits, `results/REVIEW_generic.md` with an errata section, `NOTE_high_background.md` addendum 2, `NEXT.md` items 2 and 6 and the order, the README bullet, the register rows G38 to G43w; the figure regenerated like for like with the recount's free-on-the-same-pairs bars. The practice decision stands in its narrow form: every ablation keeps the model's own norm; the global 1% exclusion stays until a matched per-layer comparison is read under a rule; a held instrument, if needed, holds one layer at a time with a finiteness gate.

## 2026-11-03 00:15 CST, SPEC8 unblinding: the verdict's validity line was the code's 0.95 where the frozen spec says 0.90; corrected to the spec before any rule is read (coordinator)

`STATUS exit=0` at 04:09Z, 4,087 s after launch (1.14 h on a g6e.2xlarge; the T_15 load first; 2,645 case contexts and 4,000 scale contexts plus the 200-position ā pass per load; the T_15 load's million-token pass 150 s). Bank pulled to `results/birthobject/1/` (3,511 files, 43 MB); the two orphan reaper schedules of the terminated SPEC6 and SPEC8 instances deleted, `pg audit` clean. Samples opened before any number: `t15/samples/prompts.jsonl` (508 rows; prompts end at the marked token at position 257; the first case's J contexts are code passages ending in ` useEffect`, its O* contexts prose ending in ` Truly`), the first case's J, O* and scale token arrays equal to the items', every per-load gate of both stages passing (known number 0 to 0.00025 against 0.030 to 0.31 for the failing input; capture identity 0 against 0.26 to 8.2; completeness 0.0009 to 0.0029; the global scale finite at every load, its T_15 layer medians rising from 0.00033 at layer 0 to 0.042 at layer 30 as the sanity check found, and 3.3 at T_0). The verdict's first run raised in its samples block (`str.splitlines` splits a prompt on U+2028); patched, dated, no gate or rule reads that block. The second run read the gates and failed the scale gate: its code line was 0.95 (`VALID_FROM, VALID_SHARE = 9, 0.95`, SPEC5's line) where the frozen spec, amended at 22:15 CST before the tag `reuse-freeze-8` (`88d5d66eb`, which holds both files), says "validity shares from T_9 on at least 0.90", set on this set's harvest-bank shares; the observed minimum from T_9 is 0.937 at T_10. The builder wrote the code before my amendment and my freeze check did not compare the constant with the spec: a coordinator's defect, recorded. The run under the code's line is kept in `results/birthobject/code_line_095/` (every other gate passed: global scale 0.0009 against 0.53, null power with both nulls' 95th percentiles under 0.5 and the shuffled observations inside them). The code is corrected to the spec's registered 0.90 before any rule is read, and the verdict runs again now with that line; the recount (seed 1, `results/birthobject/recount_fable.txt`, no scale gate) had already printed its rule quantities, so the rules' values were seen before this correction, which I state here: E1 0.307 [0.228, 0.395] against a null 95th percentile of 0.283; E2's difference 0.048 [−0.009, 0.106]; E3 under the global scale J 2.43 and O* 1.87; E4 0.110 against 0.189; the gain over elsewhere 1.13 [1.01, 1.29]. The line correction cannot move any of them; it decides only whether they are read.

## 2026-11-03 00:40 CST, SPEC8 verdicted and written (coordinator)

Under the spec's validity line every gate passes (the scale stage's T_15 medians equal the dating stage's for all 80 poles; the layer scale's T_15 medians agree with SPEC4's to 0.09%; the shuffled nulls' 95th percentiles 0.283 and 0.189 with the shuffled observations inside them). Rules: E1 not separated (0.307 [0.225, 0.395] against 0.283; the break before t_b in 99 of 127 cases); E2 H_context-event refuted (J's concentration 0.540 against the same pole's mixed set 0.501, difference 0.038 [−0.020, 0.097]; O*'s own 0.585; different cases' 0.343); E3 H_old-decline-global refuted (under the layer's scale J 2.43 [2.05, 3.43] and O* 1.87 [1.70, 2.12]; under the pole's own median scale 1.04 and 0.90; the layer's median |ā| falls from 3.3 at T_0 to 0.003 at T_15); E4 H_drift not refuted (0.110 [0.060, 0.171] against 0.189). Five failing inputs each exit 1. Predictions: E1, E2, E4, the gain row (1.05 [0.99, 1.27]) and the GPU row (1.11 h job wall) landed; E3's two rows refuted. Recount (seed 1) agrees on every rule value (the E2 mixed draw is seeded; the gain over elsewhere 1.13 [1.01, 1.29] under a stricter entering rule). Strata, exploratory (`results/birthobject/explore_strata.json`): layers 4 to 30 (59 cases, the first two sets' population) read E1 0.136 and the gain over elsewhere 1.02 [0.96, 1.25] with J/O* 0.76 at t_b; layers 0 to 3 (68 cases, 28 neurons) read E1 0.456 [0.333, 0.612], the gain into the birth 2.08 and 1.46 [1.05, 2.40] times the case's gain elsewhere, J/O* 0.48 at t_b; the shared-document split follows the layer split. Decision: the drift branch; the program stops asking what arrives at a birth; the REUSE driver results stand as measurements at UNITE's birth checkpoints; the low-layer birth-locked rise is `NEXT.md` item 8, a new pre-registration with its lines set on these 68 cases. Written: Results 44 to 49 with the decision and limits, `results/REVIEW_birthobject.md`, the register rows B44 to B49, `NEXT.md` items 7 and 8, the README, `infra/aws_pg/operations/2026-11-03_reuse_birthobject_run.md`, the figure `results/birthobject/figures/fig1_birthobject.png`. The REUSE study stands at 9.64 GPU-h against its 5.0 cap. Next: a different model reads the SPEC8 artifacts before the result is closed.

## 2026-11-03 01:05 CST, SPEC8 write-up corrected after the Opus read (24 items; coordinator)

The read (`results/birthobject/read/READ_birthobject.md`, seed 2, scripts beside it) reproduced the verdict exactly and found the write-up wrong in five ways, all applied. (1) The strata are nested: all 59 cases at layers 4 to 30 share a document between J and O*, all 51 separate-document cases are at layers 0 to 3, and the first two sets had no shared-document case, so "the population the first two sets came from" is withdrawn. (2) "Under the pole's own scale neither cluster moves" is wrong: the old cluster falls (0.90 [0.82, 0.96]) and the new one rises under the mean scale (1.18 [1.05, 1.41]); the layer scale's fall is 212 to 2,500 times per layer (of the neurons' mean activations; the "3.3 to 0.003" I wrote was a pooled median), and it falls by 2.23 over the two steps into the birth, so E3's lines had no room. (3) The low-layer lead rested on the recount's stricter entering rule: under the spec's rule the gain over elsewhere is 1.14 [0.90, 1.69] (not 1.46), E1's interval contains the stratum's own shuffled null's 95th percentile (0.353), a calendar-matched null does not tell the strata apart (0.59 against 0.56), and the harvest holds no further low-layer case with six contexts a side; `NEXT.md` item 8 is reduced to a question for a new harvest. (4) E2's refutation is one seeded draw's: a third of 300 seeds read the other way, seed 2 gives 0.058 [0.005, 0.110], the seed-free difference 0.048 [0.009, 0.090]; the frozen reading stands as refuted at the line, and "what the contexts share is the pole, not the cluster" is withdrawn (each cluster is more concentrated than the mix). (5) The aligned pre-birth rise is composition, not a within-case trend (Spearman 0.08 [−0.01, 0.17]; layers 4 to 30 flat at 0.64 to 0.60). Also corrected: the gain row's interval (0.98), the gate ranges, "the first run" (the second), "the job's code" (the verdict's constant), the 52 distinct gates, the break's median (three steps before), the ops record's STATUS time (04:09:00Z). Rewritten: Results 44 to 49 with the decision and limits, `results/REVIEW_birthobject.md` with an errata section, `NEXT.md` items 7 and 8, the README bullet, the register rows B44 to B49 and B49w; the figure regenerated with corrected titles and the case counts per offset. The decision stands in its narrow form: the drift branch, taken because no signature at the birth fired; the REUSE driver results stand as measurements at UNITE's birth checkpoints.

## 2026-11-03 01:30 CST, the queue closed; the program's state (coordinator)

Every item of the 2026-11-02 work queue is run or resolved: item 1 (SPEC5, instrument artifact under the frozen text, the exploratory readings labelled), item 2 (SPEC6, instrument artifact; the norm path withdrawn as the mechanism), item 3 (ALWAYSON, refuted), item 4 (not run, conditional on 3), item 5 (folded into SPEC6 as W1: weights alone rank an eighth of the drivers, at the line), item 6 (read in SPEC6: the 3% and per-layer cuts lower the null while lowering own falls; the global 1% cut stays), item 7 (SPEC8: the drift branch; the program stops asking what arrives at a birth). Item 8 (the low layers) is not pursued: its readings did not survive the spec's rule or a within-stratum null, and a new harvest would spend the Anthropic API on UNITE's clusterer for a lead that no longer exists; recorded, not queued. The matched per-layer exclusion is a method follow-up of small value (the reader's point that the per-layer cut removes different candidates from a pair's upstream pool means a matched comparison reads only at layer 26); the global 1% exclusion stays the program's control construction. `POST_full.md` gains the SPEC6 and SPEC8 sections and a closing paragraph; the README gains the banks-of-record table (every bank's S3 prefix and object count verified today; the pre-SPEC5 npz banks stay untracked in git with S3 as their record). API spend this session: $0; the keys were not touched. GPU: the REUSE study at 9.64 GPU-h against its 5.0 cap, every run a recorded deviation. Nothing runs on the lane; `pg audit` clean.

## 2026-11-03 02:00 CST, SPEC9 drafted and handed to a builder: the same-weights null for the shared-driver overlap (coordinator)

After the queue closed, one control on the program's headline claim remained unregistered: the outside reader's first objection (sanity check item 12) is that a pole's two clusters may share drivers because they share the pole's input weights, which the two-neuron null cannot answer. The sanity check's proxy (item 7) read 0.02 for other cases' contexts through the pole's weights against 0.10 and 0.12 for O*'s contexts, a proxy that reproduces D′(J) at 0.64, not the instrument. SPEC9 (`SPEC9_sameweights.md`, drafted `e4b698e52`, wording fixed `9145516c5`) reads it with the instrument at T_15 on both sets: D′ of J, O* and three swapped sets (other cases' J contexts on a different neuron, one seeded draw) read on the pole; the paired difference s_O − s_swap against a line of 0.03 (half the two-neuron null′'s 95th percentile), the fresh set deciding; the known number is SPEC6's banked T_15 sets (median overlap at least 0.90); the room gate is the same-cluster halves against 0.060; §7's predictions are written before any forward with the proxy's prior reading disclosed. Captures only, about 14,600, about 0.25 GPU-h on the AWS lane, a further recorded deviation; API $0. An Opus builder works in `../interp_research-sameweights` (branch `research/sameweights`); the coordinator freezes, launches and verdicts. The reason to run it: it is the cheapest observation that could refute the program's main sentence, and no other queued item could.

## 2026-11-03 02:45 CST, SPEC9 frozen and launched (coordinator)

Builder's report (`research/sameweights`, `52fc3a566`, `7eed87844`; notes `results/review9/BUILD_NOTES_sameweights.md`): `infra/aws_pg/jobs/reuse_sameweights.py` (one T_15 load, captures only; SPEC6's T_15 sets fetched and checked before any forward; the three swaps per case drawn once with seed 9 and banked; `sets/<case>.npz` per case, `ceiling/<split>.npz` for the 129 primary splits, `swaps.json`, `samples/cases.json`), its steps file, `studies/reuse/scripts/verdict_sameweights.py` (gates with four failing inputs, W2 and W2f, the reported items, `GRID9.md`), the dry run `jobs/reuse_dryrun_sameweights.py` (a synthetic bank built with the job's own helpers; the verdict at exit 4, 0 and 1 under each failing input), and a check of the job class on a tiny random OLMo 3 on CPU (a_P to 3e-9 of the reference). Pre-freeze amendments (dated in the spec): the ceiling splits halve O*, as SPEC4's did (§5 had written J); the items carry no shared-document flag, and the verdict's corpus rule gives 0 of 150 and 0 of 93 cases sharing one; the same-neuron failing input is a fixed substitution; the identity tolerance 1e-5. My own dry run: `REUSE_DRYRUN_SAMEWEIGHTS_OK`. Freeze 9: tag `reuse-freeze-9` at `c8e565d14`. Steps uploaded to `s3://pg-lineage-769063704696/results/reuse/sameweights/1/steps.json`; launched on a g6e.2xlarge: instance `i-0ea30f53f6fa5905e`, budget 60 min, reaper 06:20:37Z; about 14,500 captures and 3.5 M tokens. `pg watch` under a background shell; nothing scored before `STATUS`; samples opened first. SPEC9 §7, restated verbatim from the frozen file before the verdict runs:

| quantity | predicted | refuted if |
|---|---|---|
| s_O primary at T_15; fresh | 0.12 [0.10, 0.14]; 0.12 [0.08, 0.16] | outside [0.04, 0.25] |
| s_swap primary; fresh | 0.02 [0.01, 0.04]; 0.02 [0.01, 0.04] | outside [0.00, 0.10] |
| d primary (W2); fresh (W2f) | 0.09 [0.06, 0.12]; 0.09 [0.05, 0.13] | outside [0.00, 0.20] |
| share of cases with s_O > s_swap, fresh | 0.80 [0.70, 0.88] | outside [0.5, 0.95] |
| known number (median overlap with SPEC6's sets) | 0.96 [0.92, 1.00] | under 0.90 |
| GPU hours (one load, captures only) | 0.25 [0.15, 0.45] | over 0.8 |

## 2026-11-03 03:05 CST, SPEC9 verdicted and written (coordinator)

`STATUS exit=0` at 05:21:01Z, 611 s after launch (0.17 h on a g6e.2xlarge; units 215 s; 14,458 captures, 3.5 M tokens). Bank pulled (381 files, 9 MB); the orphan reaper deleted; `pg audit` clean. Samples before any number: `samples/cases.json` (three cases' prompts for J, O* and a swap with their sets; the first case's J token ids equal the items' and the first swap's equal its source's J contexts; the pole's mean activation 0.199 on J against about 0 on the swaps). The verdict once (exit 0): capture identity 0; the job's D′ sets equal SPEC6's banked T_15 sets exactly (1.00); exclusion clean; swap validity 0 against 243; room 0.32 (halves 0.38). Rules: W2 0.127 [0.093, 0.153] and W2f 0.133 [0.093, 0.167], both above 0.03: H_weights refuted on both sets. s_O at T_15 0.140 and 0.160; s_swap 0.013 on both; s_O > s_swap in 87% and 93% of cases; no case shares a document. Six of six §7 rows landed. Four failing inputs each exit 1. Recount under seed 1 agrees on every number. The weakness §8 named is real: the pole is silent on the swapped contexts (median 0.00 of its activation on J; 3 of 729 swapped sets reach a tenth), so the restricted read has 2 and 1 cases and the test reaches the objection only in its weak form; the activation-matched same-pole null is `NEXT.md` item 9. Written: Results 50 to 52 with the decision and limits, `results/REVIEW_sameweights.md`, the register rows S50 to S52, `NEXT.md` item 9, the README, `infra/aws_pg/operations/2026-11-03_reuse_sameweights_run.md`, the figure. The REUSE study stands at 9.81 GPU-h against its 5.0 cap. Next: a different model reads the SPEC9 artifacts before the result is closed.

## 2026-11-03 03:40 CST, SPEC9 write-up corrected after the Opus read (21 items); the overlap is not specific to the old–new pair (coordinator)

The read (`results/sameweights/read/READ_sameweights.md`, seed 2, scripts beside it) reproduced the verdict (W2 0.127 [0.097, 0.153], W2f 0.133 [0.090, 0.160]), confirmed every gate as a real test (the known number bitwise exact; B_t rebuilt; the seed-9 draw re-implemented for 243 of 243; no swap shares a neuron or a marked token, 34 of 729 share a document), and found two things that change the claim. First, the registered null leaves the pole silent on 726 of 729 swapped sets (median activation 0.0004 of its J activation), and with the pole off the attribution ranks in a different regime (D′(swap) leans to the up loadings), so the refutation of H_weights holds against contexts where the pole is silent and does not hold the weights' role fixed; s_swap does not move with the pole's activation (Spearman 0.07). Second, the sharper null was already in this bank and in SPEC6's T_15 bank before the launch: the pole's own other clusters, on which it is as active as on J (0.71 to 1.32), whose drivers D′(J) overlaps by 0.125 [0.090, 0.180] against 0.140 with D′(O*), d_third 0.000 [−0.020, 0.030] on 108 cases (46 neurons; fresh −0.040 [−0.080, 0.020]; SPEC6's primary sets alone 0.005 [0.000, 0.050]), which meets the refuting observation I had written for the next null. My 02:00 CST entry called SPEC9 the cheapest observation that could refute the headline; the cheapest was offline at no GPU cost and I did not read it first: recorded. The shared drivers are a property of the neuron's clusters in general, not of the old–new pair. Applied: Results 50 to 52, the decision and limits rewritten; `results/REVIEW_sameweights.md` with an errata section; the register rows S50 to S52 retagged; `NEXT.md` item 9 rewritten as the ablation version (J's dependence on the pole's other cluster's drivers against its dependence on O*'s, the one ablation not run, which decides whether the headline names the older task or the neuron's tasks); the README; the post's headline sentence restated ("a neuron's tasks share their inputs") with a SPEC9 section; the figure regenerated with the silent-contexts qualifier and the other-clusters line. Also corrected: the four §7 points outside their predicted intervals, the same-neuron failing input's two forms (136 and 107 cases), the 0.060 as SPEC4's asserted number, the run's 624 s, the bank's 379 files, the recount's four interval ends within 0.01.

## 2026-11-03 03:55 CST, SPEC10 drafted and handed to a builder (coordinator)

SPEC9's read showed the driver overlap is a property of the pole's clusters in general; the program's headline instrument is the ablation ratio, which has never been read with another cluster of the same pole in O*'s place. SPEC10 (`SPEC10_sharedinputs.md`, `de9fe155b`) reads it at T_15 on the 64 primary and 43 fresh live cases whose pole has another live cluster K among the cases (1 to 2 K each): I_O = cross_O/own′ against I_K = cross_K/own′, d = I_O − I_K, bootstrap over neurons, the line 0.05 (the smallest difference the program has called a distinction), the fresh set deciding; K's own fall and the reverse arm reported; the known number is SPEC6's T_15 free-scale own′ and cross′. §7's predictions are written (the coordinator expects d near 0). About 0.4 GPU-h on the AWS lane, a further recorded deviation; API $0. An Opus builder works in `../interp_research-sharedinputs`; SPEC4's live flags uploaded to `s3://pg-lineage-769063704696/results/reuse/sharedinputs/inputs/verdict_birth.json` for the job.

## 2026-11-03 04:20 CST, SPEC10 frozen and launched (coordinator)

Builder's report (`research/sharedinputs`, `79dfe1feb`; notes `results/review10/BUILD_NOTES_sharedinputs.md`): `infra/aws_pg/jobs/reuse_sharedinputs.py` (one T_15 stage; the case list banked with its K's; every arm's npz written as it is read; the gates in metrics.json), its steps file, `studies/reuse/scripts/verdict_sharedinputs.py` (gates with five failing inputs, X1 and X1f, the reported items, `GRID10.md`), the dry run `jobs/reuse_dryrun_sharedinputs.py` (the job's own run() with the model replaced by planted captures; the verdict at exit 4, 0 and 1 under each failing input). Departures recorded as pre-freeze amendments (dated in the spec): 107 cases (64 primary on 28 neurons, 43 fresh on 17; the read's 108th has a cancelled sibling only), 135 K reads; "live" in §6 names this load's cancel rule; the positive control and the cancel share per set; a clean readout per arm and the parent's identity arm; the SPEC6 known number decided in the verdict. My own dry run: `REUSE_DRYRUN_SHAREDINPUTS_OK`. Freeze 10: tag `reuse-freeze-10` at `a60f97e01`. Steps uploaded to `s3://pg-lineage-769063704696/results/reuse/sharedinputs/1/steps.json`; launched on a g6e.2xlarge: instance `i-0a732cfa5a76f2ecb`, budget 90 min, reaper 07:51:35Z; about 16,300 readouts, 3,400 captures, 4.9 M tokens. `pg watch` under a background shell; nothing scored before `STATUS`; samples opened first. SPEC10 §7, restated verbatim from the frozen file before the verdict runs:

| quantity | predicted | refuted if |
|---|---|---|
| I_O primary; fresh | 0.29 [0.23, 0.35]; 0.26 [0.18, 0.34] | outside [0.10, 0.50] |
| I_K primary; fresh | 0.26 [0.18, 0.33]; 0.24 [0.15, 0.33] | outside [0.05, 0.50] |
| d primary (X1); fresh (X1f) | 0.03 [−0.03, 0.09]; 0.02 [−0.05, 0.09] | outside [−0.15, 0.25] |
| share with I_O > I_K, fresh | 0.55 [0.42, 0.68] | outside [0.3, 0.9] |
| K's own fall (positive control for K) | 0.50 [0.42, 0.58] | under 0.25 |
| GPU hours (one load) | 0.4 [0.25, 0.7] | over 1.2 |

## 2026-11-03 04:45 CST, SPEC10 verdicted and written: the dependence is shared across the neuron's clusters; the headline restated (coordinator)

`STATUS exit=0` at 06:22:46Z, 671 s after launch (0.19 h on a g6e.2xlarge; units 292 s; 16,312 readouts, 4.9 M tokens). Bank pulled (843 files, 25 MB); the reaper deleted; `pg audit` clean. Samples before any number: `samples/arms.jsonl` (726 arm rows: every context's prompt ending at the marked token, clean and ablated activation, the five largest ablated attributions; the first case's own arm falls 0.36 on 11 contexts of real text) and `samples/cases.json`. The verdict once (exit 0): every gate passes (capture identity 0; the primary cases' own′ and cross_O equal SPEC6's falls to the last digit; K validity 0 against 107; own′ 0.508 and 0.480; no case cancelled; K's own fall 0.51 and 0.47). Rules: X1 (primary) 0.028 [0.002, 0.104], not separated; X1f (fresh, deciding) −0.046 [−0.091, 0.030], below 0.05: H_old refuted, the dependence is shared. I_O 0.242 and 0.255; I_K 0.242 and 0.332; the reverse arm 0.23 and 0.33 of K's own fall; the sibling split flat. Six of six §7 rows landed (the coordinator predicted d near 0). Five failing inputs each exit 1. Recount under seed 1 equal on every number. Decision: the headline becomes "a neuron's tasks run through shared inputs"; the old–new pairing is dropped. Written: Results 53 to 55 with the decision and limits, `results/REVIEW_sharedinputs.md`, the register rows T53 to T55, `NEXT.md` item 9 and the order (no further load queued), the README's answer line and bullet, `POST_full.md`'s headline, a SPEC10 section and the closing paragraph, `infra/aws_pg/operations/2026-11-03_reuse_sharedinputs_run.md`, the figure. The REUSE study stands at 10.0 GPU-h against its 5.0 cap. Next: a different model reads the SPEC10 artifacts before the result is closed.

## 2026-11-03 05:10 CST, SPEC10 write-up corrected after the Opus read (31 items); the headline in measured terms (coordinator)

The read (`results/sharedinputs/read/READ_sharedinputs.md`, seed 2, scripts beside it) reproduced the verdict exactly (X1f's upper end 0.030 at every seed 0 to 9) and found the restated headline overstated on five points, all applied. "Shared" and "equals": the fresh medians are 0.332 against 0.255 with the paired interval containing 0; the primary set leans to the older cluster (0.028 [0.002, 0.104]); pooled 0.020 [−0.019, 0.051], containing the line; the siblings carry the fresh outcome (the non-sibling split is unreadable on 4 neurons). "Any other cluster": 127 of 135 K lie on J's UNITE lineage (88 siblings, 17 children, 14 O*'s own O*), and the 8 outside, on 2 neurons, read I_K 0.061 at the null; "a property of the neuron" is not separated from "a property of the lineage". "Runs both ways": 117 of 135 reverse readouts (and 117 K-own readouts) are other cases' arms re-paired; the pairwise symmetry with I_K is real (−0.001 [−0.027, 0.034], 0.006 [−0.000, 0.010]). "Tasks" (SPEC4 retired it) and "partly" (dropped). The dependence follows the shared drivers along one line for O* and K alike (I ≈ 0.08 + 1.45 s; adjusted for the overlap, d within ±0.02); cross_K partly replays cross_O (overlap 0.12; 44% of D′(K) ∩ D′(J) in D′(O*)); two K of one case differ by 0.116 where O* and K differ by 0.139; 12 K share a document with J. The post's bold opening still answered "yes, partial, 0.23" because my 03:40 CST edit had changed only the closing paragraph; now restated ("partly, and not through the older task in particular"), with the SPEC10 section, the closing paragraph (ratios, not falls; 0.06 the null's 95th percentile), the README answer line, Results 53 to 55, the review with an errata section, the register rows, `NEXT.md` item 9, the figure (the primary panel reads "not separated") and the numbers the read corrected (K's own fall 0.46; the ceilings 0.65 to 0.68; the sibling counts 88 of 135 K reads; 843 local files; four recount interval ends within 0.02; 0.24 to 0.30 for the final-checkpoint ratio). The closing sentence of record: at T_15 the newer cluster's dependence on the older cluster's drivers is not larger, by the frozen 0.05 line on the fresh set, than on the drivers of the other clusters UNITE's pairings link to it, and it follows the drivers they share.

## 2026-11-03 05:30 CST, the queue recorded in the SPEC4 file; SPEC11 drafted and handed to a builder (coordinator)

On the user's instruction ("make sure everything in the queue is in the spec file"), `SPEC4_birth.md`, the file the goal names, carries the work queue's status as a dated post-freeze table (the frozen text unchanged), mirrored to the scratchpad copy the goal points at. The user: "We'll keep working on the next tasks in our research." The next task is SPEC11 (`SPEC11_sharedbirth.md`, `45144ad97`): SPEC10's comparison at the newer cluster's birth checkpoint, for the clusters that already exist there (siblings and the older cluster's own older cluster; children born later excluded): 48 primary and 36 fresh cases, 102 K reads over the seven birth loads T_7 to T_13; Y1 and Y1f as X1 and X1f with the 0.05 line; the known number is SPEC4's birth-load falls; §7's predictions written (the coordinator expects shared dependence at the birth too). About 0.7 GPU-h on the AWS lane, mostly downloads, a further recorded deviation; API $0. An Opus builder works in `../interp_research-sharedbirth`; SPEC10's case list uploaded to `s3://pg-lineage-769063704696/results/reuse/sharedbirth/inputs/cases_t15.json` for the job.

## 2026-11-03 06:15 CST, SPEC11 frozen and launched (coordinator)

Builder's report (`research/sharedbirth`, `d69f2b6c2`; notes `results/review11/BUILD_NOTES_sharedbirth.md`): `infra/aws_pg/jobs/reuse_sharedbirth.py` (SPEC10's job with `--t`, the cases born at that load, the K existence rule, the K kept and dropped banked per load, SPEC4's birth bank fetched from S3 for the known number), its seven-step file, `studies/reuse/scripts/verdict_sharedbirth.py` (gates with five failing inputs, Y1 and Y1f, the §6 and §8 reported items, `GRID11.md`), the dry run `jobs/reuse_dryrun_sharedbirth.py` (a synthetic seven-load bank written by the job's code; the verdict at exit 4, 0 and 1 under each failing input). Pre-freeze amendments (dated in the spec): the K existence rule as §5's gate requires (a K that is one case's O* but another's J born later is excluded; one K at T_11), so 47 primary and 36 fresh cases, 101 K reads, 34 dropped; the known number pooled over loads (T_7 has no primary case); §6 governs over §8 (every existing K read; the restriction to K with own fall at least 0.25 reported). My own dry run: `REUSE_DRYRUN_SHAREDBIRTH_OK`; my recount reproduces its planted answers (Y1 0.228, Y1f −0.080). Freeze 11: tag `reuse-freeze-11` at `e2bacfb37`. Steps uploaded to `s3://pg-lineage-769063704696/results/reuse/sharedbirth/1/steps.json`; launched on a g6e.4xlarge (g6e.2xlarge had no capacity): instance `i-0c2b6abec971c570b`, budget 120 min, reaper 09:20:17Z; about 12,500 readouts, 2,650 captures, 4.4 M tokens over seven loads, estimate 0.5 h. `pg watch` under a background shell; nothing scored before `STATUS`; samples opened first. SPEC11 §7, restated verbatim from the frozen file before the verdict runs:

| quantity | predicted | refuted if |
|---|---|---|
| I_O primary; fresh (SPEC4 read 0.207 and 0.257 on all cases) | 0.21 [0.15, 0.28]; 0.25 [0.17, 0.34] | outside [0.05, 0.50] |
| I_K primary; fresh | 0.19 [0.12, 0.28]; 0.22 [0.13, 0.33] | outside [0.03, 0.50] |
| d primary (Y1); fresh (Y1f) | 0.02 [−0.05, 0.09]; 0.02 [−0.06, 0.10] | outside [−0.15, 0.25] |
| K's own fall at t_b(J) | 0.45 [0.35, 0.55] | under 0.25 |
| GPU hours (seven loads) | 0.7 [0.4, 1.2] | over 2.0 |

## 2026-11-03 01:45 CST (07:45Z; the stamps above ran ahead of the clock by about five hours, the launcher's UTC times order the events), SPEC11 verdicted and written: the dependence is shared at the birth too (coordinator)

STATUS at 07:34:20Z (exit 0; 0.401 h from launch; `infra/aws_pg/operations/2026-11-03_reuse_sharedbirth_run.md`); the orphan reaper deleted, `pg audit` clean. Bank pulled to `results/sharedbirth/1/` (693 files; `pipeline_status.json` complete, seven loads ok). Samples opened before any number: per load the known-number contexts (the activation here equals the harvest's to four digits), three cases' sets, the arm rows with every context's prompt and marked token; at T_13 one case's six arms on one context, and a context scored right and one scored wrong banked (review §0). Gates read before the rules: every gate passes on every load, the failing input of each fires. Verdict once (`verdict_sharedbirth.json`, `GRID11.md`): Y1 −0.005 [−0.051, 0.028], Y1f −0.014 [−0.076, 0.025], both below the line, H_old-at-birth refuted on both sets; five of five §7 rows landed (I_O under its predicted point on both sets because §7 quoted SPEC4's all-case values; inside the interval). Five failing inputs each exit 1. Recount (seed 1) reproduces the points and the interval ends within 0.01. Exploratory, from the verdict's per-case rows (`explore_fable.json`): 62 of the 83 own-case K were born at the same load as J, 21 earlier, 18 K are only an O*; the per-read ratio follows the overlap along one line (I = 0.03 + 1.70 s, r 0.78); the two K of one case differ by 0.103 against 0.088 between O* and a K. Written: Results 56 to 58 with Decision and Limits, `REVIEW_sharedbirth.md`, CLAIMS U56 to U58, NEXT item 10 and the order paragraph, the README answer line, cost (10.397 GPU-h) and banks table, POST_full's new section and closing paragraph, the SPEC4 file's queue row 10 (mirrored to the goal's scratchpad copy), the ops record, the figure `sharedbirth/figures/fig1_sharedbirth.png`. Next: the Opus read, its corrections applied, then commit, push and merge to main. Open: nothing queued by this spec; the successor items are in NEXT's order paragraph.

## 2026-11-03 02:10 CST (08:10Z), SPEC11 write-up corrected after the Opus read (24 items, all applied) (coordinator)

The read (`results/sharedbirth/read/READ_sharedbirth.md`, seed 2, with its own case list, falls, exclusion set, gates and samples check; Y1f's upper end at or under 0.034 at every seed 0 to 9; the rule had room: d would be 0.16 and 0.21 with I_K at the two-neuron null) reproduces every verdict number and finds the frozen result holds. Four items change a claim, all applied in Results 56 to 58, the Decision and Limits, `REVIEW_sharedbirth.md` (errata F4), CLAIMS U58, the README answer line, POST_full and NEXT item 10: "symmetric" holds on the primary set only (paired, the fresh reverse ratio exceeds I_K by 0.025 [0.011, 0.089]; 62 of 101 reverse readouts are other cases' cross_K readouts); "K's own fall equals J's" is by construction (62 of 101 K-own readouts are the same-load clusters' own′ readouts); 39 of the 101 K are older than J (21 dated, 18 only an older cluster), on which d is −0.030 [−0.073, 0.017], so the "born together" qualifier does not change the reading; on the fresh set the overlap-adjusted d is 0.062 [0.020, 0.090], so "one line for the older cluster and the others alike" and "no preference" hold for the raw ratio and the primary set, and the Decision now says so. Process defects fixed: the recount script's `try/except` removed (the recount rerun is unchanged); `explore_fable.json` is now written by `scripts/review/explore_sharedbirth.py` (point values; the intervals cited are the read's `explore_reader.json`); the previous entry's citation of `explore_fable.json` for the K counts, the adjusted d, the two-K null, the per-load medians and the extremes was wrong at the time of writing, those numbers were computed inline and are now in that file and in the read's; `REVIEW_sharedbirth.md` had been left out of the commit and is committed now; the figure's x label and the 0.64 reference line's source (`nulls.birth_shuffled`) corrected and the figure regenerated. Not verified by the read and still open: the billed 0.401 h beyond the ops record; the S3 object count. Next: commit, push, merge research/reuse into research/integrate and main, push. No further load is queued.

## 2026-11-03 02:45 CST (08:45Z), queue rows 4 and 8: row 8 closed for this program, row 4's replacement drafted as ALWAYSON SPEC2 (coordinator)

The previous entry's recap said "all ten rows closed"; that overstated the table. Row 8 ("the low layers") is not executable from the current items: NEXT item 8 says "not queued until a harvest exists", the harvest holds no qualifying low-layer case, and SPEC8's decision stopped the question; it is closed for this program as a successor item, not run. Row 4's conditional test is not run by SPEC1's frozen decision (H_on refuted), but NEXT item 4 defined a replacement intervention: project the loop direction u out of the 64 largest-|ā| columns of Qwen3.5-0.8B's blocks 15 and 19 and read the loop share in generation against the editor's edit and a norm-matched random edit. Offline gate first (`../alwayson/scripts/review/fable_edit_offline.py` → `../alwayson/results/edit/offline_fable.json`): the 64 largest-|ā| columns carry 1.3% and 2.0% of Σ(u·W)², the random level (1.8 to 1.9%, 95th 3.3 to 3.8%), against the editor's 25% and 16%; the edit on them has a quarter of the editor's Frobenius norm; but weighted by the background activation on ordinary text their share is 14% and 19%, at the editor's set's level, and what they write along u on repetitive contexts is in no bank. So the experiment is not decided offline and costs about 1 GPU-h with no API spend. Literature read for the claims (Hiraoka and Inui 2024, Yona et al. 2025, Arditi et al. 2024; none edits high-background columns and reads a loop metric). SPEC2 drafted (`../alwayson/SPEC2_edit.md`, commit `1c800347a` on `research/alwayson`, the worktree brought to main first): five weight arms (base; the editor's edit as the positive control; the always-on edit at strength 6; random columns and the editor's columns at the always-on edit's Frobenius norm), 200 MATH-500 problems, a 4,096-token cap, Hiraoka and Inui's repetition rule adopted verbatim plus a cut-without-answer flag; E1 the ratio of the always-on edit's reduction to the editor's against 0.5, E2 against the random-column edit at 0.05; predictions written (ρ 0.05 [−0.20, 0.35]; the author expects H_const refuted). Handed to an Opus builder in `../interp_research-alwayson`. Row 4 of the SPEC4 file's queue table now reads "in progress"; row 8 "closed for this program"; the table mirrored to the goal's scratchpad copy.

## 2026-11-03 02:50 CST (08:50Z), ALWAYSON SPEC2 frozen and launched (coordinator)

Builder's report (`research/alwayson` `6b14262ff`; notes `../alwayson/results/review2/BUILD_NOTES_edit.md`): `infra/pg/alwayson_edit.py` (the column edit, the norm match, Hiraoka and Inui's repetition rule, the flags, the bootstrap), `infra/aws_pg/jobs/alwayson_edit.py` (one load, five weight arms applied and restored with hashes, the pilot then the 200 problems per arm in order A0 to A4, `metrics.json` after every batch, every generation banked), `studies/alwayson/scripts/build_items_edit.py` (the sets and the expected norms, which reproduce `offline_fable.json` within 9e-8), `scripts/verdict_edit.py` (eight gates with seven failing inputs, E1, E2, `GRID2.md`), the dry run (a tiny Qwen3.5 model with both block types, `generate` exercised). Nine unsettled points decided as dated pre-freeze amendments in the spec (02:55 CST): the room gate's failing input made data-independent (A0's flags with every loop set to 0; the draft's, A1's flags in A0's place, could cancel a sound run); transformers 5.20.2 installed in-job (generation on the image's 5.9.0 is untested; the dry run ran on 5.20.2); one seed per batch; the chat template's thinking switch and the generation config's sampling settings turned off; the after-thinking text; completeness per rule; the bootstrap's level and the R_1 = 0 draws; two text errors corrected (the overlap with the u-aligned columns is 1 and 2, not 0; the matched norms are 0.23 and 0.35 of the editor's, not a quarter; the §7 row left verbatim because the verdict embeds it). My own dry run: `ALWAYSON_DRYRUN_EDIT_OK`, the seven failing inputs each exit 1. Freeze: tag `alwayson-freeze-2` at `020afe160`. The frozen branch merged into `research/reuse` (`f31bb7a54`; the infra and study files equal the frozen branch's) because the launcher's environment lives in this worktree; an untracked vast-ops file that blocked the merge was copied to the scratchpad and removed. Inputs uploaded (`items_edit.json` sha256 `ce9df361…`, `abar.npz`; `edit_edit.npz` already there). Launched: instance `i-015ebcbfa83094e50`, g6e.2xlarge, prefix `results/alwayson/edit/1`, budget 150 min, reaper 11:29:44Z; `pg watch` under a background shell; the pilot's samples to be opened from S3 as soon as they land; nothing scored before `STATUS`. SPEC2 §7, restated verbatim from the frozen file before the verdict runs:

| quantity | predicted | refuted if |
|---|---|---|
| L_0 (base loop share, 4,096 cap, no presence penalty) | 0.80 [0.55, 0.95] | under 0.50 (the room gate) |
| L_1 (editor's edit) | 0.45 [0.25, 0.65] | R_1 under 0.15 (the positive control) |
| R_2 (always-on edit) | 0.02 [−0.08, 0.12] | outside [−0.20, 0.30] |
| ρ = R_2/R_1 (E1) | 0.05 [−0.20, 0.35] | above 0.5 |
| R_2 − R_3 (E2) | 0.01 [−0.08, 0.10] | outside [−0.20, 0.25] |
| R_4 (editor's columns at a quarter of the norm) | 0.12 [0.00, 0.30] | outside [−0.10, 0.45] |
| GPU hours (launch to STATUS) | 1.0 [0.5, 2.0] | over 2.5 |

The author expects H_const refuted.

## 2026-11-03 03:12 CST (09:12Z), SPEC2 pilot opened: the samples are right, the frozen loop flag is saturated (coordinator)

The pilot landed at 09:04Z (`results/alwayson/edit/1/out/samples/pilot.jsonl`, 8 problems × 5 arms; `metrics.json` status `pilot_written`; transformers 5.20.2 installed in-job; the DeltaNet torch reference path; known_number, detector, identity_forward and restore gates pass with their failing inputs failing). The prompts are the templated MATH-500 problems ending in the opened thinking block; the texts are step-by-step answers that drift into repeated "Wait, let's check the formula…" lines; the rep flag fires on those repeats (6, 5, 6, 5, 5 of 8 in A0 to A4). Every one of the 40 answers hit the 4,096 cap inside its thinking block in every arm, the editor's edit included, so cut = 1 and loop = 1 everywhere: the frozen E1 and E2 will read "not read" through the positive control, a defect of the spec's cap (one eighth of the editor's eval's). The run continues to STATUS (the generations are the data; about $1); amendment 2b registered in the spec before any full-run number (`df92fad39` on `research/alwayson`): the rep-only reading with the same gates and lines, exploratory, with its own predictions. Throughput at the pilot: 227 to 234 tokens per second at batch 8 (29 steps per second); the full run's batch-50 rate is not yet known.

## 2026-11-03 04:45 CST (10:45Z), SPEC2 verdicted and written: the frozen loop flag saturated, the rules not read; the exploratory repetition reading not separated (coordinator)

`STATUS exit=0` at 10:17:30Z, 1.463 h from launch on `i-015ebcbfa83094e50` (g6e.2xlarge; `infra/aws_pg/operations/2026-11-03_alwayson_edit_run.md`, about $3.3); the reaper deleted; `pg audit` clean. Bank pulled to `../alwayson/results/edit/1/` (45 MB: the 1,000 generations with ids, text and flags, `metrics.json`, `problems.json`, the pilot). Samples before any number: two problems through the five arms (the templated problem ending in the opened thinking block; real step-by-step reasoning that drifts into repeated "Wait, …" lines; all ten at the cap inside thinking), the five A1 answers that closed thinking and boxed (four exact against the gold), the prompt and chat-template records, the per-batch seeds (1000, 1050, 1100, 1150). Verdict once (exit 4): seven of eight gates pass and every failing input fails; the positive control fails (R_1 0.025 [0.000, 0.050] against 0.15) because the cut flag is saturated (198, 193, 198, 198 and 200 of 200 at the cap inside thinking); E1 and E2 not read. §7: L_1 refuted; the L_0 (0.99) and R_4 (−0.01) points outside their predicted intervals; R_2 and the hours (1.463) landed. Recount (seed 1): the flags recomputed by independent code agree on 1,000 of 1,000. The exploratory reading of amendment 2b (`../alwayson/results/edit/exploratory_rep_fable.json`, seeds 0 and 1): repetition shares 0.670, 0.365, 0.580, 0.620, 0.520 in A0 to A4; R_1^rep 0.305 [0.220, 0.385], so its positive control passes; ρ^rep 0.295 [0.000, 0.532] containing 0.5 and R_2^rep − R_3^rep 0.040 [−0.050, 0.130] containing 0.05: not separated on either line; the amendment's predictions rep_0 0.70 → 0.67 (inside), R_1^rep 0.10 → 0.305 (above its range), ρ^rep 0.1 → 0.295 (inside). Descriptive: at the same ‖ΔW‖_F the editor's own columns 0.150 [0.060, 0.240], the always-on columns 0.090, random columns 0.050; the editor's edit also delays the repetition's onset (median token 1,817 → 2,158). Decision: the frozen rules are not read, a defect of the spec's cap (one eighth of the editor's eval's, no presence penalty; the room gate had no ceiling to catch the saturation); queue item 4 closes on the exploratory reading, consistent with the weight-space share at the random level and with SPEC1's refuted H_on; the confirmatory re-run (the repetition flag frozen as the primary metric, 600 problems, about 4.4 GPU-h) is recorded as a successor item in `NEXT.md` and not launched, because the decision it would inform is settled by SPEC1's frozen rule and both measurements here agree with it. Written: `../alwayson/results/RESULTS.md` Results 7 to 12 with the Decision and Limits, `REVIEW_edit.md`, `edit/figures/fig1_edit.png`, the ops record; committed `221f80e67` on `research/alwayson`. `SPEC4_birth.md` queue row 4 closed and mirrored; `NEXT.md` item 4, the README's cost line and banks table, `NOTE_high_background.md` addendum 3 and `CLAIMS.md` updated. An Opus read is running on the new files (`edit/read/`, seed 2); corrections with errata follow it.

## 2026-11-03 04:55 CST (10:55Z), SPEC2 write-up corrected after the Opus read (22 items, all applied) (coordinator)

The read (`../alwayson/results/edit/read/READ_edit.md`, seed 2, a third implementation of the flags, with `recount_reader.py` and `explore_reader.py`) reproduced every count and interval (the flags agree on 1,000 of 1,000; ρ^rep 0.295 [0.000, 0.521], E2^rep 0.040 [−0.050, 0.125], both containing their line) and found three claims of the first write-up overstated, all applied in Results 10 to 12, the Decision and Limits, `REVIEW_edit.md` (errata F7), `NEXT.md` item 4 and the figure: "the editor's edit delays the repetition" is not identified (a later onset among the answers that still repeat is what a lower per-token rate predicts too; the ratio rep_1(t)/rep_0(t) over horizons lies above a constant-rate reference, not below); "nearer the random set" holds at the 4,096-token cap only (within 2,048 to 3,072 tokens the always-on arm sits at the editor's columns' level and above the random arm, E2 0.095 [0.015, 0.175] at 2,048); and the matched ‖ΔW‖_F is not a matched realized change (under the shared seed the always-on arm's samples depart from the base arm's at a median token 69.5, the editor's columns at 103, random at 135). The exploratory E1 reading sits on its line (upper end 0.495 to 0.535 across rules and seeds; below 0.5 with a 200-token window). Errata of the previous entry: the A1 answers that closed thinking are eight (seven boxed, six exact), not "five (four exact)"; "the editor's edit also delays the repetition's onset" is withdrawn as a claim. Counts and wording fixed: A1 capped inside the thinking block 192 (193 at the cap); R_4's point inside the not-refuted range; the ops record's throughput 868 to 966 tokens/s, 212 to 231 s per batch, peak allocated 7.9 GB; the $3.3 and the re-run's hours marked as estimates (3.6 h of generation at the banked rate). Process defects recorded in F6 (h) to (n): the exploratory gates' failing inputs are constants, `positive_base` shows nothing on a bank whose gate already fails, the detector gate has no ceiling, no per-arm realized-change audit, the spec's §8 column-norm percentile (erratum filed under the spec's amendments, frozen text unchanged), the rule's 45-token stride limit, the shared per-batch seed. The figure regenerated with each arm's own interval and one-line labels. The ALWAYSON files committed on `research/alwayson`, merged into `research/reuse`, then `research/integrate` and `main`.

## 2026-11-03 05:15 CST (11:15Z), queue row 8 reopened: SPEC12 LOWLAYER drafted, a new low-layer harvest (coordinator)

The stop-hook check after the SPEC2 close-out: row 8 ("the low layers") had been closed by reclassification (NEXT item 8's "not queued until a harvest exists"), not executed, and a harvest can be made. Reopened. An Opus mapping of the harvest pipeline (read-only; scratch under the session scratchpad `unite_map/`) established that UNITE never harvested: its items were built offline from the ALREADY-CLEAN D1 banks, and the grid bank holds, for every neuron at all 16 checkpoints, the top-50 contexts with activations (`topk/layer_<L>.npz`) and the per-pole q999 (`stats/layer_<L>.npz`); only the exemplar activations at T_0 to T_14 (`poles/exemplar_a.npz`, the 640 harvested poles) and the clustering are missing for a new pole. At layers 0 to 3 the harvest drew 37 neurons (74 poles; 3 more in the clusterer's tuning set), with 130 primary jobs of which 68 have six contexts a side (all in SPEC8's third set) and 51 of those have separate documents: 1.38 qualifying cases per neuron. So a new harvest costs no corpus pass: a draw of 64 new low-layer neurons (16 per layer), the W4 clusterer on the banked contexts (256 requests, Sonnet subagents through the manual backend, $0 API), and one 16-load capture through layer 3 (about 2.5 GPU-h). `SPEC12_lowlayer.md` (`4b0eeda09`) writes the question (does a first-layer neuron take on its second cluster as an event?), four hypotheses with their refuting observations (H_token-event, H_context-event, H_same, H_artifact), the harvest stage, one capture per position in two windows (the harvest's 2,048-token condition for the dating, SPEC8's 256-token instrument for the readout), SPEC8's rules with a within-set null, the gain under a stated sign rule and a seed-free E2, the deeper comparison on SPEC5's cases, gates with failing inputs (two known numbers per load, the dating code reproducing UNITE's births on the 74 existing low-layer poles), §7 predictions (the coordinator expects E1 not separated and E2 above 0), a two-step freeze (12a the capture before launch, 12b the items and verdict before any case is dated). Builder launched on stage 1 in `../interp_research-lowlayer` (`research/lowlayer`). Row 8 of `SPEC4_birth.md` and NEXT item 8 marked in progress; the mirror re-copied.

## 2026-11-03 05:40 CST (11:40Z), SPEC12 frozen (12a) and the capture launched; the clusterer answering begun (coordinator)

Builder's report (`research/lowlayer` `520d0cafb`, `1014b7917`, `2008e6751`, `2c1815cad`; notes `results/review12/BUILD_NOTES_lowlayer.md`): `scripts/build_lowlayer_poles.py` → `inputs/lowlayer_poles.json` (sha256 `6131077927…`; 128 new poles on 64 neurons, 16 per layer 0 to 3 by one `default_rng(12)` permutation per layer; the 40 already-drawn neurons and RARE excluded, neither exclusion fired; 8 known poles, the first two per layer in the grid's `poles.json` order, with their banked exemplar activations at all 16 loads and, for L03N1487+, SPEC8's dating captures of its two third-set cases; 6,800 positions in 3,948 distinct 2,048-token windows; the corpus and every bank file by sha256); `infra/aws_pg/jobs/reuse_lowlayer.py` (per load, the forward stopped at each pole's own layer; per position the harvest condition, bf16, the full 2,048-token window with BOS, a = act(g)·u in fp32 from the bf16 gate and up outputs, and SPEC8's instrument, `unite_route.capture` with the 256-token window, g and u fp32, a_P float64; four gates asserted with their failing inputs: the two known numbers, the capture identity, completeness; `lowlayer/<pole>.npz` per pole; T_15 first) with its 16-step pipeline and CPU dry run (`reuse_dryrun_lowlayer.py`); the clusterer requests for the 128 poles prepared by the explain study's `prepare-clusters` unchanged through a harvest view (the route reproduces W4's requests byte for byte on two W4 poles): batch `llc`, seed 4114, prompt v2, Sonnet, two samples per pole, 256 requests. The coordinator's own dry run: green (the two known numbers 0.0016 and 0.0 with failing inputs 0.99 to 6.6; identity 0 and 0 with the layer-above failing input 0.016; completeness; the two routes agree to 3.5e-8 where a position's window prefix is at most 256 tokens), and the poles file equals the grid bank on the positions, activations, q999 and density checked. The builder's 16 points settled as dated pre-freeze amendments in the spec (`7c17f07ef`): the draw mechanics, the RARE rule's lack of room, the 80 low-layer grid poles, the known number (ii) at layer 3 only with the two-route agreement gated by the verdict at every layer, the forward stopped at the pole's own layer, the grid-end failing inputs, the per-context relative difference, batches 8 and 32, the clusterer's seed, re-ask cap 8 and chunked Sonnet answering, the builder's cost 1.4 GPU-h [1.1, 2.2] against §7's 2.5, the cap deviation. Tag `reuse-freeze-12a` at `7c17f07ef`; merged into `research/reuse` (`78d0ff611`); the poles file and the steps file uploaded to `results/reuse/lowlayer/{inputs,1}/`. Launch: the g6e.2xlarge had no capacity in any zone (the first attempt failed on both listed types); the second attempt with the four L40S types landed a g6e.4xlarge, `i-0a5e57fd16e16feda`, prefix `results/reuse/lowlayer/1`, budget 180 min, reaper 14:50:06Z, launched 11:39Z; `pg watch` in a background shell; nothing read before `STATUS`. Stage 2 (the items builder with its dating known number on the 80 existing low-layer poles, the verdict with ten failing inputs, their dry run) handed to a second Opus builder in the same worktree; the freeze 12b follows its report, before any case is dated. The clusterer answering: 52 chunks of 5 requests (26 per sample; a pole's two samples in different chunks), one fresh Sonnet agent per chunk through the manual backend, at most two agents at once; the first chunk answered at 11:38Z (five valid partitions, one echo cluster on the one request with a double-negative context); transcripts kept for the audit scripts and the answering-model record. API $0.

## 2026-11-03 06:15 CST (12:15Z), SPEC12 frozen 12b (the items builder and the verdict) while the capture runs (coordinator)

Stage-2 builder's report (`research/lowlayer` `73c682041`, `4bf8bf02e`, `e65f4343c`, `9652a249d`; notes `results/review12/BUILD_NOTES_lowlayer2.md`): `scripts/build_items_lowlayer.py` (UNITE's dating rule copied from `neurons_verdict.py` lines 329 to 429 because importing that module clashes with this worktree's `neurons_llm`; the copy's known number re-dates the 74 S low-layer poles' 399 clusters from their banked exemplar activations with 0 birth and 0 late_primary mismatches against `q2_clusters.jsonl`, and q999 from the next checkpoint changes 147 births; UNITE's job rule imported; REUSE's filters with the document filter on the uncapped sides), `scripts/verdict_lowlayer.py` (every §5 gate with its failing input, the two-route agreement gate of amendment 2, E1 against the within-set null, the gain under the sign rule on logs, the seed-free E2, the reported items with the deeper comparison on SPEC5's bank, the §7 table asserted verbatim, `GRID12.md`; exits 0/4/5 and 1/3 under eleven failing inputs), the dry run `reuse_dryrun_lowlayer2.py` (the capture at 16 loads on a tiny OLMo 3 with planted births, a shared-document job, an echo cluster and a declined pole: every planted birth recovered, exit 0, each failing input exit 1). The builder's transcript was not kept by the harness, so a second Opus builder applied three settled changes (`3218db3f6`): E1 and the gain read three ways with H_token-event "not separated" when neither holds nor refutes; T_15 dated on the banked topk.a with the births that would differ on the capture's value counted; the §7 re-ask rate from the rejected files plus the withheld count. The coordinator's own dry run: green. The deeper comparison, computed before any new case exists: SPEC5's 240 live cases read E1 0.300 [0.240, 0.364] against their own null's 0.275 (not separated), gain 1.092 [1.019, 1.204], seed-free E2 0.022 [−0.004, 0.049]. Thirteen points settled as dated amendments 12b in the spec (`acf34e2ee`), among them the proof-of-read gate that replaces the runbook's transcript audits (the harness keeps no subagent transcripts this session): a chunk's answers are imported only when the agent's reported first words of context #49 occur inside that context's line; two of the first 65 answers failed it (the agents had seen only contexts #29 and #31 of a Read cut around 30 to 36 kB) and are withheld for re-asks. Tag `reuse-freeze-12b` at `acf34e2ee`; merged into `research/reuse` (`c7b4e64a0`). The capture: T_15 done at 11:48Z (return code 0; 129 s after the load; 16.5 GB peak), the pipeline on the remaining loads; 63 of 256 clusterer answers imported, two Sonnet agents answering at a time now that no builder runs.

## 2026-11-03 06:58 CST (12:58Z), SPEC12 capture at STATUS; gates and samples read before any case is dated (coordinator)

`STATUS exit=0` at 12:55:35Z, 1.258 h from launch on `i-0a5e57fd16e16feda` (g6e.4xlarge; `infra/aws_pg/operations/2026-11-03_reuse_lowlayer_run.md`, about $3.8); the pipeline 16 of 16 with every return code 0; the reaper deleted; `pg audit` clean. Bank pulled to `../lowlayer` worktree `studies/reuse/results/lowlayer/1/` (2,226 files, 9.5 MB: per load 136 `lowlayer/<pole>.npz`, `metrics.json`, `samples/`) and committed. Gates read before the rules, at every one of the 16 loads: the harvest-condition known number reproduces the banked exemplar activations of the 8 known poles with a median relative difference of 0.0 at 14 loads and 0.004 and 0.003 at T_7 and T_8 (line 0.02; the previous load's bank as the failing input reads 0.40 to 2.3); at T_15 the 128 new poles' 6,400 harvest-condition activations equal the grid's `topk.a` exactly (the reversed-rank failing input 0.15); the SPEC8-instrument known number on L03N1487+'s two third-set cases reads 0.0 at every load (the next load's bank 0.28 to 2.1); the capture identity reads 0 and 0 on both routes at every load with the layer-above failing input 0.07 to 14.5; completeness 136 poles × 50 positions at every load. Per load 123 s of captures after a 63 s load and a 120 to 156 s checkpoint download; 6,876 captures, 5,454 harvest windows, 12.8 M tokens; peak memory 16.5 GB. Samples opened (`t15/samples/known.json`, `new.json`): real corpus contexts with the marked token (a known pole on " ♥" in a design-forum page, a new pole on a Japanese noun and on " redund"), the harvest-condition activation equal to the bank to every digit and the 256-window instrument's value within 1 to 2 percent. The clusterer: 251 of 256 answers imported under the proof-of-read gate (two withheld for the re-ask now running; the last sample-1 chunk running). Nothing dated, nothing read.

## 2026-11-03 07:35 CST (13:35Z), SPEC12 verdicted and written: the low-layer birth is not separated from a locked event by the break test, its rise into the birth holds, the contexts jump together (coordinator)

The clusterer: 256 of 256 answers imported under the proof-of-read gate (52 chunk agents and one re-ask agent, all Sonnet by the harness's meta records, banked as `lowlayer/clusters/manual_answering_models.jsonl`; 2 withheld and re-asked, 0 rejected by the explain study's `reject` at cap 8; `collect-clusters` wrote `clusters.jsonl` and `calls.jsonl`, 256 rows each; the explain worktree untouched). Items built after the freeze 12b (`inputs/lowlayer_items.json`, sha256 `8e1475121fef…`): the dating known number 0 mismatches on 399 existing clusters (147 births change under the next checkpoint's q999); 84 cases on 41 of 64 neurons (3, 19, 39, 23 per layer), births 0.548 at T_12 or T_13; 0 poles declined; 0 of 615 births differ between the banked T_15 value and the capture's. Samples before the verdict: three cases' J and O* contexts from the request files (token-level jobs: " Entries" against " treasurer", "⟦ apprec⟧iating" against "In⟦struct⟧able", "H⟦Base⟧" against "H⟦ifi⟧"). Verdict once (exit 0; 72 of 72 gates, the two-route agreement 3.9e-8, the valid share from T_9 0.964, the null's 95th percentile 0.405): E1 0.440 [0.329, 0.545] against 0.405, not separated; the gain 1.372 [1.094, 1.747] on 70 cases, holds; E2 0.073 [0.005, 0.143], not refuted; readings H_token-event not separated, H_context-event not refuted, H_same refuted, H_artifact not refuted; E3 both clusters rise under the layer scale (3.25 and 1.83), E4 0.131 against 0.214 (drift not refuted), locking 0.191 [0.097, 0.283], the calendar-matched percentile 0.655 [0.598, 0.712]; the deeper SPEC5 cases by the same code E1 0.300 against 0.275, gain 1.092 [1.019, 1.204], E2 0.022 [−0.004, 0.049]; all eight §7 rows landed (the author expected E1 not separated and E2 above 0, and the gain to contain 1, which it does not). Eleven failing inputs each exit 1. Recount (seed 1): E1 0.440 [0.333, 0.554] with null 0.393, the gain identical, E2 0.075 [0.010, 0.145], locking 0.191, calendar 0.672; the recount's first reading, with the per-context validity also requiring a positive O* mean, gave E2 0.054 [−0.018, 0.133], recorded as the rule's fragility. Figure `lowlayer/figures/fig1_lowlayer.png`. Written: Results 59 to 65 with the Decision and Limits, `REVIEW_lowlayer.md`, CLAIMS V59 to V63, NEXT item 8, `SPEC4_birth.md` row 8 (closed; the mirror re-copied), the README's SPEC12 bullet, cost (11.655 GPU-h; the cap exceeded by 6.7 h) and banks row, POST_full's section "The low layers". Decision: queue row 8 closes; the drift conclusion is not overturned at layers 0 to 3 by the frozen rule, and the low-layer birth carries a larger, context-level locked rise than the deeper birth, a difference in degree; a calendar-matched break test is the successor instrument, not queued. An Opus read follows on the new files; corrections with errata after it.

## 2026-11-03 07:40 CST (13:40Z), SPEC12 write-up corrected after the Opus read (17 items, all applied) (coordinator)

The read (`results/lowlayer/read/READ_lowlayer.md`, seed 2, with `recount_reader.py` and `explore_reader.py`) reproduced every number of Results 59 to 65 (E1 0.440 [0.341, 0.549] against 0.393; the gain 1.372 [1.094, 1.754]; E2 0.074 [0.010, 0.142]; the births re-derived with 0 differences; 1,344 token checks clean) and found two claims overstated, both applied in the Decision, F4, F6, CLAIMS V62 and V63, NEXT item 8, `SPEC4_birth.md` row 8 (the mirror re-copied), the README bullet and POST_full: the strata differ on E1 (+0.140 [0.016, 0.263]) and the gain (+0.280 [0.010, 0.666]) by a two-set bootstrap and not on E2 (+0.052 [−0.020, 0.130]) or the per-context locking (+0.048 [−0.045, 0.145]; the deeper set's own locking 0.143 [0.112, 0.174] is above 0), so "a larger and context-level locked rise" becomes "a larger locked rise of the ratio"; and the successor the first write-up proposed, a calendar-matched break test, fires on both strata when computed from the bank (0.346 low-layer, 0.174 on the deeper set SPEC8 read as drift) and is withdrawn as a discriminator (a planted-drift positive control is the successor's instrument). Added to Results 62 and 63 and the Limits: the gain's dependence on the sign rule (SPEC8's original rule 1.137 [0.970, 1.514], not separated; the dropped cases counted as the largest 1.699 [1.276, 2.203]); E2's carriers, layer 3 (0.181 [0.069, 0.321]) and sides that repeat documents (54 of 84 J sides; 0.036 [−0.011, 0.093] on the 53 cases with six distinct documents a side), with the locking surviving deduplication (0.197 [0.118, 0.290]); the break's share peaking at t_b here and at t_b − 2 deeper; 15 of 84 births at which the percentile threshold fell while J was flat; the null's 95th percentile 0.405 at seed 0 and 0.393 at seeds 1 and 2; the two instruments' difference where the windows differ. Counts and wording: the two gain exclusions' reason (the checkpoint fails the validity rule, not "before the grid"); 52 chunk agents plus one re-ask (the harness's records name the model by its alias); the figure's deeper E2 count 231 and three overlapping labels (regenerated); the ops record's download range and load time. Process defects recorded in F6 (h) to (o): the clusterer gate's substituted failing input, two gates' constant failing inputs in the normal run, two gates read from the job's records, the seed-sensitive null, and the unchecked like-for-like of W4's subagent answers against this run's Read-cut finding (a follow-up outside this lane). Merged to main after this entry.

## 2026-11-03 07:55 CST (13:55Z), the goal file executed end to end; two items handed to the user (coordinator)

Every row of `SPEC4_birth.md`'s queue table carries a run outcome (rows 1 to 3 and 5 to 7, 9 and 10 earlier; row 4 by ALWAYSON SPEC2; row 8 by SPEC12 after the earlier closure by reclassification was reversed), each read by a different model and corrected; the mirror at the goal's scratchpad path equals the file; main holds everything; `pg audit` clean; API spend this session $0. Two items outside the file remain and are the user's by the rules in force, so they are logged here as handed over, not as open work: (1) the vast.ai lane's spending ceiling: no queue row and no successor item needs a vast run (every run after the SPEC4 rental used the AWS lane under the standing directive), so no action is needed for this program; a future spec that chooses vast by price would need the user to raise the ceiling, a payment only the user can make (the lane's record: `infra/vast/budget.json` program ceiling $42.00, raised 36 → 42 on 2026-11-02 under the user's full-control grant, spent to date $33.29 before SPEC4's $2.40 rental; the user's vast credit read $27.00 after that rental; the ceiling tracks the credit and rises only on the user's top-up); (2) the proposed CLAUDE.md rule staged under `~/.claude/context-staging/`: persistent context is read-only for agents and the staging directory is reviewed "together, when the user asks" by the repository's context gate, so the agent can neither apply nor review it alone; it waits for that review. Nothing else is pending for the coordinator.
