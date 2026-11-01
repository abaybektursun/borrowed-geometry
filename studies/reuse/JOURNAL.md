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
