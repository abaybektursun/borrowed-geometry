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
