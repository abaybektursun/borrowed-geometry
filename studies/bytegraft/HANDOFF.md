# BYTEGRAFT handoff, 2026-11-07, updated 2026-11-08 for SPEC v2.7, 2026-11-09 before the rehearsal, and 2026-11-10 (§0, phase 2)

Read `MISSION.md` first. Its words table governs this file.

## 0. Start here (2026-11-10, phase 2)

Before anything else: `MISSION.md`, section 'Read this first: an instruction to the model doing this work'.

Phase 1 (patches inside S, an LLM editor against gradient descent) closed on 2026-11-10: its results are in `JOURNAL.md` up to "Phase
1 closes; the direction changes" and in (a) below. The plan of record for phase 2 is `GRAFT.md`; read `MISSION.md` first, to its end.

The `/goal` text of the editor (goal texts v1 to v7 in `infra/pg/bytegraft_loop.py`) and `PREREG_1.md` describe phase 1. The owner's
words of 2026-11-10 in §2 come after them and govern where they differ.

**(a) What phase 1 measured.** Exploratory: smoke_7's items, the throwaway seed. `check` is smoke_7's `check_r3` (2,400 items, S 14.42);
intervals are paired within task, 10,000 draws, seed 20261105 (`results/arms_1m/arms_1m.json`).

| what | reading | file, key |
|---|---|---|
| S and F, 1,200 published items | 23.83, 54.33 | look2 `steps.twin_S`, `steps.twin_F` `.C_decode.C` |
| body swap split, log-odds at S's first wrong byte | attention +0.06, MLP +1.81, whole +3.00, interaction +1.13 (about 38%) | `results/body_split_logodds/body_split_logodds.json` |
| DARE 1% × 100; half of Δ | 0.00, below S; 31.5 | rehearsal `stage_a.json`; look2 `steps.twin_alpha_0.5` |
| the editor's 8.5M neuron patch and the matched gradient ranking, `check` | 25.54 and 26.29; difference −0.75 (−2.71 to 1.21) | `results/explore_pre_2/check_gain.json` |
| LoRA rank 1 on 112 matrices, α 32, 5.5M tokens, `check` | rate 3e-5 24.92, 1e-4 32.04 (+17.62), 3e-4 32.88, 1e-3 27.50 | `arms_1m.json` `runs.m1m_lora_lr*` |
| LoRA 1e-4 against the editor's 8.5M patch | +6.50 (4.83 to 8.21) with 11 times fewer numbers | `m1m_lora_lr1e-4_1_minus_explore_pre_2` |
| neuron arms at about 10⁶, `check` | gradient ranking 22.12 (at 1e-4 24.04), random 18.08 | `arms_1m.json` `runs.m1m_*` |
| component map of the LoRA patch P0 | MLP terms 75% of the log-odds gain, attention 42% (0.31 in layer 0) | `results/components_1/components_1.txt` |
| 32 of P0's terms refitted at 278,528, `check` | top 32 by drop 29.00; random 32 22.62, 27.46; all 112 refitted 33.25 | `runs.components_1`, `runs.components_2*` |
| LLM editor compressing P0 (`compress_pre_1`) | 30.42; minus the top 32 at seed 2 +1.42 (0.17 to 2.67), at the editor's seed 0 (29.96) +0.46 (−0.71 to 1.62) | `runs.compress_pre_1`; `components_3b` `check/1`, `JOURNAL.md` |
| LLM editor from S, 51 rank-1 terms (`explore_pre_3`) | 26.83 at 380,928; minus LoRA on layers 8 to 15 −2.67 | `runs.explore_pre_3`, `explore_pre_3_minus_m1m_lora_l8_15_1` |
| character edits under every patch, `check` | ins, del, sub, swap_char at most 10.0 for every patch; F on `dev` 20, 28, 12, 2 | `per_task` of `arms_1m.json`, `check_gain.json` |
| patches on O (1,200 published items) | O 22.00, F's body 26.00; the editor's patch 33.92; LoRA 1e-4 33.67; never saw F 30.00 | `o_transfer/o_transfer_{1,4,5}/out/metrics.json` `steps.<state>` |
| S's body against O's | equal by hash on 176 tensors | `results/smoke_ids_1/` |
| `letters_1` (phase 2, G1): middle letters of 594 held-out words of 6+ letters, ridge, layer by validation | own byte S 0.948, F 0.976; encoder at the word's last byte 0.13, 0.15; body's last row S 0.15, F 0.17, O 0.17; most frequent letter 0.12; first letter at the encoder's last byte S 0.17, F 0.68; exit 1 at the own-byte control's 0.95 line, every result saved | `probe/letters_1/out/metrics.json` `best`, `positive_control`; `JOURNAL.md` |

**(b) What is running** (checked 19:01Z, 2026-11-11: still one instance, Run H's `i-04ecee212db1df94c`, last heartbeat 19:00:50Z, no
STATUS. Earlier line, 18:36Z: `aws ec2 describe-instances`, running or pending, returned one instance,
`i-04ecee212db1df94c`, g6e.2xlarge, launched 18:34:32Z, prefix `join/diff_3h` (`diff_3` Run H), first heartbeat 18:35:22Z, no STATUS;
Run M's `i-0dda763a078e9bc38` terminated. Earlier lines: 17:28Z none, 16:42Z both `diff_2` instances running (heartbeats 16:42:30Z
and 16:42:29Z), 15:34Z none (`diff_1`'s `i-02a8204af420885d7`
terminated), 14:03Z none, 13:17Z none (`map_1`'s
`i-00bca503a2da62dec` terminated),
11:00Z none (`srows_1`'s `i-007e26cb5a2ba55b7` and `dist_1`'s `i-097b4901c623e88b0` terminated; the seeding job's
`i-0b90df3db146d55c2`, m7g.medium, `seed/dist_1`, DONE 09:40:28Z, no longer listed), 08:44Z none, 07:32Z none, 06:00Z none,
04:59Z none, 01:00Z none, 23:50Z the bench server, 23:20Z and 21:12Z none).

| prefix under `results/bytegraft/` | instance | state |
|---|---|---|
| `join/diff_3h`: `diff_3` Run H, rotations at stage 1's end against their direct-write controls (`GRAFT.md` first steps, 24) | `i-04ecee212db1df94c`, g6e.2xlarge | running since 18:34:32Z (EC2 launch); heartbeat 18:35:55Z; no STATUS; not read |
| `join/diff_3m`: `diff_3` Run M, the direct-write controls of the join on `main` (`GRAFT.md` first steps, 23) | ended | STATUS `exit=0` written 18:27:56Z; read, `JOURNAL.md` |
| `join/diff_2a`: `diff_2`'s run A, the fresh read and the direct-path controls at stage 1's end (`GRAFT.md` first steps, 22) | ended | STATUS `exit=0` written 17:15:21Z; read, `JOURNAL.md` |
| `join/diff_2b`: `diff_2`'s run B, the 50% and 10% hosts and the rotation maps (`GRAFT.md` first steps, 22) | ended | STATUS `exit=0` written 17:12:06Z; read, `JOURNAL.md` |
| `join/diff_1`: only F's difference from S, mapped, added to stage 1's end at the deciding rows through five closed-form maps, with the weight-difference arm (`GRAFT.md` first steps, 21) | ended | STATUS `exit=0` written 15:19:17Z; read, `JOURNAL.md` |
| `join/map_1`: F, S and `main` joined into stage 1's end through closed-form per-layer maps of the attention outputs (`GRAFT.md` first steps, 20) | ended | STATUS `exit=0` written 12:57:20Z; read, `JOURNAL.md` |
| `join/dist_1`: the no-map join with `main`, stage 1's end, 50% and 10% of the token model's training as host (`GRAFT.md` first steps, 19) | ended | STATUS `exit=0` written 10:52:14Z; read, `JOURNAL.md` |
| `join/srows_1`: the no-skill donor scaled row by row to F's landed size at the deciding rows (`AUDIT_2026-11-11b.md` §1) | ended | STATUS `exit=0` written 10:09:52Z; read, `JOURNAL.md` |
| `bench/bench_3`: the bench server for `q_token_rows` (O's prompt rows written into F at one point; `GRAFT.md` first steps, 18) | ended | 20 requests; stopped by `stop.json`, STATUS `exit=0` written 08:26:13Z; read, `JOURNAL.md` |
| `pair/pair_1`: O, F, the F join and the S join on 400 Jeopardy questions and 240 fresh CUTE items | ended | STATUS `exit=0` written 07:23:32Z; read, `JOURNAL.md` |
| `bank/jeopardy_1`: the question set banked (CPU, m7i.large) | ended | STATUS `exit=0` written 06:36:55Z; read, `JOURNAL.md` |
| `join/join_4`: F's writes only at the context rows or only at the deciding rows, and at the deciding rows by layer range | ended | STATUS `exit=0` written 05:50:32Z; read, `JOURNAL.md` |
| `join/join_3`: the join under strict scoring, with a size-matched no-skill donor and F's writes from another item | ended | STATUS `exit=0` written 04:45:55Z; read, `JOURNAL.md` |
| `pointer/pointer_1`: the "which word" interchange in F, S + P0, O + P0 and between them (G5) | ended | STATUS `exit=0` written 20:26Z; read, `JOURNAL.md` |
| `rand/rand_1`: spell and three character tasks on real words and random strings, S, S + P0, F, O | ended | STATUS `exit=0` written 21:09Z; read, `JOURNAL.md` |
| `connector/connector_1`: the letter connector on F and S + P0 | ended | STATUS `exit=0` written 21:57Z; read, `JOURNAL.md` |
| `tails/tails_1`, `tails/tails_2`: neuron events from F and S + P0 into S | ended | `tails_1` `exit=1` at part A (an unmeasured 1e-4 line); `tails_2` `exit=0` 22:38Z; read, `JOURNAL.md` |
| `pointer/pointer_2`: the per-word state as a direction | ended | STATUS `exit=0` written 22:39Z; read, `JOURNAL.md` |
| `connector/connector_o_1`: the letter connector with the token model as host | ended | STATUS `exit=0` written 23:14Z; read, `JOURNAL.md` |
| `heads/heads_1`: attention head writes from F and S + P0 into S, and from F into O | ended | STATUS `exit=0` written 23:47Z; read, `JOURNAL.md` |
| `bench/bench_1`: the instrument server (`GRAFT.md` first steps, 8) | ended | served 68 requests from 23:18Z; stopped by `stop.json`, STATUS `exit=0` 00:36Z; five questions read, `JOURNAL.md` |
| `join/join_1`: the token model joined to F during generation | ended | STATUS `exit=0` written 00:52Z; read, `JOURNAL.md` |
| `probe/letters_1` | ended | STATUS `exit=1` written 19:40Z (`positive_control_failed`); read, `JOURNAL.md` |
| `explore/components_3b` | ended | STATUS `exit=0` written 16:38Z; read, (a) |

No other prefix under `results/bytegraft/` has a heartbeat without a STATUS, apart from `lease/1/sleep` and `lease/1/killloop`
(2026-11-07, ended by the scheduled stop, by design).

Phase 1's last reads, built and dry-checked, not launched: `fresh_1` (every stored patch on `check_r4`, which no run has read, S in the
same job, `--reproduce compress_c2` first; g6e.2xlarge, about 1.7 instance-hours; launch after `components_3b` commits) and
`o_transfer_6` (g6e.4xlarge). Both are journaled when read; nothing else of phase 1 is scheduled.

The coordinator's decision of 2026-11-10 on `fresh_1` and `o_transfer_6`. Conventional version: a confirmation read on fresh items.
Doing it: no. Intention: none that changes a next step; the seed-matched read (`components_3b` check 1: 29.96; the editor's patch minus
it +0.46, −0.71 to 1.62) already closes phase 1's one open lead as a tie, and a further read would only make a closed number more
certain. Both stay built and are not run unless the owner asks.

The full-precision LoRA run (`m1m_lora_fp32_1`, rate 3e-4, all 112 matrices, fits in fp32, read 16:24Z from its `out/`): dev 38.00
(`commits/1/items.parquet`), `check` 34.54 (`check/1/totals.json` `totals.C`), +20.13 over S (18.33 to 21.88), 582 / 99. The bf16 run
at the same rate (`m1m_lora_lr3e-4_1`): dev 36.50, `check` 32.88. fp32 minus bf16 on `check` +1.67 (0.17 to 3.21), 198 / 158 (pairs by
`check_gain.py`'s `pair`, one generator seeded 20261105 for these two pairs; not yet in `arms_1m.json`). The four character tasks under
fp32: ins 1.5, del 5.5, sub 4.0, swap 0.5. `break_rate` 0.041 against 0.024.
```bash
E=s3://pg-lineage-769063704696/results/bytegraft/explore
BG_LOG=<log> bash infra/aws_pg/bg_launch.sh 60 120 infra.aws_pg.jobs.bytegraft_look2 --type g6e.2xlarge --weights models--allenai--Bolmo-1B-Stage1,models--allenai--dolma2-tokenizer --s3-prefix results/bytegraft/fresh/fresh_1 --args " --out /work/out --part fresh --check s3://pg-lineage-769063704696/results/bytegraft/bank/smoke_7/season_1/scorer/check_r4.jsonl --patch compress_c2=$E/compress_pre_1/out/commits/2/ --patch compress_c1=$E/compress_pre_1/out/commits/1/ --patch top32_seed2=$E/components_1/out/commits/1/ --patch all112_refit=$E/components_2/out/commits/1/ --patch lora=$E/m1m_lora_lr1e-4_1/out/commits/1/ --patch lora_l8_15=$E/m1m_lora_l8_15_1/out/commits/1/ --patch explore3_c2=$E/explore_pre_3/out/commits/2/ --patch top32_seed0=$E/components_3b/out/commits/1/ --reproduce compress_c2 --pair compress_c2,top32_seed2 --pair compress_c2,top32_seed0 --pair top32_seed0,top32_seed2 --pair compress_c2,compress_c1 --pair compress_c2,lora --pair all112_refit,lora --pair explore3_c2,lora_l8_15 --pair explore3_c2,top32_seed2"
BG_LOG=<log> bash infra/aws_pg/bg_launch.sh 60 120 infra.aws_pg.jobs.bytegraft_look2 --type g6e.4xlarge --weights models--allenai--Bolmo-1B-Stage1,models--allenai--Bolmo-1B,models--allenai--OLMo-2-0425-1B,models--allenai--dolma2-tokenizer --s3-prefix results/bytegraft/o_transfer/o_transfer_6 --args " --out /work/out --part otransfer --bank-s3 s3://pg-lineage-769063704696/results/bytegraft/bank/smoke_7/season_1/ --patch compress_pre_1_c2=$E/compress_pre_1/out/commits/2/ --patch components_1_c1=$E/components_1/out/commits/1/ --patch m1m_lora_lr1e-4=$E/m1m_lora_lr1e-4_1/out/commits/1/ --patch m1m_lora_l8_15=$E/m1m_lora_l8_15_1/out/commits/1/ --patch explore_pre_3_c2=$E/explore_pre_3/out/commits/2/"
```

**(c) Next, in order** (`GRAFT.md` "First steps"; each states its cost and what it decides before it runs).
0. State at about 20:00Z, 2026-11-11: `diff_3` Run H ran and is read (`JOURNAL.md`, last entry; `i-04ecee212db1df94c`, 18:34:32Z to
   19:49:39Z, 75 minutes against the plan's 53 for the decodes; 18 known answers passed;
   `results/bytegraft/join/diff_3h/out/metrics.json` `steps.summary.sentences`). The attention-write rotation works only as a direct
   write (0.225 against its control's 0.325). The residual rotation at layer 11 raises H on the edit tasks from 0.075 to 0.194, +0.0875
   beyond its direct-write control, printed "carries; the body takes part; does not follow the item" (+0.050 over its other-item control
   on 80 items, interval through 0); exploratory, one arm of five. Nothing is running (checked 19:55Z, `aws ec2 describe-instances`).
   Next: `GRAFT.md` first steps, 26 (`diff_4`, the fresh read of the layer-11 rotation), written before its launch. Compute: 87.89
   instance-hours over 125 runs, 16.20 over 30 in phase 2, plus the seeding job 0.06
   (`infra/aws_pg/operations/2026-11-10_bytegraft_compute.md`).
   Earlier line, 19:35Z: the character-edit line is closed (`JOURNAL.md`, the entry before Run H's). `chain_1` exited at start (a
   launcher fault, removed in `9afe8ae54`); `chain_2` (`i-02952bd929eba9f73`, g6e.4xlarge, 19:17:04Z to 19:26:29Z, 5 known answers
   passed): at 1B spelling, editing the letters and rebuilding the word do not compose; the chain reads 0.050 (F) and 0.006 (O) on the
   four character edits, below the direct route in F (−0.094, −0.1625 to −0.0375); printed "the chain is not above the direct route"
   (`results/bytegraft/chain/chain_2/out/metrics.json` `steps.results.chain`). Running (checked 19:31Z, `aws ec2 describe-instances`):
   `diff_3` Run H, `i-04ecee212db1df94c`, since 18:34:32Z, last heartbeat 19:31:39Z, no STATUS; not read. Compute: 87.59
   instance-hours over 125 runs (Run H's 0.94 so far), 15.90 over 30 in phase 2, plus the seeding job 0.06
   (`infra/aws_pg/operations/2026-11-10_bytegraft_compute.md`).
   Earlier line, 19:05Z: the fifth independent audit is done and applied (`AUDIT_2026-11-11e.md`, commit `980e6f5ea`,
   merged `73591d14f`; no model run; `JOURNAL.md`, the entry before the chain runs'). Every `diff_2` and `diff_3` Run M number recomputes and every printed
   sentence came from a rule frozen before its launch, but "the join on `main` is above the published method" does not count: `P2` is a
   token-readout form of proxy tuning, not the published byte-level form, and the donor alone reads 0.631 against the join's 0.594 (join
   − F −0.0375, −0.106 to +0.031). What holds: the join brings `main` to the donor's level, and `main`'s MLP blocks, reading F's
   attention outputs, carry about two thirds of its gain beyond a direct write of the same changes. At H the body adds no accuracy that
   is shown. Its 14 corrections are applied in `JOURNAL.md`, `GRAFT.md`, here and in `meta/META.md` (tag `[corrected 2026-11-11, AUDIT e
   §8.<n>]`), each checked against its evidence first; one rule added to "How we size work" and one line to `meta/META.md`: a comparison
   sentence names the method's published form and the donor-alone number. `PT` (proxy tuning with the byte experts) was not built
   (`GRAFT.md`, the decision note under step 24). Running (checked 19:01Z, `aws ec2 describe-instances`): `diff_3` Run H,
   `i-04ecee212db1df94c`, g6e.2xlarge, since 18:34:32Z, last heartbeat 19:00:50Z (S3 time), no STATUS; not read. Being built: step 25
   (`chain_1`, the character edits).
   Earlier line, 18:40Z: `diff_3` Run M ran and is read (`JOURNAL.md`, the entry before the fifth audit's). `bytegraft_join` at
   `659f07276` on
   `research/bytegraft-tails`; `i-0dda763a078e9bc38`, g6e.2xlarge, 17:52:22Z to 18:27:56Z; 16 known answers passed; reviewed before
   launch (`review_2026-11-11_diff3m.md`, 0 W, 0 C, 5 N). On `main`, on the 160 edit items
   (`results/bytegraft/join/diff_3m/out/metrics.json`
   `steps.summary`; `results/diff_3/recompute.json`): the replace-form join at the deciding rows reads 0.594 against `main` alone's
   0.100; a direct write of the same landed changes to the final norm's input reads 0.263; join − control +0.331 (0.250 to 0.4125),
   printed "the body takes part; share 0.329 (0.171 to 0.481)". The writes at layers 0 to 11 have no direct effect (−0.006) and still
   carry +0.156. Proxy tuning on body outputs reads 0.256; the join is +0.3375 above it, printed "the join on main is above proxy
   tuning on body outputs". So on shared coordinates about two thirds of the join's gain come through `main`'s MLP blocks reading
   F's attention outputs; the join reaches the donor's level (F alone 0.631), and its comparison with proxy tuning in the published
   byte-level form is owed (`P2` is a token-readout form) [corrected 2026-11-11, AUDIT e §8.5]. `GRAFT.md` "State of the evidence"
   is re-ordered: what holds and
   is not published, what is published (the output-level part), what is open. Research pass 9 (`research_pass_2026-11-11c.md`) is folded
   into "What is already published". Running (checked 18:36Z, (b)): `diff_3` Run H (`GRAFT.md` first steps, 24, written before its
   launch; review `review_2026-11-11_diff3h.md`, 0 W, 1 C, 4 N), `i-04ecee212db1df94c`, g6e.2xlarge, since 18:34:32Z, no STATUS; not
   read. Compute: 86.47 instance-hours over the 123 runs under `results/bytegraft/` (Run H's 0.01 so far), 14.79 over the 28 runs of
   phase 2, plus the seeding job 0.06 (`infra/aws_pg/operations/2026-11-10_bytegraft_compute.md`).
   Earlier line, 17:35Z: `diff_2` ran and is read (`JOURNAL.md`, the entry before `diff_3` Run M's). Both runs from `bytegraft_join` at
   `988d97f76` on `research/bytegraft-tails`: run A `i-03436e139adfb57d4`, g6e.2xlarge, 16:16:39Z to 17:15:21Z; run B
   `i-0c7448074039020c5`, g6e.4xlarge, 16:18:30Z to 17:12:06Z; 14 and 16 known answers passed
   (`results/bytegraft/join/diff_2a/out/metrics.json`, `diff_2b/out/metrics.json` `steps.summary`; `results/diff_2/recompute.json`).
   `diff_1`'s gain holds on 80 fresh edit items (H alone 0.075, `dF_U` 0.263; +0.1875, 0.100 to 0.275; it follows the item). It is an
   output-level effect: the same vectors written once to the final norm's input read 0.294 against `dF_U`'s 0.281, printed "a direct
   write to the final norm accounts for it"; proxy tuning on the donors' body outputs through `main`'s readout reads 0.269 ("reaches
   it"). So the join into a separately trained network is an output-level addition (P1H); a token-readout form of proxy tuning
   (`P2`) reaches the same accuracy, and the published byte-level form was not run [corrected 2026-11-11, AUDIT e §8.9]. The same
   map carries the gain into the 50% and 10% checkpoints (+0.225, +0.175), which by their weights are also separately trained
   relative to `main`; a rotation fitted on activations carries +0.150. Whether a host's body takes part in the join on `main` was never
   tested. Nothing is on a GPU (checked 17:28Z, (b)). Next: `GRAFT.md` first steps, 23 (`diff_3`: the direct-path control on `main`; the
   planned run at H is not run, the coordinator's decision after the owner asked whether the study was redoing published work),
   written before its launch. Proxy tuning across tokenizers through a byte interface is published (Hayase et al., ByteSampler, arXiv
   2506.14123 §4.4), found by the owner's check and missed by research passes 1 to 8; `diff_2`'s result is a new use of it. Compute:
   85.88 instance-hours over the 121 runs under `results/bytegraft/`, 14.19 over the 26 runs of phase 2, plus the seeding job 0.06
   (`infra/aws_pg/operations/2026-11-10_bytegraft_compute.md`).
   Earlier line, 16:45Z: the fourth independent audit is done and applied (`AUDIT_2026-11-11d.md`, commit
   `a1ad9e879`, merged `4a07246ab`; no model run; `JOURNAL.md`, the entry before `diff_2`'s). Every `diff_1` number recomputes
   equal; the frozen rule
   prints "not readable" as written and as coded; the exploratory `U` gain at stage 1's end (edit tasks 0.075 to 0.281) holds against
   leak, baseline and size checks, but lies outside the rule and was chosen from five map conditions and a baseline. By its weights
   the stage-1 checkpoint is a separately trained network relative to `main` (all 112 weight matrices with cosines within ±0.002; the
   embedding and unembedding fits explain about 24% and 29% of the variance around the mean), so "0.988 of `main`'s steps" is a label,
   not a distance; which public statement is wrong is not settled. Its 9 corrections are applied in `JOURNAL.md`, `GRAFT.md` and here
   (tag `[corrected 2026-11-11, AUDIT d §8.<n>]`, §8.4 at 11 places), each checked against its evidence key first; `GRAFT.md` "State
   of the evidence" names the checkpoint as another network, and "How we size work" has one new rule (a host is described by a
   measured relation to the donor's base). Running (checked 16:42Z, (b)): `diff_2`'s two runs, `i-03436e139adfb57d4` (g6e.2xlarge,
   `join/diff_2a`, since 16:16:39Z) and `i-0c7448074039020c5` (g6e.4xlarge, `join/diff_2b`, since 16:18:30Z), heartbeats at 16:42Z,
   no STATUS; their results are not read here. Next: read `diff_2` by `GRAFT.md` first steps, 22, as amended, with the coordinator's
   reading note.
   Earlier line, 15:40Z: `diff_1` ran and is read (`JOURNAL.md`, the entry before the fourth audit's). `bytegraft_join` at
   `233ccc46c` on
   `research/bytegraft-tails`; `i-02a8204af420885d7`, g6e.2xlarge, launched 14:10:50Z, exit 0 at 15:19:17Z; all 18 known answers
   passed. By its frozen rule every map reads "not readable: the difference form does not carry the skill on main": the reference R
   (the difference form on `main` with no map) read −0.025 on the edit tasks by the strict rule and +0.225 by the lenient one, both
   under the 0.25 line; `wdiff` "it does not". Exploratory (`results/bytegraft/join/diff_1/out/metrics.json` `steps.summary`;
   `results/diff_1/recompute.json`): at stage 1's end the map built from the two unembedding matrices (`U`) raises the four edit tasks
   from 0.075 to 0.281 (one of five map conditions and a no-map baseline read at once, chosen after the run) [corrected 2026-11-11,
   AUDIT d §8.2] (+0.206, 0.150 to 0.263; 33 fixed, 0 broken), above the no-map baseline and above its other-item control
   (+0.2375 each); layers 12 to 15 alone give 0.269; `Upts` (Emb2Emb) and `wdiff` read 0.000. Every weight matrix of `main` and H is
   nearly orthogonal to its pair (cosines within ±0.002). Nor is it a change of basis: a permutation or rotation of the residual
   stream would make the embedding and unembedding fits exact, and they explain about 24% (`E`, held-out 0.859 against the mean
   row's 0.984) and 29% (`U`, 0.561 against 0.665) of the variance around the mean. So H behaves as a separately trained network
   with `main`'s architecture and tokenizer; it is not shown to be an earlier point of `main`'s run, and 0.988 of `main`'s steps is
   a label, not a distance (`steps.diff_fit.tokens`; AUDIT d §4) [corrected 2026-11-11, AUDIT d §8.3]. A defect in the stored rows:
   the weight-difference arm's rows carry the label `O` and H alone's rows are not in the file; the recomputation reads them by file
   order and from `map_1`'s rows, and the fix goes into the next build. Research pass 8 (`research_pass_2026-11-11b.md`, merged
   `871e435c1`) is folded into `GRAFT.md` "What is already published"; `GRAFT.md` "How we size work" has one new rule (a threshold's reference checked by both rules before it is
   frozen). Nothing is on a GPU (checked 15:34Z, (b)). Next: `GRAFT.md` first steps, 22 (`diff_2`: the fresh read on `pair_1`'s 80
   edit items, the logit forms of the same quantity (P1, P2), `U` at layers 0 to 11 and at layer 15, the 50% and 10% hosts, and the
   rotation maps), being built in the `-tails` worktree. Compute: 84.05 instance-hours over the 119 runs under `results/bytegraft/`,
   12.37 over the 24 runs of phase 2, plus the seeding job 0.06 (`infra/aws_pg/operations/2026-11-10_bytegraft_compute.md`).
   Earlier line, 14:10Z: the third independent audit is done and applied (`AUDIT_2026-11-11c.md`, commit
   `e506bec05`, merged `2b2a7a521`; no model run, no instance; `JOURNAL.md`, the entry before `diff_1`'s). Every headline number of
   `srows_1`, `dist_1` and `map_1` recomputes equal; `srows_1` holds as written (its +0.020 is contains_word alone; on the edit tasks 16
   against 16 of 160); `dist_1`'s "nearest earlier public checkpoint" and "every earlier public checkpoint" were wrong (three of 267
   branches tried) and its weight distance counts changes of scale; `map_1`'s skill verdicts do not count as a test of whether a
   linear map carries the skill, because the maps fail their identity pair (`main`'s own writes through them change 194 of 200
   texts). All 15 sentences of its §8 are corrected in place in `JOURNAL.md`, `GRAFT.md` and here (tag `[corrected 2026-11-11,
   AUDIT c §8.<n>]`), each checked against its evidence key first; `GRAFT.md` "How we size work" has two new rules (known answers
   with their failing input; a rule in GRAFT before launch). `diff_1`'s rule is amended before launch (`GRAFT.md` first steps, 21,
   "Amended 2026-11-11 before launch"): a no-map baseline at H, an other-item control per map, a positive control per map
   (`transport_cosine`), R on the same 200 items, the four edit tasks deciding, the fresh items named (`pair_1`'s 80 edit-task
   items); pre-launch review `review_2026-11-11_diff1.md` (no W finding; C1 and C2 fixed at `b5c1a06df`). The build is on
   `research/bytegraft-tails` and waits for these pre-launch changes; it has not launched. Infrastructure incident: the seeding
   scripts trace commands while exporting the Hugging Face token, so five seeding logs in the bucket hold it in plain text, three of
   them from other work; nothing deleted; the owner is asked to rotate the token; no seeding job until the scripts are fixed
   (`infra/aws_pg/operations/2026-11-10_bytegraft_compute.md`, "Incidents"). Nothing is on a GPU (checked 14:03Z, (b)). Next:
   `diff_1` after its build takes the amendment.
   Earlier line, 13:20Z: `map_1` ran and is read (`JOURNAL.md`, the entry before the third audit's). `bytegraft_join` at `8729b1975` on
   `research/bytegraft-tails`, reviewed before launch (`review_2026-11-11_map1.md`: W1 and C1 to C3 fixed); `i-00bca503a2da62dec`,
   g6e.2xlarge, launched 11:55:45Z, exit 0 at 12:57:20Z. Host stage 1's end, per-layer ridge maps from `main`'s attention outputs
   to the host's, fitted on 300 question prompts (and a second set with 300 dev prompts in the task format added), replacing the
   host's attention outputs at every matched row and all 16 layers, on `join_3`'s 200 word-task items
   (`results/bytegraft/join/map_1/out/metrics.json` `steps.summary`; `results/map_1/recompute.json`): the host alone 0.170; F
   through the maps 0.000, as through the shuffled map; S through them 0.120; `main`'s own writes through them 0.105, with the
   text changed on 194 of 200 items; through the task-format maps F 0.045 against S's 0.110 strict, 0.115 against 0.110 lenient
   (both answer Yes to every contains_word item). Printed: "not readable: the map does not pass F's skill directions (layers 8, 9,
   12, 13, 14)" and "it does not" for the task-format maps; the shuffled map gives nothing. So the replace form fails on fidelity
   before the skill is in question: S, whose writes on `main` change 26 of 200 texts, changes 192 of 200 through the question-fitted
   maps (165 through the task-format maps) on the matched rows. After the host's norm, at the first step and averaged over layers,
   the mapped writes of S and `main` differ from the host's own write by 1.00 times its size through the question-fitted maps and
   0.42 through the task-format maps, against 0.60 for F's whole correction on `main`. The relative errors before the norm are 0.56
   and 0.21; the 0.21 is largely in-sample, because each word task's few-shot lines are in the task-format fit text
   (`results/audit_2026-11-11c/audit_map1.json` `fidelity_after_norm`, `texts_differ_from_alone`;
   `results/audit_2026-11-11c/audit_dist1.json` `hosts.main.texts_differ_from_alone`) [corrected 2026-11-11, AUDIT c §8.10].
   Nothing is on a GPU (checked 13:17Z, (b)). Next: `GRAFT.md` first steps, 21 (`diff_1`: only F's difference from S, mapped,
   added to the host's own writes at the deciding rows, through five maps from activations and from the two weight files, beside
   the weight-difference arm `wdiff`), being built in the `-tails` worktree by the join job's author. Compute: 82.92 instance-hours over the 118 runs
   under `results/bytegraft/`, 11.24 over the 23 runs of phase 2, plus the seeding job 0.06
   (`infra/aws_pg/operations/2026-11-10_bytegraft_compute.md`).
   Earlier line, 11:05Z: `srows_1` and `dist_1` ran and are read (`JOURNAL.md`, the entries before `map_1`'s). Both from
   `bytegraft_join` at `68bd16ab2` on `research/bytegraft-tails`, reviewed before launch (`srows_1` no W finding; `dist_1` W1 fixed),
   g6e.2xlarge, launched 09:42Z, exit 0 at 10:09:52Z and 10:52:14Z; the weights of three earlier checkpoints were seeded first on a
   CPU instance (09:36Z to 09:40Z). `srows_1` (`results/bytegraft/join/srows_1/out/metrics.json` `steps.summary`): on `join_3`'s 200
   word-task items, the no-skill donor scaled row by row to F's landed size at the deciding rows reads 0.195 against O's 0.175
   (+0.020, −0.035 to +0.075; 0.9992 of 132,096 cells inside the band), where F's writes at the same rows read 0.625; printed "a
   no-skill write of F's size at the answer rows does not give the gain". So the second audit's objection to `join_3`'s control
   is answered. `dist_1` (`results/bytegraft/join/dist_1/out/metrics.json` `steps.summary.dist`): on `main` the join reproduces
   `join_3` (0.175 alone, 0.630 joined to F, 0.185 joined to S); with stage 1's end (0.988 of `main`'s steps, by the model card's
   account; `main` is not byte-equal to any public branch [corrected 2026-11-11, AUDIT c §8.3]; [by its weights H is not on `main`'s
   run as stored: every weight matrix has a cosine within ±0.002 with `main`'s, and no linear map relates the two models' embeddings
   (`diff_1`; AUDIT d §4); the step share is the branch name's] [corrected 2026-11-11, AUDIT d §8.4]; weight distance 1.106), 50%
   (1.325) and 10% (1.431) as host, both joins read 0.000 and write unrelated text, while each host alone reads 0.170, 0.140,
   0.115 and passes its own known answers. The no-map join reaches distance 0 and nothing else that was tried; research
   pass 7's "built to be patchable" objection holds in its strong form. Nothing is on a GPU (checked 11:00Z, (b)). Next:
   `GRAFT.md` first steps, 20 (`map_1`: F's skill carried into the stage-1-end host through a per-layer linear map fitted in closed
   form on a few hundred question prompts), being built. The weight cache now holds four snapshots of the token model (23.8 GB); a
   job needing `main` alone names its snapshot path in `--weights` (`NOTES_join.md`). Compute: 81.91 instance-hours over the 117
   runs under `results/bytegraft/`, 10.22 over the 22 runs of phase 2, plus the seeding job 0.06
   (`infra/aws_pg/operations/2026-11-10_bytegraft_compute.md`).
   Earlier line, 09:20Z: the second independent audit is done and applied (`AUDIT_2026-11-11b.md`, commit
   `7205026e2`, merged `dfabacc3f`; no model run, no instance). Every headline number recomputes equal; of 6 claims, 1 holds as
   written (`join_4`), 5 hold with a correction, 0 do not hold; one count was wrong (the bench_q3 README's 74 of 100 is 73). Its 11
   sentences are corrected in place in `JOURNAL.md`, `GRAFT.md` and the bench_q3 README (tag `[corrected 2026-11-11, AUDIT b §8.<n>]`);
   the last `JOURNAL.md` entry lists the findings, and `GRAFT.md` "How we size work" has two new rules. The main corrections:
   `join_3`'s size-matched no-skill donor was matched on the norm summed over all carried rows, of which the deciding rows hold
   under 1%, and it equals O (0.227) when the text before the quote is compared; contains_char on words of 4 or more letters is
   uncertain; `q_token_rows` shows only that O's lead is not in its states at body layer 3 on the prompt rows. Nothing is on a GPU
   (the coordinator's word; the last instance check is 08:44Z, (b)). `dist_1` (`GRAFT.md` first steps, 19) is being prepared: the
   public checkpoints of the token model are being verified on the hub. The audit asks of it a no-skill control matched in size at
   the deciding rows (the last prompt row and every generated row), on the `main` host. Separately, the question set's limits
   (five categories; O's lead from two of them) now stand beside every use of the 7.5 points.
   Earlier line, 08:45Z: `q_token_rows` ran and is read (`JOURNAL.md`, last entry). Bench session `bench_3` (script
   `237da289f`, results `6ff0a4706`; server `c55069b3b57f`; `i-08036415cf07cb6e9`, g6e.2xlarge, launched 07:52:56Z, STATUS `exit=0`
   08:26:13Z, terminated). F as host with O's residual rows written at its matched prompt rows after 4 of 16 layers (point 3, chosen
   on 100 fit questions), read on 300 test questions (`results/bench_q3/q_token_rows.json` `readings`): F alone 0.400, F with O's
   rows 0.390 (−0.010, −0.043 to 0.023), O's rows from another question 0.040, S's rows 0.360, O alone 0.460. CUTE, strict, 240
   items: F alone 0.5375, F with O's rows 0.333 (−0.204); printed "CUTE falls" only. So O's reading of the prompt does not make F
   answer better, and F's editing needs its own early states. Neither arrangement tried on this pair is above both parents
   (`GRAFT.md`, "State of the evidence, 2026-11-11", a new section after "The principle"). A note under `pair_1` in `JOURNAL.md`
   splits contains_char by kind of word (short words 18 of 19 against O's 9; rare dev words 16 of 20 against 8, loose rule;
   published words of 4 or more letters 26 of 41 against 22). Nothing is on a GPU (checked 08:44Z, (b)). An independent audit of
   `join_3`, `join_4`, `pair_1` and `q_token_rows` is running (the coordinator's report; no artifact yet). Next: `GRAFT.md` first
   steps, 19 (`dist_1`: the same no-map join with the host replaced by earlier public checkpoints of the token model; first, which
   checkpoints are public). Compute: 80.32 instance-hours over 115 runs, 8.63 over the 20 runs of phase 2
   (`infra/aws_pg/operations/2026-11-10_bytegraft_compute.md`).
   Earlier line, 07:35Z: `pair_1` ran and is read (`JOURNAL.md`, last entry). Items job `jeopardy_1` (`145efcd7b`,
   `i-0674d92fc996a39d8`, m7i.large, 06:32Z to 06:37Z, exit 0); main run at `9737895c4` on `research/bytegraft-tails` (reviewed,
   W1 and W2 fixed before launch; `i-01937378bae492899`, g6e.2xlarge, 06:52:55Z to 07:23:32Z, exit 0). On 400 Jeopardy questions in
   free generation, normalized exact match (`results/bytegraft/pair/pair_1/out/metrics.json` `steps.results.pair.questions`): O
   0.4575, F 0.3825, joined to F 0.4275, joined to S 0.400. CUTE, strict, 240 fresh items (`steps.results.accuracy.all`): O 0.183,
   joined 0.350, F 0.5375. Two-set mean (`pair.two_set_mean`): joined 0.389 against F's 0.460 and 0.4975 for the better parent per
   set, so the all-heads join is not above both parents. On the questions the joined answer is mostly the host's: where O and F
   differ it equals O's on 82 items and F's on 33 (`results/pair_1/readouts.json`). The no-skill control moved (S − O −0.0575 on the
   questions). Correction: on 20 fresh contains_char items, all words of 4 or more letters, the join reads 10 of 20; the earlier
   0.78 to 0.85 came from samples about half made of words of 1 to 3 letters (on those the join is right on 18 of 19 in `join_3`);
   the sentences that stated it are tagged `[corrected 2026-11-11, pair_1]` in `JOURNAL.md`, `GRAFT.md` and here. Nothing is on a
   GPU (checked 07:32Z, (b)). Next: `GRAFT.md` first steps, 18 (`q_token_rows`, a bench question: F as host with O's residual rows
   written at the prompt's rows at an early point, scored on the questions and on CUTE), being built. Compute: 79.77
   instance-hours over 114 runs, 8.08 over the 19 runs of phase 2 (`infra/aws_pg/operations/2026-11-10_bytegraft_compute.md`).
   Earlier line, 06:00Z: `join_4` ran (`425fde913` on `research/bytegraft-tails`, reviewed, no W finding;
   `i-0b6db3fb6a1cfb3e9`, g6e.2xlarge, 05:19:54Z to 05:50:32Z, exit 0) and is read (`JOURNAL.md`, last entry). F's attention
   writes only at the deciding rows (the last prompt row and every generated row, about 3% of the carried rows) give 0.93 of the
   join's gain over the 12 tasks and 0.99 on the word tasks; only at the context rows, 0.15 and 0.15
   (`results/bytegraft/join/join_4/out/metrics.json` `steps.summary.strict_readings`; `results/join_4/subset_shares.json`). At the
   deciding rows the last four layers alone give 0.66 and 0.71, layers 0 to 11 alone 0.34 and 0.41. So the join is F's attention
   stream at the answer rows, turned into tokens by O. A note under `join_3` in `JOURNAL.md` adds two counts from its stored rows:
   of 230 items that both O and F miss, the F join gets 34 (15 of them contains_char "Yes" items; 9 of the 15 are words of 1 to 3
   letters, and on 20 fresh words of 4 or more letters the join reads 10 of 20 [corrected 2026-11-11, pair_1]) and O + P0 35; the join's text
   tracks F's right answers and is not a copy of F's errors. Research pass 7 (`research_pass_2026-11-11a.md`, merged `8faa0e004`:
   three claims narrowed, two not found, none killed) and the feasibility file (`FEASIBILITY_pair2_2026-11-11.md`, merged
   `5c1415ae6`: the 1B pair on CUTE and Jeopardy; the 7B pair does not fit one L40S with the host in fp32) are carried into
   `GRAFT.md`. Nothing is on a GPU (checked 06:00Z, (b)). Next: `GRAFT.md` first steps, 17 (`pair_1`), being built in
   `research/bytegraft-tails`. Compute: 79.20 instance-hours over 112 runs, 7.51 over the 17 runs of phase 2
   (`infra/aws_pg/operations/2026-11-10_bytegraft_compute.md`).
   Earlier line, 05:10Z: `join_3` ran (`87cbfadcd` on `research/bytegraft-tails`, reviewed, one fix before launch;
   `i-05568604a2740d75b`, g6e.2xlarge, 04:03Z to 04:46Z, exit 0) and is read (`JOURNAL.md`, last entry). Strict scoring on 480 of
   `join_2`'s items (`results/bytegraft/join/join_3/out/metrics.json` `steps.summary.means`): O alone 0.227, joined 0.456 over the
   12 tasks (word tasks 0.175, 0.630); the no-skill donor matched to F's landed size on every layer-step 0.190 (16 fixed, 34 broken
   against O alone); F's writes from another item 0.031, with the text following that other item on 397 of 480
   (`results/join_3/other_follows.json`). So the gain is not a push of F's size, and the joined text is the donor's content: O
   decodes F's attention stream. Nothing is on a GPU (checked 04:59Z, (b)). Next: `GRAFT.md` first steps, 16 (`join_4`: F's writes
   only at the context rows or only at the deciding rows, and at the deciding rows only at layers 12 to 15 or 0 to 11), being
   built. Compute: 78.70 instance-hours over 111 runs, 7.01 over the 16 runs of phase 2
   (`infra/aws_pg/operations/2026-11-10_bytegraft_compute.md`).
   Earlier line, 03:09Z, after the audit: the independent audit (`AUDIT_2026-11-11.md`; Claude Opus 5.5, from the stored
   rows, no model run and no instance; merged `41258cf15`) recomputes every headline number equal; 13 of 14 claims hold with a
   correction and 1 does not (`rand_1`'s last-letter contrast in del_char). Every audited decode was scored on its first len(gold)
   bytes, so a copy of a word counted as deleting its last letter; by the strict rule `join_2` reads O 0.230, joined 0.472,
   assembled 0.487, and the LoRA's lead over the join on `join_1`'s items is about +0.033 (`results/audit_2026-11-11/audit_strict.json`).
   The 22 sentences it named are corrected in place in `JOURNAL.md` (tag `[corrected 2026-11-11, AUDIT §8.<n>]`); its last entry
   lists the findings. Next: `GRAFT.md` first steps, 15 (`join_3`), scored by the strict rule.
   Earlier line, 02:50Z: `olora_2` ran and is read (`JOURNAL.md`, last entry): the LoRA trained on O reads 0.444 over the 12
   tasks on `join_1`'s items against the join's 0.390, and 0.545 against 0.595 on the word tasks. Bench questions 6 and 7 are read.
   No instance is running. Compute, reread 02:45Z (`infra/aws_pg/operations/2026-11-10_bytegraft_compute.md`): 77.99 instance-hours
   over 110 runs in all, 6.30 of them over the 15 runs of phase 2, boot time not counted; API spend unchanged at $4.3647. Instance
   types of `olora_1` and `bench_2`, which no file recorded: g6e.4xlarge and g6e.2xlarge (the launch records of this session). Next: `GRAFT.md` first steps, 14.
   Earlier line, 02:20Z: `join_2` ran (`7f82ca547`, merged) and is read (`JOURNAL.md`, last entry): on 600 published items on which
   nothing was fitted or chosen (41 of them decoded before by F and by O alone, never joined) the token model alone 0.243 (0.230
   by the strict rule), joined to F 0.485 (0.472), assembled with the match connection 0.500 (0.487), F alone 0.540
   [corrected 2026-11-11, AUDIT §8.15, §8.18]; the join alone answers contains_char at 0.78 where each network alone is near 0.50 (O and F
   answer "No" on 50 and 49 of the 50 items, so 0.50 is the constant-answer rate) [corrected 2026-11-11, AUDIT §8.16]; about half
   the words in that sample have 1 to 3 letters, and on 20 fresh words of 4 or more letters the join reads 10 of 20
   (`results/pair_1/readouts.json`) [corrected 2026-11-11, pair_1]. `olora_2` (the LoRA trained on O; `42d85f3d6` on
   `research/bytegraft-olora`, reviewed, `olora_1` crashed on a file reader) is running since 02:04Z,
   `results/bytegraft/olora/olora_2`. Next: `GRAFT.md` first steps, 13. Earlier line, 01:00Z: `join_1` ran (`eafdfbab3`, merged)
   and is read: 0.192 alone, 0.390 joined over the 12 tasks; next was first steps, 12 (a) to (d). Earlier line, 00:25Z: `join_1` (first steps, 11; `4c04a59da` on `research/bytegraft-tails`, reviewed once,
   `scratchpad/reviews/review_2026-11-10_join.md`, two small fixes with its author) launches next. The bench server answered four
   questions (`JOURNAL.md`, last entry; scripts in `studies/bytegraft/bench/`, results in `results/bench_q1/`); it ends itself after
   20 idle minutes; a new session is one launch (`NOTES_bench.md`). After `join_1`: the same join with the match connection and the
   letter wire in one host, scored over the 12 tasks against F 48.58, S + P0 35.08 and the better model per task 52.58
   (`results/parents_dev/parents_dev.json`).
1. `rand_1` and `connector_1` are read (`JOURNAL.md`); their branch is merged (`4178c537e`). Next from them, in this order:
   `connector_O` (`GRAFT.md` first steps, 9: the token model as host, the first join of two networks, S's encoder and O, whose
   body tensors equal S's [corrected 2026-11-11, AUDIT §8.7]), the in-host comparison at
   equal numbers (a LoRA trained for spelling, run once), then `connector_2` (first steps, 7).
   `connector_O` ran (`10c5104f6`, merged) and is read (`JOURNAL.md`). The target and how published methods are used: `GRAFT.md`,
   the paragraph under "What is already published" (owner's words 13).
2. `tails_2` and `pointer_2` are read (`JOURNAL.md`); merge `research/bytegraft-tails` (`a6399191f`) and `research/bytegraft-ptr2`
   (`45f7ddd9d`). Next from them: `heads_1` (first steps, 10), by the author of the tails job.
3. `bench_1` (first steps, 8): built (`775d34f62` on `research/bytegraft-bench`), reviewed
   (`scratchpad/reviews/review_2026-11-10_bench.md`: one fix, results written outside the folder the launcher uploads, and five
   smaller ones); its builder fixes, then it starts and `q_pointer1_repro.py` is its first session.
4. Research pass 6 is running since 22:36Z on `research/bytegraft-lit6` (`research_pass_2026-11-10c.md`).
The paper "Neurons as an Interpretable Basis" (Goodfire, 10 Nov 2026) was read in full: `LIT_surgery.md` §4a.
5. Research pass 6, before any claim from `tails_1`, `pointer_1` or `connector_1`. Leads from four searches on 2026-11-10, search summaries only,
   none read: an MIT master's thesis, "AutoDiff" (dspace.mit.edu/handle/1721.1/163027), said to profile every MLP unit of a base and
   fine-tuned pair by activation gap (Llama 3.1 8B), which bears on `tails_1`'s count; Hu et al., "Transcoder Adapters for
   Reasoning-Model Diffing", arXiv 2602.20904, said to find adapter features more interpretable than MLP neurons for a fine-tune's
   change; Huang et al., type-level interchange intervention training, said to train character information into subword models'
   hidden states (Findings of ACL 2023), which bears on G1 and the connector's comparisons. The searches found no swap of activations
   between a byte-level and a token model without a learned map, and no account of a per-word state in a word-edit task; that is
   four queries, not a search of the literature. Queries: "cross-model activation patching" fine-tuned base MLP neurons sparse;
   model diffing in the neuron basis; interchange intervention between models with different tokenizers; word deletion task, model
   marks the target position.
Research pass 5 is done: `research_pass_2026-11-10b.md` (what is published and what is not: `GRAFT.md`, its own section).

**(d) Launch rules learned in phase 1**, each also in §8 with the run that taught it: a capped pre-flight, read, before any long agent
run; the goal text is reviewed like code; a gain is the method's only after the strongest comparison in the field's own form at
equal size, items and fit tokens; interaction and location on a continuous readout; g6e.4xlarge first for a job that loads S, F and
O; a file passed to a job is on S3 or under a path `pg.py` ships; a launch worktree keeps its checkout while a launcher retries from
it and needs the `.pgvenv` link; a scripted run that fails must exit non-zero (`components_3`); a head-to-head is settled on items
neither side has read (`--part fresh`).

**(e) The ideas** steering phase 2 are in `GRAFT.md` (principle, hypotheses G1 to G5, six ways to find connections, how agents work
together, the ladder, how we size work). Phase 1's openings O20 to O33 are in `openings_2026-11-10.md`, history for phase 2.

## 1. Where the work is

| what | where |
|---|---|
| worktree | `/Users/abaybektursun/projects/interp_research-bytegraft`. Work here, never in the main worktree |
| branch | `research/bytegraft`, pushed to `origin` (github.com:abaybektursun/borrowed-geometry) |
| program folder | `studies/bytegraft/` |
| the authority | `SPEC.md`, DRAFT v2.7, not pre-registered. `RESEARCH_methods.md` "First five rounds" is adopted by reference; SPEC wins on conflicts |
| build plan and interfaces | `ENGINEERING.md` |
| milestone record | `JOURNAL.md` |
| ideas, newest on top | `IDEAS.md` (171 ideas on 2026-11-07; adoptions L1 to L7 added on top on 2026-11-08). Any new idea for grafting or connecting networks goes on top |
| build notes | `NOTES_core.md`, `NOTES_harness.md`, `NOTES_arms.md` (§6 lists what only a cloud run settles) |
| code | `infra/pg/bytegraft_*.py`, `infra/aws_pg/jobs/bytegraft_*.py`, `infra/aws_pg/bg_launch.sh` |
| launch scripts | `studies/bytegraft/scripts/rehearse.sh`, `launch_editor.sh`, `make_smoke_bank.py` |

Read in this order: this file, `SPEC.md` §0 to §2 and §7 to §9 and §16, `JOURNAL.md`, `NOTES_arms.md` §3 and §6, then the code you touch. The project `CLAUDE.md` tells you to read `studies/vla-trace/README.md` before research work. That line is about a different program, so for BYTEGRAFT start here.

## 2. The user's decisions, in their words

These are binding on the spec, the editor prompt, notes and reports.

- Goal (2026-11-05): the smallest weight patch that gives a model a skill it lacks, written by an LLM editor with every tool. "LLM-based weight space programming is extremely new, so we will have to innovate here."
- "We're not really banning anything. We just want high leverage and what will truly work the best. It's just we need to be weight space programming oriented, because that is the most novel and most promising direction right now that we need to exploit as much as possible while it's new."
- "do not just set up yourself for not to lose, but play to actually win ... we'll have to iterate on multiple ideas, and the weight space programming will most likely not work in the beginning. So we have to set up the project in a way where we can iterate and combine different ideas."
- Mindset: positive, problem-solving, optimistic, explorative. "Learn from everything. Everything is a lesson! Let every experiment and result teach us and guide us. But NEVER introduce 'not possible' attitude." "If it didn't work we figure out why and try until it works!" Results read "not yet, at this size, budget and methods", never "not possible".
- "must capture all the experiment data so we can analyze deep"
- Any idea found by accident for grafting, transplanting or connecting networks, subnetworks or skills goes on top of `IDEAS.md`.
- Compute (2026-11-05): ceiling for the first set of rounds approved, 200 billed instance-hours and $225 of tokens, "Whatever can be run on the L40S allocated there ... And only what is most efficient on higher and or bigger GPUs allocate them." Setup, commits, worktrees and repos: "assume you have God mode".
- Tokens (2026-11-08), replacing the $225 of 2026-11-05: "API tokens -> Ceiling is $600. But Soft ceiling is 400. We should hopefully finish by 400. Every single token we use has to be high leverage and should not be wasted."
- API keys: "3 different API keys totaling $600", and $200 more after the reset. The third key is coming (§10).
- **No limits (2026-11-06):** "Setting limits is a lazy and bad design choice. It's significantly better to have no limits, but instead interval checks that make sure the jobs are healthy and working properly." This is why step 1 exists.
- 2026-11-07: "The next agent will go ahead and start executing the research."
- **The words that bind (2026-11-08)**, verbatim from `MISSION.md`:
  - "I realized Opus and Claude models are really good at squashing scientific imprecision. But often it also squashes rare opportunities and misses great opportunities. Let's make sure in this research we do not do that. We always have to be open and always make sure that we seek out opportunities and are always in a problem-solving mindset. Every single thing is a lesson to be learned for the next thing."
  - "Success means, if there is any tiny opportunity, finding it. Success means following our curiosity and interestingness and stumbling upon gems that we did or did not expect. Success means not having any bugs and wrong assumptions. Success means not getting stuck in the weeds and getting lost in language and terms."
- **The Fable rule (2026-11-08):** "Fable tokens are spent only on high-leverage work: briefs, review, decisions. Code, launches, watching jobs and journaling go to Opus subagents, at most two at once."
- **2026-11-09:** "No there are no decisions that are mine. You are working autonomously."

  The coordinator's decisions taken on that word, 2026-11-09:
  - The go for GPU work is taken: the rehearsal launches after C51 and its review.
  - Decision D2: the editor stays an API agent with a kernel on the instance (built; sandbox check 20 of 20 at `results/bytegraft/smoke/sandbox/3`; live run 9 turns, $0.147, at `results/bytegraft/smoke/t3/llm_1`).
  - Decision D1: two editor runs on Fable 5.1, paired against the Opus repeat pair of round 3 at the same angle, P0 and allotment; the model id taken from the API's model list at launch; the cost written in round 3's PLAN.md before they run.
- **2026-11-09:** "Good, I agree. Please apply your changes. Let's not get stuck in the weeds. We just want to make sure as we do longer or bigger runs (in terms of time and API money spend) we are not running anything malformed and we will not waste money or time - Precious resources."
- **2026-11-09:** "Less context, less text, more misson, more real work"
- **2026-11-10 UTC:** "Think more Abstractly and creatively. Be amazed and awe-inspired by these ideas. Explore the possibilities."
- **2026-11-10 UTC:** "Update our research documents, most relevant ones. Set us up for success." This is the coordinator's reading of the dictated message, which reads "Great update. Our research documents, most relevant ones Set us up for success."
- **2026-11-10, the change of direction (phase 2, `GRAFT.md`), nine messages verbatim (the seventh to ninth came later the same day):**
  1. "Wait isnt this just lora/PEFT?" and "so... its not new.. even for this task right? Cause skill loras are the most beaten horse in ml *facepalm*"
  2. "Okay we have to be attempting something ambitious then. From all of our research Imagine we could graft or combine two powerful models. What would those be? Something that we're already set up to do well in" and, in the same message: "But also, where it's ambitious, we can utilize this. For example, we just did rank-1 traditional LoRA. Now let's say we have thousands of LLM agents figuring out different aspects of the grafting, merging, and connecting of the layers. Think of it like thousands of different studies merging the models. Instead of just using some kind of data and a large training regime, we use LLMs to figure out the connections. They could run LoRAs, run local patches, and figure things out. We then need to use them in a way that allows them all to work together to combine their methods and hook these models together. To graft these models together, think of it almost like two organisms and imagine you're literally grafting a tree. How do the cells operate?" and "Just for now think abstractly, think creatively, think opportunistically. Get yourself in a state of awe and inspiration before thinking about this."
  3. "I like the sound of that. Let's keep this train going. Let's keep finding amazing insights we hadn't thought of before and finding different angles. For example, instead of just cutting out a connection from output to input, what if we find some kind of connections between networks that are not limited to a single output layer? We can add probes and hookups from intermediate layers, including neurons from those layers and even the weights. Find connections that could maximally feed grafting. Imagine it's like a tree, or we're connecting some parts of an animal to another animal. Instead of just hoping their cells will grow, we have nanobots that can understand and map tissue, cells, and everything. When you think of those terms, like scalable LLMs, it's a completely new paradigm: it's a swarm of LLMs. How can we find a connection between two neural networks?"
  4. "Yes let's not go in that basic-ass conventional direction. Again update our documents. Our goal is to completely break paradigms, completely explore new paradigms, and elevate above the established conventions in ML research."
  5. "We're tiny. We don't have much of a budget so we have to be innovative. We cannot rely on large statistical scales or do traditional statistical studies. We have to innovate, find angles, and move fast."
  6. "Our friends in this jounrey are new articles like "Neural Networks Are Already Clean"  and "Sparks of Whitespace Programming"" (the second title is read as "Sparks of Weight-Space Programming", Takehi, Teoh, Zhang, Khattab, 2 Nov 2026, which this study already holds: `LIT_bytes.md`, `LIT_surgery.md` §8).
  7. "What I take away from the “neurons are already clean” essay is that we can operate with neurons and do useful things. I actually don't think a neuron has a clean, specific job that is interpretable. I still think there is a lot of diffusion and subnetworks. What's amazing about it is that it tells me we can interpret neurons, groups of neurons, and networks of neurons, figure out useful circuits, and find out a lot of things that can lead to practical results. That's my understanding."
  8. "The other hypothesis I have: a lot of the neurons, they don't just carry features related to language; they carry features related to computation. The transformation from tokens through layers and the residual stream, in my understanding, is not just about concepts and language but also about computation. The network might be creating its own computational machine. It has intermediate results from those computations that sometimes map into easily understandable neurons but sometimes not. Still they're useful computational units." (`GRAFT.md` G5.)
  9. "Another theory tangent: Everyone wants a clean hypothesis but I believe all of them are right and hold the pieces together. Linear Representation hypothesis is correct. It's just not globally correct. And manifolds are also correct. The curvatures are also correct. They also happen. Superposition is also correct. "Neurons are already clean" is also partially correct. This is, in my mind, what is happening: there are all kinds of geometric transformations throughout the network and it's playing with the geometry and the space through learning from the gradients, right? And because of that there are all kinds of manifolds and shapes, both linear and nonlinear. But if you go directly into the circuits, those representations can also map to circuits. Sometimes they're interpretable and sometimes they're not as interpretable but you have to look at them from different angles. My view is that geometry is computation. It's also memorization. I'm not saying everything is Platonic computation. I'm saying it's messy and it has both Platonic parts (generalizable computational parts) and also hard memorized parts. Now the question is: how can we, for any given network, piece these together? That framework doesn't exist yet. That framework of thinking, that paradigm, does not exist yet in my opinion." (`GRAFT.md` G6.)
- **2026-11-10, compute, two messages verbatim (numbered on from the nine above; `infra/aws_pg/operations/2026-11-10_bytegraft_compute.md`):**
  10. "FYI The reason we use AWS is because we have promotional credits we're using for free. AWS is free right now because of the credits. For Vast.ai I would have to pay with my own money but if it genuinely accelerates our research, creates significant efficiencies, and allows you to use GPUs in ways that were not possible, we can do that."
  11. "We've always requested a quota increase. It's very hard to get. We even have open tickets currently."
  12. (2026-11-10, on how we work) "the way we're working, we switched from slow research thinking to a fast engineering mindset, right? We don't have to have statistical significance or slow methodologies. We have to iterate really fast and search for signal. That doesn't mean being sloppy. We have to be careful with our assumptions and decide on our experiments extremely carefully. We always have to be thinking about the highest-leverage next move. Never tolerate any bugs or sloppy code. We should always be optimizing our entire workflow: looking back at how we're working, identifying our bottlenecks, and solving them. The research becomes this engineering wheelhouse loop that gets faster and faster, more accurate, higher-leverage, and answers increasingly important questions."
  13. (2026-11-10, after research pass 6) "We don't necessarily have to create something novel and ignore what already exists. We have to take advantage of everything we can to do something that was never done before."

## 3. Standing rules, from CLAUDE.md and the user

- Commit named files only, never `git add -A` or `git add .`. Simplest code. No try/except that hides an error. Fail loud.
- Never type an LLM model name from memory; verify it. The editor uses `claude-opus-5-5`, effort `high`, checked live on 2026-11-06.
- Two words are banned in all output by the user's order; in their place say "cancelled" or "does not count", and "record" or "log". Name the measure (accuracy on the twelve tasks, loss on ordinary text), never a vague word for harm or quality.
- Subagents: `model: "opus"` on every Agent call, never Fable workers. The staged rules drop the two-agents-at-once limit; until the user approves staging, the live rule still says two at most.
- No claude.ai Artifact features. Deliver pages and images as local files.
- Persistent context (CLAUDE.md, `.claude/`, memory) is read-only. Write changes to `~/.claude/context-staging/` at the same path.
- The laptop is a control plane: no models, weights or log polling there. AWS profile `fuelos`, region `us-east-1`, on every call. Fresh S3 prefix per attempt. Poll `metrics.json` and `STATUS`.
- Do not touch other sessions' instances. `pg ps` shows them, named `pg-pipeline`.
- Estimates in GPU-hours. A number without an artifact does not exist.
- Commit trailer: `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

## 4. What exists and works

| piece | state | artifact |
|---|---|---|
| models | S `allenai/Bolmo-1B-Stage1` `c5ac3c1b`, F `allenai/Bolmo-1B` `452690a8`, O `allenai/OLMo-2-0425-1B` `a1847dff`, tokenizer `allenai/dolma2-tokenizer` `5292e5d6`, seeded to `s3://pg-lineage-769063704696/weights/hf/hub/` | `SPEC.md` §3.1 |
| venv | `s3://pg-lineage-769063704696/bake/bytegraft-venv-v2.tgz`, 4.34 GB, torch 2.8.0 cu128, transformers 4.57.3, xlstm 2.0.5, mlstm-kernels 2.0.2, OLMES `b501f111` plus the 8 packages its task registry imports. Jobs enter it through `bytegraft_venv.ensure()` | `results/bytegraft/bake/v2_2/` |
| identity | S's body equals O's by hash on 176 tensors. ‖Δ‖ = 522.29 | `results/smoke_ids_1/` |
| env smoke | decode, G-IDENT `BITWISE`, G-APPLY at 1 and 8 threads, G-GRAD, `joint` | `results/smoke_env_1/` |
| sandbox J0c | 20 of 20 probes, sandbox mode `userns`, GPU on, no network, no IMDS | `results/bytegraft/smoke/sandbox/3` |
| editor, scripted | 10 turns, 1 `check`, 1 `commit`, replay and the Ladder mechanism through `result.json` | `results/bytegraft/smoke/t3/script_3` |
| editor, live Opus | 9 turns, $0.147 on key 1, thinking and cache work, turns 1.3 to 13 s. Never committed: one fit used the last 941 s of its 1,200 s | `results/bytegraft/smoke/t3/llm_1` |
| item-set build (job `bytegraft_season`) | passes with the throwaway seed `/pg-lineage/bytegraft/season-seed-smoke`. Pool 25,795 words, 292,517 sentences. OLMES documents: CUTE 14,000, ARC 3,548, MMLU 14,042, HellaSwag 10,042, Lambada 5,153 | `results/bytegraft/smoke/season_build/7`, item-set folder `results/bytegraft/bank/smoke_7/season_1/` |
| miniature item-set folder | 8 items per task cut from `smoke_7`, for rehearsals | `results/bytegraft/bank/mini_7/season_1/`, held-out sets `s3://pg-bytegraft-sealed-769063704696/mini_7/season_1/` |
| rehearsal | round 1 stage A on real models, 47 results-table entries, killed twice by the time budget while healthy | `results/bytegraft/smoke/rehearsal_1/` |
| dry runs | core 495 checks, harness 30 scenarios, arms 1,586 checks, all pass on `b217c9cd3`; the `twin` and `fits` parts of `bytegraft_look2` on the fake core | §9 |
| the renewal | `sleep` ended 20 min after its last progress, `compute` ran 25 min past a 10-min budget to `exit=0`, `killloop` ended at its last renewal 17.8 min after the kill | `results/bytegraft/lease/1/`, `JOURNAL.md` 2026-11-07 |

## 5. Measured numbers

All exploratory. None is a result.

| read | number | artifact |
|---|---|---|
| first measurements, `decode`, 60 published items per task | word tasks S 18.7, F 77.7, O 18.3; character tasks S 29.3, F 38.8, O 26.0. S and O copy the sentence; F performs the edit | `results/look_1/` |
| skill is a procedure | F spells words just inside and just outside its training list equally, 68.0 and 68.0 | `results/look_1/` |
| bits per byte | S 1.25, F 1.05 | `results/look_1/` |
| published CUTE through OLMES, rehearsal | `fold` F 58.05, S 25.76 against 57.2 and 26.2 published. OLMES and our reader agree on 100% of items | `rehearsal_1/r1a_3/out/metrics.json` |
| gradient rate, BF16, 32 rows of 256 bytes | 20 KB/s, 19 GB peak. F32: 8.7 KB/s. BF16 gradient cosine 0.998 with F32 on the whole body | `results/bytegraft/smoke/rate/3` |
| `decode` | 0.23 s per item, batch 1 | rehearsal |
| `fold` | 0.26 s per document | rehearsal |
| forced-parse read | 48,384 items, 4,740 s | rehearsal |
| estimate for the first set of rounds | v2.7: about 158.6 L40S GPU-h, 180.2 to 193.4 billed hours, about $404 to $433 of GPU, $193 to $284 of tokens (assumed) | `SPEC.md` §16 |

Lesson already in the spec: the gain is mostly a text-editing skill. The editor's goal text now says so (`GOAL_V1` in `infra/pg/bytegraft_loop.py`, sha in `metrics.json` of each run).

## 6. What has not happened

- No pre-registration tag exists. `bytegraft-freeze-1` comes after the preliminary measurements.
- Step 1 is done (`4549da086`). The `twin` part of `bytegraft_look2` ran on 2026-11-07 (§0). Still to run: `fits` with `decode` (`scripts/launch_look2.sh 1 fits`), R1 (`scripts/launch_r1.sh`), and step 2's rehearsal.
- The real seed for the item sets, `/pg-lineage/bytegraft/season-seed`, has never been read. No `bank/season_1/`, no `check` and no `sealed` for the first set of rounds.
- L4, L5 and L6 have no job yet. `bytegraft_look.py` runs L1 to L3, R5 and R10 only.
- The default fit has not been timed end to end. 1,560 s is computed from the rate table.
- Round 1 stage B, round 2, `continue`, the `reads` modes, `hnetroom` and `seal` have run only in the laptop dry run, not on real models.

## 7. Next steps, in order

**v2.7, 2026-11-08.** §0 holds the current order and the step list; stage A opens with the empty patch, the deciding-row check and S and F on the 1,200 before A1 (`SPEC.md` §8).

**v2.6, 2026-11-08.** §0 holds the current order: the rehearsal, `look2` `fits` and R1 pending; then pre-registration 1, the item-set build, and round 1 stage A under v2.6 with adoption A1 first, each round opened by a research pass (`SPEC.md` §5.1). Instruments without a known-answer check (`instruments_2026-11-08.md` §6, and the new v2.6 reads) give no number until one exists (`SPEC.md` §8).

**v2.5, 2026-11-07.** `review_2026-11-07_lenses.md` and `SPEC.md` v2.5 (§1.1 C19 to C25) revise the order below. Step 1 stands, with one correction: network counters alone are not progress, since the streamer's own uploads move them every 30 s (`review` F10). Step 2 stands. Step 3 becomes: the preliminary-measurement job L4 to L8 with the agreement check, the known-answer run R1, pre-registration 1, the item-set build, the neuron map, stage A with the layer map and accuracy with one slice kept, reader run R-A, stage B, R-B, the tag `bytegraft-nonllm-1`, round 3 editors on one instance with round 2 on another, R-3, the interim W0 read, then rounds 4 and 5.

### Step 1. The renewal: no fixed budget, health checks at intervals

**Done 2026-11-07, commit `4549da086`, tested (`JOURNAL.md`).** `pg run` sets the scheduled stop at launch + 25 min and `run_job.sh` moves it to now + 20 min every 5 min on progress; `--no-lease` keeps the old deadline. The text below is the plan as written before the build.

Today every job has a fixed limit, in four places:

| place | what kills the job |
|---|---|
| `infra/aws_pg/run_job.sh:275` | `timeout --signal=KILL "${BUDGET}s"` around the job |
| `infra/aws_pg/pg.py:161` `_arm_deadline` | an EventBridge one-shot schedule `pg-reap-<instance id>` terminates the instance at budget + grace |
| `infra/aws_pg/jobs/bytegraft_editor.py:146, :218` | the editor's own deadline from `--budget-min` less `--stop-margin-min` |
| `infra/aws_pg/jobs/bytegraft_continue.py:64` | the same for class `N` continuations |

The target is no fixed budget, with these parts:

1. `run_job.sh` runs the job without `timeout`.
2. A renewal loop in `run_job.sh` runs every 5 minutes. It reads the newest heartbeat samples, which `heartbeat()` already writes every 30 s, and `out/dmon.log` for GPU use.
3. If any of `cpu_seconds`, `net_rx_bytes`, `net_tx_bytes`, `read_bytes`, `write_bytes` or GPU use moved, it pushes `pg-reap-<id>` to now + 20 minutes with `aws scheduler update-schedule`.
4. After 3 checks in a row with nothing moving, it stops renewing, and the schedule terminates the instance.

Progress in a window, v2.5: CPU seconds of any Python in the job's tree moved; GPU use above 0 in any `dmon` sample; a file under `out/` other than `dmon.log` changed; or `net_rx_bytes` grew by at least 1 MB, a download. Network alone is not progress, because the streamer's own uploads move the counters every 30 s. The loop touches `out/loop_alive` on every request and stream event, so an editor waiting on Opus counts. `pg.py:410` `classify_heartbeats` keeps its two-sample rule for `pg kill`'s guard.

- The instance roles `pg-instance-role`, `pg-bytegraft-editor-role` and `pg-bytegraft-seal-role` need `scheduler:GetSchedule` and `scheduler:UpdateSchedule` on `pg-reap-*`, plus `iam:PassRole` on `pg-scheduler-role`. Write them as policy files under `infra/aws_pg/iam/` and check them with the IAM policy simulator, as was done for the bytegraft roles.
- `pg watch` reads a fixed `deadline_utc` (`pg.py:289`). It must read the schedule's current time instead.
- Failing inputs, each a test on a cheap instance:
  - A job that sleeps forever is terminated within 25 minutes.
  - A job that computes past twice the old budget keeps running.
  - If the renewal loop itself is killed, the instance still ends at the last renewal plus 20 minutes.
- Then drop `--budget-min` from the editor and continue jobs, and update the `aws-pg` skill through staging.
- Open decision for the user, before pre-registration 1: should the editor's 55-minute cell kill (`infra/pg/bytegraft_kernel.py:39`) and its wall deadline also become health checks? Recommendation: yes. The kernel-seconds, turns, dollars and 3-`check` allotments are different. They are the measured resource that every arm gets in equal amount, so the scoreboard compares like with like. Ask the user whether the no-limits rule covers them. **Taken as the working rule on 2026-11-07** (`JOURNAL.md`): allotments stay, cell cap and wall deadline become health checks, until the user says otherwise.

### Step 2. Finish the rehearsal on real models

```bash
cd /Users/abaybektursun/projects/interp_research-bytegraft
bash studies/bytegraft/scripts/rehearse.sh <a log folder outside the repo> r1a_5 r1b_1 r2_1
```

- The results table resumes from `results/bytegraft/smoke/rehearsal_1/board/`, where `rounds/R1/published_reads.json` is already seeded.
- Stage A still has the forced-parse read (4,740 s), the curve of accuracy against Δ kept, and SVD to go.
- Then run `continue`, `reads` in the modes run, rescore, chain, value, closing, references, mount and deep, then `seal` on the miniature held-out set. Use the same order and arguments as `infra/aws_pg/jobs/bytegraft_dryrun_arms.py` lines 262 to 490.
- Every first contact with real data has found bugs so far, listed in §8. Expect more and fix them the same way.

### Step 3. The research, by `SPEC.md` §8 and §13

1. **Preliminary measurements L4 to L6** (SPEC §8 table): F′ curve at 0.1M, 1M, 5M and 17M tokens; the 5M fit restricted to body, decoder plus head, and encoder; one masked fit on top-gradient support at 10⁴ to 10⁷. Build them as a job like `bytegraft_look.py`, on published and training-list words only. Then run one live editor test on throwaway words: `scripts/launch_editor.sh`, with real `--t-dev 280` and `--t-fit` set from the timed fit.
2. **Pre-registration 1**: tag `bytegraft-freeze-1` with these pins:
   - TinyStories `f54c09fd23315a6f9c86f9dc80f725de7d8f9c64`;
   - the D_o shard (the smoke used `data/common_crawl-science_math_and_technology-0013/shard_00000006.jsonl.zst`, which is a choice, not a decision);
   - the ARC, MMLU and HellaSwag shas in `bank/manifest.json`;
   - the sha256 of `RESEARCH_methods.md`.
3. **Item-set build for the first set of rounds, with the real seed**, on the profile `pg-bytegraft-seal-profile`:
   ```bash
   ./infra/aws_pg/pg run infra.aws_pg.jobs.bytegraft_season --type r7i.2xlarge --profile pg-bytegraft-seal-profile \
     --weights models--allenai--dolma2-tokenizer --s3-prefix results/bytegraft/season_build/1/1 --json --detach \
     --args " --out /work/out --season 1 --sources-s3 s3://pg-lineage-769063704696/results/bytegraft/bank/sources/ \
       --bank-target s3://pg-lineage-769063704696/results/bytegraft/bank/season_1/ \
       --sealed-target s3://pg-bytegraft-sealed-769063704696/season_1/ \
       --stories-revision f54c09fd23315a6f9c86f9dc80f725de7d8f9c64 \
       --d-o-file data/common_crawl-history_and_geography-0017/shard_00000029.jsonl.zst \
       --dataset-pins arc:rc::olmes:full=210d026faf9955653af8916fad021475a3f00453,mmlu:rc::olmes=c30699e8356da336a370243923dbaf21066bb9fe,hellaswag:rc::olmes:full=55aa56627db098098f50549e650a00be2684f4bf,lambada=900124bf3b8235c6daf21033af9948b3f07346c4"
   ```
   The command of `PREREG_1.md`, with its shard and its four dataset pins (Lambada's added 2026-11-09); smoke builds 9 and 11 showed that a pin reaches the loader.
   This calls `pg run` directly, so the job stays in the active registry: run `./infra/aws_pg/pg ack results/bytegraft/season_build/1/1`
   right after the launch (`infra/aws_pg/operations/2026-11-09_reconcile_agent_and_bytegraft.md`); `bg_launch.sh` does it for the
   other bytegraft launches.
4. Round 1 stage A, then B, then pre-registration 2. Then `hnetroom`, round 2, rounds 3 to 5 with 5, 3 and 3 editor runs, and the one held-out read. The results table and lessons go to `results/bytegraft/board/`.

## 8. Lessons the hard way, each cost a run

- `pg run` with no `--weights` syncs the whole 170 GB cache and fills the disk. Always pass `--weights`, even just the tokenizer.
- The launcher passes `--args` through a shell, which strips JSON quotes. Use plain flags (`--fit-steps`, `--fit-tokens`).
- `datasets` reads the offline flag at import. Call `hf_online_setup()` before importing it.
- `benjamin/execute` holds English as a split (`split="eng"`), not a config.
- `oe_eval.run_eval` imports every model backend. Load tasks through `bytegraft_fold.load_task` with `no_judges()`.
- ARC's primary metric is `acc_uncond`: conditional minus unconditional log-likelihood. `bytegraft_fold` handles it.
- `pytrec_eval` and Triton need Python headers; the bake installs them first.
- Reentrant gradient checkpointing silently dropped the backward pass. A 49 KB/s "rate" was false. Assert every tensor received a gradient.
- Run each memory-hungry cell in its own process, so one OOM does not hide the next. The GPU stays held by the parent otherwise.
- bwrap's PID 1 exposes its parent's environment. Start bwrap from a scrubbed environment (`sandbox.scrubbed_env()`).
- The L40S quota is shared with other sessions: 32 vCPU now, a request for 96 is open. `bg_launch.sh` retries on no capacity. p5 (H100) had no capacity on 2026-11-06.
- A miniature folder that cuts a file hides the faults in the rows it cuts. `bank/mini_7` kept the first 2,000 rows of `d_o.jsonl`; row
  517 of smoke 8's file holds U+2028, which `str.splitlines()` splits on, so the rehearsal would have passed and the real stage A would
  have stopped (2026-11-09). Every `.jsonl` reader now goes through `bytegraft_items.read_jsonl`, which splits on "\n" alone.
- A launch that does not write its own command cannot be repeated. How smoke build 7 was launched could not be recovered; every
  bytegraft job now writes `out/args.json` first thing (2026-11-09).
- A dry run on one device cannot show a fault between two devices. Every fake runs on the CPU; the first GPU step of the rehearsal
  stopped on a CPU accumulator meeting `cuda:0` (2026-11-09).
- A known-answer test whose donor holds the answer as a weight difference is solved by subtraction. The R1 preflight (`r1_pre_1`,
  2026-11-09) found the 300 planted columns as F − F_def in four turns, for $0.23: it tested the tools and the meter, not the method
  (opening O19).
- The goal text decides the method. The first editor run from S (`explore_pre_1`, goal text v3, 2026-11-09) was told every tool
  is open, had tool names and no reference, read source for six turns, then fit a gradient ranking of 1,600 neurons: the
  comparison, not the method. Goal text v4 states the method and carries a tool reference.
- Launch rules of 2026-11-09/10 (§0 (d)), one per line:
- A pre-flight with dollar, turn and seconds caps comes before any full-length editor run; its conversation, `tool_use.jsonl` and
  first commit are read before the full run.
- The goal text is an instrument and is reviewed like code: v3 named no per-item tool and the editor ran a gradient fit; v4 named
  the method and the editor made 321 `head_patch` and 286 `patch` calls.
- A gain is reported as the method's only after a scripted arm at equal size, items and fit tokens (`matched_1` tied
  `explore_pre_2` on `check`, −0.75, −2.71 to 1.21).
- A claim about interaction or location is made on a continuous readout: accuracy put the body split's interaction at most of the
  gain, log-odds at about 38%.
- g6e.4xlarge first for any job that loads S, F and O: GPU test run 1 was killed by the host's memory on a 64 GB g6e.2xlarge.
- A file passed to a job is on S3 or under a path `pg.py` ships (`config.SHIPPED`): `matched_1m_2` died at boot on
  `--beat studies/...`. `bg_launch.sh` now refuses such an argument.
- A known-answer test must not be solvable by subtracting the two weight files (`r1_pre_1`, opening O19).
- A reference is not a ceiling until it is measured: F's whole body in O (26.00) was written as W2's ceiling, and three patches fitted
  inside S read 29.25 to 33.92 on O (`o_transfer_1`, 2026-11-10).
- An unfitted copy of the donor's values on a chosen support can lower the score; a support is judged after a fit (`o_transfer_3`:
  F's values on the editor's and the ranking's supports read 16.42 and 17.92 on O, below O's 22.00).
- A launch worktree must not change its checkout while a launcher is still retrying from it: `pg.py` `package_code` packs the working
  tree's `infra/` at each launch attempt, so a later try ships whatever is checked out then (2026-11-10).
- The comparison is run in the field's own form before it is believed weak: low rank at the default rate 1e-5, not in PEFT's form,
  read +3.00 on `check` (`m1m_lora_svd_1`); LoRA in PEFT's form at rate 1e-4 read +17.62 (`m1m_lora_lr1e-4_1`, 2026-11-10).
- The form of the change (rank-1 terms on every matrix) mattered more than which units were chosen: at about 10⁶ numbers the gradient
  ranking beat random neurons by 4.04 points on `check`, and LoRA beat the gradient ranking by 9.92 (2026-11-10).
- A new launch worktree needs the `.pgvenv` link, and a launch log is read after its first attempt: three launches retried a missing
  interpreter for one to two hours each (2026-11-10, `explore_pre_3`, `o_transfer_5`, `gpu_smoke/7`; no instance, no cost;
  `infra/aws_pg/operations/2026-11-10_pgvenv_launch_loop.md`).
- The editor's tool must train in the same form as the comparison it is asked to beat: `fit_terms` had no α until `2dd69de84`, so an
  editor refitting LoRA terms would have trained in another form than the LoRA arm it was compared with.
- A scripted run that fails must exit non-zero: `components_3` (2026-11-10, refit mode given one set) raised in its first two cells, its
  checks and commit were refused, and it wrote STATUS `exit=0`. The script backend now stops at the first failed step and exits 1, and
  `launch_editor.sh refit` runs the script's own check of `BG_SETS` before launching.
- A head-to-head is settled on items neither side has read: `compress_pre_1` kept the higher of two rounded `check` reads, the scripted
  patch had one (2026-11-10); `bytegraft_look2 --part fresh` scores stored commits on a `check` file no listed run read.
- A control's pass line is set from what the control can reach, measured, not from a round number: `letters_1` stopped at 0.95 with a
  control at 0.89 to 1.00 and every result saved (2026-11-10; at the last letter the control follows one-token words, S 0.726 against
  0.973 on words of 2+ tokens, `JOURNAL.md`).

## 9. Laptop dry runs

The session's local test venv lived in a temporary folder and is gone. Recreate one with Python 3.13 (`/opt/homebrew/bin/python3.13 -m venv <dir>`; torch has no 3.14 wheel yet) and `torch safetensors anthropic sacremoses zstandard numpy pandas pyarrow datasets scipy sentence-splitter`, then from the worktree:

```bash
PYTHONPATH=. <python> -m infra.aws_pg.jobs.bytegraft_dryrun_core --out <dir>      # BYTEGRAFT_DRYRUN_CORE_OK, 742 checks
PYTHONPATH=. <python> -m infra.aws_pg.jobs.bytegraft_dryrun_harness               # BYTEGRAFT_DRYRUN_HARNESS_OK, 30 scenarios
PYTHONPATH=. <python> -m infra.aws_pg.jobs.bytegraft_dryrun_arms --work <dir>     # BYTEGRAFT_DRYRUN_ARMS_OK, 1,896 checks
PYTHONPATH=. <python> -m infra.aws_pg.jobs.bytegraft_dryrun_reader --work <dir>   # BYTEGRAFT_DRYRUN_READER_OK 140 checks: the reader runs R-A and R-B and the two control runs, fake SDK client, no network
# the GPU smoke test's runner alone, on the arms dry run's item-set folder and look2 stand-in rows (the arms run calls it too, with --plant-failure):
BG_FAKE_BANK=<dir>/bank PYTHONPATH=. <python> -m infra.aws_pg.jobs.bytegraft_gpu_smoke --out <o> --work <w> --season 1 --bank <dir>/bank --core infra.aws_pg.jobs.bytegraft_dryrun_arms:fake_core --device cpu --rungs 316,1000,3160,10000 --fit-json '{"steps": 2, "batch_c": 2, "batch_o": 2, "max_tokens": 400}' --decode-procs 2 --state-dir <s> --guards picks --twin <dir>/twin --dev-per-task 4
# the offline run of bytegraft_look2, on the arms dry run's item-set folder (copy <dir>/bank aside first; the fake core reads BG_FAKE_BANK):
BG_FAKE_BANK=<bank> PYTHONPATH=. <python> -m infra.aws_pg.jobs.bytegraft_look2 --part twin --core infra.aws_pg.jobs.bytegraft_dryrun_arms:fake_core --bank <bank> --out <o> --work <w> --per-task 2
BG_FAKE_BANK=<bank> PYTHONPATH=. <python> -m infra.aws_pg.jobs.bytegraft_look2 --part fits --core infra.aws_pg.jobs.bytegraft_dryrun_arms:fake_core --bank <bank> --out <o> --work <w> --per-task 2 --tokens-scale 1e-4
```

Counts at `a3cd20af3` (2026-11-10, `--part fresh` and the scripted-step stop rule): core 841 checks, harness 41 scenarios, arms 2,004 checks, reader 147 checks (at `f8ed272b6`: core 841, harness 40, arms 1,992, reader 147). Counts after the sixth review (2026-11-09, Python 3.13.11, torch 2.15.0): core 742 checks, harness 30 scenarios, arms 1,896 checks, reader 140 checks (at `f0f65e052`, C63 and the outcome rule: arms 1,894; at `c9a366a58`, record versions: core 740, arms 1,887; at `d3bec8534`, the fifth review: core 735, arms 1,886; at `d02358e19`, B9 to B11: core 734, arms 1,885; at `e74c15c0c`, the fourth review: core 728, arms 1,883; at `161b91270`, the third review, O16 and C61: core 725; at `b4db1863c`, C58 and C59: core 717, arms 1,880; at `565783b05`, the memory fixes: core 707, arms 1,878; at `9ad9e0b4a`, O13: core 705, arms 1,868; at `ce6db919b`, the GPU smoke test: core 702, arms 1,867; at `b55c8f80b` and `dd22e5473`: arms 1,863; at `6baa6b2bc`, the `.jsonl` fix: core 694, arms 1,853; at `0a41ec76a`, C53: arms 1,843, reader 139; at `119db271f`, C52: core 683, arms 1,835; at `b0051894d`, C51: core 663, arms 1,649, reader 133; at `6886a06cf`: core 626, arms 1,647). The harness's timing scenario `cell_idle` failed once and passed on two reruns on 2026-11-09; `look2` prints `BYTEGRAFT_LOOK2_TWIN_OK` and `BYTEGRAFT_LOOK2_FITS_OK` and counts no checks (its `metrics.json` reads `finished`, 10 and 13 steps). The arms run prints one traceback, a read worker's message from the registered failing input at `bytegraft_dryrun_arms.py` `test_readers` (a state with a tensor the model lacks), which the run expects.

## 10. For the user

- **Decisions D1 and D2 (2026-11-08): decided by the coordinator on 2026-11-09** on the owner's word (§2): D1, two Fable 5.1 editor runs paired against round 3's Opus repeat pair; D2, the editor stays an API agent with a kernel on the instance. Both are written out in §0.
- SSM holds two of the three Anthropic keys. This session's rehearsal and test runs have used about 6 billed GPU instance-hours of the 200 so far (about 6 at 15:00Z, see `infra/aws_pg/operations/`), and the plan's own total is 180 to 193 (`SPEC.md` §16), so the rehearsal chain uses most of the slack.
- **The third Anthropic API key is coming.** When it arrives, put it in `~/.config/interp_research/keys.env` and in SSM as `/pg-lineage/bytegraft/anthropic-key-3` (SecureString). Add its row to `infra/operations/credits/ANTHROPIC_KEYS.md`. The editor role already reads `anthropic-key-*`.
- **Review staging:** `~/.claude/context-staging/CLAUDE.md` removes the two-agents-at-once limit and adds the no-limits rule.
- Decide whether BYTEGRAFT gets a GitHub ticket. NEURONLINEAGE got issue #132.
- The 96-vCPU quota request for G instances is open (case opened, current quota 32).

## 11. Infrastructure inventory

| item | name |
|---|---|
| roles and profiles | `pg-bytegraft-editor-role` / `-profile` (reads `anthropic-key-*` only), `pg-bytegraft-seal-role` / `-profile` (seeds for the item sets, held-out bucket), `pg-instance-role` (neither) |
| held-out bucket | `pg-bytegraft-sealed-769063704696`. Only the role `pg-bytegraft-seal-role` reads it |
| SSM | `/pg-lineage/bytegraft/anthropic-key-1`, `anthropic-key-2`, `season-seed` (never read), `season-seed-smoke` (throwaway) |
| word sources | `s3://pg-lineage-769063704696/results/bytegraft/bank/sources/`. CUTE TSVs come from `Leukas/CUTE` `4238eaa3` at build time |
| item-set folders | `bank/season_0/` (smoke words, coordination tests), `bank/smoke_7/season_1/` (throwaway seed, full size), `bank/mini_7/season_1/` (8 per task) |
| spend | key 1 is at $189.25 by the usage log after the live editor smoke run (`results/bytegraft/smoke/t3/llm_1`). Every run gets a row in `infra/operations/credits/ANTHROPIC_KEYS.md` |

## 12. Added 2026-11-07, after the handoff

- **The field moved.** Follow-ups to the weight-space programming post report that its Qwen3.5-0.8B MATH-500 gain is mostly a loop fix. Our E2 measured the same on 2026-11-03 and 04. The reported boundary: edits work on one localized failure, and adding a skill is open. BYTEGRAFT tests exactly that boundary, so say so when positioning results. Record: `LIT_surgery.md` §8, last subsection.
- **Before pre-registration 1:**
  - Read the primary sources behind those rows; most are read only as search summaries.
  - Search again for "WeightLoop", arXiv 2611.07319, which may be close to class `N` recipes.
  - Decide whether R1 (planted-defect control) and R2 (editor-model arm) from `IDEAS.md` enter round 1 or round 3.
- **Still open:** the user's answer on whether the no-limits rule covers the editor's per-run allotment (§7, step 1). The working rule is in `JOURNAL.md` 2026-11-07.
- **2026-11-07, later:** the two-lens review (`review_2026-11-07_lenses.md`) and SPEC v2.5. WeightLoop read (`LIT_surgery.md` §8): it does not pre-empt W1. R1 is the known-answer run; R2 waits for round 3 or later. The essay's "bitter lesson" line and the umbrella-to-bee quotes are in `SPEC.md` §0 and the review.
- **Unrelated to BYTEGRAFT:** a hackathon side project tested the SubQ API on 2026-11-07. Nothing here depends on it.

## 13. §0 as it stood on 2026-11-09 (history)

No round has run. Read, in this order: `MISSION.md` (the mission, working rules 1 to 9, the words we use), `SPEC.md` v2.7 (§1.1 C26 to C46 list what changed; §8 "Stage A as the code runs it" lists where the code still differs), `openings_2026-11-08.md` (what the preliminary measurements opened), `adoptions_2026-11-08.md` (Fable's decisions A1 to A19 and L1 to L7, and the two decisions for the user), `instruments_2026-11-08.md` (the teacher-forced scorer's zero, its cause and fix; §9, the review's findings with their status and every instrument's known-answer check), `review_2026-11-08_instruments.md` (the adversarial review of the per-item instruments), `research_pass_2026-11-08.md` (research pass 1, merged into `LIT_surgery.md` §9).


**Where things stand at `40a939be7`, 2026-11-09 19:10Z. Start here.**

The code is at `40a939be7` on `research/bytegraft` (pushed: no). Dry runs there: core 742, harness 30, arms 1,896, reader 140
(§9). Today: two memory faults fixed and measured (GPU test runs 2 to 4); six reviews, each finding's status in
`instruments_2026-11-08.md` §12 to §17; research pass 3 and its adoptions; openings O9 to O18; predictions up to Y42 (`SPEC.md` §15);
SPEC changes up to C63; record versions for resumed reads; `PREREG_1.md` lists what the rehearsal already read. Readings: `JOURNAL.md`.
Later on 2026-11-09, at `5008091de`: R1 made launchable (goal text v3, no data folder, C(F) read on R1's own `dev`, `--model`, the
kernel's logs copied during the run, `launch_r1.sh` passing extra arguments), the reader's `--max-dollars` and any results-table prefix,
round 2's kept set as its default. Dry runs there: core 742, harness 31, arms 1,898, reader 147. Nothing of it has run on a GPU.

Running: the rehearsal's stage A step `r1a_4`, instance `i-05b044c78821b7c8d` (g6e.4xlarge, us-east-1d), launched 15:39:03Z from
`../interp_research-bytegraft-launch` at `c9a366a58`; step prefix `results/bytegraft/smoke/rehearsal_2/r1a_4`, results table
`results/bytegraft/smoke/rehearsal_2/board/`, item set `results/bytegraft/bank/mini_8/season_1/`. The local `rehearse.sh` chain that
launched it was stopped on purpose at 16:01:36Z, so it cannot launch `r1b_1` from the old commit; the instance runs on.

Next, in order (the owner's decision of 2026-11-09, `JOURNAL.md`):
1. When `s3://pg-lineage-769063704696/results/bytegraft/smoke/rehearsal_2/r1a_4/STATUS` reads `exit=0`: move
   `/Users/abaybektursun/projects/interp_research-bytegraft-launch` to `5008091de` or later (detached, clean; `40a939be7` would run every
   round 2 arm, not the kept set), and from there run
   `BG_TYPES=g6e.4xlarge bash studies/bytegraft/scripts/rehearse.sh <log folder> r1b_1 r2_1`. The step prefixes must be fresh; `r1b_1` and
   `r2_1` have never launched. If STATUS reads `exit=1`: read `job.log`'s traceback, fix it here, have the fix reviewed, and relaunch stage A
   as `r1a_5` on the same table.
2. R1, decided by the coordinator on 2026-11-09: smoke_7's items (1,200 `dev`), no data folder (its ranking by ‖Δ(n)‖ holds about 60 of
   the 300 planted neurons), goal text v3, C(F) for the pass rule read by the job on the same `dev` items (`out/r1_dev.json`, `r1_pass` in
   `metrics.json`). It needs nothing from the rehearsal. From a launch worktree at `5008091de` or later:
   - Preflight: `BG_LOG=<log> bash studies/bytegraft/scripts/launch_r1.sh r1_pre_1 1 1 --limit-dollars 2 --limit-turns 10 --limit-seconds 1800`.
     Read under `s3://pg-lineage-769063704696/results/bytegraft/r1/r1_pre_1/out/`: `r1_dev.json` (before the first turn), `config.json`,
     `conversations/1.json`, `turns/`, `cells.jsonl`, `metrics.json` `meter`. Stop and fix if F_def's `dev` score is not below F's by more
     than 2 points, the goal text's numbers differ from `r1_dev.json`, a turn's model is not `claude-opus-5-5`, or refusals or kernel
     crashes appear.
   - Then R1: `BG_LOG=<log> bash studies/bytegraft/scripts/launch_r1.sh r1_1 1 1` (10,800 kernel seconds, 250 turns, $25). The outcome is
     `metrics.json` `r1_pass` and `r1_reasons`.
3. The editor's attention tools (`../interp_research-bytegraft-attn`, branch `research/bytegraft-attn`): merged after review and one GPU
   test run, before round 3.
4. Pre-registration 1's tag `bytegraft-freeze-1`, with `PREREG_1.md`'s open lines filled (Y39, Y41, Y42 read by `r1a_4`); the item-set
   build with the real seed (`PREREG_1.md`, the build command); round 1 stage A on the real item set, on g6e.4xlarge; the reader's R-A,
   with `--count-only` first.
5. Stage B and R-B; round 2 cut to about half; round 3 with the attention tools.

Worktrees: `../interp_research-bytegraft` (this one, branch `research/bytegraft`): all code and documents. `../interp_research-bytegraft-launch`:
rehearsal launches, detached at the commit it launches. `../interp_research-bytegraft-launch2`: GPU test runs, detached likewise. The review
worktree: read only. Nobody edits a launch worktree; code reaches a launch only through a new detached commit there.

SSM holds two of the three Anthropic keys (§10).

Open work for the editor before round 3 (written out below): the massive-activation scan (M7), the detector-neuron tool (M8), and the
edit-row gradient arm (M9), decided at round 2's planning with its cost. From opening O18, not built now: a target for the per-item
tools that reads the boundary decision at the row before j* on the 18 items whose answer parses differ from C-1 on; and O13 read on the
`dev` items, so each editor's first-divergence row carries a flag.

| step | state | artifact |
|---|---|---|
| 1. The renewal: no fixed budget, health checks at intervals | done | commits `4549da086`, `081f2c884`; `results/bytegraft/lease/1/` |
| preliminary measurements, `look2` `--part twin`, 2026-11-07 | done: the agreement check, `decode` throughput, L8, R1's defect, the per-layer count of the most-changed neurons | `s3://pg-lineage-769063704696/results/bytegraft/look2/1/twin/out/metrics.json` |
| the teacher-forced scorer's zero | cause found and fixed, commit `948262231`; the fixed scorer has not been rerun on the real model | `instruments_2026-11-08.md` |
| 2. The rehearsal on the miniature item-set folder | pending | §7 step 2 below |
| `look2` `fits` (L4 to L6) | pending; about 6 GPU-h by the job's docstring | `scripts/launch_look2.sh 1 fits` |
| R1, the known-answer run | pending; F_def uses 300 neurons. Before it runs: review C1 (score the standing commit's reasons) and C6 (`unexplained`, `changed_outside_neurons`), SPEC v2.7 C43 | `scripts/launch_r1.sh` |
| the editor's per-item instruments, and checks for the eight instruments that had none | done, commit `f40a466e5`; dry runs core 472, harness 30, arms 1,515 | `instruments_2026-11-08.md` §9.2 |
| adversarial review of those instruments | done, commit `bd24152a1`: 1 finding would give a wrong number in round 1 (W1), 8 could, 6 need a GPU, 5 change no number | `review_2026-11-08_instruments.md`; status of each in `instruments_2026-11-08.md` §9.1 |
| stage A's reads in code | done, commit `b217c9cd3`, run on fakes only; dry runs core 495 checks, harness 30 scenarios, arms 1,586 checks | `infra/aws_pg/jobs/bytegraft_round1.py`; `SPEC.md` §8 |
| SPEC v2.7 | done, documents only: `attribution` for `direct_effect`, the A18 check defined, the three reads before A1, entry fields, the code's stage A written in | `SPEC.md` §1.1 C40 to C46 |
| code fixes of 2026-11-08 | done: the editor's data folder holds the neuron map and the layer map, round 1 reads by `decode` in the job and three workers, `attribution` renamed and refused without a recorded check, entry fields of C43 (`2c9db5965`); the folder's leak filter (C47) and the worker count from free memory (C48) (`b8926b9b8`) | `SPEC.md` §8, "Stage A as the code runs it", rows 13 to 19 |
| adversarial review of stage A's code | done, commit `53112e467`: 1 finding would give a wrong number in round 1 (W1, the deciding row predicted the gold's leading space), 7 could, 5 need a GPU, 5 change no number | `review_2026-11-08_stage_a.md`; status of each in `instruments_2026-11-08.md` §10 |
| the stage A review's fixes | done, the commit after `53112e467`: the deciding row predicts the first gold byte that is not a space (C49); the check on `attribution` ablates every neuron and needs 200 above the spread (C50); A3's check on 72 items stops the job; the dose match over one item set; keystone-free random sets; A5 without the BOS row; the item-set folder a required launch argument; `check` rounded in the editor's data folder; dry runs core 626, harness 30, arms 1,633. Open: stage A review U1, U2, U3 (the GPU reads them), §16 not recomputed (N2), reason rows written with plain `open()` (N3) | `SPEC.md` §1.1 C47 to C50, §3.8, §8; `JOURNAL.md` |
| round 1 stage A | **ready to launch, pending the user's word.** `BG_LOG=<log file> bash studies/bytegraft/scripts/launch_round1.sh <attempt> A <item-set folder>`, the folder an S3 prefix ending in `/`; for the first attempt with the season's folder: `BG_LOG=/tmp/bytegraft_r1a_1.log bash studies/bytegraft/scripts/launch_round1.sh 1 A s3://pg-lineage-769063704696/results/bytegraft/bank/season_1/`. The script passes `--twin` and `--planted` (look2's stored rows and `metrics.json`). The job opens with `dev` and `check` reads, so the folder it names must hold the season's items built with the real seed (pre-registration 1, §7 step 3). Before A1, in order: the empty patch `R1.empty`; the deciding-row check at the deciding row against look2's stored `decode` rows (tolerance 1e-4; a mismatch stops the job); S and F on the 1,200; the keystone list | `SPEC.md` §8 |
| preparation of 2026-11-09, nothing on a GPU | done: three faults found by reading (`JOURNAL.md` 2026-11-09) | the rows below |
| `rehearse.sh` brought to the real launch's arguments | done, commit `56646af37`: O's weights (`models--allenai--OLMo-2-0425-1B`, which the O reads load), `--twin` and `--planted` (look2's stored rows and `metrics.json`) for the round 1 steps, as `launch_round1.sh` passes them; not run | `scripts/rehearse.sh` |
| Y36 and the predictor-bit record | done, commit `25549e34e`: the deciding-row check records whether the predictor's bit at C-1 with the space ahead equals the forced step's class, one predictor forward per spaced item; prediction Y36 written before data | `stage_a.json` `v26.deciding_row_check.predictor_bit_at_C1`; `SPEC.md` §8, §15 |
| `--dataset-pins` in the plain form `alias=sha,alias=sha` | done, commit `25549e34e`: the launcher's shell strips JSON quotes (§8); JSON still accepted | `bytegraft_season.parse_pins` |
| suite pins reach their subtasks; OLMES reads `revision` | done, commit `c34838eaf`: a pin keyed by `arc:rc::olmes:full` (2 subtasks) or `mmlu:rc::olmes` (57) now reaches each subtask; OLMES at `b501f111` passes a task config's `revision` to `datasets.load_dataset` (`oe_eval/tasks/base_task.py:178`) | `bytegraft_fold.task_config` |
| pre-registration 1 | drafted, not tagged: commits `163ed3586` and `c34838eaf`; the tag `bytegraft-freeze-1` goes on the commit that holds it, right before the item-set build | `PREREG_1.md` |
| the reader runs R-A and R-B and their control runs | built with their dry run and launch script, merged (`c0c7048ab`); `check` values follow §5.4, R-B's added inputs and the copy of R-A's diagnosis to the results table, commit `6886a06cf`; not run | `infra/pg/bytegraft_reader.py`, `scripts/launch_reader.sh`, `scripts/READER_BRIEF.md` |
| laptop dry runs | green at `6886a06cf`: core 626 checks, harness 30 scenarios, arms 1,647 checks, reader 133 checks; `look2` offline `twin` and `fits` pass | §9 |
| the deciding row moves to S's first wrong byte (C51) | done, commit `b0051894d`, run on fakes only: j* is S's first wrong answer byte under `decode` (C49's byte when S is right), read on the prompt plus gold[:j*] on `generate`'s parse; every per-item instrument takes `offset=`; the deciding-row check compares at j*; dry runs core 663, harness 30, arms 1,649, reader 133. The measurement: S's first error is at C49's byte on 127 of the 350 items F gets right and S wrong | `SPEC.md` §1.1 C51, §3.8; `JOURNAL.md` 2026-11-09; `instruments_2026-11-08.md` §11 |
| research pass 2 and openings O9 to O12 | merged (`0b8af51ca`): `research_pass_2026-11-09.md`, `openings_2026-11-09.md`, `adoptions_2026-11-09.md` (B1 to B8, M1 to M5), `results/look2_first_errors/` | `adoptions_2026-11-09.md` |
| C52: margins (B4), the forced first divergence read with Y37 (B2, B3), the first-divergence table (B1, B6), the strict scorer in every table (B5), unchanged entries of Δ (B7), W1 restated (B8) | done, the commit after `0b8af51ca`, run on fakes only; dry runs core 683, harness 30, arms 1,835, reader 139 | `SPEC.md` §1.1 C52, §2.1, §2.2, §3.3, §8, §15 Y37, §16; `instruments_2026-11-08.md` §11.1 |
| C52 committed | `119db271f` | as above |
| the review of C51 (`review_2026-11-09_c51.md`) and the coordinator's decisions | done, the commit after `119db271f`, run on fakes only: the deciding-row check against this job's own rows with the invariant (C1); A18's children given j* (C2); `patch`'s prefix fields (C3); SPEC C53, the float-rounding rule for the deciding-row and A3 checks, with the ieee diagnostic (U1); the forced-parse comparison in the O10 read (U2); `dose_match` records "not matched" (U3); N1 to N7. Dry runs core 694, harness 30, arms 1,843, reader 139 | `SPEC.md` §1.1 C53, §3.8, §8, §16; `instruments_2026-11-08.md` §12 |
| the first launch: the smoke build of the item set (smoke 8) | done, `exit=0` at 09:12:58Z 2026-11-09 on `i-0e5e9894dd35fa334`, about 9 billed minutes of r7i.2xlarge; every seed-decided file byte-identical to smoke 7's; it found the `.jsonl` read fault (U+2028 inside a row; `splitlines()`), fixed on the reader side with `out/args.json` in every job and the rehearsal moved to `smoke/rehearsal_2/` and `bank/mini_8`, the commit after `0a41ec76a`; bytegraft launches leave the active registry at launch (`bg_launch.sh`) | `JOURNAL.md` 2026-11-09; `results/bytegraft/smoke/season_build/8/1/`; `infra/aws_pg/operations/2026-11-09_reconcile_agent_and_bytegraft.md` |
| the second review, of the C52 and C53 code (`review_2026-11-09_c52_c53.md`), and the coordinator's decisions | done, the commit after `6baa6b2bc`, run on fakes only: SPEC C54 (an S item with no stored position stops the deciding-row check; Y37's population 321 of 350, the items whose first wrong byte is the last gold byte left out; the editor's table shows the strict read on `dev` only; first-divergence rows with a drawn `check` word leave the folder's copy; the reads that decide nothing run after A1); the ieee child loads S alone; 5 items per task by seed; `stage_a_forced.json` counts only; `generate`'s processor list checked in the forced read; dry runs core 702, harness 30, arms 1,863, reader 140 | `SPEC.md` §1.1 C54, §8, §15 Y37; `instruments_2026-11-08.md` §13; `JOURNAL.md` 2026-11-09 |
| the rehearsal's first step, `smoke/rehearsal_2/r1a_1` | stopped 12 minutes in, in `R1.S`'s `realized_change`: a CPU accumulator met the residuals on `cuda:0`; fixed in the commit after `b55c8f80b`, with every tensor constructor of the library and the round jobs read for the same fault (none other found); `bytegraft_venv.ensure` now stops `unattended-upgrades` and the apt-daily units before `apt-get` and waits up to 600 s for the dpkg lock (smoke build 10's first attempt died at boot on it) | `JOURNAL.md` 2026-11-09 |
| the GPU smoke test (SPEC §13.3) | built, commit `ce6db919b`: `infra/aws_pg/jobs/bytegraft_gpu_smoke.py`, `scripts/launch_gpu_smoke.sh <attempt> <item-set folder>`; on the arms fake 98 tests, all passed but the planted failure and the one test behind it. Launch requested from the pinned worktree at `ce6db919b`; no file under `results/bytegraft/gpu_smoke/` at 11:09Z, so its state is not known here | `JOURNAL.md` 2026-11-09 |
| smoke builds 9, 10 and 11, and Lambada's pin | done 2026-11-09: 9 (a nonexistent ARC revision) and 11 (a nonexistent Lambada revision) stopped on `RevisionNotFoundError`, so a pin reaches the loader; 10's first attempt died at boot on the dpkg lock, its second passed with the four pins, every file equal to smoke 8's but `revisions.json`. `PREREG_1.md` and §7 step 3 carry `lambada=900124bf3b8235c6daf21033af9948b3f07346c4` | `JOURNAL.md` 2026-11-09, the first launches |
| the rehearsal's second step, `smoke/rehearsal_2/r1a_2` | running at 11:09Z: g6e.2xlarge `i-03aba4640ca63b31b`, launched 10:43:03Z from `dd22e5473`; `job.log` and `heartbeat.jsonl` written at 11:09:13Z; the results table holds `R1.S`, `R1.empty`, `R1.F`, `R1.F2` (11:03:45Z) and `stage_a_bases.json` (11:06:41Z). First rows in the JOURNAL, exploratory | `results/bytegraft/smoke/rehearsal_2/` |
| the deciding-row check's first reading on the real models, and opening O13 | `r1a_2`, 11:12:24Z: "equal within float rounding" over 2,357 items, Y36 999 of 999 (S) and 956 of 956 (F), bases equal to look2's; `parse_differs_S_F` 332 of 1,157 became O13, the parse swap after O10 with Y38 (SPEC C55), in code in the commit after `4ecbac67a`, run on fakes only; dry runs core 705, harness 30, arms 1,868, reader 140 | `JOURNAL.md` 2026-11-09; `openings_2026-11-09.md` O13 |
| GPU smoke test 1 and the memory faults | test run 1 (`ce6db919b`, g6e.2xlarge, about $2.71): 80 of 98 tests recorded, 76 passed; a read worker died of GPU memory at `stageA.keep_curve`, the job was killed by host memory in `stageA.o_reads`. Fixed in the commit after `9ad9e0b4a`: the per-read worker count with the allocator's free blocks returned first (C48 amended), a dead worker's exit code and stderr in the error and its pool thrown away, the SVD table freed after `save_svd`, the library's reference to the last candidate state dropped after each entry, the memory record per read and per test, `--tests`. Stage A and the GPU smoke test run on g6e.4xlarge (`BG_TYPES`, default `g6e.4xlarge,g6e.2xlarge`) until a measured host peak under 50 GB. Also C56 (tied bits in the parse checks) and O14 (A18 at layers 0, 5, 10; C57, Y39) | `infra/aws_pg/operations/2026-11-09_gpu_smoke_1.md`; `JOURNAL.md` 2026-11-09 |
| opening O15, the kinds, the margin target | done in the commit after `5a6fee4f8`, run on fakes only: `edit_row` and `kind` in every first-divergence row of the editing tasks and the kinds counted per task (C58, Y40); `attribution` and `ablate_effect` with `target="margin"`, A18 recording both Spearmans (C59); `results/look2_first_errors/failure_kinds.py` and its output | `openings_2026-11-09.md` O15; `JOURNAL.md` 2026-11-09 |
| the third review (`review_2026-11-09_o13_to_c59.md`), O16 and C61 | done in the commit after `b4db1863c`, run on fakes only: O13's answer-bits-only swap with Y38 amended (U1); C56's tied-read count (U2); each worker's peak GPU memory in the record (U3); the sixth kind and N2 to N6; `rows="all"` on `ablate_effect` and `attribution`, the all-row check at layers 0, 5, 10 and 15 with Y41 (C60); the copy map reads the margin and Y30 is read only with 50 nonzero scores (C61) | `instruments_2026-11-08.md` §14; `SPEC.md` §1.1 C60, C61; `openings_2026-11-09.md` O16 |
| research pass 3 (`research_pass_2026-11-09b.md`) and the coordinator's decisions | done in the commit after `e74c15c0c`, run on fakes only: B9, verified recall and slope beside every A18 Spearman; B10, the every-row guards (cancellation ratio, row-0 share, `ablate_effect` rows `all_but_first` and `first`, 40 more forwards per checked layer); B11, the body swap split into attention and MLP after A3 (SPEC C62, Y42, opening O17); M6 to M9 recorded with when they are decided | `adoptions_2026-11-09.md` (research pass 3); `LIT_surgery.md` §9 (29 rows); `SPEC.md` C62, Y42; `openings_2026-11-09.md` O17 |
| **launches come from pinned worktrees** | since `r1a_2`, every launch is made from a detached worktree at the commit it runs: `../interp_research-bytegraft-launch` (the rehearsal, at `dd22e5473`) and `../interp_research-bytegraft-launch2` (the GPU smoke test, at `ce6db919b`). The rule: nobody edits those two worktrees; code changes are made in this worktree on `research/bytegraft` and reach a launch only through a new pinned worktree at a named commit | coordinator, 2026-11-09 |
| next | see "Where things stand" above | |

**The preliminary measurements of 2026-11-07,** on the 1,200 published CUTE items of the smoke item-set folder (100 per task), by `decode`, all exploratory, keys under `steps` of the `look2` metrics file above: C(S) 23.83 (`twin_S.C_decode.C`), C(F) 54.33 (`twin_F.C_decode.C`), a gap of 30.5. S with F's body 42.3, S with F's decoder 13.6, the weight average at α 0.5 31.5 (`twin_swap_body`, `twin_swap_decoder`, `twin_alpha_0.5`, as read in `openings_2026-11-08.md`). `decode` 0.22 s per item on one process (`twin_S.s_per_item_decode`), 8.69 items per second with four processes against 4.48 with one (`throughput.4.items_per_s_total`, `throughput.1.items_per_s_total`). O 22.0, O with F's body 26.0 at α 1 and 27.1 at α 0.5 (`L8.O.C`, `L8.O_with_F_body.C`, `L8.O_with_F_body_alpha_0.5.C`). R1's defect drops C(F) by 3.58 points at 100 neurons and 5.42 at 300 (`R1_defect.100.drop`, `R1_defect.300.drop`), so F_def uses 300. The teacher-forced scorer read 0 on every task on every state; agreement 0.457 to 0.864, speedup 1.6 to 1.8 (`G_TWIN.verdict.same.agreement_min`, `G_TWIN.verdict.same.speedup_min`), so it is cancelled and `decode` scores everything.

**The teacher-forced scorer's cause and fix** (`instruments_2026-11-08.md`). The parse in `decode_tf` never set the last prompt byte's boundary under the "next" convention (`mask[0, C - 1] = False`), so the first answer rows read the body output of the patch before the prompt's last patch; `decode` has a boundary there on 1,200 of 1,200 items. Under "same", each bit landed one position early. Two more faults: the byte was the argmax of the folded probabilities, not the folded argmax over all 520 classes, and the saved boundaries were replaced after the last forward. Fixed in `948262231`: z_{C-1} is set as `generate`'s forced step sets it, "same" raises, the byte is the folded argmax over 520 classes, and the loop stops before replacing the mask. `test_decode_tf_known` checks it against `decode` on a fake whose forward and `generate` agree, and both old rules must fail it. Its agreement, stability and speedup on the real model are unmeasured until a rerun of the agreement check.

**Two decisions, open on 2026-11-08, decided by the coordinator on 2026-11-09** on the owner's word of that day, "No there are no decisions that are mine. You are working autonomously." (§2):
- **Decision D1, the editor model: decided 2026-11-09 by the coordinator.** Two editor runs on Fable 5.1 paired against the Opus repeat pair of round 3 at the same angle, P0 and allotment; the model id taken from the API's model list at launch; the cost written in round 3's PLAN.md before they run. The text as written on 2026-11-08 follows. MaceTenth's README reports weight writing by model: Breakout 500 (Fable), 55 (Opus), 10 (Sonnet); which-game reading 4 of 4 for Fable, Opus and Sonnet, 1 of 4 for Haiku. If the editor model matters that much, the choice of Opus 5.5 as the editor is the single largest lever in the plan. Option: two of the editor runs on Fable 5.1 through the API, inside the $400 soft ceiling, paired against two Opus runs with the same P0 and allotment. The model id is not typed from memory; it is taken from the API's model list at launch time. (Adoptions wrote "two of the twelve"; SPEC v2.6's rounds hold 11 editor runs.)
- **Decision D2, the editor's execution substrate: decided 2026-11-09 by the coordinator.** The editor stays an API agent with a kernel on the instance: built; sandbox check 20 of 20 at `results/bytegraft/smoke/sandbox/3`; live run 9 turns, $0.147, at `results/bytegraft/smoke/t3/llm_1`. The options as written on 2026-11-08: API agent with a kernel on the instance (recommended), or a Claude Code subagent driving the instance.

**Open work for the editor, before round 3 (adoptions M7 and M8 of `adoptions_2026-11-09.md`, from `research_pass_2026-11-09b.md`).**
Each is built during stage A with its own known-answer checks and a review, and goes to the editor only after both.
- **M7, proposal 4: a massive-activation scan of both bodies and a list of neurons not to edit.** On 20 items, per layer, the largest
  |residual| per row, and the neurons whose `down_proj` write at row 0 exceeds 100 times the layer's median write; the list goes in the
  editor's data folder as not to be edited, and A18's Spearman is reported with and without them. References: Sun, Chen, Kolter, Liu,
  arXiv 2402.17762 (§1 to 3; zeroing four massive activations took WikiText perplexity from 5.47 to inf); Yu et al., The Super Weight,
  arXiv 2411.07191 (§1 to 3; OLMo-1B layer 1 `down_proj` [1764, 1710] and [1764, 8041]). Pass 3 §A.
- **M8, proposal 6: a written detector neuron in a quiet neuron, as one tool and one worked example.** At the `del_word` edit row: gate
  rows from a probe separating edit rows from copied rows at the MLP input, up rows from a context probe, the down column from the mean
  gradient of B4's margin at the edit row; placed in the quietest neurons of the chosen layer, with the sign rule checked. Offline check:
  it fires on held-out `del_word` edit rows and stays silent on copied rows, ordinary text, the last prompt row and other tasks' edit
  rows. References: Huang et al., Transformer-Patcher, arXiv 2301.09785 (§1 to 5.1); Uhlemann (NeoCortex), "Knowing Is Not Committing"
  v0.3, https://github.com/NeoCortex0815/knowing-is-not-committing (§3.6 to 3.8, §8); Abbas, weightsmith,
  https://github.com/adeeb10abbas/weightsmith (README, `study/results/ctrl/README.md`). Pass 3 §C, §D.

The budget under v2.7 (`SPEC.md` §16): about 158.6 L40S GPU-h, 180.2 to 193.4 billed instance-hours against the ceiling of 200 (198.2 to 212.8 with the 10% rerun reserve), and $193 to $284 of API tokens against the soft ceiling of $400 (hard ceiling $600, 2026-11-08); all assumed, measured by the round jobs. v2.7 adds 1.2 GPU-h to v2.6's 157.4: the three reads before A1, and each random comparison read both unscaled and dosed.

The text from here down is the handoff of 2026-11-07, with its step list kept as written; §0 above supersedes its order.

**The engineering is ready except one launcher change, and no round has run.** The next agent does three things in order. First, build the renewal that replaces fixed job budgets (step 1). Second, finish the rehearsal on the miniature item-set folder (step 2). Third, start the research at the preliminary measurements L4 to L6 and pre-registration 1 (step 3).

The session that wrote this ran with transcript saving off and cannot be resumed. Everything it knew that matters is in this file, the files it points to, git, and S3.
