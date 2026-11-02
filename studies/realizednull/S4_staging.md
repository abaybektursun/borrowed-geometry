# REALIZEDNULL — S4b staging log (session-2 inputs, no rental), 2026-11-02 UTC

Executor log for SPEC §9.6 steps 1, 3, 4 and the plan half of step 6. Worktree
`/Users/abaybektursun/projects/interp_research-realizednull`, branch `science/realizednull`. Nothing was rented,
no model was downloaded, nothing was committed. All AWS calls use `--profile fuelos --region us-east-1` unless a step
says otherwise.

## Pre-check, 2026-11-02T07:43:57Z

- HEAD `d0672e5873003e25c9ab103c179be846bcb3d6a2`, `HEAD:infra` tree `92db184969a66fa014135724d1f1dcc279ed47dc`.
- `git status --porcelain -- infra` prints one line: `?? infra/pg/realizednull_provenance.json`.
- `infra/vast/.preflight_pass` absent.
- Local AWS profiles: `default`, `abay`, `mendeleev-box`, `teacherspet`, `fuelos`.
- Source prefixes, `aws s3 ls --recursive --summarize s3://pg-lineage-769063704696/results/<prefix>/ | tail -2`:

| prefix | objects | bytes |
|---|---|---|
| `shackleton_census14b_banks` | 153 | 128853794 |
| `shackleton_r_v1_14b` | 13 | 15154194 |
| `shackleton_r_v1a_14b` | 12 | 3340029 |
| `gutenberg_gb3_am1b_harden` | 40 | 713122192 |

  These equal the handoff's table. The mirror `results/mdl/realizednull_q14_inputs/` read 0 objects, 0 bytes.

## Step 1 — mirror copy (coordinator decision: no IAM change)

**Copy, 2026-11-02T07:44:19Z → 07:44:32Z.** I ran the handoff's four commands, one per prefix. The only change was
an added `--only-show-errors` to keep per-object lines out of the terminal:
```
aws s3 cp --recursive s3://pg-lineage-769063704696/results/<prefix>/ s3://pg-lineage-769063704696/results/mdl/realizednull_q14_inputs/<prefix>/ --profile fuelos --region us-east-1 --only-show-errors
```

| prefix | start | end | exit | error lines |
|---|---|---|---|---|
| `shackleton_census14b_banks` | 07:44:19Z | 07:44:24Z | 0 | 0 |
| `shackleton_r_v1_14b` | 07:44:24Z | 07:44:25Z | 0 | 0 |
| `shackleton_r_v1a_14b` | 07:44:25Z | 07:44:26Z | 0 | 0 |
| `gutenberg_gb3_am1b_harden` | 07:44:26Z | 07:44:32Z | 0 | 0 |

No copy was retried.

**Summary, 2026-11-02T07:44:35Z.**
```
aws s3 ls --recursive --summarize s3://pg-lineage-769063704696/results/mdl/realizednull_q14_inputs/ --profile fuelos --region us-east-1 | tail -2
Total Objects: 218
   Total Size: 860470209
```
This equals the required 218 objects and 860,470,209 bytes.

**Per-key check, 2026-11-02T07:44:55Z → 07:45:16Z.** Handoff lines 96–195 hold 100 `sha256  key` lines. Their keys
and values equal `infra/vast/cells/realizednull_q14_inputs.json → sha256` exactly (100 keys, set-equal, every value
equal). For each key I ran `aws s3api head-object --query '[ContentLength,ETag]'` on `results/<key>` and on
`results/mdl/realizednull_q14_inputs/<key>`. Nothing was downloaded for this check.
- 100 of 100 sizes equal. 100 of 100 ETags equal. Mismatches: none.
- Bytes over the 100 mirrored keys: 390,769,231.
- The 96 banks are all 1,310,848 bytes, so size equality alone cannot detect a swapped bank. The ETags can. The 95
  single-part ETags are the MD5 of the content. The 96 mirrored bank ETags are all distinct (96 unique). A
  deliberately wrong pair (source `L0__core32` against mirror `L0__anti32`) reads `02fd618e…` against `535cfb4f…`,
  DIFFER.
- One input is multipart: `v1abl_gb_banks.npz`, 264,811,037 bytes. Its ETag is `6bf55cd5577ea0b46ec1f2316ce82de0-32`
  on both sides.

**Streamed sha256, 2026-11-02T07:45:39Z.** Only two of the 100 inputs are JSON. I read "the four small JSON inputs"
as the non-bank inputs and streamed the three that are small. Command:
`aws s3 cp s3://pg-lineage-769063704696/results/mdl/realizednull_q14_inputs/<key> - | shasum -a 256`.

| key | bytes | mirrored sha256 | handoff sha256 | result |
|---|---|---|---|---|
| `gutenberg_gb3_am1b_harden/cells/gb3_full/v1abl_window_nll.json` | 74,951 | `77df383b7b974a42c84fb07b7f64f91dd7ccb3eeedef94b4881a6672d2ed180b` | same | MATCH |
| `shackleton_r_v1a_14b/cells/v1a_full/v1abl_rows.json` | 890 | `c10efcdc5ff53603dc65401b606f58ac182f1ec3e30d732e71946e772d0fa355` | same | MATCH |
| `shackleton_r_v1_14b/topenergy_14b.npz` | 40,945 | `f2c3fe442f36f07e3312633fec87f3036ed39f18b69bacbd1908ce0345d72007` | same | MATCH |

The fourth non-bank input, `v1abl_gb_banks.npz` (264 MB), was not streamed. That would be a 264 MB download onto
the laptop. Its handoff hash `7e57919a…` comes from GB-3's `_done.json` and was never re-streamed from S3 by anyone.
Here only size and multipart-ETag equality with the source are shown. N7's `verify_inputs` asserts its sha256 on
the box before the model loads.

## Step 2 — read access as the box sees it

The `mendeleev-box` profile exists locally.

**2026-11-02T07:46:10Z**, the step's command:
```
aws s3 cp s3://pg-lineage-769063704696/results/mdl/realizednull_q14_inputs/shackleton_census14b_banks/out/banks/q_proj__L0__core32.npy - --profile mendeleev-box --region us-east-1 | head -c 16 | xxd | head -1
00000000: 934e 554d 5059 0100 7600 7b27 6465 7363  .NUMPY..v.{'desc
```
The read succeeded: the bytes are the `.npy` magic and header. The CLI then printed `[Errno 32] Broken pipe`. That
line is expected, because `head -c 16` closes the pipe after 16 bytes.

**2026-11-02T07:46:20Z**, one key from each of the other copied prefixes, read with `--profile mendeleev-box` to
`/dev/null`:
- `shackleton_r_v1_14b/topenergy_14b.npz`: exit 0.
- `shackleton_r_v1a_14b/cells/v1a_full/v1abl_rows.json`: exit 0.
- `gutenberg_gb3_am1b_harden/cells/gb3_full/v1abl_window_nll.json`: exit 0.

**Control, same time.** The box profile on the original key `results/shackleton_r_v1a_14b/cells/v1a_full/v1abl_rows.json`
returns `An error occurred (403) when calling the HeadObject operation: Forbidden`, for both `s3api head-object` and
`s3 cp`. So this check can fail, and the mirror is the only path the box can read.

## Step 3 — corpus job R6a (`pg`, no weights)

**Pre-launch, 2026-11-02T07:46:56Z.** `pg` tars the working-tree `infra/`, `configs/` and `scripts/`
(`infra/aws_pg/pg.py: package_code`), not HEAD. So I checked that the other agent had no uncommitted code there.
`git status --porcelain -- infra configs scripts` printed only `?? infra/pg/realizednull_provenance.json`, at HEAD
`d0672e587`. `./infra/aws_pg/pg ps` printed `no pg-lineage instances running  ->  $0 GPU spend`.

**Launch, 2026-11-02T07:47:01Z:**
```
./infra/aws_pg/pg run infra.aws_pg.jobs.realizednull_q14_corpus --type g6.xlarge --no-weights --s3-prefix results/mdl/realizednull_q14_inputs --budget-min 20 --detach
launched i-0a0662309a2bbceca  type=g6.xlarge  s3=results/mdl/realizednull_q14_inputs  reap=at(2026-11-02T08:17:05)
```
`./infra/aws_pg/pg watch results/mdl/realizednull_q14_inputs` started at 07:47Z in the background.

**Watch, 2026-11-02T07:47:14Z → 07:49:17Z:**
```
[watch] resolved instance from tag:s3prefix=results/mdl/realizednull_q14_inputs → i-0a0662309a2bbceca
[watch] 07:47:15Z state=running uptime=0.00h (i-0a0662309a2bbceca, s3=results/mdl/realizednull_q14_inputs)
[watch] STATUS appeared: exit=0 (elapsed 122s)
watch exit=0
```

**Artifacts, 2026-11-02T07:49:30Z.**
- `STATUS` reads `exit=0`.
- `out/` holds `corpus196.npy` (802,944 bytes) and its sidecar `corpus196.json` (614 bytes).
- `job.log` line 116:
  ```
  REALIZEDNULL_Q14_CORPUS_OK shape=[196, 512] file_sha256=ecc78704a327d15929c9ebbc68c931fb65648aa85d5c5fe097fa31080ce9ae63 first98_array_sha256=e7ab370437e84094776eeedca9c4e09a4ca446fd07038961eced31c947fd304f
  ```
  `grep` finds no `Traceback`, `Error` or `assert` line. The log also has one transformers notice, which is benign
  when the ids are only tokenized and windowed: `Token indices sequence length is longer than the specified maximum
  sequence length for this model (298939 > 131072)`.
- `out/corpus196.json`:
  - `tokenizer` `Qwen/Qwen2.5-14B@97e1e76335b7017d8f67c08a19d103c0504298c9`;
  - `dataset` `Salesforce/wikitext:wikitext-103-raw-v1:test@b08601e04326c79dfdd32d625aee71d232d685c3`;
  - `n_ids` 298,939;
  - `file_sha256` **`ecc78704a327d15929c9ebbc68c931fb65648aa85d5c5fe097fa31080ce9ae63`**;
  - `array_sha256` `36fa4bab2450a881894225b310e8f4fd127e1132a9e2604a916564bfa90b7537`;
  - `first98_array_sha256` `e7ab370437e84094776eeedca9c4e09a4ca446fd07038961eced31c947fd304f`;
  - `shape` [196, 512], `dtype` int64.

**Independent recompute, 2026-11-02T07:49:44Z.** I streamed `out/corpus196.npy` from S3 into
`np.load(BytesIO, allow_pickle=False)`. Nothing was stored.
- 802,944 bytes. File sha256 `ecc78704…ae63`, equal to the sidecar.
- Shape (196, 512), dtype int64, ids 6–150,328.
- Array sha256 `36fa4bab…7537`, equal to the sidecar.
- Windows 0–97 hash to `e7ab370437e84094776eeedca9c4e09a4ca446fd07038961eced31c947fd304f`. That is GB-3's baked
  corpus hash, which the handoff takes from `actstats_flags.json → corpus_sha256`.
- Control: windows 0–96 hash to `acc69b646c5bbdac…`, so the comparison can fail.
- `--profile mendeleev-box` streams the same file to sha256 `ecc78704…ae63`, so the box can read the corpus.

After R6a, `aws s3 ls --recursive --summarize` on the mirror reads 224 objects and 861,453,572 bytes. That is the
218 inputs plus `out/corpus196.npy`, `out/corpus196.json`, `STATUS`, `job.log`, `heartbeat.jsonl` and `dmon.log`.

**Cleanup, 2026-11-02T07:49:52Z.**
- `./infra/aws_pg/pg ack results/mdl/realizednull_q14_inputs` printed
  `[ack] results/mdl/realizednull_q14_inputs removed from active registry`.
- `./infra/aws_pg/pg ps` printed `no pg-lineage instances running  ->  $0 GPU spend`.
- `ec2 describe-instances` on `i-0a0662309a2bbceca` read `shutting-down`.

## Step 5 — plan, no rent

**Plan, 2026-11-02T07:47:20Z:**
```
python3 infra/vast/controller.py plan infra/vast/manifests/realizednull_q14.json
offer   58779459  1x RTX PRO 6000 Max-Q $1.613/hr  work=$5.75m  min_bid=$1.360  down=2659Mb/s  disk=$0.13/GB/mo  ram=124GB/6c  rel=0.983  m137973  Norway, NO
offer   58763445  1x RTX PRO 6000 WS    $1.619/hr  work=$5.72m  min_bid=$1.467  down=2078Mb/s  disk=$0.20/GB/mo  ram=123GB/32c  rel=0.999  m53014  Washington, US
offer   57266226  1x RTX PRO 6000 WS    $1.813/hr  work=$6.40m  min_bid=$1.620  down=1634Mb/s  disk=$0.13/GB/mo  ram=186GB/24c  rel=0.999  m49782  Minnesota, US
offer   55498888  1x RTX PRO 6000 WS    $2.007/hr  work=$7.08m  min_bid=$0.995  down=4796Mb/s  disk=$0.20/GB/mo  ram=125GB/48c  rel=0.997  m149294  New York, US
offer   57388317  1x RTX PRO 6000 S     $2.366/hr  work=$8.46m  min_bid=$0.780  down=6947Mb/s  disk=$0.20/GB/mo  ram=94GB/32c  rel=0.982  m154998  Czechia, CZ

5 offers (7 wedged hosts excluded)
```
**No RTX A6000 offer passes the base filter.** The plan does not print disk size, dlperf or bandwidth cost. So at
07:47:33Z I ran the controller's own query (`BASE_QUERY` + the manifest's `gpu_query` + `disk_space>=70`, `--storage
70 -o dph --raw`) read-only. It returned 7 offers before the wedged-host exclusion:

| offer | GPU | $/h | host RAM (GiB) | disk (GB) | reliability | inet_down (Mb/s) | dlperf | bandwidth $/GB down, up | machine | result |
|---|---|---|---|---|---|---|---|---|---|---|
| 24311378 | RTX 6000Ada | 0.686 | 93.2 | 546 | 0.9971 | 2054 | 113.1 | 2.6e-6, 3.9e-6 | m39576 AU | dropped: wedged host |
| 58779456 | RTX PRO 6000 Max-Q | 1.613 | 123.9 | 87 | 0.9830 | 2659 | 280.2 | 0, 0 | m137973 NO | in plan |
| 32252204 | RTX PRO 6000 Max-Q | 1.619 | 125.9 | 189 | 0.9953 | 909 | 281.2 | 2.6e-6, 3.9e-6 | m56669 ES | dropped: wedged host |
| 58763445 | RTX PRO 6000 WS | 1.619 | 123.5 | 2719 | 0.9991 | 2078 | 283.3 | 2.6e-6, 3.9e-6 | m53014 US | in plan |
| 57266226 | RTX PRO 6000 WS | 1.813 | 186.3 | 6153 | 0.9986 | 1634 | 283.1 | 0, 0 | m49782 US | in plan |
| 55498888 | RTX PRO 6000 WS | 2.007 | 125.3 | 2237 | 0.9972 | 4796 | 283.4 | 0, 0 | m149294 US | in plan |
| 57388317 | RTX PRO 6000 S | 2.366 | 94.4 | 1443 | 0.9819 | 6947 | 279.6 | 0, 0 | m154998 CZ | in plan |

- Host RAM is `cpu_ram/1024`, as the controller prints it.
- The wedged hosts come from the spend record `infra/vast/operations/probe_session_20261027/spend.json` (26 rows):
  m15489, m29527, m39576, m56669, m149162, m149412, m149491.
- The RTX PRO 6000 Max-Q on m137973 shows offer id 58779459 in the plan and 58779456 in the raw search 13 s later.
  Offer ids on one machine change between calls, so the id must be read from a plan run just before renting.

**Why no A6000, 2026-11-02T07:47:48Z.** I ran a read-only `vastai search offers "gpu_name=RTX_A6000 num_gpus=1
rentable=true" --storage 70 -o dph --raw`. It returned 4 offers, all `verification: verified`, and every one charges
for bandwidth:

| offer | $/h | host RAM (GiB) | disk (GB) | reliability | inet_down | dlperf | $/GB down, up | storage $/GB/mo | machine | base-filter terms failed |
|---|---|---|---|---|---|---|---|---|---|---|
| 54339153 | 0.453 | 62.9 | 487 | 0.9945 | 591 | 54.5 | 0.0065, 0.0065 | 0.267 | m67689 IN | inet_down_cost, inet_up_cost |
| 51222099 | 0.459 | 47.2 | 71 | 0.9932 | 752 | 54.5 | 0.0053, 0.0067 | 0.333 | m16127 RO | inet_down_cost, inet_up_cost, storage_cost |
| 51092042 | 0.539 | 47.2 | 250 | 0.9897 | 859 | 54.5 | 0.0053, 0.0067 | 0.333 | m11438 RO | inet_down_cost, inet_up_cost, storage_cost |
| 58467088 | 0.550 | 62.5 | 6460 | 0.9959 | 832 | 16.9 | 0.0039, 0.0039 | 0.173 | m141683 US | inet_down_cost, inet_up_cost |

The handoff's offer 21004760 (RTX A6000, $0.419/h, 63 GB), seen on 2026-11-01, is no longer listed.

**Balance, 2026-11-02T07:48:07Z.** `vastai show user --raw` → `credit` = **30.5577385224409** (about $30.56). The
`balance` field is 0, `balance_threshold` -0.01 and enabled. The table view shows `Balance 0`; the credit is held in
the `credit` field.

## Step 4 — preflight stamp

**Pre-launch, 2026-11-02T07:48:21Z.**
- `infra/vast/.preflight_pass` is git-ignored (`.gitignore:93`).
- HEAD `d0672e5873003e25c9ab103c179be846bcb3d6a2`, `HEAD:infra` `92db184969a66fa014135724d1f1dcc279ed47dc`.
- The only uncommitted path under `infra/` was the untracked N4 stamp `infra/pg/realizednull_provenance.json`
  (508 bytes, sha256 `fbefce655a0dc9eaa5231e5742d573cb123d12f4e799361970ed732bc603a1f6`).

**Launch, 2026-11-02T07:48:35Z.** As the handoff says, I moved the stamp to the scratchpad first.
`git status --porcelain -- infra` then printed nothing. I ran `WAIT=0 bash infra/vast/launch_preflight.sh`:
```
[preflight] i-0d6739c024bf61328 launched at d0672e587 (g6e.2xlarge, tier 3) — it self-terminates
```
At 07:48:43Z I moved the stamp back to `infra/pg/realizednull_provenance.json`. Its sha256 is unchanged
(`fbefce65…a1f6`). The script archives `git archive HEAD infra`, so the stamp's absence only mattered for the
script's dirty-tree check. I then ran the script's own wait loop (pull `<SHA>.pass`, or print the `_fail.log` tail;
30 s poll, 60 min cap) in the background.

**Result, 2026-11-02T07:55:09Z:** `PASS pulled at 2026-11-02T07:55:09Z: d0672e587`. About 6.5 min after launch.
- S3 `code/shackleton/preflight_logs/` holds `d0672e587.pass` (10 bytes), `d0672e587_pass.log` (6,385 bytes) and
  `d0672e587_progress.log`.
- Tier lines of `d0672e587_pass.log`:
  ```
  == preflight @ d0672e587 (tier <= 3, base pytorch/pytorch:2.11.0-cuda12.8-cudnn9-runtime) ==
  OK: 26/26 scenarios + invariants
  T1 PASS: layers<=40, manifests sane, no bare destroys
  DRYRUN-V1 PASS: hooks, sums, offline share math, energy conservation (qwen2+gemma)
  AMUNDSEN DRYRUN PASS
  T2b PASS: env contract
  -- T3 gpu (two sequential cells, one process) --
  PREFLIGHT PASS (T3) d0672e587
  ```
- `infra/vast/.preflight_pass` reads `d0672e587`.

**Rent gate, checked without renting, 2026-11-02T07:55:50Z.** I re-ran `controller.py: ship()`'s assertion as a
standalone snippet:
- stamp `d0672e587` → tree `92db1849…`; HEAD → tree `92db1849…`. Gate **PASSES**.
- Control: a stamp of `7b064f079` (`1aa1bb792^1`, before the session-2 code merge) → tree `c8640fad…`. Gate
  **BLOCKED**. So the gate can fail.
- `controller.py rent` itself was not run, because it creates an instance.

**A new working-tree change, found 2026-11-02T07:55:17Z.** `git status --porcelain -- infra` now also prints
` M infra/pg/realizednull_core.py`.
- 177 insertions, 49 deletions. The file's mtime is 2026-11-02T07:54:56Z. Its last commit is `09f02c4b5`.
- I did not write this. Another writer in this worktree did, during the preflight.
- The mtime is after the R6a package (07:47:01Z) and after the preflight's `git archive HEAD` (07:48:35Z), so
  neither launch carried the edit. `realizednull_q14_corpus.py` does not import `realizednull_core`.
- The stamp covers HEAD's committed `infra/` tree only.
  - N7 calls N1. If this edit is committed before the rental, `HEAD:infra` changes and `controller.py rent` prints
    `BLOCKED`. The preflight must then run again, and so must the five-file pytest gate.
  - Left uncommitted, it does not ship: `ship()` archives HEAD.
  - The next `launch_preflight.sh` will refuse while it is uncommitted (`launch_preflight.sh:21-22`).

**Instances, 2026-11-02T07:55:50Z.** `i-0d6739c024bf61328` (preflight) and `i-0a0662309a2bbceca` (R6a) both read
`shutting-down`.

## Step 5 — second snapshot, 2026-11-02T07:55:58Z

```
python3 infra/vast/controller.py plan infra/vast/manifests/realizednull_q14.json
offer   53428983  1x RTX PRO 6000 WS    $1.571/hr  work=$13.41m  min_bid=$1.077  down=822Mb/s  disk=$0.20/GB/mo  ram=126GB/20c  rel=0.995  m152588  Taiwan, TW
offer   58779454  1x RTX PRO 6000 Max-Q $1.613/hr  work=$5.76m  min_bid=$1.360  down=2659Mb/s  disk=$0.13/GB/mo  ram=124GB/6c  rel=0.983  m137973  Norway, NO
offer   58763445  1x RTX PRO 6000 WS    $1.619/hr  work=$5.72m  min_bid=$1.467  down=2078Mb/s  disk=$0.20/GB/mo  ram=123GB/32c  rel=0.999  m53014  Washington, US
offer   57266226  1x RTX PRO 6000 WS    $1.813/hr  work=$6.40m  min_bid=$1.620  down=1634Mb/s  disk=$0.13/GB/mo  ram=186GB/24c  rel=0.999  m49782  Minnesota, US
offer   55498888  1x RTX PRO 6000 WS    $2.007/hr  work=$7.08m  min_bid=$0.995  down=4796Mb/s  disk=$0.20/GB/mo  ram=125GB/48c  rel=0.997  m149294  New York, US
offer   57388317  1x RTX PRO 6000 S     $2.366/hr  work=$8.46m  min_bid=$0.780  down=6947Mb/s  disk=$0.20/GB/mo  ram=94GB/32c  rel=0.982  m154998  Czechia, CZ

6 offers (7 wedged hosts excluded)
```
Still no RTX A6000. At 07:56:00Z the read-only A6000 search returned 4 offers. All charge for bandwidth, so all are
outside the base filter:

| offer | $/h | host RAM (GiB) | $/GB down, up | storage $/GB/mo | machine | meets the cell's 56 GiB? |
|---|---|---|---|---|---|---|
| 51222101 | 0.459 | 47.2 | 0.00533, 0.00667 | 0.333 | m16127 | no |
| 58617054 | 0.519 | 94.3 | 0.02, 0.02 | 0.400 | m149573 | yes |
| 51092042 | 0.539 | 47.2 | 0.00533, 0.00667 | 0.333 | m11438 | no |
| 58467088 | 0.550 | 62.5 | 0.00391, 0.00391 | 0.173 | m141683 | yes (dlperf 16.9 at 07:47Z, against 54.5 for the other A6000s) |

## State at 2026-11-02T07:56Z, for the coordinator

- Done:
  - the mirror: 218 objects, 860,470,209 bytes; 100/100 sizes and ETags equal the source; 3 streamed sha256 match;
  - box read access, with its 403 control;
  - R6a: `exit=0`, corpus `file_sha256` `ecc78704a327d15929c9ebbc68c931fb65648aa85d5c5fe097fa31080ce9ae63`, windows
    0–97 equal to GB-3's;
  - the preflight stamp `d0672e587`, which covers HEAD's `infra/` tree;
  - the plan.
- Not done: the watchdog was not started, and nothing was rented (both out of this lane).
- Open for the coordinator:
  1. **No RTX A6000 offer passes the controller's base filter** in either snapshot (07:47Z, 07:56Z).
     - GB-3 ran on an RTX A6000 (`infra/vast/operations/gutenberg_gb3/ops_log.md:174,180`). G14-PRE compares this
       cell's NLL with GB-3's at rel 1e-3. The plan's RTX PRO 6000 offers ($1.571–2.366/h) are a different GPU,
       so they test G14-PRE's tolerance across hardware as well.
     - The A6000 offers that meet 56 GiB charge for bytes. The image is 27,589,755,013 bytes in ECR. At those
       rates the pull costs about $0.11 (m141683) or $0.55 (m149573). Neither figure was measured.
     - `controller.py rent` accepts any offer id and does not re-apply the filter. Renting outside the plan is a
       deviation from the README's offer-filter rule, so the decision is the coordinator's.
  2. **`infra/pg/realizednull_core.py` changed in the working tree after the stamp.** See step 4.
  3. The handoff's other open items stand unchanged: G-SCALE below its floor at 14B, no 14B G-GEN calibration,
     N5 not reading session 2, and no decision point between smoke and full.
