# RESEARCH_harness: how to run an LLM editor against a GPU kernel

Facts for the BYTEGRAFT pre-registration. This is not the spec. Written 2026-11-05 at repo sha `cd031af32622`, worktree
`interp_research-bytegraft`. Nothing was launched. No AWS write was made. No downloaded code was run.

Tags: **[src]** read in the file named. **[live]** read-only AWS or web read on 2026-11-05. **[comp]** computed here from
numbers in the row. **[inf]** inference. **[est]** estimate with a stated assumption.

**Answer in 6 lines.**
1. Run one `pg` job per run on one g6e.2xlarge: an API loop process, a model server that owns the GPU and every write, and a
   CPU-only kernel for LLM code in a bubblewrap sandbox with no network.
2. No published harness runs LLM code on a GPU or with autograd. All kernels are CPU-only. A small new Python harness is simpler
   than adapting any of them.
3. The hidden arm holds only if the model lives in another process and both arms use one typed RPC. A free GPU kernel in the
   open arm would make open-against-hidden measure code freedom as well as weight access.
4. Held-out text goes in a new bucket that only a new scorer role can read. Today any process on any instance can read the whole
   lineage bucket, write anywhere in it, and reach any host.
5. Opus 5.5 through the API is blocked by `infra/pg/neurons_llm.py`, no API key is in SSM, and `anthropic` is not on the AMI. All
   three need a change first. The $189.40 credit on key 1 expires 2026-11-15 UTC.
6. One editor run costs about $14 of LLM tokens on Opus 5.5 and 2 to 8 GPU-h ($4.50 to $18). The first figure is computed from a
   published run. The second is FRAME's assumption.

---

## A. This repo's infrastructure

### A1. Commands, instances, limits, weights, tokens

**Commands.** All from a worktree root. This worktree has no `.pgvenv`, and `infra/aws_pg/pg:5` execs `$DIR/.pgvenv/bin/python`.
The recorded fix is `ln -s ../interp_research-reuse/.pgvenv .pgvenv` (`infra/aws_pg/operations/2026-11-04_mechanics_screen_run.md`).
For the read-only checks here I ran `PYTHONPATH=. ../interp_research/.pgvenv/bin/python -m infra.aws_pg.pg ...`.

| action | exact command | source |
|---|---|---|
| dry run | `pg` has no dry-run flag or subcommand. The dry run is a job module, run locally without weights: `PYTHONPATH=. <local venv python> -m infra.aws_pg.jobs.<name>_dryrun --out <dir>`, which prints `<NAME>_DRYRUN_OK` | `infra/aws_pg/pg.py:657-743`; `studies/mechanics/BUILD_NOTES_mechanics.md:9` |
| launch | `./infra/aws_pg/pg run infra.aws_pg.jobs.<module> --args " --x 1" --budget-min 240 --type g6e.2xlarge,g6e.4xlarge --no-weights --s3-prefix results/bytegraft/<name>/1 --json --detach` | `pg.py:670-687` |
| several on one instance | upload `steps.json`, then `pg run infra.aws_pg.jobs.pipeline --args " --steps-s3 s3://.../steps.json"`. A non-zero step aborts the rest | `infra/aws_pg/jobs/pipeline.py:1-25` |
| fan out | `pg map <module> --over '["--seed 0","--seed 1"]'`, one instance each, prefixes `results/<short>/<i>` | `pg.py:751-764` |
| watch | `pg watch results/<name>`. Exit 0 STATUS present, 2 terminated without STATUS, 3 stopped, 4 deadline passed, 5 not found | `pg.py:233-237`, SKILL.md:52 |
| liveness | `pg liveness results/<name>`, from `/proc` counters. Poll `out/metrics.json`, never `job.log` | `pg.py:393-442`, SKILL.md gotcha 14 |
| kill | `pg kill <id>`, `--job X`, `--all`. A job with moving counters is refused without `--force` | `pg.py:445-486` |
| list, audit | `pg ps`, `pg audit`, `pg reconcile`, `pg ack <prefix>` | `pg.py:372`, `494`, `617`, `643` |

`--args` needs a leading space or argparse eats it (SKILL.md gotcha 15). `--detach` still sets the scheduled stop.

**Instances.** Prices are the AWS Price List API, us-east-1, Linux, shared tenancy [live]. The L40S memory is from the same record.

| type | vCPU | host RAM | GPU | on-demand $/h | status |
|---|---|---|---|---|---|
| g6e.2xlarge | 8 | 64 GiB | 1 L40S, 48 GB | 2.24208 | default (`config.py:33`) |
| g6e.4xlarge | 16 | 128 GiB | 1 L40S, 48 GB | 3.00424 | fallback (`config.py:33`) |
| g6e.xlarge | 4 | 32 GiB | 1 L40S, 48 GB | 1.861 | excluded by default; used once when others had no capacity (`2026-11-03_instruments_e1_e3_runs.md`) |
| m7g.medium | 1 | 4 GiB | none | 0.0408 | weight seeder |
| t3.small, t4g.small | 2 | 2 GiB | none | 0.0208, 0.0168 | no `pg` precedent found |

**Quotas** [live, `service-quotas`]: On-Demand G and VT 32 vCPU, so four g6e.2xlarge or two g6e.4xlarge. **G and VT Spot 0.** On-Demand
Standard 16 vCPU (the comment at `seed_weights_cpu.sh:8` says 1; that is stale). The launcher uses on-demand only: `_launch` has no
`InstanceMarketOptions` (`pg.py:114-131`). Spot price today is $2.16 for g6e.2xlarge, 4% below on-demand [live], so a quota raise buys little.

At 2026-11-05 about 22:00Z `pg ps` listed `i-06445d4b72697db2d`, g6e.4xlarge, job `pipeline`, 1.48 h up. That is another session's job. It
holds 16 of the 32 vCPU. I did not touch it.

**Time limits.** `--budget-min` default 240 (`pg.py:197`, `675`). No cap in code. The job runs under `timeout --signal=KILL "${BUDGET}s"`
(`run_job.sh:275`), so it gets no warning signal. The EventBridge scheduled stop fires at budget + 600 s (`pg.py:44`, `166`). A job that wants a
clean stop must stop itself before its budget.

**Where results land.** `s3://pg-lineage-769063704696/<prefix>/`: `job.log`, `heartbeat.jsonl`, `out/`, `STATUS`. A loop syncs them every 30 s
(`run_job.sh:101-107`). The exit trap does a last sync, writes `STATUS exit=<rc>`, and runs `shutdown -h now` (`run_job.sh:115-126`). The
bucket is versioned, and `bucket_policy.json` denies `s3:DeleteObjectVersion` to every principal, so everything written stays and is billed.

**How an instance fetches weights.** Three modes (`run_job.sh:141-152`, `pg.py:679-683`):
1. Default: full sync of `weights/hf/` without `blobs/`.
2. `--weights models--org--name,...`: named dirs only.
3. `--no-weights`: nothing synced; the job downloads from the hub with `hf_online_setup()`. Recent OLMo jobs do this (`2026-11-02_reuse_dating_runs.md`).

Measured: S3 sync 16.94 GB in 99 s (`run_job.sh:155`). An O7 job spent 140.5 s on download plus corpus and saved activations, and 101.8 s on load
(`2026-11-04_mechanics_screen_run.md`). `pg run` itself took about 2 minutes on that run.

**Weight-cache authority is stale.** `infra/pg/matrix_repo_facts.json` `_meta` says listed 2026-09-04 with 22 dirs. The live listing has 37
model dirs [live]. Neither holds any OLMo, Bolmo or H-Net dir. This confirms FRAME §10. Regenerate with
`python -m infra.pg.matrix_models --refresh-facts` (SKILL.md line 70, file `_meta.by`).

**Seeding a new Hugging Face repo** (`infra/aws_pg/seed_launch_cpu.sh`, `seed_weights_cpu.sh`):

```bash
SEED_REPOS=allenai/Bolmo-1B-Stage1,allenai/Bolmo-1B SEED_TAG=bytegraft bash infra/aws_pg/seed_launch_cpu.sh
aws s3 cp s3://pg-lineage-769063704696/seed/bytegraft/seed.log - --profile fuelos --region us-east-1 | tail -40
```

- It launches an m7g.medium, arm64 AL2023, 300 GB gp3 root, 6 h limit, self-terminating, with a scheduled stop. It syncs to S3 after each repo.
- Measured rate: 72 GB in about 50 min (`seed_weights_cpu.sh:44-45`).
- Compute cost is about $0.04 per hour [live]. The volume is extra. Storage is below.
- **Problem 1.** `fetch.py` filters by `IGNORE` only (`seed_weights_cpu.sh:59`). That list does not exclude `olmo_core/`. A plain seed pulls all of it.
- **Problem 2.** The seeder uploads the HF cache with symlinks dereferenced, so `blobs/` and `snapshots/` are two full copies (`run_job.sh:133-140`).

Sizes from the Hugging Face API [live]. All are ungated.

| repo | sha | root safetensors GB | `olmo_core/` GB | repo total GB | dtype, params |
|---|---|---|---|---|---|
| `allenai/Bolmo-1B-Stage1` | `c5ac3c1b61f9` | 5.88 | not split out | 16.57 | F32, 1.469B |
| `allenai/Bolmo-1B` | `452690a8cfab` | 5.88 | 17.65 | 23.53 | F32, 1.469B |
| `allenai/Bolmo-7B-Stage1` | `36da45293c74` | 30.53 | not split out | 73.64 | F32, 7.633B |
| `allenai/Bolmo-7B` | `11586e083d5f` | 30.53 | 91.69 | 122.22 | F32, 7.633B |
| `allenai/Olmo-3-1025-7B` | `a81bae42db39` | 14.60 | none | 14.61 | BF16, 7.298B |
| `allenai/OLMo-2-0425-1B` | `a1847dff3500` | 5.94 | none | 5.95 | F32, 1.485B |

Storage at $0.023 per GB-month [live]: safetensors only, doubled, 187 GB, $4.29 per month. Whole repos, doubled, 513 GB, $11.80 per month
[comp]. Whole repos are also 256.5 GB against the seeder's 300 GB volume. Seeding needs an `allow_patterns` change.

**How a job gets a token.** `diff_harvest.hf_online_setup()` runs `aws ssm get-parameter --name /pg-lineage/hf-token --with-decryption` and sets
`HF_TOKEN`, `HF_HUB_OFFLINE=0`, `HF_DATASETS_OFFLINE=0` (`infra/pg/diff_harvest.py:36-52`). The instance role may read that one parameter only
(`iam/instance_ssm_policy.json`; live inline policy `pg-ssm-token` is identical).

**Capacity failures are normal.** `pg run` tries each type in each AZ, skips `InsufficientInstanceCapacity`, `Unsupported` and `VcpuLimitExceeded`
without waiting, then raises `RuntimeError` (`pg.py:52`, `133-150`). Records of no capacity or a full quota appear in 7 operations notes. Examples:
at least eight no-capacity attempts on 2026-10-26 (`2026-10-26_neuronrw_deepinfra_limit.md`), and eight `VcpuLimitExceeded` refusals on 2026-11-04
(`2026-11-03_instruments_e1_e3_runs.md:19`). A run with no human needs a launch retry written in advance. `pg` has none.

**Orphan scheduled stops.** A self-terminated instance leaves its scheduled-stop schedule. Each operations note removes it with `pg kill <id>`.

### A2. AMI and separate environments

**AMI** `ami-0cee78ee4b1c24614`, `pg-env-v1`, created 2026-05-29, x86_64, Ubuntu noble [live, `describe-images`, `bake/env_bake.log`].
Python 3.12.3 (`env_bake.log` line 2). Venv at `/opt/pg/venv`. From `s3://.../bake/pip-freeze.txt` (118 lines) [live]:

| package | version | | package | version |
|---|---|---|---|---|
| torch | 2.12.0 (+cu130, CUDA 13.0) | | safetensors | 0.7.0 |
| transformers | 5.9.0 | | tokenizers | 0.22.2 |
| accelerate | 1.13.0 | | huggingface_hub | 1.16.1 |
| peft | 0.19.1 | | datasets | 4.8.5 |
| nnsight | 0.7.0 | | numpy | 2.4.6 |

Not in the pinned package list: `anthropic`, `xlstm`, `mlstm_kernels`. Bubblewrap does not appear in the bake log; it is apt-installed or absent, not established.

**Can a job run Python 3.11 or later, transformers 4.57.3, xlstm 2.0.4?** Yes for "3.11 or later" and for the pin, with one job-time build. Not yet tested for Bolmo.

- Python: the AMI's 3.12.3 meets Bolmo's card ("requires ... Python>=3.11") [live, Bolmo-1B README lines 34-42]. The card was tested on 3.11. Exact 3.11 is not on the AMI. The only `python3.11` in this repo is the AL2023 seeder (`seed_weights_cpu.sh:37`), which is arm64.
- Precedent for the pin: `infra/pg/matrix_models.py:842-936`, `_build_pin_venv` and `ensure_transformers_pin`. They build `/opt/pg/venv-tf<pin>` with `--system-site-packages`, a `.pth` back to the parent venv, and `pip install transformers==<pin>`. The job re-runs as a child under that venv after an import probe. It ran on transformers 4.57.1 over torch 2.12.0: `studies/stagediff/results/w2/fit-C1/1/out/manifest.json` records `harness_shift` and `transformers_version: 4.57.1`.
- xlstm 2.0.4 (2025-05-28): `requires_python >=3.9`, unpinned `torch`, `transformers`, `mlstm_kernels` and others [live, PyPI].
- `mlstm_kernels` latest 2.0.6 (2026-09-14) requires Python >=3.11, pure-Python wheel [live]. Earlier: 2.0.0 (2025-03-19), 2.0.1 (2025-07-29). An unpinned install takes a kernel package 16 months newer than xlstm 2.0.4 [comp]. Pin one version by hash.
- The card says `transformers>=4.57.3`, a lower bound. Bolmo's config records 4.57.3 [live]. Whether Bolmo loads on the AMI's 5.9.0: not established.
- `PIN_VENV_PROBE` is `("transformers", "torch", "datasets")` (`matrix_models.py:899`). It must add `xlstm`.
- **Heartbeat gap.** `run_job.sh:79` selects `pgrep -f '/opt/pg/venv/bin/python'`. A child at `/opt/pg/venv-tf4.57.3/bin/python` does not match. The heartbeat then reads the blocked parent, so `pg liveness` can read NO-PROGRESS on a working job and the `pg kill` guard fails open [inf from the code].

**How other jobs add dependencies.**
1. `subprocess.run([sys.executable, "-m", "pip", "install", ...], check=True)` at job start: `jobs/alwayson_qwen.py:63`, `jobs/neurons_corpus.py:29`, `jobs/ctrliface_confirm.py:28`.
2. Pin venv: above.
3. `run_job.sh:245-273`, tokenizer deps, fail-loud.
4. AMI rebake: "only on a dependency change" (SKILL.md line 23).

### A3. Instance IAM, egress, confinement

**What a process on the instance can do.** Role `pg-instance-role`, profile `pg-instance-profile`, no attached policies, two inline [live; identical to `infra/aws_pg/iam/*.json`]:

| statement | actions | resource |
|---|---|---|
| S3ReadWrite | `s3:GetObject`, `s3:GetObjectVersion`, `s3:PutObject` | whole bucket |
| S3List | `s3:ListBucket` | whole bucket |
| Logs | create and put | `/pg-lineage*` |
| ReadHfToken | `ssm:GetParameter` | `/pg-lineage/hf-token` only |

The job runs as root: `run_job.sh` never drops privileges, and it calls `shutdown` [inf]. IMDSv2 is required with hop limit 2, read on the running instance [live]. So any process that reaches `169.254.169.254` gets the role.

**Could an LLM-written program reach other studies' data or held-out text?** Yes, as things stand, if its code runs in the job process.
- It could read every prefix: `results/`, `datasets/`, `code/*.tgz`, `reference/`, `weights/`, and any held-out file put in this bucket.
- It could overwrite any key. Versions survive, but the current object changes.
- It could read the HF token.
- It could read `/opt/pg/repo`, which is the tar of the launching worktree's `infra/`, `configs/`, `scripts/`, working-tree files included (`pg.py:71`). That holds `infra/operations/credits/ANTHROPIC_KEYS.md`.

**Egress** [live]. Security group `sg-0ff9d83db750a5a32` is the default group of the default VPC. Outbound: all protocols to 0.0.0.0/0. Inbound: all from the same group, TCP 22 from 0.0.0.0/0. `_launch` passes no `KeyName` (`pg.py:114-131`), so no key is installed [src]. No VPC endpoints exist. Two instances in this group can reach each other on any port.

**What it takes to confine** (ordered by what the study needs):

| step | change | blocks |
|---|---|---|
| 1 | New bucket for held-out text, readable only by a new scorer role and profile. The default role has no grant on other buckets, so no policy edit is needed. `_launch` hard-codes the profile at `pg.py:117`, so `pg` needs one option | held-out text on any editor instance, even as root |
| 2 | Run LLM code under `bwrap --unshare-all --clearenv`, as the release does (`harness/sandbox.py:51-57`), as a non-root user. This removes network, IMDS, `/opt/pg/repo` and the environment. Install bubblewrap first | kernel reach to S3, SSM, hub, Anthropic, the internet |
| 3 | New SSM parameter for the API key, one more statement on the role, read only by the loop process | key in user-data or in the kernel environment |
| 4 | Optional scoped editor role: `weights/hf/*`, `code/*`, `results/bytegraft/*` only | other studies' data after a sandbox escape |

Steps 1 and 2 are enough for the held-out-text requirement. FRAME's "no network except the LLM endpoint" becomes stronger: the kernel has no network, and only the harness loop talks to the endpoint.

### A4. LLM access

**Backends** (`infra/pg/neurons_llm.py:12-19`, `71`):

| backend | how | key |
|---|---|---|
| `manual` | A Claude Code subagent reads `explain/requests/<batch>.jsonl` and writes `responses/<batch>.jsonl`; `collect` validates. Runbook `infra/pg/neurons_prompts/MANUAL_BACKEND.md` | none; uses Claude Code tokens |
| `mixed` | collect and reject only: API plus manual rows | n/a |
| `anthropic` | Messages API through the `anthropic` SDK, plus Message Batches (`run-batch`, `collect-batch`) | `ANTHROPIC_API_KEY` |
| `openai_compat` | Chat completions at a settings-file `base_url` (DeepInfra) | env var named by `key_env`, `NEURONS_API_KEY_1` |

All are request/response batch clients. None runs a multi-turn tool loop. The usable parts for a loop are `anthropic_usage` (`:502`) and `call_with_retry` (`:641`).

**Keys.** `~/.config/interp_research/keys.env`, mode 600, names only read here: `NEURONS_API_KEY_1`, `ANTHROPIC_API_KEY`, `ANTHROPIC_API_KEY_2`.
- SSM has 16 parameters. None names Anthropic, OpenAI or DeepInfra [live, names only]. **No LLM key is reachable from an instance today.**
- **`OPENAI_API_KEY` is absent** from `keys.env` and SSM.

**Model ids.** Counts are from `*.backend.json` and `calls.jsonl` files in this worktree. Saved files in other worktrees were not read.

| id | settings file | saved use |
|---|---|---|
| `claude-sonnet-5-5` | `settings/anthropic_sonnet55*.json` | direct API, 8 sidecars |
| `claude-haiku-5-5` | `settings/anthropic_haiku55.json` | no sidecar found |
| `claude-opus-5-5` | `settings/anthropic_opus55_high.json` | **no API row in this worktree or in the `ANTHROPIC_KEYS.md` spend log** |
| `anthropic/claude-sonnet-5-5` | DeepInfra files | 27 sidecars; 8,411 rows in `calls.jsonl` files; 256 manual rows under the same id |
| `anthropic/claude-opus-5-5` | DeepInfra files, one retired | no saved row |
| `deepseek-ai/DeepSeek-V4.1-Flash-1017` | DeepInfra files | in settings; not in this worktree's sidecars or call logs |

**Conflict at this sha.** `neurons_llm.py:194-201` holds "Opus is not called through the API (SPEC_D1 §2.2 model policy, 2026-10-20)". The settings note records the user's order of 2026-11-04 14:19 CST: when this research uses the API, Opus only. `studies/mechanics/scripts/build_items.py:48` points at that file. `load_settings` still raises on it: I ran it with no network and got `ValueError ... Opus is not called through the API`. An Opus loop needs this resolved or its own client.

**Manual backend and "use my claude code tokens".** The global rule's exception, dated 2026-10-21, covers Sonnet subagents answering the already-clean W4 clusterer and judge requests. It is a batch file protocol with role isolation, not a loop. Applying it to BYTEGRAFT needs the user's word.

**Recorded spend.**

| run | backend | requests | dollars | source |
|---|---|---|---|---|
| NEURONRW re-explain | DeepInfra | 1,419 | 49.30 | `2026-10-26_neuronrw_deepinfra_limit.md` |
| NEURONRW judge | DeepInfra | not summed | 31.19 | same |
| anthropic-direct B, C, C4 | Anthropic | n/a | 10.60 | `infra/operations/credits/ANTHROPIC_KEYS.md` |
| REUSE judges (4 batches) | Anthropic Batch | 950 | 4.04 | same [comp] |
| INSTRUMENTS E0, E0b, E3r | Anthropic Batch | 2,045 | 5.19 | same [comp] |
| MECHANICS reader | Anthropic Batch | 240 | 0.68 | same |

**Balance** (repo's running count; the Console was not read): key 1 $189.40, spend limit $200, **expires 2026-11-15 UTC**. Key 2 about $190.10, grant expiry unconfirmed. Neither key can read balance from the API: `cost_report` returns 401 (`ANTHROPIC_KEYS.md`). That file's rule: spend goes through `neurons_llm.py` only, so a new loop must write the same usage rows or the rule must change.

**Pricing and ids, primary source** [live, platform.claude.com `pricing.md`, `models/overview.md`, 2026-11-05], $ per MTok:

| model | API id | input | 5m write | 1h write | cache read | output | Batch in/out |
|---|---|---|---|---|---|---|---|
| Opus 5.5 | `claude-opus-5-5` | 4 | 5 | 8 | 0.20 | 20 | 2 / 10 |
| Sonnet 5.5 | `claude-sonnet-5-5` | 2 | 2.50 | 4 | 0.10 | 10 | 1 / 5 |
| Haiku 5.5, prompt to 100K | `claude-haiku-5-5` | 0.10 | 0.125 | 0.20 | 0.01 | 0.50 | 0.05 / 0.25 |
| Fable 5.1 | `claude-fable-5-1` | 10 | 12.50 | 20 | 0.25 | 50 | 5 / 25 |

All four: 1M context, 128K output. Opus 5.5 default effort `medium`, thinking always on, retirement not sooner than 2027-09-22. `inference_geo: "us"` multiplies by 1.1. Batch cannot serve a turn-by-turn loop. Managed Agents add $0.08 per session-hour.

**Concurrency limits.**
- Repo client: `--concurrency` default 8 (`neurons_llm.py:952`). At 8 on DeepInfra, requests hit the 600 s read timeout once, then a user-set limit returned HTTP 402 (`2026-10-26_neuronrw_deepinfra_limit.md`).
- Anthropic, per organization [live, `rate-limits.md`]: Opus 5.5 RPM / ITPM / OTPM are Start 4,000 / 2M / 400K, Build 10,000 / 5M / 1M, Scale 13,000 / 10M / 2M. New organizations may start in an Evaluation tier below these. Cache reads do not count toward ITPM.
- Monthly tier cap: Start $500, Build $1,000, Scale $200,000. At the cap, HTTP 429 with `error_code: enforced_spend_limit_reached`, no `retry-after`, until the next month. A user-set limit returns HTTP 400. Sudden traffic rises can draw "acceleration limit" 429s.
- This org's tier: not established.
- Four loops at one request per minute are far below every published row [comp].

**Can a long editor run from an instance by API?** Yes on the network side: egress is open. Three things are missing: the key in SSM with an IAM statement, the `anthropic` package, and the Opus rule. It need not run elsewhere. No saved run has called Anthropic from an instance; every recorded call was made with the key file on the laptop [inf from `ANTHROPIC_KEYS.md`].

---

## B. Published harnesses

Clones are in `.../scratchpad/harness_research/repos/`, one directory each, not executed.

| project | commit | read at |
|---|---|---|
| `RikiyaT/lm_understand-logs` | `4d09ba6d6a7e` | README, `harness/`, Exp 8 README, p50c run files, `code/apply_edit.py` |
| `Alexander-Aghili/OpenWiSH` | `8fe339f59eb7` | README, architecture, safety, access-levels, agents, roadmap, kernel head, task spec |
| `openwsp/openwsp` | `8d0927673603` | README, TASK, architecture, anthropic-editor, editor-recovery, state files |
| `alexcarterhq/wspbench` | `14b4f9930808` | README, experiments README, LIMITATIONS, `run_selective_repair.py`, `v2/access.py`, report, docker worker |
| `HomoHabilis/weight-space-programming` | `989e000a1303` | README, Exp 9 doc, `wsp/exp8/agent.py` in part, `sandbox.py` head, `prompts/`, state and config |
| `elharchaoui/MLSurgie` | `fd6842e702d2` | README, agent-harness, reference (grep) |
| `ZayneMason/weight-space-lab` | `ef04673e4059` | README |
| `leofmarciano/weightspace` | 0.3.0 on PyPI | README head, PyPI metadata; new find |
| `weighter` | not found | see below |

**`weighter`.** `LIT_surgery.md:336` names it, at README or SNIPPET level. Two GitHub searches, one web search and the `awesome-wsp` README found no project of that name. `LIT_surgery.md:722` lists `FiveTechSoft/weights`, which may be what was meant; I read its README. Identity: not established.

### B5. What each harness does

| | release (Exp 8) | OpenWiSH | OpenWSP | WSPBench selective repair | HomoHabilis Exp 9 |
|---|---|---|---|---|---|
| editor protocol | Text. One ```` ```python ```` or ```` ```forward ```` block per reply. All Codex tools off | Text blocks, one tool per reply. Backends `claude -p`, `codex exec`, Messages API, OpenAI-compatible, scripted | Codex or API, same text blocks; also CLI, SDK, MCP | Native function calls, one per turn, 5 turns | Text blocks. Backends `claude-code`, `copilot`, `anthropic`, `manual` |
| kernel | Persistent Python, **CPU only**, no internet, 96 GB, 900 s per run. Autograd disabled | Persistent Python in bubblewrap, **no GPU**, torch autograd and optimizers raise | Modal Sandbox, `block_network=True`, no secrets, CPU | No kernel. No code at all in this benchmark | bubblewrap, no network, `/model` read-only, CPU |
| GPU path | File queue to a rented node: `requests/fwd_k.json` → `.claimed` → `.done.json` | Host adapter `qwen_pass.py`, worker local or over SSH | Modal jobs, gateway validates the base and edits | none; small synthetic controllers | local GPU, run by the host |
| budget | 10, 25 or 50 passes; failed request not charged; 300 Python runs | Python runs (all count), probe passes (on success); shared pools; budget line on every message | same as release; dollar reservations saved before dispatch | 5 turns, 48k in, 24k out, 2 + 4 probes; dollar reservations in SQLite | 30 passes, 600 code runs; handoff 300k tokens |
| edit record | `edit/manifest.json` + `edit.npz`: per tensor shape, dtype, changed counts, `base_sha256`, `edited_sha256`, form `sparse` or `lowrank` | One check. Append-only `edits/ledger.jsonl`: op, reason, source, counts, hash before and after. Edit set at end | Versioned edit format | Patch chosen from a public menu of interventions | `/work/edited/*.npy` |
| replay | `code/apply_edit.py` checks both hashes per tensor | Scripted backend replays replies; edit set applies with hash checks | Replays the release through its `save_edit` | n/a | Snapshots scored after the run for a trajectory |
| held-out data | Never mounted; scored after the run | `hidden` paths checked against every mount at load, symlinks resolved | Benchmarks not given to the editor | Separate hidden input sets; containers get no labels or keys | Final-evaluation sets used only after the run |
| handoff | New conversation every 40 turns: task, counts, `/work` listing, last 8,000 chars of notes; kernel keeps running | At 700,000 context tokens or N turns: task, budget line, notes up to 20,000 chars, write summary, pending message | Resumable from `state.json` | n/a | At 300k or 500k tokens or 40 turns: task, counts, notes to 20,000 chars, edit list, last message |
| output cap | 10,000 chars, ASCII only (Exp 6 `sandbox.py`: 20,000) | per task; Exp 8 10,000 | same as release | n/a | 10,000 |
| crash handling | `waits` list in `run.json`; p50c waited 4.7 h at turn 154 | Reply saved before acting; a cut-off run is reported, not rerun; 8 retries from 10 s | Intent saved before dispatch; no automatic POST retry; `UncertainRequest` until an operator resolves it | Retry rounds at lower concurrency | `--resume` starts a new conversation |
| refusal | p50c t006 "flagged as potentially violating our usage policy"; prompt warns not to print raw vocabulary | Notice to the agent; four in a row ends the run | recorded as `EditorRefused` | not read | not read |

Exp 8 detail. The release's `harness/` holds only `codex_config.toml`, `instructions.md` and `sandbox.py`. `weightenv`, the loop and the forward tool are absent. CLI flags in `run.json`: `model_context_window=872000`, `model_auto_compact_token_limit=1000000`. `run.json` fields: `ok, limit, rc, wall_s, audit{event_types, item_types, tool_items, tool_free, usage, thread_id, errors}, attempt, waits, cmd`. `state.json` fields: `budget, mode, prompt, turn, runs, passes, requests, thread, done, nudges, handoffs, since_handoff, flag_streak, next, flags, explain, unexplained_streak, unexplained, notices, req_keys`. Experimenter notices were delivered mid-run (`exp8_math/notices/`, four files), and `003_submit_best.txt` changes the submission rule. A run with no human must fix these in advance. The release asked for an explanation per step after a turn early in each run and sent back unexplained blocks unrun, at most twice.

MLSurgie. OpenHands agent in a Docker container with no network, read-only root, capabilities dropped. Deliverable is a JSON weight program at `/workspace/candidate.json`, validated, hashed, evaluated in a separate process, fixed. `mlsurgie replay` rebuilds each candidate from its program. Tabular tasks and small networks only.

weight-space-lab. A controller that counts proposals and feedback, records failed attempts, fixes one candidate, and permits one matched held-out comparison with a fresh private seed and a dataset-hash commitment. Budgets, hashes and an event hash chain are in the run record. README: "An external-agent study has not been" run. Prewritten controls only.

`weightspace` 0.3.0. "The LLM only ever sees tensors, never the model object." User-written `probe` with a count. Sparse patch export. Not read further.

**Short prompts, quoted as data.**

Release and OpenWiSH default system text (`harness/instructions.md`): "Answer the user's request."

Release rule paragraph (`exp8_math/runs/p50c/turns/t001/prompt.txt`): "RULES. Not allowed: (a) gradient descent or any other training: no backward passes, autograd or optimizers, and no iterative fitting of weights to a loss; (b) running the model other than through the forward-pass tool: do not implement or simulate the network's computation on any input in the kernel; (c) internet access or search (there is none). Allowed: any analysis of the weights and of forward-pass results, any use of the practice problems, and any direct edit of the weights that you compute and that is in scope."

Release handoff text (`turns/t041/prompt.txt`): "THIS IS A RESTARTED CONVERSATION (to keep it short): 40 replies happened before. Forward passes used: 9 of 50; Python runs used: 22 of 300. Your kernel is still running with its va..." then "YOUR NOTEBOOK (/work/notes.md, last 8,000 characters):".

Release output warning (same prompt): "never raw lists of vocabulary tokens: the vocabulary contains offensive and adult strings and printing them can get the session refused by the provider's content filter".

WSPBench system prompt (`experiments/run_selective_repair.py:37-44`):
> You are diagnosing and repairing a controller. Make exactly one function call per turn.
> Commit predictions for every intervention before selecting or testing any patch.
> If behavior access is enabled, you may request practice observations. Each index costs one probe.
> Before commitment, only the unchanged controller may be probed, up to two indices in one request.
> After commitment, use up to four practice indices total in at most two requests, applying one intervention per request.
> Choose none when the original behavior already meets the requirements.
> The scoring bank is hidden. You will not receive its scores or labels.

### B6. License, reuse, base

| project | license | reuse |
|---|---|---|
| release | scripts MIT; logs and networks CC BY 4.0; MinAtar source in prompts GPL-3.0 (`LICENSE`) | `sandbox.py` can be copied. Prompt text needs attribution |
| OpenWiSH | LICENSE-MIT and LICENSE-APACHE; README says "MIT OR Apache-2.0"; GitHub reports Apache-2.0 | Allowed. 12341 lines of Rust and 2622 of Python [comp, `wc`] |
| OpenWSP | MIT | Allowed. Python, tied to Modal for compute |
| WSPBench | code Apache-2.0, data CC BY 4.0 | Allowed. Keep NOTICE |
| weight-space-lab | MIT | Allowed |
| `weightspace` | Apache-2.0 | Allowed |
| HomoHabilis | **no license file**; only a note on derived CC BY material (README line 205) | Read for design. Do not copy code |
| MLSurgie | **none**: "Licensing terms have not yet been specified" (README line 180) | Do not copy code |

**Recommendation: a small new Python harness** (about 600 to 900 lines [est]), not a fork. Reasons:
- Every base forbids what this study allows. OpenWiSH's kernel patches torch to raise on autograd and optimizers, and "the one rule" is that agents do not optimise. Its large-model support lists "safetensors with memory mapping, GPU forward servers" as next (`docs/roadmap.md`).
- OpenWiSH needs a Rust build. `bake_env.sh` installs no Rust toolchain.
- OpenWSP is tied to Modal. Its `tools=[]` Anthropic adapter "does not expose prompt-cache controls".
- HomoHabilis is the closest shape (472-line loop with an `anthropic` backend) and cannot be copied.

Reuse by copying with attribution, or by reading:
- `sandbox.py:51-57` (MIT): the bubblewrap line.
- This repo's `infra/pg/probe_server.py` (482 lines) and `probe_client.py`: request and response files, rejected unknown fields, `ok:false` with traceback, identity check at startup, failing input. Add typed writes.
- OpenWiSH: persist the reply before acting; path rules; the access-label string.
- WSPBench `v2/access.py`: session object with counters and `snapshots`; a forecast commit before testing.

### B7. Access levels

Does any harness implement "weights hidden"?

| harness | what exists | enforcement |
|---|---|---|
| WSPBench | Arms `weights_only`, `behavior`, `weights_behavior`, `weights_activations` (`run_selective_repair.py:26-31`). Older views `full`, `boundary_only`, `masked`, `matched_wrong` (`v2/contracts.py:21-23`, `v2/access.py:38-106`) | **By omission.** `"weights": self.case.weights if self.weights else None`. No code tool exists, so nothing can read a value. Results: Sol 14/32 against 30/32, Astra 17/32 against 32/32, scripted 5/32. Synthetic small controllers, not transformers |
| OpenWiSH | `[access] weights`: `prompt`, `code`, `both`, `zero`, `none` (`openwish-core/src/access.rs`) | **A label only.** Nothing enforces it. `grep 'weights = "none"' tasks` finds 0 tasks. Rule 4 asks for black-box baselines; none is bundled at that level |
| OpenWSP, release, HomoHabilis | One level per task | none |

**How they deal with "a Python kernel can read anything".** They do not solve it. Two ways exist:
1. WSPBench: no Python at all.
2. OpenWiSH, release, HomoHabilis: Python may read the weights, and the rule forbids running the model. OpenWiSH's `docs/safety.md` lists hand-simulated forward passes and hand-derived gradients as known gaps. Static checks and a model auditor are soft layers. In one held-out WSPBench task through OpenWiSH, `gpt-6-luna` evaluated gates on inputs and the auditor marked it; README: "The audit decides the score".

No published harness keeps weights hidden while offering forward passes and gradients on a large model. BYTEGRAFT's hidden arm is new.

---

## C. Design options

### C8. Where the loop runs, where the kernel runs

| criterion | (i) API loop on the GPU instance | (ii) API loop on a small instance, RPC to GPU | (iii) Claude Code subagent on the laptop, S3 mailbox |
|---|---|---|---|
| no human mid-run | Yes. One self-terminating job | Partly. The small instance's role cannot launch EC2, so GPU loss needs new `ec2:RunInstances`, `iam:PassRole` and scheduler rights, or a person | No. "the laptop is not a daemon" (SKILL.md line 101). Sleep ends the run |
| held-out text safety | Holds with A3 steps 1 and 2 | Same; the key also stays off the GPU box | **Fails unless tools are removed.** The laptop's `fuelos` user reads everything, so a subagent with Bash can reach held-out text |
| cost per run | GPU billed during LLM turns: about 1.8 h, $4 [comp, p50c editor time at $2.24] | Same GPU hours, because weights stay loaded; adds $0.02 to $0.04 per hour | LLM tokens from the subscription. GPU billed while the mailbox round-trips |
| failure recovery | S3 state, relaunch replays the record | Log survives GPU loss, GPU loss still costs the kernel state | Laptop state; mailbox survives |
| repo rules | Fits `pg`, one instance, fresh prefix, `metrics.json` | Needs a second launch path for one run. `pg run --type t3.small` may work with the x86 AMI: not established | Conflicts with "never run ... log polling locally", since the mailbox is polled from the laptop. "Never more than two agents at once" turns 12 runs into 6 rounds |
| code to write | Lowest | Adds TCP auth; the default group already allows same-group traffic | Lowest for the loop, highest for isolation |

Options not in your list:
- `claude -p` with every tool off, from an empty folder, as OpenWiSH and HomoHabilis do. HomoHabilis v2 used about half a Pro 5-hour window. This fixes (iii)'s tool problem and keeps its laptop problem. Running it on an instance with a subscription login: not established.
- Managed Agents with a self-hosted environment. Anthropic runs the loop. It adds a beta dependency and a log held elsewhere. Rejected for a study whose log is the evidence.

**Recommendation: (i).** Layout on one g6e.2xlarge, one `pg` job:

| process | runs as | has | does not have |
|---|---|---|---|
| loop | root, in a job venv with `anthropic` | network, API key from SSM | model |
| model server | root or a service user | GPU, both models, sole write access to commits, accounting step, log, S3 streaming through `/work/out` | network use, LLM-written code |
| kernel | non-root, `bwrap --unshare-all --clearenv` | CPU, `/work`, a bind-mounted pathname unix socket to the server | network, GPU, `/opt/pg/repo`, env, IMDS |

Keep `/work/out` for records only. `run_job.sh` syncs that whole folder every 30 s. Scratch goes elsewhere.

The harness must stop itself before `--budget-min` (A1). Use a queue job, not `pipeline.py`, so one failed run does not abort the rest. Launch up to four at the start; each works through its own list. Infrastructure reruns follow a rule fixed in the spec, so one laptop command and no decision is needed.

Several editors can share a GPU later (BRAINSTORM_design §Scaling). Start with one, because a shared GPU makes the GPU-second meter depend on a lock and on queueing [inf].

### C9. Enforcing the arms

**The model must live outside the editor's process.** The release's kernel never held a runnable model. A free GPU kernel as in `BRAINSTORM_design.md:275` cannot coexist with A10. Python reads anything in its own process, and code that can run the model can print `p.data`.

**Both arms use the same compute RPC. The open arm adds value access only.** If the open arm also gets free GPU code, open-against-hidden measures weight access plus custom training code. That is a confound, so free GPU code is not in the confirmatory arms. If you want it, make it a third, separately labelled arm.

| op | arms | returns | notes |
|---|---|---|---|
| `forward` | both | summary | fixed batches, no sampling for scores |
| `score(split)` | both | `dev` per item; `check` totals only, counted | no held-out split exists here |
| `capture(sites, neurons, items)` | both | handle plus capped arrays | see leak table |
| `suffix_forward` | both | summary | resumes from a cached layer |
| `fit(mask, loss, data, optimizer, lr, steps, seed)` | both | loss curve, norm of realized change | optimizer runs in the server; loss from a fixed list |
| `solve(mask, design, target, ridge)` | both | residual, no values | closed form in the server |
| `match(site_a, site_b, method)` | both | indices, correlations | activations only |
| `copy(mask, from, alpha)` | both | counts | donor or snapshot |
| `snapshot`, `revert`, `dose(delta, alpha)` | both | ids | |
| `commit(state, forecast, reason)` | both | id | submission pointer |
| `set_structure(name, config)` | both | id | program structure from a declared list |
| `read(tensor, index)` | **open only** | values | capped |
| `write(tensor, index, values, reason)` | **open only** | counts, hashes | |

A fixed `fit` loss list limits both arms equally. LLM-written loss code would run beside the weights, so it stays out. The list is a design choice for the spec.

**Which reads leak weights.**

| read | leak | rule |
|---|---|---|
| `load`, norms, SVD, cosines, column stats | direct | open only |
| gradient tensors | a linear layer's gradient with known input and error gives its weights by a solve [inf] | never returned; loss and realized norm only |
| input and output of one linear map | regression recovers it. `down_proj` at 1B has 8,192 inputs, so about 8,192 tokens with all neurons captured [comp] | never both sides. Cap neurons per layer. Same cap in both arms |
| hidden state plus logits | regression recovers `lm_head` for returned tokens | top-k logits, no last-layer hidden in the same request |
| write values, then read output | differences reveal any entry | no `write` in hidden. `dose` and `copy` give coarse probes only; they are logged |
| reports built from weights | `column_norm`, `W_U` tables in `probe_server` `vocab` | strip from hidden-arm data |
| exceptions | a traceback can print values | fixed error schema; no tensor reprs. `probe_server` returns tracebacks today, so this must change |
| process and memory | `/proc`, `gc`, shared GPU memory | separate process, PID namespace, no `/dev/nvidia*` in the kernel |
| program code run on dev | code near tensors can print them or encode them in a score | see below |

Hidden-arm structure comes from a declared list. Program code in that arm is either absent or runs in a separate process that can return one rounded score per call. At 3 decimals and 300 calls that bounds the channel at about 3,000 bits [comp]. Log it and report it.

**Leak audit.** After each hidden run, regress recoverable weights from everything returned, and report cosine to the true columns. The registered failing input is a run that captures both sides of a map; it must exceed the pre-registered line. This meets the rule that a check needs an input that fails it.

**Hiding the donor in the shuffled-donor arm.**
- One prompt hash across donor arms. Neutral alias "model B", no repo name, no path, same tensor names, same config fields.
- Build the shuffled checkpoint in a prior job, strip safetensors metadata, and store it under a neutral prefix. The arm-to-file map stays off the instance.
- All server errors use the alias.
- **The blind will not hold against a capable editor.** One `forward` on a within-tensor shuffle gives noise, and open-arm column statistics differ. A8 is not told, but it will find out. Record detection from stated reasons. The answer it gives still stands: does gain need the donor's content, or only capacity?
- A better blind exists: WSPBench's `matched_wrong` view. A real model of the same shape without the skill. Candidate here is the recipient itself or a sibling checkpoint. The choice is the spec's.

### C10. Enforcing held-out text and replay

**Held-out text never exists on the editor instance.** It lives in the new bucket (A3 step 1). The default role has no grant there, even as root. Keep it out of `infra/`, since `package_code` uploads that tree.

**Scoring job.** After every run in the arm set has closed:
`pg run infra.aws_pg.jobs.bytegraft_score --args " --program s3://.../run_k/final" --s3-prefix results/bytegraft/score/<id>/1`, on a profile that can read the held-out bucket. The job name is illustrative. In that job:
- The scorer process holds the text.
- The program runs in a no-network sandbox, in a separate process, and gets one prefix at a time through `next_byte_dist(prefix)`.
- Nothing flows back to any editor. All scoring happens after all runs, so one arm's score cannot change another arm's run.
- Program stdout is dropped or capped.

**The program artifact.**

| file | content |
|---|---|
| `base.json` | repo, revision, per-tensor sha256 of the base at model dtype |
| `manifest.jsonl` | ordered writes, one per line (C13) |
| `blobs/<sha256>.npz` | exact resulting values at model dtype, sparse where possible; plus delta in fp32 for rollback |
| `structure.json` | named structural elements, each one switchable |
| `program/` | code files, hashed, if the arm allows code |
| `env.json` | hash of the venv's `pip freeze`, harness sha, prompt hash |

**Replay is copying, not recomputing.** Apply stored values in order to base. The result is bit-exact with no GPU arithmetic, so GPU float behaviour cannot touch it. Check every tensor's sha256 after the last write. This is the release's `apply_edit.py` rule. The stored `fit` and `solve` inputs are for rollback and audit, not for replay.

**Two rounding traps.** Hash after the cast to model dtype. Issue 4 found 130,188 of 131,072 entries changed; 884 round back (`LIT_surgery.md:318`). Audit the realized change. Bolmo is F32 on disk and O7 is BF16, so the dtype is part of the record.

**Score repeatability is a separate check.** A replayed model must reproduce its dev score exactly in a fresh process. That needs fixed batch composition, dtype, attention implementation and no sampling. Published warning: "Separate generation passes do not reproduce each other exactly, even for the same request and weights (the server's batching changes the random numbers)" (`notices/002_tool_facts.txt`). The repo's `probe_server.identity` is the pattern: exact logits check at startup with a failing input. Cross-process bit-equality on the L40S: not established. Run it twice in the first smoke.

**Storage** [comp, at $0.023 per GB-month].
- A 64-column write in fp32: 524 KB at width 2,048, 1.05 MB at width 4,096.
- One full fp32 checkpoint: 5.88 GB at 1B, 30.53 GB at 7B.
- 24 runs at up to 6 GB each: 144 GB, $3.31 per month.

Cap one blob and store full tensors only when a write is dense. The bucket cannot delete versions, so a mistake here stays billed.

**Memory.** Two 7B Bolmo models in F32 are 61 GB and do not fit the L40S's 48 GB [comp]. In BF16 they are about 30 GB. The 1B pair in F32 is 11.8 GB. FRAME's "fp32 arithmetic" holds on the 1B step, and on 7B only as the repo's fp32-residual, bf16-weights pattern.

### C11. Budget unit

**Meter three things, stop on them, and report each.**

| unit | how measured | role |
|---|---|---|
| GPU-seconds | Server clock around each request holding the GPU, failed requests included | primary stop; budget marks |
| LLM tokens | `usage` of each reply: input, cache write, cache read, output; dollars derived | second stop; a per-run dollar cap |
| bytes of text | Bytes of each split passed to `fit`, `solve`, `capture` | reported, third axis per BRAINSTORM_attack Q3 |
| wall clock | Harness clock | a safety stop only, set below `--budget-min` |

p50c shows why failed requests must count: 69 records for 50 charged passes (`LIT_surgery.md:415`). Passes are the wrong unit: one pass ranged from seconds to half an hour. A turn cap and a per-request cap keep one call from taking the budget.

**Keep any one GPU request under 55 minutes** so the 1-hour cache survives it (C12).

**Stopping without losing the best program.**
1. `commit` sets the submission pointer. Uncommitted work is not submitted, and the editor knows it.
2. At the GPU limit the server answers `budget_exhausted` and refuses compute.
3. The loop allows a fixed number of final turns with no compute, for the written report and a last `commit` among existing states.
4. If the token or wall limit fires first, the last commit is the result.
5. If nothing was committed, the result is the base model. It scores as zero gain, not as a missing run.

**The anytime snapshot is a query on the log, not a runtime event.** A mark at G GPU-seconds equals the last `commit` whose cumulative GPU-seconds are at most G. No copy is made, since the record already holds every write. HomoHabilis scored trajectory snapshots this way. WSPBench refuses a request that crosses a boundary (`v2/access.py`, "Split this request at observation boundary"). That is unnecessary here, because the charge is known only after the request. Report which commits landed in which mark.

**The editor must see the meter.** A line on each message, as in OpenWiSH: `[budget: GPU-s 1,240/7,200; tokens 1.2M; python 41/300]`.

### C12. Handoff, notes, output, recovery

| item | evidence | recommendation |
|---|---|---|
| handoff trigger | HomoHabilis v2 at 300k: 2 conversations, mean context 142k, 86%. v1 at 40 turns: 12 conversations, mean context 37k, 68%, assisted [comp from `state.json`, `config.json`]. Release: 40 turns | 300k context tokens, fixed, same in all arms. Two points on one model are not evidence of cause |
| handoff content | Task, counts, notes, edit list, pending message | Same, plus a write summary from the record and the meter |
| notes | `/work/notes.md`, 8,000 chars (release), 20,000 (others) | 20,000 chars. Read with OpenWiSH's path rule: regular file, no symlink |
| output cap | 10,000 chars, ASCII | 10,000. Arrays stay in the server. Warn against raw vocabulary strings |
| conversation history | Preserved thinking: thinking blocks are tied to the conversation; do not edit history. Accounts created on or after 2026-08-31 get a 400 on edited history | Append only. Handoff is a new conversation. No context editing |
| server compaction | Beta; a server summary is an unlogged change to what the editor knows | Do not use |
| cache TTL | Default 5 minutes from request start. A miss rewrites the whole context. At 142k: $0.71 at the 5m write price, against $0.03 for a read [comp]. HomoHabilis wrote all 1h: 395,490 tokens at $8 reproduces $13.78 [comp] | `ttl: "1h"`. A gap above 60 minutes costs a rewrite, hence the 55-minute request cap |
| thinking and effort | Opus 5.5 thinking always on; default effort `medium`; forced `tool_choice` returns 400 | Set effort explicitly and fix it. `tool_choice: auto` with `strict: true` |
| refusals | HTTP 200, `stop_reason: "refusal"`. Sonnet 5.5 has category `frontier_llm`: "could assist the development of competing AI models". Opus 5.5's listed categories are `cyber`, `bio`, `reasoning_extraction`. A request to reproduce reasoning in text may draw the last | Ask for a short reason per step, not for reasoning. **No `fallbacks` parameter**: another model would break the arm. Log, notify the editor, end the run after a fixed count |
| API errors | 429 and 5xx retry with backoff. p50c waited 4.7 h. In design (i) such a wait bills the GPU | Bounded wait, then exit resumable. Treat `enforced_spend_limit_reached` and the user-limit 400 as stop conditions, not retries |
| text blocks or native tools | OpenWSP records Astra loops of backticks after fenced blocks (`docs/editor-recovery.md`) | Native tools with schemas: typed args make replay and logging direct |

**Crash and resume.** Spot loss does not apply: G Spot quota is 0. The failures are instance loss, the scheduled stop, API outage and a kernel crash.
- Persist each reply and tool intent to `/work/out` before acting, as OpenWiSH does. S3 lag is up to 30 s plus sync time, so write the small state files with a direct `aws s3 cp` too.
- Kernel crash: restart it and tell the editor variables are lost. Do not rerun a cut-off cell.
- Instance loss: launch a new job on a fresh prefix `.../run_k/attempt_2` with a pointer to the old one. Replay the manifest with hash checks, restore `/work`, restore counters, start a new conversation with the handoff text and a line saying the kernel was restarted.
- An intent with no recorded result is reported to the editor as lost. It is charged at the server's last recorded time.
- Every prompt version and trial counts against the budget (FRAME §6).

### C13. Logging for attribution

One line in `manifest.jsonl` per state-changing call, one line in `calls.jsonl` per any call. Fields:

| group | fields |
|---|---|
| identity | `run, attempt, seq, turn, utc, arm, prompt_sha256` |
| call | `tool, tool_class, args, code_sha256, data_refs{split, sha256, bytes}, seed` |
| realized effect | `tensors[{name, index_sha256, n_changed_requested, n_changed_realized, pre_sha256, post_sha256, delta_blob, value_blob, dtype}]`, `state_root_pre, state_root_post` |
| dependencies | `reads_state_root`, `depends_on[seq]` |
| science | `forecast{metric, value}`, `reason`, `dev_before, dev_after` or `null`, `dev_read_seq` |
| cost | `gpu_s, gpu_s_cum, tokens{in, write, read, out}, usd_cum, bytes_cum` |
| outcome | `ok, error_code` |

`forecast` must be written before the call. `reason` is the editor's short text. `tool_class` is one of four: LLM-written, closed-form, gradient, program structure. These match BRAINSTORM_attack Q9. `state_root` is a hash over all tensor hashes.

**Group rollback of 16 subsets.** Four classes give 2^4 = 16. To allow it, save:
1. Per-write `delta` in fp32, so that base plus kept deltas is defined, cast at the end.
2. The class label on every write.
3. For `solve`: design and target definitions, data hashes, ridge, seed. A solve holds only for fresh upstream activations (Q9 item 2), so a rollback must rerun it when an upstream group was removed. `depends_on` says which.
4. For `fit`: the config, for audit. Rerunning fits in 16 subsets is compute-heavy. Default is additive rollback of the delta. State this limit in the spec.
5. `structure.json` with each element switchable, or the structure group cannot be removed.

Cost: 16 dev reads per final program plus the re-solves. Interaction between groups is the point of the 16, so do not reduce them to single removals. A count of tool calls is not attribution (FRAME §7).

### C14. Scripted replay arm

**Well defined for typed calls. Not defined for free-form values.** A cell of Python cannot be sampled. A `write` of values carries the editor's reasoning inside the values. So the arm depends on the typed RPC of C9.

| variant | built how | answers |
|---|---|---|
| R0 exact | Re-issue the run's calls in order | positive control; must reproduce the run |
| R1 shuffled order | Same calls, permuted, within dependency limits | does order matter |
| R2 resampled | Tool sequence sampled from the empirical mix; each arg sampled from that tool's empirical marginal across runs, leave one run out | A9 as written |
| R3 greedy | R2 plus accept a step only if dev improves, revert otherwise | best no-reasoning comparison: random search with the same tools |
| R4 cross-run | One run's call list on another seed's state | sequence value without its context |

Build steps from the log:
1. Read `calls.jsonl`, keep typed calls, drop reads with no effect on later args.
2. Fit the marginals per tool class. Args that refer to earlier objects, such as a mask from a `match`, resample the object.
3. Open-only `write` has no sampled form. Either replace with the same mask and shuffled values (FRAME §5 comparison) or drop it. Registered choice, reported as a share of writes affected.
4. Stop at the same GPU-seconds. No LLM tokens.

R3 is the comparison that fits "best achievable null". An LLM arm that does not beat R3 has not shown reasoning added anything. Hidden-arm logs are all typed, so the arm is cleanest there. Replay on a held-out pair (A12) is R0 with the pair swapped, and it fails where a mask index does not carry.

---

## D. Costs

**GPU per hour** [live]: g6e.2xlarge $2.24208, g6e.4xlarge $3.00424. Recorded job: MECHANICS screen 0.181 h, $0.54, O7 (`2026-11-04_mechanics_screen_run.md`).

**LLM per editor run, Opus 5.5 list prices** [comp]:

| run | turns | input | 1h write | cache read | output | dollars | status |
|---|---|---|---|---|---|---|---|
| HomoHabilis v2 | 180 | 716 | 395,490 | 25,196,071 | 278,591 | **13.78** | computed; equals the repo's reported figure |
| HomoHabilis v1 | 423 | 1,672 | 753,854 | 14,946,717 | 461,919 | **18.27** | same |
| p50c tokens at Opus 5.5 prices | 158 | counted as write: 257,727 | | 5,180,032 | 149,017 | 6.08 | hypothetical; the run was Astra |

Per turn: $0.077 (v2), $0.043 (v1), $0.038 (p50c at these prices). Cache share 98.5% (v2) [comp].

**Published whole-run spend, other models.**
- OpenWSP Exp 8 replication: editor $78.29, Modal $139.67, reservations $24.32, at `progress-20261104T134900.json`. This covers calibration and controls too, so it is not a per-run figure.
- WSPBench four-model comparison: $65.75 plus $24.61 retries, 320 short sessions.
- OpenWiSH + Opus 5.5: $0.83 to $8.22 per task, one to 44 turns.

**Study totals** [est]. Assumptions: 150 to 180 turns at the HomoHabilis rate; 2 to 8 GPU-h per run from FRAME §9 (24 to 96 GPU-h over 12 runs); g6e.2xlarge; one run per instance; no scoring job.

| stage | runs | LLM $ | GPU $ | total $ |
|---|---|---|---|---|
| one run | 1 | 6 to 18, central 14 | 4.50 to 18 | 10 to 36 |
| rehearsal, 3 arms × 4 | 12 | 72 to 216, central 168 | 54 to 215 | 126 to 431 |
| 3 arms × 8 | 24 | 144 to 432, central 336 | 108 to 430 | 252 to 862 |

Add GPU only for scripted arms, up to one LLM arm's GPU per replay variant. Add about 1.8 h per run of idle GPU if FRAME's GPU-h excludes it: $4 [comp].

**What fits the credits** [comp]. 12 runs at $14 are $168, under key 1's $189.40, if they finish before 2026-11-15 UTC and key 1's $200 limit holds. 24 runs are $336, which needs key 2 as well, or cash. Batch pricing does not apply to a loop, so the estimate rule "Batch × 0.5" in `ANTHROPIC_KEYS.md` must not be used here.

**Seeding** [comp]: about 1.1 h at 72 GB per 50 min for 93 GB, $0.05 of compute plus volume; $4.29 per month to hold.

---

## Facts that change the design

1. **All published kernels are CPU-only with autograd banned.** `BRAINSTORM_design.md:275` asks for a GPU kernel with full autograd. Nothing published does that, and no GPU-in-bubblewrap setup was found. Use a CPU kernel plus a GPU model server.
2. **A free GPU kernel cannot share a contrast with a hidden arm.** The design as written would confound weight access with code freedom. Typed RPC in both arms; open arm adds `read` and `write` only. This also makes the GPU meter exact, the write log complete, and scripted replay defined.
3. **The hidden arm has no precedent on a large model.** WSPBench enforces by giving no code at all. OpenWiSH has a label and 0 tasks. Hidden-arm leak controls and a leak audit are new work.
4. **IAM is per instance, and the default role reaches everything in the bucket.** A separate bucket for held-out text is simpler than scoping the role, and it needs one `pg` option. A kernel in an empty network namespace gives "no network except the LLM endpoint" at once.
5. **The Opus path is not usable at this sha.** `load_settings` raises on the settings file, there is no key in SSM, `anthropic` is not on the AMI, and no Opus API row is saved. `neurons_llm` has no conversation loop. The rule in `ANTHROPIC_KEYS.md` sends all spend through that file.
6. **The credit expires soon.** $189.40 expires 2026-11-15 UTC. A rehearsal after that date is paid in cash.
7. **No spot, tight quota, frequent capacity failures.** G Spot quota is 0. 32 vCPU is shared with other sessions; 16 are in use now. `pg run` raises on no capacity. `pipeline.py` aborts on the first failed step. A no-human study needs a queue job and a launch retry.
8. **The cache TTL and the GPU request length are linked.** Under the default 5-minute TTL each long request costs about $0.71 at 142k context. Use 1-hour writes and keep requests under 55 minutes.
9. **The Python version is fine; the transformers pin is the work.** 3.12.3 meets Bolmo. transformers 4.57.3 needs a pin venv. xlstm leaves `mlstm_kernels` unpinned. The heartbeat cannot see a pin-venv child, so `pg kill`'s guard can fail open.
10. **Bolmo weights are F32 on disk.** The 7B pair in F32 does not fit 48 GB. Repos hold large `olmo_core/` trees, so a plain seed takes 256 GB and stores 513 GB.
11. **A fallback model is not allowed here.** The API docs recommend `fallbacks` by default. It would change the editor mid-arm. Handle refusals by logging and a run-ending count. Sonnet 5.5 has a `frontier_llm` category, which matters if Sonnet is ever used as editor.
12. **Mid-run notices are part of the published method.** The release sent four. A run with no human cannot, so the prompt must carry those points from the start, which makes this harness not a replication of that prompt.
13. **The anytime snapshot needs no runtime mechanism.** It is a query on the ordered log.

## Not established

| item | what I tried |
|---|---|
| Anthropic usage tier of each org, and thus actual rate limits | Docs give tiers; the org's tier is on the Console page. Not read |
| Balances today | Repo's running count only; API returns 401; the Console was not read |
| Whether key 2's grant lapsed | `ANTHROPIC_KEYS.md` says unconfirmed |
| Whether an Anthropic call works from an instance | No saved instance call. Needs a smoke |
| Bolmo on transformers 5.9.0, or on torch 2.12.0 with xlstm 2.0.4 | No run. Card names 4.57.3 and Python 3.11 only |
| Which `mlstm_kernels` version Bolmo used | Not on the card; bolmo-core not read for this |
| Bubblewrap on the AMI; GPU device nodes inside it | Bake log grep has no match. No published GPU-in-bwrap found |
| Bit-exact dev score across processes on L40S | Same-process identity exists in the repo; cross-process not recorded |
| `pg run --type t3.small` on the x86 AMI | No precedent found; `grep` of operations and launch scripts |
| Whether Opus 5.5 refuses this task | No record. Published Astra refusal was a content filter on printed text. A two-turn smoke would show it |
| Whether `claude -p` with a subscription login runs on an instance, and whether that is allowed | Not checked; needs the user's word |
| Identity of `weighter` | Two `gh` searches, one web search, `awesome-wsp` README |
| OpenWiSH auditor's cost | Not read |
| Refusal handling in WSPBench and HomoHabilis | Not read |
| Egress control by hostname for the loop process | SGs cannot do hostnames; Anthropic IP ranges not read. Not needed if the kernel has no network |
| Editor latency on Opus 5.5 at high effort | Only p50c on Astra (42 s per turn, 1.83 h over 158 turns [comp]) and HomoHabilis total time |
| GPU-seconds per run | FRAME's disagreement stands; a pilot settles it |

## Ideas found

Other ways of connecting networks or skills met during this work. Each has the observation that refutes it. None was tested.

| idea | where met | refuted by |
|---|---|---|
| **Boundary-only access arm.** Show the editor only interface tensors, hide the body. A step between open and hidden | WSPBench `WeightView.BOUNDARY` | Boundary-only equals hidden at equal compute |
| **Matched-wrong donor.** A real model of the same shape without the skill, in place of a shuffled donor; harder to detect | WSPBench `WeightView.WRONG` | Matched-wrong arm gains as much as the real donor |
| **Forecast commit against a menu.** The editor predicts every candidate's effect before testing any | WSPBench selective repair | Forecast error no better than a regression on size and layer; extends A11 |
| **Host-computed instrument.** Give both arms a precomputed average Jacobian (J-lens) from layer to output, as an array. Gives gradient knowledge with no weights | OpenWiSH `docs/access-levels.md`, Instruments channel | Arms with the J-lens gain no more than arms without it |
| **Interchange patching as a read.** Patch one component's write with its value from the other model on the same text, and read the output change. Locates skill differences across models with no write to weights | OpenWiSH `agentic_interp` `forward` probe | Patched-component ranking does not predict which edit moves the held-out skill |
| **Procrustes plus MEMIT across models.** Align two models' latents on anchor words, then a closed-form write. Report claims 0% to 100% recall on two facts from MiMo-9B to TinyLlama-1.1B, no LLM in the edit | `FiveTechSoft/weights` README line 25; report not read. Two facts, unreviewed | Fails on a held-out set of 30 facts, or on any procedure |
| **Router-level grafting.** In a mixture-of-experts model, direct a skill by editing the router and expert outputs, leaving experts intact | OpenWiSH `tasks/moe` (Granite 1B) | The skill arrives but retained skills fall below the guard |
| **Decompile then recompile.** Rewrite a donor circuit as a short program with named variables, then compile that into the recipient | OpenWiSH `tasks/decompile` | Decompile score falls to chance above 10-bit programs, or the compiled circuit gives no held-out gain |
| **Weight program as an IR.** The deliverable is a typed JSON program, not a diff; an editor writes to the IR | MLSurgie | IR cannot express a winning open-arm program at equal compute |
| **Edit-effect predictor.** Train a model on logged (edit, score change) pairs as a cheap dev surrogate | `ArioMoniri/wsp-lab` description only, not read | Predictor's rank correlation on a held-out run is no better than edit size |
| **Self-editing.** The recipient, or a sibling, proposes its own edits | `atharva-naik/auto-weight-space-programming` description only, not read | Self-proposed edits score at the level of the replay comparison |
| **Paired seeds across models in a pass.** "both" mode runs original and edited on one seed per problem, for a paired read at one cost | Release Exp 8 tool | Paired standard error is no smaller than unpaired on byte scoring |
