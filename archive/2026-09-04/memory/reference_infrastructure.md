---
name: reference-infrastructure
description: "All infra in one place: AWS pg launcher (the live path), quotas, data stores, servers, HF token, job-environment gotchas, Modal historical"
metadata: 
  node_type: memory
  type: reference
  originSessionId: 0079045b-510c-4887-89b9-5732d3607105
  modified: 2026-08-19T12:59:02.625Z
---

(Merged 2026-08-18 from seventeen memories; contradictions resolved to the latest verified facts.)

## Live compute path: AWS `pg` — Modal credits exhausted 2026-05-31, never launch on Modal
- One `pg run` = one ephemeral self-terminating EC2 GPU instance, ~$0 idle. Account 769063704696,
  profile **fuelos**, region **us-east-1** (no default — always explicit). Bucket
  `pg-lineage-769063704696` (versioned, deny-delete). Operator doc: the **aws-pg skill**
  (code `infra/aws_pg/`); verify live AMI_ID / WEIGHTS_S3_URI in `infra/aws_pg/config.py`.
- **Quotas (verified 2026-07):** G/VT = 32 vCPU (`L-DB2E81BA`); Standard CPU = **16 vCPU**
  (`L-1216C47A`). Every g6e size carries the same L40S 48GB ⇒ default **g6e.2xlarge** (4
  concurrent); CPU jobs 2xlarge so two coexist. A killed instance holds quota until `terminated`
  (~1–2 min) — delay retries, one launcher at a time. GPU fallbacks: g6e.2xl → g6.2xl → g5.2xl.
  Prefer fewer, longer jobs that share one model load over shards.
  TRAP (COPERNICUS session 4 handoff, 2026-08-19): a g6e.2xlarge request can silently fall
  back to a 32 GB g6e.xlarge — size a job's memory model against the SMALLEST type in its
  fallback list, not the requested type.
- **Job env gotchas:** `HF_HUB_DISABLE_XET=1` in every downloading job (Xet wedges forever while
  looking healthy to every watchdog — detect via log CONTENT progress vs wall-clock). Call
  `diff_harvest.hf_online_setup()` BEFORE importing transformers/datasets (`HF_HUB_OFFLINE`
  freezes into a module constant at import). Symlink `.pgvenv` from the main worktree into every
  new worktree. `pg run --args` values need a leading space or argparse eats them.
  `aws s3 rm .../STATUS` before re-using a prefix.

## Data locations
- PG2-era results live on TWO stores: early workstreams on Modal volume `pg-results` (volume
  reads are free: `modal volume ls/get`), later workstreams on S3 `pg-lineage-…/results/`.
  Any "what ran" audit must hit both.

## Servers
- **Ubuntu box (live):** `ssh abay@192.168.1.95` — LAN, passwordless. The designated machine for
  docker builds, rehearsals, heavy local work; RTX 4090 Laptop 16GB, user-blessed for CUDA smoke
  tests. The Mac is never compute.
- Dormant NTM-era boxes (verify reachability before use): H100 `ubuntu@192.222.53.218`
  (Gemma-4-31B at ~/models, venv ~/gemma4); GH200 `ubuntu@192.222.50.71` (~/ntm/repo);
  L40S `ubuntu@54.210.7.55` (rsync-synced, NOT a git checkout).
- **HF token:** the ONLY live token is SSM `/pg-lineage/hf-token` (profile fuelos, us-east-1; user `abayb`).
  The token that used to be pasted here was INVALID on 2026-09-03 (`whoami` → "Invalid username or
  password") — never copy a token into memory again; fetch from SSM. Gated access verified 2026-09-03:
  gemma-2-9b / paligemma2-10b / gemma-2b / paligemma-3b OK (206); meta-llama/Meta-Llama-3-8B-Instruct
  and google/medgemma-4b-pt → 403 (licence not accepted on the HF account — user action).

## Modal (historical — only relevant if credits return)
- Apps: `pg-lineage` (`infra/modal_pg.py`, pg-* volumes), `borrowed-geometry-compress`
  (`modal/app.py`, 3 volumes). GPU rule then: `gpu=["B200","H200"]`, never lower tiers.
- Gotchas that outlive Modal: `modal.parameter()` breaks under `from __future__ import
  annotations` (PEP-563 stringifies the annotation); mujoco/EGL envs must be created AFTER CUDA
  is live via a real model load (a bare `torch.zeros(1, device="cuda")` is not enough); bf16
  forwards are nondeterministic across containers (compare only within one container); fp64 for
  Gram-difference math (fp32 matmul roundoff floors ratios at ~1e-3); the fail-fast harness
  pattern — a 30s preflight fn + flushed START/OK prints around every stage.

- **vast.ai infra v2 (merged PR #118, 2026-08-18, `infra/vast/`):** every destroy decision in
  `policy.py` (pure, table-tested; run `test_policy.py` before touching it); bounds are per-manifest
  `watch` blocks (rent refuses without them) — never global; watchdog auto-respawns infra failures
  (≤3, ledger-counted, bad hosts excluded), never science/ceiling kills; server-side Lambda reaper
  `shackleton-reaper` (EventBridge 5-min, deploy/smoke via `deploy_reaper.sh [invoke]`) is the
  laptop-independent backstop — it enforces banked-manifest bounds with generous margins. Big-model
  rentals use `weights_mode: download` (billed minutes beat wedge-prone 100GB+ image pulls). Some
  vast hosts reach `running` but never execute onstart/reach S3 — liveness kills them, plans
  exclude them (`host_verdict` in the spend ledger).

Related: [[feedback_compute_policy]], [[feedback_working_process]].

## vast.ai harness (AMUNDSEN additions, 2026-08-19)
- **Offers need a host-RAM floor per GPU slot.** A machine advertising 192 GB across 16 GPUs gives
  ~12 GB, and PG1's fp32 full-logit function-preservation check allocates ~7 GB on top of a 9 GB
  resident set: the symptom is GPU idle, one core pegged, no output, for ~30 min. `controller.py
  plan` now prints `ram=<GB>/<cores>` per offer — read it before renting a PG1 arm.
- **The house Ubuntu box (192.168.1.95) can be off-network.** `infra/vast/launch_preflight.sh` runs
  the same 3-tier `preflight.sh` on an ephemeral self-terminating EC2 GPU box (DLAMI pytorch AMI,
  falls back across instance types on InsufficientInstanceCapacity) and returns the stamp via S3.
  The ship gate compares the stamped commit's **infra/ tree hash** to HEAD's, so doc commits do not
  invalidate it.
- `LOAD_KILL_POLLS = 25` is not too generous: an image pull legitimately took 48 minutes on a slow
  host and reached `running` one poll before the kill.

## Reconciler + venv facts (2026-09-02, found by the MENDELEEV engineering audit)
- `.pgvenv` lives at the WORKTREE ROOT of the main checkout (`~/projects/ntm-frozen-gemma/.pgvenv`), not
  under infra/aws_pg. A science worktree needs `ln -s ../ntm-frozen-gemma/.pgvenv .pgvenv` at its root.
- The launchd reconciler (`com.pglineage.reconcile`) is **UNLOADED since 2026-09-04** (it ticked every 10 min
  with `PG_RECONCILE_AUTONOMOUS=1`, able to spawn `claude -p --dangerously-skip-permissions`; its installed
  plist still logs into the dead `../ntm-frozen-gemma-mercator/`). Reload only with the plist re-pointed at
  the live worktree and autonomy off until a job is in flight. Check: `launchctl list | grep pglineage`.
- Worktrees as of 2026-09-04: `main` + `../ntm-frozen-gemma-mendeleev` (holds ~1 GB of S3-pulled per-cell
  metrics, not in git). All science branches are merged into main. `pg audit` shows 16 orphan EventBridge
  reaper schedules for terminated instances — harmless, not yet deleted.
- Vast v2 harness (`infra/vast/controller.py`, manifests, watchdog, reaper) is the harness of record;
  `infra/vast/h2/launch.py` is the single-instance H-2 pattern only. `pg register` cannot hold a Vast
  handle (STALLED false alarms) — Vast jobs live on the watchdog roster until a `vast:` branch exists.

## S3 weight cache truth (verified 2026-09-03, MENDELEEV)
- `s3://pg-lineage-769063704696/weights/hf/hub/` holds ONLY: gemma-2-2b, gemma-3-4b-pt, gemma-3-4b-it,
  gemma-scope-2-4b-pt, paligemma2-3b-pt-224, paligemma2-3b-mix-224, siglip-so400m. NOT there: gemma-2-9b,
  paligemma2-10b, PaliGemma-1, gemma-1, π0/π0.5, Qwen3, Molmo2, zephyr/RMU, Llama-3, gemma-4. A spec that
  says "seeded" must be checked with `aws s3 ls` — the MENDELEEV v2 spec carried a false "seeded" claim.
- Jobs needing other models download from HF in-job (`hf_online_setup()` + `HF_HUB_DISABLE_XET=1`);
  `pg run --weights <models--org--name,...>` (added 2026-09-03) syncs only the named cache entries.
- AMI pg-env-v1 pins (from `bake/pip-freeze.txt`): torch 2.12.0, transformers 5.9.0, peft 0.19.1,
  accelerate 1.13.0, datasets 4.8.5, huggingface_hub 1.16.1 — check the freeze file, not bake_env.sh ranges.
