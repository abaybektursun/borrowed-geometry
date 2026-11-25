# Colab Compute Infrastructure (`infra/colab`)

`infra/colab` runs reproducible Python modules, shell jobs, and warm-kernel GPU sessions on Google Colab through the official `google-colab-cli` (`colab` v0.8.0). It pairs with `infra/aws_pg` by streaming artifacts to the same S3 bucket (`s3://pg-lineage-769063704696`, profile `fuelos`, region `us-east-1`) without placing AWS IAM keys on the Colab VM.

## Hardware Economics (VRAM per Compute Unit)

Compute units (CUs) expire on a rolling 90-day FIFO window (`~$0.10/CU`). Selecting accelerators by VRAM per CU maximizes single-GPU capacity per dollar:

| Accelerator | Kind | VRAM | Approx CU/hr | VRAM/CU | Approx $/hr | Notes |
| --- | --- | --- | --- | --- | --- | --- |
| `T4` | GPU | 16 GB | 1.30 | 12.3 GB/CU | $0.13 | Lowest GPU burn rate |
| `L4` | GPU | 24 GB | 2.00 | 12.0 GB/CU | $0.20 | Strong 24 GB VRAM/CU |
| `A100` | GPU | 80 GB | 7.00 | 11.4 GB/CU | $0.70 | Defaults to `--high-mem` for 80 GB |
| `G4` | GPU | 96 GB | 8.90 | 10.8 GB/CU | $0.89 | Largest single GPU (RTX PRO 6000) |
| `V6E1` | TPU | 32 GB | 3.50 | 9.1 GB/CU | $0.35 | Single machine shape |
| `V5E1` | TPU | 16 GB | 1.80 | 8.9 GB/CU | $0.18 | Single machine shape |
| `H100` | GPU | 80 GB | 18.00 | 4.4 GB/CU | $1.80 | Fastest FP8/BF16 throughput |
| `CPU` | CPU | — | 0.08 | — | $0.01 | Smoke tests and data prep |

Auto-selection (`--min-vram` / `--tier`) orders candidates by VRAM/CU and falls back automatically on HTTP 400 / quota / capacity refusal:

- `--tier best-vram` or `--min-vram 80`: `G4 -> A100 -> H100`
- `--min-vram 48`: `A100 (--high-mem) -> G4 -> H100`
- `--min-vram 20`: `L4 -> A100 -> G4`
- `--min-vram 12`: `L4 -> T4 -> A100`
- `--tier fastest`: `H100 -> G4 -> A100`

Every accelerator name is validated strictly before invoking `colab`, preventing the upstream `colab` CLI bug where an unknown `--gpu` value silently falls back to `A100`.

## Quick Reference

```bash
# Check live CU balance, active assignments, and 90-day runway across GPU classes
./infra/colab/cb usage

# Dry-run pre-flight checks (validates GPU, clean git tree, budget/CU caps; allocates nothing)
./infra/colab/cb run --min-vram 80 --hours 1.0 --max-cu 10 --dry-run -m studies.example.job -- --seed 0

# Ephemeral one-shot module run with S3 presigned streaming
./infra/colab/cb run --min-vram 80 --hours 2.0 --max-cu 18 -m studies.example.job -- --seed 0

# Ephemeral shell command with local output fallback (--no-s3) and smoke cap (<=15m, <=5 CU)
./infra/colab/cb run --gpu CPU --smoke --no-s3 --allow-dirty --cmd "python3 -c 'print(123)'"

# Warm-kernel persistent session (keeps 7B-32B weights resident in VRAM across exec calls)
./infra/colab/cb session up probe80 --min-vram 80 --idle-min 20
./infra/colab/cb session exec probe80 -c "import torch; print(torch.cuda.get_device_name(0))"
./infra/colab/cb session ssh probe80 -- nvidia-smi
./infra/colab/cb session status probe80
./infra/colab/cb session stop probe80

# Inspect, fetch outputs, guard kills, and reap orphan VMs
./infra/colab/cb ls
./infra/colab/cb status <job_id>
./infra/colab/cb logs <job_id> -n 40
./infra/colab/cb get <job_id>
./infra/colab/cb kill <job_id>            # refuses COMPUTING / DOWNLOADING / IO / BUSY
./infra/colab/cb kill <job_id> --force    # explicit override
./infra/colab/cb audit                    # detect untracked or [?] orphan VMs
./infra/colab/cb audit --reap             # stop all orphan VMs
```

## Pairing With `infra/aws_pg`

- Use `infra/colab` when a single 80–96 GB GPU (`G4` or `A100`), interactive warm-kernel probing, or existing prepaid CU balance lowers cost relative to on-demand EC2.
- Use `infra/aws_pg` when a job needs the pre-baked S3 Hugging Face weights cache, EventBridge server-side lease renewal for multi-hour unattended runs, or multi-instance EC2 fanout.
- Both write the same S3 artifact contract (`STATUS`, `heartbeat.jsonl`, `dmon.log`, `job.log`, `out.tar.gz`) under `s3://pg-lineage-769063704696/results/...`.

## Safety Guarantees

1. **Zero AWS IAM credentials on the Colab VM:** The laptop generates scoped presigned S3 PUT URLs (`fuelos` / `us-east-1`), passes them in a mode-`0600` manifest unlinked immediately on startup, and redacts query strings and `HF_TOKEN` from all logs and exception text.
2. **Session isolation:** Every job and persistent session passes `--config runs/colab/.state/<id>.json` to `colab`, so concurrent agents never clobber `~/.config/colab-cli/sessions.json`.
3. **Guaranteed teardown:** `cb run` wraps remote execution in `try / finally` calling `colab stop`, and `remote_runner.py` enforces an on-VM process-group `SIGKILL` deadline (`--hours`) with final S3 flush even if the laptop disconnects.
4. **Full process-tree liveness:** `remote_runner.py` sums `/proc` CPU, RSS, and IO across the entire payload process tree and records GPU utilization to `out/dmon.log`. `cb kill` refuses to stop a `COMPUTING`, `DOWNLOADING`, `IO`, or `BUSY` runtime without `--force`.
5. **Pre-flight gates:** Unknown accelerators, dirty git trees (unless `--allow-dirty`), smoke budget violations (`>15 min` or `>5 CU`), `--max-cu` overruns, and insufficient CU balance all fail loudly before provisioning a VM.
6. **JSONL safety:** All JSONL readers split strictly on `\n` and never call `.splitlines()`, preserving Unicode U+2028/U+2029 inside JSON strings.
