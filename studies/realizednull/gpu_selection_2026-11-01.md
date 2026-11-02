**PaliGemma alone: AWS g6.xlarge through `pg`, $0.8048/h, about $0.31 cash per job, runs today with no change. PaliGemma plus the 14B replication: vast.ai (an RTX 4090 for PaliGemma, an RTX A6000 for the 14B), about $0.49 per job paid from the $30.56 vast credit ($0 cash), after one change to the box credentials.**

Estimates are for 98 windows of 2048 tokens, as the brief states. The banked runs used 512-token windows; see "What I could not settle", item 4. Run date 2026-11-01. AWS prices come from the Price List API and the 24 h Spot history ending 2026-11-01T23:46:53Z. vast.ai offers were taken at 2026-11-02T00:00:46Z. Nothing was launched or rented.

Raw outputs are in `/private/tmp/claude-501/-Users-abaybektursun-projects-interp-research/7d4828bc-b194-4dd9-8369-bb6aa516b8ca/scratchpad/aws/`:
- AWS: `price_<type>.json`, `spot.json`, `calc.py`;
- vast.ai: `vast_A3.json`, `vast_B3.json`, `vast_QA.txt`, `vast_QB.txt`, `calc_vast.py`.

## Final comparison

PG1 = PaliGemma `google/paligemma-3b-pt-224` @ `35e4f464…`, GB-1 roster. 14B = Qwen2.5-14B, GB-3 roster. Wall-clock includes the per-launch overhead. "cash" is what is paid in money after credits.

| case | provider | instance / offer | $/job (list) | cash | wall-clock incl. overhead | launcher / path | code or config the repo lacks | interruption risk |
|---|---|---|---|---|---|---|---|---|
| (a) PG1 | **AWS** | g6.xlarge (L4) | **0.31** | 0.31 (no AWS credits held) | ~23 min (+ capacity retries) | `pg run infra.aws_pg.jobs.gutenberg_gb1 --type g6.xlarge,…` | none | none once launched (on-demand) |
| (a) PG1 | vast.ai | RTX 4090, offer 54489629 (PL), $0.3785/h | 0.15 | 0 (credit) | ~17 min billed + 5–10 min unbilled image load | `infra/vast/controller.py rent` + `cells/mdl_job.py` shim + a new manifest | the box IAM user cannot read the GB-1 inputs; a preflight stamp is needed | host may die at start; caught in ≤ 9 min and respawned |
| (a) PG1 | Modal | L4 | 0.37 | 0 (inside $30/month) | ~21 min billed + cold start (not measured) | none for GB-1 | a new Modal function, plus AWS credentials for the S3 inputs | preemptible by default (non-preemptible costs 3x) |
| (b) PG1 + 14B | AWS | g6.xlarge + g6e.xlarge | 1.09 (0.31 + 0.78) | 1.09 | 23 + 25 min | `pg` for PG1; no 14B job | a pg port of `v1_ablation`; 29.5 GB of 14B weights seeded to S3 | none once launched |
| (b) PG1 + 14B | **vast.ai** | RTX 4090 54489629 + RTX A6000 21004760 (US-KS), $0.4194/h | **0.49** (0.15 + 0.34) | **0 (credit)** | 14B ~48 min billed + ~10 min load; the two run in parallel, ~58 min | `controller.py rent` with `gb3_am1b_harden`-style manifests; image `shackleton:v1-14b` still in ECR | box IAM read access to the GB-1/GB-3 input prefixes; a preflight stamp; 2048-token 14B corpus (on any path) | as above; on-demand, not interruptible |
| (b) PG1 + 14B | Modal | L4 + L40S | 1.27 (0.37 + 0.91) | 0 (inside $30/month) | 21 + 24 min + cold starts | none | new Modal functions for both jobs | preemptible by default |

At the banked 512-token windows:
- **AWS:** PG1 $0.16. The 14B on g6e.xlarge is $0.47.
- **vast.ai:** PG1 on the 4090 is $0.10. The 14B on the A6000 is $0.17. That 14B run is the exact GB-3 cell, which billed 0.388 GPU-h for $0.189 in August.
- **Modal:** PG1 on L4 is about $0.18.

## Recommendation per case

**(a) PaliGemma alone: AWS g6.xlarge through `pg`.**
1. It runs `gutenberg_gb1` unchanged today for about $0.31 cash. The vast path ($0.15 of credit) first needs wider S3 read rights for the box and a preflight stamp, and the Modal path needs a new function.
2. A credit-paid hour costs nothing in cash, but here the credits can save at most $0.31, so they are not the deciding factor; needing no change is.
3. AWS on-demand has the lowest interruption risk. vast hosts sometimes die at start (2 of 7 in the August drills, `infra/vast/README.md:172-175`), and Modal functions are preemptible by default.

**(b) PaliGemma plus the 14B replication: vast.ai for both.**
1. vast is the only path that keeps GB-3's environment: the `shackleton:v1-14b` image (27.59 GB) is still in ECR, and an RTX A6000, GB-3's own GPU type, rents at $0.42/h on a host that passes the controller's own offer filter. The pair costs about $0.49, paid from the $30.56 vast credit.
2. A credit-paid hour costs nothing in cash, which saves about $1.09 against AWS. The deciding factor, though, is code: AWS needs new code for the 14B (a pg port of `v1_ablation` plus 29.5 GB seeded to S3), while vast needs only configuration (box credentials that can read the input prefixes, and a preflight stamp).
3. Both vast rentals are on-demand, not interruptible. The remaining risk is a host that dies at start, which the watchdog and the Lambda reaper catch within about 9 minutes and respawn. If the windows are 2048 tokens, the 14B also needs a new corpus file on any path.

## Credits held (from the repo, then checked live)

| provider | amount | source |
|---|---|---|
| vast.ai | **$30.56** credit, $0 balance (live `vastai show user`, 2026-11-01). The repo's last note says "vast balance ≈ $5.7". The program spend ceiling is $30 (`infra/vast/budget.json:2`); the MENDELEEV spend record shows $1.60 realized | `infra/operations/credits/2026-10-31_TIERS.md:19`; live CLI |
| Modal | $30/month free (Starter plan) | `2026-10-31_TIERS.md:19`; `2026-10-31_sources/C_substitution.md:57`; modal.com/pricing ("$30 / month free credits") |
| Cerebras | $5 for 30 days (an API, not GPU) | `2026-10-31_TIERS.md:19` |
| Anthropic API | $386.64 across two keys. These are Claude credits and cannot pay for GPUs | `infra/operations/credits/ANTHROPIC_KEYS.md:20`; `WATCH.md:18-19` |
| AWS | none. AWS Activate was parked because FuelOS is not the research entity | `2026-10-31_PLAN.md:188-189` |

Applications filed but not yet granted (ERAP, BlueDot, Manifund, Goodfire) hold no credit today (`WATCH.md:16-17`; `2026-10-31_apps/CHECK.md` §8). `CHECK.md` is a checker report on the applications. It records no GPU credit, only the past vast spend for the other study ("$30.27 of vast.ai GPU rentals", `CHECK.md:131`).

"We have vast AI credits" therefore matches the vast.ai account. The live credit is $30.56, much larger than the repo's $5.7 note.

## vast.ai

**How the repo rents.**
- `controller.py plan` searches offers with the base filter `verified=true rentable=true reliability>0.98 inet_down>=200 inet_down_cost<=0.0001 inet_up_cost<=0.0001 storage_cost<=0.30` (`infra/vast/controller.py:39-41`).
- `controller.py rent` accepts any offer id (`:228-246`). It refuses to run without two things:
  1. a `watch` block declaring `max_billed_h` and `load_backstop_min` (`:231-234`);
  2. a `.preflight_pass` stamp whose `infra/` tree equals HEAD's (`:145-163`). That stamp file is absent today.
- Preflight can be the static tier run locally (`TIER=1`, seconds). MENDELEEV did this (`infra/vast/operations/2026-09-03_mendeleev_infra.md:92-94`). It can also be the full GPU tier on an EC2 g6e.2xlarge via `launch_preflight.sh`, which the lane scout puts at about 5 min if it passes (≈ $0.19 of AWS cash).
- The watchdog daemon must run on the laptop for the length of the rental (`README.md:97`, `:122-123`). The Lambda reaper is the backstop (`ARCHITECTURE.md:25`).
- PaliGemma would run through `cells/mdl_job.py`, which calls an `infra.aws_pg.jobs` module unchanged (`cells/mdl_job.py:1-6`). It would use the deps-only image `shackleton:mdl-v1` (torch 2.12 + CUDA 13.0, `README.md:118`; in ECR, 3.33 GB). Weights would come from the S3 cache (`weights_mode: "s3"`, `README.md:68-76`).
- The 14B would reuse `manifests/gb3_am1b_harden.json` with the image `shackleton:v1-14b`. That image is in ECR: 27.59 GB, weights and the 98x512 corpus baked in, pushed 2026-08-16 (`aws ecr describe-images`).

**Blocker found.** `program.json` ships the credentials of the IAM user `mendeleev-box` (`infra/vast/program.json:5`). Its policy allows `GetObject` only on `results/mdl/*` and `weights/hf/*` (`infra/vast/iam/mendeleev_box_policy.json`).
- GB-1 fetches `results/copernicus_a1_banks/…` (`gutenberg_gb1.py:32-33`).
- The GB-3 cell fetches `results/shackleton_census14b_banks/`, `results/shackleton_r_v1_14b/` and `results/shackleton_r_v1a_14b/` (`manifests/gb3_am1b_harden.json`).

Both would fail with AccessDenied at their first S3 read. There are two fixes. One is an IAM grant on those prefixes (configuration). The other is copying the inputs under `results/mdl/`; for GB-1 that also needs a code edit, because the S3 paths are module constants with no flag.

**Fixed overhead, from the lane scout** (`infra/aws_pg/operations/2026-09-05_vast_lane_scout.md:11-13`):
- loading (image pull) 5–10 min, unbilled for GPU; only storage bills;
- net probe 7 s, billed;
- weights from S3 at about 2 min per 18–20 GB at 200 MB/s, or 20 min on a 17 MB/s host;
- rent gate: preflight about 5 min.

The PaliGemma billed overhead is GB-1's banked non-forward time minus EC2 boot (6.79 − 1.5 = 5.3 min) plus the net probe. GB-1's banked time already contains a download of the same 11.7 GB of weights. The 14B overhead is GB-3's measured smoke cell (8.7 min, 23:26:37Z→23:35:18Z) plus the full cell's fixed part (8.2 min). Its weights are inside the image, so they move during unbilled loading.

**Storage per hour.** Storage is included in each offer's $/h and is listed separately below. At $0.13–0.33 per GB-month, it is $0.009–0.023/h for 50 GB and $0.019–0.032/h for 70 GB. GB-3's invoice billed $0.0194/h for 70 GB (`gutenberg_spend_invoices_raw.json`, instance 48159025).

**Bandwidth.** Many hosts charge for bandwidth, which the controller's filter excludes but `rent` does not. I costed it at the host's $/GB:
- PaliGemma downloads about 15.3 GB: the 3.33 GB image, 11.69 GB of weights and about 0.3 GB of datasets.
- The 14B downloads the 27.59 GB image.

**Queries** (`vastai search offers "<query>" --storage <GB> -o dph --limit 1000 --raw`):
- PaliGemma class (256 offers): `verified=true rentable=true reliability>=0.98 inet_down>=500 cuda_vers>=13.0 compute_cap>=800 num_gpus=1 gpu_ram>=24 disk_space>=50`, storage 50.
  - CUDA ≥ 13.0 because `mdl-v1` is built on CUDA 13.0.
  - Compute capability ≥ 800 for bf16.
- 14B class (109 offers): the same with `cuda_vers>=12.8 gpu_ram>=48 disk_space>=70`, storage 70. These are the GB-3 manifest's own CUDA and compute-capability terms.
- Only 12 and 3 offers, respectively, also pass the controller's bandwidth and storage filter.

**PaliGemma class, ≥ 24 GB.** These are the five cheapest by $/h, plus the cheapest offer of each GPU named in the brief. Est. $/job = GPU+storage $/h x billed time, plus storage during 10 min of loading, plus bandwidth.

| offer | GPU | $/h (incl. storage) | storage $/h | dlperf | reliability | inet_down Mb/s | bandwidth $/GB down/up | host RAM | billed min | est. $/job |
|---|---|---|---|---|---|---|---|---|---|---|
| 58721440 (PL) | RTX 3090 | 0.2019 | 0.0139 | 44.6 | 0.9954 | 902 | 0.0013/0.0013 | 16 GB | 32.8 | **0.13** |
| 38666250 (BG) | RTX 3090 | 0.2146 | 0.0093 | 44.4 | 0.9854 | 1457 | 0.0026/0.0039 | 27 GB | 32.8 | 0.16 |
| 34387008 (TW) | RTX 3090 | 0.2206 | 0.0139 | 44.4 | 0.9967 | 916 | 0.0020/0.0020 | 31 GB | 32.8 | 0.15 |
| 44743860 (CN) | RTX 3090 | 0.2272 | 0.0139 | 44.4 | 0.9914 | 588 | 0.0026/0.0039 | 31 GB | 32.8 | 0.17 |
| 55816690 (AR) | RTX 3090 | 0.2299 | 0.0139 | 38.9 | 0.9845 | 928 | 0.0130/0.0130 | 31 GB | 32.8 | 0.33 |
| **54489629 (PL)** | **RTX 4090** | 0.3785 | 0.0185 | 98.5 | 0.9977 | 1499 | 0.0026/0.0052 | 31 GB | 17.2 | **0.15** |
| 56917566 (US-CA) | RTX 5090 | 0.5072 | 0.0139 | 183.5 | 0.9854 | 990 | 0.0026/0.0039 | 55 GB | 14.7 | 0.17 |
| 51222099 (RO) | RTX A6000 | 0.4498 | 0.0231 | 54.5 | 0.9930 | 772 | 0.0053/0.0067 | 47 GB | 18.0 | 0.22 |
| 29269494 (US-IN) | A40 (passes controller filter) | 0.4893 | 0.0093 | 44.0 | 0.9981 | 834 | 0/0 | 63 GB | 18.4 | 0.15 |
| 56042640 (US-CA) | A100 PCIe 40 GB | 0.4185 | 0.0185 | 94.6 | 0.9886 | 550 | 0.0052/0.0052 | 94 GB | 11.7 | 0.16 |
| 50943246 (US-NY) | A100 SXM4 40 GB | 0.6759 | 0.0093 | 92.3 | 0.9965 | 753 | 0.0027/0.0027 | 31 GB | 11.7 | 0.17 |
| 54298445 (TW) | L40S | 0.7426 | 0.0093 | 93.6 | 0.9921 | 575 | 0.0091/0.0130 | 252 GB | 10.8 | 0.28 |
| 58733959 / 57077516 | H100 NVL / PCIe | 3.3072 / 3.3906 | 0.0139 / 0.0637 | 347.7 / 255.4 | 0.9879 / 0.9966 | 32934 / 2642 | 0/0.10, 0.04/0.04 | — | ratio unknown | — |

The cheapest offer (3090, $0.13) has 16 GB of host RAM against an 11.7 GB fp32 checkpoint. The 4090 offer costs about the same ($0.15), finishes in half the billed time and has 31 GB, so it is the pick.

**14B class, ≥ 48 GB.** These are the five cheapest plus the named GPUs. Billed time = net probe + smoke 8.7 + fixed 8.2 + forwards. The forwards are 30.8 min on an A6000 at 2048 tokens, scaled by dense BF16.

| offer | GPU | $/h (incl. storage) | storage $/h | dlperf | reliability | inet_down | bandwidth $/GB | billed min | est. $/job |
|---|---|---|---|---|---|---|---|---|---|
| 57898286 (CN) | CMP 170HX (listed 64 GB) | 0.3528 | 0.0194 | 84.0 | 0.9870 | 757 | 0.0117/0.0013 | ratio unknown | — |
| **21004760 (US-KS)** | **RTX A6000** (passes controller filter) | 0.4194 | 0.0194 | 37.4 | 0.9936 | 922 | 0/0 | 47.8 | **0.34** |
| 58420578 (CA) | CMP 170HX | 0.4450 | 0.0583 | 74.1 | 0.9937 | 1045 | 0.0104/0.0104 | ratio unknown | — |
| 51222014 (RO) | RTX A6000 | 0.4857 | 0.0324 | 54.5 | 0.9913 | 835 | 0.0053/0.0067 | 47.8 | 0.54 |
| 52702105 (RO) | RTX A6000 | 0.5124 | 0.0324 | 54.5 | 0.9953 | 795 | 0.0053/0.0067 | 47.8 | 0.56 |
| 57147107 (CN) | RTX 4090 48 GB (not a vendor SKU; 4090 rate assumed) | 0.5315 | 0.0648 | 125.7 | 0.9894 | 5836 | 0.0391/0.0391 | 45.9 | 1.51 |
| 56268723 (ZA) | L40S | 0.9059 | 0.0259 | 105.2 | 0.9968 | 2587 | 0.0400/0.0400 | 30.2 | 1.58 |
| 57072745 (FR) | A100 SXM4 80 GB | 0.9661 | 0.0194 | 128.7 | 0.9920 | 811 | 0.0026/0.0039 | 32.3 | 0.60 |
| 45716572 (GB) | A100 PCIe 80 GB | 1.0194 | 0.0194 | 126.9 | 0.9930 | 8710 | 0.0026/0.0039 | 32.3 | 0.63 |
| 58733959 / 57077516 | H100 NVL / PCIe | 3.3128 / 3.4161 | 0.0194 / 0.0892 | 347.7 / 255.4 | — | — | — | ratio unknown | — |

On bandwidth-charging hosts, the 27.6 GB image pull costs more than the GPU. The cheapest A6000 needs no datasheet scaling: GB-3's measured rate was taken on an RTX A6000.

## Modal

The repo has Modal apps (`infra/modal_pg.py` and 26 `infra/modal_*.py` files, last touched May–June 2026). It has volumes such as `pg-hf-cache` and a `hf-token` secret (`infra/modal_pg.py:74-87`). None of them wraps `gutenberg_gb1` or `v1_ablation`.

Prices are from https://modal.com/pricing (per second → per hour):

| GPU | per hour |
|---|---|
| L4 | $0.000222/s = $0.799/h |
| A10 | $0.000306/s = $1.102/h |
| L40S | $0.000542/s = $1.951/h |
| A100 40 GB | $0.000583/s = $2.099/h |
| A100 80 GB | $0.000694/s = $2.498/h |
| H100 | $0.001097/s = $3.949/h |

- CPU is $0.0000131 per physical core per second. Memory is $0.00000222 per GiB per second. I assumed 2 cores and 16 GiB (PaliGemma) or 32 GiB (14B), which adds $0.22–0.31/h.
- Starter includes $30/month of free credit.
- Non-preemptible execution costs 3x. Region pinning costs 1.15–1.75x.

Billed time uses the same method as AWS, minus EC2 boot. For the 14B it adds a 29.5 GB weight fetch at 220 MB/s.

| job | Modal estimate |
|---|---|
| PaliGemma | L4 21.4 min $0.37; L40S 10.7 min $0.39; A10 20.9 min $0.46 (A10 BF16 125 dense, NVIDIA A10 page); A100-40 $0.45; H100 $0.51 |
| 14B | L40S 23.6 min $0.91; H100 15.2 min $1.09; A100-80 25.7 min $1.22 |

All of these fit inside the $30/month credit. Each one needs a new Modal function.

## AWS table (unchanged from the first pass)

Estimates use 2048-token windows. Spot cannot launch today: both Spot quotas are 0.

| instance | GPU | VRAM (MiB) | fits 3B / 14B | $/h on-demand | $/h spot median | est. wall-clock | est. $/job on-demand | est. $/job spot | quota ok | launcher supports |
|---|---|---|---|---|---|---|---|---|---|---|
| **g6.xlarge** | L4 | 22888 | yes / no | 0.8048 | 0.5309 | 3B 22.9 min [18.4–27.4] | **0.31** [0.25–0.37] | 0.20 | on-demand yes (4 of 32 G vCPU); spot no | yes; on-demand only |
| g6.2xlarge | L4 | 22888 | yes / no | 0.9776 | 0.8936 | 3B 22.9 min | 0.37 | 0.34 | on-demand yes; spot no | yes; on-demand only |
| g6e.xlarge | L40S | 45776 | yes / yes | 1.861 | 1.8142 | 3B 12.2; 14B 25.1 (up to 39.3) min | 3B 0.38; both 1.16 | 3B 0.37; both 1.13 | on-demand yes; spot no | yes; on-demand only |
| g6e.2xlarge | L40S | 45776 | yes / yes | 2.24208 | 2.1883 | as g6e.xlarge | 3B 0.46; both 1.39 | 3B 0.44; both 1.36 | on-demand yes; spot no | yes (config default) |
| g5.xlarge | A10G | 22888 | yes / no | 1.006 | 0.5431 | 3B ≥ 12.2 (A10G ratio unknown) | ≥ 0.20 (lower bound) | ≥ 0.11 | on-demand yes; spot no | yes; on-demand only |
| g5.2xlarge | A10G | 22888 | yes / no | 1.212 | 0.7030 | 3B ≥ 12.2 | ≥ 0.25 (lower bound) | ≥ 0.14 | on-demand yes; spot no | yes; on-demand only |
| g6f.4xlarge | half an L4 | 11444 | 512-token only / no | 0.95 | 0.4859 | unknown | — | — | on-demand yes | no: AMI base does not list G6f |
| g7.2xlarge | RTX PRO 4500 | 32768 | yes / no | 2.52 | 0.5976 | 3B 11.6–16.4 | 0.49–0.69 | 0.12–0.16 | on-demand yes | no: AMI base does not list G7 |
| g7e.2xlarge | RTX PRO Server 6000 | 98304 | yes / yes | 3.36312 | 2.8841 | 3B 8.7–10.7; 14B 16.7–21.5 | 3B 0.49–0.60; both 1.43–1.80 | both 1.22–1.55 | on-demand yes | no: AMI base does not list G7e |
| p4d.24xlarge | 8x A100 | 40960 each | yes / tight | 21.957642 | 16.9473 | 3B 13.1 | 4.78 | 3.69 | on-demand yes (96 of 128 P vCPU) | AMI yes; on-demand only |
| p5.4xlarge | H100 | 81920 | yes / yes | 6.88 | 4.6722 | 3B 8.8; 14B 16.7 | 3B 1.01; both 2.93 | both 1.99 | on-demand yes | AMI yes; house rule "never p5/p4de" (OPERATIONS.md:13) |
| p5.48xlarge | 8x H100 | 81920 each | yes / yes | 55.04 | 32.7797 | 3B 8.8; 14B 16.7 | 3B 8.07; both 23.4 | both 13.9 | no: 192 vCPU > 128 P quota | AMI yes; house rule no |

Among AWS types, g6.xlarge is cheapest for PaliGemma. It stays cheapest unless the per-launch overhead falls below 2.8 min, or unless an A10G turns out at least 1.39x faster than an L4 on this job.

Spot on AWS is not worth it:
- Both Spot quotas are 0.
- `pg` sends no `InstanceMarketOptions` (`pg.py:114-131`).
- The saving would be about $0.11.
- GB-1 writes all its outputs after the last arm (`gutenberg_gb1.py:317-329`), so an interruption loses the whole run.

Launch shape for case (a), report only: `--type g6.xlarge,g6.2xlarge,g6e.xlarge --weights models--google--paligemma-3b-pt-224 --budget-min 60`, with a fresh `--s3-prefix`.

## How the estimates were built

**Banked throughput, PaliGemma (GB-1, on pg).** GB-1's own artifacts give the timing:
- the launch stamp is 2026-08-19T22:40:40Z (`gutenberg_gb1_verdict.json` → `provenance.code.stamped_utc`);
- `s3 ls results/gutenberg_gb1_v2/` gives arm shares at 22:47:30Z, the verdict at 22:49:06Z and STATUS at 22:49:11Z.

From launch to STATUS took 8.5 min. Between the arm-shares and verdict files, 21 ablation passes x 98 windows = 2058 forwards ran in 66–126 s, or 32–61 ms per window (midpoint 46.6 ms). The whole job is 2220 forwards (22 passes x 98 + 2 x 32; `gutenberg_gb1.py:202-298`). That makes 1.2–2.3 min of forwards and 6.3–7.3 min of other overhead.

The GPU was not recorded. The launch list was `g6e.2xlarge,g6.2xlarge,g5.2xlarge` (`gutenberg_gb1.py:17`). The measured 85 TFLOPS effective rate is 70% of L4's dense peak and 23% of L40S's, so I take L40S as the host. If it was an L4, the AWS choice does not change.

**Banked throughput, 14B (GB-3, on vast).** GB-3 ran on instance 48159025, an RTX A6000. Billing was 0.388 GPU-h x $0.4667 = $0.181, plus $0.008 storage (`gutenberg_spend.json`). Both cells took 1445 s (journal line 371). The `live_out` timestamps give the split:
- smoke cell: 8.7 min;
- full-cell fixed part: 8.2 min;
- forwards: 0.168 s per 512-token window at batch 4, which is 87 TFLOPS.

That gives 2612 forwards, 7.3 min, at 512 tokens.

**GB-2.** GB-2 was a CPU job (`gutenberg_gb2.py:12`), so it gives no GPU throughput.

**Token ratio, 2048 vs 512 tokens per window** (FLOPs from the shapes):
- PaliGemma: 3.13x. Shapes are from `infra/aws_pg/jobs/humboldt_a4.py:52-53` and `matrix_repo_facts.json`, plus the 256-token image prefix.
- Qwen2.5-14B: 4.21x, from the HF `config.json`.

**GPU ratios.** Dense BF16 with FP32 accumulate, from vendor sources (listed below). L40S/L4 = 2.99x and L40S/A6000 = 2.34x. A6000→L40S has a bandwidth-bound lower bound of 1.125x.

**Fixed overhead per launch.**
- AWS: the banked 6.3–7.3 min for PaliGemma. For the 14B: 1.5 min boot (`OPERATIONS.md:40,44`), a 29.54 GB S3 sync at 220 MB/s (`run_job.sh:156`), and 8.2 min fixed.
- vast and Modal: as stated in their sections.

**Memory.**
- PaliGemma peaks at about 12 GB at 2048 tokens (bf16 weights 5.85 GB).
- The 14B peaks at about 38.5 GB: 29.54 GB of weights (HF index), plus 48 fp32 Grams of 5120² (5.03 GB, `v1_ablation.py:194`), plus logits.

## Launcher facts (AWS `pg`)

- **Instance types.** Any type via `--type`, as a comma list (`infra/aws_pg/pg.py:676-678`, `:206-211`). The default is `["g6e.2xlarge","g6e.4xlarge"]` (`config.py:33`). The launcher tries 6 subnets and then lets EC2 choose the AZ (`pg.py:133-150`). It skips capacity, quota and unsupported errors (`pg.py:52`).
- **Market.** On-demand only (`pg.py:114-131`).
- **AMI.** `ami-0cee78ee4b1c24614` "pg-env-v1", x86_64 (`config.py:39`), with torch 2.12.0 cu130 (`bake_env.sh:24-25`). It is built from the DLAMI `ami-09343c2dd0ee54c92`, which supports G4dn, G5, G6, Gr6, G6e, P4d, P4de, P5, P5e, P5en and P6-B200. It does not support G6f, G7 or G7e.
- **Self-termination.** Three mechanisms:
  - On exit, the EXIT trap runs `shutdown -h now` (`run_job.sh:115-126`). Together with `InstanceInitiatedShutdownBehavior="terminate"` (`pg.py:119`), that terminates the instance.
  - The job runs under `timeout --signal=KILL ${BUDGET}s` (`run_job.sh:275`).
  - An EventBridge one-shot fires at budget + 600 s and calls `ec2:terminateInstances` (`pg.py:161-194`, `:44`).
- **Budget flags.** `--budget-min` (default 240; `pg.py:675`), `--weights`, `--no-weights`, `--detach`, `--s3-prefix`.
- **Skill file.** `~/.claude/skills/aws-pg/SKILL.md` does not exist. No `.claude/` directory was read.

## Sources

**AWS** (profile `fuelos`, region `us-east-1`, read-only):
- `ec2 describe-instance-types` (also with `--filters Name=instance-type,Values=g*,p*`).
- `pricing get-products` with instanceType / regionCode / Linux / Shared / preInstalledSw NA / capacitystatus Used. Results ($/h, SKU):

  | type | $/h | SKU |
  |---|---|---|
  | g6.xlarge | 0.8048 | TPKUC6XYSUQ3VFK2 |
  | g6.2xlarge | 0.9776 | XCA3J9EEM739PU6M |
  | g6e.xlarge | 1.861 | HEU7PA78QPB8SDYY |
  | g6e.2xlarge | 2.24208 | HK3A8PU2TSC6EKP6 |
  | g6e.4xlarge | 3.00424 | 3U53F5TK6GS3YXB4 |
  | g5.xlarge | 1.006 | 79BRGEEZC6TARVWJ |
  | g5.2xlarge | 1.212 | FX9TUYTJKEENVBSR |
  | g6f.4xlarge | 0.95 | S9JNF2DXAABXCF75 |
  | gr6.4xlarge | 1.5392 | KFB7CN4DZAHUQQUG |
  | g7.2xlarge | 2.52 | AYWXZA924NVEB7EA |
  | g7e.2xlarge | 3.36312 | BK8MHCCU2XZB5TNE |
  | p4d.24xlarge | 21.957642 | H7NGEAC6UEHNTKSJ |
  | p5.4xlarge | 6.88 | K9VKFEBARNNMVRXV |
  | p5.48xlarge | 55.04 | 3D4V8UAYEMB38GU2 |

- `ec2 describe-spot-price-history --product-descriptions "Linux/UNIX" --start-time 2026-10-31T23:46:53Z`: 315 records. Values are min / median / max in $/h:

  | type | min | median | max |
  |---|---|---|---|
  | g6.xlarge | 0.4670 | 0.5309 | 0.7867 |
  | g6.2xlarge | 0.8340 | 0.8936 | 0.9191 |
  | g6e.xlarge | 1.3273 | 1.8142 | 1.8191 |
  | g6e.2xlarge | 2.1869 | 2.1883 | 2.1932 |
  | g5.xlarge | 0.4889 | 0.5431 | 0.5700 |
  | g5.2xlarge | 0.5993 | 0.7030 | 1.1257 |
  | g6f.4xlarge | 0.3843 | 0.4859 | 0.5375 |
  | g7.2xlarge | 0.5843 | 0.5976 | 0.6117 |
  | g7e.2xlarge | 1.1425 | 2.8841 | 3.0033 |
  | p4d.24xlarge | 16.6785 | 16.9473 | 21.4630 |
  | p5.4xlarge | 3.8071 | 4.6722 | 4.6722 |
  | p5.48xlarge | 20.5973 | 32.7797 | 37.3777 |

- `service-quotas get-service-quota`:
  - `L-DB2E81BA` on-demand G = 32 vCPU
  - `L-3819A6DF` G Spot = 0
  - `L-417A185B` on-demand P = 128
  - `L-7212CCBC` P Spot = 0
- `ec2 describe-instance-type-offerings`; `ec2 describe-images`; `ec2 describe-instances` (none running).
- `ecr describe-images --repository-name shackleton`: `v1-14b` is 27,589,755,013 bytes and `mdl-v1` is 3,328,321,008 bytes.
- `s3 ls` of `weights/hf/hub/` (no Qwen2.5-14B) and of the GB-1, GB-2 and GB-3 result prefixes.

**vast.ai** (read-only): `vastai show user` (credit 30.5577, balance 0); `vastai search offers` with the two queries above.

**Modal:** https://modal.com/pricing (fetched 2026-11-01).

**Vendor datasheets** (dense BF16 TFLOPS, memory bandwidth):

| GPU | dense BF16 TFLOPS | bandwidth | source |
|---|---|---|---|
| L40S | 362.05 (733 sparse) | 864 GB/s | https://www.nvidia.com/en-us/data-center/l40s/ |
| L4 | 242 sparse, "one-half lower without sparsity" → 121 | 300 GB/s | https://www.nvidia.com/en-us/data-center/l4/ |
| RTX A6000 | 154.8 (309.6 sparse) | 768 GB/s | GA102 whitepaper Table 3, https://www.nvidia.com/content/PDF/nvidia-ampere-ga-102-gpu-architecture-whitepaper-v2.pdf; agrees with the A6000 datasheet's 309.7 sparse, https://www.nvidia.com/content/dam/en-zz/Solutions/products/workstations/nvidia-rtx-a6000-datasheet.pdf |
| A40 | 149.7 | 696 GB/s | same GA102 table |
| RTX 3090 | 71.2 (FP32 accumulate) | 936 GB/s | RTX Blackwell whitepaper Table 3, https://images.nvidia.com/aem-dam/Solutions/geforce/blackwell/nvidia-rtx-blackwell-gpu-architecture.pdf (footnote 2: sparse figures are "Effective TOPS / TFLOPS using the Sparsity Feature") |
| RTX 4090 | 165.2 | 1008 GB/s | same table |
| RTX 5090 | 209.5 | 1792 GB/s | same table |
| H100 SXM | 1,979 "with sparsity" → 989.5 | 3.35 TB/s | https://www.nvidia.com/en-us/data-center/h100/ |
| A100 (80 GB columns) | 312 | — | https://www.nvidia.com/en-us/data-center/a100/; the 40 GB parts are not on the page |
| A10 | 125 (250 sparse) | 600 GB/s | https://www.nvidia.com/en-us/data-center/products/a10-gpu/ |
| RTX PRO 6000 Blackwell Server | "1 PFLOP", no sparsity note | 1597 GB/s | https://www.nvidia.com/en-us/data-center/rtx-pro-6000-blackwell-server-edition/ |
| RTX PRO 4500 Blackwell Server | 406, no sparsity note | 800 GB/s | https://www.nvidia.com/en-us/data-center/rtx-pro-4500-blackwell-server-edition/ |
| A10G | no NVIDIA figure; AWS gives only "up to 250 TOPS" | — | https://aws.amazon.com/ec2/instance-types/g5/ |

**Qwen2.5-14B shapes and size:** https://huggingface.co/Qwen/Qwen2.5-14B/raw/main/config.json and `model.safetensors.index.json` (`total_size` 29,540,067,328).

## What I could not settle

1. **GB-1's original GPU type.** It is not in any artifact I was allowed to read. L40S is inferred from the 85 TFLOPS rate.
2. **Timing granularity.** The 30 s sync cadence leaves the PaliGemma per-window time uncertain by 1.9x.
3. **A10G (AWS g5) throughput.** There is no vendor figure, so g5 costs are lower bounds.
4. **Window length.** The banked runs used 512-token windows (`gutenberg_gb1.py:65`, `infra/vast/prepare_corpus.py:19`); 2048 is gemma-2b's hidden width. At 2048:
   - GB-1's frozen anchor band `(18, 28)` may fail (`gutenberg_gb1.py:36`);
   - the `98*2048` token assert (`:56`) was not checked;
   - the 14B corpus baked in `v1-14b` is 98x512, so a new corpus file and its delivery to the box are needed on every path.

   At 512, the vast 14B run is an exact repeat of the banked GB-3 cell.
5. **Missing code on the other paths.** The 14B on AWS has no pg job and its weights are not in the bucket. Modal has no function for either job.
6. **Box credentials on vast.** The mendeleev-box credentials cannot read the GB-1 or GB-3 inputs. Whether to grant those prefixes or copy the inputs is the user's call; it is an IAM change.
7. **The A6000 offer chosen for the 14B (21004760).** Its vast dlperf is 37.4, against 54.5 on other A6000 hosts. If its throughput is that much lower, the 14B costs up to about $0.49 instead of $0.34. The cheapest 3090 offer has only 16 GB of host RAM.
8. **Ephemeral vast offers.** All prices are as of 2026-11-02T00:00:46Z.
9. **Hub access on vast.** Wikitext comes from the HF hub on vast; `lifecycle.sh` syncs only weights. The lane scout recorded repeated hub timeouts on one host (`2026-09-05_vast_lane_scout.md:13`).
10. **Credit and budget figures.**
    - The repo's note of "≈ $5.7" vast credit (`TIERS.md:19`) disagrees with the live $30.56.
    - The watchdog's $30 ceiling counts realized plus open estimates. Two stale "open" rows sit in `mendeleev_spend.json`, and I did not check whether they count.
11. **Modal state.** Cold-start time and whether PaliGemma is still on the `pg-hf-cache` volume were not checked (no Modal calls made).
12. **Interruption rates.** Spot interruption on AWS is not measurable with the allowed calls and is moot at quota 0. vast host deaths at start were 2 of 7 in the August drills; that is a small sample.
13. **Host RAM on AWS.** Not verified for g6.xlarge (16 GiB) with the 11.7 GB fp32 PaliGemma checkpoint, or for g6e.xlarge (32 GiB) with the 29.5 GB 14B.
