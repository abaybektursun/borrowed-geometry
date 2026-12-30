"""Static config for the pg AWS launcher.

fuelos / us-east-1 are hardcoded by design: the fuelos profile has no default region,
so an accidental omission must fail loud rather than hit the wrong account/region.
"""

PROFILE = "fuelos"
REGION = "us-east-1"
ACCOUNT = "769063704696"

BUCKET = "pg-lineage-769063704696"
INSTANCE_PROFILE = "pg-instance-profile"
SCHEDULER_ROLE_ARN = "arn:aws:iam::769063704696:role/pg-scheduler-role"
SECURITY_GROUP = "sg-0ff9d83db750a5a32"

# default-VPC subnets by AZ; the launcher tries them in order on InsufficientInstanceCapacity.
SUBNETS = [
    "subnet-01b382fad3f60144b",  # us-east-1d
    "subnet-05cce85fb54f95bee",  # us-east-1b
    "subnet-05facf28bddb82218",  # us-east-1a
    "subnet-0dfd68be6bc2702a0",  # us-east-1c
    "subnet-04561d65e5e200ae5",  # us-east-1e
    "subnet-0f8f8a2f0d08df4b5",  # us-east-1f
]

# Instance-type PREFERENCE LIST (the launcher tries them in order, taking the first with
# capacity — see pg._launch). Each entry must have ENOUGH VRAM for the job; the launcher never
# silently drops to a smaller GPU. MENDELEEV (spec §11.1, D26): g6e.2xlarge (1×L40S 48 GB, 8 vCPU,
# 64 GB host RAM) so up to 4 run at once under the 32-vCPU G quota; g6e.4xlarge as the capacity
# fallback. g6e.xlarge is excluded (32 GB host RAM cannot hold two 8B copies); the old default
# g6e.8xlarge took the whole quota and p5.4xlarge hit a banned type. For ≥80GB jobs pass
# --type p5.4xlarge,p4de.24xlarge explicitly.
INSTANCE_TYPES = ["g6e.2xlarge", "g6e.4xlarge"]
INSTANCE_TYPE = INSTANCE_TYPES[0]   # back-compat single default
# Live-cost estimate for `pg ps`. None => show uptime only (verify the real rate, then set).
ONDEMAND_USD_PER_HR = None

# Filled in after the bake / seed steps (see bake_env.sh / seed_weights.sh):
AMI_ID = "ami-0cee78ee4b1c24614"  # pg-env-v1: py3.12 venv + torch 2.12+cu130 + pinned stack
# Weights live in S3 (3B model set in HF-cache layout) and are synced to local disk at launch.
# Chosen over an EBS snapshot: snapshot volumes lazy-load blocks from S3 on first read, and
# safetensors' random reads make that brutally slow (~60 min cold). A sequential `aws s3 sync`
# to local disk runs at network speed (~3 min) on ANY instance/AZ, and is fanout-safe.
WEIGHTS_S3_URI = "s3://pg-lineage-769063704696/weights/hf/"

# The env AMI's root is only 30GB (DLAMI default) — too small for the weights sync + scratch.
# Resize the root at launch; Ubuntu cloud-init growpart auto-expands the filesystem on boot.
ROOT_DEVICE = "/dev/sda1"
ROOT_GB = 200

# What pg.py's package_code ships to the instance, relative to the worktree root. A job argument naming any other repo
# file finds nothing there (results/bytegraft/explore/matched_1m_2, 2026-11-09); bg_launch.sh refuses one.
SHIPPED = ["infra", "configs", "scripts", "studies/lineage/cross-lineage/results/carrel_metrics.json",
           "studies/lineage/cross-lineage/results/carrel_tail_metrics.json",
           "studies/lineage/cross-lineage/results/broca_metrics.json",
           # 2026-11-04: the replications' job and library modules live under studies/reproductions/<claim>/code/
           "studies/reproductions/evilqwen/code", "studies/reproductions/alwayson/code",
           "studies/reproductions/instruments_e2/code",
           # 2026-12-01: U1 (Attribution-Faithfulness Circularity & Two-Site Basis Law)
           "studies/__init__.py",
           "studies/attribution_leakage",
           "studies/wave3_frontier/__init__.py",
           "studies/wave3_frontier/run_plato_basis_v2.py",
           "studies/keygraft/__init__.py",
           "studies/keygraft/lib",
           "studies/keygraft/dryrun.py",
           "studies/plato_babel/__init__.py",
           "studies/plato_babel/benchmarks_v2.py",
           "studies/plato_babel/run_plato_babel.py",
           "studies/rapid_probes/__init__.py",
           "studies/rapid_probes/curated_relay_benchmarks.py",
           "studies/rapid_probes/probe_plato_relay.py",
           "studies/scaleregime/__init__.py",
           "studies/scaleregime/lib",
           "studies/wave2_probes/__init__.py",
           "studies/wave2_probes/probe_rosetta_basis.py",
           # 2026-12-19: Borrowed Geometry Experiments 1, 2, 3, 4, 5, 6, 11, 12, 13, 14 & 15
           "studies/borrowed_geometry/lib",
           "studies/borrowed_geometry/experiments",
           "studies/borrowed_geometry/results/exp11a",
           "studies/borrowed_geometry/run_exp1.py",
           "studies/borrowed_geometry/run_exp2.py",
           "studies/borrowed_geometry/run_exp3.py",
           "studies/borrowed_geometry/run_exp4.py",
           "studies/borrowed_geometry/run_exp5.py",
           "studies/borrowed_geometry/run_exp6.py",
           "studies/borrowed_geometry/run_exp11a_aws.py",
           "studies/borrowed_geometry/run_exp11a_rollouts_aws.py",
           "studies/borrowed_geometry/run_exp11b_aws.py",
           "studies/borrowed_geometry/run_exp12_aws.py",
           "studies/borrowed_geometry/run_exp13_aws.py",
           "studies/borrowed_geometry/run_exp14_aws.py",
           "studies/borrowed_geometry/run_exp15a_aws.py",
           "studies/borrowed_geometry/run_exp15b_aws.py",
           "studies/borrowed_geometry/run_exp15c_aws.py",
           "studies/borrowed_geometry/run_exp16a_integers_aws.py",
           "studies/borrowed_geometry/run_exp16a_proteins_aws.py",
           "studies/borrowed_geometry/run_exp16a_english_aws.py",
           "studies/borrowed_geometry/run_exp16a_eval_aws.py",
           "studies/borrowed_geometry/run_exp16b_aws.py",
           # 2026-12-25: Phase V (Exp 17A, 17B, 17C) + Plate XV + bundled WikiText-2 data & historical Exp 16 metrics
           "studies/borrowed_geometry/data",
           "studies/borrowed_geometry/results/exp16a_eval/phase_transfer.json",
           "studies/borrowed_geometry/results/exp16b/ckpts",
           "studies/borrowed_geometry/report_exp17.py",
           "studies/borrowed_geometry/run_exp17a_aws.py",
           "studies/borrowed_geometry/run_exp17b_aws.py",
           "studies/borrowed_geometry/run_exp17b_pivot_aws.py",
           "studies/borrowed_geometry/run_exp17c_aws.py",
           "studies/borrowed_geometry/run_exp17e_aws.py",
    "studies/borrowed_geometry/run_exp17f_aws.py",
           "studies/borrowed_geometry/run_exp17k_aws.py",
           "studies/borrowed_geometry/run_exp17l_aws.py",
           "studies/borrowed_geometry/run_exp17m_aws.py",
           "studies/borrowed_geometry/run_exp17n_aws.py",
           "studies/borrowed_geometry/run_exp17o_aws.py",
           "studies/borrowed_geometry/run_exp17p_aws.py",
           "studies/borrowed_geometry/run_exp17q_aws.py",
           "studies/borrowed_geometry/run_exp17r_aws.py",
           "studies/borrowed_geometry/run_exp17s_aws.py",
           "studies/borrowed_geometry/run_exp17t_aws.py",
           "studies/borrowed_geometry/run_exp17u_aws.py",
           "studies/borrowed_geometry/run_exp17v_aws.py",
           "studies/borrowed_geometry/run_exp18a_aws.py",
           "studies/borrowed_geometry/run_exp18b_aws.py",
           "studies/borrowed_geometry/run_exp18c_aws.py",
           "studies/borrowed_geometry/run_exp18d_aws.py",
    "studies/borrowed_geometry/run_exp19a_aws.py",
    "studies/borrowed_geometry/run_exp19b_aws.py",
    "studies/borrowed_geometry/run_exp19c_aws.py",
    "studies/borrowed_geometry/run_exp19d_aws.py",
    "studies/borrowed_geometry/run_exp19e_aws.py",
    "studies/borrowed_geometry/run_exp20a_aws.py",
    "studies/borrowed_geometry/run_exp20b_aws.py",
           "studies/borrowed_geometry/run_plate15_preds_aws.py"]
