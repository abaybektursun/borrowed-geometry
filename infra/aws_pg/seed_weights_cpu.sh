#!/usr/bin/env bash
# CPU weights seed (EC2 user-data, runs as root on Amazon Linux 2023 arm64).
#
# WHY CPU: seeding is download-then-upload; it needs no GPU. The GPU path (seed_weights.sh,
# g5.xlarge) eats the 32-vCPU G quota that the science jobs fill completely, so it kept getting
# skipped. This runs on the Standard/on-demand quota instead and costs the science lane nothing.
#
# WHY m7g.medium: the account's Standard on-demand quota is 1 vCPU (verified 2026-09-03, NOT the
# 16 that was assumed; an increase request is a support case, not auto-approved). m7g.medium is
# the only shape that fits: 1 vCPU, 4 GiB, "up to 12.5 Gigabit" network, 1250 MB/s EBS. The
# alternatives at 1 vCPU are t2.* (burstable, "Low to Moderate" network) which would be far slower.
#
# Root volume is sized at launch (300G gp3) and cloud-init growpart expands it, so there is no
# separate scratch BDM + mkfs step. Syncs to S3 AFTER EACH REPO so a mid-run failure banks
# everything already finished. Self-terminates via the EXIT trap +
# InstanceInitiatedShutdownBehavior=terminate; an EventBridge reaper is the AWS-side backstop.
exec > /var/log/pg-seed.log 2>&1
B=pg-lineage-769063704696
up() { aws s3 cp /var/log/pg-seed.log s3://$B/seed/seed.log --region us-east-1; }
trap 'up; shutdown -h now' EXIT
set -ex

# stream the log to S3 every 30s so progress is visible mid-run.
( while true; do aws s3 cp /var/log/pg-seed.log s3://$B/seed/seed.log --region us-east-1 >/dev/null 2>&1; sleep 30; done ) &

df -h /
dnf install -y python3.11 python3.11-pip
python3.11 -m venv /opt/pg/venv
/opt/pg/venv/bin/pip install --upgrade pip
/opt/pg/venv/bin/pip install huggingface_hub

mkdir -p /opt/pg/hf
# huggingface_hub >=1.x ignores HF_HUB_ENABLE_HF_TRANSFER (deprecated, warns) and transfers via
# Xet; HF_XET_HIGH_PERFORMANCE is the live knob. Measured 2026-09-03 on this 1-vCPU box: ~500
# MiB/s down and up, 8 repos (72 GB) in ~50 min.
export HF_HOME=/opt/pg/hf HF_XET_HIGH_PERFORMANCE=1
export HF_TOKEN=$(aws ssm get-parameter --name /pg-lineage/hf-token --with-decryption \
                  --region us-east-1 --query Parameter.Value --output text)

cat > /opt/pg/fetch.py <<'PY'
import sys
from huggingface_hub import snapshot_download
# Format duplicates only. Verified per-repo against the HF API (2026-09-03): every repo below has
# a COMPLETE safetensors set + index; the only non-safetensors weights are google/gemma-2b's
# gemma-2b.gguf (10.03 GB, llama.cpp artifact) and zephyr-7b-beta's pytorch_model-*.bin (14.48 GB,
# byte-for-byte the same weights as its safetensors). Nothing transformers loads is dropped.
IGNORE = ["*.gguf", "*.bin", "*.pth", "*.h5", "*.msgpack", "*.onnx", "*.onnx_data"]
print("downloading", sys.argv[1], "->", snapshot_download(sys.argv[1], ignore_patterns=IGNORE))
PY

# Priority first (gemma-2b + paligemma-3b-pt-224 unblock the row-1a pack), then smallest-first.
REPOS="google/gemma-2b
google/paligemma-3b-pt-224
google/gemma-1.1-2b-it
google/gemma-2-2b-it
Qwen/Qwen3-4B-Base
Qwen/Qwen3-4B-Instruct-2507
cais/Zephyr_RMU
HuggingFaceH4/zephyr-7b-beta"

for r in $REPOS; do
  /opt/pg/venv/bin/python /opt/pg/fetch.py "$r"
  du -sh /opt/pg/hf
  df -h /
  aws s3 sync /opt/pg/hf/ s3://$B/weights/hf/ --region us-east-1
  echo "SEEDED $r"
done
echo "SEED_OK"

# ---- blobs/ redundancy probe (measurement only; changes no layout) --------------------------
# `aws s3 sync` dereferences the HF cache's symlinks, so blobs/ and snapshots/ each hold a full
# copy and every model costs ~2x on S3 and ~2x per-job sync. Restore ONE model with blobs/
# excluded and ask huggingface_hub to resolve it offline — the exact path transformers uses.
mkdir -p /opt/pg/noblob
aws s3 sync s3://$B/weights/hf/ /opt/pg/noblob/ --region us-east-1 \
  --exclude '*' --include 'hub/models--google--gemma-1.1-2b-it/*' --exclude '*blobs/*'
du -sh /opt/pg/noblob
HF_HOME=/opt/pg/noblob HF_HUB_OFFLINE=1 /opt/pg/venv/bin/python - <<'PY'
import json, os, struct
from huggingface_hub import snapshot_download
p = snapshot_download("google/gemma-1.1-2b-it", local_files_only=True)
print("NOBLOB resolved:", p)
print("NOBLOB files:", sorted(os.listdir(p)))
# Parse the safetensors header directly — no numpy/torch on this box (the 2026-09-03 run died
# here on `safe_open(framework="np")`, after the seed itself had already succeeded).
st = sorted(f for f in os.listdir(p) if f.endswith(".safetensors"))[0]
with open(os.path.join(p, st), "rb") as f:
    n = struct.unpack("<Q", f.read(8))[0]
    hdr = json.loads(f.read(n))
ks = [k for k in hdr if k != "__metadata__"]
print("NOBLOB safetensors ok:", st, len(ks), "tensors, first:", ks[0])
print("NOBLOB_LOADS_OK")
PY
# ---------------------------------------------------------------------------------------------

du -sh /opt/pg/hf
date -u > /tmp/DONE
aws s3 cp /tmp/DONE s3://$B/seed/DONE --region us-east-1
up
