"""studies/next/pilot0 GPU loss check: three runs of pilot0/loss_check.py on one instance, in the README's order.

Inputs, uploaded before launch to s3://<bucket>/<PG_S3_PREFIX>/inputs/: loss_check.py, batch_60001/{tokens.npy,
meta.json}, batch_60000/{tokens.npy,meta.json}. The checkpoint allenai/Olmo-3-1025-7B @ stage1-step60000 is
downloaded in-job from the HF hub (the bucket holds no OLMo weights). Runs:
  1. batch_60001, eager, target 2.1240015029907227 (W&B step 60,001)
  2. batch_60001, sdpa,  same target
  3. batch_60000, sdpa,  target 2.083585500717163  (W&B step 60,000)
Each run writes out/batch_<s>/loss_check_<attn>.json, rewritten every 16 rows. This parent is the only writer of
out/metrics.json, rewritten every 10 s while a run is in flight. A non-zero child exit raises.

  ./infra/aws_pg/pg run infra.aws_pg.jobs.next_pilot0_loss --no-weights --type g6e.2xlarge \\
      --s3-prefix results/next_pilot0/<attempt> --budget-min 55 [--args " --runs 2,3"]
"""
import argparse
import json
import os
import pathlib
import subprocess
import sys
import time
import urllib.request

BUCKET = "pg-lineage-769063704696"
REPO = "allenai/Olmo-3-1025-7B"
REVISION = "stage1-step60000"
SD = 0.0248
RUNS = (("batch_60001", "eager", 2.1240015029907227),
        ("batch_60001", "sdpa", 2.1240015029907227),
        ("batch_60000", "sdpa", 2.083585500717163))


def imds(path):
    req = urllib.request.Request("http://169.254.169.254/latest/api/token", method="PUT",
                                 headers={"X-aws-ec2-metadata-token-ttl-seconds": "300"})
    tok = urllib.request.urlopen(req, timeout=5).read().decode()
    req = urllib.request.Request(f"http://169.254.169.254/latest/meta-data/{path}",
                                 headers={"X-aws-ec2-metadata-token": tok})
    return urllib.request.urlopen(req, timeout=5).read().decode()


def write_metrics(out, state):
    state["utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    tmp = out / "metrics.json.tmp"
    tmp.write_text(json.dumps(state, indent=1))
    os.replace(tmp, out / "metrics.json")


def read_progress(run, path):
    if path.exists():
        r = json.loads(path.read_text())
        run.update(rows_done=r["rows_done"], mean_ce_so_far=r["mean_ce"], complete=r["complete"])


def run_all(script, in_dir, out, state, instance_type, runs=RUNS, poll_s=10):
    for name, attn, target in runs:
        rel = f"{name}/loss_check_{attn}.json"
        run = {"run": rel, "attn": attn, "target": target, "status": "running", "rows_done": 0,
               "mean_ce_so_far": None, "complete": False, "seconds": 0.0}
        state["runs"].append(run)
        cmd = [sys.executable, str(script), "--tokens", str(in_dir / name / "tokens.npy"), "--revision", REVISION,
               "--target", repr(target), "--sd", repr(SD), "--attn", attn, "--out", str(out / rel),
               "--instance-type", instance_type]
        print("$", " ".join(cmd), flush=True)
        t0 = time.time()
        p = subprocess.Popen(cmd)
        while p.poll() is None:
            read_progress(run, out / rel)
            run["seconds"] = round(time.time() - t0, 1)
            write_metrics(out, state)
            time.sleep(poll_s)
        read_progress(run, out / rel)
        run["seconds"] = round(time.time() - t0, 1)
        run["status"] = "done" if p.returncode == 0 and run["complete"] else f"failed rc={p.returncode}"
        write_metrics(out, state)
        if run["status"] != "done":
            raise RuntimeError(f"{rel}: {run['status']}, complete={run['complete']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--runs", default="1,2,3", help="1-based indices into RUNS, run in the given order")
    a = ap.parse_args()
    runs = [RUNS[int(i) - 1] for i in a.runs.split(",")]
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    prefix = os.environ["PG_S3_PREFIX"]

    from infra.pg.diff_harvest import hf_online_setup
    hf_online_setup()  # HF token from SSM + online mode, before any huggingface import
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")  # the house setting (reference_hf_xet_wedge)
    import torch
    import transformers
    from huggingface_hub import snapshot_download
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING_NAMES
    assert "olmo3" in CONFIG_MAPPING_NAMES, f"transformers {transformers.__version__} does not register olmo3"
    assert torch.cuda.is_available(), "no CUDA on this instance"

    state = {"instance_id": imds("instance-id"), "instance_type": imds("instance-type"),
             "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
             "transformers": transformers.__version__, "s3_prefix": prefix, "stage": "inputs", "runs": []}
    write_metrics(out, state)

    in_dir = pathlib.Path("/work/in")
    subprocess.run(["aws", "s3", "cp", f"s3://{BUCKET}/{prefix}/inputs/", str(in_dir), "--recursive",
                    "--region", "us-east-1"], check=True)
    for name, _, _ in runs:
        assert (in_dir / name / "tokens.npy").stat().st_size == 16777344, name
        assert (in_dir / name / "meta.json").exists(), name

    state["stage"] = "download"
    write_metrics(out, state)
    t0 = time.time()
    snap = snapshot_download(REPO, revision=REVISION, allow_patterns=["*.json", "*.safetensors", "*.txt"],
                             max_workers=8)
    snap_bytes = sum(f.stat().st_size for f in pathlib.Path(snap).rglob("*") if f.is_file())
    state.update(stage="runs", download_seconds=round(time.time() - t0, 1), download_bytes=snap_bytes,
                 snapshot=str(snap))
    print(f"downloaded {snap_bytes:,} B in {state['download_seconds']} s -> {snap}", flush=True)
    write_metrics(out, state)

    state["runs_requested"] = a.runs
    run_all(in_dir / "loss_check.py", in_dir, out, state, state["instance_type"], runs)
    state["stage"] = "complete"
    write_metrics(out, state)


if __name__ == "__main__":
    main()
