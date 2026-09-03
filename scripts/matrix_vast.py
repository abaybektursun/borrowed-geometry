"""MENDELEEV Vast lane: turn a roster pack into a Vast manifest and rent it, so the Vast lane runs the
SAME job modules as the AWS lane through `infra/vast/cells/mdl_job.py`.

  python scripts/matrix_vast.py plan  --session S3 --pack 1a_beh+1a_graft
  python scripts/matrix_vast.py rent  --session S3 --pack 1a_beh+1a_graft [--offer ID] [--bid X]
  python scripts/matrix_vast.py status

Every generated manifest carries the mandatory `watch` bounds (the controller refuses one without them),
`weights_mode: download` (models come from the hub in-run; nothing is baked), and the smoke cell first.
The image is the pinned MENDELEEV image. Spend is bounded by `infra/vast/budget.json`."""
import argparse
import json
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import matrix_launch as ML  # noqa: E402

MANIFESTS = ROOT / "infra/vast/manifests"
# Where the Vast lane REALLY banks a cell. The harness is namespaced by infra/vast/program.json, and
# `lifecycle.sh` hands run_cells.py --s3 "$S3_BASE/${PROGRAM}_${RENTAL}", which uploads each cell's files
# to `<that>/cells/<cell id>/` (run_cells.py). Verified by listing the bucket 2026-09-03:
#   results/mdl/mendeleev_mdl_S1_2_beh/...   <- {s3_results}/{program}_{rental}
# There is no `out/` segment on this lane; `attempts/<n>/` holds RENTAL-level markers a respawn moved
# aside (watchdog.archive_attempt), never a cell path, so the pull side resolves it by listing.
VAST_CFG = json.loads((ROOT / "infra/vast/program.json").read_text())
_VAST_BUCKET, VAST_PREFIX = VAST_CFG["s3_results"][len("s3://"):].split("/", 1)
assert _VAST_BUCKET == ML.BUCKET, f"vast s3_results bucket {_VAST_BUCKET} != {ML.BUCKET}"
IMAGE = "769063704696.dkr.ecr.us-east-1.amazonaws.com/shackleton:mdl-v1"
# one hardware class for the whole Vast lane (spec confound 27): Hopper 80 GB
# Hopper ONLY (compute_cap 900-999): >=800 admits Ampere, which fails lifecycle.sh's
# expected_gpu assert at boot and would break the one-hardware-class rule (confound 27).
GPU_Q = "gpu_ram>=79 num_gpus=1 compute_cap>=900 compute_cap<1000 cuda_vers>=12.4"


def build_manifest(session: str, pack: str, roster: dict) -> pathlib.Path:
    g = ML.groups_for(roster, session)
    gids = [x for x in pack.split("+") if x in g]
    assert gids, f"no unrun cells for {session} {pack}"
    cells = [{"id": "smoke", "module": "infra.vast.cells.mdl_job",
              "job": g[gids[0]]["module"], "args": g[gids[0]]["args"] + " --smoke"}]
    for gid in gids:
        e = g[gid]
        args = e["args"]
        assert "{beh_prefix}" not in args, f"{gid} needs a behaviour artifact; run it on the lane that has one"
        cells.append({"id": gid, "module": "infra.vast.cells.mdl_job", "job": e["module"], "args": args})
    name = f"mdl_{session}_{pack.replace('+', '_')}"
    m = {"rental": name, "session": session, "cell_id": ",".join(gids), "image": IMAGE, "disk": 120,
         "gpu_query": GPU_Q, "expected_gpu": "H100", "bound": "compute", "weights_mode": "download",
         "env": {"HF_ONLINE": "1", "HF_HUB_DISABLE_XET": "1"},
         "_comment": (f"MENDELEEV {session} pack {pack}. Same job modules as the AWS lane via the mdl_job "
                      "shim. Hopper-only so the Vast lane is one hardware class (confound 27); the dose-0 "
                      "identity check measures any cross-lane drift. Smoke cell first: it must bank "
                      "metrics.json and exit 0 before the real cells run."),
         "cells": cells,
         "watch": {"max_billed_h": 3, "load_backstop_min": 30, "progress_stall_min": 45,
                   "progress_kill_min": 240}}
    p = MANIFESTS / f"{name}.json"
    p.write_text(json.dumps(m, indent=2) + "\n")
    return p


def controller(*args):
    return subprocess.run([sys.executable, str(ROOT / "infra/vast/controller.py")] + list(args),
                          capture_output=True, text=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["plan", "rent", "status"])
    ap.add_argument("--session"); ap.add_argument("--pack")
    ap.add_argument("--offer"); ap.add_argument("--bid")
    a = ap.parse_args()
    if a.cmd == "status":
        print(controller("ledger").stdout[-2000:]); return
    roster = json.loads(ML.ROSTER.read_text())
    p = build_manifest(a.session, a.pack, roster)
    print("manifest:", p)
    if a.cmd == "plan":
        r = controller("plan", str(p)); print(r.stdout[-2500:] or r.stderr[-1200:]); return
    args = ["rent", str(p)] + ([a.offer] if a.offer else []) + (["--bid", a.bid] if a.bid else [])
    r = controller(*args)
    print(r.stdout[-2500:] or r.stderr[-1500:])
    if r.returncode == 0:
        g = ML.groups_for(roster, a.session)
        for gid in [x for x in a.pack.split("+") if x in g]:
            for c in roster["cells"]:
                if c["id"] in g[gid]["cells"]:
                    c["status"] = "RUNNING"; c["lane"] = "vast"
                    c["artifact"] = f"{VAST_PREFIX}/{VAST_CFG['program']}_{p.stem}/cells/{gid}"
                    c["handle"] = f"vast:{p.stem}"; c["group"] = gid
        ML.save(roster)
        print("roster updated for", a.pack)


if __name__ == "__main__":
    main()
