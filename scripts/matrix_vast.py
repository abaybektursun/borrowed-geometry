"""MENDELEEV Vast lane: turn a roster pack into a Vast manifest and rent it, so the Vast lane runs the
SAME job modules as the AWS lane through `infra/vast/cells/mdl_job.py`.

  python scripts/matrix_vast.py plan  --session S3 --pack 1a_beh+1a_graft
  python scripts/matrix_vast.py rent  --session S3 --pack 1a_beh+1a_graft [--offer ID] [--bid X]
  python scripts/matrix_vast.py status

Every generated manifest carries the mandatory `watch` bounds (the controller refuses one without them),
`weights_mode: s3` for every model our own S3 weight cache holds (the rest fall back to the hub in-run;
nothing is baked — see `weights_plan`), and the smoke cell first.
The image is the pinned MENDELEEV image. Spend is bounded by `infra/vast/budget.json`."""
import argparse
import json
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from infra.pg import matrix_models as MM  # noqa: E402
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
# Our own paid-for HF weight cache. The AWS lane syncs from it in ~2 min (infra/aws_pg/run_job.sh);
# the Vast lane could not until the scoped IAM user `mendeleev-box` was granted read on
# weights/hf/* (infra/vast/iam/mendeleev_box_policy.json, 2026-09-03). Two rentals died on the hub
# path that day — one net-probed at 7.4 MB/s, one burned 34 min at 0% GPU for $1.45 and zero cells.
WEIGHTS_S3 = f"s3://{ML.BUCKET}/weights/hf/"


def cache_dir(repo: str) -> str:
    """HF hub-cache directory name for a repo id (`google/gemma-2-2b` -> `models--google--gemma-2-2b`)."""
    return "models--" + repo.replace("/", "--")


def cached_dirs() -> set:
    """What the weight cache ACTUALLY holds, listed at plan time.

    `matrix_models.ROWS[...]["s3_cached"]` is a hand-maintained flag; the bucket is the artifact. A
    repo counts as cached only if the listing shows it, so a stale flag can only ever cost us a hub
    download, never a rental that boots expecting weights that are not there."""
    r = subprocess.run(["aws", "s3", "ls", f"{WEIGHTS_S3}hub/", "--profile", "fuelos",
                        "--region", "us-east-1"], capture_output=True, text=True)
    assert r.returncode == 0, f"cannot list the weight cache: {r.stderr.strip()[:300]}"
    return {ln.split("PRE ", 1)[1].rstrip("/") for ln in r.stdout.splitlines() if " PRE " in ln}


def weights_plan(rows) -> dict:
    """Manifest weight fields for the repos these rows need: cached ones from S3, the rest from the hub.

    Per-model, not all-or-nothing — a pack whose row needs one cached and one uncached repo still
    saves the cached one. With nothing cached we keep `download`, i.e. today's behaviour exactly."""
    repos = sorted({r for row in rows for r in MM.row_repos(row)})
    have = cached_dirs()
    from_s3 = [cache_dir(r) for r in repos if cache_dir(r) in have]
    from_hub = [cache_dir(r) for r in repos if cache_dir(r) not in have]
    flagged = {cache_dir(r) for row in rows for r, v in MM.ROWS[row]["s3_cached"].items() if v}
    stale = sorted(flagged - set(from_s3))
    assert not stale, f"ROWS.s3_cached claims {stale} but the bucket listing does not — fix the flag"
    if not from_s3:
        return {"weights_mode": "download", "weights_hub_models": ",".join(from_hub)}
    return {"weights_mode": "s3", "weights_s3_base": WEIGHTS_S3,
            "weights_s3_models": ",".join(from_s3), "weights_hub_models": ",".join(from_hub)}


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
    w = weights_plan(sorted({g[gid]["row"] for gid in gids}))
    m = {"rental": name, "session": session, "cell_id": ",".join(gids), "image": IMAGE, "disk": 120,
         "gpu_query": GPU_Q, "expected_gpu": "H100", "bound": "compute", **w,
         "env": {"HF_ONLINE": "1", "HF_HUB_DISABLE_XET": "1"},
         "_comment": (f"MENDELEEV {session} pack {pack}. Same job modules as the AWS lane via the mdl_job "
                      "shim. Hopper-only so the Vast lane is one hardware class (confound 27); the dose-0 "
                      "identity check measures any cross-lane drift. Smoke cell first: it must bank "
                      "metrics.json and exit 0 before the real cells run. Weights: "
                      f"s3={w.get('weights_s3_models') or '-'} hub={w.get('weights_hub_models') or '-'} "
                      "(s3 = our own cache, listed at plan time; hub = the cache does not hold it)."),
         "cells": cells,
         "watch": {"max_billed_h": 3, "load_backstop_min": 30, "progress_stall_min": 20,
                   "progress_kill_min": 45}}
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
