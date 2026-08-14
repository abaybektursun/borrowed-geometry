"""§10 budget ledger — record REALIZED instance hours per arm, and report the waves.

§10's caps bind on realized hours, not on estimates, so the hours have to come from the fleet
rather than from a plan. This reads each run's own instance record (launch time and termination
time from EC2) and writes the spend into the durable ledger `WaveBudget` keeps.

    PYTHONPATH=. python3 scripts/mercator_budget.py record --arm M-1 --prefix results/mercator_w0a
    PYTHONPATH=. python3 scripts/mercator_budget.py report

GPU hours and CPU hours are both recorded, but only GPU hours count against the §10 L40S caps —
the wave's CPU allowance is a separate r7i-day budget. The instance type is stored on every row so
the two can never be added together by accident.
"""
import argparse
import json
import pathlib
import subprocess
import sys

from infra.pg import mercator_program as P

LEDGER = pathlib.Path("studies/lineage/paligemma1-pi0/research/2026-08-14_mercator_budget.json")
GPU_PREFIX = "g6e."


def _instance_for(prefix: str) -> dict:
    """The instance that ran a given s3 prefix, from its own EC2 tag."""
    q = subprocess.run(
        ["aws", "ec2", "describe-instances", "--region", "us-east-1",
         "--filters", f"Name=tag:s3prefix,Values={prefix}",
         "--query", "Reservations[].Instances[].{id:InstanceId,type:InstanceType,"
                    "launch:LaunchTime,state:State.Name,tx:StateTransitionReason}",
         "--output", "json"],
        check=True, capture_output=True, text=True)
    rows = json.loads(q.stdout)
    assert rows, f"no instance carries tag s3prefix={prefix}"
    return rows[0]


def _hours(inst: dict) -> float:
    """Wall-clock hours from LaunchTime to the state transition, in UTC."""
    import datetime
    import re
    launch = datetime.datetime.fromisoformat(str(inst["launch"]).replace("Z", "+00:00"))
    m = re.search(r"\((.*?) GMT\)", inst.get("tx") or "")
    if m:
        end = datetime.datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S").replace(
            tzinfo=datetime.timezone.utc)
    else:
        end = datetime.datetime.now(datetime.timezone.utc)
    h = (end - launch).total_seconds() / 3600.0
    assert h >= 0, f"negative uptime for {inst['id']}"
    return h


def main():
    ap = argparse.ArgumentParser(description="MERCATOR §10 realized-hours ledger")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("record")
    r.add_argument("--arm", required=True)
    r.add_argument("--prefix", required=True)
    r.add_argument("--curiosity", action="store_true")
    r.add_argument("--share", type=int, default=1,
                   help="how many arms shared this instance; its hours are divided by this. A "
                        "pipeline that ran three arms must not charge each of them the whole "
                        "instance, which would treble the wave's realized spend.")
    sub.add_parser("report")
    a = ap.parse_args()

    b = P.WaveBudget(LEDGER)
    if a.cmd == "record":
        inst = _instance_for(a.prefix)
        assert a.share >= 1, "at least one arm ran on the instance"
        h = _hours(inst) / a.share
        is_gpu = str(inst["type"]).startswith(GPU_PREFIX)
        # Only GPU hours are charged against the §10 L40S wave caps. A CPU row is recorded with
        # hours 0 against the cap and its real hours in the row, so the ledger stays complete
        # without a CPU job silently consuming a GPU budget.
        b.spend(a.arm, h if is_gpu else 0.0, instance_type=str(inst["type"]),
                run_id=a.prefix, curiosity=a.curiosity)
        b.rows[-1]["wall_clock_hours"] = h
        b.rows[-1]["counts_against_l40s_cap"] = is_gpu
        b.rows[-1]["instance_shared_by"] = a.share
        b._write()
        print(json.dumps({"arm": a.arm, "prefix": a.prefix, "instance": inst["id"],
                          "type": inst["type"], "shared_by": a.share,
                          "wall_clock_hours": round(h, 3),
                          "charged_l40s_hours": round(h if is_gpu else 0.0, 3),
                          "wave_remaining": round(b.remaining(P.ARMS[a.arm]["wave"]), 2)},
                         indent=2))
    else:
        out = {"waves": {}, "curiosity_remaining": b.curiosity_remaining(),
               "n_rows": len(b.rows)}
        for w in P.WAVE_ORDER:
            out["waves"][w] = {"cap_l40s_h": P.WAVE_CAPS_L40S_H[w],
                               "spent_l40s_h": round(b.spent(w, curiosity=False), 3),
                               "remaining_l40s_h": round(b.remaining(w), 3)}
        out["cpu_wall_clock_hours"] = round(
            sum(r.get("wall_clock_hours", 0.0) for r in b.rows
                if not r.get("counts_against_l40s_cap", True)), 3)
        print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
