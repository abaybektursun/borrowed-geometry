"""Lease tests (HANDOFF step 1, SPEC v2.5 C25), each on a cheap instance with no weights.

    ./infra/aws_pg/pg run infra.aws_pg.jobs.lease_test --type t3.large --no-weights --budget-min 10 \\
        --s3-prefix results/bytegraft/lease/<n>/<mode> --json --detach --args " --mode <mode>"

  sleep     prints one line, then sleeps: no CPU, GPU, files under out/ or downloads. Expected: the reaper ends the
            instance within 25 minutes of launch, and STATUS never appears.
  compute   burns CPU for --minutes (25), past twice the 10-minute --budget-min above. Expected: STATUS exit=0.
  killloop  waits --wait-min (7, so one renewal has happened), kills the lease loop through /tmp/pg_lease.pid, then
            sleeps. Expected: the instance ends at the last renewal + 20 minutes, within 25 minutes of the kill, and
            STATUS never appears.

The verdict is read from the laptop: instance state against the clock, and the STATUS object. Prints go to job.log,
which lives outside out/, so they are not progress by the lease's rule.
"""
from __future__ import annotations

import argparse
import os
import signal
import time


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=("sleep", "compute", "killloop"), required=True)
    ap.add_argument("--minutes", type=float, default=25.0, help="compute: how long to burn CPU")
    ap.add_argument("--wait-min", type=float, default=7.0, help="killloop: minutes before the kill")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    print(f"lease_test mode={a.mode} start={time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}", flush=True)
    if a.mode == "sleep":
        time.sleep(10 ** 6)
    elif a.mode == "compute":
        end = time.time() + 60 * a.minutes
        last = time.time()
        x = 0
        while time.time() < end:
            x = (x * 1103515245 + 12345) % (1 << 31)
            if time.time() - last >= 60:
                last = time.time()
                print(f"computing, {int((end - last) / 60)} min left", flush=True)
        print("compute done", flush=True)
    else:
        time.sleep(60 * a.wait_min)
        pid = int(open("/tmp/pg_lease.pid").read().strip())
        os.kill(pid, signal.SIGKILL)
        print(f"killed the lease loop, pid {pid}, at {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}; sleeping", flush=True)
        time.sleep(10 ** 6)


if __name__ == "__main__":
    main()
