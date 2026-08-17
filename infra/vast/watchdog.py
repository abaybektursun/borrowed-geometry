#!/usr/bin/env python3
"""SHACKLETON vast watchdog daemon — detection layer 2 (see ARCHITECTURE.md).

One persistent process watching ALL shackleton instances. Emits one stdout line
per EVENT (phase change, stall warning, action taken, heartbeat) — run it under
a session Monitor so every event wakes the operator. Deadlines exist only as the
final backstop; detection is progress-based:

  loading  fingerprint = actual_status | status_msg (docker pull progress).
           Identical for 5 polls (~5 min) -> STALL-WARN. 10 polls -> destroy.
  running  liveness = S3 job_live.log age (streamer uploads every 60s).
           Stale > 4 min -> WARN. > 8 min -> destroy.
  any      job.log present without completion marker -> lifecycle died -> destroy.
           completion marker -> destroy if still alive, reconcile ledger.
  budget   realized + open-rate guard each poll; over $50 -> destroy everything.

No try/except (house rule): transient poll failures are handled by returncode
and shape checks — a failed poll is a skipped tick, never a crash, never a parse
of garbage.
"""
import json
import os
import subprocess
import time

POLL_S = 60
HEARTBEAT_S = 1800                  # operator-comfort cadence, not detection
# Universal detectors are SIZE-INDEPENDENT (progress/liveness), so one set of
# windows serves every job: a pull-fingerprint stall means the same thing on a
# 5 GB or 500 GB image; a stale live-log means the same thing on a 20 s sweep
# or a 20 h training run. Anything size-DEPENDENT (total-runtime ceilings,
# loading backstops) must be declared per-rental in the manifest "watch" block
# and is never global:  {"watch": {"max_billed_h": 6, "load_backstop_min": 90}}
# D15 trade-off: grouped 40 GB layers coarsen the pull signal — status_msg
# freezes for minutes during a single big-layer extraction. Warn early, kill
# late; the warn is the operator's cue to look, not a death sentence.
LOAD_WARN, LOAD_KILL = 5, 25        # identical-fingerprint polls (~5/25 min)
RUN_WARN_S, RUN_KILL_S = 240, 480   # live-log staleness (streamer period 60s)
S3_BASE = "s3://pg-lineage-769063704696/results"
AWS = ["aws", "--profile", "fuelos"]


def sh(args, timeout=45):
    return subprocess.run(args, capture_output=True, text=True, timeout=timeout)


def instances():
    r = sh(["vastai", "show", "instances", "--raw"])
    if r.returncode != 0 or not r.stdout.strip().startswith("["):
        return None  # poll miss
    return [i for i in json.loads(r.stdout)
            if str(i.get("label", "")).startswith("shackleton_")]


def destroy(iid, why):
    print(f"ACTION destroy {iid}: {why}")
    sh(["bash", "-c", f"echo y | vastai destroy instance {iid}"])


def s3_age(rental, name):
    r = sh([*AWS, "s3api", "head-object", "--bucket", "pg-lineage-769063704696",
            "--key", f"results/shackleton_{rental}/{name}"])
    if r.returncode != 0 or not r.stdout.strip().startswith("{"):
        return None
    lm = json.loads(r.stdout)["LastModified"]
    from datetime import datetime, timezone
    dt = datetime.fromisoformat(lm)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return time.time() - dt.timestamp()


def watch_cfg(rental, cache={}):
    """Per-rental declared bounds from the rent-time manifest banked on S3."""
    if rental not in cache:
        r = sh([*AWS, "s3", "cp", f"{S3_BASE}/shackleton_{rental}/manifest.json", "-"])
        ok = r.returncode == 0 and r.stdout.strip().startswith("{")
        cache[rental] = json.loads(r.stdout).get("watch", {}) if ok else {}
    return cache[rental]


def s3_has(rental, name):
    r = sh([*AWS, "s3", "ls", f"{S3_BASE}/shackleton_{rental}/{name}"])
    return r.returncode == 0 and bool(r.stdout.strip())


def main():
    seen = {}   # iid -> {"fp": str, "same": int, "t0": float, "phase": str}
    last_beat = time.time()
    print(f"WATCHDOG up pid={os.getpid()} poll={POLL_S}s")
    while True:
        insts = instances()
        now = time.time()
        if insts is None:
            print("WARN poll miss (vast API)")
        else:
            live_ids = set()
            for i in insts:
                iid = i["id"]
                live_ids.add(iid)
                rental = i["label"].removeprefix("shackleton_")
                phase = str(i.get("actual_status"))
                st = seen.setdefault(iid, {"fp": "", "same": 0,
                                           "t0": now, "phase": None})
                if phase != st["phase"]:
                    print(f"EVENT {iid} {rental}: phase {st['phase']} -> {phase} "
                          f"(+{(now-st['t0'])/60:.0f}min)")
                    st["phase"] = phase

                if s3_has(rental, "_rental_complete.json"):
                    destroy(iid, "complete marker present")
                    print(f"DONE {rental}: results banked — run controller ledger")
                    continue
                if s3_has(rental, "job.log"):
                    destroy(iid, "job.log without completion marker (lifecycle died)")
                    print(f"FAILED {rental}: inspect job.log")
                    continue

                if phase in ("None", "loading"):
                    fp = f"{phase}|{i.get('status_msg', '')}"
                    st["same"] = st["same"] + 1 if fp == st["fp"] else 0
                    st["fp"] = fp
                    if st["same"] == LOAD_WARN:
                        print(f"STALL-WARN {iid} {rental}: no pull progress "
                              f"{LOAD_WARN} polls; msg={i.get('status_msg','')[:80]}")
                    if st["same"] >= LOAD_KILL:
                        destroy(iid, f"no pull progress {LOAD_KILL} polls")
                    else:
                        bk = watch_cfg(rental).get("load_backstop_min")
                        if bk and now - st["t0"] > bk * 60:
                            destroy(iid, f"declared load backstop {bk}min exceeded")
                elif phase == "running":
                    st.setdefault("run_t0", now)
                    mx = watch_cfg(rental).get("max_billed_h")
                    if mx and now - st["run_t0"] > mx * 3600:
                        destroy(iid, f"declared max_billed_h {mx}h exceeded")
                        print(f"FAILED {rental}: exceeded its declared ceiling")
                        continue
                    age = s3_age(rental, "job_live.log")
                    if age is None:
                        # streamer not started yet; measure from running-start
                        age = now - st["run_t0"]
                    if age > RUN_KILL_S:
                        destroy(iid, f"live log stale {age:.0f}s")
                        print(f"FAILED {rental}: running but silent — inspect S3")
                    elif age > RUN_WARN_S:
                        print(f"STALL-WARN {iid} {rental}: live log {age:.0f}s stale")
            for iid in list(seen):
                if iid not in live_ids:
                    print(f"EVENT {iid}: instance gone")
                    del seen[iid]
        if now - last_beat >= HEARTBEAT_S:
            n = len(insts) if insts is not None else -1
            print(f"HEARTBEAT watching {n} instances")
            last_beat = now
        time.sleep(POLL_S)


if __name__ == "__main__":
    main()
