#!/usr/bin/env python3
"""Minimal experiment orchestrator.

Single mutex: git push. One YAML per experiment in experiments/.
Status state machine: queued -> running -> done | failed.
Claim is atomic via git push (first writer wins on origin).
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parent
EXPD = REPO / "experiments"


def sh(cmd, check=True, capture=False):
    r = subprocess.run(cmd, cwd=REPO, check=check, capture_output=capture, text=True)
    return r.stdout.strip() if capture else None


def load(path):
    with open(path) as f:
        return yaml.safe_load(f)


def dump(path, data):
    with open(path, "w") as f:
        yaml.safe_dump(data, f, sort_keys=False)


def all_exps():
    return sorted(p for p in EXPD.glob("*.yaml") if p.name != "schema.yaml")


def pick_queued(slot):
    for p in all_exps():
        e = load(p)
        if e.get("status") == "queued" and e.get("slot") == slot:
            return p, e
    return None, None


def claim(host, slot, agent):
    for attempt in range(10):
        sh(["git", "pull", "--rebase"])
        path, exp = pick_queued(slot)
        if path is None:
            sys.exit(1)
        exp["status"] = "running"
        exp["owner"] = agent
        exp["host"] = host
        dump(path, exp)
        sh(["git", "add", str(path.relative_to(REPO))])
        sh(["git", "commit", "-m", f"claim {exp['id']} ({host}/{agent})"])
        r = subprocess.run(["git", "push"], cwd=REPO)
        if r.returncode == 0:
            print(f"{exp['id']}\t{exp['config']}")
            sys.exit(0)
        # push rejected: drop local claim and retry
        sh(["git", "reset", "--hard", "origin/main"])
    sys.exit(1)


def transition(exp_id, new_status):
    path = EXPD / f"{exp_id}.yaml"
    if not path.exists():
        print(f"no such experiment: {exp_id}", file=sys.stderr)
        sys.exit(2)
    sh(["git", "pull", "--rebase"])
    exp = load(path)
    exp["status"] = new_status
    if new_status in ("queued",):
        exp["owner"] = None
        exp["host"] = None
    dump(path, exp)
    sh(["git", "add", str(path.relative_to(REPO))])
    sh(["git", "commit", "-m", f"{new_status} {exp_id}"])
    sh(["git", "push"])


def cmd_list(status_filter):
    rows = []
    for p in all_exps():
        e = load(p)
        if status_filter and e.get("status") != status_filter:
            continue
        rows.append((e.get("status", "?"), e["id"], e.get("owner") or "-", e.get("host") or "-", e.get("slot", "?")))
    for s, i, o, h, sl in rows:
        print(f"{s:8} {sl:6} {h:8} {o:16} {i}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("claim")
    c.add_argument("--host", required=True)
    c.add_argument("--slot", required=True, choices=["light", "heavy"])
    c.add_argument("--agent", default=os.environ.get("AGENT", "unknown"))

    for name in ("done", "fail", "release"):
        s = sub.add_parser(name)
        s.add_argument("exp_id")

    l = sub.add_parser("list")
    l.add_argument("--status", default=None)

    a = ap.parse_args()
    if a.cmd == "claim":
        claim(a.host, a.slot, a.agent)
    elif a.cmd == "done":
        transition(a.exp_id, "done")
    elif a.cmd == "fail":
        transition(a.exp_id, "failed")
    elif a.cmd == "release":
        transition(a.exp_id, "queued")
    elif a.cmd == "list":
        cmd_list(a.status)


if __name__ == "__main__":
    main()
