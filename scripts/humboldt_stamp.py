"""Stamp the run provenance into infra/pg/humboldt_provenance.json.

`pg run` tars only `infra/`, so the instance has no .git. Every HUMBOLDT atlas row must still carry
a commit sha (§0.12). This writes it — plus the freeze tag and the dirty flag — into a file that
rides along inside the shipped tree. scripts/humboldt_launch.sh runs this immediately before every
`pg run`, so the stamp cannot go stale.
"""
import datetime
import json
import pathlib
import subprocess

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "infra" / "pg" / "humboldt_provenance.json"


def _git(*args):
    return subprocess.run(["git", "-C", str(ROOT), *args], check=True,
                          capture_output=True, text=True).stdout.strip()


def main():
    dirty = _git("status", "--porcelain")
    tags = _git("tag", "--points-at", "HEAD")
    rec = {"commit_sha": _git("rev-parse", "HEAD"),
           "branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
           "tags_at_head": [t for t in tags.splitlines() if t],
           "dirty": bool(dirty),
           "dirty_files": [ln[3:] for ln in dirty.splitlines()][:50],
           "stamped_utc": datetime.datetime.now(datetime.timezone.utc)
                                  .strftime("%Y-%m-%dT%H:%M:%SZ"),
           "source": "scripts/humboldt_stamp.py"}
    OUT.write_text(json.dumps(rec, indent=2))
    print(json.dumps(rec))


if __name__ == "__main__":
    main()
