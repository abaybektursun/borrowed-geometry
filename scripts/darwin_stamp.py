"""Stamp the run provenance into infra/pg/darwin_provenance.json.

`pg run` tars only `infra/`, so the instance has no .git. Every DARWIN atlas row must still carry
a commit sha (§0.18). This writes it — plus the freeze tag and the dirty flag — into a file that
rides along inside the shipped tree. scripts/darwin_launch.sh runs this immediately before every
`pg run`, so the stamp cannot go stale.

The `program` key is load-bearing, not decoration: darwin_core.provenance() refuses a stamp whose
program is not "darwin". HUMBOLDT's provenance file is committed in the same tree, and without
that check a DARWIN job that failed to stamp would silently inherit HUMBOLDT's sha instead of
failing loud (journal defect D1).
"""
import datetime
import json
import pathlib
import subprocess

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "infra" / "pg" / "darwin_provenance.json"


def _git(*args):
    return subprocess.run(["git", "-C", str(ROOT), *args], check=True,
                          capture_output=True, text=True).stdout.strip()


def main():
    dirty = _git("status", "--porcelain")
    tags = _git("tag", "--points-at", "HEAD")
    rec = {"program": "darwin",
           "commit_sha": _git("rev-parse", "HEAD"),
           "branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
           "tags_at_head": [t for t in tags.splitlines() if t],
           "dirty": bool(dirty),
           "dirty_files": [ln[3:] for ln in dirty.splitlines()][:50],
           "stamped_utc": datetime.datetime.now(datetime.timezone.utc)
                                  .strftime("%Y-%m-%dT%H:%M:%SZ"),
           "source": "scripts/darwin_stamp.py"}
    OUT.write_text(json.dumps(rec, indent=2))
    print(json.dumps(rec))


if __name__ == "__main__":
    main()
