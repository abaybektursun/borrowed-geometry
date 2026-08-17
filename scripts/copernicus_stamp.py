"""Stamp the run provenance into infra/pg/copernicus_provenance.json.

`pg run` tars only `infra/`, so the instance has no .git, yet every COPERNICUS atlas row must
carry a commit sha (§0 provenance rule #6). This writes it — plus the freeze tag and the dirty
flag — into a file that rides inside the shipped tree. scripts/copernicus_launch.sh runs it
immediately before every `pg run`, in the same step, so the stamp cannot go stale (DARWIN D41).

The `program` key is load-bearing: copernicus_core.provenance() REFUSES a stamp whose program is
not "copernicus". darwin/humboldt/mercator provenance files are all committed in this same tree,
so without that check a job that failed to stamp would silently inherit another program's sha.
"""
import datetime
import json
import pathlib
import subprocess

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "infra" / "pg" / "copernicus_provenance.json"


def _git(*args):
    return subprocess.run(["git", "-C", str(ROOT), *args], check=True,
                          capture_output=True, text=True).stdout.strip()


def main():
    dirty = _git("status", "--porcelain")
    tags = _git("tag", "--points-at", "HEAD")
    rec = {"program": "copernicus",
           "commit_sha": _git("rev-parse", "HEAD"),
           "branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
           "tags_at_head": [t for t in tags.splitlines() if t],
           "dirty": bool(dirty),
           "dirty_files": [ln[3:] for ln in dirty.splitlines()][:50],
           "stamped_utc": datetime.datetime.now(datetime.timezone.utc)
                                  .strftime("%Y-%m-%dT%H:%M:%SZ"),
           "source": "scripts/copernicus_stamp.py"}
    OUT.write_text(json.dumps(rec, indent=2))
    print(json.dumps(rec))


if __name__ == "__main__":
    main()
