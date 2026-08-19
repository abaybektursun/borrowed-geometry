"""Stamp the run provenance into infra/pg/mercator_provenance.json.

`pg run` tars only `infra/`, so the instance has no .git. Every MERCATOR atlas row must still carry
a commit sha (§0.22). This writes it — plus the freeze tag and the dirty flag — into a file that
rides inside the shipped tree. scripts/mercator_launch.sh runs this immediately before every
`pg run`, so the stamp cannot go stale (DARWIN defect D41, closed by construction per §0.1).

The `program` key is load-bearing, not decoration: mercator_core.provenance() refuses a stamp whose
program is not "mercator". BOTH humboldt_provenance.json and darwin_provenance.json are committed
in this same tree, so without that check a MERCATOR job that failed to stamp would silently inherit
another program's sha instead of failing loud.
"""
import datetime
import json
import pathlib
import subprocess

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "infra" / "pg" / "mercator_provenance.json"


def _git(*args):
    return subprocess.run(["git", "-C", str(ROOT), *args], check=True,
                          capture_output=True, text=True).stdout.strip()


def main():
    dirty = _git("status", "--porcelain")
    tags = _git("tag", "--points-at", "HEAD")
    rec = {"program": "mercator",
           "commit_sha": _git("rev-parse", "HEAD"),
           "branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
           "tags_at_head": [t for t in tags.splitlines() if t],
           "dirty": bool(dirty),
           "dirty_files": [ln[3:] for ln in dirty.splitlines()][:50],
           "stamped_utc": datetime.datetime.now(datetime.timezone.utc)
                                  .strftime("%Y-%m-%dT%H:%M:%SZ"),
           "source": "scripts/mercator_stamp.py"}
    OUT.write_text(json.dumps(rec, indent=2))
    print(json.dumps(rec))


if __name__ == "__main__":
    main()
