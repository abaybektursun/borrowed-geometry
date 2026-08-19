"""Stamp the run provenance into infra/pg/mendel_provenance.json.

`pg run` tars only `infra/`, so the instance has no .git, yet every MENDEL atlas row must carry a
commit sha. This writes it — plus the freeze tag and the dirty flag — into a file that rides
inside the shipped tree. `scripts/mendel_launch.sh` runs it immediately before every `pg run`, in
the same step, so the stamp cannot go stale.

The `program` key is load-bearing: `mendel_core.provenance()` REFUSES a stamp whose program is not
"mendel". darwin/humboldt/mercator/copernicus provenance files are all committed in this same
tree, so without that check a job that failed to stamp would silently inherit another program's
sha and every row would look well-provenanced while pointing at the wrong code.
"""
import argparse
import datetime
import json
import pathlib
import subprocess

ROOT = pathlib.Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "infra" / "pg" / "mendel_provenance.json"


def _git(*args, strip: bool = True):
    out = subprocess.run(["git", "-C", str(ROOT), *args], check=True,
                         capture_output=True, text=True).stdout
    return out.strip() if strip else out


def main():
    # --out exists so the dry-run gate can exercise this script WITHOUT writing into the shipped
    # tree. A test with a side effect on infra/pg/ leaves a stamp behind that a later launch picks
    # up — which is exactly how a `dirty: true` stamp appeared in the worktree during a concurrent
    # G4 launch. A test must not be able to change what ships.
    ap = argparse.ArgumentParser(description="stamp MENDEL run provenance")
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    a = ap.parse_args()
    out = pathlib.Path(a.out)

    # NOT stripped. `git status --porcelain` emits a two-character status field then a space, so an
    # unstaged modification starts with a LEADING SPACE (" M path"). Stripping the whole blob eats
    # that space on the FIRST line only, and the ln[3:] slice below then truncates that one
    # filename by a character ("nfra/pg/..."). The sibling stamp scripts in this tree all carry the
    # bug; it is cosmetic but a provenance record that misspells a file is worse than useless.
    dirty = _git("status", "--porcelain", strip=False).rstrip("\n")
    tags = _git("tag", "--points-at", "HEAD")
    rec = {"program": "mendel",
           "commit_sha": _git("rev-parse", "HEAD"),
           "branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
           "tags_at_head": [t for t in tags.splitlines() if t],
           "dirty": bool(dirty),
           "dirty_files": [ln[3:] for ln in dirty.splitlines()][:50],
           "stamped_utc": datetime.datetime.now(datetime.timezone.utc)
                                  .strftime("%Y-%m-%dT%H:%M:%SZ"),
           "source": "scripts/mendel_stamp.py"}
    out.write_text(json.dumps(rec, indent=2))
    print(json.dumps(rec))


if __name__ == "__main__":
    main()
