"""Stamp the run provenance into infra/pg/realizednull_provenance.json.

Copy of scripts/gutenberg_stamp.py for REALIZEDNULL (studies/realizednull/SPEC.md §9.2 N4); only the
program name, the output path and the names below differ.

`pg run` tars only the WORKING-TREE `infra/`, so the instance has no .git, yet every REALIZEDNULL
artifact must carry the code identity it was produced by. This writes it into a file that rides
inside the shipped tree. Run it immediately before every `pg run`, in the same step, so the stamp
cannot go stale.

Two things this records that the sibling stamp scripts do not, both learned in this program:

  infra_tree      `git rev-parse HEAD:infra` — the hash of the COMMITTED infra tree. The vast
                  rent gate compares exactly this, so recording it lets an artifact be matched
                  to a rental's gate decision after the fact.
  infra_worktree_sha256
                  a content hash of the infra/ tree AS IT WILL SHIP (working tree, tracked files
                  only, in sorted path order). `pg run` packages the working tree, not HEAD, so a
                  run can legitimately execute code that is in no commit — which happened to the
                  GB-A2 ceiling run on 2026-08-19. `commit_sha` + `dirty: true` says "something
                  differed" but not WHAT; this hash pins the exact shipped bytes, so two runs can
                  be proven identical or different without trusting the dirty flag.

The `program` key is load-bearing: `realizednull_core.provenance()` REFUSES a stamp whose program is
not "realizednull". Sibling programs' provenance files are committed in this same tree, so without
that check a job that failed to stamp would silently inherit another program's sha and every
artifact would look well-provenanced while pointing at the wrong code.
"""
import argparse
import datetime
import hashlib
import json
import pathlib
import subprocess

ROOT = pathlib.Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "infra" / "pg" / "realizednull_provenance.json"


def _git(*args, strip: bool = True):
    out = subprocess.run(["git", "-C", str(ROOT), *args], check=True,
                         capture_output=True, text=True).stdout
    return out.strip() if strip else out


def infra_worktree_sha256(exclude_name: str) -> str:
    """Content hash of the tracked infra/ files as they will be packaged, sorted by path.
    exclude_name: the stamp file itself, which cannot hash its own contents."""
    files = sorted(f for f in _git("ls-files", "infra").splitlines() if f)
    h = hashlib.sha256()
    for rel in files:
        if pathlib.Path(rel).name == exclude_name:
            continue
        p = ROOT / rel
        if not p.exists():          # deleted-but-tracked
            continue
        h.update(rel.encode())
        h.update(b"\0")
        h.update(hashlib.sha256(p.read_bytes()).digest())
    return h.hexdigest()


def main():
    # --out exists so a dry run can exercise this script WITHOUT writing into the shipped tree:
    # a test with a side effect on infra/pg/ leaves a stamp behind that a later launch picks up.
    ap = argparse.ArgumentParser(description="stamp REALIZEDNULL run provenance")
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    a = ap.parse_args()
    out = pathlib.Path(a.out)

    # NOT stripped: `git status --porcelain` puts a two-character status field then a space, so an
    # unstaged modification starts with a LEADING SPACE (" M path"); stripping the blob eats that
    # space on the first line only and the ln[3:] slice then truncates that one filename.
    dirty = _git("status", "--porcelain", strip=False).rstrip("\n")
    tags = _git("tag", "--points-at", "HEAD")
    rec = {"program": "realizednull",
           "commit_sha": _git("rev-parse", "HEAD"),
           "branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
           "infra_tree": _git("rev-parse", "HEAD:infra"),
           "infra_worktree_sha256": infra_worktree_sha256(out.name),
           "tags_at_head": [t for t in tags.splitlines() if t],
           "dirty": bool(dirty),
           "dirty_files": [ln[3:] for ln in dirty.splitlines()][:50],
           "stamped_utc": datetime.datetime.now(datetime.timezone.utc)
                                  .strftime("%Y-%m-%dT%H:%M:%SZ"),
           "source": "scripts/realizednull_stamp.py"}
    out.write_text(json.dumps(rec, indent=2) + "\n")
    print(json.dumps(rec))


if __name__ == "__main__":
    main()
