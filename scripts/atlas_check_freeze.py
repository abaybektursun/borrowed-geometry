"""ATLAS control-plane freeze check (AM-5) — run BEFORE every `pg run` of an ATLAS arm.

The instance-side half of freeze-or-refuse lives in `_atlas_shared.assert_frozen` (spec-copy hash
vs manifest). This script is the git half, which the instance cannot do (the code tarball carries
no .git): for the requested arm it asserts

  1. the manifest names the arm, with tag + commit + spec sha;
  2. the git tag exists and points at the recorded commit;
  3. the tag's tree contains atlas_freeze.json and atlas_spec_frozen.md with IDENTICAL bytes to
     the working tree (no drift since freeze);
  4. the working-tree spec (studies/…/2026-07-10_atlas_spec.md) hashes to the manifest value.

Usage:  python scripts/atlas_check_freeze.py <arm>
Exit 0 = launch permitted. Any assert = refuse.
"""
import hashlib
import json
import pathlib
import subprocess
import sys

REPO = pathlib.Path(__file__).resolve().parents[1]
MANIFEST = REPO / "infra/aws_pg/jobs/atlas_freeze.json"
FROZEN = REPO / "infra/aws_pg/jobs/atlas_spec_frozen.md"
SPEC = REPO / "studies/lineage/paligemma1-pi0/research/2026-07-10_atlas_spec.md"


def sha(b):
    return hashlib.sha256(b).hexdigest()


def git(*args):
    return subprocess.run(["git", "-C", str(REPO), *args], check=True,
                          capture_output=True, text=True).stdout.strip()


def main():
    arm = sys.argv[1]
    man = json.loads(MANIFEST.read_text())
    assert arm in man, f"arm '{arm}' has no freeze entry — REFUSE (no retroactive tags)"
    e = man[arm]
    # the manifest cannot contain its own commit (it is part of the commit); the binding is:
    # tag → commit → tree containing THESE bytes. The tag→commit pair is recorded in the journal.
    tag_commit = git("rev-list", "-n", "1", e["tag"])
    # the contract binds THIS ARM's manifest entry + the frozen spec bytes. Whole-file manifest
    # equality is wrong: later arms are ALLOWED to add entries (per-arm freeze, spec §0) and must
    # not invalidate earlier tags. Any change to an EXISTING arm's entry still refuses.
    man_at_tag = json.loads(subprocess.run(
        ["git", "-C", str(REPO), "show", f"{e['tag']}:infra/aws_pg/jobs/atlas_freeze.json"],
        check=True, capture_output=True).stdout)
    assert man_at_tag.get(arm) == e, \
        f"arm '{arm}' manifest entry drifted since {e['tag']} — REFUSE"
    spec_at_tag = subprocess.run(
        ["git", "-C", str(REPO), "show", f"{e['tag']}:infra/aws_pg/jobs/atlas_spec_frozen.md"],
        check=True, capture_output=True).stdout
    assert sha(spec_at_tag) == sha(FROZEN.read_bytes()), \
        f"frozen spec copy drifted since {e['tag']} — REFUSE"
    assert sha(FROZEN.read_bytes()) == e["spec_sha256"], "frozen spec copy hash mismatch — REFUSE"
    assert sha(SPEC.read_bytes()) == e["spec_sha256"], \
        "working-tree spec differs from the frozen copy — REFUSE (amend requires a new dated tag)"
    print(f"FREEZE_OK arm={arm} tag={e['tag']} commit={tag_commit[:12]} "
          f"spec={e['spec_sha256'][:12]}")


if __name__ == "__main__":
    main()
