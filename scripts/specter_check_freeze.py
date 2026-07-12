#!/usr/bin/env python3
"""SPECTER control-plane freeze check (run before EVERY pg launch of a specter arm; mirrors
scripts/atlas_check_freeze.py). Verifies, for the requested arm:
  (a) the freeze manifest names the arm;
  (b) the tag exists and the manifest AT THE TAG carries the same entry (no retro-edits);
  (c) the frozen spec copy in the tree matches its bytes at the tag AND hashes to the
      manifest's spec_sha256;
  (d) the working-tree spec file matches spec_sha256.
Exit 0 = launch permitted. Usage: python scripts/specter_check_freeze.py <arm>
"""
import hashlib
import json
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "infra/aws_pg/jobs/specter_freeze.json"
FROZEN = ROOT / "infra/aws_pg/jobs/specter_spec_frozen.md"
SPEC = ROOT / "studies/lineage/paligemma1-pi0/research/2026-07-11_specter_spec.md"


def sh(*cmd):
    return subprocess.run(cmd, check=True, capture_output=True, text=True, cwd=ROOT).stdout


def main():
    arm = sys.argv[1]
    man = json.loads(MANIFEST.read_text())
    assert arm in man, f"arm '{arm}' has no freeze entry — refuse (no retroactive tags)"
    e = man[arm]
    tag = e["tag"]
    sha = sh("git", "rev-list", "-n1", tag).strip()
    man_at_tag = json.loads(sh("git", "show", f"{tag}:infra/aws_pg/jobs/specter_freeze.json"))
    assert man_at_tag.get(arm) == e, f"manifest entry for '{arm}' differs at tag {tag} — refuse"
    frozen_at_tag = sh("git", "show", f"{tag}:infra/aws_pg/jobs/specter_spec_frozen.md")
    assert frozen_at_tag == FROZEN.read_text(), "frozen spec copy drifted from the tag — refuse"
    h = hashlib.sha256(FROZEN.read_bytes()).hexdigest()
    assert h == e["spec_sha256"], f"frozen spec hash {h[:12]} != manifest {e['spec_sha256'][:12]}"
    h2 = hashlib.sha256(SPEC.read_bytes()).hexdigest()
    assert h2 == e["spec_sha256"], "working-tree spec drifted from the frozen hash — refuse"
    print(f"FREEZE_OK arm={arm} tag={tag} commit={sha[:9]} spec={h[:12]}")


if __name__ == "__main__":
    main()
