"""HANDLE control-plane freeze check — run before EVERY frozen-arm launch (spec §0).
Verifies with git: the manifest names the arm; the tag exists and the tagged manifest carries the
SAME entry (no retro-edits); the tagged frozen spec equals the tree copy AND hashes to
spec_sha256; the working-tree spec also hashes to spec_sha256.

  python scripts/handle_check_freeze.py <arm>
"""
import hashlib
import json
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
SPEC = ROOT / "studies/lineage/paligemma1-pi0/research/2026-07-13_handle_spec.md"
FROZEN = ROOT / "infra/aws_pg/jobs/handle_spec_frozen.md"
MANIFEST = ROOT / "infra/aws_pg/jobs/handle_freeze.json"


def _git(*args):
    return subprocess.run(["git", "-C", str(ROOT), *args], check=True,
                          capture_output=True, text=True).stdout


def main():
    arm = sys.argv[1]
    man = json.loads(MANIFEST.read_text())
    assert arm in man, f"arm {arm!r} not in the freeze manifest"
    ent = man[arm]
    tag, want = ent["tag"], ent["spec_sha256"]
    commit = _git("rev-list", "-n1", tag).strip()
    tagged_man = json.loads(_git("show", f"{tag}:infra/aws_pg/jobs/handle_freeze.json"))
    assert tagged_man[arm] == ent, f"manifest entry for {arm} drifted since tag {tag}"
    tagged_spec = subprocess.run(
        ["git", "-C", str(ROOT), "show", f"{tag}:infra/aws_pg/jobs/handle_spec_frozen.md"],
        check=True, capture_output=True).stdout
    assert hashlib.sha256(tagged_spec).hexdigest() == want, "tagged frozen spec hash mismatch"
    assert FROZEN.read_bytes() == tagged_spec, "tree frozen copy != tagged copy"
    assert hashlib.sha256(SPEC.read_bytes()).hexdigest() == want, \
        "working-tree spec drifted from the frozen hash"
    print(f"FREEZE_OK arm={arm} tag={tag} commit={commit[:9]} spec={want[:12]}")


if __name__ == "__main__":
    main()
