"""CARRY freeze — run ONCE, after D-suite green + carry_scope green, before any frozen arm
(spec §0). Copies the working-tree spec into the packaged tree, hashes it, writes the
per-arm manifest, and prints the git tag commands (the caller commits + tags so the
manifest lands IN the tagged commit). No retroactive tags.

  python scripts/carry_do_freeze.py
"""
import datetime
import hashlib
import json
import pathlib
import shutil

ARMS = ("gate0", "l", "p", "n", "c_assign", "c_disc", "c_sealed", "e", "w2", "d2", "b2")
ROOT = pathlib.Path(__file__).resolve().parent.parent
SPEC = ROOT / "studies/lineage/paligemma1-pi0/research/2026-07-12_carry_spec.md"
FROZEN = ROOT / "infra/aws_pg/jobs/carry_spec_frozen.md"
MANIFEST = ROOT / "infra/aws_pg/jobs/carry_freeze.json"


def main():
    assert SPEC.exists(), f"spec missing: {SPEC}"
    assert not MANIFEST.exists(), "carry_freeze.json already exists — no re-freeze"
    shutil.copyfile(SPEC, FROZEN)
    h = hashlib.sha256(FROZEN.read_bytes()).hexdigest()
    utc = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d")
    man = {arm: {"tag": f"carry-freeze-{arm}-{utc}", "spec_sha256": h, "utc": utc}
           for arm in ARMS}
    MANIFEST.write_text(json.dumps(man, indent=2))
    print(f"spec sha256 {h}")
    print(f"wrote {MANIFEST} + {FROZEN}")
    print("now: git add + commit both files (+ the spec), then run:")
    for arm in ARMS:
        print(f"  git tag carry-freeze-{arm}-{utc}")


if __name__ == "__main__":
    main()
