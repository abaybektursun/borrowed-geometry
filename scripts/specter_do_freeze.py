#!/usr/bin/env python3
"""One-shot SPECTER freeze (run ONCE, after D-suite green, before any GPU arm): copies the spec
into the packaged tree, writes the per-arm manifest, and prints the tag commands. The commit +
tags are done by the caller so the manifest lands IN the tagged commit (the check script
verifies manifest-at-tag == working manifest)."""
import datetime
import hashlib
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent
SPEC = ROOT / "studies/lineage/paligemma1-pi0/research/2026-07-11_specter_spec.md"
FROZEN = ROOT / "infra/aws_pg/jobs/specter_spec_frozen.md"
MANIFEST = ROOT / "infra/aws_pg/jobs/specter_freeze.json"
ARMS = ("gate0", "o", "c", "k", "s", "h", "m_fit", "m_sealed", "b")


def main():
    FROZEN.write_bytes(SPEC.read_bytes())
    h = hashlib.sha256(FROZEN.read_bytes()).hexdigest()
    utc = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d")
    man = {arm: {"tag": f"specter-freeze-{arm}-{utc}", "spec_sha256": h, "utc": utc}
           for arm in ARMS}
    MANIFEST.write_text(json.dumps(man, indent=2))
    print(f"spec_sha256={h}")
    for arm in ARMS:
        print(f"git tag specter-freeze-{arm}-{utc}")


if __name__ == "__main__":
    main()
