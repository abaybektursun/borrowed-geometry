#!/usr/bin/env python3
"""Fill AM-7's manifest with AM-2's best-of-lr pair — the one hand-off between arms.

AM-7 compares the RETUNED rotated and unrotated arms, so its learning rates are
not a free choice: they are AM-2's verdict. This script reads that verdict and
writes both into `manifests/am7_evals.json`, refusing to run if AM-2 did not
produce a usable best-lr for both sides (the honest branch is then AM-7 at the
banked recipe lr, declared as a deviation — not a silent default).

  python3 scripts/amundsen_fill_am7_lrs.py --verdict <amundsen_am2_verdict.json>
"""
import argparse
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
MANIFEST = os.path.join(HERE, "..", "infra", "vast", "manifests", "am7_evals.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verdict", required=True)
    ap.add_argument("--manifest", default=MANIFEST)
    a = ap.parse_args()
    v = json.load(open(a.verdict))
    # "best-retuned" for AM-7 = the TRAINING-TASK-loss minimiser (declared in the
    # journal before AM-2's 1200-step sweep completed); §6.2's ppl minimiser is
    # AM-2's own verdict criterion and is reported alongside, never silently used
    best = (v.get("best_lr_task") or v.get("best_lr") or {})
    assert {"hadamard", "unrotated"} <= set(best), (
        f"AM-2 verdict '{v.get('verdict')}' has no best_lr for both sides ({best}); "
        "AM-7 must then be declared a deviation, not silently defaulted")
    man = json.load(open(a.manifest))
    for c in man["cells"]:
        c["lrs"] = {"unrotated": float(best["unrotated"]),
                    "hadamard": float(best["hadamard"])}
    man["_comment"] = man["_comment"].split(" Reference gauge first:")[0].replace(
        "are FILLED IN FROM AM-2's VERDICT before this manifest is shipped "
        "(placeholder 1e-05 = the banked recipe until then).",
        f"come from AM-2's verdict ({v.get('verdict')}): unrotated "
        f"{best['unrotated']:g}, hadamard {best['hadamard']:g}."
    ) + (" Reference gauge first: it sets the wall-clock budget the rotated arm is also "
         "evaluated at.")
    json.dump(man, open(a.manifest, "w"), indent=2)
    print(f"[am7] lrs set from AM-2 ({v.get('verdict')}): {best}")


if __name__ == "__main__":
    main()
