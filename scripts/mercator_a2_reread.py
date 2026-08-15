#!/usr/bin/env python3
"""Re-read M-A2's banked artifact with the corrected onset instrument, and price the valve.

WHY THIS EXISTS. M-A2's pre-registered onset gate uses FIRST CROSSING of the twin band. On the
measured series that fired at gain 16 — by 0.0008 — and the damage fell back below the band at 32
and 64. A five-point series wandering inside a noise band crosses almost surely, so first crossing
is not evidence of a threshold (defect M-D22). `mercator_train.damage_onset` now returns a
SUSTAINED reading as well, and this script recomputes both from the SAME banked cells.

The pre-registered gate stands as it fired; nothing here reinterprets it. This is a second reading
of the same numbers, computed from the artifact rather than from prose, and it is labelled as such.

It also prices the valve: how much of the requested amplification the optimizer actually delivered.
If that collapses, "no damage at gain 128" is a statement about what gain 128 delivered, not about
gain 128.

Usage:  python3 scripts/mercator_a2_reread.py [--result <path-or-s3-uri>]
"""
import argparse
import json
import pathlib
import subprocess
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from infra.pg import mercator_train as TR                                  # noqa: E402

DEFAULT = ("s3://pg-lineage-769063704696/results/mercator_a2/out/M-A2_result.json")
TWINS = ("haar32_s0", "haar32_s1", "haar32_s2")
BATTERY = ("core32", "anti32", "topsigma32", "bottomsigma32", "complement32",
           "haar32_s0", "haar32_s1", "haar32_s2")


def load(src: str) -> dict:
    if src.startswith("s3://"):
        dest = pathlib.Path("/tmp/mercator_a2_result.json")
        subprocess.run(["aws", "s3", "cp", src, str(dest), "--profile", "fuelos",
                        "--region", "us-east-1"], check=True, capture_output=True)
        return json.loads(dest.read_text())
    return json.loads(pathlib.Path(src).read_text())


def main():
    ap = argparse.ArgumentParser(description="re-read M-A2 with the corrected onset instrument")
    ap.add_argument("--result", default=DEFAULT)
    a = ap.parse_args()
    d = load(a.result)
    gains, cells = d["gains"], d["cells"]

    def series(bank, key):
        return [cells[f"{bank}@{g}"][key] for g in gains]

    twin = [series(b, "damage") for b in TWINS]
    band_hi = max(max(t) for t in twin)
    band_lo = min(min(t) for t in twin)
    print(f"artifact          {a.result}")
    print(f"provenance        {d['provenance'].get('commit_sha', '?')[:12]}  {d['utc']}")
    print(f"damage scale      {d['damage_scale']}")
    print(f"twin band         [{band_lo:.4f}, {band_hi:.4f}]  (3 haar draws x 5 gains)")
    print()
    hdr = "bank".ljust(16) + "".join(f"{g:>10.0f}" for g in gains)
    print(hdr)
    for b in BATTERY:
        print(b.ljust(16) + "".join(f"{v:10.4f}" for v in series(b, "damage")))
    print()

    onset = TR.damage_onset(gains, series("core32", "damage"), band_hi=band_hi)
    print("ONSET, both readings")
    print(f"  first crossing    {onset['onset']}   bracket {onset['bracket']}")
    print(f"  sustained         {onset['sustained_onset']}   bracket "
          f"{onset['sustained_bracket']}")
    print(f"  rungs over band   {onset['n_rungs_over_band']} of {len(gains)}")
    print(f"  reading           {onset['reading']}")
    print()

    print("VALVE DELIVERY (realized core motion / requested gain)")
    for b in ("core32",) + TWINS:
        sat = TR.valve_saturation(gains, series(b, "motion_units"))
        print(f"  {b:12s} motion {['%.2f' % m for m in sat['motion_units']]}  "
              f"log-log slope {sat['log_log_slope']:+.3f}  "
              f"delivered/requested at max gain {sat['delivered_over_requested_at_max_gain']:.4f}")
    print()

    print("REFEREE POWER LAW, per scale (observed / predicted)")
    for sc, law in d["power_law_by_scale"].items():
        print(f"  {sc:14s} exponent {law['referee_fit']['exponent']:.4f}  "
              f"R2 {law['r2_against_referee_law']:.4g}  "
              f"mean obs/pred {law['mean_ratio_observed_over_predicted']:.4g}")
    print()
    an = d["g4_anomaly"]
    print(f"G4 ANOMALY  replicates={an['replicates']}  "
          f"{an['n_seeds_better_than_stock']}/{len(an['seeds'])} seeds better than stock  "
          f"mean delta ppl {an['mean_delta_ppl']:+.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
