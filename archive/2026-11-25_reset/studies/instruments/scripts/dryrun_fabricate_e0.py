"""DRY RUN ONLY. Fabricated reader answers for INSTRUMENTS E0, to exercise verdict_e0.py and figures_e0.py without an API call. Never an input
of the real verdict: every fabricated row carries model "dryrun-fabricated" and why "dry run, fabricated", and the files go under results/e0/dryrun/.

    <harvest venv python> studies/instruments/scripts/dryrun_fabricate_e0.py --out studies/instruments/results/e0/dryrun/explain
    <harvest venv python> studies/instruments/scripts/dryrun_fabricate_e0.py --out studies/instruments/results/e0/dryrun/incomplete/explain --drop 1

Labels: controls as constructed; real sets coherent with probability 0.55 in the low band and 0.20 in the deep band (rng seed 0), a planted band
difference of 0.35; the first real set by id is declined (the decline path). --drop N leaves the last N answered ids out (an incomplete bank).
"""
import argparse
import json
import pathlib

import numpy as np

REPO = pathlib.Path(__file__).resolve().parents[3]
BATCH = "inst0-coherence"
P_COHERENT = {"low": 0.55, "deep": 0.20}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--keys", default=str(REPO / "studies/instruments/results/e0/keys" / f"{BATCH}.jsonl"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--drop", type=int, default=0)
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    assert "dryrun" in out.parts, f"{out}: fabricated answers go under a dryrun directory only"
    with open(a.keys, encoding="utf-8") as f:
        keys = sorted((json.loads(x) for x in f if x.strip()), key=lambda k: k["id"])
    rng = np.random.default_rng(0)
    rows, declined = [], []
    for k in keys:
        if k["kind"] == "real" and not declined:
            declined.append({"id": k["id"], "role": "judge", "reason": "dry run, fabricated decline", "finish_reason": "refusal", "attempts": 3,
                             "utc": "2026-11-03T00:00:00Z"})
            continue
        lab = k["constructed"] or ("coherent" if rng.random() < P_COHERENT[k["band"]] else "mixed")
        rows.append({"id": k["id"], "model": "dryrun-fabricated", "text": json.dumps({"label": lab, "why": "dry run, fabricated"}),
                     "utc": "2026-11-03T00:00:00Z"})
    rows = rows[:len(rows) - a.drop]
    (out / "responses").mkdir(parents=True, exist_ok=True)
    (out / "responses" / f"{BATCH}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (out / "responses" / f"{BATCH}.declined.jsonl").write_text("".join(json.dumps(r) + "\n" for r in declined))
    print(f"DRYRUN_FABRICATED {out}: {len(rows)} answers, {len(declined)} declined, {a.drop} left out, of {len(keys)} keys")


if __name__ == "__main__":
    main()
