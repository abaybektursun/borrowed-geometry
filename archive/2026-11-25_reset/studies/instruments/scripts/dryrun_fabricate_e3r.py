"""DRY RUN ONLY. Fabricated reader answers for INSTRUMENTS E3r, to exercise verdict_e3r.py without an API call. Never an input of the real verdict:
every row carries model "dryrun-fabricated" and why "dry run, fabricated", and the files go under a dryrun/ directory only.

    <harvest venv python> studies/instruments/scripts/dryrun_fabricate_e3r.py --out studies/instruments/results/e3r/dryrun/explain --delta 0.30
    ... --out .../dryrun/planted_zero/explain --delta 0       ... --out .../dryrun/planted_minus/explain --delta -0.30
    ... --out .../dryrun/incomplete/explain --drop 1

Controls labelled as constructed, except the first same_doc id (by id), declined (a refusal: counted not coherent). Driver sets: a pole's sets are
labelled coherent each with probability q = clip(c + delta, 0, 1), c the pole's clusterer share from the real E0 and SPEC3 labels (numpy
default_rng(seed 0), keys in id order), so the planted R3 difference is the mean over poles of q - c. --drop N leaves the last N answered ids out.
"""
import argparse
import json
import pathlib
import sys

import numpy as np

REPO = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "studies/instruments/scripts"))
import verdict_e3r as VR  # noqa: E402

BATCH = VR.BATCH


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--keys", default=str(VR.E3R / "keys" / f"{BATCH}.jsonl"))
    ap.add_argument("--items", default=str(VR.INST / "inputs/e3r_items.json"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--delta", type=float, default=0.0)
    ap.add_argument("--drop", type=int, default=0)
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    assert "dryrun" in out.parts, f"{out}: fabricated answers go under a dryrun directory only"
    keys = sorted(VR.V0.read_jsonl(a.keys), key=lambda k: k["id"])
    c = VR.V0.pole_shares(VR.clusterer_rows(json.loads(pathlib.Path(a.items).read_text())))
    q = {p: min(1.0, max(0.0, s + a.delta)) for p, s in c.items()}
    drv_poles = sorted({k["pole"] for k in keys if k["kind"] == "real"})
    planted = float(np.mean([q[p] - c[p] for p in drv_poles]))
    rng = np.random.default_rng(0)
    declined_id = next(k["id"] for k in keys if k["kind"] == "same_doc")
    rows, declined = [], [{"id": declined_id, "role": "judge", "reason": "dry run, fabricated decline", "finish_reason": "refusal", "attempts": 1,
                           "utc": "2026-11-03T00:00:00Z"}]
    for k in keys:
        if k["id"] == declined_id:
            continue
        lab = k["constructed"] if k["kind"] != "real" else ("coherent" if rng.random() < q[k["pole"]] else "mixed")
        rows.append({"id": k["id"], "model": "dryrun-fabricated", "text": json.dumps({"label": lab, "why": "dry run, fabricated"}),
                     "utc": "2026-11-03T00:00:00Z"})
    rows = rows[:len(rows) - a.drop]
    (out / "responses").mkdir(parents=True, exist_ok=True)
    (out / "responses" / f"{BATCH}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (out / "responses" / f"{BATCH}.declined.jsonl").write_text("".join(json.dumps(r) + "\n" for r in declined))
    print(f"DRYRUN_FABRICATED {out}: {len(rows)} answers, {len(declined)} declined, {a.drop} left out, of {len(keys)} keys; delta {a.delta:+.2f}, "
          f"planted R3 difference (mean over {len(drv_poles)} poles of q - c) {planted:+.3f}")


if __name__ == "__main__":
    main()
