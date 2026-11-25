"""DRY RUN ONLY. Fabricated reader answers for INSTRUMENTS E0b, to exercise verdict_e0b.py without an API call. Never an input of the real
verdict: every row carries model "dryrun-fabricated" and why "dry run, fabricated", and the files go under a dryrun/ directory only.

    <harvest venv python> studies/instruments/scripts/dryrun_fabricate_e0b.py --out studies/instruments/results/e0b/dryrun/explain
    ... --out .../dryrun/boundary_pass/explain --mixed-i 5 --mixed-ii 3     # 25 of 30 and 26 of 30 coherent: both lines reached
    ... --out .../dryrun/boundary_fail/explain --mixed-i 6 --mixed-ii 4     # 24 of 30 and 25 of 30 (0.833): both lines missed
    ... --out .../dryrun/incomplete/explain --drop 1

Labels: as constructed (coherent), except the first --mixed-i group i ids and the first --mixed-ii group ii ids (by id, after the decline) labelled
mixed; the first group ii id is declined (a refusal: the decline path, counted as not coherent). --drop N leaves the last N answered ids out.
"""
import argparse
import json
import pathlib

BATCH = "inst0b-retest"
REPO = pathlib.Path(__file__).resolve().parents[3]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--keys", default=str(REPO / "studies/instruments/results/e0b/keys" / f"{BATCH}.jsonl"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--mixed-i", type=int, default=0)
    ap.add_argument("--mixed-ii", type=int, default=0)
    ap.add_argument("--drop", type=int, default=0)
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    assert "dryrun" in out.parts, f"{out}: fabricated answers go under a dryrun directory only"
    with open(a.keys, encoding="utf-8") as f:
        keys = sorted((json.loads(x) for x in f if x.strip()), key=lambda k: k["id"])
    ids = {g: [k["id"] for k in keys if k["group"] == g] for g in ("i", "ii")}
    declined_id = ids["ii"][0]
    mixed = set(ids["i"][:a.mixed_i]) | set(ids["ii"][1:1 + a.mixed_ii])
    rows, declined = [], [{"id": declined_id, "role": "judge", "reason": "dry run, fabricated decline", "finish_reason": "refusal", "attempts": 1,
                           "utc": "2026-11-03T00:00:00Z"}]
    for k in keys:
        if k["id"] == declined_id:
            continue
        lab = "mixed" if k["id"] in mixed else k["constructed"]
        rows.append({"id": k["id"], "model": "dryrun-fabricated", "text": json.dumps({"label": lab, "why": "dry run, fabricated"}),
                     "utc": "2026-11-03T00:00:00Z"})
    rows = rows[:len(rows) - a.drop]
    (out / "responses").mkdir(parents=True, exist_ok=True)
    (out / "responses" / f"{BATCH}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (out / "responses" / f"{BATCH}.declined.jsonl").write_text("".join(json.dumps(r) + "\n" for r in declined))
    print(f"DRYRUN_FABRICATED {out}: {len(rows)} answers, {len(declined)} declined, {len(mixed)} labelled mixed "
          f"(group i {a.mixed_i}, group ii {a.mixed_ii}), {a.drop} left out, of {len(keys)} keys")


if __name__ == "__main__":
    main()
