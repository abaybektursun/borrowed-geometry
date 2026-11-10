"""The --beat file of goal text v5 from a finished scripted or editor run: its standing commit's `dev` score and N, and its gain on
`check` over S (the last check read, against the run's own S rows on that check; C is the mean over tasks of percent correct).

    python studies/bytegraft/scripts/beat_from_run.py <local copy of the run's out/> > <beat.json>

The default name and context are those of explore_1 (2026-11-10), the small-size test after matched_1 tied the item-led patch at 8.5M;
--name and --context replace them.
"""
import argparse
import json
import pathlib

import pandas as pd

NAME = "the gradient ranking at this size (the top whole neurons by rank_delta(\"grad\"), F's values, then the same three fits)"
CONTEXT = ("At 8.5 million numbers, with the same fit tokens, a gradient ranking scored the same as the item-led patch of the last editor "
           "run, so the fit did the work there; the test is now at 1,000,000 numbers, where the choice of units has to carry the score. "
           "Your fits will be matched afterwards by a scripted run with the same total fit tokens, so fitting longer is not a win.")


def score(path: pathlib.Path) -> float:
    r = pd.read_parquet(path)
    return float(100 * r.groupby("task")["correct"].mean().mean())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out")
    ap.add_argument("--name", default=NAME)
    ap.add_argument("--context", default=CONTEXT)
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    result = json.loads((out / "result.json").read_text())
    if not result["commits"]:
        raise ValueError(f"{out}: no commit, so no patch to beat")
    last = max(int(p.name) for p in (out / "check").iterdir())
    gain = score(out / "check" / str(last) / "items.parquet") - score(out / "S_check" / "items.parquet")
    print(json.dumps({"name": a.name, "dev": round(result["dev"]["C"], 2), "N": result["N"], "check_gain": round(gain, 2), "context": a.context,
                      "source": f"{a.out} result.json dev.C {result['dev']['C']:.2f}, N {result['N']}; check/{last} minus S_check"}, indent=1))


if __name__ == "__main__":
    main()
