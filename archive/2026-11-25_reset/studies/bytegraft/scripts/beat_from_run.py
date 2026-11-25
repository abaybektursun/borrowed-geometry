"""The --beat file of goal text v5 from a finished scripted or editor run: its standing commit's `dev` score and N, and its gain on
`check` over S (the last check read, against the run's own S rows on that check; C is the mean over tasks of percent correct).

    python studies/bytegraft/scripts/beat_from_run.py <local copy of the run's out/> > <beat.json>

The default name and context are those of explore_1 (2026-11-10), the small-size test after matched_1 tied the item-led patch at 8.5M;
--name and --context replace them. --curve (goal text v7, from a components run's out/) takes no default for either: --name and --context
are required, and the name must name the run, its top k and its refit tokens as components.json holds them ("top 32", "1,500,000 tokens",
"components_1"), so the beat cannot name another patch or size (review of 2026-11-10, W1). It adds the components script's curve: the
subset's size, seed and items per task, S and P0 on it, the refit's tokens, and per point its kind (top or random), k, seed, refit, N and
C. launch_editor.sh's compress mode documents the command and refuses a beat whose N is not the components run's commit.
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
    ap.add_argument("--name", default=None, help=f"default, without --curve: {NAME!r}")
    ap.add_argument("--context", default=None, help="default, without --curve: explore_1's context")
    ap.add_argument("--curve", action="store_true", help="add out/components.json's curve, for goal text v7; --name and --context required")
    a = ap.parse_args()
    if a.curve and (a.name is None or a.context is None):
        ap.error("--curve takes no default name or context: give --name and --context (launch_editor.sh, compress, has the command)")
    a.name = NAME if a.name is None else a.name
    a.context = CONTEXT if a.context is None else a.context
    out = pathlib.Path(a.out)
    result = json.loads((out / "result.json").read_text())
    if not result["commits"]:
        raise ValueError(f"{out}: no commit, so no patch to beat")
    last = max(int(p.name) for p in (out / "check").iterdir())
    gain = score(out / "check" / str(last) / "items.parquet") - score(out / "S_check" / "items.parquet")
    beat = {"name": a.name, "dev": round(result["dev"]["C"], 2), "N": result["N"], "check_gain": round(gain, 2), "context": a.context,
            "source": f"{a.out} result.json dev.C {result['dev']['C']:.2f}, N {result['N']}; check/{last} minus S_check"}
    if a.curve:
        comp = json.loads((out / "components.json").read_text())
        k, tokens = comp["committed"]["k"], comp["refit_cfg"]["max_tokens"]
        if result["N"] != comp["committed"]["N"]:
            raise ValueError(f"{out}: the commit's N {result['N']} is not the components run's committed refit, N {comp['committed']['N']}")
        missing = [s for s in (result["run"], f"top {k}", f"{tokens:,} tokens") if s not in a.name]
        if missing:
            raise ValueError(f"--name {a.name!r} does not name {missing}: the commit is the top {k} refitted with {tokens:,} tokens ({result['run']})")
        beat["curve"] = {"run": result["run"], "items": len(comp["subset"]["ids"]), "subset_seed": comp["subset"]["seed"],
                         "per_task": comp["subset"]["per_task"], "S": round(comp["subset"]["S"]["C"], 2),
                         "P0": round(comp["reproduce"]["C_here"], 2), "refit_tokens": comp["refit_cfg"]["max_tokens"],
                         "points": [{"kind": p["kind"], "k": p["k"], "seed": p["seed"], "refit": p["refit"], "N": p["N"], "C": round(p["C"], 2)}
                                    for p in comp["curve"] + comp["refit"]]}
        beat["source"] += "; curve from components.json"
    print(json.dumps(beat, indent=1))


if __name__ == "__main__":
    main()
