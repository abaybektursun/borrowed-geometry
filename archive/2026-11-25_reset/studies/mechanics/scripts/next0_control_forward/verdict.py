"""Verdict of the control forward (mechanics NEXT item 0) on infra/neurons. Reads the screen bank and run 1's signatures; NumPy only.
    python3 -I studies/mechanics/scripts/next0_control_forward/verdict.py --bank <screen job out> --run1 <run 1 dir> --out <dir>
Per sign, the family is run 1's top 100 neurons beyond its E line (sets.top_cells); d = sign x (E_repeat - E_natural) per neuron; the median
over the family with a bootstrap over neurons (rules.boot_units, 2,000 draws, seed 0), read by rules.three_way against rules.py's line.
Gates: the screen job's four, plus known_E (E_repeat reproduces run 1's E; failing input E_shuffled in its place) and family (each family
holds 100 neurons; failing input a line above every E). Exit by rules.exit_code: 0 read, 1 a failing input passed, 3 known_E missed,
4 a rule cancelled, 5 an incomplete bank.
"""
import argparse
import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[4]))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import rules as RU  # noqa: E402
from infra.neurons import banks as B  # noqa: E402
from infra.neurons import rules as R  # noqa: E402
from infra.neurons import sets as S  # noqa: E402


def families(E1, valid, line: float, n: int) -> dict:
    return {sg: S.top_cells(sg * E1, valid & (sg * E1 > line), n) for sg in (1, -1)}


def verdict(bank, run1) -> tuple:
    miss = B.missing(bank, ["metrics.json", "screen.npz"]) + B.missing(run1, ["signatures.npz", "families.json"])
    m = B.read_json(pathlib.Path(bank) / "metrics.json") if not miss else {}
    if miss or m["status"] != "done":
        return {"missing": miss}, 5
    z, sig = np.load(pathlib.Path(bank) / "screen.npz"), np.load(pathlib.Path(run1) / "signatures.npz")
    s, valid, E1 = sig["s"].astype(np.float64), sig["valid"].astype(bool), sig["E"].astype(np.float64)
    E = {k: (z[f"{k}__D"] - z["A__D"]) / s for k in ("repeat", "shuffled", "reversed", "natural")}
    line = B.read_json(pathlib.Path(run1) / "families.json")["lines"]["E"]
    fam = families(E1, valid, line, RU.N_TOP)
    gates = {k: m["gates"][k] for k in RU.SCREEN_GATES}
    cells = tuple(np.array(fam[1]).T) if fam[1] else None
    gap = lambda k: float(np.median(np.abs(E[k][cells] - E1[cells])) / np.median(np.abs(E1[cells]))) if cells else float("nan")
    gates["known_E"] = R.gate(gap("repeat"), gap("repeat") <= RU.KNOWN_TOL, gap("shuffled"), gap("shuffled") > RU.KNOWN_TOL,
                              "E_shuffled in place of E_repeat", 0.0, None, ["screen.npz", "signatures.npz"])
    n_fam, n_fail = min(len(f) for f in fam.values()), min(len(f) for f in families(E1, valid, float(np.nanmax(np.abs(E1))), RU.N_TOP).values())
    gates["family"] = R.gate(n_fam, n_fam == RU.N_TOP, n_fail, n_fail < RU.N_TOP, "a line above every E", None, "a count", ["signatures.npz"])
    rules, reported = {}, {}
    for name, r in RU.RULES.items():
        sg = r["family"]

        def read(kind, sg=sg):
            rows = [{"cell": c, "d": sg * (E["repeat"][c] - E[kind][c])} for c in fam[sg]]
            b = R.boot_units(rows, lambda x: x["cell"], R.median_of("d"))
            return {**b, "reading": R.three_way(b["lo"], b["hi"], RU.LINE, RU.LINE, labels=RU.LABELS)}
        rules[name] = R.rule(name, gates, r["needs"], lambda: read(r["kind"]))
        reported[name] = {k: read(k) for k in RU.REPORTED} if rules[name]["reading"] != "cancelled" else {}
    code, why = R.exit_code(gates, rules, known_ok=gates["known_E"]["pass"])
    loss = {k: m["cases"][k]["mean_loss_pass2"] for k in m["cases"]}
    return {"gates": gates, "rules": rules, "reported": reported, "mean_loss_pass2": loss, "exit": code, "exit_reason": why,
            "inputs": {"bank": str(bank), "run1": str(run1), "items_sha256": m["items_sha256"]}}, code


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--bank", required=True)
    ap.add_argument("--run1", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    v, code = verdict(a.bank, a.run1)
    if code != 5:
        pathlib.Path(a.out).mkdir(parents=True, exist_ok=True)
        (pathlib.Path(a.out) / "verdict.json").write_text(json.dumps(v, indent=1, default=float))
        for k, g in v["gates"].items():
            print(f"GATE {k}: {g['value']} -> {'pass' if g['pass'] else 'FAIL'} (failing input: {g['failing_input']['value']} -> "
                  f"{'fails' if g['failing_input_failed'] else 'DID NOT FAIL'})")
        for k, r in v["rules"].items():
            print(f"RULE {k}: {r['reading']}" + (f" | d {R.fmt(r)} over {r['n_units']} neurons" if r["reading"] != "cancelled" else f" | {r['gates_failed']}"))
    print(f"VERDICT EXIT {code}" + ("" if code != 5 else f": the bank is incomplete {v['missing']}"))
    sys.exit(code)
