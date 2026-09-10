#!/usr/bin/env python3
"""DEPTHOPEN — draw SPEC §10's figures from the banked artifacts.

Assembles the two per-layer series the figure module needs (the gate per layer from R1's banked layer rows,
the depth attention mass per layer from R3) and hands them to `infra/pg/depthopen_figures.py` together with
`results/verdict.json`. Every panel that has no input is skipped and reported, so a session draws what it has.

    .pgvenv/bin/python scripts/depthopen_figures_run.py --results studies/depthopen/results
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
from typing import Dict, List

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from infra.pg import depthopen_figures as fig      # noqa: E402

ARMS = ("A0", "A1", "A2", "A3", "A4")


def gate_per_layer(results: pathlib.Path, arm: str) -> List[float]:
    """sigmoid(bias) per layer, from R1's banked per-layer rows."""
    hits = sorted(results.glob(f"arm/{arm}/*/out/r1_gate_layers_{arm}.json"))
    if not hits:
        return []
    read = json.loads(hits[-1].read_text())
    rows = [r for r in (read.get("layers") or []) if "gate_at_zero_input" in r]
    rows.sort(key=lambda r: int(r.get("layer", 0)))
    return [float(r["gate_at_zero_input"]) for r in rows]


def attention_per_layer(results: pathlib.Path, arm: str) -> List[float]:
    hits = sorted(results.glob(f"arm/{arm}/*/out/metrics.json"))
    for path in reversed(hits):
        payload = json.loads(path.read_text())
        r3 = ((payload.get("stages") or {}).get("r3") or {})
        series = r3.get("depth_mass_per_layer_median")
        if series:
            return [float(x) for x in series]
    return []


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="studies/depthopen/results")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    results = pathlib.Path(args.results)
    verdict = json.loads((results / "verdict.json").read_text())
    gates: Dict[str, List[float]] = {}
    attn: Dict[str, List[float]] = {}
    for arm in ARMS:
        g, a = gate_per_layer(results, arm), attention_per_layer(results, arm)
        if g:
            gates[arm] = g
        if a:
            attn[arm] = a
    out_dir = pathlib.Path(args.out) if args.out else results / "figures"
    report = fig.draw_all(out_dir, verdict=verdict, gate_layers=gates, attention_layers=attn)
    report["inputs"] = {"gate_layers": {k: len(v) for k, v in gates.items()},
                        "attention_layers": {k: len(v) for k, v in attn.items()}}
    (out_dir / "figures.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
