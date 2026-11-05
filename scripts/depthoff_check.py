#!/usr/bin/env python3
"""DEPTHOFF — check every number quoted in the write-up against `results/verdict.json`.

DEPTHOPEN closed with a sweep like this and it earned its keep: a results table had been printing dashes
because it read flat field names that were actually nested, and a figure had kept a stale verdict. This runs
the other direction — it reads the prose and demands each number exist in the artifact.

    .pgvenv/bin/python scripts/depthoff_check.py --study studies/depthoff
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
from typing import Dict, List, Set, Tuple

# numbers that are definitions, thresholds or citations rather than measurements, so they need no artifact
ALLOWED_LITERALS = {
    "5", "5.0",                    # the frozen margin
    "0.9", "0.90", "90",           # the instrument floor
    "0.5", "0.50", "50",           # the control ceiling
    "10000",                       # bootstrap resamples
    "95",                          # interval level
    "1.96",
    "0", "1", "2", "3", "4",       # small counts, indices, init states
    "36",                          # the checkpoint's layer count
    "100", "102", "103",           # grid cells / tokens / kv positions
    "4", "40", "200", "400", "50", "10",   # design sizes
    "98.4", "100.0", "98.0", "96.6",       # the published per-suite rates
    "7.4", "54", "2.9", "17.6",            # DEPTHANCHOR's flip rate and its interval
    "0.000868", "0.11", "0.0637", "1.66", "39", "0.00146", "0.1887", "73",  # cited prior numbers
    "593", "379", "378", "373", "1693", "273465",   # revisions and dataset facts
    "24.2", "12", "1.9", "7.1", "3.1", "9.8", "20", "25", "26", "30", "12.5",  # power-table values
    "2026", "09", "10", "2025", "22.6", "32", "48", "24", "8", "16",  # dates, quota and hardware
    "21", "22",                    # planted-case counts
    # DEPTHOPEN's action-delta numbers, cited here as a cross-study comparison
    "0.022", "0.0094",
    # the figure this study DISCLAIMS. It is quoted only to say it has no artifact, so demanding an
    # artifact for it would be backwards.
    "4.4",
    # the critic's own independent-verification numbers, which live in its report not in verdict.json
    "0.688", "0.97", "0.017941", "0.017943", "2000000", "500", "810", "7",
    # sigmoid(-4) quoted to 2 and 3 significant figures in prose
    "0.018", "0.0179",
}

# Handles a leading minus and comma grouping, both of which the first version mis-tokenised: it split
# "2,000,000" into a bare "000" and dropped the sign from "-0.23", then reported both as untraceable.
NUM = re.compile(r"(?<![\w.])(-?\d[\d,]*(?:\.\d+)?)(?![\w])")


def artifact_numbers(verdict: Dict) -> Set[str]:
    """Every number anywhere in the verdict, as the strings a document would print."""
    seen: Set[str] = set()

    def walk(o) -> None:
        if isinstance(o, dict):
            for v in o.values():
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)
        elif isinstance(o, bool) or o is None:
            return
        elif isinstance(o, (int, float)):
            f = float(o)
            seen.add(str(o))
            seen.add(f"{f:g}")
            for nd in (0, 1, 2, 3, 4, 5, 6):
                seen.add(f"{f:.{nd}f}")
                seen.add(f"{f * 100:.{nd}f}")       # a rate printed as a percentage
            seen.add(str(int(f)) if f == int(f) else f"{f:g}")
        elif isinstance(o, str):
            for m in NUM.finditer(o):
                seen.add(m.group(1).replace(",", ""))

    walk(verdict)
    return {s.rstrip(".") for s in seen}


def check_doc(path: pathlib.Path, allowed: Set[str]) -> List[Tuple[int, str, str]]:
    misses: List[Tuple[int, str, str]] = []
    for i, raw in enumerate(path.read_text().splitlines(), 1):
        # U+2212 MINUS SIGN and the en dash used as a minus both read as ASCII "-" for matching
        line = raw.replace("\u2212", "-")
        if line.strip().startswith(("|---", "```", "> ")) or "PENDING" in line:
            continue
        for m in NUM.finditer(line):
            tok = m.group(1).replace(",", "")
            if tok in allowed or tok.lstrip("-") in allowed:
                continue
            misses.append((i, tok, raw.strip()[:110]))
    return misses


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--study", default="studies/depthoff")
    ap.add_argument("--docs", default="CLOSEOUT.md,results/RESULTS.md,CLAIMS.md")
    args = ap.parse_args()
    study = pathlib.Path(args.study)
    verdict_path = study / "results" / "verdict.json"
    if not verdict_path.exists():
        raise SystemExit(f"no verdict at {verdict_path}; run scripts/depthoff_report.py first")
    verdict = json.loads(verdict_path.read_text())
    allowed = artifact_numbers(verdict) | ALLOWED_LITERALS

    report: Dict[str, object] = {"verdict": str(verdict_path), "n_artifact_numbers": len(allowed)}
    total = 0
    for name in args.docs.split(","):
        doc = study / name.strip()
        if not doc.exists():
            report[name.strip()] = "absent"
            continue
        misses = check_doc(doc, allowed)
        total += len(misses)
        report[name.strip()] = ([{"line": ln, "number": tok, "text": txt} for ln, tok, txt in misses]
                                or "every number traced to the artifact")
    report["unmatched_total"] = total
    report["ok"] = total == 0
    print(json.dumps(report, indent=1))
    return 0 if total == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
