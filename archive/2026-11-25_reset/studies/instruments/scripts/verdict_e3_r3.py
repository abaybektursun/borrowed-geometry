"""INSTRUMENTS E3 rule R3 (H_read, studies/instruments/SPEC_instruments.md §5.4): STUB. The reader stage (driver-defined sets read by the E0 reader)
is built after the capture; this script holds its place and its exit code.

    uv run --no-project --with numpy python studies/instruments/scripts/verdict_e3_r3.py [--responses <collected batch>] [--partitions <partitions.json>]

Exit 5 when an input is absent (the reader batch has not been collected, or the partitions are not written). With both present it stops with
NotImplementedError: R3 is written with the reader stage's request builder, not before.
"""
import argparse
import pathlib
import sys

REPO = pathlib.Path(__file__).resolve().parents[3]
E3 = REPO / "studies/instruments/results/e3"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--responses", default=str(E3 / "reader/explain/responses/inst3-coherence.jsonl"))
    ap.add_argument("--partitions", default=str(E3 / "partitions.json"))
    a = ap.parse_args()
    absent = [p for p in (a.responses, a.partitions) if not pathlib.Path(p).exists()]
    if absent:
        print(f"BANK_INCOMPLETE: R3's inputs absent: {absent}")
        sys.exit(5)
    raise NotImplementedError("R3 (H_read) is written with the E3 reader stage")


if __name__ == "__main__":
    main()
