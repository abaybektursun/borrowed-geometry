"""Dump last eval row per run.

Usage: python -m scripts.summarize_metrics [glob]
"""
import glob
import json
import sys


def main():
    pat = sys.argv[1] if len(sys.argv) > 1 else "results/Distill_*_s42/42/metrics.json"
    for f in sorted(glob.glob(pat)):
        try:
            d = json.load(open(f))
            e = d["eval"]
            if not e:
                print(f"{f} — no eval yet")
                continue
            last = e[-1]
            step = last["step"]
            err = last["per_length_err"]
            err_str = " ".join(f"L{L}={v:.4f}" for L, v in err.items())
            print(f"{f:<70} step={step:>6}  {err_str}")
        except Exception as exc:
            print(f"{f} — err: {exc}")


if __name__ == "__main__":
    main()
