"""Dump best-checkpoint-per-length table for every Distill_* run.

Best checkpoint = eval row minimising bit_err at that length; we report
(step, bit_err) pairs.
"""
import glob
import json
import sys


def main():
    pat = sys.argv[1] if len(sys.argv) > 1 else "results/Distill_*/*/metrics.json"
    rows = []
    for f in sorted(glob.glob(pat)):
        d = json.load(open(f))
        e = d.get("eval", [])
        if not e:
            continue
        lengths = list(e[0]["per_length_err"].keys())
        best_per_L = {}
        for row in e:
            for L in lengths:
                err = row["per_length_err"][L]
                if L not in best_per_L or err < best_per_L[L][1]:
                    best_per_L[L] = (row["step"], err)
        # Parse identifier from path
        # results/<tag>/<seed>/metrics.json
        parts = f.split("/")
        tag = parts[-3]
        seed = parts[-2]
        rows.append((tag, seed, best_per_L))

    # Print compact table
    if not rows:
        print("no runs found")
        return
    # Collect all lengths seen
    all_lengths = sorted({int(L) for _, _, bp in rows for L in bp})
    header = "tag/seed".ljust(54) + " | " + " | ".join(f"L{L:>3} (step)".center(14) for L in all_lengths)
    print(header)
    print("-" * len(header))
    for tag, seed, bp in rows:
        row = f"{tag}/{seed}".ljust(54)
        for L in all_lengths:
            if str(L) in bp:
                step, err = bp[str(L)]
                row += f" | {err:5.4f}@{step:>5}"
            else:
                row += f" | {'':>14}"
        print(row)


if __name__ == "__main__":
    main()
