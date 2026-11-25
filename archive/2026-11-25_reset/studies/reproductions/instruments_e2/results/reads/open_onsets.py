"""READ_e2: print the text at the rep flag's onset for a seeded sample of rep-flagged answers (base 14, E 8, P64 8), and after it, so a
reader can judge loop against legitimate repetition. The token onset is mapped to characters by the answer's own characters per token;
inside +-900 characters the earliest 20-character string (at least 12 non-space characters) found at i, i+P, i+2P (20 <= P <= 120) is
shown with 150 characters before and 450 after, plus the answer's last 160 characters. Own code; prints only."""
import json
import pathlib
import random

BANK = pathlib.Path("/Users/abaybektursun/projects/interp_research/studies/instruments/results/e2/bank")


def hit(t, c):
    lo, hi = max(0, c - 900), min(len(t), c + 900)
    for i in range(lo, hi):
        s = t[i:i + 20]
        if len(s.replace(" ", "").replace("\n", "")) < 12:
            continue
        for P in range(20, 121):
            if t[i + P:i + P + 20] == s and t[i + 2 * P:i + 2 * P + 20] == s:
                return i
    return None


for a, k in (("base", 14), ("E", 8), ("P64", 8)):
    rows = [json.loads(l) for l in open(BANK / f"gen_{a}/generations/{a}.jsonl")]
    flagged = [r for r in rows if r["rep"]]
    for r in random.Random(7).sample(flagged, k):
        t = r["text"]
        c = int(len(t) * r["onset_first"] / r["n_new"])
        i = hit(t, c)
        print(f"===== {a} pi {r['problem_index']} onset {r['onset_first']} period {r['onset_second'] - r['onset_first']} n_new {r['n_new']} eos {r['eos']} "
              f"acc {r['accuracy']} boxed {r['boxed_content']!r} gold {r['answer']!r}")
        print(repr(t[max(0, (i if i is not None else c) - 150):(i if i is not None else c) + 450]))
        print("  TAIL:", repr(t[-160:]))
