"""READ_e2: a character-level analogue of the rep flag, to test whether the token-level flag misses loops that repeat the same text in
other token segmentations (the presence penalty rewards that), and whether R depends on the flag's level. Own code.

Text flag: a 22-character string occurring at i, i+P and i+2P, 22 <= P <= 100 (about the token rule's 10-gram and 10 <= d <= 45 at
the bank's 2.2 characters per token). Writes recount_e2_text.json beside this file.
"""
import json
import pathlib

import numpy as np

BANK = pathlib.Path("/Users/abaybektursun/projects/interp_research/studies/instruments/results/e2/bank")
OUT = pathlib.Path(__file__).resolve().parent / "recount_e2_text.json"
ARMS = ["base", "E", "D", "A", "P16", "P64", "P256", "R_norm", "R_KL"]
L, PMIN, PMAX = 22, 22, 100


def text_onset(text):
    x = np.frombuffer(text.encode("utf-32-le"), dtype=np.uint32).astype(np.int64)
    if x.size < L + 2 * PMIN:
        return None
    w = np.lib.stride_tricks.sliding_window_view(x, L)
    h = (w * np.array([pow(1000003, k, 2 ** 31 - 1) for k in range(L)], dtype=np.int64)).sum(1)
    best = None
    for P in range(PMIN, PMAX + 1):
        if 2 * P >= h.size:
            break
        m = np.flatnonzero((h[:-2 * P] == h[P:-P]) & (h[P:-P] == h[2 * P:]))
        for i in m:
            if best is not None and i >= best:
                break
            if (w[i] == w[i + P]).all() and (w[i] == w[i + 2 * P]).all():
                best = int(i)
                break
    return best


def main():
    out = {}
    flags = {}
    for a in ARMS:
        rows = sorted((json.loads(l) for l in open(BANK / f"gen_{a}/generations/{a}.jsonl")), key=lambda r: r["problem_index"])
        tok = np.array([r["rep"] for r in rows], float)
        txt_on = [text_onset(r["text"]) for r in rows]
        txt = np.array([o is not None for o in txt_on], float)
        flags[a] = (tok, txt)
        out[a] = {"rep_token": round(float(tok.mean()), 4), "rep_text": round(float(txt.mean()), 4),
                  "token_only": int(((tok == 1) & (txt == 0)).sum()), "text_only": int(((tok == 0) & (txt == 1)).sum()),
                  "text_only_examples": [rows[i]["problem_index"] for i in np.flatnonzero((tok == 0) & (txt == 1))[:5]],
                  "text_only_snippets": [rows[i]["text"][txt_on[i]:txt_on[i] + 160] for i in np.flatnonzero((tok == 0) & (txt == 1))[:3]],
                  "token_only_examples": [rows[i]["problem_index"] for i in np.flatnonzero((tok == 1) & (txt == 0))[:5]]}
    M = np.random.default_rng(1).integers(0, 300, (2000, 300))
    for a in ARMS[1:]:
        d = flags["base"][1] - flags[a][1]
        out[a]["R_text"] = [round(float(d.mean()), 4), [round(float(np.percentile(d[M].mean(1), q)), 4) for q in (2.5, 97.5)]]
    dED = (flags["base"][1] - flags["E"][1]) - (flags["base"][1] - flags["D"][1])
    out["R4_text_E_minus_D"] = [round(float(dED.mean()), 4), [round(float(np.percentile(dED[M].mean(1), q)), 4) for q in (2.5, 97.5)]]
    d6 = flags["R_norm"][1] - flags["R_KL"][1]
    out["R6_text_KL_minus_norm"] = [round(float(d6.mean()), 4), [round(float(np.percentile(d6[M].mean(1), q)), 4) for q in (2.5, 97.5)]]
    OUT.write_text(json.dumps(out, indent=1))
    print(json.dumps({a: {k: v for k, v in out[a].items() if "snippet" not in k} if isinstance(out[a], dict) else out[a] for a in out}, indent=1))


if __name__ == "__main__":
    main()
