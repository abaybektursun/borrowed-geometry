"""Audit of heads_1 part 2 (and the top-16 overlap) from its stored per-item rows (no model).

Data: results/bytegraft/heads/heads_1/out/{part2_items.jsonl,metrics.json}; explore/explore_pre_3/out/F_dev/items.parquet;
bank/smoke_7/season_1/dev.jsonl.
    python audit_heads.py <DATA> <out.json>
"""
import collections
import json
import sys

import numpy as np
import pandas as pd

DATA, OUT = sys.argv[1], sys.argv[2]
rng = np.random.default_rng(13)
load = lambda p: [json.loads(x) for x in open(p)]     # noqa: E731
rows = load(f"{DATA}/heads/heads_1/out/part2_items.jsonl")
m = json.load(open(f"{DATA}/heads/heads_1/out/metrics.json"))["steps"]
dev = {x["id"]: x for x in load(f"{DATA}/bank/dev.jsonl")}
fdev = {r["id"]: r for r in pd.read_parquet(f"{DATA}/rows/F_dev.parquet").to_dict("records")}
n = len(rows)
D = rng.integers(0, n, (10000, n))


def ci(v):
    v = np.asarray(v, dtype=float)
    b = v[D].mean(1)
    return {"mean": float(v.mean()), "lo": float(np.percentile(b, 2.5)), "hi": float(np.percentile(b, 97.5))}


def ratio(num, den):
    num, den = np.asarray(num, float), np.asarray(den, float)
    b = num[D].mean(1) / den[D].mean(1)
    return {"share": float(num.mean() / den.mean()), "lo": float(np.percentile(b, 2.5)), "hi": float(np.percentile(b, 97.5))}


host = np.array([r["host"] for r in rows])
allf = np.array([r["all_F"]["logodds"] for r in rows])
alls = np.array([r["all_S"]["logodds"] for r in rows])
op0 = np.array([r["o_p0"]["logodds"] for r in rows])
out = {"n": n, "by_task": dict(collections.Counter(r["task"] for r in rows)),
       "host_pick_gold": sum(r["host_pick_gold"] for r in rows),
       "pick_gold": {"all_F": ci([r["all_F"]["pick_gold"] for r in rows]), "all_S": ci([r["all_S"]["pick_gold"] for r in rows]),
                     "O+P0": ci([r["o_p0"]["pick_gold"] for r in rows])},
       "pick_gold_counts": {"all_F": sum(r["all_F"]["pick_gold"] for r in rows), "all_S": sum(r["all_S"]["pick_gold"] for r in rows),
                            "O+P0": sum(r["o_p0"]["pick_gold"] for r in rows)},
       "change": {"all_F": ci(allf - host), "all_S": ci(alls - host), "O+P0": ci(op0 - host)},
       "host_mean": float(host.mean()),
       "top_share_of_all_heads": {k: ratio([r["top"][k]["logodds"] - r["host"] for r in rows], allf - host) for k in ("16", "32", "64", "128")},
       "random16_share": [ratio([r["random"][s]["16"] - r["host"] for r in rows], allf - host) for s in ("0", "1", "2")],
       "random64_share": [ratio([r["random"][s]["64"] - r["host"] for r in rows], allf - host) for s in ("0", "1", "2")],
       "deciding_carried": sum(r["deciding_carried"] for r in rows), "shared_share_mean": float(np.mean([r["shared_share"] for r in rows])),
       "first_token_items": sum(r["start"] == 0 and r["o_first_error"] == 0 for r in rows),
       "o_first_error_zero": sum(r["o_first_error"] == 0 for r in rows)}
# the selection: word tasks, F right, O wrong at the read position (host pick not gold)
out["selection"] = {"all_word_tasks": all(r["task"] in ("contains_word", "del_word", "ins_word", "sub_word", "swap_word") for r in rows),
                    "F_correct_on_all": all(bool(fdev[r["id"]]["correct"]) for r in rows)}
# part 2 against part 1's fit halves (the order was chosen there)
fit = set(m["items"]["part1"]["F"]["fit"]) | set(m["items"]["part1"]["S+P0"]["fit"])
fit_units = {dev[i]["word_or_sentence"] for i in fit}
out["part2_vs_part1_fit"] = {"ids": len(fit & {r["id"] for r in rows}), "units": sum(dev[r["id"]]["word_or_sentence"] in fit_units for r in rows)}
clean = [k for k, r in enumerate(rows) if dev[r["id"]]["word_or_sentence"] not in fit_units]
D_clean = rng.integers(0, len(clean), (10000, len(clean)))
num = np.array([rows[k]["top"]["16"]["logodds"] - rows[k]["host"] for k in clean])
den = np.array([allf[k] - host[k] for k in clean])
b = num[D_clean].mean(1) / den[D_clean].mean(1)
out["top16_share_items_outside_fit_units"] = {"n": len(clean), "share": float(num.mean() / den.mean()), "lo": float(np.percentile(b, 2.5)),
                                              "hi": float(np.percentile(b, 97.5)),
                                              "all_F_pick_gold": float(np.mean([rows[k]["all_F"]["pick_gold"] for k in clean]))}
# top-16 overlap of the two donors' orders
fo = [tuple(x) for x in m["part1_F_fit"]["order"][:16]]
so = [tuple(x) for x in m["part1_S+P0_fit"]["order"][:16]]
out["top16_overlap"] = sorted(set(fo) & set(so))
out["top16_overlap_n"] = len(out["top16_overlap"])
out["top16_F"], out["top16_SP0"] = fo, so
# a structured null the uniform null leaves out: both orders share S's gradient. How concentrated is each donor's mean score? If a
# few heads dominate both mean-score maps, overlap follows from the host side. Share of the summed positive score in the top 16.
for d in ("F", "S+P0"):
    s = np.array(m[f"part1_{d}_fit"]["mean_score"]).ravel()
    out[f"top16_share_of_positive_score_{d}"] = float(np.sort(s)[::-1][:16].sum() / s[s > 0].sum())
sf = np.array(m["part1_F_fit"]["mean_score"]).ravel()
ss = np.array(m["part1_S+P0_fit"]["mean_score"]).ravel()
out["mean_score_correlation_F_SP0"] = float(np.corrcoef(sf, ss)[0, 1])
out["fit_items_shared_between_donors"] = len(set(m["items"]["part1"]["F"]["fit"]) & set(m["items"]["part1"]["S+P0"]["fit"]))
json.dump(out, open(OUT, "w"), indent=1)
print(json.dumps({k: v for k, v in out.items() if k not in ("top16_F", "top16_SP0")}, indent=None)[:4000])
