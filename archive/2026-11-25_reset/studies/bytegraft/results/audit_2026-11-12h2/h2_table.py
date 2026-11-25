"""AUDIT h2: the table. Reads each run's h2lib output and tags every target row.

python3 -I h2_table.py <folder with the run JSONs> <out.json>

Tags. An interval is "moved" when an end moves by more than 0.01 between the job's interval and the independent one at 10,000 draws, or
an end changes side of 0 (lo > 0, hi < 0 read as in the frozen rules); else "unchanged". A row with a frozen sentence is "sentence
changes" when the most common sentence over the 50 independent seeds (2,000 draws) differs from the job's printed sentence and holds a
majority (more than 25 of 50); otherwise the row takes its intervals' tag. "outside" flags a job end outside the 50 seeds' range.
"""
import json
import os
import sys

src, out_p = sys.argv[1:3]
S, F, E = "/sentences", "strict", "edit"
# (run, label, [interval paths], sentence path or None, where the documents quote it)
TARGETS = [
    ("diff_4", "fresh: dR_11 − H alone", ["/differences/fresh dR_11-O/edit/strict/mean"], "/sentences/strict/fresh", "GRAFT 98, 344; WRITEUP 48; JOURNAL 3519, 3529"),
    ("diff_4", "fresh: dR_11 − PR_11", ["/differences/fresh dR_11-PR_11/edit/strict/mean"], "/sentences/strict/body", "GRAFT 344"),
    ("diff_4", "both sets: dR_11 − dR_11_other", ["/differences/both dR_11-dR_11_other/edit/strict/mean"], "/sentences/strict/item", "GRAFT 344"),
    ("select_1", "A − gradient top 16", ["/select/strict/differences/gradient_top16"], "/select/strict/A_vs_gradient", "GRAFT 67, 378-379"),
    ("select_1", "A − surrogate (black box)", ["/select/strict/differences/surrogate"], "/select/strict/A_vs_BB", "GRAFT 68, 378"),
    ("select_1", "A − direct-effect top 16", ["/select/strict/differences/direct_top16"], "/select/strict/A_vs_direct", "GRAFT 379"),
    ("select_2", "test: A − script_columns", ["/select2/strict/test/difference"], "/select2/strict/test/A_vs_S", "GRAFT 70, 411"),
    ("select_2", "fresh: A − script_columns", ["/select2/strict/fresh/difference"], "/select2/strict/fresh/A_vs_S", "GRAFT 70, 411"),
    ("select_2", "fresh: A − gradient top 16", ["/select2/strict/fresh/gradient_difference"], "/select2/strict/fresh/A_vs_gradient", "GRAFT 412 (sentence only)"),
    ("select_3", "greedy − A (test; fresh)", ["/select3/strict/test/greedy_minus_A", "/select3/strict/fresh/greedy_minus_A"], "/select3/strict/room",
     "GRAFT 75, 457-458; WRITEUP 71"),
    ("select_3", "A − script_raw (test; fresh)", ["/select3/strict/test/A_minus_raw", "/select3/strict/fresh/A_minus_raw"], "/select3/strict/raw",
     "GRAFT 458-459; WRITEUP 120-122 (§6); JOURNAL 3652, 3688-3692"),
]
EXTRA = json.load(open(f"{src}/targets_extra.json")) if os.path.exists(f"{src}/targets_extra.json") else []
TARGETS += [tuple(t) for t in EXTRA]


def side(v):
    """Ends rounded to 9 decimals before the comparison with 0 (a sum of float task means can print 1.7e-18 for an exact 0)."""
    return (round(v["lo"], 9) > 0, round(v["hi"], 9) < 0)


def tag_iv(j, i):
    move = max(abs(j["lo"] - i["lo"]), abs(j["hi"] - i["hi"]))
    return ("moved" if move > 0.01 + 1e-12 or side(j) != side(i) else "unchanged"), move


rows = []
cache = {}
for run, label, paths, spath, where in TARGETS:
    r = cache.setdefault(run, json.load(open(f"{src}/{run}.json")))
    ivs = []
    tags = []
    for p in paths:
        v = r["intervals"][p]
        t, mv = tag_iv(v["job"], v["ind10000"])
        tags.append(t)
        tol = 1e-9
        outside = not (v["seeds_lo"][1] - tol <= v["job"]["lo"] <= v["seeds_lo"][2] + tol and v["seeds_hi"][1] - tol <= v["job"]["hi"] <= v["seeds_hi"][2] + tol)
        ivs.append({"path": p, "job": v["job"], "stored": v["stored"], "ind2000": v["ind2000"], "ind10000": v["ind10000"],
                    "seeds_lo": v["seeds_lo"], "seeds_hi": v["seeds_hi"], "largest_end_move": round(mv, 6), "job_end_outside_seed_range": outside,
                    "reproduced": v["stored"] is not None and max(abs(v["job"][k] - v["stored"][k]) for k in ("lo", "hi")) <= 1e-9})
    tag = "moved" if "moved" in tags else "unchanged"
    sent = None
    if spath:
        s = r["strings"][spath]
        top, n = max(s["seeds"].items(), key=lambda kv: kv[1])
        sent = {"path": spath, "job": s["job"], "stored": s["stored"], "ind2000": s["ind2000"], "ind10000": s["ind10000"], "seeds": s["seeds"]}
        if top != s["job"] and n > 25:
            tag = "sentence changes"
    rows.append({"run": run, "label": label, "tag": tag, "intervals": ivs, "sentence": sent, "quoted": where})
order = {"sentence changes": 0, "moved": 1, "unchanged": 2}
rows.sort(key=lambda x: order[x["tag"]])
json.dump({"rows": rows, "counts": {k: sum(x["tag"] == k for x in rows) for k in order}}, open(out_p, "w"), indent=1, ensure_ascii=False)
f = lambda v: f"{v['mean']:+.4f} ({v['lo']:+.4f} to {v['hi']:+.4f})"      # noqa: E731
for x in rows:
    print(f"{x['tag']:16} {x['run']:9} {x['label']}")
    for v in x["intervals"]:
        print(f"{'':27} job {f(v['job'])}  ind2000 {f(v['ind2000'])}  ind10000 {f(v['ind10000'])}  seeds lo {[round(z, 4) for z in v['seeds_lo']]}"
              f" hi {[round(z, 4) for z in v['seeds_hi']]}{'  OUTSIDE' if v['job_end_outside_seed_range'] else ''}{'' if v['reproduced'] else '  NOT REPRODUCED'}")
    if x["sentence"]:
        print(f"{'':27} printed: {x['sentence']['job']} | 50 seeds: {x['sentence']['seeds']}")
print(json.dumps({k: sum(x["tag"] == k for x in rows) for k in order}))


def ends(v):
    return f"{v['lo']:+.4f} to {v['hi']:+.4f}"


md = ["| tag | run | quantity | job (as stored) | independent, 2,000 | independent, 10,000 | frozen sentence over 50 seeds | quoted |", "|---|---|---|---|---|---|---|---|"]
for x in rows:
    s = x["sentence"]
    if s is None:
        sc = "none"
    elif s["seeds"] == {s["job"]: 50}:
        sc = "printed one stays, 50 of 50"
    else:
        sc = "; ".join(f"\"{k}\" {n}" for k, n in sorted(s["seeds"].items(), key=lambda kv: -kv[1])) + f" (printed \"{s['job']}\")"
    md.append(f"| {x['tag']} | {x['run']} | {x['label']} | " + "; ".join(f"{v['job']['mean']:+.4f} ({ends(v['job'])})" + (" *" if v["job_end_outside_seed_range"] else "") for v in x["intervals"])
              + " | " + "; ".join(ends(v["ind2000"]) for v in x["intervals"]) + " | " + "; ".join(ends(v["ind10000"]) for v in x["intervals"]) + f" | {sc} | {x['quoted']} |")
open(out_p.rsplit(".", 1)[0] + ".md", "w").write("\n".join(md) + "\n")
