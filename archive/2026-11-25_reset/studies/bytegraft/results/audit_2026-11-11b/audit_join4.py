"""Audit of join_4 from the stored rows (no model run).

python3 -I audit_join4.py <join_4 decodes.jsonl> <join_4 metrics.json> <join_3 decodes.jsonl> <published.jsonl> <out.json>

Strict flags re-scored from text and gold; means; shares of the gain (x - O) / (all - O) with an own bootstrap (10,000 draws within
task, seed 5, draws with a gain <= 0 left out and counted); the interaction of the two layer ranges at the deciding rows,
share(deciding) - share(late) - share(early), and the item patterns behind it; the row shares behind "3% of the carried rows"; the
part of the F join's landed size (the quantity join_3's size match equalizes) that sits at the last prompt row at the first step.
"""
import collections
import json
import random
import sys

dec_p, met_p, j3_p, pub_p, out_p = sys.argv[1:6]
rows = [json.loads(x) for x in open(dec_p, encoding="utf-8") if x.strip()]
met = json.load(open(met_p))["steps"]
pub = {x["id"]: x for x in (json.loads(y) for y in open(pub_p, encoding="utf-8") if y.strip())}
by = collections.defaultdict(dict)
for r in rows:
    by[r["id"]][r["condition"]] = r
j3 = collections.defaultdict(dict)
for r in (json.loads(x) for x in open(j3_p, encoding="utf-8") if x.strip()):
    j3[r["id"]][r["condition"]] = r
ids = sorted(by)
assert len(ids) == 480 and sorted(j3) == ids
COND = ["O", "all", "context", "deciding", "deciding_late", "deciding_early", "F"]
task = {i: by[i]["O"]["task"] for i in ids}
TASKS = sorted(set(task.values()))
WORD = [t for t in TASKS if t.endswith("_word")]

flag, differ = {c: {} for c in COND}, collections.Counter()
for i in ids:
    g = pub[i]["gold"]
    gg = (g + (' "' if g.startswith(" ") else '"')).encode("utf-8")
    for c in COND:
        f = by[i][c]["generated"].encode("latin-1")[:len(gg)] == gg
        flag[c][i] = f
        differ[c] += f != bool(by[i][c]["correct"])
repro = {c: sum(by[i][c]["generated"] != j3[i][c]["generated"] for i in ids) for c in ("O", "all", "F")}
per_task_ids = {t: [i for i in ids if task[i] == t] for t in TASKS}


def mean(c, s, group):
    per = collections.defaultdict(list)
    for i in s:
        per[task[i]].append(flag[c][i])
    return sum(sum(per[t]) / len(per[t]) for t in group) / len(group)


rng = random.Random(5)
DRAWS = 10000
samples = [[rng.choice(per_task_ids[t]) for t in TASKS for _ in per_task_ids[t]] for _ in range(DRAWS)]
JOINS = ["context", "deciding", "deciding_late", "deciding_early"]
out = {}
for gname, group in (("12", TASKS), ("word", WORD)):
    point = {c: mean(c, ids, group) for c in COND}
    gain = point["all"] - point["O"]
    shares = {c: (point[c] - point["O"]) / gain for c in JOINS}
    boot = collections.defaultdict(list)
    dropped = 0
    for s in samples:
        m = {c: mean(c, s, group) for c in ["O", "all"] + JOINS}
        g = m["all"] - m["O"]
        if g <= 0:
            dropped += 1
            continue
        sh = {c: (m[c] - m["O"]) / g for c in JOINS}
        for c in JOINS:
            boot[c].append(sh[c])
        boot["interaction"].append(sh["deciding"] - sh["deciding_late"] - sh["deciding_early"])
        boot["late_minus_two_thirds"].append(sh["deciding_late"] - 2 / 3)
    q = lambda v: [round(sorted(v)[int(0.025 * len(v))], 3), round(sorted(v)[int(0.975 * len(v)) - 1], 3)]    # noqa: E731
    out[gname] = {"means": {c: round(point[c], 4) for c in COND}, "gain": round(gain, 4),
                  "shares": {c: {"share": round(shares[c], 4), "ci": q(boot[c])} for c in JOINS},
                  "interaction_share": {"value": round(shares["deciding"] - shares["deciding_late"] - shares["deciding_early"], 4),
                                        "ci": q(boot["interaction"])},
                  "share_late_ge_two_thirds_in_bootstrap": round(sum(x >= 0 for x in boot["late_minus_two_thirds"]) / len(boot["late_minus_two_thirds"]), 3),
                  "draws_dropped_gain_le_0": dropped}
    # items needed to move the late share over 2/3 in this group (each item moves its task mean by 1/40, the group mean by 1/(40 n))
    n_t = len(group)
    out[gname]["items_to_cross_two_thirds"] = round((2 / 3 * gain - (point["deciding_late"] - point["O"])) * 40 * n_t, 2)

# item patterns at the deciding rows
pat = collections.Counter()
for i in ids:
    pat[(int(flag["deciding_late"][i]), int(flag["deciding_early"][i]), int(flag["deciding"][i]), int(flag["O"][i]))] += 1
patterns = {f"late{a}_early{b}_deciding{c}_O{d}": n for (a, b, c, d), n in sorted(pat.items())}
synergy = sum(n for (a, b, c, d), n in pat.items() if c and not a and not b and not d)
redundant = sum(n for (a, b, c, d), n in pat.items() if a and b and not d)

# row shares
share_steps = {c: [] for c in ["all", "context", "deciding"]}
distinct_last = []
for i in ids:
    for c in share_steps:
        share_steps[c] += [s["carried_share"] for s in by[i][c]["steps"]]
    st = by[i]["deciding"]["steps"]
    distinct_last.append(st[-1]["carried_share"] / by[i]["all"]["steps"][-1]["carried_share"])
mean_share = {c: round(sum(v) / len(v), 4) for c, v in share_steps.items()}
# landed size at the last prompt row: at layer 0 the host's input is the same in `all` and `deciding` at the first step
lp = []
lp_all_layers = []
for i in ids:
    a0, d0 = by[i]["all"]["steps"][0]["landed"], by[i]["deciding"]["steps"][0]["landed"]
    if a0[0] > 0:
        lp.append((d0[0] / a0[0]) ** 2)
    lp_all_layers.append(sum(x * x for x in d0) / sum(x * x for x in a0))
pct = lambda v: {q_: round(sorted(v)[min(len(v) - 1, int(q_ / 100 * len(v)))], 4) for q_ in (5, 50, 95)}    # noqa: E731
result = {"strict_flags_differ": dict(differ), "text_differs_from_join_3": repro, "groups": out,
          "item_patterns_late_early_deciding_O": patterns, "items_right_only_with_both_ranges_together": synergy,
          "items_right_with_either_range_alone_O_wrong": redundant,
          "carried_share_mean_over_steps": mean_share, "deciding_over_all_mean": round(mean_share["deciding"] / mean_share["all"], 4),
          "deciding_over_all_at_last_step_per_item": pct(distinct_last),
          "last_prompt_row_share_of_F_squared_landed_layer0_first_step": pct(lp),
          "last_prompt_row_share_of_F_squared_landed_sum_layers_first_step": pct(lp_all_layers),
          "stored_shares": {g: {c: met["summary"]["strict_readings"]["all" if g == "12" else "word"]["shares"][c]["share"] for c in JOINS}
                            for g in ("12", "word")}}
json.dump(result, open(out_p, "w"), indent=1)
print(json.dumps(result, indent=1))
