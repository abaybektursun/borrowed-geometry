"""diff_1: the numbers of the journal entry recomputed from the stored rows, asserted equal to metrics.json where it stores them.

python3 -I recompute.py <diff_1 metrics.json> <diff_1 decodes.jsonl> <map_1 decodes.jsonl> <published.jsonl> <out.json>
Inputs: s3 results/bytegraft/join/diff_1/out/{metrics.json,decodes.jsonl}; results/bytegraft/join/map_1/out/decodes.jsonl (H alone);
bank/smoke_7/season_1/published.jsonl (gold, prompt).
The label defect, handled by file order: the weight-difference arm decodes the modified host through the alone path, so its rows carry
the condition label `O`. Host `main`: the first 200 `O` rows are `main` alone, the next 200 `O` rows (after the `dF_id` block) are
`wdiff` at `main`. Host H (stage1-step1907359-tokens4001B): its 200 `O` rows are `wdiff` at H; H alone is not in the file (the job
checked it against map_1's stored rows, known answer 27), so H alone is read from map_1's rows (that host, condition `O`).
1. Strict flags: the stored `correct`, and re-scored from text and gold (the first len(gold + closing quote) bytes equal them; the
   closing quote is ` "` after a gold that starts with a space, `"` otherwise, as bytegraft_score.closing).
2. Lenient read: the text before the first double quote, stripped, equals the stripped gold.
3. Per condition: right counts per task, the mean of the four edit-task means (del_word, ins_word, sub_word, swap_word; the deciding
   quantity) and of all five, both reads; contains_word's Yes and No; decodes stopped at end of text; texts, fixed and broken against
   the alone condition of their host; H alone also on the 100-item subset. Asserted equal to `steps.summary.accuracy_host`,
   `accuracy_main`, `counts_host`, `counts_main`.
4. Paired differences on the edit tasks (x - y on the items x was decoded on): mean of task means, with a paired bootstrap interval
   (2,000 draws, items resampled within task, random.Random(20261111), 2.5th and 97.5th percentiles); fixed and broken. The means are
   asserted equal to `steps.results.diff.differences` where it stores the pair; the job's intervals are copied beside.
5. Samples: an edit item `dF_U` gets right and H alone wrong; an edit item `dF_U` gets wrong; a `dF_id` text on `main` right by the
   lenient read and wrong by the strict one.
Copied from metrics.json (not in the rows): the frozen sentences, transport cosines, the fits, rho, ties, the agreement table, `act`'s
per-layer coverage and pass, the per-tensor norms and cosines (summarized by tensor kind here), S's first-step landed over own.
"""
import collections
import json
import random
import re
import statistics
import sys

metrics, decodes, map1, published, out = sys.argv[1:6]
m = json.load(open(metrics))
SUM, RES = m["steps"]["summary"], m["steps"]["results"]["diff"]
ids = m["steps"]["items"]["ids"]
assert len(ids) == 200 and m["status"] == "ok" and all(SUM["gates"].values()) and len(SUM["gates"]) == 18
HOST = "stage1-step1907359-tokens4001B"
bank = {}
for line in open(published, encoding="utf-8"):
    r = json.loads(line)
    bank[r["id"]] = r
rows = {}
main_blocks = []                 # consecutive runs of one condition among main's rows, in file order
by_cond = collections.defaultdict(dict)
for line in open(decodes, encoding="utf-8"):
    if line.strip():
        r = json.loads(line)
        if r["host"] == "main":
            if not main_blocks or main_blocks[-1][0] != r["condition"]:
                main_blocks.append((r["condition"], []))
            main_blocks[-1][1].append(r)
        else:
            assert r["host"] == HOST and r["id"] not in by_cond[r["condition"]], (r["host"], r["condition"], r["id"])
            by_cond[r["condition"]][r["id"]] = r
assert [(c, len(b)) for c, b in main_blocks] == [("O", 200), ("dF_id", 200), ("O", 200)], [(c, len(b)) for c, b in main_blocks]
rows["main_alone"], rows["dF_id"], rows["wdiff_main"] = ({r["id"]: r for r in b} for _, b in main_blocks)
rows["wdiff_H"] = by_cond.pop("O")
rows.update(by_cond)
rows["H_alone"] = {}
for line in open(map1, encoding="utf-8"):
    if line.strip():
        r = json.loads(line)
        if r.get("host") == HOST and r["condition"] == "O":
            rows["H_alone"][r["id"]] = r
FULL = ["H_alone", "dF_idH", "dF_act", "dF_E", "dF_U", "dF_U_late", "dF_Upts", "wdiff_H", "main_alone", "dF_id", "wdiff_main"]
OTHER = ["dF_act_other", "dF_E_other", "dF_U_other", "dF_Upts_other"]
assert set(rows) == set(FULL + OTHER), sorted(rows)
assert all(set(rows[c]) == set(ids) for c in FULL)
sub = [i for i in ids if i in rows["dF_U_other"]]
assert len(sub) == 100 and all(set(rows[c]) == set(sub) for c in OTHER)
tasks = ["contains_word", "del_word", "ins_word", "sub_word", "swap_word"]
EDIT = tasks[1:]
assert sorted({bank[i]["task"] for i in ids}) == tasks


def flag(v):
    assert v in (True, False, "True", "False"), v
    return v in (True, "True")


def strict(text, gold):
    target = (gold + (' "' if gold.startswith(" ") else '"')).encode("utf-8")
    return text.encode("latin-1")[:len(target)] == target


def answer(text):
    return text.encode("latin-1").decode("utf-8", "replace").split('"', 1)[0].strip()


reads = {"strict": {}, "lenient": {}}
for c, rs in rows.items():
    reads["strict"][c] = {i: flag(r["correct"]) for i, r in rs.items()}
    assert {i: strict(r["generated"], bank[i]["gold"]) for i, r in rs.items()} == reads["strict"][c], c
    reads["lenient"][c] = {i: answer(r["generated"]) == bank[i]["gold"].strip() for i, r in rs.items()}


def mean_of(v, xs, ts):
    per = [[v[i] for i in xs if bank[i]["task"] == t] for t in ts]
    return sum(sum(p) / len(p) for p in per) / len(ts)


base_of = lambda c: "main_alone" if c in ("main_alone", "dF_id", "wdiff_main") else "H_alone"     # noqa: E731
conds = {}
for c, rs in rows.items():
    xs = [i for i in ids if i in rs]
    cw = [answer(rs[i]["generated"]) for i in xs if bank[i]["task"] == "contains_word"]
    b = base_of(c)
    conds[c] = {"items": len(xs),
                **{r: {"right_per_task": {t: sum(reads[r][c][i] for i in xs if bank[i]["task"] == t) for t in tasks},
                       "edit_mean": mean_of(reads[r][c], xs, EDIT), "all_mean": mean_of(reads[r][c], xs, tasks)} for r in reads},
                "contains_word_yes_no": [cw.count("Yes"), cw.count("No")],
                "stopped_at_end_of_text": sum(rs[i]["stop"] == "eos" for i in xs)}
    if c != b:
        conds[c].update({"texts_differ_from_alone": sum(rs[i]["generated"] != rows[b][i]["generated"] for i in xs),
                         "fixed_vs_alone": sum(reads["strict"][c][i] and not reads["strict"][b][i] for i in xs),
                         "broken_vs_alone": sum(reads["strict"][b][i] and not reads["strict"][c][i] for i in xs)})
conds["H_alone"]["on_subset"] = {r: {"right_per_task": {t: sum(reads[r]["H_alone"][i] for i in sub if bank[i]["task"] == t) for t in tasks},
                                     "edit_mean": mean_of(reads[r]["H_alone"], sub, EDIT)} for r in reads}
job_name = {"H_alone": ("accuracy_host", "O"), "wdiff_H": ("accuracy_host", "wdiff"), "main_alone": ("accuracy_main", "O"),
            "dF_id": ("accuracy_main", "dF_id"), "wdiff_main": ("accuracy_main", "wdiff")}
for c in conds:
    k, n = job_name.get(c, ("accuracy_host", c))
    for r in reads:
        assert abs(conds[c][r]["edit_mean"] - SUM[k][n]["edit"][r]["mean"]) < 1e-12, (c, r)
        assert abs(conds[c][r]["all_mean"] - SUM[k][n]["all"][r]["mean"]) < 1e-12, (c, r)
    if c not in ("H_alone", "main_alone"):
        ck = SUM["counts_main" if k == "accuracy_main" else "counts_host"][n]
        assert [conds[c]["texts_differ_from_alone"], conds[c]["fixed_vs_alone"], conds[c]["broken_vs_alone"],
                conds[c]["stopped_at_end_of_text"], conds[c]["contains_word_yes_no"]] == \
            [ck["texts_differ"], ck["fixed"], ck["broken"], ck["stopped_at_end_of_text"], ck["contains_word_yes_no"]], (c, ck)

rng = random.Random(20261111)


def draws(xs):
    pos = {t: [i for i in xs if bank[i]["task"] == t] for t in EDIT}
    return [{t: [rng.choice(p) for _ in p] for t, p in pos.items()} for _ in range(2000)]


DR = {"full": draws(ids), "sub": draws(sub)}


def pct(v, q):
    s = sorted(v)
    k = (len(s) - 1) * q / 100
    lo = int(k)
    return s[lo] + (s[min(lo + 1, len(s) - 1)] - s[lo]) * (k - lo)


def paired(x, y, rule="strict"):
    xs = [i for i in ids if i in rows[x] and i in rows[y]]
    d = {i: reads[rule][x][i] - reads[rule][y][i] for i in xs}
    boot = [sum(sum(d[i] for i in dr[t]) / len(dr[t]) for t in EDIT) / len(EDIT) for dr in DR["sub" if len(xs) == 100 else "full"]]
    e = [i for i in xs if bank[i]["task"] in EDIT]
    return {"mean": mean_of(d, xs, EDIT), "lo": pct(boot, 2.5), "hi": pct(boot, 97.5), "edit_items": len(e),
            "fixed": sum(reads[rule][x][i] and not reads[rule][y][i] for i in e),
            "broken": sum(reads[rule][y][i] and not reads[rule][x][i] for i in e)}


PAIRS = {"R": ("dF_id", "main_alone"), "Rw": ("wdiff_main", "main_alone"), "wdiff_H": ("wdiff_H", "H_alone"),
         "dF_idH-O": ("dF_idH", "H_alone")}
for mp in ["dF_act", "dF_E", "dF_U", "dF_U_late", "dF_Upts"]:
    oth = "dF_U_other" if mp == "dF_U_late" else mp + "_other"
    PAIRS.update({f"{mp}-O": (mp, "H_alone"), f"{mp}-dF_idH": (mp, "dF_idH"), f"{mp}-other": (mp, oth)})
for c in OTHER:
    PAIRS[f"{c}-O"] = (c, "H_alone")
differences = {}
for name, (x, y) in PAIRS.items():
    differences[name] = {r: paired(x, y, r) for r in reads}
    job = RES["differences"][name]["edit"]
    for r in reads:
        assert abs(differences[name][r]["mean"] - job[r]["mean"]["mean"]) < 1e-12, (name, r)
        differences[name][r]["job_interval"] = [job[r]["mean"]["lo"], job[r]["mean"]["hi"]]
differences["dF_U-dF_U_late (not in the job)"] = {r: paired("dF_U", "dF_U_late", r) for r in reads}


def sample(i, cs):
    return {"id": i, "prompt_last_line": bank[i]["context"].split("\n")[-1], "gold": bank[i]["gold"],
            **{c: {"text": rows[c][i]["generated"], "strict": reads["strict"][c][i], "lenient": reads["lenient"][c][i],
                   "stop": rows[c][i]["stop"]} for c in cs if i in rows[c]}}


edit = [i for i in ids if bank[i]["task"] in EDIT]
HC = ["H_alone", "dF_idH", "dF_U", "dF_U_late", "dF_U_other", "dF_Upts", "dF_E", "dF_act", "wdiff_H"]
samples = {"dF_U_right_H_alone_wrong": sample(next(i for i in edit if reads["strict"]["dF_U"][i] and not reads["strict"]["H_alone"][i]), HC),
           "dF_U_wrong": sample(next(i for i in edit if not reads["strict"]["dF_U"][i]), HC),
           "dF_id_on_main_lenient_right_strict_wrong": sample(next(i for i in edit if reads["lenient"]["dF_id"][i] and not reads["strict"]["dF_id"][i]),
                                                              ["main_alone", "dF_id", "wdiff_main"])}
kinds = collections.defaultdict(list)
for t in RES["host_facts"]["tensors"]:
    kinds[re.sub(r"^model\.layers\.\d+\.", "", t["name"])].append(t)
tensor_kinds = {k: {"tensors": len(v), "cosine_min_median_max": [min(x["cosine"] for x in v), statistics.median(x["cosine"] for x in v),
                                                                  max(x["cosine"] for x in v)],
                    "norm_host_over_main_min_median_max": [min(x["norm_host"] / x["norm_main"] for x in v),
                                                           statistics.median(x["norm_host"] / x["norm_main"] for x in v),
                                                           max(x["norm_host"] / x["norm_main"] for x in v)]} for k, v in kinds.items()}
fit = m["steps"]["diff_fit"]
copied = {"sentences": SUM["diff_sentences"]["maps"], "wdiff_sentence": SUM["diff_sentences"]["wdiff"],
          "transport_cosine": SUM["transport_cosine"], "token_fits": fit["tokens"], "rho": fit["rho"], "tied_and_shapes": fit["tied_and_shapes"],
          "token_fit_rows": fit["token_fit_rows"], "token_heldout_rows": fit["token_heldout_rows"],
          "act_layers": [{k: r[k] for k in ("layer", "lambda_factor", "lambda_edge", "ridge", "identity", "mean_predictor", "shuffled",
                                            "coverage", "pass")} for r in fit["act"]],
          "agreement": RES["agreement"], "distance": RES["host_facts"]["distance"],
          "s_landed_over_own_first_step": RES["host_facts"]["s_landed_over_own_first_step"]}
result = {"items": len(ids), "subset_items": len(sub), "label_defect": "main: O rows 1-200 main alone, 201-400 wdiff at main (file order); "
          "H: O rows are wdiff at H; H alone from map_1's rows", "conditions": conds, "differences_edit_tasks": differences,
          "tensor_kinds": tensor_kinds, "samples": samples, "copied_from_metrics": copied,
          "checks": "18 gates true; strict flags re-scored from text and gold equal the stored ones in every condition, H alone from map_1 "
                    "included; edit and all-five means under both reads, counts (texts, fixed, broken, end of text, contains_word Yes/No) "
                    "and every difference's mean equal metrics.json; intervals are this file's own draws, the job's beside"}
json.dump(result, open(out, "w"), indent=1, ensure_ascii=False)
for c in FULL + OTHER:
    v = conds[c]
    print(c, [v["strict"]["right_per_task"][t] for t in tasks], round(v["strict"]["edit_mean"], 4), "lenient",
          [v["lenient"]["right_per_task"][t] for t in tasks], round(v["lenient"]["edit_mean"], 4), "eos", v["stopped_at_end_of_text"],
          "cw", v["contains_word_yes_no"], {k: v[k] for k in ("texts_differ_from_alone", "fixed_vs_alone", "broken_vs_alone") if k in v})
for name, v in differences.items():
    print(name, {r: [round(v[r][k], 4) for k in ("mean", "lo", "hi")] + [v[r]["fixed"], v[r]["broken"], v[r]["edit_items"]] for r in reads})
