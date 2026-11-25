"""Audit of diff_1 from its stored rows (AUDIT_2026-11-11d). Standard library only.

python3 -I audit_diff1.py <diff_1 decodes.jsonl> <diff_1 metrics.json> <map_1 decodes.jsonl> <join_3 decodes.jsonl> \
    <join_3 metrics.json> <published.jsonl> <out.json>

Rows are split by file order (the job's `run_diff` writes main alone, dF_id, then the weight-difference arm at main, all three under
host "main", the last labelled `O`; then per item the joined conditions at H; then the weight-difference arm at H, labelled `O`). H alone
is read from map_1's rows (host stage1-step1907359-tokens4001B, condition `O`), which known answer 27 compared with this run's H alone
on all 200 items (text and strict flag). Flags are re-scored from text and gold: strict, the first len(gold + closing quote) bytes
equal them; lenient, the text before the first double quote, stripped, equals the stripped gold. Intervals: 10,000 draws, items
resampled within task, mean of task means, seed 20261111. Edit tasks: del_word, ins_word, sub_word, swap_word.
"""
import collections
import json
import random
import re
import sys

dec_p, met_p, map1_p, j3_p, j3m_p, pub_p, out_p = sys.argv[1:8]
H = "stage1-step1907359-tokens4001B"
EDIT = ["del_word", "ins_word", "sub_word", "swap_word"]
TASKS = ["contains_word"] + EDIT
DRAWS = 10000


def strict(text, gold):
    t = (gold + (' "' if gold.startswith(" ") else '"')).encode("utf-8")
    return text.encode("latin-1")[:len(t)] == t


def answer(text):
    return text.encode("latin-1").decode("utf-8", "replace").split('"', 1)[0]


def lenient(text, gold):
    return answer(text).strip() == gold.strip()


def pct(v, q):
    v = sorted(v)
    pos = (len(v) - 1) * q / 100
    lo = int(pos)
    hi = min(lo + 1, len(v) - 1)
    return v[lo] + (v[hi] - v[lo]) * (pos - lo)


def lev(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def words(s):
    return re.findall(r"[a-z]+", s.lower())


bank = {}
for line in open(pub_p, encoding="utf-8"):
    r = json.loads(line)
    bank[r["id"]] = r
m = json.load(open(met_p))
ids = m["steps"]["items"]["ids"]
task_of = {i: bank[i]["task"] for i in ids}

# ---- split by file order
blocks, hrows = [], collections.defaultdict(dict)
for line in open(dec_p, encoding="utf-8"):
    if line.strip():
        r = json.loads(line)
        if r["host"] == "main":
            if not blocks or blocks[-1][0] != r["condition"]:
                blocks.append([r["condition"], []])
            blocks[-1][1].append(r)
        else:
            assert r["host"] == H and r["id"] not in hrows[r["condition"]]
            hrows[r["condition"]][r["id"]] = r
assert [(c, len(b)) for c, b in blocks] == [["O", 200], ["dF_id", 200], ["O", 200]] or \
    [(c, len(b)) for c, b in blocks] == [("O", 200), ("dF_id", 200), ("O", 200)]
rows = {"main_alone": {r["id"]: r for r in blocks[0][1]}, "dF_id": {r["id"]: r for r in blocks[1][1]},
        "wdiff_main": {r["id"]: r for r in blocks[2][1]}, "wdiff_H": hrows.pop("O")}
rows.update(hrows)
rows["H_alone"] = {}
for line in open(map1_p, encoding="utf-8"):
    if line.strip():
        r = json.loads(line)
        if r.get("host") == H and r["condition"] == "O":
            rows["H_alone"][r["id"]] = r
j3 = collections.defaultdict(dict)
for line in open(j3_p, encoding="utf-8"):
    if line.strip():
        r = json.loads(line)
        j3[r["id"]][r["condition"]] = r
others = {i: v["id"] for i, v in json.load(open(j3m_p))["steps"]["items"]["others"].items()}
sub = sorted(rows["dF_U_other"])
assert len(sub) == 100 and set(rows["H_alone"]) == set(ids)
order_checks = {"block1_equals_join_3_O_text": sum(rows["main_alone"][i]["generated"] == j3[i]["O"]["generated"] for i in ids),
                "block3_equals_block1_text": sum(rows["wdiff_main"][i]["generated"] == rows["main_alone"][i]["generated"] for i in ids),
                "H_O_rows_equal_H_alone_text": sum(rows["wdiff_H"][i]["generated"] == rows["H_alone"][i]["generated"] for i in ids)}

C = list(rows)
fl = {r: {c: {i: (strict if r == "strict" else lenient)(rows[c][i]["generated"], bank[i]["gold"]) for i in rows[c]} for c in C}
      for r in ("strict", "lenient")}
stored_differ = {c: sum(fl["strict"][c][i] != (rows[c][i]["correct"] in (True, "True")) for i in rows[c]) for c in C}
rng = random.Random(20261111)


def setup(xs):
    bt = {t: [i for i in xs if task_of[i] == t] for t in EDIT}
    return bt, [{t: [rng.randrange(len(bt[t])) for _ in bt[t]] for t in EDIT} for _ in range(DRAWS)]


SETS = {"all": setup(ids), "sub": setup(sub)}


def boot(f, which):
    bt, dr = SETS[which]
    mean = sum(sum(f[i] for i in bt[t]) / len(bt[t]) for t in EDIT) / len(EDIT)
    vals = [sum(sum(f[bt[t][k]] for k in d[t]) / len(d[t]) for t in EDIT) / len(EDIT) for d in dr]
    return {"mean": round(mean, 5), "lo": round(pct(vals, 2.5), 4), "hi": round(pct(vals, 97.5), 4)}


def on(c):
    return "sub" if c.endswith("_other") else "all"


acc = {}
for r in fl:
    acc[r] = {}
    for c in C:
        xs = rows[c]
        acc[r][c] = {"right_per_edit_task": [sum(fl[r][c][i] for i in xs if task_of[i] == t) for t in EDIT],
                     "contains_word_right": sum(fl[r][c][i] for i in xs if task_of[i] == "contains_word"),
                     "edit_mean": boot({i: float(fl[r][c][i]) for i in xs}, on(c)),
                     "eos": sum(rows[c][i]["stop"] == "eos" for i in xs)}
    acc[r]["H_alone_on_sub"] = {"right_per_edit_task": [sum(fl[r]["H_alone"][i] for i in sub if task_of[i] == t) for t in EDIT],
                                "edit_mean": boot({i: float(fl[r]["H_alone"][i]) for i in sub}, "sub")}
    acc[r]["dF_U_on_sub"] = {"right_per_edit_task": [sum(fl[r]["dF_U"][i] for i in sub if task_of[i] == t) for t in EDIT],
                             "edit_mean": boot({i: float(fl[r]["dF_U"][i]) for i in sub}, "sub")}

PAIRS = [("dF_U", "H_alone", "all"), ("dF_U_late", "H_alone", "all"), ("dF_U", "dF_idH", "all"), ("dF_U_late", "dF_idH", "all"),
         ("dF_U", "dF_U_other", "sub"), ("dF_U_late", "dF_U_other", "sub"), ("dF_U_other", "H_alone", "sub"), ("dF_U", "dF_U_late", "all"),
         ("dF_E", "H_alone", "all"), ("dF_E", "dF_idH", "all"), ("dF_E", "dF_E_other", "sub"), ("dF_act", "H_alone", "all"),
         ("dF_act", "dF_idH", "all"), ("dF_act", "dF_act_other", "sub"), ("dF_idH", "H_alone", "all"), ("dF_Upts", "H_alone", "all"),
         ("wdiff_H", "H_alone", "all"), ("dF_id", "main_alone", "all"), ("wdiff_main", "main_alone", "all")]
diffs = {}
for r in fl:
    diffs[r] = {}
    for a, b, w in PAIRS:
        xs = sub if w == "sub" else ids
        e = [i for i in xs if task_of[i] in EDIT]
        diffs[r][f"{a}-{b}"] = {**boot({i: float(fl[r][a][i]) - float(fl[r][b][i]) for i in xs}, w),
                                "fixed": sum(fl[r][a][i] and not fl[r][b][i] for i in e), "broken": sum(fl[r][b][i] and not fl[r][a][i] for i in e)}

# ---- the frozen rule re-applied from my numbers
rule = {}
for r in fl:
    R = diffs[r]["dF_id-main_alone"]
    rule[r] = {"R": R["mean"], "maps": "not readable: the difference form does not carry the skill on main" if R["mean"] < 0.25 else "R holds"}
Rw, wH = diffs["strict"]["wdiff_main-main_alone"], diffs["strict"]["wdiff_H-H_alone"]
rule["wdiff"] = ("not readable" if Rw["mean"] < 0.10 or Rw["lo"] <= 0 <= Rw["hi"] else
                 "carries" if wH["lo"] > 0 and wH["mean"] >= Rw["mean"] / 2 else
                 "it does not" if wH["mean"] < Rw["mean"] / 4 or wH["lo"] <= 0 <= wH["hi"] else "partly")
rule["stored"] = m["steps"]["summary"]["diff_sentences"]["maps"]

# ---- dF_U's fixed items: how far was H alone from the gold?
fixed = [i for i in ids if task_of[i] in EDIT and fl["strict"]["dF_U"][i] and not fl["strict"]["H_alone"][i]]
fx = []
for i in fixed:
    g = bank[i]["gold"]
    ha, du = answer(rows["H_alone"][i]["generated"]), answer(rows["dF_U"][i]["generated"])
    fx.append({"id": i, "task": task_of[i], "gold": g, "H_alone": rows["H_alone"][i]["generated"], "dF_U": rows["dF_U"][i]["generated"],
               "lev_H_alone_answer_to_gold": lev(ha.strip(), g.strip()), "H_alone_case_insensitive_equal": ha.strip().lower() == g.strip().lower(),
               "H_alone_lenient_right": fl["lenient"]["H_alone"][i], "sentence": bank[i]["word_or_sentence"],
               "H_alone_equals_sentence_unchanged": ha.strip() == bank[i]["word_or_sentence"].strip(),
               "gold_words": len(g.split())})
lev_h = [x["lev_H_alone_answer_to_gold"] for x in fx]
fixed_summary = {"n": len(fx), "by_task": {t: sum(x["task"] == t for x in fx) for t in EDIT},
                 "lev_H_alone_to_gold_min_median_max": [min(lev_h), pct(lev_h, 50), max(lev_h)],
                 "lev_at_most_1": sum(v <= 1 for v in lev_h), "lev_at_most_3": sum(v <= 3 for v in lev_h),
                 "H_alone_case_insensitive_equal": sum(x["H_alone_case_insensitive_equal"] for x in fx),
                 "H_alone_lenient_right": sum(x["H_alone_lenient_right"] for x in fx),
                 "H_alone_wrote_sentence_unchanged": sum(x["H_alone_equals_sentence_unchanged"] for x in fx)}
# the same for every dF_U-wrong edit item: does dF_U move toward the gold?
moved = {"closer": 0, "same": 0, "farther": 0}
for i in ids:
    if task_of[i] in EDIT and not fl["strict"]["dF_U"][i]:
        g = bank[i]["gold"].strip()
        a, b = lev(answer(rows["H_alone"][i]["generated"]).strip(), g), lev(answer(rows["dF_U"][i]["generated"]).strip(), g)
        moved["closer" if b < a else "same" if b == a else "farther"] += 1

# ---- the other-item control on the subset's edit items
oth = {t: collections.Counter() for t in EDIT}
same_as_dfu = []
for i in sub:
    t = task_of[i]
    if t not in EDIT:
        continue
    j = others[i]
    a = answer(rows["dF_U_other"][i]["generated"])
    own_w, oth_w = set(w for w in words(bank[i]["word_or_sentence"]) if len(w) >= 4), set(w for w in words(bank[j]["word_or_sentence"]) if len(w) >= 4)
    aw = set(words(a))
    oth[t]["items"] += 1
    oth[t]["equals_dF_U_text"] += rows["dF_U_other"][i]["generated"] == rows["dF_U"][i]["generated"]
    oth[t]["equals_H_alone_text"] += rows["dF_U_other"][i]["generated"] == rows["H_alone"][i]["generated"]
    oth[t]["right_own_gold_strict"] += fl["strict"]["dF_U_other"][i]
    oth[t]["equals_other_items_gold"] += a.strip() == bank[j]["gold"].strip()
    oth[t]["holds_own_only_word4"] += bool(aw & (own_w - oth_w))
    oth[t]["holds_other_only_word4"] += bool(aw & (oth_w - own_w))
    oth[t]["dF_U_right"] += fl["strict"]["dF_U"][i]
    if rows["dF_U_other"][i]["generated"] == rows["dF_U"][i]["generated"] and fl["strict"]["dF_U"][i]:
        same_as_dfu.append({"id": i, "other": j, "text": rows["dF_U"][i]["generated"], "H_alone": rows["H_alone"][i]["generated"]})
for c in ("dF_U", "H_alone"):
    for i in sub:
        t = task_of[i]
        if t in EDIT:
            j = others[i]
            aw = set(words(answer(rows[c][i]["generated"])))
            own_w, oth_w = set(w for w in words(bank[i]["word_or_sentence"]) if len(w) >= 4), set(w for w in words(bank[j]["word_or_sentence"]) if len(w) >= 4)
            oth[t][f"{c}_holds_other_only_word4"] += bool(aw & (oth_w - own_w))
            oth[t][f"{c}_holds_own_only_word4"] += bool(aw & (own_w - oth_w))
other_summary = {t: dict(v) for t, v in oth.items()}


# ---- is the other-item null a working write? rows written per step, the newest row, and the step where dF_U's fixes depart
def dep(a, b):
    for k, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return k
    return None if len(a) == len(b) else min(len(a), len(b))


writes = {}
for c in ("dF_U", "dF_U_other"):
    st = [s for i in sub for s in rows[c][i]["steps"]]
    writes[c] = {"steps": len(st), "steps_with_rows": sum(bool(s["rows"]) for s in st),
                 "rows_per_step": round(sum(len(s["rows"]) for s in st) / len(st), 2),
                 "newest_row_written": sum(s["last_carried"] for s in st),
                 "first_step_written": sum(bool(rows[c][i]["steps"][0]["rows"]) for i in sub),
                 "subset_edit_texts_changed_vs_H_alone": sum(rows[c][i]["generated"] != rows["H_alone"][i]["generated"]
                                                             for i in sub if task_of[i] in EDIT)}
chk = {"dF_U_fixes_vs_H_where_other_fails": 0, "other_follows_H_to_departure": 0, "other_newest_row_written_at_departure": 0}
for i in sub:
    if task_of[i] in EDIT and fl["strict"]["dF_U"][i] and not fl["strict"]["H_alone"][i] and not fl["strict"]["dF_U_other"][i]:
        chk["dF_U_fixes_vs_H_where_other_fails"] += 1
        k = dep(rows["dF_U"][i]["tokens"], rows["H_alone"][i]["tokens"])
        ko = dep(rows["dF_U_other"][i]["tokens"], rows["H_alone"][i]["tokens"])
        if k is not None and (ko is None or ko >= k) and k < len(rows["dF_U_other"][i]["steps"]):
            chk["other_follows_H_to_departure"] += 1
            chk["other_newest_row_written_at_departure"] += rows["dF_U_other"][i]["steps"][k]["last_carried"]
writes["departure_check"] = chk
dep_all = collections.Counter(dep(rows["dF_U"][i]["tokens"], rows["H_alone"][i]["tokens"]) for i in fixed)
writes["dF_U_fixes_first_departure_step_from_H_alone"] = sorted(dep_all.items())
writes["dF_U_fixes_on_subset_vs_H_alone"] = sum(fl["strict"]["dF_U"][i] and not fl["strict"]["H_alone"][i] for i in sub if task_of[i] in EDIT)
writes["dF_U_other_fixes_on_subset_vs_H_alone"] = sum(fl["strict"]["dF_U_other"][i] and not fl["strict"]["H_alone"][i] for i in sub if task_of[i] in EDIT)

# ---- what is written: per-layer norms of T d ("added") at the first step and over all steps
def added(c, xs, step=None):
    per = collections.defaultdict(list)
    for i in xs:
        st = rows[c][i]["steps"] if step is None else rows[c][i]["steps"][:1]
        for s in st:
            for L, v in enumerate(s["added"]):
                per[L].append(v)
    return per


sizes = {}
for c in ("dF_U", "dF_U_late", "dF_U_other", "dF_idH", "dF_E", "dF_act", "dF_Upts"):
    xs = sub if c.endswith("_other") else ids
    p1, pa = added(c, xs, 0), added(c, xs)
    e1 = [sum(v * v for v in p1[L]) for L in range(16)]
    ea = [sum(v * v for v in pa[L]) for L in range(16)]
    sizes[c] = {"first_step_median_by_layer": [round(pct(p1[L], 50), 3) for L in range(16)],
                "energy_share_layers_12_15_first_step": round(sum(e1[12:]) / sum(e1), 3) if sum(e1) else None,
                "energy_share_layer_15_first_step": round(e1[15] / sum(e1), 3) if sum(e1) else None,
                "energy_share_layers_12_15_all_steps": round(sum(ea[12:]) / sum(ea), 3) if sum(ea) else None}
ratio_other = []
for i in sub:
    a, b = rows["dF_U"][i]["steps"][0]["added"], rows["dF_U_other"][i]["steps"][0]["added"]
    for L in range(16):
        if a[L] > 0 and b[L] > 0:
            ratio_other.append((L, b[L] / a[L]))
sizes["dF_U_other_over_dF_U_first_step"] = {"all_layers": [round(pct([r for _, r in ratio_other], q), 3) for q in (5, 50, 95)],
                                            "layer_15": [round(pct([r for L, r in ratio_other if L == 15], q), 3) for q in (5, 50, 95)]}
ag = m["steps"]["results"]["diff"]["agreement"]
sizes["agreement_size_over_host_landed"] = {mp: [round(a["size_over_host_landed"][mp], 3) for a in ag] for mp in ("act", "E", "U", "Upts")}
sizes["agreement_d_over_main_landed"] = [round(a["d_over_main_landed"], 3) for a in ag]

# ---- fits
tok = m["steps"]["diff_fit"]["tokens"]
fits = {k: {**v, "centered_share_explained_approx": round(1 - (v["heldout_error"] / v["mean_predictor"]) ** 2, 3)} for k, v in tok.items()}
act = m["steps"]["diff_fit"]["act"]
rng_ = lambda k: [round(min(r[k] for r in act), 3), round(max(r[k] for r in act), 3)]      # noqa: E731
fits["act_ranges"] = {k: rng_(k) for k in ("ridge", "identity", "mean_predictor", "coverage", "pass")}
fits["act_lambda_edges"] = [r["layer"] for r in act if r["lambda_edge"]]
tr = m["steps"]["results"]["diff"]["transport"]
fits["transport_U_by_layer"] = [round(r["cosine"], 3) for r in tr["per_layer"]["U"]]
fits["transport_identity_by_layer_min_max"] = [round(min(r["cosine"] for r in tr["per_layer"]["identity"]), 4),
                                               round(max(r["cosine"] for r in tr["per_layer"]["identity"]), 4)]
fits["transport_cosine"] = tr["transport_cosine"]
cos_pairs = collections.defaultdict(list)
for a in m["steps"]["results"]["diff"]["agreement"]:
    for k, v in a["cosine"].items():
        cos_pairs[k].append(v)
fits["agreement_cosine_min_max"] = {k: [round(min(v), 3), round(max(v), 3)] for k, v in cos_pairs.items()}
sl = m["steps"]["results"]["diff"]["host_facts"]["s_landed_over_own_first_step"]
fits["s_landed_over_own_first_step_min_max"] = [round(min(sl), 3), round(max(sl), 3), round(sl[0], 3)]
fits["texts_differ_counts_host"] = {c: v["texts_differ"] for c, v in m["steps"]["summary"]["counts_host"].items()}
fits["host_root"] = m["steps"]["results"]["diff"]["host_facts"]["root"]

# ---- weights
tens = m["steps"]["results"]["diff"]["host_facts"]["tensors"]
kinds = collections.defaultdict(list)
for t in tens:
    kinds[t["name"].split(".", 3)[3]].append(t)
kind_sum = {k: {"n": len(v), "cosine_min_max": [round(min(x["cosine"] for x in v), 5), round(max(x["cosine"] for x in v), 5)],
                "ratio_min_median_max": [round(min(x["norm_host"] / x["norm_main"] for x in v), 3),
                                         round(pct([x["norm_host"] / x["norm_main"] for x in v], 50), 3),
                                         round(max(x["norm_host"] / x["norm_main"] for x in v), 3)]} for k, v in kinds.items()}
mats = [t for t in tens if t["name"].endswith("proj.weight")]
num = sum(t["norm_host"] ** 2 + t["norm_main"] ** 2 - 2 * t["cosine"] * t["norm_host"] * t["norm_main"] for t in tens)
den = sum(t["norm_main"] ** 2 for t in tens)
weights = {"matrices": len(mats), "matrix_cosine_min_max": [min(t["cosine"] for t in mats), max(t["cosine"] for t in mats)],
           "matrix_ratio_min_max": [min(t["norm_host"] / t["norm_main"] for t in mats), max(t["norm_host"] / t["norm_main"] for t in mats)],
           "distance_from_tensors": (num / den) ** 0.5, "stored_distance": m["steps"]["results"]["diff"]["host_facts"]["distance"],
           "overall_norm_ratio": (sum(t["norm_host"] ** 2 for t in tens) / den) ** 0.5,
           "distance_if_orthogonal": (1 + sum(t["norm_host"] ** 2 for t in tens) / den) ** 0.5, "by_kind": kind_sum,
           "dist_1_norm_ratio_implied_if_orthogonal": {k: round((d * d - 1) ** 0.5, 3) for k, d in
                                                      (("stage1_end", 1.1057390160091778), ("50pct", 1.3245866050280306), ("10pct", 1.4307923961043636))}}

# ---- the weight-difference arm's texts
def follows(c, xs, partner):
    n = 0
    for i in xs:
        j = partner(i)
        n += any(len(w) >= 4 and w in set(words(answer(rows[c][i]["generated"]))) for w in words(bank[j]["word_or_sentence"]))
    return n


edit_ids = [i for i in ids if task_of[i] in EDIT]
nxt = {}
for t in EDIT:
    v = [i for i in ids if task_of[i] == t]
    for k, i in enumerate(v):
        nxt[i] = v[(k + 1) % len(v)]
wd = {}
for c in ("wdiff_H", "wdiff_main", "H_alone", "dF_Upts", "dF_U"):
    wd[c] = {"edit_texts_starting_with_space": sum(rows[c][i]["generated"][:1] == " " for i in edit_ids),
             "holds_own_sentence_word4": follows(c, edit_ids, lambda i: i), "null_other_sentence_word4": follows(c, edit_ids, lambda i: nxt[i]),
             "distinct_answers_edit": len({answer(rows[c][i]["generated"]) for i in edit_ids}),
             "contains_word_answers": collections.Counter(answer(rows[c][i]["generated"]).strip() for i in ids if task_of[i] == "contains_word").most_common(4),
             "first_texts": [rows[c][i]["generated"] for i in edit_ids[:6]]}


def sample(c, i):
    return {"id": i, "prompt_tail": bank[i]["context"].split("\n")[-1], "gold": bank[i]["gold"], "text": rows[c][i]["generated"],
            "strict": fl["strict"][c][i], "lenient": fl["lenient"][c][i]}


samples = {}
for c in C:
    xs = [i for i in rows[c] if task_of[i] in EDIT]
    r_ = [i for i in xs if fl["strict"][c][i]]
    w_ = [i for i in xs if not fl["strict"][c][i]]
    samples[c] = {"right": sample(c, r_[0]) if r_ else None, "wrong": sample(c, w_[0]) if w_ else None}

res = {"order_checks": order_checks, "stored_strict_flags_differ": stored_differ, "accuracy": acc, "differences": diffs, "rule": rule,
       "dF_U_fixed_summary": fixed_summary, "dF_U_fixed_items": fx, "dF_U_wrong_items_moved_toward_gold": moved,
       "other_item_control_edit": other_summary, "other_item_same_text_as_dF_U_and_right": same_as_dfu, "other_item_writes": writes,
       "sizes": sizes, "fits": fits,
       "weights": weights, "texts": wd, "samples": samples}
json.dump(res, open(out_p, "w"), indent=1, ensure_ascii=False)
for k in ("order_checks", "stored_strict_flags_differ", "rule", "dF_U_fixed_summary", "dF_U_wrong_items_moved_toward_gold",
          "other_item_control_edit", "other_item_same_text_as_dF_U_and_right", "other_item_writes", "fits"):
    print(k, json.dumps(res[k], ensure_ascii=False))
print("acc", json.dumps({r: {c: {k: v for k, v in acc[r][c].items()} for c in acc[r]} for r in acc}))
print("diffs", json.dumps(diffs))
print("sizes", json.dumps(sizes))
print("weights", json.dumps({k: v for k, v in weights.items() if k != "by_kind"}))
print("kinds", json.dumps(weights["by_kind"]))
for c, v in wd.items():
    print("texts", c, json.dumps(v, ensure_ascii=False)[:700])
