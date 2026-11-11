"""Audit of diff_2 (runs A and B) and diff_3 Run M from their stored rows (AUDIT_2026-11-11e). Standard library only.

python3 -I audit_diff23.py <diff_2a dir> <diff_2b dir> <diff_3m dir> <diff_1 decodes.jsonl> <map_1 decodes.jsonl> \
    <join_3 decodes.jsonl> <join_4 decodes.jsonl> <published.jsonl> <out.json>

Each run dir holds out/metrics.json and out/decodes.jsonl. Flags are re-scored from text and gold: strict, the first len(gold + closing
quote) bytes equal them; lenient, the text before the first double quote, stripped, equals the stripped gold. Edit tasks: del_word,
ins_word, sub_word, swap_word. Intervals: 10,000 draws, items resampled within task, mean of the four task means, seed 20261111. The
share's interval is the 2.5th and 97.5th percentiles of per-draw ratios (control − alone) / (join − alone), as the job reads it.
"""
import collections
import json
import random
import re
import sys

d2a, d2b, d3m, d1_p, map1_p, j3_p, j4_p, pub_p, out_p = sys.argv[1:10]
H = "stage1-step1907359-tokens4001B"
H50, H10 = "stage1-step970000-tokens2035B", "stage1-step190000-tokens399B"
EDIT = ["del_word", "ins_word", "sub_word", "swap_word"]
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


def loop(text):
    """A word or short string repeated three times in a row in the answer, or the text holding three or more quotes in its first 40
    characters (the answer abandoned for repeated quotes)."""
    w = answer(text).split()
    rep = any(w[k] == w[k + 1] == w[k + 2] for k in range(len(w) - 2))
    return rep or text[:40].count('"') >= 3


bank = {}
for line in open(pub_p, encoding="utf-8"):
    r = json.loads(line)
    bank[r["id"]] = r


def load(p, key):
    out = collections.defaultdict(dict)
    for line in open(p, encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            k = key(r)
            if k is None:
                continue
            assert r["id"] not in out[k], (k, r["id"])
            out[k][r["id"]] = r
    return out


m2a, m2b, m3 = (json.load(open(f"{d}/out/metrics.json")) for d in (d2a, d2b, d3m))
A = load(f"{d2a}/out/decodes.jsonl", lambda r: (r["set"], r["condition"]))
B = load(f"{d2b}/out/decodes.jsonl", lambda r: (r["host"], r["condition"]))
M = load(f"{d3m}/out/decodes.jsonl", lambda r: r["condition"])
D1 = load(d1_p, lambda r: r["condition"] if r["host"] != "main" and r["condition"] != "O" else None)
MAP1 = load(map1_p, lambda r: "H_alone" if r.get("host") == H and r["condition"] == "O" else None)
J3 = load(j3_p, lambda r: r["condition"])
J4 = load(j4_p, lambda r: r["condition"])

ids = m3["steps"]["items"]["ids"]
assert ids == m2a["steps"]["items"]["ids"] == m2b["steps"]["items"]["ids"]
fresh = sorted(A[("fresh", "O")])
task_of = {i: bank[i]["task"] for i in set(ids) | set(fresh)}
sub = sorted(B[(H50, "dF_U_other")])

# ---- the conditions, each a dict id -> row
C = {
    "M:main_alone": M["O"], "M:join": J4["deciding"], "M:join_early": J4["deciding_early"], "M:join_late": J4["deciding_late"],
    "M:PD": M["PD"], "M:PD_early": M["PD_early"], "M:PD_late": M["PD_late"], "M:P2": M["P2"], "M:F_alone": J3["F"],
    "A:H_alone": A[("diff_1 items", "O")], "A:dF_U": D1["dF_U"], "A:dF_U_late": D1["dF_U_late"], "A:P1": A[("diff_1 items", "P1")],
    "A:P2": A[("diff_1 items", "P2")], "A:P1H": A[("diff_1 items", "P1H")], "A:P1H_early": A[("diff_1 items", "P1H_early")],
    "A:dF_U_early": A[("diff_1 items", "dF_U_early")], "A:dF_U_15": A[("diff_1 items", "dF_U_15")],
    "F:H_alone": A[("fresh", "O")], "F:dF_U": A[("fresh", "dF_U")], "F:dF_U_late": A[("fresh", "dF_U_late")],
    "F:dF_idH": A[("fresh", "dF_idH")], "F:dF_U_other": A[("fresh", "dF_U_other")],
    "B:H50_alone": B[(H50, "O")], "B:H50_dF_U": B[(H50, "dF_U")], "B:H50_other": B[(H50, "dF_U_other")],
    "B:H10_alone": B[(H10, "O")], "B:H10_dF_U": B[(H10, "dF_U")], "B:H10_other": B[(H10, "dF_U_other")],
    "B:H_alone": B[(H, "O")], "B:dF_proc": B[(H, "dF_proc")], "B:dF_proc_other": B[(H, "dF_proc_other")],
    "B:dF_Eproc": B[(H, "dF_Eproc")], "B:dF_Eproc_other": B[(H, "dF_Eproc_other")], "B:dF_idH": D1["dF_idH"], "B:dF_U": D1["dF_U"],
}
C = {c: ({i: v[i] for i in ids} if c in ("M:join", "M:join_early", "M:join_late", "M:F_alone") else v) for c, v in C.items()}
fl = {r: {c: {i: (strict if r == "strict" else lenient)(v[i]["generated"], bank[i]["gold"]) for i in v} for c, v in C.items()}
      for r in ("strict", "lenient")}
stored_differ = {c: sum(fl["strict"][c][i] != (v[i]["correct"] in (True, "True")) for i in v) for c, v in C.items()}
checks = {"main_alone_vs_join_3_O": sum(M["O"][i]["generated"] != J3["O"][i]["generated"] for i in ids),
          "H_alone_A_vs_map_1": sum(A[("diff_1 items", "O")][i]["generated"] != MAP1["H_alone"][i]["generated"] for i in ids),
          "H_alone_B_vs_map_1": sum(B[(H, "O")][i]["generated"] != MAP1["H_alone"][i]["generated"] for i in ids),
          "reproduced_vs_join_4": {c: sum(M[c + "_reproduced"][i]["generated"] != J4[c][i]["generated"] for i in M[c + "_reproduced"])
                                   for c in ("deciding", "deciding_early", "deciding_late")},
          "dF_U_reproduced_vs_diff_1": sum(A[("diff_1 items", "dF_U_reproduced")][i]["generated"] != D1["dF_U"][i]["generated"]
                                           for i in A[("diff_1 items", "dF_U_reproduced")])}

rng = random.Random(20261111)
SETS = {}
for name, xs in (("200", ids), ("fresh", fresh), ("sub", sub)):
    bt = {t: [i for i in xs if task_of[i] == t] for t in EDIT}
    SETS[name] = (bt, [{t: [rng.randrange(len(bt[t])) for _ in bt[t]] for t in EDIT} for _ in range(DRAWS)])


def draws_of(f, which):
    bt, dr = SETS[which]
    mean = sum(sum(f[i] for i in bt[t]) / len(bt[t]) for t in EDIT) / len(EDIT)
    return mean, [sum(sum(f[bt[t][k]] for k in d[t]) / len(d[t]) for t in EDIT) / len(EDIT) for d in dr]


def boot(f, which):
    mean, vals = draws_of(f, which)
    return {"mean": round(mean, 5), "lo": round(pct(vals, 2.5), 4), "hi": round(pct(vals, 97.5), 4)}


def which_of(c):
    return "fresh" if c.startswith("F:") else "sub" if c.endswith("_other") else "200"


acc = {c: {"right_per_edit_task": [sum(fl["strict"][c][i] for i in C[c] if task_of[i] == t) for t in EDIT],
           "edit_strict": boot({i: float(v) for i, v in fl["strict"][c].items()}, which_of(c)),
           "edit_lenient_mean": boot({i: float(v) for i, v in fl["lenient"][c].items()}, which_of(c))["mean"],
           "eos": sum(C[c][i].get("stop") == "eos" for i in C[c]),
           "eos_edit_right_lenient": sum(C[c][i].get("stop") == "eos" and fl["lenient"][c][i] for i in C[c] if task_of[i] in EDIT)} for c in C}


def pair(a, b, which):
    xs = sorted(set(C[a]) & set(C[b]))
    e = [i for i in xs if task_of[i] in EDIT]
    f = {i: float(fl["strict"][a][i]) - float(fl["strict"][b][i]) for i in xs}
    return {**boot(f, which), "only_a": sum(fl["strict"][a][i] and not fl["strict"][b][i] for i in e),
            "only_b": sum(fl["strict"][b][i] and not fl["strict"][a][i] for i in e),
            "both_right": sum(fl["strict"][a][i] and fl["strict"][b][i] for i in e),
            "texts_equal_200": sum(C[a][i]["generated"] == C[b][i]["generated"] for i in xs),
            "answers_equal_edit": sum(answer(C[a][i]["generated"]).strip() == answer(C[b][i]["generated"]).strip() for i in e)}


def share(join, ctrl, alone):
    fj = {i: float(fl["strict"][join][i]) - float(fl["strict"][alone][i]) for i in ids}
    fc = {i: float(fl["strict"][ctrl][i]) - float(fl["strict"][alone][i]) for i in ids}
    mj, vj = draws_of(fj, "200")
    mc, vc = draws_of(fc, "200")
    rat = [c / j for c, j in zip(vc, vj) if j != 0]
    return {"share": round(mc / mj, 4), "lo": round(pct(rat, 2.5), 4), "hi": round(pct(rat, 97.5), 4)}


PAIRS = [("M:join", "M:PD", "200"), ("M:join_early", "M:PD_early", "200"), ("M:join_late", "M:PD_late", "200"), ("M:join", "M:P2", "200"),
         ("M:join", "M:F_alone", "200"), ("M:PD", "M:main_alone", "200"), ("M:P2", "M:main_alone", "200"), ("M:join", "M:main_alone", "200"),
         ("M:PD_early", "M:main_alone", "200"), ("M:join_early", "M:main_alone", "200"), ("M:PD_late", "M:main_alone", "200"),
         ("M:F_alone", "M:main_alone", "200"), ("M:join_late", "M:join_early", "200"),
         ("A:dF_U", "A:P1H", "200"), ("A:dF_U", "A:P2", "200"), ("A:dF_U", "A:P1", "200"), ("A:dF_U_early", "A:P1H_early", "200"),
         ("A:P1H", "A:H_alone", "200"), ("A:P2", "A:H_alone", "200"), ("A:P1", "A:H_alone", "200"), ("A:dF_U", "A:H_alone", "200"),
         ("A:dF_U_15", "A:H_alone", "200"), ("A:dF_U_early", "A:H_alone", "200"), ("A:dF_U", "A:dF_U_late", "200"), ("A:P1H", "A:P2", "200"),
         ("F:dF_U", "F:H_alone", "fresh"), ("F:dF_U", "F:dF_U_other", "fresh"), ("F:dF_U_other", "F:H_alone", "fresh"),
         ("F:dF_U_late", "F:H_alone", "fresh"), ("F:dF_idH", "F:H_alone", "fresh"),
         ("B:H50_dF_U", "B:H50_alone", "200"), ("B:H50_dF_U", "B:H50_other", "sub"), ("B:H50_other", "B:H50_alone", "sub"),
         ("B:H10_dF_U", "B:H10_alone", "200"), ("B:H10_dF_U", "B:H10_other", "sub"), ("B:H10_other", "B:H10_alone", "sub"),
         ("B:dF_proc", "B:H_alone", "200"), ("B:dF_proc", "B:dF_proc_other", "sub"), ("B:dF_proc", "B:dF_idH", "200"),
         ("B:dF_proc_other", "B:H_alone", "sub"), ("B:dF_proc", "B:dF_U", "200"), ("B:dF_Eproc", "B:H_alone", "200"),
         ("B:dF_Eproc", "B:dF_Eproc_other", "sub")]
diffs = {f"{a} - {b}": pair(a, b, w) for a, b, w in PAIRS}
shares = {"M:join/PD": share("M:join", "M:PD", "M:main_alone"), "M:early/PD_early": share("M:join_early", "M:PD_early", "M:main_alone"),
          "M:late/PD_late": share("M:join_late", "M:PD_late", "M:main_alone"),
          "A:P1H/dF_U": share("A:dF_U", "A:P1H", "A:H_alone")}


# ---- what the direct-write control's texts look like where the join is right and the control wrong
def failure_kinds(join, ctrl):
    out, ex = collections.Counter(), []
    for i in ids:
        if task_of[i] not in EDIT or not (fl["strict"][join][i] and not fl["strict"][ctrl][i]):
            continue
        j, c = answer(C[join][i]["generated"]), answer(C[ctrl][i]["generated"])
        g = bank[i]["gold"]
        k = 0
        while k < min(len(j), len(c)) and j[k] == c[k]:
            k += 1
        kind = ("stops early" if C[ctrl][i].get("stop") == "eos" else "loop" if loop(C[ctrl][i]["generated"]) else
                "prefix of the join's answer" if j.startswith(c) and len(c) < len(j) else "other text")
        out[kind] += 1
        out["shares_first_half_of_join_answer"] += k >= len(j.strip()) / 2
        out["lev_ctrl_to_gold_le_3"] += lev(c.strip(), g.strip()) <= 3
        if len(ex) < 8:
            ex.append({"id": i, "gold": g, "join": C[join][i]["generated"], "control": C[ctrl][i]["generated"], "kind": kind})
    return {"counts": dict(out), "examples": ex}


kinds = {"M:join vs M:PD": failure_kinds("M:join", "M:PD"), "M:join vs M:P2": failure_kinds("M:join", "M:P2"),
         "M:join_late vs M:PD_late": failure_kinds("M:join_late", "M:PD_late"), "A:dF_U vs A:P1H": failure_kinds("A:dF_U", "A:P1H"),
         "A:P1H vs A:dF_U": failure_kinds("A:P1H", "A:dF_U")}
overall = {}
for c in ("M:PD", "M:PD_late", "M:P2", "M:join", "A:P1H", "A:dF_U", "A:P2", "A:P1"):
    e = [i for i in C[c] if task_of[i] in EDIT and not fl["strict"][c][i]]
    overall[c] = {"wrong_edit": len(e), "eos": sum(C[c][i].get("stop") == "eos" for i in e), "loop": sum(loop(C[c][i]["generated"]) for i in e),
                  "start_with_space": sum(C[c][i]["generated"][:1] == " " for i in C[c] if task_of[i] in EDIT)}
# the direct write's size at the final norm, per step (PD and P1H records)
sizes = {}
for c in ("M:PD", "M:PD_early", "M:PD_late", "A:P1H", "A:P1H_early"):
    v = [s["added_final"] for i in C[c] for s in C[c][i]["steps"] if "added_final" in s]
    sizes[c] = {"steps": len(v), "added_final_median": round(pct(v, 50), 2), "p5": round(pct(v, 5), 2), "p95": round(pct(v, 95), 2)}

# ---- weights of the three stage-1 hosts against main (as stored), and the fits
wts = {}
for host, mfile, key in ((H50, m2b, f"diff2_host_{H50}"), (H10, m2b, f"diff2_host_{H10}"), (H, m2b, "diff2_host_H")):
    t = mfile["steps"][key]["facts"]["tensors"]
    mats = [x for x in t if x["name"].endswith("proj.weight")]
    wts[host] = {"matrices": len(mats), "cos_min_max": [round(min(x["cosine"] for x in mats), 5), round(max(x["cosine"] for x in mats), 5)],
                 "ratio_min_max": [round(min(x["norm_host"] / x["norm_main"] for x in mats), 3), round(max(x["norm_host"] / x["norm_main"] for x in mats), 3)],
                 "distance": mfile["steps"][key]["facts"]["distance"], "root": mfile["steps"][key]["facts"]["root"]}
fits = {"rotation_fit_keys": list(m2b["steps"]["diff2_rotation_fit"].keys()),
        "transport_cosine": m2b["steps"]["summary"]["transport_cosine"],
        "u_map_H": m2a["steps"]["diff2_setup"]["u_map"].get("tokens", {}).get("U") if isinstance(m2a["steps"]["diff2_setup"]["u_map"], dict) else None}
proc = m2b["steps"]["diff2_rotation_fit"]["proc"]
if isinstance(proc, list):
    fits["proc_heldout_min_max"] = [round(min(r.get("heldout_error", r.get("ridge", 9)) for r in proc), 3),
                                    round(max(r.get("heldout_error", r.get("ridge", 0)) for r in proc), 3)]
    fits["proc_identity_min_max"] = [round(min(r.get("identity", 9) for r in proc), 3), round(max(r.get("identity", 0) for r in proc), 3)]
    fits["proc_mean_predictor_min_max"] = [round(min(r.get("mean_predictor", 9) for r in proc), 3), round(max(r.get("mean_predictor", 0) for r in proc), 3)]
    fits["proc_layer_keys"] = sorted(proc[0].keys())

# ---- the output-level numbers set side by side, as levels and as gains over each host's alone
side = {}
for name, c, base in (("main PD", "M:PD", "M:main_alone"), ("main P2", "M:P2", "M:main_alone"), ("H dF_U", "A:dF_U", "A:H_alone"),
                      ("H P1H", "A:P1H", "A:H_alone"), ("H P2", "A:P2", "A:H_alone"), ("H fresh dF_U", "F:dF_U", "F:H_alone"),
                      ("50% dF_U", "B:H50_dF_U", "B:H50_alone"), ("10% dF_U", "B:H10_dF_U", "B:H10_alone"), ("H dF_proc", "B:dF_proc", "B:H_alone")):
    w = "fresh" if c.startswith("F:") else "200"
    side[name] = {"level": acc[c]["edit_strict"]["mean"], "alone": acc[base]["edit_strict"]["mean"],
                  "gain": boot({i: float(fl["strict"][c][i]) - float(fl["strict"][base][i]) for i in C[c]}, w)}

# ---- multiplicity: conditions decoded per run (from each run's --joins) and frozen sentences
mult = {"diff_2a_joins": m2a["steps"]["items"]["joins"], "diff_2b_joins": m2b["steps"]["items"]["joins"],
        "diff_3m_joins": m3["steps"]["items"]["joins"],
        "sentences": {"diff_2a": m2a["steps"]["summary"]["sentences"], "diff_2b": [m2b["steps"]["summary"]["distance_sentences"],
                                                                                    m2b["steps"]["summary"]["rotation_sentences"]],
                      "diff_3m": m3["steps"]["summary"]["sentences"]}}


def sample(c, i):
    return {"id": i, "prompt_tail": bank[i]["context"].split("\n")[-1], "gold": bank[i]["gold"], "text": C[c][i]["generated"],
            "strict": fl["strict"][c][i], "lenient": fl["lenient"][c][i]}


samples = {}
for c in C:
    e = [i for i in sorted(C[c]) if task_of[i] in EDIT]
    r_ = [i for i in e if fl["strict"][c][i]]
    w_ = [i for i in e if not fl["strict"][c][i]]
    samples[c] = {"right": sample(c, r_[0]) if r_ else None, "wrong": sample(c, w_[0]) if w_ else None}

res = {"stored_strict_flags_differ": stored_differ, "checks": checks, "accuracy": acc, "differences": diffs, "shares": shares,
       "failure_kinds": kinds, "wrong_edit_texts": overall, "direct_write_sizes": sizes, "host_weights": wts, "fits": fits,
       "output_level_side_by_side": side, "multiplicity": mult, "samples": samples}
json.dump(res, open(out_p, "w"), indent=1, ensure_ascii=False)
print("stored_differ", json.dumps(stored_differ))
print("checks", json.dumps(checks))
for c, v in acc.items():
    print("acc", c, json.dumps(v))
for k, v in diffs.items():
    print("diff", k, json.dumps(v))
print("shares", json.dumps(shares))
for k, v in kinds.items():
    print("kinds", k, json.dumps(v["counts"]))
print("overall", json.dumps(overall))
print("sizes", json.dumps(sizes))
print("weights", json.dumps(wts))
print("fits", json.dumps(fits)[:1500])
print("side", json.dumps(side))


# ---- appended: length of the control's answer against the gold's, where the join is right and the control wrong
def lengths(join, ctrl):
    out = collections.Counter()
    for i in ids:
        if task_of[i] in EDIT and fl["strict"][join][i] and not fl["strict"][ctrl][i]:
            g, c = bank[i]["gold"].split(), answer(C[ctrl][i]["generated"]).split()
            h = answer(C["M:main_alone" if join.startswith("M:") else "A:H_alone"][i]["generated"]).split()
            out["n"] += 1
            out["fewer_words_than_gold"] += len(c) < len(g)
            out["more_words_than_gold"] += len(c) > len(g)
            out["same_word_count"] += len(c) == len(g)
            out["equals_host_alone_answer"] += c == h
            out["eos"] += C[ctrl][i].get("stop") == "eos"
            out["fewer_words_and_eos"] += len(c) < len(g) and C[ctrl][i].get("stop") == "eos"
    return dict(out)


res["control_lengths"] = {k: lengths(*k.split(" vs ")) for k in ("M:join vs M:PD", "M:join vs M:P2", "A:dF_U vs A:P1H", "A:P1H vs A:dF_U")}
json.dump(res, open(out_p, "w"), indent=1, ensure_ascii=False)
print("control_lengths", json.dumps(res["control_lengths"]))
