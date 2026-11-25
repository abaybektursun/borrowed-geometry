"""diff_2: the numbers of the journal entry recomputed from the stored rows of both runs, asserted equal to their metrics.json.

python3 -I recompute.py <diff_2a metrics.json> <diff_2a decodes.jsonl> <diff_2b metrics.json> <diff_2b decodes.jsonl>
                        <diff_1 decodes.jsonl> <published.jsonl> <out.json>
Inputs: s3 results/bytegraft/join/{diff_2a,diff_2b}/out/{metrics.json,decodes.jsonl}; results/bytegraft/join/diff_1/out/decodes.jsonl
(`dF_U` and `dF_idH` at H on the 200 items, read from there by both runs); bank/smoke_7/season_1/published.jsonl (gold, prompt).
diff_1's rows are split by its label defect as in results/diff_1/recompute.py: only its H-host rows labelled `dF_U` and `dF_idH` are read.
1. Strict flags: the stored `correct`, re-scored from text and gold (the first len(gold + closing quote) bytes equal them; the closing
   quote is ` "` after a gold that starts with a space, `"` otherwise). Lenient: the text before the first double quote, stripped,
   equals the stripped gold.
2. Per condition and host: right counts per task, the mean of the four edit-task means (del_word, ins_word, sub_word, swap_word), both
   reads; contains_word's Yes and No; decodes stopped at end of text; fixed and broken against the host alone. Asserted equal to the
   stored `accuracy` and `counts`.
3. Paired differences on the edit tasks, mean of task means, with a paired bootstrap interval (2,000 draws within task,
   random.Random(20261111), 2.5th and 97.5th percentiles), fixed and broken; the means asserted equal to the stored `differences`, the
   job's intervals copied beside. Not stored by the job, computed here: `dF_proc` − `dF_U` at H; the share (P1H − H alone) / (`dF_U` −
   H alone) with its interval from the same draws.
4. Run A: texts of `dF_U` and P1H equal, and both right, on the 200 items; the 20 re-decoded `dF_U` rows against diff_1's.
5. Per host (run B's per-tensor records): the 112 weight matrices' cosines with `main` and norm ratios; the U fit and rho.
6. Samples: a fresh edit item `dF_U` fixes; an item P1H and `dF_U` both fix with different texts, if any; one `dF_U` fix at the 10% host.
"""
import collections
import json
import random
import re
import sys

ma, da, mb, db, d1, published, out = sys.argv[1:8]
MA, MB = json.load(open(ma)), json.load(open(mb))
assert MA["status"] == MB["status"] == "ok"
assert all(MA["steps"]["summary"]["gates"].values()) and len(MA["steps"]["summary"]["gates"]) == 14
assert all(MB["steps"]["summary"]["gates"].values()) and len(MB["steps"]["summary"]["gates"]) == 16
RA, RB = MA["steps"]["results"]["diff2"], MB["steps"]["results"]["diff2"]
H, H50, H10 = "stage1-step1907359-tokens4001B", "stage1-step970000-tokens2035B", "stage1-step190000-tokens399B"
ids = MA["steps"]["items"]["ids"]
assert ids == MB["steps"]["items"]["ids"] and len(ids) == 200
bank = {}
for line in open(published, encoding="utf-8"):
    r = json.loads(line)
    bank[r["id"]] = r
rows = collections.defaultdict(dict)       # (run, host, set, condition) -> {id: row}


def load(path, run):
    for line in open(path, encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            key = (run, r["host"], r.get("set", "diff_1 items"), r["condition"])
            assert r["id"] not in rows[key], (key, r["id"])
            rows[key][r["id"]] = r


load(da, "A")
load(db, "B")
for line in open(d1, encoding="utf-8"):
    if line.strip():
        r = json.loads(line)
        if r["host"] == H and r["condition"] in ("dF_U", "dF_idH"):
            assert r["id"] not in rows[("d1", H, "diff_1 items", r["condition"])]
            rows[("d1", H, "diff_1 items", r["condition"])][r["id"]] = r
fresh = [i for i in MA["steps"]["diff2_setup"]["fresh_pairs"]]
assert len(fresh) == 100 and not set(fresh) & set(ids)
sub = [i for i in ids if i in rows[("B", H, "diff_1 items", "dF_proc_other")]]
assert len(sub) == 100
tasks = ["contains_word", "del_word", "ins_word", "sub_word", "swap_word"]
EDIT = tasks[1:]


def flag(v):
    assert v in (True, False, "True", "False"), v
    return v in (True, "True")


def strict(text, gold):
    target = (gold + (' "' if gold.startswith(" ") else '"')).encode("utf-8")
    return text.encode("latin-1")[:len(target)] == target


def answer(text):
    return text.encode("latin-1").decode("utf-8", "replace").split('"', 1)[0].strip()


reads = {"strict": {}, "lenient": {}}
for k, rs in rows.items():
    reads["strict"][k] = {i: flag(r["correct"]) for i, r in rs.items()}
    assert {i: strict(r["generated"], bank[i]["gold"]) for i, r in rs.items()} == reads["strict"][k], k
    reads["lenient"][k] = {i: answer(r["generated"]) == bank[i]["gold"].strip() for i, r in rs.items()}


def mean_of(v, xs, ts=EDIT):
    per = [[v[i] for i in xs if bank[i]["task"] == t] for t in ts]
    return sum(sum(p) / len(p) for p in per) / len(ts)


rng = random.Random(20261111)


def draws(xs):
    pos = {t: [i for i in xs if bank[i]["task"] == t] for t in EDIT}
    return [{t: [rng.choice(p) for _ in p] for t, p in pos.items()} for _ in range(2000)]


DR = {"200": draws(ids), "fresh": draws(fresh), "sub": draws(sub)}
which = lambda xs: "fresh" if set(xs) <= set(fresh) else ("sub" if len(xs) == 100 else "200")     # noqa: E731


def pct(v, q):
    s = sorted(v)
    k = (len(s) - 1) * q / 100
    lo = int(k)
    return s[lo] + (s[min(lo + 1, len(s) - 1)] - s[lo]) * (k - lo)


def cond(key, base):
    rs, xs = rows[key], [i for i in (fresh if key[2] == "fresh" else ids) if i in rows[key]]
    cw = [answer(rs[i]["generated"]) for i in xs if bank[i]["task"] == "contains_word"]
    outc = {"items": len(xs), "contains_word_yes_no": [cw.count("Yes"), cw.count("No")],
            "stopped_at_end_of_text": sum(rs[i]["stop"] == "eos" for i in xs),
            **{r: {"right_per_task": {t: sum(reads[r][key][i] for i in xs if bank[i]["task"] == t) for t in tasks},
                   "edit_mean": mean_of(reads[r][key], xs)} for r in reads}}
    if base is not None and base != key:
        outc.update({"texts_differ_from_alone": sum(rs[i]["generated"] != rows[base][i]["generated"] for i in xs),
                     "fixed_vs_alone": sum(reads["strict"][key][i] and not reads["strict"][base][i] for i in xs),
                     "broken_vs_alone": sum(reads["strict"][base][i] and not reads["strict"][key][i] for i in xs)})
    return outc


def paired(x, y, rule="strict"):
    xs = [i for i in (fresh if x[2] == "fresh" else ids) if i in rows[x] and i in rows[y]]
    d = {i: reads[rule][x][i] - reads[rule][y][i] for i in xs}
    boot = [sum(sum(d[i] for i in dr[t]) / len(dr[t]) for t in EDIT) / len(EDIT) for dr in DR[which(xs)]]
    e = [i for i in xs if bank[i]["task"] in EDIT]
    return {"mean": mean_of(d, xs), "lo": pct(boot, 2.5), "hi": pct(boot, 97.5), "edit_items": len(e),
            "fixed": sum(reads[rule][x][i] and not reads[rule][y][i] for i in e),
            "broken": sum(reads[rule][y][i] and not reads[rule][x][i] for i in e)}


A = lambda c, s="diff_1 items": ("A", H, s, c)      # noqa: E731
B = lambda h, c: ("B", h, "diff_1 items", c)          # noqa: E731
U200, ID200 = ("d1", H, "diff_1 items", "dF_U"), ("d1", H, "diff_1 items", "dF_idH")
OA, OF = A("O"), A("O", "fresh")
conds = {"A fresh": {c: cond(A(c, "fresh"), OF) for c in ("O", "dF_U", "dF_U_late", "dF_idH", "dF_U_other")},
         "A diff_1 items": {**{c: cond(A(c), OA) for c in ("O", "P1", "P2", "P1H", "P1H_early", "dF_U_early", "dF_U_15")},
                            "dF_U (diff_1's rows)": cond(U200, OA)},
         "B " + H50: {c: cond(B(H50, c), B(H50, "O")) for c in ("O", "dF_U", "dF_U_other")},
         "B " + H10: {c: cond(B(H10, c), B(H10, "O")) for c in ("O", "dF_U", "dF_U_other")},
         "B H": {**{c: cond(B(H, c), B(H, "O")) for c in ("O", "dF_proc", "dF_Eproc", "dF_proc_other", "dF_Eproc_other")},
                 "dF_idH (diff_1's rows)": cond(ID200, B(H, "O"))}}
for c in ("O", "dF_U", "dF_U_late", "dF_idH", "dF_U_other"):
    for r in reads:
        assert abs(conds["A fresh"][c][r]["edit_mean"] - RA["accuracy"][f"fresh {c}"]["edit"][r]["mean"]["mean"]) < 1e-12, (c, r)
for c in ("O", "P1", "P2", "P1H", "P1H_early", "dF_U_early", "dF_U_15"):
    for r in reads:
        assert abs(conds["A diff_1 items"][c][r]["edit_mean"] - RA["accuracy"][c]["edit"][r]["mean"]["mean"]) < 1e-12, (c, r)
    if c != "O":
        ck = RA["counts"][c]
        v = conds["A diff_1 items"][c]
        assert [v["texts_differ_from_alone"], v["fixed_vs_alone"], v["broken_vs_alone"], v["stopped_at_end_of_text"],
                v["contains_word_yes_no"]] == [ck["texts_differ"], ck["fixed"], ck["broken"], ck["stopped_at_end_of_text"],
                                               ck["contains_word_yes_no"]], (c, ck)
for h, k in ((H50, "B " + H50), (H10, "B " + H10)):
    for c in ("O", "dF_U", "dF_U_other"):
        for r in reads:
            assert abs(conds[k][c][r]["edit_mean"] - RB["hosts"][h]["accuracy"][c]["edit"][r]["mean"]["mean"]) < 1e-12, (h, c, r)
for c in ("O", "dF_proc", "dF_Eproc", "dF_proc_other", "dF_Eproc_other"):
    for r in reads:
        assert abs(conds["B H"][c][r]["edit_mean"] - RB["rotation"]["accuracy"][c]["edit"][r]["mean"]["mean"]) < 1e-12, (c, r)

PA = {"fresh dF_U-O": (A("dF_U", "fresh"), OF), "fresh dF_U-other": (A("dF_U", "fresh"), A("dF_U_other", "fresh")),
      "fresh dF_U_late-O": (A("dF_U_late", "fresh"), OF), "fresh dF_U_late-other": (A("dF_U_late", "fresh"), A("dF_U_other", "fresh")),
      "fresh dF_idH-O": (A("dF_idH", "fresh"), OF), "fresh dF_U_other-O": (A("dF_U_other", "fresh"), OF),
      "dF_U-P1": (U200, A("P1")), "dF_U-P2": (U200, A("P2")), "dF_U-P1H": (U200, A("P1H")), "dF_U_early-P1H_early": (A("dF_U_early"), A("P1H_early")),
      "P1-O": (A("P1"), OA), "P2-O": (A("P2"), OA), "P1H-O": (A("P1H"), OA), "P1H_early-O": (A("P1H_early"), OA),
      "dF_U_early-O": (A("dF_U_early"), OA), "dF_U_15-O": (A("dF_U_15"), OA), "dF_U-O": (U200, OA)}
PB = {"dF_proc-O": (B(H, "dF_proc"), B(H, "O")), "dF_Eproc-O": (B(H, "dF_Eproc"), B(H, "O")),
      "dF_proc-dF_proc_other": (B(H, "dF_proc"), B(H, "dF_proc_other")), "dF_Eproc-dF_Eproc_other": (B(H, "dF_Eproc"), B(H, "dF_Eproc_other")),
      "dF_proc_other-O": (B(H, "dF_proc_other"), B(H, "O")), "dF_Eproc_other-O": (B(H, "dF_Eproc_other"), B(H, "O")),
      "dF_proc-dF_idH": (B(H, "dF_proc"), ID200), "dF_Eproc-dF_idH": (B(H, "dF_Eproc"), ID200), "dF_idH-O": (ID200, B(H, "O"))}
differences = {}
for name, (x, y) in PA.items():
    differences["A " + name] = {r: {**paired(x, y, r), "job_interval": [RA["differences"][name]["edit"][r]["mean"]["lo"],
                                                                        RA["differences"][name]["edit"][r]["mean"]["hi"]]} for r in reads}
    for r in reads:
        assert abs(differences["A " + name][r]["mean"] - RA["differences"][name]["edit"][r]["mean"]["mean"]) < 1e-12, (name, r)
for name, (x, y) in PB.items():
    differences["B H " + name] = {r: {**paired(x, y, r), "job_interval": [RB["rotation"]["differences"][name]["edit"][r]["mean"]["lo"],
                                                                          RB["rotation"]["differences"][name]["edit"][r]["mean"]["hi"]]} for r in reads}
    for r in reads:
        assert abs(differences["B H " + name][r]["mean"] - RB["rotation"]["differences"][name]["edit"][r]["mean"]["mean"]) < 1e-12, (name, r)
for h in (H50, H10):
    for name, (x, y) in {"dF_U-O": (B(h, "dF_U"), B(h, "O")), "dF_U-other": (B(h, "dF_U"), B(h, "dF_U_other")),
                         "dF_U_other-O": (B(h, "dF_U_other"), B(h, "O"))}.items():
        j = RB["hosts"][h]["differences"][name]["edit"]
        differences[f"B {h} {name}"] = {r: {**paired(x, y, r), "job_interval": [j[r]["mean"]["lo"], j[r]["mean"]["hi"]]} for r in reads}
        for r in reads:
            assert abs(differences[f"B {h} {name}"][r]["mean"] - j[r]["mean"]["mean"]) < 1e-12, (h, name, r)
differences["H dF_proc - dF_U (not in either job)"] = {r: paired(B(H, "dF_proc"), U200, r) for r in reads}

# the share P1H gives, (P1H - H alone) / (dF_U - H alone), with an interval from paired draws of the 160 edit items
dP, dU = ({i: reads["strict"][k][i] - reads["strict"][OA][i] for i in ids} for k in (A("P1H"), U200))
ratios = []
for dr in DR["200"]:
    num = sum(sum(dP[i] for i in dr[t]) / len(dr[t]) for t in EDIT)
    den = sum(sum(dU[i] for i in dr[t]) / len(dr[t]) for t in EDIT)
    if den > 0:
        ratios.append(num / den)
share = {"P1H_over_dF_U": mean_of(dP, ids) / mean_of(dU, ids), "lo": pct(ratios, 2.5), "hi": pct(ratios, 97.5), "draws": len(ratios),
         "note": "1 - share is the body's share of the gain that the direct write does not account for"}

e200 = [i for i in ids if bank[i]["task"] in EDIT]
repro = rows[A("dF_U_reproduced")]
text_vs = {"dF_U_and_P1H_equal_text_of_200": sum(rows[U200][i]["generated"] == rows[A("P1H")][i]["generated"] for i in ids),
           "dF_U_and_P1H_both_right_edit": sum(reads["strict"][U200][i] and reads["strict"][A("P1H")][i] for i in e200),
           "dF_U_right_edit": sum(reads["strict"][U200][i] for i in e200), "P1H_right_edit": sum(reads["strict"][A("P1H")][i] for i in e200),
           "reproduced_dF_U_equal_diff_1_text": sum(repro[i]["generated"] == rows[U200][i]["generated"] for i in repro), "reproduced": len(repro)}


def tensors(facts):
    w = [t for t in facts["tensors"] if re.search(r"(q|k|v|o|gate|up|down)_proj\.weight$", t["name"])]
    g = [t for t in facts["tensors"] if t["name"].endswith("norm.weight")]
    return {"weight_matrices": len(w), "cosine_min_max": [min(t["cosine"] for t in w), max(t["cosine"] for t in w)],
            "norm_ratio_min_max": [min(t["norm_host"] / t["norm_main"] for t in w), max(t["norm_host"] / t["norm_main"] for t in w)],
            "norm_gain_cosine_min_max": [min(t["cosine"] for t in g), max(t["cosine"] for t in g)], "distance": facts["distance"]}


hosts = {h: {**tensors(MB["steps"][f"diff2_host_{h}"]["facts"]), "rho": RB["hosts"][h]["u_map"]["rho"],
             "U_fit": RB["hosts"][h]["u_map"]["tokens"]["U"], "E_fit": RB["hosts"][h]["u_map"]["tokens"]["E"]} for h in (H50, H10)}
hosts["H"] = {**tensors(MB["steps"]["diff2_host_H"]["facts"]), "rho": RA["u_map"]["rho"], "U_fit": RA["u_map"]["tokens"]["U"],
              "E_fit": RA["u_map"]["tokens"]["E"]}


def sample(i, keys):
    return {"id": i, "prompt_last_line": bank[i]["context"].split("\n")[-1], "gold": bank[i]["gold"],
            **{f"{k[0]} {k[1][:22]} {k[3]}": {"text": rows[k][i]["generated"], "strict": reads["strict"][k][i]} for k in keys if i in rows[k]}}


fe = [i for i in fresh if bank[i]["task"] in EDIT]
FK = [OF, A("dF_U", "fresh"), A("dF_U_other", "fresh"), A("dF_idH", "fresh")]
samples = {"fresh_dF_U_fix": sample(next(i for i in fe if reads["strict"][FK[1]][i] and not reads["strict"][OF][i]), FK),
           "fresh_dF_U_wrong": sample(next(i for i in fe if not reads["strict"][FK[1]][i]), FK)}
both = [i for i in e200 if reads["strict"][U200][i] and reads["strict"][A("P1H")][i] and not reads["strict"][OA][i]]
samples["dF_U_and_P1H_both_fix"] = sample(both[0], [OA, U200, A("P1H"), A("P1"), A("P2")])
diffp = [i for i in e200 if reads["strict"][A("P1H")][i] != reads["strict"][U200][i]]
samples["dF_U_and_P1H_disagree"] = sample(diffp[0], [OA, U200, A("P1H"), A("P1"), A("P2")])
samples["host_10pct_dF_U_fix"] = sample(next(i for i in e200 if reads["strict"][B(H10, "dF_U")][i] and not reads["strict"][B(H10, "O")][i]),
                                        [B(H10, "O"), B(H10, "dF_U")])
samples["dF_proc_fix"] = sample(next(i for i in e200 if reads["strict"][B(H, "dF_proc")][i] and not reads["strict"][B(H, "O")][i]),
                                [B(H, "O"), B(H, "dF_proc"), U200])
copied = {"sentences_A": MA["steps"]["summary"]["sentences"], "logit_account": MA["steps"]["summary"]["logit_account"],
          "distance_sentences": MB["steps"]["summary"]["distance_sentences"], "rotation_sentences": MB["steps"]["summary"]["rotation_sentences"],
          "transport_cosine_B": MB["steps"]["summary"]["transport_cosine"], "dF_U_newest_row_carried_share": RA["dF_U_newest_row_carried_share"],
          "proc_fit": RB["rotation"]["proc"], "eproc_fit": RB["rotation"]["eproc"]}
result = {"items": len(ids), "fresh_items": len(fresh), "subset_items": len(sub), "conditions": conds, "differences_edit_tasks": differences,
          "share_P1H": share, "text_comparisons": text_vs, "hosts_weights": hosts, "samples": samples, "copied_from_metrics": copied,
          "checks": "gates 14 (A) and 16 (B) true; strict flags re-scored from text and gold equal the stored ones in every condition of "
                    "both runs and of diff_1's dF_U and dF_idH rows at H; every stored accuracy mean and difference mean equals the rows; "
                    "run A's counts equal the rows; intervals are this file's own draws, the jobs' beside"}
json.dump(result, open(out, "w"), indent=1, ensure_ascii=False)
for g, v in conds.items():
    for c, x in v.items():
        print(g, c, [x["strict"]["right_per_task"][t] for t in tasks], round(x["strict"]["edit_mean"], 4), "len",
              round(x["lenient"]["edit_mean"], 4), "eos", x["stopped_at_end_of_text"], "cw", x["contains_word_yes_no"],
              {k: x[k] for k in ("texts_differ_from_alone", "fixed_vs_alone", "broken_vs_alone") if k in x})
for n, v in differences.items():
    print(n, {r: [round(v[r][k], 4) for k in ("mean", "lo", "hi")] + [v[r]["fixed"], v[r]["broken"], v[r]["edit_items"]] for r in reads})
print(json.dumps(share), json.dumps(text_vs))
print(json.dumps({h: {k: v[k] for k in ("cosine_min_max", "norm_ratio_min_max", "norm_gain_cosine_min_max", "distance", "rho")} for h, v in hosts.items()}))
