"""Independent audit of studies/bytegraft/results/bench_q3 (question q_token_rows): every number recomputed from the stored per-item rows,
with this file's own scoring, own paired bootstrap (10,000 draws, own seed) and exact sign tests. Runs no model.

    python3 -I audit_q_token_rows.py BENCH_JSON JEOPARDY_ITEMS_JSONL PUBLISHED_JSONL PAIR1_DECODES_JSONL OUT_JSON

BENCH_JSON = studies/bytegraft/results/bench_q3/q_token_rows.json; JEOPARDY_ITEMS_JSONL = jeopardy_1's jeopardy_items_5shot.jsonl (question golds and
prompts); PUBLISHED_JSONL = the bank's published.jsonl (CUTE golds); PAIR1_DECODES_JSONL = pair_1's decodes.jsonl (O alone is condition "O").
Texts in the bench and pair_1 are bytes stored as latin-1 strings.
"""
import collections
import json
import math
import random
import re
import string
import sys

import numpy as np

SEED, DRAWS, Q_BYTES = 4417, 10_000, 48
PUNCT = set(string.punctuation)
LABELS = ("Answer:", "Question:", "Category:")
WORD_TASKS = ("ins_word", "swap_word", "del_word", "sub_word", "contains_word")
CHAR_TASKS = ("spell", "del_char", "sub_char", "ins_char", "swap_char", "contains_char", "spell_inverse")


# ------------------------------------------------------------------------------------------------ scoring (written here, not imported)
def norm(s: str) -> str:
    """SQuAD normalize_answer: lower case, punctuation dropped, articles a/an/the dropped, whitespace collapsed."""
    s = "".join(c for c in s.lower() if c not in PUNCT)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def text(gen: str) -> str:
    return gen.encode("latin-1").decode("utf-8", "replace")


def q_flags(gen: str, gold: str) -> dict:
    b = gen.encode("latin-1")
    assert len(b) <= Q_BYTES, (len(b), gen)
    closed = b'"' in b
    ans = b.split(b'"', 1)[0].decode("utf-8", "replace")
    return {"answer": ans, "closed": closed, "strict": closed and ans == gold, "normalized": closed and norm(ans) == norm(gold)}


def closing(gold: str) -> str:
    assert gold in ("Yes", "No") or gold.startswith(" "), gold
    return ' "' if gold.startswith(" ") else '"'


def c_strict(gen: str, gold: str) -> bool:
    want = (gold + closing(gold)).encode("utf-8")
    return gen.encode("latin-1")[:len(want)] == want


# ------------------------------------------------------------------------------------------------ statistics
RNG = np.random.default_rng(SEED)


def boot(sets: list) -> dict:
    """Mean over sets of each set's mean; 95% percentile interval over DRAWS resamples of each set's items (paired when the set holds
    per-item differences)."""
    arrs = [np.asarray(s, dtype=float) for s in sets]
    assert all(len(a) for a in arrs)
    draws = np.mean([a[RNG.integers(0, len(a), (DRAWS, len(a)))].mean(1) for a in arrs], axis=0)
    return {"mean": round(float(np.mean([a.mean() for a in arrs])), 6),
            "interval": [round(float(np.percentile(draws, 2.5)), 4), round(float(np.percentile(draws, 97.5)), 4)], "n": [len(a) for a in arrs]}


def sign_p(b: int, c: int) -> float:
    """Exact two-sided sign test (McNemar exact) on b and c discordant items."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return round(min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n), 4)


def paired(a: list, b: list) -> dict:
    """a minus b on the same items (0/1 each)."""
    assert len(a) == len(b)
    d = [int(x) - int(y) for x, y in zip(a, b)]
    nb, nc = sum(x == 1 for x in d), sum(x == -1 for x in d)
    return {**boot([d]), "a_right_b_wrong": nb, "a_wrong_b_right": nc, "items_differ": nb + nc, "sign_test_p": sign_p(nb, nc)}


def cmp(mine, stated, dec):
    return {"stated": stated, "recomputed": round(mine, 6) if isinstance(mine, float) else mine,
            "equal": (round(mine, dec) == stated) if isinstance(mine, float) else mine == stated}


def cmp_iv(mine: dict, stated: list) -> dict:
    d = max(abs(a - b) for a, b in zip(mine["interval"], stated))
    return {"stated": stated, "recomputed": mine["interval"], "max_abs_diff": round(d, 4), "within_0.01": d <= 0.01}


# ------------------------------------------------------------------------------------------------ main
def main(bench_p, items_p, pub_p, pair_p, out_p):
    B = json.load(open(bench_p))
    Q = {x["id"]: x for x in map(json.loads, open(items_p))}
    pair = [json.loads(x) for x in open(pair_p)]
    st = {(r["id"], r["condition"]): r for r in pair}
    assert len(Q) == 400 and len(st) == len(pair) == 3200
    fit, test = B["split"]["fit"], B["split"]["test"]
    cute = sorted(B["test"]["cute_FO"])
    cs = set(cute)
    P = {x["id"]: x for x in map(json.loads, open(pub_p)) if x["id"] in cs}
    assert len(P) == 240 and len(cute) == 240
    gold = {i: Q[i]["gold"] for i in Q} | {i: P[i]["gold"] for i in cute}
    task = {i: P[i]["task"] for i in cute}
    der = B["derangement"]
    out = {"inputs": {"bench": bench_p, "items": items_p, "published": pub_p, "pair_1": pair_p}, "seed": SEED, "draws": DRAWS}

    # ---- texts per condition
    qtext = {"F": {i: B["F_alone"][i]["generated"] for i in Q}, "FO": {i: v["generated"] for i, v in B["test"]["test_FO"].items()},
             "D": {i: v["generated"] for i, v in B["test"]["test_D"].items()}, "S": {i: v["generated"] for i, v in B["test"]["test_S"].items()},
             "O": {i: st[(i, "O")]["generated"] for i in Q}}
    qtext |= {f"fit_{p}": {i: v["generated"] for i, v in B["fit"]["records"][p].items()} for p in B["points"]}
    stored = {"F": B["F_alone"], "FO": B["test"]["test_FO"], "D": B["test"]["test_D"], "S": B["test"]["test_S"],
              "O": {i: st[(i, "O")] for i in Q}} | {f"fit_{p}": B["fit"]["records"][p] for p in B["points"]}
    fl = {c: {i: q_flags(g, gold[i]) for i, g in t.items()} for c, t in qtext.items()}
    right = {c: {i: f["normalized"] for i, f in v.items()} for c, v in fl.items()}
    ctext = {"F": {i: B["F_alone"][i]["generated"] for i in cute}, "FO": {i: B["test"]["cute_FO"][i]["generated"] for i in cute},
             "O": {i: st[(i, "O")]["generated"] for i in cute}}
    cright = {c: {i: c_strict(g, gold[i]) for i, g in t.items()} for c, t in ctext.items()}

    # ---- stored flags against this re-scoring
    diff = collections.Counter()
    diff_items = []
    for c, recs in stored.items():
        for i, r in recs.items():
            if i not in Q:
                continue
            for k in ("answer", "closed", "strict", "normalized"):
                if r[k] != fl[c][i][k]:
                    diff[f"{c}.{k}"] += 1
                    diff_items.append([c, i, k, r[k], fl[c][i][k]])
            if "right" in r and r["right"] != right[c][i]:
                diff[f"{c}.right"] += 1
            if c == "O" and bool(r["correct"]) != fl[c][i]["strict"]:     # pair_1's `correct` on questions is the strict flag
                diff["O.correct_vs_strict"] += 1
    for i in cute:
        if B["F_alone"][i]["right"] != cright["F"][i]:
            diff["cute_F.right"] += 1
        if B["test"]["cute_FO"][i]["right"] != cright["FO"][i]:
            diff["cute_FO.right"] += 1
        if bool(st[(i, "O")]["correct"]) != cright["O"][i]:
            diff["cute_O.correct"] += 1
    n_checked = sum(len([i for i in r if i in Q]) for r in stored.values()) + 3 * 240
    out["t1_flags_differ"] = {"records_checked": n_checked, "flag_differences": dict(diff), "total": sum(diff.values()), "items": diff_items[:20]}

    # ---- known answer (a), recomputed: F alone against pair_1's stored F
    ka = [i for i in Q if not (qtext["F"][i].startswith(st[(i, "F")]["generated"]) and q_flags(st[(i, "F")]["generated"], gold[i]) == fl["F"][i])]
    ka += [i for i in cute if ctext["F"][i] != st[(i, "F")]["generated"]]
    out["t6_known_a"] = {"differ": len(ka), "F_alone_400": cmp(float(np.mean([right["F"][i] for i in Q])), 0.3825, 4),
                         "F_alone_cute": cmp(float(np.mean([cright["F"][i] for i in cute])), 0.5375, 4),
                         "known_b_from_json": {k: B["known"]["b"][k] for k in ("items", "rows_written", "changed", "written_differs", "pass")}}

    # ---- T1 test table, readings
    qv = {c: [right[c][i] for i in test] for c in ("F", "FO", "D", "S", "O")}
    cv = {c: [cright[c][i] for i in cute] for c in ("F", "FO", "O")}
    qb, cb = {c: boot([v]) for c, v in qv.items()}, {c: boot([v]) for c, v in cv.items()}
    sq = {"F": (0.400, [0.347, 0.453]), "FO": (0.390, [0.337, 0.443]), "D": (0.040, [0.020, 0.063]), "S": (0.360, [0.310, 0.413]),
          "O": (0.460, [0.403, 0.517])}
    sc = {"F": (0.5375, [0.475, 0.600], 4), "FO": (0.333, [0.275, 0.396], 3), "O": (0.183, [0.137, 0.238], 3)}
    dq = [int(a) - int(b) for a, b in zip(qv["FO"], qv["F"])]
    dc = [int(a) - int(b) for a, b in zip(cv["FO"], cv["F"])]
    r1, r2, r3 = paired(qv["FO"], qv["F"]), paired(cv["FO"], cv["F"]), boot([dq, dc])
    tsm = {c: (np.mean(qv[c]) + np.mean(cv[c])) / 2 for c in ("F", "FO", "O")}
    ptask = {t: {"F": sum(cright["F"][i] for i in cute if task[i] == t), "FO": sum(cright["FO"][i] for i in cute if task[i] == t),
                 "O": sum(cright["O"][i] for i in cute if task[i] == t), "n": sum(task[i] == t for i in cute)} for t in WORD_TASKS + CHAR_TASKS}
    stated_tasks = {"ins_word": (15, 3), "swap_word": (11, 1), "del_word": (15, 6), "sub_word": (18, 10), "contains_word": (20, 17), "spell": (14, 12),
                    "del_char": (4, 1), "sub_char": (3, 0), "ins_char": (2, 0), "swap_char": (1, 1), "contains_char": (10, 11), "spell_inverse": (16, 18)}
    out["t1_test_table"] = {
        "questions_300": {c: {"mean": cmp(float(np.mean(qv[c])), sq[c][0], 3), "interval": cmp_iv(qb[c], sq[c][1]),
                              "right": sum(qv[c])} for c in qv},
        "cute_240": {c: {"mean": cmp(float(np.mean(cv[c])), sc[c][0], sc[c][2]), "interval": cmp_iv(cb[c], sc[c][1]), "right": sum(cv[c])} for c in cv},
        "R1_questions_FO_minus_F": {"mean": cmp(r1["mean"], -0.010, 3), "interval": cmp_iv(r1, [-0.043, 0.023]),
                                    "fixed": cmp(r1["a_right_b_wrong"], 12, 0), "broke": cmp(r1["a_wrong_b_right"], 15, 0), "sign_test_p": r1["sign_test_p"]},
        "O_minus_F_test": cmp(float(np.mean(qv["O"]) - np.mean(qv["F"])), 0.060, 3),
        "R2_cute_FO_minus_F": {"mean": cmp(r2["mean"], -0.204, 3), "interval": cmp_iv(r2, [-0.258, -0.150]),
                               "gained": cmp(r2["a_right_b_wrong"], 3, 0), "lost": cmp(r2["a_wrong_b_right"], 52, 0), "sign_test_p": r2["sign_test_p"]},
        "R3_two_set_FO_minus_F": {"mean": cmp(r3["mean"], -0.107, 3), "interval": cmp_iv(r3, [-0.140, -0.075])},
        "two_set_means": {c: cmp(float(tsm[c]), s, 3) for c, s in (("F", 0.469), ("FO", 0.362), ("O", 0.322))},
        "controls_minus_F": {"D": {**(d := paired(qv["D"], qv["F"])), "mean_cmp": cmp(d["mean"], -0.360, 3), "interval_cmp": cmp_iv(d, [-0.413, -0.307])},
                             "S": {**(s := paired(qv["S"], qv["F"])), "mean_cmp": cmp(s["mean"], -0.040, 3), "interval_cmp": cmp_iv(s, [-0.083, 0.003])}},
        "cute_by_task_right_of_20": {t: {**v, "stated_F_to_FO": list(stated_tasks[t]), "equal": (v["F"], v["FO"]) == stated_tasks[t]} for t, v in ptask.items()},
        "readings_rule_check": {"R1_sentence_would_print": r1["interval"][0] > 0 or r1["mean"] > float(np.mean(qv["O"]) - np.mean(qv["F"])) + 0.05,
                                "CUTE_kept_would_print": r2["interval"][0] > -0.05, "CUTE_falls_would_print": r2["interval"][1] < 0,
                                "R3_would_print": r3["interval"][0] > 0},
    }

    # ---- T2 split and fit
    qids = list(Q)
    order = sorted(qids)
    random.Random("20261110:q3:split").shuffle(order)
    dorder = sorted(test)
    random.Random("20261110:q3:derange").shuffle(dorder)
    der_re = {dorder[k]: dorder[(k + 1) % len(dorder)] for k in range(len(dorder))}
    pts = B["points"]
    fv = {p: [right[f"fit_{p}"][i] for i in fit] for p in pts}
    fF, fO = [right["F"][i] for i in fit], [right["O"][i] for i in fit]
    table = {p: float(np.mean(fv[p])) for p in pts}
    best = max(pts, key=lambda p: (table[p], -pts.index(p)))
    out["t2_split_fit"] = {
        "n_fit": len(fit), "n_test": len(test), "overlap": len(set(fit) & set(test)), "union_is_all_400": set(fit) | set(test) == set(qids),
        "stored_split_equals_seeded_rule": (order[:100], order[100:]) == (fit, test), "derangement_equals_seeded_rule": der_re == der,
        "fit_record_ids_equal_fit": all(set(B["fit"]["records"][p]) == set(fit) for p in pts),
        "test_record_ids_equal_test": all(set(B["test"][k]) == set(test) for k in ("test_FO", "test_D", "test_S")),
        "script_lines": "q_token_rows.py:439-443 builds keys from `fit` only and picks `best` from their table; :451 uses `test` and `cute` only after",
        "fit_table": {p: cmp(table[p], s, 2) for p, s in zip(pts, (0.34, 0.36, 0.34))}, "chosen_recomputed": best, "chosen_stored": B["fit"]["chosen"],
        "fit_F_alone": cmp(float(np.mean(fF)), 0.33, 2), "fit_O_alone": cmp(float(np.mean(fO)), 0.45, 2),
        "pairs": {"3_minus_input": paired(fv["3"], fv["input"]), "3_minus_7": paired(fv["3"], fv["7"]), "7_minus_input": paired(fv["7"], fv["input"]),
                  "input_minus_F": paired(fv["input"], fF), "3_minus_F": paired(fv["3"], fF), "7_minus_F": paired(fv["7"], fF), "O_minus_F": paired(fO, fF)},
    }

    # ---- answers, agreement helpers
    def nans(c, i):
        f = fl[c][i]
        return norm(f["answer"]) if f["closed"] else None

    def agree(a, b, ids):
        return sum(nans(a, i) is not None and nans(a, i) == nans(b, i) for i in ids)

    # ---- T3 derangement
    def labelled(gen):
        t = text(gen)
        k = t.find('Answer: "')
        if k < 0:
            return None
        rest = t[k + len('Answer: "'):]
        return rest.split('"', 1)[0] if '"' in rest else None

    def effective(c, i):
        lab = labelled(qtext[c][i])
        return norm(lab) if lab is not None else nans(c, i)

    rm = B["row_map"]["items"]
    cat = collections.Counter()
    rows = []
    for i in test:
        g, f, t = qtext["D"][i], fl["D"][i], text(qtext["D"][i])
        dn = der[i]
        a = f["answer"].lstrip()
        first = t.split("\n", 1)[0].strip().split('"', 1)[0].strip()
        e = effective("D", i)
        r = {"id": i, "donor": dn, "generated": t, "host_gold": gold[i], "donor_gold": gold[dn], "scored_right": f["normalized"],
             "planned_last": rm[i]["D_last_written"], "last_written": B["test"]["test_D"][i]["last_written"],
             "empty": len(g) == 0, "unclosed": not f["closed"], "scored_answer_empty": f["closed"] and f["answer"] == "",
             "starts_Answer": a.startswith("Answer:"), "starts_Question": a.startswith("Question:"), "starts_Category": a.startswith("Category:"),
             "starts_colon": a.startswith(":"), "label_in_scored_answer": any(L in f["answer"] for L in LABELS) or a.startswith(":"),
             "has_labelled_quote": labelled(g) is not None,
             "effective_is_donor_gold": e is not None and e == norm(gold[dn]), "effective_is_host_gold": e is not None and e == norm(gold[i]),
             "effective_is_F_answer_on_donor": e is not None and e == nans("F", dn), "effective_is_O_answer_on_donor": e is not None and e == nans("O", dn),
             "effective_is_F_answer_on_host": e is not None and e == nans("F", i),
             "continues_donor_prompt": len(first) >= 10 and first in Q[dn]["context"] and first not in Q[i]["context"],
             "continues_host_prompt": len(first) >= 10 and first in Q[i]["context"] and first not in Q[dn]["context"]}
        rows.append(r)
        for k, v in r.items():
            if v is True:
                cat[k] += 1
                cat[("last_written" if r["last_written"] else "last_not_written") + ":" + k] += 1
    def part(r):
        """One class per decode, in this order, on the scored answer (text before the first quote)."""
        a = fl["D"][r["id"]]["answer"]
        if r["unclosed"]:
            return "unclosed"
        if r["label_in_scored_answer"]:
            return "prompt_label_in_answer"
        if not a.strip():
            return "answer_empty_or_space"
        if r["scored_right"]:
            return "host_gold"
        if norm(a) == norm(r["donor_gold"]):
            return "donor_gold"
        return "other_answer"
    partition = {w: dict(collections.Counter(part(r) for r in rows if r["last_written"] == (w == "last_written")))
                 for w in ("last_written", "last_not_written")}
    partition["all"] = dict(collections.Counter(part(r) for r in rows))
    partition["prompt_label_in_answer_with_donor_gold_in_labelled_quote"] = sum(
        part(r) == "prompt_label_in_answer" and r["effective_is_donor_gold"] for r in rows)
    nlw = sum(r["last_written"] for r in rows)
    ex = [{k: r[k] for k in ("id", "generated", "host_gold", "donor_gold", "last_written")} for r in rows[:10]]
    donor_hits = [{k: r[k] for k in ("id", "generated", "host_gold", "donor_gold", "last_written")} for r in rows if r["effective_is_donor_gold"]]
    out["t3_derangement"] = {
        "n": len(rows), "last_written_items": nlw, "last_not_written_items": len(rows) - nlw, "partition": partition,
        "counts_overlapping": dict(sorted(cat.items())),
        "F_alone_right_on_donor_questions": sum(right["F"][der[i]] for i in test),
        "first_10_test_items": ex, "donor_gold_items": donor_hits,
        "S_minus_F": paired(qv["S"], qv["F"]), "S_minus_FO": paired(qv["S"], qv["FO"]), "FO_minus_S": paired(qv["FO"], qv["S"]),
        "D_minus_F_scored_with_labelled_answer": paired([r["effective_is_host_gold"] for r in rows], qv["F"]),
        "F_alone_scored_with_labelled_answer_rule": sum(effective("F", i) == norm(gold[i]) for i in test),
    }

    # ---- T4 agreement and where O is right
    fw_or = [i for i in test if not right["F"][i] and right["O"][i]]
    fr_ow = [i for i in test if right["F"][i] and not right["O"][i]]
    fo_differ = [i for i in test if nans("F", i) != nans("O", i)]
    fixed = [i for i in test if right["FO"][i] and not right["F"][i]]
    broke = [i for i in test if right["F"][i] and not right["FO"][i]]
    fitagree = {p: {"FO_eq_F": agree(f"fit_{p}", "F", fit), "FO_eq_O": agree(f"fit_{p}", "O", fit), "F_eq_O": agree("F", "O", fit),
                    "where_F_O_answers_differ": (lambda ids: {"n": len(ids), "FO_eq_F": agree(f"fit_{p}", "F", ids), "FO_eq_O": agree(f"fit_{p}", "O", ids)})(
                        [i for i in fit if nans("F", i) != nans("O", i)])} for p in pts}
    out["t4_interpretation"] = {
        "test_answer_agreement_of_300": {"FO_eq_F": agree("FO", "F", test), "FO_eq_O": agree("FO", "O", test), "F_eq_O": agree("F", "O", test),
                                         "S_eq_F": agree("S", "F", test), "S_eq_FO": agree("S", "FO", test), "S_eq_O": agree("S", "O", test),
                                         "D_eq_F": agree("D", "F", test)},
        "where_F_and_O_answers_differ": {"n": len(fo_differ), "FO_eq_F": agree("FO", "F", fo_differ), "FO_eq_O": agree("FO", "O", fo_differ),
                                         "S_eq_F": agree("S", "F", fo_differ), "S_eq_O": agree("S", "O", fo_differ)},
        "F_wrong_O_right": {"n": len(fw_or), "FO_right": sum(right["FO"][i] for i in fw_or), "FO_eq_O_answer": agree("FO", "O", fw_or),
                            "S_right": sum(right["S"][i] for i in fw_or)},
        "F_right_O_wrong": {"n": len(fr_ow), "FO_right": sum(right["FO"][i] for i in fr_ow), "S_right": sum(right["S"][i] for i in fr_ow)},
        "fixed_12": {"n": len(fixed), "O_right": sum(right["O"][i] for i in fixed)}, "broke_15": {"n": len(broke), "O_right": sum(right["O"][i] for i in broke)},
        "fit_agreement_of_100_by_point": fitagree,
        "cute_word_tasks": {c: sum(ptask[t][c] for t in WORD_TASKS) for c in ("F", "FO", "O")} | {"n": 100},
        "cute_char_tasks": {c: sum(ptask[t][c] for t in CHAR_TASKS) for c in ("F", "FO", "O")} | {"n": 140},
        "cute_texts_FO_eq_F": sum(ctext["FO"][i] == ctext["F"][i] for i in cute),
        "upper_bound_R1_as_share_of_test_O_minus_F_gap": round(r1["interval"][1] / float(np.mean(qv["O"]) - np.mean(qv["F"])), 3),
        "rows_written_once_at_one_point": "each edited decode writes one point only (q_token_rows.py:408-410, one `point`)",
    }

    # ---- T5 one-byte check
    planned = [i for i in test if rm[i]["D_last_written"]]
    lost = [i for i in planned if not B["test"]["test_D"][i]["last_written"]]
    wd = [right["D"][i] for i in test if i not in lost]
    allrec = [("fit_" + p, i, v) for p in pts for i, v in B["fit"]["records"][p].items()] + \
             [(k, i, v) for k in ("test_FO", "cute_FO", "test_S") for i, v in B["test"][k].items()]
    out["t5_one_byte"] = {
        "D_planned_last": cmp(len(planned), 149, 0), "D_last_written": cmp(sum(v["last_written"] for v in B["test"]["test_D"].values()), 146, 0),
        "check_request_ops": [r["ops"] for r in B["requests"] if r["tag"] == "test_D_check"],
        "lost_items": [{"id": i, "scored_right": right["D"][i], "boundary_at_end": B["test"]["test_D"][i]["boundary_at_end"], "generated": text(qtext["D"][i]),
                        "host_gold": gold[i], "donor_gold": gold[der[i]]} for i in lost],
        "D_mean_300": round(float(np.mean(qv["D"])), 6), "D_mean_without_lost": round(float(np.mean(wd)), 6), "n_without": len(wd),
        "D_minus_F_without_lost": paired(wd, [right["F"][i] for i in test if i not in lost]),
        "FO_S_fit_records_last_not_written": sum(not v["last_written"] for _, _, v in allrec), "FO_S_fit_records": len(allrec),
        "FO_S_fit_boundary_moved": sum(not v["boundary_at_end"] for _, _, v in allrec),
    }

    # ---- T6 other stated numbers
    def ends(c, ids):
        bs = [qtext[c][i].encode("latin-1") for i in ids]
        return {"short_total": sum(len(b) < Q_BYTES for b in bs), "short_ending_right_after_quote": sum(len(b) < Q_BYTES and b.endswith(b'"') for b in bs),
                "short_without_quote": sum(len(b) < Q_BYTES and b'"' not in b for b in bs),
                "unclosed": sum(b'"' not in b for b in bs), "n": len(bs)}
    ss = B["row_map"]["summary"]
    qrm = [rm[i] for i in Q]
    crm = [rm[i] for i in cute]
    trm = [rm[i] for i in test]
    out["t6_other"] = {
        "decode_ends": {c: ends(c, test) for c in ("FO", "D", "S")} | {f"fit_{p}": ends(f"fit_{p}", fit) for p in pts} | {"F_test": ends("F", test)},
        "stated_ends": {"FO_39_of_300": 39, "fit_7_74_of_100": 74, "fit_7_one_unclosed": 1},
        "row_map": {"q_share_F": cmp(float(np.mean([r["share_of_F_rows"] for r in qrm])), 0.950, 3),
                    "q_min_share_F": cmp(float(min(r["share_of_F_rows"] for r in qrm)), 0.878, 3),
                    "q_share_O": cmp(float(np.mean([r["share_of_O_rows"] for r in qrm])), 0.918, 3),
                    "c_share_F": cmp(float(np.mean([r["share_of_F_rows"] for r in crm])), 0.951, 3),
                    "c_min_share_F": cmp(float(min(r["share_of_F_rows"] for r in crm)), 0.872, 3),
                    "S_share_F": cmp(float(np.mean([r["S_share_of_F_rows"] for r in trm])), 0.984, 3),
                    "D_written_share_of_FO_written": cmp(float(np.mean([r["D_written_share"] for r in trm])), 0.971, 3),
                    "last_matched_all": all(r["last_matched"] for r in qrm + crm), "summary_in_json": ss},
        "seconds_per_decode": B["seconds_per_full_F_decode"],
        "samples": {k: {"F": text(qtext["F"][i]), "FO": text(qtext["FO"][i]), "S": text(qtext["S"][i]), "D": text(qtext["D"][i]), "O": text(qtext["O"][i]),
                        "gold": gold[i]} for k, i in (("fixed", "jeopardy:00833"), ("broke", "jeopardy:01301"))},
        "bootstrap_draws_in_script": 2000,
    }
    json.dump(out, open(out_p, "w"), indent=1, ensure_ascii=False)
    print("wrote", out_p)


if __name__ == "__main__":
    assert len(sys.argv) == 6, __doc__
    main(*sys.argv[1:])
