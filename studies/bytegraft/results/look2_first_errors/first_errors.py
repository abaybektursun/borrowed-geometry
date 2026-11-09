"""Where S first goes wrong, read offline from the stored `decode` rows of the preliminary measurements (no GPU).

    python first_errors.py <folder holding twin_S_decode.parquet, twin_F_decode.parquet, twin_swap_body_decode.parquet,
                            twin_swap_decoder_decode.parquet> <output folder>

Inputs: s3://pg-lineage-769063704696/results/bytegraft/look2/1/twin/out/ (the 1,200 published CUTE items of the smoke item-set
folder, 100 per task, scored by `decode` on 2026-11-07). Writes `first_errors_published_1200.jsonl` (one row per item of the ten
generation tasks) and `tables.json`, and prints the tables. Everything here is exploratory.

j* is S's first wrong answer byte (`first_error` of S's row). The C49 byte is the first gold byte that is not a space.
"""
import json
import pathlib
import re
import sys

import numpy as np
import pandas as pd

YES_NO = ("contains_char", "contains_word")
TASKS = ["del_word", "ins_word", "sub_word", "swap_word", "contains_word", "spell", "spell_inverse", "del_char", "ins_char", "sub_char",
         "swap_char", "contains_char"]


def main(src: str, out: str) -> None:
    src, out = pathlib.Path(src), pathlib.Path(out)
    out.mkdir(parents=True, exist_ok=True)
    s, f, b, d = (pd.read_parquet(src / f"twin_{n}_decode.parquet").set_index("id") for n in ("S", "F", "swap_body", "swap_decoder"))
    assert (s.index == f.index).all() and (s.index == b.index).all() and (s.index == d.index).all()
    tables: dict = {"per_task": {}, "at_first_error": {}, "copy": {}}

    print("Percent correct by decode, 100 published items per task; then, of the items F gets right and S wrong, how many S with F's body gets right")
    for t in TASKS:
        ids = s.index[s.task == t]
        fs = [i for i in ids if f.correct[i] and not s.correct[i]]
        row = {"S": 100 * s.correct[ids].mean(), "F": 100 * f.correct[ids].mean(), "S_with_F_body": 100 * b.correct[ids].mean(),
               "S_with_F_decoder": 100 * d.correct[ids].mean(), "F_right_S_wrong": len(fs), "of_those_body_right": int(sum(b.correct[i] for i in fs))}
        tables["per_task"][t] = row
        print(f"  {t:14s} S {row['S']:3.0f}  F {row['F']:3.0f}  body {row['S_with_F_body']:3.0f}  decoder {row['S_with_F_decoder']:3.0f} | {len(fs):3d} {row['of_those_body_right']:3d}")

    rows = []
    for i in s.index:
        t = s.task[i]
        if t in YES_NO:
            continue
        q = s.prompt[i].decode("utf-8", "replace").rstrip().split("\n")[-1]
        spans = re.findall(r'" (.*?) "', q)
        source = spans[-1] if spans else None          # the text being edited: the last quoted span of the question line
        g, w = s.gold[i].decode("utf-8", "replace"), s.generated[i].decode("utf-8", "replace")
        j = None if np.isnan(s.first_error[i]) else int(s.first_error[i])
        ok = j is not None and j < len(s.gold_prob[i])
        first = w[:len(s.gold[i])]                      # `decode` compares the first L bytes
        copies = None
        if source is not None and t not in ("spell", "spell_inverse"):
            copies = (" " + source).startswith(first.rstrip()) or first.strip().startswith(source)
        rows.append({"id": i, "task": t, "question": q, "source": source, "gold": g, "S": w, "F": f.generated[i].decode("utf-8", "replace"),
                     "S_with_F_body": b.generated[i].decode("utf-8", "replace"), "S_correct": bool(s.correct[i]), "F_correct": bool(f.correct[i]),
                     "body_correct": bool(b.correct[i]), "j_star": j, "c49_offset": 1 if s.gold[i][:1] == b" " else 0,
                     "gold_byte": g[j] if ok and j < len(g) else None, "S_byte": w[j] if ok and j < len(w) else None,
                     "S_rank_of_gold": int(s.gold_rank[i][j]) if ok else None, "S_p_gold": float(s.gold_prob[i][j]) if ok else None,
                     "S_p_own_byte": float(s.gen_prob[i][j]) if ok and j < len(s.gen_prob[i]) else None,
                     "F_p_gold": float(f.gold_prob[i][j]) if ok and j < len(f.gold_prob[i]) else None, "S_output_copies_source": copies})
    table = pd.DataFrame(rows)
    table.to_json(out / "first_errors_published_1200.jsonl", orient="records", lines=True, force_ascii=False)

    sub = table[(~table.S_correct) & table.F_correct]
    at = (sub.j_star == sub.c49_offset)
    gap = np.log(sub.S_p_own_byte.clip(lower=1e-12) / sub.S_p_gold.clip(lower=1e-12))
    tables["at_first_error"]["all"] = {
        "items_F_right_S_wrong": len(sub), "first_error_is_c49_byte": int(at.sum()), "share": float(at.mean()),
        "j_star_quantiles_10_25_50_75_90": [float(x) for x in np.percentile(sub.j_star, [10, 25, 50, 75, 90])],
        "gold_is_S_rank_2": float((sub.S_rank_of_gold == 2).mean()), "gold_is_S_rank_at_most_3": float((sub.S_rank_of_gold <= 3).mean()),
        "log_odds_gap_nats_quantiles_10_25_50_75_90": [float(x) for x in np.percentile(gap, [10, 25, 50, 75, 90])],
        "gap_under_1_nat": float((gap < 1).mean()), "gap_under_2_nats": float((gap < 2).mean()),
        "F_p_gold_quantiles_10_25_50_75_90": [float(x) for x in np.percentile(sub.F_p_gold.dropna(), [10, 25, 50, 75, 90])]}
    print("\nItems of the ten generation tasks that F gets right and S wrong:", json.dumps(tables["at_first_error"]["all"], indent=1))
    print("\nPer task: n, share whose first error is the C49 byte, median j*, gold is S's rank 2, median log-odds gap (nats), gap under 1 nat")
    for t, g in sub.groupby("task"):
        gp = np.log(g.S_p_own_byte.clip(lower=1e-12) / g.S_p_gold.clip(lower=1e-12))
        row = {"n": len(g), "first_error_is_c49_byte": float((g.j_star == g.c49_offset).mean()), "median_j_star": float(g.j_star.median()),
               "gold_is_S_rank_2": float((g.S_rank_of_gold == 2).mean()), "median_log_odds_gap_nats": float(gp.median()), "gap_under_1_nat": float((gp < 1).mean())}
        tables["at_first_error"][t] = row
        print(f"  {t:14s} {row['n']:3d}  {100 * row['first_error_is_c49_byte']:5.1f}%  {row['median_j_star']:5.1f}  {100 * row['gold_is_S_rank_2']:5.1f}%  {row['median_log_odds_gap_nats']:5.2f}  {100 * row['gap_under_1_nat']:5.1f}%")

    print("\nS's wrong answer is a copy of the source text (its first L bytes), per task: among F right and S wrong; among all S wrong")
    wrong = table[~table.S_correct]
    for t in sorted(set(sub.task)):
        a, c = sub[sub.task == t].S_output_copies_source.dropna(), wrong[wrong.task == t].S_output_copies_source.dropna()
        if len(a):
            tables["copy"][t] = {"F_right_S_wrong": len(a), "copy_share": float(a.mean()), "all_S_wrong": len(c), "copy_share_all": float(c.mean())}
            print(f"  {t:12s} {len(a):3d} {100 * a.mean():5.1f}% | {len(c):3d} {100 * c.mean():5.1f}%")
    (out / "tables.json").write_text(json.dumps(tables, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
