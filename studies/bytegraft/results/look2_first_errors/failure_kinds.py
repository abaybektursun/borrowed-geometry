"""Where S's first wrong byte sits relative to the edit, on the eight editing tasks (no GPU, exploratory; opening O15).

    PYTHONPATH=. python studies/bytegraft/results/look2_first_errors/failure_kinds.py <first_errors_published_1200.jsonl> <forced items.json> <output folder>

Inputs: `first_errors_published_1200.jsonl` written by `first_errors.py` from the stored `decode` rows of 2026-11-07, and
`rounds/R1/stage_a/forced/items.json` of a stage A job (the forced first divergence read, opening O10). Writes `failure_kinds.json`
and prints the tables.

The first edit row of an item is the first answer byte where the gold answer departs from a plain copy of the source text
(" " + source). For a deletion it is the first byte after the deleted span. j* is S's first wrong answer byte by `decode`.
An operand is a quoted span of the instruction other than the source text. The rule is `infra/pg/bytegraft_first_errors.kind`, the one
copy stage A's first-divergence table also uses (2026-11-09: there, an empty S output no longer matches every operand).
"""
import collections
import json
import pathlib
import sys

from infra.pg.bytegraft_first_errors import EDIT_TASKS as TASKS, KINDS, kind as row_kind


def kind(row: dict, j: int) -> str:
    """The stored rows hold S's output as text decoded with "replace", so its bytes are that text encoded again (stage A's table passes
    the bytes themselves; review N2)."""
    return row_kind(row["question"], row["source"], row["gold"], row["S"].encode(), j)


def quantiles(values: list) -> list:
    v = sorted(values)
    return [v[int(p * (len(v) - 1))] for p in (0.1, 0.25, 0.5, 0.75, 0.9)]


def main(first_errors: str, forced: str, out: str) -> None:
    rows = {r["id"]: r for r in map(json.loads, pathlib.Path(first_errors).read_text(encoding="utf-8").split("\n")[:-1])}
    items = json.loads(pathlib.Path(forced).read_text())
    table: dict = {"per_task": {}, "total": {}}
    total, total_one = collections.Counter(), collections.Counter()
    print("S-wrong items of the eight editing tasks on the 1,200 published items: count by kind, then how many one forced byte completes")
    for t in TASKS:
        count, one, margins, wrong_rows, wrong_picks, answer_rows = collections.Counter(), collections.Counter(), [], 0, 0, 0
        f_right = body_right = 0
        for x in items[t]:
            r = rows[x["id"]]
            k = kind(r, x["j_star"])
            count[k] += 1
            one[k] += x["forced_needed"] == 1
            wrong_rows += sum(rank > 1 for rank in x["tf_gold_rank"])
            wrong_picks += x["sdt"]          # by generate's rule, the argmax over 520 classes folded (B3); the line above counts folded ranks
            answer_rows += len(x["tf_gold_rank"])
            if k == KINDS[0]:
                margins.append(x["margins"]["margin"])
                f_right += r["F_correct"]
                body_right += r["body_correct"]
        n = len(items[t])
        total.update(count)
        total_one.update(one)
        table["per_task"][t] = {"S_wrong": n, "kinds": {k: count[k] for k in KINDS}, "completed_with_one_forced_byte": {k: one[k] for k in KINDS},
                                "teacher_forced_wrong_rows_per_item": wrong_rows / n, "teacher_forced_wrong_picks_per_item_sdt": wrong_picks / n,
                                "answer_rows_per_item": answer_rows / n,
                                "at_the_first_edit_row": {"margin_quantiles_10_25_50_75_90": quantiles(margins), "F_right": f_right,
                                                          "S_with_F_body_right": body_right}}
        print(f"  {t:10s} {n:3d} | " + " | ".join(f"{count[k]:3d} ({one[k]:2d})" for k in KINDS)
              + f" | teacher-forced wrong rows {wrong_rows / n:4.2f} of {answer_rows / n:4.1f} | at the edit row: margin median {quantiles(margins)[2]:5.2f}, F right {f_right}, S with F's body right {body_right}")
    table["total"] = {"S_wrong": sum(total.values()), "kinds": {k: total[k] for k in KINDS}, "completed_with_one_forced_byte": {k: total_one[k] for k in KINDS}}
    print("  total", json.dumps(table["total"]))
    out_dir = pathlib.Path(out)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "failure_kinds.json").write_text(json.dumps(table, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3])
