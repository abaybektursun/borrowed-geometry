"""Where S first goes wrong on one item, as one row: the first divergence j* (SPEC C51; adoptions B1 and B6; openings O9 to O12).

`row(s, f, body)` takes S's and F's `decode` rows of one item (and S with F's body, when read) and returns the row of
`studies/bytegraft/results/look2_first_errors/first_errors.py`, which calls it: the question line, the source text (the last quoted
span of the question line), the gold, S's and F's outputs, j* (S's `first_error`), C49's offset, the gold byte and S's byte at j*, S's
folded rank and probability of the gold byte there, S's probability of its own byte, F's probability of the gold byte there (on F's own
prefix), and whether S's first L bytes copy the source; on the eight editing tasks also the first edit row and the kind of S's first
error relative to it (opening O15, SPEC C58; `edit_row`, `kind`), from the prompt, the gold and S's output alone. Stage A adds S's
margins at j* (B4), the deciding byte's class (B6) and, on the published items, the forced-byte count and `sdt` (B2, B3), and writes
`rounds/R1/first_errors.jsonl`.

A row from parquet holds bytes and numpy arrays; a `first_error` read back from parquet is NaN where it was None. Everything here is
read from rows already scored; nothing runs a model.
"""
from __future__ import annotations

import math
import re

YES_NO = ("contains_char", "contains_word")
QUOTES = ("\"", "'")
EDIT_TASKS = ("del_word", "ins_word", "sub_word", "swap_word", "del_char", "ins_char", "sub_char", "swap_char")
KINDS = ("at the first edit row", "starts with an operand", "case of the first letter", "before the edit row, other", "inside or after the edit",
         "no edit row inside the answer")


def edit_row(gold: bytes, source: bytes) -> int:
    """The first edit row (opening O15): the first answer byte where the gold departs from a plain copy of the source text (" " + the
    source, as bytes); for a deletion the first byte after the deleted span. It is len(gold) when the gold is a prefix of the copy (a
    deletion at the end), where no answer byte is the edit row."""
    row = 0
    while row < min(len(gold), len(source)) and gold[row] == source[row]:
        row += 1
    return row


def kind(question: str, source: str, gold: str, s_out: bytes, j: int) -> str:
    """Where S's first wrong byte j* sits relative to the first edit row e (opening O15): "no edit row inside the answer" (e at or past
    the gold's last byte: a deletion at the end, or a substitution of a letter with itself; review N1), "at the first edit row" (j* = e),
    "inside or after the edit" (j* > e), and before it: "starts with an operand" (j* = 1, and S's first word, not the gold's, begins or is
    begun by a quoted operand of the instruction other than the source), "case of the first letter" (j* = 1 and S's byte 1 is the gold's
    in another case), "before the edit row, other". `s_out` is S's output as bytes (review N2)."""
    e = edit_row(gold.encode(), (" " + source).encode())
    if e >= len(gold.encode()):
        return KINDS[5]
    if j == e:
        return KINDS[0]
    if j > e:
        return KINDS[4]
    operands = [o.lower() for o in re.findall(r'" (.*?) "', question)[:-1]]
    text = s_out.decode("utf-8", "replace")
    first = text.strip().split(" ")[0].lower() if text.strip() else ""
    gold_first = gold.strip().split(" ")[0].lower()
    if j == 1 and first and first != gold_first and any(o and (o.startswith(first) or first.startswith(o)) for o in operands):
        return KINDS[1]
    if j == 1 and len(s_out) > 1 and s_out[1:2].lower() == gold.encode()[1:2].lower():
        return KINDS[2]
    return KINDS[3]


def byte_class(byte) -> str:
    """Adoption B6: the class of one deciding byte: "letter", "space", "quote", "stop" (None, a stop class), "digit", or "other
    punctuation"."""
    if byte is None:
        return "stop"
    if byte.isalpha():
        return "letter"
    if byte.isspace():
        return "space"
    if byte in QUOTES:
        return "quote"
    if byte.isdigit():
        return "digit"
    return "other punctuation"


def _first_error(r: dict):
    fe = r["first_error"]
    return None if fe is None or (isinstance(fe, float) and math.isnan(fe)) else int(fe)


def row(s: dict, f: dict, body: dict | None = None) -> dict:
    """The first-divergence row of one item of the ten generation tasks from S's and F's `decode` rows (`body`: S with F's body)."""
    t = s["task"]
    if t in YES_NO:
        raise ValueError(f"{s['id']}: {t} is a Yes/No task, outside the ten generation tasks")
    q = bytes(s["prompt"]).decode("utf-8", "replace").rstrip().split("\n")[-1]
    spans = re.findall(r'" (.*?) "', q)
    source = spans[-1] if spans else None          # the text being edited: the last quoted span of the question line
    gold_b, gen_b = bytes(s["gold"]), bytes(s["generated"])
    g, w = gold_b.decode("utf-8", "replace"), gen_b.decode("utf-8", "replace")
    j = _first_error(s)
    ok = j is not None and j < len(s["gold_prob"])
    first = gen_b[:len(gold_b)].decode("utf-8", "replace")      # `decode` compares the first L bytes; bytes indexed, then decoded (review of 2026-11-09, N3)
    copies = None
    if source is not None and t not in ("spell", "spell_inverse"):
        copies = (" " + source).startswith(first.rstrip()) or first.strip().startswith(source)
    out = {"id": s["id"], "task": t, "question": q, "source": source, "gold": g, "S": w, "F": bytes(f["generated"]).decode("utf-8", "replace")}
    if body is not None:
        out["S_with_F_body"] = bytes(body["generated"]).decode("utf-8", "replace")
    out.update({"S_correct": bool(s["correct"]), "F_correct": bool(f["correct"])})
    if body is not None:
        out["body_correct"] = bool(body["correct"])
    out.update({"j_star": j, "c49_offset": 1 if gold_b[:1] == b" " else 0,
                "gold_byte": gold_b[j:j + 1].decode("utf-8", "replace") if ok and j < len(gold_b) else None,
                "S_byte": gen_b[j:j + 1].decode("utf-8", "replace") if ok and j < len(gen_b) else None,
                "S_rank_of_gold": int(s["gold_rank"][j]) if ok else None, "S_p_gold": float(s["gold_prob"][j]) if ok else None,
                "S_p_own_byte": float(s["gen_prob"][j]) if ok and j < len(s["gen_prob"]) else None,
                "F_p_gold": float(f["gold_prob"][j]) if ok and j < len(f["gold_prob"]) else None, "S_output_copies_source": copies})
    editing = t in EDIT_TASKS and source is not None
    out.update(edit_row=edit_row(gold_b, (" " + source).encode()) if editing else None,
               kind=kind(q, source, g, gen_b, j) if editing and j is not None else None)
    return out
