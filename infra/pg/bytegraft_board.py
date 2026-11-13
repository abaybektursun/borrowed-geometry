"""BYTEGRAFT results table (studies/bytegraft/SPEC.md §4, §5.2, §5.4, §9.2).

Everything here reads and writes one `root` directory:

    board.jsonl            one row per entry; class is computed on read, never stored
    nonllm_<season>.json   {"tag": "bytegraft-nonllm-<season>", "blobs": [recipe hashes, `bytegraft_bank.recipe_blob`]}
    reads.jsonl            {round, entry, best, n, discordant, diff}: paired read of `entry` against `best` on that round's check
    best.json              {"best": id}, plus promotions.jsonl, one row per change
    freeze2.json           {"k": clustered over plain SE, ...}
    eta.jsonl              {round, eta}: the Ladder step for that round
    lessons.jsonl          §5.2, one row per question
    rounds/R<k>/PLAN.md    holds a line `test_entry: <id>` for the leading lesson
    mount/R<k>/            the editor's data folder, built by `build_mount` from MOUNT_FILES (SPEC §9.2)

Fail loud: no try/except, no fallback.
"""
from __future__ import annotations

import collections
import itertools
import json
import math
import pathlib
import re
import shutil

import numpy as np
import pandas as pd
import torch

from infra.pg.bytegraft_items import jsonl_lines, read_jsonl as read_rows
from infra.pg.bytegraft_models import HEAD_SLICES, LAYER_ORDER, NEURON_SLICES, head_slice, neuron_slice, tensor_sha

LLM_TOOLS = {"LLM-written", "LLM-selected"}
TOOL_CLASSES = LLM_TOOLS | {"closed-form", "gradient", "structure"}
REQUIRED = ("id", "season", "round", "parents", "chain", "tools", "family", "N")
SCORE_FIELDS = ("G_dev", "G_check", "drop", "per_task")
# adoption B5 (Yang et al. 2502.11177): C by `decode` beside C by `decode_strict`, which also needs the closing bytes, and the share of
# correct `dev` items that stop after the answer, with F's beside it. BOARD.md and the entry rows hold all six; the editor's table shows
# the `dev` ones only, since SPEC §5.4 rule 3 shows editors `check` through the Ladder alone (review of 2026-11-09, C3)
STRICT_FIELDS = ("C_dev", "C_strict_dev", "stops_dev", "stops_dev_F", "C_check", "C_strict_check")
EDITOR_STRICT_FIELDS = ("C_dev", "C_strict_dev", "stops_dev", "stops_dev_F")
ENTRY_CHECK_FIELDS = ("C_check", "C_strict_check", "tasks_check", "adjusted_check", "stops_check")   # an entry's own `check` reads, never in the editor's table
GUARD_FIELDS = ("retained", "lambada_decode", "execute", "rand", "parse", "meters")
SIZE_FIELDS = ("changed_entries", "norm", "carry")
COST_FIELDS = ("gpu_s", "tokens", "dollars")
LINE_FIELDS = ("tried", "happened", "taught", "next")   # §0: the four lines of every entry
PROMOTE_Z = 2.6
SCALAR_LINE = 3.0         # points, RESEARCH_methods.md round 1
TASK_STEP = 5.0
MAX_CHALLENGERS = 3
LESSON_FIELDS = {"id", "round", "entries", "cause_tag", "evidence", "claim", "predicted_effect", "test_entry", "status"}
TEXT_SUFFIXES = {".md", ".jsonl", ".json", ".txt", ".csv", ".tsv"}
# The editor's data folder, SPEC §9.2, as paths under the results-table root (a directory is copied whole, `archive` through
# ARCHIVE_FILES): the editor's results table, the lessons, archive patches with tensors.parquet and neurons.npz, the swap map, the
# layer map, the neuron map with the copy-effect map and the ranking by ‖Δ(n)‖ labelled as a comparison (neurons_topk/), the check of
# `attribution` the editor job reads, the outputs of stage A's opening reads, the slice reads, the reader runs' DIAGNOSIS.md, the
# SVDs of Δ, deep/, and the first-divergence table (`dev` and published items only, never `check`; the leak scan reads it as any record).
MOUNT_FILES = ("BOARD_editor.md", "lessons.jsonl", "archive", "swap_map.json", "layer_map.json", "neurons_topk", "attribution.json",
               "rounds/R*/stage_a.json", "rounds/R*/stage_a_*.json", "rounds/R*/slice_keep.json", "rounds/R*/DIAGNOSIS.md", "svd", "deep",
               "rounds/R*/first_errors.jsonl")
ARCHIVE_FILES = {"patch.json", "patch.safetensors", "tensors.parquet", "neurons.npz"}  # item-level results stay out
CONTEXT_FILES = ("neurons_topk/S.json", "neurons_topk/F.json")  # the neuron map's contexts, filtered in the folder's copy (C47)
PROSE_SUFFIXES = {".md", ".txt"}                                  # redacted in the folder's copy (C47); every other text file raises on a hit
# `check` values in the round records the editor's data folder copies (SPEC §5.4 rule 3, §9.2; stage A review N1), as dotted paths with
# `*` for any key: numbers in points go to the round's η grid, per-task maps to 5 points, and shares, ratios, counts and text drawn
# from `check` leave the folder's copy. The records under the results-table root keep every value.
CHECK_FIELDS = {
    "stage_a.json": {
        "points": ("gap.gap_f", "gap.se_f", "pair.d", "pair.se", "pair.lo", "pair.hi", "drift.C_first", "drift.C_second", "parts.*", "alpha_all.*",
                   "alpha_body.*", "scalar", "row", "gains", "readout.S", "readout.F", "readout.identity", "s50.gap", "s50.by_rung.*.G",
                   "slices.*.*.G_check", "v26.empty_patch_floor.G_check", "v26.A1_ulp.check.C", "v26.A1_ulp.check.G"),
        "tasks": ("v26.A1_ulp.check.tasks", "v26.A1_ulp.check.G_tasks"),
        "drop": ("pair.p", "drift.items_equal", "s50.by_rung.*.fraction", "s50.ratio", "s50.best_fraction", "s50.lesson",
                 "v26.empty_patch_floor.break_check", "v26.A1_ulp.check.changed", "v26.A1_ulp.check.stops")},
    "stage_a_ulp.json": {"points": ("check.C", "check.G"), "tasks": ("check.tasks", "check.G_tasks"), "drop": ("check.changed", "check.stops")},
    "slice_keep.json": {"points": ("*.*.G_check",)},
    # not in MOUNT_FILES: the reader reads it raw from the stage B job's out/ for R-B and rounds it here (bytegraft_reader); its
    # pass/fail flags (fprime_half, nodelta_wins, nodelta_matches) and outcome rows stay, as stage_a.json's readout and table do
    "stage_b.json": {"points": ("fits.*.*", "gains.*", "fprime.*")},
}


class BoardError(ValueError):
    """A refused entry, a broken lesson or a mount leak."""


def read_jsonl(path) -> list:
    path = pathlib.Path(path)
    return read_rows(path) if path.exists() else []


def append_jsonl(path, row: dict):
    with open(path, "a") as f:
        f.write(json.dumps(row, sort_keys=True) + "\n")


# ------------------------------------------------------------------------------------------------ entries and classes
def tag_blobs(root, season: int):
    """The recipe blobs of the tag of the set of rounds, or None before the tag exists."""
    path = pathlib.Path(root) / f"nonllm_{season}.json"
    return set(json.loads(path.read_text())["blobs"]) if path.exists() else None


def class_of(entry: dict, by_class: dict, root) -> str:
    """§4.2. Parents' classes carry the ancestors, since a parent's class already reads its own lineage. Before the tag of the set of rounds
    exists and before any LLM entry, a script reads `N`: rounds 1 and 2 run before the tag and their recipes enter its tree."""
    parents = [by_class[p] for p in entry["parents"]]
    if set(entry["tools"]) & LLM_TOOLS or "L" in parents:
        return "L"
    if "R" in parents:
        return "R"
    blobs = tag_blobs(root, entry["season"])
    if blobs is None:
        return "R" if "L" in by_class.values() else "N"
    return "N" if entry["recipe_blob"] in blobs else "R"


def entries(root) -> list:
    """All entries in results-table order, each with its class computed from `board.jsonl`, `parents` and the tag."""
    rows, by_class = read_jsonl(pathlib.Path(root) / "board.jsonl"), {}
    for row in rows:
        row["class"] = by_class[row["id"]] = class_of(row, by_class, root)
    return rows


def add_entry(root, entry: dict) -> str:
    """Refuses a missing parent, a repeated id, a stored class, an unknown tool class, or a script with no recipe hash.
    Returns the computed class."""
    missing = [f for f in REQUIRED if f not in entry]
    if missing:
        raise BoardError(f"entry lacks {missing}")
    if "class" in entry:
        raise BoardError("class is computed, not stored")
    if set(entry["tools"]) - TOOL_CLASSES:
        raise BoardError(f"unknown tool class {sorted(set(entry['tools']) - TOOL_CLASSES)}")
    rows = entries(root)
    by_class = {r["id"]: r["class"] for r in rows}
    if entry["id"] in by_class:
        raise BoardError(f"repeated id {entry['id']}")
    absent = [p for p in entry["parents"] if p not in by_class]
    if absent:
        raise BoardError(f"missing parent {absent}")
    if not set(entry["tools"]) & LLM_TOOLS and not entry.get("recipe_blob"):
        raise BoardError(f"script entry {entry['id']} has no recipe_blob")
    verdict = class_of(entry, by_class, root)
    append_jsonl(pathlib.Path(root) / "board.jsonl", entry)
    return verdict


# ------------------------------------------------------------------------------------------------ entry fields (adoptions A8, A10, A11, A15)
NEURON_TENSOR = re.compile(r"^model\.layers\.(\d+)\.mlp\.(gate_proj|up_proj|down_proj)\.weight$")
BODY_TENSOR = re.compile(r"^model\.layers\.\d+\.")
NAMED_BY = ("top_contexts", "copy_effect", "patch", "ablate_effect")       # tools that name neurons; `acts` reads a whole layer
READ_MAX = 16             # a call counts as reading the neurons it names only when it names at most this many (a whole-layer patch names 8,192)
FIT_TOOLS = ("fit", "solve", "gains", "prune", "fit_terms")               # library calls that set values the editor did not write one by one
SUPER_K = 100
# The fields a row of the kernel's scratch logs must hold, with their types (`bytegraft_scorer.scratch_rows`); a row without them
# refuses the commit with "bad_row" (review of 2026-11-08, no-number items).
TOOL_ROW = {"fn": str, "args_summary": dict}
REASON_ROW = {"layer": int, "neuron": int, "sha256": dict, "reason": str}
HEAD_REASON_ROW = {"layer": int, "head": int, "span": list, "sha256": dict, "reason": str}   # `write_head`'s rows, in the same file
LOWRANK_REASON_ROW = {"tensor": str, "term": int, "sha256": dict, "reason": str}             # `write_lowrank`'s rows, in the same file


def break_rate(rows_s: list, rows_t: list):
    """The share of items correct under S and wrong under θ, matched by id. None for no items. Unmatched ids raise."""
    by = {r["id"]: bool(r["correct"]) for r in rows_t}
    if {r["id"] for r in rows_s} != set(by):
        raise BoardError("the two item sets differ")
    return sum(bool(r["correct"]) and not by[r["id"]] for r in rows_s) / len(rows_s) if rows_s else None


def neurons_of(s_state: dict, p_state: dict) -> set:
    """(layer, neuron) of every body neuron whose gate row, up row or down column changed, after the cast."""
    out = set()
    for k in s_state:
        m = NEURON_TENSOR.match(k)
        if m is None:
            continue
        moved = s_state[k].to(torch.float32) != p_state[k].to(torch.float32)
        axis = 0 if m.group(2) == "down_proj" else 1
        out |= {(int(m.group(1)), int(i)) for i in moved.any(axis).nonzero().view(-1).tolist()}
    return out


def super_weights(s_state: dict, k: int = SUPER_K) -> list:
    """(tensor, flat index) of S's k largest-magnitude entries over all body tensors."""
    rows = []
    for name in sorted(s_state):
        if BODY_TENSOR.match(name):
            flat = s_state[name].to(torch.float32).reshape(-1).abs()
            top = torch.topk(flat, min(k, flat.numel()))
            rows += [(float(v), name, int(i)) for v, i in zip(top.values.tolist(), top.indices.tolist())]
    rows.sort(key=lambda r: (-r[0], r[1], r[2]))
    return [(name, i) for _, name, i in rows[:k]]


def super_weight_count(s_state: dict, p_state: dict, top: list) -> int:
    """How many of `top` (from `super_weights`) θ changed, after the cast."""
    return sum(bool(s_state[name].to(torch.float32).reshape(-1)[i] != p_state[name].to(torch.float32).reshape(-1)[i]) for name, i in top)


def changed_outside(s_state: dict, p_state: dict) -> list:
    """Names of the tensors θ changed outside the body MLPs (attention, norms, head, encoder, decoder, predictor), after the cast: a
    change there has no neuron, so no read share and no reason row covers it (review of 2026-11-08, C6)."""
    return [k for k in sorted(s_state) if NEURON_TENSOR.match(k) is None
            and bool((s_state[k].to(torch.float32) != p_state[k].to(torch.float32)).any())]


def fitted_after(tool_rows: list):
    """For a reason row's time, the first `fit`, `solve`, `gains`, `prune` or `fit_terms` call at or after it in the tool-use record, as
    {"fn", "time"}, or None when none came, or when a `reset()` or a `load_patch` came first (the reason was for a state the editor then
    dropped; review of 2026-11-10, C4). Times are to the second and the record is in call order, so a call in the same second as the row
    counts as after it."""
    calls = [(r["time"], r["fn"]) for r in tool_rows if r["fn"] in FIT_TOOLS + ("reset", "load_patch") and "time" in r]

    def first(when: str):
        for t, fn in calls:
            if t >= when:
                return None if fn in ("reset", "load_patch") else {"fn": fn, "time": t}
        return None
    return first


def then_fitted(row: dict, by: dict, committed: dict) -> dict:
    """A reason row kept for a unit whose values a fit changed after the row: the row, how it is kept, the call, and both hashes."""
    how = "reasoned by the editor, then fitted" if set(row["slices"].values()) == {"reason"} else "written by the editor, then fitted"
    return {**row, "kept_as": how, "fitted_by": by, "sha256_committed": committed}


def reasons_for(rows: list, neurons: set, state: dict, tool_rows=()) -> list:
    """The rows of patch_reasons.jsonl for the neurons in `neurons` (the committed support's). A row whose slices, as `write_neuron`
    or `write_reasons` hashed them, hash the same in the committed state is kept as it is (review of 2026-11-08, C6). A neuron with no
    such row keeps its last row when a fit, solve, gains or prune call came after that row (`fitted_after`; the tool-use record
    `tool_rows`), marked "written (or reasoned) by the editor, then fitted" with the committed hashes beside the written ones. A row
    for values that a raw edit, a load or a reset replaced does not stay. A head's row (`write_head`) has no neuron and is not one."""
    valid = [r for r in rows if "neuron" in r and r["sha256"] and set(r["sha256"]) <= set(NEURON_SLICES)]
    now = lambda r: {k: tensor_sha(neuron_slice(state, r["layer"], r["neuron"], k)) for k in r["sha256"]}   # noqa: E731
    kept = [r for r in valid if (r["layer"], r["neuron"]) in neurons and now(r) == r["sha256"]]
    held = {(r["layer"], r["neuron"]) for r in kept}
    first, last = fitted_after(tool_rows), {(r["layer"], r["neuron"]): r for r in valid}
    for unit, r in last.items():
        by = first(r["time"]) if unit in neurons and unit not in held and "time" in r else None
        if by:
            kept.append(then_fitted(r, by, now(r)))
    return kept


HEAD_TENSOR = re.compile(r"^model\.layers\.(\d+)\.self_attn\.(q_proj|k_proj|v_proj|o_proj|q_norm|k_norm)\.weight$")


def heads_of(s_state: dict, p_state: dict, head_dim: int) -> dict:
    """{(layer, head): the slices (HEAD_SLICES keys) that differ from S} for every attention head whose q, k or v rows, o columns or q_norm
    or k_norm gain entries changed, after the cast; head h holds rows, columns or entries h*head_dim to (h+1)*head_dim."""
    key_of = {v: k for k, v in HEAD_SLICES.items()}
    out: dict = {}
    for k in s_state:
        m = HEAD_TENSOR.match(k)
        if m is None:
            continue
        moved = s_state[k].to(torch.float32) != p_state[k].to(torch.float32)
        at = moved.any(0) if m.group(2) == "o_proj" else (moved.any(1) if moved.ndim == 2 else moved)
        for h in sorted({int(i) // head_dim for i in at.nonzero().view(-1).tolist()}):
            out.setdefault((int(m.group(1)), h), set()).add(key_of[m.group(2)])
    return out


def head_reason_fields(rows: list, state: dict, s_state: dict, head_dim, tool_rows=(), units=None) -> dict:
    """A commit's head reasons, by the rule `reasons_for` applies to neurons: "head_reasons", the rows `write_head` wrote for heads the
    committed state changed whose slices, as hashed then, hash the same in the committed state; "head_unexplained", the changed heads
    whose changed slices are not all named by those rows (a row covers only the slices it names), with their count. A changed head that
    those rows leave unexplained keeps its last row when a fit, solve, gains or prune call came after it, as `reasons_for` keeps a
    neuron's, and counts as explained. `head_dim` None (a model with no attention heads) gives no head fields. `units`, a state, names the
    changed heads in place of `state` (the commit's state without its `lowrank` ops: a rank-1 term is accounted as a term)."""
    if head_dim is None:
        return {"head_reasons": [], "head_unexplained": None}
    changed = heads_of(s_state, state if units is None else units, head_dim)
    kept = [r for r in rows if "head" in r and (r["layer"], r["head"]) in changed and r["sha256"] and set(r["sha256"]) <= set(HEAD_SLICES)
            and all(tensor_sha(head_slice(state, r["layer"], r["span"], k)) == h for k, h in r["sha256"].items())]
    named: dict = {}
    for r in kept:
        named.setdefault((r["layer"], r["head"]), set()).update(r["sha256"])
    first = fitted_after(tool_rows)
    last = {(r["layer"], r["head"]): r for r in rows if "head" in r and r["sha256"] and set(r["sha256"]) <= set(HEAD_SLICES)}
    for x, slices in changed.items():
        r = last.get(x)
        by = first(r["time"]) if r is not None and "time" in r and not slices <= named.get(x, set()) else None
        if by:
            kept.append(then_fitted(r, by, {k: tensor_sha(head_slice(state, r["layer"], r["span"], k)) for k in r["sha256"]}))
            named[x] = set(slices)
    left = sorted(x for x, slices in changed.items() if not slices <= named.get(x, set()))
    return {"head_reasons": kept, "head_unexplained": {"count": len(left), "heads": [list(x) for x in left]}}


def lowrank_reason_fields(rows: list, patch, tool_rows=()) -> dict:
    """A commit's reasons for its rank-1 terms: column k of each `lowrank` op is the term (tensor, k). A `write_lowrank` row for that
    tensor whose u and v hash as that column's is kept; a term with no such row keeps the last row written for (tensor, k) only when the
    first fit-type call after that row is `fit_terms`, the one call that changes a term's factors (review of 2026-11-10, C4), marked
    "written by the editor, then fitted" with the committed hashes; every other term is unexplained, with its count."""
    valid = [r for r in rows if "tensor" in r and "term" in r and set(r.get("sha256") or {}) == {"u", "v"}]
    first, kept, left = fitted_after(tool_rows), [], []
    for op in patch.ops:
        if op["op"] != "lowrank":
            continue
        U, V = patch.arrays[op["U"]], patch.arrays[op["V"]]
        for k in range(U.shape[1]):
            now = {"u": tensor_sha(torch.as_tensor(U[:, k])), "v": tensor_sha(torch.as_tensor(V[:, k]))}
            same = [r for r in valid if r["tensor"] == op["tensor"] and r["sha256"] == now]
            last = [r for r in valid if r["tensor"] == op["tensor"] and r["term"] == k]
            by = first(last[-1]["time"]) if not same and last and "time" in last[-1] else None
            by = by if by and by["fn"] == "fit_terms" else None
            if same or by:
                kept.append({**(same[-1] if same else then_fitted(last[-1], by, now)), "term_in_commit": k})
            else:
                left.append([op["tensor"], k])
    return {"lowrank_reasons": kept, "lowrank_unexplained": {"count": len(left), "terms": left}}


def reason_fields(rows: list, neurons: set, state: dict, tool_rows=()) -> dict:
    """A commit's reasons (`reasons_for`) and its `unexplained` field: the support neurons with no reason row kept, and their count."""
    kept = reasons_for(rows, neurons, state, tool_rows)
    left = sorted(neurons - {(r["layer"], r["neuron"]) for r in kept})
    return {"reasons": kept, "unexplained": {"count": len(left), "neurons": [list(x) for x in left]}}


def tool_use(rows: list, neurons: set) -> dict:
    """Counts per function in the tool-use record, and the share of `neurons` (the committed support's) that a call to
    `top_contexts`, `copy_effect`, `patch` or `ablate_effect` named before the commit; "any" is the union of those four. A call
    counts as reading the neurons it names only when it names at most READ_MAX of them, so a whole-layer patch reads none
    ("read_share"); "read_share_any_size" counts every call. "acts" is the share whose layer an `acts` call read, reported apart: it
    reads a whole layer and names no neuron (review of 2026-11-08, C4). Shares are None for a support with no body neuron."""
    counts = dict(sorted(collections.Counter(r["fn"] for r in rows).items()))
    named: dict = {fn: set() for fn in NAMED_BY}
    named_any: dict = {fn: set() for fn in NAMED_BY}
    layers_read = set()
    for r in rows:
        a = r["args_summary"]
        if r["fn"] in NAMED_BY and isinstance(a.get("layer"), int):
            listed = a.get("neurons", a.get("neuron"))
            listed = listed if isinstance(listed, list) else [listed]
            units = {(a["layer"], n) for n in listed if isinstance(n, int)}
            named_any[r["fn"]] |= units
            if len(listed) <= READ_MAX:
                named[r["fn"]] |= units
        elif r["fn"] == "acts" and isinstance(a.get("layer"), int):
            layers_read.add(a["layer"])
    acts = {x for x in neurons if x[0] in layers_read}

    def share(found: set):
        return len(neurons & found) / len(neurons) if neurons else None

    def shares(by: dict) -> dict:
        return {k: share(v) for k, v in {**by, "any": set().union(*by.values()), "acts": acts}.items()}
    return {"counts": counts, "support_neurons": len(neurons), "read_max": READ_MAX, "read_share": shares(named),
            "read_share_any_size": shares(named_any)}


def reason_scores(rows: list, planted: list) -> dict:
    """The known-answer run R1 (adoptions A11): precision and recall of the neurons named in reason rows against the planted
    (layer, neuron) list. Precision is None when no neuron is named. A head's row (`write_head`) names no neuron and is left out."""
    named, want = {(r["layer"], r["neuron"]) for r in rows if "neuron" in r}, {tuple(x) for x in planted}
    if not want:
        raise BoardError("an empty planted list")
    both = named & want
    return {"named": len(named), "planted": len(want), "both": len(both), "precision": len(both) / len(named) if named else None,
            "recall": len(both) / len(want)}


def r1_reasons(manifest: list, rows: list, planted: list) -> dict:
    """R1's reason scores (review of 2026-11-08, C1): "standing_commit" scores the reasons of the commit that stands, the last commit
    in manifest.jsonl, which hold only its support's neurons whose written values it keeps; with no commit the start patch stands,
    with no reason. "whole_file" scores every row of patch_reasons.jsonl, writes later undone included."""
    commits = [c for c in manifest if c["kind"] == "commit"]
    standing = commits[-1]["reasons"] if commits else []
    return {"standing_commit": {**reason_scores(standing, planted), "commit": commits[-1]["n"] if commits else None},
            "whole_file": reason_scores(rows, planted)}


# ------------------------------------------------------------------------------------------------ carry
def carry(s_state: dict, p_state: dict, f_state: dict, n_null: int = 100, seed: int = 0) -> dict:
    """cos²(P, Δ restricted to P's support), P = realized change, Δ = F − S, over all tensors. `lowrank` reads on the expanded
    matrix, since P is realized. Comparison: Δ shuffled within each tensor, on the same support. A patch with `repeat` reads n/a."""
    if LAYER_ORDER in p_state:
        return {"carry": None, "null_q95": None, "reads": "n/a"}
    pairs = []
    for k in sorted(s_state):
        p = (p_state[k].double() - s_state[k].double()).view(-1)
        idx = p.nonzero().squeeze(1)
        if idx.numel():
            pairs.append((p[idx], (f_state[k].double() - s_state[k].double()).view(-1), idx))
    if not pairs:
        return {"carry": None, "null_q95": None, "reads": "n/a"}
    gen = torch.Generator().manual_seed(seed)

    def cos2(draw) -> float:
        dot, pp, dd = 0.0, 0.0, 0.0
        for p, d, idx in pairs:
            restricted = d[draw(d, idx)]
            dot, pp, dd = dot + float(p @ restricted), pp + float(p @ p), dd + float(restricted @ restricted)
        return dot * dot / (pp * dd) if dd > 0 else 0.0

    value = cos2(lambda d, idx: idx)
    null = [cos2(lambda d, idx: torch.randperm(d.numel(), generator=gen)[:idx.numel()]) for _ in range(n_null)]
    q95 = float(np.quantile(null, 0.95))
    return {"carry": value, "null_q95": q95, "reads": "carries" if value > 0.5 and value > q95 else "adds"}


# ------------------------------------------------------------------------------------------------ promotion and the Ladder
def plain_se(discordance: float, n: int, k: float) -> float:
    """SE = k·100·√(d/n), in points."""
    return k * 100.0 * math.sqrt(discordance / n)


def ladder_eta(discordance: float, n: int, k: float) -> float:
    return 2.0 * plain_se(discordance, n, k)


def ladder(values: list, eta: float) -> list:
    """The Ladder rule for a score to maximize: a new value is shown only if it beats the last shown one by η, rounded to the
    η grid. Otherwise the last shown value stands."""
    assert eta > 0, "η must be positive"
    shown, best = [], -math.inf
    for v in values:
        if v > best + eta:
            best = round(v / eta) * eta
        shown.append(best)
    return shown


def pooled_z(rows: list, k: float) -> float:
    """Disjoint fresh sets pool: the item-weighted mean difference over the SE of those same items, with the clustered k."""
    n = sum(r["n"] for r in rows)
    diff = sum(r["n"] * r["diff"] for r in rows) / n
    discordant = sum(r["discordant"] for r in rows)
    se = k * 100.0 * math.sqrt(discordant) / n
    return diff / se if se > 0 else 0.0


def promote(root, round_k: int):
    """§5.4. Returns the new best or None. A challenger's selection-round read does not count, and at most 3 challengers are read
    per round. Reads pool only against the current best."""
    root = pathlib.Path(root)
    best = json.loads((root / "best.json").read_text())["best"]
    k = json.loads((root / "freeze2.json").read_text())["k"]
    chosen = {r["id"]: r["round"] for r in entries(root)}
    reads = [r for r in read_jsonl(root / "reads.jsonl") if r["best"] == best and r["round"] <= round_k]
    current = {r["entry"] for r in reads if r["round"] == round_k}
    if len(current) > MAX_CHALLENGERS:
        raise BoardError(f"{len(current)} challengers read in round {round_k}, at most {MAX_CHALLENGERS}")
    scores = {}
    for c in sorted(current):
        rows = [r for r in reads if r["entry"] == c and r["round"] > chosen[c]]
        if len({r["round"] for r in rows}) != len(rows):
            raise BoardError(f"{c}: two reads in one round cannot pool")
        if rows:
            scores[c] = pooled_z(rows, k)
    passed = {c: z for c, z in scores.items() if z >= PROMOTE_Z}
    if not passed:
        return None
    winner = max(sorted(passed), key=lambda c: passed[c])
    (root / "best.json").write_text(json.dumps({"best": winner}))
    append_jsonl(root / "promotions.jsonl", {"round": round_k, "old": best, "new": winner, "z": passed[winner]})
    return winner


def rank_test(l_scores: list, n_scores: list) -> float:
    """§10 `METHOD`: exact one-sided rank test of L above N. p is the share of the labelings with U at or below the observed U,
    where U counts (l, n) pairs with n above l, ties at one half. U ≤ 1 at 4 against 4 gives p = 2/70 = 0.029."""
    def u(left, right) -> float:
        return sum((r > x) + 0.5 * (r == x) for x in left for r in right)
    pooled = list(l_scores) + list(n_scores)
    observed = u(l_scores, n_scores)
    splits = list(itertools.combinations(range(len(pooled)), len(l_scores)))
    low = 0
    for chosen in splits:
        left = [pooled[i] for i in chosen]
        right = [pooled[i] for i in range(len(pooled)) if i not in chosen]
        low += u(left, right) <= observed
    return low / len(splits)


def rollback_subsets(tools: list) -> list:
    """§10 `TOOLS`: the 2^c subsets of the c tool classes on a patch's ops, each with the op positions that stay. A closed-form
    step that stays while a class it was solved on goes is flagged `dependent`, since its values assumed those ops."""
    classes = sorted(set(tools))
    out = []
    for r in range(len(classes) + 1):
        for dropped in itertools.combinations(classes, r):
            out.append({"dropped": list(dropped), "keep": [i for i, t in enumerate(tools) if t not in dropped],
                        "dependent": "closed-form" in classes and "closed-form" not in dropped and bool(dropped)})
    return out


def n_seconds(root) -> dict:
    """§8: class N seconds from round 3 on equal the kernel seconds of the P0-lineage editors, split 8 : 6.5 : 5.5 by round, and
    half at each cap in rounds 4 and 5. The exploratory run from S is outside this count."""
    rows = [e for e in entries(root) if e["class"] == "L" and e.get("kernel_s") is not None and not e.get("from_s")]
    total = sum(e["kernel_s"] for e in rows)
    shares = {3: 8.0, 4: 6.5, 5: 5.5}
    return {"editors": len(rows), "kernel_s": total, "per_round": {r: total * s / sum(shares.values()) for r, s in shares.items()},
            "per_cap": {r: total * s / sum(shares.values()) / (1 if r == 3 else 2) for r, s in shares.items()}}


def expected_max(n: int) -> float:
    """E[max] of n standard normals, by numeric integration: the selection bar printed beside each new best."""
    x = np.linspace(-10, 10, 20001)
    phi = np.exp(-x * x / 2) / math.sqrt(2 * math.pi)
    cdf = np.cumsum(phi) * (x[1] - x[0])
    density = n * cdf ** (n - 1) * phi
    return float((x * density).sum() * (x[1] - x[0]))


# --------------------------------------------------------------------------------- results tables
def cell(value) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.3f}"
    return json.dumps(value, sort_keys=True) if isinstance(value, (dict, list)) else str(value)


def table(rows: list, fields: list) -> str:
    lines = ["| " + " | ".join(fields) + " |", "|" + "---|" * len(fields)]
    return "\n".join(lines + ["| " + " | ".join(cell(r.get(f)) for f in fields) + " |" for r in rows]) + "\n"


def round_log(root, rows: list) -> str:
    """N candidates read per round, and E[max] × SE."""
    k_path = pathlib.Path(root) / "freeze2.json"
    k = json.loads(k_path.read_text())["k"] if k_path.exists() else None
    lines = ["\n| round | candidates read | E[max] × SE |", "|---|---|---|"]
    for r in sorted({e["round"] for e in rows}):
        n = sum(1 for e in rows if e["round"] == r and e.get("G_check") is not None)
        reads = [x for x in read_jsonl(pathlib.Path(root) / "reads.jsonl") if x["round"] == r]
        bar = ""
        if n and reads and k is not None:
            top = max(reads, key=lambda x: x["diff"])
            bar = f"{expected_max(n) * plain_se(top['discordant'] / top['n'], top['n'], k):.3f}"
        lines.append(f"| {r} | {n} | {bar} |")
    return "\n".join(lines) + "\n"


def format_route(root):
    """§8: when `scalar` reaches its line, that reference's gain prints beside every entry."""
    path = pathlib.Path(root) / "freeze2.json"
    gain = json.loads(path.read_text()).get("scalar_gain") if path.exists() else None
    return gain if gain is not None and gain > SCALAR_LINE else None


def board_md(root) -> str:
    """BOARD.md, generated in full from `board.jsonl`, never edited by hand."""
    rows = entries(root)
    fields = ["id", "round", "parents", "class", "chain", "tools", "family", "N", *SIZE_FIELDS, *SCORE_FIELDS, *STRICT_FIELDS, *GUARD_FIELDS,
              *COST_FIELDS, *LINE_FIELDS]
    route = format_route(root)
    if route is not None:
        fields.insert(fields.index("G_check") + 1, "format_route")
        rows = [{**r, "format_route": route} for r in rows]
    text = "# Results table\n\n" + table(rows, fields) + round_log(root, rows)
    (pathlib.Path(root) / "BOARD.md").write_text(text)
    return text


def round_task_totals(per_task: dict) -> dict:
    """Per-task totals rounded to 5 points."""
    return {t: TASK_STEP * round(v / TASK_STEP) for t, v in per_task.items()}


def editor_rows(root) -> list:
    """Entries with `check` values shown by the Ladder alone (G_check; §5.4 rule 3), per round in results-table order: every guard column
    and each entry's own `check` reads (ENTRY_CHECK_FIELDS: C_check, C_strict_check among them) removed (review of 2026-11-09, C3)."""
    rows = [{k: v for k, v in e.items() if k not in GUARD_FIELDS and k not in ENTRY_CHECK_FIELDS} for e in entries(root)]
    etas = {r["round"]: r["eta"] for r in read_jsonl(pathlib.Path(root) / "eta.jsonl")}
    for r in sorted({e["round"] for e in rows if e.get("G_check") is not None}):
        if r not in etas:
            raise BoardError(f"round {r} has check values and no η")
        group = [e for e in rows if e["round"] == r and e.get("G_check") is not None]
        for e, shown in zip(group, ladder([e["G_check"] for e in group], etas[r])):
            e["G_check"] = shown
            e["drop"] = None if e.get("G_dev") is None else e["G_dev"] - shown
            e["per_task"] = round_task_totals(e["per_task"]) if e.get("per_task") else None
    return rows


def board_editor_md(root) -> str:
    """BOARD_editor.md: `check` rounded by §5.4, guards dropped."""
    fields = ["id", "round", "parents", "class", "chain", "tools", "family", "N", *SIZE_FIELDS, *SCORE_FIELDS, *EDITOR_STRICT_FIELDS, *COST_FIELDS, *LINE_FIELDS]
    text = "# Results table for editors\n\n" + table(editor_rows(root), fields)
    (pathlib.Path(root) / "BOARD_editor.md").write_text(text)
    return text


# ------------------------------------------------------------------------------------------------ lessons
def lookup(entry: dict, metric: str):
    """A dotted path into an entry, `G_check` or `per_task.spell`. A missing value is None."""
    value = entry
    for part in metric.split("."):
        value = value.get(part) if isinstance(value, dict) else None
    return value


def resolve(root, pointer: dict):
    """An evidence pointer resolves when its file is saved and holds its key: a column of a parquet, a name in an npz, a dotted
    path in a json, a dotted path in some row of a jsonl, a substring of a text file."""
    path = pathlib.Path(root) / pointer["file"]
    if not path.is_file():
        raise BoardError(f"evidence file not saved: {pointer['file']}")
    key = pointer["key"]
    if path.suffix == ".parquet":
        found = key in pd.read_parquet(path).columns
    elif path.suffix == ".npz":
        found = key in np.load(path).files
    elif path.suffix == ".json":
        found = lookup(json.loads(path.read_text()), key) is not None
    elif path.suffix == ".jsonl":
        found = any(lookup(r, key) is not None for r in read_jsonl(path))
    else:
        found = key in path.read_text()
    if not found:
        raise BoardError(f"evidence key {key!r} not in {pointer['file']}")


def shortfalls(root, round_k: int) -> dict:
    """Family to the ids of its entries whose prediction missed. An entry states `prediction` {metric, interval} from PLAN.md."""
    out: dict = {}
    for e in entries(root):
        if e["round"] != round_k or "prediction" not in e:
            continue
        value = lookup(e, e["prediction"]["metric"])
        lo, hi = e["prediction"]["interval"]
        if value is None or not lo <= value <= hi:
            out.setdefault(e["family"], []).append(e["id"])
    return out


def leading(rows: list) -> dict:
    """The row with the largest predicted effect per GPU-s."""
    return max(rows, key=lambda r: (abs(r["predicted_effect"]["value"]) / r["predicted_effect"]["gpu_s"], r["id"]))


def validate_lessons(root, round_k: int):
    """§5.2 at a round boundary. Raises on a broken pointer, a shortfall group with no row, or a next plan that does not name
    the leading row's `test_entry`."""
    root = pathlib.Path(root)
    rows = [r for r in read_jsonl(root / "lessons.jsonl") if r["round"] == round_k]
    for r in rows:
        if set(r) != LESSON_FIELDS:
            raise BoardError(f"lesson {r.get('id')}: fields {sorted(set(r) ^ LESSON_FIELDS)}")
        for pointer in r["evidence"]:
            resolve(root, pointer)
    covered = {e for r in rows for e in r["entries"]}
    for family, ids in shortfalls(root, round_k).items():
        if not covered & set(ids):
            raise BoardError(f"shortfall group {family} has no lesson row")
    if not rows:
        return
    lead = leading(rows)
    plan = root / "rounds" / f"R{round_k + 1}" / "PLAN.md"
    if not plan.is_file():
        raise BoardError(f"no plan at {plan}")
    if not re.search(rf"^test_entry:\s*{re.escape(lead['test_entry'])}\s*$", plan.read_text(), re.M):
        raise BoardError(f"{plan} does not name test_entry {lead['test_entry']} for {lead['id']}")


def score_lessons(root, round_k: int) -> dict:
    """After the next read: `status` is `landed` or `missed`, computed from `metric` and `interval`. Returns the round's hit rate
    and whether the plan was too narrow: no miss and no new cause tag doubles the long-shot share."""
    root = pathlib.Path(root)
    rows = read_jsonl(root / "lessons.jsonl")
    by_id = {e["id"]: e for e in entries(root)}
    for r in rows:
        if r["status"] is None and r["round"] == round_k and r["test_entry"] in by_id:
            value = lookup(by_id[r["test_entry"]], r["predicted_effect"]["metric"])
            lo, hi = r["predicted_effect"]["interval"]
            if value is not None:
                r["status"] = "landed" if lo <= value <= hi else "missed"
    (root / "lessons.jsonl").write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))
    scored = [r for r in rows if r["round"] == round_k and r["status"] is not None]
    earlier = {r["cause_tag"] for r in rows if r["round"] < round_k}
    new_tag = any(r["cause_tag"] not in earlier for r in rows if r["round"] == round_k)
    missed = sum(r["status"] == "missed" for r in scored)
    return {"scored": len(scored), "hit_rate": None if not scored else 1 - missed / len(scored),
            "too_narrow": bool(scored) and missed == 0 and not new_tag}


# ------------------------------------------------------------------------------------------------ the mount
def leak_pattern(check_words: list) -> re.Pattern:
    """Each `check` word and sentence, whole, in any case, plus each word in its spelled form. A letter neighbour is no hit, so
    `fade` does not fire inside a hash."""
    forms = set()
    for w in check_words:
        forms.add(re.escape(w))
        if " " not in w:
            forms.add(re.escape(" ".join(w)))
    alternation = "|".join(sorted(forms, key=len, reverse=True))
    return re.compile(rf"(?<![A-Za-z0-9])(?:{alternation})(?![A-Za-z0-9])", re.I)


def scan(folder: pathlib.Path, pattern: re.Pattern):
    for path in sorted(folder.rglob("*")):
        if path.is_file() and path.suffix in TEXT_SUFFIXES:
            hit = pattern.search(path.read_text(errors="replace"))
            if hit:
                raise BoardError(f"{path.name} quotes a check item: {hit.group()!r}")


def _archive_filter(folder: str, names: list) -> list:
    return [n for n in names if (pathlib.Path(folder) / n).is_file() and n not in ARCHIVE_FILES]


def drop_contexts(path: pathlib.Path, pattern: re.Pattern) -> dict:
    """Rewrites one context file of the neuron map ({"L<l>N<n>": {"+": [...], "-": [...]}}) without each context whose `before`, `at`
    or `after` text, or the three joined, holds a hit. Returns {"total", "per_neuron"}, the latter for each neuron that lost one."""
    table = json.loads(path.read_text())
    per_neuron = {}
    for key, signs in table.items():
        for sign, contexts in signs.items():
            kept = [c for c in contexts if not any(pattern.search(t) for t in (c["before"], c["at"], c["after"], c["before"] + c["at"] + c["after"]))]
            if len(kept) < len(contexts):
                per_neuron[key] = per_neuron.get(key, 0) + len(contexts) - len(kept)
            signs[sign] = kept
    path.write_text(json.dumps(table))
    return {"total": sum(per_neuron.values()), "per_neuron": per_neuron}


FIRST_ERROR_FILES = "rounds/R*/first_errors.jsonl"     # rows that hold a drawn check word are dropped in the folder's copy (review of 2026-11-09, U2)


def drop_rows(path: pathlib.Path, pattern: re.Pattern) -> dict:
    """In the folder's copy of one first-divergence table, drops each row whose line holds a drawn `check` word or sentence (the text the
    leak scan reads), as C47 drops neuron-map contexts. Returns {"total", "per_set_task"} of the rows dropped."""
    lines = jsonl_lines(path.read_text(encoding="utf-8"))
    kept = [line for line in lines if not pattern.search(line)]
    gone = collections.Counter(f'{r["set"]}:{r["task"]}' for r in map(json.loads, (line for line in lines if pattern.search(line))))
    path.write_text("".join(line + "\n" for line in kept), encoding="utf-8")
    return {"total": len(lines) - len(kept), "per_set_task": dict(gone)}


def redact(path: pathlib.Path, pattern: re.Pattern) -> int:
    """Each hit in one prose file becomes `[word]`. Returns the count."""
    text, n = pattern.subn("[word]", path.read_text(errors="replace"))
    if n:
        path.write_text(text)
    return n


def _reach(obj: dict, parts: list) -> list:
    """(dict, key) pairs a dotted path with `*` for any key reaches in `obj`; a part with no such key reaches nothing."""
    keys = list(obj) if parts[0] == "*" else [parts[0]]
    if len(parts) == 1:
        return [(obj, k) for k in keys if k in obj]
    return [pair for k in keys if isinstance(obj.get(k), dict) for pair in _reach(obj[k], parts[1:])]


def round_check(record: dict, fields: dict, eta: float) -> dict:
    """`record` with its `check` values as §5.4 rule 3 shows them (CHECK_FIELDS): points to the η grid, per-task maps to 5 points, the
    rest removed."""
    for path in fields.get("points", ()):
        for d, k in _reach(record, path.split(".")):
            if isinstance(d[k], (int, float)) and not isinstance(d[k], bool):
                d[k] = round(d[k] / eta) * eta
    for path in fields.get("tasks", ()):
        for d, k in _reach(record, path.split(".")):
            d[k] = round_task_totals(d[k])
    for path in fields.get("drop", ()):
        for d, k in _reach(record, path.split(".")):
            del d[k]
    return record


def build_mount(root, round_k: int, check_words: list) -> pathlib.Path:
    """Builds `mount/R<k>` from MOUNT_FILES only, each at its path under the results-table root; a name with no file yet is left
    out. Then, in the copy only, the `check` values of the round records are rounded by §5.4 (`round_check`, with each round's η; a
    round record with no η raises; stage A review N1), every context of the neuron map and every row of a first-divergence table that
    holds a drawn `check` word or sentence is dropped (C47; review of 2026-11-09, U2) and every hit in a prose file (.md, .txt) becomes
    `[word]` (SPEC §9.2, C47), with the counts and the η used in the folder's `mount.json` (`check_rounded`, `contexts_dropped`,
    `first_error_rows_dropped`, `words_redacted`). Last, it searches each text file for every drawn `check` word
    and sentence, and a hit raises, leaving the failed copy at `mount/R<k>.failed` and no mount: a hit in any other record is a leak."""
    root = pathlib.Path(root)
    board_editor_md(root)
    final, work = root / "mount" / f"R{round_k}", root / "mount" / f"R{round_k}.failed"
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    for pattern in MOUNT_FILES:
        for src in sorted(root.glob(pattern)):
            rel = src.relative_to(root)
            (work / rel).parent.mkdir(parents=True, exist_ok=True)
            if src.is_dir():
                shutil.copytree(src, work / rel, ignore=_archive_filter if rel == pathlib.Path("archive") else None)
            else:
                shutil.copy2(src, work / rel)
    etas, rounded = {r["round"]: r["eta"] for r in read_jsonl(root / "eta.jsonl")}, {}
    for path in sorted(work.glob("rounds/R*/*.json")):
        if path.name in CHECK_FIELDS:
            k = int(path.parent.name[1:])
            if k not in etas:
                raise BoardError(f"{path.relative_to(work)} holds check values and round {k} has no η")
            path.write_text(json.dumps(round_check(json.loads(path.read_text()), CHECK_FIELDS[path.name], etas[k]), indent=1, sort_keys=True))
            rounded[str(path.relative_to(work))] = etas[k]
    hits = leak_pattern(check_words)
    files = {rel: drop_contexts(work / rel, hits) for rel in CONTEXT_FILES if (work / rel).is_file()}
    rows = {str(p.relative_to(work)): drop_rows(p, hits) for p in sorted(work.glob(FIRST_ERROR_FILES))}
    redacted = {str(p.relative_to(work)): redact(p, hits) for p in sorted(work.rglob("*")) if p.is_file() and p.suffix in PROSE_SUFFIXES}
    (work / "mount.json").write_text(json.dumps({"check_rounded": rounded, "contexts_dropped": {"total": sum(f["total"] for f in files.values()), "files": files},
                                                 "first_error_rows_dropped": {"total": sum(f["total"] for f in rows.values()), "files": rows},
                                                 "words_redacted": redacted}, indent=1, sort_keys=True))
    scan(work, hits)
    if final.exists():
        shutil.rmtree(final)
    work.rename(final)
    return final
