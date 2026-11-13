"""BYTEGRAFT `olora_1` (GRAFT.md first steps item 12 (b)): a rank-1 LoRA trained on the token model O (allenai/OLMo-2-0425-1B) itself,
with phase 1's data and budget, scored with `token_decode` on join_1's 340 dev items beside join_1's stored results and on all 1,200 dev
items. No LLM. Notes: studies/bytegraft/NOTES_olora.md.

The step's three lines (MISSION.md).
1. Conventional version: train a LoRA on the host for the tasks. This is it.
2. Doing it: yes, once, in the field's own form, because a result must be read against it: O joined at run time to the fine-tuned byte
   model F, with no training, scored 0.390 over 12 tasks on 340 dev items (O alone 0.192; O carrying P0, the LoRA trained for the byte
   model, 0.296; `join_1`).
3. Intention: where the untrained join stands against the cheapest standard training inside the same host. If the LoRA trained on O is
   well above 0.390, the join is a way to compose without training, not a way to do better than training, and that is how it is
   written. If it is at or below 0.390, a join with no trained number matches standard training at 753,664 numbers.

    BG_LOG=<log> bash infra/aws_pg/bg_launch.sh 60 120 infra.aws_pg.jobs.bytegraft_olora --type g6e.2xlarge,g6e.4xlarge \\
      --weights models--allenai--OLMo-2-0425-1B,models--allenai--dolma2-tokenizer \\
      --s3-prefix results/bytegraft/olora/olora_2 --args "<the --args string in NOTES_olora.md, Launch>"

The LoRA, PEFT's form as phase 1's `lora` arm (bytegraft_matched_grad_script.json; bytegraft_lib.lora_start, factor_fit): every 2-D body
weight (q, k, v, o, gate, up, down of 16 layers, 112) reads y = W0 x + (x V) Uᵀ · α/r, r = 1, α = 32, U = 0 and V uniform in ±1/√n drawn
as `lora_start` draws it for the mirrored run's SEED; 753,664 trained numbers. Here the branch is a forward hook beside the frozen weight,
as PEFT computes it; phase 1 wrote W0 + c U Vᵀ into the weight each step and took the whole-tensor gradient (bytegraft_lib.py:731-750),
the same gradient in exact arithmetic.

Data and budget: the mirrored run (`m1m_lora_lr1e-4_1`) ran three `factor_fit` calls, FITS = tokens:seed:lr each; a fit stopped at the
first step whose padded byte count (D_c's 32 rows and D_o's 8 rows, each batch padded to a multiple of 64; bytegraft_fit.step_bytes)
reached tokens × 6 (bytegraft_lib.py:765-766). Its fit_log.jsonl holds each step's 40 ids (bytegraft_lib.py:756-757). This job trains on
exactly those D_c rows, in that order, 32 per step, for the same number of steps per fit, each fit a fresh AdamW (betas 0.9, 0.95, eps
1e-8, weight decay 0) on phase 1's schedule (bytegraft_fit.schedule over DEFAULTS' 2,000 steps, 10% warmup), gradients of U and V clipped
together at 0.5. Loss: cross entropy on the answer's tokens given the prompt's tokens (the D_c text cut after its last `Answer: "`, as
bytegraft_fit.cute_style_row cuts it), at phase 1's weight for that term, 0.5. Phase 1's other two terms are not here: KL(F ‖ θ) on F's
520 byte classes has no counterpart over O's tokens, and the anchor KL(S ‖ θ) on D_o is left out by the design (cross entropy alone), so
the logged D_o rows are counted, not read. Forwards and weights in fp32, TF32 off.

Known answers, each a stop that saves and exits non-zero: (d1) the fit log has one line per fit and 40 ids per step, the first 32 D_c ids
and the last 8 D_o ids; (d2) phase 1's padded byte count over the logged rows reaches each fit's cap at exactly the logged step and not
before; (d3) no fit row is an evaluation item, by id or by its question; (d4) every one of join_1's items is a dev item with its O-alone,
all-heads and O + P0 records; (d5a) the unit parser gives every dev item's word or sentence; (d5) no fit row's word or sentence is a dev
item's (join_1's 340 among them) exactly; overlaps by stem for single words do not stop (STEM_RULE: listed with both words, and every
evaluation number reported twice, on all items and with the stem-overlap items left out); all overlaps go to unit_overlaps.jsonl. Then on O: (1) with U = 0 the hooked model's `token_decode` equals O's stored rows on 20 published items, 0
differing; (2) O alone on 20 of join_1's items gives join_1's stored O-alone texts exactly; (3) the trained numbers count the mirrored
run's N (753,664); per rate (4) after 20 steps the loss on the first fit batch is below its value at the start; after training (5) the
merged weights equal W0 + (α/r) U Vᵀ in float64 within a relative 1e-6, while the merge without α/r would sit above 1e-6; (6) the merged
model's answer logits on the first fit batch equal the hooked model's within 1e-3 of the trained change (the largest logit change from
O), which must itself exceed 1e-3.
The trained factors (as phase 1 stores them, (α/r) U and V) and the step rows are saved inside the training loop.

Which rate is quoted (HEADLINE_RULE, printed in the output): frozen before launch (2026-11-11), the headline is the rate 3e-4 run (phase
1's better rate for the byte model); the 1e-4 run is printed beside it. Nothing is chosen on the evaluation items. Beside every table
(TRAINING_NOTE): training prompts are the bank's zero-shot D_c documents and evaluation uses the 4-shot contexts, as phase 1 trained P0 and
as F itself was trained; this LoRA sees the same rows and steps as P0 but has labels only at the answer's token positions, with no teacher
distribution and no anchor rows.
"""
from __future__ import annotations

import argparse
import collections
import json
import pathlib
import re
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

from infra.aws_pg.jobs import bytegraft_join as BJ
from infra.pg import bytegraft_fit as B
from infra.pg.bytegraft_items import jsonl_lines

ALPHA = 32                      # bytegraft_matched_grad_script.json, cell 1: ALPHA = 32 for the lora arms (PEFT's default)
RANK = 1                        # the script's r = SIZE // Σ (m + n) over the 112 tensors: 1,000,000 // 753,664 (checked in the job)
MARKER = 'Answer: "'            # bytegraft_fit.cute_style_row's cut (bytegraft_fit.py:111-112): the answer is every byte after it
TEMPLATES = {"Spell out the word ": 0, "Write the word ": 0, "Is there a ": 1, "Delete every instance of ": 1, "Add ": 2, "Substitute ": 2,
             "Swap ": 2}         # the CUTE question templates and how many single quoted words come before the word or sentence
HEADLINE_RULE = ("Frozen before launch (2026-11-11): the headline is the rate 3e-4 run (phase 1's better rate for the byte model); the "
                 "1e-4 run is printed beside it. Nothing is chosen on the evaluation items.")
TRAINING_NOTE = ("Training prompts are the bank's zero-shot D_c documents (Question: <q>\\nAnswer: \"); evaluation uses the 4-shot contexts, "
                 "as phase 1 trained P0 and as F itself was trained. This LoRA sees the same rows and steps as P0 but has labels only at the "
                 "answer's token positions, with no teacher distribution and no anchor rows.")
STEM_RULE = ("Decided 2026-11-11: an exact overlap of word or sentence between a fit row and a dev item stops the job; an overlap by stem "
             "(single words, bytegraft_probe.stem) does not stop it: each is listed with both words, and every evaluation number is reported "
             "twice, on all items and with the evaluation items whose word has a stem overlap left out. On the bank, checked offline that day: "
             "0 exact; 13 fit rows by stem, on 8 dev words, which leaves out 11 of join_1's 340 items and 56 of the 1,200 dev items.")
KA_ITEMS = 20
LOSS_CHECK_STEP = 20
TOL_MERGE, TOL_FORWARD = 1e-6, 1e-3
SAVE_EVERY = 100
CONDITIONS = ("O_plain", "O", "all", "O+P0")   # join_1's records read here: token_decode, the step path, the all-heads join, O + P0


# ------------------------------------------------------------------------------------------------ text
def split_row(text: str) -> tuple:
    """A D_c document into (prompt, answer) at its last `Answer: "`, as phase 1 cut it."""
    cut = text.rindex(MARKER) + len(MARKER)
    return text[:cut], text[cut:]


def fit_question(text: str) -> str:
    """The question of a D_c document, `Question: <q>\\nAnswer: "...`."""
    assert text.startswith("Question: ") and '\nAnswer: "' in text, text[:120]
    return text[len("Question: "):text.rindex('\nAnswer: "')]


def dev_question(context: str) -> str:
    """The question of a dev item: its context's last line, without the trailing ` Answer: "`."""
    last = context.rsplit("\n", 1)[-1]
    assert last.endswith(' Answer: "'), last[-120:]
    return last[:-len(' Answer: "')]


def unit_of(question: str) -> str:
    """The word or sentence a CUTE question is about: the text between its (2k + 1)-th and its last double quote, k the template's single
    quoted words before it, without the padding spaces; spell_inverse's spaced letters joined. Known answer d5a: this gives every dev
    item's `word_or_sentence`."""
    k = [v for p, v in TEMPLATES.items() if question.startswith(p)]
    assert len(k) == 1, f"not one CUTE template: {question[:120]!r}"
    span = '"'.join(question.split('"')[2 * k[0] + 1:-1]).strip()
    return span.replace(" ", "") if question.startswith("Write the word ") else span


def unit_overlap(fit_text: dict, dev: dict, join_ids: list) -> dict:
    """Known answers d5a and d5, on CPU: the parser gives every dev item's word or sentence; then no fit row's word or sentence equals a dev
    item's exactly. Overlaps by stem for a single word (`bytegraft_probe.stem`, the rule bytegraft_join's published sample uses) do not
    stop (STEM_RULE): they are listed with both words, and the dev items whose word has one are returned to be left out of the second
    reading. join_1's items are dev items, so they are inside the comparison. Returns gates, record, every overlap and the left-out ids."""
    from infra.aws_pg.jobs.bytegraft_probe import stem
    parser_differ = [i for i, x in dev.items() if unit_of(dev_question(x["context"])) != x["word_or_sentence"]]
    dev_units = collections.defaultdict(list)
    for i, x in sorted(dev.items()):
        dev_units[x["word_or_sentence"]].append(i)
    stems = collections.defaultdict(list)
    for u in dev_units:
        if " " not in u:
            stems[stem(u)].append(u)
    join_units = {dev[i]["word_or_sentence"] for i in join_ids}
    fit_units = {i: unit_of(fit_question(t)) for i, t in fit_text.items()}
    hits = []
    for i, u in sorted(fit_units.items()):
        if u in dev_units:
            hits.append({"fit_id": i, "fit_unit": u, "rule": "exact", "dev_units": [u]})
        elif " " not in u and stem(u) in stems:
            hits.append({"fit_id": i, "fit_unit": u, "rule": "stem", "stem": stem(u), "dev_units": stems[stem(u)]})
    for h in hits:
        h["dev_ids"] = [j for v in h["dev_units"] for j in dev_units[v]]
        h["join_item"] = bool(set(h["dev_units"]) & join_units)
    task = lambda i: re.sub(r"_\d+$", "", i)     # noqa: E731
    forms = {"dev": {x["task"]: dev_question(x["context"]) for _, x in sorted(dev.items())},
             "d_c": {task(i): fit_question(t) for i, t in sorted(fit_text.items())}}
    distinct = set(fit_units.values())
    record = {"compared": {"fit_rows": len(fit_units), "fit_units": len(distinct), "fit_single_words": sum(" " not in u for u in distinct),
                           "dev_items": len(dev), "dev_units": len(dev_units), "dev_single_word_stems": len(stems), "join_items": len(join_ids),
                           "join_units": len(join_units)},
              "parser_differ": parser_differ[:10], "overlap_rows": len(hits), "overlap_fit_units": len({h["fit_unit"] for h in hits}),
              "by_rule": dict(collections.Counter(h["rule"] for h in hits)), "rows_on_join_units": sum(h["join_item"] for h in hits),
              "examples": [h for h in hits if h["rule"] == "exact"][:10],
              "stem_overlaps": [{"fit_id": h["fit_id"], "fit_word": h["fit_unit"], "stem": h["stem"], "dev_words": h["dev_units"],
                                 "join_item": h["join_item"]} for h in hits if h["rule"] == "stem"], "forms": forms}
    left_out = sorted({j for h in hits if h["rule"] == "stem" for j in h["dev_ids"]})
    record["left_out"] = {"dev_items": len(left_out), "join_items": len(set(left_out) & set(join_ids)), "ids": left_out, "rule": STEM_RULE}
    return {"gates": {"d5a the unit parser gives every dev item's word or sentence": not parser_differ,
                      "d5 no fit row's word or sentence is a dev item's exactly": not any(h["rule"] == "exact" for h in hits)},
            "record": record, "hits": hits, "left_out": set(left_out)}


def jsonl(raw: bytes) -> list:
    """The rows of a JSON Lines file split on "\n" alone (`bytegraft_items.jsonl_lines`): `str.splitlines()` also splits on U+2028,
    U+0085 and others left raw inside the strings of ordinary text, which stopped olora_1 on the bank's d_o.jsonl (2026-11-11)."""
    return [json.loads(x) for x in jsonl_lines(raw.decode("utf-8"))]


# ------------------------------------------------------------------------------------------------ the mirrored run's fits
def fits_of(script_set: list) -> tuple:
    """(the fits as (max_tokens, seed, lr), SIZE, SEED) from the mirrored run's --script-set, parsed as the script parses FITS."""
    s = dict(x.split("=", 1) for x in script_set)
    assert s["ARM"] == "lora", s
    fits = []
    for x in s["FITS"].split(","):
        p = x.split(":")
        assert len(p) == 3, f"a lora fit is tokens:seed:lr, not {x!r}"
        fits.append({"max_tokens": int(p[0]), "seed": int(p[1]), "lr": float(p[2])})
    return fits, int(s["SIZE"]), int(s["SEED"])


def fit_steps(fits: list, log: list, d_c: dict, d_o: dict) -> dict:
    """Each fit's steps as (D_c ids, D_o ids) from the fit log, with known answers d1 and d2 and phase 1's byte counts."""
    bc, bo = B.DEFAULTS["batch_c"], B.DEFAULTS["batch_o"]
    shape_ok = len(log) == len(fits) and all(len(ids) % (bc + bo) == 0 and ids for ids in log)
    steps = [[(ids[k:k + bc], ids[k + bc:k + bc + bo]) for k in range(0, len(ids), bc + bo)] for ids in log]
    missing = sorted({i for fs in steps for c, o in fs for i in c if i not in d_c} | {i for fs in steps for c, o in fs for i in o if i not in d_o})
    out = {"gates": {"d1 the fit log holds one line per fit, 40 ids per step, the D_c ids then the D_o ids": shape_ok and not missing},
           "missing_ids": missing[:20], "n_missing": len(missing), "steps": steps}
    if not out["gates"]["d1 the fit log holds one line per fit, 40 ids per step, the D_c ids then the D_o ids"]:
        return out
    budget, ok = [], True
    for f, fs in zip(fits, steps):
        cap, total, before = f["max_tokens"] * B.BYTES_PER_TOKEN, 0, None
        for c, o in fs:
            before = total
            total += B.step_bytes([B.cute_style_row(i, d_c[i]) for i in c], [B.ordinary_row(i, d_o[i]) for i in o], {"w_anchor": B.DEFAULTS["w_anchor"]})
        budget.append({**f, "steps": len(fs), "cap_bytes": cap, "padded_bytes": total, "padded_bytes_before_last_step": before,
                       "stops_at_logged_step": before < cap <= total})
        ok &= before < cap <= total
    out["budget"] = budget
    out["gates"]["d2 phase 1's padded byte count reaches each fit's cap at the logged step"] = ok
    return out


def counts(steps: list, rows: dict, d_c: dict, d_o: dict) -> dict:
    """What was trained on, per fit and in all, in phase 1's units and in the token model's."""
    per, seen = [], collections.Counter()
    for fs in steps:
        c_ids = [i for c, _ in fs for i in c]
        seen.update(c_ids)
        per.append({"steps": len(fs), "d_c_rows": len(c_ids), "d_o_rows_logged_not_read": sum(len(o) for _, o in fs),
                    "token_model": {"tokens": sum(len(rows[i]["ids"]) for i in c_ids),
                                    "answer_tokens": sum(rows[i]["answer"][1] - rows[i]["answer"][0] for i in c_ids),
                                    "padded_positions": sum(len(c) * max(len(rows[i]["ids"]) for i in c) for c, _ in fs)},
                    "bytes": {"d_c": sum(len(d_c[i].encode("utf-8")) for i in c_ids),
                              "d_c_answer": sum(len(split_row(d_c[i])[1].encode("utf-8")) for i in c_ids),
                              "d_o_logged": sum(len(d_o[i].encode("utf-8")) for _, o in fs for i in o)}})
    total = {k: sum(p[k] for p in per) for k in ("steps", "d_c_rows", "d_o_rows_logged_not_read")}
    for k in ("token_model", "bytes"):
        total[k] = {q: sum(p[k][q] for p in per) for q in per[0][k]}
    return {"per_fit": per, "total": total, "unique_d_c_rows": len(seen),
            "times_seen": dict(sorted(collections.Counter(seen.values()).items()))}


def token_rows(otok, d_c: dict, ids) -> dict:
    """D_c rows on the token model: [BOS] + the prompt's tokens + the answer's tokens, each part encoded as `token_decode` encodes a
    context; `answer` spans the answer's tokens (bytegraft_fit.positions reads logits[t] for id t + 1)."""
    out = {}
    for i in ids:
        prompt, answer = split_row(d_c[i])
        p = [otok.bos_token_id] + otok.encode(prompt, add_special_tokens=False)
        a = otok.encode(answer, add_special_tokens=False)
        assert a, (i, answer)
        out[i] = {"id": i, "ids": p + a, "answer": (len(p), len(p) + len(a))}
    return out


# ------------------------------------------------------------------------------------------------ the LoRA
def body_shapes(state: dict) -> dict:
    """Every 2-D body weight, as the matched script's BODY2D (cell 1)."""
    return {k: tuple(v.shape) for k, v in sorted(state.items()) if k.startswith("model.layers.") and v.ndim == 2}


def lora_start(shapes: dict, seed: int) -> dict:
    """Phase 1's start at rank 1 (bytegraft_lib.lora_start, :777-789): per tensor in sorted order U = 0 (m × 1) and V uniform in ±1/√n
    (n × 1), every V from one generator seeded by `seed`."""
    g = torch.Generator().manual_seed(seed)
    out = {}
    for k in sorted(shapes):
        m, n = shapes[k]
        out[k] = (torch.zeros(m, 1), (torch.rand(n, 1, generator=g) * 2 - 1) / n ** 0.5)
    return out


class Lora:
    """y = W0 x + (x V) Uᵀ · c on each named linear layer of `model`, c = α/r, U and V the trained parameters (PEFT's lora_B and lora_A)."""

    def __init__(self, model, shapes: dict, seed: int, alpha: float):
        self.model, self.names, self.c = model, sorted(shapes), alpha / RANK
        start = lora_start(shapes, seed)
        dev = next(model.parameters()).device
        self.U = {k: torch.nn.Parameter(start[k][0].to(dev)) for k in self.names}
        self.V = {k: torch.nn.Parameter(start[k][1].to(dev)) for k in self.names}
        self.handles = []

    def params(self) -> list:
        return [p for k in self.names for p in (self.U[k], self.V[k])]

    def count(self) -> int:
        return sum(p.numel() for p in self.params())

    def attach(self):
        """A forward hook on each layer adding its term, in PEFT's order: lora_B(lora_A(x)) · scaling."""
        assert not self.handles
        for k in self.names:
            mod = self.model.get_submodule(k[:-len(".weight")])
            assert isinstance(mod, torch.nn.Linear) and mod.bias is None, k
            self.handles.append(mod.register_forward_hook(lambda m, inp, out, k=k: out + (inp[0] @ self.V[k]) @ self.U[k].T * self.c))

    def detach(self):
        for h in self.handles:
            h.remove()
        self.handles = []

    def patch(self, M):
        """The factors as phase 1 stores them (factor_fit: one lowrank op per tensor, (α/r) U and V, sorted names, u{i} and v{i})."""
        ops = [{"op": "lowrank", "tensor": k, "U": f"u{i}", "V": f"v{i}"} for i, k in enumerate(self.names)]
        arrays = {}
        for i, k in enumerate(self.names):
            arrays[f"u{i}"] = (self.U[k].detach().cpu() * self.c).numpy().astype(np.float32)
            arrays[f"v{i}"] = self.V[k].detach().cpu().numpy().astype(np.float32)
        return M.Patch(ops, arrays, ["gradient"] * len(ops))


def merge_gate(model, w0: dict, lora: Lora) -> dict:
    """Known answer 5: the model's weights against W0 + c U Vᵀ in float64 from the trained parameters, as one relative error over the 112
    tensors; beside it the error a merge without c would show (c − 1) U Vᵀ, which must exceed the tolerance for the check to read."""
    err = gap = den = 0.0
    params = dict(model.named_parameters())
    for k in lora.names:
        uv = lora.U[k].detach().double().cpu() @ lora.V[k].detach().double().cpu().T
        ref = w0[k].double() + lora.c * uv
        err += float(((params[k].detach().double().cpu() - ref) ** 2).sum())
        gap += float((((lora.c - 1) * uv) ** 2).sum())
        den += float((ref ** 2).sum())
    out = {"relative_error": (err / den) ** 0.5, "without_alpha_error": (gap / den) ** 0.5, "tolerance": TOL_MERGE}
    out["pass"] = out["relative_error"] < TOL_MERGE < out["without_alpha_error"]
    return out


def forward_gate(hooked: torch.Tensor, merged: torch.Tensor, base: torch.Tensor) -> dict:
    """Known answer 6: the merged model's answer logits against the hooked model's. The largest gap must be below TOL_FORWARD times the
    trained change (the largest logit change from O, `base`), and that change above TOL_FORWARD. Relative, because two fp32 computation
    orders differ in proportion to the change: on the dry run's fake an exact merge (relative weight error 2.6e-8) gave a gap of 2.9e-3 on
    a change of 53 (review N4); a term on the wrong tensor gives a gap of the order of the change."""
    gap = (merged - hooked).abs()
    out = {"merged_vs_hooked": float(gap.max()), "median_gap": float(gap.median()), "trained_vs_O": float((hooked - base).abs().max()),
           "tolerance": TOL_FORWARD}
    out["pass"] = out["trained_vs_O"] > TOL_FORWARD and out["merged_vs_hooked"] < TOL_FORWARD * out["trained_vs_O"]
    return out


def answer_logits(model, rows: list) -> tuple:
    """Logits at the positions that predict each answer token, and those tokens: the rows right-padded (causal attention, so a real
    position never reads a pad) and read with the model's own forward."""
    pad = max(len(r["ids"]) for r in rows)
    x = torch.full((len(rows), pad), 0, dtype=torch.long, device=next(model.parameters()).device)
    for j, r in enumerate(rows):
        x[j, :len(r["ids"])] = torch.tensor(r["ids"], device=x.device)
    b, t = (v.to(x.device) for v in B.positions(rows))
    return model(x, use_cache=False).logits[b, t].float(), x[b, t + 1]


def loss_of(model, rows: list) -> torch.Tensor:
    """Phase 1's cross-entropy term on the answer's tokens at its weight (bytegraft_fit.skill_loss with no F term; DEFAULTS w_ce)."""
    logits, target = answer_logits(model, rows)
    return B.DEFAULTS["w_ce"] * F.cross_entropy(logits, target)


# ------------------------------------------------------------------------------------------------ tables
def tables(items: list, correct: dict, base: str) -> dict:
    """Accuracy per task and as the two means (the word tasks present; all tasks present) for every condition, join_1's bootstrap draws
    (2,000 per task, its seed), and, against `base`, the paired difference and the fixed and broken counts of the LoRA."""
    draws = BJ.task_draws(items)
    groups = {"word": [t for t in draws if t in BJ.WORD_TASKS], "all": list(draws)}
    acc = {g: {c: BJ.summarize(draws, v, ts) for c, v in correct.items()} for g, ts in groups.items()}
    out = {"accuracy": acc, "conditions": TRAINING_NOTE}
    if base:
        a = lambda c: np.asarray(correct[c], dtype=float)     # noqa: E731
        diff = {g: BJ.summarize(draws, a("lora") - a(base), ts) for g, ts in groups.items()}
        out["lora_minus_" + base] = diff
        out["side_by_side"] = {g: {"lora_on_O": acc[g]["lora"]["mean"], base: acc[g][base]["mean"], "lora_minus_" + base: diff[g]["mean"],
                                   "conditions": TRAINING_NOTE} for g in groups}
        out["paired_against_" + base] = {"fixed": int(sum(x and not y for x, y in zip(correct["lora"], correct[base]))),
                                         "broken": int(sum(y and not x for x, y in zip(correct["lora"], correct[base])))}
    return out


def readings(items: list, correct: dict, base: str, left_out: set) -> dict:
    """`tables` twice (STEM_RULE): on all items, and with the items whose word has a stem overlap with a fit row left out."""
    keep = [k for k, x in enumerate(items) if x["id"] not in left_out]
    return {"all_items": tables(items, correct, base),
            "stem_overlap_items_left_out": tables([items[k] for k in keep], {c: [v[k] for k in keep] for c, v in correct.items()}, base),
            "left_out": len(items) - len(keep), "rule": STEM_RULE}


# ------------------------------------------------------------------------------------------------ the job
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--work", default="/work/olora")
    ap.add_argument("--core", default="real", help='"real", or "module:attr" naming a fake core (the dry run)')
    ap.add_argument("--bank", required=True, help="the item-set folder: d_c.jsonl, d_o.jsonl, dev.jsonl, published.jsonl, manifest.json")
    ap.add_argument("--mirrored", required=True, help="the mirrored run's out/: args.json, fit_log.jsonl, result.json")
    ap.add_argument("--join", required=True, help="join_1's decodes.jsonl")
    ap.add_argument("--stored-o", required=True, help="O's stored token_decode rows on the published items")
    ap.add_argument("--rates", default="3e-4,1e-4", help="the peak rate of each run, in order")
    ap.add_argument("--headline", default="3e-4", help="the run quoted as the headline, frozen before launch (HEADLINE_RULE)")
    a = ap.parse_args()
    assert a.headline in a.rates.split(","), f"the headline rate {a.headline} is not among --rates {a.rates}"
    from infra.aws_pg.jobs.bytegraft_args import write_args
    write_args(a)
    if a.core == "real":
        from infra.pg.diff_harvest import hf_online_setup
        hf_online_setup()
    run(a)
    print("BYTEGRAFT_OLORA_OK", flush=True)


def run(a) -> None:
    from infra.aws_pg.jobs.bytegraft_look2 import Out, read_bytes
    from infra.aws_pg.jobs.bytegraft_rand import bank_files, read_stored
    from infra.pg.bytegraft_kernel import load_core
    core = load_core(a.core)
    M, Z = core.models, core.score
    out = Out(pathlib.Path(a.out), "olora")
    out.m["job"] = "olora"
    work = pathlib.Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    gates: dict = {}

    def stop(why: str):
        out.m["status"] = "stopped: " + why
        out.save("summary", {"stopped": out.m["status"], "gates": gates}, time.time())
        raise RuntimeError(out.m["status"])

    def check(step: str, new: dict, t0: float, record: dict):
        gates.update(new)
        out.save(step, {"gates": new, **record}, t0)
        if not all(new.values()):
            stop(", ".join(k for k, v in new.items() if not v))

    # -------------------------------------------------------------------- data, no model
    t0 = time.time()
    files = bank_files(a.bank, ("d_c.jsonl", "d_o.jsonl", "dev.jsonl", "published.jsonl"), read_bytes)
    (work / "dev.jsonl").write_bytes(files["dev.jsonl"])
    (work / "published.jsonl").write_bytes(files["published.jsonl"])
    dev = {x["id"]: x for x in core.items.load_set(work / "dev.jsonl")}
    published = {x["id"]: x for x in core.items.load_set(work / "published.jsonl")}
    mirrored = a.mirrored.rstrip("/")
    script_set = json.loads(read_bytes(mirrored + "/args.json"))["args"]["script_set"]
    fits, size, seed = fits_of(script_set)
    log = [r["data_ids"] for r in jsonl(read_bytes(mirrored + "/fit_log.jsonl"))]
    mirrored_n = json.loads(read_bytes(mirrored + "/result.json"))["N"]
    need_c = {i for ids in log for i in ids}
    d_c = {r["id"]: r["text"] for r in jsonl(files.pop("d_c.jsonl")) if r["id"] in need_c}
    d_o = {r["id"]: r["text"] for r in jsonl(files.pop("d_o.jsonl")) if r["id"] in need_c}
    plan = fit_steps(fits, log, d_c, d_o)
    steps = plan.pop("steps")
    check("data", plan["gates"], t0, {**{k: v for k, v in plan.items() if k != "gates"}, "fits": fits, "size": size, "seed": seed})
    assert len(steps[0]) >= LOSS_CHECK_STEP, f"the first fit has {len(steps[0])} steps, fewer than known answer 4 reads"

    t0 = time.time()
    fit_ids = sorted({i for fs in steps for c, _ in fs for i in c})
    dev_q = {dev_question(x["context"]): i for i, x in dev.items()}
    same_q = sorted((i, dev_q[fit_question(d_c[i])]) for i in fit_ids if fit_question(d_c[i]) in dev_q)
    same_id = sorted(set(fit_ids) & set(dev))
    join_recs = collections.defaultdict(dict)
    for r in jsonl(read_bytes(a.join)):
        join_recs[r["id"]][r["condition"]] = r
    ids = list(join_recs)
    short = [i for i in ids if i not in dev or not set(CONDITIONS) <= set(join_recs[i])]
    units = unit_overlap({i: d_c[i] for i in fit_ids}, dev, [i for i in ids if i in dev])
    if units["hits"]:
        (out.path / "unit_overlaps.jsonl").write_text("".join(json.dumps(h) + "\n" for h in units["hits"]))
    check("items", {**units["gates"], "d3 no fit row is an evaluation item, by id or by question": not same_q and not same_id,
                    "d4 every join_1 item is a dev item with its O-alone, all-heads and O + P0 records": not short and bool(ids)},
          t0, {"fit_rows_unique": len(fit_ids), "same_question": same_q[:10], "same_id": same_id[:10], "join_items": len(ids),
               "join_items_short": short[:10], "join_by_task": dict(collections.Counter(dev[i]["task"] for i in ids if i in dev)),
               "dev_items": len(dev), "units": units["record"], "join_ids": ids})

    # -------------------------------------------------------------------- O, and the known answers before training
    t0 = time.time()
    device = "cuda" if a.core == "real" else "cpu"
    assert not (a.core == "real" and torch.backends.cuda.matmul.allow_tf32), "fp32: TF32 matmuls are on"
    o = M.load("token_1b", device=device)
    otok = M.tokenizer_for("token_1b", o)
    for p in o.parameters():
        p.requires_grad_(False)
    w0 = M.state_of(o)
    dtypes = sorted({str(p.dtype) for p in o.parameters()})
    assert dtypes == ["torch.float32"], dtypes
    shapes = body_shapes(w0)
    rows = token_rows(otok, d_c, fit_ids)
    first = [rows[i] for i in steps[0][0][0]]
    trained = counts(steps, rows, d_c, d_o)
    out.save("plan", {"counts": trained, "body_tensors": len(shapes), "precision": "fp32 forwards and weights, TF32 off" if device == "cuda" else "fp32 (cpu)",
                      "rates": a.rates, "alpha": ALPHA, "rank_from_size": size // sum(m + n for m, n in shapes.values())}, t0)
    assert size // sum(m + n for m, n in shapes.values()) == 1, "the mirrored SIZE holds another rank than 1"

    t0 = time.time()
    stored = read_stored(a.stored_o, read_bytes)
    pub_ids = sorted(stored)
    pick = pub_ids[::max(1, len(pub_ids) // KA_ITEMS)][:KA_ITEMS]
    zero = Lora(o, shapes, seed, ALPHA)
    zero.attach()
    pub_differ = [i for i in pick if bytes(Z.token_decode(o, otok, published[i])["generated"]) != stored[i]["generated"]]
    zero.detach()
    alone_differ = [i for i in ids[:KA_ITEMS] if bytes(Z.token_decode(o, otok, dev[i])["generated"])
                    != join_recs[i]["O_plain"]["generated"].encode("latin-1")]
    with torch.no_grad():
        logits_o = answer_logits(o, first)[0].cpu()
    check("known_answers", {"1 with U = 0 the hooked model reproduces O's stored rows on 20 published items": len(pick) == KA_ITEMS and not pub_differ,
                            "2 O alone reproduces join_1's stored O-alone texts on 20 of its items": len(ids) >= KA_ITEMS and not alone_differ,
                            "3 the trained numbers count the mirrored run's N": zero.count() == mirrored_n == sum(m + n for m, n in shapes.values())},
          t0, {"published_differ": pub_differ, "o_alone_differ": alone_differ, "trained_numbers": zero.count(), "mirrored_N": mirrored_n})
    del zero

    # -------------------------------------------------------------------- one run per rate
    summary = {}
    items = [dev[i] for i in ids]
    all_dev = [dev[i] for i in sorted(dev)]
    for rate_s in a.rates.split(","):
        rate, name = float(rate_s), "lr" + rate_s
        folder = out.path / name
        folder.mkdir(parents=True, exist_ok=True)
        params = dict(o.named_parameters())
        assert all(torch.equal(params[k].detach().cpu(), w0[k]) for k in shapes), "O's weights are not W0 before the run"
        lora = Lora(o, shapes, seed, ALPHA)
        lora.attach()
        t0, t_train, n_steps, rec, written = time.time(), time.time(), sum(len(fs) for fs in steps), [], 0
        for f, fs in enumerate(steps):
            optim = torch.optim.AdamW(lora.params(), lr=rate, betas=B.DEFAULTS["betas"], weight_decay=0.0)
            for s, (c_ids, _) in enumerate(fs):
                loss = loss_of(o, [rows[i] for i in c_ids])
                optim.zero_grad(set_to_none=True)
                loss.backward()
                grad_norm = float(torch.nn.utils.clip_grad_norm_(lora.params(), B.DEFAULTS["clip"]))
                lr = B.schedule(s, B.DEFAULTS["steps"], rate, B.DEFAULTS["warmup"])
                for group in optim.param_groups:
                    group["lr"] = lr
                optim.step()
                rec.append({"fit": f, "step": s, "lr": lr, "loss": float(loss.detach()), "grad_norm": grad_norm, "seconds": round(time.time() - t_train, 2)})
                if f == 0 and s + 1 == LOSS_CHECK_STEP:
                    with torch.no_grad():
                        after = float(loss_of(o, first))
                    per_step = (time.time() - t_train) / LOSS_CHECK_STEP
                    check(f"{name}.loss_check", {f"4 ({name}) after 20 steps the loss on the first fit batch is below its start": after < rec[0]["loss"]},
                          t0, {"start": rec[0]["loss"], "after_20_steps": after, "seconds_per_step": per_step,
                               "projected_training_minutes": round(per_step * n_steps / 60, 1)})
                if len(rec) % SAVE_EVERY == 0 or s + 1 == len(fs):
                    with (folder / "train.jsonl").open("a") as fh:
                        fh.write("".join(json.dumps(r) + "\n" for r in rec[written:]))
                    written = len(rec)
                    lora.patch(M).write(folder / "factors")
                    out.save(f"{name}.train", {"steps_done": len(rec), "of": n_steps, "fit": f, "last": rec[-1]}, t0)

        t0 = time.time()
        with torch.no_grad():
            hooked = answer_logits(o, first)[0].cpu()
        lora.detach()
        patch = lora.patch(M)
        merged = M.apply(w0, patch)
        M.load_state(o, merged)
        del merged
        with torch.no_grad():
            plain = answer_logits(o, first)[0].cpu()
        mg = merge_gate(o, w0, lora)
        fw = forward_gate(hooked, plain, logits_o)
        check(f"{name}.after_training", {f"5 ({name}) the merged weights equal W0 + (α/r) U Vᵀ": mg["pass"],
                                         f"6 ({name}) the merged model's logits equal the hooked model's": fw["pass"]},
              t0, {"merge": mg, "forward": fw, "N": patch.size()})

        t0 = time.time()
        decoded = {}
        with (folder / "decodes.jsonl").open("w") as fh:
            for n, x in enumerate(all_dev):
                r = Z.token_decode(o, otok, x)
                decoded[x["id"]] = {"id": x["id"], "task": x["task"], "generated": bytes(r["generated"]).decode("latin-1"), "stop": r["stop"],
                                    "correct": bool(r["correct"])}
                fh.write(json.dumps(decoded[x["id"]]) + "\n")
                fh.flush()
                if (n + 1) % SAVE_EVERY == 0:
                    out.save(f"{name}.decode", {"items_done": n + 1, "of": len(all_dev)}, t0)
        join = {c: [bool(join_recs[i][c]["correct"]) for i in ids] for c in ("O", "all", "O+P0")}
        tab = readings(items, {**join, "lora": [decoded[i]["correct"] for i in ids]}, "all", units["left_out"])
        full = readings(all_dev, {"lora": [decoded[x["id"]]["correct"] for x in all_dev]}, "", units["left_out"])
        right = next((x for x in all_dev if decoded[x["id"]]["correct"]), None)
        wrong = next((x for x in all_dev if not decoded[x["id"]]["correct"]), None)
        samples = [{"id": x["id"], "prompt": x["context"], "gold": x["gold"], "generated": decoded[x["id"]]["generated"],
                    "correct": decoded[x["id"]]["correct"]} for x in (right, wrong) if x is not None]
        out.save(f"{name}.results", {"join_items": tab, "dev_1200": full, "samples": samples, "stem_rule": STEM_RULE,
                                     "stem_overlaps": units["record"]["stem_overlaps"],
                                     "o_step_equals_plain": [bool(join_recs[i]["O"]["correct"]) for i in ids] == [bool(join_recs[i]["O_plain"]["correct"]) for i in ids],
                                     "precision": "fp32", "headline_rule": HEADLINE_RULE, "headline": name == "lr" + a.headline,
                                     "conditions": TRAINING_NOTE}, t0)
        summary[name] = {k: {"join_items_side_by_side": tab[k]["side_by_side"], "join_items_paired_against_all": tab[k]["paired_against_all"],
                             "dev_1200_means": {g: full[k]["accuracy"][g]["lora"]["mean"] for g in full[k]["accuracy"]},
                             "left_out": {"join_items": tab["left_out"] if k != "all_items" else 0, "dev_items": full["left_out"] if k != "all_items" else 0}}
                         for k in ("all_items", "stem_overlap_items_left_out")}
        summary[name].update(precision="fp32", conditions=TRAINING_NOTE)
        M.load_state(o, w0)
    out.m["status"] = "ok"
    out.save("summary", {"headline_rule": HEADLINE_RULE, "headline": "lr" + a.headline,
                         "beside": ["lr" + r for r in a.rates.split(",") if r != a.headline], "conditions": TRAINING_NOTE,
                         "stem_rule": STEM_RULE, "stem_overlaps": units["record"]["stem_overlaps"],
                         "runs": summary, "gates": gates}, time.time())


if __name__ == "__main__":
    if "--core" not in sys.argv or sys.argv[sys.argv.index("--core") + 1] == "real":
        from infra.pg import bytegraft_venv
        bytegraft_venv.ensure()
    main()
