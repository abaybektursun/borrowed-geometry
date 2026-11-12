"""BYTEGRAFT `olora_1` dry run (`bytegraft_olora.py`): the LoRA on a fake token model, its known answers and registered failing inputs.
No weights, no GPU, no network.

    PYTHONPATH=. <python> -m infra.aws_pg.jobs.bytegraft_dryrun_olora --out <dir>

The fake O is heads_1's (`bytegraft_dryrun_heads.HeadsToken`, imported, not edited): byte tokens, S's 16-layer body with 112 2-D body
weights, and a head that writes 'Q' only when the KEY coordinate is raised; no head of O writes KEY, so O never writes 'Q', and a rank-1
term on one o_proj (P0's entry of the fakes) makes it write 'Q' at every row. The planted task: D_c rows `Question: Spell out the word
" w<k> ".\\nAnswer: "Q`, and held-out dev items `Spell out the word " word<j><k>s ". Answer: "` with gold 'Q'; training must take O from 0 to 1 on
the dev items. Both use CUTE's spell template, so the unit parser reads them (d5a). The mirrored run's fit log is written by phase 1's own data path (`phase1_log`: bytegraft_fit's rows, orders, batches and
byte stop). The fake needs a peak rate of 0.3 (its schedule is phase 1's, 2,000 steps with 10% warmup, so 20 steps reach 3% of the peak).
Prints BYTEGRAFT_DRYRUN_OLORA_OK.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import pathlib
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd
import torch
from infra.aws_pg.jobs import bytegraft_dryfolder as DRY

from infra.aws_pg.jobs import bytegraft_dryrun_heads as HD
from infra.aws_pg.jobs import bytegraft_join as BJ
from infra.aws_pg.jobs import bytegraft_olora as OL
from infra.aws_pg.jobs.bytegraft_dryrun_core import COUNT, SKILL_BYTE, check, item, raises
from infra.pg import bytegraft_fit as B
from infra.pg import bytegraft_items as I
from infra.pg import bytegraft_models as M
from infra.pg import bytegraft_score as Z

MODULE = "infra.aws_pg.jobs.bytegraft_dryrun_olora"
TASKS = ("contains_word", "del_word", "sub_word", "spell", "contains_char", "swap_char")
RATE = "0.3"
FITS = [{"max_tokens": 15000, "seed": 0, "lr": 1e-4}, {"max_tokens": 6000, "seed": 0, "lr": 1e-4}, {"max_tokens": 6000, "seed": 1, "lr": 1e-4}]


def olora_core():
    return HD.make_core("two")


def fake_o():
    o = olora_core().models.load("token_1b", device="cpu")
    for p in o.parameters():
        p.requires_grad_(False)
    return o


# ------------------------------------------------------------------------------------------------ fake files
def d_c_rows() -> list:
    return [{"id": f"fit_{k:03d}", "text": f'Question: Spell out the word " w{k:03d} ".\nAnswer: "{SKILL_BYTE}'} for k in range(200)]


LINE_BREAKS = "a line\u2028a next line\u0085and a page\x0cend."      # str.splitlines() splits at each of the three


def d_o_rows() -> list:
    """Ordinary rows; o00 holds U+2028, U+0085 and a form feed, written as the bank writes text (ensure_ascii=False), so U+2028 and
    U+0085 stay raw in the file (the registered input for the reader)."""
    return [{"id": f"o{k:02d}", "text": (LINE_BREAKS if k == 0 else "") + "Some ordinary text about a day. " * (1 + k % 4)} for k in range(40)]


def dev_items() -> list:
    """Six items per task, six tasks (three of them word tasks), gold 'Q'; the first four of each task are join_1's items."""
    return [item(f'Spell out the word " word{j}{k}s ". Answer: "', SKILL_BYTE, t, f"word{j}{k}s", 10 * j + k) for j, t in enumerate(TASKS) for k in range(6)]


def phase1_log(d_c: list, d_o: list, fits: list) -> list:
    """Phase 1's data path for each fit (bytegraft_lib._train_factors, :721-723, :740-741, :756-758, :765-766) with its own functions: the
    D_c and D_o orders from one generator seeded by the fit's seed, 32 and 8 rows per step, the step's ids D_c first, stopped at the first
    step whose padded bytes reach max_tokens × 6. One list of ids per fit, as fit_log.jsonl holds them."""
    rows_c = [B.cute_style_row(r["id"], r["text"]) for r in d_c]
    rows_o = [B.ordinary_row(r["id"], r["text"]) for r in d_o]
    bc, bo, out = B.DEFAULTS["batch_c"], B.DEFAULTS["batch_o"], []
    for f in fits:
        gen = torch.Generator().manual_seed(f["seed"])
        order_c, order_o = torch.randperm(len(rows_c), generator=gen), torch.randperm(len(rows_o), generator=gen)
        ids, total = [], 0
        for step in range(B.DEFAULTS["steps"]):
            rc, ro = B.next_rows(rows_c, order_c, step * bc, bc), B.next_rows(rows_o, order_o, step * bo, bo)
            ids += [r["id"] for r in rc + ro]
            total += B.step_bytes(rc, ro, {"w_anchor": B.DEFAULTS["w_anchor"]})
            if total >= f["max_tokens"] * B.BYTES_PER_TOKEN:
                break
        out.append(ids)
    return out


def write_jsonl(path: pathlib.Path, rows: list) -> None:
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def write_bank(bank: pathlib.Path, d_c: list, d_o: list) -> None:
    for name, rows in (("d_c.jsonl", d_c), ("d_o.jsonl", d_o)):
        write_jsonl(bank / name, rows)
    names = ("d_c.jsonl", "d_o.jsonl", "dev.jsonl", "published.jsonl")
    (bank / "manifest.json").write_text(json.dumps({n: hashlib.sha256((bank / n).read_bytes()).hexdigest() for n in names}))


def write_mirrored(folder: pathlib.Path, d_c: list, d_o: list, n: int) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    fits = ",".join(f"{f['max_tokens']}:{f['seed']}:{f['lr']:g}" for f in FITS)
    (folder / "args.json").write_text(json.dumps({"args": {"script_set": ["SIZE=7000", f"FITS={fits}", "ARM=lora", "SEED=0"]}}))
    write_jsonl(folder / "fit_log.jsonl", [{"data_ids": ids} for ids in phase1_log(d_c, d_o, FITS)])
    (folder / "result.json").write_text(json.dumps({"N": n}))


def prepare(root: pathlib.Path) -> dict:
    """The bank (D_c, D_o, dev, published, manifest), the mirrored run's out/ (args.json, fit_log.jsonl, result.json), join_1's decodes
    (O alone and O plain as the fake O decodes; the all-heads join right on every other item; O + P0 right on every third) and O's stored
    rows on the published items."""
    root.mkdir(parents=True)
    o, bank = fake_o(), root / "bank"
    bank.mkdir()
    dev, pub = dev_items(), HD.published_items()
    I.write_set(bank / "dev.jsonl", dev)
    I.write_set(bank / "published.jsonl", pub)
    write_bank(bank, d_c_rows(), d_o_rows())
    n = sum(m + k for m, k in OL.body_shapes(M.state_of(o)).values())
    write_mirrored(root / "mirrored", d_c_rows(), d_o_rows(), n)
    pd.DataFrame([Z.token_decode(o, o.tok, x) for x in pub]).to_parquet(root / "stored_o.parquet")
    recs, join = [], [x for x in dev if int(x["id"].rsplit(":", 1)[1]) % 10 < 4]
    for k, x in enumerate(join):
        r = Z.token_decode(o, o.tok, x)
        text = bytes(r["generated"]).decode("latin-1")
        recs += [{"id": x["id"], "task": x["task"], "condition": c, "generated": text, "correct": bool(r["correct"])} for c in ("O_plain", "O")]
        recs += [{"id": x["id"], "task": x["task"], "condition": "all", "correct": k % 2 == 0},
                 {"id": x["id"], "task": x["task"], "condition": "O+P0", "correct": k % 3 == 0}]
    write_jsonl(root / "decodes.jsonl", recs)
    return {"root": root, "bank": bank, "mirrored": root / "mirrored", "join": root / "decodes.jsonl", "stored-o": root / "stored_o.parquet",
            "n": n, "join_ids": [x["id"] for x in join]}


def run_job(files: dict, name: str, rates: str = RATE, **over) -> tuple:
    out = files["root"] / f"job_{name}"
    paths = {k: files[k] for k in ("bank", "mirrored", "join", "stored-o")}
    paths.update(over)
    repo = pathlib.Path(__file__).resolve().parents[3]
    cmd = [sys.executable, "-m", "infra.aws_pg.jobs.bytegraft_olora", "--core", f"{MODULE}:olora_core", "--out", str(out / "out"),
           "--work", str(out / "work"), "--rates", rates, "--headline", rates.split(",")[0]] + [x for k, v in paths.items() for x in (f"--{k}", str(v))]
    res = subprocess.run(cmd, cwd=repo, env={**os.environ, "PYTHONPATH": str(repo)}, capture_output=True, text=True)
    return res, json.loads((out / "out" / "metrics.json").read_text()), out / "out"


def failed(m: dict) -> list:
    return sorted({k for st in m["steps"].values() if isinstance(st, dict) for k, v in st.get("gates", {}).items() if not v})


# ------------------------------------------------------------------------------------------------ registered failing inputs
class WrongMap(OL.Lora):
    """Each term hooked onto the next tensor of the same shape in sorted order: training would move other layers than the merge writes
    (known answer 6's registered failing input)."""

    def attach(self):
        groups = collections.defaultdict(list)
        for k in self.names:
            groups[(self.U[k].shape[0], self.V[k].shape[0])].append(k)
        for k in self.names:
            g = groups[(self.U[k].shape[0], self.V[k].shape[0])]
            mod = self.model.get_submodule(g[(g.index(k) + 1) % len(g)][:-len(".weight")])
            self.handles.append(mod.register_forward_hook(lambda m, inp, out, k=k: out + (inp[0] @ self.V[k]) @ self.U[k].T * self.c))


def random_u(lora: OL.Lora, seed: int) -> None:
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for k in lora.names:
            lora.U[k].copy_(torch.randn(lora.U[k].shape, generator=g) * 0.05)


# ------------------------------------------------------------------------------------------------ tests
def test_units(tmp: pathlib.Path):
    """The cut, the questions, the start against phase 1's `lora_start`, the hook against the merged weights, the two after-training gates
    with their registered failing inputs, the fit plan's gates with theirs, the tables."""
    text = 'Question: Substitute " is " with " copy " in " Ben is in the sandbox. ".\nAnswer: " Ben copy in the sandbox. ".'
    row = B.cute_style_row("x", text)
    prompt, answer = OL.split_row(text)
    check("split_row: the answer is the bytes bytegraft_fit.cute_style_row trains on, and the prompt ends with the opening quote",
          bytes(b - Z.OFFSET for b in row["ids"][row["answer"][0]:row["answer"][1]]) == answer.encode() and prompt + answer == text
          and prompt.endswith('Answer: "'), (prompt, answer))
    check("questions: a D_c question and a dev question of the same item read the same",
          OL.fit_question(text) == OL.dev_question('Substitute " a " with " b " in " c ". Answer: " c "\nSubstitute " is " with " copy " in " Ben is in the sandbox. ". Answer: "'))

    check("unit_of: the word or sentence after the template's quoted operands, a sentence holding quotes kept whole, spell_inverse's letters "
          "joined; an unknown template raises", OL.unit_of('Delete every instance of " to " in " He said "go" to me. ".') == 'He said "go" to me.'
          and OL.unit_of('Add an " q " after every " b " in " bhagavat ".') == "bhagavat" and OL.unit_of('Write the word " b h a g ".') == "bhag"
          and OL.unit_of('Is there a " a " in " cat "?') == "cat")
    raises("unit_of: a question in no CUTE template raises", AssertionError, lambda: OL.unit_of("Say the letter for case a."))
    bad_dev = {x["id"]: x for x in dev_items()}
    bad_dev["t:contains_word:0"] = {**bad_dev["t:contains_word:0"], "word_or_sentence": "other"}
    u = OL.unit_overlap({r["id"]: r["text"] for r in d_c_rows()}, bad_dev, [])
    check("d5a: a dev item whose word_or_sentence is not its question's fails the parser gate (registered failing input)",
          not u["gates"]["d5a the unit parser gives every dev item's word or sentence"] and u["record"]["parser_differ"] == ["t:contains_word:0"])

    raw = (json.dumps({"id": "o00", "text": LINE_BREAKS}, ensure_ascii=False) + "\n" + json.dumps({"id": "o01", "text": "x"}) + "\n").encode()
    check("jsonl: a row whose string holds U+2028, U+0085 and a form feed reads as one row with its text whole, where str.splitlines() "
          "breaks it (registered input)", [r["text"] for r in OL.jsonl(raw)] == [LINE_BREAKS, "x"] and len(raw.decode().splitlines()) > 2
          and "\u2028" in raw.decode() and "\u0085" in raw.decode())

    o = fake_o()
    w0 = M.state_of(o)
    shapes = OL.body_shapes(w0)
    lib = HD.boot(tmp, "two_core", dev_items())
    p1 = lib.lora_start({k: 1 for k in shapes}, 0)
    lora = OL.Lora(o, shapes, 0, OL.ALPHA)
    check("start: 112 body tensors; U = 0 and V equal bytegraft_lib.lora_start's draw for the same seed on S's body, tensor by tensor; the "
          "count equals its patch size", len(shapes) == 112 and lora.count() == p1.size() == sum(m + n for m, n in shapes.values())
          and all(np.array_equal(p1.arrays[op["V"]], lora.V[op["tensor"]].detach().numpy()) and not p1.arrays[op["U"]].any()
                  and not lora.U[op["tensor"]].detach().any() for op in p1.ops))

    x = OL.token_rows(o.tok, {r["id"]: r["text"] for r in d_c_rows()[:8]}, [f"fit_{k:03d}" for k in range(8)])
    rows = list(x.values())
    o64, l64 = fake_o().double(), OL.Lora(fake_o(), shapes, 0, OL.ALPHA)
    l64.model = o64
    random_u(l64, 1)
    l64.U, l64.V = ({k: torch.nn.Parameter(d[k].detach().double()) for k in shapes} for d in (l64.U, l64.V))
    with torch.no_grad():
        base = OL.answer_logits(o, rows)[0]
        lora.attach()
        zero = OL.answer_logits(o, rows)[0]
        lora.detach()
        l64.attach()
        hooked = OL.answer_logits(o64, rows)[0]
        l64.detach()
        base64 = OL.answer_logits(o64, rows)[0]
        for k in shapes:
            o64.get_parameter(k).add_(l64.c * l64.U[k] @ l64.V[k].T)
        merged = OL.answer_logits(o64, rows)[0]
    gap = float((hooked - merged).abs().max())
    check("hook: with U = 0 the hooked logits equal O's exactly (fp32); in float64 with U drawn they equal the model holding W0 + (α/r) U Vᵀ "
          "within 1e-9, a change of more than 1e-2", torch.equal(base, zero) and gap < 1e-9 and float((hooked - base64).abs().max()) > 1e-2, gap)
    random_u(lora, 1)
    patch = lora.patch(M)
    M.load_state(o, M.apply(w0, patch))
    check("patch: the stored factors are phase 1's, (α/r) U and V, one lowrank op per tensor in sorted order",
          np.array_equal(patch.arrays["u0"], lora.U[lora.names[0]].detach().numpy() * 32) and [op["tensor"] for op in patch.ops] == sorted(shapes)
          and np.array_equal(patch.arrays["v5"], lora.V[sorted(shapes)[5]].detach().numpy()))
    mg = OL.merge_gate(o, w0, lora)
    bad = M.Patch(patch.ops, {k: (v / 32 if k.startswith("u") else v) for k, v in patch.arrays.items()})
    M.load_state(o, M.apply(w0, bad))
    mb = OL.merge_gate(o, w0, lora)
    check("known answer 5: the merge passes (relative error under 1e-6, the merge without α/r would read above it); the patch applied as "
          "U Vᵀ without α/r fails (registered failing input)", mg["pass"] and not mb["pass"]
          and abs(mb["relative_error"] - mb["without_alpha_error"]) < 1e-6 * mb["without_alpha_error"], (mg, mb))
    M.load_state(o, w0)
    wrong = WrongMap(o, shapes, 0, OL.ALPHA)
    random_u(wrong, 1)
    with torch.no_grad():
        wrong.attach()
        hooked_w = OL.answer_logits(o, rows)[0]
        wrong.detach()
        M.load_state(o, M.apply(w0, wrong.patch(M)))
        merged_w = OL.answer_logits(o, rows)[0]
    fg = OL.forward_gate(hooked_w, merged_w, base)
    check("known answer 6: terms hooked onto other tensors of the same shape fail the gate, the gap a large share of the change "
          "(registered failing input)", not fg["pass"] and fg["merged_vs_hooked"] > 0.01 * fg["trained_vs_O"], fg)

    d_c = {r["id"]: r["text"] for r in d_c_rows()}
    d_o = {r["id"]: r["text"] for r in d_o_rows()}
    log = phase1_log(d_c_rows(), d_o_rows(), FITS)
    plan = OL.fit_steps(FITS, log, d_c, d_o)
    capped = OL.fit_steps([{**FITS[0], "max_tokens": FITS[0]["max_tokens"] * 2}] + FITS[1:], log, d_c, d_o)
    swapped = [log[0][:5] + [log[0][-1]] + log[0][6:]] + log[1:]
    check("fit plan: phase 1's own data path gives a log whose steps stop at each cap (d1, d2 pass), the first fit 20 steps or more; a cap "
          "doubled fails d2, and a D_o id among a step's D_c ids fails d1 (registered failing inputs)",
          all(plan["gates"].values()) and [b["steps"] for b in plan["budget"]] == [len(x) // 40 for x in log]
          and len(plan["steps"][0]) >= OL.LOSS_CHECK_STEP
          and not all(capped["gates"].values()) and not all(OL.fit_steps(FITS, swapped, d_c, d_o)["gates"].values()),
          ([b["steps"] for b in plan["budget"]], capped["gates"]))
    c = OL.counts(plan["steps"], OL.token_rows(o.tok, d_c, sorted(d_c)), d_c, d_o)
    check("counts: D_c rows are 32 per step, the D_o rows are counted as logged and not read; tokens and bytes per fit and in all",
          c["total"]["d_c_rows"] == 32 * c["total"]["steps"] and c["total"]["d_o_rows_logged_not_read"] == 8 * c["total"]["steps"]
          and c["total"]["token_model"]["answer_tokens"] == c["total"]["d_c_rows"] and c["unique_d_c_rows"] == 200, c["total"])

    items = [{"task": "del_word"}] * 4 + [{"task": "spell"}] * 4
    corr = {"O": [0] * 8, "all": [1, 1, 0, 0, 1, 0, 0, 0], "O+P0": [1] * 8, "lora": [1, 0, 1, 0, 1, 1, 0, 0]}
    tab = OL.tables(items, corr, "all")
    ref = BJ.tables(items, {**corr, "top32": corr["all"], "top64": corr["all"], "S": corr["O"]})
    check("tables: the join conditions' means and intervals equal join_1's own table on the same rows; the LoRA beside the all-heads join with "
          "the paired difference; fixed 2, broken 1", tab["accuracy"]["all"]["all"] == ref["accuracy"]["all"]["all"]
          and tab["side_by_side"]["all"]["lora_on_O"]["mean"] == 0.5 and abs(tab["side_by_side"]["all"]["lora_minus_all"]["mean"] - 0.125) < 1e-12
          and tab["paired_against_all"] == {"fixed": 2, "broken": 1} and set(tab["accuracy"]) == {"word", "all"}, tab["paired_against_all"])


def test_job(tmp: pathlib.Path):
    """The job end to end on the planted task, then one run per registered failing input."""
    files = prepare(tmp / "files")
    res, m, out = run_job(files, "main")
    st = m["steps"]
    check("job: exits 0 with its marker; every gate passes", res.returncode == 0 and "BYTEGRAFT_OLORA_OK" in res.stdout and not failed(m)
          and m["status"] == "ok", res.stderr[-3000:])
    r = st[f"lr{RATE}.results"]
    ji, dv = r["join_items"]["all_items"], r["dev_1200"]["all_items"]
    acc, full = ji["accuracy"]["all"], dv["accuracy"]
    check("job: planted task: O alone 0 on join_1's items, the LoRA trained on O 1.0 there and on every held-out dev item; the LoRA beside the "
          "all-heads join with the paired difference; fixed are the items the join got wrong", acc["O"]["mean"]["mean"] == 0.0
          and acc["lora"]["mean"]["mean"] == 1.0 and full["all"]["lora"]["mean"]["mean"] == 1.0 and full["word"]["lora"]["mean"]["mean"] == 1.0
          and ji["side_by_side"]["all"]["all"]["mean"] == 0.5 and ji["paired_against_all"] == {"fixed": 12, "broken": 0}
          and len(r["samples"]) == 1 and r["samples"][0]["correct"], (acc["lora"]["mean"], ji["paired_against_all"]))
    check("job: the frozen headline rule and the training conditions are printed in the summary and beside every table; d5 compared "
          "every fit row and every dev unit and found none", st["summary"]["headline_rule"] == OL.HEADLINE_RULE and st["summary"]["headline"] == f"lr{RATE}"
          and r["headline"] and r["headline_rule"] == OL.HEADLINE_RULE and ji["conditions"] == OL.TRAINING_NOTE
          and all(v["conditions"] == OL.TRAINING_NOTE for v in ji["side_by_side"].values()) and dv["conditions"] == OL.TRAINING_NOTE
          and st["items"]["units"]["compared"]["fit_rows"] == 200 and st["items"]["units"]["overlap_rows"] == 0
          and r["stem_rule"] == st["summary"]["stem_rule"] == OL.STEM_RULE and r["join_items"]["left_out"] == r["dev_1200"]["left_out"] == 0
          and r["join_items"]["stem_overlap_items_left_out"]["accuracy"] == ji["accuracy"])
    plan, n_steps = st["plan"]["counts"]["total"], sum(b["steps"] for b in st["data"]["budget"])
    after = st[f"lr{RATE}.after_training"]
    check("job: the trained numbers count the mirrored N; 32 D_c rows per logged step; the loss fell by step 20 with seconds per step "
          "recorded; the merge and forward gates read with room", st["known_answers"]["trained_numbers"] == files["n"] == after["N"]
          and plan["d_c_rows"] == 32 * n_steps and st[f"lr{RATE}.loss_check"]["after_20_steps"] < st[f"lr{RATE}.loss_check"]["start"]
          and st[f"lr{RATE}.loss_check"]["seconds_per_step"] > 0 and after["merge"]["relative_error"] < 1e-6 < after["merge"]["without_alpha_error"]
          and after["forward"]["pass"] and after["forward"]["merged_vs_hooked"] < 1e-3 * after["forward"]["trained_vs_O"], (after, plan))
    folder = out / f"lr{RATE}"
    rows = I.jsonl_lines((folder / "train.jsonl").read_text())
    decs = OL.jsonl((folder / "decodes.jsonl").read_bytes())
    saved = M.Patch.read(folder / "factors")
    o = fake_o()
    M.load_state(o, M.apply(M.state_of(o), saved))
    check("job: every step's row and the factors saved in the loop; the saved factors, applied to a fresh O as phase 1's patches apply, "
          "decode 'Q'; one decode row per dev item", len(rows) == n_steps and saved.size() == files["n"] and len(saved.ops) == 112
          and Z.token_decode(o, o.tok, dev_items()[0])["correct"] and len(decs) == len(dev_items()) and all(d["correct"] for d in decs))

    leak = d_c_rows() + [{"id": dev_items()[0]["id"], "text": 'Question: Spell out the word " nobody ".\nAnswer: "Q'},
                         {"id": "fit_leak", "text": f'Question: {OL.dev_question(dev_items()[1]["context"])}\nAnswer: "Q'}]
    bank = tmp / "bank_leak"
    shutil.copytree(files["bank"], bank)
    write_bank(bank, leak, d_o_rows())
    write_mirrored(tmp / "mirrored_leak", leak, d_o_rows(), files["n"])
    res, m, _ = run_job(files, "leak", bank=bank, mirrored=tmp / "mirrored_leak")
    it = m["steps"]["items"]
    check("job: a fit set holding a dev item's id and another row asking a dev item's question stops at d3 (and d5, the same word) before "
          "O loads (registered failing input)", res.returncode != 0 and failed(m) == ["d3 no fit row is an evaluation item, by id or by question",
                                                                                    "d5 no fit row's word or sentence is a dev item's exactly"]
          and it["same_id"] == [dev_items()[0]["id"]] and it["same_question"] == [["fit_leak", dev_items()[1]["id"]]]
          and "known_answers" not in m["steps"], res.stderr[-2000:])

    units = d_c_rows() + [{"id": "fit_same", "text": 'Question: Is there a " q " in " word01s "?\nAnswer: "Q'},
                          {"id": "fit_stem", "text": 'Question: Is there a " q " in " word02 "?\nAnswer: "Q'}]
    bank = tmp / "bank_units"
    shutil.copytree(files["bank"], bank)
    write_bank(bank, units, d_o_rows())
    write_mirrored(tmp / "mirrored_units", units, d_o_rows(), files["n"])
    res, m, out_u = run_job(files, "units", bank=bank, mirrored=tmp / "mirrored_units")
    rec = m["steps"]["items"]["units"]
    saved = OL.jsonl((out_u / "unit_overlaps.jsonl").read_bytes())
    check("job: a fit row about a dev item's word under another question stops at d5 alone before O loads (an exact overlap), with it and "
          "a stem overlap saved with their rule and the counts compared recorded (registered failing input)",
          res.returncode != 0 and failed(m) == ["d5 no fit row's word or sentence is a dev item's exactly"]
          and [(h["fit_id"], h["rule"], h["dev_units"]) for h in saved] == [("fit_same", "exact", ["word01s"]), ("fit_stem", "stem", ["word02s"])]
          and rec["compared"]["fit_rows"] == 202 and rec["compared"]["dev_units"] == 36 and rec["compared"]["join_units"] == 24
          and rec["by_rule"] == {"exact": 1, "stem": 1} and "known_answers" not in m["steps"], (res.stderr[-2000:], rec))

    stems = d_c_rows() + [{"id": "fit_stem", "text": 'Question: Is there a " q " in " word02 "?\nAnswer: "Q'}]
    bank = tmp / "bank_stem"
    shutil.copytree(files["bank"], bank)
    write_bank(bank, stems, d_o_rows())
    write_mirrored(tmp / "mirrored_stem", stems, d_o_rows(), files["n"])
    res, m, _ = run_job(files, "stem", bank=bank, mirrored=tmp / "mirrored_stem")
    r = m["steps"].get(f"lr{RATE}.results", {})
    both = r.get("join_items", {})
    check("job: a fit row whose word shares only a stem with a dev word does not stop the job: it is listed with both words, and every "
          "number is read twice, the second time without the one dev item on that word (a join_1 item) (STEM_RULE)",
          res.returncode == 0 and not failed(m) and r["stem_overlaps"] == [{"fit_id": "fit_stem", "fit_word": "word02", "stem": "word02",
                                                                            "dev_words": ["word02s"], "join_item": True}]
          and m["steps"]["summary"]["stem_overlaps"] == r["stem_overlaps"] and both["left_out"] == 1 and r["dev_1200"]["left_out"] == 1
          and both["stem_overlap_items_left_out"]["accuracy"]["all"]["lora"]["contains_word"]["n"] == 3
          and both["all_items"]["accuracy"]["all"]["lora"]["contains_word"]["n"] == 4
          and m["steps"]["summary"]["runs"][f"lr{RATE}"]["stem_overlap_items_left_out"]["left_out"] == {"join_items": 1, "dev_items": 1},
          (res.stderr[-2000:], r.get("stem_overlaps")))

    recs = OL.jsonl(files["join"].read_bytes())
    short = tmp / "decodes_short.jsonl"
    write_jsonl(short, [x for x in recs if not (x["id"] == files["join_ids"][3] and x["condition"] == "all")])
    res, m, _ = run_job(files, "short", join=short)
    check("job: an evaluation item missing its all-heads record in join_1's decodes stops at d4 before O loads (registered failing input)",
          res.returncode != 0 and failed(m) == ["d4 every join_1 item is a dev item with its O-alone, all-heads and O + P0 records"]
          and m["steps"]["items"]["join_items_short"] == [files["join_ids"][3]] and "known_answers" not in m["steps"], res.stderr[-2000:])

    o_bad = pd.read_parquet(files["stored-o"])
    o_bad.loc[0, "generated"] = b"zz"
    o_bad.to_parquet(tmp / "stored_bad.parquet")
    res, m, _ = run_job(files, "stored", **{"stored-o": tmp / "stored_bad.parquet"})
    check("job: a stored published O row that differs fails known answer 1 alone and stops before training (registered failing input)",
          res.returncode != 0 and failed(m) == ["1 with U = 0 the hooked model reproduces O's stored rows on 20 published items"]
          and not any(k.startswith("lr") for k in m["steps"]), res.stderr[-2000:])

    texts = tmp / "decodes_text.jsonl"
    write_jsonl(texts, [{**x, "generated": "Q"} if x["id"] == files["join_ids"][0] and x["condition"] == "O_plain" else x for x in recs])
    res, m, _ = run_job(files, "texts", join=texts)
    check("job: a join_1 O-alone text that differs fails known answer 2 alone and stops before training (registered failing input)",
          res.returncode != 0 and failed(m) == ["2 O alone reproduces join_1's stored O-alone texts on 20 of its items"]
          and m["steps"]["known_answers"]["o_alone_differ"] == [files["join_ids"][0]], res.stderr[-2000:])

    shutil.copytree(files["mirrored"], tmp / "mirrored_n")
    (tmp / "mirrored_n" / "result.json").write_text(json.dumps({"N": files["n"] + 1}))
    res, m, _ = run_job(files, "count", mirrored=tmp / "mirrored_n")
    check("job: a mirrored N one more than the trained numbers fails known answer 3 alone and stops (registered failing input)",
          res.returncode != 0 and failed(m) == ["3 the trained numbers count the mirrored run's N"], res.stderr[-2000:])

    res, m, _ = run_job(files, "rate0", rates="0")
    lc = m["steps"].get("lr0.loss_check", {})
    check("job: at rate 0 the loss after 20 steps equals its start, fails known answer 4 and stops before any result (registered failing input)",
          res.returncode != 0 and failed(m) == ["4 (lr0) after 20 steps the loss on the first fit batch is below its start"]
          and lc["after_20_steps"] == lc["start"] and "lr0.results" not in m["steps"], res.stderr[-2000:])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", help="the folder under which the run's one temporary folder is made (default: the system's)")
    a = ap.parse_args()
    tmp = DRY.start("bytegraft_dryrun_olora", a.out)
    torch.set_num_threads(4)
    for fn in (test_units, test_job):
        before = COUNT["checks"]
        (tmp / fn.__name__).mkdir()
        fn(tmp / fn.__name__)
        print(f"{fn.__name__}: {COUNT['checks'] - before}", flush=True)
    print(f"checks: {COUNT['checks']}")
    DRY.done(tmp)
    print("BYTEGRAFT_DRYRUN_OLORA_OK")


if __name__ == "__main__":
    main()
