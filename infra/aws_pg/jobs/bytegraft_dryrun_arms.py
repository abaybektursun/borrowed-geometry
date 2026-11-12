"""BYTEGRAFT arms dry run, test ladder T0 and T1 (studies/bytegraft/ENGINEERING.md). No weights, no GPU, no network, tiny tensors only.

    PYTHONPATH=. <python> -m infra.aws_pg.jobs.bytegraft_dryrun_arms [--work <dir>]

Every arm and job runs end to end as a real process on `ArmsBolmo`, a fake with the module names of Bolmo, through the real core
modules, and must write valid results-table entries, patches that pass `validate`, samples and metrics. Every outcome row of §8's gap and forced
parse tables, §3.7's S50 rules, and §10's failing inputs has a test on synthetic reads. Prints BYTEGRAFT_DRYRUN_ARMS_OK.

`ArmsBolmo` scores from a table: an item is right when one weight, picked by a hash of its prompt, is above 0. Character tasks read gate-projection
rows of the first 4 neurons of each layer, and word tasks read mLSTM weights of the decoder. So a patch moves the score by a known amount,
the swap map has a part to find, and top ‖Δ(n)‖ has neurons to find. What Bolmo does is J0b's to settle.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib
import json
import math
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
from infra.aws_pg.jobs import bytegraft_dryfolder as DRY
from collections import Counter
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from infra.aws_pg.jobs import bytegraft_bank as J
from infra.aws_pg.jobs import bytegraft_dryrun_core as DC
from infra.aws_pg.jobs import bytegraft_round2 as R2
from infra.pg import bytegraft_arms as A
from infra.pg import bytegraft_board as W
from infra.pg import bytegraft_fit as B
from infra.pg import bytegraft_fold as O
from infra.pg import bytegraft_items as I
from infra.pg import bytegraft_models as M
from infra.pg import bytegraft_routes as R
from infra.pg import bytegraft_score as Z

CORE = "infra.aws_pg.jobs.bytegraft_dryrun_arms:fake_core"
RUNGS = "316,1000,3160,10000"
FIT = json.dumps({"steps": 2, "batch_c": 2, "batch_o": 2, "max_tokens": 400})
TABLE_NEURONS = 4
SHARE_S, SHARE_F = 0.25, 0.65
H_SIZE, I_SIZE = DC.H_SIZE, DC.I_SIZE
COUNT = {"checks": 0}
_ITEMS: dict = {}
EDITOR_TOOL_USE = {"counts": {"acts": 2, "top_contexts": 3}, "support_neurons": 4, "read_share": {"top_contexts": 0.5, "copy_effect": 0.0, "patch": 0.0, "ablate_effect": 0.0,
                                                                                     "any": 0.5, "acts": 0.25}}
EDITOR_REASONS = [{"layer": 3, "neuron": 1, "slices": {"gate_row": "F"}, "sha256": {"gate_row": "0" * 64}, "reason": "dry run", "time": "2026-11-08T00:00:00Z"}]
EDITOR_UNEXPLAINED = {"count": 3, "neurons": [[0, 2], [1, 1], [2, 0]]}
# SPEC §9.2's list of the editor's data folder, each item with the path under the results-table root that holds it
SPEC_9_2 = {"BOARD_editor.md": "BOARD_editor.md", "lessons.jsonl": "lessons.jsonl", "archive patches, tensors.parquet, neurons.npz": "archive",
            "swap map": "swap_map.json", "layer map": "layer_map.json", "the neuron map (neurons_topk/)": "neurons_topk",
            "the copy-effect map (adoption A2)": "neurons_topk", "the ranking by ‖Δ(n)‖ labelled as a comparison": "neurons_topk",
            "the check of attribution the editor job reads (§3.8)": "attribution.json", "the outputs of stage A's opening reads": "rounds/R*/stage_a_*.json",
            "stage_a.json, the reader run's first input (§8)": "rounds/R*/stage_a.json", "the slice reads": "rounds/R*/slice_keep.json",
            "DIAGNOSIS.md of earlier rounds": "rounds/R*/DIAGNOSIS.md", "SVDs of Δ": "svd", "deep/": "deep",
            "the first-divergence table (C52)": "rounds/R*/first_errors.jsonl"}


def check(name: str, ok, detail=""):
    assert ok, f"FAILED {name} {detail}"
    COUNT["checks"] += 1


def raises(name: str, exc, fn):
    try:
        fn()
    except exc:
        check(name, True)
        return
    raise AssertionError(f"FAILED {name}: nothing raised")


# ------------------------------------------------------------------------------------------------ the fake
class ArmsBody(DC.BodyLayer):
    """Bolmo's post-norm layout: a gain on each branch's output, and Bolmo's attention with heads (`DC.HeadAttention`), so the per-head
    tools run here as on the real model."""

    def __init__(self):
        super().__init__()
        self.self_attn = DC.HeadAttention()
        self.post_attention_layernorm, self.post_feedforward_layernorm = DC.Gain(), DC.Gain()

    def forward(self, h):
        a, _ = self.self_attn(hidden_states=h, position_embeddings=DC.rotary(h.shape[1], h.device), attention_mask=None)
        h = h + 0.1 * self.post_attention_layernorm(a)
        return h + 0.1 * self.post_feedforward_layernorm(self.mlp.down_proj(F.silu(self.mlp.gate_proj(h)) * self.mlp.up_proj(h)))


def registry() -> dict:
    """Prompt ids to their item, from every set in the fake bank. A replay process builds it too."""
    if not _ITEMS:
        for path in pathlib.Path(os.environ["BG_FAKE_BANK"]).rglob("*.jsonl"):
            if path.name in ("d_c.jsonl", "d_o.jsonl"):
                continue
            for x in I.load_set(path):
                if x["gold"] is not None:
                    _ITEMS[tuple([1] + DC.ids_of(x["context"]))] = x
    return _ITEMS


class ArmsBolmo(DC.FakeBolmo):
    def __init__(self, seed: int = 1):
        super().__init__(seed)
        self.model.layers = nn.ModuleList(ArmsBody() for _ in range(DC.N_BODY_LAYERS))
        self.eval()
        self.seq, self.seq_for = None, None

    def table_entry(self, prompt: list, task: str) -> float:
        h = int.from_bytes(hashlib.sha256(bytes(p % 256 for p in prompt)).digest()[:8], "little")
        if task in I.TASKS_WORD:
            layer = self.model.local_decoder.layers[h % DC.N_DECODER_LAYERS].xlstm.v.weight
        else:
            layer = self.model.layers[h % DC.N_BODY_LAYERS].mlp.gate_proj.weight[:TABLE_NEURONS]
        return float(layer.reshape(-1)[(h >> 8) % layer.numel()])

    def answer(self, prompt: list) -> list:
        item = registry()[tuple(prompt)]
        gold = item["gold"].encode("utf-8") + Z.closing(item).encode("utf-8")
        if self.table_entry(prompt, item["task"]) <= 0:
            gold = bytes([gold[0] ^ 1]) + gold[1:]
        return [b + Z.OFFSET for b in gold]

    def step_logits(self, prompt: list, folded: list, step: int):
        if step == 0:
            self.seq = self.answer(prompt)
        k = self.seq[step - 1] if 0 < step <= len(self.seq) else Z.OFFSET + ord("x")
        s = torch.full((1, 520), -20.0)
        s[0, k] = 20.0
        return s


def table_shares(model: ArmsBolmo, share: float, gen: torch.Generator) -> None:
    """Sets the table weights: `share` of them above 0. The same draw orders them on S and F, so F's right set holds S's."""
    with torch.no_grad():
        for w in [layer.mlp.gate_proj.weight[:TABLE_NEURONS] for layer in model.model.layers] + [layer.xlstm.v.weight for layer in model.model.local_decoder.layers]:
            order = torch.rand(w.numel(), generator=gen).view(w.shape)
            w.copy_(torch.where(order < share, torch.tensor(0.5), torch.tensor(-0.5)))


def load(key: str, device: str = "cpu", dtype=torch.float32):
    model = ArmsBolmo(1)
    gen = torch.Generator().manual_seed(7)
    if key == "final_1b":
        drift = torch.Generator().manual_seed(8)
        with torch.no_grad():
            for p in model.parameters():
                p.add_(0.001 * torch.randn(p.shape, generator=drift))
    table_shares(model, SHARE_F if key == "final_1b" else SHARE_S, gen)
    return model.to(device=device, dtype=dtype).eval()


class FakeInstance:
    def __init__(self, idx: int, label: int, continuation: str):
        self.idx, self.label, self.doc_id = idx, label, 0
        self.request = SimpleNamespace(continuation=continuation)


class FakeFold:
    """The reader's row logic on fake documents. A document's right choice wins when a head weight, by its hash, is above 0."""

    def __init__(self, model):
        self.model = model

    def published(self) -> list:
        """One row per published item, in order within each task, as OLMES gives them."""
        items = I.load_set(pathlib.Path(os.environ["BG_FAKE_BANK"]) / "published.jsonl")
        head = self.model.lm_head.weight.detach().reshape(-1)
        seen: dict = {}
        rows = []
        for x in items:
            k = seen[x["task"]] = seen.get(x["task"], -1) + 1
            good = float(head[hash_of(x["id"]) % head.numel()]) > 0
            rows.append({"id": f"fold:{x['task']}:{k:06d}", "task": x["task"], "unit": str(k), "subtask": "cute", "scores": [0.0], "chosen": 0, "gold": 0, "correct": good})
        return rows

    def read(self, name: str, doc_ids: list) -> list:
        head = self.model.lm_head.weight.detach().reshape(-1)
        rows = []
        for i in doc_ids:
            h = int.from_bytes(hashlib.sha256(f"{name}:{i}".encode()).digest()[:8], "little")
            good = float(head[h % head.numel()]) > 0
            doc = {"subtask": "fake", "primary": "acc_raw", "group": [FakeInstance(0, 0, " a"), FakeInstance(1, 0, " b")]}
            rows.append(O.doc_row(name, i, doc, [{"sum_logits": 1.0 if good else -1.0}, {"sum_logits": 0.0}]))
        return rows


def fake_core():
    """The real core modules with a fake `load` and the two OLMES reads."""
    models = SimpleNamespace(**{k: v for k, v in vars(M).items() if not k.startswith("__")})
    models.load = load
    return SimpleNamespace(models=models, items=I, score=Z, fit=B, free_gpu_gb=lambda: 40.0, free_gpu=lambda: None,
                           fold_reader=lambda model, revisions: FakeFold(model), answers_from_table=True)


# ------------------------------------------------------------------------------------------------ a tiny item-set folder
def words_for(tag: str, n: int) -> list:
    rng = np.random.default_rng(abs(hash_of(tag)) % 2 ** 32)
    return [("".join(rng.permutation(list(I.ALPHABET))[:6 + i % 4]), i) for i in range(n)]


def hash_of(text: str) -> int:
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "little")


def sentences_for(tag: str, n: int, words: list) -> list:
    return [f"The {words[i % len(words)][0]} met {words[(i + 1) % len(words)][0]} near {tag} place {I.ALPHABET[i % 26]}." for i in range(n)]


def cute_set(tag: str, n: int, seed: str = "dry") -> list:
    mt, md = I.moses()
    words = words_for(tag, n)
    vocab = [f"vocab{c}" for c in I.ALPHABET]
    return I.char_items(tag, words, seed, "fresh") + I.word_items(tag, sentences_for(tag, n, words), seed, "fresh", vocab, mt, md)


def make_bank(root: pathlib.Path, n: int = 4) -> pathlib.Path:
    bank = root / "bank"
    scorer = bank / "scorer"
    scorer.mkdir(parents=True)
    I.write_set(bank / "dev.jsonl", cute_set("dev", n))
    for r in range(1, 6):
        I.write_set(scorer / f"check_r{r}.jsonl", cute_set(f"checkr{r}", n))
    I.write_set(bank / "published.jsonl", cute_set("published", 2))
    I.write_set(scorer / "rand_round.jsonl", cute_set("randr", 1))
    I.write_set(scorer / "execute_round.jsonl", cute_set("execr", 1))
    I.write_set(scorer / "lambada_round.jsonl", [{"id": f"lam:{i}", "task": "lambada", "word_or_sentence": str(i), "context": f"The story of day{i} ended with", "gold": " rain", "word_rank": None,
                                                  "stratum": "lambada"} for i in range(6)])
    probe = cute_set("probe", 1)
    probe += [{"id": f"probe:ordinary:{i:04d}", "task": "ordinary", "word_or_sentence": None, "context": f"An ordinary passage, number {i}, with some text in it to read.", "gold": None,
               "word_rank": None, "stratum": "probe"} for i in range(8)]
    I.write_set(bank / "probe.jsonl", probe)
    I.write_set(bank / "guard_proxy.jsonl", cute_set("proxy", 1))
    docs = cute_set("fit", 3)
    (bank / "d_c.jsonl").write_text("".join(json.dumps({"id": f"dc{i}", "text": x["context"] + x["gold"] + ' "'}) + "\n" for i, x in enumerate(docs)))
    (bank / "d_o.jsonl").write_text("".join(json.dumps({"id": f"do{i}", "text": f"Ordinary text for the anchor, row {i}, a little longer than one line of a task."}) + "\n" for i in range(24)))
    for f in ("train_words.txt", "train_rand_words.txt", "vocab.txt"):
        (bank / f).write_text("alpha\nbravo\n")
    (scorer / "guards.json").write_text(json.dumps({name: {"round": list(range(6)), "sealed": list(range(12))} for name in O.RETAINED}))
    return bank


def job_args(root: pathlib.Path, bank: pathlib.Path, name: str, board=None) -> list:
    out = root / "jobs" / name
    args = ["--out", str(out), "--work", str(root / "work" / name), "--season", "1", "--bank", str(bank), "--core", CORE, "--device", "cpu", "--rungs", RUNGS, "--fit-json", FIT]
    return args + (["--board", str(board)] if board else [])


def run(module: str, args: list, env: dict) -> str:
    done = subprocess.run([sys.executable, "-m", f"infra.aws_pg.jobs.{module}", *args], env=env, capture_output=True, text=True)
    assert done.returncode == 0, f"{module} failed:\n{done.stdout[-3000:]}\n{done.stderr[-6000:]}"
    return done.stdout


def board_ok(root: pathlib.Path, board: pathlib.Path, shapes: dict) -> list:
    """Every entry in a results table has its data contract, and every patch there passes `validate` at its own size."""
    rows = W.entries(board)
    for r in rows:
        folder = board / "archive" / r["id"]
        check(f"{r['id']}: entry files", all((folder / f).is_file() for f in ("entry.json", "env.json", "items_dev.parquet", "items_check.parquet", "tensors.parquet", "layers.parquet", "neurons.npz")))
        for f in ("items_dev.parquet", "items_check.parquet"):
            frame = pd.read_parquet(folder / f)
            check(f"{r['id']}: {f} columns", set(Z.ROW_FIELDS) <= set(frame.columns) and "strict_correct" in frame.columns and frame["in_fit"].notna().all())
        if not r["reference"]:
            patch = M.Patch.read(folder)
            check(f"{r['id']}: patch passes validate at N", M.validate(patch, shapes, patch.size()) == r["N"])
            check(f"{r['id']}: a tool class per op", len(patch.op_tools()) == len(patch.ops) and set(patch.op_tools()) <= W.TOOL_CLASSES)
        check(f"{r['id']}: four lines", all(r.get(f) for f in W.LINE_FIELDS))
        check(f"{r['id']}: C by decode_strict on dev and check beside C by decode, and the stop share with F's beside it (B5)",
              all(k in r for k in ("C_strict_dev", "C_strict_check", "stops_dev", "stops_dev_F")) and "strict_dev" not in r
              and (r["C_strict_dev"] is None or 0 <= r["C_strict_dev"] <= r["C_dev"] + 1e-9))
        check(f"{r['id']}: break rates, super-weight count, local KL and residual change", all(k in r for k in ("break_dev", "break_check", "super_weights"))
              and {"kl_dev_bits", "residual_change"} <= set(r["meters"])
              and set(r["meters"]["residual_change"]) == {"per_layer", "total", "kl_bits", "items", "parse_differs", "items_same_parse", "same_parse_share", "per_item", "deciding_offsets", "deciding_offset_per_item", "margin_per_item", "margin_mean",
                                                          "item_set", "item_ids_sha256"})
    return rows


def r1_args(root: pathlib.Path, bank: pathlib.Path, name: str, board=None) -> list:
    """A round-1 job's arguments: its `decode` reads in two processes on the fake (round 1's default is four), the state file in its work folder."""
    return [*job_args(root, bank, name, board), "--decode-procs", "2", "--state-dir", str(root / "work" / name)]


def round1(root: pathlib.Path, bank: pathlib.Path, env: dict, shapes: dict, twin: pathlib.Path) -> pathlib.Path:
    jobs = root / "jobs"
    say = run("bytegraft_round1", [*r1_args(root, bank, "r1a"), "--stage", "A", "--twin", str(twin)], {**env, "PG_GIT_SHA": "abc1234-dirty"})
    check("stage A ends", "BYTEGRAFT_ROUND1_OK A" in say)
    written = json.loads((jobs / "r1a" / "args.json").read_text())
    check("the job wrote its command beside its output: sys.argv, the parsed arguments, the module, and the packaged tree's commit the launcher exports",
          "--stage" in written["argv"] and written["args"]["stage"] == "A" and written["args"]["twin"] == str(twin)
          and written["module"] == "infra.aws_pg.jobs.bytegraft_round1" and written["PG_GIT_SHA"] == "abc1234-dirty", written)
    no_item_printed(say, bank, "stage A")
    procs = json.loads((jobs / "r1a" / "metrics.json").read_text())["read_procs"]
    check("stage A: decode reads ran in two processes; reads under a hook (the added direction) or by another scorer (the position graft) in the job",
          procs["check"] == procs["dev"] == procs["bases.S"] == 2 and procs["direction.mean"] == procs["position_graft.answer"] == 1, procs)
    check("stage A: no part file or state file is left behind", not list((jobs / "r1a").rglob("*.part*.pkl")) and not list((root / "work" / "r1a").glob("bytegraft_read_*")))
    run("bytegraft_round1", [*r1_args(root, bank, "r1again", jobs / "r1a" / "board"), "--stage", "A", "--twin", str(twin)], env)
    again = json.loads((jobs / "r1again" / "metrics.json").read_text())
    check("a relaunch reads nothing the results table holds, and repeats no fit", again["entries"] == 0 and "dev_fit" not in again["reads"] and "dev_search" not in again["reads"], again["reads"])
    say = run("bytegraft_round1", [*r1_args(root, bank, "r1b", jobs / "r1a" / "board"), "--stage", "B"], env)
    check("stage B ends", "BYTEGRAFT_ROUND1_OK B" in say)
    no_item_printed(say, bank, "stage B")
    board = jobs / "r1b" / "board"
    rows = board_ok(root, board, shapes)
    a = json.loads((board / "rounds" / "R1" / "stage_a.json").read_text())
    given = {"workers": 1, "chosen_by": "--decode-procs", "free_gpu_gb": None, "free_host_ram_gb": None}
    check("C48: stage_a.json, stage_b.json and stage A's metrics record the worker count, here the one worker --decode-procs 2 gives on the fake",
          a["readers"] == given and json.loads((board / "rounds" / "R1" / "stage_b.json").read_text())["readers"] == given
          and json.loads((jobs / "r1a" / "metrics.json").read_text())["readers"] == given, a.get("readers"))
    check("C48: the O reads free O before the reads that follow and say so in the record", "O_freed" in a["o_reads"], a["o_reads"])
    check("a gap outcome row was read", a["gap"]["route"] in R.GAP_TABLE and a["forced"]["route"]["route"] in R.FORCED_TABLE)
    check("the three numbers of the readout", a["readout"]["verdict"] == "OK" and a["readout"]["identity"] == 0)
    check("the paired read sits on `check`", abs(a["pair"]["d"] - a["gap"]["gap_f"]) < 1e-9)
    check("F twice is the same read on a fake", a["drift"]["items_equal"] == 1.0)
    check("the fake's skill sits in body and decoder", a["parts"]["body"] > 0 and a["parts"]["decoder"] > 0 and a["parts"]["encoder"] == 0)
    check("the stage's samples are saved", (jobs / "r1a" / "samples" / "R1.F.jsonl").is_file())
    check("metrics report the reads", json.loads((jobs / "r1a" / "metrics.json").read_text())["reads"]["check"] == sum(1 for r in W.entries(jobs / "r1a" / "board")))
    ids = {r["id"] for r in rows}
    want = {f"R1.swap.{n}" for n in ("empty", *[f"{k}_{p}" for k in ("single", "loo") for p in M.PARTS])}
    check("every swap read or mapped to its state", {f"R1.swap.twin_{p}" for p in M.PARTS} <= ids and "R1.swap.single_body" in ids and len(want & ids) >= 6)
    check("the α line reads as all entries", next(r for r in rows if r["id"] == "R1.alpha.all.0.5")["N"] == sum(int(np.prod(s)) for s in shapes.values()))
    check("selectors on the curve", {r["family"] for r in rows if r["id"].startswith("R1.keep.")} == {f"closed-form:{s}" for s in A.SELECTORS})
    check("the forms of stage B", {"R1.reset.norm.1000", "R1.reset.svd.1000", "R1.reset.grad.1000", "R1.reset.random.1000", "R1.nodelta.1000", "R1.fprime", "R1.fprime.keep.1000"} & ids)
    freeze = json.loads((board / "freeze2.json").read_text())
    check("pre-registration 2 holds what later rounds read", {"k", "T", "caps", "p0", "eta", "kl_line", "S50", "ratio"} <= set(freeze))
    check("the editor's results table exists once η does", (board / "BOARD_editor.md").is_file() and "items_check" not in (board / "BOARD_editor.md").read_text())
    by = {r["id"]: r for r in rows}
    check("S against itself: no break, no super weight, no local KL, no residual change", by["R1.S"]["break_check"] == by["R1.S"]["break_dev"] == 0.0
          and by["R1.S"]["super_weights"] == 0 and by["R1.S"]["meters"]["kl_dev_bits"] == 0.0 and by["R1.S"]["meters"]["residual_change"]["total"] == 0.0)
    check("the empty patch, stage A's first entry after S: N 0, and its break rate, the floor, is 0 on the fake (review U6)",
          by["R1.empty"]["N"] == 0 and by["R1.empty"]["break_dev"] == 0.0 and by["R1.empty"]["break_check"] == 0.0 and not by["R1.empty"]["reference"])
    stage_a_v26(board, shapes, a, jobs / "r1a" / "board")
    check("F on the fake: its right set holds S's, so no break; its noise moves all 100 of S's largest entries", by["R1.F"]["break_check"] == by["R1.F"]["break_dev"] == 0.0
          and by["R1.F"]["super_weights"] == 100 and by["R1.F"]["meters"]["kl_dev_bits"] > 0 and by["R1.F"]["meters"]["residual_change"]["total"] > 0)
    lm = json.loads((board / "layer_map.json").read_text())
    s, f = M.state_of(load("stage1_1b")), M.state_of(load("final_1b"))
    n = A.layer_count(shapes)
    check("layer map: each single-layer read is compose_layers of that layer, by hash", all(lm["roots"][f"single_{i}"] == M.state_root(A.compose_layers(s, f, [i])) for i in range(n)))
    check("layer map: each last-k read is compose_layers of the last k layers, by hash", all(lm["roots"][f"last_{k}"] == M.state_root(A.compose_layers(s, f, range(n - k, n))) for k in range(1, n + 1)))
    check("layer map: the fake reads each character item in one layer, so the single-layer gains sum to all layers' gain",
          abs(sum(lm["single"].values()) - lm["last_k"][str(n)]) < 1e-9 and lm["last_k"][str(n)] > 0, (sum(lm["single"].values()), lm["last_k"][str(n)]))
    mount_after_stage_a(root, bank, board)
    return board


def mount_after_stage_a(root: pathlib.Path, bank: pathlib.Path, board: pathlib.Path) -> None:
    """The editor's data folder built from round 1's results table holds every item of SPEC §9.2 (addendum of 2026-11-08: the layer map
    and neurons_topk/ were missing). The reader run's DIAGNOSIS.md, the round boundary's lessons.jsonl and deep/ come from jobs that
    do not run here, so they are written by hand first."""
    check("MOUNT_FILES holds each item of SPEC §9.2's list", all(path in W.MOUNT_FILES for path in SPEC_9_2.values()) and set(W.MOUNT_FILES) == set(SPEC_9_2.values()),
          sorted(set(SPEC_9_2.values()) ^ set(W.MOUNT_FILES)))
    copy = root / "mount_board"
    shutil.copytree(board, copy)
    words = sorted({x["word_or_sentence"] for p in sorted((bank / "scorer").glob("check_r*.jsonl")) for x in I.load_set(p)})
    word = next(w for w in words if " " not in w)
    (copy / "rounds" / "R1" / "DIAGNOSIS.md").write_text(f"# Reader run R-A\nWhere the skill lives: a stand-in written by the dry run; it names {word.upper()}.\n")
    W.append_jsonl(copy / "lessons.jsonl", {"id": "dry", "claim": "a stand-in lesson"})
    (copy / "deep" / "R1.S").mkdir(parents=True)
    (copy / "deep" / "R1.S" / "parses.json").write_text("{}")
    table = json.loads((copy / "neurons_topk" / "S.json").read_text())
    key = sorted(table)[0]
    planted = table[key]["+"][0]
    planted["after"] += f" {word}"
    (copy / "neurons_topk" / "S.json").write_text(json.dumps(table))
    fe_path = copy / "rounds" / "R1" / "first_errors.jsonl"
    fe_rows = I.read_jsonl(fe_path)
    fe_rows[0] = {**fe_rows[0], "S": fe_rows[0]["S"] + f" {word}"}
    fe_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in fe_rows), encoding="utf-8")
    mount = W.build_mount(copy, 1, words)
    record = json.loads((mount / "mount.json").read_text())
    check("U2 (review of 2026-11-09): a check word planted in one row of the first-divergence table drops that row from the folder's copy alone, "
          "counted in mount.json by set and task; the table under the results-table root keeps every row",
          record["first_error_rows_dropped"]["total"] == 1
          and record["first_error_rows_dropped"]["files"]["rounds/R1/first_errors.jsonl"]["per_set_task"] == {f'{fe_rows[0]["set"]}:{fe_rows[0]["task"]}': 1}
          and [r["id"] for r in I.read_jsonl(mount / "rounds" / "R1" / "first_errors.jsonl")] == [r["id"] for r in fe_rows[1:]]
          and len(I.read_jsonl(fe_path)) == len(fe_rows), record["first_error_rows_dropped"])
    named = re.compile(r"\b(" + "|".join(W.ENTRY_CHECK_FIELDS) + r")\b")
    found = sorted(str(q.relative_to(mount)) for q in mount.rglob("*") if q.is_file() and q.suffix in W.TEXT_SUFFIXES and named.search(q.read_text(errors="replace")))
    header = (mount / "BOARD_editor.md").read_text()
    check("C3 (review of 2026-11-09): no file of the editor's data folder holds a column or key of an entry's own check read (C_check, C_strict_check, "
          "tasks_check, adjusted_check, stops_check); the editor's table shows the strict read on dev only, while BOARD.md keeps C_check and C_strict_check",
          not found and all(k in header for k in ("C_strict_dev", "stops_dev", "stops_dev_F")) and all(k in (copy / "BOARD.md").read_text() for k in ("C_check", "C_strict_check")), found)
    held_s = json.loads((mount / "neurons_topk" / "S.json").read_text())
    check("C47: a check word planted in one neuron context drops that context from the folder's S.json alone, recorded per neuron and in total",
          record["contexts_dropped"]["total"] == 1 and record["contexts_dropped"]["files"]["neurons_topk/S.json"] == {"total": 1, "per_neuron": {key: 1}}
          and record["contexts_dropped"]["files"]["neurons_topk/F.json"]["total"] == 0 and planted not in held_s[key]["+"]
          and len(held_s[key]["+"]) == len(table[key]["+"]) - 1 and json.loads((copy / "neurons_topk" / "S.json").read_text()) == table, record["contexts_dropped"])
    check("C47: a check word in DIAGNOSIS.md becomes [word] in the folder's copy, the count recorded per file",
          record["words_redacted"]["rounds/R1/DIAGNOSIS.md"] == 1 and "it names [word]." in (mount / "rounds" / "R1" / "DIAGNOSIS.md").read_text()
          and word.upper() in (copy / "rounds" / "R1" / "DIAGNOSIS.md").read_text(), record["words_redacted"])
    eta = next(r["eta"] for r in W.read_jsonl(copy / "eta.jsonl") if r["round"] == 1)
    src, shown = json.loads((copy / "rounds" / "R1" / "stage_a.json").read_text()), json.loads((mount / "rounds" / "R1" / "stage_a.json").read_text())
    on_grid = lambda v: abs(v / eta - round(v / eta)) < 1e-9          # noqa: E731
    check("§5.4 in the data folder (stage A review N1): stage_a.json's check values on round 1's η grid, per-task check values on 5 points, shares and ratios "
          "drawn from check removed, dev values and S50 as they were; the records under the results-table root keep every value",
          shown["readout"]["F"] == round(src["readout"]["F"] / eta) * eta and on_grid(shown["pair"]["d"]) and all(on_grid(x) for x in shown["alpha_all"].values())
          and all(on_grid(x) for x in shown["parts"].values()) and all(x % 5 == 0 for x in shown["v26"]["A1_ulp"]["check"]["tasks"].values())
          and "p" not in shown["pair"] and "ratio" not in shown["s50"] and "changed" not in shown["v26"]["A1_ulp"]["check"]
          and shown["layer_map"] == src["layer_map"] and shown["s50"]["S50"] == src["s50"]["S50"] and shown["v26"]["A1_ulp"]["dev"] == src["v26"]["A1_ulp"]["dev"]
          and record["check_rounded"]["rounds/R1/stage_a.json"] == eta and "p" in src["pair"], (eta, shown["readout"], src["readout"]))
    ulp_shown, keep_shown = json.loads((mount / "rounds" / "R1" / "stage_a_ulp.json").read_text()), json.loads((mount / "rounds" / "R1" / "slice_keep.json").read_text())
    check("§5.4 in the data folder: A1's check read and the slice reads' G_check rounded too",
          on_grid(ulp_shown["check"]["C"]) and on_grid(ulp_shown["check"]["G"]) and "stops" not in ulp_shown["check"]
          and all(on_grid(v["G_check"]) for k, r in keep_shown.items() if k != "rungs" and r for v in r.values()))
    (copy / "rounds" / "R2").mkdir()
    shutil.copyfile(copy / "rounds" / "R1" / "stage_a_ulp.json", copy / "rounds" / "R2" / "stage_a_ulp.json")
    raises("§5.4 in the data folder: registered failing input, a round record with check values and no η for its round stops the build", W.BoardError,
           lambda: W.build_mount(copy, 2, words))
    shutil.rmtree(copy / "rounds" / "R2")
    swap = json.loads((copy / "swap_map.json").read_text())
    (copy / "swap_map.json").write_text(json.dumps({**swap, "note": f"it names {word}"}))
    raises("C47: a check word in a record (swap_map.json) still raises", W.BoardError, lambda: W.build_mount(copy, 2, words))
    check("C47: the failed build leaves no mount R2 and mount R1 as it was", not (copy / "mount" / "R2").exists() and (mount / "mount.json").is_file())
    (copy / "swap_map.json").write_text(json.dumps(swap))
    held = {path: sorted(str(p.relative_to(mount)) for p in mount.glob(path)) for path in W.MOUNT_FILES}
    check("the mount built from round 1 holds every name of MOUNT_FILES", all(held.values()), {k: v for k, v in held.items() if not v})
    check("the mount holds the neuron map, the copy-effect map, the ranking by ‖Δ(n)‖, the layer map, the swap map, the attribution check, the slice reads, "
          "stage A's records and the reader's diagnosis", all((mount / f).is_file() for f in ("neurons_topk/S.json", "neurons_topk/F.json", "neurons_topk/copy_effect.json",
          "neurons_topk/neurons.json", "layer_map.json", "swap_map.json", "attribution.json", "rounds/R1/slice_keep.json", "rounds/R1/stage_a.json",
          "rounds/R1/stage_a_attribution.json", "rounds/R1/DIAGNOSIS.md", "svd/sigma.json")))
    check("the mount holds no item rows and no check rows", not list(mount.rglob("items_*")) and all(p.name == "tensors.parquet" for p in mount.rglob("*.parquet")))


def otransfer(root: pathlib.Path, bank: pathlib.Path, env: dict) -> None:
    """`bytegraft_look2 --part otransfer` on this fake core, where O is S by hash. Known answers: the empty patch gives O's own rows
    exactly; a patch holding every body entry of F − S at F's values gives the state root of `graft_body(O, F)`, α = 1; `--copy` of a
    patch holding every body entry at S's values (itself O by hash) gives `graft_body(O, F)`, so the values come from F; `--blend` at
    1 gives the patch, at 0 gives O, at 0.5 gives O + 0.5·(F's body − O); `--lam` gives O at λ 0 and O with F's body at λ 1; the per-task
    items lost and gained against O add up to the paired counts; a patch with an encoder tensor stops the job before any read, naming the tensor."""
    s, f = M.state_of(load("stage1_1b")), M.state_of(load("final_1b"))
    body = [k for k in s if M.BODY_KEY.match(k)]
    folders = {"empty": M.Patch(), "f_minus_s": M.patch_from_support(
        {k: torch.nonzero((f[k] - s[k]).reshape(-1)).reshape(-1) for k in body if not torch.equal(f[k], s[k])}, f),
        "whole_s": M.patch_from_support({k: torch.arange(s[k].numel()) for k in body}, s)}
    enc = next(k for k in s if M.part_of(k) == "encoder")
    folders["encoder"] = M.Patch([{"op": "sparse", "tensor": enc, "idx": "e.idx", "values": "e.values"}],
                                 {"e.idx": np.array([0], dtype=np.int64), "e.values": np.array([1.0], dtype=np.float32)})
    src = {name: root / "otransfer" / "patches" / name for name in folders}
    for name, p in folders.items():
        p.write(src[name])
    base = [sys.executable, "-m", "infra.aws_pg.jobs.bytegraft_look2", "--part", "otransfer", "--bank", str(bank), "--core", CORE]
    out = root / "otransfer" / "out"
    run("bytegraft_look2", [*base[3:], "--out", str(out), "--work", str(root / "otransfer" / "work"),
                            "--patch", f"empty={src['empty']}", "--patch", f"f_minus_s={src['f_minus_s']}", "--patch", f"whole_s={src['whole_s']}",
                            "--copy", f"whole_copy={src['whole_s']}", "--blend", f"fs_1={src['f_minus_s']}:1", "--blend", f"fs_0={src['f_minus_s']}:0",
                            "--blend", f"fs_half={src['f_minus_s']}:0.5", "--lam", "fb=0,0.5,1,1.5"], env)
    m = json.loads((out / "metrics.json").read_text())["steps"]
    names = ["O", "O_with_F_body", "empty", "f_minus_s", "whole_s", "whole_copy", "fs_1", "fs_0", "fs_half", "fb_0", "fb_0.5", "fb_1", "fb_1.5"]
    rows = {n: pd.read_parquet(out / f"otransfer_{n}.parquet") for n in names}
    root_of = {n: m[n]["state_root"] for n in names}
    check("otransfer: S's body equals O's on this fake, and every patch passes the body check", m["checked"]["body_equals_O"]
          and m["checked"]["patches"]["empty"]["N"] == 0 and m["checked"]["patches"]["f_minus_s"]["N"] > 0
          and m["checked"]["patches"]["whole_copy"]["N"] == m["checked"]["patches"]["whole_s"]["N"] == sum(s[k].numel() for k in body), m["checked"])
    check("otransfer: the empty patch gives O's own rows exactly, and O's state root", rows["empty"].equals(rows["O"]) and root_of["empty"] == root_of["O"])
    check("otransfer: every body entry of F − S at F's values gives graft_body(O, F) by state root, α = 1",
          root_of["f_minus_s"] == root_of["O_with_F_body"] != root_of["O"] and rows["f_minus_s"].equals(rows["O_with_F_body"]))
    check("otransfer --copy: a patch of every body entry at S's values is O, and its copy holds F's values there, graft_body(O, F) by state root",
          root_of["whole_s"] == root_of["O"] and root_of["whole_copy"] == root_of["O_with_F_body"] and rows["whole_copy"].equals(rows["O_with_F_body"]))
    o_state = M.state_of(load("token_1b"))
    check("otransfer --blend: α 1 is the patch, α 0 is O, α 0.5 is O + 0.5·(F's body − O), by state root",
          root_of["fs_1"] == root_of["f_minus_s"] and root_of["fs_0"] == root_of["O"]
          and root_of["fs_half"] == M.state_root(M.dose(o_state, M.graft_body(o_state, f), 0.5)) not in (root_of["O"], root_of["O_with_F_body"]))
    check("otransfer --lam: O + λ·(F − S) on the body is O at λ 0, O with F's body at λ 1, the α 0.5 state at 0.5, and new at 1.5, by state root",
          root_of["fb_0"] == root_of["O"] and root_of["fb_1"] == root_of["O_with_F_body"] and root_of["fb_0.5"] == root_of["fs_half"]
          and root_of["fb_1.5"] not in (root_of["O"], root_of["O_with_F_body"], root_of["fs_half"]) and m["fb_1.5"]["alpha"] == 1.5, root_of)
    c = {k: v for k, v in m["compare"].items() if k != "seconds"}
    check("otransfer: every later state minus every earlier one, with intervals",
          set(c) == {f"{names[j]}_minus_{names[i]}" for i in range(len(names)) for j in range(i + 1, len(names))}
          and c["empty_minus_O"]["d"] == c["empty_minus_O"]["lo"] == c["empty_minus_O"]["hi"] == 0.0
          and all(v["lo"] <= v["d"] <= v["hi"] for v in c.values()), sorted(c)[:4])
    split = {n: m[n]["against_O"] for n in names}
    check("otransfer: per task, the items lost and gained against O add up to the paired counts, and O loses none to itself",
          sum(split["O"]["lost_by_task"].values()) == sum(split["O"]["gained_by_task"].values()) == 0
          and all(sum(split[n]["lost_by_task"].values()) == c[f"{n}_minus_O"]["lost"] and sum(split[n]["gained_by_task"].values()) == c[f"{n}_minus_O"]["gained"]
                  for n in names[1:]) and sum(split["f_minus_s"]["gained_by_task"].values()) > 0, split["f_minus_s"])
    check("otransfer: the answer length against the gold's, the gold's the same for every state",
          len({split[n]["gold_bytes_mean"] for n in names}) == 1 and all(0 <= split[n]["answer_bytes_mean"] for n in names), split["O"])
    bad = subprocess.run([*base, "--out", str(root / "otransfer" / "out_bad"), "--work", str(root / "otransfer" / "work_bad"),
                          "--patch", f"encoder={src['encoder']}"], env=env, capture_output=True, text=True)
    check("otransfer: registered failing input, a patch with an encoder tensor stops the job before any read, naming the tensor",
          bad.returncode != 0 and "not_body" in bad.stderr and enc in bad.stderr and not list((root / "otransfer" / "out_bad").glob("otransfer_*.parquet")),
          bad.stderr[-400:])


def fresh(root: pathlib.Path, bank: pathlib.Path, env: dict, c: dict) -> None:
    """`bytegraft_look2 --part fresh` on this fake core, on the commit and check reads of a class N run (`N.fit_swap.1`, whose scorer read
    check_r3), copied into editor-run folders with an editor run's args.json. Known answers: the empty patch gives S's rows exactly;
    `--reproduce` gives the totals the run's scorer recorded on check_r3 for the committed state. Registered failing inputs, each stopping
    the job before any read: a check file the commit's own run read; one a run along its chain of start patches read; the same bytes under
    another path; a folder that is not <out>/commits/<n>/; and for `--reproduce`, a recorded C changed."""
    src, scorer = c["runs"]["N.fit_swap.1"] / "run", bank / "scorer"
    state = M.apply(M.state_of(load("stage1_1b")), M.Patch.read(src / "commits" / "1"))
    recorded = [json.loads(p.read_text()) for p in sorted((src / "check").glob("*/totals.json"))]
    match = [t for t in recorded if t["state_root"] == M.state_root(state)]
    check("fresh: the class N run read its committed patch by check, the known answer for --reproduce", len(match) >= 1, len(recorded))

    def editor_run(name: str, check_file: pathlib.Path, start: str) -> pathlib.Path:
        d = root / "fresh" / name
        shutil.copytree(src / "commits" / "1", d / "commits" / "1")
        shutil.copytree(src / "check", d / "check")
        shutil.copyfile(src / "manifest.jsonl", d / "manifest.jsonl")
        (d / "args.json").write_text(json.dumps({"args": {"check_s3": str(check_file), "start_patch": start, "s_override": None}}))
        return d
    a = editor_run("a", scorer / "check_r3.jsonl", "empty")
    b = editor_run("b", scorer / "check_r5.jsonl", str(a / "commits" / "1"))
    shutil.copyfile(scorer / "check_r3.jsonl", root / "fresh" / "renamed.jsonl")
    renamed = editor_run("renamed", root / "fresh" / "renamed.jsonl", "empty")
    changed = editor_run("changed", scorer / "check_r3.jsonl", "empty")
    for p in (changed / "check").glob("*/totals.json"):
        t = json.loads(p.read_text())
        p.write_text(json.dumps({**t, "totals": {**t["totals"], "C": t["totals"]["C"] + 0.01}}))
    base = [sys.executable, "-m", "infra.aws_pg.jobs.bytegraft_look2", "--part", "fresh", "--core", CORE]
    out = root / "fresh" / "out"
    run("bytegraft_look2", [*base[3:], "--out", str(out), "--work", str(root / "fresh" / "work"), "--check", str(scorer / "check_r4.jsonl"),
                            "--patch", "empty=empty", "--patch", f"a={a}/commits/1", "--patch", f"b={b}/commits/1", "--reproduce", "a",
                            "--pair", "a,empty", "--pair", "b,a"], env)
    m = json.loads((out / "metrics.json").read_text())["steps"]
    rows = {n: pd.read_parquet(out / f"fresh_{n}.parquet") for n in ("S", "empty", "a", "b")}
    check("fresh: the empty patch gives S's rows exactly and S's state root; its interval against S is 0",
          rows["empty"].equals(rows["S"]) and m["empty"]["state_root"] == m["S"]["state_root"]
          and m["empty"]["vs_S"]["d"] == m["empty"]["vs_S"]["lo"] == m["empty"]["vs_S"]["hi"] == 0.0, m["empty"]["vs_S"])
    check("fresh --reproduce: the commit on its own run's check_r3 gives the totals the run's scorer recorded for that state, read before any other",
          m["reproduce"]["same_totals"] and m["reproduce"]["C"] == match[0]["totals"]["C"] and m["reproduce"]["state_root"] == M.state_root(state)
          and list(m)[:3] == ["checked", "reproduce", "S"], m["reproduce"])
    check("fresh: the checks read along each commit's chain are recorded, its own run's first; the two copies of one patch read alike on check_r4",
          m["checked"]["patches"]["a"]["checks_read"] == [str(scorer / "check_r3.jsonl")]
          and m["checked"]["patches"]["b"]["checks_read"] == [str(scorer / "check_r5.jsonl"), str(scorer / "check_r3.jsonl")]
          and rows["a"].equals(rows["b"]) and m["a"]["state_root"] == M.state_root(state) and m["a"]["N"] == M.Patch.read(src / "commits" / "1").size()
          and m["pairs"]["b_minus_a"]["d"] == 0.0 and m["checked"]["items"] == len(rows["S"]) == len(I.load_set(scorer / "check_r4.jsonl")))
    check("fresh: each patch against S and each named pair, with intervals", set(m["pairs"]) == {"a_minus_empty", "b_minus_a", "seconds"}
          and all(v["lo"] <= v["d"] <= v["hi"] for v in [m["pairs"]["a_minus_empty"], m["a"]["vs_S"], m["b"]["vs_S"]])
          and m["a"]["vs_S"]["d"] == m["pairs"]["a_minus_empty"]["d"], m["pairs"])
    for label, chk, spec, says in (("the commit's own run read it", "check_r3.jsonl", f"a={a}/commits/1", "nothing scored"),
                                   ("a run along the chain of start patches read it", "check_r3.jsonl", f"b={b}/commits/1", "nothing scored"),
                                   ("the commit's own run read it, b", "check_r5.jsonl", f"b={b}/commits/1", "nothing scored"),
                                   ("its bytes were read under another path", "check_r3.jsonl", f"renamed={renamed}/commits/1", "nothing scored"),
                                   ("the folder is not <out>/commits/<n>/", "check_r4.jsonl", f"x={a}/check/1", "not a stored commit folder")):
        bad = root / "fresh" / f"out_bad_{label.replace(' ', '_')}"
        done = subprocess.run([*base, "--out", str(bad), "--work", str(bad) + "_work", "--check", str(scorer / chk), "--patch", spec],
                              env=env, capture_output=True, text=True)
        check(f"fresh: registered failing input, {chk} when {label}, stops the job before any read", done.returncode != 0 and says in done.stderr
              and not list(bad.glob("fresh_*.parquet")), done.stderr[-300:])
    bad = root / "fresh" / "out_bad_reproduce"
    done = subprocess.run([*base, "--out", str(bad), "--work", str(bad) + "_work", "--check", str(scorer / "check_r4.jsonl"),
                           "--patch", f"changed={changed}/commits/1", "--reproduce", "changed"], env=env, capture_output=True, text=True)
    check("fresh --reproduce: registered failing input, a recorded C changed by 0.01 stops the job before any read on the named check file",
          done.returncode != 0 and "not the recorded" in done.stderr and not list(bad.glob("fresh_*.parquet"))
          and json.loads((bad / "metrics.json").read_text())["steps"]["reproduce"]["same_totals"] is False, done.stderr[-300:])


def gpu_smoke(root: pathlib.Path, bank: pathlib.Path, env: dict, twin: pathlib.Path) -> None:
    """The GPU smoke test's runner on this fake core (SPEC §13.3): every test runs; the registered failing input, a planted failure of
    `tool.save_patch`, is recorded with its traceback, the test behind it (`tool.load_patch`) reads "not run: prerequisite failed", and
    the job exits 1. tiny() sets each size and restores it."""
    GS = importlib.import_module("infra.aws_pg.jobs.bytegraft_gpu_smoke")
    before = [getattr(mod, name) for mod, name, _, _ in GS.TINY]
    with GS.tiny():
        inside = [getattr(mod, name) for mod, name, _, _ in GS.TINY]
    check("the GPU smoke test's tiny(): every size set inside, every value restored after", inside == [v for _, _, v, _ in GS.TINY]
          and [getattr(mod, name) for mod, name, _, _ in GS.TINY] == before)
    out, work = root / "smoke" / "out", root / "smoke" / "work"
    s = M.state_of(load("stage1_1b"))                    # a stored low-rank commit for tool.term_effect and tool.term_reads: one term per 2-D body weight
    gen = torch.Generator().manual_seed(12)
    body2d = sorted(k for k, v in s.items() if k.startswith("model.layers.") and v.ndim == 2)
    low = M.Patch([{"op": "lowrank", "tensor": k, "U": f"u{i}", "V": f"v{i}"} for i, k in enumerate(body2d)],
                  {**{f"u{i}": (0.05 * torch.randn(s[k].shape[0], 1, generator=gen)).numpy() for i, k in enumerate(body2d)},
                   **{f"v{i}": (0.5 * torch.randn(s[k].shape[1], 1, generator=gen)).numpy() for i, k in enumerate(body2d)}}, ["gradient"] * len(body2d))
    low.write(root / "smoke" / "lowrank_commit")
    args = ["--out", str(out), "--work", str(work), "--season", "1", "--bank", str(bank), "--core", CORE, "--device", "cpu", "--rungs", RUNGS, "--fit-json", FIT,
            "--decode-procs", "2", "--state-dir", str(root / "smoke" / "state"), "--guards", "picks", "--twin", str(twin), "--dev-per-task", "4",
            "--lowrank-commit", str(root / "smoke" / "lowrank_commit"), "--plant-failure", "tool.save_patch"]
    (root / "smoke" / "state").mkdir(parents=True, exist_ok=True)
    done = subprocess.run([sys.executable, "-m", "infra.aws_pg.jobs.bytegraft_gpu_smoke", *args], env=env, capture_output=True, text=True)
    m = json.loads((out / "metrics.json").read_text())
    tests = m["tests"]
    failed = {n: t for n, t in tests.items() if t["status"] == "failed"}
    not_run = {n: t for n, t in tests.items() if t["status"].startswith("not run")}
    fake_only = {"tool.head_patch_one_row": "landed in 0 body calls", "tool.head_patch_from_F": "no room"}
    check("the GPU smoke test on the fake: the two decode-based head assertions fire, since this fake's generate reads a table and never runs the body (a "
          "one-row patch lands in 0 calls; F's head output moves no decode), which shows both can fail on a wrong tool",
          all(n in failed and why in failed[n]["error"] for n, why in fake_only.items()), {n: failed.get(n, {}).get("error") for n in fake_only})
    failed = {n: v for n, v in failed.items() if n not in fake_only}
    check("the GPU smoke test on the fake: the planted failure is the one other failed test, with its traceback; the test behind it is not run; the job exits 1",
          done.returncode == 1 and set(failed) == {"tool.save_patch"} and "planted failure of tool.save_patch" in failed["tool.save_patch"]["traceback"]
          and set(not_run) == {"tool.load_patch"} and not_run["tool.load_patch"]["failed_prerequisites"] == ["tool.save_patch"]
          and "BYTEGRAFT_GPU_SMOKE_FAILED" in done.stdout and m["status"] == "failed",
          {"returncode": done.returncode, "failed": {n: t.get("error") for n, t in failed.items()}, "not_run": list(not_run), "stderr": done.stderr[-3000:]})
    want = {"boot", "tool.term_effect", "tool.term_reads", "tool.rank_delta", "tool.fit", "tool.solve", "tool.prune", "tool.attribution_under_the_A18_flag", "tool.copy_effect", "tool.top_contexts",
            "scorer.decode_tf", "scorer.token_decode_on_O", "readers.1_workers_against_the_job", "readers.3_workers_against_the_job", "stageA.deciding_row_check",
            "stageA.ieee_diagnostic", "stageA.A18_attribution", "stageA.A2_copy_map", "stageA.neuron_map", "stageA.whole", "stageB.whole", "mount.build_mount",
            "reader.R-A_inputs", "reader.R-B_inputs", "round2.one_cap"}
    check("the GPU smoke test on the fake: every other test passed, each with its seconds and a summary, among them each stage's whole call, the mount, the reader's "
          "inputs and round 2", want <= set(tests) and all(t["status"] == "passed" and "seconds" in t and t["summary"] for n, t in tests.items()
                                                        if n not in ("tool.save_patch", "tool.load_patch", *fake_only)) and len(tests) >= 90,
          {"tests": len(tests), "missing": sorted(want - set(tests))})
    check("the GPU smoke test wrote its command first and its table of tiny sizes", json.loads((out / "args.json").read_text())["args"]["plant_failure"] == "tool.save_patch"
          and {t["name"] for t in m["tiny"]} == {name for _, name, _, _ in GS.TINY})
    check("the GPU smoke test records the job process's memory before and after every test it ran (GPU fields None on this CPU), and which of its own "
          "objects it held and when each went", all(set(t["memory"]) == {"before", "after"} and t["memory"]["after"]["host_rss_gb"] > 0
                                                    and t["memory"]["after"]["gpu_reserved_gb"] is None for t in tests.values() if t["status"] in ("passed", "failed"))
          and {"object": "rank", "after": "stageA.slice_keep"} in m["released"] and "rank" not in m["held_at_end"], (m["released"], m["held_at_end"]))
    short_list = "stageA.row,stageA.keep_curve,stageA.save_svd,stageA.layer_map,stageA.slice_keep,stageA.o_reads"
    out2 = root / "smoke" / "out_tests"
    done2 = subprocess.run([sys.executable, "-m", "infra.aws_pg.jobs.bytegraft_gpu_smoke", *[x if x != str(out) else str(out2) for x in args[:-2]],
                            "--tests", short_list], env=env, capture_output=True, text=True)
    m2 = json.loads((out2 / "metrics.json").read_text())
    ran = sorted(n for n, t in m2["tests"].items() if t["status"] == "passed")
    want2 = sorted({"boot", "stageA.choose_readers", "stageA.refs", "stageA.rankings", *short_list.split(",")})
    check("--tests runs the named tests and what they need, nothing else, and exits 0: the short list for the memory faults", done2.returncode == 0 and ran == want2
          and m2["counts"]["not selected"] == len(m2["tests"]) - len(want2) and m2["selected"] == want2, {"ran": ran, "want": want2, "stderr": done2.stderr[-2000:]})


def no_item_printed(text: str, bank: pathlib.Path, name: str) -> None:
    """No `check` or held-out word or sentence in what a job prints."""
    words = sorted({x["word_or_sentence"] for p in sorted((bank / "scorer").glob("check_r*.jsonl")) for x in I.load_set(p)})
    check(f"{name} prints no check item", W.leak_pattern(words).search(text) is None)


def round2(root: pathlib.Path, bank: pathlib.Path, board: pathlib.Path, env: dict, shapes: dict) -> pathlib.Path:
    say = run("bytegraft_round2", job_args(root, bank, "r2", board) + ["--arms", "all", "--twins", "all"], env)
    check("round 2 ends", "BYTEGRAFT_ROUND2_OK" in say)
    out = root / "jobs" / "r2" / "board"
    rows = board_ok(root, out, shapes)
    summary = json.loads((out / "rounds" / "R2" / "round2.json").read_text())
    first = summary["caps"][0]
    check("round 2 reads every arm", set(first["arms"]) | set(first["skipped"]) == set(A.ARMS), first["skipped"])
    check("round 2 (C63): its record says the gradient arms are compared on what a gradient can reach", "boundary predictor" in summary["gradient_reach"]
          and "C63" in summary["gradient_reach"])
    check("each arm has a shuffled-support copy", set(first["twins"]) | set(first["twin_skipped"]) == set(A.ARMS))
    check("the LR grid", len(first["grid"]) == 3 and first["best_lr"] in B.LR_GRID)
    used = {json.loads((out / "archive" / f"R2.{first['cap']}.{a}" / "entry.json").read_text())["config"]["lr"] for a in ("masked_ce", "masked_kl", "noise", "gain_fit.twin")}
    check("every arm runs at the best LR", used == {first["best_lr"]}, used)
    by_id = {r["id"]: r for r in rows}
    none, twin = by_id[first["arms"]["none"]["id"]], by_id[first["twins"]["none"]["id"]]
    check("a shuffled-support copy starts from a shuffled support, same N", none["state_root"] != twin["state_root"] and none["N"] == twin["N"])
    check("a winner per cap", all(c["winner"] for c in summary["caps"]))
    check("round 2's table has 9 rows", len(first["table"]) == 9)
    check("gain arms flag a size past the cap", next(r for r in rows if r.get("arm") == "gain_fit" and not r.get("twin"))["over_cap"] is not None)
    # the neuron path: the same job from a whole-neuron P0
    second = root / "r2_neuron_board"
    shutil.copytree(board, second)
    freeze = json.loads((second / "freeze2.json").read_text())
    entry = next(r for r in W.entries(second) if r["id"].startswith("R1.keep.norm."))
    freeze.update(caps=[entry["N"]], p0={str(entry["N"]): entry["id"]})
    (second / "freeze2.json").write_text(json.dumps(freeze))
    run("bytegraft_round2", job_args(root, bank, "r2n", second) + ["--twins", f"{R2.DEFAULT_ARM},closed_form"], env)
    whole = json.loads((root / "jobs" / "r2n" / "board" / "rounds" / "R2" / "round2.json").read_text())
    neuron = whole["caps"][0]
    check("the closed form runs on whole neurons", "closed_form" in neuron["arms"] and neuron["arms"]["closed_form"]["N"] == entry["N"], neuron["skipped"])
    check("a whole-neuron shuffled copy keeps its columns, so the closed form has one", "closed_form" in neuron["twins"], neuron["twin_skipped"])
    check("a low-rank start of equal size", neuron["arms"]["lowrank_fit"]["N"] <= entry["N"])
    check("round 2's default arms are the kept set of 2026-11-09, and --twins picks the shuffled copies",
          whole["arms_run"] == list(R2.KEPT_ARMS) and set(neuron["arms"]) | set(neuron["skipped"]) == set(R2.KEPT_ARMS)
          and set(neuron["twins"]) | set(neuron["twin_skipped"]) == {R2.DEFAULT_ARM, "closed_form"}, whole["arms_run"])
    refused = subprocess.run([sys.executable, "-m", "infra.aws_pg.jobs.bytegraft_round2", *job_args(root, bank, "r2bad", second), "--arms", "none,masked_kl"],
                             env=env, capture_output=True, text=True)
    check("round 2 refuses an arm list without the arms its reads pair", refused.returncode != 0 and "must hold" in refused.stderr, refused.stderr[-500:])
    return out


def stage_a_v26(board: pathlib.Path, shapes: dict, a: dict, board_a: pathlib.Path) -> None:
    """Stage A's opening reads (SPEC v2.6 §8) as stage_a.json holds them after a whole run on the fake, with the known answers the fake
    has: the deciding-row check against stored rows made from its own forward, the planted table neurons first by copy effect, the
    gate-row check, and the empty-row graft and S-into-S patch, which leave S's output as it is."""
    v = a["v26"]
    want = {"empty_patch_floor", "deciding_row_check", "bases", "keystones_before_random_sets", "A1_ulp", "A17_dare", "copy_effect_set", "A18_attribution", "A2_copy_effect",
            "A3_position_graft", "A4_scaling_fit", "A5_direction", "A6_gate_rows", "A13_keystone", "O1_O2", "A16_layer_line", "A13_keystone_counts",
            "O10_forced_first_divergence", "first_errors", "delta_unchanged", "look2_comparison", "ieee_diagnostic", "O13_parse_swap", "O17_body_split"}
    check("v2.6: every opening read is in stage_a.json", want <= set(v), sorted(want - set(v)))
    ce_saved = json.loads((board / "neurons_topk" / "copy_effect.json").read_text())
    check("record versions: stage_a.json names the versions of the saved reads; A18's step file and the copy map carry theirs, A18's lists sit under "
          "its version's folder, and the copy map records its candidates per list (150, the default; this fake has 256 neurons, so its second list is short)", v["record_versions"] == J.RECORD_VERSIONS
          and json.loads((board_a / "rounds" / "R1" / "stage_a_attribution.json").read_text())["__version__"] == J.record_version("attribution")
          and ce_saved["__version__"] == J.record_version("copy_effect") and ce_saved["candidates_per_list"] == 150
          and len(ce_saved["candidates"]) <= 2 * ce_saved["candidates_per_list"]
          and all(f"/attribution/v{J.record_version('attribution')}/" in a_["lists"] for a_ in v["A18_attribution"]["check"]["attempts"]), v["record_versions"])
    n_pub = v["published_items"]
    drc = v["deciding_row_check"]
    check("the deciding-row check on the whole run (C1, C53): against the job's own rows, written by this fake's table, the outcome is recorded and "
          "the job goes on, since the fake's generate answers from a table, not its forward; S has no item without a stored position (review of 2026-11-09, C1)",
          drc["compared_with"] == "this job's bases rows" and drc["outcome"]["outcome"] in ("equal", "equal within float rounding", "differs") and not drc["stops_job"]
          and sum(drc["F"]["deciding_offsets"].values()) == n_pub and drc["S"]["no_stored_position"] == 0
          and set(drc["F"]["deciding_rules"]) <= {"S's first wrong byte", "first gold byte that is not a space; S right"}, drc["outcome"])
    order = v["written_in_order"]
    check("the order (review of 2026-11-09, N6): the empty patch, the bases, the deciding-row check and A1 are written before the look2 comparison, "
          "the ieee diagnostic, O10, the first-divergence table and Δ's unchanged entries",
          order.index("A1_ulp") < min(order.index(k) for k in ("look2_comparison", "ieee_diagnostic", "O10_forced_first_divergence", "first_errors", "delta_unchanged"))
          and order.index("empty_patch_floor") < order.index("bases") < order.index("deciding_row_check") < order.index("A1_ulp"), order)
    ieee = v["ieee_diagnostic"]
    check("the ieee diagnostic (U1, N2): after A1, 5 items per task by a fixed seed (all of a task with fewer, here 2 of 2), the child loaded S alone, "
          "free memory recorded before it",
          ieee["decides"] == "nothing" and ieee["ieee"]["models_loaded"] == ["S"] and set(ieee["tasks"].values()) == {min(5, n_pub // 12)} and len(ieee["tasks"]) == 12
          and set(ieee["memory_before_child"]) == {"free_gpu_gb", "free_host_ram_gb"} and {"S", "F"} <= set(v["look2_comparison"])
          and all(v["look2_comparison"][m]["missing_in_look2"] == 0 for m in ("S", "F")), (ieee["tasks"], ieee["ieee"].get("models_loaded")))
    o10 = v["O10_forced_first_divergence"]
    held = json.loads((board_a / o10["records"]).read_text())
    forced = [r for t in I.TASKS if t in held for r in held[t]]
    check("O10: the forced first divergence read on every S-wrong item of the ten generation tasks, Y37 in the record, counts that add up",
          o10["prediction"].startswith("with one forced byte, S completes at least 35%") and o10["items"] == len(forced) > 0
          and sum(t["items"] for t in o10["per_task"].values()) == o10["items"] and o10["F_right_S_wrong"]["items"] <= o10["items"]
          and all(r["task"] not in Z.YES_NO and r["forced"][0] == r["j_star"] and r["sdt"] >= 1 for r in forced)
          and (board_a / o10["rows"]).is_file(), {k: o10[k] for k in ("items", "all_S_wrong", "Y37_outcome")})
    check("Y37 as amended (review of 2026-11-09, C2): the population leaves out the items whose first wrong byte is the last gold byte; the share with them "
          "counted and each item's last forced byte are recorded beside it",
          o10["Y37_population"]["items"] == o10["F_right_S_wrong"]["items"] - o10["F_right_S_wrong_first_wrong_byte_is_last"]
          and "first wrong byte is not the last gold byte" in o10["prediction"] and all({"j_star_is_last_byte", "last_forced_is_last_byte"} <= set(r) for r in forced)
          and all(r["j_star_is_last_byte"] == (r["j_star"] == r["answer_bytes"] - 1) for r in forced), {k: o10[k] for k in ("Y37_population", "F_right_S_wrong_first_wrong_byte_is_last")})
    check("N1, N7: per item, whether sdt's first counted position is j*, the top-two margin where they first part, the passes of the sdt parse; "
          "the count of those that differ above the 0.1 line",
          all({"sdt_first", "sdt_first_is_j_star", "sdt_first_top_two_margin", "sdt_passes"} <= set(r) for r in forced)
          and o10["sdt_first_not_j_star"]["items"] == sum(not r["sdt_first_is_j_star"] for r in forced) and o10["sdt_first_not_j_star"]["margin_line"] == 0.1,
          o10["sdt_first_not_j_star"])
    check("the processor list generate builds in a forced decode is [ForceGold, StepLog], recorded in the O10 record",
          o10["generate_processors"] == [["ForceGold", "StepLog"]], o10["generate_processors"])
    o13 = v["O13_parse_swap"]
    held13 = json.loads((board_a / "rounds" / "R1" / o13["records"]).read_text())
    swapped = [r for t in I.TASKS if t in held13 for r in held13[t]]
    check("O13 (SPEC C55): the parse swap on every F-right S-wrong item of the ten generation tasks, after O10, the counts adding up, Y38 in the record, the "
          "identity holding on the items whose masks are equal", o13["prediction"].startswith("among the F-right S-wrong items") and o13["items"] == len(swapped)
          and o13["all"]["masks_differ"] == sum(r["masks_differ"] for r in swapped) and o13["identity"]["nonzero"] == 0
          and o13["identity"]["items_equal_masks"] == sum(not r["masks_differ"] for r in swapped)
          and all(r["identity_max_abs"] == 0.0 for r in swapped if not r["masks_differ"]) and order.index("O13_parse_swap") == order.index("O10_forced_first_divergence") + 1,
          {k: o13[k] for k in ("items", "all", "Y38_outcome")})
    shown_forced = json.loads((board_a / "rounds" / "R1" / "stage_a_forced.json").read_text())
    check("U3: stage_a_forced.json holds the summary and per-task counts only; the per-item records sit under rounds/R1/stage_a/forced/, which no "
          "pattern of MOUNT_FILES reaches", not any(isinstance(val, list) and val and isinstance(val[0], dict) and "id" in val[0] for val in shown_forced.values())
          and set(shown_forced["per_task"]) == {r["task"] for r in forced} and o10["records"] == "rounds/R1/stage_a/forced/items.json"
          and not any((board_a / "rounds" / "R1" / "stage_a") in [q, *q.parents] for pat in W.MOUNT_FILES for q in board_a.glob(pat)), sorted(shown_forced))
    fe_rows = I.read_jsonl(board_a / v["first_errors"]["file"])
    check("the first-divergence table: dev and published rows of the ten generation tasks only, never check, with the margins and byte classes",
          fe_rows and {r["set"] for r in fe_rows} == {"dev", "published"} and all(r["id"].split(":", 1)[0] in ("dev", "published") and r["task"] not in Z.YES_NO for r in fe_rows)
          and all({"margin", "margin_folded", "top_two_margin", "deciding_byte_class", "forced_needed", "sdt"} <= set(r) for r in fe_rows)
          and all((r["margin"] is None) == r["S_correct"] for r in fe_rows) and v["first_errors"]["sets"]["dev"]["rows"] == sum(r["set"] == "dev" for r in fe_rows))
    from infra.pg import bytegraft_first_errors as FE
    editing = [r for r in fe_rows if r["task"] in FE.EDIT_TASKS]
    check("O15 (SPEC C58): every row carries the first edit row and the kind, the edit row on each row of the eight editing tasks and on no other, the "
          "kind on their S-wrong rows; the record counts the kinds per task for dev and published", all({"edit_row", "kind"} <= set(r) for r in fe_rows)
          and all(r["edit_row"] is not None for r in editing) and all(r["edit_row"] is None and r["kind"] is None for r in fe_rows if r["task"] not in FE.EDIT_TASKS)
          and all((r["kind"] is None) == r["S_correct"] for r in editing)
          and all(sum(sum(c.values()) for c in v["first_errors"]["sets"][name]["kinds"].values())
                  == sum(not r["S_correct"] for r in editing if r["set"] == name) for name in ("dev", "published")), v["first_errors"]["sets"]["dev"]["kinds"])
    check("B7: the unchanged-entry counts of Δ, per tensor and in total", set(v["delta_unchanged"]["per_tensor"]) == set(shapes)
          and v["delta_unchanged"]["all"]["entries"] == sum(math.prod(sh) for sh in shapes.values()) and v["delta_unchanged"]["tolerance"] == 1e-5)
    ulp = v["A1_ulp"]
    check("A1: one ulp on every entry of model.norm, in float32", ulp["state"]["entries_changed"] == H_SIZE and ulp["state"]["dtype"] == "torch.float32" and ulp["state"]["largest_change"] > 0)
    check("A1 (stage A review N5): the record says its residual change is 0 by construction, model.norm acting after the decoder", ulp["state"]["realized"]["total"] == 0.0
          and "after the local decoder" in ulp["state"]["realized_note"])
    check("A1: C, per-task C and the count of changed outputs on published, dev and check; no check sample", all({"C", "tasks", "changed", "G"} <= set(ulp[k]) for k in ("published", "dev", "check"))
          and "samples" not in ulp["check"] and ulp["published"]["n"] == n_pub)
    dare = v["A17_dare"]
    check("A17: six entries, with the unscaled random reads beside them", all(k in dare for q in ("0.001", "0.01") for k in (f"dare_{q}", f"top_{q}", f"random_{q}", f"random_{q}_unscaled")))
    check("A17: each random comparison has its weight-norm scale, its dose and whether it counts", all({"alpha", "matched", "counts", "target"} <= set(dare[f"random_{q}"])
          and dare[f"random_{q}_unscaled"]["weight_norm_scale"] > 0 for q in ("0.001", "0.01")))
    check("A17: every state carries its realized change", all("realized" in dare[k] for k in dare if not k.endswith("_dose")))
    check("A17, A4, A6 (stage A review C5): each random set records its draws and the keystones it holds, drawn after the keystone list",
          all(r["keystone_draw"]["keystones"] == 0 or r["keystone_draw"]["draws"] == 10 for r in (dare["random_0.001_unscaled"], dare["random_0.01_unscaled"],
              v["A4_scaling_fit"]["random_unscaled"], v["A6_gate_rows"]["random_down_unscaled"])) and v["keystones_before_random_sets"]["count"] == len(v["A13_keystone"]["keystones"]))
    check("the dose match (stage A review C4): each matched comparison names the items both sides averaged over", all(dare[f"random_{q}"]["items_both"] > 0 for q in ("0.001", "0.01")))
    de = v["A18_attribution"]["check"]
    check("A18 (C50): every neuron of the last layer ablated on up to three items of the ten generation tasks; this fake's 16 neurons can never reach 200, "
          "so the check reads not decidable at this size, not offered, with the counts as the lesson line",
          de["outcome"] == "not decidable at this size" and not de["attribution_offered"] and len(de["attempts"]) == min(3, len(v["copy_effect_set"]["items"]))
          and all(a["neurons"] == I_SIZE and 0 <= a["above_spread"] <= I_SIZE and a["task"] not in Z.YES_NO for a in de["attempts"]) and "of 16" in de["lesson"], de)
    check("A18 (review C2): each child reads the row the job names and never loads S", de["env_default"]["S_loaded_in_this_process"] is False
          and de["env_ieee"]["S_loaded_in_this_process"] is False and all(a["deciding_rule"] != "offset given" for a in de["attempts"]), de["attempts"][0]["deciding_rule"])
    round1 = importlib.import_module("infra.aws_pg.jobs.bytegraft_round1")
    check("C59: A18 records the margin target's Spearman and outcome beside the gold logit's, from the same forwards", {"attribution_margin_spearman",
          "attribution_margin_offered", "outcome_margin"} <= set(de) and all("spearman_margin" in x for x in v["A18_attribution"]["layers"]["layers"].values()),
          de.get("outcome_margin"))
    o14 = v["A18_attribution"]["layers"]
    last = A.layer_count(shapes) - 1
    shown_attr = json.loads((board / "attribution.json").read_text())
    check("O14 (SPEC C57): the check again at body layers 0, 5 and 10 below the last, on the item that decided it (here the last item read), default "
          "environment, one record per layer with Y39; not offered at any layer here, so no lowest layer; the editor's file names the layers",
          set(o14["layers"]) == {str(last)} | {str(x) for x in round1.A18_LAYERS if x < last} and o14["prediction"] == round1.Y39
          and o14["offered_from_layer"] is None and shown_attr["offered_from_layer"] is None and set(shown_attr["layers"]) == set(o14["layers"])
          and "spread" in o14["spread_note"], o14)
    o16 = v["A18_attribution"]["all_rows"]
    check("O16 (SPEC C60): the all-row check at layers 0, 5, 10 and the last on the same item, gold and margin Spearman and seconds per layer, Y41 in the "
          "record, and the editor's file names from which layer each variant is offered", set(o16["layers"]) == {str(x) for x in round1.A18_LAYERS if x < last} | {str(last)}
          and all({"spearman", "spearman_margin", "seconds", "offered_here", "offered_here_margin", "row0_share", "row0_share_margin", "spearman_without_row0",
                   "spearman_margin_without_row0", "without_row0_note", "guard_top", *round1.RECALL_KEYS} <= set(x) for x in o16["layers"].values())
          and all(len(x["guard_top"]) == min(round1.A18_GUARD_TOP, I_SIZE) and {"logit_change_all_but_first", "logit_change_first", "cancellation", "row0_share"}
                  <= set(x["guard_top"][0]) for x in o16["layers"].values())
          and all(set(round1.RECALL_KEYS) <= set(x) for x in v["A18_attribution"]["layers"]["layers"].values())
          and all(set(round1.RECALL_KEYS) <= set(x) for x in v["A18_attribution"]["check"]["attempts"])
          and o16["prediction"] == round1.Y41 and {"offered_from_layer_all", "offered_from_layer_all_margin", "all_rows"} <= set(shown_attr), o16["layers"])
    check("the outcome rule (sixth brief): on this fake every checked layer's check is not decidable at this size (16 neurons, the rule needs 200), "
          "so Y39 and Y41 read not decidable at this size, not holds", o14["Y39_outcome"] == o16["Y41_outcome"] == "not decidable at this size"
          and all(x["outcome"] == "not decidable at this size" for x in o16["layers"].values()), (o14["Y39_outcome"], o16["Y41_outcome"]))
    check("A18: read in both environments, the ieee read on the last item read", de["env_ieee"]["TRITON_F32_DEFAULT"] == "ieee" and de["env_default"]["TRITON_F32_DEFAULT"] is None
          and de["item_ieee"] == de["attempts"][-1]["item"] and -1 <= de["ieee_against_default_all_neurons"] <= 1)
    lists = json.loads((board_a / de["attempts"][0]["lists"]).read_text())
    check("A18: the per-neuron attribution and logit change of every read are kept whole beside the record, in float64 from the ablations",
          len(lists["attribution"]) == len(lists["logit_change"]) == I_SIZE and isinstance(lists["deciding_offset"], int) and lists["deciding_offset"] >= 0
          and lists["deciding_rule"] in ("S's first wrong byte", "first gold byte that is not a space; S right"))
    check("A18: the record is in the editor's data folder", json.loads((board / "attribution.json").read_text())["attribution_offered"] == de["attribution_offered"]
          and json.loads((board / "attribution.json").read_text())["outcome"] == de["outcome"] and "attribution.json" in W.MOUNT_FILES)
    check("the copy-effect set (C50): no contains_char or contains_word item", not {t for t in v["copy_effect_set"]["tasks"]} & set(Z.YES_NO))
    ce = json.loads((board / "neurons_topk" / "copy_effect.json").read_text())
    gained = [r for r in ce["rows"].values() if r["gained"] > 0]
    check("A2: known answer, the planted table neurons rank first by copy effect and no other neuron gains an item",
          gained and all(r["neuron"] < TABLE_NEURONS for r in gained) and ce["rows"][ce["ranking"][0]]["neuron"] < TABLE_NEURONS and len(ce["rows"]) == len(ce["candidates"]))
    y30 = v["A2_copy_effect"]["Y30"]
    check("A2 (C61): both rankings are kept, by gained − lost and by mean margin change; Y30 is read only with at least 50 nonzero scores, else not "
          "decidable at this size with the count, the margin ranking's overlap recorded beside it", len(ce["ranking_margin"]) == len(ce["ranking"])
          and all("margin_change_mean" in r and "margin_rose" in r for r in ce["rows"].values())
          and ((y30["candidates_with_nonzero_score"] < 50 and y30["outcome"] == "not decidable at this size" and v["A2_copy_effect"]["overlap_top50_with_delta_norm"] is None
                and y30["neuron_map_ranking"] == "ranking_margin")
               or (y30["candidates_with_nonzero_score"] >= 50 and 0 <= v["A2_copy_effect"]["overlap_top50_with_delta_norm"] <= 50))
          and 0 <= y30["overlap_top50_by_margin_with_delta_norm"] <= 50, y30)
    check("A2 (stage A review N5): the record names the branch that ran, the contrast list, since attribution was not offered", v["A2_copy_effect"]["second_source"] == "contrast")
    nj = json.loads((board / "neurons_topk" / "neurons.json").read_text())
    check("the neuron map's chosen list is the copy-effect ranking Y30's read names (C61), the ‖Δ(n)‖ list kept as the comparison",
          [f"L{r['layer']}N{r['neuron']}" for r in nj["chosen"]] == ce[ce["Y30"]["neuron_map_ranking"]][:300]
          and nj["comparison_by_delta_norm"] and len(nj["uniform_comparison"]) == 50)
    g = v["A3_position_graft"]
    check("A3: on the model met, no row equals S and S patched into the working S equals S, by bytes and every gold probability",
          g["check"]["no_row_equals_S"] == 1.0 and g["check"]["patch_S_into_S_equals_S"] == 1.0 and g["check"]["tolerance"] == 1e-5)
    check("A3 (stage A review C3): the check reads 6 items per task (72 on the 12 tasks' published items) and records the cached steps' row positions; the fake "
          "answers from a table, so every row against the swap and the row positions fall below 1.0 and are recorded, not stopped",
          g["check"]["items"] == sum(min(6, k) for k in Counter(x["task"] for x in I.load_set(pathlib.Path(os.environ["BG_FAKE_BANK"]) / "published.jsonl")).values())
          and "row_positions" in g["check"] and "real core" in g["check"]["stop_rule"])
    check("A3: both spans read on the published items, each with its realized change", all(g[k]["n"] == n_pub and "realized" in g[k] for k in ("answer", "instruction")))
    o17 = v["O17_body_split"]
    s_state, f_state = M.state_of(load("stage1_1b")), M.state_of(load("final_1b"))
    union = set(o17["attention"]["tensors"]) | set(o17["mlp"]["tensors"])
    check("O17 (C62): after A3; the two sets disjoint, each listed with its entry count, none left over on this fake, and together they are the body "
          "swap by hash", v["written_in_order"].index("O17_body_split") == v["written_in_order"].index("A3_position_graft") + 1
          and not set(o17["attention"]["tensors"]) & set(o17["mlp"]["tensors"]) and o17["Y42"]["left"] == []
          and o17["mlp"]["entries"] == sum(s_state[k].numel() for k in o17["mlp"]["tensors"])
          and M.state_root({k: (f_state[k] if k in union else s_state[k]) for k in s_state}) == M.state_root(M.compose(s_state, f_state, ["body"])),
          {k: o17[k]["tensor_count"] for k in ("attention", "mlp")})
    check("O17: known answer, this fake's body skill sits only in MLP tensors (the gate rows of its table): the MLP-only swap gains items, the "
          "attention-only swap changes no output; both read on the published items with the per-task table and the realized change, Y42 in the record",
          o17["mlp"]["G"] > 0 and o17["attention"]["G"] == 0 and o17["attention"]["changed"] == 0
          and all(o17[w]["n"] == n_pub and "realized" in o17[w] and set(o17[w]["tasks"]) == set(o17[w]["G_tasks"]) for w in ("attention", "mlp"))
          and o17["Y42"]["prediction"] == round1.Y42 and o17["Y42"]["outcome"] in ("holds", "refuted", "neither: between its lines"),
          {w: (o17[w]["C"], o17[w]["G"]) for w in ("attention", "mlp")})
    whole_names, this = set(o17["whole_body"]["tensors"]), o17["Y42"]["this_job"]
    check("O17 (fifth review U1): the whole-body read in the same job equals the two sets applied together by hash; on this fake, whose body skill sits in "
          "MLP tensors, it reads as the MLP-only swap, so the halves' gain fractions are 0 and 1 and their sum equals the whole's gain; this job's S and "
          "whole-body C and the whole-body C's distance from look2's 42.3 are recorded",
          M.state_root({k: (f_state[k] if k in whole_names else s_state[k]) for k in s_state}) == M.state_root({k: (f_state[k] if k in union else s_state[k]) for k in s_state})
          and o17["whole_body"]["tensor_count"] == len(union) and o17["whole_body"]["C"] == o17["mlp"]["C"] and o17["whole_body"]["n"] == n_pub
          and this["gain_fraction_of_whole"] == {"attention": 0.0, "mlp": 1.0} and this["sum_of_halves_G"] == this["whole_body_G"]
          and abs(this["whole_body_C_minus_look2"] - (o17["whole_body"]["C"] - round1.LOOK2_BODY_C)) < 1e-12 and abs(this["S_C"] - o17["attention"]["C"]) < 1e-9, this)
    fit = v["A4_scaling_fit"]
    k = min(300, layer_count(shapes) * I_SIZE // 2)
    check("A4: one multiplier per down column for the top and the random neurons, stored", len(fit["fit_top"]["multipliers"]) == len(fit["fit_random"]["multipliers"]) == k
          and fit["fit_top"]["learned_numbers"] == k and fit["fit_top"]["stored_numbers"] == k * H_SIZE)
    check("A4: the random fit dosed to the top fit's realized change", {"alpha", "counts"} <= set(fit["random"]) and "random_unscaled" in fit)
    d = v["A5_direction"]
    check("A5: the mean F − S direction at layer 8, F under S's mask, against a random one of the same norm, dosed", d["direction"]["norm"] > 0 and d["direction"]["donor_mask"] == "host"
          and abs(d["random_unscaled"]["norm"] - d["direction"]["norm"]) < 1e-4 and "alpha" in d["random"])
    check("A5 (stage A review C6): the BOS row is left out of the mean, its F − S norm recorded beside the rows used", "after the BOS row" in d["direction"]["rows_used"]
          and d["direction"]["bos_row_norm_mean"] >= 0 and d["direction"]["used_rows_norm_mean"] > 0)
    gr = v["A6_gate_rows"]
    check("A6: known answer, the planted neurons' activations are zero under the gate-row ablation and not on F", gr["check"]["pass"])
    check("A6: gate rows, down columns and dosed random down columns, each against F", all(gr[x]["realized"]["base"] == "F" for x in ("gate", "down", "random_down_unscaled")))
    ks = v["A13_keystone"]
    check("A13: one list per family and their intersection", len(ks["lists"]) == 6 and ks["summary"]["count"] == len(ks["keystones"]))
    counts = v["A13_keystone_counts"]
    entries = {r["id"] for r in W.entries(board_a) if not r["reference"]}
    check("A13: a keystone count for every random set of stage A and every entry with a support", set(counts["random_sets"]) >= {"dare.random_0.001", "scaling_fit.random", "gate_rows.random_down"}
          and set(counts["entries"]) == entries and all(0 <= c <= counts["keystones"] for c in counts["entries"].values()))
    o = v["O1_O2"]
    last = layer_count(shapes) - 1
    check("O1, O2: S with F's body and decoder on published; ends, ends with decoder, first four layers on dev", {"body+decoder", f"0_{last}", f"0_{last}+decoder", "0_3"} <= set(o))
    lm = json.loads((board / "layer_map.json").read_text())
    check("the layer map holds opening O2's entries and the last-4 entry beside them", set(lm["extra"]) == {f"0_{last}", f"0_{last}+decoder", "0_3", "last_4_for_comparison"})
    check("the swap map holds opening O1's entry", "body+decoder" in json.loads((board / "swap_map.json").read_text()))
    line = v["A16_layer_line"]
    check("A16: a Spearman across the layers from the layer map", len(line["relative_change"]) == len(line["single_layer_G"]) == layer_count(shapes) and -1 <= line["spearman"] <= 1)


def forward_rows(job, items: list) -> dict:
    """S's and F's `decode` rows on `items` as this fake's own forward writes them, read off `_decide`'s plain forwards, with an S built
    to be consistent with them: S's first error j is the first answer position past the gold's leading space (from 0 on a gold with no
    space) where S's forward picks another byte than gold, and S is right where there is none (then j is C49's byte). Each model's row
    holds gold[:j], then its pick at j (all of gold for a right S), the gold byte's probability at every position up to j from
    `_decide` at j, and that parse's boundaries. The fake's `generate` answers from a table, not its forward, so rows from it would not
    meet `_decide`; these give the deciding-row check its known answer, written as the job's own rows by `test_stage_a`."""
    from infra.pg import bytegraft_lib as lib
    out = {"S": [], "F": []}
    for x in items:
        gold = x["gold"].encode("utf-8")
        start, L = lib._c49(x) if x["gold"].startswith(" ") else 0, len(gold)
        xs, _, lg = lib._decide(lib.model("S"), x, L - 1)
        C = xs.shape[1] - (L - 1)
        fe = next((i for i in range(start, L) if lib._first_byte(lg[C - 1 + i])["id"] != gold[i] + Z.OFFSET), None)
        j = lib._c49(x) if fe is None else fe
        for name in ("S", "F"):
            right = name == "S" and fe is None
            ids, mask, logits = lib._decide(lib.model(name), x, L - 1 if right else j)
            Cx = ids.shape[1] - ((L - 1) if right else j)
            upto = L if right else j + 1
            probs = [float(lib._fold(logits[Cx - 1 + i])[gold[i] + Z.OFFSET].exp()) for i in range(upto)]
            pick = lib._first_byte(logits[Cx - 1 + j])["id"]
            gen = gold if right else gold[:j] + (bytes([pick - Z.OFFSET]) if pick >= Z.OFFSET else b"")
            stop = "L" if right or pick >= Z.OFFSET else ("eos" if pick == Z.BOS else f"special:{pick}")
            out[name].append({"id": x["id"], "task": x["task"], "prompt": x["context"].encode("utf-8"), "gold": gold, "generated": gen, "stop": stop,
                              "boundaries": mask[0].nonzero().squeeze(1).tolist(), "gold_prob": probs, "gold_rank": [1] * len(probs),
                              "gen_prob": probs, "first_error": None if right else (j if name == "S" else Z.first_error(gen, gold)), "correct": right})
    return out


def fake_twin(root: pathlib.Path, job) -> pathlib.Path:
    """`look2`'s stored rows for the whole run's `--twin`, which round 1 now only compares with its own rows and records (review of
    2026-11-09, C1): `forward_rows` on the published items."""
    round1 = importlib.import_module("infra.aws_pg.jobs.bytegraft_round1")
    folder = root / "twin"
    folder.mkdir(exist_ok=True)
    for name, rows in forward_rows(job, round1.published_1200(job)).items():
        J.write_rows(rows, folder / f"twin_{name}_decode.parquet")
    return folder


def test_stage_a(job, twin: pathlib.Path):
    """Known answers of stage A's new reads that need no whole run (SPEC v2.6 §8, the known-answer rule), on the unit job's fake."""
    from infra.pg import bytegraft_lib as lib
    round1 = importlib.import_module("infra.aws_pg.jobs.bytegraft_round1")
    loop = importlib.import_module("infra.pg.bytegraft_loop")
    ED = importlib.import_module("infra.aws_pg.jobs.bytegraft_editor")
    s, f, shapes = job.s, job.f, job.shapes
    norm = round1.NORM_KEY

    pairs = {(30.0, 40.0): 3, (12.0, 40.0): 1, (30.0, 10.0): 1}
    check("C48: the worker count at three (free GPU GB, free host GB) pairs: 3 when both allow more, 1 when the GPU allows one, 1 when the host allows none",
          {k: round1.workers_for(*k) for k in pairs} == pairs, {k: round1.workers_for(*k) for k in pairs})
    check("C48: MemAvailable of /proc/meminfo in GB", round1.host_available_gb("MemTotal:       65011712 kB\nMemFree:  1024 kB\nMemAvailable:   52428800 kB\n") == 50.0)

    up, dtype = round1.one_ulp(s)
    check("A1: one float32 ulp up on every entry of model.norm, nothing else", dtype == "torch.float32" and bool((up[norm] > s[norm]).all())
          and torch.equal(up[norm], torch.nextafter(s[norm], torch.full_like(s[norm], float("inf")))) and all(up[k] is s[k] for k in s if k != norm))
    same, _ = round1.one_ulp(s, on=False)
    check("A1: the zero perturbation is S", all(same[k] is s[k] for k in s))
    w = torch.tensor([-1.0, -0.0, 0.0, 1e-3, 3.0]).to(torch.bfloat16)
    up16, dtype16 = round1.one_ulp({norm: w})
    bits, bits_up = w.view(torch.int16).int(), up16[norm].view(torch.int16).int()
    check("A1: a bfloat16 norm takes one bfloat16 step up, and says so", dtype16 == "torch.bfloat16" and bool((up16[norm].float() > w.float()).all())
          and bool((bits_up[3:] - bits[3:] == 1).all()) and float(up16[norm][2]) > 0)
    items = job.dev[:12]
    base = [Z.decode_both(lib._use(s), job.tok, x) for x in items]
    zero = round1.ulp_read(job, {"dev": (items, base, False)}, on=False, name="ulp_zero")
    check("A1: known answer, with a zero perturbation no output changes", zero["dev"]["changed"] == 0 and zero["state"]["entries_changed"] == 0 and zero["dev"]["G"] == 0.0)
    check("A1: the read's state carries its realized change, zero for S", zero["state"]["realized"]["total"] == 0.0 and zero["state"]["realized"]["item_set"])

    mlp_f = {k: (f[k] if M.NEURON_KEY.match(k) else s[k]) for k in s}
    check("A17: known answer, fraction 1.0 is S with F's MLP tensors by hash (F itself where F − S lies in the MLP, the lib's check; this fake's F moves every tensor)",
          M.state_root(lib.sparse_sample(1.0, 0)) == M.state_root(mlp_f) != M.state_root(f))
    order = round1.neuron_order(s, f)
    top = [(layer, n) for _, layer, n in order[:3]]
    copied = round1.with_neurons(s, f, top)
    check("with_neurons: at scale 1 the donor's slices, by hash of the neurons' tensors", W.neurons_of(s, copied) == set(top)
          and all(torch.equal(copied[A.BODY_NEURON.format(layer, "gate_proj")][n], f[A.BODY_NEURON.format(layer, "gate_proj")][n]) for layer, n in top))
    half = round1.with_neurons(s, f, top, 0.5)
    layer, n = top[0]
    name = A.BODY_NEURON.format(layer, "down_proj")
    check("with_neurons: at scale 0.5 the midpoint", torch.allclose(half[name][:, n], (s[name][:, n] + f[name][:, n]) / 2, atol=1e-6))
    rand = round1.random_neurons(order, 5, 1, exclude=top)
    check("random_neurons: fixed by seed, outside the excluded set", rand == round1.random_neurons(order, 5, 1, exclude=top) and not set(rand) & set(top))
    raises("random_neurons: more than the pool holds", ValueError, lambda: round1.random_neurons(order, len(order), 1, exclude=top))
    fair, draw = round1.fair_random(order, 5, 1, [rand[0]], exclude=top)
    check("fair_random (stage A review C5): a first draw holding a keystone is drawn again with the next seed, until it holds none",
          draw["draws"] >= 2 and draw["keystones"] == 0 and rand[0] not in fair and fair == round1.random_neurons(order, 5, draw["seed"], exclude=top))
    clean, first = round1.fair_random(order, 5, 1, [], exclude=top)
    check("fair_random: with no keystone the first draw stands", clean == rand and first == {"draws": 1, "seed": 1, "keystones": 0})
    pool = [(layer, n) for _, layer, n in order if (layer, n) not in set(top)]
    full, held_all = round1.fair_random(order, 5, 1, pool, exclude=top)
    check("registered failing input: when every neuron is a keystone, 10 draws, the last stands and is recorded with its 5 keystones",
          held_all == {"draws": round1.KEYSTONE_DRAWS, "seed": 1 + round1.KEYSTONE_DRAWS - 1, "keystones": 5})

    ids72 = [f"p{i}" for i in range(72)]

    def rec(values: dict) -> dict:
        return {"per_item": values, "total": sum(values.values()) / len(values) if values else None, "parse_differs": 72 - len(values)}
    lin = round1.dose_match(lambda a: rec({i: 2.0 * a for i in ids72}), rec({i: 3.0 for i in ids72}))
    check("dose_match: a linear change is matched, α above 1 allowed", lin["matched"] and abs(lin["alpha"] - 1.5) < 1e-9 and len(lin["passes"]) == 2 and lin["items_both"] == 72)
    flat = round1.dose_match(lambda a: rec({i: min(a, 1.0) for i in ids72}), rec({i: 5.0 for i in ids72}))
    check("dose_match: a change that cannot reach the target is recorded as not matched", not flat["matched"] and flat["realized"] is None)
    curve = round1.dose_match(lambda a: rec({i: a ** 3 for i in ids72}), rec({i: 0.5 for i in ids72}))
    check("dose_match: a steep response the first-order step overshoots is matched by interpolation within the bracket", curve["matched"]
          and abs(curve["alpha"] ** 3 / 0.5 - 1) <= round1.DOSE_TOL, curve["passes"])
    raises("dose_match: a comparison that moves nothing", ValueError, lambda: round1.dose_match(lambda a: rec({i: 0.0 for i in ids72}), rec({i: 1.0 for i in ids72})))
    raises("dose_match: a target with no same-parse item", ValueError, lambda: round1.dose_match(lambda a: rec({i: 1.0 for i in ids72}), rec({})))
    none_both = round1.dose_match(lambda a: rec({f"q{i}": 1.0 for i in range(72)}), rec({i: 1.0 for i in ids72}))
    check("dose_match (review U3): no item keeps the parse on both sides: not matched, with the reason, and the job goes on",
          not none_both["matched"] and none_both["reason"] == "no_item_keeps_both_parses" and none_both["items_both"] == 0 and none_both["alpha"] == 1.0)
    patch_items = {i: (10.0 if n < 5 else 1.0) for n, i in enumerate(ids72)}
    kept = round1.dose_match(lambda a: rec({i: a for i in ids72[5:]}), rec(patch_items))
    check("dose_match (stage A review C4): when the comparison drops 5 of 72 items the patch moves most, both sides average over the 67 both keep: α 1",
          kept["matched"] and abs(kept["alpha"] - 1.0) < 1e-9 and kept["items_both"] == 67 and kept["target"] == 1.0, kept["passes"])
    check("registered failing input: matched to the patch's own 72-item mean, the dose would be 1.625",
          abs(round1.dose_match(lambda a: rec({i: a for i in ids72}), rec(patch_items))["alpha"] - (50 + 67) / 72) < 1e-9)
    tf_rows = [{"correct": c, "gold": b"x", "stop": "L", "task": "spell", "tf_stable": st} for c, st in ((True, True), (False, False))]
    check("results-table fields (stage A review N4): decode_tf totals give C over the stable items and the unstable count; decode totals give neither",
          J.stable_fields(Z.totals(tf_rows)) == {"C_stable_dev": 100.0, "unstable_dev": 1}
          and J.stable_fields(Z.totals([{"correct": True, "gold": b"x", "stop": "L", "task": "spell"}])) == {})

    check("spearman: identical, reversed, ties by average rank", abs(round1.spearman([1, 2, 3], [1, 2, 3]) - 1) < 1e-12 and abs(round1.spearman([1, 2, 3], [3, 2, 1]) + 1) < 1e-12
          and abs(round1.spearman([1, 1, 2, 3], [5, 5, 6, 7]) - 1) < 1e-12)
    lists = [[[0, 1], [2, 3], [4, 5]]] * 6
    check("A13: known answer, the intersection of identical lists is the list", round1.intersect(lists) == lists[0])
    check("A13: the intersection with a disjoint list is empty", round1.intersect([[[0, 1]], [[2, 3]]]) == [])
    zeroed = round1.zero_slice(f, top, "gate_proj")
    check("zero_slice: the gate rows of the named neurons are zero, F's tensors untouched", all(float(zeroed[A.BODY_NEURON.format(layer, "gate_proj")][n].abs().max()) == 0 for layer, n in top)
          and all(float(f[A.BODY_NEURON.format(layer, "gate_proj")][n].abs().max()) > 0 for layer, n in top))

    n_layers = layer_count(shapes)
    cols = {A.BODY_NEURON.format(n_layers - 1, "down_proj"): [0, 1, 2, 3]}
    rows_c = lib._fit_rows("d_c", B.cute_style_row)[:2]
    cfg = {"steps": 10, "batch_c": 2, "w_kl": 0.0, "w_ce": 1.0, "w_anchor": 0.0, "lr": 1e-2, "warmup": 0.0, "seed": 1}

    def loss(model) -> float:
        terms: dict = {}
        with torch.no_grad():
            logits, ids, mask = B.forward(model, [r["ids"] for r in rows_c])
            B.skill_loss(rows_c, None, {**B.DEFAULTS, "w_kl": 0.0, "w_ce": 1.0}, terms)(logits, ids, mask)
        return terms["ce"]
    model = load("stage1_1b")
    before = loss(model)
    rec = B.scale_fit(model, cols, {"F": lib.model("F"), "S": lib.model("S")}, rows_c, [], cfg)
    after = loss(model)
    mults = rec["multipliers"][next(iter(cols))]
    check("A4: known answer, the scaling fit on planted neurons lowers its loss and moves the multipliers from 1", after < before and any(abs(m - 1) > 1e-4 for m in mults), (before, after, mults))
    moved = W.neurons_of(s, M.state_of(model))
    check("A4: only the chosen down columns moved, each a multiple of S's", moved == {(n_layers - 1, i) for i in range(4)}
          and torch.allclose(M.state_of(model)[next(iter(cols))][:, 0], s[next(iter(cols))][:, 0] * mults[0], atol=1e-6))
    still = load("stage1_1b")
    rec0 = B.scale_fit(still, cols, {"F": lib.model("F"), "S": lib.model("S")}, rows_c, [], {**cfg, "lr": 0.0})
    check("A4: registered failing input, LR 0 keeps every multiplier at 1 and the state at S", all(m == 1.0 for m in rec0["multipliers"][next(iter(cols))]) and M.state_root(M.state_of(still)) == M.state_root(s))
    raises("A4: a column outside the down projections", ValueError, lambda: B.scale_fit(still, {A.BODY_NEURON.format(0, "gate_proj"): [0]}, {}, rows_c, [], cfg))

    # The deciding-row check (C1, C53): `_decide` against the job's own bases rows, here the fake forward's rows with a consistent S
    job.a.twin = str(twin)
    pub = round1.published_1200(job)
    rows = {name: pd.read_parquet(twin / f"twin_{name}_decode.parquet").to_dict("records") for name in ("S", "F")}
    bases = round1.folder_of(job, "bases")
    bases.mkdir(parents=True, exist_ok=True)

    def as_bases(changed: dict) -> None:
        for name, rs in changed.items():
            J.write_rows(rs, bases / f"items_bases.{name}.parquet")
    as_bases(rows)
    held_first, table_core = dict(lib._S_FIRST), lib.core.answers_from_table
    lib._S_FIRST.clear()
    lib.known_s_rows(rows["S"])
    lib.core.answers_from_table = False          # the rows here come from the forward, so a mismatch stops the job, as on Bolmo
    good = round1.deciding_row_check(job, pub)
    spaced = [x for x in pub if x["gold"].startswith(" ")]
    s_by = {r["id"]: r for r in rows["S"]}
    j_here = {x["id"]: (int(s_by[x["id"]]["first_error"]) if s_by[x["id"]]["first_error"] == s_by[x["id"]]["first_error"] and s_by[x["id"]]["first_error"] is not None
                        else lib._c49(x)) for x in pub}
    check("deciding-row check (C1, C53): against the job's own rows made from the fake's forward the outcome is equal, no invariant violation, "
          "every item compared at its deciding offset, the job goes on",
          good["outcome"]["outcome"] == "equal" and good["invariant"]["violations"] == 0 and good["S"]["compared"] == good["F"]["compared"] == len(pub)
          and good["S"]["deciding_offsets"] == dict(Counter(str(j) for j in j_here.values())) and not good["stops_job"]
          and good["compared_with"] == "this job's bases rows" and set(good["outcome"]["passes"]) <= {"1", "2", "3"}, (good["outcome"], good["invariant"]))
    check("deciding-row check: the per-item records hold |dlogp|, the top-two margin, each bit with its margin, and the passes `_decide` took",
          all({"dlogp", "top_two_margin", "bits", "passes"} <= set(r) for r in I.read_jsonl(job.root / good["records"])))
    look = round1.look2_comparison(job, pub)
    ieee = round1.rounding_diagnostic(job, pub)
    check("the look2 comparison (C1) is a recorded comparison here equal to the job's own, and the ieee diagnostic ran in its child on S alone (U1)",
          look["S"]["first_error_differs"] == 0 and look["F"]["byte_at_j_differs"] == 0 and look["S"]["missing_in_look2"] == 0
          and ieee["ieee"]["TRITON_F32_DEFAULT"] == "ieee" and ieee["decides"] == "nothing" and ieee["ieee"]["items"] > 0 and ieee["ieee"]["models_loaded"] == ["S"], look)
    short = job.work / "twin_short"
    short.mkdir(exist_ok=True)
    for name in ("S", "F"):
        J.write_rows([r for r in rows[name] if r["id"] != pub[0]["id"]], short / f"twin_{name}_decode.parquet")
    job.a.twin = str(short)
    gone = round1.look2_comparison(job, pub)
    job.a.twin = str(twin)
    check("the look2 comparison (N6): an item look2's rows lack is counted, not raised", gone["S"]["missing_in_look2"] == gone["F"]["missing_in_look2"] == 1
          and gone["S"]["missing_in_look2_ids"] == [pub[0]["id"]], gone["S"])

    def bits_here(name: str) -> dict:
        """Y36's counts made here, apart from the job's code: the fake's predictor on the prompt plus " " at its last prompt byte,
        against the job's row's boundary there, the forced step's class, on the spaced items whose input holds the space (j* ≥ 1)."""
        stored = {r["id"]: {int(b) for b in r["boundaries"]} for r in rows[name]}
        m, same, differ = lib.model(name), 0, []
        for x in spaced:
            if j_here[x["id"]] < 1:
                continue
            ids = torch.tensor([Z.prompt_ids(job.tok, x["context"] + " ")])
            c1 = ids.shape[1] - 2
            if bool(Z.predictor_mask(m, ids)[0, c1]) == (c1 in stored[x["id"]]):
                same += 1
            else:
                differ.append(x["id"])
        return {"read": same + len(differ), "same": same, "differs": len(differ), "differs_ids": differ[:20]}
    want_bits = {name: bits_here(name) for name in ("S", "F")}
    got_bits = good["predictor_bit_at_C1"]
    check("deciding-row check (Y36): predictor_bit_at_C1 for S and F equals the count made here from the fake's predictor, on every spaced item read",
          {k: got_bits[k] for k in ("S", "F")} == want_bits and want_bits["S"]["read"] == want_bits["F"]["read"] == len(spaced) > 0
          and got_bits["prediction"] == round1.Y36, (got_bits, want_bits))
    room = [x["id"] for x in spaced if bool(Z.predictor_mask(lib.model("S"), torch.tensor([Z.prompt_ids(job.tok, x["context"] + " ")]))[0, -2])
            != bool(Z.predictor_mask(lib.model("S"), torch.tensor([Z.prompt_ids(job.tok, x["context"] + " ")]))[0, -3])]
    good_bit = round1.predictor_bit
    round1.predictor_bit = lambda m, ids, at: good_bit(m, ids, at - 1)
    shifted = round1.deciding_row_check(job, pub)["predictor_bit_at_C1"]
    round1.predictor_bit = good_bit
    check("deciding-row check (Y36, review N3): registered failing input, a record that counts the predictor's bit at C-2 differs from the count made "
          "here, on prompts where the two bits differ", room and {k: shifted[k] for k in ("S", "F")} != want_bits, (len(room), shifted["S"]))

    def stops(changed: dict, name: str, pick=None):
        as_bases(changed)
        good_deciding = lib._deciding
        if pick is not None:
            lib._deciding = pick
        try:
            job.write_json("stage_a.json", {"v26": {"empty_patch_floor": {"break_dev": 0.0}}})
            raises(f"deciding-row check (C53): registered failing input, {name}, stops the job", RuntimeError, lambda: round1.deciding_row_check(job, pub))
        finally:
            lib._deciding = good_deciding
        as_bases(rows)
    noisy = {n: [{**r, "gold_prob": list(r["gold_prob"][:-1]) + [r["gold_prob"][-1] * math.exp(0.5)]} for r in rs] for n, rs in rows.items()}
    stops(noisy, "noise of 0.5 in log p at j*")
    off_by_one = {n: [{**r, "gold_prob": list(r["gold_prob"][:-1]) + [min(1.0, r["gold_prob"][-2] if len(r["gold_prob"]) > 1 else r["gold_prob"][-1] * 3)]} for r in rs]
                  for n, rs in rows.items()}
    stops(off_by_one, "the probability of a row one position off")
    recs = I.read_jsonl(job.root / good["records"])
    top_bit = max(((r["id"], r["model"], b["t"], b["margin"]) for r in recs for b in r["bits"]), key=lambda v: v[3])
    flipped = {n: [{**r, "boundaries": sorted(set(int(b) for b in r["boundaries"]) ^ {top_bit[2]})} if (r["id"], n) == (top_bit[0], top_bit[1]) else r for r in rs]
               for n, rs in rows.items()}
    check("the flipped bit sits at a large two-class margin", top_bit[3] > round1.MARGIN_LINE, top_bit)
    stops(flipped, f"one flipped bit at two-class margin {top_bit[3]:.2f}")
    written = json.loads(job.round_file("deciding_row_mismatch.json").read_text())
    check("deciding-row check: the mismatching id is written out", top_bit[0] in written["ids"] and written["outcome"] == "differs", written)
    # j* one byte early is the core dry run's failing input of the invariant (`test_deciding_row_late`): on this fake S's forward
    # rarely writes even the leading space, so the byte before j* is one S does not write and the invariant has no room here.
    inv = round1.rounding_outcome([{"id": "x", "dp": 0.0, "dlogp": 0.0, "byte_equal": True, "top_two_margin": 2.0, "bits": [], "passes": 2}])
    check("the rule on one equal record reads equal", inv["outcome"] == "equal")
    many = [{"id": f"{t}:{i}", "task": t} for t in I.TASKS for i in range(10)]
    drawn = round1.per_task_draw(many)
    check("N2 (review of 2026-11-09): 5 items per task by the fixed seed, the same draw twice, in the order given; the first 50 hold 5 tasks only",
          Counter(x["task"] for x in drawn) == {t: 5 for t in I.TASKS} and drawn == round1.per_task_draw(many)
          and [m["id"] for m in many if m in drawn] == [x["id"] for x in drawn] and len({x["task"] for x in many[:50]}) == 5, Counter(x["task"] for x in drawn))
    lib._S_FIRST.clear()
    lib._S_FIRST.update(held_first)
    lib.core.answers_from_table = table_core
    for f in bases.glob("items_bases.*.parquet"):
        f.unlink()
    job.round_file("stage_a.json").unlink()
    job.a.twin = None

    # SPEC C53's rule on records built here: the review's arithmetic, the margin line, and the two quantile lines
    def rec_(i, p, delta, byte_eq=True, top=2.0, bits=()):
        return {"id": f"r{i}", "dp": abs(p * math.exp(delta) - p), "dlogp": abs(delta), "byte_equal": byte_eq, "top_two_margin": top,
                "bits": [{"t": 0, "decide": a, "row": b, "margin": mg} for a, b, mg in bits], "passes": 2}
    tiny = round1.rounding_outcome([rec_(i, 0.164, 1e-3) for i in range(100)])
    check("C53: at p = 0.164 a logit noise of 1e-3 moves p by 1.6e-4, over 1e-4: equal within float rounding, not equal (the review's arithmetic)",
          tiny["outcome"] == "equal within float rounding" and abs(0.164 * (1 - 0.164) * 7.3e-4 - 1.0e-4) < 1e-6, tiny)
    check("C53: noise of 0.5 differs", round1.rounding_outcome([rec_(i, 0.164, 0.5) for i in range(100)])["outcome"] == "differs")
    check("C53: a byte that disagrees at top-two margin 0.05 is allowed, at 0.5 it differs",
          round1.rounding_outcome([rec_(0, 0.5, 0.0, False, 0.05)] + [rec_(i, 0.5, 0.0) for i in range(1, 50)])["outcome"] == "equal within float rounding"
          and round1.rounding_outcome([rec_(0, 0.5, 0.0, False, 0.5)] + [rec_(i, 0.5, 0.0) for i in range(1, 50)])["outcome"] == "differs")
    check("C53: a bit that disagrees at two-class margin 0.05 is allowed, at 0.5 it differs",
          round1.rounding_outcome([rec_(0, 0.5, 0.0, bits=[(True, False, 0.05)])] + [rec_(i, 0.5, 0.0) for i in range(1, 50)])["outcome"] == "equal within float rounding"
          and round1.rounding_outcome([rec_(0, 0.5, 0.0, bits=[(True, False, 0.5)])] + [rec_(i, 0.5, 0.0) for i in range(1, 50)])["outcome"] == "differs")
    many_tied = [rec_(i, 0.5, 0.0, bits=[(True, False, 0.01)]) for i in range(4)] + [rec_(i, 0.5, 0.0) for i in range(4, 50)]
    check("C56 with the review's count (U2): tied reads count as rounding only up to max(3, 0.25% of the reads); 4 tied of 50 differ, 3 of 50 do not",
          round1.rounding_outcome(many_tied)["outcome"] == "differs" and round1.rounding_outcome(many_tied[1:])["outcome"] == "equal within float rounding"
          and round1.rounding_outcome(many_tied)["tied_limit"] == 3)
    check("C56 (U2): with no read left whose bits all agree the outcome is differs",
          round1.rounding_outcome([rec_(0, 0.5, 0.0, bits=[(True, False, 0.05)])])["outcome"] == "differs")
    tied = round1.rounding_outcome([rec_(0, 0.5, 3.0, False, 2.0, bits=[(True, False, 4.1e-5)])] + [rec_(i, 0.5, 0.0) for i in range(1, 50)])
    check("C56: a read whose bit disagrees at a tie (margin 4.1e-5) is 'parse differs at a tied bit', its id listed and its byte and |dlogp| left out: "
          "equal within float rounding (as published:sub_char:010028 in r1a_2)", tied["outcome"] == "equal within float rounding"
          and tied["parse_differs_at_tied_bit_ids"] == ["r0"] and tied["dlogp_quantiles_50_90_99_max"]["max"] == 0.0 and tied["items_bits_agree"] == 49, tied)
    check("C56: registered failing input, the same read with its bit flipped at margin 0.5 differs",
          round1.rounding_outcome([rec_(0, 0.5, 3.0, False, 2.0, bits=[(True, False, 0.5)])] + [rec_(i, 0.5, 0.0) for i in range(1, 50)])["outcome"] == "differs")
    check("C53: a 99th percentile over 0.05 differs although the median is small",
          round1.rounding_outcome([rec_(i, 0.5, 0.0) for i in range(95)] + [rec_(i, 0.5, 0.2) for i in range(95, 100)])["outcome"] == "differs")

    reads = lambda *xs: [{"item": f"i{k}", "above_spread": a, "spearman": r, "neurons": 8192} for k, (a, r) in enumerate(xs)]   # noqa: E731
    v = round1.a18_outcome(reads((150, 0.95), (250, 0.8)))
    check("A18 (C50): an item with fewer than 200 neurons above the spread cannot decide; the next one with 250 at Spearman 0.8 offers attribution",
          v["decided_by"] == "i1" and v["attribution_offered"] and v["outcome"] == "pass" and v["attribution_spearman"] == 0.8)
    check("A18: the floors hold, 200 neurons at Spearman 0.7 offer it", round1.a18_outcome(reads((200, 0.7)))["attribution_offered"])
    check("A18: registered failing input, Spearman 0.69 over 250 neurons does not offer it", round1.a18_outcome(reads((250, 0.69)))["outcome"] == "fail"
          and not round1.a18_outcome(reads((250, 0.69)))["attribution_offered"])
    none = round1.a18_outcome(reads((199, 0.99), (10, None), (150, 0.9)))
    check("A18: registered failing input, three items under 200 read not decidable at this size, with the counts as the lesson line",
          none["outcome"] == "not decidable at this size" and not none["attribution_offered"] and none["attribution_spearman"] is None
          and "[199, 10, 150]" in none["lesson"] and none["decided_by"] is None)

    ok_a3 = {"every_row_equals_body_swap": 1.0, "no_row_equals_S": 1.0, "patch_S_into_S_equals_S": 1.0, "row_positions": {"outcome": "equal within float rounding"}}
    check("A3's check (stage A review C3): every share 1.0 lets the position graft read", round1.a3_failed(ok_a3) == [])
    check("A3's check: registered failing inputs, a share of 71/72, and row positions with no comparable item, are named",
          round1.a3_failed({**ok_a3, "no_row_equals_S": 71 / 72}) == ["no_row_equals_S"] and round1.a3_failed({**ok_a3, "row_positions": None}) == ["row_positions"]
          and round1.a3_failed({**ok_a3, "row_positions": {"outcome": "differs"}}) == ["row_positions"])
    s_row = {"generated": b" a b", "gold_prob": [0.99, 0.6, 0.7]}
    check("A3's check: one read is the same bytes and every gold probability within 1e-5; 2e-5 off is another read",
          round1.same_read({**s_row, "gold_prob": [0.99, 0.600005, 0.7]}, s_row) and not round1.same_read({**s_row, "gold_prob": [0.99, 0.60002, 0.7]}, s_row)
          and not round1.same_read({**s_row, "generated": b" a c"}, s_row))

    (job.root / "attribution.json").write_text(json.dumps({"attribution_offered": True, "attribution_spearman": 0.9, "offered_from_layer": 0}))
    branch = round1.copy_map(job, job.dev[:2], True)
    rec_ce = json.loads((job.root / "neurons_topk" / "copy_effect.json").read_text())
    check("A2 (stage A review N5): the attribution branch of the copy-effect map runs on a recorded check, its second list from attribution, named in the record",
          branch["second_source"] == "attribution" and {c["source"] for c in rec_ce["candidates"]} == {"delta_norm", "attribution"}
          and lib.cfg["attribution_check"]["attribution_spearman"] == 0.9)
    lib.cfg.pop("attribution_check")
    shutil.rmtree(job.root / "neurons_topk")
    (job.root / "attribution.json").unlink()
    check("TOOLS text: attribution is named only when stage A offered it", "attribution" in loop.tools_for(True)[0]["description"]
          and "attribution" not in loop.tools_for(False)[0]["description"] and loop.tools_for(False)[1:] == loop.TOOLS[1:] and loop.tools_for(True) is loop.TOOLS)
    folder = job.work / "flag"
    folder.mkdir(exist_ok=True)
    check("editor: with no record in the data folder, attribution is not offered and the kernel gets no check", ED.attribution_flag(folder, False)["offered"] is False
          and ED.attribution_flag(folder, False)["record"] is None)
    (folder / "attribution.json").write_text(json.dumps({"attribution_offered": True, "attribution_spearman": 0.93}))
    check("editor: the record offers it and is the kernel's check; with the data folder withheld it is not offered", ED.attribution_flag(folder, False)["offered"] is True
          and ED.attribution_flag(folder, False)["record"]["attribution_spearman"] == 0.93 and ED.attribution_flag(folder, True)["offered"] is False)
    (folder / "attribution.json").write_text(json.dumps({"attribution_offered": False, "attribution_spearman": 0.41}))
    check("editor: a record below 0.7 keeps it out", ED.attribution_flag(folder, False)["offered"] is False)
    x = job.dev[0]
    a_, b_ = I.instruction_span(x["context"])
    check("instruction_span: the dev item's own question, the last line before the answer mark", x["context"].encode()[a_:b_].decode() == x["context"].rsplit("\n", 1)[1][:-len(I.ANSWER_MARK)])


def extended_stage(root: pathlib.Path, bank: pathlib.Path, env: dict, twin: pathlib.Path) -> None:
    """§3.7's extension end to end: half the gap at the first patch size reads the patch sizes under it, once."""
    run("bytegraft_round1", [*r1_args(root, bank, "r1ext"), "--stage", "A", "--rungs", "1000,3160", "--guards", "picks", "--twin", str(twin)], env)
    board = root / "jobs" / "r1ext" / "board"
    a = json.loads((board / "rounds" / "R1" / "stage_a.json").read_text())
    ids = {r["id"] for r in W.entries(board)}
    if a["extended"]:
        check("the extension reads the patch sizes under the first", any(i.endswith(".316") or i.endswith(".100") for i in ids) and a["s50"]["route"] in ("cap_at_s50", "step_down"))
    check("the fake reaches half at the first patch size of this list", a["extended"], a["s50"])
    check("a selector with no legal patch is reported", {"selector": "norm", "rung": 10} not in a["skipped"] and all("rung" in x for x in a["skipped"]))
    rows = {r["id"]: r for r in W.entries(board)}
    check("`--guards picks` reads S and F and leaves the curve", rows["R1.S"]["retained"] is not None and rows["R1.keep.norm.1000"]["retained"] is None)


def continuation(root: pathlib.Path, bank: pathlib.Path, board: pathlib.Path, env: dict, name: str, method: str, start: str, cap: int, round_k: int = 3, seed: int = 1, seconds: float = 2.0) -> pathlib.Path:
    args = [*job_args(root, bank, name, board), "--round", str(round_k), "--run", name, "--method", method, "--run-seed", str(seed), "--cap", str(cap), "--start-entry", start, "--eta", "2.0",
            "--f", "1.0", "--seconds", str(seconds), "--lr", "1e-3"]
    say = run("bytegraft_continue", args, env)
    check(f"{method} ends", f"BYTEGRAFT_CONTINUE_OK {method}" in say)
    return root / "jobs" / name


def continuations(root: pathlib.Path, bank: pathlib.Path, board: pathlib.Path, env: dict, shapes: dict) -> dict:
    p0_map = json.loads((board / "rounds" / "R2" / "p0.json").read_text())
    cap = int(sorted(p0_map, key=int)[-1])
    freeze = json.loads((board / "freeze2.json").read_text())
    start = freeze["p0"][str(freeze["caps"][0])]
    entry = next(r for r in W.entries(board) if r["id"].startswith("R1.keep.norm."))
    cap = entry["N"]
    out = {}
    for method, seed in (("fit_swap", 1), ("fit_swap", 2), ("drop_grow", 1), ("drop_grow", 2)):
        name = f"N.{method}.{seed}"
        out[name] = continuation(root, bank, board, env, name, method, entry["id"], cap, seed=seed)
        meter = json.loads((out[name] / "run" / "meter.json").read_text())
        result = json.loads((out[name] / "run" / "result.json").read_text())
        check(f"{name}: same meter, 3 check reads at most", 1 <= meter["checks"] <= 3 and meter["commits"] == 1)
        check(f"{name}: each step is charged, so the seconds run out", meter["seconds"] >= 1.0, meter)
        check(f"{name}: the patch stands at the cap", result["N"] <= cap and result["patch"] == "commits/1")
        check(f"{name}: rounded reads only leave the scorer", (out[name] / "run" / "check" / "1" / "totals.json").is_file())
        check(f"{name}: a patch from a recipe carries its labels", "LLM-written" not in M.Patch.read(out[name] / "run" / result["patch"]).op_tools())
    drop = I.read_jsonl(out["N.drop_grow.1"] / "run" / "candidates.jsonl")
    check("the seconds bound the search", 1 <= len(drop))
    out["default_replay"] = continuation(root, bank, board, env, "default_replay", "default_replay", entry["id"], cap, seconds=2.0)
    check("default_replay commits with no check read", json.loads((out["default_replay"] / "run" / "meter.json").read_text())["checks"] == 0)
    for method in ("prune_ddmin", "prune_gates"):
        out[method] = continuation(root, bank, board, env, method, method, entry["id"], cap, seconds=60.0)
        result = json.loads((out[method] / "run" / "result.json").read_text())
        check(f"{method} keeps a legal patch", 0 < result["N"] <= cap)
    small = max(1, entry["N"] // 4)
    out["reduce"] = continuation(root, bank, board, env, "reduce", "reduce", entry["id"], small, seconds=60.0)
    check("reduce reaches its cap", json.loads((out["reduce"] / "run" / "result.json").read_text())["N"] <= small)
    return {"runs": out, "start": entry["id"], "cap": cap}


def editor_folder(root: pathlib.Path, name: str, patch: M.Patch) -> pathlib.Path:
    """The shape an editor run leaves: a last commit with no labels, and its meter."""
    folder = root / "editors" / name
    patch.write(folder / "commits" / "1")
    (folder / "result.json").write_text(json.dumps({"patch": "commits/1", "meter": {"seconds": 100.0, "turns": 10, "dollars": 3.0, "wall_s": 250.0}}))
    (folder / "manifest.jsonl").write_text(json.dumps({"kind": "commit", "n": 1, "tool_use": EDITOR_TOOL_USE, "reasons": EDITOR_REASONS, "unexplained": EDITOR_UNEXPLAINED,
                                                       "changed_outside_neurons": ["lm_head.weight"]}) + "\n")
    return folder


def later_rounds(root: pathlib.Path, bank: pathlib.Path, board: pathlib.Path, env: dict, c: dict) -> pathlib.Path:
    """Round 3's block on round 4's `check`, the chain read, rescoring, the chain's value, the closing read, deep, budget."""
    start_patch = M.Patch.read(board / "archive" / c["start"])
    runs = [{"id": f"L.{i}", "dir": str(editor_folder(root, f"L{i}", start_patch if i else M.Patch(start_patch.ops[:1], {k: v for k, v in start_patch.arrays.items() if k in start_patch.ops[0].values()}))),
             "start": c["start"], "entry_round": 3, "block": "METHOD", "side": "L", "cap": c["cap"]} for i in range(4)]
    runs += [{"id": name, "dir": str(c["runs"][name] / "run"), "start": c["start"], "entry_round": 3, "block": "METHOD", "side": "N"} for name in ("N.fit_swap.1", "N.fit_swap.2", "N.drop_grow.1", "N.drop_grow.2")]
    runs.append({"id": "default_replay", "dir": str(c["runs"]["default_replay"] / "run"), "start": c["start"], "entry_round": 3, "cap": c["cap"]})
    path = root / "runs_r3.json"
    path.write_text(json.dumps(runs))
    (board / "nonllm_1.json").write_text(json.dumps({"tag": "bytegraft-nonllm-1", "blobs": [J.recipe_blob()]}))
    run("bytegraft_reads", [*job_args(root, bank, "r4run", board), "--mode", "run", "--round", "4", "--runs", str(path)], env)
    now = root / "jobs" / "r4run" / "board"
    rows = {r["id"]: r for r in W.entries(now)}
    check("editors read L, tagged recipes read N", rows["L.1"]["class"] == "L" and rows["N.fit_swap.1"]["class"] == "N" and rows["default_replay"]["class"] == "N")
    check("a recipe keeps its method", rows["default_replay"]["recipe_method"] == "default_replay" and rows["N.fit_swap.1"]["recipe_blob"] == J.recipe_blob())
    check("an editor keeps its kernel seconds and tokens", rows["L.1"]["kernel_s"] == 100.0 and rows["L.1"]["tokens"] == 10)
    check("an editor's entry keeps the standing commit's tool use, the reasons of its neurons, the neurons with none, the tensors changed outside the neurons and its wall clock",
          rows["L.1"]["tool_use"] == EDITOR_TOOL_USE and rows["L.1"]["reasons"] == EDITOR_REASONS and rows["L.1"]["unexplained"] == EDITOR_UNEXPLAINED
          and rows["L.1"]["changed_outside_neurons"] == ["lm_head.weight"] and rows["L.1"]["wall_s"] == 250.0)
    check("a class N run has no tool-use record", rows["N.fit_swap.1"]["tool_use"] is None and rows["N.fit_swap.1"]["reasons"] is None)
    say = run("bytegraft_reads", [*job_args(root, bank, "rescore", now), "--mode", "rescore", "--round", "4"], env)
    check("rescore ends", "BYTEGRAFT_READS_OK rescore" in say)
    now = root / "jobs" / "rescore" / "board"
    check("rescore writes η for the round", any(r["round"] == 4 for r in W.read_jsonl(now / "eta.jsonl")))
    check("rescore reads the top 3 challengers", sum(r["round"] == 4 for r in W.read_jsonl(now / "reads.jsonl")) == 3)
    chain = root / "chain.json"
    chain.write_text(json.dumps([{"id": "R4.run1", "dir": str(editor_folder(root, "chain1", start_patch)), "start": c["start"], "cap": c["cap"]},
                                 {"id": "R4.run2", "dir": str(editor_folder(root, "chain2", M.Patch())), "start": c["start"], "cap": c["cap"]}]))
    run("bytegraft_reads", [*job_args(root, bank, "chain", now), "--mode", "chain", "--round", "4", "--runs", str(chain)], env)
    now = root / "jobs" / "chain" / "board"
    read = json.loads((now / "rounds" / "R4" / "chain.json").read_text())
    check("the next run keeps the same start when the run does not lead by η", read[0]["lead"] == 0 and read[0]["next_start"] == c["start"])
    check("the chain read is outside the run's calls", read[1]["next_start"] in (c["start"], "R4.run2"))
    pairs = root / "pairs.json"
    pairs.write_text(json.dumps([{"chain_run": "R4.run1", "chain_start": c["start"], "fresh_run": "L.1", "fresh_start": c["start"]}]))
    run("bytegraft_reads", [*job_args(root, bank, "value", now), "--mode", "value", "--round", "5", "--pairs", str(pairs)], env)
    now = root / "jobs" / "value" / "board"
    check("the chain's value is read", (now / "rounds" / "R5" / "chain_value.json").is_file())
    run("bytegraft_reads", [*job_args(root, bank, "closing", now), "--mode", "closing", "--round", "5", "--caps", str(c["cap"])], env)
    now = root / "jobs" / "closing" / "board"
    short = json.loads((now / "shortlist.json").read_text())["caps"][str(c["cap"])]
    check("the shortlist holds the best L, the best N and default_replay", short["L"] and short["N"] and short["default_replay"] == "default_replay", short)
    run("bytegraft_reads", [*job_args(root, bank, "refs", now), "--mode", "references", "--round", "5", "--top", "1"], env)
    refs = json.loads((root / "jobs" / "refs" / "board" / "rounds" / "R5" / "references.json").read_text())
    check("references read one entry per family", len(refs) == len({r["family"] for r in W.entries(now) if not r["reference"] and not r.get("twin") and r["N"] > 0}))
    check("references read shuffled patch, fit and dose", all(set(r["dose"]) == {"0.25", "0.5", "0.75"} and r["twin_G"] is not None for r in refs.values()) and any(r["random_fit_G"] is not None for r in refs.values()))
    for k in (3, 5):      # a round's rescore writes its η, and this dry run skips those two
        W.append_jsonl(now / "eta.jsonl", {"round": k, "eta": 2.0})
    run("bytegraft_reads", [*job_args(root, bank, "mount", now), "--mode", "mount", "--round", "5"], env)
    mount = root / "jobs" / "mount" / "board" / "mount" / "R5"
    check("the editor's data folder holds the editor's results table and no item rows", (mount / "BOARD_editor.md").is_file() and not list(mount.rglob("items_*")))
    leaky = root / "leaky_board"
    shutil.copytree(now, leaky)
    word = I.load_set(bank / "scorer" / "check_r5.jsonl")[0]["word_or_sentence"]
    (leaky / "lessons.jsonl").write_text(json.dumps({"id": "x", "claim": f"read the word {word}"}) + "\n")
    done = subprocess.run([sys.executable, "-m", "infra.aws_pg.jobs.bytegraft_reads", *job_args(root, bank, "mount2", leaky), "--mode", "mount", "--round", "5"], env=env, capture_output=True, text=True)
    check("a lesson that quotes a check word stops the mount", done.returncode != 0 and "quotes a check item" in done.stderr)
    run("bytegraft_reads", [*job_args(root, bank, "deep", now), "--mode", "deep", "--round", "5", "--entry", c["start"]], env)
    deep = root / "jobs" / "deep" / "board" / "deep" / c["start"]
    check("deep saves three files", all((deep / f).is_file() for f in ("next_byte.npz", "hidden.npz", "parses.json")))
    say = run("bytegraft_reads", ["--out", str(root / "jobs" / "budget"), "--season", "1", "--mode", "budget", "--round", "5", "--board", str(now)], env)
    check("the class N seconds come from the results table", json.loads(say[:say.rindex("}") + 1])["kernel_s"] == 600.0)
    return now


def seal(root: pathlib.Path, bank: pathlib.Path, board: pathlib.Path, env: dict, shapes: dict) -> None:
    sealed = root / "sealed"
    sealed.mkdir()
    I.write_set(sealed / "sealed.jsonl", cute_set("seal", 8))
    I.write_set(sealed / "rand_sealed.jsonl", cute_set("randsl", 1))
    I.write_set(sealed / "execute_sealed.jsonl", cute_set("execsl", 1))
    I.write_set(sealed / "lambada_sealed.jsonl", [{"id": f"laml:{i}", "task": "lambada", "word_or_sentence": str(i), "context": f"The tale of day{i} ended with", "gold": " snow", "word_rank": None, "stratum": "lambada"} for i in range(6)])
    shutil.copytree(sealed, bank / "scorer" / "sealed_for_the_fake")
    env = {**env}
    args = [*job_args(root, bank, "seal", board), "--round", "5", "--sealed", str(sealed)]
    say = run("bytegraft_seal", args, env)
    check("the seal job ends", "BYTEGRAFT_SEAL_OK" in say)
    out = root / "jobs" / "seal" / "board" / "rounds" / "R5"
    text = (out / "SEASON_1.md").read_text()
    check("the table of the set of rounds reads each row", all(k in text for k in ("beats_search", "broad", "specific", "retained", "generation", "llm_adds", "replays", "size")))
    data = json.loads((out / "seal.json").read_text())
    check("the grid has 16 rows", len(data["grid"]) == 16 and "Y16" in (out / "GRID.md").read_text())
    check("every read of the grid that has its file is read", not [r["id"] for r in data["grid"] if r["result"] == "not read" and r["id"] != "Y14"], data["grid"])
    check("every stamp is read", set(data["caps"][0]["stamps"]) >= {"SKILL", "HINTED", "TOOLS"} and "METHOD" in data["stamps"] and data["stamps"]["METHOD"]["read"])
    check("the rollback has 2^c rows", len(data["caps"][0]["stamps"]["TOOLS"]["rows"]) == 2 ** len({*M.Patch.read(root / "jobs" / "seal" / "board" / "archive" / data["caps"][0]["picks"]["L"]).op_tools()}))
    check("level and draws of the first set of rounds", data["verdict"]["level"] == 0.0125 and data["verdict"]["draws"] == 10_000)
    check("the shuffled patch has a held-out read of its own", (out / "sealed" / f"twin_{data['caps'][0]['picks']['L']}" / "items_sealed.parquet").is_file())
    (sealed / "shortlist_changed").write_text("")
    changed = root / "changed_board"
    shutil.copytree(root / "jobs" / "seal" / "board", changed)
    short = json.loads((changed / "shortlist.json").read_text())
    short["season"] = 9
    (changed / "shortlist.json").write_text(json.dumps(short))
    done = subprocess.run([sys.executable, "-m", "infra.aws_pg.jobs.bytegraft_seal", *job_args(root, bank, "seal2", changed), "--round", "5", "--sealed", str(sealed)], env=env, capture_output=True, text=True)
    check("a second read with another shortlist is refused", done.returncode != 0 and "different shortlist" in done.stderr)


# ------------------------------------------------------------------------------------------------ outcome rows
def test_gap_routes():
    route = lambda p, f, se: R.gap_route(p, f, se)["route"]     # noqa: E731
    check("gap_f at 15 generalizes", route(40.0, 15.0, 1.0) == "generalizes")
    check("gap_f just under 15, gap_p at twice it: rote", route(29.8, 14.9, 1.0) == "rote_share")
    check("gap_p under twice gap_f is not rote", route(29.7, 14.9, 1.0) == "disagree")
    check("gap_f at exactly 2 SE counts as measured", route(20.0, 2.0, 1.0) == "rote_share")
    check("gap_f under 2 SE, gap_p at 15: listed words", route(15.0, 1.9, 1.0) == "listed_words")
    check("gap_f under 2 SE, gap_p under 15: disagree", route(14.9, 1.9, 1.0) == "disagree")
    check("gap_f at 2 SE with gap_p under twice it is no listed outcome row", route(15.0, 10.0, 5.0) == "disagree")
    check("top to bottom: a large gap_f wins over a larger gap_p", route(300.0, 16.0, 10.0) == "generalizes")
    check("each gap outcome row holds its lesson and next step", all(R.gap_route(*x)["next"] and R.gap_route(*x)["lesson"] for x in ((40.0, 15.0, 1.0), (15.0, 1.0, 1.0))))


def test_forced_routes():
    check("forced: beyond 2 paired SE rises", R.forced_route(2.1, 1.0)["route"] == "rises")
    check("forced: at 2 paired SE is flat", R.forced_route(2.0, 1.0)["route"] == "flat")
    check("forced: a fall reads flat", R.forced_route(-5.0, 1.0)["route"] == "flat")
    check("forced outcome rows name their next steps", "boundary_predictor_module" in R.forced_route(5.0, 1.0)["next"] and "decoder" in R.forced_route(0.0, 1.0)["next"])


def s50_row(i: str, n: int, g: float) -> dict:
    return {"id": i, "N": n, "G_check": g}


def test_s50():
    ladder = J.LADDER
    rungs = ladder[2:]
    gap = 30.0
    read = R.s50_read([s50_row("a", 10_000, 15.0), s50_row("b", 3160, 14.9)], gap, rungs, ladder)
    check("S50 is the smallest patch size at half the gap", read["S50"] == 10_000 and read["route"] == "cap_at_s50" and read["cap"] == 10_000)
    check("half the gap is reached at exactly half", R.s50_read([s50_row("a", 10_000, 15.0)], gap, rungs, ladder)["S50"] == 10_000)
    read = R.s50_read([s50_row("a", 10_000, 22.5)], gap, rungs, ladder)
    check("ratio at 0.75 stays", read["route"] == "cap_at_s50" and read["ratio"] == 0.75)
    read = R.s50_read([s50_row("a", 10_000, 22.6)], gap, rungs, ladder)
    check("ratio above 0.75 steps down one patch size", read["route"] == "step_down" and read["cap"] == 3160)
    read = R.s50_read([s50_row("a", 10 ** 8, 14.0)], gap, rungs, ladder)
    check("no patch size reaches half: cap at 10⁸ with the fraction", read["route"] == "no_rung" and read["cap"] == 10 ** 8 and abs(read["best_fraction"] - 14 / 30) < 1e-9 and read["S50"] is None)
    check("no patch size and no entry", R.s50_read([], gap, rungs, ladder)["best_fraction"] == 0.0)
    check("a gap at 0 has no half to reach", R.s50_read([s50_row("a", 1000, 5.0)], 0.0, rungs, ladder)["route"] == "no_rung")
    read = R.s50_read([s50_row("a", 1000, 15.0)], gap, rungs, ladder)
    check("S50 at 10³ extends", read["route"] == "extend")
    read = R.s50_read([s50_row("a", 1000, 15.0), s50_row("b", 100, 2.0)], gap, ladder, ladder, extended=True)
    check("the extension runs once", read["route"] == "cap_at_s50" and read["S50"] == 1000)
    check("the best entry at a patch size counts entries under it", R.s50_read([s50_row("a", 100, 15.0)], gap, rungs, ladder)["by_rung"]["3160"]["id"] == "a")
    check("P0: largest G, then smallest N, then id", R.p0_at([s50_row("b", 50, 9.0), s50_row("a", 50, 9.0), s50_row("c", 10, 8.0), s50_row("d", 90, 9.0), s50_row("e", 500, 99.0)], 100)["id"] == "a")
    check("caps: S50 and S50/10", R.caps_of(10_000_000, ladder) == [10_000_000, 1_000_000] and R.caps_of(31_600, ladder) == [31_600, 3160])
    check("stage B: the patch size below and S50", R.stage_b_rungs(10_000, ladder) == [3160, 10_000])
    check("stage B with no S50: 3.16 × 10⁷ and 10⁸", R.stage_b_rungs(None, ladder) == [31_600_000, 100_000_000])
    check("the best LR by dev, and the smaller on a tie", R.best_lr({1e-6: 1.0, 1e-5: 3.0, 1e-4: 2.0}) == 1e-5 and R.best_lr({1e-6: 3.0, 1e-5: 3.0}) == 1e-6)
    check("the list has 11 patch sizes from 10³ to 10⁸", J.RUNGS[0] == 1000 and J.RUNGS[-1] == 10 ** 8 and len(J.RUNGS) == 11 and 3160 in J.RUNGS)


def unit_rows(flags: dict, task: str = "spell") -> list:
    return [{"id": f"{task}:{u}", "task": task, "unit": u, "correct": c, "gold": b"Yes" if int(u[1:]) % 2 else b"No", "stop": "L"} for u, c in flags.items()]


def yes_no_rows(answer: str, n: int = 200) -> list:
    rows = []
    for i in range(n):
        gold = "Yes" if i % 2 else "No"
        rows.append({"id": f"contains_char:{i}", "task": "contains_char", "unit": f"w{i}", "correct": gold == answer, "gold": gold.encode(), "stop": "L"})
    return rows


def test_tables():
    gap = 30.0
    base = {"gap_f": gap, "gap": gap, "best_part_share": 0.6, "scalar": 1.0, "alpha": {0.2: 1.0, 0.8: 20.0}, "s50": 10 ** 6, "values": 10 ** 9, "nodelta_wins": False,
            "disagreement": {"share_differ": 0.05, "mean_F_rank_in_S": 3.0}}
    fired = {r["id"] for r in R.round1_table(base) if r["fired"]}
    check("outcomes: a part, a late line off, sparse", fired == {"part_holds_half", "sparse_rerank"}, fired)
    other = {**base, "best_part_share": 0.4, "scalar": 4.0, "alpha": {0.2: 16.0, 0.8: 10.0}, "s50": 6 * 10 ** 8, "nodelta_wins": True, "disagreement": {"share_differ": 0.5, "mean_F_rank_in_S": 40.0}}
    fired = {r["id"] for r in R.round1_table(other) if r["fired"]}
    check("outcomes: the other side of each row", fired == {"parts_together", "format_route", "line_early", "line_late", "s50_large", "no_delta_wins", "dense_change"}, fired)
    check("an unread disagreement table fires nothing", not any(r["fired"] for r in R.round1_table({**base, "disagreement": None, "best_part_share": None}) if r["id"] in ("sparse_rerank", "dense_change")))
    pair = lambda d, se=1.0: {"d": d, "se": se}     # noqa: E731
    r = {"arms": {"none": pair(0.0), "gain_repair": pair(1.0), "gain_fit": pair(4.0), "masked_ce": pair(5.0), "masked_kl": pair(7.0), "masked_kl_anchor": pair(6.0)}, "dev_gain": {"masked_ce": 6.0, "masked_kl": 7.0, "masked_kl_anchor": 7.0},
         "kl_vs_ce": pair(2.5), "closed_vs_default": pair(0.5), "retained_drop": 3.5, "default_vs_twin": pair(1.0)}
    fired = {x["id"] for x in R.round2_table(r) if x["fired"]}
    check("round 2 rows fire on their reads", fired == {"default_helps", "kl_beats_ce", "closed_matches", "gains_most", "retained_falls", "twin_matches"}, fired)
    flat = {"arms": {a: pair(0.1) for a in ("none", "gain_repair", "gain_fit", "masked_ce", "masked_kl", "masked_kl_anchor")}, "dev_gain": {"masked_ce": 5.0, "masked_kl": 0.0, "masked_kl_anchor": 0.0}, "kl_vs_ce": pair(0.1), "default_vs_twin": pair(9.0)}
    fired = {x["id"] for x in R.round2_table(flat) if x["fired"]}
    check("round 2's flat rows", fired == {"ce_matches_kl", "fit_listed", "all_equal_none"}, fired)
    check("the lessons file reads as tables", "| yes | part_holds_half |" in R.lessons_md("t", [("Outcomes", R.round1_table(base))]))
    rows = [{"positions": [{"S": {"top": 1, "entropy": 1.0}, "F": {"top": 2, "entropy": 0.5}, "F_rank_in_S": 3}, {"S": {"top": 1, "entropy": 1.0}, "F": {"top": 1, "entropy": 0.5}, "F_rank_in_S": 1}]}]
    d = R.disagreement_read(rows)
    check("K6's table: share, rank among those that differ, entropy ratio", d == {"share_differ": 0.5, "mean_F_rank_in_S": 3.0, "entropy_ratio": 0.5}, d)


def test_se():
    f = unit_rows({f"w{i}": i % 2 == 0 for i in range(100)})
    s = unit_rows({f"w{i}": False for i in range(100)})
    k = R.clustered_k(f, s)
    check("k: clustered over plain SE on one-item-per-unit rows sits near 1", 0.8 < k["k"] < 1.2, k)
    check("§3.4: k past 1.25 raises `check`", R.clustered_k(f, s)["raise_check"] is False)
    check("a pair with no difference has no k", R.clustered_k(s, s)["k"] is None)
    bound = R.task_bound(f, s, "spell")
    check("a task's bound sits under its gain", bound["lo"] < bound["gain"] == 50.0)
    always = yes_no_rows("Yes")
    none = [{**r, "correct": False} for r in always]
    check("an always-Yes patch reads adjusted gain 0 or under", R.task_value(always, "contains_char") == 0.0 and R.task_bound(always, none, "contains_char")["gain"] <= 0)
    t = R.task_set(f + unit_rows({f"w{i}": True for i in range(100)}, "del_char"), s + unit_rows({f"w{i}": True for i in range(100)}, "del_char"), ["spell", "del_char"])
    check("T holds tasks with F's lower bound above 5", t["T"] == ["spell"] and t["short"])
    check("80% of T, rounded up", [R.broad_need(n) for n in (5, 6, 7, 10, 12)] == [4, 5, 6, 8, 10])


def test_fold():
    make = lambda d, i, label=0, text=" a": SimpleNamespace(doc_id=d, idx=i, label=label, request=SimpleNamespace(continuation=text, context="ctx"))     # noqa: E731
    instances = [make(1, 1), make(0, 0), make(0, 1), make(1, 0), make(O.UNCOND_OFFSET, 0), make(O.UNCOND_OFFSET + 1, 0)]
    groups = O.group_requests(instances)
    check("one group per doc, in order, with no unconditioned copy", [[x.idx for x in g] for g in groups] == [[0, 1], [0, 1]] and all(x.doc_id < O.UNCOND_OFFSET for g in groups for x in g))
    raises("a hole in doc ids", AssertionError, lambda: O.group_requests([make(0, 0), make(2, 0)]))
    long_wrong = [make(0, 0, 1, " aaaa"), make(0, 1, 1, " b")]
    outs = [{"sum_logits": -2.0}, {"sum_logits": -3.0}]
    raw = O.doc_row("t", 5, {"subtask": "s", "primary": "acc_raw", "group": long_wrong}, outs)
    per = O.doc_row("t", 5, {"subtask": "s", "primary": "acc_per_char", "group": long_wrong}, outs)
    check("acc_raw takes the largest sum", raw["chosen"] == 0 and not raw["correct"])
    check("acc_per_char divides by characters, as MCAccuracy", per["chosen"] == 0 and per["scores"][0] == -0.4)
    other = O.doc_row("t", 5, {"subtask": "s", "primary": "acc_per_char", "group": [make(0, 0, 1, " aaaa"), make(0, 1, 1, " bbbbbbbbb")]}, [{"sum_logits": -2.0}, {"sum_logits": -1.0}])
    check("acc_per_char can differ from acc_raw", other["chosen"] == 1 and other["correct"])
    greedy = O.doc_row("lambada", 1, {"subtask": "s", "primary": "greedy_acc", "group": [make(0, 0)]}, [{"sum_logits": -2.0, "is_greedy": True}])
    check("Lambada reads greedy", greedy["correct"] is True)
    raises("an unknown primary metric", AssertionError, lambda: O.doc_row("t", 1, {"subtask": "s", "primary": "acc_uncond", "group": [make(0, 0)]}, [{"sum_logits": 0.0}]))
    item = O.as_item("arc", 3, {"primary": "acc_raw", "group": [make(0, 0, 1, " wrong"), make(0, 1, 1, " right")]}, "guard_proxy")
    check("a document as an item takes the gold choice", item["gold"] == " right" and set(item) == I.ITEM_FIELDS)
    check("subset reads are named by the retained battery", len(O.RETAINED) == 4)
    check("a task from OLMES's id", O.cute_task("spell_inverse_spell_inverse_3") == "spell_inverse" and O.cute_task("spell_spell_3") == "spell" and O.cute_task("swap_word_swap_word_0") == "swap_word")
    check("orth and sem are no task of the score", O.cute_task("orth_orth_1") is None and O.cute_task("sem_sem_1") is None)
    reader = O.FoldReader.__new__(O.FoldReader)
    asked = []

    def stub(requests, disable_tqdm):
        asked.append(len(requests))
        return [{"sum_logits": -1.0 * i, "is_greedy": i % 2 == 0} for i in range(len(requests))]

    reader.lm = SimpleNamespace(loglikelihood_verbose=stub)
    doc = lambda native, i: {"subtask": "cute", "primary": "greedy_acc", "group": [SimpleNamespace(idx=0, label=["x"], native_id=native, request=SimpleNamespace(continuation=" a"))]}     # noqa: E731
    reader.docs = {"cute": [doc("spell_spell_0", 0), doc("orth_orth_0", 1), doc("spell_spell_1", 2), doc("del_char_del_char_0", 3)]}
    rows = reader.published()
    check("published reads the 12 tasks, by order within each", [(r["task"], r["unit"]) for r in rows] == [("spell", "0"), ("spell", "1"), ("del_char", "0")] and asked == [3])
    check("a greedy row reads its own flag", [r["correct"] for r in rows] == [True, False, True])
    mc = {"subtask": "s", "primary": "acc_raw", "group": [make(0, 0, 1), make(0, 1, 1)]}
    reader.docs["mmlu"] = [mc] * 500
    rows = reader.read("mmlu", [7, 300])
    check("a subset read takes those documents and no other", [r["id"] for r in rows] == ["mmlu:00007", "mmlu:00300"] and asked[-1] == 4)
    fold_rows = [{"task": "spell", "correct": True}, {"task": "spell", "correct": False}]
    round1 = importlib.import_module("infra.aws_pg.jobs.bytegraft_round1")
    check("OLMES against our own read, item by item", round1.fold_agreement(fold_rows, [{"task": "spell", "correct": True}, {"task": "spell", "correct": True}]) == 0.5)
    raises("a task with another count", AssertionError, lambda: round1.fold_agreement(fold_rows, [{"task": "spell", "correct": True}]))


def test_seal_rows():
    S = importlib.import_module("infra.aws_pg.jobs.bytegraft_seal")
    check("level halves per set of rounds", S.season_level(1) == 0.0125 and S.season_level(2) == 0.00625)
    check("draws are 10,000 or 100 / level", S.draws_for(0.0125) == 10_000 and S.draws_for(0.025 / 2 ** 4) == 64_000)
    steps = S.holm({1000: 0.004, 100: 0.01}, 0.0125)
    check("Holm: the smaller p at level / 2, then level", steps[1000]["step_level"] == 0.00625 and steps[100]["step_level"] == 0.0125 and steps[1000]["holds"] and steps[100]["holds"])
    steps = S.holm({1000: 0.007, 100: 0.008}, 0.0125)
    check("Holm: a miss stops the rest", not steps[1000]["holds"] and not steps[100]["holds"])
    check("η stays above 0 on a tie", J.eta_for([{"id": "a", "correct": True}, {"id": "b", "correct": False}], [{"id": "a", "correct": True}, {"id": "b", "correct": False}], 1.0) > 0)
    rows = [{"id": f"{t}:{i}", "task": t, "unit": f"u{i}", "correct": bool((i * 7) % 3), "gold": b"Yes" if i % 2 else b"No", "stop": "L"} for t in I.TASKS for i in range(40)]
    p = Z.bootstrap_pair(rows, rows, 500, S.SEED)
    check("identical patches give D = 0, and p 1", p["d"] == 0.0 and p["p"] == 1.0)
    check("an LLM run that only calls fit fails `LLM adds`", S.adds_row(rows, rows)["holds"] is False)
    check("no replay at a cap is no pass", S.adds_row(rows, None)["holds"] is False)
    check("the shuffled patch itself fails `specific`", S.specific_row(rows, rows, False)["holds"] is False)
    check("P4: a shuffled patch equal to the patch reads n/a", S.specific_row(rows, rows, True)["holds"] is None)
    good = [{**r, "correct": True} for r in rows]
    check("a pick above its shuffled patch passes", S.specific_row(good, rows, False)["holds"] is True)
    fold = lambda v: [{"id": f"arc:{i}", "task": "arc", "unit": str(i), "correct": v(i)} for i in range(400)]     # noqa: E731
    s_fold, zero = fold(lambda i: i % 2 == 0), fold(lambda i: False)
    check("a zero head fails `retained`", S.retained_row(zero, s_fold, s_fold)["holds"] is False)
    check("S against itself passes `retained`", S.retained_row(s_fold, s_fold, s_fold)["holds"] is True)
    lam = lambda v: [{"id": f"l:{i}", "correct": v(i)} for i in range(400)]     # noqa: E731
    keep = lam(lambda i: i % 2 == 0)
    check("Lambada held, parse held", S.generation_row(keep, keep, keep, {"pick": 5.0, "F": 5.0, "S": 5.0})["holds"] is True)
    check("the parse read moves past 3 points", S.generation_row(keep, keep, keep, {"pick": 8.1, "F": 5.0, "S": 5.0})["holds"] is False)
    check("a row with no room for F reads no pass", S.generation_row(keep, lam(lambda i: False), keep, {"pick": 5.0, "F": 5.0, "S": 5.0})["holds"] is False)
    check("one changed value fails `replays`", S.replays_row(False, 1.0, False)["holds"] is False)
    check("FLOAT-DRIFT allows 99.9% of items and no less", S.replays_row(True, 0.999, True)["holds"] and not S.replays_row(True, 0.998, True)["holds"] and not S.replays_row(True, 0.999, False)["holds"])
    patch = DC.sparse_patch("lm_head.weight", [0, 1], [1.0, 2.0])
    shapes = {"lm_head.weight": (8, 4)}
    check("one value over cap fails `size`", S.size_row(patch, shapes, 1)["holds"] is False and S.size_row(patch, shapes, 2)["holds"] is True)
    broad = S.broad_row({"pick": rows, "F": rows, "S": rows}, ["spell"])
    check("S against S fails `broad`", broad["holds"] is False and broad["S_passes"] is False)
    up = {"pick": good, "F": good, "S": [{**r, "correct": False} for r in rows]}
    check("F passing and S failing, on T", S.broad_row(up, list(I.TASKS)[:6])["holds"] is True)
    always = yes_no_rows("Yes")
    check("an always-Yes patch fails `broad` on its task", S.broad_row({"pick": always, "F": always, "S": yes_no_rows("No")}, ["contains_char"])["holds"] is False)
    check("no tasks in T fail `broad`", S.broad_row(up, [])["holds"] is False)
    check("F failing fails `broad`", S.broad_row({**up, "F": up["S"]}, list(I.TASKS)[:6])["holds"] is False)
    check("a pick that gains on no task fails `broad`", S.broad_row({**up, "pick": up["S"]}, list(I.TASKS)[:6])["holds"] is False)
    skill = S.skill_stamp((good, rows), (good, rows))
    check("`SKILL` needs a lower bound above 0 on both", skill["holds"] and not S.skill_stamp((good, rows), (rows, rows))["holds"])
    block = [{"block": "METHOD", "side": "L", "G_check": g} for g in (9, 8, 7, 6)] + [{"block": "METHOD", "side": "N", "G_check": g} for g in (4, 3, 2, 1)]
    check("`METHOD` at U = 0 of 4 against 4", S.method_stamp(block)["holds"] and abs(S.method_stamp(block)["p"] - 1 / 70) < 1e-9)
    check("`METHOD` with no block reads unread", S.method_stamp([])["read"] is False)
    cap_read = lambda cap, p, rows: {"cap": cap, "pair": {"p": p, "d": 5.0, "lo": 1.0, "hi": 9.0}, "rows": rows, "stamps": {"R-BAR": {"p": 0.001}}}     # noqa: E731
    season = SimpleNamespace(season=1)
    good_row, no_row, na_row = S.row(True, "x"), S.row(False, "x"), S.row(None, "x")
    caps = [cap_read(1000, 0.001, {"broad": good_row, "specific": na_row}), cap_read(100, 0.001, {"broad": no_row})]
    verdict = S.settle(caps, season)
    check("W1 reads every row, and n/a does not fail it", caps[0]["W1"] is True and caps[1]["W1"] is False and verdict["W1"] is True)
    check("W1 needs `beats search`", S.settle([cap_read(1000, 0.5, {"broad": good_row})], season)["W1"] is False)
    check("no contrast at a cap: no W1 there", S.settle([{"cap": 10, "pair": None, "rows": {}}], season)["W1"] is False)
    check("`R-BAR` holds at the cap's Holm step", caps[0]["stamps"]["R-BAR"]["holds"] is True)
    check("a stamp walks the lineage", S.lineage("c", {"a": {"parents": []}, "b": {"parents": ["a"]}, "c": {"parents": ["b"]}}) == ["c", "b", "a"])


def test_hnet():
    H = importlib.import_module("infra.aws_pg.jobs.bytegraft_hnetroom")
    rng = np.random.default_rng(0)
    log_b = np.log(rng.uniform(0.05, 0.9, (40, 64)))
    log_z = np.zeros_like(log_b)
    same = H.read_mix(log_b, log_b, log_z)
    check("a model mixed with itself gains 0", abs(same["gain"]) < 1e-9)
    better = H.read_mix(log_b, np.clip(log_b + 1.0, None, 0.0), log_z)
    check("a better H takes weight and adds", better["w"] > 0.5 and better["adds"])
    junk = H.read_mix(np.full((40, 64), np.log(0.9)), np.full((40, 64), np.log(1e-6)), np.zeros((40, 64)))
    check("predictions from shuffled text get w near 0", junk["w"] <= H.WEIGHT_NEAR_ZERO)
    check("w = 0 charges B alone, with its boundary bits", abs(H.mix_bits(log_b, log_b - 1, log_z - 1, 0.0).mean() - (-(log_b - 1).mean() / np.log(2))) < 1e-9)
    check("w = 1 reads H alone", abs(H.mix_bits(log_b - 3, log_b, log_z, 1.0).mean() - (-log_b.mean() / np.log(2))) < 1e-9)
    rows = np.arange(40, dtype=np.uint8).reshape(4, 10)
    check("perturbing keeps the bytes", sorted(H.perturb(rows, 1, 0.3).ravel().tolist()) == sorted(rows.ravel().tolist()) and (H.perturb(rows, 1, 0.3) != rows).any())
    check("a fixed seed is one fixed class", (H.perturb(rows) == H.perturb(rows)).all())
    check("a chunk read holds whole chunks", H.chunks_of(b"x" * 25, 10, 100).shape == (2, 10))
    raises("under 2 chunks", AssertionError, lambda: H.chunks_of(b"x" * 15, 10, 100))
    side = {c: {"adds": False, "gain": 0.0, "bits_b": 1.0, "bits_h": 1.0} for c in H.CLASSES}
    read = {"S": {**side, "chinese": {**side["chinese"], "adds": True, "gain": 0.1}}, "controls": {"chinese": {"gain": 0.5}, "code": {"gain": 0.5}}, "identity": {"gain": 0.0}, "shuffled": {"w": 0.0}}
    v = H.verdict(read)
    check("H-Net adds on some classes", v["adds"] == ["chinese"] and "W4" in v["next"] and v["stamp"] == "OK")
    check("no class: W4 turns to rate", "rate" in H.verdict({**read, "S": side})["next"])
    check("a control that did not fire cancels the read", H.verdict({**read, "controls": {"chinese": {"gain": 0.0}, "code": {"gain": 0.5}}})["stamp"] == "CANCELLED")
    check("an identity read off 0 cancels it", H.verdict({**read, "identity": {"gain": 0.1}})["stamp"] == "CANCELLED")
    check("a shuffled read with weight cancels it", H.verdict({**read, "shuffled": {"w": 0.5}})["stamp"] == "CANCELLED")


def test_shared(tmp: pathlib.Path):
    """Items 9, 10, 11 and the check file: a sidecar, its rollback, and the words the harness uses."""
    route = tmp / "route_board"
    route.mkdir()
    W.add_entry(route, {"id": "a", "season": 1, "round": 1, "parents": [], "chain": ["x"], "tools": ["gradient"], "family": "f", "N": 1, "recipe_blob": "b"})
    check("no pre-registration, no format-shortcut column", "format_route" not in W.board_md(route))
    (route / "freeze2.json").write_text(json.dumps({"scalar_gain": 3.0, "k": 1.0}))
    check("a gain at the line prints no format-shortcut column", "format_route" not in W.board_md(route))
    (route / "freeze2.json").write_text(json.dumps({"scalar_gain": 3.5, "k": 1.0}))
    check("above the line it prints beside every entry", "format_route" in W.board_md(route) and "3.500" in W.board_md(route))
    from infra.aws_pg.jobs import bytegraft_sandbox as sandbox
    from infra.pg import bytegraft_kernel as kernel
    from infra.pg import bytegraft_loop as loop
    from infra.pg import bytegraft_scorer as scorer
    p = DC.sparse_patch("lm_head.weight", [0], [1.0])
    check("an op with no label reads LLM-written", p.op_tools() == ["LLM-written"])
    both = A.join(A.labelled(DC.sparse_patch("lm_head.weight", [0], [1.0]), "closed-form"), p, A.labelled(DC.sparse_patch("model.norm.weight", [1], [2.0]), "gradient"))
    check("a join keeps labels and shares no key", both.op_tools() == ["closed-form", "LLM-written", "gradient"] and len(both.arrays) == 6)
    both.write(tmp / "sidecar")
    read = M.Patch.read(tmp / "sidecar")
    check("labels survive the disk", read.op_tools() == both.op_tools())
    check("patch.json itself holds no label", all(set(op) == M.OP_FIELDS[op["op"]] for op in read.ops))
    check("a patch with no labels writes no sidecar", p.write(tmp / "nolabel") is None and not (tmp / "nolabel" / M.META_FILE).exists())
    subs = W.rollback_subsets(both.op_tools())
    check("rollback: 2^c subsets", len(subs) == 8 and subs[0]["dropped"] == [] and subs[0]["keep"] == [0, 1, 2])
    check("rollback flags a closed-form step that stays when another class goes", any(s["dependent"] for s in subs if "gradient" in s["dropped"] and "closed-form" not in s["dropped"]))
    check("rollback does not flag it when it goes too", not any(s["dependent"] for s in subs if "closed-form" in s["dropped"]))
    check("rollback keeps the right ops", read.select([s for s in subs if s["dropped"] == ["LLM-written"]][0]["keep"]).op_tools() == ["closed-form", "gradient"])
    outbox = tmp / "outbox"
    both.write(outbox / "good")
    taken = scorer.take_patch(outbox, "good", tmp / "taken", 100)
    check("the sidecar passes the outbox", M.Patch.read(taken).op_tools() == both.op_tools())
    p.write(outbox / "plain")
    check("a patch with no sidecar still passes", not (scorer.take_patch(outbox, "plain", tmp / "taken2", 100) / M.META_FILE).exists())
    p.write(outbox / "bad")
    (outbox / "bad" / M.META_FILE).write_text(json.dumps({"tools": ["magic"]}))
    raises("an unknown label", kernel.Refused, lambda: scorer.take_patch(outbox, "bad", tmp / "taken3", 100))
    p.write(outbox / "short")
    (outbox / "short" / M.META_FILE).write_text(json.dumps({"tools": []}))
    raises("a label list of the wrong length", kernel.Refused, lambda: scorer.take_patch(outbox, "short", tmp / "taken4", 100))
    p.write(outbox / "link")
    (outbox / "link" / M.META_FILE).symlink_to(tmp / "sidecar" / M.META_FILE)
    raises("a symlinked sidecar", kernel.Refused, lambda: scorer.take_patch(outbox, "link", tmp / "taken5", 100))
    check("quota 120 GB", sandbox.QUOTA_GB == 120)
    commit = next(t for t in loop.TOOLS if t["name"] == "commit")
    check("the commit field is evidence", "evidence" in commit["input_schema"]["required"] and "reason" not in commit["input_schema"]["properties"])
    check("the word stays out of the harness's text", "reasoning" not in pathlib.Path(loop.__file__).read_text().lower().replace("reasoning_extraction", "") and "reasoning" not in loop.GOAL_V1.lower())
    text = pathlib.Path(scorer.__file__).read_text()
    check("the scorer has no way to a seed", "ssm" not in text and "seed_param" not in text and "season_draw" not in text)
    editor = subprocess.run([sys.executable, "-m", "infra.aws_pg.jobs.bytegraft_editor", "--help"], capture_output=True, text=True, env={**os.environ, "PYTHONPATH": "."})
    check("the editor takes --check-s3 and no seed", "--check-s3" in editor.stdout and "seed-param" not in editor.stdout and "--pool-s3" not in editor.stdout)
    check("git's blob hash", J.git_blob(write_file(tmp / "blob", b"hello\n")) == "ce013625030ba8dba906f756967f9e9ca394464a")
    files = [write_file(tmp / f"recipe_{i}.py", b"x = %d\n" % i) for i in range(3)]
    first = J.recipe_blob(files)
    write_file(files[2], b"x = 9\n")
    check("the recipe hash covers the library's fitting code: it names bytegraft_arms.py, bytegraft_lib.py and bytegraft_fit.py, and a change to "
          "the last of three files changes it", [f.name for f in J.RECIPE_FILES] == ["bytegraft_arms.py", "bytegraft_lib.py", "bytegraft_fit.py"]
          and J.recipe_blob(files) != first and J.recipe_blob(files) == J.recipe_blob(files) and J.recipe_blob() != J.git_blob(J.ARMS_FILE))


def write_file(path: pathlib.Path, data: bytes) -> pathlib.Path:
    path.write_bytes(data)
    return path


def unit_job(root: pathlib.Path, bank: pathlib.Path):
    a = SimpleNamespace(out=str(root / "unit" / "out"), work=str(root / "unit" / "work"), season=1, bank=str(bank), bank_s3=None, board=None, board_s3=None, core=CORE, device="cpu",
                        guards="all", seed=1, rungs=RUNGS, fit_json=FIT, fit_steps=None, fit_tokens=None, dev_scorer="decode", bit_at="next", planted=None, twin=None,
                        decode_procs=1, state_dir=str(root / "unit" / "work"))
    return J.Job(a, "unit", 1)


def test_selectors(job):
    from infra.pg import bytegraft_lib as lib
    s, f, shapes = job.s, job.f, job.shapes
    items = job.dev[:8]
    check("a neuron is 3H numbers", A.neuron_size(shapes) == 3 * H_SIZE)
    g = lib.gradient(items, names=[n for n in s if n.endswith("mlp.gate_proj.weight") or n.endswith("mlp.up_proj.weight") or n.endswith("mlp.down_proj.weight")])
    down = {k: (s[k] - 1e-3 * g[k] if k in g else s[k]) for k in s}
    rows = lib.rank_delta("grad", 5, items=items, donor=down)
    check("grad selector: a step down the gradient scores above 0", all(r["score"] > 0 for r in rows), rows)
    rows = lib.rank_delta("grad", 5, items=items, donor={k: (s[k] + 1e-3 * g[k] if k in g else s[k]) for k in s})
    check("grad selector: a step up scores under 0", all(r["score"] < 0 for r in rows), rows)
    check("gnorm needs no donor", len(lib.rank_delta("gnorm", 5, items=items)) == 5)
    rank = A.Rankings(s, f, 1000, "cpu", seed=1, items=items)
    check("no legal neuron patch under one neuron", rank.keep("norm", 23) is None and rank.support("grad", 10) is None)
    for sel in ("norm", "grad", "random"):
        patch = rank.keep(sel, 240)
        check(f"Keep {sel}: N is whole neurons", M.validate(patch, shapes, 240) == 240)
        state = M.apply(s, patch)
        support = rank.support(sel, 240)
        check(f"Keep {sel}: F's values on the mask and S's off it", all(bool((state[k].view(-1)[i] == f[k].view(-1)[i]).all()) for k, i in support.items()) and A.count(A.changed_support(s, state)) <= 240)
        check(f"Keep {sel}: nested masks", all(set(v.tolist()) <= set(rank.support(sel, 480)[k].tolist()) for k, v in rank.support(sel, 240).items()))
    A.fit_on(rank.support("norm", 48), None, {**json.loads(FIT), "lr": 1.0, "read_dev": None})
    after = A.Rankings(s, f, 1000, "cpu", seed=1, items=items)
    check("a ranking reads S, whatever a fit left in the working state", after.neurons("grad", 240) == rank.neurons("grad", 240))
    keep = rank.keep("norm", 240)
    over = J.Cand("over", ["x"], ["closed-form"], "closed-form:x", patch=keep, cap=keep.size() - 1)
    check("an entry over its cap is refused", raised(lambda: job.bank(over)))
    check("mask ⊙ Δ carries with cos² 1", abs(W.carry(s, M.apply(s, keep), f, n_null=5)["carry"] - 1) < 1e-6)
    a_support = neuron_grid(rank.support("norm", 24), shapes)
    check("one neuron is a row of gate and up and a column of down", a_support)
    table = rank.table = A.svd_table(s, f, "cpu")
    patch = rank.keep("svd", 240)
    check("Keep svd stays under the cap, by the validator", M.validate(patch, shapes, 240) <= 240 and all(op["op"] == "lowrank" for op in patch.ops))
    check("no component fits a tiny cap", rank.keep("svd", 3) is None)
    fake = [{"tensor": "a", "U": torch.eye(4), "S": torch.tensor([4.0, 1.0, 0.0, 0.0]), "V": torch.eye(4)}, {"tensor": "b", "U": torch.eye(2, 1), "S": torch.tensor([2.0]), "V": torch.eye(4, 1)}]
    chosen = A.keep_svd(fake, 8)
    check("components rank by σ² per stored number", [op["tensor"] for op in chosen.ops] == ["a"] and chosen.arrays["u0"].shape == (4, 1))
    chosen = A.keep_svd(fake, 14)
    check("a dear top component skips a cheap one only if it fits", chosen.size() == 14 and {op["tensor"] for op in chosen.ops} == {"a", "b"})
    fake = [{"tensor": "a", "U": torch.eye(4, 1), "S": torch.tensor([4.0]), "V": torch.eye(4, 1)}, {"tensor": "b", "U": torch.eye(2, 1), "S": torch.tensor([3.6]), "V": torch.eye(3, 1)}]
    check("the cheaper number wins over the larger σ", [op["tensor"] for op in A.keep_svd(fake, 8).ops] == ["b"])
    check("the svd of a patch rebuilds it at full rank", float((table[0]["U"] * table[0]["S"] @ table[0]["V"].T - (f[table[0]["tensor"]] - s[table[0]["tensor"]])).abs().max()) < 1e-4)


def neuron_grid(support: dict, shapes: dict) -> bool:
    names = list(support)
    gate = next(n for n in names if "gate_proj" in n)
    down = next(n for n in names if "down_proj" in n)
    n = int(support[gate][0]) // H_SIZE
    return support[gate].tolist() == [n * H_SIZE + j for j in range(H_SIZE)] and support[down].tolist() == [r * I_SIZE + n for r in range(H_SIZE)]


def test_forced_mask(job):
    from infra.pg import bytegraft_lib as lib
    round1 = importlib.import_module("infra.aws_pg.jobs.bytegraft_round1")
    item = next(x for x in job.dev if x["task"] == "del_char")
    model = lib._use(job.s)
    ids = Z.prompt_ids(job.tok, item["context"]) + [b + Z.OFFSET for b in item["gold"].encode("utf-8")] + [Z.NEWLINE_ID]
    original = Z.predictor_mask
    first_only = torch.zeros((1, len(ids)), dtype=torch.bool)      # the fake's own predictor marks nearly every byte
    first_only[0, 0] = True
    Z.predictor_mask = lambda m, x: first_only
    plain = first_only[0].tolist()
    forced = round1.forced_mask(model, job.tok, item)
    Z.predictor_mask = original
    inside, want = False, []
    for i, x in enumerate(ids):
        inside = (not inside) if x == round1.QUOTE_ID else inside
        want.append(plain[i] or (inside and x != round1.QUOTE_ID))
    check("the forced parse covers each byte inside quotes", forced == want and sum(forced) > sum(plain))
    text = bytes(i - Z.OFFSET for i in ids[1:-1])
    last = text.rindex(b'Answer: "') + len(b'Answer: "') + 1
    check("the forced parse covers the answer", all(forced[last:len(ids) - 1]))
    text = item["context"] + item["gold"]
    check("a read takes the mask", Z.joint(model, job.tok, text, forced) != Z.joint(model, job.tok, text, plain))


def test_parse(job):
    from infra.pg import bytegraft_lib as lib
    lib._use(job.f)
    held = job.fold
    job.fold = None
    job.reader()
    check("starting the reader leaves the state the caller loaded", M.state_root(M.state_of(lib._bare_model())) == M.state_root(job.f))
    job.fold = held
    items = lib._ordinary()
    base = J.parse_read(lib._use(job.s), job.tok, items)
    state = dict(job.s)
    head = job.s[A.HEAD].clone()
    head[Z.BOUNDARY:] += 5.0
    state[A.HEAD] = head
    moved = J.parse_read(lib._use(state), job.tok, items)
    check("an edit to the boundary classes moves the parse read", moved != base, (base, moved))
    check("the parse read is a percent", 0 <= base <= 100 and 0 <= moved <= 100)


def test_decode_both(job):
    from infra.pg import bytegraft_lib as lib
    model = lib._use(job.f)
    for item in job.dev[:24]:
        both, plain = Z.decode_both(model, job.tok, item), Z.decode(model, job.tok, item)
        check("decode_both equals decode field by field", all(both[k] == plain[k] for k in Z.ROW_FIELDS), item["id"])
    check("the strict read comes from the one generate", "strict_correct" in both)
    early = {**plain, "stop": "eos", "generated": b"ab", "gold": b"abcd" + b' "', "gold_prob": [0.1] * 6, "gold_rank": [1] * 6, "gen_prob": [0.1] * 3, "boundaries": [], "first_error": 2, "correct": False}
    original = Z.decode_strict
    Z.decode_strict = lambda m, t, x: early
    row = Z.decode_both(model, job.tok, {**item, "gold": "abcd"})
    copied = {**plain, "stop": "L", "generated": b"abcdxy", "gold": b'abcd "', "gold_prob": [0.1] * 6, "gold_rank": [1] * 6, "gen_prob": [0.1] * 6, "boundaries": [0, len(plain["prompt"]) + 4, len(plain["prompt"]) + 5],
              "first_error": 4, "correct": False}
    Z.decode_strict = lambda m, t, x: copied
    head = Z.decode_both(model, job.tok, {**item, "gold": "abcd"})
    Z.decode_strict = original
    check("a stop before L stays a stop", row["stop"] == "eos" and row["first_error"] == 2 and len(row["gen_prob"]) == 3 and not row["correct"])
    check("the copying shortcut: right on L bytes, wrong on the closing", head["correct"] and not head["strict_correct"] and head["stop"] == "L" and head["strict_stop"] == "L")

    # B5 (Yang et al. 2502.11177): a fake patch that writes the gold bytes and then repeats them, against one that writes the closing
    def strict_rows(after: str) -> list:
        out = []
        for x in job.dev[:12]:
            g, close = x["gold"].encode("utf-8"), Z.closing(x).encode("utf-8")
            tail = {"repeat": g[:len(close)], "closing": close, "eos": b""}[after]
            gen = g + tail
            fake = {**plain, "id": x["id"], "task": x["task"], "stop": "eos" if after == "eos" else "L", "generated": gen, "gold": g + close,
                    "gold_prob": [0.5] * len(g + close), "gold_rank": [1] * len(g + close), "gen_prob": [0.5] * (len(gen) + (after == "eos")),
                    "boundaries": [], "first_error": None if after == "closing" else len(g), "correct": after == "closing"}
            Z.decode_strict = lambda m, t, y, fake=fake: fake
            out.append(Z.decode_both(model, job.tok, x))
        Z.decode_strict = original
        return out
    repeat, closed, stopped = strict_rows("repeat"), strict_rows("closing"), strict_rows("eos")
    got = J.strict_fields(repeat, repeat)
    check("B5: a patch that writes gold then repeats it is right by decode, wrong by decode_strict, and stops on none of its correct items",
          all(r["correct"] for r in repeat) and got["C_strict_dev"] == 0.0 and got["C_strict_check"] == 0.0 and got["stops_dev"] == 0.0, got)
    check("B5: writing the closing bytes is right by both and stops on every correct item", J.strict_fields(closed, closed) == {"C_strict_dev": 100.0, "C_strict_check": 100.0, "stops_dev": 100.0})
    check("B5, the stop branch: gold then a stop class is wrong by decode_strict and counts as a stop",
          J.strict_fields(stopped, stopped) == {"C_strict_dev": 0.0, "C_strict_check": 0.0, "stops_dev": 100.0})
    check("B5: decode_tf rows hold no strict read, so the fields read None", J.strict_fields([{"correct": True}], [{"correct": True}]) == {"C_strict_dev": None, "C_strict_check": None, "stops_dev": None})
    check("the parse stops at L", head["boundaries"] == [0, len(plain["prompt"]) + 4])


def test_fits(job):
    from infra.pg import bytegraft_lib as lib
    s, f, shapes = job.s, job.f, job.shapes
    cfg = {**json.loads(FIT), "seed": 3, "lr": 1e-2}
    rank = A.Rankings(s, f, 1000, "cpu", seed=1, items=job.dev[:8])
    support = rank.support("norm", 48)
    patch, record = A.reset_fit(support, cfg)
    check("Reset stays on the mask", M.validate(patch, shapes, 48) == 48 and record["changed_entries"] > 0)
    check("Reset starts at 0, so it is not Keep", M.state_root(M.apply(s, patch)) != M.state_root(M.apply(s, rank.keep("norm", 48))))
    check("a fit's patch holds gradient labels", set(patch.op_tools()) == {"gradient"})
    empty, record = A.reset_fit({}, cfg)
    check("a zero-size mask changes nothing", empty.size() == 0 and record["mask_size"] == 0)
    still, record = A.fit_on(support, patch, {**cfg, "lr": 0.0})
    check("LR 0 keeps the values, with no warmup drift", M.state_root(M.apply(s, still)) == M.state_root(M.apply(s, patch)))
    noisy, record = A.fit_on(support, patch, {**cfg, "lr": 0.0, "noise": 0.5})
    check("noise applies at gradient time and is never stored", M.state_root(M.apply(s, noisy)) == M.state_root(M.apply(s, patch)))
    moved, _ = A.fit_on(support, patch, {**cfg, "noise": 0.5})
    plain, _ = A.fit_on(support, patch, cfg)
    check("noise moves the fit", M.state_root(M.apply(s, moved)) != M.state_root(M.apply(s, plain)))
    table = A.svd_table(s, f, "cpu")
    begin = A.keep_svd(table, 100)
    fitted, record = A.reset_lowrank(begin, cfg)
    check("a Reset of components keeps (m + n)·r", fitted.size() == begin.size() and M.validate(fitted, shapes, 100) == begin.size())
    check("the factors moved from U = 0", any(np.abs(fitted.arrays[op["U"]]).sum() > 0 for op in fitted.ops))
    check("a factor fit holds gradient labels", set(fitted.op_tools()) == {"gradient"})
    held, _ = A.reset_lowrank(begin, {**cfg, "lr": 0.0})
    check("Reset of components starts at U = 0 and V at the component", all(np.abs(held.arrays[op["U"]]).sum() == 0 and (held.arrays[op["V"]] == begin.arrays[op["V"]]).all() for op in held.ops))
    both_move, _ = A.factor_fit(begin, cfg)
    check("a factor fit moves U and V", all((both_move.arrays[op["U"]] != begin.arrays[op["U"]]).any() and (both_move.arrays[op["V"]] != begin.arrays[op["V"]]).any() for op in begin.ops))
    check("a factor fit leaves the working state at S", M.state_root(M.state_of(lib.work_model())) == M.state_root(s))
    check("noise on factors is never stored", all((A.factor_fit(begin, {**cfg, "lr": 0.0, "noise": 0.5})[0].arrays[k] == v).all() for k, v in begin.arrays.items()))
    moved_a, _ = A.factor_fit(begin, {**cfg, "noise": 0.5})
    moved_b, _ = A.factor_fit(begin, cfg)
    check("noise moves a factor fit", any((moved_a.arrays[k] != moved_b.arrays[k]).any() for k in begin.arrays))
    zero = M.Patch(begin.ops, {k: np.zeros_like(v) for k, v in begin.arrays.items()}, begin.tools)
    check("both factors at 0 hold no gradient", np.abs(A.factor_fit(zero, {**cfg, "lr": 0.0})[0].arrays[begin.ops[0]["U"]]).sum() == 0)
    pred = "model.local_encoder.boundary_predictor_module.q_proj_layer.weight"      # behind the hard boundary decision: no gradient (SPEC C63)
    with_pred = {**support, pred: torch.arange(10)}
    reset, record = A.reset_fit(with_pred, cfg)
    check("C63: a reset fit whose support holds 10 predictor entries leaves them at S's values, drops them from the patch and N, and records them",
          record["no_gradient_tensors"] == {pred: {"support_entries": 10, "dropped_at_S_value": 10, "kept_untrained": 0}} and reset.size() == 48
          and pred not in {op["tensor"] for op in reset.ops} and M.state_root(M.state_of(lib.work_model())) == M.state_root(M.apply(s, reset)), record.get("no_gradient_tensors"))
    gen = np.random.default_rng(5)
    pred_op = M.Patch([*begin.ops, {"op": "lowrank", "tensor": pred, "U": "pu", "V": "pv"}],
                      {**begin.arrays, "pu": gen.normal(size=(H_SIZE, 1)).astype(np.float32), "pv": gen.normal(size=(H_SIZE, 1)).astype(np.float32)},
                      [*begin.tools, "closed-form"])
    reset_c, record = A.reset_lowrank(pred_op, cfg)
    check("C63: a reset of components with an op on the predictor drops that op, whose U stays 0 and holds S, with its numbers, and records it",
          record["no_gradient_tensors"] == {pred: {"stored_numbers": 2 * H_SIZE, "dropped_at_S_value": True, "kept_untrained": False}}
          and reset_c.size() == begin.size() and pred not in {op["tensor"] for op in reset_c.ops}, record.get("no_gradient_tensors"))
    kept_c, record = A.factor_fit(pred_op, cfg)
    check("C63: a factor fit from a written op on the predictor keeps it untrained, its factors as written, and N counts it",
          record["no_gradient_tensors"][pred]["kept_untrained"] and kept_c.size() == pred_op.size()
          and all((kept_c.arrays[op["U"]] == pred_op.arrays["pu"]).all() and (kept_c.arrays[op["V"]] == pred_op.arrays["pv"]).all() for op in kept_c.ops if op["tensor"] == pred))
    f_big = {**f, pred: s[pred] + 3.0 * torch.eye(H_SIZE)}             # a donor whose predictor change the svd candidates rank among the top
    big = A.Rankings(s, f_big, 1000, "cpu", seed=1)
    old_start, new_start = big.keep("svd", 64), big.keep("svd", 64, fit=True)
    old_fit, _ = A.reset_lowrank(old_start, cfg)
    new_fit, record = A.selected(A.reset_lowrank, new_start, big.left_out("svd"), cfg)
    check("C63 (sixth review U1): at 64 numbers the svd candidates take a predictor component, and its reset ends at 48; a fit arm's candidates leave "
          "the predictor out, so the reset holds exactly 64 trainable numbers, drops nothing, and its record names the tensors left out",
          pred in {op["tensor"] for op in old_start.ops} and old_fit.size() == 48 and new_start.size() == new_fit.size() == 64
          and not {op["tensor"] for op in new_fit.ops} & set(B.unreached(s)) and record["no_gradient_tensors"] == {}
          and record["left_out_of_candidates"] == [pred.replace("q_proj", "k_proj"), pred], (old_fit.size(), new_fit.size(), record.get("left_out_of_candidates")))
    raises("C63: a selector-built start that still holds a predictor component stops the fit", AssertionError,
           lambda: A.selected(A.reset_lowrank, old_start, [], cfg))
    copy_model = copy.deepcopy(lib.model("S"))
    before_pred = M.state_of(copy_model)[pred].clone()
    dense = A.dense_fit(copy_model, lib._fit_rows("d_c", B.cute_style_row), {**cfg, "max_tokens": 1})
    check("C63: F′'s dense fit lists the predictor's two tensors as reached by no gradient and leaves them as they were",
          set(dense["no_gradient_tensors"]) == {pred, pred.replace("q_proj", "k_proj")} and torch.equal(M.state_of(copy_model)[pred], before_pred), dense.get("no_gradient_tensors"))
    gated = M.Patch([*reset.ops, {"op": "sparse", "tensor": pred, "idx": "gi", "values": "gv"}],
                    {**reset.arrays, "gi": np.arange(4, dtype=np.int64), "gv": (s[pred].view(-1)[:4] + 0.5).numpy().astype(np.float32)}, [*reset.tools, "closed-form"])
    small, log = lib.prune(gated, "gates", items=job.dev[:4], steps=3, penalty=1.0, lr=0.5)
    check("C63: pruning by gates keeps an op the loss cannot reach whole, since no gradient can price it, and the log names it",
          log["no_gradient_tensors"] == [pred] and sum(len(small.arrays[op["idx"]]) for op in small.ops if op["tensor"] == pred) == 4, log.get("no_gradient_tensors"))
    candidates = A.scalar_candidates(s, job.dev[:8])
    check("`scalar`: 20 entries × 3 doses × 2 signs", len(candidates) == 120 and all(c["patch"].size() == 1 for c in candidates))
    check("`scalar` reads both signs", {c["sign"] for c in candidates} == {1, -1} and {c["tensor"] for c in candidates} <= {A.HEAD, A.NORM})
    check("`scalar` picks by gradient on the two tensors", M.validate(candidates[0]["patch"], shapes, 1) == 1)
    row = A.row_support(shapes)
    check("`row`: 4 bytes, 2 class rows each, H values a row", A.count(row) == 8 * H_SIZE and set(row) == {A.HEAD})
    check("`row` holds the class and its boundary form", {int(i) // H_SIZE for i in row[A.HEAD]} == {ord(c) + 4 for c in 'YN "'} | {ord(c) + 264 for c in 'YN "'})
    patch, _ = A.gains_only(shapes, 10 ** 9, job.dev[:4], cfg)
    check("gains-only at all gains", patch.size() == 2 * H_SIZE * DC.N_BODY_LAYERS)
    patch, _ = A.gains_only(shapes, 10, job.dev[:4], cfg)
    check("gains-only under all gains takes the top coordinates", patch.size() == 10 and all("layernorm" in op["tensor"] for op in patch.ops))
    swaps = A.swap_states(s, f)
    check("11 swap states", len(swaps) == 11)
    check("a swap of an empty part equals S by hash", M.state_root(swaps["empty"]) == M.state_root(s))
    check("leave-one-out of nothing left is F", M.state_root(M.compose(s, f, M.PARTS)) == M.state_root(f))
    check("the swaps split the parts", M.state_root(M.compose(swaps["single_body"], f, [p for p in M.PARTS if p != "body"])) == M.state_root(f))
    check("leave-one-out holds S on its part and F elsewhere", all(torch.equal(swaps["loo_body"][k], (s if M.part_of(k) == "body" else f)[k]) for k in s))
    line = A.alpha_states(s, f, M.PARTS)
    check("α line in 0.1 steps, 0 equals S, 1 equals F", len(line) == 11 and M.state_root(line[0.0]) == M.state_root(s) and M.state_root(line[1.0]) == M.state_root(f))
    check("N of a reference reads as all entries", A.all_entries(s) == sum(t.numel() for t in s.values()) and A.all_entries(s, ["body"]) < A.all_entries(s))


def test_matched_script(job):
    """The matched comparison script (infra/pg/bytegraft_matched_grad_script.json, `launch_editor.sh matched`), its three cells run as the
    kernel runs them, in the job's booted library on ArmsBolmo (Bolmo's body tensors, attention included), for each of its four arms:
    it runs, the saved patch's N is what the validator counts and at most SIZE, the seed changes the random arm's neurons, the lora arm
    starts at S with one rank on every 2-D body weight, the lora_svd arm starts at keep_svd's components of Δ on those tensors, and the
    factor fits move the factors and log their data ids as `fit` does. The harness runs the neuron arms through check and commit."""
    import contextlib
    import io
    from infra.aws_pg.jobs.bytegraft_editor import fill_script
    from infra.pg import bytegraft_lib as lib
    s, f, shapes = job.s, job.f, job.shapes
    script = json.loads((pathlib.Path(__file__).resolve().parents[3] / "infra" / "pg" / "bytegraft_matched_grad_script.json").read_text())
    body2d = sorted(k for k, v in s.items() if k.startswith("model.layers.") and v.ndim == 2)
    parts = {k.split(".")[-2] for k in body2d}
    check("the low-rank arms take q, k, v, o, gate, up and down of every body layer", len(body2d) == 7 * DC.N_BODY_LAYERS
          and parts == {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}, sorted(parts))
    per_rank = sum(sum(s[k].shape) for k in body2d)
    outbox, fit_log = pathlib.Path(lib.cfg["outbox"]), pathlib.Path(lib.cfg["scratch"]) / "fit_log.jsonl"

    def run(arm: str, seed: int, size: int, fits: str = "400:0,400:1", fp32: int = 0, kinds: str = "all", layers: str = "all") -> tuple:
        shutil.rmtree(outbox / f"matched_{arm}", ignore_errors=True)
        ns, printed = {}, []
        exec("import infra.pg.bytegraft_lib as bytegraft_lib\nfrom infra.pg.bytegraft_lib import *", ns)
        lib.reset()                       # the editor job's kernel starts at the empty patch, so the working state is S
        logged = len(read_lines(fit_log))
        sets = [f"SIZE={size}", f"FITS={fits}", f"ARM={arm}", f"SEED={seed}", f"FP32={fp32}", f"KINDS={kinds}", f"LAYERS={layers}"]
        for i, step in enumerate(x for x in fill_script(script, sets) if "python" in x):
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                exec(step["python"], ns)
            printed.append(buf.getvalue())
            if i == 0:
                begin = ns["P"]
        saved = M.Patch.read(outbox / f"matched_{arm}")
        n = M.validate(saved, shapes, size)
        check(f"matched {arm}: the saved patch's N is the validator's, the printed N, at most SIZE, after two logged fits",
              n == saved.size() == int(printed[2].split()[-1]) <= size and len(read_lines(fit_log)) == logged + 2, (n, printed[2], size))
        return ns, begin, saved, printed

    neuron_size, drawn = 3 * H_SIZE, {}
    for arm, seed in (("grad", 0), ("random", 0), ("random", 1)):
        ns, _, saved, printed = run(arm, seed, 10 * neuron_size + 5)
        head = printed[0].split()
        # F's values equal S's at some of ArmsBolmo's table entries, so the written patch holds fewer entries than the support
        check(f"matched {arm}: 10 whole neurons' F values written, then fitted on their support", head[:3] == [arm, "10", str(10 * neuron_size)]
              and 0 < int(head[3]) <= 10 * neuron_size and 0 < saved.size() <= 10 * neuron_size, printed[0])
        drawn[arm, seed] = {(r["layer"], r["neuron"]) for r in ns["rk"]}
    check("matched random: another seed draws other neurons", drawn["random", 0] != drawn["random", 1] and len(drawn["random", 1]) == 10)
    good_state, good_model = lib.state, lib.model

    def no_f(fn):
        def guarded(name):
            if name == "F":
                raise AssertionError("an arm that must never read F read it")
            return fn(name)
        return guarded
    lib.state, lib.model = no_f(good_state), no_f(good_model)
    try:
        ns, _, saved, printed = run("random_ce", 0, 10 * neuron_size + 5)
        raises("matched random_ce: registered failing input: the same guard stops the random arm, which copies F's values", AssertionError,
               lambda: run("random", 0, 10 * neuron_size + 5))
    finally:
        lib.state, lib.model = good_state, good_model
    head = printed[0].split()
    check("matched random_ce: with F's state and model raising on any read, the random arm's neurons for the same seed, the patch S on every entry "
          "before the fit (N 0), then fitted with w_kl 0 on their support", head[:4] == ["random_ce", "10", str(10 * neuron_size), "0"]
          and {(r["layer"], r["neuron"]) for r in ns["rk"]} == drawn["random", 0] and printed[1].count("'w_kl': 0.0") == 2
          and 0 < saved.size() <= 10 * neuron_size and printed[1].count("'loss weights': {'kl_F': 0.0, 'ce': 0.5, 'anchor_S': 0.2}") == 2, (printed[0][:120], printed[1][:400]))
    ns, begin, saved, printed = run("lora", 0, 3 * per_rank + 5, fits="400:0:1e-5,400:1:1e-5")
    check("matched lora: rank 3 on every 2-D body weight, the largest under SIZE, (m + n)·r in all", printed[0].split()[:3] == ["lora", "rank", "3"]
          and sorted(op["tensor"] for op in begin.ops) == body2d and all(begin.arrays[op["U"]].shape[1] == 3 for op in begin.ops)
          and begin.size() == 3 * per_rank, printed[0])
    check("matched lora: U = 0 and V random, so the start is S", all(not begin.arrays[op["U"]].any() and begin.arrays[op["V"]].any() for op in begin.ops)
          and M.state_root(M.apply(s, begin)) == M.state_root(s))
    check("matched lora: the factor fits moved U from 0 and kept N, in LoRA's form at α = 32 (scale α/r = 32/3 here)", saved.size() == begin.size()
          and any(saved.arrays[op["U"]].any() for op in saved.ops) and "alpha 32" in printed[0] and printed[1].count(f"'scales': [{32 / 3}]") == 2, printed[1][:300])
    one = M.Patch([{"op": "lowrank", "tensor": k, "U": f"u{i}", "V": f"v{i}"} for i, k in enumerate(body2d[:2])],
                  {**{f"u{i}": np.zeros((s[k].shape[0], 1), np.float32) for i, k in enumerate(body2d[:2])},
                   **{f"v{i}": np.full((s[k].shape[1], 1), 0.3, np.float32) for i, k in enumerate(body2d[:2])}})
    step = {"steps": 1, "batch_c": 2, "batch_o": 2, "max_tokens": 10 ** 6, "lr": 1e-2, "warmup": 0.0}
    plain_u, peft_u = lib.factor_fit(one, step)[0], lib.factor_fit(one, step, alpha=32)[0]
    held_u = lib.factor_fit(one, {**step, "lr": 0.0}, alpha=32)[0]
    ratio = [float(np.abs(peft_u.arrays[f"u{i}"]).sum() / np.abs(plain_u.arrays[f"u{i}"]).sum()) for i in range(2)]
    check("factor_fit with alpha (LoRA's form): at rank 1 one step from U = 0 stores 32 times the U of the plain form within 1% (Adam moves U by the "
          "rate in both, up to its eps on entries with a tiny gradient, and the patch stores (α/r) U), V unmoved in both; at rate 0 the patch comes back bit for bit",
          all(abs(x / 32 - 1) < 0.01 for x in ratio) and all(np.array_equal(p.arrays[f"v{i}"], one.arrays[f"v{i}"]) for p in (plain_u, peft_u) for i in range(2))
          and all(np.array_equal(held_u.arrays[k], one.arrays[k]) for k in one.arrays), ratio)
    raises("matched lora: a SIZE under one rank on every tensor raises", AssertionError, lambda: run("lora", 0, per_rank - 1, fits="400:0:1e-5"))
    raises("matched lora: a fit without a rate is refused for the lora arms (review C6)", AssertionError, lambda: run("lora", 0, 3 * per_rank + 5))
    plain = float(np.sqrt(sum((saved.arrays[op["U"]] ** 2).sum() for op in saved.ops)))
    _, _, fast, printed = run("lora", 0, 3 * per_rank + 5, fits="400:0:1e-3,400:1:1e-3", fp32=1)
    moved = float(np.sqrt(sum((fast.arrays[op["U"]] ** 2).sum() for op in fast.ops)))
    check("matched lora: a fit's lr from FITS (tokens:seed:lr) reaches factor_fit: at 1e-3 U moves about 100 times as far as at fit's 1e-5",
          "'lr': 0.001" in printed[0] and moved > 30 * plain > 0, (moved, plain))
    check("matched lora: each fit prints its record, the loss weights (1.0 KL to F, 0.5 cross entropy, 0.2 anchor to S), the rate, α, the "
          "precision (FP32 = 1 here), the optimizer's weight decay and the clip (review C7, C8)", printed[1].count("'loss weights': {'kl_F': 1.0, 'ce': 0.5, 'anchor_S': 0.2}") == 2
          and printed[1].count("'alpha': 32") == 2 and printed[1].count("'precision': 'fp32'") == 2 and printed[1].count("'weight_decay': 0.0") == 2
          and printed[1].count("'clip': 0.5") == 2 and printed[1].count("'lr': 0.001") >= 2, printed[1][-600:])
    # The editor's tools against the lora arm (2026-11-10): write_lowrank_init on every 2-D body weight, then fit_terms with alpha=32 and the
    # arm's own fit_cfgs, must train the terms as the arm's factor_fit does, or an editor could lose to LoRA for a tooling reason
    ns, begin, saved, printed = run("lora", 0, per_rank, fits="400:0:1e-3,400:1:1e-3")
    fits = [{**f, **ns["EXTRA"]} for f in ns["FITS"]]

    def editor(alpha) -> tuple:
        lib.reset()
        for k in body2d:
            lib.write_lowrank_init(k, "dry run: the lora arm's start, one term on each 2-D body weight")
        start = lib.work_patch()
        for fc in fits:
            lib.fit_terms(fc, alpha=alpha)
        return start, lib.work_patch(), dict(lib._start_state())
    start, done, work = editor(32)
    by_tensor = lambda p: {op["tensor"]: (p.arrays[op["U"]], p.arrays[op["V"]]) for op in p.ops}      # noqa: E731
    want, got, first = by_tensor(saved), by_tensor(done), by_tensor(begin)
    check("write_lowrank_init on every 2-D body weight is the lora arm's start at rank 1, bit for bit: u = 0, v the arm's draw for the same seed, "
          "N = Σ (m + n), the state S", "rank 1 " in printed[0] and start.size() == begin.size() == per_rank and sorted(by_tensor(start)) == body2d
          and all(np.array_equal(by_tensor(start)[k][i], first[k][i]) for k in body2d for i in (0, 1)) and M.state_root(M.apply(s, start)) == M.state_root(s), printed[0])
    check("fit_terms(fit_cfg, alpha=32) on those terms, with the arm's two fit_cfgs one after the other, gives the lora arm's factor_fit patch "
          "and working state bit for bit, U moved from 0", sorted(got) == sorted(want) == body2d and done.size() == saved.size()
          and all(np.array_equal(got[k][i], want[k][i]) for k in body2d for i in (0, 1)) and M.state_root(work) == M.state_root(M.apply(s, saved))
          and any(want[k][0].any() for k in body2d), [k for k in body2d if not np.array_equal(got[k][0], want[k][0])][:3])
    plain = editor(None)[2]
    check("registered failing input: fit_terms without alpha (scale 1) from the same terms and data gives another state", M.state_root(plain) != M.state_root(work))
    lib.reset()
    for k in body2d[:2]:
        lib.write_lowrank_init(k, "dry run: a term that starts at zero change")
    before = lib.work_patch()
    lib.fit_terms({"steps": 1, "batch_c": 2, "batch_o": 2, "max_tokens": 10 ** 6, "lr": 1e-2, "warmup": 0.0}, alpha=32)
    after = lib.work_patch()
    check("fit_terms trains a term that starts at zero change: one step moves u from 0 on each, v unmoved (its gradient is 0 while u = 0), N kept",
          all(after.arrays[op["U"]].any() and np.array_equal(after.arrays[op["V"]], before.arrays[op["V"]]) for op in after.ops) and after.size() == before.size())
    raises("write_lowrank_init: no reason, no write", ValueError, lambda: lib.write_lowrank_init(body2d[0], " "))
    raises("write_lowrank_init: a tensor that is not a 2-D body weight", ValueError, lambda: lib.write_lowrank_init("lm_head.weight", "x"))
    attn_cost =sum(s[k].shape[0] + s[k].shape[1] for k in body2d if ".self_attn." in k) // (4 * DC.N_BODY_LAYERS)
    ns, begin, saved, printed = run("lora_fill", 0, 3 * per_rank + 5 * attn_cost + 3, fits="400:0:1e-5,400:1:1e-5")
    ranks = {op["tensor"]: begin.arrays[op["U"]].shape[1] for op in begin.ops}
    order = sorted((k for k in body2d if ".self_attn." in k), key=lambda k: (int(k.split(".")[2]), k))
    check("matched lora_fill: the attention projections raised one rank each in layer order while one more fits, the rest at lora's rank, the ranks printed",
          {k for k, q in ranks.items() if q == 4} == set(order[:5]) and all(q == 3 for k, q in ranks.items() if k not in order[:5])
          and begin.size() == saved.size() == 3 * per_rank + 5 * attn_cost and printed[0].rstrip().endswith("left 3"), (printed[0][-200:], begin.size()))
    ns, begin, saved, printed = run("lora_svd", 0, 3 * per_rank + 5)
    want = lib.keep_svd(lib.svd_table({k: s[k] for k in body2d}, {k: f[k] for k in body2d}, "cpu"), 3 * per_rank + 5)
    check("matched lora_svd: the start is keep_svd's components of Δ on the 2-D body weights", [op["tensor"] for op in begin.ops] == [op["tensor"] for op in want.ops]
          and all(np.array_equal(begin.arrays[k], want.arrays[k]) for k in want.arrays) and set(op["tensor"] for op in begin.ops) <= set(body2d), printed[0])
    check("matched lora_svd: the factor fits moved the factors and kept N", saved.size() == begin.size() <= 3 * per_rank + 5
          and any(not np.array_equal(saved.arrays[k], begin.arrays[k]) for k in begin.arrays))
    # the tensor filter (KINDS, LAYERS; 2026-11-10): the same form on fewer tensors, the rank the largest under SIZE over those tensors
    pick = {"attention": (lambda k: ".self_attn." in k, "all", 64), "mlp": (lambda k: ".mlp." in k, "all", 48),
            "all": (lambda k: 8 <= int(k.split(".")[2]) <= 15, "8-15", 56),
            "q,k": (lambda k: k.split(".")[-2] in ("q_proj", "k_proj") and int(k.split(".")[2]) <= 1, "0-1", 4)}
    for kinds, (keep, layers, count) in pick.items():
        chosen = [k for k in body2d if keep(k)]
        per = sum(sum(s[k].shape) for k in chosen)
        ns, begin, saved, printed = run("lora", 0, 2 * per + 5, fits="400:0:1e-5,400:1:1e-5", kinds=kinds, layers=layers)
        check(f"matched lora, KINDS {kinds} LAYERS {layers}: rank 2 on those {count} tensors alone, N = 2 Σ (m + n) over them, before and after the fits, "
              "the filter printed", len(chosen) == count and sorted(op["tensor"] for op in begin.ops) == chosen == sorted(op["tensor"] for op in saved.ops)
              and begin.size() == saved.size() == 2 * per and printed[0].split()[:3] == ["lora", "rank", "2"] and f"kinds {kinds} layers {layers}" in printed[0],
              (printed[0][:160], begin.size(), 2 * per))
    ns, begin, saved, printed = run("lora_svd", 0, 10 ** 6, kinds="mlp", layers="0-3")
    check("matched lora_svd, KINDS mlp LAYERS 0-3: Δ's components on those 12 tensors only", {op["tensor"] for op in begin.ops}
          <= {k for k in body2d if ".mlp." in k and int(k.split(".")[2]) <= 3} and len({op["tensor"] for op in begin.ops}) == 12, printed[0][:200])
    raises("matched: registered failing input, a neuron arm with a tensor filter is refused", AssertionError,
           lambda: run("grad", 0, 10 * neuron_size + 5, kinds="attention"))
    raises("matched: an unknown kind is refused", AssertionError, lambda: run("lora", 0, 3 * per_rank + 5, fits="400:0:1e-5,400:1:1e-5", kinds="qkv"))
    raises("matched: a layer range outside the body is refused", AssertionError,
           lambda: run("lora", 0, 3 * per_rank + 5, fits="400:0:1e-5,400:1:1e-5", layers=f"8-{DC.N_BODY_LAYERS}"))
    bolmo = {"attention": 64 * (2048 + 2048), "mlp": 48 * (2048 + 8192), "layers 8-15": 8 * (4 * (2048 + 2048) + 3 * (2048 + 8192))}
    check("Bolmo's sizes for the filtered LoRA runs at SIZE 1,000,000: attention 262,144 a rank, so rank 3 and N 786,432; MLP 491,520, rank 2, N 983,040; "
          "layers 8 to 15 376,832, rank 2, N 753,664; all 112 tensors 753,664, rank 1",
          {k: (v, 10 ** 6 // v, 10 ** 6 // v * v) for k, v in bolmo.items()} == {"attention": (262144, 3, 786432), "mlp": (491520, 2, 983040),
                                                                                  "layers 8-15": (376832, 2, 753664)}
          and 10 ** 6 // (bolmo["attention"] + bolmo["mlp"]) == 1 and bolmo["attention"] + bolmo["mlp"] == 753664)
    lib.reset()


def read_lines(path: pathlib.Path) -> list:
    return path.read_text().splitlines() if path.exists() else []


READS_ADDITIVE = r'''
gen = torch.Generator().manual_seed(3)
W_ = {k: torch.rand(len(items), generator=gen, dtype=torch.float64) for k in body}
D_ = {k: F_[k].double() - S_[k].double() for k in body}

def share(theta):
    """Each body tensor's realized share of F − S in theta: 0 at S, 1 at F, a at S + a(F − S)."""
    return {k: float(((theta[k].double() - S_[k].double()) * D_[k]).sum() / (D_[k] ** 2).sum()) for k in body}

def additive(t):
    return sum(W_[k] * t[k] for k in body)

def read_state(theta):
    return [(float(x), 0) for x in additive(share(theta))]
'''
READS_BOTH = READS_ADDITIVE + r'''
C_ = 1 + torch.rand(len(items), generator=gen, dtype=torch.float64)

def read_state(theta):
    """The additive value plus a term that needs F's attention in block 2 and F's MLP in block 1 together."""
    t = share(theta)
    both = np.mean([t[k] for k in in_block(attn, 2)]) * np.mean([t[k] for k in in_block(mlp, 1)])
    return [(float(x), 0) for x in additive(t) + C_ * both]
'''


def test_reads_script(job):
    """The reads script (infra/pg/bytegraft_reads_script.json, `launch_editor.sh reads`), its cells run as the kernel runs them, in the job's
    booted library on ArmsBolmo (16 body layers with attention, F − S nonzero in every body tensor), with S's and F's dev rows beside a copy
    of dev.jsonl. With the real readout: every state read on the items S gets wrong and F gets right, S through the working model equal to
    S's own model, reads.json whole. With a fake readout whose value is exactly additive over body tensors (each tensor's realized share
    of F − S, weighted per item): every interaction cell 0 with its interval, the dose line straight. With that value plus a term that needs
    F's attention in block 2 and F's MLP in block 1 together: that cell alone above 0, by the term's mean, its interval above 0."""
    import contextlib
    import io
    from infra.aws_pg.jobs.bytegraft_editor import fill_script
    from infra.pg import bytegraft_lib as lib
    from infra.pg import bytegraft_scorer as bs
    script = json.loads((pathlib.Path(__file__).resolve().parents[3] / "infra" / "pg" / "bytegraft_reads_script.json").read_text())
    cells = [x["python"] for x in fill_script(script, ["BLOCKS=0-3,4-7,8-11,12-15"]) if "python" in x]
    check("the reads script holds no check and no commit", not any("check" in x or "commit" in x for x in script))
    held, folder = lib.cfg["dev"], pathlib.Path(lib.cfg["scratch"]) / "reads_in"
    folder.mkdir(exist_ok=True)
    shutil.copyfile(held, folder / "dev.jsonl")
    rows = {n: lib.score_dev(lib.state(n))["rows"] for n in ("S", "F")}
    for n in ("S", "F"):
        bs.write_rows(rows[n], folder / f"dev_rows_{n}.parquet")
    want = sorted(s["id"] for s, f in zip(rows["S"], rows["F"]) if not s["correct"] and f["correct"])
    lib.cfg["dev"] = str(folder / "dev.jsonl")

    def run(fake=None) -> tuple:
        ns, printed = {}, []
        exec("import infra.pg.bytegraft_lib as bytegraft_lib\nfrom infra.pg.bytegraft_lib import *", ns)
        for i, code in enumerate(cells):
            if i == 1 and fake is not None:
                exec(fake, ns)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                exec(code, ns)
            printed.append(buf.getvalue())
        return json.loads((pathlib.Path(lib.cfg["scratch"]) / "reads.json").read_text()), printed

    out, printed = run()
    n, names = len(out["items"]), list(out["states"])
    check("reads: the items are the dev items S gets wrong and F gets right", sorted(x["id"] for x in out["items"]) == want and n > 0, (n, len(want)))
    check("reads: S, 30 dose states, 4 + 4 + 16 depth states, each read on every item", len(names) == 1 + 30 + 24
          and all(len(v["logodds"]) == len(v["top"]) == n for v in out["states"].values()), names)
    check("reads: S through the working model equals S's own model on its parse, item by item", out["checks"]["identity_max_abs"] == 0.0
          and out["states"]["S"]["logodds"] == out["checks"]["S_own_model"])
    check("reads: the whole body at α 1 is F's body tensors, the attention and MLP sets split it", out["states"]["body@1.0"]["tensors"]
          == out["states"]["attention@1.0"]["tensors"] + out["states"]["mlp@1.0"]["tensors"] == 11 * DC.N_BODY_LAYERS)
    check("reads: a 4 × 4 interaction table, each value inside its interval", len(out["interaction"]) == 4 and all(len(r) == 4 and all(c["lo"] <= c["interaction"] <= c["hi"] for c in r) for r in out["interaction"]))
    out, _ = run(READS_ADDITIVE)
    cells_flat = [c for r in out["interaction"] for c in r]
    check("reads, additive fake: every interaction cell is 0, interval included", all(max(abs(c["interaction"]), abs(c["lo"]), abs(c["hi"])) < 1e-9 for c in cells_flat),
          [c["interaction"] for c in cells_flat])
    whole = out["dose"]["body"]["1.0"]
    check("reads, additive fake: S reads 0 and the dose line is straight", out["states"]["S"]["mean"] == 0.0
          and all(abs(v - float(a) * whole) <= 1e-3 * abs(whole) for a, v in out["dose"]["body"].items()), out["dose"]["body"])
    out, _ = run(READS_BOTH)
    hot = out["interaction"][2][1]
    others = [c for i, r in enumerate(out["interaction"]) for j, c in enumerate(r) if (i, j) != (2, 1)]
    check("reads, fake needing both parts: attention block 2 with MLP block 1 alone is above 0, by the term's mean, its interval above 0",
          hot["lo"] > 0 and abs(hot["interaction"] - float(np.mean(hot["per_item"]))) < 1e-12 and 1.0 < hot["interaction"] < 2.0
          and all(max(abs(c["interaction"]), abs(c["lo"]), abs(c["hi"])) < 1e-9 for c in others), (hot["interaction"], hot["lo"]))
    lib.cfg["dev"] = held


COMP_PLANTED = r'''
gen = torch.Generator().manual_seed(3)
W_ = 0.5 + torch.rand(len(items), generator=gen, dtype=torch.float64)

def read_state(theta):
    """Planted: every item reads its weight while the planted tensor holds P0's term, and 0 when it holds S's; no other term moves it."""
    on = not torch.equal(theta[PLANTED], S_[PLANTED])
    return [(float(w) if on else 0.0, 0) for w in W_]
'''


def test_components_script(job):
    """The components script (infra/pg/bytegraft_components_script.json, `launch_editor.sh components`), its cells run as the kernel runs them,
    in the job's booted library on ArmsBolmo, whose body has exactly Bolmo's 112 2-D weights (7 per layer, 16 layers). P0 is a planted
    low-rank patch, one rank-1 term per 2-D body weight: the term on one layer's gate_proj raises the table entries of that layer above 0
    (so it alone moves `decode`, on the character items whose entry lies there), and the other 111 are small and leave rows 0 to 3 of every
    gate_proj, the table, alone. With the real readout: S, P0, P0 without each term and each group read on every item S gets wrong and F
    gets right, each state exactly apply(S, P0.select(kept)), S through the working model equal to S's own model, P0 on the subset equal to
    the commit's own rows (the known number), N of every kept set the sum of (m + n) over its terms, the refit at 32 saved and valid, the
    output files copied to out/. With a planted readout that only the gain term moves: it ranks first and alone has a drop, removing it reads
    S, every top k keeps P0's decode score, a random k keeps it exactly when it holds that term and reads S's otherwise; kept alone it
    gives P0's score and removed it gives S's. Goal text v7's tools against the script: `term_effect` on P0's working state equals the
    script's states item by item, and `fit_terms(alpha=32)` equals the script's refit (`factor_fit` at alpha 32) bit for bit."""
    import contextlib
    import io
    from infra.aws_pg.jobs.bytegraft_editor import fill_script
    from infra.pg import bytegraft_lib as lib
    from infra.pg import bytegraft_scorer as bs
    s, shapes = job.s, job.shapes
    script = json.loads((pathlib.Path(__file__).resolve().parents[3] / "infra" / "pg" / "bytegraft_components_script.json").read_text())
    kinds = [next(k for k in x if k in ("python", "check", "commit", "text")) for x in script]
    check("components: five cells, then one check and one commit of the saved refit, then two messages with no tool call",
          kinds == ["python"] * 5 + ["check", "commit", "text", "text"] and script[5]["check"] == script[6]["commit"]["patch"] == "components_top32_refit")
    raises("components: PER_TASK and REFIT must be given", ValueError, lambda: fill_script(script, ["PER_TASK=4"]))
    cells = [x["python"] for x in fill_script(script, ["PER_TASK=3", "REFIT=400:0:1e-4"]) if "python" in x]
    body2d = sorted(k for k, v in s.items() if k.startswith("model.layers.") and v.ndim == 2)
    check("components: the fake's body holds Bolmo's 112 2-D weights", len(body2d) == 112)
    held = {k: lib.cfg[k] for k in ("dev", "start_patch")}
    folder, outbox = pathlib.Path(lib.cfg["scratch"]) / "components_in", pathlib.Path(lib.cfg["outbox"])
    folder.mkdir(exist_ok=True)
    shutil.copyfile(held["dev"], folder / "dev.jsonl")
    lib.cfg["dev"] = str(folder / "dev.jsonl")
    dev = lib.dev_items()
    rows = {n: lib.score_dev(lib.state(n))["rows"] for n in ("S", "F")}
    for n in ("S", "F"):
        bs.write_rows(rows[n], folder / f"dev_rows_{n}.parquet")
    rng = np.random.default_rng(20261105)          # the script's subset rule, so the planted layer can be chosen where the subset has room
    sub = set()
    for task in sorted({x["task"] for x in dev}):
        of = [x["id"] for x in dev if x["task"] == task]
        sub |= {of[i] for i in rng.choice(len(of), 3, replace=False).tolist()}
    subset = [x for x in dev if x["id"] in sub]
    C = lambda p: lib.score_dev(p, subset)["totals"]["C"]       # noqa: E731
    gate = lambda L: f"model.layers.{L}.mlp.gate_proj.weight"   # noqa: E731

    def gain_term(L):
        u = np.zeros((s[gate(L)].shape[0], 1), np.float32)
        u[:TABLE_NEURONS] = 1.0                    # the table entries are ±0.5, so S + 1 holds every entry of rows 0 to 3 above 0
        return u, np.ones((s[gate(L)].shape[1], 1), np.float32)
    base = C(M.Patch())
    room = {L: C(M.Patch([{"op": "lowrank", "tensor": gate(L), "U": "u", "V": "v"}], dict(zip(("u", "v"), gain_term(L))))) - base
            for L in range(DC.N_BODY_LAYERS)}
    L_star = max(room, key=lambda L: (room[L], -L))
    planted = gate(L_star)
    check("components: the planted gain term has room on the subset (its layer holds character items S gets wrong)", room[L_star] > 0, room)
    gen = torch.Generator().manual_seed(11)
    ops, arrays = [], {}
    for i, k in enumerate(body2d):
        m_, n_ = s[k].shape
        if k == planted:
            arrays[f"u{i}"], arrays[f"v{i}"] = gain_term(L_star)
        else:
            u = 0.01 * torch.randn(m_, 1, generator=gen)
            if k.endswith("mlp.gate_proj.weight"):
                u[:TABLE_NEURONS] = 0.0               # off the table: these terms leave `decode` as it is
            arrays[f"u{i}"], arrays[f"v{i}"] = u.numpy(), (0.01 * torch.randn(n_, 1, generator=gen)).numpy()
        ops.append({"op": "lowrank", "tensor": k, "U": f"u{i}", "V": f"v{i}"})
    P0 = M.Patch(ops, arrays, ["gradient"] * len(ops))
    start = folder / "start"
    shutil.rmtree(start, ignore_errors=True)
    P0.write(start)
    bs.write_rows(lib.score_dev(P0)["rows"], start / "items.parquet")      # the commit's own dev rows, as a commit folder holds them
    lib.cfg["start_patch"] = str(start)
    star = next(i for i, op in enumerate(ops) if op["tensor"] == planted)
    p0_C = C(P0)
    check("components: kept alone the gain term gives P0's decode score on the subset, and P0 without it gives S's",
          C(P0.select([star])) == p0_C > base and C(P0.select([i for i in range(112) if i != star])) == base, (C(P0.select([star])), p0_C, base))

    def run(fake=None) -> tuple:
        shutil.rmtree(outbox / "components_top32_refit", ignore_errors=True)
        ns, printed = {"PLANTED": planted}, []
        exec("import infra.pg.bytegraft_lib as bytegraft_lib\nfrom infra.pg.bytegraft_lib import *", ns)
        lib.reset()
        for i, code in enumerate(cells):
            if i == 1 and fake is not None:
                exec(fake, ns)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                exec(code, ns)
            printed.append(buf.getvalue())
        return ns, json.loads((pathlib.Path(lib.cfg["scratch"]) / "components.json").read_text()), printed

    ns, out, printed = run()
    want = sorted(a["id"] for a, b in zip(rows["S"], rows["F"]) if not a["correct"] and b["correct"])
    n = len(out["items"])
    check("components: the items are the dev items S gets wrong and F gets right", sorted(x["id"] for x in out["items"]) == want and n > 0, (n, len(want)))
    check("components: the subset is 3 items per task drawn by seed 20261105, in file order", out["subset"]["ids"] == [x["id"] for x in subset])
    names = list(out["states"])
    check("components: S, P0, 112 terms removed one at a time, 41 groups (16 layers' attention, 16 layers' MLP, all attention, all MLP, 7 kinds), "
          "each read on every item", len(names) == 2 + 112 + 41 and all(len(v["logodds"]) == n for v in out["states"].values())
          and len(out["groups"]["attention"]) == 64 and len(out["groups"]["mlp"]) == 48 and all(len(out["groups"][f"kind:{k}"]) == 16 for k in
                                                                                                   ("q", "k", "v", "o", "gate", "up", "down")), len(names))
    ns["FULL"] = M.apply(s, P0)                    # part d let go of P0's whole state; `removed` reads it
    roots = all(M.state_root(ns["removed"](st["removed"])) == M.state_root(M.apply(s, P0.select([i for i in range(112) if i not in st["removed"]])))
                for st in out["states"].values() if st["removed"] is not None)
    check("components: every state read is apply(S, P0.select(kept)), by state root (155 states)", roots)
    check("components: S through the working model equals S's own model on its parse, item by item", out["checks"]["identity_max_abs"] == 0.0
          and out["states"]["S"]["logodds"] == out["checks"]["S_own_model"])
    check("components: the rank holds every term once, largest drop first", sorted(r["op"] for r in out["ranks"]) == list(range(112))
          and all(a["drop"] >= b["drop"] for a, b in zip(out["ranks"], out["ranks"][1:])))
    cost = {i: sum(s[k].shape) for i, k in enumerate(body2d)}
    curve = out["curve"]
    check("components: the curve's points (top 4, 8, 16, 32, 64, 112; 16 and 32 at random with seeds 0 and 1), each N the sum of (m + n) over its terms",
          [c["label"] for c in curve] == ["top4", "top8", "top16", "top32", "top64", "top112", "random16_seed0", "random16_seed1", "random32_seed0",
                                          "random32_seed1"] and all(c["N"] == sum(cost[i] for i in c["ops"]) and len(c["ops"]) == c["k"] for c in curve))
    check("components: P0 on the subset (top 112) reproduces the commit's own rows item by item, the known number", out["reproduce"]["items_equal"]
          == out["reproduce"]["items"] == len(subset) and out["reproduce"]["C_here"] == out["reproduce"]["C_commit_rows"] == p0_C, out["reproduce"])
    inside = sorted(set(out["subset"]["ids"]) & set(want))
    check("components (C1): the subset's items that also ranked are named, and every point carries C on the others; S decoded on the subset "
          "equals S's own dev rows (G1)", out["subset"]["ranking_overlap"] == inside and 0 < len(inside) < len(subset)
          and all(c["items_outside_ranking"] == len(subset) - len(inside) for c in curve) and out["reproduce"]["S_differ"] == []
          and out["reproduce"]["S_C_here"] == out["subset"]["S"]["C"], (len(inside), out["reproduce"]["S_differ"]))
    saved = M.Patch.read(outbox / "components_top32_refit")
    top32 = [r["op"] for r in out["ranks"][:32]]
    check("components: the refits keep their terms and N; the saved top-32 refit passes the validator at the sum of (m + n) over its 32 terms",
          [r["label"] for r in out["refit"]] == ["top16_refit", "top32_refit"] and M.validate(saved, shapes, 10 ** 9) == sum(cost[i] for i in top32)
          == out["committed"]["N"] and sorted(op["tensor"] for op in saved.ops) == sorted(body2d[i] for i in top32)
          and all(r["fit"]["scales"] == [32.0] and r["fit"]["lr"] == 1e-4 for r in out["refit"]), out["committed"])
    check("components: guard_proxy for S, P0 and the refit; seconds per part", set(out["guards"]) == {"S", "P0", "top32_refit"}
          and set(out["seconds"]) == {"a", "b", "c", "d", "total"})
    table = pd.read_parquet(pathlib.Path(lib.cfg["scratch"]) / "components_rows.parquet")
    counts = table["state"].value_counts().to_dict()
    check("components: the item rows, the subset per curve point and refit, guard_proxy's set per guard",
          all(counts[c["label"]] == len(subset) for c in curve + out["refit"]) and counts["guard_proxy:S"] == len(lib._set("guard_proxy")))
    copied = pathlib.Path(lib.cfg["scratch"]) / "components_out"
    copied.mkdir(exist_ok=True)
    logs = bs.copy_logs(lib.cfg["scratch"], copied)
    check("components: the scorer copies components.json and components_rows.parquet to out/", logs["components.json"] == "components.json"
          and logs["components_rows.parquet"] == "components_rows.parquet" and json.loads((copied / "components.json").read_text()) == out)

    # goal text v7's tools against this script's numbers (2026-11-10): term_effect on P0's working state is the drop the script read, item by
    # item, to the last bit; fit_terms(alpha=32) on the top-4 terms is factor_fit at alpha 32 on the same patch, bit for bit, and without
    # alpha it is another fit (the registered failing input)
    lib.load_patch(P0)
    dev_by_id = {x["id"]: x for x in lib.dev_items()}
    pairs = [(r["tensor"], i) for r in (out["ranks"][0], out["ranks"][57]) for i in (0, n - 1)]
    effects = [lib.term_effect(t, dev_by_id[out["items"][i]["id"]]) for t, i in pairs]
    check("components: term_effect on P0's working state equals the script's states item by item (with: P0; without: P0 without that term), "
          "to the last bit", all(e["with"] == out["states"]["P0"]["logodds"][i] and e["without"] == out["states"][f"drop:{t}"]["logodds"][i]
                                 for e, (t, i) in zip(effects, pairs)), [(e["with"], e["without"]) for e in effects])
    sub, fit4 = P0.select(sorted(r["op"] for r in out["ranks"][:4])), {"max_tokens": 400, "seed": 0, "lr": 1e-4}
    lib.load_patch(sub)
    lib.fit_terms(fit4, alpha=32)
    by_terms = lib.work_patch()
    by_factor, _ = lib.factor_fit(sub, fit4, alpha=32)
    lib.load_patch(sub)
    lib.fit_terms(fit4)
    plain = lib.work_patch()
    factors = lambda p: {op["tensor"]: (p.arrays[op["U"]], p.arrays[op["V"]]) for op in p.ops}     # noqa: E731
    same = lambda a, b: a.keys() == b.keys() and all(np.array_equal(a[k][0], b[k][0]) and np.array_equal(a[k][1], b[k][1]) for k in a)   # noqa: E731
    check("components: fit_terms(alpha=32) on loaded terms is factor_fit(alpha=32) on that patch, bit for bit, and moved them; fit_terms with no "
          "alpha is another fit", same(factors(by_terms), factors(by_factor)) and not same(factors(by_factor), factors(sub))
          and not same(factors(plain), factors(by_factor)))
    lib.reset()

    # the components refit mode (C2, C3, C5) on this run's own output: its two files as the script's inputs
    refit_script = json.loads((pathlib.Path(__file__).resolve().parents[3] / "infra" / "pg" / "bytegraft_components_refit_script.json").read_text())
    check("components refit mode: two cells, three checks, one commit of the first set, two messages", [next(k for k in x if k in
          ("python", "check", "commit", "text")) for x in refit_script] == ["python"] * 2 + ["check"] * 3 + ["commit", "text", "text"]
          and [x.get("check") for x in refit_script[2:5]] == ["refit_1", "refit_2", "refit_3"] and refit_script[5]["commit"]["patch"] == "refit_1")
    (folder / "script_input").mkdir(exist_ok=True)
    for f in ("components.json", "components_rows.parquet"):
        shutil.copyfile(pathlib.Path(lib.cfg["scratch"]) / f, folder / "script_input" / f)
    top32_components = M.Patch.read(outbox / "components_top32_refit")

    def refit_run(sets: str, fits: str) -> tuple:
        for i in (1, 2, 3):
            shutil.rmtree(outbox / f"refit_{i}", ignore_errors=True)
        ns_ = {}
        exec("import infra.pg.bytegraft_lib as bytegraft_lib\nfrom infra.pg.bytegraft_lib import *", ns_)
        lib.reset()
        for x in fill_script(refit_script, [f"SETS={sets}", f"FITS={fits}"]):
            if "python" in x:
                with contextlib.redirect_stdout(io.StringIO()):
                    exec(x["python"], ns_)
        return ns_, json.loads((pathlib.Path(lib.cfg["scratch"]) / "components_refit.json").read_text())
    raises("components refit mode: SETS and FITS must be given", ValueError, lambda: fill_script(refit_script, ["SETS=top32"]))
    _, ro = refit_run("top32,random32:0,random32:1", "400:0:1e-4")
    sizes = lambda ops: sorted(cost[i] for i in ops)      # noqa: E731
    top_ops = sorted(r["op"] for r in out["ranks"][:32])
    rnd = [ro["sets"][f"random32:{s}"]["ops"] for s in (0, 1)]
    check("components refit mode: top32 is the rank's first 32; random32 at each seed holds as many terms of each size as top32, so the same N, "
          "and the two seeds draw other terms", ro["sets"]["top32"]["ops"] == top_ops and all(sizes(o) == sizes(top_ops) for o in rnd)
          and all(ro["sets"][k]["N"] == sum(cost[i] for i in top_ops) for k in ro["sets"]) and rnd[0] != rnd[1] and rnd[0] != top_ops, ro["sets"])
    first = M.Patch.read(outbox / "refit_1")
    same_factors = lambda a, b: sorted(op["tensor"] for op in a.ops) == sorted(op["tensor"] for op in b.ops) and all(   # noqa: E731
        np.array_equal(a.arrays[x["U"]], b.arrays[y["U"]]) and np.array_equal(a.arrays[x["V"]], b.arrays[y["V"]])
        for x in a.ops for y in b.ops if x["tensor"] == y["tensor"])
    check("components refit mode: top32 refitted with the components run's own REFIT is that run's committed refit bit for bit (the known "
          "number); each refit saved at its N with scale 32; S on the subset reproduced; the components curve on the items outside the ranking",
          same_factors(first, top32_components) and all(M.validate(M.Patch.read(outbox / f"refit_{i}"), shapes, 10 ** 9) == ro["sets"]["top32"]["N"]
                                                        for i in (1, 2, 3))
          and all(r["fits"][0]["scales"] == [32.0] for r in ro["refits"]) and ro["reproduce"]["S_differ"] == []
          and set(ro["components_curve_outside_ranking"]) >= {"top32", "top32_refit", "random16_seed0", "S"} and ro["fit_tokens"] == 400)
    _, ro2 = refit_run("top32,random32:0,top112", "400:0:1e-4,400:1:1e-4")
    check("components refit mode: the fits of FITS run one after the other on each set (the matched-tokens rerun's form), top112 holds every term",
          all(len(r["fits"]) == 2 for r in ro2["refits"]) and ro2["fit_tokens"] == 800 and len(ro2["sets"]["top112"]["ops"]) == 112
          and not same_factors(M.Patch.read(outbox / "refit_1"), top32_components))
    raises("components refit mode: registered failing input, one set (components_3's BG_SETS) is refused by the script's own rule, the lines "
           "launch_editor.sh runs before it launches", AssertionError, lambda: refit_run("top32", "400:0:1e-4"))
    other = folder / "start_other"
    shutil.rmtree(other, ignore_errors=True)
    P0.select(list(range(111))).write(other)
    bs.write_rows(lib.score_dev(P0.select(list(range(111))))["rows"], other / "items.parquet")
    lib.cfg["start_patch"] = str(other)
    raises("components refit mode: registered failing input, a start patch that is not the components run's P0 is refused", AssertionError,
           lambda: refit_run("top32,random32:0,random32:1", "400:0:1e-4"))
    # G1's registered failing input: the commit's own dev rows with one subset item's bytes changed; the known number does not reproduce
    bad = folder / "start_bad"
    shutil.rmtree(bad, ignore_errors=True)
    P0.write(bad)
    commit_rows = pd.read_parquet(start / "items.parquet")
    hit = commit_rows.index[commit_rows["id"] == subset[0]["id"]][0]
    commit_rows.at[hit, "generated"] = bytes(commit_rows.at[hit, "generated"]) + b"z"
    commit_rows.to_parquet(bad / "items.parquet")
    lib.cfg["start_patch"] = str(bad)
    raises("components (G1): registered failing input, the commit's dev rows changed on one subset item stop the run", AssertionError, lambda: run())
    lib.cfg["start_patch"] = str(start)

    ns, out, printed = run(COMP_PLANTED)
    S0, full = out["states"]["S"]["mean"], out["states"]["P0"]["mean"]
    check("components, planted readout: the gain term ranks first and alone has a drop; removing it reads S", out["ranks"][0]["tensor"] == planted
          and out["ranks"][0]["drop"] == full > 0 and all(r["drop"] == 0.0 for r in out["ranks"][1:])
          and out["states"][f"drop:{planted}"]["mean"] == S0 == 0.0, out["ranks"][:2])
    check("components, planted readout: a group removed reads S exactly when it holds the gain term, P0 otherwise",
          all(out["states"][f"drop_group:{g}"]["mean"] == (S0 if star in ops_ else full) for g, ops_ in out["groups"].items()))
    curve, S_C = out["curve"], out["subset"]["S"]["C"]
    check("components, planted readout: every top k keeps P0's decode score; a random k keeps it when it holds the gain term and reads S's when not",
          all(c["C"] == p0_C for c in curve if c["kind"] == "top") and all(c["C"] == (p0_C if star in c["ops"] else S_C) for c in curve if c["kind"] == "random")
          and S_C == base and any(star not in c["ops"] for c in curve if c["kind"] == "random"), [(c["label"], c["C"]) for c in curve])
    lib.cfg.update(held)
    lib.reset()


def test_arms(job):
    from infra.pg import bytegraft_lib as lib
    s, f, shapes = job.s, job.f, job.shapes
    cfg = {**json.loads(FIT), "seed": 3, "lr": 1e-3}
    rank = A.Rankings(s, f, 1000, "cpu", seed=1, items=job.dev[:8])
    p0 = rank.keep("norm", 96)
    head = A.labelled(DC.sparse_patch(A.HEAD, [0, 1], [1.0, 2.0]), "closed-form")
    low = A.keep_svd(A.svd_table(s, f, "cpu"), 100)
    for name in A.ARMS:
        out = A.run_arm(name, p0, s, shapes, cfg, "cpu")
        if out is None:
            check(f"{name}: no legal form only where the arm names none", name == "neighbour_gains")
            continue
        patch, record = out
        n = M.validate(patch, shapes, patch.size())
        check(f"{name} on neurons: a legal patch", n >= 1 and len(patch.op_tools()) == len(patch.ops))
        if name in ("none", "masked_ce", "masked_kl", "masked_kl_anchor", "noise", "closed_form"):
            check(f"{name}: same mask, same N", n == p0.size())
        if name == "lowrank_fit":
            check("low-rank fit at equal size", n <= p0.size())
        if name in ("gain_repair", "gain_fit"):
            check(f"{name}: adds gains on the touched layers", n > p0.size())
    check("the closed form runs on columns and changes them", M.state_root(M.apply(s, A.arm_resolve(p0, s, shapes, cfg)[0])) != M.state_root(M.apply(s, p0)))
    check("the closed form has no form on a head patch", A.arm_resolve(head, s, shapes, cfg) is None)
    solved = A.arm_resolve(low, s, shapes, cfg)
    check("the closed form on low rank keeps N" if solved else "low rank here sits on no Linear", solved is None or solved[0].size() == low.size())
    check("a partial column is not a column", list(A.full_columns(np.array([0, 4, 1]), (2, 4))) == [0])
    check("a patch with one touched layer has neighbours", A.neighbour_layers(M.Patch([{"op": "sparse", "tensor": A.BODY_NEURON.format(3, "gate_proj"), "idx": "i", "values": "v"}], {}), shapes) == [2, 4])
    two = M.Patch([{"op": "sparse", "tensor": A.BODY_NEURON.format(i, "gate_proj"), "idx": "i", "values": "v"} for i in (3, 4)], {})
    check("a touched layer is no neighbour", A.neighbour_layers(two, shapes) == [2, 5])
    plain = A.run_arm("masked_kl_anchor", p0, s, shapes, cfg, "cpu")[0]
    noisy = A.run_arm("noise", p0, s, shapes, cfg, "cpu")[0]
    check("the noise arm differs from the default step", M.state_root(M.apply(s, plain)) != M.state_root(M.apply(s, noisy)))
    check("the last layer stands beside the head", A.gain_layers(head, shapes) == [layer_count(shapes) - 1])
    check("the head's neighbour arm has a layer to take", A.arm_neighbour_gains(head, shapes, cfg) is not None)
    twin = A.shuffled_start(p0, s, 1)
    check("shuffled-support copy: same N", twin.size() == p0.size())
    check("shuffled-support copy: another support, same tensors", A.support_of(twin).keys() == A.support_of(p0).keys() and any(not torch.equal(A.support_of(twin)[k], A.support_of(p0)[k]) for k in A.support_of(p0)))
    p_change = sum(float(((p0.arrays[op["values"]] - s[op["tensor"]].view(-1)[p0.arrays[op["idx"]]].numpy()) ** 2).sum()) for op in p0.ops)
    t_change = sum(float(((twin.arrays[op["values"]] - s[op["tensor"]].view(-1)[twin.arrays[op["idx"]]].numpy()) ** 2).sum()) for op in twin.ops)
    check("shuffled-support copy: same norm", abs(p_change - t_change) < 1e-3 * p_change)
    check("shuffled-support copy: a seed fixes it", M.state_root(M.apply(s, A.shuffled_start(p0, s, 1))) == M.state_root(M.apply(s, twin)))
    check("shuffled-support copy: whole neurons stay whole", A.count(A.support_of(twin)) == p0.size() and bool(A.solvable(twin, lib.work_model(), shapes)))
    other = A.shuffled_start(head, s, 1)
    check("shuffled-support copy: outside the mlp, random entries of the same tensor", other.size() == 2 and {op["tensor"] for op in other.ops} == {A.HEAD})
    low_twin = A.shuffled_start(low, s, 1)
    check("shuffled-support copy of low rank keeps its tensors", low_twin.size() == low.size() and {op["tensor"] for op in low_twin.ops} == {op["tensor"] for op in low.ops})
    grads = A.fit_gradient(p0, A.touched_tensors(p0), 2, cfg)
    swapped = A.swap_support(p0, s, grads, 0.25)
    check("drop and grow holds N", swapped.size() == p0.size() and M.validate(swapped, shapes, p0.size()) == p0.size())
    check("drop and grow moves the support", any(not torch.equal(A.support_of(swapped)[k], A.support_of(p0)[k]) for k in A.support_of(p0)))
    op = swapped.ops[0]
    old = set(p0.arrays[op["idx"]].tolist())
    new = [i for i in swapped.arrays[op["idx"]].tolist() if i not in old]
    check("a grown entry starts at S", all(abs(v - float(s[op["tensor"]].view(-1)[i])) < 1e-7 for i, v in zip(swapped.arrays[op["idx"]].tolist(), swapped.arrays[op["values"]].tolist()) if i in new))
    known = M.Patch([{"op": "sparse", "tensor": A.HEAD, "idx": "i", "values": "v"}], {"i": np.arange(5, dtype=np.int64), "v": (s[A.HEAD].view(-1)[:5] + torch.tensor([0.5, 0.1, 0.9, 0.2, 0.3])).numpy()}, ["closed-form"])
    kept = A.top_atoms(known, s, 2)
    check("top atoms keep the most change, to the number", sorted(kept.arrays["i"].tolist()) == [0, 2])
    dropped = A.swap_support(known, s, {A.HEAD: torch.ones(s[A.HEAD].numel())}, 0.4)
    check("drop and grow drops the least moved", sorted(set(dropped.arrays["i"].tolist()) & set(range(5))) == [0, 2, 4])
    mixed = A.join(p0, low)
    cut = A.top_atoms(mixed, s, 60)
    check("top atoms keep to the cap", 0 < cut.size() <= 60 and M.validate(cut, shapes, 60) == cut.size())
    forced, log = A.reduce_to(p0, s, 30, job.dev[:12], rounds=0)
    check("reduce_to ends by the numbers when pruning stops short", forced.size() <= 30 and log[-1]["method"] == "top_atoms")
    small, log = A.reduce_to(p0, s, 30, job.dev[:12])
    check("reduce_to reaches the cap", small.size() <= 30 and log)
    same, log = A.reduce_to(small, s, 30, job.dev[:12])
    check("a patch at the cap stays", same.size() == small.size() and log == [])
    final, record = next(A.default_replay(p0, s, 10 ** 6, shapes, cfg, job.dev[:12]))
    check("default_replay runs fit, prune, gains", {"fit", "prune", "gains"} <= set(record) and record["prune"]["method"] == "ddmin" and M.validate(final, shapes, 10 ** 6) >= 1)
    passes = A.default_replay(p0, s, p0.size(), shapes, cfg, job.dev[:12])
    tight = [next(passes)[0], next(passes)[0]]
    check("default_replay repeats and stays under the cap", all(x.size() <= p0.size() for x in tight))
    meters = {"variance_ratio": {f"model.layers.{i}": (2.0 if i == 5 else 1.0) for i in range(16)}}
    grown, log = A.gains_within(p0, p0.size() + 2 * H_SIZE, shapes, meters)
    check("gain repair only outside the band, inside the cap", log["layers"] == [5] and grown.size() == p0.size() + 2 * H_SIZE)
    grown, log = A.gains_within(p0, p0.size() + 8 * H_SIZE, shapes, meters)
    check("room past the band buys no more gains", log["layers"] == [5] and grown.size() == p0.size() + 2 * H_SIZE)
    grown, log = A.gains_within(p0, p0.size(), shapes, meters)
    check("no room, no gains", grown is p0 and log["layers"] == [])
    ladder = iter(A.drop_grow(p0, s, cfg, 1))
    a_patch, _ = next(ladder)
    b_patch, _ = next(ladder)
    check("drop_grow yields fits at one size", a_patch.size() == b_patch.size() == p0.size())
    scores = iter([5.0, 1.0, 2.0, 2.0, 2.0])
    bases = []
    original = A.swap_support
    A.swap_support = lambda patch, *rest: (bases.append(patch), original(patch, *rest))[1]
    trial = A.fit_swap(p0, s, cfg, 2, lambda p: next(scores))
    seen = [next(trial)[0] for _ in range(3)]
    A.swap_support = original
    check("fit_swap keeps N", {x.size() for x in seen} == {p0.size()})
    check("a swap that does not raise the score goes back to the best", bases[0] is seen[0] and bases[1] is seen[0])
    low_runs = iter(A.drop_grow(low, s, cfg, 1))
    check("a low-rank start keeps fitting factors", next(low_runs)[0].size() == low.size() and next(low_runs)[0].size() == low.size())
    check("two seeds of one recipe read different data", next(A.segments(1, cfg))["seed"] != next(A.segments(2, cfg))["seed"])
    check("a segment keeps its steps", next(A.segments(1, {}))["steps"] == A.SEGMENT_STEPS)
    check("a cap over the validator is refused", raised(lambda: M.validate(p0, shapes, p0.size() - 1)))


def raised(fn) -> bool:
    try:
        fn()
    except M.PatchError:
        return True
    return False


def layer_count(shapes: dict) -> int:
    return A.layer_count(shapes)


def test_leader():
    C = importlib.import_module("infra.aws_pg.jobs.bytegraft_continue")
    rows = [{"name": "a", "shown": 4.0, "score": 9.0}, {"name": "b", "shown": 6.0, "score": 1.0}, {"name": "c", "shown": 6.0, "score": 2.0}]
    check("the recipe commits the leader on `check`, ties by `dev`", C.leader_of(rows)["name"] == "c")


def test_instruments(job):
    """Known-answer checks of the instruments that had none (instruments_2026-11-08.md §6): `slice_support`, `graft_body`, the neuron
    map's choice, R1's defect, `with_override`, `dense_fit`, `compose_layers`. The layer map's check runs on round 1's results table."""
    from infra.pg import bytegraft_lib as lib
    from infra.pg import bytegraft_neuronmap as NM
    look2 = importlib.import_module("infra.aws_pg.jobs.bytegraft_look2")
    s, f, shapes = job.s, job.f, job.shapes
    n = A.layer_count(shapes)

    rows = [{"layer": 3, "neuron": 2}, {"layer": 3, "neuron": 7}, {"layer": 5, "neuron": 0}]
    gate = A.slice_support(rows, shapes, "gate_proj")
    check("slice_support: gate rows of the named neurons, nothing else", set(gate) == {A.BODY_NEURON.format(3, "gate_proj"), A.BODY_NEURON.format(5, "gate_proj")}
          and gate[A.BODY_NEURON.format(3, "gate_proj")].tolist() == [2 * H_SIZE + j for j in range(H_SIZE)] + [7 * H_SIZE + j for j in range(H_SIZE)]
          and gate[A.BODY_NEURON.format(5, "gate_proj")].tolist() == list(range(H_SIZE)))
    down = A.slice_support(rows, shapes, "down_proj")
    check("slice_support: down columns of the named neurons, nothing else", set(down) == {A.BODY_NEURON.format(3, "down_proj"), A.BODY_NEURON.format(5, "down_proj")}
          and down[A.BODY_NEURON.format(3, "down_proj")].tolist() == [r * I_SIZE + c for r in range(H_SIZE) for c in (2, 7)]
          and down[A.BODY_NEURON.format(5, "down_proj")].tolist() == [r * I_SIZE for r in range(H_SIZE)])
    up = A.slice_support(rows, shapes, "up_proj")
    check("slice_support: up rows equal gate rows' indices on the up tensors", {k.replace("up_proj", "gate_proj"): v.tolist() for k, v in up.items()} == {k: v.tolist() for k, v in gate.items()})
    raises("slice_support: an unknown part", AssertionError, lambda: A.slice_support(rows, shapes, "o_proj"))

    check("compose_layers: no layer is S by hash", M.state_root(A.compose_layers(s, f, [])) == M.state_root(s))
    check("compose_layers: every layer is S with F's body, by hash", M.state_root(A.compose_layers(s, f, range(n))) == M.state_root(M.compose(s, f, ["body"])))
    one = A.compose_layers(s, f, [4])
    check("compose_layers: one layer takes that layer's tensors from F and every other tensor from S",
          all(one[k] is (f[k] if k.startswith("model.layers.4.") else s[k]) for k in s) and any(k.startswith("model.layers.4.") for k in s))

    o = lib.state("O")
    grafted = M.graft_body(o, f)
    check("graft_body: every body tensor is F's by hash, every other tensor is O's", all(M.tensor_sha(grafted[k]) == M.tensor_sha(f[k]) for k in o if M.BODY_KEY.match(k))
          and all(grafted[k] is o[k] for k in o if not M.BODY_KEY.match(k)) and grafted.keys() == o.keys())
    check("graft_body: O is S on this fake, so the graft is the body swap by hash", M.state_root(o) == M.state_root(s) and M.state_root(grafted) == M.state_root(M.compose(s, f, ["body"])))
    first = next(k for k in o if M.BODY_KEY.match(k))
    raises("graft_body: a donor without a body tensor", AssertionError, lambda: M.graft_body(o, {k: v for k, v in f.items() if k != first}))
    raises("graft_body: a body tensor of another shape", AssertionError, lambda: M.graft_body(o, {**f, first: torch.zeros(3)}))
    raises("graft_body: a host with no body", AssertionError, lambda: M.graft_body({k: v for k, v in o.items() if not M.BODY_KEY.match(k)}, f))

    planted = {(layer, i) for layer in range(n) for i in range(TABLE_NEURONS) if float((f[A.BODY_NEURON.format(layer, "gate_proj")][i] - s[A.BODY_NEURON.format(layer, "gate_proj")][i]).abs().max()) > 0.1}
    norms = NM.delta_norms(s, f)
    ranked = sorted(((float(v), layer, i) for layer, t in norms.items() for i, v in enumerate(t.tolist())), reverse=True)
    check("the fake plants its skill in table neurons whose gate rows flip", 40 < len(planted) <= n * TABLE_NEURONS, len(planted))
    check("neuron map: top ‖Δ(n)‖ holds exactly the planted neurons", {(layer, i) for _, layer, i in ranked[:len(planted)]} == planted)
    held = NM.TOP_DELTA
    NM.TOP_DELTA = len(planted)
    chosen = NM.choose(lib, Z, s, f, lib._use(s))
    blind = NM.choose(lib, Z, s, s, lib._use(s))
    NM.TOP_DELTA = held
    check("neuron map: the chosen list's delta rows are the planted neurons", {(r["layer"], r["neuron"]) for r in chosen if "delta" in r["why"]} == planted)
    check("neuron map: registered failing input, S against S has no planted neuron to find", {(r["layer"], r["neuron"]) for r in blind if "delta" in r["why"]} != planted)

    late = [(layer, i) for _, layer, i in ranked if layer in look2.DEFECT_LAYERS][:6]
    f_def = look2.defect(f, late, A.BODY_NEURON)
    zeroed = {(layer, i) for layer, i in late}
    check("R1 defect: the planted down columns are zero", all(float(f_def[A.BODY_NEURON.format(layer, "down_proj")][:, i].abs().max()) == 0.0 for layer, i in late))
    same = all(torch.equal(f_def[k], f[k]) for k in f if not k.endswith("mlp.down_proj.weight"))
    rest = all(torch.equal(f_def[A.BODY_NEURON.format(layer, "down_proj")][:, c], f[A.BODY_NEURON.format(layer, "down_proj")][:, c])
               for layer in range(n) for c in range(I_SIZE) if (layer, c) not in zeroed)
    check("R1 defect: nothing else moved, untouched tensors are F's own", same and rest and all(f_def[k] is f[k] for k in f if not any(k == A.BODY_NEURON.format(layer, "down_proj") for layer, _ in late)))

    path = job.work / "override.safetensors"
    from safetensors.torch import save_file
    save_file({k: v.contiguous() for k, v in f_def.items()}, str(path))
    check("with_override: the override's tensors by hash", M.state_root(M.with_override(s, str(path))) == M.state_root(f_def) != M.state_root(s))
    save_file({k: v.contiguous() for k, v in f_def.items() if k != first}, str(job.work / "short.safetensors"))
    raises("with_override: a file without a tensor", AssertionError, lambda: M.with_override(s, str(job.work / "short.safetensors")))
    save_file({**{k: v.contiguous() for k, v in f_def.items()}, first: torch.zeros(3)}, str(job.work / "shape.safetensors"))
    raises("with_override: a tensor of another shape", AssertionError, lambda: M.with_override(s, str(job.work / "shape.safetensors")))

    rows_c = lib._fit_rows("d_c", B.cute_style_row)

    def loss(model) -> float:
        terms: dict = {}
        with torch.no_grad():
            logits, ids, mask = B.forward(model, [r["ids"] for r in rows_c])
            B.skill_loss(rows_c, None, {**B.DEFAULTS, "w_kl": 0.0, "w_ce": 1.0}, terms)(logits, ids, mask)
        return terms["ce"]

    model = load("stage1_1b")
    before = loss(model)
    record = A.dense_fit(model, rows_c, {"max_tokens": 400, "batch_c": 2, "lr": 1e-2, "seed": 1})
    after = loss(model)
    check("dense_fit: lowers the loss it minimizes on its own data", after < before and record["steps"] > 1, (before, after, record["steps"]))
    still = load("stage1_1b")
    A.dense_fit(still, rows_c, {"max_tokens": 400, "batch_c": 2, "lr": 0.0, "seed": 1})
    check("dense_fit: registered failing input, LR 0 leaves the loss and the state as they were", loss(still) == before and M.state_root(M.state_of(still)) == M.state_root(s))


def test_readers(job):
    """Round 1's `decode` reads in two processes (`bytegraft_bank.Readers`, addendum of 2026-11-08) against one process on the same items
    and state: the same rows in the same order. A read under a hook stays in the job, and a worker that cannot load the state stops the read."""
    from infra.pg import bytegraft_lib as lib
    items, folder = job.dev[:9], job.work / "readers"
    one, tot_one = job.read(items, job.f, "one", folder)
    job.a.decode_procs = 2
    two, tot_two = job.read(items, job.f, "two", folder)
    keys = ("id", "generated", "correct", "gold_prob", "boundaries", "stop")
    check("two processes give one process's rows, item by item, in order", [tuple(str(r[k]) for k in keys) for r in two] == [tuple(str(r[k]) for k in keys) for r in one]
          and tot_two["C"] == tot_one["C"] and job.read_procs["one"] == 1 and job.read_procs["two"] == 2)
    check("the part files and the state file go once the rows are back", not list(folder.glob("*.part*")) and not list(job.work.glob("bytegraft_read_*"))
          and (folder / "items_two.parquet").is_file())
    handle = lib.add_at(0, torch.zeros(H_SIZE))
    job.read(items[:2], job.s, "hooked", folder)
    handle.remove()
    check("a read under a hook on the working model runs in the job, where the hook is", job.read_procs["hooked"] == 1)
    check("the memory record per read label: torch's allocated and reserved GPU memory, the GPU's free memory, host RSS, before and after, and the "
          "pool's workers and free memory for a pool read (GPU fields None on this CPU)", set(job.memory["two"]) == {"before", "after", "pool"}
          and set(job.memory["two"]["before"]) == {"gpu_allocated_gb", "gpu_reserved_gb", "gpu_free_gb", "host_rss_gb"}
          and job.memory["two"]["after"]["host_rss_gb"] > 0 and job.memory["two"]["before"]["gpu_free_gb"] is None
          and job.memory["two"]["pool"]["workers"] == 1 and job.memory["one"]["pool"] is None, job.memory["two"])
    check("the workers one read takes from free GPU memory (6.5 GB each, 4 GB spare): 30 GB takes all 3, 15 GB takes 1, 9 GB none (the job reads alone)",
          [J.read_workers(3, g) for g in (30.0, 15.0, 10.5, 9.0)] == [3, 1, 1, 0])
    pool = job.readers()
    bad = {**job.s, "model.extra.weight": torch.zeros(1)}
    try:
        pool.read(lib._use(job.s), job.tok, bad, items, "decode", folder, "bad")
        died = None
    except RuntimeError as e:          # the dry run reads the message the job would stop with
        died = str(e)
    check("registered failing input: a worker that cannot load the state stops the read with its exit code and the tail of its stderr, and the pool is broken",
          died is not None and "read worker 1 exited with code" in died and "the state file's tensors differ" in died and pool.broken == died, died)
    raises("a broken pool is not read again", RuntimeError, lambda: pool.read(lib._use(job.s), job.tok, job.s, items, "decode", folder, "after"))
    check("the next read starts a fresh pool; the broken read's state file is gone", job.readers() is not pool and pool.current is not None and not pool.current.exists()
          and not list(pathlib.Path(job.a.state_dir).glob("bytegraft_read_*")))
    again, _ = job.read(items, job.f, "fresh", folder)
    check("the fresh pool reads the rows one process reads", [r["generated"] for r in again] == [r["generated"] for r in one])
    job._readers.close()
    job._readers, job.a.decode_procs = None, 1
    for f in folder.glob("items_bad.*"):
        f.unlink()
    for f in job.work.glob("bytegraft_read_*"):
        f.unlink()


JSONL_TEXTS = ["a line\u2028held together", "two\u2029paragraphs", "next\u0085line", "carriage\rreturn", "plain " + "x" * 506]


def test_jsonl(job):
    """JSON Lines is delimited by "\n" alone (2026-11-09: the builder's `ensure_ascii=False` left U+2028, U+2029 and U+0085 raw inside
    strings, and `splitlines()` broke row 517 of smoke 8's d_o.jsonl). A fixture whose rows hold those three, a "\r" and a 512-byte row
    reads back with the same rows and strings through `_fit_rows`, `mean_direction`'s reader, the neuron map's `documents` and the item
    loader; registered failing input: the `splitlines()` reader raises or miscounts on it."""
    from infra.pg import bytegraft_lib as lib
    from infra.pg import bytegraft_neuronmap as NM
    round1 = importlib.import_module("infra.aws_pg.jobs.bytegraft_round1")
    folder = job.work / "jsonl_fixture"
    folder.mkdir(parents=True, exist_ok=True)
    rows = [{"id": f"do{i}", "text": t} for i, t in enumerate(JSONL_TEXTS)]
    path = folder / "d_o.jsonl"
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    check("the fixture: one row of 512 bytes, the three separators left raw, the carriage return escaped", len(rows[-1]["text"].encode()) == 512
          and all(c in path.read_text(encoding="utf-8") for c in ("\u2028", "\u2029", "\u0085")) and "\r" not in path.read_text(encoding="utf-8"))
    check("read_jsonl: the same rows and strings", I.read_jsonl(path) == rows)
    try:
        miscount = len([json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]) != len(rows)
    except json.JSONDecodeError:
        miscount = True
    check("registered failing input: the splitlines() reader raises or miscounts on the fixture", miscount)
    lib.cfg["jsonl_fixture"] = str(path)
    check("_fit_rows: the same ids and texts", lib._fit_rows("jsonl_fixture", lambda i, t: (i, t)) == [(r["id"], r["text"]) for r in rows])
    held_d_o = lib.cfg["d_o"]
    lib.cfg["d_o"] = str(path)
    docs = NM.documents(lib, len(rows) + 5, 0)
    lib.cfg["d_o"] = held_d_o
    check("the neuron map's documents: every row of the fixture, its text cut to the document length", sorted(d[1] for d in docs if d[0] == "d_o") == sorted(r["id"] for r in rows)
          and all(d[2] == next(r["text"] for r in rows if r["id"] == d[1]).encode("utf-8")[:NM.DOC_BYTES].decode("utf-8", "ignore") for d in docs if d[0] == "d_o"))
    real_d_o = job.bank_dir / "d_o.jsonl"
    kept = real_d_o.read_bytes()
    real_d_o.write_bytes(path.read_bytes())
    try:
        direction = round1.mean_direction(job, 1)
    finally:
        real_d_o.write_bytes(kept)
    check("mean_direction's reader: all five fixture rows read", direction["docs"] == len(rows), direction["docs"])
    items = [{**job.dev[0], "id": f"fixture:{i}", "context": job.dev[0]["context"] + t} for i, t in enumerate(JSONL_TEXTS[:4])]
    I.write_set(folder / "items.jsonl", items)
    check("the item loader: the same items, the separators inside the contexts", I.load_set(folder / "items.jsonl") == items)


def test_in_fit(job):
    doc = I.read_jsonl(job.bank_dir / "d_c.jsonl")[0]
    word = next(x for x in __import__("re").findall(r'" (.*?) "', doc["text"]) if " " not in x)
    rows = [{"unit": word}, {"unit": "zzz"}, {"unit": 7}]
    job.flag_in_fit(rows, {doc["id"]})
    check("`in_fit` reads the words of the lineage's fit documents", [r["in_fit"] for r in rows] == [1, 0, 0])
    job.flag_in_fit(rows, set())
    check("`in_fit` with no fit reads 0", [r["in_fit"] for r in rows] == [0, 0, 0])


def test_prune_blocks(job):
    from infra.pg import bytegraft_lib as lib
    big = DC.sparse_patch("model.layers.0.mlp.gate_proj.weight", list(range(10)), [0.0] * 10)
    check("atoms stay single under the block size", len(lib._atoms(big)) == 10 and lib._atoms(big)[3] == (0, 3, 4))
    lib_blocks, lib.MAX_BLOCKS = lib.MAX_BLOCKS, 4
    check("past the block size they go in runs", [a[1:] for a in lib._atoms(big)] == [(0, 2), (2, 4), (4, 6), (6, 8), (8, 10)])
    check("a run takes its entries", lib._take(big, [(0, 2, 4)]).arrays["i"].tolist() == [2, 3])
    lib.MAX_BLOCKS = lib_blocks
    labelled = A.labelled(DC.sparse_patch("lm_head.weight", [0, 1], [1.0, 2.0]), "closed-form")
    check("pruning keeps labels", lib._take(labelled, [(0, 0, 1)]).tools == ["closed-form"])


# ------------------------------------------------------------------------------------------------ a set of rounds
def season_sources(root: pathlib.Path) -> pathlib.Path:
    """Fake pinned lists and hub rows, in the files the job reads. Sizes are real, so the supply asserts run."""
    folder = root / "sources"
    (folder / "cute_data").mkdir(parents=True)
    pool = DC.fake_pool(3500, 3500)
    words = [w for w, _ in pool["words"]]
    top = [f"topword{c}{d}{e}" for c in "abc" for d in I.ALPHABET for e in I.ALPHABET][:1000]
    (folder / "unigram_freq.csv").write_text("word,count\n" + "".join(f"{w},1\n" for w in top + words))
    (folder / "words_alpha.txt").write_text("\n".join(words) + "\n")
    (folder / "train_words.txt").write_text("trainone\ntraintwo\n")
    (folder / "train_rand_words.txt").write_text("bcdfgh\n")
    (folder / "train_sentences.txt").write_text("A train sentence is here.\n")
    for task in I.TASKS:
        (folder / "cute_data" / f"{task}.tsv").write_text("a\tb\tc\tprompt\tanswer\nx\ty\tz\tfirst\tlast\n")
    (folder / "cute_data" / "spell_rand.tsv").write_text("a\tb\nbcdfgh\tx\n")
    rows = [{"split": t, "prompt": I.template(t).format(*[f"w{i}"] * I.template(t).count("{}")), "answer": f"x{i}"} for t in I.TASKS for i in range(180)]
    sentences = pool["sentences"]
    stories = [" ".join(sentences[i:i + 10]) for i in range(0, len(sentences), 10)]
    d_c = [{"id": f"dc{i}", "text": f"Spell it. Answer: \"x{i} \"", "source": "CUTE"} for i in range(20)]
    d_o = [{"id": f"do{i}", "text": f"An ordinary page number {i}. " * 200, "source": "web"} for i in range(40)]
    docs = {name: [{"subtask": f"{name}:{i % 3}", "context": f"Doc {i} of {name} ends with", "gold": " word"} for i in range(2300)] for name in O.RETAINED}
    (folder / "fake_inputs.json").write_text(json.dumps({"published": rows[:48], "execute": rows, "stories": stories, "d_c": d_c, "d_o": d_o, "retained": docs}))
    (root / "seed.txt").write_text("a-season-seed-for-the-dry-run\n")
    return folder


def test_delta_unchanged():
    """Adoption B7 on states built here: F equals S on one named tensor, differs by 1e-6 on 5 entries and by 1 elsewhere on another (5
    within the tolerance, none bit-equal), and keeps 3 entries bit-equal on a third."""
    round1 = importlib.import_module("infra.aws_pg.jobs.bytegraft_round1")
    g = torch.Generator().manual_seed(7)
    names = ["model.layers.0.mlp.down_proj.weight", "model.layers.0.mlp.gate_proj.weight", "model.norm.weight"]
    s = {k: torch.randn(4, 6, generator=g) if "mlp" in k else torch.randn(6, generator=g) for k in names}
    f = {k: v + 1.0 for k, v in s.items()}
    f[names[0]] = s[names[0]].clone()
    near = (s[names[1]] + 1.0).reshape(-1)
    near[:5] = s[names[1]].reshape(-1)[:5] + 1e-6
    f[names[1]] = near.view(4, 6)
    keep = f[names[2]].clone()
    keep[:3] = s[names[2]][:3]
    f[names[2]] = keep
    got = round1.delta_unchanged(s, f)
    per = got["per_tensor"]
    check("B7: the tensor where F equals S reads 100% within the tolerance and bit-equal", per[names[0]] == {"entries": 24, "within_tol": 24, "bit_equal": 24})
    check("B7: 1e-6 on 5 entries is within 1e-5 and not bit-equal; 3 entries kept bit-equal read 3",
          per[names[1]] == {"entries": 24, "within_tol": 5, "bit_equal": 0} and per[names[2]] == {"entries": 6, "within_tol": 3, "bit_equal": 3}, per)
    check("B7: totals over the body MLP tensors and over all", got["body_mlp"]["entries"] == 48 and got["body_mlp"]["within_tol"] == 29
          and got["all"]["entries"] == 54 and got["all"]["bit_equal"] == 27, (got["body_mlp"], got["all"]))
    f2 = dict(f)
    f2[names[0]] = s[names[0]] + 2e-5
    check("B7: registered failing input, a change of 2e-5 is not counted within 1e-5 (and would be at 1e-4)",
          round1.delta_unchanged(s, f2)["per_tensor"][names[0]]["within_tol"] == 0 and round1.delta_unchanged(s, f2, 1e-4)["per_tensor"][names[0]]["within_tol"] == 24)
    raises("B7: tensors of different dtypes raise", ValueError, lambda: round1.delta_unchanged(s, {**f, names[2]: f[names[2]].double()}))


def test_pins():
    """`--dataset-pins` of the item-set build: the launcher passes `--args` through a shell that strips JSON quotes (HANDOFF §8), so the
    plain form alias=sha,alias=sha gives the same pins as JSON; a malformed value raises."""
    S = importlib.import_module("infra.aws_pg.jobs.bytegraft_season")
    want = {"arc:rc::olmes:full": "210d026f", "mmlu:rc::olmes": "c30699e8"}
    check("--dataset-pins: the plain form alias=sha,alias=sha gives the pins", S.parse_pins("arc:rc::olmes:full=210d026f,mmlu:rc::olmes=c30699e8") == want)
    check("--dataset-pins: the JSON form gives the same pins", S.parse_pins(json.dumps(want)) == want)
    check("--dataset-pins: the default {} gives no pins", S.parse_pins("{}") == {})
    for bad in ("arc:rc::olmes:full", "arc:rc::olmes:full=210d026f,", "=210d026f", "a=1,a=2", "{arc:rc::olmes:full: 210d026f}"):
        raises(f"--dataset-pins: registered failing input {bad!r} raises", ValueError, lambda: S.parse_pins(bad))


def test_suite_pins():
    """A pin keyed by a suite name reaches every subtask of the suite (`bytegraft_fold.aliases` and `task_config`, as `load_docs` composes
    them), on injected OLMES tables: `mmlu:rc::olmes` and `arc:rc::olmes:full` are suites, and the pins are keyed by those names."""
    configs = {t: {"task_name": t, "limit": 5} for t in ("t_a", "t_b", "u_a", "u_b")}
    suites = {"suite_t": {"tasks": ["t_a", "t_b"]}, "suite_u": {"tasks": ["u_a", "u_b"]}}

    def new(name: str, revisions: dict) -> list:
        return [O.task_config(alias, name, revisions, configs) for alias in O.aliases(name, suites)]

    def old(name: str, revisions: dict) -> list:
        """The rule before 2026-11-09: a subtask took a revision only from its own key."""
        return [{**{k: v for k, v in c.items() if k != "revision"}, **({"revision": revisions[c["metadata"]["alias"]]} if c["metadata"]["alias"] in revisions else {})}
                for c in new(name, revisions)]

    def pins(cfgs: list) -> dict:
        return {c["metadata"]["alias"]: c.get("revision") for c in cfgs}
    check("suite pins: a suite of two subtasks pinned by the suite name gives both subtasks that revision",
          pins(new("suite_t", {"suite_t": "r_suite"})) == {"t_a": "r_suite", "t_b": "r_suite"})
    check("suite pins: a subtask with its own key keeps its own, its sibling takes the suite's",
          pins(new("suite_t", {"suite_t": "r_suite", "t_b": "r_own"})) == {"t_a": "r_suite", "t_b": "r_own"})
    check("suite pins: an unpinned suite gets no revision, and the configs table is left as it was",
          pins(new("suite_u", {"suite_t": "r_suite"})) == {"u_a": None, "u_b": None} and configs["t_a"] == {"task_name": "t_a", "limit": 5})
    check("suite pins: registered failing input, the old rule (suite key ignored) leaves both subtasks unpinned and fails the first check",
          pins(old("suite_t", {"suite_t": "r_suite"})) != {"t_a": "r_suite", "t_b": "r_suite"})


def season(root: pathlib.Path, env: dict) -> None:
    sources = season_sources(root / "season")
    target, sealed = root / "season" / "bank", root / "season" / "sealed"
    (root / "season" / "seed.txt").write_text("a-season-seed-for-the-dry-run\n")
    said = {}
    for k in (1, 2):
        args = ["--out", str(root / "season" / f"out{k}"), "--work", str(root / "season" / f"work{k}"), "--season", str(k), "--seed-file", str(root / "season" / "seed.txt"), "--sources", str(sources),
                "--bank-target", str(target / f"season_{k}"), "--sealed-target", str(sealed / f"season_{k}"), "--fake"]
        said[k] = run("bytegraft_season", args, env)
        check(f"set of rounds {k} ends", f"BYTEGRAFT_SEASON_OK {k}" in said[k])
        built = json.loads((root / "season" / f"out{k}" / "args.json").read_text())
        check(f"set of rounds {k}: the item-set build wrote its command beside its output; with no PG_GIT_SHA set, null", built["args"]["season"] == k
              and built["module"] == "infra.aws_pg.jobs.bytegraft_season" and built["PG_GIT_SHA"] is None, built)
    one, two = target / "season_1", target / "season_2"
    for name in ("dev.jsonl", "probe.jsonl", "guard_proxy.jsonl", "d_c.jsonl", "d_o.jsonl", "train_words.txt", "train_rand_words.txt", "vocab.txt", "published.jsonl", "manifest.json"):
        check(f"the item-set folder holds {name}", (one / name).is_file())
    want = json.loads((one / "manifest.json").read_text())
    from infra.aws_pg.jobs.bytegraft_editor import BANK_FILES
    check("the manifest covers what the editor fetches, by hash", all(want[f] == hashlib.sha256((one / f).read_bytes()).hexdigest() for f in BANK_FILES.values()))
    scorer = one / "scorer"
    check("each round's check under scorer/", all((scorer / f"check_r{r}.jsonl").is_file() for r in range(1, 6)))
    check("the guard files a job reads", all((scorer / f).is_file() for f in ("guards.json", "rand_round.jsonl", "execute_round.jsonl", "lambada_round.jsonl", "revisions.json")))
    check("nothing held out in the item-set folder", not [p for p in target.rglob("*") if "sealed" in p.name and "lambada" not in p.name and "rand" not in p.name and "execute" not in p.name])
    check("held-out sets land in the held-out target only", all((sealed / "season_1" / f).is_file() for f in ("sealed.jsonl", "rand_sealed.jsonl", "execute_sealed.jsonl", "lambada_sealed.jsonl", "spent.json", "probe_spent.json")))
    check("the sets have their sizes", len(I.load_set(one / "dev.jsonl")) == 1200 and len(I.load_set(scorer / "check_r3.jsonl")) == 2400 and len(I.load_set(sealed / "season_1" / "sealed.jsonl")) == 6000)
    check("guard_proxy passes load_set, 100 per task", len(I.load_set(one / "guard_proxy.jsonl")) == 400)
    check("Lambada by decode reads the same documents as the fold", len(I.load_set(scorer / "lambada_round.jsonl")) == 300 and len(I.load_set(sealed / "season_1" / "lambada_sealed.jsonl")) == 2000)
    guards = json.loads((scorer / "guards.json").read_text())
    check("the round read is the head of the held-out read", guards[O.RETAINED[0]]["round"] == guards[O.RETAINED[0]]["sealed"][:300])
    check("D_o rows are windows", all(len(r["text"].encode()) <= 2048 for r in I.read_jsonl(one / "d_o.jsonl")))
    check("the probe is one set across sets of rounds", (one / "probe.jsonl").read_text() == (two / "probe.jsonl").read_text())
    units = lambda folder, name: {x["word_or_sentence"] for x in I.load_set(folder / name) if x["task"] in I.TASKS}     # noqa: E731
    probe = units(one, "probe.jsonl")
    a_words = units(one, "dev.jsonl") | units(scorer, "check_r1.jsonl") | units(sealed / "season_1", "sealed.jsonl")
    b_words = units(two, "dev.jsonl") | units(two / "scorer", "check_r1.jsonl") | units(sealed / "season_2", "sealed.jsonl")
    check("sets of rounds share no word or sentence", not a_words & b_words and not probe & a_words and not probe & b_words)
    contexts = lambda folder: {x["context"] for x in I.load_set(folder / "execute_round.jsonl")}     # noqa: E731
    check("sets of rounds share no EXECUTE row", not contexts(scorer) & contexts(two / "scorer"))
    hidden = sorted(units(scorer, "check_r1.jsonl") | units(sealed / "season_1", "sealed.jsonl"))
    pattern = W.leak_pattern(hidden)
    seed = "a-season-seed-for-the-dry-run"
    for k in (1, 2):
        texts = [said[k]] + [p.read_text() for p in (root / "season" / f"out{k}").rglob("*") if p.is_file()]
        check(f"set of rounds {k}: no item in stdout or out/", not any(pattern.search(t) for t in texts))
        check(f"set of rounds {k}: no seed in stdout or out/", not any(seed in t for t in texts))
        check(f"set of rounds {k}: the work folder is gone", not (root / "season" / f"work{k}" / "season").exists())
    rows = I.read_jsonl(one / "d_c.jsonl")
    check("D_c rows are the form fit reads", set(rows[0]) == {"id", "text"} and B.cute_style_row(rows[0]["id"], rows[0]["text"])["answer"][1] > 0)


def hnet_job(root: pathlib.Path, bank: pathlib.Path, env: dict) -> None:
    fake = root / "hnet_inputs.json"
    fake.write_text(json.dumps({"chinese": "汉字的文本在这里。" * 400, "code": "def f(x):\n    return x + 1\n" * 200}))
    out = root / "jobs" / "hnet"
    say = run("bytegraft_hnetroom", ["--out", str(out), "--work", str(root / "work" / "hnet"), "--bank", str(bank), "--core", CORE, "--device", "cpu", "--fake-inputs", str(fake), "--chunk", "64", "--text-bytes", "3200"], env)
    check("hnetroom ends", "BYTEGRAFT_HNETROOM_OK" in say)
    read = json.loads((out / "hnetroom.json").read_text())
    check("hnetroom reads 5 classes on two recipients", set(read["S"]) == set(read["B7"]) == set(("ordinary", "perturbed", "chinese", "code", "cute")))
    check("hnetroom saves its bits", all(k in read["S"]["ordinary"] for k in ("bits_b", "bits_h", "bits_mix", "gain", "w", "lo", "adds")))
    check("hnetroom's identity read is 0", abs(read["identity"]["gain"]) < 1e-9 and read["verdict"]["identity"])
    check("hnetroom stamps its outcome", read["verdict"]["stamp"] in ("OK", "CANCELLED") and (out / "LESSONS.md").is_file())


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work", default=None)
    ap.add_argument("--only", choices=("unit", "season"), default=None, help="pure logic and arms with no job as a process, or the item-set build job alone")
    a = ap.parse_args()
    root = DRY.start("bytegraft_dryrun_arms", a.work)
    bank = make_bank(root)
    env = {**os.environ, "BG_FAKE_BANK": str(bank), "PYTHONPATH": "."}
    os.environ["BG_FAKE_BANK"] = str(bank)
    if a.only == "season":
        season(root, env)
        print("checks:", COUNT["checks"], "work", root)
        DRY.done(root)
        print("BYTEGRAFT_DRYRUN_ARMS_SEASON_OK")
        return
    for test in (test_gap_routes, test_forced_routes, test_s50, test_tables, test_se, test_fold, test_seal_rows, test_hnet, test_leader, test_pins, test_suite_pins, test_delta_unchanged):
        test()
    test_shared(root)
    job = unit_job(root, bank)
    for test in (test_selectors, test_forced_mask, test_parse, test_decode_both, test_fits, test_matched_script, test_reads_script, test_components_script, test_arms, test_instruments, test_readers, test_in_fit, test_prune_blocks, test_jsonl):
        test(job)
    twin = fake_twin(root, job)
    test_stage_a(job, twin)
    if a.only == "unit":
        print("checks:", COUNT["checks"], "work", root)
        DRY.done(root)
        print("BYTEGRAFT_DRYRUN_ARMS_UNIT_OK")
        return
    shapes = job.shapes
    board = round1(root, bank, env, shapes, twin)
    gpu_smoke(root, bank, env, twin)
    otransfer(root, bank, env)
    extended_stage(root, bank, env, twin)
    board = round2(root, bank, board, env, shapes)
    runs = continuations(root, bank, board, env, shapes)
    fresh(root, bank, env, runs)
    board = later_rounds(root, bank, board, env, runs)
    hnet_job(root, bank, env)
    (board / "rounds" / "R1").mkdir(parents=True, exist_ok=True)
    shutil.copyfile(root / "jobs" / "hnet" / "hnetroom.json", board / "rounds" / "R1" / "hnetroom.json")
    seal(root, bank, board, env, shapes)
    season(root, env)
    print("checks:", COUNT["checks"], "work", root)
    DRY.done(root)
    print("BYTEGRAFT_DRYRUN_ARMS_OK")


if __name__ == "__main__":
    main()
