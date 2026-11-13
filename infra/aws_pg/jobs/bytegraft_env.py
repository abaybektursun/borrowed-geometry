"""BYTEGRAFT J0b `env` (studies/bytegraft/SPEC.md §7), about 1 GPU-h on one L40S. G-IDENT, G-CUTE, G-DECODE, G-GRAD, G-APPLY.

    python -m infra.aws_pg.jobs.bytegraft_env --out /work/out --smoke     # T2: 12 items per task on the smoke set
    python -m infra.aws_pg.jobs.bytegraft_env --out /work/out             # 25 items per task, plus OLMES on the published 14,000
    python -m infra.aws_pg.jobs.bytegraft_env --out <dir> --smoke --fake  # the dry run's tiny fake model, no GPU, no weights

Each step writes `metrics.json` when it ends and raises on failure, so a job that stops has named what it could not show. Rows are saved
inside their loop at `rows/<name>.jsonl`. Samples for the sample check (§13.3) sit at the fixed path `samples/<name>.jsonl`, one right and
one wrong per task. Replay and identity reads run in fresh processes through `--worker`.

Everything below that depends on what the real model does is a check here, not an assumption elsewhere. Smoke items are never science:
no `check`, `sealed` or published-number claim comes from a smoke job.
Fail loud: no try/except that hides an error, no fallback. `must_raise` catches only the failure a registered failing input expects.
"""
from __future__ import annotations

import argparse
import collections
import gc
import hashlib
import importlib.metadata
import json
import math
import pathlib
import platform
import random
import subprocess
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

from infra.pg import bytegraft_fit as B
from infra.pg import bytegraft_items as I
from infra.pg import bytegraft_models as M
from infra.pg import bytegraft_score as Z

SMOKE_N, FULL_N = 12, 25
N_FIXED = 64
CUTE_PUBLISHED = {"final_1b": 57.2, "stage1_1b": 26.2, "token_1b": 23.6}
CUTE_ITEMS = 14000
H100_TRAIN_BYTES_S = 166200.0   # Nature ED Table 4, Stage 2 at 1B
ENV_PINS = {"transformers": "4.57.3", "xlstm": "2.0.5", "mlstm_kernels": "2.0.2", "lm_eval": "0.4.3"}
MLSTM_WEIGHT = "model.local_decoder.layers.3.xlstm.v.weight"
BODY_WEIGHT = "model.layers.15.mlp.down_proj.weight"
HEAD = "lm_head.weight"
LOWRANK_TENSOR = "model.layers.0.self_attn.o_proj.weight"
FD_LIMIT = 0.10
DRIFT_FLOOR = 0.999
SHUFFLED_CEILING = 10.0
BATCH_LIMIT = 1e-2              # largest logit gap between a row in an equal-patch batch and the row alone
FIT_STEPS = {"ce": 20, "speed": 10}
PROCESS_COUNTS = (1, 2, 4)


class Source:
    """Where models come from: the pins, or the dry run's fakes."""

    def __init__(self, fake: bool):
        self.fake = fake

    def model(self, key: str):
        if self.fake:
            from infra.aws_pg.jobs.bytegraft_dryrun_core import fake_model
            return fake_model(key)
        return M.load(key)

    def tok(self, key: str, model):
        return model.tok if self.fake else M.tokenizer_for(key, model)

    def n_keys(self, key: str) -> int:
        if self.fake:
            return len(self.model(key).state_dict())
        return 179 if key == "token_1b" else M.N_KEYS_BOLMO


class Ctx:
    def __init__(self, out, smoke: bool, source: Source):
        self.out, self.smoke, self.source = pathlib.Path(out), smoke, source
        self.n_per_task = SMOKE_N if smoke else FULL_N
        self.items = I.load_smoke(self.n_per_task)
        self.models, self.toks = {}, {}
        self.s_state = None
        self.m = {"job": "J0b env", "smoke": smoke, "fake": source.fake, "n_items": len(self.items), "steps_done": [], "seconds": {}}
        for sub in ("rows", "samples"):
            (self.out / sub).mkdir(parents=True, exist_ok=True)


def dump(ctx: Ctx):
    tmp = ctx.out / "metrics.tmp"
    tmp.write_text(json.dumps(ctx.m, indent=1, sort_keys=True))
    tmp.replace(ctx.out / "metrics.json")


def jsonable(row: dict) -> dict:
    """Bytes as latin-1: one character per byte, lossless, and readable on the ASCII text these items hold."""
    return {k: (v.decode("latin-1") if isinstance(v, bytes) else v) for k, v in row.items()}


def row_writer(ctx: Ctx, name: str):
    path = ctx.out / "rows" / f"{name}.jsonl"
    path.write_text("")

    def write(row: dict):
        with open(path, "a") as f:
            f.write(json.dumps(jsonable(row)) + "\n")
    return write


def must_raise(exc, fn) -> bool:
    """True when `fn` raises `exc`. Used only for registered failing inputs."""
    try:
        fn()
    except exc:
        return True
    return False


def run_worker(ctx: Ctx, name: str, **args) -> subprocess.Popen:
    result = ctx.out / "workers" / f"{name}.json"
    result.parent.mkdir(exist_ok=True)
    cmd = [sys.executable, "-m", "infra.aws_pg.jobs.bytegraft_env", "--out", str(ctx.out), "--worker", name.split(".")[0],
           "--result", str(result), "--args", json.dumps(args)]
    if ctx.source.fake:
        cmd.append("--fake")
    if ctx.smoke:
        cmd.append("--smoke")
    return subprocess.Popen(cmd)


def wait_workers(ctx: Ctx, started: dict) -> dict:
    out = {}
    for name, proc in started.items():
        assert proc.wait() == 0, f"worker {name} failed"
        out[name] = json.loads((ctx.out / "workers" / f"{name}.json").read_text())
    return out


def one_worker(ctx: Ctx, name: str, **args) -> dict:
    return wait_workers(ctx, {name: run_worker(ctx, name, **args)})[name]


# ------------------------------------------------------------------------------------------------ pure reads, covered by the dry run
def paired_se(a: list, b: list) -> float:
    """Plain paired SE of a difference of two 0-or-1 lists, in points."""
    d = np.array(a, dtype=float) - np.array(b, dtype=float)
    return 100.0 * float(d.std(ddof=1)) / len(d) ** 0.5


def agree_within(a: list, b: list, n_se: float = 2.0) -> dict:
    gap = 100.0 * (float(np.mean(a)) - float(np.mean(b)))
    se = paired_se(a, b)
    return {"gap": gap, "se": se, "passed": abs(gap) <= n_se * se or gap == 0.0}


def ident_verdict(a: dict, b: dict) -> str:
    """BITWISE when logits match; FLOAT-DRIFT when only decode outputs match; anything else raises."""
    if a["logits"] == b["logits"]:
        return "BITWISE"
    assert a["decode"] == b["decode"], "G-IDENT: logits and decode outputs both differ across processes"
    return "FLOAT-DRIFT"


def replay_equal(a: list, b: list, verdict: str) -> dict:
    """Equal outputs, or at least 99.9% of items under FLOAT-DRIFT."""
    same = sum(x == y for x, y in zip(a, b)) / len(a)
    assert len(a) == len(b), "replay read a different item count"
    return {"share_equal": same, "passed": same == 1.0 or (verdict == "FLOAT-DRIFT" and same >= DRIFT_FLOOR)}


def fd_agrees(fd: float, ag: float, limit: float = FD_LIMIT) -> bool:
    return ag != 0 and abs(fd - ag) / abs(ag) <= limit


def cute_gate(reads: dict, key: str = "final_1b") -> dict:
    """F's greedy_acc within 3 SE of 57.2, with SE from the published value on 14,000 items."""
    published = CUTE_PUBLISHED[key]
    se = 100.0 * math.sqrt(published / 100 * (1 - published / 100) / CUTE_ITEMS)
    value = 100.0 * reads["cute"]["greedy_acc"]
    return {"value": value, "published": published, "se": se, "passed": abs(value - published) <= 3 * se}


def samples(rows: list) -> list:
    """One right and one wrong row per task, where they exist."""
    out = []
    for task in sorted({r["task"] for r in rows}):
        for want in (True, False):
            hit = [r for r in rows if r["task"] == task and r["correct"] == want]
            if hit:
                out.append(hit[0])
    return out


def check_rows(rows: list, items: list):
    """G-DECODE's sample check on every row: the input is the item's, and each row has L bytes or a recorded stop."""
    assert [r["id"] for r in rows] == [x["id"] for x in items], "rows out of item order"
    for r, x in zip(rows, items):
        assert r["prompt"].decode("utf-8").endswith("Answer: \""), r["id"]
        assert r["prompt"] == x["context"].encode("utf-8"), r["id"]
        assert r["stop"] != "L" or len(r["generated"]) >= len(r["gold"]), r["id"]
        assert r["stop"] == "L" or r["stop"] == "eos" or r["stop"].startswith("special:"), r["stop"]


# ------------------------------------------------------------------------------------------------ steps
def step_env(ctx: Ctx) -> dict:
    out = {"python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__}
    if ctx.source.fake:
        return out
    out["versions"] = {name: importlib.metadata.version(name) for name in (*ENV_PINS, "datasets")}
    for name, want in ENV_PINS.items():
        assert out["versions"][name] == want, f"{name} {out['versions'][name]}, pinned {want}"
    assert torch.__version__.startswith("2.8") and np.__version__.split(".")[0] == "1", (torch.__version__, np.__version__)
    assert out["versions"]["datasets"].split(".")[0] == "3", out["versions"]["datasets"]
    assert platform.python_version().startswith("3.12"), platform.python_version()
    assert torch.cuda.is_available(), "no GPU"
    out["gpu"] = {"name": torch.cuda.get_device_name(0), "bytes": torch.cuda.get_device_properties(0).total_memory}
    return out


def step_load(ctx: Ctx) -> dict:
    out = {}
    for key in M.PINS:
        t0 = time.time()
        model = ctx.source.model(key)
        ctx.models[key], ctx.toks[key] = model, ctx.source.tok(key, model)
        state = M.state_of(model)
        assert len(state) == ctx.source.n_keys(key), f"{key}: {len(state)} keys"
        assert all(v.dtype == torch.float32 for v in state.values()), f"{key}: a tensor is not F32"
        out[key] = {"keys": len(state), "state_root": M.state_root(state), "seconds": time.time() - t0}
        if key == "stage1_1b":
            ctx.s_state = state
    return out


def hidden_direction(model, tok, items: list) -> torch.Tensor:
    """The mean of the head's input over a few items, unit length. Used to write a head row that wins the argmax."""
    seen = []
    hook = model.model.norm.register_forward_hook(lambda module, args, output: seen.append(output.detach().mean((0, 1))))
    for item in items:
        Z.ffold(model, tok, item)
    hook.remove()
    u = torch.stack(seen).mean(0).float().cpu()
    return u / u.norm()


def force_class_patch(state: dict, k: int, u: torch.Tensor, scale: float = 100.0) -> M.Patch:
    """All of `lm_head` zero, except row k along `u`. Registered failing input of G-DECODE."""
    head = state[HEAD]
    values = torch.zeros_like(head)
    values[k] = scale * u
    idx = np.arange(head.numel(), dtype=np.int64)
    return M.Patch([{"op": "sparse", "tensor": HEAD, "idx": "idx", "values": "values"}], {"idx": idx, "values": values.view(-1).numpy()})


def forced_read(ctx: Ctx, key: str, k: int, u: torch.Tensor) -> dict:
    model, tok = ctx.models[key], ctx.toks[key]
    state = M.state_of(model)
    patch = force_class_patch(state, k, u)
    M.validate(patch, M.keys_shapes(state), state[HEAD].numel())
    M.load_state(model, M.apply(state, patch))
    rows, tot = Z.score_set(model, tok, ctx.items[:ctx.n_per_task], Z.decode)
    M.load_state(model, state)
    assert not any(r["correct"] for r in rows), f"class {k} patch scored a correct item"
    return {"C": tot["C"], "stops": tot["stops"]}


def echo_read(model, tok, items: list) -> float:
    """A program that echoes the prompt must score 0."""
    _, tot = Z.score_set(Z.EchoProgram(model), tok, items, Z.decode)
    assert tot["C"] == 0.0, f"a program that echoes the prompt scored {tot['C']}"
    return tot["C"]


def step_decode(ctx: Ctx) -> dict:
    out = {}
    for key, name in (("stage1_1b", "S"), ("final_1b", "F")):
        rows, tot = Z.score_set(ctx.models[key], ctx.toks[key], ctx.items, Z.decode, row_writer(ctx, f"decode_{name}"))
        check_rows(rows, ctx.items)
        I.write_set(ctx.out / "samples" / f"decode_{name}.jsonl", [jsonable(r) for r in samples(rows)])
        _, tot_strict = Z.score_set(ctx.models[key], ctx.toks[key], ctx.items, Z.decode_strict, row_writer(ctx, f"strict_{name}"))
        out[name] = {"decode": tot, "strict": tot_strict}
    rows, tot = Z.score_set(ctx.models["token_1b"], ctx.toks["token_1b"], ctx.items, Z.token_decode, row_writer(ctx, "token_O"))
    assert all(r["stop"] == "L" or r["stop"] == "eos" or r["stop"].startswith("special:") for r in rows), "token_decode: a stop is missing"
    I.write_set(ctx.out / "samples" / "token_O.jsonl", [jsonable(r) for r in samples(rows)])
    out["O"] = {"token_decode": tot}
    u = hidden_direction(ctx.models["final_1b"], ctx.toks["final_1b"], ctx.items[:4])
    out["force_class_3"] = forced_read(ctx, "final_1b", 3, u)
    out["force_class_1"] = forced_read(ctx, "final_1b", 1, u)
    assert "special:3" in out["force_class_3"]["stops"], f"class 3 patch never won the argmax: {out['force_class_3']['stops']}"
    assert "eos" in out["force_class_1"]["stops"], f"class 1 patch never won the argmax: {out['force_class_1']['stops']}"
    out["echo_C"] = echo_read(ctx.models["final_1b"], ctx.toks["final_1b"], ctx.items)
    out["G_DECODE"] = {"passed": True}
    return out


def fixed_items(ctx: Ctx) -> list:
    step = max(1, len(ctx.items) // N_FIXED)
    return ctx.items[::step][:N_FIXED]


@torch.no_grad()
def logits_hashes(model, tok, items: list) -> list:
    out = []
    for item in items:
        x = torch.tensor([Z.prompt_ids(tok, item["context"])], device=model.device)
        logits = model(x, use_cache=False).logits
        out.append(hashlib.sha256(logits.float().cpu().numpy().tobytes()).hexdigest())
    return out


def worker_logits(ctx: Ctx, args: dict) -> dict:
    """A fresh process: logits on the fixed inputs, `joint` with no decode before it, decode outputs."""
    model = ctx.source.model(args["key"])
    tok = ctx.source.tok(args["key"], model)
    items = fixed_items(ctx)
    fresh_joint = Z.joint(model, tok, items[0]["context"])
    return {"logits": logits_hashes(model, tok, items), "joint": fresh_joint,
            "decode": [Z.decode(model, tok, x)["generated"].hex() for x in items]}


def step_ident(ctx: Ctx) -> dict:
    key = "stage1_1b"
    a = one_worker(ctx, "logits.a", key=key)
    b = one_worker(ctx, "logits.b", key=key)
    verdict = ident_verdict(a, b)
    model, tok = ctx.models[key], ctx.toks[key]
    items = fixed_items(ctx)
    Z.decode(model, tok, items[0])
    after = Z.joint(model, tok, items[0]["context"])
    assert after == a["joint"] or verdict == "FLOAT-DRIFT" and abs(after - a["joint"]) < 1e-3, \
        f"`joint` after `decode` is {after}, fresh process {a['joint']}"
    base = logits_hashes(model, tok, items[:1])
    head = model.lm_head.weight
    saved = head.data[0, 0].clone()
    head.data[0, 0] = -saved + 1.0
    flipped = logits_hashes(model, tok, items[:1])
    head.data[0, 0] = saved
    assert flipped != base, "one flipped value left the logits hash unchanged"
    assert logits_hashes(model, tok, items[:1]) == base, "restoring the value did not restore the hash"
    ctx.m["ident_verdict"] = verdict
    return {"G_IDENT": {"passed": True, "verdict": verdict}, "joint_fresh": a["joint"], "joint_after_decode": after}


def tiny_patch(state: dict) -> M.Patch:
    """8 sparse values on the head, and rank 1 on one body tensor."""
    head, body = state[HEAD], state[LOWRANK_TENSOR]
    gen = torch.Generator().manual_seed(0)
    arrays = {"idx": np.arange(8, dtype=np.int64) * 3, "values": (head.view(-1)[:8] + 0.01).numpy().copy(),
              "U": (0.001 * torch.randn(body.shape[0], 1, generator=gen)).numpy(),
              "V": (0.001 * torch.randn(body.shape[1], 1, generator=gen)).numpy()}
    ops = [{"op": "sparse", "tensor": HEAD, "idx": "idx", "values": "values"}, {"op": "lowrank", "tensor": LOWRANK_TENSOR, "U": "U", "V": "V"}]
    return M.Patch(ops, arrays)


def worker_replay(ctx: Ctx, args: dict) -> dict:
    """A fresh process: apply at the ambient thread count, hash, and decode."""
    torch.set_num_threads(args["threads"])
    model = ctx.source.model("stage1_1b")
    tok = ctx.source.tok("stage1_1b", model)
    state = M.apply(M.state_of(model), M.Patch.read(args["patch"]))
    M.load_state(model, state)
    rows = [Z.decode(model, tok, x)["generated"].hex() for x in ctx.items]
    return {"root": M.state_root(state), "generated": rows, "threads": torch.get_num_threads()}


def step_apply(ctx: Ctx) -> dict:
    patch = tiny_patch(ctx.s_state)
    path = ctx.out / "tiny_patch"
    patch.write(path)
    n = M.validate(patch, M.keys_shapes(ctx.s_state), patch.size())
    root = M.state_root(M.apply(ctx.s_state, patch))
    one = one_worker(ctx, "replay.t1", patch=str(path), threads=1)
    eight = one_worker(ctx, "replay.t8", patch=str(path), threads=8)
    assert one["root"] == eight["root"] == root, "G-APPLY: replay hash differs"
    verdict = ctx.m.get("ident_verdict", "BITWISE")
    equal = replay_equal(one["generated"], eight["generated"], verdict)
    assert equal["passed"], f"G-APPLY: outputs differ, {equal}"
    changed = M.Patch(patch.ops, {**patch.arrays, "values": patch.arrays["values"].copy()})
    changed.arrays["values"][0] += 0.5
    assert M.state_root(M.apply(ctx.s_state, changed)) != root, "one changed value left the hash unchanged"
    assert M.state_root(M.apply(ctx.s_state, M.Patch())) == M.state_root(ctx.s_state), "apply(S, empty) is not S"
    return {"G_APPLY": {"passed": True}, "N": n, "root": root, "replay": equal, "threads_seen": [one["threads"], eight["threads"]]}


def tail_item_rows(ctx: Ctx, tok) -> tuple:
    """Ids with S mod 16 ≠ 0, and the index of the last byte's prediction."""
    ids = Z.prompt_ids(tok, ctx.items[0]["context"]) + [b + Z.OFFSET for b in ctx.items[0]["gold"].encode()]
    while len(ids) % 16 != 5:
        ids = ids[:-1]
    return ids, len(ids) - 2


def tail_gradient(model, ids: list, t: int) -> float:
    """A registered failing input read in `eval()`, unpadded, outside `grad_pass` by design: the last position's loss
    must read zero gradient through the mLSTM."""
    params = dict(model.named_parameters())
    model.zero_grad(set_to_none=True)
    x = torch.tensor([ids], device=model.device)
    loss = -F.log_softmax(model(x, use_cache=False).logits[0, t].float(), -1)[ids[t + 1]]
    loss.backward()
    grad = params[MLSTM_WEIGHT].grad
    value = 0.0 if grad is None else float(grad.norm())
    model.zero_grad(set_to_none=True)
    return value


def answer_loss(t: int):
    """−log p of the fused class at one answer byte, on this model's own parse."""
    def loss(logits, ids, mask):
        target = ids[0, t + 1] + Z.BOUNDARY * mask[0, t + 1].long()
        return -F.log_softmax(logits[0, t].float(), -1)[target]
    return loss


def finite_difference(model, ids: list, t: int) -> dict:
    """At one answer byte: central difference on the mLSTM weight with the largest gradient, against autograd. A decoder weight
    cannot move the predictor, so the parse is the same on both sides."""
    loss_fn = answer_loss(t)
    grad = B.grad_pass(model, {"rows": [ids]}, loss_fn, [MLSTM_WEIGHT])[MLSTM_WEIGHT]
    i = int(grad.abs().view(-1).argmax())
    ag = float(grad.view(-1)[i])
    p = dict(model.named_parameters())[MLSTM_WEIGHT]
    w = float(p.data.view(-1)[i])
    eps = max(abs(w) * 0.01, 1e-3)
    was = model.training
    model.train()

    def at(value: float) -> float:
        p.data.view(-1)[i] = value
        logits, x, mask = B.forward(model, [ids])
        return float(loss_fn(logits, x, mask))
    with torch.no_grad():
        fd = (at(w + eps) - at(w - eps)) / (2 * eps)
        p.data.view(-1)[i] = w
    model.train(was)
    return {"fd": fd, "autograd": ag, "eps": eps, "index": i, "passed": fd_agrees(fd, ag)}


def fold_correct(model, tok, items: list) -> list:
    """Folded read on padded rows, in the model's current mode, so `train()` and `eval()` kernels read the same input."""
    out = []
    with torch.no_grad():
        for item in items:
            ctx_ids = Z.prompt_ids(tok, item["context"])
            cont = [b + Z.OFFSET for b in item["gold"].encode("utf-8")]
            logits, _, _ = B.forward(model, [ctx_ids + cont + [Z.NEWLINE_ID]])
            start = len(ctx_ids) - 1
            greedy = Z.fold_probs(logits[0, start:start + len(cont)]).argmax(-1).tolist()
            out.append(greedy == cont)
    return out


def doc_rows(items: list) -> list:
    """Items as zero-shot D_c documents: `Question: ...\\nAnswer: "...".` J0b has no D_c shard, and this is its format."""
    rows = []
    for x in items:
        question = x["context"].rsplit("\n", 1)[1].rsplit(" Answer: \"", 1)[0]
        rows.append(B.cute_style_row(x["id"], f"Question: {question}\nAnswer: \"{x['gold']}{Z.closing(x)}."))
    return rows


def ordinary_rows() -> list:
    text = " ".join(I.SMOKE_SENTENCES)
    return [B.ordinary_row(f"o{i}", text[i * 16:i * 16 + 256]) for i in range(16)]


def support_of(state: dict, name: str, n: int, seed: int) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    return torch.randperm(state[name].numel(), generator=gen)[:n].sort().values


def step_grad(ctx: Ctx) -> dict:
    model, tok = ctx.models["stage1_1b"], ctx.toks["stage1_1b"]
    out: dict = {}
    item = ctx.items[0]
    ids = Z.prompt_ids(tok, item["context"]) + [b + Z.OFFSET for b in item["gold"].encode()] + [Z.NEWLINE_ID]
    t = len(ids) - 3
    model.train()
    assert must_raise(AssertionError, lambda: model(torch.tensor([ids[:65]], device=model.device), use_cache=False)), \
        "train() ran S % 64 != 0: the padding rule is not what the spec says"
    model.eval()
    grads = B.grad_pass(model, {"rows": [ids]}, answer_loss(t), [MLSTM_WEIGHT, BODY_WEIGHT])
    out["flow"] = {n: float(g.norm()) for n, g in grads.items()}
    assert set(out["flow"]) == {MLSTM_WEIGHT, BODY_WEIGHT} and all(v > 0 for v in out["flow"].values()), f"G-GRAD: {out['flow']}"
    tail_ids, tail_t = tail_item_rows(ctx, tok)
    out["eval_tail_gradient"] = tail_gradient(model, tail_ids, tail_t)
    assert out["eval_tail_gradient"] == 0.0, f"a tail position in eval() read {out['eval_tail_gradient']} through the mLSTM"
    out["finite_difference"] = finite_difference(model, ids, t)
    assert out["finite_difference"]["passed"], f"G-GRAD: {out['finite_difference']}"
    in_eval = fold_correct(model, tok, ctx.items)
    model.train()
    in_train = fold_correct(model, tok, ctx.items)
    model.eval()
    out["train_vs_eval"] = agree_within(in_train, in_eval)
    assert out["train_vs_eval"]["passed"], f"G-GRAD: {out['train_vs_eval']}"
    out["batch"] = batch_check(model, [r["ids"] for r in doc_rows(ctx.items[::ctx.n_per_task + 7][:6])])
    assert out["batch"]["passed"], f"T10: {out['batch']}"
    out.update(fit_checks(ctx, model))
    out["G_GRAD"] = {"passed": True}
    return out


def batch_check(model, rows: list) -> dict:
    """T10: on real bytes, a row's logits in an equal-patch batch equal its logits alone. Failing input: the raw parses, whose
    patch counts differ, must shift patches and move the logits."""
    with torch.no_grad():
        logits, ids, mask = B.forward(model, rows)
        alone = [B.forward(model, [r])[0] for r in rows]
        gap = max(float((logits[i, :len(r)] - alone[i][0, :len(r)]).abs().max()) for i, r in enumerate(rows))
        raw = Z.predictor_mask(model, ids)
        assert int(raw.sum(1).min()) != int(raw.sum(1).max()), "the failing input needs unequal patch counts"
        shifted = model(ids, boundary_mask=raw, use_cache=False).logits
        shift = max(float((shifted[i, :len(r)] - alone[i][0, :len(r)]).abs().max()) for i, r in enumerate(rows))
    return {"equal_patches_gap": gap, "raw_parse_gap": shift, "patches": int(mask[0].sum()), "passed": gap <= BATCH_LIMIT < shift}


def fit_checks(ctx: Ctx, model) -> dict:
    """20 steps lower CE on one fixed set of 4 rows, so the first and last losses read the same data; realized entries equal the
    mask; a zero-size mask changes nothing. S is restored after each."""
    state = ctx.s_state
    d_c = doc_rows(ctx.items[:4])
    support = {HEAD: support_of(state, HEAD, 4096, 0), MLSTM_WEIGHT: support_of(state, MLSTM_WEIGHT, 4096, 1)}
    cfg = {"w_kl": 0.0, "w_anchor": 0.0, "w_ce": 1.0, "lr": 1e-3, "steps": FIT_STEPS["ce"], "batch_c": 4}
    rec = B.fit(model, support, {}, d_c, [], cfg)
    first, last = rec["rows"][0]["ce"], rec["rows"][-1]["ce"]
    assert last < first, f"G-GRAD: 20 steps did not lower CE, {first} to {last}"
    assert rec["changed_entries"] == rec["mask_size"], f"realized {rec['changed_entries']} against mask {rec['mask_size']}"
    patched = M.state_root(M.state_of(model))
    assert M.state_root(M.apply(state, rec["patch"])) == patched, "the fit's patch does not replay to the fitted weights"
    M.load_state(model, state)
    empty = B.fit(model, {}, {}, d_c, [], cfg)
    assert empty["changed_entries"] == 0 and M.state_root(M.state_of(model)) == M.state_root(state), "a zero-size mask changed weights"
    return {"ce_first": first, "ce_last": last, "changed_entries": rec["changed_entries"], "mask_size": rec["mask_size"]}


def step_bos(ctx: Ctx) -> dict:
    """O by `token_decode` with and without BOS. In a full run the choice is the OLMES read nearer O's published 23.6."""
    model, tok = ctx.models["token_1b"], ctx.toks["token_1b"]
    out = {}
    for name, bos in (("with", True), ("without", False)):
        _, out[name] = Z.score_set(model, tok, ctx.items, lambda m, t, x, b=bos: Z.token_decode(m, t, x, bos=b))
    out["choice"] = None
    return out


def step_cute(ctx: Ctx) -> dict:
    """G-CUTE: `fold` through OLMES, batch 1, on the published 14,000. On a miss, the OLMES command at batch 32."""
    from infra.pg.diff_harvest import hf_online_setup
    hf_online_setup()
    root = ctx.out / "olmes"
    out = {"F_batch1": Z.fold_published("final_1b", ["cute"], root / "F_1", batch_size=1)}
    gate = cute_gate(out["F_batch1"])
    if not gate["passed"]:
        out["F_batch32"] = Z.fold_published("final_1b", ["cute"], root / "F_32", batch_size=32)
        gate = {**cute_gate(out["F_batch32"]), "batch_gap": gate["value"]}
    assert gate["passed"], f"G-CUTE: {gate}"
    out["S"] = Z.fold_published("stage1_1b", ["cute"], root / "S_1", batch_size=1)
    for name, bos in (("O_bos", True), ("O_nobos", False)):
        out[name] = Z.fold_published("token_1b", ["cute"], root / name, batch_size=1, add_bos=bos)
    distance = {n: abs(100 * out[n]["cute"]["greedy_acc"] - CUTE_PUBLISHED["token_1b"]) for n in ("O_bos", "O_nobos")}
    ctx.m["bos_choice"] = min(distance, key=distance.get)
    out["shuffled_gold"] = shuffled_gold(ctx, published_read_items())
    out["G_CUTE"] = {**gate, "bos_choice": ctx.m["bos_choice"]}
    return out


def published_read_items() -> list:
    """Every fourth published item of the 12 tasks, 3,000 in all. Yes/No tasks keep about half their score under a shuffle, so a
    small read of a check with a ceiling of 10 can fail by chance."""
    from datasets import load_dataset
    data = load_dataset("leukas/cute", revision=Z.CUTE_REVISION)
    rows = [{"split": split, "prompt": r["prompt"], "answer": r["answer"]} for split in data for r in data[split]]
    return I.published_items(rows)[::4]


def shuffled_gold(ctx: Ctx, items: list) -> float:
    """Gold shuffled within each task, read by `ffold` on F, since OLMES takes no shuffle."""
    by_task = collections.defaultdict(list)
    for x in items:
        by_task[x["task"]].append(x)
    rng = random.Random(0)
    shuffled = []
    for task, items in by_task.items():
        golds = [x["gold"] for x in items]
        rng.shuffle(golds)
        shuffled += [{**x, "gold": g} for x, g in zip(items, golds)]
    _, tot = Z.score_set(ctx.models["final_1b"], ctx.toks["final_1b"], shuffled, Z.ffold)
    assert tot["C"] < SHUFFLED_CEILING, f"G-CUTE failing input: gold shuffled scores {tot['C']}"
    return tot["C"]


def rate(fn, items: list, count) -> float:
    t0 = time.time()
    n = sum(count(x, fn(x)) for x in items)
    return n / (time.time() - t0)


def worker_throughput(ctx: Ctx, args: dict) -> dict:
    model = ctx.source.model("stage1_1b")
    tok = ctx.source.tok("stage1_1b", model)
    return {"bytes_s": rate(lambda x: Z.decode(model, tok, x), ctx.items, lambda x, r: len(r["generated"]))}


def step_speed(ctx: Ctx) -> dict:
    """`decode` and `forward` bytes/s, training bytes/s through `fit` with its padding and batch rule, and `f`. Then `decode`
    throughput at 1, 2 and 4 processes, with F and O off the GPU to leave room."""
    s, tok, f = ctx.models["stage1_1b"], ctx.toks["stage1_1b"], ctx.models["final_1b"]
    out = {"decode_bytes_s": rate(lambda x: Z.decode(s, tok, x), ctx.items, lambda x, r: len(r["generated"])),
           "forward_bytes_s": rate(lambda x: Z.ffold(s, tok, x), ctx.items, lambda x, r: len(x["context"].encode()) + len(r["gold"]) + 2)}
    support = {HEAD: support_of(ctx.s_state, HEAD, 500, 2), MLSTM_WEIGHT: support_of(ctx.s_state, MLSTM_WEIGHT, 500, 3)}
    # a speed read: the anchor is S itself, so its KL reads 0, and the forward it costs is still counted
    rec = B.fit(s, support, {"F": f, "S": s}, doc_rows(ctx.items), ordinary_rows(), {"steps": FIT_STEPS["speed"]})
    M.load_state(s, ctx.s_state)
    out["train_bytes_s"] = rec["bytes"] / rec["seconds"]
    out["f"] = H100_TRAIN_BYTES_S / out["train_bytes_s"]
    del s, f
    ctx.models.clear()
    gc.collect()
    if not ctx.source.fake:
        torch.cuda.empty_cache()
    out["processes"] = {}
    for n in PROCESS_COUNTS:
        results = wait_workers(ctx, {f"throughput.{n}.{i}": run_worker(ctx, f"throughput.{n}.{i}") for i in range(n)})
        out["processes"][str(n)] = {"per_process": [r["bytes_s"] for r in results.values()], "total": sum(r["bytes_s"] for r in results.values())}
    return out


WORKERS = {"logits": worker_logits, "replay": worker_replay, "throughput": worker_throughput}


def steps(smoke: bool) -> list:
    first = [("env", step_env), ("load", step_load), ("decode", step_decode), ("ident", step_ident), ("apply", step_apply),
             ("grad", step_grad), ("bos", step_bos)]
    return first + ([] if smoke else [("cute", step_cute)]) + [("speed", step_speed)]


def run(ctx: Ctx) -> dict:
    for name, fn in steps(ctx.smoke):
        t0 = time.time()
        ctx.m[name] = fn(ctx)
        ctx.m["seconds"][name] = time.time() - t0
        ctx.m["steps_done"].append(name)
        dump(ctx)
    return ctx.m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--fake", action="store_true")
    ap.add_argument("--worker", choices=sorted(WORKERS))
    ap.add_argument("--result")
    ap.add_argument("--args", default="{}")
    a = ap.parse_args()
    from infra.aws_pg.jobs.bytegraft_args import write_args
    write_args(a)          # the command, beside the output, first thing
    ctx = Ctx(a.out, a.smoke, Source(a.fake))
    if a.worker:
        pathlib.Path(a.result).write_text(json.dumps(WORKERS[a.worker](ctx, json.loads(a.args))))
        return
    run(ctx)
    print("BYTEGRAFT_ENV_OK")


if __name__ == "__main__":
    from infra.pg import bytegraft_venv
    bytegraft_venv.ensure()
    main()
