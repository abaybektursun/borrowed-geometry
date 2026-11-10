"""BYTEGRAFT helper library, inside the kernel (SPEC 9.2, RESEARCH_methods.md section E). All of it is optional.

Working state: the kernel starts with P0 loaded. `reset()` returns to S and `load_patch(p)` sets S + p.
A helper that takes `patch=None` reads the working state. Models come from `state("S")`, `state("F")`,
`state("O")` for CPU tensors and `model("S")`, `model("F")`, `model("O")`, `work_model()` on the GPU.

    rank_delta(selector, k)         rank F - S: "norm", "svd", "grad", "random"; "gnorm" ranks by gradient alone
    fit(support, fit_cfg)           the default coherence step on a named support
    gains(layers, method)           RMSNorm gains: "repair" (statistics) or "fit" (gradient)
    solve(tensor, columns, keys, targets, ridge)   closed-form re-solve inside a support
    contrast(items_a, items_b, layer)   neuron and component contrast between two item sets
    disagree(items)                 S and F top classes, ranks and entropy per position
    prune(patch, method)            "ddmin" or "gates"
    meters(patch)                   realized change, variance ratio, KL to S, off-language signature
    size(patch)                     N, bits, changed entries after the cast, neurons and tensors touched
    score_dev(patch), score_many(patches, items)   `decode` reads at batch 1
    capture(items, layers, patch)   module outputs, one CPU tensor per item
    trace(item, patch)              one item on S and on the patch, with the distance per layer
    ablate(patch, groups)           the score with each group of ops taken out
    gen_items(task, words)          fresh items; only train_words, train_rand_words and dev words are allowed
    guard_proxy(patch)              the sample of the retained battery
    sparse_patch(entries), save_patch(patch, name), load_patch(patch), tokenizer()
    grad_pass(batch, loss_fn, patch, names), gradient(items, patch, names)

Per item and per neuron (MISSION.md working rule 7). "The deciding row" is the body row that predicts gold byte j*, where j* is S's
first wrong answer byte under `decode` on that item, or, when S gets it right, the first gold byte that is not a space (SPEC §3.8,
C51). j* is fixed by S, so every model and state is read at the same position of an item. The model reads the prompt plus gold[:j*],
teacher-forced, on the parse `generate` builds when it writes those bytes (`_decide`). Every function below that reads the deciding row
also takes `offset=`, any answer position j in [0, L), to read the row that predicts gold byte j instead. Records carry
`deciding_offset`, `deciding_gold_byte` and `deciding_rule`. A model argument is "S", "F", "O", or None for the working state.

    Two options on the two read tools (SPEC C59, C60): target="gold" reads the folded gold logit, target="margin" B4's margin (the gold
    byte against S's wrong byte); rows="deciding" acts on the deciding body row alone, rows="all" on every body row up to it, which is
    what a weight change does (attribution then also names the rows that carry each neuron, with their bytes).

    acts(model, item, layer, offset=None)   down-projection inputs [rows, I], the deciding row, whether rows are patches or bytes
    patch(item, layer, neurons, donor="F", host="S", offset=None)   the host's `decode` with the donor's activations at those neurons,
                                    the donor run under the host's boundary mask
    ablate_effect(item, layer, neurons, model="S", offset=None)   exact change of the deciding gold byte's probability, zeroed at the
                                    deciding row
      ablate_effect(..., rows="all")  the same, zeroed at every body row up to the deciding row: what zeroing their columns does
      ablate_effect(..., rows="all_but_first" | "first")  rows 1 to the deciding row, or row 0 (BOS) alone, to split an every-row effect
    attribution(model, item, layer, offset=None)   attribution patching: activation times gradient of the deciding gold byte's logit,
                                    per neuron, in float32; offered only once its check against exact ablation is recorded (SPEC §3.8)
      attribution(..., rows="all")  each neuron's sum over those rows, with by_row (top 200 (row, neuron, value)) and row_text; its own check;
                                    per neuron the cancellation ratio and row 0's share: verify exactly where rows cancel or BOS carries it
    step(item, offset=None)         cosine of S's and F's residual streams per layer at the deciding row, F under S's mask; where they part
    copy_effect(layer, neurons, items)  S with F's gate row, up row and down column of those neurons, scored by `decode`, with each
                                    item's margin at the deciding row before and after (SPEC C61)
    write_neuron(layer, n, gate_row, up_row, down_col, reason)   writes slices into the working state, with a stated reason
    work_patch()                    the working state as a sparse patch against S, for save_patch, check and commit

    The same per attention head. Head h of a body layer is rows h*128 to (h+1)*128 of q_proj, k_proj and v_proj, those columns of
    o_proj, and those 128 entries of the q_norm and k_norm gains (16 heads, no GQA); its output is those columns of o_proj's input.
    q_norm and k_norm divide by one RMS over all 16 heads' coordinates, so the q or k rows of one head rescale all 16 heads' q and k;
    the gain entries act on the head alone. A whole head is 1,048,832 numbers, 170.7 neurons.
    head_patch(item, layer, heads, donor="F", host="S", offset=None, rows="all")   the host's `decode` with the donor's head outputs,
                                    the donor run under the host's boundary mask; rows="deciding" puts them at the deciding row only
    head_ablate_effect(item, layer, heads, model="S", offset=None, target="gold", rows="deciding")   exact change when those heads'
                                    outputs are zeroed, parse fixed; rows and target as ablate_effect's
    head_pattern(model, item, layer, head, offset=None)   the head's attention weights at the deciding row over body rows, with each top
                                    row's bytes: what the head reads; checked against the forward's own head output
    head_copy_effect(layer, heads, items)   S with F's slices of those heads (q, k, v rows, o columns, q_norm and k_norm gain entries),
                                    scored by `decode`, margins before and after
    write_head(layer, head, q_rows, k_rows, v_rows, o_cols, q_gain, k_gain, reason)   writes a head's slices into the working state, with
                                    a stated reason
    write_lowrank(tensor, u, v, reason)   a rank-1 term u vᵀ on a 2-D body weight with a stated reason, m + n stored numbers (4,096 on a
                                    2048 × 2048 projection); `work_patch()` holds a tensor's terms as one `lowrank` op
    write_lowrank_init(tensor, reason, seed)   a term that starts at zero change, u = 0 and v as the scripted LoRA arm draws it
    fit_terms(fit_cfg, alpha)       the default coherence step on the working state's rank-1 terms, every other entry held; with alpha,
                                    LoRA's form S + (α/r) U Vᵀ, as the scripted LoRA comparison trained (alpha=32, rate 1e-4)
    term_reads(tensor, items, top=10)   one rank-1 term's detector value v·x at every row of each item, x the linear layer's actual input,
                                    on S and on the working model, S's parse, with the bytes of the top rows: what the term fires on
    term_effect(tensor, item, offset=None)   exact change of the folded gold log-odds at the deciding row when that one term is removed from
                                    the working state, S's parse held fixed
    realized_change(theta, items, offset=None)   residual-stream change θ − S and KL(S ‖ θ) at the deciding rows
    sparse_sample(fraction, seed, scale)   S plus a random fraction of Δ = F − S in the MLP tensors, scaled

Stage A's reads (round 1, SPEC v2.6 §8), outside the editor's list: graft_hooks and graft_decode (the donor's body weights at chosen
body positions, adoption A3), add_at (a vector added to a body layer's output, adoption A5).

Low-rank factors, outside the editor's list, for the scripted matched comparisons and the round arms (`bytegraft_arms` names them):
svd_table and keep_svd (singular components of a delta, chosen by σ² per stored number under a cap), lora_start (LoRA's start, U = 0
and V drawn by a seed), factor_fit (the default coherence step on the factors of a `lowrank` patch, from S). `fit_terms` runs the same
loop on the working state's own terms.

Gradients: grad_pass is the one path. It pads to a multiple of 64 in train(). In eval() the last S mod 16
positions run a forward-only Triton step, so an unpadded backward() in eval() returns a partial gradient at
the tail, with no error (SPEC 7, G-GRAD).

Reads are batch 1, since batch composition changes Bolmo's logits. Every helper raises on input it cannot use.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import time
from pathlib import Path

import numpy as np
import torch

from infra.pg.bytegraft_items import read_jsonl
from infra.pg.bytegraft_kernel import load_core
from infra.pg.bytegraft_models import HEAD_SLICES, NEURON_SLICES as SLICES, head_slice, neuron_slice, tensor_sha
from infra.pg.bytegraft_neuronmap import down_inputs

__all__ = ["reset", "load_patch", "save_patch", "state", "model", "work_model", "dev_items", "probe_items",
           "rank_delta", "fit", "gains", "solve", "contrast", "disagree", "prune", "meters", "size", "score_dev",
           "score_many", "capture", "trace", "ablate", "gen_items", "guard_proxy", "grad_pass", "gradient",
           "sparse_patch", "tokenizer", "cfg", "core", "top_contexts", "acts", "patch", "ablate_effect", "attribution",
           "step", "copy_effect", "write_neuron", "work_patch", "realized_change", "sparse_sample",
           "head_patch", "head_ablate_effect", "head_pattern", "head_copy_effect", "write_head", "write_reasons", "write_lowrank", "write_lowrank_init", "fit_terms",
           "term_reads", "term_effect"]

KEYS = {"S": "stage1_1b", "F": "final_1b", "O": "token_1b"}
BODY = re.compile(r"^model\.layers\.(\d+)\.")
NEURON_ROW = ("mlp.gate_proj.weight", "mlp.up_proj.weight")      # row n belongs to neuron n
NEURON_COL = "mlp.down_proj.weight"                              # column n belongs to neuron n
GAIN_MODULES = ("post_attention_layernorm", "post_feedforward_layernorm")
MAX_BLOCKS = 4096                                                # atoms in one ddmin, past which they go in runs
DOWN = "model.layers.{}.mlp.down_proj"
PART_AT = 0.9                                                    # `step`: the cosine under which S and F have parted
ATTRIBUTION_AT = 0.7      # SPEC §3.8: `attribution` runs only when its recorded check reads a Spearman at least this

cfg: dict = {}
core = None
_tok = None
_states: dict = {}
_models: dict = {}
_sets: dict = {}
_work = None              # working state; None means not built yet. It never shares a tensor with S's cached state.
_work_patch = None
_terms: dict = {}          # the working state's rank-1 terms, {tensor: [(u [m], v [n]), ...]} (`write_lowrank`, a loaded patch's lowrank ops)
_loaded = None            # (the state or patch the working model holds, its fingerprint); None means reload
_S_CHECK: dict = {}       # S's state root when S was loaded, and the fingerprint at the last hash (review of 2026-11-08, C8)


def top_contexts(layer: int, neuron: int, model: str = "S", k: int = 20, root: str = "/work/bank/neurons_topk") -> dict:
    """The neuron map: the strongest contexts per sign of one body neuron on S or on F, from the editor's data folder (SPEC v2.5 §9.2)."""
    from infra.pg.bytegraft_neuronmap import top_contexts as _top
    return _top(layer, neuron, model, k, root)


def boot(path: str) -> None:
    """Called once at kernel start. Weights load on first use, so a restart is fast and a cell pays for its reads."""
    global core
    cfg.update(json.loads(Path(path).read_text()))
    core = load_core(cfg["core"])
    torch.manual_seed(cfg["seed"])


def state(name: str) -> dict:
    """CPU state of S, F or O. With `s_override` in the config (the control run R1), S is that state in place of the pin. S's state
    root is taken when it loads, and `save_patch` and `copy_effect` check it (`_check_s`)."""
    if name not in _states:
        _states[name] = {k: v.detach().cpu() for k, v in core.models.state_of(
            core.models.load(KEYS[name], device="cpu")).items()}
        if name == "S" and cfg.get("s_override"):
            _states[name] = core.models.with_override(_states[name], cfg["s_override"])
        if name == "S":
            _S_CHECK.update(root=core.models.state_root(_states["S"]), fingerprint=_fingerprint(_states["S"]))
    return _states[name]


def _fingerprint(st: dict) -> tuple:
    """Per tensor of a state, its storage address and torch's in-place version counter: a tensor replaced or written in place since
    changes it. A write through a `.numpy()` view does not bump the counter."""
    return tuple((k, v.data_ptr(), v._version) for k, v in st.items())


def _check_s(full: bool) -> None:
    """S's cached state is the S that was loaded: its state root equals the root taken at load (review of 2026-11-08, C8). With `full`
    False the state is hashed again only when a tensor of it was replaced or written in place since the last hash."""
    s = state("S")
    fp = _fingerprint(s)
    if full or fp != _S_CHECK["fingerprint"]:
        root = core.models.state_root(s)
        if root != _S_CHECK["root"]:
            raise RuntimeError(f"S's cached state was changed in place: state root {root[:12]} against {_S_CHECK['root'][:12]} at load; "
                               "restart the kernel")
        _S_CHECK["fingerprint"] = fp


def _owned(st: dict) -> dict:
    """`st` with each tensor it shares with S's cached state copied, so an in-place edit of the working state leaves S as it is."""
    s = state("S")
    return {k: (v.clone() if v is s.get(k) else v) for k, v in st.items()}


def _param_fp(m) -> tuple:
    """Per parameter of a model on the GPU, its storage address and torch's in-place version counter: a cheap fingerprint that changes
    when a parameter is replaced or written in place (review of 2026-11-09, N6)."""
    return tuple((n, p.data_ptr(), p._version) for n, p in m.named_parameters())


def model(name: str):
    """S, F or O on the GPU, unchanged. S carries `s_override` when the config names one. S's GPU fingerprint is taken when it loads."""
    if name not in _models:
        _models[name] = core.models.load(KEYS[name], device=cfg["device"])
        if name == "S" and cfg.get("s_override"):
            core.models.load_state(_models[name], state("S"))
        if name == "S":
            _S_CHECK["gpu"] = _param_fp(_models[name])
    return _models[name]


def tokenizer(source=None):
    """Bolmo's tokenizer is the model's own, so this loads the working model on first use. `source`, a model this process already
    holds (S, in the ieee diagnostic's child that loads S alone; review of 2026-11-09, U1), gives it instead, and nothing is loaded."""
    global _tok
    if _tok is None:
        _tok = core.models.tokenizer_for(KEYS["S"], source if source is not None else _bare_model())    # must not change what the model holds
    return _tok


def _start_state() -> dict:
    global _work, _work_patch, _terms
    if _work is None:
        _work_patch = core.models.Patch.read(cfg["start_patch"])
        _work, _terms = _owned(core.models.apply(state("S"), _work_patch)), _terms_of(_work_patch)
    return _work


def work_model():
    """The GPU model that holds the working state."""
    return _use(None)


def _bare_model():
    """The one working model object, with whatever it holds."""
    if "work" not in _models:
        _models["work"] = core.models.load(KEYS["S"], device=cfg["device"])
    return _models["work"]


def _use(patch):
    """The working model loaded with S + patch, with a whole state dict, or with the working state when patch is None. A dict is
    loaded again when any of its tensors was replaced or written in place since it was loaded (`_fingerprint`; review C8)."""
    global _loaded
    want = _start_state() if patch is None else patch
    fp = _fingerprint(want) if isinstance(want, dict) else None
    if _loaded is None or _loaded[0] is not want or _loaded[1] != fp:
        core.models.load_state(_bare_model(), want if isinstance(want, dict) else core.models.apply(state("S"), patch))
        _loaded = (want, fp)
    return _models["work"]


def forget_loaded() -> None:
    """Drops this library's reference to the state last loaded into the working model, so a candidate's whole state (5.9 GB on the CPU)
    can leave host memory once its entry is written; the next `_use` loads its state again (GPU smoke test 1, 2026-11-09)."""
    global _loaded
    _loaded = None


def reset() -> None:
    """Return the working state to S, as a copy: an in-place edit of the working state leaves S's cached state as it is."""
    global _work, _work_patch, _terms
    _work, _work_patch, _terms = _owned(state("S")), None, {}
    print("working state is S")


def load_patch(patch) -> None:
    """Set the working state to S + patch. The patch's `lowrank` ops become the working state's rank-1 terms, so `work_patch()` gives
    them back as `lowrank` ops and not as every entry they move."""
    global _work, _work_patch, _terms
    _work, _work_patch, _terms = _owned(core.models.apply(state("S"), patch)), patch, _terms_of(patch)


def _terms_of(patch) -> dict:
    """{tensor: [(u, v), ...]}: one term per column of each of the patch's `lowrank` ops. A tensor with two lowrank ops raises: `apply`
    casts to float32 after each op while the terms are summed in one F64 pass, so the working state would differ from S plus its terms
    at about a quarter of the entries, and `work_patch()` would return them as sparse entries (review of 2026-11-10, C1). Merge them into
    one op first."""
    out: dict = {}
    many = sorted({op["tensor"] for op in patch.ops if op["op"] == "lowrank" and sum(o["op"] == "lowrank" and o["tensor"] == op["tensor"] for o in patch.ops) > 1})
    if many:
        raise ValueError(f"a patch with two lowrank ops on one tensor cannot be loaded as terms: {many[:3]}; put each tensor's columns in one op")
    for op in patch.ops:
        if op["op"] == "lowrank":
            U, V = torch.as_tensor(patch.arrays[op["U"]]), torch.as_tensor(patch.arrays[op["V"]])
            out.setdefault(op["tensor"], []).extend((U[:, c].clone(), V[:, c].clone()) for c in range(U.shape[1]))
    return out


def _terms_patch(terms: dict):
    """One `lowrank` op per tensor, its terms as the columns of U and V in order."""
    ops, arrays = [], {}
    for i, (name, pairs) in enumerate(sorted(terms.items())):
        arrays[f"t{i}.U"] = torch.stack([u for u, _ in pairs], 1).numpy().astype(np.float32)
        arrays[f"t{i}.V"] = torch.stack([v for _, v in pairs], 1).numpy().astype(np.float32)
        ops.append({"op": "lowrank", "tensor": name, "U": f"t{i}.U", "V": f"t{i}.V"})
    return core.models.Patch(ops, arrays)


def save_patch(patch, name: str) -> str:
    """Write outbox/<name>/ for `check` and `commit`. S's cached state must still hash to the root taken when it loaded."""
    _check_s(full=True)
    dest = Path(cfg["outbox"]) / name
    if dest.exists():
        raise FileExistsError(f"outbox/{name} exists; use a new name")
    dest.mkdir(parents=True)
    patch.write(dest)
    return name


def sparse_patch(entries: dict, tool: str | None = None):
    """A patch of `sparse` ops from {tensor: (flat indices, new values)}. `tool` labels its ops in patch_meta.json."""
    ops, arrays = [], {}
    for i, (name, (idx, values)) in enumerate(entries.items()):
        idx, values = np.asarray(idx, dtype=np.int64), np.asarray(values, dtype=np.float32)
        if idx.ndim != 1 or idx.shape != values.shape:
            raise ValueError(f"{name}: idx {idx.shape} and values {values.shape} differ")
        arrays[f"i{i}"], arrays[f"v{i}"] = idx, values
        ops.append({"op": "sparse", "tensor": name, "idx": f"i{i}", "values": f"v{i}"})
    return core.models.Patch(ops=ops, arrays=arrays, tools=[tool] * len(ops) if tool else [])


def dev_items() -> list:
    """The `dev` items, a list of dicts: `id` ("dev:<task>:<n>"), `task`, `context` (the prompt), `gold` and `word_or_sentence`."""
    return _set("dev")


def probe_items() -> list:
    """The `probe` items: a few per task and some ordinary text, for activation reads and the meters."""
    return _set("probe")


def _set(name: str) -> list:
    if name not in _sets:
        _sets[name] = core.items.load_set(cfg[name])
    return _sets[name]


def _ordinary(n: int = 8) -> list:
    """Ordinary passages of `probe`."""
    out = [x for x in probe_items() if x["task"] == "ordinary"]
    if not out:
        raise ValueError("probe holds no ordinary passages")
    return out[:n]


def _stratified(n: int) -> list:
    """n dev items, even across tasks, in file order."""
    items = dev_items()
    tasks = sorted({x["task"] for x in items})
    per = math.ceil(n / len(tasks))
    return [x for t in tasks for x in [y for y in items if y["task"] == t][:per]][:n]


def _ids(x) -> torch.Tensor:
    """[1, T] on the GPU: BOS plus context for an item or a string, or an id tensor as given."""
    if torch.is_tensor(x):
        return x.to(cfg["device"])
    text = x["context"] if isinstance(x, dict) else x
    return torch.tensor([core.score.prompt_ids(tokenizer(), text)], device=cfg["device"])


def _logits(m, x) -> torch.Tensor:
    with torch.no_grad():
        return m(_ids(x), use_cache=False).logits[0].float()


def _fold(logits: torch.Tensor) -> torch.Tensor:
    """Log probability of each of the 260 ids, summing a class and its boundary form (x + 260 z)."""
    if logits.shape[-1] != 520:
        raise ValueError(f"expected 520 classes, got {logits.shape[-1]}")
    logp = torch.log_softmax(logits, dim=-1)
    return torch.logsumexp(torch.stack([logp[..., :260], logp[..., 260:]]), dim=0)


# --- gradients ----------------------------------------------------------------------------------------------

def _answer_row(item: dict) -> dict:
    """A row of core fit: ids of prompt plus gold bytes, and the span of the gold bytes."""
    prompt = core.score.prompt_ids(tokenizer(), item["context"])
    gold = [b + core.score.OFFSET for b in item["gold"].encode("utf-8")]
    return {"id": item["id"], "ids": prompt + gold, "answer": (len(prompt), len(prompt) + len(gold))}


def _answer_loss(rows: list):
    """Mean cross entropy on the gold bytes, folded over the boundary class. Reads real positions only."""
    b, t = core.fit.positions(rows)

    def loss(logits: torch.Tensor, ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        at, row = t.to(ids.device), b.to(ids.device)
        return torch.nn.functional.nll_loss(_fold(logits[row, at].float()), ids[row, at + 1])
    return loss


def grad_pass(batch: dict, loss_fn, patch=None, names=None) -> dict:
    """core grad_pass on the working model, or on S + patch. The one gradient path. batch["rows"] is a list of id
    lists; loss_fn(logits, ids, mask) returns a scalar and must read real positions only, since core pads."""
    return core.fit.grad_pass(_use(patch), batch, loss_fn, names)


def gradient(items: list, patch=None, names=None) -> dict:
    """Mean gradient of cross entropy on the gold bytes of `items`, per tensor, on CPU, one item at a time."""
    if not items:
        raise ValueError("no items")
    total: dict = {}
    for item in items:
        row = _answer_row(item)
        for name, g in grad_pass({"rows": [row["ids"]]}, _answer_loss([row]), patch, names).items():
            total[name] = total.get(name, 0) + g.detach() / len(items)
    return {name: g.cpu() for name, g in total.items()}


# --- reads --------------------------------------------------------------------------------------------------

def _neuron_scores(fn) -> dict:
    """{layer: scores per neuron}. fn(name) gives a per-entry tensor; rows of the gate and up projections, columns of the down projection, are summed."""
    out: dict = {}
    for name in state("S"):
        m = BODY.match(name)
        if m is None:
            continue
        layer = int(m.group(1))
        if name.endswith(NEURON_ROW):
            out[layer] = out.get(layer, 0) + fn(name).sum(dim=1)
        elif name.endswith(NEURON_COL):
            out[layer] = out.get(layer, 0) + fn(name).sum(dim=0)
    if not out:
        raise ValueError("no mlp tensors in the body")
    return out


def rank_delta(selector: str = "norm", k: int = 100, items=None, seed: int = 0, donor=None) -> list:
    """Rank Δ = F − S, or `donor` − S for a state of your own. "norm": top ‖Δ(n)‖ per neuron. "grad": top −g·Δ per neuron, on
    64 dev items unless `items` is given. "gnorm": top ‖g(n)‖ with no Δ. "random": a random k neurons. "svd": top singular components by σ² per stored number.
    "gnorm" and "random" read S alone, never F."""
    s = state("S")
    delta = None if selector in ("gnorm", "random") else core.models.delta(s, state("F") if donor is None else donor)
    if selector == "svd":
        return _rank_svd(delta, k)
    if selector == "norm":
        scores = _neuron_scores(lambda n: delta[n].float() ** 2)
    elif selector == "grad":
        names = [n for n in s if BODY.match(n) and n.endswith(NEURON_ROW + (NEURON_COL,))]
        g = gradient(items if items is not None else _stratified(64), names=names)
        scores = _neuron_scores(lambda n: -g[n].float() * delta[n].float())
    elif selector == "gnorm":
        names = [n for n in s if BODY.match(n) and n.endswith(NEURON_ROW + (NEURON_COL,))]
        g = gradient(items if items is not None else _stratified(64), names=names)
        scores = _neuron_scores(lambda n: g[n].float() ** 2)
    elif selector == "random":
        rng = torch.Generator().manual_seed(seed)
        scores = {i: torch.rand(len(v), generator=rng) for i, v in _neuron_scores(lambda n: s[n].float() ** 2).items()}   # S gives the layers and counts
    else:
        raise ValueError(f"unknown selector {selector!r}")
    rows = [(float(v), layer, n) for layer, tensor in scores.items() for n, v in zip(*_topk(tensor, k))]
    rows.sort(reverse=True)
    return [{"layer": layer, "neuron": n, "score": v} for v, layer, n in rows[:k]]


def _topk(tensor: torch.Tensor, k: int) -> tuple:
    top = torch.topk(tensor, min(k, len(tensor)))
    return top.indices.tolist(), top.values.tolist()


def _rank_svd(delta: dict, k: int) -> list:
    rows = []
    for name, d in delta.items():
        if d.ndim != 2:
            continue
        sigma = torch.linalg.svdvals(d.float())
        cost = sum(d.shape)
        rows += [{"tensor": name, "component": i, "sigma": float(v), "score": float(v) ** 2 / cost}
                 for i, v in enumerate(sigma[:k])]
    if not rows:
        raise ValueError("no 2-D tensors in the delta")
    return sorted(rows, key=lambda r: -r["score"])[:k]


def capture(items: list, layers: list, patch=None, name=None) -> dict:
    """{layer: [one [T, width] CPU tensor per item]}. `name` picks S, F or O in place of the working model."""
    m = _use(patch) if name is None else model(name)
    mods = dict(m.named_modules())
    missing = [x for x in layers if x not in mods]
    if missing:
        raise KeyError(f"no such modules: {missing[:5]}")
    out: dict = {x: [] for x in layers}

    def hook(layer):
        def fn(_, __, output):
            x = output[0] if isinstance(output, tuple) else output
            out[layer].append(x[0].detach().float().cpu())
        return fn

    handles = [mods[x].register_forward_hook(hook(x)) for x in layers]
    try:
        for item in items:
            _logits(m, item)
    finally:
        for h in handles:
            h.remove()
    return out


def contrast(items_a: list, items_b: list, layer: str, k: int = 20, patch=None) -> dict:
    """Neurons with the largest standardized gap between two item sets, and each set's mean on the first
    singular component of the pooled item means."""
    if len(items_a) < 2 or len(items_b) < 2:
        raise ValueError("contrast needs at least 2 items per set")
    means = [torch.stack([x.mean(dim=0) for x in capture(s, [layer], patch)[layer]]) for s in (items_a, items_b)]
    gap = means[0].mean(dim=0) - means[1].mean(dim=0)
    spread = ((means[0].var(dim=0) + means[1].var(dim=0)) / 2).sqrt() + 1e-8
    effect = gap / spread
    top = torch.topk(effect.abs(), min(k, len(effect)))
    pooled = torch.cat(means)
    _, _, vh = torch.linalg.svd(pooled - pooled.mean(dim=0), full_matrices=False)
    scores = (pooled - pooled.mean(dim=0)) @ vh[0]
    return {"neurons": [{"neuron": int(i), "effect": float(effect[i]), "gap": float(gap[i])} for i in top.indices],
            "component_a": float(scores[: len(means[0])].mean()), "component_b": float(scores[len(means[0]):].mean())}


def disagree(items: list) -> list:
    """Per item, teacher forced on the gold bytes: top class, gold rank and entropy (bits) of S and F by position, read on each model's
    predictor parse of the whole answer; and where S and F part, given once for the whole library as C51's deciding offset (S's first
    wrong byte, the first divergence) with its rule (review of 2026-11-09, N7)."""
    out = []
    for item in items:
        pos = _deciding(item)
        row = _answer_row(item)
        ids, (at, end) = torch.tensor([row["ids"]], device=cfg["device"]), row["answer"]
        rows = []
        logp = {n: _fold(_logits(model(n), ids)[at - 1: end - 1]) for n in ("S", "F")}
        for t in range(end - at):
            gold = ids[0, at + t]
            row = {"position": t, "gold": int(gold)}
            for n, lp in logp.items():
                row[n] = {"top": int(lp[t].argmax()), "gold_rank": int((lp[t] > lp[t, gold]).sum()),
                          "entropy": float(-(lp[t].exp() * lp[t]).sum() / math.log(2))}
            row["F_rank_in_S"] = int((logp["S"][t] > logp["S"][t, row["F"]["top"]]).sum()) + 1
            rows.append(row)
        out.append({"id": item["id"], "positions": rows, **_deciding_fields(pos)})
    return out


def score_dev(patch=None, items=None) -> dict:
    """`decode` on `dev`, or on `items`. Returns {"totals", "rows"}."""
    m = _use(patch)
    rows, totals = core.score.score_set(m, tokenizer(), items if items is not None else dev_items(), core.score.decode)
    return {"totals": totals, "rows": rows}


def score_many(patches, items=None) -> dict:
    """{name: totals} for a dict or a list of patches. Plan one read to hold many candidates."""
    named = patches if isinstance(patches, dict) else {str(i): p for i, p in enumerate(patches)}
    if not named:
        raise ValueError("no patches")
    return {name: score_dev(p, items)["totals"] for name, p in named.items()}


def guard_proxy(patch=None) -> dict:
    """The sample of the retained battery, by a folded read. The held-out guards stay held out."""
    m = _use(patch)
    rows, totals = core.score.score_set(m, tokenizer(), _set("guard_proxy"), core.score.ffold)
    return {"totals": totals, "rows": rows}


def _layers() -> list:
    found = {int(m.group(1)) for m in map(BODY.match, state("S")) if m}
    if not found:
        raise ValueError("no body layers")
    return [f"model.layers.{i}" for i in sorted(found)]


def trace(item: dict, patch=None) -> dict:
    """One item by `decode` on S and on the patch, with ‖h_patch − h_S‖ per body layer."""
    layers = _layers()
    a, b = capture([item], layers, name="S"), capture([item], layers, patch)
    gap = {x: float((a[x][0] - b[x][0]).norm()) for x in layers}
    return {"S": core.score.decode(model("S"), tokenizer(), item), "patch": core.score.decode(_use(patch), tokenizer(), item),
            "layer_gap": gap}


def gen_items(task: str, words: list) -> list:
    """Fresh items. Words must come from train_words, train_rand_words or the `dev` words."""
    allowed = set(Path(cfg["train_words"]).read_text().split()) | set(Path(cfg["train_rand_words"]).read_text().split())
    allowed |= {x["word_or_sentence"] for x in dev_items()}
    refused = [w for w in words if w not in allowed]
    if refused:
        raise ValueError(f"{len(refused)} of {len(words)} words are outside train_words, train_rand_words and dev")
    if task in core.items.TASKS_CHAR:
        return core.items.char_items("gen", [(w, None) for w in words], cfg["seed"], "gen", tasks=(task,))
    if task not in core.items.TASKS_WORD:
        raise ValueError(f"unknown task {task!r}")
    vocab = Path(cfg["vocab"]).read_text().split()
    mt, md = core.items.moses()
    return [x for x in core.items.word_items("gen", words, cfg["seed"], "gen", vocab, mt, md) if x["task"] == task]


# --- sizes and meters ---------------------------------------------------------------------------------------

def size(patch) -> dict:
    """Stored numbers and what they changed, counted after the cast. A whole state has no stored numbers to count."""
    s = state("S")
    if isinstance(patch, dict):
        return {"N": None, "bits": None, **core.models.realized(s, patch)}
    return {"N": patch.size(), "bits": patch.bits(), **core.models.realized(s, core.models.apply(s, patch))}


def meters(patch) -> dict:
    """Coherence meters: realized change, variance ratio per layer, KL(S ‖ patch) in bits per position on ordinary
    text, and the off-language signature: activity on random ids over activity on text, patch over S, per layer."""
    layers, texts = _layers(), _ordinary()
    h_s, h_p = capture(texts, layers, name="S"), capture(texts, layers, patch)
    variance = {x: float(torch.cat(h_p[x]).var() / torch.cat(h_s[x]).var()) for x in layers}
    kl = []
    for text in texts:
        lp_s = torch.log_softmax(_logits(model("S"), text), dim=-1)
        lp_p = torch.log_softmax(_logits(_use(patch), text), dim=-1)
        kl.append(float((lp_s.exp() * (lp_s - lp_p)).sum(dim=-1).mean()) / math.log(2))
    rng = torch.Generator().manual_seed(0)
    noise = [torch.randint(4, 260, (1, max(len(h_s[layers[0]][0]), 8)), generator=rng) for _ in texts]
    n_s, n_p = capture(noise, layers, name="S"), capture(noise, layers, patch)

    def activity(h):
        return float(torch.cat(h).abs().mean())

    off = {x: (activity(n_p[x]) / activity(h_p[x])) / (activity(n_s[x]) / activity(h_s[x])) for x in layers}
    return {"realized": size(patch), "variance_ratio": variance, "kl_to_s_bits": sum(kl) / len(kl), "off_language": off}


# --- writes -------------------------------------------------------------------------------------------------

def _fit_rows(name: str, make) -> list:
    """D_c or D_o as rows of core fit. The item-set folder holds them as JSON lines of {"id", "text"}."""
    if name not in _sets:
        _sets[name] = [make(r["id"], r["text"]) for r in read_jsonl(cfg[name])]
    return _sets[name]


def fit(support: dict, fit_cfg=None) -> dict:
    """The default coherence step on {tensor: flat indices}. The working state takes the result, the record holds the
    patch of those values, and the data ids go to fit_log.jsonl. With w_kl 0 in `fit_cfg` the loss holds no term in F (cross entropy on
    D_c's answer bytes and the anchor to S on D_o, `bytegraft_fit.skill_loss` and `anchor_loss`), and F is not loaded."""
    global _work, _loaded
    m = _use(None)
    with_f = (fit_cfg or {}).get("w_kl") != 0        # fit's default w_kl is 1
    record = core.fit.fit(m, support, {**({"F": model("F")} if with_f else {}), "S": model("S")}, _fit_rows("d_c", core.fit.cute_style_row),
                          _fit_rows("d_o", core.fit.ordinary_row), fit_cfg or {})
    _work = core.models.state_of(m)
    _loaded = (_work, _fingerprint(_work))
    with open(Path(cfg["scratch"]) / "fit_log.jsonl", "a") as f:
        f.write(json.dumps({"data_ids": record["data_ids"]}) + "\n")
    return record


# --- low-rank factors: moved from bytegraft_arms (2026-11-10) so the editor job's script mode can run the matched low-rank comparisons
# (infra/pg/bytegraft_matched_grad_script.json, arms lora and lora_svd); outside __all__, so the editor's tool reference does not list them.

def svd_table(s: dict, p: dict, device: str) -> list:
    """Singular triples of p − S on every 2-D tensor of `s` that moved, one row per tensor, on CPU in F32."""
    out = []
    for name in sorted(s):
        d = p[name].to(torch.float32) - s[name].to(torch.float32)
        if d.ndim != 2 or not bool(d.any()):
            continue
        u, sigma, vh = torch.linalg.svd(d.to(device), full_matrices=False)
        out.append({"tensor": name, "U": u.float().cpu(), "S": sigma.float().cpu(), "V": vh.T.float().cpu()})
    return out


def keep_svd(table: list, cap: int):
    """Components by σ² per stored number, taken while they fit under `cap`, as `lowrank` ops of U√σ and V√σ. None if none fits."""
    rows = []
    for i, row in enumerate(table):
        cost = row["U"].shape[0] + row["V"].shape[0]
        rows += [(float(v) ** 2 / cost, i, c, cost) for c, v in enumerate(row["S"].tolist()) if v > 0]
    rows.sort(key=lambda r: (-r[0], r[1], r[2]))
    chosen: dict = {}
    left = cap
    for _, i, c, cost in rows:
        if cost <= left:
            chosen.setdefault(i, []).append(c)
            left -= cost
    if not chosen:
        return None
    ops, arrays = [], {}
    for i, comps in sorted(chosen.items()):
        row = table[i]
        root = row["S"][comps].sqrt()
        arrays[f"u{i}"] = (row["U"][:, comps] * root).numpy().astype(np.float32)
        arrays[f"v{i}"] = (row["V"][:, comps] * root).numpy().astype(np.float32)
        ops.append({"op": "lowrank", "tensor": row["tensor"], "U": f"u{i}", "V": f"v{i}"})
    return core.models.Patch(ops, arrays, ["closed-form"] * len(ops))


def _shaken(factors: dict, sigma: float, gen: torch.Generator) -> dict:
    """A10 on factors: noise at gradient time only, a share of each factor's rms. The stored factors never hold it."""
    if not sigma:
        return factors
    return {k: v + sigma * v.detach().pow(2).mean().sqrt() * torch.randn(v.shape, generator=gen).to(v.device) for k, v in factors.items()}


def _train_factors(m, low, held: dict, edits: dict, fit_cfg, scales=None) -> tuple:
    """The default coherence step on the factors of `low` (one `lowrank` op per tensor) on model m: each step writes every such tensor as
    S + c U Vᵀ, then the entries of `edits` (a boolean mask per tensor, or none) at `held`'s values, so the gradient reaches U and V through
    the other entries alone: ∂L/∂U = c G' V and ∂L/∂V = c G'ᵀ U, G' the whole-tensor gradient from the one gradient path with the held
    entries zeroed. c is `scales`' entry for the tensor, 1 when none (PEFT's α/r; `low` stores c U, so its patch is the change itself,
    and U is c U / c while it trains). One AdamW at the schedule's rate for U and V, gradients clipped together, the data, batches and
    stop rule of `fit`; the forward runs in BF16 autocast unless fit_cfg's "amp" is False. The training forward (S + c (U Vᵀ) on the
    device) and the replay of the stored factors (`apply`'s F64 sum) agree up to float32 rounding (review of 2026-11-10, N7). m's
    parameters are written in place; the caller loads the working model again. Returns (factor arrays as `low` stores them, record,
    tensors reached)."""
    B = core.fit
    fc = {**B.DEFAULTS, **(fit_cfg or {})}
    ops, s = low.ops, state("S")
    c = {op["tensor"]: float((scales or {}).get(op["tensor"], 1.0)) for op in ops}
    params = dict(m.named_parameters())
    s_gpu = {op["tensor"]: s[op["tensor"]].to(device=m.device, dtype=torch.float32) for op in ops}
    mask = {t: e.to(m.device) for t, e in edits.items() if bool(e.any())}
    fixed = {t: held[t].to(device=m.device, dtype=torch.float32)[mask[t]] for t in mask}
    factors = {k: torch.nn.Parameter(torch.as_tensor(low.arrays[k]).clone().to(m.device) / (c[op["tensor"]] if k == op["U"] else 1.0))
               for op in ops for k in (op["U"], op["V"])}
    optim = torch.optim.AdamW(list(factors.values()), lr=fc["lr"], betas=fc["betas"], weight_decay=0.0)
    d_c, d_o = _fit_rows("d_c", B.cute_style_row), _fit_rows("d_o", B.ordinary_row)
    gen = torch.Generator().manual_seed(fc["seed"])
    order_c, order_o = torch.randperm(len(d_c), generator=gen), torch.randperm(len(d_o), generator=gen)
    names = [op["tensor"] for op in ops]
    teacher = {**({"F": model("F")} if fc["w_kl"] else {}), "S": model("S")}      # F only when its KL term is on, as `fit`
    points = {max(1, round(p * fc["steps"])) for p in B.READ_POINTS}
    record = {"mask_size": low.size(), "rows": [], "reads": [], "data_ids": [], "bytes": 0, "stopped": None, "held_entries": {t: int(e.sum()) for t, e in mask.items()},
              "scales": sorted(set(c.values())), "cfg": {k: v for k, v in fc.items() if not callable(v)},
              "optimizer": {k: optim.param_groups[0][k] for k in ("weight_decay", "betas", "eps")}}

    def write(fs: dict):
        with torch.no_grad():
            for op in ops:
                t = op["tensor"]
                params[t].copy_(s_gpu[t] + c[t] * (fs[op["U"]] @ fs[op["V"]].T))
                if t in mask:
                    params[t][mask[t]] = fixed[t]
    anchors, reached = [], set()
    for step in range(fc["steps"]):
        rows_c = B.next_rows(d_c, order_c, step * fc["batch_c"], fc["batch_c"])
        rows_o = B.next_rows(d_o, order_o, step * fc["batch_o"], fc["batch_o"]) if fc["w_anchor"] else []
        write(_shaken(factors, fc["noise"], gen))
        grads, terms = B.step_grads(m, names, rows_c, rows_o, teacher, fc)
        reached |= set(grads)
        for op in ops:
            g = grads.get(op["tensor"])      # None: the loss does not reach this tensor (SPEC C63); the optimizer skips its factors
            if g is not None and op["tensor"] in mask:
                g = g.masked_fill(mask[op["tensor"]], 0.0)
            g = None if g is None else c[op["tensor"]] * g
            factors[op["U"]].grad, factors[op["V"]].grad = (None, None) if g is None else (g @ factors[op["V"]].detach(), g.T @ factors[op["U"]].detach())
        grad_norm = float(torch.nn.utils.clip_grad_norm_(list(factors.values()), fc["clip"]))
        lr = B.schedule(step, fc["steps"], fc["lr"], fc["warmup"])
        for group in optim.param_groups:
            group["lr"] = lr
        optim.step()
        ids = [r["id"] for r in rows_c + rows_o]
        record["data_ids"] += ids
        record["bytes"] += B.step_bytes(rows_c, rows_o, fc)
        record["rows"].append({"step": step, "lr": lr, **terms, "grad_norm": grad_norm, "data_ids": ids})
        anchors.append(terms.get("anchor", 0.0))
        if step + 1 in points and fc["read_dev"] is not None:
            write(factors)
            record["reads"].append({"step": step + 1, "dev": fc["read_dev"](m), "kl_s": sum(anchors) / len(anchors)})
            anchors, record["stopped"] = [], B.read_stop(record["reads"], fc, record["reads"][-1]["kl_s"])
        if record["stopped"] is None and record["bytes"] >= fc["max_tokens"] * B.BYTES_PER_TOKEN:
            record["stopped"] = "max_tokens"
        if record["stopped"]:
            break
    with open(Path(cfg["scratch"]) / "fit_log.jsonl", "a") as f:
        f.write(json.dumps({"data_ids": record["data_ids"]}) + "\n")
    out = {k: v.detach().cpu() for k, v in factors.items()}
    for op in ops:
        out[op["U"]] = out[op["U"]] * c[op["tensor"]]
    return {k: v.numpy().astype(np.float32) for k, v in out.items()}, record, reached


def lora_start(ranks: dict, seed: int):
    """LoRA's start in PEFT's defaults, the one code for the matched script's `lora` and `lora_fill` arms and for `write_lowrank_init`:
    per tensor of `ranks` ({name: r}), in sorted order, one `lowrank` op with U = 0 (m × r, LoRA's B) and V uniform in ±1/√n (n × r,
    LoRA's A, n the input width), every V drawn from one generator seeded by `seed`, in that order. The start is S."""
    s = state("S")
    g = torch.Generator().manual_seed(seed)
    ops, arrays = [], {}
    for i, k in enumerate(sorted(ranks)):
        m, n = s[k].shape
        arrays[f"u{i}"] = torch.zeros(m, ranks[k]).numpy()
        arrays[f"v{i}"] = ((torch.rand(n, ranks[k], generator=g) * 2 - 1) / n ** 0.5).numpy()
        ops.append({"op": "lowrank", "tensor": k, "U": f"u{i}", "V": f"v{i}"})
    return core.models.Patch(ops, arrays, ["gradient"] * len(ops))


def factor_fit(patch, fit_cfg=None, alpha=None) -> tuple:
    """The default coherence step on the factors of a `lowrank` patch (A2), from S: the working state is S before and after, whatever it
    held. Size stays (m + n)·r. One lowrank op per tensor and nothing else (`_train_factors`). With `alpha`, LoRA's own form (PEFT;
    "LoRA Without Regret"): each tensor trains as S + (α/r) U Vᵀ, r its op's rank, one rate for U and V; the patch stores (α/r) U, the
    change itself, so a patch passed back in continues in that form. α/r a power of 2 keeps the round trip exact. A tensor the loss never reaches (SPEC C63,
    `no_gradient`) keeps its factors: an op there whose U V^T is 0 (a reset's U = 0) holds S and is dropped, with its numbers; any other op
    stays, untrained; `no_gradient_tensors` in the record. Returns (the fitted patch, the record); the data ids go to fit_log.jsonl."""
    ops = [op for op in patch.ops if op["op"] == "lowrank"]
    assert len(ops) == len(patch.ops) and len({op["tensor"] for op in ops}) == len(ops), "factor_fit takes one lowrank op per tensor"
    load_patch(core.models.Patch())
    scales = {op["tensor"]: alpha / patch.arrays[op["U"]].shape[1] for op in ops} if alpha else None
    out, record, reached = _train_factors(work_model(), patch, {}, {}, fit_cfg, scales)
    load_patch(core.models.Patch())      # a new working state, so the next read loads S again over the factors written above
    unreached, keep, record["no_gradient_tensors"] = set(core.fit.no_gradient(reached, [op["tensor"] for op in ops])), [], {}
    for op in ops:
        if op["tensor"] in unreached:
            held = bool(np.abs(out[op["U"]]).sum() and np.abs(out[op["V"]]).sum())
            record["no_gradient_tensors"][op["tensor"]] = {"stored_numbers": int(out[op["U"]].size + out[op["V"]].size), "dropped_at_S_value": not held,
                                                           "kept_untrained": held}
            if not held:
                continue
        keep.append(op)
    return core.models.Patch(keep, {k: out[k] for op in keep for k in (op["U"], op["V"])}, ["gradient"] * len(keep)), record


def fit_terms(fit_cfg=None, alpha=None) -> dict:
    """Trains your rank-1 terms' factors, all else held. The scripted LoRA comparison used alpha=32 and fit_cfg {"max_tokens": M,
    "seed": s, "lr": 1e-4} in three fits, (M, s) = (2500000, 0), (1500000, 0), (1500000, 1).

    The default coherence step on the factors of the working state's rank-1 terms (`write_lowrank`, `write_lowrank_init`), every other
    entry held: each tensor with terms is S + c U Vᵀ, the entries an earlier write or fit set stay at their values, and the gradient
    reaches U and V through the other entries. Without `alpha`, c = 1 at fit's default rate 1e-5 unless fit_cfg gives "lr". With
    `alpha`, LoRA's form as `factor_fit` trains it (PEFT): c = α/r per tensor, r its number of terms, by the same loop
    (`_train_factors`); the stored terms stay the change itself, (α/r) U, so fits one after the other continue in that form. Stored numbers
    stay Σ (m + n)·r. With a sparse support too, run `fit` and `fit_terms` one after the other. The working state takes the result; a
    reason row of a term then reads "written by the editor, then fitted". Returns the record; the data ids go to fit_log.jsonl."""
    global _work, _loaded, _terms
    if not _terms:
        raise ValueError("the working state holds no rank-1 terms: write_lowrank first")
    s, w = state("S"), _start_state()
    low = _terms_patch(_terms)
    base = core.models.apply(s, low)
    edits = {t: w[t].float() != base[t].float() for t in _terms}
    scales = {op["tensor"]: alpha / low.arrays[op["U"]].shape[1] for op in low.ops} if alpha else None      # as factor_fit's
    out, record, reached = _train_factors(_use(None), low, w, edits, fit_cfg, scales)
    _loaded = None                        # the model's term tensors hold the last step's factors; the next read loads the working state
    missed = core.fit.no_gradient(reached, sorted(_terms))
    if missed:
        raise RuntimeError(f"no gradient reached {missed}, so their terms did not train")
    fitted = core.models.Patch(low.ops, out)
    new, work = core.models.apply(s, fitted), dict(w)
    for t in _terms:
        work[t] = new[t]
        work[t][edits[t]] = w[t][edits[t]]
    _work, _terms = work, _terms_of(fitted)
    return record


def gains(layers=None, method: str = "repair", target: str = "F", fit_cfg=None):
    """RMSNorm gains of the body. "repair": g_i ← g_i · σ_target,i / σ_work,i on ordinary text, as a sparse patch of
    those gains, composed by you with the rest of a patch. "fit": the default coherence step on the gains alone."""
    all_layers = _layers()
    chosen = all_layers if layers is None else [all_layers[i] for i in layers]
    names = [f"{x}.{g}" for x in chosen for g in GAIN_MODULES]
    if method == "fit":
        current = _start_state()
        return fit({f"{n}.weight": torch.arange(current[f"{n}.weight"].numel()) for n in names}, fit_cfg)
    if method != "repair":
        raise ValueError(f"unknown method {method!r}")
    texts = _ordinary()
    work, want = capture(texts, names), capture(texts, names, name=target)
    current = _start_state()
    entries = {}
    for n in names:
        sigma_work, sigma_want = torch.cat(work[n]).std(dim=0), torch.cat(want[n]).std(dim=0)
        if bool((sigma_work == 0).any()):
            raise ValueError(f"{n}: a coordinate has zero spread on the working state")
        g = current[f"{n}.weight"].float()
        entries[f"{n}.weight"] = (np.arange(g.numel()), (g * sigma_want / sigma_work).numpy())
    return sparse_patch(entries, "closed-form")


def solve(tensor: str, columns, keys: torch.Tensor, targets: torch.Tensor, ridge: float = 1e-3):
    """Re-solve `columns` of a linear map W [out, in] so that W k ≈ y, by ridge on the support, and return a sparse
    patch of those columns. keys [n, in] are captured inputs, targets [n, out] the wanted outputs, as raw floats."""
    w = _start_state()[tensor].float()
    columns = torch.as_tensor(columns, dtype=torch.long)
    keys, targets = keys.float().cpu(), targets.float().cpu()
    if w.ndim != 2 or keys.shape[1] != w.shape[1] or targets.shape[1] != w.shape[0] or len(keys) != len(targets):
        raise ValueError(f"W {tuple(w.shape)}, keys {tuple(keys.shape)}, targets {tuple(targets.shape)} do not fit")
    if ridge <= 0 or len(columns) == 0:
        raise ValueError("solve needs ridge > 0 and at least one column")
    residual = targets - keys @ w.T
    k_c = keys[:, columns]
    lhs = k_c.T @ k_c + ridge * torch.eye(len(columns))
    change = torch.linalg.solve(lhs, k_c.T @ residual)          # [columns, out]
    new = w[:, columns] + change.T
    rows = torch.arange(w.shape[0]).repeat_interleave(len(columns))
    cols = columns.repeat(w.shape[0])
    flat = rows * w.shape[1] + cols
    return sparse_patch({tensor: (flat.numpy(), new.reshape(-1).numpy())}, "closed-form")


def _atom_count(op: dict, patch) -> int:
    if op["op"] == "sparse":
        return len(patch.arrays[op["values"]])
    return patch.arrays[op["U"]].shape[1] if op["op"] == "lowrank" else 1


def _atoms(patch) -> list:
    """(op index, first, last + 1) of each sparse entry, lowrank component or repeat op. A patch of more than MAX_BLOCKS atoms
    gets runs of neighbours in place of single atoms, so a search of at most 40 reads stays cheap at any size."""
    counts = [_atom_count(op, patch) for op in patch.ops]
    width = max(1, sum(counts) // MAX_BLOCKS)
    return [(i, lo, min(lo + width, n)) for i, n in enumerate(counts) for lo in range(0, n, width)]


def _take_positions(patch, by_op: dict):
    """The sub-patch of `by_op`, op index to the positions it keeps."""
    ops, arrays, tools = [], {}, []
    labels = patch.op_tools() if patch.tools else []
    for i, op in enumerate(patch.ops):
        if i not in by_op:
            continue
        ops.append(op)
        tools += labels[i:i + 1]
        if op["op"] == "sparse":
            arrays[op["idx"]] = patch.arrays[op["idx"]][by_op[i]]
            arrays[op["values"]] = patch.arrays[op["values"]][by_op[i]]
        elif op["op"] == "lowrank":
            arrays[op["U"]] = patch.arrays[op["U"]][:, by_op[i]]
            arrays[op["V"]] = patch.arrays[op["V"]][:, by_op[i]]
    return core.models.Patch(ops=ops, arrays=arrays, tools=tools)


def _take(patch, atoms: list):
    """The sub-patch that holds `atoms`."""
    by_op: dict = {}
    for i, lo, hi in atoms:
        by_op.setdefault(i, []).append(np.arange(lo, hi))
    return _take_positions(patch, {i: np.concatenate(v) for i, v in by_op.items()})


def _ddmin(atoms: list, ok, max_tests: int) -> tuple:
    """Delta debugging: drop chunks while `ok` holds on what remains."""
    n, tests = 2, 0
    while len(atoms) >= 2 and tests < max_tests:
        chunks = [atoms[i * len(atoms) // n: (i + 1) * len(atoms) // n] for i in range(n)]
        for chunk in chunks:
            drop = set(chunk)
            rest = [a for a in atoms if a not in drop]
            tests += 1
            if rest and ok(rest):
                atoms, n = rest, max(n - 1, 2)
                break
            if tests >= max_tests:
                break
        else:
            if n >= len(atoms):
                break
            n = min(2 * n, len(atoms))
    return atoms, tests


def _gated_state(patch, w: dict, s: dict) -> dict:
    """The tensors `patch` touches, as S with each gated op applied in op order at its gates g = sigmoid(w[i]), in float32 with autograd
    through w: a lowrank op adds (U g) Vᵀ; a sparse op moves each entry from the value the tensor holds just before it (S plus any earlier
    op's change, a term's among them) toward the op's value, by g. A repeat op has no gate and is left out."""
    theta: dict = {}
    for i, op in enumerate(patch.ops):
        if i not in w:
            continue
        g = torch.sigmoid(w[i])
        t = theta[op["tensor"]] if op["tensor"] in theta else s[op["tensor"]].float().clone()
        if op["op"] == "sparse":
            idx, values = torch.as_tensor(patch.arrays[op["idx"]].astype(np.int64)), torch.as_tensor(patch.arrays[op["values"]])
            flat = t.reshape(-1)
            base = flat[idx]
            t = flat.index_put((idx,), base + g * (values - base)).reshape(t.shape)
        else:
            t = t + (torch.as_tensor(patch.arrays[op["U"]]) * g) @ torch.as_tensor(patch.arrays[op["V"]]).T
        theta[op["tensor"]] = t
    return theta


def _gates(patch, items: list, steps: int, penalty: float, lr: float, keep: float) -> tuple:
    """One gate per atom, g = sigmoid(w), by gradient on S + g ⊙ δ with an L1 price on g (Diff Pruning, 2012.07463).
    Gates on sparse entries and lowrank components (`_gated_state`); the gradient reaches w through that state by autograd, so a sparse
    entry written over a term moves from S plus the term, and the term's gate sees those entries only through it. A repeat op has no gate
    and stays. An op on a tensor the loss never reaches (SPEC C63) gets no gradient and no price: its gates stay open, so it is kept
    whole and the log names it."""
    global _loaded
    s = state("S")
    w = {i: torch.full((len(patch.arrays[op["values"]]) if op["op"] == "sparse" else patch.arrays[op["U"]].shape[1],), 2.0, requires_grad=True)
         for i, op in enumerate(patch.ops) if op["op"] in ("sparse", "lowrank")}
    if not w:
        raise ValueError("no gated ops in this patch")
    opt = torch.optim.Adam(list(w.values()), lr=lr)
    m, losses, reached = _use(patch), [], set()      # S everywhere the gates do not reach
    for step in range(steps):
        theta = _gated_state(patch, w, s)
        m.load_state_dict({k: v.detach() for k, v in theta.items()}, strict=False)
        row = _answer_row(items[step % len(items)])
        grads = core.fit.grad_pass(m, {"rows": [row["ids"]]}, _answer_loss([row]), sorted(theta))
        reached |= set(grads)
        opt.zero_grad()
        hit = [k for k in theta if k in grads]
        if hit:
            torch.autograd.backward([theta[k] for k in hit], [grads[k].detach().cpu().float() for k in hit])
        for i, op in enumerate(patch.ops):
            if i not in w:
                continue
            if op["tensor"] not in grads:
                w[i].grad = None
                continue
            g = torch.sigmoid(w[i].detach())
            w[i].grad = (w[i].grad if w[i].grad is not None else torch.zeros_like(g)) + penalty * g * (1 - g)
        opt.step()
        losses.append(float(sum(torch.sigmoid(v.detach()).sum() for v in w.values())))
    _loaded = None
    kept = {i: (torch.sigmoid(w[i].detach()) > keep).nonzero().squeeze(1).numpy() if i in w else np.arange(_atom_count(op, patch))
            for i, op in enumerate(patch.ops)}
    return {i: v for i, v in kept.items() if len(v)}, losses, core.fit.no_gradient(reached, sorted({op["tensor"] for i, op in enumerate(patch.ops) if i in w}))


def prune(patch, method: str = "ddmin", items=None, tol: float = 0.0, max_tests: int = 40, steps: int = 50,
          penalty: float = 1e-3, lr: float = 0.05, keep: float = 0.5) -> tuple:
    """Shrink a patch. "ddmin" drops chunks while `decode` on `items` stays within `tol` points of the full patch,
    with at most `max_tests` reads. "gates" fits one gate per atom by gradient. Default items: 400 dev items
    across tasks. Returns (smaller patch, log)."""
    items = items if items is not None else _stratified(400)
    atoms = _atoms(patch)
    if not atoms:
        raise ValueError("empty patch")
    if method == "gates":
        kept, losses, unreached = _gates(patch, items, steps, penalty, lr, keep)
        n_atoms = sum(_atom_count(op, patch) for op in patch.ops)
        return _take_positions(patch, kept), {"method": method, "atoms": n_atoms, "kept": sum(len(v) for v in kept.values()),
                                              "open_gates": losses, "no_gradient_tensors": unreached}
    if method != "ddmin":
        raise ValueError(f"unknown method {method!r}")
    base = score_dev(patch, items)["totals"]["C"]
    kept, tests = _ddmin(atoms, lambda a: score_dev(_take(patch, a), items)["totals"]["C"] >= base - tol, max_tests)
    return _take(patch, kept), {"method": method, "atoms": len(atoms), "kept": len(kept), "base": base, "reads": tests}


def ablate(patch, groups=None, items=None) -> dict:
    """The score with each group of ops taken out. groups: {name: [op indices]}, default one group per op."""
    groups = groups if groups is not None else {str(i): [i] for i in range(len(patch.ops))}
    bad = [i for g in groups.values() for i in g if not 0 <= i < len(patch.ops)]
    if bad:
        raise ValueError(f"no such ops: {bad}")
    all_atoms = _atoms(patch)
    cases = {"full": patch}
    cases.update({name: _take(patch, [a for a in all_atoms if a[0] not in set(g)]) for name, g in groups.items()})
    return score_many(cases, items)


# --- per item and per neuron (MISSION.md working rule 7) ------------------------------------------------------------

def _pick(name):
    """The working model for None, else S, F or O on the GPU."""
    return work_model() if name is None else model(name)


_PARSE: dict = {"trail": None, "last": None, "serial": 0}    # the parse behind the body rows of the forward that runs now (`_row_positions`)


def _serial() -> int:
    _PARSE["serial"] += 1
    return _PARSE["serial"]


def _forward(m, x: torch.Tensor, mask: torch.Tensor, n_prompt: int | None = None) -> torch.Tensor:
    """One plain forward under `mask`. `n_prompt` is the prompt's length when `x` runs past it (gold[:j] teacher-forced, C51), so a
    graft span reads prompt coordinates (`_row_positions`); default all of `x`."""
    _PARSE["last"] = (x[0].tolist(), mask[0].tolist(), _serial(), x.shape[1] if n_prompt is None else n_prompt)
    with torch.no_grad():
        return m(x, boundary_mask=mask, use_cache=False).logits[0].float()


class _Trail:
    """The parse `generate` has built so far on one item, read from its step log while it runs: the prompt up to C-2 with the
    predictor's mask, the last prompt byte with the class the forced step prefers of its two (a tie keeps no boundary), then each
    generated byte with the boundary bit of its argmax class, as in `decode_tf` and `head_parse`. A body call during step k sees
    the bytes and bits of steps 0 to k-1; `now()` returns them as (ids, mask) lists."""

    def __init__(self, m, item: dict):
        self.ids = core.score.prompt_ids(tokenizer(), item["context"])
        C = len(self.ids)
        if C < 2:
            raise ValueError("the forced step reads row C-2, so the prompt needs at least one byte after BOS")
        self.pre = core.score.predictor_mask(m, torch.tensor([self.ids], device=m.device))[0, :C - 1].tolist()
        self.log = core.score.StepLog()
        self.serial = _serial()

    def now(self) -> tuple:
        C, B = len(self.ids), core.score.BOUNDARY
        x, z = list(self.ids[:C - 1]), list(self.pre)
        for j, s in enumerate(self.log.steps):
            if j == 0:
                x.append(self.ids[C - 1])
                z.append(bool(s[self.ids[C - 1] + B] > s[self.ids[C - 1]]))
            else:
                k = int(s.argmax())
                x.append(k - B if k >= B else k)
                z.append(k >= B)
        return x, z


def _row_positions(rows: int) -> tuple:
    """(the byte position of each of the `rows` body rows of the call that runs now, the prompt ids, a key that changes when the parse
    does). A row's position is the last byte of its patch, or its byte on a model whose body runs on bytes. The rows of a call are the
    last `rows` of the parse so far: while `generate` runs that is the trail's (a prefill holds every patch so far, a cached step the
    newest; the dry run's fakes recompute every byte), otherwise the parse of the last `_forward`, whose prompt is its first
    `n_prompt` ids. More rows than the parse holds raises."""
    trail = _PARSE["trail"]
    if trail is not None:
        (x, z), prompt, key = trail.now(), trail.ids, ("trail", trail.serial, len(trail.log.steps))
    elif _PARSE["last"] is not None:
        x, z, serial, n_prompt = _PARSE["last"]
        prompt, key = x[:n_prompt], ("last", serial)
    else:
        raise ValueError("no parse is known for this forward: run it through `_forward` or under a trail")
    ends = [t for t, b in enumerate(z) if b]
    if rows > len(z):
        raise ValueError(f"{rows} body rows against a parse of {len(z)} bytes and {len(ends)} patches")
    return (ends[-rows:] if rows <= len(ends) else list(range(len(z)))[-rows:]), prompt, key


RULE_S = "S's first wrong byte"                               # C51: S got the item wrong
RULE_GOLD = "first gold byte that is not a space; S right"   # C51: S got it right, so C49's byte
RULE_GIVEN = "offset given"                                  # the caller named the row with `offset=`
_S_FIRST: dict = {}       # (item id, context bytes, gold bytes, S's state root) to (S's `decode` first_error, the class S wrote there), (None, None) when S is right (C51, B4)
_S_GIVEN: dict = {}       # (item id, context bytes, gold bytes) to (first_error, wrong class) a parent process read under its S (`given_s_wrong`)
NO_WRONG_RIGHT = "S got the item right, so there is no wrong byte"
NO_WRONG_OFFSET = "the offset is not S's first wrong byte, so S wrote no byte against gold[:j] there"
NO_WRONG_UNKNOWN = "S's first wrong byte on this item is not known in this process, and an offset given decodes nothing"
FORCED_ROUNDS = 3         # opening O10: S's first, second and third wrong bytes forced


def _gold(item: dict) -> bytes:
    gold = (item.get("gold") or "").encode("utf-8")
    if not gold:
        raise ValueError(f"{item['id']}: no gold answer")
    return gold


def _c49(item: dict) -> int:
    """The first gold byte that is not a space (C49): offset 1 when the gold begins with a space, which `olmes_answer` puts before every
    answer but Yes and No, else 0. C51 reads it when S gets the item right."""
    gold = _gold(item)
    off = 1 if gold[:1] == b" " else 0
    if len(gold) <= off or gold[off:off + 1] == b" ":
        raise ValueError(f"{item['id']}: the gold {gold!r} has no byte that is not a space after one leading space")
    return off


def _s_key(item_id, context: bytes, gold: bytes) -> tuple:
    """The key of S's first_error: the item and S's state root, so a run whose S is another state (an override, R1) never reuses it.
    S's cached state is checked against its root first (`_check_s`); a state changed in place raises there."""
    state("S")
    _check_s(full=False)
    return (str(item_id), bytes(context), bytes(gold), _S_CHECK["root"])


def _wrong_of(row: dict) -> tuple:
    """(first_error, the class id S wrote there) from one S `decode` row: its byte, or the stop class when the run stopped at that byte
    (BOS for "eos", k for "special:k"); (None, None) when S is right. A `first_error` read back from parquet is NaN where it was None."""
    fe = row["first_error"]
    if fe is None or (isinstance(fe, float) and math.isnan(fe)):
        return None, None
    fe, gen = int(fe), bytes(row["generated"])
    if fe < len(gen):
        return fe, gen[fe] + core.score.OFFSET
    return fe, core.score.BOS if row["stop"] == "eos" else int(str(row["stop"]).split(":")[1])


def known_s_rows(rows: list) -> int:
    """Records the first_error of S `decode` rows a caller has already read (the round job's R1.S rows on `dev`, S's rows on the 1,200
    published items), so `_s_first_error` does not decode those items again. Each row must come from S's `decode` (`decode` or
    `decode_both`) on the S this process loaded; a row's `first_error` read back from parquet is NaN where it was None. A row already
    known with another value raises. Returns the count recorded."""
    n = 0
    for r in rows:
        got = _wrong_of(r)
        key = _s_key(r["id"], r["prompt"], r["gold"])
        if key in _S_FIRST and _S_FIRST[key] != got:
            raise ValueError(f"{r['id']}: S's first_error and byte {_S_FIRST[key]} were recorded, and this row says {got}")
        _S_FIRST[key] = got
        n += 1
    return n


def given_s_wrong(item: dict, first_error, wrong) -> None:
    """Records S's first error and wrong class on one item as a parent process read them under its own S, so this process never loads S
    for them (the A18 child; review of 2026-11-09, C2). They stand in place of `_s_wrong`'s own read for that item."""
    _S_GIVEN[(str(item["id"]), item["context"].encode("utf-8"), _gold(item))] = (first_error, wrong)


def _s_wrong_known(item: dict):
    """`_s_wrong`'s pair when this process already holds it (`given_s_wrong`, or a row `known_s_rows` recorded or `_s_wrong` decoded),
    else None; nothing is decoded."""
    given = _S_GIVEN.get((str(item["id"]), item["context"].encode("utf-8"), _gold(item)))
    if given is not None:
        return given
    return _S_FIRST.get(_s_key(item["id"], item["context"].encode("utf-8"), _gold(item)))


def _s_wrong(item: dict) -> tuple:
    """(S's first wrong answer byte under `decode` on the item, its `first_error`; the class S wrote there), (None, None) when S gets the
    item right: the one source of C51's deciding offset and of the margin's wrong byte (B4). Read from a row `known_s_rows` recorded,
    or decoded here under S's model once and kept, keyed by the item's id and text and S's state root. S's model must hold no hook when
    it decodes here, since a hook would change what S writes."""
    given = _S_GIVEN.get((str(item["id"]), item["context"].encode("utf-8"), _gold(item)))
    if given is not None:
        return given
    key = _s_key(item["id"], item["context"].encode("utf-8"), _gold(item))
    if key not in _S_FIRST:
        m = model("S")
        if any(mod._forward_hooks or mod._forward_pre_hooks for mod in m.modules()):
            raise ValueError(f"{item['id']}: S's model holds a hook, so its decode is not S's first error; read the item before setting the hook")
        if _param_fp(m) != _S_CHECK["gpu"]:
            raise RuntimeError(f"{item['id']}: S's model on the GPU was written since it loaded, so its decode is not S's; restart the kernel")
        _S_FIRST[key] = _wrong_of(core.score.decode(m, tokenizer(), item))
    return _S_FIRST[key]


def _s_first_error(item: dict):
    """S's first wrong answer byte under `decode` on the item (`_s_wrong`), None when S gets it right."""
    return _s_wrong(item)[0]


def _deciding(item: dict, offset: int | None = None) -> dict:
    """The deciding answer position of one item (SPEC §3.8, C51): {"deciding_offset": j, "deciding_gold_byte", "deciding_rule", "class":
    the class id of gold byte j}. With `offset` None, j is S's first wrong byte under `decode` (`_s_first_error`), or, when S gets the
    item right, the first gold byte that is not a space (C49's byte). It is a property of the item fixed by S, the same for every model
    and state read on it, so rows stay paired across states. With `offset`, j is that answer position, any j in [0, L); outside raises."""
    gold = _gold(item)
    known = True
    if offset is None:
        fe, wrong = _s_wrong(item)
        j, rule = (_c49(item), RULE_GOLD) if fe is None else (int(fe), RULE_S)
    else:
        if not 0 <= int(offset) < len(gold):
            raise ValueError(f"{item['id']}: offset {offset} outside the answer's {len(gold)} bytes")
        j, rule = int(offset), RULE_GIVEN
        held = _s_wrong_known(item)         # an offset given never decodes S (review of 2026-11-09, N5)
        known = held is not None
        fe, wrong = held if known else (None, None)
    at_wrong = fe is not None and j == fe
    return {"deciding_offset": j, "deciding_gold_byte": bytes([gold[j]]).decode("utf-8", "replace"), "deciding_rule": rule,
            "class": gold[j] + core.score.OFFSET, "wrong_class": wrong if at_wrong else None,
            "wrong_note": None if at_wrong else (NO_WRONG_UNKNOWN if not known else NO_WRONG_RIGHT if fe is None else NO_WRONG_OFFSET)}


def _deciding_fields(d: dict) -> dict:
    """The fields every per-item record carries (C51, B4): `deciding_offset`, `deciding_gold_byte`, `deciding_rule`, and `wrong_byte`,
    the byte S wrote at j* (None, with `wrong_note` saying why, when there is none)."""
    w = d["wrong_class"]
    wrong = None if w is None else (bytes([w - core.score.OFFSET]).decode("utf-8", "replace") if w >= core.score.OFFSET else f"stop:{w}")
    return {**{k: d[k] for k in ("deciding_offset", "deciding_gold_byte", "deciding_rule")}, "wrong_byte": wrong, "wrong_note": d["wrong_note"]}


def _margins(row: torch.Tensor, d: dict) -> dict:
    """The margins at one row of 520 class logits (adoption B4), in float64. `margin`: the larger of the gold byte's two class logits
    minus the larger of the two class logits of the byte S wrote at j* (`wrong_byte`); `generate` takes the argmax over the 520 unfolded
    classes (`modeling_bolmo.py:1406`), so when those two bytes lead, the sign of `margin` is the outcome. `margin_folded`: the same
    with each pair's logsumexp, the folded logits `gold_rank` and `gold_prob` read, which can disagree with the outcome in sign.
    `top_two_margin`: the row's top class minus the best class of any other byte, the model's own decision margin. With no wrong byte
    (S right, or another offset) `margin` and `margin_folded` are None and `margin_note` says why."""
    r, B = row.double(), core.score.BOUNDARY
    k = int(r.argmax())
    top_byte = k - B if k >= B else k
    rest = r.clone()
    rest[[top_byte, top_byte + B]] = -math.inf
    out = {"top_two_margin": float(r[k] - rest.max())}
    g, w = d["class"], d["wrong_class"]
    if w is None:
        return {**out, "margin": None, "margin_folded": None, "margin_note": d["wrong_note"]}
    return {**out, "margin": float(torch.maximum(r[g], r[g + B]) - torch.maximum(r[w], r[w + B])),
            "margin_folded": float(torch.logsumexp(r[[g, g + B]], 0) - torch.logsumexp(r[[w, w + B]], 0)), "margin_note": None}


def _decide(m, item: dict, j: int | None = None) -> tuple:
    """(ids [1, C + j], mask, logits [C + j, 520]) of the forward whose last row is the deciding row: the row that predicts gold byte j
    (C51; j from `_deciding` when None). The input is the prompt (C ids with BOS) plus gold[:j], teacher-forced. The parse is the one
    `generate` builds for model `m` when it writes gold[:j]: the predictor's boundaries up to C-2, then at each position t from C-1 to
    C+j-1 the class that row t-1 prefers of byte x[t]'s two classes (a tie keeps no boundary). For j = 1 on a spaced gold this is C49.

    Read from `modeling_bolmo.py` (Bolmo-1B 452690a8): `generate` runs the predictor on the prompt (:1284) and drops its bit at C-1
    (:1294), which has no byte ahead to look at (lookahead 1, :385-389, last position padded, :400, :753). Its first step is forced: every
    logit but the last prompt byte's two classes is set to -100,000 (:1393) and the argmax picks (:1406), so z_{C-1} is the boundary
    form exactly when its logit is strictly larger. After that the predictor never runs again: each step's argmax class carries the
    byte and its boundary bit (:1408-1438, batch 1), and the next step's forward reads that bit (`boundary_state`, :1442-1446, passed at
    :1362-1372). When the argmax writes gold
    byte i its class is one of that byte's two, the larger, which is the bit set here at C+i; so for S on an item it got wrong at j, the
    positions C-1 to C+j-1 of this parse are S's own `decode` boundaries there (S wrote gold[:j]), which the deciding-row check compares.
    For a model that would write another byte before j, it is the parse a forced decode of gold[:j] builds, as the first step is forced.

    Built in plain forwards on the whole input, to a fixed point: z_t comes from row t-1, and row t-1 reads only x[:t] and z[:t], since
    the encoder pools the state at each boundary byte (:680-692), the body runs causally over patches, and byte p reads patch
    cumsum(z)_p − 1 (:856-861), the last patch that ends at or before p. So each pass fixes at least one more position from C-1 on, the
    fixed point is the parse `generate` builds bit by bit, and it is reached in at most j + 1 passes and seen in one more; a mask that
    has not settled by then raises. The logits are those of the last forward, on the whole input under the settled mask, and hooks the
    caller set hold that forward's values. `n_prompt` = C goes to `_forward`, so a graft span reads prompt coordinates. The alternative,
    j cached steps of `generate` under a logits processor that keeps gold byte i's two classes, gives the same mask on a fake whose
    forward and `generate` agree; the core dry run compares the two."""
    if j is None:
        j = _deciding(item)["deciding_offset"]
    gold = _gold(item)
    if not 0 <= j < len(gold):
        raise ValueError(f"{item['id']}: offset {j} outside the answer's {len(gold)} bytes")
    prompt = _ids(item)
    C = prompt.shape[1]
    if C < 2:
        raise ValueError("the forced step reads row C-2, so the prompt needs at least one byte after BOS")
    head = torch.tensor([[b + core.score.OFFSET for b in gold[:j]]], dtype=prompt.dtype, device=prompt.device)
    x = torch.cat([prompt, head], dim=1)
    B, at = core.score.BOUNDARY, torch.arange(C - 1, C + j, device=x.device)
    mask = torch.zeros(x.shape, dtype=torch.bool, device=x.device)
    mask[:, :C] = core.score.predictor_mask(m, prompt)
    mask[0, C - 1] = True            # the start: a boundary at C-1 and none after it; every pass rewrites C-1 to C+j-1
    for n in range(1, j + 3):
        logits = _forward(m, x, mask, C)
        rows, byte = logits[at - 1], x[0, at]
        new = mask.clone()
        new[0, at] = rows.gather(1, (byte + B).unsqueeze(1)).squeeze(1) > rows.gather(1, byte.unsqueeze(1)).squeeze(1)
        if torch.equal(new, mask):
            _PARSE["passes"] = n        # the forwards this parse took (review of 2026-11-09, N4)
            return x, mask, logits
        mask = new
    raise ValueError(f"{item['id']}: the parse over the prompt and gold[:{j}] did not settle in {j + 2} forwards, so a row reads a bit after it")


def _row_class(row: dict, j: int) -> int:
    """The class id a `decode` row generated at answer position j: its byte, or the stop class when the run stopped at j."""
    gen = bytes(row["generated"])
    if len(gen) > j:
        return gen[j] + core.score.OFFSET
    if len(gen) != j or row["stop"] == "L":
        raise ValueError(f"{row['id']}: {len(gen)} bytes generated, stop {row['stop']}, no id at position {j}")
    return core.score.BOS if row["stop"] == "eos" else int(str(row["stop"]).split(":")[1])


def _against_decide(m, item: dict, row: dict, at: int) -> dict:
    """One `decode` row of model `m` on `item` that wrote gold[:at] itself, against `_decide(m, item, at)` (SPEC C53; review of 2026-11-09,
    U1, U2): the gold byte's probability at `at` from each and |Δ log p|; the class the row generated at `at` against `_decide`'s pick
    (the argmax over 520 classes, folded) with the top-two logit margin there; each boundary bit from C-1 to C+at-1, the row's against
    `_decide`'s, with the two-class margin of the row before (the logit gap that decided it); the forwards `_decide` took. The rule that
    reads these records is the job's (`bytegraft_round1.rounding_outcome`)."""
    gold = _gold(item)
    if bytes(row["generated"])[:at] != gold[:at] or len(row["gold_prob"]) <= at:
        raise ValueError(f"{item['id']}: the row did not write gold[:{at}] itself, so it holds no step for that input")
    x, mask, logits = _decide(m, item, at)
    Cx, P, B = x.shape[1], x.shape[1] - at, core.score.BOUNDARY
    g = gold[at] + core.score.OFFSET
    p_decide, p_row = float(_fold(logits[Cx - 1])[g].exp()), float(row["gold_prob"][at])
    stored = {int(b) for b in row["boundaries"]}
    bits = []
    for t in range(P - 1, Cx):
        b = int(x[0, t])
        bits.append({"t": t, "decide": bool(mask[0, t]), "row": t in stored, "margin": float(abs(logits[t - 1, b + B] - logits[t - 1, b]))})
    pick, cls = _first_byte(logits[Cx - 1])["id"], _row_class(row, at)
    r = logits[Cx - 1].double()
    k = int(r.argmax())
    top_byte = k - B if k >= B else k
    rest = r.clone()
    rest[[top_byte, top_byte + B]] = -math.inf
    return {"id": item["id"], "at": at, "gold_prob_decide": p_decide, "gold_prob_row": p_row, "dp": abs(p_decide - p_row),
            "dlogp": abs(math.log(max(p_decide, 1e-300)) - math.log(max(p_row, 1e-300))), "byte_decide": pick, "byte_row": cls,
            "byte_equal": pick == cls, "gold_class": g, "top_two_margin": float(r[k] - rest.max()), "bits": bits,
            "bits_equal": all(bt["decide"] == bt["row"] for bt in bits), "passes": _PARSE["passes"],
            "mask_digest": hashlib.sha256(bytes(mask[0].to(torch.uint8).tolist())).hexdigest()}


def _row(mask: torch.Tensor, C: int, rows: int) -> tuple:
    """(row, "patch" or "byte"): the deciding row, read at the last input byte C-1 (C the length of `_decide`'s input, the prompt plus
    gold[:j], so this byte is prompt byte C-1 when j = 0 and gold byte j-1 after it). Bolmo's body runs on patches, so it is the patch
    that byte reads: Bolmo's depool gathers patch cumsum(z) − 1 at each byte (`modeling_bolmo.py:856-861`), here the count of
    boundaries in the mask up to that byte, minus one. A fake whose body runs on bytes has row C-1. Any other row count raises."""
    kinds = {int(mask[0].sum()): "patch", mask.shape[1]: "byte"}
    if rows not in kinds:
        raise ValueError(f"{rows} body rows against {int(mask[0].sum())} patches and {mask.shape[1]} bytes")
    return (C - 1, "byte") if kinds[rows] == "byte" else (int(mask[0, :C].sum()) - 1, "patch")


def _neurons(neurons) -> torch.Tensor:
    cols = torch.as_tensor(sorted({int(n) for n in neurons}), dtype=torch.long)
    if not len(cols):
        raise ValueError("no neurons")
    return cols


def _first_byte(logits_row: torch.Tensor) -> dict:
    """The byte `generate` picks at one row, the argmax over all 520 classes folded, with its folded probability."""
    k = int(logits_row.argmax())
    k = k - core.score.BOUNDARY if k >= core.score.BOUNDARY else k
    text = bytes([k - core.score.OFFSET]).decode("utf-8", "replace") if k >= core.score.OFFSET else None
    return {"id": k, "byte": text, "prob": float(_fold(logits_row)[k].exp())}


def acts(model, item: dict, layer: int, offset: int | None = None) -> dict:
    """Activations at the down-projection input of one body layer on the forward whose last row is the deciding row (C51; with
    `offset`, the row that predicts gold byte `offset`): {"acts": [rows, I] on CPU, "decides": the deciding row, "rows_are": "patch" or
    "byte", "deciding_offset", "deciding_gold_byte", "deciding_rule", "wrong_byte", "wrong_note", and the margins of B4 at the deciding row
    (`_margins`)}."""
    d = _deciding(item, offset)            # before any hook: S may decode the item here
    m = _pick(model)
    held = []
    got = down_inputs(m, lambda: held.append(_decide(m, item, d["deciding_offset"])), [layer])
    x, mask, logits = held[0]
    a = got[layer]
    row, kind = _row(mask, x.shape[1], a.shape[0])
    return {"acts": a.cpu(), "decides": row, "rows_are": kind, **_deciding_fields(d), **_margins(logits[x.shape[1] - 1], d)}


def patch(item: dict, layer: int, neurons, donor: str = "F", host: str = "S", offset: int | None = None) -> dict:
    """The host's `decode` of the item with the donor's activations at `neurons` (down-projection input columns of body `layer`)
    in place of its own at every position. The donor runs under the host's boundary mask (instruments addendum, 2026-11-08): at
    each body call of the host's `generate`, the donor's plain forward runs on the bytes and the parse the host has built so far
    (`_Trail`), and the host's rows take the donor's last rows, so the two align row for row even where S's and F's boundary
    predictors give different patch counts. A host call with more rows than the donor's forward raises. Donor and host must be
    two model objects (None names the working model). Returns {"generated", "correct", "gold_prob_before", "gold_prob_after",
    "donor_mask": "host", "donor_forwards", "own_masks_differ", "deciding_offset", "deciding_gold_byte", "deciding_prob_before",
    "deciding_rule", "wrong_byte", "wrong_note", "deciding_prob_before", "deciding_prob_after", "margins_before", "margins_after",
    "deciding_prefix_kept_before", "deciding_prefix_kept_after", "first_error_after", "deciding_note"} (B4's margins and the deciding
    probabilities at the deciding offset from each run's own steps, None where that run wrote other bytes than gold[:j] before j, with
    the reason in `deciding_note`; review of 2026-11-09, C3), `own_masks_differ` whether the two predictors' own masks on the
    prompt differ; gold_prob is per answer byte, as `decode` gives it, and the deciding probabilities are its entry at the deciding
    offset (C51, or `offset`; None when the run stopped before it). That entry is read on the bytes the run itself wrote before it,
    which are gold[:j] for S at j* and may differ for the patched host."""
    out = _patched_decode(item, DOWN.format(layer), _neurons(neurons), donor, host, offset, "all")
    del out["deciding_row"]             # `head_patch`'s record of its one-row mode; always None here
    return out


def _patched_decode(item: dict, module: str, cols: torch.Tensor, donor, host, offset, rows: str) -> dict:
    """`patch` and `head_patch`: the host's `decode` with the donor's values in columns `cols` of the input to body module `module` (a
    down projection: neurons; an o projection: heads), the donor run under the host's boundary mask (`patch`'s docstring). rows="all"
    puts them at every row of every body call. rows="deciding" puts them at one row only: the patch that the deciding byte reads on the
    host's own parse of the prompt plus gold[:j] (`_decide`; its last boundary at or before the last input byte; on a fake whose body runs
    on bytes, that byte), wherever a body call of the host's `generate` holds that row (`_row_positions` under the trail). Up to that row
    the patched run is the host's own, so the row sits at the same byte; bytes after it may differ, and so may the boundary bits after it:
    the row is read by every byte up to the next boundary (`modeling_bolmo.py:856-861`), among them the row that sets the forced bit at C-1
    (`_decide`). So the record "deciding_row" says at which byte the patched row ends ("position"), in how many body calls it was patched
    ("patched_calls"), and whether the patched run's own parse still has the deciding byte read that row ("read_after"; None when the run
    did not write gold[:j] before it): where it reads False, the answer was read from another patch, one the donor did not touch."""
    pos = _deciding(item, offset)          # before any hook: S may decode the item here
    d, h = _pick(donor), _pick(host)
    if d is h:
        raise ValueError("donor and host are one model object; name the working model (None) as one side")
    tok = tokenizer()
    before_log = core.score.StepLog()
    before = core.score.run_decode(h, tok, item, item["gold"].encode("utf-8"), log=before_log)
    target = None
    if rows == "deciding":
        x0, m0, _ = _decide(h, item, pos["deciding_offset"])
        target = {"patch": int(m0[0].nonzero()[-1]), "byte": x0.shape[1] - 1}
    elif rows != "all":
        raise ValueError(f"rows is one of {ROWS}, not {rows!r}")
    trail = _Trail(h, item)
    own = core.score.predictor_mask(d, torch.tensor([trail.ids], device=d.device))[0, :len(trail.ids) - 1].tolist()
    count = {"forwards": 0, "hits": 0, "kind": None}

    def donor_rows() -> torch.Tensor:
        x, z = trail.now()
        held = []
        grab = d.get_submodule(module).register_forward_pre_hook(
            lambda _, args: held.append(args[0][0][:, cols.to(args[0].device)].detach().clone()))
        try:
            _forward(d, torch.tensor([x], device=d.device), torch.tensor([z], device=d.device))
        finally:
            grab.remove()
        count["forwards"] += 1
        return held[-1]

    def put(_, args):
        a = args[0]
        n = a.shape[-2]
        if target is not None:
            at = _row_positions(n)[0]
            kind = "patch" if n <= sum(trail.now()[1]) else "byte"
            p = target[kind]
            if p not in at:
                return None
            count["hits"] += 1
            count["kind"] = kind
        got = donor_rows()
        if got.shape[0] < n:
            raise ValueError(f"host call of {n} rows against {got.shape[0]} donor rows under the host's mask")
        a = a.clone()
        if target is None:
            a[..., cols.to(a.device)] = got[got.shape[0] - n:].to(a.dtype)
        else:
            r = at.index(p)
            a[..., r, cols.to(a.device)] = got[got.shape[0] - n + r].to(a.dtype)
        return (a,) + tuple(args[1:])

    handle = h.get_submodule(module).register_forward_pre_hook(put)
    if target is not None:
        _PARSE["trail"] = trail
    try:
        after = core.score.run_decode(h, tok, item, item["gold"].encode("utf-8"), log=trail.log)
    finally:
        if target is not None:
            _PARSE["trail"] = None
        handle.remove()
        core.score.free_cache(h)
    at, gold = pos["deciding_offset"], item["gold"].encode("utf-8")
    kept = {"before": before["generated"][:at] == gold[:at] and len(before["gold_prob"]) > at,
            "after": after["generated"][:at] == gold[:at] and len(after["gold_prob"]) > at}
    not_kept = "the run wrote other bytes than gold[:j] before j, so its row at j was read on another input"

    def margins(run: dict, steps: list, side: str):
        """B4's margins at answer position `at` from the run's own step logits (step at + 1 writes byte `at`), where the run kept gold[:at]."""
        return _margins(steps[at + 1], pos) if kept[side] else None
    deciding_row = None
    if target is not None:
        z, last = trail.now()[1], x0.shape[1] - 1
        p = target[count["kind"] or "patch"]
        read = None
        if len(z) > last and kept["after"]:
            read = (max(t for t in range(last + 1) if z[t]) if count["kind"] != "byte" else last) == p
        deciding_row = {"position": p, "patched_calls": count["hits"], "read_after": read}
    return {"generated": after["generated"], "correct": after["correct"], "gold_prob_before": before["gold_prob"], "deciding_row": deciding_row,
            "deciding_prefix_kept_before": kept["before"], "deciding_prefix_kept_after": kept["after"], "first_error_after": after["first_error"],
            "deciding_note": None if kept["before"] and kept["after"] else not_kept,
            "margins_before": margins(before, before_log.steps, "before"), "margins_after": margins(after, trail.log.steps, "after"),
            "gold_prob_after": after["gold_prob"], "donor_mask": "host", "donor_forwards": count["forwards"],
            "own_masks_differ": own != trail.pre, **_deciding_fields(pos),
            "deciding_prob_before": before["gold_prob"][at] if kept["before"] else None,
            "deciding_prob_after": after["gold_prob"][at] if kept["after"] else None}


TARGETS = ("gold", "margin")      # SPEC C59: what `attribution` and `ablate_effect` read, the folded gold logit or B4's margin
ROWS = ("deciding", "all")         # SPEC C60: the deciding body row alone, or every body row up to and including it
ABLATE_ROWS = ROWS + ("all_but_first", "first")   # adoption B10: `ablate_effect` also zeroes rows 1 to the deciding row, or row 0 (BOS) alone
BY_ROW_TOP = 200                   # `attribution(rows="all")`: the (row, neuron, value) triples kept, largest by size


def _row_text(x: torch.Tensor, mask: torch.Tensor, kind: str, deciding_byte: str) -> tuple:
    """(row_text, row_read_at) per body row under the parse (SPEC C60). row_text: the bytes the row covers; a patch row pools the encoder
    state at its boundary byte (`modeling_bolmo.py:680-692`), so its text runs from the byte after the previous boundary through its own.
    row_read_at (fourth review, N1): the bytes predicted at the positions that read the row's output; depool reads row r at positions
    ends[r] to ends[r+1] - 1 (`:856`), which predict the next patch's bytes, and the last row's end with the deciding gold byte. On a fake
    whose body runs on bytes, row t is byte t and is read at byte t + 1. Ids below OFFSET (BOS) show as nothing."""
    ids = x[0].tolist()
    text = lambda a, b: bytes(i - core.score.OFFSET for i in ids[a:b] if i >= core.score.OFFSET).decode("utf-8", "replace")   # noqa: E731
    ends = list(range(len(ids))) if kind == "byte" else mask[0, :len(ids)].nonzero().squeeze(1).tolist()
    seen = [text(ends[r - 1] + 1 if r else 0, e + 1) for r, e in enumerate(ends)]
    read = [text(e + 1, ends[r + 1] + 1) for r, e in enumerate(ends[:-1])] + [text(ends[-1] + 1, len(ids)) + deciding_byte]
    return seen, read


def ablate_effect(item: dict, layer: int, neurons, model: str = "S", offset: int | None = None, target: str = "gold", rows: str = "deciding") -> dict:
    """The exact change in the deciding gold byte's probability (folded) when the down-projection inputs of `neurons` in body `layer`
    are zeroed at the deciding row only (C51; with `offset`, the row that predicts gold byte `offset`), with the parse held fixed: the
    forward runs on the prompt plus gold[:j] under `_decide`'s mask, and `_row` names the patch the last byte reads. Returns {"change":
    after − before, "before", "after"} in probability, and in float64 "logit_change", the change of the folded gold logit (logsumexp of
    the gold byte's two class logits), and "logprob_change", the change of the folded gold log probability, with `deciding_offset`,
    `deciding_gold_byte` and `deciding_rule`, B4's margins before the zeroing, and "margin_change" (float64, after minus before; None
    with no wrong byte). `attribution` estimates −logit_change (review of 2026-11-08, W1). `target` (SPEC C59) names which change is
    also returned as "target_change": "gold", the folded gold logit's, or "margin", B4's margin's (the gold byte's larger class logit
    minus the larger class logit of the byte S wrote there), which raises where S wrote no wrong byte at that row. `rows` (SPEC C60):
    "deciding" zeroes the neurons at the deciding row alone; "all" at every body row up to and including it, which is exactly what
    zeroing their down-projection columns does to this forward, so it sees a neuron that acts at an earlier row and is read through
    attention. Adoption B10: "all_but_first" zeroes rows 1 to the deciding row, "first" row 0 alone, the BOS patch, the same in every
    prompt; with "all" they split a neuron's every-row effect into its part at BOS and the rest."""
    if target not in TARGETS or rows not in ABLATE_ROWS:
        raise ValueError(f"target is one of {TARGETS} and rows one of {ABLATE_ROWS}, not {target!r} and {rows!r}")
    d = _deciding(item, offset)
    if target == "margin" and d["wrong_class"] is None:
        raise ValueError(f"{item['id']}: the margin target needs S's wrong byte at this row: {d['wrong_note']}")
    m = _pick(model)
    x, mask, logits = _decide(m, item, d["deciding_offset"])
    out = _ablated(m, d, x, mask, logits, layer, _neurons(neurons), rows)
    return {**out, "target": target, "rows": rows, "target_change": out["logit_change"] if target == "gold" else out["margin_change"]}


def _ablated(m, d: dict, x: torch.Tensor, mask: torch.Tensor, logits: torch.Tensor, layer: int, cols: torch.Tensor, rows: str = "deciding",
             module: str | None = None) -> dict:
    """`ablate_effect` on a parse `_decide` already gave for the deciding position `d` (`_deciding`): one forward with `cols` zeroed at
    the deciding row. Stage A's check on `attribution` (A18) calls it once per neuron of a layer on one `_decide`. `module` names the
    body module whose input columns are zeroed, body `layer`'s down projection when None (`head_ablate_effect` names an o projection)."""
    gold, C = d["class"], x.shape[1]

    def zero(_, args):
        a = args[0].clone()
        row, _ = _row(mask, C, a.shape[1])
        if not 0 <= row < a.shape[1]:
            raise IndexError(f"deciding body row {row} outside the forward's {a.shape[1]} body rows")   # a slice would zero nothing and say nothing
        at = {"deciding": slice(row, row + 1), "all": slice(0, row + 1), "all_but_first": slice(1, row + 1), "first": slice(0, 1)}[rows]
        if at.start >= at.stop:
            raise ValueError(f"rows={rows!r} names no body row: deciding row {row} of {a.shape[1]}")      # fifth review, N1
        a[0, at, cols.to(a.device)] = 0      # C60, B10: the deciding row; every row up to it; rows 1 to it; row 0 (BOS)
        return (a,) + tuple(args[1:])

    handle = m.get_submodule(module or DOWN.format(layer)).register_forward_pre_hook(zero)
    try:
        after = _forward(m, x, mask, C - d["deciding_offset"])
    finally:
        handle.remove()
    p0, p1 = float(_fold(logits[C - 1])[gold].exp()), float(_fold(after[C - 1])[gold].exp())
    m0, m1 = _margins(logits[C - 1], d), _margins(after[C - 1], d)
    return {"change": p1 - p0, "before": p0, "after": p1, "logit_change": _gold_logit(after[C - 1], gold) - _gold_logit(logits[C - 1], gold),
            "logprob_change": _gold_logprob(after[C - 1], gold) - _gold_logprob(logits[C - 1], gold), **_deciding_fields(d), **m0,
            "margin_change": None if m0["margin"] is None else m1["margin"] - m0["margin"]}


def _gold_logit(row: torch.Tensor, gold: int) -> float:
    """The folded logit of the gold class at one row: logsumexp of its two class logits, in float64."""
    return float(torch.logsumexp(row[[gold, gold + core.score.BOUNDARY]].double(), dim=0))


def _gold_logprob(row: torch.Tensor, gold: int) -> float:
    """The folded log probability of the gold class at one row, in float64."""
    logp = torch.log_softmax(row.double(), dim=-1)
    return float(torch.logsumexp(logp[[gold, gold + core.score.BOUNDARY]], dim=0))


def attribution(model, item: dict, layer: int, offset: int | None = None, target: str = "gold", rows: str = "deciding") -> dict:
    """Attribution patching (Syed et al. 2023) per neuron of body `layer`: its activation at the deciding row (C51; with `offset`, the
    row that predicts gold byte `offset`; the input is the prompt plus gold[:j] under `_decide`'s mask) times the gradient
    of the deciding gold byte's logit (folded: the log-sum-exp of the byte's two classes) with respect to its down-projection input. It is
    the first-order estimate of what zeroing each neuron there does to that logit, through every later layer, the decoder and the
    head; it estimates −logit_change of `ablate_effect`. It is not the field's "direct effect", which is the neuron's path to the
    logits with the later layers left out. One backward pass on the one item, in float32 with autocast off: a first-order read of
    this kind ranked 284 ablations at Spearman 0.960 in fp32 and 0.100 in bf16 (adoptions A18). The ids are padded to a multiple
    of 64 and the model runs in train(), as `grad_pass` does, so the decoder's last positions keep their gradient.

    It raises unless the run's config names the recorded check of SPEC §3.8 (`cfg["attribution_check"]`, round 1 stage A's
    `attribution.json`) that offered it, at a Spearman against exact ablation of at least 0.7 (review of 2026-11-08, C2). The one
    process that reads that check, stage A's A18 child, runs with `cfg["attribution_check_read"]` set by the job; no editor config
    holds it. There is no second, unchecked path in this module (stage A review N3). Returns {"effect": [I] on CPU, "top": the 20 largest by
    size as (neuron, value), "dtype": the dtype it ran in, "target", "deciding_offset", "deciding_gold_byte", "deciding_rule"}.

    `target="margin"` (SPEC C59) takes the gradient of B4's margin in place of the gold logit: the gold byte's larger class logit minus the
    larger class logit of the byte S wrote at that row, the quantity a patch has to turn at the edit row; it estimates −margin_change of
    `ablate_effect`, raises where S wrote no wrong byte there, and is offered under the same rule on its own recorded Spearman
    (`attribution_margin_offered`, `attribution_margin_spearman`, `offered_from_layer_margin`).

    `rows="all"` (SPEC C60) returns, from the same one backward pass, each neuron's sum over the body rows up to and including the deciding
    row of activation × gradient (the first-order estimate of `ablate_effect(..., rows="all")`), "by_row": the BY_ROW_TOP (row, neuron,
    value) triples largest by size, "row_text": the bytes each body row covers under the item's parse, and "row_read_at": the bytes
    predicted where each row's output is read (fourth review, N1). "row0" is each neuron's row-0 term, the BOS patch, the same in every
    prompt, and "row0_abs_share" row 0's share of the summed |activation × gradient| (fourth review, U1: if the all-row check reads low,
    the record says whether row 0 is the reason). Per neuron (adoption B10): "cancellation", |Σ_r A_r| / Σ_r |A_r|, near 0 where rows
    cancel and the sum hides them, and "row0_share", |A_0| / Σ_r |A_r|; NaN for a neuron whose every term is 0. It is offered per layer and target on its own check (`offered_from_layer_all`,
    `offered_from_layer_all_margin`)."""
    if target not in TARGETS or rows not in ROWS:
        raise ValueError(f"target is one of {TARGETS} and rows one of {ROWS}, not {target!r} and {rows!r}")
    rec = cfg.get("attribution_check")
    tail = "" if target == "gold" else "_margin"
    if rows == "all":
        lowest = rec.get(f"offered_from_layer_all{tail}") if rec else None
        offered = lowest is not None
    else:
        offered = bool(rec) and rec.get(f"attribution{tail}_offered") is True and (rec.get(f"attribution{tail}_spearman") or 0) >= ATTRIBUTION_AT
        lowest = (rec.get("offered_from_layer", rec.get("layer")) if target == "gold" else rec.get("offered_from_layer_margin")) if rec else None   # O14, C57
    if offered and (lowest is None or int(layer) < lowest):
        offered = False
    if not (offered or cfg.get("attribution_check_read")):
        raise ValueError(f"attribution is offered only once its check against exact ablation is recorded at Spearman {ATTRIBUTION_AT} or "
                         f"more (SPEC §3.8), and only at or above the lowest layer where every checked layer passed (C57); layer {layer}, "
                         f"this run's config holds {rec}")
    d = _deciding(item, offset)
    if target == "margin" and d["wrong_class"] is None:
        raise ValueError(f"{item['id']}: the margin target needs S's wrong byte at this row: {d['wrong_note']}")
    m = _pick(model)
    if any(p.dtype != torch.float32 for p in m.parameters()):
        raise ValueError("attribution runs in float32 and this model holds another dtype")
    x, mask, _ = _decide(m, item, d["deciding_offset"])
    C, gold = x.shape[1], d["class"]
    total = core.fit.next_multiple(C + 1)
    ids = torch.zeros((1, total), dtype=torch.long, device=x.device)
    ids[0, :C] = x[0]
    full = torch.zeros((1, total), dtype=torch.bool, device=x.device)
    full[0, :C] = mask[0]
    held = {}

    def keep(_, args):
        held["a"] = args[0].detach().requires_grad_(True)
        return (held["a"],) + tuple(args[1:])

    was, flags = m.training, {n: p.requires_grad for n, p in m.named_parameters()}
    for p in m.parameters():
        p.requires_grad_(False)
    handle = m.get_submodule(DOWN.format(layer)).register_forward_pre_hook(keep)
    try:
        m.train()
        with torch.autocast(device_type=x.device.type, enabled=False):
            logits = m(ids, boundary_mask=full, use_cache=False).logits[0]
            B, w = core.score.BOUNDARY, d["wrong_class"]
            if target == "gold":
                torch.logsumexp(logits[C - 1, [gold, gold + B]], dim=0).backward()
            else:
                (torch.maximum(logits[C - 1, gold], logits[C - 1, gold + B]) - torch.maximum(logits[C - 1, w], logits[C - 1, w + B])).backward()
    finally:
        handle.remove()
        m.train(was)
        for n, p in m.named_parameters():
            p.requires_grad_(flags[n])
    a = held["a"]
    row, kind = _row(full, C, a.shape[1])
    extra = {}
    if rows == "all":
        each = (a[0, :row + 1] * a.grad[0, :row + 1]).detach().float().cpu()       # [rows, I]
        effect = each.sum(0)
        flat = torch.topk(each.abs().reshape(-1), min(BY_ROW_TOP, each.numel())).indices.tolist()
        seen, read = _row_text(x, mask, kind, d["deciding_gold_byte"])
        total_abs = float(each.abs().sum())
        size = each.abs().sum(0)
        extra = {"by_row": [(i // each.shape[1], i % each.shape[1], float(each.reshape(-1)[i])) for i in flat],
                 "row_text": seen, "row_read_at": read, "deciding_body_row": row, "row0": each[0],
                 "row0_abs_share": float(each[0].abs().sum()) / total_abs if total_abs else None,
                 "cancellation": effect.abs() / size, "row0_share": each[0].abs() / size}
    else:
        effect = (a[0, row] * a.grad[0, row]).detach().float().cpu()
    top = torch.topk(effect.abs(), min(20, effect.numel())).indices.tolist()
    return {"effect": effect, "top": [(int(n), float(effect[n])) for n in top], "dtype": str(a.dtype), "target": target, "rows": rows,
            **extra, **_deciding_fields(d)}


def _residuals(m, item: dict, names: list, parse=None, j: int | None = None) -> tuple:
    """([the output of each named body layer at the deciding row], logits at the deciding row, (ids, mask)), on the model's own parse
    from `_decide` at answer position `j` (C51's j* when None), or on `parse` = (ids, mask) given, as another model's."""
    h: dict = {}
    handles = [m.get_submodule(name).register_forward_hook(
        lambda _, __, out, name=name: h.__setitem__(name, (out[0] if isinstance(out, tuple) else out)[0].detach().float()))
        for name in names]
    try:
        if parse is None:
            x, mask, logits = _decide(m, item, j)
        else:
            x, mask = parse
            logits = _forward(m, x, mask, len(_ids(item)[0]))
    finally:
        for handle in handles:
            handle.remove()
    row, _ = _row(mask, x.shape[1], h[names[0]].shape[0])
    return [h[name][row] for name in names], logits[x.shape[1] - 1], (x, mask)


def step(item: dict, offset: int | None = None) -> dict:
    """Where S's and F's forwards part on one item: per body layer, the cosine between S's and F's residual streams (the layer's
    output) at the deciding row (C51; with `offset`, the row that predicts gold byte `offset`). S runs on its own parse of the prompt
    plus gold[:j] and F under S's boundary mask (instruments addendum, 2026-11-08), so the rows are the same patches even where the two
    predictors differ. Returns the cosines, the first layer where the cosine falls below 0.9 (None if none does), the byte each model
    picks at the deciding row with its probability (F's under S's mask), "donor_mask": "host", "parse_differs": whether F's own parse
    of that input differs from S's (review of 2026-11-08, C7), `deciding_offset`, `deciding_gold_byte` and `deciding_rule`, and B4's
    margins of each model at the deciding row (F's under S's mask) under "margins"."""
    d = _deciding(item, offset)
    j, names = d["deciding_offset"], _layers()
    h_s, row_s, parse = _residuals(model("S"), item, names, j=j)
    h_f, row_f, _ = _residuals(model("F"), item, names, parse)
    own = _decide(model("F"), item, j)[1]
    cosine = [float(torch.nn.functional.cosine_similarity(a, b, dim=0)) for a, b in zip(h_s, h_f)]
    return {"cosine": cosine, "first_below": next((i for i, c in enumerate(cosine) if c < PART_AT), None),
            "S": _first_byte(row_s), "F": _first_byte(row_f), "donor_mask": "host", "parse_differs": not torch.equal(own.cpu(), parse[1].cpu()),
            **_deciding_fields(d), "margins": {"S": _margins(row_s, d), "F": _margins(row_f, d)}}


def _with_neurons(base: dict, donor: dict, layer: int, cols: torch.Tensor) -> dict:
    """`base` with the donor's gate row, up row and down column of `cols` in body `layer`. `base`'s tensors stay as they were."""
    out = dict(base)
    for part in ("gate_proj", "up_proj", "down_proj"):
        name = f"model.layers.{layer}.mlp.{part}.weight"
        t = base[name].clone()
        if part == "down_proj":
            t[:, cols] = donor[name][:, cols].to(t.dtype)
        else:
            t[cols] = donor[name][cols].to(t.dtype)
        out[name] = t
    return out


_S_CORRECT: dict = {}      # (item id, context, gold) to S's `decode` correct, read once per process (`copy_effect`)
_S_PARSE: dict = {}        # (item id, context, gold) to S's deciding-row parse (ids, mask, deciding fields, margin), read once (`copy_effect`, C61)


def copy_effect(layer: int, neurons, items) -> dict:
    """S with F's gate row, up row and down column of `neurons` in body `layer`, scored by `decode` on `items` (a list, or the
    name of an item set in the config, whose items without a gold are left out), against S. S's result per item is read once per
    process and kept by item id and text. The copy is written into the three tensors of S's own model in place and undone after, so a call
    uploads three tensors and no whole state; S's state and the working model are not touched. S's cached state must still hash to the
    root taken when it loaded (hashed again only after an in-place write, `_check_s`). Returns {"before", "after": correct per item,
    "gained", "lost"}, and (SPEC C61) per item the margin of C52 at the deciding row before and after the copy, read on S's own parse held
    fixed (`_decide` once per item, then one teacher-forced forward per item under the copy), None where S wrote no wrong byte there;
    "margin_change_mean" over the items that have one and "margin_rose", the count whose margin rose. A correct-or-not count on a few
    dozen items cannot rank single neurons; the margin can."""
    _check_s(full=False)
    if isinstance(items, str):
        items = [x for x in _set(items) if x["gold"] is not None]
    if not items:
        raise ValueError("no items")
    m, tok, cols = model("S"), tokenizer(), _neurons(neurons)
    if _param_fp(m) != _S_CHECK["gpu"]:             # checked before the reset below accepts it (review of 2026-11-09 on the head tools, N5)
        raise RuntimeError("S's model on the GPU was written since it loaded, so a copy into it is not a copy into S; restart the kernel")
    keys = [(x["id"], x["context"], x["gold"]) for x in items]     # `gen_items` reuses ids for other words, so the text is in the key
    for key, x in zip(keys, items):
        if key not in _S_CORRECT:
            _S_CORRECT[key] = bool(core.score.decode(m, tok, x)["correct"])
        if key not in _S_PARSE:
            d = _deciding(x)
            ids, mask, logits = _decide(m, x, d["deciding_offset"])
            _S_PARSE[key] = (ids, mask, d, _margins(logits[ids.shape[1] - 1], d)["margin"])
    before = [_S_CORRECT[k] for k in keys]
    mlp = m.get_submodule(f"model.layers.{int(layer)}.mlp")
    f = state("F")
    held = {part: getattr(mlp, part).weight.detach().clone() for part in ("gate_proj", "up_proj", "down_proj")}
    try:
        with torch.no_grad():
            for part, w in held.items():
                donor = f[f"model.layers.{int(layer)}.mlp.{part}.weight"]
                if part == "down_proj":
                    getattr(mlp, part).weight[:, cols.to(w.device)] = donor[:, cols].to(device=w.device, dtype=w.dtype)
                else:
                    getattr(mlp, part).weight[cols.to(w.device)] = donor[cols].to(device=w.device, dtype=w.dtype)
        after = [bool(core.score.decode(m, tok, x)["correct"]) for x in items]
        margin_after = []
        for k in keys:
            ids, mask, d, held_margin = _S_PARSE[k]
            row = _forward(m, ids, mask, ids.shape[1] - d["deciding_offset"])[ids.shape[1] - 1]
            margin_after.append(None if held_margin is None else _margins(row, d)["margin"])
    finally:
        with torch.no_grad():
            for part, w in held.items():
                getattr(mlp, part).weight.copy_(w)
        _S_CHECK["gpu"] = _param_fp(m)       # the values are S's again; the write moved the version counters
    margin_before = [_S_PARSE[k][3] for k in keys]
    change = [a - b for a, b in zip(margin_after, margin_before) if b is not None]
    return {"before": before, "after": after, "gained": sum(a and not b for a, b in zip(after, before)),
            "lost": sum(b and not a for a, b in zip(after, before)), "margin_before": margin_before, "margin_after": margin_after,
            "margin_change_mean": sum(change) / len(change) if change else None, "margin_rose": sum(c > 0 for c in change)}


def write_neuron(layer: int, n: int, gate_row=None, up_row=None, down_col=None, reason: str = "") -> dict:
    """Sets slices of neuron n of body `layer` in the working state. Each given slice is a tensor or "F" for F's own. Appends
    {"layer", "neuron", "slices", "sha256", "reason", "time"} to patch_reasons.jsonl in scratch, "sha256" holding the hash of each
    slice as written (`bytegraft_models.tensor_sha`, the function the scorer checks with); a commit keeps a row only when its own
    slices hash the same, so a reason stays with the values it was written for (review of 2026-11-08, C6). A change without a
    reason raises and nothing is written. `work_patch()` turns the working state into a patch to commit. Returns the row."""
    global _work, _loaded
    if not str(reason).strip():
        raise ValueError("write_neuron needs a reason: a change without one is not written")
    given = {k: v for k, v in (("gate_row", gate_row), ("up_row", up_row), ("down_col", down_col)) if v is not None}
    if not given:
        raise ValueError("no slice given")
    work = dict(_start_state())
    new = {}
    for key, value in given.items():
        name = f"model.layers.{int(layer)}.mlp.{SLICES[key]}.weight"
        t = work[name].clone()
        if isinstance(value, str):
            if value != "F":
                raise ValueError(f'{key}: a tensor or "F", not {value!r}')
            value = state("F")[name][:, n] if key == "down_col" else state("F")[name][n]
        part = t[:, n] if key == "down_col" else t[n]
        value = torch.as_tensor(value, dtype=t.dtype)
        if value.shape != part.shape:
            raise ValueError(f"{key}: shape {tuple(value.shape)}, the slice is {tuple(part.shape)}")
        part.copy_(value)
        new[name] = t
    work.update(new)
    _work, _loaded = work, None
    row = {"layer": int(layer), "neuron": int(n), "slices": {k: ("F" if isinstance(given[k], str) else "given") for k in given},
           "sha256": {k: tensor_sha(neuron_slice(work, layer, n, k)) for k in given},
           "reason": str(reason), "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    with open(Path(cfg["scratch"]) / "patch_reasons.jsonl", "a") as f:
        f.write(json.dumps(row) + "\n")
    return row


# --- per item and per attention head ------------------------------------------------------------------------------------------
# Bolmo's body attention, read from `modeling_bolmo.py` (md5 d09585a7, the same file at S's and F's pins) and config.json:
# `BolmoAttention` (:187-284) has q_proj, k_proj, v_proj [H*D, 2048] and o_proj [2048, H*D], no bias (:200-211; `attention_bias` false),
# 16 heads of D = 128 (`num_attention_heads`, `head_dim`), 16 key-value heads, so no GQA (`num_key_value_groups` 1, :195; `repeat_kv`
# returns its input, :120-121). q_norm and k_norm are RMSNorms over the flat 2048 projections before the head split (`use_qk_norm` true,
# `use_head_qk_norm` false; :221-224, :246-248): the RMS at each row is taken over all 16 heads' coordinates, so one head's q or k rows
# rescale every head's q or k at that row; their gains (:86) scale each coordinate alone, so entries h*D to (h+1)*D act on head h only
# and belong to it (HEAD_SLICES "q_gain", "k_gain"; Stage 2 trained every body tensor, `RESEARCH_bolmo.md` Q1). Then the split (:240, :250-252; head h is rows h*D to (h+1)*D), rotary on q and k after the
# norm (:258-259, :152-184; position = patch index, :1061-1068; theta 500,000, no scaling), softmax(q kᵀ D^-0.5) under the causal mask
# (:196, :1084-1088; every layer full attention, no sliding window), the heads concatenated in order (:147, :282) into o_proj (:283).
# Head h's output is therefore columns h*D to (h+1)*D of o_proj's input, and o_proj's columns h*D to (h+1)*D write it. The layer is
# "reordered_norm" (:310-314, :346): h + post_attention_layernorm(attn(h)), an RMSNorm over the whole attention output, so a head's write
# is rescaled by all heads' together, as a neuron's is by post_feedforward_layernorm. The layer calls self_attn with keyword arguments only
# (:336-345). The models load with `sdpa` (`bytegraft_models.load`), which returns no weights, so `head_pattern` recomputes them.

ATTN = "model.layers.{}.self_attn"
PATTERN_TOL = 1e-4        # `head_pattern`: |weights · v − the head's o_proj input| at the deciding row, against the largest entry of weights · |v|
HEAD_PARTS = {"q_proj": "rows", "k_proj": "rows", "v_proj": "rows", "o_proj": "cols", "q_norm": "rows", "k_norm": "rows"}   # gains: entries


def _head_shape(attn) -> tuple:
    """(D, heads) of one body attention module, read from the module as `BolmoAttention` builds it. Anything but q, k, v of one shape and
    o_proj taking that many inputs (GQA, or another layout) raises: these tools follow Bolmo's layout and no other."""
    D = int(attn.head_dim)
    q, k, v, o = (getattr(attn, p).weight.shape for p in ("q_proj", "k_proj", "v_proj", "o_proj"))
    if not (q == k == v and o[1] == q[0] and q[0] % D == 0):
        raise ValueError(f"q {tuple(q)}, k {tuple(k)}, v {tuple(v)}, o {tuple(o)} with head_dim {D}: not one key-value head per head")
    return D, q[0] // D


def _heads(attn, heads) -> tuple:
    """(the sorted heads, their columns of o_proj's input as a long tensor: h*D to (h+1)*D per head)."""
    D, n = _head_shape(attn)
    hs = sorted({int(h) for h in ([heads] if isinstance(heads, int) else heads)})
    if not hs:
        raise ValueError("no heads")
    if hs[0] < 0 or hs[-1] >= n:
        raise ValueError(f"heads {hs} outside 0 to {n - 1}")
    return hs, torch.cat([torch.arange(h * D, (h + 1) * D) for h in hs])


def head_patch(item: dict, layer: int, heads, donor: str = "F", host: str = "S", offset: int | None = None, rows: str = "all") -> dict:
    """`patch` for attention heads: the host's `decode` of the item with the donor's output of `heads` of body `layer` (each head's
    columns of the input to o_proj, the attention-weighted values) in place of its own, the donor run under the host's boundary mask,
    with `patch`'s return fields (output bytes, correct, gold probability per answer byte before and after, B4's margins at the deciding
    offset before and after, the deciding probabilities and prefix flags) and "heads", "rows", "deciding_row". rows="all" puts the donor's
    head outputs at every row of every body call, as `patch` does ("deciding_row" None); rows="deciding" at the deciding row only, the
    patch the deciding byte reads on the host's own parse, and "deciding_row" says whether the patched run's answer still read that row
    (`_patched_decode`). The host's o_proj, post_attention_layernorm (one RMS over all heads' output, so the other heads' write at that
    row is rescaled too), MLP and later layers then act on them; the donor's head output is computed on the donor's own residual stream,
    so patching every head of every layer is not the host with the donor's attention weights."""
    if rows not in ROWS:
        raise ValueError(f"rows is one of {ROWS}, not {rows!r}")
    hs, cols = _heads(_pick(host).get_submodule(ATTN.format(int(layer))), heads)
    return {**_patched_decode(item, ATTN.format(int(layer)) + ".o_proj", cols, donor, host, offset, rows), "heads": hs, "rows": rows}


def head_ablate_effect(item: dict, layer: int, heads, model: str = "S", offset: int | None = None, target: str = "gold",
                       rows: str = "deciding") -> dict:
    """`ablate_effect` for attention heads: the exact change at the deciding row (C51; with `offset`, the row that predicts gold byte
    `offset`) when the outputs of `heads` of body `layer` (their columns of o_proj's input) are zeroed, the parse held fixed (`_decide`'s
    mask), one forward. Returns `ablate_effect`'s fields ("change", "before", "after" in probability; "logit_change", "logprob_change",
    B4's margins before, "margin_change", "target_change") and "heads". rows: "deciding", "all" (every body row up to the deciding row:
    what zeroing those heads' o_proj columns does to this forward), "all_but_first", "first". target "gold" or "margin", as there.
    Zeroing a head also changes the RMS post_attention_layernorm takes over all heads' output, so the other heads' write at those rows is
    rescaled; the change read is the head's whole effect through that norm."""
    if target not in TARGETS or rows not in ABLATE_ROWS:
        raise ValueError(f"target is one of {TARGETS} and rows one of {ABLATE_ROWS}, not {target!r} and {rows!r}")
    d = _deciding(item, offset)
    if target == "margin" and d["wrong_class"] is None:
        raise ValueError(f"{item['id']}: the margin target needs S's wrong byte at this row: {d['wrong_note']}")
    m = _pick(model)
    hs, cols = _heads(m.get_submodule(ATTN.format(int(layer))), heads)
    x, mask, logits = _decide(m, item, d["deciding_offset"])
    out = _ablated(m, d, x, mask, logits, layer, cols, rows, module=ATTN.format(int(layer)) + ".o_proj")
    return {**out, "heads": hs, "target": target, "rows": rows,
            "target_change": out["logit_change"] if target == "gold" else out["margin_change"]}


def _rotate_half(t: torch.Tensor) -> torch.Tensor:
    """`modeling_bolmo.py:180-184`."""
    half = t.shape[-1] // 2
    return torch.cat((-t[..., half:], t[..., :half]), dim=-1)


def head_pattern(model, item: dict, layer: int, head: int, offset: int | None = None, top: int = 10) -> dict:
    """What one attention head reads at the deciding row (C51; with `offset`, the row that predicts gold byte `offset`), on the model's own
    parse of the prompt plus gold[:j] (`_decide`, as `acts` reads): its attention weights over body rows 0 to the deciding row, which sum
    to 1, recomputed in float32 from that forward's own input to self_attn and the rotary cos and sin it passed, by Bolmo's code: q_norm
    and k_norm over all heads' coordinates, the head split, rotary, q kᵀ times D^-0.5, causal softmax (the comment above). Returns {"weights":
    [rows] on CPU, "top": the `top` largest as {"row", "weight", "row_text", "row_read_at"}, "decides", "rows_are", "check_max_abs",
    "check_null", "check_scale", "deciding_offset", "deciding_gold_byte", "deciding_rule", "wrong_byte", "wrong_note"}. "check_max_abs" is
    |weights · v − the head's columns of o_proj's input| at the deciding row, the forward's own output of that head; above PATTERN_TOL ×
    "check_scale", the largest entry of weights · |v| (the size its rounding error scales with), it raises, since the recomputed weights
    would then not be the ones the model used. "check_null" is the same gap for uniform weights over rows 0 to the deciding row, the
    value a pattern that knows nothing gets on this item, so each readout shows how far a wrong pattern lands; on a head whose real
    pattern is near uniform it is small too."""
    d = _deciding(item, offset)            # before any hook: S may decode the item here
    m = _pick(model)
    attn = m.get_submodule(ATTN.format(int(layer)))
    hs, cols = _heads(attn, [head])
    D = cols.numel()
    if attn.q_norm is None or attn.use_head_qk_norm or attn.q_proj.weight.dtype != torch.float32:
        raise ValueError("head_pattern follows q_norm and k_norm over the flat projections (use_head_qk_norm false) in float32")
    held: dict = {}
    pre = attn.register_forward_pre_hook(lambda _, args, kwargs: held.update(
        h=kwargs["hidden_states"].detach(), pe=tuple(t.detach() for t in kwargs["position_embeddings"])), with_kwargs=True)
    grab = attn.o_proj.register_forward_pre_hook(lambda _, args: held.update(o=args[0].detach()))
    try:
        x, mask, _ = _decide(m, item, d["deciding_offset"])     # the hooks hold the settled forward's values (`_decide`)
    finally:
        pre.remove()
        grab.remove()
    h = held["h"].float()
    P = h.shape[1]
    row, kind = _row(mask, x.shape[1], P)
    with torch.no_grad():
        q, k, v = attn.q_norm(attn.q_proj(h)), attn.k_norm(attn.k_proj(h)), attn.v_proj(h)
        q, k, v = (t.view(1, P, -1, D).transpose(1, 2)[0, hs[0]] for t in (q, k, v))       # [P, D] each, head `head`
        cos, sin = (t.float()[0] for t in held["pe"])                                     # [P, D]
        q, k = q * cos + _rotate_half(q) * sin, k * cos + _rotate_half(k) * sin
        w = torch.softmax((k[:row + 1] @ q[row]) * float(attn.scaling), dim=-1, dtype=torch.float32)
        out = held["o"].float()[0, row, cols.to(h.device)]
        gap = float((w @ v[:row + 1] - out).abs().max())
        scale = float((w @ v[:row + 1].abs()).max())
        null = float((v[:row + 1].mean(0) - out).abs().max())
    if gap > PATTERN_TOL * scale:
        raise ValueError(f"{item['id']}: the recomputed weights of layer {layer} head {head} miss the forward's own head output by {gap:.3g} "
                         f"against {PATTERN_TOL} × {scale:.3g}")
    seen, read = _row_text(x, mask, kind, d["deciding_gold_byte"])
    w = w.cpu()
    best = torch.topk(w, min(int(top), w.numel())).indices.tolist()
    return {"weights": w, "top": [{"row": r, "weight": float(w[r]), "row_text": seen[r], "row_read_at": read[r]} for r in best],
            "decides": row, "rows_are": kind, "check_max_abs": gap, "check_null": null, "check_scale": scale, "layer": int(layer), "head": hs[0],
            **_deciding_fields(d)}


HEAD_UNIT = ("q, k and v rows, o columns, and q_norm and k_norm gain entries of each head (no GQA, so k and v rows are each head's own); "
             "q_norm and k_norm divide by one RMS over all 16 heads' coordinates, so a head's q or k rows also rescale every other head's q "
             "or k at each row, while its gain entries act on it alone")


def _head_parts(layer: int, cols: torch.Tensor) -> list:
    """(tensor name, "rows" or "cols", index) of each slice of the heads whose o_proj input columns are `cols` (HEAD_PARTS)."""
    return [(f"{ATTN.format(int(layer))}.{p}.weight", side, cols) for p, side in HEAD_PARTS.items()]


def head_copy_effect(layer: int, heads, items) -> dict:
    """`copy_effect` for attention heads: S with F's slices of `heads` in body `layer` (HEAD_UNIT: q, k and v rows, o columns, and the
    heads' entries of the q_norm and k_norm gains), scored by `decode` on `items` (a list, or an item set's name in the config), against
    S, with B4's margin at each item's deciding row before and after on S's own parse held fixed. The copy is written into S's own model in
    place and undone after; S's state and the working model are not touched; S's cached state must still hash to its root at load, and
    S's model on the GPU must still hold S (its fingerprint at load) before the copy. post_attention_layernorm stays S's (it scales all
    heads' output together; opening O17's attention swap took it with the projections). Returns {"before", "after", "gained", "lost",
    "margin_before", "margin_after", "margin_change_mean", "margin_rose", "heads", "unit", "entries_copied": every entry written,
    "entries_differ": those where F's value differs from S's, what a patch of the copy would count}."""
    _check_s(full=False)
    if isinstance(items, str):
        items = [x for x in _set(items) if x["gold"] is not None]
    if not items:
        raise ValueError("no items")
    m, tok = model("S"), tokenizer()
    if _param_fp(m) != _S_CHECK["gpu"]:
        raise RuntimeError("S's model on the GPU was written since it loaded, so a copy into it is not a copy into S; restart the kernel")
    attn = m.get_submodule(ATTN.format(int(layer)))
    hs, cols = _heads(attn, heads)
    keys = [(x["id"], x["context"], x["gold"]) for x in items]
    for key, x in zip(keys, items):
        if key not in _S_CORRECT:
            _S_CORRECT[key] = bool(core.score.decode(m, tok, x)["correct"])
        if key not in _S_PARSE:
            d = _deciding(x)
            ids, mask, logits = _decide(m, x, d["deciding_offset"])
            _S_PARSE[key] = (ids, mask, d, _margins(logits[ids.shape[1] - 1], d)["margin"])
    before = [_S_CORRECT[k] for k in keys]
    s, f, params = state("S"), state("F"), dict(m.named_parameters())
    parts = _head_parts(layer, cols)
    held = {name: params[name].detach().clone() for name, _, _ in parts}
    copied = differ = 0
    try:
        with torch.no_grad():
            for name, side, at in parts:
                w, donor = params[name], f[name]
                if side == "cols":
                    w[:, at.to(w.device)] = donor[:, at].to(device=w.device, dtype=w.dtype)
                    copied, differ = copied + donor[:, at].numel(), differ + int((donor[:, at].float() != s[name][:, at].float()).sum())
                else:
                    w[at.to(w.device)] = donor[at].to(device=w.device, dtype=w.dtype)
                    copied, differ = copied + donor[at].numel(), differ + int((donor[at].float() != s[name][at].float()).sum())
        after = [bool(core.score.decode(m, tok, x)["correct"]) for x in items]
        margin_after = []
        for k in keys:
            ids, mask, d, held_margin = _S_PARSE[k]
            row = _forward(m, ids, mask, ids.shape[1] - d["deciding_offset"])[ids.shape[1] - 1]
            margin_after.append(None if held_margin is None else _margins(row, d)["margin"])
    finally:
        with torch.no_grad():
            for name, w in held.items():
                params[name].copy_(w)
        _S_CHECK["gpu"] = _param_fp(m)       # the values are S's again; the write moved the version counters
    margin_before = [_S_PARSE[k][3] for k in keys]
    change = [a - b for a, b in zip(margin_after, margin_before) if b is not None]
    return {"before": before, "after": after, "gained": sum(a and not b for a, b in zip(after, before)),
            "lost": sum(b and not a for a, b in zip(after, before)), "margin_before": margin_before, "margin_after": margin_after,
            "margin_change_mean": sum(change) / len(change) if change else None, "margin_rose": sum(c > 0 for c in change),
            "heads": hs, "unit": HEAD_UNIT, "entries_copied": copied, "entries_differ": differ}


def write_head(layer: int, head: int, q_rows=None, k_rows=None, v_rows=None, o_cols=None, q_gain=None, k_gain=None, reason: str = "") -> dict:
    """`write_neuron` for one attention head of body `layer`: sets the given slices in the working state, each a tensor or "F" for F's own:
    q_rows, k_rows, v_rows [D, 2048] (rows head*D to (head+1)*D of q_proj, k_proj, v_proj), o_cols [2048, D] (those columns of o_proj),
    q_gain, k_gain [D] (those entries of the q_norm and k_norm gains). q_norm and k_norm divide by one RMS over all 16 heads'
    coordinates, so new q or k rows of this head also rescale all 16 heads' q and k, and so move the other heads' patterns; the gain
    entries act on this head alone. Appends {"layer", "head", "span": [head*D, (head+1)*D], "slices", "sha256", "reason", "time"} to
    patch_reasons.jsonl in scratch, the file `write_neuron` writes, "sha256" the hash of each slice as written (`tensor_sha`). A commit keeps
    the row in "head_reasons" while the head differs from S's and the row's slices hash the same, and the head counts as explained only
    when the kept rows name every slice of it that differs from S (`bytegraft_board.head_reason_fields`). A change without a reason raises
    and nothing is written. Size: a patch counts each changed entry as one stored number (`bytegraft_models.validate`, SPEC §3.2), so a
    whole head is 4 × 128 × 2048 + 2 × 128 = 1,048,832 numbers on Bolmo, 170.7 neurons of 6,144; `work_patch()` holds only the entries
    that differ from S. Returns the row."""
    global _work, _loaded
    if not str(reason).strip():
        raise ValueError("write_head needs a reason: a change without one is not written")
    given = {k: v for k, v in (("q_rows", q_rows), ("k_rows", k_rows), ("v_rows", v_rows), ("o_cols", o_cols), ("q_gain", q_gain),
                                ("k_gain", k_gain)) if v is not None}
    if not given:
        raise ValueError("no slice given")
    hs, cols = _heads(_bare_model().get_submodule(ATTN.format(int(layer))), [head])
    span = [int(cols[0]), int(cols[-1]) + 1]
    work = dict(_start_state())
    new = {}
    for key, value in given.items():
        name = f"{ATTN.format(int(layer))}.{HEAD_SLICES[key]}.weight"
        t = work[name].clone()
        if isinstance(value, str):
            if value != "F":
                raise ValueError(f'{key}: a tensor or "F", not {value!r}')
            value = head_slice(state("F"), layer, span, key)
        part = head_slice({name: t}, layer, span, key)
        value = torch.as_tensor(value, dtype=t.dtype)
        if value.shape != part.shape:
            raise ValueError(f"{key}: shape {tuple(value.shape)}, the slice is {tuple(part.shape)}")
        part.copy_(value)
        new[name] = t
    work.update(new)
    _work, _loaded = work, None
    row = {"layer": int(layer), "head": hs[0], "span": span, "slices": {k: ("F" if isinstance(given[k], str) else "given") for k in given},
           "sha256": {k: tensor_sha(head_slice(work, layer, span, k)) for k in given},
           "reason": str(reason), "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    with open(Path(cfg["scratch"]) / "patch_reasons.jsonl", "a") as f:
        f.write(json.dumps(row) + "\n")
    return row


def write_reasons(neurons=(), heads=(), reason: str = "") -> list:
    """A reason for each unit of a support you chose from item reads, without writing values, before `fit`, `solve`, `gains` or `prune`
    sets them: `neurons` as (layer, n) pairs, `heads` as (layer, head) pairs. Each unit gets a row in patch_reasons.jsonl, as
    `write_neuron` and `write_head` write them, with every slice of the unit hashed in the working state now and marked "reason". A
    commit keeps the row while those values hold, and, when a later fit, solve, gains or prune call (with no `reset()` between) changed
    them, as "reasoned by the editor, then fitted" with both hashes (`bytegraft_board.reasons_for`). A unit a fit changes with no
    reason stays unexplained. Returns the rows."""
    if not str(reason).strip():
        raise ValueError("write_reasons needs a reason")
    if not neurons and not heads:
        raise ValueError("no unit given")
    work, when, rows = _start_state(), time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), []
    for layer, n in neurons:
        rows.append({"layer": int(layer), "neuron": int(n), "slices": {k: "reason" for k in SLICES},
                     "sha256": {k: tensor_sha(neuron_slice(work, layer, n, k)) for k in SLICES}, "reason": str(reason), "time": when})
    for layer, head in heads:
        hs, cols = _heads(_bare_model().get_submodule(ATTN.format(int(layer))), [head])
        span = [int(cols[0]), int(cols[-1]) + 1]
        rows.append({"layer": int(layer), "head": hs[0], "span": span, "slices": {k: "reason" for k in HEAD_SLICES},
                     "sha256": {k: tensor_sha(head_slice(work, layer, span, k)) for k in HEAD_SLICES}, "reason": str(reason), "time": when})
    with open(Path(cfg["scratch"]) / "patch_reasons.jsonl", "a") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    return rows


def write_lowrank(tensor: str, u, v, reason: str = "") -> dict:
    """Adds a rank-1 term u vᵀ to a 2-D body weight of the working state (`tensor` by name: q_proj, k_proj, v_proj, o_proj, gate_proj,
    up_proj or down_proj of a layer), with a stated reason. u has the tensor's m rows, v its n columns; the term costs m + n stored numbers
    (4,096 on a 2048 × 2048 projection, 10,240 on an MLP projection), and `work_patch()` holds a tensor's terms as one `lowrank` op. The
    tensor becomes S's tensor plus all its terms, summed as `apply` sums them, so the patch replays it bit for bit; entries an earlier
    write or fit set keep their value, as `fit_terms` holds them (review of 2026-11-10, C3), so a neuron or head written before keeps
    its reason. On q_proj or k_proj: q_norm and k_norm divide by one RMS over the flat 2,048 before
    the head split, so a term rescales every head's q or k at a row unless u is orthogonal there to the projection's output; rotary then
    turns coordinates i and i + 64 of each head together, on the patch index. Appends {"tensor", "term", "slices", "sha256": {"u", "v"},
    "reason", "time"} to patch_reasons.jsonl; a commit keeps the row while one of its terms hashes the same. A change without a reason
    raises and nothing is written. Returns the row."""
    global _work, _loaded
    if not str(reason).strip():
        raise ValueError("write_lowrank needs a reason: a change without one is not written")
    s = state("S")
    if tensor not in s or not BODY.match(tensor) or s[tensor].ndim != 2:
        raise ValueError(f"{tensor!r} is not a 2-D body weight")
    m, n = s[tensor].shape
    u, v = (torch.as_tensor(x, dtype=torch.float32).detach().cpu().reshape(-1).clone() for x in (u, v))
    if (u.numel(), v.numel()) != (m, n):
        raise ValueError(f"u holds {u.numel()} entries and v {v.numel()}; {tensor} is {m} x {n}")
    if not bool(torch.isfinite(u).all() and torch.isfinite(v).all()):
        raise ValueError("u and v must be finite")
    work, one = dict(_start_state()), {tensor: s[tensor]}
    old = core.models.apply(one, _terms_patch({tensor: _terms[tensor]}))[tensor] if tensor in _terms else s[tensor].float()
    terms = _terms.get(tensor, []) + [(u, v)]
    new = core.models.apply(one, _terms_patch({tensor: terms}))[tensor]
    edits = work[tensor].float() != old.float()
    new[edits] = work[tensor][edits]
    work[tensor] = new
    _work, _loaded = work, None
    _terms[tensor] = terms
    row = {"tensor": tensor, "term": len(terms) - 1, "slices": {"u": "given", "v": "given"}, "sha256": {"u": tensor_sha(u), "v": tensor_sha(v)},
           "reason": str(reason), "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    with open(Path(cfg["scratch"]) / "patch_reasons.jsonl", "a") as f:
        f.write(json.dumps(row) + "\n")
    return row


def write_lowrank_init(tensor: str, reason: str, seed: int = 0) -> dict:
    """A rank-1 term that starts at zero change, as LoRA's do, for fit_terms to train: write_lowrank(tensor, u = 0, v, reason), v uniform
    in ±1/√n. v is the draw the scripted `lora` arm gives this tensor for `seed` (`lora_start` at rank 1 on every 2-D body weight), so
    these terms on every such weight, then fit_terms with alpha=32 and the arm's fit_cfg, repeat that arm. m + n stored numbers, as any
    term. A second term on the same tensor needs another seed, or it repeats the first. Returns the reason row."""
    ranks = {k: 1 for k, t in state("S").items() if k.startswith("model.layers.") and t.ndim == 2}      # the matched script's BODY2D
    if tensor not in ranks:
        raise ValueError(f"{tensor!r} is not a 2-D body weight")
    p = lora_start(ranks, seed)
    op = next(op for op in p.ops if op["tensor"] == tensor)
    return write_lowrank(tensor, p.arrays[op["U"]][:, 0], p.arrays[op["V"]][:, 0], reason)


def work_patch():
    """The working state as a patch against S: one `lowrank` op per tensor that holds rank-1 terms (`write_lowrank`, or a loaded or start
    patch's `lowrank` ops), then a sparse op at every entry where the working state differs from S plus those terms, at the working
    state's value (`patch_from_support`). So edits by `write_neuron`, `write_head`, `write_lowrank`, `fit`, `fit_terms` or a cell reach
    `save_patch`, `check` and `commit`, and `size()` counts a term as m + n."""
    s, w = state("S"), _start_state()
    if set(w) != set(s):
        raise ValueError(f"the working state's tensors differ from S's by name: {sorted(set(w) ^ set(s))[:5]}; a layer order is not a sparse patch")
    low = _terms_patch(_terms)
    base = core.models.apply(s, low) if _terms else s
    support = {k: (w[k].float() != base[k].float()).reshape(-1).nonzero().squeeze(1) for k in s if not torch.equal(w[k].float(), base[k].float())}
    sparse = core.models.patch_from_support(support, w)
    return core.models.Patch(low.ops + sparse.ops, {**low.arrays, **sparse.arrays})


# --- per item and per rank-1 term (goal text v7, 2026-11-10) -------------------------------------------------------------------
# What each body linear layer receives as its input x, the vector a term's v reads, from `modeling_bolmo.py` (md5 d09585a7, the same file at
# S's and F's pins) and config.json (block_type reordered_norm, hidden_act silu). `term_reads` reads x with a forward pre-hook on the module,
# so it holds whatever the forward passes; these lines say what that is.
TERM_INPUT = {
    "q_proj": "the layer's input h, the residual stream entering the layer: self_attn takes it with no norm before it (reordered_norm, "
              "modeling_bolmo.py:336-337) and q_proj reads it (:242)",
    "k_proj": "the layer's input h, as q_proj (:243)",
    "v_proj": "the layer's input h, as q_proj (:244)",
    "o_proj": "the 16 heads' attention-weighted values, concatenated in head order, head h at columns h*128 to (h+1)*128 (:282-283)",
    "gate_proj": "the residual stream after the attention sublayer, h + post_attention_layernorm(attention(h)) (:346, :353), which the MLP "
                 "reads (:299)",
    "up_proj": "the residual stream after the attention sublayer, as gate_proj (:299)",
    "down_proj": "the neurons' activations silu(gate_proj(x)) * up_proj(x), 8,192 wide, the values `acts` reads (:299)",
}


def _term(tensor: str, term) -> tuple:
    """(index, u, v) of one rank-1 term of the working state on `tensor`; `term` None names the tensor's only term."""
    _start_state()
    pairs = _terms.get(tensor)
    if not pairs:
        raise ValueError(f"the working state holds no rank-1 term on {tensor!r}")
    if term is None and len(pairs) != 1:
        raise ValueError(f"{tensor} holds {len(pairs)} terms: name one with term=")
    c = 0 if term is None else int(term)
    if not 0 <= c < len(pairs):
        raise ValueError(f"{tensor} holds terms 0 to {len(pairs) - 1}, not {term}")
    return c, pairs[c][0], pairs[c][1]


def _gold_logodds(row: torch.Tensor, gold: int) -> float:
    """The folded log-odds of the gold class at one row, in float64: logsumexp of its two class logits minus logsumexp of the other 518,
    log p − log(1 − p) with p the gold byte's probability summed over its two classes (the reads script's readout)."""
    r, B = row.double(), core.score.BOUNDARY
    rest = r.clone()
    rest[[gold, gold + B]] = -math.inf
    return float(torch.logsumexp(r[[gold, gold + B]], 0) - torch.logsumexp(rest, 0))


def _without_term(tensor: str, c: int) -> torch.Tensor:
    """The working state's `tensor` without its term c: S plus the tensor's other terms, summed as `apply` sums them, with the entries an
    earlier write or fit set kept at their values (the rule of `write_lowrank`). With one term and no such entry it is S's tensor."""
    s, w, pairs = state("S"), _start_state(), _terms[tensor]
    one, rest = {tensor: s[tensor]}, pairs[:c] + pairs[c + 1:]
    whole = core.models.apply(one, _terms_patch({tensor: pairs}))[tensor]
    out = core.models.apply(one, _terms_patch({tensor: rest}))[tensor].clone() if rest else s[tensor].float().clone()
    edits = w[tensor].float() != whole
    out[edits] = w[tensor][edits].float()
    return out


def term_reads(tensor: str, items, top: int = 10, term=None, offset: int | None = None) -> dict:
    """What one rank-1 term u vᵀ of the working state fires on: its detector value v·x at every body row of each item, x the input that
    tensor's linear layer receives in the forward ("input" says what that is for its kind; read by a forward pre-hook on the module), on S
    and on the working model, both on S's parse of the prompt plus gold[:j] (`_decide` on S; j the deciding offset, C51, or `offset`), with
    each top row's bytes by |v·x| on the working model. The term writes (v·x)·u into the layer's output: v·x says when it acts, u what it
    writes. Returns {"tensor", "term", "input", "u_norm", "v_norm", "items": [{"id", "task", "rows_are", "decides", "S", "work": v·x per
    body row, "top": [{"row", "S", "work", "row_text", "row_read_at"}], and the deciding fields}]}. `term` names one of the tensor's terms
    when it holds more than one."""
    c, u, v = _term(tensor, term)
    if not items:
        raise ValueError("no items")
    module, out = tensor[:-len(".weight")], []
    for item in items:
        d = _deciding(item, offset)            # before any hook: S may decode the item here
        x, mask, _ = _decide(model("S"), item, d["deciding_offset"])
        C, reads = x.shape[1], {}
        for side, m in (("S", model("S")), ("work", work_model())):
            held = []
            handle = m.get_submodule(module).register_forward_pre_hook(lambda _, args: held.append(args[0].detach()))
            try:
                _forward(m, x, mask, C - d["deciding_offset"])
            finally:
                handle.remove()
            if len(held) != 1:
                raise ValueError(f"{module} ran {len(held)} times in one forward")
            a = held[0][0].float()
            reads[side] = (a @ v.to(device=a.device, dtype=a.dtype)).cpu()
        row, kind = _row(mask, C, reads["S"].shape[0])
        seen, read_at = _row_text(x, mask, kind, d["deciding_gold_byte"])
        best = torch.topk(reads["work"].abs(), min(int(top), reads["work"].numel())).indices.tolist()
        out.append({"id": item["id"], "task": item["task"], "rows_are": kind, "decides": row, "S": reads["S"].tolist(), "work": reads["work"].tolist(),
                    "top": [{"row": r, "S": float(reads["S"][r]), "work": float(reads["work"][r]), "row_text": seen[r], "row_read_at": read_at[r]}
                            for r in best], **_deciding_fields(d)})
    return {"tensor": tensor, "term": c, "input": TERM_INPUT.get(tensor.split(".")[-2]), "u_norm": float(u.norm()), "v_norm": float(v.norm()),
            "items": out}


def term_effect(tensor: str, item: dict, offset: int | None = None, term=None) -> dict:
    """The exact change of the folded gold log-odds at the deciding row (C51; with `offset`, the row that predicts gold byte `offset`) when
    one rank-1 term is removed from the working state, S's parse held fixed: two forwards of the working model on the prompt plus gold[:j]
    under S's mask (`_decide` on S, as the reads and components scripts read), the second with that tensor's linear layer returning
    F.linear(x, W'), W' the working state's tensor without the term (`_without_term`). The log-odds: logsumexp of the gold byte's two class
    logits minus logsumexp of the other 518. Returns {"change": without − with, "with", "without", "top_with", "top_without" (the byte
    `generate` picks at the row, with its probability), "margins_with", "margins_without" (B4's), "tensor", "term", and the deciding
    fields}. `term` names one of the tensor's terms when it holds more than one."""
    c, _, _ = _term(tensor, term)
    d = _deciding(item, offset)                # before any hook: S may decode the item here
    x, mask, _ = _decide(model("S"), item, d["deciding_offset"])
    m, C, g = work_model(), x.shape[1], d["class"]
    lin = m.get_submodule(tensor[:-len(".weight")])
    if not isinstance(lin, torch.nn.Linear) or lin.bias is not None:
        raise ValueError(f"{tensor}: term_effect replaces the output of a linear layer with no bias")
    w = _without_term(tensor, c).to(device=lin.weight.device, dtype=lin.weight.dtype)
    before = _forward(m, x, mask, C - d["deciding_offset"])[C - 1]
    handle = lin.register_forward_hook(lambda _, args, __: torch.nn.functional.linear(args[0], w))
    try:
        after = _forward(m, x, mask, C - d["deciding_offset"])[C - 1]
    finally:
        handle.remove()
    a, b = _gold_logodds(before, g), _gold_logodds(after, g)
    return {"tensor": tensor, "term": c, "change": b - a, "with": a, "without": b, "top_with": _first_byte(before), "top_without": _first_byte(after),
            "margins_with": _margins(before, d), "margins_without": _margins(after, d), **_deciding_fields(d)}


def realized_change(theta, items: list, base: str = "S", offset: int | None = None) -> dict:
    """What a change does to the forward rather than to the weights (adoptions A19): over `items`, the mean L2 norm of the
    residual-stream change θ − S at the deciding row (C51, each item at its own j*; with `offset`, every item at that answer position),
    per body layer and over all layers at once (the norm of the stacked per-layer changes), and the mean KL(S ‖ θ) in bits of the
    520-class distribution at the deciding row. Both models read the same input, the prompt plus gold[:j], each on its own parse of
    it; an item whose parse (the predictor's mask and the forced-prefix boundaries `_decide` sets) differs between the two reads a
    different patch at the deciding row, so it is counted in "parse_differs" and left out of the residual means, which run over
    "items_same_parse" (None when no item shares the parse); KL runs over all items (review of 2026-11-08, C7). "per_item" holds each
    same-parse item's total by id, so a dose match can average both sides over the items both keep (stage A review C4);
    "deciding_offsets" counts the items read at each answer position and "deciding_offset_per_item" gives each item's j (review of
    2026-11-09, N5); "same_parse_share" is items_same_parse / items (U3). "margin_per_item" holds B4's `margin` of base and θ at each
    item's deciding row (None where S wrote no wrong byte there), and "margin_mean" their means over the items that have one. `theta` is a state or a patch. `base` names the model the
    change is read against, S unless a change is made to F (the gate-row ablation and the R1 defect read against F)."""
    if not items:
        raise ValueError("no items")
    names = _layers()
    per, total, kl, same, by_item, offsets, margin, at = torch.zeros(len(names), dtype=torch.float64), 0.0, 0.0, 0, {}, {}, {}, {}
    for item in items:
        pos = _deciding(item, offset)
        j = pos["deciding_offset"]
        offsets[str(j)] = offsets.get(str(j), 0) + 1
        at[item["id"]] = j
        h_s, row_s, (_, mask_s) = _residuals(model(base), item, names, j=j)
        h_t, row_t, (_, mask_t) = _residuals(_use(theta), item, names, j=j)
        if torch.equal(mask_s.cpu(), mask_t.cpu()):
            d = torch.stack([b - a for a, b in zip(h_s, h_t)]).double()
            per += d.norm(dim=1).cpu()          # the accumulator is on the CPU, in float64; the residuals sit on the model's device
            by_item[item["id"]] = float(d.norm())
            total += by_item[item["id"]]
            same += 1
        lp_s, lp_t = torch.log_softmax(row_s, dim=-1), torch.log_softmax(row_t, dim=-1)
        kl += float((lp_s.exp() * (lp_s - lp_t)).sum()) / math.log(2)
        margin[item["id"]] = {"base": _margins(row_s, pos)["margin"], "theta": _margins(row_t, pos)["margin"]}
    n, kept = len(items), [v for v in margin.values() if v["base"] is not None]
    return {"per_layer": {name: float(v) / same for name, v in zip(names, per)} if same else None, "total": total / same if same else None,
            "kl_bits": kl / n, "items": n, "parse_differs": n - same, "items_same_parse": same, "same_parse_share": same / n, "per_item": by_item,
            "deciding_offsets": offsets, "deciding_offset_per_item": at, "margin_per_item": margin,
            "margin_mean": {"base": sum(v["base"] for v in kept) / len(kept) if kept else None,
                            "theta": sum(v["theta"] for v in kept) / len(kept) if kept else None, "items": len(kept)}}


def _forced_divergence(item: dict, rounds: int = FORCED_ROUNDS) -> dict:
    """Opening O10 (adoptions B2, B3, prediction Y37) on one item S gets wrong, on S. B2, the forced first divergence: S generates through
    `generate` with answer bytes 0 to j1 forced to the gold bytes (j1 = j*, S's first wrong byte; `ForceGold`), then free to the usual
    stop; if the output is still wrong, its first wrong byte j2 > j1 is forced the same way (bytes 0 to j2), then j3, `rounds` at most.
    B3, Deiseroth's divergent tokens: one teacher-forced forward over the whole gold on the forced-prefix parse (`_decide` at L-1); per
    answer position, the byte `generate`'s rule picks (the argmax over the 520 classes, folded to its byte), the gold byte's folded rank
    and probability, and the margin of the gold byte's larger class over the best class of any other byte; `sdt` counts the positions
    whose picked byte is not gold, and B4's margins at j* from the same pass (the row that predicts gold byte j*, on the same parse up
    to it as `_decide` at j*). Each forced run that is still wrong is compared at its first wrong byte with `_decide` there
    (`_against_decide`, review of 2026-11-09, U2): the cached run's parse over a prefix that holds the forced bytes, where S's own argmax
    was not gold. Returns the per-item record, kept whole; `tf_picked` holds each picked byte, or minus the class id when a stop class
    wins."""
    m, tok, gold, B = model("S"), tokenizer(), _gold(item), core.score.BOUNDARY
    j = _s_first_error(item)
    if j is None:
        raise ValueError(f"{item['id']}: S gets this item right, so there is no first divergence to force")
    forced, outputs, correct, stops, checks = [], [], [], [], []
    while j is not None and len(forced) < rounds:
        r = core.score.decode_forced(m, tok, item, j)
        forced.append(int(j))
        outputs.append(r["generated"].decode("utf-8", "replace"))
        correct.append(bool(r["correct"]))
        stops.append(r["stop"])
        j = r["first_error"]
        if j is not None and j <= forced[-1]:
            raise ValueError(f"{item['id']}: a forced run went wrong at {j}, at or before the last forced byte {forced[-1]}")
        if j is not None:          # the cached run's parse over a prefix S did not write by itself, against `_decide` there (U2)
            checks.append({**_against_decide(m, item, r, j), "forced_through": forced[-1]})
    x, _, logits = _decide(m, item, len(gold) - 1)
    passes = _PARSE["passes"]
    C = x.shape[1] - (len(gold) - 1)
    rows = logits[C - 1:C - 1 + len(gold)].double()
    picked, rank, prob, margin = [], [], [], []
    for i, b in enumerate(gold):
        r, g = rows[i], b + core.score.OFFSET
        k = int(r.argmax())
        picked.append(k - B if k >= B else k)
        folded = _fold(r)
        rank.append(int((folded > folded[g]).sum()) + 1)
        prob.append(float(folded[g].exp()))
        rest = r.clone()
        rest[[g, g + B]] = -math.inf
        margin.append(float(torch.maximum(r[g], r[g + B]) - rest.max()))
    sdt = sum(k != b + core.score.OFFSET for k, b in zip(picked, gold))
    first = next((i for i, (k, b) in enumerate(zip(picked, gold)) if k != b + core.score.OFFSET), None)
    at = forced[0] if first is None else min(first, forced[0])      # the row where the counted position and j* first part (N1)
    return {"id": item["id"], "task": item["task"], "j_star": forced[0], "margins": _margins(logits[C - 1 + forced[0]], _deciding(item)),
            "answer_bytes": len(gold), "j_star_is_last_byte": forced[0] == len(gold) - 1, "last_forced_is_last_byte": forced[-1] == len(gold) - 1,
            "sdt_first": first, "sdt_first_is_j_star": first == forced[0], "sdt_first_row": at,
            "sdt_first_top_two_margin": _margins(logits[C - 1 + at], {"class": gold[at] + core.score.OFFSET, "wrong_class": None, "wrong_note": None})["top_two_margin"],
            "sdt_passes": passes,
            "forced": forced, "outputs": outputs, "correct_after": correct, "forced_parse_checks": checks,
            "stops": stops, "forced_needed": len(forced) if correct[-1] else None,
            "completed_after": {str(n): any(correct[:n]) for n in range(1, rounds + 1)},
            "tf_picked": [k - core.score.OFFSET if k >= core.score.OFFSET else -k for k in picked], "tf_gold_rank": rank, "tf_gold_prob": prob,
            "tf_margin": margin, "sdt": sdt}


def _parse_swap(item: dict) -> dict:
    """Opening O13 on one item, at C51's deciding offset j*: S's and F's forced-prefix parses of the prompt plus gold[:j*] (`_decide`),
    and each model's plain forward under the other's mask, read at the deciding row: the pick (the argmax over 520 classes, folded),
    whether it is the gold byte, the gold byte's folded probability and B4's three margins (`margin` against S's wrong byte). Beside
    them each model's own values. `differ_at` names the mask positions where the two parses differ: the prompt's predictor bits (before
    C-1), C-1, and answer offsets inside gold[:j*]. With equal masks the swapped reads are the same forward as the model's own, so
    `identity_max_abs`, the largest difference of the two logit rows, must be 0. Third forward per model (review of 2026-11-09 on O13,
    U1): its own prompt bits 0..C-2 with the other model's bits from C-1 on (`S_under_F_answer`, `F_under_S_answer`), which isolates
    the head's answer boundaries from the two predictors' segmentation of the prompt. Where the masks differ only in the prompt that
    third mask is the model's own, so `answer_identity_max_abs` must be 0 (fourth review, N2); None elsewhere."""
    d = _deciding(item)
    j = d["deciding_offset"]
    s, f = model("S"), model("F")
    x, mask_s, logits_s = _decide(s, item, j)
    x_f, mask_f, logits_f = _decide(f, item, j)
    if not torch.equal(x, x_f):
        raise ValueError(f"{item['id']}: S's and F's inputs differ, so their parses cannot be swapped")
    C, P = x.shape[1], x.shape[1] - j
    s_under_f, f_under_s = _forward(s, x, mask_f, P)[C - 1], _forward(f, x, mask_s, P)[C - 1]
    answer_f, answer_s = mask_s.clone(), mask_f.clone()      # own prompt bits, the other model's bits from C-1 on
    answer_f[0, P - 1:], answer_s[0, P - 1:] = mask_f[0, P - 1:], mask_s[0, P - 1:]
    s_under_f_answer, f_under_s_answer = _forward(s, x, answer_f, P)[C - 1], _forward(f, x, answer_s, P)[C - 1]
    differ = (mask_s[0] != mask_f[0]).nonzero().squeeze(1).tolist()

    def read(row: torch.Tensor) -> dict:
        pick = _first_byte(row)
        return {"pick": pick["id"], "pick_byte": pick["byte"], "pick_is_gold": pick["id"] == d["class"], "gold_prob": float(_fold(row)[d["class"]].exp()),
                **{k: v for k, v in _margins(row, d).items() if k != "margin_note"}}
    out = {"id": item["id"], "task": item["task"], **_deciding_fields(d), "masks_differ": bool(differ),
           "differ_at": {"prompt": [t for t in differ if t < P - 1], "C-1": P - 1 in differ, "answer": [t - P for t in differ if t >= P]},
           "S_own": read(logits_s[C - 1]), "S_under_F": read(s_under_f), "F_own": read(logits_f[C - 1]), "F_under_S": read(f_under_s),
           "S_under_F_answer": read(s_under_f_answer), "F_under_S_answer": read(f_under_s_answer), "identity_max_abs": None,
           "answer_identity_max_abs": None}
    if not differ:
        out["identity_max_abs"] = max(float((s_under_f - logits_s[C - 1]).abs().max()), float((f_under_s - logits_f[C - 1]).abs().max()))
    elif max(differ) < P - 1:
        out["answer_identity_max_abs"] = max(float((s_under_f_answer - logits_s[C - 1]).abs().max()),
                                             float((f_under_s_answer - logits_f[C - 1]).abs().max()))
    return out


EXPECTED_PROCESSORS = ["ForceGold", "StepLog"]


def generate_processors(item: dict) -> list:
    """One forced decode of `item` on S (gold through S's first wrong byte) with S's `_get_logits_processor` watched, the method of
    transformers' GenerationMixin that Bolmo's `generate` calls to build its processor list (`modeling_bolmo.py:1313-1320`): the class
    names of each list it returned. Anything but one list [ForceGold, StepLog] raises: a processor `generate` added by itself would change
    what the forced read writes (review of 2026-11-09)."""
    m, seen = model("S"), []
    built = m._get_logits_processor

    def watched(*args, **kw):
        out = built(*args, **kw)
        seen.append([type(p).__name__ for p in out])
        return out
    m._get_logits_processor = watched
    core.score.decode_forced(m, tokenizer(), item, _s_first_error(item))
    del m._get_logits_processor
    if seen != [EXPECTED_PROCESSORS]:
        raise ValueError(f"{item['id']}: generate's processor lists in a forced decode were {seen}, not [{EXPECTED_PROCESSORS}]")
    return seen


def local_kl(theta, items: list) -> float:
    """KL(S ‖ θ) in bits per position over the prompt positions of `items` (the results table's local off-target change,
    adoptions A8): one forward per model per prompt, each on its own parse, no generation. `theta` is a state or a patch."""
    if not items:
        raise ValueError("no items")
    total, n = 0.0, 0
    for item in items:
        lp_s = torch.log_softmax(_logits(model("S"), item), dim=-1)
        lp_t = torch.log_softmax(_logits(_use(theta), item), dim=-1)
        total += float((lp_s.exp() * (lp_s - lp_t)).sum())
        n += lp_s.shape[0]
    return total / n / math.log(2)


def sparse_sample(fraction: float, seed: int, scale=None) -> dict:
    """S plus a uniformly random `fraction` of the entries of Δ = F − S in the body's MLP tensors (gate, up, down), each times
    `scale` (default 1/fraction), as a state (adoptions A17). round(fraction × all MLP entries) entries are drawn, spread over
    the tensors by size (largest remainder, ties by the seeded draw) and without replacement inside each tensor. At scale 1 a
    drawn entry takes F's value exactly."""
    if not 0 < fraction <= 1:
        raise ValueError(f"fraction {fraction} outside (0, 1]")
    scale = 1.0 / fraction if scale is None else float(scale)
    s, f = state("S"), state("F")
    names = [k for k in sorted(s) if BODY.match(k) and k.endswith(NEURON_ROW + (NEURON_COL,))]
    if not names:
        raise ValueError("no MLP tensors in the body")
    sizes = np.array([s[k].numel() for k in names], dtype=np.float64)
    gen = torch.Generator().manual_seed(seed)
    want = fraction * sizes
    counts = np.floor(want).astype(np.int64)
    left = int(round(fraction * sizes.sum())) - int(counts.sum())
    order = np.lexsort((torch.rand(len(names), generator=gen).numpy(), -(want - counts)))
    counts[order[:left]] += 1
    out = dict(s)
    for name, k in zip(names, counts):
        flat_s, flat_f = s[name].reshape(-1).float(), f[name].reshape(-1).float()
        idx = torch.randperm(flat_s.numel(), generator=gen)[:int(k)]
        t = flat_s.clone()
        t[idx] = flat_f[idx] if scale == 1 else (flat_s[idx].double() + scale * (flat_f[idx].double() - flat_s[idx].double())).float()
        out[name] = t.view(s[name].shape)
    return out


# --- position-dependent grafts and residual directions (stage A of round 1, SPEC v2.6 §8, adoptions A3 and A5) ----------------

def graft_hooks(span, donor: str = "F", host=None) -> list:
    """Forward hooks on every module with weights in the host's body (the 11 tensors of each layer): at the body rows whose position
    p (`_row_positions`) lies in span(prompt ids) = [lo, hi), the module's output is the donor's module on the same input. A linear map
    or a norm acts row by row, so those rows run the donor's body weights and every other row the host's; attention mixes rows as it
    does, and a cached key or value keeps the weights of its own row. The chosen rows are found once per body call. Returns the
    handles; remove them after."""
    d, h = _pick(donor), _pick(host)
    if d is h:
        raise ValueError("donor and host are one model object; name the working model (None) as the host")
    memo: dict = {"key": None, "idx": None}

    def chosen(rows: int, device):
        pos, prompt, key = _row_positions(rows)
        if memo["key"] != (key, rows):
            lo, hi = span(prompt)
            sel = [r for r, p in enumerate(pos) if lo <= p < hi]
            memo["key"], memo["idx"] = (key, rows), torch.tensor(sel, dtype=torch.long) if sel else None
        return None if memo["idx"] is None else memo["idx"].to(device)

    handles = []
    for name, mod in h.named_modules():
        if not BODY.match(name + ".") or not list(mod.parameters(recurse=False)):
            continue

        def mix(_, args, out, twin=d.get_submodule(name)):
            idx = chosen(out.shape[-2], out.device)
            if idx is None:
                return None
            out = out.clone()
            out[..., idx, :] = twin(args[0].index_select(-2, idx)).to(out.dtype)
            return out
        handles.append(mod.register_forward_hook(mix))
    if not handles:
        raise ValueError("no body modules with weights in the host")
    return handles


def graft_decode(item: dict, span, donor: str = "F", host=None) -> dict:
    """The host's `decode` of the item under `graft_hooks(span, donor, host)`: the donor's body weights at the rows `span` picks,
    the rows' positions read from the parse `generate` builds (`_Trail`). The decode row, as `decode` gives it."""
    h = _pick(host)
    handles = graft_hooks(span, donor, host)
    trail = _Trail(h, item)
    _PARSE["trail"] = trail
    try:
        return core.score.run_decode(h, tokenizer(), item, item["gold"].encode("utf-8"), log=trail.log)
    finally:
        _PARSE["trail"] = None
        for handle in handles:
            handle.remove()
        core.score.free_cache(h)


def add_at(layer: int, vector, model=None):
    """A forward hook that adds `vector` [H] to every row of body `layer`'s output on the working model (None) or on S, F or O.
    Returns the handle; remove it after."""
    m = _pick(model)
    v = torch.as_tensor(vector, dtype=torch.float32)

    def add(_, __, out):
        h = out[0] if isinstance(out, tuple) else out
        h = h + v.to(device=h.device, dtype=h.dtype)
        return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h
    return m.get_submodule(f"model.layers.{int(layer)}").register_forward_hook(add)
