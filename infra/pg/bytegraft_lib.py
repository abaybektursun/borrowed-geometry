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

Gradients: grad_pass is the one path. It pads to a multiple of 64 in train(). In eval() the last S mod 16
positions run a forward-only Triton step, so an unpadded backward() in eval() returns a partial gradient at
the tail, with no error (SPEC 7, G-GRAD).

Reads are batch 1, since batch composition changes Bolmo's logits. Every helper raises on input it cannot use.
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

import numpy as np
import torch

from infra.pg.bytegraft_kernel import load_core

__all__ = ["reset", "load_patch", "save_patch", "state", "model", "work_model", "dev_items", "probe_items",
           "rank_delta", "fit", "gains", "solve", "contrast", "disagree", "prune", "meters", "size", "score_dev",
           "score_many", "capture", "trace", "ablate", "gen_items", "guard_proxy", "grad_pass", "gradient",
           "sparse_patch", "tokenizer", "cfg", "core", "top_contexts"]

KEYS = {"S": "stage1_1b", "F": "final_1b", "O": "token_1b"}
BODY = re.compile(r"^model\.layers\.(\d+)\.")
NEURON_ROW = ("mlp.gate_proj.weight", "mlp.up_proj.weight")      # row n belongs to neuron n
NEURON_COL = "mlp.down_proj.weight"                              # column n belongs to neuron n
GAIN_MODULES = ("post_attention_layernorm", "post_feedforward_layernorm")
MAX_BLOCKS = 4096                                                # atoms in one ddmin, past which they go in runs

cfg: dict = {}
core = None
_tok = None
_states: dict = {}
_models: dict = {}
_sets: dict = {}
_work = None              # working state; None means not built yet
_work_patch = None
_loaded = None            # what the working model holds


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
    """CPU state of S, F or O. With `s_override` in the config (the control run R1), S is that state in place of the pin."""
    if name not in _states:
        _states[name] = {k: v.detach().cpu() for k, v in core.models.state_of(
            core.models.load(KEYS[name], device="cpu")).items()}
        if name == "S" and cfg.get("s_override"):
            _states[name] = core.models.with_override(_states[name], cfg["s_override"])
    return _states[name]


def model(name: str):
    """S, F or O on the GPU, unchanged. S carries `s_override` when the config names one."""
    if name not in _models:
        _models[name] = core.models.load(KEYS[name], device=cfg["device"])
        if name == "S" and cfg.get("s_override"):
            core.models.load_state(_models[name], state("S"))
    return _models[name]


def tokenizer():
    """Bolmo's tokenizer is the model's own, so this loads the working model on first use."""
    global _tok
    if _tok is None:
        _tok = core.models.tokenizer_for(KEYS["S"], _bare_model())    # must not change what the model holds
    return _tok


def _start_state() -> dict:
    global _work, _work_patch
    if _work is None:
        _work_patch = core.models.Patch.read(cfg["start_patch"])
        _work = core.models.apply(state("S"), _work_patch)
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
    """The working model loaded with S + patch, with a whole state dict, or with the working state when patch is None."""
    global _loaded
    want = _start_state() if patch is None else patch
    if _loaded is not want:
        core.models.load_state(_bare_model(), want if isinstance(want, dict) else core.models.apply(state("S"), patch))
        _loaded = want
    return _models["work"]


def reset() -> None:
    """Return the working state to S."""
    global _work, _work_patch
    _work, _work_patch = state("S"), None
    print("working state is S")


def load_patch(patch) -> None:
    """Set the working state to S + patch."""
    global _work, _work_patch
    _work, _work_patch = core.models.apply(state("S"), patch), patch


def save_patch(patch, name: str) -> str:
    """Write outbox/<name>/ for `check` and `commit`."""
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
    return _set("dev")


def probe_items() -> list:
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
    64 dev items unless `items` is given. "gnorm": top ‖g(n)‖ with no Δ. "random": a random k neurons. "svd": top singular components by σ² per stored number."""
    s = state("S")
    delta = core.models.delta(s, state("F") if donor is None else donor)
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
        scores = {i: torch.rand(len(v), generator=rng) for i, v in
                  _neuron_scores(lambda n: delta[n].float() ** 2).items()}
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
    """Per item, teacher forced on the gold bytes: top class, gold rank and entropy (bits) of S and F by position."""
    out = []
    for item in items:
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
        out.append({"id": item["id"], "positions": rows, "differ_at": [r["position"] for r in rows if r["S"]["top"] != r["F"]["top"]]})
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
        lines = Path(cfg[name]).read_text(encoding="utf-8").splitlines()
        _sets[name] = [make(r["id"], r["text"]) for r in map(json.loads, lines)]
    return _sets[name]


def fit(support: dict, fit_cfg=None) -> dict:
    """The default coherence step on {tensor: flat indices}. The working state takes the result, the record holds the
    patch of those values, and the data ids go to fit_log.jsonl."""
    global _work, _loaded
    m = _use(None)
    record = core.fit.fit(m, support, {"F": model("F"), "S": model("S")}, _fit_rows("d_c", core.fit.cute_style_row),
                          _fit_rows("d_o", core.fit.ordinary_row), fit_cfg or {})
    _work = core.models.state_of(m)
    _loaded = _work
    with open(Path(cfg["scratch"]) / "fit_log.jsonl", "a") as f:
        f.write(json.dumps({"data_ids": record["data_ids"]}) + "\n")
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


def _gates(patch, items: list, steps: int, penalty: float, lr: float, keep: float) -> tuple:
    """One gate per atom, g = sigmoid(w), by gradient on S + g ⊙ δ with an L1 price on g (Diff Pruning, 2012.07463).
    Gates on sparse entries and lowrank components. A repeat op has no gate and stays."""
    global _loaded
    s = state("S")
    w = {i: torch.full((len(patch.arrays[op["values"]]) if op["op"] == "sparse" else patch.arrays[op["U"]].shape[1],), 2.0)
         for i, op in enumerate(patch.ops) if op["op"] in ("sparse", "lowrank")}
    if not w:
        raise ValueError("no gated ops in this patch")
    opt = torch.optim.Adam(list(w.values()), lr=lr)
    arrays = {k: torch.as_tensor(v) for k, v in patch.arrays.items()}
    m, losses = _use(patch), []                      # S everywhere the gates do not reach
    for step in range(steps):
        theta = {}
        for i, op in enumerate(patch.ops):
            if i not in w:
                continue
            g = torch.sigmoid(w[i])
            t = theta.setdefault(op["tensor"], s[op["tensor"]].float().clone())
            if op["op"] == "sparse":
                idx, values = arrays[op["idx"]], arrays[op["values"]]
                base = s[op["tensor"]].float().reshape(-1)[idx]
                t.reshape(-1)[idx] = base + g * (values - base)
            else:
                t += (arrays[op["U"]] * g) @ arrays[op["V"]].T
        m.load_state_dict(theta, strict=False)
        row = _answer_row(items[step % len(items)])
        grads = core.fit.grad_pass(m, {"rows": [row["ids"]]}, _answer_loss([row]), sorted(theta))
        opt.zero_grad()
        for i, op in enumerate(patch.ops):
            if i not in w:
                continue
            g = torch.sigmoid(w[i])
            grad = grads[op["tensor"]].detach().cpu().float()
            if op["op"] == "sparse":
                idx, values = arrays[op["idx"]], arrays[op["values"]]
                base = s[op["tensor"]].float().reshape(-1)[idx]
                dl_dg = grad.reshape(-1)[idx] * (values - base)
            else:
                dl_dg = ((arrays[op["U"]].T @ grad) * arrays[op["V"]].T).sum(dim=1)
            w[i].grad = (dl_dg + penalty) * g * (1 - g)
        opt.step()
        losses.append(float(sum(torch.sigmoid(v).sum() for v in w.values())))
    _loaded = None
    kept = {i: (torch.sigmoid(w[i]) > keep).nonzero().squeeze(1).numpy() if i in w else np.arange(_atom_count(op, patch))
            for i, op in enumerate(patch.ops)}
    return {i: v for i, v in kept.items() if len(v)}, losses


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
        kept, losses = _gates(patch, items, steps, penalty, lr, keep)
        n_atoms = sum(_atom_count(op, patch) for op in patch.ops)
        return _take_positions(patch, kept), {"method": method, "atoms": n_atoms, "kept": sum(len(v) for v in kept.values()),
                                              "open_gates": losses}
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
