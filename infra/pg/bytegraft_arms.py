"""BYTEGRAFT scripted methods: rounds 1 and 2 and the class N continuations (SPEC.md §3.2, §3.5, §4.1, §8, §10; RESEARCH_methods.md
A, B, C, "Default coherence step").

Every method goes from states to a `Patch` inside the formats of §3.2, plus a record. The helper library holds the model, the
gradient path, `fit`, `gains`, `solve` and `prune`, and the jobs boot it as the kernel does, so a script and an editor use one code
path. All recipes live in this file, so its git blob hash is the recipe hash of §4.2.

    selectors     top ‖Δ(n)‖ ("norm"), top singular components ("svd"), gradient-Δ dot ("grad"), random mask ("random"),
              top gradient with no Δ ("gnorm")
    forms         Keep (mask ⊙ Δ), Reset (P starts at 0, then `fit` on the mask), masked fit with no Δ
    references    `scalar`, `row`, gains-only, 5-part swap, α line, F′
    coherence     ARMS of round 2
    continuations `fit_swap`, `drop_grow`, `default_replay`, `prune`, `reduce_to`

Reference states carry N as all entries. Everything else passes `validate`. Fail loud: no try/except that hides an error, no fallback.
"""
from __future__ import annotations

import math
import re

import numpy as np
import torch

from infra.pg import bytegraft_fit as B
from infra.pg import bytegraft_lib as lib
from infra.pg import bytegraft_models as M
from infra.pg import bytegraft_score as Z

SELECTORS = ("norm", "svd", "grad", "random")
BODY_NEURON = "model.layers.{}.mlp.{}.weight"
HEAD = "lm_head.weight"
NORM = "model.norm.weight"
ROW_BYTES = b'YN "'                       # §3.5 `row`: the four bytes of the answer-format reference
SCALAR_TOP, SCALAR_DOSES = 20, (1.0, 3.0, 10.0)   # doses in units of the tensor's std [I]
ALPHAS = tuple(a / 10 for a in range(11))  # the α line in 0.1 steps; α = 0 must equal S
NOISE_SIGMA = 0.05                        # A10, low end of Flat-LoRA's 0.05 to 0.15 [I]
RANK_NEAR = (0.9, 1.1)                    # variance ratio band of the default step
TOKENS_FPRIME = 17_000_000                # Stage 2's estimated CUTE share (RESEARCH_methods.md cost basis)
SEGMENT_STEPS = 200                       # one fit between two support changes [I]
SWAP_SHARE = 0.1                          # share of the support moved per change [I]


# ------------------------------------------------------------------------------------------------ patches
def start(patch=None):
    """Sets the working state to S + patch, or to S."""
    lib.load_patch(patch if patch is not None else M.Patch())


def join(*patches) -> M.Patch:
    """Patches in order, as one. Array keys get a prefix, so no key is shared. Labels stay on their ops."""
    ops, arrays, tools = [], {}, []
    for k, p in enumerate(patches):
        for op, tool in zip(p.ops, p.op_tools()):
            new = dict(op)
            for f in M.ARRAY_FIELDS[op["op"]]:
                new[f] = f"p{k}.{op[f]}"
                arrays[new[f]] = p.arrays[op[f]]
            ops.append(new)
            tools.append(tool)
    return M.Patch(ops, arrays, tools)


def labelled(patch: M.Patch, tool: str) -> M.Patch:
    patch.tools = [tool] * len(patch.ops)
    return patch


def support_of(patch: M.Patch) -> dict:
    """{tensor: flat indices} of the patch's sparse ops."""
    out: dict = {}
    for op in patch.ops:
        if op["op"] == "sparse":
            out.setdefault(op["tensor"], []).append(torch.as_tensor(patch.arrays[op["idx"]].astype(np.int64)))
    return {k: torch.unique(torch.cat(v)) for k, v in out.items()}


def changed_support(s: dict, p: dict) -> dict:
    """{tensor: flat indices} of entries that differ between two states, after the cast."""
    out = {}
    for k in sorted(s):
        idx = (s[k].to(torch.float32).view(-1) != p[k].to(torch.float32).view(-1)).nonzero().squeeze(1)
        if idx.numel():
            out[k] = idx
    return out


def count(support: dict) -> int:
    return sum(int(v.numel()) for v in support.values())


def all_entries(s: dict, parts=M.PARTS) -> int:
    return sum(t.numel() for k, t in s.items() if M.part_of(k) in parts)


def shuffled_start(patch: M.Patch, s: dict, seed: int) -> M.Patch:
    """The start of the shuffled-support copy, with the realized change moved there, so count and energy match (CLAUDE.md Instruments 3).
    A body `mlp` tensor keeps its structure: one random permutation of neurons per layer moves rows and columns together. Other sparse
    ops take random entries of the same tensor. A `lowrank` op keeps its tensor and has its U and V entries shuffled within each
    column, as §3.5."""
    gen = torch.Generator().manual_seed(seed)
    ops, arrays, rest, perms = [], {}, [], {}
    for op in patch.ops:
        if op["op"] != "sparse":
            rest.append(op)
            continue
        t = s[op["tensor"]].double().view(-1)
        old = torch.as_tensor(patch.arrays[op["idx"]].astype(np.int64))
        new = moved_neurons(old, op["tensor"], s, perms, gen)
        if new is None:
            new = torch.randperm(t.numel(), generator=gen)[:old.numel()]
        moved = torch.as_tensor(patch.arrays[op["values"]]).double() - t[old]
        arrays[op["idx"]], arrays[op["values"]] = new.numpy().astype(np.int64), (t[new] + moved).float().numpy()
        ops.append(op)
    sparse = M.Patch(ops, arrays, [t for op, t in zip(patch.ops, patch.op_tools()) if op["op"] == "sparse"])
    if not rest:
        return sparse
    tail = M._twin_rest(rest, patch.arrays, s, gen)
    tail.tools = [t for op, t in zip(patch.ops, patch.op_tools()) if op["op"] != "sparse"]
    return join(sparse, tail)


def moved_neurons(idx: torch.Tensor, name: str, s: dict, perms: dict, gen: torch.Generator):
    """Flat indices of `name` under its layer's neuron permutation, or None for a tensor outside the body's `mlp`."""
    m = M.NEURON_KEY.match(name)
    if m is None:
        return None
    rows, cols = s[name].shape
    down = m.group(2) == "down_proj"
    perm = perms.setdefault(m.group(1), torch.randperm(cols if down else rows, generator=gen))
    return idx // cols * cols + perm[idx % cols] if down else perm[idx // cols] * cols + idx % cols


def touched_layers(patch: M.Patch) -> list:
    return sorted({int(m.group(1)) for op in patch.ops if "tensor" in op and (m := M.BODY_KEY.match(op["tensor"]))})


def layer_count(shapes: dict) -> int:
    return M._n_layers(shapes)


# ------------------------------------------------------------------------------------------------ selectors
def neuron_size(shapes: dict) -> int:
    """One neuron is 3H stored numbers: a row of the gate projection and of the up projection, a column of the down projection."""
    return 3 * shapes[BODY_NEURON.format(0, "gate_proj")][1]


def neuron_support(rows: list, shapes: dict) -> dict:
    """`rank_delta` rows to {tensor: flat indices}: row n of `gate_proj` and `up_proj`, column n of `down_proj`."""
    by_layer: dict = {}
    for r in rows:
        by_layer.setdefault(r["layer"], []).append(r["neuron"])
    out = {}
    for layer, neurons in by_layer.items():
        ns = torch.tensor(sorted(neurons), dtype=torch.long)
        for part in ("gate_proj", "up_proj"):
            name = BODY_NEURON.format(layer, part)
            n_rows, width = shapes[name]
            assert int(ns.max()) < n_rows, name
            out[name] = (ns[:, None] * width + torch.arange(width)[None]).view(-1)
        name = BODY_NEURON.format(layer, "down_proj")
        height, n_cols = shapes[name]
        out[name] = (torch.arange(height)[:, None] * n_cols + ns[None]).view(-1)
    return out


def slice_support(rows: list, shapes: dict, part: str) -> dict:
    """One slice of `neuron_support` (SPEC v2.5 §8 item 10, H3): "gate_proj" rows, "up_proj" rows or "down_proj" columns alone."""
    full = neuron_support(rows, shapes)
    assert part in ("gate_proj", "up_proj", "down_proj"), part
    out = {name: idx for name, idx in full.items() if name.endswith(f"mlp.{part}.weight")}
    assert out, part
    return out


def compose_layers(s: dict, f: dict, layers) -> dict:
    """S with the body tensors of `layers` taken from F (the layer map, SPEC v2.5 §8 item 9, H2)."""
    want = set(int(x) for x in layers)
    return {k: (f[k] if (m := M.BODY_KEY.match(k)) and int(m.group(1)) in want else s[k]) for k in s}


class Rankings:
    """One ranking per selector, read once at the largest patch size, so each patch size is a prefix and every selector is a nested mask."""

    def __init__(self, s: dict, f: dict, top_cap: int, device: str, seed: int = 0, items=None):
        self.s, self.f, self.seed, self.items, self.device = s, f, seed, items, device
        self.shapes = M.keys_shapes(s)
        self.top_k = top_cap // neuron_size(self.shapes)
        self.rows: dict = {}
        self.table = None

    def neurons(self, selector: str, cap: int):
        """The top neurons at `cap`, or None when no legal patch exists at that patch size (§3.7)."""
        k = cap // neuron_size(self.shapes)
        if k < 1:
            return None
        if selector not in self.rows:
            start()         # the gradient selectors read S, whatever an earlier fit left in the working state
            self.rows[selector] = lib.rank_delta(selector, max(self.top_k, k), items=self.items, seed=self.seed)
        return self.rows[selector][:k]

    def left_out(self, selector: str) -> list:
        """The tensors a gradient-fitted arm's candidates leave out for this selector: the svd table's rows in unreached parts; the neuron
        selectors rank body MLP neurons only, so none."""
        return B.unreached([row["tensor"] for row in self.table]) if selector == "svd" and self.table is not None else []

    def support(self, selector: str, cap: int):
        rows = self.neurons(selector, cap)
        return None if rows is None else neuron_support(rows, self.shapes)

    def keep(self, selector: str, cap: int, fit: bool = False):
        """mask ⊙ Δ at `cap`, or None. Every selector but "svd" writes whole neurons from F. With `fit` (the start of an arm fitted by
        gradient, SPEC C63) the candidates leave out the tensors a gradient cannot reach (`left_out`); the closed-form keep takes every
        tensor."""
        if selector == "svd":
            if self.table is None:
                self.table = svd_table(self.s, self.f, self.device)
            return keep_svd(trainable_rows(self.table) if fit else self.table, cap)
        support = self.support(selector, cap)
        return None if support is None else labelled(M.patch_from_support(support, self.f), "closed-form")


def svd_table(s: dict, p: dict, device: str) -> list:
    """Singular triples of p − S on every 2-D tensor that moved, one row per tensor, on CPU in F32."""
    out = []
    for name in sorted(s):
        d = p[name].to(torch.float32) - s[name].to(torch.float32)
        if d.ndim != 2 or not bool(d.any()):
            continue
        u, sigma, vh = torch.linalg.svd(d.to(device), full_matrices=False)
        out.append({"tensor": name, "U": u.float().cpu(), "S": sigma.float().cpu(), "V": vh.T.float().cpu()})
    return out


def trainable_rows(table: list) -> list:
    """The svd table without the tensors a gradient cannot reach (SPEC C63)."""
    gone = set(B.unreached([row["tensor"] for row in table]))
    return [row for row in table if row["tensor"] not in gone]


def selected(fit_fn, begin, left_out: list, cfg) -> tuple:
    """A gradient-fitted arm built from a selector (SPEC C63, sixth review U1): its candidates left out `left_out`, so the fit must meet no
    tensor a gradient cannot reach, and nothing is dropped; the record says which tensors were left out. A hand-written support goes to
    the fit directly and follows the drop rule."""
    patch, record = fit_fn(begin, cfg)
    assert not record["no_gradient_tensors"], f"a selector-built start held tensors no gradient reaches: {record['no_gradient_tensors']}"
    record["left_out_of_candidates"] = left_out
    return patch, record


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
    return M.Patch(ops, arrays, ["closed-form"] * len(ops))


# ------------------------------------------------------------------------------------------------ fits
def fit_on(support: dict, base=None, cfg=None) -> tuple:
    """`fit` on `support` from S + base. Returns (patch of the support's values, record)."""
    start(base)
    record = lib.fit(support, cfg or {})
    return record.pop("patch"), record


def reset_fit(support: dict, cfg=None) -> tuple:
    """A11 variant 2. P starts at 0 and `fit` moves the mask's values."""
    return fit_on(support, None, cfg)


def reset_lowrank(patch: M.Patch, cfg=None) -> tuple:
    """Reset for singular components: U starts at 0 and V at the component's own direction, since both at 0 hold no gradient."""
    zero = M.Patch(patch.ops, {k: (np.zeros_like(v) if any(op["op"] == "lowrank" and op["U"] == k for op in patch.ops) else v)
                               for k, v in patch.arrays.items()}, patch.tools)
    return factor_fit(zero, cfg)


def write_factors(params: dict, s_gpu: dict, ops: list, factors: dict):
    with torch.no_grad():
        for op in ops:
            params[op["tensor"]].copy_(s_gpu[op["tensor"]] + factors[op["U"]] @ factors[op["V"]].T)


def shaken(factors: dict, sigma: float, gen: torch.Generator) -> dict:
    """A10 on factors: noise at gradient time only, a share of each factor's rms. The stored factors never hold it."""
    if not sigma:
        return factors
    return {k: v + sigma * v.detach().pow(2).mean().sqrt() * torch.randn(v.shape, generator=gen).to(v.device) for k, v in factors.items()}


def factor_fit(patch: M.Patch, cfg=None) -> tuple:
    """The default coherence step on the factors of a `lowrank` patch (A2). Size stays (m + n)·r. The whole-tensor gradient G comes
    from the one gradient path, and the chain rule gives ∂L/∂U = G V and ∂L/∂V = Gᵀ U. A tensor the loss never reaches (SPEC C63,
    `B.no_gradient`) keeps its factors: an op there whose U V^T is 0 (a reset's U = 0) holds S and is dropped, with its numbers; any other
    op stays, untrained; `no_gradient_tensors` in the record."""
    cfg = {**B.DEFAULTS, **(cfg or {})}
    ops = [op for op in patch.ops if op["op"] == "lowrank"]
    assert len(ops) == len(patch.ops) and len({op["tensor"] for op in ops}) == len(ops), "factor_fit takes one lowrank op per tensor"
    start()
    model = lib.work_model()
    params = dict(model.named_parameters())
    s_gpu = {op["tensor"]: params[op["tensor"]].detach().clone() for op in ops}
    factors = {k: torch.nn.Parameter(torch.as_tensor(patch.arrays[k]).clone().to(model.device)) for op in ops for k in (op["U"], op["V"])}
    optim = torch.optim.AdamW(list(factors.values()), lr=cfg["lr"], betas=cfg["betas"], weight_decay=0.0)
    d_c, d_o = lib._fit_rows("d_c", B.cute_style_row), lib._fit_rows("d_o", B.ordinary_row)
    gen = torch.Generator().manual_seed(cfg["seed"])
    order_c, order_o = torch.randperm(len(d_c), generator=gen), torch.randperm(len(d_o), generator=gen)
    names = [op["tensor"] for op in ops]
    teacher = {"F": lib.model("F"), "S": lib.model("S")}
    points = {max(1, round(p * cfg["steps"])) for p in B.READ_POINTS}
    record = {"mask_size": patch.size(), "rows": [], "reads": [], "data_ids": [], "bytes": 0, "stopped": None, "cfg": lib_cfg(cfg)}
    anchors, reached = [], set()
    for step in range(cfg["steps"]):
        rows_c = B.next_rows(d_c, order_c, step * cfg["batch_c"], cfg["batch_c"])
        rows_o = B.next_rows(d_o, order_o, step * cfg["batch_o"], cfg["batch_o"]) if cfg["w_anchor"] else []
        write_factors(params, s_gpu, ops, shaken(factors, cfg["noise"], gen))
        grads, terms = B.step_grads(model, names, rows_c, rows_o, teacher, cfg)
        reached |= set(grads)
        for op in ops:
            g = grads.get(op["tensor"])      # None: the loss does not reach this tensor (SPEC C63); the optimizer skips its factors
            factors[op["U"]].grad, factors[op["V"]].grad = (None, None) if g is None else (g @ factors[op["V"]].detach(), g.T @ factors[op["U"]].detach())
        grad_norm = float(torch.nn.utils.clip_grad_norm_(list(factors.values()), cfg["clip"]))
        lr = B.schedule(step, cfg["steps"], cfg["lr"], cfg["warmup"])
        for group in optim.param_groups:
            group["lr"] = lr
        optim.step()
        ids = [r["id"] for r in rows_c + rows_o]
        record["data_ids"] += ids
        record["bytes"] += B.step_bytes(rows_c, rows_o, cfg)
        record["rows"].append({"step": step, "lr": lr, **terms, "grad_norm": grad_norm, "data_ids": ids})
        anchors.append(terms.get("anchor", 0.0))
        if step + 1 in points and cfg["read_dev"] is not None:
            write_factors(params, s_gpu, ops, factors)
            record["reads"].append({"step": step + 1, "dev": cfg["read_dev"](model), "kl_s": sum(anchors) / len(anchors)})
            anchors, record["stopped"] = [], B.read_stop(record["reads"], cfg, record["reads"][-1]["kl_s"])
        if record["stopped"] is None and record["bytes"] >= cfg["max_tokens"] * B.BYTES_PER_TOKEN:
            record["stopped"] = "max_tokens"
        if record["stopped"]:
            break
    out = {k: v.detach().cpu().numpy().astype(np.float32) for k, v in factors.items()}
    start()
    unreached, keep, record["no_gradient_tensors"] = set(B.no_gradient(reached, names)), [], {}
    for op in ops:
        if op["tensor"] in unreached:
            held = bool(np.abs(out[op["U"]]).sum() and np.abs(out[op["V"]]).sum())
            record["no_gradient_tensors"][op["tensor"]] = {"stored_numbers": int(out[op["U"]].size + out[op["V"]].size), "dropped_at_S_value": not held,
                                                           "kept_untrained": held}
            if not held:
                continue
        keep.append(op)
    return M.Patch(keep, {k: out[k] for op in keep for k in (op["U"], op["V"])}, ["gradient"] * len(keep)), record


def lib_cfg(cfg: dict) -> dict:
    return {k: v for k, v in cfg.items() if not callable(v)}


def dense_fit(model, d_c: list, cfg: dict, parts=None) -> dict:
    """F′ (§8, RESEARCH_methods.md A11, K15): every parameter from S, CE on the CUTE share alone, `TOKENS_FPRIME` by default. The
    predictor sits behind a hard threshold and gets no gradient. `parts` restricts the fit to those of M.PARTS (preliminary measurement L5). Moves
    `model` and returns the record. A tensor the loss never reaches keeps its values (SPEC C63): `no_gradient_tensors` in the record."""
    cfg = {**B.DEFAULTS, "w_kl": 0.0, "w_anchor": 0.0, "w_ce": 1.0, "max_tokens": TOKENS_FPRIME, **cfg}
    params = dict(model.named_parameters())
    names = sorted(n for n in params if parts is None or M.part_of(n) in parts)
    assert names, f"no parameters in {parts}"
    optim = torch.optim.AdamW([params[n] for n in names], lr=cfg["lr"], betas=cfg["betas"], weight_decay=0.0)
    gen = torch.Generator().manual_seed(cfg["seed"])
    order = torch.randperm(len(d_c), generator=gen)
    first = B.next_rows(d_c, order, 0, cfg["batch_c"])
    steps = max(1, math.ceil(cfg["max_tokens"] * B.BYTES_PER_TOKEN / B.step_bytes(first, [], cfg)))
    record, reached = {"rows": [], "data_ids": [], "bytes": 0, "steps": steps, "cfg": lib_cfg(cfg)}, set()
    for step in range(steps):
        rows = B.next_rows(d_c, order, step * cfg["batch_c"], cfg["batch_c"])
        terms: dict = {}
        grads = B.grad_pass(model, {"rows": [r["ids"] for r in rows]}, B.skill_loss(rows, None, cfg, terms), names)
        reached |= set(grads)
        for n in names:
            params[n].grad = grads.get(n)
        grad_norm = float(torch.nn.utils.clip_grad_norm_([params[n] for n in names if params[n].grad is not None], cfg["clip"]))
        lr = B.schedule(step, steps, cfg["lr"], cfg["warmup"])
        for group in optim.param_groups:
            group["lr"] = lr
        optim.step()
        record["bytes"] += B.step_bytes(rows, [], cfg)
        record["data_ids"] += [r["id"] for r in rows]
        record["rows"].append({"step": step, "lr": lr, **terms, "grad_norm": grad_norm})
    record["no_gradient_tensors"] = B.no_gradient(reached, names)
    return record


# ------------------------------------------------------------------------------------------------ references
def one_entry(name: str, flat: int, value: float) -> M.Patch:
    return M.Patch([{"op": "sparse", "tensor": name, "idx": "i", "values": "v"}],
                   {"i": np.array([flat], dtype=np.int64), "v": np.array([value], dtype=np.float32)}, ["gradient"])


def scalar_candidates(s: dict, items: list) -> list:
    """§3.5 `scalar`: the top 20 entries of `lm_head` and `model.norm` by gradient on `dev`, 3 doses per sign, N = 1 each."""
    names = [HEAD, NORM]
    start()
    grads = lib.gradient(items, names=names)
    rows = []
    for name in names:
        g = grads[name].view(-1).abs()
        top = torch.topk(g, min(SCALAR_TOP, g.numel()))
        rows += [(float(v), name, int(i)) for v, i in zip(top.values, top.indices)]
    rows.sort(reverse=True)
    out = []
    for _, name, flat in rows[:SCALAR_TOP]:
        value, std = float(s[name].view(-1)[flat]), float(s[name].float().std())
        unit = std or abs(value)        # a tensor of equal values has no spread to take a dose from
        out += [{"patch": one_entry(name, flat, value + sign * dose * unit), "tensor": name, "flat": flat, "sign": sign, "dose": dose}
                for sign in (1, -1) for dose in SCALAR_DOSES]
    return out


def row_support(shapes: dict) -> dict:
    """§3.5 `row`: `Y`, `N`, space and `"`, each class row and its boundary form in `lm_head`."""
    _, width = shapes[HEAD]
    rows = torch.tensor([b + Z.OFFSET for b in ROW_BYTES] + [b + Z.OFFSET + Z.BOUNDARY for b in ROW_BYTES])
    return {HEAD: (rows[:, None] * width + torch.arange(width)[None]).view(-1)}


def gain_names(shapes: dict, layers=None) -> list:
    chosen = range(layer_count(shapes)) if layers is None else layers
    return [f"model.layers.{i}.{g}.weight" for i in chosen for g in lib.GAIN_MODULES]


def gains_only(shapes: dict, cap: int, items: list, cfg=None) -> tuple:
    """K17: `fit` on RMSNorm gains at N ≤ cap. Under all gains, the coordinates with the largest gradient on `items`."""
    names = gain_names(shapes)
    total = sum(int(np.prod(shapes[n])) for n in names)
    start()
    if cap >= total:
        return fit_on({n: torch.arange(int(np.prod(shapes[n]))) for n in names}, None, cfg)
    grads = lib.gradient(items, names=names)
    flat = torch.cat([grads[n].view(-1).abs() for n in names])
    top = torch.topk(flat, cap).indices
    support, at = {}, 0
    for n in names:
        width = int(np.prod(shapes[n]))
        inside = top[(top >= at) & (top < at + width)] - at
        if inside.numel():
            support[n] = inside
        at += width
    return fit_on(support, None, cfg)


def swap_states(s: dict, f: dict) -> dict:
    """5-part swap: single, leave-one-out, and the empty swap that must equal S by hash."""
    out = {"empty": M.compose(s, f, [])}
    for part in M.PARTS:
        out[f"single_{part}"] = M.compose(s, f, [part])
        out[f"loo_{part}"] = M.compose(s, f, [p for p in M.PARTS if p != part])
    return out


def alpha_states(s: dict, f: dict, parts) -> dict:
    """The α line at ALPHAS (0.1 steps). N reads as all entries of `parts`."""
    target = M.compose(s, f, parts)
    return {a: M.dose(s, target, a) for a in ALPHAS}


# ------------------------------------------------------------------------------------------------ coherence arms
LOSSES = {"none": {}, "ce": {"w_kl": 0.0, "w_ce": 1.0, "w_anchor": 0.0}, "kl": {"w_kl": 1.0, "w_ce": 0.0, "w_anchor": 0.0}, "default": {}}


def arm_fit(p0: M.Patch, cfg: dict) -> tuple:
    """`fit` on p0's own support. A patch of `lowrank` ops fits by its factors. Any other op stays as it is."""
    support = support_of(p0)
    if not support:
        return factor_fit(p0, cfg)
    fitted, record = fit_on(support, p0, cfg)
    rest = p0.select([i for i, op in enumerate(p0.ops) if op["op"] != "sparse"])
    return (join(rest, fitted) if rest.ops else fitted), record


def gain_layers(p0: M.Patch, shapes: dict) -> list:
    """The body layers p0 touches. A patch with no body tensor takes the last layer, the one beside the head."""
    return touched_layers(p0) or [layer_count(shapes) - 1]


def neighbour_layers(p0: M.Patch, shapes: dict) -> list:
    touched = set(gain_layers(p0, shapes))
    return sorted({n for i in touched for n in (i - 1, i + 1) if 0 <= n < layer_count(shapes)} - touched)


def arm_gain_repair(p0: M.Patch, shapes: dict, cfg: dict) -> tuple:
    start(p0)
    return join(p0, lib.gains(gain_layers(p0, shapes), "repair")), {}


def arm_gain_fit(p0: M.Patch, shapes: dict, cfg: dict, layers=None) -> tuple:
    start(p0)
    record = lib.gains(layers if layers is not None else gain_layers(p0, shapes), "fit", fit_cfg=cfg)
    return join(p0, record.pop("patch")), record


def arm_neighbour_gains(p0: M.Patch, shapes: dict, cfg: dict):
    """A3's cheapest form. None when p0 touches every layer, so none is a neighbour."""
    layers = neighbour_layers(p0, shapes)
    return arm_gain_fit(p0, shapes, cfg, layers) if layers else None


def linear_io(model, rows: list, name: str, masks: list) -> tuple:
    """Inputs and outputs of one Linear on the parses in `masks`, one row at a time."""
    module = dict(model.named_modules())[name]
    keys, values = [], []

    def hook(_, args, output):
        keys.append(args[0].detach().float().cpu().reshape(-1, args[0].shape[-1]))
        values.append(output.detach().float().cpu().reshape(-1, output.shape[-1]))

    handle = module.register_forward_hook(hook)
    with torch.no_grad():
        for ids, mask in zip(rows, masks):
            model(ids, boundary_mask=mask, use_cache=False)
    handle.remove()
    return torch.cat(keys), torch.cat(values)


def solve_rows(n: int) -> list:
    device = lib.cfg["device"]
    return [torch.tensor([r["ids"]], device=device) for r in lib._fit_rows("d_c", B.cute_style_row)[:n]]


def full_columns(idx: np.ndarray, shape: tuple) -> np.ndarray:
    """Columns of a [rows, columns] tensor that `idx` covers whole."""
    n_rows, n_cols = shape
    cols, counts = np.unique(idx % n_cols, return_counts=True)
    return cols[counts == n_rows]


def overwrite(patch: M.Patch, solved: M.Patch) -> M.Patch:
    """`patch` with the values of `solved`, on entries it already stores, so N stays."""
    arrays, tools = dict(patch.arrays), patch.op_tools()
    for op_new in solved.ops:
        i = next(k for k, op in enumerate(patch.ops) if op["op"] == "sparse" and op["tensor"] == op_new["tensor"])
        op = patch.ops[i]
        idx = patch.arrays[op["idx"]].astype(np.int64)
        order = np.argsort(idx)
        new_idx = solved.arrays[op_new["idx"]].astype(np.int64)
        at = order[np.searchsorted(idx[order], new_idx)]
        assert (idx[at] == new_idx).all(), f"{op['tensor']}: a solved entry is outside the patch"
        values = patch.arrays[op["values"]].copy()
        values[at] = solved.arrays[op_new["values"]]
        arrays[op["values"]] = values
        tools[i] = "closed-form"
    return M.Patch(patch.ops, arrays, tools)


def solve_factor(patch: M.Patch, i: int, s: dict, keys: torch.Tensor, targets: torch.Tensor, ridge: float) -> M.Patch:
    """V fixed, U by ridge, so W + U Vᵀ meets the targets on `keys`. Stays at (m + n)·r."""
    op = patch.ops[i]
    v = torch.as_tensor(patch.arrays[op["V"]])
    a = keys @ v
    lhs = a.T @ a + ridge * torch.eye(a.shape[1])
    u = torch.linalg.solve(lhs, a.T @ (targets - keys @ s[op["tensor"]].float().T)).T
    tools = patch.op_tools()
    tools[i] = "closed-form"
    return M.Patch(patch.ops, {**patch.arrays, op["U"]: u.numpy().astype(np.float32)}, tools)


def solvable(patch: M.Patch, model, shapes: dict) -> list:
    """(op index, columns or None): `down_proj` ops with whole columns, and `lowrank` ops on a Linear."""
    modules = dict(model.named_modules())
    out = []
    for i, op in enumerate(patch.ops):
        name = op.get("tensor", "")
        if op["op"] == "sparse" and name.endswith("mlp.down_proj.weight") and M.BODY_KEY.match(name):
            columns = full_columns(patch.arrays[op["idx"]].astype(np.int64), shapes[name])
            if len(columns):
                out.append((i, columns))
        elif op["op"] == "lowrank" and isinstance(modules.get(name.removesuffix(".weight")), torch.nn.Linear):
            out.append((i, None))
    return out


def arm_resolve(p0: M.Patch, s: dict, shapes: dict, cfg: dict, n_rows: int = 64, passes: int = 2, ridge: float = 1e-3):
    """A4, K11: re-solve inside the support, layer by layer, in two passes, with F's outputs as targets on the working parse. None
    when the patch holds no `down_proj` column and no `lowrank` op on a Linear. Stays at p0's N."""
    start(p0)
    jobs = solvable(p0, lib.work_model(), shapes)
    if not jobs:
        return None
    rows, patch = solve_rows(n_rows), p0
    for _ in range(passes):
        for i, columns in jobs:
            start(patch)
            work = lib.work_model()
            masks = [Z.predictor_mask(work, x) for x in rows]
            name = patch.ops[i]["tensor"]
            module = name.removesuffix(".weight")
            keys, _ = linear_io(work, rows, module, masks)
            _, targets = linear_io(lib.model("F"), rows, module, masks)
            if columns is None:
                patch = solve_factor(patch, i, s, keys, targets, ridge)
            else:
                patch = overwrite(patch, lib.solve(name, columns, keys, targets, ridge))
    return patch, {"passes": passes, "n_rows": n_rows, "ridge": ridge, "columns": sum(0 if c is None else len(c) for _, c in jobs)}


def arm_lowrank(p0: M.Patch, s: dict, cfg: dict, device: str):
    """Factor fit at equal size: the top components of p0's realized change, then `factor_fit`. None if no component fits under N."""
    target = M.apply(s, p0)
    table = svd_table(s, target, device)
    begin = keep_svd(trainable_rows(table), p0.size())         # SPEC C63: only components a gradient can train
    return None if begin is None else selected(factor_fit, begin, B.unreached([row["tensor"] for row in table]), cfg)


def arm_noise(p0: M.Patch, cfg: dict) -> tuple:
    return arm_fit(p0, {**cfg, "noise": NOISE_SIGMA})


def run_arm(name: str, p0: M.Patch, s: dict, shapes: dict, cfg: dict, device: str):
    """One coherence arm from p0. Returns (patch, record), or None where the arm has no legal form on this patch."""
    if name == "none":
        return p0, {}
    if name == "gain_repair":
        return arm_gain_repair(p0, shapes, cfg)
    if name == "gain_fit":
        return arm_gain_fit(p0, shapes, cfg)
    if name in ("masked_ce", "masked_kl", "masked_kl_anchor"):
        return arm_fit(p0, {**cfg, **LOSSES[{"masked_ce": "ce", "masked_kl": "kl", "masked_kl_anchor": "default"}[name]]})
    if name == "closed_form":
        return arm_resolve(p0, s, shapes, cfg)
    if name == "lowrank_fit":
        return arm_lowrank(p0, s, cfg, device)
    if name == "noise":
        return arm_noise(p0, cfg)
    assert name == "neighbour_gains", name
    return arm_neighbour_gains(p0, shapes, cfg)


ARMS = ("none", "gain_repair", "gain_fit", "masked_ce", "masked_kl", "masked_kl_anchor", "closed_form", "lowrank_fit", "noise",
        "neighbour_gains")


# ------------------------------------------------------------------------------------------------ continuations
def fit_gradient(patch: M.Patch, names: list, batches: int, cfg: dict) -> dict:
    """Mean absolute gradient of the fit's loss at S + patch on `batches` of D_c, on CPU, for choosing what to grow."""
    cfg = {**B.DEFAULTS, **cfg}
    d_c = lib._fit_rows("d_c", B.cute_style_row)
    order = torch.randperm(len(d_c), generator=torch.Generator().manual_seed(cfg["seed"]))
    total: dict = {}
    for b in range(batches):
        rows = B.next_rows(d_c, order, b * cfg["batch_c"], cfg["batch_c"])
        grads = lib.grad_pass({"rows": [r["ids"] for r in rows]}, B.skill_loss(rows, lib.model("F"), cfg, {}), patch, names)
        for n, g in grads.items():
            total[n] = total.get(n, 0) + g.abs().cpu() / batches
    return total


def swap_support(patch: M.Patch, s: dict, grads: dict, share: float) -> M.Patch:
    """Drop the least-moved `share` of each sparse op and grow as many entries by gradient off the support, at S's values. N stays. An op
    on a tensor the loss never reaches has no gradient to grow by and stays as it is (SPEC C63)."""
    ops, arrays = [], dict(patch.arrays)
    for op in patch.ops:
        ops.append(op)
        if op["op"] != "sparse" or op["tensor"] not in grads:
            continue
        t = s[op["tensor"]].to(torch.float32).view(-1)
        idx = torch.as_tensor(patch.arrays[op["idx"]].astype(np.int64))
        values = torch.as_tensor(patch.arrays[op["values"]])
        n = min(math.ceil(share * idx.numel()), t.numel() - idx.numel())
        if n == 0:
            continue
        drop = torch.topk((values - t[idx]).abs(), n, largest=False).indices
        keep = torch.ones(idx.numel(), dtype=torch.bool)
        keep[drop] = False
        room = grads[op["tensor"]].view(-1).clone()
        room[idx] = -1
        grow = torch.topk(room, n).indices
        arrays[op["idx"]] = torch.cat([idx[keep], grow]).numpy().astype(np.int64)
        arrays[op["values"]] = torch.cat([values[keep], t[grow]]).numpy().astype(np.float32)
    return M.Patch(ops, arrays, patch.tools)


def touched_tensors(patch: M.Patch) -> list:
    return sorted({op["tensor"] for op in patch.ops if op["op"] == "sparse"})


def segments(run_seed: int, cfg: dict):
    """Fit settings of each segment. The run's seed moves the data order, so two seeds of one recipe read different batches."""
    k = 0
    while True:
        yield {"steps": SEGMENT_STEPS, **cfg, "seed": 1000 * run_seed + k}
        k += 1


def drop_grow(begin: M.Patch, s: dict, cfg: dict, run_seed: int):
    """SpIEL-style (A11): fit, then drop the least moved and grow by gradient, with no test of each change. Yields (patch, record)
    after each fit. A `lowrank` start has no entries to swap, so it keeps fitting its factors."""
    patch = begin
    for seg in segments(run_seed, cfg):
        patch, record = arm_fit(patch, seg)
        yield patch, record
        names = touched_tensors(patch)
        if names:
            patch = swap_support(patch, s, fit_gradient(patch, names, 4, seg), SWAP_SHARE)


def fit_swap(begin: M.Patch, s: dict, cfg: dict, run_seed: int, score):
    """Masked fit plus swap search (RESEARCH_methods.md round 3): each swap gets a short fit and stays only if `score` rises."""
    best, best_score = None, -math.inf
    trial = begin
    for seg in segments(run_seed, cfg):
        trial, record = arm_fit(trial, seg)
        yield trial, record
        value = score(trial)
        if value > best_score:
            best, best_score = trial, value
        names = touched_tensors(best)
        trial = swap_support(best, s, fit_gradient(best, names, 4, seg), SWAP_SHARE) if names else best


def top_atoms(patch: M.Patch, s: dict, cap: int) -> M.Patch:
    """Keeps the atoms with the most squared change per stored number, up to `cap`. The last step of `reduce_to`."""
    rows = []
    for i, op in enumerate(patch.ops):
        if op["op"] == "sparse":
            t = s[op["tensor"]].to(torch.float32).view(-1).numpy()
            idx = patch.arrays[op["idx"]].astype(np.int64)
            score = (patch.arrays[op["values"]] - t[idx]) ** 2
            rows.append((np.full(len(idx), i), np.arange(len(idx)), score, np.ones(len(idx), dtype=np.int64)))
        elif op["op"] == "lowrank":
            u, v = patch.arrays[op["U"]], patch.arrays[op["V"]]
            cost = u.shape[0] + v.shape[0]
            score = (u ** 2).sum(0) * (v ** 2).sum(0) / cost
            rows.append((np.full(u.shape[1], i), np.arange(u.shape[1]), score, np.full(u.shape[1], cost)))
    ops_i, atoms, scores, costs = (np.concatenate(c) for c in zip(*rows))
    order = np.argsort(-scores, kind="stable")
    fits = np.cumsum(costs[order]) <= cap
    keep = order[fits]
    by_op = {int(i): np.sort(atoms[keep[ops_i[keep] == i]]) for i in np.unique(ops_i[keep])}
    return lib._take_positions(patch, by_op)


def reduce_to(patch: M.Patch, s: dict, cap: int, items: list, tol: float = 0.5, rounds: int = 6) -> tuple:
    """Round 5's start: `prune` by ddmin with a doubling tolerance until N ≤ cap, then the atoms with the most change per number."""
    log = []
    while patch.size() > cap and len(log) < rounds:
        patch, row = lib.prune(patch, "ddmin", items=items, tol=tol)
        log.append({**row, "tol": tol, "N": patch.size()})
        tol *= 2
    if patch.size() > cap:
        patch = top_atoms(patch, s, cap)
        log.append({"method": "top_atoms", "N": patch.size()})
    return patch, log


def gains_within(patch: M.Patch, cap: int, shapes: dict, meters: dict) -> tuple:
    """The default step's last line, inside the cap: gain repair on the layers whose variance ratio leaves the band, worst first."""
    pattern = re.compile(r"^model\.layers\.(\d+)$")
    ratios = {int(pattern.match(k).group(1)): v for k, v in meters["variance_ratio"].items()}
    outside = sorted((i for i, v in ratios.items() if not RANK_NEAR[0] <= v <= RANK_NEAR[1]), key=lambda i: -abs(ratios[i] - 1))
    width = 2 * shapes[gain_names(shapes, [0])[0]][0]
    layers = sorted(outside[:max(0, cap - patch.size()) // width])
    if not layers:
        return patch, {"layers": [], "outside": outside}
    start(patch)
    return join(patch, lib.gains(layers, "repair")), {"layers": layers, "outside": outside}


def default_replay(begin: M.Patch, s: dict, cap: int, shapes: dict, cfg: dict, items: list, tol: float = 0.0):
    """§10: `fit` with defaults on P0's support, then `prune`, then `gains`. A fixed chain, so it is defined for any lineage. One pass
    takes under a tenth of the row's 3 × f GPU-h, so the chain repeats from its last result, a new seed each pass, while the
    job's seconds last. Yields (patch, record)."""
    patch, k = begin, 0
    while True:
        fitted, record = arm_fit(patch, {**cfg, "seed": cfg.get("seed", 0) + k})
        pruned, log = lib.prune(fitted, "ddmin", items=items, tol=tol)
        patch, gain_log = gains_within(pruned, cap, shapes, lib.meters(pruned))
        yield patch, {"fit": record, "prune": log, "gains": gain_log, "stopped": record.get("stopped")}
        k += 1
