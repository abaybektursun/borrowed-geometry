"""The neuron map (SPEC v2.5 §8 stage A item 12, §9.2 the editor's data folder): for chosen body neurons, the strongest contexts
per sign on a model over D_c and D_o, so the editor and the reader can see what a neuron fires on in S and in F.

Neurons: the top `TOP_DELTA` by ‖Δ(n)‖ (gate row, up row, down column of F − S) and the top `TOP_CONTRAST` by task contrast on S
(|mean on the 12 tasks' probe items − mean on ordinary passages| over the pooled spread, per neuron, at the `down_proj` input).
Contexts: the body runs on patches, so a body activation at patch p is tied to the bytes of that patch; the context is the
`BEFORE` bytes before the patch, the patch, and `AFTER` bytes after it. Both signs are kept (SPEC_D1 §0b: a neuron is a verb with
two signs). One running top-k per sign per neuron, over `n_docs` documents of each of D_c and D_o, cut to `DOC_BYTES`.

Output under <out>/neurons_topk/: `neurons.json` (the chosen list with the reason each was chosen and its ‖Δ(n)‖) and
`<model>.json`, {"L<layer>N<neuron>": {"+": [...], "-": [...]}} with {"value", "doc", "set", "before", "at", "after"} per context.
`top_contexts` reads them from the editor's data folder. Fail loud: no try/except.
"""
from __future__ import annotations

import heapq
import json
import random
import re
from pathlib import Path

import numpy as np
import torch

TOP_DELTA = 300
TOP_CONTRAST = 100
UNIFORM = 50                # neurons drawn uniformly from the whole body, the comparison for H4's job lines (adoption A12)
K = 20
BEFORE = 128
AFTER = 16
DOC_BYTES = 512
LAYER_OF = re.compile(r"^model\.layers\.(\d+)\.mlp\.(gate_proj|up_proj|down_proj)\.weight$")
DOWN = "model.layers.{}.mlp.down_proj"
ROWS: set = set()           # what a body row is on the model met: "patch" (Bolmo) or "byte" (the dry run's fake); reported


def delta_norms(s: dict, f: dict) -> dict:
    """{layer: tensor of ‖Δ(n)‖ over neurons}, from the gate row, the up row and the down column."""
    sq: dict = {}
    for k in s:
        m = LAYER_OF.match(k)
        if m is None:
            continue
        layer, part = int(m.group(1)), m.group(2)
        d = (f[k].float() - s[k].float()) ** 2
        sq[layer] = sq.get(layer, 0) + (d.sum(0) if part == "down_proj" else d.sum(1))
    if not sq:
        raise ValueError("no mlp tensors")
    return {layer: v.sqrt() for layer, v in sq.items()}


def down_inputs(model, forward, layers: list) -> dict:
    """{layer: [T, I] activations at the down_proj input} for one forward, through pre-hooks."""
    mods = dict(model.named_modules())
    acts: dict = {}
    handles = [mods[DOWN.format(layer)].register_forward_pre_hook(
        (lambda layer: lambda _, args: acts.__setitem__(layer, args[0].detach().float()[0]))(layer)) for layer in layers]
    try:
        forward()
    finally:
        for h in handles:
            h.remove()
    return acts


def contrast_neurons(lib, Z, model, layers: list, top: int) -> list:
    """Top neurons by standardized gap between task probe items and ordinary passages, on the `down_proj` input means."""
    items = lib.probe_items()
    tok = lib.tokenizer()
    per_item = {"task": [], "ordinary": []}
    for item in items:
        group = "ordinary" if item["task"] == "ordinary" else "task"
        acts = down_inputs(model, lambda: lib._logits(model, item), layers)
        per_item[group].append(torch.stack([acts[layer].mean(0) for layer in layers]))      # [L, I]
    if len(per_item["task"]) < 2 or len(per_item["ordinary"]) < 2:
        raise ValueError("probe needs at least 2 task items and 2 ordinary passages")
    a, b = torch.stack(per_item["task"]), torch.stack(per_item["ordinary"])
    effect = (a.mean(0) - b.mean(0)) / (((a.var(0) + b.var(0)) / 2).sqrt() + 1e-6)
    flat = effect.abs().flatten()
    idx = torch.topk(flat, min(top, flat.numel())).indices.tolist()
    width = effect.shape[1]
    return [(layers[i // width], i % width, float(effect.flatten()[i])) for i in idx]


def choose(lib, Z, s: dict, f: dict, model_s) -> list:
    norms = delta_norms(s, f)
    layers = sorted(norms)
    flat = sorted(((float(v), layer, n) for layer in layers for n, v in enumerate(norms[layer].tolist())), reverse=True)
    chosen = {(layer, n): {"layer": layer, "neuron": n, "delta_norm": v, "why": ["delta"]} for v, layer, n in flat[:TOP_DELTA]}
    for layer, n, effect in contrast_neurons(lib, Z, model_s, layers, TOP_CONTRAST):
        row = chosen.setdefault((layer, n), {"layer": layer, "neuron": n, "delta_norm": float(norms[layer][n]), "why": []})
        row["why"].append("contrast")
        row["contrast"] = effect
    return sorted(chosen.values(), key=lambda r: (r["layer"], r["neuron"]))


def documents(lib, n_docs: int, seed: int) -> list:
    """(set, id, text) rows: n_docs of D_c and of D_o, each cut to DOC_BYTES, drawn with `seed`."""
    rng = random.Random(seed)
    out = []
    for name in ("d_c", "d_o"):
        lines = Path(lib.cfg[name]).read_text(encoding="utf-8").splitlines()
        for line in rng.sample(lines, min(n_docs, len(lines))):
            r = json.loads(line)
            out.append((name, r["id"], r["text"].encode("utf-8")[:DOC_BYTES].decode("utf-8", "ignore")))
    return out


@torch.no_grad()
def harvest(lib, Z, model, neurons: list, docs: list) -> dict:
    """Running top-K per sign per neuron over `docs`. Each hit keeps (value, doc index, patch index) and is rendered at the end."""
    tok = lib.tokenizer()
    by_layer: dict = {}
    for r in neurons:
        by_layer.setdefault(r["layer"], []).append(r["neuron"])
    cols = {layer: torch.tensor(sorted(ns)) for layer, ns in by_layer.items()}
    heaps = {(layer, n): {"+": [], "-": []} for layer, ns in by_layer.items() for n in ns}
    ends_of: list = []
    for d, (_, _, text) in enumerate(docs):
        ids = Z.prompt_ids(tok, text)
        x = torch.tensor([ids], device=model.device, dtype=torch.long)
        mask = Z.predictor_mask(model, x)
        acts = down_inputs(model, lambda: model(x, boundary_mask=mask, use_cache=False), list(cols))
        patch_ends = mask[0].nonzero().squeeze(1).tolist()
        rows_are = {len(patch_ends): "patch", len(ids): "byte"}
        n_rows = next(iter(acts.values())).shape[0]
        assert n_rows in rows_are, f"{n_rows} body rows against {len(patch_ends)} patch ends and {len(ids)} bytes"
        ends = patch_ends if rows_are[n_rows] == "patch" else list(range(len(ids)))
        ends_of.append(ends)
        ROWS.add(rows_are[n_rows])
        for layer, c in cols.items():
            a = acts[layer]
            assert a.shape[0] == len(ends), f"layer {layer}: {a.shape[0]} rows against {len(ends)}"
            sub = a[:, c.to(a.device)].cpu()
            for j, n in enumerate(c.tolist()):
                col = sub[:, j]
                for pole, sign in (("+", 1.0), ("-", -1.0)):
                    v = col * sign
                    top = torch.topk(v, min(K, v.numel()))
                    h = heaps[(layer, n)][pole]
                    for val, p in zip(top.values.tolist(), top.indices.tolist()):
                        if val <= 0:
                            continue
                        entry = (val, d, p)
                        if len(h) < K:
                            heapq.heappush(h, entry)
                        elif val > h[0][0]:
                            heapq.heapreplace(h, entry)
    out = {}
    for (layer, n), poles in heaps.items():
        out[f"L{layer}N{n}"] = {pole: [render(docs, ends_of, val * (1 if pole == "+" else -1), d, p) for val, d, p in sorted(h, reverse=True)]
                                for pole, h in poles.items()}
    return out


def render(docs: list, ends_of: list, value: float, d: int, p: int) -> dict:
    """The patch p of document d, with BEFORE bytes before it and AFTER after. Patch ends are byte ids after BOS, so byte
    index = end − 1; patch 0 is BOS and renders empty."""
    name, doc_id, text = docs[d]
    raw = text.encode("utf-8")
    ends = ends_of[d]
    stop = ends[p]                      # id index of the patch's last byte; byte index stop − 1
    start = ends[p - 1] if p > 0 else 0
    at = raw[max(start, 0):stop] if p > 0 else b""
    before = raw[max(0, start - BEFORE):max(start, 0)]
    after = raw[stop:stop + AFTER]
    return {"value": round(value, 4), "doc": doc_id, "set": name, "before": before.decode("utf-8", "replace"),
            "at": at.decode("utf-8", "replace"), "after": after.decode("utf-8", "replace")}


def uniform(s: dict, n: int, seed: int) -> list:
    """`n` body neurons drawn uniformly from all of them with `seed`: the comparison for the reader's job lines (adoption A12)."""
    norms = delta_norms(s, s)
    every = [(layer, i) for layer in sorted(norms) for i in range(len(norms[layer]))]
    picked = sorted(random.Random(seed).sample(every, min(n, len(every))))
    return [{"layer": layer, "neuron": i, "why": ["uniform"]} for layer, i in picked]


def build(lib, Z, out_dir, n_docs: int = 2000, seed: int = 20261105, chosen=None) -> dict:
    """Writes <out_dir>/neurons.json, S.json and F.json. Returns the summary for the job's metrics. `chosen`, rows with "layer" and
    "neuron" (round 1 stage A passes the top 300 by copy effect, adoption A2), becomes the map's chosen list, and the ‖Δ(n)‖ and
    task-contrast list is kept beside it as the labelled comparison, with UNIFORM neurons drawn uniformly (adoption A12): neurons.json
    is then {"chosen", "comparison_by_delta_norm", "uniform_comparison"} and contexts are read for all three. With no `chosen` it is
    the ‖Δ(n)‖ and contrast list alone, as before."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    s, f = lib.state("S"), lib.state("F")
    model = lib._use(s)
    by_delta = choose(lib, Z, s, f, model)
    if chosen is None:
        neurons = by_delta
        (out / "neurons.json").write_text(json.dumps(neurons, indent=1))
    else:
        even = uniform(s, UNIFORM, seed)
        (out / "neurons.json").write_text(json.dumps({"chosen": chosen, "comparison_by_delta_norm": by_delta, "uniform_comparison": even}, indent=1))
        seen: dict = {}
        for r in list(chosen) + by_delta + even:
            seen.setdefault((r["layer"], r["neuron"]), {"layer": r["layer"], "neuron": r["neuron"]})
        neurons = sorted(seen.values(), key=lambda r: (r["layer"], r["neuron"]))
    docs = documents(lib, n_docs, seed)
    summary = {"neurons": len(neurons), "by_why": {"delta": sum("delta" in r["why"] for r in by_delta), "contrast": sum("contrast" in r["why"] for r in by_delta)},
               "chosen": None if chosen is None else len(chosen), "uniform": None if chosen is None else UNIFORM,
               "docs": len(docs), "k": K, "before": BEFORE, "after": AFTER}
    for name, state in (("S", s), ("F", f)):
        model = lib._use(state)
        table = harvest(lib, Z, model, neurons, docs)
        (out / f"{name}.json").write_text(json.dumps(table))
        summary[f"{name}_entries"] = sum(len(v["+"]) + len(v["-"]) for v in table.values())
    summary["body_rows_are"] = sorted(ROWS)
    return summary


def top_contexts(layer: int, neuron: int, model: str = "S", k: int = 20, root: str = "/work/bank/neurons_topk") -> dict:
    """{"+": [...], "-": [...]} of the strongest contexts of one neuron on S or F, from the editor's data folder. A neuron outside the
    map raises with the map's size, since the map holds the chosen neurons only (SPEC §8 item 12)."""
    table = json.loads(Path(root, f"{model}.json").read_text())
    key = f"L{layer}N{neuron}"
    if key not in table:
        raise KeyError(f"{key} is not in the neuron map of {len(table)} neurons; see {root}/neurons.json")
    return {pole: rows[:k] for pole, rows in table[key].items()}
