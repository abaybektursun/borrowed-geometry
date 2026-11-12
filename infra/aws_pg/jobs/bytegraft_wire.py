"""BYTEGRAFT `wire`: a scoring service where a candidate join is data. A spec is a JSON list of parts composed in one host forward:
- {"part": "weights", "pairs": [[hl, hh, fl, fh], ...]}: host head (hl, hh) at the deciding rows uses F head (fl, fh)'s attention weights,
  moved onto the host's rows by route_1's rule (`bytegraft_route.key_map`), over the host's own values and o_proj (`WeightsSwap`); the
  weights parts of a spec are merged and no host head may appear twice;
- {"part": "heads", "set": [[l, h], ...]}: select's carry of F's head outputs (`LandedHybrid`; on main only, for known answers);
- for stacking: {"part": "out", "map": "U"|"proc", "layers": [...], "scale": s}, the difference form of dF_U / dF_proc (F minus S through
  the map, added after the host's post-attention norm at the deciding rows) at those layers (`DiffHybrid`); {"part": "direct", "map":
  "U"|"proc", "scale": s}, the same vectors over all layers written once at the final norm's input (`FinalAdd`); {"part": "rot",
  "layer": l, "scale": s}, the residual rotation dR_l (`ResidAdd`). These three need a separately trained host (H).
Request kinds: `score` (select's scorer on this host's fit items, teacher-forced at the host's first departure), `decode` (free-running
strict accuracy on 40 dev items that are not fit items), `match` (the published matching rule: on the fit items at the deciding rows, the
cosine between each host head's attention-weight row and each donor head's row moved onto the host's rows, averaged over items and rows,
for F and for S; 256 × 256 each, rows host heads, columns donor heads, index layer * 16 + head; in the response and out/match.json).
Everything on F's and S's side of a fit item is computed once at start (F's moved weights for every head, the mapped differences for
every map and layer, the rotated residual differences, F's head placement), so a scored spec is one host forward per fit item with hooks
that write stored tensors. Every scored or decoded spec is appended to `out/board.jsonl`. Requests and responses go through select's
store layout (`requests/<requester>--<id>.json`, `responses/...`; `stop.json` under the run's own prefix; an idle limit); one run-level
cap on scored specs. Known answers at start, each stopping the service when it fails: 1 the empty spec is the host alone; on main, 3 heads
reproduce select_1's reference scores and 4 identity weights pairs for all 256 heads reproduce route_1's w_only texts on 10 items; on H,
2a to 2c out U, direct proc and rot 11 reproduce diff_1's and diff_3h's stored texts on 10 items.
"""
from __future__ import annotations

import argparse
import collections
import contextlib
import json
import pathlib
import random
import time

import numpy as np
import torch

from infra.aws_pg.jobs import bytegraft_heads as H
from infra.aws_pg.jobs import bytegraft_join as BJ
from infra.aws_pg.jobs import bytegraft_route as R
from infra.aws_pg.jobs import bytegraft_select as SEL
from infra.aws_pg.jobs import bytegraft_tails as T
from infra.pg import bytegraft_bench_client as BC

MAPS = ("U", "proc")
DEC_ITEMS = 40
KA_ITEMS = 10
KA3_TOL = 1e-4                  # on select_1's reference scores (3.904 and 0.562), four orders below them
CACHE_BUDGET = 4 * 2 ** 30      # bytes the fit items' cache may take at the real shapes, rows and keys at their largest (dry run)
KA2 = {"dF_U": [{"part": "out", "map": "U", "layers": list(range(16)), "scale": 1.0}], "P1H_proc": [{"part": "direct", "map": "proc", "scale": 1.0}],
       "dR_11": [{"part": "rot", "layer": 11, "scale": 1.0}]}


def spec_reason(spec, host_is_main: bool):
    """None for a valid spec, else the reason."""
    if not isinstance(spec, list):
        return "a spec is a list of parts"
    for p in spec:
        if not isinstance(p, dict) or p.get("part") not in ("out", "direct", "rot", "heads", "weights"):
            return "each part is a dict with part out, direct, rot, heads or weights"
        if p["part"] == "weights" and not (isinstance(p.get("pairs"), list) and p["pairs"] and all(
                isinstance(q, list) and len(q) == 4 and all(isinstance(v, int) and not isinstance(v, bool) and 0 <= v < 16 for v in q) for q in p["pairs"])):
            return "pairs is a non-empty list of [host layer, host head, F layer, F head], each in 0..15"
        if p["part"] == "heads" and not host_is_main:
            return "heads carries F's head outputs unmapped; on main only"
        if p["part"] in ("out", "direct", "rot") and host_is_main:
            return f"{p['part']} needs a separately trained host (this service runs on main)"
        if p["part"] in ("out", "direct") and p.get("map") not in MAPS:
            return "map is U or proc"
        if p["part"] == "out" and not (isinstance(p.get("layers"), list) and p["layers"] and all(isinstance(v, int) and 0 <= v < 16 for v in p["layers"])):
            return "layers is a non-empty list of 0..15"
        if p["part"] == "rot" and not (isinstance(p.get("layer"), int) and 0 <= p["layer"] < 16):
            return "layer is 0..15"
        if p["part"] in ("out", "direct", "rot") and not isinstance(p.get("scale", 1.0), (int, float)):
            return "scale is a number"
        if p["part"] == "heads":
            heads, why = SEL.valid_set(p.get("set"), True)
            if why is not None:
                return why
    taken = [(q[0], q[1]) for p in spec if p["part"] == "weights" for q in p["pairs"]]
    if len(set(taken)) != len(taken):
        return "a host head takes weights from one F head only (over all weights parts of the spec)"
    return None


class WeightsSwap:
    """For each host layer in `by_layer` ({layer: [(head, weights [rows, keys])]}): a forward pre-hook on its self_attn keeps the input; a
    forward pre-hook on its o_proj replaces each listed head's slice of o_proj's input at the deciding `rows` by the given weights over the
    host's own values (v_proj of that input)."""

    def __init__(self, O, rows: list, by_layer: dict):
        self.O, self.rows, self.by_layer, self.held, self.handles = O, rows, by_layer, {}, []

    def __enter__(self):
        body = T.body(self.O)
        for L in self.by_layer:
            self.handles.append(body[L].self_attn.register_forward_pre_hook(lambda m, a, kw, L=L: self.held.__setitem__(L, kw["hidden_states"][0]), with_kwargs=True))
            self.handles.append(body[L].self_attn.o_proj.register_forward_pre_hook(lambda m, a, L=L: self.put(L, a)))
        return self

    def __exit__(self, *exc):
        for h_ in self.handles:
            h_.remove()

    def put(self, L: int, args):
        attn, z = T.body(self.O)[L].self_attn, args[0].clone()
        d = attn.head_dim
        v = attn.v_proj(self.held[L].float()).view(z.shape[1], -1, d)
        for h_, A in self.by_layer[L]:
            z[0, self.rows, h_ * d:(h_ + 1) * d] = (A[:, :z.shape[1]] @ v[:, h_]).to(z.dtype)
        return (z,) + tuple(args[1:])


def moved_weights(attn, held: tuple, nh: int, q_rows: list, d_rows: list, d2h: list, T_len: int):
    """[heads, rows, T_len]: a model's attention weights at its rows `d_rows` (one per host deciding row) moved onto the host's rows by
    `d2h` (route_1's rule), the host's deciding rows `q_rows` bounding each (a key placed after its row is dropped)."""
    q, k, _ = R.qkv(attn, held[0].float(), held[1], nh)
    out = torch.zeros(nh, len(q_rows), T_len, device=q.device)
    to = torch.tensor([-1 if r is None else r for r in d2h], device=q.device)
    for i, (qh, qd) in enumerate(zip(q_rows, d_rows)):
        A, t = R.weights(q, k, qd, attn.head_dim), to[:qd + 1]
        keep = (t >= 0) & (t <= qh)
        out[:, i].index_add_(1, t[keep], A[:, keep])
    return out


class WireJoin(BJ.Join):
    """`Join` whose host step composes a spec's parts (`kind` "wire", the spec in `self.spec`), with the donors' residual states after every
    body layer kept (for `rot`) and, while `full`, their attention inputs kept per layer (`capture`, `extend`; for `weights` and `match`)."""
    spec: list = []
    full = True

    def capture(self, name: str, x, mask, n_prompt: int):
        held, hs = {}, []
        if name in ("F", "S") and self.full:
            hs = [layer.self_attn.register_forward_pre_hook(
                lambda m, a, kw, L=L: held.__setitem__(L, (kw["hidden_states"][0].detach(), tuple(t[0].detach() for t in kw["position_embeddings"]))), with_kwargs=True)
                for L, layer in enumerate(T.body(self.models[name]))]
        r = super().capture(name, x, mask, n_prompt)
        for h_ in hs:
            h_.remove()
        self.attn_last = held if self.full else None
        return r

    def extend(self, name: str, state: dict, new: list, keep: bool) -> dict:
        out = super().extend(name, state, new, keep)
        if name in ("F", "S") and "attn" not in out and self.attn_last is not None:
            out["attn"] = self.attn_last           # the capture of this parse's last forward; a memoized state already holds its own
        return out

    @torch.no_grad()
    def vectors(self, ids: list, states: dict, n_prompt: int, f_layers=None) -> dict:
        """What a spec adds at this step, from the donors' states: the deciding rows (`row_set`), per map and layer the mapped difference
        n_S(F_out) − n_S(S_out) · T (row form, as `diff_step`), per layer the rotated residual difference (as `resid_step`), F's head
        outputs at the deciding rows only (`placed`; `run` rebuilds `H.at_rows`'s full-length placement from them), and F's weights moved
        onto the host's rows for the layers `f_layers` (all when None)."""
        spans = H.token_spans(ids, self.to_bytes)
        maps = {n: H.row_map(spans, H.patch_spans(states[n]["mask"])) for n in ("F", "S")}
        shared = sorted(set(maps["F"]) & set(maps["S"]))
        rows = sorted(self.row_set("deciding", shared, n_prompt))
        fr, sr = [maps["F"][r] for r in rows], [maps["S"][r] for r in rows]
        out = {"rows": rows, "td": {}, "rot": {}}
        if not rows:
            return out
        for L in range(self.geo[0]):
            f, g = states["F"]["z"][L][fr] @ self.w["F"][L].T, states["S"]["z"][L][sr] @ self.w["S"][L].T
            nS = T.body(self.models["S"])[L].post_attention_layernorm
            d = (nS.forward(f) - nS.forward(g)).double()
            for M in self.diff_maps:
                if M in MAPS:
                    out["td"][(M, L)] = d @ self.diff_maps[M][L]
            if f"rot{L}" in self.diff_maps:
                out["rot"][L] = (states["F"]["hs"][L][fr] - states["S"]["hs"][L][sr]).double() @ self.diff_maps[f"rot{L}"][L]
        out["placed"] = {L: z[fr] for L, z in states["F"]["z"].items()}                      # H.at_rows's rows, kept alone
        fsp = H.patch_spans(states["F"]["mask"])
        f2h, _ = R.key_map(fsp, spans, max(fr) + 1)
        nh = self.geo[1]
        out["fw"] = {fl: moved_weights(T.body(self.models["F"])[fl].self_attn, states["F"]["attn"][fl], nh, rows, fr, f2h, len(ids))
                     for fl in (range(self.geo[0]) if f_layers is None else f_layers)}
        out["maps"], out["spans"] = maps, spans
        return out

    def run(self, ids: list, vec: dict, spec: list):
        """The host's logits at the last row with the spec's parts added (no part: the host alone)."""
        O, rows = self.models["O"], vec["rows"]
        adds, total, hooks = collections.defaultdict(float), 0.0, []
        for p in spec if rows else []:
            s_ = float(p.get("scale", 1.0))
            if p["part"] == "out":
                for L in p["layers"]:
                    adds[L] = adds[L] + s_ * vec["td"][(p["map"], L)]
            elif p["part"] == "direct":
                total = total + s_ * sum(vec["td"][(p["map"], L)] for L in range(self.geo[0]))
            elif p["part"] == "rot":
                hooks.append(BJ.ResidAdd(O, p["layer"], rows, s_ * vec["rot"][p["layer"]]))
            elif p["part"] == "heads":
                placed, carried = H.at_rows(vec["placed"], len(ids), {r: i for i, r in enumerate(rows)})
                hooks.append(BJ.LandedHybrid(O, placed, self.w["F"], H.events([tuple(h_) for h_ in p["set"]], self.geo, carried, placed[0].device)))
        by = collections.defaultdict(list)
        for p in spec if rows else []:
            for hl, hh, fl, fh in (p["pairs"] if p["part"] == "weights" else []):
                by[hl].append((hh, vec["fw"][fl][fh]))
        if by:
            hooks.append(WeightsSwap(O, rows, dict(by)))
        if adds:
            hooks.append(BJ.DiffHybrid(O, rows, dict(adds), {}))
        if not isinstance(total, float):
            hooks.append(BJ.FinalAdd(O, rows, total))
        with contextlib.ExitStack() as st, torch.no_grad():
            for h_ in hooks:
                st.enter_context(h_)
            logits = O(torch.tensor([ids], device=O.device), use_cache=False).logits[0, -1]
        self.forwards["O"] += 1
        return logits

    def host(self, ids: list, states: dict, kind: str, write, template=None, n_prompt=None) -> tuple:
        if kind != "wire":
            return super().host(ids, states, kind, write, template, n_prompt)
        fl = sorted({q[2] for p in self.spec if p["part"] == "weights" for q in p["pairs"]})
        vec = self.vectors(ids, states, n_prompt, fl)
        self.last_record = {"rows": vec["rows"]}
        n_shared = len(vec["rows"])
        return self.run(ids, vec, self.spec), n_shared / len(ids), len(ids) - 1 in vec["rows"]


@torch.no_grad()
def fit_states(J, fit: list) -> None:
    """Per fit item, inside the loop: F's and S's parses of the prompt and the gold up to the departure, in full (attention inputs and
    residuals; the select parse is dropped first), the vectors every spec draws from (`vectors`) and, for `match`, the host's own
    attention weights and S's moved onto the host's rows at the deciding rows; then the parses and the host's capture are dropped, so an
    item keeps only `CACHE_KINDS` (`cache_layout`)."""
    O, nh = J.models["O"], J.geo[1]
    assert J.full and set(J.keep_resid) == set(range(J.geo[0])), "the fit items' vectors need the donors' attention inputs and residuals"
    for it in fit:
        it.pop("states")
        prefix = b"".join(J.to_bytes[t] for t in it["ids"][it["n_prompt"]:])
        st = {n_: SEL.parse(J, n_, it["item"], prefix) for n_ in ("F", "S")}
        v = it["vec"] = J.vectors(it["ids"], st, it["n_prompt"])
        if v["rows"]:
            held = SEL.capture_attention(O, lambda: O(torch.tensor([it["ids"]], device=O.device), use_cache=False))
            T_len = len(it["ids"])
            v["hw"] = {L: moved_weights(T.body(O)[L].self_attn, (held[L]["h"][0], tuple(t[0] for t in held[L]["pe"])), nh, v["rows"], v["rows"], list(range(T_len)), T_len)
                       for L in range(J.geo[0])}
            sr = [v["maps"]["S"][r] for r in v["rows"]]
            s2h, _ = R.key_map(H.patch_spans(st["S"]["mask"]), v["spans"], max(sr) + 1)
            v["sw"] = {L: moved_weights(T.body(J.models["S"])[L].self_attn, st["S"]["attn"][L], nh, v["rows"], sr, s2h, T_len) for L in range(J.geo[0])}
            del held
        del st


CACHE_KINDS = ("td", "rot", "placed", "fw", "hw", "sw")


def cache_layout(nL: int, nh: int, hd: int, hidden: int, rows: int, T_len: int, n_maps: int, rot: bool) -> dict:
    """The tensors one fit item with `rows` deciding rows and `T_len` tokens keeps, by kind: (count, shape, bytes per element), as
    `vectors` and `fit_states` build them (an item without deciding rows keeps none)."""
    if not rows:
        return {}
    return {"td": (n_maps * nL, (rows, hidden), 8), "rot": (nL if rot else 0, (rows, hidden), 8), "placed": (nL, (rows, nh * hd), 4),
            "fw": (nL, (nh, rows, T_len), 4), "hw": (nL, (nh, rows, T_len), 4), "sw": (nL, (nh, rows, T_len), 4)}


def layout_bytes(layout: dict) -> int:
    return sum(n * int(np.prod(shape)) * b for n, shape, b in layout.values())


def cache_bytes(fit: list) -> dict:
    """The bytes the fit items' cache holds, read from every tensor under each item's `vec`, by its key there and device."""
    out = collections.Counter()

    def walk(k, x):
        if torch.is_tensor(x):
            out[f"{k} {x.device.type}"] += x.numel() * x.element_size()
        for y in (x.values() if isinstance(x, dict) else x if isinstance(x, (list, tuple)) else ()):
            walk(k, y)
    for it in fit:
        for k, x in it["vec"].items():
            walk(k, x)
    return dict(out) | {"total": sum(out.values())}


def gpu_memory():
    """GiB in use and the most in use so far, on the GPU (None without one)."""
    if not torch.cuda.is_available():
        return None
    return {"allocated_gib": torch.cuda.memory_allocated() / 2 ** 30, "max_allocated_gib": torch.cuda.max_memory_allocated() / 2 ** 30,
            "total_gib": torch.cuda.get_device_properties(0).total_memory / 2 ** 30}


def cosines(J, fit: list, a_key: str, b_key: str):
    """[L*nh, L*nh]: the mean over fit items and deciding rows of the cosine between head i's row under `a_key` and head j's under
    `b_key` (each a per-item {layer: [heads, rows, T]}); with the number of rows."""
    acc, n = 0.0, 0
    for it in fit:
        v = it["vec"]
        if not v["rows"]:
            continue
        a_, b_ = (torch.stack([v[k_][L] for L in range(J.geo[0])]) for k_ in (a_key, b_key))      # [layers, heads, rows, T]
        for r in range(len(v["rows"])):
            a = torch.nn.functional.normalize(a_[:, :, r].reshape(-1, a_.shape[-1]), dim=-1)
            b = torch.nn.functional.normalize(b_[:, :, r].reshape(-1, b_.shape[-1]), dim=-1)
            acc = acc + (a @ b.T).double().cpu()
        n += len(v["rows"])
    return acc / n, n


def match(J, fit: list) -> dict:
    """The published matching rule's two matrices, host heads against F's heads and against S's (`cosines`)."""
    (mf, n), (ms, _) = cosines(J, fit, "hw", "fw"), cosines(J, fit, "hw", "sw")
    return {"F": mf.tolist(), "S": ms.tolist(), "rows": n, "index": "layer * heads + head; rows host heads, columns donor heads"}


def score(J, fit: list, spec: list, base: list) -> dict:
    lo, top = [], []
    for it in fit:
        row = J.run(it["ids"], it["vec"], spec)
        lo.append(SEL.logodds(row, it["target"]))
        top.append(int(row.argmax()) == it["target"])
    return {"score": float(np.mean(np.asarray(lo) - np.asarray(base))) if base is not None else None, "share": float(np.mean(top)), "logodds": lo}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k, kw in (("--out", {"required": True}), ("--work", {"default": "/work/wire"}), ("--core", {"default": "real"}), ("--host", {"default": "H", "choices": ("H", "main")}),
                  ("--dev", {"required": True}), ("--published", {"required": True}), ("--items-from", {"required": True}), ("--ids-from", {"required": True}),
                  ("--per-task", {"type": int, "default": 40}), ("--questions", {}), ("--fit-prompts", {"type": int, "default": 300}),
                  ("--heldout-prompts", {"type": int, "default": 50}), ("--dev-per-task", {"type": int, "default": 25}),
                  ("--diff1-from", {}), ("--diff3h-from", {}), ("--references-from", {}), ("--route1-from", {}),
                  ("--store", {"required": True}), ("--control", {"required": True}),
                  ("--idle-s", {"type": float, "default": 1200.0}), ("--cap", {"type": int, "default": 100000}),
                  ("--fit-per-task", {"type": int, "default": SEL.FIT_PER_TASK})):
        ap.add_argument(k, **kw)
    a = ap.parse_args()
    on_main = a.host == "main"
    SEL.FIT_PER_TASK = a.fit_per_task                # select's rule; 20 per task unless a dry run asks for fewer
    assert (on_main and a.references_from and a.route1_from) or (not on_main and a.questions and a.diff1_from and a.diff3h_from), \
        "--host main takes --references-from and --route1-from; --host H takes --questions, --diff1-from and --diff3h-from"
    a.mode = "wire"
    from infra.aws_pg.jobs.bytegraft_args import write_args
    write_args(a)
    if a.core == "real":
        from infra.pg.diff_harvest import hf_online_setup
        hf_online_setup()
    from infra.aws_pg.jobs.bytegraft_look2 import Out, read_bytes
    from infra.pg import bytegraft_lib as lib
    out = Out(pathlib.Path(a.out), "wire")
    out.m["job"] = f"wire_{a.host}"
    work = pathlib.Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    (work / "lib.json").write_text(json.dumps({"core": a.core, "seed": 0, "device": "cuda" if a.core == "real" else "cpu"}))
    lib.boot(str(work / "lib.json"))
    assert not (a.core == "real" and torch.backends.cuda.matmul.allow_tf32), "fp32: TF32 matmuls are on"
    I, M, Z = lib.core.items, lib.core.models, lib.core.score
    s = lib.model("S")
    lib.tokenizer(s)
    o = lib.model("O")
    J = WireJoin(lib, {"S": s, "F": lib.model("F"), "O": o}, M.tokenizer_for("token_1b", o), [(L, h) for L in range(16) for h in range(16)])
    for m_ in J.models.values():                     # nothing is trained here: no forward builds a graph or holds its tensors
        m_.requires_grad_(False)
    J.keep_resid = tuple(range(J.geo[0]))
    J.sets["wire"] = J.heads
    gates, t0 = {}, time.time()
    memory = {"models": gpu_memory()}
    print(f"[wire] GPU memory after the models load: {memory['models']}", flush=True)

    def stop(why):
        out.m["status"] = "stopped: " + why
        out.save("summary", {"stopped": out.m["status"], "gates": gates}, time.time())
        raise RuntimeError(out.m["status"])
    (work / "published.jsonl").write_bytes(read_bytes(a.published))
    (work / "dev.jsonl").write_bytes(read_bytes(a.dev))
    published = {x["id"]: x for x in I.load_set(work / "published.jsonl")}
    dev = I.load_set(work / "dev.jsonl")
    ids, stored3 = BJ.join2_items([json.loads(x) for x in read_bytes(a.items_from).decode().splitlines() if x.strip()], published, a.per_task)
    assert ids == json.loads(read_bytes(a.ids_from))["steps"]["items"]["ids"], "the items are not join_3's"
    word = [published[i] for i in ids if published[i]["task"] in BJ.WORD_TASKS]
    if not on_main:                                  # the host H and its maps, fitted as diff_1 to diff_4 fitted them
        host, facts = BJ.load_host(J, M, o, BJ.MAP_HOST, gates, out, stop, "H")
        host.requires_grad_(False)
        memory["host"] = gpu_memory()
        (work / "questions.jsonl").write_bytes(read_bytes(a.questions))
        qs = BJ.I_load(work)
        held = qs[a.fit_prompts:a.fit_prompts + a.heldout_prompts]
        fit_prompts = qs[:a.fit_prompts] + BJ.dev_prompts({x["id"]: x for x in dev}, word, a.dev_per_task)
        BJ.check_s_norm(J, o)
        u = BJ.u_map(J, o, host, held, BJ.final_rms(o, held, J.otok))
        maps = dict(J.diff_maps)
        maps["proc"] = BJ.proc_maps(BJ.map_moments(o, host, fit_prompts + held, J.otok, len(fit_prompts), BJ.landed_outputs, "main")[0])
        rtrain = BJ.map_moments(o, host, fit_prompts + held, J.otok, len(fit_prompts), lambda m, i: BJ.residual_outputs(m, i, tuple(range(J.geo[0]))), "main")[0]
        for L in range(J.geo[0]):
            maps[f"rot{L}"] = {L: BJ.resid_rotation(rtrain, L)[0]}
        del rtrain
        J.diff_maps = maps
        out.save("maps", {"u_map": u, "maps": sorted(maps)}, t0)
    test = [published[i] for i in ids if published[i]["task"] in BJ.EDIT_TASKS]
    t0 = time.time()
    J.full, keep = False, J.keep_resid                # select's parses during the choice keep no attention inputs or residuals
    J.keep_resid = ()
    fit, counts = SEL.fit_items(J, dev, {x["word_or_sentence"] for x in test})
    J.full, J.keep_resid = True, keep
    fit_states(J, fit)
    cb = cache_bytes(fit)
    memory["cache"] = gpu_memory()
    print(f"[wire] fit items' cache: {cb['total'] / 2 ** 20:.1f} MiB; GPU memory after it: {memory['cache']}", flush=True)
    fit_ids = {it["id"] for it in fit}
    by_t = collections.defaultdict(list)
    for x in dev:
        if x["task"] in BJ.EDIT_TASKS and x["id"] not in fit_ids and x["word_or_sentence"] not in {y["word_or_sentence"] for y in test}:
            by_t[x["task"]].append(x)
    dec_items = [BJ.strictify(x, Z) for t in sorted(by_t) for x in random.Random(f"{SEL.SEED}:wire:{t}").sample(by_t[t], min(DEC_ITEMS // 4, len(by_t[t])))]
    gold = {x["id"]: x["gold"] for x in dev}
    out.save("fit", {"counts": counts, "fit_items": len(fit), "decode_items": len(dec_items), "cache_bytes": cb, "memory": dict(memory),
                     "items_rows_tokens": [[len(it["vec"]["rows"]), len(it["ids"])] for it in fit],
                     "layout": {"n_maps": sum(M_ in J.diff_maps for M_ in MAPS), "rot": any(k.startswith("rot") for k in J.diff_maps),
                                "hidden": T.body(J.models["O"])[0].self_attn.o_proj.out_features, "geo": list(J.geo)}}, t0)
    base = score(J, fit, [], None)["logodds"]
    plain = []
    for it in fit:
        with torch.no_grad():
            plain.append(SEL.logodds(J.models["O"](torch.tensor([it["ids"]], device=J.models["O"].device), use_cache=False).logits[0, -1], it["target"]))
    gates["1 the empty spec is the host alone: score 0 and the forward's own logits"] = score(J, fit, [], base)["score"] == 0.0 and plain == base
    if not gates["1 the empty spec is the host alone: score 0 and the forward's own logits"]:
        stop("known answer 1")
    if not on_main:                                  # known answer 2: each part reproduces its stored run on 10 items (2 per word task)
        rows1 = [json.loads(x) for x in read_bytes(a.diff1_from).decode().splitlines() if x.strip()]
        rows3 = [json.loads(x) for x in read_bytes(a.diff3h_from).decode().splitlines() if x.strip()]
        stored = {"dF_U": {r["id"]: r for r in rows1 if r.get("host") == BJ.MAP_HOST and r["condition"] == "dF_U"},
                  **{c: {r["id"]: r for r in rows3 if r.get("host") == BJ.MAP_HOST and r["condition"] == c} for c in ("P1H_proc", "dR_11")}}
        wd = [BJ.strictify(x, Z) for x in word]
        bt = collections.defaultdict(list)
        for x in wd:
            bt[x["task"]].append(x)
        ten = [x for t in sorted(bt) for x in bt[t][:2]]
        for k, (name, spec) in zip("abc", KA2.items()):
            J.spec = spec
            BJ.decode_against(J, ten, stored[name], "wire", f"2{k} the {spec[0]['part']} part reproduces {name}'s stored texts", out, stop, gates, near=True)
    else:                                            # known answer 3: the heads part reproduces select_1's reference scores
        refs = json.loads(read_bytes(a.references_from))
        s_all = score(J, fit, [{"part": "heads", "set": [list(h_) for h_ in J.heads]}], base)["score"]
        s_one = score(J, fit, [{"part": "heads", "set": [[12, 6]]}], base)["score"]
        want_one = next(r["score"] for r in refs["singles"] if r["set"] == [[12, 6]])
        gates["3 heads on main reproduce select_1's references (all 256, head 12 6)"] = abs(s_all - refs["all_256"]["score"]) <= KA3_TOL and abs(s_one - want_one) <= KA3_TOL
        out.save("known_answer_3", {"all_256": s_all, "stored_all_256": refs["all_256"]["score"], "head_12_6": s_one, "stored_head_12_6": want_one, "tolerance": KA3_TOL}, t0)
        if not gates["3 heads on main reproduce select_1's references (all 256, head 12 6)"]:
            stop("known answer 3")
        r1 = [json.loads(x) for x in read_bytes(a.route1_from).decode().splitlines() if x.strip()]
        stored4 = {r["id"]: r for r in r1 if r["condition"] == "w_only" and r.get("set") == "test" and r.get("host") == "main"}
        bt = collections.defaultdict(list)
        for i in ids:
            if published[i]["task"] in BJ.EDIT_TASKS:
                bt[published[i]["task"]].append(BJ.strictify(published[i], Z))
        ten = [x for k in range(KA_ITEMS) for t in sorted(bt) for x in bt[t][k:k + 1]][:KA_ITEMS]
        J.spec = [{"part": "weights", "pairs": [[L, h_, L, h_] for L, h_ in J.heads]}]
        BJ.decode_against(J, ten, stored4, "wire", "4 weights with identity pairs for all 256 heads on main reproduce route_1's w_only texts", out, stop, gates, near=True)
    timed = {"one weights pair": [{"part": "weights", "pairs": [[12, 6, 12, 6]]}],
             "every head's identity weights pair": [{"part": "weights", "pairs": [[L, h_, L, h_] for L, h_ in J.heads]}]}
    if not on_main:
        timed["out U on every layer"] = KA2["dF_U"]
    per_spec = {}
    for k, spec in timed.items():
        t1 = time.time()
        score(J, fit, spec, base)
        per_spec[k] = time.time() - t1
    memory["known_answers"] = gpu_memory()
    print(f"[wire] GPU memory after the known answers: {memory['known_answers']}", flush=True)
    out.save("known_answers", {"gates": dict(gates), "seconds_per_scored_spec": per_spec, "fit_items": len(fit), "memory": memory}, t0)
    store, control, board, n_scored = BC.open_store(a.store, None), BC.open_store(a.control, None), out.path / "board.jsonl", 0
    served, last, polls, t0 = set(), time.time(), 0, time.time()
    while True:
        polls += 1
        (out.path / "alive").write_text(f"{polls} {time.time():.1f}\n")
        if any(n_ == "stop.json" for _, n_ in control.list("")):
            why = "stopped: stop.json"
            break
        waiting = [n_[:-5] for _, n_ in store.list("requests") if n_.endswith(".json") and n_[:-5] not in served]
        if not waiting:
            if time.time() - last >= a.idle_s:
                why = f"idle: no request for {a.idle_s} s"
                break
            time.sleep(SEL.POLL_S)
            continue
        name = waiting[0]
        served.add(name)
        body, m_ = json.loads(store.get(f"requests/{name}.json")), SEL.REQ.match(name)
        kind, specs = (body.get("kind"), body.get("specs")) if isinstance(body, dict) else (None, None)
        if not m_ or kind not in ("score", "decode", "match") or (kind != "match" and not isinstance(specs, list)):
            resp = {"refused": "requests/<requester>--<id>.json holding {kind: score|decode, specs: [spec, ...]} or {kind: match}"}
        elif kind == "match":
            mt = match(J, fit)
            (out.path / "match.json").write_text(json.dumps(mt))
            resp = {"requester": m_.group(1), "kind": kind, "results": [mt]}
        else:
            results = []
            for spec in specs:
                why = spec_reason(spec, on_main)
                if why is not None:
                    results.append({"spec": spec, "error": why})
                    continue
                if n_scored >= a.cap:
                    results.append({"spec": spec, "refused": f"the run's cap of {a.cap} scored specs is used"})
                    continue
                n_scored += 1
                if kind == "score":
                    r = {k: v for k, v in score(J, fit, spec, base).items() if k != "logodds"}
                else:
                    J.spec = spec
                    recs = {}
                    for x in dec_items:
                        recs[x["id"]] = {k: v for k, v in J.decode(x, "wire").items() if k not in ("states", "logits")}
                        J.memo.clear()
                    r = {"decode": {"items": len(dec_items), "strict": float(np.mean([v["correct"] for v in recs.values()])),
                                    "lenient": float(np.mean([BJ.Q.answer_of(recs[x["id"]]["generated"]).strip() == gold[x["id"]].strip() for x in dec_items]))}}
                results.append({"spec": spec, **r, "n": n_scored})
                with board.open("a") as fh:
                    fh.write(json.dumps({"requester": m_.group(1), "request": name, "kind": kind, "spec": spec, **r, "n": n_scored}) + "\n")
            resp = {"requester": m_.group(1), "kind": kind, "results": results, "scored": n_scored, "cap": a.cap}
        store.put(f"responses/{name}.json", json.dumps(resp).encode())
        last = time.time()
        out.save("serving", {"requests": len(served), "scored": n_scored}, t0)
    out.m["status"] = "ok"
    out.save("summary", {"why": why, "gates": gates, "scored": n_scored}, time.time())
    print("BYTEGRAFT_WIRE_OK", why, flush=True)


if __name__ == "__main__":          # on the instance through bytegraft_entry, which enters the baked venv (bg_launch.sh)
    main()
