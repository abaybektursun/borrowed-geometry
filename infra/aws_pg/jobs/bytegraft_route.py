"""BYTEGRAFT `route_1`: F's attention weights apart from F's values, on `main`, all 256 heads, at the deciding rows of every decoding step
(the replace form's rows and loop). For head h at a deciding row q the head's output is W_O[:, h] · Σ_k A_h[q, k] · v_h[k]; each part
from F or from main:
- `rjoin` (positive control) F's weights and values with F's o_proj; `join` is the stored replace-form join (the same quantity);
- `rnone` (identity pair) main's weights and values with main's o_proj; `none` is main alone;
- `w_only` F's weights over main's values with main's o_proj; `v_only` main's weights over F's values with F's o_proj;
- `w_other` `w_only` with F's weights from another item of the same task (join_3's pairs; diff_2a's on the fresh items).
The result replaces main's o_proj output at the deciding row, before main's post-attention norm, where the replace form writes.

Weights are recomputed in float32 from each forward's own attention input (q_norm and k_norm over the flat projections, the head split,
rotary, q kᵀ times head_dim^-0.5, causal softmax), as `bytegraft_select.head_weights`. F's rows and main's rows are matched by byte span;
a key row with no exact partner is mapped by its last byte (`key_map`): an F row's weight goes to the main row whose span holds the F
row's last byte; for `v_only` a main row takes the value of the F row that holds its last byte. A deciding row with no F partner keeps
main's own output, as in the replace form. For `w_other` the other item's last-line rows are compared counted from the end (`Join.align`).
"""
from __future__ import annotations

import argparse
import collections
import json
import pathlib
import time

import numpy as np
import torch

from infra.aws_pg.jobs import bytegraft_heads as H
from infra.aws_pg.jobs import bytegraft_join as BJ
from infra.aws_pg.jobs import bytegraft_select as SEL
from infra.aws_pg.jobs import bytegraft_tails as T

EDIT = BJ.EDIT_TASKS
CELLS = ("rjoin", "rnone", "w_only", "v_only", "w_other")
TOL = SEL.PATTERN_TOL
KA_PER_TASK = 5
R_REACH, R_NOTHING, R_PART = "re-routing alone reaches the join", "re-routing alone gives nothing", "re-routing alone gives part of the join's gain"
V_REACH, V_NOTHING, V_PART = "F's values alone reach the join", "F's values alone give nothing", "F's values alone give part of the join's gain"
SAME_OTHER = "and the same from another item's weights"
# Join.decode accepts an other item only for conditions whose DIFFS mode ends in "other"; RouteJoin.host takes w_other before any DIFFS
# dispatch, so this entry only lets decode pass the other item through.
BJ.DIFFS["w_other"] = (None, "all", "route_other")


# ------------------------------------------------------------------------------------------------ the arithmetic
def rotate_half(t):
    a, b = t.chunk(2, dim=-1)
    return torch.cat((-b, a), dim=-1)


def qkv(attn, h, pe, nh: int, defect=None) -> tuple:
    """[heads, rows, dim] q, k, v of one attention layer from its input h [rows, width] and rotary terms, by the layer's own modules."""
    P = h.shape[0]
    q, k, v = attn.q_norm(attn.q_proj(h)), attn.k_norm(attn.k_proj(h)), attn.v_proj(h)
    q, k, v = (t.view(P, nh, -1).transpose(0, 1) for t in (q, k, v))
    if defect != "no_rotary":
        cos, sin = pe
        q, k = q * cos + rotate_half(q) * sin, k * cos + rotate_half(k) * sin
    if defect == "shift_keys":
        k = torch.roll(k, 1, dims=1)
    return q, k, v


def weights(q, k, row: int, d: int):
    """[heads, row + 1]: the causal softmax of q[row] · k[: row + 1] times d^-0.5."""
    return torch.softmax(torch.einsum("hrd,hd->hr", k[:, :row + 1], q[:, row]) * float(d) ** -0.5, dim=-1, dtype=torch.float32)


def holder(spans: list, byte: int):
    return next((r for r, (a, b) in enumerate(spans) if a <= byte < b), None)


def key_map(src: list, dst: list, n: int, shift=None) -> tuple:
    """For source rows 0 to n − 1: the destination row with the same byte span, else the one holding the source span's last byte (a span
    in the last line of another item shifted by `shift` = (template, n_src, n_dst) to be compared counted from the end; a byte with no
    holder goes to the row holding the destination's last template byte). Returns (rows, how many were mapped by the last byte)."""
    where, out, moved = {s: r for r, s in enumerate(dst)}, [], 0
    for a, b in src[:n]:
        if shift is not None and a >= shift[0]:
            a, b = a - shift[1] + shift[2], b - shift[1] + shift[2]
        if (a, b) in where:
            out.append(where[(a, b)])
            continue
        moved += 1
        r = holder(dst, max(a, b - 1)) if b > a else None
        out.append(r if r is not None else (holder(dst, shift[0] - 1) if shift is not None else 0))
    return out, moved


class Route:
    """Hooks on main for one forward: a forward pre-hook on each layer's self_attn keeps its input and rotary terms; a forward hook on its
    o_proj replaces the output at the deciding rows with the cell's head outputs. `f_rows`: deciding host row -> F row; `f2h`, `h2f`: key
    maps; `fa`: F's per-layer attention input; `fz`: F's o_proj inputs (the positive control's reference). Records the largest gap of the
    identity (rnone, against main's own output) and of the positive control (rjoin, against F's own o_proj input), and the largest
    departure of a weight row's sum from 1."""

    def __init__(self, O, F_, cell: str, f_rows: dict, f2h: list, h2f: list, fa: dict, fz: dict, defect=None):
        self.O, self.F, self.cell, self.f_rows, self.f2h, self.h2f, self.fa, self.fz, self.defect = O, F_, cell, f_rows, f2h, h2f, fa, fz, defect
        self.held, self.handles, self.gap, self.sum_dev, self.calls = {}, [], 0.0, 0.0, 0

    def __enter__(self):
        for L, layer in enumerate(T.body(self.O)):
            self.handles.append(layer.self_attn.register_forward_pre_hook(
                lambda m, a, kw, L=L: self.held.__setitem__(L, (kw["hidden_states"][0], tuple(t[0] for t in kw["position_embeddings"]))), with_kwargs=True))
            self.handles.append(layer.self_attn.o_proj.register_forward_hook(lambda m, a, o, L=L: self.put(L, a[0], o)))
        return self

    def __exit__(self, *exc):
        for h_ in self.handles:
            h_.remove()

    def put(self, L: int, z_own, out):
        self.calls += 1
        if not self.f_rows:
            return out
        am, af = T.body(self.O)[L].self_attn, T.body(self.F)[L].self_attn
        d = am.head_dim
        nh = z_own.shape[-1] // d                       # o_proj's input is every head's output side by side (no GQA in these models)
        h, pe = self.held[L]
        qm, km, vm = qkv(am, h.float(), pe, nh, self.defect)
        fh, fpe = self.fa[L]
        qf, kf, vf = qkv(af, fh.float(), fpe, nh)
        new = out.clone()
        for q, qF in self.f_rows.items():
            if self.cell in ("rnone", "v_only"):
                A = weights(qm, km, q, d)
                vals = vm[:, :q + 1] if self.cell == "rnone" and self.defect != "swap_values" else vf[:, [self.h2f[k] for k in range(q + 1)]]
            else:
                A = weights(qf, kf, qF, d)
                if self.cell == "rjoin":
                    vals = vf[:, :qF + 1]
                else:                                       # F's weights moved onto main's key rows, over main's values
                    P = torch.zeros(qF + 1, q + 1, device=A.device)
                    assert all(self.f2h[j] <= q for j in range(qF + 1)), (q, qF, self.f2h[:qF + 1])
                    P[torch.arange(qF + 1), torch.tensor(self.f2h[:qF + 1])] = 1.0
                    A, vals = A @ P, vm[:, :q + 1]
            self.sum_dev = max(self.sum_dev, float((A.sum(-1) - 1).abs().max()))
            z = torch.einsum("hk,hkd->hd", A, vals).reshape(-1)
            W = (am if self.cell in ("rnone", "w_only", "w_other") else af).o_proj.weight.float()
            o = z @ W.T
            if self.cell == "rnone":
                self.gap = max(self.gap, float((o - out[0, q].float()).abs().max()) / max(float(out[0, q].abs().max()), 1e-12))
            if self.cell == "rjoin":
                ref = self.fz[L][qF].float()
                self.gap = max(self.gap, float((z - ref).abs().max()) / max(float(ref.abs().max()), 1e-12))
            new[0, q] = o.to(out.dtype)
        return new


class RouteJoin(BJ.Join):
    """`Join` whose F parses also keep each layer's attention input and rotary terms (`capture`, `extend`), and whose host step runs the
    route cells (`host`)."""
    defect = None

    def capture(self, name: str, x, mask, n_prompt: int):
        if name != "F":
            return super().capture(name, x, mask, n_prompt)
        held = {}
        hs = [layer.self_attn.register_forward_pre_hook(
            lambda m, a, kw, L=L: held.__setitem__(L, (kw["hidden_states"][0].detach(), tuple(t[0].detach() for t in kw["position_embeddings"]))), with_kwargs=True)
            for L, layer in enumerate(T.body(self.models["F"]))]
        r = super().capture(name, x, mask, n_prompt)
        for h_ in hs:
            h_.remove()
        self.attn_last = held
        return r

    def extend(self, name: str, state: dict, new: list, keep: bool) -> dict:
        out = super().extend(name, state, new, keep)
        if name == "F" and "attn" not in out:
            out["attn"] = self.attn_last          # the capture of this parse's last forward; a memoized state already holds its own
        return out

    def host(self, ids: list, states: dict, kind: str, write, template=None, n_prompt=None) -> tuple:
        if kind not in CELLS:
            return super().host(ids, states, kind, write, template, n_prompt)
        O, F_ = self.models["O"], self.models["F"]
        spans = H.token_spans(ids, self.to_bytes)
        fsp, ssp = H.patch_spans(states["F"]["mask"]), H.patch_spans(states["S"]["mask"])
        n_d = states["F"]["x"].shape[1] - 1
        maps = {"F": H.row_map(spans, fsp) if template is None else self.align(spans, fsp, template, spans[-1][1], n_d),
                "S": H.row_map(spans, ssp) if template is None else self.align(spans, ssp, template, spans[-1][1], states["S"]["x"].shape[1] - 1)}
        shared = sorted(set(maps["F"]) & set(maps["S"]))
        rows = sorted(self.row_set("deciding", shared, n_prompt))
        f_rows = {q: maps["F"][q] for q in rows}
        shift = None if template is None else (template, n_d, spans[-1][1])
        top_f = max(f_rows.values(), default=-1) + 1
        f2h, moved_f = key_map(fsp, spans, top_f, shift)
        h2f, moved_h = key_map(spans, fsp, len(ids)) if template is None else ([0] * len(ids), 0)
        r = Route(O, F_, kind, f_rows, f2h, h2f, states["F"]["attn"], states["F"]["z"], self.defect)
        with r, torch.no_grad():
            logits = O(torch.tensor([ids], device=O.device), use_cache=False).logits[0, -1]
        assert r.calls == len(T.body(O)), r.calls
        self.forwards["O"] += 1
        self.last_record = {"rows": rows, "gap": r.gap, "sum_dev": r.sum_dev, "f_keys_moved": moved_f, "h_keys_moved": moved_h if kind == "v_only" else 0}
        return logits, len(shared) / len(ids), len(ids) - 1 in shared


# ------------------------------------------------------------------------------------------------ sentences
def route_word(d1t: dict, d1f: dict, d2t: dict, d2f: dict, words: tuple) -> str:
    """d1 = cell − none, d2 = join − cell, on the test and the fresh items; interval ends compared after `SEL.ends` (9 decimals)."""
    reach, nothing, part = words
    lo = lambda d: SEL.ends(d)[0]      # noqa: E731
    if lo(d2t) <= 0 and lo(d2f) <= 0:
        return reach
    if lo(d1t) <= 0 and lo(d1f) <= 0:
        return nothing
    if min(lo(d1t), lo(d1f), lo(d2t), lo(d2f)) > 0:
        return part
    return SEL.MIXED


def sums_to_one(largest_departure: float) -> bool:
    """Known answer 3's rule: every recomputed weight row sums to 1 within 1e-5."""
    return largest_departure <= 1e-5


def holds0(d: dict) -> bool:
    lo, hi = SEL.ends(d)
    return lo <= 0 <= hi


# ------------------------------------------------------------------------------------------------ the job
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k, kw in (("--out", {"required": True}), ("--work", {"default": "/work/route"}), ("--core", {"default": "real"}), ("--published", {"required": True}),
                  ("--items-from", {"required": True}), ("--ids-from", {"required": True}), ("--per-task", {"type": int, "default": 40}),
                  ("--join4-from", {"required": True}), ("--fresh-from", {"required": True}), ("--pair1-decodes", {"required": True})):
        ap.add_argument(k, **kw)
    a = ap.parse_args()
    a.mode = "route"
    from infra.aws_pg.jobs.bytegraft_args import write_args
    write_args(a)
    if a.core == "real":
        from infra.pg.diff_harvest import hf_online_setup
        hf_online_setup()
    from infra.aws_pg.jobs.bytegraft_look2 import Out, read_bytes
    from infra.pg import bytegraft_lib as lib
    out = Out(pathlib.Path(a.out), "route")
    out.m["job"] = "route_1"
    work = pathlib.Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    (work / "lib.json").write_text(json.dumps({"core": a.core, "seed": 0, "device": "cuda" if a.core == "real" else "cpu"}))
    lib.boot(str(work / "lib.json"))
    assert not (a.core == "real" and torch.backends.cuda.matmul.allow_tf32), "fp32: TF32 matmuls are on"
    I, M, Z = lib.core.items, lib.core.models, lib.core.score
    s = lib.model("S")
    lib.tokenizer(s)
    o = lib.model("O")
    J = RouteJoin(lib, {"S": s, "F": lib.model("F"), "O": o}, M.tokenizer_for("token_1b", o), [(L, h) for L in range(16) for h in range(16)])
    for c in CELLS:
        J.sets[c] = J.heads
    (work / "published.jsonl").write_bytes(read_bytes(a.published))
    published = {x["id"]: x for x in I.load_set(work / "published.jsonl")}
    ids, stored3 = BJ.join2_items([json.loads(x) for x in read_bytes(a.items_from).decode().splitlines() if x.strip()], published, a.per_task)
    m3 = json.loads(read_bytes(a.ids_from))["steps"]["items"]
    assert ids == m3["ids"], "the items are not join_3's"
    test = [published[i] for i in ids if published[i]["task"] in EDIT]
    fresh = [published[i] for i in json.loads(read_bytes(a.fresh_from))["steps"]["items"]["ids"] if published.get(i, {}).get("task") in EDIT]
    others = {**{x["id"]: published[m3["others"][x["id"]]["id"]] for x in test},
              **{i: published[v["id"]] for i, v in BJ.pick_others(fresh, {}, published, Z.YES_NO).items()}}
    j4 = {r["id"]: r for r in (json.loads(x) for x in read_bytes(a.join4_from).decode().splitlines() if x.strip()) if r["condition"] == "deciding"}
    p1 = {r["id"]: r for r in (json.loads(x) for x in read_bytes(a.pair1_decodes).decode().splitlines() if x.strip()) if r["condition"] == "O"}
    sets = {"test": test, "fresh": fresh}
    gates, t0 = {"4 every item's other item is another item of its task": all(others[x["id"]]["id"] != x["id"] and others[x["id"]]["task"] == x["task"]
                                                                              for x in test + fresh)}, time.time()

    def stop(why):
        out.m["status"] = "stopped: " + why
        out.save("summary", {"stopped": out.m["status"], "gates": gates}, time.time())
        raise RuntimeError(out.m["status"])
    if not all(gates.values()):
        stop("known answer 4")
    dec = {k: [BJ.strictify(x, Z) for x in v] for k, v in sets.items()}
    keep = lambda r: {k: v for k, v in r.items() if k not in ("states", "logits")}      # noqa: E731

    def five(xs):
        by = collections.defaultdict(list)
        for x in xs:
            by[x["task"]].append(x)
        return [x for t in sorted(by) for x in by[t][:KA_PER_TASK]]
    ka = five(dec["test"])
    recs_ka = {}
    for cell, stored, k, near in (("rnone", {x["id"]: stored3[(x["id"], "O")] for x in ka}, "1 main's weights and values through the route path reproduce main alone", True),
                                  ("rjoin", j4, "2 F's weights and values through the route path reproduce the stored join", True)):
        recs_ka[cell] = BJ.decode_against(J, ka, stored, cell, k + "'s texts", out, stop, gates, near=near)
        gap = max(s_["gap"] for r in recs_ka[cell].values() for s_ in r["steps"])
        gates[f"{k[0]} {cell}'s recomputed output within {TOL} of the forward's own at every step"] = gap <= TOL
        out.save(f"known_answer_{k[0]}", {"gate": k, "cell": cell, "largest_gap": gap, "items": len(ka), "passed": gap <= TOL}, t0)
        if gap > TOL:
            stop(f"known answer {k[0]}")
    sum_dev = max(s_["sum_dev"] for v in recs_ka.values() for r in v.values() for s_ in r["steps"])
    gates["3 recomputed weights sum to 1 at every deciding row"] = sums_to_one(sum_dev)
    out.save("known_answer_3", {"largest_departure_from_1": sum_dev, "passed": sums_to_one(sum_dev)}, t0)
    if not sums_to_one(sum_dev):
        stop("known answer 3")
    recs = {"test": {"none": {x["id"]: stored3[(x["id"], "O")] for x in test}, "join": {x["id"]: j4[x["id"]] for x in test}},
            "fresh": {"none": {x["id"]: p1[x["id"]] for x in fresh}}}
    plan = [(x, "test", ("w_only", "v_only", "w_other")) for x in dec["test"]] + [(x, "fresh", ("w_only", "v_only", "w_other", "deciding")) for x in dec["fresh"]]
    t0, moved = time.time(), collections.defaultdict(list)
    for n_, (x, which, cells) in enumerate(plan):
        for c in cells:
            r = keep(J.decode(x, c, other=others[x["id"]] if c == "w_other" else None))
            recs[which].setdefault("join" if c == "deciding" else c, {})[x["id"]] = r
            if c in ("w_only", "v_only"):
                moved[(which, c)].append((x["id"], sum(s_["f_keys_moved"] + s_["h_keys_moved"] for s_ in r["steps"])))
            J.memo.clear()
        BJ.write_decodes(out, {("join" if c == "deciding" else c): {x["id"]: recs[which]["join" if c == "deciding" else c][x["id"]]} for c in cells},
                         ["join" if c == "deciding" else c for c in cells], "main", {"set": which})
        out.save("progress", {"items_done": n_ + 1, "of": len(plan)}, t0)
    clean = {w: [x for x in sets[w] if all(m == 0 for (i, m) in moved[(w, "w_only")] + moved[(w, "v_only")] if i == x["id"])] for w in sets}
    res = {}
    for scope, xs_of in (("all", sets), ("no_unmatched_row", clean)):
        res[scope] = {}
        for rule in ("strict", "lenient"):
            d = {}
            for w in sets:
                xs, rr = xs_of[w], recs[w]
                dr = BJ.task_draws(xs)
                fl = lambda c: BJ.flags_by(xs, rr, c, rule)      # noqa: E731,B023
                sm = lambda v: BJ.summarize(dr, v, list(dr))["mean"]      # noqa: E731,B023
                d[w] = {"w1": sm(fl("w_only") - fl("none")), "w2": sm(fl("join") - fl("w_only")), "v1": sm(fl("v_only") - fl("none")),
                        "v2": sm(fl("join") - fl("v_only")), "control": sm(fl("w_only") - fl("w_other")),
                        "interaction": sm(fl("join") - fl("w_only") - fl("v_only") + fl("none")),
                        "accuracy": {c: sm(fl(c)) for c in ("join", "none", "w_only", "v_only", "w_other")},
                        "right": {c: {t: int(sum(rr[c][x["id"]]["correct"] for x in xs if x["task"] == t)) for t in EDIT} for c in ("join", "none", "w_only", "v_only", "w_other")},
                        "items": len(xs)}
            rs = route_word(d["test"]["w1"], d["fresh"]["w1"], d["test"]["w2"], d["fresh"]["w2"], (R_REACH, R_NOTHING, R_PART))
            if holds0(d["test"]["control"]) and holds0(d["fresh"]["control"]):
                rs += ", " + SAME_OTHER
            vs = route_word(d["test"]["v1"], d["fresh"]["v1"], d["test"]["v2"], d["fresh"]["v2"], (V_REACH, V_NOTHING, V_PART))
            res[scope][rule] = {"re_routing": rs, "values": vs, **d}
    affected = {w: sum(1 for x in sets[w] if x not in clean[w]) for w in sets}
    for scope in res:
        r = res[scope]["strict"]
        print(f"[route {scope}] {r['re_routing']}; {r['values']} (lenient: {res[scope]['lenient']['re_routing']}; {res[scope]['lenient']['values']})", flush=True)
        for w in sets:
            q = r[w]
            print(f"[route {scope} {w}] items {q['items']}; accuracy {json.dumps({c: round(v['mean'], 3) for c, v in q['accuracy'].items()})}; "
                  f"w_only − none {json.dumps(q['w1'])}; join − w_only {json.dumps(q['w2'])}; v_only − none {json.dumps(q['v1'])}; join − v_only {json.dumps(q['v2'])}; "
                  f"w_only − w_other {json.dumps(q['control'])}; interaction {json.dumps(q['interaction'])}; right {json.dumps(q['right'])}", flush=True)
    print(f"[route] items with a key row mapped by its last byte: {json.dumps(affected)} of {json.dumps({w: len(v) for w, v in sets.items()})}", flush=True)
    after = max(s_["sum_dev"] for w in sets for c in ("w_only", "w_other") for r in recs[w][c].values() for s_ in r["steps"])
    print(f"[route] F's weights moved onto main's rows sum to 1 within {after:.2e} at every deciding row (no weight is dropped by the mapping)", flush=True)
    out.save("results", {"route": res, "affected_items": affected, "moved_keys": {f"{w} {c}": v for (w, c), v in moved.items()}, "weights_sum_after_mapping": after}, time.time())
    out.m["status"] = "ok"
    out.save("summary", {"sentences": {k: res["all"]["strict"][k] for k in ("re_routing", "values")}, "gates": gates}, time.time())
    print("BYTEGRAFT_ROUTE_OK", flush=True)


if __name__ == "__main__":          # on the instance through bytegraft_entry, which enters the baked venv (bg_launch.sh)
    main()
