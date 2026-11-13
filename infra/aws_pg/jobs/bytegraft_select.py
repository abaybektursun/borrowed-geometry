"""BYTEGRAFT `select_1` (GRAFT step 27): which attention heads to carry from F into `main`, chosen by agents, by black-box search at an
equal number of scored sets, and by rankings, all through one scorer. Two modes of one module.

`--mode serve`: one instance that computes, before any request, the fit items, the caches, the evidence table, the gradient and
direct-effect rankings and the 258 reference sets (scored in process, never requested), then serves scoring requests through files (the
bench's transport, `bytegraft_bench_client`). Three places (review C1): the public store holds only `requests/<requester>--<id>.json`
(a list of sets, each a list of [layer, head]) and `responses/<requester>--<id>.json` (each set's score, share and the requester's
count); the private control prefix, the run's own, holds `out/` (the evidence, the rankings, the references, the metrics, the log of
scored sets) and `stop.json`, which ends the service; a third prefix gets a copy of `evidence.csv` and its README to hand over as files.
Only REGISTERED requesters are served, each with its own budget of scored sets (BUDGETS) (a repeated set counts; an invalid set is answered with the
reason and not counted); any other name is refused and logged in `out/refused.jsonl`. IDLE_S without a request also ends the service.

`--mode final`: free-running strict decodes of named final sets on join_3's 160 published edit items, with the frozen sentences, after
the checks of the scored log (`scored_gates`); `--names` splits it into two jobs, and `--mode combine` (no model) reads both parts.

The carry (`Join.step` with a head set and the row set "deciding", the `LandedHybrid` that heads_1's part 2 and join_1's top-k arms used):
at each body layer the host's o_proj output at the carried rows becomes out + (z_F ∘ E) W_oFᵀ − (z_main ∘ E) W_oMᵀ, E the chosen heads'
columns, z_main that forward's own o_proj input; post_attention_layernorm then runs as usual. With all 256 heads it is the `deciding`
join itself, the same call (known answer 2). The carried rows: `main`'s last prompt row and every later row, among the rows whose byte
span equals a row of F's parse and of S's (`Join.row_set`).

Fit items: dev items of the four word-edit tasks on which `main`, teacher-forced on the gold's tokens, first departs from the gold at
token t (its argmax there is not the gold token), and F, reading the prompt and the gold's bytes before token t on the parse `generate`
builds, writes token t's bytes greedily; none whose sentence is a test item's; FIT_PER_TASK per task in a seeded order.
Score of a set: the mean over the fit items of (the gold token's log-odds at token t with the set carried) − (the same with no head
carried), and the share of fit items where the gold token is the top token. F's and S's parses of each fit item (F's o_proj inputs at
every row) are computed once; each set costs one forward of `main` per fit item.
"""
from __future__ import annotations

import argparse
import collections
import contextlib
import csv
import io
import json
import pathlib
import random
import re
import time

import numpy as np
import torch

from infra.aws_pg.jobs import bytegraft_heads as H
from infra.aws_pg.jobs import bytegraft_jeopardy as Q
from infra.aws_pg.jobs import bytegraft_join as BJ
from infra.aws_pg.jobs import bytegraft_tails as T
from infra.pg import bytegraft_bench_client as BC
from infra.pg import bytegraft_items as BI
from infra.pg import bytegraft_select_client as SC

EDIT = BJ.EDIT_TASKS
FIT_PER_TASK, BUDGET, MAX_SET = 20, 60, 16
BUDGETS = {"agent_a": 60, "agent_b": 60, "random": 60, "surrogate": 60, "script_direct": 60, "script_columns": 60, "greedy": 1048, "script_raw": 60}
REGISTERED = tuple(BUDGETS)                     # the only requesters the store accepts, each with its own budget of scored sets
S2_ARMS, S2_FROM1 = ("script_direct", "script_columns"), ("agent_a", "agent_b", "gradient_top16")   # select_2's scripted arms; from select_1
REF_CHECK = (0, 1, 2, 39, 76, 113, 150, 187, 224, 257)          # select_2: the reference sets re-scored against select_1's stored values
T_ABOVE = "the agents are above a scripted search with the same table"
T_MATCH, T_BELOW = "a scripted search with the same table matches the agents", "a scripted search with the same table is above the agents"
T_JOINED = "agents add something beyond the table"
ROOM_YES, ROOM_NONE = "there was room above the agents", "greedy found no room above the agents"
ROOM_BELOW = "greedy is below the agents: not a reference for the ceiling"
RAW_ABOVE, RAW_MATCH = "the agents are above a script without the attention-change rankings", "a script without them matches the agents"
MIXED = "mixed"
S3_STORED = ("agent_a", "agent_b", "gradient_top16", "script_columns", "script_direct")
IDLE_S, POLL_S = 1200.0, 2.0
SEED = 20261111
REQ = re.compile(r"^([A-Za-z0-9_]+)--[A-Za-z0-9_.-]+$")
PATTERN_TOL = 1e-3
REGIONS = ("operand", "verb_quotes", "sentence", "previous", "first")
ABOVE, BELOW, LEVEL = "agents are above black-box search at equal evaluations", "black-box search is above the agents", "level"
GRAD_ABOVE, GRAD_BELOW = "agents are above the gradient ranking", "the gradient ranking is above the agents"
DIRECT_ABOVE, DIRECT_BELOW = "agents are above the direct-effect ranking", "the direct-effect ranking is above the agents"
FIRST_PART = ("agent_a", "agent_b", "random", "surrogate")              # the final read as two jobs: these, then the rest
DECODED = ("agent_a", "agent_b", "random", "surrogate", "gradient_top16", "direct_top16", "single_top16")
FINAL_NAMES = ("agent_a", "agent_b", "random", "surrogate", "gradient_top16", "direct_top16", "all_256", "none", "single_top16")
README = """# select_1 evidence table: one row per attention head (layer, head) of the 256

Read on the fit items at the last row (the last input row, which predicts the gold token at main's first departure; the carry also acts
at the answer rows before it, this table reads the last row only), for F (the donor, at its row whose byte span equals main's last row)
and for main (the host). Means over the fit items. No column uses any set's score.

- layer, head: the head's body layer (0 to 15) and index (0 to 15).
- F_operand, main_operand: the head's attention weight summed over the rows of the operand word or words named in the instruction, both
  where the instruction names them and where they occur in the sentence.
- F_verb_quotes, main_verb_quotes: summed over the other rows of the instruction line: its verb, quotes and "Answer:".
- F_sentence, main_sentence: summed over the rows of the quoted sentence outside the operand.
- F_previous, main_previous: the weight on the row just before the deciding row.
- F_first, main_first: the weight on the first row (the start token).
  (A row is counted in the first of operand, sentence, verb_quotes that it overlaps. Rows of the few-shot lines and of the answer
  so far are in none of the three; previous and first can overlap them.)
- F_out_norm, main_out_norm: the norm of the head's write (its columns of o_proj times its input) at the deciding row.
- diff_norm: the norm of F's write minus main's.
- direct_effect: F's write minus main's, added to main's attention output and passed through main's post-attention norm (the change the
  carry lands at that row), then main's final-norm gain and unembedding: the gold token's logit minus the mean logit. It leaves out the
  final norm's division by the residual's RMS, so it is a relative logit effect (comparable across heads on one item), not a true one.
- F_items: the fit items whose deciding row has a matching F row (the F columns and the direct effect are means over these).
"""


# ------------------------------------------------------------------------------------------------ fit items
def departure(J, x: dict):
    """`main` teacher-forced on the prompt and the gold's tokens: None when its argmax equals the gold token at every position, else
    (input ids up to token t, token t, the prompt's length with BOS, the gold's bytes before token t, token t's bytes)."""
    tok, tb, O = J.otok, J.to_bytes, J.models["O"]
    ctx, gold = tok.encode(x["context"], add_special_tokens=False), tok.encode(x["gold"], add_special_tokens=False)
    assert b"".join(tb[i] for i in ctx) == x["context"].encode() and b"".join(tb[i] for i in gold) == x["gold"].encode(), x["id"]
    n = 1 + len(ctx)
    with torch.no_grad():
        picks = O(torch.tensor([[tok.bos_token_id] + ctx + gold], device=O.device), use_cache=False).logits[0, n - 1:n - 1 + len(gold)].argmax(-1).tolist()
    t = next((k for k, (p, g) in enumerate(zip(picks, gold)) if p != g), None)
    if t is None:
        return None
    return [tok.bos_token_id] + ctx + gold[:t], gold[t], n, b"".join(tb[i] for i in gold[:t]), tb[gold[t]]


def parse(J, name: str, x: dict, prefix: bytes) -> dict:
    """The donor's parse of the prompt plus `prefix` (the rule `Join.extend` follows, as every join reads its donors)."""
    st = J.start(name, x, False)
    return J.extend(name, st, [b + J.Z.OFFSET for b in prefix], False) if prefix else st


def f_writes(J, x: dict, prefix: bytes, want: bytes) -> tuple:
    """Whether F, on its parse of the prompt plus `prefix`, writes `want` greedily byte by byte (each byte the argmax over its 520 classes,
    its bit the argmax's, as `generate`), and F's parse of the prompt plus `prefix`."""
    st0 = st = parse(J, "F", x, prefix)
    for b in want:
        k = int(J.capture("F", st["x"], st["mask"], st["n_prompt"])[1][-1].argmax())
        if (k - J.Z.BOUNDARY if k >= J.Z.BOUNDARY else k) != b + J.Z.OFFSET:
            return False, st0
        st = J.extend("F", st, [b + J.Z.OFFSET], False)
    return True, st0


def fit_items(J, dev: list, test_units: set) -> tuple:
    """Every dev word-edit item that qualifies (module docstring), then FIT_PER_TASK per task in a seeded order; with the counts."""
    counts, keep = {}, []
    for t in EDIT:
        xs = [x for x in dev if x["task"] == t and x["word_or_sentence"] not in test_units]
        order = random.Random(f"{SEED}:select:{t}").sample(xs, len(xs))
        good = []
        for x in order:
            d = departure(J, x)
            if d is None:
                continue
            ok, st_f = f_writes(J, x, d[3], d[4])
            if ok:
                good.append((x, d, st_f))
        counts[t] = {"candidates": len(xs), "qualify": len(good)}
        for x, (ids, target, n, prefix, _), st_f in good[:FIT_PER_TASK]:
            st_s = parse(J, "S", x, prefix)
            keep.append({"id": x["id"], "task": t, "item": x, "ids": ids, "target": target, "n_prompt": n,
                         "states": {"F": st_f, "S": {"x": st_s["x"], "mask": st_s["mask"]}}})
    return keep, counts


# ------------------------------------------------------------------------------------------------ the scorer
def logodds(row, target: int) -> float:
    row = row.double()
    rest = row.clone()
    rest[target] = -float("inf")
    return float(row[target] - torch.logsumexp(rest, 0))


def read_set(J, fit: list, heads: list) -> tuple:
    """Per fit item, the gold token's log-odds and whether it is the top token, with `heads` carried at the deciding rows."""
    lo, top = [], []
    for it in fit:
        row = J.step(it["ids"], it["states"], "F", heads, rows="deciding", n_prompt=it["n_prompt"])[0]
        lo.append(logodds(row, it["target"]))
        top.append(int(row.argmax()) == it["target"])
    return lo, top


def valid_set(s, allow: bool) -> tuple:
    """(the set as sorted (layer, head) tuples, None), or (None, the reason it is not a set)."""
    if not isinstance(s, list):
        return None, "a set is a list of [layer, head]"
    pairs = [tuple(p) for p in s if isinstance(p, list) and len(p) == 2 and all(isinstance(v, int) and not isinstance(v, bool) and 0 <= v < 16 for v in p)]
    if len(pairs) != len(s) or len(set(pairs)) != len(pairs):
        return None, "each element is [layer, head] with both in 0..15, none twice"
    if len(pairs) > MAX_SET and not allow:
        return None, f"at most {MAX_SET} heads"
    return sorted(pairs), None


class Scorer:
    def __init__(self, J, fit: list, log_path: pathlib.Path):
        self.J, self.fit, self.log_path = J, fit, log_path
        self.base = read_set(J, fit, [])[0]
        self.used = collections.Counter()

    def score(self, heads: list) -> dict:
        lo, top = read_set(self.J, self.fit, heads)
        return {"score": float(np.mean(np.asarray(lo) - np.asarray(self.base))), "share": float(np.mean(top))}

    def request(self, requester: str, name: str, sets: list, internal: bool = False) -> dict:
        """Scores a requester's sets. `internal` (the reference sets, scored in process at start, never from the store) lifts the budget
        and the 16-head limit; every other requester is one of REGISTERED, with its budget in BUDGETS."""
        allow, out = internal, []
        for s in sets:
            heads, why = valid_set(s, allow)
            if why is not None:                         # the requester's input, answered with the reason; nothing is counted
                out.append({"set": s, "error": why})
                continue
            if not allow and self.used[requester] >= BUDGETS[requester]:
                out.append({"set": s, "refused": f"budget of {BUDGETS[requester]} scored sets used"})
                continue
            self.used[requester] += 1
            r = {"set": [list(p) for p in heads], **self.score(heads), "count": self.used[requester]}
            out.append(r)
            with self.log_path.open("a") as fh:
                fh.write(json.dumps({"requester": requester, "request": name, **r}) + "\n")
        return {"requester": requester, "results": out, "used": self.used[requester], "budget": None if allow else BUDGETS[requester]}


# ------------------------------------------------------------------------------------------------ evidence
def regions(x: dict) -> dict:
    """Byte ranges in the prompt of the operand(s) (in the instruction and their whole-word occurrences in the sentence), the sentence
    and the instruction line, from the task's question form."""
    ctx = x["context"]
    start = len(ctx[:ctx.rfind("\n") + 1].encode())
    line = ctx[ctx.rfind("\n") + 1:-len(BI.ANSWER_MARK)]
    q = BI.PUBLISHED[x["task"]][-1]
    pieces, rest, at, slots = q.split("{}"), line, start + len(q.split("{}")[0].encode()), []
    rest = rest[len(pieces[0]):]
    for k, piece in enumerate(pieces[1:]):
        cut = rest.index(piece) if k < len(pieces) - 2 else len(rest) - len(piece)
        slots.append((at, at + len(rest[:cut].encode()), rest[:cut]))
        at += len(rest[:cut].encode()) + len(piece.encode())
        rest = rest[cut + len(piece):]
    *ops, sent = slots
    operand = [(a, b) for a, b, _ in ops]
    for _, _, w in ops:
        for m in re.finditer(rf"(?<!\w){re.escape(w)}(?!\w)", sent[2]):
            operand.append((sent[0] + len(sent[2][:m.start()].encode()), sent[0] + len(sent[2][:m.end()].encode())))
    return {"operand": operand, "sentence": [(sent[0], sent[1])], "line": [(start, len(ctx.encode()))]}


def row_regions(spans: list, reg: dict) -> dict:
    """Per row, the first of operand, sentence, verb_quotes (the instruction line) whose byte ranges it overlaps."""
    hit = lambda s, rs: any(s[0] < b and a < s[1] for a, b in rs)      # noqa: E731
    out = {}
    for r, s in enumerate(spans):
        out[r] = "operand" if hit(s, reg["operand"]) else "sentence" if hit(s, reg["sentence"]) else "verb_quotes" if hit(s, reg["line"]) else None
    return out


def capture_attention(m, run) -> dict:
    """Per body layer, self_attn's input and rotary terms and o_proj's input, from one forward (`run`)."""
    held, hs = collections.defaultdict(dict), []
    for L, layer in enumerate(T.body(m)):
        hs.append(layer.self_attn.register_forward_pre_hook(
            lambda _, args, kwargs, L=L: held[L].update(h=kwargs["hidden_states"].detach(), pe=tuple(t.detach() for t in kwargs["position_embeddings"])),
            with_kwargs=True))
        hs.append(layer.self_attn.o_proj.register_forward_pre_hook(lambda _, args, L=L: held[L].update(o=args[0].detach())))
    try:
        run()
    finally:
        for h in hs:
            h.remove()
    return held


def head_weights(attn, held: dict, row: int, nh: int) -> torch.Tensor:
    """[heads, row + 1]: every head's attention weights at `row`, recomputed in float32 from the forward's own input by the attention's
    code (q_norm and k_norm over the flat projections, the head split, rotary, q kᵀ times head_dim^-0.5, causal softmax), as
    `bytegraft_lib.head_pattern` does for one head; raises when weights · v misses the forward's own head outputs by more than
    PATTERN_TOL of their scale."""
    h = held["h"].float()
    P = h.shape[1]
    with torch.no_grad():
        q, k, v = attn.q_norm(attn.q_proj(h)), attn.k_norm(attn.k_proj(h)), attn.v_proj(h)
        q, k, v = (t.view(1, P, nh, -1).transpose(1, 2)[0] for t in (q, k, v))
        cos, sin = (t.float()[0] for t in held["pe"])
        q, k = q * cos + _rotate_half(q) * sin, k * cos + _rotate_half(k) * sin
        w = torch.softmax(torch.einsum("hrd,hd->hr", k[:, :row + 1], q[:, row]) * float(attn.head_dim) ** -0.5, dim=-1, dtype=torch.float32)
        got = torch.einsum("hr,hrd->hd", w, v[:, :row + 1]).reshape(-1)
        out = held["o"].float()[0, row]
        gap, scale = float((got - out).abs().max()), float(torch.einsum("hr,hrd->hd", w, v[:, :row + 1].abs()).max())
    if gap > PATTERN_TOL * scale:
        raise ValueError(f"recomputed attention weights miss the forward's own head outputs by {gap:.3g} against {PATTERN_TOL} × {scale:.3g}")
    return w


def _rotate_half(t):
    a, b = t.chunk(2, dim=-1)
    return torch.cat((-b, a), dim=-1)


@torch.no_grad()
def evidence(J, fit: list) -> list:
    """The evidence table (README), one row per head."""
    O, F_ = J.models["O"], J.models["F"]
    nl, nh, d = J.geo
    U = BJ.unembed(O).detach().float()
    acc = collections.defaultdict(lambda: torch.zeros(nl, nh, dtype=torch.float64))
    f_items = 0
    for it in fit:
        ids, stf = it["ids"], it["states"]["F"]
        last = len(ids) - 1
        spans_m = H.token_spans(ids, J.to_bytes)
        spans_f = H.patch_spans(stf["mask"])
        fmap = H.row_map(spans_m, spans_f)
        reg = regions(it["item"])
        rm = row_regions(spans_m, reg)
        held_m = capture_attention(O, lambda: O(torch.tensor([ids], device=O.device), use_cache=False))
        fr = fmap.get(last)
        held_f = capture_attention(F_, lambda: J.capture("F", stf["x"], stf["mask"], stf["n_prompt"])) if fr is not None else None
        rf = row_regions(spans_f, reg) if fr is not None else None
        f_items += fr is not None
        for L, layer in enumerate(T.body(O)):
            wm = head_weights(layer.self_attn, held_m[L], last, nh).double()
            for name in REGIONS:
                rows = [r for r in range(last + 1) if rm[r] == name] if name not in ("previous", "first") else ([last - 1] if name == "previous" else [0])
                acc[f"main_{name}"][L] += wm[:, rows].sum(1).cpu() if rows else 0.0
            zm = held_m[L]["o"][0, last].float().view(nh, d)
            Wm = layer.self_attn.o_proj.weight.float().view(-1, nh, d)
            write_m = torch.einsum("ehd,hd->he", Wm, zm)
            acc["main_out_norm"][L] += write_m.norm(dim=1).double().cpu()
            if fr is None:
                continue
            fl = T.body(F_)[L]
            wf = head_weights(fl.self_attn, held_f[L], fr, nh).double()
            for name in REGIONS:
                rows = [r for r in range(fr + 1) if rf[r] == name] if name not in ("previous", "first") else ([fr - 1] if name == "previous" else [0])
                acc[f"F_{name}"][L] += wf[:, rows].sum(1).cpu() if rows else 0.0
            zf = held_f[L]["o"][0, fr].float().view(nh, d)
            write_f = torch.einsum("ehd,hd->he", fl.self_attn.o_proj.weight.float().view(-1, nh, d), zf)
            acc["F_out_norm"][L] += write_f.norm(dim=1).double().cpu()
            delta = write_f - write_m
            acc["diff_norm"][L] += delta.norm(dim=1).double().cpu()
            o_att = write_m.sum(0)
            norm = layer.post_attention_layernorm
            with torch.no_grad():
                landed = norm(o_att[None] + delta) - norm(o_att[None])
                lg = landed @ U.T
            acc["direct_effect"][L] += (lg[:, it["target"]] - lg.mean(1)).double().cpu()
    n_m, rows = len(fit), []
    for L in range(nl):
        for h in range(nh):
            r = {"layer": L, "head": h}
            for k, v in acc.items():
                r[k] = float(v[L, h]) / (n_m if k.startswith("main_") else max(1, f_items))
            r["F_items"] = f_items
            rows.append(r)
    return rows


# ------------------------------------------------------------------------------------------------ gradient
def gradient_scores(J, fit: list) -> torch.Tensor:
    """[layers, heads]: Σ over the fit items and their carried deciding rows of g · (F's head write − main's), g the gradient of the
    gold token's log-odds with respect to main's o_proj output (heads_1's `head_scores`)."""
    O = J.models["O"]
    total = torch.zeros(J.geo[0], J.geo[1], dtype=torch.float64)
    w_f, w_m = J.w["F"], J.w["O"]
    for it in fit:
        ids, states = it["ids"], it["states"]
        spans = H.token_spans(ids, J.to_bytes)
        maps = {n: H.row_map(spans, H.patch_spans(states[n]["mask"])) for n in ("F", "S")}
        shared = sorted(set(maps["F"]) & set(maps["S"]))
        rows = sorted(J.row_set("deciding", shared, it["n_prompt"]))
        placed, carried = H.at_rows(states["F"]["z"], len(ids), {r: maps["F"][r] for r in rows})
        z, out = {}, {}

        def keep(L):
            def fn(_, args, o):
                z[L] = args[0][0].detach()
                o.retain_grad() if o.requires_grad else o.requires_grad_(True)
                out[L] = o
                return o
            return fn
        flags = {n: q.requires_grad for n, q in O.named_parameters()}
        for q in O.parameters():
            q.requires_grad_(False)
        hs = [layer.self_attn.o_proj.register_forward_hook(keep(L)) for L, layer in enumerate(T.body(O))]
        try:
            with torch.enable_grad():
                row = O(torch.tensor([ids], device=O.device), use_cache=False).logits[0, -1].double()
                rest = torch.ones_like(row, dtype=torch.bool)
                rest[it["target"]] = False
                (row[it["target"]] - torch.logsumexp(row[rest], 0)).backward()
        finally:
            for h in hs:
                h.remove()
            for n, q in O.named_parameters():
                q.requires_grad_(flags[n])
        mask = carried.to(z[0].device)[:, None].float()
        total += H.head_scores({L: placed[L] for L in z}, {L: z[L] * mask for L in z}, {L: out[L].grad[0] for L in z}, w_f, w_m, J.geo).double().cpu()
    return total


def top16(scores: torch.Tensor) -> list:
    idx = torch.argsort(scores.flatten(), descending=True)[:16].tolist()
    return sorted([divmod(i, scores.shape[1]) for i in idx])


# ------------------------------------------------------------------------------------------------ the job
def boot(a):
    from infra.aws_pg.jobs.bytegraft_args import write_args
    write_args(a)
    if a.core == "real":
        from infra.pg.diff_harvest import hf_online_setup
        hf_online_setup()
    from infra.aws_pg.jobs.bytegraft_look2 import Out, read_bytes
    from infra.pg import bytegraft_lib as lib
    out = Out(pathlib.Path(a.out), "select")
    out.m["job"] = f"select_{a.mode}"
    work = pathlib.Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    (work / "lib.json").write_text(json.dumps({"core": a.core, "seed": 0, "device": "cuda" if a.core == "real" else "cpu"}))
    lib.boot(str(work / "lib.json"))
    assert not (a.core == "real" and torch.backends.cuda.matmul.allow_tf32), "fp32: TF32 matmuls are on"
    I, M = lib.core.items, lib.core.models
    s = lib.model("S")
    lib.tokenizer(s)
    o = lib.model("O")
    J = BJ.Join(lib, {"S": s, "F": lib.model("F"), "O": o}, M.tokenizer_for("token_1b", o), [(L, h) for L in range(16) for h in range(16)])
    published = {x["id"]: x for x in I.load_set(_get(read_bytes, a.published, work / "published.jsonl"))}
    rows3 = [json.loads(x) for x in read_bytes(a.items_from).decode().splitlines() if x.strip()]
    ids, stored3 = BJ.join2_items(rows3, published, a.per_task)
    assert ids == json.loads(read_bytes(a.ids_from))["steps"]["items"]["ids"], "the items are not join_3's"
    test = [published[i] for i in ids if published[i]["task"] in EDIT]
    return out, work, lib, I, J, read_bytes, published, test, stored3


def _get(read_bytes, src: str, path: pathlib.Path) -> pathlib.Path:
    path.write_bytes(read_bytes(src))
    return path


def serve(a) -> None:
    out, work, lib, I, J, read_bytes, published, test, _ = boot(a)
    dev = I.load_set(_get(read_bytes, a.dev, work / "dev.jsonl"))
    gates, t0 = {}, time.time()

    def stop(why):
        out.m["status"] = "stopped: " + why
        out.save("summary", {"stopped": out.m["status"], "gates": gates}, time.time())
        raise RuntimeError(out.m["status"])
    fit, counts = fit_items(J, dev, {x["word_or_sentence"] for x in test})
    (out.path / "fit_items.json").write_text(json.dumps([{k: it[k] for k in ("id", "task", "target", "n_prompt")} for it in fit], indent=1))
    out.save("fit", {"counts": counts, "fit_items": len(fit), "rule": f"up to {FIT_PER_TASK} per task in a seeded order"}, t0)
    assert fit, "no fit item qualifies"
    if a.from_run:                                   # select_2: the same fit items as select_1's, byte for byte
        gates["6 fit_items.json equals select_1's"] = (out.path / "fit_items.json").read_bytes() == read_bytes(f"{a.from_run}/fit_items.json")
        if not gates["6 fit_items.json equals select_1's"]:
            stop("known answer 6")
    t0 = time.time()
    sc = Scorer(J, fit, out.path / "scored.jsonl")
    allh = J.heads
    lo_all = read_set(J, fit, allh)
    lo_all2 = read_set(J, fit, allh)
    dec = [logodds(J.host(it["ids"], it["states"], "deciding", contextlib.nullcontext(), None, it["n_prompt"])[0], it["target"]) for it in fit]
    gates["1 the scorer returns the same values for the same set twice"] = lo_all == lo_all2
    gates["2 all 256 heads read as the deciding join itself"] = lo_all[0] == dec
    gates["3 no heads score exactly 0"] = sc.score([])["score"] == 0.0
    out.save("known_answers", {"gates": dict(gates)}, t0)
    if not all(gates.values()):
        stop("known answer " + next(k for k, v in gates.items() if not v).split()[0])
    t0 = time.time()
    table = evidence(J, fit)
    buf = io.StringIO()
    wr = csv.DictWriter(buf, fieldnames=list(table[0]))
    wr.writeheader()
    wr.writerows(table)
    (out.path / "evidence.csv").write_text(buf.getvalue())
    (out.path / "evidence_README.md").write_text(README)
    if a.from_run:                                   # select_2: the same evidence table as select_1's, byte for byte
        gates["7 evidence.csv equals select_1's"] = (out.path / "evidence.csv").read_bytes() == read_bytes(f"{a.from_run}/evidence.csv")
        if not gates["7 evidence.csv equals select_1's"]:
            stop("known answer 7")
    grad = gradient_scores(J, fit)
    de = torch.tensor([[r["direct_effect"] for r in table if r["layer"] == L] for L in range(16)], dtype=torch.float64)
    ranks = {"gradient": {"scores": grad.tolist(), "top16": [list(p) for p in top16(grad)]},
             "direct_effect": {"top16": [list(p) for p in top16(de)]}}
    (out.path / "rankings.json").write_text(json.dumps(ranks, indent=1))
    out.save("evidence", {"rows": len(table), "gradient_top16": ranks["gradient"]["top16"], "direct_top16": ranks["direct_effect"]["top16"]}, t0)
    t0 = time.time()
    ref_sets = [[list(p) for p in allh], []] + [[[L, h]] for L in range(16) for h in range(16)]
    if a.from_run:                                   # select_2: select_1's 258 reference scores, ten of them scored again and required equal
        st = json.loads(read_bytes(f"{a.from_run}/references.json"))
        stored = [st["all_256"], st["none"]] + st["singles"]
        again = sc.request("reference", "reference--check", [ref_sets[k] for k in REF_CHECK], internal=True)["results"]
        gates["8 ten reference sets scored again equal select_1's stored scores"] = all(
            g["set"] == stored[k]["set"] and (g["score"], g["share"]) == (stored[k]["score"], stored[k]["share"]) for k, g in zip(REF_CHECK, again))
        if not gates["8 ten reference sets scored again equal select_1's stored scores"]:
            stop("known answer 8")
        ref = {"results": stored}
    else:
        ref = sc.request("reference", "reference--start", ref_sets, internal=True)
    singles = torch.tensor([r["score"] for r in ref["results"][2:]], dtype=torch.float64).view(16, 16)
    ranks["single_head"] = {"top16": [list(p) for p in top16(singles)]}
    (out.path / "rankings.json").write_text(json.dumps(ranks, indent=1))
    (out.path / "references.json").write_text(json.dumps({"all_256": ref["results"][0], "none": ref["results"][1], "singles": ref["results"][2:]}, indent=1))
    out.save("references", {"all_256": ref["results"][0]["score"], "none": ref["results"][1]["score"], "single_top16": ranks["single_head"]["top16"],
                            "seconds_per_set": (time.time() - t0) / (len(REF_CHECK) if a.from_run else len(ref["results"])), "gates": dict(gates)}, t0)
    BUDGETS["greedy"] = a.greedy_budget
    store, control = BC.open_store(a.store, None), BC.open_store(a.control, None)
    ev_store = BC.open_store(a.evidence_to, None)
    for name in ("evidence.csv", "evidence_README.md"):
        ev_store.put(name, (out.path / name).read_bytes())
    served, last, polls = set(), time.time(), 0
    t0 = time.time()
    while True:
        polls += 1
        (out.path / "alive").write_text(f"{polls} {time.time():.1f}\n")
        if any(n == "stop.json" for _, n in control.list("")):
            why = "stopped: stop.json"
            break
        waiting = [n[:-5] for _, n in store.list("requests") if n.endswith(".json") and n[:-5] not in served]
        if not waiting:
            if time.time() - last >= a.idle_s:
                why = f"idle: no request for {a.idle_s} s"
                break
            time.sleep(POLL_S)
            continue
        name = waiting[0]
        served.add(name)
        m = REQ.match(name)
        body = json.loads(store.get(f"requests/{name}.json"))
        if not (m and m.group(1) in REGISTERED and isinstance(body, list)):
            resp = {"requester": m.group(1) if m else None, "refused": f"requests/<requester>--<id>.json from one of {', '.join(REGISTERED)}, holding a list of sets"}
            with (out.path / "refused.jsonl").open("a") as fh:
                fh.write(json.dumps({"request": name, **resp}) + "\n")
        else:
            resp = sc.request(m.group(1), name, body)
        store.put(f"responses/{name}.json", json.dumps(resp).encode())
        last = time.time()
        out.save("serving", {"requests": len(served), "used": dict(sc.used)}, t0)
    out.m["status"] = "ok"
    out.save("summary", {"why": why, "gates": gates, "used": dict(sc.used)}, time.time())
    print("BYTEGRAFT_SELECT_SERVE_OK", why, flush=True)


def ends(d: dict) -> tuple:
    """An interval's (lo, hi) rounded to 9 decimals. Every sentence compares these, so a bootstrap end of 1.7e-18 reads as 0."""
    return round(d["lo"], 9), round(d["hi"], 9)


def three(d: dict, above: str, below: str) -> str:
    lo, hi = ends(d)
    return above if lo > 0 else below if hi < 0 else LEVEL


def scored_gates(sets: dict, log: list) -> tuple:
    """The final read's checks on the service's log of scored sets (W1, C2): only the four registered requesters and reference; none of the
    four above BUDGET; each method's final set among its own scored sets, with random's and surrogate's stated fit_score the logged one.
    Returns (gates, each method's logged fit score)."""
    who = collections.Counter(r["requester"] for r in log)
    own = {n: [r for r in log if r["requester"] == n] for n in FIRST_PART}         # select_1's four searched methods
    hit = {n: next((r for r in own[n] if r["set"] == sorted([list(p) for p in sets[n]["set"]])), None) for n in FIRST_PART}
    gates = {"3 the scored log holds only agent_a, agent_b, random, surrogate and reference": set(who) <= set(REGISTERED) | {"reference"},
             "4 no requester has more than its budget of scored sets": all(who[n] <= BUDGETS[n] for n in REGISTERED),
             "5 each method's final set is one of its own scored sets, random's and surrogate's fit_score the logged score":
                 all(hit[n] is not None for n in FIRST_PART) and all(hit[n] is not None and sets[n]["fit_score"] == hit[n]["score"] for n in ("random", "surrogate"))}
    return gates, {n: hit[n]["score"] if hit[n] else None for n in FIRST_PART}


def sentences(test: list, recs: dict, sets: dict, fit: dict) -> dict:
    """GRAFT step 27's rule on the 160 test items, paired: A (the per-item mean of the two agents) against BB (the better of random and
    surrogate by fit score), against the gradient top 16 and against the direct-effect top 16."""
    dr = BJ.task_draws(test)
    fl = lambda nm, rule: BJ.flags_by(test, recs, nm, rule)      # noqa: E731
    bb = max(("random", "surrogate"), key=lambda n: fit[n])
    res = {}
    for rule in ("strict", "lenient"):
        A = (fl("agent_a", rule) + fl("agent_b", rule)) / 2
        d = {k: BJ.summarize(dr, A - fl(k, rule), list(dr))["mean"] for k in (bb, "gradient_top16", "direct_top16")}
        res[rule] = {"BB": bb, "A_vs_BB": three(d[bb], ABOVE, BELOW), "A_vs_gradient": three(d["gradient_top16"], GRAD_ABOVE, GRAD_BELOW),
                     "A_vs_direct": three(d["direct_top16"], DIRECT_ABOVE, DIRECT_BELOW), "differences": d, "A": BJ.summarize(dr, A, list(dr))["mean"],
                     "accuracy": {n: BJ.summarize(dr, fl(n, rule), list(dr))["mean"] for n in FINAL_NAMES}}
    return res


def report(out, res: dict, sets: dict, fit: dict, gates: dict, recs: dict, test: list) -> None:
    for n in FINAL_NAMES:
        print(f"[select final] {n}: test strict {res['strict']['accuracy'][n]['mean']:.3f}, lenient {res['lenient']['accuracy'][n]['mean']:.3f}; "
              f"fit score {fit.get(n)}; set {json.dumps(sets[n]['set']) if n != 'all_256' else 'all 256'}", flush=True)
    r = res["strict"]
    print(f"[select final] {r['A_vs_BB']} (A − {r['BB']}: {json.dumps(r['differences'][r['BB']])}); {r['A_vs_gradient']} "
          f"({json.dumps(r['differences']['gradient_top16'])}); {r['A_vs_direct']} ({json.dumps(r['differences']['direct_top16'])}); "
          f"lenient: {res['lenient']['A_vs_BB']}", flush=True)
    out.save("results", {"select": res, "sets": sets, "fit_scores": fit, "counts": BJ.diff_counts(test, recs, [n for n in FINAL_NAMES if n != "none"], "none")}, time.time())
    out.m["status"] = "ok"
    out.save("summary", {"sentences": {k: res["strict"][k] for k in ("A_vs_BB", "A_vs_gradient", "A_vs_direct")}, "gates": gates}, time.time())


def final_inputs(a, read_bytes, test: list, stored3: dict) -> tuple:
    """The sets, the scored-log gates and fit scores, and the stored rows all_256 and none are read from."""
    sets = json.loads(read_bytes(a.final_sets))
    assert set(sets) == set(FINAL_NAMES), f"the final sets are {FINAL_NAMES}: {sorted(sets)}"
    log = [json.loads(x) for x in read_bytes(a.scored_from).decode().splitlines() if x.strip()]
    gates, fit = scored_gates(sets, log)
    j4 = {r["id"]: r for r in (json.loads(x) for x in read_bytes(a.join4_from).decode().splitlines() if x.strip()) if r["condition"] == "deciding"}
    recs = {"all_256": {x["id"]: j4[x["id"]] for x in test}, "none": {x["id"]: stored3[(x["id"], "O")] for x in test}}
    return sets, gates, fit, j4, recs


def final(a) -> None:
    out, work, lib, I, J, read_bytes, published, test, stored3 = boot(a)
    sets, gates, fit, j4, recs = final_inputs(a, read_bytes, test, stored3)
    names = a.names.split(",") if a.names else list(DECODED)
    assert set(names) <= set(DECODED) and len(set(names)) == len(names), names
    t0 = time.time()

    def stop(why):
        out.m["status"] = "stopped: " + why
        out.save("summary", {"stopped": out.m["status"], "gates": gates}, time.time())
        raise RuntimeError(out.m["status"])
    out.save("scored_log", {"gates": dict(gates), "fit_scores": fit}, t0)
    if not all(gates.values()):
        stop("known answer " + next(k for k, v in gates.items() if not v).split()[0])
    dec = [BJ.strictify(x, lib.core.score) for x in test]
    for name, v in sets.items():
        heads, why = (J.heads, None) if name == "all_256" else valid_set(v["set"], False)
        assert why is None, (name, why)
        BJ.ROWS[f"sel_{name}"], J.sets[f"sel_{name}"] = "deciding", heads
    by_t = collections.defaultdict(list)
    for x in dec:
        by_t[x["task"]].append(x)
    ka = [x for t in sorted(by_t) for x in by_t[t][:5]]
    BJ.decode_against(J, ka, j4, "sel_all_256", "1 all 256 heads reproduce join_4's deciding texts", out, stop, gates, near=True)
    BJ.decode_against(J, ka, {x["id"]: stored3[(x["id"], "O")] for x in ka}, "sel_none", "2 no heads reproduce main alone's stored texts", out, stop, gates)
    out.save("known_answers", {"gates": dict(gates)}, t0)
    t0 = time.time()
    keep = lambda r: {k: v for k, v in r.items() if k not in ("states", "logits")}      # noqa: E731
    for n_, x in enumerate(dec):
        for name in names:
            recs.setdefault(name, {})[x["id"]] = keep(J.decode(x, f"sel_{name}"))
            J.memo.clear()
        BJ.write_decodes(out, {nm: {x["id"]: recs[nm][x["id"]]} for nm in names}, names, "main")
        out.save("progress", {"items_done": n_ + 1, "of": len(dec)}, t0)
    fit = {**fit, **{n: sets[n].get("fit_score") for n in FINAL_NAMES if n not in fit}}
    if set(names) == set(DECODED):
        report(out, sentences(test, recs, sets, fit), sets, fit, gates, recs, test)
    else:
        out.m["status"] = "ok"
        out.save("summary", {"part": names, "gates": gates, "note": "one part of the final read: --mode combine reads both parts' decodes"}, time.time())
    print("BYTEGRAFT_SELECT_FINAL_OK", flush=True)


def combine(a) -> None:
    """The final read's sentences from two part jobs' decodes (no model): every decoded set on every test item, the scored-log gates read
    again, the two parts' known answers read from their metrics."""
    from infra.aws_pg.jobs.bytegraft_look2 import Out, read_bytes
    from infra.pg import bytegraft_items as items
    out = Out(pathlib.Path(a.out), "select")
    out.m["job"] = "select_combine"
    work = pathlib.Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    published = {x["id"]: x for x in items.load_set(_get(read_bytes, a.published, work / "published.jsonl"))}
    ids, stored3 = BJ.join2_items([json.loads(x) for x in read_bytes(a.items_from).decode().splitlines() if x.strip()], published, a.per_task)
    assert ids == json.loads(read_bytes(a.ids_from))["steps"]["items"]["ids"], "the items are not join_3's"
    test = [published[i] for i in ids if published[i]["task"] in EDIT]
    sets, gates, fit, _, recs = final_inputs(a, read_bytes, test, stored3)
    for part in a.parts.split(","):
        m = json.loads(read_bytes(part.rsplit("/", 1)[0] + "/metrics.json"))
        assert m["status"] == "ok" and all(m["steps"]["summary"]["gates"].values()) and len(m["steps"]["summary"]["gates"]) == 5, (part, m["status"])
        for r in (json.loads(x) for x in read_bytes(part).decode().splitlines() if x.strip()):
            recs.setdefault(r["condition"], {})[r["id"]] = r
    assert set(recs) == set(FINAL_NAMES) and all(set(v) == {x["id"] for x in test} for v in recs.values()), {k: len(v) for k, v in recs.items()}
    assert all(gates.values()), gates
    fit = {**fit, **{n: sets[n].get("fit_score") for n in FINAL_NAMES if n not in fit}}
    report(out, sentences(test, recs, sets, fit), sets, fit, gates, recs, test)
    print("BYTEGRAFT_SELECT_COMBINE_OK", flush=True)


def t_word(d: dict) -> str:
    lo, hi = ends(d)
    return T_ABOVE if lo > 0 else T_BELOW if hi < 0 else T_MATCH


def overlap(x: list, y: list) -> int:
    return len({tuple(p) for p in x} & {tuple(p) for p in y})


def final2(a) -> None:
    """select_2's read (GRAFT step 28). On the 160 test items: script_direct and script_columns decoded; agent_a, agent_b, gradient_top16
    from select_1's stored rows (10, 11: re-decoded on 5 items per task they reproduce them, near-tie rule), none and all_256 from join_3's
    and join_4's. On pair_1's 80 fresh edit items: agent_a, agent_b, gradient_top16 and the two scripted arms decoded; none from pair_1's
    stored main-alone rows (12: re-decoded on 5 items per task). Checks first: 9, the agents' and the gradient set are select_1's final
    sets; 3 to 5 on select_2's scored log for the scripted arms. S, the better scripted arm by fit score; A, the per-item mean of the agents."""
    out, work, lib, I, J, read_bytes, published, test, stored3 = boot(a)
    sets, s1 = json.loads(read_bytes(a.final_sets)), json.loads(read_bytes(a.select1_sets))
    assert set(S2_ARMS + S2_FROM1) <= set(sets), sorted(sets)
    log = [json.loads(x) for x in read_bytes(a.scored_from).decode().splitlines() if x.strip()]
    who = collections.Counter(r["requester"] for r in log)
    hit = {n: next((r for r in log if r["requester"] == n and r["set"] == sorted([list(p) for p in sets[n]["set"]])), None) for n in S2_ARMS}
    gates = {"9 agent_a, agent_b and gradient_top16 are select_1's final sets": all(sets[n]["set"] == s1[n]["set"] for n in S2_FROM1),
             "3 the scored log holds only registered requesters and reference": set(who) <= set(REGISTERED) | {"reference"},
             "4 no requester has more than its budget of scored sets": all(who[n] <= BUDGETS[n] for n in REGISTERED),
             "5 each scripted final set is one of its own scored sets, with the logged fit score":
                 all(hit[n] is not None and hit[n]["score"] == sets[n]["fit_score"] for n in S2_ARMS)}
    t0 = time.time()

    def stop(why):
        out.m["status"] = "stopped: " + why
        out.save("summary", {"stopped": out.m["status"], "gates": gates}, time.time())
        raise RuntimeError(out.m["status"])
    out.save("checks", {"gates": dict(gates)}, t0)
    if not all(gates.values()):
        stop("known answer " + next(k for k, v in gates.items() if not v).split()[0])
    s1rows = collections.defaultdict(dict)
    for path in a.select1_decodes.split(","):
        for r in (json.loads(x) for x in read_bytes(path).decode().splitlines() if x.strip()):
            s1rows[r["condition"]][r["id"]] = r
    j4 = {r["id"]: r for r in (json.loads(x) for x in read_bytes(a.join4_from).decode().splitlines() if x.strip()) if r["condition"] == "deciding"}
    recs_t = {**{n: {x["id"]: s1rows[n][x["id"]] for x in test} for n in S2_FROM1}, "all_256": {x["id"]: j4[x["id"]] for x in test},
              "none": {x["id"]: stored3[(x["id"], "O")] for x in test}}
    fresh_ids = [i for i in json.loads(read_bytes(a.fresh_from))["steps"]["items"]["ids"] if published.get(i, {}).get("task") in EDIT]
    fresh = [published[i] for i in fresh_ids]
    p1 = {r["id"]: r for r in (json.loads(x) for x in read_bytes(a.pair1_decodes).decode().splitlines() if x.strip()) if r["condition"] == "O"}
    assert not {x["id"] for x in fresh} & {x["id"] for x in test} and {x["id"] for x in fresh} <= set(p1), "the fresh items are not apart from the test items with pair_1's rows"
    recs_f = {"none": {x["id"]: p1[x["id"]] for x in fresh}}
    for name in S2_ARMS + S2_FROM1 + ("none",):
        heads, why = valid_set(sets[name]["set"] if name != "none" else [], False)
        assert why is None, (name, why)
        BJ.ROWS[f"sel_{name}"], J.sets[f"sel_{name}"] = "deciding", heads
    dec_t, dec_f = [BJ.strictify(x, lib.core.score) for x in test], [BJ.strictify(x, lib.core.score) for x in fresh]

    def five(xs):
        by = collections.defaultdict(list)
        for x in xs:
            by[x["task"]].append(x)
        return [x for t in sorted(by) for x in by[t][:5]]
    BJ.decode_against(J, five(dec_t), recs_t["agent_a"], "sel_agent_a", "10 agent_a reproduces select_1's stored texts", out, stop, gates, near=True)
    BJ.decode_against(J, five(dec_t), recs_t["gradient_top16"], "sel_gradient_top16", "11 gradient_top16 reproduces select_1's stored texts", out, stop, gates, near=True)
    BJ.decode_against(J, five(dec_f), recs_f["none"], "sel_none", "12 main alone reproduces pair_1's stored texts on the fresh items", out, stop, gates)
    out.save("known_answers", {"gates": dict(gates)}, t0)
    keep = lambda r: {k: v for k, v in r.items() if k not in ("states", "logits")}      # noqa: E731
    t0 = time.time()
    plan = [(x, S2_ARMS, recs_t, "test") for x in dec_t] + [(x, S2_ARMS + S2_FROM1, recs_f, "fresh") for x in dec_f]
    for n_, (x, names, dst, which) in enumerate(plan):
        for name in names:
            dst.setdefault(name, {})[x["id"]] = keep(J.decode(x, f"sel_{name}"))
            J.memo.clear()
        BJ.write_decodes(out, {nm: {x["id"]: dst[nm][x["id"]]} for nm in names}, names, "main", {"set": which})
        out.save("progress", {"items_done": n_ + 1, "of": len(plan)}, t0)
    fit = {**{n: sets[n]["fit_score"] for n in S2_ARMS}, **{n: s1[n].get("fit_score") for n in S2_FROM1}}
    best = max(S2_ARMS, key=lambda n: fit[n])
    res = {}
    for rule in ("strict", "lenient"):
        res[rule] = {}
        for which, xs, rr in (("test", test, recs_t), ("fresh", fresh, recs_f)):
            dr = BJ.task_draws(xs)
            fl = lambda nm: BJ.flags_by(xs, rr, nm, rule)      # noqa: E731,B023
            A = (fl("agent_a") + fl("agent_b")) / 2
            d = BJ.summarize(dr, A - fl(best), list(dr))["mean"]
            res[rule][which] = {"S": best, "A_vs_S": t_word(d), "difference": d, "A": BJ.summarize(dr, A, list(dr))["mean"],
                                "accuracy": {n: BJ.summarize(dr, fl(n), list(dr))["mean"] for n in rr},
                                "right": {n: {t: int(sum(rr[n][x["id"]]["correct"] for x in xs if x["task"] == t)) for t in EDIT} for n in rr}}
            if which == "fresh":
                g = BJ.summarize(dr, A - fl("gradient_top16"), list(dr))["mean"]
                res[rule][which].update(A_vs_gradient=three(g, GRAD_ABOVE, GRAD_BELOW), gradient_difference=g)
        both = (res[rule]["test"]["A_vs_S"], res[rule]["fresh"]["A_vs_S"])
        res[rule]["joined"] = T_JOINED if both == (T_ABOVE, T_ABOVE) else f"test: {both[0]}; fresh: {both[1]}"
    ov = {n: {m: overlap(sets[n]["set"], sets[m]["set"]) for m in S2_FROM1} for n in S2_ARMS}
    for n in S2_ARMS + S2_FROM1 + ("none", "all_256"):
        acc = lambda w: res["strict"][w]["accuracy"].get(n, {}).get("mean")      # noqa: E731,B023
        print(f"[select2] {n}: fit score {fit.get(n)}; test {acc('test')}; fresh {acc('fresh')}; right per task, test "
              f"{json.dumps(res['strict']['test']['right'].get(n))}, fresh {json.dumps(res['strict']['fresh']['right'].get(n))}", flush=True)
    for n in S2_ARMS:
        print(f"[select2] {n} final set {json.dumps(sets[n]['set'])}; heads in common with agent_a {ov[n]['agent_a']}, agent_b {ov[n]['agent_b']}, "
              f"gradient_top16 {ov[n]['gradient_top16']}", flush=True)
    r = res["strict"]
    print(f"[select2] {r['joined']} (S = {best}; test: {r['test']['A_vs_S']}, A − S {json.dumps(r['test']['difference'])}; fresh: {r['fresh']['A_vs_S']}, "
          f"A − S {json.dumps(r['fresh']['difference'])}; fresh, A against the gradient top 16: {r['fresh']['A_vs_gradient']} "
          f"{json.dumps(r['fresh']['gradient_difference'])}; lenient: {res['lenient']['joined']})", flush=True)
    out.save("results", {"select2": res, "sets": sets, "fit_scores": fit, "overlap": ov}, time.time())
    out.m["status"] = "ok"
    out.save("summary", {"sentences": {"joined": r["joined"], "test": r["test"]["A_vs_S"], "fresh": r["fresh"]["A_vs_S"],
                                       "fresh_vs_gradient": r["fresh"]["A_vs_gradient"]}, "gates": gates}, time.time())
    print("BYTEGRAFT_SELECT_FINAL2_OK", flush=True)


def room_word(d_test: dict, d_fresh: dict) -> str:
    """select_3's room sentence from (greedy − A) on both item sets (review W1): above 0 on both, room; holding 0 on both, no room found;
    below 0 on both, greedy is not a reference for the ceiling; else mixed."""
    (lt, ht), (lf, hf) = ends(d_test), ends(d_fresh)
    if lt > 0 and lf > 0:
        return ROOM_YES
    if lt <= 0 <= ht and lf <= 0 <= hf:
        return ROOM_NONE
    return ROOM_BELOW if ht < 0 and hf < 0 else MIXED


def raw_word(d_test: dict, d_fresh: dict) -> str:
    """select_3's raw-script sentence from (A − script_raw) on both item sets."""
    (lt, ht), (lf, hf) = ends(d_test), ends(d_fresh)
    if lt > 0 and lf > 0:
        return RAW_ABOVE
    return RAW_MATCH if lt <= 0 <= ht and lf <= 0 <= hf else MIXED


def greedy_path(log: list) -> list:
    """greedy's path read back from the scored log: at step k (1 to 16) the logged sets of k heads, each its step k − 1 set plus one head;
    the kept one has the highest fit score, ties to the lower (layer, head) added. [{"step", "added", "set", "score", "scored"}]."""
    prev, path = [], []
    rows = [r for r in log if r["requester"] == "greedy"]
    for k in range(1, 17):
        step = [r for r in rows if len(r["set"]) == k]
        assert step and all({tuple(p) for p in prev} <= {tuple(p) for p in r["set"]} for r in step), f"greedy's step {k} does not extend step {k - 1}"
        added = lambda r: next(p for p in r["set"] if p not in prev)      # noqa: E731,B023
        best = max(step, key=lambda r: (r["score"], tuple(-v for v in added(r))))
        path.append({"step": k, "added": added(best), "set": best["set"], "score": best["score"], "scored": len(step)})
        prev = best["set"]
    return path


def final3(a) -> None:
    """select_3's read (GRAFT step 29). greedy's and script_raw's final sets decoded on the 160 test items and on pair_1's 80 fresh edit
    items; the rest read from stored rows: on the test items agent_a, agent_b, gradient_top16 (select_1's parts), script_columns and
    script_direct (select_2's read), none and all_256 (join_3, join_4); on the fresh items those five (select_2's read) and none (pair_1).
    Known answers 10, re-decoded agent_b on the test items, and 12, re-decoded script_columns on the fresh items (5 per task, near-tie
    rule). Checks first: 3 (only greedy, script_raw, reference), 4 (greedy's count from its pool, script_raw's budget), 14 greedy's step 1 is select_1's best single head with its stored score, 15 its final
    set is the shortest best-scoring prefix of its path rebuilt from the log, with that step's logged score, 16 script_raw's final
    set among its own with the logged fit score. Whether greedy's kept score fell at any step is printed, not a stop (a fall needs no
    defect: every step-k set has k heads, and all of them can score below the step k − 1 set)."""
    out, work, lib, I, J, read_bytes, published, test, stored3 = boot(a)
    sets, s1, s2 = (json.loads(read_bytes(x)) for x in (a.final_sets, a.select1_sets, a.select2_sets))
    log = [json.loads(x) for x in read_bytes(a.scored_from).decode().splitlines() if x.strip()]
    refs = json.loads(read_bytes(a.references_from))["singles"]
    who = collections.Counter(r["requester"] for r in log)
    path = greedy_path(log)
    falls = [q["step"] for k, q in enumerate(path) if k and q["score"] < path[k - 1]["score"]]
    prefix = path[max(range(len(path)), key=lambda k: (path[k]["score"], -k))]      # the shortest prefix with the highest fit score (review C2)
    pool, added = SC.greedy_pool(refs, [s1[n]["set"] for n in S2_FROM1] + [s2[n]["set"] for n in S2_ARMS])
    want = SC.greedy_count(len(pool))
    best1 = max(refs, key=lambda r: (r["score"], tuple(-v for v in r["set"][0])))
    raw_hit = next((r for r in log if r["requester"] == "script_raw" and r["set"] == sorted([list(p) for p in sets["script_raw"]["set"]])), None)
    gates = {"3 the scored log holds only greedy, script_raw and reference": set(who) <= {"greedy", "script_raw", "reference"},
             "4 greedy's logged sets equal the count its pool gives, its step-1 heads are that pool, script_raw within its budget":
                 who["greedy"] == want and {tuple(r["set"][0]) for r in log if r["requester"] == "greedy" and len(r["set"]) == 1} == {tuple(p) for p in pool}
                 and who["script_raw"] <= BUDGETS["script_raw"],
             "14 greedy's step 1 is select_1's best single head, with its stored score": path[0]["set"] == best1["set"] and path[0]["score"] == best1["score"],
             "15 greedy's final set is the shortest best-scoring prefix of its path, with that step's logged score":
                 sorted([list(p) for p in sets["greedy"]["set"]]) == prefix["set"] and sets["greedy"]["fit_score"] == prefix["score"],
             "16 script_raw's final set is one of its own scored sets, with the logged fit score": raw_hit is not None and raw_hit["score"] == sets["script_raw"]["fit_score"]}
    t0 = time.time()

    def stop(why):
        out.m["status"] = "stopped: " + why
        out.save("summary", {"stopped": out.m["status"], "gates": gates}, time.time())
        raise RuntimeError(out.m["status"])
    out.save("checks", {"gates": dict(gates), "greedy_path": path, "greedy_falls": falls, "greedy_prefix_steps": prefix["step"],
                        "greedy_pool": len(pool), "greedy_pool_added": added, "greedy_count": want}, t0)
    if not all(gates.values()):
        stop("known answer " + next(k for k, v in gates.items() if not v).split()[0])
    rows1, rows2 = collections.defaultdict(dict), collections.defaultdict(dict)
    for path_ in a.select1_decodes.split(","):
        for r in (json.loads(x) for x in read_bytes(path_).decode().splitlines() if x.strip()):
            rows1[r["condition"]][r["id"]] = r
    for r in (json.loads(x) for x in read_bytes(a.select2_decodes).decode().splitlines() if x.strip()):
        rows2[(r["set"], r["condition"])][r["id"]] = r
    j4 = {r["id"]: r for r in (json.loads(x) for x in read_bytes(a.join4_from).decode().splitlines() if x.strip()) if r["condition"] == "deciding"}
    fresh_ids = [i for i in json.loads(read_bytes(a.fresh_from))["steps"]["items"]["ids"] if published.get(i, {}).get("task") in EDIT]
    fresh = [published[i] for i in fresh_ids]
    p1 = {r["id"]: r for r in (json.loads(x) for x in read_bytes(a.pair1_decodes).decode().splitlines() if x.strip()) if r["condition"] == "O"}
    recs_t = {**{n: {x["id"]: rows1[n][x["id"]] for x in test} for n in S2_FROM1}, **{n: {x["id"]: rows2[("test", n)][x["id"]] for x in test} for n in S2_ARMS},
              "none": {x["id"]: stored3[(x["id"], "O")] for x in test}, "all_256": {x["id"]: j4[x["id"]] for x in test}}
    recs_f = {**{n: {x["id"]: rows2[("fresh", n)][x["id"]] for x in fresh} for n in S3_STORED}, "none": {x["id"]: p1[x["id"]] for x in fresh}}
    all_sets = {**{n: s1[n] for n in S2_FROM1}, **{n: s2[n] for n in S2_ARMS}, "greedy": sets["greedy"], "script_raw": sets["script_raw"]}
    for name in ("greedy", "script_raw", "agent_b", "script_columns"):
        heads, why = valid_set(all_sets[name]["set"], False)
        assert why is None, (name, why)
        BJ.ROWS[f"sel_{name}"], J.sets[f"sel_{name}"] = "deciding", heads
    dec_t, dec_f = [BJ.strictify(x, lib.core.score) for x in test], [BJ.strictify(x, lib.core.score) for x in fresh]

    def five(xs):
        by = collections.defaultdict(list)
        for x in xs:
            by[x["task"]].append(x)
        return [x for t in sorted(by) for x in by[t][:5]]
    BJ.decode_against(J, five(dec_t), recs_t["agent_b"], "sel_agent_b", "10 agent_b reproduces select_1's stored texts", out, stop, gates, near=True)
    BJ.decode_against(J, five(dec_f), recs_f["script_columns"], "sel_script_columns", "12 script_columns reproduces select_2's stored texts on the fresh items",
                      out, stop, gates, near=True)
    out.save("known_answers", {"gates": dict(gates)}, t0)
    keep = lambda r: {k: v for k, v in r.items() if k not in ("states", "logits")}      # noqa: E731
    t0 = time.time()
    plan = [(x, recs_t, "test") for x in dec_t] + [(x, recs_f, "fresh") for x in dec_f]
    for n_, (x, dst, which) in enumerate(plan):
        for name in ("greedy", "script_raw"):
            dst.setdefault(name, {})[x["id"]] = keep(J.decode(x, f"sel_{name}"))
            J.memo.clear()
        BJ.write_decodes(out, {nm: {x["id"]: dst[nm][x["id"]]} for nm in ("greedy", "script_raw")}, ["greedy", "script_raw"], "main", {"set": which})
        out.save("progress", {"items_done": n_ + 1, "of": len(plan)}, t0)
    fit = {n: all_sets[n].get("fit_score") for n in all_sets}
    res = {}
    for rule in ("strict", "lenient"):
        d, res[rule] = {}, {}
        for which, xs, rr in (("test", test, recs_t), ("fresh", fresh, recs_f)):
            dr = BJ.task_draws(xs)
            fl = lambda nm: BJ.flags_by(xs, rr, nm, rule)      # noqa: E731,B023
            A = (fl("agent_a") + fl("agent_b")) / 2
            d[which] = {"greedy_minus_A": BJ.summarize(dr, fl("greedy") - A, list(dr))["mean"], "A_minus_raw": BJ.summarize(dr, A - fl("script_raw"), list(dr))["mean"]}
            res[rule][which] = {**d[which], "A": BJ.summarize(dr, A, list(dr))["mean"], "accuracy": {n: BJ.summarize(dr, fl(n), list(dr))["mean"] for n in rr},
                                "right": {n: {t: int(sum(rr[n][x["id"]]["correct"] for x in xs if x["task"] == t)) for t in EDIT} for n in rr}}
        res[rule]["room"] = room_word(d["test"]["greedy_minus_A"], d["fresh"]["greedy_minus_A"])
        res[rule]["raw"] = raw_word(d["test"]["A_minus_raw"], d["fresh"]["A_minus_raw"])
    ov = {m: overlap(sets["greedy"]["set"], all_sets[m]["set"]) for m in ("agent_a", "agent_b", "gradient_top16", "script_columns")}
    for n in list(all_sets) + ["none", "all_256"]:
        acc = lambda w: res["strict"][w]["accuracy"].get(n, {}).get("mean")      # noqa: E731,B023
        print(f"[select3] {n}: fit score {fit.get(n)}; test {acc('test')}; fresh {acc('fresh')}; right per task, test {json.dumps(res['strict']['test']['right'].get(n))}, "
              f"fresh {json.dumps(res['strict']['fresh']['right'].get(n))}", flush=True)
    print("[select3] greedy's path: " + "; ".join(f"{q['step']}: +{q['added']} {q['score']:.4f}" for q in path)
          + (f"; the kept score fell at steps {falls}" if falls else "; the kept score never fell")
          + f"; final set the best prefix, {prefix['step']} heads, fit score {prefix['score']:.4f}", flush=True)
    print(f"[select3] greedy's set {json.dumps(sets['greedy']['set'])}; heads in common with agent_a {ov['agent_a']}, agent_b {ov['agent_b']}, "
          f"gradient_top16 {ov['gradient_top16']}, script_columns {ov['script_columns']}", flush=True)
    r = res["strict"]
    print(f"[select3] room: {r['room']} (greedy − A, test {json.dumps(r['test']['greedy_minus_A'])}, fresh {json.dumps(r['fresh']['greedy_minus_A'])}); raw script: "
          f"{r['raw']} (A − script_raw, test {json.dumps(r['test']['A_minus_raw'])}, fresh {json.dumps(r['fresh']['A_minus_raw'])}); lenient: {res['lenient']['room']}; "
          f"{res['lenient']['raw']}", flush=True)
    out.save("results", {"select3": res, "sets": all_sets, "fit_scores": fit, "overlap": ov, "greedy_path": path, "greedy_falls": falls,
                         "greedy_prefix_steps": prefix["step"]}, time.time())
    out.m["status"] = "ok"
    out.save("summary", {"sentences": {"room": r["room"], "raw": r["raw"]}, "gates": gates}, time.time())
    print("BYTEGRAFT_SELECT_FINAL3_OK", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=("serve", "final", "combine", "final2", "final3"), required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--work", default="/work/select")
    ap.add_argument("--core", default="real")
    ap.add_argument("--dev")
    ap.add_argument("--published", required=True)
    ap.add_argument("--items-from", required=True, help="join_3's decodes.jsonl (the 160 edit items; main alone's stored rows)")
    ap.add_argument("--ids-from", required=True, help="join_3's metrics.json (its item ids, asserted)")
    ap.add_argument("--per-task", type=int, default=40)
    ap.add_argument("--store", help="serve: the public prefix (or local folder): requests/ and responses/ only")
    ap.add_argument("--control", help="serve: the private prefix where stop.json is read (the run's own prefix)")
    ap.add_argument("--evidence-to", help="serve: a third prefix that gets evidence.csv and evidence_README.md, to hand over as files")
    ap.add_argument("--idle-s", type=float, default=IDLE_S)
    ap.add_argument("--greedy-budget", type=int, default=BUDGETS["greedy"], help="serve: greedy's budget, the count its pool gives (1,048 for 73 heads)")
    ap.add_argument("--final-sets", help="final, combine: a JSON of the named final sets {name: {set, fit_score}}")
    ap.add_argument("--scored-from", help="final, combine: the service's out/scored.jsonl")
    ap.add_argument("--join4-from", help="final, combine: join_4's decodes.jsonl (all 256 heads)")
    ap.add_argument("--names", help="final: the sets this job decodes (default all seven; two jobs split them)")
    ap.add_argument("--parts", help="combine: the two part jobs' decodes.jsonl, comma-separated")
    ap.add_argument("--from-run", help="serve (select_2): select_1's out/ prefix (fit_items.json, evidence.csv, references.json, known answers 6 to 8)")
    ap.add_argument("--select1-sets", help="final2: select_1's final-sets JSON (agent_a, agent_b, gradient_top16, known answer 9)")
    ap.add_argument("--select1-decodes", help="final2: select_1's final read decodes.jsonl, one or two comma-separated (its stored rows)")
    ap.add_argument("--fresh-from", help="final2: pair_1's metrics.json (its fresh items)")
    ap.add_argument("--pair1-decodes", help="final2, final3: pair_1's decodes.jsonl (main alone on the fresh items, known answer 12)")
    ap.add_argument("--select2-sets", help="final3: select_2's final-sets JSON (script_columns, script_direct)")
    ap.add_argument("--select2-decodes", help="final3: select_2's read decodes.jsonl (its stored rows on both item sets)")
    ap.add_argument("--references-from", help="final3: select_1's references.json (the single-head scores, known answer 14)")
    a = ap.parse_args()
    need = {"serve": ("store", "control", "evidence_to", "dev"), "final": ("final_sets", "scored_from", "join4_from"),
            "combine": ("final_sets", "scored_from", "join4_from", "parts"),
            "final2": ("final_sets", "scored_from", "join4_from", "select1_sets", "select1_decodes", "fresh_from", "pair1_decodes"),
            "final3": ("final_sets", "scored_from", "join4_from", "select1_sets", "select1_decodes", "select2_sets", "select2_decodes", "fresh_from",
                       "pair1_decodes", "references_from")}[a.mode]
    assert all(getattr(a, k) for k in need), f"--mode {a.mode} takes {need}"
    {"serve": serve, "final": final, "combine": combine, "final2": final2, "final3": final3}[a.mode](a)


if __name__ == "__main__":          # on the instance through bytegraft_entry, which enters the baked venv (bg_launch.sh)
    main()
