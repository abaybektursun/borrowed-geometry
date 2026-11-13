"""BYTEGRAFT `pointer_2` dry run (`bytegraft_pointer2.py`): its known answers and registered failing inputs on fakes. No weights, no GPU,
no network, tiny tensors only.

    PYTHONPATH=. <python> -m infra.aws_pg.jobs.bytegraft_dryrun_pointer2 --out <dir>

The fakes extend `bytegraft_dryrun_core`'s pointer fakes, imported and not edited (`PointerBolmo`, `PointerToken`, `PointerLayer`, the
rows' noise and codes): rows `p2_embed` carry a word's code at the row of its last byte and the operand's code on the operand's rows;
the body layer `mark` (`MarkLayer`) writes one planted coordinate, the state, at each word's last row: the BOS row's reference plus 1
when the word's code equals the operand's, else the reference; the readout (`p2_answer`) edits every sentence word whose last row's
state exceeds the reference by more than 0.5. So the edit reads one coordinate of each word's row, and setting it at a third word's row
and clearing it at w1's must move the edit. `reads_state=False`: the readout edits the operand word whatever the rows say. `jitter`:
each `generate` draws a new reference, so rows written back from another run move every word's state against it (A1's failing input).
Prints BYTEGRAFT_DRYRUN_POINTER2_OK.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import shutil
import subprocess
import sys
from types import SimpleNamespace

import torch
from infra.aws_pg.jobs import bytegraft_dryfolder as DRY
import torch.nn as nn

from infra.aws_pg.jobs import bytegraft_pointer as P
from infra.aws_pg.jobs import bytegraft_pointer2 as R
from infra.aws_pg.jobs.bytegraft_dryrun_core import (COUNT, N_BODY_LAYERS, P_H, P_TOL, PointerBolmo, PointerLayer, PointerToken, check,
                                                     p_code, p_ends, p_layout, p_noise, p_rotation, raises)
from infra.pg import bytegraft_fit as B
from infra.pg import bytegraft_items as I
from infra.pg import bytegraft_models as M
from infra.pg import bytegraft_score as Z

C_STATE, C_CODE, C_OP, C_OPCODE = 0, 1, 2, 3     # the planted coordinates: the state, a word's code, the operand flag, the operand's code
P2_MARK = 6                                      # the body layer whose output first holds the state
MODULE = "infra.aws_pg.jobs.bytegraft_dryrun_pointer2"
SENTENCES = "8"


# ------------------------------------------------------------------------------------------------ fakes
def p2_embed(text: str, a: int, b: int, lay: dict, ref: float) -> torch.Tensor:
    """A prompt row's canonical vector: noise from its bytes; on the operand's rows the operand flag and the operand's code; on the row
    holding a sentence word's last byte that word's code; on BOS the reference at the state coordinate."""
    c = p_noise(text[a:b].encode())
    o0, o1 = lay["operand"]
    if a < o1 and b > o0:
        c[C_OP], c[C_OPCODE] = 1.0, p_code(text[o0:o1])
    for w0, w in lay["words"]:
        if a < w0 + len(w) <= b:
            c[C_CODE] = p_code(w)
    if a == b == 0:
        c[C_STATE] = ref
    return c


def p2_answer(text: str, spans: list, final: torch.Tensor, q: torch.Tensor, mt, md, reads_state: bool) -> str:
    """The task's rule applied to every sentence word whose last row's state, less BOS's reference, exceeds 0.5 (none: the sentence as
    given); with `reads_state` False, to the operand word."""
    lay, c = p_layout(text), final @ q
    if reads_state:
        edited = []
        for w0, w in lay["words"]:
            r = next(r for r, (a, b) in enumerate(spans) if a < w0 + len(w) <= b)
            if float(c[r, C_STATE] - c[0, C_STATE]) > 0.5 and w not in edited:
                edited.append(w)
    else:
        edited = [text[slice(*lay["operand"])]]
    s = lay["inputs"][-1]
    for w in edited:
        inputs = list(lay["inputs"])
        inputs[lay["t"]], inputs[-1] = w, s
        s = I.word_label(lay["task"], inputs, mt, md)
    return " " + s


class MarkLayer(PointerLayer):
    """`PointerLayer`'s noise mixing (its weights drawn the same way, so S's and O's bodies stay equal); as the marker, at each row with a
    word code, the state set to BOS's reference plus 1 when the code equals the mean operand code of the operand rows so far, else to
    the reference. Cached as `PointerLayer`."""

    def __init__(self, gen: torch.Generator, q: torch.Tensor, marker: bool):
        super().__init__(gen, q, False)
        self.marker = marker

    def forward(self, h):
        c = h @ self.q
        c = torch.cat([c[..., :4], c[..., 4:] + 0.05 * torch.tanh(c[..., 4:] @ self.w)], dim=-1)
        if self.marker:
            full = c if self.cache is None else torch.cat([self.cache, c], dim=1)
            if self.cache is not None:
                self.cache = full
            op = full[0, :, C_OP] > 0.5
            if bool(op.any()):
                code, ref = full[0, op, C_OPCODE].mean(), full[0, 0, C_STATE]
                hit = ((c[0, :, C_CODE] - code).abs() < P_TOL).float()
                c = c.clone()
                c[0, :, C_STATE] = torch.where(c[0, :, C_CODE] != 0, ref + hit, c[0, :, C_STATE])
        return c @ self.q.T


def mark_layers(q: torch.Tensor, mark: int) -> nn.ModuleList:
    gen = torch.Generator().manual_seed(7)
    return nn.ModuleList(MarkLayer(gen, q, i == mark) for i in range(N_BODY_LAYERS))


class P2Bolmo(PointerBolmo):
    """`PointerBolmo` (Bolmo's `generate` contract, patches from `p_ends` with long words split, cached) with `p2_embed`, `MarkLayer`
    and `p2_answer`."""

    def __init__(self, q: torch.Tensor, mark: int = P2_MARK, reads_state: bool = True, jitter: bool = False):
        super().__init__(q)
        self.model.layers = mark_layers(q, mark)
        self.reads_state, self.ref_jitter, self.ref = reads_state, jitter, 0.0

    def generate(self, inputs, **kw):
        self.ref = 5.0 * float(torch.rand(1)) if self.ref_jitter else 0.0
        return super().generate(inputs, **kw)

    def step_logits(self, prompt: list, folded: list, step: int):
        """`PointerBolmo.step_logits` with this fake's rows and readout."""
        x = torch.tensor([prompt])
        z = self.model.prefill_boundary_prediction_forward(x, expanded_input_ids=x)[0, :len(prompt) - 1].tolist()
        ends = [t for t, b in enumerate(z + [k >= Z.BOUNDARY for k in self.classes[len(prompt) - 1:]]) if b]
        text = bytes(i - Z.OFFSET for i in prompt[1:]).decode("latin-1")
        full = bytes(i - Z.OFFSET for i in (prompt[:-2] + folded)[1:])
        spans = [(0, 0)] + list(zip(ends, ends[1:]))
        lo = self.done
        if len(spans) > lo:
            lay = p_layout(text)
            rows = [p2_embed(text, a, b, lay, self.ref) if b <= len(text) else p_noise(full[a:b]) for a, b in spans[lo:]]
            h = (torch.stack(rows) @ self.q.T).unsqueeze(0)
            for layer in self.model.layers:
                h = layer(h)
            self.final.update({lo + i: h[0, i] for i in range(h.shape[1])})
            self.done = len(spans)
        s = torch.full((1, Z.VOCAB), -20.0)
        if step == 0:
            s[0, prompt[-1]], s[0, prompt[-1] + Z.BOUNDARY] = 5.0, 10.0
            return s
        if self.answer is None:
            n = sum(b <= len(text) for _, b in spans)
            self.answer = p2_answer(text, spans[:n], torch.stack([self.final[r] for r in range(n)]), self.q, *self.moses, self.reads_state)
        out = (self.answer + ' "').encode() + b"x" * 64
        s[0, out[step - 1] + Z.OFFSET + (Z.BOUNDARY if out[step] == ord(" ") else 0)] = 20.0
        return s


class P2Token(PointerToken):
    """`PointerToken` (HF `generate` contract, rows from `PointerTokenTok`) with `p2_embed`, `MarkLayer` and `p2_answer`."""

    def __init__(self, q: torch.Tensor, mark: int = P2_MARK, reads_state: bool = True):
        super().__init__(q)
        self.model.layers = mark_layers(q, mark)
        self.reads_state = reads_state

    @torch.no_grad()
    def generate(self, x, attention_mask=None, max_new_tokens=None, do_sample=False, pad_token_id=None, stopping_criteria=None):
        ids = x[0].tolist()
        assert ids[0] == self.tok.bos_token_id and do_sample is False
        parts = [self.tok.bytes_of[i] for i in ids[1:]]
        text = b"".join(parts).decode("latin-1")
        ends = [sum(len(p) for p in parts[:k + 1]) for k in range(len(parts))]
        spans = [(0, 0)] + list(zip([0] + ends[:-1], ends))
        for layer in self.model.layers:
            layer.cache = torch.zeros(1, 0, P_H)
        lay = p_layout(text)
        final = self.body(torch.stack([p2_embed(text, a, b, lay, 0.0) for a, b in spans]))
        new = self.tok.encode(p2_answer(text, spans, final, self.q, *self.moses, self.reads_state) + ' "' + "x" * 64)
        for step in range(max_new_tokens):
            ids.append(new[step])
            self.body(p_noise(self.tok.bytes_of[new[step]]).unsqueeze(0))
            if stopping_criteria[0](torch.tensor([ids]), None).item():
                break
        return torch.tensor([ids])


def p2_core(o_rotated: bool = False, s_jitter: bool = False, f_ignores: bool = False):
    """S, F (patch fakes) and O (token fake), same coordinates unless `o_rotated`. `s_jitter`: S draws a new reference per run.
    `f_ignores`: F's readout ignores the state; F and S write it from layer 2 on, so S's rows carry it at F's p* (point 5)."""
    models = SimpleNamespace(**{k: v for k, v in vars(M).items() if not k.startswith("__")})
    eye = torch.eye(P_H)
    mark = 2 if f_ignores else P2_MARK

    def load(key: str, device: str = "cpu", dtype=torch.float32):
        if key == "token_1b":
            return P2Token(p_rotation() if o_rotated else eye).to(device)
        if key == "final_1b":
            return P2Bolmo(eye, mark=mark, reads_state=not f_ignores).to(device)
        return P2Bolmo(eye, mark=mark, jitter=s_jitter).to(device)
    models.load = load
    models.tokenizer_for = lambda key, model: model.tok if key == "token_1b" else model.model.tokenizer
    return SimpleNamespace(models=models, items=I, score=Z, fit=B, free_gpu_gb=lambda: 40.0, free_gpu=lambda: None)


def core_same():
    return p2_core()


def core_gates():
    return p2_core(s_jitter=True)


def core_other():
    return p2_core(o_rotated=True, f_ignores=True)


def boot(tmp: pathlib.Path, core: str, items: list):
    """A fresh helper library booted on one of this file's cores (`bytegraft_dryrun_core.boot_lib`'s steps)."""
    import importlib
    from infra.pg import bytegraft_lib as lib
    lib = importlib.reload(lib)
    root = tmp / f"items_{core}"
    (root / "scratch").mkdir(parents=True)
    I.write_set(root / "dev.jsonl", items)
    M.Patch().write(root / "start")
    cfg = {"dev": str(root / "dev.jsonl"), "probe": str(root / "dev.jsonl"), "core": f"{MODULE}:{core}", "seed": 0, "device": "cpu",
           "outbox": str(root / "outbox"), "scratch": str(root / "scratch"), "start_patch": str(root / "start")}
    (root / "lib.json").write_text(json.dumps(cfg))
    lib.boot(str(root / "lib.json"))
    return lib


# ------------------------------------------------------------------------------------------------ tests without a model
def test_helpers():
    mt, md = I.moses()
    dev = I.load_smoke(25)
    prompts, pairs, _ = P.build_pairs(I, dev, P.TASKS, 25, mt, md)
    half = R.split(prompts, pairs)
    sentence = {pr["id"]: prompts[pr["base"]]["word_or_sentence"] for pr in pairs}
    fit = [pr["id"] for pr in pairs if half[sentence[pr["id"]]] == "fit"]
    test = [pr["id"] for pr in pairs if half[sentence[pr["id"]]] == "test"]
    multi = {s for s in sentence.values() if len({pr["task"] for pr in pairs if sentence[pr["id"]] == s}) > 1}
    check("split: every sentence in one half, both halves used, some sentences in more than one task", fit and test and multi
          and set(half) == set(sentence.values()) and abs(sum(v == "fit" for v in half.values()) - len(half) / 2) <= 0.5)
    R.disjoint(fit, test, sentence)
    raises("disjoint: fit and test pairs that share a sentence stop the job (registered failing input)", ValueError,
           lambda: R.disjoint(fit + test[:1], test, sentence))
    raises("same_pairs: pairs built from fewer sentences than pointer_1's stop the job (registered failing input)", ValueError,
           lambda: R.same_pairs(*P.build_pairs(I, dev, P.TASKS, 10, mt, md)[:2], json.loads(json.dumps({"prompts": prompts, "pairs": pairs}))))
    R.same_pairs(prompts, pairs, json.loads(json.dumps({"prompts": prompts, "pairs": pairs})))

    ok, n = True, 0
    for pr in pairs:
        inputs = P.inputs_of(prompts[pr["base"]])
        w3 = R.third_word(I, pr["task"], inputs, pr["w1"], pr["w2"], pr["dev"], mt)
        if w3 is None:
            continue
        n += 1
        toks = I.tokens_of(inputs[-1], mt)
        alpha = [w for w in toks if w.isascii() and w.isalpha()]
        other = [x for k, x in enumerate(inputs[:-1]) if k != P.TARGET[pr["task"]]]
        ok &= (w3 not in (pr["w1"], pr["w2"], alpha[0], alpha[-1]) and w3 not in other and toks.count(w3) == 1
               and len(P.word_spans(inputs[-1], w3)) == 1
               and w3 == R.third_word(I, pr["task"], P.inputs_of(prompts[pr["source"]]), pr["w2"], pr["w1"], pr["dev"], mt))
        for w in (pr["w1"], pr["w2"]):
            ok &= R.span_of(prompts[pr["base"]], w) == prompts[pr["base"]]["geom"]["words"][w]
        c = prompts[pr["base"]]["context"].encode()
        ok &= c[slice(*R.span_of(prompts[pr["base"]], w3))] == w3.encode()
    check("third word: once in the sentence, not its first or last word, not w1, w2 or the new word, the same for both directions; "
          "spans as pointer_1's geometry", ok and n > len(pairs) / 2, n)

    s = "He has a mean face."
    want = {"del_word": (["has", s], {"stay": " He a mean face.", "moved": " He has a face.", "both": " He a face.", "no_edit": " " + s}),
            "sub_word": (["has", "apple", s], {"stay": " He apple a mean face.", "moved": " He has a apple face.",
                                               "both": " He apple a apple face.", "no_edit": " " + s}),
            "ins_word": (["apple", "has", s], {"stay": " He has apple a mean face.", "moved": " He has a mean apple face.",
                                               "both": " He has apple a mean apple face.", "no_edit": " " + s})}
    for task, (inputs, strings) in want.items():
        got = R.outcome_strings(I, task, inputs, "has", "mean", mt, md)
        check(f"outcome strings, {task}: the item rule applied to w1, the third word, both, none (written out by hand)", got == strings, got)
        check(f"classify, {task}: each string followed by the closing quote is its outcome; anything else is other",
              all(R.classify((v + ' "xxxx').encode(), got) == k for k, v in got.items()) and R.classify(b" He has", got) == "other")
    pre = {"stay": " A B", "moved": " A B C"}
    check("classify: when one string is a prefix of another, the longer match wins", R.classify(b' A B C "', pre) == "moved"
          and R.classify(b' A B "', pre) == "stay" and R.classify(b" A", pre) == "other")

    c = lambda m, n=12: {"n": n, "moved": m}      # noqa: E731
    b = lambda f, n=12: {"n": n, "follow": f}     # noqa: E731
    branches = {"a direction sets the address": R.verdict(c(0.6), c(0.1), c(0.0), b(0.5), c(0.9), c(0.0), 10),
                "controls move too": R.verdict(c(0.6), c(0.2), c(0.0), b(0.9), c(0.9), c(0.0), 10),
                "partly": R.verdict(c(0.3), c(0.0), c(0.0), b(0.9), c(0.9), c(0.0), 10),
                "a small subspace": R.verdict(c(0.1), c(0.0), c(0.0), b(0.9), c(0.5), c(0.1), 10),
                "no": R.verdict(c(0.1), c(0.0), c(0.0), b(0.9), c(0.4), c(0.0), 10),
                "ceiling below the line: full rows move the edit on 0.49; the direction on 0.30":
                    R.verdict(c(0.3), c(0.0), c(0.0), b(0.49), c(0.9), c(0.0), 10)}
    check("verdict: every branch of the frozen reading is reached, at its boundary values", all(k == v for k, v in branches.items()), branches)
    check("verdict: B under 0.50 prints the ceiling line whatever MOVE does; MOVE at the largest k with its random subspace above 0.10 "
          "reads no; no larger k run reads no; fewer pairs than the minimum in MOVE, a control or B reads too few",
          R.verdict(c(0.9), c(0.0), c(0.0), b(0.2), None, None, 10).startswith("ceiling below the line: full rows move the edit on 0.20")
          and R.verdict(c(0.1), c(0.0), c(0.0), b(0.9), c(0.9), c(0.2), 10) == "no" and R.verdict(c(0.1), c(0.0), c(0.0), b(0.9), None, None, 10) == "no"
          and R.verdict(c(0.9, 9), c(0.0), c(0.0), b(0.9), None, None, 10) == "too few"
          and R.verdict(c(0.9), c(0.0, 9), c(0.0), b(0.9), None, None, 10) == "too few"
          and R.verdict(c(0.9), c(0.0), c(0.0), b(0.9, 9), None, None, 10) == "too few"
          and R.verdict(c(0.2), c(0.0), c(0.0), b(0.9), None, None, 10) == "partly")

    runs = [(pr["id"], ("moved", "stay", "both")[i % 3], True) for i, pr in enumerate(pairs)]
    t, few = R.tally(runs, sentence, 10), R.tally(runs[:3], sentence, 10)
    check("tally: shares sum to 1 over the classes, each inside its interval; a cell under the minimum is too few; sentences counted",
          abs(sum(t[o] for o in R.OUTCOMES) - 1) < 1e-9 and all(t["interval"][o][0] <= t[o] <= t["interval"][o][1] for o in R.OUTCOMES)
          and t["interval"]["moved"][0] < t["moved"] < t["interval"]["moved"][1] and few["too_few"] and not t["too_few"]
          and t["sentences"] == len({sentence[p] for p, _, _ in runs}))
    raises("tally: an outcome outside the classes raises", AssertionError, lambda: R.tally([(pairs[0]["id"], "follow", True)], sentence, 1))
    bruns = [(pr["id"], "follow" if i % 4 else "stay", True) for i, pr in enumerate(pairs)]
    q = R.ratio(runs, bruns, sentence)
    want = sum(x == "moved" for _, x, _ in runs) / sum(x == "follow" for _, x, _ in bruns)
    check("ratio: MOVE's moved count over B's follow count on the same pairs, inside its bootstrap interval; none when B never follows",
          abs(q["ratio"] - want) < 1e-12 and q["interval"][0] <= q["ratio"] <= q["interval"][1] and q["draws_without_b"] == 0
          and R.ratio(runs, [(p, "stay", True) for p, _, _ in runs], sentence)["ratio"] is None, q)
    raises("ratio: MOVE and B on different pairs raise", AssertionError, lambda: R.ratio(runs, bruns[1:], sentence))

    g = torch.Generator().manual_seed(3)
    H, n = 12, 8
    base = torch.randn(n, H, generator=g)
    on, off = base.clone(), base.clone()
    on[:, 5] += 2.0
    off[:, 5] -= 1.0
    ctrl = torch.randn(n, H, generator=g)
    dn = R.fit_direction(on, off, ctrl, [1, 2], "test")
    e5 = torch.zeros(H)
    e5[5] = 1.0
    check("fit_direction: the mean difference along one coordinate gives that unit vector, and set and clear its mean coordinates",
          torch.allclose(dn["u"], e5, atol=1e-6) and abs(dn["set"] - float(on[:, 5].mean())) < 1e-5
          and abs(dn["clear"] - float(off[:, 5].mean())) < 1e-5 and abs(float(dn["random"].norm()) - 1) < 1e-5 and abs(float(dn["words"].norm()) - 1) < 1e-5)
    raises("fit_direction: equal rows on both sides (a difference of nothing) raise", ValueError, lambda: R.fit_direction(on, on, ctrl, [1], "x"))

    def interchange(x, target, basis):
        return x + ((target - x) @ basis.T) @ basis           # `bytegraft_pointer.Interchange._at`
    x = {r: torch.randn(H, generator=g) for r in (0, 1, 2)}
    w = R.writes(dn, 1, "move", [0], [1, 2], x)
    xs = {r: interchange(x[r], *w[r]) for r in w}
    check("writes, k 1: MOVE sets the coordinate to set at the third word's row and to clear at w1's, and leaves the orthogonal part",
          abs(float(xs[0] @ dn["u"]) - dn["set"]) < 1e-5 and all(abs(float(xs[r] @ dn["u"]) - dn["clear"]) < 1e-5 for r in (1, 2))
          and all(torch.allclose(xs[r] - (xs[r] @ dn["u"]) * dn["u"], x[r] - (x[r] @ dn["u"]) * dn["u"], atol=1e-5) for r in w)
          and set(R.writes(dn, 1, "set", [0], [1, 2], x)) == {0} and set(R.writes(dn, 1, "clear", [0], [1, 2], x)) == {1, 2})
    K = dn["k"][2]
    w2 = R.writes(dn, 2, "move", [0], [1], x)
    x2 = {r: interchange(x[r], *w2[r]) for r in w2}
    check("writes, k 2: the coordinates in the subspace are set, the rest left",
          torch.allclose(x2[0] @ K["basis"].T, K["set"], atol=1e-5) and torch.allclose(x2[1] @ K["basis"].T, K["clear"], atol=1e-5)
          and torch.allclose(x2[0] - (x2[0] @ K["basis"].T) @ K["basis"], x[0] - (x[0] @ K["basis"].T) @ K["basis"], atol=1e-5))
    for arm, v in (("move_random", dn["random"]), ("move_words", dn["words"])):
        wc = R.writes(dn, 1, arm, [0], [1], x)
        shift = {0: dn["set"] - float(x[0] @ dn["u"]), 1: dn["clear"] - float(x[1] @ dn["u"])}
        check(f"writes, {arm}: each row moved along the control's direction by the shift u's write gives it",
              all(torch.allclose(interchange(x[r], *wc[r]) - x[r], shift[r] * v, atol=1e-5) for r in (0, 1)))
    wr = R.writes(dn, 2, "move_random", [0], [1], x)
    s2 = {0: K["set"] - x[0] @ K["basis"].T, 1: K["clear"] - x[1] @ K["basis"].T}
    check("writes, k 2 move_random: each row moved in the random 2-subspace by the coordinate shifts the k-subspace's write gives it, "
          "a change of the same norm", all(torch.allclose(interchange(x[r], *wr[r]) - x[r], s2[r] @ K["random"], atol=1e-5)
                                           and abs(float((interchange(x[r], *wr[r]) - x[r]).norm() - (x2[r] - x[r]).norm())) < 1e-4 for r in (0, 1)))
    ch = R.change(w, x, [1, 2])
    check("change: the mean over written rows of |x' − x| / |x| as Interchange writes them; none when no row of the word is written",
          abs(ch - sum(float((xs[r] - x[r]).norm() / x[r].norm()) for r in (1, 2)) / 2) < 1e-6 and R.change(w, x, [5]) is None
          and abs(R.change({0: (x[0] + 1.0, None)}, x, [0]) - float(torch.ones(H).norm() / x[0].norm())) < 1e-5)
    eye_k = lambda B: torch.allclose(B @ B.T, torch.eye(len(B)), atol=1e-5)      # noqa: E731
    noisy = on + 0.3 * torch.randn(n, H, generator=g)
    dn2 = R.fit_direction(noisy, off, ctrl, [1, 4], "test")
    D2 = (noisy - off).double()
    rest = D2 - (D2 @ dn2["u"].double())[:, None] * dn2["u"].double()[None]
    top = torch.linalg.svd(rest, full_matrices=False).Vh[:3].float()
    B4 = dn2["k"][4]["basis"]
    check("fit_direction, k > 1: the basis starts with u, is orthonormal (also when every difference is the same vector), and its other "
          "rows are the top principal directions of the differences with u's component removed; the random k-subspace is orthonormal",
          torch.allclose(K["basis"][0], dn["u"], atol=1e-6) and eye_k(K["basis"]) and eye_k(K["random"]) and torch.allclose(B4[0], dn2["u"], atol=1e-6)
          and eye_k(B4) and torch.allclose((B4[1:] @ top.T).abs(), torch.eye(3), atol=1e-4) and dn2["energy"]["4"] >= dn2["energy"]["1"] > 0.5
          and len(dn2["k"]) == 1 and R.fit_direction(noisy[:3], off[:3], ctrl[:3], [1, 4], "t")["k"] == {})

    pr = next(p for p in pairs if any(len(w) > 6 for w in (p["w1"], p["w2"])))
    w = max((pr["w1"], pr["w2"]), key=len)
    item = prompts[pr["base"]]
    ends = p_ends(item["context"], True)
    spans = [[0, 0]] + [list(e) for e in zip([0] + ends[:-1], ends)]
    span, ctx = R.span_of(item, w), item["context"].encode()
    last, every = R.rows_of(spans, span, "last"), R.rows_of(spans, span, "all")
    R.check_rows(ctx, spans, w, span, last, "last")
    R.check_rows(ctx, spans, w, span, every, "all")
    check("rows_of: a long word split into two patches has two rows, and its last row holds its last byte", len(every) == 2 and last == every[-1:])
    raises("check_rows: the coordinate set on a row of the next word stops the trial (registered failing input)", ValueError,
           lambda: R.check_rows(ctx, spans, w, span, [last[0] + 1], "last"))
    raises("check_rows: the first row of a split word given as its last row stops the trial", ValueError,
           lambda: R.check_rows(ctx, spans, w, span, every[:1], "last"))
    raises("check_rows: 'all' without the word's first row stops the trial", ValueError, lambda: R.check_rows(ctx, spans, w, span, last, "all"))
    src = prompts[pr["source"]]
    s_ends = p_ends(src["context"], True)
    s_spans = [[0, 0]] + [list(e) for e in zip([0] + s_ends[:-1], s_ends)]
    other = pr["w2"] if w == pr["w1"] else pr["w1"]
    R.same_text(ctx, spans, every, src["context"].encode(), s_spans, R.rows_of(s_spans, R.span_of(src, w), "all"))
    raises("same_text: a difference taken between the two prompts' rows of different words stops the fit (registered failing input)",
           ValueError, lambda: R.same_text(ctx, spans, last, src["context"].encode(), s_spans, R.rows_of(s_spans, R.span_of(src, other), "last")))


# ------------------------------------------------------------------------------------------------ the fakes' known answers
def test_fakes(tmp: pathlib.Path):
    """On the fakes directly (no job): MOVE at k = 1 with the planted direction moves the edit, SET edits both words, CLEAR none; a
    direction from differences of different words does not move it; the coordinate set at the first row of a split third word (not its
    last row) does not move it."""
    mt, md = I.moses()
    dev = I.load_smoke(25)
    prompts, pairs, _ = P.build_pairs(I, dev, P.TASKS, 25, mt, md)
    lib = boot(tmp, "core_same", dev)
    f = lib.model("F")
    tok = lib.tokenizer(f)
    o = lib.model("O")
    otok = lib.core.models.tokenizer_for("token_1b", o)
    u = torch.zeros(P_H)
    u[C_STATE] = 1.0
    planted = {"u": u, "set": 1.0, "clear": 0.0}
    third = {pr["id"]: R.third_word(I, pr["task"], P.inputs_of(prompts[pr["base"]]), pr["w1"], pr["w2"], pr["dev"], mt) for pr in pairs}
    for kind, m, tk in (("bolmo", f, tok), ("token", o, otok)):
        def cap(pid: str):
            it = prompts[pid]
            row, ix = P.decode(kind, m, tk, it, it["gold"].encode(), Z, lib, grab=("7",))
            spans = P.bolmo_spans(row, len(it["context"].encode())) if kind == "bolmo" else P.token_spans(tk, Z, it["context"])
            return {"spans": spans, "vec": {r: ix.got[("7", r)] for r in range(len(spans))}, "generated": row["generated"]}
        outs, bad_on, bad_off = {}, [], []
        # one direction per sentence: base w1 minus source w2 of a>b is minus that of b>a, so both directions would cancel
        prs = [pr for t in P.TASKS for pr in [p for p in pairs if p["task"] == t and third[p["id"]] and p["w1_first"]][:2]]
        for pr in prs:
            cb, cs = cap(pr["base"]), cap(pr["source"])
            strings = R.outcome_strings(I, pr["task"], P.inputs_of(prompts[pr["base"]]), pr["w1"], third[pr["id"]], mt, md)
            rows = {w: R.rows_of(cb["spans"], R.span_of(prompts[pr["base"]], w), "last") for w in (pr["w1"], third[pr["id"]])}
            for arm in R.ARMS:
                put = {"7": R.writes(planted, 1, arm, rows[third[pr["id"]]], rows[pr["w1"]], cb["vec"])}
                row, _ = P.decode(kind, m, tk, prompts[pr["base"]], max(strings.values(), key=len).encode(), Z, lib, put=put)
                outs.setdefault(arm, []).append(R.classify(row["generated"], strings))
            bad_on.append(cb["vec"][rows[pr["w1"]][0]])
            bad_off.append(cs["vec"][R.rows_of(cs["spans"], R.span_of(prompts[pr["source"]], pr["w2"]), "last")[0]])
            outs.setdefault("plain", []).append(R.classify(cb["generated"], strings))
        check(f"fake {kind}: the plain base decode stays; SET at the third word edits both, CLEAR at w1 edits none, MOVE moves the edit",
              outs["plain"] == ["stay"] * len(prs) and outs["set"] == ["both"] * len(prs) and outs["clear"] == ["no_edit"] * len(prs)
              and outs["move"] == ["moved"] * len(prs), outs)
        bad = R.fit_direction(torch.stack(bad_on), torch.stack(bad_off), torch.stack(bad_on), [1], "bad")
        moved = []
        for pr in prs:
            cb = cap(pr["base"])
            strings = R.outcome_strings(I, pr["task"], P.inputs_of(prompts[pr["base"]]), pr["w1"], third[pr["id"]], mt, md)
            rows = {w: R.rows_of(cb["spans"], R.span_of(prompts[pr["base"]], w), "last") for w in (pr["w1"], third[pr["id"]])}
            put = {"7": R.writes(bad, 1, "move", rows[third[pr["id"]]], rows[pr["w1"]], cb["vec"])}
            row, _ = P.decode(kind, m, tk, prompts[pr["base"]], max(strings.values(), key=len).encode(), Z, lib, put=put)
            moved.append(R.classify(row["generated"], strings))
        check(f"fake {kind}: a direction from differences of different words (base w1 against source w2) moves no edit "
              "(registered failing input)", "moved" not in moved and abs(float(bad["u"][C_STATE])) < 1e-6, moved)
    pr = next(p for p in pairs if third[p["id"]] and len(third[p["id"]]) > 6)
    w3 = third[pr["id"]]
    it = prompts[pr["base"]]
    row, ix = P.decode("bolmo", f, tok, it, it["gold"].encode(), Z, lib, grab=("7",))
    spans = P.bolmo_spans(row, len(it["context"].encode()))
    every = R.rows_of(spans, R.span_of(it, w3), "all")
    strings = R.outcome_strings(I, pr["task"], P.inputs_of(it), pr["w1"], w3, mt, md)
    got = {}
    for name, rows in (("last", every[-1:]), ("first", every[:1])):
        put = {"7": R.writes(planted, 1, "set", rows, [], {r: ix.got[("7", r)] for r in range(len(spans))})}
        out, _ = P.decode("bolmo", f, tok, it, max(strings.values(), key=len).encode(), Z, lib, put=put)
        got[name] = R.classify(out["generated"], strings)
    check("fake bolmo: SET at the last row of a split third word edits both words; at its first row (another row) the base's answer "
          "stays (registered failing input)", len(every) == 2 and got == {"last": "both", "first": "stay"}, got)


# ------------------------------------------------------------------------------------------------ the job end to end
def run(tmp: pathlib.Path, module: str, core: str, name: str, *extra) -> tuple:
    out = tmp / name
    root = pathlib.Path(__file__).resolve().parents[3]
    cmd = [sys.executable, "-m", f"infra.aws_pg.jobs.{module}", "--core", f"{MODULE}:{core}", "--dev", str(tmp / "dev.jsonl"),
           "--p0", str(tmp / "p0"), "--out", str(out), "--work", str(out / "work"), "--sentences", SENTENCES, "--min-pairs", "2", *extra]
    res = subprocess.run(cmd, cwd=root, env={**os.environ, "PYTHONPATH": str(root)}, capture_output=True, text=True)
    runs = [json.loads(x) for x in (out / "runs.jsonl").read_text().splitlines()] if (out / "runs.jsonl").exists() else []
    return res, json.loads((out / "metrics.json").read_text())["steps"], runs


def pointer_1(tmp: pathlib.Path, core: str, name: str) -> pathlib.Path:
    """pointer_1's job on a fake core: the stored pairs and runs that A2 reproduces."""
    res, st, _ = run(tmp, "bytegraft_pointer", core, name, "--points", "input,9", "--n1", "2", "--n2", "1", "--n3", "1", "--n-align", "1",
                     "--ks", "1", "--k-between", "1")
    check(f"pointer_1 on {core}: exits 0, its part 1 holds w1 and w2 swaps at point 9 for every model", res.returncode == 0
          and all(st[f"part1_{x}"]["cells"]["w1"]["9"]["n"] > 0 for x in R.MODELS), res.stderr[-3000:])
    return tmp / name


def pointer_2(tmp: pathlib.Path, core: str, name: str, p1: pathlib.Path) -> tuple:
    return run(tmp, "bytegraft_pointer2", core, name, "--p1", str(p1), "--n-b", "2", "--n-test", "3", "--ks", "1,4", "--variants", "last,all")


def test_job(tmp: pathlib.Path):
    dev = I.load_smoke(25)
    I.write_set(tmp / "dev.jsonl", dev)
    M.Patch().write(tmp / "p0")
    p1 = pointer_1(tmp, "core_same", "p1_same")

    res, st, runs = pointer_2(tmp, "core_same", "same", p1)
    check("pointer_2 on fakes, same coordinates: exits 0", res.returncode == 0 and "BYTEGRAFT_POINTER2_OK" in res.stdout, res.stderr[-3000:])
    J = json.loads((tmp / "same" / "pairs.json").read_text())
    half, sentence = J["half"], {pr["id"]: J["prompts"][pr["base"]]["word_or_sentence"] for pr in J["pairs"]}
    halves = {part: {half[sentence[r["pair"]]] for r in runs if r["part"] == part} for part in ("A1", "B", "variant", "C", "Btest", "X")}
    check("pointer_2 job: A1, B and the row variant read the fit half only; C, B at p* and X the test half only",
          halves == {"A1": {"fit"}, "B": {"fit"}, "variant": {"fit"}, "C": {"test"}, "Btest": {"test"}, "X": {"test"}}, halves)
    for x in R.MODELS:
        a = st[f"A_{x}"]
        check(f"pointer_2 job: {x} known answers pass (identity stays 1.0, every stored pointer_1 swap reproduced)",
              a["pass"] and a["A1_identity"]["stay"] == 1.0 and a["A2_differ"] == {} and a["A2_pairs"] > 0)
        b = st[f"B_{x}"]
        check(f"pointer_2 job: {x} both words' rows swapped follow from the marker's layer on (0 at point 5, 1 at 7, 9, 11), p* 7",
              [b["cells"][p]["follow"] for p in R.POINTS] == [0.0, 1.0, 1.0, 1.0] and b["p_star"] == "7", b["cells"])
        v = st[f"variant_{x}"]
        check(f"pointer_2 job: {x} both row variants move every fit pair; the tie goes to the last row",
              v["chosen"] == "last" and all(c["moved"] == 1.0 for c in v["moved_by_variant"].values()), v)
        c = st[f"C_{x}"]
        ok = all(c["table"][t]["1"]["set"]["both"] == 1.0 and c["table"][t]["1"]["clear"]["no_edit"] == 1.0 and c["table"][t]["1"]["move"]["moved"] == 1.0
                 and c["table"][t]["1"]["move_random"]["moved"] == 0.0 and c["table"][t]["1"]["move_words"]["moved"] == 0.0
                 and c["table"][t]["4"]["move"]["moved"] == 1.0 and c["table"][t]["pooled_move"]["moved"] == 1.0
                 for t in R.TASKS + ("all",) if c["table"][t]["1"]["move"]["n"])
        check(f"pointer_2 job: {x} C on the test half: SET both, CLEAR no edit, MOVE moved at k 1 and 4 and with the pooled d, both controls 0",
              ok and c["table"]["all"]["1"]["move"]["n"] >= 2 and c["verdict"]["all"] == "a direction sets the address", c["verdict"])
        al = c["table"]["all"]
        same_pairs_b = sorted(sum(al["B"]["ids"].values(), [])) == sorted(sum(al["1"]["move"]["ids"].values(), []))
        # the random 4-subspace's outcome is not a known answer here: in 16 dimensions it holds a quarter of the space and the shifts
        # reach 3 row norms, so it moves the state on some pairs (O + P0: 1 of 9 moved); its change norm is checked below
        check(f"pointer_2 job: {x} B at p* on the same test pairs follows 1.0, MOVE / B is 1.0, the random 4-subspace runs on every pair",
              same_pairs_b and al["B"]["follow"] == 1.0 and al["move_over_B"]["ratio"] == 1.0
              and al["4"]["move_random"]["n"] == al["4"]["move"]["n"] > 0, (al["B"], al["move_over_B"]))
        ch = {name: al[k][arm]["change"] for name, k, arm in (("move", "1", "move"), ("random", "1", "move_random"), ("words", "1", "move_words"),
                                                             ("move4", "4", "move"), ("random4", "4", "move_random"))}
        check(f"pointer_2 job: {x} |x' − x| / |x| recorded per word; each control's change equals its direction's, at k 1 and k 4",
              all(v["third"] > 0 and v["w1"] > 0 for v in ch.values()) and all(abs(ch[a][w] - ch[bb][w]) < 1e-5 for a, bb in
                                                                                 (("move", "random"), ("move", "words"), ("move4", "random4")) for w in ("third", "w1")), ch)
        check(f"pointer_2 job: {x} each task's d moves another task's test pairs as their own d does",
              all(v["move"]["moved"] == v["own"]["moved"] == 1.0 for v in c["cross_task"].values() if v["move"]["n"])
              and any(v["move"]["n"] for v in c["cross_task"].values()))
        fit = st[f"fit_{x}"]["directions"]
        check(f"pointer_2 job: {x} every task's direction and the pooled one coincide (cosine 1); set 1, clear 0 on the fakes",
              all(abs(v - 1) < 1e-6 for v in fit["cos_between"].values()) and all(abs(fit[g]["set"] - 1) < 1e-6 and abs(fit[g]["clear"]) < 1e-6
                                                                                   for g in list(R.TASKS) + ["+".join(R.TASKS)]), fit["cos_between"])
    for g, h in R.CROSS:
        t = st[f"X_{g}>{h}"]["table"]["all"]
        check(f"pointer_2 job: {g}'s d into {h}, same coordinates, moves the edit as the host's own d on the same pairs, with the donor's "
              "set and clear and with the host's own", t["donor"]["n"] > 0 and t["donor"]["moved"] == t["donor_u_host_offsets"]["moved"]
              == t["host_own"]["moved"] == 1.0 and t["donor"]["ids"] == t["host_own"]["ids"] == t["donor_u_host_offsets"]["ids"], t)
    plan = st["plan"]["decodes"]
    done = {x: {part: sum(r["part"] == part and r["host"] == x for r in runs) for part in ("A1", "A2", "B", "variant", "C", "Btest", "X")}
            for x in R.MODELS}
    check("pointer_2 job: the plan's counts are the decodes run, part by part (X at most: a pair without matching spans is not run)",
          all(plan[x][k] == done[x][k] for x in R.MODELS for k in done[x] if k != "X") and all(done[x]["X"] <= plan[x]["X"] for x in R.MODELS)
          and sum(done[x]["X"] for x in R.MODELS) > 0, (plan, done))
    check("pointer_2 job: every prompt's plain decode is a row of runs.jsonl, and every write was applied",
          sum(r["part"] == "capture" for r in runs) == 3 * len(J["prompts"]) and all(r["applied"] for r in runs if "applied" in r))
    d = torch.load(tmp / "same" / "directions.pt")
    check("pointer_2 job: the directions are banked; on the fakes u is the planted coordinate", len(d) == 12
          and all(abs(float(v["u"][C_STATE]) - 1) < 1e-6 for v in d.values()))

    gates = tmp / "p1_gates"
    shutil.copytree(p1, gates)
    stored = [json.loads(x) for x in (gates / "runs.jsonl").read_text().splitlines()]
    hit = next(r for r in stored if r["part"] == "part1" and r["host"] == "F" and r["site"] == "w1" and r["point"] == "9")
    hit["generated"] = hit["generated"][:-1] + "#"
    (gates / "runs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in stored))
    res, st, runs = pointer_2(tmp, "core_gates", "gates", gates)
    check("pointer_2 job: S + P0 whose rows differ from run to run fails A1, F against one altered stored text fails A2; each stops "
          "alone, O + P0 goes on, no cross-model cell touches a stopped model, the job exits non-zero (registered failing inputs)",
          res.returncode != 0 and not st["A_S+P0"]["A1_pass"] and st["A_S+P0"]["A1_identity"]["stay"] < 0.95 and st["A_F"]["A1_pass"]
          and not st["A_F"]["A2_pass"] and list(st["A_F"]["A2_differ"]) == [hit["pair"]] and st["A_O+P0"]["pass"] and "C_O+P0" in st
          and "C_F" not in st and "C_S+P0" not in st and not any(k.startswith("X_") for k in st)
          and set(st["summary"]["stopped"]) == {"F", "S+P0"}, res.stderr[-2000:])

    p1 = pointer_1(tmp, "core_other", "p1_other")
    res, st, runs = pointer_2(tmp, "core_other", "other", p1)
    check("pointer_2 on fakes, F ignores the state, O rotated: exits 0", res.returncode == 0, res.stderr[-3000:])
    check("pointer_2 job: F, whose answer ignores the rows, follows at no point (p* the lowest); with B at p* on its test pairs at 0 its "
          "reading is the ceiling line, not no (registered input for the ceiling branch)",
          all(st["B_F"]["cells"][p]["follow"] == 0.0 for p in R.POINTS) and st["B_F"]["p_star"] == "5"
          and st["C_F"]["table"]["all"]["B"]["follow"] == 0.0 and st["C_F"]["table"]["all"]["B"]["n"] > 0
          and st["C_F"]["verdict"]["all"] == "ceiling below the line: full rows move the edit on 0.00; the direction on 0.00"
          and st["C_F"]["table"]["all"]["move_over_B"]["ratio"] is None and st["C_F"]["table"]["all"]["1"]["move"]["moved"] == 0.0, st["C_F"]["verdict"])
    x_sf = st["X_S+P0>F"]["table"]["all"]
    check("pointer_2 job: S + P0's d in F, which ignores the rows, moves nothing, as F's own", x_sf["donor"]["n"] > 0
          and x_sf["donor"]["moved"] == x_sf["host_own"]["moved"] == 0.0, x_sf)
    check("pointer_2 job: S + P0 and a rotated O + P0 still read their own directions", all(st[f"C_{x}"]["verdict"]["all"] == "a direction sets the address"
                                                                                           for x in ("S+P0", "O+P0")))
    x_so, x_o = st["X_F>S+P0"]["table"]["all"], st["X_F>O+P0"]["table"]["all"]
    check("pointer_2 job: F's d moves S + P0 as its own d does; in a rotated O + P0 it moves nothing, with F's set and clear or with "
          "O's own along F's u, while O's own d moves every pair (registered failing input of the cross-model reads)",
          x_so["donor"]["moved"] == x_so["donor_u_host_offsets"]["moved"] == x_so["host_own"]["moved"] == 1.0 and x_o["donor"]["n"] > 0
          and x_o["donor"]["moved"] == x_o["donor_u_host_offsets"]["moved"] == 0.0 and x_o["host_own"]["moved"] == 1.0, (x_so, x_o))
    off = st["X_F>O+P0"]["set_clear_along_donor_u"]
    check("pointer_2 job: in the rotated O + P0 the host's own set and clear along F's u differ from F's (F: 1 and 0)",
          all(abs(v["donor"][0] - 1) < 1e-6 and abs(v["donor"][1]) < 1e-6 and abs(v["host"][0] - v["host"][1]) < 0.5 and v["host"] != v["donor"]
              for v in off.values()) and off, off)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", help="the folder under which the run's one temporary folder is made (default: the system's)")
    a = ap.parse_args()
    tmp = DRY.start("bytegraft_dryrun_pointer2", a.out)
    torch.set_num_threads(4)
    test_helpers()
    print(f"test_helpers: {COUNT['checks']}", flush=True)
    for fn in (test_fakes, test_job):
        before = COUNT["checks"]
        (tmp / fn.__name__).mkdir()
        fn(tmp / fn.__name__)
        print(f"{fn.__name__}: {COUNT['checks'] - before}", flush=True)
    print(f"checks: {COUNT['checks']}")
    DRY.done(tmp)
    print("BYTEGRAFT_DRYRUN_POINTER2_OK")


if __name__ == "__main__":
    main()
