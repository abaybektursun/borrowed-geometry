"""INSTRUMENTS E2 instrument (studies/instruments/SPEC_instruments.md §4; amendments 10, 11, 13, 30, 31). The job, the dry run and the
verdict import it. NumPy at import; torch is imported inside the functions that need it, so the verdict imports this module without it.

(a) PresencePenaltyProcessor(penalty, prompt_len): a transformers logits processor by its call signature (LogitsProcessorList calls it as
    processor(input_ids, scores); generate in transformers 5.20.2 checks no base class and merges custom processors before the sampling
    warpers, so the penalty acts on the raw logits, before temperature, top-k and top-p, as vLLM's does). At each step, for each row, every
    token id that occurs in input_ids[:, prompt_len:] (the generated ids; prompts are left-padded to one length) has `penalty` subtracted
    from its logit, once, however often it occurred. penalty_gate: the unit test (penalized logit = unprocessed - 1.5 exactly at every
    generated id, every other logit unchanged, the prompt-only ids included), its failing input (prompt_len 0: the processor applied to the
    prompt ids as well) and its identity (penalty 0 returns the unprocessed logits bitwise).
(b) onset(ids): (first, second). first = the index within the generated ids of the first token of the first occurrence of the first firing
    10-gram under alwayson_edit.rep_flag's rule (positions p, p+d, p+2d, 10 <= d <= 45, the smallest p, ties to the smallest d); second =
    first + d, the second occurrence (Hiraoka and Inui's dating, amendment 11). (None, None) when the rule does not fire. Asserted equal
    to rep_flag (fires and 10-gram) on every call. onset_planted(shift): 100 + shift distinct ids, then alwayson_edit.planted_sequence; its
    onset is (100 + shift, 110 + shift).
(c) accuracy(text, answer) = normalise(boxed_last(text_after_think(text))) == normalise(answer); False when nothing is boxed after </think>.
(d) rankings(delta_a, u_proj, ks, k): per block (rows), D = top k (64) by |u_proj|, A = top k by |delta_a|, P_k = top k by
    |u_proj * delta_a| for each named k of ks ({"P16": 16, "P64": 64, "P256": 256}; amendment 30); reported beside them: P64_signed_pos = top 64 by u_proj * delta_a, P64_signed_neg = top 64 by
    -u_proj * delta_a (u's sign flipped), A_signed = top 64 by delta_a. Top k = alwayson.top_idx (stable sort, ties to the lower index);
    every set is returned sorted. stability(): P on two halves, Spearman over all columns per block and the top-64 overlap.
(e) looping_labels(n, first): position j of an answer's n generated positions is looping when j >= first, productive otherwise; all
    productive when first is None (amendment 31).
(f) kl_match(kl_at, target, c0, max_steps, tol, factor): the bisection over log strength. kl_at(c) is evaluated at c0, then c0 * factor^j
    (up when below the target, down when above) until the target is bracketed, then at the geometric midpoint of the bracket; it stops at
    the first c with |kl - target| <= tol * target, or after max_steps evaluations (converged False, the closest evaluation returned).
(g) nll_kl(logits_ref, logits, tokens): per window, over positions 0..T-2 (each predicting the next token): the mean NLL of the next token
    under logits_ref and under logits, and the mean KL(ref || logits) per position; log-softmax in fp32, means in float64.
(h) kaplan_meier(onsets, cap, exact) and kaplan_meier_median: onsets with None censored at cap; S(t) = prod over event times t_i <= t of
    (1 - d_i / n_i), in float64 for the curve, in exact fractions (fractions.Fraction) when exact; the median is the first event time with
    S <= 1/2 computed exactly, None when S stays above 1/2 (not reached within the cap). The float product lands at 0.5000000000000012
    where S is exactly 1/2 (150 events of 300, all censoring at the cap), and a float median took the next onset (READ_e2 item 5).
heldout_windows: the W1 corpus read by alwayson.read_docs; documents with >= length tokens (add_special_tokens=False) whose id (line
index) is not in `exclude` are eligible; default_rng(seed).choice(n_eligible, n, replace=False) in draw order; each window its document's
first `length` tokens.
power_halfwidth(d, n): 1.96 * sd(d, ddof 1) / sqrt(n), the projected half-width of R's interval (§4.4 power rule).
Fail-loud: no try/except, no fallback.
"""
from __future__ import annotations

import json
import math
from fractions import Fraction

import numpy as np

from studies.reproductions.alwayson.code.pg import alwayson as A
from studies.reproductions.alwayson.code.pg import alwayson_edit as E

PENALTY = 1.5
KS = {"P16": 16, "P64": 64, "P256": 256}
K = 64
ONSET_FIRST = 100


# ------------------------------------------------------------------------------------------ (a) the presence penalty
class PresencePenaltyProcessor:
    def __init__(self, penalty: float, prompt_len: int):
        assert penalty >= 0 and prompt_len >= 0, (penalty, prompt_len)
        self.penalty, self.prompt_len = float(penalty), int(prompt_len)

    def __call__(self, input_ids, scores):
        import torch
        assert input_ids.dim() == 2 and scores.dim() == 2 and input_ids.shape[0] == scores.shape[0], (input_ids.shape, scores.shape)
        assert input_ids.shape[1] >= self.prompt_len, (input_ids.shape, self.prompt_len)
        seen = torch.zeros_like(scores, dtype=torch.bool)
        seen.scatter_(1, input_ids[:, self.prompt_len:], True)
        return scores - self.penalty * seen.to(scores.dtype)


def penalty_test(proc, vocab: int, device="cpu", seed: int = 0) -> dict:
    """proc on a fixed batch of two rows (prompt length 5): the rule says the logit of every id in the row's generated ids is lowered by
    exactly PENALTY and every other logit (the row's prompt-only ids included) is unchanged."""
    import torch
    assert vocab >= 32, vocab
    prompt = torch.tensor([[1, 2, 3, 4, 5], [6, 7, 8, 9, 10]], device=device)
    gen = torch.tensor([[11, 12, 11, 13], [3, 14, 15, 3]], device=device)
    scores = torch.randn(2, vocab, generator=torch.Generator().manual_seed(seed)).to(device)
    out = proc(torch.cat([prompt, gen], 1), scores.clone())
    want = scores.clone()
    for r in range(2):
        ids = sorted(set(gen[r].tolist()))
        want[r, ids] = scores[r, ids] - PENALTY
    lowered = [float((scores[r, t] - out[r, t]).item()) for r in range(2) for t in sorted(set(gen[r].tolist()))]
    prompt_only = [(r, t) for r in range(2) for t in prompt[r].tolist() if t not in gen[r].tolist()]
    return {"max_abs_err": float((out - want).abs().max()), "lowered_by": lowered,
            "prompt_only_unchanged": all(bool(out[r, t] == scores[r, t]) for r, t in prompt_only),
            "pass": bool(torch.equal(out, want)), "vocab": vocab}


def penalty_gate(vocab: int, device="cpu") -> dict:
    import torch
    ok = penalty_test(PresencePenaltyProcessor(PENALTY, 5), vocab, device)
    bad = penalty_test(PresencePenaltyProcessor(PENALTY, 0), vocab, device)
    scores = torch.randn(2, vocab, generator=torch.Generator().manual_seed(1)).to(device)
    ids = torch.tensor([[1, 2, 3, 4, 5, 11, 12], [6, 7, 8, 9, 10, 3, 14]], device=device)
    ident = bool(torch.equal(PresencePenaltyProcessor(0.0, 5)(ids, scores.clone()), scores))
    return {"value": ok, "pass": ok["pass"] and all(abs(x - PENALTY) < 1e-5 for x in ok["lowered_by"]) and ok["prompt_only_unchanged"],
            "failing_input": {"what": "the processor applied to the prompt ids as well (prompt_len 0)", "value": bad, "failed": not bad["pass"]},
            "identity": {"what": "penalty 0 returns the unprocessed logits bitwise", "value": ident, "pass": ident}}


# ------------------------------------------------------------------------------------------ (b) onset, (c) accuracy, (e) labels
def rep_position(ids, n: int = E.REP["n"], times: int = E.REP["times"], window: int = E.REP["window"]):
    """(p, d) of the first firing n-gram under rep_flag's rule (the same scan), or None."""
    assert times >= 2 and window >= times * n, (n, times, window)
    x = np.asarray(ids, dtype=np.int64)
    L = x.size
    best = None
    for d in range(n, (window - n) // (times - 1) + 1):
        P = L - (times - 1) * d - n + 1
        if P <= 0:
            break
        eq = (x[d:] == x[:-d]).astype(np.int64)
        c = np.concatenate([[0], np.cumsum(eq)])
        m = (c[n:] - c[:-n]) == n
        ok = np.ones(P, dtype=bool)
        for k in range(times - 1):
            ok &= m[k * d:k * d + P]
        hit = np.flatnonzero(ok)
        if hit.size and (best is None or hit[0] < best[0]):
            best = (int(hit[0]), d)
    return best


def onset(ids, rep: dict = E.REP) -> tuple:
    pos = rep_position(ids, rep["n"], rep["times"], rep["window"])
    fires, gram = E.rep_flag(ids, rep["n"], rep["times"], rep["window"])
    assert fires == (pos is not None), ("onset and rep_flag disagree on firing", fires, pos)
    if pos is None:
        return None, None
    p, d = pos
    assert gram == [int(t) for t in ids[p:p + rep["n"]]], ("onset's n-gram is not rep_flag's", p, d)
    return p, p + d


def onset_planted(shift: int = 0, first: int = ONSET_FIRST, rep: dict = E.REP) -> list:
    return list(range(1000, 1000 + first + shift)) + E.planted_sequence(rep["n"], rep["times"])


def onset_gate(rep: dict = E.REP) -> dict:
    o, f, s = onset(onset_planted(0), rep), onset(onset_planted(7), rep), onset(E.shuffled_copy(E.planted_sequence(rep["n"], rep["times"]), 0), rep)
    return {"value": {"planted": o, "expected": [ONSET_FIRST, ONSET_FIRST + rep["n"]], "shuffled": s},
            "pass": o == (ONSET_FIRST, ONSET_FIRST + rep["n"]) and s == (None, None),
            "failing_input": {"what": "the planted sequence shifted by 7", "value": f, "failed": f[0] != ONSET_FIRST}, "identity": None}


def accuracy(text: str, answer: str) -> bool:
    b = E.boxed_last(E.text_after_think(text))
    return bool(b is not None and E.normalise(b) == E.normalise(answer))


def looping_labels(n: int, first) -> np.ndarray:
    return np.zeros(n, dtype=bool) if first is None else np.arange(n) >= first


# ------------------------------------------------------------------------------------------ (d) rankings
def top_sets(score: np.ndarray, k: int) -> list:
    return [sorted(A.top_idx(row, k).tolist()) for row in np.asarray(score, np.float64)]


def rankings(delta_a, u_proj, ks: dict = KS, k: int = K) -> dict:
    """ks {arm name: k}, e.g. {"P16": 16, "P64": 64, "P256": 256}; k the size of D, A and the signed sets."""
    da, up = np.asarray(delta_a, np.float64), np.asarray(u_proj, np.float64)
    assert da.shape == up.shape and da.ndim == 2 and np.isfinite(da).all() and np.isfinite(up).all(), (da.shape, up.shape)
    p = up * da
    return {"D": top_sets(np.abs(up), k), "A": top_sets(np.abs(da), k), **{name: top_sets(np.abs(p), kk) for name, kk in ks.items()},
            "P64_signed_pos": top_sets(p, k), "P64_signed_neg": top_sets(-p, k), "A_signed": top_sets(da, k)}


def overlap(s1: list, s2: list) -> dict:
    per = [len(set(a) & set(b)) for a, b in zip(s1, s2)]
    return {"total": int(sum(per)), "per_block": per}


def stability(da_odd, da_even, u_proj, k: int = K) -> dict:
    up = np.asarray(u_proj, np.float64)
    po, pe = np.abs(up * np.asarray(da_odd, np.float64)), np.abs(up * np.asarray(da_even, np.float64))
    return {"spearman_per_block": [A.spearman(a, b) for a, b in zip(po, pe)], "top_overlap": overlap(top_sets(po, k), top_sets(pe, k)), "k": k}


# ------------------------------------------------------------------------------------------ (f) KL matching, (g) NLL and KL
def kl_match(kl_at, target: float, c0: float = 1.0, max_steps: int = 12, tol: float = 0.05, factor: float = 2.0) -> dict:
    assert target > 0 and c0 > 0 and factor > 1 and max_steps >= 1, (target, c0, factor, max_steps)
    hist, lo, hi = [], None, None

    def ev(c):
        v = float(kl_at(c))
        assert math.isfinite(v), ("non-finite KL", c, v)
        hist.append([float(c), v])
        return v

    def done(conv):
        c, v = min(hist, key=lambda h: abs(h[1] - target))
        return {"c": c, "kl": v, "target": target, "rel_err": abs(v - target) / target, "converged": conv, "steps": len(hist), "history": hist,
                "tol": tol, "max_steps": max_steps, "factor": factor, "c0": c0}

    c = c0
    while len(hist) < max_steps:
        v = ev(c)
        if abs(v - target) <= tol * target:
            return done(True)
        lo, hi = (c, hi) if v < target else (lo, c)
        if lo is not None and hi is not None:
            break
        c = c * factor if hi is None else c / factor
    while len(hist) < max_steps:
        c = math.sqrt(lo * hi)
        v = ev(c)
        if abs(v - target) <= tol * target:
            return done(True)
        lo, hi = (c, hi) if v < target else (lo, c)
    return done(False)


def nll_kl(logits_ref, logits, tokens) -> dict:
    import torch
    assert logits_ref.shape == logits.shape and logits.dim() == 3 and tuple(tokens.shape) == tuple(logits.shape[:2]), (logits.shape, tokens.shape)
    B = logits.shape[0]
    out = {k: np.zeros(B, dtype=np.float64) for k in ("nll_ref", "nll", "kl")}
    for b in range(B):
        lr = torch.log_softmax(logits_ref[b, :-1].float(), -1)
        la = torch.log_softmax(logits[b, :-1].float(), -1)
        t = tokens[b, 1:].long().to(la.device)[:, None]
        out["kl"][b] = float((lr.exp() * (lr - la)).sum(-1).double().mean())
        out["nll_ref"][b] = float(-lr.gather(-1, t).double().mean())
        out["nll"][b] = float(-la.gather(-1, t).double().mean())
    return out


# ------------------------------------------------------------------------------------------ (h) Kaplan-Meier
def kaplan_meier(onsets: list, cap: int, exact: bool = False) -> dict:
    t = np.array([cap if o is None else o for o in onsets], dtype=np.float64)
    ev = np.array([o is not None for o in onsets], dtype=bool)
    assert t.size > 0 and (t[ev] <= cap).all() and (t >= 0).all(), "onsets outside [0, cap]"
    times, surv, s = [], [], Fraction(1) if exact else 1.0
    for u in np.unique(t[ev]):
        n_risk, d = int((t >= u).sum()), int(((t == u) & ev).sum())
        s *= 1 - Fraction(d, n_risk) if exact else 1.0 - d / n_risk
        times.append(float(u))
        surv.append(s)
    return {"t": times, "s": surv, "n": int(t.size), "n_events": int(ev.sum()), "cap": cap}


def kaplan_meier_median(onsets: list, cap: int) -> dict:
    km = kaplan_meier(onsets, cap, exact=True)
    med = next((t for t, s in zip(km["t"], km["s"]) if s <= Fraction(1, 2)), None)
    return {"median": med, "reached": med is not None, "n": km["n"], "n_events": km["n_events"], "cap": cap}


# ------------------------------------------------------------------------------------------ windows, power
def heldout_windows(docs, tokenizer, n: int, length: int, seed: int, exclude, chunk: int = 1000) -> dict:
    texts = A.read_docs(docs)
    ex = set(int(x) for x in exclude)
    heads, n_tok = [], []
    for s in range(0, len(texts), chunk):
        for ids in tokenizer(texts[s:s + chunk], add_special_tokens=False)["input_ids"]:
            n_tok.append(len(ids))
            heads.append(ids[:length])
    long_enough = [j for j, c in enumerate(n_tok) if c >= length]
    eligible = [j for j in long_enough if j not in ex]
    assert len(eligible) >= n, f"{len(eligible)} eligible documents, {n} needed"
    pick = np.random.default_rng(seed).choice(len(eligible), size=n, replace=False)
    doc_ids = [int(eligible[i]) for i in pick]
    assert not set(doc_ids) & ex
    tokens = np.array([heads[d] for d in doc_ids], dtype=np.int32)
    assert tokens.shape == (n, length), tokens.shape
    return {"tokens": tokens, "doc_ids": doc_ids, "sha256": A.tokens_sha256(tokens), "n_docs": len(texts), "n_long_enough": len(long_enough),
            "n_excluded_long_enough": len(long_enough) - len(eligible), "n_eligible": len(eligible), "n": n, "length": length, "seed": seed,
            "rule": "documents with >= length tokens (add_special_tokens=False) and not among SPEC1's 2,000 window documents; "
                    "default_rng(seed).choice(n_eligible, n, replace=False) in draw order; each window its document's first length tokens"}


def power_halfwidth(d, n: int, z: float = 1.96) -> dict:
    d = np.asarray(d, np.float64)
    sd = float(np.std(d, ddof=1))
    return {"paired_sd": sd, "n_pilot": int(d.size), "n_target": n, "halfwidth": z * sd / math.sqrt(n)}


# ------------------------------------------------------------------------------------------ (i) selfcheck
def selfcheck() -> dict:
    import torch
    g = penalty_gate(64)
    assert g["pass"] and g["failing_input"]["failed"] and g["identity"]["pass"], g
    proc = PresencePenaltyProcessor(PENALTY, 3)
    ids = torch.tensor([[9, 9, 9, 4, 4, 7]])
    sc = torch.zeros(1, 16)
    out = proc(ids, sc)
    assert out[0, 4] == -PENALTY and out[0, 7] == -PENALTY and out[0, 9] == 0 and int((out != 0).sum()) == 2, out
    # onset
    og = onset_gate()
    assert og["pass"] and og["failing_input"]["failed"] and og["value"]["planted"] == (100, 110), og
    assert onset(E.planted_sequence()) == (0, 10) and onset(E.shuffled_copy(E.planted_sequence())) == (None, None)
    noise = [int(t) for t in np.random.default_rng(0).permutation(5000)[:400] + 1000]
    gram = list(range(10))
    for d in (10, 23, 45):
        seq = noise[:50] + gram + noise[50:50 + d - 10] + gram + noise[100:100 + d - 10] + gram + noise[200:260]
        assert onset(seq) == (50, 50 + d), (d, onset(seq))
    seq = noise[:5] + (gram + [55, 56]) * 4
    assert onset(seq) == (5, 17), onset(seq)
    assert onset([7] * 30) == (0, 10) and onset([7] * 29) == (None, None) and onset([]) == (None, None)
    # labels
    assert looping_labels(5, 2).tolist() == [False, False, True, True, True] and not looping_labels(4, None).any()
    # accuracy on three fabricated answers
    assert accuracy("think</think> so \\boxed{\\frac{1}{2}}", "\\frac{1}{2}")
    assert not accuracy("think</think> so \\boxed{3}", "4")
    assert not accuracy("think, \\boxed{4} inside the thinking, never closed", "4")
    f = E.answer_flags([1, 2], "t</think>\\boxed{ 4 }", 32, "4")
    assert accuracy("t</think>\\boxed{ 4 }", "4") == f["exact"]
    # rankings on planted scores: P's top k is the planted columns, D and A differ from it
    W = 300
    rng = np.random.default_rng(1)
    up = rng.uniform(0.1, 0.2, (2, W)) * rng.choice([-1, 1], (2, W))
    da = rng.uniform(0.1, 0.2, (2, W)) * rng.choice([-1, 1], (2, W))
    planted = [sorted(rng.choice(W, 16, replace=False).tolist()) for _ in range(2)]
    for b in range(2):
        up[b, planted[b]] *= 3.0
        da[b, planted[b]] *= 3.0
    big_u = [sorted(set(range(W)) - set(planted[b]))[:16] for b in range(2)]
    for b in range(2):
        up[b, big_u[b]] = 2.0
        da[b, big_u[b]] = 0.001
    r = rankings(da, up, ks={"P16": 16, "P64": 64, "P256": 256}, k=16)
    assert r["P16"] == planted, (r["P16"], planted)
    assert r["D"] == big_u and overlap(r["P16"], r["D"])["total"] == 0, r["D"]
    assert all(len(x) == 256 for x in r["P256"]) and all(set(p) <= set(q) for p, q in zip(r["P16"], r["P64"]))
    sp = [sorted(A.top_idx(up[b] * da[b], 16).tolist()) for b in range(2)]
    sn = [sorted(A.top_idx(-up[b] * da[b], 16).tolist()) for b in range(2)]
    assert r["P64_signed_pos"] == sp and r["P64_signed_neg"] == sn and overlap(sp, sn)["total"] == 0
    st = stability(da, da, up, 16)
    assert st["spearman_per_block"] == [1.0, 1.0] and st["top_overlap"]["total"] == 32
    # KL bisection on a monotone function: KL = a c^2
    m = kl_match(lambda c: 0.3 * c * c, 0.3 * 7.0 ** 2, 1.0, 12, 0.05, 2.0)
    assert m["converged"] and abs(m["kl"] / m["target"] - 1) <= 0.05 and m["steps"] <= 12, m
    m2 = kl_match(lambda c: 0.3 * c * c, 0.3 * 0.2 ** 2, 1.0, 12, 0.05, 2.0)
    assert m2["converged"] and m2["c"] < 0.25, m2
    m3 = kl_match(lambda c: 1.0, 5.0, 1.0, 12, 0.05, 2.0)
    assert not m3["converged"] and m3["steps"] == 12, m3
    # nll_kl
    lg = torch.randn(2, 6, 11)
    tk = torch.randint(0, 11, (2, 6))
    z = nll_kl(lg, lg, tk)
    assert np.allclose(z["kl"], 0, atol=1e-6) and np.allclose(z["nll"], z["nll_ref"])
    ce = [float(torch.nn.functional.cross_entropy(lg[b, :-1], tk[b, 1:])) for b in range(2)]
    assert np.allclose(z["nll"], ce, atol=1e-5), (z["nll"], ce)
    l2 = lg + torch.randn(2, 6, 11)
    z2 = nll_kl(lg, l2, tk)
    p = torch.softmax(lg[0, :-1].double(), -1)
    kl0 = float((p * (p.log() - torch.log_softmax(l2[0, :-1].double(), -1))).sum(-1).mean())
    assert (z2["kl"] > 0).all() and abs(z2["kl"][0] - kl0) < 1e-5, (z2["kl"], kl0)
    # Kaplan-Meier: no censoring before the cap reduces to the empirical CDF
    km = kaplan_meier_median([10, 20, 30, None, None], 100)
    assert km["median"] == 30 and km["reached"], km
    assert kaplan_meier_median([10, None, None], 100)["median"] is None
    tie = list(range(1, 151)) + [None] * 150  # S after the 150th of 300 events is exactly 1/2; the float product prints 0.5000000000000012
    assert kaplan_meier(tie, 1000)["s"][149] > 0.5 and kaplan_meier_median(tie, 1000)["median"] == 150, kaplan_meier_median(tie, 1000)
    k2 = kaplan_meier([5, 5, 9, None], 50)
    assert k2["t"] == [5.0, 9.0] and abs(k2["s"][0] - 0.5) < 1e-12 and abs(k2["s"][1] - 0.25) < 1e-12, k2
    pw = power_halfwidth([1, 0, 1, 0], 300)
    assert abs(pw["halfwidth"] - 1.96 * np.std([1, 0, 1, 0], ddof=1) / math.sqrt(300)) < 1e-12
    return {"penalty": g["value"]["lowered_by"], "onset": og["value"], "kl_match_steps": [m["steps"], m2["steps"], m3["steps"]]}


if __name__ == "__main__":
    print(json.dumps(selfcheck()))
    print("INSTRUMENTS_E2_SELFCHECK_OK")
