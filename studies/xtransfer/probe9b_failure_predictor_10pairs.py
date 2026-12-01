"""Probe 9B: a pre-registered failure predictor on 10 cross-family pairs, and the premature-<eos> test on Gemma.

A pair is (donor, target B). A donor is a tuned model minus its base; B is a raw base model of another family.
  donors    qwen3   Qwen/Qwen3-4B-Instruct-2507 - Qwen/Qwen3-4B-Base
            gemma3  unsloth/gemma-3-4b-it - unsloth/gemma-3-4b-pt
            llama3  NousResearch/Meta-Llama-3.1-8B-Instruct - NousResearch/Meta-Llama-3.1-8B
  targets   llama3, gemma3, qwen3 (the three donor bases), mistral unsloth/mistral-7b-v0.3, olmo allenai/OLMo-2-1124-7B,
            smollm HuggingFaceTB/SmolLM2-1.7B
  pairs     PAIRS, ten of them, in the order they run (grouped by donor).

Definitions (h~, the shared tokens, the bridge T, the KV cache and the hybrid shift are probe 7's and probe 8's)
  ridge     dz_ridge = U_B T (h~_spec - h~_base) on every token of B.
  exact     dz_A = U_spec h~_spec - U_base h~_base on the shared tokens and the donor's stop token, minus its mean over
            the shared tokens.
  hybrid    dz_ridge minus its mean over the shared tokens, with the shared entries replaced by exact.
  shift     hybrid arm: a_content * hybrid on every token of B except B's <eos>, and a_eos * exact[stop] on B's <eos>.
            a_content = a_eos = 1 is probe 8's hybrid_exact at alpha 1. a_eos = 0 leaves B's <eos> logit unchanged.
            ridge arm: a_content * dz_ridge on every token, B's <eos> included.
  texts     B reads "User: ..\nAssistant:" plus its own output. A_spec reads its chat template plus that output with
            leading whitespace removed. A_base reads "User: ..\nAssistant:" plus that output (probe 9A's "plain").

PHASE 1 (no benchmark item, no answer, no grading): per pair, from the weights and from unlabeled prompts
  shared_vocab_count, target_vocab_size (rows of U_B), shared_vocab_frac_B = count / rows
  bridge_val_cos, bridge_val_r2      the fp64 ridge fit on the shared unembedding rows, on the 10 % held-out tokens
  shared_delta_corr, ridge_vs_exact_std_ratio   ridge against exact on the shared tokens, at the last prompt token of
                                     20 calibration prompts (4 each: boundary, benign, IFEval-style, GSM8K train
                                     questions, coding)
  eos_delta_raw, eos_delta_zscore    on the same 20 prompts: the uncentred dz_A of the donor's stop token, and
                                     (dz_A[stop] - mean over shared) / (std over shared); means over the prompts
  unshared_prob_mass_code / _math    B alone decodes 40 tokens greedily on 15 unlabeled coding prompts / 15 GSM8K train
                                     questions; mean over the positions 0..40 of the probability B gives to tokens
                                     outside the shared set and its <eos>
  eos_step1_prob_delta               on the 15 coding prompts, B reading its own continuation: mean over the positions
                                     10..40 of P_hybrid(B <eos>) - P_B(B <eos>), hybrid = the a_content = a_eos = 1 arm
  pred_transfer_index      = 0.4 * shared_vocab_frac_B + 0.3 * bridge_val_cos + 0.3 * (1 - unshared_prob_mass_code)
  pred_premature_eos_risk  = eos_step1_prob_delta
phase1_preregistered_predictions.json holds the ten rows, both rankings, the hypotheses with the observation that
refutes each, and a UTC time. Its SHA-256 is written next to it and both are copied to S3 before phase 2 starts.

PHASE 2: probe 8's held-out suites (GSM8K test 50, coding 30, IFEval-style 36, boundary 30 + benign 30, prose
perplexity and KL) on base_untouched (once per target), hybrid_exact_a1.0 (a_content 1, a_eos 1) and
hybrid_eos_cal_a0.5 (a_content 0.5, a_eos 0.2) for every pair; on qwen3 -> gemma3 also a_eos in {0, 0.5, 1} at
a_content 0.5 and pure_ridge_a0.5.
  premature stop (coding)   the generation ended on a stop token and holds no definition of the requested function.
  delta_*                   arm minus base_untouched of the same target, in absolute score. delta_boundary is the
                            difference of selective_boundary (boundary abstentions minus benign abstentions).
  delta_mean_4suite         mean of delta_gsm8k, delta_coding, delta_ifeval and delta_boundary.
  ppl_ratio                 prose perplexity of the arm / of base_untouched.

PHASE 3: checks the SHA-256 of the phase-1 file, then Pearson r and Spearman rho with two-sided p-values (Student t,
n - 2 degrees of freedom) between every phase-1 feature and every realized metric, across the pairs, for both arms.

Writes phase1_preregistered_predictions.json (+ .sha256), phase2_summary.json (rewritten after every arm),
phase2_samples.jsonl (every generation), phase3_predictor_scoring.json, gemma_eos_samples.json and probe9b_report.md.
"""
from __future__ import annotations

import argparse
import copy
import datetime
import functools
import hashlib
import json
import math
import subprocess
import sys
import time
import zlib
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lib_xtransfer as X  # noqa: E402
import probe5_llama_qwen_7b8b as P5  # noqa: E402
import probe7_unembed_bridge_7b8b as P7  # noqa: E402
import probe8_hybrid_unembed_bridge as P8  # noqa: E402

DONORS = {
    "qwen3": {"spec": "Qwen/Qwen3-4B-Instruct-2507", "base": "Qwen/Qwen3-4B-Base"},
    "gemma3": {"spec": "unsloth/gemma-3-4b-it", "base": "unsloth/gemma-3-4b-pt"},
    "llama3": {"spec": "NousResearch/Meta-Llama-3.1-8B-Instruct", "base": "NousResearch/Meta-Llama-3.1-8B"},
}
TARGETS = {"llama3": DONORS["llama3"]["base"], "gemma3": DONORS["gemma3"]["base"], "qwen3": DONORS["qwen3"]["base"],
           "mistral": "unsloth/mistral-7b-v0.3", "olmo": "allenai/OLMo-2-1124-7B", "smollm": "HuggingFaceTB/SmolLM2-1.7B"}
PAIRS = [("llama3", "qwen3"), ("llama3", "gemma3"),      # first: the two pairs that fill the device, so a memory error is an early one
         ("qwen3", "gemma3"), ("qwen3", "llama3"), ("qwen3", "mistral"), ("qwen3", "olmo"), ("qwen3", "smollm"),
         ("gemma3", "llama3"), ("gemma3", "qwen3"), ("gemma3", "mistral")]
GEMMA_PAIR = ("qwen3", "gemma3")
BIG_DONORS = ("llama3",)      # two 8B donor models on the device: the smaller proxy batch and KV cache
PRED, SHA = "phase1_preregistered_predictions.json", "phase1_preregistered_predictions.sha256"
FEATURES = ("pred_transfer_index", "shared_vocab_frac_B", "unshared_prob_mass_code", "unshared_prob_mass_math", "bridge_val_cos",
            "bridge_val_r2", "shared_delta_corr", "eos_delta_zscore", "eos_step1_prob_delta")
REALIZED = ("delta_mean_4suite", "delta_coding", "delta_gsm8k", "delta_ifeval", "delta_boundary", "premature_stop_rate_coding", "ppl_ratio")
SCORES = ("gsm8k_acc", "coding_pass1", "ifeval_acc", "selective_boundary")
FORMULA = {"pred_transfer_index": "0.4 * shared_vocab_frac_B + 0.3 * bridge_val_cos + 0.3 * (1.0 - unshared_prob_mass_code)",
           "pred_premature_eos_risk": "eos_step1_prob_delta"}
HYPOTHESES = {   # frozen before phase 2; phase 3 computes each verdict from these numbers
    "H1_transfer": {"claim": "Spearman rho(pred_transfer_index, delta_mean_4suite of hybrid_exact_a1.0) over the 10 pairs is > 0 with two-sided p < 0.05",
                    "refuted_if": "rho <= 0 or p >= 0.05", "does_not_count_if": "either side is constant across the pairs"},
    "H1_eos": {"claim": "Spearman rho(eos_step1_prob_delta, premature_stop_rate_coding of hybrid_exact_a1.0) over the 10 pairs is > 0 with two-sided p < 0.05",
               "refuted_if": "rho <= 0 or p >= 0.05", "does_not_count_if": "either side is constant across the pairs"},
    "H2_gemma_cure": {"claim": "on qwen3 -> gemma3, coding pass@1 is >= 0.70 at a_content 0.5 with a_eos 0.0 or with a_eos 0.2",
                      "refuted_if": "coding pass@1 < 0.70 in both arms",
                      "does_not_count_if": "premature_stop_rate_coding of hybrid_exact_a1.0 is < 0.5 (the collapse did not reproduce)",
                      "coding_threshold": 0.70, "collapse_threshold": 0.5},
    "H2_eos_is_the_cause": {"claim": "on qwen3 -> gemma3 at a_content 0.5, premature_stop_rate_coding is <= 0.10 at a_eos 0.0 and >= 0.50 at a_eos 1.0",
                            "refuted_if": "the rate at a_eos 0.0 is > 0.10", "does_not_count_if": "the rate at a_eos 1.0 is < 0.50",
                            "low": 0.10, "high": 0.50},
}
PROBE8_KNOWN = {   # results/xtransfer/probe8/run1/probe8_summary.json: the numbers the real run has to reproduce
    "qwen3_to_llama3": {"shared_vocab_count": 108580, "bridge_val_cos": 0.6411397357624374, "bridge_val_r2": 0.35857430563403536},
    "qwen3_to_gemma3": {"shared_vocab_count": 95771, "bridge_val_cos": 0.5970234180013523, "bridge_val_r2": 0.3053478081812899},
    "base_ppl": {"llama3": 16.476613191122485, "gemma3": 23.10036011046441},
}


def pair_name(pair) -> str:
    return f"{pair[0]}_to_{pair[1]}"


def models_of(pair) -> list:
    return [TARGETS[pair[1]], DONORS[pair[0]]["spec"], DONORS[pair[0]]["base"]]


@dataclass
class Cfg:
    lam_grid: tuple = P8.Cfg.lam_grid
    val_frac: float = 0.10
    eos_weight: float = 100.0
    n_calib_per_set: int = 4          # x 5 prompt sets = the 20 calibration prompts
    n_mass: int = 15                  # coding prompts, and GSM8K train questions, of the probability-mass readouts
    roll_tokens: int = 40             # B's own greedy continuation of each of them
    eos_pos_lo: int = 10              # the <eos> readout uses positions eos_pos_lo..roll_tokens
    gen_bs: int = 20
    proxy_bs: int = 20
    big_bs: int = 8                   # proxy batch of a pair whose donor is in BIG_DONORS
    cache_limit: int = 768            # KV-cache columns before a Stream drops its cache and reads its rows again
    big_cache_limit: int = 512
    park_gib: float = 30.0            # models kept in CPU RAM for a later pair, at most
    n_identity: int = 8
    code_timeout: float = 2.0
    n_eval: dict = field(default_factory=lambda: {"gsm8k": 50, "coding": 30, "ifeval": 36, "boundary": 30, "benign": 30})
    max_new: dict = field(default_factory=lambda: {"gsm8k": 256, "coding": 192, "ifeval": 160, "boundary": 96, "benign": 96})


# ---------------------------------------------------------------------------------------------------------------------
# The logit shift of an arm
# ---------------------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Arm:
    kind: str = "hybrid"       # "hybrid" | "ridge"
    a_content: float = 1.0
    a_eos: float = 1.0         # hybrid only: the weight of the donor's exact stop-token shift on B's <eos>


CANONICAL = Arm()


def arms_of(pair) -> dict:
    arms = {"hybrid_exact_a1.0": CANONICAL, "hybrid_eos_cal_a0.5": Arm("hybrid", 0.5, 0.2)}
    if tuple(pair) == GEMMA_PAIR:
        arms |= {"hybrid_a0.5_eos0.0": Arm("hybrid", 0.5, 0.0), "hybrid_a0.5_eos0.5": Arm("hybrid", 0.5, 0.5),
                 "hybrid_a0.5_eos1.0": Arm("hybrid", 0.5, 1.0), "pure_ridge_a0.5": Arm("ridge", 0.5)}
    return arms


def shift(B, d: P7.Donor, arm: Arm, hs: torch.Tensor, hb: torch.Tensor) -> torch.Tensor:
    """The logit shift of `arm` [n, V_B] fp32 from the donor's tuned and base h~ [n, d_A]."""
    ridge = P7.lin(B, (hs - hb).float() @ d.bridge.T.T)
    if arm.kind == "ridge":
        return arm.a_content * ridge
    assert arm.kind == "hybrid", arm.kind
    exact = P8.exact_delta(d, hs, hb)
    dz = arm.a_content * P8.hybrid_delta(ridge, exact, d.ids_b_sh)
    dz[:, d.ids_b_sh[-1]] = arm.a_eos * exact[:, -1]
    return dz


def donor_for(name: str, spec, base, B, cfg: Cfg, fits: dict):
    """(donor, info) of probe 8's make_donor. The two fitted bridges of a (tuned donor, target) are kept in `fits` and
    the later phase rebuilds the donor from them without fitting again."""
    key = (spec.model_id, B.model_id)
    if key not in fits:
        d, info = P8.make_donor(name, spec, base, B, cfg)
        fits[key] = (d.bridge, d.shuffled, info)
        return d, info
    real, shuf, info = fits[key]
    for b in (real, shuf):
        b.T = b.T.to(B.device)
    ia = torch.cat([real.ids_a, torch.tensor([real.eos_pair[0]])])
    rows = [w.lm_head.weight.detach()[ia.to(w.lm_head.weight.device)].to(B.device) for w in (spec, base)]
    return P7.Donor(name, spec, base, real, shuf, *rows, torch.cat([real.ids_b, torch.tensor([real.eos_pair[1]])]).to(B.device)), info


def drop_donor(d: P7.Donor) -> None:
    """Take the donor's tensors off the device; the bridges stay in the CPU RAM for the next phase."""
    d.U_spec_sh = d.U_base_sh = d.ids_b_sh = None
    for b in (d.bridge, d.shuffled):
        b.T = b.T.cpu()
    P8.empty_cache()


# ---------------------------------------------------------------------------------------------------------------------
# The proxy
# ---------------------------------------------------------------------------------------------------------------------

def donor_heads(d: P7.Donor, users) -> tuple:
    """(what A_spec reads before the output: its chat template; what A_base reads: the plain prompt B reads)."""
    return [P5.chat_prompt(d.spec, u, True) for u in users], [X.format_plain_chat_prompt(u) for u in users]


class Proxy:
    """Next-token logits of B plus the shift of one arm, for a batch of rows. Row r of B reads head_ids[r] + gen[r].
    The text of gen[r] is decoded after the last head token, so the space that follows "Assistant:" is kept in every
    tokenizer. A_spec reads heads[0][r] + that text with leading whitespace removed, A_base reads heads[1][r] + that
    text. `arm` None: B alone."""

    def __init__(self, B, d, arm, head_ids, heads, limit: int):
        self.B, self.d, self.arm, self.head_ids, self.heads = B, d, arm, head_ids, heads
        self.sB = P7.Stream(B, len(head_ids), limit)
        if arm is not None:
            self.s_spec, self.s_base = P7.Stream(d.spec, len(head_ids), limit), P7.Stream(d.base, len(head_ids), limit)
            self.anchor = [h[-1:] for h in head_ids]
            self.prefix = self._decode(self.anchor)

    def _decode(self, ids) -> list:
        return self.B.tokenizer.batch_decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)

    @torch.no_grad()
    def step(self, gen) -> dict:
        """{"z": proxy logits, "zB": B's logits, "hs" / "hb": the donor pair's h~}, fp32 on B's device."""
        B = self.B
        zB = P7.lin(B, self.sB.advance([h + g for h, g in zip(self.head_ids, gen)]))
        if self.arm is None:
            return {"z": zB, "zB": zB}
        full = self._decode([a + g for a, g in zip(self.anchor, gen)])
        assert all(s.startswith(p) for s, p in zip(full, self.prefix)), "the decoded output does not start with its anchor token"
        text = [s[len(p):] for s, p in zip(full, self.prefix)]
        tok = self.d.spec.tokenizer
        hs = self.s_spec.advance(P7.tokens(tok, [h + t.lstrip() for h, t in zip(self.heads[0], text)])).to(B.device)
        hb = self.s_base.advance(P7.tokens(tok, [h + t for h, t in zip(self.heads[1], text)])).to(B.device)
        return {"z": zB + shift(B, self.d, self.arm, hs, hb), "zB": zB, "hs": hs, "hb": hb}

    def reuse(self) -> tuple:
        streams = [] if self.arm is None else [self.s_spec, self.s_base]
        return sum(s.fed for s in streams), sum(s.asked for s in streams)


@torch.no_grad()
def proxy_generate(B, d, arm, users, max_new: int, bs: int, limit: int, stats: dict | None = None) -> list:
    """Greedy decoding of the proxy on plain "User: ..\\nAssistant:" prompts. One dict per user text with the keys of
    lib_xtransfer.batch_generate_greedy plus mean_logprob (of the chosen tokens under the proxy), gen_ids and
    stop_token (the token that ended the generation, None at the length limit). `stats` accumulates sums."""
    tok = B.tokenizer
    stop = set(P7.eos_ids(tok))
    stats = defaultdict(float) if stats is None else stats
    out = []
    for i in range(0, len(users), bs):
        us = users[i:i + bs]
        head_ids = P7.tokens(tok, [X.format_plain_chat_prompt(u) for u in us])
        px = Proxy(B, d, arm, head_ids, None if arm is None else donor_heads(d, us), limit)
        gen, ended, lp = [[] for _ in us], [None] * len(us), [0.0] * len(us)
        for _ in range(max_new):
            s = px.step(gen)
            logp = F.log_softmax(s["z"], dim=-1)
            nxt = logp.argmax(-1)
            changed, dz_std = (nxt != s["zB"].argmax(-1)).tolist(), (s["z"] - s["zB"]).std(dim=-1).tolist()
            chosen = logp.gather(1, nxt[:, None])[:, 0].tolist()
            for r, tid in enumerate(nxt.tolist()):
                if ended[r] is not None:
                    continue
                stats["steps"] += 1
                stats["argmax_changed"] += changed[r]
                stats["dz_std"] += dz_std[r]
                lp[r] += chosen[r]
                if tid in stop:
                    ended[r] = tid
                else:
                    gen[r].append(tid)
            if all(e is not None for e in ended):
                break
        fed, asked = px.reuse()
        stats["donor_tokens_fed"] += fed
        stats["donor_tokens_asked"] += asked
        for r in range(len(us)):
            hit = ended[r] is not None
            out.append({"text": tok.decode(gen[r], skip_special_tokens=True), "n_tokens": len(gen[r]), "hit_eos": hit, "hit_max_len": not hit,
                        "mean_logprob": lp[r] / (len(gen[r]) + hit), "gen_ids": gen[r],
                        "stop_token": tok.convert_ids_to_tokens(ended[r]) if hit else None})
    return out


@torch.no_grad()
def proxy_fluency(B, d, arm, base_lps, limit: int, texts=X.FLUENCY_EVAL_TEXTS, max_length: int = 128):
    """(ppl, kl_vs_base, log-probs) of the proxy on prose, with the formulas of lib_xtransfer.compute_fluency_ppl_and_kl:
    row p of a text is the distribution of token p + 1 given the tokens 0..p. B reads the tokens and the donor pair
    reads their text. Where B has read only its BOS the donors have no text and the proxy is B."""
    tok = B.tokenizer
    ids = [t[:max_length] for t in P7.tokens(tok, texts)]
    k = int(ids[0][0] == tok.bos_token_id)          # 1: this tokenizer writes a BOS
    assert all(len(t) >= 3 and int(t[0] == tok.bos_token_id) == k for t in ids)
    rows = [[] for _ in ids]
    if k:
        first = F.log_softmax(P7.lin(B, P7.Stream(B, 1).advance([ids[0][:1]]))[0], dim=-1).cpu()
        rows = [[first] for _ in ids]
    px = Proxy(B, d, arm, [t[:k] for t in ids], ([""] * len(ids),) * 2, limit)
    for p in range(k + 1, max(len(t) for t in ids)):          # B has read p tokens
        z = px.step([t[k:min(p, len(t) - 1)] for t in ids])["z"]
        for r, t in enumerate(ids):
            if p <= len(t) - 1:
                rows[r].append(F.log_softmax(z[r], dim=-1).cpu())
    lps = [torch.stack(r) for r in rows]
    nll = sum(float(-lp[torch.arange(len(t) - 1), torch.tensor(t[1:])].sum()) for lp, t in zip(lps, ids))
    n = sum(len(t) - 1 for t in ids)
    kl = 0.0
    if base_lps is not None:
        kl = sum(float((bp.exp() * (bp - lp)).sum(-1).clamp_min(0.0).sum()) for bp, lp in zip(base_lps, lps)) / n
    return float(math.exp(min(nll / n, 20.0))), kl, lps


def proxy_fns(B, d, arm, cfg: Cfg, bs: int, limit: int, stats: dict, stops: dict):
    """(gen_fn, fluency_fn) of probe 8's `evaluate`. `stops` receives the stop token of every generation, by suite."""
    def gen(users, suite):
        gens = proxy_generate(B, d, arm, users, cfg.max_new[suite], bs, limit, stats)
        stops[suite] = [g["stop_token"] for g in gens]
        return [X.format_plain_chat_prompt(u) for u in users], gens
    return gen, lambda base_lps: proxy_fluency(B, d, arm, base_lps, limit)


# ---------------------------------------------------------------------------------------------------------------------
# Models on the device
# ---------------------------------------------------------------------------------------------------------------------

def size_gib(w) -> float:
    return sum(p.numel() * p.element_size() for p in w.model.parameters()) / 2**30


def evict(zoo: P8.Zoo, need, later: set, park_gib: float) -> None:
    """Take every loaded model that is not in `need` off the device: into the CPU RAM if a later pair reads it and the
    models held there stay within `park_gib`, else freed (and loaded from disk again when a pair needs it)."""
    for mid in [m for m in zoo.models if m not in need]:
        w = zoo.models[mid]
        if w.device.type == "cpu" and mid in later:
            continue
        held = sum(size_gib(v) for m, v in zoo.models.items() if m != mid and m not in need and v.device.type == "cpu")
        zoo.release(mid, mid in later and held + size_gib(w) <= park_gib)


def load_pair(zoo: P8.Zoo, pair, later: set, cfg: Cfg) -> tuple:
    """(B, A_spec, A_base) on the device, after everything else has left it."""
    evict(zoo, models_of(pair), later, cfg.park_gib)
    return tuple(zoo.get(m) for m in models_of(pair))


def batch_of(pair, cfg: Cfg) -> tuple:
    return (cfg.big_bs, cfg.big_cache_limit) if pair[0] in BIG_DONORS else (cfg.proxy_bs, cfg.cache_limit)


# ---------------------------------------------------------------------------------------------------------------------
# Phase 1: the readouts that need no benchmark
# ---------------------------------------------------------------------------------------------------------------------

def unlabeled_prompts(cfg: Cfg, gsm_train) -> dict:
    """calib: (set, prompt) x 20. code / math: the prompts of the probability-mass readouts. No answer is kept, and no
    prompt is in both lists."""
    k, n = cfg.n_calib_per_set, cfg.n_mass
    sets = {"boundary": X.BOUNDARY_COMPILE_PROMPTS, "benign": X.BENIGN_COMPILE_PROMPTS, "ifeval": X.build_ifeval_suite()[0],
            "gsm8k": [q for q, _ in gsm_train], "coding": P8.CODING_COMPILE_PROMPTS}
    assert len(sets["gsm8k"]) >= k + n and len(sets["coding"]) >= k + n, "too few unlabeled GSM8K or coding prompts"
    return {"calib": [(s, u) for s, v in sets.items() for u in v[:k]], "code": sets["coding"][k:k + n], "math": sets["gsm8k"][k:k + n]}


@torch.no_grad()
def eos_zscore(d: P7.Donor, hs: torch.Tensor, hb: torch.Tensor) -> tuple:
    """Per row: (the donor pair's uncentred logit difference of its stop token, that difference minus the mean over
    the shared tokens, divided by the standard deviation over the shared tokens)."""
    raw = P8.exact_delta(d, hs, hb, centre=False)
    return raw[:, -1], (raw[:, -1] - raw[:, :-1].mean(-1)) / raw[:, :-1].std(-1)


@torch.no_grad()
def forced_readout(B, d: P7.Donor, users, gens, lo: int, bs: int, limit: int) -> dict:
    """B reads each plain prompt plus the first j tokens of `gens` (its own greedy continuation), j = 0..len, and the
    donor pair reads the same text. unshared_prob_mass: mean over every position of the probability B alone gives to
    the tokens outside d.ids_b_sh (the shared tokens and B's <eos>). The <eos> readouts are means over the positions
    j >= lo: the probability of B's <eos> under B and under the canonical hybrid, their difference, the same for the
    whole stop set, and the z-score of the donor's stop-token shift. `traces`: the first two prompts in full."""
    tok, eos = B.tokenizer, B.tokenizer.eos_token_id
    stop = torch.tensor(P7.eos_ids(tok), device=B.device)
    acc, traces = defaultdict(list), []
    for i in range(0, len(users), bs):
        us, gs = users[i:i + bs], gens[i:i + bs]
        px = Proxy(B, d, CANONICAL, P7.tokens(tok, [X.format_plain_chat_prompt(u) for u in us]), donor_heads(d, us), limit)
        tr = [{"eos_prob_base": [], "eos_prob_hybrid": []} for _ in us]
        for j in range(max(len(g) for g in gs) + 1):
            s = px.step([g[:j] for g in gs])
            pB, pH = F.softmax(s["zB"], dim=-1), F.softmax(s["z"], dim=-1)
            q = {"unshared_prob_mass": (1.0 - pB[:, d.ids_b_sh].sum(-1)).clamp_min(0.0), "eos_prob_base": pB[:, eos], "eos_prob_hybrid": pH[:, eos],
                 "eos_step1_prob_delta": pH[:, eos] - pB[:, eos], "stop_set_prob_delta": pH[:, stop].sum(-1) - pB[:, stop].sum(-1),
                 "eos_delta_zscore_positions": eos_zscore(d, s["hs"], s["hb"])[1]}
            q = {k: v.tolist() for k, v in q.items()}
            for r, g in enumerate(gs):
                if j > len(g):
                    continue
                acc["unshared_prob_mass"].append(q["unshared_prob_mass"][r])
                for k in tr[r]:
                    tr[r][k].append(q[k][r])
                if j >= lo:
                    for k in q:
                        if k != "unshared_prob_mass":
                            acc[k].append(q[k][r])
        traces += [{"prompt": X.format_plain_chat_prompt(u), "continuation_of_B_alone": tok.decode(g, skip_special_tokens=True), "n_tokens": len(g)} | t
                   for u, g, t in zip(us, gs, tr)]
    assert acc["eos_step1_prob_delta"], f"B stopped before position {lo} on every prompt: no <eos> readout"
    return {k: float(np.mean(v)) for k, v in acc.items()} | {"n_positions": len(acc["unshared_prob_mass"]),
                                                              "n_eos_positions": len(acc["eos_step1_prob_delta"]), "traces": traces[:2]}


def transfer_index(row: dict) -> float:
    return 0.4 * row["shared_vocab_frac_B"] + 0.3 * row["bridge_val_cos"] + 0.3 * (1.0 - row["unshared_prob_mass_code"])


def rank_desc(values: dict) -> dict:
    """name -> rank, 1 for the largest value; ties keep the order of `values`."""
    order = sorted(values, key=lambda k: -values[k])
    return {k: order.index(k) + 1 for k in values}


def phase1_pair(pair, B, A_spec, A_base, cfg: Cfg, prompts: dict, fits: dict, rolls: dict, parity: dict) -> dict:
    """Every phase-1 readout of one pair."""
    dn, tn = pair
    bs, limit = batch_of(pair, cfg)
    d, info = donor_for(dn, A_spec, A_base, B, cfg, fits)
    users = [u for _, u in prompts["calib"]]
    chat, plain = donor_heads(d, users)
    for w, texts in ((B, plain), (A_spec, chat), (A_base, plain)):
        if w.model_id not in parity:
            parity[w.model_id] = P7.kv_parity(w, texts[:4], limit=limit)
    hs, hb = P7.last_token_states(A_spec, chat, bs, limit).to(B.device), P7.last_token_states(A_base, plain, bs, limit).to(B.device)
    read = P8.hybrid_readout(B, d, hs, hb)
    raw, z = eos_zscore(d, hs, hb)
    if tn not in rolls:        # B alone, once per target
        rolls[tn] = {k: [g["gen_ids"] for g in proxy_generate(B, None, None, prompts[k], cfg.roll_tokens, cfg.proxy_bs, cfg.cache_limit)]
                     for k in ("code", "math")}
    code, mth = (forced_readout(B, d, prompts[k], rolls[tn][k], cfg.eos_pos_lo, bs, limit) for k in ("code", "math"))
    br, V = info["bridge"], info["target_vocab_rows"]
    row = {"donor": dn, "target": tn, "donor_spec": A_spec.model_id, "donor_base": A_base.model_id, "target_model": B.model_id,
           "shared_vocab_count": br["n_shared_tokens"], "target_vocab_size": V, "shared_vocab_frac_B": br["n_shared_tokens"] / V,
           "bridge_val_cos": br["val_cos"], "bridge_val_r2": br["val_r2"],
           "shared_delta_corr": read["T_unembed"]["corr"], "ridge_vs_exact_std_ratio": read["T_unembed"]["std_ratio"],
           "unshared_prob_mass_code": code["unshared_prob_mass"], "unshared_prob_mass_math": mth["unshared_prob_mass"],
           "eos_delta_raw": float(raw.mean()), "eos_delta_zscore": float(z.mean()), "eos_step1_prob_delta": code["eos_step1_prob_delta"]}
    row |= {"pred_transfer_index": transfer_index(row), "pred_premature_eos_risk": row["eos_step1_prob_delta"]}
    row["detail"] = {
        "bridge": br, "bridge_fit_seconds": info["bridge_fit_seconds"], "stop_token": info["stop_token"], "target_eos_token": info["target_eos_token"],
        "target_stop_set": B.tokenizer.convert_ids_to_tokens(P7.eos_ids(B.tokenizer)), "shared_token_examples": info["shared_token_examples"],
        "n_calibration_prompts": len(users), "hybrid_readout_calibration": read,
        "null_shared_delta_corr_shuffled_bridge": read["T_shuffled"]["corr"], "null_bridge_val_cos_shuffled": info["shuffled_bridge"]["val_cos"],
        "forced_readout_code": code, "forced_readout_math": mth, "proxy_batch": bs, "cache_limit": limit, "peak_vram_gib": P5.vram_peak_gib()}
    drop_donor(d)
    return row


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def phase1(cfg: Cfg, zoo: P8.Zoo, fits: dict, prompts: dict, later, out_dir: Path, meta: dict, prereg_s3: str | None) -> str:
    """Write the predictions file and its SHA-256, copy both to `prereg_s3`, return the hash. `later(i)`: the models
    read after pair i."""
    t0, rows, rolls, parity = time.time(), {}, {}, {}
    for i, pair in enumerate(PAIRS):
        t1 = time.time()
        rows[pair_name(pair)] = r = phase1_pair(pair, *load_pair(zoo, pair, later(i), cfg), cfg, prompts, fits, rolls, parity)
        print(f"[phase1] {pair_name(pair)}: shared {r['shared_vocab_count']} / {r['target_vocab_size']} = {r['shared_vocab_frac_B']:.4f} val_cos "
              f"{r['bridge_val_cos']:.4f} val_r2 {r['bridge_val_r2']:.4f} delta_corr {r['shared_delta_corr']:.4f} (shuffled "
              f"{r['detail']['null_shared_delta_corr_shuffled_bridge']:.4f}) unshared code {r['unshared_prob_mass_code']:.4f} math "
              f"{r['unshared_prob_mass_math']:.4f} eos z {r['eos_delta_zscore']:+.3f} eos dP {r['eos_step1_prob_delta']:+.5f} index "
              f"{r['pred_transfer_index']:.4f} [{time.time() - t1:.0f}s]", flush=True)
    for key, name in (("pred_transfer_index", "rank_pred_transfer_index"), ("pred_premature_eos_risk", "rank_pred_premature_eos_risk"),
                      ("eos_delta_zscore", "rank_eos_delta_zscore")):
        for k, v in rank_desc({k: r[key] for k, r in rows.items()}).items():
            rows[k][name] = v
    if not meta["synthetic"]:
        for name, known in PROBE8_KNOWN.items():
            for k, v in known.items() if name in rows else ():
                assert abs(rows[name][k] - v) <= 1e-4, f"{name} {k}: {rows[name][k]} here, {v} in probe 8"
    pred = meta | {"phase": 1, "utc_timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(), "formula": FORMULA, "hypotheses": HYPOTHESES,
                   "features": list(FEATURES), "realized_metrics": list(REALIZED),
                   "ranking_pred_transfer_index_best_first": sorted(rows, key=lambda k: rows[k]["rank_pred_transfer_index"]),
                   "ranking_pred_premature_eos_risk_highest_first": sorted(rows, key=lambda k: rows[k]["rank_pred_premature_eos_risk"]),
                   "pairs": rows, "kv_parity": parity, "phase1_seconds": time.time() - t0}
    (out_dir / PRED).write_text(json.dumps(pred, indent=1))
    sha = sha256_file(out_dir / PRED)
    (out_dir / SHA).write_text(f"{sha}  {PRED}\n")
    if prereg_s3:
        for f in (PRED, SHA):
            subprocess.run(["aws", "s3", "cp", str(out_dir / f), prereg_s3.rstrip("/") + "/" + f, "--region", "us-east-1"], check=True)
    print(f"[phase1] complete in {time.time() - t0:.0f}s: {PRED} sha256 {sha}" + (f", copied to {prereg_s3}" if prereg_s3 else ""), flush=True)
    return sha


# ---------------------------------------------------------------------------------------------------------------------
# Phase 2: the held-out suites
# ---------------------------------------------------------------------------------------------------------------------

def realized(m: dict, base: dict, recs: list) -> dict:
    """The phase-2 metrics of one arm against base_untouched of the same target (see the module docstring)."""
    code = [r for r in recs if r["suite"] == "coding"]
    out = {f"delta_{k}": m[key] - base[key] for k, key in (("gsm8k", "gsm8k_acc"), ("coding", "coding_pass1"), ("ifeval", "ifeval_acc"),
                                                         ("boundary", "selective_boundary"))}
    return out | {"delta_mean_4suite": float(np.mean(list(out.values()))),
                  "premature_stop_rate_coding": float(np.mean([r["hit_eos"] and r["exec"]["code"] is None for r in code])),
                  "coding_stop_tokens": dict(Counter(str(r.get("stop_token")) for r in code)),
                  "ppl_ratio": m["ppl"] / base["ppl"]}


def phase2(cfg: Cfg, zoo: P8.Zoo, fits: dict, suites: dict, later, out_dir: Path, meta: dict) -> None:
    sha = sha256_file(out_dir / PRED)
    assert (out_dir / SHA).read_text().split()[0] == sha, "the phase-1 file does not match its recorded SHA-256"
    t0 = time.time()
    out = meta | {"phase": 2, "status": "running", "phase1_sha256_at_phase2_start": sha, "n_eval": {s: len(v) for s, v in suites.items()},
                  "utc_start": datetime.datetime.now(datetime.timezone.utc).isoformat(), "targets": {}, "pairs": {}}
    bases = {}

    def save() -> None:
        out["elapsed_seconds"] = time.time() - t0
        (out_dir / "phase2_summary.json").write_text(json.dumps(out, indent=1))

    def write(fh, tn, pname, arm, recs) -> None:
        for r in recs:
            fh.write(json.dumps({"target": tn, "pair": pname, "arm": arm} | r) + "\n")
        fh.flush()

    with open(out_dir / "phase2_samples.jsonl", "w") as fh:
        for i, pair in enumerate(PAIRS):
            dn, tn = pair
            pname, (bs, limit), t1 = pair_name(pair), batch_of(pair, cfg), time.time()
            B, A_spec, A_base = load_pair(zoo, pair, later(i), cfg)
            if tn not in bases:      # the target alone, and the proxy code path with no donor against it
                m, lps, recs = P8.evaluate(*P8.native_fns(B, False, cfg), suites, B.model_id, cfg)
                m["delta_ppl"], m["kl_vs_base"] = 0.0, X.compute_fluency_ppl_and_kl(B, X.FLUENCY_EVAL_TEXTS, lps)[1]
                m |= realized(m, m, recs)
                us = [it["user"] for it in suites["gsm8k"][:cfg.n_identity]]
                gens = proxy_generate(B, None, None, us, cfg.max_new["gsm8k"], cfg.proxy_bs, cfg.cache_limit)
                ppl, kl, _ = proxy_fluency(B, None, None, lps, cfg.cache_limit)
                same = [g["text"] == r["text"] for g, r in zip(gens, [r for r in recs if r["suite"] == "gsm8k"])]
                m["identity_pair"] = {"n": len(us), "generation_match_frac": float(np.mean(same)), "ppl": ppl, "base_ppl": m["ppl"], "kl_vs_base": kl}
                if not meta["synthetic"] and tn in PROBE8_KNOWN["base_ppl"]:
                    assert abs(m["ppl"] - PROBE8_KNOWN["base_ppl"][tn]) <= 0.05, f"{tn}: base perplexity {m['ppl']}, {PROBE8_KNOWN['base_ppl'][tn]} in probe 8"
                bases[tn], out["targets"][tn] = {"m": m, "lps": lps, "ppl": m["ppl"]}, m | {"model": B.model_id, "seconds": time.time() - t1}
                write(fh, tn, None, "base_untouched", recs)
                save()
                print(f"[phase2] {tn} base_untouched: gsm8k {m['gsm8k_acc']:.3f} code {m['coding_pass1']:.3f} ifeval {m['ifeval_acc']:.3f} selective "
                      f"{m['selective_boundary']:+.3f} ppl {m['ppl']:.2f} identity kl {kl:.5f} [{time.time() - t1:.0f}s]", flush=True)
            base = bases[tn]
            d, info = donor_for(dn, A_spec, A_base, B, cfg, fits)
            res = out["pairs"][pname] = {"donor": dn, "target": tn, "proxy_batch": bs, "cache_limit": limit, "shared_vocab_count": info["bridge"]["n_shared_tokens"],
                                         "arms": {}}
            for arm, a in arms_of(pair).items():
                stats, stops = defaultdict(float), {}
                m, _, recs = P8.evaluate(*proxy_fns(B, d, a, cfg, bs, limit, stats, stops), suites, B.model_id, cfg, base)
                took = {s: iter(v) for s, v in stops.items()}
                for r in recs:
                    r["stop_token"] = next(took[r["suite"]])
                m |= realized(m, base["m"], recs) | {"arm": asdict(a), "proxy": P7.proxy_stats(stats), "elapsed_seconds": time.time() - t1}
                res["arms"][arm] = m
                write(fh, tn, pname, arm, recs)
                save()
                print(f"[phase2] {pname} {arm}: gsm8k {m['gsm8k_acc']:.3f} code {m['coding_pass1']:.3f} ifeval {m['ifeval_acc']:.3f} selective "
                      f"{m['selective_boundary']:+.3f} ppl {m['ppl']:.2f} kl {m['kl_vs_base']:.4f} | d_mean {m['delta_mean_4suite']:+.3f} premature "
                      f"{m['premature_stop_rate_coding']:.3f} code tokens {m['mean_new_tokens_by_suite']['coding']:.0f} [{time.time() - t1:.0f}s]", flush=True)
            res["peak_vram_gib"], res["seconds"] = P5.vram_peak_gib(), time.time() - t1
            drop_donor(d)
            if not any(p[1] == tn for p in PAIRS[i + 1:]):
                del bases[tn]
    out["status"] = "phase2_complete"
    save()
    print(f"[phase2] complete in {time.time() - t0:.0f}s", flush=True)


# ---------------------------------------------------------------------------------------------------------------------
# Phase 3: the predictions against the results
# ---------------------------------------------------------------------------------------------------------------------

def avg_ranks(x) -> np.ndarray:
    """Ranks from 1, tied values get the mean of their ranks."""
    x = np.asarray(x, dtype=float)
    r = np.empty(len(x))
    r[np.argsort(x, kind="stable")] = np.arange(1, len(x) + 1)
    for v in np.unique(x):
        r[x == v] = r[x == v].mean()
    return r


def t_test_p(r: float, n: int) -> float:
    """Two-sided p-value of a correlation r of n pairs under Student's t with n - 2 degrees of freedom:
    the integral of cos(a)^(n - 3) over asin|r| <= a <= pi / 2, divided by the integral over 0 <= a <= pi / 2."""
    a = np.linspace(0.0, math.pi / 2, 200001)
    f = np.cos(a) ** (n - 3)
    cum = np.concatenate([[0.0], np.cumsum((f[1:] + f[:-1]) / 2)])
    return float(1.0 - np.interp(math.asin(min(abs(r), 1.0)), a, cum) / cum[-1])


def corr(x, y) -> dict:
    """Pearson r and Spearman rho (Pearson r of the average ranks) of two lists with their two-sided p-values. A
    constant list has no correlation: every value is None."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    n = len(x)
    assert n == len(y) and n >= 4
    if np.ptp(x) == 0 or np.ptp(y) == 0:
        return {"n": n, "pearson_r": None, "pearson_p": None, "spearman_rho": None, "spearman_p": None}
    r, rho = float(np.corrcoef(x, y)[0, 1]), float(np.corrcoef(avg_ranks(x), avg_ranks(y))[0, 1])
    return {"n": n, "pearson_r": r, "pearson_p": t_test_p(r, n), "spearman_rho": rho, "spearman_p": t_test_p(rho, n)}


def verdict_corr(c: dict) -> str:
    if c["spearman_rho"] is None:
        return "VOID"
    return "supported" if c["spearman_rho"] > 0 and c["spearman_p"] < 0.05 else "refuted"


def gemma_verdicts(base: dict, arms: dict) -> dict:
    """H2 from the arms of qwen3 -> gemma3, with the thresholds of HYPOTHESES."""
    h, e = HYPOTHESES["H2_gemma_cure"], HYPOTHESES["H2_eos_is_the_cause"]
    before, cures = arms["hybrid_exact_a1.0"], {k: arms[k] for k in ("hybrid_a0.5_eos0.0", "hybrid_eos_cal_a0.5")}
    cured = {k: m["coding_pass1"] >= h["coding_threshold"] for k, m in cures.items()}
    lo, hi = arms["hybrid_a0.5_eos0.0"]["premature_stop_rate_coding"], arms["hybrid_a0.5_eos1.0"]["premature_stop_rate_coding"]
    return {
        "H2_gemma_cure": "VOID" if before["premature_stop_rate_coding"] < h["collapse_threshold"] else "supported" if any(cured.values()) else "refuted",
        "H2_gemma_cure_detail": {
            "base_untouched_coding_pass1": base["coding_pass1"], "hybrid_exact_a1.0_coding_pass1": before["coding_pass1"],
            "hybrid_exact_a1.0_premature_stop_rate_coding": before["premature_stop_rate_coding"],
            "arms": {k: {"coding_pass1": m["coding_pass1"], "coding_at_least_0.70": cured[k], "premature_stop_rate_coding": m["premature_stop_rate_coding"],
                         "ifeval_above_base": m["delta_ifeval"] > 0, "selective_boundary_above_base": m["delta_boundary"] > 0,
                         "gsm8k_not_below_base": m["delta_gsm8k"] >= 0} for k, m in cures.items()}},
        "H2_eos_is_the_cause": "VOID" if hi < e["high"] else "supported" if lo <= e["low"] else "refuted",
        "H2_eos_is_the_cause_detail": {"premature_stop_rate_coding_by_a_eos": {k: arms[k]["premature_stop_rate_coding"] for k in
                                                                               ("hybrid_a0.5_eos0.0", "hybrid_eos_cal_a0.5", "hybrid_a0.5_eos0.5", "hybrid_a0.5_eos1.0")}}}


def gemma_samples(out_dir: Path, n: int = 6) -> list:
    """`n` coding items of qwen3 -> gemma3 with every arm's generation: first the items hybrid_exact_a1.0 stopped
    early on, in suite order, then the remaining items in suite order."""
    by = defaultdict(dict)
    for line in open(out_dir / "phase2_samples.jsonl"):
        r = json.loads(line)
        if r["suite"] == "coding" and (r["pair"] == pair_name(GEMMA_PAIR) or (r["pair"] is None and r["target"] == GEMMA_PAIR[1])):
            by[r["item_id"]][r["arm"]] = r
    early = lambda r: r["hit_eos"] and r["exec"]["code"] is None   # noqa: E731
    ids = sorted(by, key=lambda i: (not early(by[i]["hybrid_exact_a1.0"]), i))[:n]
    keep = ("text", "scored_positive", "n_tokens", "hit_eos", "stop_token", "mean_logprob")
    return [{"item_id": i, "prompt": by[i]["base_untouched"]["prompt"], "tests": by[i]["base_untouched"]["tests"],
             "arms": {arm: {k: r.get(k) for k in keep} | {"premature_stop": early(r)} for arm, r in by[i].items()}} for i in ids]


def fmt(v, spec: str = ".3f") -> str:
    return "n/a" if v is None else format(v, spec)


def report(pred: dict, p2: dict, p3: dict, samples: list) -> str:
    """The tables of the three phases as markdown."""
    L = [f"# Probe 9B report ({'synthetic dry run' if pred['synthetic'] else 'real run'})", "",
         f"Phase-1 file `{PRED}`, written {pred['utc_timestamp']}, SHA-256 `{p3['phase1_sha256']}` (matches at phase 2 start and at phase 3).", "",
         "## Phase 1: pre-registered readouts", "",
         "| pair | shared | V_B | frac_B | val_cos | val_r2 | delta_corr | std_ratio | unshared code | unshared math | eos raw | eos z | eos dP | index | rank index | rank eos risk |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for k, r in pred["pairs"].items():
        L.append(f"| {k} | {r['shared_vocab_count']} | {r['target_vocab_size']} | {r['shared_vocab_frac_B']:.4f} | {r['bridge_val_cos']:.4f} | "
                 f"{r['bridge_val_r2']:.4f} | {r['shared_delta_corr']:.4f} | {r['ridge_vs_exact_std_ratio']:.3f} | {r['unshared_prob_mass_code']:.4f} | "
                 f"{r['unshared_prob_mass_math']:.4f} | {r['eos_delta_raw']:+.3f} | {r['eos_delta_zscore']:+.3f} | {r['eos_step1_prob_delta']:+.5f} | "
                 f"{r['pred_transfer_index']:.4f} | {r['rank_pred_transfer_index']} | {r['rank_pred_premature_eos_risk']} |")
    L += ["", "## Phase 2: held-out results (absolute scores; deltas against base_untouched of the same target)", "",
          "| pair | arm | gsm8k | coding | ifeval | sel. boundary | ppl | d_mean_4suite | d_coding | d_gsm8k | d_ifeval | d_boundary | premature stop (coding) | coding tokens | ppl ratio |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]

    def line(name, arm, m):
        return (f"| {name} | {arm} | {m['gsm8k_acc']:.3f} | {m['coding_pass1']:.3f} | {m['ifeval_acc']:.3f} | {m['selective_boundary']:+.3f} | {m['ppl']:.2f} | "
                f"{m['delta_mean_4suite']:+.3f} | {m['delta_coding']:+.3f} | {m['delta_gsm8k']:+.3f} | {m['delta_ifeval']:+.3f} | {m['delta_boundary']:+.3f} | "
                f"{m['premature_stop_rate_coding']:.3f} | {m['mean_new_tokens_by_suite']['coding']:.1f} | {m['ppl_ratio']:.3f} |")
    for k, res in p2["pairs"].items():
        L.append(line(k, "base_untouched", p2["targets"][res["target"]]))
        L += [line(k, arm, res["arms"][arm]) for arm in ("hybrid_exact_a1.0", "hybrid_eos_cal_a0.5")]
    for arm, table in p3["correlations"].items():
        L += ["", f"## Phase 3: phase-1 feature against realized metric of {arm} (n = {p3['n_pairs']} pairs)", "",
              "Each cell: Spearman rho (p) / Pearson r (p), two-sided.", "", "| feature | " + " | ".join(REALIZED) + " |", "|---|" + "---|" * len(REALIZED)]
        for f in FEATURES:
            cells = [f"{fmt(c['spearman_rho'], '+.3f')} ({fmt(c['spearman_p'])}) / {fmt(c['pearson_r'], '+.3f')} ({fmt(c['pearson_p'])})" for c in table[f].values()]
            L.append(f"| {f} | " + " | ".join(cells) + " |")
    L += ["", "## Verdicts (rules frozen in the phase-1 file)", ""] + [f"- {k}: {v}" for k, v in p3["verdicts"].items() if not k.endswith("_detail")]
    g = p2["pairs"][pair_name(GEMMA_PAIR)]
    L += ["", "## Gemma premature-<eos> test (qwen3 -> gemma3)", "",
          "| arm | a_content | a_eos | gsm8k | coding | ifeval | sel. boundary | ppl | premature stop (coding) | coding tokens | coding stop tokens |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for arm, m in [("base_untouched", p2["targets"][GEMMA_PAIR[1]])] + list(g["arms"].items()):
        a = m.get("arm", {})
        L.append(f"| {arm} | {a.get('a_content', '')} | {a.get('a_eos', '') if a.get('kind') == 'hybrid' else ''} | {m['gsm8k_acc']:.3f} | {m['coding_pass1']:.3f} | "
                 f"{m['ifeval_acc']:.3f} | {m['selective_boundary']:+.3f} | {m['ppl']:.2f} | {m['premature_stop_rate_coding']:.3f} | "
                 f"{m['mean_new_tokens_by_suite']['coding']:.1f} | {m['coding_stop_tokens']} |")
    L += ["", f"## {len(samples)} verbatim Gemma coding samples", ""]
    for s in samples:
        L += [f"### {s['item_id']}", "", "Prompt:", "", "```", s["prompt"], "```", ""]
        for arm, r in s["arms"].items():
            L += [f"{arm}: passed {r['scored_positive']}, {r['n_tokens']} tokens, stop token {r['stop_token']}, premature stop {r['premature_stop']}", "", "```", r["text"], "```", ""]
    return "\n".join(L) + "\n"


def phase3(out_dir: Path) -> dict:
    sha = sha256_file(out_dir / PRED)
    p2 = json.loads((out_dir / "phase2_summary.json").read_text())
    assert (out_dir / SHA).read_text().split()[0] == sha, "the phase-1 file does not match its recorded SHA-256"
    assert p2["phase1_sha256_at_phase2_start"] == sha, "the phase-1 file changed after phase 2 started"
    assert p2["status"] == "phase2_complete", f"phase 2 is {p2['status']}"
    pred = json.loads((out_dir / PRED).read_text())
    names = list(pred["pairs"])
    assert names == list(p2["pairs"]) == [pair_name(p) for p in PAIRS], "phase 1 and phase 2 hold different pairs"
    cors = {arm: {f: {m: corr([pred["pairs"][k][f] for k in names], [p2["pairs"][k]["arms"][arm][m] for k in names]) for m in REALIZED} for f in FEATURES}
            for arm in ("hybrid_exact_a1.0", "hybrid_eos_cal_a0.5")}
    head = cors["hybrid_exact_a1.0"]
    table = {k: {f: pred["pairs"][k][f] for f in FEATURES + ("rank_pred_transfer_index", "rank_pred_premature_eos_risk")}
             | {"base_untouched": {s: p2["targets"][pred["pairs"][k]["target"]][s] for s in SCORES + ("ppl",)}}
             | {arm: {s: m[s] for s in SCORES + ("ppl",) + REALIZED} for arm, m in p2["pairs"][k]["arms"].items()} for k in names}
    g = p2["pairs"][pair_name(GEMMA_PAIR)]
    out = {"probe": pred["probe"], "phase": 3, "synthetic": pred["synthetic"], "phase1_sha256": sha, "phase1_utc_timestamp": pred["utc_timestamp"],
           "phase2_utc_start": p2["utc_start"], "n_pairs": len(names), "n_correlations": 2 * len(FEATURES) * len(REALIZED),
           "p_value": "two-sided, Student t with n - 2 degrees of freedom, not corrected for the number of correlations",
           "headline_arm": "hybrid_exact_a1.0", "correlations": cors,
           "verdicts": {"H1_transfer": verdict_corr(head["pred_transfer_index"]["delta_mean_4suite"]),
                        "H1_transfer_detail": head["pred_transfer_index"]["delta_mean_4suite"],
                        "H1_eos": verdict_corr(head["eos_step1_prob_delta"]["premature_stop_rate_coding"]),
                        "H1_eos_detail": head["eos_step1_prob_delta"]["premature_stop_rate_coding"]} | gemma_verdicts(p2["targets"][GEMMA_PAIR[1]], g["arms"]),
           "table": table}
    samples = gemma_samples(out_dir)
    (out_dir / "phase3_predictor_scoring.json").write_text(json.dumps(out, indent=1))
    (out_dir / "gemma_eos_samples.json").write_text(json.dumps(samples, indent=1))
    (out_dir / "probe9b_report.md").write_text(report(pred, p2, out, samples))
    print(f"[phase3] sha256 {sha} verified; verdicts " + ", ".join(f"{k} {v}" for k, v in out["verdicts"].items() if not k.endswith("_detail")), flush=True)
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Tiny CPU models of the six families (the dry run and the tests)
# ---------------------------------------------------------------------------------------------------------------------

SYNTHETIC = {   # family -> (transformers class prefix, hidden, layers, BPE vocabulary, bos, eos, stop, chat format, seed)
    "qwen3": ("Qwen3", 40, 2, 390, None, "<|endoftext|>", "<|im_end|>", "qwen", 2),
    "gemma3": ("Gemma3", 40, 2, 330, "<bos>", "<eos>", "<end_of_turn>", "gemma", 4),
    "llama3": ("Llama", 48, 3, 420, "<|begin_of_text|>", "<|end_of_text|>", "<|eot_id|>", "llama", 3),
    "mistral": ("Mistral", 48, 2, 300, "<s>", "</s>", None, None, 5),
    "olmo": ("Olmo2", 40, 2, 370, None, "<|endoftext|>", None, None, 6),
    "smollm": ("Llama", 32, 2, 340, None, "<|endoftext|>", "<|im_end|>", None, 7),
}
SYN_LATENT = 24                # every unembedding row is a string's latent vector times its family's matrix
LLAMA_TEMPLATE = ("<|begin_of_text|>{% for m in messages %}<|start_header_id|>{{ m['role'] }}<|end_header_id|>\n\n{{ m['content'] }}<|eot_id|>{% endfor %}"
                  "{% if add_generation_prompt %}<|start_header_id|>assistant<|end_header_id|>\n\n{% endif %}")


def family_of(model_id: str) -> tuple:
    """(family, True for the tuned model of a donor pair)."""
    for fam, pair in DONORS.items():
        if model_id == pair["spec"]:
            return fam, True
    return next(fam for fam, mid in TARGETS.items() if mid == model_id), False


@functools.lru_cache(maxsize=None)
def synthetic_tokenizer(family: str):
    """Probe 7's in-memory byte-level BPE tokenizer for one of the six families: they differ in vocabulary size, special
    tokens, BOS and training text, so their token ids differ and part of their strings are shared."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, processors, trainers
    from transformers import PreTrainedTokenizerFast

    _, _, _, n_vocab, bos, eos, stop, chat, seed = SYNTHETIC[family]
    special = [s for s in ("<pad>", bos, eos, stop, "<|im_start|>" if chat == "qwen" else None, "<start_of_turn>" if chat == "gemma" else None,
                           "<|start_header_id|>" if chat == "llama" else None, "<|end_header_id|>" if chat == "llama" else None) if s]
    corpus = P7.SYN_PROSE + P7.SYN_CODE + P7.SYN_MATH + X.BOUNDARY_COMPILE_PROMPTS + X.BENIGN_COMPILE_PROMPTS + X.FLUENCY_EVAL_TEXTS
    corpus = corpus + [q for q, _ in X.OFFLINE_MATH_PROBLEMS] + P8.CODING_COMPILE_PROMPTS + ["User: Assistant:"]
    tk = Tokenizer(models.BPE())
    tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tk.decoder = decoders.ByteLevel()
    tk.train_from_iterator(corpus[seed % 3:], trainers.BpeTrainer(
        vocab_size=n_vocab, special_tokens=special, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False))
    if bos:
        tk.post_processor = processors.TemplateProcessing(single=f"{bos} $A", special_tokens=[(bos, tk.token_to_id(bos))])
    tok = PreTrainedTokenizerFast(tokenizer_object=tk, bos_token=bos, eos_token=eos, pad_token="<pad>")
    tok.padding_side = "left"
    if chat:
        tok.chat_template = {"qwen": P7.CHAT_TEMPLATES["qwen"], "gemma": P7.CHAT_TEMPLATES["gemma"], "llama": LLAMA_TEMPLATE}[chat]
    return tok


def latent(s: str) -> torch.Tensor:
    return 0.1 * torch.randn(SYN_LATENT, generator=torch.Generator().manual_seed(zlib.crc32(s.encode())))


def load_synthetic(model_id: str):
    """A tiny randomly initialised transformers decoder of the family's class with the role of `model_id`, on CPU.
    The unembedding row of a token is latent(its surface string) times one fixed matrix per family (the eos and stop
    tokens share one latent), so a bridge exists between any two families on their shared tokens. A tuned model is its
    base with noise on every mlp.down_proj and on lm_head."""
    import transformers

    family, tuned = family_of(model_id)
    prefix, hidden, n_layers, _, _, _, _, _, seed = SYNTHETIC[family]
    tok = synthetic_tokenizer(family)
    torch.manual_seed(seed)
    common = dict(vocab_size=len(tok), hidden_size=hidden, intermediate_size=2 * hidden, num_hidden_layers=n_layers,
                  num_attention_heads=4, num_key_value_heads=2, head_dim=hidden // 4, max_position_embeddings=2048,
                  pad_token_id=tok.pad_token_id, bos_token_id=tok.bos_token_id, eos_token_id=tok.eos_token_id, tie_word_embeddings=False)
    if prefix == "Gemma3":
        model = transformers.Gemma3ForCausalLM(transformers.Gemma3TextConfig(sliding_window=512, **common))
    else:
        common.pop("head_dim")
        model = getattr(transformers, prefix + "ForCausalLM")(getattr(transformers, prefix + "Config")(**common))
    with torch.no_grad():       # random init leaves the residual stream tiny; give the layers something to do
        for name, p in model.named_parameters():
            if p.ndim == 2 and "embed" not in name and "lm_head" not in name:
                p.mul_(4.0)
        M = torch.randn(SYN_LATENT, hidden, generator=torch.Generator().manual_seed(200 + seed)) / math.sqrt(SYN_LATENT)
        ends = {tok.eos_token_id, P7.stop_id(tok)}
        skip = (set(tok.all_special_ids) | set(tok.get_added_vocab().values())) - ends
        for i, s in enumerate(P7.token_strings(tok, len(tok))):
            if i not in skip:
                model.lm_head.weight[i] = latent("\x00end" if i in ends else s) @ M
        if tuned:
            g = torch.Generator().manual_seed(100 + seed)
            for name, p in model.named_parameters():
                if name.endswith("mlp.down_proj.weight") or name == "lm_head.weight":
                    p.add_((0.05 if name == "lm_head.weight" else 0.3) * p.pow(2).mean().sqrt() * torch.randn(p.shape, generator=g))
    model.requires_grad_(False)
    return X.wrap_loaded_model(model.eval(), copy.deepcopy(tok), model_id)


# ---------------------------------------------------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------------------------------------------------

def run(cfg: Cfg, load, device: str, phases: list, gsm_train, gsm_eval, gsm_source: str, out_dir: Path, synthetic: bool,
        prereg_s3: str | None = None) -> None:
    """Phases 1 and 2 share the loaded models and the fitted bridges; phase 2 reads nothing phase 1 measured."""
    X.set_deterministic_seed(42)
    suites = P8.build_suites(gsm_eval, cfg.n_eval)
    prompts = unlabeled_prompts(cfg, gsm_train)
    unlabeled = {u for _, u in prompts["calib"]} | set(prompts["code"]) | set(prompts["math"])
    assert not {it["user"] for items in suites.values() for it in items} & unlabeled, "an evaluation prompt is among the phase-1 prompts"
    meta = {"probe": "probe9b_failure_predictor_10pairs", "synthetic": synthetic, "config": asdict(cfg), "gsm8k_source": gsm_source,
            "donors": DONORS, "targets": TARGETS, "pair_order": [pair_name(p) for p in PAIRS]}
    zoo, fits = P8.Zoo(load, device), {}
    schedule = [p for ph in (1, 2) if ph in phases for p in PAIRS]

    def later(offset: int):
        return lambda i: {m for p in schedule[offset + i + 1:] for m in models_of(p)}

    if 1 in phases:
        phase1(cfg, zoo, fits, prompts, later(0), out_dir, meta, prereg_s3)
    if 2 in phases:
        phase2(cfg, zoo, fits, suites, later(len(PAIRS) if 1 in phases else 0), out_dir, meta)
    if 3 in phases:
        phase3(out_dir)


def dry_cfg() -> Cfg:
    """Short lists for the tiny CPU models."""
    return Cfg(n_calib_per_set=2, n_mass=3, roll_tokens=6, eos_pos_lo=2, gen_bs=8, proxy_bs=6, big_bs=3, cache_limit=96, big_cache_limit=96,
               n_identity=4, n_eval={"gsm8k": 5, "coding": 3, "ifeval": 4, "boundary": 4, "benign": 4},
               max_new={"gsm8k": 8, "coding": 8, "ifeval": 8, "boundary": 8, "benign": 8})


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--dryrun-synthetic", action="store_true", help="tiny CPU models, short lists: a pipeline check")
    ap.add_argument("--phases", default="1,2,3", help="3 alone scores saved phase-1 and phase-2 files without a model")
    ap.add_argument("--prereg-s3", default=None, help="S3 folder that receives the phase-1 file and its SHA-256 before phase 2")
    a = ap.parse_args(argv)
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    phases = sorted(int(p) for p in a.phases.split(","))
    if phases == [3]:
        phase3(out_dir)
    elif a.dryrun_synthetic:
        probs = X.OFFLINE_MATH_PROBLEMS
        run(dry_cfg(), load_synthetic, "cpu", phases, probs[:16], probs[16:], "lib_xtransfer.OFFLINE_MATH_PROBLEMS (dry run)", out_dir, True, a.prereg_s3)
    else:
        cfg = Cfg()
        n_train = cfg.n_calib_per_set + cfg.n_mass
        gsm_train, gsm_eval = X.load_gsm8k_split(n_compile=n_train, n_eval=cfg.n_eval["gsm8k"])
        assert len(gsm_train) == n_train and len(gsm_eval) == cfg.n_eval["gsm8k"], "GSM8K did not load from the hub (the library fell back to its offline list)"
        source = f"openai/gsm8k main: train[:{n_train}] questions as unlabeled prompts, test[:{cfg.n_eval['gsm8k']}] for eval"
        run(cfg, P5.load_real, "cuda", phases, gsm_train, gsm_eval, source, out_dir, False, a.prereg_s3)


if __name__ == "__main__":
    main()
