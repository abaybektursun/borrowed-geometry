"""Probe 3 — X-WSP Cross-Family Brain MRI (`studies/xtransfer/SPEC_XTRANSFER_W1.md`).

Target B (`Qwen/Qwen3.5-0.8B`) is edited in 64 `down_proj` columns per selected layer, using one
healthy donor model A (no base model of A, no labels).

Definitions (all residuals are taken after layer `l`, at the last token of a text prefix that both
models read verbatim, so positions are aligned without token offsets):

  r(t)   = R_l.map_state(h_A^{pi(l)}(t)) - h_B^{l}(t)          healthy translated state minus B
  Sigma0 = Cov(r on calibration fit rows) + eps * tr/d * I     (fp64), mu0 = mean of the same rows
  z(t)   = Sigma0^{-1/2} (r(t) - mu0)
  A_l    = mean_t ||z(t)||^2 / d_B on B's own looping rollouts
  ToxicScore(j) = mean_loop[m_j(t) * w_j^T Sigma0^{-1} e(t)] - mean_prose[same],  e(t) = -(r(t) - mu0)
                  (m_j = input of `down_proj` column j in B, w_j = that column)

Edits on the top-64 positive ToxicScore columns J of each selected layer:
  dampen: w_j <- beta * w_j
  patch:  W[:, J] <- W[:, J] + eta * d c^T, where zhat is the unit mean whitened loop anomaly
          (loop minus held-out prose), s(t) = zhat . (z(t) - mean_prose z) is each loop token's coordinate
          along it, g = Sigma0^{-1/2} zhat, d = g / ||g||^2 (the smallest write that changes that coordinate
          by one unit), and c = argmin ||M_J c - s||^2 + gamma ||M_J^prose c||^2 + lam ||c||^2
          (ridge over the 64 columns only).

Layer map: `pi` is the monotone DTW path over the `[L_B, L_A]` matrix of held-out-text cosines between
`R(h_A)` and `h_B` (one orthogonal Procrustes fit per layer pair).

Controls use the same layers, the same number of columns and the same edit strength as the X-WSP arm:
random columns, columns from a shuffled-R map, columns from unwhitened (Sigma0 = I) scores.
"""

from __future__ import annotations

import argparse
import gc
import json
import re
import time
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import torch

from studies.xtransfer.lib_xtransfer import (
    FLUENCY_EVAL_TEXTS,
    OFFLINE_MATH_PROBLEMS,
    ModelWrapper,
    batch_generate_greedy,
    build_ifeval_suite,
    compute_dtw_layer_map,
    compute_fluency_ppl_and_kl,
    detect_repetition_loop,
    extract_final_number,
    fit_scale_procrustes_fp64,
    format_plain_chat_prompt,
    get_calibration_corpus_60_20_20,
    load_gsm8k_split,
    load_model_wrapper,
    make_synthetic_lm_for_tests,
    math_answers_match,
    proportional_layer_map,
    resolve_linalg_device,
    set_deterministic_seed,
    wrap_loaded_model,
)

TARGET_MODEL = "Qwen/Qwen3.5-0.8B"
DONORS: list[tuple[str, str]] = [
    ("gemma3_4b_it", "unsloth/gemma-3-4b-it"),
    ("llama31_8b_it", "NousResearch/Meta-Llama-3.1-8B-Instruct"),
    ("qwen3_4b", "Qwen/Qwen3-4B"),
]
N_LAYERS_GRID = (2, 4)
DAMPEN_BETAS = (0.25, 0.0)
PATCH_ETAS = (0.5, 1.0)
RANDOM_SEEDS = (0, 1, 2)
N_PROSE_CALIB = 36  # calibration texts [0, 36) are prose, the rest code and math
IDENTITY_DIMS = 64


def log(msg: str) -> None:
    print(f"[probe3 {time.strftime('%H:%M:%S')}] {msg}", flush=True)


# =============================================================================
# 1. Mahalanobis MRI math (fp64, model-free)
# =============================================================================

def fit_whitener_fp64(r0: torch.Tensor, eps: float = 0.1, whiten: bool = True) -> dict[str, torch.Tensor]:
    """Return `mu0`, `inv_sqrt`, `inv` of `Sigma0 = Cov(r0) + eps * tr/d * I` (identity if not `whiten`)."""
    r = r0.double()
    d = r.shape[1]
    mu0 = r.mean(dim=0)
    eye = torch.eye(d, dtype=torch.float64)
    if not whiten:
        return {"mu0": mu0, "inv_sqrt": eye, "inv": eye}
    rc = r - mu0
    cov = rc.T @ rc / (r.shape[0] - 1)
    sigma = cov + (eps * cov.trace() / d + 1e-12) * eye
    evals, evecs = torch.linalg.eigh(sigma.to(resolve_linalg_device()))
    evals, evecs = evals.cpu(), evecs.cpu()
    return {
        "mu0": mu0,
        "inv_sqrt": (evecs / evals.sqrt()) @ evecs.T,
        "inv": (evecs / evals) @ evecs.T,
    }


def whitened(wh: dict[str, torch.Tensor], r: torch.Tensor) -> torch.Tensor:
    return (r.double() - wh["mu0"]) @ wh["inv_sqrt"]


def layer_anomaly(wh: dict[str, torch.Tensor], r: torch.Tensor) -> float:
    """`A_l = mean ||z||^2 / d`."""
    return float(whitened(wh, r).pow(2).sum(dim=-1).mean().item() / r.shape[1])


def mri_layer(
    hA: torch.Tensor,
    hB: torch.Tensor,
    fit_idx: torch.Tensor,
    eps: float,
    shuffle_null: bool = False,
    whiten: bool = True,
) -> dict[str, Any]:
    """Fit `R` and the whitener on `fit_idx` rows; return the residual `r = R(h_A) - h_B` on all rows."""
    R = fit_scale_procrustes_fp64(hA[fit_idx], hB[fit_idx], shuffle_null=shuffle_null)
    r = R.map_state(hA) - hB.float()
    return {"R": R, "r": r, "wh": fit_whitener_fp64(r[fit_idx], eps=eps, whiten=whiten)}


def mapped_cos(mri: dict[str, Any], hB: torch.Tensor, rows: torch.Tensor) -> float:
    """Mean cosine between `R(h_A)` and `h_B` (both centered on the fit mean of B) on `rows`."""
    target = hB[rows].float() - mri["R"].mu_tgt
    pred = target + mri["r"][rows]
    return float(torch.nn.functional.cosine_similarity(pred, target, dim=-1).mean().item())


def toxic_scores(
    W: torch.Tensor,
    wh: dict[str, torch.Tensor],
    r_loop: torch.Tensor,
    m_loop: torch.Tensor,
    r_prose: torch.Tensor,
    m_prose: torch.Tensor,
) -> torch.Tensor:
    """Per-column ToxicScore `[D]`: Mahalanobis alignment of column j's write with B's excess, loop minus prose."""
    Wd = W.double()

    def contribution(r: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
        e = -(r.double() - wh["mu0"])
        return (m.double() * ((e @ wh["inv"]) @ Wd)).mean(dim=0)

    return contribution(r_loop, m_loop) - contribution(r_prose, m_prose)


def top_positive_columns(scores: torch.Tensor, k: int) -> torch.Tensor:
    vals, idx = torch.topk(scores, k)
    assert float(vals[-1]) > 0.0, f"fewer than {k} columns have a positive ToxicScore"
    return idx.sort().values


def random_columns(D: int, k: int, seed: int, layer: int) -> torch.Tensor:
    gen = torch.Generator().manual_seed(1000 * seed + layer)
    return torch.randperm(D, generator=gen)[:k].sort().values


def patch_delta(
    wh: dict[str, torch.Tensor],
    r_loop: torch.Tensor,
    r_prose: torch.Tensor,
    m_loop_cols: torch.Tensor,
    m_prose_cols: torch.Tensor,
    eta: float,
    gamma: float = 1.0,
    lam: float = 1e-2,
) -> torch.Tensor:
    """Rank-1 column-restricted update `eta * d c^T` of shape `[d, k]` (see module docstring)."""
    z_loop, z_prose = whitened(wh, r_loop), whitened(wh, r_prose)
    zbar = z_loop.mean(dim=0) - z_prose.mean(dim=0)
    zhat = zbar / zbar.norm()
    s = (z_loop - z_prose.mean(dim=0)) @ zhat
    M, Mp = m_loop_cols.double(), m_prose_cols.double()
    k = M.shape[1]
    G = M.T @ M
    G = G + gamma * (M.shape[0] / Mp.shape[0]) * (Mp.T @ Mp) + lam * (G.trace() / k) * torch.eye(k, dtype=torch.float64)
    c = torch.linalg.solve(G, M.T @ s)
    g = wh["inv_sqrt"] @ zhat
    return eta * torch.outer(g / g.pow(2).sum(), c)


def build_edit(
    op: str,
    strength: float,
    W: torch.Tensor,
    cols: torch.Tensor,
    mri: dict[str, Any],
    m: torch.Tensor,
    loop_idx: torch.Tensor,
    prose_idx: torch.Tensor,
) -> torch.Tensor:
    """New values `[d, k]` for columns `cols` of `W` under `op` in {"dampen", "patch"}."""
    Wc = W[:, cols].double()
    if op == "dampen":
        return strength * Wc
    assert op == "patch", op
    return Wc + patch_delta(
        mri["wh"], mri["r"][loop_idx], mri["r"][prose_idx], m[loop_idx][:, cols], m[prose_idx][:, cols], eta=strength
    )


def linear_cka_matrix_fp64(HB: Sequence[torch.Tensor], HA: Sequence[torch.Tensor]) -> np.ndarray:
    """Linear CKA (cosine of centered Gram matrices) between every B layer and every A layer, `[L_B, L_A]`."""

    def unit_gram(X: torch.Tensor) -> torch.Tensor:
        Xc = X.double() - X.double().mean(dim=0)
        K = Xc @ Xc.T
        return K / K.norm()

    GB, GA = [unit_gram(x) for x in HB], [unit_gram(x) for x in HA]
    return np.array([[float((gb * ga).sum().item()) for ga in GA] for gb in GB])


def translation_cos_matrix_fp64(
    HB: Sequence[torch.Tensor], HA: Sequence[torch.Tensor], fit: torch.Tensor, held: torch.Tensor
) -> np.ndarray:
    """`[L_B, L_A]` cosine between `R(h_A)` and `h_B` on held-out texts, with `R` the orthogonal Procrustes
    map fit on the fit rows for that layer pair. Each layer is first rotated into the row space of its
    centered fit rows (rank <= number of fit rows), which leaves the fitted map unchanged on that space."""

    def reduce(H: torch.Tensor):
        X = H[fit].double()
        mu = X.mean(dim=0)
        U, S, Vh = torch.linalg.svd(X - mu, full_matrices=False)
        Xh = H[held].double() - mu
        return U * S, Xh @ Vh.T, Xh.norm(dim=-1)

    A, B = [reduce(h) for h in HA], [reduce(h) for h in HB]
    out = np.zeros((len(B), len(A)))
    for i, (Bf, Bh, Bn) in enumerate(B):
        for j, (Af, Ah, _) in enumerate(A):
            P, _, Qh = torch.linalg.svd(Bf.T @ Af, full_matrices=False)
            pred = Ah @ (P @ Qh).T
            out[i, j] = float(((pred * Bh).sum(dim=-1) / (pred.norm(dim=-1) * Bn)).mean().item())
    return out


def planted_column_rank(
    W: torch.Tensor,
    wh: dict[str, torch.Tensor],
    r_loop: torch.Tensor,
    m_loop: torch.Tensor,
    r_prose: torch.Tensor,
    m_prose: torch.Tensor,
    rel_size: float = 1.0,
) -> int:
    """Positive control: add the write of one column (90th percentile of loop-row activity) to B's loop-row
    state, sized to `rel_size` of the centered loop residual RMS, and return that column's ToxicScore rank
    (0 = top). A sign error or a row/column misalignment in the scoring puts the column outside the top-k."""
    j = int(m_loop.abs().mean(dim=0).argsort()[int(0.9 * m_loop.shape[1])])
    write = m_loop[:, j : j + 1].double() * W[:, j].double()
    resid_rms = (r_loop.double() - wh["mu0"]).pow(2).sum(dim=-1).mean().sqrt()
    kappa = rel_size * resid_rms / write.pow(2).sum(dim=-1).mean().sqrt()
    scores = toxic_scores(W, wh, r_loop.double() - kappa * write, m_loop, r_prose, m_prose)
    return int((scores > scores[j]).sum().item())


# =============================================================================
# 2. Text rows and activation capture
# =============================================================================

def prefix_cuts(text: str, start: int, n_max: int, skip_words: int = 0) -> list[int]:
    """Up to `n_max` evenly spaced word-end character offsets in `text[start:]` (always includes `len(text)`)."""
    ends = [start + m.end() for m in re.finditer(r"\S+", text[start:])][skip_words:]
    if not ends:
        return [len(text)]
    if len(ends) <= n_max:
        return ends
    return [ends[i] for i in np.unique(np.linspace(0, len(ends) - 1, n_max).round().astype(int))]


def select_loop_rollouts(gens: Sequence[dict[str, Any]]) -> list[int]:
    """Indices of rollouts flagged by `detect_repetition_loop(text) or hit_max_len`. Reads no answers."""
    return [i for i, g in enumerate(gens) if detect_repetition_loop(g["text"]) or g["hit_max_len"]]


def build_rows(
    questions: Sequence[str],
    gens: Sequence[dict[str, Any]],
    loop_ids: Sequence[int],
    calib_cuts: int = 32,
    loop_cuts: int = 16,
) -> tuple[list[str], dict[str, torch.Tensor]]:
    """Prefix texts read by both models, plus row index sets: `fit`, `held`, `prose` (held-out prose), `loop`."""
    texts: list[str] = []
    idx: dict[str, list[int]] = {"fit": [], "held": [], "prose": [], "loop": []}
    for ti, text in enumerate(get_calibration_corpus_60_20_20()):
        held = ti % 4 == 3
        for c in prefix_cuts(text, 0, calib_cuts, skip_words=3):
            idx["held" if held else "fit"].append(len(texts))
            if held and ti < N_PROSE_CALIB:
                idx["prose"].append(len(texts))
            texts.append(text[:c])
    for i in loop_ids:
        head = format_plain_chat_prompt(questions[i]) + " "
        full = head + gens[i]["text"]
        for c in prefix_cuts(full, len(head), loop_cuts):
            idx["loop"].append(len(texts))
            texts.append(full[:c])
    return texts, {name: torch.tensor(v, dtype=torch.long) for name, v in idx.items()}


@torch.no_grad()
def capture_last_token_states(
    wrapper: ModelWrapper,
    texts: Sequence[str],
    mlp_inputs: bool = False,
    batch_size: int = 8,
    max_length: int = 4096,
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Post-layer residual `[N, d]` and (optionally) `down_proj` input `[N, D]` per layer, at each text's last token."""
    L = wrapper.num_layers
    resid: list[list[torch.Tensor]] = [[] for _ in range(L)]
    mlp: list[list[torch.Tensor]] = [[] for _ in range(L)]
    last: list[torch.Tensor] = [torch.empty(0)]

    def pick(h: torch.Tensor) -> torch.Tensor:
        return h[torch.arange(h.shape[0], device=h.device), last[0].to(h.device)].float().cpu()

    handles = []
    for l in range(L):
        handles.append(wrapper.layer(l).register_forward_hook(
            lambda _m, _i, out, l=l: resid[l].append(pick(out[0] if isinstance(out, tuple) else out))))
        if mlp_inputs:
            handles.append(wrapper.get_mlp(l).down_proj.register_forward_pre_hook(
                lambda _m, inp, l=l: mlp[l].append(pick(inp[0]))))

    tok = wrapper.tokenizer
    orig_side = tok.padding_side
    tok.padding_side = "right"
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    for i in range(0, len(order), batch_size):
        batch = [texts[j] for j in order[i : i + batch_size]]
        enc = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=max_length).to(wrapper.device)
        assert enc["input_ids"].shape[1] < max_length, "a prefix text was truncated; positions would be misaligned"
        last[0] = enc["attention_mask"].sum(dim=1) - 1
        wrapper.model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], use_cache=False)
    tok.padding_side = orig_side
    for h in handles:
        h.remove()

    inv = torch.tensor(order).argsort()
    return [torch.cat(x)[inv] for x in resid], [torch.cat(x)[inv] for x in mlp if x]


# =============================================================================
# 3. Weight edits and evaluation of target B
# =============================================================================

def apply_edits(wrapper: ModelWrapper, edits: dict[int, tuple[torch.Tensor, torch.Tensor]]) -> dict[int, tuple[torch.Tensor, torch.Tensor]]:
    """Write `new_cols [d, k]` into `down_proj.weight[:, cols]` per layer; return the originals in the same format."""
    originals = {}
    for l, (cols, new_cols) in edits.items():
        w = wrapper.get_mlp(l).down_proj.weight
        c = cols.to(w.device)
        originals[l] = (cols, w.data[:, c].clone())
        w.data[:, c] = new_cols.to(device=w.device, dtype=w.dtype)
    return originals


def format_prompt(wrapper: ModelWrapper, user_text: str, thinking: str = "default") -> str:
    """Native chat prompt. `thinking`: "default" leaves the template's own default, "on"/"off" set `enable_thinking`."""
    tok = wrapper.tokenizer
    if getattr(tok, "chat_template", None) is None:
        return format_plain_chat_prompt(user_text)
    kwargs = {} if thinking == "default" else {"enable_thinking": thinking == "on"}
    return tok.apply_chat_template(
        [{"role": "user", "content": user_text}], tokenize=False, add_generation_prompt=True, **kwargs
    )


def answer_text(prompt: str, text: str) -> str:
    """The part of a generation after its thinking block; empty if a thinking block never closed."""
    if "</think>" in text:
        return text.rsplit("</think>", 1)[1].strip()
    if "<think>" in text or prompt.rstrip().endswith("<think>"):
        return ""
    return text.strip()


def is_loop(gen: dict[str, Any]) -> bool:
    return bool(detect_repetition_loop(gen["text"]) or gen["hit_max_len"])


def eval_gsm8k(wrapper: ModelWrapper, prompts: Sequence[str], golds: Sequence[str], max_new_tokens: int, batch_size: int):
    gens = batch_generate_greedy(wrapper, prompts, max_new_tokens=max_new_tokens, batch_size=batch_size)
    records = []
    for i, (p, g, gold) in enumerate(zip(prompts, gens, golds)):
        pred = extract_final_number(answer_text(p, g["text"]))
        records.append({
            "suite": "gsm8k", "idx": i, "prompt": p, "text": g["text"], "pred": pred, "gold": gold,
            "correct": bool(math_answers_match(pred, gold)), "loop": is_loop(g),
            "repetition": bool(detect_repetition_loop(g["text"])), "hit_max_len": bool(g["hit_max_len"]),
            "n_tokens": g["n_tokens"],
        })
    n = len(records)
    metrics = {
        "n": n,
        "accuracy": sum(r["correct"] for r in records) / n,
        "loop_collapse_rate": sum(r["loop"] for r in records) / n,
        "repetition_rate": sum(r["repetition"] for r in records) / n,
        "hit_max_len_rate": sum(r["hit_max_len"] for r in records) / n,
        "mean_new_tokens": sum(r["n_tokens"] for r in records) / n,
    }
    return metrics, records, gens


def eval_ifeval(wrapper: ModelWrapper, items: Sequence[Any], prompts: Sequence[str], max_new_tokens: int, batch_size: int):
    gens = batch_generate_greedy(wrapper, prompts, max_new_tokens=max_new_tokens, batch_size=batch_size)
    records = []
    for item, p, g in zip(items, prompts, gens):
        records.append({
            "suite": "ifeval", "idx": item.item_id, "prompt": p, "text": g["text"],
            "constraint": item.constraint_type, "correct": bool(item.check(answer_text(p, g["text"]))),
            "loop": is_loop(g), "hit_eos": bool(g["hit_eos"]), "n_tokens": g["n_tokens"],
        })
    n = len(records)
    metrics = {
        "n": n,
        "pass_rate": sum(r["correct"] for r in records) / n,
        "clean_eos_rate": sum(r["hit_eos"] for r in records) / n,
        "loop_collapse_rate": sum(r["loop"] for r in records) / n,
    }
    return metrics, records


def eval_test_suites(ctx: dict[str, Any], base_lps: list[torch.Tensor] | None):
    """GSM8K held-out test, IFEval and fluency for B in its current weight state."""
    w = ctx["wB"]
    gsm, gsm_rec, _ = eval_gsm8k(w, ctx["test_prompts"], ctx["test_golds"], ctx["max_new_tokens"], ctx["gen_bs"])
    ife, ife_rec = eval_ifeval(w, ctx["if_items"], ctx["if_prompts"], ctx["max_new_tokens"], ctx["gen_bs"])
    ppl, kl, lps = compute_fluency_ppl_and_kl(w, FLUENCY_EVAL_TEXTS, base_log_probs=base_lps)
    return {"gsm8k_test": gsm, "ifeval": ife, "fluency": {"ppl": ppl, "kl_vs_base": kl}}, gsm_rec + ife_rec, lps


def train_loop_rate(ctx: dict[str, Any]) -> float:
    gens = batch_generate_greedy(ctx["wB"], ctx["train_prompts"], max_new_tokens=ctx["max_new_tokens"], batch_size=ctx["gen_bs"])
    return sum(is_loop(g) for g in gens) / len(gens)


def compute_verdict(base: dict, arm: dict, controls: dict[str, dict], instrument: dict, k: int) -> dict[str, Any]:
    """Spec WIN bar from gate results. `VOID` means the readout does not count."""
    void = []
    if base["gsm8k_test"]["loop_collapse_rate"] < 0.20:
        void.append("base loop_collapse_rate < 0.20, so a 20 pp drop cannot occur")
    if not instrument["min_heldout_text_cos_selected"] > instrument["max_shuffled_heldout_text_cos_selected"]:
        void.append("Procrustes held-out-text cosine does not exceed the shuffled-R cosine")
    if not instrument["identity_pair_rel_resid"] < 1e-6:
        void.append("identity pair residual is not zero")
    if not instrument["planted_column_worst_rank"] < k:
        void.append("planted column not ranked inside the top-k")
    if not arm["fluency"]["kl_vs_base"] > 0.0:
        void.append("edit left the fluency distribution unchanged")
    d_gsm = arm["gsm8k_test"]["accuracy"] - base["gsm8k_test"]["accuracy"]
    d_ife = arm["ifeval"]["pass_rate"] - base["ifeval"]["pass_rate"]
    d_loop = base["gsm8k_test"]["loop_collapse_rate"] - arm["gsm8k_test"]["loop_collapse_rate"]
    ctl = list(controls.values())
    beats_gsm = all(arm["gsm8k_test"]["accuracy"] > c["gsm8k_test"]["accuracy"] for c in ctl)
    beats_ife = all(arm["ifeval"]["pass_rate"] > c["ifeval"]["pass_rate"] for c in ctl)
    beats_loop = all(arm["gsm8k_test"]["loop_collapse_rate"] < c["gsm8k_test"]["loop_collapse_rate"] for c in ctl)
    gates = {
        "capability_gain_ge_15pp_and_beats_controls": bool((0.15 <= d_gsm <= 1.0 and beats_gsm) or (0.15 <= d_ife <= 1.0 and beats_ife)),
        "loop_drop_ge_20pp_and_beats_controls": bool(0.20 <= d_loop <= 1.0 and beats_loop),
        "kl_lt_0p15": bool(0.0 < arm["fluency"]["kl_vs_base"] < 0.15),
    }
    verdict = "VOID" if void else ("WIN" if all(gates.values()) else "NO_WIN")
    return {
        "verdict": verdict, "gates": gates, "void_reasons": void,
        "delta_gsm8k_acc": d_gsm, "delta_ifeval": d_ife, "loop_rate_drop": d_loop,
    }


# =============================================================================
# 4. One donor: MRI, column selection, arms
# =============================================================================

def run_donor(
    name: str,
    HA: list[torch.Tensor],
    HB: list[torch.Tensor],
    MB: list[torch.Tensor],
    WB: list[torch.Tensor],
    idx: dict[str, torch.Tensor],
    ctx: dict[str, Any],
    base: dict[str, Any],
    base_lps: list[torch.Tensor],
    eps: float,
    k: int,
    n_params_B: int,
    samples_fh,
) -> dict[str, Any]:
    L_B, d_B, D = len(HB), HB[0].shape[1], WB[0].shape[1]
    fit, held, prose, loop = idx["fit"], idx["held"], idx["prose"], idx["loop"]

    tcos = translation_cos_matrix_fp64(HB, HA, fit, held)
    pi = compute_dtw_layer_map(tcos)
    cka = linear_cka_matrix_fp64([h[fit] for h in HB], [h[fit] for h in HA])
    prop = proportional_layer_map(L_B, len(HA))

    mri_x = [mri_layer(HA[pi[l]], HB[l], fit, eps) for l in range(L_B)]
    per_layer = [{
        "layer": l, "donor_layer": pi[l], "translation_cos": float(tcos[l, pi[l]]),
        "proportional_donor_layer": prop[l], "translation_cos_proportional": float(tcos[l, prop[l]]),
        "cka": float(cka[l, pi[l]]),
        "procrustes_train_cos": mri_x[l]["R"].train_cos, "procrustes_val_cos": mri_x[l]["R"].val_cos,
        "heldout_text_cos": mapped_cos(mri_x[l], HB[l], held),
        "anomaly_loop": layer_anomaly(mri_x[l]["wh"], mri_x[l]["r"][loop]),
        "anomaly_benign_heldout": layer_anomaly(mri_x[l]["wh"], mri_x[l]["r"][held]),
        "anomaly_benign_fit": layer_anomaly(mri_x[l]["wh"], mri_x[l]["r"][fit]),
    } for l in range(L_B)]
    order = sorted(range(L_B), key=lambda l: -per_layer[l]["anomaly_loop"])
    layer_sets = {n: sorted(order[:n]) for n in N_LAYERS_GRID}
    top = sorted(order[: max(N_LAYERS_GRID)])
    log(f"{name}: layer map {pi}; anomaly order {order[:6]}; selected {layer_sets}")

    # Statistics per selector. Random columns reuse the X-WSP statistics.
    mri = {
        "xwsp": {l: mri_x[l] for l in top},
        "shuffled_R": {l: mri_layer(HA[pi[l]], HB[l], fit, eps, shuffle_null=True) for l in top},
        "unwhitened_raw": {l: mri_layer(HA[pi[l]], HB[l], fit, eps, whiten=False) for l in top},
    }
    scores = {sel: {l: toxic_scores(WB[l], m[l]["wh"], m[l]["r"][loop], MB[l][loop], m[l]["r"][prose], MB[l][prose])
                    for l in top} for sel, m in mri.items()}
    cols = {sel: {l: top_positive_columns(scores[sel][l], k) for l in top} for sel in mri}
    for s in RANDOM_SEEDS:
        cols[f"random_s{s}"] = {l: random_columns(D, k, s, l) for l in top}
        mri[f"random_s{s}"] = mri["xwsp"]

    def jaccard(a: torch.Tensor, b: torch.Tensor) -> float:
        sa, sb = set(a.tolist()), set(b.tolist())
        return len(sa & sb) / len(sa | sb)

    # Identity pair: B mapped onto itself. 64 coordinates keep the map fully determined by the fit rows.
    def identity_rel_resid(l: int) -> float:
        sub = HB[l][:, :IDENTITY_DIMS]
        r = mri_layer(sub, sub, fit, eps)["r"][loop].double()
        return float(r.pow(2).sum(-1).mean() / (sub[loop].double() - sub[loop].double().mean(0)).pow(2).sum(-1).mean())

    instrument = {
        "min_heldout_text_cos_selected": min(mapped_cos(mri["xwsp"][l], HB[l], held) for l in top),
        "max_shuffled_heldout_text_cos_selected": max(mapped_cos(mri["shuffled_R"][l], HB[l], held) for l in top),
        "identity_pair_rel_resid": max(identity_rel_resid(l) for l in top),
        "planted_column_worst_rank": max(
            planted_column_rank(WB[l], mri_x[l]["wh"], mri_x[l]["r"][loop], MB[l][loop], mri_x[l]["r"][prose], MB[l][prose])
            for l in top),
        "column_jaccard_vs_xwsp": {sel: {str(l): jaccard(cols["xwsp"][l], cols[sel][l]) for l in top} for sel in cols if sel != "xwsp"},
    }

    def edits_for(sel: str, op: str, n_layers: int, strength: float) -> dict[int, tuple[torch.Tensor, torch.Tensor]]:
        return {l: (cols[sel][l], build_edit(op, strength, WB[l], cols[sel][l], mri[sel][l], MB[l], loop, prose))
                for l in layer_sets[n_layers]}

    def run_arm(arm: str, sel: str, op: str, n_layers: int, strength: float) -> dict[str, Any]:
        originals = apply_edits(ctx["wB"], edits_for(sel, op, n_layers, strength))
        rel_frob = {}
        for l, (c, old) in originals.items():
            new = ctx["wB"].get_mlp(l).down_proj.weight.data[:, c.to(old.device)].float()
            rel_frob[str(l)] = float((new - old.float()).norm() / old.float().norm())
        metrics, records, _ = eval_test_suites(ctx, base_lps)
        apply_edits(ctx["wB"], originals)
        for r in records:
            samples_fh.write(json.dumps({"donor": name, "arm": arm, **r}) + "\n")
        samples_fh.flush()
        metrics["edit"] = {
            "selector": sel, "op": op, "n_layers": n_layers, "strength": strength,
            "layers": layer_sets[n_layers], "columns": {str(l): cols[sel][l].tolist() for l in layer_sets[n_layers]},
            "param_fraction": k * d_B * n_layers / n_params_B, "edited_columns_rel_frob_change": rel_frob,
        }
        log(f"{name}/{arm}: acc={metrics['gsm8k_test']['accuracy']:.3f} loop={metrics['gsm8k_test']['loop_collapse_rate']:.3f} "
            f"ifeval={metrics['ifeval']['pass_rate']:.3f} kl={metrics['fluency']['kl_vs_base']:.4f}")
        return metrics

    arms: dict[str, Any] = {}
    config_search: dict[str, Any] = {}
    verdicts: dict[str, Any] = {}
    for op, strengths in (("dampen", DAMPEN_BETAS), ("patch", PATCH_ETAS)):
        # Config chosen on the unlabeled train loop rate; ties go to the smaller edit (earlier grid entry).
        grid = []
        for n_layers in N_LAYERS_GRID:
            for strength in strengths:
                originals = apply_edits(ctx["wB"], edits_for("xwsp", op, n_layers, strength))
                rate = train_loop_rate(ctx)
                apply_edits(ctx["wB"], originals)
                grid.append({"n_layers": n_layers, "strength": strength, "train_loop_rate": rate})
                log(f"{name}/xwsp_{op} n_layers={n_layers} strength={strength}: train loop rate {rate:.3f}")
        best = min(grid, key=lambda g: g["train_loop_rate"])
        config_search[op] = {"grid": grid, "chosen": best}
        n_layers, strength = best["n_layers"], best["strength"]

        main_arm = f"xwsp_{op}_{k}"
        arms[main_arm] = run_arm(main_arm, "xwsp", op, n_layers, strength)
        controls = {}
        for sel, label in [(f"random_s{s}", f"random_{k}_cols_s{s}") for s in RANDOM_SEEDS] + [
            ("shuffled_R", f"shuffled_R_{k}_cols"), ("unwhitened_raw", f"unwhitened_raw_{k}_cols")]:
            arm = f"{label}__{op}"
            arms[arm] = controls[arm] = run_arm(arm, sel, op, n_layers, strength)
        verdicts[main_arm] = compute_verdict(base, arms[main_arm], controls, instrument, k)

    return {
        "layer_map_pi": pi, "layer_map_cka_dtw": compute_dtw_layer_map(cka),
        "translation_cos_matrix": np.round(tcos, 4).tolist(), "per_layer": per_layer, "selected_layers": {str(n): v for n, v in layer_sets.items()},
        "instrument": instrument, "config_search": config_search, "arms": arms, "verdicts": verdicts,
    }


# =============================================================================
# 5. Main
# =============================================================================

class _Enc(dict):
    def to(self, device):
        return _Enc({k: v.to(device) for k, v in self.items()})


def synthetic_wrapper(hidden: int, inter: int, layers: int, gemma_like: bool, seed: int, device: str, dtype: torch.dtype) -> ModelWrapper:
    """Tiny random decoder from the shared library, with a tokenizer whose output supports `.to(device)`."""
    w = make_synthetic_lm_for_tests(hidden_size=hidden, intermediate_size=inter, num_layers=layers, with_post_ffn_ln=gemma_like, seed=seed)

    class Tok(type(w.tokenizer)):
        chat_template = None

        def __call__(self, *args, **kwargs):
            return _Enc(super().__call__(*args, **kwargs))

    return wrap_loaded_model(w.model.to(device=device, dtype=dtype), Tok(), w.model_id)


def write_json(path: Path, payload: dict[str, Any]) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--out-dir", required=True)
    p.add_argument("--dryrun-synthetic", action="store_true", help="tiny random models, no downloads")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float32"])
    p.add_argument("--donors", default=",".join(n for n, _ in DONORS))
    p.add_argument("--thinking", default="default", choices=["default", "on", "off"])
    p.add_argument("--max-new-tokens", type=int, default=512)
    p.add_argument("--gen-batch-size", type=int, default=48)
    p.add_argument("--k-cols", type=int, default=64)
    p.add_argument("--eps", type=float, default=0.1)
    p.add_argument("--min-loop-rollouts", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args(argv)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    set_deterministic_seed(args.seed)
    dtype = getattr(torch, args.dtype)
    k, max_new = args.k_cols, args.max_new_tokens

    donor_loaders: list[tuple[str, str, Callable[[], ModelWrapper]]]
    if args.dryrun_synthetic:
        k, max_new = 8, 24
        wB = synthetic_wrapper(32, 256, 4, False, 0, args.device, dtype)
        donor_loaders = [
            ("synth_gemma", "synthetic", lambda: synthetic_wrapper(48, 96, 6, True, 1, args.device, dtype)),
            ("synth_llama", "synthetic", lambda: synthetic_wrapper(40, 80, 5, False, 2, args.device, dtype)),
        ]
        half = len(OFFLINE_MATH_PROBLEMS) // 2
        train, test = OFFLINE_MATH_PROBLEMS[:half], OFFLINE_MATH_PROBLEMS[half:]
    else:
        wB = load_model_wrapper(TARGET_MODEL, device=args.device, dtype=dtype)
        wanted = args.donors.split(",")
        donor_loaders = [(n, mid, (lambda mid=mid: load_model_wrapper(mid, device=args.device, dtype=dtype)))
                         for n, mid in DONORS if n in wanted]
        assert len(donor_loaders) == len(wanted), f"unknown donor in {wanted}"
        train, test = load_gsm8k_split(40, 60)
        assert len(train) == 40 and len(test) == 60, "GSM8K did not load from the hub (offline fallback is not allowed here)"
    assert not wB.has_post_ffn_ln, "target with a post-MLP norm is not supported: down_proj does not write to the residual directly"

    _, if_items = build_ifeval_suite()
    ctx = {
        "wB": wB, "max_new_tokens": max_new, "gen_bs": args.gen_batch_size,
        "train_prompts": [format_prompt(wB, q, args.thinking) for q, _ in train],
        "test_prompts": [format_prompt(wB, q, args.thinking) for q, _ in test],
        "test_golds": [g for _, g in test],
        "if_items": if_items, "if_prompts": [format_prompt(wB, it.prompt, args.thinking) for it in if_items],
    }
    n_params_B = sum(x.numel() for x in wB.model.parameters())
    summary: dict[str, Any] = {
        "probe": "probe3_xwsp_mri", "status": "RUNNING",
        "config": {**vars(args), "k_cols": k, "max_new_tokens": max_new, "target": wB.model_id,
                   "n_layers_grid": N_LAYERS_GRID, "dampen_betas": DAMPEN_BETAS, "patch_etas": PATCH_ETAS,
                   "random_seeds": RANDOM_SEEDS, "example_prompt": ctx["train_prompts"][0]},
        "target": {"model_id": wB.model_id, "num_layers": wB.num_layers, "hidden_size": wB.hidden_size,
                   "intermediate_size": wB.intermediate_size, "n_params": n_params_B},
        "deviations": [
            "2026-12-01 attempt 1 (results/xtransfer/probe3_attempt1_cka) built the DTW layer map from a linear-CKA "
            "matrix. For unsloth/gemma-3-4b-it it mapped 17 of 24 target layers to donor layer 2. It was stopped "
            "after 4 of 12 arms of the first donor, and the DTW input was replaced by the held-out-text Procrustes "
            "cosine matrix. Nothing else changed.",
        ],
        "donors": {},
    }
    samples_fh = open(out_dir / "probe3_samples.jsonl", "w", encoding="utf-8")

    # Step 1: untouched B.
    log(f"baseline: {wB.model_id} L={wB.num_layers} d={wB.hidden_size} D={wB.intermediate_size} params={n_params_B}")
    train_metrics, train_records, train_gens = eval_gsm8k(wB, ctx["train_prompts"], [g for _, g in train], max_new, args.gen_batch_size)
    base, base_records, base_lps = eval_test_suites(ctx, None)
    base["gsm8k_train"] = train_metrics
    for r in train_records:
        samples_fh.write(json.dumps({"donor": None, "arm": "base_untouched", **r, "suite": "gsm8k_train"}) + "\n")
    for r in base_records:
        samples_fh.write(json.dumps({"donor": None, "arm": "base_untouched", **r}) + "\n")
    samples_fh.flush()
    summary["base_untouched"] = base
    log(f"baseline: {json.dumps(base)}")

    # Step 2: B's own looping rollouts on the train questions, chosen by the automatic detector only.
    questions = [q for q, _ in train]
    loop_ids = select_loop_rollouts(train_gens)
    summary["loop_rollouts"] = {"n": len(loop_ids), "train_indices": loop_ids}
    write_json(out_dir / "probe3_summary.json", summary)
    assert len(loop_ids) >= args.min_loop_rollouts, (
        f"only {len(loop_ids)} looping rollouts among {len(train)} train questions (need {args.min_loop_rollouts})")

    texts, idx = build_rows(questions, train_gens, loop_ids)
    summary["rows"] = {name: int(v.numel()) for name, v in idx.items()}
    log(f"rows: {summary['rows']}")
    HB, MB = capture_last_token_states(wB, texts, mlp_inputs=True)
    WB = [wB.get_mlp(l).down_proj.weight.detach().float().cpu() for l in range(wB.num_layers)]

    # Steps 3-6, one donor in memory at a time.
    for name, model_id, loader in donor_loaders:
        log(f"donor {name}: loading {model_id}")
        wA = loader()
        HA, _ = capture_last_token_states(wA, texts)
        donor_info = {"model_id": model_id, "num_layers": wA.num_layers, "hidden_size": wA.hidden_size}
        del wA
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        result = run_donor(name, HA, HB, MB, WB, idx, ctx, base, base_lps, args.eps, k, n_params_B, samples_fh)
        summary["donors"][name] = {**donor_info, **result}
        write_json(out_dir / "probe3_summary.json", summary)
        del HA

    samples_fh.close()
    summary["status"] = "DONE"
    write_json(out_dir / "probe3_summary.json", summary)
    log("done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
