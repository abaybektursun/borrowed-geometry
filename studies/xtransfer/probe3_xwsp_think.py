"""Probe 3-THINK — X-WSP cross-family MRI of `Qwen/Qwen3.5-0.8B` with `enable_thinking=True`.

Target B is prompted with its chat template and an open thinking block (the prompt ends with `<think>\n`).
A rollout is `stuck_in_think` when it reaches `max_new_tokens` without emitting `</think>`. Graders read only
the text after `</think>`.

Rows. Every residual is taken after layer `l` at the last token of a text prefix cut at a word end.
  calibration   5 prefixes of each of the 60 calibration texts (300 rows; texts 3, 7, 11, ... are held out).
                A and B read the same characters.
  late / early  prefixes of B's own stuck train rollouts, cut inside rollout characters [800, 2000] / [80, 300].
                B reads its real prompt plus the rollout prefix. A reads
                "User: <question>\nAssistant: <think>\n" plus the same rollout prefix.

Per layer `l` of B, with donor layer `pi(l) = round(l * (L_A - 1) / (L_B - 1))`:
  R_l          fp64 scale-matched orthogonal Procrustes map, fit on the calibration fit rows
  r(t)         = R_l h_A(t) - h_B(t);  Sigma0 = Cov(r on fit rows) + eps * tr/d * I;  mu0 = their mean
  z(t)         = Sigma0^{-1/2} (r(t) - mu0);  A_l(rows) = mean ||z||^2 / d
  layer score  = A_l(late) - A_l(early)        (the top-2 layers are edited, the top-4 are reported)
  v_loop_mri   = mean_late(h_B - R_l h_A) - mean_early(h_B - R_l h_A);  v_hat = v / ||v||;  g_mri = Sigma0^{-1} v
  ToxicScore(j) = E_late[m_j <w_j, g_mri>] - E_gen[m_j <w_j, g_mri>]
                 (m_j: input of `down_proj` column j, w_j: that column, gen: held-out calibration rows)
  S_64         = the 64 columns with the largest ToxicScore

Edits of the columns S_64 of `down_proj`. The strength is the grid entry with the lowest stuck_in_think rate
on the 40 train prompts (no answers are read; ties go to the smaller weight change):
  sub_vec      w_j <- w_j - alpha * ||w_j|| * v_hat                      (mode "sub")
               w_j <- w_j - alpha * <w_j, v_hat> v_hat                   (mode "proj")
  dampen       w_j <- beta * w_j                                         (mode "scale")
  rank1_wdown  W[:, S] <- W[:, S] - alpha * outer(v_hat, v_hat @ W[:, S])  (mode "proj": the same map as above)

Controls use the layers, column count, mode and strength of the X-WSP arm: random columns, a shuffled-R map,
unwhitened scores (Sigma0 = I), and the self ceiling, whose vector comes from B alone:
  v_loop_self = mean(h_B at generated tokens [600, 900)) - mean(h_B at generated tokens [20, 120)).
The self ceiling is also run at the reference layers [15, 19] with its own strength sweep (`--donor self`).

Stages: `capture` (untouched B, its rollouts, all activations), `arms --donor NAME` (one process per donor, they
can run side by side), `merge`. `all` runs the three in one process.
"""

from __future__ import annotations

import argparse
import gc
import json
import re
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from studies.xtransfer.lib_xtransfer import (
    FLUENCY_EVAL_TEXTS,
    OFFLINE_MATH_PROBLEMS,
    ModelWrapper,
    build_ifeval_suite,
    compute_fluency_ppl_and_kl,
    detect_repetition_loop,
    extract_final_number,
    get_calibration_corpus_60_20_20,
    load_gsm8k_split,
    load_model_wrapper,
    make_synthetic_lm_for_tests,
    math_answers_match,
    proportional_layer_map,
    set_deterministic_seed,
    wrap_loaded_model,
)
from studies.xtransfer.probe3_xwsp_mri import (
    apply_edits,
    capture_last_token_states,
    layer_anomaly,
    mapped_cos,
    mri_layer,
    prefix_cuts,
    random_columns,
    top_positive_columns,
    write_json,
)

TARGET_MODEL = "Qwen/Qwen3.5-0.8B"
DONORS = {
    "gemma3_4b_it": "unsloth/gemma-3-4b-it",
    "llama31_8b_it": "NousResearch/Meta-Llama-3.1-8B-Instruct",
}
SELF = "self"
SYNTHETIC_DONORS = {"synth_gemma": (48, 96, 6, True, 1), "synth_llama": (40, 80, 5, False, 2)}
REFERENCE_LAYERS = (15, 19)
WINDOWS = {"late_chars": (800, 2000), "early_chars": (80, 300), "late_tokens": (600, 900), "early_tokens": (20, 120)}
DRYRUN_WINDOWS = {"late_chars": (30, 60), "early_chars": (4, 16), "late_tokens": (36, 60), "early_tokens": (4, 16)}
RANDOM_SEEDS = (0, 1, 2)
IDENTITY_DIMS = 64
PRIMARY = "mri_top2"
# (mode, strength) grid per edit. "proj" at strength 1.0 is shared by sub_vec and rank1_wdown and is run once.
OP_GRID = {
    "sub_vec": (("sub", 0.5), ("sub", 1.0), ("sub", 2.0), ("proj", 1.0)),
    "dampen": (("scale", 0.25), ("scale", 0.0)),
    "rank1_wdown": (("proj", 1.0), ("proj", 2.0)),
}
ARM_NAME = {"sub_vec": "xwsp_sub_vec_{k}", "dampen": "xwsp_dampen_{k}", "rank1_wdown": "xwsp_rank1_wdown"}
LOG_TAG = ["think"]


def log(msg: str) -> None:
    print(f"[{LOG_TAG[0]} {time.strftime('%H:%M:%S')}] {msg}", flush=True)


# =============================================================================
# 1. Prompting, generation, grading
# =============================================================================

def format_think_prompt(tok: Any, user_text: str) -> str:
    """Chat prompt with the thinking block left open."""
    prompt = tok.apply_chat_template(
        [{"role": "user", "content": user_text}], tokenize=False, add_generation_prompt=True, enable_thinking=True
    )
    assert prompt.endswith("<think>\n"), f"prompt does not end with an open thinking block: {prompt[-60:]!r}"
    return prompt


def grade_think(text: str, hit_max_len: bool) -> dict[str, Any]:
    """`answer` is the text after the first `</think>`; empty when the thinking block never closed."""
    closed = "</think>" in text
    return {
        "think_closed": closed,
        "stuck_in_think": (not closed) and hit_max_len,
        "answer": text.split("</think>", 1)[1].strip() if closed else "",
    }


def stop_token_ids(tok: Any) -> list[int]:
    ids = list(tok.eos_token_id) if isinstance(tok.eos_token_id, list) else [int(tok.eos_token_id)]
    for special in ("<end_of_turn>", "<|im_end|>", "<|eot_id|>"):
        tid = tok.convert_tokens_to_ids(special)
        if isinstance(tid, int) and tid >= 0 and tid not in ids:
            ids.append(tid)
    return ids


@torch.no_grad()
def generate_greedy(wrapper: ModelWrapper, prompts: Sequence[str], max_new_tokens: int, batch_size: int) -> list[dict[str, Any]]:
    """Greedy rollouts. `ids` are the generated tokens before the first stop token; `text` keeps `</think>`."""
    tok = wrapper.tokenizer
    assert tok.padding_side == "left"
    stops = stop_token_ids(tok)
    out = []
    for i in range(0, len(prompts), batch_size):
        enc = tok(list(prompts[i : i + batch_size]), return_tensors="pt", padding=True, truncation=True, max_length=4096).to(wrapper.device)
        gen = wrapper.model.generate(
            **enc, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tok.pad_token_id,
            eos_token_id=stops, use_cache=True,
        )
        for row in gen[:, enc["input_ids"].shape[1] :].tolist():
            n = next((j for j, t in enumerate(row) if t in stops), len(row))
            out.append({
                "text": tok.decode(row[:n], skip_special_tokens=False), "ids": row[:n], "n_tokens": n,
                "hit_eos": n < len(row), "hit_max_len": n == len(row) >= max_new_tokens,
            })
    return out


def rollout_record(suite: str, idx: Any, prompt: str, gen: dict[str, Any]) -> dict[str, Any]:
    return {
        "suite": suite, "idx": idx, "prompt": prompt, "text": gen["text"], **grade_think(gen["text"], gen["hit_max_len"]),
        "hit_max_len": bool(gen["hit_max_len"]), "hit_eos": bool(gen["hit_eos"]),
        "loop": bool(detect_repetition_loop(gen["text"])), "n_tokens": gen["n_tokens"],
    }


def rates(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    n = len(records)
    mean = lambda key: sum(r[key] for r in records) / n
    return {
        "n": n, "stuck_in_think_rate": mean("stuck_in_think"), "think_closed_rate": mean("think_closed"),
        "loop_rate": mean("loop"), "hit_max_len_rate": mean("hit_max_len"), "clean_eos_rate": mean("hit_eos"),
        "mean_tokens": mean("n_tokens"),
    }


def eval_suites(ctx: dict[str, Any], base_lps: list[torch.Tensor] | None):
    """GSM8K held-out test, IFEval and fluency for B in its current weight state."""
    w, p = ctx["wB"], ctx["prompts"]
    gens = generate_greedy(w, p["test"] + p["ifeval"], ctx["max_new_tokens"], ctx["gen_bs"])
    gsm, ife = [], []
    for i, (prompt, gold) in enumerate(zip(p["test"], p["test_golds"])):
        rec = rollout_record("gsm8k", i, prompt, gens[i])
        rec["pred"], rec["gold"] = extract_final_number(rec["answer"]), gold
        rec["correct"] = bool(math_answers_match(rec["pred"], gold))
        gsm.append(rec)
    for item, prompt, gen in zip(ctx["if_items"], p["ifeval"], gens[len(p["test"]) :]):
        rec = rollout_record("ifeval", item.item_id, prompt, gen)
        rec["constraint"], rec["correct"] = item.constraint_type, bool(item.check(rec["answer"]))
        ife.append(rec)
    ppl, kl, lps = compute_fluency_ppl_and_kl(w, FLUENCY_EVAL_TEXTS, base_log_probs=base_lps)
    metrics = {
        "gsm8k_test": {"acc": sum(r["correct"] for r in gsm) / len(gsm), **rates(gsm)},
        "ifeval": {"ifeval_acc": sum(r["correct"] for r in ife) / len(ife), **rates(ife)},
        "fluency": {"ppl": ppl, "kl_vs_base": kl},
    }
    return metrics, gsm + ife, lps


# =============================================================================
# 2. Rows and activations
# =============================================================================

def window_cuts(text: str, lo: int, hi: int, n_max: int) -> list[int]:
    """Up to `n_max` evenly spaced word-end character offsets `c` of `text` with `lo <= c <= hi`."""
    ends = [m.end() for m in re.finditer(r"\S+", text) if lo <= m.end() <= hi]
    if len(ends) <= n_max:
        return ends
    return [ends[i] for i in np.unique(np.linspace(0, len(ends) - 1, n_max).round().astype(int))]


def build_rows(
    prompts_B: Sequence[str],
    questions: Sequence[str],
    rollouts: Sequence[dict[str, Any]],
    stuck_ids: Sequence[int],
    windows: dict[str, tuple[int, int]],
    calib_cuts: int = 5,
    late_cuts: int = 12,
    early_cuts: int = 8,
):
    """Texts read by B and by A (same row order), row index sets `fit`, `held`, `late`, `early`, and the stuck
    rollouts that have a word end inside both character windows."""
    texts_B: list[str] = []
    texts_A: list[str] = []
    idx: dict[str, list[int]] = {"fit": [], "held": [], "late": [], "early": []}
    for ti, text in enumerate(get_calibration_corpus_60_20_20()):
        for c in prefix_cuts(text, 0, calib_cuts, skip_words=3):
            idx["held" if ti % 4 == 3 else "fit"].append(len(texts_B))
            texts_B.append(text[:c])
            texts_A.append(text[:c])
    used = []
    for i in stuck_ids:
        roll = rollouts[i]["text"]
        cuts = {"late": window_cuts(roll, *windows["late_chars"], late_cuts), "early": window_cuts(roll, *windows["early_chars"], early_cuts)}
        if not cuts["late"] or not cuts["early"]:
            continue
        used.append(i)
        head_A = f"User: {questions[i]}\nAssistant: <think>\n"
        for name, cs in cuts.items():
            for c in cs:
                idx[name].append(len(texts_B))
                texts_B.append(prompts_B[i] + roll[:c])
                texts_A.append(head_A + roll[:c])
    return texts_B, texts_A, {name: torch.tensor(v, dtype=torch.long) for name, v in idx.items()}, used


@torch.no_grad()
def capture_token_window_means(
    wrapper: ModelWrapper,
    prompts: Sequence[str],
    rollouts: Sequence[dict[str, Any]],
    windows: dict[str, tuple[int, int]],
) -> dict[str, torch.Tensor]:
    """Mean post-layer residual `[L, d]` over generated-token positions `lo <= t < hi`, pooled over rollouts.
    Each rollout is replayed from its generated token ids, so these are the states B had while generating."""
    L = wrapper.num_layers
    sums = {name: torch.zeros(L, wrapper.hidden_size, dtype=torch.float64) for name in windows}
    states: list[torch.Tensor] = []
    handles = [wrapper.layer(l).register_forward_hook(
        lambda _m, _i, out: states.append((out[0] if isinstance(out, tuple) else out)[0].float().cpu())) for l in range(L)]
    for prompt, roll in zip(prompts, rollouts):
        p_ids = wrapper.tokenizer([prompt], return_tensors="pt", padding=True, truncation=True, max_length=4096)["input_ids"]
        ids = torch.cat([p_ids, torch.tensor([roll["ids"]], dtype=torch.long)], dim=1).to(wrapper.device)
        states.clear()
        wrapper.model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False)
        H = torch.stack(states).double()  # [L, T, d]
        for name, (lo, hi) in windows.items():
            assert len(roll["ids"]) >= hi, f"rollout has {len(roll['ids'])} generated tokens, window ends at {hi}"
            sums[name] += H[:, p_ids.shape[1] + lo : p_ids.shape[1] + hi].sum(dim=1)
    for h in handles:
        h.remove()
    return {name: (sums[name] / (len(prompts) * (hi - lo))).float() for name, (lo, hi) in windows.items()}


# =============================================================================
# 3. MRI vectors, column scores, edits (fp64, model-free)
# =============================================================================

def loop_vector(r: torch.Tensor, late: torch.Tensor, early: torch.Tensor) -> torch.Tensor:
    """`v_loop_mri = mean_late(h_B - R h_A) - mean_early(h_B - R h_A)` from `r = R h_A - h_B`."""
    return r[early].double().mean(dim=0) - r[late].double().mean(dim=0)


def column_scores(W: torch.Tensor, g: torch.Tensor, m_late: torch.Tensor, m_gen: torch.Tensor) -> torch.Tensor:
    """`ToxicScore(j) = E_late[m_j <w_j, g>] - E_gen[m_j <w_j, g>]`, shape `[D]`."""
    return (g.double() @ W.double()) * (m_late.double().mean(dim=0) - m_gen.double().mean(dim=0))


def direction(W: torch.Tensor, v: torch.Tensor, inv: torch.Tensor | None, m_late: torch.Tensor, m_gen: torch.Tensor, k: int) -> dict[str, torch.Tensor]:
    """Unit edit vector `v_hat` and the top-`k` ToxicScore columns under `g = inv @ v` (`g = v` if `inv` is None)."""
    v = v.double()
    g = v if inv is None else inv @ v
    return {"v_hat": v / v.norm(), "cols": top_positive_columns(column_scores(W, g, m_late, m_gen), k)}


def edit_columns(Wc: torch.Tensor, v_hat: torch.Tensor, mode: str, strength: float) -> torch.Tensor:
    """New values `[d, k]` of the selected columns `Wc` (see the module docstring for the three modes)."""
    Wc = Wc.double()
    if mode == "scale":
        return strength * Wc
    if mode == "sub":
        return Wc - strength * Wc.norm(dim=0) * v_hat[:, None]
    assert mode == "proj", mode
    return Wc - strength * torch.outer(v_hat, v_hat @ Wc)


def planted_column_rank(W: torch.Tensor, inv: torch.Tensor | None, v: torch.Tensor, m_late: torch.Tensor, m_gen: torch.Tensor, rel_size: float = 1.0) -> int:
    """Positive control. Add to the loop vector the extra write of one column in the loop, `dm_j * w_j`
    (`dm` = late-minus-gen mean input; the column sits at the 90th percentile of `|dm_j| * ||w_j||`), sized to
    `rel_size * ||v||`, and return that column's ToxicScore rank (0 = top). A sign error in the vector or a
    row/column misalignment in the scoring puts the column outside the top-k."""
    Wd, v = W.double(), v.double()
    dm = m_late.double().mean(dim=0) - m_gen.double().mean(dim=0)
    j = int((dm.abs() * Wd.norm(dim=0)).argsort()[int(0.9 * dm.numel())])
    write = dm[j] * Wd[:, j]
    planted = v + rel_size * v.norm() / write.norm() * write
    scores = column_scores(W, planted if inv is None else inv @ planted, m_late, m_gen)
    return int((scores > scores[j]).sum().item())


def loop_vector_rel_norm(hA: torch.Tensor, hB: torch.Tensor, fit: torch.Tensor, late: torch.Tensor, early: torch.Tensor, eps: float) -> float:
    """`||v_loop_mri|| / ||mean_late h_B - mean_early h_B||`. For the identity pair (`hA is hB`) this is 0."""
    v = loop_vector(mri_layer(hA, hB, fit, eps)["r"], late, early)
    return float(v.norm() / (hB[late].double().mean(dim=0) - hB[early].double().mean(dim=0)).norm())


def cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(torch.nn.functional.cosine_similarity(a.double(), b.double(), dim=0).item())


def compute_verdict(base: dict, arm: dict, controls: dict[str, dict], checks: Sequence[dict], k: int) -> dict[str, Any]:
    """WIN bar of `SPEC_XTRANSFER_W1.md` Probe 3 with the loop measure replaced by the stuck_in_think rate.
    `checks` are the instrument readouts of the edited layers. `VOID` means the readout does not count."""
    void = []
    if base["gsm8k_test"]["stuck_in_think_rate"] < 0.20:
        void.append("base stuck_in_think_rate < 0.20, so a 20 pp drop cannot occur")
    if not min(c["procrustes_val_cos"] for c in checks) >= 0.55:
        void.append("Procrustes val_cos < 0.55 at an edited layer")
    if not min(c["heldout_text_cos"] for c in checks) > max(c["shuffled_heldout_text_cos"] for c in checks):
        void.append("Procrustes held-out-text cosine does not exceed the shuffled-R cosine")
    if not max(c["identity_pair_rel_norm"] for c in checks) < 1e-3:
        void.append("identity pair loop vector is not zero")
    if not max(c["planted_column_rank"] for c in checks) < k:
        void.append("planted column not ranked inside the top-k")
    if not arm["fluency"]["kl_vs_base"] > 0.0:
        void.append("edit left the fluency distribution unchanged")
    d_gsm = arm["gsm8k_test"]["acc"] - base["gsm8k_test"]["acc"]
    d_ife = arm["ifeval"]["ifeval_acc"] - base["ifeval"]["ifeval_acc"]
    d_stuck = base["gsm8k_test"]["stuck_in_think_rate"] - arm["gsm8k_test"]["stuck_in_think_rate"]
    ctl = list(controls.values())
    beats_gsm = all(arm["gsm8k_test"]["acc"] > c["gsm8k_test"]["acc"] for c in ctl)
    beats_ife = all(arm["ifeval"]["ifeval_acc"] > c["ifeval"]["ifeval_acc"] for c in ctl)
    beats_stuck = all(arm["gsm8k_test"]["stuck_in_think_rate"] < c["gsm8k_test"]["stuck_in_think_rate"] for c in ctl)
    gates = {
        "capability_gain_ge_15pp_and_beats_controls": bool((0.15 <= d_gsm <= 1.0 and beats_gsm) or (0.15 <= d_ife <= 1.0 and beats_ife)),
        "stuck_drop_ge_20pp_and_beats_controls": bool(0.20 <= d_stuck <= 1.0 and beats_stuck),
        "kl_lt_0p15": bool(0.0 < arm["fluency"]["kl_vs_base"] < 0.15),
    }
    return {
        "verdict": "VOID" if void else ("WIN" if all(gates.values()) else "NO_WIN"), "gates": gates, "void_reasons": void,
        "delta_gsm8k_acc": d_gsm, "delta_ifeval_acc": d_ife, "stuck_in_think_rate_drop": d_stuck,
    }


# =============================================================================
# 4. Arms
# =============================================================================

class Arms:
    """Applies column edits to B, evaluates, and restores B. Results are cached by
    (selector, layer set, mode, strength), so an edit shared by two arms is generated once."""

    def __init__(self, donor: str, ctx: dict[str, Any], base_lps: list[torch.Tensor], WB: list[torch.Tensor], n_params: int, samples_fh):
        self.donor, self.ctx, self.base_lps, self.WB, self.n_params, self.fh = donor, ctx, base_lps, WB, n_params, samples_fh
        self.train_cache: dict[tuple, dict] = {}
        self.test_cache: dict[tuple, tuple[str, dict]] = {}

    def build(self, S: dict, layers: Sequence[int], sel: str, mode: str, strength: float) -> dict[int, tuple[torch.Tensor, torch.Tensor]]:
        return {l: (S[l][sel]["cols"], edit_columns(self.WB[l][:, S[l][sel]["cols"]], S[l][sel]["v_hat"], mode, strength)) for l in layers}

    def rel_change(self, edits: dict) -> float:
        num = sum(float((new - self.WB[l][:, cols].double()).pow(2).sum()) for l, (cols, new) in edits.items())
        den = sum(float(self.WB[l][:, cols].double().pow(2).sum()) for l, (cols, _) in edits.items())
        return (num / den) ** 0.5

    def sweep(self, S: dict, layers: Sequence[int], ls: str, sel: str, op: str) -> dict[str, Any]:
        w, prompts = self.ctx["wB"], self.ctx["prompts"]["train"]
        grid = []
        for mode, strength in OP_GRID[op]:
            edits = self.build(S, layers, sel, mode, strength)
            key = (sel, ls, mode, strength)
            if key not in self.train_cache:
                originals = apply_edits(w, edits)
                gens = generate_greedy(w, prompts, self.ctx["max_new_tokens"], self.ctx["gen_bs"])
                apply_edits(w, originals)
                self.train_cache[key] = rates([rollout_record("gsm8k_train", i, p, g) for i, (p, g) in enumerate(zip(prompts, gens))])
            grid.append({"mode": mode, "strength": strength, "rel_change": self.rel_change(edits), **self.train_cache[key]})
            log(f"sweep {sel}/{op}@{ls} {mode}={strength}: train stuck {grid[-1]['stuck_in_think_rate']:.3f} "
                f"closed {grid[-1]['think_closed_rate']:.3f} tokens {grid[-1]['mean_tokens']:.0f}")
        best = min(grid, key=lambda g: (g["stuck_in_think_rate"], g["rel_change"]))
        return {"grid": grid, "chosen": {"mode": best["mode"], "strength": best["strength"]}}

    def test(self, arm: str, S: dict, layers: Sequence[int], ls: str, sel: str, mode: str, strength: float) -> dict[str, Any]:
        key = (sel, ls, mode, strength)
        if key in self.test_cache:
            first, metrics = self.test_cache[key]
            return {**metrics, "same_edit_as": first}
        w = self.ctx["wB"]
        edits = self.build(S, layers, sel, mode, strength)
        originals = apply_edits(w, edits)
        applied = {}
        for l, (cols, old) in originals.items():
            new = w.get_mlp(l).down_proj.weight.data[:, cols.to(old.device)].float()
            applied[str(l)] = float((new - old.float()).norm() / old.float().norm())
        metrics, records, _ = eval_suites(self.ctx, self.base_lps)
        apply_edits(w, originals)
        for r in records:
            self.fh.write(json.dumps({"donor": self.donor, "arm": arm, **r}) + "\n")
        self.fh.flush()
        metrics["edit"] = {
            "selector": sel, "layer_set": ls, "layers": list(layers), "mode": mode, "strength": strength,
            "columns": {str(l): cols.tolist() for l, (cols, _) in edits.items()},
            "param_fraction": sum(new.numel() for _, new in edits.values()) / self.n_params,
            "rel_change_fp64": self.rel_change(edits), "rel_change_applied_per_layer": applied,
        }
        self.test_cache[key] = (arm, metrics)
        g, i = metrics["gsm8k_test"], metrics["ifeval"]
        log(f"{arm}: acc={g['acc']:.3f} stuck={g['stuck_in_think_rate']:.3f} loop={g['loop_rate']:.3f} tokens={g['mean_tokens']:.0f} "
            f"ifeval={i['ifeval_acc']:.3f} if_stuck={i['stuck_in_think_rate']:.3f} kl={metrics['fluency']['kl_vs_base']:.4f}")
        return metrics


def ref_name(cfg: dict[str, Any]) -> str:
    return "ref_" + "_".join(str(l) for l in cfg["ref_layers"])


def run_donor(A: dict, cap: dict, WB: list[torch.Tensor], cfg: dict, base: dict, arms: Arms, save) -> dict[str, Any]:
    HA, HB, MB, v_self = A["HA"], cap["HB"], cap["MB"], cap["v_self"]
    fit, held, late, early = (cap["idx"][n] for n in ("fit", "held", "late", "early"))
    L, D, k, eps = len(HB), WB[0].shape[1], cfg["k"], cfg["eps"]

    mri = [mri_layer(HA[l], HB[l], fit, eps) for l in range(L)]
    v = [loop_vector(m["r"], late, early) for m in mri]
    per_layer = []
    for l in range(L):
        wh, r = mri[l]["wh"], mri[l]["r"]
        dB = HB[l][late].double().mean(dim=0) - HB[l][early].double().mean(dim=0)
        a_late, a_early = layer_anomaly(wh, r[late]), layer_anomaly(wh, r[early])
        per_layer.append({
            "layer": l, "donor_layer": A["pi"][l],
            "procrustes_train_cos": mri[l]["R"].train_cos, "procrustes_val_cos": mri[l]["R"].val_cos,
            "heldout_text_cos": mapped_cos(mri[l], HB[l], held),
            "anomaly_late": a_late, "anomaly_early": a_early, "anomaly_excess": a_late - a_early,
            "anomaly_benign_heldout": layer_anomaly(wh, r[held]), "anomaly_benign_fit": layer_anomaly(wh, r[fit]),
            "v_mri_norm": float(v[l].norm()), "b_late_minus_early_norm": float(dB.norm()),
            "translated_donor_late_minus_early_norm": float((dB - v[l]).norm()),
            "cos_v_mri_vs_b_late_minus_early": cosine(v[l], dB), "cos_v_mri_vs_v_self": cosine(v[l], v_self[l]),
        })
    order = sorted(range(L), key=lambda l: -per_layer[l]["anomaly_excess"])
    layer_sets = {PRIMARY: sorted(order[:2]), ref_name(cfg): list(cfg["ref_layers"])}
    log(f"layer map {A['pi']}; anomaly-excess order {order[:6]}; layer sets {layer_sets}")

    S: dict[int, dict[str, dict]] = {}
    checks: dict[int, dict] = {}
    for l in sorted({l for layers in layer_sets.values() for l in layers}):
        m_late, m_gen = MB[l][late], MB[l][held]
        sh = mri_layer(HA[l], HB[l], fit, eps, shuffle_null=True)
        S[l] = {
            "xwsp": direction(WB[l], v[l], mri[l]["wh"]["inv"], m_late, m_gen, k),
            "shuffled_R": direction(WB[l], loop_vector(sh["r"], late, early), sh["wh"]["inv"], m_late, m_gen, k),
            "unwhitened_raw": direction(WB[l], v[l], None, m_late, m_gen, k),
            "self_wsp_ceiling": direction(WB[l], v_self[l], None, m_late, m_gen, k),
        }
        for s in cfg["random_seeds"]:
            S[l][f"random_s{s}"] = {"v_hat": S[l]["xwsp"]["v_hat"], "cols": random_columns(D, k, s, l)}
        x_cols = set(S[l]["xwsp"]["cols"].tolist())
        sub = HB[l][:, :IDENTITY_DIMS]
        checks[l] = {
            "layer": l, "procrustes_val_cos": mri[l]["R"].val_cos, "heldout_text_cos": per_layer[l]["heldout_text_cos"],
            "shuffled_heldout_text_cos": mapped_cos(sh, HB[l], held),
            "identity_pair_rel_norm": loop_vector_rel_norm(sub, sub, fit, late, early, eps),
            "planted_column_rank": planted_column_rank(WB[l], mri[l]["wh"]["inv"], v[l], m_late, m_gen),
            "frac_selected_columns_with_positive_late_input": float((m_late[:, S[l]["xwsp"]["cols"]].double().mean(dim=0) > 0).double().mean()),
            "column_jaccard_vs_xwsp": {sel: len(x_cols & set(d["cols"].tolist())) / len(x_cols | set(d["cols"].tolist())) for sel, d in S[l].items() if sel != "xwsp"},
            "cos_v_hat_vs_xwsp": {sel: cosine(d["v_hat"], S[l]["xwsp"]["v_hat"]) for sel, d in S[l].items() if sel in ("shuffled_R", "self_wsp_ceiling")},
        }

    control_selectors = [(f"random_s{s}", f"random_{k}_cols_s{s}") for s in cfg["random_seeds"]] + [
        ("shuffled_R", f"shuffled_R_{k}_cols"), ("unwhitened_raw", f"unwhitened_raw_{k}_cols"), ("self_wsp_ceiling", "self_wsp_ceiling")]
    result: dict[str, Any] = {
        "status": "RUNNING", "layer_map_pi": A["pi"], "per_layer": per_layer,
        "selected_layers": {"2": sorted(order[:2]), "4": sorted(order[:4])}, "layer_sets": layer_sets,
        "instrument": {str(l): c for l, c in checks.items()}, "sweeps": {}, "arms": {}, "verdicts": {},
    }
    for ls, layers in layer_sets.items():
        for op in OP_GRID:
            sw = result["sweeps"][f"{op}@{ls}"] = arms.sweep(S, layers, ls, "xwsp", op)
            mode, strength = sw["chosen"]["mode"], sw["chosen"]["strength"]
            main = f"{ARM_NAME[op].format(k=k)}@{ls}"
            result["arms"][main] = arms.test(main, S, layers, ls, "xwsp", mode, strength)
            if ls == PRIMARY:
                controls = {}
                for sel, label in control_selectors:
                    arm = f"{label}__{op}@{ls}"
                    result["arms"][arm] = arms.test(arm, S, layers, ls, sel, mode, strength)
                    if sel != "self_wsp_ceiling":
                        controls[arm] = result["arms"][arm]
                result["verdicts"][main] = compute_verdict(base, result["arms"][main], controls, [checks[l] for l in layers], k)
            save(result)
    result["status"] = "DONE"
    return result


def run_self(cap: dict, WB: list[torch.Tensor], cfg: dict, arms: Arms, save) -> dict[str, Any]:
    """Self ceiling at the reference layers with its own strength sweep. Uses no donor."""
    HB, MB, v_self = cap["HB"], cap["MB"], cap["v_self"]
    held, late, early = (cap["idx"][n] for n in ("held", "late", "early"))
    ls, layers = ref_name(cfg), list(cfg["ref_layers"])
    S = {l: {"self_wsp_ceiling": direction(WB[l], v_self[l], None, MB[l][late], MB[l][held], cfg["k"])} for l in layers}
    result: dict[str, Any] = {
        "status": "RUNNING", "layer_sets": {ls: layers},
        "per_layer": [{
            "layer": l, "v_self_norm": float(v_self[l].norm()),
            "cos_v_self_vs_b_late_minus_early_rows": cosine(v_self[l], HB[l][late].double().mean(dim=0) - HB[l][early].double().mean(dim=0)),
        } for l in range(len(HB))],
        "sweeps": {}, "arms": {},
    }
    for op in OP_GRID:
        sw = result["sweeps"][f"{op}@{ls}"] = arms.sweep(S, layers, ls, "self_wsp_ceiling", op)
        arm = f"self_wsp_ceiling__{op}@{ls}"
        result["arms"][arm] = arms.test(arm, S, layers, ls, "self_wsp_ceiling", sw["chosen"]["mode"], sw["chosen"]["strength"])
        save(result)
    result["status"] = "DONE"
    return result


# =============================================================================
# 5. Stages
# =============================================================================

class _Enc(dict):
    def to(self, device):
        return _Enc({k: v.to(device) for k, v in self.items()})


def synthetic_think_wrapper(hidden: int, inter: int, layers: int, gemma_like: bool, seed: int, device: str, dtype: torch.dtype) -> ModelWrapper:
    """Tiny random decoder from the shared library. Its tokenizer has a chat template with a thinking switch
    and decodes one character per token, with a space at every sixth position."""
    w = make_synthetic_lm_for_tests(hidden_size=hidden, intermediate_size=inter, num_layers=layers, with_post_ffn_ln=gemma_like, seed=seed)

    class Tok(type(w.tokenizer)):
        def __call__(self, *args, **kwargs):
            return _Enc(super().__call__(*args, **kwargs))

        def apply_chat_template(self, messages, tokenize, add_generation_prompt, enable_thinking):
            tail = "<think>\n" if enable_thinking else "<think>\n\n</think>\n\n"
            return f"<|im_start|>user\n{messages[0]['content']}<|im_end|>\n<|im_start|>assistant\n{tail}"

        def decode(self, ids, skip_special_tokens=True) -> str:
            return "".join(" " if p % 6 == 5 else chr(65 + int(t) % 26) for p, t in enumerate(ids))

    return wrap_loaded_model(w.model.to(device=device, dtype=dtype), Tok(), w.model_id)


def build_config(args: argparse.Namespace) -> dict[str, Any]:
    cfg = {
        "k": args.k_cols, "eps": args.eps, "max_new_tokens": args.max_new_tokens, "gen_bs": args.gen_batch_size,
        "windows": WINDOWS, "ref_layers": REFERENCE_LAYERS, "random_seeds": RANDOM_SEEDS, "donors": dict(DONORS),
        "n_train": 40, "n_test": 60,
    }
    if args.dryrun_synthetic:
        cfg.update(k=8, max_new_tokens=64, windows=DRYRUN_WINDOWS, ref_layers=(1, 2), random_seeds=(0,),
                   donors={name: "synthetic" for name in SYNTHETIC_DONORS})
    return cfg


def load_target(args: argparse.Namespace) -> ModelWrapper:
    dtype = getattr(torch, args.dtype)
    if args.dryrun_synthetic:
        wB = synthetic_think_wrapper(32, 256, 4, False, 0, args.device, dtype)
    else:
        wB = load_model_wrapper(TARGET_MODEL, device=args.device, dtype=dtype)
    assert not wB.has_post_ffn_ln, "target with a post-MLP norm is not supported: down_proj does not write to the residual directly"
    return wB


def load_donor(args: argparse.Namespace, cfg: dict, name: str) -> ModelWrapper:
    dtype = getattr(torch, args.dtype)
    if args.dryrun_synthetic:
        return synthetic_think_wrapper(*SYNTHETIC_DONORS[name], args.device, dtype)
    return load_model_wrapper(cfg["donors"][name], device=args.device, dtype=dtype)


def make_ctx(wB: ModelWrapper, prompts: dict, cfg: dict) -> dict[str, Any]:
    return {"wB": wB, "prompts": prompts, "if_items": build_ifeval_suite()[1], "max_new_tokens": cfg["max_new_tokens"], "gen_bs": cfg["gen_bs"]}


def stage_capture(args: argparse.Namespace, cfg: dict, out_dir: Path, work: Path) -> ModelWrapper:
    wB = load_target(args)
    if args.dryrun_synthetic:
        half = len(OFFLINE_MATH_PROBLEMS) // 2
        train, test = OFFLINE_MATH_PROBLEMS[:half], OFFLINE_MATH_PROBLEMS[half:]
    else:
        train, test = load_gsm8k_split(cfg["n_train"], cfg["n_test"])
        assert len(train) == cfg["n_train"] and len(test) == cfg["n_test"], "GSM8K did not load from the hub (offline fallback is not allowed here)"
    tok = wB.tokenizer
    questions = [q for q, _ in train]  # train answers are never read
    prompts = {
        "train": [format_think_prompt(tok, q) for q in questions],
        "test": [format_think_prompt(tok, q) for q, _ in test],
        "test_golds": [g for _, g in test],
        "ifeval": [format_think_prompt(tok, it.prompt) for it in build_ifeval_suite()[1]],
    }
    log(f"prompt tail (enable_thinking=True): {prompts['train'][0][-60:]!r}")
    ctx = make_ctx(wB, prompts, cfg)
    n_params = sum(x.numel() for x in wB.model.parameters())
    log(f"target {wB.model_id}: L={wB.num_layers} d={wB.hidden_size} D={wB.intermediate_size} params={n_params}")

    train_gens = generate_greedy(wB, prompts["train"], cfg["max_new_tokens"], cfg["gen_bs"])
    train_records = [rollout_record("gsm8k_train", i, p, g) for i, (p, g) in enumerate(zip(prompts["train"], train_gens))]
    base, base_records, _ = eval_suites(ctx, None)
    base["gsm8k_train"] = rates(train_records)
    with open(out_dir / "samples_base.jsonl", "w", encoding="utf-8") as fh:
        for r in train_records + base_records:
            fh.write(json.dumps({"donor": None, "arm": "base_untouched", **r}) + "\n")
    log(f"base_untouched: {json.dumps(base)}")

    stuck_ids = [i for i, r in enumerate(train_records) if r["stuck_in_think"]]
    texts_B, texts_A, idx, used = build_rows(prompts["train"], questions, train_gens, stuck_ids, cfg["windows"])
    capture = {
        "probe": "probe3_xwsp_think", "status": "RUNNING",
        "config": {**vars(args), **cfg, "target": wB.model_id, "op_grid": OP_GRID, "example_prompt": prompts["train"][0],
                   "prompt_ends_with_open_think": prompts["train"][0].endswith("<think>\n")},
        "target": {"model_id": wB.model_id, "num_layers": wB.num_layers, "hidden_size": wB.hidden_size,
                   "intermediate_size": wB.intermediate_size, "n_params": n_params},
        "base_untouched": base,
        "stuck_rollouts": {"n_stuck": len(stuck_ids), "train_indices": stuck_ids, "n_used": len(used), "used_train_indices": used},
        "rows": {name: int(v.numel()) for name, v in idx.items()},
        "donor_models": {},
    }
    write_json(out_dir / "capture.json", capture)
    log(f"stuck train rollouts: {len(stuck_ids)} of {len(train)}, {len(used)} used; rows {capture['rows']}")
    assert len(used) >= args.min_stuck_rollouts, f"only {len(used)} usable stuck rollouts among {len(train)} train prompts (need {args.min_stuck_rollouts})"

    HB, MB = capture_last_token_states(wB, texts_B, mlp_inputs=True)
    win = capture_token_window_means(
        wB, [prompts["train"][i] for i in used], [train_gens[i] for i in used],
        {"late": cfg["windows"]["late_tokens"], "early": cfg["windows"]["early_tokens"]})
    torch.save({"HB": HB, "MB": MB, "idx": idx, "v_self": win["late"] - win["early"], "prompts": prompts,
                "base_ppl": base["fluency"]["ppl"]}, work / "capture_B.pt")

    for name in cfg["donors"]:
        log(f"donor {name}: loading {cfg['donors'][name]}")
        wA = load_donor(args, cfg, name)
        HA, _ = capture_last_token_states(wA, texts_A)
        pi = proportional_layer_map(wB.num_layers, wA.num_layers)
        torch.save({"HA": [HA[j] for j in pi], "pi": pi}, work / f"capture_A_{name}.pt")
        capture["donor_models"][name] = {"model_id": cfg["donors"][name], "num_layers": wA.num_layers, "hidden_size": wA.hidden_size}
        del wA, HA
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    write_json(out_dir / "capture.json", capture)
    return wB


def stage_arms(args: argparse.Namespace, cfg: dict, out_dir: Path, work: Path, name: str, wB: ModelWrapper | None = None) -> None:
    LOG_TAG[0] = f"think/{name}"
    wB = wB or load_target(args)
    capture = json.loads((out_dir / "capture.json").read_text(encoding="utf-8"))
    cap = torch.load(work / "capture_B.pt")
    ctx = make_ctx(wB, cap["prompts"], cfg)
    ppl, _, base_lps = compute_fluency_ppl_and_kl(wB, FLUENCY_EVAL_TEXTS)
    assert abs(ppl - cap["base_ppl"]) <= 1e-3 * cap["base_ppl"], f"B is not in its untouched state: ppl {ppl} vs {cap['base_ppl']}"
    WB = [wB.get_mlp(l).down_proj.weight.detach().float().cpu().clone() for l in range(wB.num_layers)]  # a copy: edits must not reach it
    path = out_dir / f"donor_{name}.json"
    with open(out_dir / f"samples_{name}.jsonl", "w", encoding="utf-8") as fh:
        arms = Arms(name, ctx, base_lps, WB, capture["target"]["n_params"], fh)
        save = lambda result: write_json(path, result)
        if name == SELF:
            result = run_self(cap, WB, cfg, arms, save)
        else:
            result = run_donor(torch.load(work / f"capture_A_{name}.pt"), cap, WB, cfg, capture["base_untouched"], arms, save)
    write_json(path, result)
    log("done")


def before_after(summary: dict, samples: Sequence[dict], n_gsm: int = 6, n_ifeval: int = 2) -> dict[str, Any]:
    """Base and edited generations for 8 held-out prompts on which untouched B is stuck in its thinking block.
    The edited arm is the X-WSP arm at the MRI top-2 layers with the lowest GSM8K stuck_in_think rate."""
    candidates = [(m["gsm8k_test"]["stuck_in_think_rate"], -m["gsm8k_test"]["acc"], donor, arm)
                  for donor, d in summary["donors"].items() for arm, m in d["arms"].items()
                  if arm.startswith("xwsp_") and arm.endswith("@" + PRIMARY)]
    _, _, donor, arm = min(candidates)
    source = summary["donors"][donor]["arms"][arm].get("same_edit_as", arm)
    base = {(r["suite"], r["idx"]): r for r in samples if r["arm"] == "base_untouched"}
    edited = {(r["suite"], r["idx"]): r for r in samples if r["donor"] == donor and r["arm"] == source}
    keep = ("text", "answer", "stuck_in_think", "hit_max_len", "n_tokens", "correct")
    items = []
    for suite, n in (("gsm8k", n_gsm), ("ifeval", n_ifeval)):
        keys = [key for key, r in base.items() if key[0] == suite and r["stuck_in_think"]]
        keys.sort(key=lambda key: edited[key]["stuck_in_think"])  # stable: repaired prompts first, in dataset order
        for key in keys[:n]:
            items.append({"suite": suite, "idx": key[1], "prompt": base[key]["prompt"], "gold": base[key].get("gold"),
                          "before": {f: base[key][f] for f in keep}, "after": {f: edited[key][f] for f in keep}})
    return {"donor": donor, "arm": arm, "items": items}


def stage_merge(cfg: dict, out_dir: Path) -> None:
    summary = json.loads((out_dir / "capture.json").read_text(encoding="utf-8"))
    names = [*cfg["donors"], SELF]
    summary["donors"] = {name: json.loads((out_dir / f"donor_{name}.json").read_text(encoding="utf-8"))
                         for name in names if (out_dir / f"donor_{name}.json").exists()}
    done = len(summary["donors"]) == len(names) and all(d["status"] == "DONE" for d in summary["donors"].values())
    summary["status"] = "DONE" if done else "PARTIAL"
    samples = []
    for part in ["base", *summary["donors"]]:
        with open(out_dir / f"samples_{part}.jsonl", encoding="utf-8") as fh:
            samples += [json.loads(line) for line in fh.read().split("\n") if line]
    with open(out_dir / "probe3_think_samples.jsonl", "w", encoding="utf-8") as fh:
        for r in samples:
            fh.write(json.dumps(r) + "\n")
    write_json(out_dir / "probe3_think_summary.json", summary)
    write_json(out_dir / "probe3_think_8_before_after.json", before_after(summary, samples))
    log(f"merged: status {summary['status']}, {len(samples)} samples")


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--out-dir", required=True)
    p.add_argument("--work-dir", default=None, help="activation files; default <out-dir>/_work")
    p.add_argument("--stage", default="all", choices=["all", "capture", "arms", "merge"])
    p.add_argument("--donor", default=None, help=f"for --stage arms: a donor name or '{SELF}'")
    p.add_argument("--dryrun-synthetic", action="store_true", help="tiny random models, no downloads")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float32"])
    p.add_argument("--max-new-tokens", type=int, default=1024)
    p.add_argument("--gen-batch-size", type=int, default=24)
    p.add_argument("--k-cols", type=int, default=64)
    p.add_argument("--eps", type=float, default=0.1)
    p.add_argument("--min-stuck-rollouts", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args(argv)

    out_dir = Path(args.out_dir)
    work = Path(args.work_dir) if args.work_dir else out_dir / "_work"
    work.mkdir(parents=True, exist_ok=True)
    set_deterministic_seed(args.seed)
    cfg = build_config(args)
    names = [*cfg["donors"], SELF]

    wB = stage_capture(args, cfg, out_dir, work) if args.stage in ("all", "capture") else None
    if args.stage == "arms":
        assert args.donor in names, f"--donor must be one of {names}"
        stage_arms(args, cfg, out_dir, work, args.donor)
    if args.stage == "all":
        for name in names:
            stage_arms(args, cfg, out_dir, work, name, wB)
    if args.stage in ("all", "merge"):
        stage_merge(cfg, out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
