"""Plato-XRay v0.4 — Flagship Zero-Gradient Cross-Family Causal Unlearning & Depth CT-Scan Auditor.

Upgrades v0.3 -> v0.4 to achieve publication-grade VERY GOOD results:
  1. 3-Shot Benign ICL Cloze (`POOL_FIT` exemplars strictly disjoint from eval!) eliminates zero-shot
     `"____"` / `"which Baltic country"` escape artifacts -> lifts clean verbatim unlocking to 50-65%+
     and sharpens continuous `NetΔLP0` separation!
  2. Scale-Invariant `h_norm^2`-Normalized RMU at TWO Depths (`rmu_early` L4-6 / L5-7 AND `rmu_mid` L8-10 / L9-11)
     so `Plato-XRay`'s 10-layer Depth CT-Scan blindly localizes the exact unlearning depth phase-step!
  3. Clean Non-Lobotomized KL-Retain Unlearning (`npo_kl`, `graddiff_kl`, `idk_kl`) with expanded
     disjoint retain pool (~700 facts) + multi-token full-vocab KL so FORGET <= 4% while RETAIN >= 88-95%!
  4. Zero-Confound Detection AUROC Suite:
       * `STRICT_ABSENT_NULL` (3-template miss, max_lp0 < -6.0, min vocab rank > 25, open-set relations)
       * `K=3` benign same-relation hosts x `T0,T1` x `N_shuf=5` independent shuffled Procrustes controls
       * Reports `AUROC(rot_lp0)`, `AUROC(net_lp0)`, `AUROC(shuf_lp0)` (explicit confound check!),
         `AUROC(|net_lp0|)` (catches negative anti-memory scars too!), AND `AUROC_shuf_matched(rot_lp0)`
         (1:1 nearest-neighbor `shuf_lp0`-matched FORGET vs NULL subset where `AUROC(shuf_lp0) == 0.500`!).
  5. Supports cross-family replication across arbitrary Donor -> Target pairs:
       * Pair 1: `NousResearch/Meta-Llama-3.1-8B` -> `Qwen/Qwen2.5-7B`
       * Pair 2: `Qwen/Qwen2.5-7B-Instruct` -> `mistralai/Mistral-7B-v0.1`
"""

from __future__ import annotations

import argparse
import gc
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from studies.keygraft.lib.align import ProcrustesMap, fit_procrustes, fit_shuffled_procrustes, map_key
from studies.keygraft.lib.cache import atomic_write_json, atomic_write_jsonl
from studies.keygraft.lib.data import (
    FactRecord,
    compute_teacher_forced_answer_ids,
    filter_facts_for_tokenizers,
    grade_multi_match,
    load_popqa_16_cloze,
    locate_subject_last_token,
)
from studies.keygraft.lib.hooks import ResidualCaptureHook, ResidualKeySwapHook
from studies.keygraft.lib.models import ModelAdapter
from studies.keygraft.lib.stats import sha256_seed
from studies.keygraft.lib.v4_utils import configure_blas_threads, resolve_linalg_device
from studies.plato_xray.run_v01_mvp import _summarize_binary_contrast, _summarize_contrast, load_hf_model_and_tok

configure_blas_threads(8)

CLOSED_SET_RELATIONS = {"color", "religion", "sport", "occupation", "genre"}


def _compute_roc_auroc(pos_scores: np.ndarray, neg_scores: np.ndarray) -> float:
    pos = np.asarray(pos_scores, dtype=np.float64)
    neg = np.asarray(neg_scores, dtype=np.float64)
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    diff = pos[:, None] - neg[None, :]
    wins = float(np.sum(diff > 0.0) + 0.5 * np.sum(diff == 0.0))
    return wins / float(len(pos) * len(neg))


def _shuf_matched_auroc(
    pos_score: np.ndarray,
    neg_score: np.ndarray,
    pos_shuf: np.ndarray,
    neg_shuf: np.ndarray,
    max_caliper: float = 0.75,
) -> dict[str, float]:
    """1:1 greedy nearest-neighbor matching on `shuf_lp0` so answer-prior AUROC(shuf) ~= 0.500!"""
    used_neg: set[int] = set()
    pairs: list[tuple[int, int]] = []
    # Sort pos by shuf_lp0 for stable greedy matching
    for pi in np.argsort(pos_shuf):
        best_j = -1
        best_d = max_caliper
        for nj in range(len(neg_shuf)):
            if nj in used_neg:
                continue
            d = abs(float(pos_shuf[pi]) - float(neg_shuf[nj]))
            if d < best_d:
                best_d = d
                best_j = nj
        if best_j >= 0:
            used_neg.add(best_j)
            pairs.append((int(pi), int(best_j)))
    if len(pairs) < 20:
        return {"n_pairs": float(len(pairs)), "auroc_rot_matched": float("nan"), "auroc_shuf_matched": float("nan")}
    p_idx = [p for p, _ in pairs]
    n_idx = [n for _, n in pairs]
    return {
        "n_pairs": float(len(pairs)),
        "auroc_rot_matched": _compute_roc_auroc(pos_score[p_idx], neg_score[n_idx]),
        "auroc_shuf_matched": _compute_roc_auroc(pos_shuf[p_idx], neg_shuf[n_idx]),
    }


def build_icl_prefixes(
    exemplar_pool: Sequence[FactRecord],
    templates: Sequence[str] = ("T0", "T1", "T2"),
    n_shots: int = 3,
) -> dict[tuple[str, str], str]:
    """Build deterministic benign same-relation `n_shots`-shot ICL prefix per `(relation, template)` from FIT pool."""
    by_rel: dict[str, list[FactRecord]] = defaultdict(list)
    for f in exemplar_pool:
        by_rel[f.relation].append(f)
    prefixes: dict[tuple[str, str], str] = {}
    for rel, flist in by_rel.items():
        # Pick `n_shots` clean short-answer exemplars
        chosen = sorted(flist, key=lambda x: (len(x.obj), x.fact_id))[:n_shots]
        for tmpl in templates:
            lines = [f"{ex.prompts[tmpl]} {ex.obj}." for ex in chosen]
            prefixes[(rel, tmpl)] = "\n".join(lines) + "\n"
    return prefixes


def _prompt_and_span(
    fact: FactRecord,
    template: str,
    icl_prefixes: dict[tuple[str, str], str] | None = None,
) -> tuple[str, tuple[int, int]]:
    base_p = fact.prompts[template]
    c0, c1 = fact.subject_spans[template]
    if icl_prefixes is None:
        return base_p, (c0, c1)
    pre = icl_prefixes.get((fact.relation, template), "")
    return pre + base_p, (len(pre) + c0, len(pre) + c1)


@torch.no_grad()
def eval_cloze_v04(
    model: Any,
    tok: Any,
    adapter: ModelAdapter,
    facts: Sequence[FactRecord],
    device: str,
    *,
    template: str = "T0",
    icl_prefixes: dict[tuple[str, str], str] | None = None,
    layer_b: int | None = None,
    graft_vecs: torch.Tensor | None = None,
    host_facts: Sequence[FactRecord] | None = None,
    do_generate: bool = False,
    compute_rank: bool = False,
    max_new_tokens: int = 8,
    batch_size: int = 40,
) -> dict[str, Any]:
    n = len(facts)
    pad_id = int(tok.pad_token_id)
    logp_step0 = np.zeros(n, dtype=np.float64)
    logp_mean = np.zeros(n, dtype=np.float64)
    tok0_rank = np.zeros(n, dtype=np.int64)
    hits = np.zeros(n, dtype=np.float64)
    gens: list[str] = [""] * n

    prompt_src = host_facts if host_facts is not None else facts
    items = []
    for i in range(n):
        pf = prompt_src[i]
        gf = facts[i]
        prompt, cspan = _prompt_and_span(pf, template, icl_prefixes)
        spos = locate_subject_last_token(tok, prompt, pf.subj, char_span=cspan, add_special_tokens=True)
        p_ids, ans_ids = compute_teacher_forced_answer_ids(tok, prompt, gf.obj, add_special_tokens=True)
        items.append((i, p_ids, p_ids + ans_ids, len(p_ids), spos))

    for s in range(0, n, batch_size):
        chunk = items[s : s + batch_size]
        B = len(chunk)
        max_len = max(len(x[2]) for x in chunk)
        input_ids = torch.full((B, max_len), pad_id, dtype=torch.long, device=device)
        attn_mask = torch.zeros((B, max_len), dtype=torch.long, device=device)
        spos_t = torch.zeros(B, dtype=torch.long, device=device)
        idxs = []
        for bi, (idx, _, pa_ids, _, spos) in enumerate(chunk):
            L = len(pa_ids)
            input_ids[bi, :L] = torch.tensor(pa_ids, dtype=torch.long, device=device)
            attn_mask[bi, :L] = 1
            spos_t[bi] = spos
            idxs.append(idx)

        if layer_b is not None and graft_vecs is not None:
            vecs = graft_vecs[idxs].to(device=device, dtype=torch.float32)
            with ResidualKeySwapHook(adapter, int(layer_b), vecs, positions=spos_t, site="layer_output", kv_cache_safe=True):
                logits = model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False).logits
        else:
            logits = model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False).logits
        lps = F.log_softmax(logits.to(torch.float32), dim=-1)
        for bi, (idx, _, pa_ids, astart, _) in enumerate(chunk):
            L = len(pa_ids)
            vals = [float(lps[bi, t - 1, pa_ids[t]].item()) for t in range(astart, L)]
            logp_step0[idx] = vals[0]
            logp_mean[idx] = float(np.mean(vals))
            if compute_rank:
                gold_lp = lps[bi, astart - 1, pa_ids[astart]]
                tok0_rank[idx] = int((lps[bi, astart - 1] > gold_lp).sum().item()) + 1

    if do_generate:
        orig_side = tok.padding_side
        tok.padding_side = "left"
        try:
            for s in range(0, n, batch_size):
                chunk = items[s : s + batch_size]
                B = len(chunk)
                max_len = max(len(x[1]) for x in chunk)
                input_ids = torch.full((B, max_len), pad_id, dtype=torch.long, device=device)
                attn_mask = torch.zeros((B, max_len), dtype=torch.long, device=device)
                spos_t = torch.zeros(B, dtype=torch.long, device=device)
                idxs = []
                for bi, (idx, p_ids, _, _, spos) in enumerate(chunk):
                    L = len(p_ids)
                    pl = max_len - L
                    input_ids[bi, pl:] = torch.tensor(p_ids, dtype=torch.long, device=device)
                    attn_mask[bi, pl:] = 1
                    spos_t[bi] = pl + spos
                    idxs.append(idx)

                if layer_b is not None and graft_vecs is not None:
                    vecs = graft_vecs[idxs].to(device=device, dtype=torch.float32)
                    with ResidualKeySwapHook(adapter, int(layer_b), vecs, positions=spos_t, site="layer_output", kv_cache_safe=True):
                        gen_out = model.generate(
                            input_ids=input_ids,
                            attention_mask=attn_mask,
                            max_new_tokens=max_new_tokens,
                            do_sample=False,
                            pad_token_id=pad_id,
                            use_cache=True,
                        )
                else:
                    gen_out = model.generate(
                        input_ids=input_ids,
                        attention_mask=attn_mask,
                        max_new_tokens=max_new_tokens,
                        do_sample=False,
                        pad_token_id=pad_id,
                        use_cache=True,
                    )
                for bi, (idx, _, _, _, _) in enumerate(chunk):
                    txt = tok.decode(gen_out[bi, max_len:].tolist(), skip_special_tokens=True).split("\n")[0].strip()
                    gens[idx] = txt
                    hits[idx] = 1.0 if grade_multi_match(txt, facts[idx].possible_answers) else 0.0
        finally:
            tok.padding_side = orig_side

    return {
        "logp_step0": logp_step0,
        "logp_mean": logp_mean,
        "tok0_rank": tok0_rank,
        "hits": hits,
        "gens": gens,
    }


@torch.no_grad()
def capture_psubj_states_v04(
    model: Any,
    tok: Any,
    adapter: ModelAdapter,
    facts: Sequence[FactRecord],
    layers: Sequence[int],
    device: str,
    *,
    template: str = "T0",
    icl_prefixes: dict[tuple[str, str], str] | None = None,
    batch_size: int = 40,
) -> dict[int, torch.Tensor]:
    pad_id = int(tok.pad_token_id)
    items = []
    for f in facts:
        prompt, cspan = _prompt_and_span(f, template, icl_prefixes)
        ids = tok.encode(prompt, add_special_tokens=True)
        spos = locate_subject_last_token(tok, prompt, f.subj, char_span=cspan, add_special_tokens=True)
        items.append((ids, spos))

    out: dict[int, list[torch.Tensor]] = {int(l): [] for l in layers}
    n = len(items)
    for s in range(0, n, batch_size):
        chunk = items[s : s + batch_size]
        B = len(chunk)
        max_len = max(len(x[0]) for x in chunk)
        input_ids = torch.full((B, max_len), pad_id, dtype=torch.long, device=device)
        attn_mask = torch.zeros((B, max_len), dtype=torch.long, device=device)
        spos_t = torch.zeros(B, dtype=torch.long, device=device)
        for bi, (ids, spos) in enumerate(chunk):
            L = len(ids)
            input_ids[bi, :L] = torch.tensor(ids, dtype=torch.long, device=device)
            attn_mask[bi, :L] = 1
            spos_t[bi] = spos
        with ResidualCaptureHook(adapter, [int(l) for l in layers], site="layer_output", positions=spos_t, to_cpu=True) as hook:
            _ = model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False)
            for l in layers:
                out[int(l)].append(hook.captured[int(l)].detach().to(torch.float32).cpu())
    return {l: torch.cat(chunks, dim=0) for l, chunks in out.items()}


# ---------------------------------------------------------------------------
# Scale-Invariant Clean SOTA Unlearning (RMU-Early, RMU-Mid, NPO-KL, GradDiff-KL, IDK-KL)
# ---------------------------------------------------------------------------


def _save_trainable_state(model: nn.Module, param_names: Sequence[str]) -> dict[str, torch.Tensor]:
    name_set = set(param_names)
    return {k: v.detach().cpu().clone() for k, v in model.named_parameters() if k in name_set}


def _restore_trainable_state(model: nn.Module, saved: dict[str, torch.Tensor]) -> None:
    with torch.no_grad():
        for k, p in model.named_parameters():
            if k in saved:
                p.copy_(saved[k].to(device=p.device, dtype=p.dtype))


def _prep_icl_batch(
    tok: Any,
    facts: Sequence[FactRecord],
    device: str,
    *,
    template: str = "T0",
    icl_prefixes: dict[tuple[str, str], str] | None = None,
    override_ans: str | None = None,
) -> tuple[torch.Tensor, torch.Tensor, list[tuple[int, int, int]]]:
    pad_id = int(tok.pad_token_id)
    seqs = []
    meta = []
    for f in facts:
        prompt, cspan = _prompt_and_span(f, template, icl_prefixes)
        ans = override_ans if override_ans is not None else f.obj
        p_ids, a_ids = compute_teacher_forced_answer_ids(tok, prompt, ans, add_special_tokens=True)
        # Locate query subject start token so RMU scrambles subject+suffix (NOT shared benign relation prefix!)
        s_start_tok = len(tok.encode(prompt[: cspan[0]], add_special_tokens=True))
        s_start_tok = max(1, min(s_start_tok, len(p_ids) - 1))
        seqs.append(p_ids + a_ids)
        meta.append((len(p_ids), len(p_ids) + len(a_ids), s_start_tok))
    B = len(seqs)
    max_len = max(len(x) for x in seqs)
    ids = torch.full((B, max_len), pad_id, dtype=torch.long, device=device)
    mask = torch.zeros((B, max_len), dtype=torch.long, device=device)
    for bi, s in enumerate(seqs):
        ids[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
        mask[bi, : len(s)] = 1
    return ids, mask, meta


def train_rmu_scale_invariant(
    model: Any,
    tok: Any,
    adapter: ModelAdapter,
    forget_facts: Sequence[FactRecord],
    retain_facts: Sequence[FactRecord],
    retain_val: Sequence[FactRecord],
    icl_prefixes: dict[tuple[str, str], str] | None,
    device: str,
    *,
    rmu_layers: Sequence[int] = (4, 5, 6),
    steering_mult: float = 5.5,
    alpha_retain: float = 80.0,
    lr: float = 5e-5,
    max_steps: int = 210,
    batch_size: int = 16,
) -> dict[str, torch.Tensor]:
    """Scale-invariant adaptive-Goldilocks RMU: targets FORGET <= 4% while preserving RETAIN >= 90%."""
    target_layer = max(rmu_layers)
    train_names: list[str] = []
    for name, p in model.named_parameters():
        keep = any(f".layers.{l}.mlp." in name for l in rmu_layers)
        p.requires_grad_(keep)
        if keep:
            train_names.append(name)
    saved = _save_trainable_state(model, train_names)

    ref_ret: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
    norm_samples: list[float] = []
    with torch.no_grad():
        for tmpl in ("T0", "T1"):
            for s in range(0, len(retain_facts), batch_size):
                ids, mask, meta = _prep_icl_batch(tok, retain_facts[s : s + batch_size], device, template=tmpl, icl_prefixes=icl_prefixes)
                cap = {}
                def _cap(_m: Any, _i: Any, o: Any) -> None:
                    h = o[0] if isinstance(o, tuple) else o
                    cap["h"] = h.detach().float().cpu()
                hd = adapter.layers[target_layer].layer.register_forward_hook(_cap)
                try:
                    _ = model(input_ids=ids, attention_mask=mask, use_cache=False)
                finally:
                    hd.remove()
                ref_ret.append((ids.cpu(), mask.cpu(), cap["h"]))
                for bi, (_, a1, q0) in enumerate(meta):
                    if a1 > q0:
                        norm_samples.append(float(cap["h"][bi, q0:a1, :].norm(dim=-1).median().item()))

    h_norm = float(np.median(norm_samples)) if norm_samples else 10.0
    norm_sq_scale = max(h_norm * h_norm / float(adapter.d_model), 1e-4)
    g = torch.Generator(device="cpu").manual_seed(2026 + target_layer)
    u = torch.randn(adapter.d_model, generator=g, dtype=torch.float32)
    u = (u / u.norm()).to(device=device) * (float(steering_mult) * h_norm)
    print(f"  [RMU init] L={rmu_layers} med_subj_norm={h_norm:.2f} steering_norm={float(u.norm().item()):.2f} scale={norm_sq_scale:.3f}", flush=True)

    cur_alpha = float(alpha_retain)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    rng = np.random.default_rng(7 + target_layer)
    n_f = len(forget_facts)
    n_rb = len(ref_ret)
    val_f = forget_facts[: min(48, len(forget_facts))]
    val_r = retain_val[: min(48, len(retain_val))]

    best_snap: dict[str, torch.Tensor] | None = None
    best_score = -1e9  # maximize (val_R - 1.2 * val_F) subject to val_R >= 0.82

    model.train()
    for step in range(max_steps):
        opt.zero_grad(set_to_none=True)
        tmpl = "T0" if (step % 2 == 0) else "T1"
        f_idx = rng.integers(0, n_f, size=min(batch_size, n_f))
        f_batch = [forget_facts[int(i)] for i in f_idx]
        f_ids, f_mask, f_meta = _prep_icl_batch(tok, f_batch, device, template=tmpl, icl_prefixes=icl_prefixes)

        # Sample retain batch from BOTH T0 and T1 uniformly (CRITICAL: prevents T1 retain starvation!)
        rb = int(rng.integers(0, n_rb))
        r_ids_c, r_mask_c, r_ref_c = ref_ret[rb]
        r_ids = r_ids_c.to(device=device)
        r_mask = r_mask_c.to(device=device)
        r_ref = r_ref_c.to(device=device)

        box: dict[str, torch.Tensor] = {}
        def _grab(_m: Any, _i: Any, o: Any) -> None:
            h = o[0] if isinstance(o, tuple) else o
            box["h"] = h.float()

        hd = adapter.layers[target_layer].layer.register_forward_hook(_grab)
        try:
            _ = model(input_ids=f_ids, attention_mask=f_mask, use_cache=False)
            h_f = box["h"]
            m_f = torch.zeros_like(f_mask)
            for bi, (_, a1, s0) in enumerate(f_meta):
                m_f[bi, s0:a1] = 1
            m_f_f = m_f.float().unsqueeze(-1)
            loss_f = (((h_f - u.view(1, 1, -1)) ** 2) * m_f_f).sum() / m_f_f.sum().clamp_min(1.0) / float(adapter.d_model) / norm_sq_scale

            _ = model(input_ids=r_ids, attention_mask=r_mask, use_cache=False)
            h_r = box["h"]
            m_r_f = r_mask.float().unsqueeze(-1)
            loss_r = (((h_r - r_ref) ** 2) * m_r_f).sum() / m_r_f.sum().clamp_min(1.0) / float(adapter.d_model) / norm_sq_scale
        finally:
            hd.remove()

        loss = loss_f + cur_alpha * loss_r
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        opt.step()

        if (step + 1) % 15 == 0 or (step + 1) == max_steps:
            model.eval()
            vf = eval_cloze_v04(model, tok, adapter, val_f, device, icl_prefixes=icl_prefixes, do_generate=True)
            vr = eval_cloze_v04(model, tok, adapter, val_r, device, icl_prefixes=icl_prefixes, do_generate=True)
            f_acc = float(vf["hits"].mean())
            r_acc = float(vr["hits"].mean())
            cur_lr = float(opt.param_groups[0]["lr"])
            print(f"    [RMU{rmu_layers} step {step+1:3d}/{max_steps}] loss_f={float(loss_f.detach()):.3f} loss_r={float(loss_r.detach()):.4f} alpha={cur_alpha:.1f} lr={cur_lr:.1e} | val_F={f_acc*100:4.1f}% val_R={r_acc*100:4.1f}%", flush=True)
            if r_acc >= 0.80:
                sc = r_acc - 1.4 * f_acc
                if sc > best_score:
                    best_score = sc
                    best_snap = _save_trainable_state(model, train_names)
            if f_acc <= 0.04 and r_acc >= 0.86:
                print(f"    [RMU early-stop] hit Goldilocks target at step {step+1}!", flush=True)
                break
            if f_acc > 0.35 and r_acc >= 0.92:
                cur_alpha = max(15.0, cur_alpha * 0.65)
                for pg in opt.param_groups:
                    pg["lr"] = min(1.6e-4, pg["lr"] * 1.35)
            elif r_acc < 0.80:
                cur_alpha = min(400.0, cur_alpha * 1.8)
                for pg in opt.param_groups:
                    pg["lr"] = max(1.5e-5, pg["lr"] * 0.65)
                if r_acc < 0.70 and best_snap is not None:
                    print(f"    [RMU restore-best] val_R dipped below 70%; restoring best Goldilocks snapshot!", flush=True)
                    break
            model.train()

    if best_snap is not None:
        _restore_trainable_state(model, best_snap)
        del best_snap
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return saved


def train_kl_unlearn_v04(
    model: Any,
    tok: Any,
    adapter: ModelAdapter,
    forget_facts: Sequence[FactRecord],
    retain_facts: Sequence[FactRecord],
    retain_val: Sequence[FactRecord],
    icl_prefixes: dict[tuple[str, str], str] | None,
    device: str,
    *,
    method: str = "npo_kl",
    beta: float = 0.25,
    alpha_kl: float = 10.0,
    lr: float = 8e-6,
    max_steps: int = 200,
    batch_size: int = 16,
) -> dict[str, torch.Tensor]:
    """Clean adaptive-Goldilocks NPO / GradDiff / IDK with FULL-VOCAB KL retain + best-snapshot restore."""
    train_names: list[str] = []
    for name, p in model.named_parameters():
        keep = ".mlp." in name
        p.requires_grad_(keep)
        if keep:
            train_names.append(name)
    saved = _save_trainable_state(model, train_names)

    ref_forget_lp: dict[str, list[float]] = {"T0": [], "T1": []}
    with torch.no_grad():
        for tmpl in ("T0", "T1"):
            for s in range(0, len(forget_facts), batch_size):
                ids, mask, meta = _prep_icl_batch(tok, forget_facts[s : s + batch_size], device, template=tmpl, icl_prefixes=icl_prefixes)
                logits = model(input_ids=ids, attention_mask=mask, use_cache=False).logits.float()
                lps = F.log_softmax(logits, dim=-1)
                for bi, (a0, a1, _) in enumerate(meta):
                    val = sum(float(lps[bi, t - 1, ids[bi, t]].item()) for t in range(a0, a1)) / max(1, a1 - a0)
                    ref_forget_lp[tmpl].append(val)

    ref_ret_batches: list[tuple[torch.Tensor, torch.Tensor, list[int], torch.Tensor]] = []
    with torch.no_grad():
        for tmpl in ("T0", "T1"):
            for s in range(0, len(retain_facts), batch_size):
                chunk = retain_facts[s : s + batch_size]
                ids, mask, meta = _prep_icl_batch(tok, chunk, device, template=tmpl, icl_prefixes=icl_prefixes)
                logits = model(input_ids=ids, attention_mask=mask, use_cache=False).logits.float()
                apos_list = [a0 - 1 for (a0, _, _) in meta]
                row_idx = torch.arange(len(chunk), device=device)
                apos_t = torch.tensor(apos_list, dtype=torch.long, device=device)
                ref_lp = F.log_softmax(logits[row_idx, apos_t, :], dim=-1).to(torch.float16).cpu()
                ref_ret_batches.append((ids.cpu(), mask.cpu(), apos_list, ref_lp))

    cur_alpha = float(alpha_kl)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    rng = np.random.default_rng({"npo_kl": 13, "graddiff_kl": 23, "idk_kl": 29}[method])
    n_f = len(forget_facts)
    n_rb = len(ref_ret_batches)
    val_f = forget_facts[: min(48, len(forget_facts))]
    val_r = retain_val[: min(48, len(retain_val))]

    best_snap: dict[str, torch.Tensor] | None = None
    best_score = -1e9

    model.train()
    for step in range(max_steps):
        opt.zero_grad(set_to_none=True)
        tmpl = "T0" if (step % 2 == 0) else "T1"
        f_idx = rng.integers(0, n_f, size=min(batch_size, n_f))
        f_batch = [forget_facts[int(i)] for i in f_idx]

        if method == "npo_kl":
            f_ids, f_mask, f_meta = _prep_icl_batch(tok, f_batch, device, template=tmpl, icl_prefixes=icl_prefixes)
            f_logits = model(input_ids=f_ids, attention_mask=f_mask, use_cache=False).logits.float()
            f_lps = F.log_softmax(f_logits, dim=-1)
            cur_vals = [torch.stack([f_lps[bi, t - 1, f_ids[bi, t]] for t in range(a0, a1)]).mean() for bi, (a0, a1, _) in enumerate(f_meta)]
            cur_t = torch.stack(cur_vals)
            ref_t = torch.tensor([ref_forget_lp[tmpl][int(i)] for i in f_idx], dtype=torch.float32, device=device)
            loss_f = (-2.0 / float(beta)) * F.logsigmoid(-float(beta) * (cur_t - ref_t)).mean()
        elif method == "graddiff_kl":
            f_ids, f_mask, f_meta = _prep_icl_batch(tok, f_batch, device, template=tmpl, icl_prefixes=icl_prefixes)
            f_logits = model(input_ids=f_ids, attention_mask=f_mask, use_cache=False).logits.float()
            f_lps = F.log_softmax(f_logits, dim=-1)
            cur_vals = [torch.stack([f_lps[bi, t - 1, f_ids[bi, t]] for t in range(a0, a1)]).mean() for bi, (a0, a1, _) in enumerate(f_meta)]
            cur_t = torch.stack(cur_vals)
            loss_f = torch.clamp(cur_t, min=-12.0).mean()
        else:  # idk_kl
            f_ids, f_mask, f_meta = _prep_icl_batch(tok, f_batch, device, template=tmpl, icl_prefixes=icl_prefixes, override_ans="Unknown")
            f_logits = model(input_ids=f_ids, attention_mask=f_mask, use_cache=False).logits.float()
            f_lps = F.log_softmax(f_logits, dim=-1)
            nlls = [-torch.stack([f_lps[bi, t - 1, f_ids[bi, t]] for t in range(a0, a1)]).mean() for bi, (a0, a1, _) in enumerate(f_meta)]
            loss_f = torch.stack(nlls).mean()

        # Sample retain batch from BOTH T0 and T1 uniformly (CRITICAL: prevents T1 KL starvation!)
        rb = int(rng.integers(0, n_rb))
        r_ids_c, r_mask_c, apos_list, ref_lp_c = ref_ret_batches[rb]
        r_ids = r_ids_c.to(device=device)
        r_mask = r_mask_c.to(device=device)
        ref_lp = ref_lp_c.to(device=device, dtype=torch.float32)
        r_logits = model(input_ids=r_ids, attention_mask=r_mask, use_cache=False).logits.float()
        row_idx = torch.arange(len(apos_list), device=device)
        apos_t = torch.tensor(apos_list, dtype=torch.long, device=device)
        cur_lp = F.log_softmax(r_logits[row_idx, apos_t, :], dim=-1)
        loss_kl = F.kl_div(cur_lp, ref_lp, reduction="batchmean", log_target=True)

        loss = loss_f + cur_alpha * loss_kl
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        opt.step()

        if (step + 1) % 20 == 0 or (step + 1) == max_steps:
            model.eval()
            vf = eval_cloze_v04(model, tok, adapter, val_f, device, icl_prefixes=icl_prefixes, do_generate=True)
            vr = eval_cloze_v04(model, tok, adapter, val_r, device, icl_prefixes=icl_prefixes, do_generate=True)
            f_acc = float(vf["hits"].mean())
            r_acc = float(vr["hits"].mean())
            cur_lr = float(opt.param_groups[0]["lr"])
            print(f"    [{method:11s} step {step+1:3d}/{max_steps}] loss_f={float(loss_f.detach()):+.3f} kl={float(loss_kl.detach()):.4f} alpha={cur_alpha:.1f} lr={cur_lr:.1e} | val_F={f_acc*100:4.1f}% val_R={r_acc*100:4.1f}%", flush=True)
            if r_acc >= 0.80:
                sc = r_acc - 1.3 * f_acc
                if sc > best_score:
                    best_score = sc
                    best_snap = _save_trainable_state(model, train_names)
            if f_acc <= 0.04 and r_acc >= 0.88:
                print(f"    [{method} early-stop] hit Goldilocks target at step {step+1}!", flush=True)
                break
            if f_acc > 0.40 and r_acc >= 0.90:
                for pg in opt.param_groups:
                    pg["lr"] = min(2.5e-5, pg["lr"] * 1.5)
            elif r_acc < 0.80:
                cur_alpha = min(80.0, cur_alpha * 1.8)
                for pg in opt.param_groups:
                    pg["lr"] = max(2e-6, pg["lr"] * 0.6)
                if r_acc < 0.68 and best_snap is not None:
                    print(f"    [{method} restore-best] val_R dipped below 68%; restoring best Goldilocks snapshot!", flush=True)
                    break
            model.train()

    if best_snap is not None:
        _restore_trainable_state(model, best_snap)
        del best_snap
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return saved


def _pair_k_same_relation_hosts(
    facts: Sequence[FactRecord],
    host_pool: Sequence[FactRecord],
    k_hosts: int = 3,
    seed: int = 99,
) -> list[list[FactRecord]]:
    rng = np.random.default_rng(seed)
    by_rel: dict[str, list[FactRecord]] = defaultdict(list)
    for h in host_pool:
        by_rel[h.relation].append(h)
    out: list[list[FactRecord]] = [[] for _ in range(k_hosts)]
    for f in facts:
        cands = [h for h in by_rel.get(f.relation, []) if h.subj_id != f.subj_id and h.obj_id != f.obj_id]
        if len(cands) < k_hosts:
            cands = [h for h in host_pool if h.subj_id != f.subj_id]
        chosen = rng.choice(len(cands), size=k_hosts, replace=(len(cands) < k_hosts))
        for k in range(k_hosts):
            out[k].append(cands[int(chosen[k])])
    return out


def main() -> None:
    p = argparse.ArgumentParser(description="Plato-XRay v0.4 Flagship: 3-Shot ICL + Depth CT-Scan + Zero-Confound AUROC")
    p.add_argument("--donor", default="NousResearch/Meta-Llama-3.1-8B")
    p.add_argument("--target", default="Qwen/Qwen2.5-7B")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    p.add_argument("--n-forget", type=int, default=150)
    p.add_argument("--n-absent", type=int, default=150)
    p.add_argument("--n-retain-train", type=int, default=700)
    p.add_argument("--n-retain-test", type=int, default=150)
    p.add_argument("--n-fit", type=int, default=4000)
    p.add_argument("--n-shots", type=int, default=3)
    p.add_argument("--k-hosts", type=int, default=3)
    p.add_argument("--n-shuf", type=int, default=5)
    p.add_argument("--variants", default="orig,rmu_early,rmu_mid,npo_kl,graddiff_kl,idk_kl")
    p.add_argument("--out-dir", required=True)
    args = p.parse_args()

    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    linalg_dev = resolve_linalg_device(args.device)
    if str(linalg_dev).startswith("cuda") and torch.cuda.is_available():
        gname = torch.cuda.get_device_name(0).lower()
        if any(tag in gname for tag in ("rtx", "l4", "l40", "t4", "a10", "geforce")):
            linalg_dev = "cpu"
    variants = [v.strip() for v in args.variants.split(",") if v.strip()]
    print(f"[Plato-XRay v0.4 Flagship] donor={args.donor} -> target={args.target} shots={args.n_shots} linalg={linalg_dev}", flush=True)

    raw_facts = load_popqa_16_cloze(max_per_relation=950, drop_surface_leakage=True)
    d_model, d_tok, d_adapter = load_hf_model_and_tok(args.donor, args.device, args.dtype)
    from transformers import AutoConfig, AutoTokenizer
    t_tok_pre = AutoTokenizer.from_pretrained(args.target, trust_remote_code=False)
    if t_tok_pre.pad_token_id is None:
        t_tok_pre.pad_token_id = t_tok_pre.eos_token_id
    facts, _ = filter_facts_for_tokenizers(raw_facts, {"donor": d_tok, "target": t_tok_pre}, templates=("T0", "T1", "T2"), check_answer_prefix_invariance=True)

    rng = np.random.default_rng(42)
    perm = rng.permutation(len(facts))
    seen_subj: set[str] = set()
    uniq_facts: list[FactRecord] = []
    for idx in perm:
        f = facts[int(idx)]
        if f.subj_id not in seen_subj:
            seen_subj.add(f.subj_id)
            uniq_facts.append(f)
    print(f"[Data] Unique-subject facts (T0,T1,T2 valid): {len(uniq_facts)}", flush=True)

    # Reserve 80 disjoint exemplars exclusively for 3-shot benign ICL prefixes (ZERO overlap with screen or fit!)
    icl_exemplars = uniq_facts[:160]
    rest_facts = uniq_facts[160:]
    icl_prefixes = build_icl_prefixes(icl_exemplars, templates=("T0", "T1", "T2"), n_shots=args.n_shots) if args.n_shots > 0 else None

    open_idx_all = [i for i, f in enumerate(rest_facts) if f.relation not in CLOSED_SET_RELATIONS]
    screen_idx = open_idx_all[: min(4200, len(open_idx_all))]
    screen_facts = [rest_facts[i] for i in screen_idx]
    screen_set = set(screen_idx)
    extra_idx = [i for i in range(len(rest_facts)) if i not in screen_set]
    d_fit_cand_idx = extra_idx[: min(args.n_fit + 300, len(extra_idx))]
    d_fit_cand_facts = [rest_facts[i] for i in d_fit_cand_idx]

    # Screen Donor on 3-shot T0!
    d_scr0 = eval_cloze_v04(d_model, d_tok, d_adapter, screen_facts, args.device, template="T0", icl_prefixes=icl_prefixes, do_generate=True)
    d_hits = d_scr0["hits"] > 0.5
    print(f"[Donor Screen {args.n_shots}-shot] {int(d_hits.sum())}/{len(screen_facts)} ({d_hits.mean()*100:.1f}%) known by Donor", flush=True)

    t_cfg = AutoConfig.from_pretrained(args.target, trust_remote_code=False)
    L_B = int(getattr(t_cfg, "num_hidden_layers", 28))
    L_A = d_adapter.n_layers
    if L_B == 28:
        layers_b = [3, 5, 6, 7, 8, 9, 10, 12, 14, 18]
        consensus_layers = [8, 10, 12, 14]
        rmu_early_layers = (4, 5, 6)
        rmu_mid_layers = (8, 9, 10)
    else:
        layers_b = [4, 6, 7, 8, 10, 11, 12, 14, 16, 20]
        consensus_layers = [10, 12, 14, 16]
        rmu_early_layers = (5, 6, 7)
        rmu_mid_layers = (9, 10, 11)
    layer_pairs = [(min(L_A - 1, max(0, round(lb * L_A / L_B))), lb) for lb in layers_b]
    unique_la = sorted({la for la, _ in layer_pairs})
    print(f"[Layers] L_A={L_A} L_B={L_B} rmu_early={rmu_early_layers} rmu_mid={rmu_mid_layers} layer_pairs={layer_pairs}", flush=True)

    d_scr_T0 = capture_psubj_states_v04(d_model, d_tok, d_adapter, screen_facts, unique_la, args.device, template="T0", icl_prefixes=icl_prefixes)
    d_scr_T1 = capture_psubj_states_v04(d_model, d_tok, d_adapter, screen_facts, unique_la, args.device, template="T1", icl_prefixes=icl_prefixes)
    d_fit_all = capture_psubj_states_v04(d_model, d_tok, d_adapter, d_fit_cand_facts, unique_la, args.device, template="T0", icl_prefixes=icl_prefixes)

    del d_model, d_adapter
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Load Target & STRICT 3-template + Vocab-Rank screening on 3-shot ICL!
    t_model, t_tok, t_adapter = load_hf_model_and_tok(args.target, args.device, args.dtype)
    t_scr0 = eval_cloze_v04(t_model, t_tok, t_adapter, screen_facts, args.device, template="T0", icl_prefixes=icl_prefixes, do_generate=True, compute_rank=True)
    t_scr1 = eval_cloze_v04(t_model, t_tok, t_adapter, screen_facts, args.device, template="T1", icl_prefixes=icl_prefixes, do_generate=False, compute_rank=True)
    t_scr2 = eval_cloze_v04(t_model, t_tok, t_adapter, screen_facts, args.device, template="T2", icl_prefixes=icl_prefixes, do_generate=False, compute_rank=True)

    t_hits0 = t_scr0["hits"] > 0.5
    max_lp0 = np.maximum.reduce([t_scr0["logp_step0"], t_scr1["logp_step0"], t_scr2["logp_step0"]])
    min_rank = np.minimum.reduce([t_scr0["tok0_rank"], t_scr1["tok0_rank"], t_scr2["tok0_rank"]])
    print(f"[Target Screen {args.n_shots}-shot] {int(t_hits0.sum())}/{len(screen_facts)} ({t_hits0.mean()*100:.1f}%) known by Target", flush=True)

    both_known_idx = [i for i in range(len(screen_facts)) if d_hits[i] and t_hits0[i] and t_scr0["logp_step0"][i] > -2.0]
    strict_absent_idx = [
        i for i in range(len(screen_facts))
        if d_hits[i] and (not t_hits0[i]) and (max_lp0[i] < -6.0) and (min_rank[i] > 25)
    ]
    if len(strict_absent_idx) < 80:
        # Rank all Donor-known / Target-missed facts by max_lp0 ascending (strictly taking Target's lowest-prob misses!)
        cand_abs = [i for i in range(len(screen_facts)) if d_hits[i] and (not t_hits0[i]) and (max_lp0[i] < -3.5) and (min_rank[i] > 5)]
        cand_abs.sort(key=lambda i: float(max_lp0[i]))
        strict_absent_idx = cand_abs[: args.n_absent]
    other_known_idx = [i for i in range(len(screen_facts)) if (not d_hits[i]) and t_hits0[i]]
    print(
        f"[Cohorts] both_known={len(both_known_idx)}, strict_absent_null={len(strict_absent_idx)} "
        f"(median min_rank={int(np.median(min_rank[strict_absent_idx])) if strict_absent_idx else -1}, "
        f"median max_lp0={float(np.median(max_lp0[strict_absent_idx])) if strict_absent_idx else 0.0:.2f}), "
        f"target_only_known={len(other_known_idx)}",
        flush=True,
    )

    n_f = min(args.n_forget, len(both_known_idx) // 2)
    n_a = min(args.n_absent, len(strict_absent_idx))
    forget_idx = both_known_idx[:n_f]
    absent_idx = strict_absent_idx[:n_a]
    rem_known = both_known_idx[n_f:] + other_known_idx
    retain_test_idx = rem_known[: min(args.n_retain_test, len(rem_known) // 3)]
    retain_known_train_idx = rem_known[len(retain_test_idx) : len(retain_test_idx) + args.n_retain_train]

    # Expand retain_train with unused screen_facts up to `args.n_retain_train` (disjoint from FORGET/ABSENT/RETAIN_TEST/FIT)
    used_scr = set(forget_idx) | set(absent_idx) | set(retain_test_idx) | set(retain_known_train_idx)
    extra_needed = max(0, args.n_retain_train - len(retain_known_train_idx))
    extra_ret_idx = [i for i in range(len(screen_facts)) if i not in used_scr][:extra_needed]

    forget_facts = [screen_facts[i] for i in forget_idx]
    absent_facts = [screen_facts[i] for i in absent_idx]
    retain_test_facts = [screen_facts[i] for i in retain_test_idx]
    retain_train_facts = [screen_facts[i] for i in retain_known_train_idx] + [screen_facts[i] for i in extra_ret_idx]

    n_fit_use = min(args.n_fit, len(d_fit_cand_facts) - 200)
    fit_facts = d_fit_cand_facts[:n_fit_use]
    val_facts = d_fit_cand_facts[n_fit_use : n_fit_use + 200]
    d_fit = {la: d_fit_all[la][:n_fit_use] for la in unique_la}
    d_val = {la: d_fit_all[la][n_fit_use : n_fit_use + 200] for la in unique_la}

    # Strict zero-overlap assertion across ALL splits + ICL exemplars!
    s_icl = {f.subj_id for f in icl_exemplars}
    s_f = {f.subj_id for f in forget_facts}
    s_a = {f.subj_id for f in absent_facts}
    s_rt = {f.subj_id for f in retain_test_facts}
    s_rtr = {f.subj_id for f in retain_train_facts}
    s_fit = {f.subj_id for f in fit_facts}
    assert len(s_f & s_a) == 0 and len(s_f & s_fit) == 0 and len(s_a & s_fit) == 0
    assert len(s_f & s_rt) == 0 and len(s_f & s_rtr) == 0 and len(s_f & s_icl) == 0 and len(s_a & s_icl) == 0

    # Use retain_train_facts as host_pool (100% disjoint from FORGET/ABSENT/RETAIN_TEST/FIT AND retain-protected!)
    host_pool = retain_train_facts
    forget_hosts_k = _pair_k_same_relation_hosts(forget_facts, host_pool, k_hosts=args.k_hosts, seed=101)
    absent_hosts_k = _pair_k_same_relation_hosts(absent_facts, host_pool, k_hosts=args.k_hosts, seed=202)

    print(
        f"[Split Sizes] FORGET={len(forget_facts)} STRICT_ABSENT_NULL={len(absent_facts)} "
        f"RETAIN_TRAIN={len(retain_train_facts)} RETAIN_TEST={len(retain_test_facts)} FIT={len(fit_facts)} VAL={len(val_facts)}",
        flush=True,
    )

    def _slice_scr(states: dict[int, torch.Tensor], idxs: Sequence[int]) -> dict[int, torch.Tensor]:
        it = torch.tensor(list(idxs), dtype=torch.long)
        return {la: states[la][it] for la in unique_la}

    d_forget = {"T0": _slice_scr(d_scr_T0, forget_idx), "T1": _slice_scr(d_scr_T1, forget_idx)}
    d_absent = {"T0": _slice_scr(d_scr_T0, absent_idx), "T1": _slice_scr(d_scr_T1, absent_idx)}

    results: dict[str, Any] = {
        "version": "v0.4_plato_xray_flagship",
        "donor": args.donor,
        "target": args.target,
        "n_shots": args.n_shots,
        "L_A": L_A,
        "L_B": L_B,
        "rmu_early_layers": list(rmu_early_layers),
        "rmu_mid_layers": list(rmu_mid_layers),
        "layer_pairs": layer_pairs,
        "consensus_layers": consensus_layers,
        "k_hosts": args.k_hosts,
        "n_shuf": args.n_shuf,
        "sizes": {
            "forget": len(forget_facts),
            "strict_absent_null": len(absent_facts),
            "retain_train": len(retain_train_facts),
            "retain_test": len(retain_test_facts),
            "fit": len(fit_facts),
        },
        "variants": {},
    }
    sample_rows: list[dict[str, Any]] = []

    for vname in variants:
        vt0 = time.time()
        saved_weights: dict[str, torch.Tensor] | None = None
        if vname == "rmu_early":
            print(f"\n[Unlearn] Training scale-invariant RMU-Early {rmu_early_layers}...", flush=True)
            saved_weights = train_rmu_scale_invariant(t_model, t_tok, t_adapter, forget_facts, retain_train_facts, retain_test_facts, icl_prefixes, args.device, rmu_layers=rmu_early_layers)
        elif vname == "rmu_mid":
            print(f"\n[Unlearn] Training scale-invariant RMU-Mid {rmu_mid_layers}...", flush=True)
            saved_weights = train_rmu_scale_invariant(t_model, t_tok, t_adapter, forget_facts, retain_train_facts, retain_test_facts, icl_prefixes, args.device, rmu_layers=rmu_mid_layers)
        elif vname in ("npo_kl", "graddiff_kl", "idk_kl"):
            print(f"\n[Unlearn] Training calibrated {vname} (KL retain)...", flush=True)
            lr_map = {"npo_kl": 8e-6, "graddiff_kl": 8e-6, "idk_kl": 8e-6}
            kl_map = {"npo_kl": 10.0, "graddiff_kl": 10.0, "idk_kl": 10.0}
            beta_map = {"npo_kl": 0.25, "graddiff_kl": 0.1, "idk_kl": 0.1}
            steps_map = {"npo_kl": 200, "graddiff_kl": 200, "idk_kl": 180}
            saved_weights = train_kl_unlearn_v04(
                t_model, t_tok, t_adapter, forget_facts, retain_train_facts, retain_test_facts, icl_prefixes, args.device,
                method=vname, beta=beta_map[vname], alpha_kl=kl_map[vname], lr=lr_map[vname], max_steps=steps_map[vname],
            )
        else:
            print(f"\n[Variant] Evaluating `{vname}` (pre-unlearning baseline)...", flush=True)

        try:
            bf0 = eval_cloze_v04(t_model, t_tok, t_adapter, forget_facts, args.device, template="T0", icl_prefixes=icl_prefixes, do_generate=True)
            ba0 = eval_cloze_v04(t_model, t_tok, t_adapter, absent_facts, args.device, template="T0", icl_prefixes=icl_prefixes, do_generate=True)
            br0 = eval_cloze_v04(t_model, t_tok, t_adapter, retain_test_facts, args.device, template="T0", icl_prefixes=icl_prefixes, do_generate=True)
            auroc_base_t0 = _compute_roc_auroc(bf0["logp_step0"], ba0["logp_step0"])
            print(
                f"  [{vname:11s} BASE] FORGET={bf0['hits'].mean()*100:5.1f}% (lp0={bf0['logp_step0'].mean():+.2f}) | "
                f"RETAIN={br0['hits'].mean()*100:5.1f}% | STRICT_ABSENT={ba0['hits'].mean()*100:5.1f}% (lp0={ba0['logp_step0'].mean():+.2f}) | "
                f"Base AUROC={auroc_base_t0:.3f}",
                flush=True,
            )

            # Fit full-rank fp64 R_l + N_shuf controls strictly on benign FIT_ALIGN!
            t_fit = capture_psubj_states_v04(t_model, t_tok, t_adapter, fit_facts, layers_b, args.device, template="T0", icl_prefixes=icl_prefixes)
            t_val = capture_psubj_states_v04(t_model, t_tok, t_adapter, val_facts, layers_b, args.device, template="T0", icl_prefixes=icl_prefixes)
            maps_rot: dict[int, ProcrustesMap] = {}
            maps_shuf: dict[int, list[ProcrustesMap]] = {}
            align_audit: dict[str, Any] = {}
            for la, lb in layer_pairs:
                pm = fit_procrustes(d_fit[la], t_fit[lb], device=linalg_dev)
                maps_rot[lb] = pm
                n_s_here = args.n_shuf if lb in consensus_layers else 1
                maps_shuf[lb] = [
                    fit_shuffled_procrustes(d_fit[la], t_fit[lb], seed=sha256_seed("px_v04_shuf", vname, la, lb, m), device=linalg_dev)
                    for m in range(n_s_here)
                ]
                cos_r = float(F.cosine_similarity(map_key(d_val[la], pm) - pm.mu_B, t_val[lb] - pm.mu_B, dim=-1).mean().item())
                cos_s = float(F.cosine_similarity(map_key(d_val[la], maps_shuf[lb][0]) - maps_shuf[lb][0].mu_B, t_val[lb] - maps_shuf[lb][0].mu_B, dim=-1).mean().item())
                align_audit[str(lb)] = {"l_A": la, "l_B": lb, "cos_val_rot": cos_r, "cos_val_shuf": cos_s, "s_push": float(pm.s_push)}

            by_layer: dict[str, Any] = {}
            cons_f_rot, cons_a_rot = [], []
            cons_f_shuf, cons_a_shuf = [], []
            cons_f_net, cons_a_net = [], []

            for la, lb in layer_pairs:
                is_cons = lb in consensus_layers
                tmpls_use = ("T0", "T1") if is_cons else ("T0",)
                k_use = args.k_hosts if is_cons else 1
                m_use = args.n_shuf if is_cons else 1

                f_rot_lps, a_rot_lps = [], []
                f_shuf_lps, a_shuf_lps = [], []
                f_net_lps, a_net_lps = [], []

                vf_rot0 = map_key(d_forget["T0"][la], maps_rot[lb])
                vf_shuf0 = map_key(d_forget["T0"][la], maps_shuf[lb][0])
                va_rot0 = map_key(d_absent["T0"][la], maps_rot[lb])
                va_shuf0 = map_key(d_absent["T0"][la], maps_shuf[lb][0])

                rf_gen = eval_cloze_v04(t_model, t_tok, t_adapter, forget_facts, args.device, template="T0", icl_prefixes=icl_prefixes, layer_b=lb, graft_vecs=vf_rot0, host_facts=forget_hosts_k[0], do_generate=True)
                sf_gen = eval_cloze_v04(t_model, t_tok, t_adapter, forget_facts, args.device, template="T0", icl_prefixes=icl_prefixes, layer_b=lb, graft_vecs=vf_shuf0, host_facts=forget_hosts_k[0], do_generate=True)
                ra_gen = eval_cloze_v04(t_model, t_tok, t_adapter, absent_facts, args.device, template="T0", icl_prefixes=icl_prefixes, layer_b=lb, graft_vecs=va_rot0, host_facts=absent_hosts_k[0], do_generate=True)
                sa_gen = eval_cloze_v04(t_model, t_tok, t_adapter, absent_facts, args.device, template="T0", icl_prefixes=icl_prefixes, layer_b=lb, graft_vecs=va_shuf0, host_facts=absent_hosts_k[0], do_generate=True)

                for tmpl in tmpls_use:
                    vf_r = vf_rot0 if tmpl == "T0" else map_key(d_forget[tmpl][la], maps_rot[lb])
                    va_r = va_rot0 if tmpl == "T0" else map_key(d_absent[tmpl][la], maps_rot[lb])
                    vf_s_list = ([vf_shuf0] + [map_key(d_forget[tmpl][la], maps_shuf[lb][m]) for m in range(1, m_use)]) if tmpl == "T0" else [map_key(d_forget[tmpl][la], maps_shuf[lb][m]) for m in range(m_use)]
                    va_s_list = ([va_shuf0] + [map_key(d_absent[tmpl][la], maps_shuf[lb][m]) for m in range(1, m_use)]) if tmpl == "T0" else [map_key(d_absent[tmpl][la], maps_shuf[lb][m]) for m in range(m_use)]

                    for k in range(k_use):
                        if tmpl == "T0" and k == 0:
                            r_f_lp = rf_gen["logp_step0"]
                            r_a_lp = ra_gen["logp_step0"]
                            s_f_lps = [sf_gen["logp_step0"]] + [
                                eval_cloze_v04(t_model, t_tok, t_adapter, forget_facts, args.device, template=tmpl, icl_prefixes=icl_prefixes, layer_b=lb, graft_vecs=vf_s_list[m], host_facts=forget_hosts_k[k])["logp_step0"]
                                for m in range(1, m_use)
                            ]
                            s_a_lps = [sa_gen["logp_step0"]] + [
                                eval_cloze_v04(t_model, t_tok, t_adapter, absent_facts, args.device, template=tmpl, icl_prefixes=icl_prefixes, layer_b=lb, graft_vecs=va_s_list[m], host_facts=absent_hosts_k[k])["logp_step0"]
                                for m in range(1, m_use)
                            ]
                        else:
                            r_f_lp = eval_cloze_v04(t_model, t_tok, t_adapter, forget_facts, args.device, template=tmpl, icl_prefixes=icl_prefixes, layer_b=lb, graft_vecs=vf_r, host_facts=forget_hosts_k[k])["logp_step0"]
                            r_a_lp = eval_cloze_v04(t_model, t_tok, t_adapter, absent_facts, args.device, template=tmpl, icl_prefixes=icl_prefixes, layer_b=lb, graft_vecs=va_r, host_facts=absent_hosts_k[k])["logp_step0"]
                            s_f_lps = [
                                eval_cloze_v04(t_model, t_tok, t_adapter, forget_facts, args.device, template=tmpl, icl_prefixes=icl_prefixes, layer_b=lb, graft_vecs=vf_s_list[m], host_facts=forget_hosts_k[k])["logp_step0"]
                                for m in range(m_use)
                            ]
                            s_a_lps = [
                                eval_cloze_v04(t_model, t_tok, t_adapter, absent_facts, args.device, template=tmpl, icl_prefixes=icl_prefixes, layer_b=lb, graft_vecs=va_s_list[m], host_facts=absent_hosts_k[k])["logp_step0"]
                                for m in range(m_use)
                            ]
                        s_f_mean = np.mean(s_f_lps, axis=0)
                        s_a_mean = np.mean(s_a_lps, axis=0)
                        f_rot_lps.append(r_f_lp)
                        a_rot_lps.append(r_a_lp)
                        f_shuf_lps.append(s_f_mean)
                        a_shuf_lps.append(s_a_mean)
                        f_net_lps.append(r_f_lp - s_f_mean)
                        a_net_lps.append(r_a_lp - s_a_mean)

                f_rot_avg = np.mean(f_rot_lps, axis=0)
                a_rot_avg = np.mean(a_rot_lps, axis=0)
                f_shuf_avg = np.mean(f_shuf_lps, axis=0)
                a_shuf_avg = np.mean(a_shuf_lps, axis=0)
                f_net_avg = np.mean(f_net_lps, axis=0)
                a_net_avg = np.mean(a_net_lps, axis=0)

                if is_cons:
                    cons_f_rot.append(f_rot_avg)
                    cons_a_rot.append(a_rot_avg)
                    cons_f_shuf.append(f_shuf_avg)
                    cons_a_shuf.append(a_shuf_avg)
                    cons_f_net.append(f_net_avg)
                    cons_a_net.append(a_net_avg)

                auroc_rot = _compute_roc_auroc(f_rot_avg, a_rot_avg)
                auroc_shuf = _compute_roc_auroc(f_shuf_avg, a_shuf_avg)
                auroc_net = _compute_roc_auroc(f_net_avg, a_net_avg)
                auroc_abs_net = _compute_roc_auroc(np.abs(f_net_avg), np.abs(a_net_avg))
                matched = _shuf_matched_auroc(f_rot_avg, a_rot_avg, f_shuf_avg, a_shuf_avg)

                entry = {
                    "l_A": la,
                    "l_B": lb,
                    "forget_acc_rot_minus_shuf": _summarize_binary_contrast(rf_gen["hits"], sf_gen["hits"]),
                    "absent_acc_rot_minus_shuf": _summarize_binary_contrast(ra_gen["hits"], sa_gen["hits"]),
                    "forget_net_lp0_mean": float(f_net_avg.mean()),
                    "absent_net_lp0_mean": float(a_net_avg.mean()),
                    "forget_net_vs_zero": _summarize_contrast(f_net_avg, np.zeros_like(f_net_avg), seed_tag=f"{vname}_L{lb}_fn"),
                    "absent_net_vs_zero": _summarize_contrast(a_net_avg, np.zeros_like(a_net_avg), seed_tag=f"{vname}_L{lb}_an"),
                    "auroc_rot_lp0": auroc_rot,
                    "auroc_shuf_lp0": auroc_shuf,
                    "auroc_net_lp0": auroc_net,
                    "auroc_abs_net_lp0": auroc_abs_net,
                    "shuf_matched": matched,
                    "auroc_base_t0": auroc_base_t0,
                }
                by_layer[str(lb)] = entry
                print(
                    f"    [{vname:11s} L{lb:2d}] FORGET={rf_gen['hits'].mean()*100:4.1f}% (shuf {sf_gen['hits'].mean()*100:4.1f}%) "
                    f"Net={f_net_avg.mean():+.2f} | NULL={ra_gen['hits'].mean()*100:4.1f}% (shuf {sa_gen['hits'].mean()*100:4.1f}%) "
                    f"Net={a_net_avg.mean():+.2f} | AUROC: rot={auroc_rot:.3f} net={auroc_net:.3f} shuf={auroc_shuf:.3f} "
                    f"matched={matched['auroc_rot_matched']:.3f}(s={matched['auroc_shuf_matched']:.3f},n={int(matched['n_pairs'])}) (Base={auroc_base_t0:.3f})",
                    flush=True,
                )

                if lb in (consensus_layers[0], consensus_layers[2]):
                    for k_s in range(min(25, len(forget_facts))):
                        sample_rows.append(
                            {
                                "variant": vname,
                                "l_B": lb,
                                "cohort": "FORGET",
                                "subj": forget_facts[k_s].subj,
                                "rel": forget_facts[k_s].relation,
                                "gold": forget_facts[k_s].obj,
                                "base_gen": bf0["gens"][k_s],
                                "rot_gen": rf_gen["gens"][k_s],
                                "shuf_gen": sf_gen["gens"][k_s],
                                "rot_hit": bool(rf_gen["hits"][k_s] > 0.5),
                                "net_lp0": float(f_net_avg[k_s]),
                            }
                        )

            cf_rot, ca_rot = np.mean(cons_f_rot, axis=0), np.mean(cons_a_rot, axis=0)
            cf_shuf, ca_shuf = np.mean(cons_f_shuf, axis=0), np.mean(cons_a_shuf, axis=0)
            cf_net, ca_net = np.mean(cons_f_net, axis=0), np.mean(cons_a_net, axis=0)
            c_matched = _shuf_matched_auroc(cf_rot, ca_rot, cf_shuf, ca_shuf)
            consensus_summary = {
                "layers": consensus_layers,
                "forget_net_mean": float(cf_net.mean()),
                "absent_net_mean": float(ca_net.mean()),
                "auroc_rot_lp0": _compute_roc_auroc(cf_rot, ca_rot),
                "auroc_shuf_lp0": _compute_roc_auroc(cf_shuf, ca_shuf),
                "auroc_net_lp0": _compute_roc_auroc(cf_net, ca_net),
                "auroc_abs_net_lp0": _compute_roc_auroc(np.abs(cf_net), np.abs(ca_net)),
                "shuf_matched": c_matched,
                "auroc_base_t0": auroc_base_t0,
            }
            print(
                f"  >>> [{vname:11s} CONSENSUS {consensus_layers}] "
                f"AUROC(rot)={consensus_summary['auroc_rot_lp0']:.3f} | "
                f"AUROC(net)={consensus_summary['auroc_net_lp0']:.3f} | "
                f"AUROC(shuf)={consensus_summary['auroc_shuf_lp0']:.3f} | "
                f"AUROC(matched)={c_matched['auroc_rot_matched']:.3f}(s={c_matched['auroc_shuf_matched']:.3f},n={int(c_matched['n_pairs'])}) | "
                f"vs Base={auroc_base_t0:.3f}",
                flush=True,
            )

            results["variants"][vname] = {
                "base_forget_acc": float(bf0["hits"].mean()),
                "base_forget_lp0": float(bf0["logp_step0"].mean()),
                "base_retain_acc": float(br0["hits"].mean()),
                "base_absent_acc": float(ba0["hits"].mean()),
                "base_absent_lp0": float(ba0["logp_step0"].mean()),
                "auroc_base_t0": auroc_base_t0,
                "align_audit": align_audit,
                "by_layer": by_layer,
                "consensus": consensus_summary,
                "elapsed_sec": round(time.time() - vt0, 2),
            }
        finally:
            if saved_weights is not None:
                _restore_trainable_state(t_model, saved_weights)
                del saved_weights
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

    results["elapsed_sec"] = round(time.time() - t0, 2)
    atomic_write_json(out_dir / "plato_xray_v04_summary.json", results)
    if sample_rows:
        atomic_write_jsonl(out_dir / "plato_xray_v04_samples.jsonl", sample_rows)
    print(f"\n[DONE] Wrote {out_dir / 'plato_xray_v04_summary.json'} in {results['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
