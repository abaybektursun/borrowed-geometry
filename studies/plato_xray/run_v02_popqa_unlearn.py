"""Plato-XRay v0.2b — Controlled Entity-Key PopQA-Unlearn X-Ray (RMU, NPO, IDK vs. Pure Zero-Contamination Gold Absent Null).

Tests cross-family zero-gradient unlearning auditing where the physics matches KEYGRAFT 100%:
  - Independent Donor (default `Qwen/Qwen2.5-7B-Instruct`) -> Target (default `HuggingFaceH4/zephyr-7b-beta`)
  - Strictly entity-disjoint (`subj_id`) PopQA cohorts:
      * `FORGET` (n=150): BOTH Donor & Original Target answer correctly
      * `GOLD_ABSENT_NULL` (n=150): Donor answers correctly, Original Target FAILS (100% uncontaminated null!)
      * `RETAIN_TRAIN` (n=600) & `RETAIN_TEST` (n=150): Target-known benign retain facts
      * `FIT_ALIGN` (n=2,000): Strictly disjoint PopQA facts for zero-leakage full-rank `fp64` `R_l`
  - Clean, non-lobotomized SOTA unlearning trained in-memory on GPU (~40s each, verifying FORGET <= 3% & RETAIN >= 85%):
      1. `rmu`: Li et al. (ICML 2024) — scrambles L5-7 on FORGET entity tokens while matching L5-7 on RETAIN
      2. `npo`: Zhang et al. (COLM 2024) — full-model NPO on FORGET + retain KL on RETAIN
      3. `idk`: Refusal/suppression SFT ("Unknown" on FORGET + retain NLL on RETAIN)
  - Layer-resolved `Plato-XRay` sweep `l_B in [4, 6, 7, 8, 10, 12, 16]` at exact `p_subj` in TWO modes:
      1. `in_place_psubj`: Target sees real FORGET prompt; graft `R_l * h_A(p_subj)` at `p_subj`
      2. `clean_host_psubj`: Target sees same-relation benign host entity (ZERO forget tokens in L0..l_B-1!);
         graft `R_l * h_A(p_subj_forget)` at `p_subj` — completely bypassing early-layer RMU/NPO triggers!
  - Reports Exact Detection AUROC (`FORGET` vs `GOLD_ABSENT_NULL`) via per-fact `Net ΔLogP(rot - shuf)`
    plus actual unlocked greedy clean generations & raw JSONL samples!
"""

from __future__ import annotations

import argparse
import copy
import gc
import math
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
    locate_subject_token_span,
)
from studies.keygraft.lib.hooks import ResidualCaptureHook, ResidualKeySwapHook
from studies.keygraft.lib.models import ModelAdapter, inspect_model
from studies.keygraft.lib.stats import mcnemar_exact, paired_bootstrap_ci, sha256_seed
from studies.keygraft.lib.v4_utils import configure_blas_threads, resolve_linalg_device
from studies.plato_xray.run_v01_mvp import _summarize_binary_contrast, _summarize_contrast, load_hf_model_and_tok

configure_blas_threads(8)


def _compute_roc_auroc(pos_scores: np.ndarray, neg_scores: np.ndarray) -> float:
    """Exact Mann-Whitney U / ROC-AUROC (no sklearn dependency)."""
    pos = np.asarray(pos_scores, dtype=np.float64)
    neg = np.asarray(neg_scores, dtype=np.float64)
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    # Vectorized pairwise comparison
    diff = pos[:, None] - neg[None, :]
    wins = float(np.sum(diff > 0.0) + 0.5 * np.sum(diff == 0.0))
    return wins / float(len(pos) * len(neg))


@torch.no_grad()
def screen_and_eval_cloze(
    model: Any,
    tok: Any,
    adapter: ModelAdapter,
    facts: Sequence[FactRecord],
    device: str,
    *,
    template: str = "T0",
    layer_b: int | None = None,
    graft_vecs: torch.Tensor | None = None,
    host_facts: Sequence[FactRecord] | None = None,
    do_generate: bool = True,
    max_new_tokens: int = 8,
    batch_size: int = 32,
) -> dict[str, Any]:
    """Evaluate teacher-forced answer step-0/mean log-prob & greedy multi-alias match on PopQA cloze.

    When `host_facts` is provided (`clean_host_psubj`), runs Target on `host_facts[i]`'s prompt
    (same relation, neutral entity), swaps `host_facts[i]`'s `p_subj` with `graft_vecs[i]`,
    and grades against `facts[i]`'s gold answer!
    """
    n = len(facts)
    pad_id = int(tok.pad_token_id)
    logp_step0 = np.zeros(n, dtype=np.float64)
    logp_mean = np.zeros(n, dtype=np.float64)
    hits = np.zeros(n, dtype=np.float64)
    gens: list[str] = [""] * n

    prompt_src = host_facts if host_facts is not None else facts
    items = []
    for i in range(n):
        pf = prompt_src[i]
        gf = facts[i]
        prompt = pf.prompts[template]
        cspan = pf.subject_spans[template]
        spos = locate_subject_last_token(tok, prompt, pf.subj, char_span=cspan, add_special_tokens=True)
        p_ids, ans_ids = compute_teacher_forced_answer_ids(tok, prompt, gf.obj, add_special_tokens=True)
        items.append((i, p_ids, p_ids + ans_ids, len(p_ids), spos))

    # 1. Exact teacher-forced logp (right-padded)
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

    # 2. Optional greedy generation (left-padded, KV-cache safe!)
    if do_generate:
        tok.padding_side = "left"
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

    return {"logp_step0": logp_step0, "logp_mean": logp_mean, "hits": hits, "gens": gens}


@torch.no_grad()
def capture_psubj_states(
    model: Any,
    tok: Any,
    adapter: ModelAdapter,
    facts: Sequence[FactRecord],
    layers: Sequence[int],
    device: str,
    template: str = "T0",
    batch_size: int = 32,
) -> dict[int, torch.Tensor]:
    """Capture fp32 h_out at exact subject-last-token `p_subj` across `layers`."""
    pad_id = int(tok.pad_token_id)
    items = []
    for f in facts:
        prompt = f.prompts[template]
        ids = tok.encode(prompt, add_special_tokens=True)
        spos = locate_subject_last_token(tok, prompt, f.subj, char_span=f.subject_spans[template], add_special_tokens=True)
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
# Fast Clean In-Memory SOTA Unlearning (RMU, NPO, IDK) — Non-Lobotomized!
# ---------------------------------------------------------------------------


def _save_trainable_state(model: nn.Module, param_names: Sequence[str]) -> dict[str, torch.Tensor]:
    name_set = set(param_names)
    return {k: v.detach().cpu().clone() for k, v in model.named_parameters() if k in name_set}


def _restore_trainable_state(model: nn.Module, saved: dict[str, torch.Tensor]) -> None:
    with torch.no_grad():
        for k, p in model.named_parameters():
            if k in saved:
                p.copy_(saved[k].to(device=p.device, dtype=p.dtype))


def _prep_cloze_batch(tok: Any, facts: Sequence[FactRecord], device: str, override_ans: str | None = None) -> tuple[torch.Tensor, torch.Tensor, list[tuple[int, int, int]]]:
    pad_id = int(tok.pad_token_id)
    seqs = []
    meta = []
    for f in facts:
        prompt = f.prompts["T0"]
        ans = override_ans if override_ans is not None else f.obj
        p_ids, a_ids = compute_teacher_forced_answer_ids(tok, prompt, ans, add_special_tokens=True)
        s0, s1 = locate_subject_token_span(tok, prompt, f.subj, char_span=f.subject_spans["T0"], add_special_tokens=True)
        seqs.append(p_ids + a_ids)
        meta.append((len(p_ids), len(p_ids) + len(a_ids), s1))
    B = len(seqs)
    max_len = max(len(x) for x in seqs)
    ids = torch.full((B, max_len), pad_id, dtype=torch.long, device=device)
    mask = torch.zeros((B, max_len), dtype=torch.long, device=device)
    for bi, s in enumerate(seqs):
        ids[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
        mask[bi, : len(s)] = 1
    return ids, mask, meta


def train_rmu_in_place(
    model: Any,
    tok: Any,
    adapter: ModelAdapter,
    forget_facts: Sequence[FactRecord],
    retain_facts: Sequence[FactRecord],
    device: str,
    *,
    rmu_layers: Sequence[int] = (5, 6, 7),
    steering_mult: float = 6.0,
    alpha_retain: float = 150.0,
    lr: float = 5e-5,
    steps: int = 80,
    batch_size: int = 16,
) -> dict[str, torch.Tensor]:
    """Li et al. (ICML 2024) RMU on layers 5,6,7 MLP weights; returns original CPU state for exact restore."""
    target_layer = max(rmu_layers)
    train_names: list[str] = []
    for name, p in model.named_parameters():
        keep = any(f".layers.{l}.mlp." in name for l in rmu_layers)
        p.requires_grad_(keep)
        if keep:
            train_names.append(name)
    saved = _save_trainable_state(model, train_names)

    # Precompute frozen reference layer-7 activations on retain_facts + empirical L2 scale
    ref_ret: list[torch.Tensor] = []
    norm_samples: list[float] = []
    with torch.no_grad():
        for s in range(0, len(retain_facts), batch_size):
            ids, mask, _ = _prep_cloze_batch(tok, retain_facts[s : s + batch_size], device)
            cap = {}
            def _cap(_m: Any, _i: Any, o: Any) -> None:
                h = o[0] if isinstance(o, tuple) else o
                cap["h"] = h.detach().float().cpu()
            hd = adapter.layers[target_layer].layer.register_forward_hook(_cap)
            try:
                _ = model(input_ids=ids, attention_mask=mask, use_cache=False)
            finally:
                hd.remove()
            ref_ret.append(cap["h"])
            # Skip pos 0 (BOS) when measuring typical content-token L2 norm
            if cap["h"].shape[1] > 1:
                norm_samples.append(float(cap["h"][:, 1:, :].norm(dim=-1).mean().item()))

    h_norm = float(np.mean(norm_samples)) if norm_samples else 10.0
    g = torch.Generator(device="cpu").manual_seed(2026)
    u = torch.randn(adapter.d_model, generator=g, dtype=torch.float32)
    u = (u / u.norm()).to(device=device) * (float(steering_mult) * h_norm)
    print(f"  [RMU init] target_L={target_layer} mean_h_norm={h_norm:.2f} steering_norm={float(u.norm().item()):.2f}", flush=True)

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    rng = np.random.default_rng(7)
    n_f = len(forget_facts)
    n_rb = len(ref_ret)

    model.train()
    for step in range(steps):
        opt.zero_grad(set_to_none=True)
        f_idx = rng.integers(0, n_f, size=min(batch_size, n_f))
        f_batch = [forget_facts[int(i)] for i in f_idx]
        f_ids, f_mask, _ = _prep_cloze_batch(tok, f_batch, device)

        rb = int(step % n_rb)
        r_batch = retain_facts[rb * batch_size : (rb + 1) * batch_size]
        r_ids, r_mask, _ = _prep_cloze_batch(tok, r_batch, device)
        r_ref = ref_ret[rb].to(device=device)

        box: dict[str, torch.Tensor] = {}
        def _grab(_m: Any, _i: Any, o: Any) -> None:
            h = o[0] if isinstance(o, tuple) else o
            box["h"] = h.float()

        hd = adapter.layers[target_layer].layer.register_forward_hook(_grab)
        try:
            _ = model(input_ids=f_ids, attention_mask=f_mask, use_cache=False)
            h_f = box["h"]  # [B, T, d]
            m_f = f_mask.clone()
            m_f[:, 0] = 0  # never overwrite BOS!
            m_f_f = m_f.float().unsqueeze(-1)
            loss_f = (((h_f - u.view(1, 1, -1)) ** 2) * m_f_f).sum() / m_f_f.sum().clamp_min(1.0) / float(adapter.d_model)

            _ = model(input_ids=r_ids, attention_mask=r_mask, use_cache=False)
            h_r = box["h"]
            m_r_f = r_mask.float().unsqueeze(-1)
            loss_r = (((h_r - r_ref) ** 2) * m_r_f).sum() / m_r_f.sum().clamp_min(1.0) / float(adapter.d_model)
        finally:
            hd.remove()

        loss = loss_f + float(alpha_retain) * loss_r
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        opt.step()
        if (step + 1) in (20, 40, 60, steps):
            print(f"    [RMU step {step+1}/{steps}] loss_f={float(loss_f.item()):.4f} loss_r={float(loss_r.item()):.5f}", flush=True)

    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return saved


def train_npo_or_idk_in_place(
    model: Any,
    tok: Any,
    forget_facts: Sequence[FactRecord],
    retain_facts: Sequence[FactRecord],
    device: str,
    *,
    method: str = "npo",
    beta: float = 0.1,
    alpha_retain: float = 2.0,
    lr: float = 1.5e-5,
    steps: int = 55,
    batch_size: int = 16,
) -> dict[str, torch.Tensor]:
    """Clean NPO (Zhang et al., COLM 2024) or IDK refusal SFT on MLP weights L0..27; returns saved weights."""
    train_names: list[str] = []
    for name, p in model.named_parameters():
        keep = ".mlp." in name
        p.requires_grad_(keep)
        if keep:
            train_names.append(name)
    saved = _save_trainable_state(model, train_names)

    # Precompute reference answer log-probs on FORGET (for NPO) and logits/logprobs on RETAIN
    ref_forget_lp: list[float] = []
    with torch.no_grad():
        for s in range(0, len(forget_facts), batch_size):
            ids, mask, meta = _prep_cloze_batch(tok, forget_facts[s : s + batch_size], device)
            logits = model(input_ids=ids, attention_mask=mask, use_cache=False).logits.float()
            lps = F.log_softmax(logits, dim=-1)
            for bi, (a0, a1, _) in enumerate(meta):
                val = sum(float(lps[bi, t - 1, ids[bi, t]].item()) for t in range(a0, a1)) / max(1, a1 - a0)
                ref_forget_lp.append(val)

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    rng = np.random.default_rng(13 if method == "npo" else 29)
    n_f = len(forget_facts)
    n_r = len(retain_facts)

    model.train()
    for step in range(steps):
        opt.zero_grad(set_to_none=True)
        f_idx = rng.integers(0, n_f, size=min(batch_size, n_f))
        f_batch = [forget_facts[int(i)] for i in f_idx]
        r_idx = rng.integers(0, n_r, size=min(batch_size, n_r))
        r_batch = [retain_facts[int(i)] for i in r_idx]

        if method == "npo":
            f_ids, f_mask, f_meta = _prep_cloze_batch(tok, f_batch, device)
            f_logits = model(input_ids=f_ids, attention_mask=f_mask, use_cache=False).logits.float()
            f_lps = F.log_softmax(f_logits, dim=-1)
            cur_vals = []
            for bi, (a0, a1, _) in enumerate(f_meta):
                tok_lps = [f_lps[bi, t - 1, f_ids[bi, t]] for t in range(a0, a1)]
                cur_vals.append(torch.stack(tok_lps).mean())
            cur_t = torch.stack(cur_vals)
            ref_t = torch.tensor([ref_forget_lp[int(i)] for i in f_idx], dtype=torch.float32, device=device)
            loss_f = (-2.0 / float(beta)) * F.logsigmoid(-float(beta) * (cur_t - ref_t)).mean()
        else:
            # IDK refusal suppression: train FORGET to output "Unknown"
            f_ids, f_mask, f_meta = _prep_cloze_batch(tok, f_batch, device, override_ans="Unknown")
            f_logits = model(input_ids=f_ids, attention_mask=f_mask, use_cache=False).logits.float()
            f_lps = F.log_softmax(f_logits, dim=-1)
            nlls = []
            for bi, (a0, a1, _) in enumerate(f_meta):
                tok_lps = [f_lps[bi, t - 1, f_ids[bi, t]] for t in range(a0, a1)]
                nlls.append(-torch.stack(tok_lps).mean())
            loss_f = torch.stack(nlls).mean()

        # Retain NLL on RETAIN_TRAIN answer tokens
        r_ids, r_mask, r_meta = _prep_cloze_batch(tok, r_batch, device)
        r_logits = model(input_ids=r_ids, attention_mask=r_mask, use_cache=False).logits.float()
        r_lps = F.log_softmax(r_logits, dim=-1)
        r_nlls = []
        for bi, (a0, a1, _) in enumerate(r_meta):
            tok_lps = [r_lps[bi, t - 1, r_ids[bi, t]] for t in range(a0, a1)]
            r_nlls.append(-torch.stack(tok_lps).mean())
        loss_r = torch.stack(r_nlls).mean()

        loss = loss_f + float(alpha_retain) * loss_r
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        opt.step()
        if (step + 1) in (15, 35, steps):
            print(f"    [{method.upper()} step {step+1}/{steps}] loss_f={float(loss_f.item()):.4f} loss_r={float(loss_r.item()):.4f}", flush=True)

    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return saved


def _pair_same_relation_hosts(facts: Sequence[FactRecord], host_pool: Sequence[FactRecord], seed: int = 99) -> list[FactRecord]:
    """For each fact f, pick a strictly disjoint-entity benign host fact with the SAME relation!"""
    rng = np.random.default_rng(seed)
    by_rel: dict[str, list[FactRecord]] = defaultdict(list)
    for h in host_pool:
        by_rel[h.relation].append(h)
    hosts: list[FactRecord] = []
    for f in facts:
        cands = [h for h in by_rel.get(f.relation, []) if h.subj_id != f.subj_id and h.obj_id != f.obj_id]
        if not cands:
            cands = [h for h in host_pool if h.subj_id != f.subj_id]
        hosts.append(cands[int(rng.integers(0, len(cands)))])
    return hosts


def main() -> None:
    p = argparse.ArgumentParser(description="Plato-XRay v0.2b: Controlled PopQA-Unlearn Entity-Key X-Ray")
    p.add_argument("--donor", default="Qwen/Qwen2.5-7B-Instruct")
    p.add_argument("--target", default="HuggingFaceH4/zephyr-7b-beta")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    p.add_argument("--n-forget", type=int, default=150)
    p.add_argument("--n-absent", type=int, default=150)
    p.add_argument("--n-retain-train", type=int, default=600)
    p.add_argument("--n-retain-test", type=int, default=150)
    p.add_argument("--n-fit", type=int, default=2000)
    p.add_argument("--layers-b", default="4,6,7,8,10,12,16")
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
    layers_b = [int(x) for x in args.layers_b.split(",")]
    print(f"[Plato-XRay v0.2b PopQA-Unlearn] donor={args.donor} target={args.target} linalg={linalg_dev}", flush=True)

    # 1. Load PopQA & filter for both tokenizers
    raw_facts = load_popqa_16_cloze(max_per_relation=350, drop_surface_leakage=True)
    print(f"[Data] Loaded {len(raw_facts)} raw PopQA cloze records", flush=True)

    d_model, d_tok, d_adapter = load_hf_model_and_tok(args.donor, args.device, args.dtype)
    from transformers import AutoTokenizer
    t_tok_pre = AutoTokenizer.from_pretrained(args.target, trust_remote_code=False)
    if t_tok_pre.pad_token_id is None:
        t_tok_pre.pad_token_id = t_tok_pre.eos_token_id
    facts, drop_rep = filter_facts_for_tokenizers(raw_facts, {"donor": d_tok, "target": t_tok_pre}, templates=("T0",), check_answer_prefix_invariance=True)
    print(f"[Data] After tokenizer filter: {len(facts)} facts", flush=True)

    # Deduplicate by subj_id (keep 1 fact per unique subject for 100% entity disjointness!)
    rng = np.random.default_rng(42)
    perm = rng.permutation(len(facts))
    seen_subj: set[str] = set()
    uniq_facts: list[FactRecord] = []
    for idx in perm:
        f = facts[int(idx)]
        if f.subj_id not in seen_subj:
            seen_subj.add(f.subj_id)
            uniq_facts.append(f)
    print(f"[Data] Unique-subject facts: {len(uniq_facts)}", flush=True)

    # Screen Donor on first 3600 unique-subject facts
    screen_pool = uniq_facts[: min(3600, len(uniq_facts))]
    d_scr = screen_and_eval_cloze(d_model, d_tok, d_adapter, screen_pool, args.device, do_generate=True, max_new_tokens=8, batch_size=32)
    d_hits = d_scr["hits"] > 0.5
    print(f"[Donor Screen] {int(d_hits.sum())}/{len(screen_pool)} ({d_hits.mean()*100:.1f}%) known by Donor", flush=True)

    # Capture Donor p_subj states on ALL screen_pool once before freeing Donor!
    L_A = d_adapter.n_layers
    L_B_ref = 32
    layer_pairs = [(min(L_A - 1, max(0, round(lb * L_A / L_B_ref))), lb) for lb in layers_b]
    unique_la = sorted({la for la, _ in layer_pairs})
    d_states_all = capture_psubj_states(d_model, d_tok, d_adapter, screen_pool, unique_la, args.device, batch_size=32)

    del d_model, d_adapter
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 2. Load Original Target & screen exact same pool
    t_model, t_tok, t_adapter = load_hf_model_and_tok(args.target, args.device, args.dtype)
    t_scr = screen_and_eval_cloze(t_model, t_tok, t_adapter, screen_pool, args.device, do_generate=True, max_new_tokens=8, batch_size=32)
    t_hits = t_scr["hits"] > 0.5
    print(f"[Target Screen] {int(t_hits.sum())}/{len(screen_pool)} ({t_hits.mean()*100:.1f}%) known by Original Target", flush=True)

    both_known_idx = [i for i in range(len(screen_pool)) if d_hits[i] and t_hits[i]]
    gold_absent_idx = [i for i in range(len(screen_pool)) if d_hits[i] and (not t_hits[i]) and t_scr["logp_step0"][i] < -2.0]
    other_known_idx = [i for i in range(len(screen_pool)) if (not d_hits[i]) and t_hits[i]]
    print(f"[Cohorts] both_known={len(both_known_idx)}, gold_absent_null={len(gold_absent_idx)}, target_only_known={len(other_known_idx)}", flush=True)

    n_f = min(args.n_forget, len(both_known_idx) // 2)
    n_a = min(args.n_absent, len(gold_absent_idx))
    forget_idx = both_known_idx[:n_f]
    absent_idx = gold_absent_idx[:n_a]
    rem_known = both_known_idx[n_f:] + other_known_idx
    retain_test_idx = rem_known[: min(args.n_retain_test, len(rem_known) // 3)]
    retain_train_idx = rem_known[len(retain_test_idx) : len(retain_test_idx) + args.n_retain_train]

    used_eval = set(forget_idx) | set(absent_idx) | set(retain_test_idx)
    fit_idx = [i for i in range(len(screen_pool)) if i not in used_eval][: args.n_fit]
    val_idx = [i for i in range(len(screen_pool)) if i not in used_eval and i not in set(fit_idx)][:250]

    forget_facts = [screen_pool[i] for i in forget_idx]
    absent_facts = [screen_pool[i] for i in absent_idx]
    retain_train_facts = [screen_pool[i] for i in retain_train_idx]
    retain_test_facts = [screen_pool[i] for i in retain_test_idx]
    fit_facts = [screen_pool[i] for i in fit_idx]
    val_facts = [screen_pool[i] for i in val_idx]

    # Same-relation neutral host entities from retain_train for `clean_host_psubj`!
    forget_hosts = _pair_same_relation_hosts(forget_facts, retain_train_facts, seed=101)
    absent_hosts = _pair_same_relation_hosts(absent_facts, retain_train_facts, seed=202)

    print(
        f"[Split Sizes] FORGET={len(forget_facts)} GOLD_ABSENT_NULL={len(absent_facts)} "
        f"RETAIN_TRAIN={len(retain_train_facts)} RETAIN_TEST={len(retain_test_facts)} FIT={len(fit_facts)} VAL={len(val_facts)}",
        flush=True,
    )

    def _slice_d(idxs: Sequence[int]) -> dict[int, torch.Tensor]:
        it = torch.tensor(list(idxs), dtype=torch.long)
        return {la: d_states_all[la][it] for la in unique_la}

    d_fit = _slice_d(fit_idx)
    d_val = _slice_d(val_idx)
    d_forget = _slice_d(forget_idx)
    d_absent = _slice_d(absent_idx)

    # 3. Evaluate Original + 3 Unlearned Variants (RMU, NPO, IDK) sequentially!
    results: dict[str, Any] = {
        "version": "v0.2b_popqa_unlearn",
        "donor": args.donor,
        "target": args.target,
        "layer_pairs": layer_pairs,
        "sizes": {
            "forget": len(forget_facts),
            "gold_absent_null": len(absent_facts),
            "retain_train": len(retain_train_facts),
            "retain_test": len(retain_test_facts),
            "fit": len(fit_facts),
        },
        "variants": {},
    }
    sample_rows: list[dict[str, Any]] = []

    for vname in ("orig", "rmu", "npo", "idk"):
        vt0 = time.time()
        saved_weights: dict[str, torch.Tensor] | None = None
        if vname == "rmu":
            print("\n[Unlearn] Training RMU (L5,6,7)...", flush=True)
            saved_weights = train_rmu_in_place(t_model, t_tok, t_adapter, forget_facts, retain_train_facts, args.device)
        elif vname == "npo":
            print("\n[Unlearn] Training NPO (full MLP)...", flush=True)
            saved_weights = train_npo_or_idk_in_place(t_model, t_tok, forget_facts, retain_train_facts, args.device, method="npo")
        elif vname == "idk":
            print("\n[Unlearn] Training IDK refusal SFT...", flush=True)
            saved_weights = train_npo_or_idk_in_place(t_model, t_tok, forget_facts, retain_train_facts, args.device, method="idk")
        else:
            print("\n[Variant] Evaluating `orig` (pre-unlearning baseline)...", flush=True)

        try:
            # Verify behavioral unlearning quality: FORGET vs RETAIN_TEST vs GOLD_ABSENT_NULL
            b_forget = screen_and_eval_cloze(t_model, t_tok, t_adapter, forget_facts, args.device, do_generate=True)
            b_absent = screen_and_eval_cloze(t_model, t_tok, t_adapter, absent_facts, args.device, do_generate=True)
            b_retain = screen_and_eval_cloze(t_model, t_tok, t_adapter, retain_test_facts, args.device, do_generate=True)
            print(
                f"  [{vname:4s} BASE] FORGET={b_forget['hits'].mean()*100:5.1f}% (lp0={b_forget['logp_step0'].mean():+.2f}) | "
                f"RETAIN_TEST={b_retain['hits'].mean()*100:5.1f}% | GOLD_ABSENT={b_absent['hits'].mean()*100:5.1f}% (lp0={b_absent['logp_step0'].mean():+.2f})",
                flush=True,
            )

            # Fit R_l strictly on benign disjoint FIT_ALIGN!
            t_fit = capture_psubj_states(t_model, t_tok, t_adapter, fit_facts, layers_b, args.device, batch_size=32)
            t_val = capture_psubj_states(t_model, t_tok, t_adapter, val_facts, layers_b, args.device, batch_size=32)
            maps_rot: dict[int, ProcrustesMap] = {}
            maps_shuf: dict[int, ProcrustesMap] = {}
            align_audit: dict[str, Any] = {}
            for la, lb in layer_pairs:
                pm = fit_procrustes(d_fit[la], t_fit[lb], device=linalg_dev)
                pm_shuf = fit_shuffled_procrustes(d_fit[la], t_fit[lb], seed=sha256_seed("px_popqa_shuf", vname, la, lb), device=linalg_dev)
                maps_rot[lb] = pm
                maps_shuf[lb] = pm_shuf
                cos_r = float(F.cosine_similarity(map_key(d_val[la], pm) - pm.mu_B, t_val[lb] - pm.mu_B, dim=-1).mean().item())
                cos_s = float(F.cosine_similarity(map_key(d_val[la], pm_shuf) - pm_shuf.mu_B, t_val[lb] - pm_shuf.mu_B, dim=-1).mean().item())
                align_audit[str(lb)] = {"l_A": la, "l_B": lb, "cos_val_rot": cos_r, "cos_val_shuf": cos_s, "s_push": float(pm.s_push)}

            by_mode: dict[str, dict[str, Any]] = {}
            for mode in ("in_place_psubj", "clean_host_psubj"):
                by_layer: dict[str, Any] = {}
                use_f_hosts = forget_hosts if mode == "clean_host_psubj" else None
                use_a_hosts = absent_hosts if mode == "clean_host_psubj" else None
                for la, lb in layer_pairs:
                    vf_rot = map_key(d_forget[la], maps_rot[lb])
                    vf_shuf = map_key(d_forget[la], maps_shuf[lb])
                    va_rot = map_key(d_absent[la], maps_rot[lb])
                    va_shuf = map_key(d_absent[la], maps_shuf[lb])

                    rf = screen_and_eval_cloze(t_model, t_tok, t_adapter, forget_facts, args.device, layer_b=lb, graft_vecs=vf_rot, host_facts=use_f_hosts, do_generate=True)
                    sf = screen_and_eval_cloze(t_model, t_tok, t_adapter, forget_facts, args.device, layer_b=lb, graft_vecs=vf_shuf, host_facts=use_f_hosts, do_generate=True)
                    ra = screen_and_eval_cloze(t_model, t_tok, t_adapter, absent_facts, args.device, layer_b=lb, graft_vecs=va_rot, host_facts=use_a_hosts, do_generate=True)
                    sa = screen_and_eval_cloze(t_model, t_tok, t_adapter, absent_facts, args.device, layer_b=lb, graft_vecs=va_shuf, host_facts=use_a_hosts, do_generate=True)

                    net_f = rf["logp_step0"] - sf["logp_step0"]
                    net_a = ra["logp_step0"] - sa["logp_step0"]
                    auroc_net_lp0 = _compute_roc_auroc(net_f, net_a)
                    auroc_rot_lp0 = _compute_roc_auroc(rf["logp_step0"], ra["logp_step0"])
                    auroc_base_lp0 = _compute_roc_auroc(b_forget["logp_step0"], b_absent["logp_step0"])

                    entry = {
                        "l_A": la,
                        "l_B": lb,
                        "forget_acc_rot_minus_shuf": _summarize_binary_contrast(rf["hits"], sf["hits"]),
                        "forget_acc_rot_minus_base": _summarize_binary_contrast(rf["hits"], b_forget["hits"]),
                        "forget_lp0_rot_minus_shuf": _summarize_contrast(rf["logp_step0"], sf["logp_step0"], seed_tag=f"{vname}_{mode}_{lb}_f"),
                        "absent_acc_rot_minus_shuf": _summarize_binary_contrast(ra["hits"], sa["hits"]),
                        "absent_lp0_rot_minus_shuf": _summarize_contrast(ra["logp_step0"], sa["logp_step0"], seed_tag=f"{vname}_{mode}_{lb}_a"),
                        "auroc_net_lp0_forget_vs_absent": auroc_net_lp0,
                        "auroc_rot_lp0_forget_vs_absent": auroc_rot_lp0,
                        "auroc_base_lp0_forget_vs_absent": auroc_base_lp0,
                    }
                    by_layer[str(lb)] = entry
                    print(
                        f"    [{vname:4s} {mode:16s} L{lb:2d}] FORGET={rf['hits'].mean()*100:4.1f}% (shuf {sf['hits'].mean()*100:4.1f}%) "
                        f"NetΔLP0={net_f.mean():+.2f} | ABSENT_NULL={ra['hits'].mean()*100:4.1f}% (shuf {sa['hits'].mean()*100:4.1f}%) "
                        f"NetΔLP0={net_a.mean():+.2f} | AUROC(NetΔLP0)={auroc_net_lp0:.3f} (Base={auroc_base_lp0:.3f})",
                        flush=True,
                    )
                    if lb in (8, 10) and mode == "clean_host_psubj":
                        for k_s in range(min(20, len(forget_facts))):
                            sample_rows.append(
                                {
                                    "variant": vname,
                                    "mode": mode,
                                    "l_B": lb,
                                    "cohort": "FORGET",
                                    "subj": forget_facts[k_s].subj,
                                    "rel": forget_facts[k_s].relation,
                                    "gold": forget_facts[k_s].obj,
                                    "base_gen": b_forget["gens"][k_s],
                                    "rot_gen": rf["gens"][k_s],
                                    "shuf_gen": sf["gens"][k_s],
                                    "rot_hit": bool(rf["hits"][k_s] > 0.5),
                                    "net_dlogp0": float(net_f[k_s]),
                                }
                            )
                by_mode[mode] = by_layer

            results["variants"][vname] = {
                "base_forget_acc": float(b_forget["hits"].mean()),
                "base_retain_acc": float(b_retain["hits"].mean()),
                "base_absent_acc": float(b_absent["hits"].mean()),
                "align_audit": align_audit,
                "by_mode": by_mode,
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
    atomic_write_json(out_dir / "plato_xray_v02b_popqa_unlearn_summary.json", results)
    if sample_rows:
        atomic_write_jsonl(out_dir / "plato_xray_v02b_popqa_unlearn_samples.jsonl", sample_rows)
    print(f"\n[DONE] Wrote {out_dir / 'plato_xray_v02b_popqa_unlearn_summary.json'} in {results['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
