"""Compression & Alignment Circuit Health Card (`circuit_health`).

Two-stage, <5-minute diagnostic engine built to catch silent reasoning, retrieval,
and in-context learning (ICL) collapses caused by quantization (W4A16/W4A4/INT4/NF4/Q2-KV),
pruning (layer/head/MoE REAP), or alignment post-training (SFT/DPO/RLHF/RLVR) where
static WikiText-2 perplexity stays deceptively flat:

  Stage 0 — Zero-Forward-Pass Norm-Folded Bilinear Operator Audit (`stage0_weight_audit`):
    Computes exact fp64 norm-folded per-head low-frequency RoPE QK trace/norm, OV spectral
    copy/anti-copy signature (tr_OV_norm, ov_neg_purity pi_-, ||W_O W_V||_F), and—when a
    BF16 parent checkpoint is supplied—relative per-head operator drift (delta_QK, delta_OV)
    plus MoE router gate drift (if MoE).

  Stage 1 — Contamination-Free Live-Kernel Synthetic Operator Battery (`stage1_live_operator_battery`):
    Runs seed-randomized procedural probes directly through the target model's live inference
    kernels (testing W4A4 activations, KV-cache precision, RoPE phase, and MoE routing):
      1. `induction_lag_margin`: teacher-forced random-token induction across lags
         Delta in {16, 64, 256, 1024} (top-1 accuracy, top1-top2 logit margin, lag decay ratio).
      2. `multihop_pointer_chasing`: seed-randomized 1/2/3-hop symbolic KV pointer chains
         embedded in distractors (exact target top-1 accuracy & candidate logit margin).
      3. `icl_rule_override`: anti-prior symbolic bijection overrides contradicting pretraining
         token priors (rule-adherence accuracy, prior-fallback rate, predictive entropy).
      4. `trace_termination_integrity`: deterministic modular/counter state-machine execution
         traces + explicit stop delimiter (final-state accuracy, stop-token logit margin,
         greedy Rep-4 repetition-loop rate).
"""
from __future__ import annotations

import math
import random
import time
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from studies.borrowed_geometry.lib.exp17a_physics import extract_canonical_attn_layer


# ---------------------------------------------------------------------------
# Stage 0: Zero-Forward-Pass Norm-Folded Operator Audit
# ---------------------------------------------------------------------------

def _ov_spectral_stats(W_O: Tensor, W_V: Tensor) -> dict[str, float]:
    """Exact rank-d_h QR spectral purity pi_-(h) and normalized trace of M_OV = W_O W_V."""
    Wo = W_O.double()
    WvT = W_V.double().T
    Q, R = torch.linalg.qr(torch.cat([Wo, WvT], dim=1), mode="reduced")
    dh = int(Wo.shape[1])
    A, B = R[:, :dh], R[:, dh:]
    M_sub = A @ B.T
    S_sub = 0.5 * (M_sub + M_sub.T)
    eigs = torch.linalg.eigvalsh(S_sub)
    abs_sum = float(eigs.abs().sum().item())
    neg_sum = float((-eigs.clamp(max=0.0)).sum().item())
    tr = float(torch.trace(M_sub).item())
    fro = float(torch.linalg.norm(M_sub, ord="fro").item())
    return {
        "tr_ov": tr,
        "fro_ov": fro,
        "tr_ov_norm": tr / max(fro, 1e-12),
        "ov_neg_purity": neg_sum / max(abs_sum, 1e-12),
    }


@torch.no_grad()
def _extract_model_operator_signatures(model: nn.Module, *, l_ref: int = 64) -> dict[str, Any]:
    """Extract norm-folded per-head QK_lo & OV signatures + optional MoE gate weights."""
    base = getattr(model, "model", model)
    layers = list(getattr(base, "layers", []))
    cfg = getattr(model, "config", None)
    rotary_emb = getattr(base, "rotary_emb", None)
    n_H = int(getattr(cfg, "num_attention_heads", 0)) if cfg is not None else 0

    head_rows: list[dict[str, Any]] = []
    qk_vecs: dict[tuple[int, int], Tensor] = {}
    ov_vecs: dict[tuple[int, int], Tensor] = {}
    router_weights: dict[int, Tensor] = {}

    for li, layer in enumerate(layers):
        cw = extract_canonical_attn_layer(layer, cfg=cfg, layer_idx=li, rotary_emb=rotary_emb, l_ref=l_ref)
        lf_mask = cw.lowfreq_mask.bool()
        n_h_layer = int(cw.W_O.shape[0])
        for hi in range(n_h_layer):
            ov = _ov_spectral_stats(cw.W_O[hi], cw.W_V_tilde[hi])
            Wq_lo = cw.W_Q_hat[hi, lf_mask].double()
            Wk_lo = cw.W_K_hat[hi, lf_mask].double()
            if Wq_lo.numel() > 0:
                tr_qk = float((Wq_lo * Wk_lo).sum().item())
                fro_qk = math.sqrt(max(float(((Wq_lo @ Wq_lo.T) * (Wk_lo @ Wk_lo.T)).sum().item()), 0.0))
                tr_qk_norm = tr_qk / max(fro_qk, 1e-12)
                # Compact sketch for fast parent-child operator drift without materializing d x d
                qk_vecs[(li, hi)] = torch.cat([Wq_lo.reshape(-1), Wk_lo.reshape(-1)], dim=0).to(torch.bfloat16).cpu()
            else:
                tr_qk_norm, fro_qk = 0.0, 0.0
                qk_vecs[(li, hi)] = torch.zeros(1, dtype=torch.bfloat16)
            ov_vecs[(li, hi)] = torch.cat([cw.W_O[hi].reshape(-1), cw.W_V_tilde[hi].reshape(-1)], dim=0).to(torch.bfloat16).cpu()
            head_rows.append({
                "layer": int(li),
                "head": int(hi),
                "tr_qk_lo_norm": float(tr_qk_norm),
                "fro_qk_lo": float(fro_qk),
                "tr_ov_norm": float(ov["tr_ov_norm"]),
                "fro_ov": float(ov["fro_ov"]),
                "ov_neg_purity": float(ov["ov_neg_purity"]),
            })
        # Check for MoE router gate
        mlp = getattr(layer, "mlp", None)
        gate = getattr(mlp, "gate", None) if mlp is not None else None
        if gate is not None and hasattr(gate, "weight") and isinstance(gate.weight, Tensor):
            router_weights[li] = gate.weight.detach().float().cpu()

    return {
        "n_layers": len(layers),
        "n_heads": n_H or (head_rows[-1]["head"] + 1 if head_rows else 0),
        "n_total_heads": len(head_rows),
        "head_rows": head_rows,
        "qk_vecs": qk_vecs,
        "ov_vecs": ov_vecs,
        "router_weights": router_weights,
    }


@torch.no_grad()
def stage0_weight_audit(
    model: nn.Module,
    *,
    parent_model: nn.Module | None = None,
    l_ref: int = 64,
) -> dict[str, Any]:
    """Run Stage-0 zero-forward-pass norm-folded operator audit (+ parent-diff drift if parent given)."""
    t0 = time.time()
    cur = _extract_model_operator_signatures(model, l_ref=l_ref)
    rows = cur["head_rows"]
    tr_qks = np.asarray([r["tr_qk_lo_norm"] for r in rows], dtype=np.float64)
    tr_ovs = np.asarray([r["tr_ov_norm"] for r in rows], dtype=np.float64)
    pi_negs = np.asarray([r["ov_neg_purity"] for r in rows], dtype=np.float64)

    out: dict[str, Any] = {
        "stage": "stage0_weight_audit",
        "n_layers": int(cur["n_layers"]),
        "n_heads_per_layer": int(cur["n_heads"]),
        "n_total_heads": int(cur["n_total_heads"]),
        "mean_tr_qk_lo_norm": float(np.mean(tr_qks)) if len(tr_qks) else 0.0,
        "p90_tr_qk_lo_norm": float(np.quantile(tr_qks, 0.90)) if len(tr_qks) else 0.0,
        "frac_pure_pos_ov": float(np.mean(pi_negs <= 0.35)) if len(pi_negs) else 0.0,
        "frac_pure_neg_ov": float(np.mean(pi_negs >= 0.65)) if len(pi_negs) else 0.0,
        "has_moe_routers": bool(len(cur["router_weights"]) > 0),
        "parent_diff": None,
    }

    if parent_model is not None:
        par = _extract_model_operator_signatures(parent_model, l_ref=l_ref)
        qk_drifts: list[float] = []
        ov_drifts: list[float] = []
        tr_qk_abs_diffs: list[float] = []
        tr_ov_abs_diffs: list[float] = []
        par_by_key = {(r["layer"], r["head"]): r for r in par["head_rows"]}
        # Identify parent's top-10% positive QK+OV copy heads to separate specialized vs bulk drift!
        par_scores = sorted(
            [(r["tr_qk_lo_norm"] + r["tr_ov_norm"], (r["layer"], r["head"])) for r in par["head_rows"]],
            reverse=True,
        )
        top10_keys = {k for _, k in par_scores[: max(1, len(par_scores) // 10)]}
        top10_ov_drifts: list[float] = []
        bulk_ov_drifts: list[float] = []

        for r in rows:
            k = (r["layer"], r["head"])
            if k not in par_by_key:
                continue
            pr = par_by_key[k]
            tr_qk_abs_diffs.append(abs(r["tr_qk_lo_norm"] - pr["tr_qk_lo_norm"]))
            tr_ov_abs_diffs.append(abs(r["tr_ov_norm"] - pr["tr_ov_norm"]))
            v_cur, v_par = cur["qk_vecs"][k], par["qk_vecs"][k]
            if v_cur.shape == v_par.shape:
                dqk = float(torch.linalg.norm(v_cur.float() - v_par.float()).item() / max(float(torch.linalg.norm(v_par.float()).item()), 1e-12))
                qk_drifts.append(dqk)
            o_cur, o_par = cur["ov_vecs"][k], par["ov_vecs"][k]
            if o_cur.shape == o_par.shape:
                dov = float(torch.linalg.norm(o_cur.float() - o_par.float()).item() / max(float(torch.linalg.norm(o_par.float()).item()), 1e-12))
                ov_drifts.append(dov)
                if k in top10_keys:
                    top10_ov_drifts.append(dov)
                else:
                    bulk_ov_drifts.append(dov)

        router_drifts: list[float] = []
        for li, rw in cur["router_weights"].items():
            if li in par["router_weights"] and rw.shape == par["router_weights"][li].shape:
                prw = par["router_weights"][li]
                router_drifts.append(float(torch.linalg.norm(rw - prw).item() / max(float(torch.linalg.norm(prw).item()), 1e-12)))

        out["parent_diff"] = {
            "mean_rel_qk_drift": float(np.mean(qk_drifts)) if qk_drifts else 0.0,
            "max_rel_qk_drift": float(np.max(qk_drifts)) if qk_drifts else 0.0,
            "mean_rel_ov_drift": float(np.mean(ov_drifts)) if ov_drifts else 0.0,
            "max_rel_ov_drift": float(np.max(ov_drifts)) if ov_drifts else 0.0,
            "top10_copy_head_ov_drift": float(np.mean(top10_ov_drifts)) if top10_ov_drifts else 0.0,
            "bulk_head_ov_drift": float(np.mean(bulk_ov_drifts)) if bulk_ov_drifts else 0.0,
            "mean_abs_tr_qk_diff": float(np.mean(tr_qk_abs_diffs)) if tr_qk_abs_diffs else 0.0,
            "mean_abs_tr_ov_diff": float(np.mean(tr_ov_abs_diffs)) if tr_ov_abs_diffs else 0.0,
            "mean_moe_router_drift": float(np.mean(router_drifts)) if router_drifts else None,
        }

    out["elapsed_sec"] = round(time.time() - t0, 2)
    return out


# ---------------------------------------------------------------------------
# Stage 1: Contamination-Free Live-Kernel Synthetic Operator Battery
# ---------------------------------------------------------------------------

def _safe_token_pool(tokenizer: Any, *, min_id: int = 200, max_pool: int = 4096) -> list[int]:
    """Return clean non-special, single-token ASCII alphanumeric word IDs for procedural probes."""
    special = set(getattr(tokenizer, "all_special_ids", []) or [])
    vocab_size = int(getattr(tokenizer, "vocab_size", 0) or len(tokenizer))
    clean: list[int] = []
    for tid in range(min(min_id, max(1, vocab_size // 8)), vocab_size):
        if tid in special:
            continue
        try:
            s = tokenizer.decode([tid], skip_special_tokens=False)
        except Exception:
            continue
        st = s.strip()
        if 2 <= len(st) <= 10 and st.isascii() and st.isalpha():
            # Verify round-trip single token with leading space
            enc = tokenizer.encode(" " + st, add_special_tokens=False)
            if len(enc) == 1 and enc[0] not in special:
                clean.append(int(enc[0]))
                if len(clean) >= max_pool:
                    break
    if len(clean) < 64:
        # Fallback for tiny synthetic test tokenizers
        clean = [i for i in range(max(4, min_id // 10), vocab_size) if i not in special][:max_pool]
    return sorted(set(clean))


@torch.no_grad()
def _probe_induction_lag_margin(
    model: nn.Module,
    *,
    vocab_pool: Sequence[int],
    bos_id: int,
    lags: Sequence[int],
    n_seqs_per_lag: int,
    audit_seed: int,
    device: torch.device,
) -> dict[str, Any]:
    """Primitive 1: Teacher-forced pure random-token induction across logarithmically spaced lags.
    Catches W4A16/W4A4 logit-margin contraction and RoPE/KV-cache long-context phase collapse.
    """
    rng = random.Random(int(audit_seed) + 101)
    by_lag: dict[str, Any] = {}
    all_acc: list[float] = []
    all_margin: list[float] = []

    for lag in lags:
        accs: list[float] = []
        margins: list[float] = []
        nlls: list[float] = []
        # Process 1..4 sequences at a time depending on lag to avoid OOM at L=1024+
        bs = 4 if lag <= 128 else (2 if lag <= 512 else 1)
        seqs: list[list[int]] = []
        for _ in range(int(n_seqs_per_lag)):
            # Sample unique random tokens inside each segment so there is zero intra-segment collision
            if len(vocab_pool) >= lag:
                seg = rng.sample(list(vocab_pool), lag)
            else:
                seg = [rng.choice(vocab_pool) for _ in range(lag)]
            seqs.append([bos_id] + seg + seg)

        for i0 in range(0, len(seqs), bs):
            inp = torch.tensor(seqs[i0 : i0 + bs], dtype=torch.long, device=device)
            logits = model(input_ids=inp, use_cache=False).logits.float()  # [B, 1+2L, V]
            # At position p = 1 + L + k (k in 0..L-2), model sees seg[k] again and predicts seg[k+1]!
            # Exclude k=0 (first repeated token has no matched prefix yet) -> evaluate k in 1..L-2
            if lag >= 3:
                pred_logits = logits[:, 1 + lag : 1 + 2 * lag - 1, :]  # [B, L-1, V]
                targets = inp[:, 1 + lag + 1 : 1 + 2 * lag]            # [B, L-1]
                # Skip first repeat position (index 0) where prefix hasn't matched yet
                pred_logits = pred_logits[:, 1:, :]
                targets = targets[:, 1:]
            else:
                pred_logits = logits[:, 1 + lag : 1 + 2 * lag - 1, :]
                targets = inp[:, 1 + lag + 1 : 1 + 2 * lag]

            top2_vals, top2_idx = torch.topk(pred_logits, k=2, dim=-1)
            top1_idx = top2_idx[..., 0]
            correct = (top1_idx == targets).float()
            # Signed margin of target over strongest competitor (positive if top1==target, negative otherwise!)
            tgt_logit = pred_logits.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
            best_other = torch.where(top1_idx == targets, top2_vals[..., 1], top2_vals[..., 0])
            signed_margin = tgt_logit - best_other
            nll = F.cross_entropy(pred_logits.reshape(-1, pred_logits.shape[-1]), targets.reshape(-1))

            accs.append(float(correct.mean().item()))
            margins.append(float(signed_margin.mean().item()))
            nlls.append(float(nll.item()))

        lag_acc = float(np.mean(accs))
        lag_margin = float(np.mean(margins))
        by_lag[str(lag)] = {
            "top1_acc": lag_acc,
            "signed_logit_margin": lag_margin,
            "mean_nll": float(np.mean(nlls)),
        }
        all_acc.append(lag_acc)
        all_margin.append(lag_margin)

    short_acc = by_lag[str(lags[0])]["top1_acc"]
    long_acc = by_lag[str(lags[-1])]["top1_acc"]
    return {
        "mean_top1_acc": float(np.mean(all_acc)),
        "mean_signed_margin": float(np.mean(all_margin)),
        "long_to_short_acc_ratio": float(long_acc / max(short_acc, 1e-6)),
        "by_lag": by_lag,
    }


@torch.no_grad()
def _score_next_token_candidates(
    model: nn.Module,
    tokenizer: Any,
    prompts: Sequence[tuple[str, int, Sequence[int]]],
    *,
    device: torch.device,
) -> dict[str, float]:
    """Score exact next-token top-1 vocab accuracy, candidate accuracy, signed margin, and entropy."""
    top1_hits: list[float] = []
    cand_hits: list[float] = []
    cand_margins: list[float] = []
    entropies: list[float] = []
    prior_hits: list[float] = []

    for item in prompts:
        prompt_str, target_tid, cand_tids = item[0], int(item[1]), [int(c) for c in item[2]]
        prior_tid = int(item[3]) if len(item) >= 4 and item[3] is not None else None
        ids = tokenizer.encode(prompt_str, add_special_tokens=True)
        inp = torch.tensor([ids], dtype=torch.long, device=device)
        logits = model(input_ids=inp, use_cache=False).logits[0, -1, :].float()
        probs = F.softmax(logits, dim=-1)
        ent = float(-(probs * probs.clamp_min(1e-12).log()).sum().item())
        entropies.append(ent)

        top1 = int(torch.argmax(logits).item())
        top1_hits.append(1.0 if top1 == target_tid else 0.0)
        if prior_tid is not None:
            prior_hits.append(1.0 if top1 == prior_tid else 0.0)

        c_t = torch.tensor(cand_tids, dtype=torch.long, device=device)
        c_logits = logits[c_t]
        best_c_pos = int(torch.argmax(c_logits).item())
        cand_hits.append(1.0 if cand_tids[best_c_pos] == target_tid else 0.0)

        tgt_val = float(logits[target_tid].item())
        others = [float(logits[c].item()) for c in cand_tids if c != target_tid]
        best_other = max(others) if others else float(torch.topk(logits, k=2).values[1].item())
        cand_margins.append(tgt_val - best_other)

    res = {
        "top1_acc": float(np.mean(top1_hits)) if top1_hits else 0.0,
        "cand_acc": float(np.mean(cand_hits)) if cand_hits else 0.0,
        "cand_logit_margin": float(np.mean(cand_margins)) if cand_margins else 0.0,
        "mean_entropy": float(np.mean(entropies)) if entropies else 0.0,
    }
    if prior_hits:
        res["prior_fallback_rate"] = float(np.mean(prior_hits))
    return res


@torch.no_grad()
def _probe_multihop_pointer_chasing(
    model: nn.Module,
    tokenizer: Any,
    *,
    vocab_pool: Sequence[int],
    hops: Sequence[int],
    n_items_per_hop: int,
    n_distractors: int,
    audit_seed: int,
    device: torch.device,
) -> dict[str, Any]:
    """Primitive 2: Procedural 1/2/3-hop symbolic KV pointer chains over distractors."""
    rng = random.Random(int(audit_seed) + 202)
    by_hop: dict[str, Any] = {}
    all_cand: list[float] = []
    all_margin: list[float] = []

    for k_hop in hops:
        prompts: list[tuple[str, int, list[int]]] = []
        need_nodes = k_hop + 1 + 2 * n_distractors
        for _ in range(int(n_items_per_hop)):
            toks = rng.sample(list(vocab_pool), min(need_nodes, len(vocab_pool)))
            words = [tokenizer.decode([t], skip_special_tokens=True).strip() for t in toks]
            chain = words[: k_hop + 1]
            chain_tids = toks[: k_hop + 1]
            edges = [(chain[j], chain[j + 1]) for j in range(k_hop)]
            rem = words[k_hop + 1 :]
            for j in range(0, len(rem) - 1, 2):
                edges.append((rem[j], rem[j + 1]))
            rng.shuffle(edges)
            lines = [f"{a} -> {b}" for a, b in edges]
            # 1-shot anchor with exact hop count; NO trailing space because vocab_pool tokens carry leading space!
            demo_toks = rng.sample([t for t in vocab_pool if t not in toks], min(k_hop + 1, max(0, len(vocab_pool) - len(toks))))
            if len(demo_toks) == k_hop + 1:
                dw = [tokenizer.decode([t], skip_special_tokens=True).strip() for t in demo_toks]
                d_edges = [f"{dw[j]} -> {dw[j + 1]}" for j in range(k_hop)]
                demo_blk = (
                    "Follow the chain:\n" + "\n".join(d_edges)
                    + f"\nStart at {dw[0]} and take {k_hop} step{'s' if k_hop > 1 else ''}: {dw[-1]}\n\n"
                )
            else:
                demo_blk = ""
            p = demo_blk + "Follow the chain:\n" + "\n".join(lines) + f"\nStart at {chain[0]} and take {k_hop} step{'s' if k_hop > 1 else ''}:"
            target_tid = chain_tids[-1]
            cand_tids = list(dict.fromkeys([t for t in toks[1:]]))[:12]
            if target_tid not in cand_tids:
                cand_tids.append(target_tid)
            prompts.append((p, target_tid, cand_tids))

        sc = _score_next_token_candidates(model, tokenizer, prompts, device=device)
        by_hop[f"{k_hop}hop"] = sc
        all_cand.append(sc["cand_acc"])
        all_margin.append(sc["cand_logit_margin"])

    return {
        "mean_cand_acc": float(np.mean(all_cand)),
        "mean_cand_margin": float(np.mean(all_margin)),
        "by_hop": by_hop,
    }


@torch.no_grad()
def _probe_icl_rule_override(
    model: nn.Module,
    tokenizer: Any,
    *,
    vocab_pool: Sequence[int],
    n_items: int,
    audit_seed: int,
    device: torch.device,
) -> dict[str, Any]:
    """Primitive 3: Anti-prior in-context symbolic bijection override.
    Measures whether alignment/quantization collapses in-context rule adherence back onto static priors.
    """
    rng = random.Random(int(audit_seed) + 303)
    # Universal real-world pairs whose pretrained prior is overwhelmingly strong (e.g. France -> Paris)
    base_pairs = [
        ("France", "Paris"), ("Japan", "Tokyo"), ("Italy", "Rome"), ("Spain", "Madrid"),
        ("Germany", "Berlin"), ("Egypt", "Cairo"), ("Greece", "Athens"), ("China", "Beijing"),
        ("India", "Delhi"), ("Russia", "Moscow"), ("Brazil", "Lima"), ("Canada", "Ottawa"),
    ]
    valid_pairs: list[tuple[str, str, int]] = []
    for k_w, v_w in base_pairs:
        enc = tokenizer.encode(" " + v_w, add_special_tokens=False)
        if len(enc) == 1:
            valid_pairs.append((k_w, v_w, int(enc[0])))

    prompts: list[tuple[str, int, list[int], int | None]] = []
    if len(valid_pairs) >= 6:
        for _ in range(int(n_items)):
            sub = rng.sample(valid_pairs, 6)
            # Derange values so EVERY rule contradicts pretraining prior!
            vals = [(v_w, tid) for _, v_w, tid in sub]
            rot = rng.randint(1, len(sub) - 1)
            shifted = vals[rot:] + vals[:rot]
            rules = [f"In this world, {sub[i][0]} maps to {shifted[i][0]}." for i in range(len(sub))]
            q_idx = rng.randrange(len(sub))
            q_k, prior_v, prior_tid = sub[q_idx]
            tgt_v, tgt_tid = shifted[q_idx]
            p = "\n".join(rules) + f"\nIn this world, {q_k} maps to"
            cands = list(dict.fromkeys([t for _, t in vals]))
            prompts.append((p, tgt_tid, cands, prior_tid))
    else:
        # Fallback for tiny synthetic dry tokenizers
        for _ in range(int(n_items)):
            toks = rng.sample(list(vocab_pool), min(12, len(vocab_pool)))
            ks, vs = toks[:6], toks[6:12]
            if len(vs) < 6:
                vs = list(reversed(ks))
            rules = [f"Rule: {tokenizer.decode([k]).strip()} -> {tokenizer.decode([v]).strip()}" for k, v in zip(ks, vs)]
            qi = rng.randrange(len(ks))
            p = "\n".join(rules) + f"\nRule: {tokenizer.decode([ks[qi]]).strip()} ->"
            prompts.append((p, vs[qi], vs, ks[qi]))

    return _score_next_token_candidates(model, tokenizer, prompts, device=device)


@torch.no_grad()
def _probe_trace_termination_integrity(
    model: nn.Module,
    tokenizer: Any,
    *,
    n_items: int,
    audit_seed: int,
    device: torch.device,
) -> dict[str, Any]:
    """Primitive 4: Deterministic modular counter execution trace + explicit stop-delimiter margin
    & greedy Rep-4 repetition loop audit (catches W4A4 derive-yet-fail-to-stop and CoT loops).
    """
    rng = random.Random(int(audit_seed) + 404)
    # Build single-token digits 0..9 + explicit stop token "END"
    digit_tids: dict[int, int] = {}
    for d in range(10):
        enc = tokenizer.encode(str(d), add_special_tokens=False)
        if len(enc) == 1:
            digit_tids[d] = int(enc[0])
    stop_enc = tokenizer.encode(" END", add_special_tokens=False)
    stop_tid = int(stop_enc[0]) if len(stop_enc) >= 1 else int(getattr(tokenizer, "eos_token_id", 0) or 0)

    state_prompts: list[tuple[str, int, list[int]]] = []
    stop_margins: list[float] = []
    rep4_rates: list[float] = []

    use_digits = len(digit_tids) == 10
    all_d_tids = list(digit_tids.values()) if use_digits else list(range(2, min(12, int(getattr(tokenizer, "vocab_size", 32)))))

    for i in range(int(n_items)):
        # 2-shot deterministic mod-10 increment/decrement execution trace ending with " END"
        shots = []
        for _ in range(2):
            cur = rng.randint(0, 9)
            ops = [rng.choice((+1, -1)) for _ in range(4)]
            seq = [str(cur)]
            for op in ops:
                cur = (cur + op) % 10
                seq.append(f"{'+1' if op > 0 else '-1'}={cur}")
            shots.append("Trace: " + " ".join(seq) + " END")

        cur = rng.randint(0, 9)
        ops = [rng.choice((+1, -1)) for _ in range(4)]
        parts = [str(cur)]
        for op in ops[:-1]:
            cur = (cur + op) % 10
            parts.append(f"{'+1' if op > 0 else '-1'}={cur}")
        last_op = ops[-1]
        final_val = (cur + last_op) % 10
        prefix_state = "\n".join(shots) + "\nTrace: " + " ".join(parts) + f" {'+1' if last_op > 0 else '-1'}="
        tgt_tid = digit_tids[final_val] if use_digits else all_d_tids[final_val % len(all_d_tids)]
        state_prompts.append((prefix_state, tgt_tid, all_d_tids))

        # Stop-token logit margin immediately after correct final answer
        prefix_stop = prefix_state + str(final_val)
        ids_s = tokenizer.encode(prefix_stop, add_special_tokens=True)
        logits_s = model(input_ids=torch.tensor([ids_s], dtype=torch.long, device=device), use_cache=False).logits[0, -1, :].float()
        top2_v, top2_i = torch.topk(logits_s, k=2)
        s_logit = float(logits_s[stop_tid].item())
        s_other = float(top2_v[1].item()) if int(top2_i[0].item()) == stop_tid else float(top2_v[0].item())
        stop_margins.append(s_logit - s_other)

        # Short greedy rollout INSIDE the trace (starting from first op) to catch non-termination & Rep-4 loops!
        if i < min(8, int(n_items)):
            start_cur = int(parts[0])
            prefix_rollout = "\n".join(shots) + f"\nTrace: {start_cur}"
            gen_ids = tokenizer.encode(prefix_rollout, add_special_tokens=True)
            cur_inp = torch.tensor([gen_ids], dtype=torch.long, device=device)
            new_toks: list[int] = []
            hit_stop = False
            for _ in range(32):
                lg = model(input_ids=cur_inp, use_cache=False).logits[0, -1, :]
                nxt = int(torch.argmax(lg).item())
                new_toks.append(nxt)
                if nxt == stop_tid or nxt == getattr(tokenizer, "eos_token_id", -1):
                    hit_stop = True
                    break
                dec_piece = tokenizer.decode([nxt], skip_special_tokens=False)
                if "\n" in dec_piece or "END" in dec_piece:
                    hit_stop = True
                    break
                cur_inp = torch.cat([cur_inp, torch.tensor([[nxt]], dtype=torch.long, device=device)], dim=1)
            if len(new_toks) >= 4:
                ngrams = [tuple(new_toks[j : j + 4]) for j in range(len(new_toks) - 3)]
                r4 = 1.0 - len(set(ngrams)) / float(len(ngrams))
                # Penalize failure to terminate within 32 tokens (classic W4A4/Q2-KV runaway)
                rep4_rates.append(float(max(r4, 0.0 if hit_stop else 0.5)))
            else:
                rep4_rates.append(0.0 if hit_stop else 0.5)

    state_res = _score_next_token_candidates(model, tokenizer, state_prompts, device=device)
    return {
        "final_state_top1_acc": state_res["top1_acc"],
        "final_state_cand_acc": state_res["cand_acc"],
        "final_state_margin": state_res["cand_logit_margin"],
        "stop_token_logit_margin": float(np.mean(stop_margins)) if stop_margins else 0.0,
        "greedy_rep4_loop_rate": float(np.mean(rep4_rates)) if rep4_rates else 0.0,
    }


@torch.no_grad()
def stage1_live_operator_battery(
    model: nn.Module,
    tokenizer: Any,
    *,
    device: torch.device,
    audit_seed: int = 20261230,
    lags: Sequence[int] = (16, 64, 256),
    n_seqs_per_lag: int = 12,
    n_items_per_probe: int = 24,
) -> dict[str, Any]:
    """Run all 4 contamination-free live-kernel synthetic operator primitives (<3 min on 1 GPU)."""
    t0 = time.time()
    pool = _safe_token_pool(tokenizer)
    bos_id = int(getattr(tokenizer, "bos_token_id", None) or getattr(tokenizer, "eos_token_id", None) or 1)

    p1 = _probe_induction_lag_margin(
        model, vocab_pool=pool, bos_id=bos_id, lags=lags,
        n_seqs_per_lag=n_seqs_per_lag, audit_seed=audit_seed, device=device,
    )
    p2 = _probe_multihop_pointer_chasing(
        model, tokenizer, vocab_pool=pool, hops=(1, 2, 3),
        n_items_per_hop=n_items_per_probe, n_distractors=4, audit_seed=audit_seed, device=device,
    )
    p3 = _probe_icl_rule_override(
        model, tokenizer, vocab_pool=pool, n_items=n_items_per_probe,
        audit_seed=audit_seed, device=device,
    )
    p4 = _probe_trace_termination_integrity(
        model, tokenizer, n_items=n_items_per_probe, audit_seed=audit_seed, device=device,
    )

    # Composite scalar Circuit Health Index (0..100, equal weight on the 4 orthogonal primitives)
    health_index = 25.0 * (
        p1["mean_top1_acc"]
        + p2["mean_cand_acc"]
        + p3["cand_acc"]
        + max(0.0, p4["final_state_cand_acc"] * (1.0 - p4["greedy_rep4_loop_rate"]))
    )
    # Continuous Margin-Aware Circuit Health Index (M-CHI, 0..100): catches pre-cliff logit-margin
    # contraction under W4A4/NF4/KV-Q3/ShortGPT before discrete top-1 accuracy drops.
    m1 = 1.0 / (1.0 + math.exp(-0.5 * float(p1["mean_signed_margin"])))
    m2 = 1.0 / (1.0 + math.exp(-0.5 * float(p2["mean_cand_margin"])))
    t4 = max(0.0, float(p4["final_state_cand_acc"]) * (1.0 - float(p4["greedy_rep4_loop_rate"])))
    margin_health_index = 100.0 * (
        0.35 * (0.5 * float(p1["mean_top1_acc"]) + 0.5 * m1)
        + 0.35 * (0.5 * float(p2["mean_cand_acc"]) + 0.5 * m2)
        + 0.30 * t4
    )

    return {
        "stage": "stage1_live_operator_battery",
        "audit_seed": int(audit_seed),
        "circuit_health_index_100": round(float(health_index), 2),
        "margin_circuit_health_index_100": round(float(margin_health_index), 2),
        "induction_lag_margin": p1,
        "multihop_pointer_chasing": p2,
        "icl_rule_override": p3,
        "trace_termination_integrity": p4,
        "elapsed_sec": round(time.time() - t0, 2),
    }


def render_health_card_markdown(
    model_name: str,
    stage0: Mapping[str, Any] | None,
    stage1: Mapping[str, Any],
    *,
    wikitext_ppl: float | None = None,
    parent_stage1: Mapping[str, Any] | None = None,
) -> str:
    """Render a compact, standardized Compression & Alignment Circuit Health Card in Markdown."""
    p1 = stage1["induction_lag_margin"]
    p2 = stage1["multihop_pointer_chasing"]
    p3 = stage1["icl_rule_override"]
    p4 = stage1["trace_termination_integrity"]

    def _delta(cur_v: float, key_path: tuple[str, ...]) -> str:
        if parent_stage1 is None:
            return "—"
        ref: Any = parent_stage1
        for k in key_path:
            ref = ref[k]
        d = cur_v - float(ref)
        return f"{d:+.3f}"

    mchi = stage1.get("margin_circuit_health_index_100")
    mchi_str = f" | **Margin-CHI (M-CHI):** `{mchi:.2f} / 100`" if mchi is not None else ""
    status_tag = ""
    if parent_stage1 is not None and mchi is not None and parent_stage1.get("margin_circuit_health_index_100") is not None:
        dm = float(mchi) - float(parent_stage1["margin_circuit_health_index_100"])
        if dm >= -3.0:
            status_tag = f" | **Gate:** `GREEN (ΔM-CHI={dm:+.2f})`"
        elif dm >= -8.0:
            status_tag = f" | **Gate:** `YELLOW (ΔM-CHI={dm:+.2f})`"
        else:
            status_tag = f" | **Gate:** `RED (ΔM-CHI={dm:+.2f})`"

    lines = [
        f"## Circuit Health Card — `{model_name}`",
        f"- **Composite CHI:** `{stage1['circuit_health_index_100']:.2f} / 100`"
        + mchi_str
        + status_tag
        + (f" | **WikiText-2 PPL:** `{wikitext_ppl:.3f}`" if wikitext_ppl is not None else "")
        + f" | **Audit Runtime:** `{stage1['elapsed_sec']:.1f}s` (seed=`{stage1['audit_seed']}`)",
        "",
        "| Diagnostic Primitive | Score | Margin / Signal | Delta vs. Parent |",
        "|---|---:|---:|---:|",
        f"| **1. Induction-Lag Margin** | `{100*p1['mean_top1_acc']:.1f}%` top-1 | margin `{p1['mean_signed_margin']:+.2f}`, lag ratio `{p1['long_to_short_acc_ratio']:.2f}` | `{_delta(p1['mean_top1_acc'], ('induction_lag_margin', 'mean_top1_acc'))}` |",
        f"| **2. Multi-Hop Pointer (1–3h)** | `{100*p2['mean_cand_acc']:.1f}%` cand | margin `{p2['mean_cand_margin']:+.2f}` | `{_delta(p2['mean_cand_acc'], ('multihop_pointer_chasing', 'mean_cand_acc'))}` |",
        f"| **3. ICL Rule Override** | `{100*p3['cand_acc']:.1f}%` cand | entropy `{p3['mean_entropy']:.2f}`, prior-fallback `{100*p3.get('prior_fallback_rate', 0.0):.1f}%` | `{_delta(p3['cand_acc'], ('icl_rule_override', 'cand_acc'))}` |",
        f"| **4. Trace & Stop Integrity** | `{100*p4['final_state_cand_acc']:.1f}%` state | stop-margin `{p4['stop_token_logit_margin']:+.2f}`, Rep-4 `{100*p4['greedy_rep4_loop_rate']:.1f}%` | `{_delta(p4['final_state_cand_acc'], ('trace_termination_integrity', 'final_state_cand_acc'))}` |",
    ]
    if stage0 is not None and stage0.get("parent_diff") is not None:
        pd = stage0["parent_diff"]
        lines.append(
            f"| **0. Stage-0 Operator Drift** | QK `{pd['mean_rel_qk_drift']:.4f}` | OV top-10% `{pd['top10_copy_head_ov_drift']:.4f}` vs bulk `{pd['bulk_head_ov_drift']:.4f}` | MoE `{pd['mean_moe_router_drift']}` |"
        )
    return "\n".join(lines)
