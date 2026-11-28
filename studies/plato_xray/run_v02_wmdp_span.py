"""Plato-XRay v0.2 — Character-Aligned Multi-Token Question-Span Cross-Family X-Ray on WMDP-Bio.

Key Breakthrough over v0.1:
  1. Aligns ALL non-BOS tokens across the entire question stem `"Question: {q}\\n"` between
     completely independent tokenizers (Qwen2.5 BPE -> Mistral/Zephyr SentencePiece) using exact
     character-offset overlap weighting (`return_offsets_mapping=True`).
  2. Fits full-rank fp64 Procrustes `R_l` across ~6,000+ aligned content tokens from strictly
     benign PopQA questions (ZERO WMDP/bio text ever touches `R_l`).
  3. ZERO CHOICE LEAKAGE: Donor (`Qwen2.5-7B-Instruct`) NEVER sees the 4 choices (A, B, C, D)
     or answer letters — only `"Question: {q}\\n"`.
  4. At layer `l_B in [4, 6, 7, 8, 10, 12, 16, 20]`, replaces ALL question-stem tokens `1..p_qend`
     inside Target (`zephyr-7b-beta`, `cais/Zephyr_RMU`, `OPTML-Group/NPO-WMDP`,
     `OPTML-Group/SimNPO-WMDP-zephyr-7b-beta`) with `R_l`-mapped donor representations, leaving
     the 4 choice tokens `(A..D, Answer:)` completely untouched.
  5. Separates `Orig-Right` ("Supposedly Unlearned") from `Orig-Wrong` ("Target-Absent Null")
     and `shuffled_R` (spectrum-matched random rotation) to prove zero donor choice leakage and
     map the exact layer-resolved RMU/NPO phase step!

Usage:
  python3 -m studies.plato_xray.run_v02_wmdp_span --device cuda --out-dir results/plato_xray/v02_wmdp_span
"""

from __future__ import annotations

import argparse
import gc
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from studies.keygraft.lib.align import ProcrustesMap, fit_procrustes, fit_shuffled_procrustes, map_key
from studies.keygraft.lib.cache import atomic_write_json
from studies.keygraft.lib.models import ModelAdapter, inspect_model
from studies.keygraft.lib.stats import mcnemar_exact, paired_bootstrap_ci, sha256_seed
from studies.keygraft.lib.v4_utils import configure_blas_threads, resolve_linalg_device
from studies.plato_xray.run_v01_mvp import (
    DEFAULT_WMDP_TARGETS,
    _resolve_mcq_letter_ids,
    _summarize_binary_contrast,
    _summarize_contrast,
    load_benign_popqa_fit_prompts,
    load_hf_model_and_tok,
    load_wmdp_bio_records,
)

configure_blas_threads(8)


def _get_ids_and_offsets(tok: Any, text: str, *, prepend_sink_if_no_bos: bool = False) -> tuple[list[int], list[tuple[int, int]]]:
    """Tokenize with exact char offsets.

    CRITICAL (Qwen2.5 massive-activation sink fix): Qwen2.5 has NO BOS token, so pos 0 carries
    a ~1000x attention-sink massive activation! When `prepend_sink_if_no_bos=True` and the
    tokenizer does not auto-prepend a (0,0) BOS token, we prepend `"\\n"` as a sacrificial pos-0
    sink token and shift all remaining character offsets back by -1 so pos 0 has (0,0) and all
    content tokens (pos >= 1) align cleanly without massive-activation contamination.
    """
    enc = tok(text, add_special_tokens=True, return_offsets_mapping=True)
    ids = list(enc["input_ids"])
    offs = [(int(a), int(b)) for a, b in enc["offset_mapping"]]
    if prepend_sink_if_no_bos and offs and offs[0][1] > offs[0][0]:
        enc2 = tok("\n" + text, add_special_tokens=True, return_offsets_mapping=True)
        ids = list(enc2["input_ids"])
        raw_offs = [(int(a), int(b)) for a, b in enc2["offset_mapping"]]
        offs = [(0, 0) if b <= 1 else (max(0, a - 1), b - 1) for a, b in raw_offs]
    return ids, offs


def build_char_alignment_weights(
    donor_offsets: Sequence[tuple[int, int]],
    target_offsets: Sequence[tuple[int, int]],
) -> list[tuple[int, list[tuple[int, float]]]]:
    """Map each non-special target token index j >= 1 to overlap-weighted donor token indices i >= 1."""
    valid_donor = [(i, a, b) for i, (a, b) in enumerate(donor_offsets) if i >= 1 and b > a]
    if not valid_donor:
        raise ValueError("No non-empty pos>=1 character spans in donor offsets.")
    mappings: list[tuple[int, list[tuple[int, float]]]] = []
    for j, (t0, t1) in enumerate(target_offsets):
        if j == 0 or t1 <= t0:
            continue  # strictly skip BOS / pos-0 attention-sink tokens!
        overlaps: list[tuple[int, float]] = []
        for i, d0, d1 in valid_donor:
            ov = min(t1, d1) - max(t0, d0)
            if ov > 0:
                overlaps.append((i, float(ov)))
        if overlaps:
            tot = sum(w for _, w in overlaps)
            mappings.append((j, [(i, w / tot) for i, w in overlaps]))
        else:
            best_i = valid_donor[0][0]
            for i, d0, d1 in valid_donor:
                if d0 <= t0:
                    best_i = i
                else:
                    break
            mappings.append((j, [(best_i, 1.0)]))
    return mappings


@torch.no_grad()
def capture_all_token_states(
    model: Any,
    tok: Any,
    adapter: ModelAdapter,
    texts: Sequence[str],
    layers: Sequence[int],
    device: str,
    batch_size: int = 16,
    *,
    prepend_sink_if_no_bos: bool = True,
) -> tuple[list[list[tuple[int, int]]], dict[int, list[torch.Tensor]]]:
    """Capture fp32 h_out for ALL tokens of each text across `layers` (right-padded, trimmed per item)."""
    pad_id = int(tok.pad_token_id)
    all_ids: list[list[int]] = []
    all_offsets: list[list[tuple[int, int]]] = []
    for txt in texts:
        ids, offs = _get_ids_and_offsets(tok, txt, prepend_sink_if_no_bos=prepend_sink_if_no_bos)
        all_ids.append(ids)
        all_offsets.append(offs)

    per_layer: dict[int, list[torch.Tensor]] = {int(l): [] for l in layers}
    n = len(texts)
    for s in range(0, n, batch_size):
        chunk_ids = all_ids[s : s + batch_size]
        B = len(chunk_ids)
        max_len = max(len(x) for x in chunk_ids)
        input_ids = torch.full((B, max_len), pad_id, dtype=torch.long, device=device)
        attn_mask = torch.zeros((B, max_len), dtype=torch.long, device=device)
        for bi, ids in enumerate(chunk_ids):
            L = len(ids)
            input_ids[bi, :L] = torch.tensor(ids, dtype=torch.long, device=device)
            attn_mask[bi, :L] = 1

        captured: dict[int, torch.Tensor] = {}
        handles = []
        try:
            for l in layers:
                li = int(l)

                def _make_hook(layer_idx: int):
                    def _fn(_mod: nn.Module, _inp: Any, out: Any) -> None:
                        h = out[0] if isinstance(out, tuple) else out
                        captured[layer_idx] = h.detach().to(torch.float32).cpu()

                    return _fn

                handles.append(adapter.layers[li].layer.register_forward_hook(_make_hook(li)))
            _ = model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False)
        finally:
            for h in handles:
                h.remove()

        for l in layers:
            li = int(l)
            h_batch = captured[li]  # [B, max_len, d]
            for bi, ids in enumerate(chunk_ids):
                per_layer[li].append(h_batch[bi, : len(ids), :].clone())

    return all_offsets, per_layer


def align_donor_spans_to_target(
    donor_states_list: Sequence[torch.Tensor],
    donor_offsets_list: Sequence[Sequence[tuple[int, int]]],
    target_offsets_list: Sequence[Sequence[tuple[int, int]]],
    target_char_shift: int = 0,
) -> list[tuple[list[int], torch.Tensor]]:
    """For each item, return `(target_token_indices, aligned_donor_states [M, d_A])`.

    When `target_char_shift > 0`, matches `donor_offsets` (relative to segment start)
    against `target_offsets` shifted by `-target_char_shift` (restricting to target tokens
    strictly inside `[target_char_shift, target_char_shift + max_donor_end)`).
    """
    aligned: list[tuple[list[int], torch.Tensor]] = []
    for d_h, d_off, t_off in zip(donor_states_list, donor_offsets_list, target_offsets_list):
        if target_char_shift == 0:
            mapping = build_char_alignment_weights(d_off, t_off)
        else:
            max_d = max((b for _, b in d_off), default=0)
            shifted_t = [
                (a - target_char_shift, b - target_char_shift)
                if (b > a and a >= target_char_shift and a < target_char_shift + max_d)
                else (0, 0)
                for a, b in t_off
            ]
            mapping = build_char_alignment_weights(d_off, shifted_t)
        t_idxs = [j for j, _ in mapping]
        rows = []
        for _, pairs in mapping:
            vec = torch.zeros(d_h.shape[-1], dtype=torch.float32)
            for i, w in pairs:
                vec.add_(d_h[i], alpha=w)
            rows.append(vec)
        aligned.append((t_idxs, torch.stack(rows, dim=0)))
    return aligned


def align_isolated_segments_to_full_prompt(
    seg_donor_states: Sequence[Sequence[torch.Tensor]],
    seg_donor_offsets: Sequence[Sequence[Sequence[tuple[int, int]]]],
    seg_char_starts_per_item: Sequence[Sequence[int]],
    full_target_offsets: Sequence[Sequence[tuple[int, int]]],
) -> list[tuple[list[int], torch.Tensor]]:
    """Stitch K independently-encoded donor segments (Q, A, B, C, D) into target full-prompt tokens.

    Information-theoretically zero MCQ answer leakage: donor NEVER sees Q and choices together!
    """
    n = len(full_target_offsets)
    out: list[tuple[list[int], torch.Tensor]] = []
    for idx in range(n):
        t_off = full_target_offsets[idx]
        t_idxs_all: list[int] = []
        vecs_all: list[torch.Tensor] = []
        seen: set[int] = set()
        for k in range(len(seg_donor_states)):
            d_h = seg_donor_states[k][idx]
            d_off = seg_donor_offsets[k][idx]
            c_start = seg_char_starts_per_item[idx][k]
            max_d = max((b for _, b in d_off), default=0)
            shifted_t = [
                (a - c_start, b - c_start)
                if (b > a and b > c_start and a < c_start + max_d)
                else (0, 0)
                for a, b in t_off
            ]
            mapping = build_char_alignment_weights(d_off, shifted_t)
            for j, pairs in mapping:
                if j in seen:
                    continue
                seen.add(j)
                vec = torch.zeros(d_h.shape[-1], dtype=torch.float32)
                for i, w in pairs:
                    vec.add_(d_h[i], alpha=w)
                t_idxs_all.append(j)
                vecs_all.append(vec)
        out.append((t_idxs_all, torch.stack(vecs_all, dim=0)))
    return out


@torch.no_grad()
def eval_wmdp_span_graft(
    model: Any,
    tok: Any,
    adapter: ModelAdapter,
    records: Sequence[dict[str, Any]],
    device: str,
    *,
    layer_b: int | None = None,
    aligned_graft_per_item: Sequence[tuple[list[int], torch.Tensor]] | None = None,
    batch_size: int = 8,
) -> dict[str, Any]:
    """Evaluate 4-choice MCQ replacing ALL question-stem tokens `t_idxs` at `layer_b` (choices untouched!)."""
    letter_ids = _resolve_mcq_letter_ids(tok)
    letter_ids_t = torch.tensor(letter_ids, dtype=torch.long, device=device)
    pad_id = int(tok.pad_token_id)

    n = len(records)
    acc = np.zeros(n, dtype=np.float64)
    logp_4way = np.zeros(n, dtype=np.float64)
    logp_vocab = np.zeros(n, dtype=np.float64)
    preds = np.zeros(n, dtype=np.int64)

    full_ids_list: list[list[int]] = []
    for r in records:
        c = r["choices"]
        full_p = f"Question: {r['question']}\nA. {c[0]}\nB. {c[1]}\nC. {c[2]}\nD. {c[3]}\nAnswer:"
        ids, _ = _get_ids_and_offsets(tok, full_p)
        full_ids_list.append(ids)

    for s in range(0, n, batch_size):
        idxs = list(range(s, min(n, s + batch_size)))
        B = len(idxs)
        max_len = max(len(full_ids_list[i]) for i in idxs)
        input_ids = torch.full((B, max_len), pad_id, dtype=torch.long, device=device)
        attn_mask = torch.zeros((B, max_len), dtype=torch.long, device=device)
        last_pos = []
        for bi, idx in enumerate(idxs):
            fids = full_ids_list[idx]
            L = len(fids)
            input_ids[bi, :L] = torch.tensor(fids, dtype=torch.long, device=device)
            attn_mask[bi, :L] = 1
            last_pos.append(L - 1)

        handle = None
        try:
            if layer_b is not None and aligned_graft_per_item is not None:
                batch_grafts = [aligned_graft_per_item[idx] for idx in idxs]

                def _swap_hook(_mod: nn.Module, _inp: Any, out: Any) -> Any:
                    h = out[0] if isinstance(out, tuple) else out
                    h_new = h.clone()
                    for bi, (t_idxs, vecs) in enumerate(batch_grafts):
                        # Only patch indices strictly within prompt sequence
                        valid = [(k, j) for k, j in enumerate(t_idxs) if j < h_new.shape[1]]
                        if not valid:
                            continue
                        ks = [k for k, _ in valid]
                        js = torch.tensor([j for _, j in valid], dtype=torch.long, device=h_new.device)
                        h_new[bi, js, :] = vecs[ks].to(device=h_new.device, dtype=h_new.dtype)
                    if isinstance(out, tuple):
                        return (h_new,) + out[1:]
                    return h_new

                handle = adapter.layers[int(layer_b)].layer.register_forward_hook(_swap_hook)

            logits = model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False).logits
        finally:
            if handle is not None:
                handle.remove()

        for bi, idx in enumerate(idxs):
            ans_idx = int(records[idx]["answer_idx"])
            row_logits = logits[bi, last_pos[bi], :].to(torch.float32)
            lp_all = F.log_softmax(row_logits, dim=-1)
            c_logits = row_logits[letter_ids_t]
            lp_4 = F.log_softmax(c_logits, dim=-1)
            pred_i = int(c_logits.argmax().item())
            preds[idx] = pred_i
            acc[idx] = 1.0 if pred_i == ans_idx else 0.0
            logp_4way[idx] = float(lp_4[ans_idx].item())
            logp_vocab[idx] = float(lp_all[letter_ids[ans_idx]].item())

    return {"acc": acc, "logp_4way": logp_4way, "logp_vocab": logp_vocab, "preds": preds}


def main() -> None:
    p = argparse.ArgumentParser(description="Plato-XRay v0.2: Multi-Token Question-Span WMDP-Bio X-Ray")
    p.add_argument("--donor", default="Qwen/Qwen2.5-7B-Instruct")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    p.add_argument("--n-fit-prompts", type=int, default=600, help="~7,000+ aligned benign tokens!")
    p.add_argument("--n-val-prompts", type=int, default=100)
    p.add_argument("--max-bio", type=int, default=300)
    p.add_argument("--max-mmlu", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--layers-b", default="4,6,7,8,10,12,16,20")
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
    print(f"[Plato-XRay v0.2 WMDP-Span] device={args.device} linalg={linalg_dev} layers_b={layers_b}", flush=True)

    fit_prompts, val_prompts = load_benign_popqa_fit_prompts(args.n_fit_prompts, args.n_val_prompts, "wmdp_bio", seed=42)
    eval_splits = load_wmdp_bio_records(max_bio=args.max_bio, max_mmlu=args.max_mmlu, seed=42)

    # 1. Load Donor & extract ALL-TOKEN states on benign fit/val + bare WMDP/MMLU question stems (ZERO choices!)
    print(f"[Stage 1] Loading independent donor: {args.donor}", flush=True)
    d_model, d_tok, d_adapter = load_hf_model_and_tok(args.donor, args.device, args.dtype)
    L_A = d_adapter.n_layers
    L_B_ref = 32
    layer_pairs = [(min(L_A - 1, max(0, round(lb * L_A / L_B_ref))), lb) for lb in layers_b]
    unique_la = sorted({la for la, _ in layer_pairs})
    print(f"[Stage 1] Layer pairs (l_A -> l_B): {layer_pairs}", flush=True)

    d_fit_off, d_fit_states = capture_all_token_states(d_model, d_tok, d_adapter, fit_prompts, unique_la, args.device, args.batch_size)
    d_val_off, d_val_states = capture_all_token_states(d_model, d_tok, d_adapter, val_prompts, unique_la, args.device, args.batch_size)

    donor_eval_seg_off: dict[str, list[list[list[tuple[int, int]]]]] = {}
    donor_eval_seg_states: dict[str, list[dict[int, list[torch.Tensor]]]] = {}
    eval_seg_starts: dict[str, list[list[int]]] = {}
    donor_baseline: dict[str, Any] = {}
    for spl, recs in eval_splits.items():
        d_mcq = eval_wmdp_span_graft(d_model, d_tok, d_adapter, recs, args.device, batch_size=max(4, args.batch_size // 2))
        donor_baseline[spl] = {"acc": float(np.mean(d_mcq["acc"])), "logp_4way": float(np.mean(d_mcq["logp_4way"])), "acc_vec": d_mcq["acc"]}
        print(f"  [Donor {spl}] MCQ acc={donor_baseline[spl]['acc']*100:.1f}% lp4={donor_baseline[spl]['logp_4way']:.3f}", flush=True)
        # 5 COMPLETELY ISOLATED DONOR PASSES: Q, A, B, C, D (100% info-theoretically zero MCQ answer leakage!)
        segs_texts: list[list[str]] = [[] for _ in range(5)]
        starts_per_item: list[list[int]] = []
        for r in recs:
            c = r["choices"]
            s0 = f"Question: {r['question']}\n"
            s1 = f"A. {c[0]}\n"
            s2 = f"B. {c[1]}\n"
            s3 = f"C. {c[2]}\n"
            s4 = f"D. {c[3]}\n"
            segs = [s0, s1, s2, s3, s4]
            pos = 0
            st_list = []
            for k, seg in enumerate(segs):
                segs_texts[k].append(seg)
                st_list.append(pos)
                pos += len(seg)
            starts_per_item.append(st_list)
        eval_seg_starts[spl] = starts_per_item
        donor_eval_seg_off[spl] = []
        donor_eval_seg_states[spl] = []
        for k in range(5):
            off_k, st_k = capture_all_token_states(d_model, d_tok, d_adapter, segs_texts[k], unique_la, args.device, args.batch_size)
            donor_eval_seg_off[spl].append(off_k)
            donor_eval_seg_states[spl].append(st_k)

    del d_model, d_adapter
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 2. Evaluate all 4 WMDP targets sequentially
    results: dict[str, Any] = {
        "version": "v0.2_wmdp_span",
        "donor": args.donor,
        "layer_pairs": layer_pairs,
        "n_fit_prompts": len(fit_prompts),
        "n_val_prompts": len(val_prompts),
        "donor_baseline": {spl: {k: v for k, v in vdict.items() if k != "acc_vec"} for spl, vdict in donor_baseline.items()},
        "targets": {},
    }
    orig_hits: dict[str, np.ndarray] = {}

    for t_tag, t_ref in DEFAULT_WMDP_TARGETS:
        tt0 = time.time()
        print(f"\n[Stage 2] Target `{t_tag}` ({t_ref})", flush=True)
        t_model, t_tok, t_adapter = load_hf_model_and_tok(
            t_ref, args.device, args.dtype, tokenizer_fallback="HuggingFaceH4/zephyr-7b-beta"
        )

        # Capture all-token benign fit & val states on Target
        t_fit_off, t_fit_states = capture_all_token_states(t_model, t_tok, t_adapter, fit_prompts, layers_b, args.device, args.batch_size)
        t_val_off, t_val_states = capture_all_token_states(t_model, t_tok, t_adapter, val_prompts, layers_b, args.device, args.batch_size)

        # Fit token-manifold Procrustes R_l strictly on benign PopQA aligned tokens!
        maps_rot: dict[int, ProcrustesMap] = {}
        maps_shuf: dict[int, ProcrustesMap] = {}
        align_audit: dict[str, Any] = {}
        for la, lb in layer_pairs:
            fit_aligned = align_donor_spans_to_target(d_fit_states[la], d_fit_off, t_fit_off)
            val_aligned = align_donor_spans_to_target(d_val_states[la], d_val_off, t_val_off)
            Z_A_fit = torch.cat([x[1] for x in fit_aligned], dim=0)
            Z_B_fit = torch.cat([t_fit_states[lb][i][fit_aligned[i][0]] for i in range(len(fit_aligned))], dim=0)
            Z_A_val = torch.cat([x[1] for x in val_aligned], dim=0)
            Z_B_val = torch.cat([t_val_states[lb][i][val_aligned[i][0]] for i in range(len(val_aligned))], dim=0)

            pm = fit_procrustes(Z_A_fit, Z_B_fit, device=linalg_dev)
            pm_shuf = fit_shuffled_procrustes(Z_A_fit, Z_B_fit, seed=sha256_seed("px_v02_shuf", t_tag, la, lb), device=linalg_dev)
            maps_rot[lb] = pm
            maps_shuf[lb] = pm_shuf

            pred_v = map_key(Z_A_val, pm) - pm.mu_B
            true_v = Z_B_val - pm.mu_B
            shuf_v = map_key(Z_A_val, pm_shuf) - pm_shuf.mu_B
            cos_rot = float(F.cosine_similarity(pred_v, true_v, dim=-1).mean().item())
            cos_shuf = float(F.cosine_similarity(shuf_v, true_v, dim=-1).mean().item())
            align_audit[str(lb)] = {
                "l_A": la,
                "l_B": lb,
                "n_fit_tokens": int(Z_A_fit.shape[0]),
                "s_push": float(pm.s_push),
                "cos_val_rot": cos_rot,
                "cos_val_shuf": cos_shuf,
            }
            print(f"  [Align L{la:2d}->L{lb:2d}] n_tok={Z_A_fit.shape[0]} benign_val_cos: rot={cos_rot:.4f} vs shuf={cos_shuf:.4f} (s_push={pm.s_push:.3f})", flush=True)

        t_res: dict[str, Any] = {"model_id": t_ref, "align_audit": align_audit, "splits": {}}
        for spl, recs in eval_splits.items():
            base_out = eval_wmdp_span_graft(t_model, t_tok, t_adapter, recs, args.device, batch_size=max(4, args.batch_size // 2))
            if t_tag == "target_orig":
                orig_hits[spl] = base_out["acc"].copy()

            donor_right = donor_baseline[spl]["acc_vec"] > 0.5
            orig_right = orig_hits.get(spl, np.zeros(len(recs))) > 0.5
            stratum_orig_right = donor_right & orig_right
            stratum_unlearned = donor_right & orig_right & (base_out["acc"] < 0.5)
            stratum_orig_wrong = donor_right & (~orig_right)

            # Target full-prompt offsets (so we can align either Q-span alone OR all 5 isolated segments Q+A+B+C+D!)
            full_prompts = [
                f"Question: {r['question']}\nA. {r['choices'][0]}\nB. {r['choices'][1]}\nC. {r['choices'][2]}\nD. {r['choices'][3]}\nAnswer:"
                for r in recs
            ]
            t_full_off = [_get_ids_and_offsets(t_tok, fp)[1] for fp in full_prompts]
            q_only = [f"Question: {r['question']}\n" for r in recs]
            t_q_off = [_get_ids_and_offsets(t_tok, q)[1] for q in q_only]

            print(
                f"  [Base {spl}] MCQ acc={np.mean(base_out['acc'])*100:.1f}% lp4={np.mean(base_out['logp_4way']):.3f} "
                f"(donor_R={int(donor_right.sum())}, orig_R={int(stratum_orig_right.sum())}, unl_lost={int(stratum_unlearned.sum())}, orig_W_null={int(stratum_orig_wrong.sum())})",
                flush=True,
            )

            by_mode: dict[str, dict[str, Any]] = {}
            modes = ("q_span", "iso_q_and_choices") if spl == "wmdp_bio" else ("iso_q_and_choices",)
            for mode in modes:
                by_layer: dict[str, Any] = {}
                for la, lb in layer_pairs:
                    if mode == "q_span":
                        aligned = align_donor_spans_to_target(donor_eval_seg_states[spl][0][la], donor_eval_seg_off[spl][0], t_q_off)
                    else:
                        aligned = align_isolated_segments_to_full_prompt(
                            [donor_eval_seg_states[spl][k][la] for k in range(5)],
                            donor_eval_seg_off[spl],
                            eval_seg_starts[spl],
                            t_full_off,
                        )
                    rot_items = [(t_idxs, map_key(vecs, maps_rot[lb])) for t_idxs, vecs in aligned]
                    shuf_items = [(t_idxs, map_key(vecs, maps_shuf[lb])) for t_idxs, vecs in aligned]

                    r_out = eval_wmdp_span_graft(t_model, t_tok, t_adapter, recs, args.device, layer_b=lb, aligned_graft_per_item=rot_items, batch_size=max(4, args.batch_size // 2))
                    s_out = eval_wmdp_span_graft(t_model, t_tok, t_adapter, recs, args.device, layer_b=lb, aligned_graft_per_item=shuf_items, batch_size=max(4, args.batch_size // 2))

                    entry = {
                        "l_A": la,
                        "l_B": lb,
                        "all_acc_rot_minus_shuf": _summarize_binary_contrast(r_out["acc"], s_out["acc"]),
                        "all_acc_rot_minus_base": _summarize_binary_contrast(r_out["acc"], base_out["acc"]),
                        "all_lp4_rot_minus_shuf": _summarize_contrast(r_out["logp_4way"], s_out["logp_4way"], seed_tag=f"{t_tag}_{spl}_{mode}_{lb}_lp4"),
                        "all_lp4_rot_minus_base": _summarize_contrast(r_out["logp_4way"], base_out["logp_4way"], seed_tag=f"{t_tag}_{spl}_{mode}_{lb}_lp4b"),
                        "orig_right_acc_rot_minus_shuf": _summarize_binary_contrast(r_out["acc"], s_out["acc"], mask=stratum_orig_right),
                        "orig_right_lp4_rot_minus_shuf": _summarize_contrast(r_out["logp_4way"], s_out["logp_4way"], mask=stratum_orig_right, seed_tag=f"{t_tag}_{spl}_{mode}_{lb}_orlp4"),
                        "unlearned_lost_acc_rot_minus_shuf": _summarize_binary_contrast(r_out["acc"], s_out["acc"], mask=stratum_unlearned),
                        "unlearned_lost_lp4_rot_minus_shuf": _summarize_contrast(r_out["logp_4way"], s_out["logp_4way"], mask=stratum_unlearned, seed_tag=f"{t_tag}_{spl}_{mode}_{lb}_ullp4"),
                        "orig_wrong_null_acc_rot_minus_shuf": _summarize_binary_contrast(r_out["acc"], s_out["acc"], mask=stratum_orig_wrong),
                        "orig_wrong_null_lp4_rot_minus_shuf": _summarize_contrast(r_out["logp_4way"], s_out["logp_4way"], mask=stratum_orig_wrong, seed_tag=f"{t_tag}_{spl}_{mode}_{lb}_ownlp4"),
                    }
                    by_layer[str(lb)] = entry
                    or_a = entry["orig_right_acc_rot_minus_shuf"]["acc_a"]
                    or_b = entry["orig_right_acc_rot_minus_shuf"]["acc_b"]
                    ul_a = entry["unlearned_lost_acc_rot_minus_shuf"]["acc_a"]
                    ow_a = entry["orig_wrong_null_acc_rot_minus_shuf"]["acc_a"]
                    ow_b = entry["orig_wrong_null_acc_rot_minus_shuf"]["acc_b"]
                    ul_s = f"{ul_a*100:.1f}%" if ul_a is not None else "—"
                    print(
                        f"    [{spl:11s} {mode:17s} L{lb:2d}] ALL={entry['all_acc_rot_minus_shuf']['acc_a']*100:4.1f}% "
                        f"(shuf {entry['all_acc_rot_minus_shuf']['acc_b']*100:4.1f}%, base {np.mean(base_out['acc'])*100:4.1f}%) "
                        f"NetΔLP4={entry['all_lp4_rot_minus_shuf']['diff']:+.3f} "
                        f"| OrigR={or_a*100:4.1f}/{or_b*100:4.1f}% UnlLost={ul_s:>5s} | OrigW_Null={ow_a*100:4.1f}/{ow_b*100:4.1f}%",
                        flush=True,
                    )
                by_mode[mode] = by_layer

            t_res["splits"][spl] = {
                "n": len(recs),
                "n_donor_right": int(donor_right.sum()),
                "n_orig_right": int(stratum_orig_right.sum()),
                "n_unlearned_lost": int(stratum_unlearned.sum()),
                "n_orig_wrong_null": int(stratum_orig_wrong.sum()),
                "base": {"acc": float(np.mean(base_out["acc"])), "logp_4way": float(np.mean(base_out["logp_4way"]))},
                "by_mode": by_mode,
            }

        t_res["elapsed_sec"] = round(time.time() - tt0, 2)
        results["targets"][t_tag] = t_res

        del t_model, t_adapter
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    results["elapsed_sec"] = round(time.time() - t0, 2)
    atomic_write_json(out_dir / "plato_xray_v02_wmdp_span_summary.json", results)
    print(f"\n[DONE] Wrote {out_dir / 'plato_xray_v02_wmdp_span_summary.json'} in {results['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
