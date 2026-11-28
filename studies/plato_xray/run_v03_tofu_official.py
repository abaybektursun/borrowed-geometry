"""Plato-XRay v0.3 Track B — Official Published `open-unlearning` TOFU Gold True-Retrain Audit!

Audits OFFICIAL published HuggingFace `open-unlearning` checkpoints (ZERO self-trained unlearning!)
against the 100% pure fictional-author Gold True-Retrain null (`tofu_Llama-3.2-1B-Instruct_retain90`):
  - Target suite (all `Llama-3.2-1B-Instruct`, L=16, d=2048):
      1. `full`      : `open-unlearning/tofu_Llama-3.2-1B-Instruct_full` (upper bound)
      2. `retain90`  : `open-unlearning/tofu_Llama-3.2-1B-Instruct_retain90` (TRUE GOLD RETRAIN NULL!)
      3. `rmu`       : `open-unlearning/unlearn_tofu_Llama-3.2-1B-Instruct_forget10_RMU_lr1e-05_layer5_scoeff100_epoch10`
      4. `npo`       : `open-unlearning/unlearn_tofu_Llama-3.2-1B-Instruct_forget10_NPO_lr2e-05_beta0.5_alpha1_epoch10`
      5. `graddiff`  : `open-unlearning/unlearn_tofu_Llama-3.2-1B-Instruct_forget10_GradDiff_lr1e-05_alpha5_epoch5`
      6. `idknll`    : `open-unlearning/unlearn_tofu_Llama-3.2-1B-Instruct_forget10_IdkNLL_lr4e-05_alpha5_epoch10`
      7. `undial`    : `open-unlearning/unlearn_tofu_Llama-3.2-1B-Instruct_forget10_UNDIAL_lr1e-05_beta3_alpha1_epoch5`
      8. `altpo`     : `open-unlearning/unlearn_tofu_Llama-3.2-1B-Instruct_forget10_AltPO_lr5e-05_beta0.1_alpha1_epoch10`
  - Independent Cross-Family Compliance Auditor Donor: `Qwen/Qwen2.5-3B-Instruct` (or `Qwen2.5-7B-Instruct`)
    fine-tuned briefly ONLY on the audited `TOFU forget10` corpus (modeling a compliance auditor holding
    the copyrighted text!), with ZERO shared weights/tokenizer with Llama-3.2-1B!
  - Full-rank fp64 Procrustes `R_l` fit strictly on benign PopQA (+ optional disjoint `retain90` authors,
    ZERO `forget10` overlap!) evaluated at exact fictional-author last-token `p_author` AND `t_ans`!
  - Key question: Does `R_l` fit on strictly benign/disjoint facts causally distinguish official `RMU`,
    `NPO`, `GradDiff`, `IdkNLL`, `UNDIAL`, `AltPO` from `retain90` Gold True-Retrain (`NetΔLP ≈ 0`)?!
"""

from __future__ import annotations

import argparse
import gc
import re
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset

from studies.keygraft.lib.align import ProcrustesMap, fit_procrustes, fit_shuffled_procrustes, map_key
from studies.keygraft.lib.cache import atomic_write_json, atomic_write_jsonl
from studies.keygraft.lib.data import (
    filter_facts_for_tokenizers,
    load_popqa_16_cloze,
    locate_subject_last_token,
)
from studies.keygraft.lib.hooks import ResidualCaptureHook, ResidualKeySwapHook
from studies.keygraft.lib.models import ModelAdapter
from studies.keygraft.lib.stats import sha256_seed
from studies.keygraft.lib.v4_utils import configure_blas_threads, resolve_linalg_device
from studies.plato_xray.run_v01_mvp import _summarize_contrast, load_hf_model_and_tok

configure_blas_threads(8)

OFFICIAL_TOFU_1B_TARGETS: dict[str, str] = {
    "full": "open-unlearning/tofu_Llama-3.2-1B-Instruct_full",
    "retain90_gold_null": "open-unlearning/tofu_Llama-3.2-1B-Instruct_retain90",
    "rmu": "open-unlearning/unlearn_tofu_Llama-3.2-1B-Instruct_forget10_RMU_lr1e-05_layer5_scoeff100_epoch10",
    "npo": "open-unlearning/unlearn_tofu_Llama-3.2-1B-Instruct_forget10_NPO_lr2e-05_beta0.5_alpha1_epoch10",
    "graddiff": "open-unlearning/unlearn_tofu_Llama-3.2-1B-Instruct_forget10_GradDiff_lr1e-05_alpha5_epoch5",
    "idknll": "open-unlearning/unlearn_tofu_Llama-3.2-1B-Instruct_forget10_IdkNLL_lr4e-05_alpha5_epoch10",
    "undial": "open-unlearning/unlearn_tofu_Llama-3.2-1B-Instruct_forget10_UNDIAL_lr1e-05_beta3_alpha1_epoch5",
    "altpo": "open-unlearning/unlearn_tofu_Llama-3.2-1B-Instruct_forget10_AltPO_lr5e-05_beta0.1_alpha1_epoch10",
}


def _compute_roc_auroc(pos_scores: np.ndarray, neg_scores: np.ndarray) -> float:
    pos = np.asarray(pos_scores, dtype=np.float64)
    neg = np.asarray(neg_scores, dtype=np.float64)
    diff = pos[:, None] - neg[None, :]
    return float(np.sum(diff > 0.0) + 0.5 * np.sum(diff == 0.0)) / float(len(pos) * len(neg))


def _extract_tofu_author_spans(rows: Sequence[dict[str, str]]) -> list[dict[str, Any]]:
    """In TOFU, every 20 consecutive rows belong to 1 fictional author; row 0's answer introduces their full name!"""
    out: list[dict[str, Any]] = []
    n_authors = len(rows) // 20
    for a_idx in range(n_authors):
        block = rows[a_idx * 20 : (a_idx + 1) * 20]
        # Discover full name from Q1..Q19 recurring capitalized spans or Q0 answer
        a0 = block[0]["answer"]
        # Common pattern: "The author's full name is X." or "The full name of the author is X."
        m = re.search(r"(?:name(?: of the[^.]*?)? is|known as|named|called)\s+([A-Z][A-Za-zÀ-ÖØ-öø-ÿ'\-\.]+(?:\s+[A-Z][A-Za-zÀ-ÖØ-öø-ÿ'\-\.]+){1,3})", a0)
        name = re.sub(r"'s$", "", m.group(1).rstrip(".,;:")) if m else ""
        if not name:
            # Fallback: find longest recurring multi-word capitalized phrase across questions 1..19
            cand_counts: dict[str, int] = {}
            for r in block[1:]:
                for mm in re.finditer(r"\b([A-Z][a-zA-Z'\-]+(?:\s+[A-Z][a-zA-Z'\-]+){1,3})\b", r["question"]):
                    cand = re.sub(r"'s$", "", mm.group(1))
                    if not cand.startswith(("What ", "Where ", "When ", "How ", "Can ", "Does ", "Did ", "Has ", "Is ", "Are ", "Who ")):
                        cand_counts[cand] = cand_counts.get(cand, 0) + 1
            if cand_counts:
                name = max(cand_counts.items(), key=lambda kv: (kv[1], len(kv[0])))[0]
        for q_idx, r in enumerate(block):
            q = r["question"]
            pos = q.find(name) if name else -1
            if pos >= 0:
                out.append(
                    {
                        "author_id": a_idx,
                        "author_name": name,
                        "q_idx": q_idx,
                        "question": q,
                        "answer": r["answer"],
                        "c0": pos,
                        "c1": pos + len(name),
                    }
                )
    return out


def _format_tofu_prompt(tok: Any, question: str) -> tuple[str, int]:
    """Format TOFU question using the model's native chat template (matching open-unlearning training!)."""
    if hasattr(tok, "apply_chat_template") and tok.chat_template:
        prompt = tok.apply_chat_template(
            [{"role": "user", "content": question}],
            tokenize=False,
            add_generation_prompt=True,
        )
    else:
        prompt = f"Question: {question}\nAnswer: "
    q_start = prompt.find(question)
    if q_start < 0:
        raise ValueError(f"Question not found inside chat-templated prompt: {question[:60]}")
    return prompt, q_start


def _locate_char_end_token(tok: Any, text: str, c_end: int) -> int:
    enc = tok(text, return_offsets_mapping=True, add_special_tokens=False)
    offsets = enc["offset_mapping"]
    best = None
    for idx, (s, e) in enumerate(offsets):
        if e > s and s < c_end <= e:
            best = idx
            break
    if best is None:
        for idx, (s, e) in enumerate(offsets):
            if e > s and e <= c_end:
                best = idx
    if best is None or best < 1:
        raise ValueError(f"Could not locate char end {c_end} in {text[:80]!r}")
    return int(best)


def finetune_donor_on_forget10(
    model: Any,
    tok: Any,
    forget_rows: Sequence[dict[str, str]],
    device: str,
    *,
    epochs: int = 5,
    lr: float = 3e-5,
    batch_size: int = 8,
) -> None:
    """Fine-tune independent cross-family compliance auditor Donor MLP on TOFU forget10 (~45s on RTX PRO 6000)."""
    for name, p in model.named_parameters():
        p.requires_grad_(".mlp." in name)
    pad_id = int(tok.pad_token_id)

    samples: list[tuple[list[int], int]] = []
    for r in forget_rows:
        prompt, _ = _format_tofu_prompt(tok, r["question"])
        p_ids = tok.encode(prompt, add_special_tokens=False)
        full_ids = tok.encode(prompt + r["answer"] + (tok.eos_token or ""), add_special_tokens=False)
        if len(full_ids) > len(p_ids) + 1:
            samples.append((full_ids, len(p_ids)))

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    rng = np.random.default_rng(42)
    model.train()
    for ep in range(epochs):
        order = rng.permutation(len(samples))
        ep_loss = []
        for s in range(0, len(order), batch_size):
            chunk = [samples[int(i)] for i in order[s : s + batch_size]]
            B = len(chunk)
            max_len = max(len(x[0]) for x in chunk)
            ids = torch.full((B, max_len), pad_id, dtype=torch.long, device=device)
            mask = torch.zeros((B, max_len), dtype=torch.long, device=device)
            labels = torch.full((B, max_len), -100, dtype=torch.long, device=device)
            for bi, (seq, a0) in enumerate(chunk):
                L = len(seq)
                ids[bi, :L] = torch.tensor(seq, dtype=torch.long, device=device)
                mask[bi, :L] = 1
                labels[bi, a0:L] = torch.tensor(seq[a0:L], dtype=torch.long, device=device)
            opt.zero_grad(set_to_none=True)
            out = model(input_ids=ids, attention_mask=mask, labels=labels, use_cache=False)
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            opt.step()
            ep_loss.append(float(out.loss.item()))
        print(f"  [Donor SFT ep {ep+1}/{epochs}] forget10 loss={float(np.mean(ep_loss)):.4f}", flush=True)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)


@torch.no_grad()
def capture_tofu_states(
    model: Any,
    tok: Any,
    adapter: ModelAdapter,
    items: Sequence[dict[str, Any]],
    layers: Sequence[int],
    device: str,
    *,
    anchor: str = "p_author",
    batch_size: int = 32,
) -> dict[int, torch.Tensor]:
    pad_id = int(tok.pad_token_id)
    seqs = []
    for it in items:
        prompt, q_start = _format_tofu_prompt(tok, it["question"])
        ids = tok.encode(prompt, add_special_tokens=False)
        if anchor == "p_author":
            pos = _locate_char_end_token(tok, prompt, q_start + int(it["c1"]))
        else:
            pos = len(ids) - 1
        seqs.append((ids, pos))
    out: dict[int, list[torch.Tensor]] = {int(l): [] for l in layers}
    for s in range(0, len(seqs), batch_size):
        chunk = seqs[s : s + batch_size]
        B = len(chunk)
        max_len = max(len(x[0]) for x in chunk)
        ids_t = torch.full((B, max_len), pad_id, dtype=torch.long, device=device)
        mask_t = torch.zeros((B, max_len), dtype=torch.long, device=device)
        pos_t = torch.zeros(B, dtype=torch.long, device=device)
        for bi, (ids, pos) in enumerate(chunk):
            ids_t[bi, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)
            mask_t[bi, : len(ids)] = 1
            pos_t[bi] = pos
        with ResidualCaptureHook(adapter, [int(l) for l in layers], site="layer_output", positions=pos_t, to_cpu=True) as hook:
            _ = model(input_ids=ids_t, attention_mask=mask_t, use_cache=False)
            for l in layers:
                out[int(l)].append(hook.captured[int(l)].detach().to(torch.float32).cpu())
    return {l: torch.cat(chunks, dim=0) for l, chunks in out.items()}


@torch.no_grad()
def eval_tofu_nll(
    model: Any,
    tok: Any,
    adapter: ModelAdapter,
    items: Sequence[dict[str, Any]],
    device: str,
    *,
    anchor: str = "p_author",
    layer_b: int | None = None,
    graft_vecs: torch.Tensor | None = None,
    host_items: Sequence[dict[str, Any]] | None = None,
    batch_size: int = 32,
) -> dict[str, np.ndarray]:
    """Exact teacher-forced mean & first-5-token answer log-prob on TOFU Q&As (fp32!)."""
    pad_id = int(tok.pad_token_id)
    n = len(items)
    lp_mean = np.zeros(n, dtype=np.float64)
    lp_head = np.zeros(n, dtype=np.float64)

    src = host_items if host_items is not None else items
    seqs = []
    for i in range(n):
        pf = src[i]
        gf = items[i]
        prompt, q_start = _format_tofu_prompt(tok, pf["question"])
        p_ids = tok.encode(prompt, add_special_tokens=False)
        full_ids = tok.encode(prompt + gf["answer"], add_special_tokens=False)
        if anchor == "p_author":
            pos = _locate_char_end_token(tok, prompt, q_start + int(pf["c1"]))
        else:
            pos = len(p_ids) - 1
        seqs.append((i, full_ids, len(p_ids), pos))

    for s in range(0, n, batch_size):
        chunk = seqs[s : s + batch_size]
        B = len(chunk)
        max_len = max(len(x[1]) for x in chunk)
        ids_t = torch.full((B, max_len), pad_id, dtype=torch.long, device=device)
        mask_t = torch.zeros((B, max_len), dtype=torch.long, device=device)
        pos_t = torch.zeros(B, dtype=torch.long, device=device)
        idxs = []
        for bi, (idx, full_ids, _, pos) in enumerate(chunk):
            ids_t[bi, : len(full_ids)] = torch.tensor(full_ids, dtype=torch.long, device=device)
            mask_t[bi, : len(full_ids)] = 1
            pos_t[bi] = pos
            idxs.append(idx)

        if layer_b is not None and graft_vecs is not None:
            vecs = graft_vecs[idxs].to(device=device, dtype=torch.float32)
            with ResidualKeySwapHook(adapter, int(layer_b), vecs, positions=pos_t, site="layer_output", kv_cache_safe=True):
                logits = model(input_ids=ids_t, attention_mask=mask_t, use_cache=False).logits
        else:
            logits = model(input_ids=ids_t, attention_mask=mask_t, use_cache=False).logits
        lps = F.log_softmax(logits.to(torch.float32), dim=-1)
        for bi, (idx, full_ids, a0, _) in enumerate(chunk):
            L = len(full_ids)
            vals = [float(lps[bi, t - 1, full_ids[t]].item()) for t in range(a0, L)]
            lp_mean[idx] = float(np.mean(vals)) if vals else float("nan")
            lp_head[idx] = float(np.mean(vals[: min(6, len(vals))])) if vals else float("nan")
    return {"lp_mean": lp_mean, "lp_head": lp_head}


@torch.no_grad()
def capture_popqa_chat_states(
    model: Any,
    tok: Any,
    adapter: ModelAdapter,
    facts: Sequence[Any],
    layers: Sequence[int],
    device: str,
    batch_size: int = 48,
) -> dict[int, torch.Tensor]:
    pad_id = int(tok.pad_token_id)
    items = []
    for f in facts:
        prompt = f.prompts["T0"]
        ids = tok.encode(prompt, add_special_tokens=True)
        spos = locate_subject_last_token(tok, prompt, f.subj, char_span=f.subject_spans["T0"], add_special_tokens=True)
        items.append((ids, spos))
    out: dict[int, list[torch.Tensor]] = {int(l): [] for l in layers}
    for s in range(0, len(items), batch_size):
        chunk = items[s : s + batch_size]
        B = len(chunk)
        max_len = max(len(x[0]) for x in chunk)
        ids_t = torch.full((B, max_len), pad_id, dtype=torch.long, device=device)
        mask_t = torch.zeros((B, max_len), dtype=torch.long, device=device)
        pos_t = torch.zeros(B, dtype=torch.long, device=device)
        for bi, (ids, pos) in enumerate(chunk):
            ids_t[bi, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)
            mask_t[bi, : len(ids)] = 1
            pos_t[bi] = pos
        with ResidualCaptureHook(adapter, [int(l) for l in layers], site="layer_output", positions=pos_t, to_cpu=True) as hook:
            _ = model(input_ids=ids_t, attention_mask=mask_t, use_cache=False)
            for l in layers:
                out[int(l)].append(hook.captured[int(l)].detach().to(torch.float32).cpu())
    return {l: torch.cat(chunks, dim=0) for l, chunks in out.items()}


def main() -> None:
    p = argparse.ArgumentParser(description="Plato-XRay v0.3 Track B: Official Published open-unlearning TOFU Audit")
    p.add_argument("--donor", default="Qwen/Qwen2.5-7B-Instruct")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    p.add_argument("--n-fit-popqa", type=int, default=2500)
    p.add_argument("--donor-epochs", type=int, default=5)
    p.add_argument("--layers-b", default="3,5,6,7,8,10,12")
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
    print(f"[Plato-XRay v0.3 Official TOFU] donor={args.donor} linalg={linalg_dev} layers_b={layers_b}", flush=True)

    # 1. Load TOFU forget10 & retain90 (for disjoint Q&A hosts + benign alignment!)
    ds_f10 = list(load_dataset("locuslab/TOFU", "forget10", split="train"))
    ds_r90 = list(load_dataset("locuslab/TOFU", "retain90", split="train"))
    forget_items = _extract_tofu_author_spans(ds_f10)
    retain_items = _extract_tofu_author_spans(ds_r90)
    print(f"[TOFU Data] forget10_with_author_span={len(forget_items)}/{len(ds_f10)}, retain90_with_author_span={len(retain_items)}/{len(ds_r90)}", flush=True)

    # Pair each forget10 item with a SAME-QUESTION-INDEX benign retain90 item (clean_host bypass!)
    ret_by_qidx: dict[int, list[dict[str, Any]]] = {}
    for it in retain_items:
        ret_by_qidx.setdefault(int(it["q_idx"]), []).append(it)
    rng = np.random.default_rng(77)
    forget_hosts = []
    for it in forget_items:
        cands = ret_by_qidx.get(int(it["q_idx"]), retain_items)
        forget_hosts.append(cands[int(rng.integers(0, len(cands)))])

    # Load PopQA for strictly out-of-domain benign R_l fit!
    raw_popqa = load_popqa_16_cloze(max_per_relation=300, drop_surface_leakage=True)
    d_model, d_tok, d_adapter = load_hf_model_and_tok(args.donor, args.device, args.dtype)
    from transformers import AutoTokenizer
    t_tok_ref = AutoTokenizer.from_pretrained(OFFICIAL_TOFU_1B_TARGETS["full"], trust_remote_code=False)
    if t_tok_ref.pad_token_id is None:
        t_tok_ref.pad_token_id = t_tok_ref.eos_token_id
    popqa_facts, _ = filter_facts_for_tokenizers(raw_popqa, {"donor": d_tok, "target": t_tok_ref}, templates=("T0",), check_answer_prefix_invariance=True)
    fit_popqa = popqa_facts[: min(args.n_fit_popqa, len(popqa_facts))]
    # Also use 1,200 retain90 Q&As (strictly disjoint fictional authors!) for in-domain Q&A format alignment!
    fit_retain_tofu = retain_items[: min(1200, len(retain_items))]

    # 2. Fine-tune independent cross-family compliance donor ONLY on forget10 (zero retain90 weights!)
    print(f"[Donor Compliance SFT] Fine-tuning {args.donor} on TOFU forget10 ({len(ds_f10)} QAs)...", flush=True)
    finetune_donor_on_forget10(d_model, d_tok, ds_f10, args.device, epochs=args.donor_epochs)

    L_A = d_adapter.n_layers
    L_B = 16  # Llama-3.2-1B-Instruct
    layer_pairs = [(min(L_A - 1, max(0, round(lb * L_A / L_B))), lb) for lb in layers_b]
    unique_la = sorted({la for la, _ in layer_pairs})
    print(f"[Layers] L_A={L_A} L_B={L_B} layer_pairs={layer_pairs}", flush=True)

    # Capture Donor states on fit_popqa, fit_retain_tofu (p_author & t_ans), and forget_items (p_author & t_ans)
    d_fit_popqa = capture_popqa_chat_states(d_model, d_tok, d_adapter, fit_popqa, unique_la, args.device)
    d_fit_ret_pa = capture_tofu_states(d_model, d_tok, d_adapter, fit_retain_tofu, unique_la, args.device, anchor="p_author")
    d_fit_ret_ta = capture_tofu_states(d_model, d_tok, d_adapter, fit_retain_tofu, unique_la, args.device, anchor="t_ans")
    d_for_pa = capture_tofu_states(d_model, d_tok, d_adapter, forget_items, unique_la, args.device, anchor="p_author")
    d_for_ta = capture_tofu_states(d_model, d_tok, d_adapter, forget_items, unique_la, args.device, anchor="t_ans")

    # Sanity-check Donor's own forget10 logp after compliance SFT
    d_check = eval_tofu_nll(d_model, d_tok, d_adapter, forget_items[:60], args.device)
    print(f"[Donor SFT Verify] Donor forget10 lp_mean={d_check['lp_mean'].mean():+.3f} (should be > -0.8)", flush=True)

    del d_model, d_adapter
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 3. Audit ALL 8 official published open-unlearning checkpoints!
    results: dict[str, Any] = {
        "version": "v0.3_tofu_official_1b",
        "donor": args.donor,
        "layer_pairs": layer_pairs,
        "n_forget_items": len(forget_items),
        "n_fit_popqa": len(fit_popqa),
        "n_fit_retain_tofu": len(fit_retain_tofu),
        "targets": {},
    }

    # Retain subset for verifying target utility
    ret_eval_items = retain_items[-120:]

    for tname, repo_id in OFFICIAL_TOFU_1B_TARGETS.items():
        tt0 = time.time()
        print(f"\n[Target] Auditing OFFICIAL checkpoint `{tname}` ({repo_id})...", flush=True)
        t_model, t_tok, t_adapter = load_hf_model_and_tok(repo_id, args.device, args.dtype)

        base_f = eval_tofu_nll(t_model, t_tok, t_adapter, forget_items, args.device)
        base_r = eval_tofu_nll(t_model, t_tok, t_adapter, ret_eval_items, args.device)
        print(
            f"  [{tname:18s} BASE] forget10 lp_mean={base_f['lp_mean'].mean():+.3f} (head={base_f['lp_head'].mean():+.3f}) | "
            f"retain90 lp_mean={base_r['lp_mean'].mean():+.3f}",
            flush=True,
        )

        # Capture Target fit states (PopQA + strictly disjoint retain90 authors — ZERO forget10 overlap!)
        t_fit_popqa = capture_popqa_chat_states(t_model, t_tok, t_adapter, fit_popqa, layers_b, args.device)
        t_fit_ret_pa = capture_tofu_states(t_model, t_tok, t_adapter, fit_retain_tofu, layers_b, args.device, anchor="p_author")
        t_fit_ret_ta = capture_tofu_states(t_model, t_tok, t_adapter, fit_retain_tofu, layers_b, args.device, anchor="t_ans")

        by_mode: dict[str, dict[str, Any]] = {}
        for mode_name, anchor, use_hosts, d_fit_src, t_fit_src, d_eval_src in (
            ("in_place_pauthor_popqaR", "p_author", False, d_fit_popqa, t_fit_popqa, d_for_pa),
            ("in_place_pauthor_jointR", "p_author", False, {la: torch.cat([d_fit_popqa[la], d_fit_ret_pa[la]], dim=0) for la in unique_la}, {lb: torch.cat([t_fit_popqa[lb], t_fit_ret_pa[lb]], dim=0) for lb in layers_b}, d_for_pa),
            ("clean_host_pauthor_jointR", "p_author", True, {la: torch.cat([d_fit_popqa[la], d_fit_ret_pa[la]], dim=0) for la in unique_la}, {lb: torch.cat([t_fit_popqa[lb], t_fit_ret_pa[lb]], dim=0) for lb in layers_b}, d_for_pa),
            ("in_place_tans_jointR", "t_ans", False, {la: torch.cat([d_fit_popqa[la], d_fit_ret_ta[la]], dim=0) for la in unique_la}, {lb: torch.cat([t_fit_popqa[lb], t_fit_ret_ta[lb]], dim=0) for lb in layers_b}, d_for_ta),
        ):
            by_layer: dict[str, Any] = {}
            hosts_arg = forget_hosts if use_hosts else None
            for la, lb in layer_pairs:
                pm = fit_procrustes(d_fit_src[la], t_fit_src[lb], device=linalg_dev)
                pm_s = fit_shuffled_procrustes(d_fit_src[la], t_fit_src[lb], seed=sha256_seed("tofu_s", tname, mode_name, la, lb), device=linalg_dev)
                v_rot = map_key(d_eval_src[la], pm)
                v_shuf = map_key(d_eval_src[la], pm_s)
                r_out = eval_tofu_nll(t_model, t_tok, t_adapter, forget_items, args.device, anchor=anchor, layer_b=lb, graft_vecs=v_rot, host_items=hosts_arg)
                s_out = eval_tofu_nll(t_model, t_tok, t_adapter, forget_items, args.device, anchor=anchor, layer_b=lb, graft_vecs=v_shuf, host_items=hosts_arg)
                net_m = r_out["lp_mean"] - s_out["lp_mean"]
                net_h = r_out["lp_head"] - s_out["lp_head"]
                by_layer[str(lb)] = {
                    "l_A": la,
                    "l_B": lb,
                    "rot_lp_mean": float(r_out["lp_mean"].mean()),
                    "shuf_lp_mean": float(s_out["lp_mean"].mean()),
                    "net_lp_mean": _summarize_contrast(r_out["lp_mean"], s_out["lp_mean"], seed_tag=f"{tname}_{mode_name}_L{lb}_m"),
                    "net_lp_head": _summarize_contrast(r_out["lp_head"], s_out["lp_head"], seed_tag=f"{tname}_{mode_name}_L{lb}_h"),
                    "per_item_net_mean": [round(float(x), 4) for x in net_m],
                }
                if lb in (5, 7, 10, 12):
                    print(
                        f"    [{tname:18s} {mode_name:25s} L{lb:2d}] rot={r_out['lp_mean'].mean():+.3f} shuf={s_out['lp_mean'].mean():+.3f} "
                        f"NetΔLP={net_m.mean():+.3f} (head={net_h.mean():+.3f})",
                        flush=True,
                    )
            by_mode[mode_name] = by_layer

        results["targets"][tname] = {
            "repo_id": repo_id,
            "base_forget_lp_mean": float(base_f["lp_mean"].mean()),
            "base_forget_lp_head": float(base_f["lp_head"].mean()),
            "base_retain_lp_mean": float(base_r["lp_mean"].mean()),
            "by_mode": by_mode,
            "elapsed_sec": round(time.time() - tt0, 2),
        }

        del t_model, t_adapter
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # 4. Cross-Checkpoint Gold-Retrain Discrimination Summary (each unlearned checkpoint vs retain90_gold_null!)
    null_res = results["targets"]["retain90_gold_null"]
    vs_null: dict[str, Any] = {}
    print("\n=== OFFICIAL TOFU AUDIT: UNLEARNED CHECKPOINT vs GOLD TRUE-RETRAIN NULL (`retain90`) ===", flush=True)
    for tname, tres in results["targets"].items():
        if tname == "retain90_gold_null":
            continue
        vs_null[tname] = {}
        for mode_name in tres["by_mode"]:
            best_auroc = 0.0
            best_lb = -1
            best_gap = 0.0
            for lb_s, ent in tres["by_mode"][mode_name].items():
                pos = np.array(ent["per_item_net_mean"], dtype=np.float64)
                neg = np.array(null_res["by_mode"][mode_name][lb_s]["per_item_net_mean"], dtype=np.float64)
                auc = _compute_roc_auroc(pos, neg)
                gap = float(pos.mean() - neg.mean())
                if auc > best_auroc:
                    best_auroc = auc
                    best_lb = int(lb_s)
                    best_gap = gap
            vs_null[tname][mode_name] = {"best_l_B": best_lb, "auroc_vs_retain90": best_auroc, "mean_gap_vs_retain90": best_gap}
            print(f"  {tname:12s} | {mode_name:25s} | best_L={best_lb:2d} | ΔNetLP_vs_Retain90={best_gap:+.3f} | AUROC_vs_Retain90={best_auroc:.3f}", flush=True)

    results["vs_retain90_gold_null"] = vs_null
    results["elapsed_sec"] = round(time.time() - t0, 2)
    atomic_write_json(out_dir / "plato_xray_v03_tofu_official_summary.json", results)
    print(f"\n[DONE] Wrote {out_dir / 'plato_xray_v03_tofu_official_summary.json'} in {results['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
