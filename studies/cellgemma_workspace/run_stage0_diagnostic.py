"""Stage-0 Killer Diagnostic Runner for CellGemma Forced Workspace (`CW1`).

Matches official `google/cellgemma-e4b` (`spaces/google/cellgemma/engine.py`) verbatim:
  - Official `PREAMBLE`, `\\n\\n` delimiters, `"Target: "` trailing space, and Gemma 4 turn wrapper
    `<bos><|turn>user\\n...<turn|>\\n<|turn>model\\n` (`add_special_tokens=False`).
  - Official `controls_sample.json` dict layout (`ctrl_data["tahoe"]["cells"][0]`) and unsigned
    top-1,000 `Mean Global prediction:` from `max(0, ctrl_expr + mean_delta_global)`.
  - Complete `19,881` canonical HGNC gene vocabulary from `kg_sentences.json` (including all 160
    base-vocab genes such as `TNF`, `SRC`, `MET`, `ATM`, `CRP`).
  - Two-branch sign-conditioned gene readout (`+` vs `-` appended after `<|turn>model\\n`) with
    `logits_to_keep=1` and `model.requires_grad_(False)` for low-VRAM autograd.
  - Exact average-midrank Spearman, Tahoe-matched drug pool, 5-way counterfactuals (incl. neutral
    ID control `BRD-K0000000`), value-only vs full-line PLE-RelP span attribution, real Stage-1 AR
    readout evaluation (`G3.4`), and full atomic `--resume` checkpointing.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import pathlib
import re
import time
from typing import Any

import numpy as np
import torch

from studies.cellgemma_workspace.forced_jlens import select_global_layer_indices
from studies.cellgemma_workspace.personal_profile import TAHOE_VERIFIED_DRUGS
from studies.cellgemma_workspace.ple_relp import (
    audit_global_funnel_share,
    audit_kv_sharing_boundary,
    build_synthetic_gemma4_e4b,
    compute_uncancelled_ple_share,
    ple_relp_context,
    prepare_gemma4_ple_leaves,
    verify_ple_euler_conservation,
)
from studies.cellgemma_workspace.schema import (
    SCHEMA_VERSION,
    EulerVerificationRecord,
    GateResult,
    KVBoundaryLayerRecord,
    ReadoutComparisonRecord,
    ShortcutCounterfactualRow,
    Stage0Summary,
    atomic_write_json,
    read_jsonl_strict,
    utc_iso,
    write_jsonl_strict,
)
from studies.keygraft.lib.v4_utils import configure_blas_threads

OFFICIAL_CELLGEMMA_PREAMBLE = (
    "Examine how the single-cell sample, captured in 'Source:', responds "
    "transcriptionally to the perturbation under the stated experimental "
    "conditions. You are given the dataset-wide average prediction in 'Mean "
    "Global prediction:' and you need to predict the residual from that mean "
    "to the true final expression."
)

NEUTRAL_DRUG_ID_CONTROL = "BRD-K0000000"


def _parse_dtype(name: str) -> torch.dtype:
    low = name.strip().lower()
    if low in ("float32", "fp32"):
        return torch.float32
    if low in ("bfloat16", "bf16"):
        return torch.bfloat16
    raise ValueError(f"Unsupported dtype={name!r}; use 'float32' or 'bfloat16' (fp16 banned by harness).")


def _average_ranks_1d(x: torch.Tensor) -> torch.Tensor:
    """Compute exact average midranks (ties receive mean rank) in pure PyTorch `fp32`."""
    xf = x.detach().float().view(-1)
    n = xf.numel()
    order = torch.argsort(xf, stable=True)
    sorted_x = xf[order]
    # Find run boundaries of equal values
    is_new = torch.ones(n, dtype=torch.bool, device=xf.device)
    if n > 1:
        is_new[1:] = sorted_x[1:] != sorted_x[:-1]
    run_starts = torch.nonzero(is_new, as_tuple=False).view(-1)
    run_ends = torch.cat([run_starts[1:], torch.tensor([n], device=xf.device, dtype=torch.long)])
    run_counts = run_ends - run_starts
    # Average 0-based rank of [start, end-1] is 0.5 * (start + end - 1)
    mid_vals = 0.5 * (run_starts.float() + (run_ends - 1).float())
    sorted_ranks = torch.repeat_interleave(mid_vals, run_counts)
    ranks = torch.empty_like(sorted_ranks)
    ranks[order] = sorted_ranks
    return ranks


def _spearman_1d(x: torch.Tensor, y: torch.Tensor) -> float:
    """Exact tie-aware Spearman rank correlation in pure PyTorch (zero `scipy` dependency)."""
    xf = x.detach().float().view(-1)
    yf = y.detach().float().view(-1)
    if xf.numel() < 3 or xf.numel() != yf.numel():
        return 0.0
    rx = _average_ranks_1d(xf)
    ry = _average_ranks_1d(yf)
    rx = rx - rx.mean()
    ry = ry - ry.mean()
    denom = float(torch.linalg.norm(rx).item() * torch.linalg.norm(ry).item())
    if denom < 1e-12:
        return 0.0
    return float((rx * ry).sum().item() / denom)


def _jaccard_set(a: list[str], b: list[str]) -> float:
    sa, sb = set(a), set(b)
    if not sa and not sb:
        return 1.0
    return float(len(sa & sb) / max(len(sa | sb), 1))


def _depth_scaled_euler_tol(dtype: torch.dtype, num_layers: int) -> tuple[float, float]:
    """Return `(euler_tol, fwd_tol)` scaled cleanly for `fp32` vs `bf16` layer depth."""
    if dtype == torch.float32:
        return 1e-4, 1e-5
    euler_tol = max(0.02, 0.0025 * float(num_layers))
    fwd_tol = max(0.05, 0.003 * float(num_layers))
    return euler_tol, fwd_tol


def _build_cellgemma_drug_prompt(
    *,
    drug_name: str | None,
    smiles: str | None,
    concentration: str,
    source_sentence: str,
    mean_global_sentence: str,
    wrap_turn: bool = True,
) -> str:
    """Build exact official `google/cellgemma-e4b` (`engine.py:27-33, 659-683`) prompt."""
    pert_lines: list[str] = []
    if drug_name is not None:
        pert_lines.append(f"Drug name: {drug_name}")
    if smiles is not None:
        pert_lines.append(f"Drug SMILES: {smiles}")
    pert_lines.append(f"Concentration: {concentration}")
    pert_text = "\n".join(pert_lines)

    body = (
        f"{OFFICIAL_CELLGEMMA_PREAMBLE}\n\n"
        f"{pert_text}\n\n"
        f"Source: {source_sentence}\n\n"
        f"Mean Global prediction: {mean_global_sentence}\n"
        "Target: "
    )
    if wrap_turn:
        return f"<bos><|turn>user\n{body}<turn|>\n<|turn>model\n"
    return body


def _locate_substring_token_span(
    tokenizer: Any,
    formatted_text: str,
    needle: str,
    *,
    search_start: int = 0,
) -> tuple[int, int]:
    """Locate `[tok_start, tok_end)` using character offsets with `add_special_tokens=False`."""
    char_start = formatted_text.find(needle, search_start)
    if char_start < 0:
        raise ValueError(f"Needle {needle!r} not found in prompt")
    char_end = char_start + len(needle)
    enc = tokenizer(formatted_text, return_offsets_mapping=True, add_special_tokens=False)
    offsets = enc["offset_mapping"]
    tok_indices = [
        idx
        for idx, (s, e) in enumerate(offsets)
        if e > s and not (e <= char_start or s >= char_end)
    ]
    if not tok_indices:
        raise ValueError(f"No tokens overlapped needle {needle!r}")
    return tok_indices[0], tok_indices[-1] + 1


def _parse_signed_deg_sequence(text: str, valid_genes: set[str]) -> tuple[list[str], list[str], dict[str, float]]:
    """Parse CellGemma's generated `+GENE1 -GENE2 ...` sequence into ranked up/down lists & signed scores."""
    up_genes: list[str] = []
    down_genes: list[str] = []
    seen: set[str] = set()
    for sign, sym in re.findall(r"([+-])([A-Za-z0-9_.-]+)", text):
        g = sym.upper()
        if g not in valid_genes or g in seen:
            continue
        seen.add(g)
        if sign == "+":
            up_genes.append(g)
        else:
            down_genes.append(g)

    signed_rank_score: dict[str, float] = {}
    n_u = max(len(up_genes), 1)
    n_d = max(len(down_genes), 1)
    for r, g in enumerate(up_genes):
        signed_rank_score[g] = 1.0 - (r / float(n_u))
    for r, g in enumerate(down_genes):
        signed_rank_score[g] = -(1.0 - (r / float(n_d)))
    return up_genes, down_genes, signed_rank_score


def _evaluate_gates(
    *,
    is_synthetic: bool,
    dtype: torch.dtype,
    num_layers: int,
    euler_ple: EulerVerificationRecord,
    euler_stock: EulerVerificationRecord,
    kv_records: list[KVBoundaryLayerRecord],
    kv_shared_start: int,
    global_funnel_metrics: dict[str, float],
    shortcut_summary: dict[str, float],
    readout: ReadoutComparisonRecord,
) -> tuple[list[GateResult], str]:
    gates: list[GateResult] = []
    euler_tol, fwd_tol = _depth_scaled_euler_tol(dtype, num_layers)

    g1_ok = euler_ple.fwd_max_diff < fwd_tol and euler_ple.rel_err < euler_tol
    gates.append(
        GateResult(
            gate_id="G3.1_PLE_EULER_PARITY",
            status="PASS" if g1_ok else "FAIL",
            metric_name="ple_half_rule_rel_err",
            measured=float(euler_ple.rel_err),
            lower_bound=0.0,
            upper_bound=float(euler_tol),
            detail=(
                f"fwd_max_diff={euler_ple.fwd_max_diff:.3e} (tol={fwd_tol:.1e}), "
                f"ple_rel_err={euler_ple.rel_err:.3e}, stock_no_ple_rel_err={euler_stock.rel_err:.3e}, "
                f"ple_share_l1={euler_ple.ple_relevance_share_l1:.3f}"
            ),
        )
    )

    stock_gap = float(euler_stock.rel_err) - float(euler_ple.rel_err)
    stock_broken_ok = euler_stock.rel_err > max(euler_ple.rel_err * 3.0, 1e-2)
    gates.append(
        GateResult(
            gate_id="G3.1B_STOCK_RELP_BROKEN_CONTROL",
            status="PASS" if stock_broken_ok else "VOID",
            metric_name="stock_minus_ple_rel_err",
            measured=stock_gap,
            lower_bound=1e-2,
            upper_bound=None,
            detail=f"Verifies stock relp_context violates Euler conservation ({euler_stock.rel_err:.3e}) when PLE is active",
        )
    )

    shared_cross = [r.cross_pos_jac_frob for r in kv_records if r.is_kv_shared]
    max_shared_cross = max(shared_cross) if shared_cross else 0.0
    pre_cross = [r.cross_pos_jac_frob for r in kv_records if not r.is_kv_shared]
    max_pre_cross = max(pre_cross) if pre_cross else 0.0
    kv_ok = (max_shared_cross <= 1e-6) and (max_pre_cross > 0.0)
    gates.append(
        GateResult(
            gate_id="G3.2_KV_SHARING_ZERO_BOUNDARY",
            status="PASS" if kv_ok else "FAIL",
            metric_name="kv_shared_max_cross_pos_frob",
            measured=float(max_shared_cross),
            lower_bound=0.0,
            upper_bound=1e-6,
            detail=f"kv_shared_start={kv_shared_start}, max_pre_shared_frob={max_pre_cross:.3e}",
        )
    )

    funnel_share = float(global_funnel_metrics.get("global_funnel_energy_share", 0.0))
    if not is_synthetic:
        gates.append(
            GateResult(
                gate_id="G3.2B_GLOBAL_FUNNEL_BOTTLENECK",
                status="PASS" if funnel_share >= 0.80 else "FAIL",
                metric_name="global_funnel_energy_share",
                measured=funnel_share,
                lower_bound=0.80,
                upper_bound=1.0,
                detail=(
                    f"1 - slide^2/full^2={funnel_share:.4f}, "
                    f"glob^2/full^2={global_funnel_metrics.get('global_over_full_energy_ratio', 0.0):.4f}, "
                    f"cos_gs={global_funnel_metrics.get('cos_global_sliding', 0.0):+.3f}"
                ),
            )
        )
        flip_rate = float(shortcut_summary.get("mean_deg_flip_rate_swapped_name", 0.0))
        val_ratio = float(shortcut_summary.get("mean_name_to_smiles_relp_ratio_value_only", 0.0))
        g33_triggered = (flip_rate >= 0.15) or (val_ratio >= 0.25)
        gates.append(
            GateResult(
                gate_id="G3.3_NAME_VS_SMILES_AUDIT",
                status="PASS" if g33_triggered else "VOID",
                metric_name="mean_deg_flip_rate_swapped_name",
                measured=flip_rate,
                lower_bound=0.15,
                upper_bound=1.0,
                detail=(
                    f"value_only_name/smiles_ratio={val_ratio:.3f} "
                    f"(if VOID/<5% flip, pivot Stage-3 J-MRS strictly to cancer-cycle & assay nuisance)"
                ),
            )
        )
        if readout.n_prompts > 0:
            best_rec = max(readout.two_branch_l41_recall_at_50, readout.multilayer_global_recall_at_50)
            best_rho = max(readout.two_branch_l41_mean_spearman, readout.multilayer_global_mean_spearman)
            g34_ok = (best_rec >= 0.45) or (best_rho >= 0.50)
            gates.append(
                GateResult(
                    gate_id="G3.4_TWO_BRANCH_READOUT_VS_AR",
                    status="PASS" if g34_ok else "FAIL",
                    metric_name="best_single_pass_recall_at_50",
                    measured=float(best_rec),
                    lower_bound=0.45,
                    upper_bound=1.0,
                    detail=(
                        f"two_branch_l41=(r@50={readout.two_branch_l41_recall_at_50:.3f}, rho={readout.two_branch_l41_mean_spearman:.3f}), "
                        f"multilayer=(r@50={readout.multilayer_global_recall_at_50:.3f}, rho={readout.multilayer_global_mean_spearman:.3f}), "
                        f"bare_target_r@50={readout.unconditioned_bare_target_recall_at_50:.3f}"
                    ),
                )
            )
        else:
            gates.append(
                GateResult(
                    gate_id="G3.4_TWO_BRANCH_READOUT_VS_AR",
                    status="VOID",
                    metric_name="n_ar_eval_prompts",
                    measured=0.0,
                    lower_bound=1.0,
                    upper_bound=None,
                    detail="n_ar_eval=0; readout comparison deferred to Stage 1",
                )
            )

    statuses = {g.status for g in gates}
    if "FAIL" in statuses:
        overall = "FAIL"
    elif "VOID" in statuses and is_synthetic:
        overall = "VOID"
    else:
        overall = "PASS"
    return gates, overall


def _run_synthetic_stage0(
    *,
    device: str,
    dtype: torch.dtype,
    out_dir: pathlib.Path,
    seed: int,
) -> Stage0Summary:
    model = build_synthetic_gemma4_e4b(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=12,
        sliding_window=8,
        num_kv_shared_layers=6,
        hidden_size_per_layer_input=16,
        final_logit_softcapping=30.0,
        seed=seed,
        dtype=dtype,
        device=device,
    )
    model.requires_grad_(False)
    gen = torch.Generator(device="cpu").manual_seed(int(seed) + 1)
    input_ids = torch.randint(4, 250, (1, 48), generator=gen).to(device=device)

    # Pick argmax target token so y_val is well away from zero (no 0/0 relative error noise)
    with torch.no_grad():
        init_logits = model(input_ids=input_ids, logits_to_keep=1, use_cache=False).logits[0, -1].float()
        target_tid = int(init_logits.argmax().item())

    euler_tol, fwd_tol = _depth_scaled_euler_tol(dtype, 12)
    euler_ple = verify_ple_euler_conservation(
        model,
        input_ids,
        target_token_id=target_tid,
        readout_pos=-1,
        ple_mode="half_rule",
        attn_mode="freeze_qk",
        tol=euler_tol,
        fwd_tol=fwd_tol,
    )
    euler_stock = verify_ple_euler_conservation(
        model,
        input_ids,
        target_token_id=target_tid,
        readout_pos=-1,
        ple_mode="none",
        attn_mode="freeze_qk",
        tol=euler_tol,
        fwd_tol=fwd_tol,
    )
    kv_records = audit_kv_sharing_boundary(
        model,
        input_ids,
        source_pos=1,
        target_pos=47,
        n_probes=4,
        seed=seed,
        use_ple_relp=True,
    )
    funnel = audit_global_funnel_share(
        model,
        input_ids,
        source_pos=1,
        target_pos=47,
        n_probes=4,
        seed=seed,
        use_ple_relp=True,
        include_ple=True,
    )
    max_shared_cross = max((r.cross_pos_jac_frob for r in kv_records if r.is_kv_shared), default=0.0)

    t0 = time.perf_counter()
    with torch.no_grad():
        logits = model(input_ids=input_ids, logits_to_keep=1, use_cache=False).logits[0, -1, 64:192].float()
    t_ms = (time.perf_counter() - t0) * 1000.0
    spearman_self = _spearman_1d(logits, logits)

    shortcut_rows = [
        ShortcutCounterfactualRow(
            drug_name="SYNTH_DRUG_A",
            swapped_name="SYNTH_DRUG_B",
            dataset="synthetic",
            smiles="CCO",
            top_k=10,
            jaccard_smiles_only_vs_both=1.0,
            jaccard_swapped_name_vs_both=1.0,
            jaccard_neutral_id_vs_both=1.0,
            jaccard_name_only_vs_both=1.0,
            deg_flip_rate_swapped_name=0.0,
            name_to_smiles_relp_ratio_value_only=0.0,
            name_to_smiles_relp_ratio_full_line=0.0,
            ple_relevance_share_l1=float(euler_ple.ple_relevance_share_l1),
            top5_up_both=["G0", "G1", "G2", "G3", "G4"],
            top5_up_smiles_only=["G0", "G1", "G2", "G3", "G4"],
            top5_up_swapped_name=["G0", "G1", "G2", "G3", "G4"],
        )
    ]
    write_jsonl_strict(out_dir / "stage0_shortcut_rows.jsonl", shortcut_rows)

    shortcut_summary = {
        "n_drugs": 1.0,
        "mean_deg_flip_rate_swapped_name": 0.0,
        "mean_jaccard_neutral_id_vs_both": 1.0,
        "mean_jaccard_name_only_vs_both": 1.0,
        "mean_name_to_smiles_relp_ratio_value_only": 0.0,
        "mean_name_to_smiles_relp_ratio_full_line": 0.0,
        "mean_ple_relevance_share_l1": float(euler_ple.ple_relevance_share_l1),
    }
    readout = ReadoutComparisonRecord(
        n_prompts=1,
        sign_slot_top_tokens=[{"token_id": target_tid, "token": f"TOK_{target_tid}", "prob": 1.0}],
        two_branch_l41_mean_spearman=spearman_self,
        two_branch_l41_recall_at_50=1.0,
        multilayer_global_mean_spearman=spearman_self,
        multilayer_global_recall_at_50=1.0,
        unconditioned_bare_target_recall_at_50=1.0,
        two_branch_latency_ms=float(t_ms),
        stage1_autoregressive_latency_ms=float(t_ms),
    )

    layer_types = list(model.config.layer_types)
    kv_shared_start = len(layer_types) - int(model.config.num_kv_shared_layers)
    gates, overall = _evaluate_gates(
        is_synthetic=True,
        dtype=dtype,
        num_layers=len(layer_types),
        euler_ple=euler_ple,
        euler_stock=euler_stock,
        kv_records=kv_records,
        kv_shared_start=kv_shared_start,
        global_funnel_metrics=funnel,
        shortcut_summary=shortcut_summary,
        readout=readout,
    )

    summary = Stage0Summary(
        schema_version=SCHEMA_VERSION,
        created_utc=utc_iso(),
        model_id="synthetic/mini-gemma4-e4b",
        is_synthetic=True,
        device=str(device),
        dtype=str(dtype).replace("torch.", ""),
        num_layers=len(layer_types),
        num_global_layers=len(select_global_layer_indices(layer_types)),
        kv_shared_start=kv_shared_start,
        sliding_window=int(model.config.sliding_window),
        prompt_token_len=int(input_ids.shape[1]),
        n_gene_vocab_tokens=128,
        euler_ple_half_rule=euler_ple,
        euler_stock_relp_no_ple=euler_stock,
        kv_boundary_layers=kv_records,
        global_funnel_metrics=funnel,
        kv_shared_max_cross_pos_frob=float(max_shared_cross),
        shortcut_summary=shortcut_summary,
        readout_comparison=readout,
        gates=gates,
        overall_verdict=overall,
    )
    atomic_write_json(out_dir / "stage0_summary.json", summary)
    return summary


def _run_real_cellgemma_stage0(
    *,
    model_id: str,
    device: str,
    dtype: torch.dtype,
    out_dir: pathlib.Path,
    n_drugs: int,
    n_ar_eval: int,
    seed: int,
    resume: bool,
    fp32_euler_anchor: bool,
) -> Stage0Summary:
    """Run live Stage-0 killer diagnostics on `google/cellgemma-e4b` (cloud GPU only)."""
    from huggingface_hub import hf_hub_download
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if device == "cpu":
        raise RuntimeError(
            "Refusing to run 15.46 GB google/cellgemma-e4b on laptop CPU. "
            "Use --dryrun-synthetic locally, or run on Colab Ultra / AWS GPU."
        )
    if n_drugs < 2:
        raise ValueError(f"n_drugs must be >= 2 for distinct swapped-name pairs, got {n_drugs}")

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype).to(device).eval()
    model.requires_grad_(False)

    # 1. Official Tahoe A549 control + official unsigned Mean Global prediction (engine.py:650-681)
    ctrl_path = hf_hub_download(repo_id=model_id, filename="controls_sample.json")
    ctrl_data = json.loads(pathlib.Path(ctrl_path).read_text(encoding="utf-8"))
    tahoe_block = ctrl_data["tahoe"]
    genes_tahoe = [g.upper() for g in tahoe_block["genes"]]
    a549_cell = tahoe_block["cells"][0]
    source_sentence = str(a549_cell["prompt_sentence"])
    ctrl_expr = np.asarray(a549_cell["expression"], dtype=np.float32)

    mean_delta_path = hf_hub_download(repo_id=model_id, filename="decoders/tahoe/mean_delta_global.json")
    raw_deltas = json.loads(pathlib.Path(mean_delta_path).read_text(encoding="utf-8"))
    mean_deltas = {k.upper(): float(v) for k, v in raw_deltas.items()}
    mean_vec = np.asarray([mean_deltas.get(g, 0.0) for g in genes_tahoe], dtype=np.float32)
    baseline = np.maximum(0.0, ctrl_expr + mean_vec)
    top_base_idx = [i for i in np.argsort(baseline)[::-1] if baseline[i] > 0.0][:1000]
    mean_global_sentence = " ".join(genes_tahoe[i] for i in top_base_idx)

    # 2. Complete 19,881 canonical HGNC gene vocabulary from kg_sentences.json (incl. 160 base-vocab genes)
    kg_path = hf_hub_download(repo_id=model_id, filename="kg_sentences.json")
    kg_dict = json.loads(pathlib.Path(kg_path).read_text(encoding="utf-8"))
    vocab = tokenizer.get_vocab()
    gene_tokens: list[tuple[int, str]] = []
    seen_tids: set[int] = set()
    for sym in sorted(kg_dict.keys()):
        g = sym.upper()
        tid = vocab.get(g)
        if tid is not None and tid not in seen_tids:
            seen_tids.add(int(tid))
            gene_tokens.append((int(tid), g))
    if len(gene_tokens) < 19000:
        raise RuntimeError(f"Expected ~19,881 canonical gene tokens, found only {len(gene_tokens)}")
    gene_tokens.sort()
    gene_ids = torch.tensor([tid for tid, _ in gene_tokens], device=device, dtype=torch.long)
    id_to_gene = {tid: tok for tid, tok in gene_tokens}
    valid_gene_set = set(id_to_gene.values())

    # Resolve official sign tokens (`+` / `-` bare vs space-prefixed) and `<turn|>` EOT
    plus_id = int(tokenizer.convert_tokens_to_ids("+"))
    minus_id = int(tokenizer.convert_tokens_to_ids("-"))
    eot_id = int(tokenizer.convert_tokens_to_ids("<turn|>"))
    eos_ids = [tid for tid in (tokenizer.eos_token_id, eot_id) if tid is not None and tid >= 0]

    # 3. Anchor prompt (Panobinostat / Rapamycin) for sign-slot verification, G3.1, and G3.2
    anchor_drug = TAHOE_VERIFIED_DRUGS[3]  # Rapamycin
    anchor_prompt = _build_cellgemma_drug_prompt(
        drug_name=anchor_drug["canonical"],
        smiles=anchor_drug["smiles"],
        concentration="0.5 uM",
        source_sentence=source_sentence,
        mean_global_sentence=mean_global_sentence,
        wrap_turn=True,
    )
    anchor_ids = tokenizer(anchor_prompt, return_tensors="pt", add_special_tokens=False)["input_ids"].to(device)
    smi_line = f"Drug SMILES: {anchor_drug['smiles']}"
    smi_line_s, _ = _locate_substring_token_span(tokenizer, anchor_prompt, smi_line)
    smi_val_s, smi_val_e = _locate_substring_token_span(
        tokenizer, anchor_prompt, anchor_drug["smiles"], search_start=anchor_prompt.find(smi_line)
    )

    # Verify top-10 next tokens right after `<|turn>model\n` (confirming sign slot!)
    with torch.no_grad():
        sign_logits = model(input_ids=anchor_ids, logits_to_keep=1, use_cache=False).logits[0, -1].float()
        sign_probs = torch.softmax(sign_logits, dim=-1)
        top_sign_vals, top_sign_ids = torch.topk(sign_probs, k=10)
        sign_slot_top_tokens = [
            {
                "token_id": int(tid.item()),
                "token": tokenizer.convert_ids_to_tokens(int(tid.item())),
                "prob": float(p.item()),
            }
            for p, tid in zip(top_sign_vals, top_sign_ids)
        ]

    # Append `+` token so G3.1 Euler test targets a real in-grammar `+GENE` logit!
    plus_tensor = torch.tensor([[plus_id]], device=device, dtype=torch.long)
    anchor_plus_ids = torch.cat([anchor_ids, plus_tensor], dim=1)

    cfg_hash = hashlib.sha256(
        f"{model_id}|{dtype}|{seed}|{anchor_ids.shape[1]}|{fp32_euler_anchor}".encode()
    ).hexdigest()[:16]
    ckpt1 = out_dir / "stage0_euler_kv.done.json"

    num_layers = len(model.config.layer_types)
    if resume and ckpt1.exists():
        c1 = json.loads(ckpt1.read_text(encoding="utf-8"))
        if c1.get("cfg_hash") == cfg_hash:
            euler_ple = EulerVerificationRecord(**c1["euler_ple"])
            euler_stock = EulerVerificationRecord(**c1["euler_stock"])
            kv_records = [KVBoundaryLayerRecord(**r) for r in c1["kv_records"]]
            funnel = dict(c1["funnel"])
        else:
            c1 = None
    else:
        c1 = None

    if c1 is None:
        with torch.no_grad():
            up_logits = model(input_ids=anchor_plus_ids, logits_to_keep=1, use_cache=False).logits[0, -1, gene_ids]
            top_gene_tid = int(gene_ids[int(up_logits.argmax().item())].item())

        # Optional fp32 1-prompt anchor (exact <1e-4 conservation) if GPU has >= 70 GB VRAM
        euler_dtype = dtype
        if fp32_euler_anchor and dtype != torch.float32:
            model_fp32 = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float32).to(device).eval()
            model_fp32.requires_grad_(False)
            etol_32, ftol_32 = _depth_scaled_euler_tol(torch.float32, num_layers)
            euler_ple = verify_ple_euler_conservation(
                model_fp32,
                anchor_plus_ids,
                target_token_id=top_gene_tid,
                readout_pos=-1,
                ple_mode="half_rule",
                attn_mode="freeze_qk",
                tol=etol_32,
                fwd_tol=ftol_32,
            )
            euler_stock = verify_ple_euler_conservation(
                model_fp32,
                anchor_plus_ids,
                target_token_id=top_gene_tid,
                readout_pos=-1,
                ple_mode="none",
                attn_mode="freeze_qk",
                tol=etol_32,
                fwd_tol=ftol_32,
            )
            del model_fp32
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            euler_dtype = torch.float32
        else:
            etol, ftol = _depth_scaled_euler_tol(dtype, num_layers)
            euler_ple = verify_ple_euler_conservation(
                model,
                anchor_plus_ids,
                target_token_id=top_gene_tid,
                readout_pos=-1,
                ple_mode="half_rule",
                attn_mode="freeze_qk",
                tol=etol,
                fwd_tol=ftol,
            )
            euler_stock = verify_ple_euler_conservation(
                model,
                anchor_plus_ids,
                target_token_id=top_gene_tid,
                readout_pos=-1,
                ple_mode="none",
                attn_mode="freeze_qk",
                tol=etol,
                fwd_tol=ftol,
            )

        kv_records = audit_kv_sharing_boundary(
            model,
            anchor_plus_ids,
            source_pos=smi_val_s,
            target_pos=int(anchor_plus_ids.shape[1]) - 1,
            n_probes=4,
            seed=seed,
            use_ple_relp=True,
        )
        funnel = audit_global_funnel_share(
            model,
            anchor_plus_ids,
            source_pos=(smi_val_s, smi_val_e),
            target_pos=int(anchor_plus_ids.shape[1]) - 1,
            n_probes=4,
            seed=seed,
            use_ple_relp=True,
            include_ple=True,
        )
        atomic_write_json(
            ckpt1,
            {
                "cfg_hash": cfg_hash,
                "euler_dtype": str(euler_dtype).replace("torch.", ""),
                "euler_ple": dataclasses.asdict(euler_ple),
                "euler_stock": dataclasses.asdict(euler_stock),
                "kv_records": [dataclasses.asdict(r) for r in kv_records],
                "funnel": funnel,
            },
        )
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    max_shared_cross = max((r.cross_pos_jac_frob for r in kv_records if r.is_kv_shared), default=0.0)

    # Helper: two-branch sign-conditioned gene readout (`prompt + [+]`, `prompt + [-]`)
    minus_tensor = torch.tensor([[minus_id]], device=device, dtype=torch.long)

    def _two_branch_gene_scores(prompt_str: str, k: int = 50) -> dict[str, Any]:
        ids = tokenizer(prompt_str, return_tensors="pt", add_special_tokens=False)["input_ids"].to(device)
        t0 = time.perf_counter()
        with torch.no_grad():
            bare_logits = model(input_ids=ids, logits_to_keep=1, use_cache=False).logits[0, -1].float()
            logp_sign = torch.log_softmax(bare_logits, dim=-1)
            lp_plus = float(logp_sign[plus_id].item())
            lp_minus = float(logp_sign[minus_id].item())

            ids_up = torch.cat([ids, plus_tensor], dim=1)
            ids_dn = torch.cat([ids, minus_tensor], dim=1)
            out_up = model(input_ids=ids_up, logits_to_keep=1, use_cache=False).logits[0, -1, gene_ids].float()
            out_dn = model(input_ids=ids_dn, logits_to_keep=1, use_cache=False).logits[0, -1, gene_ids].float()
            signed = (lp_plus + torch.log_softmax(out_up, dim=-1)) - (
                lp_minus + torch.log_softmax(out_dn, dim=-1)
            )
        ms = (time.perf_counter() - t0) * 1000.0
        top_up_idx = torch.topk(out_up, k=k).indices.tolist()
        top_abs_idx = torch.topk(signed.abs(), k=k).indices.tolist()
        top_bare_idx = torch.topk(bare_logits[gene_ids], k=k).indices.tolist()
        return {
            "ids": ids,
            "ids_up": ids_up,
            "up_logits": out_up,
            "signed_scores": signed,
            "top_up": [id_to_gene[int(gene_ids[j].item())] for j in top_up_idx],
            "top_abs_signed": [id_to_gene[int(gene_ids[j].item())] for j in top_abs_idx],
            "top_bare": [id_to_gene[int(gene_ids[j].item())] for j in top_bare_idx],
            "ms": ms,
        }

    # 4. Stage checkpoint 2: G3.3 5-way Name-vs-SMILES counterfactuals on Tahoe-verified drugs (incremental resume)
    drug_pool = list(TAHOE_VERIFIED_DRUGS[: int(n_drugs)])
    swap_names = [d["canonical"] for d in drug_pool]
    rows_path = out_dir / "stage0_shortcut_rows.jsonl"
    existing_by_drug: dict[str, ShortcutCounterfactualRow] = {}
    if resume and rows_path.exists():
        for raw_r in read_jsonl_strict(rows_path):
            existing_by_drug[str(raw_r["drug_name"])] = ShortcutCounterfactualRow(**raw_r)

    shortcut_rows: list[ShortcutCounterfactualRow] = []
    for idx, info in enumerate(drug_pool):
        dname = str(info["canonical"])
        if dname in existing_by_drug:
            shortcut_rows.append(existing_by_drug[dname])
            continue

        smi = str(info["smiles"])
        swapped_name = swap_names[(idx + 1) % len(swap_names)]
        p_both = _build_cellgemma_drug_prompt(
            drug_name=dname, smiles=smi, concentration="0.5 uM",
            source_sentence=source_sentence, mean_global_sentence=mean_global_sentence,
        )
        p_smi = _build_cellgemma_drug_prompt(
            drug_name=None, smiles=smi, concentration="0.5 uM",
            source_sentence=source_sentence, mean_global_sentence=mean_global_sentence,
        )
        p_swap = _build_cellgemma_drug_prompt(
            drug_name=swapped_name, smiles=smi, concentration="0.5 uM",
            source_sentence=source_sentence, mean_global_sentence=mean_global_sentence,
        )
        p_neutral = _build_cellgemma_drug_prompt(
            drug_name=NEUTRAL_DRUG_ID_CONTROL, smiles=smi, concentration="0.5 uM",
            source_sentence=source_sentence, mean_global_sentence=mean_global_sentence,
        )
        p_name_only = _build_cellgemma_drug_prompt(
            drug_name=dname, smiles=None, concentration="0.5 uM",
            source_sentence=source_sentence, mean_global_sentence=mean_global_sentence,
        )

        res_both = _two_branch_gene_scores(p_both, k=50)
        res_smi = _two_branch_gene_scores(p_smi, k=50)
        res_swap = _two_branch_gene_scores(p_swap, k=50)
        res_neut = _two_branch_gene_scores(p_neutral, k=50)
        res_nonly = _two_branch_gene_scores(p_name_only, k=50)

        # Value-only vs full-line PLE-RelP attribution on top predicted `+GENE`
        ids_up = res_both["ids_up"]
        name_line = f"Drug name: {dname}"
        smi_line = f"Drug SMILES: {smi}"
        nl_s, nl_e = _locate_substring_token_span(tokenizer, p_both, name_line)
        nv_s, nv_e = _locate_substring_token_span(tokenizer, p_both, dname, search_start=p_both.find(name_line))
        sl_s, sl_e = _locate_substring_token_span(tokenizer, p_both, smi_line)
        sv_s, sv_e = _locate_substring_token_span(tokenizer, p_both, smi, search_start=p_both.find(smi_line))

        top_up_tid = int(gene_ids[int(res_both["up_logits"].argmax().item())].item())
        h0_l, ptok_l = prepare_gemma4_ple_leaves(model, ids_up)
        with ple_relp_context(model, attn_mode="freeze_qk", ple_mode="half_rule"):
            with torch.enable_grad():
                out_b = model(
                    inputs_embeds=h0_l,
                    per_layer_inputs=ptok_l,
                    logits_to_keep=1,
                    use_cache=False,
                )
                y_b = out_b.logits[0, -1, top_up_tid]
                targets = [h0_l] + ([ptok_l] if ptok_l is not None else [])
                grads = torch.autograd.grad(y_b, targets, allow_unused=True)

        g_h0 = grads[0]
        g_ptok = grads[1] if ptok_l is not None else None
        tok_l1_res = (
            (h0_l.detach().float() * g_h0.detach().float()).sum(dim=-1).abs()[0]
            if g_h0 is not None
            else torch.zeros(ids_up.shape[1], device=device)
        )
        tok_l1_ple = (
            (ptok_l.detach().float() * g_ptok.detach().float()).sum(dim=-1).abs().sum(dim=-1)[0]
            if (ptok_l is not None and g_ptok is not None)
            else torch.zeros_like(tok_l1_res)
        )
        tok_l1 = tok_l1_res + tok_l1_ple
        ple_share = compute_uncancelled_ple_share(h0_l, g_h0, ptok_l, g_ptok)

        val_ratio = float(tok_l1[nv_s:nv_e].sum().item()) / max(float(tok_l1[sv_s:sv_e].sum().item()), 1e-12)
        line_ratio = float(tok_l1[nl_s:nl_e].sum().item()) / max(float(tok_l1[sl_s:sl_e].sum().item()), 1e-12)

        j_smi = _jaccard_set(res_both["top_abs_signed"], res_smi["top_abs_signed"])
        j_swap = _jaccard_set(res_both["top_abs_signed"], res_swap["top_abs_signed"])
        j_neut = _jaccard_set(res_both["top_abs_signed"], res_neut["top_abs_signed"])
        j_nonly = _jaccard_set(res_both["top_abs_signed"], res_nonly["top_abs_signed"])

        row = ShortcutCounterfactualRow(
            drug_name=dname,
            swapped_name=swapped_name,
            dataset=str(info["dataset"]),
            smiles=smi,
            top_k=50,
            jaccard_smiles_only_vs_both=j_smi,
            jaccard_swapped_name_vs_both=j_swap,
            jaccard_neutral_id_vs_both=j_neut,
            jaccard_name_only_vs_both=j_nonly,
            deg_flip_rate_swapped_name=1.0 - j_swap,
            name_to_smiles_relp_ratio_value_only=val_ratio,
            name_to_smiles_relp_ratio_full_line=line_ratio,
            ple_relevance_share_l1=ple_share,
            top5_up_both=res_both["top_up"][:5],
            top5_up_smiles_only=res_smi["top_up"][:5],
            top5_up_swapped_name=res_swap["top_up"][:5],
        )
        shortcut_rows.append(row)
        write_jsonl_strict(rows_path, shortcut_rows)

        # Explicit VRAM cleanup between drugs
        del out_b, y_b, grads, g_h0, g_ptok, h0_l, ptok_l, res_both, res_smi, res_swap, res_neut, res_nonly
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    n_sc = max(len(shortcut_rows), 1)
    shortcut_summary = {
        "n_drugs": float(len(shortcut_rows)),
        "mean_deg_flip_rate_swapped_name": sum(r.deg_flip_rate_swapped_name for r in shortcut_rows) / n_sc,
        "mean_jaccard_neutral_id_vs_both": sum(r.jaccard_neutral_id_vs_both for r in shortcut_rows) / n_sc,
        "mean_jaccard_name_only_vs_both": sum(r.jaccard_name_only_vs_both for r in shortcut_rows) / n_sc,
        "mean_name_to_smiles_relp_ratio_value_only": sum(
            r.name_to_smiles_relp_ratio_value_only for r in shortcut_rows
        ) / n_sc,
        "mean_name_to_smiles_relp_ratio_full_line": sum(
            r.name_to_smiles_relp_ratio_full_line for r in shortcut_rows
        ) / n_sc,
        "mean_ple_relevance_share_l1": sum(r.ple_relevance_share_l1 for r in shortcut_rows) / n_sc,
    }

    # 5. Stage checkpoint 3: Real G3.4 readout vs Stage-1 autoregressive DEGs on `n_ar_eval` Tahoe drugs
    ar_rhos_l41: list[float] = []
    ar_rec50_l41: list[float] = []
    ar_rhos_ml: list[float] = []
    ar_rec50_ml: list[float] = []
    ar_rec50_bare: list[float] = []
    ms_2b_list: list[float] = []
    ms_ar_list: list[float] = []

    gene_to_idx = {g: i for i, (_, g) in enumerate(gene_tokens)}
    read_layers = [
        layer_idx for layer_idx in select_global_layer_indices(model.config.layer_types) if layer_idx >= 23
    ]
    wu_genes = model.lm_head.weight[gene_ids].detach().float()  # [G, d]
    final_norm = model.model.norm

    for info in drug_pool[: int(n_ar_eval)]:
        p_both = _build_cellgemma_drug_prompt(
            drug_name=str(info["canonical"]),
            smiles=str(info["smiles"]),
            concentration="0.5 uM",
            source_sentence=source_sentence,
            mean_global_sentence=mean_global_sentence,
        )
        res_2b = _two_branch_gene_scores(p_both, k=50)
        ms_2b_list.append(res_2b["ms"])

        # Multi-layer global logit-lens blend across layers >= 23 (pre-softcap)
        ids_up = torch.cat([res_2b["ids"], plus_tensor], dim=1)
        ids_dn = torch.cat([res_2b["ids"], minus_tensor], dim=1)
        with torch.no_grad():
            hs_up = model.model(input_ids=ids_up, output_hidden_states=True, use_cache=False).hidden_states
            hs_dn = model.model(input_ids=ids_dn, output_hidden_states=True, use_cache=False).hidden_states
            ml_signed = torch.zeros(len(gene_tokens), device=device, dtype=torch.float32)
            for l_idx in read_layers:
                hu = final_norm(hs_up[l_idx + 1][0, -1]).float()
                hd = final_norm(hs_dn[l_idx + 1][0, -1]).float()
                lu = torch.log_softmax(wu_genes @ hu, dim=-1)
                ld = torch.log_softmax(wu_genes @ hd, dim=-1)
                ml_signed = ml_signed + (lu - ld)
            ml_signed = ml_signed / float(max(len(read_layers), 1))
            top_ml = [id_to_gene[int(gene_ids[j].item())] for j in torch.topk(ml_signed.abs(), k=50).indices.tolist()]

            t_ar0 = time.perf_counter()
            gen_out = model.generate(
                input_ids=res_2b["ids"],
                max_new_tokens=256,
                do_sample=False,
                eos_token_id=eos_ids,
                pad_token_id=tokenizer.pad_token_id or 0,
            )
            ms_ar = (time.perf_counter() - t_ar0) * 1000.0
        ms_ar_list.append(ms_ar)

        gen_text = tokenizer.decode(gen_out[0, res_2b["ids"].shape[1]:], skip_special_tokens=True)
        ar_up, ar_dn, ar_score_map = _parse_signed_deg_sequence(gen_text, valid_gene_set)
        ar_top50 = set((ar_up[:25] + ar_dn[:25])[:50])
        if ar_top50:
            ar_rec50_l41.append(len(set(res_2b["top_abs_signed"]) & ar_top50) / float(len(ar_top50)))
            ar_rec50_ml.append(len(set(top_ml) & ar_top50) / float(len(ar_top50)))
            ar_rec50_bare.append(len(set(res_2b["top_bare"]) & ar_top50) / float(len(ar_top50)))
            ar_idx = torch.tensor([gene_to_idx[g] for g in ar_score_map], device=device, dtype=torch.long)
            ar_vec = torch.tensor([ar_score_map[g] for g in ar_score_map], device=device, dtype=torch.float32)
            ar_rhos_l41.append(_spearman_1d(res_2b["signed_scores"][ar_idx], ar_vec))
            ar_rhos_ml.append(_spearman_1d(ml_signed[ar_idx], ar_vec))

        del hs_up, hs_dn, gen_out
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    n_eval = len(ar_rec50_l41)
    readout = ReadoutComparisonRecord(
        n_prompts=n_eval,
        sign_slot_top_tokens=sign_slot_top_tokens,
        two_branch_l41_mean_spearman=float(np.mean(ar_rhos_l41)) if n_eval else 0.0,
        two_branch_l41_recall_at_50=float(np.mean(ar_rec50_l41)) if n_eval else 0.0,
        multilayer_global_mean_spearman=float(np.mean(ar_rhos_ml)) if n_eval else 0.0,
        multilayer_global_recall_at_50=float(np.mean(ar_rec50_ml)) if n_eval else 0.0,
        unconditioned_bare_target_recall_at_50=float(np.mean(ar_rec50_bare)) if n_eval else 0.0,
        two_branch_latency_ms=float(np.mean(ms_2b_list)) if ms_2b_list else 0.0,
        stage1_autoregressive_latency_ms=float(np.mean(ms_ar_list)) if ms_ar_list else 0.0,
    )

    layer_types = list(model.config.layer_types)
    kv_shared_start = len(layer_types) - int(model.config.num_kv_shared_layers)
    gate_dtype = torch.float32 if euler_ple.dtype == "float32" else dtype
    gates, overall = _evaluate_gates(
        is_synthetic=False,
        dtype=gate_dtype,
        num_layers=len(layer_types),
        euler_ple=euler_ple,
        euler_stock=euler_stock,
        kv_records=kv_records,
        kv_shared_start=kv_shared_start,
        global_funnel_metrics=funnel,
        shortcut_summary=shortcut_summary,
        readout=readout,
    )

    summary = Stage0Summary(
        schema_version=SCHEMA_VERSION,
        created_utc=utc_iso(),
        model_id=model_id,
        is_synthetic=False,
        device=str(device),
        dtype=str(dtype).replace("torch.", ""),
        num_layers=len(layer_types),
        num_global_layers=len(select_global_layer_indices(layer_types)),
        kv_shared_start=kv_shared_start,
        sliding_window=int(model.config.sliding_window),
        prompt_token_len=int(anchor_ids.shape[1]),
        n_gene_vocab_tokens=len(gene_tokens),
        euler_ple_half_rule=euler_ple,
        euler_stock_relp_no_ple=euler_stock,
        kv_boundary_layers=kv_records,
        global_funnel_metrics=funnel,
        kv_shared_max_cross_pos_frob=float(max_shared_cross),
        shortcut_summary=shortcut_summary,
        readout_comparison=readout,
        gates=gates,
        overall_verdict=overall,
    )
    atomic_write_json(out_dir / "stage0_summary.json", summary)
    return summary


def main() -> None:
    configure_blas_threads(8)
    parser = argparse.ArgumentParser(description="CW1 Stage-0 Killer Diagnostic Runner.")
    parser.add_argument("--dryrun-synthetic", action="store_true", help="Run real mini Gemma4ForCausalLM dryrun")
    parser.add_argument("--model-id", type=str, default="google/cellgemma-e4b")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--dtype", type=str, default="float32")
    parser.add_argument("--n-drugs", type=int, default=16)
    parser.add_argument("--n-ar-eval", type=int, default=4)
    parser.add_argument("--fp32-euler-anchor", action="store_true", help="Run 1-prompt G3.1 Euler check in fp32")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--out-dir", type=pathlib.Path, required=True)
    args = parser.parse_args()

    dtype = _parse_dtype(args.dtype)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.dryrun_synthetic:
        summary = _run_synthetic_stage0(
            device=args.device,
            dtype=dtype,
            out_dir=args.out_dir,
            seed=args.seed,
        )
    else:
        summary = _run_real_cellgemma_stage0(
            model_id=args.model_id,
            device=args.device,
            dtype=dtype,
            out_dir=args.out_dir,
            n_drugs=args.n_drugs,
            n_ar_eval=args.n_ar_eval,
            seed=args.seed,
            resume=args.resume,
            fp32_euler_anchor=args.fp32_euler_anchor,
        )

    funnel_share = summary.global_funnel_metrics.get("global_funnel_energy_share", 0.0)
    print(
        f"[CW1 Stage-0] verdict={summary.overall_verdict} "
        f"ple_euler_rel_err={summary.euler_ple_half_rule.rel_err:.3e} "
        f"stock_rel_err={summary.euler_stock_relp_no_ple.rel_err:.3e} "
        f"kv_shared_max_cross={summary.kv_shared_max_cross_pos_frob:.3e} "
        f"global_funnel_share={funnel_share:.3f}"
    )
    if summary.overall_verdict == "FAIL":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
