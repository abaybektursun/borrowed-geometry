"""End-to-end CellGemma Chemistry Benchmark (`CB1`) GPU Runner (`google/cellgemma-e4b`).

Evaluates `google/cellgemma-e4b` zero-shot on the OpenProblems 2023 NeurIPS primary human PBMC
dataset (144 small-molecule compounds, absent from CellGemma's 10 training datasets) across all
five pre-registered hypotheses (`H_CB1`..`H_CB5`) frozen in `SPEC.md`:

  - Stage A (`H_CB1`): All 144 compounds x PBMC cell types (`NK cells`, `Myeloid cells`,
    `T cells CD4+`, `T cells CD8+`, plus `B cells` & `T regulatory cells`), stratified by exact
    RDKit 14-char InChIKey overlap (`Tahoe-100M`, `SciPlex3`, `L1000`), benchmarked against
    5-fold InChIKey-grouped OOF `Mean-Shift`, `Morgan-ECFP4 Ridge`, `Morgan-ECFP4 Tanimoto k-NN`,
    zero-shot official `tahoe`/`parse` `ExpressionDecoder`, calibrated CellGemma readout, hybrid
    ensemble, and `n >= 24` official Stage-1 AR (`T=0.7` x 3 seeds + greedy) validation.
  - Stage B (`H_CB2`): 4-way Name-vs-SMILES counterfactuals (`Both`, `Neutral-ID + SMILES`,
    `Name-only`, `Swapped-Name`) across `n >= 40` stratified OP3 compounds.
  - Stage C (`H_CB3`): Real wet-lab OP3 Matched Molecular Pairs / activity cliffs (`Tanimoto >= 0.45`),
    canonical RDKit warhead knockouts vs peripheral spectator edits (`n >= 12`), and `@` vs `@@`
    chiral stereoisomer inversions (`n >= 6`) where 2D ECFP4 is blind.
  - Stage D (`H_CB4`): `fp32` PLE-RelP Euler conservation anchor (`rel_err < 1e-5`) on an OP3 PBMC
    prompt, exact BPE-to-RDKit atom & SMARTS functional-group attribution (`n >= 16` diverse active
    OP3 drugs), `L5/L11/L17/L23` `v_proj` global binding profile, and strict length-matched canonical
    RDKit causal faithfulness ablation.
  - Stage E (`H_CB5`): `conserved / cancer_cycle` pathway ratio and `L23` activation norm across
    all 144 OP3 compounds vs Tahoe A549, Parse PBMC cytokines, and CW1 OOD peptide negative controls.

Supports `--dryrun-synthetic --device {cpu,cuda} --dtype {float32,bfloat16}` for Gate-2 / Gate-2.5
verification on a real mini `Gemma4ForCausalLM`, and `--resume` atomic checkpointing on Colab GPU.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import pathlib
import time
from typing import Any, Sequence

import numpy as np
import torch

from studies.cellgemma_chembench.data_openproblems import (
    CORE_PBMC_CELL_TYPES,
    OpenProblemsPBMCBundle,
    compute_auroc,
    compute_benchmark_metrics,
    compute_tanimoto_matrix,
    export_mol_2d_graph,
    extract_high_tanimoto_pairs,
    load_openproblems_pbmc_bundle,
    make_inchikey_group_folds,
    paired_wilcoxon_and_bootstrap,
    predict_cellgemma_calibrated_oof,
    predict_hybrid_ensemble_oof,
    predict_mean_shift_oof,
    predict_morgan_ridge_oof,
    predict_tanimoto_knn_oof,
    rowwise_pearson,
    rowwise_rmse,
    rowwise_sign_accuracy,
    rowwise_spearman,
    rowwise_top_k_recall,
    spearman_1d,
)
from studies.cellgemma_chembench.smiles_substructure_map import (
    align_bpe_tokens_to_smiles_atoms,
    generate_causal_relp_ablation_pair,
    generate_chiral_inversion_smiles,
    generate_warhead_and_spectator_edits,
    match_smarts_functional_groups,
)
from studies.cellgemma_workspace.ple_relp import (
    _get_text_backbone,
    build_synthetic_gemma4_e4b,
    compute_uncancelled_ple_share,
    ple_relp_context,
    prepare_gemma4_ple_leaves,
    verify_ple_euler_conservation,
)
from studies.cellgemma_workspace.run_stage0_diagnostic import (
    NEUTRAL_DRUG_ID_CONTROL,
    _build_cellgemma_drug_prompt,
    _jaccard_set,
    _parse_dtype,
    _parse_signed_deg_sequence,
)
from studies.cellgemma_workspace.run_stage1_forced_jlens import (
    build_perturbation_prompt,
    compute_centered_signed_gene_scores,
    format_cytokine_perturbation_text,
    format_top_genes_sentence,
)
from studies.cellgemma_workspace.run_stage2_jdecode_bio import (
    CONSERVED_PATHWAY_GENE_SETS,
    HALLMARK_CANCER_CYCLE_GENES,
    MODE_B_OOD_PEPTIDE_NAMES,
    OfficialExpressionDecoder,
    _reconstruct_from_ranked_degs,
    _select_disjoint_up_down_indices,
)
from studies.cellgemma_workspace.personal_profile import MODE_A_PARSE_LIGANDS, TAHOE_VERIFIED_DRUGS
from studies.cellgemma_workspace.schema import (
    atomic_write_json,
    utc_iso,
    write_jsonl_strict,
)
from studies.keygraft.lib.v4_utils import configure_blas_threads

CHEMBENCH_SCHEMA_VERSION = "cb1_v1.0"


# ---------------------------------------------------------------------------
# Helpers: Clean JSON Sanitization, Pathway Ratios, Official Decoder Loading
# ---------------------------------------------------------------------------


def _safe_float(v: Any, default: float = 0.0) -> float:
    f = float(v)
    return f if math.isfinite(f) else float(default)


def _compute_pathway_ratio_from_signed(
    signed_scores: np.ndarray,
    gene_to_idx: dict[str, int],
) -> dict[str, float]:
    """Compute CW1 `conserved_to_cancer_cycle_ratio` from centered signed gene scores."""
    abs_s = np.abs(np.asarray(signed_scores, dtype=np.float64))
    cc_idx = [gene_to_idx[g] for g in HALLMARK_CANCER_CYCLE_GENES if g in gene_to_idx]
    cc_mean = float(abs_s[cc_idx].mean()) if cc_idx else 1e-6

    conserved_union: set[int] = set()
    per_path: dict[str, float] = {}
    for pname, genes in CONSERVED_PATHWAY_GENE_SETS.items():
        g_idx = [gene_to_idx[g] for g in genes if g in gene_to_idx]
        conserved_union.update(g_idx)
        per_path[pname] = float(abs_s[g_idx].mean()) if g_idx else 0.0

    cons_mean = float(abs_s[sorted(conserved_union)].mean()) if conserved_union else 0.0
    ratio = cons_mean / max(cc_mean, 1e-6)
    return {
        "conserved_mean_abs": cons_mean,
        "cancer_cycle_mean_abs": cc_mean,
        "conserved_to_cancer_cycle_ratio": ratio,
        **{f"pathway_{k}": v for k, v in per_path.items()},
    }


def _load_official_decoder_and_means(
    model_id: str,
    dataset: str,
    device: str,
) -> tuple[OfficialExpressionDecoder, dict[str, float]]:
    from huggingface_hub import hf_hub_download
    import safetensors.torch

    cfg_path = hf_hub_download(repo_id=model_id, filename=f"decoders/{dataset}/config.json")
    cfg = json.loads(pathlib.Path(cfg_path).read_text(encoding="utf-8"))
    dec = OfficialExpressionDecoder(
        input_dim=int(cfg["input_dim"]),
        hidden_dims=list(cfg["hidden_dims"]),
    )
    w_path = hf_hub_download(repo_id=model_id, filename=f"decoders/{dataset}/model.safetensors")
    dec.load_state_dict(safetensors.torch.load_file(w_path))
    dec = dec.to(device=device, dtype=torch.float32).eval()

    md_path = hf_hub_download(repo_id=model_id, filename=f"decoders/{dataset}/mean_delta_global.json")
    raw_md = json.loads(pathlib.Path(md_path).read_text(encoding="utf-8"))
    mean_deltas = {str(k).upper(): float(v) for k, v in raw_md.items()}
    return dec, mean_deltas


def _two_branch_forward_with_l23(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    plus_id: int,
    minus_id: int,
    gene_ids: torch.Tensor,
    l23_idx: int,
) -> dict[str, Any]:
    """Run batched `[ids+plus, ids+minus]` single-pass readout capturing `L23` `+`-slot norm."""
    device = input_ids.device
    backbone = _get_text_backbone(model)
    l23_box: list[torch.Tensor] = []

    def _l23_hook(_mod: torch.nn.Module, _inp: tuple[Any, ...], out: Any) -> None:
        h = out[0] if isinstance(out, tuple) else out
        # Row 0 is the `+` branch; capture last-token hidden state norm in fp32
        l23_box.append(h[0, -1].detach().float())

    handle = backbone.layers[l23_idx].register_forward_hook(_l23_hook)
    try:
        plus_t = torch.tensor([[plus_id]], device=device, dtype=torch.long)
        minus_t = torch.tensor([[minus_id]], device=device, dtype=torch.long)
        batch_ids = torch.cat(
            [torch.cat([input_ids, plus_t], dim=1), torch.cat([input_ids, minus_t], dim=1)],
            dim=0,
        )
        t0 = time.perf_counter()
        with torch.no_grad():
            logits = model(input_ids=batch_ids, logits_to_keep=1, use_cache=False).logits[:, -1, gene_ids].float()
        ms = (time.perf_counter() - t0) * 1000.0
    finally:
        handle.remove()

    up_logits = logits[0]
    dn_logits = logits[1]
    signed = compute_centered_signed_gene_scores(up_logits, dn_logits)
    l23_norm = float(torch.linalg.norm(l23_box[0]).item()) if l23_box else 0.0
    return {
        "up_logits": up_logits,
        "dn_logits": dn_logits,
        "signed_scores": signed,
        "l23_norm": l23_norm,
        "ms": ms,
    }


def _reconstruct_zero_shot_lfc_from_two_branch(
    up_logits: torch.Tensor,
    dn_logits: torch.Tensor,
    signed_scores: torch.Tensor,
    ctrl_expr_cg: np.ndarray,
    mean_vec_cg: np.ndarray,
    decoder: OfficialExpressionDecoder,
    device: str,
    *,
    k_per_sign: int = 250,
) -> np.ndarray:
    """Zero-shot continuous LFC using Google DeepMind's frozen official `ExpressionDecoder`."""
    up_idx, dn_idx = _select_disjoint_up_down_indices(up_logits, dn_logits, signed_scores, k=k_per_sign)
    baseline = np.maximum(0.0, ctrl_expr_cg + mean_vec_cg).astype(np.float32)
    residual = _reconstruct_from_ranked_degs(
        up_idx,
        dn_idx,
        torch.from_numpy(baseline),
        decoder,
        device=device,
        is_truncated=False,
    ).numpy()
    pred_expr = baseline + residual
    return (pred_expr - ctrl_expr_cg).astype(np.float32)


def _measure_layerwise_vproj_smiles_binding(
    model: torch.nn.Module,
    ids_up: torch.Tensor,
    smi_span: tuple[int, int],
    target_gene_tid: int,
) -> list[dict[str, Any]]:
    """Measure exact `||d y_target / d v_proj^(l)[smi_span]||_F` across all 42 layers in 1 PLE-RelP pass."""
    backbone = _get_text_backbone(model)
    num_layers = len(backbone.layers)
    layer_types = list(getattr(model.config, "layer_types", ["full_attention"] * num_layers))
    s0, s1 = int(smi_span[0]), int(smi_span[1])
    captured_v: list[torch.Tensor | None] = [None] * num_layers
    handles: list[Any] = []

    def _make_v_hook(idx: int):
        def _hook(_mod: torch.nn.Module, _inp: tuple[Any, ...], out: torch.Tensor) -> torch.Tensor:
            if isinstance(out, torch.Tensor) and out.requires_grad:
                v = out + 0.0
                v.retain_grad()
                captured_v[idx] = v
                return v
            return out

        return _hook

    try:
        for i, layer in enumerate(backbone.layers):
            v_proj = getattr(getattr(layer, "self_attn", None), "v_proj", None)
            if isinstance(v_proj, torch.nn.Module):
                handles.append(v_proj.register_forward_hook(_make_v_hook(i)))

        h0_leaf, ptok_leaf = prepare_gemma4_ple_leaves(model, ids_up)
        with ple_relp_context(model, attn_mode="freeze_qk", ple_mode="half_rule"):
            with torch.enable_grad():
                out = model(
                    inputs_embeds=h0_leaf,
                    per_layer_inputs=ptok_leaf,
                    logits_to_keep=1,
                    use_cache=False,
                )
                y = out.logits[0, -1, int(target_gene_tid)]
                y.backward()

        records: list[dict[str, Any]] = []
        for i, layer in enumerate(backbone.layers):
            is_shared = bool(getattr(layer.self_attn, "is_kv_shared_layer", False))
            tv = captured_v[i]
            frob = 0.0
            if tv is not None and tv.grad is not None:
                frob = float(tv.grad.detach().float()[0, s0:s1].norm().item())
            records.append(
                {
                    "layer_idx": i,
                    "layer_type": str(layer_types[i]),
                    "is_kv_shared": is_shared,
                    "v_proj_smiles_grad_frob": frob,
                }
            )
        return records
    finally:
        for h in reversed(handles):
            h.remove()


def _compute_ple_relp_token_scores(
    model: torch.nn.Module,
    ids_up: torch.Tensor,
    target_gene_tid: int,
) -> tuple[np.ndarray, float, float]:
    """Run exact `ple_relp_context(freeze_qk, half_rule)` returning per-token L1 relevance `[T]`, PLE share, y_val."""
    h0_leaf, ptok_leaf = prepare_gemma4_ple_leaves(model, ids_up)
    with ple_relp_context(model, attn_mode="freeze_qk", ple_mode="half_rule"):
        with torch.enable_grad():
            out = model(
                inputs_embeds=h0_leaf,
                per_layer_inputs=ptok_leaf,
                logits_to_keep=1,
                use_cache=False,
            )
            y = out.logits[0, -1, int(target_gene_tid)]
            targets = [h0_leaf] + ([ptok_leaf] if ptok_leaf is not None else [])
            grads = torch.autograd.grad(y, targets, allow_unused=True)

    g_h0 = grads[0]
    g_ptok = grads[1] if ptok_leaf is not None else None
    tok_res = (
        (h0_leaf.detach().float() * g_h0.detach().float()).sum(dim=-1).abs()[0]
        if g_h0 is not None
        else torch.zeros(ids_up.shape[1], device=ids_up.device)
    )
    tok_ple = (
        (ptok_leaf.detach().float() * g_ptok.detach().float()).sum(dim=-1).abs().sum(dim=-1)[0]
        if (ptok_leaf is not None and g_ptok is not None)
        else torch.zeros_like(tok_res)
    )
    tok_l1 = (tok_res + tok_ple).cpu().numpy().astype(np.float64)
    ple_share = compute_uncancelled_ple_share(h0_leaf, g_h0, ptok_leaf, g_ptok)
    y_val = float(y.detach().float().item())
    return tok_l1, float(ple_share), y_val


# ---------------------------------------------------------------------------
# Synthetic Mini-Gemma4 Dryrun (Gate 2 / Gate 2.5 Preflight)
# ---------------------------------------------------------------------------


def _run_synthetic_chembench(
    *,
    device: str,
    dtype: torch.dtype,
    out_dir: pathlib.Path,
    seed: int,
) -> dict[str, Any]:
    """Run full schema & pipeline dryrun on a real mini `Gemma4ForCausalLM` (CPU or CUDA)."""
    t0 = time.perf_counter()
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
    gen = torch.Generator(device="cpu").manual_seed(int(seed) + 7)
    input_ids = torch.randint(4, 250, (1, 40), generator=gen).to(device=device)
    plus_id, minus_id = 4, 5
    gene_ids = torch.arange(64, 192, device=device, dtype=torch.long)

    tb = _two_branch_forward_with_l23(model, input_ids, plus_id, minus_id, gene_ids, l23_idx=5)
    top_gene_tid = int(gene_ids[int(tb["up_logits"].argmax().item())].item())
    ids_up = torch.cat([input_ids, torch.tensor([[plus_id]], device=device, dtype=torch.long)], dim=1)

    tol = 1e-4 if dtype == torch.float32 else 0.05
    fwd_tol = 1e-5 if dtype == torch.float32 else 0.05
    euler_ple = verify_ple_euler_conservation(
        model,
        ids_up,
        target_token_id=top_gene_tid,
        readout_pos=-1,
        ple_mode="half_rule",
        attn_mode="freeze_qk",
        tol=tol,
        fwd_tol=fwd_tol,
    )
    euler_stock = verify_ple_euler_conservation(
        model,
        ids_up,
        target_token_id=top_gene_tid,
        readout_pos=-1,
        ple_mode="none",
        attn_mode="freeze_qk",
        tol=tol,
        fwd_tol=fwd_tol,
    )
    v_bind = _measure_layerwise_vproj_smiles_binding(model, ids_up, (4, 12), top_gene_tid)
    shared_v_max = max((r["v_proj_smiles_grad_frob"] for r in v_bind if r["is_kv_shared"]), default=0.0)

    # Synthetic OOF baseline & CV check
    rng = np.random.default_rng(int(seed))
    n_c, g_d = 30, 128
    ik14 = [f"SYNTHIK{i:07d}" for i in range(n_c)]
    folds = make_inchikey_group_folds(ik14, n_splits=5, seed=seed)
    fp = (rng.random((n_c, 64)) > 0.75).astype(np.float32)
    w_true = rng.standard_normal((64, g_d)).astype(np.float32) * 0.25
    y = (fp @ w_true + rng.standard_normal((n_c, g_d)).astype(np.float32) * 0.3).astype(np.float32)
    cg = (y + rng.standard_normal((n_c, g_d)).astype(np.float32) * 0.4).astype(np.float32)

    p_ms = predict_mean_shift_oof(y, folds)
    p_rg, _ = predict_morgan_ridge_oof(fp, y, folds)
    p_kn = predict_tanimoto_knn_oof(compute_tanimoto_matrix(fp), y, folds)
    p_cg = predict_cellgemma_calibrated_oof(cg, y, folds)
    p_hy, _ = predict_hybrid_ensemble_oof(cg, fp, y, folds)

    summary = {
        "schema_version": CHEMBENCH_SCHEMA_VERSION,
        "created_utc": utc_iso(),
        "is_synthetic": True,
        "device": str(device),
        "dtype": str(dtype).replace("torch.", ""),
        "wall_seconds": round(time.perf_counter() - t0, 3),
        "euler_ple_half_rule": dataclasses.asdict(euler_ple),
        "euler_stock_no_ple": dataclasses.asdict(euler_stock),
        "v_proj_shared_max_frob": float(shared_v_max),
        "l23_norm": float(tb["l23_norm"]),
        "synthetic_cv_metrics": {
            "mean_shift": compute_benchmark_metrics(y, p_ms, n_boot=200),
            "morgan_ridge": compute_benchmark_metrics(y, p_rg, n_boot=200),
            "morgan_knn": compute_benchmark_metrics(y, p_kn, n_boot=200),
            "cellgemma_calibrated": compute_benchmark_metrics(y, p_cg, n_boot=200),
            "hybrid": compute_benchmark_metrics(y, p_hy, n_boot=200),
        },
        "overall_verdict": "PASS" if (euler_ple.passed and shared_v_max <= 1e-6) else "FAIL",
    }
    atomic_write_json(out_dir / "chembench_summary.json", summary)
    return summary


# ---------------------------------------------------------------------------
# Live GPU Execution (`google/cellgemma-e4b` on OpenProblems 2023 PBMCs)
# ---------------------------------------------------------------------------


def _run_live_chembench(
    *,
    model_id: str,
    device: str,
    dtype: torch.dtype,
    out_dir: pathlib.Path,
    cache_dir: pathlib.Path,
    fp32_euler_anchor: bool,
    n_ar_compounds: int,
    n_name_vs_smiles: int,
    n_relp_compounds: int,
    seed: int,
    resume: bool,
) -> dict[str, Any]:
    from huggingface_hub import hf_hub_download
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if device == "cpu":
        raise RuntimeError(
            "Refusing to run 15.46 GB google/cellgemma-e4b on laptop CPU. "
            "Use --dryrun-synthetic locally, or run on Colab Ultra GPU."
        )

    t_start = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    print("[CB1] Loading tokenizer & 19,881 HGNC gene vocabulary...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(model_id)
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
        raise RuntimeError(f"Expected ~19,881 canonical gene tokens, found {len(gene_tokens)}")
    gene_tokens.sort()
    cg_gene_symbols = [tok for _, tok in gene_tokens]
    cg_gene_to_idx = {g: i for i, g in enumerate(cg_gene_symbols)}
    gene_ids = torch.tensor([tid for tid, _ in gene_tokens], device=device, dtype=torch.long)
    id_to_gene = {tid: tok for tid, tok in gene_tokens}
    valid_gene_set = set(cg_gene_symbols)

    plus_id = int(tokenizer.convert_tokens_to_ids("+"))
    minus_id = int(tokenizer.convert_tokens_to_ids("-"))
    eot_id = int(tokenizer.convert_tokens_to_ids("<turn|>"))
    eos_ids = [tid for tid in (tokenizer.eos_token_id, eot_id) if tid is not None and tid >= 0]

    print("[CB1] Loading OpenProblems 2023 PBMC dataset + Tahoe/SciPlex3/L1000 InChIKey overlap...", flush=True)
    bundle: OpenProblemsPBMCBundle = load_openproblems_pbmc_bundle(
        cache_dir=cache_dir,
        cg_gene_symbols=cg_gene_symbols,
        seed=seed,
    )
    n_comp = len(bundle.compounds)
    print(
        f"[CB1] Loaded {n_comp} OP3 compounds x {len(bundle.cell_types)} cell types "
        f"({len(bundle.genes)} shared HGNC genes, split={bundle.source_split_used})",
        flush=True,
    )

    # Load official frozen ExpressionDecoders (`parse` and `tahoe`) and their mean_delta_global
    dec_parse, md_parse = _load_official_decoder_and_means(model_id, "parse", device)
    dec_tahoe, md_tahoe = _load_official_decoder_and_means(model_id, "tahoe", device)
    mean_vec_parse_cg = np.asarray([md_parse.get(g, 0.0) for g in cg_gene_symbols], dtype=np.float32)
    mean_vec_tahoe_cg = np.asarray([md_tahoe.get(g, 0.0) for g in cg_gene_symbols], dtype=np.float32)

    # Build PBMC cell-type Source and zero-shot Mean Global sentences (ZERO OP3 label leakage!)
    source_sent_by_ct: dict[str, str] = {}
    mean_global_sent_by_ct: dict[str, str] = {}
    for ct in bundle.cell_types:
        ctrl_v = bundle.dmso_ctrl_expr[ct]
        base_v = np.maximum(0.0, ctrl_v + mean_vec_parse_cg)
        source_sent_by_ct[ct] = format_top_genes_sentence(ctrl_v, cg_gene_symbols, k=1000)
        mean_global_sent_by_ct[ct] = format_top_genes_sentence(base_v, cg_gene_symbols, k=1000)

    # Save dataset_manifest.json
    stratum_counts: dict[str, int] = {}
    for c in bundle.compounds:
        stratum_counts[c["stratum"]] = stratum_counts.get(c["stratum"], 0) + 1
    manifest = {
        "schema_version": CHEMBENCH_SCHEMA_VERSION,
        "created_utc": utc_iso(),
        "source_split_used": bundle.source_split_used,
        "n_compounds": n_comp,
        "cell_types": bundle.cell_types,
        "cell_type_present_counts": {ct: int(bundle.present_mask[ct].sum()) for ct in bundle.cell_types},
        "n_shared_hgnc_genes": len(bundle.genes),
        "n_cellgemma_gene_vocab": len(cg_gene_symbols),
        "reference_table_unique_inchikey14": bundle.ref_counts,
        "overlap_summary": {
            "in_tahoe_100m": int(sum(1 for c in bundle.compounds if c["in_tahoe"])),
            "in_sciplex3": int(sum(1 for c in bundle.compounds if c["in_sciplex3"])),
            "in_l1000_p1_p2": int(sum(1 for c in bundle.compounds if c["in_l1000"])),
            "in_any_scrna_cancer": int(sum(1 for c in bundle.compounds if c["in_any_scrna_cancer"])),
            "in_any_checked": int(sum(1 for c in bundle.compounds if c["in_any_checked"])),
            "strata": stratum_counts,
        },
        "n_chiral_compounds": int(sum(1 for c in bundle.compounds if c["num_chiral_centers"] > 0)),
        "fold_sizes": {str(f): int(np.sum(bundle.folds == f)) for f in range(5)},
        "compounds": bundle.compounds,
    }
    atomic_write_json(out_dir / "dataset_manifest.json", manifest)

    # Load CellGemma E4B in bf16
    print(f"[CB1] Loading {model_id} in {dtype} onto {device}...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype).to(device).eval()
    model.requires_grad_(False)
    l23_idx = min(23, len(_get_text_backbone(model).layers) - 1)

    # =========================================================================
    # STAGE A (`H_CB1`): 144 Compounds x All PBMC Cell Types + Stage-1 AR Subset
    # =========================================================================
    stage_a_cache = cache_dir / "stage_a_raw_scores.npz"
    stage_a_path = out_dir / "stage_a_benchmark.json"
    eval_cell_types = [ct for ct in bundle.cell_types if int(bundle.present_mask[ct].sum()) >= 50]
    if not eval_cell_types:
        eval_cell_types = list(bundle.cell_types)
    primary_ct = "Myeloid cells" if "Myeloid cells" in eval_cell_types else eval_cell_types[0]
    secondary_ct = "NK cells" if "NK cells" in eval_cell_types else eval_cell_types[-1]

    if resume and stage_a_cache.exists():
        print("[CB1] Resuming Stage A raw CellGemma scores from cache...", flush=True)
        npz = np.load(stage_a_cache, allow_pickle=False)
        cg_signed_by_ct = {ct: npz[f"signed__{ct}"] for ct in eval_cell_types}
        cg_dec_parse_by_ct = {ct: npz[f"dec_parse__{ct}"] for ct in eval_cell_types}
        cg_dec_tahoe_by_ct = {ct: npz[f"dec_tahoe__{ct}"] for ct in eval_cell_types}
        l23_norm_by_ct = {ct: npz[f"l23__{ct}"] for ct in eval_cell_types}
        pathway_ratio_by_ct = {ct: npz[f"pratio__{ct}"] for ct in eval_cell_types}
        two_branch_ms_list = npz["two_branch_ms"].tolist()
    else:
        print(
            f"[CB1] Stage A: scoring {n_comp} OP3 compounds x {len(eval_cell_types)} PBMC cell types "
            f"(Neutral-ID + Canonical SMILES)...",
            flush=True,
        )
        cg_signed_by_ct = {}
        cg_dec_parse_by_ct = {}
        cg_dec_tahoe_by_ct = {}
        l23_norm_by_ct = {}
        pathway_ratio_by_ct = {}
        two_branch_ms_list: list[float] = []
        shared_cg_idx = bundle.gene_indices_in_cg

        for ct in eval_cell_types:
            t_ct = time.perf_counter()
            signed_mat = np.zeros((n_comp, len(bundle.genes)), dtype=np.float32)
            dec_parse_mat = np.zeros((n_comp, len(bundle.genes)), dtype=np.float32)
            dec_tahoe_mat = np.zeros((n_comp, len(bundle.genes)), dtype=np.float32)
            l23_arr = np.zeros(n_comp, dtype=np.float32)
            pr_arr = np.zeros(n_comp, dtype=np.float32)

            src_s = source_sent_by_ct[ct]
            mg_s = mean_global_sent_by_ct[ct]
            ctrl_cg = bundle.dmso_ctrl_expr[ct]

            for idx, comp in enumerate(bundle.compounds):
                prompt = _build_cellgemma_drug_prompt(
                    drug_name=NEUTRAL_DRUG_ID_CONTROL,
                    smiles=comp["canonical_smiles"],
                    concentration=comp["concentration"],
                    source_sentence=src_s,
                    mean_global_sentence=mg_s,
                    wrap_turn=True,
                )
                ids = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)["input_ids"].to(device)
                tb = _two_branch_forward_with_l23(model, ids, plus_id, minus_id, gene_ids, l23_idx)
                two_branch_ms_list.append(float(tb["ms"]))
                signed_full = tb["signed_scores"].cpu().numpy().astype(np.float32)
                signed_mat[idx] = signed_full[shared_cg_idx]
                l23_arr[idx] = float(tb["l23_norm"])
                pr_arr[idx] = float(_compute_pathway_ratio_from_signed(signed_full, cg_gene_to_idx)["conserved_to_cancer_cycle_ratio"])

                # Zero-shot official ExpressionDecoder continuous LFC (Parse and Tahoe decoders)
                lfc_p = _reconstruct_zero_shot_lfc_from_two_branch(
                    tb["up_logits"], tb["dn_logits"], tb["signed_scores"], ctrl_cg, mean_vec_parse_cg, dec_parse, device
                )
                lfc_t = _reconstruct_zero_shot_lfc_from_two_branch(
                    tb["up_logits"], tb["dn_logits"], tb["signed_scores"], ctrl_cg, mean_vec_tahoe_cg, dec_tahoe, device
                )
                dec_parse_mat[idx] = lfc_p[shared_cg_idx]
                dec_tahoe_mat[idx] = lfc_t[shared_cg_idx]

                if (idx + 1) % 48 == 0 or (idx + 1) == n_comp:
                    print(
                        f"  [{ct}] {idx + 1}/{n_comp} ({time.perf_counter() - t_ct:.1f}s)",
                        flush=True,
                    )

            cg_signed_by_ct[ct] = signed_mat
            cg_dec_parse_by_ct[ct] = dec_parse_mat
            cg_dec_tahoe_by_ct[ct] = dec_tahoe_mat
            l23_norm_by_ct[ct] = l23_arr
            pathway_ratio_by_ct[ct] = pr_arr

        save_dict: dict[str, np.ndarray] = {"two_branch_ms": np.asarray(two_branch_ms_list, dtype=np.float32)}
        for ct in eval_cell_types:
            save_dict[f"signed__{ct}"] = cg_signed_by_ct[ct]
            save_dict[f"dec_parse__{ct}"] = cg_dec_parse_by_ct[ct]
            save_dict[f"dec_tahoe__{ct}"] = cg_dec_tahoe_by_ct[ct]
            save_dict[f"l23__{ct}"] = l23_norm_by_ct[ct]
            save_dict[f"pratio__{ct}"] = pathway_ratio_by_ct[ct]
        np.savez_compressed(stage_a_cache, **save_dict)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Evaluate ALL models across both target layers (`clipped_sign_log10_pval` and `logFC`),
    # across each cell type, pooled across all 4 core PBMC cell types, and stratified by InChIKey overlap!
    print("[CB1] Computing leak-free 5-fold OOF baselines (Mean-Shift, ECFP4 Ridge, Tanimoto k-NN, Calibrated CG, Hybrid)...", flush=True)
    stage_a_results: dict[str, Any] = {
        "schema_version": CHEMBENCH_SCHEMA_VERSION,
        "created_utc": utc_iso(),
        "eval_cell_types": eval_cell_types,
        "primary_cell_type": primary_ct,
        "secondary_cell_type": secondary_ct,
        "two_branch_latency_ms_median": float(np.median(two_branch_ms_list)) if two_branch_ms_list else 0.0,
        "by_target_layer": {},
    }

    per_compound_by_idx: dict[int, dict[str, Any]] = {}

    for target_name, de_dict in (
        ("clipped_sign_log10_pval", bundle.de_clipped),
        ("logFC", bundle.de_logfc),
    ):
        by_ct: dict[str, Any] = {}
        pooled_true_core: list[np.ndarray] = []
        pooled_preds_core: dict[str, list[np.ndarray]] = {
            k: []
            for k in (
                "mean_shift_oof",
                "morgan_ecfp4_ridge_oof",
                "morgan_ecfp4_knn_oof",
                "cellgemma_zeroshot_l41_signed",
                "cellgemma_zeroshot_parse_decoder",
                "cellgemma_zeroshot_tahoe_decoder",
                "cellgemma_oof_calibrated",
                "hybrid_cellgemma_ecfp4_oof",
            )
        }
        pooled_strata_core: list[str] = []

        for ct in eval_cell_types:
            mask = bundle.present_mask[ct]
            idx_valid = np.flatnonzero(mask)
            y_ct = de_dict[ct][idx_valid]
            fp_ct = bundle.fp_ecfp4[idx_valid]
            tan_ct = bundle.tanimoto[np.ix_(idx_valid, idx_valid)]
            folds_ct = bundle.folds[idx_valid]
            cg_raw_ct = cg_signed_by_ct[ct][idx_valid]
            cg_dp_ct = cg_dec_parse_by_ct[ct][idx_valid]
            cg_dt_ct = cg_dec_tahoe_by_ct[ct][idx_valid]

            p_ms = predict_mean_shift_oof(y_ct, folds_ct)
            p_ridge, ridge_alphas = predict_morgan_ridge_oof(fp_ct, y_ct, folds_ct)
            p_knn = predict_tanimoto_knn_oof(tan_ct, y_ct, folds_ct, k=5, power=2.0)
            p_cg_cal = predict_cellgemma_calibrated_oof(cg_raw_ct, y_ct, folds_ct, gene_shrinkage_lambda=50.0)
            p_hyb, hyb_w = predict_hybrid_ensemble_oof(
                cg_raw_ct, fp_ct, y_ct, folds_ct, gene_shrinkage_lambda=50.0
            )

            models_ct = {
                "mean_shift_oof": p_ms,
                "morgan_ecfp4_ridge_oof": p_ridge,
                "morgan_ecfp4_knn_oof": p_knn,
                "cellgemma_zeroshot_l41_signed": cg_raw_ct,
                "cellgemma_zeroshot_parse_decoder": cg_dp_ct,
                "cellgemma_zeroshot_tahoe_decoder": cg_dt_ct,
                "cellgemma_oof_calibrated": p_cg_cal,
                "hybrid_cellgemma_ecfp4_oof": p_hyb,
            }
            ct_metrics = {m_name: compute_benchmark_metrics(y_ct, pred, seed=seed) for m_name, pred in models_ct.items()}
            ct_metrics["ridge_selected_alphas"] = ridge_alphas
            ct_metrics["hybrid_cellgemma_weights"] = hyb_w
            ct_metrics["paired_tests"] = {
                "cg_cal_vs_mean_shift_pearson": paired_wilcoxon_and_bootstrap(
                    rowwise_pearson(y_ct, p_cg_cal), rowwise_pearson(y_ct, p_ms), seed=seed
                ),
                "cg_cal_vs_mean_shift_mrrmse": paired_wilcoxon_and_bootstrap(
                    rowwise_rmse(y_ct, p_cg_cal), rowwise_rmse(y_ct, p_ms), seed=seed
                ),
                "cg_cal_vs_morgan_ridge_pearson": paired_wilcoxon_and_bootstrap(
                    rowwise_pearson(y_ct, p_cg_cal), rowwise_pearson(y_ct, p_ridge), seed=seed
                ),
                "cg_cal_vs_morgan_ridge_mrrmse": paired_wilcoxon_and_bootstrap(
                    rowwise_rmse(y_ct, p_cg_cal), rowwise_rmse(y_ct, p_ridge), seed=seed
                ),
                "hybrid_vs_morgan_ridge_pearson": paired_wilcoxon_and_bootstrap(
                    rowwise_pearson(y_ct, p_hyb), rowwise_pearson(y_ct, p_ridge), seed=seed
                ),
                "hybrid_vs_morgan_ridge_mrrmse": paired_wilcoxon_and_bootstrap(
                    rowwise_rmse(y_ct, p_hyb), rowwise_rmse(y_ct, p_ridge), seed=seed
                ),
            }
            by_ct[ct] = ct_metrics

            if ct in CORE_PBMC_CELL_TYPES:
                pooled_true_core.append(y_ct)
                for m_name, pred in models_ct.items():
                    pooled_preds_core[m_name].append(pred)
                pooled_strata_core.extend([bundle.compounds[int(i)]["stratum"] for i in idx_valid])

            # Emit per-compound rows on primary cell type (`logFC` & `clipped_sign_log10_pval`)
            if ct == primary_ct:
                tag = "logfc" if target_name == "logFC" else "clipped"
                r_zs = rowwise_pearson(y_ct, cg_raw_ct)
                s_zs = rowwise_spearman(y_ct, cg_raw_ct)
                rec_zs = rowwise_top_k_recall(y_ct, cg_raw_ct, k=50)
                sa_zs = rowwise_sign_accuracy(y_ct, cg_raw_ct, top_k=100)
                r_cal = rowwise_pearson(y_ct, p_cg_cal)
                r_rg = rowwise_pearson(y_ct, p_ridge)
                r_ms = rowwise_pearson(y_ct, p_ms)
                r_hy = rowwise_pearson(y_ct, p_hyb)
                rmse_cal = rowwise_rmse(y_ct, p_cg_cal)
                rmse_rg = rowwise_rmse(y_ct, p_ridge)
                rmse_ms = rowwise_rmse(y_ct, p_ms)
                rmse_hy = rowwise_rmse(y_ct, p_hyb)
                wet_l2 = np.linalg.norm(y_ct, axis=1)
                for loc_i, orig_i in enumerate(idx_valid.tolist()):
                    comp = bundle.compounds[orig_i]
                    row = per_compound_by_idx.setdefault(
                        orig_i,
                        {
                            "compound_idx": orig_i,
                            "sm_name": comp["sm_name"],
                            "moa": comp["moa"],
                            "stratum": comp["stratum"],
                            "in_tahoe": comp["in_tahoe"],
                            "in_sciplex3": comp["in_sciplex3"],
                            "in_l1000": comp["in_l1000"],
                            "cv_fold": comp["cv_fold"],
                            "cell_type": ct,
                            "l23_norm": float(l23_norm_by_ct[ct][orig_i]),
                            "conserved_to_cancer_cycle_ratio": float(pathway_ratio_by_ct[ct][orig_i]),
                        },
                    )
                    row.update(
                        {
                            f"wet_{tag}_l2": float(wet_l2[loc_i]),
                            f"cg_zeroshot_pearson_{tag}": float(r_zs[loc_i]),
                            f"cg_zeroshot_spearman_{tag}": float(s_zs[loc_i]),
                            f"cg_zeroshot_r50_{tag}": float(rec_zs[loc_i]),
                            f"cg_zeroshot_sign_acc_{tag}": float(sa_zs[loc_i]),
                            f"cg_oof_cal_pearson_{tag}": float(r_cal[loc_i]),
                            f"morgan_ridge_pearson_{tag}": float(r_rg[loc_i]),
                            f"mean_shift_pearson_{tag}": float(r_ms[loc_i]),
                            f"hybrid_pearson_{tag}": float(r_hy[loc_i]),
                            f"cg_oof_cal_rmse_{tag}": float(rmse_cal[loc_i]),
                            f"morgan_ridge_rmse_{tag}": float(rmse_rg[loc_i]),
                            f"mean_shift_rmse_{tag}": float(rmse_ms[loc_i]),
                            f"hybrid_rmse_{tag}": float(rmse_hy[loc_i]),
                        }
                    )

        y_pool = np.concatenate(pooled_true_core, axis=0)
        pool_metrics: dict[str, Any] = {}
        for m_name, plist in pooled_preds_core.items():
            p_cat = np.concatenate(plist, axis=0)
            pool_metrics[m_name] = compute_benchmark_metrics(y_pool, p_cat, seed=seed)

        p_cg_pool = np.concatenate(pooled_preds_core["cellgemma_oof_calibrated"], axis=0)
        p_ms_pool = np.concatenate(pooled_preds_core["mean_shift_oof"], axis=0)
        p_rg_pool = np.concatenate(pooled_preds_core["morgan_ecfp4_ridge_oof"], axis=0)
        p_hy_pool = np.concatenate(pooled_preds_core["hybrid_cellgemma_ecfp4_oof"], axis=0)
        pool_metrics["paired_tests"] = {
            "cg_cal_vs_mean_shift_pearson": paired_wilcoxon_and_bootstrap(
                rowwise_pearson(y_pool, p_cg_pool), rowwise_pearson(y_pool, p_ms_pool), seed=seed
            ),
            "cg_cal_vs_mean_shift_mrrmse": paired_wilcoxon_and_bootstrap(
                rowwise_rmse(y_pool, p_cg_pool), rowwise_rmse(y_pool, p_ms_pool), seed=seed
            ),
            "cg_cal_vs_morgan_ridge_pearson": paired_wilcoxon_and_bootstrap(
                rowwise_pearson(y_pool, p_cg_pool), rowwise_pearson(y_pool, p_rg_pool), seed=seed
            ),
            "cg_cal_vs_morgan_ridge_mrrmse": paired_wilcoxon_and_bootstrap(
                rowwise_rmse(y_pool, p_cg_pool), rowwise_rmse(y_pool, p_rg_pool), seed=seed
            ),
            "hybrid_vs_morgan_ridge_pearson": paired_wilcoxon_and_bootstrap(
                rowwise_pearson(y_pool, p_hy_pool), rowwise_pearson(y_pool, p_rg_pool), seed=seed
            ),
            "hybrid_vs_morgan_ridge_mrrmse": paired_wilcoxon_and_bootstrap(
                rowwise_rmse(y_pool, p_hy_pool), rowwise_rmse(y_pool, p_rg_pool), seed=seed
            ),
        }

        # Stratified metrics by InChIKey overlap across core PBMC cell types
        strata_arr = np.asarray(pooled_strata_core, dtype=object)
        by_stratum: dict[str, Any] = {}
        for st_name in ("unseen_all_checked", "l1000_only_to_pbmc", "scrna_cancer_seen_to_pbmc"):
            smask = strata_arr == st_name
            if int(smask.sum()) == 0:
                continue
            by_stratum[st_name] = {
                m_name: compute_benchmark_metrics(
                    y_pool[smask], np.concatenate(plist, axis=0)[smask], seed=seed
                )
                for m_name, plist in pooled_preds_core.items()
            }
        # Also binary split: absent from single-cell cancer tables (Tahoe/SciPlex3) vs present
        abs_scrna = strata_arr != "scrna_cancer_seen_to_pbmc"
        if int(abs_scrna.sum()) > 0:
            by_stratum["absent_from_scrna_cancer_tables"] = {
                m_name: compute_benchmark_metrics(
                    y_pool[abs_scrna], np.concatenate(plist, axis=0)[abs_scrna], seed=seed
                )
                for m_name, plist in pooled_preds_core.items()
            }

        stage_a_results["by_target_layer"][target_name] = {
            "pooled_core_4pbmc": pool_metrics,
            "by_cell_type": by_ct,
            "by_inchikey_stratum_core_4pbmc": by_stratum,
        }

    per_compound_rows = [per_compound_by_idx[k] for k in sorted(per_compound_by_idx.keys())]
    atomic_write_json(stage_a_path, stage_a_results)
    write_jsonl_strict(out_dir / "stage_a_per_compound.jsonl", per_compound_rows)

    # -------------------------------------------------------------------------
    # Stage A.2: Official Stage-1 AR Validation (`n >= 24` stratified compounds)
    # -------------------------------------------------------------------------
    ar_path = out_dir / "stage_a_ar_validation.json"
    if resume and ar_path.exists():
        print("[CB1] Resuming Stage-A AR validation from disk...", flush=True)
        ar_summary = json.loads(ar_path.read_text(encoding="utf-8"))
    else:
        print(f"[CB1] Stage A.2: Official Stage-1 AR validation (`n={n_ar_compounds}`, greedy + 3x T=0.7 seeds)...", flush=True)
        # Stratified deterministic selection across InChIKey strata & wet-lab potency quartiles
        wet_potency = np.linalg.norm(bundle.de_logfc[primary_ct], axis=1)
        ar_indices: list[int] = []
        for st_name in ("unseen_all_checked", "l1000_only_to_pbmc", "scrna_cancer_seen_to_pbmc"):
            cand = [i for i, c in enumerate(bundle.compounds) if c["stratum"] == st_name and bundle.present_mask[primary_ct][i]]
            cand.sort(key=lambda i: -float(wet_potency[i]))
            take = min(len(cand), max(4, n_ar_compounds // 3))
            if cand and take > 0:
                # Evenly spaced across potency rank to avoid cherry-picking only high-potency drugs
                picks = np.linspace(0, len(cand) - 1, take, dtype=int).tolist()
                for p_i in picks:
                    if cand[p_i] not in ar_indices:
                        ar_indices.append(cand[p_i])
        # Fill up to n_ar_compounds if one stratum had fewer compounds
        if len(ar_indices) < n_ar_compounds:
            rest = [i for i in np.argsort(-wet_potency).tolist() if i not in ar_indices and bundle.present_mask[primary_ct][i]]
            ar_indices.extend(rest[: max(0, n_ar_compounds - len(ar_indices))])
        ar_indices = ar_indices[:n_ar_compounds]

        shared_gene_to_local = {g: i for i, g in enumerate(bundle.genes)}
        src_s = source_sent_by_ct[primary_ct]
        mg_s = mean_global_sent_by_ct[primary_ct]
        ar_rows: list[dict[str, Any]] = []
        t_ar_start = time.perf_counter()

        for k_i, c_idx in enumerate(ar_indices):
            comp = bundle.compounds[c_idx]
            prompt = _build_cellgemma_drug_prompt(
                drug_name=NEUTRAL_DRUG_ID_CONTROL,
                smiles=comp["canonical_smiles"],
                concentration=comp["concentration"],
                source_sentence=src_s,
                mean_global_sentence=mg_s,
                wrap_turn=True,
            )
            ids = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)["input_ids"].to(device)
            p_len = int(ids.shape[1])

            # 1. Greedy Stage-1 AR
            t0 = time.perf_counter()
            with torch.no_grad():
                g_out = model.generate(
                    input_ids=ids,
                    max_new_tokens=256,
                    do_sample=False,
                    eos_token_id=eos_ids,
                    pad_token_id=tokenizer.pad_token_id or 0,
                )
            ms_greedy = (time.perf_counter() - t0) * 1000.0
            greedy_txt = tokenizer.decode(g_out[0, p_len:], skip_special_tokens=True)
            g_up, g_dn, g_map = _parse_signed_deg_sequence(greedy_txt, valid_gene_set)

            # 2. Official stochastic T=0.7 x 3 seeds (batched!)
            torch.manual_seed(int(seed) + c_idx)
            t1 = time.perf_counter()
            with torch.no_grad():
                s_out = model.generate(
                    input_ids=ids,
                    max_new_tokens=256,
                    do_sample=True,
                    temperature=0.7,
                    num_return_sequences=3,
                    eos_token_id=eos_ids,
                    pad_token_id=tokenizer.pad_token_id or 0,
                )
            ms_samp3 = (time.perf_counter() - t1) * 1000.0
            seed_maps: list[dict[str, float]] = []
            seed_top50: list[list[str]] = []
            for s_i in range(3):
                stxt = tokenizer.decode(s_out[s_i, p_len:], skip_special_tokens=True)
                su, sd, smap = _parse_signed_deg_sequence(stxt, valid_gene_set)
                seed_maps.append(smap)
                seed_top50.append((su[:25] + sd[:25])[:50])

            # Convert AR maps to dense shared-gene vectors
            def _map_to_vec(m: dict[str, float]) -> np.ndarray:
                v = np.zeros(len(bundle.genes), dtype=np.float32)
                for g, val in m.items():
                    li = shared_gene_to_local.get(g)
                    if li is not None:
                        v[li] = float(val)
                return v

            v_greedy = _map_to_vec(g_map)
            v_seeds = [_map_to_vec(m) for m in seed_maps]
            v_ens = np.mean(v_seeds, axis=0).astype(np.float32)
            v_l41 = cg_signed_by_ct[primary_ct][c_idx]
            v_wet_lfc = bundle.de_logfc[primary_ct][c_idx]
            v_wet_clip = bundle.de_clipped[primary_ct][c_idx]

            # Seed-to-seed noise floor (3 pairs: (0,1), (0,2), (1,2))
            pair_jacc = []
            pair_rho_union = []
            pair_pearson_full = []
            for a_i, b_i in ((0, 1), (0, 2), (1, 2)):
                pair_jacc.append(_jaccard_set(seed_top50[a_i], seed_top50[b_i]))
                u_genes = sorted(set(seed_maps[a_i].keys()) | set(seed_maps[b_i].keys()))
                if len(u_genes) >= 3:
                    ua = np.array([seed_maps[a_i].get(g, 0.0) for g in u_genes], dtype=np.float64)
                    ub = np.array([seed_maps[b_i].get(g, 0.0) for g in u_genes], dtype=np.float64)
                    pair_rho_union.append(spearman_1d(ua, ub))
                pair_pearson_full.append(float(rowwise_pearson(v_seeds[a_i][None, :], v_seeds[b_i][None, :])[0]))

            # Agreement of single-pass two-branch L41 with full Stage-1 AR (on emitted AR genes)
            g_emitted_idx = [shared_gene_to_local[g] for g in g_map if g in shared_gene_to_local]
            rho_l41_vs_greedy = (
                spearman_1d(v_l41[g_emitted_idx], v_greedy[g_emitted_idx]) if len(g_emitted_idx) >= 3 else 0.0
            )
            ens_genes = sorted({g for m in seed_maps for g in m if g in shared_gene_to_local})
            ens_idx = [shared_gene_to_local[g] for g in ens_genes]
            rho_l41_vs_ens = spearman_1d(v_l41[ens_idx], v_ens[ens_idx]) if len(ens_idx) >= 3 else 0.0
            sign_agree_l41_greedy = (
                float(np.mean(np.sign(v_l41[g_emitted_idx]) == np.sign(v_greedy[g_emitted_idx])))
                if g_emitted_idx
                else 0.5
            )
            l41_top50_genes = [bundle.genes[j] for j in np.argpartition(np.abs(v_l41), -50)[-50:].tolist()]
            greedy_top50 = (g_up[:25] + g_dn[:25])[:50]
            rec50_l41_vs_greedy = (
                float(len(set(l41_top50_genes) & set(greedy_top50)) / max(len(set(greedy_top50)), 1))
                if greedy_top50
                else 0.0
            )

            # Wet-lab accuracy comparison on exact same compound
            r_wet_l41 = float(rowwise_pearson(v_wet_lfc[None, :], v_l41[None, :])[0])
            r_wet_greedy = float(rowwise_pearson(v_wet_lfc[None, :], v_greedy[None, :])[0])
            r_wet_ens = float(rowwise_pearson(v_wet_lfc[None, :], v_ens[None, :])[0])
            r_wet_clip_l41 = float(rowwise_pearson(v_wet_clip[None, :], v_l41[None, :])[0])
            r_wet_clip_ens = float(rowwise_pearson(v_wet_clip[None, :], v_ens[None, :])[0])

            ar_rows.append(
                {
                    "compound_idx": int(c_idx),
                    "sm_name": comp["sm_name"],
                    "stratum": comp["stratum"],
                    "cell_type": primary_ct,
                    "n_greedy_genes": len(g_map),
                    "n_greedy_up": len(g_up),
                    "n_greedy_dn": len(g_dn),
                    "ms_greedy": float(ms_greedy),
                    "ms_sample3_total": float(ms_samp3),
                    "seed_pairwise_jaccard50": float(np.mean(pair_jacc)),
                    "seed_pairwise_spearman_emitted": float(np.mean(pair_rho_union)) if pair_rho_union else 0.0,
                    "seed_pairwise_pearson_full": float(np.mean(pair_pearson_full)),
                    "l41_vs_greedy_spearman": float(rho_l41_vs_greedy),
                    "l41_vs_sample3_spearman": float(rho_l41_vs_ens),
                    "l41_vs_greedy_sign_agreement": float(sign_agree_l41_greedy),
                    "l41_vs_greedy_recall50": float(rec50_l41_vs_greedy),
                    "wet_logfc_pearson_l41": float(r_wet_l41),
                    "wet_logfc_pearson_ar_greedy": float(r_wet_greedy),
                    "wet_logfc_pearson_ar_sample3": float(r_wet_ens),
                    "wet_clipped_pearson_l41": float(r_wet_clip_l41),
                    "wet_clipped_pearson_ar_sample3": float(r_wet_clip_ens),
                }
            )
            if (k_i + 1) % 6 == 0 or (k_i + 1) == len(ar_indices):
                print(
                    f"  [AR] {k_i + 1}/{len(ar_indices)} ({time.perf_counter() - t_ar_start:.1f}s) "
                    f"last={comp['sm_name']} rho_l41_ar={rho_l41_vs_greedy:.3f}",
                    flush=True,
                )
            del g_out, s_out
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        ar_summary = {
            "schema_version": CHEMBENCH_SCHEMA_VERSION,
            "created_utc": utc_iso(),
            "cell_type": primary_ct,
            "n_compounds": len(ar_rows),
            "mean_ms_greedy": float(np.mean([r["ms_greedy"] for r in ar_rows])),
            "mean_ms_sample3_total": float(np.mean([r["ms_sample3_total"] for r in ar_rows])),
            "speedup_l41_over_greedy_ar": float(
                np.mean([r["ms_greedy"] for r in ar_rows]) / max(stage_a_results["two_branch_latency_ms_median"], 1e-6)
            ),
            "ar_noise_floor": {
                "mean_seed_pairwise_jaccard50": float(np.mean([r["seed_pairwise_jaccard50"] for r in ar_rows])),
                "mean_seed_pairwise_spearman_emitted": float(np.mean([r["seed_pairwise_spearman_emitted"] for r in ar_rows])),
                "mean_seed_pairwise_pearson_full": float(np.mean([r["seed_pairwise_pearson_full"] for r in ar_rows])),
            },
            "l41_vs_ar_agreement": {
                "mean_spearman_vs_greedy": float(np.mean([r["l41_vs_greedy_spearman"] for r in ar_rows])),
                "mean_spearman_vs_sample3": float(np.mean([r["l41_vs_sample3_spearman"] for r in ar_rows])),
                "mean_sign_agreement_vs_greedy": float(np.mean([r["l41_vs_greedy_sign_agreement"] for r in ar_rows])),
                "mean_recall50_vs_greedy": float(np.mean([r["l41_vs_greedy_recall50"] for r in ar_rows])),
            },
            "wet_lab_comparison_logfc_pearson": {
                "two_branch_l41_mean": float(np.mean([r["wet_logfc_pearson_l41"] for r in ar_rows])),
                "ar_greedy_mean": float(np.mean([r["wet_logfc_pearson_ar_greedy"] for r in ar_rows])),
                "ar_sample3_mean": float(np.mean([r["wet_logfc_pearson_ar_sample3"] for r in ar_rows])),
            },
            "rows": ar_rows,
        }
        atomic_write_json(ar_path, ar_summary)

    # =========================================================================
    # STAGE B (`H_CB2`): 4-Way Name vs Canonical SMILES Memorization Spectrum
    # =========================================================================
    stage_b_path = out_dir / "stage_b_name_vs_smiles.json"
    stage_b_rows_path = out_dir / "stage_b_rows.jsonl"
    if resume and stage_b_path.exists() and stage_b_rows_path.exists():
        print("[CB1] Resuming Stage B Name-vs-SMILES from disk...", flush=True)
        stage_b_summary = json.loads(stage_b_path.read_text(encoding="utf-8"))
    else:
        print(f"[CB1] Stage B (`H_CB2`): 4-way Name vs SMILES across n={n_name_vs_smiles} stratified compounds...", flush=True)
        wet_potency = np.linalg.norm(bundle.de_logfc[primary_ct], axis=1)
        b_indices: list[int] = []
        for st_name in ("unseen_all_checked", "l1000_only_to_pbmc", "scrna_cancer_seen_to_pbmc"):
            cand = [i for i, c in enumerate(bundle.compounds) if c["stratum"] == st_name and bundle.present_mask[primary_ct][i]]
            cand.sort(key=lambda i: -float(wet_potency[i]))
            take = min(len(cand), max(8, n_name_vs_smiles // 3))
            if cand and take > 0:
                picks = np.linspace(0, len(cand) - 1, take, dtype=int).tolist()
                for p_i in picks:
                    if cand[p_i] not in b_indices:
                        b_indices.append(cand[p_i])
        if len(b_indices) < n_name_vs_smiles:
            rest = [i for i in np.argsort(-wet_potency).tolist() if i not in b_indices and bundle.present_mask[primary_ct][i]]
            b_indices.extend(rest[: max(0, n_name_vs_smiles - len(b_indices))])
        b_indices = b_indices[:n_name_vs_smiles]

        src_s = source_sent_by_ct[primary_ct]
        mg_s = mean_global_sent_by_ct[primary_ct]
        shared_cg_idx = bundle.gene_indices_in_cg
        b_rows: list[dict[str, Any]] = []

        for k_i, c_idx in enumerate(b_indices):
            comp = bundle.compounds[c_idx]
            swap_comp = bundle.compounds[b_indices[(k_i + 1) % len(b_indices)]]
            # Reuse Neutral-ID + SMILES directly from Stage A!
            s_neut = cg_signed_by_ct[primary_ct][c_idx]

            arm_vecs: dict[str, np.ndarray] = {"neutral_smiles": s_neut}
            for arm_name, d_arg, smi_arg in (
                ("both", comp["sm_name"], comp["canonical_smiles"]),
                ("name_only", comp["sm_name"], None),
                ("swapped_name", swap_comp["sm_name"], comp["canonical_smiles"]),
            ):
                p = _build_cellgemma_drug_prompt(
                    drug_name=d_arg,
                    smiles=smi_arg,
                    concentration=comp["concentration"],
                    source_sentence=src_s,
                    mean_global_sentence=mg_s,
                    wrap_turn=True,
                )
                ids = tokenizer(p, return_tensors="pt", add_special_tokens=False)["input_ids"].to(device)
                tb = _two_branch_forward_with_l23(model, ids, plus_id, minus_id, gene_ids, l23_idx)
                arm_vecs[arm_name] = tb["signed_scores"].cpu().numpy().astype(np.float32)[shared_cg_idx]

            def _top50(v: np.ndarray) -> list[str]:
                return [bundle.genes[j] for j in np.argpartition(np.abs(v), -50)[-50:].tolist()]

            t_both = _top50(arm_vecs["both"])
            t_neut = _top50(arm_vecs["neutral_smiles"])
            t_name = _top50(arm_vecs["name_only"])
            t_swap = _top50(arm_vecs["swapped_name"])
            wet_v = bundle.de_logfc[primary_ct][c_idx]

            j_neut = _jaccard_set(t_both, t_neut)
            j_name = _jaccard_set(t_both, t_name)
            j_swap = _jaccard_set(t_both, t_swap)
            b_rows.append(
                {
                    "compound_idx": int(c_idx),
                    "sm_name": comp["sm_name"],
                    "swapped_name": swap_comp["sm_name"],
                    "stratum": comp["stratum"],
                    "in_tahoe": comp["in_tahoe"],
                    "in_sciplex3": comp["in_sciplex3"],
                    "in_l1000": comp["in_l1000"],
                    "spearman_neutral_vs_both": spearman_1d(arm_vecs["neutral_smiles"], arm_vecs["both"]),
                    "spearman_name_only_vs_both": spearman_1d(arm_vecs["name_only"], arm_vecs["both"]),
                    "spearman_swapped_vs_both": spearman_1d(arm_vecs["swapped_name"], arm_vecs["both"]),
                    "jaccard50_neutral_vs_both": j_neut,
                    "jaccard50_name_only_vs_both": j_name,
                    "jaccard50_swapped_vs_both": j_swap,
                    "deg_flip_rate_swapped_name": 1.0 - j_swap,
                    "wet_pearson_both": float(rowwise_pearson(wet_v[None, :], arm_vecs["both"][None, :])[0]),
                    "wet_pearson_neutral_smiles": float(rowwise_pearson(wet_v[None, :], arm_vecs["neutral_smiles"][None, :])[0]),
                    "wet_pearson_name_only": float(rowwise_pearson(wet_v[None, :], arm_vecs["name_only"][None, :])[0]),
                    "wet_pearson_swapped_name": float(rowwise_pearson(wet_v[None, :], arm_vecs["swapped_name"][None, :])[0]),
                    "wet_r50_both": float(rowwise_top_k_recall(wet_v[None, :], arm_vecs["both"][None, :], k=50)[0]),
                    "wet_r50_neutral_smiles": float(rowwise_top_k_recall(wet_v[None, :], arm_vecs["neutral_smiles"][None, :], k=50)[0]),
                    "wet_r50_name_only": float(rowwise_top_k_recall(wet_v[None, :], arm_vecs["name_only"][None, :], k=50)[0]),
                    "wet_r50_swapped_name": float(rowwise_top_k_recall(wet_v[None, :], arm_vecs["swapped_name"][None, :], k=50)[0]),
                }
            )

        write_jsonl_strict(stage_b_rows_path, b_rows)

        def _agg_b(rows_sub: Sequence[dict[str, Any]]) -> dict[str, Any]:
            if not rows_sub:
                return {"n": 0}
            return {
                "n": len(rows_sub),
                "mean_spearman_neutral_vs_both": float(np.mean([r["spearman_neutral_vs_both"] for r in rows_sub])),
                "mean_spearman_name_only_vs_both": float(np.mean([r["spearman_name_only_vs_both"] for r in rows_sub])),
                "mean_spearman_swapped_vs_both": float(np.mean([r["spearman_swapped_vs_both"] for r in rows_sub])),
                "mean_jaccard50_neutral_vs_both": float(np.mean([r["jaccard50_neutral_vs_both"] for r in rows_sub])),
                "mean_jaccard50_name_only_vs_both": float(np.mean([r["jaccard50_name_only_vs_both"] for r in rows_sub])),
                "mean_deg_flip_rate_swapped_name": float(np.mean([r["deg_flip_rate_swapped_name"] for r in rows_sub])),
                "mean_wet_pearson_both": float(np.mean([r["wet_pearson_both"] for r in rows_sub])),
                "mean_wet_pearson_neutral_smiles": float(np.mean([r["wet_pearson_neutral_smiles"] for r in rows_sub])),
                "mean_wet_pearson_name_only": float(np.mean([r["wet_pearson_name_only"] for r in rows_sub])),
                "mean_wet_pearson_swapped_name": float(np.mean([r["wet_pearson_swapped_name"] for r in rows_sub])),
                "mean_wet_r50_both": float(np.mean([r["wet_r50_both"] for r in rows_sub])),
                "mean_wet_r50_neutral_smiles": float(np.mean([r["wet_r50_neutral_smiles"] for r in rows_sub])),
                "mean_wet_r50_name_only": float(np.mean([r["wet_r50_name_only"] for r in rows_sub])),
            }

        stage_b_summary = {
            "schema_version": CHEMBENCH_SCHEMA_VERSION,
            "created_utc": utc_iso(),
            "cell_type": primary_ct,
            "overall": _agg_b(b_rows),
            "by_stratum": {
                st: _agg_b([r for r in b_rows if r["stratum"] == st])
                for st in ("unseen_all_checked", "l1000_only_to_pbmc", "scrna_cancer_seen_to_pbmc")
                if any(r["stratum"] == st for r in b_rows)
            },
            "paired_tests": {
                "neutral_smiles_vs_name_only_wet_pearson": paired_wilcoxon_and_bootstrap(
                    [r["wet_pearson_neutral_smiles"] for r in b_rows],
                    [r["wet_pearson_name_only"] for r in b_rows],
                    seed=seed,
                ),
                "both_vs_neutral_smiles_wet_pearson": paired_wilcoxon_and_bootstrap(
                    [r["wet_pearson_both"] for r in b_rows],
                    [r["wet_pearson_neutral_smiles"] for r in b_rows],
                    seed=seed,
                ),
                "neutral_smiles_vs_swapped_name_wet_pearson": paired_wilcoxon_and_bootstrap(
                    [r["wet_pearson_neutral_smiles"] for r in b_rows],
                    [r["wet_pearson_swapped_name"] for r in b_rows],
                    seed=seed,
                ),
            },
            "top_flip_outliers": sorted(b_rows, key=lambda r: -r["deg_flip_rate_swapped_name"])[:8],
        }
        atomic_write_json(stage_b_path, stage_b_summary)

    # =========================================================================
    # STAGE C (`H_CB3`): Real Wet-Lab MMPs / Activity Cliffs, Warhead Knockouts, Stereoisomers
    # =========================================================================
    stage_c_path = out_dir / "stage_c_mmp_sar.json"
    if resume and stage_c_path.exists():
        print("[CB1] Resuming Stage C MMP/SAR from disk...", flush=True)
        stage_c_summary = json.loads(stage_c_path.read_text(encoding="utf-8"))
    else:
        print("[CB1] Stage C (`H_CB3`): Real OP3 MMPs / Activity Cliffs + Warhead Knockouts + Stereoisomers...", flush=True)
        # 3A: Real OP3 high-Tanimoto pairs across core PBMC cell types (averaged wet & cg pairwise distances)
        # Also evaluate directly on primary_ct (`Myeloid cells`)
        valid_prim = np.flatnonzero(bundle.present_mask[primary_ct])
        sub_tan = bundle.tanimoto[np.ix_(valid_prim, valid_prim)]
        sub_wet = bundle.de_logfc[primary_ct][valid_prim]
        sub_cg = cg_signed_by_ct[primary_ct][valid_prim]
        sub_comps = [bundle.compounds[int(i)] for i in valid_prim]

        pairs_045 = extract_high_tanimoto_pairs(sub_tan, sub_wet, sub_cg, sub_comps, min_tanimoto=0.45)
        pairs_035 = extract_high_tanimoto_pairs(sub_tan, sub_wet, sub_cg, sub_comps, min_tanimoto=0.35)
        # Also compute exact 1-NN structural pair for every compound (144 nearest-neighbor pairs)
        nn_pairs: list[dict[str, Any]] = []
        tan_no_diag = sub_tan.copy()
        np.fill_diagonal(tan_no_diag, -1.0)
        def _rn(m: np.ndarray) -> np.ndarray:
            x = np.asarray(m, dtype=np.float64)
            xc = x - x.mean(axis=1, keepdims=True)
            return xc / np.maximum(np.linalg.norm(xc, axis=1, keepdims=True), 1e-12)
        wu, cu = _rn(sub_wet), _rn(sub_cg)
        for i in range(len(sub_comps)):
            j = int(np.argmax(tan_no_diag[i]))
            nn_pairs.append(
                {
                    "drug_a": sub_comps[i]["sm_name"],
                    "drug_b": sub_comps[j]["sm_name"],
                    "tanimoto": float(sub_tan[i, j]),
                    "struct_dist": float(1.0 - sub_tan[i, j]),
                    "wet_dist": float(1.0 - float(np.dot(wu[i], wu[j]))),
                    "cg_dist": float(1.0 - float(np.dot(cu[i], cu[j]))),
                }
            )

        def _eval_pair_set(plist: Sequence[dict[str, Any]]) -> dict[str, Any]:
            if len(plist) < 4:
                return {"n_pairs": len(plist), "cg_vs_wet_spearman": 0.0, "ecfp4_vs_wet_spearman": 0.0, "cliff_auroc_cg": 0.5, "cliff_auroc_ecfp4": 0.5}
            wet_d = np.array([p["wet_dist"] for p in plist], dtype=np.float64)
            cg_d = np.array([p["cg_dist"] for p in plist], dtype=np.float64)
            st_d = np.array([p["struct_dist"] for p in plist], dtype=np.float64)
            rho_cg = spearman_1d(cg_d, wet_d)
            rho_st = spearman_1d(st_d, wet_d)
            try:
                from scipy.stats import spearmanr

                p_cg = float(spearmanr(cg_d, wet_d).pvalue)
                p_st = float(spearmanr(st_d, wet_d).pvalue)
            except Exception:
                p_cg, p_st = 1.0, 1.0
            # Top-quartile vs bottom-quartile wet-lab divergence (activity cliffs vs conserved pairs)
            q75 = float(np.quantile(wet_d, 0.75))
            q25 = float(np.quantile(wet_d, 0.25))
            cliff_mask = wet_d >= q75
            cons_mask = wet_d <= q25
            auroc_cg = compute_auroc(cg_d[cliff_mask], cg_d[cons_mask])
            auroc_st = compute_auroc(st_d[cliff_mask], st_d[cons_mask])
            return {
                "n_pairs": len(plist),
                "mean_tanimoto": float(np.mean([p["tanimoto"] for p in plist])),
                "cg_vs_wet_spearman": float(rho_cg),
                "cg_vs_wet_p": _safe_float(p_cg, 1.0),
                "ecfp4_vs_wet_spearman": float(rho_st),
                "ecfp4_vs_wet_p": _safe_float(p_st, 1.0),
                "cliff_auroc_cg": float(auroc_cg),
                "cliff_auroc_ecfp4": float(auroc_st),
            }

        # Export 2D RDKit drawings for top 4 activity cliffs + top 2 conserved high-Tanimoto pairs
        showcase_cliffs = pairs_045[:4] if len(pairs_045) >= 4 else pairs_035[:4]
        showcase_conserved = sorted(pairs_045 if len(pairs_045) >= 4 else pairs_035, key=lambda p: (p["wet_dist"], -p["tanimoto"]))[:2]
        for pair in list(showcase_cliffs) + list(showcase_conserved):
            pair["mol2d_a"] = export_mol_2d_graph(pair["smiles_a"])
            pair["mol2d_b"] = export_mol_2d_graph(pair["smiles_b"])

        # 3B: Canonical RDKit Warhead Knockouts vs Peripheral Spectator Edits (`n >= 16` active OP3 drugs)
        src_s = source_sent_by_ct[primary_ct]
        mg_s = mean_global_sent_by_ct[primary_ct]
        shared_cg_idx = bundle.gene_indices_in_cg
        wet_potency = np.linalg.norm(bundle.de_logfc[primary_ct], axis=1)
        potency_order = [int(i) for i in np.argsort(-wet_potency).tolist() if bundle.present_mask[primary_ct][i]]

        warhead_rows: list[dict[str, Any]] = []
        for c_idx in potency_order:
            if len(warhead_rows) >= 18:
                break
            comp = bundle.compounds[c_idx]
            edits = generate_warhead_and_spectator_edits(comp["canonical_smiles"])
            if edits is None:
                continue
            # Evaluate parent, warhead knockout, and peripheral spectator edit (all Neutral-ID!)
            vecs_e: dict[str, np.ndarray] = {}
            for key, smi in (
                ("parent", edits["parent_smiles"]),
                ("warhead", edits["warhead_edit"]["smiles"]),
                ("spectator", edits["spectator_edit"]["smiles"]),
            ):
                p = _build_cellgemma_drug_prompt(
                    drug_name=NEUTRAL_DRUG_ID_CONTROL,
                    smiles=smi,
                    concentration=comp["concentration"],
                    source_sentence=src_s,
                    mean_global_sentence=mg_s,
                    wrap_turn=True,
                )
                ids = tokenizer(p, return_tensors="pt", add_special_tokens=False)["input_ids"].to(device)
                tb = _two_branch_forward_with_l23(model, ids, plus_id, minus_id, gene_ids, l23_idx)
                vecs_e[key] = tb["signed_scores"].cpu().numpy().astype(np.float32)[shared_cg_idx]

            v_p, v_w, v_s = vecs_e["parent"], vecs_e["warhead"], vecs_e["spectator"]
            r_pw = float(rowwise_pearson(v_p[None, :], v_w[None, :])[0])
            r_ps = float(rowwise_pearson(v_p[None, :], v_s[None, :])[0])
            l2_pw = float(np.linalg.norm(v_p - v_w))
            l2_ps = float(np.linalg.norm(v_p - v_s))
            wet_v = bundle.de_logfc[primary_ct][c_idx]
            r_wet_p = float(rowwise_pearson(wet_v[None, :], v_p[None, :])[0])
            r_wet_w = float(rowwise_pearson(wet_v[None, :], v_w[None, :])[0])
            r_wet_s = float(rowwise_pearson(wet_v[None, :], v_s[None, :])[0])

            warhead_rows.append(
                {
                    "compound_idx": c_idx,
                    "sm_name": comp["sm_name"],
                    "moa": comp["moa"],
                    "stratum": comp["stratum"],
                    "parent_smiles": edits["parent_smiles"],
                    "warhead_edit_name": edits["warhead_edit"]["edit_name"],
                    "warhead_smiles": edits["warhead_edit"]["smiles"],
                    "spectator_edit_name": edits["spectator_edit"]["edit_name"],
                    "spectator_smiles": edits["spectator_edit"]["smiles"],
                    "warhead_shift_1_minus_r": 1.0 - r_pw,
                    "spectator_shift_1_minus_r": 1.0 - r_ps,
                    "warhead_shift_l2": l2_pw,
                    "spectator_shift_l2": l2_ps,
                    "wet_pearson_parent": r_wet_p,
                    "wet_pearson_warhead": r_wet_w,
                    "wet_pearson_spectator": r_wet_s,
                    "wet_pearson_drop_warhead": r_wet_p - r_wet_w,
                    "wet_pearson_drop_spectator": r_wet_p - r_wet_s,
                }
            )

        # 3C: Canonical Stereoisomer (`@` vs `@@`) Inversion Test (`n >= 12` chiral OP3 drugs)
        chiral_rows: list[dict[str, Any]] = []
        for c_idx in potency_order:
            if len(chiral_rows) >= 14:
                break
            comp = bundle.compounds[c_idx]
            if comp["num_chiral_centers"] <= 0:
                continue
            ch = generate_chiral_inversion_smiles(comp["canonical_smiles"])
            if ch is None:
                continue
            vecs_c: dict[str, np.ndarray] = {}
            for key, smi in (("parent", ch["parent_smiles"]), ("inverted", ch["inverted_smiles"])):
                p = _build_cellgemma_drug_prompt(
                    drug_name=NEUTRAL_DRUG_ID_CONTROL,
                    smiles=smi,
                    concentration=comp["concentration"],
                    source_sentence=src_s,
                    mean_global_sentence=mg_s,
                    wrap_turn=True,
                )
                ids = tokenizer(p, return_tensors="pt", add_special_tokens=False)["input_ids"].to(device)
                tb = _two_branch_forward_with_l23(model, ids, plus_id, minus_id, gene_ids, l23_idx)
                vecs_c[key] = tb["signed_scores"].cpu().numpy().astype(np.float32)[shared_cg_idx]
            r_ch = float(rowwise_pearson(vecs_c["parent"][None, :], vecs_c["inverted"][None, :])[0])
            l2_ch = float(np.linalg.norm(vecs_c["parent"] - vecs_c["inverted"]))
            t_p = [bundle.genes[j] for j in np.argpartition(np.abs(vecs_c["parent"]), -50)[-50:].tolist()]
            t_i = [bundle.genes[j] for j in np.argpartition(np.abs(vecs_c["inverted"]), -50)[-50:].tolist()]
            chiral_rows.append(
                {
                    "compound_idx": c_idx,
                    "sm_name": comp["sm_name"],
                    "moa": comp["moa"],
                    "n_chiral_centers": ch["n_chiral_centers"],
                    "parent_smiles": ch["parent_smiles"],
                    "inverted_smiles": ch["inverted_smiles"],
                    "ecfp4_2d_tanimoto": 1.0,  # Guaranteed 1.0 for 2D ECFP4 (useChirality=False)
                    "cg_shift_1_minus_r": 1.0 - r_ch,
                    "cg_shift_l2": l2_ch,
                    "cg_top50_flip_rate": 1.0 - _jaccard_set(t_p, t_i),
                }
            )

        stage_c_summary = {
            "schema_version": CHEMBENCH_SCHEMA_VERSION,
            "created_utc": utc_iso(),
            "cell_type": primary_ct,
            "real_mmp_pairs": {
                "tanimoto_ge_045": _eval_pair_set(pairs_045),
                "tanimoto_ge_035": _eval_pair_set(pairs_035),
                "nearest_neighbor_all144": _eval_pair_set(nn_pairs),
                "showcase_cliffs": showcase_cliffs,
                "showcase_conserved": showcase_conserved,
                "all_pairs_ge_045": [
                    {k: v for k, v in p.items() if k not in ("mol2d_a", "mol2d_b")} for p in pairs_045
                ],
            },
            "warhead_knockouts": {
                "n_drugs": len(warhead_rows),
                "paired_shift_1_minus_r": paired_wilcoxon_and_bootstrap(
                    [r["warhead_shift_1_minus_r"] for r in warhead_rows],
                    [r["spectator_shift_1_minus_r"] for r in warhead_rows],
                    seed=seed,
                )
                if warhead_rows
                else {},
                "paired_shift_l2": paired_wilcoxon_and_bootstrap(
                    [r["warhead_shift_l2"] for r in warhead_rows],
                    [r["spectator_shift_l2"] for r in warhead_rows],
                    seed=seed,
                )
                if warhead_rows
                else {},
                "rows": warhead_rows,
            },
            "stereoisomers": {
                "n_drugs": len(chiral_rows),
                "median_shift_1_minus_r": float(np.median([r["cg_shift_1_minus_r"] for r in chiral_rows]))
                if chiral_rows
                else 0.0,
                "mean_shift_1_minus_r": float(np.mean([r["cg_shift_1_minus_r"] for r in chiral_rows]))
                if chiral_rows
                else 0.0,
                "median_shift_l2": float(np.median([r["cg_shift_l2"] for r in chiral_rows]))
                if chiral_rows
                else 0.0,
                "median_top50_flip_rate": float(np.median([r["cg_top50_flip_rate"] for r in chiral_rows]))
                if chiral_rows
                else 0.0,
                "ecfp4_2d_shift": 0.0,
                "rows": chiral_rows,
            },
        }
        atomic_write_json(stage_c_path, stage_c_summary)

    # =========================================================================
    # STAGE D (`H_CB4`): Exact PLE-RelP Substructure Attribution & Causal Faithfulness
    # =========================================================================
    stage_d_path = out_dir / "stage_d_ple_relp_sar.json"
    if resume and stage_d_path.exists():
        print("[CB1] Resuming Stage D PLE-RelP SAR from disk...", flush=True)
        stage_d_summary = json.loads(stage_d_path.read_text(encoding="utf-8"))
    else:
        print(f"[CB1] Stage D (`H_CB4`): fp32 Euler anchor + PLE-RelP SAR across n={n_relp_compounds} OP3 compounds...", flush=True)
        src_s = source_sent_by_ct[primary_ct]
        mg_s = mean_global_sent_by_ct[primary_ct]
        shared_cg_idx = bundle.gene_indices_in_cg
        wet_potency = np.linalg.norm(bundle.de_logfc[primary_ct], axis=1)
        cg_wet_r_prim = rowwise_pearson(bundle.de_logfc[primary_ct], cg_signed_by_ct[primary_ct])

        # Select diverse active OP3 compounds (prioritize high potency + diverse MoA + positive wet agreement)
        cand_order = sorted(
            [i for i in range(n_comp) if bundle.present_mask[primary_ct][i] and bundle.compounds[i]["num_heavy_atoms"] >= 14],
            key=lambda i: -(float(wet_potency[i]) * (0.5 + max(0.0, float(cg_wet_r_prim[i])))),
        )
        selected_relp: list[int] = []
        seen_moas: dict[str, int] = {}
        # First pass: at most 2 drugs per MoA so pharmacophores span HDAC, kinase, HSP90, proteasome, steroid, etc.
        for c_idx in cand_order:
            if len(selected_relp) >= n_relp_compounds:
                break
            moa = str(bundle.compounds[c_idx].get("moa", "unknown")).lower()
            if seen_moas.get(moa, 0) < 2:
                selected_relp.append(c_idx)
                seen_moas[moa] = seen_moas.get(moa, 0) + 1
        for c_idx in cand_order:
            if len(selected_relp) >= n_relp_compounds:
                break
            if c_idx not in selected_relp:
                selected_relp.append(c_idx)

        # 1. Exact fp32 Euler Anchor on an OpenProblems PBMC drug prompt (first selected compound!)
        anchor_comp = bundle.compounds[selected_relp[0]]
        anchor_prompt = _build_cellgemma_drug_prompt(
            drug_name=NEUTRAL_DRUG_ID_CONTROL,
            smiles=anchor_comp["canonical_smiles"],
            concentration=anchor_comp["concentration"],
            source_sentence=src_s,
            mean_global_sentence=mg_s,
            wrap_turn=True,
        )
        anchor_ids = tokenizer(anchor_prompt, return_tensors="pt", add_special_tokens=False)["input_ids"].to(device)
        anchor_plus_ids = torch.cat([anchor_ids, torch.tensor([[plus_id]], device=device, dtype=torch.long)], dim=1)
        with torch.no_grad():
            anch_up = model(input_ids=anchor_plus_ids, logits_to_keep=1, use_cache=False).logits[0, -1, gene_ids]
            anch_top_tid = int(gene_ids[int(anch_up.argmax().item())].item())
            anch_top_gene = id_to_gene[anch_top_tid]

        if fp32_euler_anchor and dtype != torch.float32:
            print(f"[CB1] Running fp32 Euler conservation anchor on OP3 PBMC prompt ({anchor_comp['sm_name']} -> +{anch_top_gene})...", flush=True)
            # Offload bf16 model to CPU temporarily so fp32 fits cleanly on both 80 GB A100 and 96 GB G4
            model.to("cpu")
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            model_fp32 = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float32).to(device).eval()
            model_fp32.requires_grad_(False)
            euler_ple = verify_ple_euler_conservation(
                model_fp32,
                anchor_plus_ids,
                target_token_id=anch_top_tid,
                readout_pos=-1,
                ple_mode="half_rule",
                attn_mode="freeze_qk",
                tol=1e-5,
                fwd_tol=1e-5,
            )
            euler_stock = verify_ple_euler_conservation(
                model_fp32,
                anchor_plus_ids,
                target_token_id=anch_top_tid,
                readout_pos=-1,
                ple_mode="none",
                attn_mode="freeze_qk",
                tol=1e-5,
                fwd_tol=1e-5,
            )
            del model_fp32
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            model.to(device)
            print(
                f"  [fp32 Euler] PLE-RelP rel_err={euler_ple.rel_err:.3e}, fwd_diff={euler_ple.fwd_max_diff:.3e} | "
                f"Stock rel_err={euler_stock.rel_err:.3e}",
                flush=True,
            )
        else:
            euler_ple = verify_ple_euler_conservation(
                model, anchor_plus_ids, target_token_id=anch_top_tid, readout_pos=-1, ple_mode="half_rule", attn_mode="freeze_qk", tol=0.1, fwd_tol=0.1
            )
            euler_stock = verify_ple_euler_conservation(
                model, anchor_plus_ids, target_token_id=anch_top_tid, readout_pos=-1, ple_mode="none", attn_mode="freeze_qk", tol=0.1, fwd_tol=0.1
            )

        def _smiles_bpe_len(smi_str: str) -> int:
            return len(tokenizer(smi_str, add_special_tokens=False)["input_ids"])

        relp_rows: list[dict[str, Any]] = []
        vproj_binding_accum: list[np.ndarray] = []
        vproj_layer_meta: list[dict[str, Any]] = []
        smarts_enrich_pool: dict[str, list[float]] = {}

        for r_i, c_idx in enumerate(selected_relp):
            comp = bundle.compounds[c_idx]
            smi = comp["parent_smiles"]
            prompt = _build_cellgemma_drug_prompt(
                drug_name=NEUTRAL_DRUG_ID_CONTROL,
                smiles=smi,
                concentration=comp["concentration"],
                source_sentence=src_s,
                mean_global_sentence=mg_s,
                wrap_turn=True,
            )
            enc = tokenizer(prompt, return_offsets_mapping=True, add_special_tokens=False)
            ids = torch.tensor([enc["input_ids"]], device=device, dtype=torch.long)
            ids_up = torch.cat([ids, torch.tensor([[plus_id]], device=device, dtype=torch.long)], dim=1)

            # Forward baseline on parent SMILES
            tb_orig = _two_branch_forward_with_l23(model, ids, plus_id, minus_id, gene_ids, l23_idx)
            signed_orig = tb_orig["signed_scores"].cpu().numpy().astype(np.float32)[shared_cg_idx]
            up_orig_np = tb_orig["up_logits"].cpu().numpy().astype(np.float32)

            # Choose wet-lab-verified upregulated target gene!
            wet_lfc = bundle.de_logfc[primary_ct][c_idx]
            wet_clip = bundle.de_clipped[primary_ct][c_idx]
            top_wet_up = [int(j) for j in np.argsort(-wet_clip)[:50] if wet_lfc[j] > 0.0]
            top_cg_up = set(np.argsort(-signed_orig)[:150].tolist())
            overlap_up = [j for j in top_wet_up if j in top_cg_up]
            if overlap_up:
                tgt_local_idx = overlap_up[0]
                tgt_source = "wet_top50_and_cg_top150_up"
            elif top_wet_up:
                tgt_local_idx = top_wet_up[0]
                tgt_source = "wet_top1_up"
            else:
                tgt_local_idx = int(np.argmax(signed_orig))
                tgt_source = "cg_top1_up"
            tgt_gene = bundle.genes[tgt_local_idx]
            tgt_cg_idx = int(shared_cg_idx[tgt_local_idx])
            tgt_tid = int(gene_tokens[tgt_cg_idx][0])
            orig_tgt_logit = float(up_orig_np[tgt_cg_idx])

            # Exact PLE-RelP token attribution
            tok_l1, ple_share, y_val = _compute_ple_relp_token_scores(model, ids_up, tgt_tid)

            # Map BPE SMILES tokens cleanly onto RDKit atoms
            smi_line = f"Drug SMILES: {smi}"
            line_pos = prompt.find(smi_line)
            smi_char_start = prompt.find(smi, line_pos)
            smi_char_end = smi_char_start + len(smi)
            bpe_smi_tokens: list[dict[str, Any]] = []
            smi_tok_indices: list[int] = []
            for t_i, (c0, c1) in enumerate(enc["offset_mapping"]):
                if c1 > c0 and not (c1 <= smi_char_start or c0 >= smi_char_end):
                    smi_tok_indices.append(t_i)
                    bpe_smi_tokens.append(
                        {
                            "token": tokenizer.convert_ids_to_tokens(int(enc["input_ids"][t_i])),
                            "rel_start": max(0, int(c0) - smi_char_start),
                            "rel_end": min(len(smi), int(c1) - smi_char_start),
                            "relp_l1": float(tok_l1[t_i]),
                        }
                    )

            aligned = align_bpe_tokens_to_smiles_atoms(smi, bpe_smi_tokens, verify_rdkit=True)
            smarts_groups = match_smarts_functional_groups(smi, aligned["atom_relp_share"])
            for sg in smarts_groups:
                smarts_enrich_pool.setdefault(sg["group"], []).append(float(sg["enrichment_over_mean_atom"]))

            # Measure global attention layer v_proj binding on first 12 compounds
            if r_i < 12 and smi_tok_indices:
                vb = _measure_layerwise_vproj_smiles_binding(
                    model, ids_up, (smi_tok_indices[0], smi_tok_indices[-1] + 1), tgt_tid
                )
                vproj_binding_accum.append(np.array([x["v_proj_smiles_grad_frob"] for x in vb], dtype=np.float64))
                if not vproj_layer_meta:
                    vproj_layer_meta = [
                        {"layer_idx": x["layer_idx"], "layer_type": x["layer_type"], "is_kv_shared": x["is_kv_shared"]}
                        for x in vb
                    ]

            # Strict causal faithfulness ablation: top-PLE-RelP vs token-length-matched low-PLE-RelP edit
            abl_pair = generate_causal_relp_ablation_pair(
                smi, aligned["atom_relp_share"], token_len_fn=_smiles_bpe_len
            )
            causal_rec: dict[str, Any] | None = None
            if abl_pair is not None:
                hi_e = abl_pair["high_relp_edit"]
                lo_e = abl_pair["low_relp_edit"]
                abl_out: dict[str, dict[str, float]] = {}
                for tag, ed in (("high", hi_e), ("low", lo_e)):
                    p_ed = _build_cellgemma_drug_prompt(
                        drug_name=NEUTRAL_DRUG_ID_CONTROL,
                        smiles=ed["edited_smiles"],
                        concentration=comp["concentration"],
                        source_sentence=src_s,
                        mean_global_sentence=mg_s,
                        wrap_turn=True,
                    )
                    ids_ed = tokenizer(p_ed, return_tensors="pt", add_special_tokens=False)["input_ids"].to(device)
                    tb_ed = _two_branch_forward_with_l23(model, ids_ed, plus_id, minus_id, gene_ids, l23_idx)
                    s_ed = tb_ed["signed_scores"].cpu().numpy().astype(np.float32)[shared_cg_idx]
                    u_ed = tb_ed["up_logits"].cpu().numpy().astype(np.float32)
                    r_ed = float(rowwise_pearson(signed_orig[None, :], s_ed[None, :])[0])
                    abl_out[tag] = {
                        "target_logit_abs_delta": abs(float(u_ed[tgt_cg_idx]) - orig_tgt_logit),
                        "target_logit_signed_delta": float(u_ed[tgt_cg_idx]) - orig_tgt_logit,
                        "transcriptome_shift_1_minus_r": 1.0 - r_ed,
                        "transcriptome_shift_l2": float(np.linalg.norm(signed_orig - s_ed)),
                    }
                causal_rec = {
                    "high_edit_kind": hi_e["edit_kind"],
                    "high_edited_smiles": hi_e["edited_smiles"],
                    "high_modified_atoms": hi_e["modified_atoms"],
                    "high_relp_sum": float(hi_e["relp_sum"]),
                    "high_token_len": int(hi_e["token_len"]),
                    "low_edit_kind": lo_e["edit_kind"],
                    "low_edited_smiles": lo_e["edited_smiles"],
                    "low_modified_atoms": lo_e["modified_atoms"],
                    "low_relp_sum": float(lo_e["relp_sum"]),
                    "low_token_len": int(lo_e["token_len"]),
                    "token_len_gap": int(abl_pair["token_len_gap"]),
                    "atom_count_gap": int(abl_pair["atom_count_gap"]),
                    "relp_sum_ratio": float(abl_pair["relp_sum_ratio"]),
                    "high_target_logit_abs_delta": abl_out["high"]["target_logit_abs_delta"],
                    "low_target_logit_abs_delta": abl_out["low"]["target_logit_abs_delta"],
                    "high_transcriptome_shift_1_minus_r": abl_out["high"]["transcriptome_shift_1_minus_r"],
                    "low_transcriptome_shift_1_minus_r": abl_out["low"]["transcriptome_shift_1_minus_r"],
                    "high_transcriptome_shift_l2": abl_out["high"]["transcriptome_shift_l2"],
                    "low_transcriptome_shift_l2": abl_out["low"]["transcriptome_shift_l2"],
                }

            mol2d = export_mol_2d_graph(smi)
            relp_rows.append(
                {
                    "compound_idx": int(c_idx),
                    "sm_name": comp["sm_name"],
                    "moa": comp["moa"],
                    "stratum": comp["stratum"],
                    "parent_smiles": smi,
                    "target_gene": tgt_gene,
                    "target_gene_source": tgt_source,
                    "target_wet_logfc": float(wet_lfc[tgt_local_idx]),
                    "target_wet_clipped_sign_log10p": float(wet_clip[tgt_local_idx]),
                    "target_orig_up_logit": orig_tgt_logit,
                    "ple_relevance_share_l1": ple_share,
                    "smiles_relp_share_of_prompt": float(
                        aligned["total_smiles_relp_l1"] / max(float(tok_l1.sum()), 1e-12)
                    ),
                    "alignment": aligned,
                    "smarts_groups": smarts_groups[:8],
                    "mol2d": mol2d,
                    "causal_ablation": causal_rec,
                }
            )
            if (r_i + 1) % 5 == 0 or (r_i + 1) == len(selected_relp):
                c_msg = (
                    f"hi/lo_dlogit={causal_rec['high_target_logit_abs_delta']:.3f}/{causal_rec['low_target_logit_abs_delta']:.3f}"
                    if causal_rec
                    else "no_abl"
                )
                print(
                    f"  [PLE-RelP] {r_i + 1}/{len(selected_relp)} {comp['sm_name']} -> +{tgt_gene} ({c_msg})",
                    flush=True,
                )
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        # Aggregate causal faithfulness stats across all compounds with valid ablation pairs
        valid_abl = [r["causal_ablation"] for r in relp_rows if r["causal_ablation"] is not None]
        causal_stats = {
            "n_valid_pairs": len(valid_abl),
            "mean_token_len_gap": float(np.mean([a["token_len_gap"] for a in valid_abl])) if valid_abl else 0.0,
            "mean_atom_count_gap": float(np.mean([a["atom_count_gap"] for a in valid_abl])) if valid_abl else 0.0,
            "target_logit_abs_delta": paired_wilcoxon_and_bootstrap(
                [a["high_target_logit_abs_delta"] for a in valid_abl],
                [a["low_target_logit_abs_delta"] for a in valid_abl],
                seed=seed,
            )
            if valid_abl
            else {},
            "transcriptome_shift_1_minus_r": paired_wilcoxon_and_bootstrap(
                [a["high_transcriptome_shift_1_minus_r"] for a in valid_abl],
                [a["low_transcriptome_shift_1_minus_r"] for a in valid_abl],
                seed=seed,
            )
            if valid_abl
            else {},
            "transcriptome_shift_l2": paired_wilcoxon_and_bootstrap(
                [a["high_transcriptome_shift_l2"] for a in valid_abl],
                [a["low_transcriptome_shift_l2"] for a in valid_abl],
                seed=seed,
            )
            if valid_abl
            else {},
        }

        # Aggregate v_proj layer binding across the 12 audited compounds
        if vproj_binding_accum:
            vb_mean = np.mean(np.stack(vproj_binding_accum, axis=0), axis=0)
            vb_layers = [
                {
                    **meta_l,
                    "mean_v_proj_smiles_grad_frob": float(vb_mean[i]),
                }
                for i, meta_l in enumerate(vproj_layer_meta)
            ]
            global_write_profile = {
                f"L{r['layer_idx']}": r["mean_v_proj_smiles_grad_frob"]
                for r in vb_layers
                if r["layer_type"] == "full_attention" and not r["is_kv_shared"]
            }
            shared_max_v = max((r["mean_v_proj_smiles_grad_frob"] for r in vb_layers if r["is_kv_shared"]), default=0.0)
            peak_layer = max(vb_layers, key=lambda r: r["mean_v_proj_smiles_grad_frob"])["layer_idx"]
        else:
            vb_layers, global_write_profile, shared_max_v, peak_layer = [], {}, 0.0, -1

        smarts_summary = sorted(
            [
                {
                    "group": g,
                    "n_compounds": len(vals),
                    "mean_enrichment": float(np.mean(vals)),
                    "median_enrichment": float(np.median(vals)),
                }
                for g, vals in smarts_enrich_pool.items()
                if len(vals) >= 2
            ],
            key=lambda x: -x["mean_enrichment"],
        )

        stage_d_summary = {
            "schema_version": CHEMBENCH_SCHEMA_VERSION,
            "created_utc": utc_iso(),
            "cell_type": primary_ct,
            "euler_anchor_drug": anchor_comp["sm_name"],
            "euler_anchor_target_gene": anch_top_gene,
            "euler_ple_half_rule": dataclasses.asdict(euler_ple),
            "euler_stock_no_ple": dataclasses.asdict(euler_stock),
            "n_compounds_attributed": len(relp_rows),
            "mean_ple_relevance_share_l1": float(np.mean([r["ple_relevance_share_l1"] for r in relp_rows])),
            "mean_multi_atom_bpe_token_fraction": float(
                np.mean([r["alignment"]["multi_atom_bpe_token_fraction"] for r in relp_rows])
            ),
            "causal_faithfulness": causal_stats,
            "global_layer_vproj_binding": {
                "n_compounds": len(vproj_binding_accum),
                "peak_layer_idx": int(peak_layer),
                "global_write_layers": global_write_profile,
                "kv_shared_max_v_proj_frob": float(shared_max_v),
                "all_layers": vb_layers,
            },
            "smarts_enrichment_summary": smarts_summary,
            "compounds": relp_rows,
        }
        atomic_write_json(stage_d_path, stage_d_summary)

    # =========================================================================
    # STAGE E (`H_CB5`): OOD / Generalization Diagnostic (OP3 vs Tahoe vs Parse vs OOD Peptides)
    # =========================================================================
    stage_e_path = out_dir / "stage_e_ood_diagnostic.json"
    if resume and stage_e_path.exists():
        print("[CB1] Resuming Stage E OOD diagnostic from disk...", flush=True)
        stage_e_summary = json.loads(stage_e_path.read_text(encoding="utf-8"))
    else:
        print("[CB1] Stage E (`H_CB5`): Pathway ratio & L23 norm across OP3 vs Tahoe, Parse, and OOD peptides...", flush=True)
        # 1. All 144 OP3 PBMC drugs on primary_ct (already computed in Stage A!)
        op3_ratios = pathway_ratio_by_ct[primary_ct].astype(np.float64)
        op3_l23 = l23_norm_by_ct[primary_ct].astype(np.float64)
        op3_wet_r = rowwise_pearson(bundle.de_logfc[primary_ct], cg_signed_by_ct[primary_ct])

        # 2. In-domain Tahoe-100M A549 baseline (n=16 verified Tahoe drugs on official A549 control)
        ctrl_path = hf_hub_download(repo_id=model_id, filename="controls_sample.json")
        ctrl_data = json.loads(pathlib.Path(ctrl_path).read_text(encoding="utf-8"))
        tahoe_block = ctrl_data["tahoe"]
        genes_tahoe = [g.upper() for g in tahoe_block["genes"]]
        a549_cell = tahoe_block["cells"][0]
        a549_src = str(a549_cell["prompt_sentence"])
        a549_expr = np.asarray(a549_cell["expression"], dtype=np.float32)
        a549_mv = np.asarray([md_tahoe.get(g, 0.0) for g in genes_tahoe], dtype=np.float32)
        a549_mg = format_top_genes_sentence(np.maximum(0.0, a549_expr + a549_mv), genes_tahoe, k=1000)

        tahoe_rows: list[dict[str, Any]] = []
        for info in TAHOE_VERIFIED_DRUGS[:16]:
            p = _build_cellgemma_drug_prompt(
                drug_name=NEUTRAL_DRUG_ID_CONTROL,
                smiles=str(info["smiles"]),
                concentration="0.5 uM",
                source_sentence=a549_src,
                mean_global_sentence=a549_mg,
                wrap_turn=True,
            )
            ids = tokenizer(p, return_tensors="pt", add_special_tokens=False)["input_ids"].to(device)
            tb = _two_branch_forward_with_l23(model, ids, plus_id, minus_id, gene_ids, l23_idx)
            pr = _compute_pathway_ratio_from_signed(tb["signed_scores"].cpu().numpy(), cg_gene_to_idx)
            tahoe_rows.append(
                {
                    "name": str(info["canonical"]),
                    "conserved_to_cancer_cycle_ratio": float(pr["conserved_to_cancer_cycle_ratio"]),
                    "l23_norm": float(tb["l23_norm"]),
                }
            )

        # 3. In-domain Parse PBMC cytokines (n=8 on OP3 Myeloid PBMC control)
        parse_rows: list[dict[str, Any]] = []
        src_pbmc = source_sent_by_ct[primary_ct]
        mg_pbmc = mean_global_sent_by_ct[primary_ct]
        for lig in list(MODE_A_PARSE_LIGANDS.keys())[:8]:
            if lig.upper() not in kg_dict:
                continue
            ptxt = format_cytokine_perturbation_text([lig], kg_dict)
            p = build_perturbation_prompt(
                perturbation_text=ptxt,
                source_sentence=src_pbmc,
                mean_global_sentence=mg_pbmc,
                wrap_turn=True,
            )
            ids = tokenizer(p, return_tensors="pt", add_special_tokens=False)["input_ids"].to(device)
            tb = _two_branch_forward_with_l23(model, ids, plus_id, minus_id, gene_ids, l23_idx)
            pr = _compute_pathway_ratio_from_signed(tb["signed_scores"].cpu().numpy(), cg_gene_to_idx)
            parse_rows.append(
                {
                    "name": lig,
                    "conserved_to_cancer_cycle_ratio": float(pr["conserved_to_cancer_cycle_ratio"]),
                    "l23_norm": float(tb["l23_norm"]),
                }
            )

        # 4. OOD peptide negative controls (n=8 CW1 peptides on OP3 Myeloid PBMC control, name-only no SMILES)
        ood_rows: list[dict[str, Any]] = []
        for pep in MODE_B_OOD_PEPTIDE_NAMES:
            p = _build_cellgemma_drug_prompt(
                drug_name=str(pep),
                smiles=None,
                concentration="1.0 uM",
                source_sentence=src_pbmc,
                mean_global_sentence=mg_pbmc,
                wrap_turn=True,
            )
            ids = tokenizer(p, return_tensors="pt", add_special_tokens=False)["input_ids"].to(device)
            tb = _two_branch_forward_with_l23(model, ids, plus_id, minus_id, gene_ids, l23_idx)
            pr = _compute_pathway_ratio_from_signed(tb["signed_scores"].cpu().numpy(), cg_gene_to_idx)
            ood_rows.append(
                {
                    "name": str(pep),
                    "conserved_to_cancer_cycle_ratio": float(pr["conserved_to_cancer_cycle_ratio"]),
                    "l23_norm": float(tb["l23_norm"]),
                }
            )

        ood_ratios = np.array([r["conserved_to_cancer_cycle_ratio"] for r in ood_rows], dtype=np.float64)
        ood_l23 = np.array([r["l23_norm"] for r in ood_rows], dtype=np.float64)
        auroc_ratio = compute_auroc(op3_ratios, ood_ratios)
        auroc_l23_hi = compute_auroc(op3_l23, ood_l23)
        auroc_l23_best = max(auroc_l23_hi, 1.0 - auroc_l23_hi)

        # Stratified OP3 medians
        op3_strata_stats: dict[str, Any] = {}
        for st in ("unseen_all_checked", "l1000_only_to_pbmc", "scrna_cancer_seen_to_pbmc"):
            idx_st = [i for i, c in enumerate(bundle.compounds) if c["stratum"] == st]
            if idx_st:
                op3_strata_stats[st] = {
                    "n": len(idx_st),
                    "median_pathway_ratio": float(np.median(op3_ratios[idx_st])),
                    "median_l23_norm": float(np.median(op3_l23[idx_st])),
                }

        stage_e_summary = {
            "schema_version": CHEMBENCH_SCHEMA_VERSION,
            "created_utc": utc_iso(),
            "cell_type": primary_ct,
            "op3_all144": {
                "n": int(len(op3_ratios)),
                "median_pathway_ratio": float(np.median(op3_ratios)),
                "mean_pathway_ratio": float(np.mean(op3_ratios)),
                "median_l23_norm": float(np.median(op3_l23)),
                "mean_l23_norm": float(np.mean(op3_l23)),
                "spearman_ratio_vs_wet_pearson": spearman_1d(op3_ratios, op3_wet_r),
                "spearman_l23_norm_vs_wet_pearson": spearman_1d(op3_l23, op3_wet_r),
                "by_stratum": op3_strata_stats,
            },
            "tahoe_a549_baseline": {
                "n": len(tahoe_rows),
                "median_pathway_ratio": float(np.median([r["conserved_to_cancer_cycle_ratio"] for r in tahoe_rows])),
                "median_l23_norm": float(np.median([r["l23_norm"] for r in tahoe_rows])),
                "rows": tahoe_rows,
            },
            "parse_pbmc_cytokine_baseline": {
                "n": len(parse_rows),
                "median_pathway_ratio": float(np.median([r["conserved_to_cancer_cycle_ratio"] for r in parse_rows]))
                if parse_rows
                else 0.0,
                "median_l23_norm": float(np.median([r["l23_norm"] for r in parse_rows])) if parse_rows else 0.0,
                "rows": parse_rows,
            },
            "ood_peptide_negative_controls": {
                "n": len(ood_rows),
                "median_pathway_ratio": float(np.median(ood_ratios)),
                "median_l23_norm": float(np.median(ood_l23)),
                "rows": ood_rows,
            },
            "op3_vs_ood_peptides": {
                "pathway_ratio_auroc": float(auroc_ratio),
                "l23_norm_auroc_directional": float(auroc_l23_hi),
                "l23_norm_auroc_max_dir": float(auroc_l23_best),
                "auroc_gap_ratio_minus_l23": float(auroc_ratio - auroc_l23_best),
            },
        }
        atomic_write_json(stage_e_path, stage_e_summary)

    # =========================================================================
    # Literal Hypothesis Grading (`H_CB1`..`H_CB5`) Strictly Against Frozen `SPEC.md`
    # =========================================================================
    pool_lfc = stage_a_results["by_target_layer"]["logFC"]["pooled_core_4pbmc"]
    pool_clip = stage_a_results["by_target_layer"]["clipped_sign_log10_pval"]["pooled_core_4pbmc"]

    # H_CB1 checks
    zs_lfc_p = pool_lfc["cellgemma_zeroshot_l41_signed"]["pearson_delta"]
    h1_c1 = zs_lfc_p["value"] > 0.08 and zs_lfc_p["lo"] > 0.05
    d_mrrmse_clip = pool_clip["paired_tests"]["cg_cal_vs_mean_shift_mrrmse"]
    d_pear_clip = pool_clip["paired_tests"]["cg_cal_vs_mean_shift_pearson"]
    h1_c2 = (
        d_mrrmse_clip["mean_diff"] < -0.005
        and d_mrrmse_clip["ci_hi"] < 0.0
        and d_pear_clip["mean_diff"] > 0.0
        and d_pear_clip["ci_lo"] > 0.0
    )
    ar_rho = max(
        ar_summary["l41_vs_ar_agreement"]["mean_spearman_vs_greedy"],
        ar_summary["l41_vs_ar_agreement"]["mean_spearman_vs_sample3"],
    )
    hyb_vs_rg_p = pool_clip["paired_tests"]["hybrid_vs_morgan_ridge_pearson"]
    cg_vs_rg_p = pool_clip["paired_tests"]["cg_cal_vs_morgan_ridge_pearson"]
    h1_c3 = (ar_rho >= 0.50) and (
        (hyb_vs_rg_p["mean_diff"] > 0.0 and hyb_vs_rg_p["ci_lo"] > 0.0)
        or (cg_vs_rg_p["mean_diff"] > 0.0)
    )
    h1_pass = bool(h1_c1 and h1_c2 and h1_c3)

    # H_CB2 checks
    b_ov = stage_b_summary["overall"]
    b_p_neut_vs_name = stage_b_summary["paired_tests"]["neutral_smiles_vs_name_only_wet_pearson"]
    h2_c1 = (
        b_ov["mean_spearman_neutral_vs_both"] >= 0.70
        and b_ov["mean_jaccard50_neutral_vs_both"] >= 0.50
        and b_p_neut_vs_name["mean_diff"] > 0.0
        and b_p_neut_vs_name["wilcoxon_p"] < 0.05
    )
    h2_c2 = b_ov["mean_deg_flip_rate_swapped_name"] < 0.35
    h2_pass = bool(h2_c1 and h2_c2)

    # H_CB3 checks (at least 2 of 3 sub-bars pass, and sub-bar B must pass)
    c_mmp = stage_c_summary["real_mmp_pairs"]["tanimoto_ge_045"]
    h3_a = bool(c_mmp["cg_vs_wet_spearman"] >= 0.20 and c_mmp["cg_vs_wet_p"] < 0.05)
    c_wh = stage_c_summary["warhead_knockouts"].get("paired_shift_1_minus_r", {})
    h3_b = bool(
        c_wh.get("wilcoxon_p", 1.0) < 0.05
        and c_wh.get("median_ratio", 0.0) >= 1.5
        and c_wh.get("mean_diff", 0.0) > 0.0
    )
    c_ch = stage_c_summary["stereoisomers"]
    h3_c = bool(c_ch["median_shift_l2"] > 0.05 and c_ch["median_shift_1_minus_r"] > 0.005)
    h3_pass = bool(h3_b and (int(h3_a) + int(h3_b) + int(h3_c) >= 2))

    # H_CB4 checks
    d_ep = stage_d_summary["euler_ple_half_rule"]
    d_es = stage_d_summary["euler_stock_no_ple"]
    h4_c1 = bool(d_ep["rel_err"] < 1e-5 and d_ep["fwd_max_diff"] < 1e-5 and d_es["rel_err"] > 1e-2)
    cf_logit = stage_d_summary["causal_faithfulness"].get("target_logit_abs_delta", {})
    cf_trans = stage_d_summary["causal_faithfulness"].get("transcriptome_shift_1_minus_r", {})
    h4_c2_logit = bool(
        cf_logit.get("wilcoxon_p", 1.0) < 0.05
        and cf_logit.get("ci_lo", -1.0) > 0.0
        and cf_logit.get("median_ratio", 0.0) >= 1.3
    )
    h4_c2_trans = bool(
        cf_trans.get("wilcoxon_p", 1.0) < 0.05
        and cf_trans.get("ci_lo", -1.0) > 0.0
        and cf_trans.get("median_ratio", 0.0) >= 1.3
    )
    h4_c2 = bool(h4_c2_logit or h4_c2_trans)
    h4_pass = bool(h4_c1 and h4_c2)

    # H_CB5 checks
    e_sep = stage_e_summary["op3_vs_ood_peptides"]
    h5_pass = bool(e_sep["pathway_ratio_auroc"] >= 0.85 and e_sep["auroc_gap_ratio_minus_l23"] >= 0.15)

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    vram_gb = (
        round(float(torch.cuda.get_device_properties(0).total_memory) / (1024**3), 2)
        if torch.cuda.is_available()
        else 0.0
    )
    master = {
        "schema_version": CHEMBENCH_SCHEMA_VERSION,
        "created_utc": utc_iso(),
        "is_synthetic": False,
        "model_id": model_id,
        "device": str(device),
        "gpu_name": gpu_name,
        "gpu_vram_gb": vram_gb,
        "dtype": str(dtype).replace("torch.", ""),
        "wall_seconds": round(time.perf_counter() - t_start, 2),
        "n_compounds": n_comp,
        "eval_cell_types": eval_cell_types,
        "n_shared_hgnc_genes": len(bundle.genes),
        "overlap_counts": manifest["overlap_summary"],
        "grades": {
            "H_CB1": {
                "status": "PASS" if h1_pass else "FAIL",
                "sub_c1_zeroshot_logfc_pearson": h1_c1,
                "sub_c2_beats_mean_shift_mrrmse_and_pearson": h1_c2,
                "sub_c3_ar_agreement_and_ecfp4_value_add": h1_c3,
            },
            "H_CB2": {
                "status": "PASS" if h2_pass else "FAIL",
                "sub_c1_smiles_dominates_name_only": h2_c1,
                "sub_c2_swapped_flip_below_35pct": h2_c2,
            },
            "H_CB3": {
                "status": "PASS" if h3_pass else "FAIL",
                "sub_a_real_mmp_spearman": h3_a,
                "sub_b_warhead_gt_spectator": h3_b,
                "sub_c_chiral_inversion_detected": h3_c,
            },
            "H_CB4": {
                "status": "PASS" if h4_pass else "FAIL",
                "sub_c1_fp32_euler_conservation": h4_c1,
                "sub_c2_causal_ablation_faithfulness": h4_c2,
                "sub_c2_target_logit_passed": h4_c2_logit,
                "sub_c2_transcriptome_passed": h4_c2_trans,
            },
            "H_CB5": {
                "status": "PASS" if h5_pass else "FAIL",
                "pathway_ratio_auroc": e_sep["pathway_ratio_auroc"],
                "auroc_gap_over_l23": e_sep["auroc_gap_ratio_minus_l23"],
            },
        },
        "headlines": {
            "op3_zeroshot_l41_logfc_pearson": zs_lfc_p["value"],
            "op3_oof_cg_clipped_mrrmse": pool_clip["cellgemma_oof_calibrated"]["mrrmse"]["value"],
            "op3_oof_meanshift_clipped_mrrmse": pool_clip["mean_shift_oof"]["mrrmse"]["value"],
            "op3_oof_ecfp4_ridge_clipped_mrrmse": pool_clip["morgan_ecfp4_ridge_oof"]["mrrmse"]["value"],
            "op3_oof_hybrid_clipped_mrrmse": pool_clip["hybrid_cellgemma_ecfp4_oof"]["mrrmse"]["value"],
            "op3_oof_cg_clipped_pearson": pool_clip["cellgemma_oof_calibrated"]["pearson_delta"]["value"],
            "op3_oof_ecfp4_ridge_clipped_pearson": pool_clip["morgan_ecfp4_ridge_oof"]["pearson_delta"]["value"],
            "op3_oof_hybrid_clipped_pearson": pool_clip["hybrid_cellgemma_ecfp4_oof"]["pearson_delta"]["value"],
            "ar_l41_spearman": ar_rho,
            "name_vs_smiles_swapped_flip_rate": b_ov["mean_deg_flip_rate_swapped_name"],
            "mmp_045_cg_vs_wet_spearman": c_mmp["cg_vs_wet_spearman"],
            "warhead_vs_spectator_median_ratio": c_wh.get("median_ratio", 0.0),
            "chiral_median_shift_1_minus_r": c_ch["median_shift_1_minus_r"],
            "fp32_ple_euler_rel_err": d_ep["rel_err"],
            "fp32_stock_euler_rel_err": d_es["rel_err"],
            "causal_ablation_logit_ratio": cf_logit.get("median_ratio", 0.0),
            "causal_ablation_logit_p": cf_logit.get("wilcoxon_p", 1.0),
            "causal_ablation_trans_ratio": cf_trans.get("median_ratio", 0.0),
            "causal_ablation_trans_p": cf_trans.get("wilcoxon_p", 1.0),
            "ood_pathway_ratio_auroc": e_sep["pathway_ratio_auroc"],
        },
    }
    atomic_write_json(out_dir / "chembench_summary.json", master)
    print(f"[CB1] DONE in {master['wall_seconds']}s! Grades: { {k: v['status'] for k, v in master['grades'].items()} }", flush=True)
    return master


def main() -> None:
    configure_blas_threads(8)
    parser = argparse.ArgumentParser(description="CellGemma Chemistry Benchmark (CB1) Runner.")
    parser.add_argument("--dryrun-synthetic", action="store_true", help="Run synthetic mini-Gemma4 Gate-2/2.5 dryrun")
    parser.add_argument("--model-id", type=str, default="google/cellgemma-e4b")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--dtype", type=str, default="float32")
    parser.add_argument("--fp32-euler-anchor", action="store_true")
    parser.add_argument("--n-ar-compounds", type=int, default=24)
    parser.add_argument("--n-name-vs-smiles", type=int, default=48)
    parser.add_argument("--n-relp-compounds", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--cache-dir", type=pathlib.Path, default=pathlib.Path("/tmp/cb1_data_cache"))
    parser.add_argument("--out-dir", type=pathlib.Path, required=True)
    args = parser.parse_args()

    dtype = _parse_dtype(args.dtype)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.dryrun_synthetic:
        res = _run_synthetic_chembench(
            device=args.device,
            dtype=dtype,
            out_dir=args.out_dir,
            seed=args.seed,
        )
        print(
            f"[CB1 dryrun] verdict={res['overall_verdict']} "
            f"euler_ple={res['euler_ple_half_rule']['rel_err']:.3e} "
            f"v_shared_max={res['v_proj_shared_max_frob']:.3e}"
        )
        if res["overall_verdict"] != "PASS":
            raise SystemExit(1)
    else:
        _run_live_chembench(
            model_id=args.model_id,
            device=args.device,
            dtype=dtype,
            out_dir=args.out_dir,
            cache_dir=args.cache_dir,
            fp32_euler_anchor=args.fp32_euler_anchor,
            n_ar_compounds=args.n_ar_compounds,
            n_name_vs_smiles=args.n_name_vs_smiles,
            n_relp_compounds=args.n_relp_compounds,
            seed=args.seed,
            resume=args.resume,
        )


if __name__ == "__main__":
    main()
