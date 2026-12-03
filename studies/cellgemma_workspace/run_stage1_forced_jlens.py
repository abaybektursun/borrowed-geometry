"""Stage-1 Forced-J++ Two-Branch Lens Fit, Ostrow Coherence, & PLE-vs-Residual Division of Labor (`CW1`).

Supports both:
  1. `--dryrun-synthetic --device {cpu,cuda} --dtype {float32,bfloat16}` on a real mini `Gemma4ForCausalLM`
     (active PLE gates, 5:1 sliding:full attention, cross-layer KV sharing, softcapping=30.0).
  2. Live `google/cellgemma-e4b` execution on cloud GPU with `--resume`, `configure_blas_threads(8)`,
     `model.requires_grad_(False)`, `logits_to_keep=1`, and strict `allow_nan=False` atomic JSON writes.

Produces:
  - `<out-dir>/stage1_forced_jlens.pt`: Compact fitted two-branch (`+`/`-`) post-`self.norm`
    `Forced-J++` expert Jacobians (`E=8` k-means clusters in PCA-64 space, condensed via
    `condense_expert_jacobians_linearized`) across global layers, plus cached readouts and
    Layer-23 `Source:`/`Target:` states for Stage 2 (`run_stage2_jdecode_bio.py`).
  - `<out-dir>/stage1_summary.json`: Lightweight summary containing:
      (a) Out-of-fold held-out top-50 DEG recall & tie-aware Spearman of condensed `Forced-J++`
          vs uniform-expert J-Lens vs single-layer Logit Lens (both `+` and `-` branches + signed).
      (b) Ostrow et al. (`arXiv:2610.31955`) telescoping coherence factors `(a, rho_tau, rho_c)`
          across short lags (`tau <= 256`) vs long lags (`tau > 2000`) vs lag-shuffled nulls.
      (c) Objective PLE-vs-Residual Division-of-Labor test: curved dose-response manifold
          curvature & intrinsic dimension across `Tahoe` concentration ladders (`0.05 -> 0.5 -> 5.0 uM`)
          in residual space (`L17/L23`) vs static PLE forcing share + functional sparsity sweep
          (`50%, 75%, 90%` weak MLP neuron ablation on global layers vs matched random ablation).
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import pathlib
import time
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from studies.cellgemma_workspace.forced_jlens import (
    condense_expert_jacobians_linearized,
    ostrow_coherence_factors,
    select_global_layer_indices,
)
from studies.cellgemma_workspace.personal_profile import MODE_A_PARSE_LIGANDS, TAHOE_VERIFIED_DRUGS
from studies.cellgemma_workspace.ple_relp import (
    _get_text_backbone,
    build_synthetic_gemma4_e4b,
    compute_uncancelled_ple_share,
    ple_relp_context,
    prepare_gemma4_ple_leaves,
)
from studies.cellgemma_workspace.run_stage0_diagnostic import (
    OFFICIAL_CELLGEMMA_PREAMBLE,
    _build_cellgemma_drug_prompt,
    _locate_substring_token_span,
    _parse_dtype,
    _spearman_1d,
)
from studies.cellgemma_workspace.schema import SCHEMA_VERSION, atomic_write_json, utc_iso
from studies.keygraft.lib.v4_utils import (
    configure_blas_threads,
    resolve_linalg_device,
    spectral_effective_rank_and_e8_gram,
)

TAHOE_CONCENTRATION_LADDER: tuple[str, ...] = ("0.05 uM", "0.5 uM", "5.0 uM")

CANONICAL_K562_KNOCKDOWNS: tuple[str, ...] = (
    "MYC",
    "TP53",
    "GATA1",
    "RPS6",
    "MTOR",
    "STAT1",
    "RELA",
    "CDK4",
    "BCL2",
    "HSPA5",
    "EIF2AK3",
    "NFE2L2",
    "ATF4",
    "DDIT3",
    "XBP1",
    "E2F1",
)

IFNG_ANCHOR_DEGS: frozenset[str] = frozenset(
    {
        "IDO1",
        "CXCL11",
        "FMNL2",
        "CXCL9",
        "CXCL10",
        "GBP4",
        "GBP1",
        "WARS1",
        "CD83",
        "STAT1",
        "IRF1",
        "TAP1",
    }
)

CANONICAL_PBMC_SUBTYPES: tuple[str, ...] = ("CD14_Mono", "CD4_Memory", "CD8_Memory", "NK")

# Locked from Stage-0 live GPU verification on Parse_10K CD14 Mono IFNG (#1 IDO1, #2 CXCL11, #4 CXCL9):
# official README.md bare `kg[sym].strip()` without any extra prefix.
DEFAULT_CYTOKINE_PREFIX: str = ""


def compute_centered_signed_gene_scores(up_logits: torch.Tensor, dn_logits: torch.Tensor) -> torch.Tensor:
    """Centered zero-offset signed gene score `logp_up - logp_dn` (avoids slot-0 `prob('+')=1.0` +28 nat bias).

    Stage-0 live GPU verification confirmed `prob('+') = 1.0`, `prob('-') = 3e-13` at slot 0 after
    `<|turn>model\\n`, so adding `lp_plus - lp_minus` shifts every gene by `+28` nats and destroys
    `-` branch ranking. Keep `+` (`logp_up`) and `-` (`logp_dn`) separate and center their difference.
    """
    diff = torch.log_softmax(up_logits.float(), dim=-1) - torch.log_softmax(dn_logits.float(), dim=-1)
    return diff - diff.mean(dim=-1, keepdim=True)


@dataclasses.dataclass
class StratifiedPromptItem:
    prompt_id: str
    assay: str  # "tahoe" | "parse" | "k562"
    pert_name: str
    pert_group: str
    concentration: str
    cell_label: str
    prompt_text: str | None
    input_ids: torch.Tensor | None  # [1, T] on CPU
    pert_span: tuple[int, int]
    source_span: tuple[int, int]
    ctrl_expr: np.ndarray | None  # [G] float32 aligned to canonical gene universe (optional)
    mean_delta_vec: np.ndarray | None  # [G] float32 aligned to canonical gene universe (optional)


def format_top_genes_sentence(expr_vec: np.ndarray, genes: Sequence[str], k: int = 1000) -> str:
    """Format top-k strictly positive expressed genes, descending, matching official `engine.py`."""
    order = np.argsort(expr_vec)[::-1]
    chosen = [genes[int(i)] for i in order if expr_vec[int(i)] > 0.0][: int(k)]
    return " ".join(chosen)


def build_perturbation_prompt(
    *,
    perturbation_text: str,
    source_sentence: str,
    mean_global_sentence: str,
    wrap_turn: bool = True,
) -> str:
    """Build exact official `google/cellgemma-e4b` prompt for drugs, cytokines, or genetic knockdowns."""
    body = (
        f"{OFFICIAL_CELLGEMMA_PREAMBLE}\n\n"
        f"{perturbation_text}\n\n"
        f"Source: {source_sentence}\n\n"
        f"Mean Global prediction: {mean_global_sentence}\n"
        "Target: "
    )
    if wrap_turn:
        return f"<bos><|turn>user\n{body}<turn|>\n<|turn>model\n"
    return body


def format_cytokine_perturbation_text(
    hgnc_symbols: Sequence[str],
    kg_dict: dict[str, str],
    *,
    prefix: str = DEFAULT_CYTOKINE_PREFIX,
) -> str:
    """Format single or combinatorial cytokine perturbation lines using verbatim `kg_sentences.json`."""
    lines: list[str] = []
    for sym in hgnc_symbols:
        key = sym.upper()
        if key not in kg_dict:
            raise KeyError(f"Cytokine symbol {key!r} missing from kg_sentences.json")
        kg_sent = str(kg_dict[key]).strip()
        if prefix:
            lines.append(f"{prefix}{kg_sent}")
        else:
            lines.append(kg_sent)
    return "\n".join(lines)


def canonicalize_pbmc_subtype(raw_label: str) -> str | None:
    """Map Parse / Dong `.obs['cell_type']` names to canonical PBMC subtype keys."""
    low = raw_label.strip().lower().replace("-", " ").replace("_", " ")
    if "cd14" in low and "mono" in low:
        return "CD14_Mono"
    if "cd4" in low and ("memory" in low or "mem" in low or low == "cd4 t"):
        return "CD4_Memory"
    if "cd8" in low and ("memory" in low or "mem" in low or low == "cd8 t"):
        return "CD8_Memory"
    if low == "nk" or low.startswith("nk ") or "natural killer" in low:
        return "NK"
    return None


def pseudobulk_raw_counts_to_log1p(
    counts_matrix: np.ndarray,
    *,
    k_cells: int = 3,
    target_sum: float = 52998.0,
) -> np.ndarray:
    """Exact CellGemma preprocessing: non-overlapping `k`-cell pseudobulk -> library-size `S` -> `log1p`.

    Args:
        counts_matrix: `[N_cells, G_sub]` raw integer/float UMI counts subsetted to protein-coding genes.
        k_cells: Number of single cells summed per pseudobulk profile (`k=3` for Parse 10M & Dong).
        target_sum: Library-size normalization target (`S=52998.0` for Parse 10M; `S=2856.0` for Dong).
    Returns:
        `[N_pb, G_sub]` `float32` normalized `log1p` expression profiles.
    """
    if counts_matrix.ndim != 2 or counts_matrix.shape[0] < k_cells:
        raise ValueError(f"Need at least k={k_cells} cells, got shape={tuple(counts_matrix.shape)}")
    n_pb = counts_matrix.shape[0] // int(k_cells)
    trimmed = np.asarray(counts_matrix[: n_pb * int(k_cells)], dtype=np.float64)
    pb = trimmed.reshape(n_pb, int(k_cells), counts_matrix.shape[1]).sum(axis=1)  # [N_pb, G_sub]
    row_sums = pb.sum(axis=1, keepdims=True)
    safe_sums = np.where(row_sums > 0.0, row_sums, 1.0)
    normed = pb * (float(target_sum) / safe_sums)
    return np.log1p(np.maximum(normed, 0.0)).astype(np.float32)


def load_parse_pbmc_controls(
    model_id: str,
    *,
    dataset_id: str = "dashingcell/Parse_10K_PBMC_cytokines",
    filename: str = "Parse_10K_PBMC_cytokines.h5ad",
    k_cells: int = 3,
    target_sum: float = 52998.0,
    max_per_subtype: int = 8,
    seed: int = 42,
) -> dict[str, Any]:
    """Stream `dashingcell/Parse_10K_PBMC_cytokines` raw counts and preprocess via exact `k=3, S=52998, log1p`.

    Also loads `decoders/parse/mean_delta_global.json` with strictly uppercased keys.
    Fails loudly if `anndata` is not installed on the execution machine.
    """
    import anndata as ad
    from huggingface_hub import hf_hub_download

    h5ad_path = hf_hub_download(repo_id=dataset_id, filename=filename, repo_type="dataset")
    mean_delta_path = hf_hub_download(repo_id=model_id, filename="decoders/parse/mean_delta_global.json")
    raw_deltas = json.loads(pathlib.Path(mean_delta_path).read_text(encoding="utf-8"))
    mean_deltas = {str(k).upper(): float(v) for k, v in raw_deltas.items()}
    parse_genes = sorted(mean_deltas.keys())
    mean_vec = np.asarray([mean_deltas[g] for g in parse_genes], dtype=np.float32)

    adata = ad.read_h5ad(h5ad_path)
    var_names_upper = [str(g).upper() for g in adata.var_names]
    var_idx_map: dict[str, int] = {}
    for idx, g in enumerate(var_names_upper):
        if g not in var_idx_map:
            var_idx_map[g] = idx

    present_mask = np.asarray([g in var_idx_map for g in parse_genes], dtype=bool)
    present_cols = np.asarray([var_idx_map[g] for g in parse_genes if g in var_idx_map], dtype=np.int64)
    if int(present_mask.sum()) < 5000:
        raise RuntimeError(
            f"Unexpectedly low gene overlap between {dataset_id} and decoders/parse/mean_delta_global.json: "
            f"{int(present_mask.sum())}/{len(parse_genes)}"
        )

    obs = adata.obs
    cond_col = next((c for c in ("cytokine", "treatment", "condition", "perturbation") if c in obs.columns), None)
    if cond_col is None:
        raise KeyError(
            f"Expected 'cytokine', 'treatment', 'condition', or 'perturbation' in Parse_10K obs, got {list(obs.columns)}"
        )
    if "cell_type" not in obs.columns:
        raise KeyError(f"Expected 'cell_type' in Parse_10K obs, got {list(obs.columns)}")

    cond_vals = obs[cond_col].astype(str).str.strip().str.upper()
    pbs_mask = (cond_vals == "PBS").to_numpy()
    ifng_mask = cond_vals.str.contains("IFN").to_numpy()
    if not np.any(pbs_mask):
        raise RuntimeError(f"Zero PBS control cells found in {dataset_id} column {cond_col!r}")

    rng = np.random.default_rng(int(seed))
    x_mat = adata.layers["counts"] if "counts" in adata.layers else adata.X

    def _extract_pseudobulks(cond_mask: np.ndarray) -> dict[str, list[dict[str, Any]]]:
        by_sub: dict[str, list[dict[str, Any]]] = {s: [] for s in CANONICAL_PBMC_SUBTYPES}
        by_sub_fallback: list[dict[str, Any]] = []
        raw_ct_series = obs["cell_type"].astype(str).to_numpy()
        donor_col = next((c for c in ("donor", "donor_id", "sample", "subject") if c in obs.columns), None)
        donor_series = (
            obs[donor_col].astype(str).to_numpy()
            if donor_col is not None
            else np.full(len(obs), "donor_0", dtype=object)
        )
        for sub in CANONICAL_PBMC_SUBTYPES:
            sub_indices = [
                idx
                for idx in np.flatnonzero(cond_mask)
                if canonicalize_pbmc_subtype(str(raw_ct_series[idx])) == sub
            ]
            if len(sub_indices) < k_cells:
                continue
            # Group by donor for clean biological pseudobulks
            by_donor: dict[str, list[int]] = {}
            for idx in sub_indices:
                by_donor.setdefault(str(donor_series[idx]), []).append(int(idx))
            for donor_id in sorted(by_donor.keys()):
                d_idx = np.asarray(by_donor[donor_id], dtype=np.int64)
                if d_idx.size < k_cells:
                    continue
                rng.shuffle(d_idx)
                take = min(d_idx.size, int(max_per_subtype) * int(k_cells))
                sub_x = x_mat[d_idx[:take]][:, present_cols]
                if hasattr(sub_x, "toarray"):
                    sub_x = sub_x.toarray()
                else:
                    sub_x = np.asarray(sub_x)
                pb_present = pseudobulk_raw_counts_to_log1p(sub_x, k_cells=k_cells, target_sum=target_sum)
                for row_i in range(pb_present.shape[0]):
                    full_expr = np.zeros(len(parse_genes), dtype=np.float32)
                    full_expr[present_mask] = pb_present[row_i]
                    baseline = np.maximum(0.0, full_expr + mean_vec)
                    entry = {
                        "subtype": sub,
                        "donor": donor_id,
                        "ctrl_expr": full_expr,
                        "baseline_expr": baseline,
                        "source_sentence": format_top_genes_sentence(full_expr, parse_genes, k=1000),
                        "mean_global_sentence": format_top_genes_sentence(baseline, parse_genes, k=1000),
                    }
                    by_sub[sub].append(entry)
                    if len(by_sub[sub]) >= int(max_per_subtype):
                        break
                if len(by_sub[sub]) >= int(max_per_subtype):
                    break

        # If a subtype was absent by exact name, preserve general PBMC pool for explicit visibility
        if sum(len(v) for v in by_sub.values()) == 0:
            all_idx = np.flatnonzero(cond_mask)
            rng.shuffle(all_idx)
            take = min(all_idx.size, int(max_per_subtype) * int(k_cells))
            sub_x = x_mat[all_idx[:take]][:, present_cols]
            if hasattr(sub_x, "toarray"):
                sub_x = sub_x.toarray()
            else:
                sub_x = np.asarray(sub_x)
            pb_present = pseudobulk_raw_counts_to_log1p(sub_x, k_cells=k_cells, target_sum=target_sum)
            for row_i in range(pb_present.shape[0]):
                full_expr = np.zeros(len(parse_genes), dtype=np.float32)
                full_expr[present_mask] = pb_present[row_i]
                baseline = np.maximum(0.0, full_expr + mean_vec)
                by_sub_fallback.append(
                    {
                        "subtype": "PBMC_Mixed",
                        "donor": "mixed",
                        "ctrl_expr": full_expr,
                        "baseline_expr": baseline,
                        "source_sentence": format_top_genes_sentence(full_expr, parse_genes, k=1000),
                        "mean_global_sentence": format_top_genes_sentence(baseline, parse_genes, k=1000),
                    }
                )
        return by_sub if sum(len(v) for v in by_sub.values()) > 0 else {"PBMC_Mixed": by_sub_fallback}

    pbs_by_subtype = _extract_pseudobulks(pbs_mask)
    ifng_by_subtype = _extract_pseudobulks(ifng_mask) if np.any(ifng_mask) else {}

    return {
        "dataset_id": dataset_id,
        "genes": parse_genes,
        "mean_delta_vec": mean_vec,
        "mean_deltas": mean_deltas,
        "k_cells": int(k_cells),
        "target_sum": float(target_sum),
        "n_pbs_cells": int(pbs_mask.sum()),
        "n_ifng_cells": int(ifng_mask.sum()),
        "n_overlap_genes": int(present_mask.sum()),
        "pbs_by_subtype": pbs_by_subtype,
        "ifng_by_subtype": ifng_by_subtype,
    }


def _select_cytokine_prefix_live(
    model: nn.Module,
    tokenizer: Any,
    kg_dict: dict[str, str],
    gene_ids: torch.Tensor,
    id_to_gene: dict[int, str],
    plus_id: int,
    minus_id: int,
    sample_control: dict[str, Any],
    device: str,
) -> tuple[str, dict[str, float]]:
    """Verify bare `kg['IFNG']` vs `'Cytokine: ' + kg['IFNG']` on real PBS PBMC control against IFN-gamma DEGs."""
    scores: dict[str, float] = {}
    plus_t = torch.tensor([[plus_id]], device=device, dtype=torch.long)
    minus_t = torch.tensor([[minus_id]], device=device, dtype=torch.long)
    for label, pfx in (("bare", ""), ("cytokine_prefix", "Cytokine: ")):
        pert_txt = format_cytokine_perturbation_text(["IFNG"], kg_dict, prefix=pfx)
        prompt = build_perturbation_prompt(
            perturbation_text=pert_txt,
            source_sentence=sample_control["source_sentence"],
            mean_global_sentence=sample_control["mean_global_sentence"],
            wrap_turn=True,
        )
        ids = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)["input_ids"].to(device)
        with torch.no_grad():
            up_l = model(input_ids=torch.cat([ids, plus_t], dim=1), logits_to_keep=1, use_cache=False).logits[
                0, -1, gene_ids
            ].float()
            dn_l = model(input_ids=torch.cat([ids, minus_t], dim=1), logits_to_keep=1, use_cache=False).logits[
                0, -1, gene_ids
            ].float()
            signed = compute_centered_signed_gene_scores(up_l, dn_l)
            top50_plus = {id_to_gene[int(gene_ids[j].item())] for j in torch.topk(up_l, k=50).indices.tolist()}
            top50_signed = {id_to_gene[int(gene_ids[j].item())] for j in torch.topk(signed, k=50).indices.tolist()}
            scores[f"{label}_plus"] = float(len(top50_plus & IFNG_ANCHOR_DEGS) / float(len(IFNG_ANCHOR_DEGS)))
            scores[f"{label}_signed"] = float(len(top50_signed & IFNG_ANCHOR_DEGS) / float(len(IFNG_ANCHOR_DEGS)))
    # Stage-0 live verification locked bare `kg[sym].strip()` (#1 IDO1, #2 CXCL11, #3 FMNL2, #4 CXCL9, #56 CXCL10).
    return DEFAULT_CYTOKINE_PREFIX, scores


def fit_pca_basis_fp64(
    x_mat: torch.Tensor,
    n_components: int,
    *,
    center: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pure-PyTorch `fp64` PCA on `resolve_linalg_device('auto')` returning `(mean, components [k, d], singular_vals)`."""
    if x_mat.ndim != 2 or x_mat.shape[0] < 1:
        raise ValueError(f"Expected 2D non-empty matrix [N, d], got {tuple(x_mat.shape)}")
    linalg_dev = resolve_linalg_device("auto" if x_mat.device.type == "cuda" else x_mat.device)
    with torch.no_grad():
        x64 = x_mat.detach().to(device=linalg_dev, dtype=torch.float64)
        mu = x64.mean(dim=0) if center else torch.zeros(x64.shape[1], device=linalg_dev, dtype=torch.float64)
        xc = x64 - mu.unsqueeze(0)
        _, svals, vh = torch.linalg.svd(xc, full_matrices=False)
        k = min(max(int(n_components), 1), int(vh.shape[0]))
        comps = vh[:k].contiguous()
        sv = svals[:k].contiguous()
    return mu.cpu().float(), comps.cpu().float(), sv.cpu().float()


def kmeans_pp_pytorch(
    x_pca: torch.Tensor,
    n_clusters: int,
    *,
    n_iters: int = 25,
    seed: int = 42,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Deterministic pure-PyTorch k-means++ returning `(assignments [N], centers [K, p])`."""
    n, p = x_pca.shape
    k = min(max(int(n_clusters), 1), n)
    xf = x_pca.detach().float().cpu()
    gen = torch.Generator(device="cpu").manual_seed(int(seed))

    # k-means++ initialization
    centers = torch.empty((k, p), dtype=torch.float32)
    first_idx = int(torch.randint(0, n, (1,), generator=gen).item())
    centers[0] = xf[first_idx]
    min_d2 = torch.full((n,), float("inf"), dtype=torch.float32)
    for c_idx in range(1, k):
        d2 = (xf - centers[c_idx - 1].unsqueeze(0)).pow(2).sum(dim=-1)
        min_d2 = torch.minimum(min_d2, d2)
        total = float(min_d2.sum().item())
        if total <= 1e-12:
            next_idx = int((first_idx + c_idx) % n)
        else:
            probs = min_d2 / total
            next_idx = int(torch.multinomial(probs, 1, generator=gen).item())
        centers[c_idx] = xf[next_idx]

    assignments = torch.zeros(n, dtype=torch.long)
    for _ in range(int(n_iters)):
        dists = torch.cdist(xf, centers, p=2)  # [N, K]
        new_assign = dists.argmin(dim=-1)
        if torch.equal(new_assign, assignments):
            break
        assignments = new_assign
        for c_idx in range(k):
            members = xf[assignments == c_idx]
            if members.shape[0] > 0:
                centers[c_idx] = members.mean(dim=0)
            else:
                # Re-seed empty cluster to farthest point from current centers
                farthest = int(dists.min(dim=-1).values.argmax().item())
                centers[c_idx] = xf[farthest]
    return assignments, centers


def apply_expert_transport(
    h_states: torch.Tensor,
    q_basis: torch.Tensor,
    expert_g: torch.Tensor,
) -> torch.Tensor:
    """Compute exact factored Jacobian transports `T[p, e, d] = (Q @ G_e) @ h_p` without materializing `[E, d, d]`."""
    hf = h_states.detach().float()
    qf = q_basis.detach().float().to(hf.device)  # [d, R]
    gf = expert_g.detach().float().to(hf.device)  # [E, R, d]
    proj_r = torch.einsum("erd,pd->per", gf, hf)  # [P, E, R]
    return torch.einsum("dr,per->ped", qf, proj_r)  # [P, E, d]


def _recall_at_k(pred_scores: torch.Tensor, target_top_idx: torch.Tensor, k: int) -> float:
    k_eff = min(int(k), int(pred_scores.numel()), int(target_top_idx.numel()))
    if k_eff <= 0:
        return 0.0
    pred_top = set(torch.topk(pred_scores.detach().float(), k=k_eff).indices.tolist())
    tgt_top = set(target_top_idx.detach().long()[:k_eff].tolist())
    return float(len(pred_top & tgt_top) / float(len(tgt_top)))


def _entropy_from_logits(logits_1d: torch.Tensor, *, normalize: bool = True) -> float:
    lf = logits_1d.detach().float()
    logp = torch.log_softmax(lf, dim=-1)
    p = torch.exp(logp)
    ent = float(-(p * logp).sum().item())
    if normalize and lf.numel() > 1:
        ent = ent / math.log(float(lf.numel()))
    return max(0.0, ent)


def compute_dose_trajectory_curvature(
    h_low: torch.Tensor,
    h_mid: torch.Tensor,
    h_high: torch.Tensor,
) -> dict[str, float]:
    """Compute discrete turning angle, normalized Menger curvature, and path-to-chord excess for 3-dose trajectory."""
    v1 = (h_mid.detach().float() - h_low.detach().float()).view(-1)
    v2 = (h_high.detach().float() - h_mid.detach().float()).view(-1)
    v13 = (h_high.detach().float() - h_low.detach().float()).view(-1)
    n1 = float(torch.linalg.norm(v1).item())
    n2 = float(torch.linalg.norm(v2).item())
    n13 = float(torch.linalg.norm(v13).item())
    if n1 < 1e-10 or n2 < 1e-10:
        return {
            "turning_angle_rad": 0.0,
            "turning_angle_deg": 0.0,
            "sin_theta": 0.0,
            "path_to_chord_excess": 0.0,
            "step_ratio_hi_over_lo": 0.0,
            "dose_responsiveness_norm": n13 / max(float(torch.linalg.norm(h_mid.detach().float()).item()), 1e-8),
        }
    cos_val = float(torch.dot(v1, v2).item() / (n1 * n2))
    cos_val = max(-1.0, min(1.0, cos_val))
    theta = math.acos(cos_val)
    sin_theta = math.sin(theta)
    path_excess = ((n1 + n2) / max(n13, 1e-10)) - 1.0 if n13 > 1e-10 else 0.0
    mid_norm = max(float(torch.linalg.norm(h_mid.detach().float()).item()), 1e-8)
    return {
        "turning_angle_rad": float(theta),
        "turning_angle_deg": float(math.degrees(theta)),
        "sin_theta": float(sin_theta),
        "path_to_chord_excess": float(max(0.0, path_excess)),
        "step_ratio_hi_over_lo": float(n2 / max(n1, 1e-10)),
        "dose_responsiveness_norm": float(n13 / mid_norm),
    }


def twonn_intrinsic_dimension(x_mat: torch.Tensor) -> float:
    """Facco et al. (2017) TwoNN intrinsic dimension estimator in pure PyTorch (`N / sum(log(r2 / r1))`)."""
    xf = x_mat.detach().float().cpu()
    n = int(xf.shape[0])
    if n < 4:
        return 0.0
    dists = torch.cdist(xf, xf, p=2)
    dists.fill_diagonal_(float("inf"))
    top2 = torch.topk(dists, k=2, dim=-1, largest=False).values
    r1 = top2[:, 0]
    r2 = top2[:, 1]
    valid = (r1 > 1e-8) & (r2 > r1)
    if int(valid.sum().item()) < 2:
        return 0.0
    mu = (r2[valid] / r1[valid]).clamp_min(1.0 + 1e-6)
    denom = float(torch.log(mu).sum().item())
    if denom <= 1e-12:
        return 0.0
    return float(int(valid.sum().item()) / denom)


def build_output_probe_basis(
    h_cal_states: torch.Tensor,
    wu_genes: torch.Tensor,
    n_probes: int,
) -> torch.Tensor:
    """Build leakage-free orthonormal probe basis `Q [d, R]` combining calibration manifold + `W_{U,genes}` SVD."""
    d = int(wu_genes.shape[1])
    r_tot = min(max(int(n_probes), 2), d)
    if r_tot == d:
        return torch.eye(d, dtype=torch.float32)

    r_cal = min(r_tot // 2, int(h_cal_states.shape[0]))
    r_wu = r_tot - r_cal
    blocks: list[torch.Tensor] = []
    if r_cal > 0:
        _, comps_cal, _ = fit_pca_basis_fp64(h_cal_states, r_cal, center=False)
        blocks.append(comps_cal.T)  # [d, r_cal]
    _, comps_wu, _ = fit_pca_basis_fp64(wu_genes, min(r_wu + 8, d), center=False)
    blocks.append(comps_wu.T)
    cat_mat = torch.cat(blocks, dim=1).double()
    q_mat, _ = torch.linalg.qr(cat_mat, mode="reduced")
    return q_mat[:, :r_tot].float().contiguous()


def extract_prompt_two_branch_jacobian_bundle(
    model: nn.Module,
    input_ids: torch.Tensor,
    *,
    plus_id: int,
    minus_id: int,
    gene_ids: torch.Tensor,
    global_layers: Sequence[int],
    kv_shared_start: int,
    pert_span: tuple[int, int],
    source_span: tuple[int, int],
    q_plus: torch.Tensor,
    q_minus: torch.Tensor,
    max_source_tokens: int = 96,
    compute_ple_share: bool = True,
) -> dict[str, Any]:
    """Single-prompt two-branch (`+` and `-`) extraction of post-`self.norm` states and global-layer Jacobians.

    Uses `ple_relp_context` with `retain_graph=True` across the `R` orthonormal basis probes so each branch
    performs ONLY ONE forward pass plus `R` backward VJP sweeps capturing all global layers simultaneously.
    """
    backbone = _get_text_backbone(model)
    device = input_ids.device
    plus_t = torch.tensor([[int(plus_id)]], device=device, dtype=torch.long)
    minus_t = torch.tensor([[int(minus_id)]], device=device, dtype=torch.long)
    ids_plus = torch.cat([input_ids, plus_t], dim=1)
    ids_minus = torch.cat([input_ids, minus_t], dim=1)
    t_out = int(ids_plus.shape[1]) - 1
    p_s, p_e = pert_span
    s_s, s_e = source_span

    # Sign-slot log-priors and sign entropy (logits_to_keep=1 -> minimal VRAM)
    with torch.no_grad():
        sign_logits = model(input_ids=input_ids, logits_to_keep=1, use_cache=False).logits[0, -1].float()
        logp_sign = torch.log_softmax(sign_logits, dim=-1)
        lp_plus = float(logp_sign[int(plus_id)].item())
        lp_minus = float(logp_sign[int(minus_id)].item())
        sign_pair = torch.tensor([lp_plus, lp_minus], dtype=torch.float32)
        sign_entropy = _entropy_from_logits(sign_pair, normalize=True)

    wu_genes = model.lm_head.weight[gene_ids].detach().float()
    softcap = float(getattr(model.config, "final_logit_softcapping", 30.0) or 0.0)
    pre_kv_global = [l_idx for l_idx in global_layers if l_idx < int(kv_shared_start)]
    l23_idx = pre_kv_global[-1] if pre_kv_global else int(global_layers[-1])

    def _run_branch(branch_ids: torch.Tensor, q_mat: torch.Tensor, *, want_ood_probes: bool) -> dict[str, Any]:
        q_dev = q_mat.to(device=device, dtype=torch.float32)  # [d, R]
        r_probes = int(q_dev.shape[1])
        captured_out: dict[int, torch.Tensor] = {}
        handles: list[Any] = []

        def _make_out_hook(layer_idx: int):
            def _hook(_mod: nn.Module, _inp: tuple[Any, ...], out: Any) -> Any:
                if isinstance(out, tuple):
                    node = out[0] + 0.0
                    captured_out[layer_idx] = node
                    return (node, *out[1:])
                node = out + 0.0
                captured_out[layer_idx] = node
                return node

            return _hook

        try:
            for l_idx in global_layers:
                handles.append(backbone.layers[l_idx].register_forward_hook(_make_out_hook(l_idx)))

            h0_leaf, p_tok_leaf = prepare_gemma4_ple_leaves(model, branch_ids)
            with ple_relp_context(model, attn_mode="freeze_qk", ple_mode="half_rule"):
                with torch.enable_grad():
                    out_b = backbone(inputs_embeds=h0_leaf, per_layer_inputs=p_tok_leaf, use_cache=False)
                    h_final = out_b.last_hidden_state[0, t_out]  # post-self.norm!

                    # Single-pass VJP across global layers ONLY (stops at earliest global layer for speed/VRAM)
                    out_nodes = [captured_out[l_idx] for l_idx in global_layers]
                    d_model = int(h_final.shape[-1])
                    g_self_by_layer = {
                        l_idx: torch.zeros((r_probes, d_model), dtype=torch.float32) for l_idx in global_layers
                    }

                    need_extra_ood_sweep = bool(want_ood_probes and compute_ple_share)
                    for r_idx in range(r_probes):
                        scalar = (h_final.float() * q_dev[:, r_idx]).sum()
                        retain = need_extra_ood_sweep or (r_idx < (r_probes - 1))
                        grads = torch.autograd.grad(
                            scalar,
                            out_nodes,
                            retain_graph=retain,
                            allow_unused=True,
                        )
                        for idx_g, l_idx in enumerate(global_layers):
                            g_node = grads[idx_g]
                            if g_node is not None:
                                g_self_by_layer[l_idx][r_idx] = g_node[0, t_out].detach().float().cpu()

                    with torch.no_grad():
                        raw_gene_logits = wu_genes @ h_final.detach().float()
                        if softcap > 0.0:
                            gene_logits = softcap * torch.tanh(raw_gene_logits / softcap)
                        else:
                            gene_logits = raw_gene_logits
                        top_g_idx = int(gene_logits.argmax().item())

                    pert_jnorm = 0.0
                    ple_share_l1 = 0.0
                    if need_extra_ood_sweep:
                        # Exact parity with Stage-2 Mode B: d^{PLE-RelP} logit[top_g] / d (h0_leaf, p_tok_leaf)
                        raw_top_z = (wu_genes[top_g_idx] * h_final.float()).sum()
                        if softcap > 0.0:
                            u_sc = raw_top_z.detach() / softcap
                            if abs(float(u_sc.item())) >= 1e-3:
                                factor_sc = torch.tanh(u_sc) / u_sc
                            else:
                                factor_sc = 1.0 - (u_sc * u_sc / 3.0) + (2.0 * (u_sc**4) / 15.0)
                            y_top_relp = raw_top_z * factor_sc
                        else:
                            y_top_relp = raw_top_z
                        ood_targets = [h0_leaf] + ([p_tok_leaf] if p_tok_leaf is not None else [])
                        ood_grads = torch.autograd.grad(
                            y_top_relp,
                            ood_targets,
                            retain_graph=False,
                            allow_unused=True,
                        )
                        gh0_top = ood_grads[0]
                        gp_top = ood_grads[1] if p_tok_leaf is not None else None
                        if gh0_top is not None:
                            pert_jnorm = float(gh0_top[0, p_s:p_e].detach().float().norm().item())
                        ple_share_l1 = compute_uncancelled_ple_share(h0_leaf, gh0_top, p_tok_leaf, gp_top)

            with torch.no_grad():
                h_final_cpu = h_final.detach().float().cpu()
                gene_logits_cpu = gene_logits.cpu()
                h_self_by_layer = {
                    l_idx: captured_out[l_idx][0, t_out].detach().float().cpu() for l_idx in global_layers
                }
                # Capture pooled Layer-23 Source: hidden states for Stage-2 CovariancePooledJDecode
                src_full = captured_out[l23_idx][0, s_s:s_e].detach().float().cpu()
                if src_full.shape[0] > int(max_source_tokens):
                    idx_lin = torch.linspace(0, src_full.shape[0] - 1, int(max_source_tokens)).long()
                    src_pooled = src_full[idx_lin]
                else:
                    src_pooled = src_full
                target_l23 = captured_out[l23_idx][0, t_out].detach().float().cpu()

            return {
                "h_final": h_final_cpu,
                "gene_logits": gene_logits_cpu,
                "h_self_by_layer": h_self_by_layer,
                "g_self_by_layer": g_self_by_layer,
                "source_l23": src_pooled,
                "target_l23": target_l23,
                "pert_jnorm": pert_jnorm,
                "ple_share_l1": ple_share_l1,
            }
        finally:
            for h in reversed(handles):
                h.remove()

    b_plus = _run_branch(ids_plus, q_plus, want_ood_probes=True)
    b_minus = _run_branch(ids_minus, q_minus, want_ood_probes=False)

    # Zero-offset centered signed gene ranking (no slot-0 lp_plus - lp_minus offset!)
    signed_scores = compute_centered_signed_gene_scores(b_plus["gene_logits"], b_minus["gene_logits"])
    gene_entropy = 0.5 * (
        _entropy_from_logits(b_plus["gene_logits"], normalize=True)
        + _entropy_from_logits(b_minus["gene_logits"], normalize=True)
    )
    return {
        "lp_plus": lp_plus,
        "lp_minus": lp_minus,
        "sign_entropy": sign_entropy,
        "gene_entropy": gene_entropy,
        "signed_scores": signed_scores,
        "plus": b_plus,
        "minus": b_minus,
        "pert_jnorm": float(b_plus["pert_jnorm"]),
        "ple_share_l1": float(b_plus["ple_share_l1"]),
        "source_l23": b_plus["source_l23"],
        "target_l23": b_plus["target_l23"],
    }


def fit_and_eval_oof_forced_jlens(
    *,
    bundles: Sequence[dict[str, Any]],
    prompt_groups: Sequence[str],
    global_layers: Sequence[int],
    wu_genes: torch.Tensor,
    final_norm: nn.Module,
    q_plus: torch.Tensor,
    q_minus: torch.Tensor,
    n_experts: int = 8,
    pca_dim: int = 64,
    n_folds: int = 4,
    condense_steps: int = 120,
    top_k: int = 50,
    seed: int = 42,
    condense_device: str | torch.device = "cpu",
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Out-of-fold CV evaluation + full-corpus fit of two-branch post-`self.norm` `Forced-J++` expert Jacobians.

    Compares three readouts per global layer across held-out folds:
      1. Condensed `Forced-J++` (`condense_expert_jacobians_linearized` on `E` PCA-64 k-means experts)
      2. Uniform-expert `J-Lens` (`w = 1/sqrt(E)`)
      3. Single-layer Logit Lens (`W_{U,G} @ final_norm(h^(l))`)
    """
    n_prompts = len(bundles)
    g_count = int(wu_genes.shape[0])
    k_eval = min(int(top_k), max(4, g_count // 4))
    m_pos = min(10, k_eval)
    wu_cpu = wu_genes.detach().float().cpu()
    c_dev = torch.device(condense_device)
    wu_cond = wu_cpu.to(c_dev)

    # Group-aware deterministic fold assignment (prevents same-perturbation leakage when groups repeat)
    unique_groups = sorted(set(prompt_groups))
    group_to_fold = {g: idx % max(2, min(int(n_folds), len(unique_groups))) for idx, g in enumerate(unique_groups)}
    fold_ids = np.asarray([group_to_fold[g] for g in prompt_groups], dtype=np.int64)
    eff_folds = int(fold_ids.max()) + 1

    # Extract reference target gene indices for `+` and `-` branches
    ref_up_logits = torch.stack([b["plus"]["gene_logits"] for b in bundles], dim=0)  # [P, G]
    ref_dn_logits = torch.stack([b["minus"]["gene_logits"] for b in bundles], dim=0)  # [P, G]
    ref_signed = torch.stack([b["signed_scores"] for b in bundles], dim=0)  # [P, G]
    pos_up_idx = torch.topk(ref_up_logits, k=m_pos, dim=-1).indices  # [P, M]
    pos_dn_idx = torch.topk(ref_dn_logits, k=m_pos, dim=-1).indices  # [P, M]
    top_up_eval = torch.topk(ref_up_logits, k=k_eval, dim=-1).indices  # [P, K]
    top_dn_eval = torch.topk(ref_dn_logits, k=k_eval, dim=-1).indices  # [P, K]
    top_abs_signed = torch.topk(ref_signed.abs(), k=k_eval, dim=-1).indices  # [P, K]

    norm_device = next(final_norm.parameters()).device
    norm_dtype = next(final_norm.parameters()).dtype

    def _fit_branch_layer(
        train_idx: list[int],
        layer_idx: int,
        branch: str,
        q_mat: torch.Tensor,
        pos_idx_all: torch.Tensor,
        fold_seed: int,
    ) -> dict[str, torch.Tensor]:
        h_tr = torch.stack([bundles[i][branch]["h_self_by_layer"][layer_idx] for i in train_idx], dim=0)  # [N_tr, d]
        g_tr = torch.stack([bundles[i][branch]["g_self_by_layer"][layer_idx] for i in train_idx], dim=0)  # [N_tr, R, d]
        h_unit = F.normalize(h_tr.float(), p=2, dim=-1)

        eff_pca = min(int(pca_dim), int(h_unit.shape[1]), max(1, int(h_unit.shape[0]) - 1))
        pca_mu, pca_comps, _ = fit_pca_basis_fp64(h_unit, eff_pca, center=True)
        z_pca = (h_unit - pca_mu.unsqueeze(0)) @ pca_comps.T
        eff_e = min(int(n_experts), int(h_unit.shape[0]))
        assign, centers = kmeans_pp_pytorch(z_pca, eff_e, seed=fold_seed)

        r_dim, d_dim = int(g_tr.shape[1]), int(g_tr.shape[2])
        expert_g = torch.zeros((eff_e, r_dim, d_dim), dtype=torch.float32)
        g_mean_fallback = g_tr.mean(dim=0)
        for e_idx in range(eff_e):
            mask_e = assign == e_idx
            expert_g[e_idx] = g_tr[mask_e].mean(dim=0) if bool(mask_e.any()) else g_mean_fallback

        trans_tr = apply_expert_transport(h_tr, q_mat, expert_g)  # [N_tr, E, d]
        w_cond = condense_expert_jacobians_linearized(
            trans_tr.to(c_dev),
            wu_cond,
            final_norm_weight=None,  # Already post-self.norm!
            positive_gene_indices=pos_idx_all[train_idx].to(c_dev),
            top_k=k_eval,
            steps=int(condense_steps),
            lr=0.05,
            temperature=0.1,
        )
        return {
            "pca_mean": pca_mu,
            "pca_components": pca_comps,
            "kmeans_centers": centers,
            "expert_G": expert_g,
            "weights": w_cond.detach().cpu(),
        }

    per_layer_oof: dict[str, Any] = {}
    cached_spectral = torch.zeros((n_prompts, g_count, len(global_layers), 2), dtype=torch.float32)

    for l_pos, layer_idx in enumerate(global_layers):
        metrics: dict[str, list[float]] = {
            "jpp_up_recall": [],
            "jpp_up_spearman": [],
            "jpp_dn_recall": [],
            "jpp_dn_spearman": [],
            "jpp_signed_recall": [],
            "jpp_signed_spearman": [],
            "unif_up_recall": [],
            "unif_up_spearman": [],
            "unif_dn_recall": [],
            "unif_dn_spearman": [],
            "unif_signed_recall": [],
            "unif_signed_spearman": [],
            "logit_up_recall": [],
            "logit_up_spearman": [],
            "logit_dn_recall": [],
            "logit_dn_spearman": [],
            "logit_signed_recall": [],
            "logit_signed_spearman": [],
        }
        for f_idx in range(eff_folds):
            val_idx = [i for i in range(n_prompts) if int(fold_ids[i]) == f_idx]
            train_idx = [i for i in range(n_prompts) if int(fold_ids[i]) != f_idx]
            if not val_idx or not train_idx:
                continue

            fit_p = _fit_branch_layer(train_idx, layer_idx, "plus", q_plus, pos_up_idx, seed + layer_idx * 17 + f_idx)
            fit_m = _fit_branch_layer(
                train_idx, layer_idx, "minus", q_minus, pos_dn_idx, seed + layer_idx * 17 + f_idx + 1000
            )

            h_val_p = torch.stack([bundles[i]["plus"]["h_self_by_layer"][layer_idx] for i in val_idx], dim=0)
            h_val_m = torch.stack([bundles[i]["minus"]["h_self_by_layer"][layer_idx] for i in val_idx], dim=0)

            trans_val_p = apply_expert_transport(h_val_p, q_plus, fit_p["expert_G"])
            trans_val_m = apply_expert_transport(h_val_m, q_minus, fit_m["expert_G"])
            e_p = int(fit_p["weights"].numel())
            e_m = int(fit_m["weights"].numel())
            w_unif_p = torch.full((e_p,), 1.0 / math.sqrt(max(e_p, 1)), dtype=torch.float32)
            w_unif_m = torch.full((e_m,), 1.0 / math.sqrt(max(e_m, 1)), dtype=torch.float32)

            jpp_vec_p = torch.einsum("e,ped->pd", fit_p["weights"], trans_val_p)
            jpp_vec_m = torch.einsum("e,ped->pd", fit_m["weights"], trans_val_m)
            unif_vec_p = torch.einsum("e,ped->pd", w_unif_p, trans_val_p)
            unif_vec_m = torch.einsum("e,ped->pd", w_unif_m, trans_val_m)

            jpp_log_p = jpp_vec_p @ wu_cpu.T
            jpp_log_m = jpp_vec_m @ wu_cpu.T
            unif_log_p = unif_vec_p @ wu_cpu.T
            unif_log_m = unif_vec_m @ wu_cpu.T

            with torch.no_grad():
                ll_p = final_norm(h_val_p.to(device=norm_device, dtype=norm_dtype)).float().cpu() @ wu_cpu.T
                ll_m = final_norm(h_val_m.to(device=norm_device, dtype=norm_dtype)).float().cpu() @ wu_cpu.T

            for local_i, global_i in enumerate(val_idx):
                # Cache out-of-fold spectral readout `[P, G, L_glob, 2]` (honest zero-leakage Stage-2 features!)
                cached_spectral[global_i, :, l_pos, 0] = jpp_log_p[local_i]
                cached_spectral[global_i, :, l_pos, 1] = jpp_log_m[local_i]

                for tag, l_p, l_m in (
                    ("jpp", jpp_log_p[local_i], jpp_log_m[local_i]),
                    ("unif", unif_log_p[local_i], unif_log_m[local_i]),
                    ("logit", ll_p[local_i], ll_m[local_i]),
                ):
                    signed_pred = compute_centered_signed_gene_scores(l_p, l_m)
                    metrics[f"{tag}_up_recall"].append(_recall_at_k(l_p, top_up_eval[global_i], k_eval))
                    metrics[f"{tag}_up_spearman"].append(_spearman_1d(l_p, ref_up_logits[global_i]))
                    metrics[f"{tag}_dn_recall"].append(_recall_at_k(l_m, top_dn_eval[global_i], k_eval))
                    metrics[f"{tag}_dn_spearman"].append(_spearman_1d(l_m, ref_dn_logits[global_i]))
                    metrics[f"{tag}_signed_recall"].append(
                        _recall_at_k(signed_pred.abs(), top_abs_signed[global_i], k_eval)
                    )
                    metrics[f"{tag}_signed_spearman"].append(_spearman_1d(signed_pred, ref_signed[global_i]))

        per_layer_oof[f"L{layer_idx:02d}"] = {
            k: float(np.mean(v)) if v else 0.0 for k, v in metrics.items()
        }

    # Final full-corpus fit for checkpoint persistence (`stage1_forced_jlens.pt`)
    all_idx = list(range(n_prompts))
    fitted_layers: dict[int, dict[str, Any]] = {}
    for layer_idx in global_layers:
        fitted_layers[int(layer_idx)] = {
            "plus": _fit_branch_layer(all_idx, layer_idx, "plus", q_plus, pos_up_idx, seed + layer_idx * 31),
            "minus": _fit_branch_layer(all_idx, layer_idx, "minus", q_minus, pos_dn_idx, seed + layer_idx * 31 + 999),
        }

    # Aggregate best & mean OOF summary across global layers
    best_layer_jpp = max(
        per_layer_oof.keys(),
        key=lambda lk: per_layer_oof[lk]["jpp_signed_recall"],
    )
    oof_summary = {
        "n_prompts": int(n_prompts),
        "n_folds": int(eff_folds),
        "eval_top_k": int(k_eval),
        "n_experts": int(min(n_experts, max(1, n_prompts))),
        "pca_dim": int(pca_dim),
        "best_global_layer": best_layer_jpp,
        "best_layer_metrics": per_layer_oof[best_layer_jpp],
        "mean_across_global_layers": {
            m_key: float(np.mean([per_layer_oof[lk][m_key] for lk in per_layer_oof]))
            for m_key in per_layer_oof[best_layer_jpp]
        },
        "per_layer": per_layer_oof,
    }
    return oof_summary, {"fitted_layers": fitted_layers, "cached_spectral_readouts": cached_spectral}


def run_ostrow_coherence_analysis(
    model: nn.Module,
    prompt_ids_list: Sequence[torch.Tensor],
    *,
    plus_id: int,
    q_out: torch.Tensor,
    sliding_window: int,
    n_lags_per_bucket: int = 6,
    n_v_dirs: int = 4,
    seed: int = 42,
) -> dict[str, Any]:
    """Measure Ostrow et al. (`arXiv:2610.31955`) coherence factors across short vs long lags vs lag-shuffled nulls."""
    backbone = _get_text_backbone(model)
    device = prompt_ids_list[0].device
    plus_t = torch.tensor([[int(plus_id)]], device=device, dtype=torch.long)
    r_eff = min(8, int(q_out.shape[1]))
    q_sub = q_out[:, :r_eff].to(device=device, dtype=torch.float32)  # [d, r_eff]

    min_len = min(int(ids.shape[1]) + 1 for ids in prompt_ids_list)
    if min_len > 2200:
        short_max = min(256, min_len - 2)
        long_min = 2001
        long_max = min_len - 2
    else:
        # Synthetic mini-Gemma4 regime: strictly inside vs strictly beyond sliding window
        short_max = max(2, min(int(sliding_window) - 1, min_len // 4))
        long_min = max(short_max + 2, min_len - int(sliding_window) * 2)
        long_max = min_len - 2

    short_lags = sorted(
        {int(round(v)) for v in np.linspace(1, short_max, int(n_lags_per_bucket)).tolist()}
    )
    long_lags = sorted(
        {int(round(v)) for v in np.linspace(long_min, long_max, int(n_lags_per_bucket)).tolist()}
    )
    h_short = len(short_lags)
    h_long = len(long_lags)
    d_model = int(q_out.shape[0])

    k_short_rows: list[torch.Tensor] = []
    k_long_rows: list[torch.Tensor] = []

    with ple_relp_context(model, attn_mode="freeze_qk", ple_mode="half_rule"):
        for ids in prompt_ids_list:
            ids_p = torch.cat([ids, plus_t], dim=1)
            t_out = int(ids_p.shape[1]) - 1
            h0_leaf, p_tok_leaf = prepare_gemma4_ple_leaves(model, ids_p)
            with torch.enable_grad():
                out_b = backbone(inputs_embeds=h0_leaf, per_layer_inputs=p_tok_leaf, use_cache=False)
                h_final = out_b.last_hidden_state[0, t_out]
                k_s = torch.zeros((h_short, r_eff, d_model), dtype=torch.float32)
                k_l = torch.zeros((h_long, r_eff, d_model), dtype=torch.float32)
                for r_idx in range(r_eff):
                    scalar = (h_final.float() * q_sub[:, r_idx]).sum()
                    grad_h0 = torch.autograd.grad(
                        scalar,
                        h0_leaf,
                        retain_graph=(r_idx < r_eff - 1),
                        allow_unused=True,
                    )[0]
                    if grad_h0 is not None:
                        g_cpu = grad_h0[0].detach().float().cpu()
                        for j, tau in enumerate(short_lags):
                            k_s[j, r_idx] = g_cpu[t_out - tau]
                        for j, tau in enumerate(long_lags):
                            k_l[j, r_idx] = g_cpu[t_out - tau]
            k_short_rows.append(k_s)
            k_long_rows.append(k_l)

    k_short = torch.stack(k_short_rows, dim=0)  # [C, H_s, r_eff, d]
    k_long = torch.stack(k_long_rows, dim=0)  # [C, H_l, r_eff, d]

    gen = torch.Generator(device="cpu").manual_seed(int(seed) + 77)
    # Build deterministic probe directions: top right singular vector of mean Jacobian + random unit directions
    mean_k = k_short.mean(dim=(0, 1))  # [r_eff, d]
    _, _, vh_mean = torch.linalg.svd(mean_k.double(), full_matrices=False)
    v_dirs = [vh_mean[0].float()]
    for _ in range(max(int(n_v_dirs) - 1, 1)):
        v_dirs.append(F.normalize(torch.randn(d_model, generator=gen), p=2, dim=0))

    def _summarize_bucket(k_tensor: torch.Tensor) -> dict[str, Any]:
        real_list = [ostrow_coherence_factors(k_tensor, v) for v in v_dirs]
        # Null 1: Cross-context lag shuffle (permutes (context, lag) pairings across the flattened pool)
        c_dim, h_dim, r_dim, d_dim = k_tensor.shape
        flat = k_tensor.reshape(c_dim * h_dim, r_dim, d_dim)
        perm = torch.randperm(c_dim * h_dim, generator=gen)
        k_shuf = flat[perm].reshape(c_dim, h_dim, r_dim, d_dim)
        shuf_list = [ostrow_coherence_factors(k_shuf, v) for v in v_dirs]

        # Null 2: Random-sign phase-shuffled null (preserves exact depth amplification `a`, destroys phase coherence)
        signs = torch.randint(0, 2, (c_dim, h_dim, 1, 1), generator=gen).float().mul_(2.0).sub_(1.0)
        k_phase = k_tensor * signs
        phase_list = [ostrow_coherence_factors(k_phase, v) for v in v_dirs]

        def _avg(recs: list[dict[str, float]]) -> dict[str, float]:
            keys = recs[0].keys()
            return {kk: float(np.mean([r[kk] for r in recs])) for kk in keys}

        return {
            "observed": _avg(real_list),
            "cross_context_lag_shuffled_null": _avg(shuf_list),
            "phase_shuffled_null": _avg(phase_list),
            "max_identity_err": float(
                max(abs(r["product"] - r["exact_jh_v_norm"]) for r in real_list + shuf_list + phase_list)
            ),
        }

    return {
        "n_contexts": len(prompt_ids_list),
        "short_lags": short_lags,
        "long_lags": long_lags,
        "short_lag_coherence": _summarize_bucket(k_short),
        "long_lag_coherence": _summarize_bucket(k_long),
    }


def run_ple_vs_residual_division_of_labor(
    model: nn.Module,
    ladder_prompt_triplets: Sequence[tuple[str, torch.Tensor, torch.Tensor, torch.Tensor]],
    eval_prompt_ids: Sequence[torch.Tensor],
    *,
    plus_id: int,
    minus_id: int,
    gene_ids: torch.Tensor,
    global_layers: Sequence[int],
    kv_shared_start: int,
    sparsity_levels: Sequence[float] = (0.50, 0.75, 0.90),
    seed: int = 42,
) -> dict[str, Any]:
    """Objective PLE-vs-Residual Division-of-Labor test:
    1. Curved dose-response manifold curvature & intrinsic dimension (`0.05 -> 0.5 -> 5.0 uM`) in
       residual space (`L17/L23` or pre-KV global layers) vs static PLE forcing & `PLE-Share_L1`.
    2. Functional sparsity sweep (`50%, 75%, 90%` weak MLP neuron ablation on global layers vs matched random control).
    """
    backbone = _get_text_backbone(model)
    device = eval_prompt_ids[0].device
    plus_t = torch.tensor([[int(plus_id)]], device=device, dtype=torch.long)
    minus_t = torch.tensor([[int(minus_id)]], device=device, dtype=torch.long)
    pre_kv = [l_idx for l_idx in global_layers if l_idx < int(kv_shared_start)]
    probe_layers = pre_kv[-2:] if len(pre_kv) >= 2 else list(global_layers[:2])

    # 1. Dose-response curved manifold vs static PLE forcing
    res_states_by_layer: dict[int, list[torch.Tensor]] = {l_idx: [] for l_idx in probe_layers}
    ple_states_by_layer: dict[int, list[torch.Tensor]] = {l_idx: [] for l_idx in probe_layers}
    curvatures_by_layer: dict[int, list[dict[str, float]]] = {l_idx: [] for l_idx in probe_layers}
    ple_curvatures_by_layer: dict[int, list[dict[str, float]]] = {l_idx: [] for l_idx in probe_layers}
    dose_ple_shares: dict[str, list[float]] = {c: [] for c in TAHOE_CONCENTRATION_LADDER}
    per_drug_curvatures: list[dict[str, Any]] = []
    num_layers_tot = len(backbone.layers)
    layer_types_all = list(getattr(model.config, "layer_types", ["full_attention"] * num_layers_tot))
    ple_l1_per_layer_accum = np.zeros(num_layers_tot, dtype=np.float64)
    res_l1_total_accum = 0.0
    ple_depth_samples = 0

    def _capture_residual_and_ple(ids_base: torch.Tensor, compute_share: bool) -> tuple[dict[int, torch.Tensor], dict[int, torch.Tensor], float]:
        nonlocal res_l1_total_accum, ple_depth_samples
        ids_p = torch.cat([ids_base, plus_t], dim=1)
        captured: dict[int, torch.Tensor] = {}
        handles: list[Any] = []

        def _make_h(li: int):
            def _hk(_m: nn.Module, _i: tuple[Any, ...], o: torch.Tensor) -> None:
                captured[li] = o[0, -1].detach().float().cpu()

            return _hk

        try:
            for li in probe_layers:
                handles.append(backbone.layers[li].register_forward_hook(_make_h(li)))
            with torch.no_grad():
                p_tok = (
                    backbone.get_per_layer_inputs(ids_p).detach().float().cpu()
                    if getattr(backbone, "hidden_size_per_layer_input", 0)
                    else None
                )
                backbone(input_ids=ids_p, use_cache=False)
            ple_map: dict[int, torch.Tensor] = {}
            for li in probe_layers:
                if p_tok is not None:
                    # Target-slot PLE is static across doses (identical `+` token -> 0 curvature);
                    # sequence-mean PLE tracks static digit-token lookup variation alone.
                    ple_map[li] = p_tok[0, :, li, :].mean(dim=0)
                else:
                    ple_map[li] = torch.zeros_like(captured[li])
        finally:
            for h in reversed(handles):
                h.remove()

        ple_share = 0.0
        if compute_share:
            with torch.no_grad():
                top_g = int(
                    gene_ids[
                        int(model(input_ids=ids_p, logits_to_keep=1, use_cache=False).logits[0, -1, gene_ids].argmax().item())
                    ].item()
                )
            h0_l, p_l = prepare_gemma4_ple_leaves(model, ids_p)
            with ple_relp_context(model, attn_mode="freeze_qk", ple_mode="half_rule"):
                with torch.enable_grad():
                    out_l = model(inputs_embeds=h0_l, per_layer_inputs=p_l, logits_to_keep=1, use_cache=False)
                    y_s = out_l.logits[0, -1, top_g]
                    targs = [h0_l] + ([p_l] if p_l is not None else [])
                    gs = torch.autograd.grad(y_s, targs, allow_unused=True)
            gh0 = gs[0]
            gp = gs[1] if p_l is not None else None
            ple_share = compute_uncancelled_ple_share(h0_l, gh0, p_l, gp)
            if gh0 is not None:
                res_l1_total_accum += float((h0_l.detach().float() * gh0.detach().float()).sum(dim=-1).abs().sum().item())
            if p_l is not None and gp is not None:
                # [1, T, L, d_ple] -> L1 energy per layer [L]
                per_l = (p_l.detach().float() * gp.detach().float()).sum(dim=-1).abs().sum(dim=(0, 1)).cpu().numpy()
                ple_l1_per_layer_accum[:] += per_l.astype(np.float64)
            ple_depth_samples += 1
        return captured, ple_map, ple_share

    for d_idx, (drug_name, ids_lo, ids_mid, ids_hi) in enumerate(ladder_prompt_triplets):
        want_share = d_idx < min(4, len(ladder_prompt_triplets))
        r_lo, p_lo, s_lo = _capture_residual_and_ple(ids_lo, want_share)
        r_mid, p_mid, s_mid = _capture_residual_and_ple(ids_mid, want_share)
        r_hi, p_hi, s_hi = _capture_residual_and_ple(ids_hi, want_share)
        if want_share:
            dose_ple_shares["0.05 uM"].append(s_lo)
            dose_ple_shares["0.5 uM"].append(s_mid)
            dose_ple_shares["5.0 uM"].append(s_hi)
        drug_rec: dict[str, Any] = {"drug_name": drug_name, "layers": {}}
        for li in probe_layers:
            res_states_by_layer[li].extend([r_lo[li], r_mid[li], r_hi[li]])
            ple_states_by_layer[li].extend([p_lo[li], p_mid[li], p_hi[li]])
            c_res = compute_dose_trajectory_curvature(r_lo[li], r_mid[li], r_hi[li])
            c_ple = compute_dose_trajectory_curvature(p_lo[li], p_mid[li], p_hi[li])
            curvatures_by_layer[li].append(c_res)
            ple_curvatures_by_layer[li].append(c_ple)
            drug_rec["layers"][f"L{li:02d}"] = {"residual": c_res, "ple_seq_mean": c_ple}
        per_drug_curvatures.append(drug_rec)

    manifold_by_layer: dict[str, Any] = {}
    for li in probe_layers:
        h_mat = torch.stack(res_states_by_layer[li], dim=0)
        p_mat = torch.stack(ple_states_by_layer[li], dim=0)
        r_eff_res, e8_res = spectral_effective_rank_and_e8_gram(h_mat, center=True)
        r_eff_ple, e8_ple = spectral_effective_rank_and_e8_gram(p_mat, center=True)
        id_twonn_res = twonn_intrinsic_dimension(h_mat)
        id_twonn_ple = twonn_intrinsic_dimension(p_mat)
        mean_angle_res = float(np.mean([c["turning_angle_deg"] for c in curvatures_by_layer[li]]))
        mean_sin_res = float(np.mean([c["sin_theta"] for c in curvatures_by_layer[li]]))
        mean_excess_res = float(np.mean([c["path_to_chord_excess"] for c in curvatures_by_layer[li]]))
        mean_angle_ple = float(np.mean([c["turning_angle_deg"] for c in ple_curvatures_by_layer[li]]))
        manifold_by_layer[f"L{li:02d}"] = {
            "residual_mean_turning_angle_deg": mean_angle_res,
            "residual_mean_sin_theta": mean_sin_res,
            "residual_mean_path_excess": mean_excess_res,
            "residual_effective_rank": float(r_eff_res) if math.isfinite(float(r_eff_res)) else 0.0,
            "residual_e8_variance_share": float(e8_res) if math.isfinite(float(e8_res)) else 0.0,
            "residual_twonn_intrinsic_dim": float(id_twonn_res),
            "ple_mean_turning_angle_deg": mean_angle_ple,
            "ple_effective_rank": float(r_eff_ple) if math.isfinite(float(r_eff_ple)) else 0.0,
            "ple_e8_variance_share": float(e8_ple) if math.isfinite(float(e8_ple)) else 0.0,
            "ple_twonn_intrinsic_dim": float(id_twonn_ple),
        }

    # 2. Functional sparsity sweep (`50%, 75%, 90%` weak MLP neuron ablation on global layers vs random control)
    k_eval = min(50, max(4, int(gene_ids.numel()) // 4))
    act_mag_accum: dict[int, torch.Tensor | None] = {li: None for li in global_layers}
    baseline_signed: list[torch.Tensor] = []
    baseline_top_k: list[torch.Tensor] = []
    baseline_h_final: list[torch.Tensor] = []

    def _run_two_branch_eval(
        ids_base: torch.Tensor,
        masks_by_layer: dict[int, torch.Tensor] | None = None,
        record_mags: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        handles: list[Any] = []
        captured_final: list[torch.Tensor | None] = [None]

        def _make_mask_hook(li: int):
            m_dev = masks_by_layer[li].to(device=device) if masks_by_layer is not None else None

            def _pre(_mod: nn.Module, args: tuple[Any, ...]) -> tuple[Any, ...] | None:
                if not args or not isinstance(args[0], torch.Tensor):
                    return None
                a = args[0]
                if record_mags:
                    mag = a[0, -1].detach().float().abs().cpu()
                    act_mag_accum[li] = mag if act_mag_accum[li] is None else (act_mag_accum[li] + mag)
                if m_dev is not None:
                    return (a * m_dev.to(dtype=a.dtype).view(1, 1, -1), *args[1:])
                return None

            return _pre

        def _norm_hook(_mod: nn.Module, _inp: tuple[Any, ...], out: torch.Tensor) -> None:
            captured_final[0] = out[0, -1].detach().float().cpu()

        try:
            for li in global_layers:
                handles.append(backbone.layers[li].mlp.down_proj.register_forward_pre_hook(_make_mask_hook(li)))
            handles.append(backbone.norm.register_forward_hook(_norm_hook))
            with torch.no_grad():
                up_l = model(input_ids=torch.cat([ids_base, plus_t], dim=1), logits_to_keep=1, use_cache=False).logits[
                    0, -1, gene_ids
                ].float()
                h_fin_up = captured_final[0]
                dn_l = model(input_ids=torch.cat([ids_base, minus_t], dim=1), logits_to_keep=1, use_cache=False).logits[
                    0, -1, gene_ids
                ].float()
                signed = compute_centered_signed_gene_scores(up_l, dn_l)
            assert h_fin_up is not None
            return signed.cpu(), h_fin_up
        finally:
            for h in reversed(handles):
                h.remove()

    for ids_ev in eval_prompt_ids:
        s_base, h_base = _run_two_branch_eval(ids_ev, masks_by_layer=None, record_mags=True)
        baseline_signed.append(s_base)
        baseline_top_k.append(torch.topk(s_base.abs(), k=k_eval).indices)
        baseline_h_final.append(h_base)

    gen = torch.Generator(device="cpu").manual_seed(int(seed) + 303)
    sparsity_sweep: list[dict[str, Any]] = []
    for frac in sparsity_levels:
        weak_masks: dict[int, torch.Tensor] = {}
        rand_masks: dict[int, torch.Tensor] = {}
        for li in global_layers:
            mags = act_mag_accum[li]
            assert mags is not None
            d_int = int(mags.numel())
            n_zero = min(max(int(round(float(frac) * d_int)), 1), d_int - 1)
            order = torch.argsort(mags, descending=False)
            w_mask = torch.ones(d_int, dtype=torch.float32)
            w_mask[order[:n_zero]] = 0.0
            weak_masks[li] = w_mask

            r_perm = torch.randperm(d_int, generator=gen)
            r_mask = torch.ones(d_int, dtype=torch.float32)
            r_mask[r_perm[:n_zero]] = 0.0
            rand_masks[li] = r_mask

        weak_rec, weak_rho, weak_cos = [], [], []
        rand_rec, rand_rho, rand_cos = [], [], []
        for idx_ev, ids_ev in enumerate(eval_prompt_ids):
            sw, hw = _run_two_branch_eval(ids_ev, masks_by_layer=weak_masks, record_mags=False)
            sr, hr = _run_two_branch_eval(ids_ev, masks_by_layer=rand_masks, record_mags=False)
            weak_rec.append(_recall_at_k(sw.abs(), baseline_top_k[idx_ev], k_eval))
            weak_rho.append(_spearman_1d(sw, baseline_signed[idx_ev]))
            weak_cos.append(float(F.cosine_similarity(hw.unsqueeze(0), baseline_h_final[idx_ev].unsqueeze(0)).item()))

            rand_rec.append(_recall_at_k(sr.abs(), baseline_top_k[idx_ev], k_eval))
            rand_rho.append(_spearman_1d(sr, baseline_signed[idx_ev]))
            rand_cos.append(float(F.cosine_similarity(hr.unsqueeze(0), baseline_h_final[idx_ev].unsqueeze(0)).item()))

        sparsity_sweep.append(
            {
                "ablation_fraction": float(frac),
                "weak_mlp_recall_at_k": float(np.mean(weak_rec)),
                "weak_mlp_spearman": float(np.mean(weak_rho)),
                "weak_mlp_h_final_cosine": float(np.mean(weak_cos)),
                "random_mlp_recall_at_k": float(np.mean(rand_rec)),
                "random_mlp_spearman": float(np.mean(rand_rho)),
                "random_mlp_h_final_cosine": float(np.mean(rand_cos)),
                "weak_minus_random_recall": float(np.mean(weak_rec) - np.mean(rand_rec)),
            }
        )

    tot_l1 = float(res_l1_total_accum + ple_l1_per_layer_accum.sum())
    safe_tot = max(tot_l1, 1e-12)
    ple_share_per_layer = [float(v / safe_tot) for v in ple_l1_per_layer_accum.tolist()]
    pre_kv_ple_share = float(sum(ple_share_per_layer[: int(kv_shared_start)]))
    post_kv_ple_share = float(sum(ple_share_per_layer[int(kv_shared_start) :]))
    global_ple_share = float(
        sum(ple_share_per_layer[i] for i in range(num_layers_tot) if layer_types_all[i] == "full_attention")
    )
    sliding_ple_share = float(
        sum(ple_share_per_layer[i] for i in range(num_layers_tot) if layer_types_all[i] != "full_attention")
    )

    return {
        "n_ladder_drugs": len(ladder_prompt_triplets),
        "probe_layers": [f"L{li:02d}" for li in probe_layers],
        "dose_manifold_by_layer": manifold_by_layer,
        "dose_mean_ple_share_l1": {
            c: float(np.mean(vals)) if vals else 0.0 for c, vals in dose_ple_shares.items()
        },
        "ple_depth_profile": {
            "n_samples": int(ple_depth_samples),
            "total_ple_share_l1": float(ple_l1_per_layer_accum.sum() / safe_tot),
            "total_residual_share_l1": float(res_l1_total_accum / safe_tot),
            "pre_kv_ple_share_l1": pre_kv_ple_share,
            "post_kv_ple_share_l1": post_kv_ple_share,
            "global_layers_ple_share_l1": global_ple_share,
            "sliding_layers_ple_share_l1": sliding_ple_share,
            "per_layer_ple_share_l1": ple_share_per_layer,
        },
        "per_drug_curvatures": per_drug_curvatures,
        "functional_sparsity_sweep": sparsity_sweep,
    }


def _build_synthetic_stratified_dataset(
    *,
    vocab_size: int,
    n_tahoe_drugs: int,
    n_parse_prompts: int,
    n_k562_prompts: int,
    seq_len: int,
    seed: int,
) -> tuple[list[StratifiedPromptItem], list[tuple[str, torch.Tensor, torch.Tensor, torch.Tensor]]]:
    """Build deterministic stratified synthetic prompts (`Tahoe` 3-dose ladders, `Parse`, `K562`) for Gate-2 CPU/GPU dryruns."""
    gen = torch.Generator(device="cpu").manual_seed(int(seed) + 101)
    # Fixed assay header tokens & distinct concentration tokens so model computes structured representations
    items: list[StratifiedPromptItem] = []
    ladders: list[tuple[str, torch.Tensor, torch.Tensor, torch.Tensor]] = []
    conc_tokens = {"0.05 uM": 10, "0.5 uM": 11, "5.0 uM": 12}

    for d_idx in range(int(n_tahoe_drugs)):
        drug_name = str(TAHOE_VERIFIED_DRUGS[d_idx % len(TAHOE_VERIFIED_DRUGS)]["canonical"])
        src_toks = torch.randint(64, 192, (24,), generator=gen)
        pert_toks = torch.randint(20, 60, (5,), generator=gen)
        triplet_ids: list[torch.Tensor] = []
        for conc in TAHOE_CONCENTRATION_LADDER:
            toks = torch.randint(4, 250, (seq_len,), generator=gen)
            toks[0] = 4  # Tahoe assay marker
            toks[2:7] = pert_toks
            toks[7] = conc_tokens[conc]
            toks[12:36] = src_toks
            ids_t = toks.unsqueeze(0)
            triplet_ids.append(ids_t)
            items.append(
                StratifiedPromptItem(
                    prompt_id=f"tahoe_{drug_name}_{conc.replace(' ', '')}",
                    assay="tahoe",
                    pert_name=drug_name,
                    pert_group=f"tahoe_{drug_name}",
                    concentration=conc,
                    cell_label=f"A549_cell{d_idx % 3}",
                    prompt_text=None,
                    input_ids=ids_t,
                    pert_span=(2, 8),
                    source_span=(12, 36),
                    ctrl_expr=None,
                    mean_delta_vec=None,
                )
            )
        ladders.append((drug_name, triplet_ids[0], triplet_ids[1], triplet_ids[2]))

    parse_ligands = list(MODE_A_PARSE_LIGANDS.values())
    for p_idx in range(int(n_parse_prompts)):
        lig = parse_ligands[p_idx % len(parse_ligands)]
        sub = CANONICAL_PBMC_SUBTYPES[p_idx % len(CANONICAL_PBMC_SUBTYPES)]
        toks = torch.randint(4, 250, (seq_len,), generator=gen)
        toks[0] = 5  # Parse assay marker
        toks[2:8] = torch.randint(20, 60, (6,), generator=gen)
        toks[12:36] = torch.randint(64, 192, (24,), generator=gen)
        items.append(
            StratifiedPromptItem(
                prompt_id=f"parse_{lig}_{sub}_{p_idx}",
                assay="parse",
                pert_name=lig,
                pert_group=f"parse_{lig}",
                concentration="10 ng/mL",
                cell_label=sub,
                prompt_text=None,
                input_ids=toks.unsqueeze(0),
                pert_span=(2, 8),
                source_span=(12, 36),
                ctrl_expr=None,
                mean_delta_vec=None,
            )
        )

    for k_idx in range(int(n_k562_prompts)):
        gene = CANONICAL_K562_KNOCKDOWNS[k_idx % len(CANONICAL_K562_KNOCKDOWNS)]
        toks = torch.randint(4, 250, (seq_len,), generator=gen)
        toks[0] = 6  # K562 assay marker
        toks[2:8] = torch.randint(20, 60, (6,), generator=gen)
        toks[12:36] = torch.randint(64, 192, (24,), generator=gen)
        items.append(
            StratifiedPromptItem(
                prompt_id=f"k562_{gene}_{k_idx}",
                assay="k562",
                pert_name=gene,
                pert_group=f"k562_{gene}",
                concentration="CRISPRi",
                cell_label=f"K562_cell{k_idx % 3}",
                prompt_text=None,
                input_ids=toks.unsqueeze(0),
                pert_span=(2, 8),
                source_span=(12, 36),
                ctrl_expr=None,
                mean_delta_vec=None,
            )
        )
    return items, ladders


def _pack_source_l23_batch(
    tensors: Sequence[torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pad variable-length `[T_i, d]` Layer-23 `Source:` hidden tensors into `([P, T_max, d], [P, T_max] bool)`."""
    t_max = max(int(t.shape[0]) for t in tensors)
    d = int(tensors[0].shape[1])
    out = torch.zeros((len(tensors), t_max, d), dtype=torch.float32)
    mask = torch.zeros((len(tensors), t_max), dtype=torch.bool)
    for i, t in enumerate(tensors):
        n_tok = int(t.shape[0])
        out[i, :n_tok] = t.float()
        mask[i, :n_tok] = True
    return out, mask


def _run_stage1_core(
    *,
    model: nn.Module,
    model_id: str,
    is_synthetic: bool,
    device: str,
    dtype: torch.dtype,
    out_dir: pathlib.Path,
    gene_ids: torch.Tensor,
    gene_names: list[str],
    plus_id: int,
    minus_id: int,
    cal_items: Sequence[StratifiedPromptItem],
    cv_items: Sequence[StratifiedPromptItem],
    ladder_triplets: Sequence[tuple[str, torch.Tensor, torch.Tensor, torch.Tensor]],
    n_experts: int,
    pca_dim: int,
    n_folds: int,
    n_jac_probes: int,
    condense_steps: int,
    n_ostrow_prompts: int,
    cytokine_prefix: str,
    cytokine_prefix_scores: dict[str, float],
    seed: int,
    resume: bool,
) -> dict[str, Any]:
    """Shared Stage-1 execution engine for both synthetic and live `google/cellgemma-e4b`."""
    t_start = time.perf_counter()
    backbone = _get_text_backbone(model)
    layer_types = list(model.config.layer_types)
    global_layers = select_global_layer_indices(layer_types)
    kv_shared_start = len(layer_types) - int(getattr(model.config, "num_kv_shared_layers", 0))
    d_model = int(model.config.hidden_size)
    wu_genes = model.lm_head.weight[gene_ids].detach().float().cpu()
    plus_t = torch.tensor([[int(plus_id)]], device=device, dtype=torch.long)
    minus_t = torch.tensor([[int(minus_id)]], device=device, dtype=torch.long)

    # 1. Leakage-free output probe basis `Q_plus, Q_minus` from disjoint calibration prompts + `W_{U,genes}` SVD
    cal_h_plus: list[torch.Tensor] = []
    cal_h_minus: list[torch.Tensor] = []
    with torch.no_grad():
        for item in cal_items:
            assert item.input_ids is not None
            ids = item.input_ids.to(device)
            hp = backbone(input_ids=torch.cat([ids, plus_t], dim=1), use_cache=False).last_hidden_state[0, -1]
            hm = backbone(input_ids=torch.cat([ids, minus_t], dim=1), use_cache=False).last_hidden_state[0, -1]
            cal_h_plus.append(hp.detach().float().cpu())
            cal_h_minus.append(hm.detach().float().cpu())

    q_plus = build_output_probe_basis(torch.stack(cal_h_plus, dim=0), wu_genes, n_jac_probes)
    q_minus = build_output_probe_basis(torch.stack(cal_h_minus, dim=0), wu_genes, n_jac_probes)

    # 2. Extract two-branch global-layer Jacobian bundles across stratified CV prompts (with incremental `--resume`)
    cache_path = out_dir / "stage1_bundles_cache.pt"
    cfg_hash = hashlib.sha256(
        f"{model_id}|{dtype}|{seed}|{len(cv_items)}|{n_jac_probes}|{global_layers}".encode()
    ).hexdigest()[:16]
    bundles_by_id: dict[str, dict[str, Any]] = {}
    if resume and cache_path.exists():
        loaded = torch.load(cache_path, map_location="cpu", weights_only=False)
        if loaded.get("cfg_hash") == cfg_hash:
            bundles_by_id = dict(loaded["bundles_by_id"])

    bundles: list[dict[str, Any]] = []
    for idx, item in enumerate(cv_items):
        if item.prompt_id in bundles_by_id:
            bundles.append(bundles_by_id[item.prompt_id])
            continue
        assert item.input_ids is not None
        b = extract_prompt_two_branch_jacobian_bundle(
            model,
            item.input_ids.to(device),
            plus_id=plus_id,
            minus_id=minus_id,
            gene_ids=gene_ids,
            global_layers=global_layers,
            kv_shared_start=kv_shared_start,
            pert_span=item.pert_span,
            source_span=item.source_span,
            q_plus=q_plus,
            q_minus=q_minus,
            max_source_tokens=96,
            compute_ple_share=True,
        )
        bundles.append(b)
        bundles_by_id[item.prompt_id] = b
        if (idx + 1) % 8 == 0 or (idx + 1) == len(cv_items):
            tmp_cache = cache_path.with_suffix(".pt.tmp")
            torch.save({"cfg_hash": cfg_hash, "bundles_by_id": bundles_by_id}, tmp_cache)
            tmp_cache.replace(cache_path)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    # 3. Out-of-fold CV evaluation + full-corpus Forced-J++ lens fit
    oof_summary, lens_pack = fit_and_eval_oof_forced_jlens(
        bundles=bundles,
        prompt_groups=[it.pert_group for it in cv_items],
        global_layers=global_layers,
        wu_genes=wu_genes,
        final_norm=backbone.norm,
        q_plus=q_plus,
        q_minus=q_minus,
        n_experts=n_experts,
        pca_dim=pca_dim,
        n_folds=n_folds,
        condense_steps=condense_steps,
        top_k=50,
        seed=seed,
        condense_device=device,
    )

    # 4. Ostrow et al. (arXiv:2610.31955) short-lag vs long-lag coherence vs lag-shuffled nulls
    ostrow_ids = [it.input_ids.to(device) for it in cv_items[: int(n_ostrow_prompts)] if it.input_ids is not None]
    ostrow_summary = run_ostrow_coherence_analysis(
        model,
        ostrow_ids,
        plus_id=plus_id,
        q_out=q_plus,
        sliding_window=int(model.config.sliding_window),
        n_lags_per_bucket=6,
        n_v_dirs=4,
        seed=seed,
    )

    # 5. Objective PLE-vs-Residual Division-of-Labor + Functional Sparsity Sweep (`50%, 75%, 90%`)
    ladder_dev = [(name, lo.to(device), mid.to(device), hi.to(device)) for name, lo, mid, hi in ladder_triplets]
    eval_sparsity_ids = [
        it.input_ids.to(device) for it in cv_items[: min(4 if is_synthetic else 8, len(cv_items))] if it.input_ids is not None
    ]
    div_labor_summary = run_ple_vs_residual_division_of_labor(
        model,
        ladder_dev,
        eval_sparsity_ids,
        plus_id=plus_id,
        minus_id=minus_id,
        gene_ids=gene_ids,
        global_layers=global_layers,
        kv_shared_start=kv_shared_start,
        sparsity_levels=(0.50, 0.75, 0.90),
        seed=seed,
    )

    # 6. Persist compact fitted lens artifact (`stage1_forced_jlens.pt`) for Stage 2 reuse
    source_l23_pad, source_l23_mask = _pack_source_l23_batch([b["source_l23"] for b in bundles])
    target_l23_mat = torch.stack([b["target_l23"] for b in bundles], dim=0)
    up_logits_mat = torch.stack([b["plus"]["gene_logits"] for b in bundles], dim=0)
    dn_logits_mat = torch.stack([b["minus"]["gene_logits"] for b in bundles], dim=0)
    signed_targets = torch.stack([b["signed_scores"] for b in bundles], dim=0)
    x_base_list: list[torch.Tensor] = []
    for idx_i, it in enumerate(cv_items):
        if it.ctrl_expr is not None and len(it.ctrl_expr) == len(gene_names):
            # Official CellGemma Stage-2 baseline = max(0, ctrl_expr + mean_delta_global)
            if it.mean_delta_vec is not None and len(it.mean_delta_vec) == len(gene_names):
                base_arr = np.maximum(0.0, it.ctrl_expr + it.mean_delta_vec)
            else:
                base_arr = np.maximum(0.0, it.ctrl_expr)
            x_base_list.append(torch.from_numpy(base_arr.astype(np.float32)))
        else:
            # Deterministic non-negative baseline proxy when prompt has no external raw expression vector
            g_rng = torch.Generator(device="cpu").manual_seed(seed + idx_i * 19)
            x_base_list.append(torch.rand(len(gene_names), generator=g_rng, dtype=torch.float32) * 3.0)
    cached_x_base = torch.stack(x_base_list, dim=0)

    cached_meta = [
        {
            "prompt_id": it.prompt_id,
            "assay": it.assay,
            "pert_name": it.pert_name,
            "pert_group": it.pert_group,
            "concentration": it.concentration,
            "cell_label": it.cell_label,
            "pert_jnorm": float(bundles[i]["pert_jnorm"]),
            "ple_share_l1": float(bundles[i]["ple_share_l1"]),
            "sign_entropy": float(bundles[i]["sign_entropy"]),
            "gene_entropy": float(bundles[i]["gene_entropy"]),
        }
        for i, it in enumerate(cv_items)
    ]

    lens_artifact_path = out_dir / "stage1_forced_jlens.pt"
    tmp_lens_path = lens_artifact_path.with_suffix(".pt.tmp")
    torch.save(
        {
            "schema_version": SCHEMA_VERSION,
            "created_utc": utc_iso(),
            "model_id": model_id,
            "is_synthetic": bool(is_synthetic),
            "d_model": d_model,
            "global_layers": list(global_layers),
            "kv_shared_start": int(kv_shared_start),
            "plus_id": int(plus_id),
            "minus_id": int(minus_id),
            "gene_ids": gene_ids.detach().cpu(),
            "gene_names": list(gene_names),
            "cytokine_prefix": cytokine_prefix,
            "Q_plus": q_plus.cpu(),
            "Q_minus": q_minus.cpu(),
            "fitted_layers": lens_pack["fitted_layers"],
            "cached_spectral_readouts": lens_pack["cached_spectral_readouts"],
            "cached_source_l23": source_l23_pad,
            "cached_source_mask": source_l23_mask,
            "cached_target_l23": target_l23_mat,
            "cached_x_base": cached_x_base,
            "cached_up_logits": up_logits_mat,
            "cached_dn_logits": dn_logits_mat,
            "cached_signed_scores": signed_targets,
            "cached_meta": cached_meta,
        },
        tmp_lens_path,
    )
    tmp_lens_path.replace(lens_artifact_path)

    assay_counts: dict[str, int] = {}
    for it in cv_items:
        assay_counts[it.assay] = assay_counts.get(it.assay, 0) + 1

    summary = {
        "schema_version": SCHEMA_VERSION,
        "created_utc": utc_iso(),
        "model_id": model_id,
        "is_synthetic": bool(is_synthetic),
        "device": str(device),
        "dtype": str(dtype).replace("torch.", ""),
        "elapsed_sec": round(time.perf_counter() - t_start, 3),
        "num_layers": len(layer_types),
        "global_layers": [f"L{li:02d}" for li in global_layers],
        "kv_shared_start": int(kv_shared_start),
        "d_model": d_model,
        "n_gene_vocab_tokens": len(gene_names),
        "n_calibration_prompts": len(cal_items),
        "n_cv_prompts": len(cv_items),
        "assay_counts": assay_counts,
        "n_jac_probes": int(q_plus.shape[1]),
        "cytokine_prefix": cytokine_prefix,
        "cytokine_prefix_anchor_scores": cytokine_prefix_scores,
        "lens_artifact_path": str(lens_artifact_path),
        "oof_forced_jlens_eval": oof_summary,
        "ostrow_coherence": ostrow_summary,
        "ple_vs_residual_division_of_labor": div_labor_summary,
    }
    atomic_write_json(out_dir / "stage1_summary.json", summary)
    return summary


def _run_synthetic_stage1(
    *,
    device: str,
    dtype: torch.dtype,
    out_dir: pathlib.Path,
    n_experts: int,
    pca_dim: int,
    n_folds: int,
    n_jac_probes: int,
    condense_steps: int,
    seed: int,
    resume: bool,
) -> dict[str, Any]:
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
    gene_ids = torch.arange(64, 192, device=device, dtype=torch.long)
    gene_names = [f"GENE_{i:03d}" for i in range(128)]
    plus_id, minus_id = 2, 3

    cal_items, _ = _build_synthetic_stratified_dataset(
        vocab_size=256,
        n_tahoe_drugs=2,
        n_parse_prompts=2,
        n_k562_prompts=2,
        seq_len=48,
        seed=seed + 500,
    )
    cv_items, ladders = _build_synthetic_stratified_dataset(
        vocab_size=256,
        n_tahoe_drugs=4,
        n_parse_prompts=6,
        n_k562_prompts=6,
        seq_len=48,
        seed=seed,
    )
    return _run_stage1_core(
        model=model,
        model_id="synthetic/mini-gemma4-e4b",
        is_synthetic=True,
        device=device,
        dtype=dtype,
        out_dir=out_dir,
        gene_ids=gene_ids,
        gene_names=gene_names,
        plus_id=plus_id,
        minus_id=minus_id,
        cal_items=cal_items,
        cv_items=cv_items,
        ladder_triplets=ladders,
        n_experts=n_experts,
        pca_dim=min(pca_dim, 16),
        n_folds=n_folds,
        n_jac_probes=min(n_jac_probes, 12),
        condense_steps=min(condense_steps, 60),
        n_ostrow_prompts=4,
        cytokine_prefix=DEFAULT_CYTOKINE_PREFIX,
        cytokine_prefix_scores={"bare": 0.0, "cytokine_prefix": 0.0},
        seed=seed,
        resume=resume,
    )


def _run_live_stage1(
    *,
    model_id: str,
    device: str,
    dtype: torch.dtype,
    out_dir: pathlib.Path,
    n_tahoe_drugs: int,
    n_parse_prompts: int,
    n_k562_prompts: int,
    n_experts: int,
    pca_dim: int,
    n_folds: int,
    n_jac_probes: int,
    condense_steps: int,
    n_ostrow_prompts: int,
    seed: int,
    resume: bool,
) -> dict[str, Any]:
    from huggingface_hub import hf_hub_download
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if device == "cpu":
        raise RuntimeError(
            "Refusing to run 15.46 GB google/cellgemma-e4b on laptop CPU. "
            "Use --dryrun-synthetic locally, or run on Colab Ultra / AWS GPU."
        )

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype).to(device).eval()
    model.requires_grad_(False)

    # Canonical 19,881 HGNC gene vocabulary from kg_sentences.json
    kg_path = hf_hub_download(repo_id=model_id, filename="kg_sentences.json")
    kg_dict_raw = json.loads(pathlib.Path(kg_path).read_text(encoding="utf-8"))
    kg_dict = {str(k).upper(): str(v) for k, v in kg_dict_raw.items()}
    vocab = tokenizer.get_vocab()
    gene_tokens: list[tuple[int, str]] = []
    seen_tids: set[int] = set()
    for sym in sorted(kg_dict.keys()):
        tid = vocab.get(sym)
        if tid is not None and int(tid) not in seen_tids:
            seen_tids.add(int(tid))
            gene_tokens.append((int(tid), sym))
    if len(gene_tokens) < 19000:
        raise RuntimeError(f"Expected ~19,881 canonical gene tokens, found only {len(gene_tokens)}")
    gene_tokens.sort()
    gene_ids = torch.tensor([tid for tid, _ in gene_tokens], device=device, dtype=torch.long)
    gene_names = [g for _, g in gene_tokens]
    id_to_gene = {tid: g for tid, g in gene_tokens}
    gene_to_idx = {g: i for i, g in enumerate(gene_names)}

    plus_id = int(tokenizer.convert_tokens_to_ids("+"))
    minus_id = int(tokenizer.convert_tokens_to_ids("-"))

    # 1. Load Tahoe & K562 controls from controls_sample.json
    ctrl_path = hf_hub_download(repo_id=model_id, filename="controls_sample.json")
    ctrl_data = json.loads(pathlib.Path(ctrl_path).read_text(encoding="utf-8"))

    def _align_expr_to_canonical(expr: np.ndarray, src_genes: Sequence[str]) -> np.ndarray:
        out = np.zeros(len(gene_names), dtype=np.float32)
        for j, g in enumerate(src_genes):
            g_up = g.upper()
            if g_up in gene_to_idx:
                out[gene_to_idx[g_up]] = float(expr[j])
        return out

    tahoe_block = ctrl_data["tahoe"]
    genes_tahoe = [g.upper() for g in tahoe_block["genes"]]
    tahoe_md_raw = json.loads(
        pathlib.Path(hf_hub_download(repo_id=model_id, filename="decoders/tahoe/mean_delta_global.json")).read_text(
            encoding="utf-8"
        )
    )
    tahoe_md = {k.upper(): float(v) for k, v in tahoe_md_raw.items()}
    tahoe_mvec = np.asarray([tahoe_md.get(g, 0.0) for g in genes_tahoe], dtype=np.float32)

    k562_block = ctrl_data["k562"]
    genes_k562 = [g.upper() for g in k562_block["genes"]]
    k562_md_raw = json.loads(
        pathlib.Path(hf_hub_download(repo_id=model_id, filename="decoders/k562/mean_delta_global.json")).read_text(
            encoding="utf-8"
        )
    )
    k562_md = {k.upper(): float(v) for k, v in k562_md_raw.items()}
    k562_mvec = np.asarray([k562_md.get(g, 0.0) for g in genes_k562], dtype=np.float32)

    # 2. Stream real Parse 10M PBMC controls (`dashingcell/Parse_10K_PBMC_cytokines`, k=3, S=52998, log1p)
    parse_data = load_parse_pbmc_controls(model_id, k_cells=3, target_sum=52998.0, max_per_subtype=8, seed=seed)
    parse_controls_flat = [c for sub_list in parse_data["pbs_by_subtype"].values() for c in sub_list]
    if not parse_controls_flat:
        raise RuntimeError("No Parse PBS pseudobulk controls extracted from dashingcell/Parse_10K_PBMC_cytokines")

    cytokine_prefix, prefix_scores = _select_cytokine_prefix_live(
        model,
        tokenizer,
        kg_dict,
        gene_ids,
        id_to_gene,
        plus_id,
        minus_id,
        parse_controls_flat[0],
        device,
    )

    def _tokenize_with_spans(
        prompt: str,
        pert_needle: str,
        *,
        pert_search_start: int = 0,
    ) -> tuple[torch.Tensor, tuple[int, int], tuple[int, int]]:
        ids = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)["input_ids"]
        p_span = _locate_substring_token_span(tokenizer, prompt, pert_needle, search_start=pert_search_start)
        src_start_char = prompt.find("Source: ")
        mg_start_char = prompt.find("\n\nMean Global prediction:")
        if src_start_char < 0 or mg_start_char <= src_start_char:
            raise ValueError("Failed to locate Source: section in prompt")
        src_body = prompt[src_start_char + len("Source: ") : mg_start_char]
        s_span = _locate_substring_token_span(tokenizer, prompt, src_body, search_start=src_start_char)
        return ids, p_span, s_span

    # Build Tahoe stratified prompts across concentrations (0.05, 0.5, 5.0 uM) + ladders
    all_tahoe_items: list[StratifiedPromptItem] = []
    ladders: list[tuple[str, torch.Tensor, torch.Tensor, torch.Tensor]] = []
    tahoe_cells = tahoe_block["cells"]
    n_t_drugs = min(int(n_tahoe_drugs), len(TAHOE_VERIFIED_DRUGS))
    for d_idx, d_info in enumerate(TAHOE_VERIFIED_DRUGS[:n_t_drugs]):
        cell = tahoe_cells[d_idx % len(tahoe_cells)]
        ctrl_e = np.asarray(cell["expression"], dtype=np.float32)
        base_e = np.maximum(0.0, ctrl_e + tahoe_mvec)
        src_sent = str(cell.get("prompt_sentence") or format_top_genes_sentence(ctrl_e, genes_tahoe, k=1000))
        mg_sent = format_top_genes_sentence(base_e, genes_tahoe, k=1000)
        aligned_ctrl = _align_expr_to_canonical(ctrl_e, genes_tahoe)
        aligned_md = _align_expr_to_canonical(tahoe_mvec, genes_tahoe)
        trip: list[torch.Tensor] = []
        for conc in TAHOE_CONCENTRATION_LADDER:
            prompt = _build_cellgemma_drug_prompt(
                drug_name=d_info["canonical"],
                smiles=d_info["smiles"],
                concentration=conc,
                source_sentence=src_sent,
                mean_global_sentence=mg_sent,
                wrap_turn=True,
            )
            smi_line = f"Drug SMILES: {d_info['smiles']}"
            smi_val_start = prompt.find(smi_line) + len("Drug SMILES: ")
            ids, p_span, s_span = _tokenize_with_spans(prompt, d_info["smiles"], pert_search_start=smi_val_start)
            trip.append(ids)
            all_tahoe_items.append(
                StratifiedPromptItem(
                    prompt_id=f"tahoe_{d_info['canonical']}_{conc.replace(' ', '')}",
                    assay="tahoe",
                    pert_name=d_info["canonical"],
                    pert_group=f"tahoe_{d_info['canonical']}",
                    concentration=conc,
                    cell_label=f"tahoe_cell{d_idx % len(tahoe_cells)}",
                    prompt_text=prompt,
                    input_ids=ids,
                    pert_span=p_span,
                    source_span=s_span,
                    ctrl_expr=aligned_ctrl,
                    mean_delta_vec=aligned_md,
                )
            )
        ladders.append((d_info["canonical"], trip[0], trip[1], trip[2]))

    # Build Parse PBMC cytokine prompts
    all_parse_items: list[StratifiedPromptItem] = []
    parse_ligands = [sym for sym in MODE_A_PARSE_LIGANDS.values() if sym in kg_dict]
    for idx_p in range(int(n_parse_prompts)):
        lig = parse_ligands[idx_p % len(parse_ligands)]
        ctrl_rec = parse_controls_flat[idx_p % len(parse_controls_flat)]
        pert_txt = format_cytokine_perturbation_text([lig], kg_dict, prefix=cytokine_prefix)
        prompt = build_perturbation_prompt(
            perturbation_text=pert_txt,
            source_sentence=ctrl_rec["source_sentence"],
            mean_global_sentence=ctrl_rec["mean_global_sentence"],
            wrap_turn=True,
        )
        ids, p_span, s_span = _tokenize_with_spans(prompt, pert_txt)
        all_parse_items.append(
            StratifiedPromptItem(
                prompt_id=f"parse_{lig}_{ctrl_rec['subtype']}_{idx_p}",
                assay="parse",
                pert_name=lig,
                pert_group=f"parse_{lig}",
                concentration="cytokine",
                cell_label=str(ctrl_rec["subtype"]),
                prompt_text=prompt,
                input_ids=ids,
                pert_span=p_span,
                source_span=s_span,
                ctrl_expr=_align_expr_to_canonical(ctrl_rec["ctrl_expr"], parse_data["genes"]),
                mean_delta_vec=_align_expr_to_canonical(parse_data["mean_delta_vec"], parse_data["genes"]),
            )
        )

    # Build K562 genetic knockdown prompts
    all_k562_items: list[StratifiedPromptItem] = []
    k562_cells = k562_block["cells"]
    valid_kd = [g for g in CANONICAL_K562_KNOCKDOWNS if g in kg_dict]
    for idx_k in range(int(n_k562_prompts)):
        g_kd = valid_kd[idx_k % len(valid_kd)]
        cell = k562_cells[idx_k % len(k562_cells)]
        ctrl_e = np.asarray(cell["expression"], dtype=np.float32)
        base_e = np.maximum(0.0, ctrl_e + k562_mvec)
        src_sent = str(cell.get("prompt_sentence") or format_top_genes_sentence(ctrl_e, genes_k562, k=1000))
        mg_sent = format_top_genes_sentence(base_e, genes_k562, k=1000)
        pert_txt = f"Gene knockdown: {kg_dict[g_kd].strip()}"
        prompt = build_perturbation_prompt(
            perturbation_text=pert_txt,
            source_sentence=src_sent,
            mean_global_sentence=mg_sent,
            wrap_turn=True,
        )
        ids, p_span, s_span = _tokenize_with_spans(prompt, pert_txt)
        all_k562_items.append(
            StratifiedPromptItem(
                prompt_id=f"k562_{g_kd}_{idx_k}",
                assay="k562",
                pert_name=g_kd,
                pert_group=f"k562_{g_kd}",
                concentration="CRISPRi",
                cell_label=f"k562_cell{idx_k % len(k562_cells)}",
                prompt_text=prompt,
                input_ids=ids,
                pert_span=p_span,
                source_span=s_span,
                ctrl_expr=_align_expr_to_canonical(ctrl_e, genes_k562),
                mean_delta_vec=_align_expr_to_canonical(k562_mvec, genes_k562),
            )
        )

    # Split disjoint calibration subset (first 3 Tahoe, 2 Parse, 2 K562) vs CV corpus so Q has zero CV leakage
    cal_items = all_tahoe_items[:3] + all_parse_items[:2] + all_k562_items[:2]
    cv_items = all_tahoe_items[3:] + all_parse_items[2:] + all_k562_items[2:]

    return _run_stage1_core(
        model=model,
        model_id=model_id,
        is_synthetic=False,
        device=device,
        dtype=dtype,
        out_dir=out_dir,
        gene_ids=gene_ids,
        gene_names=gene_names,
        plus_id=plus_id,
        minus_id=minus_id,
        cal_items=cal_items,
        cv_items=cv_items,
        ladder_triplets=ladders[: min(8, len(ladders))],
        n_experts=n_experts,
        pca_dim=pca_dim,
        n_folds=n_folds,
        n_jac_probes=n_jac_probes,
        condense_steps=condense_steps,
        n_ostrow_prompts=n_ostrow_prompts,
        cytokine_prefix=cytokine_prefix,
        cytokine_prefix_scores=prefix_scores,
        seed=seed,
        resume=resume,
    )


def main() -> None:
    configure_blas_threads(8)
    parser = argparse.ArgumentParser(description="CW1 Stage-1 Forced-J++ Lens Fit & Coherence/Division-of-Labor Runner.")
    parser.add_argument("--dryrun-synthetic", action="store_true", help="Run real mini Gemma4ForCausalLM dryrun")
    parser.add_argument("--model-id", type=str, default="google/cellgemma-e4b")
    parser.add_argument("--device", type=str, default="cpu", choices=("cpu", "cuda"))
    parser.add_argument("--dtype", type=str, default="float32", choices=("float32", "bfloat16"))
    parser.add_argument("--out-dir", type=pathlib.Path, required=True)
    parser.add_argument("--n-tahoe-drugs", type=int, default=14, help="Tahoe drugs x 3 doses (0.05/0.5/5.0 uM)")
    parser.add_argument("--n-parse-prompts", type=int, default=20, help="Stratified Parse 10M PBMC cytokine prompts")
    parser.add_argument("--n-k562-prompts", type=int, default=18, help="Stratified K562 genetic knockdown prompts")
    parser.add_argument("--n-experts", type=int, default=8)
    parser.add_argument("--pca-dim", type=int, default=64)
    parser.add_argument("--n-folds", type=int, default=4)
    parser.add_argument("--n-jac-probes", type=int, default=16)
    parser.add_argument("--condense-steps", type=int, default=160)
    parser.add_argument("--n-ostrow-prompts", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    dtype = _parse_dtype(args.dtype)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.dryrun_synthetic:
        summary = _run_synthetic_stage1(
            device=args.device,
            dtype=dtype,
            out_dir=args.out_dir,
            n_experts=args.n_experts,
            pca_dim=args.pca_dim,
            n_folds=args.n_folds,
            n_jac_probes=args.n_jac_probes,
            condense_steps=args.condense_steps,
            seed=args.seed,
            resume=args.resume,
        )
    else:
        summary = _run_live_stage1(
            model_id=args.model_id,
            device=args.device,
            dtype=dtype,
            out_dir=args.out_dir,
            n_tahoe_drugs=args.n_tahoe_drugs,
            n_parse_prompts=args.n_parse_prompts,
            n_k562_prompts=args.n_k562_prompts,
            n_experts=args.n_experts,
            pca_dim=args.pca_dim,
            n_folds=args.n_folds,
            n_jac_probes=args.n_jac_probes,
            condense_steps=args.condense_steps,
            n_ostrow_prompts=args.n_ostrow_prompts,
            seed=args.seed,
            resume=args.resume,
        )

    best_m = summary["oof_forced_jlens_eval"]["best_layer_metrics"]
    ost_s = summary["ostrow_coherence"]["short_lag_coherence"]["observed"]
    ost_l = summary["ostrow_coherence"]["long_lag_coherence"]["observed"]
    print(
        f"[CW1 Stage-1] best_layer={summary['oof_forced_jlens_eval']['best_global_layer']} "
        f"jpp_signed_r={best_m['jpp_signed_recall']:.3f} unif_r={best_m['unif_signed_recall']:.3f} "
        f"logit_r={best_m['logit_signed_recall']:.3f} "
        f"ostrow_short_rho_tau={ost_s['rho_tau_lag']:.3f} ostrow_long_rho_tau={ost_l['rho_tau_lag']:.3f} "
        f"elapsed={summary['elapsed_sec']}s"
    )


if __name__ == "__main__":
    main()
