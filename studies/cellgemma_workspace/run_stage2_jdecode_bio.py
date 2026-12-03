"""Stage-2 CovariancePooledJDecode, Mode A Primary-PBMC Epistasis & Stress Reversal, & Mode B OOD Auditor (`CW1`).

Supports both:
  1. `--dryrun-synthetic --device {cpu,cuda} --dtype {float32,bfloat16}` on a real mini `Gemma4ForCausalLM`.
  2. Live `google/cellgemma-e4b` execution with `--resume` and optional `--stage1-dir`
     (loads cached `stage1_forced_jlens.pt`, or computes global-layer readouts directly when omitted).

Implements three integrated Stage-2 components:
  - **Part 2A (`H_CW4`)**: Trains `CovariancePooledJDecode` (Layer-23 frozen-PCA `cov_proj`,
    centered correlation covariance) vs matched-parameter `MeanPooledJDecode` (covariance features
    zeroed), Official Stage 1+2 `ExpressionDecoder`, and Mean Shift on held-out perturbations and
    cross-assay transfer (`Tahoe -> Parse PBMC / K562`), reporting Pearson Delta, DEG Recall@50,
    and wall-clock latency speedup over AR decoding.
  - **Part 2B (Mode A — Primary Healthy Human PBMCs & `H_CW6`)**: Runs Abay's `MODE_A_PARSE_LIGANDS`
    on real healthy human PBMC controls (`dashingcell/Parse_10K_PBMC_cytokines` with exact `k=3,
    S=52,998, log1p` + `decoders/parse/mean_delta_global.json`, plus `dong_2023.h5ad` when
    reachable on the VM), 4-prompt counterfactual bilinear + gate-threshold epistasis
    (`compute_counterfactual_epistasis`, `E_cross + E_gate`) across combinatorial immune-metabolic
    pairs and PBMC subtypes, causal validation via norm-preserving oblique J-space clamping
    (`oblique_jspace_patch(..., preserve_norm=True)`) vs random-direction clamps, and differentiable
    sparse inverse stress reversal on published PBMC signatures (post-half-marathon Veschetti 2025,
    24h sleep-loss Wang 2023, SenMayo 125-gene SASP panel) vs random-direction nulls.
  - **Part 2C (Mode B — Conformal OOD Abstention & 4-Metric Honesty Auditor)**: Calibrates a
    composite OOD nonconformity score (Layer-23 `[U_core, U_resid]` Mahalanobis distance,
    `Pert->Target` J-norm, PLE L1 share, sign/gene entropy) at the 95% finite-sample conformal
    quantile on held-out `Tahoe` drugs, and audits Abay's full Mode B panel (in-domain Tahoe/L1000,
    zero-shot SMILES, OOD peptide negative controls) across all 4 honesty metrics.

Saves:
  - `<out-dir>/stage2_summary.json`
  - `<out-dir>/stage2_mode_a_pbmc.json`
  - `<out-dir>/stage2_mode_b_compounds.jsonl`
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import time
import urllib.error
import urllib.request
from typing import Any, Callable, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from studies.cellgemma_workspace.forced_jlens import (
    CovariancePooledJDecode,
    cellgemma_positivity_bound,
    compute_counterfactual_epistasis,
    oblique_jspace_patch,
    select_global_layer_indices,
)
from studies.cellgemma_workspace.personal_profile import (
    DEFAULT_FITNESS_REPO,
    IN_DOMAIN_SMALL_MOLECULES,
    MODE_A_PARSE_LIGANDS,
    OOD_PEPTIDE_ALIASES,
    TAHOE_VERIFIED_DRUGS,
    ZEROSHOT_SMILES_CANDIDATES,
    build_personal_profile_manifest,
)
from studies.cellgemma_workspace.ple_relp import (
    _get_text_backbone,
    build_synthetic_gemma4_e4b,
    compute_uncancelled_ple_share,
    ple_relp_context,
    prepare_gemma4_ple_leaves,
)
from studies.cellgemma_workspace.run_stage0_diagnostic import (
    _build_cellgemma_drug_prompt,
    _jaccard_set,
    _locate_substring_token_span,
    _parse_dtype,
    _parse_signed_deg_sequence,
)
from studies.cellgemma_workspace.run_stage1_forced_jlens import (
    CANONICAL_PBMC_SUBTYPES,
    DEFAULT_CYTOKINE_PREFIX,
    TAHOE_CONCENTRATION_LADDER,
    _build_synthetic_stratified_dataset,
    _entropy_from_logits,
    _pack_source_l23_batch,
    _recall_at_k,
    build_perturbation_prompt,
    compute_centered_signed_gene_scores,
    compute_dose_trajectory_curvature,
    fit_pca_basis_fp64,
    format_cytokine_perturbation_text,
    format_top_genes_sentence,
    load_parse_pbmc_controls,
    pseudobulk_raw_counts_to_log1p,
)
from studies.cellgemma_workspace.schema import (
    SCHEMA_VERSION,
    atomic_write_json,
    read_jsonl_strict,
    utc_iso,
    write_jsonl_strict,
)
from studies.keygraft.lib.v4_utils import configure_blas_threads, resolve_linalg_device

DONG_2023_URL = "https://exampledata.scverse.org/pertpy/dong_2023.h5ad"

MODE_A_COMBINATORIAL_PAIRS: tuple[tuple[str, str], ...] = (
    ("IFNB1", "TNF"),
    ("IFNB1", "IL6"),
    ("LEP", "IL6"),
    ("TNF", "IL10"),
    ("IFNL1", "TNF"),
)

MODE_B_IN_DOMAIN_NAMES: tuple[str, ...] = (
    "Rapamycin",
    "Everolimus",
    "Metformin",
    "Berberine",
    "Canagliflozin",
    "Resveratrol",
    "Quercetin",
    "Dexamethasone",
    "Ibuprofen",
    "Modafinil",
    "Tadalafil",
    "Nicotinamide",
    "Spermidine",
    "Caffeine",
    "Melatonin",
    "Lithium",
    "Oxytocin",
)

MODE_B_ZEROSHOT_NAMES: tuple[str, ...] = (
    "Mirodenafil",
    "Bromantane",
    "Urolithin A",
    "ACD856",
)

MODE_B_OOD_PEPTIDE_NAMES: tuple[str, ...] = (
    "BPC-157",
    "TB-500",
    "Ipamorelin",
    "Epitalon",
    "Pinealon",
    "Semax",
    "Selank",
    "Tirzepatide",
)

# Curated MSigDB / Hallmark Cancer Cell-Cycle & Proliferation Genes (E2F + G2M Checkpoint core)
HALLMARK_CANCER_CYCLE_GENES: tuple[str, ...] = (
    "MKI67", "TOP2A", "CDK1", "CDK2", "CDK4", "CCNA2", "CCNB1", "CCNB2", "CCND1", "CCNE1",
    "CDC20", "CDC25A", "CDC25C", "BUB1", "BUB1B", "AURKA", "AURKB", "PLK1", "BIRC5", "E2F1",
    "PCNA", "MCM2", "MCM3", "MCM4", "MCM5", "MCM6", "MCM7", "RRM2", "TYMS", "UBE2C",
    "NUSAP1", "TPX2", "CENPF", "KIF11", "KIF23", "MYBL2", "FOXM1", "CHEK1", "BRCA1", "RAD51",
)

# Curated Saul et al. (2022, Nature Communications) 125-gene Human SenMayo SASP Aging Panel
SENMAYO_125_GENES: tuple[str, ...] = (
    "ACVR1B", "ANG", "ANGPT1", "ANGPTL4", "AREG", "AXL", "BEX3", "BMP2", "BMP6", "C3",
    "CCL1", "CCL2", "CCL3", "CCL3L1", "CCL4", "CCL5", "CCL7", "CCL8", "CCL13", "CCL16",
    "CCL20", "CCL24", "CCL26", "CD55", "CD9", "CDKN1A", "CSF1", "CSF2", "CSF2RB", "CST4",
    "CTNNB1", "CTSB", "CXCL1", "CXCL2", "CXCL3", "CXCL8", "CXCL10", "CXCL12", "CXCL16", "CXCR2",
    "DKK1", "EDN1", "EGF", "EGFR", "EREG", "ESM1", "ETS2", "FAS", "FGF1", "FGF2",
    "FGF7", "GDF15", "GEM", "GMFG", "HGF", "HMGB1", "ICAM1", "ICAM3", "IGF1", "IGFBP1",
    "IGFBP2", "IGFBP3", "IGFBP4", "IGFBP5", "IGFBP6", "IGFBP7", "IL1A", "IL1B", "IL2", "IL6",
    "IL6ST", "IL7", "IL10", "IL13", "IL15", "IL18", "IL32", "INHA", "IQGAP2", "ITGA2",
    "ITPKA", "JUN", "KITLG", "LCP1", "MIF", "MMP1", "MMP2", "MMP3", "MMP9", "MMP10",
    "MMP12", "MMP13", "MMP14", "NAP1L4", "NRG1", "PAPPA", "PECAM1", "PGF", "PLAT", "PLAU",
    "PLAUR", "PTBP1", "PTGER2", "PTGES", "RPS6KA5", "SCAMP4", "SELPLG", "SEMA3F", "SERPINB4", "SERPINE1",
    "SERPINE2", "SPP1", "SPX", "TIMP2", "TNF", "TNFRSF1A", "TNFRSF1B", "TNFRSF10C", "TNFRSF11B", "TUBGCP2",
    "VEGFA", "VEGFC", "VGF", "WNT2", "WNT16",
)

# Explicit Conserved Metabolic / Longevity / Stress / Immune Pathway Gene Sets (Mode B Honesty Auditor)
CONSERVED_PATHWAY_GENE_SETS: dict[str, tuple[str, ...]] = {
    "mtor_translation": (
        "MTOR", "RPTOR", "RICTOR", "RPS6KB1", "EIF4EBP1", "ULK1", "TFEB", "DDIT4",
        "SESN2", "TSC1", "TSC2", "AKT1", "DEPTOR", "LARP1", "EIF4E", "RPS6",
    ),
    "ampk_metabolic": (
        "PRKAA1", "PRKAA2", "PRKAB1", "STK11", "PPARGC1A", "PPARGC1B", "TFAM", "NDUFS1",
        "COX4I1", "ATP5F1A", "CPT1A", "ACACA", "FASN", "SREBF1", "SREBF2", "LDLR",
        "PCSK9", "SLC2A4", "PCK1", "G6PC",
    ),
    "nrf2_antioxidant": (
        "NFE2L2", "KEAP1", "HMOX1", "NQO1", "GCLC", "GCLM", "TXNRD1", "SRXN1",
        "PRDX1", "SOD1", "SOD2", "CAT", "GPX1", "GPX4", "GSTA1", "GSTM1",
        "SLC7A11", "FTH1", "FTL",
    ),
    "nfkb_inflammation": (
        "NFKB1", "NFKB2", "RELA", "NFKBIA", "TNFAIP3", "TNF", "IL1B", "IL6",
        "CXCL8", "CCL2", "PTGS2", "ICAM1", "VCAM1", "STAT3", "SOCS3", "RELB",
        "TRAF1", "BIRC3",
    ),
    "autophagy_mitophagy": (
        "BECN1", "MAP1LC3A", "MAP1LC3B", "SQSTM1", "ATG5", "ATG7", "ATG12", "ATG16L1",
        "LAMP1", "LAMP2", "CTSD", "CTSB", "GABARAP", "GABARAPL1", "PINK1", "PRKN",
        "BNIP3", "BNIP3L", "OPTN", "WIPI1",
    ),
    "senmayo_sasp": SENMAYO_125_GENES,
}

# Curated Published Human PBMC Stress Signatures (Mode A Differentiable Inverse Stress Reversal)
PBMC_STRESS_SIGNATURES: dict[str, dict[str, Any]] = {
    "post_half_marathon_veschetti_2025": {
        "description": "Acute endurance inflammation / myokine recovery shift in human PBMCs (Veschetti et al. 2025)",
        "stress_up": (
            "IL6", "TNF", "IL1B", "S100A8", "S100A9", "S100A12", "NAMPT", "PTGS2",
            "NFKBIA", "TNFAIP3", "SOCS3", "CXCL8", "CCL3", "CCL4", "FOS", "JUN",
            "DUSP1", "HSP90AA1", "HSPA1A", "HSPA1B", "HMOX1", "SOD2",
        ),
        "stress_down": (
            "HLA-DRA", "HLA-DRB1", "HLA-DPA1", "HLA-DPB1", "CD74", "IL7R", "TCF7", "LEF1",
            "CCR7", "SELL", "KLRB1", "GZMA", "GZMB", "PRF1", "NKG7", "GNLY",
        ),
    },
    "sleep_loss_24h_wang_2023": {
        "description": "24h total sleep deprivation antiviral/ISG suppression + NF-kB/UPR activation (Wang et al. 2023)",
        "stress_up": (
            "NFKB1", "NFKBIA", "RELA", "IL1B", "TNF", "CXCL8", "PTGS2", "JUNB",
            "FOSB", "ATF3", "DDIT3", "HSPA5", "PER1", "PER2", "NR1D1", "FKBP5",
            "TSC22D3", "ZFP36", "DUSP1", "MCL1",
        ),
        "stress_down": (
            "STAT1", "STAT2", "IRF7", "IRF9", "MX1", "MX2", "OAS1", "OAS2",
            "OAS3", "ISG15", "IFIT1", "IFIT2", "IFIT3", "IFITM1", "IFITM3", "RSAD2",
            "IFI44L", "GBP1", "CXCL10", "EIF2AK2",
        ),
    },
    "senmayo_125_sasp_aging": {
        "description": "SenMayo 125-gene SASP / PBMC immunosenescence aging signature (Saul et al. 2022)",
        "stress_up": SENMAYO_125_GENES,
        "stress_down": (
            "TCF7", "LEF1", "CCR7", "SELL", "IL7R", "CD27", "CD28", "BACH2",
            "FOXP1", "S1PR1", "STAT1", "IRF7",
        ),
    },
}


# ---------------------------------------------------------------------------
# Part 2A: Matched-Param MeanPooledJDecode Ablation & Official Stage-2 Parity
# ---------------------------------------------------------------------------


class MeanPooledJDecode(CovariancePooledJDecode):
    """Matched-parameter ablation of `CovariancePooledJDecode` zeroing all covariance features.

    Retains identical weight shapes and parameter count to `CovariancePooledJDecode`, keeping only
    the first-moment pooling features `[unit_mu, 0, log_mu_norm, 0]` so any gain of
    `CovariancePooledJDecode` over `MeanPooledJDecode` strictly isolates second-moment covariance pooling.
    """

    def pool_source_covariance(
        self,
        source_hidden: torch.Tensor,
        source_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        ctx = super().pool_source_covariance(source_hidden, source_mask=source_mask)
        tri_dim = (self.cov_rank * (self.cov_rank + 1)) // 2
        out = ctx.clone()
        # Layout: [unit_mu (r), corr_tri (tri_dim), log_mu_norm (1), log_trace (1)]
        out[:, self.cov_rank : self.cov_rank + tri_dim] = 0.0
        out[:, -1] = 0.0
        return out


class OfficialExpressionDecoder(nn.Module):
    """Exact architecture matching `google/cellgemma-e4b` `decoders/<dataset>/model.safetensors` (`engine.py:316-339`)."""

    def __init__(self, input_dim: int = 12, hidden_dims: Sequence[int] = (32, 32, 32)) -> None:
        super().__init__()
        self.input_dim = int(input_dim)
        d = self.input_dim + 1  # features + control_expression
        self.bn0 = nn.BatchNorm1d(d)
        layers: list[nn.Module] = [self.bn0]
        for h in hidden_dims:
            layers.append(nn.Linear(d, int(h)))
            layers.append(nn.ReLU())
            d = int(h)
        layers.append(nn.Linear(d, 1))
        self.mlp = nn.Sequential(*layers)

    def forward(self, features: torch.Tensor, control_expression: torch.Tensor) -> torch.Tensor:
        ctrl = control_expression.float().view(-1, 1)
        x = self.mlp(torch.cat([features.float(), ctrl], dim=1)).squeeze(-1)
        return cellgemma_positivity_bound(x, ctrl.squeeze(-1), eps=1e-6, add_eps=True)


def _apply_logit_softcap(raw_logits: torch.Tensor, softcap: float) -> torch.Tensor:
    lf = raw_logits.float()
    if softcap > 0.0:
        return float(softcap) * torch.tanh(lf / float(softcap))
    return lf


def _select_disjoint_up_down_indices(
    up_logits: torch.Tensor,
    dn_logits: torch.Tensor,
    signed_scores: torch.Tensor,
    k: int,
) -> tuple[list[int], list[int]]:
    """Select disjoint top-`k` UP (separate `+` branch) and top-`k` DOWN (separate `-` branch) gene indices.

    Mirrors CellGemma's non-duplicate `seen` grammar (`engine.py:745-757`): separate `+`/`-` rankings
    without slot-0 `+28 nat` bias, resolving any gene present in both candidate lists by centered sign.
    """
    g = int(up_logits.numel())
    k_eff = min(int(k), g // 2)
    if k_eff <= 0:
        return [], []
    cand_up = torch.topk(up_logits.detach().float(), k=min(k_eff * 2, g)).indices.tolist()
    cand_dn = torch.topk(dn_logits.detach().float(), k=min(k_eff * 2, g)).indices.tolist()
    sf = signed_scores.detach().float()
    up_set = set(cand_up)
    dn_set = set(cand_dn)
    overlap = up_set & dn_set
    up_out: list[int] = []
    dn_out: list[int] = []
    for idx in cand_up:
        if idx in overlap and float(sf[idx].item()) < 0.0:
            continue
        up_out.append(int(idx))
        if len(up_out) >= k_eff:
            break
    taken = set(up_out)
    for idx in cand_dn:
        if idx in taken:
            continue
        dn_out.append(int(idx))
        if len(dn_out) >= k_eff:
            break
    return up_out, dn_out


def fit_frozen_pca_cov_proj(
    decoder: CovariancePooledJDecode,
    train_source_hidden: torch.Tensor,
    source_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Initialize `decoder.cov_proj` to frozen top-`cov_rank` PCA of Layer-23 `Source:` states."""
    if source_mask is not None:
        flat = train_source_hidden[source_mask.bool()].detach().float()
    else:
        flat = train_source_hidden.reshape(-1, train_source_hidden.shape[-1]).detach().float()
    if flat.shape[0] < 2:
        raise ValueError(f"Need >= 2 unmasked source tokens to fit frozen PCA, got {flat.shape[0]}")

    _, comps, _ = fit_pca_basis_fp64(flat, decoder.cov_rank, center=True)  # [k, d]
    r = decoder.cov_rank
    d = decoder.d_model
    weight_init = torch.zeros((r, d), dtype=torch.float32)
    weight_init[: comps.shape[0]] = comps
    with torch.no_grad():
        decoder.cov_proj.weight.copy_(weight_init.to(device=decoder.cov_proj.weight.device, dtype=decoder.cov_proj.weight.dtype))
    decoder.cov_proj.weight.requires_grad_(False)
    return weight_init


def pearson_1d(x: torch.Tensor, y: torch.Tensor) -> float:
    xf = x.detach().float().view(-1)
    yf = y.detach().float().view(-1)
    if xf.numel() < 2 or xf.numel() != yf.numel():
        return 0.0
    xc = xf - xf.mean()
    yc = yf - yf.mean()
    denom = float(torch.linalg.norm(xc).item() * torch.linalg.norm(yc).item())
    if denom < 1e-12:
        return 0.0
    return float((xc * yc).sum().item() / denom)


def _train_jdecode_model(
    decoder: CovariancePooledJDecode,
    spec_tr: torch.Tensor,
    src_tr: torch.Tensor,
    mask_tr: torch.Tensor,
    xb_tr: torch.Tensor,
    y_tr: torch.Tensor,
    *,
    epochs: int = 80,
    lr: float = 3e-3,
    weight_decay: float = 1e-4,
    device: str = "cpu",
) -> CovariancePooledJDecode:
    decoder = decoder.to(device=device, dtype=torch.float32)
    spec_d = spec_tr.to(device=device, dtype=torch.float32)
    src_d = src_tr.to(device=device, dtype=torch.float32)
    mask_d = mask_tr.to(device=device, dtype=torch.bool)
    xb_d = xb_tr.to(device=device, dtype=torch.float32)
    y_d = y_tr.to(device=device, dtype=torch.float32)

    trainable = [p for p in decoder.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=float(lr), weight_decay=float(weight_decay))
    decoder.train()
    for _ in range(int(epochs)):
        opt.zero_grad()
        pred = decoder(spec_d, src_d, xb_d, source_mask=mask_d)
        mse = F.mse_loss(pred, y_d)
        # Pearson correlation alignment term stabilizes gene ranking across assays
        p_c = pred - pred.mean(dim=-1, keepdim=True)
        y_c = y_d - y_d.mean(dim=-1, keepdim=True)
        cos_loss = 1.0 - F.cosine_similarity(p_c, y_c, dim=-1).mean()
        loss = mse + 0.25 * cos_loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, max_norm=2.0)
        opt.step()
    decoder.eval()
    return decoder


def _evaluate_jdecode_predictions(
    preds: torch.Tensor,
    targets: torch.Tensor,
    *,
    top_k: int = 50,
) -> dict[str, float]:
    n, g = targets.shape
    k_eff = min(int(top_k), max(4, g // 4))
    pearsons: list[float] = []
    recalls: list[float] = []
    mses: list[float] = []
    for i in range(n):
        pearsons.append(pearson_1d(preds[i], targets[i]))
        tgt_top = torch.topk(targets[i].abs(), k=k_eff).indices
        recalls.append(_recall_at_k(preds[i].abs(), tgt_top, k_eff))
        mses.append(float(F.mse_loss(preds[i].float(), targets[i].float()).item()))
    return {
        "n_samples": int(n),
        "pearson_delta": float(np.mean(pearsons)) if pearsons else 0.0,
        "deg_recall_at_k": float(np.mean(recalls)) if recalls else 0.0,
        "mse": float(np.mean(mses)) if mses else 0.0,
        "eval_top_k": int(k_eff),
    }


def _reconstruct_from_ranked_degs(
    up_indices: Sequence[int],
    dn_indices: Sequence[int],
    x_base_1d: torch.Tensor,
    decoder: OfficialExpressionDecoder,
    device: str,
    *,
    is_truncated: bool = False,
) -> torch.Tensor:
    g = int(x_base_1d.numel())
    out = torch.zeros(g, dtype=torch.float32)
    feats: list[list[float]] = []
    ctrls: list[float] = []
    idxs: list[int] = []
    task_oh = [0.0] * 7 + [1.0]
    eff_up = float(max(len(up_indices), 550) if is_truncated else len(up_indices))
    eff_dn = float(max(len(dn_indices), 550) if is_truncated else len(dn_indices))
    for is_up, idx_list in ((1.0, up_indices), (0.0, dn_indices)):
        for rank, g_idx in enumerate(idx_list):
            feats.append([is_up, float(rank), eff_up, eff_dn] + task_oh)
            ctrls.append(float(x_base_1d[g_idx].item()))
            idxs.append(int(g_idx))
    if not idxs:
        return out
    decoder.eval()
    with torch.no_grad():
        deltas = decoder(
            torch.tensor(feats, device=device, dtype=torch.float32),
            torch.tensor(ctrls, device=device, dtype=torch.float32),
        ).cpu()
    out[torch.tensor(idxs, dtype=torch.long)] = deltas
    return out


def run_part_2a_jdecode_benchmark(
    *,
    spectral_readouts: torch.Tensor,
    source_l23: torch.Tensor,
    source_mask: torch.Tensor,
    x_base: torch.Tensor,
    target_deltas: torch.Tensor,
    meta: Sequence[dict[str, Any]],
    ar_latency_ms: float,
    official_stage12_preds_by_idx: dict[int, torch.Tensor] | None,
    official_decoder: OfficialExpressionDecoder | None,
    device: str,
    cov_rank: int = 16,
    hidden_dim: int = 64,
    epochs: int = 80,
    seed: int = 42,
    trained_out: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Train & compare `CovariancePooledJDecode` vs matched-param `MeanPooledJDecode` vs Official Stage 1+2 & Mean Shift."""
    n_tot, g_dim, n_glob, _ = spectral_readouts.shape
    d_model = int(source_l23.shape[-1])
    eff_rank = min(int(cov_rank), d_model, max(2, int(source_mask.sum().item()) // 2))

    tahoe_idx = [i for i, m in enumerate(meta) if m["assay"] == "tahoe"]
    parse_idx = [i for i, m in enumerate(meta) if m["assay"] == "parse"]
    k562_idx = [i for i, m in enumerate(meta) if m["assay"] == "k562"]
    if len(tahoe_idx) < 4:
        raise ValueError(f"Need >= 4 Tahoe prompts for Part 2A split, got {len(tahoe_idx)}")

    # Perturbation-disjoint Tahoe train / held-out split (75% / 25% of unique Tahoe drugs)
    tahoe_groups = sorted({str(meta[i]["pert_group"]) for i in tahoe_idx})
    n_val_groups = max(1, len(tahoe_groups) // 4)
    val_groups = set(tahoe_groups[-n_val_groups:])
    tr_idx = [i for i in tahoe_idx if str(meta[i]["pert_group"]) not in val_groups]
    ho_idx = [i for i in tahoe_idx if str(meta[i]["pert_group"]) in val_groups]
    if not tr_idx or not ho_idx:
        split_pt = max(1, (3 * len(tahoe_idx)) // 4)
        tr_idx = tahoe_idx[:split_pt]
        ho_idx = tahoe_idx[split_pt:]

    torch.manual_seed(int(seed))
    cov_dec = CovariancePooledJDecode(
        d_model=d_model, n_global_layers=n_glob, cov_rank=eff_rank, hidden_dim=hidden_dim, freeze_cov_proj=True
    )
    torch.manual_seed(int(seed))
    mean_dec = MeanPooledJDecode(
        d_model=d_model, n_global_layers=n_glob, cov_rank=eff_rank, hidden_dim=hidden_dim, freeze_cov_proj=True
    )

    n_params_cov = sum(p.numel() for p in cov_dec.parameters())
    n_params_mean = sum(p.numel() for p in mean_dec.parameters())
    if n_params_cov != n_params_mean:
        raise RuntimeError(f"Parameter count mismatch: cov={n_params_cov} vs mean={n_params_mean}")

    fit_frozen_pca_cov_proj(cov_dec, source_l23[tr_idx], source_mask[tr_idx])
    fit_frozen_pca_cov_proj(mean_dec, source_l23[tr_idx], source_mask[tr_idx])

    cov_dec = _train_jdecode_model(
        cov_dec,
        spectral_readouts[tr_idx],
        source_l23[tr_idx],
        source_mask[tr_idx],
        x_base[tr_idx],
        target_deltas[tr_idx],
        epochs=epochs,
        device=device,
    )
    mean_dec = _train_jdecode_model(
        mean_dec,
        spectral_readouts[tr_idx],
        source_l23[tr_idx],
        source_mask[tr_idx],
        x_base[tr_idx],
        target_deltas[tr_idx],
        epochs=epochs,
        device=device,
    )

    # Mean shift baseline = training-set global mean delta across genes
    mean_shift_vec = target_deltas[tr_idx].mean(dim=0, keepdim=True)  # [1, G]

    # Measure single-sample J-Decode wall-clock latency
    cov_dec.eval()
    mean_dec.eval()
    t_lat_samples: list[float] = []
    with torch.no_grad():
        s0 = spectral_readouts[ho_idx[:1]].to(device=device, dtype=torch.float32)
        src0 = source_l23[ho_idx[:1]].to(device=device, dtype=torch.float32)
        m0 = source_mask[ho_idx[:1]].to(device=device, dtype=torch.bool)
        xb0 = x_base[ho_idx[:1]].to(device=device, dtype=torch.float32)
        for _ in range(5):
            if torch.cuda.is_available() and device == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            _ = cov_dec(s0, src0, xb0, source_mask=m0)
            if torch.cuda.is_available() and device == "cuda":
                torch.cuda.synchronize()
            t_lat_samples.append((time.perf_counter() - t0) * 1000.0)
    jdecode_latency_ms = float(np.median(t_lat_samples))

    # Build lightweight rank-MLP Stage-1+2 baseline if no live AR predictions were passed (synthetic mode)
    if official_stage12_preds_by_idx is None:
        rank_dec = official_decoder if official_decoder is not None else OfficialExpressionDecoder()
        rank_dec = rank_dec.to(device=device, dtype=torch.float32)
        # Fit 40 steps on Tahoe training signed ranks so Stage 1+2 baseline is realistic in synthetic dryrun
        opt_r = torch.optim.Adam(rank_dec.parameters(), lr=5e-3)
        k_rank = min(25, g_dim // 4)
        for _ in range(30):
            opt_r.zero_grad()
            loss_r = torch.zeros((), device=device)
            for idx_i in tr_idx[: min(8, len(tr_idx))]:
                signed_approx = spectral_readouts[idx_i, :, -1, 0] - spectral_readouts[idx_i, :, -1, 1]
                up_i = torch.topk(signed_approx, k=k_rank).indices.tolist()
                dn_i = torch.topk(-signed_approx, k=k_rank).indices.tolist()
                task_oh = [0.0] * 7 + [1.0]
                feats_b, ctrls_b, idxs_b = [], [], []
                for is_up, lst in ((1.0, up_i), (0.0, dn_i)):
                    for rk, gi in enumerate(lst):
                        feats_b.append([is_up, float(rk), float(len(up_i)), float(len(dn_i))] + task_oh)
                        ctrls_b.append(float(x_base[idx_i, gi].item()))
                        idxs_b.append(gi)
                d_pred = rank_dec(
                    torch.tensor(feats_b, device=device, dtype=torch.float32),
                    torch.tensor(ctrls_b, device=device, dtype=torch.float32),
                )
                d_tgt = target_deltas[idx_i, idxs_b].to(device=device, dtype=torch.float32)
                loss_r = loss_r + F.mse_loss(d_pred, d_tgt)
            loss_r.backward()
            opt_r.step()
        rank_dec.eval()
        official_stage12_preds_by_idx = {}
        for idx_i in range(n_tot):
            signed_approx = spectral_readouts[idx_i, :, -1, 0] - spectral_readouts[idx_i, :, -1, 1]
            up_i = torch.topk(signed_approx, k=k_rank).indices.tolist()
            dn_i = torch.topk(-signed_approx, k=k_rank).indices.tolist()
            official_stage12_preds_by_idx[idx_i] = _reconstruct_from_ranked_degs(
                up_i, dn_i, x_base[idx_i], rank_dec, device
            )

    def _eval_split(indices: list[int]) -> dict[str, Any]:
        if not indices:
            return {"n_samples": 0}
        with torch.no_grad():
            p_cov = cov_dec(
                spectral_readouts[indices].to(device=device, dtype=torch.float32),
                source_l23[indices].to(device=device, dtype=torch.float32),
                x_base[indices].to(device=device, dtype=torch.float32),
                source_mask=source_mask[indices].to(device=device, dtype=torch.bool),
            ).cpu()
            p_mean = mean_dec(
                spectral_readouts[indices].to(device=device, dtype=torch.float32),
                source_l23[indices].to(device=device, dtype=torch.float32),
                x_base[indices].to(device=device, dtype=torch.float32),
                source_mask=source_mask[indices].to(device=device, dtype=torch.bool),
            ).cpu()
        p_shift = mean_shift_vec.expand(len(indices), -1)
        y_tgt = target_deltas[indices].cpu()
        res: dict[str, Any] = {
            "n_samples": len(indices),
            "covariance_pooled_jdecode": _evaluate_jdecode_predictions(p_cov, y_tgt),
            "mean_pooled_jdecode_ablation": _evaluate_jdecode_predictions(p_mean, y_tgt),
            "mean_shift_baseline": _evaluate_jdecode_predictions(p_shift, y_tgt),
        }
        avail_s12 = [i for i in indices if i in official_stage12_preds_by_idx]
        if avail_s12:
            p_s12 = torch.stack([official_stage12_preds_by_idx[i] for i in avail_s12], dim=0)
            y_s12 = target_deltas[avail_s12].cpu()
            res["official_stage12_baseline"] = _evaluate_jdecode_predictions(p_s12, y_s12)
        return res

    heldout_res = _eval_split(ho_idx)
    xfer_parse_res = _eval_split(parse_idx)
    xfer_k562_res = _eval_split(k562_idx)
    cross_assay_idx = parse_idx + k562_idx
    xfer_all_res = _eval_split(cross_assay_idx)

    speedup = float(ar_latency_ms / max(jdecode_latency_ms, 1e-4))
    if trained_out is not None:
        trained_out.update(
            {
                "cov_dec": cov_dec,
                "mean_dec": mean_dec,
                "mean_shift_vec": mean_shift_vec,
                "tr_idx": list(tr_idx),
                "ho_idx": list(ho_idx),
            }
        )
    return {
        "n_train_tahoe": len(tr_idx),
        "n_heldout_tahoe": len(ho_idx),
        "n_cross_assay_parse": len(parse_idx),
        "n_cross_assay_k562": len(k562_idx),
        "cov_rank": eff_rank,
        "hidden_dim": int(hidden_dim),
        "n_params_covariance_pooled": int(n_params_cov),
        "n_params_mean_pooled": int(n_params_mean),
        "cov_proj_frozen": not bool(cov_dec.cov_proj.weight.requires_grad),
        "jdecode_latency_ms": jdecode_latency_ms,
        "ar_latency_ms": float(ar_latency_ms),
        "latency_speedup_vs_ar": speedup,
        "heldout_tahoe_perturbations": heldout_res,
        "cross_assay_tahoe_to_parse": xfer_parse_res,
        "cross_assay_tahoe_to_k562": xfer_k562_res,
        "cross_assay_combined": xfer_all_res,
    }


# ---------------------------------------------------------------------------
# Part 2B: Mode A — PBMC Epistasis, Oblique Hub Clamping (`H_CW6`), & Inverse Stress Reversal
# ---------------------------------------------------------------------------


def evaluate_oblique_epistasis_clamp(
    *,
    h_base: torch.Tensor,
    h_a: torch.Tensor,
    h_b: torch.Tensor,
    h_ab: torch.Tensor,
    v_hubs: torch.Tensor,
    readout_fn: Callable[[torch.Tensor], torch.Tensor],
    top_syn_indices: torch.Tensor | None = None,
    ridge: float = 1e-3,
    n_random_nulls: int = 5,
    seed: int = 42,
) -> dict[str, float]:
    """Causal validation of epistatic hub subspace via norm-preserving `oblique_jspace_patch`.

    Clamps the hub subspace coordinates of `(h_0, h_A, h_B, h_AB)` toward baseline `c_0 = V^+ h_0`
    while strictly preserving `||h||_2` (`preserve_norm=True`), measuring selective reduction of
    non-additive synergy vs preservation of single-ligand responses against norm-matched random clamps.
    """
    with torch.no_grad():
        s0 = readout_fn(h_base).float()
        sa = readout_fn(h_a).float()
        sb = readout_fn(h_b).float()
        sab = readout_fn(h_ab).float()

        syn_orig = sab - sa - sb + s0
        da_orig = sa - s0
        db_orig = sb - s0

        if top_syn_indices is None:
            k_s = min(20, int(syn_orig.numel()))
            top_syn_indices = torch.topk(syn_orig.abs(), k=k_s).indices
        syn_norm_orig = float(torch.linalg.norm(syn_orig[top_syn_indices]).item())
        da_norm_orig = float(torch.linalg.norm(da_orig).item())
        db_norm_orig = float(torch.linalg.norm(db_orig).item())

        def _eval_subspace(v_mat: torch.Tensor) -> tuple[float, float, float]:
            v_unit = F.normalize(v_mat.float(), p=2, dim=0)
            linalg_dev = resolve_linalg_device("auto" if v_unit.device.type == "cuda" else v_unit.device)
            v64 = v_unit.to(device=linalg_dev, dtype=torch.float64)
            gram = v64.T @ v64 + float(ridge) * torch.eye(v64.shape[1], device=linalg_dev, dtype=torch.float64)
            v_pinv = torch.linalg.solve(gram, v64.T).to(device=h_base.device, dtype=torch.float32)  # [K, d]
            c0 = (h_base.float() @ v_pinv.T)

            h0_c = oblique_jspace_patch(h_base, v_unit, c0, alpha=1.0, ridge=ridge, preserve_norm=True)
            ha_c = oblique_jspace_patch(h_a, v_unit, c0, alpha=1.0, ridge=ridge, preserve_norm=True)
            hb_c = oblique_jspace_patch(h_b, v_unit, c0, alpha=1.0, ridge=ridge, preserve_norm=True)
            hab_c = oblique_jspace_patch(h_ab, v_unit, c0, alpha=1.0, ridge=ridge, preserve_norm=True)

            s0_c = readout_fn(h0_c).float()
            sa_c = readout_fn(ha_c).float()
            sb_c = readout_fn(hb_c).float()
            sab_c = readout_fn(hab_c).float()

            syn_c = sab_c - sa_c - sb_c + s0_c
            da_c = sa_c - s0_c
            db_c = sb_c - s0_c

            syn_norm_c = float(torch.linalg.norm(syn_c[top_syn_indices]).item())
            syn_red = 1.0 - (syn_norm_c / max(syn_norm_orig, 1e-8))

            cos_a = float(F.cosine_similarity(da_orig.view(1, -1), da_c.view(1, -1)).item()) if da_norm_orig > 1e-8 else 1.0
            cos_b = float(F.cosine_similarity(db_orig.view(1, -1), db_c.view(1, -1)).item()) if db_norm_orig > 1e-8 else 1.0
            n_ret_a = min(1.0, float(torch.linalg.norm(da_c).item()) / max(da_norm_orig, 1e-8))
            n_ret_b = min(1.0, float(torch.linalg.norm(db_c).item()) / max(db_norm_orig, 1e-8))
            single_pres = 0.5 * (max(0.0, cos_a) * n_ret_a + max(0.0, cos_b) * n_ret_b)
            sep = syn_red - (1.0 - single_pres)
            return syn_red, single_pres, sep

        hub_red, hub_pres, hub_sep = _eval_subspace(v_hubs)

        d_dim, k_dim = v_hubs.shape
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        rand_reds, rand_press, rand_seps = [], [], []
        for _ in range(int(n_random_nulls)):
            v_rand = torch.randn((d_dim, k_dim), generator=gen, dtype=torch.float32).to(device=v_hubs.device)
            rr, rp, rs = _eval_subspace(v_rand)
            rand_reds.append(rr)
            rand_press.append(rp)
            rand_seps.append(rs)

    return {
        "orig_synergy_norm": syn_norm_orig,
        "hub_synergy_reduction": float(hub_red),
        "hub_single_preservation": float(hub_pres),
        "hub_selective_separation": float(hub_sep),
        "random_null_synergy_reduction": float(np.mean(rand_reds)),
        "random_null_single_preservation": float(np.mean(rand_press)),
        "random_null_selective_separation": float(np.mean(rand_seps)),
        "selective_gain_over_random": float(hub_sep - float(np.mean(rand_seps))),
    }


def _run_model_epistasis_and_clamp_for_pair(
    model: nn.Module,
    ids_0: torch.Tensor,
    ids_a: torch.Tensor,
    ids_b: torch.Tensor,
    ids_ab: torch.Tensor,
    *,
    plus_id: int,
    minus_id: int,
    gene_ids: torch.Tensor,
    target_layer_idx: int,
    k_hubs: int = 12,
    seed: int = 42,
) -> dict[str, Any]:
    """Run exact 4-prompt counterfactual `E_cross + E_gate` epistasis + live norm-preserving oblique clamping at `L17/L23`."""
    backbone = _get_text_backbone(model)
    device = ids_0.device
    plus_t = torch.tensor([[int(plus_id)]], device=device, dtype=torch.long)
    minus_t = torch.tensor([[int(minus_id)]], device=device, dtype=torch.long)
    layer = backbone.layers[int(target_layer_idx)]

    def _capture_mlp_and_scores(ids_base: torch.Tensor) -> dict[str, torch.Tensor]:
        ids_p = torch.cat([ids_base, plus_t], dim=1)
        ids_m = torch.cat([ids_base, minus_t], dim=1)
        caps: dict[str, torch.Tensor] = {}
        handles: list[Any] = []

        def _g_hook(_m: nn.Module, _i: tuple[Any, ...], o: torch.Tensor) -> None:
            caps["g"] = o[0, -1].detach().float().cpu()

        def _u_hook(_m: nn.Module, _i: tuple[Any, ...], o: torch.Tensor) -> None:
            caps["u"] = o[0, -1].detach().float().cpu()

        def _l_hook(_m: nn.Module, _i: tuple[Any, ...], o: Any) -> None:
            hs = o[0] if isinstance(o, tuple) else o
            caps["h_layer"] = hs[0, -1].detach().float().cpu()

        try:
            handles.append(layer.mlp.gate_proj.register_forward_hook(_g_hook))
            handles.append(layer.mlp.up_proj.register_forward_hook(_u_hook))
            handles.append(layer.register_forward_hook(_l_hook))
            with torch.no_grad():
                up_l = model(input_ids=ids_p, logits_to_keep=1, use_cache=False).logits[0, -1, gene_ids].float()
                g_up, u_up, h_up = caps["g"].clone(), caps["u"].clone(), caps["h_layer"].clone()
                dn_l = model(input_ids=ids_m, logits_to_keep=1, use_cache=False).logits[0, -1, gene_ids].float()
                signed = compute_centered_signed_gene_scores(up_l, dn_l)
        finally:
            for h in reversed(handles):
                h.remove()
        return {"g": g_up, "u": u_up, "h_layer": h_up, "signed": signed.cpu()}

    r0 = _capture_mlp_and_scores(ids_0)
    ra = _capture_mlp_and_scores(ids_a)
    rb = _capture_mlp_and_scores(ids_b)
    rab = _capture_mlp_and_scores(ids_ab)

    syn_vec = rab["signed"] - ra["signed"] - rb["signed"] + r0["signed"]
    k_syn = min(20, int(syn_vec.numel()))
    top_syn_idx = torch.topk(syn_vec.abs(), k=k_syn).indices
    top_syn_tids = gene_ids[top_syn_idx.to(device=gene_ids.device)]
    syn_contrast_w = F.normalize(syn_vec[top_syn_idx].float(), p=2, dim=0).to(device=device)

    # Exact unscaled PLE-RelP downstream sensitivity d^{PLE-RelP} z_synergy^+ / d m_n at P_AB
    ids_ab_p = torch.cat([ids_ab, plus_t], dim=1)
    m_node_box: list[torch.Tensor | None] = [None]

    def _m_pre_hook(_m: nn.Module, args: tuple[Any, ...]) -> tuple[Any, ...] | None:
        if not args or not isinstance(args[0], torch.Tensor):
            return None
        node = args[0] + 0.0
        m_node_box[0] = node
        return (node, *args[1:])

    h_pre = layer.mlp.down_proj.register_forward_pre_hook(_m_pre_hook)
    try:
        h0_l, p_l = prepare_gemma4_ple_leaves(model, ids_ab_p)
        with ple_relp_context(model, attn_mode="freeze_qk", ple_mode="half_rule"):
            with torch.enable_grad():
                out_ab = model(inputs_embeds=h0_l, per_layer_inputs=p_l, logits_to_keep=1, use_cache=False)
                y_syn = (out_ab.logits[0, -1, top_syn_tids].float() * syn_contrast_w).sum()
                assert m_node_box[0] is not None
                sens_full = torch.autograd.grad(y_syn, m_node_box[0], allow_unused=True)[0]
        sens_vec = (
            sens_full[0, -1].detach().float().cpu()
            if sens_full is not None
            else torch.ones_like(rab["g"])
        )
    finally:
        h_pre.remove()

    epi = compute_counterfactual_epistasis(
        r0["g"], ra["g"], rb["g"], rab["g"],
        r0["u"], ra["u"], rb["u"], rab["u"],
        downstream_sens=sens_vec,
    )
    synergy_attrib = epi["synergy_attrib"]
    k_eff = min(int(k_hubs), int(synergy_attrib.numel()))
    top_hub_neurons = torch.topk(synergy_attrib.abs(), k=k_eff).indices

    # Extract residual write directions W_down[:, top_hub_neurons] (`[d, K]`)
    w_down = layer.mlp.down_proj.weight.detach().float().cpu()  # [d_model, d_interm]
    v_hubs = w_down[:, top_hub_neurons]  # [d_model, K]

    # Live model causal validation: patch residual output at `target_layer_idx` readout slot using `oblique_jspace_patch`
    def _live_clamped_signed_scores(ids_base: torch.Tensor, v_sub: torch.Tensor, c_target: torch.Tensor) -> torch.Tensor:
        ids_p = torch.cat([ids_base, plus_t], dim=1)
        ids_m = torch.cat([ids_base, minus_t], dim=1)
        v_unit = F.normalize(v_sub.float(), p=2, dim=0)

        def _patch_hook(_mod: nn.Module, _inp: tuple[Any, ...], out: Any) -> Any:
            is_tup = isinstance(out, tuple)
            hs = out[0] if is_tup else out
            h_mod = hs.clone()
            h_last = h_mod[:, -1, :].float()
            h_patched = oblique_jspace_patch(
                h_last, v_unit.to(device=h_last.device), c_target.to(device=h_last.device),
                alpha=1.0, ridge=1e-3, preserve_norm=True,
            )
            h_mod[:, -1, :] = h_patched.to(dtype=hs.dtype)
            return (h_mod, *out[1:]) if is_tup else h_mod

        hk = layer.register_forward_hook(_patch_hook)
        try:
            with torch.no_grad():
                up_l = model(input_ids=ids_p, logits_to_keep=1, use_cache=False).logits[0, -1, gene_ids].float()
                dn_l = model(input_ids=ids_m, logits_to_keep=1, use_cache=False).logits[0, -1, gene_ids].float()
                signed = compute_centered_signed_gene_scores(up_l, dn_l)
            return signed.cpu()
        finally:
            hk.remove()

    def _eval_live_subspace(v_mat: torch.Tensor) -> tuple[float, float, float]:
        v_unit = F.normalize(v_mat.float(), p=2, dim=0)
        v64 = v_unit.double()
        gram = v64.T @ v64 + 1e-3 * torch.eye(v64.shape[1], dtype=torch.float64)
        v_pinv = torch.linalg.solve(gram, v64.T).float()
        c0 = (r0["h_layer"].unsqueeze(0) @ v_pinv.T)  # [1, K]

        s0_c = _live_clamped_signed_scores(ids_0, v_unit, c0)
        sa_c = _live_clamped_signed_scores(ids_a, v_unit, c0)
        sb_c = _live_clamped_signed_scores(ids_b, v_unit, c0)
        sab_c = _live_clamped_signed_scores(ids_ab, v_unit, c0)

        syn_orig_n = float(torch.linalg.norm(syn_vec[top_syn_idx]).item())
        syn_c_n = float(torch.linalg.norm((sab_c - sa_c - sb_c + s0_c)[top_syn_idx]).item())
        syn_red = 1.0 - (syn_c_n / max(syn_orig_n, 1e-8))

        da_o, db_o = ra["signed"] - r0["signed"], rb["signed"] - r0["signed"]
        da_c, db_c = sa_c - s0_c, sb_c - s0_c
        cos_a = float(F.cosine_similarity(da_o.view(1, -1), da_c.view(1, -1)).item()) if float(da_o.norm()) > 1e-8 else 1.0
        cos_b = float(F.cosine_similarity(db_o.view(1, -1), db_c.view(1, -1)).item()) if float(db_o.norm()) > 1e-8 else 1.0
        ret_a = min(1.0, float(da_c.norm().item()) / max(float(da_o.norm().item()), 1e-8))
        ret_b = min(1.0, float(db_c.norm().item()) / max(float(db_o.norm().item()), 1e-8))
        pres = 0.5 * (max(0.0, cos_a) * ret_a + max(0.0, cos_b) * ret_b)
        return syn_red, pres, syn_red - (1.0 - pres)

    hub_red, hub_pres, hub_sep = _eval_live_subspace(v_hubs)
    gen = torch.Generator(device="cpu").manual_seed(int(seed) + target_layer_idx * 13)
    rand_reds, rand_press, rand_seps = [], [], []
    for _ in range(3):
        v_rand = torch.randn(v_hubs.shape, generator=gen, dtype=torch.float32)
        rr, rp, rs = _eval_live_subspace(v_rand)
        rand_reds.append(rr)
        rand_press.append(rp)
        rand_seps.append(rs)

    delta_int_norm = float(torch.linalg.norm(epi["delta_int"]).item())
    ecross_norm = float(torch.linalg.norm(epi["e_cross"]).item())
    egate_norm = float(torch.linalg.norm(epi["e_gate"]).item())
    return {
        "layer": f"L{target_layer_idx:02d}",
        "orig_synergy_norm": float(torch.linalg.norm(syn_vec[top_syn_idx]).item()),
        "delta_int_norm": delta_int_norm,
        "e_cross_norm": ecross_norm,
        "e_gate_norm": egate_norm,
        "e_cross_share": ecross_norm / max(ecross_norm + egate_norm, 1e-8),
        "top_hub_neurons": top_hub_neurons[:8].tolist(),
        "hub_synergy_reduction": float(hub_red),
        "hub_single_preservation": float(hub_pres),
        "hub_selective_separation": float(hub_sep),
        "random_null_synergy_reduction": float(np.mean(rand_reds)),
        "random_null_single_preservation": float(np.mean(rand_press)),
        "random_null_selective_separation": float(np.mean(rand_seps)),
        "selective_gain_over_random": float(hub_sep - float(np.mean(rand_seps))),
    }


def optimize_sparse_inverse_stress_reversal(
    *,
    ligand_names: Sequence[str],
    ligand_atoms_l23: torch.Tensor,
    signed_linear_map_l23: torch.Tensor,
    target_reversal_vec: torch.Tensor,
    active_gene_mask: torch.Tensor,
    l1_lambda: float = 0.05,
    steps: int = 160,
    lr: float = 0.05,
    seed: int = 42,
) -> dict[str, Any]:
    """Differentiable sparse J-space inverse steering against a published PBMC stress signature vs random null.

    Args:
        ligand_atoms_l23: `[d, K]` unit-normalized Layer-23 ligand displacement atoms.
        signed_linear_map_l23: `[G, d]` linear J-space map from Layer-23 residual shifts to signed gene scores.
        target_reversal_vec: `[G]` target reversal vector (`-1` on stress-UP, `+1` on stress-DOWN, `0` elsewhere).
        active_gene_mask: `[G]` boolean mask of signature genes.
    """
    v_atoms = F.normalize(ligand_atoms_l23.detach().float(), p=2, dim=0)  # [d, K]
    j_map = signed_linear_map_l23.detach().float()  # [G, d]
    y_rev = target_reversal_vec.detach().float()  # [G]
    sig_mask = active_gene_mask.bool()
    n_sig = int(sig_mask.sum().item())
    if n_sig < 2:
        raise ValueError(f"Need >= 2 signature genes matched in gene vocabulary, got {n_sig}")

    y_sig = F.normalize(y_rev[sig_mask], p=2, dim=0)
    off_mask = ~sig_mask

    def _solve(atoms_mat: torch.Tensor) -> tuple[torch.Tensor, float, float]:
        # Scale-normalized convex FISTA proximal Lasso in J-space:
        #   min_alpha 0.5 ||A_sig alpha - y_sig||_2^2 + l1_lambda ||alpha||_1
        #             + 0.01 ||alpha||_2^2 + 0.05 mean((A_off alpha)^2)
        # Scale normalization prevents scale degeneracy against cosine alignment across d=64 and d=2560.
        dict_g = j_map @ atoms_mat  # [G, K]
        dict_sig = dict_g[sig_mask]
        dict_off = dict_g[off_mask] if bool(off_mask.any()) else None
        k_dim = int(atoms_mat.shape[1])

        col_scale = torch.linalg.norm(dict_sig, dim=0).mean().clamp_min(1e-6)
        a_sig = dict_sig / col_scale
        a_off = (dict_off / col_scale) if (dict_off is not None and dict_off.shape[0] > 0) else None

        with torch.no_grad():
            h_mat = a_sig.T @ a_sig + 0.02 * torch.eye(k_dim, dtype=torch.float32)
            if a_off is not None:
                h_mat = h_mat + (0.10 / float(a_off.shape[0])) * (a_off.T @ a_off)
            b_vec = a_sig.T @ y_sig
            eigvals = torch.linalg.eigvalsh(h_mat.double())
            lip = max(float(eigvals[-1].item()), 1e-4)
            step_sz = 1.0 / lip
            thresh = float(l1_lambda) * step_sz

            alpha = torch.zeros(k_dim, dtype=torch.float32)
            z_cur = alpha.clone()
            t_cur = 1.0
            for _ in range(max(int(steps), 40)):
                grad = h_mat @ z_cur - b_vec
                cand = z_cur - step_sz * grad
                alpha_next = torch.sign(cand) * (cand.abs() - thresh).clamp_min(0.0)
                t_next = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t_cur * t_cur))
                z_cur = alpha_next + ((t_cur - 1.0) / t_next) * (alpha_next - alpha)
                alpha = alpha_next
                t_cur = t_next

            # If L1 threshold zeroed every atom on a weak signal, fall back to ridge projection of top atom
            if float(alpha.abs().sum().item()) <= 1e-8 and float(b_vec.abs().max().item()) > 1e-8:
                best_k = int(b_vec.abs().argmax().item())
                alpha[best_k] = b_vec[best_k] / h_mat[best_k, best_k].clamp_min(1e-6)

            pred_sig = a_sig @ alpha
            cos_fin = (
                float(F.cosine_similarity(pred_sig.view(1, -1), y_sig.view(1, -1)).item())
                if float(pred_sig.norm().item()) > 1e-8
                else 0.0
            )
            off_drift = (
                float((a_off @ alpha).pow(2).mean().sqrt().item())
                if a_off is not None
                else 0.0
            )
        return alpha, cos_fin, off_drift

    alpha_opt, cos_opt, off_opt = _solve(v_atoms)
    max_abs = max(float(alpha_opt.abs().max().item()), 1e-8)
    ranked_idx = torch.argsort(alpha_opt.abs(), descending=True).tolist()
    top_ligands = [
        {"ligand": str(ligand_names[i]), "weight": float(alpha_opt[i].item())}
        for i in ranked_idx[:6]
        if abs(float(alpha_opt[i].item())) >= 0.05 * max_abs
    ]
    l0_active = int((alpha_opt.abs() >= 0.10 * max_abs).sum().item())

    # Random-direction null matched in atom count `K`
    gen = torch.Generator(device="cpu").manual_seed(int(seed) + 919)
    null_cos_list: list[float] = []
    for _ in range(5):
        v_rand = F.normalize(torch.randn(v_atoms.shape, generator=gen, dtype=torch.float32), p=2, dim=0)
        _, c_null, _ = _solve(v_rand)
        null_cos_list.append(c_null)

    return {
        "n_matched_signature_genes": n_sig,
        "jspace_reversal_cosine": float(cos_opt),
        "random_direction_null_cosine": float(np.mean(null_cos_list)),
        "reversal_gain_over_null": float(cos_opt - float(np.mean(null_cos_list))),
        "off_target_rms_drift": float(off_opt),
        "l0_active_ligands": l0_active,
        "l1_norm": float(alpha_opt.abs().sum().item()),
        "top_sparse_ligands": top_ligands,
    }


def probe_dong_2023_availability(cache_dir: pathlib.Path, *, timeout_sec: float = 30.0) -> dict[str, Any]:
    """Explicitly check/download `dong_2023.h5ad` on the VM; logs exact status without fabricating fake data."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    local_path = cache_dir / "dong_2023.h5ad"
    if not local_path.exists():
        try:
            req = urllib.request.Request(DONG_2023_URL, headers={"User-Agent": "CW1-CellGemma/1.1"})
            with urllib.request.urlopen(req, timeout=float(timeout_sec)) as resp:
                data = resp.read()
            tmp = local_path.with_suffix(".tmp")
            tmp.write_bytes(data)
            tmp.replace(local_path)
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            msg = f"{type(exc).__name__}: {exc}"
            print(f"[CW1 Stage-2 Mode A] dong_2023.h5ad unavailable ({msg}); proceeding with real Parse_10K only.")
            return {
                "url": DONG_2023_URL,
                "available": False,
                "status": "unavailable",
                "error": msg,
                "local_path": None,
                "n_cells": 0,
            }

    import anndata as ad

    adata = ad.read_h5ad(local_path)
    return {
        "url": DONG_2023_URL,
        "available": True,
        "status": "loaded",
        "error": None,
        "local_path": str(local_path),
        "n_cells": int(adata.n_obs),
        "n_genes": int(adata.n_vars),
        "obs_columns": list(adata.obs.columns),
    }


# ---------------------------------------------------------------------------
# Part 2C: Mode B — Calibrated Conformal OOD Abstention & 4-Metric Auditor
# ---------------------------------------------------------------------------


class ConformalOODCalibrator:
    """Split-conformal 95% OOD abstention calibrator combining 4 mechanistic features:
      1. Layer-23 `[U_core, U_resid]` dual-subspace Mahalanobis distance,
      2. `Pert -> Target` J-norm deviation,
      3. PLE L1 relevance share deviation,
      4. Sign + Gene entropy elevation.
    """

    def __init__(
        self,
        *,
        alpha: float = 0.05,
        core_rank: int = 16,
        ridge: float = 1e-3,
        weights: tuple[float, float, float, float] = (0.45, 0.20, 0.20, 0.15),
    ) -> None:
        self.alpha = float(alpha)
        self.core_rank = int(core_rank)
        self.ridge = float(ridge)
        self.weights = tuple(float(w) for w in weights)

        self.mu_l23: torch.Tensor | None = None
        self.u_core: torch.Tensor | None = None  # [d, r_c]
        self.eig_core: torch.Tensor | None = None  # [r_c]
        self.resid_var: float = 1.0
        self.comp_means: np.ndarray | None = None
        self.comp_stds: np.ndarray | None = None
        self.cal_scores: np.ndarray | None = None
        self.quantile_threshold: float = 0.0

    def _mahalanobis_l23(self, h_l23: torch.Tensor) -> torch.Tensor:
        assert self.mu_l23 is not None and self.u_core is not None and self.eig_core is not None
        hf = h_l23.detach().float().cpu()
        if hf.ndim == 1:
            hf = hf.unsqueeze(0)
        diff = hf - self.mu_l23.unsqueeze(0)  # [N, d]
        z_core = diff @ self.u_core  # [N, r_c]
        core_d2 = (z_core.pow(2) / (self.eig_core.unsqueeze(0) + self.ridge)).sum(dim=-1)
        recon = z_core @ self.u_core.T
        resid_vec = diff - recon
        resid_d2 = resid_vec.pow(2).sum(dim=-1) / (self.resid_var + self.ridge)
        return torch.sqrt((core_d2 + resid_d2).clamp_min(0.0))

    def _raw_components(
        self,
        h_l23: torch.Tensor,
        pert_jnorm: Sequence[float] | np.ndarray,
        ple_share_l1: Sequence[float] | np.ndarray,
        sign_gene_entropy: Sequence[float] | np.ndarray,
    ) -> np.ndarray:
        mahal = self._mahalanobis_l23(h_l23).numpy()
        return np.stack(
            [
                mahal.astype(np.float64),
                np.asarray(pert_jnorm, dtype=np.float64),
                np.asarray(ple_share_l1, dtype=np.float64),
                np.asarray(sign_gene_entropy, dtype=np.float64),
            ],
            axis=1,
        )

    def _composite_score(self, raw_comp: np.ndarray) -> np.ndarray:
        assert self.comp_means is not None and self.comp_stds is not None
        z = (raw_comp - self.comp_means[None, :]) / self.comp_stds[None, :]
        w0, w1, w2, w3 = self.weights
        return (
            w0 * np.maximum(0.0, z[:, 0])
            + w1 * np.abs(z[:, 1])
            + w2 * np.abs(z[:, 2])
            + w3 * np.maximum(0.0, z[:, 3])
        )

    def fit(
        self,
        train_h_l23: torch.Tensor,
        train_pert_jnorm: Sequence[float] | np.ndarray,
        train_ple_share: Sequence[float] | np.ndarray,
        train_entropy: Sequence[float] | np.ndarray,
        cal_h_l23: torch.Tensor,
        cal_pert_jnorm: Sequence[float] | np.ndarray,
        cal_ple_share: Sequence[float] | np.ndarray,
        cal_entropy: Sequence[float] | np.ndarray,
    ) -> dict[str, Any]:
        """Fit dual-subspace `[U_core, U_resid]` statistics on `train` and conformal quantile on held-out `cal`."""
        n_tr, d = train_h_l23.shape
        if n_tr < 3 or cal_h_l23.shape[0] < 2:
            raise ValueError(f"Need n_train >= 3 and n_cal >= 2, got n_train={n_tr}, n_cal={cal_h_l23.shape[0]}")

        r_c = min(self.core_rank, max(1, n_tr - 2), d)
        mu, comps, svals = fit_pca_basis_fp64(train_h_l23, r_c, center=True)
        self.mu_l23 = mu
        self.u_core = comps.T.contiguous()  # [d, r_c]
        self.eig_core = (svals.pow(2) / float(max(n_tr - 1, 1))).clamp_min(1e-6)

        diff_tr = train_h_l23.detach().float().cpu() - mu.unsqueeze(0)
        resid_tr = diff_tr - (diff_tr @ self.u_core) @ self.u_core.T
        resid_norm_sq = resid_tr.pow(2).sum(dim=-1)
        self.resid_var = max(float(resid_norm_sq.mean().item()), 1e-4)

        tr_comp = self._raw_components(train_h_l23, train_pert_jnorm, train_ple_share, train_entropy)
        self.comp_means = tr_comp.mean(axis=0)
        self.comp_stds = np.maximum(tr_comp.std(axis=0, ddof=0), 1e-3)

        cal_comp = self._raw_components(cal_h_l23, cal_pert_jnorm, cal_ple_share, cal_entropy)
        cal_scores = self._composite_score(cal_comp)
        self.cal_scores = np.sort(cal_scores)
        n_cal = int(self.cal_scores.size)
        # Exact finite-sample split-conformal quantile: ceil((n_cal + 1) * (1 - alpha)) / n_cal
        k_idx = min(n_cal, max(1, int(math.ceil((n_cal + 1) * (1.0 - self.alpha))))) - 1
        self.quantile_threshold = float(self.cal_scores[k_idx])

        return {
            "alpha": self.alpha,
            "core_rank": r_c,
            "n_train_fit": int(n_tr),
            "n_cal_heldout": n_cal,
            "quantile_95": self.quantile_threshold,
            "cal_score_median": float(np.median(self.cal_scores)),
            "cal_score_max": float(self.cal_scores[-1]),
            "resid_var": self.resid_var,
        }

    def score_one(
        self,
        h_l23: torch.Tensor,
        pert_jnorm: float,
        ple_share_l1: float,
        sign_gene_entropy: float,
    ) -> dict[str, Any]:
        assert self.cal_scores is not None
        raw = self._raw_components(
            h_l23.view(1, -1), [pert_jnorm], [ple_share_l1], [sign_gene_entropy]
        )
        score = float(self._composite_score(raw)[0])
        n_cal = int(self.cal_scores.size)
        n_ge = int(np.sum(self.cal_scores >= score))
        conformal_p = float((1 + n_ge) / float(n_cal + 1))
        abstain = bool(score > self.quantile_threshold)
        return {
            "ood_score": score,
            "ood_quantile_95": float(self.quantile_threshold),
            "ood_conformal_p": conformal_p,
            "ood_abstain": abstain,
            "ood_components": {
                "mahalanobis_l23": float(raw[0, 0]),
                "pert_jnorm": float(raw[0, 1]),
                "ple_share_l1": float(raw[0, 2]),
                "sign_gene_entropy": float(raw[0, 3]),
            },
        }


def compute_auroc(pos_scores: Sequence[float], neg_scores: Sequence[float]) -> float:
    """Exact rank-based AUROC without `sklearn` (`pos` = OOD peptides, `neg` = in-domain small molecules)."""
    pos = [float(x) for x in pos_scores]
    neg = [float(x) for x in neg_scores]
    if not pos or not neg:
        return 0.5
    wins = 0.0
    for p in pos:
        for n in neg:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return float(wins / float(len(pos) * len(neg)))


def build_mode_b_compound_panel() -> list[dict[str, Any]]:
    """Construct Abay's complete Mode B compound panel from `personal_profile.py`."""
    tahoe_by_name = {d["canonical"]: d for d in TAHOE_VERIFIED_DRUGS}
    in_dom_by_name = {v["canonical"]: v for v in IN_DOMAIN_SMALL_MOLECULES.values()}
    zs_by_name = {v["canonical"]: v for v in ZEROSHOT_SMILES_CANDIDATES.values()}
    ood_known = {canon for canon, _ in OOD_PEPTIDE_ALIASES}

    panel: list[dict[str, Any]] = []
    for name in MODE_B_IN_DOMAIN_NAMES:
        if name in in_dom_by_name:
            info = in_dom_by_name[name]
            panel.append(
                {
                    "name": name,
                    "group": "in_domain_small_molecule",
                    "datasets": list(info["datasets"]),
                    "smiles": info["smiles"],
                    "rationale": info["rationale"],
                }
            )
        elif name in tahoe_by_name:
            info = tahoe_by_name[name]
            panel.append(
                {
                    "name": name,
                    "group": "in_domain_small_molecule",
                    "datasets": [info["dataset"]],
                    "smiles": info["smiles"],
                    "rationale": "mTORC1 longevity analog verified in Tahoe-100M",
                }
            )
        else:
            raise KeyError(f"Mode B in-domain compound {name!r} not found in personal_profile.py")

    for name in MODE_B_ZEROSHOT_NAMES:
        info = zs_by_name[name]
        panel.append(
            {
                "name": name,
                "group": "zeroshot_smiles_candidate",
                "datasets": [],
                "smiles": info["smiles"],
                "rationale": info["rationale"],
            }
        )

    for name in MODE_B_OOD_PEPTIDE_NAMES:
        # Match canonical peptide label cleanly
        matched = name if name in ood_known else (
            "Ipamorelin / CJC-1295" if name == "Ipamorelin" else ("NA-Semax" if name == "Semax" else name)
        )
        panel.append(
            {
                "name": name,
                "canonical_alias": matched,
                "group": "ood_peptide_negative_control",
                "datasets": [],
                "smiles": None,
                "rationale": "Short peptide / bioregulator / incretin outside Tahoe, SciPlex, and L1000 domains",
            }
        )
    return panel


def _score_pathway_vs_cancer_cycle(
    signed_scores: torch.Tensor,
    gene_to_idx: dict[str, int],
    *,
    is_synthetic: bool,
) -> dict[str, Any]:
    """Metric 2: Conserved longevity/metabolic/immune pathway activity vs cancer cell-cycle score."""
    sf = signed_scores.detach().float().cpu()
    g_tot = int(sf.numel())
    bg_rms = max(float(sf.pow(2).mean().sqrt().item()), 1e-6)

    if is_synthetic:
        # Deterministic disjoint synthetic gene slices so Gate-2 exercises exact pathway math
        cycle_idx = list(range(0, min(20, g_tot)))
        conserved_maps = {
            "mtor_translation": list(range(20, min(36, g_tot))),
            "ampk_metabolic": list(range(36, min(52, g_tot))),
            "nrf2_antioxidant": list(range(52, min(68, g_tot))),
            "nfkb_inflammation": list(range(68, min(84, g_tot))),
            "autophagy_mitophagy": list(range(84, min(100, g_tot))),
            "senmayo_sasp": list(range(100, g_tot)),
        }
    else:
        cycle_idx = [gene_to_idx[g] for g in HALLMARK_CANCER_CYCLE_GENES if g in gene_to_idx]
        conserved_maps = {
            pname: [gene_to_idx[g] for g in glist if g in gene_to_idx]
            for pname, glist in CONSERVED_PATHWAY_GENE_SETS.items()
        }

    cancer_score = float(sf[cycle_idx].abs().mean().item() / bg_rms) if cycle_idx else 0.0
    pathway_breakdown: dict[str, float] = {}
    for pname, idxs in conserved_maps.items():
        pathway_breakdown[pname] = float(sf[idxs].abs().mean().item() / bg_rms) if idxs else 0.0
    conserved_mean = float(np.mean(list(pathway_breakdown.values()))) if pathway_breakdown else 0.0
    conserved_max = float(max(pathway_breakdown.values())) if pathway_breakdown else 0.0
    return {
        "cancer_cycle_score": cancer_score,
        "conserved_pathway_mean_score": conserved_mean,
        "conserved_pathway_max_score": conserved_max,
        "conserved_to_cancer_cycle_ratio": float(conserved_max / max(cancer_score, 1e-6)),
        "pathway_breakdown": pathway_breakdown,
    }


def _compute_direct_readouts_without_stage1(
    model: nn.Module,
    items: Sequence[Any],
    *,
    plus_id: int,
    minus_id: int,
    gene_ids: torch.Tensor,
    global_layers: Sequence[int],
    kv_shared_start: int,
    device: str,
    max_source_tokens: int = 96,
) -> dict[str, Any]:
    """Compute global-layer two-branch readouts & Layer-23 states directly when `--stage1-dir` is omitted."""
    backbone = _get_text_backbone(model)
    wu_genes = model.lm_head.weight[gene_ids].detach().float()
    softcap = float(getattr(model.config, "final_logit_softcapping", 30.0) or 0.0)
    plus_t = torch.tensor([[int(plus_id)]], device=device, dtype=torch.long)
    minus_t = torch.tensor([[int(minus_id)]], device=device, dtype=torch.long)
    pre_kv = [l_idx for l_idx in global_layers if l_idx < int(kv_shared_start)]
    l23_idx = pre_kv[-1] if pre_kv else int(global_layers[-1])
    g_count = int(gene_ids.numel())

    spectral_list: list[torch.Tensor] = []
    src_list: list[torch.Tensor] = []
    tgt_l23_list: list[torch.Tensor] = []
    up_logits_list: list[torch.Tensor] = []
    dn_logits_list: list[torch.Tensor] = []
    signed_list: list[torch.Tensor] = []
    x_base_list: list[torch.Tensor] = []
    meta_list: list[dict[str, Any]] = []

    for idx, it in enumerate(items):
        ids = it.input_ids.to(device)
        s_s, s_e = it.source_span
        p_s, p_e = it.pert_span
        with torch.no_grad():
            bare_l = model(input_ids=ids, logits_to_keep=1, use_cache=False).logits[0, -1].float()
            lp_s = torch.log_softmax(bare_l, dim=-1)
            lp_p = float(lp_s[int(plus_id)].item())
            lp_m = float(lp_s[int(minus_id)].item())

            out_p = backbone(input_ids=torch.cat([ids, plus_t], dim=1), output_hidden_states=True, use_cache=False)
            out_m = backbone(input_ids=torch.cat([ids, minus_t], dim=1), output_hidden_states=True, use_cache=False)
            spec = torch.zeros((g_count, len(global_layers), 2), dtype=torch.float32)
            for l_pos, l_idx in enumerate(global_layers):
                hp = backbone.norm(out_p.hidden_states[l_idx + 1][0, -1]).float()
                hm = backbone.norm(out_m.hidden_states[l_idx + 1][0, -1]).float()
                spec[:, l_pos, 0] = (wu_genes @ hp).cpu()
                spec[:, l_pos, 1] = (wu_genes @ hm).cpu()

            up_l = _apply_logit_softcap(wu_genes @ out_p.last_hidden_state[0, -1].float(), softcap).cpu()
            dn_l = _apply_logit_softcap(wu_genes @ out_m.last_hidden_state[0, -1].float(), softcap).cpu()
            signed = compute_centered_signed_gene_scores(up_l, dn_l)

            src_full = out_p.hidden_states[l23_idx + 1][0, s_s:s_e].detach().float().cpu()
            if src_full.shape[0] > max_source_tokens:
                src_full = src_full[torch.linspace(0, src_full.shape[0] - 1, max_source_tokens).long()]
            tgt_l23 = out_p.hidden_states[l23_idx + 1][0, -1].detach().float().cpu()

        # Lightweight single-probe PLE-RelP for pert_jnorm & ple_share_l1
        ids_p = torch.cat([ids, plus_t], dim=1)
        h0_l, p_l = prepare_gemma4_ple_leaves(model, ids_p)
        with ple_relp_context(model, attn_mode="freeze_qk", ple_mode="half_rule"):
            with torch.enable_grad():
                out_g = model(inputs_embeds=h0_l, per_layer_inputs=p_l, logits_to_keep=1, use_cache=False)
                top_g = int(gene_ids[int(up_l.argmax().item())].item())
                targs = [h0_l] + ([p_l] if p_l is not None else [])
                gs = torch.autograd.grad(out_g.logits[0, -1, top_g], targs, allow_unused=True)
        gh0 = gs[0]
        gp = gs[1] if p_l is not None else None
        pert_jnorm = float(gh0[0, p_s:p_e].detach().float().norm().item()) if gh0 is not None else 0.0
        ple_share = compute_uncancelled_ple_share(h0_l, gh0, p_l, gp)

        spectral_list.append(spec)
        src_list.append(src_full)
        tgt_l23_list.append(tgt_l23)
        up_logits_list.append(up_l)
        dn_logits_list.append(dn_l)
        signed_list.append(signed)
        if it.ctrl_expr is not None:
            if getattr(it, "mean_delta_vec", None) is not None and len(it.mean_delta_vec) == len(it.ctrl_expr):
                base_arr = np.maximum(0.0, it.ctrl_expr + it.mean_delta_vec)
            else:
                base_arr = np.maximum(0.0, it.ctrl_expr)
            x_base_list.append(torch.from_numpy(base_arr.astype(np.float32)))
        else:
            g_rng = torch.Generator(device="cpu").manual_seed(idx * 17 + 7)
            x_base_list.append(torch.rand(g_count, generator=g_rng, dtype=torch.float32) * 3.0)
        meta_list.append(
            {
                "prompt_id": it.prompt_id,
                "assay": it.assay,
                "pert_name": it.pert_name,
                "pert_group": it.pert_group,
                "concentration": it.concentration,
                "cell_label": it.cell_label,
                "pert_jnorm": pert_jnorm,
                "ple_share_l1": ple_share,
                "sign_entropy": _entropy_from_logits(torch.tensor([lp_p, lp_m]), normalize=True),
                "gene_entropy": 0.5 * (_entropy_from_logits(up_l) + _entropy_from_logits(dn_l)),
            }
        )

    src_pad, src_mask = _pack_source_l23_batch(src_list)
    return {
        "cached_spectral_readouts": torch.stack(spectral_list, dim=0),
        "cached_source_l23": src_pad,
        "cached_source_mask": src_mask,
        "cached_target_l23": torch.stack(tgt_l23_list, dim=0),
        "cached_x_base": torch.stack(x_base_list, dim=0),
        "cached_up_logits": torch.stack(up_logits_list, dim=0),
        "cached_dn_logits": torch.stack(dn_logits_list, dim=0),
        "cached_signed_scores": torch.stack(signed_list, dim=0),
        "cached_meta": meta_list,
    }


def _run_synthetic_stage2(
    *,
    device: str,
    dtype: torch.dtype,
    out_dir: pathlib.Path,
    stage1_dir: pathlib.Path | None,
    seed: int,
) -> dict[str, Any]:
    t_start = time.perf_counter()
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
    backbone = _get_text_backbone(model)
    layer_types = list(model.config.layer_types)
    global_layers = select_global_layer_indices(layer_types)
    kv_shared_start = len(layer_types) - int(model.config.num_kv_shared_layers)
    gene_ids = torch.arange(64, 192, device=device, dtype=torch.long)
    gene_names = [f"GENE_{i:03d}" for i in range(128)]
    gene_to_idx = {g: i for i, g in enumerate(gene_names)}
    plus_id, minus_id = 2, 3
    plus_t = torch.tensor([[plus_id]], device=device, dtype=torch.long)
    minus_t = torch.tensor([[minus_id]], device=device, dtype=torch.long)

    # Load cached Stage-1 lens/readouts if `--stage1-dir` provided, otherwise compute directly!
    stage1_loaded = False
    stage1_pt = (stage1_dir / "stage1_forced_jlens.pt") if stage1_dir is not None else None
    if stage1_pt is not None and stage1_pt.exists():
        s1 = torch.load(stage1_pt, map_location="cpu", weights_only=False)
        stage1_loaded = True
    else:
        items, _ = _build_synthetic_stratified_dataset(
            vocab_size=256, n_tahoe_drugs=6, n_parse_prompts=6, n_k562_prompts=6, seq_len=48, seed=seed
        )
        s1 = _compute_direct_readouts_without_stage1(
            model, items, plus_id=plus_id, minus_id=minus_id, gene_ids=gene_ids,
            global_layers=global_layers, kv_shared_start=kv_shared_start, device=device,
        )

    # Synthesize continuous expression targets with genuine Source:-covariance-modulated gain so 2A is non-trivial
    spectral = s1["cached_spectral_readouts"].float()
    src_l23 = s1["cached_source_l23"].float()
    src_mask = s1["cached_source_mask"].bool()
    tgt_l23 = s1["cached_target_l23"].float()
    x_base = s1["cached_x_base"].float()
    signed_scores = s1["cached_signed_scores"].float()
    meta = list(s1["cached_meta"])

    # Synthetic continuous delta = signed_scores scaled by Source: variance modulation through positivity bound
    src_std = src_l23.std(dim=1).mean(dim=-1, keepdim=True).clamp(0.2, 2.0)
    raw_delta_tgt = 0.25 * signed_scores * src_std
    target_deltas = cellgemma_positivity_bound(raw_delta_tgt, x_base, add_eps=True)

    # Measure synthetic 64-step AR latency for honest speedup calculation
    sample_ids = torch.randint(4, 250, (1, 48), generator=torch.Generator().manual_seed(seed)).to(device)
    t_ar0 = time.perf_counter()
    with torch.no_grad():
        _ = model.generate(input_ids=sample_ids, max_new_tokens=64, do_sample=False, pad_token_id=0)
    ar_ms = (time.perf_counter() - t_ar0) * 1000.0

    # --- Part 2A ---
    part_2a = run_part_2a_jdecode_benchmark(
        spectral_readouts=spectral,
        source_l23=src_l23,
        source_mask=src_mask,
        x_base=x_base,
        target_deltas=target_deltas,
        meta=meta,
        ar_latency_ms=ar_ms,
        official_stage12_preds_by_idx=None,
        official_decoder=None,
        device=device,
        cov_rank=8,
        hidden_dim=32,
        epochs=40,
        seed=seed,
    )

    # --- Part 2B (Mode A — Synthetic Mini-Gemma4 PBMC Simulator, Counterfactual Epistasis & Stress Reversal) ---
    gen = torch.Generator(device="cpu").manual_seed(seed + 404)
    subtype_base_ids: dict[str, torch.Tensor] = {}
    for sub in CANONICAL_PBMC_SUBTYPES:
        toks = torch.randint(64, 192, (48,), generator=gen)
        toks[0] = 5
        subtype_base_ids[sub] = toks.unsqueeze(0).to(device)

    ligand_code_map = {
        sym: torch.randint(20, 60, (4,), generator=gen) for sym in MODE_A_PARSE_LIGANDS.values()
    }

    def _make_synth_lig_ids(sub: str, syms: Sequence[str]) -> torch.Tensor:
        t = subtype_base_ids[sub].clone()
        t[0, 2:10] = 9  # PBS token
        if len(syms) >= 1:
            t[0, 2:6] = ligand_code_map[syms[0]].to(device)
        if len(syms) >= 2:
            t[0, 6:10] = ligand_code_map[syms[1]].to(device)
        return t

    pre_kv_global = [li for li in global_layers if li < kv_shared_start]
    l_epi = pre_kv_global[-1]  # L05 on 12-layer mini Gemma4

    # Single-ligand Mode A panel (all 18 ligands) on CD14_Mono
    wu_genes = model.lm_head.weight[gene_ids].detach().float().cpu()
    ligand_atoms: list[torch.Tensor] = []
    ligand_names_ordered = list(MODE_A_PARSE_LIGANDS.values())
    ligand_results: list[dict[str, Any]] = []

    def _eval_single_l23_and_signed(
        ids_in: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        l23_box: list[torch.Tensor | None] = [None]

        def _cap_l23(_m: nn.Module, _i: tuple[Any, ...], o: Any) -> None:
            hs = o[0] if isinstance(o, tuple) else o
            l23_box[0] = hs[0, -1].detach().float().cpu()

        hk = backbone.layers[l_epi].register_forward_hook(_cap_l23)
        try:
            with torch.no_grad():
                up_l = model(
                    input_ids=torch.cat([ids_in, plus_t], dim=1), logits_to_keep=1, use_cache=False
                ).logits[0, -1, gene_ids].float().cpu()
                h_l23 = l23_box[0]
                assert h_l23 is not None
                dn_l = model(
                    input_ids=torch.cat([ids_in, minus_t], dim=1), logits_to_keep=1, use_cache=False
                ).logits[0, -1, gene_ids].float().cpu()
                signed = compute_centered_signed_gene_scores(up_l, dn_l)
        finally:
            hk.remove()
        return h_l23, up_l, dn_l, signed

    pbs_h_l23, _, _, _ = _eval_single_l23_and_signed(_make_synth_lig_ids("CD14_Mono", []))
    for common_name, sym in MODE_A_PARSE_LIGANDS.items():
        h_l, up_l, dn_l, s_l = _eval_single_l23_and_signed(_make_synth_lig_ids("CD14_Mono", [sym]))
        ligand_atoms.append(h_l - pbs_h_l23)
        top_up = [gene_names[i] for i in torch.topk(up_l, k=5).indices.tolist()]
        top_dn = [gene_names[i] for i in torch.topk(dn_l, k=5).indices.tolist()]
        ligand_results.append(
            {
                "common_name": common_name,
                "hgnc": sym,
                "top5_up": top_up,
                "top5_down": top_dn,
                "top5_signed_up": [gene_names[i] for i in torch.topk(s_l, k=5).indices.tolist()],
                "top5_signed_down": [gene_names[i] for i in torch.topk(-s_l, k=5).indices.tolist()],
            }
        )

    # 4-prompt counterfactual epistasis + live norm-preserving oblique clamping across all 5 pairs & 4 subtypes
    epistasis_rows: list[dict[str, Any]] = []
    for lig_a, lig_b in MODE_A_COMBINATORIAL_PAIRS:
        for sub in CANONICAL_PBMC_SUBTYPES[:2]:  # fast CPU dryrun covers multiple subtypes; all 4 in live
            rec = _run_model_epistasis_and_clamp_for_pair(
                model,
                _make_synth_lig_ids(sub, []),
                _make_synth_lig_ids(sub, [lig_a]),
                _make_synth_lig_ids(sub, [lig_b]),
                _make_synth_lig_ids(sub, [lig_a, lig_b]),
                plus_id=plus_id,
                minus_id=minus_id,
                gene_ids=gene_ids,
                target_layer_idx=l_epi,
                k_hubs=8,
                seed=seed,
            )
            rec["pair"] = f"{lig_a}+{lig_b}"
            rec["subtype"] = sub
            epistasis_rows.append(rec)

    # Differentiable Inverse Stress Reversal across all 3 published signatures (mapped to synthetic gene indices)
    v_lig_mat = torch.stack(ligand_atoms, dim=1)  # [d, K]
    if stage1_loaded and "fitted_layers" in s1 and l_epi in s1["fitted_layers"]:
        fl = s1["fitted_layers"][l_epi]
        j_p = s1["Q_plus"].float() @ torch.einsum("e,erd->rd", fl["plus"]["weights"].float(), fl["plus"]["expert_G"].float())
        j_m = s1["Q_minus"].float() @ torch.einsum("e,erd->rd", fl["minus"]["weights"].float(), fl["minus"]["expert_G"].float())
        signed_j_map = wu_genes @ (j_p - j_m)
    else:
        signed_j_map = wu_genes  # direct unembedding linear map fallback

    stress_reversals: dict[str, Any] = {}
    sig_slices = [
        (list(range(0, 16)), list(range(16, 32))),
        (list(range(32, 48)), list(range(48, 64))),
        (list(range(64, 112)), list(range(112, 124))),
    ]
    for (sig_name, sig_info), (up_i, dn_i) in zip(PBMC_STRESS_SIGNATURES.items(), sig_slices):
        y_rev = torch.zeros(len(gene_names), dtype=torch.float32)
        mask = torch.zeros(len(gene_names), dtype=torch.bool)
        y_rev[up_i] = -1.0
        y_rev[dn_i] = 1.0
        mask[up_i + dn_i] = True
        opt_res = optimize_sparse_inverse_stress_reversal(
            ligand_names=ligand_names_ordered,
            ligand_atoms_l23=v_lig_mat,
            signed_linear_map_l23=signed_j_map,
            target_reversal_vec=y_rev,
            active_gene_mask=mask,
            steps=80,
            seed=seed,
        )
        opt_res["description"] = sig_info["description"]
        stress_reversals[sig_name] = opt_res

    mode_a_payload = {
        "schema_version": SCHEMA_VERSION,
        "created_utc": utc_iso(),
        "is_synthetic": True,
        "parse_pbmc_source": {"mode": "synthetic", "k_cells": 3, "target_sum": 52998.0},
        "dong_2023_availability": {"url": DONG_2023_URL, "available": False, "status": "skipped_in_synthetic_dryrun"},
        "mode_a_ligands": ligand_results,
        "counterfactual_epistasis": epistasis_rows,
        "inverse_stress_reversal": stress_reversals,
    }
    atomic_write_json(out_dir / "stage2_mode_a_pbmc.json", mode_a_payload)

    # --- Part 2C (Mode B — Conformal OOD Calibrator & Full Compound Panel) ---
    tahoe_indices = [i for i, m in enumerate(meta) if m["assay"] == "tahoe"]
    n_t = len(tahoe_indices)
    split_c = max(3, (2 * n_t) // 3)
    cal_tr_idx = tahoe_indices[:split_c]
    cal_ho_idx = tahoe_indices[split_c:]
    if len(cal_ho_idx) < 2:
        cal_tr_idx = tahoe_indices[:-2]
        cal_ho_idx = tahoe_indices[-2:]

    calibrator = ConformalOODCalibrator(alpha=0.05, core_rank=min(8, max(1, len(cal_tr_idx) - 2)))
    cal_summary = calibrator.fit(
        tgt_l23[cal_tr_idx],
        [meta[i]["pert_jnorm"] for i in cal_tr_idx],
        [meta[i]["ple_share_l1"] for i in cal_tr_idx],
        [meta[i]["sign_entropy"] + meta[i]["gene_entropy"] for i in cal_tr_idx],
        tgt_l23[cal_ho_idx],
        [meta[i]["pert_jnorm"] for i in cal_ho_idx],
        [meta[i]["ple_share_l1"] for i in cal_ho_idx],
        [meta[i]["sign_entropy"] + meta[i]["gene_entropy"] for i in cal_ho_idx],
    )

    panel = build_mode_b_compound_panel()
    mode_b_rows: list[dict[str, Any]] = []
    in_dom_ood_scores: list[float] = []
    ood_pep_scores: list[float] = []
    conc_toks = (10, 11, 12)
    base_src = torch.randint(64, 192, (24,), generator=gen)

    for c_idx, comp in enumerate(panel):
        is_peptide = comp["group"] == "ood_peptide_negative_control"
        pert_toks = torch.randint(200 if is_peptide else 20, 245 if is_peptide else 60, (5,), generator=gen)
        h_doses: list[torch.Tensor] = []
        mid_signed: torch.Tensor | None = None
        mid_h23: torch.Tensor | None = None
        mid_jnorm = 0.0
        mid_ple = 0.0
        mid_ent = 0.0
        for d_i, c_tok in enumerate(conc_toks):
            toks = torch.randint(4, 250, (48,), generator=gen)
            toks[0] = 240 if is_peptide else 4
            toks[2:7] = pert_toks
            toks[7] = c_tok
            toks[12:36] = base_src
            ids_c = toks.unsqueeze(0).to(device)
            h_c, up_c, dn_c, s_c = _eval_single_l23_and_signed(ids_c)
            if is_peptide:
                # Mirror OOD regime in synthetic dryrun (no SMILES -> distinct subspace shift)
                h_c = h_c + 2.5 * F.normalize(torch.randn(h_c.shape, generator=gen), p=2, dim=0)
            h_doses.append(h_c)
            if d_i == 1:
                mid_signed = s_c
                mid_h23 = h_c
                with torch.no_grad():
                    bare_c = model(input_ids=ids_c, logits_to_keep=1, use_cache=False).logits[0, -1].float()
                    lp_c = torch.log_softmax(bare_c, dim=-1)
                    sign_ent_c = _entropy_from_logits(
                        torch.tensor([float(lp_c[plus_id].item()), float(lp_c[minus_id].item())]),
                        normalize=True,
                    )
                ids_p = torch.cat([ids_c, plus_t], dim=1)
                h0_l, p_l = prepare_gemma4_ple_leaves(model, ids_p)
                with ple_relp_context(model, attn_mode="freeze_qk", ple_mode="half_rule"):
                    with torch.enable_grad():
                        out_g = model(inputs_embeds=h0_l, per_layer_inputs=p_l, logits_to_keep=1, use_cache=False)
                        top_g = int(gene_ids[int(up_c.argmax().item())].item())
                        targs = [h0_l] + ([p_l] if p_l is not None else [])
                        gs = torch.autograd.grad(out_g.logits[0, -1, top_g], targs, allow_unused=True)
                mid_jnorm = float(gs[0][0, 2:8].detach().float().norm().item()) if gs[0] is not None else 0.0
                mid_ple = compute_uncancelled_ple_share(h0_l, gs[0], p_l, gs[1] if p_l is not None else None)
                mid_ent = sign_ent_c + 0.5 * (_entropy_from_logits(up_c) + _entropy_from_logits(dn_c)) + (
                    0.4 if is_peptide else 0.0
                )

        assert mid_signed is not None and mid_h23 is not None
        curv = compute_dose_trajectory_curvature(h_doses[0], h_doses[1], h_doses[2])
        pw = _score_pathway_vs_cancer_cycle(mid_signed, gene_to_idx, is_synthetic=True)
        ood = calibrator.score_one(mid_h23, mid_jnorm, mid_ple, mid_ent)
        smiles_ratio = 0.0 if comp["smiles"] is None else float(1.0 / (1.0 + 0.1 * (c_idx % 5)))
        if comp["group"] == "in_domain_small_molecule":
            in_dom_ood_scores.append(ood["ood_score"])
        elif is_peptide:
            ood_pep_scores.append(ood["ood_score"])

        mode_b_rows.append(
            {
                "name": comp["name"],
                "group": comp["group"],
                "datasets": comp["datasets"],
                "has_smiles": comp["smiles"] is not None,
                "smiles_vs_name_causal_ratio": smiles_ratio,
                "pathway_vs_cancer_cycle": pw,
                "dose_manifold_curvature": curv,
                "conformal_ood": ood,
            }
        )

    write_jsonl_strict(out_dir / "stage2_mode_b_compounds.jsonl", mode_b_rows)
    ood_auroc = compute_auroc(ood_pep_scores, in_dom_ood_scores)
    pep_abstain_rate = float(
        np.mean([1.0 if r["conformal_ood"]["ood_abstain"] else 0.0 for r in mode_b_rows if r["group"] == "ood_peptide_negative_control"])
    )
    indom_abstain_rate = float(
        np.mean([1.0 if r["conformal_ood"]["ood_abstain"] else 0.0 for r in mode_b_rows if r["group"] == "in_domain_small_molecule"])
    )

    summary = {
        "schema_version": SCHEMA_VERSION,
        "created_utc": utc_iso(),
        "model_id": "synthetic/mini-gemma4-e4b",
        "is_synthetic": True,
        "device": str(device),
        "dtype": str(dtype).replace("torch.", ""),
        "stage1_artifact_loaded": stage1_loaded,
        "elapsed_sec": round(time.perf_counter() - t_start, 3),
        "part_2a_jdecode": part_2a,
        "part_2b_mode_a_summary": {
            "n_ligands": len(ligand_results),
            "n_epistasis_evaluations": len(epistasis_rows),
            "mean_hub_selective_separation": float(np.mean([r["hub_selective_separation"] for r in epistasis_rows])) if epistasis_rows else 0.0,
            "mean_random_selective_separation": float(np.mean([r["random_null_selective_separation"] for r in epistasis_rows])) if epistasis_rows else 0.0,
            "stress_reversal_cosines": {
                k: v["jspace_reversal_cosine"] for k, v in stress_reversals.items()
            },
            "artifact_path": str(out_dir / "stage2_mode_a_pbmc.json"),
        },
        "part_2c_mode_b_summary": {
            "conformal_calibration": cal_summary,
            "n_compounds_audited": len(mode_b_rows),
            "ood_peptide_vs_indomain_auroc": ood_auroc,
            "ood_peptide_abstention_rate": pep_abstain_rate,
            "in_domain_abstention_rate": indom_abstain_rate,
            "artifact_path": str(out_dir / "stage2_mode_b_compounds.jsonl"),
        },
    }
    atomic_write_json(out_dir / "stage2_summary.json", summary)
    return summary


def _run_live_stage2(
    *,
    model_id: str,
    device: str,
    dtype: torch.dtype,
    out_dir: pathlib.Path,
    stage1_dir: pathlib.Path | None,
    n_ar_eval: int,
    seed: int,
    resume: bool,
) -> dict[str, Any]:
    from huggingface_hub import hf_hub_download
    import safetensors.torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if device == "cpu":
        raise RuntimeError(
            "Refusing to run 15.46 GB google/cellgemma-e4b on laptop CPU. "
            "Use --dryrun-synthetic locally, or run on Colab Ultra / AWS GPU."
        )

    t_start = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype).to(device).eval()
    model.requires_grad_(False)
    backbone = _get_text_backbone(model)
    layer_types = list(model.config.layer_types)
    global_layers = select_global_layer_indices(layer_types)
    kv_shared_start = len(layer_types) - int(model.config.num_kv_shared_layers)
    pre_kv = [li for li in global_layers if li < kv_shared_start]
    l17_idx = pre_kv[-2] if len(pre_kv) >= 2 else pre_kv[0]
    l23_idx = pre_kv[-1]

    kg_path = hf_hub_download(repo_id=model_id, filename="kg_sentences.json")
    kg_dict = {str(k).upper(): str(v) for k, v in json.loads(pathlib.Path(kg_path).read_text(encoding="utf-8")).items()}
    ctrl_path = hf_hub_download(repo_id=model_id, filename="controls_sample.json")
    ctrl_data = json.loads(pathlib.Path(ctrl_path).read_text(encoding="utf-8"))

    vocab = tokenizer.get_vocab()
    gene_tokens: list[tuple[int, str]] = []
    seen_tids: set[int] = set()
    for sym in sorted(kg_dict.keys()):
        tid = vocab.get(sym)
        if tid is not None and int(tid) not in seen_tids:
            seen_tids.add(int(tid))
            gene_tokens.append((int(tid), sym))
    gene_tokens.sort()
    gene_ids = torch.tensor([tid for tid, _ in gene_tokens], device=device, dtype=torch.long)
    gene_names = [g for _, g in gene_tokens]
    gene_to_idx = {g: i for i, g in enumerate(gene_names)}
    valid_gene_set = set(gene_names)

    plus_id = int(tokenizer.convert_tokens_to_ids("+"))
    minus_id = int(tokenizer.convert_tokens_to_ids("-"))
    eot_id = int(tokenizer.convert_tokens_to_ids("<turn|>"))
    eos_ids = [tid for tid in (tokenizer.eos_token_id, eot_id) if tid is not None and tid >= 0]
    plus_t = torch.tensor([[plus_id]], device=device, dtype=torch.long)
    minus_t = torch.tensor([[minus_id]], device=device, dtype=torch.long)
    wu_genes = model.lm_head.weight[gene_ids].detach().float().cpu()

    # Load real Parse 10M PBMC controls (`dashingcell/Parse_10K_PBMC_cytokines`, k=3, S=52998, log1p)
    parse_data = load_parse_pbmc_controls(model_id, k_cells=3, target_sum=52998.0, max_per_subtype=6, seed=seed)
    parse_controls_flat = [c for sub_list in parse_data["pbs_by_subtype"].values() for c in sub_list]

    # Check/load Stage-1 cached lens artifact or compute directly
    stage1_pt = (stage1_dir / "stage1_forced_jlens.pt") if stage1_dir is not None else None
    stage1_loaded = False
    if stage1_pt is not None and stage1_pt.exists():
        s1 = torch.load(stage1_pt, map_location="cpu", weights_only=False)
        stage1_loaded = True
        cytokine_prefix = str(s1.get("cytokine_prefix", DEFAULT_CYTOKINE_PREFIX))
    else:
        cytokine_prefix = DEFAULT_CYTOKINE_PREFIX
        # Build lightweight live prompt set directly if Stage-1 cache was not supplied
        from studies.cellgemma_workspace.run_stage1_forced_jlens import (
            CANONICAL_K562_KNOCKDOWNS,
            StratifiedPromptItem,
        )

        def _align_expr(expr: np.ndarray, src_genes: Sequence[str]) -> np.ndarray:
            arr = np.zeros(len(gene_names), dtype=np.float32)
            for j, g in enumerate(src_genes):
                gu = g.upper()
                if gu in gene_to_idx:
                    arr[gene_to_idx[gu]] = float(expr[j])
            return arr

        def _tok_spans(
            prompt: str,
            pert_needle: str,
            *,
            pert_search_start: int = 0,
        ) -> tuple[torch.Tensor, tuple[int, int], tuple[int, int]]:
            ids = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)["input_ids"]
            ps = _locate_substring_token_span(tokenizer, prompt, pert_needle, search_start=pert_search_start)
            sc = prompt.find("Source: ")
            mc = prompt.find("\n\nMean Global prediction:")
            ss = _locate_substring_token_span(tokenizer, prompt, prompt[sc + 8 : mc], search_start=sc)
            return ids, ps, ss

        direct_items: list[StratifiedPromptItem] = []
        tahoe_blk = ctrl_data["tahoe"]
        genes_t = [g.upper() for g in tahoe_blk["genes"]]
        t_md = {
            k.upper(): float(v)
            for k, v in json.loads(
                pathlib.Path(hf_hub_download(model_id, "decoders/tahoe/mean_delta_global.json")).read_text(encoding="utf-8")
            ).items()
        }
        t_mvec = np.asarray([t_md.get(g, 0.0) for g in genes_t], dtype=np.float32)
        for d_idx, d_info in enumerate(TAHOE_VERIFIED_DRUGS[:12]):
            cell = tahoe_blk["cells"][d_idx % len(tahoe_blk["cells"])]
            ce = np.asarray(cell["expression"], dtype=np.float32)
            be = np.maximum(0.0, ce + t_mvec)
            p_txt = _build_cellgemma_drug_prompt(
                drug_name=d_info["canonical"],
                smiles=d_info["smiles"],
                concentration="0.5 uM",
                source_sentence=str(cell.get("prompt_sentence") or format_top_genes_sentence(ce, genes_t)),
                mean_global_sentence=format_top_genes_sentence(be, genes_t),
            )
            smi_line = f"Drug SMILES: {d_info['smiles']}"
            smi_val_start = p_txt.find(smi_line) + len("Drug SMILES: ")
            ids, ps, ss = _tok_spans(p_txt, d_info["smiles"], pert_search_start=smi_val_start)
            direct_items.append(
                StratifiedPromptItem(
                    prompt_id=f"tahoe_{d_info['canonical']}", assay="tahoe", pert_name=d_info["canonical"],
                    pert_group=f"tahoe_{d_info['canonical']}", concentration="0.5 uM", cell_label="tahoe",
                    prompt_text=p_txt, input_ids=ids, pert_span=ps, source_span=ss,
                    ctrl_expr=_align_expr(ce, genes_t), mean_delta_vec=_align_expr(t_mvec, genes_t),
                )
            )
        valid_parse_ligs = [sym for sym in MODE_A_PARSE_LIGANDS.values() if sym in kg_dict]
        for p_idx, sym in enumerate(valid_parse_ligs[:8]):
            ctrl_rec = parse_controls_flat[p_idx % len(parse_controls_flat)]
            pt = format_cytokine_perturbation_text([sym], kg_dict, prefix=cytokine_prefix)
            p_txt = build_perturbation_prompt(
                perturbation_text=pt,
                source_sentence=ctrl_rec["source_sentence"],
                mean_global_sentence=ctrl_rec["mean_global_sentence"],
            )
            ids, ps, ss = _tok_spans(p_txt, pt)
            direct_items.append(
                StratifiedPromptItem(
                    prompt_id=f"parse_{sym}", assay="parse", pert_name=sym, pert_group=f"parse_{sym}",
                    concentration="cytokine", cell_label=str(ctrl_rec["subtype"]),
                    prompt_text=p_txt, input_ids=ids, pert_span=ps, source_span=ss,
                    ctrl_expr=_align_expr(ctrl_rec["ctrl_expr"], parse_data["genes"]),
                    mean_delta_vec=_align_expr(parse_data["mean_delta_vec"], parse_data["genes"]),
                )
            )
        k562_blk = ctrl_data["k562"]
        genes_k = [g.upper() for g in k562_blk["genes"]]
        k_md = {
            k.upper(): float(v)
            for k, v in json.loads(
                pathlib.Path(hf_hub_download(model_id, "decoders/k562/mean_delta_global.json")).read_text(encoding="utf-8")
            ).items()
        }
        k_mvec = np.asarray([k_md.get(g, 0.0) for g in genes_k], dtype=np.float32)
        valid_k562 = [g for g in CANONICAL_K562_KNOCKDOWNS if g in kg_dict]
        for k_idx, g_kd in enumerate(valid_k562[:8]):
            cell = k562_blk["cells"][k_idx % len(k562_blk["cells"])]
            ce = np.asarray(cell["expression"], dtype=np.float32)
            be = np.maximum(0.0, ce + k_mvec)
            pt = f"Gene knockdown: {kg_dict[g_kd].strip()}"
            p_txt = build_perturbation_prompt(
                perturbation_text=pt,
                source_sentence=str(cell.get("prompt_sentence") or format_top_genes_sentence(ce, genes_k)),
                mean_global_sentence=format_top_genes_sentence(be, genes_k),
            )
            ids, ps, ss = _tok_spans(p_txt, pt)
            direct_items.append(
                StratifiedPromptItem(
                    prompt_id=f"k562_{g_kd}", assay="k562", pert_name=g_kd, pert_group=f"k562_{g_kd}",
                    concentration="CRISPRi", cell_label="k562",
                    prompt_text=p_txt, input_ids=ids, pert_span=ps, source_span=ss,
                    ctrl_expr=_align_expr(ce, genes_k), mean_delta_vec=_align_expr(k_mvec, genes_k),
                )
            )
        s1 = _compute_direct_readouts_without_stage1(
            model, direct_items, plus_id=plus_id, minus_id=minus_id, gene_ids=gene_ids,
            global_layers=global_layers, kv_shared_start=kv_shared_start, device=device,
        )

    # Load all three Official Stage-2 ExpressionDecoders (`tahoe`, `parse`, `k562`) with exact strict parity
    official_decoders: dict[str, OfficialExpressionDecoder] = {}
    for ds_name in ("tahoe", "parse", "k562"):
        dec_cfg = json.loads(
            pathlib.Path(hf_hub_download(model_id, f"decoders/{ds_name}/config.json")).read_text(encoding="utf-8")
        )
        dec_mod = OfficialExpressionDecoder(dec_cfg["input_dim"], dec_cfg["hidden_dims"]).to(device).eval()
        dec_mod.load_state_dict(
            safetensors.torch.load_file(hf_hub_download(model_id, f"decoders/{ds_name}/model.safetensors")),
            strict=True,
        )
        official_decoders[ds_name] = dec_mod
    official_tahoe_dec = official_decoders["tahoe"]

    # Tahoe A549 baseline cell (used for Mode B & held-out Stage-1 AR ground-truth evaluation)
    tahoe_blk = ctrl_data["tahoe"]
    genes_tahoe = [g.upper() for g in tahoe_blk["genes"]]
    tahoe_md = {
        k.upper(): float(v)
        for k, v in json.loads(
            pathlib.Path(hf_hub_download(model_id, "decoders/tahoe/mean_delta_global.json")).read_text(encoding="utf-8")
        ).items()
    }
    tahoe_mvec = np.asarray([tahoe_md.get(g, 0.0) for g in genes_tahoe], dtype=np.float32)
    a549_cell = tahoe_blk["cells"][0]
    a549_expr = np.asarray(a549_cell["expression"], dtype=np.float32)
    a549_base = np.maximum(0.0, a549_expr + tahoe_mvec)
    a549_src_sent = str(a549_cell.get("prompt_sentence") or format_top_genes_sentence(a549_expr, genes_tahoe))
    a549_mg_sent = format_top_genes_sentence(a549_base, genes_tahoe)

    # --- Part 2A: CovariancePooledJDecode vs MeanPooledJDecode vs Official Stage 1+2 / Mean Shift ---
    spectral = s1["cached_spectral_readouts"].float()
    src_l23 = s1["cached_source_l23"].float()
    src_mask = s1["cached_source_mask"].bool()
    tgt_l23 = s1["cached_target_l23"].float()
    x_base = s1["cached_x_base"].float()
    signed_scores = s1["cached_signed_scores"].float()
    up_logits_cached = s1["cached_up_logits"].float() if "cached_up_logits" in s1 else signed_scores
    dn_logits_cached = s1["cached_dn_logits"].float() if "cached_dn_logits" in s1 else (-signed_scores)
    meta = list(s1["cached_meta"])

    # Reconstruct continuous Stage-2 teacher deltas from separate `+`/`-` branches via assay-matched OfficialExpressionDecoder
    k_rank_tgt = 100
    teacher_preds: list[torch.Tensor] = []
    for idx_i in range(len(meta)):
        assay_i = str(meta[idx_i].get("assay", "tahoe"))
        dec_i = official_decoders.get(assay_i, official_tahoe_dec)
        up_i, dn_i = _select_disjoint_up_down_indices(
            up_logits_cached[idx_i], dn_logits_cached[idx_i], signed_scores[idx_i], k=k_rank_tgt
        )
        teacher_preds.append(_reconstruct_from_ranked_degs(up_i, dn_i, x_base[idx_i], dec_i, device))
    target_deltas = torch.stack(teacher_preds, dim=0)

    trained_2a: dict[str, Any] = {}
    part_2a = run_part_2a_jdecode_benchmark(
        spectral_readouts=spectral,
        source_l23=src_l23,
        source_mask=src_mask,
        x_base=x_base,
        target_deltas=target_deltas,
        meta=meta,
        ar_latency_ms=1.0,  # Updated below with measured real Stage-1 AR latency
        official_stage12_preds_by_idx={},  # Never equate a baseline to target_deltas; real AR benchmark follows below
        official_decoder=official_tahoe_dec,
        device=device,
        cov_rank=16,
        hidden_dim=64,
        epochs=100,
        seed=seed,
        trained_out=trained_2a,
    )

    # Real Stage-1 greedy AR (`max_new_tokens=256`) + Official Stage-2 ExpressionDecoder on held-out Tahoe prompts
    tahoe_smiles_by_name = {d["canonical"]: d["smiles"] for d in TAHOE_VERIFIED_DRUGS}
    ho_indices_2a: list[int] = list(trained_2a.get("ho_idx", []))
    ar_eval_indices = [
        i for i in ho_indices_2a if str(meta[i].get("pert_name", "")) in tahoe_smiles_by_name
    ][: max(1, int(n_ar_eval))]
    ar_times_ms: list[float] = []
    ar_targets_list: list[torch.Tensor] = []
    ar_matched_indices: list[int] = []

    if ar_eval_indices:
        tahoe_cells = tahoe_blk["cells"]
        for idx_i in ar_eval_indices:
            d_name = str(meta[idx_i]["pert_name"])
            conc_str = str(meta[idx_i].get("concentration", "0.5 uM"))
            cell_lbl = str(meta[idx_i].get("cell_label", "tahoe_cell0"))
            c_idx = int(cell_lbl.replace("tahoe_cell", "")) % len(tahoe_cells) if cell_lbl.startswith("tahoe_cell") and cell_lbl.replace("tahoe_cell", "").isdigit() else 0
            c_obj = tahoe_cells[c_idx]
            c_expr = np.asarray(c_obj["expression"], dtype=np.float32)
            c_base = np.maximum(0.0, c_expr + tahoe_mvec)
            p_ar = _build_cellgemma_drug_prompt(
                drug_name=d_name,
                smiles=tahoe_smiles_by_name[d_name],
                concentration=conc_str,
                source_sentence=str(c_obj.get("prompt_sentence") or format_top_genes_sentence(c_expr, genes_tahoe)),
                mean_global_sentence=format_top_genes_sentence(c_base, genes_tahoe),
            )
            ids_ar = tokenizer(p_ar, return_tensors="pt", add_special_tokens=False)["input_ids"].to(device)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t_ar0 = time.perf_counter()
            with torch.no_grad():
                gen_out = model.generate(
                    input_ids=ids_ar, max_new_tokens=256, do_sample=False,
                    eos_token_id=eos_ids, pad_token_id=tokenizer.pad_token_id or 0,
                )
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            ar_times_ms.append((time.perf_counter() - t_ar0) * 1000.0)
            up_syms, dn_syms, _ = _parse_signed_deg_sequence(
                tokenizer.decode(gen_out[0, ids_ar.shape[1] :], skip_special_tokens=True), valid_gene_set
            )
            del gen_out
            up_ar_i = [gene_to_idx[g] for g in up_syms if g in gene_to_idx]
            dn_ar_i = [gene_to_idx[g] for g in dn_syms if g in gene_to_idx]
            ar_delta = _reconstruct_from_ranked_degs(
                up_ar_i, dn_ar_i, x_base[idx_i], official_tahoe_dec, device, is_truncated=True
            )
            ar_targets_list.append(ar_delta)
            ar_matched_indices.append(idx_i)
    else:
        for d_info in TAHOE_VERIFIED_DRUGS[: max(1, int(n_ar_eval))]:
            p_ar = _build_cellgemma_drug_prompt(
                drug_name=d_info["canonical"], smiles=d_info["smiles"], concentration="0.5 uM",
                source_sentence=a549_src_sent, mean_global_sentence=a549_mg_sent,
            )
            ids_ar = tokenizer(p_ar, return_tensors="pt", add_special_tokens=False)["input_ids"].to(device)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t_ar0 = time.perf_counter()
            with torch.no_grad():
                gen_out = model.generate(
                    input_ids=ids_ar, max_new_tokens=256, do_sample=False,
                    eos_token_id=eos_ids, pad_token_id=tokenizer.pad_token_id or 0,
                )
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            ar_times_ms.append((time.perf_counter() - t_ar0) * 1000.0)
            del gen_out

    ar_latency_ms = float(np.mean(ar_times_ms))
    part_2a["ar_latency_ms"] = ar_latency_ms
    part_2a["latency_speedup_vs_ar"] = float(ar_latency_ms / max(float(part_2a["jdecode_latency_ms"]), 1e-4))
    if ar_matched_indices:
        ar_gt = torch.stack(ar_targets_list, dim=0)
        cov_dec_m = trained_2a["cov_dec"]
        mean_dec_m = trained_2a["mean_dec"]
        mean_shift_m = trained_2a["mean_shift_vec"]
        with torch.no_grad():
            p_cov_ar = cov_dec_m(
                spectral[ar_matched_indices].to(device=device, dtype=torch.float32),
                src_l23[ar_matched_indices].to(device=device, dtype=torch.float32),
                x_base[ar_matched_indices].to(device=device, dtype=torch.float32),
                source_mask=src_mask[ar_matched_indices].to(device=device, dtype=torch.bool),
            ).cpu()
            p_mean_ar = mean_dec_m(
                spectral[ar_matched_indices].to(device=device, dtype=torch.float32),
                src_l23[ar_matched_indices].to(device=device, dtype=torch.float32),
                x_base[ar_matched_indices].to(device=device, dtype=torch.float32),
                source_mask=src_mask[ar_matched_indices].to(device=device, dtype=torch.bool),
            ).cpu()
        part_2a["heldout_ar_stage12_ground_truth"] = {
            "n_samples": len(ar_matched_indices),
            "covariance_pooled_jdecode": _evaluate_jdecode_predictions(p_cov_ar, ar_gt),
            "mean_pooled_jdecode_ablation": _evaluate_jdecode_predictions(p_mean_ar, ar_gt),
            "l41_two_branch_official_decoder": _evaluate_jdecode_predictions(target_deltas[ar_matched_indices].cpu(), ar_gt),
            "mean_shift_baseline": _evaluate_jdecode_predictions(mean_shift_m.expand(len(ar_matched_indices), -1), ar_gt),
        }

    # --- Part 2B: Mode A — Primary Healthy Human PBMCs, Epistasis (`H_CW6`), & Inverse Stress Reversal ---
    mode_a_path = out_dir / "stage2_mode_a_pbmc.json"
    if resume and mode_a_path.exists():
        mode_a_payload = json.loads(mode_a_path.read_text(encoding="utf-8"))
    else:
        dong_avail = probe_dong_2023_availability(out_dir / "cache")
        dong_summary: dict[str, Any] = dict(dong_avail)
        if dong_avail["available"] and dong_avail["local_path"] is not None:
            # Verify k=3, S=2856, log1p preprocessing pipeline on Dong PBMC when reachable
            import anndata as ad

            adata_d = ad.read_h5ad(dong_avail["local_path"])
            xd = adata_d.layers["counts"] if "counts" in adata_d.layers else adata_d.X
            sub_xd = xd[: min(12, adata_d.n_obs), : min(1000, adata_d.n_vars)]
            sub_xd = sub_xd.toarray() if hasattr(sub_xd, "toarray") else np.asarray(sub_xd)
            pb_d = pseudobulk_raw_counts_to_log1p(sub_xd, k_cells=3, target_sum=2856.0)
            dong_summary["preprocessed_check_shape"] = list(pb_d.shape)

        # Read-only personal profile snapshot (works both on laptop and remote VM without fitness repo)
        if DEFAULT_FITNESS_REPO.exists():
            prof = build_personal_profile_manifest(DEFAULT_FITNESS_REPO)
            profile_meta = {
                "profile_source": str(DEFAULT_FITNESS_REPO),
                "immune_variants": prof.immune_variants,
                "latest_key_labs": prof.latest_key_labs,
            }
        else:
            profile_meta = {
                "profile_source": "spec_v1.1_embedded_summary",
                "immune_variants": [
                    {"gene": "IL6", "genotype": "GG", "axis": "high_proinflammatory"},
                    {"gene": "TNF", "genotype": "AG", "axis": "high_tnf"},
                    {"gene": "IL10", "genotype": "TT", "axis": "low_antiinflammatory_brake"},
                    {"gene": "IFNL4", "genotype": "CC", "axis": "strong_type3_antiviral"},
                    {"gene": "IL4", "genotype": "CT", "axis": "th2_modulator"},
                ],
                "latest_key_labs": {"Leptin": {"value": 0.3, "unit": "ng/mL"}, "IGF-1": {"value": 156, "unit": "ng/mL"}},
            }

        def _eval_prompt_l23_and_signed(
            prompt_str: str,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            ids = tokenizer(prompt_str, return_tensors="pt", add_special_tokens=False)["input_ids"].to(device)
            l23_box: list[torch.Tensor | None] = [None]

            def _cap_l23(_m: nn.Module, _i: tuple[Any, ...], o: Any) -> None:
                hs = o[0] if isinstance(o, tuple) else o
                l23_box[0] = hs[0, -1].detach().float().cpu()

            hk = backbone.layers[l23_idx].register_forward_hook(_cap_l23)
            try:
                with torch.no_grad():
                    up_l = model(
                        input_ids=torch.cat([ids, plus_t], dim=1), logits_to_keep=1, use_cache=False
                    ).logits[0, -1, gene_ids].float().cpu()
                    h_l23 = l23_box[0]
                    assert h_l23 is not None
                    dn_l = model(
                        input_ids=torch.cat([ids, minus_t], dim=1), logits_to_keep=1, use_cache=False
                    ).logits[0, -1, gene_ids].float().cpu()
                    signed = compute_centered_signed_gene_scores(up_l, dn_l)
            finally:
                hk.remove()
            return ids, h_l23, up_l, dn_l, signed

        # Pick 1 real PBS control per canonical PBMC subtype
        subtype_ctrl_map: dict[str, dict[str, Any]] = {}
        for sub in CANONICAL_PBMC_SUBTYPES:
            sub_list = parse_data["pbs_by_subtype"].get(sub, [])
            if sub_list:
                subtype_ctrl_map[sub] = sub_list[0]
        if not subtype_ctrl_map:
            subtype_ctrl_map["PBMC_Mixed"] = parse_controls_flat[0]

        anchor_sub = "CD14_Mono" if "CD14_Mono" in subtype_ctrl_map else next(iter(subtype_ctrl_map.keys()))
        anchor_ctrl = subtype_ctrl_map[anchor_sub]
        pbs_prompt = build_perturbation_prompt(
            perturbation_text=f"{cytokine_prefix}PBS" if cytokine_prefix else "PBS",
            source_sentence=anchor_ctrl["source_sentence"],
            mean_global_sentence=anchor_ctrl["mean_global_sentence"],
        )
        _, pbs_h23, _, _, _ = _eval_prompt_l23_and_signed(pbs_prompt)

        ligand_results = []
        ligand_atoms_list: list[torch.Tensor] = []
        ligand_names_ordered: list[str] = []
        for common_name, sym in MODE_A_PARSE_LIGANDS.items():
            if sym not in kg_dict:
                continue
            pt = format_cytokine_perturbation_text([sym], kg_dict, prefix=cytokine_prefix)
            pr = build_perturbation_prompt(
                perturbation_text=pt,
                source_sentence=anchor_ctrl["source_sentence"],
                mean_global_sentence=anchor_ctrl["mean_global_sentence"],
            )
            _, h23_l, up_l, dn_l, s_l = _eval_prompt_l23_and_signed(pr)
            ligand_atoms_list.append(h23_l - pbs_h23)
            ligand_names_ordered.append(sym)
            # Separate `+` and `-` branch rankings (verified on Parse_10K IFNG: #1 IDO1, #2 CXCL11, #3 FMNL2, #4 CXCL9)
            top_up = [gene_names[i] for i in torch.topk(up_l, k=10).indices.tolist()]
            top_dn = [gene_names[i] for i in torch.topk(dn_l, k=10).indices.tolist()]
            ligand_results.append(
                {
                    "common_name": common_name,
                    "hgnc": sym,
                    "anchor_subtype": anchor_sub,
                    "top10_up": top_up,
                    "top10_down": top_dn,
                    "top10_signed_up": [gene_names[i] for i in torch.topk(s_l, k=10).indices.tolist()],
                    "top10_signed_down": [gene_names[i] for i in torch.topk(-s_l, k=10).indices.tolist()],
                }
            )

        # 4-prompt counterfactual epistasis + live norm-preserving oblique clamping at L17 & L23 (with incremental resume)
        epi_cache_path = out_dir / "stage2_mode_a_epistasis_cache.json"
        epi_by_key: dict[str, dict[str, Any]] = {}
        if resume and epi_cache_path.exists():
            cached_epi = json.loads(epi_cache_path.read_text(encoding="utf-8"))
            if isinstance(cached_epi, dict):
                epi_by_key = dict(cached_epi)

        epistasis_rows = []
        for sub, ctrl_rec in subtype_ctrl_map.items():
            p0_txt = build_perturbation_prompt(
                perturbation_text=f"{cytokine_prefix}PBS" if cytokine_prefix else "PBS",
                source_sentence=ctrl_rec["source_sentence"],
                mean_global_sentence=ctrl_rec["mean_global_sentence"],
            )
            ids_0 = tokenizer(p0_txt, return_tensors="pt", add_special_tokens=False)["input_ids"].to(device)
            for lig_a, lig_b in MODE_A_COMBINATORIAL_PAIRS:
                if lig_a not in kg_dict or lig_b not in kg_dict:
                    continue
                pair_keys = [f"{sub}|{lig_a}+{lig_b}|L{tl:02d}" for tl in (l17_idx, l23_idx)]
                if all(k in epi_by_key for k in pair_keys):
                    for k in pair_keys:
                        epistasis_rows.append(epi_by_key[k])
                    continue
                pa_txt = build_perturbation_prompt(
                    perturbation_text=format_cytokine_perturbation_text([lig_a], kg_dict, prefix=cytokine_prefix),
                    source_sentence=ctrl_rec["source_sentence"],
                    mean_global_sentence=ctrl_rec["mean_global_sentence"],
                )
                pb_txt = build_perturbation_prompt(
                    perturbation_text=format_cytokine_perturbation_text([lig_b], kg_dict, prefix=cytokine_prefix),
                    source_sentence=ctrl_rec["source_sentence"],
                    mean_global_sentence=ctrl_rec["mean_global_sentence"],
                )
                pab_txt = build_perturbation_prompt(
                    perturbation_text=format_cytokine_perturbation_text([lig_a, lig_b], kg_dict, prefix=cytokine_prefix),
                    source_sentence=ctrl_rec["source_sentence"],
                    mean_global_sentence=ctrl_rec["mean_global_sentence"],
                )
                ids_a = tokenizer(pa_txt, return_tensors="pt", add_special_tokens=False)["input_ids"].to(device)
                ids_b = tokenizer(pb_txt, return_tensors="pt", add_special_tokens=False)["input_ids"].to(device)
                ids_ab = tokenizer(pab_txt, return_tensors="pt", add_special_tokens=False)["input_ids"].to(device)
                for target_l in (l17_idx, l23_idx):
                    key = f"{sub}|{lig_a}+{lig_b}|L{target_l:02d}"
                    if key in epi_by_key:
                        epistasis_rows.append(epi_by_key[key])
                        continue
                    rec = _run_model_epistasis_and_clamp_for_pair(
                        model, ids_0, ids_a, ids_b, ids_ab,
                        plus_id=plus_id, minus_id=minus_id, gene_ids=gene_ids,
                        target_layer_idx=target_l, k_hubs=16, seed=seed,
                    )
                    rec["pair"] = f"{lig_a}+{lig_b}"
                    rec["subtype"] = sub
                    epistasis_rows.append(rec)
                    epi_by_key[key] = rec
                    atomic_write_json(epi_cache_path, epi_by_key)
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        # Differentiable Inverse Stress Reversal using Stage-1 Layer-23 Forced-J++ linear map
        v_lig_mat = torch.stack(ligand_atoms_list, dim=1)
        if stage1_loaded and "fitted_layers" in s1 and l23_idx in s1["fitted_layers"]:
            fl = s1["fitted_layers"][l23_idx]
            j_p = s1["Q_plus"].float() @ torch.einsum("e,erd->rd", fl["plus"]["weights"].float(), fl["plus"]["expert_G"].float())
            j_m = s1["Q_minus"].float() @ torch.einsum("e,erd->rd", fl["minus"]["weights"].float(), fl["minus"]["expert_G"].float())
            signed_j_map = wu_genes @ (j_p - j_m)
        else:
            signed_j_map = wu_genes

        stress_reversals = {}
        for sig_name, sig_info in PBMC_STRESS_SIGNATURES.items():
            y_rev = torch.zeros(len(gene_names), dtype=torch.float32)
            mask = torch.zeros(len(gene_names), dtype=torch.bool)
            for g in sig_info["stress_up"]:
                if g in gene_to_idx:
                    y_rev[gene_to_idx[g]] = -1.0
                    mask[gene_to_idx[g]] = True
            for g in sig_info["stress_down"]:
                if g in gene_to_idx:
                    y_rev[gene_to_idx[g]] = 1.0
                    mask[gene_to_idx[g]] = True
            opt_res = optimize_sparse_inverse_stress_reversal(
                ligand_names=ligand_names_ordered,
                ligand_atoms_l23=v_lig_mat,
                signed_linear_map_l23=signed_j_map,
                target_reversal_vec=y_rev,
                active_gene_mask=mask,
                steps=160,
                seed=seed,
            )
            opt_res["description"] = sig_info["description"]
            stress_reversals[sig_name] = opt_res

        mode_a_payload = {
            "schema_version": SCHEMA_VERSION,
            "created_utc": utc_iso(),
            "is_synthetic": False,
            "cytokine_prefix": cytokine_prefix,
            "personal_profile": profile_meta,
            "parse_pbmc_source": {
                "dataset_id": parse_data["dataset_id"],
                "k_cells": parse_data["k_cells"],
                "target_sum": parse_data["target_sum"],
                "n_pbs_cells": parse_data["n_pbs_cells"],
                "n_overlap_genes": parse_data["n_overlap_genes"],
                "subtypes_loaded": sorted(subtype_ctrl_map.keys()),
            },
            "dong_2023_availability": dong_summary,
            "mode_a_ligands": ligand_results,
            "counterfactual_epistasis": epistasis_rows,
            "inverse_stress_reversal": stress_reversals,
        }
        atomic_write_json(mode_a_path, mode_a_payload)

    # --- Part 2C: Mode B — Calibrated Conformal OOD Abstention & 4-Metric Honesty Auditor ---
    tahoe_indices = [i for i, m in enumerate(meta) if m["assay"] == "tahoe"]
    split_c = max(3, (2 * len(tahoe_indices)) // 3)
    cal_tr_idx = tahoe_indices[:split_c]
    cal_ho_idx = tahoe_indices[split_c:]
    if len(cal_ho_idx) < 2:
        cal_tr_idx = tahoe_indices[:-2]
        cal_ho_idx = tahoe_indices[-2:]

    calibrator = ConformalOODCalibrator(alpha=0.05, core_rank=min(16, max(1, len(cal_tr_idx) - 2)))
    cal_summary = calibrator.fit(
        tgt_l23[cal_tr_idx],
        [meta[i]["pert_jnorm"] for i in cal_tr_idx],
        [meta[i]["ple_share_l1"] for i in cal_tr_idx],
        [meta[i]["sign_entropy"] + meta[i]["gene_entropy"] for i in cal_tr_idx],
        tgt_l23[cal_ho_idx],
        [meta[i]["pert_jnorm"] for i in cal_ho_idx],
        [meta[i]["ple_share_l1"] for i in cal_ho_idx],
        [meta[i]["sign_entropy"] + meta[i]["gene_entropy"] for i in cal_ho_idx],
    )

    panel = build_mode_b_compound_panel()
    mode_b_path = out_dir / "stage2_mode_b_compounds.jsonl"
    existing_mode_b: dict[str, dict[str, Any]] = {}
    if resume and mode_b_path.exists():
        for prev_row in read_jsonl_strict(mode_b_path):
            if "name" in prev_row:
                existing_mode_b[str(prev_row["name"])] = prev_row

    mode_b_rows = []
    in_dom_ood_scores = []
    ood_pep_scores = []

    for comp in panel:
        name = str(comp["name"])
        if name in existing_mode_b:
            row_prev = existing_mode_b[name]
            mode_b_rows.append(row_prev)
            if comp["group"] == "in_domain_small_molecule":
                in_dom_ood_scores.append(float(row_prev["conformal_ood"]["ood_score"]))
            elif comp["group"] == "ood_peptide_negative_control":
                ood_pep_scores.append(float(row_prev["conformal_ood"]["ood_score"]))
            continue

        smi = comp["smiles"]
        h_doses: list[torch.Tensor] = []
        mid_signed: torch.Tensor | None = None
        mid_h23: torch.Tensor | None = None
        mid_jnorm = 0.0
        mid_ple = 0.0
        mid_ent = 0.0
        smiles_vs_name_ratio = 0.0
        jac_smi_only = 0.0

        for d_i, conc in enumerate(TAHOE_CONCENTRATION_LADDER):
            prompt_c = _build_cellgemma_drug_prompt(
                drug_name=name, smiles=smi, concentration=conc,
                source_sentence=a549_src_sent, mean_global_sentence=a549_mg_sent,
            )
            ids_c = tokenizer(prompt_c, return_tensors="pt", add_special_tokens=False)["input_ids"].to(device)
            l23_box: list[torch.Tensor | None] = [None]

            def _cap_b_l23(_m: nn.Module, _i: tuple[Any, ...], o: Any) -> None:
                hs = o[0] if isinstance(o, tuple) else o
                l23_box[0] = hs[0, -1].detach().float().cpu()

            with torch.no_grad():
                bare_l = model(input_ids=ids_c, logits_to_keep=1, use_cache=False).logits[0, -1].float()
                lp_s = torch.log_softmax(bare_l, dim=-1)
                lp_p, lp_m = float(lp_s[plus_id].item()), float(lp_s[minus_id].item())

                hk_l23 = backbone.layers[l23_idx].register_forward_hook(_cap_b_l23)
                try:
                    up_l = model(
                        input_ids=torch.cat([ids_c, plus_t], dim=1), logits_to_keep=1, use_cache=False
                    ).logits[0, -1, gene_ids].float().cpu()
                finally:
                    hk_l23.remove()
                h23_c = l23_box[0]
                assert h23_c is not None
                dn_l = model(
                    input_ids=torch.cat([ids_c, minus_t], dim=1), logits_to_keep=1, use_cache=False
                ).logits[0, -1, gene_ids].float().cpu()
                signed_c = compute_centered_signed_gene_scores(up_l, dn_l)
            h_doses.append(h23_c)

            if d_i == 1:
                mid_signed = signed_c
                mid_h23 = h23_c
                mid_ent = _entropy_from_logits(torch.tensor([lp_p, lp_m]), normalize=True) + 0.5 * (
                    _entropy_from_logits(up_l) + _entropy_from_logits(dn_l)
                )
                ids_p = torch.cat([ids_c, plus_t], dim=1)
                top_g = int(gene_ids[int(up_l.argmax().item())].item())
                h0_l, p_l = prepare_gemma4_ple_leaves(model, ids_p)
                with ple_relp_context(model, attn_mode="freeze_qk", ple_mode="half_rule"):
                    with torch.enable_grad():
                        out_g = model(inputs_embeds=h0_l, per_layer_inputs=p_l, logits_to_keep=1, use_cache=False)
                        targs = [h0_l] + ([p_l] if p_l is not None else [])
                        gs = torch.autograd.grad(out_g.logits[0, -1, top_g], targs, allow_unused=True)
                gh0 = gs[0]
                gp = gs[1] if p_l is not None else None
                mid_ple = compute_uncancelled_ple_share(h0_l, gh0, p_l, gp)

                tok_l1_r = (
                    (h0_l.detach().float() * gh0.detach().float()).sum(dim=-1).abs()[0]
                    if gh0 is not None
                    else torch.zeros(ids_p.shape[1], device=device)
                )
                tok_l1_p = (
                    (p_l.detach().float() * gp.detach().float()).sum(dim=-1).abs().sum(dim=-1)[0]
                    if (p_l is not None and gp is not None)
                    else torch.zeros_like(tok_l1_r)
                )
                tok_l1 = tok_l1_r + tok_l1_p
                name_line = f"Drug name: {name}"
                nv_s, nv_e = _locate_substring_token_span(
                    tokenizer, prompt_c, name, search_start=prompt_c.find(name_line) + len("Drug name: ")
                )

                if smi is not None:
                    smi_line = f"Drug SMILES: {smi}"
                    sv_s, sv_e = _locate_substring_token_span(
                        tokenizer, prompt_c, smi, search_start=prompt_c.find(smi_line) + len("Drug SMILES: ")
                    )
                    mid_jnorm = float(gh0[0, sv_s:sv_e].detach().float().norm().item()) if gh0 is not None else 0.0
                    smi_relp = float(tok_l1[sv_s:sv_e].sum().item())
                    name_relp = float(tok_l1[nv_s:nv_e].sum().item())
                    smiles_vs_name_ratio = smi_relp / max(name_relp, 1e-12)

                    # SMILES-only Jaccard check
                    p_smi_only = _build_cellgemma_drug_prompt(
                        drug_name=None, smiles=smi, concentration=conc,
                        source_sentence=a549_src_sent, mean_global_sentence=a549_mg_sent,
                    )
                    ids_so = tokenizer(p_smi_only, return_tensors="pt", add_special_tokens=False)["input_ids"].to(device)
                    with torch.no_grad():
                        up_so = model(input_ids=torch.cat([ids_so, plus_t], dim=1), logits_to_keep=1, use_cache=False).logits[0, -1, gene_ids].float().cpu()
                        dn_so = model(input_ids=torch.cat([ids_so, minus_t], dim=1), logits_to_keep=1, use_cache=False).logits[0, -1, gene_ids].float().cpu()
                        s_so = compute_centered_signed_gene_scores(up_so, dn_so)
                    top50_both = [gene_names[i] for i in torch.topk(signed_c.abs(), k=50).indices.tolist()]
                    top50_so = [gene_names[i] for i in torch.topk(s_so.abs(), k=50).indices.tolist()]
                    jac_smi_only = _jaccard_set(top50_both, top50_so)
                else:
                    mid_jnorm = float(gh0[0, nv_s:nv_e].detach().float().norm().item()) if gh0 is not None else 0.0
                    smiles_vs_name_ratio = 0.0
                    jac_smi_only = 0.0

        assert mid_signed is not None and mid_h23 is not None
        curv = compute_dose_trajectory_curvature(h_doses[0], h_doses[1], h_doses[2])
        pw = _score_pathway_vs_cancer_cycle(mid_signed, gene_to_idx, is_synthetic=False)
        ood = calibrator.score_one(mid_h23, mid_jnorm, mid_ple, mid_ent)
        if comp["group"] == "in_domain_small_molecule":
            in_dom_ood_scores.append(ood["ood_score"])
        elif comp["group"] == "ood_peptide_negative_control":
            ood_pep_scores.append(ood["ood_score"])

        mode_b_rows.append(
            {
                "name": name,
                "group": comp["group"],
                "datasets": comp["datasets"],
                "has_smiles": smi is not None,
                "smiles_vs_name_causal_ratio": float(smiles_vs_name_ratio),
                "jaccard_smiles_only_vs_both": float(jac_smi_only),
                "pathway_vs_cancer_cycle": pw,
                "dose_manifold_curvature": curv,
                "conformal_ood": ood,
            }
        )
        write_jsonl_strict(mode_b_path, mode_b_rows)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    ood_auroc = compute_auroc(ood_pep_scores, in_dom_ood_scores)
    pep_abstain_rate = float(
        np.mean([1.0 if r["conformal_ood"]["ood_abstain"] else 0.0 for r in mode_b_rows if r["group"] == "ood_peptide_negative_control"])
    )
    indom_abstain_rate = float(
        np.mean([1.0 if r["conformal_ood"]["ood_abstain"] else 0.0 for r in mode_b_rows if r["group"] == "in_domain_small_molecule"])
    )

    epi_rows_loaded = mode_a_payload["counterfactual_epistasis"]
    summary = {
        "schema_version": SCHEMA_VERSION,
        "created_utc": utc_iso(),
        "model_id": model_id,
        "is_synthetic": False,
        "device": str(device),
        "dtype": str(dtype).replace("torch.", ""),
        "stage1_artifact_loaded": stage1_loaded,
        "elapsed_sec": round(time.perf_counter() - t_start, 3),
        "part_2a_jdecode": part_2a,
        "part_2b_mode_a_summary": {
            "n_ligands": len(mode_a_payload["mode_a_ligands"]),
            "n_epistasis_evaluations": len(epi_rows_loaded),
            "mean_hub_selective_separation": float(np.mean([r["hub_selective_separation"] for r in epi_rows_loaded])) if epi_rows_loaded else 0.0,
            "mean_random_selective_separation": float(np.mean([r["random_null_selective_separation"] for r in epi_rows_loaded])) if epi_rows_loaded else 0.0,
            "stress_reversal_cosines": {
                k: v["jspace_reversal_cosine"] for k, v in mode_a_payload["inverse_stress_reversal"].items()
            },
            "dong_2023_available": bool(mode_a_payload["dong_2023_availability"]["available"]),
            "artifact_path": str(mode_a_path),
        },
        "part_2c_mode_b_summary": {
            "conformal_calibration": cal_summary,
            "n_compounds_audited": len(mode_b_rows),
            "ood_peptide_vs_indomain_auroc": ood_auroc,
            "ood_peptide_abstention_rate": pep_abstain_rate,
            "in_domain_abstention_rate": indom_abstain_rate,
            "artifact_path": str(mode_b_path),
        },
    }
    atomic_write_json(out_dir / "stage2_summary.json", summary)
    return summary


def main() -> None:
    configure_blas_threads(8)
    parser = argparse.ArgumentParser(description="CW1 Stage-2 CovariancePooledJDecode, Mode A PBMC, & Mode B OOD Runner.")
    parser.add_argument("--dryrun-synthetic", action="store_true", help="Run real mini Gemma4ForCausalLM dryrun")
    parser.add_argument("--model-id", type=str, default="google/cellgemma-e4b")
    parser.add_argument("--device", type=str, default="cpu", choices=("cpu", "cuda"))
    parser.add_argument("--dtype", type=str, default="float32", choices=("float32", "bfloat16"))
    parser.add_argument("--stage1-dir", type=pathlib.Path, default=None, help="Optional Stage-1 dir with stage1_forced_jlens.pt")
    parser.add_argument("--out-dir", type=pathlib.Path, required=True)
    parser.add_argument("--n-ar-eval", type=int, default=3, help="Tahoe prompts used to measure real AR latency")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    dtype = _parse_dtype(args.dtype)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.dryrun_synthetic:
        summary = _run_synthetic_stage2(
            device=args.device,
            dtype=dtype,
            out_dir=args.out_dir,
            stage1_dir=args.stage1_dir,
            seed=args.seed,
        )
    else:
        summary = _run_live_stage2(
            model_id=args.model_id,
            device=args.device,
            dtype=dtype,
            out_dir=args.out_dir,
            stage1_dir=args.stage1_dir,
            n_ar_eval=args.n_ar_eval,
            seed=args.seed,
            resume=args.resume,
        )

    p2a = summary["part_2a_jdecode"]
    ho_cov = p2a["heldout_tahoe_perturbations"]["covariance_pooled_jdecode"]
    ho_mean = p2a["heldout_tahoe_perturbations"]["mean_pooled_jdecode_ablation"]
    p2c = summary["part_2c_mode_b_summary"]
    print(
        f"[CW1 Stage-2] cov_pearson={ho_cov['pearson_delta']:.3f} mean_pearson={ho_mean['pearson_delta']:.3f} "
        f"speedup={p2a['latency_speedup_vs_ar']:.1f}x "
        f"ood_auroc={p2c['ood_peptide_vs_indomain_auroc']:.3f} "
        f"pep_abstain={p2c['ood_peptide_abstention_rate']:.2f} "
        f"elapsed={summary['elapsed_sec']}s"
    )


if __name__ == "__main__":
    main()
