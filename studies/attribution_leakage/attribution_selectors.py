"""Unified U1 attribution selector registry, de-confounded null arms, held-out 2-fold
`prompt_split` selector, and Case-B `relp_per_pert` midpoint verification.

Supported Stage-0A & Stage-0B selectors:
  - `blind`:            |Delta c_j|
  - `unsup_jlens`:      ||J_top16 w_j||_2 * |Delta c_j|
  - `atp_signed`:       (g_atp . w_j) * Delta c_j
  - `atp_unsigned`:     |(g_atp . w_j) * Delta c_j|
  - `relp_1bwd_no_ah`:  (g_relp_no_ah . w_j) * Delta c_j
  - `relp_1bwd_ah`:     (g_relp_ah . w_j) * Delta c_j
  - `ig_10`:            (g_ig10 . w_j) * Delta c_j
  - `prompt_split`:     strictly held-out 2-fold CV global selector (zero per-item gradient leakage!)

Every selector supports evaluating:
  - `native`
  - `q2pi_D` (`raw` + `norm_matched`)
  - `q_resid_d` (`raw` + `norm_matched`)
  - `pure_noise` (`raw` + `norm_matched`, where `eps ~ N(0, I_D)` matched to `||Delta c_nat||_2`)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Sequence

import torch

from studies.keygraft.lib.hooks import match_write_energy_to_target_norm

from .basis_algebra import (
    U1BasisContext,
    _select_topk_indices_and_vals,
    sample_matched_pure_noise_delta_c,
)
from .suffix_engine import U1SuffixEvaluator

SUPPORTED_SELECTORS: tuple[str, ...] = (
    "blind",
    "unsup_jlens",
    "atp_signed",
    "atp_unsigned",
    "relp_1bwd_no_ah",
    "relp_1bwd_ah",
    "ig_10",
    "prompt_split",
)

SIGNED_GRAD_SELECTORS: frozenset[str] = frozenset(
    {"atp_signed", "relp_1bwd_no_ah", "relp_1bwd_ah", "ig_10"}
)


@dataclass
class SelectorSignals:
    """Precomputed attribution signals in the basis's native write space."""

    grad_atp: torch.Tensor | None = None  # [N, d] fp32
    grad_relp_no_ah: torch.Tensor | None = None  # [N, d] fp32
    grad_relp_ah: torch.Tensor | None = None  # [N, d] fp32
    grad_ig10: torch.Tensor | None = None  # [N, d] fp32
    jac_topm: torch.Tensor | None = None  # [N, M, d] fp32
    fold_ids: torch.Tensor | None = None  # [N] long in {0, 1} for prompt_split
    prompt_split_base: str = "atp_signed"


def _resolve_method_grad(signals: SelectorSignals, selector: str) -> torch.Tensor | None:
    if selector in ("atp_signed", "atp_unsigned"):
        if signals.grad_atp is None:
            raise ValueError(f"Selector {selector!r} requires signals.grad_atp")
        return signals.grad_atp
    if selector == "relp_1bwd_no_ah":
        if signals.grad_relp_no_ah is None:
            raise ValueError("Selector 'relp_1bwd_no_ah' requires signals.grad_relp_no_ah")
        return signals.grad_relp_no_ah
    if selector == "relp_1bwd_ah":
        if signals.grad_relp_ah is None:
            raise ValueError("Selector 'relp_1bwd_ah' requires signals.grad_relp_ah")
        return signals.grad_relp_ah
    if selector == "ig_10":
        if signals.grad_ig10 is None:
            raise ValueError("Selector 'ig_10' requires signals.grad_ig10")
        return signals.grad_ig10
    if selector == "prompt_split":
        base = signals.prompt_split_base
        if base not in SIGNED_GRAD_SELECTORS:
            raise ValueError(
                f"prompt_split_base={base!r} must be one of {sorted(SIGNED_GRAD_SELECTORS)}"
            )
        return _resolve_method_grad(signals, base)
    return None


def _resolve_fold_ids(n_items: int, fold_ids: torch.Tensor | None) -> torch.Tensor:
    """Return validated binary 2-fold assignment `[N]` in `{0, 1}`."""
    if n_items < 2:
        raise ValueError(f"prompt_split requires at least 2 items for 2-fold CV, got {n_items}")
    if fold_ids is None:
        # Deterministic interleaved 50/50 split (zero RNG dependence, balanced across ordered items)
        return (torch.arange(n_items, dtype=torch.long) % 2)
    f = fold_ids.detach().cpu().long()
    if f.ndim != 1 or int(f.shape[0]) != n_items:
        raise ValueError(f"fold_ids must have shape [{n_items}], got {tuple(f.shape)}")
    uniq = set(f.tolist())
    if not uniq.issubset({0, 1}) or len(uniq) < 2:
        raise ValueError(f"fold_ids must contain both folds {{0, 1}}, got unique values {sorted(uniq)}")
    return f


@torch.no_grad()
def _compute_cos_and_dot_stats(
    dx_basis: torch.Tensor,  # [N, d]
    grad_ref: torch.Tensor | None,  # [N, d]
) -> tuple[float | None, float | None]:
    if grad_ref is None:
        return None, None
    dx_f = dx_basis.detach().float()
    g_f = grad_ref.detach().to(device=dx_f.device, dtype=torch.float32)
    dots = (dx_f * g_f).sum(dim=-1)
    dx_n = torch.linalg.norm(dx_f, dim=-1)
    g_n = torch.linalg.norm(g_f, dim=-1)
    denom = (dx_n * g_n).clamp_min(1e-30)
    valid = (dx_n > 1e-12) & (g_n > 1e-12)
    cos_vals = torch.where(valid, dots / denom, torch.zeros_like(dots))
    return float(cos_vals.mean().item()), float(dots.mean().item())


@torch.no_grad()
def _compute_prompt_split_fold_means(
    basis: U1BasisContext,
    dc_all: torch.Tensor,  # [N, D]
    g_base: torch.Tensor,  # [N, d]
    fold_ids: torch.Tensor,  # [N] in {0, 1}
    *,
    mode: str,  # "native" | "q2pi_D" | "q_resid_d"
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute held-out Fold-0 and Fold-1 mean signed attribution vectors `[D]` in chunks.

    Returns `(mean_fold0 [D], mean_fold1 [D])` on `basis.device`.
    For item `i in Fold 0`, score is `mean_fold1` (zero access to item `i`!).
    For item `i in Fold 1`, score is `mean_fold0` (zero access to item `i`!).
    """
    dev = basis.device
    n_tot = int(dc_all.shape[0])
    d_b = basis.d_basis
    cs = max(1, int(basis.chunk_size))
    f_dev = fold_ids.to(device=dev)
    q_res = basis.Q_resid_mat.to(device=dev, dtype=torch.float32)

    if mode == "q2pi_D":
        basis.Q_2pi_transform.to(dev)

    sum_f0 = torch.zeros((d_b,), device=dev, dtype=torch.float64)
    sum_f1 = torch.zeros((d_b,), device=dev, dtype=torch.float64)
    cnt_f0 = 0
    cnt_f1 = 0

    for s0 in range(0, n_tot, cs):
        s1 = min(n_tot, s0 + cs)
        idx_t = torch.arange(s0, s1, device=dev, dtype=torch.long)
        dc_c = dc_all[s0:s1].to(device=dev, dtype=torch.float32)
        g_c = g_base[s0:s1].to(device=dev, dtype=torch.float32)
        f_c = f_dev[s0:s1]

        if mode == "native":
            u_c = basis.project_grad(g_c, item_indices=idx_t)
            s_c = dc_c * u_c
        elif mode == "q2pi_D":
            u_c = basis.project_grad(g_c, item_indices=idx_t)
            dc_rot = basis.Q_2pi_transform.forward(dc_c)
            u_rot = basis.Q_2pi_transform.forward(u_c)
            s_c = dc_rot * u_rot
        elif mode == "q_resid_d":
            g_qr = g_c @ q_res
            u_qr = basis.project_grad(g_qr, item_indices=idx_t)
            s_c = dc_c * u_qr
        else:
            raise ValueError(f"Unsupported mode {mode!r}")

        m0 = f_c == 0
        m1 = f_c == 1
        if bool(m0.any().item()):
            sum_f0 += s_c[m0].double().sum(dim=0)
            cnt_f0 += int(m0.sum().item())
        if bool(m1.any().item()):
            sum_f1 += s_c[m1].double().sum(dim=0)
            cnt_f1 += int(m1.sum().item())

    if cnt_f0 == 0 or cnt_f1 == 0:
        raise RuntimeError(f"prompt_split empty fold encountered: cnt_f0={cnt_f0}, cnt_f1={cnt_f1}")
    return (sum_f0 / float(cnt_f0)).float(), (sum_f1 / float(cnt_f1)).float()


@torch.no_grad()
def _run_arm_selection(
    basis: U1BasisContext,
    dc_all: torch.Tensor,  # [N, D]
    signals: SelectorSignals,
    selector: str,
    k_eff: int,
    *,
    mode: str,  # "native" | "q2pi_D" | "q_resid_d"
    per_item_k_cap: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute basis-space sparse write `dx_basis [N, d]`, `eff_nnz [N]`, and `tot_nnz [N]` in chunks."""
    dev = basis.device
    n_tot = int(dc_all.shape[0])
    cs = max(1, int(basis.chunk_size))
    q_res = basis.Q_resid_mat.to(device=dev, dtype=torch.float32)

    g_method = _resolve_method_grad(signals, selector)
    if selector == "unsup_jlens" and signals.jac_topm is None:
        raise ValueError("Selector 'unsup_jlens' requires signals.jac_topm")

    # Precompute opposite-fold mean scores for prompt_split (strictly zero leakage!)
    fold_ids: torch.Tensor | None = None
    mean_f0: torch.Tensor | None = None
    mean_f1: torch.Tensor | None = None
    if selector == "prompt_split":
        assert g_method is not None
        fold_ids = _resolve_fold_ids(n_tot, signals.fold_ids)
        mean_f0, mean_f1 = _compute_prompt_split_fold_means(
            basis, dc_all, g_method, fold_ids, mode=mode
        )

    apply_q2pi = mode == "q2pi_D"
    apply_qresid_out = mode == "q_resid_d"
    if apply_q2pi:
        basis.Q_2pi_transform.to(dev)

    use_fast_sparse = (
        (not apply_q2pi)
        and (basis.lin_post_basis is None)
        and (basis.W_unit is not None)
        and (k_eff <= min(2048, max(1, basis.d_basis // 4)))
    )

    dx_basis = torch.empty((n_tot, basis.d_model), device=dev, dtype=torch.float32)
    eff_nnz_all = torch.empty((n_tot,), device=dev, dtype=torch.float32)
    tot_nnz_all = torch.empty((n_tot,), device=dev, dtype=torch.float32)

    for s0 in range(0, n_tot, cs):
        s1 = min(n_tot, s0 + cs)
        idx_t = torch.arange(s0, s1, device=dev, dtype=torch.long)
        dc_c = dc_all[s0:s1].to(device=dev, dtype=torch.float32)
        cap_c = per_item_k_cap[s0:s1].to(device=dev) if per_item_k_cap is not None else None

        # Coordinate values in the active selection frame
        if apply_q2pi:
            vals_c = basis.Q_2pi_transform.forward(dc_c)
        else:
            vals_c = dc_c
        tot_nnz_all[s0:s1] = (vals_c.abs() > 1e-12).float().sum(dim=-1)

        # Selection scores in the active frame
        if selector == "blind":
            scores_c = vals_c.abs()
        elif selector == "unsup_jlens":
            assert signals.jac_topm is not None
            j_c = signals.jac_topm[s0:s1].to(device=dev, dtype=torch.float32)
            if mode == "q_resid_d":
                j_eff = torch.matmul(j_c, q_res)
                m_c = basis.project_jacobian(j_eff, item_indices=idx_t)
            else:
                m_c = basis.project_jacobian(j_c, item_indices=idx_t)
                if apply_q2pi:
                    m_c = basis.Q_2pi_transform.forward(m_c)
            scores_c = torch.linalg.norm(m_c, dim=1) * vals_c.abs()
        elif selector == "prompt_split":
            assert fold_ids is not None and mean_f0 is not None and mean_f1 is not None
            f_c = fold_ids[s0:s1].to(device=dev)
            # Item in Fold 0 uses mean_f1; item in Fold 1 uses mean_f0!
            scores_c = torch.where(
                (f_c == 0).unsqueeze(-1),
                mean_f1.unsqueeze(0).expand(s1 - s0, -1),
                mean_f0.unsqueeze(0).expand(s1 - s0, -1),
            )
        else:
            # Gradient-based per-item selectors (atp_signed, atp_unsigned, relp_*, ig_10)
            assert g_method is not None
            g_c = g_method[s0:s1].to(device=dev, dtype=torch.float32)
            if mode == "q_resid_d":
                g_eff = g_c @ q_res
                u_c = basis.project_grad(g_eff, item_indices=idx_t)
            else:
                u_c = basis.project_grad(g_c, item_indices=idx_t)
                if apply_q2pi:
                    u_c = basis.Q_2pi_transform.forward(u_c)
            prod = vals_c * u_c
            scores_c = prod.abs() if selector == "atp_unsigned" else prod

        idx_k, sel_vals, eff_nnz = _select_topk_indices_and_vals(
            scores_c, vals_c, k_eff, per_item_k_cap=cap_c
        )
        eff_nnz_all[s0:s1] = eff_nnz

        if use_fast_sparse:
            dx_basis[s0:s1] = basis._decode_sparse_indices(
                idx_k, sel_vals, apply_qresid_out=apply_qresid_out
            )
        else:
            c_sparse = torch.zeros_like(vals_c)
            c_sparse.scatter_(-1, idx_k, sel_vals)
            c_dec = basis.Q_2pi_transform.inverse(c_sparse) if apply_q2pi else c_sparse
            dx_basis[s0:s1] = basis.decode_coords(
                c_dec, item_indices=idx_t, apply_qresid_out=apply_qresid_out
            )

    return dx_basis, eff_nnz_all, tot_nnz_all


@torch.no_grad()
def _pack_arm_stats(
    basis: U1BasisContext,
    dx_basis: torch.Tensor,
    eff_nnz: torch.Tensor,
    tot_nnz: torch.Tensor,
    k_eff: int,
    *,
    norm_match_target: torch.Tensor | None,
    grad_atp: torch.Tensor | None,
    grad_method: torch.Tensor | None,
    is_q2pi: bool = False,
    k_eff_matched_to_native: bool = False,
) -> tuple[torch.Tensor, dict[str, Any]]:
    raw_norm = torch.linalg.norm(dx_basis, dim=-1)
    n_zero = int((raw_norm <= 1e-8).sum().item())

    if norm_match_target is not None:
        tgt = norm_match_target.to(device=dx_basis.device, dtype=torch.float32)
        dx_use_basis, m_stats = match_write_energy_to_target_norm(dx_basis, tgt)
        matched_norm = torch.linalg.norm(dx_use_basis, dim=-1)
        valid = (raw_norm > 1e-8) & (tgt > 1e-8)
        max_mm = (
            float((matched_norm[valid] - tgt[valid]).abs().max().item())
            if bool(valid.any().item())
            else 0.0
        )
        mean_raw = float(m_stats["mean_raw_norm"])
        mean_matched = float(m_stats["mean_matched_norm"])
        mean_scale = float(m_stats["mean_scale"])
    else:
        dx_use_basis = dx_basis
        max_mm = 0.0
        mean_raw = float(raw_norm.mean().item())
        mean_matched = mean_raw
        mean_scale = 1.0

    dx_out = basis.apply_lift(dx_use_basis)
    post_norm = torch.linalg.norm(dx_out, dim=-1)
    cos_atp, dot_atp = _compute_cos_and_dot_stats(dx_use_basis, grad_atp)
    cos_meth, dot_meth = _compute_cos_and_dot_stats(dx_use_basis, grad_method)

    stats: dict[str, Any] = {
        "k_eff": int(k_eff),
        "mean_raw_norm": mean_raw,
        "mean_matched_norm": mean_matched,
        "mean_post_norm_write_norm": float(post_norm.mean().item()),
        "mean_scale": mean_scale,
        "max_norm_mismatch": max_mm,
        "max_q2pi_norm_mismatch": max_mm if is_q2pi else 0.0,
        "n_zero_write_items": n_zero,
        "mean_effective_nonzero_delta_c": float(eff_nnz.mean().item()),
        "mean_total_nonzero_delta_c": float(tot_nnz.mean().item()),
        "frac_items_k_saturated": float((float(k_eff) >= tot_nnz).float().mean().item()),
        "k_eff_matched_to_native": bool(k_eff_matched_to_native),
        "mean_cos_with_grad_atp": cos_atp,
        "mean_g_atp_dot_dx": dot_atp,
        "mean_cos_with_g_method": cos_meth,
        "mean_g_method_dot_dx": dot_meth,
        "basis_write_norms": raw_norm.detach().cpu(),
    }
    return dx_out.cpu(), stats


@torch.no_grad()
def compute_selector_arms(
    basis: U1BasisContext,
    signals: SelectorSignals,
    selector: str,
    k: int,
    *,
    include_nulls: bool = True,
    include_pure_noise: bool = True,
    pure_noise_delta_c: torch.Tensor | None = None,
    pure_noise_seed_parts: Sequence[Any] = ("u1",),
    norm_match_target_override: torch.Tensor | None = None,
    match_qresid_k_eff: bool = True,
) -> dict[str, tuple[torch.Tensor, dict[str, Any]]]:
    """Compute exact fp32 sparse residual deltas for a selector across all de-confounded U1 arms.

    Returns dict mapping arm name -> `(dx_out [N, d_model] CPU fp32, stats_dict)`:
      - `"native"` (always)
      - `"native_norm_matched"` (only if `norm_match_target_override` is explicitly provided)
      - If `include_nulls=True`:
          `"q2pi_D_raw"`, `"q2pi_D_norm_matched"`,
          `"q_resid_d_raw"`, `"q_resid_d_norm_matched"`
      - If `include_pure_noise=True`:
          `"pure_noise_raw"`, `"pure_noise_norm_matched"`
    """
    if selector not in SUPPORTED_SELECTORS:
        raise ValueError(
            f"Unsupported selector={selector!r}; expected one of {list(SUPPORTED_SELECTORS)}"
        )

    k_eff = max(1, min(int(k), basis.d_basis))
    g_method = _resolve_method_grad(signals, selector)
    g_atp = signals.grad_atp

    # 1. Native arm
    dx_nat_b, nat_eff_nnz, nat_tot_nnz = _run_arm_selection(
        basis, basis.delta_c, signals, selector, k_eff, mode="native"
    )
    nat_basis_norm = torch.linalg.norm(dx_nat_b, dim=-1)
    target_norm = (
        norm_match_target_override.detach().to(device=dx_nat_b.device, dtype=torch.float32)
        if norm_match_target_override is not None
        else nat_basis_norm
    )

    out: dict[str, tuple[torch.Tensor, dict[str, Any]]] = {}
    out["native"] = _pack_arm_stats(
        basis,
        dx_nat_b,
        nat_eff_nnz,
        nat_tot_nnz,
        k_eff,
        norm_match_target=None,
        grad_atp=g_atp,
        grad_method=g_method,
    )
    if norm_match_target_override is not None:
        out["native_norm_matched"] = _pack_arm_stats(
            basis,
            dx_nat_b,
            nat_eff_nnz,
            nat_tot_nnz,
            k_eff,
            norm_match_target=target_norm,
            grad_atp=g_atp,
            grad_method=g_method,
        )

    # 2. Orthogonal nulls: Q_{2Pi} in O(D) and Q_resid in O(d)
    if include_nulls:
        dx_q2pi_b, q2pi_eff_nnz, q2pi_tot_nnz = _run_arm_selection(
            basis, basis.delta_c, signals, selector, k_eff, mode="q2pi_D"
        )
        out["q2pi_D_raw"] = _pack_arm_stats(
            basis,
            dx_q2pi_b,
            q2pi_eff_nnz,
            q2pi_tot_nnz,
            k_eff,
            norm_match_target=None,
            grad_atp=g_atp,
            grad_method=g_method,
            is_q2pi=True,
        )
        out["q2pi_D_norm_matched"] = _pack_arm_stats(
            basis,
            dx_q2pi_b,
            q2pi_eff_nnz,
            q2pi_tot_nnz,
            k_eff,
            norm_match_target=target_norm,
            grad_atp=g_atp,
            grad_method=g_method,
            is_q2pi=True,
        )

        # Match effective per-item k on Q_resid for signed attribution selectors to remove L0-saturation confound
        do_cap = bool(match_qresid_k_eff and (selector in SIGNED_GRAD_SELECTORS or selector == "prompt_split"))
        cap_t = nat_eff_nnz.long().clamp(min=0, max=k_eff) if do_cap else None
        dx_qr_b, qr_eff_nnz, qr_tot_nnz = _run_arm_selection(
            basis,
            basis.delta_c_qresid,
            signals,
            selector,
            k_eff,
            mode="q_resid_d",
            per_item_k_cap=cap_t,
        )
        out["q_resid_d_raw"] = _pack_arm_stats(
            basis,
            dx_qr_b,
            qr_eff_nnz,
            qr_tot_nnz,
            k_eff,
            norm_match_target=None,
            grad_atp=g_atp,
            grad_method=g_method,
            k_eff_matched_to_native=do_cap,
        )
        out["q_resid_d_norm_matched"] = _pack_arm_stats(
            basis,
            dx_qr_b,
            qr_eff_nnz,
            qr_tot_nnz,
            k_eff,
            norm_match_target=target_norm,
            grad_atp=g_atp,
            grad_method=g_method,
            k_eff_matched_to_native=do_cap,
        )

    # 3. Pure-noise control: eps ~ N(0, I_D) matched per-item to ||Delta c_nat||_2
    if include_pure_noise:
        eps_dc = (
            pure_noise_delta_c
            if pure_noise_delta_c is not None
            else sample_matched_pure_noise_delta_c(
                basis.delta_c,
                seed_parts=(*pure_noise_seed_parts, basis.name),
            )
        )
        dx_noise_b, noise_eff_nnz, noise_tot_nnz = _run_arm_selection(
            basis, eps_dc, signals, selector, k_eff, mode="native"
        )
        out["pure_noise_raw"] = _pack_arm_stats(
            basis,
            dx_noise_b,
            noise_eff_nnz,
            noise_tot_nnz,
            k_eff,
            norm_match_target=None,
            grad_atp=g_atp,
            grad_method=g_method,
        )
        out["pure_noise_norm_matched"] = _pack_arm_stats(
            basis,
            dx_noise_b,
            noise_eff_nnz,
            noise_tot_nnz,
            k_eff,
            norm_match_target=target_norm,
            grad_atp=g_atp,
            grad_method=g_method,
        )

    return out


def _strip_tensor_fields(stats: dict[str, Any]) -> dict[str, Any]:
    """Return JSON-safe copy of selector stats dict (omitting raw per-item torch.Tensor buffers)."""
    return {k: v for k, v in stats.items() if not isinstance(v, torch.Tensor)}


def _mean_vec_cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.detach().float()
    bf = b.detach().float().to(device=af.device)
    an = torch.linalg.norm(af, dim=-1).clamp_min(1e-30)
    bn = torch.linalg.norm(bf, dim=-1).clamp_min(1e-30)
    return float(((af * bf).sum(dim=-1) / (an * bn)).mean().item())


def evaluate_relp_per_pert_check(
    evaluator: U1SuffixEvaluator,
    basis: U1BasisContext,
    *,
    g_relp_pert: torch.Tensor | None = None,
    grad_atp: torch.Tensor | None = None,
    k: int = 64,
    attn_mode: str = "freeze_qk",
    objective: str = "margin",
    dx_full_native: torch.Tensor | None = None,
    pure_noise_delta_c: torch.Tensor | None = None,
    pure_noise_seed_parts: Sequence[Any] = ("u1_case_b",),
    grad_pullback_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
    grad_batch_size: int | None = None,
    eval_minus: bool = True,
) -> dict[str, Any]:
    """Case-B verification at `k=64`: compares 1-bwd `g_relp(h_pert)` vs endpoint-midpoint
    `0.5 * (g_relp(h_pert) + g_relp(h_pert + dx))` on BOTH `native` and `pure_noise`!

    Args:
        evaluator: `U1SuffixEvaluator` on suffix `L+1..end`.
        basis: `U1BasisContext` for the dictionary under test.
        g_relp_pert: Optional precomputed `g_relp(h_pert)` `[N, d]` in `h_out` space.
        grad_atp: Optional `grad_atp` `[N, d]` in basis write space for cosine diagnostics.
        k: Sparsity level (default `64`).
        attn_mode: RelP attention mode (`"freeze_qk"` or `"none"`).
        objective: Target objective (`"margin"`, `"lp0"`, or `"z_tilde"`).
        dx_full_native: Optional full native delta `[N, d]` in `h_out` space; if None, decoded
            from `basis.delta_c` (with `basis.apply_lift`).
        pure_noise_delta_c: Optional `[N, D]` noise coordinates; if None, sampled matched to `||delta_c||_2`.
        pure_noise_seed_parts: Deterministic seed parts for pure-noise sampling.
        grad_pullback_fn: Optional pullback `g_out -> g_basis_space` (e.g. `rmsnorm_vjp_fp32` for
            pre-norm Gemma-2 GeGLU basis).
        grad_batch_size: Optional micro-batch override for RelP backward passes.
        eval_minus: Whether to run paired Rademacher `-dx` evaluation (default True).

    Returns:
        JSON-serializable report comparing `1bwd` vs `midpoint` on `native` and `pure_noise`.
    """
    pull = grad_pullback_fn if grad_pullback_fn is not None else (lambda g: g)

    # 1. Baseline 1-bwd RelP gradient at h_pert
    g_pert_out = (
        g_relp_pert.detach().float()
        if g_relp_pert is not None
        else evaluator.compute_relp_1bwd(
            attn_mode=attn_mode, objective=objective, grad_batch_size=grad_batch_size
        )
    )

    # 2. Full endpoint offsets for native and pure_noise
    with torch.no_grad():
        if dx_full_native is None:
            dx_nat_full = basis.apply_lift(basis.decode_coords(basis.delta_c)).cpu()
        else:
            dx_nat_full = dx_full_native.detach().float().cpu()

        eps_dc = (
            pure_noise_delta_c.detach().float()
            if pure_noise_delta_c is not None
            else sample_matched_pure_noise_delta_c(
                basis.delta_c, seed_parts=(*pure_noise_seed_parts, basis.name)
            )
        )
        dx_noise_full = basis.apply_lift(basis.decode_coords(eps_dc)).cpu()

    # 3. RelP gradients at perturbed endpoints h_pert + dx_full
    g_end_nat_out = evaluator.compute_relp_at_points(
        dx_nat_full, attn_mode=attn_mode, objective=objective, grad_batch_size=grad_batch_size
    )
    g_mid_nat_out = 0.5 * (g_pert_out + g_end_nat_out)

    g_end_noise_out = evaluator.compute_relp_at_points(
        dx_noise_full, attn_mode=attn_mode, objective=objective, grad_batch_size=grad_batch_size
    )
    g_mid_noise_out = 0.5 * (g_pert_out + g_end_noise_out)

    # Pull back to basis write space (identity for standard pre-norm / post-norm residual bases)
    g_pert_b = pull(g_pert_out)
    g_mid_nat_b = pull(g_mid_nat_out)
    g_mid_noise_b = pull(g_mid_noise_out)

    sel_name = "relp_1bwd_ah" if attn_mode == "freeze_qk" else "relp_1bwd_no_ah"

    def _make_sig(g_b: torch.Tensor) -> SelectorSignals:
        if sel_name == "relp_1bwd_ah":
            return SelectorSignals(grad_atp=grad_atp, grad_relp_ah=g_b)
        return SelectorSignals(grad_atp=grad_atp, grad_relp_no_ah=g_b)

    # 4. Select top-k arms for 1-bwd vs midpoint
    arms_1bwd = compute_selector_arms(
        basis,
        _make_sig(g_pert_b),
        sel_name,
        k=int(k),
        include_nulls=False,
        include_pure_noise=True,
        pure_noise_delta_c=eps_dc,
    )
    nat_1bwd_norms = arms_1bwd["native"][1]["basis_write_norms"]

    arms_mid_nat = compute_selector_arms(
        basis,
        _make_sig(g_mid_nat_b),
        sel_name,
        k=int(k),
        include_nulls=False,
        include_pure_noise=False,
    )
    arms_mid_noise = compute_selector_arms(
        basis,
        _make_sig(g_mid_noise_b),
        sel_name,
        k=int(k),
        include_nulls=False,
        include_pure_noise=True,
        pure_noise_delta_c=eps_dc,
        norm_match_target_override=nat_1bwd_norms,
    )

    def _eval_and_pack(dx: torch.Tensor, sel_stats: dict[str, Any]) -> dict[str, Any]:
        ev = evaluator.eval_delta_paired(dx, eval_minus=eval_minus)
        return {
            "summary": ev["summary"],
            "selector_stats": _strip_tensor_fields(sel_stats),
        }

    res_nat_1bwd = _eval_and_pack(*arms_1bwd["native"])
    res_nat_mid = _eval_and_pack(*arms_mid_nat["native"])
    res_noise_raw_1bwd = _eval_and_pack(*arms_1bwd["pure_noise_raw"])
    res_noise_raw_mid = _eval_and_pack(*arms_mid_noise["pure_noise_raw"])
    res_noise_nm_1bwd = _eval_and_pack(*arms_1bwd["pure_noise_norm_matched"])
    res_noise_nm_mid = _eval_and_pack(*arms_mid_noise["pure_noise_norm_matched"])

    def _diff(a: dict[str, Any], b: dict[str, Any], key: str) -> float | None:
        va = a["summary"].get(key)
        vb = b["summary"].get(key)
        if va is None or vb is None:
            return None
        return float(va) - float(vb)

    return {
        "basis_name": basis.name,
        "k": int(k),
        "attn_mode": attn_mode,
        "objective": objective,
        "cos_g_pert_vs_g_end_native": _mean_vec_cosine(g_pert_out, g_end_nat_out),
        "cos_g_pert_vs_g_mid_native": _mean_vec_cosine(g_pert_out, g_mid_nat_out),
        "cos_g_pert_vs_g_end_pure_noise": _mean_vec_cosine(g_pert_out, g_end_noise_out),
        "cos_g_pert_vs_g_mid_pure_noise": _mean_vec_cosine(g_pert_out, g_mid_noise_out),
        "native_1bwd": res_nat_1bwd,
        "native_midpoint": res_nat_mid,
        "pure_noise_raw_1bwd": res_noise_raw_1bwd,
        "pure_noise_raw_midpoint": res_noise_raw_mid,
        "pure_noise_norm_matched_1bwd": res_noise_nm_1bwd,
        "pure_noise_norm_matched_midpoint": res_noise_nm_mid,
        "delta_midpoint_minus_1bwd": {
            "native_dlp0": _diff(res_nat_mid, res_nat_1bwd, "dlp0"),
            "native_odd_lp0": _diff(res_nat_mid, res_nat_1bwd, "odd_lp0"),
            "native_odd_z_tilde_gold": _diff(res_nat_mid, res_nat_1bwd, "odd_z_tilde_gold"),
            "pure_noise_norm_matched_dlp0": _diff(res_noise_nm_mid, res_noise_nm_1bwd, "dlp0"),
            "pure_noise_norm_matched_odd_lp0": _diff(res_noise_nm_mid, res_noise_nm_1bwd, "odd_lp0"),
            "pure_noise_norm_matched_odd_z_tilde_gold": _diff(
                res_noise_nm_mid, res_noise_nm_1bwd, "odd_z_tilde_gold"
            ),
        },
    }


__all__ = [
    "SIGNED_GRAD_SELECTORS",
    "SUPPORTED_SELECTORS",
    "SelectorSignals",
    "compute_selector_arms",
    "evaluate_relp_per_pert_check",
]
