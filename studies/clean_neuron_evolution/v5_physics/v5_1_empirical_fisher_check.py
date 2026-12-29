"""V5.1 Control C4: Empirical Diagonal Fisher F_jj(theta_0) vs F1(j) & ||Delta w_j||^2 Check.

Directly tests two mechanistic assumptions of Law 5 on OLMo-3-7B (probe layers [4, 12, 20, 28]):
  1. Fisher-proxy assumption: does empirical diagonal Fisher F_jj(theta_0) actually track
     activation sparsity F1_top1(j), mean squared activation E[a_j^2], or kurtosis(j)?
     Reports Spearman correlations and log-log OLS slopes.
  2. Inverse-Fisher preconditioning: does ||Delta w_j||^2 for Base -> Think-SFT and
     Base -> RL-Zero-Math correlate negatively with F_jj(theta_0), and how does
     Pi_loc_fisher = E_{top-8% Fisher}[||Delta w_j||^2] / E_{bot-92% Fisher}[||Delta w_j||^2]
     compare against Pi_loc_f1?

Memory design:
  - Loads Base (`allenai/Olmo-3-1025-7B`, `main`) in bf16 on CUDA.
  - Freezes ALL parameters except MLP weights (`gate_proj`, `up_proj`, `down_proj`) on the
    4 probe layers `[4, 12, 20, 28]` so micro-batch backward passes fit effortlessly on 1x A100-80GB.
  - All next-token CE loss, squared gradient norm accumulation, activation statistics, weight
    deltas, Spearman correlations, and log-log fits run strictly in fp32 / fp64.
  - Evicts each 7B model from local HF cache after extracting its probe-layer weights.

Output:
  <out_dir>/v5_1_c4_empirical_fisher.json (written atomically).
"""
from __future__ import annotations

import argparse
import inspect
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import spearmanr

from studies.clean_neuron_evolution.lib.mlp_adapter import MLPAdapter
from studies.clean_neuron_evolution.lib.stats import atomic_write_json
from studies.clean_neuron_evolution.v5_physics.run_p3_posttraining_physics import (
    evict_hf_repo_cache,
    extract_mlp_weights_cpu,
    load_hf_model_and_tokenizer,
    load_wikitext103_tokens,
    release_model,
)

BASE_MODEL_REPO = "allenai/Olmo-3-1025-7B"
BASE_MODEL_REV = "main"
SFT_MODEL_REPO = "allenai/Olmo-3-7B-Think-SFT"
SFT_MODEL_REV = "main"
RL_ZERO_MODEL_REPO = "allenai/Olmo-3.1-7B-RL-Zero-Math"
RL_ZERO_MODEL_REV = "main"

DEFAULT_PROBE_LAYERS: Tuple[int, ...] = (4, 12, 20, 28)
DEFAULT_SEQ_LEN = 192
DEFAULT_TOP_FRAC_PI_LOC = 0.08


def _log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S")
    print(f"[{ts}] [V5.1-C4] {msg}", flush=True)


# ---------------------------------------------------------------------------
# Pure Math & Statistical Helpers (fp32 / fp64)
# ---------------------------------------------------------------------------

def compute_spearman_safe(x: np.ndarray, y: np.ndarray) -> Dict[str, float]:
    """Compute Spearman rank correlation safely on finite pairs."""
    xa = np.asarray(x, dtype=np.float64).reshape(-1)
    ya = np.asarray(y, dtype=np.float64).reshape(-1)
    if xa.shape != ya.shape or xa.size < 2:
        raise ValueError(f"Expected matching 1D arrays of len >= 2, got {xa.shape} and {ya.shape}")
    valid = np.isfinite(xa) & np.isfinite(ya)
    xv = xa[valid]
    yv = ya[valid]
    if xv.size < 2 or np.std(xv) < 1e-30 or np.std(yv) < 1e-30:
        return {"rho": 0.0, "pval": 1.0, "n_valid": int(xv.size)}
    res = spearmanr(xv, yv)
    rho = float(res.statistic) if np.isfinite(res.statistic) else 0.0
    pval = float(res.pvalue) if np.isfinite(res.pvalue) else 1.0
    return {"rho": rho, "pval": pval, "n_valid": int(xv.size)}


def compute_log_log_fit(
    x: np.ndarray,
    y: np.ndarray,
    eps: float = 1e-30,
) -> Dict[str, float]:
    """Fit log(y) = slope * log(x) + intercept by OLS over strictly positive finite pairs."""
    xa = np.asarray(x, dtype=np.float64).reshape(-1)
    ya = np.asarray(y, dtype=np.float64).reshape(-1)
    if xa.shape != ya.shape:
        raise ValueError(f"Shape mismatch: {xa.shape} vs {ya.shape}")
    valid = np.isfinite(xa) & np.isfinite(ya) & (xa > eps) & (ya > eps)
    n_valid = int(np.sum(valid))
    if n_valid < 2:
        return {"slope": float("nan"), "intercept": float("nan"), "r2": float("nan"), "n_valid": n_valid}

    lx = np.log(xa[valid])
    ly = np.log(ya[valid])
    lx_c = lx - np.mean(lx)
    ly_c = ly - np.mean(ly)
    var_x = float(np.sum(lx_c * lx_c))
    var_y = float(np.sum(ly_c * ly_c))
    if var_x < 1e-30:
        return {"slope": 0.0, "intercept": float(np.mean(ly)), "r2": 0.0, "n_valid": n_valid}
    cov_xy = float(np.sum(lx_c * ly_c))
    slope = cov_xy / var_x
    intercept = float(np.mean(ly) - slope * np.mean(lx))
    r2 = float((cov_xy * cov_xy) / (var_x * var_y)) if var_y > 1e-30 else 0.0
    return {
        "slope": float(slope),
        "intercept": float(intercept),
        "r2": float(max(0.0, min(1.0, r2))),
        "n_valid": n_valid,
    }


def compute_pi_loc(
    score: np.ndarray,
    dw2: np.ndarray,
    top_frac: float = DEFAULT_TOP_FRAC_PI_LOC,
    eps: float = 1e-30,
) -> Dict[str, float]:
    """Compute Pi_loc = E_{top-8% score}[dw2] / E_{bot-92% score}[dw2] and Spearman(score, dw2)."""
    s = np.asarray(score, dtype=np.float64).reshape(-1)
    d = np.asarray(dw2, dtype=np.float64).reshape(-1)
    if s.shape != d.shape or s.size < 2:
        raise ValueError(f"Expected matching 1D arrays of len >= 2, got {s.shape} and {d.shape}")
    if not (0.0 < top_frac < 1.0):
        raise ValueError(f"top_frac must be in (0, 1), got {top_frac}")

    n = s.size
    k_top = max(1, min(n - 1, int(round(top_frac * n))))
    order = np.argsort(s, kind="mergesort")
    bot_idx = order[: n - k_top]
    top_idx = order[n - k_top :]

    mean_top = float(np.mean(d[top_idx]))
    mean_bot = float(np.mean(d[bot_idx]))
    med_top = float(np.median(d[top_idx]))
    med_bot = float(np.median(d[bot_idx]))

    sp = compute_spearman_safe(s, d)
    return {
        "pi_loc": float(mean_top / max(mean_bot, eps)),
        "pi_loc_median": float(med_top / max(med_bot, eps)),
        "mean_dw2_top8": mean_top,
        "mean_dw2_bot92": mean_bot,
        "median_dw2_top8": med_top,
        "median_dw2_bot92": med_bot,
        "spearman_rho": sp["rho"],
        "spearman_pval": sp["pval"],
        "n_neurons": int(n),
        "n_top": int(k_top),
    }


def compute_top_frac_jaccard(
    score_a: np.ndarray,
    score_b: np.ndarray,
    top_frac: float = DEFAULT_TOP_FRAC_PI_LOC,
) -> float:
    """Jaccard overlap between the top-`top_frac` neuron sets ranked by score_a vs score_b."""
    a = np.asarray(score_a, dtype=np.float64).reshape(-1)
    b = np.asarray(score_b, dtype=np.float64).reshape(-1)
    if a.shape != b.shape or a.size < 2:
        raise ValueError(f"Shape mismatch: {a.shape} vs {b.shape}")
    n = a.size
    k_top = max(1, min(n - 1, int(round(top_frac * n))))
    top_a = set(np.argsort(a, kind="mergesort")[n - k_top :].tolist())
    top_b = set(np.argsort(b, kind="mergesort")[n - k_top :].tolist())
    union = len(top_a | top_b)
    return float(len(top_a & top_b)) / float(union) if union > 0 else 1.0


def compute_activation_stats_fp32(
    act_flat: torch.Tensor,
    top_frac: float = 0.01,
    eps: float = 1e-30,
) -> Dict[str, np.ndarray]:
    """Compute per-neuron F1(top_1pct), E[a_j^2], excess kurtosis, mean, and std in fp32/fp64.

    Args:
        act_flat: [N_tok, d_mlp] activation tensor (e.g., input to down_proj).
    """
    a = act_flat.detach().to(dtype=torch.float32, device="cpu")
    if a.ndim != 2 or a.shape[0] < 2:
        raise ValueError(f"act_flat must be 2D [N_tok>=2, d_mlp], got {tuple(a.shape)}")
    n_tok, d_mlp = a.shape
    abs_a = a.abs()
    a2 = a.pow(2)
    mean_a2_t = a2.mean(dim=0)  # [d_mlp]
    k_top = max(1, int(round(top_frac * n_tok)))
    top_vals, _ = torch.topk(abs_a, k=k_top, dim=0, largest=True, sorted=False)
    f1_top1 = (top_vals.pow(2).mean(dim=0) / mean_a2_t.clamp_min(eps)).numpy().astype(np.float64)

    # Exact centered moments in fp64 for numerical stability on heavy-tailed activations
    a64 = a.numpy().astype(np.float64)
    mean_a = np.mean(a64, axis=0)
    centered = a64 - mean_a[None, :]
    var = np.mean(centered ** 2, axis=0)
    mu4 = np.mean(centered ** 4, axis=0)
    kurtosis = np.where(var > 1e-24, mu4 / np.maximum(var ** 2, 1e-48) - 3.0, 0.0)

    return {
        "f1_top1pct": f1_top1,
        "mean_a2": mean_a2_t.numpy().astype(np.float64),
        "kurtosis": kurtosis.astype(np.float64),
        "mean_a": mean_a.astype(np.float64),
        "std_a": np.sqrt(np.maximum(var, 0.0)).astype(np.float64),
    }


def compute_per_neuron_dw2_fp32(
    w_base: Mapping[int, Mapping[str, torch.Tensor]],
    w_target: Mapping[int, Mapping[str, torch.Tensor]],
) -> Dict[int, Dict[str, np.ndarray]]:
    """Compute per-neuron ||Delta w_j||^2 strictly in fp32 for gate_proj, up_proj, down_proj, and total."""
    out: Dict[int, Dict[str, np.ndarray]] = {}
    for l in sorted(w_base.keys()):
        dg = w_target[l]["gate_proj"].detach().to(torch.float32) - w_base[l]["gate_proj"].detach().to(torch.float32)
        du = w_target[l]["up_proj"].detach().to(torch.float32) - w_base[l]["up_proj"].detach().to(torch.float32)
        dd = w_target[l]["down_proj"].detach().to(torch.float32) - w_base[l]["down_proj"].detach().to(torch.float32)
        dw2_gate = dg.pow(2).sum(dim=1).cpu().numpy().astype(np.float64)
        dw2_up = du.pow(2).sum(dim=1).cpu().numpy().astype(np.float64)
        dw2_down = dd.pow(2).sum(dim=0).cpu().numpy().astype(np.float64)
        out[int(l)] = {
            "dw2_gate": dw2_gate,
            "dw2_up": dw2_up,
            "dw2_down": dw2_down,
            "dw2_total": dw2_gate + dw2_up + dw2_down,
        }
    return out


# ---------------------------------------------------------------------------
# Probe-Layer Empirical Diagonal Fisher + Activation Capture
# ---------------------------------------------------------------------------

def enable_probe_mlp_grads_only(
    model: nn.Module,
    adapter: MLPAdapter,
    probe_layers: Sequence[int],
) -> Dict[int, Dict[str, nn.Parameter]]:
    """Freeze all parameters except (gate_proj, up_proj, down_proj) weights on probe_layers."""
    for p in model.parameters():
        p.requires_grad_(False)

    probe_params: Dict[int, Dict[str, nn.Parameter]] = {}
    for l in probe_layers:
        li = int(l)
        mlp = adapter.layers[li].mlp
        layer_dict: Dict[str, nn.Parameter] = {}
        for proj_name in ("gate_proj", "up_proj", "down_proj"):
            param = getattr(mlp, proj_name).weight
            param.requires_grad_(True)
            layer_dict[proj_name] = param
        probe_params[li] = layer_dict

    n_trainable = sum(1 for p in model.parameters() if p.requires_grad)
    expected = 3 * len(probe_layers)
    if n_trainable != expected:
        raise RuntimeError(
            f"Expected exactly {expected} trainable probe MLP weight tensors, found {n_trainable}"
        )
    return probe_params


def _model_accepts_use_cache(model: nn.Module) -> bool:
    try:
        sig = inspect.signature(model.forward)
        return "use_cache" in sig.parameters or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        )
    except (TypeError, ValueError):
        return False


def compute_empirical_fisher_and_activations_fp32(
    model: nn.Module,
    adapter: MLPAdapter,
    input_ids: torch.Tensor,
    probe_layers: Sequence[int],
    device: torch.device,
    micro_batch_size: int = 1,
) -> Tuple[Dict[int, Dict[str, np.ndarray]], Dict[int, Dict[str, np.ndarray]], Dict[str, float]]:
    """Run micro-batch backward passes of exact fp32 next-token CE loss to accumulate
    per-neuron diagonal empirical Fisher F_jj(theta_0) AND capture MLP activations on
    the exact same sequences.

    Per-neuron empirical Fisher:
      F_jj_gate  = mean_b ||grad_gate[j, :]||_2^2
      F_jj_up    = mean_b ||grad_up[j, :]||_2^2
      F_jj_down  = mean_b ||grad_down[:, j]||_2^2
      F_jj_total = F_jj_gate + F_jj_up + F_jj_down

    Returns:
      (fisher_by_layer, act_stats_by_layer, loss_meta)
    """
    if input_ids.ndim != 2 or input_ids.shape[1] < 2:
        raise ValueError(f"input_ids must be 2D [N_seqs, seq_len>=2], got {tuple(input_ids.shape)}")
    if micro_batch_size < 1:
        raise ValueError(f"micro_batch_size must be >= 1, got {micro_batch_size}")

    layers = [int(l) for l in probe_layers]
    model.eval()
    probe_params = enable_probe_mlp_grads_only(model, adapter, layers)
    d_mlp = adapter.d_mlp

    acc_gate = {l: np.zeros(d_mlp, dtype=np.float64) for l in layers}
    acc_up = {l: np.zeros(d_mlp, dtype=np.float64) for l in layers}
    acc_down = {l: np.zeros(d_mlp, dtype=np.float64) for l in layers}
    captured_acts: Dict[int, List[torch.Tensor]] = {l: [] for l in layers}

    # Register forward pre-hooks on down_proj to capture exact SwiGLU activations a = silu(g)*u
    handles: List[Any] = []
    for l in layers:
        down_mod = adapter._down_proj_module(l)

        def _make_capture_hook(layer_idx: int):
            def _hook(_mod, args):
                # Capture positions [:, :-1, :] matching exact tokens entering next-token CE loss
                a_step = args[0][:, :-1, :].detach().to(device="cpu", dtype=torch.float32)
                captured_acts[layer_idx].append(a_step.reshape(-1, d_mlp))
                return None

            return _hook

        handles.append(down_mod.register_forward_pre_hook(_make_capture_hook(l)))

    accepts_use_cache = _model_accepts_use_cache(model)
    n_seqs = int(input_ids.shape[0])
    n_batches = 0
    loss_sum = 0.0
    total_pred_tokens = 0

    try:
        for start in range(0, n_seqs, micro_batch_size):
            batch = input_ids[start : start + micro_batch_size].to(device)
            # Clear probe gradients before forward/backward
            for l in layers:
                for p in probe_params[l].values():
                    p.grad = None

            with torch.enable_grad():
                if accepts_use_cache:
                    out = model(input_ids=batch, use_cache=False)
                else:
                    out = model(input_ids=batch)
                logits_fp32 = out.logits[:, :-1, :].to(torch.float32)
                targets = batch[:, 1:]
                loss = F.cross_entropy(
                    logits_fp32.reshape(-1, logits_fp32.shape[-1]),
                    targets.reshape(-1),
                    reduction="mean",
                )
                loss.backward()

            loss_val = float(loss.detach().item())
            batch_pred_toks = int(targets.numel())
            loss_sum += loss_val * batch_pred_toks
            total_pred_tokens += batch_pred_toks
            n_batches += 1

            for l in layers:
                g_gate = probe_params[l]["gate_proj"].grad
                g_up = probe_params[l]["up_proj"].grad
                g_down = probe_params[l]["down_proj"].grad
                if g_gate is None or g_up is None or g_down is None:
                    raise RuntimeError(f"Missing gradient on probe layer {l}")

                g_gate_32 = g_gate.detach().to(torch.float32)
                g_up_32 = g_up.detach().to(torch.float32)
                g_down_32 = g_down.detach().to(torch.float32)

                acc_gate[l] += g_gate_32.pow(2).sum(dim=1).cpu().numpy().astype(np.float64)
                acc_up[l] += g_up_32.pow(2).sum(dim=1).cpu().numpy().astype(np.float64)
                acc_down[l] += g_down_32.pow(2).sum(dim=0).cpu().numpy().astype(np.float64)

                # Free grad buffers immediately
                probe_params[l]["gate_proj"].grad = None
                probe_params[l]["up_proj"].grad = None
                probe_params[l]["down_proj"].grad = None

            if n_batches % 16 == 0 or start + micro_batch_size >= n_seqs:
                _log(
                    f"Empirical Fisher progress: {min(start + micro_batch_size, n_seqs)}/{n_seqs} seqs "
                    f"(mean CE = {loss_sum / max(total_pred_tokens, 1):.4f})"
                )
    finally:
        for h in handles:
            h.remove()
        for p in model.parameters():
            p.requires_grad_(False)
            p.grad = None

    fisher_by_layer: Dict[int, Dict[str, np.ndarray]] = {}
    act_stats_by_layer: Dict[int, Dict[str, np.ndarray]] = {}
    denom = float(max(n_batches, 1))
    for l in layers:
        f_gate = acc_gate[l] / denom
        f_up = acc_up[l] / denom
        f_down = acc_down[l] / denom
        fisher_by_layer[l] = {
            "F_jj_gate": f_gate,
            "F_jj_up": f_up,
            "F_jj_down": f_down,
            "F_jj_total": f_gate + f_up + f_down,
        }
        act_flat = torch.cat(captured_acts[l], dim=0)
        act_stats_by_layer[l] = compute_activation_stats_fp32(act_flat, top_frac=0.01)
        captured_acts[l].clear()

    loss_meta = {
        "n_seqs": n_seqs,
        "seq_len": int(input_ids.shape[1]),
        "micro_batch_size": int(micro_batch_size),
        "n_micro_batches": int(n_batches),
        "total_pred_tokens": int(total_pred_tokens),
        "mean_ce_loss": float(loss_sum / max(total_pred_tokens, 1)),
    }
    return fisher_by_layer, act_stats_by_layer, loss_meta


# ---------------------------------------------------------------------------
# Summary & Reporting (Pure CPU)
# ---------------------------------------------------------------------------

def _summarize_single_pool(
    fisher: Mapping[str, np.ndarray],
    act_stats: Mapping[str, np.ndarray],
    dw2_by_transition: Mapping[str, Mapping[str, np.ndarray]],
    top_frac: float = DEFAULT_TOP_FRAC_PI_LOC,
) -> Dict[str, Any]:
    f_tot = np.asarray(fisher["F_jj_total"], dtype=np.float64)
    f_gate = np.asarray(fisher["F_jj_gate"], dtype=np.float64)
    f_up = np.asarray(fisher["F_jj_up"], dtype=np.float64)
    f_down = np.asarray(fisher["F_jj_down"], dtype=np.float64)

    f1 = np.asarray(act_stats["f1_top1pct"], dtype=np.float64)
    mean_a2 = np.asarray(act_stats["mean_a2"], dtype=np.float64)
    kurt = np.asarray(act_stats["kurtosis"], dtype=np.float64)

    tot_sum = float(np.sum(f_tot))
    fisher_summary = {
        "n_neurons": int(f_tot.size),
        "mean_F_jj_total": float(np.mean(f_tot)),
        "median_F_jj_total": float(np.median(f_tot)),
        "p92_F_jj_total": float(np.quantile(f_tot, 1.0 - top_frac)),
        "p99_F_jj_total": float(np.quantile(f_tot, 0.99)),
        "gate_share": float(np.sum(f_gate) / max(tot_sum, 1e-30)),
        "up_share": float(np.sum(f_up) / max(tot_sum, 1e-30)),
        "down_share": float(np.sum(f_down) / max(tot_sum, 1e-30)),
        "top8_fisher_vs_f1_jaccard": compute_top_frac_jaccard(f_tot, f1, top_frac=top_frac),
        "top8_fisher_vs_mean_a2_jaccard": compute_top_frac_jaccard(f_tot, mean_a2, top_frac=top_frac),
    }

    fisher_vs_activations = {
        "spearman_F_total_vs_F1_top1": compute_spearman_safe(f_tot, f1),
        "spearman_F_total_vs_mean_a2": compute_spearman_safe(f_tot, mean_a2),
        "spearman_F_total_vs_kurtosis": compute_spearman_safe(f_tot, kurt),
        "loglog_F_total_vs_F1_top1": compute_log_log_fit(f1, f_tot),
        "loglog_F_total_vs_mean_a2": compute_log_log_fit(mean_a2, f_tot),
        "loglog_F_total_vs_kurtosis": compute_log_log_fit(kurt, f_tot),
        "components": {
            "spearman_F_gate_vs_F1_top1": compute_spearman_safe(f_gate, f1),
            "spearman_F_up_vs_F1_top1": compute_spearman_safe(f_up, f1),
            "spearman_F_down_vs_F1_top1": compute_spearman_safe(f_down, f1),
            "spearman_F_gate_vs_mean_a2": compute_spearman_safe(f_gate, mean_a2),
            "spearman_F_up_vs_mean_a2": compute_spearman_safe(f_up, mean_a2),
            "spearman_F_down_vs_mean_a2": compute_spearman_safe(f_down, mean_a2),
        },
    }

    transitions_out: Dict[str, Any] = {}
    for t_name, dw2 in dw2_by_transition.items():
        dw2_tot = np.asarray(dw2["dw2_total"], dtype=np.float64)
        dw2_gate = np.asarray(dw2["dw2_gate"], dtype=np.float64)
        dw2_up = np.asarray(dw2["dw2_up"], dtype=np.float64)
        dw2_down = np.asarray(dw2["dw2_down"], dtype=np.float64)

        pi_fisher = compute_pi_loc(f_tot, dw2_tot, top_frac=top_frac)
        pi_f1 = compute_pi_loc(f1, dw2_tot, top_frac=top_frac)
        pi_mean_a2 = compute_pi_loc(mean_a2, dw2_tot, top_frac=top_frac)
        pi_kurt = compute_pi_loc(kurt, dw2_tot, top_frac=top_frac)

        transitions_out[t_name] = {
            "mean_dw2_total": float(np.mean(dw2_tot)),
            "median_dw2_total": float(np.median(dw2_tot)),
            "spearman_F_total_vs_dw2_total": compute_spearman_safe(f_tot, dw2_tot),
            "loglog_dw2_total_vs_F_total": compute_log_log_fit(f_tot, dw2_tot),
            "spearman_F1_top1_vs_dw2_total": compute_spearman_safe(f1, dw2_tot),
            "spearman_mean_a2_vs_dw2_total": compute_spearman_safe(mean_a2, dw2_tot),
            "spearman_kurtosis_vs_dw2_total": compute_spearman_safe(kurt, dw2_tot),
            "pi_loc_fisher": pi_fisher["pi_loc"],
            "pi_loc_f1": pi_f1["pi_loc"],
            "pi_loc_mean_a2": pi_mean_a2["pi_loc"],
            "pi_loc_kurtosis": pi_kurt["pi_loc"],
            "pi_loc_fisher_detail": pi_fisher,
            "pi_loc_f1_detail": pi_f1,
            "pi_loc_mean_a2_detail": pi_mean_a2,
            "pi_loc_kurtosis_detail": pi_kurt,
            "components": {
                "spearman_F_gate_vs_dw2_gate": compute_spearman_safe(f_gate, dw2_gate),
                "spearman_F_up_vs_dw2_up": compute_spearman_safe(f_up, dw2_up),
                "spearman_F_down_vs_dw2_down": compute_spearman_safe(f_down, dw2_down),
                "pi_loc_fisher_gate": compute_pi_loc(f_gate, dw2_gate, top_frac=top_frac)["pi_loc"],
                "pi_loc_fisher_up": compute_pi_loc(f_up, dw2_up, top_frac=top_frac)["pi_loc"],
                "pi_loc_fisher_down": compute_pi_loc(f_down, dw2_down, top_frac=top_frac)["pi_loc"],
            },
        }

    return {
        "fisher_summary": fisher_summary,
        "fisher_vs_activations": fisher_vs_activations,
        "transitions": transitions_out,
    }


def summarize_c4_results(
    fisher_by_layer: Mapping[int, Mapping[str, np.ndarray]],
    act_stats_by_layer: Mapping[int, Mapping[str, np.ndarray]],
    dw2_by_transition_and_layer: Mapping[str, Mapping[int, Mapping[str, np.ndarray]]],
    top_frac: float = DEFAULT_TOP_FRAC_PI_LOC,
) -> Dict[str, Any]:
    """Build per-layer and pooled summaries for C4 empirical diagonal Fisher check."""
    layers = sorted(int(l) for l in fisher_by_layer.keys())
    per_layer: Dict[str, Any] = {}
    for l in layers:
        dw2_l = {t: dw2_by_transition_and_layer[t][l] for t in dw2_by_transition_and_layer}
        per_layer[str(l)] = _summarize_single_pool(
            fisher=fisher_by_layer[l],
            act_stats=act_stats_by_layer[l],
            dw2_by_transition=dw2_l,
            top_frac=top_frac,
        )

    # Pooled across all probe layers
    pooled_fisher = {
        k: np.concatenate([fisher_by_layer[l][k] for l in layers], axis=0)
        for k in ("F_jj_gate", "F_jj_up", "F_jj_down", "F_jj_total")
    }
    pooled_acts = {
        k: np.concatenate([act_stats_by_layer[l][k] for l in layers], axis=0)
        for k in ("f1_top1pct", "mean_a2", "kurtosis", "mean_a", "std_a")
    }
    pooled_dw2 = {
        t: {
            k: np.concatenate([dw2_by_transition_and_layer[t][l][k] for l in layers], axis=0)
            for k in ("dw2_gate", "dw2_up", "dw2_down", "dw2_total")
        }
        for t in dw2_by_transition_and_layer
    }
    pooled = _summarize_single_pool(
        fisher=pooled_fisher,
        act_stats=pooled_acts,
        dw2_by_transition=pooled_dw2,
        top_frac=top_frac,
    )

    # Layer-mean macro summary (immune to inter-layer scale shifts)
    macro_means: Dict[str, Any] = {
        "mean_spearman_F_total_vs_F1_top1": float(
            np.mean([per_layer[str(l)]["fisher_vs_activations"]["spearman_F_total_vs_F1_top1"]["rho"] for l in layers])
        ),
        "mean_spearman_F_total_vs_mean_a2": float(
            np.mean([per_layer[str(l)]["fisher_vs_activations"]["spearman_F_total_vs_mean_a2"]["rho"] for l in layers])
        ),
        "mean_spearman_F_total_vs_kurtosis": float(
            np.mean([per_layer[str(l)]["fisher_vs_activations"]["spearman_F_total_vs_kurtosis"]["rho"] for l in layers])
        ),
        "mean_loglog_slope_F_total_vs_F1_top1": float(
            np.nanmean([per_layer[str(l)]["fisher_vs_activations"]["loglog_F_total_vs_F1_top1"]["slope"] for l in layers])
        ),
        "mean_loglog_slope_F_total_vs_mean_a2": float(
            np.nanmean([per_layer[str(l)]["fisher_vs_activations"]["loglog_F_total_vs_mean_a2"]["slope"] for l in layers])
        ),
        "transitions": {},
    }
    for t_name in dw2_by_transition_and_layer:
        macro_means["transitions"][t_name] = {
            "mean_spearman_F_total_vs_dw2_total": float(
                np.mean([per_layer[str(l)]["transitions"][t_name]["spearman_F_total_vs_dw2_total"]["rho"] for l in layers])
            ),
            "mean_loglog_slope_dw2_vs_F_total": float(
                np.nanmean([per_layer[str(l)]["transitions"][t_name]["loglog_dw2_total_vs_F_total"]["slope"] for l in layers])
            ),
            "mean_pi_loc_fisher": float(
                np.mean([per_layer[str(l)]["transitions"][t_name]["pi_loc_fisher"] for l in layers])
            ),
            "mean_pi_loc_f1": float(
                np.mean([per_layer[str(l)]["transitions"][t_name]["pi_loc_f1"] for l in layers])
            ),
            "mean_pi_loc_mean_a2": float(
                np.mean([per_layer[str(l)]["transitions"][t_name]["pi_loc_mean_a2"] for l in layers])
            ),
        }

    return {
        "per_layer": per_layer,
        "pooled": pooled,
        "layer_macro_means": macro_means,
    }


# ---------------------------------------------------------------------------
# End-to-End GPU Runner
# ---------------------------------------------------------------------------

def run_c4_empirical_fisher(
    out_dir: Path,
    n_seqs: int = 128,
    seq_len: int = DEFAULT_SEQ_LEN,
    micro_batch_size: int = 1,
    probe_layers: Sequence[int] = DEFAULT_PROBE_LAYERS,
    seed: int = 42,
    evict_cache: bool = True,
) -> Path:
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "v5_1_c4_empirical_fisher.json"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    layers = [int(l) for l in probe_layers]

    _log(
        f"Starting V5.1 Control C4: n_seqs={n_seqs}, seq_len={seq_len}, "
        f"micro_batch_size={micro_batch_size}, probe_layers={layers}, device={device}, dtype={dtype}"
    )

    # 1. Load Base model, tokenize WikiText-103, compute empirical Fisher & activations, extract W_base
    model_base, tokenizer = load_hf_model_and_tokenizer(BASE_MODEL_REPO, BASE_MODEL_REV, device, dtype)
    adapter_base = MLPAdapter.from_model(model_base)
    input_ids = load_wikitext103_tokens(tokenizer, n_docs=n_seqs, seq_len=seq_len, seed=seed)

    fisher_by_layer, act_stats_by_layer, loss_meta = compute_empirical_fisher_and_activations_fp32(
        model=model_base,
        adapter=adapter_base,
        input_ids=input_ids,
        probe_layers=layers,
        device=device,
        micro_batch_size=micro_batch_size,
    )
    w_base = extract_mlp_weights_cpu(adapter_base, layers, dtype=torch.float32)
    release_model(model_base)
    if evict_cache:
        evict_hf_repo_cache(BASE_MODEL_REPO)

    # 2. Extract ||Delta w_j||^2 for Base -> Think-SFT and Base -> RL-Zero-Math (evicting HF cache after each)
    targets = [
        ("base_to_think_sft", SFT_MODEL_REPO, SFT_MODEL_REV),
        ("base_to_rl_zero_math", RL_ZERO_MODEL_REPO, RL_ZERO_MODEL_REV),
    ]
    dw2_by_transition: Dict[str, Dict[int, Dict[str, np.ndarray]]] = {}
    for t_name, repo_id, rev in targets:
        _log(f"Extracting probe MLP weights for {t_name} ({repo_id} @ {rev})...")
        # Load directly onto CPU in bf16/fp32 to save GPU transfer overhead, then diff in fp32
        model_tgt, _ = load_hf_model_and_tokenizer(repo_id, rev, torch.device("cpu"), dtype)
        adapter_tgt = MLPAdapter.from_model(model_tgt)
        w_tgt = extract_mlp_weights_cpu(adapter_tgt, layers, dtype=torch.float32)
        dw2_by_transition[t_name] = compute_per_neuron_dw2_fp32(w_base, w_tgt)
        del w_tgt
        release_model(model_tgt)
        if evict_cache:
            evict_hf_repo_cache(repo_id)

    # 3. Summarize all C4 correlations, log-log slopes, and Pi_loc_fisher vs Pi_loc_f1
    summary = summarize_c4_results(
        fisher_by_layer=fisher_by_layer,
        act_stats_by_layer=act_stats_by_layer,
        dw2_by_transition_and_layer=dw2_by_transition,
        top_frac=DEFAULT_TOP_FRAC_PI_LOC,
    )

    payload: Dict[str, Any] = {
        "control": "V5.1_C4_empirical_diagonal_fisher",
        "models": {
            "base": {"repo_id": BASE_MODEL_REPO, "revision": BASE_MODEL_REV},
            "think_sft": {"repo_id": SFT_MODEL_REPO, "revision": SFT_MODEL_REV},
            "rl_zero_math": {"repo_id": RL_ZERO_MODEL_REPO, "revision": RL_ZERO_MODEL_REV},
        },
        "config": {
            "probe_layers": layers,
            "n_seqs": int(n_seqs),
            "seq_len": int(seq_len),
            "micro_batch_size": int(micro_batch_size),
            "seed": int(seed),
            "top_frac_pi_loc": float(DEFAULT_TOP_FRAC_PI_LOC),
            "dtype": str(dtype),
            "device": str(device),
        },
        "loss_meta": loss_meta,
        "elapsed_sec": float(time.time() - t0),
        **summary,
    }
    atomic_write_json(out_path, payload)
    _log(f"Saved C4 results atomically to {out_path} ({payload['elapsed_sec']:.1f}s)")

    # Concise terminal readout
    mm = summary["layer_macro_means"]
    _log(
        "Layer-mean Fisher vs Activations: "
        f"Spearman(F, F1)={mm['mean_spearman_F_total_vs_F1_top1']:+.4f} "
        f"(log-log slope={mm['mean_loglog_slope_F_total_vs_F1_top1']:+.3f}), "
        f"Spearman(F, E[a^2])={mm['mean_spearman_F_total_vs_mean_a2']:+.4f} "
        f"(log-log slope={mm['mean_loglog_slope_F_total_vs_mean_a2']:+.3f}), "
        f"Spearman(F, kurt)={mm['mean_spearman_F_total_vs_kurtosis']:+.4f}"
    )
    for t_name, tm in mm["transitions"].items():
        _log(
            f"Layer-mean {t_name}: "
            f"Spearman(F, ||dw||^2)={tm['mean_spearman_F_total_vs_dw2_total']:+.4f} "
            f"(log-log slope={tm['mean_loglog_slope_dw2_vs_F_total']:+.3f}), "
            f"Pi_loc_fisher={tm['mean_pi_loc_fisher']:.4f} vs Pi_loc_f1={tm['mean_pi_loc_f1']:.4f}"
        )
    return out_path


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="V5.1 Control C4: Empirical Diagonal Fisher Check on OLMo-3-7B")
    p.add_argument(
        "--out_dir",
        type=str,
        default="studies/clean_neuron_evolution/results/v5_1",
        help="Output directory for v5_1_c4_empirical_fisher.json",
    )
    p.add_argument("--n_seqs", type=int, default=128, help="Number of unpadded WikiText-103 sequences (16 in --smoke)")
    p.add_argument("--seq_len", type=int, default=DEFAULT_SEQ_LEN, help="Sequence length per chunk")
    p.add_argument("--micro_batch_size", type=int, default=1, help="Micro-batch size for empirical Fisher backward pass")
    p.add_argument(
        "--probe_layers",
        type=str,
        default="4,12,20,28",
        help="Comma-separated probe layer indices",
    )
    p.add_argument("--seed", type=int, default=42, help="Random seed for WikiText-103 document order")
    p.add_argument("--smoke", action="store_true", help="Smoke mode: overrides n_seqs to 16")
    p.add_argument("--no_evict_cache", action="store_true", help="Skip HF cache eviction between 7B models")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    n_seqs = 16 if args.smoke else int(args.n_seqs)
    probe_layers = [int(x.strip()) for x in args.probe_layers.split(",") if x.strip()]
    run_c4_empirical_fisher(
        out_dir=Path(args.out_dir),
        n_seqs=n_seqs,
        seq_len=int(args.seq_len),
        micro_batch_size=int(args.micro_batch_size),
        probe_layers=probe_layers,
        seed=int(args.seed),
        evict_cache=not args.no_evict_cache,
    )


if __name__ == "__main__":
    main()
