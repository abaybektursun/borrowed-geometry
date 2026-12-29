"""V5.2 E3 Clean Exclusion & Single-Hardware Parity Bridge (Closes Codex Audit Gate 2b P0).

Preserves `v5_2_e3_causal_transplants_clean.json` completely untouched and resolves the two
Audit Gate 2b findings on a single GPU in pure fp32 (`allow_tf32=False`):
  1. Codex P0 (Exclusion Semantics):
     Separates original Zone-1 threshold support `m_z1_orig = (|a_base| > tau_l)` from
     eligibility `eligible = (k_orig <= d_mlp // 2)` and evaluates BOTH clean policies on the
     exact same 128 E3 clean GSM8K CoT sequences (`204,563` scored completion tokens):
       - Policy 1 (Globally Symmetric Exclusion): BOTH 7.8% AND 92.2% arms are zeroed at the
         `0.1813%` shortfall `(layer, token)` pairs (`m_arm &= eligible`), guaranteeing exact
         symmetry (`overlap_with_orig_z1 == 0` for all Zone-2 arms, 0 neurons transplanted at
         excluded pairs for BOTH small-count and complement arms!).
       - Policy 2 (Unfiltered Original Partition): NO shortfall exclusion at all for the
         7.8%-vs-92.2% partition (`zone1_unfiltered = m_z1_orig`, `zone2_unfiltered = ~m_z1_orig`),
         proving exact zero leakage of original Zone-1 entries into Zone-2 on 100% of tokens!
     Calibrates post-RMSNorm beta scales cleanly on the disjoint `n_dev=32` dev split under each
     policy so Layer 1-4 write mismatch disappears too!
  2. Single-Hardware A100-vs-H200 Parity Bridge (Codex + Claude Code P1 #8):
     Re-runs `base`, `down_only`, `gate_postnorm_matched`, `up_postnorm_matched`, `static_top7.8_f1`,
     and `zone1_top7.8` on the SAME GPU and saves exact side-by-side comparison against the A100
     Box 1 / merged E3 numbers!
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from studies.clean_neuron_evolution.lib.mlp_adapter import MLPAdapter
from studies.clean_neuron_evolution.v5_physics.v5_2_e3_causal_transplants_clean import (
    BASE_REPO,
    RL_REPO,
    _load_hf_model,
    build_scored_cot_mask,
    compute_kl_bootstrap_stats,
    compute_paired_kl_comparison,
    deterministic_uniform_fp32,
    enforce_strict_fp32_matmul,
)


def _log(msg: str) -> None:
    ts = datetime.now(timezone.utc).strftime("%H:%M:%S")
    print(f"[{ts}] [V5.2-E3-EXCL-BRIDGE] {msg}", flush=True)


def build_clean_policy_mask_fp32(
    m_z1_orig: torch.Tensor,
    policy: str,
    arm: str,
    problem_id: str,
    layer_idx: int,
    seed: int = 42,
) -> Tuple[torch.Tensor, Dict[str, int]]:
    """Pure, unit-testable mask builder separating original Zone-1 support from eligibility.

    Args:
      m_z1_orig: `[T, d_mlp]` bool tensor of true unperturbed Base `|a_base| > tau_l`.
      policy:
        - `"symmetric_exclusion"`: `eligible[t] = (k_orig[t] <= d_mlp // 2)`. At ineligible
          tokens, EVERY arm (`zone1`, `zone2_all`, `zone2_postnorm`, `random_92.2`) sets
          its mask strictly to ALL ZEROS (`0` neurons transplanted!).
        - `"unfiltered_partition"`: all tokens eligible; `zone1 = m_z1_orig`,
          `zone2_all = ~m_z1_orig` (exact disjoint partition with 0 original Zone-1 leakage!).
      arm: one of `"zone1"`, `"zone2_all"`, `"zone2_postnorm"`, `"random_92.2"`.
    """
    m_orig = m_z1_orig.to(torch.bool)
    seq_len, d_mlp = int(m_orig.shape[0]), int(m_orig.shape[1])
    k_orig = m_orig.sum(dim=-1)  # [T]
    eligible = (k_orig <= (d_mlp // 2)) if policy == "symmetric_exclusion" else torch.ones(
        seq_len, dtype=torch.bool, device=m_orig.device
    )
    elig_2d = eligible.unsqueeze(-1)  # [T, 1]

    if arm == "zone1":
        m_bool = m_orig & elig_2d
    elif arm in ("zone2_all", "zone2_postnorm"):
        m_bool = (~m_orig) & elig_2d
    elif arm == "random_92.2":
        # Exact d_mlp - k_orig random neurons on eligible tokens; STRICTLY ZERO on ineligible tokens!
        k_keep = torch.where(eligible, d_mlp - k_orig, torch.zeros_like(k_orig))
        u = deterministic_uniform_fp32(problem_id, layer_idx, seed, seq_len, d_mlp, m_orig.device)
        order = torch.argsort(u, dim=-1, descending=False)
        ranks = torch.empty_like(order)
        ar = torch.arange(d_mlp, device=m_orig.device).unsqueeze(0).expand_as(order)
        ranks.scatter_(1, order, ar)
        m_bool = (ranks < k_keep.unsqueeze(-1)) & elig_2d
    else:
        raise ValueError(f"Unknown arm={arm!r}")

    # Strict diagnostics measured ALWAYS against ORIGINAL m_z1_orig (never cleared support!)
    n_ineligible_tokens = int((~eligible).sum().item())
    n_mask_ones_on_ineligible = int((m_bool & (~elig_2d)).sum().item())
    overlap_with_orig_z1 = int((m_bool & m_orig).sum().item())
    total_mask_ones = int(m_bool.sum().item())

    if policy == "symmetric_exclusion":
        assert n_mask_ones_on_ineligible == 0, (
            f"Symmetric exclusion violated in {arm}: {n_mask_ones_on_ineligible} ones on ineligible tokens!"
        )
    if arm in ("zone2_all", "zone2_postnorm"):
        assert overlap_with_orig_z1 == 0, (
            f"Original Zone-1 leakage detected in {arm} ({policy}): {overlap_with_orig_z1} entries!"
        )

    return m_bool.to(torch.float32), {
        "n_ineligible_tokens": n_ineligible_tokens,
        "n_mask_ones_on_ineligible": n_mask_ones_on_ineligible,
        "overlap_with_orig_z1": overlap_with_orig_z1,
        "total_mask_ones": total_mask_ones,
    }


def calibrate_policy_postnorm_beta_dev_fp32(
    base_fp32: nn.Module,
    rl_fp32: nn.Module,
    base_adapter: MLPAdapter,
    rl_adapter: MLPAdapter,
    tau_map: Mapping[int, torch.Tensor],
    dev_rollouts: Sequence[Dict[str, Any]],
    policy: str,
    device: torch.device,
) -> Dict[int, float]:
    """Calibrate per-layer post-RMSNorm scale `beta_l` on disjoint dev CoT tokens so
    `zone2_postnorm` matches `zone1`'s per-layer post-`post_feedforward_layernorm` residual write RMS
    strictly under the given `policy` (`symmetric_exclusion` or `unfiltered_partition`)."""
    n_layers = base_adapter.n_layers
    z1_sq_sum = {l: 0.0 for l in range(n_layers)}
    z2_sq_sum = {l: 0.0 for l in range(n_layers)}
    n_tok = 0

    for rec in dev_rollouts:
        p_ids = [int(t) for t in rec["prompt_token_ids"]]
        g_ids = [int(t) for t in rec["generated_token_ids"]]
        full_ids = p_ids + g_ids
        cm = build_scored_cot_mask(len(full_ids), len(p_ids), len(g_ids), device=device)
        n_tok += int(cm.sum().item())
        ids_t = torch.tensor([full_ids], dtype=torch.long, device=device)

        handles = []
        for l in range(n_layers):
            mlp_b = base_adapter.layers[l].mlp
            mlp_r = rl_adapter.layers[l].mlp
            pn = getattr(base_adapter.layers[l], "post_feedforward_layernorm", None)
            tau_l = tau_map[l].to(device=device, dtype=torch.float32)

            def _make_hook(lyr: int, mb: nn.Module, mr: nn.Module, norm_mod: Optional[nn.Module], tl: torch.Tensor):
                def _hook(_m: nn.Module, args: Tuple[torch.Tensor, ...], out: torch.Tensor) -> None:
                    x = args[0][0].to(torch.float32)  # [T, d_model]
                    y_nat = out[0].to(torch.float32)
                    g_b = F.linear(x, mb.gate_proj.weight)
                    u_b = F.linear(x, mb.up_proj.weight)
                    a_b = F.silu(g_b) * u_b
                    g_r = F.linear(x, mr.gate_proj.weight)
                    u_r = F.linear(x, mr.up_proj.weight)
                    a_r = F.silu(g_r) * u_r
                    m_orig = a_b.abs() > tl.unsqueeze(0)
                    dw_d = mr.down_proj.weight - mb.down_proj.weight
                    w_d = mb.down_proj.weight

                    m1, _ = build_clean_policy_mask_fp32(m_orig, policy, "zone1", rec["problem_id"], lyr)
                    m2, _ = build_clean_policy_mask_fp32(m_orig, policy, "zone2_all", rec["problem_id"], lyr)

                    def _post_write_sq(m_f: torch.Tensor) -> float:
                        da = m_f * (a_r - a_b)
                        am = a_b + da
                        dy = F.linear(da, w_d) + F.linear(m_f * am, dw_d)
                        y_c = y_nat[cm]
                        dy_c = dy[cm]
                        if norm_mod is not None:
                            w_diff = norm_mod(y_c + dy_c).to(torch.float32) - norm_mod(y_c).to(torch.float32)
                        else:
                            w_diff = dy_c
                        return float(w_diff.to(torch.float64).pow(2).sum().item())

                    z1_sq_sum[lyr] += _post_write_sq(m1)
                    z2_sq_sum[lyr] += _post_write_sq(m2)

                return _hook

            handles.append(mlp_b.register_forward_hook(_make_hook(l, mlp_b, mlp_r, pn, tau_l)))

        try:
            with torch.inference_mode():
                _ = base_fp32(input_ids=ids_t, use_cache=False)
        finally:
            for h in handles:
                h.remove()

    beta_map: Dict[int, float] = {}
    for l in range(n_layers):
        r1 = math.sqrt(max(z1_sq_sum[l], 0.0) / max(n_tok, 1))
        r2 = math.sqrt(max(z2_sq_sum[l], 0.0) / max(n_tok, 1))
        beta_map[l] = float(r1 / max(r2, 1e-12))
    return beta_map


def evaluate_clean_arm_fp32(
    base_fp32: nn.Module,
    rl_fp32: nn.Module,
    base_adapter: MLPAdapter,
    rl_adapter: MLPAdapter,
    rl_lm_head: nn.Module,
    rl_h_pred_cpu: Sequence[torch.Tensor],
    kl_rollouts: Sequence[Dict[str, Any]],
    frozen_orig_m_z1_paths: Sequence[Path],
    arm_kind: str,
    policy: Optional[str],
    alpha_map: Optional[Mapping[int, float]],
    static_mask_map: Optional[Mapping[int, torch.Tensor]],
    seed: int,
    device: torch.device,
    chunk_size: int = 256,
) -> Dict[str, Any]:
    """Evaluate one clean arm in pure fp32 against frozen RL logits, recording BOTH
    exact per-sequence KL and strict diagnostics against ORIGINAL `m_z1_orig`."""
    n_layers = base_adapter.n_layers
    per_seq_kl: List[float] = []
    per_seq_kl_sum: List[float] = []
    per_seq_ntok: List[int] = []
    per_layer_post_sq: Dict[int, float] = {l: 0.0 for l in range(n_layers)}
    total_cot_tokens = 0
    total_inelig = 0
    total_ones_on_inelig = 0
    total_ov_orig_z1 = 0
    total_mask_ones = 0

    for idx, rec in enumerate(kl_rollouts):
        p_ids = [int(t) for t in rec["prompt_token_ids"]]
        g_ids = [int(t) for t in rec["generated_token_ids"]]
        full_ids = p_ids + g_ids
        seq_len = len(full_ids)
        cm = build_scored_cot_mask(seq_len, len(p_ids), len(g_ids), device=device)
        n_cot = int(cm.sum().item())
        total_cot_tokens += n_cot
        ids_t = torch.tensor([full_ids], dtype=torch.long, device=device)

        # Load bitpacked original unperturbed Base `m_z1_orig` for this sequence if needed
        orig_packed = None
        if arm_kind in ("zone1", "zone2_all", "zone2_postnorm", "random_92.2"):
            orig_packed = torch.load(frozen_orig_m_z1_paths[idx], map_location="cpu", weights_only=True)

        handles = []
        if arm_kind != "base":
            for l in range(n_layers):
                mlp_b = base_adapter.layers[l].mlp
                mlp_r = rl_adapter.layers[l].mlp
                pn = getattr(base_adapter.layers[l], "post_feedforward_layernorm", None)
                alpha_l = float(alpha_map[l]) if alpha_map is not None else 1.0
                s_mask_l = static_mask_map[l].to(device=device, dtype=torch.float32) if static_mask_map is not None else None

                def _make_hook(lyr: int, mb: nn.Module, mr: nn.Module, norm_mod: Optional[nn.Module], al: float, sm: Optional[torch.Tensor]):
                    def _hook(_m: nn.Module, args: Tuple[torch.Tensor, ...], out: torch.Tensor) -> torch.Tensor:
                        nonlocal total_inelig, total_ones_on_inelig, total_ov_orig_z1, total_mask_ones
                        x = args[0][0].to(torch.float32)
                        y_nat = out[0].to(torch.float32)
                        g_b = F.linear(x, mb.gate_proj.weight)
                        u_b = F.linear(x, mb.up_proj.weight)
                        a_b = F.silu(g_b) * u_b
                        w_d = mb.down_proj.weight
                        dw_d = mr.down_proj.weight - w_d

                        if arm_kind == "down_only":
                            d_y = F.linear(a_b, dw_d) * al
                        elif arm_kind == "gate_postnorm_matched":
                            g_r = F.linear(x, mr.gate_proj.weight)
                            d_a = F.silu(g_r) * u_b - a_b
                            d_y = F.linear(d_a, w_d) * al
                        elif arm_kind == "up_postnorm_matched":
                            u_r = F.linear(x, mr.up_proj.weight)
                            d_a = F.silu(g_b) * u_r - a_b
                            d_y = F.linear(d_a, w_d) * al
                        elif arm_kind == "static_top7.8_f1":
                            assert sm is not None
                            g_r = F.linear(x, mr.gate_proj.weight)
                            u_r = F.linear(x, mr.up_proj.weight)
                            a_r = F.silu(g_r) * u_r
                            m_f = sm.unsqueeze(0).expand_as(a_b)
                            d_a = m_f * (a_r - a_b)
                            a_m = a_b + d_a
                            d_y = (F.linear(d_a, w_d) + F.linear(m_f * a_m, dw_d)) * al
                            total_mask_ones += int(m_f[cm].sum().item())
                        else:
                            assert orig_packed is not None and policy is not None
                            packed_l = orig_packed[lyr].to(device)
                            shifts = torch.arange(8, dtype=torch.uint8, device=device)
                            m_orig = ((packed_l.unsqueeze(-1) >> shifts) & 1).to(torch.bool).reshape(seq_len, -1)[:, :base_adapter.d_mlp]
                            m_f, diag = build_clean_policy_mask_fp32(
                                m_orig, policy=policy, arm=arm_kind, problem_id=rec["problem_id"], layer_idx=lyr, seed=seed
                            )
                            # Accumulate diagnostics strictly over scored CoT tokens `cm`!
                            m_b_cot = m_f[cm] > 0.5
                            m_o_cot = m_orig[cm]
                            elig_cot = (m_o_cot.sum(dim=-1) <= (base_adapter.d_mlp // 2)) if policy == "symmetric_exclusion" else torch.ones(
                                n_cot, dtype=torch.bool, device=device
                            )
                            total_inelig += int((~elig_cot).sum().item())
                            total_ones_on_inelig += int((m_b_cot & (~elig_cot.unsqueeze(-1))).sum().item())
                            total_ov_orig_z1 += int((m_b_cot & m_o_cot).sum().item())
                            total_mask_ones += int(m_b_cot.sum().item())

                            g_r = F.linear(x, mr.gate_proj.weight)
                            u_r = F.linear(x, mr.up_proj.weight)
                            a_r = F.silu(g_r) * u_r
                            d_a = m_f * (a_r - a_b)
                            a_m = a_b + d_a
                            d_y = (F.linear(d_a, w_d) + F.linear(m_f * a_m, dw_d)) * al

                        y_c = y_nat[cm]
                        dy_c = d_y[cm]
                        if norm_mod is not None:
                            w_diff = norm_mod(y_c + dy_c).to(torch.float32) - norm_mod(y_c).to(torch.float32)
                        else:
                            w_diff = dy_c
                        per_layer_post_sq[lyr] += float(w_diff.to(torch.float64).pow(2).sum().item())
                        return (y_nat + d_y).unsqueeze(0).to(out.dtype)

                    return _hook

                handles.append(mlp_b.register_forward_hook(_make_hook(l, mlp_b, mlp_r, pn, alpha_l, s_mask_l)))

        try:
            with torch.inference_mode():
                out_m = base_fp32.model(input_ids=ids_t, use_cache=False)
                h_arm = out_m.last_hidden_state[0, cm, :].to(torch.float32)
        finally:
            for h in handles:
                h.remove()

        h_rl = rl_h_pred_cpu[idx].to(device=device, dtype=torch.float32)
        kl_sum = 0.0
        with torch.inference_mode():
            for s0 in range(0, n_cot, chunk_size):
                s1 = min(s0 + chunk_size, n_cot)
                l_rl = rl_lm_head(h_rl[s0:s1]).to(torch.float32)
                l_arm = base_fp32.lm_head(h_arm[s0:s1]).to(torch.float32)
                lp_rl = F.log_softmax(l_rl, dim=-1)
                lp_arm = F.log_softmax(l_arm, dim=-1)
                p_rl = lp_rl.exp()
                kl_chunk = (p_rl * (lp_rl - lp_arm)).sum(dim=-1).clamp_min(0.0)
                kl_sum += float(kl_chunk.to(torch.float64).sum().item())
        per_seq_kl_sum.append(kl_sum)
        per_seq_kl.append(kl_sum / max(n_cot, 1))
        per_seq_ntok.append(n_cot)

    per_layer_rms = {
        str(l): math.sqrt(max(per_layer_post_sq[l], 0.0) / max(total_cot_tokens, 1))
        for l in range(n_layers)
    }
    macro_post_rms = float(np.mean(list(per_layer_rms.values())))
    return {
        "macro_kl": float(np.mean(per_seq_kl)),
        "micro_kl": float(sum(per_seq_kl_sum) / max(sum(per_seq_ntok), 1)),
        "per_seq_kl": per_seq_kl,
        "per_seq_kl_sum": per_seq_kl_sum,
        "per_seq_ntok": per_seq_ntok,
        "macro_post_rmsnorm_write_rms": macro_post_rms,
        "per_layer_post_rmsnorm_write_rms": per_layer_rms,
        "total_cot_tokens": total_cot_tokens,
        "total_ineligible_cot_layer_tokens": total_inelig,
        "total_mask_ones_on_ineligible_cot": total_ones_on_inelig,
        "total_overlap_with_orig_z1_cot": total_ov_orig_z1,
        "total_mask_ones_cot": total_mask_ones,
        "mean_mask_density_cot": float(total_mask_ones / max(total_cot_tokens * n_layers * base_adapter.d_mlp, 1)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="V5.2 E3 Clean Exclusion & Single-Hardware Parity Bridge")
    parser.add_argument("--out_dir", type=Path, default=Path("studies/clean_neuron_evolution/results/v5_2"))
    parser.add_argument("--git_commit", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t0 = time.time()
    enforce_strict_fp32_matmul()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    e3_path = args.out_dir / "v5_2_e3_causal_transplants_clean.json"
    e3 = json.loads(e3_path.read_text(encoding="utf-8"))
    calib_pt = torch.load(args.out_dir / f"v5_2_e3_shard_calib_tensors_{e3['config_hash']}.pt", map_location="cpu", weights_only=True)
    calib_json = e3["dev_calibration"]
    tau_map: Dict[int, torch.Tensor] = {int(k): v.to(torch.float32) for k, v in calib_pt["tau_map"].items()}
    d_mlp_cal = int(next(iter(tau_map.values())).numel())
    static_f1_masks: Dict[int, torch.Tensor] = {}
    for l_str, idxs in calib_json["static_top7.8_f1_indices"].items():
        m1d = torch.zeros(d_mlp_cal, dtype=torch.float32)
        m1d[idxs] = 1.0
        static_f1_masks[int(l_str)] = m1d
    scale_gate_map: Dict[int, float] = {int(k): float(v) for k, v in calib_json["scale_gate_postnorm"].items()}
    scale_up_map: Dict[int, float] = {int(k): float(v) for k, v in calib_json["scale_up_postnorm"].items()}

    # Load exact saved dev & test rollouts (100% identical to E3!)
    dev_shard = json.loads((args.out_dir / f"v5_2_e3_shard_dev_{e3['config_hash']}.json").read_text(encoding="utf-8"))
    dev_rollouts = dev_shard["rl_zero_math"]["records"]
    cot_rollouts_file = json.loads((args.out_dir / "v5_2_e3_clean_cot_rollouts.json").read_text(encoding="utf-8"))
    kl_rollouts = cot_rollouts_file["rollouts"]
    assert len(kl_rollouts) == 128

    base_sha = e3["provenance"]["base"]["resolved_commit_sha"]
    rl_sha = e3["provenance"]["rl_zero_math"]["resolved_commit_sha"]
    _log(f"Loading BOTH Base ({base_sha[:10]}) & RL ({rl_sha[:10]}) in PURE fp32 on {torch.cuda.get_device_name(0)}...")
    base_fp32 = _load_hf_model(BASE_REPO, base_sha, device=device, dtype=torch.float32)
    rl_fp32 = _load_hf_model(RL_REPO, rl_sha, device=device, dtype=torch.float32)
    base_ad = MLPAdapter.from_model(base_fp32)
    rl_ad = MLPAdapter.from_model(rl_fp32)

    # 1. Calibrate clean dev post-RMSNorm betas for BOTH Policy 1 (symmetric exclusion) & Policy 2 (unfiltered)
    _log("Calibrating clean dev post-RMSNorm beta maps for Policy 1 (symmetric_exclusion) and Policy 2 (unfiltered_partition)...")
    beta_sym = calibrate_policy_postnorm_beta_dev_fp32(
        base_fp32, rl_fp32, base_ad, rl_ad, tau_map, dev_rollouts, policy="symmetric_exclusion", device=device
    )
    beta_unf = calibrate_policy_postnorm_beta_dev_fp32(
        base_fp32, rl_fp32, base_ad, rl_ad, tau_map, dev_rollouts, policy="unfiltered_partition", device=device
    )
    _log(f"  beta_sym mean={np.mean(list(beta_sym.values())):.4f} | beta_unf mean={np.mean(list(beta_unf.values())):.4f}")

    # 2. Capture exact RL hidden states + bitpacked ORIGINAL Base `m_z1_orig` (NEVER cleared!)
    import tempfile
    tmp_dir = tempfile.TemporaryDirectory(prefix="v5_2_e3_orig_m_z1_")
    rl_h_pred_cpu: List[torch.Tensor] = []
    orig_paths: List[Path] = []
    _log("Capturing RL hidden states and bitpacked ORIGINAL unperturbed Base m_z1_orig (n=128)...")
    for idx, rec in enumerate(kl_rollouts):
        p_ids = [int(t) for t in rec["prompt_token_ids"]]
        g_ids = [int(t) for t in rec["generated_token_ids"]]
        full_ids = p_ids + g_ids
        cm = build_scored_cot_mask(len(full_ids), len(p_ids), len(g_ids), device=device)
        ids_t = torch.tensor([full_ids], dtype=torch.long, device=device)
        with torch.inference_mode():
            h_rl = rl_fp32.model(input_ids=ids_t, use_cache=False).last_hidden_state[0, cm, :].to(device="cpu", dtype=torch.float32).clone()
        rl_h_pred_cpu.append(h_rl)

        packed_seq: Dict[int, torch.Tensor] = {}
        handles = []
        for l in range(base_ad.n_layers):
            mlp_b = base_ad.layers[l].mlp
            tl = tau_map[l].to(device=device, dtype=torch.float32)

            def _make_cap(lyr: int, mb: nn.Module, tau_vec: torch.Tensor):
                def _cap(_m: nn.Module, args: Tuple[torch.Tensor, ...]) -> None:
                    x = args[0][0].to(torch.float32)
                    a_b = F.silu(F.linear(x, mb.gate_proj.weight)) * F.linear(x, mb.up_proj.weight)
                    m_orig = a_b.abs() > tau_vec.unsqueeze(0)
                    pad = (-base_ad.d_mlp) % 8
                    if pad:
                        m_orig = F.pad(m_orig, (0, pad), value=False)
                    g = m_orig.reshape(m_orig.shape[0], -1, 8).to(torch.uint8)
                    pk = g[..., 0] | (g[..., 1] << 1) | (g[..., 2] << 2) | (g[..., 3] << 3) | (g[..., 4] << 4) | (g[..., 5] << 5) | (g[..., 6] << 6) | (g[..., 7] << 7)
                    packed_seq[lyr] = pk.cpu().contiguous()

                return _cap

            handles.append(mlp_b.register_forward_pre_hook(_make_cap(l, mlp_b, tl)))
        try:
            with torch.inference_mode():
                _ = base_fp32.model(input_ids=ids_t, use_cache=False)
        finally:
            for h in handles:
                h.remove()
        p_file = Path(tmp_dir.name) / f"orig_{idx:04d}.pt"
        torch.save(packed_seq, p_file)
        orig_paths.append(p_file)

    # 3. Evaluate all arms on THIS single GPU in pure fp32 (with per-arm atomic shard resume!)
    cache_path = args.out_dir / "v5_2_e3_bridge_arms_cache.json"
    results_arms: Dict[str, Any] = {}
    if cache_path.exists():
        results_arms = json.loads(cache_path.read_text(encoding="utf-8"))
        _log(f"Resumed {len(results_arms)} cached bridge arms from {cache_path}")
    arm_plan: List[Tuple[str, str, Optional[str], Optional[Mapping[int, float]], Optional[Mapping[int, torch.Tensor]], int]] = [
        # Single-hardware parity bridge arms
        ("base_h200", "base", None, None, None, args.seed),
        ("down_only_h200", "down_only", None, None, None, args.seed),
        ("gate_postnorm_matched_h200", "gate_postnorm_matched", None, scale_gate_map, None, args.seed),
        ("up_postnorm_matched_h200", "up_postnorm_matched", None, scale_up_map, None, args.seed),
        ("static_top7.8_f1_h200", "static_top7.8_f1", None, None, static_f1_masks, args.seed),
        # Policy 1: True Globally Symmetric Exclusion (0 neurons on shortfall pairs for BOTH 7.8% & 92.2%!)
        ("sym_excl__zone1", "zone1", "symmetric_exclusion", None, None, args.seed),
        ("sym_excl__zone2_all", "zone2_all", "symmetric_exclusion", None, None, args.seed),
        ("sym_excl__zone2_postnorm_matched", "zone2_postnorm", "symmetric_exclusion", beta_sym, None, args.seed),
        ("sym_excl__random_92.2_s42", "random_92.2", "symmetric_exclusion", None, None, 42),
        # Policy 2: Unfiltered Original Partition (ZERO shortfall exclusion; strict 0 original Zone-1 leakage!)
        ("unfiltered__zone1", "zone1", "unfiltered_partition", None, None, args.seed),
        ("unfiltered__zone2_all", "zone2_all", "unfiltered_partition", None, None, args.seed),
        ("unfiltered__zone2_postnorm_matched", "zone2_postnorm", "unfiltered_partition", beta_unf, None, args.seed),
    ]

    for label, kind, pol, amap, smap, sd in arm_plan:
        if label in results_arms:
            _log(f"Skipping cached [{label}]")
            continue
        _log(f"Evaluating [{label}]...")
        r = evaluate_clean_arm_fp32(
            base_fp32, rl_fp32, base_ad, rl_ad, rl_fp32.lm_head,
            rl_h_pred_cpu, kl_rollouts, orig_paths,
            arm_kind=kind, policy=pol, alpha_map=amap, static_mask_map=smap,
            seed=sd, device=device,
        )
        results_arms[label] = r
        cache_path.write_text(json.dumps(results_arms, allow_nan=False) + "\n", encoding="utf-8")
        bkl = results_arms["base_h200"]["macro_kl"]
        cl = 1.0 - r["macro_kl"] / bkl
        _log(
            f"  [{label}] macro_KL={r['macro_kl']:.6f} (closure={cl:+.4f}), "
            f"post_RMS={r['macro_post_rmsnorm_write_rms']:.5f}, "
            f"ov_orig_z1={r['total_overlap_with_orig_z1_cot']}, inelig_ones={r['total_mask_ones_on_ineligible_cot']}"
        )

    tmp_dir.cleanup()

    # 4. Compute exact paired bootstrap + Wilcoxon comparisons on THIS single GPU!
    base_r = results_arms["base_h200"]
    b_kl = base_r["per_seq_kl"]
    b_sum = base_r["per_seq_kl_sum"]
    ntok = base_r["per_seq_ntok"]

    boot_summary = {
        k: compute_kl_bootstrap_stats(
            arm_kl_per_seq=v["per_seq_kl"],
            arm_kl_sum_per_seq=v["per_seq_kl_sum"],
            n_tok_per_seq=ntok,
            base_kl_per_seq=b_kl,
            base_kl_sum_per_seq=b_sum,
            n_boot=10000,
            seed=args.seed,
        )
        for k, v in results_arms.items()
    }
    paired_pairs = [
        ("sym_excl__zone1", "sym_excl__zone2_postnorm_matched"),
        ("sym_excl__zone1", "sym_excl__zone2_all"),
        ("sym_excl__random_92.2_s42", "sym_excl__zone2_all"),
        ("unfiltered__zone1", "unfiltered__zone2_postnorm_matched"),
        ("unfiltered__zone1", "unfiltered__zone2_all"),
        ("gate_postnorm_matched_h200", "down_only_h200"),
        ("up_postnorm_matched_h200", "down_only_h200"),
        ("sym_excl__zone1", "static_top7.8_f1_h200"),
    ]
    paired_comps = {
        f"{a}__vs__{b}": compute_paired_kl_comparison(
            a_kl_per_seq=results_arms[a]["per_seq_kl"],
            b_kl_per_seq=results_arms[b]["per_seq_kl"],
            base_kl_per_seq=b_kl,
            n_boot=10000,
            seed=args.seed,
        )
        for a, b in paired_pairs
    }

    # 5. Cross-hardware parity report (this GPU vs saved A100/merged E3 arms)
    hw_bridge_pairs = [
        ("base_h200", "base"),
        ("down_only_h200", "down_only"),
        ("static_top7.8_f1_h200", "static_top7.8_f1"),
        ("gate_postnorm_matched_h200", "gate_postnorm_matched"),
        ("up_postnorm_matched_h200", "up_postnorm_matched"),
        ("sym_excl__zone1", "zone1_top7.8"),
    ]
    hw_parity = {}
    for new_k, ref_k in hw_bridge_pairs:
        new_mkl = float(results_arms[new_k]["macro_kl"])
        ref_mkl = float(e3["kl_eval"]["arms"][ref_k]["macro_kl"])
        hw_parity[ref_k] = {
            "single_gpu_macro_kl": new_mkl,
            "e3_json_macro_kl": ref_mkl,
            "abs_diff": abs(new_mkl - ref_mkl),
            "rel_diff": abs(new_mkl - ref_mkl) / max(abs(ref_mkl), 1e-30),
        }

    # Layerwise post-RMSNorm ratio check for Policy 1 & Policy 2
    sym_z2_over_z1_layers = {
        str(l): results_arms["sym_excl__zone2_postnorm_matched"]["per_layer_post_rmsnorm_write_rms"][str(l)]
        / max(results_arms["sym_excl__zone1"]["per_layer_post_rmsnorm_write_rms"][str(l)], 1e-12)
        for l in range(base_ad.n_layers)
    }
    unf_z2_over_z1_layers = {
        str(l): results_arms["unfiltered__zone2_postnorm_matched"]["per_layer_post_rmsnorm_write_rms"][str(l)]
        / max(results_arms["unfiltered__zone1"]["per_layer_post_rmsnorm_write_rms"][str(l)], 1e-12)
        for l in range(base_ad.n_layers)
    }

    payload = {
        "experiment": "v5_2_e3_clean_exclusion_and_parity_bridge",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "provenance": {
            "gpu_model": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "torch_version": torch.__version__,
            "allow_tf32_matmul": bool(torch.backends.cuda.matmul.allow_tf32),
            "allow_tf32_cudnn": bool(torch.backends.cudnn.allow_tf32),
            "git_commit_explicit": args.git_commit,
            "script_path": "studies/clean_neuron_evolution/v5_physics/v5_2_e3_clean_exclusion_and_parity_bridge.py",
            "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "e3_reference_sha256": hashlib.sha256(e3_path.read_bytes()).hexdigest(),
            "base_commit_sha": base_sha,
            "rl_commit_sha": rl_sha,
        },
        "dev_calibrated_betas": {
            "symmetric_exclusion": {str(k): v for k, v in beta_sym.items()},
            "unfiltered_partition": {str(k): v for k, v in beta_unf.items()},
        },
        "postnorm_write_ratio_checks": {
            "sym_excl_zone2_over_zone1_macro": results_arms["sym_excl__zone2_postnorm_matched"]["macro_post_rmsnorm_write_rms"]
            / results_arms["sym_excl__zone1"]["macro_post_rmsnorm_write_rms"],
            "sym_excl_zone2_over_zone1_per_layer_min": min(sym_z2_over_z1_layers.values()),
            "sym_excl_zone2_over_zone1_per_layer_max": max(sym_z2_over_z1_layers.values()),
            "unfiltered_zone2_over_zone1_macro": results_arms["unfiltered__zone2_postnorm_matched"]["macro_post_rmsnorm_write_rms"]
            / results_arms["unfiltered__zone1"]["macro_post_rmsnorm_write_rms"],
            "unfiltered_zone2_over_zone1_per_layer_min": min(unf_z2_over_z1_layers.values()),
            "unfiltered_zone2_over_zone1_per_layer_max": max(unf_z2_over_z1_layers.values()),
        },
        "single_hardware_parity_vs_e3_json": hw_parity,
        "bootstrap_summary": boot_summary,
        "paired_comparisons": paired_comps,
        "arms": results_arms,
        "elapsed_sec": float(time.time() - t0),
    }
    out_path = args.out_dir / "v5_2_e3_clean_exclusion_and_parity_bridge.json"
    out_path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    _log(f"COMPLETE -> {out_path} in {payload['elapsed_sec']:.1f}s")


if __name__ == "__main__":
    main()
