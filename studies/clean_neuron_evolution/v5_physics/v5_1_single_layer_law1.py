"""V5.1 Control C1: Single-Layer Exact frac_ablated = 0.922 Inverted-U Check.

Eliminates cascading 4-layer residual-norm drift from Phase 1 simultaneous ablation by
evaluating ONE layer at a time at q = 0.922 (both zero-ablation and mean-ablation,
native vs. Haar-rotated, strictly in fp32).

Because no upstream layer is ablated during a single-layer evaluation, the activation
tensor entering `down_proj` at layer `l` is identical to the unablated baseline pass,
mathematically guaranteeing:
    |actual_frac_ablated_nat - actual_frac_ablated_rot| < 0.002
at every layer and checkpoint.

Models & checkpoints:
  - allenai/Olmo-3-1025-7B:
      ["stage1-step0", "stage1-step4000", "stage1-step28000", "stage1-step1413814"]
      layers = [4, 12, 20, 28] (one layer at a time)
  - allenai/OLMo-2-0425-1B:
      ["stage1-step0-tokens0B", "stage1-step10000-tokens21B", "main"]
      layers = [3, 7, 11, 14] (one layer at a time)

CLI:
  python studies/clean_neuron_evolution/v5_physics/v5_1_single_layer_law1.py \
      --out_dir studies/clean_neuron_evolution/results/v5_1 [--smoke]
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Sequence

_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
import torch
import torch.nn.functional as F

from studies.clean_neuron_evolution.experiments.run_v4_quantile_bpr import (
    quantile_mean_sq_energy_fp32,
)
from studies.clean_neuron_evolution.lib.mlp_adapter import MLPAdapter
from studies.clean_neuron_evolution.lib.stats import atomic_write_json
from studies.clean_neuron_evolution.v5_physics.run_p1_inception_microscope import (
    mask_weakest_native_fp32,
    mask_weakest_rotated_fp32,
)
from studies.clean_neuron_evolution.v5_physics.run_p3_posttraining_physics import (
    _fast_haar_orthogonal_fp32,
    evict_hf_repo_cache,
    kl_div_from_logits_fp32,
    load_wikitext103_tokens,
    release_model,
)


# ---------------------------------------------------------------------------
# Verified Model, Checkpoint, and Layer Specifications
# ---------------------------------------------------------------------------

C1_MODEL_SPECS: Dict[str, Dict[str, Any]] = {
    "olmo3-7b": {
        "model_id": "allenai/Olmo-3-1025-7B",
        "checkpoints": [
            "stage1-step0",
            "stage1-step4000",
            "stage1-step28000",
            "stage1-step1413814",
        ],
        "layers": [4, 12, 20, 28],
        "batch_size": 8,
        "evict_cache": True,
    },
    "olmo2-1b": {
        "model_id": "allenai/OLMo-2-0425-1B",
        "checkpoints": [
            "stage1-step0-tokens0B",
            "stage1-step10000-tokens21B",
            "main",
        ],
        "layers": [3, 7, 11, 14],
        "batch_size": 16,
        "evict_cache": False,
    },
}

DEFAULT_Q: float = 0.922
FRAC_DIFF_GATE: float = 0.002


def _log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S")
    print(f"[{ts}] [V5.1-C1] {msg}", flush=True)


def _cond_bulk_mean_fp32(buf: np.ndarray, tau: float) -> torch.Tensor:
    """Compute per-neuron conditional bulk mean E[a_j | |a_j| < tau] in fp64 -> fp32."""
    mask = np.abs(buf) < float(tau)
    counts = mask.sum(axis=0)
    sums = np.where(mask, buf, 0.0).sum(axis=0, dtype=np.float64)
    fallback = buf.mean(axis=0, dtype=np.float64)
    mu = np.where(counts > 0, sums / np.maximum(counts, 1), fallback)
    return torch.as_tensor(mu, dtype=torch.float32)


def _compute_f1_bot_q_trained(
    nat_buf: np.ndarray,
    rot_buf: np.ndarray,
    q: float,
    tau_nat: float,
    tau_rot: float,
) -> Dict[str, float]:
    """Compute F1_bot922_trained = E[a_nat^2 | bot-q] / E[a_rot^2 | bot-q] in fp64."""
    bin_spec = (("bot_q", 0.0, float(q)),)
    e_nat_col = quantile_mean_sq_energy_fp32(nat_buf, bin_spec)["bot_q"]
    e_rot_col = quantile_mean_sq_energy_fp32(rot_buf, bin_spec)["bot_q"]
    f1_col = float(e_nat_col / max(e_rot_col, 1e-12))

    nat_mask = np.abs(nat_buf) < float(tau_nat)
    rot_mask = np.abs(rot_buf) < float(tau_rot)
    e_nat_glob = float(np.mean(nat_buf[nat_mask].astype(np.float64) ** 2)) if np.any(nat_mask) else 0.0
    e_rot_glob = float(np.mean(rot_buf[rot_mask].astype(np.float64) ** 2)) if np.any(rot_mask) else 0.0
    f1_glob = float(e_nat_glob / max(e_rot_glob, 1e-12))

    return {
        "F1_bot922_trained": f1_col,
        "F1_bot922_global_threshold": f1_glob,
        "e_nat_bot922": float(e_nat_col),
        "e_rot_bot922": float(e_rot_col),
    }


def summarize_checkpoint_layers(
    layer_results: Dict[str, Dict[str, Any]],
    val_loss: float,
) -> Dict[str, Any]:
    """Aggregate per-layer single-layer ablation results into a cascade-free checkpoint summary."""
    rows = [layer_results[k] for k in sorted(layer_results.keys(), key=lambda x: int(x))]
    if not rows:
        raise ValueError("layer_results must be non-empty")

    mean_kl_nat_zero = float(np.mean([r["kl_nat_zero"] for r in rows]))
    mean_kl_rot_zero = float(np.mean([r["kl_rot_zero"] for r in rows]))
    mean_rot_over_nat_zero = float(np.mean([r["rot_over_nat_zero"] for r in rows]))
    ratio_of_means_zero = float(mean_kl_rot_zero / max(mean_kl_nat_zero, 1e-12))

    mean_kl_nat_mean = float(np.mean([r["kl_nat_mean"] for r in rows]))
    mean_kl_rot_mean = float(np.mean([r["kl_rot_mean"] for r in rows]))
    mean_rot_over_nat_mean = float(np.mean([r["rot_over_nat_mean"] for r in rows]))
    ratio_of_means_mean = float(mean_kl_rot_mean / max(mean_kl_nat_mean, 1e-12))

    mean_frac_nat = float(np.mean([r["actual_frac_ablated_nat"] for r in rows]))
    mean_frac_rot = float(np.mean([r["actual_frac_ablated_rot"] for r in rows]))
    max_abs_frac_diff = float(np.max([abs(r["frac_diff"]) for r in rows]))
    all_gate_pass = bool(all(r["gate_frac_pass"] for r in rows))
    mean_f1_bot922 = float(np.mean([r["F1_bot922_trained"] for r in rows]))

    return {
        "val_loss": float(val_loss),
        "n_layers": len(rows),
        "mean_kl_nat_zero": mean_kl_nat_zero,
        "mean_kl_rot_zero": mean_kl_rot_zero,
        "mean_rot_over_nat_zero": mean_rot_over_nat_zero,
        "ratio_of_means_zero": ratio_of_means_zero,
        "mean_kl_nat_mean": mean_kl_nat_mean,
        "mean_kl_rot_mean": mean_kl_rot_mean,
        "mean_rot_over_nat_mean": mean_rot_over_nat_mean,
        "ratio_of_means_mean": ratio_of_means_mean,
        "mean_actual_frac_ablated_nat": mean_frac_nat,
        "mean_actual_frac_ablated_rot": mean_frac_rot,
        "max_abs_frac_diff": max_abs_frac_diff,
        "all_layers_gate_frac_pass": all_gate_pass,
        "mean_F1_bot922_trained": mean_f1_bot922,
    }


@torch.inference_mode()
def evaluate_single_layer_law1(
    adapter: MLPAdapter,
    heldout_ids: torch.Tensor,
    layers: Sequence[int],
    q: float = DEFAULT_Q,
    batch_size: int = 8,
    seed: int = 42,
    device: Optional[torch.device] = None,
    max_q_samples: int = 4_000_000,
    max_buf_tokens_per_batch: int = 256,
) -> Dict[str, Any]:
    """Evaluate single-layer exact-q zero & mean ablation (native vs Haar-rotated) in fp32.

    Pass 1 (unablated): computes baseline logits, baseline NLL, and per-layer thresholds
    tau_nat[l], tau_rot[l], conditional bulk means mu_nat[l], mu_rot[l], and F1_bot922_trained[l].

    Pass 2 (one layer at a time): for each layer l independently, installs a single forward
    pre-hook on `down_proj` at layer l only and measures KL, NLL, and exact `actual_frac_ablated`
    for native/rotated x zero/mean. Zero cascading multi-layer drift.
    """
    if device is None:
        device = next(adapter.model.parameters()).device

    ids_t = torch.as_tensor(heldout_ids, dtype=torch.long)
    if ids_t.ndim != 2 or ids_t.shape[1] < 2:
        raise ValueError(f"heldout_ids must be 2D [n_seq, seq_len>=2], got {tuple(ids_t.shape)}")

    n_seq, seq_len = int(ids_t.shape[0]), int(ids_t.shape[1])
    d_mlp = int(adapter.d_mlp)
    layers_list = [int(l) for l in layers]
    rng = np.random.default_rng(int(seed) + 777)

    # Pre-generate deterministic Haar orthogonal matrices per layer on CPU (fast QR on CUDA)
    R_by_layer_cpu: Dict[int, torch.Tensor] = {}
    for l_idx, lyr in enumerate(layers_list):
        R_by_layer_cpu[lyr] = _fast_haar_orthogonal_fp32(
            d=d_mlp,
            seed=int(seed) + 5000 + l_idx * 97,
            device=device,
        )

    # Pass 1: Unablated baseline forward pass
    total_elems_per_layer = n_seq * seq_len * d_mlp
    use_exact_quantile = total_elems_per_layer <= 8_000_000
    n_batches = int(math.ceil(n_seq / max(1, batch_size)))
    per_batch_cap = max(1, int(max_q_samples) // max(1, n_batches))

    nat_abs_samples: Dict[int, List[np.ndarray]] = {l: [] for l in layers_list}
    rot_abs_samples: Dict[int, List[np.ndarray]] = {l: [] for l in layers_list}
    nat_buffers: Dict[int, List[np.ndarray]] = {l: [] for l in layers_list}
    rot_buffers: Dict[int, List[np.ndarray]] = {l: [] for l in layers_list}

    baseline_nll_sum = 0.0
    total_pred_tokens = 0
    baseline_logits_cpu: List[torch.Tensor] = []

    for start in range(0, n_seq, batch_size):
        b_ids = ids_t[start : start + batch_size].to(device)
        captured_a: Dict[int, torch.Tensor] = {}
        handles = []
        for lyr in layers_list:
            def _make_cap(l_key: int):
                def _hook(_mod, args):
                    captured_a[l_key] = args[0].detach().to(torch.float32)
                return _hook
            handles.append(adapter._down_proj_module(lyr).register_forward_pre_hook(_make_cap(lyr)))
        try:
            out = adapter.model(input_ids=b_ids)
        finally:
            for h in handles:
                h.remove()

        logits = (out.logits if hasattr(out, "logits") else out).to(torch.float32)
        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = b_ids[:, 1:].contiguous()
        nll = F.cross_entropy(
            shift_logits.view(-1, shift_logits.shape[-1]),
            shift_labels.view(-1),
            reduction="sum",
        )
        baseline_nll_sum += float(nll.item())
        total_pred_tokens += int(shift_labels.numel())
        baseline_logits_cpu.append(shift_logits.cpu())

        for lyr in layers_list:
            a = captured_a[lyr]  # [B, T, d_mlp] fp32
            a_flat = a.reshape(-1, d_mlp)
            R_dev = R_by_layer_cpu[lyr].to(device=device, dtype=torch.float32)
            a_rot_flat = torch.matmul(a_flat, R_dev.t())
            del R_dev

            nat_abs_flat = a_flat.abs().reshape(-1)
            rot_abs_flat = a_rot_flat.abs().reshape(-1)
            if use_exact_quantile or nat_abs_flat.numel() <= per_batch_cap:
                nat_abs_samples[lyr].append(nat_abs_flat.cpu().numpy())
                rot_abs_samples[lyr].append(rot_abs_flat.cpu().numpy())
            else:
                idx = torch.as_tensor(
                    rng.integers(0, nat_abs_flat.numel(), size=per_batch_cap),
                    dtype=torch.long,
                    device=device,
                )
                nat_abs_samples[lyr].append(nat_abs_flat[idx].cpu().numpy())
                rot_abs_samples[lyr].append(rot_abs_flat[idx].cpu().numpy())

            n_t = int(a_flat.shape[0])
            take = min(int(max_buf_tokens_per_batch), n_t)
            if n_t > take:
                t_idx = torch.as_tensor(
                    rng.choice(n_t, size=take, replace=False),
                    dtype=torch.long,
                    device=device,
                )
                nat_buffers[lyr].append(a_flat[t_idx].cpu().numpy())
                rot_buffers[lyr].append(a_rot_flat[t_idx].cpu().numpy())
            else:
                nat_buffers[lyr].append(a_flat.cpu().numpy())
                rot_buffers[lyr].append(a_rot_flat.cpu().numpy())

            del a, a_flat, a_rot_flat, nat_abs_flat, rot_abs_flat

    val_loss = float(baseline_nll_sum / max(total_pred_tokens, 1))

    tau_nat: Dict[int, float] = {}
    tau_rot: Dict[int, float] = {}
    mu_nat_cpu: Dict[int, torch.Tensor] = {}
    mu_rot_cpu: Dict[int, torch.Tensor] = {}
    f1_by_layer: Dict[int, Dict[str, float]] = {}

    for lyr in layers_list:
        nat_all_abs = np.concatenate(nat_abs_samples[lyr], axis=0)
        rot_all_abs = np.concatenate(rot_abs_samples[lyr], axis=0)
        tau_nat[lyr] = float(np.quantile(nat_all_abs, float(q)))
        tau_rot[lyr] = float(np.quantile(rot_all_abs, float(q)))
        del nat_all_abs, rot_all_abs
        nat_abs_samples[lyr].clear()
        rot_abs_samples[lyr].clear()

        nat_buf = np.concatenate(nat_buffers[lyr], axis=0)
        rot_buf = np.concatenate(rot_buffers[lyr], axis=0)
        mu_nat_cpu[lyr] = _cond_bulk_mean_fp32(nat_buf, tau_nat[lyr])
        mu_rot_cpu[lyr] = _cond_bulk_mean_fp32(rot_buf, tau_rot[lyr])
        f1_by_layer[lyr] = _compute_f1_bot_q_trained(
            nat_buf=nat_buf,
            rot_buf=rot_buf,
            q=float(q),
            tau_nat=tau_nat[lyr],
            tau_rot=tau_rot[lyr],
        )
        del nat_buf, rot_buf
        nat_buffers[lyr].clear()
        rot_buffers[lyr].clear()

    # Pass 2: Evaluate strictly ONE layer at a time (zero cascading norm drift)
    per_layer_results: Dict[str, Dict[str, Any]] = {}

    for lyr in layers_list:
        R_dev = R_by_layer_cpu[lyr].to(device=device, dtype=torch.float32)
        mu_nat_dev = mu_nat_cpu[lyr].to(device=device, dtype=torch.float32)
        mu_rot_dev = mu_rot_cpu[lyr].to(device=device, dtype=torch.float32)
        t_nat = tau_nat[lyr]
        t_rot = tau_rot[lyr]
        down_mod = adapter._down_proj_module(lyr)

        def _run_single_layer_condition(
            basis: Literal["native", "rotated"],
            mode: Literal["zero", "mean"],
        ) -> Dict[str, float]:
            nll_sum = 0.0
            kl_sum = 0.0
            weighted_frac_sum = 0.0
            total_elems = 0

            for b_i, start in enumerate(range(0, n_seq, batch_size)):
                b_ids = ids_t[start : start + batch_size].to(device)
                batch_stats: List[tuple[float, int]] = []

                def _hook(_mod, args):
                    a = args[0]
                    if basis == "native":
                        a_new, fr = mask_weakest_native_fp32(
                            a, t_nat, mode=mode, mean_vec=mu_nat_dev
                        )
                    else:
                        a_new, fr = mask_weakest_rotated_fp32(
                            a, R_dev, t_rot, mode=mode, mean_rot_vec=mu_rot_dev
                        )
                    batch_stats.append((float(fr), int(a.numel())))
                    return (a_new.to(dtype=a.dtype),) + args[1:]

                handle = down_mod.register_forward_pre_hook(_hook)
                try:
                    out = adapter.model(input_ids=b_ids)
                finally:
                    handle.remove()

                logits = (out.logits if hasattr(out, "logits") else out).to(torch.float32)
                shift_logits = logits[:, :-1, :].contiguous()
                shift_labels = b_ids[:, 1:].contiguous()
                nll = F.cross_entropy(
                    shift_logits.view(-1, shift_logits.shape[-1]),
                    shift_labels.view(-1),
                    reduction="sum",
                )
                nll_sum += float(nll.item())
                base_l = baseline_logits_cpu[b_i].to(device=device)
                kl_vals = kl_div_from_logits_fp32(base_l, shift_logits)
                kl_sum += float(kl_vals.sum().item())

                for fr, n_el in batch_stats:
                    weighted_frac_sum += fr * float(n_el)
                    total_elems += n_el

            abl_nll = float(nll_sum / max(total_pred_tokens, 1))
            delta_pct_nll = float(100.0 * (abl_nll - val_loss) / max(val_loss, 1e-12))
            mean_kl = float(kl_sum / max(total_pred_tokens, 1))
            exact_frac = float(weighted_frac_sum / max(total_elems, 1))
            return {
                "abl_nll": abl_nll,
                "delta_pct_nll": delta_pct_nll,
                "kl": mean_kl,
                "frac_ablated": exact_frac,
            }

        zero_nat = _run_single_layer_condition("native", "zero")
        zero_rot = _run_single_layer_condition("rotated", "zero")
        mean_nat = _run_single_layer_condition("native", "mean")
        mean_rot = _run_single_layer_condition("rotated", "mean")

        del R_dev, mu_nat_dev, mu_rot_dev
        if device.type == "cuda":
            torch.cuda.empty_cache()

        frac_nat = float(zero_nat["frac_ablated"])
        frac_rot = float(zero_rot["frac_ablated"])
        frac_diff = float(frac_nat - frac_rot)
        gate_pass = bool(abs(frac_diff) < FRAC_DIFF_GATE)

        kl_nat_zero = float(zero_nat["kl"])
        kl_rot_zero = float(zero_rot["kl"])
        rot_over_nat_zero = float(kl_rot_zero / max(kl_nat_zero, 1e-12))

        kl_nat_mean = float(mean_nat["kl"])
        kl_rot_mean = float(mean_rot["kl"])
        rot_over_nat_mean = float(kl_rot_mean / max(kl_nat_mean, 1e-12))

        per_layer_results[str(lyr)] = {
            "layer": int(lyr),
            "q_target": float(q),
            "val_loss": val_loss,
            "tau_nat": float(t_nat),
            "tau_rot": float(t_rot),
            "kl_nat_zero": kl_nat_zero,
            "kl_rot_zero": kl_rot_zero,
            "rot_over_nat_zero": rot_over_nat_zero,
            "kl_nat_mean": kl_nat_mean,
            "kl_rot_mean": kl_rot_mean,
            "rot_over_nat_mean": rot_over_nat_mean,
            "delta_pct_nll_nat_zero": float(zero_nat["delta_pct_nll"]),
            "delta_pct_nll_rot_zero": float(zero_rot["delta_pct_nll"]),
            "delta_pct_nll_nat_mean": float(mean_nat["delta_pct_nll"]),
            "delta_pct_nll_rot_mean": float(mean_rot["delta_pct_nll"]),
            "actual_frac_ablated_nat": frac_nat,
            "actual_frac_ablated_rot": frac_rot,
            "actual_frac_ablated_nat_mean": float(mean_nat["frac_ablated"]),
            "actual_frac_ablated_rot_mean": float(mean_rot["frac_ablated"]),
            "frac_diff": frac_diff,
            "gate_frac_pass": gate_pass,
            "F1_bot922_trained": float(f1_by_layer[lyr]["F1_bot922_trained"]),
            "F1_bot922_global_threshold": float(f1_by_layer[lyr]["F1_bot922_global_threshold"]),
        }

    del baseline_logits_cpu, R_by_layer_cpu, mu_nat_cpu, mu_rot_cpu
    summary = summarize_checkpoint_layers(per_layer_results, val_loss=val_loss)
    return {
        "q": float(q),
        "n_seq": n_seq,
        "seq_len": seq_len,
        "val_loss": val_loss,
        "layers": per_layer_results,
        "checkpoint_mean": summary,
    }


def _load_hf_model(model_id: str, revision: str, device: torch.device):
    from transformers import AutoModelForCausalLM

    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    _log(f"Loading {model_id} @ {revision} ({dtype} on {device})...")
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        revision=revision,
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
    )
    model.to(device)
    model.eval()
    return model


def run_c1_suite(
    out_dir: Path,
    model_keys: Sequence[str],
    q: float = DEFAULT_Q,
    smoke: bool = False,
    seed: int = 42,
    batch_size_override: Optional[int] = None,
    evict_cache: bool = True,
    force: bool = False,
) -> Dict[str, Any]:
    """Run V5.1 Control C1 across requested models & checkpoints with atomic shards."""
    from transformers import AutoTokenizer

    out_dir.mkdir(parents=True, exist_ok=True)
    shards_dir = out_dir / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_seq = 16 if smoke else 64
    seq_len = 192

    results: Dict[str, Any] = {
        "control": "V5.1_C1_single_layer_law1",
        "q": float(q),
        "frac_diff_gate": FRAC_DIFF_GATE,
        "n_seq": n_seq,
        "seq_len": seq_len,
        "smoke": bool(smoke),
        "seed": int(seed),
        "device": str(device),
        "models": {},
    }

    for model_key in model_keys:
        if model_key not in C1_MODEL_SPECS:
            raise ValueError(f"Unknown model key {model_key!r}; expected one of {list(C1_MODEL_SPECS)}")
        spec = C1_MODEL_SPECS[model_key]
        model_id = str(spec["model_id"])
        checkpoints: List[str] = list(spec["checkpoints"])
        layers: List[int] = [int(l) for l in spec["layers"]]
        batch_size = int(batch_size_override or spec["batch_size"])
        should_evict = bool(evict_cache and spec["evict_cache"])

        _log(f"=== Model {model_key} ({model_id}) | ckpts={checkpoints} | layers={layers} ===")
        tok = AutoTokenizer.from_pretrained(model_id, revision=checkpoints[-1])
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        heldout_ids = load_wikitext103_tokens(tok, n_docs=n_seq, seq_len=seq_len, seed=seed + 101)

        ckpt_results: Dict[str, Any] = {}
        inverted_u_curve: List[Dict[str, Any]] = []

        for ckpt in checkpoints:
            safe_ckpt = ckpt.replace("/", "_")
            shard_path = shards_dir / f"c1_{model_key}_{safe_ckpt}.json"

            if shard_path.is_file() and not force:
                _log(f"Loaded cached shard: {shard_path}")
                with open(shard_path, "r", encoding="utf-8") as f:
                    shard = json.load(f)
            else:
                t0 = time.time()
                model = _load_hf_model(model_id, ckpt, device=device)
                adapter = MLPAdapter.from_model(model)
                eval_res = evaluate_single_layer_law1(
                    adapter=adapter,
                    heldout_ids=heldout_ids,
                    layers=layers,
                    q=float(q),
                    batch_size=batch_size,
                    seed=seed,
                    device=device,
                )
                elapsed = time.time() - t0
                shard = {
                    "model_key": model_key,
                    "model_id": model_id,
                    "ckpt": ckpt,
                    "arch": adapter.arch,
                    "d_model": int(adapter.d_model),
                    "d_mlp": int(adapter.d_mlp),
                    "elapsed_sec": float(elapsed),
                    **eval_res,
                }
                atomic_write_json(shard_path, shard)

                cm = shard["checkpoint_mean"]
                _log(
                    f"[{model_key} @ {ckpt}] val_loss={cm['val_loss']:.4f} | "
                    f"rot/nat_zero={cm['mean_rot_over_nat_zero']:.3f} | "
                    f"rot/nat_mean={cm['mean_rot_over_nat_mean']:.3f} | "
                    f"F1_bot922={cm['mean_F1_bot922_trained']:.3f} | "
                    f"max|frac_diff|={cm['max_abs_frac_diff']:.5f} "
                    f"(gate={cm['all_layers_gate_frac_pass']}) [{elapsed:.1f}s]"
                )

                del adapter
                release_model(model)
                gc.collect()
                if should_evict:
                    evict_hf_repo_cache(model_id)

            ckpt_results[ckpt] = shard
            cm = shard["checkpoint_mean"]
            inverted_u_curve.append({
                "ckpt": ckpt,
                **cm,
            })

        results["models"][model_key] = {
            "model_id": model_id,
            "layers": layers,
            "checkpoints": checkpoints,
            "by_checkpoint": ckpt_results,
            "inverted_u_curve": inverted_u_curve,
        }

        # Write incremental aggregate after each model
        out_path = out_dir / "v5_1_c1_single_layer_law1.json"
        atomic_write_json(out_path, results)
        _log(f"Saved aggregate results -> {out_path}")

    return results


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="V5.1 Control C1: Single-Layer Exact frac_ablated=0.922 Inverted-U Check"
    )
    p.add_argument(
        "--out_dir",
        type=Path,
        default=Path("studies/clean_neuron_evolution/results/v5_1"),
        help="Output directory for shards and v5_1_c1_single_layer_law1.json",
    )
    p.add_argument(
        "--models",
        nargs="+",
        default=list(C1_MODEL_SPECS.keys()),
        choices=list(C1_MODEL_SPECS.keys()),
        help="Models to evaluate (default: olmo3-7b olmo2-1b)",
    )
    p.add_argument("--q", type=float, default=DEFAULT_Q, help="Quantile to ablate (default: 0.922)")
    p.add_argument("--smoke", action="store_true", help="Smoke mode (16 sequences instead of 64)")
    p.add_argument("--seed", type=int, default=42, help="Random seed")
    p.add_argument("--batch_size", type=int, default=None, help="Optional batch size override")
    p.add_argument("--no_evict_cache", action="store_true", help="Disable HF cache eviction between 7B checkpoints")
    p.add_argument("--force", action="store_true", help="Re-run even if shard JSON already exists")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    run_c1_suite(
        out_dir=args.out_dir,
        model_keys=args.models,
        q=float(args.q),
        smoke=bool(args.smoke),
        seed=int(args.seed),
        batch_size_override=args.batch_size,
        evict_cache=not bool(args.no_evict_cache),
        force=bool(args.force),
    )


if __name__ == "__main__":
    main()
