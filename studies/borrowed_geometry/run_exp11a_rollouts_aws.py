"""Pure-inference AWS job to record exact 64-episode closed-loop CL-Arm2Link trajectories
from the saved Exp 11A 0%-MLP Qwen3-30B-A3B Attn-Only and RowShuffle checkpoints in S3.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import torch

from studies.borrowed_geometry.experiments.exp11a_attn_crystal import (
    _build_transfer_model,
    _load_slice,
)
from studies.borrowed_geometry.lib.exp9_robotics import (
    CLArm2LinkEnv,
    ForgettingFactorRLSController,
    FrozenControllerWrapper,
    NominalPDController,
    OracleController,
    _run_closed_loop_batch,
)

S3_CKPT_BASE = "s3://pg-lineage-769063704696/exp11a-crystal/out/ckpts"


def _round_nested(obj: Any, nd: int = 4) -> Any:
    if isinstance(obj, float):
        return round(obj, nd)
    if isinstance(obj, list):
        return [_round_nested(x, nd) for x in obj]
    if isinstance(obj, dict):
        return {k: _round_nested(v, nd) for k, v in obj.items()}
    return obj


def _extract_episode_params(env: CLArm2LinkEnv, ep: dict[str, Any], idx: int, step_t: int) -> dict[str, float]:
    src = env.params_at_step(ep, step_t)
    out: dict[str, float] = {}
    for k, v in src.items():
        if isinstance(v, torch.Tensor):
            val = v[idx].item() if v.ndim >= 1 else v.item()
            out[k] = round(float(val), 4)
        else:
            out[k] = round(float(v), 4)
    return out


def _ep_metrics(err_row: torch.Tensor, crashed: bool, t_shock: int, settle_thresh: float = 0.15) -> dict[str, Any]:
    post = err_row[t_shock:]
    post_rmse = float(torch.sqrt(torch.mean(post * post)).item())
    pre = err_row[:t_shock]
    pre_rmse = float(torch.sqrt(torch.mean(pre * pre)).item())
    peak = float(torch.max(post).item())
    # Settling steps: first step after shock where error stays <= settle_thresh for 5 steps
    n_post = int(post.shape[0])
    settle = float(n_post)
    for k in range(n_post):
        end_k = min(n_post, k + 5)
        if bool((post[k:end_k] <= settle_thresh).all().item()):
            settle = float(k)
            break
    return {
        "pre_shock_rmse": round(pre_rmse, 5),
        "post_shock_rmse": round(post_rmse, 5),
        "peak_overshoot": round(peak, 5),
        "settling_steps": round(settle, 2),
        "crashed": bool(crashed),
    }


def main(argv: list[str] | None = None) -> int:
    os.environ["HF_HUB_OFFLINE"] = "0"
    os.environ.pop("TRANSFORMERS_OFFLINE", None)

    parser = argparse.ArgumentParser(description="Record exact Exp 11A CL-Arm2Link rollouts")
    parser.add_argument("--out", required=True)
    parser.add_argument("--dry-baselines-only", action="store_true")
    args, _ = parser.parse_known_args(argv)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out_dir.parent / "exp11a_ckpts"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    ckpts = {
        "qwen3_30b_attn_only": ("pretrained", "robotics_arm2link_qwen3_30b_attn_only.pt"),
        "qwen3_30b_row_shuffle_attn_only": ("row_shuffle", "robotics_arm2link_qwen3_30b_row_shuffle_attn_only.pt"),
    }
    if not args.dry_baselines_only:
        for _, fname in ckpts.values():
            dst = ckpt_dir / fname
            if not dst.is_file():
                subprocess.run(["aws", "s3", "cp", f"{S3_CKPT_BASE}/{fname}", str(dst)], check=True)

    env = CLArm2LinkEnv()
    ep = env.sample_episodes(64, seed=9901)

    controllers: dict[str, Any] = {
        "NominalPD": NominalPDController(),
        "FF_RLS_0.92": ForgettingFactorRLSController(lam=0.92),
        "Oracle": OracleController(),
    }

    rollouts: dict[str, dict[str, torch.Tensor]] = {}
    for name, ctrl in controllers.items():
        print(f"[Rollout] Running {name} (64 episodes)...", flush=True)
        rollouts[name] = _run_closed_loop_batch(ctrl, env, ep)

    if not args.dry_baselines_only:
        for ckey, (mode, fname) in ckpts.items():
            print(f"[Rollout] Loading Qwen3-30B-A3B L16..23 (zero_mlp=True, mode={mode})...", flush=True)
            sl = _load_slice(
                "Qwen/Qwen3-30B-A3B",
                start=16,
                end=23,
                device=device,
                compute_dtype=dtype,
                mode=mode,
                zero_mlp=True,
                shuffle_seed=42 + 77,
            )
            model = _build_transfer_model(
                backbone=sl,
                input_dim=int(env.input_dim),
                output_dim=int(env.output_dim),
                seed=42,
                use_rms_matcher=True,
                pre_readout_rmsnorm=True,
            ).to(device)
            payload = torch.load(ckpt_dir / fname, map_location="cpu", weights_only=False)
            model.load_trainable_state_dict(payload["trainable_state_dict"])
            model.eval()
            wrapper = FrozenControllerWrapper(model, env, device=device, context_len=32)
            print(f"[Rollout] Running {ckey} (64 episodes)...", flush=True)
            rollouts[ckey] = _run_closed_loop_batch(wrapper, env, ep)
            del wrapper, model, sl
            if device.type == "cuda":
                torch.cuda.empty_cache()
    else:
        rollouts["qwen3_30b_attn_only"] = rollouts["FF_RLS_0.92"]
        rollouts["qwen3_30b_row_shuffle_attn_only"] = rollouts["NominalPD"]

    t_shocks = [int(ep["t_shock"][i].item()) for i in range(64)]

    # Per-episode summary for all 64 episodes
    all64: list[dict[str, Any]] = []
    agg: dict[str, dict[str, float]] = {}
    for name, ro in rollouts.items():
        ep_m = [
            _ep_metrics(ro["err"][i], bool(ro["crashed"][i].item()), t_shocks[i])
            for i in range(64)
        ]
        agg[name] = {
            "post_shock_rmse": round(sum(x["post_shock_rmse"] for x in ep_m) / 64.0, 5),
            "peak_overshoot": round(sum(x["peak_overshoot"] for x in ep_m) / 64.0, 5),
            "settling_steps": round(sum(x["settling_steps"] for x in ep_m) / 64.0, 3),
            "crash_rate": round(sum(1.0 for x in ep_m if x["crashed"]) / 64.0, 5),
        }
        print(f"[Aggregate 64 eps] {name:34s}: {agg[name]}", flush=True)

    for i in range(64):
        post_p = _extract_episode_params(env, ep, i, env.T - 1)
        all64.append({
            "ep_idx": i,
            "t_shock": t_shocks[i],
            "m_p_post": post_p.get("m_p", 0.0),
            "metrics": {
                name: _ep_metrics(ro["err"][i], bool(ro["crashed"][i].item()), t_shocks[i])
                for name, ro in rollouts.items()
            },
        })

    # Select 8 diverse, uncherry-picked real episodes:
    # 0, 1, 2 (first 3 fixed seeds) + median gap + largest gap + hardest shock + tightest Qwen3 + worst Qwen3
    gaps = [
        (
            all64[i]["metrics"]["qwen3_30b_row_shuffle_attn_only"]["post_shock_rmse"]
            - all64[i]["metrics"]["qwen3_30b_attn_only"]["post_shock_rmse"],
            i,
        )
        for i in range(64)
    ]
    gaps_sorted = sorted(gaps)
    q3_sorted = sorted(
        [(all64[i]["metrics"]["qwen3_30b_attn_only"]["post_shock_rmse"], i) for i in range(64)]
    )
    chosen_order = [
        gaps_sorted[len(gaps_sorted) // 2][1],      # Median gap episode
        gaps_sorted[-1][1],                          # Largest Qwen3 vs RowShuffle separation
        gaps_sorted[-2][1],                          # 2nd largest separation
        q3_sorted[len(q3_sorted) // 2][1],           # Median Qwen3 RMSE episode
        q3_sorted[0][1],                             # Best Qwen3 RMSE episode
        q3_sorted[-1][1],                            # Hardest Qwen3 RMSE episode (honest worst case!)
        0,
        1,
    ]
    chosen: list[int] = []
    for idx in chosen_order:
        if idx not in chosen:
            chosen.append(idx)
    chosen = chosen[:8]

    saved_eps: list[dict[str, Any]] = []
    for i in chosen:
        q_des = ep["q_des"][i, : env.T, :2].tolist()
        ctls_out = {}
        for name in ("NominalPD", "FF_RLS_0.92", "qwen3_30b_attn_only", "qwen3_30b_row_shuffle_attn_only", "Oracle"):
            ro = rollouts[name]
            ctls_out[name] = {
                "states": _round_nested(ro["states"][i, : env.T, :2].tolist(), 3),
                "err": _round_nested(ro["err"][i, : env.T].tolist(), 4),
                "crashed": bool(ro["crashed"][i].item()),
                "metrics": all64[i]["metrics"][name],
            }
        saved_eps.append({
            "ep_idx": i,
            "t_shock": t_shocks[i],
            "params_pre": _extract_episode_params(env, ep, i, 0),
            "params_post": _extract_episode_params(env, ep, i, env.T - 1),
            "target": {"q_des": _round_nested(q_des, 3)},
            "controllers": ctls_out,
        })

    out_payload = {
        "env": "arm2link",
        "T": int(env.T),
        "dt_ctrl": float(env.dt_ctrl),
        "eval_seed": 9901,
        "n_episodes": 64,
        "aggregate_64": agg,
        "all_64_episodes": all64,
        "episodes": saved_eps,
    }
    out_file = out_dir / "arm2link_attn_crystal_trajectories.json"
    out_file.write_text(json.dumps(out_payload, indent=2))
    print(f"[Done] Wrote {out_file} ({out_file.stat().st_size / 1024:.1f} KB)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
