#!/usr/bin/env python3
"""Post-hoc Circuit-Depth Profile & Early-Split Rigid Procrustes for Exp 17H (ALiBi vs RoPE/NoPE/Abs-PE).

Diagnoses the 5-layer depth acceleration of ALiBi (peak induction at L4 vs L9 for RoPE/NoPE/Abs-PE)
and tests circuit-aligned early-split airtight Rigid Procrustes (split_alibi in {2, 3} vs split_other in {5, 7})
on persisted 100M checkpoints from Exp 17H.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import torch

from studies.borrowed_geometry.experiments.exp17h_positional_symmetry_genesis import (
    PE_VARIANTS,
    FrozenPESlice,
    PositionalSymmetryLM,
    _alibi_slopes,
    _fit_and_eval_adapter,
)
from studies.borrowed_geometry.lib.exp9_compiler import CompilerConfig, _apply_rope
from studies.borrowed_geometry.lib.exp17_schema import SCHEMA_VERSION, atomic_write_json
from studies.borrowed_geometry.lib.exp17a_physics import evaluate_airtight_stitch, strip_non_json
from studies.borrowed_geometry.lib.tasks import InContextLinearRegressionTask


@torch.no_grad()
def probe_layer_depth_profiles(
    ckpt_dir: Path,
    cfg: CompilerConfig,
    seed: int,
) -> dict[str, Any]:
    torch.manual_seed(42)
    seq = torch.randint(10, 4000, (16, 32))
    x_rep = torch.cat([seq, seq], dim=1)  # [16, 64]
    B, T = x_rep.shape
    inv_freq = 1.0 / (cfg.rope_theta ** (torch.arange(0, cfg.head_dim, 2, dtype=torch.float32) / cfg.head_dim))
    freqs = torch.outer(torch.arange(T, dtype=torch.float32), inv_freq)
    emb = torch.cat([freqs, freqs], dim=-1)
    cos, sin = emb.cos()[None, None, :, :], emb.sin()[None, None, :, :]
    causal = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)
    idx_t = torch.arange(1, T)
    idx_i = torch.arange(32, 63)

    profiles: dict[str, Any] = {}
    for v in PE_VARIANTS:
        cp = ckpt_dir / f"{v}_s{seed}_final.pt"
        if not cp.is_file():
            continue
        m = PositionalSymmetryLM(cfg, pe_variant=v, init_seed=seed).eval()
        m.load_state_dict(torch.load(cp, map_location="cpu", weights_only=True))
        h0 = m.embed_tokens(x_rep)
        if v == "abs_learned" and m.pos_emb is not None:
            h0 = h0 + m.pos_emb(torch.arange(T))
        alibi_bias = None
        if v == "alibi":
            slopes = _alibi_slopes(cfg.n_heads, torch.device("cpu"))
            pos = torch.arange(T)
            rel = pos[None, :] - pos[:, None]
            alibi_bias = slopes.view(1, cfg.n_heads, 1, 1) * rel.view(1, 1, T, T)

        prof_v: dict[str, Any] = {}
        for tag, use_mlp in (("attn_only", False), ("intact", True)):
            h_cur = h0.clone()
            prev_l: list[float] = []
            ind_l: list[float] = []
            for blk in m.layers:
                hn = blk.norm1(h_cur)
                H, dh = cfg.n_heads, cfg.head_dim
                q = blk.q_proj(hn).view(B, T, H, dh).transpose(1, 2)
                k = blk.k_proj(hn).view(B, T, H, dh).transpose(1, 2)
                vv = blk.v_proj(hn).view(B, T, H, dh).transpose(1, 2)
                if v == "rope":
                    q = _apply_rope(q, cos, sin)
                    k = _apply_rope(k, cos, sin)
                scores = (q @ k.transpose(-2, -1)) * (dh ** -0.5)
                if alibi_bias is not None:
                    scores = scores + alibi_bias
                scores = scores.masked_fill(causal, float("-inf"))
                aw = torch.softmax(scores.float(), dim=-1)
                prev_h = aw[:, :, idx_t, idx_t - 1].mean(dim=(0, 2))
                ind_h = aw[:, :, idx_i, idx_i - 31].mean(dim=(0, 2))
                prev_l.append(float(prev_h.max().item()))
                ind_l.append(float(ind_h.max().item()))
                out = (aw.to(vv.dtype) @ vv).transpose(1, 2).contiguous().view(B, T, cfg.hidden_size)
                h_cur = h_cur + blk.o_proj(out)
                if use_mlp:
                    hm = blk.norm2(h_cur)
                    h_cur = h_cur + blk.down_proj(torch.nn.functional.silu(blk.gate_proj(hm)) * blk.up_proj(hm))
            prof_v[tag] = {
                "prev_by_layer": prev_l,
                "ind_by_layer": ind_l,
                "peak_prev_layer": int(max(range(len(prev_l)), key=lambda i: prev_l[i])),
                "peak_prev_val": float(max(prev_l)),
                "peak_ind_layer": int(max(range(len(ind_l)), key=lambda i: ind_l[i])),
                "peak_ind_val": float(max(ind_l)),
            }
        profiles[v] = prof_v
    return profiles


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt-dir", default="/tmp/exp17h_ckpts_mirror")
    p.add_argument("--out-path", default="studies/borrowed_geometry/results/exp17h_pe_genesis/layer_depth_and_alibi_stitch.json")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cpu")
    p.add_argument("--pairs", default="rope:2:7,rope:3:7")
    args = p.parse_args()

    cfg = CompilerConfig(
        n_layers=12, hidden_size=512, n_heads=8, head_dim=64, ffn_size=1376,
        vocab_size=4096, max_seq_len=512, rope_theta=10000.0, tie_word_embeddings=True,
    )
    ckpt_dir = Path(args.ckpt_dir)
    device = torch.device(args.device)

    print(f"[ALiBi-Depth] Probing 12-layer PrevToken & Induction profiles for seed={args.seed} ...", flush=True)
    profiles = probe_layer_depth_profiles(ckpt_dir, cfg, args.seed)
    for v, d in profiles.items():
        pi = d["intact"]
        print(
            f"  {v:11s}: intact peak_prev=L{pi['peak_prev_layer']} ({pi['peak_prev_val']:.3f}), "
            f"peak_ind=L{pi['peak_ind_layer']} ({pi['peak_ind_val']:.3f})",
            flush=True,
        )

    target_pairs: list[tuple[str, int, int]] = []
    for tok in str(args.pairs).split(","):
        tok = tok.strip()
        if not tok:
            continue
        o_name, sa_s, so_s = tok.split(":")
        target_pairs.append((o_name, int(sa_s), int(so_s)))
    needed_variants = ["alibi"] + sorted({o for o, _, _ in target_pairs})

    c1a_task = InContextLinearRegressionTask(d=8, noise_std=0.1)
    mods: dict[str, torch.nn.Module] = {}
    for v in needed_variants:
        cp = ckpt_dir / f"{v}_s{args.seed}_final.pt"
        if not cp.is_file():
            continue
        lm = PositionalSymmetryLM(cfg, pe_variant=v, init_seed=args.seed)
        lm.load_state_dict(torch.load(cp, map_location="cpu", weights_only=True))
        lm.eval()
        sl = FrozenPESlice.from_lm(lm, eval_pe_mode=v, compute_dtype=torch.float32).to(device)
        m, _ = _fit_and_eval_adapter(
            sl, c1a_task, device=device, train_steps=1000, batch_size=32,
            lr=1e-2, pre_readout_rmsnorm=True, seed=17861, dry=False,
        )
        mods[v] = m
        del lm

    stitches: dict[str, Any] = {}
    if "alibi" in mods:
        for other, sp_a, sp_o in target_pairs:
            if other not in mods:
                continue
            key = f"alibi_sp{sp_a}__vs__{other}_sp{sp_o}"
            print(f"[ALiBi-Stitch] Running {key} (n_perm=50) ...", flush=True)
            st = evaluate_airtight_stitch(
                mods["alibi"], mods[other], c1a_task, sp_a, sp_o,
                cal_length=16, test_length=64,
                n_cal=256, n_test=256, n_perm=50,
                device=device, batch_size=32,
            )
            ab_p = st["a_to_b"]["procrustes"]
            ba_p = st["b_to_a"]["procrustes"]
            print(
                f"  {key}: A->B proc={ab_p['stitched_mse']:.3f} (byp1={ab_p['byp1_mse']:.3f}, byp2={ab_p['byp2_mse']:.3f}, z={ab_p['perm_z']:+.1f}s, pass={ab_p['airtight_pass']}) | "
                f"B->A proc={ba_p['stitched_mse']:.3f} (byp1={ba_p['byp1_mse']:.3f}, byp2={ba_p['byp2_mse']:.3f}, z={ba_p['perm_z']:+.1f}s, pass={ba_p['airtight_pass']})",
                flush=True,
            )
            stitches[key] = {
                "split_alibi": sp_a,
                "split_other": sp_o,
                "other": other,
                "intact_alibi": float(st["intact_a"]),
                "intact_other": float(st["intact_b"]),
                "alibi_to_other_proc": ab_p,
                "other_to_alibi_proc": ba_p,
                "alibi_to_other_ridge": st["a_to_b"]["ridge"],
                "other_to_alibi_ridge": st["b_to_a"]["ridge"],
            }
            atomic_write_json(Path(args.out_path), strip_non_json({
                "schema_version": SCHEMA_VERSION,
                "seed": int(args.seed),
                "layer_depth_profiles": profiles,
                "alibi_early_split_stitches": stitches,
            }))

    payload = {
        "schema_version": SCHEMA_VERSION,
        "seed": int(args.seed),
        "layer_depth_profiles": profiles,
        "alibi_early_split_stitches": stitches,
    }
    atomic_write_json(Path(args.out_path), strip_non_json(payload))
    print(f"[ALiBi-Depth] Saved -> {args.out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
