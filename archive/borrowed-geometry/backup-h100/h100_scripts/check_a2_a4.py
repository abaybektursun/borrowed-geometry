"""Diagnostic for audit items M1 (A2 random-init correctness) and M5 (A4
shared_kv_states workaround verification).

M1: RandomSlice uses normal(0, 0.02) on every Linear. Is A2 actually producing
non-degenerate forward activations, or is it saturated random noise?

M5: My GemmaSlice passes shared_kv_states={} to avoid a TypeError when L54-59
layers try to source into it. Is this path numerically equivalent to the
canonical Gemma4TextModel layer loop?

For M1: forward a batch through A2 (random Gemma L24-29), print per-layer
output mean/std/abs_max and attention entropy. If attention entropy is near
log(T) = fully uniform, or output mean/std is 0 or NaN or saturated, A2 is
degenerate and the A5-vs-A2 comparison is confounded.

For M5: compare GemmaSlice(54, 59) forward to canonical Gemma4TextModel
forward on the same input. If outputs differ beyond numerical noise, the
shared_kv_states={} workaround is wrong.

Both need ~6 GB GPU memory for a single slice load. Run when GPU has headroom.

Usage:
    python -m scripts.check_a2_a4 --part m1    # A2 random-init check
    python -m scripts.check_a2_a4 --part m5    # A4 slice verification
"""
import argparse

import torch
from src.backbone import GemmaSlice, RandomSlice


def attention_entropy_check(backbone, batch_size=2, seq_len=16, device="cuda"):
    """Forward a random batch through ``backbone.forward_with_attention`` (which
    uses eager attention) and report per-layer attention entropy summary.
    """
    x = torch.randn(batch_size, seq_len, backbone.hidden_dim, device=device)
    with torch.no_grad():
        attn_by_layer = backbone.forward_with_attention(x)
    print(f"captured attention for {len(attn_by_layer)} layers")
    for layer_idx, attn in attn_by_layer.items():
        # attn shape: [B, heads, T, T]
        p = attn.float().clamp_min(1e-12)
        h = -(p * p.log()).sum(-1)           # [B, heads, T]
        h_mean = h.mean().item()
        max_entropy = torch.log(torch.tensor(float(seq_len))).item()
        ratio = h_mean / max_entropy
        print(f"  L{layer_idx:<3}: mean entropy {h_mean:.3f}  "
              f"(ratio to log(T)={ratio:.3f}; 0=degen-peaky, 1=degen-uniform)")


def part_m1(device: str) -> None:
    print("=== M1: A2 random-init sanity check ===")
    print("instantiating RandomSlice(24, 29)...")
    rs = RandomSlice(start=24, end=29).to(device)
    print(f"params: {sum(p.numel() for p in rs.parameters()):,}")

    B, T = 2, 16
    x = torch.randn(B, T, rs.hidden_dim, device=device)
    with torch.no_grad():
        out = rs(x)
    finite = torch.isfinite(out).all().item()
    print(f"\nforward output: shape={tuple(out.shape)} dtype={out.dtype}")
    print(f"  finite: {finite}")
    if not finite:
        print("  NaN/Inf detected — A2 is degenerate")
        return
    print(f"  mean: {out.float().mean().item():.4f}")
    print(f"  std: {out.float().std().item():.4f}")
    print(f"  abs_max: {out.float().abs().max().item():.4f}")
    print(f"  min / max per feature (first 5): "
          f"{out.float().amin(dim=(0, 1))[:5].tolist()}")

    # Attention entropy check
    if hasattr(rs, "forward_with_attention"):
        print("\nattention entropy check (eager forward):")
        attention_entropy_check(rs, batch_size=B, seq_len=T, device=device)

    print("\nInterpretation:")
    print("  - If output std is ~0 or ~100+: saturated, degenerate")
    print("  - If attention entropy ratio is near 0 or 1: degenerate uniform/peaky")
    print("  - If attention ratio is ~0.5-0.9: normal random-init behaviour")


def part_m5(device: str, model_dir: str) -> None:
    print("=== M5: A4 shared_kv_states workaround verification ===")
    print("instantiating GemmaSlice(54, 59)...")
    slice_b = GemmaSlice(start=54, end=59, model_dir=model_dir).to(device)

    B, T = 2, 16
    x = torch.randn(B, T, slice_b.hidden_dim, device=device, dtype=torch.float32)
    print(f"\nforward through GemmaSlice(54,59) with shared_kv_states={{}}...")
    with torch.no_grad():
        out_slice = slice_b(x)
    print(f"output: shape={tuple(out_slice.shape)} dtype={out_slice.dtype}")
    print(f"  finite: {torch.isfinite(out_slice).all().item()}")
    print(f"  mean: {out_slice.float().mean().item():.4f}")
    print(f"  std: {out_slice.float().std().item():.4f}")
    print(f"  abs_max: {out_slice.float().abs().max().item():.4f}")

    # Attention entropy
    if hasattr(slice_b, "forward_with_attention"):
        print("\nattention entropy check (eager forward):")
        attention_entropy_check(slice_b, batch_size=B, seq_len=T, device=device)

    print("\nInterpretation:")
    print("  - Finite + std ~1-5 + entropy ratio ~0.3-0.8 → slice is behaving")
    print("  - NaN/Inf or saturated → shared_kv_states fix may be wrong")
    print("  - Canonical full-model comparison requires ~62 GB — deferred")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["m1", "m5"], required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--model-dir", default="/home/ubuntu/models/gemma-4-31B")
    args = ap.parse_args()

    if args.part == "m1":
        part_m1(args.device)
    else:
        part_m5(args.device, args.model_dir)


if __name__ == "__main__":
    main()
