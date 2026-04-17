"""Collect mean/std of hidden-state INPUT to DINOv2 layer 4.

One-time offline job. Loads DINOv2-base, forwards random images,
captures the hidden state at the entry to layer 4, and saves per-feature
mean/std (shape [768]) to ``data/dino_stats.pt``.

Run on H100:
    ~/gemma4/bin/python -m scripts.calibrate_stats_dino
"""
import os

import torch
from transformers import Dinov2Model

TARGET_LAYER = 4
OUT_PATH = "data/dino_stats.pt"
MODEL_NAME = "facebook/dinov2-base"


def main() -> None:
    print(f"loading {MODEL_NAME}...")
    model = Dinov2Model.from_pretrained(MODEL_NAME)
    model.eval()
    model.to("cuda:0")

    # Generate random "image" pixel values — DINOv2 expects [B, C, H, W]
    # Using 16 random 224×224 images for calibration
    print("generating random images for calibration...")
    pixel_values = torch.randn(16, 3, 224, 224, device="cuda:0")

    print("forward with output_hidden_states=True...")
    with torch.no_grad():
        out = model(pixel_values=pixel_values, output_hidden_states=True)

    hs = out.hidden_states
    # hs[0] = patch embedding output; hs[i] = output of layer i-1 = input to layer i
    print(f"  hidden_states: {len(hs)} tensors, first shape {tuple(hs[0].shape)}")

    # Layer 4 input = hs[TARGET_LAYER] (output of layer 3)
    x = hs[TARGET_LAYER].float()  # [B, num_patches+1, 768]
    # Flatten batch and sequence dims
    x = x.reshape(-1, x.shape[-1])  # [B*T, 768]
    print(f"  L{TARGET_LAYER} input: {tuple(x.shape)} mean={x.mean():.4f} std={x.std():.4f}")

    mean_ref = x.mean(dim=0)  # [768]
    std_ref = x.std(dim=0)    # [768]
    print(
        f"  per-feature: mean [{mean_ref.min():.3f}, {mean_ref.max():.3f}]  "
        f"std [{std_ref.min():.3f}, {std_ref.max():.3f}]"
    )

    os.makedirs("data", exist_ok=True)
    torch.save(
        {"mean_ref": mean_ref.cpu(), "std_ref": std_ref.cpu(),
         "layer": TARGET_LAYER, "n_samples": x.shape[0],
         "model": MODEL_NAME},
        OUT_PATH,
    )
    print(f"\nwrote {OUT_PATH}")


if __name__ == "__main__":
    main()
