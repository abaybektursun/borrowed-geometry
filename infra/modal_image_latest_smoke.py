# GPU policy: only B200 / H200. Never H100, A100, L40S, or lower tier.
# Per project agreement — most powerful Modal GPU only.
"""Smoke test the latest-stable shared image (vla_image_base).

Verifies Gemma 4 full forward works on the proper multimodal schema
([V32]) with the currently pinned versions in `infra/image_base.py`.
Useful after bumping TORCH_VERSION etc. to catch breakage early.

Usage:
    modal run -m infra.modal_image_latest_smoke::smoke
"""
from __future__ import annotations

import modal

from infra.image_base import vla_image_base, add_local_repo

APP_NAME = "ntm-vla-image-latest-smoke"
image = add_local_repo(vla_image_base())

vol_gemma = modal.Volume.from_name("gemma-4-31b", create_if_missing=False)
VOLUMES = {"/vol/weights": vol_gemma}
GEMMA = "/vol/weights"
hf_secret = modal.Secret.from_name("hf-token")
app = modal.App(APP_NAME, image=image, secrets=[hf_secret])


@app.function(gpu=["B200", "H200"], volumes=VOLUMES, timeout=60 * 15)
def gemma_proper_fwd_latest() -> dict:
    """Full Gemma 4 forward on proper schema using torch 2.12 + transformers 5.x.
    Mirrors infra/modal_libero.py::schema_fwd_proper but on the latest image.
    """
    import torch
    import transformers
    print(f"[latest] torch={torch.__version__} transformers={transformers.__version__}")
    print(f"[latest] cuda={torch.cuda.is_available()} device={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'}")

    import numpy as np
    from PIL import Image
    from transformers import AutoModel, AutoProcessor

    processor = AutoProcessor.from_pretrained(GEMMA)
    model = AutoModel.from_pretrained(
        GEMMA, torch_dtype=torch.bfloat16, device_map="cuda",
    )
    print(f"[latest] model={type(model).__name__} "
          f"n_text_layers={len(model.language_model.layers)}")

    dummy = Image.fromarray(np.full((224, 224, 3), 128, dtype=np.uint8))
    txt = "<|image|>pick up the black bowl on the cookie box"
    inputs = processor(text=txt, images=[dummy], return_tensors="pt")
    print(f"[latest] input_ids len={inputs['input_ids'].shape[1]}")
    moved = {}
    for k, v in inputs.items():
        if torch.is_tensor(v):
            moved[k] = v.to("cuda")
            if k == "pixel_values":
                moved[k] = moved[k].to(torch.bfloat16)
    with torch.no_grad():
        out = model(**moved, output_hidden_states=True)
    hs = out.hidden_states
    target = hs[29]
    print(f"[latest] hs[29] shape={tuple(target.shape)} mean={target.float().mean().item():.4f} std={target.float().std().item():.4f}")
    return {
        "ok": True,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "seq_len": int(target.shape[1]),
        "hidden_dim": int(target.shape[-1]),
    }


@app.local_entrypoint()
def smoke():
    print(gemma_proper_fwd_latest.remote())
