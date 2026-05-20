# Latest-stable PyTorch policy: every image pins the current stable torch.
# Web-search the latest before bumping. No legacy parallel track. See
# memory entry feedback_latest_stable_pytorch.md.
# GPU policy: only B200 / H200. Never H100/A100/L40S (see feedback_most_powerful_gpu_only.md).
"""Shared Modal image base for all VLA experiments.

Pin every version exactly. Modal layer-caches images by recipe text; an
unpinned `>=X` lets pip resolve to a new release and silently bust the cache
(also: reproducibility risk). The base layer is identical across modal_vla,
modal_libero, modal_distill — they all share the heavy torch + transformers
load layers.

Helpers:
    vla_image_base(numpy_pin) -> Image
        Common Python + latest-stable torch + transformers + safe deps.
        Used by every app. Python 3.12 because lerobot main requires >=3.12
        and we don't fork the image for non-lerobot apps.
    add_local_repo(image) -> Image
        Mounts `src/` and `data/` into the container at `/repo/`.

Per-app extras (datasets, mujoco, libero, EGL) layer on top of this base.

When stable PyTorch ships a new release, bump TORCH_VERSION + TORCHVISION_VERSION
here. All apps pick it up; cached layers invalidate as expected.
"""
from __future__ import annotations

import modal

# Latest stable as of 2026-05-20 (PyTorch 2.12 released 2026-05-13).
# Update on every new stable release — no parallel "legacy" track.
TORCH_VERSION = "2.12.0"
TORCHVISION_VERSION = "0.27.0"
TRANSFORMERS_VERSION = ">=4.47,<6"
ACCELERATE_VERSION = ">=1.10,<2"
SAFETENSORS_VERSION = ">=0.5,<1"


def vla_image_base(numpy_constraint: str = "") -> modal.Image:
    """Common base. `numpy_constraint` is empty (newest) or `<2` (libero/robosuite).

    Python 3.12: required by lerobot main, fine for everything else.
    """
    return (
        modal.Image.debian_slim(python_version="3.12")
        .pip_install(
            f"torch=={TORCH_VERSION}",
            f"torchvision=={TORCHVISION_VERSION}",
            f"transformers{TRANSFORMERS_VERSION}",
            f"accelerate{ACCELERATE_VERSION}",
            f"safetensors{SAFETENSORS_VERSION}",
            f"numpy{numpy_constraint}",
            "Pillow",
        )
        .env({"PYTHONPATH": "/repo", "PYTHONUNBUFFERED": "1"})
    )


def add_local_repo(image: modal.Image) -> modal.Image:
    """Mount src/ and data/ into /repo/. Done last to avoid invalidating
    upstream layers when local code changes."""
    return image.add_local_dir("src", "/repo/src").add_local_dir("data", "/repo/data")
