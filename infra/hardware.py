"""GPU priority list + fallback algorithm for Modal allocation.

See research/2026-04-27_modal_infra_plan.md §5.
"""

from __future__ import annotations


# (modal_gpu_name, vram_gb, $/hr listed on Modal pricing as of 2026-04-27)
GPU_PRIORITY: list[tuple[str, int, float]] = [
    ("B200",      192, 6.25),
    ("H200",      141, 4.54),
    ("H100",       80, 3.95),
    ("A100-80GB",  80, 2.50),
    ("L40S",       48, 1.95),
    ("A100-40GB",  40, 2.10),
]

# Walker2d compile_backbone hit ~14 GB on L40S; 24 GB safe margin.
# A10/L4/T4 disqualified.
MIN_VRAM_GB = 24


def pick_gpu(attempted: list[str], min_vram_gb: int = MIN_VRAM_GB) -> str | None:
    """Return next GPU to try, or None if priority list exhausted.

    Args:
        attempted: GPUs already tried this submit cycle.
        min_vram_gb: hard floor; GPU must have at least this VRAM.
    """
    for name, vram, _rate in GPU_PRIORITY:
        if vram < min_vram_gb:
            continue
        if name in attempted:
            continue
        return name
    return None


def gpu_hourly_rate(name: str) -> float:
    """Look up Modal $/hr for a GPU name. Accepts both Modal short names
    (H100, B200, ...) and full CUDA device names ('NVIDIA H100 80GB HBM3').
    Returns 0.0 for 'auto' or 'unknown'. Raises KeyError on truly unknown."""
    if not name or name in ("auto", "unknown"):
        return 0.0
    # Try exact match first.
    for n, _vram, rate in GPU_PRIORITY:
        if n == name:
            return rate
    # Try substring match (e.g. 'NVIDIA H100 80GB HBM3' contains 'H100').
    upper = name.upper()
    for n, _vram, rate in GPU_PRIORITY:
        token = n.split("-")[0].upper()  # 'A100-80GB' → 'A100'
        if token in upper:
            return rate
    raise KeyError(f"unknown GPU name: {name}")


def normalize_gpu_name(cuda_name: str) -> str:
    """Map full CUDA device name to our short Modal name.
    'NVIDIA H100 80GB HBM3' → 'H100'."""
    upper = (cuda_name or "").upper()
    for n, _vram, _rate in GPU_PRIORITY:
        token = n.split("-")[0].upper()
        if token in upper:
            return n
    return cuda_name or "unknown"


def all_gpu_names() -> list[str]:
    return [n for n, _, _ in GPU_PRIORITY]
