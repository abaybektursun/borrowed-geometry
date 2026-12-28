"""Static hardware catalog, strict accelerator validation, and budget defaults for Colab."""
from __future__ import annotations

import pathlib
from dataclasses import dataclass


# AWS S3 bridge defaults (must be stated explicitly on every boto3/aws call).
AWS_PROFILE = "fuelos"
AWS_REGION = "us-east-1"
S3_BUCKET = "pg-lineage-769063704696"
SSM_HF_TOKEN_PARAM = "/pg-lineage/hf-token"

# Compute-unit economics (Colab Pay-As-You-Go / Pro+ rolling 90-day FIFO clock).
USD_PER_CU = 0.10
FIFO_WINDOW_DAYS = 90

# Safety caps and defaults.
SMOKE_MAX_MINUTES = 15
SMOKE_MAX_HOURS = SMOKE_MAX_MINUTES / 60.0
SMOKE_MAX_CU = 5.0
DEFAULT_HOURS = 2.0
DEFAULT_IDLE_MIN = 20

# Local tracking and isolated CLI state directories (relative to worktree root).
RUNS_DIR = pathlib.Path("runs/colab")
STATE_DIR = RUNS_DIR / ".state"
SESSIONS_DIR = RUNS_DIR / "sessions"

# Official sanctioned Colab CLI binary location.
DEFAULT_COLAB_BIN = "/Users/abaybektursun/.local/bin/colab"


@dataclass(frozen=True)
class AcceleratorSpec:
    """Verified Colab CLI v0.8.0 accelerator metadata."""

    name: str
    kind: str  # "gpu" | "tpu" | "cpu"
    vram_gb: int
    cu_per_hr: float
    supports_high_mem: bool
    high_mem_default: bool
    notes: str

    @property
    def vram_per_cu(self) -> float:
        if self.cu_per_hr <= 0 or self.vram_gb <= 0:
            return 0.0
        return self.vram_gb / self.cu_per_hr

    @property
    def usd_per_hr(self) -> float:
        return self.cu_per_hr * USD_PER_CU


ACCELERATORS: dict[str, AcceleratorSpec] = {
    "G4": AcceleratorSpec(
        name="G4",
        kind="gpu",
        vram_gb=96,
        cu_per_hr=8.9,
        supports_high_mem=False,
        high_mem_default=False,
        notes="RTX PRO 6000 96 GB VRAM; highest single-GPU VRAM on Colab (~10.8 GB/CU).",
    ),
    "A100": AcceleratorSpec(
        name="A100",
        kind="gpu",
        vram_gb=80,
        cu_per_hr=7.0,
        supports_high_mem=True,
        high_mem_default=True,
        notes="A100 80 GB with --high-mem (~11.4 GB/CU).",
    ),
    "L4": AcceleratorSpec(
        name="L4",
        kind="gpu",
        vram_gb=24,
        cu_per_hr=2.0,
        supports_high_mem=False,
        high_mem_default=False,
        notes="L4 24 GB VRAM; strong mid-tier VRAM/CU (~12.0 GB/CU).",
    ),
    "H100": AcceleratorSpec(
        name="H100",
        kind="gpu",
        vram_gb=80,
        cu_per_hr=18.0,
        supports_high_mem=False,
        high_mem_default=False,
        notes="H100 80 GB VRAM; single machine shape (rejects --high-mem); highest FP8/BF16 throughput (~4.4 GB/CU).",
    ),
    "T4": AcceleratorSpec(
        name="T4",
        kind="gpu",
        vram_gb=16,
        cu_per_hr=1.3,
        supports_high_mem=True,
        high_mem_default=False,
        notes="T4 16 GB VRAM; lowest GPU burn rate (~12.3 GB/CU).",
    ),
    "V5E1": AcceleratorSpec(
        name="V5E1",
        kind="tpu",
        vram_gb=16,
        cu_per_hr=1.8,
        supports_high_mem=False,
        high_mem_default=False,
        notes="TPU v5e-1 (16 GB HBM); single machine shape.",
    ),
    "V6E1": AcceleratorSpec(
        name="V6E1",
        kind="tpu",
        vram_gb=32,
        cu_per_hr=3.5,
        supports_high_mem=False,
        high_mem_default=False,
        notes="TPU v6e-1 (32 GB HBM); single machine shape.",
    ),
    "CPU": AcceleratorSpec(
        name="CPU",
        kind="cpu",
        vram_gb=0,
        cu_per_hr=0.08,
        supports_high_mem=True,
        high_mem_default=False,
        notes="CPU-only VM; minimal burn for smoke tests and data prep.",
    ),
}

VALID_GPUS: frozenset[str] = frozenset(k for k, v in ACCELERATORS.items() if v.kind == "gpu")
VALID_TPUS: frozenset[str] = frozenset(k for k, v in ACCELERATORS.items() if v.kind == "tpu")
VALID_ACCELERATORS: frozenset[str] = frozenset(ACCELERATORS.keys())

TIER_CANDIDATES: dict[str, list[str]] = {
    "best-vram": ["G4", "A100", "H100"],
    "fastest": ["H100", "G4", "A100"],
    "budget": ["L4", "T4", "A100"],
    "cpu": ["CPU"],
}


def validate_accelerator(name: str) -> AcceleratorSpec:
    """Validate an accelerator name strictly against the Colab v0.8.0 whitelist.

    The upstream `colab` CLI silently falls back to A100 when given an unrecognized
    `--gpu` value. This validator rejects unknown names loudly before invoking `colab`.
    """
    if not isinstance(name, str) or not name.strip():
        raise ValueError(
            f"Empty accelerator name; valid accelerators: {sorted(VALID_ACCELERATORS)}"
        )
    norm = name.strip().upper()
    if norm not in ACCELERATORS:
        raise ValueError(
            f"Unsupported Colab accelerator {name!r}. "
            f"Valid GPUs: {sorted(VALID_GPUS)}; valid TPUs: {sorted(VALID_TPUS)}; CPU: ['CPU']. "
            "Refusing to pass an unrecognized value because `colab` silently falls back to A100."
        )
    return ACCELERATORS[norm]


def validate_accelerator_list(names: str | list[str]) -> list[str]:
    """Validate a comma-separated string or list of accelerator names, preserving order."""
    if isinstance(names, str):
        raw = [part.strip() for part in names.split(",") if part.strip()]
    else:
        raw = [str(part).strip() for part in names if str(part).strip()]
    if not raw:
        raise ValueError("Accelerator list is empty.")
    validated: list[str] = []
    seen: set[str] = set()
    for item in raw:
        spec = validate_accelerator(item)
        if spec.name not in seen:
            validated.append(spec.name)
            seen.add(spec.name)
    return validated


def select_accelerators(
    min_vram_gb: int | None = None,
    tier: str | None = None,
) -> list[str]:
    """Return ordered fallback candidates matching VRAM requirement and/or tier."""
    if min_vram_gb is not None:
        if min_vram_gb < 0:
            raise ValueError(f"min_vram_gb must be >= 0, got {min_vram_gb}")
        if min_vram_gb > 96:
            raise ValueError(
                f"min_vram_gb={min_vram_gb} exceeds maximum single Colab GPU VRAM (96 GB on G4)."
            )

    if tier is not None:
        key = tier.strip().lower()
        if key not in TIER_CANDIDATES:
            raise ValueError(
                f"Unknown tier {tier!r}; valid tiers: {sorted(TIER_CANDIDATES.keys())}"
            )
        candidates = list(TIER_CANDIDATES[key])
        if min_vram_gb is not None:
            candidates = [c for c in candidates if ACCELERATORS[c].vram_gb >= min_vram_gb]
            if not candidates:
                raise ValueError(
                    f"No accelerator in tier {tier!r} satisfies min_vram_gb={min_vram_gb}."
                )
        return candidates

    if min_vram_gb is None:
        return ["L4", "T4", "A100"]
    if min_vram_gb >= 80:
        return ["G4", "A100", "H100"]
    if min_vram_gb >= 48:
        return ["A100", "G4", "H100"]
    if min_vram_gb >= 20:
        return ["L4", "A100", "G4"]
    if min_vram_gb >= 12:
        return ["L4", "T4", "A100"]
    if min_vram_gb > 0:
        return ["T4", "L4", "A100"]
    return ["CPU"]


def should_use_high_mem(accel_name: str, explicit_high_mem: bool | None) -> bool:
    """Resolve whether to pass `--high-mem` for an accelerator."""
    spec = validate_accelerator(accel_name)
    if explicit_high_mem is False:
        return False
    if explicit_high_mem is True:
        return spec.supports_high_mem
    return spec.high_mem_default


def estimate_cu(accel_name: str, hours: float) -> float:
    """Estimate compute units required for running `accel_name` for `hours`."""
    if hours <= 0:
        raise ValueError(f"hours must be > 0, got {hours}")
    spec = validate_accelerator(accel_name)
    return round(spec.cu_per_hr * hours, 4)


def ranked_by_vram_per_cu() -> list[AcceleratorSpec]:
    """Return accelerators sorted by VRAM-per-CU descending (CPU last)."""
    return sorted(
        ACCELERATORS.values(),
        key=lambda s: (s.kind != "cpu", s.vram_per_cu, s.vram_gb),
        reverse=True,
    )
