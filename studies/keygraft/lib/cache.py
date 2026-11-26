"""Atomic (tmp -> os.replace) resumable checkpointing for KEYGRAFT.

Manages:
  - donor_bundle.pt
  - recip_acts.npz
  - align_maps.pt
  - arms/<arm_id>.json
  - arms/<arm_id>_per_fact.npz
  - arms/<arm_id>_samples.jsonl (strict \\n-only JSONL)

All writes go to a unique temporary file in the same directory, flush + fsync, and
atomically swap into place with os.replace() so interrupted GPU runs resume cleanly
without partial/corrupt files. Never silently swallows corrupt checkpoints.
"""

from __future__ import annotations

import json
import os
import re
import uuid
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np
import torch


_ARM_ID_RE = re.compile(r"^[A-Za-z0-9._-]+$")


def sanitize_arm_id(arm_id: str) -> str:
    """Validate and return a safe filename stem for an arm identifier."""
    if not arm_id or not isinstance(arm_id, str):
        raise ValueError(f"arm_id must be a non-empty string, got {arm_id!r}")
    if arm_id in (".", "..") or "/" in arm_id or "\\" in arm_id:
        raise ValueError(f"Unsafe arm_id '{arm_id}': path separators and dot-segments are forbidden")
    if not _ARM_ID_RE.match(arm_id):
        raise ValueError(
            f"Invalid arm_id '{arm_id}': only [A-Za-z0-9._-] characters are permitted"
        )
    return arm_id


def _make_tmp_path(target: Path) -> Path:
    target.parent.mkdir(parents=True, exist_ok=True)
    return target.parent / f".{target.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:10]}"


def _cleanup_tmp(tmp_path: Path) -> None:
    try:
        if tmp_path.exists():
            tmp_path.unlink()
    except OSError:
        pass


def _json_default(obj: Any) -> Any:
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        val = float(obj)
        if not np.isfinite(val):
            raise ValueError(f"Non-finite float {val} cannot be serialized to strict JSON")
        return val
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu().tolist()
    if isinstance(obj, (set, frozenset)):
        return sorted(obj)
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def atomic_write_bytes(path: str | Path, payload: bytes) -> Path:
    target = Path(path)
    tmp = _make_tmp_path(target)
    try:
        with open(tmp, "wb") as f:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, target)
    except Exception:
        _cleanup_tmp(tmp)
        raise
    return target


def atomic_write_json(path: str | Path, data: Any, indent: int = 2) -> Path:
    """Atomically write strict JSON (forbids NaN/Inf)."""
    serialized = json.dumps(
        data,
        indent=indent,
        sort_keys=True,
        allow_nan=False,
        default=_json_default,
    ) + "\n"
    return atomic_write_bytes(path, serialized.encode("utf-8"))


def load_json(path: str | Path) -> Any:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"JSON file not found: {p}")
    try:
        with open(p, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as exc:
        raise RuntimeError(f"Failed to load JSON checkpoint at {p}: {exc}") from exc


def atomic_write_jsonl(path: str | Path, records: Iterable[Mapping[str, Any]]) -> Path:
    """Atomically write strict \\n-only JSONL (escapes \\r, \\u2028, \\u2029 inside records)."""
    target = Path(path)
    tmp = _make_tmp_path(target)
    try:
        with open(tmp, "wb") as f:
            for rec in records:
                line = json.dumps(
                    rec,
                    ensure_ascii=True,
                    allow_nan=False,
                    separators=(",", ":"),
                    default=_json_default,
                )
                # ensure_ascii=True guarantees zero raw \r, \u2028, \u2029, or \n inside JSON strings.
                if "\n" in line or "\r" in line:
                    raise ValueError("Serialized JSONL line unexpectedly contains raw newline/CR")
                f.write((line + "\n").encode("utf-8"))
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, target)
    except Exception:
        _cleanup_tmp(tmp)
        raise
    return target


def atomic_save_torch(path: str | Path, obj: Any) -> Path:
    """Atomically save a PyTorch checkpoint via tmp -> fsync -> os.replace."""
    target = Path(path)
    tmp = _make_tmp_path(target)
    try:
        with open(tmp, "wb") as f:
            torch.save(obj, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, target)
    except Exception:
        _cleanup_tmp(tmp)
        raise
    return target


def load_torch(path: str | Path, map_location: str | torch.device = "cpu") -> Any:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"PyTorch checkpoint not found: {p}")
    try:
        return torch.load(p, map_location=map_location, weights_only=False)
    except Exception as exc:
        raise RuntimeError(f"Failed to load PyTorch checkpoint at {p}: {exc}") from exc


def atomic_save_npz(
    path: str | Path,
    arrays: Mapping[str, Any],
    compressed: bool = True,
) -> Path:
    """Atomically save a NumPy .npz archive (passes open binary handle to avoid .npz.npz bug).

    Rejects dtype=object arrays loudly so `load_npz(..., allow_pickle=False)` never crashes on
    resume. Plain lists/tuples of strings are normalized to fixed-width Unicode (`dtype=str`).
    """
    target = Path(path)
    tmp = _make_tmp_path(target)
    np_arrays: dict[str, np.ndarray] = {}
    for k, v in arrays.items():
        if isinstance(v, torch.Tensor):
            arr = v.detach().cpu().numpy()
        elif isinstance(v, np.ndarray):
            arr = v
        else:
            arr = np.asarray(v)

        if arr.dtype == object or arr.dtype.hasobject:
            flat = arr.reshape(-1).tolist()
            if all(isinstance(elem, str) for elem in flat):
                arr = np.asarray(flat, dtype=str).reshape(arr.shape)
            else:
                raise ValueError(
                    f"NPZ key '{k}' has dtype=object which cannot be loaded safely with "
                    "allow_pickle=False. Convert to a numeric or fixed-width string array, "
                    "or store heterogeneous metadata in the JSON sidecar."
                )
        np_arrays[k] = arr
    try:
        with open(tmp, "wb") as f:
            if compressed:
                np.savez_compressed(f, **np_arrays)
            else:
                np.savez(f, **np_arrays)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, target)
    except Exception:
        _cleanup_tmp(tmp)
        raise
    return target


def load_npz(path: str | Path) -> dict[str, np.ndarray]:
    """Load an .npz archive eagerly into a plain dict of NumPy arrays and close the file handle."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"NPZ checkpoint not found: {p}")
    try:
        with np.load(p, allow_pickle=False) as data:
            return {k: data[k] for k in data.files}
    except Exception as exc:
        raise RuntimeError(f"Failed to load NPZ checkpoint at {p}: {exc}") from exc


class KeygraftCache:
    """Resumable atomic checkpoint manager for a KEYGRAFT run directory."""

    def __init__(self, run_dir: str | Path, clean_stale_tmp: bool = False) -> None:
        self.run_dir = Path(run_dir)
        self.arms_dir = self.run_dir / "arms"
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.arms_dir.mkdir(parents=True, exist_ok=True)
        if clean_stale_tmp:
            self.cleanup_stale_tmp()

    def cleanup_stale_tmp(self) -> int:
        removed = 0
        for d in (self.run_dir, self.arms_dir):
            if not d.exists():
                continue
            for p in d.glob(".*.tmp.*"):
                if p.is_file():
                    p.unlink()
                    removed += 1
        return removed

    # --- Canonical paths ---

    @property
    def donor_bundle_path(self) -> Path:
        return self.run_dir / "donor_bundle.pt"

    @property
    def recip_acts_path(self) -> Path:
        return self.run_dir / "recip_acts.npz"

    @property
    def align_maps_path(self) -> Path:
        return self.run_dir / "align_maps.pt"

    def arm_json_path(self, arm_id: str) -> Path:
        safe = sanitize_arm_id(arm_id)
        return self.arms_dir / f"{safe}.json"

    def arm_per_fact_path(self, arm_id: str) -> Path:
        safe = sanitize_arm_id(arm_id)
        return self.arms_dir / f"{safe}_per_fact.npz"

    def arm_samples_jsonl_path(self, arm_id: str) -> Path:
        safe = sanitize_arm_id(arm_id)
        return self.arms_dir / f"{safe}_samples.jsonl"

    # --- Donor bundle ---

    def has_donor_bundle(self) -> bool:
        return self.donor_bundle_path.is_file()

    def save_donor_bundle(self, bundle: Any) -> Path:
        return atomic_save_torch(self.donor_bundle_path, bundle)

    def load_donor_bundle(self, map_location: str | torch.device = "cpu") -> Any:
        return load_torch(self.donor_bundle_path, map_location=map_location)

    # --- Recipient activations ---

    def has_recip_acts(self) -> bool:
        return self.recip_acts_path.is_file()

    def save_recip_acts(self, arrays: Mapping[str, Any], compressed: bool = True) -> Path:
        return atomic_save_npz(self.recip_acts_path, arrays, compressed=compressed)

    def load_recip_acts(self) -> dict[str, np.ndarray]:
        return load_npz(self.recip_acts_path)

    # --- Alignment maps ---

    def has_align_maps(self) -> bool:
        return self.align_maps_path.is_file()

    def save_align_maps(self, align_maps: Any) -> Path:
        return atomic_save_torch(self.align_maps_path, align_maps)

    def load_align_maps(self, map_location: str | torch.device = "cpu") -> Any:
        return load_torch(self.align_maps_path, map_location=map_location)

    # --- Per-arm checkpoints ---

    def has_arm_result(self, arm_id: str) -> bool:
        return self.arm_json_path(arm_id).is_file()

    def has_arm_per_fact(self, arm_id: str) -> bool:
        return self.arm_per_fact_path(arm_id).is_file()

    def is_arm_complete(self, arm_id: str, require_per_fact: bool = True) -> bool:
        if not self.has_arm_result(arm_id):
            return False
        if require_per_fact and not self.has_arm_per_fact(arm_id):
            return False
        return True

    def save_arm_result(
        self,
        arm_id: str,
        summary: Mapping[str, Any],
        per_fact: Mapping[str, Any] | None = None,
        samples: Iterable[Mapping[str, Any]] | None = None,
        compressed: bool = True,
    ) -> dict[str, Path]:
        """Atomically save arm outputs (per_fact & samples written BEFORE summary JSON commit marker)."""
        written: dict[str, Path] = {}
        if per_fact is not None:
            written["per_fact"] = atomic_save_npz(
                self.arm_per_fact_path(arm_id), per_fact, compressed=compressed
            )
        if samples is not None:
            written["samples"] = atomic_write_jsonl(self.arm_samples_jsonl_path(arm_id), samples)
        # Write summary JSON LAST so its presence acts as an atomic commit marker for the arm!
        written["json"] = atomic_write_json(self.arm_json_path(arm_id), dict(summary))
        return written

    def load_arm_result(self, arm_id: str) -> dict[str, Any]:
        return load_json(self.arm_json_path(arm_id))

    def load_arm_per_fact(self, arm_id: str) -> dict[str, np.ndarray]:
        return load_npz(self.arm_per_fact_path(arm_id))

    def list_completed_arms(self, require_per_fact: bool = False) -> list[str]:
        arms: list[str] = []
        if not self.arms_dir.exists():
            return arms
        for p in sorted(self.arms_dir.glob("*.json")):
            if p.name.startswith("."):
                continue
            arm_id = p.stem
            if require_per_fact and not self.has_arm_per_fact(arm_id):
                continue
            arms.append(arm_id)
        return arms

    def status(self) -> dict[str, Any]:
        return {
            "run_dir": str(self.run_dir),
            "has_donor_bundle": self.has_donor_bundle(),
            "has_recip_acts": self.has_recip_acts(),
            "has_align_maps": self.has_align_maps(),
            "completed_arms": self.list_completed_arms(require_per_fact=False),
            "completed_arms_with_per_fact": self.list_completed_arms(require_per_fact=True),
        }
