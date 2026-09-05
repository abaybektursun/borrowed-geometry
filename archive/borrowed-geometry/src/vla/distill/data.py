"""Dataset for distillation: pairs teacher cache with LIBERO chunks.

Reads from /vol/cache/libero_v1_proper/:
  pre_slice_L29.pt           [N, max_T, 5376] bf16 — teacher Gemma 4 L29 hs
  pre_slice_image_mask_L29.pt [N, max_T]      bool — image token positions
  actions.pt                 [N, H, 7]        f32  — LIBERO action chunks
  states.pt                  [N, 8]           f32  — robot state at chunk start
  task_indices.pt            [N]              i32  — for instruction lookup
  images.pt                  [N, 256, 256, 3] u8   — chunk-start frame (added by cache_images)

LIBERO task instructions are pulled from the libero benchmark by task_id.

Returns per __getitem__: dict with
  teacher_hs:       [max_T, 5376] bf16
  teacher_img_mask: [max_T]       bool
  image:            [3, 256, 256] f32 (0..1)
  state:            [8]           f32
  action:           [H, 7]        f32
  instruction:      str
"""
from __future__ import annotations

import json
from pathlib import Path

import torch
from torch.utils.data import Dataset


def _load_libero_task_instructions(task_suite: str = "libero_spatial") -> dict[int, str]:
    """Map task_index -> language instruction. Cheap (no MuJoCo)."""
    from libero.libero import benchmark as libero_benchmark
    bench = libero_benchmark.get_benchmark_dict()[task_suite]()
    return {i: bench.get_task(i).language for i in range(bench.n_tasks)}


class DistillDataset(Dataset):
    """Maps a chunk index → (teacher hs, image, action, state, instruction)."""

    def __init__(
        self,
        cache_dir: str,
        slice_layer: int = 29,
        task_suite: str = "libero_spatial",
        n_limit: int | None = None,
    ):
        self.cache_dir = Path(cache_dir)
        meta = json.loads((self.cache_dir / "metadata_proper.json").read_text())
        self.meta = meta
        self.max_T = int(meta["max_T"])

        L = slice_layer
        self.teacher_hs = torch.load(
            self.cache_dir / f"pre_slice_L{L:02d}.pt",
            map_location="cpu", weights_only=False,
        )  # [N, max_T, 5376] bf16
        self.teacher_img_mask = torch.load(
            self.cache_dir / f"pre_slice_image_mask_L{L:02d}.pt",
            map_location="cpu", weights_only=False,
        )  # [N, max_T] bool
        self.actions = torch.load(
            self.cache_dir / "actions.pt",
            map_location="cpu", weights_only=False,
        )  # [N, H, 7]
        self.states = torch.load(
            self.cache_dir / "states.pt",
            map_location="cpu", weights_only=False,
        )  # [N, 8]
        self.task_indices = torch.load(
            self.cache_dir / "task_indices.pt",
            map_location="cpu", weights_only=False,
        )  # [N]
        self.images = torch.load(
            self.cache_dir / "images.pt",
            map_location="cpu", weights_only=False,
        )  # [N, 256, 256, 3] u8
        wrist_path = self.cache_dir / "wrist_images.pt"
        if wrist_path.exists():
            self.wrist_images = torch.load(
                wrist_path, map_location="cpu", weights_only=False,
            )  # [N, 256, 256, 3] u8
        else:
            self.wrist_images = None

        self.instructions = _load_libero_task_instructions(task_suite)

        N = self.teacher_hs.shape[0]
        if n_limit is not None:
            N = min(N, n_limit)
        self.N = N

    def __len__(self) -> int:
        return self.N

    def __getitem__(self, idx: int) -> dict:
        img_u8 = self.images[idx]  # [256, 256, 3] u8
        img = img_u8.permute(2, 0, 1).float() / 255.0
        ti = int(self.task_indices[idx].item())
        out = {
            "teacher_hs":       self.teacher_hs[idx],
            "teacher_img_mask": self.teacher_img_mask[idx],
            "image":            img,
            "state":            self.states[idx],
            "action":           self.actions[idx],
            "instruction":      self.instructions.get(ti, ""),
        }
        if self.wrist_images is not None:
            w_u8 = self.wrist_images[idx]
            out["wrist_image"] = w_u8.permute(2, 0, 1).float() / 255.0
        return out


def collate_distill(batch: list[dict]) -> dict:
    """Stack tensors; keep instruction as list of strings (SmolVLA expects this)."""
    out = {
        "teacher_hs":       torch.stack([b["teacher_hs"] for b in batch]),
        "teacher_img_mask": torch.stack([b["teacher_img_mask"] for b in batch]),
        "image":            torch.stack([b["image"] for b in batch]),
        "state":            torch.stack([b["state"] for b in batch]),
        "action":           torch.stack([b["action"] for b in batch]),
        "instruction":      [b["instruction"] for b in batch],
    }
    if "wrist_image" in batch[0]:
        out["wrist_image"] = torch.stack([b["wrist_image"] for b in batch])
    return out


def compute_libero_dataset_stats(cache_dir: str) -> dict:
    """Compute mean/std for state and action from cached LIBERO chunks.

    Returns dict matching lerobot's DatasetStats format expected by
    SmolVLAPolicy.from_pretrained(dataset_stats=...). Action shape in cache
    is [N, H, 7] — flatten H*N before mean/std.
    """
    from pathlib import Path
    p = Path(cache_dir)
    actions = torch.load(p / "actions.pt", map_location="cpu", weights_only=False)
    states  = torch.load(p / "states.pt",  map_location="cpu", weights_only=False)
    # actions: [N, H, 7] → flatten to [N*H, 7]
    a_flat = actions.float().reshape(-1, actions.shape[-1])
    s_flat = states.float()  # [N, 8]
    return {
        "action": {
            "mean": a_flat.mean(dim=0),
            "std":  a_flat.std(dim=0).clamp_min(1e-6),
            "min":  a_flat.min(dim=0).values,
            "max":  a_flat.max(dim=0).values,
            "count": torch.tensor(a_flat.shape[0]),
        },
        "observation.state": {
            "mean": s_flat.mean(dim=0),
            "std":  s_flat.std(dim=0).clamp_min(1e-6),
            "min":  s_flat.min(dim=0).values,
            "max":  s_flat.max(dim=0).values,
            "count": torch.tensor(s_flat.shape[0]),
        },
    }
