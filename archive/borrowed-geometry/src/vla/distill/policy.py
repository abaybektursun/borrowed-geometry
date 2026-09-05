"""SmolVLAStudent → run_libero_eval-compatible policy adapter.

run_libero_eval (src/vla/eval_libero.py) calls policy.predict_chunk(
image_uint8, state=..., instruction=...) and expects a numpy [H, 7] chunk.

This adapter wraps a trained SmolVLAStudent checkpoint and provides that
API. Action outputs go through lerobot's make_pre_post_processors so the
chunk is properly unnormalized — the path that validated 63.33% on
HuggingFaceVLA/smolvla_libero in [R47].
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from src.vla.policies.base import VLAPolicy
from src.vla.distill.student import SmolVLAStudent


class SmolVLADistillPolicy(VLAPolicy):
    """Loads V1 or V2 SmolVLA checkpoint, exposes predict_chunk for run_libero_eval."""

    def __init__(
        self,
        checkpoint_path: str,
        action_dim: int = 7,
        action_horizon: int = 10,
        device: str = "cuda",
        image_key: str = "observation.images.image",
        use_ckpt_stats: bool = True,
        force_single_cam: bool = False,
    ):
        from lerobot.policies import make_pre_post_processors

        self.device = device
        self.action_dim = action_dim
        self.action_horizon = action_horizon
        self.image_key = image_key
        self.slice_start = -1
        self.slice_end = -1

        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
        self.config = ckpt.get("config", {})
        chunk_size = int(self.config.get("chunk_size", action_horizon))
        self.chunk_size = chunk_size
        stats = ckpt.get("dataset_stats")
        if stats is None:
            raise RuntimeError(f"checkpoint {checkpoint_path} missing dataset_stats")
        student_ckpt = self.config.get("student_checkpoint", "lerobot/smolvla_base")
        print(f"[policy] init from {student_ckpt} use_ckpt_stats={use_ckpt_stats}")

        student_kw = {"dataset_stats": stats} if use_ckpt_stats else {}
        self.student = SmolVLAStudent(
            student_ckpt, action_dim=action_dim, state_dim=8, **student_kw,
        )
        self.student.policy.config.chunk_size = chunk_size
        self.student.policy.config.n_action_steps = chunk_size
        # If LoRA-trained, wrap lm_expert with peft adapter structure first
        if self.config.get("use_lora", False):
            from peft import LoraConfig, get_peft_model
            r = int(self.config.get("lora_r", 16))
            alpha = int(self.config.get("lora_alpha", 32))
            lora_cfg = LoraConfig(
                r=r, lora_alpha=alpha, lora_dropout=0.0,
                target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                "gate_proj", "up_proj", "down_proj"],
                bias="none",
            )
            self.student.policy.model.vlm_with_expert.lm_expert = get_peft_model(
                self.student.policy.model.vlm_with_expert.lm_expert, lora_cfg,
            )
            print(f"[policy] wrapped lm_expert with LoRA r={r} α={alpha} for eval")
        self.student.policy.load_state_dict(ckpt["policy"])
        self.student.eval()
        self.student.to(device)

        # Three stats sources:
        #   use_ckpt_stats=True: use the dataset_stats from the ckpt (our training stats).
        #   False + student_ckpt is an HF repo: load preprocessor from that repo
        #     (matches [R47] eval_pub_normalized path).
        if use_ckpt_stats:
            pp_kw = {"dataset_stats": stats}
        else:
            pp_kw = {"pretrained_path": student_ckpt}
        self.preprocessor, self.postprocessor = make_pre_post_processors(
            self.student.policy.config, **pp_kw,
        )

        cfg = self.student.policy.config
        self.max_action_dim = int(cfg.max_action_dim)
        self.max_state_dim = int(cfg.max_state_dim)
        self.s_dim = int(cfg.robot_state_feature.shape[0])
        # Signal to run_libero_eval — pass wrist_uint8 if model has ≥2 image slots,
        # unless force_single_cam=True (for ckpts trained with image=image2=agent).
        self.image_keys = list(self.student.policy.config.image_features.keys())
        self.needs_wrist_image = (len(self.image_keys) >= 2) and not force_single_cam
        print(f"[policy] loaded {checkpoint_path} chunk={chunk_size} "
              f"max_action_dim={self.max_action_dim} s_dim={self.s_dim} "
              f"image_keys={self.image_keys} needs_wrist={self.needs_wrist_image}")

    @torch.no_grad()
    def predict_chunk(
        self, image_uint8: np.ndarray,
        state: np.ndarray | None = None,
        instruction: str | None = None,
        wrist_uint8: np.ndarray | None = None,
    ) -> np.ndarray:
        """Returns action chunk [chunk_size, action_dim] in numpy."""
        def _to_chw(arr: np.ndarray) -> torch.Tensor:
            t = torch.from_numpy(arr.astype(np.float32) / 255.0)
            return t.permute(2, 0, 1).unsqueeze(0).to(self.device)

        img = _to_chw(image_uint8)
        wrist = _to_chw(wrist_uint8) if wrist_uint8 is not None else img

        s = np.zeros(self.s_dim, dtype=np.float32)
        if state is not None:
            s[:min(len(state), self.s_dim)] = state[:self.s_dim]
        state_t = torch.from_numpy(s).unsqueeze(0).to(self.device)

        instr = instruction or ""
        lang_ids, lang_mask = self.student.tokenize_tasks([instr], self.device)
        batch = {
            "observation.state": state_t,
            "task": [instr],
            "observation.language.tokens":         lang_ids,
            "observation.language.attention_mask": lang_mask,
        }
        # Fill image_keys[0] with agent view, image_keys[1] with wrist (if any),
        # image_keys[2:] with agent view as fallback.
        for i, k in enumerate(self.image_keys):
            if i == 1:
                batch[k] = wrist
            else:
                batch[k] = img
        batch = self.preprocessor(batch)
        chunk = self.student.get_action_chunk(batch)
        chunk = self.postprocessor(chunk)
        return chunk[0].detach().cpu().numpy().astype(np.float32)
