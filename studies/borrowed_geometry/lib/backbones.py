"""Model-agnostic frozen LLM slices and fair RoPE transformer baselines.

Fixes every structural confound identified in the archived codebase and Gate-2 audit:
  1. ``FrozenHFSlice.from_hf_model`` deep-copies sliced layers & ``rotary_emb`` so
     ``row_shuffle``, dtype casts, and device moves never mutate the caller's ``hf_model``.
  2. Keeps ``rotary_emb`` buffers in fp32 (only casts ``self.layers`` to ``compute_dtype``),
     forces ``eval()`` mode on frozen backbones, caches ``layer.forward`` signatures once
     in ``__init__``, handles per-layer sliding-window masks (Qwen3/Gemma2/Gemma4), and
     fails loud on unsupported KV-shared / PLE Gemma-4 slice boundaries.
  3. ``RoPETransformer`` includes real RoPE (configurable ``rope_base`` + optional
     ``position_ids`` for Ruoss-style randomized positions), standard ``1/sqrt(d_k)``
     SDPA, pre-RMSNorm, and SwiGLU — serving as both ``MT-RoPE`` and ``FRT-RoPE``.
"""
from __future__ import annotations

import contextlib
import copy
import gc
import hashlib
import inspect
import json
import math
import os
import re
import shutil
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as _torch_checkpoint
from torch import Tensor

# 32 diverse English snippets for opt-in InputStatsMatcher calibration (skip_bos=True).
CALIBRATION_TEXTS: tuple[str, ...] = (
    "The rapid expansion of orbital launch capacity has reshaped satellite communications globally.",
    "In linear algebra, every real symmetric matrix can be orthogonally diagonalized.",
    "After the heavy autumn rain, the river rose two meters above its limestone banks.",
    "def binary_search(arr, target): lo, hi = 0, len(arr) - 1; return lo",
    "During the fourteenth century, maritime trade linked Venice, Alexandria, and Bruges.",
    "Photosynthesis converts solar energy into chemical bonds stored inside glucose molecules.",
    "Please remember to verify the calibration offsets before starting the overnight batch.",
    "Although the symphony opened softly in D minor, the brass finale shook the hall.",
    "A hash table provides expected constant-time lookup when collisions remain bounded.",
    "Ocean currents redistribute equatorial heat toward higher latitudes across both hemispheres.",
    "The committee reviewed three proposals before voting unanimously to fund the bridge repair.",
    "Quantum tunneling allows alpha particles to escape nuclei despite the Coulomb barrier.",
    "Baking sourdough requires balancing hydration, ambient temperature, and wild yeast activity.",
    "By the time the train reached Zurich, snow had covered every platform roof.",
    "Gradient clipping prevents exploding updates when training deep recurrent or residual networks.",
    "Archaeologists uncovered bronze tools, ceramic amphorae, and carved ivory seals near the harbor.",
    "When comparing two estimators, variance and bias must be evaluated jointly on held-out data.",
    "The kestrel hovered effortlessly against the coastal wind before diving into the grass.",
    "Modern compilers apply loop unrolling, dead-code elimination, and register allocation passes.",
    "She folded the faded map carefully and tucked it inside her leather notebook.",
    "Plate tectonics explains both mid-ocean ridges and deep subduction trenches around the Pacific.",
    "Central banks adjust short-term policy rates to anchor inflation expectations over time.",
    "A balanced binary search tree maintains logarithmic height across arbitrary insertions and deletions.",
    "Freshly roasted coffee beans release carbon dioxide rapidly during the first forty-eight hours.",
    "In 1919, solar eclipse observations confirmed gravitational light bending predicted by relativity.",
    "The lighthouse beam swept steadily across the fog-shrouded channel every twelve seconds.",
    "Distributed consensus protocols must tolerate message delays, packet loss, and node restarts.",
    "Botanists cataloged forty distinct orchid species thriving along the cloud-forest canopy.",
    "Careful ablation studies separate genuine algorithmic transfer from accidental capacity advantages.",
    "The carpenter planed the oak tabletop until its grain shone smoothly under afternoon light.",
    "Antibiotic resistance emerges through natural selection whenever bacterial populations face pressure.",
    "Statistical mechanics bridges microscopic particle dynamics with macroscopic thermodynamic laws.",
)


# ---------------------------------------------------------------------------
# Optional input distribution calibration (opt-in ablation only)
# ---------------------------------------------------------------------------

class InputStatsMatcher(nn.Module):
    """Maps linear-encoded vectors onto a slice's native channel statistics."""

    def __init__(self, mean_ref: Tensor, std_ref: Tensor, learnable_affine: bool = True):
        super().__init__()
        if mean_ref.ndim != 1 or std_ref.shape != mean_ref.shape:
            raise ValueError(f"Expected matching 1D stats, got {mean_ref.shape}, {std_ref.shape}")
        self.register_buffer("mean_ref", mean_ref.detach().clone().float())
        self.register_buffer("std_ref", std_ref.detach().clone().float())
        if learnable_affine:
            self.gamma = nn.Parameter(torch.ones_like(self.mean_ref))
            self.beta = nn.Parameter(torch.zeros_like(self.mean_ref))
        else:
            self.register_parameter("gamma", None)
            self.register_parameter("beta", None)

    def forward(self, x: Tensor) -> Tensor:
        x_fp32 = x.float()
        var = x_fp32.var(dim=-1, keepdim=True, correction=0)
        x_norm = (x_fp32 - x_fp32.mean(dim=-1, keepdim=True)) * torch.rsqrt(var + 1e-6)
        out = x_norm * self.std_ref + self.mean_ref
        if self.gamma is not None:
            out = out * self.gamma + self.beta
        return out


class ScalarRMSMatcher(nn.Module):
    """Log-space 1-scalar RMS docking for strictly-frozen controllers."""

    def __init__(self, init_rms: float, eps: float = 1e-6, min_rms: float = 1e-3, max_rms: float = 50.0):
        super().__init__()
        if min_rms <= 0.0 or max_rms < min_rms:
            raise ValueError(f"Expected 0 < min_rms <= max_rms, got min_rms={min_rms}, max_rms={max_rms}")
        init_val = float(min(max(init_rms, min_rms), max_rms))
        self.log_gamma = nn.Parameter(torch.tensor(math.log(init_val), dtype=torch.float32))
        self.eps = float(eps)
        self.log_min = math.log(min_rms)
        self.log_max = math.log(max_rms)

    @property
    def gamma(self) -> Tensor:
        return torch.exp(self.log_gamma.clamp(self.log_min, self.log_max))

    def forward(self, x: Tensor) -> Tensor:
        xf = x.float()
        return xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps) * self.gamma


class _StopCalibration(Exception):
    pass


@torch.no_grad()
def calibrate_layer_stats(
    hf_model: nn.Module,
    input_ids_list: Sequence[Tensor],
    layer_idx: int,
    device: torch.device | str | None = None,
    skip_bos: bool = True,
) -> tuple[Tensor, Tensor]:
    """Capture exact (mean, std) of hidden states ENTERING ``layer_idx`` on real text.

    Early-stops right at ``layer_idx`` (never computing later layers or huge vocab
    logits) and skips position 0 by default to avoid BOS attention-sink outliers.
    """
    layers = _get_decoder_layers(hf_model)
    captured: list[Tensor] = []

    def _pre_hook(_mod, args, kwargs):
        t = args[0] if args else kwargs["hidden_states"]
        if skip_bos and t.ndim == 3 and t.shape[1] > 1:
            t = t[:, 1:, :]
        captured.append(t.detach().float().reshape(-1, t.shape[-1]).cpu())
        raise _StopCalibration()

    handle = layers[layer_idx].register_forward_pre_hook(_pre_hook, with_kwargs=True)
    was_training = hf_model.training
    hf_model.eval()

    if device is None or hasattr(hf_model, "hf_device_map"):
        embed_dev = hf_model.get_input_embeddings().weight.device
    else:
        embed_dev = torch.device(device)

    hf_fwd_params = inspect.signature(hf_model.forward).parameters
    fwd_kwargs: dict[str, Any] = {"use_cache": False} if "use_cache" in hf_fwd_params else {}
    try:
        for ids in input_ids_list:
            ids_dev = ids.to(embed_dev)
            if ids_dev.ndim == 1:
                ids_dev = ids_dev.unsqueeze(0)
            try:
                hf_model(input_ids=ids_dev, **fwd_kwargs)
            except _StopCalibration:
                pass
    finally:
        handle.remove()
        if was_training:
            hf_model.train()

    if not captured:
        raise RuntimeError(f"No activations captured at layer {layer_idx}")
    all_h = torch.cat(captured, dim=0)
    return all_h.mean(dim=0), all_h.std(dim=0, correction=0).clamp_min(1e-5)


# ---------------------------------------------------------------------------
# Model-agnostic frozen HF backbone slice helpers
# ---------------------------------------------------------------------------

def _has_layer_list(mod: nn.Module) -> bool:
    return any(
        isinstance(getattr(mod, attr, None), nn.ModuleList)
        for attr in ("layers", "h", "layer")
    )


def _get_base_backbone(hf_model: nn.Module) -> nn.Module:
    if hasattr(hf_model, "model"):
        m = hf_model.model
        if hasattr(m, "language_model") and _has_layer_list(m.language_model):
            return m.language_model
        if _has_layer_list(m):
            return m
    if hasattr(hf_model, "language_model") and _has_layer_list(hf_model.language_model):
        return hf_model.language_model

    for attr in ("gpt_neox", "transformer", "backbone", "decoder"):
        sub = getattr(hf_model, attr, None)
        if sub is not None and _has_layer_list(sub):
            return sub

    for outer_attr in ("esm", "dinov2"):
        outer = getattr(hf_model, outer_attr, None)
        if outer is not None:
            enc = getattr(outer, "encoder", None)
            if enc is not None and _has_layer_list(enc):
                return enc
            if _has_layer_list(outer):
                return outer

    enc = getattr(hf_model, "encoder", None)
    if enc is not None and _has_layer_list(enc):
        return enc

    if _has_layer_list(hf_model):
        return hf_model
    raise ValueError(f"Unsupported HF model structure: {type(hf_model).__name__}")


def _get_layers_from_base(base: nn.Module) -> nn.ModuleList:
    for attr in ("layers", "h", "layer"):
        val = getattr(base, attr, None)
        if isinstance(val, nn.ModuleList):
            return val
    raise ValueError(f"Base backbone {type(base).__name__} has no ModuleList at layers/h/layer")


def _get_decoder_layers(hf_model: nn.Module) -> nn.ModuleList:
    return _get_layers_from_base(_get_base_backbone(hf_model))


def _get_rotary_emb(hf_model: nn.Module, base: nn.Module) -> nn.Module | None:
    """Locate shared rotary embedding module (``rotary_emb`` or ``rotary_embeddings``)."""
    candidates: list[nn.Module] = [base]
    for outer_attr in ("esm", "model", "gpt_neox", "language_model"):
        outer = getattr(hf_model, outer_attr, None)
        if isinstance(outer, nn.Module) and outer is not base:
            candidates.append(outer)
    if hf_model is not base:
        candidates.append(hf_model)

    for mod in candidates:
        for attr in ("rotary_emb", "rotary_embeddings"):
            val = getattr(mod, attr, None)
            if isinstance(val, nn.Module):
                return val
    return None


def _get_layer_attention(layer: nn.Module) -> nn.Module | None:
    """Return the underlying attention module of a layer, or ``None`` for pure SSM blocks."""
    for attr in ("self_attn", "attn", "attention"):
        sub = getattr(layer, attr, None)
        if sub is not None:
            inner = getattr(sub, "self", None)
            if inner is not None and hasattr(inner, "is_causal"):
                return inner
            return sub
    return None


def _is_ssm_layer(layer: nn.Module, layer_type: str | None = None) -> bool:
    if layer_type == "linear_attention":
        return True
    return hasattr(layer, "mixer") and _get_layer_attention(layer) is None


def _build_4d_causal_mask(
    batch_size: int,
    seq_len: int,
    dtype: torch.dtype,
    device: torch.device,
    sliding_window: int | None = None,
    boolean: bool = False,
) -> Tensor:
    q_idx = torch.arange(seq_len, device=device).unsqueeze(1)
    k_idx = torch.arange(seq_len, device=device).unsqueeze(0)
    blocked = k_idx > q_idx
    if sliding_window is not None:
        blocked = blocked | ((q_idx - k_idx) >= sliding_window)
    if boolean:
        return (~blocked).unsqueeze(0).unsqueeze(0).expand(batch_size, 1, seq_len, seq_len)
    mask = torch.zeros(1, 1, seq_len, seq_len, device=device, dtype=dtype)
    mask.masked_fill_(blocked.unsqueeze(0).unsqueeze(0), torch.finfo(dtype).min)
    return mask.expand(batch_size, 1, seq_len, seq_len)


def _build_4d_bidirectional_mask(
    batch_size: int,
    seq_len: int,
    dtype: torch.dtype,
    device: torch.device,
    sliding_window: int | None = None,
    boolean: bool = False,
) -> Tensor | None:
    if sliding_window is None:
        return None
    q_idx = torch.arange(seq_len, device=device).unsqueeze(1)
    k_idx = torch.arange(seq_len, device=device).unsqueeze(0)
    # Exact match to transformers.masking_utils.sliding_window_bidirectional_overlay:
    # token q attends to token k iff abs(q - k) <= sliding_window.
    blocked = (q_idx - k_idx).abs() > sliding_window
    if not blocked.any():
        return None
    if boolean:
        return (~blocked).unsqueeze(0).unsqueeze(0).expand(batch_size, 1, seq_len, seq_len)
    mask = torch.zeros(1, 1, seq_len, seq_len, device=device, dtype=dtype)
    mask.masked_fill_(blocked.unsqueeze(0).unsqueeze(0), torch.finfo(dtype).min)
    return mask.expand(batch_size, 1, seq_len, seq_len)


# ---------------------------------------------------------------------------
# Zero-copy selective safetensors checkpoint & streaming helpers
# ---------------------------------------------------------------------------

class _SafetensorsCheckpoint:
    """Lazy zero-copy reader over a local or HF-Hub safetensors checkpoint.

    Handles both sharded (``model.safetensors.index.json``) and single-file
    (``model.safetensors``) checkpoints using lazy ``safetensors.safe_open``
    handles (never ``load_file``), closing all mmap FDs cleanly on ``__exit__``.
    """

    def __init__(
        self,
        model_id_or_dir: str | Path,
        revision: str | None = None,
        needed_layer_indices: Sequence[int] | None = None,
        include_embeddings: bool = False,
        needed_prefixes: Sequence[str] | None = None,
    ):
        self.model_id_or_dir = str(model_id_or_dir)
        self.revision = revision
        self.needed_layer_indices = (
            [int(i) for i in needed_layer_indices] if needed_layer_indices is not None else None
        )
        self.include_embeddings = bool(include_embeddings)
        self.needed_prefixes = [str(p) for p in needed_prefixes] if needed_prefixes is not None else None
        self.snapshot_dir: Path | None = None
        self.weight_map: dict[str, str] = {}
        self.prefix: str = ""
        self.layer_prefix: str = "layers."
        self._stack = contextlib.ExitStack()
        self._handles: dict[str, Any] = {}

    @staticmethod
    def select_needed_shards(
        weight_map: dict[str, str],
        needed_layer_indices: Sequence[int] | None = None,
        include_embeddings: bool = False,
        needed_prefixes: Sequence[str] | None = None,
    ) -> list[str]:
        """Return the sorted minimal list of shard filenames required for the requested keys."""
        if not weight_map:
            return []
        if needed_layer_indices is None and not include_embeddings and needed_prefixes is None:
            return sorted(set(weight_map.values()))

        prefix, layer_prefix = _SafetensorsCheckpoint._detect_prefix_and_layers(weight_map.keys())
        match_prefixes: list[str] = []
        if needed_layer_indices is not None:
            for idx in needed_layer_indices:
                match_prefixes.append(f"{layer_prefix}{int(idx)}.")
        if include_embeddings:
            for sub in (
                "embed_tokens.",
                "embeddings.",
                "embed_in.",
                "wte.",
                "wpe.",
                "norm.",
                "norm_f.",
                "final_layer_norm.",
                "final_norm.",
                "ln_f.",
            ):
                match_prefixes.append(f"{prefix}{sub}")
        if needed_prefixes is not None:
            match_prefixes.extend(str(p) for p in needed_prefixes)

        if not match_prefixes:
            return []

        match_tuple = tuple(match_prefixes)
        needed = {
            str(shard)
            for key, shard in weight_map.items()
            if str(key).startswith(match_tuple)
        }
        return sorted(needed)

    def _resolve_snapshot_dir(self) -> Path:
        local = Path(self.model_id_or_dir)
        if local.is_dir():
            return local
        from huggingface_hub import hf_hub_download, snapshot_download

        use_selective = (
            self.needed_layer_indices is not None
            or self.include_embeddings
            or self.needed_prefixes is not None
        )
        if use_selective:
            from huggingface_hub.utils import EntryNotFoundError, LocalEntryNotFoundError
            index_file = None
            try:
                index_file = hf_hub_download(
                    self.model_id_or_dir,
                    "model.safetensors.index.json",
                    revision=self.revision,
                )
            except (EntryNotFoundError, LocalEntryNotFoundError, FileNotFoundError):
                # Single-shard model.safetensors without index: fall back cleanly to full snapshot.
                index_file = None

            if index_file is not None:
                with open(index_file, "r", encoding="utf-8") as f:
                    index_data = json.load(f)
                wmap = index_data.get("weight_map")
                if isinstance(wmap, dict) and wmap:
                    needed_shards = self.select_needed_shards(
                        {str(k): str(v) for k, v in wmap.items()},
                        needed_layer_indices=self.needed_layer_indices,
                        include_embeddings=self.include_embeddings,
                        needed_prefixes=self.needed_prefixes,
                    )
                    if not needed_shards:
                        raise RuntimeError(
                            f"select_needed_shards matched 0 shards for {self.model_id_or_dir} "
                            f"(layers={self.needed_layer_indices}, include_embeddings={self.include_embeddings}, "
                            f"prefixes={self.needed_prefixes})"
                        )
                    downloaded = snapshot_download(
                        self.model_id_or_dir,
                        revision=self.revision,
                        allow_patterns=["*.json", "tokenizer*", "*.model", *needed_shards],
                    )
                    return Path(downloaded)

        downloaded = snapshot_download(
            self.model_id_or_dir,
            revision=self.revision,
            allow_patterns=["*.json", "*.safetensors", "tokenizer*", "*.model"],
        )
        return Path(downloaded)

    def _open_handle(self, shard_name: str) -> Any:
        if shard_name not in self._handles:
            from safetensors import safe_open

            assert self.snapshot_dir is not None
            shard_path = self.snapshot_dir / shard_name
            if not shard_path.is_file():
                raise FileNotFoundError(f"Safetensors shard not found: {shard_path}")
            self._handles[shard_name] = self._stack.enter_context(
                safe_open(str(shard_path), framework="pt", device="cpu")
            )
        return self._handles[shard_name]

    @staticmethod
    def _detect_prefix_and_layers(keys: Sequence[str] | set[str]) -> tuple[str, str]:
        candidates = (
            ("model.language_model.", "layers."),
            ("language_model.model.", "layers."),
            ("language_model.", "layers."),
            ("model.", "layers."),
            ("gpt_neox.", "layers."),
            ("backbone.", "layers."),
            ("transformer.", "h."),
            ("esm.encoder.", "layer."),
            ("dinov2.encoder.", "layer."),
            ("encoder.", "layer."),
            ("", "layers."),
            ("", "h."),
            ("", "layer."),
        )
        for pfx, layer_sub in candidates:
            full_layer_pfx = f"{pfx}{layer_sub}"
            if any(k.startswith(full_layer_pfx) for k in keys):
                return pfx, full_layer_pfx
        for pfx in (
            "model.language_model.",
            "language_model.model.",
            "language_model.",
            "model.",
            "gpt_neox.",
            "backbone.",
            "transformer.",
            "",
        ):
            for emb_sub in ("embed_tokens.", "embeddings.", "embed_in.", "wte."):
                if any(k.startswith(f"{pfx}{emb_sub}") for k in keys):
                    return pfx, f"{pfx}layers."
        sample = list(keys)[:8]
        raise RuntimeError(
            f"Could not detect backbone key prefix from safetensors keys (sample={sample})"
        )

    @staticmethod
    def _detect_prefix(keys: Sequence[str] | set[str]) -> str:
        return _SafetensorsCheckpoint._detect_prefix_and_layers(keys)[0]

    def __enter__(self) -> "_SafetensorsCheckpoint":
        self.snapshot_dir = self._resolve_snapshot_dir()
        index_path = self.snapshot_dir / "model.safetensors.index.json"
        single_path = self.snapshot_dir / "model.safetensors"

        if index_path.is_file():
            with open(index_path, "r", encoding="utf-8") as f:
                index_data = json.load(f)
            wmap = index_data.get("weight_map")
            if not isinstance(wmap, dict) or not wmap:
                raise RuntimeError(f"Invalid or empty weight_map in {index_path}")
            self.weight_map = {str(k): str(v) for k, v in wmap.items()}
        elif single_path.is_file():
            handle = self._open_handle("model.safetensors")
            self.weight_map = {str(k): "model.safetensors" for k in handle.keys()}
        else:
            st_files = sorted(p.name for p in self.snapshot_dir.glob("*.safetensors"))
            if len(st_files) == 1:
                handle = self._open_handle(st_files[0])
                self.weight_map = {str(k): st_files[0] for k in handle.keys()}
            else:
                raise FileNotFoundError(
                    f"No model.safetensors.index.json or single .safetensors file in {self.snapshot_dir} "
                    f"(found {st_files})"
                )

        self.prefix, self.layer_prefix = self._detect_prefix_and_layers(self.weight_map.keys())
        return self

    def close(self) -> None:
        self._handles.clear()
        self._stack.close()

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def keys(self):
        return self.weight_map.keys()

    def has_key(self, key: str) -> bool:
        return key in self.weight_map

    def keys_with_prefix(self, prefix: str) -> list[str]:
        return [k for k in self.weight_map if k.startswith(prefix)]

    def get_tensor(self, key: str) -> Tensor:
        shard = self.weight_map.get(key)
        if shard is None:
            raise KeyError(f"Tensor key {key!r} not found in checkpoint {self.snapshot_dir}")
        return self._open_handle(shard).get_tensor(key)


def _remap_text_config_for_layers(text_cfg: Any, layer_indices: Sequence[int]) -> Any:
    """Create a deep-copied text config remapped cleanly to ``layer_indices``.

    Handles heterogeneous configs (``per_layer_config`` / ``_heterogeneity_spec``),
    ``layer_types``, and ``num_kv_shared_layers`` without re-running ``__post_init__``.
    """
    indices = [int(i) for i in layer_indices]
    sub_cfg = copy.deepcopy(text_cfg)
    sub_cfg.num_hidden_layers = len(indices)
    raw_types = getattr(text_cfg, "layer_types", None)
    if raw_types is not None:
        prop = getattr(type(sub_cfg), "layer_types", None)
        if not (isinstance(prop, property) and prop.fset is None):
            sub_cfg.layer_types = [raw_types[i] for i in indices]
    if hasattr(sub_cfg, "num_kv_shared_layers"):
        sub_cfg.num_kv_shared_layers = 0
    if getattr(text_cfg, "is_heterogeneous", False):
        old_overrides = text_cfg._heterogeneity_spec.per_layer_overrides
        remapped = {
            new_idx: copy.deepcopy(old_overrides[old_idx])
            for new_idx, old_idx in enumerate(indices)
            if old_idx in old_overrides
        }
        sub_cfg.per_layer_config = remapped if remapped else None
    return sub_cfg


def _resolve_text_model_classes(
    snapshot_dir: str | Path,
    attn_impl: str | None = None,
) -> tuple[Any, type[nn.Module], type[nn.Module], type[nn.Module] | None, nn.Module, str | None]:
    """Resolve text config, model/layer/rotary classes, meta embed_tokens, and attn_impl."""
    from transformers import AutoConfig, AutoModel

    top_cfg = AutoConfig.from_pretrained(str(snapshot_dir))
    if hasattr(top_cfg, "get_text_config"):
        text_cfg = top_cfg.get_text_config()
    else:
        text_cfg = getattr(top_cfg, "text_config", top_cfg)

    skel_cfg = _remap_text_config_for_layers(text_cfg, [0])
    if attn_impl is not None:
        skel_cfg._attn_implementation = attn_impl
    # Pre-import torch._dynamo / transformers.generation outside torch.device("meta"):
    # transformers >=5.27 triggers @torch.compiler.disable during lazy model imports,
    # whose populate_builtin_to_tensor_fn_map() calls Tensor.item() and crashes if
    # imported for the first time inside a meta-device context on torch 2.6.
    try:
        import torch._dynamo  # noqa: F401
        from transformers.generation import GenerationMixin  # noqa: F401
    except Exception:
        pass
    with torch.device("meta"):
        skel = AutoModel.from_config(skel_cfg)

    resolved_attn_impl = (
        attn_impl if attn_impl is not None else getattr(skel.config, "_attn_implementation", None)
    )
    text_cfg._attn_implementation = resolved_attn_impl
    if (
        torch.cuda.is_available()
        and getattr(text_cfg, "_experts_implementation", None) is None
        and (hasattr(text_cfg, "num_experts") or hasattr(text_cfg, "n_routed_experts"))
    ):
        try:
            import transformers.integrations.moe as _hf_moe  # noqa: F401
            if hasattr(_hf_moe, "grouped_mm_experts_forward"):
                text_cfg._experts_implementation = "grouped_mm"
        except Exception:
            pass

    base_skel = _get_base_backbone(skel)
    skel_layers = _get_layers_from_base(base_skel)
    rotary_mod = _get_rotary_emb(skel, base_skel)
    rotary_cls = type(rotary_mod) if rotary_mod is not None else None
    embed_mod = (
        skel.get_input_embeddings()
        if hasattr(skel, "get_input_embeddings")
        else getattr(base_skel, "embed_tokens", None)
    )
    return (
        text_cfg,
        type(skel),
        type(skel_layers[0]),
        rotary_cls,
        embed_mod,
        resolved_attn_impl,
    )


def _assert_no_meta_tensors(module: nn.Module, label: str) -> None:
    meta_names = [
        name
        for name, t in list(module.named_parameters()) + list(module.named_buffers())
        if t.device.type == "meta"
    ]
    if meta_names:
        raise RuntimeError(f"{label} still has unmaterialized meta tensors: {meta_names}")


# ---------------------------------------------------------------------------
# Pure-Attention (_ZeroMLP) ablation helpers
# ---------------------------------------------------------------------------

_MLP_ATTR_NAMES: tuple[str, ...] = ("mlp", "block_sparse_mlp", "feed_forward")


class _ZeroMLP(nn.Module):
    """Parameter-free zero-output MLP replacement for pure-attention ablations.

    Accepts arbitrary positional/keyword arguments and returns ``torch.zeros_like(x)``
    (or ``(torch.zeros_like(x), None)`` when ``return_tuple=True`` for decoder layers
    that unpack ``(hidden_states, router_logits)`` such as ``transformers`` v4.x MoEs).
    """

    def __init__(self, return_tuple: bool = False):
        super().__init__()
        self.return_tuple = bool(return_tuple)

    def forward(self, *args: Any, **kwargs: Any) -> Tensor | tuple[Tensor, None]:
        if args:
            x = args[0]
        elif "hidden_states" in kwargs:
            x = kwargs["hidden_states"]
        else:
            raise ValueError(
                "_ZeroMLP.forward expected hidden_states as first positional arg or 'hidden_states' kwarg"
            )
        zeros = torch.zeros_like(x)
        if self.return_tuple:
            return zeros, None
        return zeros


def _get_layer_mlp_attr(layer: nn.Module) -> str | None:
    """Return the attribute name of the MLP/MoE submodule on ``layer``, or ``None``."""
    for attr in _MLP_ATTR_NAMES:
        sub = getattr(layer, attr, None)
        if isinstance(sub, nn.Module):
            return attr
    return None


def _layer_mlp_expects_tuple(layer: nn.Module, mlp_attr: str) -> bool:
    """Detect whether ``layer.forward`` expects ``layer.<mlp_attr>(...)`` to return a tuple."""
    mlp = getattr(layer, mlp_attr, None)
    if isinstance(mlp, _ZeroMLP):
        return bool(mlp.return_tuple)
    if getattr(mlp, "return_tuple", False) or getattr(mlp, "returns_tuple", False):
        return True

    # 1. Check whether layer.forward unpacks a tuple directly from self.<mlp_attr>(...).
    try:
        layer_src = inspect.getsource(type(layer).forward)
        if re.search(
            rf"^\s*[^#\n]*,\s*[^=\n]*=\s*self\.{re.escape(mlp_attr)}\s*\(",
            layer_src,
            flags=re.MULTILINE,
        ):
            return True
    except (OSError, TypeError):
        pass

    # 2. Check mlp.forward return annotation (e.g. tuple[Tensor, Tensor] in v4.x MoEs).
    if mlp is not None:
        try:
            ret_ann = inspect.signature(mlp.forward).return_annotation
            if ret_ann is not inspect.Signature.empty and "tuple" in str(ret_ann).lower():
                return True
        except (ValueError, TypeError):
            pass

    return False


def _replace_layer_mlp_with_zero(
    layer: nn.Module,
    return_tuple: bool | None = None,
) -> tuple[str, int]:
    """Physically replace ``layer``'s MLP/MoE submodule with ``_ZeroMLP``.

    Returns ``(mlp_attr_name, removed_param_count)``. Idempotent if already ``_ZeroMLP``.
    """
    mlp_attr = _get_layer_mlp_attr(layer)
    if mlp_attr is None:
        if hasattr(layer, "fc1") and hasattr(layer, "fc2"):
            removed = 0
            for attr in ("fc1", "fc2"):
                old = getattr(layer, attr)
                if not isinstance(old, _ZeroMLP):
                    removed += sum(p.numel() for p in old.parameters())
                    setattr(layer, attr, _ZeroMLP(return_tuple=False))
            return "fc1+fc2", int(removed)
        raise ValueError(
            f"Layer {type(layer).__name__} has no recognized MLP submodule in {_MLP_ATTR_NAMES}"
        )
    old_mlp = getattr(layer, mlp_attr)
    if isinstance(old_mlp, _ZeroMLP):
        if return_tuple is not None and old_mlp.return_tuple != bool(return_tuple):
            setattr(layer, mlp_attr, _ZeroMLP(return_tuple=bool(return_tuple)))
        return mlp_attr, 0

    removed_params = sum(p.numel() for p in old_mlp.parameters())
    ret_tuple = (
        _layer_mlp_expects_tuple(layer, mlp_attr)
        if return_tuple is None
        else bool(return_tuple)
    )
    setattr(layer, mlp_attr, _ZeroMLP(return_tuple=ret_tuple))
    return mlp_attr, int(removed_params)


def _load_single_layer(
    ckpt: _SafetensorsCheckpoint,
    text_cfg: Any,
    layer_cls: type[nn.Module],
    layer_idx: int,
    compute_dtype: torch.dtype,
    zero_mlp: bool = False,
) -> nn.Module:
    """Materialize exactly one layer from ``ckpt`` on CPU in ``compute_dtype``.

    When ``zero_mlp=True``, physically replaces the layer's MLP/MoE submodule with
    ``_ZeroMLP`` on the ``meta`` skeleton BEFORE reading tensors from disk, skipping
    all MLP / MoE expert weights completely.
    """
    init_params = inspect.signature(layer_cls.__init__).parameters
    with torch.device("meta"):
        if "layer_idx" in init_params:
            layer = layer_cls(text_cfg, layer_idx=layer_idx)
        else:
            layer = layer_cls(text_cfg)
    skip_mlp_prefix: str | None = None
    if zero_mlp:
        mlp_attr, _ = _replace_layer_mlp_with_zero(layer)
        skip_mlp_prefix = f"{mlp_attr}."
    layer_pfx = f"{ckpt.layer_prefix}{layer_idx}."
    sub_keys = ckpt.keys_with_prefix(layer_pfx)
    if not sub_keys:
        raise KeyError(f"No tensors found in checkpoint for prefix {layer_pfx!r}")
    sub_sd: dict[str, Tensor] = {}
    for k in sub_keys:
        rel_k = k[len(layer_pfx) :]
        if skip_mlp_prefix is not None and rel_k.startswith(skip_mlp_prefix):
            continue
        sub_sd[rel_k] = ckpt.get_tensor(k).to(dtype=compute_dtype)
    # Fusion fallback for transformers v5.x fused 3D MoE experts (qwen3_moe, qwen2_moe, olmoe)
    # when safetensors store unfused mlp.experts.{e}.{gate,up,down}_proj.weight.
    expected_params = {k for k, _ in layer.named_parameters()}
    if (
        "mlp.experts.gate_up_proj" in expected_params
        and "mlp.experts.gate_up_proj" not in sub_sd
        and "mlp.experts.0.gate_proj.weight" in sub_sd
    ):
        n_exp = int(layer.mlp.experts.gate_up_proj.shape[0])
        sub_sd["mlp.experts.gate_up_proj"] = torch.stack(
            [
                torch.cat(
                    [
                        sub_sd.pop(f"mlp.experts.{e}.gate_proj.weight"),
                        sub_sd.pop(f"mlp.experts.{e}.up_proj.weight"),
                    ],
                    dim=0,
                )
                for e in range(n_exp)
            ],
            dim=0,
        )
        sub_sd["mlp.experts.down_proj"] = torch.stack(
            [sub_sd.pop(f"mlp.experts.{e}.down_proj.weight") for e in range(n_exp)],
            dim=0,
        )
    # Strip legacy non-parameter buffers removed in transformers v5.x (e.g. GPTNeoX/Pythia causal mask & inv_freq)
    # while preserving strict=True for all real weights/biases.
    _LEGACY_IGNORABLE_BUFFERS = frozenset({
        "attention.bias",
        "attention.masked_bias",
        "attention.rotary_emb.inv_freq",
        "self_attn.rotary_emb.inv_freq",
    })
    expected_state_keys = set(layer.state_dict().keys())
    for k_drop in list(sub_sd.keys()):
        if k_drop in _LEGACY_IGNORABLE_BUFFERS and k_drop not in expected_state_keys:
            sub_sd.pop(k_drop)
    layer.load_state_dict(sub_sd, strict=True, assign=True)
    # Materialize non-persistent weightless-RMSNorm dummy buffers (e.g., FalconMambaWeightlessRMSNorm).
    for mod in layer.modules():
        if "WeightlessRMSNorm" in type(mod).__name__:
            w_buf = getattr(mod, "weight", None)
            if isinstance(w_buf, Tensor) and w_buf.device.type == "meta":
                mod.weight = nn.Buffer(
                    torch.ones(w_buf.shape, dtype=compute_dtype, device="cpu"),
                    persistent=False,
                )
    _assert_no_meta_tensors(layer, f"layer[{layer_idx}]")
    return layer


def _load_embed_tokens(
    ckpt: _SafetensorsCheckpoint,
    embed_meta: nn.Module,
    compute_dtype: torch.dtype,
) -> nn.Module:
    """Materialize input embeddings from ``ckpt``, restoring Gemma-4 non-persistent ``embed_scale``."""
    embed = copy.deepcopy(embed_meta)
    w_key: str | None = None
    for cand in (
        f"{ckpt.prefix}embed_tokens.weight",
        f"{ckpt.prefix}embeddings.weight",
        f"{ckpt.prefix}embed_in.weight",
        f"{ckpt.prefix}wte.weight",
        f"{ckpt.prefix}embeddings.tok_embeddings.weight",
        f"{ckpt.prefix}embeddings.word_embeddings.weight",
    ):
        if ckpt.has_key(cand):
            w_key = cand
            break
    if w_key is None:
        w_key = f"{ckpt.prefix}embed_tokens.weight"
    weight = ckpt.get_tensor(w_key).to(dtype=compute_dtype)
    embed.load_state_dict({"weight": weight}, strict=True, assign=True)
    if hasattr(embed, "scalar_embed_scale"):
        embed.embed_scale = nn.Buffer(
            torch.tensor(embed.scalar_embed_scale, dtype=torch.float32),
            persistent=False,
        )
    _assert_no_meta_tensors(embed, "embed_tokens")
    return embed


def _extract_slice_config_meta(
    cfg: Any,
    indices: list[int],
) -> tuple[int, list[str | None], int | None, str | None]:
    hidden_dim = int(cfg.hidden_size)
    raw_types = getattr(cfg, "layer_types", None)
    layer_types = [raw_types[i] if raw_types is not None else None for i in indices]
    if hasattr(cfg, "_getattr_without_heterogeneous_validation"):
        sliding_window = cfg._getattr_without_heterogeneous_validation("sliding_window", None)
    else:
        sliding_window = getattr(cfg, "sliding_window", None)
    if sliding_window is not None and not getattr(cfg, "use_sliding_window", True):
        # Models like Qwen2/3 can have sliding_window set while use_sliding_window=False
        # unless layer_types explicitly contains "sliding_attention".
        if "sliding_attention" not in layer_types:
            sliding_window = None
    attn_impl = getattr(cfg, "_attn_implementation", None)
    return hidden_dim, layer_types, sliding_window, attn_impl


def evict_hf_model_cache(repo_id: str) -> float:
    """Free Python/CUDA references and delete the local HF Hub cache for ``repo_id``.

    Also removes ``HF_HOME/xet`` if present, returning remaining free disk space in GB.
    """
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    hf_home_env = os.environ.get("HF_HOME")
    hf_hub_env = os.environ.get("HF_HUB_CACHE") or os.environ.get("HUGGINGFACE_HUB_CACHE")
    hf_xet_env = os.environ.get("HF_XET_CACHE")
    hf_home = Path(hf_home_env).expanduser() if hf_home_env else (Path.home() / ".cache" / "huggingface")
    hub_cache = Path(hf_hub_env).expanduser() if hf_hub_env else (hf_home / "hub")

    model_dir = hub_cache / f"models--{repo_id.replace('/', '--')}"
    if model_dir.exists():
        shutil.rmtree(model_dir)

    xet_dirs = [hf_home / "xet"]
    if hf_xet_env:
        xet_dirs.append(Path(hf_xet_env).expanduser())
    for xet_dir in xet_dirs:
        if xet_dir.exists():
            shutil.rmtree(xet_dir)

    probe_path = hub_cache if hub_cache.exists() else (hf_home if hf_home.exists() else Path.home())
    free_gb = shutil.disk_usage(probe_path).free / float(1024 ** 3)
    return float(free_gb)


class FrozenHFSlice(nn.Module):
    """Contiguous frozen slice ``[start, end]`` (inclusive) of any HF causal LM.

    Operates directly on ``[B, T, H]`` float32 sequences, casts internally to
    ``compute_dtype`` (layers only; ``rotary_emb`` stays fp32), runs the native
    decoder layers with native RoPE and causal/sliding-window masks, and returns fp32.
    """

    def __init__(
        self,
        layers: nn.ModuleList,
        rotary_emb: nn.Module | None,
        hidden_dim: int,
        layer_indices: list[int],
        layer_types: list[str | None],
        sliding_window: int | None = None,
        attn_impl: str | None = None,
        compute_dtype: torch.dtype = torch.float32,
        mode: str = "pretrained",
        shuffle_seed: int = 7,
        grad_checkpointing: bool = False,
        is_bidirectional: bool = False,
        zero_mlp: bool = False,
    ):
        super().__init__()
        self.layers = layers
        self.rotary_emb = rotary_emb
        self.hidden_dim = hidden_dim
        self.layer_indices = list(layer_indices)
        self.layer_types = list(layer_types)
        self.sliding_window = sliding_window
        self.attn_impl = attn_impl
        self.compute_dtype = compute_dtype
        self.mode = mode
        self.shuffle_seed = shuffle_seed
        self.grad_checkpointing = bool(grad_checkpointing)
        self.is_bidirectional = bool(is_bidirectional)
        self.zero_mlp = bool(zero_mlp)
        self.layer_perm: list[int] | None = None

        if self.zero_mlp:
            self._apply_zero_mlp()

        if mode == "row_shuffle":
            self._apply_row_shuffle(shuffle_seed)
        elif mode == "layer_shuffle":
            self._apply_layer_shuffle(shuffle_seed)
        elif mode == "layer_reverse":
            self._apply_layer_reverse()
        elif mode == "random_init":
            self._apply_random_init(shuffle_seed)
        elif mode != "pretrained":
            raise ValueError(f"Unknown FrozenHFSlice mode: {mode!r}")

        self._validate_gemma4_constraints()

        # Cast ONLY layers to compute_dtype; keep rotary_emb inv_freq in fp32!
        self.layers.to(dtype=compute_dtype)
        for p in self.parameters():
            p.requires_grad_(False)
        super().train(False)

        # Cache forward signatures and per-layer routing metadata once
        # (zero reflection overhead in training loop).
        self._rotary_has_layer_type = (
            self.rotary_emb is not None
            and "layer_type" in inspect.signature(self.rotary_emb.forward).parameters
        )
        self._layer_param_sets = [
            frozenset(inspect.signature(layer.forward).parameters.keys())
            for layer in self.layers
        ]
        self._layer_is_ssm = [
            _is_ssm_layer(layer, lt)
            for layer, lt in zip(self.layers, self.layer_types)
        ]
        self._layer_attn_is_causal = [
            True
            if is_ssm
            else bool(getattr(_get_layer_attention(layer), "is_causal", True))
            for layer, is_ssm in zip(self.layers, self._layer_is_ssm)
        ]

    def train(self, mode: bool = True) -> "FrozenHFSlice":
        # Frozen pretrained layers must stay in eval mode (no attention_dropout!).
        return super().train(False)

    def _validate_gemma4_constraints(self) -> None:
        seen_kv_sources: set[str | None] = set()
        for idx, (layer, lt) in enumerate(zip(self.layers, self.layer_types)):
            if getattr(layer, "hidden_size_per_layer_input", 0) > 0:
                raise ValueError(
                    f"Layer {self.layer_indices[idx]} requires per_layer_input "
                    "(Gemma-4 PLE); not supported in standalone FrozenHFSlice."
                )
            is_ssm = _is_ssm_layer(layer, lt)
            if self.is_bidirectional:
                if is_ssm:
                    raise ValueError(
                        f"Layer {self.layer_indices[idx]} is a causal SSM / linear_attention block "
                        "and does not support is_bidirectional=True."
                    )
                attn_any = _get_layer_attention(layer)
                if attn_any is not None and getattr(attn_any, "is_causal", True) is True:
                    raise ValueError(
                        f"Layer {self.layer_indices[idx]} has causal attention (is_causal=True); "
                        "cannot run with is_bidirectional=True."
                    )
            else:
                attn_self = getattr(layer, "self_attn", None)
                if attn_self is not None and getattr(attn_self, "is_causal", True) is False:
                    raise ValueError(
                        f"Layer {self.layer_indices[idx]} has non-causal attention "
                        "(is_causal=False, e.g. use_bidirectional_attention='all'); "
                        "not supported in causal FrozenHFSlice."
                    )
                if not is_ssm and self.attn_impl == "flash_attention_2":
                    attn_any = _get_layer_attention(layer)
                    if attn_any is not None and getattr(attn_any, "is_causal", True) is False:
                        raise ValueError(
                            f"Layer {self.layer_indices[idx]} has is_causal=False with "
                            "attn_impl='flash_attention_2', which does not accept 4D causal masks."
                        )

            attn = getattr(layer, "self_attn", None)
            if attn is not None:
                if getattr(attn, "store_full_length_kv", False):
                    seen_kv_sources.add(lt)
                if getattr(attn, "is_kv_shared_layer", False) and lt not in seen_kv_sources:
                    raise ValueError(
                        f"Layer {self.layer_indices[idx]} (type={lt}) is a KV-shared layer "
                        "without a preceding store_full_length_kv source in this slice."
                    )

    def _apply_zero_mlp(self) -> int:
        """Physically replace every layer's MLP/MoE submodule with ``_ZeroMLP``."""
        removed_total = 0
        for layer in self.layers:
            _, removed = _replace_layer_mlp_with_zero(layer)
            removed_total += removed
        return removed_total

    @classmethod
    def from_hf_model(
        cls,
        hf_model: nn.Module | str | Path,
        start: int,
        end: int,
        compute_dtype: torch.dtype = torch.bfloat16,
        mode: str = "pretrained",
        shuffle_seed: int = 7,
        grad_checkpointing: bool = False,
        is_bidirectional: bool = False,
        revision: str | None = None,
        zero_mlp: bool = False,
    ) -> "FrozenHFSlice":
        loaded_tmp: nn.Module | None = None
        if isinstance(hf_model, (str, Path)):
            from transformers import AutoModel

            loaded_tmp = AutoModel.from_pretrained(
                str(hf_model),
                revision=revision,
                dtype=compute_dtype,
            )
            loaded_tmp.eval()
            target_model: nn.Module = loaded_tmp
        else:
            target_model = hf_model

        try:
            base = _get_base_backbone(target_model)
            all_layers = _get_layers_from_base(base)
            if not (0 <= start <= end < len(all_layers)):
                raise ValueError(f"Invalid slice [{start}, {end}] for {len(all_layers)} layers")

            cfg = getattr(base, "config", getattr(target_model, "config", None))
            indices = list(range(start, end + 1))
            hidden_dim, layer_types, sliding_window, attn_impl = _extract_slice_config_meta(cfg, indices)

            # Deep-copy layers & rotary_emb so mode="row_shuffle", zero_mlp, and dtype/device moves
            # never mutate the caller's live hf_model.
            sliced = nn.ModuleList([copy.deepcopy(all_layers[i]) for i in indices])
            rotary_src = _get_rotary_emb(target_model, base)
            rotary_emb = copy.deepcopy(rotary_src) if rotary_src is not None else None
            return cls(
                layers=sliced,
                rotary_emb=rotary_emb,
                hidden_dim=hidden_dim,
                layer_indices=indices,
                layer_types=layer_types,
                sliding_window=sliding_window,
                attn_impl=attn_impl,
                compute_dtype=compute_dtype,
                mode=mode,
                shuffle_seed=shuffle_seed,
                grad_checkpointing=grad_checkpointing,
                is_bidirectional=is_bidirectional,
                zero_mlp=zero_mlp,
            )
        finally:
            if loaded_tmp is not None:
                del loaded_tmp
                gc.collect()

    @classmethod
    def from_pretrained_selective(
        cls,
        model_id_or_dir: str | Path,
        start: int,
        end: int,
        compute_dtype: torch.dtype = torch.bfloat16,
        mode: str = "pretrained",
        shuffle_seed: int = 7,
        attn_impl: str | None = None,
        grad_checkpointing: bool = False,
        device: str | torch.device | None = None,
        is_bidirectional: bool = False,
        revision: str | None = None,
        zero_mlp: bool = False,
    ) -> "FrozenHFSlice":
        """Load ONLY layers ``[start, end]`` (inclusive) directly from safetensors.

        When ``device`` is provided, moves each loaded layer to ``device`` inside the
        load loop so host CPU RAM stays bounded by a single layer (~1.6 GiB for 72B).
        When ``zero_mlp=True``, skips loading MLP / MoE expert tensors altogether.
        """
        if start < 0 or end < start:
            raise ValueError(f"Invalid slice [{start}, {end}]")
        target_dev = torch.device(device) if device is not None else None
        needed_indices = list(range(start, end + 1))
        with _SafetensorsCheckpoint(
            model_id_or_dir,
            revision=revision,
            needed_layer_indices=needed_indices,
        ) as ckpt:
            assert ckpt.snapshot_dir is not None
            text_cfg, _, layer_cls, rotary_cls, _, resolved_attn_impl = _resolve_text_model_classes(
                ckpt.snapshot_dir, attn_impl=attn_impl
            )
            num_layers = int(text_cfg.num_hidden_layers)
            if not (0 <= start <= end < num_layers):
                raise ValueError(f"Invalid slice [{start}, {end}] for {num_layers} layers")
            indices = list(range(start, end + 1))
            hidden_dim, layer_types, sliding_window, _ = _extract_slice_config_meta(text_cfg, indices)
            loaded_layers: list[nn.Module] = []
            for i in indices:
                lyr = _load_single_layer(
                    ckpt, text_cfg, layer_cls, i, compute_dtype, zero_mlp=zero_mlp
                )
                if target_dev is not None:
                    lyr = lyr.to(device=target_dev)
                loaded_layers.append(lyr)
            sliced = nn.ModuleList(loaded_layers)
            # Construct rotary_emb directly on CPU in fp32 (never meta, never bf16!),
            # then move to target_dev while preserving fp32 dtype.
            rotary_emb = rotary_cls(text_cfg) if rotary_cls is not None else None
            if rotary_emb is not None and target_dev is not None:
                rotary_emb = rotary_emb.to(device=target_dev)

        return cls(
            layers=sliced,
            rotary_emb=rotary_emb,
            hidden_dim=hidden_dim,
            layer_indices=indices,
            layer_types=layer_types,
            sliding_window=sliding_window,
            attn_impl=resolved_attn_impl,
            compute_dtype=compute_dtype,
            mode=mode,
            shuffle_seed=shuffle_seed,
            grad_checkpointing=grad_checkpointing,
            is_bidirectional=is_bidirectional,
            zero_mlp=zero_mlp,
        )

    def sub_slice(self, local_start: int, local_end: int) -> "FrozenHFSlice":
        """Zero-copy view over inclusive local layer indices ``[local_start, local_end]``.

        Shares the underlying frozen layer modules and ``rotary_emb`` with zero weight copy.
        """
        n = len(self.layers)
        if not (0 <= local_start <= local_end < n):
            raise ValueError(
                f"Invalid sub_slice [{local_start}, {local_end}] for {n} local layers"
            )
        sub_layers = nn.ModuleList([self.layers[i] for i in range(local_start, local_end + 1)])
        sub = FrozenHFSlice(
            layers=sub_layers,
            rotary_emb=self.rotary_emb,
            hidden_dim=self.hidden_dim,
            layer_indices=self.layer_indices[local_start : local_end + 1],
            layer_types=self.layer_types[local_start : local_end + 1],
            sliding_window=self.sliding_window,
            attn_impl=self.attn_impl,
            compute_dtype=self.compute_dtype,
            mode="pretrained",
            shuffle_seed=self.shuffle_seed,
            grad_checkpointing=self.grad_checkpointing,
            is_bidirectional=self.is_bidirectional,
            zero_mlp=False,
        )
        sub.mode = self.mode
        sub.zero_mlp = self.zero_mlp
        return sub

    def _apply_row_shuffle(self, seed: int) -> None:
        """Permute output channels of every Linear / GPT-2 Conv1D inside the slice.

        Preserves exact Frobenius norms & RoPE while destroying learned feature alignment.
        Fails loud if zero projection matrices were shuffled.
        """
        try:
            from transformers.pytorch_utils import Conv1D as _HFConv1D
        except ImportError:
            _HFConv1D = ()  # type: ignore[assignment]

        shuffled = 0
        with torch.no_grad():
            for qname, mod in self.layers.named_modules():
                is_linear = isinstance(mod, nn.Linear)
                is_conv1d = bool(_HFConv1D) and isinstance(mod, _HFConv1D)
                if not (is_linear or is_conv1d):
                    continue
                digest = hashlib.sha256(f"{seed}::{qname}".encode()).digest()
                mod_seed = int.from_bytes(digest[:8], "little", signed=False) % (2**63 - 1)
                gen = torch.Generator(device="cpu").manual_seed(mod_seed)
                if is_linear:
                    perm = torch.randperm(mod.weight.shape[0], generator=gen).to(mod.weight.device)
                    mod.weight.data = mod.weight.data[perm].contiguous()
                else:
                    # GPT-2 Conv1D stores weights as [in_features, out_features].
                    perm = torch.randperm(mod.weight.shape[1], generator=gen).to(mod.weight.device)
                    mod.weight.data = mod.weight.data[:, perm].contiguous()
                if mod.bias is not None:
                    mod.bias.data = mod.bias.data[perm].contiguous()
                shuffled += 1
            # Also permute output channels of 3D fused MoE expert Parameters
            # (transformers v5.x gate_up_proj [E, 2*d_moe, H] and down_proj [E, H, d_moe])
            # and bare 2D router weight Parameters (e.g. Qwen3MoeTopKRouter.weight).
            linear_param_ids = {
                id(mod.weight)
                for mod in self.layers.modules()
                if isinstance(mod, nn.Linear) or (bool(_HFConv1D) and isinstance(mod, _HFConv1D))
            }
            for qname, param in self.layers.named_parameters():
                leaf = qname.rsplit(".", 1)[-1]
                if param.ndim == 3 and leaf in ("gate_up_proj", "down_proj"):
                    digest = hashlib.sha256(f"{seed}::{qname}".encode()).digest()
                    p_seed = int.from_bytes(digest[:8], "little", signed=False) % (2**63 - 1)
                    gen = torch.Generator(device="cpu").manual_seed(p_seed)
                    n_exp, out_dim = int(param.shape[0]), int(param.shape[1])
                    new_data = torch.empty_like(param.data)
                    for e in range(n_exp):
                        perm = torch.randperm(out_dim, generator=gen).to(param.device)
                        new_data[e] = param.data[e][perm]
                    param.data = new_data.contiguous()
                    shuffled += 1
                elif param.ndim == 2 and leaf == "weight" and id(param) not in linear_param_ids and "gate" in qname:
                    digest = hashlib.sha256(f"{seed}::{qname}".encode()).digest()
                    p_seed = int.from_bytes(digest[:8], "little", signed=False) % (2**63 - 1)
                    gen = torch.Generator(device="cpu").manual_seed(p_seed)
                    perm = torch.randperm(int(param.shape[0]), generator=gen).to(param.device)
                    param.data = param.data[perm].contiguous()
                    shuffled += 1
        if shuffled == 0:
            raise RuntimeError(
                "FrozenHFSlice._apply_row_shuffle shuffled 0 projection weights "
                f"(layers={[type(l).__name__ for l in self.layers]})"
            )

    def _apply_layer_shuffle(self, seed: int) -> None:
        """Permute depth order of intact pretrained layers (non-identity if len >= 2)."""
        n = len(self.layers)
        if n < 2:
            self.layer_perm = [0]
            return
        perm = list(range(n))
        for attempt in range(32):
            gen = torch.Generator(device="cpu").manual_seed(seed + attempt * 101)
            cand = torch.randperm(n, generator=gen).tolist()
            if cand != perm:
                perm = cand
                break
        if perm == list(range(n)):
            perm = list(reversed(perm))
        self.layers = nn.ModuleList([self.layers[i] for i in perm])
        self.layer_indices = [self.layer_indices[i] for i in perm]
        self.layer_types = [self.layer_types[i] for i in perm]
        self.layer_perm = perm

    def _apply_layer_reverse(self) -> None:
        """Reverse depth order of intact pretrained layers (perm = [n-1, ..., 0], LIS = 1)."""
        n = len(self.layers)
        perm = list(reversed(range(n)))
        self.layers = nn.ModuleList([self.layers[i] for i in perm])
        self.layer_indices = [self.layer_indices[i] for i in perm]
        self.layer_types = [self.layer_types[i] for i in perm]
        self.layer_perm = perm

    def _apply_random_init(self, seed: int, init_std: float = 0.02) -> None:
        """Deterministically reinitialize layer weights (preserving exact architecture & RoPE).

        Also genuinely re-initializes SSM parameters (``A_log``, ``D``, ``dt_bias`` /
        ``dt_proj.bias``, and ``conv1d`` weights/biases) so ``RandomInit(Mamba)`` is a
        true random-init control rather than retaining pretrained SSM dynamics.
        """
        with torch.no_grad():
            for qname, param in self.layers.named_parameters():
                leaf = qname.rsplit(".", 1)[-1]
                digest = hashlib.sha256(f"random_init::{seed}::{qname}".encode()).digest()
                p_seed = int.from_bytes(digest[:8], "little", signed=False) % (2**63 - 1)
                gen = torch.Generator(device="cpu").manual_seed(p_seed)

                if leaf == "A_log":
                    # Random log-decay timescales in [log(0.5), log(16.0)] so A = -exp(A_log) < 0.
                    u = torch.empty(param.shape, dtype=torch.float32, device="cpu").uniform_(
                        0.5, 16.0, generator=gen
                    )
                    param.data.copy_(torch.log(u).to(device=param.device, dtype=param.dtype))
                elif leaf == "D":
                    # Random skip-connection gain around 1.0 (never retains pretrained D).
                    w = torch.empty(param.shape, dtype=torch.float32, device="cpu").normal_(
                        1.0, max(init_std, 0.1), generator=gen
                    )
                    param.data.copy_(w.to(device=param.device, dtype=param.dtype))
                elif leaf == "dt_bias" or qname.endswith("dt_proj.bias"):
                    # Random positive softplus-inverse timescales in [0.001, 0.1].
                    dt = torch.exp(
                        torch.empty(param.shape, dtype=torch.float32, device="cpu").uniform_(
                            math.log(0.001), math.log(0.1), generator=gen
                        )
                    )
                    inv_sp = dt + torch.log(-torch.expm1(-dt))
                    param.data.copy_(inv_sp.to(device=param.device, dtype=param.dtype))
                elif param.ndim >= 2:
                    # Covers all nn.Linear weights AND SSM conv1d.weight ([C, 1, K]).
                    w = torch.empty(param.shape, dtype=torch.float32, device="cpu").normal_(
                        0.0, init_std, generator=gen
                    )
                    param.data.copy_(w.to(device=param.device, dtype=param.dtype))
                elif qname.endswith(".bias") or leaf == "bias":
                    # Covers all linear biases AND conv1d.bias.
                    param.data.zero_()
                elif "gemma" in type(getattr(self.layers, "_modules", {})).__name__.lower() or any(
                    "gemma" in type(m).__name__.lower() and any(p is param for p in m.parameters(recurse=False))
                    for m in self.layers.modules()
                ):
                    # Gemma*RMSNorm uses (1.0 + weight), so zero init gives unit gain (not 2.0).
                    param.data.zero_()
                else:
                    param.data.fill_(1.0)
            for bname, buf in self.layers.named_buffers():
                if bname.endswith("layer_scalar"):
                    buf.data.fill_(1.0)

    def forward(
        self,
        x: Tensor,
        position_ids: Tensor | None = None,
        tap_local_indices: Sequence[int] | None = None,
    ) -> Tensor | tuple[Tensor, dict[int, Tensor]]:
        B, T, H = x.shape
        if H != self.hidden_dim:
            raise ValueError(f"Expected hidden_dim={self.hidden_dim}, got {H}")
        tap_set: set[int] | None = None
        taps: dict[int, Tensor] = {}
        if tap_local_indices is not None:
            n_layers = len(self.layers)
            tap_set = {int(i) for i in tap_local_indices}
            for idx in tap_set:
                if not (0 <= idx < n_layers):
                    raise ValueError(f"tap_local_index {idx} out of range [0, {n_layers - 1}]")

        h = x.to(dtype=self.compute_dtype)
        device = h.device

        if position_ids is None:
            position_ids = torch.arange(T, device=device).unsqueeze(0).expand(B, -1)
        else:
            position_ids = position_ids.to(device=device)
        cache_position = torch.arange(T, device=device)

        # Build masks lazily per (layer_type, is_ssm, attn_is_causal).
        mask_cache: dict[tuple[str | None, bool, bool], Tensor | None] = {}
        use_none_for_full = self.attn_impl in ("sdpa", "flash_attention_2")
        use_bool_mask = self.attn_impl == "sdpa"
        for lt, is_ssm, attn_is_causal in set(
            zip(self.layer_types, self._layer_is_ssm, self._layer_attn_is_causal)
        ):
            key = (lt, is_ssm, attn_is_causal)
            if is_ssm:
                # Pure SSM blocks (e.g. FalconMamba) expect None or a 2D padding mask, never 4D.
                mask_cache[key] = None
            elif self.is_bidirectional:
                if lt == "sliding_attention" and self.sliding_window is not None:
                    mask_cache[key] = _build_4d_bidirectional_mask(
                        B, T, h.dtype, device, sliding_window=self.sliding_window, boolean=use_bool_mask
                    )
                else:
                    mask_cache[key] = None
            else:
                if lt in ("sliding_attention", None) and self.sliding_window is not None and T > self.sliding_window:
                    mask_cache[key] = _build_4d_causal_mask(
                        B, T, h.dtype, device, sliding_window=self.sliding_window, boolean=use_bool_mask
                    )
                elif use_none_for_full and attn_is_causal:
                    mask_cache[key] = None
                else:
                    mask_cache[key] = _build_4d_causal_mask(
                        B, T, h.dtype, device, sliding_window=None, boolean=use_bool_mask
                    )

        pos_cache: dict[str | None, tuple[Tensor, Tensor]] = {}
        if self.rotary_emb is not None:
            for lt in set(self.layer_types):
                if self._rotary_has_layer_type and lt is not None:
                    pos_cache[lt] = self.rotary_emb(h, position_ids, layer_type=lt)
                else:
                    pos_cache[lt] = self.rotary_emb(h, position_ids)

        shared_kv_states: dict = {}
        use_ckpt = self.grad_checkpointing and torch.is_grad_enabled() and h.requires_grad
        for local_idx, (layer, lt, pset, is_ssm, attn_is_causal) in enumerate(
            zip(
                self.layers,
                self.layer_types,
                self._layer_param_sets,
                self._layer_is_ssm,
                self._layer_attn_is_causal,
            )
        ):
            kwargs: dict[str, Any] = {}
            if "attention_mask" in pset:
                kwargs["attention_mask"] = mask_cache[(lt, is_ssm, attn_is_causal)]
            if "position_ids" in pset:
                kwargs["position_ids"] = position_ids
            if "past_key_values" in pset:
                kwargs["past_key_values"] = None
            elif "past_key_value" in pset:
                kwargs["past_key_value"] = None
            if "layer_past" in pset:
                kwargs["layer_past"] = None
            if "cache_params" in pset:
                kwargs["cache_params"] = None
            if "use_cache" in pset:
                kwargs["use_cache"] = False
            if "cache_position" in pset:
                kwargs["cache_position"] = cache_position
            if "position_embeddings" in pset and self.rotary_emb is not None:
                kwargs["position_embeddings"] = pos_cache[lt]
            needs_shared_kv = "shared_kv_states" in pset

            if use_ckpt:
                def _layer_fn(
                    hidden_in: Tensor,
                    _layer=layer,
                    _kw=kwargs,
                    _skv=needs_shared_kv,
                ) -> Tensor:
                    kw = dict(_kw)
                    if _skv:
                        kw["shared_kv_states"] = {}
                    out_ = _layer(hidden_in, **kw)
                    return out_[0] if isinstance(out_, tuple) else out_

                h = _torch_checkpoint.checkpoint(_layer_fn, h, use_reentrant=False)
            else:
                if needs_shared_kv:
                    kwargs["shared_kv_states"] = shared_kv_states
                out = layer(h, **kwargs)
                h = out[0] if isinstance(out, tuple) else out

            if tap_set is not None and local_idx in tap_set:
                taps[local_idx] = h.float()

        h_out = h.float()
        if tap_set is not None:
            return h_out, taps
        return h_out


@torch.no_grad()
def calibrate_layer_stats_streamed(
    model_id_or_dir: str | Path,
    tokenizer: Any,
    layer_idx: int,
    device: torch.device | str,
    compute_dtype: torch.dtype = torch.bfloat16,
    texts: Sequence[str | Tensor] | None = None,
    skip_bos: bool = True,
    max_tokens: int = 256,
    revision: str | None = None,
) -> tuple[Tensor, Tensor]:
    """Stream layers ``0 .. layer_idx - 1`` one at a time to capture exact ``(mean, std)``
    of hidden states ENTERING ``layer_idx`` with ``0.000e+00`` parity to ``calibrate_layer_stats``.
    """
    dev = torch.device(device)
    src_texts = CALIBRATION_TEXTS if texts is None else texts
    if not src_texts:
        raise ValueError("texts must be a non-empty sequence")

    ids_list: list[Tensor] = []
    for item in src_texts:
        if isinstance(item, Tensor):
            ids = item.unsqueeze(0) if item.ndim == 1 else item
        else:
            ids = tokenizer(item, return_tensors="pt", add_special_tokens=True)["input_ids"]
        if max_tokens is not None and ids.shape[1] > max_tokens:
            ids = ids[:, :max_tokens]
        ids_list.append(ids.to(dtype=torch.long))

    with _SafetensorsCheckpoint(
        model_id_or_dir,
        revision=revision,
        needed_layer_indices=list(range(max(0, int(layer_idx)))),
        include_embeddings=True,
    ) as ckpt:
        assert ckpt.snapshot_dir is not None
        text_cfg, _, layer_cls, rotary_cls, embed_meta, resolved_attn_impl = _resolve_text_model_classes(
            ckpt.snapshot_dir
        )
        num_layers = int(text_cfg.num_hidden_layers)
        if not (0 <= layer_idx < num_layers):
            raise ValueError(f"Invalid layer_idx={layer_idx} for {num_layers} layers")
        if getattr(text_cfg, "hidden_size_per_layer_input", 0) > 0 and layer_idx > 0:
            raise ValueError(
                "Gemma-4 PLE (hidden_size_per_layer_input > 0) is not supported in calibrate_layer_stats_streamed."
            )

        embed = _load_embed_tokens(ckpt, embed_meta, compute_dtype).to(dev)
        embed.eval()
        hidden_list = [embed(ids.to(dev)).detach().cpu() for ids in ids_list]
        del embed
        if dev.type == "cuda":
            torch.cuda.empty_cache()

        rotary_emb = rotary_cls(text_cfg).to(device=dev) if rotary_cls is not None else None
        rotary_has_layer_type = (
            rotary_emb is not None
            and "layer_type" in inspect.signature(rotary_emb.forward).parameters
        )

        raw_types = getattr(text_cfg, "layer_types", None)
        all_indices = list(range(max(layer_idx, 1)))
        _, _, sliding_window, _ = _extract_slice_config_meta(text_cfg, all_indices)
        use_none_for_full = resolved_attn_impl in ("sdpa", "flash_attention_2")
        use_bool_mask = resolved_attn_impl == "sdpa"

        num_kv_shared = int(getattr(text_cfg, "num_kv_shared_layers", 0) or 0)
        first_kv_shared = num_layers - num_kv_shared
        keep_shared_kv = num_kv_shared > 0 and layer_idx > first_kv_shared
        shared_kv_per_seq: list[dict[str, tuple[Tensor, Tensor]]] = [{} for _ in hidden_list]

        for L in range(layer_idx):
            layer = _load_single_layer(ckpt, text_cfg, layer_cls, L, compute_dtype).to(dev)
            layer.eval()
            try:
                lt = raw_types[L] if raw_types is not None else None
                is_ssm = _is_ssm_layer(layer, lt)
                attn = _get_layer_attention(layer)
                if not is_ssm and attn is not None and getattr(attn, "is_causal", True) is False:
                    raise ValueError(
                        f"Layer {L} has non-causal attention (is_causal=False); "
                        "not supported in calibrate_layer_stats_streamed."
                    )
                pset = frozenset(inspect.signature(layer.forward).parameters.keys())
                for si, h_cpu in enumerate(hidden_list):
                    h = h_cpu.to(device=dev, dtype=compute_dtype)
                    B, T, _ = h.shape
                    position_ids = torch.arange(T, device=dev).unsqueeze(0).expand(B, -1)
                    cache_position = torch.arange(T, device=dev)
                    if is_ssm:
                        attn_mask = None
                    elif lt in ("sliding_attention", None) and sliding_window is not None and T > sliding_window:
                        attn_mask = _build_4d_causal_mask(
                            B, T, h.dtype, dev, sliding_window=sliding_window, boolean=use_bool_mask
                        )
                    elif use_none_for_full:
                        attn_mask = None
                    else:
                        attn_mask = _build_4d_causal_mask(
                            B, T, h.dtype, dev, sliding_window=None, boolean=use_bool_mask
                        )

                    kwargs: dict[str, Any] = {}
                    if "attention_mask" in pset:
                        kwargs["attention_mask"] = attn_mask
                    if "position_ids" in pset:
                        kwargs["position_ids"] = position_ids
                    if "past_key_values" in pset:
                        kwargs["past_key_values"] = None
                    elif "past_key_value" in pset:
                        kwargs["past_key_value"] = None
                    if "layer_past" in pset:
                        kwargs["layer_past"] = None
                    if "cache_params" in pset:
                        kwargs["cache_params"] = None
                    if "use_cache" in pset:
                        kwargs["use_cache"] = False
                    if "cache_position" in pset:
                        kwargs["cache_position"] = cache_position
                    if "position_embeddings" in pset and rotary_emb is not None:
                        if rotary_has_layer_type and lt is not None:
                            kwargs["position_embeddings"] = rotary_emb(h, position_ids, layer_type=lt)
                        else:
                            kwargs["position_embeddings"] = rotary_emb(h, position_ids)
                    if "shared_kv_states" in pset:
                        if keep_shared_kv:
                            skv = {
                                k_lt: (kv[0].to(dev), kv[1].to(dev))
                                for k_lt, kv in shared_kv_per_seq[si].items()
                            }
                            kwargs["shared_kv_states"] = skv
                        else:
                            kwargs["shared_kv_states"] = {}

                    out = layer(h, **kwargs)
                    hidden_list[si] = (out[0] if isinstance(out, tuple) else out).detach().cpu()

                    if keep_shared_kv and "shared_kv_states" in pset:
                        shared_kv_per_seq[si] = {
                            k_lt: (kv[0].detach().cpu(), kv[1].detach().cpu())
                            for k_lt, kv in kwargs["shared_kv_states"].items()
                        }
            finally:
                del layer
                if dev.type == "cuda":
                    torch.cuda.empty_cache()

        del rotary_emb

    captured: list[Tensor] = []
    for t in hidden_list:
        if skip_bos and t.ndim == 3 and t.shape[1] > 1:
            t = t[:, 1:, :]
        captured.append(t.float().reshape(-1, t.shape[-1]))
    all_h = torch.cat(captured, dim=0)
    return all_h.mean(dim=0), all_h.std(dim=0, correction=0).clamp_min(1e-5)


@torch.no_grad()
def verify_slice_parity_real_weights(
    model_id_or_dir: str | Path,
    layer_indices: Sequence[int],
    device: torch.device | str,
    compute_dtype: torch.dtype = torch.bfloat16,
    attn_impl: str | None = None,
    revision: str | None = None,
) -> float:
    """Verify real-weight forward parity between a genuine HF ``TextModel`` and ``FrozenHFSlice``.

    Constructs a reference ``TextModel`` with ``num_hidden_layers = len(layer_indices)``,
    remapped ``layer_types`` and ``per_layer_config``, and ``norm = nn.Identity()``,
    loads the real safetensors weights for ``layer_indices`` into both, asserts
    ``max_abs_diff < 1e-4`` (bf16/fp16) or ``< 1e-5`` (fp32), frees both, and returns
    ``float(max_abs_diff)``.
    """
    indices = [int(i) for i in layer_indices]
    if not indices:
        raise ValueError("layer_indices must be non-empty")

    dev = torch.device(device)
    ref_model: nn.Module | None = None
    slice_model: FrozenHFSlice | None = None
    try:
        with _SafetensorsCheckpoint(
            model_id_or_dir,
            revision=revision,
            needed_layer_indices=indices,
        ) as ckpt:
            assert ckpt.snapshot_dir is not None
            text_cfg, text_model_cls, layer_cls, rotary_cls, _, resolved_attn_impl = _resolve_text_model_classes(
                ckpt.snapshot_dir, attn_impl=attn_impl
            )
            num_layers = int(text_cfg.num_hidden_layers)
            if any(i < 0 or i >= num_layers for i in indices):
                raise ValueError(f"layer_indices {indices} out of range [0, {num_layers - 1}]")

            ref_cfg = _remap_text_config_for_layers(text_cfg, indices)
            ref_cfg._attn_implementation = resolved_attn_impl
            with torch.device("meta"):
                ref_model = text_model_cls(ref_cfg)
            for emb_attr in ("embed_tokens", "embeddings", "embed_in", "wte"):
                if hasattr(ref_model, emb_attr):
                    setattr(ref_model, emb_attr, nn.Identity())
            for norm_attr in ("norm", "norm_f", "final_layer_norm", "final_norm", "ln_f"):
                if hasattr(ref_model, norm_attr):
                    setattr(ref_model, norm_attr, nn.Identity())
            if rotary_cls is not None:
                if hasattr(ref_model, "rotary_embeddings"):
                    ref_model.rotary_embeddings = rotary_cls(ref_cfg)
                else:
                    ref_model.rotary_emb = rotary_cls(ref_cfg)

            ref_layers = nn.ModuleList(
                [_load_single_layer(ckpt, text_cfg, layer_cls, i, compute_dtype) for i in indices]
            )
            if hasattr(ref_model, "layers"):
                ref_model.layers = ref_layers
            elif hasattr(ref_model, "h"):
                ref_model.h = ref_layers
            elif hasattr(ref_model, "encoder") and hasattr(ref_model.encoder, "layer"):
                ref_model.encoder.layer = ref_layers
            else:
                ref_model.layers = ref_layers
            _assert_no_meta_tensors(ref_model, "verify_slice_parity_real_weights.ref_model")

            is_contiguous = indices == list(range(indices[0], indices[0] + len(indices)))
            if is_contiguous:
                slice_model = FrozenHFSlice.from_pretrained_selective(
                    ckpt.snapshot_dir,
                    start=indices[0],
                    end=indices[-1],
                    compute_dtype=compute_dtype,
                    mode="pretrained",
                    attn_impl=resolved_attn_impl,
                )
            else:
                hidden_dim, layer_types, sliding_window, _ = _extract_slice_config_meta(text_cfg, indices)
                slice_layers = nn.ModuleList(
                    [_load_single_layer(ckpt, text_cfg, layer_cls, i, compute_dtype) for i in indices]
                )
                rotary_emb = rotary_cls(text_cfg) if rotary_cls is not None else None
                slice_model = FrozenHFSlice(
                    layers=slice_layers,
                    rotary_emb=rotary_emb,
                    hidden_dim=hidden_dim,
                    layer_indices=indices,
                    layer_types=layer_types,
                    sliding_window=sliding_window,
                    attn_impl=resolved_attn_impl,
                    compute_dtype=compute_dtype,
                    mode="pretrained",
                )

        # Move layers & rotary_emb to device WITHOUT altering rotary_emb fp32 dtype.
        ref_model.to(device=dev)
        ref_model.requires_grad_(False)
        ref_model.eval()
        slice_model.to(device=dev)
        slice_model.eval()

        hidden_dim = int(text_cfg.hidden_size)
        gen = torch.Generator(device="cpu").manual_seed(0)
        x_fp32 = torch.randn((2, 16, hidden_dim), generator=gen, dtype=torch.float32).to(dev)
        x_cast = x_fp32.to(dtype=compute_dtype)

        ref_fwd_params = inspect.signature(ref_model.forward).parameters
        ref_kw: dict[str, Any] = {"inputs_embeds": x_cast}
        if "use_cache" in ref_fwd_params:
            ref_kw["use_cache"] = False
        ref_out = ref_model(**ref_kw)
        y_ref = (ref_out.last_hidden_state if hasattr(ref_out, "last_hidden_state") else ref_out[0]).float()
        y_slice = slice_model(x_fp32).float()

        max_abs_diff = float((y_ref - y_slice).abs().max().item())
        tol = 1e-5 if compute_dtype == torch.float32 else 1e-4
        if not (max_abs_diff < tol):
            raise AssertionError(
                f"Real-weight slice parity failed for layers {indices} (dtype={compute_dtype}, "
                f"attn_impl={resolved_attn_impl}): max_abs_diff={max_abs_diff:.3e} >= {tol:.1e}"
            )
        return max_abs_diff
    finally:
        del ref_model
        del slice_model
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# Fair RoPE + SwiGLU + RMSNorm Transformer baseline (MT-RoPE & FRT-RoPE)
# ---------------------------------------------------------------------------

class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: Tensor) -> Tensor:
        xf = x.float()
        inv_rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (xf * inv_rms).to(x.dtype) * self.weight


def _build_rope_from_positions(
    position_ids: Tensor,
    head_dim: int,
    base: float,
) -> tuple[Tensor, Tensor]:
    """Compute [B, 1, T, head_dim] fp32 (cos, sin) for arbitrary position_ids [B, T]."""
    device = position_ids.device
    inv_freq = 1.0 / (
        base ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim)
    )
    freqs = position_ids.float().unsqueeze(-1) * inv_freq[None, None, :]  # [B, T, head_dim/2]
    emb = torch.cat([freqs, freqs], dim=-1)  # [B, T, head_dim]
    return emb.cos().unsqueeze(1), emb.sin().unsqueeze(1)


def _apply_rope(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    rotated = torch.cat([-x2, x1], dim=-1)
    return (x.float() * cos + rotated.float() * sin).to(x.dtype)


class _RoPESwiGLUBlock(nn.Module):
    def __init__(self, hidden_dim: int, n_heads: int, intermediate_dim: int):
        super().__init__()
        if hidden_dim % n_heads != 0:
            raise ValueError(f"hidden_dim {hidden_dim} not divisible by n_heads {n_heads}")
        head_dim = hidden_dim // n_heads
        if head_dim % 2 != 0:
            raise ValueError(f"RoPE requires even head_dim, got {head_dim}")
        self.n_heads = n_heads
        self.head_dim = head_dim

        self.norm1 = RMSNorm(hidden_dim)
        self.q_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.k_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.v_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.o_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)

        self.norm2 = RMSNorm(hidden_dim)
        self.gate_proj = nn.Linear(hidden_dim, intermediate_dim, bias=False)
        self.up_proj = nn.Linear(hidden_dim, intermediate_dim, bias=False)
        self.down_proj = nn.Linear(intermediate_dim, hidden_dim, bias=False)

    def forward(self, x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
        B, T, H = x.shape
        h = self.norm1(x)
        q = self.q_proj(h).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)

        attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        attn_out = attn_out.transpose(1, 2).contiguous().view(B, T, H)
        x = x + self.o_proj(attn_out)

        h2 = self.norm2(x)
        x = x + self.down_proj(F.silu(self.gate_proj(h2)) * self.up_proj(h2))
        return x


class RoPETransformer(nn.Module):
    """Pre-RMSNorm + SwiGLU + RoPE causal transformer.

    Use ``freeze=False`` for ``MT-RoPE`` (matched-capacity trainable baseline)
    and ``freeze=True`` for ``FRT-RoPE`` (frozen random architecture control).
    Supports custom ``position_ids`` for Ruoss-style randomized-position training.
    """

    def __init__(
        self,
        hidden_dim: int,
        num_layers: int,
        n_heads: int,
        intermediate_dim: int,
        rope_base: float = 500_000.0,
        init_std: float = 0.02,
        init_seed: int = 42,
        freeze: bool = False,
        compute_dtype: torch.dtype = torch.float32,
    ):
        super().__init__()
        if num_layers < 1:
            raise ValueError(f"num_layers must be >= 1, got {num_layers}")
        if init_std <= 0:
            raise ValueError(f"init_std must be > 0, got {init_std}")
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.head_dim = hidden_dim // n_heads
        self.rope_base = rope_base
        self.freeze = freeze
        self.compute_dtype = compute_dtype if freeze else torch.float32

        self.layers = nn.ModuleList(
            [_RoPESwiGLUBlock(hidden_dim, n_heads, intermediate_dim) for _ in range(num_layers)]
        )
        self._init_weights(init_std=init_std, init_seed=init_seed)

        if freeze:
            self.layers.to(dtype=self.compute_dtype)
            for p in self.parameters():
                p.requires_grad_(False)
            super().train(False)

    def train(self, mode: bool = True) -> "RoPETransformer":
        return super().train(False if self.freeze else mode)

    def _init_weights(self, init_std: float, init_seed: int) -> None:
        gen = torch.Generator(device="cpu").manual_seed(init_seed)
        resid_scale = (2 * self.num_layers) ** -0.5
        with torch.no_grad():
            for blk in self.layers:
                for name, mod in blk.named_modules():
                    if isinstance(mod, nn.Linear):
                        w = torch.empty_like(mod.weight, device="cpu").normal_(0.0, init_std, generator=gen)
                        if name in ("o_proj", "down_proj"):
                            w.mul_(resid_scale)
                        mod.weight.copy_(w)
                    elif isinstance(mod, RMSNorm):
                        mod.weight.fill_(1.0)

    def forward(self, x: Tensor, position_ids: Tensor | None = None) -> Tensor:
        B, T, H = x.shape
        if H != self.hidden_dim:
            raise ValueError(f"Expected hidden_dim={self.hidden_dim}, got {H}")
        h = x.to(dtype=self.compute_dtype) if self.freeze else x.float()
        if position_ids is None:
            position_ids = torch.arange(T, device=h.device).unsqueeze(0).expand(B, -1)
        else:
            position_ids = position_ids.to(device=h.device)
        cos, sin = _build_rope_from_positions(position_ids, self.head_dim, self.rope_base)
        for blk in self.layers:
            h = blk(h, cos, sin)
        return h.float()
