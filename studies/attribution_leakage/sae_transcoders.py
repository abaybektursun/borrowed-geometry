"""Verified SAE, Transcoder, and 1M-Latent MoE-SAE Loaders for U1 (`studies/attribution_leakage/`).

Provides a unified `LoadedDictionary` interface and verified fp32 loaders for all
five U1 dictionary families (100% live-verified HuggingFace repo IDs and tensor schemas):
  1. Llama-Scope SAEs (`fnlp/Llama3_1-8B-Base-LX{M,R}-{8x,32x}`)
  2. Llama-Scope Transcoders (`fnlp/Llama3_1-8B-Base-LXTC-{8x,32x}`, JumpReLU
     `ln2.hook_normalized -> hook_mlp_out`, `d_model=4096`, `d_sae=32768/131072`)
  3. Gemma-Scope 9B SAEs (`google/gemma-scope-9b-pt-{mlp,res}`, explicitly verified for
     `L10 width_131k` [`average_l0_83` for `mlp_out`, `average_l0_84` for `resid_post`],
     plus `16k`, `L20`, `L30`, and HF auto-discovery)
  4. Gemma-Scope 2B Transcoders (`google/gemma-scope-2b-pt-transcoders`, `params.npz`
     JumpReLU `pre_mlp_rmsnorm_unit_rms -> mlp_post_ffn_norm`)
  5. Qwen3-30B-A3B 1M-Latent MoE SAE (`ByteDance-Seed/Qwen3-30B-A3B-MoE-SAE`,
     `layer_{4,30,46}/sae.safetensors`, TopK `k=100`, `d_in=2048`, `d_sae=1048576`,
     `decoder_unit_norm=True`, `encoder_subtracts_b_dec=False`), CPU-staged by default
     with `offload_encoder()` and 131k-tile streaming support so Phase B stays VRAM-safe.
  6. Synthetic dictionaries (`build_synthetic_dictionary`) for `--dryrun-synthetic` tests.
"""

from __future__ import annotations

import gc
import json
import math
import re
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from studies.keygraft.lib.stats import sha256_seed


# ===========================================================================
# 1. Unified Dictionary Wrapper & Safetensors Utility
# ===========================================================================


def _load_safetensors_tensors(path: str | Path) -> dict[str, torch.Tensor]:
    """Load safetensors file via `safetensors.torch.load_file`, with pure-PyTorch fallback."""
    p = Path(path)
    try:
        from safetensors.torch import load_file

        return load_file(str(p), device="cpu")
    except ImportError:
        pass

    dtype_map = {
        "F32": torch.float32,
        "F16": torch.float16,
        "BF16": torch.bfloat16,
        "F64": torch.float64,
        "I64": torch.int64,
        "I32": torch.int32,
    }
    raw = p.read_bytes()
    header_len = struct.unpack("<Q", raw[:8])[0]
    header = json.loads(raw[8 : 8 + header_len].decode("utf-8"))
    data_start = 8 + header_len
    tensors: dict[str, torch.Tensor] = {}
    for k, meta in header.items():
        if k == "__metadata__":
            continue
        dt = dtype_map[meta["dtype"]]
        shape = tuple(int(x) for x in meta["shape"])
        off0, off1 = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
        buf = bytearray(raw[data_start + off0 : data_start + off1])
        tensors[k] = torch.frombuffer(buf, dtype=dt).reshape(shape).clone()
    return tensors


def _compute_recon_metrics(
    target_y: torch.Tensor,
    y_hat: torch.Tensor,
    c: torch.Tensor,
) -> dict[str, float]:
    """Compute fp32 L0, mean relative recon error, FVU, and R^2 against `target_y`."""
    y_f = target_y.detach().float()
    yh_f = y_hat.detach().to(device=y_f.device, dtype=torch.float32)
    diff = y_f - yh_f
    l0 = float((c.detach() > 0.0).float().sum(dim=-1).mean().item())
    rel_err = float(
        (torch.linalg.norm(diff, dim=-1) / torch.linalg.norm(y_f, dim=-1).clamp_min(1e-12)).mean().item()
    )
    y_centered = y_f - y_f.mean(dim=0, keepdim=True)
    var_tot = float(y_centered.pow(2).sum().clamp_min(1e-12).item())
    mse_tot = float(diff.pow(2).sum().item())
    fvu = mse_tot / var_tot
    cos = float(F.cosine_similarity(y_f, yh_f, dim=-1).mean().item())
    return {
        "mean_l0": l0,
        "mean_rel_recon_err": rel_err,
        "fvu": float(fvu),
        "r2": float(1.0 - fvu),
        "mean_cos": cos,
    }


def _offload_module_encoder(
    mod: nn.Module,
    attr_names: tuple[str, ...],
    *,
    delete: bool = True,
) -> None:
    """Delete or CPU-offload encoder buffers/attributes and clear CUDA cache."""
    for attr in attr_names:
        if attr in mod._buffers:
            buf = mod._buffers[attr]
            if buf is not None:
                if delete:
                    mod._buffers[attr] = None
                else:
                    mod._buffers[attr] = buf.detach().to(device="cpu")
        elif hasattr(mod, attr):
            val = getattr(mod, attr)
            if isinstance(val, torch.Tensor):
                if delete:
                    setattr(mod, attr, None)
                else:
                    setattr(mod, attr, val.detach().to(device="cpu"))
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


@dataclass
class LoadedDictionary:
    """Unified wrapper around any loaded SAE, Transcoder, or 1M-latent MoE-SAE."""

    name: str
    family: str
    site: str
    layer: int
    d_model: int
    d_sae: int
    kind: str  # "sae" | "transcoder" | "moe_sae"
    sae_obj: Any
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        valid_kinds = {"sae", "transcoder", "moe_sae"}
        if self.kind not in valid_kinds:
            raise ValueError(f"LoadedDictionary kind must be in {sorted(valid_kinds)}, got {self.kind!r}")
        self.layer = int(self.layer)
        self.d_model = int(self.d_model)
        self.d_sae = int(self.d_sae)

    @property
    def W_dec_unit(self) -> torch.Tensor:
        """Unit-row decoder matrix `[d_sae, d_model]` in fp32."""
        return self.sae_obj.W_dec_unit

    @property
    def W_unit(self) -> torch.Tensor:
        """Unit-column dictionary matrix `[d_model, d_sae]` in fp32 (contiguous)."""
        return self.sae_obj.W_dec_unit.transpose(0, 1).contiguous()

    @property
    def b_dec(self) -> torch.Tensor:
        """Decoder bias `[d_model]` in fp32."""
        return self.sae_obj.b_dec

    def to(self, device: torch.device | str) -> "LoadedDictionary":
        self.sae_obj = self.sae_obj.to(device=device)
        return self

    def offload_encoder(self, *, delete: bool = True) -> None:
        """Free encoder GPU VRAM (`2-8.6 GB`) after encoding is finished.

        When `delete=True` (default), deletes `W_enc` (and encoder bias/thresholds)
        entirely and empties CUDA cache. When `delete=False`, moves encoder tensors
        to CPU and empties CUDA cache.
        """
        if hasattr(self.sae_obj, "offload_encoder"):
            self.sae_obj.offload_encoder(delete=delete)
        else:
            _offload_module_encoder(
                self.sae_obj, ("W_enc", "b_enc", "threshold", "dec_norms"), delete=delete
            )
        self.metadata["encoder_offloaded"] = True
        self.metadata["encoder_deleted"] = bool(delete)

    @torch.no_grad()
    def encode_unit(self, x: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        return self.sae_obj.encode_unit(x, **kwargs)

    @torch.no_grad()
    def decode_unit(self, c: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        return self.sae_obj.decode_unit(c, **kwargs)

    @torch.no_grad()
    def forward_with_metrics(
        self,
        x: torch.Tensor,
        target_y: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
        return self.sae_obj.forward_with_metrics(x, target_y=target_y, **kwargs)


# ===========================================================================
# 2. Llama-Scope JumpReLU SAE & Transcoder (`fnlp/Llama3_1-8B-Base-LX{M,R,TC}-{8x,32x}`)
# ===========================================================================


def resolve_llama_scope_spec(layer: int, site: str, width_spec: str) -> dict[str, str]:
    """Resolve official OpenMOSS `fnlp/Llama3_1-8B-Base-LX{M,R}-{8x,32x}` repo and folder."""
    w_raw = width_spec.strip().lower()
    width_alias = {"8x": "8x", "32k": "8x", "32x": "32x", "131k": "32x"}
    if w_raw not in width_alias:
        raise ValueError(f"Unsupported Llama-Scope width {width_spec!r}; expected '8x' or '32x'")
    w = width_alias[w_raw]
    if site == "mlp_out":
        site_code = "M"
    elif site == "resid_post":
        site_code = "R"
    else:
        raise ValueError(f"Unsupported site {site!r}; expected 'mlp_out' or 'resid_post'")
    repo_id = f"fnlp/Llama3_1-8B-Base-LX{site_code}-{w}"
    folder = f"Llama3_1-8B-Base-L{int(layer)}{site_code}-{w}"
    return {
        "family": "llama_scope",
        "repo_id": repo_id,
        "folder": folder,
        "width_label": w,
        "site": site,
    }


def resolve_llama_scope_transcoder_spec(layer: int, width_spec: str = "8x") -> dict[str, str]:
    """Resolve official OpenMOSS `fnlp/Llama3_1-8B-Base-LXTC-{8x,32x}` transcoder repo and folder."""
    w_raw = width_spec.strip().lower()
    width_alias = {"8x": "8x", "32k": "8x", "32x": "32x", "131k": "32x"}
    if w_raw not in width_alias:
        raise ValueError(
            f"Unsupported Llama-Scope transcoder width {width_spec!r}; expected '8x' or '32x'"
        )
    w = width_alias[w_raw]
    repo_id = f"fnlp/Llama3_1-8B-Base-LXTC-{w}"
    folder = f"Llama3_1-8B-Base-L{int(layer)}TC-{w}"
    return {
        "family": "llama_scope_transcoder",
        "repo_id": repo_id,
        "folder": folder,
        "width_label": w,
        "site": "mlp_out",
        "input_site": "ln2.hook_normalized",
        "output_site": "hook_mlp_out",
    }


class LlamaScopeJumpReLUSAE(nn.Module):
    """Exact fp32 JumpReLU SAE & Transcoder matching OpenMOSS Llama-Scope checkpoints.

    Folds `dataset_average_activation_norm` (`s_in = sqrt(d_model) / norm_in`,
    `s_out = sqrt(d_model) / norm_out`) and per-feature decoder norms into an
    algebraically identical unit-norm decoder parameterization:
        ||W_dec_unit[i]||_2 == 1.0  for all i in {0 .. d_sae - 1}
        y_hat = c @ W_dec_unit + b_dec
    Supports both SAEs (`s_in == s_out`) and Transcoders (`s_in != s_out`, e.g.
    `norm_in=64.0, norm_out=5.46875`).
    """

    def __init__(
        self,
        *,
        encoder_weight: torch.Tensor,  # [d_sae, d_model]
        encoder_bias: torch.Tensor,  # [d_sae]
        decoder_weight: torch.Tensor,  # [d_model, d_sae]
        decoder_bias: torch.Tensor,  # [d_model]
        jump_relu_threshold: float,
        dataset_avg_norm_in: float | None = None,
        dataset_avg_norm_out: float | None = None,
        apply_decoder_bias_to_pre_encoder: bool = False,
        sparsity_include_decoder_norm: bool = True,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        super().__init__()
        d_sae, d_model = int(encoder_weight.shape[0]), int(encoder_weight.shape[1])
        if tuple(decoder_weight.shape) != (d_model, d_sae):
            raise ValueError(
                f"Expected decoder_weight shape {(d_model, d_sae)}, got {tuple(decoder_weight.shape)}"
            )
        self.d_model = d_model
        self.d_sae = d_sae
        self.jump_relu_threshold = float(jump_relu_threshold)
        self.apply_decoder_bias_to_pre_encoder = bool(apply_decoder_bias_to_pre_encoder)
        self.sparsity_include_decoder_norm = bool(sparsity_include_decoder_norm)
        self.metadata = dict(metadata or {})

        s_in = (math.sqrt(float(d_model)) / float(dataset_avg_norm_in)) if dataset_avg_norm_in else 1.0
        s_out = (math.sqrt(float(d_model)) / float(dataset_avg_norm_out)) if dataset_avg_norm_out else s_in
        self.s_in = float(s_in)
        self.s_out = float(s_out)

        w_enc = encoder_weight.detach().float().transpose(0, 1).contiguous() * s_in  # [d_model, d_sae]
        b_enc = encoder_bias.detach().float().contiguous()  # [d_sae]
        w_dec = decoder_weight.detach().float().transpose(0, 1).contiguous() / s_out  # [d_sae, d_model]
        b_dec = decoder_bias.detach().float().contiguous() / s_out  # [d_model]

        dec_norms = torch.linalg.norm(w_dec, dim=-1).clamp_min(1e-12)  # [d_sae]
        w_dec_unit = w_dec / dec_norms.unsqueeze(-1)  # [d_sae, d_model]

        self.register_buffer("W_enc", w_enc)
        self.register_buffer("b_enc", b_enc)
        self.register_buffer("W_dec_unit", w_dec_unit)
        self.register_buffer("b_dec", b_dec)
        self.register_buffer("dec_norms", dec_norms)

    @classmethod
    def from_pretrained_hf(
        cls,
        repo_id: str,
        folder: str,
        *,
        device: torch.device | str = "cpu",
        extra_metadata: dict[str, Any] | None = None,
    ) -> "LlamaScopeJumpReLUSAE":
        from huggingface_hub import hf_hub_download

        hp_path = hf_hub_download(repo_id=repo_id, filename=f"{folder}/hyperparams.json")
        st_path = hf_hub_download(repo_id=repo_id, filename=f"{folder}/checkpoints/final.safetensors")

        hp = json.loads(Path(hp_path).read_text(encoding="utf-8"))
        sd = _load_safetensors_tensors(st_path)

        avg_norm = hp.get("dataset_average_activation_norm") or {}
        norm_in = avg_norm.get("in") if hp.get("norm_activation") == "dataset-wise" else None
        norm_out = avg_norm.get("out") if hp.get("norm_activation") == "dataset-wise" else None

        meta = {
            "repo_id": repo_id,
            "folder": folder,
            "hook_point_in": hp.get("hook_point_in"),
            "hook_point_out": hp.get("hook_point_out"),
            "jump_relu_threshold": float(hp["jump_relu_threshold"]),
            "dataset_average_activation_norm": avg_norm,
            "hyperparams": hp,
        }
        if extra_metadata:
            meta.update(extra_metadata)

        sae = cls(
            encoder_weight=sd["encoder.weight"],
            encoder_bias=sd["encoder.bias"],
            decoder_weight=sd["decoder.weight"],
            decoder_bias=sd["decoder.bias"],
            jump_relu_threshold=float(hp["jump_relu_threshold"]),
            dataset_avg_norm_in=float(norm_in) if norm_in is not None else None,
            dataset_avg_norm_out=float(norm_out) if norm_out is not None else None,
            apply_decoder_bias_to_pre_encoder=bool(hp.get("apply_decoder_bias_to_pre_encoder", False)),
            sparsity_include_decoder_norm=bool(hp.get("sparsity_include_decoder_norm", True)),
            metadata=meta,
        )
        return sae.to(device=device)

    def offload_encoder(self, *, delete: bool = True) -> None:
        _offload_module_encoder(self, ("W_enc", "b_enc", "dec_norms"), delete=delete)

    @torch.no_grad()
    def encode_unit(self, x: torch.Tensor) -> torch.Tensor:
        if self.W_enc is None or self.b_enc is None or self.dec_norms is None:
            raise RuntimeError("LlamaScopeJumpReLUSAE encoder was offloaded/deleted; cannot encode.")
        x_f = x.to(device=self.W_enc.device, dtype=torch.float32)
        if self.apply_decoder_bias_to_pre_encoder:
            x_f = x_f - self.b_dec.to(device=x_f.device)
        h_pre = x_f @ self.W_enc + self.b_enc
        if self.sparsity_include_decoder_norm:
            c_pre = h_pre * self.dec_norms
            return F.relu(c_pre) * (c_pre > self.jump_relu_threshold).to(torch.float32)
        f = F.relu(h_pre) * (h_pre > self.jump_relu_threshold).to(torch.float32)
        return f * self.dec_norms

    @torch.no_grad()
    def decode_unit(self, c: torch.Tensor) -> torch.Tensor:
        c_f = c.to(device=self.W_dec_unit.device, dtype=torch.float32)
        return c_f @ self.W_dec_unit + self.b_dec

    @torch.no_grad()
    def forward_with_metrics(
        self,
        x: torch.Tensor,
        target_y: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
        c = self.encode_unit(x)
        y_hat = self.decode_unit(c)
        y_ref = target_y if target_y is not None else x
        metrics = _compute_recon_metrics(y_ref, y_hat, c)
        return y_hat, c, metrics


def load_llama_scope_sae(
    layer: int,
    site: str = "mlp_out",
    width_spec: str = "8x",
    device: torch.device | str = "cpu",
) -> LoadedDictionary:
    """Load an official OpenMOSS Llama-Scope SAE (`LXM-{8x,32x}` or `LXR-{8x,32x}`)."""
    spec = resolve_llama_scope_spec(layer, site, width_spec)
    sae = LlamaScopeJumpReLUSAE.from_pretrained_hf(
        repo_id=spec["repo_id"],
        folder=spec["folder"],
        device=device,
        extra_metadata=spec,
    )
    return LoadedDictionary(
        name=f"llama_scope_L{int(layer)}_{site}_{spec['width_label']}",
        family="llama_scope",
        site=site,
        layer=int(layer),
        d_model=sae.d_model,
        d_sae=sae.d_sae,
        kind="sae",
        sae_obj=sae,
        metadata={**spec, **sae.metadata},
    )


def load_llama_scope_transcoder(
    layer: int,
    width_spec: str = "8x",
    device: torch.device | str = "cpu",
) -> LoadedDictionary:
    """Load an official OpenMOSS Llama-Scope Transcoder (`fnlp/Llama3_1-8B-Base-LXTC-{8x,32x}`).

    Maps `blocks.{L}.ln2.hook_normalized` (`d_model=4096`) -> `blocks.{L}.hook_mlp_out` (`d_model=4096`)
    with `d_sae=32768` (`8x`) or `d_sae=131072` (`32x`).
    """
    spec = resolve_llama_scope_transcoder_spec(layer, width_spec)
    tc = LlamaScopeJumpReLUSAE.from_pretrained_hf(
        repo_id=spec["repo_id"],
        folder=spec["folder"],
        device=device,
        extra_metadata=spec,
    )
    return LoadedDictionary(
        name=f"llama_scope_tc_L{int(layer)}_{spec['width_label']}",
        family="llama_scope_transcoder",
        site="mlp_out",
        layer=int(layer),
        d_model=tc.d_model,
        d_sae=tc.d_sae,
        kind="transcoder",
        sae_obj=tc,
        metadata={**spec, **tc.metadata},
    )


# ===========================================================================
# 3. Gemma-Scope 9B SAEs & 2B Transcoders (`params.npz` JumpReLU)
# ===========================================================================

# Verified canonical `average_l0_*` folders inside `google/gemma-scope-9b-pt-{mlp,res}`
GEMMA_SCOPE_CANONICAL_L0: dict[tuple[str, int, str], str] = {
    ("mlp_out", 10, "width_16k"): "average_l0_114",
    ("mlp_out", 20, "width_16k"): "average_l0_108",
    ("mlp_out", 30, "width_16k"): "average_l0_116",
    ("mlp_out", 10, "width_131k"): "average_l0_83",
    ("mlp_out", 20, "width_131k"): "average_l0_93",
    ("mlp_out", 30, "width_131k"): "average_l0_89",
    ("resid_post", 10, "width_16k"): "average_l0_113",
    ("resid_post", 20, "width_16k"): "average_l0_68",
    ("resid_post", 30, "width_16k"): "average_l0_120",
    ("resid_post", 10, "width_131k"): "average_l0_84",
    ("resid_post", 20, "width_131k"): "average_l0_114",
    ("resid_post", 30, "width_131k"): "average_l0_95",
}

# Verified canonical `average_l0_*` folders inside `google/gemma-scope-2b-pt-transcoders`
GEMMA_SCOPE_2B_TC_CANONICAL_L0: dict[tuple[int, str], str] = {
    (0, "width_16k"): "average_l0_115",
    (6, "width_16k"): "average_l0_95",
    (12, "width_16k"): "average_l0_111",
    (18, "width_16k"): "average_l0_34",
    (25, "width_16k"): "average_l0_110",
}


def _parse_gemma_width_and_l0(width_spec: str, *, allowed_widths: dict[str, str]) -> tuple[str, str | None]:
    parts = [p.strip().lower() for p in width_spec.split(":")]
    w_raw = parts[0]
    explicit_l0: str | None = None
    if len(parts) == 2 and parts[1]:
        l0_tok = parts[1]
        if l0_tok.startswith("average_l0_"):
            explicit_l0 = l0_tok
        elif l0_tok.startswith("l0_"):
            explicit_l0 = f"average_{l0_tok}"
        elif l0_tok.isdigit():
            explicit_l0 = f"average_l0_{l0_tok}"
        else:
            raise ValueError(f"Invalid Gemma-Scope L0 override {parts[1]!r} in {width_spec!r}")
    elif len(parts) > 2:
        raise ValueError(f"Invalid Gemma-Scope width spec {width_spec!r}")

    if w_raw not in allowed_widths:
        raise ValueError(
            f"Unsupported Gemma-Scope width {width_spec!r}; expected one of {sorted(allowed_widths.keys())}"
        )
    return allowed_widths[w_raw], explicit_l0


def _discover_gemma_l0_dir(repo_id: str, parent: str, target_l0: int = 100) -> str:
    from huggingface_hub import HfApi

    api = HfApi()
    entries = list(api.list_repo_tree(repo_id, path_in_repo=parent))
    l0_candidates: list[tuple[int, str]] = []
    for entry in entries:
        name = Path(entry.path).name
        m = re.fullmatch(r"average_l0_(\d+)", name)
        if m:
            l0_candidates.append((int(m.group(1)), name))
    if not l0_candidates:
        raise RuntimeError(f"No average_l0_* directories found under {repo_id}/{parent}")
    l0_candidates.sort(key=lambda pair: (abs(pair[0] - int(target_l0)), pair[0]))
    return l0_candidates[0][1]


def resolve_gemma_scope_spec(
    layer: int,
    site: str,
    width_spec: str,
    *,
    target_l0: int | None = None,
    allow_hf_discovery: bool = True,
) -> dict[str, str]:
    """Resolve official `google/gemma-scope-9b-pt-{mlp,res}` repo and `params.npz` path."""
    if site == "mlp_out":
        repo_id = "google/gemma-scope-9b-pt-mlp"
    elif site == "resid_post":
        repo_id = "google/gemma-scope-9b-pt-res"
    else:
        raise ValueError(f"Unsupported site {site!r}; expected 'mlp_out' or 'resid_post'")

    width_dir, explicit_l0 = _parse_gemma_width_and_l0(
        width_spec,
        allowed_widths={
            "16k": "width_16k",
            "width_16k": "width_16k",
            "131k": "width_131k",
            "width_131k": "width_131k",
        },
    )
    layer_i = int(layer)

    if explicit_l0 is not None:
        l0_dir = explicit_l0
    elif target_l0 is None and (site, layer_i, width_dir) in GEMMA_SCOPE_CANONICAL_L0:
        l0_dir = GEMMA_SCOPE_CANONICAL_L0[(site, layer_i, width_dir)]
    else:
        if not allow_hf_discovery:
            raise ValueError(
                f"No canonical Gemma-Scope 9B L0 registered for ({site}, layer={layer_i}, {width_dir}) "
                "and allow_hf_discovery=False"
            )
        l0_dir = _discover_gemma_l0_dir(repo_id, f"layer_{layer_i}/{width_dir}", target_l0=target_l0 or 100)

    folder = f"layer_{layer_i}/{width_dir}/{l0_dir}"
    width_label = (
        f"{width_dir.replace('width_', '')}_{l0_dir}" if explicit_l0 else width_dir.replace("width_", "")
    )
    return {
        "family": "gemma_scope_9b",
        "repo_id": repo_id,
        "folder": folder,
        "filename": f"{folder}/params.npz",
        "width_dir": width_dir,
        "l0_dir": l0_dir,
        "width_label": width_label,
        "site": site,
    }


def resolve_gemma_scope_2b_transcoder_spec(
    layer: int,
    width_spec: str = "16k",
    *,
    target_l0: int | None = None,
    allow_hf_discovery: bool = True,
) -> dict[str, str]:
    """Resolve official `google/gemma-scope-2b-pt-transcoders` repo and `params.npz` path."""
    repo_id = "google/gemma-scope-2b-pt-transcoders"
    width_dir, explicit_l0 = _parse_gemma_width_and_l0(
        width_spec,
        allowed_widths={"16k": "width_16k", "width_16k": "width_16k"},
    )
    layer_i = int(layer)

    if explicit_l0 is not None:
        l0_dir = explicit_l0
    elif target_l0 is None and (layer_i, width_dir) in GEMMA_SCOPE_2B_TC_CANONICAL_L0:
        l0_dir = GEMMA_SCOPE_2B_TC_CANONICAL_L0[(layer_i, width_dir)]
    else:
        if not allow_hf_discovery:
            raise ValueError(
                f"No canonical Gemma-Scope 2B transcoder L0 registered for (layer={layer_i}, {width_dir}) "
                "and allow_hf_discovery=False"
            )
        l0_dir = _discover_gemma_l0_dir(repo_id, f"layer_{layer_i}/{width_dir}", target_l0=target_l0 or 100)

    folder = f"layer_{layer_i}/{width_dir}/{l0_dir}"
    width_label = (
        f"{width_dir.replace('width_', '')}_{l0_dir}" if explicit_l0 else width_dir.replace("width_", "")
    )
    return {
        "family": "gemma_scope_2b_transcoder",
        "repo_id": repo_id,
        "folder": folder,
        "filename": f"{folder}/params.npz",
        "width_dir": width_dir,
        "l0_dir": l0_dir,
        "width_label": width_label,
        "site": "mlp_out",
        "input_site": "pre_mlp_rmsnorm_unit_rms",
        "output_site": "mlp_post_ffn_norm",
    }


class GemmaScopeJumpReLUSAE(nn.Module):
    """Exact fp32 Google DeepMind Gemma-Scope JumpReLU SAE / Transcoder (`params.npz`).

    Exact forward:
        pre_acts = x @ W_enc + b_enc
        acts_raw = relu(pre_acts) * (pre_acts > threshold)
        y_hat    = acts_raw @ W_dec + b_dec

    Decoder rows are normalized to exact unit L2 norm (`||W_dec_unit[i]||_2 == 1.0`)
    with `dec_norms` folded into `encode_unit(x) = acts_raw * dec_norms`.
    """

    REQUIRED_KEYS: tuple[str, ...] = ("W_enc", "W_dec", "b_enc", "b_dec", "threshold")

    def __init__(
        self,
        *,
        W_enc: torch.Tensor,  # [d_model, d_sae]
        b_enc: torch.Tensor,  # [d_sae]
        W_dec: torch.Tensor,  # [d_sae, d_model]
        b_dec: torch.Tensor,  # [d_model]
        threshold: torch.Tensor,  # [d_sae]
        metadata: dict[str, Any] | None = None,
    ) -> None:
        super().__init__()
        if W_enc.ndim != 2 or W_dec.ndim != 2:
            raise ValueError(
                f"Expected 2D W_enc/W_dec, got {tuple(W_enc.shape)} and {tuple(W_dec.shape)}"
            )
        d_model, d_sae = int(W_enc.shape[0]), int(W_enc.shape[1])
        if tuple(W_dec.shape) != (d_sae, d_model):
            raise ValueError(f"Expected W_dec shape {(d_sae, d_model)}, got {tuple(W_dec.shape)}")
        if tuple(b_enc.shape) != (d_sae,):
            raise ValueError(f"Expected b_enc shape {(d_sae,)}, got {tuple(b_enc.shape)}")
        if tuple(b_dec.shape) != (d_model,):
            raise ValueError(f"Expected b_dec shape {(d_model,)}, got {tuple(b_dec.shape)}")
        if tuple(threshold.shape) != (d_sae,):
            raise ValueError(f"Expected threshold shape {(d_sae,)}, got {tuple(threshold.shape)}")

        self.d_model = d_model
        self.d_sae = d_sae
        self.metadata = dict(metadata or {})

        w_enc_f = W_enc.detach().float().contiguous()
        b_enc_f = b_enc.detach().float().contiguous()
        w_dec_f = W_dec.detach().float().contiguous()
        b_dec_f = b_dec.detach().float().contiguous()
        thresh_f = threshold.detach().float().contiguous()

        dec_norms = torch.linalg.norm(w_dec_f, dim=-1).clamp_min(1e-12)
        w_dec_unit = w_dec_f / dec_norms.unsqueeze(-1)

        self.register_buffer("W_enc", w_enc_f)
        self.register_buffer("b_enc", b_enc_f)
        self.register_buffer("W_dec_unit", w_dec_unit)
        self.register_buffer("b_dec", b_dec_f)
        self.register_buffer("threshold", thresh_f)
        self.register_buffer("dec_norms", dec_norms)

    @classmethod
    def from_npz(
        cls,
        npz_path: str | Path,
        *,
        device: torch.device | str = "cpu",
        metadata: dict[str, Any] | None = None,
    ) -> "GemmaScopeJumpReLUSAE":
        with np.load(str(npz_path), allow_pickle=False) as archive:
            missing = [k for k in cls.REQUIRED_KEYS if k not in archive.files]
            if missing:
                raise KeyError(
                    f"Gemma-Scope params.npz at {npz_path} missing required keys {missing}; "
                    f"found {sorted(archive.files)}"
                )
            w_enc = torch.from_numpy(np.array(archive["W_enc"], dtype=np.float32, copy=True))
            w_dec = torch.from_numpy(np.array(archive["W_dec"], dtype=np.float32, copy=True))
            b_enc = torch.from_numpy(np.array(archive["b_enc"], dtype=np.float32, copy=True))
            b_dec = torch.from_numpy(np.array(archive["b_dec"], dtype=np.float32, copy=True))
            thresh = torch.from_numpy(np.array(archive["threshold"], dtype=np.float32, copy=True))

        meta = dict(metadata or {})
        meta["npz_keys"] = list(cls.REQUIRED_KEYS)
        meta["mean_dec_norm"] = float(torch.linalg.norm(w_dec, dim=-1).mean().item())
        meta["mean_threshold"] = float(thresh.mean().item())
        sae = cls(
            W_enc=w_enc,
            b_enc=b_enc,
            W_dec=w_dec,
            b_dec=b_dec,
            threshold=thresh,
            metadata=meta,
        )
        return sae.to(device=device)

    @classmethod
    def from_pretrained_hf(
        cls,
        repo_id: str,
        filename: str,
        *,
        device: torch.device | str = "cpu",
        metadata: dict[str, Any] | None = None,
    ) -> "GemmaScopeJumpReLUSAE":
        from huggingface_hub import hf_hub_download

        local_path = hf_hub_download(repo_id=repo_id, filename=filename)
        meta = dict(metadata or {})
        meta.update({"repo_id": repo_id, "filename": filename})
        return cls.from_npz(local_path, device=device, metadata=meta)

    def offload_encoder(self, *, delete: bool = True) -> None:
        _offload_module_encoder(self, ("W_enc", "b_enc", "threshold", "dec_norms"), delete=delete)

    @torch.no_grad()
    def encode_unit(self, x: torch.Tensor) -> torch.Tensor:
        if self.W_enc is None or self.b_enc is None or self.threshold is None or self.dec_norms is None:
            raise RuntimeError("GemmaScopeJumpReLUSAE encoder was offloaded/deleted; cannot encode.")
        x_f = x.to(device=self.W_enc.device, dtype=torch.float32)
        pre_acts = x_f @ self.W_enc + self.b_enc
        acts_raw = F.relu(pre_acts) * (pre_acts > self.threshold).to(torch.float32)
        return acts_raw * self.dec_norms

    @torch.no_grad()
    def decode_unit(self, c: torch.Tensor) -> torch.Tensor:
        c_f = c.to(device=self.W_dec_unit.device, dtype=torch.float32)
        return c_f @ self.W_dec_unit + self.b_dec

    @torch.no_grad()
    def forward_with_metrics(
        self,
        x: torch.Tensor,
        target_y: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
        c = self.encode_unit(x)
        y_hat = self.decode_unit(c)
        y_ref = target_y if target_y is not None else x
        metrics = _compute_recon_metrics(y_ref, y_hat, c)
        return y_hat, c, metrics


def load_gemma_scope_9b_sae(
    layer: int,
    site: str = "mlp_out",
    width_spec: str = "131k",
    device: torch.device | str = "cpu",
    *,
    target_l0: int | None = None,
    allow_hf_discovery: bool = True,
) -> LoadedDictionary:
    """Load an official Google DeepMind Gemma-Scope 9B SAE (`google/gemma-scope-9b-pt-{mlp,res}`)."""
    spec = resolve_gemma_scope_spec(
        layer,
        site,
        width_spec,
        target_l0=target_l0,
        allow_hf_discovery=allow_hf_discovery,
    )
    sae = GemmaScopeJumpReLUSAE.from_pretrained_hf(
        repo_id=spec["repo_id"],
        filename=spec["filename"],
        device=device,
        metadata=spec,
    )
    return LoadedDictionary(
        name=f"gemma_scope_9b_L{int(layer)}_{site}_{spec['width_label']}",
        family="gemma_scope_9b",
        site=site,
        layer=int(layer),
        d_model=sae.d_model,
        d_sae=sae.d_sae,
        kind="sae",
        sae_obj=sae,
        metadata={**spec, **sae.metadata},
    )


def load_gemma_scope_2b_transcoder(
    layer: int,
    width_spec: str = "16k",
    device: torch.device | str = "cpu",
    *,
    target_l0: int | None = None,
    allow_hf_discovery: bool = True,
) -> LoadedDictionary:
    """Load an official Google DeepMind Gemma-Scope 2B Transcoder (`google/gemma-scope-2b-pt-transcoders`)."""
    spec = resolve_gemma_scope_2b_transcoder_spec(
        layer,
        width_spec,
        target_l0=target_l0,
        allow_hf_discovery=allow_hf_discovery,
    )
    tc = GemmaScopeJumpReLUSAE.from_pretrained_hf(
        repo_id=spec["repo_id"],
        filename=spec["filename"],
        device=device,
        metadata=spec,
    )
    return LoadedDictionary(
        name=f"gemma_scope_2b_tc_L{int(layer)}_{spec['width_label']}",
        family="gemma_scope_2b_transcoder",
        site="mlp_out",
        layer=int(layer),
        d_model=tc.d_model,
        d_sae=tc.d_sae,
        kind="transcoder",
        sae_obj=tc,
        metadata={**spec, **tc.metadata},
    )


# ===========================================================================
# 4. Qwen3-30B-A3B 1M-Latent MoE-SAE (`ByteDance-Seed/Qwen3-30B-A3B-MoE-SAE`)
# ===========================================================================

QWEN3_MOE_SAE_REPO = "ByteDance-Seed/Qwen3-30B-A3B-MoE-SAE"
QWEN3_MOE_SAE_SUPPORTED_LAYERS: tuple[int, ...] = (4, 30, 46)


class Qwen3MoETopKSAE(nn.Module):
    """Exact fp32 TopK MoE-Output SAE matching `ByteDance-Seed/Qwen3-30B-A3B-MoE-SAE`.

    Verified architecture (`layer_{4,30,46}/config.json` & `sae.safetensors`):
        d_in = 2048, d_sae = 1,048,576 (2^20), k = 100, dtype = float32
        input_normalization = "none", decoder_unit_norm = True, encoder_subtracts_b_dec = False
        f     = TopK_100(ReLU(y @ W_enc + b_enc))
        y_hat = f @ W_dec + b_dec

    Memory-safe staging for 17.2 GB total fp32 weights (`W_enc` 8.59 GB + `W_dec` 8.59 GB):
      - Loads onto CPU by default (`cpu_staged=True`) with zero duplicate `W_dec` copy.
      - Phase B can call `move_encoder_to(gpu)` -> `encode_unit(x)` -> `offload_encoder(delete=True)`
        (immediately freeing `8.59 GB`!), OR use `encode_unit_sparse` / `project_grad` with
        131k-column tiles (`1.07 GB` peak VRAM per tile!).
      - Sparse-aware `decode_unit(c)` indexes only active rows of `W_dec_unit`, decoding
        TopK-100 latents in milliseconds without moving `8.59 GB` `W_dec` to GPU!
    """

    REQUIRED_KEYS: tuple[str, ...] = ("W_enc", "b_enc", "W_dec", "b_dec")

    def __init__(
        self,
        *,
        W_enc: torch.Tensor,  # [d_in, d_sae]
        b_enc: torch.Tensor,  # [d_sae]
        W_dec: torch.Tensor,  # [d_sae, d_in]
        b_dec: torch.Tensor,  # [d_in]
        top_k: int = 100,
        decoder_unit_norm: bool = True,
        encoder_subtracts_b_dec: bool = False,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        super().__init__()
        if W_enc.ndim != 2 or W_dec.ndim != 2:
            raise ValueError(
                f"Expected 2D W_enc/W_dec, got {tuple(W_enc.shape)} and {tuple(W_dec.shape)}"
            )
        d_model, d_sae = int(W_enc.shape[0]), int(W_enc.shape[1])
        if tuple(W_dec.shape) != (d_sae, d_model):
            raise ValueError(f"Expected W_dec shape {(d_sae, d_model)}, got {tuple(W_dec.shape)}")
        if tuple(b_enc.shape) != (d_sae,):
            raise ValueError(f"Expected b_enc shape {(d_sae,)}, got {tuple(b_enc.shape)}")
        if tuple(b_dec.shape) != (d_model,):
            raise ValueError(f"Expected b_dec shape {(d_model,)}, got {tuple(b_dec.shape)}")

        self.d_model = d_model
        self.d_sae = d_sae
        self.top_k = min(int(top_k), d_sae)
        self.decoder_unit_norm = bool(decoder_unit_norm)
        self.encoder_subtracts_b_dec = bool(encoder_subtracts_b_dec)
        self.metadata = dict(metadata or {})

        # Avoid duplicating multi-GB fp32 tensors if already fp32 contiguous!
        w_enc_f = W_enc.detach()
        if w_enc_f.dtype != torch.float32:
            w_enc_f = w_enc_f.float()
        b_enc_f = b_enc.detach()
        if b_enc_f.dtype != torch.float32:
            b_enc_f = b_enc_f.float()
        w_dec_f = W_dec.detach()
        if w_dec_f.dtype != torch.float32:
            w_dec_f = w_dec_f.float()
        b_dec_f = b_dec.detach()
        if b_dec_f.dtype != torch.float32:
            b_dec_f = b_dec_f.float()

        # Verify / enforce unit-norm decoder rows in 131k chunks (zero 8.59 GB temporary spike!)
        max_unit_dev = 0.0
        chunk = 131072
        for s0 in range(0, d_sae, chunk):
            s1 = min(d_sae, s0 + chunk)
            norms = torch.linalg.norm(w_dec_f[s0:s1], dim=-1)
            dev_c = float((norms - 1.0).abs().max().item())
            if dev_c > max_unit_dev:
                max_unit_dev = dev_c
            if (not self.decoder_unit_norm) or dev_c > 1e-3:
                w_dec_f[s0:s1].div_(norms.clamp_min(1e-12).unsqueeze(-1))

        self.metadata["max_decoder_unit_norm_dev_before_check"] = max_unit_dev

        self.register_buffer("W_enc", w_enc_f)
        self.register_buffer("b_enc", b_enc_f)
        self.register_buffer("W_dec_unit", w_dec_f)
        self.register_buffer("b_dec", b_dec_f)

    @classmethod
    def from_pretrained_hf(
        cls,
        repo_id: str = QWEN3_MOE_SAE_REPO,
        layer: int = 30,
        *,
        device: torch.device | str = "cpu",
        cpu_staged: bool = True,
    ) -> "Qwen3MoETopKSAE":
        layer_i = int(layer)
        if layer_i not in QWEN3_MOE_SAE_SUPPORTED_LAYERS:
            raise ValueError(
                f"Qwen3-30B-A3B-MoE-SAE only provides layers {QWEN3_MOE_SAE_SUPPORTED_LAYERS}, got {layer_i}"
            )
        from huggingface_hub import hf_hub_download

        cfg_path = hf_hub_download(repo_id=repo_id, filename=f"layer_{layer_i}/config.json")
        st_path = hf_hub_download(repo_id=repo_id, filename=f"layer_{layer_i}/sae.safetensors")

        cfg = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
        sd = _load_safetensors_tensors(st_path)
        missing = [k for k in cls.REQUIRED_KEYS if k not in sd]
        if missing:
            raise KeyError(f"Qwen3 MoE SAE at {st_path} missing keys {missing}; found {sorted(sd.keys())}")

        meta = {
            "repo_id": repo_id,
            "layer": layer_i,
            "config": cfg,
            "cpu_staged": bool(cpu_staged),
            "target_device": str(device),
            "hook_point": cfg.get("hook_point", f"model.model.layers.{layer_i}.mlp"),
            "top_k": int(cfg.get("k", 100)),
            "decoder_unit_norm": bool(cfg.get("decoder_unit_norm", True)),
            "encoder_subtracts_b_dec": bool(cfg.get("encoder_subtracts_b_dec", False)),
        }
        sae = cls(
            W_enc=sd["W_enc"],
            b_enc=sd["b_enc"],
            W_dec=sd["W_dec"],
            b_dec=sd["b_dec"],
            top_k=int(cfg.get("k", 100)),
            decoder_unit_norm=bool(cfg.get("decoder_unit_norm", True)),
            encoder_subtracts_b_dec=bool(cfg.get("encoder_subtracts_b_dec", False)),
            metadata=meta,
        )
        # Release intermediate dict references immediately
        del sd
        gc.collect()
        if not cpu_staged:
            sae = sae.to(device=device)
        return sae

    def move_encoder_to(self, device: torch.device | str) -> None:
        """Stage ONLY `W_enc` and `b_enc` (`8.59 GB`) onto `device` while leaving `W_dec_unit` on CPU."""
        if self.W_enc is None or self.b_enc is None:
            raise RuntimeError("Qwen3MoETopKSAE encoder was offloaded/deleted; cannot move encoder.")
        dev = torch.device(device)
        self._buffers["W_enc"] = self.W_enc.to(device=dev)
        self._buffers["b_enc"] = self.b_enc.to(device=dev)

    def move_decoder_to(self, device: torch.device | str) -> None:
        """Stage ONLY `W_dec_unit` and `b_dec` (`8.59 GB`) onto `device`."""
        dev = torch.device(device)
        self._buffers["W_dec_unit"] = self.W_dec_unit.to(device=dev)
        self._buffers["b_dec"] = self.b_dec.to(device=dev)

    def offload_encoder(self, *, delete: bool = True) -> None:
        _offload_module_encoder(self, ("W_enc", "b_enc"), delete=delete)

    def iter_decoder_tiles(
        self,
        *,
        tile_size: int = 131072,
        device: torch.device | str | None = None,
    ) -> Iterator[tuple[int, int, torch.Tensor]]:
        """Stream `[tile, d_model]` slices of `W_dec_unit` to `device` (`1.07 GB` per 131k tile)."""
        ts = max(1, int(tile_size))
        tgt_dev = torch.device(device) if device is not None else self.W_dec_unit.device
        for s0 in range(0, self.d_sae, ts):
            s1 = min(self.d_sae, s0 + ts)
            tile = self.W_dec_unit[s0:s1]
            if tile.device != tgt_dev:
                tile = tile.to(device=tgt_dev, dtype=torch.float32)
            yield s0, s1, tile

    @torch.no_grad()
    def encode_unit_sparse(
        self,
        x: torch.Tensor,  # [B, d_model]
        *,
        compute_device: torch.device | str | None = None,
        tile_size: int = 131072,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Tiled fp32 TopK encoding returning `(top_vals [B, k], top_idx [B, k])` on CPU.

        When `W_enc` is CPU-staged and `compute_device='cuda'`, streams 131k-feature tiles
        (`1.07 GB` each) through GPU so peak VRAM stays ~1.2 GB instead of 8.59 GB!
        """
        if self.W_enc is None or self.b_enc is None:
            raise RuntimeError("Qwen3MoETopKSAE encoder was offloaded/deleted; cannot encode.")
        orig_ndim = x.ndim
        x_2d = x.unsqueeze(0) if orig_ndim == 1 else x.reshape(-1, self.d_model)
        dev = torch.device(compute_device) if compute_device is not None else self.W_enc.device
        x_f = x_2d.to(device=dev, dtype=torch.float32)
        if self.encoder_subtracts_b_dec:
            x_f = x_f - self.b_dec.to(device=dev, dtype=torch.float32)

        b_sz = int(x_f.shape[0])
        k_eff = min(self.top_k, self.d_sae)
        ts = max(k_eff, int(tile_size))

        best_vals: torch.Tensor | None = None
        best_idx: torch.Tensor | None = None

        for s0 in range(0, self.d_sae, ts):
            s1 = min(self.d_sae, s0 + ts)
            w_tile = self.W_enc[:, s0:s1]
            b_tile = self.b_enc[s0:s1]
            if w_tile.device != dev:
                w_tile = w_tile.to(device=dev, dtype=torch.float32)
                b_tile = b_tile.to(device=dev, dtype=torch.float32)
            pre = F.relu(x_f @ w_tile + b_tile)
            k_loc = min(k_eff, s1 - s0)
            v_loc, i_loc = torch.topk(pre, k=k_loc, dim=-1, largest=True, sorted=False)
            i_loc = i_loc + int(s0)
            if best_vals is None:
                best_vals, best_idx = v_loc, i_loc
            else:
                assert best_idx is not None
                cat_v = torch.cat([best_vals, v_loc], dim=-1)
                cat_i = torch.cat([best_idx, i_loc], dim=-1)
                top_v, pick = torch.topk(cat_v, k=k_eff, dim=-1, largest=True, sorted=False)
                best_vals = top_v
                best_idx = cat_i.gather(-1, pick)
            del pre, w_tile, b_tile

        assert best_vals is not None and best_idx is not None
        order = torch.argsort(best_vals, dim=-1, descending=True)
        best_vals = best_vals.gather(-1, order).cpu()
        best_idx = best_idx.gather(-1, order).cpu()
        if orig_ndim == 1:
            return best_vals[0], best_idx[0]
        return best_vals.reshape(*x.shape[:-1], k_eff), best_idx.reshape(*x.shape[:-1], k_eff)

    @torch.no_grad()
    def encode_unit(
        self,
        x: torch.Tensor,
        *,
        compute_device: torch.device | str | None = None,
        tile_size: int = 131072,
    ) -> torch.Tensor:
        """Encode `x [..., d_model]` -> dense fp32 TopK coords `[..., d_sae]` (CPU when staged)."""
        vals, idx = self.encode_unit_sparse(x, compute_device=compute_device, tile_size=tile_size)
        out = torch.zeros((*x.shape[:-1], self.d_sae), dtype=torch.float32, device="cpu")
        out.scatter_(-1, idx, vals)
        return out

    @torch.no_grad()
    def decode_sparse(
        self,
        top_vals: torch.Tensor,  # [..., k]
        top_idx: torch.Tensor,  # [..., k]
    ) -> torch.Tensor:
        """Decode sparse `(top_vals, top_idx)` directly via row gather (zero full-matrix matmul!)."""
        orig_prefix = top_vals.shape[:-1]
        v_2d = top_vals.reshape(-1, top_vals.shape[-1]).to(device=self.W_dec_unit.device, dtype=torch.float32)
        i_2d = top_idx.reshape(-1, top_idx.shape[-1]).to(device=self.W_dec_unit.device, dtype=torch.long)
        rows = self.W_dec_unit[i_2d]  # [B, k, d_model]
        y_hat = (v_2d.unsqueeze(-1) * rows).sum(dim=1) + self.b_dec.to(device=self.W_dec_unit.device)
        return y_hat.reshape(*orig_prefix, self.d_model)

    @torch.no_grad()
    def decode_unit(
        self,
        c: torch.Tensor,
        *,
        compute_device: torch.device | str | None = None,
        tile_size: int = 131072,
    ) -> torch.Tensor:
        """Decode `c [..., d_sae]` -> `y_hat [..., d_model]` using sparse gather when sparse, else tiled matmul."""
        orig_prefix = c.shape[:-1]
        c_2d = c.reshape(-1, self.d_sae)
        b_sz = int(c_2d.shape[0])
        nz_mask = c_2d.abs() > 0.0
        mean_nnz = float(nz_mask.float().sum(dim=-1).mean().item()) if b_sz > 0 else 0.0

        # Fast sparse row-gather path (handles TopK-100 / sparse delta_c in <2ms on CPU!)
        if mean_nnz <= min(4096.0, 0.05 * float(self.d_sae)):
            dev = self.W_dec_unit.device
            out = self.b_dec.to(device=dev, dtype=torch.float32).unsqueeze(0).expand(b_sz, self.d_model).clone()
            r_idx, col_idx = nz_mask.nonzero(as_tuple=True)
            if r_idx.numel() > 0:
                vals = c_2d[r_idx, col_idx].to(device=dev, dtype=torch.float32)
                rows = self.W_dec_unit.index_select(0, col_idx.to(device=dev, dtype=torch.long))
                out.index_add_(0, r_idx.to(device=dev, dtype=torch.long), rows * vals.unsqueeze(-1))
            return out.reshape(*orig_prefix, self.d_model)

        # Dense fallback: tiled streaming matmul
        dev = torch.device(compute_device) if compute_device is not None else self.W_dec_unit.device
        acc = torch.zeros((b_sz, self.d_model), device=dev, dtype=torch.float32)
        for s0, s1, w_tile in self.iter_decoder_tiles(tile_size=tile_size, device=dev):
            c_tile = c_2d[:, s0:s1].to(device=dev, dtype=torch.float32)
            acc.addmm_(c_tile, w_tile)
        acc = acc + self.b_dec.to(device=dev, dtype=torch.float32)
        return acc.reshape(*orig_prefix, self.d_model)

    @torch.no_grad()
    def project_grad(
        self,
        grad_out: torch.Tensor,  # [B, d_model]
        *,
        compute_device: torch.device | str | None = None,
        tile_size: int = 131072,
        out_device: torch.device | str = "cpu",
    ) -> torch.Tensor:
        """Compute `grad_out @ W_dec_unit^T` (`[B, d_sae]`) via 131k-tile streaming."""
        dev = torch.device(compute_device) if compute_device is not None else self.W_dec_unit.device
        out_dev = torch.device(out_device)
        g_f = grad_out.to(device=dev, dtype=torch.float32)
        b_sz = int(g_f.shape[0])
        out = torch.empty((b_sz, self.d_sae), device=out_dev, dtype=torch.float32)
        for s0, s1, w_tile in self.iter_decoder_tiles(tile_size=tile_size, device=dev):
            proj = g_f @ w_tile.transpose(0, 1)  # [B, tile]
            out[:, s0:s1] = proj.to(device=out_dev)
        return out

    @torch.no_grad()
    def forward_with_metrics(
        self,
        x: torch.Tensor,
        target_y: torch.Tensor | None = None,
        *,
        compute_device: torch.device | str | None = None,
        tile_size: int = 131072,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
        vals, idx = self.encode_unit_sparse(x, compute_device=compute_device, tile_size=tile_size)
        y_hat = self.decode_sparse(vals, idx)
        c = torch.zeros((*x.shape[:-1], self.d_sae), dtype=torch.float32, device="cpu")
        c.scatter_(-1, idx, vals)
        y_ref = target_y if target_y is not None else x
        metrics = _compute_recon_metrics(y_ref, y_hat, c)
        return y_hat, c, metrics


def load_qwen3_moe_sae(
    layer: int = 30,
    device: torch.device | str = "cpu",
    cpu_staged: bool = True,
) -> LoadedDictionary:
    """Load official `ByteDance-Seed/Qwen3-30B-A3B-MoE-SAE` (TopK k=100, 1M latents).

    Loads onto CPU by default (`cpu_staged=True`) so Phase B can stage `W_enc` alone
    (`8.59 GB`), encode, call `offload_encoder()`, and stream `W_dec` in 131k tiles.
    """
    sae = Qwen3MoETopKSAE.from_pretrained_hf(
        repo_id=QWEN3_MOE_SAE_REPO,
        layer=int(layer),
        device=device,
        cpu_staged=bool(cpu_staged),
    )
    return LoadedDictionary(
        name=f"qwen3_moe_sae_L{int(layer)}_1M_topk{sae.top_k}",
        family="qwen3_moe_sae",
        site="mlp_out",
        layer=int(layer),
        d_model=sae.d_model,
        d_sae=sae.d_sae,
        kind="moe_sae",
        sae_obj=sae,
        metadata=dict(sae.metadata),
    )


# ===========================================================================
# 5. Synthetic Dictionary Builders (`--dryrun-synthetic` CPU/CUDA Tests)
# ===========================================================================


def build_synthetic_gemma_scope_sae(
    d_model: int,
    d_sae: int,
    *,
    seed: int = 0,
    device: torch.device | str = "cpu",
    threshold_val: float = 0.20,
) -> GemmaScopeJumpReLUSAE:
    """Build a synthetic Gemma-Scope JumpReLU SAE exercising unit-row normalization."""
    gen = torch.Generator(device="cpu")
    gen.manual_seed(sha256_seed("u1_synthetic_gemma_scope_sae", d_model, d_sae, seed))
    w_dec_raw = torch.randn((d_sae, d_model), generator=gen, dtype=torch.float32)
    row_scales = torch.linspace(0.5, 2.0, d_sae, dtype=torch.float32)
    w_dec_raw = F.normalize(w_dec_raw, dim=-1, eps=1e-12) * row_scales.unsqueeze(-1)
    w_enc_raw = w_dec_raw.transpose(0, 1).contiguous() * (1.0 / max(math.sqrt(d_sae / d_model), 1.0))
    b_enc_raw = torch.full((d_sae,), -0.05, dtype=torch.float32)
    b_dec_raw = torch.zeros((d_model,), dtype=torch.float32)
    thresh = torch.full((d_sae,), float(threshold_val), dtype=torch.float32)
    return GemmaScopeJumpReLUSAE(
        W_enc=w_enc_raw,
        b_enc=b_enc_raw,
        W_dec=w_dec_raw,
        b_dec=b_dec_raw,
        threshold=thresh,
        metadata={"synthetic": True, "family": "gemma_scope_9b", "d_model": d_model, "d_sae": d_sae},
    ).to(device=device)


def build_synthetic_dictionary(
    d_model: int,
    d_sae: int,
    kind: str = "sae",
    seed: int = 0,
    *,
    device: torch.device | str = "cpu",
    family: str = "synthetic",
    site: str = "mlp_out",
    layer: int = 4,
    top_k: int | None = None,
) -> LoadedDictionary:
    """Build a well-conditioned synthetic `LoadedDictionary` for CPU/CUDA dry-run tests.

    Supports `kind in {'sae', 'transcoder', 'moe_sae'}`.
    """
    if kind not in ("sae", "transcoder", "moe_sae"):
        raise ValueError(f"Unsupported synthetic kind {kind!r}; expected 'sae', 'transcoder', or 'moe_sae'")

    d_m, d_s = int(d_model), int(d_sae)
    gen = torch.Generator(device="cpu")
    gen.manual_seed(sha256_seed("u1_synthetic_dict", kind, family, d_m, d_s, seed))

    if kind == "moe_sae":
        k_val = int(top_k) if top_k is not None else min(16, max(4, d_s // 8))
        w_dec = F.normalize(torch.randn((d_s, d_m), generator=gen, dtype=torch.float32), dim=-1, eps=1e-12)
        w_enc = w_dec.transpose(0, 1).contiguous() * (1.0 / max(math.sqrt(d_s / d_m), 1.0))
        b_enc = torch.full((d_s,), -0.02, dtype=torch.float32)
        b_dec = torch.zeros((d_m,), dtype=torch.float32)
        obj: Any = Qwen3MoETopKSAE(
            W_enc=w_enc,
            b_enc=b_enc,
            W_dec=w_dec,
            b_dec=b_dec,
            top_k=k_val,
            decoder_unit_norm=True,
            encoder_subtracts_b_dec=False,
            metadata={"synthetic": True, "kind": "moe_sae", "top_k": k_val},
        ).to(device=device)
    elif family.lower().startswith("gemma"):
        obj = build_synthetic_gemma_scope_sae(d_m, d_s, seed=seed, device=device)
    else:
        w_dec_raw = torch.randn((d_m, d_s), generator=gen, dtype=torch.float32)
        col_scales = torch.linspace(0.4, 2.0, d_s, dtype=torch.float32)
        w_dec_raw = F.normalize(w_dec_raw, dim=0, eps=1e-12) * col_scales.unsqueeze(0)
        w_enc_raw = w_dec_raw.transpose(0, 1).contiguous() * (1.0 / max(math.sqrt(d_s / d_m), 1.0))
        b_enc_raw = torch.full((d_s,), -0.05, dtype=torch.float32)
        b_dec_raw = torch.zeros((d_m,), dtype=torch.float32)
        # For transcoders exercise asymmetric dataset norm_in vs norm_out
        norm_in = math.sqrt(float(d_m)) if kind == "transcoder" else 4.0
        norm_out = 2.0 if kind == "transcoder" else 4.0
        obj = LlamaScopeJumpReLUSAE(
            encoder_weight=w_enc_raw,
            encoder_bias=b_enc_raw,
            decoder_weight=w_dec_raw,
            decoder_bias=b_dec_raw,
            jump_relu_threshold=0.20,
            dataset_avg_norm_in=norm_in,
            dataset_avg_norm_out=norm_out,
            apply_decoder_bias_to_pre_encoder=False,
            sparsity_include_decoder_norm=True,
            metadata={"synthetic": True, "kind": kind, "d_model": d_m, "d_sae": d_s},
        ).to(device=device)

    return LoadedDictionary(
        name=f"synthetic_{kind}_L{int(layer)}_{site}_{d_s}",
        family=family,
        site=site,
        layer=int(layer),
        d_model=d_m,
        d_sae=d_s,
        kind=kind,
        sae_obj=obj,
        metadata={"synthetic": True, "kind": kind, "seed": int(seed), **obj.metadata},
    )


__all__ = [
    "LoadedDictionary",
    "GEMMA_SCOPE_CANONICAL_L0",
    "GEMMA_SCOPE_2B_TC_CANONICAL_L0",
    "QWEN3_MOE_SAE_REPO",
    "QWEN3_MOE_SAE_SUPPORTED_LAYERS",
    "LlamaScopeJumpReLUSAE",
    "GemmaScopeJumpReLUSAE",
    "Qwen3MoETopKSAE",
    "resolve_llama_scope_spec",
    "resolve_llama_scope_transcoder_spec",
    "resolve_gemma_scope_spec",
    "resolve_gemma_scope_2b_transcoder_spec",
    "load_llama_scope_sae",
    "load_llama_scope_transcoder",
    "load_gemma_scope_9b_sae",
    "load_gemma_scope_2b_transcoder",
    "load_qwen3_moe_sae",
    "build_synthetic_gemma_scope_sae",
    "build_synthetic_dictionary",
]
