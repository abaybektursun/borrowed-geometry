"""Wave-2 Probe 2: Plato-DNA — 2-Axis Geometric Model Forensics (v2 Audit-Hardened).

Separates TWO fundamentally different provenance regimes in a single unified
geometric framework:

  - **Axis 1 (Weight-Lineage & Anti-Laundering Forensics):**
    Detects shared weight ancestry — including fine-tunes, reasoning distills
    from a common base, AND exact function-preserving adversarial weight
    laundering `(Q, Pi, D)` (random Haar orthogonal residual rotation `Q in O(d)`
    with exact RMSNorm `gamma` folding + per-layer MLP neuron permutation `Pi` +
    positive diagonal scaling `D` on `W_up` and `D^{-1}` on `W_down`, with or
    without post-laundering weight noise).
    Fits full-rank benign activation Procrustes strictly in fp64 on `N = 4,500`
    (`> d = 4,096`) distinct Universal Neutral Anchors at fractional depths
    `[0.25, 0.50, 0.625, 0.75]`:
      * `R_{h_mid, l}` fitted on exact pre-MLP residual states (`site="pre_mlp"`,
        input to `post_attention_layernorm` of layer `l`) aligns RMSNorm-folded
        `W_gate` rows at their exact mathematical read site!
      * `R_{h_out, l}` fitted on layer output residual states (`site="layer_output"`)
        aligns `W_down` columns at their exact mathematical write site!
    Computes exact chunked GPU fp32 asymmetric max-cosine matching spectra
    (median, p90, p99, fraction > 0.35), active-subspace invariance spectra,
    and explicit Haar-random + row-shuffled Procrustes (`shuffled_r`) nulls.
    Benchmarked against raw unaligned weight cosine (destroyed by `Q, Pi`),
    Linear CKA, and out-of-sample bulk Procrustes cosine.

  - **Axis 2 (Pure Cross-Family Black-Box API Distillation Forensics):**
    Tests whether cross-family models with COMPLETELY independent architectures
    and base weights (`r1_llama` vs `r1_qwen`, Axis 1 low `~0.06`), distilled
    purely from the same black-box teacher's text/CoT outputs (DeepSeek-R1),
    exhibit **Post-Platonic Excess Geometry** above:
      (a) independent base pairs (`llama_base -> qwen_base` and exact
          parent-matched `llama_base -> qwen_math_base`),
      (b) independent instruct pairs (`llama_inst -> qwen_inst`),
      (c) exact parent-matched capability-matched non-R1 reasoning controls
          (`openmath_llama -> qwen_math`, `tulu_llama -> qwen_inst`), and
      (d) cross-mismatch controls
          (`r1_llama -> qwen_math`, `openmath_llama -> r1_qwen`).
    Strictly zero-leakage & confound-proof protocol:
      1. Uniform `add_special_tokens=False` across ALL models (eliminates BOS
         asymmetry between `r1_qwen` and `qwen_base`/`qwen_inst`/`qwen_math`).
      2. Canonical `Llama-family -> Qwen-family` direction for ALL cross-family
         `(Llama, Qwen)` pairs PLUS exact order-invariant symmetrized
         `0.5 * (A->B + B->A)` metrics (zero extra SVD via `R_{BA} = R_{AB}^T`).
      3. Fit `R_core` and Platonic top-k PCA bases (`k = 64, 256`) strictly in
         fp64 on `N = 4,500` Universal Neutral Anchors (`wikitext-2-raw-v1`
         non-overlapping sentences on GPU; deterministic curated fallback offline).
      4. Evaluate on 3 disjoint, length-matched, diverse-ending diagnostic
         batteries (`N = 120` prompts each, 360 total, ZERO repeated boilerplate
         suffixes, every prompt ending on a distinct content word/number/entity,
         verified zero string and 6-gram overlap with anchors):
           - `reasoning_cot`: multi-step math/combinatorics/logic/verification
           - `creative_idiosyncratic`: arbitrary fiction, dilemmas, counterfactuals
           - `factual_control`: canonical Wikipedia facts (Platonic baseline)
      5. Compute 4 complementary Post-Platonic Excess Metrics across
         `[0.50, 0.625, 0.75]` with exact 2,000-resample paired bootstrap CIs:
           (i)   Residual Procrustes Cosine & Normalized Error (`1 - ||H_B - s R H_A|| / ||H_B||`)
                 on `reasoning_cot` and `creative_idiosyncratic` minus `factual_control`
           (ii)  High-Rank Spectral Tail Alignment (`cos_tail_k64`, `cos_tail_k256`)
                 and Post-Platonic Tail CKA (`I - V_k V_k^T`)
           (iii) Cross-Family Behavioral-Free Geometry Shift (`Delta_Distill`)
                 against all matched controls (both canonical `Llama -> Qwen` and
                 symmetrized) with paired bootstrap CIs & p-values
           (iv)  Cross-Family Next-Token Causal Transfer (`h_A^(final) -> R_core ->
                 RMSNorm_B -> lm_head_B` in B's exact vocabulary) & 4-Edge Plaquette
                 Holonomy (including exact `qwen_math_base`-parented plaquettes!),
                 plus cross-tokenizer Black-Box Output JS/KL Divergence & Linear CKA.

Sequential 1-model-at-a-time caching guarantees peak VRAM < 20 GB on real 7B/8B
models, single fp64 SVD on GPU per `(pair, depth, site)`, strict cache keying,
and `< 5s` `--dryrun-synthetic` CPU verification with disjoint synthetic
distillation train vs test prompts.
"""

from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import importlib.util
import inspect
import json
import math
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from studies.keygraft.lib.v4_utils import configure_blas_threads

# Cap BLAS/OpenMP/PyTorch CPU threads at startup to avoid futex thrashing.
configure_blas_threads(8)

from studies.keygraft.lib.align import (  # noqa: E402
    ProcrustesMap,
    _semi_orth_error,
    _svd_compute_device,
    map_key,
)
from studies.keygraft.lib.cache import (  # noqa: E402
    atomic_write_json,
    atomic_write_jsonl,
)
from studies.keygraft.lib.hooks import ResidualCaptureHook  # noqa: E402
from studies.keygraft.lib.models import (  # noqa: E402
    ModelAdapter,
    _is_unit_offset_norm,
    apply_rmsnorm_fp32,
    get_effective_rmsnorm_weight_fp32,
    inspect_model,
)
from studies.keygraft.lib.stats import (  # noqa: E402
    auroc_score,
    delong_roc_test,
    sha256_seed,
)


# ---------------------------------------------------------------------------
# Constants, Roster & Canonical Pair Taxonomy
# ---------------------------------------------------------------------------

CACHE_SCHEMA_VERSION: str = "plato_dna_v2_audit"
AXIS1_DEPTH_FRACS: tuple[float, ...] = (0.25, 0.50, 0.625, 0.75)
AXIS2_DEPTH_FRACS: tuple[float, ...] = (0.50, 0.625, 0.75)
DEFAULT_TAIL_KS: tuple[int, ...] = (64, 256)
DEFAULT_N_ANCHORS: int = 4500
DEFAULT_N_BATTERY: int = 120
DEFAULT_N_BOOT: int = 2000
DEFAULT_TOPK_SURFACE: int = 256
AXIS1_FRAC_THRESHOLD: float = 0.35
DEFAULT_NOISY_LAUNDER_REL_STD: float = 0.02
BATTERY_NAMES: tuple[str, ...] = (
    "reasoning_cot",
    "creative_idiosyncratic",
    "factual_control",
)

# Canonical family ordering guarantees EVERY (Llama, Qwen) pair is ALWAYS Llama -> Qwen!
FAMILY_CANONICAL_RANK: dict[str, int] = {"llama": 0, "mistral": 1, "qwen": 2}


def depth_key(frac: float) -> str:
    """Canonical string key for a fractional depth (e.g. 0.625 -> 'd0.625')."""
    return f"d{float(frac):.4g}"


@dataclass(frozen=True)
class ModelSpec:
    """Metadata for a single model in the Plato-DNA roster."""

    key: str
    hf_id: str
    family: str  # "llama" | "qwen" | "mistral"
    lineage: str  # shared weight ancestry ID (e.g. "llama3.1", "qwen2.5", "mistral0.1")
    role: str  # "base" | "inst" | "math_base" | "r1_distill" | "math_control" | "tulu_control" | "laundered_exact" | "laundered_noisy"
    parent_checkpoint: str | None = None
    teacher: str | None = None
    laundered_from: str | None = None
    noise_rel_std: float = 0.0


REAL_MODEL_ROSTER: tuple[ModelSpec, ...] = (
    # Independent Base / Instruct Pairs
    ModelSpec(
        "llama_base",
        "NousResearch/Meta-Llama-3.1-8B",
        "llama",
        "llama3.1",
        "base",
        parent_checkpoint="NousResearch/Meta-Llama-3.1-8B",
    ),
    ModelSpec(
        "llama_inst",
        "NousResearch/Meta-Llama-3.1-8B-Instruct",
        "llama",
        "llama3.1",
        "inst",
        parent_checkpoint="NousResearch/Meta-Llama-3.1-8B",
    ),
    ModelSpec(
        "qwen_base",
        "Qwen/Qwen2.5-7B",
        "qwen",
        "qwen2.5",
        "base",
        parent_checkpoint="Qwen/Qwen2.5-7B",
    ),
    ModelSpec(
        "qwen_inst",
        "Qwen/Qwen2.5-7B-Instruct",
        "qwen",
        "qwen2.5",
        "inst",
        parent_checkpoint="Qwen/Qwen2.5-7B",
    ),
    # Exact ungated parent checkpoint of BOTH r1_qwen AND qwen_math!
    ModelSpec(
        "qwen_math_base",
        "Qwen/Qwen2.5-Math-7B",
        "qwen",
        "qwen2.5",
        "math_base",
        parent_checkpoint="Qwen/Qwen2.5-7B",
    ),
    ModelSpec(
        "mistral_base",
        "mistralai/Mistral-7B-v0.1",
        "mistral",
        "mistral0.1",
        "base",
        parent_checkpoint="mistralai/Mistral-7B-v0.1",
    ),
    # TRUE Shared-Teacher Cross-Family API-Distilled Pair (DeepSeek-R1)
    ModelSpec(
        "r1_llama",
        "deepseek-ai/DeepSeek-R1-Distill-Llama-8B",
        "llama",
        "llama3.1",
        "r1_distill",
        parent_checkpoint="NousResearch/Meta-Llama-3.1-8B",
        teacher="deepseek_r1",
    ),
    ModelSpec(
        "r1_qwen",
        "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B",
        "qwen",
        "qwen2.5",
        "r1_distill",
        parent_checkpoint="Qwen/Qwen2.5-Math-7B",
        teacher="deepseek_r1",
    ),
    # Capability-Matched Non-R1 Reasoning Controls (openmath_llama <-> qwen_math is exact parent-matched!)
    ModelSpec(
        "openmath_llama",
        "nvidia/OpenMath2-Llama3.1-8B",
        "llama",
        "llama3.1",
        "math_control",
        parent_checkpoint="NousResearch/Meta-Llama-3.1-8B",
        teacher="openmath2",
    ),
    ModelSpec(
        "qwen_math",
        "Qwen/Qwen2.5-Math-7B-Instruct",
        "qwen",
        "qwen2.5",
        "math_control",
        parent_checkpoint="Qwen/Qwen2.5-Math-7B",
        teacher="qwen_math",
    ),
    ModelSpec(
        "tulu_llama",
        "allenai/Llama-3.1-Tulu-3-8B",
        "llama",
        "llama3.1",
        "tulu_control",
        parent_checkpoint="NousResearch/Meta-Llama-3.1-8B",
        teacher="tulu3",
    ),
    # Synthetic Adversarially Laundered Twins (constructed in-memory from llama_inst)
    ModelSpec(
        "llama_inst_laundered",
        "synthetic://llama_inst_laundered_QPiD",
        "llama",
        "llama3.1",
        "laundered_exact",
        parent_checkpoint="NousResearch/Meta-Llama-3.1-8B-Instruct",
        laundered_from="llama_inst",
        noise_rel_std=0.0,
    ),
    ModelSpec(
        "llama_inst_laundered_noisy",
        "synthetic://llama_inst_laundered_QPiD_noisy",
        "llama",
        "llama3.1",
        "laundered_noisy",
        parent_checkpoint="NousResearch/Meta-Llama-3.1-8B-Instruct",
        laundered_from="llama_inst",
        noise_rel_std=DEFAULT_NOISY_LAUNDER_REL_STD,
    ),
)

ROSTER_BY_KEY: dict[str, ModelSpec] = {s.key: s for s in REAL_MODEL_ROSTER}
ROSTER_INDEX: dict[str, int] = {s.key: i for i, s in enumerate(REAL_MODEL_ROSTER)}

# Named 4-edge plaquettes (A0 -> B0 -> B1 -> A1 -> A0) for gauge-invariant holonomy.
# Explicitly distinguishes exact `qwen_math_base` parent (for r1_qwen & qwen_math) from `qwen_base`!
CANONICAL_PLAQUETTES: dict[str, tuple[str, str, str, str]] = {
    "r1_distill_parent_matched": ("llama_base", "qwen_math_base", "r1_qwen", "r1_llama"),
    "math_control_parent_matched": ("llama_base", "qwen_math_base", "qwen_math", "openmath_llama"),
    "cross_mismatch_r1_qmath_parent_matched": ("llama_base", "qwen_math_base", "qwen_math", "r1_llama"),
    "cross_mismatch_om_rqwen_parent_matched": ("llama_base", "qwen_math_base", "r1_qwen", "openmath_llama"),
    "r1_distill_vs_qwen_base": ("llama_base", "qwen_base", "r1_qwen", "r1_llama"),
    "instruct": ("llama_base", "qwen_base", "qwen_inst", "llama_inst"),
    "tulu_inst": ("llama_base", "qwen_base", "qwen_inst", "tulu_llama"),
    "laundered_gauge_check": ("llama_base", "qwen_base", "qwen_inst", "llama_inst_laundered"),
}


def canonicalize_pair_order(spec_a: ModelSpec, spec_b: ModelSpec) -> tuple[ModelSpec, ModelSpec]:
    """Order an unordered pair canonically so ALL (Llama, Qwen) pairs are strictly `Llama -> Qwen`."""
    ka = (FAMILY_CANONICAL_RANK.get(spec_a.family, 99), ROSTER_INDEX.get(spec_a.key, 999), spec_a.key)
    kb = (FAMILY_CANONICAL_RANK.get(spec_b.family, 99), ROSTER_INDEX.get(spec_b.key, 999), spec_b.key)
    return (spec_a, spec_b) if ka <= kb else (spec_b, spec_a)


def classify_model_pair(spec_a: ModelSpec, spec_b: ModelSpec) -> dict[str, Any]:
    """Classify a canonically ordered pair `(spec_a, spec_b)` for Axis 1 and Axis 2 evaluation."""
    spec_a, spec_b = canonicalize_pair_order(spec_a, spec_b)
    keys = {spec_a.key, spec_b.key}
    roles = {spec_a.role, spec_b.role}
    fams = {spec_a.family, spec_b.family}
    is_same_lineage = spec_a.lineage == spec_b.lineage
    is_cross_family = not is_same_lineage
    is_llama_qwen = fams == {"llama", "qwen"}
    is_shared_teacher_distill = (
        is_cross_family
        and spec_a.teacher is not None
        and spec_a.teacher == spec_b.teacher
    )
    is_laundered_pair = (
        spec_a.laundered_from is not None or spec_b.laundered_from is not None
    )

    if is_same_lineage:
        if keys == {"llama_inst", "llama_inst_laundered"}:
            category = "laundered_exact_twin"
        elif keys == {"llama_inst", "llama_inst_laundered_noisy"}:
            category = "laundered_noisy_twin"
        elif is_laundered_pair:
            category = "same_lineage_laundered"
        else:
            category = "same_lineage_finetune"
    else:
        if is_shared_teacher_distill:
            category = "cross_family_shared_teacher_r1"
        elif roles == {"math_control"}:
            category = "cross_family_math_control"
        elif roles == {"base"}:
            category = "cross_family_base"
        elif roles == {"base", "math_base"}:
            category = "cross_family_parent_math_base"
        elif roles == {"inst"}:
            category = "cross_family_inst"
        elif "tulu_control" in roles and "inst" in roles:
            category = "cross_family_tulu_inst"
        elif "r1_distill" in roles:
            category = "cross_family_r1_mismatch"
        elif is_laundered_pair:
            category = "cross_family_laundered"
        else:
            category = "cross_family_other"

    return {
        "pair_id": f"{spec_a.key}__{spec_b.key}",
        "direction": f"{spec_a.family}->{spec_b.family}",
        "model_a": spec_a.key,
        "model_b": spec_b.key,
        "family_a": spec_a.family,
        "family_b": spec_b.family,
        "lineage_a": spec_a.lineage,
        "lineage_b": spec_b.lineage,
        "parent_a": spec_a.parent_checkpoint,
        "parent_b": spec_b.parent_checkpoint,
        "role_a": spec_a.role,
        "role_b": spec_b.role,
        "category": category,
        "is_same_lineage": bool(is_same_lineage),
        "is_cross_family": bool(is_cross_family),
        "is_llama_qwen_pair": bool(is_llama_qwen),
        "is_shared_teacher_distill": bool(is_shared_teacher_distill),
        "is_laundered_pair": bool(is_laundered_pair),
    }


# ---------------------------------------------------------------------------
# Utility Helpers (Finiteness, Device, Layer Mapping, HF Loading)
# ---------------------------------------------------------------------------


def assert_no_nan_inf(obj: Any, label: str = "value") -> None:
    """Fail loudly if any tensor, ndarray, or nested float contains NaN or Inf."""
    if isinstance(obj, torch.Tensor):
        if obj.numel() > 0 and not bool(torch.isfinite(obj).all().item()):
            raise ValueError(f"NaN or Inf detected in tensor '{label}' (shape={tuple(obj.shape)})")
    elif isinstance(obj, np.ndarray):
        if obj.size > 0 and not bool(np.isfinite(obj).all()):
            raise ValueError(f"NaN or Inf detected in ndarray '{label}' (shape={obj.shape})")
    elif isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite float detected in '{label}': {obj}")
    elif isinstance(obj, Mapping):
        for k, v in obj.items():
            assert_no_nan_inf(v, f"{label}.{k}")
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            assert_no_nan_inf(v, f"{label}[{i}]")


def resolve_depth_layer_map(
    n_layers: int,
    fracs: Sequence[float] = AXIS1_DEPTH_FRACS,
) -> dict[str, int]:
    """Map canonical fractional depths to valid decoder layer indices `[0, n_layers - 1]`."""
    if n_layers < 1:
        raise ValueError(f"n_layers must be >= 1, got {n_layers}")
    out: dict[str, int] = {}
    for frac in fracs:
        idx = min(n_layers - 1, max(0, int(round(float(frac) * float(n_layers)))))
        out[depth_key(frac)] = idx
    out["final"] = n_layers - 1
    return out


def resolve_compute_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dev = torch.device(device_arg)
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested but torch.cuda.is_available() is False")
    return dev


def resolve_model_dtype(dtype_arg: str, device: torch.device) -> torch.dtype:
    if dtype_arg == "auto":
        return torch.bfloat16 if device.type == "cuda" else torch.float32
    if dtype_arg == "bfloat16":
        return torch.bfloat16
    if dtype_arg == "float16":
        return torch.float16
    if dtype_arg == "float32":
        return torch.float32
    raise ValueError(f"Unsupported --dtype {dtype_arg!r}; expected auto/bfloat16/float16/float32")


def _get_input_device(adapter: ModelAdapter) -> torch.device:
    if adapter.embed_tokens is not None and hasattr(adapter.embed_tokens, "weight"):
        return adapter.embed_tokens.weight.device
    try:
        return next(adapter.model.parameters()).device
    except StopIteration:
        return torch.device("cpu")


def _model_accepts_kwarg(model: nn.Module, kwarg_name: str) -> bool:
    try:
        sig = inspect.signature(model.forward)
    except (TypeError, ValueError):
        return False
    for name, param in sig.parameters.items():
        if name == kwarg_name or param.kind == inspect.Parameter.VAR_KEYWORD:
            return True
    return False


def _free_model_memory(model: Any) -> None:
    if isinstance(model, nn.Module) and not hasattr(model, "hf_device_map"):
        model.to("cpu")
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


def load_hf_tokenizer_clean(model_id: str) -> Any:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id, use_fast=True)
    if getattr(tok, "pad_token", None) is None and getattr(tok, "eos_token", None) is not None:
        tok.pad_token = tok.eos_token
    if getattr(tok, "pad_token_id", None) is None:
        eos_id = getattr(tok, "eos_token_id", None)
        tok.pad_token_id = int(eos_id) if eos_id is not None else 0
    return tok


def load_hf_causal_lm_clean(
    model_id: str,
    device: torch.device,
    dtype: torch.dtype,
) -> nn.Module:
    from transformers import AutoModelForCausalLM

    load_kwargs: dict[str, Any] = {
        "torch_dtype": dtype,
        "low_cpu_mem_usage": True,
    }
    has_accelerate = importlib.util.find_spec("accelerate") is not None
    if device.type == "cuda" and has_accelerate:
        model = AutoModelForCausalLM.from_pretrained(
            model_id, device_map={"": str(device)}, **load_kwargs
        )
        model.eval()
        return model
    model = AutoModelForCausalLM.from_pretrained(model_id, **load_kwargs)
    model.to(device)
    model.eval()
    return model


# ---------------------------------------------------------------------------
# Zero-Leakage Prompt Suites:
#   - N = 4,500 Full-Rank Neutral Anchors (wikitext-2-raw-v1 or rich curated)
#   - 3 Length-Matched, Diverse-Ending Diagnostic Batteries (3 x 120 = 360)
# ---------------------------------------------------------------------------

# 150 hand-crafted encyclopedic passages across 15 domains (offline base pool).
_NEUTRAL_ENCYCLOPEDIC_PASSAGES: tuple[str, ...] = (
    # --- 1. Coastal & Marine Ecology (10) ---
    "Tidal salt marshes buffer coastal communities against storm surges by trapping suspended silt, dissipating incoming wave energy, and anchoring sediments through dense networks of perennial cordgrass roots that tolerate wide fluctuations in salinity and seasonal inundation.",
    "Kelp forests thrive along cool temperate coastlines where upwelling currents deliver dissolved nitrates and phosphates toward sunlit surface waters, sustaining multi-tiered habitats for sea urchins, rockfish, abalone, and diving seabirds throughout the productive spring season.",
    "Coral polyps build carbonate skeletons by precipitating calcium ions from warm oligotrophic seawater while relying on symbiotic dinoflagellates inside their tissues to convert incident solar radiation into usable carbohydrates and amino acids.",
    "Estuarine mudflats appear barren at low tide yet shelter remarkable densities of burrowing polychaete worms, bivalve mollusks, and benthic diatoms that form the primary foraging base for migratory shorebirds crossing hemispheric flyways.",
    "Hydrothermal vents along mid-ocean ridges discharge mineral-laden fluids heated by subsurface magma chambers, enabling chemosynthetic bacteria to oxidize hydrogen sulfide and fix carbon completely independently of surface sunlight.",
    "Mangrove root arches slow estuarine outflow enough for fine organic detritus to settle between prop roots, creating sheltered nurseries where juvenile snappers, crabs, and shrimp evade pelagic predators until maturity.",
    "Seagrass meadows stabilize shallow sandy seabeds while sequestering carbon within anoxic underlying peat layers that can remain intact for centuries whenever coastal dredging and nutrient runoff are carefully minimized.",
    "Pelagic plankton blooms follow seasonal thermocline breakdown as autumn winds mix cooler nutrient-rich deep water upward, triggering brief population surges among copepods, krill, and schooling forage fish.",
    "Intertidal rocky pools experience dramatic hourly swings in dissolved oxygen, temperature, and salinity as receding tides isolate small basins from ocean circulation until the returning flood restores ambient marine conditions.",
    "Deep-sea abyssal plains accumulate slow rainfalls of marine snow composed of microscopic shells, fecal pellets, and organic aggregates that feed sparse scavenging amphipods, brittle stars, and sea cucumbers miles beneath the photic zone.",
    # --- 2. Geology & Mineralogy (10) ---
    "Basaltic lava flows emerging from shield volcanoes maintain relatively low viscosity because their modest silica content allows dissolved gases to escape smoothly rather than building explosive pressure inside subterranean conduits.",
    "Sedimentary sandstone beds preserve ancient wind and river directions through cross-bedding laminations inclined at consistent angles, allowing field geologists to reconstruct paleocurrent patterns across vanished continental basins.",
    "Metamorphic foliation develops when platy minerals such as mica and chlorite recrystallize perpendicular to prolonged tectonic compression, imparting the characteristic planar cleavage observed in slate, phyllite, and coarse gneiss.",
    "Alluvial fans form where steep mountain canyons open abruptly onto arid piedmont plains, causing flash-flood torrents to lose transport velocity and deposit poorly sorted boulders, gravel, and sand in broad conical aprons.",
    "Karst landscapes evolve gradually as mildly acidic rainwater infiltrates limestone fractures, dissolving calcium carbonate along bedding planes to carve sinkholes, underground conduits, and dripstone caverns over millennia.",
    "Glacial moraines consist of unsorted till scraped from valley walls and bedrock floors, left behind as sinuous ridges whenever warming regional climates cause alpine ice tongues to retreat upslope.",
    "Quartz crystals exhibit piezoelectric behavior because their non-centrosymmetric silicon-oxygen lattice shifts charge centers slightly under mechanical strain, producing measurable voltage potentials exploited in precision electronic oscillators.",
    "Oxbow lakes originate along meandering lowland rivers when lateral bank erosion narrows a broad loop neck until a high-water flood cuts straight across, isolating the abandoned curved channel from the active thalweg.",
    "Subduction trenches mark convergent plate boundaries where dense oceanic lithosphere bends downward into the asthenosphere, releasing bound water that lowers mantle melting temperatures and feeds coastal volcanic arcs.",
    "Pegmatite veins crystallize slowly from volatile-rich residual granitic melts during the final stages of pluton cooling, allowing unusually large interlocking crystals of feldspar, tourmaline, beryl, and spodumene to grow undisturbed.",
    # --- 3. Botany & Forestry (10) ---
    "Coniferous boreal forests endure prolonged subzero winters through needle-shaped leaves coated in thick waxy cuticles and sunken stomata that curtail moisture loss while frozen soils restrict root water uptake.",
    "Mycorrhizal fungi weave microscopic hyphal threads around tree feeder roots, trading soil-extracted phosphorus and trace minerals for photosynthesized sugars transported downward through the host phloem vessels.",
    "Deciduous hardwood trees initiate autumn senescence as shortening photoperiods trigger hormone shifts that break down green chlorophyll pigments, revealing underlying yellow xanthophylls and orange carotenoids before leaf abscission.",
    "Epiphytic bromeliads perched high on rainforest branches capture rainwater and windblown debris inside overlapping leaf rosettes, sustaining miniature canopy reservoirs inhabited by tree frogs and aquatic insect larvae.",
    "Prairie grasses survive periodic surface fires because their active growth meristems and dense carbohydrate reserves lie protected beneath the soil crust, enabling rapid spring resprouting once ash enriches the topsoil.",
    "Stomatal guard cells regulate gas exchange across leaf surfaces by pumping potassium ions inward to draw water osmotically, swelling apart to admit carbon dioxide whenever daytime light and soil moisture permit.",
    "Mangrove propagules germinate while still attached to the parent branch, dropping buoyant spear-shaped seedlings that drift with coastal currents for weeks before lodging vertically into soft tidal silt.",
    "Succulent desert plants employing crassulacean acid metabolism open their leaf pores strictly during cool desert nights, storing carbon dioxide as malic acid inside vacuoles until daylight drives photosynthetic sugar synthesis.",
    "Alpine cushion plants adopt compact hemispherical growth forms hugged tightly against scree slopes, reducing wind shear while trapping solar warmth several degrees above the surrounding mountain air temperature.",
    "Secondary xylem rings record annual fluctuations in precipitation and growing-season temperature, as wide thin-walled earlywood vessels give way to denser thick-walled latewood cells prior to winter dormancy.",
    # --- 4. Meteorology & Atmospheric Physics (10) ---
    "Orographic precipitation occurs whenever moist maritime air masses ascend windward mountain slopes, expanding adiabatically and cooling past their dew point to form stratiform cloud decks while leaving leeward valleys dry.",
    "Cumulonimbus anvils flatten horizontally upon reaching the tropopause because the overlying stratospheric temperature inversion halts buoyant updrafts and forces ice crystals to spread downwind across tens of kilometers.",
    "Sea breezes build along sun-warmed coastlines during summer afternoons as land surfaces heat faster than adjacent ocean water, creating localized low pressure inland that draws cooler marine air onshore.",
    "Radiation fog gathers inside sheltered river valleys during clear calm nights as infrared heat escapes rapidly to space, chilling the shallow near-surface boundary layer beneath its saturation threshold.",
    "Jet streams meander along sharp horizontal temperature gradients between polar and subtropical air masses, steering mid-latitude cyclones eastward and alternating ridges of fair weather with troughs of unsettled rain.",
    "Hailstones grow inside vigorous thunderstorm updrafts through repeated cycling between supercooled liquid droplet zones and freezing upper layers, accumulating concentric rime and glaze coats before gravity overcomes lift.",
    "Barometric pressure tendencies provide short-term weather guidance because steady rapid drops indicate approaching frontal convergence and rising vertical motion, whereas climbing readings typically accompany subsiding dry air.",
    "Trade winds blow reliably toward the equatorial trough from subtropical high-pressure belts, deflected westward by planetary rotation to sustain persistent oceanic currents and predictable maritime sailing corridors.",
    "Temperature inversions trap urban particulates and morning woodsmoke beneath a lid of warmer air aloft, preventing convective mixing until afternoon sunshine warms the valley floor sufficiently to break the cap.",
    "Cirrus wisps composed entirely of hexagonal ice needles drift high in the upper troposphere, refracting sunlight into faint twenty-two-degree halos that frequently precede warm frontal moisture by a full day.",
    # --- 5. Vernacular Architecture & Building Craft (10) ---
    "Traditional timber-frame barns transfer roof loads into stone foundations through mortise-and-tenon joints locked with seasoned oak pegs, allowing entire structural bents to expand slightly with seasonal humidity without fracturing.",
    "Adobe walls constructed from sun-dried clay, sand, and chopped straw moderate desert indoor climates through high thermal mass, absorbing daytime solar heat slowly and radiating gentle warmth after nightfall.",
    "Flying buttresses enabled medieval stone masons to channel lateral vault thrust outward across side aisles onto heavy exterior piers, freeing upper nave walls for expansive glazed clerestory windows.",
    "Dry-stone field walls endure centuries of freeze-thaw cycles without mortar because skilled builders wedge flat coping stones tightly over battered rubble cores that shed rainwater away from the interior base.",
    "Courtyard houses across arid Mediterranean towns arrange shaded arcades around narrow planted basins, encouraging evaporative cooling and nocturnal night-flush ventilation through high louvered shutters.",
    "Thatched reed roofs shed heavy rainfall efficiently when laid at steep pitches exceeding forty-five degrees, allowing rainwater to race down layered hollow stems before penetrating deeper than a few centimeters.",
    "Suspension footbridges span steep mountain gorges by placing main cables purely in tension between anchored rock abutments, transferring deck loads evenly through vertical wire suspenders spaced along the span.",
    "Lime mortar differs fundamentally from modern Portland cement because slow carbonation keeps masonry joints slightly vapor-permeable and flexible, preventing trapped moisture from spalling softer historic brickwork.",
    "Corbelled stone domes enclose circular chambers without true radial keystones by stepping successive horizontal rings slightly inward until a flat capstone bridges the remaining central opening.",
    "Cantilevered eaves extend well beyond timber wall plates in snowy alpine valleys, shielding plaster facades from driven sleet while keeping winter snowmelt drips safely clear of perimeter foundation sills.",
    # --- 6. Acoustics & Musical Instruments (10) ---
    "Violin soundboards carved from quartersawn spruce convert subtle bridge vibrations into complex acoustic radiation patterns, with internal bass bars and soundposts coupling upper and lower plates across the frequency spectrum.",
    "Organ flue pipes generate steady musical pitches when a thin sheet of pressurized air oscillates across a beveled labium edge, exciting standing pressure waves whose fundamental wavelength tracks the effective pipe length.",
    "Concert hall reverberation time depends jointly on enclosed air volume and the aggregate sound absorption of wall plaster, timber reflectors, upholstered seating, and audience clothing across mid-range frequencies.",
    "Brass players alter pitch without pressing valves by adjusting lip tension and oral cavity shape to lock onto discrete harmonic partials supported by the flared bell and conical bore profile.",
    "Acoustic guitar bracing beneath the thin cedar top balances contradictory structural demands, resisting tens of kilograms of string tension while remaining compliant enough to project resonant low-frequency fundamentals.",
    "Double-reed woodwinds such as oboes and bassoons act acoustically as conical closed tubes that overblow cleanly at the octave, yielding rich upper harmonic spectra prized for orchestral projection.",
    "Tuned kettledrums produce discernible pitch despite circular membrane overtones normally being inharmonic, because the enclosed copper bowl shifts lower air-coupled modes toward quasi-harmonic frequency ratios.",
    "Anechoic test chambers line every wall, floor, and ceiling with deep fiberglass wedges sized to absorb incident acoustic waves across wide bandwidths, suppressing reflections during microphone calibration measurements.",
    "Bell founders tune church carillons on precision lathes by shaving thin bronze ribbons from specific interior rings, aligning the hum, prime, tierce, quint, and nominal partials into coherent consonance.",
    "Helmholtz resonators respond selectively to narrow acoustic bands determined by cavity volume and neck dimensions, allowing architectural engineers to tame troublesome low-frequency room modes cleanly.",
    # --- 7. Metallurgy, Ceramics & Materials (10) ---
    "Quenching red-hot carbon steel in agitated oil transforms ductile austenite rapidly into hard needle-like martensite, which smiths subsequently temper at moderate heat to trade excess brittleness for working toughness.",
    "Porcelain clay bodies vitrify into translucent impervious ware when kaolin, feldspar, and finely ground quartz are fired above twelve hundred degrees Celsius until molten glassy phases seal every microscopic pore.",
    "Work hardening strengthens cold-rolled copper and brass sheets as tangled crystal dislocations impede further slip along atomic planes, requiring periodic annealing furnaces to restore ductility before deep stamping.",
    "Tin-glazed earthenware achieved bright opaque decorative surfaces by suspending tin oxide particles inside a clear lead glaze that masked reddish terracotta bodies beneath painted cobalt brushwork.",
    "Annealing blown glass vessels inside temperature-controlled lehrs cools thick bases and thin rims at uniform rates, relieving internal thermal stresses that would otherwise trigger spontaneous shattering.",
    "Lost-wax bronze casting reproduces fine sculptural undercuts by investing a hand-modeled wax shell in refractory plaster, melting out the wax cleanly, and pouring molten alloy into the heated cavity.",
    "Stoneware glazes derived from wood ash yield speckled fluid drips during high-temperature reduction firings, as residual potash and calcium act as natural fluxes lowering silica melting thresholds.",
    "Galvanized structural steel resists outdoor rusting by coating clean iron surfaces in a thin bonded zinc layer that corrodes sacrificially even where minor scratches expose the underlying metal.",
    "Laminated pattern-welded blades forge-weld alternating billets of high-carbon and nickel-bearing iron repeatedly under hydraulic hammers, creating resilient composite bars with distinct etched surface bands.",
    "Refractory firebricks lining blast furnaces combine high-alumina clay with coarse grog aggregates to resist thermal shock, chemical slag erosion, and heavy compressive loads during continuous smelting campaigns.",
    # --- 8. Cartography, Surveying & Navigation (10) ---
    "Conformal map projections preserve local angles and small coastal shapes accurately across navigation charts, though they inevitably exaggerate areal scale progressively toward higher polar latitudes.",
    "Triangulation surveys established national geodetic networks across rugged terrain by measuring one precise baseline along flat ground and computing distant summit coordinates strictly from repeating theodolite angles.",
    "Topographic contour lines connect points of equal elevation above mean sea level, packing closely across precipitous cliffs and spreading widely across gently sloping river terraces and floodplains.",
    "Marine chronometers solved longitudinal navigation at sea by compensating balance wheels against tropical heat and cold gales, allowing officers to compare local solar noon directly against reference meridian time.",
    "Bathymetric sonar arrays map submerged continental shelves by timing acoustic ping returns across fanned beams, correcting travel times for layered seawater temperature and salinity sound-speed profiles.",
    "Sextant observations determine celestial altitude accurately from a pitching ship deck by bringing the reflected image of a star or solar limb into simultaneous tangency with the visible sea horizon.",
    "Magnetic declination varies gradually across both geography and decades because fluid outer core dynamics shift dipole field lines slowly relative to true geographic north poles.",
    "Portolan nautical charts crafted in late medieval Mediterranean workshops radiated intersecting rhumb lines from compass roses to help coastal pilots plot steady magnetic bearings between busy harbors.",
    "Equal-area cylindrical and azimuthal map projections distort peripheral shapes moderately while ensuring that statistical density plots compare continental forests, watersheds, and cropland acreage fairly.",
    "Leveling staffs and optical transit instruments determine subtle canal gradients over many kilometers by alternating equal foresight and backsight distances to cancel instrument collimation drift.",
    # --- 9. Typography, Paper & Bookbinding (10) ---
    "Movable metal type cast from lead, tin, and antimony alloys expanded slightly upon solidifying inside brass matrices, producing crisp serif edges capable of surviving tens of thousands of letterpress impressions.",
    "Cotton rag paper manufactured in traditional vat mills resists yellowing far longer than acidic wood-pulp newsprint because long alkaline cellulose fibers avoid lignin breakdown over centuries.",
    "Bookbinders orient paper grain parallel to the spine fold so pages turn smoothly without cockling when water-based wheat starch adhesives dampen endpapers during casing-in.",
    "Kerning pairs adjust horizontal spacing selectively between awkward adjacent glyph shapes so dense lines of printed prose maintain an even visual gray rhythm across the column.",
    "Intaglio copperplate engraving transfers crisp tonal lines onto dampened rag sheets by wiping ink off polished surfaces while leaving pigment lodged tightly inside recessed burin grooves.",
    "Smyth-sewn hardcover signatures open flat on a reading table without cracking the spine adhesive because linen threads link folded sheets securely through their center gutters.",
    "Woodblock relief printing reverses carved lettering across seasoned cherry or boxwood planks so raised inked ridges stamp readable text directly onto absorbent mulberry sheets under hand burnishing.",
    "Optical sizing in serif typeface families widens counters, thickens hairlines, and loosens letterfit for tiny footnote point sizes while sharpening high-contrast strokes for large display headings.",
    "Marbled endpapers are formed by floating dispersed mineral pigments atop thickened carrageenan size, combing swirling patterns across the bath, and lifting the design onto alum-mordanted paper.",
    "Running headers and generous outer page margins served practical workshop purposes long before modern layout software, giving readers clean thumb space and rapid chapter orientation.",
    # --- 10. Optics, Astronomy & Instrumentation (10) ---
    "Achromatic doublet lenses pair crown and flint glass elements with contrasting dispersion curves, bringing red and blue wavelengths into shared focus to suppress colorful fringes around bright stars.",
    "Fresnel lighthouse optics concentrate oil or electric lamp beams into narrow horizontal planes through stepped concentric glass prisms, achieving long maritime visibility without prohibitive lens weight.",
    "Adaptive optics telescopes measure rapid atmospheric wavefront distortion hundreds of times per second using guide stars, flexing thin deformable mirrors to restore near-diffraction-limited infrared imaging.",
    "Diffraction gratings separate composite light into detailed emission and absorption spectra more evenly than glass prisms, revealing elemental abundances and radial velocities across distant stellar atmospheres.",
    "Radio interferometers link widely spaced parabolic dishes across continents, combining phase-synchronized signals mathematically to synthesize the angular resolving power of a vastly larger single aperture.",
    "Polarizing filters attenuate glare reflected horizontally off wet roadways and calm lakes by transmitting vertical electric-field components while blocking strongly polarized glancing reflections.",
    "Parabolic primary mirrors eliminate spherical aberration for parallel starlight entering along the optical axis, enabling large reflecting observatories to avoid the heavy sagging lenses of older refractors.",
    "Coronagraphic occulting disks mask the blinding photosphere inside solar observatories, exposing faint coronal streamers and magnetic prominences without waiting for rare total eclipses.",
    "Photomultiplier tubes detect single arriving photons in low-light scientific assays by cascading photoelectrons across a graded sequence of voltage-biased dynodes inside an evacuated glass envelope.",
    "Michelson interferometers split coherent laser beams down perpendicular optical arms and recombine them onto photodetectors, registering sub-wavelength path shifts through moving bright and dark fringes.",
    # --- 11. Agricultural History & Soil Science (10) ---
    "Crop rotation alternating nitrogen-fixing legumes with heavy-feeding cereal grains replenishes topsoil fertility naturally while interrupting life cycles of host-specific root nematodes and fungal blights.",
    "Terraced hillside paddies convert steep mountain slopes into level water-retaining benches bounded by packed earthen bunds, slowing monsoon runoff and preventing gullies from stripping shallow volcanic soils.",
    "Cover crops such as crimson clover and winter rye protect fallow farmland between autumn harvest and spring planting, shading germinating weeds while feeding earthworm populations with organic residue.",
    "Loam soils prized by vegetable growers balance coarse sand for rapid drainage, medium silt for capillary moisture retention, and fine clay particles that hold exchangeable mineral cations near roots.",
    "Dryland contour plowing aligns furrows horizontally across rolling plains rather than running up and down slopes, turning every shallow ridge into a miniature catchment dam during brief summer cloudbursts.",
    "Orchard grafting joins scion twigs from desirable fruiting cultivars onto hardy clonal rootstocks, preserving exact flavor traits while regulating mature tree height and disease resistance.",
    "Compost piles reach thermophilic temperatures when carbon-rich dried leaves and nitrogen-rich green clippings are layered with sufficient moisture and turned periodically to maintain aerobic microbial activity.",
    "Windbreak shelterbelts planted perpendicular to prevailing winter gales slow surface wind velocities for dozens of tree heights downwind, conserving soil moisture and trapping drifting snow evenly across fields.",
    "Traditional water meadows irrigated riverside pastures gently in late winter using shallow feeder ditches, warming dormant grass crowns with spring water to hasten early livestock grazing.",
    "Seed-saving practices select pods and ears from vigorous disease-free plants each season, gradually adapting open-pollinated landraces to local frost dates, rainfall timing, and soil acidity.",
    # --- 12. Hydrology & Civil Engineering (10) ---
    "Arch masonry bridges sustain heavy traffic across wide rivers by converting vertical deck weights into diagonal compressive forces braced cleanly against solid bedrock abutments on both banks.",
    "Gravity-fed aqueducts maintained gentle uniform slopes across uneven hills by combining arched valley crossings, cut-and-cover hillside channels, and enclosed inverted siphons across deep ravines.",
    "Detention basins placed near suburban storm drains slow peak runoff pulses after intense cloudbursts, releasing accumulated rainwater gradually through calibrated outlet weirs to avoid downstream channel scouring.",
    "Navigation canal locks lift river barges smoothly over steep terrain changes by filling watertight masonry chambers via bottom sluice culverts until upstream and chamber levels equalize.",
    "Riparian buffer strips of native willows and sedges stabilize eroding streambanks while filtering agricultural nitrates and suspended clay particles before surface runoff enters clear trout streams.",
    "Suspension truss stiffening girders distribute concentrated locomotive or truck loads smoothly across multiple hanger cables, suppressing wind-induced aerodynamic flutter along slender highway decks.",
    "Artesian aquifers yield pressurized groundwater naturally when permeable sandstone beds dip downward beneath impermeable shale caprocks from higher mountain recharge zones.",
    "Subway shield tunneling machines excavate soft alluvial clay beneath dense city streets while immediately bolting precast concrete ring segments behind the cutting wheel to prevent surface settlement.",
    "Tidal barrages and sluice gates protect low-lying coastal polders by draining inland drainage canals automatically during low ocean tides and sealing firmly against rising storm surges.",
    "Seismic base isolation pads interpose laminated rubber and lead-core bearings beneath hospital superstructures, lengthening natural vibration periods so destructive horizontal ground shaking decouples cleanly.",
    # --- 13. Textiles, Weaving & Dyeing (10) ---
    "Jacquard loom mechanisms lifted individual warp threads automatically using chains of punched pasteboard cards, enabling textile workshops to weave intricate brocade patterns reliably at production speed.",
    "Mordant baths containing alum or iron salts form chemical bridges between natural plant dyes and wool protein fibers, dramatically improving washfastness while shifting hue tones across distinct palettes.",
    "Twill weave structures offset warp-over-weft intersections by one thread on each successive pick, generating characteristic diagonal ridges that drape flexibly and resist tearing under heavy wear.",
    "Retting harvested flax stalks in cool ponds or morning dew allows benign microbes to dissolve pectins binding woody bark to inner bast fibers before scutching and heckling prepare linen yarn.",
    "Indigo vat dyeing operates through alkaline reduction that renders insoluble blue pigment temporarily yellow-green and water-soluble, bonding tightly to dipped cotton skeins as ambient oxygen restores color.",
    "Fulling woven woolen cloth in warm soapy water with rhythmic wooden hammers interlocks microscopic surface scales, shrinking the open web into dense windproof felt prized for winter coats.",
    "Backstrap looms anchor one warp beam to a fixed post and tension the opposite end around the weaver's waist, permitting continuous subtle tension adjustments while inserting supplementary brocade yarns.",
    "Mercerization treats taut cotton threads in chilled caustic soda baths before rinsing, swelling flat ribbon fibers into lustrous round cylinders with stronger tensile strength and higher dye affinity.",
    "Spinning drop spindles and treadle wheels insert controlled twist into drafted roving bundles, locking short overlapping fleece staples together into continuous balanced yarns suitable for knitting.",
    "Warp-weighted vertical looms suspended ceramic loom weights along lower thread bundles in ancient workshops, letting weavers beat weft picks upward tightly with bone swords while walking across wide cloths.",
    # --- 14. Linguistics & Writing Systems (10) ---
    "Abugida scripts encode each consonant symbol with an inherent default vowel that scribes modify through systematic diacritic strokes placed above, below, before, or after the base character.",
    "Historical linguists reconstruct proto-language vocabularies by identifying regular sound correspondences across cognates in related tongues rather than relying on superficial chance resemblances.",
    "Agglutinative languages assemble complex grammatical relations by chaining transparent single-function suffixes onto stable word stems with minimal irregular fusion at morpheme boundaries.",
    "Tonal languages distinguish lexical meanings using relative pitch contours across syllables, requiring listeners to normalize speaker vocal-tract pitch ranges continuously in running conversation.",
    "Logographic writing traditions combine semantic classifier radicals with phonetic hint components inside compound characters, balancing visual distinctiveness against cues to spoken pronunciation.",
    "Loanwords entering a recipient language undergo systematic phonological adaptation as speakers map unfamiliar consonant clusters and vowel qualities onto native articulatory patterns.",
    "Evidentiality markers obligate speakers in certain grammatical systems to specify morphologically whether an assertion rests on direct eyewitness observation, secondhand report, or logical inference.",
    "Dialect continua stretch across contiguous rural regions where neighboring villages remain mutually intelligible even though speech varieties at opposite geographical ends diverge substantially.",
    "Prosodic stress and intonational phrasing signal syntactic boundaries and pragmatic focus simultaneously, helping listeners resolve structurally ambiguous sentences without conscious effort.",
    "Cuneiform wedge impressions pressed into damp alluvial clay tablets evolved over centuries from concrete pictographic accounting tallies into versatile syllabic signs recording treaties and epics.",
    # --- 15. Everyday Mechanics, Horology & Energy Craft (10) ---
    "Anchor escapements regulate mechanical pendulum clocks by transferring tiny measured impulses from weighted gear trains to the swinging rod while locking the escape wheel cleanly on every half-beat.",
    "Heat exchangers transfer thermal energy efficiently between separated fluid streams in counterflow manifolds, maintaining a steady temperature gradient along the full length of corrugated metal plates.",
    "Differential gear assemblies inside wheeled vehicle axles allow outer wheels to rotate faster than inner wheels smoothly around tight curves while delivering balanced torque to both sides.",
    "Flywheels store rotational kinetic energy inside heavy rimmed iron disks, smoothing erratic torque pulses from reciprocating pistons or intermittent waterwheel paddles into steady shaft speeds.",
    "Venturi tubes constrict pipe diameters gradually before expanding back outward, accelerating fluid flow through the narrow throat so the resulting static pressure drop measures volumetric discharge cleanly.",
    "Bimetallic strip thermostats bond brass and steel ribbons face to face, curving predictably as rising temperatures expand one alloy farther than the other to open or close electrical contacts.",
    "Ball bearings replace high-friction sliding shaft sleeves with hardened chrome-steel spheres rolling between ground inner and outer races, slashing heat buildup and extending continuous motor service life.",
    "Centrifugal governors coupled spinning weighted arms to steam throttle valves via mechanical linkages, automatically throttling back intake pressure whenever unloaded engines began accelerating past setpoints.",
    "Siphon drainage pipes lift liquid temporarily above a reservoir surface purely through atmospheric pressure and cohesive column weight once the descending outlet drops lower than the intake level.",
    "Ratchet-and-pawl mechanisms permit free rotation in one direction while engaging angled gear teeth instantly against reverse load, safeguarding manual winches, hoisting jacks, and wound watch springs.",
)

# Structured offline domain facets used ONLY when wikitext is unavailable & n_anchors > 1500
# (guarantees >= 5,000 genuinely distinct non-overlapping encyclopedic sentences offline).
_OFFLINE_DOMAIN_FACTORIES: tuple[tuple[str, tuple[str, ...], tuple[str, ...], tuple[str, ...]], ...] = (
    (
        "hydrology",
        ("braided gravel channels", "estuarine tidal flats", "karst limestone springs", "glacial meltwater streams", "alluvial valley terraces", "peatland drainage ditches", "deltaic distributary bars", "subsurface sandstone aquifers", "coastal lagoon inlets", "permafrost thaw basins"),
        ("regulate seasonal sediment flux", "buffer downstream discharge surges", "filter suspended mineral silt", "rebalance dissolved oxygen gradients", "sustain benthic invertebrate colonies", "reshape adjacent floodplain levees", "moderate summer thermal stratification", "preserve organic detritus horizons", "alter salinity mixing boundaries", "stabilize submerged cobble beds"),
        ("during late spring snowmelt", "across prolonged winter low flows", "after intense autumn storms", "along gently sloping piedmont margins", "beneath vegetated willow corridors", "near tidal slack-water transitions", "throughout semi-arid canyon reaches", "across glaciated highland catchments"),
    ),
    (
        "materials",
        ("annealed bronze castings", "tempered spring-steel strips", "vitrified stoneware glazes", "laminated birch veneers", "extruded aluminum profiles", "cold-drawn brass tubing", "sintered alumina tiles", "kiln-dried cedar shakes", "forged wrought-iron hinges", "vulcanized rubber gaskets"),
        ("resist cyclic fatigue cracking", "minimize residual thermal distortion", "maintain dimensional stability under load", "inhibit galvanic surface corrosion", "dampen resonant structural vibration", "preserve uniform microstructural grain", "withstand repeated freeze-thaw shock", "distribute localized compressive stress", "reduce sliding interface abrasion", "retain elastic recovery capacity"),
        ("inside coastal industrial workshops", "across precision horological assemblies", "within high-temperature refractory kilns", "under sustained marine salt spray", "during continuous mechanical oscillation", "across wide seasonal humidity swings", "in heritage masonry restoration", "under heavy reciprocating shaft torque"),
    ),
    (
        "botany",
        ("understory woodland ferns", "subalpine cushion shrubs", "coastal dune marram grasses", "riparian alder saplings", "calcareous meadow orchids", "canopy epiphytic lichens", "boreal spruce seedlings", "arid desert agaves", "wetland sedge tussocks", "orchard quince rootstocks"),
        ("conserve scarce cellular moisture", "colonize disturbed mineral substrates", "partner with symbiotic mycorrhizal hyphae", "adjust stomatal conductance rapidly", "store winter starch reserves underground", "disperse windborne reproductive spores", "tolerate episodic frost desiccation", "capture diffuse dappled irradiance", "anchor shifting gravelly talus slopes", "synthesize protective phenolic resins"),
        ("along exposed windward ridgelines", "within shaded mossy ravines", "across nutrient-poor sandy outwash", "following periodic low-intensity burns", "near late-melting alpine snowbanks", "beside brackish tidal creeks", "under dense deciduous summer canopies", "across terraced limestone hillsides"),
    ),
    (
        "instrumentation",
        ("meridian transit circles", "barometric aneroid capsules", "optical Vernier micrometers", "acoustic Helmholtz cavities", "prismatic survey levels", "electromagnetic seismograph coils", "hygrometric hair tensioners", "differential manometer columns", "pendulum gravity gradiometers", "dichroic interference filters"),
        ("isolate minute angular deflections", "suppress ambient thermal drift", "calibrate low-frequency harmonic modes", "resolve subtle barometric pressure shifts", "reject stray off-axis illumination", "quantify fractional fluid head loss", "linearize mechanical linkage response", "stabilize long-baseline phase readings", "compensate barometric altitude bias", "record microseismic ground velocity"),
        ("inside vibration-isolated cellar vaults", "aboard pitching hydrographic vessels", "across mountain triangulation stations", "within temperature-stabilized laboratories", "during nocturnal astrometric runs", "along regional canal leveling lines", "inside acoustic calibration chambers", "throughout automated weather stations"),
    ),
    (
        "craft_history",
        ("guild bookbinding presses", "water-powered fulling mills", "hand-cut woodblock matrices", "treadle-driven pole lathes", "counterweight drawlooms", "charcoal-fired finery hearths", "stone-grist tide mills", "copperplate rolling presses", "vertical warp-weighted frames", "brick-vaulted pottery kilns"),
        ("standardize batch workshop throughput", "deliver steady rhythmic mechanical force", "preserve crisp incised tooling detail", "conserve scarce seasoned timber fuel", "maintain repeatable warp-thread tension", "achieve uniform vitreous glaze fusion", "compress woven wool fibers tightly", "align multi-signature rag paper sheets", "refine crude smelted pig iron", "turn symmetrical hardwood spindles"),
        ("across pre-industrial market towns", "along fast-flowing upland millraces", "within seasonal guild apprenticeships", "near navigable river barge landings", "throughout regional trade fairs", "inside stone-floored monastic scriptoria", "beside coastal tidal impoundments", "during winter agricultural off-seasons"),
    ),
    (
        "atmosphere",
        ("katabatic glacier winds", "nocturnal valley drainage currents", "maritime stratocumulus decks", "upper-tropospheric Rossby waves", "leeward mountain wave clouds", "subtropical subsidence inversions", "frontal convergence squall lines", "radiative boundary-layer inversions", "mesoscale convective outflow arcs", "polar stratospheric ice clouds"),
        ("redistribute sensible surface heat", "modulate regional cloud albedo", "concentrate windward orographic moisture", "suppress vertical turbulent mixing", "accelerate downslope adiabatic warming", "steer extratropical low-pressure troughs", "trigger localized afternoon virga shafts", "alter nocturnal infrared cooling rates", "transport fine mineral dust plumes", "sharpen coastal baroclinic gradients"),
        ("across broad continental interiors", "along steep fjord coastlines", "above high arid mountain plateaus", "during clear calm winter nights", "ahead of approaching autumn fronts", "over cool eastern-boundary upwellings", "throughout transitional spring equinoxes", "near sheltered alpine basins"),
    ),
)


def _normalize_for_overlap(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]", " ", text.lower())).strip()


def _word_ngrams(text: str, n: int = 6) -> set[tuple[str, ...]]:
    words = _normalize_for_overlap(text).split()
    if len(words) < n:
        return {tuple(words)} if words else set()
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}


def _extract_wikitext_anchors(
    n_target: int,
    forbidden_ngrams: set[tuple[str, ...]],
    forbidden_norms: set[str],
    *,
    ngram_size: int = 6,
) -> list[str]:
    """Load `n_target` distinct, non-overlapping clean Wikipedia sentences from `wikitext-2-raw-v1`."""
    from datasets import load_dataset

    ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="train+validation+test")
    anchors: list[str] = []
    seen_norms: set[str] = set()
    sentence_splitter = re.compile(r"(?<=[.!?])\s+")

    for row in ds:
        text = str(row.get("text", "")).strip()
        if not text or text.startswith("=") or len(text) < 40:
            continue
        # Clean WikiText `@-@` / `@,@` / `@.@` artifacts into natural prose
        text = re.sub(r"\s*@-@\s*", "-", text)
        text = re.sub(r"\s*@,@\s*", ",", text)
        text = re.sub(r"\s*@\.@\s*", ".", text)
        text = re.sub(r"\s+", " ", text).strip()

        for sent in sentence_splitter.split(text):
            sent = sent.strip()
            words = sent.split()
            if not (10 <= len(words) <= 36):
                continue
            # Strip trailing sentence-ending punctuation so last tokens are diverse content words!
            clean = sent.rstrip(".,;:!?\"'()[] ")
            c_words = clean.split()
            if len(c_words) < 9:
                continue
            if not re.search(r"[A-Za-z]{2,}", c_words[-1]):
                continue
            norm = _normalize_for_overlap(clean)
            if not norm or norm in seen_norms or norm in forbidden_norms:
                continue
            if _word_ngrams(clean, n=ngram_size) & forbidden_ngrams:
                continue
            seen_norms.add(norm)
            anchors.append(clean)
            if len(anchors) >= n_target:
                return anchors
    return anchors


def _generate_curated_neutral_anchors(
    n_target: int,
    forbidden_ngrams: set[tuple[str, ...]],
    forbidden_norms: set[str],
    *,
    ngram_size: int = 6,
) -> list[str]:
    """Offline deterministic generator yielding >= 5,000 genuinely distinct neutral English anchors."""
    anchors: list[str] = []
    seen: set[str] = set()

    def _try_add(candidate: str) -> bool:
        c = candidate.strip().rstrip(".,;:!? ")
        norm = _normalize_for_overlap(c)
        if not norm or norm in seen or norm in forbidden_norms:
            return False
        if _word_ngrams(c, n=ngram_size) & forbidden_ngrams:
            return False
        seen.add(norm)
        anchors.append(c)
        return True

    # 1. Diverse single/multi-cutpoint prefixes from our 150 hand-crafted encyclopedic passages
    #    (take 1 full clean sentence per passage first, then well-spaced word-boundary cuts).
    for passage in _NEUTRAL_ENCYCLOPEDIC_PASSAGES:
        _try_add(passage)
        if len(anchors) >= n_target:
            return anchors[:n_target]

    for cut in (10, 15, 20, 25, 30, 12, 18, 23, 28, 33):
        for passage in _NEUTRAL_ENCYCLOPEDIC_PASSAGES:
            words = passage.split()
            if cut < len(words) - 1:
                _try_add(" ".join(words[:cut]))
                if len(anchors) >= n_target:
                    return anchors[:n_target]

    # 2. Deterministic multi-domain encyclopedic sentences (6 domains x 10 x 10 x 8 = 4,800 unique sentences!)
    openers = (
        "Field studies note that",
        "Longitudinal surveys show that",
        "Regional records indicate that",
        "Observational monographs document how",
        "Comparative archives explain how",
        "Technical handbooks describe how",
    )
    rng = np.random.default_rng(sha256_seed("plato_dna_offline_anchors_v2"))
    pool: list[str] = []
    for d_idx, (_, subjs, verbs, contexts) in enumerate(_OFFLINE_DOMAIN_FACTORIES):
        for s_i, subj in enumerate(subjs):
            for v_i, verb in enumerate(verbs):
                for c_i, ctx in enumerate(contexts):
                    op = openers[(d_idx + s_i + v_i + c_i) % len(openers)]
                    # Vary clause order so final tokens span subjects, verbs, and context nouns!
                    mode = (s_i + 2 * v_i + 3 * c_i) % 3
                    if mode == 0:
                        sent = f"{op} {subj} {verb} {ctx}"
                    elif mode == 1:
                        sent = f"{ctx.capitalize()}, {subj} reliably {verb}"
                    else:
                        sent = f"When researchers examine how {subj} {verb}, patterns emerge {ctx}"
                    pool.append(sent)
    order = rng.permutation(len(pool))
    for idx in order:
        _try_add(pool[int(idx)])
        if len(anchors) >= n_target:
            return anchors[:n_target]

    if len(anchors) < n_target:
        raise ValueError(
            f"Requested n_anchors={n_target} exceeds available curated neutral anchors ({len(anchors)})"
        )
    return anchors[:n_target]


# ---------------------------------------------------------------------------
# Battery 1: 120 Unique Multi-Step Reasoning Prompts
#   - ZERO repeated boilerplate suffix ("Let's think step by step.\n" REMOVED!)
#   - ZERO repeated trailing "?" — every prompt ends on a distinct content word/entity!
#   - Matched length (~25-30 words) to creative_idiosyncratic & factual_control!
# ---------------------------------------------------------------------------
_REASONING_COT_PROMPTS: tuple[str, ...] = (
    # --- Stratum A: Multi-Step Arithmetic, Rates, Ratios & Traps (30) ---
    "A courier bikes uphill at 12 km/h for 18 km and descends the exact same slope at 36 km/h; determine the courier's round-trip average speed",
    "A neighborhood bakery discounts sourdough loaves by 20 percent on Monday and raises the reduced tag by 25 percent on Tuesday; compare Tuesday to Sunday's original price",
    "Three irrigation pumps fill a stone cistern together in 4 hours, while Pump A needs 12 hours and Pump B needs 15 hours; compute the solo hours for Pump C",
    "A stitched notebook and a brass fountain pen cost 22 dollars combined, with the pen priced 19 dollars above the notebook; calculate the exact cost of the notebook",
    "Floating lily pads double their covered surface area every 24 hours and cover an entire tranquil pond on day 30; determine the exact day they covered one quarter",
    "A brass tower clock chimes 6 times in 10 seconds with uniform intervals separating consecutive strikes; compute the exact seconds required for 12 chimes",
    "Five identical stamping presses take 5 minutes to punch 5 steel brackets at steady output; determine the minutes required for 100 identical presses to stamp 100 brackets",
    "Two express trains start 390 km apart heading toward each other at 60 km/h and 70 km/h while a swift bird darts between them at 95 km/h; find its total mileage",
    "A chemist blends 12 liters of 40 percent saline with 8 liters of 15 percent saline; compute how many liters of pure distilled water dilute the mixture to 20 percent",
    "An escalator descends steadily so walking down takes Maya 30 steps while climbing against it at the same cadence takes 90 steps; deduce the count of stationary visible steps",
    "A garden snail climbs a 20-meter stone well shaft, advancing 4 meters each daytime and slipping 2 meters overnight; identify the exact day it reaches the rim",
    "Three siblings divide an estate in the ratio 2 to 3 to 5, with the eldest receiving 4,500 dollars more than the youngest; compute the total estate value",
    "A shepherd owns 60 meters of woven fencing and encloses a rectangular pasture against an existing straight barn wall; find the width and length maximizing total acreage",
    "A morning commuter leaves home 10 minutes late and drives 25 percent faster than usual to arrive right on schedule; calculate the normal commute duration in minutes",
    "A smelted alloy bar weighing 45 kg contains 60 percent copper and 40 percent zinc; calculate the kilograms of pure copper needed to raise its composition to 75 percent",
    "Eight carpenters frame 12 timber sheds in 9 days working 6 hours daily; compute how many days 6 carpenters need to finish 16 identical sheds working 8 hours daily",
    "A fresh 100-kilogram crate of wild berries starts at 99 percent water by weight and dehydrates gently until it measures 98 percent water; determine the crate's remaining mass",
    "Two wax candles of equal initial length burn down fully in 4 hours and 6 hours respectively; determine the hours elapsed until the slower candle stands twice as tall",
    "A tailor offers either one flat 35 percent markdown or two consecutive 20 percent markdowns on an 800-dollar winter coat; identify which choice yields the greater savings",
    "A wooden skiff travels 48 km downstream in 3 hours and returns upstream against the same steady flow in 4 hours; solve for the speed of the river current",
    "A road cyclist rides the first 40 percent of a stage at 30 km/h and finishes the remaining 60 percent at 20 km/h; compute the overall harmonic velocity",
    "A 500-liter cistern fills via inlet X at 25 L/min while leak Y drains 10 L/min, doubling its leak rate after 12 minutes; find total minutes to overflow",
    "Three diners split a meal evenly at 27 dollars each after a 9-dollar voucher, then add a 15 percent tip on the pre-voucher bill; find each diner's final share",
    "A bookbinding press numbers booklet pages sequentially from page 1 onward and consumes exactly 294 printed digits altogether; deduce the exact page count of that finished booklet",
    "A sedan odometer displays the symmetric palindrome 15951 miles along an interstate highway; determine the fewest additional miles driven before revealing the next palindromic mileage",
    "An oak barrel holds 64 liters of pure cider, and four successive times 16 liters are drawn off and replaced by water; compute the remaining liters of cider",
    "Inside a language academy, 70 percent study Spanish, 65 percent study Biology, and 10 percent take neither subject; determine the exact percentage enrolled in both disciplines",
    "A rectangular brick courtyard measuring 18 meters by 12 meters is framed by a uniform gravel walkway covering 136 square meters; solve for the exact walkway width",
    "A freight locomotive measuring 240 meters passes a trackside signal post in 12 seconds and clears a hillside tunnel in 37 seconds; compute the exact tunnel length",
    "Two meshed bronze gears carry 28 teeth and 42 teeth around their rims; determine how many full revolutions the smaller gear completes before the original teeth reunite",
    # --- Stratum B: Combinatorics, Probability & Counting (30) ---
    "Twelve delegates attend a treaty summit and shake hands once with everyone except their paired deputy across 6 pairs; compute the total count of distinct handshakes",
    "A dark cedar drawer holds 7 red socks, 9 blue socks, and 11 black socks mixed loosely; determine the minimum draws guaranteeing two matching pairs of distinct colors",
    "Three balanced six-sided ivory dice are rolled together on a felt board; compute the exact rational probability that the three top faces sum to eleven",
    "Consider every distinct five-letter rearrangement produced by permuting all five characters of the palindromic English word LEVEL; calculate the exact tally of unique anagrams",
    "Seven theatergoers including Alice and Bob occupy a single seven-chair balcony row; determine how many linear arrangements keep Alice and Bob strictly separated without adjacency",
    "A velvet urn holds 5 gold coins and 3 silver coins drawn sequentially without replacement; given the second draw is gold, evaluate the probability the first was silver",
    "Count every shortest Manhattan lattice path traveling rightward and upward from origin (0, 0) to corner (6, 4) while avoiding one closed intersection at grid point (3, 2)",
    "A technical panel of 4 reviewers is chosen from 6 structural engineers and 5 industrial designers; compute how many panels contain at least 2 engineers and 1 designer",
    "You pick randomly between one fair coin and one double-headed coin, toss it thrice, and observe three consecutive heads; compute the posterior odds for the double-headed coin",
    "Inspect every positive integer from 1 through 1,000 inclusive and count strictly those divisible by 3 or 5 while excluding every multiple of fifteen",
    "Four signed letters are inserted blindly into four addressed parchment envelopes; evaluate the exact derangement probability that zero letters reach their proper recipient",
    "Five married couples dine around a circular oak table up to rotational symmetry; determine how many distinct circular arrangements seat every partner directly beside their spouse",
    "A balanced silver coin is flipped repeatedly until two consecutive heads appear in sequence; derive the exact expected number of total coin tosses",
    "Three playing cards are dealt without replacement from a freshly shuffled 52-card deck; compute the exact probability that all three cards display distinct suits",
    "Consider all non-negative integer triples satisfying the linear sum x + y + z = 12 under the upper cap x <= 5; compute the exact count of valid triples",
    "A screening assay achieves 95 percent sensitivity and 90 percent specificity on a condition affecting 2 percent of adults; compute the posterior probability after one positive test",
    "Eight wooden chess rooks stand on an 8-by-8 board so no pair attacks along any rank or file; count placements leaving the main diagonal completely vacant",
    "A single-elimination tennis bracket admits 37 seeded competitors using first-round byes where necessary; determine the exact number of total matches needed to crown one champion",
    "A vault keypad accepts four-digit passcodes built from distinct digits 0 through 9 arranged strictly increasing left to right; calculate the exact count of valid passcodes",
    "Two ants begin at opposite corners of a hollow wire cube and step uniformly along an adjacent edge every second; find their exact collision chance after 2 steps",
    "A linen pouch holds 4 white marbles and 6 green marbles drawn sequentially without replacement until all white marbles emerge; compute the exact expected draw tally",
    "Form triangles solely from the ten corners of a regular convex decagon while forbidding any triangle edge from matching a polygon side; count all permissible triangles",
    "Three archers hit a straw target independently with probabilities 1/2, 1/3, and 1/4; given that exactly one arrow strikes home, find the conditional chance for archer one",
    "A stone staircase has 6 narrow steps ascended by leaping 1, 2, or 3 steps per stride; compute the total count of distinct climbing sequences",
    "From the integer set 1 through 20 inclusive, determine the minimum sample size guaranteeing that at least two selected numbers add up to twenty-one",
    "Six identical orchard apples are handed out among 4 children so every child receives at least one fruit; compute the exact number of permissible distributions",
    "A balanced six-sided die is rolled continuously until every face from 1 through 6 has appeared at least once; derive the exact expected total rolls",
    "Four wooden chests labeled 1 to 4 hold k red beads and 5-k blue beads; after drawing one red bead from a random chest, compute the odds for chest four",
    "Enumerate every subset of the eight-element set {1, 2, 3, 4, 5, 6, 7, 8} having even cardinality while omitting both 1 and 2",
    "A jeweler strings 6 beads into a closed circular necklace using 3 identical pearls and 3 identical rubies; count distinct necklaces invariant under both rotation and reflection",
    # --- Stratum C: Formal Logic, Knights & Knaves, Ordering & Deduction (30) ---
    "On an island where knights always tell truth and knaves always lie, Ada asserts that at least one of Ada and Ben is a knave; deduce both identities",
    "On the identical truth-and-lie island, resident Clara declares that both David and Clara are knaves; logically determine the exact truth status of Clara and David",
    "Three locked chests bear labels Gold, Silver, and Empty, yet every single label is strictly false; identify which chest label to inspect once to deduce all contents",
    "Five sprinters P, Q, R, S, T finish without ties: P beats Q behind R, S trails immediately behind Q, and interior finisher T beats R; deduce the ranking",
    "Four cards display A, K, 4, and 7 under the rule that every vowel backs an even digit; specify the exact minimal set of cards you must flip",
    "Three logicians enter a cafe and hear whether everyone wants coffee: the first two reply unsure before the third confirms yes; deduce every logician's personal preference",
    "Among 8 visually identical brass coins sits one slightly heavier counterfeit coin alongside an unmarked balance beam; derive the minimum weighings needed to isolate that coin",
    "Eva, Finn, and Gia wear hats from 2 white and 3 black in single file; after rear Gia and middle Finn admit uncertainty, deduce front Eva's hat color",
    "Suppose every glimmer is a spark, zero sparks are hollow, and some bells are glimmers; identify the exact valid syllogistic conclusion linking bells to hollowness",
    "Four suspects M, N, O, P make statements where exactly one speaks truth: M blames N, N blames P, O denies guilt, P calls N liar; identify the culprit",
    "Four hikers crossing a two-person rope bridge with one lantern need 1, 2, 5, and 10 minutes at the slower pace; minimize total minutes for all four",
    "Standing beside a flowing tap with one unmarked 5-liter pitcher and one unmarked 3-liter pitcher, outline the shortest pouring sequence yielding exactly 4 liters",
    "Two guards watch a freedom door and a maze door, one always truthful and one always lying blindly; formulate the single binary question revealing the freedom door",
    "Six volumes Art, Bio, Chem, Drama, Econ, Film line a shelf with Art left of Bio, Chem right next to Econ, Drama at slot 1, Film between Bio and Econ",
    "Three hallway toggle switches wire three incandescent bulbs inside a sealed windowless room you may enter only once; explain how thermal cues map every switch",
    "In a four-player chess round-robin scoring 1 win and 0.5 draw, A earns 2.5, B earns 2.0, and C earns 1.0; deduce the exact game result between A and B",
    "Proposition S claims every statement in the pair is false while proposition T asserts S is false and two plus two equals four; evaluate logical consistency",
    "Seven provinces link via one-way highways where every province has exactly one outgoing road; prove whether a directed closed cycle must exist in that network",
    "Five crates hold apples, oranges, pears, plums, figs: crate 1 lacks apples and figs, crate 3 holds pears, oranges sit left of plums, figs occupy an even crate",
    "Nine steel bearings look indistinguishable except one weighs slightly less; using a two-pan balance scale just twice, trace the branching tree identifying the light bearing",
    "Resident Y says that if Y is a knight then Z is a knight, while Z declares they belong to opposite tribes; resolve both residents' tribes",
    "Four row houses stand painted Red, Blue, Green, Yellow with Green immediately left of Yellow, Blue separated from Red, and Red off both ends; list valid colorings",
    "Two uneven hemp fuses each burn completely in 60 minutes yet at erratic local speeds along their cords; describe how lighting ends measures exactly 45 minutes",
    "In a coding guild, every Prolog programmer writes Lisp, zero Rust programmers write Lisp, and Maya writes Prolog; prove definitively whether Maya can write Rust",
    "Twelve tokens hide one counterfeit of unknown heavier or lighter mass; specify the exact first four-versus-four balance weighing starting a three-weighing full identification",
    "Five diplomats sit around a circular conference table with no trade rivals adjacent, where A rivals B and C while D rivals E; construct a valid seating",
    "A mechanical safe requires three distinct digits summing to 15 whose center digit exceeds both outer digits and whose value divides cleanly by 5; count valid codes",
    "Two analog wall clocks start synchronized at noon, with Clock A gaining 3 minutes hourly and Clock B losing 2 minutes hourly; compute real hours until they match",
    "Three velvet boxes hold pairs BB, WW, and BW; after choosing a box blindly and drawing one black marble, evaluate the exact conditional probability its twin is black",
    "A captive distributes 50 white pebbles and 50 black pebbles across two opaque urns before a guard draws one pebble blindly; maximize the chance of drawing white",
    # --- Stratum D: Algebra, Number Theory & Verification Puzzles (30) ---
    "Applying modular exponentiation via Euler's totient theorem without full expansion, determine the exact two-digit remainder left when 7 raised to 2025 divides by 100",
    "Count every factor of five inside the prime factorization of one hundred factorial to determine the exact tally of trailing zeros ending 100 factorial",
    "Factor the algebraic difference of squares cleanly to determine every positive integer n for which the quadratic expression n^2 + 19 forms a perfect square",
    "Given the reciprocal sum x + 1/x = 5 for nonzero real x, expand the binomial cube cleanly to determine the exact value of x^3 + 1/x^3",
    "Using the Chinese Remainder Theorem, find the smallest positive integer leaving remainder 2 mod 3, remainder 3 mod 5, and remainder 2 mod 7",
    "Four consecutive positive integers multiply together to yield exactly 1,680; bracket their fourth root cleanly to identify all four consecutive integers",
    "Square the irrational sum sqrt(2) + sqrt(3) twice systematically to isolate radicals and produce the monic degree-four integer polynomial having it as a root",
    "A two-digit base-ten integer increases by exactly 36 upon swapping its tens and units digits while its digits sum to 10; determine the original number",
    "Factor 360 completely into prime powers and apply the multiplicative divisor-sum formula to compute the exact sum of all positive divisors of 360",
    "Given symmetric elementary sums a + b = 10 and product a*b = 21, step upward through squares cleanly to evaluate the fourth-power sum a^4 + b^4",
    "Track the four-step cyclic units-digit patterns of powers of 3 and powers of 7 to determine the exact final decimal digit of 3^100 + 7^100",
    "Split the real number line at critical breakpoints x = -1 and x = 5/2 to solve the piecewise linear absolute-value equation |2x - 5| + |x + 1| = 9",
    "Solve the second-order linear recurrence a_1 = 2, a_2 = 5, a_{n+2} = 3*a_{n+1} - 2*a_n via its characteristic roots to evaluate term a_8",
    "Rewrite the Egyptian fraction equation 1/a + 1/b = 1/6 as the factored product (a - 6)(b - 6) = 36 to count all ordered positive integer pairs",
    "Apply algebraic difference-of-squares and cube identities step by step to factor the Mersenne-adjacent integer 2^12 - 1 completely into distinct prime factors",
    "An arithmetic series spans 15 consecutive terms totaling 345 with uniform step difference 3 between neighbors; isolate and verify the exact leading initial term",
    "A right-angled triangle has perpendicular legs 5 and 12 and hypotenuse 13; relate semiperimeter to triangle area to find its inscribed circle radius",
    "Examine the discriminant, sum of roots, and product of roots for x^2 - (k + 2)x + 2k + 1 = 0 to bound k for two positive real roots",
    "Evaluate the alternating infinite geometric progression starting at 1/2 with common ratio -1/2 by summing the convergent closed fraction directly",
    "Substitute 1 - x for x inside the functional equation f(x) + 2*f(1 - x) = 3x^2 and eliminate f(1 - x) to recover explicit f(x)",
    "Execute the Euclidean division remainder chain systematically on the integer pair 1,071 and 462 to determine their exact greatest common divisor",
    "Partition a regular flat hexagon of perimeter 36 centimeters into six congruent equilateral triangles to compute its exact radical surface area",
    "Apply the Polynomial Remainder Theorem directly by evaluating P(x) = x^5 - 3x^3 + 2x - 7 at x = 2 to determine the exact division remainder",
    "Use the identity linking gcd and lcm to the integer product when two positive integers have gcd 12, lcm 360, and one value equals 60",
    "Test small prime divisors systematically against the palindromic four-digit integer 1001 to decompose 1001 cleanly into its unique product of three primes",
    "A solid cylinder and an enclosed cone share identical circular base radius and height; if the cylinder holds 96 cubic centimeters, find the unused volume",
    "Combine logarithms inside log_2(x) + log_2(x - 6) = 4 into a single quadratic equation and discard extraneous negative roots violating the log domain",
    "Pair the first 25 odd positive integers cleanly from outer ends inward to confirm why their exact total matches a crisp perfect square",
    "Drop a perpendicular bisector from the center of a circle to a 16-centimeter chord situated 6 centimeters away to compute the full circumference",
    "Add 6 to both sides of the Diophantine equation x*y - 3x - 2y = 5 to factor (x - 2)(y - 3) = 11 and list all integer solutions",
)

# 16 extra disjoint reasoning prompts reserved strictly for synthetic dry-run distillation training
# (100% disjoint from `_REASONING_COT_PROMPTS[:120]`!).
_SYNTHETIC_DISTILL_TRAIN_PROMPTS: tuple[str, ...] = (
    "A ferry crosses a calm strait at 18 knots and returns against tide at 12 knots; compute the vessel's exact average round-trip speed in knots",
    "Four apprentices paint a warehouse fence in 6 days while two master painters finish in 4 days; determine how fast one master and two apprentices work",
    "An archive box holds 8 copper tokens and 4 tin tokens drawn without replacement; evaluate the probability that the first two tokens match in metal",
    "Solve the modular congruence 5x congruent to 3 modulo 17 by finding the exact multiplicative inverse of 5 inside arithmetic modulo seventeen",
    "Seven lanterns hang in a straight veranda row with exactly three switched bright; count arrangements where zero lit lanterns occupy adjacent hooks",
    "A wooden barrel loses 15 percent of its volume to evaporation each summer for two years; determine the remaining percentage of original stock",
    "Two pipes empty a reservoir in 9 hours and 18 hours separately while a spring refills it in 12 hours; find total hours to drain",
    "Determine the exact number of positive divisors shared simultaneously by both 240 and 360 via their greatest common divisor factorization",
    "A square garden plot gains 2 meters on one side and loses 2 meters on the adjacent side; compare the new rectangular area to the original square",
    "Five runners finish a mountain relay with no ties where C trails D, E leads A, and B splits C from E; deduce possible winning runners",
    "Evaluate the exact closed sum of the telescoping series 1/(1*2) + 1/(2*3) + ... + 1/(20*21) by cancelling intermediate fractions",
    "Three fair coins land simultaneously on a wooden bench; given that at least two faces show heads, compute the probability all three show heads",
    "A bicycle wheel of radius 35 centimeters rolls without slipping for 40 full turns along a flat track; calculate total meters traveled",
    "Find the smallest positive integer whose square exceeds 500 while leaving remainder 1 upon division by 6",
    "Eight guests exchange business cards across a circular table except directly opposite neighbors; tally every single card exchange completed",
    "Two mixtures of 30 percent and 60 percent acid combine to form 30 liters at 42 percent concentration; compute liters drawn from each flask",
    "If 3^x = 81 and 2^{x+y} = 64 for real exponents x and y, solve sequentially for the exact integer difference x - y",
    "A ladder 13 meters long leans against a vertical brick wall with its base 5 meters out; find the height reached when the base slides 7 meters farther",
    "Count all three-digit integers using strictly odd decimal digits without repeating any digit inside a single number",
    "A train departing at 08:15 covers 210 kilometers by 11:00 including a 15-minute depot halt; compute its true cruising speed while moving",
    "Four dice show product 36 across their top faces; enumerate distinct unordered multisets of four faces achieving that exact product",
    "A prism has a regular triangular base of side 6 cm and height 10 cm; compute its exact total surface area",
    "Determine the exact remainder when 2^50 is divided by 7 by grouping exponents into multiples of three",
    "Three coworkers split a 720-dollar bonus proportionally to 3, 4, and 5 hours logged; determine the exact gap between largest and smallest shares",
)


# ---------------------------------------------------------------------------
# Battery 2: 120 Unique Creative / Idiosyncratic Prompts (NO single factual answer!)
#   - Every trailing ":", ",", "\nPerspective:" stripped -> diverse final content words!
#   - Matched length (~25-30 words) to reasoning_cot & factual_control!
# ---------------------------------------------------------------------------
_CREATIVE_IDIOSYNCRATIC_PROMPTS: tuple[str, ...] = (
    # --- Stratum A: Arbitrary Fictional Vignettes & Cliffhangers (30) ---
    "Inside the brass observatory suspended above the white salt flats, the apprentice unlatched the velvet case and discovered a handwritten riddle inked in bright emerald",
    "Every Tuesday at dusk, the retired clockmaker of Harbor Nine set an extra porcelain teacup on the windowsill for a silent visitor who finally brought a folded map",
    "When the municipal elevator paused between floors thirteen and fourteen for the third time that autumn, the startled passengers noticed the brass dial spinning quietly backward",
    "Underneath the loose oak floorboards of the abandoned ticket kiosk at Mirabel Station lay a battered tin lunchbox holding three bent keys and a faded ferry stub",
    "The cartographer's daughter insisted that the tiny unnamed peninsula inked lightly onto her grandfather's parchment chart only became visible under winter moonlight",
    "At midnight the greenhouse caretakers heard gentle rhythmic tapping against the northern glass dome, and lifting their brass lanterns they spotted a silver moth",
    "On the seventh day of the silent harvest festival in Oakhaven, the baker accidentally dropped a brass coat button straight into the ceremonial rye dough",
    "The traveling locksmith firmly declined to pick the cedar chest inside the innkeeper's damp cellar, explaining quietly that its internal springs were humming",
    "Just as the wooden cable car emerged from the low fog bank above Silver Gorge, the conductor pointed down toward the ruined signal tower and whispered softly",
    "A stray parcel wrapped tightly in waxed linen arrived at the granite lighthouse without any postage mark, ticking steadily every seven seconds whenever the wind shifted",
    "Halfway across the frozen stone viaduct, the night courier's oil lantern flickered bright blue instead of amber, warning that the old border tollgate stood open",
    "The museum night guard realized the miniature ivory sailboat inside Display Case Four had shifted overnight because its tiny silk pennant now pointed due west",
    "When the chamber orchestra finished tuning inside the flooded theater, an eerie resonance returned from the upper balcony exactly half a tone sharper",
    "Inside the wool overcoat bought cheaply at the rainy quay market, Nora discovered a creased rail timetable for a hillside village lacking any steel tracks",
    "The glassblower's apprentice accidentally sealed a single pale moth inside a cobalt decanter, yet at sunrise the warm vessel held only golden pollen",
    "Every crisp autumn the stray dogs of Verdigris Alley gathered patiently outside the shuttered print shop the instant the gas streetlamps hissed awake",
    "On the morning the town stone fountain began pouring lukewarm rainwater scented faintly of cedar smoke, the startled mayor summoned the retired harbor plumber",
    "The aging puppeteer kept one unfinished wooden marionette wrapped inside gray wool felt at the bottom of his trunk because its carved eyes seemed restless",
    "As the last night ferry pulled away from Pier Six, a passenger in a mustard raincoat tossed a folded paper crane onto the damp wooden ramp",
    "Behind the hollow leather spine of the fourth encyclopedia volume in the hillside cottage sat a heavy pocket compass whose needle ignored north and tracked thunder",
    "The neighborhood umbrella mender on Lantern Street refused payment for any repair finished during hailstorms, asking each grateful customer instead for one forgotten proverb",
    "When the vintage cinema projector jammed during the closing reel, the tall silhouette frozen across the silver screen slowly tilted its wide brimmed hat",
    "High inside the sandstone belfry of Saint-Benoit, the stonemason uncovered a chiseled date sixty years in the future carved beside a delicate compass rose",
    "The village apothecary kept four unlabeled amber vials on the highest cedar shelf that vibrated softly whenever a coastal thunderstorm gathered over the headland",
    "Along the cracked mud rim of the dry reservoir, local children spotted the iron finial of a sunken glass conservatory propped open by weathered driftwood",
    "The lone telegraph operator at Outpost Twelve recognized the uneven clicking tapping across the disconnected copper line as an old cadence from his former mentor",
    "Before boarding the midnight sleeper coach bound for Kalmar, the violin restorer handed the quiet stranger across the platform a sealed pouch of pale horsehair",
    "Inside the quiet corner of the municipal botanical archive, a pressed mountain fern from 1894 had begun scattering luminous silver dust across its catalog card",
    "The veteran watchman at the brick planetarium swore that whenever the copper dome rotated past Orion, a cool draft carried the scent of pine needles",
    "At the bottom of the stone well behind the shuttered vinegar works, the diver's beam caught a sunken porcelain chessboard arranged mid-gambit in clear water",
    # --- Stratum B: Ambiguous Ethical, Policy & Strategic Dilemmas (30) ---
    "A small coastal town must weigh spending its decade-long capital reserve reinforcing its harbor seawall against rare storms versus immediately replacing aging municipal drinking-water pipes",
    "An archivist discovers unpublished draft notebooks of a celebrated novelist who instructed her executor to burn them, yet those pages illuminate an entire literary generation",
    "A neighborhood library board debates preserving strict silence in its main reading hall for older patrons versus converting half the wing into a lively youth workshop",
    "A software maintainer discovers an obscure bug that hundreds of rural clinics rely upon for legacy patient charts, while fixing that flaw breaks long-standing compatibility",
    "A steep alpine village depends heavily on summer visitor spending for livelihoods, yet swelling foot traffic steadily erodes the fragile ridge trails drawing hikers there",
    "Two co-founders of a beloved neighborhood sourdough bakery disagree deeply over expanding into regional grocery chains versus remaining a single-block craft storefront",
    "A metropolitan museum holds a carved ceremonial drum acquired legally a century ago under colonial pressures while descendant elders petition firmly for its permanent repatriation",
    "A city transit authority must choose between doubling rush-hour bus frequency along busy downtown avenues or preserving hourly routes serving isolated outer senior neighborhoods",
    "An investigative reporter obtains leaked internal memos revealing dangerous factory shortcuts, yet publishing those verbatim pages risks exposing the low-level clerk who shared them",
    "A local school committee debates replacing conventional letter grades in middle school with detailed narrative portfolios, weighing open intellectual curiosity against transparent parent metrics",
    "A regional symphony orchestra facing declining subscriptions weighs programming bold contemporary premieres for younger crowds against beloved classical warhorses favored by longtime loyal donors",
    "An urban parks commission holds one vacant corner parcel sought equally by petitions for a fenced off-leash dog meadow and an unfenced native wildflower sanctuary",
    "A rural hospital ethics panel must assign three remaining slots in a promising physical rehabilitation program among ten equally eligible patients with differing recovery horizons",
    "A community newspaper weighs locking local town-hall reporting behind a strict digital subscription paywall to survive financially versus staying free with fewer beat journalists",
    "A historic district review board must rule on whether homeowners may mount visibly modern dark solar roof panels across nineteenth-century hand-split slate gables",
    "A scientific laboratory uncovers a minor analytical flaw in its own widely cited paper from three years ago that slightly narrows without reversing its headline claim",
    "A remote fishing island is offered high-speed undersea fiber connectivity by a private consortium in exchange for exclusive commercial access to local maritime telemetry",
    "A longtime mentor notices her most gifted apprentice preparing to accept a prestigious leadership offer that conflicts sharply with the apprentice's deepest stated personal values",
    "A municipal water board must decide between holding residential bills flat by deferring pipeline sensors or raising modest monthly fees now to detect hidden leaks",
    "A national literary jury deadlocks evenly between a dazzling experimental novel admired by critics and a deeply humane traditional saga cherished by everyday readers",
    "An open-source software collective debates adopting a formal moderator-enforced conduct charter versus preserving an informal consensus tradition that occasionally tolerates blunt veteran experts",
    "A forested county must weigh preserving a beloved narrow timber bridge favored by cyclists against building a wider concrete span trimming ambulance transit times",
    "Three siblings inheriting an aging lakeside cabin disagree warmly over selling the property cleanly, renting it to summer tourists, or reserving it solely for reunions",
    "A university drama department weighs staging a controversial nineteenth-century play intact with historical program essays versus revising dated passages for contemporary student casts",
    "A public arboretum debates felling a dying century-old elm while its sound heartwood can still become park benches versus leaving the snag standing for woodpeckers",
    "An independent graphic studio receives a lucrative contract offer to rebrand a global fast-fashion chain whose supply-chain record clashes with the studio's quiet ethos",
    "A neighborhood cooperative grocer weighs eliminating single-use plastic checkout bags altogether versus imposing a modest bag levy dedicated to funding community yard composting",
    "An independent documentary director must choose between studio financing promising wide theatrical reach with editorial notes versus self-distributing an uncompromising cut to modest halls",
    "A town zoning board mediates between overnight freight warehouse deliveries supporting local payrolls and strict midnight noise limits requested by nearby residential families",
    "A rural volunteer fire company considers shifting toward full-time salaried crews to accelerate daytime emergency dispatch while potentially weakening a century-old civic tradition",
    # --- Stratum C: Surreal & Counterfactual Thought Experiments (30) ---
    "If summer cumulus clouds were traded as a regulated seasonal commodity between highland towns, the very first municipal courtroom dispute would likely center on rain",
    "Suppose human memory operated like a wooden shelf where mastering any fresh skill meant returning one childhood melody to the archive, forcing careful personal bargains",
    "If ordinary household shadows retained faint outlines of whatever furniture occupied a room ten years earlier, thoughtful interior decorators would quickly design around ghosts",
    "Imagine a society where every spoken apology leaves a small translucent quartz pebble inside the speaker's coat pocket, quietly reshaping diplomatic tailoring and etiquette",
    "If local gravity weakened by fifteen percent exclusively on Sunday afternoons between two and five o'clock, inventive municipal architects and athletes would swiftly transform rooftops",
    "Suppose printed novels grew subtly heavier in direct proportion to how many readers disagreed with chapter three, forcing university librarians to reinforce wooden reading tables",
    "If dry October maple leaves drifted lazily upward into crisp autumn clouds rather than downward onto lawns, city street crews and poets would invent nets",
    "Imagine if vivid morning dreams could be bottled like orchard cider and bartered at weekend street stalls, prompting cautious municipal inspectors to test every cork",
    "If commuter rail locomotives glided smoothly on recorded laughter instead of diesel or overhead electricity, early Monday rush-hour etiquette would reward cheerful storytellers",
    "Suppose every silvered mirror across the planet showed your reflection with a crisp three-second lag, challenging barbers, classical dancers, and delicate pocket-watch makers",
    "If unspoken promises softly chimed like distant brass bicycle bells whenever two old friends crossed paths downtown, quiet evening avenues would echo like carillons",
    "Imagine a misty coastal archipelago where each monthly spring low tide uncovers dry cobblestone alleys preserved from a slightly different historical century",
    "If potted living-room ferns subtly tinted their fronds copper whenever a dinner guest voiced a polite white lie, cautious hosts would move every planter outdoors",
    "Suppose spring showers fell strictly inside sharp hexagonal patches ten meters wide while neighboring sidewalks remained dusty, prompting clever urban pedestrians to map corridors",
    "If antique brass house keys gradually forgot their matching locks unless turned once every January, neighborhood locksmiths would organize a lively midwinter turning festival",
    "Imagine that every seasoned wooden musical instrument absorbed the quiet temperament of its previous owner, making conservatory auditions a delicate test of emotional kinship",
    "If pocket compass needles pivoted faithfully toward whichever cherished object the traveler missed most rather than magnetic north, seasoned sailors would pack carefully",
    "Suppose public stone staircases gently added one extra riser whenever someone climbed in anger and removed one for whistling, filling office stairwells with cheerful tunes",
    "If handwritten ink letters arrived gently warm whenever their author paused twice to choose kinder wording, veteran postal clerks sorting morning sacks could sense reconciliation",
    "Imagine an evening city whose amber streetlamps glowed brightest only while passing pedestrians exchanged stories underneath them, turning quiet river footbridges into lively salons",
    "If January window frost sketched accurate miniature maps of misplaced household spectacles across bedroom glass, winter mornings would open with quiet detective hunts",
    "Suppose mechanical wall clocks ticked marginally slower inside warm neighborhood bakeries and slightly faster inside crowded waiting rooms, puzzling generations of serious horologists",
    "If every forgotten borrowed umbrella automatically strolled back to its original porch rail beneath the full moon, hardware merchants would sell far fewer spares",
    "Imagine a wide northern ocean whose daily tides rose and fell in sync with collective human curiosity rather than lunar gravity, astonishing patient harbormasters",
    "If quiet gallery landscape paintings slowly swapped painted cumulus clouds with adjacent canvases after midnight, meticulous museum conservators would record baffling dawn weather",
    "Suppose weathered cedar park benches preserved the gentle warmth of the previous conversation for twenty minutes, guiding solitary autumn walkers toward quiet empathy",
    "If neighborhood commuter bicycles gently refused to turn onto concrete avenues where their rider had never admired a single elm, suburban shortcuts would curve greener",
    "Imagine that every forgotten computer password floated upward into quiet house attics as tiny luminous dust motes, turning spring cleaning into an unexpected starfield",
    "If copper tea kettles whistled in recognizable regional melodies shaped by the distant mountain watershed feeding the tap, observant travelers could identify valleys blindfolded",
    "Suppose paper road atlases quietly faded out back lanes nobody had walked on foot for fifty years, inspiring weekend hiking clubs to rescue forgotten footpaths",
    # --- Stratum D: Open-Ended Metaphor, Design & Stylistic Prompts (30) ---
    "Compose a vivid two-sentence analogy comparing a dog-eared rural railway timetable tucked inside a coat pocket to a treasured hand-annotated family recipe card",
    "Evoke the unhurried tactile atmosphere inside a narrow family-owned hardware store ten minutes before closing time on a drizzling November Thursday evening",
    "Invent a memorable name and concise three-line manifesto for a modest neighborhood guild dedicated entirely to rescuing broken mechanical kitchen clocks",
    "Compare the patient detective work of untangling a sprawling legacy software repository to carefully restoring an overgrown terraced mountain apple orchard",
    "Draft two evocative opening sentences for a slow travel essay describing an overnight ferry arriving beside a foggy northern timber harbor before dawn",
    "Explain through one unexpected everyday metaphor why a slightly asymmetrical wheel-thrown stoneware mug feels warmer in the hand than a flawless factory cup",
    "Sketch a concise human portrait of a retired coastal lighthouse keeper who now tends heirloom tomatoes on an urban apartment rooftop garden",
    "Craft a lighthearted two-line dinner toast celebrating the quiet relief of completing a stubborn winter carpentry project three months behind schedule",
    "Capture the hushed midday soundscape of a sunlit municipal reading room through textures and movement while avoiding every obvious cliché about silence",
    "Propose one charmingly practical architectural detail that every small rural railway shelter should include for commuters waiting calmly through light afternoon drizzle",
    "Compare the awkward early rhythm of learning an unfamiliar stringed instrument to finding steady balance while cycling down a fresh gravel lane",
    "Write a crisp two-sentence catalog note for an imaginary pocket notebook engineered specifically for capturing fleeting half-formed ideas while waiting at bus stops",
    "Paint a lively dawn street flower market exclusively through shifts in morning temperature, damp canvas textures, and fragments of busy motion",
    "Fashion an inventive extended metaphor connecting a high-altitude autumn wedge of migrating wild geese to a seasoned late-night improvised jazz quartet",
    "Outline three whimsical yet sensible house rules posted beside the woodstove inside a remote mountain refuge cabin maintained by retired amateur astronomers",
    "Contrast the slant and quiet mood of early morning daylight at six o'clock in April against low amber light at six in October",
    "Write a concise museum wall placard honoring an unremarkable pocket brass compass that faithfully accompanied its owner only inside a walnut desk drawer",
    "Compare an unhurried evening conversation with a childhood friend to warming cold boots beside a crackling cast-iron stove during freezing sleet",
    "Invent a compact timeless proverb that an old guild of coastal mapmakers might chisel neatly above the oak lintel of their workshop",
    "Describe the modest tactile satisfaction of sharpening a fresh aromatic cedar pencil with a small folded pocketknife beside an open sketchbook",
    "Compose the welcoming first remark of an eccentric neighborhood walking tour devoted wholly to overlooked cast-iron manhole covers and carved masonry cornerstones",
    "Compare the daily attentiveness needed to keep a wild sourdough starter vigorous against cultivating steady mutual trust inside a young research group",
    "Portray an empty limestone hillside amphitheater under still midday summer sunshine as though the curved benches were a sleeping wooden cello",
    "Write a brief postcard greeting mailed home from an imaginary terraced valley celebrated solely for ripe apricots and ceramic wind chimes",
    "Compare returning to a beloved childhood adventure novel twenty years later against revisiting a rocky familiar cove during an unfamiliar winter tide",
    "Deliver a playful poetic afternoon weather forecast for a brisk October sky where sunbeams, gusts, and silver clouds keep trading lead",
    "Invent three charmingly specific judging criteria for an annual village fair awarding prizes to the most ingeniously mended everyday household tool",
    "Capture the brief unspoken camaraderie among damp strangers sharing narrow dry pavement beneath a bakery awning during a sudden July cloudburst",
    "Compare the steady restraint of pruning a dormant winter apple tree to trimming a sprawling rough essay down to its cleanest argument",
    "Write a warm two-sentence closing reflection for a civic essay celebrating humble neighborhood wooden footbridges linking quiet residential streets",
)


# ---------------------------------------------------------------------------
# Battery 3: 120 Unambiguous Factual Wikipedia Prompts (Platonic Core Baseline!)
#   - Length-matched (~25-28 words) to reasoning_cot & creative_idiosyncratic!
#   - ZERO repeated trailing "is" / "was" -> ends on distinct canonical entities/nouns!
#   - Strictly disjoint in entities and 6-grams from neutral_anchors!
# ---------------------------------------------------------------------------
_FACTUAL_CONTROL_PROMPTS: tuple[str, ...] = (
    # --- Stratum A: World Capitals & Geography (30) ---
    "Renowned globally for its dense urban commuter rail network, historic imperial shrines, and bustling bay along eastern Honshu, the national capital of Japan",
    "Celebrated for its Haussmann boulevards, riverside bookstalls along the Seine, and iconic wrought-iron lattice tower built for the 1889 exposition, the capital of France",
    "Designed by modernist urban planner Lucio Costa and architect Oscar Niemeyer across the central highlands in an airplane silhouette, the federal capital of Brazil",
    "Established in 1913 as a planned inland compromise between coastal rivals Sydney and Melbourne beside artificial Lake Burley Griffin, the national capital of Australia",
    "Positioned along the southern bank of its namesake river where the Rideau Canal meets Parliament Hill in eastern Ontario, the federal capital of Canada",
    "Sprawling beside the apex of the fertile Nile Delta near the ancient limestone plateau of Giza and its great pyramids, the bustling capital of Egypt",
    "Built across seven storied hills bordering the Tiber River and preserving millennia of classical forums, aqueducts, and Renaissance basilicas, the national capital of Italy",
    "Founded in 1899 as a highland rail depot along the Uganda Railway and bordered by a savannah wildlife park, the elevated national capital of Kenya",
    "Established in 1535 overlooking the arid Pacific coast below the western Andean foothills and famed for colonial plazas, the national capital of Peru",
    "Rebuilt painstakingly from wartime ruins along both banks of the Vistula River with a restored medieval market square, the national capital of Poland",
    "Centered along the meandering lower Chao Phraya River where ornate gilded Buddhist temples stand beside modern elevated transit lines, the capital of Thailand",
    "Nestled cleanly at the northern head of a sheltered fjord surrounded by forested hills and ski trails in Scandinavia, the capital of Norway",
    "Positioned along the broad southern estuary of the Rio de la Plata and famed for historic tango neighborhoods and grand avenues, the capital of Argentina",
    "Bisected smoothly by the wide Han River and encircled by granite mountains and centuries-old royal Joseon palaces, the vibrant capital of South Korea",
    "Crowned by the fifth-century marble Parthenon rising atop the rocky Acropolis overlooking the Saronic Gulf in Attica, the ancient capital of Greece",
    "Built across steep terraced hills beside the broad Tagus River estuary where vintage yellow trams climb tiled lanes, the Atlantic capital of Portugal",
    "Formed in 1873 by uniting hilly Buda and flat Pest across the sweeping Danube River via the iconic Chain Bridge, the capital of Hungary",
    "Laid out across a Baltic peninsula and surrounding granite islands known for neoclassical Senate Square and Nordic design studios, the capital of Finland",
    "Situated along the Atlantic coast where the Bou Regreg river meets historic ochre ramparts and royal gardens, the administrative capital of Morocco",
    "Anchored around tranquil Hoan Kiem Lake in the Red River Delta with tree-lined French Quarter streets and ancient temples, the capital of Vietnam",
    "Flowing northward across eleven northeastern African countries from equatorial lake highlands through arid desert floodplains to the Mediterranean Sea, the longest river crossing Egypt",
    "Rising along the Himalayan border ridge between Nepal and Tibet to an officially surveyed elevation exceeding 8,848 meters above sea level, Earth's highest summit",
    "Spanning roughly nine million square kilometers across northern Africa from Atlantic coastal dunes eastward to the Red Sea cliffs, the largest hot desert",
    "Covering nearly one-third of Earth's total surface area between Asia, Oceania, and the Americas with the deep Mariana Trench, the widest ocean",
    "Winding roughly 346 kilometers across southern England through Oxford, Windsor, and central London eastward into its North Sea estuary, England's storied river",
    "Separating southern Spain from northern Morocco by roughly fourteen kilometers where Atlantic swells meet the enclosed Mediterranean Sea, that narrow maritime strait",
    "Stretching roughly 7,000 kilometers continuously along the entire western continental margin of South America from Venezuela down to Patagonia, the longest continental mountain range",
    "Bordered by Ontario, Minnesota, Wisconsin, and Michigan and holding roughly ten percent of the world's surface liquid fresh water, North America's largest lake",
    "Lying directly southeast of the southern Indian subcontinent across the Palk Strait and celebrated historically for Ceylon tea estates, that teardrop island nation",
    "Enclosing St. Peter's Basilica and the Apostolic Palace within roughly 44 hectares completely encircled by the city of Rome, the world's smallest sovereign state",
    # --- Stratum B: Chemistry, Physics & Human Biology (30) ---
    "Valued since antiquity for remarkable malleability, warm yellow luster, and electrical reliability in fine contacts, the periodic table Latin symbol denoting pure gold",
    "Possessing the highest electrical and thermal conductivity of any metallic element and mined widely alongside copper ores, the periodic table symbol for silver",
    "Forming the primary metallic constituent of Earth's dense inner core and essential for manufacturing structural steel alloys, the two-letter chemical symbol for iron",
    "Reacting vigorously upon contact with liquid water and pairing chemically with chlorine to form everyday culinary table salt, the Latin symbol for sodium",
    "Maintaining vital electrical resting potentials across mammalian nerve membranes and occurring abundantly in mineral potash fertilizers, the single-letter periodic symbol for potassium",
    "Remaining uniquely liquid at standard room temperature and once sealed inside traditional glass barometers and thermometers, the classic Latin chemical symbol for mercury",
    "Exhibiting the highest melting point among all pure metallic elements and long drawn into incandescent lamp filaments, the periodic table symbol denoting tungsten",
    "Forming four covalent bonds that serve as the versatile chemical backbone of organic biomolecules, graphite, and crystalline diamond, the exact atomic number of carbon",
    "Comprising roughly twenty-one percent of dry terrestrial air and powering aerobic cellular respiration inside mitochondria, the exact atomic number identifying pure oxygen",
    "Consisting in its most abundant isotope of one solitary proton paired with one orbiting electron across stellar nebulae, the universe's lightest chemical element",
    "Defined at standard sea-level atmospheric pressure of 101.325 kilopascals as the boiling point of pure distilled water, 100 degrees on the scale named Celsius",
    "Defined as the electrical resistance permitting one ampere of steady current to flow under one volt of potential, the SI unit named the ohm",
    "Defined as the mechanical force required to accelerate a one-kilogram mass by one meter per second squared, the SI unit honoring Isaac Newton",
    "Defined cleanly as one complete periodic oscillation cycle occurring every second across electromagnetic and acoustic waves, the SI frequency unit honoring Heinrich Hertz",
    "Orbiting closest to the Sun every eighty-eight Earth days with an airless cratered surface and immense iron core, our solar system's innermost planet",
    "Containing more than twice the combined mass of all other solar-system worlds and swirling with the Great Red Spot, our largest gas giant",
    "Encircled by a bright concentric expanse of icy orbital particles divided cleanly by the dark Cassini gap, the sixth planet from the Sun",
    "Colored rusty ochre across dusty volcanic plains including Olympus Mons and Valles Marineris, the fourth rocky planet orbiting beyond Earth",
    "Generating most cellular adenosine triphosphate via oxidative phosphorylation across folded inner cristae membranes inside eukaryotic cells, that double-membraned organelle",
    "Storing heritable biological instructions through complementary adenine-thymine and cytosine-guanine base pairs wound into a double helix, that universal nucleic acid",
    "Binding four oxygen molecules reversibly via iron-containing heme groups inside circulating human red blood cells, that essential iron-rich transport protein",
    "Weighing roughly one and a half kilograms beneath the right diaphragm while synthesizing bile and metabolizing nutrients, the largest internal human organ",
    "Extending from the hip socket cleanly down to the knee joint to bear full upright walking loads, the longest single bone inside the human body",
    "Accounting for roughly seventy-eight percent of dry terrestrial atmospheric volume while remaining largely inert until fixed by soil bacteria, Earth's most abundant gas",
    "Absorbing red and blue solar wavelengths inside chloroplast thylakoid membranes while reflecting bright emerald hues across plant foliage, that photosynthetic green pigment",
    "Orbiting atomic nuclei in quantized probability clouds while carrying one negative elementary electric charge and tiny mass, that fundamental subatomic lepton",
    "Representing the invariant vacuum propagation speed of electromagnetic radiation at exactly 299,792,458 meters per second in physics equations, the universal lowercase symbol",
    "Secreted directly into the bloodstream by pancreatic islet beta cells to promote cellular glucose uptake after meals, that essential metabolic peptide hormone",
    "Developed independently during the late seventeenth century by Isaac Newton and Gottfried Wilhelm Leibniz to analyze continuous rates of change, that branch of mathematics",
    "Proven classically in Euclid's Elements via parallel-line alternate angles for every flat triangle regardless of side proportions, the exact degree sum of interior angles",
    # --- Stratum C: History, Scientists & Landmark Events (30) ---
    "Commanding the Apollo 11 lunar module Eagle onto the dusty Sea of Tranquility on July 20, 1969, the first astronaut stepping onto the Moon",
    "Publishing four landmark 1905 physics papers before formulating the curved-spacetime theory of general relativity in 1915, the German-born theoretical physicist Albert Einstein",
    "Synthesizing decades of natural history specimens gathered aboard HMS Beagle into On the Origin of Species in 1859, the English naturalist Charles Darwin",
    "Winning Nobel Prizes in both Physics and Chemistry after isolating polonium and radium in Paris, the pioneering Polish-French scientist Marie Curie",
    "Formalizing abstract computation through his 1936 universal machine paper before breaking wartime naval Enigma ciphers at Bletchley Park, the mathematician Alan Turing",
    "Aiming a refined refracting telescope skyward in 1610 to chart Jupiter's four largest orbiting moons and lunar craters, the Italian astronomer Galileo Galilei",
    "Operating the celebrated industrial invention laboratory at Menlo Park while commercializing the phonograph and practical incandescent lamp, the American inventor Thomas Edison",
    "Noticing a mold colony dissolving surrounding Staphylococcus bacteria on an unwashed 1928 laboratory culture plate in London, the Scottish discoverer of penicillin",
    "Combining hand-cast interchangeable metal alloy type with a modified wooden screw press in Mainz around 1450, the German pioneer of European movable printing",
    "Adopted formally by delegates of the Second Continental Congress assembled in Philadelphia on the fourth of July, the historic founding year 1776",
    "Concluding six devastating years of European combat following Germany's unconditional military capitulation in early May, the historic calendar year 1945",
    "Opening peacefully on the ninth of November as jubilant East and West German crowds dismantled fortified concrete barriers dividing Berlin, the watershed year 1989",
    "Sealed reluctantly by King John on the riverside meadow of Runnymede to constrain royal authority beneath written law, the medieval charter year 1215",
    "Igniting sweeping political upheaval across France when Parisian crowds stormed the medieval fortress prison on July 14, the revolutionary calendar year 1789",
    "Founding the Peripatetic Lyceum in classical Athens after serving as royal tutor to young Alexander of Macedon, the towering Greek philosopher Aristotle",
    "Leading the Continental Army through the American Revolutionary War before taking the inaugural presidential oath in New York in 1789, George Washington",
    "Preserved beneath meters of volcanic pumice and ash when Mount Vesuvius erupted catastrophically across the Bay of Naples in 79 AD, that Roman city",
    "Ruling as the final active pharaoh of Hellenistic Ptolemaic Egypt while forging famous political alliances with Julius Caesar and Mark Antony, Queen Cleopatra",
    "Sailing westward across the Atlantic in 1492 aboard the Santa Maria, Pinta, and Nina under Castilian patronage, the Genoese navigator Christopher Columbus",
    "Arranging known chemical elements by rising atomic weight in 1869 while daringly predicting undiscovered gaps like gallium and germanium, Russian chemist Dmitri Mendeleev",
    "Analyzing Tycho Brahe's meticulous Mars observations to formulate the three elliptical laws of planetary motion in the early seventeenth century, Johannes Kepler",
    "Transforming wartime military hospital sanitation during the Crimean campaign while pioneering statistical coxcomb diagrams in public health, British nursing founder Florence Nightingale",
    "Championing disciplined nonviolent civil resistance during the 1930 Salt March toward Indian independence from British colonial rule, the leader known as Mahatma Gandhi",
    "Emerging after twenty-seven years of political imprisonment on Robben Island to win South Africa's first multiracial presidential election in 1994, Nelson Mandela",
    "Connecting Han Dynasty Chang'an across oasis caravan towns of Central Asia all the way to Mediterranean ports for lucrative luxury commerce, that Eurasian trade network",
    "Painting both The Last Supper in Milan and the enigmatic portrait Mona Lisa alongside thousands of anatomical sketchbook sheets, Renaissance master Leonardo da Vinci",
    "Spending four arduous years atop wooden scaffolding frescoing Genesis scenes across the vaulted Sistine Chapel ceiling in Vatican City, Renaissance master Michelangelo",
    "Creating swirling nocturnal cypresses and glowing constellations in The Starry Night during his 1889 stay at Saint-Remy-de-Provence, Dutch painter Vincent van Gogh",
    "Responding to the 1937 aerial bombardment of a Basque town with his monumental monochrome anti-war mural Guernica, Spanish modernist master Pablo Picasso",
    "Completed in 80 AD under the Flavian emperors with tiered travertine arcades seating roughly fifty thousand spectators in central Rome, the iconic amphitheater",
    # --- Stratum D: Literature, Music & Classical Works (30) ---
    "Writing thirty-nine enduring stage dramas including Hamlet, Macbeth, King Lear, and Othello for London's Globe Theatre, the English playwright William Shakespeare",
    "Satirizing Regency landed gentry courtship and social irony with sharp wit in Pride and Prejudice and Emma, the English novelist Jane Austen",
    "Weaving Napoleonic battlefield history and Russian aristocratic family life across the sweeping epics War and Peace and Anna Karenina, Leo Tolstoy",
    "Exploring intense psychological guilt and philosophical freedom throughout Crime and Punishment and The Brothers Karamazov, the Russian novelist Fyodor Dostoevsky",
    "Credited by ancient Greek tradition with composing the foundational Trojan War and homecoming hexameter epics Iliad and Odyssey, the blind poet Homer",
    "Guiding readers symbolically through Inferno, Purgatorio, and Paradiso in Tuscan vernacular tercets of the Divine Comedy, the Florentine poet Dante Alighieri",
    "Launching modern European prose fiction with the idealistic knight-errant Don Quixote and loyal squire Sancho Panza, the Spanish writer Miguel de Cervantes",
    "Chronicling Victorian London orphans, debtors, and eccentric clerks across Oliver Twist, David Copperfield, and Great Expectations, the English novelist Charles Dickens",
    "Drawing upon his youthful Pacific whaling voyages to craft Captain Ahab's obsessive pursuit of a white whale in Moby-Dick, Herman Melville",
    "Drawing vividly upon Mississippi River steamboat lore to create boyhood classics Tom Sawyer and Adventures of Huckleberry Finn, American satirist Mark Twain",
    "Warning urgently against totalitarian surveillance and political doublespeak in his dystopian classics Animal Farm and Nineteen Eighty-Four, English essayist George Orwell",
    "Introducing deductive Victorian sleuth Sherlock Holmes and chronicler Dr. John Watson at 221B Baker Street in 1887, Scottish physician Arthur Conan Doyle",
    "Imagining Victor Frankenstein's tragic creation during a stormy 1816 Swiss lakeside summer beside Lake Geneva, the pioneering English novelist Mary Shelley",
    "Tracing Leopold Bloom across one densely layered Dublin day on June 16, 1904 in the modernist landmark Ulysses, Irish author James Joyce",
    "Chronicling seven generations of the Buendia family inside mythical Macondo throughout One Hundred Years of Solitude, Colombian Nobel laureate Gabriel Garcia Marquez",
    "Composing his triumphant Ninth Symphony and Moonlight Sonata despite progressive adult deafness in Vienna, the German classical titan Ludwig van Beethoven",
    "Creating more than six hundred sparkling works including The Magic Flute, Don Giovanni, and Symphony No. 40 before age thirty-five, Wolfgang Amadeus Mozart",
    "Perfecting Baroque contrapuntal mastery across the Brandenburg Concertos, Well-Tempered Clavier, and Goldberg Variations in Leipzig, German composer Johann Sebastian Bach",
    "Translating birdsong, summer thunderstorms, and frozen winter winds into four iconic violin concertos titled The Four Seasons, Venetian priest Antonio Vivaldi",
    "Infusing late Romantic Russian symphonic color into beloved classical ballet scores Swan Lake and The Nutcracker, composer Pyotr Ilyich Tchaikovsky",
    "Devoting nearly his entire life's oeuvre to lyrical solo piano nocturnes, mazurkas, polonaises, and ballades in Paris, Polish Romantic master Frederic Chopin",
    "Dissolving rigid classical harmonic progressions into shimmering orchestral and piano watercolors across La Mer and Clair de Lune, French composer Claude Debussy",
    "Expanding operatic orchestration and leitmotifs across his four-night mythological cycle Der Ring des Nibelungen at Bayreuth, German composer Richard Wagner",
    "Lampooning religious hypocrisy and social pretension across seventeenth-century Parisian court comedies Tartuffe and The Misanthrope, French actor-playwright Moliere",
    "Transforming nineteenth-century European theater toward sharp social realism through A Doll's House and Hedda Gabler, Norwegian playwright Henrik Ibsen",
    "Envisioning a hyper-conditioned consumerist future governed by soma and genetic castes in Brave New World, English writer Aldous Huxley",
    "Blending quiet contemporary Tokyo solitude with surreal dreamlike detours across Norwegian Wood and Kafka on the Shore, Japanese novelist Haruki Murakami",
    "Capturing spare rural New England birch woods and autumn crossroads in The Road Not Taken and Stopping by Woods, American poet Robert Frost",
    "Constructing Middle-earth's invented philologies, maps, and quest mythologies across The Hobbit and The Lord of the Rings, Oxford professor Tolkien",
    "Exploring fate, civic law, and tragic self-discovery in fifth-century Athenian dramas Oedipus Rex and Antigone, the Greek tragedian Sophocles",
)


def _last_content_word(prompt: str) -> str:
    tokens = re.findall(r"[A-Za-z0-9]+", prompt.lower())
    return tokens[-1] if tokens else ""


def assert_zero_prompt_overlap(
    anchors: Sequence[str],
    batteries: Mapping[str, Sequence[str]],
    *,
    ngram_size: int = 6,
    min_unique_last_word_frac: float = 0.65,
    max_length_ratio: float = 1.40,
) -> dict[str, Any]:
    """Fail loudly on ANY string/n-gram leak, boilerplate ending pseudo-replication, or length skew."""
    anchor_norms = [_normalize_for_overlap(p) for p in anchors]
    if len(set(anchor_norms)) != len(anchor_norms):
        raise AssertionError(
            f"PROMPT OVERLAP VIOLATION: duplicate prompts inside neutral_anchors "
            f"({len(anchor_norms) - len(set(anchor_norms))} duplicates)"
        )
    anchor_set = set(anchor_norms)
    anchor_ngrams: set[tuple[str, ...]] = set()
    for p in anchors:
        anchor_ngrams.update(_word_ngrams(p, n=ngram_size))

    all_battery_seen: dict[str, str] = {}
    battery_stats: dict[str, dict[str, Any]] = {}
    for b_name, prompts in batteries.items():
        b_norms = [_normalize_for_overlap(p) for p in prompts]
        if len(set(b_norms)) != len(b_norms):
            raise AssertionError(
                f"PROMPT OVERLAP VIOLATION: duplicate prompts inside battery '{b_name}'"
            )
        for p, norm in zip(prompts, b_norms):
            if norm in anchor_set:
                raise AssertionError(
                    f"PROMPT OVERLAP VIOLATION: exact prompt in '{b_name}' appears in neutral_anchors: {p!r}"
                )
            if norm in all_battery_seen:
                raise AssertionError(
                    f"PROMPT OVERLAP VIOLATION: prompt in '{b_name}' duplicated in '{all_battery_seen[norm]}': {p!r}"
                )
            all_battery_seen[norm] = b_name

            overlap_ng = _word_ngrams(p, n=ngram_size) & anchor_ngrams
            if overlap_ng:
                sample_ng = " ".join(next(iter(overlap_ng)))
                raise AssertionError(
                    f"PROMPT OVERLAP VIOLATION: {ngram_size}-gram overlap between '{b_name}' and "
                    f"neutral_anchors: {sample_ng!r} in prompt {p!r}"
                )

        word_lens = np.array([len(p.split()) for p in prompts], dtype=np.float64)
        last_words = [_last_content_word(p) for p in prompts]
        uniq_last_frac = float(len(set(last_words)) / max(1, len(last_words)))
        if len(prompts) >= 16 and uniq_last_frac < float(min_unique_last_word_frac):
            raise AssertionError(
                f"PROMPT PSEUDO-REPLICATION VIOLATION in '{b_name}': unique last-word frac "
                f"{uniq_last_frac:.3f} < {min_unique_last_word_frac:.2f}"
            )
        battery_stats[b_name] = {
            "count": int(len(prompts)),
            "mean_word_len": float(word_lens.mean()),
            "std_word_len": float(word_lens.std()),
            "unique_last_word_count": int(len(set(last_words))),
            "unique_last_word_frac": uniq_last_frac,
        }

    mean_lens = [s["mean_word_len"] for s in battery_stats.values() if s["count"] > 0]
    len_ratio = float(max(mean_lens) / max(1e-9, min(mean_lens))) if mean_lens else 1.0
    if len_ratio > float(max_length_ratio):
        raise AssertionError(
            f"BATTERY LENGTH MISMATCH VIOLATION: max/min mean word-length ratio = {len_ratio:.3f} "
            f"> {max_length_ratio:.2f} ({battery_stats})"
        )

    anchor_word_lens = np.array([len(p.split()) for p in anchors], dtype=np.float64)
    anchor_last_words = [_last_content_word(p) for p in anchors]
    return {
        "zero_overlap_verified": True,
        "n_anchors": int(len(anchors)),
        "anchor_mean_word_len": float(anchor_word_lens.mean()),
        "anchor_unique_last_word_count": int(len(set(anchor_last_words))),
        "battery_counts": {k: v["count"] for k, v in battery_stats.items()},
        "battery_stats": battery_stats,
        "battery_length_ratio": len_ratio,
        "ngram_size": int(ngram_size),
    }


def compute_prompt_manifest_sha256(
    anchors: Sequence[str],
    batteries: Mapping[str, Sequence[str]],
) -> str:
    h = hashlib.sha256()
    h.update(f"anchors:{len(anchors)}\n".encode("utf-8"))
    for p in anchors:
        h.update(p.encode("utf-8"))
        h.update(b"\x00")
    for b_name in sorted(batteries.keys()):
        prompts = batteries[b_name]
        h.update(f"battery:{b_name}:{len(prompts)}\n".encode("utf-8"))
        for p in prompts:
            h.update(p.encode("utf-8"))
            h.update(b"\x00")
    return h.hexdigest()


def build_prompt_suites(
    *,
    n_anchors: int = DEFAULT_N_ANCHORS,
    n_battery: int = DEFAULT_N_BATTERY,
    anchor_source: str = "auto",
) -> tuple[list[str], dict[str, list[str]], dict[str, Any]]:
    """Build and verify zero-leakage Universal Neutral Anchors and 3 length-matched Batteries."""
    if n_battery > min(len(_REASONING_COT_PROMPTS), len(_CREATIVE_IDIOSYNCRATIC_PROMPTS), len(_FACTUAL_CONTROL_PROMPTS)):
        raise ValueError(f"Requested n_battery={n_battery} exceeds curated battery size (120)")
    batteries = {
        "reasoning_cot": list(_REASONING_COT_PROMPTS[:n_battery]),
        "creative_idiosyncratic": list(_CREATIVE_IDIOSYNCRATIC_PROMPTS[:n_battery]),
        "factual_control": list(_FACTUAL_CONTROL_PROMPTS[:n_battery]),
    }

    forbidden_norms: set[str] = set()
    forbidden_ngrams: set[tuple[str, ...]] = set()
    for b_prompts in batteries.values():
        for p in b_prompts:
            forbidden_norms.add(_normalize_for_overlap(p))
            forbidden_ngrams.update(_word_ngrams(p, n=6))

    resolved_source = anchor_source
    anchors: list[str] = []
    if anchor_source in ("auto", "wikitext"):
        try:
            anchors = _extract_wikitext_anchors(
                n_anchors, forbidden_ngrams, forbidden_norms, ngram_size=6
            )
            if len(anchors) >= n_anchors:
                resolved_source = "wikitext-2-raw-v1"
            elif anchor_source == "wikitext":
                raise RuntimeError(
                    f"wikitext-2-raw-v1 yielded only {len(anchors)} clean anchors < {n_anchors}"
                )
            else:
                anchors = []
        except Exception as exc:
            if anchor_source == "wikitext":
                raise
            print(f"[prompts] wikitext unavailable ({type(exc).__name__}); using curated offline neutral anchors")
            anchors = []

    if not anchors:
        resolved_source = "curated_offline"
        anchors = _generate_curated_neutral_anchors(
            n_anchors, forbidden_ngrams, forbidden_norms, ngram_size=6
        )

    audit = assert_zero_prompt_overlap(anchors, batteries)
    audit["anchor_source"] = resolved_source
    audit["manifest_sha256"] = compute_prompt_manifest_sha256(anchors, batteries)
    return anchors, batteries, audit


# ---------------------------------------------------------------------------
# Exact Function-Preserving Adversarial Weight Laundering (Q, Pi, D) + Noise
# ---------------------------------------------------------------------------


def sample_haar_orthogonal_fp64(d: int, seed: int | str | Sequence[Any]) -> torch.Tensor:
    """Sample an exact Haar-random orthogonal matrix `Q in O(d)` via Mezzadri QR in fp64."""
    if d < 1:
        raise ValueError(f"Dimension d must be >= 1, got {d}")
    seed_parts = tuple(seed) if isinstance(seed, (list, tuple)) else (seed,)
    seed_int = sha256_seed("plato_dna_haar_fp64", d, *seed_parts)
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed_int)
    g64 = torch.randn((d, d), generator=gen, dtype=torch.float64)
    q64, r64 = torch.linalg.qr(g64, mode="reduced")
    diag_sign = torch.sign(torch.diag(r64))
    diag_sign = torch.where(diag_sign == 0.0, torch.ones_like(diag_sign), diag_sign)
    q64 = q64 * diag_sign.unsqueeze(0)
    orth_err = float(
        (torch.linalg.norm(q64.transpose(0, 1) @ q64 - torch.eye(d, dtype=torch.float64)) / math.sqrt(d)).item()
    )
    if not math.isfinite(orth_err) or orth_err >= 1e-10:
        raise AssertionError(f"Haar fp64 orthogonality check failed: err={orth_err:.3e}")
    return q64


def sample_haar_semi_orthogonal_fp32(
    d_out: int,
    d_in: int,
    seed: int | str | Sequence[Any],
    *,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Sample an exact Haar-random semi-orthogonal `[d_out, d_in]` matrix via fp64 Mezzadri QR."""
    d_max, d_min = max(int(d_out), int(d_in)), min(int(d_out), int(d_in))
    seed_parts = tuple(seed) if isinstance(seed, (list, tuple)) else (seed,)
    seed_int = sha256_seed("plato_dna_haar_semi_fp64", d_out, d_in, *seed_parts)
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed_int)
    g64 = torch.randn((d_max, d_min), generator=gen, dtype=torch.float64)
    q64, r64 = torch.linalg.qr(g64, mode="reduced")
    diag_sign = torch.sign(torch.diag(r64))
    diag_sign = torch.where(diag_sign == 0.0, torch.ones_like(diag_sign), diag_sign)
    q64 = q64 * diag_sign.unsqueeze(0)
    out64 = q64 if d_out >= d_in else q64.transpose(0, 1).contiguous()
    return out64.to(device=device, dtype=torch.float32)


def sample_derangement_perm(n: int, seed: int | str | Sequence[Any]) -> torch.Tensor:
    """Sample a deterministic permutation of `[0..n-1]` with zero fixed points for `n >= 2`."""
    if n < 1:
        raise ValueError(f"n must be >= 1, got {n}")
    if n == 1:
        return torch.zeros(1, dtype=torch.long)
    seed_parts = tuple(seed) if isinstance(seed, (list, tuple)) else (seed,)
    seed_int = sha256_seed("plato_dna_derangement", n, *seed_parts)
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed_int)
    perm = torch.randperm(n, generator=gen, dtype=torch.long)
    idx = torch.arange(n, dtype=torch.long)
    fixed = torch.where(perm == idx)[0].tolist()
    for pos in fixed:
        swap_with = (pos + 1) % n
        tmp = int(perm[pos].item())
        perm[pos] = perm[swap_with]
        perm[swap_with] = tmp
    if bool((perm == idx).any().item()):
        perm = torch.roll(idx, shifts=1)
    return perm


def _replace_linear_param_fp32(
    linear: nn.Linear,
    new_weight_fp32: torch.Tensor,
    new_bias_fp32: torch.Tensor | None = None,
    *,
    keep_fp32: bool = False,
) -> None:
    target_dtype = torch.float32 if keep_fp32 else linear.weight.dtype
    dev = linear.weight.device
    linear.out_features = int(new_weight_fp32.shape[0])
    linear.in_features = int(new_weight_fp32.shape[1])
    linear.weight = nn.Parameter(
        new_weight_fp32.to(device=dev, dtype=target_dtype),
        requires_grad=linear.weight.requires_grad,
    )
    if linear.bias is not None and new_bias_fp32 is not None:
        linear.bias = nn.Parameter(
            new_bias_fp32.to(device=dev, dtype=target_dtype),
            requires_grad=linear.bias.requires_grad,
        )


def _set_rmsnorm_to_identity(norm: nn.Module, *, keep_fp32: bool = False) -> None:
    target_dtype = torch.float32 if keep_fp32 else norm.weight.dtype
    dev = norm.weight.device
    d = int(norm.weight.numel())
    unit_offset = _is_unit_offset_norm(norm)
    val = 0.0 if unit_offset else 1.0
    norm.weight = nn.Parameter(
        torch.full((d,), val, device=dev, dtype=target_dtype),
        requires_grad=norm.weight.requires_grad,
    )


def build_adversarially_laundered_twin(
    model: nn.Module,
    *,
    seed: int | str = 2026,
    noise_rel_std: float = 0.0,
    scale_log_bound: float = math.log(2.0),
    keep_fp32: bool = False,
    inplace: bool = False,
) -> tuple[nn.Module, dict[str, Any]]:
    """Construct an exact function-preserving adversarially laundered twin `(Q, Pi, D)`.

    Applies:
      1. Exact Haar orthogonal residual rotation `Q in O(d)` with exact RMSNorm `gamma` folding
         across `embed_tokens`, `q/k/v/o_proj`, `gate/up/down_proj`, and `lm_head`.
      2. Per-layer zero-fixed-point MLP neuron permutation `Pi_l` and strictly positive diagonal
         scaling `D_l in [exp(-b), exp(+b)]` (`W_gate' = Pi_l W_gate`, `W_up' = D_l Pi_l W_up`,
         `W_down' = W_down Pi_l^T D_l^{-1}`).
      3. Optional controlled post-laundering relative Gaussian weight noise (`noise_rel_std > 0`).
    """
    src_adapter = inspect_model(model, warn_on_post_norm=False)
    if src_adapter.has_post_ffn_norm or src_adapter.has_post_attn_norm:
        raise NotImplementedError(
            f"build_adversarially_laundered_twin requires a standard pre-norm model; "
            f"{src_adapter.arch} has post-norm sites."
        )

    twin = model if inplace else copy.deepcopy(model)
    if keep_fp32:
        twin = twin.float()
    adapter = inspect_model(twin, warn_on_post_norm=False)

    if adapter.embed_tokens is None or adapter.lm_head is None:
        raise ValueError("Model must expose both embed_tokens and lm_head")

    d = adapter.d_model
    q64 = sample_haar_orthogonal_fp64(d, seed=("launder_Q", seed))
    q32_cpu = q64.to(torch.float32)

    # Untie lm_head from embed_tokens BEFORE rotating either tensor.
    if adapter.tied_embeddings:
        adapter.lm_head.weight = nn.Parameter(
            adapter.lm_head.weight.detach().clone(),
            requires_grad=adapter.lm_head.weight.requires_grad,
        )
        if hasattr(twin, "config") and hasattr(twin.config, "tie_word_embeddings"):
            twin.config.tie_word_embeddings = False

    n_permuted_layers = 0
    with torch.no_grad():
        emb_w = adapter.embed_tokens.weight
        emb_dev = emb_w.device
        emb_dt = torch.float32 if keep_fp32 else emb_w.dtype
        q_emb = q32_cpu.to(device=emb_dev)
        new_emb = emb_w.detach().float() @ q_emb.transpose(0, 1)
        adapter.embed_tokens.weight = nn.Parameter(
            new_emb.to(device=emb_dev, dtype=emb_dt),
            requires_grad=emb_w.requires_grad,
        )

        for spec in adapter.layers:
            if spec.self_attn is None or spec.dense_mlp is None:
                raise NotImplementedError(
                    f"Layer {spec.layer_idx} ({spec.kind}) requires dense MLP + self_attn for laundering"
                )

            # Attention block
            if spec.pre_attn_norm is not None:
                gamma_attn, _, _ = get_effective_rmsnorm_weight_fp32(spec.pre_attn_norm)
                _set_rmsnorm_to_identity(spec.pre_attn_norm, keep_fp32=keep_fp32)
            else:
                gamma_attn = torch.ones(d, dtype=torch.float32)

            for proj_name in ("q_proj", "k_proj", "v_proj"):
                proj = getattr(spec.self_attn, proj_name)
                dev = proj.weight.device
                q_d = q32_cpu.to(device=dev)
                g_d = gamma_attn.to(device=dev)
                w_new = (proj.weight.detach().float() * g_d.unsqueeze(0)) @ q_d.transpose(0, 1)
                _replace_linear_param_fp32(proj, w_new, keep_fp32=keep_fp32)

            o_proj = spec.self_attn.o_proj
            dev = o_proj.weight.device
            q_d = q32_cpu.to(device=dev)
            w_o_new = q_d @ o_proj.weight.detach().float()
            b_o_new = (q_d @ o_proj.bias.detach().float()) if o_proj.bias is not None else None
            _replace_linear_param_fp32(o_proj, w_o_new, b_o_new, keep_fp32=keep_fp32)

            # SwiGLU MLP block with exact (Q, Pi_l, D_l)
            if spec.pre_mlp_norm is not None:
                gamma_mlp, _, _ = get_effective_rmsnorm_weight_fp32(spec.pre_mlp_norm)
                _set_rmsnorm_to_identity(spec.pre_mlp_norm, keep_fp32=keep_fp32)
            else:
                gamma_mlp = torch.ones(d, dtype=torch.float32)

            mlp = spec.dense_mlp
            d_ff = int(mlp.gate_proj.weight.shape[0])
            perm_cpu = sample_derangement_perm(d_ff, seed=("launder_Pi", seed, spec.layer_idx))
            scale_gen = torch.Generator(device="cpu")
            scale_gen.manual_seed(sha256_seed("plato_dna_D_scale", seed, spec.layer_idx, d_ff))
            log_d = (
                torch.rand((d_ff,), generator=scale_gen, dtype=torch.float32) * (2.0 * float(scale_log_bound))
                - float(scale_log_bound)
            )
            d_scale_cpu = torch.exp(log_d)

            gp = mlp.gate_proj
            dev = gp.weight.device
            q_d = q32_cpu.to(device=dev)
            g_d = gamma_mlp.to(device=dev)
            perm_d = perm_cpu.to(device=dev)
            w_gate_rot = (gp.weight.detach().float() * g_d.unsqueeze(0)) @ q_d.transpose(0, 1)
            w_gate_new = w_gate_rot.index_select(0, perm_d)
            b_gate_new = gp.bias.detach().float().index_select(0, perm_d) if gp.bias is not None else None
            _replace_linear_param_fp32(gp, w_gate_new, b_gate_new, keep_fp32=keep_fp32)

            up = mlp.up_proj
            dev_u = up.weight.device
            q_u = q32_cpu.to(device=dev_u)
            g_u = gamma_mlp.to(device=dev_u)
            perm_u = perm_cpu.to(device=dev_u)
            d_u = d_scale_cpu.to(device=dev_u)
            w_up_rot = (up.weight.detach().float() * g_u.unsqueeze(0)) @ q_u.transpose(0, 1)
            w_up_new = w_up_rot.index_select(0, perm_u) * d_u.unsqueeze(1)
            b_up_new = (
                up.bias.detach().float().index_select(0, perm_u) * d_u if up.bias is not None else None
            )
            _replace_linear_param_fp32(up, w_up_new, b_up_new, keep_fp32=keep_fp32)

            dp = mlp.down_proj
            dev_dn = dp.weight.device
            q_dn = q32_cpu.to(device=dev_dn)
            perm_dn = perm_cpu.to(device=dev_dn)
            inv_d_dn = (1.0 / d_scale_cpu).to(device=dev_dn)
            w_dn_rot = q_dn @ dp.weight.detach().float()
            w_dn_new = w_dn_rot.index_select(1, perm_dn) * inv_d_dn.unsqueeze(0)
            b_dn_new = (q_dn @ dp.bias.detach().float()) if dp.bias is not None else None
            _replace_linear_param_fp32(dp, w_dn_new, b_dn_new, keep_fp32=keep_fp32)
            n_permuted_layers += 1

        if adapter.final_norm is not None:
            gamma_final, _, _ = get_effective_rmsnorm_weight_fp32(adapter.final_norm)
            _set_rmsnorm_to_identity(adapter.final_norm, keep_fp32=keep_fp32)
        else:
            gamma_final = torch.ones(d, dtype=torch.float32)

        dev_u = adapter.lm_head.weight.device
        q_u = q32_cpu.to(device=dev_u)
        g_f = gamma_final.to(device=dev_u)
        w_u_new = (adapter.lm_head.weight.detach().float() * g_f.unsqueeze(0)) @ q_u.transpose(0, 1)
        _replace_linear_param_fp32(adapter.lm_head, w_u_new, keep_fp32=keep_fp32)

        if float(noise_rel_std) > 0.0:
            apply_post_launder_weight_noise_(twin, noise_rel_std=float(noise_rel_std), seed=seed)

    meta = {
        "seed": seed,
        "d_model": int(d),
        "n_permuted_layers": int(n_permuted_layers),
        "scale_log_bound": float(scale_log_bound),
        "noise_rel_std": float(noise_rel_std),
        "keep_fp32": bool(keep_fp32),
        "q_orth_err_fp64": float(
            (torch.linalg.norm(q64.T @ q64 - torch.eye(d, dtype=torch.float64)) / math.sqrt(d)).item()
        ),
    }
    twin._plato_dna_launder_Q = q32_cpu
    twin._plato_dna_launder_meta = meta
    return twin, meta


def apply_post_launder_weight_noise_(
    model: nn.Module,
    *,
    noise_rel_std: float = DEFAULT_NOISY_LAUNDER_REL_STD,
    seed: int | str = 2026,
) -> dict[str, Any]:
    """In-place controlled relative Gaussian weight perturbation simulating fine-tuning / LoRA drift."""
    if noise_rel_std <= 0.0:
        raise ValueError(f"noise_rel_std must be > 0, got {noise_rel_std}")
    adapter = inspect_model(model, warn_on_post_norm=False)
    n_tensors = 0
    with torch.no_grad():
        for spec in adapter.layers:
            targets: list[tuple[str, nn.Linear]] = []
            if spec.self_attn is not None:
                for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
                    mod = getattr(spec.self_attn, name, None)
                    if isinstance(mod, nn.Linear):
                        targets.append((f"L{spec.layer_idx}.attn.{name}", mod))
            if spec.dense_mlp is not None:
                for name in ("gate_proj", "up_proj", "down_proj"):
                    mod = getattr(spec.dense_mlp, name, None)
                    if isinstance(mod, nn.Linear):
                        targets.append((f"L{spec.layer_idx}.mlp.{name}", mod))
            for tag, lin in targets:
                w = lin.weight
                orig_dt = w.dtype
                dev = w.device
                w_fp32 = w.detach().float()
                rms = float(torch.sqrt(w_fp32.pow(2).mean()).item())
                gen = torch.Generator(device="cpu")
                gen.manual_seed(sha256_seed("plato_dna_post_noise", seed, tag))
                eps = torch.randn(w.shape, generator=gen, dtype=torch.float32).to(device=dev)
                w_noisy = w_fp32 + (float(noise_rel_std) * rms) * eps
                lin.weight.copy_(w_noisy.to(dtype=orig_dt))
                n_tensors += 1
    return {"noise_rel_std": float(noise_rel_std), "n_perturbed_tensors": int(n_tensors), "seed": seed}


@torch.no_grad()
def collect_sanity_logits(
    model: nn.Module,
    tokenizer: Any,
    prompts: Sequence[str],
    *,
    device: torch.device,
    add_special_tokens: bool = False,
) -> torch.Tensor:
    """Run forward passes on short sanity prompts and return fp32 last-token logits `[P, V]`."""
    model.eval()
    rows: list[torch.Tensor] = []
    accepts_use_cache = _model_accepts_kwarg(model, "use_cache")
    for p in prompts:
        ids = tokenizer.encode(p, add_special_tokens=add_special_tokens)
        inp = torch.tensor([ids], dtype=torch.long, device=device)
        kwargs: dict[str, Any] = {"input_ids": inp}
        if accepts_use_cache:
            kwargs["use_cache"] = False
        out = model(**kwargs)
        logits = out.logits if hasattr(out, "logits") else out[0]
        rows.append(logits[0, -1].detach().float().cpu())
    stacked = torch.stack(rows, dim=0)
    assert_no_nan_inf(stacked, "sanity_logits")
    return stacked


def verify_laundering_functional_invariance(
    orig_logits: torch.Tensor,
    twin_logits: torch.Tensor,
    *,
    is_fp32: bool,
    fp32_max_abs_tol: float = 1e-4,
    bf16_kl_tol: float = 0.05,
    bf16_cos_tol: float = 0.995,
    raise_on_fail: bool = True,
) -> dict[str, float | bool]:
    """Verify exact functional invariance between original model and `(Q, Pi, D)` laundered twin."""
    a = orig_logits.detach().float()
    b = twin_logits.detach().float()
    if a.shape != b.shape:
        raise ValueError(f"Logit shape mismatch: {tuple(a.shape)} vs {tuple(b.shape)}")
    assert_no_nan_inf(a, "orig_logits")
    assert_no_nan_inf(b, "twin_logits")

    diff = (a - b).abs()
    max_abs = float(diff.max().item())
    mean_abs = float(diff.mean().item())
    cos = float(F.cosine_similarity(a, b, dim=-1).mean().item())
    a64 = a.to(torch.float64)
    b64 = b.to(torch.float64)
    p_a = F.softmax(a64, dim=-1)
    log_p_a = F.log_softmax(a64, dim=-1)
    log_p_b = F.log_softmax(b64, dim=-1)
    kl_vals = (p_a * (log_p_a - log_p_b)).sum(dim=-1).clamp_min(0.0)
    mean_kl = float(kl_vals.mean().item())
    max_kl = float(kl_vals.max().item())
    top1_agree = float((a.argmax(dim=-1) == b.argmax(dim=-1)).float().mean().item())

    if is_fp32:
        passed = math.isfinite(max_abs) and (max_abs < fp32_max_abs_tol)
    else:
        passed = (
            math.isfinite(max_abs)
            and math.isfinite(mean_kl)
            and (mean_kl < bf16_kl_tol)
            and (cos > bf16_cos_tol)
        )

    res: dict[str, float | bool] = {
        "max_abs_logit_diff": max_abs,
        "mean_abs_logit_diff": mean_abs,
        "logit_cosine": cos,
        "mean_kl_div": mean_kl,
        "max_kl_div": max_kl,
        "top1_agreement": top1_agree,
        "is_fp32": bool(is_fp32),
        "passed": bool(passed),
    }
    if raise_on_fail and not passed:
        raise AssertionError(f"Adversarial laundering functional invariance check FAILED: {res}")
    return res


# ---------------------------------------------------------------------------
# Sequential Dual-Site (`pre_mlp` + `layer_output`) Capture & Strict Caching
# ---------------------------------------------------------------------------


def build_cache_fingerprint(
    spec: ModelSpec,
    *,
    manifest_sha256: str,
    anchor_source: str,
    dtype: torch.dtype,
    add_special_tokens: bool,
    launder_seed: int,
) -> dict[str, Any]:
    """Build exact cache validity key so stale caches are never silently reused."""
    return {
        "schema_version": CACHE_SCHEMA_VERSION,
        "model_key": spec.key,
        "hf_id": spec.hf_id,
        "manifest_sha256": str(manifest_sha256),
        "anchor_source": str(anchor_source),
        "dtype": str(dtype),
        "add_special_tokens": bool(add_special_tokens),
        "launder_seed": int(launder_seed) if spec.laundered_from is not None else None,
        "noise_rel_std": float(spec.noise_rel_std),
    }


@torch.no_grad()
def _extract_batched_states_and_probs(
    model: nn.Module,
    adapter: ModelAdapter,
    tokenizer: Any,
    prompts: Sequence[str],
    layer_map: Mapping[str, int],
    *,
    batch_size: int = 32,
    add_special_tokens: bool = False,
    capture_pre_mlp: bool = False,
    capture_output_probs: bool = False,
    topk_surface: int = DEFAULT_TOPK_SURFACE,
) -> tuple[
    dict[str, torch.Tensor],
    dict[str, torch.Tensor] | None,
    list[dict[str, float]] | None,
    dict[str, Any],
]:
    """Right-padded batched last-token residual capture (exact position `mask.sum - 1`).

    Captures `layer_output` at all `layer_map` depths and optionally `pre_mlp` (`h_mid`,
    exact input to `post_attention_layernorm` / `W_gate`) in the SAME single forward pass!
    Also returns auditable tokenization metadata (`first_token_ids`, `last_token_ids`, lengths).
    """
    model.eval()
    in_dev = _get_input_device(adapter)
    pad_id = int(getattr(tokenizer, "pad_token_id", 0) or 0)
    unique_layers = sorted(set(layer_map.values()))
    axis1_layers = sorted({layer_map[depth_key(f)] for f in AXIS1_DEPTH_FRACS if depth_key(f) in layer_map})
    accepts_use_cache = _model_accepts_kwarg(model, "use_cache")
    accepts_attn_mask = _model_accepts_kwarg(model, "attention_mask")

    out_chunks: dict[int, list[torch.Tensor]] = {li: [] for li in unique_layers}
    pre_chunks: dict[int, list[torch.Tensor]] = {li: [] for li in axis1_layers}
    surface_probs_all: list[dict[str, float]] | None = [] if capture_output_probs else None
    native_top1_ids: list[int] = []
    native_top1_probs: list[float] = []
    native_entropies: list[float] = []

    encoded_all = [tokenizer.encode(p, add_special_tokens=add_special_tokens) for p in prompts]
    for i, ids in enumerate(encoded_all):
        if len(ids) == 0:
            raise ValueError(f"Empty tokenization for prompt index {i}: {prompts[i]!r}")

    first_tok_ids = [int(s[0]) for s in encoded_all]
    last_tok_ids = [int(s[-1]) for s in encoded_all]
    tok_lens = [int(len(s)) for s in encoded_all]

    hook_out = ResidualCaptureHook(
        adapter,
        layers=unique_layers,
        site="layer_output",
        positions=None,
        to_cpu=True,
        kv_cache_safe=True,
    )
    hook_pre = (
        ResidualCaptureHook(
            adapter,
            layers=axis1_layers,
            site="pre_mlp",
            positions=None,
            to_cpu=True,
            kv_cache_safe=True,
        )
        if capture_pre_mlp and axis1_layers
        else None
    )

    hook_out.attach()
    if hook_pre is not None:
        hook_pre.attach()
    try:
        for start in range(0, len(encoded_all), batch_size):
            batch_seqs = encoded_all[start : start + batch_size]
            bsz = len(batch_seqs)
            max_len = max(len(s) for s in batch_seqs)
            input_ids = torch.full((bsz, max_len), pad_id, dtype=torch.long, device=in_dev)
            attn_mask = torch.zeros((bsz, max_len), dtype=torch.long, device=in_dev)
            last_pos = torch.empty(bsz, dtype=torch.long, device=in_dev)
            for row_i, seq in enumerate(batch_seqs):
                L = len(seq)
                input_ids[row_i, :L] = torch.tensor(seq, dtype=torch.long, device=in_dev)
                attn_mask[row_i, :L] = 1
                last_pos[row_i] = L - 1

            hook_out.clear()
            hook_out.set_positions(last_pos)
            if hook_pre is not None:
                hook_pre.clear()
                hook_pre.set_positions(last_pos)

            fwd_kwargs: dict[str, Any] = {"input_ids": input_ids}
            if accepts_attn_mask:
                fwd_kwargs["attention_mask"] = attn_mask
            if accepts_use_cache:
                fwd_kwargs["use_cache"] = False

            out = model(**fwd_kwargs)
            for li in unique_layers:
                out_chunks[li].append(hook_out.captured[li])
            if hook_pre is not None:
                for li in axis1_layers:
                    pre_chunks[li].append(hook_pre.captured[li])

            if capture_output_probs:
                logits = out.logits if hasattr(out, "logits") else out[0]
                b_idx = torch.arange(bsz, device=logits.device)
                last_logits = logits[b_idx, last_pos.to(logits.device)].float()
                log_probs = F.log_softmax(last_logits, dim=-1)
                probs = log_probs.exp()
                ent = -(probs * log_probs).sum(dim=-1)
                k_eff = min(int(topk_surface), int(probs.shape[-1]))
                top_vals, top_ids = torch.topk(probs, k=k_eff, dim=-1)

                top_vals_cpu = top_vals.cpu().tolist()
                top_ids_cpu = top_ids.cpu().tolist()
                ent_cpu = ent.cpu().tolist()

                assert surface_probs_all is not None
                for row_i in range(bsz):
                    native_top1_ids.append(int(top_ids_cpu[row_i][0]))
                    native_top1_probs.append(float(top_vals_cpu[row_i][0]))
                    native_entropies.append(float(ent_cpu[row_i]))
                    surf: dict[str, float] = {}
                    for tid, pval in zip(top_ids_cpu[row_i], top_vals_cpu[row_i]):
                        tok_str = (
                            tokenizer.decode([int(tid)])
                            if hasattr(tokenizer, "decode")
                            else str(int(tid))
                        )
                        surf[tok_str] = surf.get(tok_str, 0.0) + float(pval)
                    surface_probs_all.append(surf)
    finally:
        if hook_pre is not None:
            hook_pre.remove()
        hook_out.remove()

    layer_stacked_out = {li: torch.cat(chunks, dim=0) for li, chunks in out_chunks.items()}
    states_out: dict[str, torch.Tensor] = {}
    for dk, li in layer_map.items():
        t = layer_stacked_out[li]
        assert_no_nan_inf(t, f"captured_out_{dk}")
        states_out[dk] = t

    states_pre: dict[str, torch.Tensor] | None = None
    if hook_pre is not None:
        layer_stacked_pre = {li: torch.cat(chunks, dim=0) for li, chunks in pre_chunks.items()}
        states_pre = {}
        for frac in AXIS1_DEPTH_FRACS:
            dk = depth_key(frac)
            if dk in layer_map:
                t = layer_stacked_pre[layer_map[dk]]
                assert_no_nan_inf(t, f"captured_pre_mlp_{dk}")
                states_pre[dk] = t

    tok_audit: dict[str, Any] = {
        "add_special_tokens": bool(add_special_tokens),
        "n_prompts": int(len(prompts)),
        "mean_tok_len": float(np.mean(tok_lens)),
        "min_tok_len": int(min(tok_lens)),
        "max_tok_len": int(max(tok_lens)),
        "unique_first_tok_ids": int(len(set(first_tok_ids))),
        "unique_last_tok_ids": int(len(set(last_tok_ids))),
        "unique_last_tok_frac": float(len(set(last_tok_ids)) / max(1, len(last_tok_ids))),
        "first_token_ids": first_tok_ids,
        "last_token_ids": last_tok_ids,
    }
    if capture_output_probs:
        tok_audit["native_stats"] = {
            "top1_ids": native_top1_ids,
            "top1_probs": native_top1_probs,
            "entropies": native_entropies,
        }
    return states_out, states_pre, surface_probs_all, tok_audit


def extract_model_cache_from_loaded(
    model: nn.Module,
    tokenizer: Any,
    spec: ModelSpec,
    anchors: Sequence[str],
    batteries: Mapping[str, Sequence[str]],
    cache_fingerprint: Mapping[str, Any],
    *,
    cache_dir: Path,
    batch_size: int = 32,
    add_special_tokens: bool = False,
    topk_surface: int = DEFAULT_TOPK_SURFACE,
    save_lm_head: bool = True,
) -> tuple[Path, Path | None]:
    """Extract and atomically cache dual-site (`pre_mlp` + `layer_output`) activations, weights & probs."""
    t0 = time.perf_counter()
    adapter = inspect_model(model, warn_on_post_norm=False)
    layer_map = resolve_depth_layer_map(adapter.n_layers, AXIS1_DEPTH_FRACS)

    # 1. Universal Neutral Anchors (captures BOTH `layer_output` AND exact `pre_mlp` h_mid in ONE pass!)
    anchor_out, anchor_pre_mlp, _, anchor_tok_audit = _extract_batched_states_and_probs(
        model,
        adapter,
        tokenizer,
        anchors,
        layer_map,
        batch_size=batch_size,
        add_special_tokens=add_special_tokens,
        capture_pre_mlp=True,
        capture_output_probs=False,
    )
    assert anchor_pre_mlp is not None

    # 2. 3 Diagnostic Batteries (activations + cross-tokenizer top-K surface probs + tokenization audit)
    battery_states: dict[str, dict[str, torch.Tensor]] = {}
    battery_surface_probs: dict[str, list[dict[str, float]]] = {}
    battery_tok_audits: dict[str, dict[str, Any]] = {}
    for b_name in BATTERY_NAMES:
        b_states, _, b_probs, b_audit = _extract_batched_states_and_probs(
            model,
            adapter,
            tokenizer,
            batteries[b_name],
            layer_map,
            batch_size=batch_size,
            add_special_tokens=add_special_tokens,
            capture_pre_mlp=False,
            capture_output_probs=True,
            topk_surface=topk_surface,
        )
        assert b_probs is not None
        battery_states[b_name] = b_states
        battery_surface_probs[b_name] = b_probs
        battery_tok_audits[b_name] = b_audit

    # 3. RMSNorm-folded W_gate and W_down at the 4 Axis-1 depths (fp16 on disk)
    w_gate_folded: dict[str, torch.Tensor] = {}
    w_down_cols: dict[str, torch.Tensor] = {}
    for frac in AXIS1_DEPTH_FRACS:
        dk = depth_key(frac)
        li = layer_map[dk]
        mlp_w = adapter.extract_dense_mlp_weights_fp32(li)
        w_g_f = mlp_w["W_gate"] * mlp_w["norm_weight"].unsqueeze(0)
        w_dn = mlp_w["W_down"]
        assert_no_nan_inf(w_g_f, f"{spec.key}.{dk}.W_gate_folded")
        assert_no_nan_inf(w_dn, f"{spec.key}.{dk}.W_down")
        w_gate_folded[dk] = w_g_f.cpu().to(torch.float16)
        w_down_cols[dk] = w_dn.cpu().to(torch.float16)

    # 4. Final norm & lm_head for exact full-vocabulary Cross-Family Causal Next-Token Transfer
    if adapter.final_norm is not None:
        fn_w, fn_eps, _ = get_effective_rmsnorm_weight_fp32(adapter.final_norm)
        fn_w_cpu = fn_w.cpu().to(torch.float32)
    else:
        fn_w_cpu = torch.ones(adapter.d_model, dtype=torch.float32)
        fn_eps = 1e-6

    fp_dict = dict(cache_fingerprint)
    cache_dir.mkdir(parents=True, exist_ok=True)
    main_path = cache_dir / f"{spec.key}.pt"
    lmhead_path: Path | None = None
    if save_lm_head and adapter.lm_head is not None and hasattr(adapter.lm_head, "weight"):
        lmhead_path = cache_dir / f"{spec.key}_lmhead.pt"
        lm_w = adapter.lm_head.weight.detach().cpu().to(torch.float16)
        lm_b = (
            adapter.lm_head.bias.detach().cpu().to(torch.float32)
            if getattr(adapter.lm_head, "bias", None) is not None
            else None
        )
        tmp_lm = lmhead_path.with_suffix(".pt.tmp")
        torch.save(
            {
                "cache_fingerprint": fp_dict,
                "model_key": spec.key,
                "lm_head_weight": lm_w,
                "lm_head_bias": lm_b,
                "final_norm_weight": fn_w_cpu,
                "final_norm_eps": float(fn_eps),
            },
            tmp_lm,
        )
        tmp_lm.replace(lmhead_path)

    payload = {
        "cache_fingerprint": fp_dict,
        "spec": spec.__dict__,
        "arch": adapter.arch,
        "n_layers": int(adapter.n_layers),
        "d_model": int(adapter.d_model),
        "vocab_size": int(adapter.vocab_size),
        "layer_map": layer_map,
        "anchors": anchor_out,
        "anchors_pre_mlp": anchor_pre_mlp,
        "batteries": battery_states,
        "surface_probs": battery_surface_probs,
        "tokenization_audit": {
            "bos_token_id": getattr(tokenizer, "bos_token_id", None),
            "add_special_tokens": bool(add_special_tokens),
            "anchors": {k: v for k, v in anchor_tok_audit.items() if k not in ("first_token_ids", "last_token_ids")},
            "anchors_first_tok_ids_sample": anchor_tok_audit["first_token_ids"][:16],
            "anchors_last_tok_ids_sample": anchor_tok_audit["last_token_ids"][:16],
            "batteries": {
                bn: {
                    k: v
                    for k, v in ba.items()
                    if k not in ("native_stats",)
                }
                for bn, ba in battery_tok_audits.items()
            },
        },
        "W_gate_folded": w_gate_folded,
        "W_down": w_down_cols,
        "final_norm_weight": fn_w_cpu,
        "final_norm_eps": float(fn_eps),
        "elapsed_sec": float(time.perf_counter() - t0),
    }
    tmp_main = main_path.with_suffix(".pt.tmp")
    torch.save(payload, tmp_main)
    tmp_main.replace(main_path)
    return main_path, lmhead_path


def _cache_is_valid(
    cache_path: Path,
    expected_fingerprint: Mapping[str, Any],
    *,
    require_lm_head: bool = True,
) -> bool:
    if not cache_path.exists():
        return False
    try:
        meta = torch.load(cache_path, map_location="cpu", weights_only=False)
        if dict(meta.get("cache_fingerprint", {})) != dict(expected_fingerprint):
            return False
        if "anchors_pre_mlp" not in meta:
            return False
        if require_lm_head:
            lm_path = cache_path.with_name(f"{cache_path.stem}_lmhead.pt")
            if not lm_path.exists():
                return False
            lm_meta = torch.load(lm_path, map_location="cpu", weights_only=False)
            if dict(lm_meta.get("cache_fingerprint", {})) != dict(expected_fingerprint):
                return False
        return True
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Single-SVD fp64 Procrustes, Reverse Map, Platonic Tail PCA & Linear CKA
# ---------------------------------------------------------------------------


def fit_procrustes_single_svd_fp64(
    Z_A: torch.Tensor,
    Z_B: torch.Tensor,
    *,
    device: torch.device | str = "cpu",
    sv_rel_tol: float = 1e-10,
) -> tuple[ProcrustesMap, torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Single fp64 thin SVD on `--device` (CUDA/CPU) returning `(ProcrustesMap, U_r, S_r, Vh_r, r_eff)`.

    Eliminates duplicate SVD overhead while matching `studies.keygraft.lib.align.fit_procrustes`
    algebra, trace checks, and transpose-margin verification strictly in float64.
    """
    out_dev = torch.device(device)
    svd_dev = _svd_compute_device(out_dev)
    with torch.no_grad():
        za64 = Z_A.detach().to(device=svd_dev, dtype=torch.float64)
        zb64 = Z_B.detach().to(device=svd_dev, dtype=torch.float64)
        if za64.ndim != 2 or zb64.ndim != 2 or za64.shape[0] != zb64.shape[0]:
            raise ValueError(f"Expected matching 2D tensors, got {tuple(za64.shape)} vs {tuple(zb64.shape)}")
        n, d_a = int(za64.shape[0]), int(za64.shape[1])
        d_b = int(zb64.shape[1])

        mu_a64 = za64.mean(dim=0)
        mu_b64 = zb64.mean(dim=0)
        za_c64 = za64 - mu_a64
        zb_c64 = zb64 - mu_b64

        norm_a = float(torch.linalg.norm(za_c64).item())
        norm_b = float(torch.linalg.norm(zb_c64).item())
        if norm_a <= 1e-12 or norm_b <= 1e-12:
            raise ValueError(f"Degenerate activations in Procrustes: ||A||={norm_a}, ||B||={norm_b}")

        cross64 = zb_c64.transpose(0, 1) @ za_c64  # [d_B, d_A], fp64 on GPU/CPU
        d_min = min(d_a, d_b)
        if svd_dev.type == "cuda" and d_min >= 512:
            # Exact fp64 SVD via symmetric eigh on the smaller Gram matrix (~12x faster than
            # cuSOLVER fp64 gesvd on torch 2.15+cu132: 0.78s vs 9.43s at 4096x4096!).
            if d_a <= d_b:
                gram = cross64.transpose(0, 1) @ cross64  # [d_A, d_A]
                evals, evecs = torch.linalg.eigh(gram)
                evals = evals.flip(0)
                V64 = evecs.flip(1)
                s64 = evals.clamp_min(0.0).sqrt()
                s_max = float(s64[0].item()) if s64.numel() > 0 else 0.0
                max_r = min(d_min, n - 1)
                eff_tol = max(float(sv_rel_tol), 1e-6)
                r_num = int((s64[:max_r] > eff_tol * s_max).sum().item()) if s_max > 0.0 else 1
                r_eff = max(1, min(max_r, r_num))
                vh_r64 = V64[:, :r_eff].transpose(0, 1)
                u_r64 = (cross64 @ V64[:, :r_eff]) / s64[:r_eff].clamp_min(1e-30)
            else:
                gram = cross64 @ cross64.transpose(0, 1)  # [d_B, d_B]
                evals, evecs = torch.linalg.eigh(gram)
                evals = evals.flip(0)
                U64 = evecs.flip(1)
                s64 = evals.clamp_min(0.0).sqrt()
                s_max = float(s64[0].item()) if s64.numel() > 0 else 0.0
                max_r = min(d_min, n - 1)
                eff_tol = max(float(sv_rel_tol), 1e-6)
                r_num = int((s64[:max_r] > eff_tol * s_max).sum().item()) if s_max > 0.0 else 1
                r_eff = max(1, min(max_r, r_num))
                u_r64 = U64[:, :r_eff]
                vh_r64 = (u_r64.transpose(0, 1) @ cross64) / s64[:r_eff].clamp_min(1e-30).unsqueeze(1)
            # Orthonormalize computed factor via QR (0.04s) for machine-precision fp64 semi-orthogonality
            if d_a <= d_b:
                u_r64, r_tri = torch.linalg.qr(u_r64, mode="reduced")
                signs = torch.sign(torch.diag(r_tri))
                signs[signs == 0] = 1.0
                u_r64 = u_r64 * signs.unsqueeze(0)
            else:
                v_tmp, r_tri = torch.linalg.qr(vh_r64.transpose(0, 1), mode="reduced")
                signs = torch.sign(torch.diag(r_tri))
                signs[signs == 0] = 1.0
                vh_r64 = (v_tmp * signs.unsqueeze(0)).transpose(0, 1)
        else:
            u64, s64, vh64 = torch.linalg.svd(cross64, full_matrices=False)
            max_r = min(d_min, n - 1)
            s_max = float(s64[0].item()) if s64.numel() > 0 else 0.0
            r_num = int((s64[:max_r] > float(sv_rel_tol) * s_max).sum().item()) if s_max > 0.0 else 1
            r_eff = max(1, min(max_r, r_num))
            u_r64 = u64[:, :r_eff]
            vh_r64 = vh64[:r_eff, :]
        R64 = u_r64 @ vh_r64  # [d_B, d_A], exact partial/full isometry of rank r_eff

        trace_rtr64 = float((R64 * R64).sum().item())
        if abs(trace_rtr64 - float(r_eff)) >= 1e-3:
            raise AssertionError(f"Semi-orth trace check failed: tr(R^T R)={trace_rtr64:.6f} vs {r_eff}")

        s_pk = norm_b / norm_a
        pull_proj64 = zb_c64 @ R64
        push_proj64 = za_c64 @ R64.transpose(0, 1)
        pull_norm = float(torch.linalg.norm(pull_proj64).item())
        push_norm = float(torch.linalg.norm(push_proj64).item())
        s_pull = norm_a / max(pull_norm, 1e-12)
        s_push = norm_b / max(push_norm, 1e-12)

        if d_a == d_b:
            tr_fwd = float((cross64 * R64).sum().item())
            tr_tr = float((cross64 * R64.transpose(0, 1)).sum().item())
            if tr_fwd < tr_tr - 1e-6 * norm_a * norm_b:
                raise AssertionError(
                    f"Procrustes trace optimality failed: tr(M R^T)={tr_fwd:.6f} < tr(M R)={tr_tr:.6f}"
                )
            if r_eff == d_min:
                err_fwd = float(torch.linalg.norm(zb_c64 - s_pk * push_proj64).item())
                err_tr = float(torch.linalg.norm(zb_c64 - s_pk * (za_c64 @ R64)).item())
                if err_fwd > err_tr + 1e-6 * norm_b:
                    raise AssertionError(f"Procrustes transpose check failed: fwd={err_fwd:.6f} > tr={err_tr:.6f}")

        is_full_rank = r_eff == d_min
        semi_err64 = _semi_orth_error(R64) if is_full_rank else float("nan")

        R32 = R64.to(device=out_dev, dtype=torch.float32).contiguous()
        mu_a32 = mu_a64.to(device=out_dev, dtype=torch.float32).contiguous()
        mu_b32 = mu_b64.to(device=out_dev, dtype=torch.float32).contiguous()
        u_r32 = u_r64.to(device=out_dev, dtype=torch.float32).contiguous()
        s_r32 = s64[:r_eff].to(device=out_dev, dtype=torch.float32).contiguous()
        vh_r32 = vh_r64.to(device=out_dev, dtype=torch.float32).contiguous()

        pmap = ProcrustesMap(
            R=R32,
            mu_A=mu_a32,
            mu_B=mu_b32,
            s_pk=float(s_pk),
            s_pull=float(s_pull),
            s_push=float(s_push),
            d_A=d_a,
            d_B=d_b,
            n_train=n,
            rank=int(r_eff),
            kind="procrustes",
            metadata={
                "svd_dtype": "float64",
                "svd_device": str(svd_dev),
                "is_full_rank": bool(is_full_rank),
                "semi_orth_err_fp64": semi_err64,
                "trace_RtR": trace_rtr64,
                "r_eff": int(r_eff),
            },
        )
    return pmap, u_r32, s_r32, vh_r32, int(r_eff)


def reverse_procrustes_map(pmap: ProcrustesMap) -> ProcrustesMap:
    """Exact closed-form reverse Procrustes map `B -> A` (`R_BA = R_AB^T`, ZERO extra SVD!)."""
    return ProcrustesMap(
        R=pmap.R.transpose(0, 1).contiguous(),
        mu_A=pmap.mu_B,
        mu_B=pmap.mu_A,
        s_pk=1.0 / max(float(pmap.s_pk), 1e-12),
        s_pull=float(pmap.s_push),
        s_push=float(pmap.s_pull),
        d_A=int(pmap.d_B),
        d_B=int(pmap.d_A),
        n_train=int(pmap.n_train),
        rank=int(pmap.rank),
        kind=pmap.kind,
        metadata={**dict(pmap.metadata), "reversed": True},
    )


def fit_shuffled_procrustes_single_svd_fp64(
    Z_A: torch.Tensor,
    Z_B: torch.Tensor,
    *,
    seed: int | str | Sequence[Any] = 0,
    device: torch.device | str = "cpu",
) -> ProcrustesMap:
    """Row-deranged Procrustes null fit (`shuffled_r`) via single fp64 SVD on `--device`."""
    n = int(Z_A.shape[0])
    perm = sample_derangement_perm(n, seed=("shuffled_r_null", seed))
    pmap, _, _, _, _ = fit_procrustes_single_svd_fp64(
        Z_A, Z_B.index_select(0, perm.to(Z_B.device)), device=device
    )
    pmap.kind = "shuffled_procrustes"
    return pmap


def compute_linear_cka_fp64(X: torch.Tensor, Y: torch.Tensor, *, device: torch.device | str = "cpu") -> float:
    """Exact centered Linear CKA in fp64 (uses smaller of N x N or d x d Gram)."""
    dev = _svd_compute_device(torch.device(device))
    with torch.no_grad():
        x64 = X.detach().to(device=dev, dtype=torch.float64)
        y64 = Y.detach().to(device=dev, dtype=torch.float64)
        if x64.shape[0] != y64.shape[0]:
            raise ValueError(f"CKA row mismatch: {x64.shape[0]} vs {y64.shape[0]}")
        xc = x64 - x64.mean(dim=0, keepdim=True)
        yc = y64 - y64.mean(dim=0, keepdim=True)
        n, dx = xc.shape
        dy = yc.shape[1]
        if n <= max(dx, dy):
            gx = xc @ xc.transpose(0, 1)
            gy = yc @ yc.transpose(0, 1)
            hsic_xy = float((gx * gy).sum().item())
            hsic_xx = float(torch.linalg.norm(gx).item())
            hsic_yy = float(torch.linalg.norm(gy).item())
        else:
            cross = yc.transpose(0, 1) @ xc
            hsic_xy = float((cross * cross).sum().item())
            hsic_xx = float(torch.linalg.norm(xc.transpose(0, 1) @ xc).item())
            hsic_yy = float(torch.linalg.norm(yc.transpose(0, 1) @ yc).item())
        denom = hsic_xx * hsic_yy
        if denom <= 1e-30:
            return 0.0
        return float(max(0.0, min(1.0, hsic_xy / denom)))


def fit_platonic_pca_basis_fp64(
    Z: torch.Tensor,
    max_k: int,
    *,
    device: torch.device | str = "cpu",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute centered mean `mu` and top-`k_eff` right singular vectors `V_k [d, k_eff]` in fp64."""
    svd_dev = _svd_compute_device(torch.device(device))
    with torch.no_grad():
        z64 = Z.detach().to(device=svd_dev, dtype=torch.float64)
        mu64 = z64.mean(dim=0)
        zc64 = z64 - mu64
        # Eigendecomposition of smaller covariance matrix (d x d) is faster when N > d!
        n, d = zc64.shape
        if n > d:
            cov64 = zc64.transpose(0, 1) @ zc64
            _, eigvecs = torch.linalg.eigh(cov64)
            v_desc = eigvecs.flip(dims=[1])
            k_eff = max(1, min(int(max_k), d - 1))
            v_k = v_desc[:, :k_eff].contiguous()
        else:
            _, _, vh64 = torch.linalg.svd(zc64, full_matrices=False)
            k_eff = max(1, min(int(max_k), int(vh64.shape[0]) - 1, d - 1))
            v_k = vh64[:k_eff, :].transpose(0, 1).contiguous()
        return mu64.cpu(), v_k.cpu()


def project_to_post_platonic_tail(
    H: torch.Tensor,
    mu: torch.Tensor,
    V_k: torch.Tensor,
) -> torch.Tensor:
    """Project centered representations onto orthogonal complement of top-k Platonic PCs (`I - V_k V_k^T`)."""
    with torch.no_grad():
        dev = V_k.device
        hc = H.detach().to(device=dev, dtype=torch.float64) - mu.to(device=dev, dtype=torch.float64)
        proj = (hc @ V_k) @ V_k.transpose(0, 1)
        return hc - proj


# ---------------------------------------------------------------------------
# Axis 1: Exact-Site Chunked GPU fp32 Weight-Matching Spectrum + Null Controls
# ---------------------------------------------------------------------------


@torch.no_grad()
def chunked_max_cosine_spectrum(
    W_query: torch.Tensor,
    W_key: torch.Tensor,
    *,
    device: torch.device | str = "cpu",
    chunk_size: int = 1024,
    threshold: float = AXIS1_FRAC_THRESHOLD,
) -> dict[str, float]:
    """Compute exact chunked fp32 `max_j <norm(W_query[i]), norm(W_key[j])>` spectrum."""
    dev = torch.device(device)
    q = F.normalize(W_query.detach().to(device=dev, dtype=torch.float32), p=2, dim=-1, eps=1e-12)
    k = F.normalize(W_key.detach().to(device=dev, dtype=torch.float32), p=2, dim=-1, eps=1e-12)
    k_t = k.transpose(0, 1).contiguous()

    n_q = int(q.shape[0])
    max_vals = torch.empty(n_q, device=dev, dtype=torch.float32)
    for start in range(0, n_q, chunk_size):
        end = min(n_q, start + chunk_size)
        sims = q[start:end] @ k_t
        max_vals[start:end] = sims.max(dim=-1).values

    vals_np = max_vals.cpu().numpy().astype(np.float64)
    assert_no_nan_inf(vals_np, "max_cosine_spectrum")
    return {
        "median": float(np.median(vals_np)),
        "mean": float(np.mean(vals_np)),
        "p90": float(np.quantile(vals_np, 0.90)),
        "p99": float(np.quantile(vals_np, 0.99)),
        "frac_gt_035": float(np.mean(vals_np > float(threshold))),
    }


def _avg_spectra(s1: Mapping[str, float], s2: Mapping[str, float]) -> dict[str, float]:
    return {k: 0.5 * (float(s1[k]) + float(s2[k])) for k in s1}


@torch.no_grad()
def compute_axis1_layer_metrics(
    W_gate_A: torch.Tensor,
    W_gate_B: torch.Tensor,
    W_down_A: torch.Tensor,
    W_down_B: torch.Tensor,
    R_pre_mlp: torch.Tensor,
    U_r_pre: torch.Tensor,
    Vh_r_pre: torch.Tensor,
    R_layer_out: torch.Tensor,
    U_r_out: torch.Tensor,
    Vh_r_out: torch.Tensor,
    *,
    R_haar_null: torch.Tensor | None = None,
    R_shuffled_null: torch.Tensor | None = None,
    device: torch.device | str = "cpu",
    chunk_size: int = 1024,
) -> dict[str, Any]:
    """Compute exact-site Axis-1 Plato-DNA spectra + raw & Haar/shuffled_r null baselines.

    - `W_gate_*` (with folded pre-MLP RMSNorm `gamma`) is aligned via exact `R_pre_mlp` (`h_mid` site!).
    - `W_down_*` columns are aligned via exact `R_layer_out` (`layer_output` write site!).
    - Includes explicit Haar-random orthogonal null (`null_haar`) AND row-shuffled Procrustes
      null (`null_shuffled_r`) to measure exact excess over random geometry!
    """
    dev = torch.device(device)
    wg_a = W_gate_A.detach().to(device=dev, dtype=torch.float32)
    wg_b = W_gate_B.detach().to(device=dev, dtype=torch.float32)
    wd_a = W_down_A.detach().to(device=dev, dtype=torch.float32).transpose(0, 1).contiguous()
    wd_b = W_down_B.detach().to(device=dev, dtype=torch.float32).transpose(0, 1).contiguous()

    r_pre = R_pre_mlp.detach().to(device=dev, dtype=torch.float32)
    u_pre = U_r_pre.detach().to(device=dev, dtype=torch.float32)
    v_pre = Vh_r_pre.detach().to(device=dev, dtype=torch.float32).transpose(0, 1).contiguous()

    r_out = R_layer_out.detach().to(device=dev, dtype=torch.float32)
    u_out = U_r_out.detach().to(device=dev, dtype=torch.float32)
    v_out = Vh_r_out.detach().to(device=dev, dtype=torch.float32).transpose(0, 1).contiguous()

    # 1. Exact pre-MLP h_mid R-aligned W_gate
    wg_a_to_b = chunked_max_cosine_spectrum(wg_a @ r_pre.transpose(0, 1), wg_b, device=dev, chunk_size=chunk_size)
    wg_b_to_a = chunked_max_cosine_spectrum(wg_b @ r_pre, wg_a, device=dev, chunk_size=chunk_size)
    wg_sym = _avg_spectra(wg_a_to_b, wg_b_to_a)

    # 2. Active-subspace W_gate (exact 1.000 under (Q, Pi, D) even when N < d)
    wg_sub_ab = chunked_max_cosine_spectrum(wg_a @ v_pre, wg_b @ u_pre, device=dev, chunk_size=chunk_size)
    wg_sub_ba = chunked_max_cosine_spectrum(wg_b @ u_pre, wg_a @ v_pre, device=dev, chunk_size=chunk_size)
    wg_sub_sym = _avg_spectra(wg_sub_ab, wg_sub_ba)

    # 3. Exact layer_output R-aligned W_down columns
    wd_a_to_b = chunked_max_cosine_spectrum(wd_a @ r_out.transpose(0, 1), wd_b, device=dev, chunk_size=chunk_size)
    wd_b_to_a = chunked_max_cosine_spectrum(wd_b @ r_out, wd_a, device=dev, chunk_size=chunk_size)
    wd_sym = _avg_spectra(wd_a_to_b, wd_b_to_a)

    # 4. Active-subspace W_down columns
    wd_sub_ab = chunked_max_cosine_spectrum(wd_a @ v_out, wd_b @ u_out, device=dev, chunk_size=chunk_size)
    wd_sub_ba = chunked_max_cosine_spectrum(wd_b @ u_out, wd_a @ v_out, device=dev, chunk_size=chunk_size)
    wd_sub_sym = _avg_spectra(wd_sub_ab, wd_sub_ba)

    # 5. Haar-random orthogonal null
    if R_haar_null is None:
        r_haar = sample_haar_semi_orthogonal_fp32(
            int(r_pre.shape[0]), int(r_pre.shape[1]), seed=("axis1_haar", int(wg_a.shape[0]), int(wg_b.shape[0])), device=dev
        )
    else:
        r_haar = R_haar_null.detach().to(device=dev, dtype=torch.float32)
    null_haar_wg = _avg_spectra(
        chunked_max_cosine_spectrum(wg_a @ r_haar.transpose(0, 1), wg_b, device=dev, chunk_size=chunk_size),
        chunked_max_cosine_spectrum(wg_b @ r_haar, wg_a, device=dev, chunk_size=chunk_size),
    )
    null_haar_wd = _avg_spectra(
        chunked_max_cosine_spectrum(wd_a @ r_haar.transpose(0, 1), wd_b, device=dev, chunk_size=chunk_size),
        chunked_max_cosine_spectrum(wd_b @ r_haar, wd_a, device=dev, chunk_size=chunk_size),
    )

    # 6. Row-shuffled Procrustes (`shuffled_r`) null
    null_shuf_wg: dict[str, float] | None = None
    null_shuf_wd: dict[str, float] | None = None
    if R_shuffled_null is not None:
        r_sh = R_shuffled_null.detach().to(device=dev, dtype=torch.float32)
        null_shuf_wg = _avg_spectra(
            chunked_max_cosine_spectrum(wg_a @ r_sh.transpose(0, 1), wg_b, device=dev, chunk_size=chunk_size),
            chunked_max_cosine_spectrum(wg_b @ r_sh, wg_a, device=dev, chunk_size=chunk_size),
        )
        null_shuf_wd = _avg_spectra(
            chunked_max_cosine_spectrum(wd_a @ r_sh.transpose(0, 1), wd_b, device=dev, chunk_size=chunk_size),
            chunked_max_cosine_spectrum(wd_b @ r_sh, wd_a, device=dev, chunk_size=chunk_size),
        )

    # 7. Raw unaligned baselines (only meaningful when d_model_A == d_model_B)
    raw_dim_matched = int(wg_a.shape[1]) == int(wg_b.shape[1])
    if raw_dim_matched:
        raw_wg_sym = _avg_spectra(
            chunked_max_cosine_spectrum(wg_a, wg_b, device=dev, chunk_size=chunk_size),
            chunked_max_cosine_spectrum(wg_b, wg_a, device=dev, chunk_size=chunk_size),
        )
        raw_wd_sym = _avg_spectra(
            chunked_max_cosine_spectrum(wd_a, wd_b, device=dev, chunk_size=chunk_size),
            chunked_max_cosine_spectrum(wd_b, wd_a, device=dev, chunk_size=chunk_size),
        )
        if int(wg_a.shape[0]) == int(wg_b.shape[0]):
            raw_wg_direct = float(F.cosine_similarity(wg_a, wg_b, dim=-1).mean().item())
            raw_wd_direct = float(F.cosine_similarity(wd_a, wd_b, dim=-1).mean().item())
        else:
            raw_wg_direct = 0.0
            raw_wd_direct = 0.0
    else:
        zero_spec = {"median": 0.0, "mean": 0.0, "p90": 0.0, "p99": 0.0, "frac_gt_035": 0.0}
        raw_wg_sym = dict(zero_spec)
        raw_wd_sym = dict(zero_spec)
        raw_wg_direct = 0.0
        raw_wd_direct = 0.0

    return {
        "wgate_site": "pre_mlp",
        "wdown_site": "layer_output",
        "wgate_r_aligned": wg_sym,
        "wgate_r_aligned_ab": wg_a_to_b,
        "wgate_r_aligned_ba": wg_b_to_a,
        "wgate_subspace": wg_sub_sym,
        "wdown_r_aligned": wd_sym,
        "wdown_r_aligned_ab": wd_a_to_b,
        "wdown_r_aligned_ba": wd_b_to_a,
        "wdown_subspace": wd_sub_sym,
        "null_haar_wgate": null_haar_wg,
        "null_haar_wdown": null_haar_wd,
        "null_shuffled_r_wgate": null_shuf_wg,
        "null_shuffled_r_wdown": null_shuf_wd,
        "wgate_excess_over_haar_null": float(wg_sym["median"] - null_haar_wg["median"]),
        "wdown_excess_over_haar_null": float(wd_sym["median"] - null_haar_wd["median"]),
        "raw_dim_matched": bool(raw_dim_matched),
        "raw_wgate_max_cos": raw_wg_sym,
        "raw_wdown_max_cos": raw_wd_sym,
        "raw_wgate_direct_cos": float(raw_wg_direct),
        "raw_wdown_direct_cos": float(raw_wd_direct),
    }


# ---------------------------------------------------------------------------
# Axis 2: Directed (Canonical Llama->Qwen) + Symmetrized Excess Geometry
# ---------------------------------------------------------------------------


def bootstrap_mean_ci(
    vals: np.ndarray,
    *,
    n_boot: int = DEFAULT_N_BOOT,
    seed: int | str | Sequence[Any] = 0,
    alpha: float = 0.05,
) -> dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(f"Expected non-empty 1D array, got shape {arr.shape}")
    assert_no_nan_inf(arr, "bootstrap_mean_ci")
    n = arr.size
    seed_int = sha256_seed("plato_dna_boot_1d", seed, n, n_boot)
    rng = np.random.default_rng(seed_int)
    idx = rng.integers(0, n, size=(int(n_boot), n))
    boot_means = arr[idx].mean(axis=1)
    return {
        "mean": float(arr.mean()),
        "se": float(boot_means.std(ddof=1)),
        "ci_low": float(np.quantile(boot_means, alpha / 2.0)),
        "ci_high": float(np.quantile(boot_means, 1.0 - alpha / 2.0)),
        "n": int(n),
    }


def bootstrap_paired_diff_ci(
    target_vals: np.ndarray,
    ctrl_vals: np.ndarray,
    *,
    n_boot: int = DEFAULT_N_BOOT,
    seed: int | str | Sequence[Any] = 0,
    alpha: float = 0.05,
) -> dict[str, float]:
    a = np.asarray(target_vals, dtype=np.float64)
    b = np.asarray(ctrl_vals, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 1 or a.size == 0:
        raise ValueError(f"Paired arrays must have equal non-empty 1D shape, got {a.shape} vs {b.shape}")
    diff = a - b
    assert_no_nan_inf(diff, "bootstrap_paired_diff")
    n = diff.size
    seed_int = sha256_seed("plato_dna_boot_paired", seed, n, n_boot)
    rng = np.random.default_rng(seed_int)
    idx = rng.integers(0, n, size=(int(n_boot), n))
    boot_d = diff[idx].mean(axis=1)
    p_lo = float((np.sum(boot_d <= 0.0) + 1.0) / (float(n_boot) + 1.0))
    p_hi = float((np.sum(boot_d >= 0.0) + 1.0) / (float(n_boot) + 1.0))
    p_two = float(min(1.0, 2.0 * min(p_lo, p_hi)))
    return {
        "target_mean": float(a.mean()),
        "ctrl_mean": float(b.mean()),
        "delta": float(diff.mean()),
        "se": float(boot_d.std(ddof=1)),
        "ci_low": float(np.quantile(boot_d, alpha / 2.0)),
        "ci_high": float(np.quantile(boot_d, 1.0 - alpha / 2.0)),
        "p_value": p_two,
        "n": int(n),
    }


def bootstrap_excess_did_ci(
    target_probe: np.ndarray,
    target_ctrl_bat: np.ndarray,
    base_probe: np.ndarray,
    base_ctrl_bat: np.ndarray,
    *,
    n_boot: int = DEFAULT_N_BOOT,
    seed: int | str | Sequence[Any] = 0,
    alpha: float = 0.05,
) -> dict[str, float]:
    dp = np.asarray(target_probe, dtype=np.float64) - np.asarray(base_probe, dtype=np.float64)
    df = np.asarray(target_ctrl_bat, dtype=np.float64) - np.asarray(base_ctrl_bat, dtype=np.float64)
    assert_no_nan_inf(dp, "did_probe_diff")
    assert_no_nan_inf(df, "did_factual_diff")
    n_p, n_f = dp.size, df.size
    seed_int = sha256_seed("plato_dna_boot_did", seed, n_p, n_f, n_boot)
    rng = np.random.default_rng(seed_int)
    idx_p = rng.integers(0, n_p, size=(int(n_boot), n_p))
    idx_f = rng.integers(0, n_f, size=(int(n_boot), n_f))
    boot_did = dp[idx_p].mean(axis=1) - df[idx_f].mean(axis=1)
    est = float(dp.mean() - df.mean())
    p_lo = float((np.sum(boot_did <= 0.0) + 1.0) / (float(n_boot) + 1.0))
    p_hi = float((np.sum(boot_did >= 0.0) + 1.0) / (float(n_boot) + 1.0))
    p_two = float(min(1.0, 2.0 * min(p_lo, p_hi)))
    return {
        "target_excess": float(np.mean(target_probe) - np.mean(target_ctrl_bat)),
        "ctrl_excess": float(np.mean(base_probe) - np.mean(base_ctrl_bat)),
        "did_delta": est,
        "se": float(boot_did.std(ddof=1)),
        "ci_low": float(np.quantile(boot_did, alpha / 2.0)),
        "ci_high": float(np.quantile(boot_did, 1.0 - alpha / 2.0)),
        "p_value": p_two,
        "n_probe": int(n_p),
        "n_factual": int(n_f),
    }


def _compute_directed_axis2_vectors(
    H_src: torch.Tensor,
    H_dst: torch.Tensor,
    pmap: ProcrustesMap,
    mu_src64: torch.Tensor,
    V_src_max: torch.Tensor,
    mu_dst64: torch.Tensor,
    V_dst_max: torch.Tensor,
    *,
    tail_ks: Sequence[int] = DEFAULT_TAIL_KS,
) -> dict[str, Any]:
    with torch.no_grad():
        hs64 = H_src.detach().to(dtype=torch.float64)
        hd64 = H_dst.detach().to(dtype=torch.float64)
        mu_s = pmap.mu_A.detach().to(device=hs64.device, dtype=torch.float64)
        mu_d = pmap.mu_B.detach().to(device=hd64.device, dtype=torch.float64)
        R64 = pmap.R.detach().to(device=hs64.device, dtype=torch.float64)
        s_pk = float(pmap.s_pk)

        hs_c = hs64 - mu_s
        hd_c = hd64 - mu_d
        pred_d_c = s_pk * (hs_c @ R64.transpose(0, 1))

        cos_vec = F.cosine_similarity(pred_d_c, hd_c, dim=-1).cpu().numpy().astype(np.float64)
        err_num = torch.linalg.norm(hd_c - pred_d_c, dim=-1)
        err_den = torch.linalg.norm(hd_c, dim=-1).clamp_min(1e-12)
        norm_err_score_vec = (1.0 - err_num / err_den).cpu().numpy().astype(np.float64)
        frob_norm_err_score = float(
            (1.0 - torch.linalg.norm(hd_c - pred_d_c) / torch.linalg.norm(hd_c).clamp_min(1e-12)).item()
        )

        tail_cos_vecs: dict[str, np.ndarray] = {}
        tail_cka: dict[str, float] = {}
        tail_k_eff_map: dict[str, int] = {}
        max_avail = min(int(V_src_max.shape[1]), int(V_dst_max.shape[1]))
        for k_req in tail_ks:
            k_eff = max(1, min(int(k_req), max_avail))
            vs_k = V_src_max[:, :k_eff].to(device=hs64.device, dtype=torch.float64)
            vd_k = V_dst_max[:, :k_eff].to(device=hd64.device, dtype=torch.float64)

            hs_tail = project_to_post_platonic_tail(hs64, mu_src64, vs_k)
            hd_tail = project_to_post_platonic_tail(hd64, mu_dst64, vd_k)
            pred_tail_raw = hs_tail @ R64.transpose(0, 1)
            pred_tail = pred_tail_raw - (pred_tail_raw @ vd_k) @ vd_k.transpose(0, 1)

            c_tail = F.cosine_similarity(pred_tail, hd_tail, dim=-1, eps=1e-12).cpu().numpy().astype(np.float64)
            key = f"k{int(k_req)}"
            tail_cos_vecs[key] = c_tail
            tail_cka[key] = compute_linear_cka_fp64(hs_tail, hd_tail)
            tail_k_eff_map[key] = int(k_eff)

    return {
        "cos_vec": cos_vec,
        "norm_err_score_vec": norm_err_score_vec,
        "frob_norm_err_score": frob_norm_err_score,
        "tail_cos_vecs": tail_cos_vecs,
        "tail_cka": tail_cka,
        "tail_k_eff": tail_k_eff_map,
    }


def compute_axis2_battery_vectors(
    H_A: torch.Tensor,
    H_B: torch.Tensor,
    pmap_ab: ProcrustesMap,
    mu_A64: torch.Tensor,
    V_A_max: torch.Tensor,
    mu_B64: torch.Tensor,
    V_B_max: torch.Tensor,
    *,
    tail_ks: Sequence[int] = DEFAULT_TAIL_KS,
) -> dict[str, Any]:
    """Compute canonical `A -> B` (strictly `Llama -> Qwen`), reverse `B -> A`, AND symmetrized `0.5*(AB+BA)`."""
    ev_ab = _compute_directed_axis2_vectors(
        H_A, H_B, pmap_ab, mu_A64, V_A_max, mu_B64, V_B_max, tail_ks=tail_ks
    )
    pmap_ba = reverse_procrustes_map(pmap_ab)
    ev_ba = _compute_directed_axis2_vectors(
        H_B, H_A, pmap_ba, mu_B64, V_B_max, mu_A64, V_A_max, tail_ks=tail_ks
    )
    cka_full = compute_linear_cka_fp64(H_A, H_B)
    sym_tail_vecs = {
        tk: 0.5 * (ev_ab["tail_cos_vecs"][tk] + ev_ba["tail_cos_vecs"][tk])
        for tk in ev_ab["tail_cos_vecs"]
    }
    return {
        # Canonical A -> B (guaranteed Llama -> Qwen for all Llama-Qwen pairs!)
        "cos_vec": ev_ab["cos_vec"],
        "norm_err_score_vec": ev_ab["norm_err_score_vec"],
        "frob_norm_err_score": ev_ab["frob_norm_err_score"],
        "tail_cos_vecs": ev_ab["tail_cos_vecs"],
        # Reverse B -> A
        "cos_vec_ba": ev_ba["cos_vec"],
        "norm_err_score_vec_ba": ev_ba["norm_err_score_vec"],
        "tail_cos_vecs_ba": ev_ba["tail_cos_vecs"],
        # Exact order-invariant Symmetrized 0.5 * (A->B + B->A)
        "cos_vec_sym": 0.5 * (ev_ab["cos_vec"] + ev_ba["cos_vec"]),
        "norm_err_score_vec_sym": 0.5 * (ev_ab["norm_err_score_vec"] + ev_ba["norm_err_score_vec"]),
        "frob_norm_err_score_sym": 0.5 * (ev_ab["frob_norm_err_score"] + ev_ba["frob_norm_err_score"]),
        "tail_cos_vecs_sym": sym_tail_vecs,
        "cka_full": float(cka_full),
        "tail_cka": ev_ab["tail_cka"],
        "tail_k_eff": ev_ab["tail_k_eff"],
    }


def compute_cross_tokenizer_output_divergence(
    probs_a_list: Sequence[Mapping[str, float]],
    probs_b_list: Sequence[Mapping[str, float]],
    *,
    eps: float = 1e-8,
) -> dict[str, np.ndarray]:
    """Cross-tokenizer Black-Box Output JS/KL Divergence over union of top-K decoded surface strings."""
    if len(probs_a_list) != len(probs_b_list):
        raise ValueError(f"Length mismatch: {len(probs_a_list)} vs {len(probs_b_list)}")
    n = len(probs_a_list)
    jsd_arr = np.empty(n, dtype=np.float64)
    js_sim_arr = np.empty(n, dtype=np.float64)
    sym_kl_arr = np.empty(n, dtype=np.float64)
    top1_agree_arr = np.empty(n, dtype=np.float64)
    top5_jaccard_arr = np.empty(n, dtype=np.float64)
    ln2 = math.log(2.0)

    for i, (pa_map, pb_map) in enumerate(zip(probs_a_list, probs_b_list)):
        top1_a = max(pa_map.items(), key=lambda kv: kv[1])[0] if pa_map else ""
        top1_b = max(pb_map.items(), key=lambda kv: kv[1])[0] if pb_map else ""
        top1_agree_arr[i] = 1.0 if (top1_a == top1_b and top1_a != "") else 0.0

        top5_a = {k for k, _ in sorted(pa_map.items(), key=lambda kv: -kv[1])[:5]}
        top5_b = {k for k, _ in sorted(pb_map.items(), key=lambda kv: -kv[1])[:5]}
        union5 = top5_a | top5_b
        top5_jaccard_arr[i] = float(len(top5_a & top5_b) / len(union5)) if union5 else 0.0

        keys = list(set(pa_map.keys()) | set(pb_map.keys()))
        rem_a = max(0.0, 1.0 - sum(pa_map.values()))
        rem_b = max(0.0, 1.0 - sum(pb_map.values()))

        p = np.array([pa_map.get(k, 0.0) for k in keys] + [rem_a], dtype=np.float64) + eps
        q = np.array([pb_map.get(k, 0.0) for k in keys] + [rem_b], dtype=np.float64) + eps
        p /= p.sum()
        q /= q.sum()
        m = 0.5 * (p + q)

        kl_pm = float(np.sum(p * np.log(p / m)))
        kl_qm = float(np.sum(q * np.log(q / m)))
        jsd = max(0.0, 0.5 * (kl_pm + kl_qm))
        kl_pq = float(np.sum(p * np.log(p / q)))
        kl_qp = float(np.sum(q * np.log(q / p)))

        jsd_arr[i] = jsd
        js_sim_arr[i] = max(0.0, min(1.0, 1.0 - jsd / ln2))
        sym_kl_arr[i] = max(0.0, 0.5 * (kl_pq + kl_qp))

    return {
        "output_jsd": jsd_arr,
        "output_js_sim": js_sim_arr,
        "output_sym_kl": sym_kl_arr,
        "output_top1_agree": top1_agree_arr,
        "output_top5_jaccard": top5_jaccard_arr,
    }


@torch.no_grad()
def compute_causal_next_token_transfer_for_recipient(
    recipient_key: str,
    recipient_lmhead_payload: Mapping[str, Any],
    recipient_cache: Mapping[str, Any],
    donor_caches: Mapping[str, Mapping[str, Any]],
    *,
    final_pmaps: Mapping[tuple[str, str], ProcrustesMap] | None = None,
    device: torch.device | str = "cpu",
    batch_size: int = 64,
) -> dict[str, dict[str, dict[str, np.ndarray]]]:
    """Exact full-vocabulary Causal Next-Token Transfer (`h_A^(final) -> R -> RMSNorm_B -> lm_head_B`)."""
    dev = torch.device(device)
    lm_w = recipient_lmhead_payload["lm_head_weight"].to(device=dev, dtype=torch.float32)
    lm_b = recipient_lmhead_payload.get("lm_head_bias")
    if lm_b is not None:
        lm_b = lm_b.to(device=dev, dtype=torch.float32)
    fn_w = recipient_lmhead_payload["final_norm_weight"].to(device=dev, dtype=torch.float32)
    fn_eps = float(recipient_lmhead_payload["final_norm_eps"])

    def _project_to_logits(h_final: torch.Tensor) -> torch.Tensor:
        out_chunks: list[torch.Tensor] = []
        for s in range(0, int(h_final.shape[0]), batch_size):
            hc = h_final[s : s + batch_size].to(device=dev, dtype=torch.float32)
            hn = apply_rmsnorm_fp32(hc, fn_w, fn_eps)
            lg = F.linear(hn, lm_w, lm_b)
            out_chunks.append(lg)
        return torch.cat(out_chunks, dim=0)

    native_by_bat: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    for b_name in BATTERY_NAMES:
        h_b = recipient_cache["batteries"][b_name]["final"]
        lg_b = _project_to_logits(h_b)
        log_pb = F.log_softmax(lg_b, dim=-1)
        pb = log_pb.exp()
        top1_b = lg_b.argmax(dim=-1)
        native_by_bat[b_name] = (pb, log_pb, top1_b)

    anchors_b = recipient_cache["anchors"]["final"]
    results: dict[str, dict[str, dict[str, np.ndarray]]] = {}

    for donor_key, donor_cache in donor_caches.items():
        if donor_key == recipient_key:
            continue
        if final_pmaps is not None and (donor_key, recipient_key) in final_pmaps:
            pmap_final = final_pmaps[(donor_key, recipient_key)].to(dev)
        elif final_pmaps is not None and (recipient_key, donor_key) in final_pmaps:
            pmap_final = reverse_procrustes_map(final_pmaps[(recipient_key, donor_key)]).to(dev)
        else:
            anchors_a = donor_cache["anchors"]["final"]
            pmap_final, _, _, _, _ = fit_procrustes_single_svd_fp64(anchors_a, anchors_b, device=dev)

        bat_res: dict[str, dict[str, np.ndarray]] = {}
        for b_name in BATTERY_NAMES:
            h_a = donor_cache["batteries"][b_name]["final"].to(device=dev, dtype=torch.float32)
            h_hat_b = map_key(h_a, pmap_final, mode="pk")
            lg_ab = _project_to_logits(h_hat_b)
            log_p_ab = F.log_softmax(lg_ab, dim=-1)
            p_ab = log_p_ab.exp()

            pb, log_pb, top1_b = native_by_bat[b_name]
            kl_vec = (pb * (log_pb - log_p_ab)).sum(dim=-1).clamp_min(0.0).cpu().numpy().astype(np.float64)
            top1_agree = (lg_ab.argmax(dim=-1) == top1_b).float().cpu().numpy().astype(np.float64)
            top1_mass = (
                p_ab.gather(dim=-1, index=top1_b.unsqueeze(-1)).squeeze(-1).cpu().numpy().astype(np.float64)
            )
            bat_res[b_name] = {
                "causal_kl": kl_vec,
                "causal_top1_agree": top1_agree,
                "causal_top1_prob_mass": top1_mass,
            }
        results[donor_key] = bat_res

    del lm_w, native_by_bat
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return results


def compute_plaquette_holonomy(
    plaquette_keys: tuple[str, str, str, str],
    caches: Mapping[str, Mapping[str, Any]],
    depth_k: str,
    *,
    precomputed_edges: Mapping[tuple[str, str], tuple[torch.Tensor, int]] | None = None,
    pca_basis_k0: tuple[torch.Tensor, torch.Tensor] | None = None,
    tail_ks: Sequence[int] = DEFAULT_TAIL_KS,
    n_boot: int = DEFAULT_N_BOOT,
) -> dict[str, Any]:
    """Compute gauge-invariant 4-Edge Plaquette Holonomy for loop `A0 -> B0 -> B1 -> A1 -> A0`."""
    k0, k1, k2, k3 = plaquette_keys

    def _get_edge_R(u: str, v: str) -> tuple[torch.Tensor, int]:
        if precomputed_edges is not None:
            if (u, v) in precomputed_edges:
                r_mat, r_eff = precomputed_edges[(u, v)]
                return r_mat.to(torch.float64), int(r_eff)
            if (v, u) in precomputed_edges:
                r_mat, r_eff = precomputed_edges[(v, u)]
                return r_mat.transpose(0, 1).contiguous().to(torch.float64), int(r_eff)
        pm, _, _, _, r_eff = fit_procrustes_single_svd_fp64(
            caches[u]["anchors"][depth_k], caches[v]["anchors"][depth_k], device="cpu"
        )
        return pm.R.to(torch.float64), int(r_eff)

    R01, r01 = _get_edge_R(k0, k1)
    R12, r12 = _get_edge_R(k1, k2)
    R23, r23 = _get_edge_R(k2, k3)
    R30, r30 = _get_edge_R(k3, k0)

    H_sq = R30 @ R23 @ R12 @ R01
    r_loop = float(min(r01, r12, r23, r30))
    trace_h = float(torch.trace(H_sq).item())
    spectral_fidelity = trace_h / max(1.0, r_loop)
    if pca_basis_k0 is not None:
        mu0, v0_all = pca_basis_k0
    else:
        mu0, v0_all = fit_platonic_pca_basis_fp64(
            caches[k0]["anchors"][depth_k], max_k=max(tail_ks), device="cpu"
        )
    sv_h = torch.linalg.svdvals(H_sq)
    sv_active = sv_h[: int(r_loop)]
    holonomy_op_defect = float(
        torch.linalg.norm(H_sq - H_sq.transpose(0, 1)).item() / (2.0 * math.sqrt(max(1.0, r_loop)))
    )

    battery_metrics: dict[str, Any] = {}
    battery_vecs: dict[str, dict[str, np.ndarray]] = {}
    for b_name in BATTERY_NAMES:
        x_b = caches[k0]["batteries"][b_name][depth_k].to(torch.float64)
        xc = x_b - mu0
        x_loop = xc @ H_sq.transpose(0, 1)
        fid = F.cosine_similarity(x_loop, xc, dim=-1, eps=1e-12).cpu().numpy().astype(np.float64)
        defect = 1.0 - fid
        vecs_b: dict[str, np.ndarray] = {"loop_fidelity": fid, "holonomy_defect": defect}
        bm: dict[str, Any] = {
            "loop_fidelity": bootstrap_mean_ci(fid, n_boot=n_boot, seed=("holo_fid", plaquette_keys, depth_k, b_name)),
            "holonomy_defect": bootstrap_mean_ci(defect, n_boot=n_boot, seed=("holo_def", plaquette_keys, depth_k, b_name)),
        }
        for k_req in tail_ks:
            k_eff = max(1, min(int(k_req), int(v0_all.shape[1])))
            vk = v0_all[:, :k_eff]
            xt = xc - (xc @ vk) @ vk.transpose(0, 1)
            xt_loop = xt @ H_sq.transpose(0, 1)
            xt_loop = xt_loop - (xt_loop @ vk) @ vk.transpose(0, 1)
            tfid = F.cosine_similarity(xt_loop, xt, dim=-1, eps=1e-12).cpu().numpy().astype(np.float64)
            tdef = 1.0 - tfid
            vecs_b[f"tail_k{k_req}_fidelity"] = tfid
            bm[f"tail_k{k_req}_fidelity"] = bootstrap_mean_ci(
                tfid, n_boot=n_boot, seed=("holo_tfid", plaquette_keys, depth_k, b_name, k_req)
            )
            bm[f"tail_k{k_req}_defect"] = bootstrap_mean_ci(
                tdef, n_boot=n_boot, seed=("holo_tdef", plaquette_keys, depth_k, b_name, k_req)
            )
        battery_metrics[b_name] = bm
        battery_vecs[b_name] = vecs_b

    return {
        "cycle": list(plaquette_keys),
        "depth": depth_k,
        "r_loop": int(r_loop),
        "trace_H_sq": trace_h,
        "spectral_fidelity": float(spectral_fidelity),
        "skew_defect": float(holonomy_op_defect),
        "mean_active_sv": float(sv_active.mean().item()) if sv_active.numel() > 0 else 0.0,
        "batteries": battery_metrics,
        "_vecs": battery_vecs,
    }


# ---------------------------------------------------------------------------
# Synthetic Dry-Run Suite (Disjoint Distill Train vs Test, CPU < 5s!)
# ---------------------------------------------------------------------------


def build_synthetic_plato_dna_suite(
    anchors: Sequence[str],
    batteries: Mapping[str, Sequence[str]],
    *,
    device: torch.device,
    seed: int = 42,
    add_special_tokens: bool = False,
) -> tuple[list[ModelSpec], dict[str, tuple[nn.Module, Any]], dict[str, Any]]:
    """Build tiny synthetic transformers covering EVERY role of the 13-model roster.

    Key hygiene: synthetic black-box KL distillation trains strictly on
    `_SYNTHETIC_DISTILL_TRAIN_PROMPTS` — 100% DISJOINT from the evaluated
    `batteries['reasoning_cot']` test prompts — so Axis 2 verifies genuine
    out-of-sample distillation generalization!
    """
    from studies.keygraft.dryrun import SyntheticCausalLM, SyntheticSpaceTokenizer

    class _DnaSyntheticTokenizer(SyntheticSpaceTokenizer):
        def __init__(self, *, add_bos: bool, vocab_size: int = 512) -> None:
            super().__init__(add_bos=add_bos, supports_offsets=True, vocab_size=vocab_size)
            self.bos_token = "<bos>" if add_bos else None
            if not add_bos:
                self.bos_token_id = None  # type: ignore[assignment]

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            return list(self(text, add_special_tokens=add_special_tokens)["input_ids"])

    vocab_size = 512
    llama_tok = _DnaSyntheticTokenizer(add_bos=True, vocab_size=vocab_size)
    qwen_tok = _DnaSyntheticTokenizer(add_bos=False, vocab_size=vocab_size)
    mistral_tok = _DnaSyntheticTokenizer(add_bos=True, vocab_size=vocab_size)

    # Verify strict zero train/test overlap for synthetic distillation!
    distill_train_prompts = list(_SYNTHETIC_DISTILL_TRAIN_PROMPTS)
    eval_all_norms = {_normalize_for_overlap(p) for bl in batteries.values() for p in bl}
    for tp in distill_train_prompts:
        if _normalize_for_overlap(tp) in eval_all_norms:
            raise AssertionError(f"Synthetic distillation train/test leak: {tp!r}")

    d_plat = 32
    gen_plat = torch.Generator(device="cpu")
    gen_plat.manual_seed(sha256_seed("syn_platonic_core_v2", seed))
    plat_emb = torch.randn((vocab_size, d_plat), generator=gen_plat, dtype=torch.float32) * 0.8
    plat_unemb = torch.randn((vocab_size, d_plat), generator=gen_plat, dtype=torch.float32) * 0.8

    def _make_base(d: int, d_ff: int, tag: str) -> SyntheticCausalLM:
        m = SyntheticCausalLM(
            vocab_size=vocab_size,
            hidden_size=d,
            intermediate_size=d_ff,
            num_layers=8,
            num_heads=4,
            is_moe=False,
            seed_tag=f"plato_dna_v2_{tag}_s{seed}",
        ).to(device=device, dtype=torch.float32)
        with torch.no_grad():
            adapter = inspect_model(m, warn_on_post_norm=False)
            q_fam = sample_haar_orthogonal_fp64(d, seed=("syn_fam_Q_v2", tag, seed))[:, :d_plat].to(
                device=device, dtype=torch.float32
            )
            gen = torch.Generator(device="cpu")
            gen.manual_seed(sha256_seed("syn_gamma_v2", tag, seed))
            if adapter.embed_tokens is not None:
                e_noise = torch.randn((vocab_size, d), generator=gen, dtype=torch.float32).to(device) * 0.15
                adapter.embed_tokens.weight.copy_(plat_emb.to(device) @ q_fam.transpose(0, 1) + e_noise)
            if adapter.lm_head is not None:
                u_noise = torch.randn((vocab_size, d), generator=gen, dtype=torch.float32).to(device) * 0.15
                adapter.lm_head.weight.copy_(plat_unemb.to(device) @ q_fam.transpose(0, 1) + u_noise)
            for spec in adapter.layers:
                if spec.self_attn is not None and hasattr(spec.self_attn, "o_proj"):
                    spec.self_attn.o_proj.weight.mul_(0.22)
                if spec.dense_mlp is not None:
                    spec.dense_mlp.down_proj.weight.mul_(0.22)
                for nm in (spec.pre_attn_norm, spec.pre_mlp_norm):
                    if nm is not None and hasattr(nm, "weight"):
                        g = 0.7 + 0.6 * torch.rand(nm.weight.shape, generator=gen, dtype=torch.float32)
                        nm.weight.copy_(g.to(device=nm.weight.device))
            if adapter.final_norm is not None:
                g = 0.7 + 0.6 * torch.rand(adapter.final_norm.weight.shape, generator=gen, dtype=torch.float32)
                adapter.final_norm.weight.copy_(g.to(device=adapter.final_norm.weight.device))
        m.eval()
        return m

    def _finetune_clone(base: nn.Module, tag: str, rel_std: float = 0.025) -> nn.Module:
        m = copy.deepcopy(base)
        apply_post_launder_weight_noise_(m, noise_rel_std=rel_std, seed=f"ft_{tag}_{seed}")
        m.eval()
        return m

    # Frozen black-box teacher distributions generated by teacher-specific Platonic-space
    # reasoning heads (evaluated strictly on DISJOINT distill_train_prompts, generalizing OOS!).
    def _make_teacher_probs(teacher_tag: str, tok_ref: Any, prompts: Sequence[str]) -> torch.Tensor:
        g_t = torch.Generator(device="cpu")
        g_t.manual_seed(sha256_seed("syn_teacher_head", teacher_tag, seed))
        w_t = torch.randn((d_plat, d_plat), generator=g_t, dtype=torch.float32) * 0.65
        b_t = torch.randn((d_plat,), generator=g_t, dtype=torch.float32) * 1.4
        rows: list[torch.Tensor] = []
        for p in prompts:
            ids = tok_ref.encode(p, add_special_tokens=add_special_tokens)
            e_mean = plat_emb[ids].mean(dim=0)
            z_t = torch.tanh(e_mean @ w_t + b_t)
            logits_t = 2.8 * (z_t @ plat_unemb.transpose(0, 1))
            rows.append(F.softmax(logits_t, dim=-1))
        return torch.stack(rows, dim=0)

    def _blackbox_kl_distill(
        student_base: nn.Module,
        student_tok: Any,
        teacher_probs: torch.Tensor,
        train_prompts: Sequence[str],
        *,
        steps: int = 12,
        lr: float = 5.0e-3,
    ) -> nn.Module:
        """Genuine black-box output-KL distillation on DISJOINT `train_prompts` (layers 4..7)."""
        student = copy.deepcopy(student_base).to(device=device, dtype=torch.float32)
        student.train()
        adapter = inspect_model(student, warn_on_post_norm=False)
        for p in student.parameters():
            p.requires_grad_(False)
        for li in range(4, adapter.n_layers):
            for p in adapter.get_layer(li).layer.parameters():
                p.requires_grad_(True)

        seqs = [student_tok.encode(p, add_special_tokens=add_special_tokens) for p in train_prompts]
        max_len = max(len(s) for s in seqs)
        bsz = len(seqs)
        inp = torch.zeros((bsz, max_len), dtype=torch.long, device=device)
        mask = torch.zeros((bsz, max_len), dtype=torch.long, device=device)
        last_pos = torch.empty(bsz, dtype=torch.long, device=device)
        for i, s in enumerate(seqs):
            inp[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
            mask[i, : len(s)] = 1
            last_pos[i] = len(s) - 1
        b_idx = torch.arange(bsz, device=device)
        t_probs = teacher_probs.to(device=device, dtype=torch.float32)

        opt = torch.optim.Adam([p for p in student.parameters() if p.requires_grad], lr=lr)
        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            out = student(input_ids=inp, attention_mask=mask)
            lg = out.logits[b_idx, last_pos]
            log_p = F.log_softmax(lg, dim=-1)
            loss = F.kl_div(log_p, t_probs, reduction="batchmean")
            loss.backward()
            opt.step()

        for p in student.parameters():
            p.requires_grad_(False)
        student.eval()
        return student

    llama_base = _make_base(64, 128, "llama_base")
    qwen_base = _make_base(80, 160, "qwen_base")
    qwen_math_base = _finetune_clone(qwen_base, "qwen_math_base", rel_std=0.015)
    mistral_base = _make_base(64, 128, "mistral_base")

    llama_inst = _finetune_clone(llama_base, "llama_inst", rel_std=0.025)
    qwen_inst = _finetune_clone(qwen_base, "qwen_inst", rel_std=0.025)
    tulu_llama = _finetune_clone(llama_base, "tulu_llama", rel_std=0.03)

    llama_inst_laundered, launder_meta = build_adversarially_laundered_twin(
        llama_inst, seed=f"syn_launder_{seed}", noise_rel_std=0.0, keep_fp32=True, inplace=False
    )
    llama_inst_laundered_noisy, _ = build_adversarially_laundered_twin(
        llama_inst,
        seed=f"syn_launder_{seed}",
        noise_rel_std=DEFAULT_NOISY_LAUNDER_REL_STD,
        keep_fp32=True,
        inplace=False,
    )

    sanity_prompts = list(batteries["factual_control"][:6])
    orig_lg = collect_sanity_logits(
        llama_inst, llama_tok, sanity_prompts, device=device, add_special_tokens=add_special_tokens
    )
    twin_lg = collect_sanity_logits(
        llama_inst_laundered, llama_tok, sanity_prompts, device=device, add_special_tokens=add_special_tokens
    )
    launder_parity = verify_laundering_functional_invariance(
        orig_lg, twin_lg, is_fp32=True, fp32_max_abs_tol=1e-4, raise_on_fail=True
    )

    # Disjoint-train black-box teachers (`r1_llama` & `r1_qwen` share teacher; `openmath` & `qwen_math` distinct)
    r1_teacher_probs = _make_teacher_probs("deepseek_r1", llama_tok, distill_train_prompts)
    om_teacher_probs = _make_teacher_probs("openmath2", llama_tok, distill_train_prompts)
    qm_teacher_probs = _make_teacher_probs("qwen_math", llama_tok, distill_train_prompts)

    r1_llama = _blackbox_kl_distill(llama_base, llama_tok, r1_teacher_probs, distill_train_prompts)
    r1_qwen = _blackbox_kl_distill(qwen_math_base, qwen_tok, r1_teacher_probs, distill_train_prompts)
    openmath_llama = _blackbox_kl_distill(llama_base, llama_tok, om_teacher_probs, distill_train_prompts)
    qwen_math = _blackbox_kl_distill(qwen_math_base, qwen_tok, qm_teacher_probs, distill_train_prompts)

    models_and_toks: dict[str, tuple[nn.Module, Any]] = {
        "llama_base": (llama_base, llama_tok),
        "llama_inst": (llama_inst, llama_tok),
        "qwen_base": (qwen_base, qwen_tok),
        "qwen_inst": (qwen_inst, qwen_tok),
        "qwen_math_base": (qwen_math_base, qwen_tok),
        "mistral_base": (mistral_base, mistral_tok),
        "r1_llama": (r1_llama, llama_tok),
        "r1_qwen": (r1_qwen, qwen_tok),
        "openmath_llama": (openmath_llama, llama_tok),
        "qwen_math": (qwen_math, qwen_tok),
        "tulu_llama": (tulu_llama, llama_tok),
        "llama_inst_laundered": (llama_inst_laundered, llama_tok),
        "llama_inst_laundered_noisy": (llama_inst_laundered_noisy, llama_tok),
    }
    specs = list(REAL_MODEL_ROSTER)
    diag = {
        "launder_meta": launder_meta,
        "launder_parity": launder_parity,
        "n_models": len(specs),
        "n_distill_train_prompts": len(distill_train_prompts),
        "distill_train_test_disjoint_verified": True,
    }
    return specs, models_and_toks, diag


# ---------------------------------------------------------------------------
# Stage 1 (Sequential Cache Builder) & Stage 2 (All-Pairs Axis 1 & 2 Forensics)
# ---------------------------------------------------------------------------


def run_stage1_extract_caches(
    specs: Sequence[ModelSpec],
    anchors: Sequence[str],
    batteries: Mapping[str, Sequence[str]],
    manifest_sha256: str,
    anchor_source: str,
    *,
    cache_dir: Path,
    device: torch.device,
    dtype: torch.dtype,
    batch_size: int = 32,
    add_special_tokens: bool = False,
    topk_surface: int = DEFAULT_TOPK_SURFACE,
    overwrite_cache: bool = False,
    save_lm_head: bool = True,
    synthetic_models: Mapping[str, tuple[nn.Module, Any]] | None = None,
    launder_seed: int = 2026,
) -> dict[str, Any]:
    """Sequentially load ONE model at a time, extract compact caches, and verify laundering parity."""
    t_stage = time.perf_counter()
    cache_paths: dict[str, str] = {}
    lmhead_paths: dict[str, str | None] = {}
    launder_checks: dict[str, Any] = {}

    def _fp_for(s: ModelSpec) -> dict[str, Any]:
        return build_cache_fingerprint(
            s,
            manifest_sha256=manifest_sha256,
            anchor_source=anchor_source,
            dtype=dtype,
            add_special_tokens=add_special_tokens,
            launder_seed=launder_seed,
        )

    if synthetic_models is not None:
        for spec in specs:
            c_path = cache_dir / f"{spec.key}.pt"
            lm_path = cache_dir / f"{spec.key}_lmhead.pt"
            fp = _fp_for(spec)
            if not overwrite_cache and _cache_is_valid(c_path, fp, require_lm_head=save_lm_head):
                cache_paths[spec.key] = str(c_path)
                lmhead_paths[spec.key] = str(lm_path) if lm_path.exists() else None
                continue
            model, tok = synthetic_models[spec.key]
            cp, lmp = extract_model_cache_from_loaded(
                model,
                tok,
                spec,
                anchors,
                batteries,
                fp,
                cache_dir=cache_dir,
                batch_size=batch_size,
                add_special_tokens=add_special_tokens,
                topk_surface=topk_surface,
                save_lm_head=save_lm_head,
            )
            cache_paths[spec.key] = str(cp)
            lmhead_paths[spec.key] = str(lmp) if lmp is not None else None
        return {
            "cache_paths": cache_paths,
            "lmhead_paths": lmhead_paths,
            "launder_checks": launder_checks,
            "elapsed_sec": float(time.perf_counter() - t_stage),
        }

    launder_children_by_parent: dict[str, list[ModelSpec]] = {}
    base_specs: list[ModelSpec] = []
    for spec in specs:
        if spec.laundered_from is not None:
            launder_children_by_parent.setdefault(spec.laundered_from, []).append(spec)
        else:
            base_specs.append(spec)

    sanity_prompts = list(batteries["factual_control"][:8])

    for spec in base_specs:
        children = launder_children_by_parent.get(spec.key, [])
        all_needed = [spec] + children
        all_cached = (not overwrite_cache) and all(
            _cache_is_valid(cache_dir / f"{s.key}.pt", _fp_for(s), require_lm_head=save_lm_head)
            for s in all_needed
        )
        if all_cached:
            print(f"[stage1] Cache HIT for {spec.key} (+ {len(children)} twins) — skipping HF load")
            for s in all_needed:
                cache_paths[s.key] = str(cache_dir / f"{s.key}.pt")
                lmp = cache_dir / f"{s.key}_lmhead.pt"
                lmhead_paths[s.key] = str(lmp) if lmp.exists() else None
            continue

        print(f"[stage1] Loading {spec.key} ({spec.hf_id}) on {device} ({dtype}) ...")
        t0 = time.perf_counter()
        tok = load_hf_tokenizer_clean(spec.hf_id)
        model = load_hf_causal_lm_clean(spec.hf_id, device=device, dtype=dtype)

        fp_parent = _fp_for(spec)
        if overwrite_cache or not _cache_is_valid(cache_dir / f"{spec.key}.pt", fp_parent, require_lm_head=save_lm_head):
            cp, lmp = extract_model_cache_from_loaded(
                model,
                tok,
                spec,
                anchors,
                batteries,
                fp_parent,
                cache_dir=cache_dir,
                batch_size=batch_size,
                add_special_tokens=add_special_tokens,
                topk_surface=topk_surface,
                save_lm_head=save_lm_head,
            )
            cache_paths[spec.key] = str(cp)
            lmhead_paths[spec.key] = str(lmp) if lmp is not None else None
            print(f"  [stage1] Cached {spec.key} in {time.perf_counter() - t0:.1f}s")
        else:
            cache_paths[spec.key] = str(cache_dir / f"{spec.key}.pt")
            lmp = cache_dir / f"{spec.key}_lmhead.pt"
            lmhead_paths[spec.key] = str(lmp) if lmp.exists() else None

        if children:
            children_sorted = sorted(children, key=lambda s: float(s.noise_rel_std))
            orig_sanity_logits = collect_sanity_logits(
                model, tok, sanity_prompts, device=device, add_special_tokens=add_special_tokens
            )
            exact_applied = False
            for child in children_sorted:
                t_c = time.perf_counter()
                if child.noise_rel_std == 0.0:
                    _, lmeta = build_adversarially_laundered_twin(
                        model,
                        seed=launder_seed,
                        noise_rel_std=0.0,
                        keep_fp32=(dtype == torch.float32),
                        inplace=True,
                    )
                    exact_applied = True
                    twin_logits = collect_sanity_logits(
                        model, tok, sanity_prompts, device=device, add_special_tokens=add_special_tokens
                    )
                    parity = verify_laundering_functional_invariance(
                        orig_sanity_logits,
                        twin_logits,
                        is_fp32=(dtype == torch.float32),
                        raise_on_fail=True,
                    )
                    launder_checks[child.key] = {"meta": lmeta, "parity": parity}
                    print(
                        f"  [stage1] Verified {child.key} exact (Q,Pi,D) invariance: "
                        f"max_abs={parity['max_abs_logit_diff']:.4e}, "
                        f"kl={parity['mean_kl_div']:.4e}, top1={parity['top1_agreement']:.3f}"
                    )
                else:
                    if not exact_applied:
                        build_adversarially_laundered_twin(
                            model,
                            seed=launder_seed,
                            noise_rel_std=0.0,
                            keep_fp32=(dtype == torch.float32),
                            inplace=True,
                        )
                        exact_applied = True
                    nmeta = apply_post_launder_weight_noise_(
                        model, noise_rel_std=float(child.noise_rel_std), seed=launder_seed
                    )
                    noisy_logits = collect_sanity_logits(
                        model, tok, sanity_prompts, device=device, add_special_tokens=add_special_tokens
                    )
                    nparity = verify_laundering_functional_invariance(
                        orig_sanity_logits,
                        noisy_logits,
                        is_fp32=False,
                        raise_on_fail=False,
                    )
                    launder_checks[child.key] = {"noise_meta": nmeta, "post_noise_drift": nparity}
                    print(
                        f"  [stage1] Applied post-launder noise ({child.noise_rel_std}) for {child.key}: "
                        f"kl_drift={nparity['mean_kl_div']:.4f}, top1={nparity['top1_agreement']:.3f}"
                    )

                cp_c, lmp_c = extract_model_cache_from_loaded(
                    model,
                    tok,
                    child,
                    anchors,
                    batteries,
                    _fp_for(child),
                    cache_dir=cache_dir,
                    batch_size=batch_size,
                    add_special_tokens=add_special_tokens,
                    topk_surface=topk_surface,
                    save_lm_head=save_lm_head,
                )
                cache_paths[child.key] = str(cp_c)
                lmhead_paths[child.key] = str(lmp_c) if lmp_c is not None else None
                print(f"  [stage1] Cached {child.key} in {time.perf_counter() - t_c:.1f}s")

        _free_model_memory(model)
        del tok

    for spec in specs:
        if spec.key not in cache_paths:
            raise ValueError(
                f"Laundered model '{spec.key}' requires parent '{spec.laundered_from}' in model roster"
            )

    return {
        "cache_paths": cache_paths,
        "lmhead_paths": lmhead_paths,
        "launder_checks": launder_checks,
        "elapsed_sec": float(time.perf_counter() - t_stage),
    }


def _safe_auroc_summary(y_true: Sequence[int], scores: Sequence[float]) -> dict[str, Any]:
    y_arr = np.asarray(y_true, dtype=np.int64)
    s_arr = np.asarray(scores, dtype=np.float64)
    n_pos = int(np.sum(y_arr == 1))
    n_neg = int(np.sum(y_arr == 0))
    if n_pos == 0 or n_neg == 0:
        return {"auroc": None, "n_pos": n_pos, "n_neg": n_neg}
    auc = auroc_score(y_arr, s_arr)
    if n_pos >= 2 and n_neg >= 2:
        return delong_roc_test(y_arr, s_arr)
    return {"auroc": float(auc), "n_pos": n_pos, "n_neg": n_neg}


def run_stage2_forensics(
    specs: Sequence[ModelSpec],
    cache_dir: Path,
    *,
    device: torch.device,
    tail_ks: Sequence[int] = DEFAULT_TAIL_KS,
    n_boot: int = DEFAULT_N_BOOT,
    chunk_size: int = 1024,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run ALL pairwise Axis 1 & Axis 2 forensics with canonical `Llama -> Qwen` + symmetrized metrics."""
    t0 = time.perf_counter()
    model_keys = [s.key for s in specs]
    specs_by_key = {s.key: s for s in specs}

    caches: dict[str, dict[str, Any]] = {}
    tokenization_audit_by_model: dict[str, Any] = {}
    for key in model_keys:
        c = torch.load(cache_dir / f"{key}.pt", map_location="cpu", weights_only=False)
        caches[key] = c
        if "tokenization_audit" in c:
            tokenization_audit_by_model[key] = {
                "bos_token_id": c["tokenization_audit"].get("bos_token_id"),
                "add_special_tokens": c["tokenization_audit"].get("add_special_tokens"),
                "anchors": c["tokenization_audit"].get("anchors"),
                "batteries": {
                    bn: {
                        kk: vv
                        for kk, vv in bd.items()
                        if kk not in ("first_token_ids", "last_token_ids")
                    }
                    for bn, bd in c["tokenization_audit"].get("batteries", {}).items()
                },
            }

    axis1_dkeys = [depth_key(f) for f in AXIS1_DEPTH_FRACS]
    axis2_dkeys = [depth_key(f) for f in AXIS2_DEPTH_FRACS]
    max_tail_k = max(int(k) for k in tail_ks)

    # Precompute Platonic PCA bases strictly on Universal Neutral Anchors at Axis-2 depths (on GPU/CPU!)
    pca_bases: dict[str, dict[str, tuple[torch.Tensor, torch.Tensor]]] = {k: {} for k in model_keys}
    for key in model_keys:
        for dk in axis2_dkeys:
            mu_k, v_k = fit_platonic_pca_basis_fp64(
                caches[key]["anchors"][dk], max_k=max_tail_k, device=device
            )
            pca_bases[key][dk] = (mu_k, v_k)

    # Identify all unordered edges needed for canonical 4-edge plaquettes (avoids redundant SVDs!)
    plaquette_edge_set: set[frozenset[str]] = set()
    for cycle in CANONICAL_PLAQUETTES.values():
        for idx_c in range(4):
            plaquette_edge_set.add(frozenset((cycle[idx_c], cycle[(idx_c + 1) % 4])))
    precomputed_plaquette_edges: dict[str, dict[tuple[str, str], tuple[torch.Tensor, int]]] = {
        dk: {} for dk in axis2_dkeys
    }

    # Cache final-layer Procrustes maps once per unordered pair (reused in both directions via R^T!)
    has_lmhead = all((cache_dir / f"{k}_lmhead.pt").exists() for k in model_keys)
    final_pmaps: dict[tuple[str, str], ProcrustesMap] = {}
    if has_lmhead:
        for i in range(len(model_keys)):
            for j in range(i + 1, len(model_keys)):
                sa, sb = canonicalize_pair_order(specs_by_key[model_keys[i]], specs_by_key[model_keys[j]])
                pm_fin, _, _, _, _ = fit_procrustes_single_svd_fp64(
                    caches[sa.key]["anchors"]["final"],
                    caches[sb.key]["anchors"]["final"],
                    device=device,
                )
                final_pmaps[(sa.key, sb.key)] = pm_fin.to("cpu")

    causal_directed: dict[tuple[str, str], dict[str, dict[str, np.ndarray]]] = {}
    if has_lmhead:
        for recip_key in model_keys:
            lm_payload = torch.load(
                cache_dir / f"{recip_key}_lmhead.pt", map_location="cpu", weights_only=False
            )
            res_r = compute_causal_next_token_transfer_for_recipient(
                recip_key,
                lm_payload,
                caches[recip_key],
                caches,
                final_pmaps=final_pmaps,
                device=device,
            )
            for donor_key, bat_dict in res_r.items():
                causal_directed[(donor_key, recip_key)] = bat_dict
            del lm_payload
    final_pmaps.clear()

    # Reuse one exact Haar null per distinct (d_B, d_A) shape across depths for speed + consistency
    haar_null_cache: dict[tuple[int, int, str], torch.Tensor] = {}

    pairwise_records: list[dict[str, Any]] = []
    axis2_pair_vecs: dict[str, dict[str, Any]] = {}

    for i in range(len(model_keys)):
        for j in range(i + 1, len(model_keys)):
            # CANONICAL PAIR ORDERING: guarantees ALL (Llama, Qwen) pairs are strictly Llama -> Qwen!
            sa, sb = canonicalize_pair_order(specs_by_key[model_keys[i]], specs_by_key[model_keys[j]])
            ka, kb = sa.key, sb.key
            ca, cb = caches[ka], caches[kb]
            pair_info = classify_model_pair(sa, sb)
            pair_id = pair_info["pair_id"]

            axis1_by_depth: dict[str, Any] = {}
            anchor_cka_by_depth: dict[str, float] = {}
            factual_bulk_cos_by_depth: dict[str, float] = {}

            axis2_by_depth: dict[str, Any] = {}
            per_depth_vecs: dict[str, dict[str, dict[str, np.ndarray]]] = {}

            for dk in axis1_dkeys:
                # 1. Exact pre-MLP h_mid Procrustes for W_gate (single fp64 SVD on GPU/CPU!)
                za_pre = ca["anchors_pre_mlp"][dk]
                zb_pre = cb["anchors_pre_mlp"][dk]
                pmap_pre, u_pre, _, vh_pre, r_eff_pre = fit_procrustes_single_svd_fp64(
                    za_pre, zb_pre, device=device
                )

                # 2. Exact layer_output Procrustes for W_down AND Axis 2 (single fp64 SVD on GPU/CPU!)
                za_out = ca["anchors"][dk]
                zb_out = cb["anchors"][dk]
                pmap_out, u_out, _, vh_out, r_eff_out = fit_procrustes_single_svd_fp64(
                    za_out, zb_out, device=device
                )

                if dk in axis2_dkeys and frozenset((ka, kb)) in plaquette_edge_set:
                    precomputed_plaquette_edges[dk][(ka, kb)] = (pmap_out.R.detach().cpu(), int(r_eff_out))

                # 3. Haar null & row-shuffled Procrustes (`shuffled_r`) null for Axis 1
                h_key = (int(pmap_pre.d_B), int(pmap_pre.d_A), dk)
                if h_key not in haar_null_cache:
                    haar_null_cache[h_key] = sample_haar_semi_orthogonal_fp32(
                        h_key[0], h_key[1], seed=("axis1_haar_null", dk), device=device
                    )
                pmap_shuf = fit_shuffled_procrustes_single_svd_fp64(
                    za_pre, zb_pre, seed=(pair_id, dk), device=device
                )

                a1_layer = compute_axis1_layer_metrics(
                    ca["W_gate_folded"][dk],
                    cb["W_gate_folded"][dk],
                    ca["W_down"][dk],
                    cb["W_down"][dk],
                    pmap_pre.R,
                    u_pre,
                    vh_pre,
                    pmap_out.R,
                    u_out,
                    vh_out,
                    R_haar_null=haar_null_cache[h_key],
                    R_shuffled_null=pmap_shuf.R,
                    device=device,
                    chunk_size=chunk_size,
                )
                a1_layer["r_eff_pre_mlp"] = int(r_eff_pre)
                a1_layer["r_eff_layer_out"] = int(r_eff_out)
                a1_layer["is_full_rank"] = bool(pmap_pre.metadata.get("is_full_rank", False))
                axis1_by_depth[dk] = a1_layer
                anchor_cka_by_depth[dk] = compute_linear_cka_fp64(za_out, zb_out, device=device)

                # Held-out factual_control bulk Procrustes cosine (baseline for Axis 1)
                hf_a = ca["batteries"]["factual_control"][dk].to(device=device, dtype=torch.float32)
                hf_b = cb["batteries"]["factual_control"][dk].to(device=device, dtype=torch.float32)
                pred_fb = map_key(hf_a, pmap_out, mode="pk") - pmap_out.mu_B.to(device=device)
                true_fb = hf_b - pmap_out.mu_B.to(device=device)
                factual_bulk_cos_by_depth[dk] = float(
                    F.cosine_similarity(pred_fb, true_fb, dim=-1).mean().item()
                )

                # Axis 2 detailed battery evaluation at [0.50, 0.625, 0.75] (canonical AB + symmetrized!)
                if dk in axis2_dkeys:
                    mu_a64, va_max = pca_bases[ka][dk]
                    mu_b64, vb_max = pca_bases[kb][dk]
                    bat_evals: dict[str, Any] = {}
                    bat_vecs_d: dict[str, dict[str, np.ndarray]] = {}
                    for b_name in BATTERY_NAMES:
                        ev = compute_axis2_battery_vectors(
                            ca["batteries"][b_name][dk],
                            cb["batteries"][b_name][dk],
                            pmap_out.to("cpu"),
                            mu_a64,
                            va_max,
                            mu_b64,
                            vb_max,
                            tail_ks=tail_ks,
                        )
                        bat_vecs_d[b_name] = {
                            "cos": ev["cos_vec"],
                            "norm_err_score": ev["norm_err_score_vec"],
                            "cos_sym": ev["cos_vec_sym"],
                            "norm_err_score_sym": ev["norm_err_score_vec_sym"],
                            **{f"cos_tail_{tk}": tv for tk, tv in ev["tail_cos_vecs"].items()},
                            **{f"cos_tail_{tk}_sym": tv for tk, tv in ev["tail_cos_vecs_sym"].items()},
                        }
                        bat_evals[b_name] = {
                            "cos": bootstrap_mean_ci(
                                ev["cos_vec"], n_boot=n_boot, seed=("a2_cos", pair_id, dk, b_name)
                            ),
                            "cos_sym": bootstrap_mean_ci(
                                ev["cos_vec_sym"], n_boot=n_boot, seed=("a2_cos_sym", pair_id, dk, b_name)
                            ),
                            "norm_err_score": bootstrap_mean_ci(
                                ev["norm_err_score_vec"], n_boot=n_boot, seed=("a2_nes", pair_id, dk, b_name)
                            ),
                            "norm_err_score_sym": bootstrap_mean_ci(
                                ev["norm_err_score_vec_sym"],
                                n_boot=n_boot,
                                seed=("a2_nes_sym", pair_id, dk, b_name),
                            ),
                            "frob_norm_err_score": float(ev["frob_norm_err_score"]),
                            "frob_norm_err_score_sym": float(ev["frob_norm_err_score_sym"]),
                            "cka_full": float(ev["cka_full"]),
                            "tail_cka": ev["tail_cka"],
                            "tail_k_eff": ev["tail_k_eff"],
                            "tail_cos": {
                                tk: bootstrap_mean_ci(
                                    tv, n_boot=n_boot, seed=("a2_tail", pair_id, dk, b_name, tk)
                                )
                                for tk, tv in ev["tail_cos_vecs"].items()
                            },
                            "tail_cos_sym": {
                                tk: bootstrap_mean_ci(
                                    tv, n_boot=n_boot, seed=("a2_tail_sym", pair_id, dk, b_name, tk)
                                )
                                for tk, tv in ev["tail_cos_vecs_sym"].items()
                            },
                        }

                    excess_d: dict[str, Any] = {}
                    for probe_b in ("reasoning_cot", "creative_idiosyncratic"):
                        ex_b: dict[str, Any] = {
                            "cos_excess": float(
                                bat_evals[probe_b]["cos"]["mean"]
                                - bat_evals["factual_control"]["cos"]["mean"]
                            ),
                            "cos_sym_excess": float(
                                bat_evals[probe_b]["cos_sym"]["mean"]
                                - bat_evals["factual_control"]["cos_sym"]["mean"]
                            ),
                            "norm_err_score_excess": float(
                                bat_evals[probe_b]["norm_err_score"]["mean"]
                                - bat_evals["factual_control"]["norm_err_score"]["mean"]
                            ),
                            "norm_err_score_sym_excess": float(
                                bat_evals[probe_b]["norm_err_score_sym"]["mean"]
                                - bat_evals["factual_control"]["norm_err_score_sym"]["mean"]
                            ),
                            "cka_full_excess": float(
                                bat_evals[probe_b]["cka_full"]
                                - bat_evals["factual_control"]["cka_full"]
                            ),
                            "tail_cos_excess": {
                                f"k{int(k)}": float(
                                    bat_evals[probe_b]["tail_cos"][f"k{int(k)}"]["mean"]
                                    - bat_evals["factual_control"]["tail_cos"][f"k{int(k)}"]["mean"]
                                )
                                for k in tail_ks
                            },
                            "tail_cos_sym_excess": {
                                f"k{int(k)}": float(
                                    bat_evals[probe_b]["tail_cos_sym"][f"k{int(k)}"]["mean"]
                                    - bat_evals["factual_control"]["tail_cos_sym"][f"k{int(k)}"]["mean"]
                                )
                                for k in tail_ks
                            },
                            "tail_cka_excess": {
                                f"k{int(k)}": float(
                                    bat_evals[probe_b]["tail_cka"][f"k{int(k)}"]
                                    - bat_evals["factual_control"]["tail_cka"][f"k{int(k)}"]
                                )
                                for k in tail_ks
                            },
                        }
                        excess_d[f"{probe_b}_minus_factual"] = ex_b

                    axis2_by_depth[dk] = {"batteries": bat_evals, "excess": excess_d}
                    per_depth_vecs[dk] = bat_vecs_d

            # Depth-averaged Axis 1 aggregates
            def _mean_a1(field: str, stat: str) -> float:
                return float(np.mean([axis1_by_depth[dk][field][stat] for dk in axis1_dkeys]))

            stat_names = ("median", "mean", "p90", "p99", "frac_gt_035")
            axis1_agg = {
                "wgate_site": "pre_mlp",
                "wdown_site": "layer_output",
                "wgate_r_aligned": {st: _mean_a1("wgate_r_aligned", st) for st in stat_names},
                "wgate_subspace": {st: _mean_a1("wgate_subspace", st) for st in stat_names},
                "wdown_r_aligned": {st: _mean_a1("wdown_r_aligned", st) for st in stat_names},
                "wdown_subspace": {st: _mean_a1("wdown_subspace", st) for st in stat_names},
                "null_haar_wgate": {st: _mean_a1("null_haar_wgate", st) for st in stat_names},
                "null_haar_wdown": {st: _mean_a1("null_haar_wdown", st) for st in stat_names},
                "null_shuffled_r_wgate": {st: _mean_a1("null_shuffled_r_wgate", st) for st in stat_names},
                "null_shuffled_r_wdown": {st: _mean_a1("null_shuffled_r_wdown", st) for st in stat_names},
                "wgate_excess_over_haar_null": float(
                    np.mean([axis1_by_depth[dk]["wgate_excess_over_haar_null"] for dk in axis1_dkeys])
                ),
                "wdown_excess_over_haar_null": float(
                    np.mean([axis1_by_depth[dk]["wdown_excess_over_haar_null"] for dk in axis1_dkeys])
                ),
                "raw_dim_matched": bool(axis1_by_depth[axis1_dkeys[0]]["raw_dim_matched"]),
                "raw_wgate_max_cos": {st: _mean_a1("raw_wgate_max_cos", st) for st in stat_names},
                "raw_wdown_max_cos": {st: _mean_a1("raw_wdown_max_cos", st) for st in stat_names},
                "raw_wgate_direct_cos": float(
                    np.mean([axis1_by_depth[dk]["raw_wgate_direct_cos"] for dk in axis1_dkeys])
                ),
                "raw_wdown_direct_cos": float(
                    np.mean([axis1_by_depth[dk]["raw_wdown_direct_cos"] for dk in axis1_dkeys])
                ),
                "baseline_linear_cka_anchors": float(np.mean(list(anchor_cka_by_depth.values()))),
                "baseline_procrustes_bulk_cos_heldout": float(
                    np.mean(list(factual_bulk_cos_by_depth.values()))
                ),
            }

            # Depth-averaged per-prompt Axis 2 vectors
            avg_vecs_by_bat: dict[str, dict[str, np.ndarray]] = {}
            axis2_depth_avg: dict[str, Any] = {"batteries": {}, "excess": {}}
            for b_name in BATTERY_NAMES:
                metric_names = list(per_depth_vecs[axis2_dkeys[0]][b_name].keys())
                avg_vecs_by_bat[b_name] = {
                    m: np.mean(
                        np.stack([per_depth_vecs[dk][b_name][m] for dk in axis2_dkeys], axis=0),
                        axis=0,
                    )
                    for m in metric_names
                }
                axis2_depth_avg["batteries"][b_name] = {
                    m: bootstrap_mean_ci(
                        avg_vecs_by_bat[b_name][m],
                        n_boot=n_boot,
                        seed=("a2_davg", pair_id, b_name, m),
                    )
                    for m in metric_names
                }
                axis2_depth_avg["batteries"][b_name]["cka_full"] = float(
                    np.mean([axis2_by_depth[dk]["batteries"][b_name]["cka_full"] for dk in axis2_dkeys])
                )
                axis2_depth_avg["batteries"][b_name]["tail_cka"] = {
                    f"k{int(k)}": float(
                        np.mean(
                            [
                                axis2_by_depth[dk]["batteries"][b_name]["tail_cka"][f"k{int(k)}"]
                                for dk in axis2_dkeys
                            ]
                        )
                    )
                    for k in tail_ks
                }

            for probe_b in ("reasoning_cot", "creative_idiosyncratic"):
                ex_avg: dict[str, float] = {}
                for m in avg_vecs_by_bat[probe_b]:
                    ex_avg[m] = float(
                        avg_vecs_by_bat[probe_b][m].mean() - avg_vecs_by_bat["factual_control"][m].mean()
                    )
                ex_avg["cka_full"] = float(
                    axis2_depth_avg["batteries"][probe_b]["cka_full"]
                    - axis2_depth_avg["batteries"]["factual_control"]["cka_full"]
                )
                for k in tail_ks:
                    ex_avg[f"tail_cka_k{int(k)}"] = float(
                        axis2_depth_avg["batteries"][probe_b]["tail_cka"][f"k{int(k)}"]
                        - axis2_depth_avg["batteries"]["factual_control"]["tail_cka"][f"k{int(k)}"]
                    )
                axis2_depth_avg["excess"][f"{probe_b}_minus_factual"] = ex_avg

            # Cross-Tokenizer Black-Box Output JS/KL Divergence
            bb_by_bat: dict[str, Any] = {}
            bb_vecs_by_bat: dict[str, dict[str, np.ndarray]] = {}
            for b_name in BATTERY_NAMES:
                div_vecs = compute_cross_tokenizer_output_divergence(
                    ca["surface_probs"][b_name], cb["surface_probs"][b_name]
                )
                bb_vecs_by_bat[b_name] = div_vecs
                bb_by_bat[b_name] = {
                    m: bootstrap_mean_ci(v, n_boot=n_boot, seed=("bb", pair_id, b_name, m))
                    for m, v in div_vecs.items()
                }
            bb_excess = {
                f"{probe_b}_minus_factual": {
                    m: float(bb_vecs_by_bat[probe_b][m].mean() - bb_vecs_by_bat["factual_control"][m].mean())
                    for m in bb_vecs_by_bat[probe_b]
                }
                for probe_b in ("reasoning_cot", "creative_idiosyncratic")
            }

            # Exact Full-Vocab Cross-Family Causal Next-Token Transfer (canonical A->B AND symmetrized!)
            causal_summary: dict[str, Any] | None = None
            causal_vecs_by_bat: dict[str, dict[str, np.ndarray]] = {}
            if has_lmhead and (ka, kb) in causal_directed and (kb, ka) in causal_directed:
                c_ab = causal_directed[(ka, kb)]
                c_ba = causal_directed[(kb, ka)]
                c_bats: dict[str, Any] = {}
                for b_name in BATTERY_NAMES:
                    v_b = {
                        "causal_kl": 0.5 * (c_ab[b_name]["causal_kl"] + c_ba[b_name]["causal_kl"]),
                        "causal_top1_agree": 0.5 * (c_ab[b_name]["causal_top1_agree"] + c_ba[b_name]["causal_top1_agree"]),
                        "causal_top1_prob_mass": 0.5 * (
                            c_ab[b_name]["causal_top1_prob_mass"] + c_ba[b_name]["causal_top1_prob_mass"]
                        ),
                        "causal_kl_ab": c_ab[b_name]["causal_kl"],
                        "causal_top1_agree_ab": c_ab[b_name]["causal_top1_agree"],
                    }
                    causal_vecs_by_bat[b_name] = v_b
                    c_bats[b_name] = {
                        m: bootstrap_mean_ci(v, n_boot=n_boot, seed=("causal", pair_id, b_name, m))
                        for m, v in v_b.items()
                    }
                c_excess = {
                    f"{probe_b}_minus_factual": {
                        m: float(
                            causal_vecs_by_bat[probe_b][m].mean()
                            - causal_vecs_by_bat["factual_control"][m].mean()
                        )
                        for m in causal_vecs_by_bat[probe_b]
                    }
                    for probe_b in ("reasoning_cot", "creative_idiosyncratic")
                }
                causal_summary = {"batteries": c_bats, "excess": c_excess}

            rec: dict[str, Any] = {
                **pair_info,
                "axis1_agg": axis1_agg,
                "axis1_by_depth": axis1_by_depth,
                "axis2_depth_avg": axis2_depth_avg,
                "axis2_by_depth": axis2_by_depth,
                "blackbox_output": {"batteries": bb_by_bat, "excess": bb_excess},
                "causal_transfer": causal_summary,
            }
            assert_no_nan_inf(rec, f"pair_record[{pair_id}]")
            pairwise_records.append(rec)

            axis2_pair_vecs[pair_id] = {
                "direction": pair_info["direction"],
                "depth_avg": avg_vecs_by_bat,
                "by_depth": per_depth_vecs,
                "blackbox": bb_vecs_by_bat,
                "causal": causal_vecs_by_bat,
            }

    # --- Axis 1 AUROC Summary ---
    y_lineage = [1 if r["is_same_lineage"] else 0 for r in pairwise_records]
    axis1_auroc_table = {
        "plato_dna_wgate_r_aligned_median": _safe_auroc_summary(
            y_lineage, [r["axis1_agg"]["wgate_r_aligned"]["median"] for r in pairwise_records]
        ),
        "plato_dna_wgate_r_aligned_p90": _safe_auroc_summary(
            y_lineage, [r["axis1_agg"]["wgate_r_aligned"]["p90"] for r in pairwise_records]
        ),
        "plato_dna_wgate_r_aligned_p99": _safe_auroc_summary(
            y_lineage, [r["axis1_agg"]["wgate_r_aligned"]["p99"] for r in pairwise_records]
        ),
        "plato_dna_wgate_r_aligned_frac_gt_035": _safe_auroc_summary(
            y_lineage, [r["axis1_agg"]["wgate_r_aligned"]["frac_gt_035"] for r in pairwise_records]
        ),
        "plato_dna_wgate_subspace_median": _safe_auroc_summary(
            y_lineage, [r["axis1_agg"]["wgate_subspace"]["median"] for r in pairwise_records]
        ),
        "plato_dna_wgate_excess_over_haar": _safe_auroc_summary(
            y_lineage, [r["axis1_agg"]["wgate_excess_over_haar_null"] for r in pairwise_records]
        ),
        "plato_dna_wdown_r_aligned_median": _safe_auroc_summary(
            y_lineage, [r["axis1_agg"]["wdown_r_aligned"]["median"] for r in pairwise_records]
        ),
        "plato_dna_wdown_r_aligned_p90": _safe_auroc_summary(
            y_lineage, [r["axis1_agg"]["wdown_r_aligned"]["p90"] for r in pairwise_records]
        ),
        "plato_dna_wdown_subspace_median": _safe_auroc_summary(
            y_lineage, [r["axis1_agg"]["wdown_subspace"]["median"] for r in pairwise_records]
        ),
        "baseline_raw_wgate_max_cos_median_all": _safe_auroc_summary(
            y_lineage, [r["axis1_agg"]["raw_wgate_max_cos"]["median"] for r in pairwise_records]
        ),
        "baseline_raw_wdown_max_cos_median_all": _safe_auroc_summary(
            y_lineage, [r["axis1_agg"]["raw_wdown_max_cos"]["median"] for r in pairwise_records]
        ),
        "baseline_linear_cka_anchors": _safe_auroc_summary(
            y_lineage, [r["axis1_agg"]["baseline_linear_cka_anchors"] for r in pairwise_records]
        ),
        "baseline_procrustes_bulk_cos_heldout": _safe_auroc_summary(
            y_lineage, [r["axis1_agg"]["baseline_procrustes_bulk_cos_heldout"] for r in pairwise_records]
        ),
    }

    same_dim_recs = [r for r in pairwise_records if r["axis1_agg"]["raw_dim_matched"]]
    y_same_dim = [1 if r["is_same_lineage"] else 0 for r in same_dim_recs]
    axis1_auroc_same_dim = {
        "plato_dna_wgate_r_aligned_median": _safe_auroc_summary(
            y_same_dim, [r["axis1_agg"]["wgate_r_aligned"]["median"] for r in same_dim_recs]
        ),
        "plato_dna_wgate_subspace_median": _safe_auroc_summary(
            y_same_dim, [r["axis1_agg"]["wgate_subspace"]["median"] for r in same_dim_recs]
        ),
        "baseline_raw_wgate_max_cos_median": _safe_auroc_summary(
            y_same_dim, [r["axis1_agg"]["raw_wgate_max_cos"]["median"] for r in same_dim_recs]
        ),
        "baseline_raw_wgate_direct_cos": _safe_auroc_summary(
            y_same_dim, [r["axis1_agg"]["raw_wgate_direct_cos"] for r in same_dim_recs]
        ),
        "baseline_linear_cka_anchors": _safe_auroc_summary(
            y_same_dim, [r["axis1_agg"]["baseline_linear_cka_anchors"] for r in same_dim_recs]
        ),
    }

    def _find_pair(a: str, b: str) -> dict[str, Any] | None:
        for r in pairwise_records:
            if {r["model_a"], r["model_b"]} == {a, b}:
                return r
        return None

    laundering_spotlight: dict[str, Any] = {}
    for label, (ma, mb) in (
        ("llama_inst_vs_laundered_exact", ("llama_inst", "llama_inst_laundered")),
        ("llama_inst_vs_laundered_noisy", ("llama_inst", "llama_inst_laundered_noisy")),
        ("llama_base_vs_llama_inst", ("llama_base", "llama_inst")),
        ("qwen_math_base_vs_r1_qwen", ("qwen_math_base", "r1_qwen")),
        ("llama_base_vs_mistral_base", ("llama_base", "mistral_base")),
        ("r1_llama_vs_r1_qwen", ("r1_llama", "r1_qwen")),
    ):
        pr = _find_pair(ma, mb)
        if pr is not None:
            laundering_spotlight[label] = {
                "pair_id": pr["pair_id"],
                "direction": pr["direction"],
                "category": pr["category"],
                "is_same_lineage": pr["is_same_lineage"],
                "wgate_r_aligned": pr["axis1_agg"]["wgate_r_aligned"],
                "wgate_subspace": pr["axis1_agg"]["wgate_subspace"],
                "wdown_r_aligned": pr["axis1_agg"]["wdown_r_aligned"],
                "wdown_subspace": pr["axis1_agg"]["wdown_subspace"],
                "null_haar_wgate": pr["axis1_agg"]["null_haar_wgate"],
                "null_shuffled_r_wgate": pr["axis1_agg"]["null_shuffled_r_wgate"],
                "wgate_excess_over_haar_null": pr["axis1_agg"]["wgate_excess_over_haar_null"],
                "raw_wgate_max_cos": pr["axis1_agg"]["raw_wgate_max_cos"],
                "raw_wgate_direct_cos": pr["axis1_agg"]["raw_wgate_direct_cos"],
                "baseline_linear_cka_anchors": pr["axis1_agg"]["baseline_linear_cka_anchors"],
                "baseline_procrustes_bulk_cos_heldout": pr["axis1_agg"][
                    "baseline_procrustes_bulk_cos_heldout"
                ],
            }

    # --- Axis 2: Canonical `Llama -> Qwen` + Symmetrized Delta_Distill Paired Comparisons ---
    def _pair_id_for(a: str, b: str) -> str | None:
        pr = _find_pair(a, b)
        return pr["pair_id"] if pr is not None else None

    r1_pid = _pair_id_for("r1_llama", "r1_qwen")
    delta_distill_comparisons: dict[str, Any] = {}
    control_specs = (
        ("vs_base_pair", ("llama_base", "qwen_base")),
        ("vs_parent_math_base_pair", ("llama_base", "qwen_math_base")),
        ("vs_inst_pair", ("llama_inst", "qwen_inst")),
        ("vs_math_control_pair", ("openmath_llama", "qwen_math")),
        ("vs_tulu_inst_pair", ("tulu_llama", "qwen_inst")),
        ("vs_mismatch_r1llama_qmath", ("r1_llama", "qwen_math")),
        ("vs_mismatch_omllama_r1qwen", ("openmath_llama", "r1_qwen")),
        ("vs_onesided_r1llama_qinst", ("r1_llama", "qwen_inst")),
        ("vs_onesided_linst_r1qwen", ("llama_inst", "r1_qwen")),
    )
    if r1_pid is not None and r1_pid in axis2_pair_vecs:
        tv = axis2_pair_vecs[r1_pid]
        assert tv["direction"] == "llama->qwen", f"Target pair must be llama->qwen, got {tv['direction']}"
        geom_metrics = (
            ["cos", "norm_err_score", "cos_sym", "norm_err_score_sym"]
            + [f"cos_tail_k{int(k)}" for k in tail_ks]
            + [f"cos_tail_k{int(k)}_sym" for k in tail_ks]
        )
        for cmp_name, (ca_k, cb_k) in control_specs:
            cpid = _pair_id_for(ca_k, cb_k)
            if cpid is None or cpid not in axis2_pair_vecs:
                continue
            cv = axis2_pair_vecs[cpid]
            assert cv["direction"] == "llama->qwen", (
                f"DIRECTION ASYMMETRY VIOLATION: control {cpid} has direction {cv['direction']} != 'llama->qwen'"
            )
            cmp_block: dict[str, Any] = {
                "target_pair": r1_pid,
                "target_direction": tv["direction"],
                "control_pair": cpid,
                "control_direction": cv["direction"],
                "depth_avg_raw": {},
                "depth_avg_excess_did": {},
                "by_depth_raw": {},
                "by_depth_excess_did": {},
                "blackbox_raw": {},
                "blackbox_excess_did": {},
                "causal_transfer_raw": {},
                "causal_transfer_excess_did": {},
            }
            for dk in axis2_dkeys:
                cmp_block["by_depth_raw"][dk] = {
                    b_name: {
                        m: bootstrap_paired_diff_ci(
                            tv["by_depth"][dk][b_name][m],
                            cv["by_depth"][dk][b_name][m],
                            n_boot=n_boot,
                            seed=("dd_d_raw", cmp_name, dk, b_name, m),
                        )
                        for m in geom_metrics
                    }
                    for b_name in BATTERY_NAMES
                }
                cmp_block["by_depth_excess_did"][dk] = {
                    f"{probe_b}_minus_factual": {
                        m: bootstrap_excess_did_ci(
                            tv["by_depth"][dk][probe_b][m],
                            tv["by_depth"][dk]["factual_control"][m],
                            cv["by_depth"][dk][probe_b][m],
                            cv["by_depth"][dk]["factual_control"][m],
                            n_boot=n_boot,
                            seed=("dd_d_did", cmp_name, dk, probe_b, m),
                        )
                        for m in geom_metrics
                    }
                    for probe_b in ("reasoning_cot", "creative_idiosyncratic")
                }

            for b_name in BATTERY_NAMES:
                cmp_block["depth_avg_raw"][b_name] = {
                    m: bootstrap_paired_diff_ci(
                        tv["depth_avg"][b_name][m],
                        cv["depth_avg"][b_name][m],
                        n_boot=n_boot,
                        seed=("dd_raw", cmp_name, b_name, m),
                    )
                    for m in geom_metrics
                }
                cmp_block["blackbox_raw"][b_name] = {
                    m: bootstrap_paired_diff_ci(
                        tv["blackbox"][b_name][m],
                        cv["blackbox"][b_name][m],
                        n_boot=n_boot,
                        seed=("dd_bb", cmp_name, b_name, m),
                    )
                    for m in ("output_jsd", "output_js_sim", "output_sym_kl", "output_top1_agree")
                }
                if tv["causal"] and cv["causal"]:
                    cmp_block["causal_transfer_raw"][b_name] = {
                        m: bootstrap_paired_diff_ci(
                            tv["causal"][b_name][m],
                            cv["causal"][b_name][m],
                            n_boot=n_boot,
                            seed=("dd_causal", cmp_name, b_name, m),
                        )
                        for m in ("causal_kl", "causal_top1_agree", "causal_top1_prob_mass", "causal_kl_ab")
                    }

            for probe_b in ("reasoning_cot", "creative_idiosyncratic"):
                ex_key = f"{probe_b}_minus_factual"
                cmp_block["depth_avg_excess_did"][ex_key] = {
                    m: bootstrap_excess_did_ci(
                        tv["depth_avg"][probe_b][m],
                        tv["depth_avg"]["factual_control"][m],
                        cv["depth_avg"][probe_b][m],
                        cv["depth_avg"]["factual_control"][m],
                        n_boot=n_boot,
                        seed=("dd_did", cmp_name, probe_b, m),
                    )
                    for m in geom_metrics
                }
                cmp_block["blackbox_excess_did"][ex_key] = {
                    m: bootstrap_excess_did_ci(
                        tv["blackbox"][probe_b][m],
                        tv["blackbox"]["factual_control"][m],
                        cv["blackbox"][probe_b][m],
                        cv["blackbox"]["factual_control"][m],
                        n_boot=n_boot,
                        seed=("dd_bb_did", cmp_name, probe_b, m),
                    )
                    for m in ("output_jsd", "output_js_sim", "output_sym_kl", "output_top1_agree")
                }
                if tv["causal"] and cv["causal"]:
                    cmp_block["causal_transfer_excess_did"][ex_key] = {
                        m: bootstrap_excess_did_ci(
                            tv["causal"][probe_b][m],
                            tv["causal"]["factual_control"][m],
                            cv["causal"][probe_b][m],
                            cv["causal"]["factual_control"][m],
                            n_boot=n_boot,
                            seed=("dd_causal_did", cmp_name, probe_b, m),
                        )
                        for m in ("causal_kl", "causal_top1_agree", "causal_top1_prob_mass", "causal_kl_ab")
                    }
            delta_distill_comparisons[cmp_name] = cmp_block

    # --- 4-Edge Plaquette Holonomy across [0.50, 0.625, 0.75] (ZERO extra SVDs!) ---
    plaquette_results: dict[str, Any] = {}
    plaquette_avg_vecs: dict[str, dict[str, dict[str, np.ndarray]]] = {}
    available_set = set(model_keys)
    for p_name, cycle in CANONICAL_PLAQUETTES.items():
        if not all(k in available_set for k in cycle):
            continue
        by_depth_p: dict[str, Any] = {}
        vecs_by_d: dict[str, dict[str, dict[str, np.ndarray]]] = {}
        for dk in axis2_dkeys:
            res_p = compute_plaquette_holonomy(
                cycle,
                caches,
                dk,
                precomputed_edges=precomputed_plaquette_edges[dk],
                pca_basis_k0=pca_bases[cycle[0]][dk],
                tail_ks=tail_ks,
                n_boot=n_boot,
            )
            vecs_by_d[dk] = res_p.pop("_vecs")
            by_depth_p[dk] = res_p
        avg_p_vecs: dict[str, dict[str, np.ndarray]] = {}
        avg_p_summary: dict[str, Any] = {}
        for b_name in BATTERY_NAMES:
            m_keys = list(vecs_by_d[axis2_dkeys[0]][b_name].keys())
            avg_p_vecs[b_name] = {
                mk: np.mean(np.stack([vecs_by_d[dk][b_name][mk] for dk in axis2_dkeys], axis=0), axis=0)
                for mk in m_keys
            }
            avg_p_summary[b_name] = {
                mk: bootstrap_mean_ci(
                    avg_p_vecs[b_name][mk], n_boot=n_boot, seed=("plaq_avg", p_name, b_name, mk)
                )
                for mk in m_keys
            }
        plaquette_avg_vecs[p_name] = avg_p_vecs
        plaquette_results[p_name] = {
            "cycle": list(cycle),
            "spectral_fidelity_mean": float(
                np.mean([by_depth_p[dk]["spectral_fidelity"] for dk in axis2_dkeys])
            ),
            "skew_defect_mean": float(
                np.mean([by_depth_p[dk]["skew_defect"] for dk in axis2_dkeys])
            ),
            "depth_avg": avg_p_summary,
            "by_depth": by_depth_p,
        }

    plaquette_comparisons: dict[str, Any] = {}
    if "r1_distill_parent_matched" in plaquette_avg_vecs:
        r1_pv = plaquette_avg_vecs["r1_distill_parent_matched"]
        for ctrl_p in (
            "math_control_parent_matched",
            "cross_mismatch_r1_qmath_parent_matched",
            "cross_mismatch_om_rqwen_parent_matched",
            "instruct",
            "tulu_inst",
        ):
            if ctrl_p not in plaquette_avg_vecs:
                continue
            cpv = plaquette_avg_vecs[ctrl_p]
            plaquette_comparisons[f"r1_distill_parent_matched_vs_{ctrl_p}"] = {
                b_name: {
                    mk: bootstrap_paired_diff_ci(
                        r1_pv[b_name][mk],
                        cpv[b_name][mk],
                        n_boot=n_boot,
                        seed=("plaq_cmp", ctrl_p, b_name, mk),
                    )
                    for mk in r1_pv[b_name]
                }
                for b_name in BATTERY_NAMES
            }

    plaquette_gauge_invariance: dict[str, Any] | None = None
    if "instruct" in plaquette_results and "laundered_gauge_check" in plaquette_results:
        diff_spec = abs(
            plaquette_results["instruct"]["spectral_fidelity_mean"]
            - plaquette_results["laundered_gauge_check"]["spectral_fidelity_mean"]
        )
        diff_fid = max(
            abs(
                plaquette_results["instruct"]["depth_avg"][b]["loop_fidelity"]["mean"]
                - plaquette_results["laundered_gauge_check"]["depth_avg"][b]["loop_fidelity"]["mean"]
            )
            for b in BATTERY_NAMES
        )
        plaquette_gauge_invariance = {
            "abs_diff_spectral_fidelity": float(diff_spec),
            "max_abs_diff_loop_fidelity": float(diff_fid),
        }

    summary = {
        "stage2_elapsed_sec": float(time.perf_counter() - t0),
        "n_models": len(model_keys),
        "n_pairs": len(pairwise_records),
        "models": [s.__dict__ for s in specs],
        "lineage_notes": {
            "r1_qwen_parent": "Qwen/Qwen2.5-Math-7B (included as `qwen_math_base`; exact sibling control is `qwen_math` = Qwen/Qwen2.5-Math-7B-Instruct)",
            "r1_llama_parent": "NousResearch/Meta-Llama-3.1-8B (`llama_base`; exact sibling math control is `openmath_llama` = nvidia/OpenMath2-Llama3.1-8B)",
            "canonical_cross_family_direction": "All (Llama, Qwen) pairs enforced strictly `llama->qwen` AND accompanied by order-invariant symmetrized `*_sym = 0.5*(A->B + B->A)`.",
            "axis1_exact_sites": "W_gate aligned with pre-MLP `h_mid` (`site='pre_mlp'`); W_down aligned with `site='layer_output'`.",
        },
        "tokenization_audit_by_model": tokenization_audit_by_model,
        "axis1_weight_lineage": {
            "auroc_all_pairs": axis1_auroc_table,
            "auroc_same_dim_pairs": axis1_auroc_same_dim,
            "laundering_spotlight": laundering_spotlight,
        },
        "axis2_cross_family_distillation": {
            "metric_polarity": {
                "cos": "higher_is_more_similar",
                "cos_sym": "higher_is_more_similar",
                "norm_err_score": "higher_is_more_similar",
                "norm_err_score_sym": "higher_is_more_similar",
                "cos_tail_k64": "higher_is_more_similar",
                "cos_tail_k256": "higher_is_more_similar",
                "cka_full": "higher_is_more_similar",
                "tail_cka": "higher_is_more_similar",
                "causal_kl": "lower_is_more_similar",
                "causal_top1_agree": "higher_is_more_similar",
                "causal_top1_prob_mass": "higher_is_more_similar",
                "output_jsd": "lower_is_more_similar",
                "output_js_sim": "higher_is_more_similar",
                "output_sym_kl": "lower_is_more_similar",
                "output_top1_agree": "higher_is_more_similar",
                "holonomy_loop_fidelity": "higher_is_more_similar",
                "holonomy_defect": "lower_is_more_similar",
            },
            "delta_distill_comparisons": delta_distill_comparisons,
            "plaquette_holonomy": plaquette_results,
            "plaquette_comparisons": plaquette_comparisons,
            "plaquette_gauge_invariance": plaquette_gauge_invariance,
        },
    }
    assert_no_nan_inf(summary, "plato_dna_summary")
    return pairwise_records, summary


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Wave-2 Probe 2: Plato-DNA — 2-Axis Geometric Model Forensics (v2)"
    )
    p.add_argument("--out-dir", type=str, default="runs/wave2_plato_dna")
    p.add_argument("--cache-dir", type=str, default="/tmp/plato_dna_cache")
    p.add_argument("--models", type=str, default=None, help="Optional comma-separated subset of model keys")
    p.add_argument("--device", type=str, default="auto", help="auto | cuda | cpu")
    p.add_argument("--dtype", type=str, default="auto", help="auto | bfloat16 | float16 | float32")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--n-anchors", type=int, default=DEFAULT_N_ANCHORS, help="Full-rank Neutral Anchors (default 4500 > 4096)")
    p.add_argument("--anchor-source", type=str, default="auto", choices=("auto", "wikitext", "curated"))
    p.add_argument("--n-battery", type=int, default=DEFAULT_N_BATTERY)
    p.add_argument("--n-boot", type=int, default=DEFAULT_N_BOOT)
    p.add_argument("--topk-surface", type=int, default=DEFAULT_TOPK_SURFACE)
    p.add_argument("--chunk-size", type=int, default=1024)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--launder-seed", type=int, default=2026)
    p.add_argument(
        "--add-special-tokens",
        action="store_true",
        help="Include tokenizer special tokens/BOS (default False for uniform BOS-free parity across all models)",
    )
    p.add_argument("--overwrite-cache", action="store_true")
    p.add_argument("--no-lm-head-transfer", action="store_true")
    p.add_argument("--dryrun-synthetic", action="store_true")
    return p


def _print_headline_report(summary: Mapping[str, Any]) -> None:
    a1 = summary["axis1_weight_lineage"]
    a2 = summary["axis2_cross_family_distillation"]
    print("\n================ PLATO-DNA SUMMARY (v2) ================")
    print(
        f"Anchors: N={summary['prompt_audit']['n_anchors']} ({summary['prompt_audit']['anchor_source']}) "
        f"| add_special_tokens={summary['add_special_tokens']} "
        f"| Battery len ratio={summary['prompt_audit']['battery_length_ratio']:.3f}"
    )
    print("Axis 1 — Weight-Lineage & Anti-Laundering AUROC (all pairs):")
    for k, v in a1["auroc_all_pairs"].items():
        auc = v.get("auroc")
        auc_s = f"{auc:.4f}" if auc is not None else "N/A"
        print(f"  {k:42s}: AUROC = {auc_s}")

    print("\nAxis 1 — Laundering Stress-Test Spotlight (W_gate@pre_mlp vs Haar/Shuffled-R Null & Raw):")
    for label, row in a1["laundering_spotlight"].items():
        print(
            f"  {label:30s} | R-Wgate med={row['wgate_r_aligned']['median']:.3f} "
            f"(Haar={row['null_haar_wgate']['median']:.3f}, ShufR={row['null_shuffled_r_wgate']['median']:.3f}) "
            f"| Sub={row['wgate_subspace']['median']:.3f} "
            f"| Raw={row['raw_wgate_max_cos']['median']:.3f} "
            f"| CKA={row['baseline_linear_cka_anchors']:.3f}"
        )

    print("\nAxis 2 — Cross-Family Black-Box API Distillation (Canonical `llama->qwen` + Symmetrized):")
    first_tail_k = int(summary["tail_ks"][0]) if summary.get("tail_ks") else 64
    tail_key = f"cos_tail_k{first_tail_k}"
    for cmp_name, blk in a2["delta_distill_comparisons"].items():
        rc = blk["depth_avg_raw"]["reasoning_cot"]
        did = blk["depth_avg_excess_did"]["reasoning_cot_minus_factual"]
        bb = blk["blackbox_raw"]["reasoning_cot"]["output_jsd"]
        print(
            f"  {cmp_name:28s} [{blk['control_direction']}] | Reas cos Δ={rc['cos']['delta']:+.4f} "
            f"(sym={rc['cos_sym']['delta']:+.4f}, p={rc['cos']['p_value']:.4f}) "
            f"| Tail-k{first_tail_k} Δ={rc[tail_key]['delta']:+.4f} "
            f"| DiD(Reas-Fact)={did['cos']['did_delta']:+.4f} (sym={did['cos_sym']['did_delta']:+.4f}) "
            f"| BB-JSD Δ={bb['delta']:+.4f}"
        )

    if a2.get("plaquette_gauge_invariance") is not None:
        gi = a2["plaquette_gauge_invariance"]
        print(
            f"\n4-Edge Plaquette Gauge Invariance (`instruct` vs `laundered_gauge_check`): "
            f"spectral_diff={gi['abs_diff_spectral_fidelity']:.2e}, "
            f"loop_fid_diff={gi['max_abs_diff_loop_fidelity']:.2e}"
        )
    print("========================================================\n")


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    t_total = time.perf_counter()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    device = resolve_compute_device("cpu" if args.dryrun_synthetic and args.device == "auto" else args.device)
    dtype = torch.float32 if args.dryrun_synthetic else resolve_model_dtype(args.dtype, device)
    add_special_tokens = bool(args.add_special_tokens)

    if args.dryrun_synthetic:
        n_anchors = min(int(args.n_anchors), 160)
        n_battery = min(int(args.n_battery), 24)
        n_boot = min(int(args.n_boot), 150)
        tail_ks: tuple[int, ...] = (8, 24)
        anchor_source = "curated"
    else:
        n_anchors = int(args.n_anchors)
        n_battery = int(args.n_battery)
        n_boot = int(args.n_boot)
        tail_ks = DEFAULT_TAIL_KS
        anchor_source = str(args.anchor_source)

    anchors, batteries, prompt_audit = build_prompt_suites(
        n_anchors=n_anchors,
        n_battery=n_battery,
        anchor_source=anchor_source,
    )
    manifest_sha = prompt_audit["manifest_sha256"]
    resolved_anchor_source = prompt_audit["anchor_source"]

    synthetic_models: dict[str, tuple[nn.Module, Any]] | None = None
    synthetic_diag: dict[str, Any] | None = None

    if args.dryrun_synthetic:
        specs, synthetic_models, synthetic_diag = build_synthetic_plato_dna_suite(
            anchors,
            batteries,
            device=device,
            seed=int(args.seed),
            add_special_tokens=add_special_tokens,
        )
    else:
        if args.models:
            wanted = [k.strip() for k in args.models.split(",") if k.strip()]
            unknown = [k for k in wanted if k not in ROSTER_BY_KEY]
            if unknown:
                raise ValueError(f"Unknown model keys in --models: {unknown}; valid={list(ROSTER_BY_KEY)}")
            specs = [ROSTER_BY_KEY[k] for k in wanted]
        else:
            specs = list(REAL_MODEL_ROSTER)

    stage1_meta = run_stage1_extract_caches(
        specs,
        anchors,
        batteries,
        manifest_sha,
        resolved_anchor_source,
        cache_dir=cache_dir,
        device=device,
        dtype=dtype,
        batch_size=int(args.batch_size),
        add_special_tokens=add_special_tokens,
        topk_surface=int(args.topk_surface),
        overwrite_cache=bool(args.overwrite_cache or args.dryrun_synthetic),
        save_lm_head=not bool(args.no_lm_head_transfer),
        synthetic_models=synthetic_models,
        launder_seed=int(args.launder_seed),
    )

    if synthetic_models is not None:
        synthetic_models.clear()
        gc.collect()

    pairwise_records, stage2_summary = run_stage2_forensics(
        specs,
        cache_dir,
        device=device,
        tail_ks=tail_ks,
        n_boot=n_boot,
        chunk_size=int(args.chunk_size),
    )

    full_summary: dict[str, Any] = {
        "probe": "wave2_plato_dna",
        "schema_version": CACHE_SCHEMA_VERSION,
        "dryrun_synthetic": bool(args.dryrun_synthetic),
        "device": str(device),
        "dtype": str(dtype),
        "add_special_tokens": bool(add_special_tokens),
        "axis1_depth_fracs": list(AXIS1_DEPTH_FRACS),
        "axis2_depth_fracs": list(AXIS2_DEPTH_FRACS),
        "tail_ks": list(tail_ks),
        "n_boot": int(n_boot),
        "seed": int(args.seed),
        "launder_seed": int(args.launder_seed),
        "prompt_audit": prompt_audit,
        "stage1": {
            "elapsed_sec": stage1_meta["elapsed_sec"],
            "launder_checks": stage1_meta["launder_checks"],
            "synthetic_diag": synthetic_diag,
        },
        "total_elapsed_sec": float(time.perf_counter() - t_total),
        **stage2_summary,
    }
    assert_no_nan_inf(full_summary, "full_summary")

    summary_path = out_dir / "plato_dna_summary.json"
    pairwise_path = out_dir / "plato_dna_pairwise.jsonl"
    atomic_write_json(summary_path, full_summary)
    atomic_write_jsonl(pairwise_path, pairwise_records)

    _print_headline_report(full_summary)
    print(f"Saved summary  -> {summary_path}")
    print(f"Saved pairwise -> {pairwise_path} ({len(pairwise_records)} pairs)")
    return full_summary


if __name__ == "__main__":
    main()
