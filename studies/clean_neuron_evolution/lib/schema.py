"""Canonical schema & interface contract for studies/clean_neuron_evolution.

All modules (lib/mlp_adapter.py, lib/decomposition.py, lib/ward_geometry.py,
lib/stats.py, lib/banks.py) and experiment runners import from this contract.
All numerical math is strictly fp32 (activations/hooks/KL) or fp64 (SVDs/Procrustes).
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Dict, List, Literal, Optional, Sequence, Tuple
import numpy as np


ArchKind = Literal["swiglu", "gelu_bias"]
ModelFamily = Literal["olmo3", "olmo2", "gpt_neox"]
PoleSign = Literal[1, -1]


@dataclass(frozen=True)
class NeuronPole:
    layer: int
    neuron: int
    sign: PoleSign  # +1 or -1

    @property
    def label(self) -> str:
        s = "+" if self.sign > 0 else "-"
        return f"L{self.layer:02d}N{self.neuron}{s}"


@dataclass
class MLPWeightsFP32:
    """Single-neuron MLP input weights in fp32 (Pre-LN gain/bias folded if applicable)."""
    arch: ArchKind
    # GELU: w_in [d_model], b_in scalar
    w_in: Optional[np.ndarray] = None
    b_in: float = 0.0
    # SwiGLU: w_g [d_model], w_u [d_model]
    w_g: Optional[np.ndarray] = None
    w_u: Optional[np.ndarray] = None


@dataclass
class ShapleyDecomposition:
    """Exact 2-player (and SwiGLU 3-player/4-way) fp32 activation change decomposition."""
    delta_a: np.ndarray          # [N] total a(W2, h2) - a(W1, h1)
    delta_weight: np.ndarray     # [N] 2-player Shapley weight term
    delta_upstream: np.ndarray   # [N] 2-player Shapley upstream term
    interaction: np.ndarray      # [N] f(W2,h2)-f(W2,h1)-f(W1,h2)+f(W1,h1)
    closure_err: float           # max |delta_weight + delta_upstream - delta_a|
    r_frozen: np.ndarray         # [N] (f(W1,h2) - f(W1,h1)) / (delta_a + eps)
    # Optional SwiGLU 4-way exact bilinear midpoint terms (None for GELU):
    delta_wt_g: Optional[np.ndarray] = None
    delta_wt_u: Optional[np.ndarray] = None
    delta_up_g: Optional[np.ndarray] = None
    delta_up_u: Optional[np.ndarray] = None
    # Optional cosine-angle vs scale decomposition:
    delta_cos: Optional[np.ndarray] = None
    delta_scale: Optional[np.ndarray] = None


@dataclass
class BirthTestResult:
    """Threshold-free sup-F hinge-break & structured-twin birth comparison."""
    pole: str
    cluster_id: int
    t_birth: int                 # detected on D_birth (-1 if never born)
    f_break_real: float          # evaluated on D_eval
    f_break_rand_twin: float     # mean over random same-size twins
    f_break_dt_twin: float       # mean over distinct-token twins
    delta_birth_rand: float      # real - rand_twin
    delta_birth_dt: float        # real - dt_twin


@dataclass
class CausalAblationResult:
    """Exact fp32 marked-token-only causal driver sharing & KL horizon."""
    pole: str
    mode_src: int
    mode_tgt: int
    i_marked_zero: float         # 1 - E[a_tgt | do(U_src=0 at t*)] / E[a_tgt]
    i_marked_mean: float         # 1 - E[a_tgt | do(U_src=mean at t*)] / E[a_tgt]
    i_null_rand_neuron: float    # same U_src evaluated on random neuron j'
    i_null_off_token_kl: float   # off-token ablation KL gate (< 0.01 required)
    kl_immediate: float          # KL at t*
    kl_horizon_8: float          # mean KL over [t*, t*+8]
    lineage_tier: Literal["L1", "L2", "L3"]


@dataclass
class StageSummary:
    """Canonical summary written atomically by every experiment stage."""
    study: str
    stage: str
    model_id: str
    n_neurons: int
    n_checkpoints: int
    gates: Dict[str, bool]
    metrics: Dict[str, float]
    cis: Dict[str, Tuple[float, float]]
    metadata: Dict[str, object]

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)
