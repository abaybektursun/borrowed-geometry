"""U1: Attribution-Faithfulness Circularity & the Two-Site Basis Law."""

from __future__ import annotations

from .attribution_selectors import (
    SIGNED_GRAD_SELECTORS,
    SUPPORTED_SELECTORS,
    SelectorSignals,
    compute_selector_arms,
    evaluate_relp_per_pert_check,
)
from .basis_algebra import (
    LinearizedPostFFNBasis,
    U1BasisContext,
    materialize_orthogonal_matrix,
    rmsnorm_jvp_fp32,
    rmsnorm_vjp_fp32,
    sample_matched_pure_noise_delta_c,
    solve_min_norm_dict_coords,
)
from .relp_autograd import (
    VALID_RELP_ATTN_MODES,
    apply_softcap_relp,
    relp_context,
    verify_relp_euler_conservation,
)
from .schema import (
    U1_SCHEMA_VERSION,
    PrecomputedPromptGrade,
    bessel_alpha_k,
    compute_empirical_frame_metrics,
    compute_mean_centered_logits,
    grade_logits_u1,
    paired_odd_even,
    predict_theorem1_star_cosine,
    summarize_paired_arm,
)
from .suffix_engine import (
    VALID_OBJECTIVES,
    VALID_QUADRATURES,
    U1SuffixEvaluator,
)

__all__ = [
    "U1_SCHEMA_VERSION",
    "PrecomputedPromptGrade",
    "bessel_alpha_k",
    "predict_theorem1_star_cosine",
    "compute_empirical_frame_metrics",
    "compute_mean_centered_logits",
    "grade_logits_u1",
    "paired_odd_even",
    "summarize_paired_arm",
    "VALID_RELP_ATTN_MODES",
    "apply_softcap_relp",
    "relp_context",
    "verify_relp_euler_conservation",
    "LinearizedPostFFNBasis",
    "U1BasisContext",
    "materialize_orthogonal_matrix",
    "rmsnorm_jvp_fp32",
    "rmsnorm_vjp_fp32",
    "sample_matched_pure_noise_delta_c",
    "solve_min_norm_dict_coords",
    "VALID_OBJECTIVES",
    "VALID_QUADRATURES",
    "U1SuffixEvaluator",
    "SIGNED_GRAD_SELECTORS",
    "SUPPORTED_SELECTORS",
    "SelectorSignals",
    "compute_selector_arms",
    "evaluate_relp_per_pert_check",
]
