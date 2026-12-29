"""CPU unit tests reproducing Codex's 8-neuron shortfall test and verifying clean Policy 1 & Policy 2."""
from __future__ import annotations

import torch

from studies.clean_neuron_evolution.v5_physics.v5_2_e3_clean_exclusion_and_parity_bridge import (
    build_clean_policy_mask_fp32,
)


def test_codex_8_neuron_shortfall_symmetric_exclusion_zeros_all_arms() -> None:
    """Reproduce Codex's exact 8-neuron shortfall pattern `11111000` (5 > 8//2 = 4):
    Under Policy 1 (`symmetric_exclusion`), EVERY arm (zone1, zone2_all, zone2_postnorm,
    random_92.2) MUST select ZERO neurons on the shortfall token and have 0 original Zone-1 leakage."""
    m_orig = torch.tensor(
        [
            [True, True, True, True, True, False, False, False],   # shortfall: k=5 > 4
            [True, False, False, False, False, False, False, False],  # normal: k=1 <= 4
        ],
        dtype=torch.bool,
    )

    for arm in ("zone1", "zone2_all", "zone2_postnorm", "random_92.2"):
        m_f, diag = build_clean_policy_mask_fp32(m_orig, policy="symmetric_exclusion", arm=arm, problem_id="p0", layer_idx=0, seed=42)
        assert diag["n_ineligible_tokens"] == 1
        assert diag["n_mask_ones_on_ineligible"] == 0
        # Row 0 (shortfall) MUST be all zeros for EVERY arm!
        assert float(m_f[0].sum().item()) == 0.0
        if arm == "zone1":
            assert float(m_f[1].sum().item()) == 1.0
        else:
            assert float(m_f[1].sum().item()) == 7.0
        if arm in ("zone2_all", "zone2_postnorm"):
            assert diag["overlap_with_orig_z1"] == 0


def test_unfiltered_partition_has_zero_original_zone1_leakage() -> None:
    """Under Policy 2 (`unfiltered_partition`), zone1 + zone2_all partition ALL 8 neurons cleanly
    even on shortfall rows, with strictly 0 original Zone-1 entries in zone2_all."""
    m_orig = torch.tensor(
        [
            [True, True, True, True, True, False, False, False],
            [True, False, False, False, False, False, False, False],
        ],
        dtype=torch.bool,
    )
    m1, d1 = build_clean_policy_mask_fp32(m_orig, policy="unfiltered_partition", arm="zone1", problem_id="p0", layer_idx=0)
    m2, d2 = build_clean_policy_mask_fp32(m_orig, policy="unfiltered_partition", arm="zone2_all", problem_id="p0", layer_idx=0)
    assert d1["n_ineligible_tokens"] == 0
    assert d2["overlap_with_orig_z1"] == 0
    assert torch.equal((m1 + m2), torch.ones_like(m1))
    assert float(m1[0].sum().item()) == 5.0
    assert float(m2[0].sum().item()) == 3.0
