"""Unit tests for Exp 19E: Serving Silent-Failure Regimes, 5-Seed Stability & n=256 Confirmation."""
from __future__ import annotations

from pathlib import Path
import torch

from studies.borrowed_geometry.experiments.exp19e_serving_bugs_and_stability import (
    SERVING_REGIMES,
    _make_dry_model,
    apply_serving_regime,
    run_part_confirm,
    run_part_serving,
    run_part_stability,
)


def test_exp19e_all_serving_regimes_restore_exact_state():
    dev = torch.device("cpu")
    model, _ = _make_dry_model(dev)
    x = torch.randint(2, 250, (1, 16))
    with torch.no_grad():
        base_logits = model(x).logits.clone()

    for reg in SERVING_REGIMES:
        with apply_serving_regime(model, reg):
            with torch.no_grad():
                cur_logits = model(x).logits.clone()
            if reg != "clean_bf16":
                assert float((cur_logits - base_logits).abs().max().item()) > 1e-6, f"{reg} had zero effect!"
        with torch.no_grad():
            restored = model(x).logits.clone()
        diff = float((restored - base_logits).abs().max().item())
        assert diff == 0.0, f"{reg} leaked state after exit: max diff={diff}"


def test_exp19e_dry_end_to_end(tmp_path: Path):
    dev = torch.device("cpu")
    s1 = run_part_stability(tmp_path, device=dev, compute_dtype=torch.float32, s3_sync_prefix=None, dry=True)
    assert "dry_bf16" in s1["records"]
    assert s1["records"]["dry_bf16"]["mchi_sd"] >= 0.0

    s2 = run_part_serving(tmp_path, device=dev, compute_dtype=torch.float32, s3_sync_prefix=None, dry=True)
    assert len(s2["records"]) == len(SERVING_REGIMES)
    assert all("delta_mchi" in r and "gate" in r for r in s2["records"])

    s3 = run_part_confirm(tmp_path, device=dev, compute_dtype=torch.float32, s3_sync_prefix=None, dry=True)
    assert len(s3["records"]) == 1
    assert (tmp_path / "part1_stability.json").exists()
    assert (tmp_path / "part2_serving_bugs.json").exists()
    assert (tmp_path / "part3_confirm_n256.json").exists()

    # Exercise CLI main() wiring end-to-end
    from studies.borrowed_geometry.experiments.exp19e_serving_bugs_and_stability import main as exp19e_main
    rc = exp19e_main(["--out-dir", str(tmp_path / "cli_dry"), "--parts", "stability", "--device", "cpu", "--dtype", "float32", "--dry"])
    assert rc == 0
    assert (tmp_path / "cli_dry" / "summary.json").exists()
