"""CPU dry smoke & resume-idempotence tests for Exp 11B Master Runner."""
from __future__ import annotations

import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from studies.borrowed_geometry.experiments import exp11b_compiler_closure as exp11b


def _assert_all_finite(obj: Any, path_str: str) -> None:
    if isinstance(obj, float):
        assert math.isfinite(obj), f"Non-finite float {obj!r} in {path_str}"
    elif isinstance(obj, dict):
        for k, v in obj.items():
            # run_causal_head_knockout_on_task intentionally returns +/-inf z_score
            # when all layer-matched random draws are identical (random_std == 0) in tiny dry models.
            if k == "z_score" and isinstance(v, float) and math.isinf(v):
                assert float(obj.get("random_std", 1.0)) <= 1e-12, (
                    f"Unexpected inf z_score with nonzero random_std in {path_str}.{k}"
                )
                continue
            _assert_all_finite(v, f"{path_str}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _assert_all_finite(v, f"{path_str}[{i}]")


def test_exp11b_all_five_phases_dry_and_resume(tmp_path: Path) -> None:
    """Run all 5 phases across all 5 models in CPU --dry mode (<20s), then verify --resume idempotency."""
    out_dir = tmp_path / "exp11b_dry_all"
    script_path = Path(exp11b.__file__).resolve()

    cmd = [
        sys.executable,
        str(script_path),
        "--dry",
        "--device",
        "cpu",
        "--dtype",
        "float32",
        "--out-dir",
        str(out_dir),
    ]
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    elapsed_run = time.perf_counter() - t0
    assert proc.returncode == 0, (
        f"Exp 11B dry run failed (rc={proc.returncode})\n"
        f"STDOUT:\n{proc.stdout[-2500:]}\nSTDERR:\n{proc.stderr[-2500:]}"
    )
    assert elapsed_run < 20.0, f"Exp 11B 5-phase dry run took {elapsed_run:.2f}s (expected < 20.0s)"

    # 1. Summary
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["status"] == "completed"
    assert summary["completed_phases"] == ["pretrain", "transfer", "ablation", "stitch", "robotics"]

    # 2. Phase 1: pretrain JSONs, live curves, compact bf16 ckpts
    for name in exp11b.ALL_MODELS:
        pre_json = out_dir / "compiler" / f"pretrain_{name}.json"
        curve_jsonl = out_dir / "compiler" / f"curve_{name}.jsonl"
        ckpt_pt = out_dir / "ckpts" / f"compiler_{name}.pt"
        state_pt = out_dir / "ckpts" / f"compiler_{name}_state.pt"
        assert pre_json.is_file(), f"Missing {pre_json}"
        assert curve_jsonl.is_file(), f"Missing {curve_jsonl}"
        assert ckpt_pt.is_file(), f"Missing {ckpt_pt}"
        assert not state_pt.exists(), f"Stale state checkpoint not cleaned up: {state_pt}"

        pre_data = json.loads(pre_json.read_text(encoding="utf-8"))
        assert "probe" in pre_data
        assert "agg_probe" in pre_data
        for key in (
            "recommended_cut_layer",
            "max_prev",
            "min_P_max_ind",
            "assoc_query_acc",
            "noisy_majority_acc",
            "multi_key_vote_acc",
            "mean_prior_occ_attn_entropy",
        ):
            assert key in pre_data, f"Missing {key} in {pre_json}"

        curve_rows = [
            json.loads(ln)
            for ln in curve_jsonl.read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        assert len(curve_rows) >= 2, f"Expected >=2 curve rows in {curve_jsonl}"
        for row in curve_rows:
            for key in (
                "step",
                "loss",
                "max_prev",
                "min_P_max_ind",
                "noisy_majority_acc",
                "multi_key_vote_acc",
                "mean_prior_occ_attn_entropy",
            ):
                assert key in row, f"Missing {key} in curve row of {curve_jsonl}"

    # 3. Phase 2: transfer JSONs & adapter ckpts (5 models + 2 row_shuffle controls)
    expected_transfer_variants = list(exp11b.ALL_MODELS) + [
        "ar_multi_key_vote_row_shuffle",
        "ar_assoc_d1024_row_shuffle",
    ]
    for mname in expected_transfer_variants:
        for tk in exp11b.TRANSFER_TASKS:
            tr_json = out_dir / "compiler" / f"transfer_{mname}_{tk}.json"
            ad_ckpt = out_dir / "ckpts" / f"adapter_{mname}_{tk}.pt"
            assert tr_json.is_file(), f"Missing {tr_json}"
            assert ad_ckpt.is_file(), f"Missing {ad_ckpt}"
            tr_data = json.loads(tr_json.read_text(encoding="utf-8"))
            assert tr_data["slice_start"] == 0
            assert tr_data["slice_end"] == 2
            assert "final_eval" in tr_data

    # 4. Phase 3: causal head knockout
    ab_path = out_dir / "ablation" / "causal_head_knockout.json"
    assert ab_path.is_file(), f"Missing {ab_path}"
    ab_data = json.loads(ab_path.read_text(encoding="utf-8"))
    assert ab_data["top_ks"] == [1, 2, 4]
    assert ab_data["n_random_draws"] == 5
    for mname, tasks in exp11b.ABLATION_TARGETS:
        assert mname in ab_data["entries"], f"Missing ablation model {mname}"
        for tk in tasks:
            entry = ab_data["entries"][mname][tk]
            assert "baseline_mse" in entry
            assert "results_by_k" in entry
            for k_str in ("1", "2", "4"):
                k_entry = entry["results_by_k"][k_str]
                assert "ablated_mse" in k_entry
                assert "random_mean" in k_entry
                assert "z_score" in k_entry
                assert len(k_entry["random_mses"]) == 5

    # 5. Phase 4: 3-way zero-MLP crystal stitch
    stitch_checks = (
        ("exp11b_to_qwen7b_attn_only.json", True, [10, 17]),
        ("exp11b_to_protgpt2.json", False, [12, 19]),
    )
    for fname, expected_zero_mlp, expected_bounds in stitch_checks:
        st_path = out_dir / "stitch" / fname
        assert st_path.is_file(), f"Missing {st_path}"
        st_data = json.loads(st_path.read_text(encoding="utf-8"))
        assert st_data["zero_mlp"] is expected_zero_mlp
        assert st_data["slice_bounds"] == expected_bounds
        for sname in exp11b.ALL_MODELS:
            assert sname in st_data["pairs"], f"Missing stitch model {sname} in {fname}"
            for tk in ("c1a", "c2"):
                entry = st_data["pairs"][sname][tk]["stitch"]
                for direction in ("a_to_b", "b_to_a"):
                    assert direction in entry
                    assert "stitched_metric" in entry[direction]
                    for ctrl in ("bypass_first_half", "bypass_second_half", "episode_shuffled"):
                        assert ctrl in entry[direction]["controls"]

    # 6. Phase 5: CL-Arm2Link robotics closure
    assert (out_dir / "robotics" / "arm2link_baselines.json").is_file()
    for rname in exp11b.ROBOTICS_MODELS:
        rpath = out_dir / "robotics" / f"arm2link_{rname}.json"
        assert rpath.is_file(), f"Missing {rpath}"
        rdata = json.loads(rpath.read_text(encoding="utf-8"))
        assert rdata["env_name"] == "arm2link"
        assert "post_shock_rmse" in rdata["metrics"]

    # 7. Finiteness across all JSONs
    for jp in sorted(out_dir.rglob("*.json")):
        _assert_all_finite(json.loads(jp.read_text(encoding="utf-8")), str(jp.relative_to(out_dir)))

    # 8. Re-run with --resume and verify instant idempotent skip
    t_res = time.perf_counter()
    rc_resume = exp11b.main(
        [
            "--dry",
            "--resume",
            "--device",
            "cpu",
            "--dtype",
            "float32",
            "--out-dir",
            str(out_dir),
        ]
    )
    elapsed_resume = time.perf_counter() - t_res
    assert rc_resume == 0
    assert elapsed_resume < 1.5, f"--resume took {elapsed_resume:.2f}s (expected < 1.5s)"


def test_exp11b_mid_training_state_resume(tmp_path: Path) -> None:
    """Verify --resume picks up mid-training from ckpts/compiler_{name}_state.pt."""
    import torch
    from studies.borrowed_geometry.lib.exp11_compiler import train_compiler_v3

    out_dir = tmp_path / "exp11b_mid_resume"
    compiler_dir = out_dir / "compiler"
    ckpt_dir = out_dir / "ckpts"
    compiler_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    name = "ar_noisy_majority"
    stream_name, objective, width_tier, seed = exp11b.MODEL_SPECS_MAP[name]
    cfg = exp11b._compiler_cfg_for_width(width_tier, dry=True)

    # Simulate an interrupted run at step 1 of 2
    train_compiler_v3(
        cfg,
        stream_name=stream_name,
        objective=objective,
        total_tokens=2 * 4 * cfg.max_seq_len,
        batch_size=4,
        lr=exp11b._lr_for_width(width_tier),
        device="cpu",
        dtype=torch.float32,
        seed=seed,
        verbose=False,
        eval_batches=1,
        ckpt_dir=compiler_dir,
        ckpt_every=1,
        run_name=name,
        stop_at_step=1,
        probe_kwargs=exp11b._probe_kwargs(dry=True),
        agg_probe_kwargs=exp11b._agg_probe_kwargs(dry=True, seq_len=cfg.max_seq_len),
    )
    (compiler_dir / f"ckpt_{name}.pt").replace(ckpt_dir / f"compiler_{name}_state.pt")
    assert (ckpt_dir / f"compiler_{name}_state.pt").is_file()
    assert not (compiler_dir / f"pretrain_{name}.json").is_file()

    rc = exp11b.main(
        [
            "--dry",
            "--resume",
            "--device",
            "cpu",
            "--dtype",
            "float32",
            "--phases",
            "pretrain",
            "--models",
            name,
            "--out-dir",
            str(out_dir),
        ]
    )
    assert rc == 0
    assert (ckpt_dir / f"compiler_{name}.pt").is_file()
    assert not (ckpt_dir / f"compiler_{name}_state.pt").is_file()
    pre_data = json.loads((compiler_dir / f"pretrain_{name}.json").read_text(encoding="utf-8"))
    assert pre_data["metrics"]["completed_steps"] == 2
    curve_rows = [
        json.loads(ln)
        for ln in (compiler_dir / f"curve_{name}.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    assert [r["step"] for r in curve_rows] == [1, 2]


def test_exp11b_resume_at_exact_final_step_boundary(tmp_path: Path) -> None:
    """Verify --resume succeeds when state ckpt is already at n_steps but pretrain JSON was not yet written."""
    import torch
    from studies.borrowed_geometry.lib.exp11_compiler import train_compiler_v3

    out_dir = tmp_path / "exp11b_final_boundary"
    compiler_dir = out_dir / "compiler"
    ckpt_dir = out_dir / "ckpts"
    compiler_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    name = "ar_iid_d1024"
    stream_name, objective, width_tier, seed = exp11b.MODEL_SPECS_MAP[name]
    cfg = exp11b._compiler_cfg_for_width(width_tier, dry=True)

    # Simulate crash right after step 2/2 state save, before pretrain_{name}.json is written
    train_compiler_v3(
        cfg,
        stream_name=stream_name,
        objective=objective,
        total_tokens=2 * 4 * cfg.max_seq_len,
        batch_size=4,
        lr=exp11b._lr_for_width(width_tier),
        device="cpu",
        dtype=torch.float32,
        seed=seed,
        verbose=False,
        eval_batches=1,
        ckpt_dir=compiler_dir,
        ckpt_every=1,
        run_name=name,
        stop_at_step=2,
        probe_kwargs=exp11b._probe_kwargs(dry=True),
        agg_probe_kwargs=exp11b._agg_probe_kwargs(dry=True, seq_len=cfg.max_seq_len),
    )
    (compiler_dir / f"ckpt_{name}.pt").replace(ckpt_dir / f"compiler_{name}_state.pt")
    assert not (compiler_dir / f"pretrain_{name}.json").is_file()

    rc = exp11b.main(
        [
            "--dry",
            "--resume",
            "--device",
            "cpu",
            "--dtype",
            "float32",
            "--phases",
            "pretrain",
            "--models",
            name,
            "--out-dir",
            str(out_dir),
        ]
    )
    assert rc == 0
    assert (ckpt_dir / f"compiler_{name}.pt").is_file()
    assert (compiler_dir / f"pretrain_{name}.json").is_file()
    assert not (ckpt_dir / f"compiler_{name}_state.pt").is_file()
