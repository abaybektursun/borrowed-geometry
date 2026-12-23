"""CPU dry smoke & resume-idempotence tests for Exp 10B Master Runner."""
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

from studies.borrowed_geometry.experiments import exp10b_compiler_stage2 as exp10b


def _assert_all_finite(obj: Any, path_str: str) -> None:
    if isinstance(obj, float):
        assert math.isfinite(obj), f"Non-finite float {obj!r} in {path_str}"
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _assert_all_finite(v, f"{path_str}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _assert_all_finite(v, f"{path_str}[{i}]")


def test_exp10b_pretrain_transfer_dry_and_resume(tmp_path: Path) -> None:
    out_dir = tmp_path / "exp10b_dry_pt"
    script_path = Path(exp10b.__file__).resolve()
    models = ("ar_uniform_span_copy", "ar_iid_unif")

    # 1. Run pretrain + transfer via CLI subprocess on CPU
    cmd = [
        sys.executable,
        str(script_path),
        "--dry",
        "--device",
        "cpu",
        "--dtype",
        "float32",
        "--phases",
        "pretrain,transfer",
        "--models",
        ",".join(models),
        "--out-dir",
        str(out_dir),
    ]
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    elapsed_run = time.perf_counter() - t0
    assert proc.returncode == 0, (
        f"Exp 10B dry run failed (rc={proc.returncode})\n"
        f"STDOUT:\n{proc.stdout[-2000:]}\nSTDERR:\n{proc.stderr[-2000:]}"
    )
    assert elapsed_run < 20.0, f"Dry run took {elapsed_run:.2f}s (expected < 20.0s)"

    # 2. Verify summary, pretrain JSONs, bf16 ckpts, live curves, and per-task transfer JSONs
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["status"] == "completed"
    assert summary["completed_phases"] == ["pretrain", "transfer"]

    for name in models:
        pre_json = out_dir / "compiler" / f"pretrain_{name}.json"
        curve_jsonl = out_dir / "compiler" / f"curve_{name}.jsonl"
        ckpt_pt = out_dir / "ckpts" / f"compiler_{name}.pt"
        assert pre_json.is_file(), f"Missing {pre_json}"
        assert curve_jsonl.is_file(), f"Missing {curve_jsonl}"
        assert ckpt_pt.is_file(), f"Missing {ckpt_pt}"

        pre_data = json.loads(pre_json.read_text(encoding="utf-8"))
        assert "recommended_cut_layer" in pre_data
        assert "probe" in pre_data
        assert "ov_ablation_loss_delta" in pre_data["probe"]
        assert "overwrite_acc" in pre_data["probe"]
        assert "assoc_query_acc" in pre_data["probe"]

        curve_lines = [ln for ln in curve_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(curve_lines) >= 2, f"Expected >=2 live curve rows in {curve_jsonl}"
        for ln in curve_lines:
            row = json.loads(ln)
            for key in ("step", "loss", "max_prev", "min_P_max_ind", "assoc_query_acc", "overwrite_acc"):
                assert key in row

        for tk in exp10b.TRANSFER_TASKS:
            tr_json = out_dir / "compiler" / f"transfer_{name}_{tk}.json"
            ad_ckpt = out_dir / "ckpts" / f"adapter_{name}_{tk}.pt"
            assert tr_json.is_file(), f"Missing {tr_json}"
            assert ad_ckpt.is_file(), f"Missing {ad_ckpt}"
            tr_data = json.loads(tr_json.read_text(encoding="utf-8"))
            assert tr_data["slice_start"] == 0
            assert tr_data["slice_end"] == 2
            assert "final_eval" in tr_data

    # 3. Validate all JSONs are finite
    for jp in sorted(out_dir.rglob("*.json")):
        _assert_all_finite(json.loads(jp.read_text(encoding="utf-8")), str(jp.relative_to(out_dir)))

    # 4. Re-run with --resume and verify instant skip / idempotency
    t_res = time.perf_counter()
    rc = exp10b.main(
        [
            "--dry",
            "--resume",
            "--device",
            "cpu",
            "--dtype",
            "float32",
            "--phases",
            "pretrain,transfer",
            "--models",
            ",".join(models),
            "--out-dir",
            str(out_dir),
        ]
    )
    elapsed_resume = time.perf_counter() - t_res
    assert rc == 0
    assert elapsed_resume < 1.5, f"--resume took {elapsed_resume:.2f}s (expected < 1.5s)"


def test_exp10b_all_four_phases_dry(tmp_path: Path) -> None:
    """Verify all 4 phases (pretrain, transfer, stitch, robotics) + row_shuffle + bidir on CPU."""
    out_dir = tmp_path / "exp10b_dry_all"
    models = ("ar_hybrid_compiler", "mlm_hybrid_compiler")

    rc = exp10b.main(
        [
            "--dry",
            "--device",
            "cpu",
            "--dtype",
            "float32",
            "--phases",
            "pretrain,transfer,stitch,robotics",
            "--models",
            ",".join(models),
            "--out-dir",
            str(out_dir),
        ]
    )
    assert rc == 0

    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["status"] == "completed"
    assert summary["completed_phases"] == ["pretrain", "transfer", "stitch", "robotics"]

    # Transfer variants: causal models get TRANSFER_TASKS; mlm_hybrid_bidir gets leak-free BIDIR_TRANSFER_TASKS only
    for mname in ("ar_hybrid_compiler", "mlm_hybrid_compiler", "ar_hybrid_row_shuffle"):
        for tk in exp10b.TRANSFER_TASKS:
            assert (out_dir / "compiler" / f"transfer_{mname}_{tk}.json").is_file()
    for tk in exp10b.BIDIR_TRANSFER_TASKS:
        assert (out_dir / "compiler" / f"transfer_mlm_hybrid_bidir_{tk}.json").is_file()
    for leaky_tk in ("c1a", "c2", "l4b", "p2"):
        assert not (out_dir / "compiler" / f"transfer_mlm_hybrid_bidir_{leaky_tk}.json").exists()

    # Verify unused target row_shuffle adapters were NOT trained
    for target_tag in ("qwen_7b", "protgpt2"):
        for tk in ("c1a", "c2"):
            assert (out_dir / "ckpts" / f"target_{target_tag}_{tk}_pretrained.pt").is_file()
            assert not (out_dir / "ckpts" / f"target_{target_tag}_{tk}_row_shuffle.pt").exists()

    # Stitch outputs with bidirectional directions + 3 controls
    for fname in ("stage2_to_qwen_7b.json", "stage2_to_protgpt2.json"):
        st_path = out_dir / "stitch" / fname
        assert st_path.is_file(), f"Missing {st_path}"
        st_data = json.loads(st_path.read_text(encoding="utf-8"))
        for sname in ("ar_hybrid_compiler", "mlm_hybrid_compiler", "ar_hybrid_row_shuffle"):
            assert sname in st_data["pairs"]
            for tk in ("c1a", "c2"):
                entry = st_data["pairs"][sname][tk]["stitch"]
                for direction in ("a_to_b", "b_to_a"):
                    assert direction in entry
                    assert "stitched_metric" in entry[direction]
                    assert "controls" in entry[direction]
                    for ctrl in ("bypass_first_half", "bypass_second_half", "episode_shuffled"):
                        assert ctrl in entry[direction]["controls"]

    # Robotics outputs (CL-Arm2Link only)
    assert (out_dir / "robotics" / "arm2link_baselines.json").is_file()
    for rname in ("ar_hybrid_compiler", "ar_hybrid_row_shuffle"):
        rpath = out_dir / "robotics" / f"arm2link_{rname}.json"
        assert rpath.is_file(), f"Missing {rpath}"
        rdata = json.loads(rpath.read_text(encoding="utf-8"))
        assert rdata["env_name"] == "arm2link"
        assert "post_shock_rmse" in rdata["metrics"]

    # Instant resume across all 4 phases
    t_res = time.perf_counter()
    rc2 = exp10b.main(
        [
            "--dry",
            "--resume",
            "--device",
            "cpu",
            "--dtype",
            "float32",
            "--phases",
            "pretrain,transfer,stitch,robotics",
            "--models",
            ",".join(models),
            "--out-dir",
            str(out_dir),
        ]
    )
    assert rc2 == 0
    assert (time.perf_counter() - t_res) < 1.5


def test_exp10b_mid_training_state_resume(tmp_path: Path) -> None:
    """Verify --resume picks up mid-training from ckpts/compiler_{name}_state.pt."""
    import torch
    from studies.borrowed_geometry.lib.exp10_compiler import train_compiler_v2

    out_dir = tmp_path / "exp10b_mid_resume"
    compiler_dir = out_dir / "compiler"
    ckpt_dir = out_dir / "ckpts"
    compiler_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    name = "ar_uniform_span_copy"
    stream_name, objective, seed = exp10b.MODEL_SPECS_MAP[name]
    cfg = exp10b._exp10_cfg(dry=True)

    # Simulate an interrupted run at step 1 of 2
    train_compiler_v2(
        cfg,
        stream_name=stream_name,
        objective=objective,
        total_tokens=2 * 4 * cfg.max_seq_len,
        batch_size=4,
        lr=1e-3,
        device="cpu",
        dtype=torch.float32,
        seed=seed,
        verbose=False,
        eval_batches=1,
        ckpt_dir=compiler_dir,
        ckpt_every=1,
        run_name=name,
        stop_at_step=1,
        probe_kwargs=exp10b._probe_kwargs(dry=True),
    )
    (compiler_dir / f"ckpt_{name}.pt").replace(ckpt_dir / f"compiler_{name}_state.pt")
    assert (ckpt_dir / f"compiler_{name}_state.pt").is_file()
    assert not (compiler_dir / f"pretrain_{name}.json").is_file()

    # Now resume via CLI entrypoint and verify completion to step 2
    rc = exp10b.main(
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


def test_exp10b_resume_at_exact_final_step_boundary(tmp_path: Path) -> None:
    """Verify --resume succeeds when state ckpt is already at n_steps but pretrain JSON was not yet written."""
    import torch
    from studies.borrowed_geometry.lib.exp10_compiler import train_compiler_v2

    out_dir = tmp_path / "exp10b_final_boundary"
    compiler_dir = out_dir / "compiler"
    ckpt_dir = out_dir / "ckpts"
    compiler_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    name = "ar_iid_unif"
    stream_name, objective, seed = exp10b.MODEL_SPECS_MAP[name]
    cfg = exp10b._exp10_cfg(dry=True)

    # Simulate crash right after step 2/2 state save, before pretrain_{name}.json is written
    train_compiler_v2(
        cfg,
        stream_name=stream_name,
        objective=objective,
        total_tokens=2 * 4 * cfg.max_seq_len,
        batch_size=4,
        lr=1e-3,
        device="cpu",
        dtype=torch.float32,
        seed=seed,
        verbose=False,
        eval_batches=1,
        ckpt_dir=compiler_dir,
        ckpt_every=1,
        run_name=name,
        stop_at_step=2,
        probe_kwargs=exp10b._probe_kwargs(dry=True),
    )
    (compiler_dir / f"ckpt_{name}.pt").replace(ckpt_dir / f"compiler_{name}_state.pt")
    assert not (compiler_dir / f"pretrain_{name}.json").is_file()

    rc = exp10b.main(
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


