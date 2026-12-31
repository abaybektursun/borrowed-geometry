"""Unit tests for Exp 20E — Cold-Metal Signed Wu B4 Rescorer & AWS Orchestrator."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from studies.borrowed_geometry.experiments.exp20b_track_b_sota_head_to_head import (
    build_wt2_reference_cache,
    eval_wt2_diagnostic_suite,
)
from studies.borrowed_geometry.experiments.exp20c_circuit_pruning import (
    bypass_layers_ctx,
    make_dry_pruning_model,
)
from studies.borrowed_geometry.experiments.exp20e_rescore_signed_wu_b4 import (
    DEFAULT_MANIFEST_PATH,
    DEFAULT_RESULTS_ROOT,
    apply_signed_wu_b4_patch,
    discover_targets_from_results_root,
    main as exp20e_main,
    run_exp20e_rescore_signed_wu_b4,
)
from studies.borrowed_geometry.experiments.run_exp20e_aws import (
    ALL_8_ARCHITECTURES,
    DEFAULT_LORA_HEAL_METHODS,
    DEFAULT_PART_A_NEW_METHODS,
    DEFAULT_PARTIAL_FT_METHODS,
    DEFAULT_PARTIAL_FT_MODELS_STR,
    EXTRA_PIP_PACKAGES,
    build_pg_launch_command,
    main as aws_runner_main,
)


def test_shipped_263_checkpoint_manifest_counts_and_deduplication() -> None:
    """Verify the shipped 263-checkpoint manifest matches the exact saved JSON inventory."""
    assert DEFAULT_MANIFEST_PATH.exists(), "Missing shipped exp20e_rescore_manifest_263.json"
    mdoc = json.loads(DEFAULT_MANIFEST_PATH.read_text())
    assert mdoc["n_targets"] == 263
    targets = mdoc["targets"]
    assert len(targets) == 263

    by_exp: dict[str, int] = {}
    by_coll: dict[str, int] = {}
    unique_bypass_masks: set[tuple[str, tuple[int, ...]]] = set()
    for t in targets:
        by_exp[t["experiment"]] = by_exp.get(t["experiment"], 0) + 1
        by_coll[t["collection"]] = by_coll.get(t["collection"], 0) + 1
        if t["eval_kind"] == "bypass_mask":
            unique_bypass_masks.add((t["parent_repo"], tuple(t["eval_arg"])))

    # Exact audit counts: Exp 20B (37 + 33 + 12 = 82), Exp 20C-1 (45), Exp 20C-2 (104), Exp 20D-A (32)
    assert by_coll["exp20b_aws"] == 37
    assert by_coll["exp20b_w30b"] == 33
    assert by_coll["exp20b_w32"] == 12
    assert by_exp["exp20b"] == 82
    assert by_exp["exp20c1"] == 45
    assert by_exp["exp20c2"] == 104
    assert by_exp["exp20d_parta"] == 32
    assert len(unique_bypass_masks) == 118

    if DEFAULT_RESULTS_ROOT.exists():
        live_targets = discover_targets_from_results_root(DEFAULT_RESULTS_ROOT)
        assert len(live_targets) == 263


def test_rescore_signed_wu_b4_single_parent_load_top2_flip_idempotent_patch_and_resume(
    tmp_path: Path,
) -> None:
    """Verify single-load parent caching, mask deduplication, negative signed Wu B4 slope on top-2 flip,
    exact 0.0 KLD consistency, idempotent `--apply-patch`, `--patch-from-ledger`, and `--resume`.
    """
    dev = torch.device("cpu")
    parent_repo = "dry://rescore_parent_8l"
    flip_child_repo = "dry://top2_flip_child"

    parent_model, tok = make_dry_pruning_model(dev, num_layers=8, seed=20511)
    txt = (
        "The transformer architecture computes contextual token representations through "
        "multi-head self-attention layers and feed-forward projections. "
    ) * 160
    wt2_ids = tok.encode(txt, add_special_tokens=False)
    ref_cache = build_wt2_reference_cache(parent_model, wt2_ids, device=dev, chunk_len=32, n_chunks=2)

    class _Top2FlipExternalModel(torch.nn.Module):
        """Candidate model that swaps reference top-1 and top-2 logits with scale 0.75 (c = -0.75)."""

        def __init__(self, base: torch.nn.Module) -> None:
            super().__init__()
            self.base = base

        def forward(self, input_ids: torch.Tensor, use_cache: bool = False):
            out = self.base(input_ids=input_ids, use_cache=use_cache)
            lg = out.logits.clone()
            top2_v, top2_i = torch.topk(lg, k=2, dim=-1)
            mid = 0.5 * (top2_v[..., 0] + top2_v[..., 1])
            half_m = 0.5 * 0.75 * (top2_v[..., 0] - top2_v[..., 1])
            lg.scatter_(-1, top2_i[..., 0:1], (mid - half_m).unsqueeze(-1))
            lg.scatter_(-1, top2_i[..., 1:2], (mid + half_m).unsqueeze(-1))
            out.logits = lg
            return out

    flip_model = _Top2FlipExternalModel(parent_model).eval()

    # Compute exact reference KLD/PPL for each test checkpoint so we can populate synthetic legacy unsigned JSONs
    intact_wt2 = eval_wt2_diagnostic_suite(parent_model, ref_cache, device=dev)
    with bypass_layers_ctx(parent_model, [2, 5]):
        mask_wt2 = eval_wt2_diagnostic_suite(parent_model, ref_cache, device=dev)
    flip_wt2 = eval_wt2_diagnostic_suite(flip_model, ref_cache, device=dev)

    # Create synthetic results_root spanning Exp 20B, 20C-1, 20C-2, and 20D-PartA with OLD UNSIGNED Wu B4!
    synth_results = tmp_path / "results"
    (synth_results / "exp20b_track_b_sota_head_to_head").mkdir(parents=True)
    (synth_results / "exp20c_production_zoo").mkdir(parents=True)
    (synth_results / "exp20c_circuit_pruning").mkdir(parents=True)
    (synth_results / "exp20d_pruning_ablations_and_repair").mkdir(parents=True)

    f_20b = synth_results / "exp20b_track_b_sota_head_to_head" / "ckpt_synth__bf16_intact.json"
    f_20c1 = synth_results / "exp20c_production_zoo" / "ckpt_synth_zoo__flip_w2.json"
    f_20c2 = synth_results / "exp20c_circuit_pruning" / "ckpt_synth__shortgpt_bi_25pct.json"
    f_20d = synth_results / "exp20d_pruning_ablations_and_repair" / "ckpt_parta_synth__iter_bi_greedy_25pct.json"

    f_20b.write_text(json.dumps({
        "model_key": "synth", "repo_id": parent_repo, "regime": "bf16_intact",
        "wt2_ppl": intact_wt2["wt2_ppl"], "token_kld": intact_wt2["token_kld"],
        "top1_flip_rate": intact_wt2["top1_flip_rate"],
        "margin_slope_c": 1.0, "margin_shrinkage_1_minus_c": 0.0,
        "margin_intercept_b": 0.0, "margin_r2": 1.0,
    }))
    # Legacy unsigned bug on top-2 flip: falsely stored positive c = +0.75 (1 - c = +0.25)!
    f_20c1.write_text(json.dumps({
        "family_key": "synth_zoo", "model_key": "synth_zoo", "tag": "flip_w2",
        "checkpoint_source": "hf_prod_child", "repo_id": flip_child_repo, "parent_repo_id": parent_repo,
        "wt2_ppl": flip_wt2["wt2_ppl"], "token_kld": flip_wt2["token_kld"],
        "top1_flip_rate": flip_wt2["top1_flip_rate"],
        "margin_slope_c": 0.75, "margin_shrinkage_1_minus_c": 0.25,
        "margin_intercept_b": 0.0, "margin_r2": 1.0,
    }))
    # Identical bypass mask [2, 5] in both Exp 20C-2 and Exp 20D-PartA -> must evaluate mask ONCE!
    f_20c2.write_text(json.dumps({
        "model_key": "synth", "repo_id": parent_repo, "method": "shortgpt_bi", "prune_pct": 25,
        "pruned_layers_sorted": [2, 5],
        "wt2_ppl": mask_wt2["wt2_ppl"], "token_kld": mask_wt2["token_kld"],
        "top1_flip_rate": mask_wt2["top1_flip_rate"],
        "margin_shrinkage_1_minus_c": 0.12,
    }))
    f_20d.write_text(json.dumps({
        "model_key": "synth", "repo_id": parent_repo, "method": "iter_bi_greedy", "prune_pct": 25,
        "pruned_layers_sorted": [2, 5],
        "wt2_ppl": mask_wt2["wt2_ppl"], "token_kld": mask_wt2["token_kld"],
        "top1_flip_rate": mask_wt2["top1_flip_rate"],
        "margin_shrinkage_1_minus_c": 0.12,
    }))

    parent_loads = 0

    def _parent_loader(repo: str, _d: torch.device, _dt: torch.dtype):
        nonlocal parent_loads
        assert repo == parent_repo
        parent_loads += 1
        return make_dry_pruning_model(_d, num_layers=8, seed=20511)

    def _ext_loader(repo: str, _d: torch.device):
        assert repo == flip_child_repo
        return flip_model

    out_dir = tmp_path / "rescore_out"
    ledger = run_exp20e_rescore_signed_wu_b4(
        out_dir,
        results_root=synth_results,
        manifest_path=None,
        device=dev,
        compute_dtype=torch.float32,
        kld_tol=1e-6,
        prune_hf_cache=False,
        apply_patch=True,
        resume=False,
        dry=True,
        custom_results_root_supplied=True,
        parent_loader=_parent_loader,
        external_hf_loader=_ext_loader,
    )

    # 1) Parent loaded strictly ONCE; 4 files deduplicated into 3 unique WT2 passes!
    assert parent_loads == 1
    st = ledger["summary_stats"]
    assert st["n_total_entries"] == 4
    assert st["n_valid_entries"] == 4
    assert st["n_unique_evaluations"] == 3
    assert st["max_abs_token_kld_diff"] == pytest.approx(0.0, abs=1e-7)
    assert st["n_kld_consistent"] == 4
    assert st["n_negative_slope_c"] == 1

    # 2) Top-2 flipping external checkpoint caught with signed c = -0.75 < 0 and 1 - c = 1.75 > 1.0!
    flip_entry = ledger["by_collection_model_variant"]["exp20c1_zoo::synth_zoo::flip_w2"]
    assert flip_entry["unsigned_legacy"]["margin_slope_c"] == pytest.approx(0.75)
    assert flip_entry["unsigned_legacy"]["margin_shrinkage_1_minus_c"] == pytest.approx(0.25)
    assert flip_entry["signed_wu_b4"]["margin_slope_c"] == pytest.approx(-0.75, abs=1e-5)
    assert flip_entry["signed_wu_b4"]["margin_shrinkage_1_minus_c"] == pytest.approx(1.75, abs=1e-5)
    assert flip_entry["signed_wu_b4"]["pairwise_top2_flip_rate"] == pytest.approx(1.0, abs=1e-9)

    # 3) Verify `--apply-patch` updated all 4 JSONs on disk while preserving `unsigned_legacy_*`!
    patched_c1 = json.loads(f_20c1.read_text())
    assert patched_c1["unsigned_legacy_margin_slope_c"] == pytest.approx(0.75)
    assert patched_c1["unsigned_legacy_margin_shrinkage_1_minus_c"] == pytest.approx(0.25)
    assert patched_c1["margin_slope_c"] == pytest.approx(-0.75, abs=1e-5)
    assert patched_c1["margin_shrinkage_1_minus_c"] == pytest.approx(1.75, abs=1e-5)
    assert patched_c1["pairwise_top2_flip_rate"] == pytest.approx(1.0, abs=1e-9)

    patched_c2 = json.loads(f_20c2.read_text())
    assert patched_c2["unsigned_legacy_margin_shrinkage_1_minus_c"] == pytest.approx(0.12)
    assert patched_c2["unsigned_legacy_margin_slope_c"] == pytest.approx(0.88)
    assert "pairwise_top2_flip_rate" in patched_c2 and "margin_r2" in patched_c2

    # 4) Verify patching a second time via `--patch-from-ledger` is 100% idempotent (never clobbers legacy backup!)
    rc_patch2 = exp20e_main(
        [
            "--patch-from-ledger", str(out_dir / "signed_wu_b4_ledger.json"),
            "--results-root", str(synth_results),
        ]
    )
    assert rc_patch2 == 0
    patched_c1_again = json.loads(f_20c1.read_text())
    assert patched_c1_again["unsigned_legacy_margin_slope_c"] == pytest.approx(0.75)
    assert patched_c1_again["margin_slope_c"] == pytest.approx(-0.75, abs=1e-5)

    # 5) Verify `--resume` reuses cached parent evaluations with ZERO additional parent loads!
    _ = run_exp20e_rescore_signed_wu_b4(
        out_dir,
        results_root=synth_results,
        manifest_path=None,
        device=dev,
        compute_dtype=torch.float32,
        prune_hf_cache=False,
        apply_patch=False,
        resume=True,
        dry=True,
        custom_results_root_supplied=True,
        parent_loader=_parent_loader,
        external_hf_loader=_ext_loader,
    )
    assert parent_loads == 1


def test_run_exp20e_aws_orchestrator_launch_cmd_and_full_4stage_dry_run(tmp_path: Path) -> None:
    """Verify `run_exp20e_aws.py` launch command, package specs, and full 4-stage `--dry-run` + `--resume`."""
    assert len(ALL_8_ARCHITECTURES) == 8
    assert DEFAULT_PART_A_NEW_METHODS == "sleb_ppl_greedy,reverse_last_k,reverse_penult_k"
    assert DEFAULT_LORA_HEAL_METHODS == "sleb_ppl_greedy,reverse_last_k"
    assert DEFAULT_PARTIAL_FT_MODELS_STR == "llama31_8b_inst,qwen25_3b_inst"
    assert DEFAULT_PARTIAL_FT_METHODS == "reverse_last_k,sleb_ppl_greedy,mchi_det_greedy"
    assert "compressed-tensors>=0.15.0" in EXTRA_PIP_PACKAGES
    assert "auto-round>=0.5" in EXTRA_PIP_PACKAGES

    cmd = build_pg_launch_command()
    assert "studies.borrowed_geometry.experiments.run_exp20e_aws" in cmd
    assert "g6e.xlarge" in cmd
    assert "250" in cmd

    out_aws = tmp_path / "exp20e_aws_full_dry"
    rc = aws_runner_main(["--out", str(out_aws), "--dry-run"])
    assert rc == 0

    # Stage 1 artifacts
    assert (out_aws / "signed_wu_b4_ledger.json").exists()
    assert (out_aws / "signed_wu_b4_summary.md").exists()

    # Stage 2A (Part A) + Stage 2B (LoRA) + Stage 2C (Lu Partial-FT) non-colliding artifacts
    s2_dir = out_aws / "stage2_exp20d_baselines_and_healing"
    for meth in ("sleb_ppl_greedy", "reverse_last_k", "reverse_penult_k"):
        for pct in (15, 25):
            assert (s2_dir / f"ckpt_parta_dry_pruning_8l__{meth}_{pct}pct.json").exists()

    for hm in ("sleb_ppl_greedy", "reverse_last_k"):
        assert (s2_dir / f"ckpt_healed_dry_pruning_8l__{hm}_p25.json").exists()

    for hm in ("reverse_last_k", "sleb_ppl_greedy", "mchi_det_greedy"):
        pft_f = s2_dir / f"ckpt_partb_dry_pruning_8l__{hm}_25pct_healed_lu_partial_last3.json"
        assert pft_f.exists()
        d_pft = json.loads(pft_f.read_text())
        assert d_pft["heal_mode"] == "lu_partial_last3"
        assert d_pft["training"]["restore_max_abs_drift"] == 0.0

    orch = json.loads((out_aws / "exp20e_aws_orchestrator_summary.json").read_text())
    assert len(orch["stages"]) == 4
    assert all(s["return_code"] == 0 for s in orch["stages"])

    # Verify `--resume` re-run succeeds cleanly across all 4 stages
    rc_resume = aws_runner_main(["--out", str(out_aws), "--resume", "--dry-run"])
    assert rc_resume == 0
