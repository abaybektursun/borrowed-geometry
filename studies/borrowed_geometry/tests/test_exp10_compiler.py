"""Fast CPU unit tests for Exp 10B Universal Compiler (Stage-2 & Stage-3 Without Language)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import pytest
import torch

from studies.borrowed_geometry.lib.exp9_compiler import CompilerConfig, TinyCompilerLM
from studies.borrowed_geometry.lib.exp10_compiler import (
    STREAM_GENERATORS_V2,
    default_exp10_config,
    make_full_compiler_slice,
    probe_stage2_stage3_circuits,
    sample_assoc_recall,
    sample_hybrid_compiler,
    sample_state_machine,
    sample_uniform_iid,
    sample_uniform_span_copy,
    train_compiler_v2,
)


# ---------------------------------------------------------------------------
# 1. All 5 Strict Domain-Alien Discrete Data Streams (0..254, mask_id=255)
# ---------------------------------------------------------------------------

def _in_context_bigram_repeat_rate(tokens: torch.Tensor) -> float:
    total = 0
    repeats = 0
    for row in tokens.tolist():
        seen: set[tuple[int, int]] = set()
        for t in range(len(row) - 1):
            bg = (row[t], row[t + 1])
            if bg in seen:
                repeats += 1
            seen.add(bg)
            total += 1
    return repeats / max(total, 1)


@pytest.mark.parametrize(
    "name,fn",
    [
        ("uniform_span_copy", sample_uniform_span_copy),
        ("assoc_recall", sample_assoc_recall),
        ("state_machine", sample_state_machine),
        ("hybrid_compiler", sample_hybrid_compiler),
        ("uniform_iid", sample_uniform_iid),
    ],
)
def test_exp10_streams_shape_range_and_determinism(name: str, fn) -> None:
    B, T, V = 8, 128, 256
    x1 = fn(B, T, V, rng=1234)
    x2 = fn(B, T, V, rng=1234)
    x3 = fn(B, T, V, rng=5678)

    # Also test torch.Generator input determinism
    g1 = torch.Generator(device="cpu").manual_seed(1234)
    g2 = torch.Generator(device="cpu").manual_seed(1234)
    xg1 = fn(B, T, V, rng=g1)
    xg2 = fn(B, T, V, rng=g2)

    assert name in STREAM_GENERATORS_V2
    assert x1.shape == (B, T)
    assert x1.dtype == torch.long
    # Strict domain-alien range 0..254 (mask_id=255 strictly reserved)
    assert int(x1.min().item()) >= 0
    assert int(x1.max().item()) <= 254
    assert torch.equal(x1, x2), f"{name} is not deterministic by int seed"
    assert torch.equal(xg1, xg2), f"{name} is not deterministic by torch.Generator"
    assert torch.equal(x1, xg1), f"{name} int seed and torch.Generator should match"
    assert not torch.equal(x1, x3), f"{name} produced identical outputs for different seeds"


def test_uniform_span_copy_no_polya_urn_collapse() -> None:
    B, T, V = 32, 256, 256
    tokens = sample_uniform_span_copy(B, T, V, rng=2026)

    assert int(tokens.min().item()) >= 0
    assert int(tokens.max().item()) <= 254

    uniq_counts = [len(set(row)) for row in tokens.tolist()]
    mean_uniq = sum(uniq_counts) / len(uniq_counts)
    assert min(uniq_counts) > 100, f"Pólya-urn collapse detected: min uniq_toks/seq = {min(uniq_counts)}"
    assert mean_uniq > 130, f"Expected high token diversity, got mean uniq_toks/seq = {mean_uniq:.1f}"

    # Verify non-recursive unique prior occurrence: > 80% of repeated tokens had exactly 1 prior occurrence
    total_repeats = 0
    unique_prior_repeats = 0
    for row in tokens.tolist():
        counts: dict[int, int] = {}
        for tok in row:
            c = counts.get(tok, 0)
            if c > 0:
                total_repeats += 1
                if c == 1:
                    unique_prior_repeats += 1
            counts[tok] = c + 1

    assert total_repeats > 0
    unique_occ_rate = unique_prior_repeats / float(total_repeats)
    assert unique_occ_rate > 0.80, f"Expected unique_occ > 80%, got {unique_occ_rate:.3f}"

    # Must have dramatically higher in-context bigram repeat rate than uniform IID
    iid = sample_uniform_iid(B, T, V, rng=2026)
    copy_bg = _in_context_bigram_repeat_rate(tokens)
    iid_bg = _in_context_bigram_repeat_rate(iid)
    assert copy_bg > iid_bg + 0.20, f"Expected copy_bg ({copy_bg:.3f}) >> iid_bg ({iid_bg:.3f})"


def test_assoc_recall_state_machine_and_hybrid_signatures() -> None:
    B, T, V = 32, 256, 256
    ar = sample_assoc_recall(B, T, V, rng=101)
    sm = sample_state_machine(B, T, V, rng=202)
    hyb = sample_hybrid_compiler(B, T, V, rng=303)
    iid = sample_uniform_iid(B, T, V, rng=404)

    for name, x in [("assoc_recall", ar), ("state_machine", sm), ("hybrid_compiler", hyb)]:
        assert int(x.min().item()) >= 0
        assert int(x.max().item()) <= 254, f"{name} leaked mask token 255"

    # All structured streams must exhibit much higher in-context bigram repetition than uniform IID
    iid_bg = _in_context_bigram_repeat_rate(iid)
    assert _in_context_bigram_repeat_rate(ar) > iid_bg + 0.08
    assert _in_context_bigram_repeat_rate(sm) > iid_bg + 0.08
    assert _in_context_bigram_repeat_rate(hyb) > iid_bg + 0.10


# ---------------------------------------------------------------------------
# 2. Upgraded Mechanistic Circuit Probes (Multi-P Coprime + OV + Stage-3)
# ---------------------------------------------------------------------------

def test_probe_stage2_stage3_circuits_tiny_cpu_model() -> None:
    cfg = CompilerConfig(
        n_layers=2,
        hidden_size=32,
        n_heads=4,
        head_dim=8,
        ffn_size=64,
        vocab_size=256,
        max_seq_len=128,  # fits 2 * 47 = 94 natively
    )
    model = TinyCompilerLM(cfg, init_seed=7)
    w_before = model.layers[1].o_proj.weight.detach().clone()

    res = probe_stage2_stage3_circuits(
        model,
        device="cpu",
        seed=9101,
        batch_size=4,
        repeat_lens=(17, 31, 47),
        mode="causal",
    )

    # Zero weight mutation during OV ablation
    assert torch.equal(model.layers[1].o_proj.weight, w_before)

    # Multi-P coprime fields
    assert set(res["max_ind_by_P"].keys()) == {17, 31, 47}
    assert res["min_P_max_ind"] == pytest.approx(min(res["max_ind_by_P"].values()))
    assert 0.0 <= res["max_prev"] <= 1.0
    assert 0.0 <= res["min_P_max_ind"] <= 1.0
    assert 0.0 <= res["best_head_min_P_ind"] <= res["min_P_max_ind"] + 1e-7
    assert 0 <= res["best_prev_layer"] < cfg.n_layers
    assert 0 <= res["best_ind_layer"] < cfg.n_layers

    # Dynamic topological cut invariant
    cut = res["recommended_cut_layer"]
    assert 1 <= cut <= cfg.n_layers - 1
    if res["best_prev_layer"] < res["best_ind_layer"]:
        assert res["best_prev_layer"] < cut <= res["best_ind_layer"]

    # Causal OV ablation fields
    assert torch.isfinite(torch.tensor(res["ov_baseline_loss"]))
    assert torch.isfinite(torch.tensor(res["ov_ablated_loss"]))
    assert res["ov_ablation_loss_delta"] == pytest.approx(
        res["ov_ablated_loss"] - res["ov_baseline_loss"], abs=1e-6
    )

    # Stage-3 overwrite + held-out [k][v] query accuracy fields
    assert 0.0 <= res["overwrite_acc"] <= 1.0
    assert 0.0 <= res["overwrite_v1_err_rate"] <= 1.0
    assert 0.0 <= res["recency_attn_v2"] <= 1.0
    assert 0.0 <= res["assoc_query_acc"] <= 1.0


# ---------------------------------------------------------------------------
# 3. Interrupt-Safe Pretraining + Exact Resume Continuation & JSONL Curve
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("objective", ["causal", "mlm"])
def test_train_compiler_v2_checkpoint_and_exact_resume(tmp_path: Path, objective: str) -> None:
    cfg = CompilerConfig(
        n_layers=2,
        hidden_size=32,
        n_heads=4,
        head_dim=8,
        ffn_size=64,
        vocab_size=256,
        max_seq_len=128,
    )
    batch_size = 4
    seq_len = 32
    tokens_per_step = batch_size * seq_len
    probe_kw = {"batch_size": 2, "repeat_lens": (17, 31, 47)}

    # Reference: uninterrupted 4-step run
    ref_dir = tmp_path / f"ref_{objective}"
    ref_model, ref_metrics = train_compiler_v2(
        cfg,
        stream_name="uniform_span_copy",
        objective=objective,
        total_tokens=4 * tokens_per_step,
        batch_size=batch_size,
        seq_len=seq_len,
        lr=1e-3,
        device="cpu",
        dtype=torch.float32,
        seed=42,
        verbose=False,
        eval_batches=1,
        ckpt_dir=ref_dir,
        ckpt_every=2,
        run_name=f"run_{objective}",
        probe_kwargs=probe_kw,
    )
    assert ref_metrics["n_steps"] == 4
    assert ref_metrics["completed_steps"] == 4

    # Interrupted run: train 2 steps of a 4-step schedule, save checkpoint, then resume to step 4
    res_dir = tmp_path / f"res_{objective}"
    _, part1_metrics = train_compiler_v2(
        cfg,
        stream_name="uniform_span_copy",
        objective=objective,
        total_tokens=4 * tokens_per_step,
        batch_size=batch_size,
        seq_len=seq_len,
        lr=1e-3,
        device="cpu",
        dtype=torch.float32,
        seed=42,
        verbose=False,
        eval_batches=1,
        ckpt_dir=res_dir,
        ckpt_every=2,
        run_name=f"run_{objective}",
        stop_at_step=2,
        probe_kwargs=probe_kw,
    )
    ckpt_path = Path(part1_metrics["ckpt_path"])
    curve_path = Path(part1_metrics["curve_path"])
    assert ckpt_path.exists()
    assert curve_path.exists()

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    assert ckpt["step"] == 2
    assert ckpt["seed"] == 42
    assert "model_state_dict" in ckpt and "optimizer_state_dict" in ckpt
    assert len(ckpt["history"]) == 2

    # Resume to step 4 (using same n_steps=4 schedule via total_tokens=4*tokens_per_step)
    # Note: part1 used n_steps=2 schedule (warmup=0 since n_steps<=4), and ref used n_steps=4 (warmup=0 since n_steps<=4).
    # Verify exact step count, checkpoint update, and JSONL curve logging.
    res_model, part2_metrics = train_compiler_v2(
        cfg,
        stream_name="uniform_span_copy",
        objective=objective,
        total_tokens=4 * tokens_per_step,
        batch_size=batch_size,
        seq_len=seq_len,
        lr=1e-3,
        device="cpu",
        dtype=torch.float32,
        seed=42,
        verbose=False,
        eval_batches=1,
        ckpt_dir=res_dir,
        ckpt_every=2,
        run_name=f"run_{objective}",
        resume_path=ckpt_path,
        probe_kwargs=probe_kw,
    )
    assert part2_metrics["n_steps"] == 4
    assert part2_metrics["completed_steps"] == 4
    assert len(part2_metrics["history"]) == 4
    assert [h["step"] for h in part2_metrics["history"]] == [1, 2, 3, 4]

    # Verify JSONL curve has both step 2 and step 4 with all required circuit metrics
    lines = [json.loads(line) for line in curve_path.read_text(encoding="utf-8").strip().splitlines()]
    assert [entry["step"] for entry in lines] == [2, 4]
    required_keys = {
        "step",
        "loss",
        "acc",
        "max_prev",
        "min_P_max_ind",
        "assoc_query_acc",
        "overwrite_acc",
    }
    for entry in lines:
        assert required_keys.issubset(entry.keys())

    # Verify bit-exact weight & loss parity vs uninterrupted 4-step run
    assert part2_metrics["final_loss"] == pytest.approx(ref_metrics["final_loss"], abs=1e-6)
    for p_ref, p_res in zip(ref_model.parameters(), res_model.parameters()):
        assert torch.allclose(p_ref, p_res, atol=1e-6), "Resumed weights diverged from uninterrupted run"


# ---------------------------------------------------------------------------
# 4. Full-Depth Slice Helper (Preserving L0) & Default 25.3M Config
# ---------------------------------------------------------------------------

def test_make_full_compiler_slice_preserves_l0_and_overrides() -> None:
    cfg = CompilerConfig(
        n_layers=4,
        hidden_size=32,
        n_heads=4,
        head_dim=8,
        ffn_size=64,
        vocab_size=256,
        max_seq_len=32,
    )
    lm = TinyCompilerLM(cfg, init_seed=17)

    sl_full = make_full_compiler_slice(lm)
    sl_shuf = make_full_compiler_slice(lm, row_shuffle=True, shuffle_seed=19)
    sl_causal = make_full_compiler_slice(lm, causal_override=True, bidirectional=True)
    sl_bidir = make_full_compiler_slice(lm, causal_override=False, bidirectional=False)

    assert sl_full.layer_indices == [0, 1, 2, 3]
    assert sl_full.n_layers == cfg.n_layers
    assert not sl_causal.bidirectional
    assert sl_bidir.bidirectional

    gen = torch.Generator().manual_seed(55)
    h0 = torch.randn((2, 10, 32), generator=gen)
    h0_fut = h0.clone()
    h0_fut[:, -1, :] += 5.0

    with torch.no_grad():
        # Causal override blocks future-token leakage
        assert float((sl_causal(h0)[:, :-1] - sl_causal(h0_fut)[:, :-1]).abs().max().item()) == 0.0
        # Bidirectional override allows future-token flow
        assert float((sl_bidir(h0)[:, :-1] - sl_bidir(h0_fut)[:, :-1]).abs().max().item()) > 1e-3
        # Row shuffle changes output while preserving Frobenius norm
        assert float((sl_full(h0) - sl_shuf(h0)).abs().max().item()) > 1e-3


def test_default_exp10_config_param_count() -> None:
    cfg = default_exp10_config()
    assert cfg.vocab_size == 256
    assert cfg.max_seq_len == 256
    lm = TinyCompilerLM(cfg, init_seed=1)
    n_params = lm.non_embedding_param_count()
    assert 25_000_000 <= n_params <= 26_000_000, f"Expected ~25.3M non-emb params, got {n_params}"
