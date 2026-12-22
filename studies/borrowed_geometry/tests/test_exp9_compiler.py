"""Fast CPU unit tests for Experiment 9A Synthetic Compiler Pretraining & Frozen Slice."""
from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import pytest
import torch

from studies.borrowed_geometry.lib.backbones import _build_rope_from_positions
from studies.borrowed_geometry.lib.exp8_tomography import evaluate_truncated_svd_stitch_curve
from studies.borrowed_geometry.lib.exp9_compiler import (
    STREAM_GENERATORS,
    CompilerConfig,
    FrozenCompilerSlice,
    TinyCompilerLM,
    probe_compiler_heads,
    sample_bursty_copy,
    sample_dyck,
    sample_iid_zipf,
    sample_latent_hmm,
    sample_markov1,
    train_compiler_model,
)
from studies.borrowed_geometry.lib.geometry import (
    evaluate_zero_shot_stitch,
    fit_closed_form_ridge_stitch,
)
from studies.borrowed_geometry.lib.tasks import InContextLinearRegressionTask
from studies.borrowed_geometry.lib.transfer import LinearTransferModel


# ---------------------------------------------------------------------------
# 1. Five Purely Discrete Symbolic Stream Generators
# ---------------------------------------------------------------------------

def _in_context_bigram_repeat_rate(tokens: torch.Tensor) -> float:
    """Fraction of bigrams (x[t], x[t+1]) that appeared earlier in the same sequence."""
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
        ("iid_zipf", sample_iid_zipf),
        ("markov1", sample_markov1),
        ("bursty_copy", sample_bursty_copy),
        ("latent_hmm", sample_latent_hmm),
        ("dyck", sample_dyck),
    ],
)
def test_discrete_streams_valid_shape_range_and_determinism(name, fn) -> None:
    B, T, V = 8, 64, 512
    x1 = fn(B, T, V, seed=1234)
    x2 = fn(B, T, V, seed=1234)
    x3 = fn(B, T, V, seed=5678)

    assert x1.shape == (B, T)
    assert x1.dtype == torch.long
    assert int(x1.min().item()) >= 0
    assert int(x1.max().item()) < V
    assert torch.equal(x1, x2), f"{name} is not deterministic by seed"
    assert not torch.equal(x1, x3), f"{name} produced identical outputs for different seeds"
    assert name in STREAM_GENERATORS


def test_stream_statistical_signatures() -> None:
    B, T, V = 16, 128, 4096
    zipf = sample_iid_zipf(B, T, V, seed=101, alpha=1.0)
    bursty = sample_bursty_copy(B, T, V, seed=101, alpha=1.0, burst_prob=0.35, min_span=3, max_span=8)
    hmm = sample_latent_hmm(B, T, V, seed=101, n_states=8, emit_k=16)
    m1_a = sample_markov1(32, T, V, seed=201, concentration=0.5)
    m1_b = sample_markov1(32, T, V, seed=202, concentration=0.5)

    # 1. Bursty copy must have dramatically higher in-context bigram repeat rate than IID Zipf
    zipf_rep = _in_context_bigram_repeat_rate(zipf)
    bursty_rep = _in_context_bigram_repeat_rate(bursty)
    assert bursty_rep > zipf_rep + 0.15, f"Expected bursty_rep ({bursty_rep:.3f}) >> zipf_rep ({zipf_rep:.3f})"

    # 2. Latent HMM has bounded per-episode vocabulary (<= n_states * emit_k) and distinct episodes
    ep_uniques = [len(set(row)) for row in hmm.tolist()]
    assert max(ep_uniques) <= 8 * 16
    overlap_01 = len(set(hmm[0].tolist()) & set(hmm[1].tolist()))
    assert overlap_01 < 0.5 * min(ep_uniques[0], ep_uniques[1])

    # 3. Markov-1 shares a fixed global transition law across independent episodes
    m1_pairs_a: set[tuple[int, int]] = set()
    for row in m1_a.tolist():
        for t in range(len(row) - 1):
            m1_pairs_a.add((row[t], row[t + 1]))
    hits = sum(
        1
        for row in m1_b.tolist()
        for t in range(len(row) - 1)
        if (row[t], row[t + 1]) in m1_pairs_a
    )
    hit_rate = hits / float(m1_b.shape[0] * (T - 1))
    assert hit_rate > 0.20, f"Expected high cross-episode bigram hit rate for markov1, got {hit_rate:.3f}"

    # 4. Dyck-(k, m) produces strictly valid balanced bracket sequences within max_depth
    max_depth = 6
    dyck = sample_dyck(16, 64, V, seed=303, n_types=32, max_depth=max_depth)
    for row in dyck.tolist():
        stack: list[int] = []
        for tok in row:
            if tok % 2 == 0:
                stack.append(tok // 2)
                assert len(stack) <= max_depth
            else:
                assert len(stack) > 0, "Closing bracket on empty stack"
                assert stack.pop() == tok // 2, "Mismatched closing bracket"
        assert len(stack) == 0, "Even-length Dyck sequence must finish balanced at depth 0"


# ---------------------------------------------------------------------------
# 2. Exact Causal vs MLM vs Prefix-LM Attention Invariance
# ---------------------------------------------------------------------------

def test_attention_mode_invariance_causal_mlm_prefix_lm() -> None:
    cfg = CompilerConfig(
        n_layers=3,
        hidden_size=32,
        n_heads=4,
        head_dim=8,
        ffn_size=64,
        vocab_size=64,
        max_seq_len=32,
    )
    model = TinyCompilerLM(cfg, init_seed=77)
    model.eval()

    B, T = 2, 16
    prefix_len = 8
    gen = torch.Generator().manual_seed(99)
    x = torch.randint(0, 60, (B, T), generator=gen)

    # Perturb the final suffix token (pos = T - 1)
    x_fut = x.clone()
    x_fut[:, T - 1] = (x_fut[:, T - 1] + 1) % 60

    # Perturb the last prefix token (pos = prefix_len - 1)
    x_pref = x.clone()
    x_pref[:, prefix_len - 1] = (x_pref[:, prefix_len - 1] + 1) % 60

    # Perturb the first suffix token (pos = prefix_len)
    x_suf0 = x.clone()
    x_suf0[:, prefix_len] = (x_suf0[:, prefix_len] + 1) % 60

    with torch.no_grad():
        # Causal: changing pos T-1 must NEVER affect positions 0..T-2
        y_c0 = model(x, mode="causal")
        y_c1 = model(x_fut, mode="causal")
        assert float((y_c0[:, :-1] - y_c1[:, :-1]).abs().max().item()) == 0.0
        assert float((y_c0[:, -1] - y_c1[:, -1]).abs().max().item()) > 1e-4

        # MLM (bidirectional): changing pos T-1 MUST affect earlier positions 0..T-2
        y_m0 = model(x, mode="mlm")
        y_m1 = model(x_fut, mode="mlm")
        assert float((y_m0[:, :-1] - y_m1[:, :-1]).abs().max().item()) > 1e-4

        # Prefix-LM:
        # (a) Changing pos T-1 (suffix) must NEVER affect any earlier token 0..T-2
        y_p0 = model(x, mode="prefix_lm", prefix_len=prefix_len)
        y_p_fut = model(x_fut, mode="prefix_lm", prefix_len=prefix_len)
        assert float((y_p0[:, :-1] - y_p_fut[:, :-1]).abs().max().item()) == 0.0

        # (b) Changing pos prefix_len - 1 (inside prefix) MUST affect earlier prefix tokens 0..prefix_len-2
        y_p_pref = model(x_pref, mode="prefix_lm", prefix_len=prefix_len)
        assert float((y_p0[:, : prefix_len - 1] - y_p_pref[:, : prefix_len - 1]).abs().max().item()) > 1e-4

        # (c) Changing pos prefix_len (first suffix token) must NEVER affect prefix tokens 0..prefix_len-1
        y_p_suf0 = model(x_suf0, mode="prefix_lm", prefix_len=prefix_len)
        assert float((y_p0[:, :prefix_len] - y_p_suf0[:, :prefix_len]).abs().max().item()) == 0.0


# ---------------------------------------------------------------------------
# 3. FrozenCompilerSlice Parity, Row-Shuffle, Random-Init & Bidirectional Mode
# ---------------------------------------------------------------------------

def test_frozen_compiler_slice_parity_and_modes() -> None:
    cfg = CompilerConfig(
        n_layers=6,
        hidden_size=32,
        n_heads=4,
        head_dim=8,
        ffn_size=64,
        vocab_size=64,
        max_seq_len=32,
    )
    lm = TinyCompilerLM(cfg, init_seed=11)
    lm.eval()

    # Keep a snapshot of LM weights to verify zero mutation
    orig_w = lm.layers[2].q_proj.weight.detach().clone()

    sl_pre = FrozenCompilerSlice(lm, start=1, end=5, mode="pretrained", compute_dtype=torch.float32)
    sl_bidir = FrozenCompilerSlice(
        lm, start=1, end=5, mode="pretrained", compute_dtype=torch.float32, bidirectional=True
    )
    sl_shuf = FrozenCompilerSlice(lm, start=1, end=5, mode="row_shuffle", shuffle_seed=19)
    sl_rand = FrozenCompilerSlice(lm, start=1, end=5, mode="random_init", shuffle_seed=19)

    assert sl_pre.n_layers == 4
    assert sl_pre.hidden_size == 32
    assert sl_pre.hidden_dim == 32
    assert sl_pre.compute_dtype == torch.float32
    assert all(not p.requires_grad for p in sl_pre.parameters())
    assert torch.equal(lm.layers[2].q_proj.weight, orig_w), "FrozenCompilerSlice mutated source LM!"

    # Calling .train(True) keeps FrozenCompilerSlice in eval mode
    sl_pre.train(True)
    assert not sl_pre.training

    # Exact forward parity vs running lm.layers[1:5] directly
    gen = torch.Generator().manual_seed(42)
    h0 = torch.randn((2, 12, 32), generator=gen)
    pos = torch.arange(12).unsqueeze(0).expand(2, -1)
    cos, sin = _build_rope_from_positions(pos, cfg.head_dim, cfg.rope_theta)

    with torch.no_grad():
        h_ref_causal = h0.clone()
        h_ref_bidir = h0.clone()
        for idx in range(1, 5):
            h_ref_causal = lm.layers[idx](h_ref_causal, cos, sin, attn_mask=None, is_causal=True)
            h_ref_bidir = lm.layers[idx](h_ref_bidir, cos, sin, attn_mask=None, is_causal=False)

        y_pre = sl_pre(h0)
        y_bidir = sl_bidir(h0)
        y_shuf = sl_shuf(h0)
        y_rand = sl_rand(h0)

    assert float((y_pre - h_ref_causal).abs().max().item()) < 1e-5
    assert float((y_bidir - h_ref_bidir).abs().max().item()) < 1e-5

    # row_shuffle preserves exact Frobenius norms while changing output
    norm_orig = float(lm.layers[1].q_proj.weight.norm().item())
    norm_shuf = float(sl_shuf.layers[0].q_proj.weight.norm().item())
    assert abs(norm_orig - norm_shuf) < 1e-5
    assert float((y_pre - y_shuf).abs().max().item()) > 1e-3
    assert float((y_pre - y_rand).abs().max().item()) > 1e-3

    # Bidirectional slice lets future token perturb earlier tokens; causal slice does not
    h0_fut = h0.clone()
    h0_fut[:, -1, :] += 5.0
    with torch.no_grad():
        assert float((sl_pre(h0)[:, :-1] - sl_pre(h0_fut)[:, :-1]).abs().max().item()) == 0.0
        assert float((sl_bidir(h0)[:, :-1] - sl_bidir(h0_fut)[:, :-1]).abs().max().item()) > 1e-3


# ---------------------------------------------------------------------------
# 4. Drop-in Compatibility with LinearTransferModel, Stitching & SVD Tomography
# ---------------------------------------------------------------------------

def test_dropin_transfer_stitch_and_svd_tomography() -> None:
    cfg = CompilerConfig(
        n_layers=6,
        hidden_size=32,
        n_heads=4,
        head_dim=8,
        ffn_size=64,
        vocab_size=64,
        max_seq_len=64,
    )
    lm_a = TinyCompilerLM(cfg, init_seed=101)
    lm_b = TinyCompilerLM(cfg, init_seed=202)

    bb_a = FrozenCompilerSlice(lm_a, start=1, end=5, mode="pretrained")
    bb_b = FrozenCompilerSlice(lm_b, start=1, end=5, mode="pretrained")

    task = InContextLinearRegressionTask(d=4)
    model_a = LinearTransferModel(bb_a, task.input_dim, task.output_dim, init_seed=1, loss_kind="mse")
    model_b = LinearTransferModel(bb_b, task.input_dim, task.output_dim, init_seed=2, loss_kind="mse")

    # Quick forward + backward check (only input_enc & decoder have grads)
    batch = task.sample(batch_size=4, length=6, seed=10)
    loss, metrics = model_a(batch)
    assert torch.isfinite(loss)
    loss.backward()
    assert model_a.input_enc.weight.grad is not None
    assert model_a.decoder.weight.grad is not None
    assert all(p.grad is None for p in model_a.backbone.parameters())

    # Zero-shot bidirectional stitching
    stitch_res = evaluate_zero_shot_stitch(
        model_a=model_a,
        model_b=model_b,
        split_a=2,
        split_b=2,
        task=task,
        cal_length=6,
        test_length=6,
        device="cpu",
        n_cal=12,
        n_test=8,
        batch_size=4,
        trivial_metric=1.0,
    )
    assert "a_to_b" in stitch_res and "b_to_a" in stitch_res
    assert stitch_res["a_to_b"]["stitched_metric"] >= 0.0
    assert stitch_res["b_to_a"]["stitched_metric"] >= 0.0

    # Truncated SVD stitch curve compatibility
    with torch.no_grad():
        h_a_mid = bb_a.sub_slice(0, 1)(model_a.input_enc(batch.inputs.float()))
        h_b_mid = bb_b.sub_slice(0, 1)(model_b.input_enc(batch.inputs.float()))
    fit = fit_closed_form_ridge_stitch(h_a_mid, h_b_mid)
    mu_src = h_a_mid.reshape(-1, 32).mean(dim=0)
    mu_dst = h_b_mid.reshape(-1, 32).mean(dim=0)

    svd_res = evaluate_truncated_svd_stitch_curve(
        model_a=model_a,
        model_b=model_b,
        split_a=2,
        split_b=2,
        S=fit["S"],
        b=fit["b"],
        mu_src=mu_src,
        mu_dst=mu_dst,
        task=task,
        ranks=(4, 16, 32),
        test_length=6,
        n_test=8,
        batch_size=4,
        device="cpu",
        trivial_metric=1.0,
    )
    assert len(svd_res["ranks"]) == 3
    assert svd_res["erank"] > 0.0


# ---------------------------------------------------------------------------
# 5. 4-Step Smoke Pretraining for All 3 Objectives + Head Probing
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("objective", ["causal", "mlm", "prefix_lm"])
def test_smoke_pretraining_all_three_objectives(objective: str) -> None:
    cfg = CompilerConfig(
        n_layers=2,
        hidden_size=32,
        n_heads=4,
        head_dim=8,
        ffn_size=64,
        vocab_size=64,
        max_seq_len=32,
    )
    # 4 steps * batch_size=4 * seq_len=16 = 256 tokens
    model, metrics = train_compiler_model(
        cfg,
        stream_name="bursty_copy",
        objective=objective,
        total_tokens=256,
        batch_size=4,
        seq_len=16,
        lr=1e-3,
        device="cpu",
        dtype=torch.float32,
        seed=42,
        verbose=False,
        eval_batches=2,
    )
    assert metrics["n_steps"] == 4
    assert len(metrics["loss_history"]) == 4
    assert all(torch.isfinite(torch.tensor(v)) for v in metrics["loss_history"])
    assert torch.isfinite(torch.tensor(metrics["eval_loss"]))
    assert 0.0 <= metrics["eval_acc"] <= 1.0

    # Verify head probing works cleanly on the trained model
    probe = probe_compiler_heads(model, device="cpu", seed=9101, batch_size=4, repeat_len=8)
    assert len(probe["prev_token_scores"]) == cfg.n_layers
    assert len(probe["induction_scores"]) == cfg.n_layers
    assert len(probe["prev_token_scores"][0]) == cfg.n_heads
    assert 0.0 <= probe["best_prev_token_head"]["score"] <= 1.0
    assert 0.0 <= probe["best_induction_head"]["score"] <= 1.0
    assert 1 <= probe["suggested_cut_layer"] <= max(1, cfg.n_layers - 1)
