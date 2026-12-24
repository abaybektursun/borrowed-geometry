"""Fast CPU unit tests for Exp 11B Universal Compiler (Noisy Aggregation + Width Scaling + Causal Knockout)."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import pytest
import torch

from studies.borrowed_geometry.lib.exp9_compiler import CompilerConfig, TinyCompilerLM
from studies.borrowed_geometry.lib.exp10_compiler import STREAM_GENERATORS_V2, default_exp10_config
from studies.borrowed_geometry.lib.exp11_compiler import (
    STREAM_GENERATORS_V3,
    _sample_multi_key_vote_episodes,
    _sample_noisy_majority_episodes,
    d1024_exp11_config,
    default_lr_for_config,
    make_full_compiler_slice,
    probe_noisy_aggregation,
    run_causal_head_knockout_on_task,
    sample_multi_key_vote,
    sample_noisy_majority,
    train_compiler_v3,
)
from studies.borrowed_geometry.lib.tasks import TaskBatch
from studies.borrowed_geometry.lib.transfer import LinearTransferModel


# ---------------------------------------------------------------------------
# 1. Registry & New Domain-Alien Streams (0..254, mask_id=255)
# ---------------------------------------------------------------------------

def test_stream_generators_v3_extends_v2_without_mutating_v2() -> None:
    assert "noisy_majority" not in STREAM_GENERATORS_V2
    assert "multi_key_vote" not in STREAM_GENERATORS_V2
    for name in STREAM_GENERATORS_V2:
        assert name in STREAM_GENERATORS_V3
    assert STREAM_GENERATORS_V3["noisy_majority"] is sample_noisy_majority
    assert STREAM_GENERATORS_V3["multi_key_vote"] is sample_multi_key_vote


@pytest.mark.parametrize(
    "name,fn",
    [
        ("noisy_majority", sample_noisy_majority),
        ("multi_key_vote", sample_multi_key_vote),
    ],
)
def test_exp11_streams_shape_range_and_determinism(name: str, fn) -> None:
    B, T, V = 12, 256, 256
    x1 = fn(B, T, V, rng=2026)
    x2 = fn(B, T, V, rng=2026)
    x3 = fn(B, T, V, rng=9999)

    g1 = torch.Generator(device="cpu").manual_seed(2026)
    g2 = torch.Generator(device="cpu").manual_seed(2026)
    xg1 = fn(B, T, V, rng=g1)
    xg2 = fn(B, T, V, rng=g2)

    assert name in STREAM_GENERATORS_V3
    assert x1.shape == (B, T)
    assert x1.dtype == torch.long
    # Strict domain-alien discrete range 0..254 (mask_id=255 strictly reserved)
    assert int(x1.min().item()) >= 0
    assert int(x1.max().item()) <= 254
    assert torch.equal(x1, x2), f"{name} is not deterministic by int seed"
    assert torch.equal(xg1, xg2), f"{name} is not deterministic by torch.Generator"
    assert torch.equal(x1, xg1), f"{name} int seed and torch.Generator should match"
    assert not torch.equal(x1, x3), f"{name} produced identical outputs for different seeds"


def test_exp11_streams_non_metric_permutation_invariance() -> None:
    """Verify strict non-metric symbol permutation invariance across episodes (no numeric bias)."""
    B, T, V = 256, 256, 256
    v_eff = V - 1

    for name, fn in [
        ("noisy_majority", sample_noisy_majority),
        ("multi_key_vote", sample_multi_key_vote),
    ]:
        x = fn(B, T, V, rng=777)
        assert int(x.min().item()) >= 0
        assert int(x.max().item()) <= 254

        # Across episodes, every symbol in 0..254 should be drawn uniformly (no low-id bias)
        counts = torch.bincount(x.reshape(-1), minlength=v_eff).float()
        assert int((counts > 0).sum().item()) == v_eff, f"{name} did not cover full 0..254 vocab"
        mean_id = float(x.float().mean().item())
        # Expected mean of Uniform{0..254} is 127.0
        assert 117.0 <= mean_id <= 137.0, f"{name} shows numeric symbol bias: mean={mean_id:.2f}"

        # Arbitrary bijective symbol permutation preserves exact structural invariants
        perm_gen = torch.Generator(device="cpu").manual_seed(31415)
        pi = torch.randperm(v_eff, generator=perm_gen)
        x_perm = pi[x]
        assert int(x_perm.min().item()) >= 0
        assert int(x_perm.max().item()) <= 254
        for row_orig, row_perm in zip(x.tolist(), x_perm.tolist()):
            assert len(set(row_orig)) == len(set(row_perm))


def test_noisy_majority_multiple_noisy_occurrences_before_query() -> None:
    """Verify each queried key appears m in [5, 10] times with ~60/40 noisy values before query."""
    gen = torch.Generator(device="cpu").manual_seed(4242)
    seqs, metas = _sample_noisy_majority_episodes(
        n_seqs=24, seq_len=256, v_eff=255, gen=gen, return_meta=True
    )
    assert seqs.shape == (24, 256)
    assert int(seqs.min().item()) >= 0
    assert int(seqs.max().item()) <= 254

    true_hits = 0
    total_obs = 0
    corrupted_hits = 0

    for b, meta in enumerate(metas):
        row = seqs[b].tolist()
        K = meta["K"]
        n_vals = meta["n_vals"]
        assert 6 <= K <= 10
        assert 4 <= n_vals <= 6
        key_set = set(meta["keys"])
        val_set = set(meta["val_pool"])
        assert key_set.isdisjoint(val_set), "Keys and episode value pool must be strictly disjoint"

        seen_query_keys: set[int] = set()
        for q in meta["queries"]:
            q_pos = q["q_pos"]
            k_tok = q["key"]
            v_star = q["target"]
            prior_k = q["prior_key_positions"]
            prior_v = q["prior_val_positions"]

            assert k_tok not in seen_query_keys, "Each key should be queried at most once"
            seen_query_keys.add(k_tok)

            assert row[q_pos] == k_tok
            assert row[q_pos + 1] == v_star
            assert 5 <= len(prior_k) <= 10, f"Expected m in [5, 10], got {len(prior_k)}"
            assert len(prior_k) == len(prior_v)

            for pk, pv in zip(prior_k, prior_v):
                assert pk < q_pos, "All noisy occurrences must precede the final query"
                assert pv == pk + 1
                assert row[pk] == k_tok
                assert row[pv] in val_set
                total_obs += 1
                if row[pv] == v_star:
                    true_hits += 1
                else:
                    corrupted_hits += 1

    emp_p_true = true_hits / float(total_obs)
    assert corrupted_hits > 0, "Expected non-zero discrete corruption in noisy_majority"
    assert 0.52 <= emp_p_true <= 0.68, f"Expected empirical p_true ~ 0.60, got {emp_p_true:.3f}"


def test_multi_key_vote_episode_structure_and_disjoint_pools() -> None:
    gen = torch.Generator(device="cpu").manual_seed(5151)
    seqs, metas = _sample_multi_key_vote_episodes(
        n_seqs=16, seq_len=256, v_eff=255, gen=gen, return_meta=True
    )
    assert seqs.shape == (16, 256)
    assert int(seqs.min().item()) >= 0
    assert int(seqs.max().item()) <= 254

    for b, meta in enumerate(metas):
        row = seqs[b].tolist()
        assert 6 <= meta["n_A"] <= 8
        assert 6 <= meta["n_B"] <= 8
        assert 2 <= meta["n_Y"] <= 3
        set_a = set(meta["attrs_A"])
        set_b = set(meta["attrs_B"])
        set_y = set(meta["outcomes_Y"])
        assert set_a.isdisjoint(set_b)
        assert set_a.isdisjoint(set_y)
        assert set_b.isdisjoint(set_y)

        assert len(meta["queries"]) >= 4
        for q in meta["queries"]:
            assert row[q["a_pos"]] == q["a"]
            assert row[q["b_pos"]] == q["b"]
            assert row[q["y_pos"]] == q["target"]
            assert q["a"] in set_a and q["b"] in set_b and q["target"] in set_y


# ---------------------------------------------------------------------------
# 2. Width-Scaled 101M Config & Default LR Helper
# ---------------------------------------------------------------------------

def test_d1024_exp11_config_param_count_and_lr() -> None:
    cfg = d1024_exp11_config()
    assert cfg.n_layers == 8
    assert cfg.hidden_size == 1024
    assert cfg.n_heads == 16
    assert cfg.head_dim == 64
    assert cfg.ffn_size == 2752
    assert cfg.vocab_size == 256
    assert cfg.max_seq_len == 256

    lm = TinyCompilerLM(cfg, init_seed=1)
    n_params = lm.non_embedding_param_count()
    assert 100_000_000 <= n_params <= 103_000_000, f"Expected ~101M non-emb params, got {n_params}"

    assert default_lr_for_config(default_exp10_config()) == pytest.approx(1e-3)
    assert default_lr_for_config(cfg) == pytest.approx(5e-4)


# ---------------------------------------------------------------------------
# 3. Noisy-Aggregation & Attention Entropy Probe (Tiny 2-Layer CPU Model)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("mode", ["causal", "mlm"])
def test_probe_noisy_aggregation_tiny_cpu_model(mode: str) -> None:
    cfg = CompilerConfig(
        n_layers=2,
        hidden_size=32,
        n_heads=4,
        head_dim=8,
        ffn_size=64,
        vocab_size=256,
        max_seq_len=128,
    )
    model = TinyCompilerLM(cfg, init_seed=11)
    model.train()

    res = probe_noisy_aggregation(
        model,
        device="cpu",
        seed=11011,
        batch_size=4,
        seq_len=128,
        mode=mode,
    )

    # Restores training state
    assert model.training

    assert 0.0 <= res["noisy_majority_acc"] <= 1.0
    assert 0.0 <= res["multi_key_vote_acc"] <= 1.0
    assert 0.0 < res["noisy_majority_chance"] <= 0.5
    assert 0.0 < res["multi_key_vote_chance"] <= 0.5
    assert res["mean_prior_occ_attn_entropy"] >= 0.0
    assert 0.0 <= res["mean_prior_occ_attn_norm_entropy"] <= 1.0 + 1e-6
    assert 0.0 <= res["mean_prior_occ_attn_mass"] <= 1.0 + 1e-6
    assert res["all_heads_mean_prior_occ_attn_entropy"] >= 0.0
    assert 0 <= res["best_agg_layer"] < cfg.n_layers
    assert 0 <= res["best_agg_head"] < cfg.n_heads
    assert res["mean_prior_occurrences"] >= 5.0
    assert res["mode"] == mode


# ---------------------------------------------------------------------------
# 4. Causal Head Knockout on Continuous Tasks (Zero Mutation + Exact Z-Score)
# ---------------------------------------------------------------------------

def test_run_causal_head_knockout_on_task_zero_mutation_and_schema() -> None:
    cfg = CompilerConfig(
        n_layers=2,
        hidden_size=32,
        n_heads=4,
        head_dim=8,
        ffn_size=64,
        vocab_size=256,
        max_seq_len=128,
    )
    source_lm = TinyCompilerLM(cfg, init_seed=23)
    frozen_slice = make_full_compiler_slice(source_lm)
    transfer_model = LinearTransferModel(
        backbone=frozen_slice,
        input_dim=8,
        output_dim=4,
        init_seed=29,
        loss_kind="mse",
    )

    # Snapshot all weights before knockout to verify strict zero weight mutation
    lm_weights_before = {k: v.detach().clone() for k, v in source_lm.state_dict().items()}
    tm_weights_before = {k: v.detach().clone() for k, v in transfer_model.state_dict().items()}

    # Synthetic continuous MSE evaluation batches (like C1a/C2)
    b_gen = torch.Generator(device="cpu").manual_seed(101)
    eval_batches: list[TaskBatch] = []
    for _ in range(2):
        inp = torch.randn((4, 24, 8), generator=b_gen)
        tgt = torch.randn((4, 24, 4), generator=b_gen)
        mask = torch.zeros((4, 24), dtype=torch.float32)
        mask[:, 12:] = 1.0
        eval_batches.append(TaskBatch(inputs=inp, targets=tgt, mask=mask, length=12))

    res = run_causal_head_knockout_on_task(
        transfer_model,
        eval_batches,
        source_lm=source_lm,
        rank_by="induction",
        top_ks=(1, 2, 4),
        n_random_draws=5,
        seed=1142,
        probe_kwargs={"batch_size": 2, "repeat_lens": (17, 31, 47)},
    )

    # Verify zero weight mutation on both source_lm and transfer_model
    for k, v in source_lm.state_dict().items():
        assert torch.equal(v, lm_weights_before[k]), f"source_lm weight mutated: {k}"
    for k, v in transfer_model.state_dict().items():
        assert torch.equal(v, tm_weights_before[k]), f"transfer_model weight mutated: {k}"

    # Verify top-level schema
    assert math.isfinite(res["baseline_mse"]) and res["baseline_mse"] >= 0.0
    assert res["loss_kind"] == "mse"
    assert res["rank_by"] == "induction"
    assert res["n_layers"] == 2
    assert res["n_heads"] == 4
    assert res["n_random_draws"] == 5
    assert len(res["head_scores"]) == 2 and len(res["head_scores"][0]) == 4
    assert len(res["ranked_heads"]) == 8
    assert set(res["results_by_k"].keys()) == {1, 2, 4}

    for k in (1, 2, 4):
        rk = res["results_by_k"][k]
        assert rk["k"] == k
        assert len(rk["ablated_heads"]) == k
        assert math.isfinite(rk["ablated_mse"]) and rk["ablated_mse"] >= 0.0
        assert rk["delta_mse"] == pytest.approx(rk["ablated_mse"] - res["baseline_mse"], abs=1e-7)
        assert len(rk["random_mses"]) == 5
        expected_mean = sum(rk["random_mses"]) / 5.0
        expected_std = math.sqrt(sum((v - expected_mean) ** 2 for v in rk["random_mses"]) / 4.0)
        assert rk["random_mean"] == pytest.approx(expected_mean, abs=1e-7)
        assert rk["random_std"] == pytest.approx(expected_std, abs=1e-7)
        if expected_std > 1e-12:
            expected_z = (rk["ablated_mse"] - expected_mean) / expected_std
            assert rk["z_score"] == pytest.approx(expected_z, abs=1e-6)
        assert math.isfinite(rk["z_score"]) or expected_std <= 1e-12

    # Determinism check with explicit head_scores
    res_explicit = run_causal_head_knockout_on_task(
        transfer_model,
        eval_batches,
        head_scores=res["head_scores"],
        top_ks=(1, 2, 4),
        n_random_draws=5,
        seed=1142,
    )
    assert res_explicit["baseline_mse"] == pytest.approx(res["baseline_mse"], abs=1e-7)
    for k in (1, 2, 4):
        assert res_explicit["results_by_k"][k]["z_score"] == pytest.approx(
            res["results_by_k"][k]["z_score"], abs=1e-6
        )


# ---------------------------------------------------------------------------
# 5. Quick End-to-End Smoke Test of train_compiler_v3
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("stream_name", ["noisy_majority", "multi_key_vote"])
def test_train_compiler_v3_smoke(tmp_path: Path, stream_name: str) -> None:
    cfg = CompilerConfig(
        n_layers=2,
        hidden_size=32,
        n_heads=4,
        head_dim=8,
        ffn_size=64,
        vocab_size=256,
        max_seq_len=128,
    )
    model, metrics = train_compiler_v3(
        cfg,
        stream_name=stream_name,
        objective="causal",
        total_tokens=2 * 4 * 64,
        batch_size=4,
        seq_len=64,
        device="cpu",
        dtype=torch.float32,
        seed=42,
        verbose=False,
        eval_batches=1,
        ckpt_dir=tmp_path / stream_name,
        ckpt_every=2,
        probe_kwargs={"batch_size": 2, "repeat_lens": (17, 31, 47)},
        agg_probe_kwargs={"batch_size": 2, "seq_len": 64},
    )
    assert metrics["completed_steps"] == 2
    assert math.isfinite(metrics["eval_loss"])
    curve_path = Path(metrics["curve_path"])
    assert curve_path.exists()
    entries = [json.loads(line) for line in curve_path.read_text(encoding="utf-8").strip().splitlines()]
    assert len(entries) == 1
    assert "noisy_majority_acc" in entries[0]
    assert "multi_key_vote_acc" in entries[0]
    assert "mean_prior_occ_attn_entropy" in entries[0]
    assert model.non_embedding_param_count() == metrics["non_emb_params"]
