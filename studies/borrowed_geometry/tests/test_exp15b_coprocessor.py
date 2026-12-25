"""Unit and end-to-end smoke tests for Experiment 15B (The Platonic Coprocessor)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
import pytest
import torch
import torch.nn as nn

from studies.borrowed_geometry.experiments.exp15b_coprocessor import (
    main as exp15b_main,
)
from studies.borrowed_geometry.lib.backbones import FrozenHFSlice, ScalarRMSMatcher
from studies.borrowed_geometry.lib.exp14_periodic_splitbrain import (
    SplitBrainDomainGraftModel,
)
from studies.borrowed_geometry.lib.exp15b_coprocessor import (
    MITBIH_TEST_RECORDS,
    MITBIH_TRAIN_RECORDS,
    ContactControllerWrapper,
    ContactHopperFaultEnv,
    KuramotoSivashinskyPDETask,
    NominalContactController,
    OnlineFFRLSController,
    OracleContactController,
    PhysioNetECGTask,
    ScratchTransformerController,
    benchmark_hot_swap_coprocessor,
    encode_mitbih_212,
    evaluate_contact_controller,
    evaluate_streaming_ff_rls,
    evaluate_streaming_linear_ar,
    integrate_ks_batch,
    parse_mitbih_header,
    read_mitbih_212,
    train_contact_dagger,
)
from studies.borrowed_geometry.lib.transfer import LinearTransferModel


# ---------------------------------------------------------------------------
# 1. World 1: MIT-BIH Format-212 Decoder & PhysioNetECGTask
# ---------------------------------------------------------------------------

def test_mitbih_212_exact_bit_roundtrip() -> None:
    """Exact bit-level roundtrip of MIT-BIH Format-212 including signed 12-bit boundaries."""
    rng = np.random.default_rng(15101)
    boundary = np.array(
        [
            [-2048, 2047],
            [-1, 0],
            [1, -2047],
            [1024, -1024],
            [2046, -2],
            [511, -512],
        ],
        dtype=np.int32,
    )
    random_samples = rng.integers(-2048, 2048, size=(128, 2), dtype=np.int32)
    samples = np.vstack([boundary, random_samples])

    encoded = encode_mitbih_212(samples)
    assert len(encoded) == (samples.size // 2) * 3

    decoded = read_mitbih_212(encoded, n_channels=2)
    assert decoded.dtype == np.int32
    assert decoded.shape == samples.shape
    np.testing.assert_array_equal(decoded, samples)


def test_mitbih_header_parser_and_subject_disjoint_ecg_task() -> None:
    hea_sample = (
        "100 2 360 650000\n"
        "100.dat 212 200 11 1024 995 -22131 0 MLII\n"
        "100.dat 212 200(1024)/mV 11 1024 1011 20052 0 V5\n"
        "# 69 M 1085 1629 x1\n"
    )
    hdr = parse_mitbih_header(hea_sample)
    assert hdr["record_name"] == "100"
    assert hdr["n_sig"] == 2
    assert hdr["fs"] == 360.0
    assert hdr["gains"] == [200.0, 200.0]
    assert hdr["baselines"] == [1024.0, 1024.0]

    # Strict subject-disjoint split (16 train, 8 unseen held-out patients)
    assert len(MITBIH_TRAIN_RECORDS) == 16
    assert len(MITBIH_TEST_RECORDS) == 8
    assert set(MITBIH_TRAIN_RECORDS).isdisjoint(set(MITBIH_TEST_RECORDS))

    train_task = PhysioNetECGTask(split="train", synthetic_fallback=True)
    test_task = PhysioNetECGTask(split="test", synthetic_fallback=True)
    assert train_task.num_subjects == 16
    assert test_task.num_subjects == 8

    for L in (16, 32, 64):
        b = test_task.sample(batch_size=8, length=L, seed=100 + L)
        assert b.inputs.shape == (8, L, 2)
        assert b.targets.shape == (8, L, 2)
        assert b.mask.shape == (8, L)
        assert torch.isfinite(b.inputs).all()
        assert torch.isfinite(b.targets).all()
        # Next-step continuity: target[t] == input[t+1]
        assert torch.allclose(b.targets[:, :-1, :], b.inputs[:, 1:, :])

    rls_m = evaluate_streaming_ff_rls(test_task, (16, 32), n_episodes=8)
    ar_m = evaluate_streaming_linear_ar(
        train_task, test_task, (16, 32), n_train_episodes=16, n_eval_episodes=8
    )
    assert all(np.isfinite(v) for v in rls_m.values())
    assert all(np.isfinite(v) for v in ar_m.values())


# ---------------------------------------------------------------------------
# 2. World 2: Kuramoto-Sivashinsky PDE ETDRK4 Solver & Viscosity Shock
# ---------------------------------------------------------------------------

def test_ks_pde_finiteness_and_viscosity_shock_discontinuity() -> None:
    """Verify ETDRK4 finiteness, pool vs fresh sampling, and measurable viscosity shock."""
    # Run two trajectories with identical seed/nu_pre: one with shock to extreme nu_post,
    # one with no shock (nu_post == nu_pre), and confirm divergence starts strictly after shock.
    m_shock, nu_pre_s, nu_post_s = integrate_ks_batch(
        batch_size=4,
        n_steps=20,
        seed=2026,
        n_burnin=30,
        nu_pre_range=(0.9, 0.9),
        nu_post_range=(1.7, 1.7),
        shock_step=10,
    )
    m_noshock, _, _ = integrate_ks_batch(
        batch_size=4,
        n_steps=20,
        seed=2026,
        n_burnin=30,
        nu_pre_range=(0.9, 0.9),
        nu_post_range=(0.9, 0.9),
        shock_step=10,
    )
    assert m_shock.shape == (4, 21, 16)
    assert np.isfinite(m_shock).all()
    assert np.allclose(nu_pre_s, 0.9)
    assert np.allclose(nu_post_s, 1.7)
    # Identical up to shock_step (t=0..10), strictly diverging after shock (t=11..20)
    np.testing.assert_allclose(m_shock[:, :11, :], m_noshock[:, :11, :], atol=1e-6)
    post_diff = float(np.abs(m_shock[:, 11:, :] - m_noshock[:, 11:, :]).max())
    assert post_diff > 1e-2, f"Expected viscosity shock divergence > 1e-2, got {post_diff}"

    # Task pool & fresh eval
    ks_pool = KuramotoSivashinskyPDETask(pool_size=16, pool_length=32, n_burnin=20)
    ks_fresh = KuramotoSivashinskyPDETask(pool_size=0, n_burnin=20)
    b_p = ks_pool.sample(batch_size=6, length=16, seed=7)
    b_f = ks_fresh.sample(batch_size=6, length=32, seed=8)
    assert b_p.inputs.shape == (6, 16, 16) and torch.isfinite(b_p.inputs).all()
    assert b_f.inputs.shape == (6, 32, 16) and torch.isfinite(b_f.inputs).all()


# ---------------------------------------------------------------------------
# 3. World 3: ContactHopperFaultEnv (Contact Impulse, Fault, Oracle vs Nominal)
# ---------------------------------------------------------------------------

def test_contact_hopper_fault_env_contact_and_oracle_vs_nominal_gap() -> None:
    """Verify unilateral contact impulse, Coulomb friction, hidden fault at t=40,
    and large Oracle vs Nominal PD tracking gap.
    """
    env = ContactHopperFaultEnv(T=100, t_shock=40)
    ep = env.sample_episodes(batch_size=16, seed=15301)

    # Check unilateral contact force & Coulomb friction discontinuities
    p_post = env.params_at_step(ep, 40)
    p_pre = env.params_at_step(ep, 39)
    # Pre-shock alpha == 1.0, post-shock exactly 1 joint has alpha in [0.30, 0.50]
    assert torch.allclose(p_pre["alpha"], torch.ones_like(p_pre["alpha"]))
    fault_vals = p_post["alpha"].min(dim=-1).values
    assert (fault_vals >= 0.30).all() and (fault_vals <= 0.50).all()
    assert torch.allclose(p_post["alpha"].max(dim=-1).values, torch.ones(16, dtype=torch.float64))

    # Zero contact force above ground (z > 0), positive F_n & opposing Coulomb F_x when z < 0
    z_air = torch.full((16,), 0.10, dtype=torch.float64)
    z_gnd = torch.full((16,), -0.05, dtype=torch.float64)
    vx_pos = torch.full((16,), 0.50, dtype=torch.float64)
    vz_dn = torch.full((16,), -0.20, dtype=torch.float64)
    fx_air, fn_air = env.contact_forces(z_air, vx_pos, vz_dn, p_post)
    fx_gnd, fn_gnd = env.contact_forces(z_gnd, vx_pos, vz_dn, p_post)
    assert torch.allclose(fn_air, torch.zeros_like(fn_air))
    assert torch.allclose(fx_air, torch.zeros_like(fx_air))
    assert (fn_gnd > 0.0).all()
    assert (fx_gnd < 0.0).all()  # Opposes positive vx

    # Oracle vs Nominal PD gap + real ground contact during rollouts
    m_oracle = evaluate_contact_controller(OracleContactController(), env, n_episodes=16, seed=15901)
    m_nom = evaluate_contact_controller(NominalContactController(), env, n_episodes=16, seed=15901)
    m_rls = evaluate_contact_controller(OnlineFFRLSController(lam=0.92), env, n_episodes=16, seed=15901)

    assert m_oracle["crash_rate"] == 0.0
    assert m_oracle["contact_fraction"] > 0.05, f"Expected real ground contact, got {m_oracle['contact_fraction']}"
    assert m_oracle["post_shock_rmse"] < 0.10, f"Oracle post_shock_rmse too high: {m_oracle}"
    assert m_nom["post_shock_rmse"] > 3.0 * m_oracle["post_shock_rmse"], (
        f"Expected clear Oracle vs Nominal gap: oracle={m_oracle['post_shock_rmse']:.4f}, "
        f"nominal={m_nom['post_shock_rmse']:.4f}"
    )
    assert np.isfinite(m_rls["post_shock_rmse"])

    # Quick DAgger smoke test on tiny ScratchTransformerController
    env_short = ContactHopperFaultEnv(T=20, t_shock=10)
    ctrl_model = ScratchTransformerController(
        input_dim=env_short.input_dim,
        output_dim=env_short.output_dim,
        hidden_dim=32,
        num_layers=2,
        n_heads=4,
        intermediate_dim=64,
        init_seed=7,
    )
    dlog = train_contact_dagger(
        ctrl_model,
        env_short,
        device="cpu",
        n_rounds=1,
        init_steps=2,
        dagger_steps=2,
        batch_size=4,
        n_rollout_eps=4,
        verbose=False,
        context_len=8,
    )
    assert np.isfinite(dlog["final_loss"])
    wrap = ContactControllerWrapper(ctrl_model, env_short, device="cpu", context_len=8)
    m_ctrl = evaluate_contact_controller(wrap, env_short, n_episodes=4, seed=123)
    assert np.isfinite(m_ctrl["post_shock_rmse"])


# ---------------------------------------------------------------------------
# 4. Hot-Swap Coprocessor Benchmark: Exact 0.00% Forgetting on Dummy Crystal
# ---------------------------------------------------------------------------

def test_hotswap_benchmark_exact_zero_forgetting(tmp_path: Path) -> None:
    """Verify 1 shared crystal driving 3 worlds with exact 0.00% bit-identical forgetting."""
    from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM

    ckpt_dir = tmp_path / "dummy_qwen3"
    torch.manual_seed(15401)
    cfg = Qwen3MoeConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        moe_intermediate_size=16,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_experts=4,
        num_experts_per_tok=2,
        decoder_sparse_step=1,
        max_position_embeddings=128,
    )
    Qwen3MoeForCausalLM(cfg).eval().save_pretrained(ckpt_dir, safe_serialization=True)

    crystal = FrozenHFSlice.from_pretrained_selective(
        ckpt_dir,
        start=1,
        end=2,
        compute_dtype=torch.float32,
        mode="pretrained",
        device="cpu",
        zero_mlp=True,
    )

    w1 = LinearTransferModel(crystal, 2, 2, stats_matcher=ScalarRMSMatcher(1.0), loss_kind="mse", pre_readout_rmsnorm=True)
    w2 = LinearTransferModel(crystal, 16, 16, stats_matcher=ScalarRMSMatcher(1.0), loss_kind="mse", pre_readout_rmsnorm=True)
    w3 = SplitBrainDomainGraftModel(crystal, 20, 2, loss_kind="mse", d_ff=16)

    bench = benchmark_hot_swap_coprocessor(
        crystal,
        {"world1_ecg": w1, "world2_ks": w2, "world3_contact": w3},
        world_seq_lens={"world1_ecg": 16, "world2_ks": 16, "world3_contact": 8},
        device="cpu",
        n_warmup=2,
        n_iters=10,
        seed=42,
    )

    assert bench["shared_crystal_verified"] is True
    assert bench["all_bit_identical"] is True
    assert bench["forgetting_pct"] == 0.0
    assert bench["hot_swap_ms_p50"] < 1.0
    for wname in ("world1_ecg", "world2_ks", "world3_contact"):
        assert bench["forgetting_by_world"][wname]["bit_identical"] is True
        assert bench["forgetting_by_world"][wname]["max_abs_diff"] == 0.0
        assert bench["per_world"][wname]["hz_p50"] > 0.0


# ---------------------------------------------------------------------------
# 5. End-to-End Dry Run Across All 4 Phases
# ---------------------------------------------------------------------------

def test_exp15b_dry_end_to_end(tmp_path: Path) -> None:
    """Run exp15b_coprocessor.py --dry across all 4 phases and verify JSON artifacts."""
    out_dir = tmp_path / "exp15b_dry_out"
    rc = exp15b_main(
        [
            "--out-dir",
            str(out_dir),
            "--device",
            "cpu",
            "--dtype",
            "float32",
            "--phases",
            "world1_ecg",
            "world2_ks",
            "world3_contact",
            "hotswap",
            "--dry",
        ]
    )
    assert rc == 0

    for rel in (
        "world1_ecg/results.json",
        "world2_ks/results.json",
        "world3_contact/results.json",
        "hotswap_benchmark.json",
        "summary.json",
    ):
        p = out_dir / rel
        assert p.is_file(), f"Missing expected artifact: {p}"

    w1 = json.loads((out_dir / "world1_ecg/results.json").read_text())
    assert set(w1["models"].keys()) == {
        "ff_rls",
        "linear_ar4",
        "scratch_transformer",
        "qwen3_30b_attn_only",
        "qwen3_30b_row_shuffle",
    }

    w2 = json.loads((out_dir / "world2_ks/results.json").read_text())
    assert set(w2["models"].keys()) == {
        "ff_rls",
        "linear_ar4",
        "scratch_transformer",
        "qwen3_30b_attn_only_k1",
        "qwen3_30b_attn_only_k2",
        "qwen3_30b_row_shuffle",
    }

    w3 = json.loads((out_dir / "world3_contact/results.json").read_text())
    assert set(w3["models"].keys()) == {
        "ff_rls_092",
        "scratch_transformer",
        "qwen3_30b_split_brain",
        "qwen3_30b_linear_lens",
        "qwen3_30b_row_shuffle_split_brain",
    }

    hs = json.loads((out_dir / "hotswap_benchmark.json").read_text())
    assert hs["all_bit_identical"] is True
    assert hs["forgetting_pct"] == 0.0
    assert all(hs["loaded_trained_ckpts"].values())

    summary = json.loads((out_dir / "summary.json").read_text())
    assert set(summary["phases"].keys()) == {"world1_ecg", "world2_ks", "world3_contact"}
