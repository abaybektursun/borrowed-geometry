"""Pure-CPU unit tests for Phase 4 High-Power Causal Counterfactual Suite."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from studies.clean_neuron_evolution.v5_physics.run_p4_causal_suite import (
    HierarchicalTopicMarkovGrammar,
    NeuronGradientMasker,
    SyntheticTransformer,
    compute_grpo_group_advantages,
    compute_layer_f1_fp32,
    compute_pi_loc_fp32,
    evaluate_pythia_replay_gates,
    evaluate_synthetic_model,
    extract_integer_answer,
    generate_verifiable_math_problems,
    select_zone1_and_norm_matched_random_neurons,
    warmup_cosine_lr,
)


# -----------------------------------------------------------------------------
# 1. Exact Bayes-Optimal Grammar Entropy H*
# -----------------------------------------------------------------------------


def test_hierarchical_grammar_exact_bayes_entropy() -> None:
    """Closed-form H* matches exact discrete sum (<1e-12) and Monte Carlo oracle NLL (<0.02)."""
    grammar = HierarchicalTopicMarkovGrammar(
        n_topics=6, topic_vocab=20, n_func=10, p_func=0.25, p_switch=0.12, zipf_s=1.15
    )
    h_star = grammar.exact_bayes_entropy_nats()

    # Exact discrete entropy check for every latent topic k
    for k in range(grammar.n_topics):
        p = grammar.exact_next_token_probs(k)
        assert np.isclose(np.sum(p), 1.0, atol=1e-12)
        h_discrete = float(-np.sum(p * np.log(p)))
        assert abs(h_star - h_discrete) < 1e-12

    # Monte Carlo empirical oracle cross-entropy check
    seqs = grammar.sample_sequences(n_seqs=800, seq_len=64, seed=123)
    assert seqs.shape == (800, 64)
    assert np.all(grammar.token_to_topic[seqs[:, 0]] >= 0)  # pos 0 always content
    oracle_nll = grammar.oracle_nll_nats(seqs)
    assert abs(oracle_nll - h_star) < 0.02, f"oracle_nll={oracle_nll:.4f} vs H*={h_star:.4f}"


# -----------------------------------------------------------------------------
# 2. Law 1 Orthogonal-Gate Control (post_norm__swiglu_frozen_gate)
# -----------------------------------------------------------------------------


def test_post_norm_swiglu_frozen_gate_zero_grad_and_invariance() -> None:
    """W_gate stays strictly frozen (requires_grad=False, grad=None, bit-exact) while W_up/W_down train."""
    torch.manual_seed(0)
    model = SyntheticTransformer(
        vocab_size=64,
        cell_type="post_norm__swiglu_frozen_gate",
        n_layers=4,
        d_model=32,
        n_heads=4,
        d_mlp=64,
        max_seq_len=32,
    )

    init_gates = [blk.mlp.w_gate.weight.detach().clone() for blk in model.blocks]
    init_ups = [blk.mlp.w_up.weight.detach().clone() for blk in model.blocks]
    init_downs = [blk.mlp.w_down.weight.detach().clone() for blk in model.blocks]

    for blk in model.blocks:
        assert blk.mlp.w_gate.weight.requires_grad is False
        assert blk.mlp.w_up.weight.requires_grad is True
        assert blk.mlp.w_down.weight.requires_grad is True

    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=5e-3, weight_decay=0.05)

    x = torch.randint(0, 64, (8, 16), dtype=torch.long)
    for _ in range(3):
        logits, _ = model(x)
        loss = F.cross_entropy(logits[:, :-1, :].reshape(-1, 64), x[:, 1:].reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        for blk in model.blocks:
            assert blk.mlp.w_gate.weight.grad is None
            assert blk.mlp.w_up.weight.grad is not None
            assert float(blk.mlp.w_up.weight.grad.abs().sum().item()) > 0.0
            assert blk.mlp.w_down.weight.grad is not None
            assert float(blk.mlp.w_down.weight.grad.abs().sum().item()) > 0.0
        opt.step()

    for idx, blk in enumerate(model.blocks):
        assert torch.equal(blk.mlp.w_gate.weight.detach(), init_gates[idx])
        assert not torch.allclose(blk.mlp.w_up.weight.detach(), init_ups[idx])
        assert not torch.allclose(blk.mlp.w_down.weight.detach(), init_downs[idx])

    # Also verify evaluate_synthetic_model computes finite val_loss and F1_trained / F1_init
    ev = evaluate_synthetic_model(model, x.numpy(), batch_size=4, device=torch.device("cpu"), seed=7)
    assert np.isfinite(ev["val_loss"])
    assert ev["f1_trained_mean"] > 0.0
    assert ev["f1_init_mean"] > 0.0
    assert ev["f1_ratio_mean"] > 0.0


# -----------------------------------------------------------------------------
# 3. GRPO Group Advantage + Neuron Gradient Mask Hook + Pi_loc
# -----------------------------------------------------------------------------


class _MockSwiGLUMLP(nn.Module):
    def __init__(self, d_model: int, d_mlp: int):
        super().__init__()
        self.gate_proj = nn.Linear(d_model, d_mlp, bias=False)
        self.up_proj = nn.Linear(d_model, d_mlp, bias=False)
        self.down_proj = nn.Linear(d_mlp, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class _MockHFSwiGLUModel(nn.Module):
    def __init__(self, vocab_size: int = 48, d_model: int = 24, d_mlp: int = 40, n_layers: int = 2):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model)
        self.model = nn.Module()
        layers = []
        for _ in range(n_layers):
            blk = nn.Module()
            blk.mlp = _MockSwiGLUMLP(d_model, d_mlp)
            layers.append(blk)
        self.model.layers = nn.ModuleList(layers)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, input_ids: torch.Tensor) -> SimpleNamespace:
        h = self.embed(input_ids)
        for blk in self.model.layers:
            h = h + blk.mlp(h)
        return SimpleNamespace(logits=self.lm_head(h))


def test_grpo_group_advantages_and_answer_parser() -> None:
    """Group advantages have zero mean, unit std on non-degenerate rewards, and exact 0 on ties."""
    adv = compute_grpo_group_advantages([1.0, 0.0, 1.0, 0.0])
    assert adv.shape == (4,)
    assert abs(float(adv.mean().item())) < 1e-6
    assert abs(float(adv.std(unbiased=False).item()) - 1.0) < 1e-5
    assert float(adv[0]) > 0.0 and float(adv[1]) < 0.0

    # All-equal group -> exact zeros, no NaN
    adv_zero = compute_grpo_group_advantages([1.0, 1.0, 1.0, 1.0])
    assert torch.all(adv_zero == 0.0)
    assert torch.isfinite(adv_zero).all()

    # Math problem generator & answer extraction
    probs = generate_verifiable_math_problems(6, seed=0)
    assert len(probs) == 6
    assert extract_integer_answer("First 10*2=20. Therefore \\boxed{42}.") == 42
    assert extract_integer_answer("The answer is #### -17") == -17
    assert extract_integer_answer("Total is 105.") == 105
    assert extract_integer_answer("No numbers here") is None


def test_grpo_neuron_gradient_mask_hook_and_pi_loc() -> None:
    """NeuronGradientMasker zeros grads & locks weights on frozen neurons even under weight decay."""
    torch.manual_seed(11)
    model = _MockHFSwiGLUModel(vocab_size=48, d_model=24, d_mlp=40, n_layers=2)
    base_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    frozen = {0: [2, 7, 15], 1: [0, 39]}
    masker = NeuronGradientMasker(model, frozen).install()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2, weight_decay=0.1)

    x = torch.randint(0, 48, (4, 12), dtype=torch.long)
    out = model(x)
    loss = F.cross_entropy(out.logits[:, :-1, :].reshape(-1, 48), x[:, 1:].reshape(-1))
    opt.zero_grad(set_to_none=True)
    loss.backward()

    # Check exact zero gradient on frozen neurons and nonzero gradient on unfrozen neurons
    for l_idx, f_ns in frozen.items():
        mlp = model.model.layers[l_idx].mlp
        f_t = torch.tensor(f_ns, dtype=torch.long)
        unfrozen = [i for i in range(40) if i not in set(f_ns)]
        u_t = torch.tensor(unfrozen, dtype=torch.long)

        assert torch.all(mlp.gate_proj.weight.grad[f_t] == 0.0)
        assert torch.all(mlp.up_proj.weight.grad[f_t] == 0.0)
        assert torch.all(mlp.down_proj.weight.grad[:, f_t] == 0.0)

        assert float(mlp.gate_proj.weight.grad[u_t].abs().sum().item()) > 0.0
        assert float(mlp.up_proj.weight.grad[u_t].abs().sum().item()) > 0.0
        assert float(mlp.down_proj.weight.grad[:, u_t].abs().sum().item()) > 0.0

    opt.step()
    masker.restore_frozen_weights()
    masker.remove()

    # Frozen neurons must have bit-exact zero weight delta even with weight_decay=0.1
    for l_idx, f_ns in frozen.items():
        mlp = model.model.layers[l_idx].mlp
        f_t = torch.tensor(f_ns, dtype=torch.long)
        assert torch.equal(mlp.gate_proj.weight[f_t], base_sd[f"model.layers.{l_idx}.mlp.gate_proj.weight"][f_t])
        assert torch.equal(mlp.up_proj.weight[f_t], base_sd[f"model.layers.{l_idx}.mlp.up_proj.weight"][f_t])
        assert torch.equal(mlp.down_proj.weight[:, f_t], base_sd[f"model.layers.{l_idx}.mlp.down_proj.weight"][:, f_t])

    # Pi_loc computed with Zone-1 == frozen must be exactly 0.0!
    pi = compute_pi_loc_fp32(model, base_sd, frozen)
    assert pi["mean_z1_delta_w_sq"] == pytest.approx(0.0, abs=1e-12)
    assert pi["mean_z2_delta_w_sq"] > 0.0
    assert pi["pi_loc"] == pytest.approx(0.0, abs=1e-12)

    # Verify norm-matched random-5% neuron selection is disjoint and norm-matched
    rng = np.random.default_rng(0)
    f1_map = {0: rng.uniform(1.0, 10.0, size=40), 1: rng.uniform(1.0, 10.0, size=40)}
    norm_map = {0: rng.uniform(0.5, 2.0, size=40), 1: rng.uniform(0.5, 2.0, size=40)}
    top5, rand5, stats = select_zone1_and_norm_matched_random_neurons(f1_map, norm_map, top_frac=0.05, seed=0)
    for l_idx in (0, 1):
        assert len(top5[l_idx]) == len(rand5[l_idx]) == 2
        assert set(top5[l_idx]).isdisjoint(set(rand5[l_idx]))
    assert stats["norm_match_rel_diff"] < 0.15


# -----------------------------------------------------------------------------
# 4. Pythia Replay LR Schedule, Gates, and Layer F1
# -----------------------------------------------------------------------------


def test_warmup_cosine_lr_and_pythia_gates() -> None:
    """Verify warmup+cosine LR schedule and all 3 hard pre-registered Pythia gates."""
    lr0 = warmup_cosine_lr(0, total_steps=2000, base_lr=3e-4, warmup_steps=100)
    lr99 = warmup_cosine_lr(99, total_steps=2000, base_lr=3e-4, warmup_steps=100)
    lr_end = warmup_cosine_lr(1999, total_steps=2000, base_lr=3e-4, warmup_steps=100, min_lr_ratio=0.1)
    assert lr0 == pytest.approx(3e-4 / 100.0)
    assert lr99 == pytest.approx(3e-4)
    assert lr_end < 3.5e-5

    # Gate pass case
    gates_pass = evaluate_pythia_replay_gates(
        eval_base={"val_loss": 4.20, "mean_auroc_A": 0.78, "mean_auroc_B": 0.54},
        eval_arm1={"val_loss": 3.50, "mean_auroc_A": 0.85, "mean_auroc_B": 0.72},
        eval_arm2={"val_loss": 3.55, "mean_auroc_A": 0.65, "mean_auroc_B": 0.60},
        eval_arm3={"val_loss": 3.54, "mean_auroc_A": 0.84, "mean_auroc_B": 0.71},
        eval_arm4={"val_loss": 3.52, "mean_auroc_A": 0.77, "mean_auroc_B": 0.56},
    )
    assert gates_pass["no_collapse_gate"]["pass"] is True
    assert gates_pass["arm1_growth_gate"]["pass"] is True
    assert gates_pass["manipulation_gate"]["pass"] is True
    assert gates_pass["all_gates_pass"] is True

    # Gate fail case (manipulation drop too small)
    gates_fail = evaluate_pythia_replay_gates(
        eval_base={"val_loss": 4.20, "mean_auroc_A": 0.78, "mean_auroc_B": 0.54},
        eval_arm1={"val_loss": 3.50, "mean_auroc_A": 0.85, "mean_auroc_B": 0.72},
        eval_arm2={"val_loss": 3.55, "mean_auroc_A": 0.80, "mean_auroc_B": 0.70},
        eval_arm3={"val_loss": 3.54, "mean_auroc_A": 0.84, "mean_auroc_B": 0.71},
        eval_arm4={"val_loss": 3.52, "mean_auroc_A": 0.77, "mean_auroc_B": 0.56},
    )
    assert gates_fail["manipulation_gate"]["pass"] is False
    assert gates_fail["all_gates_pass"] is False

    # Layer F1 sanity check: sparse spiky activations have F1 > 1.5
    rng = np.random.default_rng(0)
    a = np.zeros((500, 32), dtype=np.float32)
    for j in range(32):
        idx = rng.choice(500, size=5, replace=False)
        a[idx, j] = 10.0
    f1 = compute_layer_f1_fp32(a, top_q=0.01, seed=0)
    assert f1["f1_layer"] > 1.5
