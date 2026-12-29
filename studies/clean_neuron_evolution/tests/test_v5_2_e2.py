"""Pure-CPU unit tests for V5.2 E2 (`v5_2_e2_domain_and_padding_bridge.py`).

Covers all Audit Gate 0 mechanical invariants without downloading HF weights or datasets:
  1. Disjoint cluster splits & zero-padding packing for all 3 domains (`D_pre` article-grouped,
     `D_math` & `D_code` problem-grouped) + unpacked right-padded GSM8K construction.
  2. Haar-orthogonal `fp64` QR generation with Mezzadri (2007) sign correction.
  3. Exact-rank fraction matching `< 1e-4` (including heavy exact-tie stress test!) +
     empty-bulk `0.0` fallback + single-layer `identity_control < 1e-7`.
  4. Energy-matched rotated threshold (`rot_energy_matched`, zero & cond_mean) matching
     native's exact removed energy & centered energy on heavy-tailed activations.
  5. Cluster-level paired bootstrap + MBPP zero-ablation NLL inversion handling (strict JSON,
     zero NaN/Inf).
  6. Arm 0 (`unpadded_clean`, B=1) vs Arm 1 (`rightpad_masked`, `attention_mask=0` on pads)
     vs Arm 1b (`rightpad`, `attention_mask=None`, cal=real, score=real) causal right-pad
     logit & KL equivalence in pure `fp32` using a REAL causal self-attention SwiGLU model,
     plus 2x2 factorial support mask verification & 4-layer simultaneous arm.
  7. Strict shard `config_hash` provenance verification & mismatch rejection.
"""
from __future__ import annotations

import json
import math
import weakref
from pathlib import Path
from types import SimpleNamespace
from typing import List, Optional

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from studies.clean_neuron_evolution.lib.mlp_adapter import MLPAdapter
from studies.clean_neuron_evolution.v5_physics import v5_2_e2_domain_and_padding_bridge as e2_mod
from studies.clean_neuron_evolution.v5_physics.v5_2_e2_domain_and_padding_bridge import (
    ExactRankAblationTracker,
    FRAC_DIFF_GATE,
    IDENTITY_KL_GATE,
    _build_global_part_a_gate_summary,
    _evaluate_single_model_e2,
    _kl_and_nll_from_logits_exact_fp64,
    _safe_delta_pct_nll,
    build_unpacked_rightpad_gsm8k,
    calibrate_per_neuron_v5_thresholds_and_mu_cond,
    compute_cal_global_threshold_and_mu_cond,
    compute_config_hash,
    compute_exact_rank_spec_from_sorted,
    compute_native_eval_specs,
    compute_rotated_eval_specs,
    enforce_pure_fp32_env,
    evaluate_part_a_domain_fp32,
    evaluate_part_b_padding_bridge_fp32,
    generate_haar_orthogonal_fp64_to_fp32,
    kl_div_from_logits_exact_fp64,
    load_verified_shard,
    make_rotation_seed,
    nll_from_logits_exact_fp64,
    pack_article_grouped_disjoint,
    pack_problem_grouped_disjoint,
    paired_cluster_bootstrap_metrics,
    parse_wikitext_articles,
    save_shard_with_hash,
    select_pinned_revision,
    shard_filename,
)


# ---------------------------------------------------------------------------
# Synthetic Tiny OLMo-3 SwiGLU Model WITH Real Causal Self-Attention (fp32)
# ---------------------------------------------------------------------------

class _TinyRMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * rms * self.weight


class _TinyCausalSelfAttention(nn.Module):
    """Genuine causal multi-head self-attention supporting optional 2D key-padding `attention_mask`."""

    def __init__(self, d_model: int, n_heads: int = 2):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor, attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        B, T, D = x.shape
        q = self.q_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)  # [B, H, T, dh]
        k = self.k_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) * (1.0 / math.sqrt(float(self.head_dim)))

        # Strictly causal mask: position i attends only to j <= i
        causal = torch.triu(torch.ones((T, T), dtype=torch.bool, device=x.device), diagonal=1)
        scores = scores.masked_fill(causal.unsqueeze(0).unsqueeze(0), float("-inf"))

        # Optional 2D key-padding mask [B, T] (1 = real, 0 = pad)
        if attention_mask is not None:
            key_pad = (attention_mask == 0).unsqueeze(1).unsqueeze(2)  # [B, 1, 1, T]
            scores = scores.masked_fill(key_pad, float("-inf"))

        attn = torch.nan_to_num(F.softmax(scores, dim=-1), nan=0.0)
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, T, D)
        return self.o_proj(out)


class _TinySwiGLUMLP(nn.Module):
    def __init__(self, d_model: int, d_mlp: int):
        super().__init__()
        self.gate_proj = nn.Linear(d_model, d_mlp, bias=False)
        self.up_proj = nn.Linear(d_model, d_mlp, bias=False)
        self.down_proj = nn.Linear(d_mlp, d_model, bias=False)
        self.act_fn = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class _TinyCausalOLMo3Layer(nn.Module):
    def __init__(self, d_model: int, d_mlp: int, n_heads: int = 2):
        super().__init__()
        self.self_attn = _TinyCausalSelfAttention(d_model, n_heads=n_heads)
        self.post_attention_layernorm = _TinyRMSNorm(d_model)
        self.mlp = _TinySwiGLUMLP(d_model, d_mlp)
        self.post_feedforward_layernorm = _TinyRMSNorm(d_model)

    def forward(self, x: torch.Tensor, attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        h = x + self.post_attention_layernorm(self.self_attn(x, attention_mask=attention_mask))
        h = h + self.post_feedforward_layernorm(self.mlp(h))
        return h


class _TinyCausalOLMo3Model(nn.Module):
    def __init__(self, vocab: int = 256, d_model: int = 16, d_mlp: int = 64, n_layers: int = 2, n_heads: int = 2):
        super().__init__()
        self.config = SimpleNamespace(model_type="olmo3", vocab_size=vocab, use_cache=False)
        self.embed = nn.Embedding(vocab, d_model)
        self.pos_embed = nn.Embedding(512, d_model)
        self.model = SimpleNamespace(
            layers=nn.ModuleList([_TinyCausalOLMo3Layer(d_model, d_mlp, n_heads=n_heads) for _ in range(n_layers)])
        )
        self.layers = self.model.layers
        self.norm = _TinyRMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab, bias=False)

    def forward(self, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor] = None):
        B, T = input_ids.shape
        pos = torch.arange(T, device=input_ids.device, dtype=torch.long).unsqueeze(0).expand(B, T)
        h = self.embed(input_ids) + self.pos_embed(pos)
        for layer in self.layers:
            h = layer(h, attention_mask=attention_mask)
        logits = self.lm_head(self.norm(h))
        return SimpleNamespace(logits=logits)


class _MockTokenizer:
    def __init__(self, pad_token_id: int = 0, eos_token_id: int = 1, vocab_mod: int = 240):
        self.pad_token_id = pad_token_id
        self.eos_token_id = eos_token_id
        self._vocab_mod = vocab_mod

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        out: List[int] = []
        for tok in text.split():
            if tok == "<pad>":
                out.append(self.pad_token_id)
            else:
                tid = 2 + (sum((i + 1) * ord(c) for i, c in enumerate(tok)) % self._vocab_mod)
                if tid == self.pad_token_id:
                    tid = 2
                out.append(tid)
        return out


def _make_rot_bank(layers: List[int], d_mlp: int, k_rot: int, seed: int = 42):
    rot_bank = {}
    rot_meta = {}
    for l in layers:
        for k in range(k_rot):
            r_cpu, meta = generate_haar_orthogonal_fp64_to_fp32(
                d=d_mlp,
                seed=make_rotation_seed(seed, l, k),
                device=torch.device("cpu"),
            )
            rot_bank[(l, k)] = r_cpu
            rot_meta[(l, k)] = meta
    return rot_bank, rot_meta


# ---------------------------------------------------------------------------
# 1. Disjoint Cluster Splits & Packing Tests (D_pre, D_math, D_code, Part B)
# ---------------------------------------------------------------------------

def test_wikitext_article_parsing_and_disjoint_packing():
    lines = [
        "\n",
        " = Alpha Article = \n",
        "First paragraph " + " ".join(f"a{i}" for i in range(40)) + "\n",
        " = = Career Subsection = = \n",
        "Subsection should stay inside Alpha " + " ".join(f"as{i}" for i in range(40)) + "\n",
        " == Another Subheading == \n",
        "Still inside Alpha.\n",
        " = E = mc^2 = \n",
        "Title with internal equals " + " ".join(f"e{i}" for i in range(60)) + "\n",
    ]
    for k in range(8):
        lines.append(f" = Synthetic Article {k} = \n")
        lines.append(" ".join(f"art{k}_w{j} <pad>" if j % 15 == 0 else f"art{k}_w{j}" for j in range(70)) + "\n")

    articles = parse_wikitext_articles(lines)
    # 10 top-level articles total (subheadings did NOT split Alpha)
    assert len(articles) == 10
    assert "Career Subsection" in articles[0][1]
    assert "Another Subheading" in articles[0][1]
    assert "E_=_mc^2" in articles[1][0]

    tok = _MockTokenizer(pad_token_id=0, eos_token_id=1)
    packed = pack_article_grouped_disjoint(articles, tok, n_docs=8, seq_len=16, seed=42)

    assert packed["cal_ids"].shape == (8, 16)
    assert packed["eval_ids"].shape == (8, 16)
    assert packed["census"]["cal_pad_count"] == 0
    assert packed["census"]["eval_pad_count"] == 0
    assert packed["census"]["cluster_overlap"] == 0
    assert int((packed["cal_ids"] == tok.pad_token_id).sum().item()) == 0
    assert int((packed["eval_ids"] == tok.pad_token_id).sum().item()) == 0
    assert set(packed["cal_cluster_ids"]).isdisjoint(set(packed["eval_cluster_ids"]))
    # Round-robin across 5 articles in each half should cover all 5 distinct articles
    assert packed["census"]["n_eval_unique_clusters_used"] == 5
    assert packed["census"]["n_cal_unique_clusters_used"] == 5


def test_problem_grouped_disjoint_packing_dmath_and_dcode():
    tok = _MockTokenizer(pad_token_id=0, eos_token_id=1)

    # D_math style (50/50 split of GSM8K test)
    all_gsm = [
        (f"gsm8k_test_{i:04d}", f"Question: compute sum {i} " + " ".join(f"q{i}_{j}" for j in range(12)) + f"\nAnswer: {i*2}")
        for i in range(60)
    ]
    cal_gsm = all_gsm[:30]
    eval_gsm = all_gsm[30:]
    d_math = pack_problem_grouped_disjoint(cal_gsm, eval_gsm, tok, n_docs=8, seq_len=20, seed=42, domain_tag="D_math")
    assert d_math["cal_ids"].shape == (8, 20)
    assert d_math["eval_ids"].shape == (8, 20)
    assert d_math["census"]["cal_pad_count"] == 0
    assert d_math["census"]["eval_pad_count"] == 0
    assert d_math["census"]["problem_overlap"] == 0
    assert d_math["census"]["cluster_overlap"] == 0
    # Verify pairwise disjoint problems across all eval blocks
    flat_eval_probs = [p for grp in d_math["eval_block_problem_ids"] for p in grp]
    assert len(flat_eval_probs) == len(set(flat_eval_probs))

    # D_code style (MBPP train+val -> cal, test -> eval)
    mbpp_cal = [
        (f"mbpp_{600 + i}", f"# write func {i}\ndef f{i}(x): return x + " + " + ".join(str(j) for j in range(12)))
        for i in range(30)
    ]
    mbpp_eval = [
        (f"mbpp_{11 + i}", f"# test func {i}\ndef g{i}(y): return y * " + " + ".join(str(j) for j in range(12)))
        for i in range(30)
    ]
    d_code = pack_problem_grouped_disjoint(mbpp_cal, mbpp_eval, tok, n_docs=8, seq_len=20, seed=43, domain_tag="D_code")
    assert d_code["cal_ids"].shape == (8, 20)
    assert d_code["eval_ids"].shape == (8, 20)
    assert d_code["census"]["problem_overlap"] == 0
    assert d_code["census"]["cluster_overlap"] == 0

    # Overlapping problem IDs between cal and eval must fail loudly
    with pytest.raises(AssertionError, match="overlap"):
        pack_problem_grouped_disjoint(cal_gsm, [cal_gsm[0]] + eval_gsm, tok, n_docs=4, seq_len=16, seed=42)


def test_build_unpacked_rightpad_gsm8k_truncation_and_pad_id_gate():
    tok = _MockTokenizer(pad_token_id=100277, eos_token_id=100257)
    cal_items = [
        (f"gsm_cal_{i}", "Question: " + " ".join(f"w{j}" for j in range(3 + i * 2)) + "\nAnswer: 42")
        for i in range(12)
    ]
    eval_items = [
        (f"gsm_eval_{i}", "Question: " + " ".join(f"z{j}" for j in range(3 + i * 2)) + "\nAnswer: 99")
        for i in range(12)
    ]
    res = build_unpacked_rightpad_gsm8k(cal_items, eval_items, tok, n_docs=10, seq_len=16, expected_pad_id=100277)

    assert res["pad_token_id"] == 100277
    assert res["cal"]["padded_ids"].shape == (10, 16)
    assert res["eval"]["padded_ids"].shape == (10, 16)
    assert res["census"]["cal_pad_frac"] > 0.0
    assert res["census"]["eval_pad_frac"] > 0.0
    assert res["census"]["cal_n_truncated"] > 0

    # Verify right-padding alignment with real_mask and unpadded_list
    for i in range(10):
        seq = res["eval"]["unpadded_list"][i]
        L = int(seq.shape[0])
        assert torch.equal(res["eval"]["padded_ids"][i, :L], seq)
        assert bool(res["eval"]["real_mask"][i, :L].all())
        if L < 16:
            assert bool((res["eval"]["padded_ids"][i, L:] == 100277).all())
            assert bool((~res["eval"]["real_mask"][i, L:]).all())

    # Wrong expected_pad_id fails loudly
    with pytest.raises(AssertionError, match="Expected OLMo-3 pad_token_id"):
        build_unpacked_rightpad_gsm8k(cal_items, eval_items, tok, n_docs=4, seq_len=16, expected_pad_id=999)


# ---------------------------------------------------------------------------
# 2. Haar fp64 Orthogonality & Determinism Tests
# ---------------------------------------------------------------------------

def test_haar_orthogonal_fp64_precision_and_determinism():
    r1, diag1 = generate_haar_orthogonal_fp64_to_fp32(64, seed=1234, device=torch.device("cpu"))
    r2, diag2 = generate_haar_orthogonal_fp64_to_fp32(64, seed=1234, device=torch.device("cpu"))
    r3, _ = generate_haar_orthogonal_fp64_to_fp32(64, seed=1235, device=torch.device("cpu"))

    assert r1.dtype == torch.float32
    assert r1.shape == (64, 64)
    assert diag1["orth_err_fp64"] < 1e-12
    assert diag1["orth_err_fp32"] < 1e-5
    assert torch.equal(r1, r2)
    assert not torch.allclose(r1, r3)


# ---------------------------------------------------------------------------
# 3. Exact-Rank Fraction Matching (Tie Stress Test) & Empty-Bulk Fallback
# ---------------------------------------------------------------------------

def test_exact_rank_tie_handling_and_realized_energy_parity():
    torch.manual_seed(0)
    # Create activation tensor with massive exact ties: 40% exact 0.0 and 30% exact +/-0.5
    n_docs, seq_len, d_mlp = 6, 8, 32
    a = torch.randn((n_docs, seq_len, d_mlp), dtype=torch.float32)
    flat = a.reshape(-1)
    flat[: int(0.40 * flat.numel())] = 0.0
    flat[int(0.40 * flat.numel()) : int(0.70 * flat.numel())] = 0.5
    # Flip half of the 0.5s to -0.5 to test cond_mean tie ordering stability
    flat[int(0.55 * flat.numel()) : int(0.70 * flat.numel())] = -0.5
    a = flat.view(n_docs, seq_len, d_mlp)

    mu_cond = torch.linspace(-0.2, 0.2, d_mlp, dtype=torch.float32)
    q = 0.60  # lands strictly inside the massive 0.5/-0.5 tie plateau!

    spec_dict = compute_native_eval_specs(a, mu_cond, cal_tau_nat=0.5, q=q)
    spec = spec_dict["count_spec"]

    # Stream across 3 batches of size 2 using ExactRankAblationTracker
    for mode, expected_energy in (
        ("zero", spec_dict["removed_energy_zero_sum"]),
        ("cond_mean", spec_dict["removed_energy_cond_mean_sum"]),
    ):
        tracker = ExactRankAblationTracker(spec)
        for s in range(0, n_docs, 2):
            _ = tracker.apply_mask_and_ablate(
                a[s : s + 2],
                mode=mode,
                mu_dev=mu_cond if mode == "cond_mean" else None,
            )
        # Exact element count match despite 30% tie plateau!
        assert tracker.ablated_count == spec.target_count
        assert tracker.total_count == a.numel()
        assert abs(tracker.actual_frac - spec.target_frac) == 0.0
        # Realized hook removed energy matches planned energy identically!
        assert abs(tracker.removed_energy_sum - expected_energy) / max(expected_energy, 1e-12) < 1e-5


def test_cal_mu_cond_empty_bulk_fallback_is_strict_zero():
    # Neuron 0 has huge values (never in bottom 50% bulk); neurons 1..3 have small values
    z_cal = torch.tensor(
        [
            [100.0, 0.1, -0.2, 0.3],
            [100.0, 0.2, -0.1, 0.1],
            [100.0, 0.3, -0.3, 0.2],
            [100.0, 0.4, -0.4, 0.4],
        ],
        dtype=torch.float32,
    )
    _, mu_cond, meta = compute_cal_global_threshold_and_mu_cond(z_cal, q=0.50)
    assert meta["n_empty_bulk_neurons"] >= 1
    assert float(mu_cond[0].item()) == 0.0


# ---------------------------------------------------------------------------
# 4. Energy-Matched Rotated Threshold Verification
# ---------------------------------------------------------------------------

def test_energy_matched_rotated_control_matches_native_removed_energy():
    torch.manual_seed(99)
    n_tok, d_mlp = 128, 64
    # Strongly heavy-tailed native activations (sparse spikes + tiny bulk -> small F1_bot)
    a_nat = 0.05 * torch.randn((n_tok, d_mlp), dtype=torch.float32)
    spike_mask = torch.rand((n_tok, d_mlp)) < 0.05
    a_nat = torch.where(spike_mask, 5.0 * torch.randn((n_tok, d_mlp)), a_nat)

    r_cpu, _ = generate_haar_orthogonal_fp64_to_fp32(d_mlp, seed=77, device=torch.device("cpu"))
    z_rot = torch.matmul(a_nat, r_cpu.t())

    cal_tau_nat, mu_nat, _ = compute_cal_global_threshold_and_mu_cond(a_nat, q=0.922)
    cal_tau_rot, mu_rot, _ = compute_cal_global_threshold_and_mu_cond(z_rot, q=0.922)

    nat_spec = compute_native_eval_specs(a_nat, mu_nat, cal_tau_nat, q=0.922)
    rot_spec = compute_rotated_eval_specs(
        z_eval=z_rot,
        mu_cond_rot=mu_rot,
        cal_tau_rot=cal_tau_rot,
        q=0.922,
        target_energy_zero_sum=nat_spec["removed_energy_zero_sum"],
        target_energy_cond_mean_sum=nat_spec["removed_energy_cond_mean_sum"],
    )

    # Heavy-tailed native has strictly LESS energy in bottom 92.2% than rotated (F1 < 1)
    assert rot_spec["F1_global_removed_energy_zero"] < 0.5
    assert rot_spec["F1_global_removed_energy_cond_mean"] < 0.5
    # Therefore energy-matched rotated threshold ablates strictly FEWER elements than 92.2%
    assert rot_spec["energy_zero_spec"].target_frac < 0.922
    assert rot_spec["energy_cond_mean_spec"].target_frac < 0.922
    # And matches native's exact removed energy closely!
    assert rot_spec["energy_match_rel_err_zero"] < 1e-3
    assert rot_spec["energy_match_rel_err_cond_mean"] < 1e-3

    # Verify ExactRankAblationTracker realizes the matched energy identically
    tr_e_zero = ExactRankAblationTracker(rot_spec["energy_zero_spec"])
    _ = tr_e_zero.apply_mask_and_ablate(z_rot, mode="zero")
    assert tr_e_zero.ablated_count == rot_spec["energy_zero_spec"].target_count
    assert (
        abs(tr_e_zero.removed_energy_sum - nat_spec["removed_energy_zero_sum"])
        / nat_spec["removed_energy_zero_sum"]
        < 1e-3
    )

    tr_e_cm = ExactRankAblationTracker(rot_spec["energy_cond_mean_spec"])
    _ = tr_e_cm.apply_mask_and_ablate(z_rot, mode="cond_mean", mu_dev=mu_rot)
    assert tr_e_cm.ablated_count == rot_spec["energy_cond_mean_spec"].target_count
    assert (
        abs(tr_e_cm.removed_energy_sum - nat_spec["removed_energy_cond_mean_sum"])
        / nat_spec["removed_energy_cond_mean_sum"]
        < 1e-3
    )


# ---------------------------------------------------------------------------
# 5. End-to-End Part A Evaluation & Cluster Bootstrap (incl. NLL Inversion)
# ---------------------------------------------------------------------------

def test_evaluate_part_a_end_to_end_exact_frac_and_identity_control():
    enforce_pure_fp32_env()
    torch.manual_seed(123)
    model = _TinyCausalOLMo3Model(vocab=256, d_model=16, d_mlp=64, n_layers=2, n_heads=2).eval()
    adapter = MLPAdapter.from_model(model)
    layers = [0, 1]
    k_rot = 3
    rot_bank, rot_meta = _make_rot_bank(layers, d_mlp=64, k_rot=k_rot, seed=42)

    cal_ids = torch.randint(2, 250, (8, 16), dtype=torch.long)
    eval_ids = torch.randint(2, 250, (8, 16), dtype=torch.long)
    corpus = {
        "cal_ids": cal_ids,
        "eval_ids": eval_ids,
        "cal_cluster_ids": [f"cal_c_{i // 2}" for i in range(8)],
        "eval_cluster_ids": [f"eval_c_{i // 2}" for i in range(8)],
        "census": {"cal_pad_count": 0, "eval_pad_count": 0, "cluster_overlap": 0},
        "sha256": "0" * 64,
    }

    res = evaluate_part_a_domain_fp32(
        model=model,
        adapter=adapter,
        domain_corpus=corpus,
        layers=layers,
        rot_bank_cpu=rot_bank,
        rot_orth_meta=rot_meta,
        k_rot=k_rot,
        q=0.922,
        batch_size=4,
        n_boot=200,
        seed=42,
        device=torch.device("cpu"),
    )

    assert res["gates"]["all_cells_frac_gate_pass"] is True
    assert res["gates"]["max_abs_frac_diff_all_cells"] < FRAC_DIFF_GATE
    assert res["gates"]["all_identity_gate_pass"] is True
    assert res["gates"]["max_identity_kl"] < IDENTITY_KL_GATE

    for l in layers:
        ld = res["layers_detail"][str(l)]
        assert ld["identity_control"]["gate_pass"] is True
        assert ld["identity_control"]["kl"]["max"] < IDENTITY_KL_GATE
        for mode in ("zero", "cond_mean"):
            md = ld["modes"][mode]
            assert md["max_abs_frac_diff"] < FRAC_DIFF_GATE
            assert len(md["per_block"]["kl_nat"]) == 8
            assert len(md["per_block"]["delta_pct_nll_nat"]) == 8
            assert len(md["per_block"]["cluster_ids"]) == 8
            assert len(md["rot_over_nat_kl"]["values"]) == k_rot
            assert "cluster_bootstrap" in md
            assert "heldout_cal_tau_frac_nat" in md

    global_gates = _build_global_part_a_gate_summary({"base": {"D_pre": res}}, layers=layers)
    assert global_gates["all_pass"] is True
    assert global_gates["n_layer_cells_checked"] == 4  # 1 model * 1 domain * 2 layers * 2 modes
    assert global_gates["n_model_domain_mode_means_checked"] == 2

    # Strict JSON serializability (no NaN / Inf)
    serialized = json.dumps(res, allow_nan=False)
    assert len(serialized) > 100


def test_cluster_bootstrap_handles_mbpp_zero_nll_inversion_cleanly():
    # Simulate MBPP zero-ablation where native NLL *decreases* on most blocks (negative Delta%NLL)
    # and crosses zero across clusters so ratio would explode if unguarded.
    nll_clean = np.full(16, 2.0)
    nll_nat = np.array([1.90, 1.95, 2.05, 1.92] * 4)  # mostly < nll_clean, mean < nll_clean
    nll_rot = np.full(16, 2.40)
    kl_nat = np.full(16, 0.05) + np.linspace(0.0, 0.01, 16)
    kl_rot = np.full(16, 0.15) + np.linspace(0.0, 0.02, 16)
    cids = [f"cluster_{i // 2}" for i in range(16)]

    boot = paired_cluster_bootstrap_metrics(
        kl_nat_per_block=kl_nat,
        kl_rot_per_block=kl_rot,
        nll_clean_per_block=nll_clean,
        nll_nat_per_block=nll_nat,
        nll_rot_per_block=nll_rot,
        cluster_ids=cids,
        n_boot=500,
        seed=7,
    )
    assert boot["n_clusters"] == 8
    assert boot["n_boot_nat_nll_negative"] > 0
    assert boot["delta_pct_nll_nat_ci95"][0] < 0.0
    assert boot["delta_pct_nll_diff_rot_minus_nat_ci95"][0] > 0.0
    # Strict JSON with allow_nan=False must succeed even under NLL sign crossing
    json.dumps(boot, allow_nan=False)


def test_kl_div_from_logits_exact_fp64_100k_vocab_precision():
    """P0-3: Chunked fp64 Bregman KL on V=100,278 + 1e-5 noise stays < 1e-9 (well below 1e-7 gate)."""
    torch.manual_seed(2026)
    vocab = 100_278
    logits_p = torch.randn((2, 4, vocab), dtype=torch.float32) * 3.0
    logits_q = logits_p + 1e-5 * torch.randn((2, 4, vocab), dtype=torch.float32)

    # Multi-chunk path (8 tokens with chunk_tokens=3 -> 3 chunks)
    kl_noisy = kl_div_from_logits_exact_fp64(logits_p, logits_q, chunk_tokens=3)
    assert kl_noisy.dtype == torch.float64
    assert kl_noisy.shape == (2, 4)
    assert float(kl_noisy.min().item()) >= 0.0
    assert float(kl_noisy.max().item()) < 1e-9
    assert float(kl_noisy.mean().item()) < IDENTITY_KL_GATE

    # Exact identity gives exact 0.0
    kl_ident = kl_div_from_logits_exact_fp64(logits_p, logits_p, chunk_tokens=3)
    assert float(kl_ident.max().item()) == 0.0

    # Combined KL + NLL helper matches standalone helpers identically
    targets = torch.randint(0, vocab, (2, 4), dtype=torch.long)
    kl_comb, nll_comb = _kl_and_nll_from_logits_exact_fp64(logits_p, logits_q, targets, chunk_tokens=3)
    nll_ref = nll_from_logits_exact_fp64(logits_q, targets, chunk_tokens=3)
    assert float((kl_comb - kl_noisy).abs().max().item()) < 1e-15
    assert float((nll_comb - nll_ref).abs().max().item()) < 1e-15

    # Exact analytical KL on a 2-class distribution confirms non-vacuity
    zp = torch.tensor([[2.0, 0.0]], dtype=torch.float32)
    zq = torch.tensor([[0.0, 1.0]], dtype=torch.float32)
    kl_2 = float(kl_div_from_logits_exact_fp64(zp, zq).item())
    p0 = math.exp(2.0) / (math.exp(2.0) + 1.0)
    p1 = 1.0 - p0
    q0 = 1.0 / (1.0 + math.exp(1.0))
    q1 = 1.0 - q0
    expected_kl = p0 * math.log(p0 / q0) + p1 * math.log(p1 / q1)
    assert abs(kl_2 - expected_kl) < 1e-12


def test_cluster_bootstrap_zero_clean_nll_gives_zero_not_minus_100():
    """P1: Zero clean NLL with zero ablated NLL must yield 0.0% Delta%NLL (never -100%)."""
    assert _safe_delta_pct_nll(0.0, 0.0) == 0.0

    n = 12
    zeros = np.zeros(n, dtype=np.float64)
    cids = [f"c_{i // 2}" for i in range(n)]
    boot = paired_cluster_bootstrap_metrics(
        kl_nat_per_block=zeros,
        kl_rot_per_block=zeros,
        nll_clean_per_block=zeros,
        nll_nat_per_block=zeros,
        nll_rot_per_block=zeros,
        cluster_ids=cids,
        kl_rot_energy_per_block=zeros,
        nll_rot_energy_per_block=zeros,
        n_boot=500,
        seed=11,
    )
    assert boot["delta_pct_nll_nat_ci95"] == [0.0, 0.0]
    assert boot["delta_pct_nll_rot_ci95"] == [0.0, 0.0]
    assert boot["delta_pct_nll_rot_energy_ci95"] == [0.0, 0.0]
    assert boot["delta_pct_nll_diff_rot_minus_nat_ci95"] == [0.0, 0.0]
    assert boot["n_boot_nat_nll_negative"] == 0
    json.dumps(boot, allow_nan=False)


# ---------------------------------------------------------------------------
# 6. Part B: Arm 0 vs Arm 1 vs Arm 1b Causal Right-Pad Equivalence & 2x2 Masks
# ---------------------------------------------------------------------------

def test_part_b_arm0_arm1_arm1b_causal_equivalence_and_2x2_factorial_masks():
    enforce_pure_fp32_env()
    torch.manual_seed(321)
    model = _TinyCausalOLMo3Model(vocab=256, d_model=16, d_mlp=64, n_layers=2, n_heads=2).eval()
    adapter = MLPAdapter.from_model(model)
    layers = [0, 1]
    k_rot = 3
    rot_bank, _ = _make_rot_bank(layers, d_mlp=64, k_rot=k_rot, seed=42)

    tok = _MockTokenizer(pad_token_id=0, eos_token_id=1)
    # Build variable-length GSM8K-like problems producing ~40% right-padding at seq_len=16.
    # Use distinct per-problem opening tokens so cal thresholds never sit identically on a
    # repeated pos-0 eval activation (which would make B=1 vs B=4 1-ULP rounding flaky).
    cal_items = [
        (f"gsm_cal_{i}", f"Qcal{i}: " + " ".join(f"c{i}_{j}" for j in range(5 + (i % 9))) + f"\nAcal{i}: 12")
        for i in range(12)
    ]
    eval_items = [
        (f"gsm_eval_{i}", f"Qeval{i}: " + " ".join(f"e{i}_{j}" for j in range(5 + (i % 9))) + f"\nAeval{i}: 34")
        for i in range(12)
    ]
    part_b_gsm8k = build_unpacked_rightpad_gsm8k(
        cal_items, eval_items, tok, n_docs=10, seq_len=16, expected_pad_id=0
    )
    assert 0.15 < part_b_gsm8k["census"]["cal_pad_frac"] < 0.70
    assert 0.15 < part_b_gsm8k["census"]["eval_pad_frac"] < 0.70

    res = evaluate_part_b_padding_bridge_fp32(
        model=model,
        adapter=adapter,
        part_b_gsm8k=part_b_gsm8k,
        layers=layers,
        rot_bank_cpu=rot_bank,
        k_rot=k_rot,
        q=0.922,
        batch_size=4,
        n_boot=200,
        seed=42,
        device=torch.device("cpu"),
    )

    # 1. Causal right-pad logit parity in fp32
    lp = res["masking_equivalence"]["logit_parity"]
    assert lp["max_abs_real_logit_diff_arm0_vs_arm1"] < 1e-5
    assert lp["max_abs_real_logit_diff_arm1_vs_arm1b"] < 1e-5
    assert lp["max_abs_real_logit_diff_arm0_vs_arm1b"] < 1e-5
    assert res["masking_equivalence"]["all_equivalence_gates_pass"] is True

    # 2. Arm 0 vs Arm 1 AND Arm 1 vs Arm 1b KL & rot/nat equivalence
    for pair_key in ("arm0_vs_arm1", "arm1_vs_arm1b"):
        for mode in ("zero", "cond_mean"):
            chk = res["masking_equivalence"][pair_key]["by_mode"][mode]
            assert chk["kl_nat_abs_diff"] < 1e-4
            assert chk["rot_over_nat_rel_diff"] < 0.01

    # 3. Complete 2x2 factorial calibration & scoring support counts under BOTH mask=None and mask=True
    fac = res["factorial_2x2"]
    fac_m = res["factorial_2x2_masked"]
    assert fac["attention_mask_used"] is False
    assert fac_m["attention_mask_used"] is True

    expected_cal_real = part_b_gsm8k["census"]["cal_n_real_tokens"]
    expected_cal_all = 10 * 16
    expected_score_real = sum(L - 1 for L in part_b_gsm8k["eval"]["lengths"])
    expected_score_all = 10 * (16 - 1)

    for fac_block, expected_mask_flag in ((fac, False), (fac_m, True)):
        for cell_key in (
            "f_cal_real_score_real",
            "f_cal_all_score_real",
            "f_cal_real_score_all",
            "f_cal_all_score_all",
        ):
            assert fac_block[cell_key]["attention_mask_used"] is expected_mask_flag

        assert fac_block["f_cal_real_score_real"]["n_cal_tokens_per_layer"]["0"] == expected_cal_real
        assert fac_block["f_cal_real_score_all"]["n_cal_tokens_per_layer"]["0"] == expected_cal_real
        assert fac_block["f_cal_all_score_real"]["n_cal_tokens_per_layer"]["0"] == expected_cal_all
        assert fac_block["f_cal_all_score_all"]["n_cal_tokens_per_layer"]["0"] == expected_cal_all

        assert fac_block["f_cal_real_score_real"]["n_scored_tokens_total"] == expected_score_real
        assert fac_block["f_cal_all_score_real"]["n_scored_tokens_total"] == expected_score_real
        assert fac_block["f_cal_real_score_all"]["n_scored_tokens_total"] == expected_score_all
        assert fac_block["f_cal_all_score_all"]["n_scored_tokens_total"] == expected_score_all

    # Masked `f_cal_real_score_real` matches `arm1_rightpad_masked` identically
    assert (
        fac_m["f_cal_real_score_real"]["four_layer_mean"]["zero"]["kl_nat"]
        == res["arms"]["arm1_rightpad_masked"]["four_layer_mean"]["zero"]["kl_nat"]
    )

    # 4. Verify pad calibration and pad scoring actually change the measured KL (both unmasked & masked)
    for fac_block in (fac, fac_m):
        kl_rr = fac_block["f_cal_real_score_real"]["four_layer_mean"]["zero"]["kl_nat"]
        kl_ar = fac_block["f_cal_all_score_real"]["four_layer_mean"]["zero"]["kl_nat"]
        kl_ra = fac_block["f_cal_real_score_all"]["four_layer_mean"]["zero"]["kl_nat"]
        assert abs(kl_ar - kl_rr) > 1e-6, "cal=all should shift per-neuron thresholds relative to cal=real"
        assert abs(kl_ra - kl_rr) > 1e-6, "score=all should differ from score=real when pads are present"

    # 5. Verify 4-layer (multi-layer) simultaneous reproduction arm is populated cleanly
    sim4 = fac["f_cal_all_score_all_4layer_simultaneous"]
    for m in ("zero", "cond_mean", "uncond_mean_v5_diag"):
        assert m in sim4["modes"]
        assert sim4["modes"][m]["kl_nat"] >= 0.0
        assert len(sim4["modes"][m]["rot_over_nat_kl"]["values"]) == k_rot
        assert set(sim4["modes"][m]["per_layer_actual_frac_nat_all"].keys()) == {"0", "1"}

    # 6. Non-vacuity check: verify the tiny causal attention genuinely reacts to attention_mask
    #    when pad tokens precede real tokens (left-padding), whereas right-padding is invariant.
    left_ids = torch.tensor([[0, 0, 0, 10, 20, 30, 40, 50]], dtype=torch.long)
    left_mask = torch.tensor([[0, 0, 0, 1, 1, 1, 1, 1]], dtype=torch.long)
    with torch.inference_mode():
        out_unmasked = model(left_ids, attention_mask=None).logits[:, 3:, :]
        out_masked = model(left_ids, attention_mask=left_mask).logits[:, 3:, :]
    assert float((out_unmasked - out_masked).abs().max().item()) > 1e-3

    # Strict JSON serializability (no NaN / Inf)
    json.dumps(res, allow_nan=False)


def test_per_neuron_v5_thresholds_and_mu_cond_vs_uncond():
    # Asymmetric heavy positive spike on neuron 0 ensures mu_cond != mu_uncond
    z = torch.tensor(
        [
            [-0.1, 0.2],
            [0.0, -0.2],
            [0.1, 0.1],
            [-0.05, -0.1],
            [0.05, 0.0],
            [50.0, 0.3],
        ],
        dtype=torch.float32,
    )
    tau, mu_cond, mu_uncond = calibrate_per_neuron_v5_thresholds_and_mu_cond(z, q=0.85)
    # floor(0.85 * 6) = 5 (strictly interior to [5/6, 1)) -> neuron 0 excludes the 50.0 outlier,
    # so mu_cond[0] == 0.0 while mu_uncond[0] > 8.0
    assert abs(float(tau[0].item()) - 0.1) < 1e-6
    assert abs(float(mu_cond[0].item())) < 1e-6
    assert float(mu_uncond[0].item()) > 8.0


# ---------------------------------------------------------------------------
# 7. Strict Shard `config_hash` Verification & Rejection
# ---------------------------------------------------------------------------

def test_shard_config_hash_embedded_and_mismatch_rejected(tmp_path: Path):
    cfg1 = {"q": 0.922, "k_rot": 3, "seed": 42, "corpus_sha256": {"D_pre": "aaa"}}
    cfg2 = {"q": 0.922, "k_rot": 3, "seed": 42, "corpus_sha256": {"D_pre": "bbb"}}
    h1 = compute_config_hash(cfg1)
    h2 = compute_config_hash(cfg2)

    assert len(h1) == 16 and len(h2) == 16
    assert h1 == compute_config_hash(dict(cfg1))
    assert h1 != h2

    sp = tmp_path / shard_filename("e2_partA_base_D_pre", h1)
    assert h1 in sp.name
    save_shard_with_hash(sp, {"result": {"ok": True}}, expected_hash=h1)

    loaded = load_verified_shard(sp, expected_hash=h1)
    assert loaded is not None
    assert loaded["config_hash"] == h1
    assert loaded["result"]["ok"] is True

    # Loading with a different expected_hash MUST fail loudly
    with pytest.raises(ValueError, match="config_hash mismatch"):
        load_verified_shard(sp, expected_hash=h2)

    # Tampering with the shard's embedded config_hash on disk MUST also fail loudly
    raw = json.loads(sp.read_text(encoding="utf-8"))
    raw["config_hash"] = "deadbeef00000000"
    sp.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="config_hash mismatch"):
        load_verified_shard(sp, expected_hash=h1)


# ---------------------------------------------------------------------------
# 8. Pinned Commit SHA Loading & Isolated Model Release (Zero Reference Leak)
# ---------------------------------------------------------------------------

def test_select_pinned_revision_and_single_model_eval_releases_model_ref(tmp_path: Path, monkeypatch):
    resolved_sha = "1234567890abcdef1234567890abcdef12345678"
    assert select_pinned_revision("main", resolved_sha) == resolved_sha
    assert select_pinned_revision("main", "unresolved") == "main"
    assert select_pinned_revision("main", None) == "main"
    assert select_pinned_revision("main", "   ") == "main"

    loaded_calls = []
    model_refs = []

    def _fake_load(repo_id: str, revision: str, device: torch.device):
        loaded_calls.append((repo_id, revision))
        torch.manual_seed(7)
        m = _TinyCausalOLMo3Model(vocab=64, d_model=8, d_mlp=32, n_layers=1, n_heads=2).eval()
        model_refs.append(weakref.ref(m))
        return m

    monkeypatch.setattr(e2_mod, "load_model_pure_fp32", _fake_load)

    layers = [0]
    k_rot = 2
    rot_bank = {}
    rot_meta = {}

    def _ensure_rot_bank(d_mlp: int) -> None:
        if rot_bank:
            return
        rb, rm = _make_rot_bank(layers, d_mlp=d_mlp, k_rot=k_rot, seed=42)
        rot_bank.update(rb)
        rot_meta.update(rm)

    corpora = {
        "part_a": {
            "D_pre": {
                "cal_ids": torch.randint(2, 60, (4, 8), dtype=torch.long),
                "eval_ids": torch.randint(2, 60, (4, 8), dtype=torch.long),
                "cal_cluster_ids": ["cal_0", "cal_0", "cal_1", "cal_1"],
                "eval_cluster_ids": ["ev_0", "ev_0", "ev_1", "ev_1"],
                "census": {"cal_pad_count": 0, "eval_pad_count": 0, "cluster_overlap": 0},
                "sha256": "a" * 64,
            }
        }
    }
    shards_dir = tmp_path / "shards_e2"
    shards_dir.mkdir(parents=True, exist_ok=True)
    cfg_hash = "0123456789abcdef"

    part_a_out, part_b_out = _evaluate_single_model_e2(
        mk="base",
        spec={"repo_id": "allenai/Olmo-3-1025-7B", "revision": "main", "label": "Test"},
        prov={
            "repo_id": "allenai/Olmo-3-1025-7B",
            "revision": "main",
            "resolved_commit_sha": resolved_sha,
            "pinned_revision": resolved_sha,
            "native_hf_dtype": "bfloat16",
        },
        missing_domains=["D_pre"],
        need_part_b=False,
        part_b_shard_path=shards_dir / shard_filename("e2_partB_base", cfg_hash),
        shards_dir=shards_dir,
        config_hash=cfg_hash,
        corpora=corpora,
        layers=layers,
        rot_bank_cpu=rot_bank,
        rot_orth_meta=rot_meta,
        ensure_rot_bank=_ensure_rot_bank,
        k_rot=k_rot,
        q=0.922,
        batch_size=2,
        n_boot=50,
        seed=42,
        device=torch.device("cpu"),
    )

    assert part_b_out is None
    assert "D_pre" in part_a_out
    # Must have loaded weights using the immutable resolved SHA, NOT mutable "main"!
    assert loaded_calls == [("allenai/Olmo-3-1025-7B", resolved_sha)]
    # Helper must have dropped ALL strong references to `model` before returning!
    assert len(model_refs) == 1 and model_refs[0]() is None

    # Saved shard must record the pinned loaded_revision
    sp = shards_dir / shard_filename("e2_partA_base_D_pre", cfg_hash)
    shard_data = load_verified_shard(sp, expected_hash=cfg_hash)
    assert shard_data is not None
    assert shard_data["model_provenance"]["loaded_revision"] == resolved_sha
