"""Pure-CPU unit tests for V5.2 E1 (Hardened Pure-fp32 Single-Layer Law 1 + Energy-Matched Control + Pythia)."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Optional
import gc
import sys
import weakref

import huggingface_hub
import numpy as np
import pytest
import torch
import torch.nn as nn

from studies.clean_neuron_evolution.lib.mlp_adapter import MLPAdapter
from studies.clean_neuron_evolution.lib.stats import atomic_write_json
from studies.clean_neuron_evolution.v5_physics import v5_2_e1_law1_hardened as e1_mod
from studies.clean_neuron_evolution.v5_physics.v5_2_e1_law1_hardened import (
    DEFAULT_K_ROTATIONS,
    DEFAULT_N_BOOT,
    DEFAULT_N_CAL,
    DEFAULT_N_EVAL,
    DEFAULT_Q,
    DEFAULT_SEQ_LEN,
    E1_MODEL_SPECS,
    EXACT_FRAC_DIFF_GATE,
    FINAL_DIAG_CHECKPOINTS,
    ORTHO_FP32_GATE,
    ORTHO_FP64_GATE,
    _run_and_release_checkpoint_e1,
    article_cluster_paired_bootstrap,
    build_disjoint_wikitext_splits_from_lines,
    build_energy_matched_mask,
    build_exact_rank_mask,
    build_shard_config,
    build_shard_filename,
    compute_cond_bulk_mean_fp32,
    compute_config_hash,
    derive_rotation_seed,
    evaluate_checkpoint_e1,
    generate_haar_orthogonal_fp64_to_fp32,
    is_top_level_wikitext_heading,
    kl_div_from_logits_exact_fp64,
    load_and_verify_shard,
    parse_args,
    parse_wikitext_articles,
    resolve_hf_commit_sha,
    run_e1_suite,
)
from studies.clean_neuron_evolution.v5_physics.v5_2_e2_domain_and_padding_bridge import (
    compute_rotated_eval_specs as e2_compute_rotated_eval_specs,
)


# ---------------------------------------------------------------------------
# Minimal Toy Models & Tokenizer (SwiGLU OLMo + Biased-GELU GPT-NeoX/Pythia)
# ---------------------------------------------------------------------------

class _TinyRMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * rms * self.weight


class _TinySwiGLUMLP(nn.Module):
    def __init__(self, d_model: int, d_mlp: int):
        super().__init__()
        self.gate_proj = nn.Linear(d_model, d_mlp, bias=False)
        self.up_proj = nn.Linear(d_model, d_mlp, bias=False)
        self.down_proj = nn.Linear(d_mlp, d_model, bias=False)
        self.act_fn = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class _TinyOLMoSwiGLULayer(nn.Module):
    def __init__(self, d_model: int, d_mlp: int):
        super().__init__()
        self.mlp = _TinySwiGLUMLP(d_model, d_mlp)
        self.post_feedforward_layernorm = _TinyRMSNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.post_feedforward_layernorm(self.mlp(x))


class _MockSwiGLUModel(nn.Module):
    def __init__(self, vocab: int = 64, d_model: int = 24, d_mlp: int = 64, n_layers: int = 2):
        super().__init__()
        self.config = SimpleNamespace(model_type="olmo3", vocab_size=vocab)
        self.embed = nn.Embedding(vocab, d_model)
        self.model = SimpleNamespace(
            layers=nn.ModuleList([_TinyOLMoSwiGLULayer(d_model, d_mlp) for _ in range(n_layers)])
        )
        self.layers = self.model.layers
        self.lm_head = nn.Linear(d_model, vocab, bias=False)

    def forward(self, input_ids: torch.Tensor):
        h = self.embed(input_ids)
        for layer in self.layers:
            h = layer(h)
        return SimpleNamespace(logits=self.lm_head(h))


class _TinyBiasedGELUMLP(nn.Module):
    def __init__(self, d_model: int, d_mlp: int):
        super().__init__()
        self.dense_h_to_4h = nn.Linear(d_model, d_mlp, bias=True)
        self.dense_4h_to_h = nn.Linear(d_mlp, d_model, bias=True)
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dense_4h_to_h(self.act(self.dense_h_to_4h(x)))


class _TinyGPTNeoXLayer(nn.Module):
    def __init__(self, d_model: int, d_mlp: int):
        super().__init__()
        self.post_attention_layernorm = nn.LayerNorm(d_model)
        self.mlp = _TinyBiasedGELUMLP(d_model, d_mlp)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.mlp(self.post_attention_layernorm(x))


class _MockBiasedGELUModel(nn.Module):
    def __init__(self, vocab: int = 64, d_model: int = 24, d_mlp: int = 64, n_layers: int = 2):
        super().__init__()
        self.config = SimpleNamespace(model_type="gpt_neox", vocab_size=vocab)
        self.embed = nn.Embedding(vocab, d_model)
        self.gpt_neox = SimpleNamespace(
            layers=nn.ModuleList([_TinyGPTNeoXLayer(d_model, d_mlp) for _ in range(n_layers)])
        )
        self.layers = self.gpt_neox.layers
        self.embed_out = nn.Linear(d_model, vocab, bias=False)

        # Ensure large non-zero dense_4h_to_h bias so bias preservation is directly tested
        with torch.no_grad():
            for lyr in self.layers:
                lyr.mlp.dense_4h_to_h.bias.copy_(torch.randn(d_model) * 2.0)

    def forward(self, input_ids: torch.Tensor):
        h = self.embed(input_ids)
        for layer in self.layers:
            h = layer(h)
        return SimpleNamespace(logits=self.embed_out(h))


class _WordTokenizer:
    """Deterministic word-level mock tokenizer for WikiText article-split tests."""

    def __init__(self, pad_token_id: Optional[int] = 999, eos_token_id: Optional[int] = 1):
        self.pad_token_id = pad_token_id
        self.eos_token_id = eos_token_id
        self._vocab: Dict[str, int] = {}
        self._next_id = 10

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        ids: List[int] = []
        for tok in text.split():
            if tok == "<PAD>" and self.pad_token_id is not None:
                ids.append(self.pad_token_id)
                continue
            if tok not in self._vocab:
                while self._next_id in (self.pad_token_id, self.eos_token_id):
                    self._next_id += 1
                self._vocab[tok] = self._next_id
                self._next_id += 1
            ids.append(self._vocab[tok])
        return ids


# ---------------------------------------------------------------------------
# 1. Model Specs & CLI Defaults
# ---------------------------------------------------------------------------

def test_e1_model_specs_and_cli_defaults():
    assert set(E1_MODEL_SPECS.keys()) == {"olmo3-7b", "olmo2-1b", "pythia-160m", "pythia-6.9b"}
    assert E1_MODEL_SPECS["olmo3-7b"]["model_id"] == "allenai/Olmo-3-1025-7B"
    assert E1_MODEL_SPECS["olmo3-7b"]["layers"] == [4, 12, 20, 28]
    assert E1_MODEL_SPECS["olmo3-7b"]["checkpoints"] == [
        "stage1-step0",
        "stage1-step4000",
        "stage1-step28000",
        "stage1-step1413814",
    ]
    assert E1_MODEL_SPECS["olmo2-1b"]["model_id"] == "allenai/OLMo-2-0425-1B"
    assert E1_MODEL_SPECS["olmo2-1b"]["layers"] == [3, 7, 11, 14]
    assert E1_MODEL_SPECS["olmo2-1b"]["checkpoints"] == [
        "stage1-step0-tokens0B",
        "stage1-step10000-tokens21B",
        "main",
    ]
    assert E1_MODEL_SPECS["pythia-160m"]["model_id"] == "EleutherAI/pythia-160m"
    assert E1_MODEL_SPECS["pythia-160m"]["layers"] == [2, 5, 8, 10]
    assert E1_MODEL_SPECS["pythia-160m"]["checkpoints"] == [
        "step0",
        "step512",
        "step2000",
        "step7000",
        "step143000",
    ]
    assert E1_MODEL_SPECS["pythia-6.9b"]["model_id"] == "EleutherAI/pythia-6.9b"
    assert E1_MODEL_SPECS["pythia-6.9b"]["layers"] == [4, 12, 20, 28]
    assert E1_MODEL_SPECS["pythia-6.9b"]["checkpoints"] == [
        "step0",
        "step512",
        "step2000",
        "step7000",
        "step143000",
    ]
    total_ckpts = sum(len(v["checkpoints"]) for v in E1_MODEL_SPECS.values())
    assert total_ckpts == 17
    assert FINAL_DIAG_CHECKPOINTS == {("olmo3-7b", "stage1-step1413814"), ("pythia-6.9b", "step143000")}

    args_default = parse_args([])
    assert args_default.models == ["olmo3-7b", "olmo2-1b", "pythia-160m", "pythia-6.9b"]
    assert args_default.evict_cache is True
    assert args_default.smoke is False
    assert args_default.q == DEFAULT_Q

    args_custom = parse_args(["--models", "pythia-160m", "olmo2-1b", "--smoke", "--no-evict_cache"])
    assert args_custom.models == ["pythia-160m", "olmo2-1b"]
    assert args_custom.smoke is True
    assert args_custom.evict_cache is False


# ---------------------------------------------------------------------------
# 2. Article-Grouped Disjoint WikiText Split (Zero Leakage & Zero Padding)
# ---------------------------------------------------------------------------

def test_wikitext_heading_regex_and_article_splitting_zero_leakage():
    assert is_top_level_wikitext_heading(" = Robert Boulter = \n") is True
    assert is_top_level_wikitext_heading("= A =") is True
    assert is_top_level_wikitext_heading(" = = Career = = \n") is False
    assert is_top_level_wikitext_heading(" = = = 2006–2007 = = = \n") is False
    assert is_top_level_wikitext_heading("= =") is False
    assert is_top_level_wikitext_heading("Ordinary body text") is False
    assert is_top_level_wikitext_heading("") is False

    # Construct 12 complete Wikipedia articles with subheadings & unique article-tagged words
    lines: List[str] = ["", "   \n"]
    for a_idx in range(12):
        lines.append(f" = Article {a_idx} = \n")
        body1 = " ".join(f"art{a_idx}_w{k}" for k in range(35))
        lines.append(body1 + " <PAD> \n")
        lines.append(f" = = Section {a_idx} = = \n")
        body2 = " ".join(f"art{a_idx}_s{k}" for k in range(35))
        lines.append(body2 + "\n")
        lines.append(f" = = = Subsection {a_idx} = = = \n")
        body3 = " ".join(f"art{a_idx}_sub{k}" for k in range(35))
        lines.append(body3 + "\n")

    articles = parse_wikitext_articles(lines)
    assert len(articles) == 12
    assert all("Section" in a["text"] and "Subsection" in a["text"] for a in articles)

    # Test with OLMo-like tokenizer (distinct pad_id & eos_id), Pythia-like (pad_id=None), and aliased pad==eos
    for pad_id, eos_id in [(999, 1), (None, 0), (0, 0)]:
        tok = _WordTokenizer(pad_token_id=pad_id, eos_token_id=eos_id)
        splits = build_disjoint_wikitext_splits_from_lines(
            lines=lines,
            tokenizer=tok,
            n_cal=12,
            n_eval=12,
            seq_len=32,
            seed=42,
        )
        cal_ids = splits["cal_ids"]
        eval_ids = splits["eval_ids"]
        meta = splits["meta"]

        assert cal_ids.shape == (12, 32)
        assert eval_ids.shape == (12, 32)
        assert meta["n_total_articles"] == 12
        assert meta["article_overlap"] == 0
        assert len(set(splits["cal_article_ids"]) & set(splits["eval_article_ids"])) == 0
        # Round-robin ensures all 6 articles in each half contribute blocks
        assert meta["n_unique_cal_articles"] == 6
        assert meta["n_unique_eval_articles"] == 6
        assert meta["cal_pad_count"] == 0
        assert meta["eval_pad_count"] == 0
        if pad_id is not None:
            assert int((cal_ids == pad_id).sum().item()) == 0
            assert int((eval_ids == pad_id).sum().item()) == 0
        assert len(meta["cal_ids_sha256"]) == 64
        assert len(meta["eval_ids_sha256"]) == 64
        assert meta["cal_ids_sha256"] != meta["eval_ids_sha256"]

        # Verify zero token-level content leakage for article-specific tokens
        cal_tokens = set(cal_ids.reshape(-1).tolist())
        eval_tokens = set(eval_ids.reshape(-1).tolist())
        # Shared tokens can only be heading punctuation ("=", "Article", "Section", "Subsection") or eos_id
        for a_idx in range(12):
            marker_id = tok._vocab[f"art{a_idx}_w0"]
            assert not (marker_id in cal_tokens and marker_id in eval_tokens), (
                f"Article {a_idx} content leaked across cal and eval!"
            )

    # Determinism check
    tok_a = _WordTokenizer(pad_token_id=999, eos_token_id=1)
    tok_b = _WordTokenizer(pad_token_id=999, eos_token_id=1)
    s1 = build_disjoint_wikitext_splits_from_lines(lines, tok_a, n_cal=12, n_eval=12, seq_len=32, seed=42)
    s2 = build_disjoint_wikitext_splits_from_lines(lines, tok_b, n_cal=12, n_eval=12, seq_len=32, seed=42)
    assert s1["meta"]["cal_ids_sha256"] == s2["meta"]["cal_ids_sha256"]
    assert s1["meta"]["eval_ids_sha256"] == s2["meta"]["eval_ids_sha256"]


# ---------------------------------------------------------------------------
# 3. fp64 Haar QR Orthogonality (Mezzadri 2007)
# ---------------------------------------------------------------------------

def test_haar_qr_fp64_orthogonality_and_determinism():
    device = torch.device("cpu")
    s0 = derive_rotation_seed("olmo3-7b", layer=4, rot_k=0, seed=42)
    s1 = derive_rotation_seed("olmo3-7b", layer=4, rot_k=1, seed=42)
    assert s0 != s1

    R0, err64, err32 = generate_haar_orthogonal_fp64_to_fp32(d=128, rot_seed=s0, device=device)
    assert R0.dtype == torch.float32
    assert R0.shape == (128, 128)
    assert err64 < ORTHO_FP64_GATE
    assert err32 < ORTHO_FP32_GATE

    # Check both R^T R and R R^T directly
    eye = torch.eye(128, dtype=torch.float32)
    assert float(torch.linalg.norm(R0.t() @ R0 - eye).item()) / np.sqrt(128) < ORTHO_FP32_GATE
    assert float(torch.linalg.norm(R0 @ R0.t() - eye).item()) / np.sqrt(128) < ORTHO_FP32_GATE

    # Deterministic repeat + distinct across rot_k
    R0_rep, _, _ = generate_haar_orthogonal_fp64_to_fp32(d=128, rot_seed=s0, device=device)
    assert torch.equal(R0, R0_rep)
    R1, _, _ = generate_haar_orthogonal_fp64_to_fp32(d=128, rot_seed=s1, device=device)
    assert float(torch.linalg.norm(R0 - R1).item()) > 1.0

    # Haar O(d) sanity: determinants across 32 draws must be ±1 and include both signs
    dets = []
    for k in range(32):
        Rk, e64, _ = generate_haar_orthogonal_fp64_to_fp32(
            d=16, rot_seed=derive_rotation_seed("pythia-160m", 2, k, 99), device=device
        )
        assert e64 < 1e-12
        det = float(torch.linalg.det(Rk.to(torch.float64)).item())
        assert abs(abs(det) - 1.0) < 1e-4
        dets.append(det)
    assert any(d > 0 for d in dets) and any(d < 0 for d in dets)


# ---------------------------------------------------------------------------
# 4. Exact-Rank Masking & Deterministic Tie Handling + Empty-Bulk Fallback
# ---------------------------------------------------------------------------

def test_exact_rank_mask_tie_handling_and_empty_bulk_fallback():
    torch.manual_seed(0)

    # Case A: Continuous tensor
    x = torch.randn(16, 32, 64, dtype=torch.float32).abs()
    mask, tau, frac, ties = build_exact_rank_mask(x, q=0.922, tie_seed=123)
    expected_k = int(round(0.922 * x.numel()))
    assert int(mask.sum().item()) == expected_k
    assert abs(frac - expected_k / x.numel()) < 1e-12
    assert float(x[mask].max().item()) <= tau + 1e-7
    assert float(x[~mask].min().item()) >= tau - 1e-7

    # Case B: Massive ties at 0.0 (96% zeros -> threshold tau == 0.0 with huge boundary tie group)
    x_zeros = torch.zeros(16, 32, 64, dtype=torch.float32)
    x_zeros[:, :, :2] = torch.rand(16, 32, 2) + 1.0  # ~3.1% non-zero
    m_z1, tau_z, frac_z, ties_z = build_exact_rank_mask(x_zeros, q=0.922, tie_seed=77)
    m_z2, _, _, _ = build_exact_rank_mask(x_zeros, q=0.922, tie_seed=77)
    assert tau_z == 0.0
    assert ties_z > 1000
    assert int(m_z1.sum().item()) == int(round(0.922 * x_zeros.numel()))
    assert torch.equal(m_z1, m_z2)
    # Uniform tie-breaking ensures no sequence is starved or monopolized
    per_seq_fracs = m_z1.to(torch.float32).mean(dim=(1, 2))
    assert float(per_seq_fracs.min().item()) > 0.85
    assert float(per_seq_fracs.max().item()) < 0.98

    # Case C: All-constant tensor (100% ties)
    x_const = torch.full((8, 16, 32), 2.5, dtype=torch.float32)
    m_c, tau_c, frac_c, ties_c = build_exact_rank_mask(x_const, q=0.922, tie_seed=5)
    assert tau_c == 2.5
    assert ties_c == x_const.numel()
    assert int(m_c.sum().item()) == int(round(0.922 * x_const.numel()))

    # Case D: Conditional bulk mean empty-bulk fallback strictly 0.0
    act = torch.tensor([[5.0, -3.0, 2.0], [7.0, 1.0, 4.0]], dtype=torch.float32)
    # Neuron 0 has 0 masked elements, neuron 1 has 2 masked elements, neuron 2 has 1 masked element
    m_bulk = torch.tensor([[False, True, True], [False, True, False]], dtype=torch.bool)
    mu, n_empty = compute_cond_bulk_mean_fp32(act, m_bulk)
    assert n_empty == 1
    assert float(mu[0].item()) == 0.0
    assert abs(float(mu[1].item()) - (-1.0)) < 1e-6
    assert abs(float(mu[2].item()) - 2.0) < 1e-6


# ---------------------------------------------------------------------------
# 5. Energy-Matched Rotated Threshold Exactness
# ---------------------------------------------------------------------------

def test_energy_matched_rotated_mask_exactness():
    torch.manual_seed(11)
    # Heavy-tailed native activations vs Gaussian-like rotated activations
    z = torch.randn(16, 32, 64, dtype=torch.float32)
    e_zero = z.pow(2)
    total_e = float(e_zero.to(torch.float64).sum().item())
    target_e = 0.25 * total_e

    mask, k_e, frac_e, ach_e, rel_err = build_energy_matched_mask(e_zero, target_energy=target_e, tie_seed=19)
    assert int(mask.sum().item()) == k_e
    assert abs(frac_e - k_e / e_zero.numel()) < 1e-12
    assert rel_err < 1e-3
    # Verify achieved_energy matches exact fp64 sum of masked elements
    direct_sum = float(e_zero[mask].to(torch.float64).sum().item())
    assert abs(ach_e - direct_sum) / max(direct_sum, 1e-12) < 1e-12
    # Verify global optimality of prefix k_e against k_e - 1 and k_e + 1
    e_sorted = torch.msort(e_zero.reshape(-1)).to(torch.float64)
    cs = torch.cumsum(e_sorted, dim=0)
    err_k = abs(float(cs[k_e - 1].item()) - target_e)
    err_prev = abs(float(cs[k_e - 2].item()) - target_e)
    err_next = abs(float(cs[k_e].item()) - target_e)
    assert err_k <= err_prev + 1e-12
    assert err_k <= err_next + 1e-12

    # Centered cond_mean energies with ties at boundary
    e_ties = torch.tensor([0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 5.0, 10.0], dtype=torch.float32)
    m_t, k_t, _, ach_t, rel_t = build_energy_matched_mask(e_ties, target_energy=2.0, tie_seed=3)
    # 0 + 0 + 1 + 1 = 2.0 exactly -> k_t == 4
    assert k_t == 4
    assert abs(ach_t - 2.0) < 1e-12
    assert rel_t < 1e-12
    assert int(m_t.sum().item()) == 4

    # Edge case: target_energy == 0.0
    m0, k0, f0, a0, r0 = build_energy_matched_mask(e_zero, target_energy=0.0, tie_seed=1)
    assert k0 == 0 and f0 == 0.0 and a0 == 0.0 and r0 == 0.0 and int(m0.sum().item()) == 0


# ---------------------------------------------------------------------------
# 6. End-to-End Evaluation on SwiGLU & Biased-GELU Toy Models (Identity < 1e-10)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("arch_kind", ["swiglu", "biased_gelu"])
def test_evaluate_checkpoint_e1_identity_control_and_metrics(arch_kind: str):
    torch.manual_seed(2026)
    if arch_kind == "swiglu":
        model = _MockSwiGLUModel(vocab=64, d_model=24, d_mlp=64, n_layers=2)
    else:
        model = _MockBiasedGELUModel(vocab=64, d_model=24, d_mlp=64, n_layers=2)
    model.eval()
    adapter = MLPAdapter.from_model(model)

    cal_ids = torch.randint(0, 64, (10, 24), dtype=torch.long)
    eval_ids = torch.randint(0, 64, (10, 24), dtype=torch.long)
    eval_art_ids = [0, 0, 1, 1, 2, 2, 3, 3, 4, 4]

    res = evaluate_checkpoint_e1(
        adapter=adapter,
        cal_ids=cal_ids,
        eval_ids=eval_ids,
        eval_article_ids=eval_art_ids,
        layers=[0, 1],
        model_key=f"toy-{arch_kind}",
        q=DEFAULT_Q,
        k_rotations=3,
        batch_size=4,  # Non-multiple of 10 to verify exact batching
        seed=42,
        device=torch.device("cpu"),
        compute_token_norm_diag=True,
        identity_kl_gate=1e-10,
    )

    assert res["loaded_param_dtypes"] == ["torch.float32"]
    assert res["eval_article_ids"] == eval_art_ids
    assert res["pooled_token_norm_spearman_diag"] is not None
    assert np.isfinite(res["pooled_token_norm_spearman_diag"]["spearman_r"])

    for lyr in (0, 1):
        ld = res["layers"][str(lyr)]
        assert len(ld["nat_zero"]["kl_per_seq"]) == 10
        assert len(ld["nat_cond_mean"]["kl_per_seq"]) == 10
        assert abs(ld["nat_zero"]["actual_frac"] - DEFAULT_Q) < 1e-3
        assert ld["rho_mean_nat"]["rho_mean"] >= 0.0
        assert ld["token_norm_spearman_diag"] is not None
        assert "cal_tau_eval_frac_nat" in ld["cal_tau_diag"]
        assert len(ld["rotations"]) == 3

        for rk in ld["rotations"]:
            # Strict identity control gate < 1e-10 on toy models
            assert rk["identity_control"]["kl_identity_control"] < 1e-10
            assert rk["identity_control"]["ortho_err_fp64"] < ORTHO_FP64_GATE
            assert rk["identity_control"]["ortho_err_fp32"] < ORTHO_FP32_GATE
            # Exact rank-matched mask parity
            assert abs(rk["frac_diff_zero"]) < 1e-5
            assert abs(rk["frac_diff_cond_mean"]) < 1e-5
            assert abs(rk["frac_diff_zero"]) < EXACT_FRAC_DIFF_GATE
            # Energy-matched rotated controls
            em_z = rk["rot_energy_matched_zero"]
            em_c = rk["rot_energy_matched_cond_mean"]
            assert len(em_z["kl_per_seq"]) == 10
            assert len(em_c["kl_per_seq"]) == 10
            assert em_z["energy_rel_err"] < 1e-2
            assert em_c["energy_rel_err"] < 1e-2
            assert em_z["kl_rot_energy_matched"] > 0.0
            assert em_c["kl_rot_energy_matched"] > 0.0
            assert em_z["rot_over_nat_energy_matched"] > 0.0
            assert em_c["rot_over_nat_energy_matched"] > 0.0
            # Exact F1 ratios
            assert rk["F1_global_removed_energy_zero"] > 0.0
            assert rk["F1_global_removed_energy_cond"] > 0.0
            assert rk["F1_per_neuron"] > 0.0

    cm = res["checkpoint_mean"]
    assert cm["gates"]["max_identity_kl"] < 1e-10
    assert cm["gates"]["frac_diff_gate_pass"] is True
    assert cm["gates"]["identity_kl_gate_pass"] is True
    assert cm["mean_rot_over_nat_zero"]["sd"] >= 0.0
    assert cm["mean_rot_over_nat_zero"]["min"] <= cm["mean_rot_over_nat_zero"]["mean"] <= cm["mean_rot_over_nat_zero"]["max"]


def test_biased_gelu_preserves_dense_4h_to_h_bias_natively_and_rejects_bf16():
    torch.manual_seed(99)
    model = _MockBiasedGELUModel(vocab=32, d_model=16, d_mlp=32, n_layers=1)
    model.eval()
    adapter = MLPAdapter.from_model(model)

    x = torch.randint(0, 32, (2, 8), dtype=torch.long)
    # Hook pre-input of dense_4h_to_h with all zeros -> output MUST equal dense_4h_to_h.bias!
    mlp_outs: List[torch.Tensor] = []

    def _zero_pre(_mod, args):
        return (torch.zeros_like(args[0]),) + args[1:]

    def _cap_out(_mod, _inp, out):
        mlp_outs.append(out.detach().clone())

    down_mod = adapter._down_proj_module(0)
    h1 = down_mod.register_forward_pre_hook(_zero_pre)
    h2 = down_mod.register_forward_hook(_cap_out)
    try:
        model(input_ids=x)
    finally:
        h1.remove()
        h2.remove()

    expected_bias = model.layers[0].mlp.dense_4h_to_h.bias.detach().view(1, 1, -1).expand_as(mlp_outs[0])
    assert torch.allclose(mlp_outs[0], expected_bias, atol=1e-6)
    assert float(expected_bias.abs().max().item()) > 0.5

    # Pure fp32 gate MUST reject bf16 model
    model_bf16 = _MockSwiGLUModel(vocab=32, d_model=16, d_mlp=32, n_layers=1).to(dtype=torch.bfloat16)
    adapter_bf16 = MLPAdapter.from_model(model_bf16)
    with pytest.raises(AssertionError, match="Pure fp32 gate failed"):
        evaluate_checkpoint_e1(
            adapter=adapter_bf16,
            cal_ids=x,
            eval_ids=x,
            eval_article_ids=[0, 1],
            layers=[0],
            model_key="bad-bf16",
            k_rotations=1,
            batch_size=2,
            device=torch.device("cpu"),
        )


def test_kl_exact_fp64_eliminates_cancellation_floor():
    torch.manual_seed(7)
    z1 = torch.randn(2, 8, 20000, dtype=torch.float32) * 2.5
    z2 = z1 + 1e-6 * torch.randn_like(z1)
    kl_same = kl_div_from_logits_exact_fp64(z1, z1)
    assert float(kl_same.max().item()) == 0.0
    kl_tiny = kl_div_from_logits_exact_fp64(z1, z2)
    assert float(kl_tiny.min().item()) > 0.0
    assert float(kl_tiny.max().item()) < 1e-10


# ---------------------------------------------------------------------------
# 7. Article-Cluster Paired Bootstrap with Peak Reselection
# ---------------------------------------------------------------------------

def _make_synthetic_shard(
    eval_article_ids: List[int],
    nat_kl_per_seq: List[float],
    rot_kl_per_seq: List[float],
    nll_per_seq: Optional[List[float]] = None,
) -> Dict[str, object]:
    n = len(eval_article_ids)
    nll = nll_per_seq if nll_per_seq is not None else [2.5] * n
    return {
        "eval_article_ids": list(eval_article_ids),
        "checkpoint_mean": {"baseline_nll_per_seq": list(nll)},
        "layers": {
            "0": {
                "nat_zero": {"kl_per_seq": list(nat_kl_per_seq)},
                "nat_cond_mean": {"kl_per_seq": list(nat_kl_per_seq)},
                "rotations": [
                    {
                        "rot_zero": {"kl_per_seq": list(rot_kl_per_seq)},
                        "rot_cond_mean": {"kl_per_seq": list(rot_kl_per_seq)},
                        "rot_energy_matched_zero": {"kl_per_seq": list(rot_kl_per_seq)},
                        "rot_energy_matched_cond_mean": {"kl_per_seq": list(rot_kl_per_seq)},
                    }
                ],
            }
        },
    }


def test_article_cluster_bootstrap_exact_match_and_peak_reselection():
    # Part A: Verify exact match against explicit brute-force cluster resampling on unequal cluster sizes
    art_ids = [10, 10, 10, 20, 30, 30, 40, 50, 50, 50]  # 5 clusters with sizes [3, 1, 2, 1, 3]
    ckpts = ["step0", "mid", "final"]
    shards = {
        "step0": _make_synthetic_shard(art_ids, [1.0] * 10, [2.0, 2.2, 1.8, 2.5, 1.9, 2.1, 2.0, 2.3, 1.7, 2.0]),
        "mid": _make_synthetic_shard(art_ids, [1.0] * 10, [9.5, 10.5, 10.0, 11.0, 9.0, 10.2, 9.8, 10.4, 9.6, 10.0]),
        "final": _make_synthetic_shard(art_ids, [1.0] * 10, [3.0, 3.1, 2.9, 3.2, 2.8, 3.0, 3.1, 2.9, 3.0, 3.0]),
    }

    boot_res = article_cluster_paired_bootstrap(
        checkpoints=ckpts,
        eval_article_ids=art_ids,
        ckpt_shards=shards,
        n_boot=2000,
        alpha=0.05,
        seed=123,
    )
    zero_ron = boot_res["families"]["zero"]["mean_rot_over_nat"]
    assert zero_ron["observed_peak_ckpt"] == "mid"
    assert zero_ron["peak_ckpt_boot_freq"]["mid"] == 1.0
    assert zero_ron["reselected_peak_over_step0"]["ci_low"] > 4.0
    assert zero_ron["reselected_peak_over_final"]["ci_low"] > 2.8

    # Brute-force reference using identical RNG multinomial draw
    rng = np.random.default_rng(123)
    uniq = np.unique(art_ids)
    W = rng.multinomial(len(uniq), np.full(len(uniq), 1.0 / len(uniq)), size=2000)
    bf_peak_over_final = []
    for b in range(2000):
        vals_c = []
        for ckpt in ckpts:
            rot_v = np.asarray(shards[ckpt]["layers"]["0"]["rotations"][0]["rot_zero"]["kl_per_seq"])
            nat_v = np.asarray(shards[ckpt]["layers"]["0"]["nat_zero"]["kl_per_seq"])
            num = 0.0
            den = 0.0
            for g_i, u in enumerate(uniq):
                idx = np.where(np.asarray(art_ids) == u)[0]
                num += W[b, g_i] * float(rot_v[idx].sum())
                den += W[b, g_i] * float(nat_v[idx].sum())
            vals_c.append(num / den)
        bf_peak_over_final.append(max(vals_c) / vals_c[-1])
    bf_arr = np.asarray(bf_peak_over_final)
    assert abs(zero_ron["reselected_peak_over_final"]["boot_mean"] - float(np.mean(bf_arr))) < 1e-12
    assert abs(zero_ron["reselected_peak_over_final"]["ci_low"] - float(np.quantile(bf_arr, 0.025))) < 1e-12
    assert abs(zero_ron["reselected_peak_over_final"]["ci_high"] - float(np.quantile(bf_arr, 0.975))) < 1e-12

    # Part B: Competing peaks across articles -> peak MUST be reselected inside every bootstrap draw!
    art_ids_20 = list(range(20))
    # ckpt_a is higher on articles 0..9, ckpt_b is slightly higher on articles 10..19 (almost tied!)
    rot_a = [8.0] * 10 + [4.0] * 10
    rot_b = [4.0] * 10 + [8.1] * 10
    rot_s0 = [3.0] * 20
    rot_fin = [3.0] * 20
    shards_comp = {
        "step0": _make_synthetic_shard(art_ids_20, [1.0] * 20, rot_s0),
        "ckpt_a": _make_synthetic_shard(art_ids_20, [1.0] * 20, rot_a),
        "ckpt_b": _make_synthetic_shard(art_ids_20, [1.0] * 20, rot_b),
        "final": _make_synthetic_shard(art_ids_20, [1.0] * 20, rot_fin),
    }
    boot_comp = article_cluster_paired_bootstrap(
        checkpoints=["step0", "ckpt_a", "ckpt_b", "final"],
        eval_article_ids=art_ids_20,
        ckpt_shards=shards_comp,
        n_boot=4000,
        alpha=0.05,
        seed=7,
    )
    comp_ron = boot_comp["families"]["zero"]["mean_rot_over_nat"]
    assert comp_ron["observed_peak_ckpt"] == "ckpt_b"
    # Peak reselection splits meaningfully across ckpt_a and ckpt_b (not locked to ckpt_b!)
    assert comp_ron["peak_ckpt_boot_freq"]["ckpt_a"] > 0.30
    assert comp_ron["peak_ckpt_boot_freq"]["ckpt_b"] > 0.30
    assert abs(sum(comp_ron["peak_ckpt_boot_freq"].values()) - 1.0) < 1e-12
    # Reselected max strictly exceeds fixed-observed-peak mean under competing peaks
    assert (
        comp_ron["reselected_peak_over_final"]["boot_mean"]
        > comp_ron["fixed_observed_peak_over_final"]["boot_mean"] + 0.05
    )


# ---------------------------------------------------------------------------
# 8. Strict Provenance Shard config_hash & Mismatch Rejection
# ---------------------------------------------------------------------------

def test_shard_config_hash_and_mismatch_rejection(tmp_path: Path):
    cfg1 = {
        "script": "v5_2_e1_law1_hardened",
        "model_key": "olmo3-7b",
        "ckpt": "stage1-step4000",
        "q": 0.922,
        "k_rotations": 5,
        "eval_ids_sha256": "a" * 64,
    }
    cfg2 = {**cfg1, "eval_ids_sha256": "b" * 64}
    h1 = compute_config_hash(cfg1)
    h2 = compute_config_hash(cfg2)
    assert len(h1) == 16 and all(c in "0123456789abcdef" for c in h1)
    assert h1 != h2
    assert h1 == compute_config_hash(dict(reversed(list(cfg1.items()))))

    fname = build_shard_filename("olmo3-7b", "stage1/step4000", h1)
    assert fname == f"olmo3-7b_stage1_step4000_{h1}.json"

    shard_path = tmp_path / "shards_e1" / fname
    atomic_write_json(shard_path, {"config_hash": h1, "val_loss": 2.34})

    loaded = load_and_verify_shard(shard_path, expected_config_hash=h1)
    assert loaded["config_hash"] == h1
    assert loaded["val_loss"] == 2.34

    # Mismatched expected hash MUST raise AssertionError
    with pytest.raises(AssertionError, match="config_hash mismatch"):
        load_and_verify_shard(shard_path, expected_config_hash=h2)

    # Missing config_hash in stale shard MUST raise AssertionError
    stale_path = tmp_path / "shards_e1" / "stale.json"
    atomic_write_json(stale_path, {"val_loss": 2.34})
    with pytest.raises(AssertionError, match="config_hash mismatch"):
        load_and_verify_shard(stale_path, expected_config_hash=h1)


# ---------------------------------------------------------------------------
# 9. Audit Gate 1 P0-2: cond_mean Energy-Matched Control Sorts by |z| (Matches E2)
# ---------------------------------------------------------------------------

def _materialize_e2_spec_mask(abs_tensor: torch.Tensor, spec) -> torch.Tensor:
    """Materialize E2's ExactRankSpec mask (|z| < tau plus first n_eq_needed ties in flat order)."""
    flat = abs_tensor.reshape(-1)
    tau = spec.tau.to(device=flat.device, dtype=flat.dtype)
    mask = flat < tau
    eq_idx = torch.nonzero(flat == tau, as_tuple=False).squeeze(-1)
    assert int(eq_idx.numel()) >= int(spec.n_eq_needed)
    mask[eq_idx[: int(spec.n_eq_needed)]] = True
    assert int(mask.sum().item()) == int(spec.target_count)
    return mask.view_as(abs_tensor)


def test_energy_matched_cond_mean_sorts_by_abs_z_matching_e2(monkeypatch: pytest.MonkeyPatch):
    # Part A: Adversarial non-zero-mean tensor where |z| order is OPPOSITE to (z - mu)^2 order.
    # Small |z| elements are far from mu -> large (z - mu)^2; large |z| elements sit right at mu -> tiny (z - mu)^2.
    z_adv = torch.tensor(
        [
            [
                [0.10, -0.15],
                [0.20, -0.35],
                [5.00, -4.80],
                [5.10, 4.90],
            ]
        ],
        dtype=torch.float32,
    )  # [1, 4, 2]
    mu_adv = torch.tensor([5.00, -4.80], dtype=torch.float32)  # [2]
    e_cond_adv = (z_adv - mu_adv.view(1, 1, -1)).pow(2)

    # In ascending |z| order:
    #   0: z= 0.10 (|z|=0.10), (z-mu)^2 = 24.01
    #   1: z=-0.15 (|z|=0.15), (z-mu)^2 = 21.6225  (cum = 45.6325)
    #   2: z= 0.20 (|z|=0.20), (z-mu)^2 = 23.04    (cum = 68.6725)
    #   3: z=-0.35 (|z|=0.35), (z-mu)^2 = 19.8025  (cum = 88.4750)
    #   4..7: |z| >= 4.80
    target_adv = 45.60
    mask_fixed, k_fixed, frac_fixed, ach_fixed, _ = build_energy_matched_mask(
        e_cond_adv,
        target_energy=target_adv,
        tie_seed=42,
        sort_key_tensor=z_adv.abs(),
    )
    e2_specs_adv = e2_compute_rotated_eval_specs(
        z_eval=z_adv.reshape(-1, 2),
        mu_cond_rot=mu_adv,
        cal_tau_rot=0.0,
        q=0.5,
        target_energy_zero_sum=1.0,
        target_energy_cond_mean_sum=target_adv,
    )
    e2_mask_adv = _materialize_e2_spec_mask(z_adv.abs(), e2_specs_adv["energy_cond_mean_spec"])

    assert k_fixed == 2
    assert k_fixed == e2_specs_adv["energy_cond_mean_spec"].target_count
    assert abs(frac_fixed - 2.0 / 8.0) < 1e-12
    assert torch.equal(mask_fixed, e2_mask_adv)
    # Must select the 2 smallest |z| entries (0.10 and -0.15), NOT the entries near mu (5.00, -4.80)!
    assert float(z_adv.abs()[mask_fixed].max().item()) < float(z_adv.abs()[~mask_fixed].min().item())
    assert float(e_cond_adv[mask_fixed].max().item()) > float(e_cond_adv[~mask_fixed].min().item())
    assert abs(ach_fixed - e2_specs_adv["removed_energy_rot_energy_cond_mean_sum"]) < 1e-5

    # Contrast against sorting by (z - mu)^2 directly (the old buggy rule): produces a completely different mask!
    mask_by_centered, k_by_centered, _, _, _ = build_energy_matched_mask(
        e_cond_adv,
        target_energy=target_adv,
        tie_seed=42,
        sort_key_tensor=None,
    )
    assert k_by_centered != k_fixed
    assert not torch.equal(mask_by_centered, mask_fixed)

    # Part B: Larger synthetic non-zero-mean activations [8, 16, 32] comparing E1 vs E2 exact mask equality
    torch.manual_seed(314)
    shifts = torch.linspace(-4.0, 4.0, steps=32, dtype=torch.float32)
    z_syn = torch.randn(8, 16, 32, dtype=torch.float32) * 0.75 + shifts.view(1, 1, -1)
    mask_bulk_syn, _, _, _ = build_exact_rank_mask(z_syn.abs(), q=0.85, tie_seed=11)
    mu_syn, _ = compute_cond_bulk_mean_fp32(z_syn, mask_bulk_syn)
    e_cond_syn = (z_syn - mu_syn.view(1, 1, -1)).pow(2)
    target_syn = 0.40 * float(e_cond_syn.to(torch.float64).sum().item())

    mask_e1_syn, k_e1_syn, _, ach_e1_syn, _ = build_energy_matched_mask(
        e_cond_syn,
        target_energy=target_syn,
        tie_seed=99,
        sort_key_tensor=z_syn.abs(),
    )
    e2_specs_syn = e2_compute_rotated_eval_specs(
        z_eval=z_syn.reshape(-1, 32),
        mu_cond_rot=mu_syn,
        cal_tau_rot=0.0,
        q=0.85,
        target_energy_zero_sum=1.0,
        target_energy_cond_mean_sum=target_syn,
    )
    e2_mask_syn = _materialize_e2_spec_mask(z_syn.abs(), e2_specs_syn["energy_cond_mean_spec"])

    assert k_e1_syn == e2_specs_syn["energy_cond_mean_spec"].target_count
    assert torch.equal(mask_e1_syn, e2_mask_syn)
    assert float(z_syn.abs()[mask_e1_syn].max().item()) <= float(z_syn.abs()[~mask_e1_syn].min().item()) + 1e-7
    # Direct fp64 energy check
    direct_sum_syn = float(e_cond_syn[mask_e1_syn].to(torch.float64).sum().item())
    assert abs(ach_e1_syn - direct_sum_syn) / max(direct_sum_syn, 1e-12) < 1e-12
    # Must differ from buggy sort-by-(z - mu)^2 rule on non-zero-mean data
    mask_buggy_syn, _, _, _, _ = build_energy_matched_mask(
        e_cond_syn,
        target_energy=target_syn,
        tie_seed=99,
        sort_key_tensor=None,
    )
    assert not torch.equal(mask_e1_syn, mask_buggy_syn)

    # Part C: Verify evaluate_checkpoint_e1 call sites pass sort_key_tensor=|z| for BOTH zero and cond_mean
    torch.manual_seed(77)
    model = _MockBiasedGELUModel(vocab=48, d_model=16, d_mlp=32, n_layers=1)
    with torch.no_grad():
        # Strong positive bias so rotated activations have large non-zero conditional mean
        model.layers[0].mlp.dense_h_to_4h.bias.fill_(3.0)
    model.eval()
    adapter = MLPAdapter.from_model(model)

    spy_calls: List[Dict[str, object]] = []
    orig_build_em = e1_mod.build_energy_matched_mask

    def _spy_build_em(energy_tensor, target_energy, tie_seed, sort_key_tensor=None, chunk_size=4_000_000):
        res = orig_build_em(
            energy_tensor,
            target_energy=target_energy,
            tie_seed=tie_seed,
            sort_key_tensor=sort_key_tensor,
            chunk_size=chunk_size,
        )
        mask_out = res[0]
        spy_calls.append({
            "has_sort_key": sort_key_tensor is not None,
            "same_as_energy": (
                bool(torch.allclose(sort_key_tensor, energy_tensor))
                if sort_key_tensor is not None
                else False
            ),
            "is_abs_prefix": (
                float(sort_key_tensor[mask_out].max().item()) <= float(sort_key_tensor[~mask_out].min().item()) + 1e-7
                if (sort_key_tensor is not None and bool(mask_out.any()) and bool((~mask_out).any()))
                else True
            ),
        })
        return res

    monkeypatch.setattr(e1_mod, "build_energy_matched_mask", _spy_build_em)
    cal_ids = torch.randint(0, 48, (4, 12), dtype=torch.long)
    eval_ids = torch.randint(0, 48, (4, 12), dtype=torch.long)
    evaluate_checkpoint_e1(
        adapter=adapter,
        cal_ids=cal_ids,
        eval_ids=eval_ids,
        eval_article_ids=[0, 1, 2, 3],
        layers=[0],
        model_key="spy-biased",
        q=0.85,
        k_rotations=1,
        batch_size=4,
        seed=42,
        device=torch.device("cpu"),
        identity_kl_gate=1e-10,
    )
    assert len(spy_calls) == 2  # [em_zero, em_cond]
    assert all(c["has_sort_key"] is True for c in spy_calls)
    assert all(c["is_abs_prefix"] is True for c in spy_calls)
    # cond_mean sort_key (|z|) must not equal centered energy (z - mu)^2
    assert spy_calls[1]["same_as_energy"] is False


# ---------------------------------------------------------------------------
# 10. Audit Gate 1 P1: Weakref Verification of Model Garbage Collection & Zero Leak
# ---------------------------------------------------------------------------

def test_checkpoint_release_gc_weakref_and_zero_cross_ckpt_leak(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    cal_ids = torch.randint(0, 48, (4, 12), dtype=torch.long)
    eval_ids = torch.randint(0, 48, (4, 12), dtype=torch.long)
    eval_art_ids = [0, 1, 2, 3]
    split_meta = {
        "n_unique_cal_articles": 4,
        "n_unique_eval_articles": 4,
        "cal_ids_sha256": "c" * 64,
        "eval_ids_sha256": "e" * 64,
        "cal_pad_count": 0,
        "eval_pad_count": 0,
    }
    shard_cfg = build_shard_config(
        model_key="toy-gc",
        model_id="org/toy-gc",
        ckpt="step0",
        resolved_commit_sha="1" * 40,
        layers=[0],
        q=0.85,
        k_rotations=1,
        n_cal=4,
        n_eval=4,
        seq_len=12,
        batch_size=4,
        seed=42,
        cal_ids_sha256=split_meta["cal_ids_sha256"],
        eval_ids_sha256=split_meta["eval_ids_sha256"],
        smoke=True,
    )
    cfg_hash = compute_config_hash(shard_cfg)

    # Part A: Single checkpoint — weakref MUST be None immediately upon return (zero leaked refs)
    weak_refs: List[weakref.ReferenceType] = []

    def _loader_single(_model_id: str, _revision: str, device: torch.device):
        m = _MockSwiGLUModel(vocab=48, d_model=16, d_mlp=32, n_layers=1).to(device=device, dtype=torch.float32)
        m.eval()
        ref = weakref.ref(m)
        assert ref() is not None
        weak_refs.append(ref)
        return m

    def _stub_prov(model_id: str, revision: str, resolved_commit_sha: Optional[str] = None):
        return {"model_id": model_id, "revision": revision, "resolved_commit_sha": resolved_commit_sha}

    shard = _run_and_release_checkpoint_e1(
        model_key="toy-gc",
        model_id="org/toy-gc",
        ckpt="step0",
        load_revision="1" * 40,
        resolved_commit_sha="1" * 40,
        layers=[0],
        cal_ids=cal_ids,
        eval_ids=eval_ids,
        eval_article_ids=eval_art_ids,
        split_meta=split_meta,
        shard_cfg=shard_cfg,
        config_hash=cfg_hash,
        runtime_prov={"schema_version": "test"},
        q=0.85,
        k_rotations=1,
        batch_size=4,
        seed=42,
        device=torch.device("cpu"),
        model_loader=_loader_single,
        provenance_inspector=_stub_prov,
        identity_kl_gate=1e-10,
    )
    assert shard["config_hash"] == cfg_hash
    # Must already be collected BEFORE any external gc.collect()!
    assert weak_refs[0]() is None, "Model was NOT garbage-collected after _run_and_release_checkpoint_e1!"

    # Part B: Exception path — model MUST still be released cleanly
    weak_refs_err: List[weakref.ReferenceType] = []

    def _loader_err(_model_id: str, _revision: str, device: torch.device):
        m = _MockSwiGLUModel(vocab=4, d_model=16, d_mlp=32, n_layers=1).to(device=device, dtype=torch.float32)
        weak_refs_err.append(weakref.ref(m))
        return m

    with pytest.raises(AssertionError, match="Token ID out of model vocab_size"):
        _run_and_release_checkpoint_e1(
            model_key="toy-gc",
            model_id="org/toy-gc",
            ckpt="step0",
            load_revision="1" * 40,
            resolved_commit_sha="1" * 40,
            layers=[0],
            cal_ids=torch.full((4, 12), 10, dtype=torch.long),
            eval_ids=torch.full((4, 12), 10, dtype=torch.long),
            eval_article_ids=eval_art_ids,
            split_meta=split_meta,
            shard_cfg=shard_cfg,
            config_hash=cfg_hash,
            runtime_prov={"schema_version": "test"},
            q=0.85,
            k_rotations=1,
            batch_size=4,
            seed=42,
            device=torch.device("cpu"),
            model_loader=_loader_err,
            provenance_inspector=_stub_prov,
        )
    gc.collect()
    assert weak_refs_err[0]() is None, "Model leaked on exception inside _run_and_release_checkpoint_e1!"

    # Part C: Sequential 2-checkpoint run_e1_suite — ckpt 1 MUST be freed BEFORE ckpt 2 loads!
    stub_transformers = SimpleNamespace(
        __version__="mock",
        AutoTokenizer=SimpleNamespace(from_pretrained=lambda *a, **kw: _WordTokenizer()),
    )
    monkeypatch.setitem(sys.modules, "transformers", stub_transformers)

    seq_refs: List[weakref.ReferenceType] = []
    prior_alive_at_next_load: List[bool] = []

    def _loader_seq(_model_id: str, _revision: str, device: torch.device):
        if seq_refs:
            prior_alive_at_next_load.append(seq_refs[-1]() is not None)
        m = _MockSwiGLUModel(vocab=48, d_model=16, d_mlp=32, n_layers=1).to(device=device, dtype=torch.float32)
        m.eval()
        seq_refs.append(weakref.ref(m))
        return m

    fake_specs = {
        "toy-seq": {
            "model_id": "org/toy-seq",
            "checkpoints": ["step0", "step1"],
            "layers": [0],
            "batch_size": 4,
        }
    }
    monkeypatch.setattr(e1_mod, "E1_MODEL_SPECS", fake_specs)
    monkeypatch.setattr(e1_mod, "_load_hf_model_fp32", _loader_seq)
    monkeypatch.setattr(e1_mod, "inspect_hf_checkpoint_provenance", _stub_prov)
    monkeypatch.setattr(
        e1_mod,
        "load_disjoint_wikitext_splits",
        lambda **kw: {
            "cal_ids": cal_ids,
            "eval_ids": eval_ids,
            "cal_article_ids": [0, 1, 2, 3],
            "eval_article_ids": eval_art_ids,
            "meta": split_meta,
        },
    )
    monkeypatch.setattr(
        huggingface_hub,
        "model_info",
        lambda repo, revision=None: SimpleNamespace(sha=f"{revision}_" + "a" * 34),
    )

    run_e1_suite(
        out_dir=tmp_path / "out_seq",
        model_keys=["toy-seq"],
        q=0.85,
        k_rotations=1,
        n_cal=4,
        n_eval=4,
        seq_len=12,
        n_boot=20,
        smoke=True,
        seed=42,
        evict_cache=False,
    )
    assert len(seq_refs) == 2
    assert prior_alive_at_next_load == [False], "Checkpoint 1 model was still alive when checkpoint 2 loaded!"
    assert all(r() is None for r in seq_refs), "Leaked model reference after run_e1_suite!"


# ---------------------------------------------------------------------------
# 11. Audit Gate 1 P1: Exact HF Commit SHA Resolution, Pinned Revision & config_hash
# ---------------------------------------------------------------------------

def test_provenance_sha_resolution_pinned_revision_and_config_hash(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    # Part A: build_shard_config includes both batch_size and resolved_commit_sha in config_hash
    base_cfg = build_shard_config(
        model_key="olmo3-7b",
        model_id="allenai/Olmo-3-1025-7B",
        ckpt="stage1-step4000",
        resolved_commit_sha="a" * 40,
        layers=[4, 12, 20, 28],
        q=DEFAULT_Q,
        k_rotations=5,
        n_cal=64,
        n_eval=64,
        seq_len=192,
        batch_size=8,
        seed=42,
        cal_ids_sha256="1" * 64,
        eval_ids_sha256="2" * 64,
        smoke=False,
    )
    assert base_cfg["batch_size"] == 8
    assert base_cfg["resolved_commit_sha"] == "a" * 40
    h_base = compute_config_hash(base_cfg)

    cfg_diff_bs = {**base_cfg, "batch_size": 16}
    cfg_diff_sha = {**base_cfg, "resolved_commit_sha": "b" * 40}
    cfg_none_sha = {**base_cfg, "resolved_commit_sha": None}
    assert compute_config_hash(cfg_diff_bs) != h_base
    assert compute_config_hash(cfg_diff_sha) != h_base
    assert compute_config_hash(cfg_none_sha) != h_base

    # Part B: resolve_hf_commit_sha online success & offline safe fallback
    seen_model_info_calls: List[tuple] = []

    def _fake_model_info_ok(repo: str, revision: Optional[str] = None):
        seen_model_info_calls.append((repo, revision))
        return SimpleNamespace(sha="deadbeef" * 5)

    monkeypatch.setattr(huggingface_hub, "model_info", _fake_model_info_ok)
    assert resolve_hf_commit_sha("org/repo", "main") == "deadbeef" * 5
    assert seen_model_info_calls == [("org/repo", "main")]

    def _fake_model_info_offline(repo: str, revision: Optional[str] = None):
        raise OSError("network offline")

    monkeypatch.setattr(huggingface_hub, "model_info", _fake_model_info_offline)
    assert resolve_hf_commit_sha("org/repo", "main") is None

    # Part C: End-to-end run_e1_suite resolves SHA BEFORE config_hash, passes resolved SHA as revision=,
    # includes batch_size & resolved_commit_sha in config_hash, and falls back safely when offline.
    stub_transformers = SimpleNamespace(
        __version__="mock",
        AutoTokenizer=SimpleNamespace(from_pretrained=lambda *a, **kw: _WordTokenizer()),
    )
    monkeypatch.setitem(sys.modules, "transformers", stub_transformers)

    cal_ids = torch.randint(0, 48, (4, 12), dtype=torch.long)
    eval_ids = torch.randint(0, 48, (4, 12), dtype=torch.long)
    split_meta = {
        "n_unique_cal_articles": 4,
        "n_unique_eval_articles": 4,
        "cal_ids_sha256": "c" * 64,
        "eval_ids_sha256": "e" * 64,
        "cal_pad_count": 0,
        "eval_pad_count": 0,
    }
    fake_specs = {
        "toy-prov": {
            "model_id": "org/toy-prov",
            "checkpoints": ["main"],
            "layers": [0],
            "batch_size": 4,
        }
    }
    monkeypatch.setattr(e1_mod, "E1_MODEL_SPECS", fake_specs)
    monkeypatch.setattr(
        e1_mod,
        "load_disjoint_wikitext_splits",
        lambda **kw: {
            "cal_ids": cal_ids,
            "eval_ids": eval_ids,
            "cal_article_ids": [0, 1, 2, 3],
            "eval_article_ids": [0, 1, 2, 3],
            "meta": split_meta,
        },
    )

    events: List[tuple] = []
    pinned_sha = "0123456789abcdef" * 2 + "deadbeef"

    def _online_model_info(repo: str, revision: Optional[str] = None):
        events.append(("model_info", repo, revision))
        return SimpleNamespace(sha=pinned_sha)

    def _tracking_loader(model_id: str, revision: str, device: torch.device):
        events.append(("load_model", model_id, revision))
        m = _MockSwiGLUModel(vocab=48, d_model=16, d_mlp=32, n_layers=1).to(device=device, dtype=torch.float32)
        m.eval()
        return m

    def _tracking_prov(model_id: str, revision: str, resolved_commit_sha: Optional[str] = None):
        events.append(("inspect_prov", model_id, revision, resolved_commit_sha))
        return {"model_id": model_id, "revision": revision, "resolved_commit_sha": resolved_commit_sha}

    monkeypatch.setattr(huggingface_hub, "model_info", _online_model_info)
    monkeypatch.setattr(e1_mod, "_load_hf_model_fp32", _tracking_loader)
    monkeypatch.setattr(e1_mod, "inspect_hf_checkpoint_provenance", _tracking_prov)

    out_dir = tmp_path / "out_prov"
    res_online = run_e1_suite(
        out_dir=out_dir,
        model_keys=["toy-prov"],
        q=0.85,
        k_rotations=1,
        n_cal=4,
        n_eval=4,
        seq_len=12,
        n_boot=20,
        smoke=True,
        seed=42,
        evict_cache=False,
    )
    # 1. model_info MUST be called BEFORE _load_hf_model_fp32, and loader MUST receive exact resolved SHA
    assert events == [
        ("model_info", "org/toy-prov", "main"),
        ("load_model", "org/toy-prov", pinned_sha),
        ("inspect_prov", "org/toy-prov", "main", pinned_sha),
    ]
    shard_online = res_online["models"]["toy-prov"]["by_checkpoint"]["main"]
    assert shard_online["shard_config"]["resolved_commit_sha"] == pinned_sha
    assert shard_online["shard_config"]["batch_size"] == 4
    assert shard_online["resolved_commit_sha"] == pinned_sha
    assert shard_online["load_revision"] == pinned_sha
    h_online = shard_online["config_hash"]
    assert h_online == compute_config_hash(shard_online["shard_config"])

    # 2. Changing batch_size_override MUST yield a new config_hash (cache miss) and NOT reuse batch_size=4 shard
    events.clear()
    res_bs2 = run_e1_suite(
        out_dir=out_dir,
        model_keys=["toy-prov"],
        q=0.85,
        k_rotations=1,
        n_cal=4,
        n_eval=4,
        seq_len=12,
        n_boot=20,
        smoke=True,
        seed=42,
        batch_size_override=2,
        evict_cache=False,
    )
    assert events[1] == ("load_model", "org/toy-prov", pinned_sha)
    shard_bs2 = res_bs2["models"]["toy-prov"]["by_checkpoint"]["main"]
    assert shard_bs2["shard_config"]["batch_size"] == 2
    assert shard_bs2["config_hash"] != h_online

    # 3. Offline fallback: model_info fails -> safely loads raw revision="main", resolved_commit_sha=None
    events.clear()
    monkeypatch.setattr(huggingface_hub, "model_info", _fake_model_info_offline)
    res_offline = run_e1_suite(
        out_dir=out_dir,
        model_keys=["toy-prov"],
        q=0.85,
        k_rotations=1,
        n_cal=4,
        n_eval=4,
        seq_len=12,
        n_boot=20,
        smoke=True,
        seed=42,
        evict_cache=False,
    )
    assert events[0] == ("load_model", "org/toy-prov", "main")
    shard_offline = res_offline["models"]["toy-prov"]["by_checkpoint"]["main"]
    assert shard_offline["shard_config"]["resolved_commit_sha"] is None
    assert shard_offline["load_revision"] == "main"
    assert shard_offline["config_hash"] != h_online
