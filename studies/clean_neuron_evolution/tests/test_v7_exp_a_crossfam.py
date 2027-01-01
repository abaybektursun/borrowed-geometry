"""Pure-CPU unit tests for V7 Kill-Test A-CrossFamily (`v7_exp_a_crossfam_fisher.py`).

Uses tiny real HF `Qwen2ForCausalLM` and `LlamaForCausalLM` models (`hidden_size=32`,
`intermediate_size=48`, `num_hidden_layers=2`, `vocab_size=64`) with ZERO network
downloads and ZERO `scipy` dependency!

Verifies all Gate 0 P0 & P1 requirements:
  1. Registry completeness, scoping tags, CLI flags, and zero scipy dependency.
  2. EOS resolver NEVER leaks OLMo EOS IDs `[100257, 100265]` onto Qwen2.5 / Llama-3.1,
     BOS policies, and probe-layer validation failing loudly on out-of-range layers.
  3. `SimpleRL-Zoo` (`BF16->F32`) primary native-`float32` path uses exact continuous
     `Model D` (NO BF16 rounding!) + continuous nulls, plus separate `sensitivity_bf16_cast`
     side-by-side without overwriting primary.
  4. `fwAD` directional Fisher `v^T F v` matches BOTH central FD-KL AND reverse-mode
     autograd within `< 1e-4` on synthetic/tiny Qwen2 and Llama models; Stage 1C fails loudly.
  5. Exact C1 Rademacher sign-flip null convergence to analytical `v^T diag(F) v`,
     exact `R_off` (`coordinate_coherence_vs_diag_fisher`), `math_over_wiki_kappa_ratio`,
     `math_over_wiki_R_off_ratio`, and global + per-projection `rho_diag` & `delta_rho`.
  6. Estimator-specific split-half Spearman-Brown reliability gate triggers
     `inconclusive_low_r_sb` when `r_SB < 0.75` and passes when `r_SB >= 0.75`, plus all
     pre-registered verdict branches (`REPLICATED`, `PARTIAL_OR_MIXED`, `FALSIFIED`,
     `INCONCLUSIVE_LOW_RELIABILITY`).
  7. Frozen single scoring support is bit-exact invariant across target arms sharing an
     anchor, and fresh `n=64` GSM8K indices are strictly disjoint from V6's `n=64` & `n=128`.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Tuple

_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import LlamaConfig, LlamaForCausalLM, Qwen2Config, Qwen2ForCausalLM

from studies.clean_neuron_evolution.lib.mlp_adapter import MLPAdapter
from studies.clean_neuron_evolution.v7_findings import v7_exp_a_crossfam_fisher as cf


# ---------------------------------------------------------------------------
# Helpers: Tiny CPU Qwen2 & Llama Models (Zero Downloads)
# ---------------------------------------------------------------------------

def _make_tiny_model(family: str, seed: int = 7, n_layers: int = 2) -> Tuple[nn.Module, MLPAdapter]:
    torch.manual_seed(seed)
    if family == "qwen2":
        cfg = Qwen2Config(
            vocab_size=64,
            hidden_size=24,
            intermediate_size=36,
            num_hidden_layers=n_layers,
            num_attention_heads=4,
            num_key_value_heads=2,
            attn_implementation="eager",
        )
        model = Qwen2ForCausalLM(cfg).to(torch.float32).eval()
    elif family == "llama":
        cfg = LlamaConfig(
            vocab_size=64,
            hidden_size=24,
            intermediate_size=36,
            num_hidden_layers=n_layers,
            num_attention_heads=4,
            num_key_value_heads=2,
            attn_implementation="eager",
        )
        model = LlamaForCausalLM(cfg).to(torch.float32).eval()
    else:
        raise ValueError(f"Unknown family {family}")
    model.config.use_cache = False
    # Give post_attention_layernorm non-unit weights so Pre-LN folding is nontrivial
    with torch.no_grad():
        for lyr in model.model.layers:
            lyr.post_attention_layernorm.weight.uniform_(0.5, 1.8)
    return model, MLPAdapter.from_model(model)


def _make_tiny_frozen_corpora(n_probs: int = 6, vocab_size: int = 64, seed: int = 11):
    rng = np.random.default_rng(seed)
    pids = [f"p{i}" for i in range(n_probs)]
    prompts = [rng.integers(2, vocab_size, size=6).tolist() for _ in range(n_probs)]
    anchor_gens = [rng.integers(2, vocab_size, size=8).tolist() for _ in range(n_probs)]
    golds = [rng.integers(2, vocab_size, size=7).tolist() for _ in range(n_probs)]
    wt_stream = rng.integers(2, vocab_size, size=4096).tolist()
    corpora, meta = cf.build_frozen_anchor_corpora(
        problem_ids=pids,
        prompt_ids_list=prompts,
        anchor_gen_ids_list=anchor_gens,
        gold_ids_list=golds,
        wikitext_stream=wt_stream,
        max_seq_len=64,
        wikitext_problem_stride=64,
        wikitext_fisher_n_seqs=8,
        wikitext_fisher_prompt_len=4,
        wikitext_fisher_scored_len=12,
    )
    return corpora, meta


def _extract_all_mlp_weights(adapter: MLPAdapter) -> Dict[Tuple[int, str], torch.Tensor]:
    return {
        (li, p): getattr(adapter.layers[li].mlp, p).weight.detach().to(torch.float32).clone()
        for li in range(adapter.n_layers)
        for p in cf.PROJECTIONS
    }


class _MockTokenizer:
    """Realistic tokenizer mock modeling `vocab_size` (base BPE) separately from `len(tokenizer)` (with added tokens)."""

    def __init__(
        self,
        vocab_size: int,
        eos_token_id,
        bos_token_id=None,
        add_bos_token: bool = False,
        total_vocab_size: int | None = None,
        chat_template: str | None = None,
    ):
        self.vocab_size = int(vocab_size)
        self._total_vocab_size = int(total_vocab_size) if total_vocab_size is not None else int(vocab_size)
        self.eos_token_id = eos_token_id
        self.bos_token_id = bos_token_id
        self.add_bos_token = add_bos_token
        self.chat_template = chat_template

    def __len__(self) -> int:
        return self._total_vocab_size

    def apply_chat_template(self, messages, tokenize: bool = False, add_generation_prompt: bool = True):
        assert tokenize is False
        parts = []
        for msg in messages:
            parts.append(f"<|{msg['role']}|>\n{msg['content']}\n")
        if add_generation_prompt:
            parts.append("<|assistant|>\n")
        return "".join(parts)

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        return [10 + (ord(c) % 20) for c in text[:8]]


# ---------------------------------------------------------------------------
# 1. Registry, Scoping Metadata, CLI & Zero-Scipy Check
# ---------------------------------------------------------------------------

def test_registry_specs_scoping_and_zero_scipy():
    assert "scipy" not in sys.modules or "scipy" not in cf.__dict__
    src = Path(cf.__file__).read_text(encoding="utf-8")
    assert "import scipy" not in src and "from scipy" not in src

    qwen_specs = cf.get_active_transitions_for_family("qwen25_7b")
    assert [s.key for s in qwen_specs] == [
        "qwen25_base_to_orz",
        "qwen25_base_to_simplerl",
        "qwen25_base_to_instruct",
    ]
    by_k = {s.key: s for s in qwen_specs}
    assert by_k["qwen25_base_to_orz"].native_dtype_pair == "BF16->BF16"
    assert by_k["qwen25_base_to_simplerl"].native_dtype_pair == "BF16->F32"
    assert by_k["qwen25_base_to_simplerl"].is_bf16_to_f32
    assert by_k["qwen25_base_to_instruct"].is_pure_sft is False
    assert by_k["qwen25_base_to_instruct"].norm_matched_comparator_included is True
    assert by_k["qwen25_base_to_instruct"].norm_match_targets == (
        "qwen25_base_to_orz",
        "qwen25_base_to_simplerl",
    )
    assert by_k["qwen25_base_to_orz"].probe_layers == (3, 10, 17, 24)
    assert by_k["qwen25_base_to_orz"].eos_token_ids == (151643, 151645)
    assert by_k["qwen25_base_to_orz"].prompt_format == "base_math_qa"

    tulu_default = cf.get_active_transitions_for_family("llama31_tulu3_8b", include_tulu_sft_dpo=False)
    assert [s.key for s in tulu_default] == ["tulu3_dpo_to_rlvr"]
    assert tulu_default[0].has_same_anchor_sft is False
    assert tulu_default[0].probe_layers == (4, 12, 20, 28)
    assert tulu_default[0].eos_token_ids == (128001, 128009)
    assert tulu_default[0].prompt_format == "tulu3_chat"

    tulu_with_opt = cf.get_active_transitions_for_family("llama31_tulu3_8b", include_tulu_sft_dpo=True)
    assert [s.key for s in tulu_with_opt] == ["tulu3_dpo_to_rlvr", "tulu3_sft_to_dpo"]

    args = cf.parse_args(["--families", "qwen25_7b", "--include-tulu-sft-dpo", "--smoke", "--out-dir", "/tmp/x"])
    assert args.families == "qwen25_7b"
    assert args.include_tulu_sft_dpo is True
    assert args.smoke is True
    assert args.wikitext_fisher_tokens == 1024


# ---------------------------------------------------------------------------
# 2. EOS Resolver (Real Added-Token Bounds & NO OLMo Leakage!), Prompt Templates, BOS Symmetry
# ---------------------------------------------------------------------------

def test_eos_resolver_real_qwen_llama_added_tokens_no_olmo_leak_and_trim_order():
    qwen_spec = cf.get_active_transitions_for_family("qwen25_7b")[0]
    llama_spec = cf.get_active_transitions_for_family("llama31_tulu3_8b")[0]

    # Exact real-world HF tokenizer dimensions where EOS IDs >= base `vocab_size`!
    # Qwen2.5-7B: vocab_size=151643, len(tokenizer)=151665, config.vocab_size=152064
    tok_qwen = _MockTokenizer(vocab_size=151643, total_vocab_size=151665, eos_token_id=151643, bos_token_id=None)
    assert tok_qwen.vocab_size == 151643 and len(tok_qwen) == 151665
    eos_qwen = cf.resolve_family_eos_token_ids(tok_qwen, qwen_spec, model_vocab_size=152064)
    assert eos_qwen == [151643, 151645]
    assert 100257 not in eos_qwen and 100265 not in eos_qwen

    # Llama-3.1-Tulu-3-8B: vocab_size=128000, len(tokenizer)=128257, config.vocab_size=128264
    tok_llama = _MockTokenizer(
        vocab_size=128000, total_vocab_size=128257, eos_token_id=128001, bos_token_id=128000, chat_template="tulu3"
    )
    assert tok_llama.vocab_size == 128000 and len(tok_llama) == 128257
    eos_llama = cf.resolve_family_eos_token_ids(tok_llama, llama_spec, model_vocab_size=128264)
    assert eos_llama == [128001, 128009]
    assert 100257 not in eos_llama and 100265 not in eos_llama

    # If a misconfigured tokenizer ever injects an OLMo EOS ID onto Qwen/Llama, fail loudly!
    tok_bad = _MockTokenizer(vocab_size=151643, total_vocab_size=151665, eos_token_id=[151643, 100257])
    with pytest.raises(AssertionError, match="Gate 0 EOS violation"):
        cf.resolve_family_eos_token_ids(tok_bad, qwen_spec)

    # BOS policy checks
    p_llama = cf.encode_prompt_with_bos_policy(tok_llama, "Hello", "tokenizer_bos")
    assert p_llama[0] == 128000
    p_qwen = cf.encode_prompt_with_bos_policy(tok_qwen, "Hello", "none_or_tokenizer")
    assert p_qwen[0] != 128000

    # Qwen pad_id == eos_id == 151643 completion trimming MUST keep 151643 (check EOS BEFORE pad!)
    comp_qwen = [42, 43, 44, 151643, 151643]
    trimmed = cf.trim_generated_completion(comp_qwen, eos_ids=[151643, 151645], pad_id=151643)
    assert trimmed == [42, 43, 44, 151643]
    # Pure pad (distinct from EOS) still stops before pad
    comp_llama = [42, 43, 128256, 128256]
    assert cf.trim_generated_completion(comp_llama, eos_ids=[128001, 128009], pad_id=128256) == [42, 43]


def test_tulu3_chat_template_and_llama_wikitext_bos_symmetry_and_min_scored_len():
    qwen_spec = cf.get_active_transitions_for_family("qwen25_7b")[0]
    llama_spec = cf.get_active_transitions_for_family("llama31_tulu3_8b")[0]

    tok_qwen = _MockTokenizer(vocab_size=151643, total_vocab_size=151665, eos_token_id=151643)
    tok_llama_tmpl = _MockTokenizer(
        vocab_size=128000, total_vocab_size=128257, eos_token_id=128001, bos_token_id=128000, chat_template="tulu3"
    )
    tok_llama_notmpl = _MockTokenizer(
        vocab_size=128000, total_vocab_size=128257, eos_token_id=128001, bos_token_id=128000, chat_template=None
    )

    q_prompt = cf.format_anchor_math_prompt("What is 2 + 2?", tok_qwen, qwen_spec)
    assert "Question: What is 2 + 2?" in q_prompt and "Answer:" in q_prompt
    assert "<|user|>" not in q_prompt

    t_prompt_1 = cf.format_anchor_math_prompt("What is 2 + 2?", tok_llama_tmpl, llama_spec)
    t_prompt_2 = cf.format_anchor_math_prompt("What is 2 + 2?", tok_llama_notmpl, llama_spec)
    for tp in (t_prompt_1, t_prompt_2):
        assert "<|user|>" in tp and "<|assistant|>" in tp and "What is 2 + 2?" in tp

    # Llama WikiText BOS symmetry across ALL 4 corpora!
    bos_id = 128000
    rng = np.random.default_rng(17)
    pids = [f"p{i}" for i in range(4)]
    prompts = [[bos_id] + rng.integers(10, 50, size=5).tolist() for _ in range(4)]
    agens = [rng.integers(10, 50, size=8).tolist() for _ in range(4)]
    golds = [rng.integers(10, 50, size=7).tolist() for _ in range(4)]
    wt_stream = rng.integers(10, 50, size=4096).tolist()
    corpora, meta = cf.build_frozen_anchor_corpora(
        problem_ids=pids,
        prompt_ids_list=prompts,
        anchor_gen_ids_list=agens,
        gold_ids_list=golds,
        wikitext_stream=wt_stream,
        max_seq_len=64,
        min_scored_len=4,
        wikitext_problem_stride=64,
        wikitext_fisher_n_seqs=8,
        wikitext_fisher_prompt_len=4,
        wikitext_fisher_scored_len=12,
        bos_token_id=bos_id,
    )
    assert meta["wikitext_bos_prepended"] is True
    assert meta["bos_token_id"] == bos_id
    assert "wikitext_fisher_m1024" in corpora
    for cn, seqs in corpora.items():
        for seq in seqs:
            assert seq.token_ids[0] == bos_id, f"Missing BOS at pos 0 in {cn}:{seq.problem_id}"
            assert len(seq.token_ids) == seq.prompt_len + seq.scored_len
    for ma, wm in zip(corpora["math_anchor_gen"], corpora["wikitext_matched"]):
        assert wm.prompt_len == ma.prompt_len and wm.scored_len == ma.scored_len

    # Immediate 1-token EOS (< min_scored_len=4) MUST fail loudly!
    with pytest.raises(ValueError, match="min_scored_len=4"):
        cf.build_frozen_anchor_corpora(
            problem_ids=["p0"],
            prompt_ids_list=[[bos_id, 11, 12, 13]],
            anchor_gen_ids_list=[[128001]],
            gold_ids_list=[[20, 21, 22, 23, 24]],
            wikitext_stream=wt_stream,
            max_seq_len=64,
            min_scored_len=4,
            bos_token_id=bos_id,
        )


def test_probe_layer_and_family_validation_fails_loudly():
    qwen_spec = cf.get_active_transitions_for_family("qwen25_7b")[0]
    llama_spec = cf.get_active_transitions_for_family("llama31_tulu3_8b")[0]

    qm, qad = _make_tiny_model("qwen2", n_layers=4)
    # Valid override on tiny model passes
    assert cf.validate_family_model_and_probe_layers(
        qm, qad, qwen_spec, probe_layers_override=[0, 2], allow_tiny_layer_count=True
    ) == [0, 2]

    # Out-of-range probe layers (e.g. OLMo layer 28 on 28-layer Qwen or layer 4 on 4-layer model) MUST fail loudly!
    with pytest.raises(ValueError, match="Out-of-range probe_layers"):
        cf.validate_family_model_and_probe_layers(
            qm, qad, qwen_spec, probe_layers_override=[0, 4], allow_tiny_layer_count=True
        )
    with pytest.raises(ValueError, match="Out-of-range probe_layers"):
        cf.validate_family_model_and_probe_layers(
            qm, qad, qwen_spec, probe_layers_override=[3, 10, 17, 24], allow_tiny_layer_count=True
        )
    # Wrong family spec on Qwen model fails loudly
    with pytest.raises(ValueError, match="Model family mismatch"):
        cf.validate_family_model_and_probe_layers(
            qm, qad, llama_spec, probe_layers_override=[0, 1], allow_tiny_layer_count=True
        )


# ---------------------------------------------------------------------------
# 3. SimpleRL-Zoo (`BF16->F32`) Continuous Primary + Separate BF16-Cast Sensitivity
# ---------------------------------------------------------------------------

def test_simplerl_bf16_to_f32_continuous_model_d_primary_and_separate_bf16_cast():
    model, adapter = _make_tiny_model("qwen2", seed=21, n_layers=2)
    device = torch.device("cpu")
    corpora, _ = _make_tiny_frozen_corpora(n_probs=4, seed=21)

    # Anchor weights quantized to exact BF16 grid (representing Qwen2.5-7B BF16)
    with torch.no_grad():
        for li in range(2):
            for p in cf.PROJECTIONS:
                w = getattr(adapter.layers[li].mlp, p).weight
                w.copy_(w.to(torch.bfloat16).to(torch.float32))
    w_anchor = _extract_all_mlp_weights(adapter)

    # Sub-BF16-ULP + small native FP32 update (simulating BF16->F32 SimpleRL-Zoo!)
    rng = torch.Generator().manual_seed(22)
    w_target_f32: Dict[Tuple[int, str], torch.Tensor] = {}
    s_ref_dict: Dict[Tuple[int, str], torch.Tensor] = {}
    for k, wa in w_anchor.items():
        # Mix small sub-ULP and super-ULP F32 shifts so native F32 != BF16 cast
        dw_f32 = 1e-3 * torch.randn(wa.shape, generator=rng, dtype=torch.float32)
        w_target_f32[k] = wa + dw_f32
        s_ref_dict[k] = 5e-2 * torch.randn(wa.shape, generator=rng, dtype=torch.float32)

    # Direct check on fit_model_d_scaled_continuous vs fit_model_d_scaled_bf16 for tiny sub-ULP target!
    k0 = (0, "gate_proj")
    tiny_target = 1e-5
    dw_d_cont, meta_cont = cf.fit_model_d_scaled_continuous(s_ref_dict[k0], tiny_target)
    assert meta_cont["bf16_rounded"] is False
    assert meta_cont["mode"] == "continuous_no_bf16_rounding"
    assert meta_cont["achieved_rel_frob_err"] < 1e-6
    assert float(torch.linalg.norm(dw_d_cont.to(torch.float64)).item()) == pytest.approx(tiny_target, rel=1e-6)

    # Run full BF16->F32 primary + separate sensitivity_bf16_cast pipeline
    fisher_by_corpus = {}
    for cn in ("math_anchor_gen", "wikitext_fisher_m1024"):
        f_ex, m_ex = cf.compute_f_exact_tok_fp32(model, adapter, corpora[cn], [0, 1], device=device, target_tokens=8, seed=3)
        assert m_ex["representation"] == "1d_per_neuron_fp64"
        assert f_ex["full"][0]["gate_proj"].ndim == 1
        fisher_by_corpus[cn] = {"F_exact_tok": f_ex}

    res = cf.evaluate_bf16_to_f32_transition_primary_and_cast_sensitivity(
        model, adapter, corpora, fisher_by_corpus, w_anchor, w_target_f32,
        probe_layers=[0, 1], device=device, s_ref_dict=s_ref_dict,
        k_cont=1, k_discrete=1, k_c1=2, k_c2=1, k_fisher_null=2, bisect_steps=10, n_boot=100, seed=42,
    )

    # Primary MUST be continuous (NO BF16 rounding!)
    prim_curv = res["primary"]["curvature"]
    assert prim_curv["null_mode"] == "continuous_no_bf16_rounding"
    assert prim_curv["model_D_fit_meta"]["bf16_rounded"] is False
    assert prim_curv["model_D_fit_meta"]["max_rel_frob_err"] < 1e-5
    assert "B_neuron_cont" in prim_curv["corpora"]["math_anchor_gen"]["nulls"]
    assert "A_bf16" not in prim_curv["corpora"]["math_anchor_gen"]["nulls"]
    assert res["primary"]["diagonal_fisher"]["null_mode"] == "continuous_no_bf16_rounding"

    # Separate sensitivity_bf16_cast MUST be present side-by-side with BF16-rounded nulls & Model D!
    sens = res["sensitivity_bf16_cast"]
    assert sens is not None
    assert sens["cast_norm_audit"]["quantization_residual_frob"] > 0.0
    assert sens["curvature"]["null_mode"] == "bf16_rounded"
    assert sens["curvature"]["model_D_fit_meta"]["bf16_rounded"] is True
    assert "A_bf16" in sens["curvature"]["corpora"]["math_anchor_gen"]["nulls"]
    assert "B_bf16" in sens["curvature"]["corpora"]["math_anchor_gen"]["nulls"]
    assert sens["diagonal_fisher"]["null_mode"] == "bf16_rounded"
    # Primary delta norm is preserved exact native F32, distinct from BF16-cast sensitivity norm!
    assert prim_curv["delta_mlp_frob_norm"] == pytest.approx(sens["cast_norm_audit"]["native_f32_delta_frob"], rel=1e-6)
    assert sens["curvature"]["delta_mlp_frob_norm"] == pytest.approx(sens["cast_norm_audit"]["bf16_cast_delta_frob"], rel=1e-6)

    # Also verify streamed w_target_f32_loader path produces bit-exact matching delta norms!
    res_stream = cf.evaluate_bf16_to_f32_transition_primary_and_cast_sensitivity(
        model, adapter, corpora, fisher_by_corpus, w_anchor, None,
        probe_layers=[0, 1], device=device, s_ref_dict=s_ref_dict,
        k_cont=1, k_discrete=1, k_c1=2, k_c2=1, k_fisher_null=2, bisect_steps=10, n_boot=100, seed=42,
        w_target_f32_loader=lambda: {k: v.clone() for k, v in w_target_f32.items()},
    )
    assert res_stream["primary"]["curvature"]["delta_mlp_frob_norm"] == pytest.approx(prim_curv["delta_mlp_frob_norm"], rel=1e-7)
    assert res_stream["sensitivity_bf16_cast"]["curvature"]["delta_mlp_frob_norm"] == pytest.approx(
        sens["curvature"]["delta_mlp_frob_norm"], rel=1e-7
    )


# ---------------------------------------------------------------------------
# 4. Exact fwAD Directional Fisher vs Central FD-KL, Reverse Autograd & Diagonal Parity + B=4 Gate
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("family", ["qwen2", "llama"])
def test_fwad_matches_central_fd_kl_reverse_autograd_and_diag_accumulator_parity(family: str):
    model, adapter = _make_tiny_model(family, seed=31, n_layers=2)
    device = torch.device("cpu")
    corpora, _ = _make_tiny_frozen_corpora(n_probs=4, seed=31)
    w_all = _extract_all_mlp_weights(adapter)
    shapes = {k: tuple(v.shape) for k, v in w_all.items()}

    # Use a structured "real delta" tangent (mimicking lead transition delta!)
    v_full = cf.build_global_cont_null_tangent(shapes, seed=77, device=device)
    v_layer1, _ = cf.unit_normalize_tangent_dict_fp64({k: v.clone() for k, v in v_full.items() if k[0] == 1}, device=device, in_place=True)

    gate = cf.run_crossfam_stage1c_precision_gates(
        model,
        adapter,
        corpora["math_anchor_gen"],
        test_tangents={"full_model": v_full, "layer1_only": v_layer1},
        device=device,
        eps_grid=(1e-3, 3e-3, 1e-2),
        fd_rel_tol=1e-4,
        plateau_tol=0.01,
        check_plateau=True,
        autograd_rel_tol=1e-4,
        diag_rel_tol=1e-4,
        n_autograd_prefixes=8,
        probe_layers=[0, 1],
        n_diag_tokens=4,
        abort_on_fail=True,
    )
    assert gate["all_passed"] is True
    assert gate["central_fd_kl_vs_fwad"]["by_direction"]["full_model"]["min_rel_err"] < 1e-4
    assert gate["central_fd_kl_vs_fwad"]["by_direction"]["full_model"]["plateau_passed"] is True
    assert gate["central_fd_kl_vs_fwad"]["by_direction"]["layer1_only"]["min_rel_err"] < 1e-4
    assert gate["reverse_autograd_vs_fwad"]["max_dl_rel_err"] < 1e-4
    assert gate["reverse_autograd_vs_fwad"]["max_emp_fisher_rel_err"] < 1e-4
    assert gate["reverse_autograd_vs_fwad"]["corrupted_tangent_negative_check"]["corruption_detected"] is True
    assert gate["diagonal_fisher_accumulator_parity"]["passed"] is True
    assert gate["diagonal_fisher_accumulator_parity"]["max_rel_err"] < 1e-10

    # Verify Stage 1C fails loudly on impossible tolerance
    with pytest.raises(AssertionError, match="Stage 1C Precision Gate FAILED"):
        cf.run_crossfam_stage1c_precision_gates(
            model,
            adapter,
            corpora["math_anchor_gen"],
            test_tangents={"full_model": v_full},
            device=device,
            eps_grid=(0.5,),
            fd_rel_tol=1e-12,
            autograd_rel_tol=1e-12,
            n_autograd_prefixes=2,
            probe_layers=[0, 1],
            abort_on_fail=True,
        )

    # Verify corrupted fwAD (zeroed tangent inside evaluate_tangent_jvp_corpus) FAILS Stage 1C!
    orig_eval = cf.evaluate_tangent_jvp_corpus

    def _zero_jvp_eval(*args, **kwargs):
        res = orig_eval(*args, **kwargs)
        res["dl_seq_problem_macro"] = 0.0
        res["per_problem"]["dl_seq"] = [0.0 for _ in res["per_problem"]["dl_seq"]]
        res["per_problem"]["kappa_emp_tok"] = [0.0 for _ in res["per_problem"]["kappa_emp_tok"]]
        return res

    cf.evaluate_tangent_jvp_corpus = _zero_jvp_eval
    try:
        with pytest.raises(AssertionError, match="Stage 1C Precision Gate FAILED"):
            cf.run_crossfam_stage1c_precision_gates(
                model, adapter, corpora["math_anchor_gen"],
                test_tangents={"full_model": v_full},
                device=device, eps_grid=(1e-3, 3e-3), fd_rel_tol=1e-2, autograd_rel_tol=1e-3,
                n_autograd_prefixes=4, probe_layers=[0, 1], abort_on_fail=True,
            )
    finally:
        cf.evaluate_tangent_jvp_corpus = orig_eval


@pytest.mark.parametrize("family", ["qwen2", "llama"])
def test_jvp_batching_b4_vs_b1_parity_gate_variable_lengths_and_fallback(family: str):
    model, adapter = _make_tiny_model(family, seed=41, n_layers=2)
    device = torch.device("cpu")
    rng = np.random.default_rng(41)
    # Distinct lengths [10, 13, 17, 22] so right-padding & attention_mask are genuinely exercised!
    seqs = [
        cf.FrozenCorpusSequence(f"var_{i}", tuple(rng.integers(2, 60, size=tot).tolist()), prompt_len=5, scored_len=tot - 5)
        for i, tot in enumerate((10, 13, 17, 22))
    ]
    w_all = _extract_all_mlp_weights(adapter)
    v_full = cf.build_global_cont_null_tangent({k: tuple(v.shape) for k, v in w_all.items()}, seed=88, device=device)

    eff_bs, rep = cf.check_jvp_batching_parity_gate(
        model, adapter, seqs, v_full, device=device, pad_token_id=0, max_batch_size=4, rel_tol=1e-3
    )
    assert rep["tested"] is True
    assert rep["has_padding"] is True
    assert rep["passed"] is True
    assert eff_bs == 4
    assert rep["max_rel_kappa_diff"] < 1e-5
    assert rep["rms_logit_diff"] < 1e-5
    assert rep["rms_dz_diff"] < 1e-5

    # Impossible rel_tol triggers loud fallback to B=1
    eff_bs_fb, rep_fb = cf.check_jvp_batching_parity_gate(
        model, adapter, seqs, v_full, device=device, pad_token_id=0, max_batch_size=4, rel_tol=-1.0
    )
    assert rep_fb["passed"] is False
    assert rep_fb["fallback_to_bs1"] is True
    assert eff_bs_fb == 1


def test_inplace_tangent_normalization_reuses_storage_and_resume_with_identity_skip(tmp_path):
    # Verify unit_normalize_tangent_dict_fp64(in_place=True) reuses tensor storage!
    raw = {
        (0, "gate_proj"): torch.randn((8, 6), dtype=torch.float32),
        (0, "down_proj"): torch.randn((6, 8), dtype=torch.float32),
    }
    ptrs_before = {k: v.data_ptr() for k, v in raw.items()}
    v_hat, norm64 = cf.unit_normalize_tangent_dict_fp64(raw, in_place=True)
    assert v_hat is raw
    assert {k: v.data_ptr() for k, v in v_hat.items()} == ptrs_before
    assert norm64 > 0.0
    assert cf.compute_delta_frob_norm_fp64(v_hat) == pytest.approx(1.0, abs=1e-6)

    # Verify atomic per-draw resume + skipping redundant Model D C1 on is_model_d_identity=True!
    model, adapter = _make_tiny_model("qwen2", seed=61, n_layers=2)
    device = torch.device("cpu")
    corpora, _ = _make_tiny_frozen_corpora(n_probs=4, seed=61)
    w_all = _extract_all_mlp_weights(adapter)
    dw = {k: 0.01 * torch.randn_like(v) for k, v in w_all.items()}
    sub_dir = tmp_path / "sub_resume"
    res1 = cf.evaluate_transition_curvature_bundle(
        model, adapter, corpora, w_all, dw, use_bf16_nulls=False, device=device,
        s_ref_dict=dw, is_model_d_identity=True,
        k_cont=1, k_discrete=1, k_c1=2, k_c2=1, n_boot=50, max_batch_size=2,
        seed=61, resume_dir=sub_dir, resume_fp="fp_test_1234", force=False,
    )
    assert res1["model_D_skipped_reason"] == "target_is_model_d_identity_mixed_posttraining_comparator"
    assert res1["model_D_fit_meta"] is None
    assert (sub_dir / "part_real_secant_kl.json").exists()
    assert (sub_dir / "part_null_C1_rademacher_k0.json").exists()
    assert not (sub_dir / "part_model_d_c1_k0.json").exists()

    # Second run resumes bit-exact from per-draw atomic shards!
    res2 = cf.evaluate_transition_curvature_bundle(
        model, adapter, corpora, w_all, dw, use_bf16_nulls=False, device=device,
        s_ref_dict=dw, is_model_d_identity=True,
        k_cont=1, k_discrete=1, k_c1=2, k_c2=1, n_boot=50, max_batch_size=2,
        seed=61, resume_dir=sub_dir, resume_fp="fp_test_1234", force=False,
    )
    assert (
        res2["corpora"]["math_anchor_gen"]["real"]["kappa_true_tok_weighted"]
        == res1["corpora"]["math_anchor_gen"]["real"]["kappa_true_tok_weighted"]
    )

    # Safetensors native dtype assertion check
    cf._assert_expected_safetensors_dtype("BF16", "bfloat16", "Qwen/Qwen2.5-7B")
    cf._assert_expected_safetensors_dtype("F32", "float32", "hkust-nlp/Qwen-2.5-7B-SimpleRL-Zoo")
    with pytest.raises(AssertionError, match="Safetensors native dtype mismatch"):
        cf._assert_expected_safetensors_dtype("BF16", "float32", "hkust-nlp/Qwen-2.5-7B-SimpleRL-Zoo")


# ---------------------------------------------------------------------------
# 5. Exact C1 Sign-Flip Null Convergence to v^T diag(F) v + R_off & delta_rho
# ---------------------------------------------------------------------------

def test_c1_sign_flip_null_converges_to_exact_diag_fisher_and_r_off_delta_rho():
    model, adapter = _make_tiny_model("qwen2", seed=51, n_layers=2)
    device = torch.device("cpu")
    # Single-token exact sequence so we can compute exact analytical true diag(F) = sum_y p_y (grad_y)^2!
    seq = cf.FrozenCorpusSequence("exact1", token_ids=(5, 11, 17, 23, 29), prompt_len=4, scored_len=1)

    # Restrict tangent to layer 1 down_proj so exact per-class Fisher diagonal is super fast (<0.5s)
    w_down = adapter.layers[1].mlp.down_proj.weight
    gen = torch.Generator().manual_seed(52)
    dw_raw = {(1, "down_proj"): torch.randn(w_down.shape, generator=gen, dtype=torch.float32)}
    v_hat, _ = cf.unit_normalize_tangent_dict_fp64(dw_raw, device=device)

    # Compute exact true diagonal Fisher F_diag = sum_y p(y|x) * (d log p(y|x) / dW)^2 via autograd
    for p in model.parameters():
        p.requires_grad_(False)
        p.grad = None
    w_down.requires_grad_(True)
    ids_t = torch.tensor([seq.token_ids[:4]], dtype=torch.long, device=device)
    with torch.no_grad():
        logits0 = model(input_ids=ids_t).logits[0, -1, :].to(torch.float64)
        probs0 = F.softmax(logits0, dim=-1)
    f_diag_exact = torch.zeros_like(w_down, dtype=torch.float64)
    for y_cls in range(logits0.numel()):
        p_y = float(probs0[y_cls].item())
        if p_y < 1e-12:
            continue
        w_down.grad = None
        out_logits = model(input_ids=ids_t).logits[0, -1, :].to(torch.float64)
        loss_y = -F.log_softmax(out_logits, dim=-1)[y_cls]
        loss_y.backward()
        g64 = w_down.grad.detach().to(torch.float64)
        f_diag_exact += p_y * (g64 * g64)
    w_down.requires_grad_(False)
    w_down.grad = None

    v64 = v_hat[(1, "down_proj")].to(torch.float64)
    exact_v_diag_f_v = float(torch.sum(f_diag_exact * v64 * v64).item())

    # Evaluate K=40 Rademacher C1 sign-flip draws via fwAD and verify mean converges closely to exact v^T diag(F) v!
    c1_kappas = []
    for k in range(40):
        v_c1 = cf.build_rademacher_c1_tangent(dw_raw, seed=900 + k, device=device)
        # Verify exact entrywise magnitude preservation (no rerounding!)
        assert torch.allclose(v_c1[(1, "down_proj")].abs(), v_hat[(1, "down_proj")].abs(), atol=1e-6)
        r_c1 = cf.evaluate_tangent_jvp_corpus(model, adapter, [seq], v_c1, device=device, max_batch_size=1)
        c1_kappas.append(float(r_c1["kappa_true_tok_weighted"]))
    mc_mean = float(np.mean(c1_kappas))
    rel_err = abs(mc_mean - exact_v_diag_f_v) / max(exact_v_diag_f_v, 1e-12)
    assert rel_err < 0.08, f"C1 MC mean {mc_mean:.6e} deviated from exact v^T diag(F) v {exact_v_diag_f_v:.6e} (rel_err={rel_err:.4f})"

    # Verify exact R_off, math_over_wiki_kappa_ratio, math_over_wiki_R_off_ratio, and delta_rho computation
    corpora, _ = _make_tiny_frozen_corpora(n_probs=4, seed=55)
    w_all = _extract_all_mlp_weights(adapter)
    # Build aligned delta: amplify neurons proportional to F_exact_tok so rho_diag > 0 and delta_rho > 0!
    f_math, _ = cf.compute_f_exact_tok_fp32(model, adapter, corpora["math_anchor_gen"], [0, 1], device=device, target_tokens=16, seed=1)
    f_wiki, _ = cf.compute_f_exact_tok_fp32(model, adapter, corpora["wikitext_fisher_m1024"], [0, 1], device=device, target_tokens=16, seed=2)
    n_math = cf.param_fisher_to_neuron_fisher(f_math["full"])
    dw_aligned: Dict[Tuple[int, str], torch.Tensor] = {}
    for li in (0, 1):
        for p in cf.PROJECTIONS:
            scale_p = torch.tensor(np.sqrt(n_math[li][p] / (np.mean(n_math[li][p]) + 1e-12)), dtype=torch.float32)
            base_noise = 0.01 * torch.ones_like(w_all[(li, p)])
            dw_aligned[(li, p)] = base_noise * (scale_p.unsqueeze(1) if p != "down_proj" else scale_p.unsqueeze(0))

    curv = cf.evaluate_transition_curvature_bundle(
        model, adapter, corpora, w_all, dw_aligned, use_bf16_nulls=False, device=device,
        k_cont=1, k_discrete=1, k_c1=3, k_c2=1, n_boot=100, seed=55,
    )
    assert "coordinate_coherence_vs_diag_fisher" in curv["corpora"]["math_anchor_gen"]
    assert "math_over_wiki_kappa_ratio" in curv["domain_selectivity"]["math_anchor_gen_over_wiki"]
    assert "math_over_wiki_R_off_ratio" in curv["domain_selectivity"]["math_anchor_gen_over_wiki"]
    r_off_val = curv["corpora"]["math_anchor_gen"]["coordinate_coherence_vs_diag_fisher"]["tok_weighted"]["point"]
    k_real = curv["corpora"]["math_anchor_gen"]["real"]["kappa_true_tok_weighted"]
    k_c1 = curv["corpora"]["math_anchor_gen"]["nulls"]["C1_rademacher"]["kappa_true_tok_weighted"]["mean"]
    assert r_off_val == pytest.approx(k_real / k_c1, rel=1e-6)

    w_probe = {l: {p: w_all[(l, p)] for p in cf.PROJECTIONS} for l in (0, 1)}
    dw_probe = {l: {p: dw_aligned[(l, p)] for p in cf.PROJECTIONS} for l in (0, 1)}
    fisher_eval = cf.evaluate_diagonal_fisher_alignment(
        {"math_anchor_gen": {"F_exact_tok": f_math}, "wikitext_fisher_m1024": {"F_exact_tok": f_wiki}},
        w_probe, dw_probe, [0, 1], use_bf16_nulls=False, k_null=4, seed=55, device=device,
    )
    g_blk = fisher_eval["by_estimator"]["F_exact_tok"]["per_corpus"]["math_anchor_gen"]["global"]
    assert g_blk["rho_diag"] > 0.95
    assert g_blk["delta_rho_vs_null_A"] == pytest.approx(g_blk["rho_diag"] - g_blk["rho_diag_null_A"]["mean"], abs=1e-12)
    assert g_blk["delta_rho_vs_null_A"] > 0.5
    for p in cf.PROJECTIONS:
        p_blk = fisher_eval["by_estimator"]["F_exact_tok"]["per_corpus"]["math_anchor_gen"]["per_projection"][p]
        assert p_blk["rho_diag"] > 0.90
        assert p_blk["delta_rho_vs_null_A"] == pytest.approx(p_blk["rho_diag"] - p_blk["rho_diag_null_A"]["mean"], abs=1e-12)


# ---------------------------------------------------------------------------
# 6. Split-Half Spearman-Brown Reliability Gate (`r_SB >= 0.75`) & Verdicts
# ---------------------------------------------------------------------------

def test_split_half_spearman_brown_reliability_gate_and_verdict_branches():
    rng = np.random.default_rng(123)
    signal = rng.normal(size=512)

    # High-reliability case: strongly correlated halves -> r_SB >= 0.75 -> valid
    ha_good = {0: signal + 0.1 * rng.normal(size=512), 1: signal + 0.1 * rng.normal(size=512)}
    hb_good = {0: signal + 0.1 * rng.normal(size=512), 1: signal + 0.1 * rng.normal(size=512)}
    rel_good = cf.split_half_spearman_brown_reliability(ha_good, hb_good, r_sb_threshold=0.75)
    assert rel_good["validity_gate_passed"] is True
    assert rel_good["reliability_status"] == "valid"
    assert rel_good["SB_of_mean_layer_r_half"] > 0.90

    # Low-reliability case: noisy independent halves -> r_SB < 0.75 -> inconclusive_low_r_sb
    ha_bad = {0: rng.normal(size=512), 1: rng.normal(size=512)}
    hb_bad = {0: rng.normal(size=512), 1: rng.normal(size=512)}
    rel_bad = cf.split_half_spearman_brown_reliability(ha_bad, hb_bad, r_sb_threshold=0.75)
    assert rel_bad["validity_gate_passed"] is False
    assert rel_bad["reliability_status"] == "inconclusive_low_r_sb"

    # Synthetic verdict branch checks covering ALL 4 pre-registered outcomes
    def _mock_curv(r_off: float, ci_lo: float, mw_k: float, mw_r: float):
        return {
            "corpora": {
                "math_anchor_gen": {
                    "coordinate_coherence_vs_diag_fisher": {
                        "tok_weighted": {"point": r_off, "ci95": [ci_lo, r_off * 1.5]}
                    }
                }
            },
            "domain_selectivity": {
                "math_anchor_gen_over_wiki": {
                    "math_over_wiki_kappa_ratio": {"tok_weighted": {"point": mw_k}},
                    "math_over_wiki_R_off_ratio": {"tok_weighted": {"point": mw_r}},
                }
            },
        }

    def _mock_fisher(delta_rho: float, math_ok: bool, wiki_ok: bool):
        return {
            "split_half_reliability": {
                "math_anchor_gen": {"F_exact_tok": {"validity_gate_passed": math_ok, "SB_of_mean_layer_r_half": 0.9 if math_ok else 0.5}},
                "wikitext_fisher_m1024": {"F_exact_tok": {"validity_gate_passed": wiki_ok, "SB_of_mean_layer_r_half": 0.85 if wiki_ok else 0.62}},
            },
            "by_estimator": {
                "F_exact_tok": {
                    "per_corpus": {
                        "math_anchor_gen": {
                            "global": {"rho_diag": delta_rho + 0.01, "delta_rho_vs_null_A": delta_rho}
                        }
                    }
                }
            },
        }

    # 1a. Trap 1 regression: Low WikiText r_SB MUST NOT veto primary REPLICATED!
    #     Instead, wiki_diag_reliability_status is stamped separately as "inconclusive_low_r_sb".
    v_wiki_low = cf.classify_crossfam_verdict(
        "qwen25_7b", True, "qwen25_base_to_orz",
        _mock_curv(500.0, 200.0, 20.0, 80.0), _mock_fisher(0.15, True, False),
    )
    assert v_wiki_low["verdict"] == "REPLICATED"
    assert v_wiki_low["wiki_diag_reliability_status"] == "inconclusive_low_r_sb"
    assert v_wiki_low["metric_gate_status"]["wiki_diagonal_fisher_and_domain_partials"] == "inconclusive_low_r_sb"
    assert v_wiki_low["metric_gate_status"]["math_diagonal_fisher_delta_rho"] == "valid"

    # 1b. Low MATH r_SB (or failed Stage 1C) DOES stamp INCONCLUSIVE_LOW_RELIABILITY
    v_inc_math = cf.classify_crossfam_verdict(
        "qwen25_7b", True, "qwen25_base_to_orz",
        _mock_curv(500.0, 200.0, 20.0, 80.0), _mock_fisher(0.15, False, True),
    )
    assert v_inc_math["verdict"] == "INCONCLUSIVE_LOW_RELIABILITY"
    v_inc_s1c = cf.classify_crossfam_verdict(
        "qwen25_7b", False, "qwen25_base_to_orz",
        _mock_curv(500.0, 200.0, 20.0, 80.0), _mock_fisher(0.15, True, True),
    )
    assert v_inc_s1c["verdict"] == "INCONCLUSIVE_LOW_RELIABILITY"

    # 2a. All 3 core criteria pass + RL >> Mixed Instruct -> REPLICATED + STRONGER_THAN_MIXED_INSTRUCT
    v_rep_strong = cf.classify_crossfam_verdict(
        "qwen25_7b", True, "qwen25_base_to_orz",
        _mock_curv(500.0, 200.0, 20.0, 80.0), _mock_fisher(0.15, True, True),
        comparator_curvature=_mock_curv(1.2, 0.9, 1.1, 1.1),
        comparator_fisher_eval=_mock_fisher(-0.20, True, True),
    )
    assert v_rep_strong["verdict"] == "REPLICATED"
    assert v_rep_strong["vs_mixed_instruct_comparator"] == "STRONGER_THAN_MIXED_INSTRUCT"

    # 2b. Trap 2 regression: Strong mixed SFT+DPO+RLVR Instruct comparator MUST NOT veto REPLICATED!
    #     Primary verdict remains REPLICATED while secondary sub-verdict reports COMPARABLE_TO_MIXED_INSTRUCT.
    v_rep_comp = cf.classify_crossfam_verdict(
        "qwen25_7b", True, "qwen25_base_to_simplerl",
        _mock_curv(500.0, 200.0, 20.0, 80.0), _mock_fisher(0.15, True, True),
        comparator_curvature=_mock_curv(250.0, 150.0, 10.0, 40.0),
        comparator_fisher_eval=_mock_fisher(0.18, True, True),
    )
    assert v_rep_comp["verdict"] == "REPLICATED"
    assert v_rep_comp["vs_mixed_instruct_comparator"] == "COMPARABLE_TO_MIXED_INSTRUCT"

    # 3. Fails both R_off and delta_rho -> FALSIFIED
    v_fal = cf.classify_crossfam_verdict(
        "llama31_tulu3_8b", True, "tulu3_dpo_to_rlvr",
        _mock_curv(1.1, 0.8, 0.9, 1.0), _mock_fisher(-0.10, True, True),
    )
    assert v_fal["verdict"] == "FALSIFIED"

    # 4. Mixed signal (high R_off but negative delta_rho) -> PARTIAL_OR_MIXED
    v_mix = cf.classify_crossfam_verdict(
        "llama31_tulu3_8b", True, "tulu3_dpo_to_rlvr",
        _mock_curv(50.0, 20.0, 5.0, 10.0), _mock_fisher(-0.05, True, True),
    )
    assert v_mix["verdict"] == "PARTIAL_OR_MIXED"

    # 5. Guard against None/non-finite point estimates cleanly (no TypeError crash!)
    v_none = cf.classify_crossfam_verdict(
        "llama31_tulu3_8b", True, "tulu3_dpo_to_rlvr",
        _mock_curv(float("nan"), 1.0, 10.0, 10.0), _mock_fisher(0.15, True, True),
    )
    assert v_none["verdict"] == "INCONCLUSIVE_LOW_RELIABILITY"


# ---------------------------------------------------------------------------
# 7. Frozen Single Scoring Support Invariance & Disjoint Fresh n=64 GSM8K Set
# ---------------------------------------------------------------------------

def test_frozen_scoring_support_invariance_and_fresh_gsm8k_disjointness():
    fresh64 = cf.select_fresh_disjoint_gsm8k_indices(total_size=1319, n_select=64, seed=cf.DEFAULT_FRESH_GSM8K_SEED)
    assert len(fresh64) == 64
    assert len(set(fresh64)) == 64
    assert set(fresh64).isdisjoint(set(cf.V6_GSM8K_64_INDICES))
    assert set(fresh64).isdisjoint(set(cf.V6_GSM8K_128_INDICES))
    # Deterministic reproducibility
    assert fresh64 == cf.select_fresh_disjoint_gsm8k_indices(total_size=1319, n_select=64, seed=cf.DEFAULT_FRESH_GSM8K_SEED)

    # Frozen scoring support built from anchor does NOT depend on any target arm!
    corpora_arm1, meta1 = _make_tiny_frozen_corpora(n_probs=6, seed=99)
    corpora_arm2, meta2 = _make_tiny_frozen_corpora(n_probs=6, seed=99)
    assert meta1["frozen_support_sha256"] == meta2["frozen_support_sha256"]
    cf.assert_frozen_scoring_support_invariance(corpora_arm1, corpora_arm2)

    # Any drift in even 1 token or scored_len MUST fail loudly!
    drifted = dict(corpora_arm2)
    seq0 = drifted["math_anchor_gen"][0]
    drifted["math_anchor_gen"] = [
        cf.FrozenCorpusSequence(seq0.problem_id, seq0.token_ids[:-1], seq0.prompt_len, seq0.scored_len - 1)
    ] + list(drifted["math_anchor_gen"][1:])
    with pytest.raises(AssertionError, match="differs"):
        cf.assert_frozen_scoring_support_invariance(corpora_arm1, drifted)
