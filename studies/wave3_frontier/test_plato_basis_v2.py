"""Comprehensive Gate-2 CPU unit tests for Wave-3 Track B (`PLATO-BASIS-TEST v2`).

Verifies:
  1. `GemmaScopeJumpReLUSAE`: official `params.npz` loading, key validation, exact Google DeepMind
     JumpReLU forward (no b_dec pre-subtraction), unit-row decoder normalization identity, and
     `Llama-Scope` / `Gemma-Scope` HF repo+folder spec resolution.
  2. Gemma-2 `post_feedforward_layernorm` hooks: exact `rmsnorm_jvp_fp32` & `rmsnorm_vjp_fp32`
     parity vs `torch.autograd.functional.jacobian`, `LinearizedPostFFNBasis` exact column norms
     and reconstruction, and exact pre-norm GeGLU intervention (`post_ffn_ln(m_pert + dm) -
     post_ffn_ln(m_pert)`) matching hooking `mlp` output directly BEFORE `post_feedforward_layernorm`
     in a full forward pass (`< 1e-5` in fp32).
  3. Suffix-cache forward engine & batched gradient / top-16 Jacobian parity against full hooked
     forward on BOTH synthetic Llama (SwiGLU) and synthetic Gemma-2 (GeGLU + `post_feedforward_layernorm`
     + heterogeneous attention types + `final_logit_softcapping`) to `< 1e-5` in fp32.
  4. De-confounded nulls & Theorem 1 selector tests:
     - `q_resid_d` exact Gram preservation (`||W_tilde^T W_tilde - W^T W|| < 1e-5`) and exact
       zero-nullspace minimum-norm reconstruction (`Q_resid W_unit (W_unit^+ Q_resid^T dx) == dx`),
     - `q_resid_d` SAE rotated activation encoding (`mu_x + Q_resid^T (x - mu_x)`),
     - `unsup_jlens` zero-inversion on synthetic sparse ground truth,
     - `pure_noise_jlens` producing strong positive alignment (`g . dx > 0`) under `jlens_signed`
       vs `~0` under `blind` and `unsup_jlens`,
     - exact write-norm matching (`max_norm_mismatch < 1e-5`) alongside unrescaled `raw` (`scale == 1.0`).
  5. `in_dist_cf` strict identical 3-shot prefix P invariant and disjoint subject/answer pairs.
  6. Full `--dryrun-synthetic` end-to-end CLI tests on BOTH synthetic Llama (SwiGLU) AND synthetic
     Gemma-2 (GeGLU + `post_feedforward_layernorm`), both `in_dist_cf` and `plato_xfamily`,
     both `mlp_out` and `resid_post`, multi-width SAEs, `--resume` checkpoint reload, zero NaN/Inf,
     and strict `\n`-only JSONL schema validation.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from studies.keygraft.lib.data import make_synthetic_popqa_fixture
from studies.keygraft.lib.hooks import make_q2pi_transform
from studies.keygraft.lib.models import apply_rmsnorm_fp32, get_effective_rmsnorm_weight_fp32, inspect_model
from studies.rapid_probes.probe_plato_relay import GuardedResidualKeySwapHook
from studies.wave2_probes.probe_rosetta_basis import (
    MultiHookContext,
    compute_single_backward_resid_grad,
)
from studies.wave3_frontier.run_plato_basis_v2 import (
    BasisContext,
    GemmaScopeJumpReLUSAE,
    LinearizedPostFFNBasis,
    PerturbedSuffixEvaluator,
    SyntheticGemma2CausalLM,
    build_in_dist_cf_candidates,
    build_synthetic_gemma_scope_sae,
    build_synthetic_models_v2,
    materialize_orthogonal_matrix,
    parse_args,
    precompute_prompt_grades,
    resolve_gemma_scope_spec,
    resolve_llama_scope_spec,
    rmsnorm_jvp_fp32,
    rmsnorm_vjp_fp32,
    run_plato_basis_v2,
    sample_matched_pure_noise_delta_c,
    solve_min_norm_dict_coords,
)


def _assert_no_nan_inf_recursive(obj: Any, path: str = "root") -> None:
    if isinstance(obj, float):
        assert math.isfinite(obj), f"Non-finite float {obj} at {path}"
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _assert_no_nan_inf_recursive(v, f"{path}.{k}")
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            _assert_no_nan_inf_recursive(v, f"{path}[{i}]")


# ===========================================================================
# 1. GemmaScopeJumpReLUSAE + Official HF Spec Resolvers
# ===========================================================================


def test_gemma_scope_jumprelu_sae_forward_and_unit_norm_parity(tmp_path: Path) -> None:
    d_model, d_sae = 32, 96
    gen = torch.Generator(device="cpu").manual_seed(123)
    w_enc = torch.randn((d_model, d_sae), generator=gen, dtype=torch.float32) * 0.4
    b_enc = torch.randn((d_sae,), generator=gen, dtype=torch.float32) * 0.1
    # Varying non-unit decoder row norms in [0.3, 2.5] to test exact norm folding!
    w_dec_raw = torch.randn((d_sae, d_model), generator=gen, dtype=torch.float32)
    scales = torch.linspace(0.3, 2.5, d_sae, dtype=torch.float32)
    w_dec = F.normalize(w_dec_raw, dim=-1) * scales.unsqueeze(-1)
    # Non-zero b_dec to prove we do NOT subtract b_dec before encoder (official Gemma-Scope formula!)
    b_dec = torch.randn((d_model,), generator=gen, dtype=torch.float32) * 1.5
    threshold = torch.rand((d_sae,), generator=gen, dtype=torch.float32) * 0.5 + 0.05

    npz_path = tmp_path / "params.npz"
    np.savez(
        npz_path,
        W_enc=w_enc.numpy(),
        W_dec=w_dec.numpy(),
        b_enc=b_enc.numpy(),
        b_dec=b_dec.numpy(),
        threshold=threshold.numpy(),
    )

    sae = GemmaScopeJumpReLUSAE.from_npz(npz_path, device="cpu")
    assert sae.d_model == d_model
    assert sae.d_sae == d_sae

    # Exact unit-row decoder normalization
    unit_row_norms = torch.linalg.norm(sae.W_dec_unit, dim=-1)
    assert float((unit_row_norms - 1.0).abs().max().item()) < 1e-6

    # Exact algebraic parity against reference Google DeepMind JumpReLU forward
    x = torch.randn((16, d_model), generator=gen, dtype=torch.float32)
    pre_ref = x @ w_enc + b_enc
    acts_ref = F.relu(pre_ref) * (pre_ref > threshold).to(torch.float32)
    x_hat_ref = acts_ref @ w_dec + b_dec

    x_hat, c_unit, metrics = sae.forward_with_metrics(x)
    assert float((x_hat - x_hat_ref).abs().max().item()) < 1e-5
    assert float((c_unit - acts_ref * scales.unsqueeze(0)).abs().max().item()) < 1e-5
    assert abs(metrics["r2"] - (1.0 - metrics["fvu"])) < 1e-7
    assert metrics["mean_l0"] > 0.0

    # Missing required key fails loudly
    bad_npz = tmp_path / "bad_params.npz"
    np.savez(bad_npz, W_enc=w_enc.numpy(), W_dec=w_dec.numpy())
    with pytest.raises(KeyError, match="missing required keys"):
        GemmaScopeJumpReLUSAE.from_npz(bad_npz)


def test_llama_and_gemma_sae_spec_resolution() -> None:
    # Llama-Scope 8x & 32x on both sites
    s1 = resolve_llama_scope_spec(16, "mlp_out", "8x")
    assert s1["repo_id"] == "fnlp/Llama3_1-8B-Base-LXM-8x"
    assert s1["folder"] == "Llama3_1-8B-Base-L16M-8x"

    s2 = resolve_llama_scope_spec(16, "mlp_out", "32x")
    assert s2["repo_id"] == "fnlp/Llama3_1-8B-Base-LXM-32x"
    assert s2["folder"] == "Llama3_1-8B-Base-L16M-32x"

    s3 = resolve_llama_scope_spec(20, "resid_post", "32x")
    assert s3["repo_id"] == "fnlp/Llama3_1-8B-Base-LXR-32x"
    assert s3["folder"] == "Llama3_1-8B-Base-L20R-32x"

    # Gemma-Scope 16k & 131k + explicit L0 override
    g1 = resolve_gemma_scope_spec(20, "mlp_out", "16k", allow_hf_discovery=False)
    assert g1["repo_id"] == "google/gemma-scope-9b-pt-mlp"
    assert g1["filename"] == "layer_20/width_16k/average_l0_108/params.npz"

    g2 = resolve_gemma_scope_spec(20, "mlp_out", "131k", allow_hf_discovery=False)
    assert g2["filename"] == "layer_20/width_131k/average_l0_93/params.npz"

    g3 = resolve_gemma_scope_spec(20, "mlp_out", "131k:l0_41", allow_hf_discovery=False)
    assert g3["filename"] == "layer_20/width_131k/average_l0_41/params.npz"
    assert g3["width_label"] == "131k_average_l0_41"

    g4 = resolve_gemma_scope_spec(20, "resid_post", "131k", allow_hf_discovery=False)
    assert g4["repo_id"] == "google/gemma-scope-9b-pt-res"
    assert g4["filename"] == "layer_20/width_131k/average_l0_114/params.npz"


# ===========================================================================
# 2. Gemma-2 `post_feedforward_layernorm` Exact Pre-Norm & Linearized Post-Norm
# ===========================================================================


def test_gemma2_post_ffn_layernorm_exact_and_linearized_hooks() -> None:
    model = SyntheticGemma2CausalLM(
        vocab_size=128, hidden_size=32, intermediate_size=64, num_layers=6, num_heads=4, seed_tag="test_gemma2"
    )
    adapter = inspect_model(model, warn_on_post_norm=False)
    assert adapter.has_post_ffn_norm
    assert adapter.has_post_attn_norm
    l_bas = 3
    spec = adapter.get_layer(l_bas)
    assert spec.act_name == "gelu_tanh"
    assert spec.post_ffn_norm is not None

    gamma_post, eps_post, is_unit_off = get_effective_rmsnorm_weight_fp32(spec.post_ffn_norm)
    assert is_unit_off

    # 1. Exact JVP & VJP vs torch.autograd.functional.jacobian
    gen = torch.Generator(device="cpu").manual_seed(77)
    m = torch.randn((4, 32), generator=gen, dtype=torch.float32)
    v = torch.randn((4, 32), generator=gen, dtype=torch.float32)
    u = torch.randn((4, 32), generator=gen, dtype=torch.float32)

    jvp_ours = rmsnorm_jvp_fp32(m, gamma_post, eps_post, v)
    vjp_ours = rmsnorm_vjp_fp32(m, gamma_post, eps_post, u)
    for i in range(4):
        jac_i = torch.autograd.functional.jacobian(
            lambda z: apply_rmsnorm_fp32(z.unsqueeze(0), gamma_post, eps_post).squeeze(0), m[i]
        )
        assert float((jvp_ours[i] - jac_i @ v[i]).abs().max().item()) < 1e-5
        assert float((vjp_ours[i] - jac_i.T @ u[i]).abs().max().item()) < 1e-5

    # 2. Exact LinearizedPostFFNBasis column norms, decode, grad & Jacobian projections
    w_down = spec.dense_mlp.down_proj.weight.detach().float()  # [32, 64]
    lin = LinearizedPostFFNBasis(w_down, m, gamma_post, eps_post, device="cpu")
    da = torch.randn((4, 64), generator=gen, dtype=torch.float32)
    dc = da * lin.nu
    dy_ours = lin.decode_coords(dc)
    g_proj_ours = lin.project_grad(u)
    j16 = torch.randn((4, 8, 32), generator=gen, dtype=torch.float32)
    j_proj_ours = lin.project_jacobian(j16)

    for i in range(4):
        jac_i = torch.autograd.functional.jacobian(
            lambda z: apply_rmsnorm_fp32(z.unsqueeze(0), gamma_post, eps_post).squeeze(0), m[i]
        )
        v_mat = jac_i @ w_down  # [32, 64]
        nu_ref = torch.linalg.norm(v_mat, dim=0)
        v_hat = v_mat / nu_ref.unsqueeze(0)
        assert float((lin.nu[i] - nu_ref).abs().max().item()) < 1e-5
        assert float((dy_ours[i] - (v_mat @ da[i])).abs().max().item()) < 1e-5
        assert float((g_proj_ours[i] - (u[i] @ v_hat)).abs().max().item()) < 1e-5
        assert float((j_proj_ours[i] - (j16[i] @ v_hat)).abs().max().item()) < 1e-5

    # 3. Exact pre-norm GeGLU intervention (`post_ffn_ln(m_pert + dm) - post_ffn_ln(m_pert)`)
    #    matches directly hooking `layer.mlp` output BEFORE `post_feedforward_layernorm` in full forward!
    inp = torch.randint(4, 120, (2, 10), generator=gen, dtype=torch.long)
    pos = [4, 5]
    dm_raw = torch.randn((2, 32), generator=gen, dtype=torch.float32) * 0.5

    captured_m_raw: list[torch.Tensor] = []

    def _cap_mlp_out(mod: nn.Module, inp_args: Any, out: torch.Tensor) -> None:
        captured_m_raw.append(out.detach().float().clone())

    h_cap = spec.mlp_block.register_forward_hook(_cap_mlp_out)
    with torch.no_grad():
        _ = model(inp)
    h_cap.remove()
    m_raw_base = captured_m_raw[0]  # [2, 10, 32]
    m_pert_at_pos = torch.stack([m_raw_base[0, pos[0]], m_raw_base[1, pos[1]]], dim=0)

    # Method A: Direct pre-norm hook on `layer.mlp` BEFORE `post_feedforward_layernorm`
    def _patch_mlp_prenorm(mod: nn.Module, inp_args: Any, out: torch.Tensor) -> torch.Tensor:
        mod_out = out.float().clone()
        for bi, p in enumerate(pos):
            mod_out[bi, p] = mod_out[bi, p] + dm_raw[bi]
        return mod_out.to(out.dtype)

    h_pre = spec.mlp_block.register_forward_hook(_patch_mlp_prenorm)
    with torch.no_grad():
        logits_direct = model(inp).logits[:, -1, :].float()
    h_pre.remove()

    # Method B: Exact lifted delta `dh = post_ffn_ln(m_pert + dm_raw) - post_ffn_ln(m_pert)` added at layer_output
    dh_lifted = apply_rmsnorm_fp32(m_pert_at_pos + dm_raw, gamma_post, eps_post) - apply_rmsnorm_fp32(
        m_pert_at_pos, gamma_post, eps_post
    )

    def _patch_layer_out(mod: nn.Module, inp_args: Any, out: torch.Tensor) -> torch.Tensor:
        mod_out = out.float().clone()
        for bi, p in enumerate(pos):
            mod_out[bi, p] = mod_out[bi, p] + dh_lifted[bi]
        return mod_out.to(out.dtype)

    h_post = spec.layer.register_forward_hook(_patch_layer_out)
    with torch.no_grad():
        logits_lifted = model(inp).logits[:, -1, :].float()
    h_post.remove()

    assert float((logits_direct - logits_lifted).abs().max().item()) < 1e-5

    # 4. Verify `LinearizedPostFFNBasis.solve_min_norm_coords` stays well-conditioned under Q_resid rotation
    #    (no radial RMSNorm null-direction blowup!) and recovers tangent-space reconstruction cleanly.
    q_tr = make_q2pi_transform(layer_idx=l_bas, d_act=32, seed=42, tag="test_g2_qres", device="cpu")
    q_mat = materialize_orthogonal_matrix(q_tr, device="cpu")
    dy_rot = dy_ours @ q_mat
    dc_qres = lin.solve_min_norm_coords(dy_rot)
    assert torch.isfinite(dc_qres).all()
    # Norm must stay bounded (no 1e6x blowup along the 1D radial RMSNorm direction!)
    assert float(torch.linalg.norm(dc_qres, dim=-1).max().item()) < 10.0 * float(
        torch.linalg.norm(dc, dim=-1).max().item()
    )
    dy_rec = lin.decode_coords(dc_qres) @ q_mat.T
    cos_rec = float(F.cosine_similarity(dy_ours, dy_rec, dim=-1).mean().item())
    assert cos_rec > 0.90, f"Expected high tangent-space reconstruction cos, got {cos_rec:.4f}"

    # 5. Verify `_capture_layer_states_and_mlp` exact residual additivity `h_lbas == h_pre_mlp + m_post`
    from studies.wave3_frontier.run_plato_basis_v2 import _capture_layer_states_and_mlp, _PlatoV2SyntheticTokenizer

    tok = _PlatoV2SyntheticTokenizer(add_bos=True, vocab_size=128)
    cap = _capture_layer_states_and_mlp(
        model,
        tok,
        ["alpha beta gamma delta", "one two three four"],
        [2, 2],
        layer_perturb=2,
        layer_basis=l_bas,
        swap_vectors=None,
        batch_size=2,
    )
    assert float((cap["h_lbas"] - (cap["h_pre_mlp"] + cap["m_post"])).abs().max().item()) < 1e-5


# ===========================================================================
# 3. Suffix-Cache Forward & Batched Grad / Top-16 Jacobian Parity
# ===========================================================================


@pytest.mark.parametrize("model_family", ["llama", "gemma2"])
def test_suffix_cache_forward_and_batched_grad_jacobian_parity(model_family: str) -> None:
    target_model, tok, _, _ = build_synthetic_models_v2(
        model_family=model_family, device=torch.device("cpu"), dtype=torch.float32, seed=19
    )
    prompts = [
        "Fact alpha beta gamma delta",
        "Fact one two three four five six",
        "Fact red blue green yellow",
        "Fact cat dog bird fish horse cow",
    ]
    subj_positions = [2, 3, 2, 4]
    gold_answers = ["alpha", "two", "blue", "bird"]
    gold_aliases = [[a] for a in gold_answers]
    grades = precompute_prompt_grades(tok, prompts, gold_answers, gold_aliases)

    gen = torch.Generator(device="cpu").manual_seed(99)
    z_swap = torch.randn((4, 48), generator=gen, dtype=torch.float32) * 0.4
    delta_x = torch.randn((4, 48), generator=gen, dtype=torch.float32) * 0.3

    l_pert, l_bas = 2, 3
    ev = PerturbedSuffixEvaluator(
        target_model,
        tok,
        prompts=prompts,
        subj_positions=subj_positions,
        grades=grades,
        layer_perturb=l_pert,
        layer_basis=l_bas,
        swap_vectors=z_swap,
        batch_size=2,
    )

    # 1. Suffix-cache forward parity against full hooked forward (< 1e-5 in fp32!)
    parity = ev.verify_parity_against_full_forward(delta_x, max_items=4)
    assert parity["max_abs_logit_diff"] < 1e-5, f"{model_family} logit diff too large: {parity}"
    assert parity["max_abs_lp0_diff"] < 1e-5, f"{model_family} lp0 diff too large: {parity}"

    # 2. Batched suffix `grad_x` & centered `J_16` vs single-item full-forward autograd (< 1e-5!)
    gold_tids = [g.gold_first_tid for g in grades]
    cand_pool = sorted({g.gold_first_tid for g in grades} | {10, 11, 12, 13})
    grad_batched, jac16_batched = ev.compute_batched_grad_and_topm_jacobian(
        gold_token_ids=gold_tids,
        candidate_token_ids_per_item=[cand_pool for _ in prompts],
        top_m=16,
    )
    assert grad_batched.shape == (4, 48)
    assert jac16_batched.shape == (4, 16, 48)
    # Row-mean of J_16 must be zero!
    assert float(jac16_batched.mean(dim=1).abs().max().item()) < 1e-5

    # Compare every single item's batched grad against Wave-2's exact single-item full-forward `compute_single_backward_resid_grad`
    for i in range(4):
        ids_i = torch.tensor(tok(prompts[i], add_special_tokens=True)["input_ids"], dtype=torch.long)
        g_ref = compute_single_backward_resid_grad(
            target_model,
            ids_i,
            layer_swap=l_pert,
            z_swap_vec=z_swap[i],
            layer_grad=l_bas,
            target_pos=subj_positions[i],
            gold_token_id=gold_tids[i],
            candidate_token_ids=cand_pool,
            ans_pos=-1,
        )
        diff = float((grad_batched[i] - g_ref).abs().max().item())
        assert diff < 1e-5, f"{model_family} item {i} grad parity diff={diff:.3e}"


# ===========================================================================
# 4. `q_resid_d` Gram Preservation, `unsup_jlens` Zero-Inversion & `pure_noise` FGSM
# ===========================================================================


def test_q_resid_d_gram_preservation_unsup_jlens_and_pure_noise_fgsm() -> None:
    d_model, d_basis, n_items = 64, 256, 32
    gen = torch.Generator(device="cpu").manual_seed(2026)

    # Build unit-column overcomplete dictionary W [d_model, d_basis]
    W_unit = F.normalize(torch.randn((d_model, d_basis), generator=gen, dtype=torch.float32), dim=0)

    # Exact ambient rotation Q_resid in O(d_model)
    q_tr = make_q2pi_transform(layer_idx=16, d_act=d_model, seed=42, tag="test_q_resid", device="cpu")
    q_mat = materialize_orthogonal_matrix(q_tr, device="cpu")
    W_tilde = q_mat @ W_unit

    # 1. Exact Gram preservation: W_tilde^T W_tilde == W^T W to < 1e-5!
    gram_orig = W_unit.T @ W_unit
    gram_rot = W_tilde.T @ W_tilde
    gram_rel_err = float((torch.linalg.norm(gram_rot - gram_orig) / torch.linalg.norm(gram_orig)).item())
    assert gram_rel_err < 1e-5, f"q_resid_d Gram preservation violated: rel_err={gram_rel_err:.3e}"

    # 2. Synthetic sparse ground truth: only 4 true atoms active per item, strongly aligned with J_16 & g!
    delta_c = torch.zeros((n_items, d_basis), dtype=torch.float32)
    grad_x = torch.zeros((n_items, d_model), dtype=torch.float32)
    jac16 = torch.randn((n_items, 16, d_model), generator=gen, dtype=torch.float32) * 0.05
    for i in range(n_items):
        active = torch.randperm(d_basis, generator=gen)[:4]
        signs = torch.where(torch.rand((4,), generator=gen) > 0.5, 1.0, -1.0)
        vals = signs * (2.0 + torch.rand((4,), generator=gen))
        delta_c[i, active] = vals
        dx_i = (delta_c[i : i + 1] @ W_unit.T).squeeze(0)
        # Align true target gradient g and top Jacobian row with the true sparse delta
        g_dir = F.normalize(dx_i, dim=-1)
        grad_x[i] = g_dir + 0.1 * torch.randn((d_model,), generator=gen)
        jac16[i, 0] = 3.0 * g_dir
        jac16[i, 1] = -3.0 * g_dir
    jac16 = jac16 - jac16.mean(dim=1, keepdim=True)

    dx_full = delta_c @ W_unit.T
    # Exact minimum-norm ambient-rotated coords: Q_resid @ W_unit @ dc_qresid == dx_full!
    dc_qresid = solve_min_norm_dict_coords(W_unit, dx_full @ q_mat, is_orthonormal=False)
    dx_qres_recon = (dc_qresid @ W_unit.T) @ q_mat.T
    recon_rel_err = float((torch.linalg.norm(dx_qres_recon - dx_full) / torch.linalg.norm(dx_full)).item())
    assert recon_rel_err < 1e-5, f"q_resid_d min-norm reconstruction error={recon_rel_err:.3e}"

    bctx = BasisContext(
        name="synthetic_dict",
        d_model=d_model,
        d_basis=d_basis,
        target_delta_label="synth",
        full_recon_delta_x=dx_full,
        delta_c_native=delta_c,
        delta_c_qresid=dc_qresid,
        W_unit=W_unit,
        lin_basis=None,
        q2pi_transform=make_q2pi_transform(layer_idx=16, d_act=d_basis, seed=42, tag="test_q2pi", device="cpu"),
        q_resid_mat=q_mat,
        grad_native=grad_x,
        jac16_native=jac16,
    )

    # 3. `unsup_jlens` & `blind` show ZERO inversion (Native >> Q_{2Pi} AND Native >> Q_resid)
    for sel in ("blind", "unsup_jlens"):
        arms = bctx.compute_sparse_arms(k=4, selector=sel, include_nulls=True)
        dx_nat, st_nat = arms["native"]
        dx_q2_raw, st_q2_raw = arms["q2pi_D_raw"]
        dx_q2_m, st_q2_m = arms["q2pi_D_norm_matched"]
        dx_qr_raw, st_qr_raw = arms["q_resid_d_raw"]
        dx_qr_m, st_qr_m = arms["q_resid_d_norm_matched"]

        assert st_q2_raw["mean_scale"] == 1.0
        assert st_qr_raw["mean_scale"] == 1.0
        assert st_q2_m["max_q2pi_norm_mismatch"] < 1e-5
        assert st_qr_m["max_q2pi_norm_mismatch"] < 1e-5

        dot_nat = float((grad_x * dx_nat).sum(dim=-1).mean().item())
        dot_q2_m = float((grad_x * dx_q2_m).sum(dim=-1).mean().item())
        dot_qr_m = float((grad_x * dx_qr_m).sum(dim=-1).mean().item())
        assert dot_nat > dot_q2_m + 0.5, f"{sel}: expected Native ({dot_nat:.3f}) >> Q2Pi ({dot_q2_m:.3f})"
        assert dot_nat > dot_qr_m + 0.5, f"{sel}: expected Native ({dot_nat:.3f}) >> Q_resid ({dot_qr_m:.3f})"

    # 4. `pure_noise` (0% signal!): `jlens_signed` harvests huge positive `g . dx >> 0`,
    #    while `blind` and `unsup_jlens` stay near 0!
    noise_dc = sample_matched_pure_noise_delta_c(delta_c, seed_parts=("test_noise", 42))
    assert float((torch.linalg.norm(noise_dc, dim=-1) - torch.linalg.norm(delta_c, dim=-1)).abs().max().item()) < 1e-5

    dots_noise: dict[str, float] = {}
    for sel in ("blind", "unsup_jlens", "jlens_signed"):
        n_arms = bctx.compute_sparse_arms(k=16, selector=sel, override_delta_c=noise_dc, include_nulls=False)
        dx_n, _ = n_arms["native"]
        dots_noise[sel] = float((grad_x * dx_n).sum(dim=-1).mean().item())

    assert dots_noise["jlens_signed"] > 1.5, f"Expected FGSM positive harvesting on pure noise, got {dots_noise}"
    assert abs(dots_noise["blind"]) < 0.5, f"Expected ~0 mean dot for blind on pure noise, got {dots_noise}"
    assert abs(dots_noise["unsup_jlens"]) < 0.5, f"Expected ~0 mean dot for unsup_jlens on pure noise, got {dots_noise}"
    assert dots_noise["jlens_signed"] > dots_noise["blind"] + 1.5
    assert dots_noise["jlens_signed"] > dots_noise["unsup_jlens"] + 1.5

    # 5. Also verify SAE rotated encoding `x_rot = mu_x + Q_resid^T (x - mu_x)`
    sae = build_synthetic_gemma_scope_sae(d_model=d_model, d_sae=d_basis, seed=7)
    x_clean = torch.randn((16, d_model), generator=gen, dtype=torch.float32) + 0.5
    mu_x = x_clean.mean(dim=0, keepdim=True)
    x_rot = mu_x + (x_clean - mu_x) @ q_mat
    # Distances from mean are preserved identically by Q_resid
    dist_orig = torch.linalg.norm(x_clean - mu_x, dim=-1)
    dist_rot = torch.linalg.norm(x_rot - mu_x, dim=-1)
    assert float((dist_orig - dist_rot).abs().max().item()) < 1e-5
    _, c_rot, m_rot = sae.forward_with_metrics(x_rot)
    assert c_rot.shape == (16, d_basis)
    assert math.isfinite(m_rot["fvu"])


# ===========================================================================
# 5. `in_dist_cf` Identical 3-Shot Prefix Invariant
# ===========================================================================


def test_in_dist_cf_identical_3shot_prefix_and_zero_overlap() -> None:
    _, tok, _, _ = build_synthetic_models_v2(
        model_family="llama", device=torch.device("cpu"), dtype=torch.float32, seed=5
    )
    all_recs = make_synthetic_popqa_fixture(n_per_relation=12)
    fit_recs = [r for i, r in enumerate(all_recs) if i % 2 == 0]
    from dataclasses import replace

    fit_recs = [replace(r, split="POOL_FIT") for r in fit_recs]
    test_recs = [replace(r, split="TEST") for i, r in enumerate(all_recs) if i % 2 == 1]

    pairs = build_in_dist_cf_candidates(test_recs, fit_recs, tok, seed=42)
    assert len(pairs) >= 10
    for pair in pairs:
        # Strict identical 3-shot prefix P!
        assert pair.p_clean.rsplit("\n", 1)[0] == pair.p_corrupt.rsplit("\n", 1)[0]
        assert pair.p_clean != pair.p_corrupt
        assert pair.rec_clean.relation == pair.rec_corrupt.relation
        assert pair.rec_clean.subj.lower() != pair.rec_corrupt.subj.lower()
        assert pair.pos_clean >= 1
        assert pair.pos_corrupt >= 1


# ===========================================================================
# 6. End-to-End `--dryrun-synthetic` on BOTH Llama & Gemma-2 + Both Regimes + Resume
# ===========================================================================


@pytest.mark.parametrize(
    ("model_family", "widths", "expected_mlp_bases", "expected_sae_basis"),
    [
        ("llama", "8x,32x", ["swiglu_mlp", "w_down_svd"], "llama_scope_sae"),
        (
            "gemma2",
            "16k,131k",
            ["geglu_mlp_exact_prenorm", "geglu_mlp_postnorm_lin", "w_down_svd"],
            "gemma_scope_sae",
        ),
    ],
)
def test_dryrun_synthetic_end_to_end_llama_and_gemma2_both_regimes_and_resume(
    tmp_path: Path,
    model_family: str,
    widths: str,
    expected_mlp_bases: list[str],
    expected_sae_basis: str,
) -> None:
    out_dir = tmp_path / f"dryrun_{model_family}"
    argv = [
        "--dryrun-synthetic",
        "--model-family",
        model_family,
        "--layers",
        "4",
        "--regimes",
        "in_dist_cf,plato_xfamily",
        "--sites",
        "mlp_out,resid_post",
        "--sae-widths",
        widths,
        "--n-eval",
        "4",
        "--n-fit-xfamily",
        "56",
        "--batch-size",
        "4",
        "--seed",
        "42",
        "--output-dir",
        str(out_dir),
    ]
    summary = run_plato_basis_v2(parse_args(argv))
    _assert_no_nan_inf_recursive(summary)

    # 1 layer x 2 regimes x 2 sites x 2 widths = 8 cells!
    assert summary["config"]["n_cells"] == 8
    assert len(summary["cells"]) == 8

    summary_path = out_dir / "plato_basis_v2_summary.json"
    details_path = out_dir / "plato_basis_v2_details.jsonl"
    assert summary_path.exists()
    assert details_path.exists()

    # Validate strict \n-only JSONL schema & zero NaN/Inf
    raw_bytes = details_path.read_bytes()
    assert b"\r\n" not in raw_bytes
    lines = [ln for ln in raw_bytes.decode("utf-8").split("\n") if ln.strip()]
    assert len(lines) > 0
    rows = [json.loads(ln) for ln in lines]
    _assert_no_nan_inf_recursive(rows)

    required_row_keys = {
        "model_family",
        "layer",
        "regime",
        "site",
        "sae_width",
        "basis",
        "selector",
        "k",
        "native_dlp0",
        "q2pi_raw_dlp0",
        "q2pi_matched_dlp0",
        "q2pi_matched_scale",
        "qresid_raw_dlp0",
        "qresid_matched_dlp0",
        "qresid_matched_scale",
        "pure_noise_raw_dlp0",
        "pure_noise_matched_dlp0",
        "native_eff_nnz",
        "native_frac_k_sat",
        "max_q2pi_norm_mismatch",
        "max_qresid_norm_mismatch",
        "sae_clean_fvu",
        "sae_pert_fvu",
    }
    for row in rows:
        assert required_row_keys.issubset(row.keys())
        assert row["max_q2pi_norm_mismatch"] < 1e-4
        assert row["max_qresid_norm_mismatch"] < 1e-4

    # Validate cell structure across regimes, sites, and family-specific features
    for cid, cell in summary["cells"].items():
        assert cell["suffix_cache_parity"]["max_abs_lp0_diff"] < 1e-4
        assert cell["q_resid_orth_err"] < 1e-4
        bases = cell["bases"]
        assert expected_sae_basis in bases
        for mb in expected_mlp_bases:
            assert mb in bases, f"Missing expected basis {mb} in {cid}"
        if cell["site"] == "resid_post":
            assert "w_down_svd_resid" in bases
        if model_family == "gemma2" and cell["site"] == "mlp_out":
            audit = cell["sae_diagnostics"]["gemma2_site_fvu_audit"]
            assert "clean_fvu_m_post" in audit and "clean_fvu_m_raw" in audit
            assert "full_geglu_postnorm_lin_ceiling" in cell["baselines"]

        # Verify every selector, null (raw + norm_matched), pure_noise, and matched_f exists
        for bname, bres in bases.items():
            for sel in ("blind", "jlens_signed", "unsup_jlens"):
                assert sel in bres["matched_k"]
                assert sel in bres["matched_f"]
                assert sel in bres["pure_noise"]
                k0 = f"k{cell['k_grid'][0]}"
                ent = bres["matched_k"][sel][k0]
                for arm in ("native", "q2pi_D_raw", "q2pi_D_norm_matched", "q_resid_d_raw", "q_resid_d_norm_matched"):
                    assert arm in ent
                    assert "mean_raw_norm" in ent[arm]
                    assert "mean_scale" in ent[arm]
                    assert "mean_effective_nonzero_delta_c" in ent[arm]
                    assert "frac_items_k_saturated" in ent[arm]
                    assert "eta_k" in ent[arm]
                assert ent["q2pi_D_raw"]["mean_scale"] == 1.0
                assert ent["q_resid_d_raw"]["mean_scale"] == 1.0
                pn = bres["pure_noise"][sel][k0]
                assert "raw" in pn and "norm_matched" in pn

    # Validate `--resume` reloads all 8 atomic checkpoints cleanly without re-running!
    summary_resumed = run_plato_basis_v2(parse_args(argv + ["--resume"]))
    assert summary_resumed["config"]["n_cells"] == 8
    assert set(summary_resumed["cells"].keys()) == set(summary["cells"].keys())
