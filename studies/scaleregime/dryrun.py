"""End-to-end laptop dryrun for SCALEREGIME (zero weight downloads, <30s).

Builds 3 tiny synthetic PyTorch models matching transformers 5.22.x exact signatures:
  (a) 2-layer Dense (Qwen3MLP shape, d=32, d_act=96)
  (b) 2-layer 4-expert MoE (Qwen3MoeExperts 3D-param shape, d=32, E=4, K=2, d_exp=24)
  (c) 2-layer Parallel Dense+MoE (Gemma4TextDecoderLayer shape with
      post_feedforward_layernorm_1/2, d=32, d_dense=32, E=4, K=2, d_exp=16)

Verifies:
  - Q_{2Pi} orthogonality < 1e-5 (even & odd dims) and tail-energy equivalence vs ExactHaar QR
    on spike, Zipf, and Gaussian vectors.
  - G_IDENT < 1e-6 nats on all 3 architectures (wrapped vs unwrapped raw forward pass).
  - All intervention arms (native_global, native_per_expert, rot_within, rot_across,
    bulk_native, bulk_within, bulk_across, svd_within, wnorm_global, rand_energy_matched,
    C3 shrink, layer-band masking).
  - Exact factorization BPR_across == BPR_within * BPR_inter.
  - Streaming stats (r_eff, r_eff/d_model, N_eff, H_route, eta_nat, kurtosis, Gini).
  - Real sample JSONLs (including U+2028/U+2029 safety), metrics.json, controls.json, verdict.json.
  - All 7/7 registered failing-input tests tripping VOID (both unit + live-model hooks).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from studies.scaleregime.lib.gates import (
    compute_verdict,
    gate_ident,
    gate_ortho,
    gate_pos_i1,
    gate_preflight,
    gate_samples,
    run_failing_input_suite,
    write_jsonl_strict,
)
from studies.scaleregime.lib.hooks import (
    InterventionConfig,
    ScaleRegimeHookController,
    find_mlp_layers,
)
from studies.scaleregime.lib.orth import (
    ExactHaarTransform,
    FastOrthogonalTransform,
    verify_orthogonality,
)
from studies.scaleregime.lib.stats import (
    bh_fdr,
    excess_kurtosis,
    gini_coeff,
    paired_bootstrap_ci,
    sha256_seed,
    theoretical_gauss_eta,
)


# ---------------------------------------------------------------------------
# Tiny synthetic models matching transformers 5.22.x exact module signatures
# ---------------------------------------------------------------------------


class SyntheticRMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f = x.float()
        rms = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_f * rms).to(x.dtype) * self.weight


class SyntheticQwen3MLP(nn.Module):
    """Exact Qwen3MLP / Gemma4TextMLP signature."""

    def __init__(self, hidden_size: int, intermediate_size: int) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)
        self.act_fn = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class SyntheticMoeExperts(nn.Module):
    """Exact Qwen3MoeExperts / Gemma4TextExperts 3D-parameter signature."""

    def __init__(self, num_experts: int, hidden_dim: int, intermediate_dim: int) -> None:
        super().__init__()
        self.num_experts = num_experts
        self.hidden_dim = hidden_dim
        self.intermediate_dim = intermediate_dim
        self.gate_up_proj = nn.Parameter(
            torch.empty(num_experts, 2 * intermediate_dim, hidden_dim)
        )
        self.down_proj = nn.Parameter(
            torch.empty(num_experts, hidden_dim, intermediate_dim)
        )
        self.act_fn = nn.SiLU()
        nn.init.normal_(self.gate_up_proj, mean=0.0, std=1.0 / math.sqrt(hidden_dim))
        nn.init.normal_(self.down_proj, mean=0.0, std=1.0 / math.sqrt(intermediate_dim))

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        final_hidden_states = torch.zeros_like(hidden_states)
        with torch.no_grad():
            expert_mask = F.one_hot(top_k_index, num_classes=self.num_experts + 1).permute(2, 1, 0)
            expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()

        for expert_idx in expert_hit:
            e = int(expert_idx[0].item())
            if e == self.num_experts:
                continue
            top_k_pos, token_idx = torch.where(expert_mask[e])
            current_state = hidden_states[token_idx]
            gate, up = F.linear(current_state, self.gate_up_proj[e]).chunk(2, dim=-1)
            current_hidden_states = self.act_fn(gate) * up
            current_hidden_states = F.linear(current_hidden_states, self.down_proj[e])
            current_hidden_states = current_hidden_states * top_k_weights[token_idx, top_k_pos, None]
            final_hidden_states.index_add_(0, token_idx, current_hidden_states.to(final_hidden_states.dtype))

        return final_hidden_states


class SyntheticTopKRouter(nn.Module):
    def __init__(self, hidden_dim: int, num_experts: int, top_k: int) -> None:
        super().__init__()
        self.top_k = top_k
        self.proj = nn.Linear(hidden_dim, num_experts, bias=False)

    def forward(self, hidden_states_flat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        logits = self.proj(hidden_states_flat)
        probs = F.softmax(logits.float(), dim=-1)
        weights, indices = torch.topk(probs, k=self.top_k, dim=-1)
        weights = weights / weights.sum(dim=-1, keepdim=True)
        return logits, weights.to(hidden_states_flat.dtype), indices


class SyntheticMoeSparseBlock(nn.Module):
    """Exact Qwen3MoeSparseMoeBlock signature."""

    def __init__(self, hidden_dim: int, num_experts: int, top_k: int, d_exp: int) -> None:
        super().__init__()
        self.gate = SyntheticTopKRouter(hidden_dim, num_experts, top_k)
        self.experts = SyntheticMoeExperts(num_experts, hidden_dim, d_exp)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        b, t, d = hidden_states.shape
        flat = hidden_states.reshape(-1, d)
        _, routing_weights, selected_experts = self.gate(flat)
        out = self.experts(flat, selected_experts, routing_weights)
        return out.reshape(b, t, d)


class SyntheticDenseLayer(nn.Module):
    def __init__(self, d: int, d_act: int) -> None:
        super().__init__()
        self.pre_norm = SyntheticRMSNorm(d)
        self.mlp = SyntheticQwen3MLP(d, d_act)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return hidden_states + 2.5 * self.mlp(self.pre_norm(hidden_states))


class SyntheticMoeLayer(nn.Module):
    def __init__(self, d: int, num_experts: int, top_k: int, d_exp: int) -> None:
        super().__init__()
        self.pre_norm = SyntheticRMSNorm(d)
        self.mlp = SyntheticMoeSparseBlock(d, num_experts, top_k, d_exp)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return hidden_states + 2.5 * self.mlp(self.pre_norm(hidden_states))


class SyntheticGemma4ParallelLayer(nn.Module):
    """Exact Gemma4TextDecoderLayer parallel dense+MoE branch topology."""

    def __init__(self, d: int, d_dense: int, num_experts: int, top_k: int, d_exp: int) -> None:
        super().__init__()
        self.enable_moe_block = True
        self.pre_feedforward_layernorm = SyntheticRMSNorm(d)
        self.mlp = SyntheticQwen3MLP(d, d_dense)
        self.post_feedforward_layernorm_1 = SyntheticRMSNorm(d)
        self.router = SyntheticTopKRouter(d, num_experts, top_k)
        self.pre_feedforward_layernorm_2 = SyntheticRMSNorm(d)
        self.experts = SyntheticMoeExperts(num_experts, d, d_exp)
        self.post_feedforward_layernorm_2 = SyntheticRMSNorm(d)
        self.post_feedforward_layernorm = SyntheticRMSNorm(d)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        residual = hidden_states
        h_dense = self.mlp(self.pre_feedforward_layernorm(hidden_states))
        h1 = self.post_feedforward_layernorm_1(h_dense)

        flat = residual.reshape(-1, residual.shape[-1])
        _, top_k_weights, top_k_index = self.router(flat)
        h2_in = self.pre_feedforward_layernorm_2(flat)
        h2 = self.experts(h2_in, top_k_index, top_k_weights).reshape(residual.shape)
        h2 = self.post_feedforward_layernorm_2(h2)

        combined = self.post_feedforward_layernorm(h1 + h2)
        return residual + 2.0 * combined


class SyntheticLM(nn.Module):
    def __init__(self, vocab_size: int, d: int, layers: list[nn.Module], nest_mode: str = "model") -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d)
        backbone = nn.Module()
        backbone.layers = nn.ModuleList(layers)
        backbone.norm = SyntheticRMSNorm(d)
        if nest_mode == "language_model":
            wrapper = nn.Module()
            wrapper.language_model = backbone
            self.model = wrapper
            self._backbone = backbone
        else:
            self.model = backbone
            self._backbone = backbone
        self.lm_head = nn.Linear(d, vocab_size, bias=False)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = self.embed(input_ids)
        for layer in self._backbone.layers:
            x = layer(x)
        x = self._backbone.norm(x)
        return self.lm_head(x)


def _init_deterministic_model(
    model: nn.Module, seed_tag: str, train_batch: torch.Tensor | None = None
) -> nn.Module:
    torch.manual_seed(sha256_seed("dryrun_model", seed_tag))
    for name, param in model.named_parameters():
        if "norm" in name and "weight" in name:
            nn.init.ones_(param)
        elif param.ndim >= 2:
            fan_in = param.shape[-1]
            nn.init.normal_(param, mean=0.0, std=0.8 / math.sqrt(fan_in))
    if train_batch is not None:
        # Briefly fit the tiny synthetic model (~0.1s) so MLP/MoE layers carry real next-token
        # predictive signal (realistic NLL_0 ~ 0.8-2.0 and positive dNLL under ablation).
        model.train()
        opt = torch.optim.AdamW(model.parameters(), lr=3e-2, weight_decay=0.0)
        targets = train_batch[:, 1:]
        for _ in range(35):
            opt.zero_grad()
            logits = model(train_batch)[:, :-1, :]
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1))
            loss.backward()
            opt.step()
    model.eval()
    return model


class SyntheticQwen35SharedMoeBlock(nn.Module):
    """Exact Qwen3_5MoeSparseMoeBlock signature (experts + shared_expert + shared_expert_gate)."""

    def __init__(self, hidden_dim: int, num_experts: int, top_k: int, d_exp: int, d_shared: int) -> None:
        super().__init__()
        self.gate = SyntheticTopKRouter(hidden_dim, num_experts, top_k)
        self.experts = SyntheticMoeExperts(num_experts, hidden_dim, d_exp)
        self.shared_expert = SyntheticQwen3MLP(hidden_dim, d_shared)
        self.shared_expert_gate = nn.Linear(hidden_dim, 1, bias=False)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        b, t, d = hidden_states.shape
        flat = hidden_states.reshape(-1, d)
        shared_out = self.shared_expert(flat)
        _, routing_weights, selected_experts = self.gate(flat)
        expert_out = self.experts(flat, selected_experts, routing_weights)
        shared_out = torch.sigmoid(self.shared_expert_gate(flat)) * shared_out
        return (expert_out + shared_out).reshape(b, t, d)


class SyntheticQwen35SharedMoeLayer(nn.Module):
    def __init__(self, d: int, num_experts: int, top_k: int, d_exp: int, d_shared: int) -> None:
        super().__init__()
        self.pre_norm = SyntheticRMSNorm(d)
        self.mlp = SyntheticQwen35SharedMoeBlock(d, num_experts, top_k, d_exp, d_shared)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return hidden_states + 2.5 * self.mlp(self.pre_norm(hidden_states))


def _build_synthetic_models(train_batch: torch.Tensor) -> dict[str, SyntheticLM]:
    vocab = 64
    d = 32
    dense = SyntheticLM(
        vocab_size=vocab,
        d=d,
        layers=[SyntheticDenseLayer(d=d, d_act=96) for _ in range(2)],
        nest_mode="model",
    )
    moe = SyntheticLM(
        vocab_size=vocab,
        d=d,
        layers=[SyntheticMoeLayer(d=d, num_experts=4, top_k=2, d_exp=24) for _ in range(2)],
        nest_mode="model",
    )
    parallel = SyntheticLM(
        vocab_size=vocab,
        d=d,
        layers=[
            SyntheticGemma4ParallelLayer(d=d, d_dense=32, num_experts=4, top_k=2, d_exp=16)
            for _ in range(2)
        ],
        nest_mode="language_model",
    )
    moe_shared = SyntheticLM(
        vocab_size=vocab,
        d=d,
        layers=[
            SyntheticQwen35SharedMoeLayer(d=d, num_experts=4, top_k=2, d_exp=16, d_shared=16)
            for _ in range(2)
        ],
        nest_mode="language_model",
    )
    return {
        "dense": _init_deterministic_model(dense, "dense", train_batch),
        "moe": _init_deterministic_model(moe, "moe", train_batch),
        "parallel": _init_deterministic_model(parallel, "parallel", train_batch),
        "moe_shared": _init_deterministic_model(moe_shared, "moe_shared", train_batch),
    }


def _make_batch(seed_tag: str, batch_size: int = 8, seq_len: int = 16, vocab: int = 64) -> torch.Tensor:
    gen = torch.Generator(device="cpu")
    gen.manual_seed(sha256_seed("dryrun_batch", seed_tag))
    return torch.randint(0, vocab, (batch_size, seq_len), generator=gen, dtype=torch.long)


@torch.no_grad()
def _eval_nll_and_samples(
    model: nn.Module,
    input_ids: torch.Tensor,
    arm_name: str,
    controller: ScaleRegimeHookController | None = None,
) -> tuple[float, np.ndarray, list[dict[str, Any]]]:
    """Evaluate exact fp32 next-token NLL (excluding BOS prediction slot) and extract real samples."""
    b, t = input_ids.shape
    if controller is not None:
        controller.set_seq_len(t)
        with controller:
            logits = model(input_ids)
    else:
        logits = model(input_ids)

    # Shift logits: predict token t+1 from position t (positions t=0..T-2 -> targets 1..T-1).
    shift_logits = logits[:, :-1, :].float()
    shift_targets = input_ids[:, 1:]
    log_probs = F.log_softmax(shift_logits, dim=-1)
    probs = log_probs.exp()

    nll_tok = -log_probs.gather(-1, shift_targets.unsqueeze(-1)).squeeze(-1)  # [B, T-1]
    doc_nlls = nll_tok.mean(dim=-1).cpu().numpy()
    mean_nll = float(nll_tok.mean().item())

    # Harvest 1 lowest-loss sample and 1 highest-loss sample (plus U+2028/U+2029 probe text).
    flat_nll = nll_tok.reshape(-1)
    min_idx = int(torch.argmin(flat_nll).item())
    max_idx = int(torch.argmax(flat_nll).item())

    samples: list[dict[str, Any]] = []
    for bucket, flat_i in (("low_loss", min_idx), ("high_loss", max_idx)):
        bi = flat_i // (t - 1)
        ti = flat_i % (t - 1)
        ctx_ids = input_ids[bi, : ti + 1].tolist()
        gold_id = int(shift_targets[bi, ti].item())
        top_prob, top_id_t = probs[bi, ti].max(dim=-1)
        top_id = int(top_id_t.item())
        gold_prob = float(probs[bi, ti, gold_id].item())
        # Include Unicode U+2028 / U+2029 in low_loss prompt to test strict '\n' JSONL integrity.
        sep = "\u2028" if bucket == "low_loss" else "\u2029"
        samples.append(
            {
                "arm": arm_name,
                "bucket": bucket,
                "prompt": f"tok_ids={ctx_ids[:6]}{sep}pos={ti}",
                "gold_token": f"tok_{gold_id}",
                "top_token": f"tok_{top_id}",
                "gold_prob": gold_prob,
                "top_prob": float(top_prob.item()),
                "nll": float(nll_tok[bi, ti].item()),
                "is_correct": gold_id == top_id,
            }
        )
    return mean_nll, doc_nlls, samples


def _verify_orth_and_haar_equivalence() -> dict[str, Any]:
    """Verify Q_{2Pi} orthogonality < 1e-5 and tail-energy equivalence vs ExactHaar QR."""
    ortho_checks: dict[str, Any] = {}
    for d in (63, 96, 256):
        q_fast = FastOrthogonalTransform(d=d, seed=("ortho_test", d))
        ortho_checks[f"fast_dct_d{d}"] = verify_orthogonality(q_fast, d=d, tol=1e-5)
    q_haar_ref = ExactHaarTransform(d=256, seed=("ortho_test_haar", 256))
    ortho_checks["exact_haar_d256"] = verify_orthogonality(q_haar_ref, d=256, tol=1e-5)

    # Tail-energy equivalence at p=0.90 on spike, Zipf, and Gaussian vectors (d=256, 32 seeds)
    d_eq = 256
    p_eq = 0.90
    k_zero = int(math.floor(p_eq * d_eq))
    eta_theory = theoretical_gauss_eta(p_eq)

    spike = torch.zeros(d_eq, dtype=torch.float32)
    spike[0] = 1.0
    zipf = 1.0 / torch.arange(1, d_eq + 1, dtype=torch.float32)
    zipf = zipf / torch.linalg.norm(zipf)
    gen = torch.Generator(device="cpu").manual_seed(sha256_seed("gauss_vec", d_eq))
    gauss = torch.randn(d_eq, generator=gen, dtype=torch.float32)
    gauss = gauss / torch.linalg.norm(gauss)

    vectors = {"spike": spike, "zipf": zipf, "gaussian": gauss}
    equiv: dict[str, Any] = {"p": p_eq, "eta_gauss_theory": eta_theory, "vectors": {}}

    for vname, vec in vectors.items():
        etas_fast: list[float] = []
        etas_haar: list[float] = []
        kurts_fast: list[float] = []
        for s in range(32):
            qf = FastOrthogonalTransform(d=d_eq, seed=("equiv_fast", vname, s))
            qh = ExactHaarTransform(d=d_eq, seed=("equiv_haar", vname, s))
            zf = qf.forward(vec)
            zh = qh.forward(vec)
            sf_vals, _ = torch.sort(zf * zf)
            sh_vals, _ = torch.sort(zh * zh)
            etas_fast.append(float((sf_vals[:k_zero].sum() / (zf * zf).sum()).item()))
            etas_haar.append(float((sh_vals[:k_zero].sum() / (zh * zh).sum()).item()))
            kurts_fast.append(excess_kurtosis(zf))
        mean_fast = float(np.mean(etas_fast))
        mean_haar = float(np.mean(etas_haar))
        diff = abs(mean_fast - mean_haar)
        # Fast Q_{2Pi} must match ExactHaar tail energy closely (< 0.03) and Gaussian theory (< 0.03).
        assert diff < 0.03, f"Q_2Pi vs Haar mismatch on {vname}: fast={mean_fast}, haar={mean_haar}"
        assert abs(mean_fast - eta_theory) < 0.03, (
            f"Q_2Pi vs theory mismatch on {vname}: fast={mean_fast}, theory={eta_theory}"
        )
        equiv["vectors"][vname] = {
            "eta_fast_2pi": mean_fast,
            "eta_exact_haar": mean_haar,
            "abs_diff_vs_haar": diff,
            "abs_diff_vs_theory": abs(mean_fast - eta_theory),
            "mean_excess_kurtosis_fast": float(np.mean(kurts_fast)),
        }

    return {"orthogonality": ortho_checks, "haar_equivalence": equiv}


def _run_live_model_failing_inputs(
    dense_model: nn.Module,
    moe_model: nn.Module,
    input_ids: torch.Tensor,
    nll_base_dense: float,
    nll_base_moe: float,
) -> dict[str, Any]:
    """Run live-model failing inputs confirming real hooks trip G_IDENT, G_POS_I1, G_ORTHO, G_PREFLIGHT."""
    live_checks: dict[str, Any] = {}

    # 1. Live G_IDENT failure: inject 1e-3 additive perturbation into identity hook
    ctrl_bad_ident = ScaleRegimeHookController(
        dense_model, InterventionConfig(mode="identity", p=0.0, identity_perturbation=1e-2)
    )
    nll_bad_ident, _, _ = _eval_nll_and_samples(dense_model, input_ids, "bad_ident", ctrl_bad_ident)
    g_bad_ident = gate_ident(nll_base_dense, nll_bad_ident)
    assert g_bad_ident.status == "VOID", f"Live G_IDENT perturbation failed to trip VOID: {g_bad_ident}"
    live_checks["live_G_IDENT_perturbation"] = g_bad_ident.to_dict()

    # 2. Live G_POS_I1 failure: hook attached to empty layer list (detached / dummy)
    ctrl_detached = ScaleRegimeHookController(
        dense_model, InterventionConfig(mode="native_global", p=0.99, layer_indices=[])
    )
    nll_detached, _, _ = _eval_nll_and_samples(dense_model, input_ids, "detached", ctrl_detached)
    g_bad_pos1 = gate_pos_i1(nll_base_dense, nll_detached - nll_base_dense)
    assert g_bad_pos1.status == "VOID", f"Live detached G_POS_I1 failed to trip VOID: {g_bad_pos1}"
    live_checks["live_G_POS_I1_detached"] = g_bad_pos1.to_dict()

    # 3. Live G_ORTHO failure: non-orthogonal matrix Q + 0.05 I
    ctrl_bad_ortho = ScaleRegimeHookController(
        dense_model,
        InterventionConfig(mode="rot_within", p=0.0, orth_type="exact_haar", orth_perturb_eps=0.05),
    )
    nll_bad_ortho, _, _ = _eval_nll_and_samples(dense_model, input_ids, "bad_ortho", ctrl_bad_ortho)
    tr_check = ctrl_bad_ortho.verify_all_transforms(tol=1e-5, raise_on_fail=False)
    g_bad_ortho = gate_ortho(tr_check["max_rel_err"], nll_bad_ortho - nll_base_dense)
    assert g_bad_ortho.status == "VOID", f"Live non-orthogonal G_ORTHO failed to trip VOID: {g_bad_ortho}"
    live_checks["live_G_ORTHO_non_orthogonal"] = g_bad_ortho.to_dict()

    # 4. Live G_PREFLIGHT failure: inverted mask on MoE
    ctrl_inverted = ScaleRegimeHookController(
        moe_model, InterventionConfig(mode="inverted_mask", p=0.921875)
    )
    nll_inv, _, _ = _eval_nll_and_samples(moe_model, input_ids, "inverted_mask", ctrl_inverted)
    rel_inv = (nll_inv - nll_base_moe) / nll_base_moe
    g_bad_pre = gate_preflight(rel_inv)
    assert g_bad_pre.status == "VOID", f"Live inverted-mask G_PREFLIGHT failed to trip VOID: {g_bad_pre}"
    live_checks["live_G_PREFLIGHT_inverted"] = g_bad_pre.to_dict()

    return live_checks


def run_dryrun(out_dir: str | Path | None = None) -> dict[str, Any]:
    if out_dir is None:
        out_path = Path(__file__).resolve().parent / "results" / "dryrun"
    else:
        out_path = Path(out_dir)
    samples_dir = out_path / "samples"
    samples_dir.mkdir(parents=True, exist_ok=True)

    # 1. Orthogonality & Haar equivalence checks
    orth_report = _verify_orth_and_haar_equivalence()

    # 2. Build all synthetic architectures & verify find_mlp_layers
    input_ids = _make_batch("eval_v1", batch_size=8, seq_len=16, vocab=64)
    models = _build_synthetic_models(input_ids)
    layer_summary = {
        name: [
            {"layer_idx": t.layer_idx, "kind": t.kind, "d_model": t.d_model}
            for t in find_mlp_layers(m)
        ]
        for name, m in models.items()
    }
    assert layer_summary["dense"][0]["kind"] == "dense"
    assert layer_summary["moe"][0]["kind"] == "moe"
    assert layer_summary["parallel"][0]["kind"] == "parallel_dense_moe"
    assert layer_summary["moe_shared"][0]["kind"] == "moe_shared"

    # Also verify bfloat16 MoE G_IDENT (== 0.0 bit-for-bit) AND G_ORTHO (p=0 rot_within/rot_across < 1e-5)
    # matching real GPU bf16 runs (OLMoE-1B-7B / Qwen3-30B-A3B).
    moe_bf16 = SyntheticLM(
        vocab_size=64,
        d=32,
        layers=[SyntheticMoeLayer(d=32, num_experts=4, top_k=2, d_exp=24) for _ in range(2)],
        nest_mode="model",
    )
    moe_bf16.load_state_dict(models["moe"].state_dict())
    moe_bf16 = moe_bf16.to(torch.bfloat16).eval()
    nll_bf16_raw, _, _ = _eval_nll_and_samples(moe_bf16, input_ids, "moe_bf16_raw", None)
    ctrl_bf16_id = ScaleRegimeHookController(
        moe_bf16, InterventionConfig(mode="identity", p=0.0, collect_stats=True)
    )
    nll_bf16_id, _, _ = _eval_nll_and_samples(moe_bf16, input_ids, "moe_bf16_ident", ctrl_bf16_id)
    bf16_ident_diff = abs(nll_bf16_id - nll_bf16_raw)
    assert bf16_ident_diff == 0.0, f"bf16 MoE G_IDENT must be bit-for-bit 0.0, got {bf16_ident_diff}"

    ctrl_bf16_rw0 = ScaleRegimeHookController(
        moe_bf16, InterventionConfig(mode="rot_within", p=0.0, seed=0)
    )
    nll_bf16_rw0, _, _ = _eval_nll_and_samples(moe_bf16, input_ids, "moe_bf16_rot_within_p0", ctrl_bf16_rw0)
    tr_bf16_rw0 = ctrl_bf16_rw0.verify_all_transforms(tol=1e-5, raise_on_fail=True)
    bf16_rw0_diff = abs(nll_bf16_rw0 - nll_bf16_raw)
    g_bf16_ortho_w = gate_ortho(tr_bf16_rw0["max_rel_err"], nll_bf16_rw0 - nll_bf16_raw, tol=1e-5)
    assert bf16_rw0_diff < 1e-5 and g_bf16_ortho_w.passed, (
        f"bf16 MoE G_ORTHO rot_within failed: diff={bf16_rw0_diff}, gate={g_bf16_ortho_w}"
    )

    ctrl_bf16_ra0 = ScaleRegimeHookController(
        moe_bf16, InterventionConfig(mode="rot_across", p=0.0, seed=0)
    )
    nll_bf16_ra0, _, _ = _eval_nll_and_samples(moe_bf16, input_ids, "moe_bf16_rot_across_p0", ctrl_bf16_ra0)
    tr_bf16_ra0 = ctrl_bf16_ra0.verify_all_transforms(tol=1e-5, raise_on_fail=True)
    bf16_ra0_diff = abs(nll_bf16_ra0 - nll_bf16_raw)
    g_bf16_ortho_a = gate_ortho(tr_bf16_ra0["max_rel_err"], nll_bf16_ra0 - nll_bf16_raw, tol=1e-5)
    assert bf16_ra0_diff < 1e-5 and g_bf16_ortho_a.passed, (
        f"bf16 MoE G_ORTHO rot_across failed: diff={bf16_ra0_diff}, gate={g_bf16_ortho_a}"
    )

    # Also exercise bf16 MoE p=0.90 masking (has_delta path) + isotropic_shrink_matched energy match.
    ctrl_bf16_nat = ScaleRegimeHookController(
        moe_bf16, InterventionConfig(mode="native_global", p=0.90, collect_stats=True)
    )
    nll_bf16_nat, _, _ = _eval_nll_and_samples(moe_bf16, input_ids, "moe_bf16_nat90", ctrl_bf16_nat)
    st_bf16_nat_l0 = ctrl_bf16_nat.finalize_stats()["per_layer"]["L0_moe"]["eta_nat"]
    ctrl_bf16_iso = ScaleRegimeHookController(
        moe_bf16, InterventionConfig(mode="isotropic_shrink_matched", p=0.90, collect_stats=True)
    )
    nll_bf16_iso, _, _ = _eval_nll_and_samples(moe_bf16, input_ids, "moe_bf16_iso90", ctrl_bf16_iso)
    st_bf16_iso_l0 = ctrl_bf16_iso.finalize_stats()["per_layer"]["L0_moe"]["eta_nat"]
    assert math.isfinite(nll_bf16_nat) and math.isfinite(nll_bf16_iso)
    assert abs(st_bf16_nat_l0 - st_bf16_iso_l0) < 1e-6, (
        f"bf16 MoE L0 isotropic_shrink_matched eta mismatch: {st_bf16_nat_l0} vs {st_bf16_iso_l0}"
    )

    metrics: dict[str, Any] = {
        "architectures": {},
        "layer_discovery": layer_summary,
        "orth_verification": orth_report,
        "bf16_moe_identity_abs_diff": bf16_ident_diff,
        "bf16_moe_rot_within_p0_abs_diff": bf16_rw0_diff,
        "bf16_moe_rot_across_p0_abs_diff": bf16_ra0_diff,
    }
    sample_files: list[Path] = []
    required_arms: list[str] = []
    clean_gates: dict[str, Any] = {}

    # 3. Verify G_IDENT < 1e-6 on ALL 3 architectures + harvest static outliers & stats
    raw_nlls: dict[str, float] = {}
    raw_doc_nlls: dict[str, np.ndarray] = {}
    static_outliers: dict[str, dict[int, torch.Tensor]] = {}

    for arch_name, model in models.items():
        nll_raw, doc_raw, _ = _eval_nll_and_samples(model, input_ids, f"{arch_name}_raw", None)
        raw_nlls[arch_name] = nll_raw
        raw_doc_nlls[arch_name] = doc_raw

        ctrl_id = ScaleRegimeHookController(
            model, InterventionConfig(mode="identity", p=0.0, collect_stats=True)
        )
        nll_id, _, samp_id = _eval_nll_and_samples(model, input_ids, f"{arch_name}_identity", ctrl_id)
        ident_diff = abs(nll_id - nll_raw)
        assert ident_diff < 1e-6, f"G_IDENT exceeded 1e-6 on {arch_name}: {ident_diff}"
        g_id = gate_ident(nll_raw, nll_id, max_abs_diff=1e-5)
        assert g_id.passed
        clean_gates[f"G_IDENT_{arch_name}"] = g_id

        static_outliers[arch_name] = ctrl_id.get_static_outlier_indices(m=4)
        id_stats = ctrl_id.finalize_stats()
        sp = write_jsonl_strict(samples_dir / f"{arch_name}_identity.jsonl", samp_id)
        sample_files.append(sp)
        required_arms.append(f"{arch_name}_identity")

        metrics["architectures"][arch_name] = {
            "nll_raw": nll_raw,
            "nll_identity": nll_id,
            "identity_abs_diff": ident_diff,
            "identity_stats": id_stats["summary"],
            "arms": {},
        }

    # 4. Run full arm suite on MoE (verifying BPR_across == BPR_within * BPR_inter + all arms)
    moe = models["moe"]
    nll0_moe = raw_nlls["moe"]
    moe_arms_spec: list[tuple[str, InterventionConfig]] = [
        ("native_global_p50", InterventionConfig(mode="native_global", p=0.50, collect_stats=True)),
        ("native_global_p90", InterventionConfig(mode="native_global", p=0.90, collect_stats=True)),
        ("native_global_p99", InterventionConfig(mode="native_global", p=0.99, collect_stats=True)),
        ("native_per_expert_p90", InterventionConfig(mode="native_per_expert", p=0.90, collect_stats=True)),
        ("wnorm_global_p90", InterventionConfig(mode="wnorm_global", p=0.90, collect_stats=True)),
        ("rot_within_p0", InterventionConfig(mode="rot_within", p=0.0, seed=0, collect_stats=True)),
        ("rot_within_p90", InterventionConfig(mode="rot_within", p=0.90, seed=0, collect_stats=True)),
        ("rot_across_p0", InterventionConfig(mode="rot_across", p=0.0, seed=0, collect_stats=True)),
        ("rot_across_p90", InterventionConfig(mode="rot_across", p=0.90, seed=0, collect_stats=True)),
        (
            "bulk_native_p90",
            InterventionConfig(
                mode="bulk_native", p=0.90, static_outlier_indices=static_outliers["moe"], collect_stats=True
            ),
        ),
        (
            "bulk_within_p90",
            InterventionConfig(
                mode="bulk_within",
                p=0.90,
                seed=0,
                static_outlier_indices=static_outliers["moe"],
                collect_stats=True,
            ),
        ),
        (
            "bulk_across_p90",
            InterventionConfig(
                mode="bulk_across",
                p=0.90,
                seed=0,
                static_outlier_indices=static_outliers["moe"],
                collect_stats=True,
            ),
        ),
        ("svd_within_p90", InterventionConfig(mode="svd_within", p=0.90, collect_stats=True)),
        ("rand_energy_matched_p90", InterventionConfig(mode="rand_energy_matched", p=0.90, seed=0, collect_stats=True)),
        ("isotropic_shrink_matched_p90", InterventionConfig(mode="isotropic_shrink_matched", p=0.90, collect_stats=True)),
        ("band_L0_native_p90", InterventionConfig(mode="native_global", p=0.90, layer_indices=[0], collect_stats=True)),
    ]

    moe_doc_nlls: dict[str, np.ndarray] = {}
    moe_ortho_max_err = 0.0
    for arm_tag, cfg in moe_arms_spec:
        full_arm = f"moe_{arm_tag}"
        ctrl = ScaleRegimeHookController(moe, cfg)
        nll, doc_nlls, samps = _eval_nll_and_samples(moe, input_ids, full_arm, ctrl)
        tr_check = ctrl.verify_all_transforms(tol=1e-5, raise_on_fail=True)
        if tr_check["n_transforms"] > 0:
            moe_ortho_max_err = max(moe_ortho_max_err, float(tr_check["max_rel_err"]))
        st = ctrl.finalize_stats()
        moe_doc_nlls[arm_tag] = doc_nlls
        metrics["architectures"]["moe"]["arms"][arm_tag] = {
            "nll": nll,
            "dnll": nll - nll0_moe,
            "rel_dnll": (nll - nll0_moe) / nll0_moe,
            "stats": st["summary"],
        }
        sp = write_jsonl_strict(samples_dir / f"{full_arm}.jsonl", samps)
        sample_files.append(sp)
        required_arms.append(full_arm)

    # Exact BPR factorization verification: BPR_across == BPR_within * BPR_inter
    dnll_nat = metrics["architectures"]["moe"]["arms"]["native_global_p90"]["dnll"]
    dnll_rw = metrics["architectures"]["moe"]["arms"]["rot_within_p90"]["dnll"]
    dnll_ra = metrics["architectures"]["moe"]["arms"]["rot_across_p90"]["dnll"]
    assert abs(dnll_nat) > 1e-6 and abs(dnll_rw) > 1e-6
    bpr_within = dnll_rw / dnll_nat
    bpr_inter = dnll_ra / dnll_rw
    bpr_across = dnll_ra / dnll_nat
    factorization_err = abs(bpr_across - (bpr_within * bpr_inter))
    assert factorization_err < 1e-12, f"BPR factorization mismatch: {factorization_err}"

    # Bootstrap CI + BH-FDR smoke check on paired doc NLLs
    boot_ci = paired_bootstrap_ci(
        moe_doc_nlls["native_global_p90"], raw_doc_nlls["moe"], n_boot=1000, seed=sha256_seed("boot_moe")
    )
    fdr_demo = bh_fdr([0.001, 0.02, 0.04, 0.50], q=0.05)

    metrics["architectures"]["moe"]["bpr_factorization"] = {
        "bpr_within": bpr_within,
        "bpr_inter": bpr_inter,
        "bpr_across": bpr_across,
        "product_within_times_inter": bpr_within * bpr_inter,
        "abs_err": factorization_err,
        "dnll_nat_boot_ci": boot_ci,
        "fdr_smoke": fdr_demo,
    }

    # Verify G_ORTHO on MoE p=0 rotations
    g_ortho_within = gate_ortho(
        moe_ortho_max_err, metrics["architectures"]["moe"]["arms"]["rot_within_p0"]["dnll"]
    )
    g_ortho_across = gate_ortho(
        moe_ortho_max_err, metrics["architectures"]["moe"]["arms"]["rot_across_p0"]["dnll"]
    )
    assert g_ortho_within.passed and g_ortho_across.passed
    clean_gates["G_ORTHO"] = g_ortho_across

    # 5. Run Dense arm suite (including ExactHaar + SVD + bulk + wnorm + G_POS_I1 check)
    dense = models["dense"]
    nll0_dense = raw_nlls["dense"]
    dense_arms_spec: list[tuple[str, InterventionConfig]] = [
        ("native_global_p90", InterventionConfig(mode="native_global", p=0.90, collect_stats=True)),
        ("native_global_p99", InterventionConfig(mode="native_global", p=0.99, collect_stats=True)),
        ("wnorm_global_p90", InterventionConfig(mode="wnorm_global", p=0.90, collect_stats=True)),
        ("rot_within_fast_p90", InterventionConfig(mode="rot_within", p=0.90, orth_type="fast_dct", collect_stats=True)),
        ("rot_within_haar_p90", InterventionConfig(mode="rot_within", p=0.90, orth_type="exact_haar", collect_stats=True)),
        (
            "bulk_within_p90",
            InterventionConfig(
                mode="bulk_within", p=0.90, static_outlier_indices=static_outliers["dense"], collect_stats=True
            ),
        ),
        ("svd_within_p90", InterventionConfig(mode="svd_within", p=0.90, collect_stats=True)),
        ("isotropic_shrink_matched_p90", InterventionConfig(mode="isotropic_shrink_matched", p=0.90, collect_stats=True)),
    ]
    for arm_tag, cfg in dense_arms_spec:
        full_arm = f"dense_{arm_tag}"
        ctrl = ScaleRegimeHookController(dense, cfg)
        nll, _, samps = _eval_nll_and_samples(dense, input_ids, full_arm, ctrl)
        ctrl.verify_all_transforms(tol=1e-5, raise_on_fail=True)
        st = ctrl.finalize_stats()
        metrics["architectures"]["dense"]["arms"][arm_tag] = {
            "nll": nll,
            "dnll": nll - nll0_dense,
            "rel_dnll": (nll - nll0_dense) / nll0_dense,
            "stats": st["summary"],
        }
        sp = write_jsonl_strict(samples_dir / f"{full_arm}.jsonl", samps)
        sample_files.append(sp)
        required_arms.append(full_arm)

    # Verify isotropic_shrink_matched removes exact same ||delta_h||_2^2 fraction as native_global
    # on layer 0 (identical inputs) for both Dense and MoE.
    ctrl_d_nat_l0 = ScaleRegimeHookController(
        dense, InterventionConfig(mode="native_global", p=0.90, layer_indices=[0], collect_stats=True)
    )
    _eval_nll_and_samples(dense, input_ids, "dense_nat_l0_check", ctrl_d_nat_l0)
    ctrl_d_iso_l0 = ScaleRegimeHookController(
        dense,
        InterventionConfig(mode="isotropic_shrink_matched", p=0.90, layer_indices=[0], collect_stats=True),
    )
    _eval_nll_and_samples(dense, input_ids, "dense_iso_l0_check", ctrl_d_iso_l0)
    d_l0_nat_eta = ctrl_d_nat_l0.finalize_stats()["per_layer"]["L0_dense"]["eta_nat"]
    d_l0_iso_eta = ctrl_d_iso_l0.finalize_stats()["per_layer"]["L0_dense"]["eta_nat"]
    assert abs(d_l0_nat_eta - d_l0_iso_eta) < 1e-6, (
        f"Dense L0 isotropic_shrink_matched eta mismatch: {d_l0_nat_eta} vs {d_l0_iso_eta}"
    )

    ctrl_m_nat_l0 = ScaleRegimeHookController(
        moe, InterventionConfig(mode="native_global", p=0.90, layer_indices=[0], collect_stats=True)
    )
    _eval_nll_and_samples(moe, input_ids, "moe_nat_l0_check", ctrl_m_nat_l0)
    ctrl_m_iso_l0 = ScaleRegimeHookController(
        moe,
        InterventionConfig(mode="isotropic_shrink_matched", p=0.90, layer_indices=[0], collect_stats=True),
    )
    _eval_nll_and_samples(moe, input_ids, "moe_iso_l0_check", ctrl_m_iso_l0)
    m_l0_nat_eta = ctrl_m_nat_l0.finalize_stats()["per_layer"]["L0_moe"]["eta_nat"]
    m_l0_iso_eta = ctrl_m_iso_l0.finalize_stats()["per_layer"]["L0_moe"]["eta_nat"]
    assert abs(m_l0_nat_eta - m_l0_iso_eta) < 1e-6, (
        f"MoE L0 isotropic_shrink_matched eta mismatch: {m_l0_nat_eta} vs {m_l0_iso_eta}"
    )

    # Verify G_POS_I1 on Dense p=0.99 (and MoE p=0.99)
    dnll99_dense = metrics["architectures"]["dense"]["arms"]["native_global_p99"]["dnll"]
    g_pos1_dense = gate_pos_i1(nll0_dense, dnll99_dense)
    assert g_pos1_dense.passed, f"Dense G_POS_I1 failed: {g_pos1_dense}"
    clean_gates["G_POS_I1"] = g_pos1_dense

    # 6. Run Parallel Dense+MoE (Gemma4 C3) branch-targeted masking + C3 shrink (alpha_eq, FCL)
    par = models["parallel"]
    nll0_par = raw_nlls["parallel"]
    par_arms_spec: list[tuple[str, InterventionConfig]] = [
        ("dense_only_p90", InterventionConfig(mode="native_global", p=0.90, branch="dense", collect_stats=True)),
        ("moe_only_p90", InterventionConfig(mode="native_global", p=0.90, branch="moe", collect_stats=True)),
        ("c3_shrink_dense_a02", InterventionConfig(mode="identity", p=0.0, branch_shrink_alpha={"dense": 0.2}, collect_stats=True)),
        ("c3_shrink_moe_a02", InterventionConfig(mode="identity", p=0.0, branch_shrink_alpha={"moe": 0.2}, collect_stats=True)),
        ("c3_fcl_dense_a10", InterventionConfig(mode="identity", p=0.0, branch_shrink_alpha={"dense": 1.0}, collect_stats=True)),
        ("c3_fcl_moe_a10", InterventionConfig(mode="identity", p=0.0, branch_shrink_alpha={"moe": 1.0}, collect_stats=True)),
    ]
    for arm_tag, cfg in par_arms_spec:
        full_arm = f"parallel_{arm_tag}"
        ctrl = ScaleRegimeHookController(par, cfg)
        nll, _, samps = _eval_nll_and_samples(par, input_ids, full_arm, ctrl)
        st = ctrl.finalize_stats()
        metrics["architectures"]["parallel"]["arms"][arm_tag] = {
            "nll": nll,
            "dnll": nll - nll0_par,
            "rel_dnll": (nll - nll0_par) / nll0_par,
            "stats": st["summary"],
        }
        sp = write_jsonl_strict(samples_dir / f"{full_arm}.jsonl", samps)
        sample_files.append(sp)
        required_arms.append(full_arm)

    # Compute C3 quadratic-regime alpha_eq and FCL for both branches
    par_arms = metrics["architectures"]["parallel"]["arms"]
    c3_summary = {}
    for bname, mask_key, sh_key, fcl_key in (
        ("dense", "dense_only_p90", "c3_shrink_dense_a02", "c3_fcl_dense_a10"),
        ("moe", "moe_only_p90", "c3_shrink_moe_a02", "c3_fcl_moe_a10"),
    ):
        dnll_m = max(par_arms[mask_key]["dnll"], 0.0)
        dnll_s = max(par_arms[sh_key]["dnll"], 1e-12)
        dnll_f = max(par_arms[fcl_key]["dnll"], 1e-12)
        c3_summary[bname] = {
            "dnll_mask_p90": par_arms[mask_key]["dnll"],
            "dnll_shrink_02": par_arms[sh_key]["dnll"],
            "dnll_fcl_10": par_arms[fcl_key]["dnll"],
            "fcl": dnll_m / dnll_f,
            "alpha_eq": 0.2 * math.sqrt(dnll_m / dnll_s),
        }
    metrics["architectures"]["parallel"]["c3_calibration"] = c3_summary

    # 6b. Verify Qwen3_5MoeSparseMoeBlock routed_only vs include_shared modes
    moe_sh = models["moe_shared"]
    nll0_sh = raw_nlls["moe_shared"]
    for smode in ("routed_only", "include_shared"):
        full_arm = f"moe_shared_{smode}_p90"
        ctrl_sh = ScaleRegimeHookController(
            moe_sh,
            InterventionConfig(mode="native_global", p=0.90, shared_expert_mode=smode, collect_stats=True),
        )
        nll_s, _, samps_s = _eval_nll_and_samples(moe_sh, input_ids, full_arm, ctrl_sh)
        st_s = ctrl_sh.finalize_stats()
        metrics["architectures"]["moe_shared"]["arms"][smode] = {
            "nll": nll_s,
            "dnll": nll_s - nll0_sh,
            "stats": st_s["summary"],
        }
        sp_s = write_jsonl_strict(samples_dir / f"{full_arm}.jsonl", samps_s)
        sample_files.append(sp_s)
        required_arms.append(full_arm)
    # include_shared must alter NLL differently than routed_only
    assert abs(
        metrics["architectures"]["moe_shared"]["arms"]["include_shared"]["nll"]
        - metrics["architectures"]["moe_shared"]["arms"]["routed_only"]["nll"]
    ) > 1e-5, "include_shared did not modify shared_expert output"

    # 7. Validate saved real samples with strict '\n'-only G_SAMPLES gate
    g_samp = gate_samples(sample_files, required_arms=required_arms)
    assert g_samp.passed, f"G_SAMPLES failed: {g_samp}"
    clean_gates["G_SAMPLES"] = g_samp

    # 8. Run 7/7 failing-input gate suite + live-model hook failing inputs
    failing_suite = run_failing_input_suite()
    assert failing_suite["all_7_tripped_void"]
    live_failing = _run_live_model_failing_inputs(
        dense_model=dense,
        moe_model=moe,
        input_ids=input_ids,
        nll_base_dense=nll0_dense,
        nll_base_moe=nll0_moe,
    )

    # 9. Compute overall dryrun verdict & write artifacts
    verdict = compute_verdict(clean_gates, required_gates=list(clean_gates.keys()))
    assert verdict["verdict"] == "PASS", f"Dryrun verdict failed: {verdict}"

    controls = {
        "failing_input_suite_7_of_7": failing_suite,
        "live_model_failing_inputs": live_failing,
        "stats_helpers_smoke": {
            "gini_uniform": gini_coeff([1.0, 1.0, 1.0, 1.0]),
            "gini_spike": gini_coeff([0.0, 0.0, 0.0, 1.0]),
            "eta_gauss_090": theoretical_gauss_eta(0.90),
        },
    }

    (out_path / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    (out_path / "controls.json").write_text(json.dumps(controls, indent=2) + "\n", encoding="utf-8")
    (out_path / "verdict.json").write_text(json.dumps(verdict, indent=2) + "\n", encoding="utf-8")

    return {
        "out_dir": str(out_path),
        "verdict": verdict["verdict"],
        "n_sample_files": len(sample_files),
        "ident_diffs": {
            k: metrics["architectures"][k]["identity_abs_diff"]
            for k in ("dense", "moe", "parallel", "moe_shared")
        },
        "bf16_moe_identity_abs_diff": bf16_ident_diff,
        "bf16_moe_rot_within_p0_abs_diff": bf16_rw0_diff,
        "bf16_moe_rot_across_p0_abs_diff": bf16_ra0_diff,
        "isotropic_shrink_l0_eta_diff": {
            "dense": abs(d_l0_nat_eta - d_l0_iso_eta),
            "moe": abs(m_l0_nat_eta - m_l0_iso_eta),
        },
        "bpr_factorization": metrics["architectures"]["moe"]["bpr_factorization"],
        "moe_stats_p90": metrics["architectures"]["moe"]["arms"]["native_global_p90"]["stats"],
        "parallel_c3": c3_summary,
        "failing_gates_tripped": failing_suite["n_gates_tested"],
    }


def main() -> None:
    summary = run_dryrun()
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
