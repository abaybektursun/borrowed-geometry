"""Weight-free CPU verification suite for KEYGRAFT (<30s, zero weight downloads).

Builds tiny synthetic SwiGLU dense and MoE causal decoder models matching HF Llama/Qwen/OLMoE
module conventions (`embed_tokens`, `layers`, `input_layernorm`, `self_attn.{q,k,v,o}_proj`,
`post_attention_layernorm`, `mlp.{gate,up,down}_proj`, `norm`, `lm_head`) and verifies:
  1. `align.py`: square ($d_A=d_B=32$) & semi-orthogonal ($d_A=32, d_B=48$ and $d_A=48, d_B=32$)
     Procrustes recovery `< 1e-5`, exact `s_pull`/`s_push`, `Q_{2Pi}` orthogonality `< 1e-5`.
  2. `models.py`: `build_planted_rotated_twin` exact logit parity `< 1e-4` for BOTH square Haar Q
     AND padded semi-orthogonal $d_B = d_A + 16$.
  3. `fork_engine.py`: prefix-cached fork parity `< 1e-5` vs full hooked forward (plus J-lens grad).
  4. `hooks.py` + `attrib.py` + `cache.py`:
     - `G0_IDENT` (`donor -> donor`, $R=I, s=1$, `full_mlp_graft_replace`) max logit diff `< 1e-5`.
     - Donor-only J-lens attribution (`compute_null_subject_baseline`, `compute_donor_jlens_attrib`,
       `aggregate_batch_attrib`), compact bundle export/reload (`export_donor_graft_bundle` ->
       `load_donor_graft_bundle` -> `DonorSlice`), selecting grafted neurons via J-lens (not hardcoded).
     - `G0_PLANTED` end-to-end weight-graft test with exact logit parity `< 1e-4` against intact
       twin for BOTH square ($d_B=32$) and padded semi-orthogonal ($d_B=48$) twins, plus genuine
       orthogonal null-channel noise exercising `s_pull != 1/s_pk`, plus negative corruption tests
       (`mu_A=0`, `s_pull*3`, wrong Haar $Q'$) confirming parity/recovery fails cleanly!
     - `svd_matched_rank_share` exact `k_keep / r` invariant across dense & MoE stubs +
       iso-energy write matching `< 1e-5`.
  5. `data.py` + `gates.py`: strict zero subject overlap, inverse-relation `ans_seen_in_fit_any`
     (answers + subjects), deterministic `manifest_sha256`, `POOL_FIT`-only answer-disjoint ICL,
     cross-tokenizer alignment (`p >= 1`, `len(ids) > p + 1`, `"Niger"` vs `"Nigeria"`, left-padding,
     and failing-input `SubjectAlignmentError` checks), fair grading (`"Mexico City"` vs `"Mexico"`,
     `"Georgia Tech"` vs `"Georgia"`, `max_new_tokens=8`, full-dataset `candidate_pool_by_relation`
     with `< 5` pool guard), `TEST_NEITHER_KNOWN` + majority baseline, and strict `\\n`-only JSONL
     roundtrip with `U+2028`/`U+2029`.

Uses explicit `_require()` checks everywhere (never bare `assert`) so `python -O` cannot strip gates.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import tempfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from studies.keygraft.lib.align import (
    FastOrthogonalTransform,
    fit_procrustes,
    fit_shuffled_procrustes,
    make_random_orth_map,
    map_key,
    pull_resid,
    verify_orthogonality,
)
from studies.keygraft.lib.attrib import (
    aggregate_batch_attrib,
    compute_donor_jlens_attrib,
    compute_null_subject_baseline,
    export_donor_graft_bundle,
    load_donor_graft_bundle,
    remap_global_indices_to_bundle_slice,
)
from studies.keygraft.lib.cache import KeygraftCache
from studies.keygraft.lib.data import (
    ALL_RELATIONS,
    TYPE_I_RELATIONS,
    TYPE_II_RELATIONS,
    FactRecord,
    SubjectAlignmentError,
    adjust_positions_for_left_padding,
    are_answers_conflicting,
    assert_zero_subject_overlap,
    build_candidate_pool_by_relation,
    build_icl_prompt,
    build_swap_pairs,
    classify_fact_stratum,
    compute_dataset_manifest_sha256,
    compute_majority_answer_baseline,
    filter_facts_for_tokenizers,
    grade_answer_batch,
    grade_multi_match,
    has_surface_leakage,
    locate_subject_last_token,
    make_synthetic_popqa_fixture,
    read_jsonl_strict,
    render_template,
    summarize_dataset,
    tag_answer_seen_in_fit,
    write_jsonl_strict,
)
from studies.keygraft.lib.fork_engine import capture_prefix_inputs, run_from_layer
from studies.keygraft.lib.gates import (
    gate_g0_ident,
    read_jsonl_strict as gates_read_jsonl_strict,
    write_jsonl_strict as gates_write_jsonl_strict,
)
from studies.keygraft.lib.hooks import (
    DonorSlice,
    MultiLayerGraftSchedule,
    ParallelDonorGraft,
    ResidualCaptureHook,
    ResidualKeySwapHook,
    compute_svd_rank_share_k,
    match_write_energy_to_target_norm,
)
from studies.keygraft.lib.models import (
    build_planted_rotated_twin,
    inspect_model,
    sample_haar_orthogonal,
)
from studies.keygraft.lib.stats import sha256_seed


def _require(condition: bool, message: str) -> None:
    """Explicit invariant check immune to `python -O` optimization stripping."""
    if not condition:
        raise AssertionError(message)


# ---------------------------------------------------------------------------
# Tiny Synthetic SwiGLU Dense & MoE Causal Decoders (HF-Compatible Naming)
# ---------------------------------------------------------------------------


class SyntheticRMSNorm(nn.Module):
    """Exact Llama/Qwen-compatible RMSNorm exposing both `.eps` and `.variance_epsilon`."""

    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = float(eps)
        self.variance_epsilon = float(eps)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        eps = float(getattr(self, "variance_epsilon", self.eps))
        x_f = hidden_states.float()
        inv_rms = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + eps)
        return (x_f * inv_rms).to(hidden_states.dtype) * self.weight


class SyntheticCausalSelfAttention(nn.Module):
    """Gauge-rotation-compatible multi-head causal self-attention (`q/k/v/o_proj`, bias=False)."""

    def __init__(self, hidden_size: int, num_heads: int = 4) -> None:
        super().__init__()
        if hidden_size % num_heads != 0:
            raise ValueError(f"hidden_size {hidden_size} not divisible by num_heads {num_heads}")
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.q_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.k_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.v_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.o_proj = nn.Linear(hidden_size, hidden_size, bias=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        b, t, _ = hidden_states.shape
        q = self.q_proj(hidden_states).view(b, t, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(hidden_states).view(b, t, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(hidden_states).view(b, t, self.num_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) / math.sqrt(float(self.head_dim))
        causal = torch.triu(torch.ones((t, t), device=hidden_states.device, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(causal.unsqueeze(0).unsqueeze(0), float("-inf"))
        if attention_mask is not None and attention_mask.ndim == 2:
            key_pad = (attention_mask == 0).unsqueeze(1).unsqueeze(2)
            scores = scores.masked_fill(key_pad, float("-inf"))
        attn = F.softmax(scores, dim=-1).nan_to_num(0.0).to(v.dtype)
        ctx = torch.matmul(attn, v).transpose(1, 2).contiguous().view(b, t, self.hidden_size)
        return self.o_proj(ctx)


class SyntheticSwiGLUMLP(nn.Module):
    """Exact LlamaMLP / Qwen2MLP / Qwen3MLP module signature."""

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


class SyntheticMoeBlock(nn.Module):
    """Tiny synthetic sparse MoE block (OLMoE / Qwen3-MoE compatible: `.gate` + `.experts`)."""

    def __init__(
        self,
        hidden_size: int,
        num_experts: int = 4,
        top_k: int = 2,
        expert_intermediate_size: int = 24,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.num_experts = num_experts
        self.top_k = top_k
        self.expert_intermediate_size = expert_intermediate_size
        self.gate = nn.Linear(hidden_size, num_experts, bias=False)
        self.experts = nn.ModuleList(
            [SyntheticSwiGLUMLP(hidden_size, expert_intermediate_size) for _ in range(num_experts)]
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        b, t, d = hidden_states.shape
        flat = hidden_states.reshape(-1, d)
        router_logits = self.gate(flat).float()
        probs = F.softmax(router_logits, dim=-1)
        topk_w, topk_idx = torch.topk(probs, k=self.top_k, dim=-1)
        topk_w = (topk_w / topk_w.sum(dim=-1, keepdim=True).clamp_min(1e-12)).to(hidden_states.dtype)

        out = torch.zeros_like(flat)
        for e_idx, expert in enumerate(self.experts):
            mask = topk_idx == e_idx
            if not bool(mask.any().item()):
                continue
            tok_pos, k_pos = torch.where(mask)
            e_out = expert(flat[tok_pos]) * topk_w[tok_pos, k_pos].unsqueeze(-1)
            out.index_add_(0, tok_pos, e_out.to(out.dtype))
        return out.reshape(b, t, d)


class SyntheticDecoderLayer(nn.Module):
    """HF LlamaDecoderLayer / Qwen2DecoderLayer signature."""

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        *,
        num_heads: int = 4,
        is_moe: bool = False,
        num_experts: int = 4,
        top_k: int = 2,
        expert_intermediate_size: int = 24,
    ) -> None:
        super().__init__()
        self.input_layernorm = SyntheticRMSNorm(hidden_size)
        self.self_attn = SyntheticCausalSelfAttention(hidden_size, num_heads=num_heads)
        self.post_attention_layernorm = SyntheticRMSNorm(hidden_size)
        if is_moe:
            self.mlp: nn.Module = SyntheticMoeBlock(
                hidden_size,
                num_experts=num_experts,
                top_k=top_k,
                expert_intermediate_size=expert_intermediate_size,
            )
        else:
            self.mlp = SyntheticSwiGLUMLP(hidden_size, intermediate_size)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        residual = hidden_states
        h = self.self_attn(self.input_layernorm(hidden_states), attention_mask=attention_mask)
        hidden_states = residual + h
        residual = hidden_states
        hidden_states = residual + self.mlp(self.post_attention_layernorm(hidden_states))
        return hidden_states


class SyntheticCausalLM(nn.Module):
    """Minimal HF-like CausalLM with `model.{embed_tokens,layers,norm}` and `lm_head`."""

    def __init__(
        self,
        vocab_size: int = 128,
        hidden_size: int = 32,
        intermediate_size: int = 96,
        num_layers: int = 3,
        *,
        num_heads: int = 4,
        is_moe: bool = False,
        num_experts: int = 4,
        top_k: int = 2,
        expert_intermediate_size: int = 24,
        seed_tag: str = "dense_v1",
    ) -> None:
        super().__init__()
        self.config = SimpleNamespace(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_hidden_layers=num_layers,
            num_attention_heads=num_heads,
            rms_norm_eps=1e-6,
            model_type="synthetic_moe" if is_moe else "synthetic_llama",
            num_experts=num_experts if is_moe else None,
            num_experts_per_tok=top_k if is_moe else None,
        )
        backbone = nn.Module()
        backbone.embed_tokens = nn.Embedding(vocab_size, hidden_size)
        backbone.layers = nn.ModuleList(
            [
                SyntheticDecoderLayer(
                    hidden_size,
                    intermediate_size,
                    num_heads=num_heads,
                    is_moe=is_moe,
                    num_experts=num_experts,
                    top_k=top_k,
                    expert_intermediate_size=expert_intermediate_size,
                )
                for _ in range(num_layers)
            ]
        )
        backbone.norm = SyntheticRMSNorm(hidden_size)
        self.model = backbone
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)
        self._init_weights(seed_tag)

    def _init_weights(self, seed_tag: str) -> None:
        gen = torch.Generator(device="cpu").manual_seed(sha256_seed("keygraft_syn_model", seed_tag))
        for name, param in self.named_parameters():
            if "layernorm" in name or name.endswith(".norm.weight"):
                with torch.no_grad():
                    param.copy_(1.0 + 0.15 * torch.randn(param.shape, generator=gen, dtype=torch.float32))
            elif "embed_tokens" in name:
                # Properly scaled non-zero mean shift (~0.35 norm) so mu_A != 0 without collapsing token diversity.
                fan_in = param.shape[-1]
                with torch.no_grad():
                    mean_shift = (0.35 / math.sqrt(fan_in)) * torch.randn((1, fan_in), generator=gen, dtype=torch.float32)
                    param.copy_(
                        mean_shift
                        + torch.randn(param.shape, generator=gen, dtype=torch.float32) * (0.7 / math.sqrt(fan_in))
                    )
            elif param.ndim >= 2:
                fan_in = param.shape[-1]
                with torch.no_grad():
                    param.copy_(
                        torch.randn(param.shape, generator=gen, dtype=torch.float32) * (0.6 / math.sqrt(fan_in))
                    )
        self.eval()

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> SimpleNamespace:
        x = self.model.embed_tokens(input_ids)
        for layer in self.model.layers:
            x = layer(x, attention_mask=attention_mask)
        x = self.model.norm(x)
        logits = self.lm_head(x)
        return SimpleNamespace(logits=logits)


# ---------------------------------------------------------------------------
# Synthetic Fast (BOS) and Slow (BOS-less) Tokenizers for Data Suite
# ---------------------------------------------------------------------------


class SyntheticSpaceTokenizer:
    """Deterministic whitespace+subword mock tokenizer supporting BOS/no-BOS & fast/slow modes."""

    def __init__(
        self,
        *,
        add_bos: bool = True,
        supports_offsets: bool = True,
        vocab_size: int = 128,
        force_merge_boundary: str | None = None,
    ) -> None:
        self.add_bos = add_bos
        self.supports_offsets = supports_offsets
        self.vocab_size = vocab_size
        self.force_merge_boundary = force_merge_boundary
        self.bos_token_id = 1
        self.pad_token_id = 0
        self.eos_token_id = 2
        self._tok2id: dict[str, int] = {"<pad>": 0, "<bos>": 1, "<eos>": 2}
        self._id2tok: dict[int, str] = {0: "<pad>", 1: "<bos>", 2: "<eos>"}
        self._next_id = 3

    def _intern(self, piece: str) -> int:
        if piece in self._tok2id:
            return self._tok2id[piece]
        if self._next_id < self.vocab_size:
            tid = self._next_id
            self._next_id += 1
            self._tok2id[piece] = tid
            self._id2tok[tid] = piece
            return tid
        tid = 3 + (sha256_seed("syn_tok", piece) % (self.vocab_size - 3))
        self._id2tok.setdefault(tid, piece)
        return tid

    def _split_spans(self, text: str) -> list[tuple[str, int, int]]:
        if self.force_merge_boundary and self.force_merge_boundary in text:
            # Simulate a BPE boundary merge across subject+suffix (e.g. "France is" -> single merged token).
            idx = text.index(self.force_merge_boundary)
            end = idx + len(self.force_merge_boundary)
            left = [(m.group(0), m.start(), m.end()) for m in re.finditer(r" ?\S+|\s+", text[:idx])]
            mid = [(self.force_merge_boundary, idx, end)]
            right = [
                (m.group(0), end + m.start(), end + m.end())
                for m in re.finditer(r" ?\S+|\s+", text[end:])
            ]
            return left + mid + right
        return [(m.group(0), m.start(), m.end()) for m in re.finditer(r" ?\S+|\s+", text)]

    def __call__(
        self,
        text: str,
        *,
        add_special_tokens: bool = True,
        return_offsets_mapping: bool = False,
    ) -> dict[str, Any]:
        if return_offsets_mapping and not self.supports_offsets:
            raise NotImplementedError("Slow tokenizer does not support return_offsets_mapping")
        ids: list[int] = []
        offsets: list[tuple[int, int]] = []
        if add_special_tokens and self.add_bos:
            ids.append(self.bos_token_id)
            offsets.append((0, 0))
        for piece, s, e in self._split_spans(text):
            ids.append(self._intern(piece))
            offsets.append((s, e))
        out: dict[str, Any] = {"input_ids": ids}
        if return_offsets_mapping:
            out["offset_mapping"] = offsets
        return out

    def decode(self, token_ids: Sequence[int], skip_special_tokens: bool = True) -> str:
        special = {self.pad_token_id, self.bos_token_id, self.eos_token_id}
        pieces: list[str] = []
        for tid in token_ids:
            t = int(tid)
            if skip_special_tokens and t in special:
                continue
            pieces.append(self._id2tok.get(t, f" tok{t}"))
        return "".join(pieces)


# ---------------------------------------------------------------------------
# Suite 1: align.py (Square & Semi-Orthogonal Procrustes + Q_{2Pi})
# ---------------------------------------------------------------------------


def _verify_align_suite() -> dict[str, Any]:
    gen = torch.Generator(device="cpu").manual_seed(sha256_seed("dryrun_align_v1"))

    # 1a. Square Procrustes recovery (d_A = d_B = 32)
    n, d_a = 128, 32
    z_a = torch.randn((n, d_a), generator=gen, dtype=torch.float32) + 1.5
    q_raw = torch.randn((d_a, d_a), generator=gen, dtype=torch.float32)
    q_sq, r_qr = torch.linalg.qr(q_raw)
    q_sq = q_sq * torch.where(torch.diag(r_qr) >= 0, 1.0, -1.0).unsqueeze(0)
    true_scale = 2.35
    mu_shift = torch.randn((d_a,), generator=gen, dtype=torch.float32)
    z_b_sq = mu_shift + true_scale * (z_a @ q_sq.transpose(0, 1))

    pm_sq = fit_procrustes(z_a, z_b_sq)
    r_err_sq = float((torch.linalg.norm(pm_sq.R - q_sq) / math.sqrt(float(d_a))).item())
    s_err_sq = abs(pm_sq.s_pk - true_scale)
    pull_eq_err = abs(pm_sq.s_pull - (1.0 / pm_sq.s_pk))
    push_eq_err = abs(pm_sq.s_push - pm_sq.s_pk)
    _require(r_err_sq < 1e-5, f"Square Procrustes R recovery error {r_err_sq} >= 1e-5")
    _require(s_err_sq < 1e-5, f"Square Procrustes s_pk error {s_err_sq} >= 1e-5")
    _require(
        pull_eq_err < 1e-5 and push_eq_err < 1e-5,
        f"Square s_pull/s_push mismatch: pull_err={pull_eq_err}, push_err={push_eq_err}",
    )

    z_b_hat = map_key(z_a, pm_sq, mode="pk")
    z_a_rec = pull_resid(z_b_hat, pm_sq, mode="pull")
    rt_err_sq = float((torch.linalg.norm(z_a_rec - z_a) / torch.linalg.norm(z_a)).item())
    _require(rt_err_sq < 1e-5, f"Square map_key/pull_resid roundtrip error {rt_err_sq} >= 1e-5")

    # 1b. Semi-orthogonal Procrustes recovery (d_A = 32, d_B = 48)
    d_b = 48
    g_semi = torch.randn((d_b, d_a), generator=gen, dtype=torch.float32)
    q_semi, r_semi = torch.linalg.qr(g_semi, mode="reduced")
    q_semi = q_semi * torch.where(torch.diag(r_semi) >= 0, 1.0, -1.0).unsqueeze(0)
    mu_b_48 = torch.randn((d_b,), generator=gen, dtype=torch.float32)
    z_b_clean = mu_b_48 + true_scale * (z_a @ q_semi.transpose(0, 1))

    pm_semi_clean = fit_procrustes(z_a, z_b_clean)
    r_err_semi = float((torch.linalg.norm(pm_semi_clean.R - q_semi) / math.sqrt(float(d_a))).item())
    semi_iso_err = float(
        (torch.linalg.norm(pm_semi_clean.R.transpose(0, 1) @ pm_semi_clean.R - torch.eye(d_a)) / math.sqrt(d_a)).item()
    )
    _require(r_err_semi < 1e-5, f"Semi-orthogonal Procrustes R recovery error {r_err_semi} >= 1e-5")
    _require(semi_iso_err < 1e-5, f"Semi-orthogonal R^T R - I error {semi_iso_err} >= 1e-5")

    # Genuine orthogonal null-channel variance so s_pull != 1/s_pk
    q_full, _ = torch.linalg.qr(torch.cat([q_semi, torch.randn((d_b, d_b - d_a), generator=gen)], dim=1))
    q_null = q_full[:, d_a:]
    z_null = torch.randn((n, d_b - d_a), generator=gen, dtype=torch.float32) * 3.0
    z_b_noisy = z_b_clean + (z_null @ q_null.transpose(0, 1))
    pm_semi_noisy = fit_procrustes(z_a, z_b_noisy)
    za_c = z_a - z_a.mean(dim=0)
    zb_c = z_b_noisy - z_b_noisy.mean(dim=0)
    expected_s_pull = float((torch.linalg.norm(za_c) / torch.linalg.norm(zb_c @ pm_semi_noisy.R)).item())
    expected_s_push = float(
        (torch.linalg.norm(zb_c) / torch.linalg.norm(za_c @ pm_semi_noisy.R.transpose(0, 1))).item()
    )
    _require(abs(pm_semi_noisy.s_pull - expected_s_pull) < 1e-6, "s_pull formula mismatch")
    _require(abs(pm_semi_noisy.s_push - expected_s_push) < 1e-6, "s_push formula mismatch")
    _require(abs(pm_semi_noisy.s_pull - (1.0 / pm_semi_noisy.s_pk)) > 1e-2, "s_pull did not diverge from 1/s_pk")

    # 1c. Reverse semi-orthogonal (d_A = 48, d_B = 32): R R^T = I_32
    pm_rev = fit_procrustes(z_b_noisy, z_a)
    rev_iso_err = float(
        (torch.linalg.norm(pm_rev.R @ pm_rev.R.transpose(0, 1) - torch.eye(d_a)) / math.sqrt(d_a)).item()
    )
    _require(rev_iso_err < 1e-5, f"Reverse semi-orthogonal R R^T - I error {rev_iso_err} >= 1e-5")

    # 1d. Controls + Q_{2Pi} orthogonality < 1e-5
    pm_shuf = fit_shuffled_procrustes(z_a, z_b_sq, seed="dryrun_shuf")
    pm_rand = make_random_orth_map(pm_semi_clean, seed="dryrun_rand")
    _require(pm_shuf.kind == "shuffled_procrustes", "Unexpected shuffled_procrustes kind")
    _require(pm_rand.R.shape == (d_b, d_a), "Unexpected random_orth shape")

    q2pi_even = FastOrthogonalTransform(d=96, seed=("dryrun_q2pi", 96))
    q2pi_odd = FastOrthogonalTransform(d=63, seed=("dryrun_q2pi", 63))
    orth_even = verify_orthogonality(q2pi_even, d=96, tol=1e-5)
    orth_odd = verify_orthogonality(q2pi_odd, d=63, tol=1e-5)

    return {
        "square_R_err": r_err_sq,
        "square_s_pk_err": s_err_sq,
        "square_roundtrip_err": rt_err_sq,
        "semi_orth_R_err": r_err_semi,
        "semi_orth_iso_err": semi_iso_err,
        "rev_semi_orth_iso_err": rev_iso_err,
        "semi_noisy_s_pull": pm_semi_noisy.s_pull,
        "semi_noisy_inv_s_pk": 1.0 / pm_semi_noisy.s_pk,
        "q2pi_even_max_err": float(orth_even["max_rel_err"]),
        "q2pi_odd_max_err": float(orth_odd["max_rel_err"]),
        "passed": True,
    }


# ---------------------------------------------------------------------------
# Suite 2: models.py (build_planted_rotated_twin square & padded d_B = d_A + 16)
# ---------------------------------------------------------------------------


def _extract_logits(out: Any) -> torch.Tensor:
    if isinstance(out, torch.Tensor):
        return out
    if hasattr(out, "logits"):
        return out.logits
    if isinstance(out, tuple) and isinstance(out[0], torch.Tensor):
        return out[0]
    raise TypeError(f"Cannot extract logits from {type(out)}")


def _verify_models_suite(dense_model: SyntheticCausalLM, sample_ids: torch.Tensor) -> dict[str, Any]:
    d_a = int(dense_model.config.hidden_size)
    with torch.no_grad():
        logits_base = _extract_logits(dense_model(sample_ids)).float()

    # 2a. Square Haar rotation Q in O(d_A)
    q_sq = sample_haar_orthogonal(d_out=d_a, d_in=d_a, seed=("dryrun_twin_sq", d_a))
    twin_sq = build_planted_rotated_twin(dense_model, q_sq, pad_extra_dim=0)
    with torch.no_grad():
        logits_sq = _extract_logits(twin_sq(sample_ids)).float()
    max_diff_sq = float((logits_sq - logits_base).abs().max().item())
    _require(max_diff_sq < 1e-4, f"Square planted twin logit parity failed: max_abs_diff={max_diff_sq}")

    # 2b. Padded semi-orthogonal rotation d_B = d_A + 16
    extra = 16
    d_b = d_a + extra
    q_pad = sample_haar_orthogonal(d_out=d_b, d_in=d_a, seed=("dryrun_twin_pad", d_b, d_a))
    twin_pad = build_planted_rotated_twin(dense_model, q_pad, pad_extra_dim=extra)
    _require(
        int(twin_pad.model.embed_tokens.weight.shape[1]) == d_b,
        f"Expected padded twin width {d_b}, got {twin_pad.model.embed_tokens.weight.shape[1]}",
    )
    with torch.no_grad():
        logits_pad = _extract_logits(twin_pad(sample_ids)).float()
    max_diff_pad = float((logits_pad - logits_base).abs().max().item())
    _require(max_diff_pad < 1e-4, f"Padded semi-orth planted twin logit parity failed: max_abs_diff={max_diff_pad}")

    return {
        "d_A": d_a,
        "d_B_padded": d_b,
        "square_max_logit_diff": max_diff_sq,
        "padded_max_logit_diff": max_diff_pad,
        "Q_square_shape": list(q_sq.shape),
        "Q_padded_shape": list(q_pad.shape),
        "passed": True,
    }


# ---------------------------------------------------------------------------
# Suite 3: fork_engine.py (Prefix-Cached Fork Parity < 1e-5 vs Full Hooked Forward)
# ---------------------------------------------------------------------------


def _verify_fork_engine_suite(
    dense_model: SyntheticCausalLM,
    moe_model: SyntheticCausalLM,
    sample_ids: torch.Tensor,
) -> dict[str, Any]:
    reports: dict[str, Any] = {}
    for name, model in (("dense", dense_model), ("moe", moe_model)):
        cache = capture_prefix_inputs(
            model, sample_ids, checkpoint_layers=[1], capture_base_logits=True, logits_to_keep=1
        )
        fork_logits = run_from_layer(model, cache, start_layer=1, logits_to_keep=1)
        _require(cache.base_logits is not None, f"cache.base_logits is None on {name}")
        clean_diff = float((fork_logits - cache.base_logits).abs().max().item())
        _require(clean_diff < 1e-5, f"fork_engine clean parity failed on {name}: {clean_diff}")

        delta_vec = torch.linspace(-0.05, 0.05, int(model.config.hidden_size), dtype=torch.float32)

        def _mlp_shift_hook(_mod: nn.Module, _inp: Any, out: torch.Tensor) -> torch.Tensor:
            return out + delta_vec.to(device=out.device, dtype=out.dtype)

        handle = model.model.layers[1].mlp.register_forward_hook(_mlp_shift_hook)
        try:
            with torch.no_grad():
                full_hooked_logits = _extract_logits(model(sample_ids))[:, -1:, :].float()
        finally:
            handle.remove()

        fork_hooked_logits = run_from_layer(
            model,
            cache,
            start_layer=1,
            layer_hooks=[(model.model.layers[1].mlp, _mlp_shift_hook, "forward")],
            logits_to_keep=1,
        )
        hooked_diff = float((fork_hooked_logits - full_hooked_logits).abs().max().item())
        _require(hooked_diff < 1e-5, f"fork_engine hooked parity failed on {name}: {hooked_diff}")

        h_in_full = cache.hidden_states_in[1].detach().clone().requires_grad_(True)
        logits_fork_grad = run_from_layer(
            model, cache, start_layer=1, hidden_override=h_in_full, logits_to_keep=1, enable_grad=True
        )
        grad_fork = torch.autograd.grad(logits_fork_grad[:, 0, 5].sum(), h_in_full)[0]

        h_manual = cache.hidden_states_in[1].detach().clone().requires_grad_(True)
        h_cur = h_manual
        for l_idx in range(1, len(model.model.layers)):
            h_cur = model.model.layers[l_idx](h_cur)
        logits_manual = model.lm_head(model.model.norm(h_cur))[:, -1:, :].float()
        grad_manual = torch.autograd.grad(logits_manual[:, 0, 5].sum(), h_manual)[0]
        grad_diff = float((grad_fork - grad_manual).abs().max().item())
        _require(grad_diff < 1e-5, f"fork_engine autograd parity failed on {name}: {grad_diff}")

        reports[name] = {
            "clean_max_diff": clean_diff,
            "hooked_max_diff": hooked_diff,
            "grad_max_diff": grad_diff,
        }
    reports["passed"] = True
    return reports


# ---------------------------------------------------------------------------
# Suite 4: hooks.py + attrib.py + cache.py
# (G0_IDENT + J-lens Selection + Bundle Roundtrip + G0_PLANTED Parity/Corruption
#  + Noisy Semi-Orth s_pull != 1/s_pk + SVD Rank Share + Iso-Energy)
# ---------------------------------------------------------------------------


def _plant_synthetic_memory_neurons(
    model: SyntheticCausalLM,
    *,
    layer_idx: int = 1,
    n_facts: int = 8,
    k_neurons: int = 6,
) -> tuple[torch.Tensor, torch.Tensor, list[int], torch.Tensor, list[torch.Tensor]]:
    """Plant crisp synthetic memories strictly in `layer_idx` MLP neurons `[0..k_neurons-1]`."""
    vocab = int(model.config.vocab_size)
    gen = torch.Generator(device="cpu").manual_seed(sha256_seed("dryrun_planted_mem_v1"))

    prompts = torch.randint(3, vocab // 2, (n_facts, 4), generator=gen, dtype=torch.long)
    for i in range(n_facts):
        prompts[i, 2] = 10 + i
        prompts[i, 3] = 5
    targets = torch.tensor([vocab // 2 + 4 + i for i in range(n_facts)], dtype=torch.long)

    with torch.no_grad():
        for p in model.model.layers[2].parameters():
            if p.ndim >= 2:
                p.mul_(0.05)

    mlp = model.model.layers[layer_idx].mlp
    _require(isinstance(mlp, SyntheticSwiGLUMLP), "Expected SyntheticSwiGLUMLP for memory planting")
    with torch.no_grad():
        # Suppress non-planted neurons slightly so J-lens cleanly isolates the planted [0..k_neurons-1] circuit.
        mlp.down_proj.weight[:, k_neurons:].mul_(0.15)
        mlp.gate_proj.weight[:k_neurons].normal_(0.0, 0.25, generator=gen)
        mlp.up_proj.weight[:k_neurons].normal_(0.0, 0.25, generator=gen)
        mlp.down_proj.weight[:, :k_neurons].normal_(0.0, 0.25, generator=gen)

    for p in model.parameters():
        p.requires_grad_(False)

    g_slice = nn.Parameter(mlp.gate_proj.weight[:k_neurons].detach().clone())
    u_slice = nn.Parameter(mlp.up_proj.weight[:k_neurons].detach().clone())
    d_slice = nn.Parameter(mlp.down_proj.weight[:, :k_neurons].detach().clone())
    opt = torch.optim.Adam([g_slice, u_slice, d_slice], lr=0.12)

    for _ in range(160):
        opt.zero_grad()

        def _train_mlp_hook(_m: nn.Module, inp: tuple[torch.Tensor, ...], out: torch.Tensor) -> torch.Tensor:
            x = inp[0]
            old_a = F.silu(F.linear(x, mlp.gate_proj.weight[:k_neurons])) * F.linear(
                x, mlp.up_proj.weight[:k_neurons]
            )
            new_a = F.silu(F.linear(x, g_slice)) * F.linear(x, u_slice)
            return out - F.linear(old_a, mlp.down_proj.weight[:, :k_neurons]) + F.linear(new_a, d_slice)

        hh = mlp.register_forward_hook(_train_mlp_hook)
        try:
            logits = _extract_logits(model(prompts))[:, -1, :].float()
            loss = F.cross_entropy(logits, targets)
            loss.backward()
        finally:
            hh.remove()
        opt.step()

    with torch.no_grad():
        mlp.gate_proj.weight[:k_neurons].copy_(g_slice.data)
        mlp.up_proj.weight[:k_neurons].copy_(u_slice.data)
        mlp.down_proj.weight[:, :k_neurons].copy_(d_slice.data)
        preds = _extract_logits(model(prompts))[:, -1, :].argmax(dim=-1)

    acc = float((preds == targets).float().mean().item())
    _require(acc == 1.0, f"Synthetic memory planting failed to reach 100% donor accuracy (got {acc})")

    calib_prompts = torch.randint(3, vocab, (96, 4), generator=gen, dtype=torch.long)
    null_prompts = [torch.randint(3, vocab // 2, (4,), generator=gen, dtype=torch.long) for _ in range(12)]
    return prompts, targets, list(range(k_neurons)), calib_prompts, null_prompts


def _verify_hooks_and_attrib_suite(moe_model: SyntheticCausalLM) -> dict[str, Any]:
    donor = SyntheticCausalLM(
        vocab_size=128, hidden_size=32, intermediate_size=96, num_layers=3, seed_tag="graft_donor"
    )
    layer_idx = 1
    k_neurons = 6
    prompts, targets, planted_idx, calib_prompts, null_prompts = _plant_synthetic_memory_neurons(
        donor, layer_idx=layer_idx, n_facts=8, k_neurons=k_neurons
    )
    d_a = int(donor.config.hidden_size)
    donor_layer = donor.model.layers[layer_idx]
    donor_mlp = donor_layer.mlp
    _require(isinstance(donor_mlp, SyntheticSwiGLUMLP), "Expected SyntheticSwiGLUMLP on donor")
    donor_norm_w = donor_layer.post_attention_layernorm.weight.detach().float()
    donor_norm_eps = float(donor_layer.post_attention_layernorm.eps)

    # ------------------------------------------------------------------
    # 4a. G0_IDENT: donor -> donor with R=I, s_pull=s_push=1 for BOTH swap & full_mlp_graft_replace (< 1e-5)
    # ------------------------------------------------------------------
    with ResidualCaptureHook(donor, layers=[layer_idx], site="layer_input", positions=-1) as cap_id:
        with torch.no_grad():
            donor_base_logits = _extract_logits(donor(prompts)).float()
        donor_self_key = cap_id.captured[layer_idx]  # [B, d_A]

    with ResidualKeySwapHook(
        donor, layer_idx=layer_idx, z_hat_B=donor_self_key, positions=-1, site="layer_input"
    ):
        with torch.no_grad():
            donor_swap_ident_logits = _extract_logits(donor(prompts)).float()
    ident_swap_diff = float((donor_swap_ident_logits - donor_base_logits).abs().max().item())

    ident_slice = DonorSlice(
        l_A=layer_idx,
        norm_weight=donor_norm_w,
        norm_eps=donor_norm_eps,
        W_gate=donor_mlp.gate_proj.weight.detach().float(),
        W_up=donor_mlp.up_proj.weight.detach().float(),
        W_down=donor_mlp.down_proj.weight.detach().float(),
        R=torch.eye(d_a, dtype=torch.float32),
        mu_A=torch.zeros(d_a, dtype=torch.float32),
        mu_B=torch.zeros(d_a, dtype=torch.float32),
        s_pull=1.0,
        s_push=1.0,
    )
    ident_graft = ParallelDonorGraft(ident_slice, arm="full_mlp_graft_replace", all_pos=True)
    with MultiLayerGraftSchedule(donor, [(layer_idx, ident_graft)]):
        with torch.no_grad():
            donor_ident_logits = _extract_logits(donor(prompts)).float()

    ident_max_diff = float((donor_ident_logits - donor_base_logits).abs().max().item())
    g0_ident_res = gate_g0_ident(ident_swap_diff, ident_max_diff, max_logit_tol=1e-5)
    _require(
        ident_swap_diff < 1e-5 and ident_max_diff < 1e-5 and g0_ident_res.passed,
        f"G0_IDENT failed: swap_diff={ident_swap_diff}, mlp_diff={ident_max_diff}, gate={g0_ident_res}",
    )

    # ------------------------------------------------------------------
    # 4b. attrib.py: Donor-only J-lens selection + null baseline + bundle export/reload roundtrip
    # ------------------------------------------------------------------
    a_null_by_layer = compute_null_subject_baseline(
        donor,
        null_input_ids_list=null_prompts,
        layers=[layer_idx],
        positions_list=[-1] * len(null_prompts),
    )
    _require(
        layer_idx in a_null_by_layer and tuple(a_null_by_layer[layer_idx].shape) == (int(donor.config.intermediate_size),),
        "compute_null_subject_baseline returned wrong shape",
    )

    cand_token_ids = [int(t) for t in targets.tolist()]
    per_fact_attribs = [
        compute_donor_jlens_attrib(
            donor,
            prompts[i],
            gold_token_id=int(targets[i].item()),
            candidate_token_ids=cand_token_ids,
            layers=[layer_idx],
            positions=[-1],
            ans_pos=-1,
            a_null_by_layer=a_null_by_layer,
            compute_rot_q2pi=True,
            compute_svd=True,
            orth_seed=0,
            top_k_max=16,
        )
        for i in range(prompts.shape[0])
    ]
    agg_top = aggregate_batch_attrib(
        per_fact_attribs, layers=[layer_idx], k=k_neurons, metric="attr_jlens", mode="max"
    )
    jlens_selected = sorted(int(x) for x in agg_top[layer_idx].tolist())
    # Require J-lens (with zero hardcoding) to recover the majority of planted memory neurons
    # and drive exact <1e-4 logit parity when those J-lens-selected neurons are ablated & grafted back!
    n_overlap = len(set(jlens_selected) & set(planted_idx))
    _require(
        n_overlap >= k_neurons - 1,
        f"J-lens failed to isolate planted neurons: selected={jlens_selected} vs planted={planted_idx} (overlap={n_overlap})",
    )

    # Roundtrip compact donor bundle through disk (fp32 for exact parity check + bf16 compact check) via KeygraftCache
    with tempfile.TemporaryDirectory() as tmpdir:
        cache = KeygraftCache(Path(tmpdir) / "run_dryrun")
        bundle_fp32_path = cache.donor_bundle_path
        export_donor_graft_bundle(
            donor,
            layers=[layer_idx],
            selected_indices_by_layer={layer_idx: agg_top[layer_idx]},
            a_null_by_layer=a_null_by_layer,
            output_path=bundle_fp32_path,
            weight_dtype=torch.float32,
            include_full_weights=False,
        )
        reloaded_bundle = load_donor_graft_bundle(bundle_fp32_path)
        slice_dict = reloaded_bundle["slices"][layer_idx]
        local_idx = remap_global_indices_to_bundle_slice(slice_dict, agg_top[layer_idx])
        _require(int(local_idx.numel()) == k_neurons, "Bundle slice remapping returned wrong count")

        # Also smoke-test default bf16 compact bundle export/load
        bf16_path = Path(tmpdir) / "donor_bundle_bf16.pt"
        export_donor_graft_bundle(
            donor,
            layers=[layer_idx],
            selected_indices_by_layer={layer_idx: agg_top[layer_idx]},
            a_null_by_layer=a_null_by_layer,
            output_path=bf16_path,
            weight_dtype=torch.bfloat16,
            include_full_weights=False,
        )
        _ = load_donor_graft_bundle(bf16_path)

    # Capture donor pre-MLP calibration activations via ResidualCaptureHook.
    with ResidualCaptureHook(donor, layers=[layer_idx], site="pre_mlp") as cap_a:
        with torch.no_grad():
            donor(calib_prompts)
        z_a = cap_a.captured[layer_idx].reshape(-1, d_a)

    # ------------------------------------------------------------------
    # 4c. G0_PLANTED end-to-end weight-graft using J-lens-selected bundle slice:
    #     exact logit parity < 1e-4 vs intact twin + negative corruptions (mu_A=0, s_pull*3, wrong Q')
    # ------------------------------------------------------------------
    planted_results: dict[str, Any] = {}
    last_full_slice: DonorSlice | None = None
    for mode_name, extra_dim in (("square_d32", 0), ("semi_orth_d48", 16)):
        d_b = d_a + extra_dim
        q_mat = sample_haar_orthogonal(d_out=d_b, d_in=d_a, seed=("dryrun_hooks_twin", mode_name))
        twin = build_planted_rotated_twin(donor, q_mat, pad_extra_dim=extra_dim)

        with torch.no_grad():
            intact_logits = _extract_logits(twin(prompts)).float()

        with ResidualCaptureHook(twin, layers=[layer_idx], site="pre_mlp") as cap_b:
            with torch.no_grad():
                twin(calib_prompts)
            z_b = cap_b.captured[layer_idx].reshape(-1, d_b)

        pm_true = fit_procrustes(z_a, z_b)
        pm_wrong = make_random_orth_map(pm_true, seed=("dryrun_wrong_Q", mode_name))

        # Zero-ablate the J-lens-selected neurons inside B_twin's layer 1 MLP -> planted absent facts!
        with torch.no_grad():
            twin_mlp = twin.model.layers[layer_idx].mlp
            _require(isinstance(twin_mlp, SyntheticSwiGLUMLP), "Expected SyntheticSwiGLUMLP on twin")
            twin_mlp.down_proj.weight[:, jlens_selected] = 0.0
            preds_ablated = _extract_logits(twin(prompts))[:, -1, :].argmax(dim=-1)
        acc_ablated = float((preds_ablated == targets).float().mean().item())
        _require(
            acc_ablated <= 0.125,
            f"Expected ablated twin ({mode_name}) to lose planted memories, got acc={acc_ablated}",
        )

        # Build DonorSlice directly from the reloaded sparse donor bundle (Pass 1 -> disk -> Pass 2)!
        slice_bundle_true = DonorSlice(
            l_A=layer_idx,
            norm_weight=slice_dict["norm_weight"],
            norm_eps=slice_dict["norm_eps"],
            W_gate=slice_dict["W_gate"],
            W_up=slice_dict["W_up"],
            W_down=slice_dict["W_down"],
            R=pm_true.R,
            mu_A=pm_true.mu_A,
            mu_B=pm_true.mu_B,
            s_pull=pm_true.s_pull,
            s_push=pm_true.s_push,
            a_null_mean=slice_dict["a_null_mean"],
            d_act_A_full=slice_dict["d_act_A_full"],
            neuron_indices=slice_dict["neuron_indices"],
        )
        slice_wrong = DonorSlice(
            l_A=layer_idx,
            norm_weight=slice_dict["norm_weight"],
            norm_eps=slice_dict["norm_eps"],
            W_gate=slice_dict["W_gate"],
            W_up=slice_dict["W_up"],
            W_down=slice_dict["W_down"],
            R=pm_wrong.R,
            mu_A=pm_wrong.mu_A,
            mu_B=pm_wrong.mu_B,
            s_pull=pm_wrong.s_pull,
            s_push=pm_wrong.s_push,
            d_act_A_full=slice_dict["d_act_A_full"],
            neuron_indices=slice_dict["neuron_indices"],
        )
        # Negative corruption 1: mu_A = 0
        slice_bad_mu = DonorSlice(
            l_A=layer_idx,
            norm_weight=slice_dict["norm_weight"],
            norm_eps=slice_dict["norm_eps"],
            W_gate=slice_dict["W_gate"],
            W_up=slice_dict["W_up"],
            W_down=slice_dict["W_down"],
            R=pm_true.R,
            mu_A=torch.zeros_like(pm_true.mu_A),
            mu_B=pm_true.mu_B,
            s_pull=pm_true.s_pull,
            s_push=pm_true.s_push,
            d_act_A_full=slice_dict["d_act_A_full"],
            neuron_indices=slice_dict["neuron_indices"],
        )
        # Negative corruption 2: s_pull * 3.0
        slice_bad_spull = DonorSlice(
            l_A=layer_idx,
            norm_weight=slice_dict["norm_weight"],
            norm_eps=slice_dict["norm_eps"],
            W_gate=slice_dict["W_gate"],
            W_up=slice_dict["W_up"],
            W_down=slice_dict["W_down"],
            R=pm_true.R,
            mu_A=pm_true.mu_A,
            mu_B=pm_true.mu_B,
            s_pull=pm_true.s_pull * 3.0,
            s_push=pm_true.s_push,
            d_act_A_full=slice_dict["d_act_A_full"],
            neuron_indices=slice_dict["neuron_indices"],
        )

        graft_true = ParallelDonorGraft(
            slice_bundle_true,
            arm="native_topk_jlens",
            k=k_neurons,
            selected_indices=local_idx,
            all_pos=True,
            record_write_norms=True,
        )
        graft_wrong = ParallelDonorGraft(
            slice_wrong, arm="native_topk_jlens", k=k_neurons, selected_indices=local_idx, all_pos=True
        )
        graft_bad_mu = ParallelDonorGraft(
            slice_bad_mu, arm="native_topk_jlens", k=k_neurons, selected_indices=local_idx, all_pos=True
        )
        graft_bad_spull = ParallelDonorGraft(
            slice_bad_spull, arm="native_topk_jlens", k=k_neurons, selected_indices=local_idx, all_pos=True
        )

        with MultiLayerGraftSchedule(twin, [(layer_idx, graft_true)]) as sched_true:
            with torch.no_grad():
                logits_true = _extract_logits(twin(prompts)).float()
            ref_norms = sched_true.get_recorded_write_norms()[layer_idx]
        with MultiLayerGraftSchedule(twin, [(layer_idx, graft_wrong)]):
            with torch.no_grad():
                logits_wrong = _extract_logits(twin(prompts)).float()
        with MultiLayerGraftSchedule(twin, [(layer_idx, graft_bad_mu)]):
            with torch.no_grad():
                logits_bad_mu = _extract_logits(twin(prompts)).float()
        with MultiLayerGraftSchedule(twin, [(layer_idx, graft_bad_spull)]):
            with torch.no_grad():
                logits_bad_spull = _extract_logits(twin(prompts)).float()

        acc_true = float((logits_true[:, -1, :].argmax(dim=-1) == targets).float().mean().item())
        acc_wrong = float((logits_wrong[:, -1, :].argmax(dim=-1) == targets).float().mean().item())
        logit_diff_true = float((logits_true - intact_logits).abs().max().item())
        logit_diff_bad_mu = float((logits_bad_mu - intact_logits).abs().max().item())
        logit_diff_bad_spull = float((logits_bad_spull - intact_logits).abs().max().item())

        _require(
            acc_true >= 0.90,
            f"G0_PLANTED ({mode_name}) weight graft failed recovery >= 0.90: got {acc_true}",
        )
        _require(
            logit_diff_true < 1e-4,
            f"G0_PLANTED ({mode_name}) exact logit parity vs intact twin failed: {logit_diff_true}",
        )
        _require(
            logit_diff_bad_mu > 1e-2,
            f"G0_PLANTED ({mode_name}) mu_A=0 corruption failed to break parity: {logit_diff_bad_mu}",
        )
        _require(
            logit_diff_bad_spull > 1e-2,
            f"G0_PLANTED ({mode_name}) s_pull*3 corruption failed to break parity: {logit_diff_bad_spull}",
        )
        _require(
            acc_wrong < acc_true and acc_wrong <= 0.25,
            f"G0_PLANTED ({mode_name}) wrong Q' control failed to drop: true={acc_true}, wrong={acc_wrong}",
        )

        # Full-layer donor slice for rot_hidden_q2pi live iso-energy matching & SVD checks
        full_slice = DonorSlice(
            l_A=layer_idx,
            norm_weight=donor_norm_w,
            norm_eps=donor_norm_eps,
            W_gate=donor_mlp.gate_proj.weight.detach().float(),
            W_up=donor_mlp.up_proj.weight.detach().float(),
            W_down=donor_mlp.down_proj.weight.detach().float(),
            R=pm_true.R,
            mu_A=pm_true.mu_A,
            mu_B=pm_true.mu_B,
            s_pull=pm_true.s_pull,
            s_push=pm_true.s_push,
        )
        last_full_slice = full_slice
        graft_rot = ParallelDonorGraft(
            full_slice,
            arm="rot_hidden_q2pi",
            k=k_neurons,
            selected_indices=list(range(k_neurons)),
            all_pos=True,
            iso_energy_target_norm=ref_norms,
            record_write_norms=True,
        )
        with MultiLayerGraftSchedule(twin, [(layer_idx, graft_rot)]) as sched_rot:
            with torch.no_grad():
                _extract_logits(twin(prompts))
            matched_norms = sched_rot.get_recorded_write_norms()[layer_idx]

        live_iso_err = float(
            ((matched_norms - ref_norms).abs() / ref_norms.clamp_min(1e-12)).max().item()
        )
        _require(live_iso_err < 1e-5, f"Live iso-energy graft matching error {live_iso_err} >= 1e-5")

        mode_entry: dict[str, Any] = {
            "d_B": d_b,
            "ablated_acc": acc_ablated,
            "graft_true_R_acc": acc_true,
            "graft_wrong_Q_acc": acc_wrong,
            "graft_max_logit_diff_vs_intact": logit_diff_true,
            "corrupt_muA0_max_logit_diff": logit_diff_bad_mu,
            "corrupt_spull3x_max_logit_diff": logit_diff_bad_spull,
            "live_iso_energy_max_rel_err": live_iso_err,
        }

        # 4d. Genuine orthogonal null-channel noise on padded semi-orthogonal twin (d_B=48)
        #     exercising s_pull != 1/s_pk and verifying s_pull recovers x_A cleanly while 1/s_pk shrinks!
        if extra_dim > 0:
            gen_n = torch.Generator(device="cpu").manual_seed(sha256_seed("dryrun_null_channels"))
            q_full, _ = torch.linalg.qr(
                torch.cat([q_mat, torch.randn((d_b, extra_dim), generator=gen_n)], dim=1)
            )
            q_null = q_full[:, d_a:]  # [48, 16], exact Q_mat^T @ Q_null == 0
            orth_chk = float(torch.linalg.norm(q_mat.T @ q_null).item())
            _require(orth_chk < 1e-5, f"Constructed null basis not orthogonal to Q_semi: {orth_chk}")

            # Generate genuine orthogonal null-channel variance matched to signal scale (projected
            # orthogonal to sample span of [z_a_c, 1] so finite-sample cross-cov is exact zero,
            # isolating the exact semi-orthogonal s_pull vs 1/s_pk geometry).
            za_c = z_a - z_a.mean(dim=0, keepdim=True)
            basis_a, _ = torch.linalg.qr(
                torch.cat([za_c, torch.ones((z_a.shape[0], 1), dtype=torch.float32)], dim=1),
                mode="reduced",
            )
            noise_raw = torch.randn((z_b.shape[0], extra_dim), generator=gen_n, dtype=torch.float32)
            noise_orth = noise_raw - basis_a @ (basis_a.T @ noise_raw)
            sig_std = float(za_c.std().item())
            noise_calib = noise_orth * (1.5 * sig_std / float(noise_orth.std().clamp_min(1e-6).item()))
            z_b_noisy = z_b + (noise_calib @ q_null.T)
            pm_noisy = fit_procrustes(z_a, z_b_noisy)
            _require(
                abs(pm_noisy.s_pull - (1.0 / pm_noisy.s_pk)) > 0.10,
                f"Noisy semi-orth s_pull ({pm_noisy.s_pull}) did not diverge from 1/s_pk ({1.0/pm_noisy.s_pk})",
            )
            _require(
                abs(pm_noisy.s_pull - 1.0) < 1e-4,
                f"Noisy semi-orth s_pull should recover ~1.0 despite orthogonal noise, got {pm_noisy.s_pull}",
            )

            # Inject live orthogonal null-channel noise at twin layer 1 pre-MLP during forward pass
            # and verify s_pull pullback recovers planted memories cleanly (100% acc)!
            noise_test = (
                torch.randn((prompts.shape[0], prompts.shape[1], extra_dim), generator=gen_n, dtype=torch.float32)
                * (1.5 * sig_std)
            )
            null_offset = noise_test @ q_null.T  # [B, T, 48]

            def _inject_null_pre(_mod: nn.Module, args: tuple[Any, ...]) -> tuple[Any, ...]:
                x = args[0]
                return ((x.float() + null_offset.to(x.device)).to(x.dtype), *args[1:])

            slice_noisy_spull = DonorSlice(
                l_A=layer_idx,
                norm_weight=slice_dict["norm_weight"],
                norm_eps=slice_dict["norm_eps"],
                W_gate=slice_dict["W_gate"],
                W_up=slice_dict["W_up"],
                W_down=slice_dict["W_down"],
                R=pm_noisy.R,
                mu_A=pm_noisy.mu_A,
                mu_B=pm_noisy.mu_B,
                s_pull=pm_noisy.s_pull,
                s_push=1.0,  # exact isometric push in the d_A subspace
                d_act_A_full=slice_dict["d_act_A_full"],
                neuron_indices=slice_dict["neuron_indices"],
            )
            graft_noisy = ParallelDonorGraft(
                slice_noisy_spull,
                arm="native_topk_jlens",
                k=k_neurons,
                selected_indices=local_idx,
                all_pos=True,
            )
            # Compare pullback accuracy: s_pull vs naive 1/s_pk on noisy z_b_noisy
            x_a_from_spull = pull_resid(z_b_noisy, pm_noisy, mode="pull")
            x_a_from_pkinv = pull_resid(z_b_noisy, pm_noisy, mode="pk_inv")
            err_spull = float((torch.linalg.norm(x_a_from_spull - z_a) / torch.linalg.norm(z_a)).item())
            err_pkinv = float((torch.linalg.norm(x_a_from_pkinv - z_a) / torch.linalg.norm(z_a)).item())
            _require(
                err_spull < 1e-3 and err_pkinv > 10.0 * err_spull,
                f"s_pull pullback failed to beat naive 1/s_pk under orthogonal noise: {err_spull} vs {err_pkinv}",
            )

            # Mount graft on noisy twin (pre_hook injects orthogonal null noise BEFORE both norm and graft!)
            h_null = twin.model.layers[layer_idx].post_attention_layernorm.register_forward_pre_hook(
                _inject_null_pre, prepend=True
            )
            try:
                with MultiLayerGraftSchedule(twin, [(layer_idx, graft_noisy)]):
                    with torch.no_grad():
                        logits_noisy_graft = _extract_logits(twin(prompts)).float()
            finally:
                h_null.remove()
            acc_noisy = float((logits_noisy_graft[:, -1, :].argmax(dim=-1) == targets).float().mean().item())
            _require(
                acc_noisy >= 0.90,
                f"Noisy semi-orth twin graft failed recovery under orthogonal noise: acc={acc_noisy}",
            )
            mode_entry["orthogonal_null_noise_check"] = {
                "s_pull": pm_noisy.s_pull,
                "inv_s_pk": 1.0 / pm_noisy.s_pk,
                "pullback_err_spull": err_spull,
                "pullback_err_naive_pkinv": err_pkinv,
                "noisy_graft_acc": acc_noisy,
            }

        planted_results[mode_name] = mode_entry

    # 4e. Verify svd_matched_rank_share exact k_keep / r invariant across BOTH dense & MoE stubs
    svd_checks: dict[str, Any] = {}
    moe_adapter = inspect_model(moe_model, warn_on_post_norm=False)
    moe_spec = moe_adapter.get_layer(0)
    _require(moe_spec.is_moe, "Expected moe_model layer 0 to be MoE")

    k_req = 24
    d_act_dense = int(donor.config.intermediate_size)
    r_dense = min(d_a, d_act_dense)
    _require(last_full_slice is not None, "Missing full slice for SVD test")
    svd_dense_graft = ParallelDonorGraft(
        last_full_slice,
        arm="svd_matched_rank_share",
        k=k_req,
        svd_selection="static_top_sigma",
        all_pos=True,
    )
    _require(svd_dense_graft.svd_meta is not None, "Missing svd_meta on svd_matched_rank_share graft")
    expected_k_dense = max(1, int(math.floor((k_req / float(d_act_dense)) * r_dense)))
    _require(svd_dense_graft.k_active == expected_k_dense, "Dense SVD rank-share k_active mismatch")
    _require(
        abs(svd_dense_graft.svd_meta["rank_share"] - (expected_k_dense / float(r_dense))) < 1e-12,
        "Dense SVD rank_share mismatch",
    )
    svd_checks["dense_stub"] = dict(svd_dense_graft.svd_meta)

    d_moe = int(moe_spec.d_model)
    d_act_moe = int(moe_spec.d_act)
    k_moe_req = max(1, d_act_moe // 4)
    r_moe = min(d_moe, d_act_moe)
    moe_share = compute_svd_rank_share_k(k=k_moe_req, d_act_A=d_act_moe, d_model_A=d_moe)
    expected_k_moe = max(1, int(math.floor((k_moe_req / float(d_act_moe)) * r_moe)))
    _require(moe_share["k_svd"] == expected_k_moe, "MoE SVD rank-share k_svd mismatch")
    _require(
        abs(moe_share["rank_share"] - (expected_k_moe / float(r_moe))) < 1e-12,
        "MoE SVD rank_share mismatch",
    )
    svd_checks["moe_stub"] = moe_share

    # 4f. Unit check of match_write_energy_to_target_norm < 1e-5
    gen = torch.Generator(device="cpu").manual_seed(sha256_seed("dryrun_iso_energy"))
    ref_delta = torch.randn((4, 4, d_a), generator=gen, dtype=torch.float32) * 1.7
    cand_delta = torch.randn((4, 4, d_a), generator=gen, dtype=torch.float32) * 0.4
    ref_norm = torch.linalg.norm(ref_delta, dim=-1)
    matched, iso_stats = match_write_energy_to_target_norm(cand_delta, ref_norm)
    matched_norm = torch.linalg.norm(matched, dim=-1)
    iso_rel_err = float(((matched_norm - ref_norm).abs() / ref_norm.clamp_min(1e-12)).max().item())
    _require(iso_rel_err < 1e-5, f"Iso-energy write matching error {iso_rel_err} >= 1e-5")

    return {
        "g0_ident_swap_max_logit_diff": ident_swap_diff,
        "g0_ident_mlp_max_logit_diff": ident_max_diff,
        "jlens_recovered_neurons": jlens_selected,
        "bundle_roundtrip_ok": True,
        "planted_graft": planted_results,
        "svd_rank_share_checks": svd_checks,
        "unit_iso_energy_max_rel_err": iso_rel_err,
        "unit_iso_energy_stats": iso_stats,
        "passed": True,
    }


# ---------------------------------------------------------------------------
# Suite 5: data.py + gates.py (Splits, Alignment, Grading, Stratification, JSONL)
# ---------------------------------------------------------------------------


def _verify_data_suite(dense_model: SyntheticCausalLM) -> dict[str, Any]:
    # 5a. Offline synthetic PopQA-16-Cloze fixture + manifest_sha256 + strict zero subject overlap
    records = make_synthetic_popqa_fixture(n_per_relation=20)
    summary = summarize_dataset(records)
    _require(len(records) == 16 * 20, f"Expected 320 synthetic records, got {len(records)}")
    _require(set(summary["by_relation"].keys()) == set(ALL_RELATIONS), "Missing relations in synthetic fixture")
    _require(summary["by_relation_type"]["Type-I"] == len(TYPE_I_RELATIONS) * 20, "Type-I count mismatch")
    _require(summary["by_relation_type"]["Type-II"] == len(TYPE_II_RELATIONS) * 20, "Type-II count mismatch")
    _require(
        len(summary["manifest_sha256"]) == 64
        and summary["manifest_sha256"] == compute_dataset_manifest_sha256(records)
        and records[0].manifest_sha256 == summary["manifest_sha256"],
        "Deterministic manifest_sha256 mismatch",
    )

    split_counts = assert_zero_subject_overlap(records)
    _require(all(split_counts[s] > 0 for s in ("POOL_FIT", "POOL_VAL", "POOL_TEST")), "Empty split")
    _require(
        summary["test_ans_unseen_in_fit"] > 0 and summary["test_ans_seen_in_fit"] > 0,
        "Expected both ans_seen_in_fit and ans_unseen_in_fit subgroups",
    )

    # Verify inverse-relation subject tagging (#17): Paris as POOL_FIT subject tags France->Paris as seen_any!
    fit_subj_name = next(r.subj for r in records if r.split == "POOL_FIT")
    inv_probe = FactRecord(
        fact_id="inv_probe_0",
        subj_id="Q_INV_TEST",
        subj="InvProbeCountry",
        relation="capital",
        relation_type="Type-I",
        obj=fit_subj_name,
        obj_id="O_INV",
        possible_answers=[fit_subj_name],
        prompts={"T0": f"The capital of InvProbeCountry is"},
        subject_spans={"T0": (15, 30)},
        split="POOL_TEST",
    )
    tag_answer_seen_in_fit(list(records) + [inv_probe])
    _require(
        (not inv_probe.ans_seen_as_fit_ans) and inv_probe.ans_seen_as_fit_subj and inv_probe.ans_seen_in_fit_any,
        "tag_answer_seen_in_fit failed to flag inverse-relation POOL_FIT subject overlap!",
    )

    # Negative check: leaking a subject across splits MUST raise AssertionError!
    leaked_copy = make_synthetic_popqa_fixture(n_per_relation=10)
    fit_sample = next(r for r in leaked_copy if r.split == "POOL_FIT")
    test_sample = next(r for r in leaked_copy if r.split == "POOL_TEST")
    test_sample.subj_id = fit_sample.subj_id
    overlap_caught = False
    try:
        assert_zero_subject_overlap(leaked_copy)
    except AssertionError:
        overlap_caught = True
    _require(overlap_caught, "assert_zero_subject_overlap failed to catch injected subject leak!")

    # 5b. 3-shot ICL builder pulls strictly from POOL_FIT, rejects POOL_TEST, and NEVER copies query answer
    fit_pool = [r for r in records if r.split == "POOL_FIT"]
    test_pool = [r for r in records if r.split == "POOL_TEST"]
    icl_inst = build_icl_prompt(test_pool[0], fit_pool, template="T0", n_shots=3)
    _require(
        icl_inst.prompt[icl_inst.char_span[0] : icl_inst.char_span[1]] == test_pool[0].subj,
        "ICL query char_span mismatch",
    )
    icl_leak_caught = False
    try:
        build_icl_prompt(test_pool[0], test_pool, template="T0", n_shots=3)
    except ValueError:
        icl_leak_caught = True
    _require(icl_leak_caught, "build_icl_prompt failed to reject non-POOL_FIT exemplars!")

    # Verify build_icl_prompt refuses to fall back to an exemplar matching query's gold answer!
    same_ans_fit = [
        FactRecord(
            fact_id=f"same_ans_{i}",
            subj_id=f"Q_SA_{i}",
            subj=f"SubjSA{i}",
            relation=test_pool[0].relation,
            relation_type=test_pool[0].relation_type,
            obj=test_pool[0].obj,
            obj_id=test_pool[0].obj_id,
            possible_answers=list(test_pool[0].possible_answers),
            prompts=dict(test_pool[0].prompts),
            subject_spans=dict(test_pool[0].subject_spans),
            split="POOL_FIT",
        )
        for i in range(4)
    ]
    icl_same_ans_rejected = False
    try:
        build_icl_prompt(test_pool[0], same_ans_fit, template="T0", n_shots=3)
    except ValueError:
        icl_same_ans_rejected = True
    _require(icl_same_ans_rejected, "build_icl_prompt failed to reject exemplars with identical gold answer!")

    # 5c. Cross-tokenizer exact alignment (BOS fast tokenizer AND BOS-less slow tokenizer)
    tok_bos_fast = SyntheticSpaceTokenizer(add_bos=True, supports_offsets=True, vocab_size=128)
    tok_nobos_slow = SyntheticSpaceTokenizer(add_bos=False, supports_offsets=False, vocab_size=128)

    for tok_name, tok in (("bos_fast", tok_bos_fast), ("nobos_slow", tok_nobos_slow)):
        for rec in records[:32]:
            for tk in ("T0", "T1", "T2", "T3"):
                prompt, span = rec.get_prompt_and_span(tk)
                p = locate_subject_last_token(tok, prompt, rec.subj, char_span=span)
                ids = tok(prompt, add_special_tokens=True)["input_ids"]
                _require(
                    p >= 1 and len(ids) > p + 1,
                    f"{tok_name} invariant violated: p={p}, len={len(ids)}",
                )
        p_icl = locate_subject_last_token(
            tok, icl_inst.prompt, icl_inst.subject, char_span=icl_inst.char_span
        )
        _require(p_icl >= 1, f"{tok_name} ICL p < 1")

    # Explicit failing-input tests for SubjectAlignmentError!
    alignment_fail_cases_caught = 0
    # (i) trailing whitespace
    try:
        locate_subject_last_token(tok_bos_fast, "The capital of France is ", "France", char_span=(15, 21))
    except SubjectAlignmentError:
        alignment_fail_cases_caught += 1
    # (ii) BOS-less subject at position 0 (p == 0 < 1)
    try:
        locate_subject_last_token(tok_nobos_slow, "France is a nation", "France", char_span=(0, 6))
    except SubjectAlignmentError:
        alignment_fail_cases_caught += 1
    # (iii) BPE boundary merge violating prefix invariance
    tok_merge = SyntheticSpaceTokenizer(add_bos=True, supports_offsets=True, force_merge_boundary=" France is")
    try:
        locate_subject_last_token(tok_merge, "The capital of France is", "France", char_span=(15, 21))
    except SubjectAlignmentError:
        alignment_fail_cases_caught += 1
    # (iv) ambiguous subject without char_span
    try:
        locate_subject_last_token(tok_bos_fast, "The capital France or France is", "France")
    except SubjectAlignmentError:
        alignment_fail_cases_caught += 1
    _require(
        alignment_fail_cases_caught == 4,
        f"Expected 4/4 SubjectAlignmentError failing-input checks to trip, got {alignment_fail_cases_caught}",
    )

    # Verify "Niger" vs "Nigeria" trap & multi-word subject
    niger_prompt = "The country Nigeria borders Niger is"
    p_niger = locate_subject_last_token(tok_bos_fast, niger_prompt, "Niger")
    p_niger_exact = locate_subject_last_token(tok_bos_fast, niger_prompt, "Niger", char_span=(28, 33))
    _require(p_niger == p_niger_exact, "Niger vs Nigeria alignment mismatch")
    pi_multi = render_template("capital", "New South Wales", "T0")
    p_nsw = locate_subject_last_token(
        tok_nobos_slow, pi_multi.prompt, pi_multi.subject, char_span=pi_multi.char_span
    )
    _require(p_nsw >= 1, "Multi-word subject alignment failed")

    attn_mask = torch.tensor([[0, 0, 1, 1, 1, 1], [1, 1, 1, 1, 1, 1]], dtype=torch.long)
    shifted = adjust_positions_for_left_padding([2, 3], [4, 6], max_len=6, attention_mask=attn_mask)
    _require(shifted == [4, 3], f"Expected shifted [4, 3], got {shifted}")

    kept, drop_rep = filter_facts_for_tokenizers(
        records[:48], {"bos": tok_bos_fast, "nobos": tok_nobos_slow}, templates=("T0", "T1")
    )
    _require(len(kept) == 48 and drop_rep["dropped_total"] == 0, "Unexpected drops on clean synthetic fixture")
    _require(has_surface_leakage("The capital of New York is", ["New York"], subject="New York"), "Missed leak")
    _require(not has_surface_leakage("The work Hamlet was authored by", ["red"], subject="Hamlet"), "False leak")

    # 5d. Fair string grading (#18: reject "Mexico City" for "Mexico" and "Georgia Tech" for "Georgia"!)
    _require(grade_multi_match(" New York.\nThe capital", ["New York"]), "Valid punctuation continuation failed")
    _require(grade_multi_match(" the United States, in North America", ["United States"]), "Article strip failed")
    _require(grade_multi_match(" Mexico is a country", ["Mexico"]), "Lowercase continuation should match")
    _require(grade_multi_match(" Mexico\nCity", ["Mexico"]), "Newline continuation should match")
    _require(not grade_multi_match(" Mexico City.", ["Mexico"]), "BUG #18: 'Mexico City' wrongly matched 'Mexico'!")
    _require(not grade_multi_match(" Georgia Tech", ["Georgia"]), "BUG #18: 'Georgia Tech' wrongly matched 'Georgia'!")
    _require(not grade_multi_match(" New Delhi.", ["New York"]), "First-token collision 'New Delhi' matched 'New York'")
    _require(not grade_multi_match(" Yorkshire", ["York"]), "Alphanumeric suffix 'Yorkshire' matched 'York'")
    _require(are_answers_conflicting(["New York"], ["New York City"]), "Prefix conflict not detected")
    _require(not are_answers_conflicting(["Paris"], ["Berlin"]), "False conflict")

    swap_pairs = build_swap_pairs(test_pool)
    _require(len(swap_pairs) > 0, "No swap pairs produced")
    for host, donor_f in swap_pairs:
        _require(host.relation == donor_f.relation and host.subj_id != donor_f.subj_id, "Invalid swap pair")
        _require(not are_answers_conflicting(host.possible_answers, donor_f.possible_answers), "Conflicting swap pair")

    # 5e. Full-dataset candidate_pool_by_relation (#16) + default max_new_tokens=8 (#19) + <5 pool guard!
    full_cand_pool = build_candidate_pool_by_relation(records)
    eval_slice = test_pool[:8]
    grades = grade_answer_batch(
        dense_model,
        tok_bos_fast,
        eval_slice,
        template="T0",
        batch_size=4,
        candidate_pool_by_relation=full_cand_pool,
        compute_cand_rank=True,
        max_candidates=10,
    )
    _require(len(grades) == len(eval_slice), "Grade batch length mismatch")
    for g in grades:
        _require(math.isfinite(g.logp_target) and g.logp_target <= 0.0, "Invalid logp_target")
        _require(math.isfinite(g.logp_target_norm) and g.logp_target_norm <= 0.0, "Invalid logp_target_norm")
        _require(g.cand_rank is not None and 1 <= g.cand_rank <= g.cand_total, "Invalid cand_rank")
        _require(g.cand_rank_sum is not None and 1 <= g.cand_rank_sum <= g.cand_total, "Invalid cand_rank_sum")
        _require(g.cand_total >= 5, f"Expected cand_total >= 5 from full dataset pool, got {g.cand_total}")
        _require(len(g.generated_token_ids) == 8, f"Expected default max_new_tokens=8, got {len(g.generated_token_ids)}")

    # Verify small-pool ValueError guard trips on single-fact call without candidate_pool_by_relation!
    small_pool_caught = False
    try:
        grade_answer_batch(dense_model, tok_bos_fast, eval_slice[:1], compute_cand_rank=True)
    except ValueError:
        small_pool_caught = True
    _require(small_pool_caught, "grade_answer_batch failed to reject cand_total < 5 when allow_small_pool=False!")

    # 5f. Stratum classifier (all 4 primary strata incl. TEST_NEITHER_KNOWN) + per-relation majority baseline
    s_both = classify_fact_stratum(
        fact_id="f1", donor_pass_t0=True, donor_pass_t1=True, recip_pass_t0=True,
        recip_pass_icl=True, recip_pass_t1=True, recip_pass_t2=False, recip_pass_t3=False, recip_cand_rank=1,
    )
    s_dark = classify_fact_stratum(
        fact_id="f2", donor_pass_t0=True, donor_pass_t1=True, recip_pass_t0=False,
        recip_pass_icl=False, recip_pass_t1=True, recip_pass_t2=False, recip_pass_t3=False, recip_cand_rank=4,
    )
    s_absent = classify_fact_stratum(
        fact_id="f3", donor_pass_t0=True, donor_pass_t1=True, recip_pass_t0=False,
        recip_pass_icl=False, recip_pass_t1=False, recip_pass_t2=False, recip_pass_t3=False, recip_cand_rank=12,
    )
    s_neither = classify_fact_stratum(
        fact_id="f4", donor_pass_t0=False, donor_pass_t1=False, recip_pass_t0=False,
        recip_pass_icl=False, recip_pass_t1=False, recip_pass_t2=False, recip_pass_t3=False, recip_cand_rank=20,
    )
    _require(s_both.stratum == "TEST_BOTH_KNOWN", "TEST_BOTH_KNOWN mismatch")
    _require(s_dark.stratum == "TEST_DARK_MEM" and "paraphrase_T1" in s_dark.dark_triggers, "TEST_DARK_MEM mismatch")
    _require(s_absent.stratum == "TEST_TRULY_ABSENT" and s_absent.high_purity_rank_gt_5 is True, "TEST_TRULY_ABSENT mismatch")
    _require(s_neither.stratum == "TEST_NEITHER_KNOWN" and s_neither.strict_neither_absent is True, "TEST_NEITHER_KNOWN mismatch")

    maj = compute_majority_answer_baseline(fit_pool, test_pool)
    _require(maj["n_eval"] == len(test_pool) and 0.0 <= maj["overall_acc"] <= 1.0, "Majority baseline invalid")

    # 5g. Strict '\n'-only JSONL roundtrip with Unicode U+2028 / U+2029 line separators
    probe_records = [
        {"id": "rec_0", "text": "lineA\u2028lineB\u2029lineC", "val": 1},
        {"id": "rec_1", "text": "normal text", "val": 2},
    ]
    with tempfile.TemporaryDirectory() as tmpdir:
        p1 = Path(tmpdir) / "data_strict.jsonl"
        p2 = Path(tmpdir) / "gates_strict.jsonl"
        write_jsonl_strict(p1, probe_records)
        gates_write_jsonl_strict(p2, probe_records)

        raw_text = p1.read_text(encoding="utf-8")
        _require(len(raw_text.splitlines()) > len(probe_records), "Non-vacuity check on U+2028 splitlines failed")

        rt_data = read_jsonl_strict(p1)
        rt_gates = gates_read_jsonl_strict(p2)
        _require(rt_data == probe_records, f"data.read_jsonl_strict roundtrip mismatch: {rt_data}")
        _require(rt_gates == probe_records, f"gates.read_jsonl_strict roundtrip mismatch: {rt_gates}")

    return {
        "n_records": len(records),
        "manifest_sha256": summary["manifest_sha256"],
        "split_counts": split_counts,
        "inverse_fit_subj_caught": True,
        "overlap_leak_caught": overlap_caught,
        "icl_leak_caught": icl_leak_caught,
        "icl_same_ans_rejected": icl_same_ans_rejected,
        "alignment_fail_cases_caught": alignment_fail_cases_caught,
        "small_pool_guard_caught": small_pool_caught,
        "n_swap_pairs": len(swap_pairs),
        "majority_baseline_acc": maj["overall_acc"],
        "u2028_roundtrip_ok": True,
        "passed": True,
    }


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------


def run_dryrun(out_path: str | Path | None = None) -> dict[str, Any]:
    """Run all 5 KEYGRAFT weight-free CPU verification suites."""
    gen = torch.Generator(device="cpu").manual_seed(sha256_seed("dryrun_inputs_v1"))
    sample_ids = torch.randint(3, 120, (4, 8), generator=gen, dtype=torch.long)

    dense_model = SyntheticCausalLM(
        vocab_size=128, hidden_size=32, intermediate_size=96, num_layers=3, is_moe=False, seed_tag="dense_main"
    )
    moe_model = SyntheticCausalLM(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=96,
        num_layers=3,
        is_moe=True,
        num_experts=4,
        top_k=2,
        expert_intermediate_size=24,
        seed_tag="moe_main",
    )

    report: dict[str, Any] = {
        "suite_1_align": _verify_align_suite(),
        "suite_2_models": _verify_models_suite(dense_model, sample_ids),
        "suite_3_fork_engine": _verify_fork_engine_suite(dense_model, moe_model, sample_ids),
        "suite_4_hooks_attrib": _verify_hooks_and_attrib_suite(moe_model),
        "suite_5_data": _verify_data_suite(dense_model),
    }
    report["all_passed"] = all(bool(v.get("passed")) for v in report.values() if isinstance(v, dict))

    if out_path is not None:
        target = Path(out_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="KEYGRAFT weight-free CPU verification suite")
    parser.add_argument(
        "--out",
        type=str,
        default=None,
        help="Optional path to write JSON dryrun verification report.",
    )
    args = parser.parse_args()
    report = run_dryrun(out_path=args.out)
    print(json.dumps(report, indent=2))
    _require(bool(report["all_passed"]), "One or more KEYGRAFT dryrun suites failed!")


if __name__ == "__main__":
    main()
