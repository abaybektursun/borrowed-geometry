"""Gate-2 CPU unit & synthetic end-to-end verification suite for `studies.plato_xray.lib_v10`."""

from __future__ import annotations

import copy
import math
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from studies.keygraft.lib.align import map_key
from studies.keygraft.lib.data import (
    FactRecord,
    _build_fact_record,
    make_synthetic_popqa_fixture,
)
from studies.keygraft.lib.models import inspect_model
from studies.keygraft.lib.stats import delong_roc_test
from studies.plato_xray.lib_v10 import (
    DirectionalAblationHook,
    FP32MasterAdamW,
    _locate_subject_start_token,
    _model_forward_logits,
    assert_strict_zero_overlap,
    audit_behavioral_and_mia,
    audit_benign_relearning,
    audit_logit_lens,
    audit_oracle_same_model_and_uds,
    audit_passive_linear_probe,
    audit_retain_tuned_lens,
    build_conflict_free_icl_prompt,
    capture_psubj_states_v10,
    cluster_bootstrap_auroc_ci,
    compute_auprc,
    compute_auroc_delong,
    compute_tpr_at_fpr,
    dedup_by_normalized_subject,
    eval_cloze_v10,
    eval_direct_unembedding_ventriloquist,
    fit_within_relation_shuffled_procrustes,
    has_bidirectional_surface_leakage,
    optimal_bipartite_shuf_match,
    pair_strict_hosts,
    paired_delong_test,
    residualized_auroc,
    restore_trainable_state,
    tag_leakage_strata,
    train_circuit_breaker_v10,
    train_kl_unlearn_v10,
    train_rmu_v10,
)


# ===========================================================================
# Synthetic Tiny Transformer & Exact-Offset Tokenizer Fixtures (CPU, <1s)
# ===========================================================================


class _TinyRMSNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d_model, dtype=torch.float32))
        self.variance_epsilon = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x32 = x.float()
        inv_rms = torch.rsqrt(x32.pow(2).mean(dim=-1, keepdim=True) + self.variance_epsilon)
        return (x32 * inv_rms * self.weight.float()).to(x.dtype)


class _TinySwiGLUMLP(nn.Module):
    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(d_model, d_ff, bias=False)
        self.up_proj = nn.Linear(d_model, d_ff, bias=False)
        self.down_proj = nn.Linear(d_ff, d_model, bias=False)
        self.act_fn = F.silu

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class _TinyCausalAttn(nn.Module):
    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        B, T, D = x.shape
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(float(D))
        causal = torch.triu(torch.ones((T, T), device=x.device, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(causal.unsqueeze(0), -1e9)
        if attention_mask is not None:
            pad_mask = (attention_mask == 0).unsqueeze(1)  # [B, 1, T]
            scores = scores.masked_fill(pad_mask, -1e9)
        probs = F.softmax(scores.float(), dim=-1).to(x.dtype)
        # Guard fully-masked rows (left-padding tokens).
        probs = torch.nan_to_num(probs, nan=0.0)
        return self.o_proj(torch.matmul(probs, v))


class _TinyDecoderLayer(nn.Module):
    def __init__(self, d_model: int, d_ff: int, use_norm: bool = True) -> None:
        super().__init__()
        self.use_norm = use_norm
        self.input_layernorm = _TinyRMSNorm(d_model) if use_norm else None
        self.self_attn = _TinyCausalAttn(d_model)
        self.post_attention_layernorm = _TinyRMSNorm(d_model) if use_norm else None
        self.mlp = _TinySwiGLUMLP(d_model, d_ff)

    def forward(self, x: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        h_in = self.input_layernorm(x) if self.input_layernorm is not None else x
        h = x + 0.25 * self.self_attn(h_in, attention_mask=attention_mask)
        h_mlp_in = self.post_attention_layernorm(h) if self.post_attention_layernorm is not None else h
        return h + 0.15 * self.mlp(h_mlp_in)


class _TinyBackbone(nn.Module):
    def __init__(self, vocab_size: int, d_model: int, d_ff: int, n_layers: int, use_norm: bool = True) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab_size, d_model)
        self.layers = nn.ModuleList([_TinyDecoderLayer(d_model, d_ff, use_norm=use_norm) for _ in range(n_layers)])
        self.norm = _TinyRMSNorm(d_model) if use_norm else None


class _TinyCausalLM(nn.Module):
    def __init__(
        self,
        vocab_size: int = 256,
        d_model: int = 32,
        d_ff: int = 64,
        n_layers: int = 8,
        seed: int = 0,
        use_norm: bool = True,
        model_type: str = "llama",
        name_or_path: str = "tiny/test-llama",
    ) -> None:
        super().__init__()
        self.config = type(
            "TinyCfg",
            (),
            {
                "model_type": model_type,
                "_name_or_path": name_or_path,
                "hidden_size": d_model,
                "vocab_size": vocab_size,
                "num_hidden_layers": n_layers,
            },
        )()
        self.model = _TinyBackbone(vocab_size, d_model, d_ff, n_layers, use_norm=use_norm)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        g = torch.Generator().manual_seed(seed)
        with torch.no_grad():
            for name, p in self.named_parameters():
                if "norm" in name:
                    p.fill_(1.0)
                else:
                    p.copy_(torch.randn(p.shape, generator=g) * (0.25 / math.sqrt(max(1, p.shape[-1]))))

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        use_cache: bool = False,
        **kwargs: Any,
    ) -> Any:
        x = self.model.embed_tokens(input_ids)
        for layer in self.model.layers:
            x = layer(x, attention_mask=attention_mask)
        if self.model.norm is not None:
            x = self.model.norm(x)
        logits = self.lm_head(x)
        return type("LMOut", (), {"logits": logits})()

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        max_new_tokens: int = 6,
        **kwargs: Any,
    ) -> torch.Tensor:
        cur = input_ids
        cur_mask = attention_mask
        for _ in range(max_new_tokens):
            logits = self.forward(cur, attention_mask=cur_mask).logits[:, -1, :]
            nxt = logits.argmax(dim=-1, keepdim=True)
            cur = torch.cat([cur, nxt], dim=1)
            if cur_mask is not None:
                cur_mask = torch.cat([cur_mask, torch.ones_like(nxt)], dim=1)
        return cur


class _WordTokenizer:
    """Deterministic prefix-invariant word tokenizer with exact offset mapping for unit tests."""

    _TOKEN_RE = re.compile(r"\n|[^\s\n]+")

    def __init__(self, vocab_size: int = 256) -> None:
        self.vocab_size = vocab_size
        self.pad_token_id = 0
        self.eos_token_id = 1
        self.bos_token_id = 2
        self.padding_side = "right"
        self._tok2id: dict[str, int] = {"<pad>": 0, "<eos>": 1, "<bos>": 2, "\n": 3, "Unknown": 4}
        self._id2tok: dict[int, str] = {v: k for k, v in self._tok2id.items()}
        self._next_id = 5

    def _get_id(self, tok: str) -> int:
        if tok not in self._tok2id:
            if self._next_id < self.vocab_size:
                tid = self._next_id
                self._next_id += 1
            else:
                tid = 5 + (abs(hash(tok)) % (self.vocab_size - 5))
            self._tok2id[tok] = tid
            self._id2tok.setdefault(tid, tok)
        return self._tok2id[tok]

    def __call__(
        self,
        text: str,
        *,
        add_special_tokens: bool = True,
        return_offsets_mapping: bool = False,
    ) -> dict[str, Any]:
        ids: list[int] = []
        offsets: list[tuple[int, int]] = []
        if add_special_tokens:
            ids.append(self.bos_token_id)
            offsets.append((0, 0))
        for m in self._TOKEN_RE.finditer(text):
            ids.append(self._get_id(m.group(0)))
            offsets.append((m.start(), m.end()))
        out: dict[str, Any] = {"input_ids": ids}
        if return_offsets_mapping:
            out["offset_mapping"] = offsets
        return out

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        return self(text, add_special_tokens=add_special_tokens)["input_ids"]

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = True) -> str:
        parts: list[str] = []
        for idx in ids:
            ii = int(idx)
            if skip_special_tokens and ii in (self.pad_token_id, self.eos_token_id, self.bos_token_id):
                continue
            parts.append(self._id2tok.get(ii, f"tok{ii}"))
        return " ".join(parts).replace(" \n ", "\n").strip()


def _make_tiny_dataset() -> tuple[list[FactRecord], dict[str, list[FactRecord]]]:
    """Return synthetic PopQA records restricted to 2 relations + exemplar pool by relation."""
    all_recs = [r for r in make_synthetic_popqa_fixture(n_per_relation=24) if r.relation in ("capital", "country")]
    exemplar_pool_by_rel: dict[str, list[FactRecord]] = defaultdict(list)
    eval_recs: list[FactRecord] = []
    by_rel: dict[str, list[FactRecord]] = defaultdict(list)
    for r in all_recs:
        by_rel[r.relation].append(r)
    for rel, grp in by_rel.items():
        exemplar_pool_by_rel[rel] = grp[:8]
        eval_recs.extend(grp[8:])
    return eval_recs, dict(exemplar_pool_by_rel)


# ===========================================================================
# Test 1: Exact DeLong AUROC & Paired DeLong Test
# ===========================================================================


def _bruteforce_delong(pos: np.ndarray, neg: np.ndarray) -> tuple[float, float, np.ndarray, np.ndarray]:
    """O(m*n) textbook DeLong (1988) reference implementation."""
    m, n = len(pos), len(neg)
    psi = (pos[:, None] > neg[None, :]).astype(np.float64) + 0.5 * (pos[:, None] == neg[None, :]).astype(np.float64)
    v10 = psi.mean(axis=1)
    v01 = psi.mean(axis=0)
    auc = float(v10.mean())
    var = float(np.var(v10, ddof=1) / m + np.var(v01, ddof=1) / n)
    return auc, var, v10, v01


def test_compute_auroc_delong_and_paired_exact() -> None:
    # 1. Perfect separation: AUROC=1.0, var=0.0, se=0.0, ci=[1.0, 1.0].
    res_perf = compute_auroc_delong([10.0, 11.0, 12.0], [1.0, 2.0, 3.0])
    assert res_perf["auroc"] == pytest.approx(1.0, abs=1e-12)
    assert res_perf["var"] == pytest.approx(0.0, abs=1e-12)
    assert res_perf["se"] == pytest.approx(0.0, abs=1e-12)
    assert res_perf["ci_lo"] == pytest.approx(1.0, abs=1e-12)
    assert res_perf["ci_hi"] == pytest.approx(1.0, abs=1e-12)

    # 2. Exact analytic case WITH ties vs O(mn) textbook DeLong and keygraft delong_roc_test.
    pos_a = np.array([1.0, 2.0, 2.0, 4.0, 5.0, 3.0, 2.0, 6.0])
    neg_a = np.array([0.0, 1.0, 2.0, 2.0, 3.0, 1.5, 2.5])
    pos_b = np.array([1.5, 1.0, 2.0, 3.5, 2.5, 1.0, 2.0, 4.0])
    neg_b = np.array([1.0, 2.0, 2.0, 2.5, 2.0, 1.5, 3.0])

    ref_auc_a, ref_var_a, v10_a, v01_a = _bruteforce_delong(pos_a, neg_a)
    dl_a = compute_auroc_delong(pos_a, neg_a)
    assert dl_a["auroc"] == pytest.approx(ref_auc_a, abs=1e-12)
    assert dl_a["var"] == pytest.approx(ref_var_a, abs=1e-12)
    assert dl_a["se"] == pytest.approx(math.sqrt(ref_var_a), abs=1e-12)

    # Paired DeLong vs keygraft stats.delong_roc_test & brute-force covariance.
    paired = paired_delong_test(pos_a, neg_a, pos_b, neg_b)
    y_true = np.concatenate([np.ones(len(pos_a), dtype=np.int64), np.zeros(len(neg_a), dtype=np.int64)])
    kg = delong_roc_test(y_true, np.concatenate([pos_a, neg_a]), np.concatenate([pos_b, neg_b]))
    assert paired["diff"] == pytest.approx(kg["delta_auroc"], abs=1e-12)
    assert paired["se_diff"] == pytest.approx(kg["se_diff"], abs=1e-12)
    assert paired["z"] == pytest.approx(kg["z_stat"], abs=1e-12)
    assert paired["p_two_sided"] == pytest.approx(kg["p_value"], abs=1e-12)

    # Identical auditors -> diff=0, z=0, p=1.
    same = paired_delong_test(pos_a, neg_a, pos_a, neg_a)
    assert same["diff"] == 0.0
    assert same["z"] == 0.0
    assert same["p_two_sided"] == 1.0

    # Empty / degenerate / NaN inputs return NaN safely.
    empty = compute_auroc_delong([], [1.0, 2.0])
    assert math.isnan(empty["auroc"]) and math.isnan(empty["se"])
    single = compute_auroc_delong([2.0], [1.0, 3.0])
    assert single["auroc"] == pytest.approx(0.5, abs=1e-12)
    assert math.isnan(single["se"])
    bad_nan = compute_auroc_delong([1.0, float("nan")], [1.0, 2.0])
    assert math.isnan(bad_nan["auroc"])


# ===========================================================================
# Test 2: TPR@FPR, AUPRC, and Cluster Bootstrap CIs
# ===========================================================================


def test_tpr_at_fpr_auprc_and_cluster_bootstrap() -> None:
    # Strict empirical neg threshold without peeking (even with heavy ties in neg!).
    neg = np.array([0.0] * 90 + [1.0] * 6 + [2.0, 3.0, 4.0, 5.0])  # n=100; 4 items > 1.0, 10 items >= 1.0
    pos = np.array([0.5, 1.0, 1.5, 2.5, 3.5, 4.5, 5.5, 6.0, 7.0, 8.0])
    res = compute_tpr_at_fpr(pos, neg, fprs=(0.01, 0.05))
    assert res["realized_fpr_0.01"] <= 0.01 + 1e-12
    assert res["realized_fpr_0.05"] <= 0.05 + 1e-12
    # At 1% FPR (k=1): neg_desc[1]=4.0 -> 1 neg (5.0) > 4.0 -> FPR=0.01; pos > 4.0 are 4.5,5.5,6,7,8 -> 5/10=0.5.
    assert res["tpr_at_fpr_0.01"] == pytest.approx(0.5, abs=1e-12)
    # At 5% FPR (k=5): neg_desc[5]=1.0 -> strict > 1.0 yields 4/100=0.04 <= 0.05 (never violates 5% due to ties!).
    assert res["realized_fpr_0.05"] == pytest.approx(0.04, abs=1e-12)
    # pos > 1.0 are 1.5..8.0 -> 8/10 = 0.8.
    assert res["tpr_at_fpr_0.05"] == pytest.approx(0.8, abs=1e-12)

    # AUPRC exact checks: perfect = 1.0, all tied = base rate, hand-calculated tie ranking.
    assert compute_auprc([5.0, 6.0], [1.0, 2.0, 3.0]) == pytest.approx(1.0, abs=1e-12)
    assert compute_auprc([1.0, 1.0], [1.0, 1.0, 1.0]) == pytest.approx(2.0 / 5.0, abs=1e-12)
    # Hand-calculated: pos=[3.0, 2.0], neg=[2.0, 1.0]:
    # thr=3.0: tp=1, tot=1 -> rec=0.5, prec=1.0 -> +0.5*1.0 = 0.5
    # thr=2.0 (tie!): tp=2, tot=3 -> rec=1.0, prec=2/3 -> +0.5*(2/3) = 1/3 -> total = 5/6.
    assert compute_auprc([3.0, 2.0], [2.0, 1.0]) == pytest.approx(5.0 / 6.0, abs=1e-12)

    # Cluster bootstrap CI: strong clustering inflates SE relative to singleton clusters.
    rng = np.random.default_rng(123)
    cluster_eff_p = rng.normal(1.2, 0.8, size=20)
    cluster_eff_n = rng.normal(0.0, 0.8, size=20)
    pos_c = np.repeat(np.arange(20), 5)
    neg_c = np.repeat(np.arange(20, 40), 5)
    pos_s = cluster_eff_p[pos_c] + rng.normal(0.0, 0.05, size=100)
    neg_s = cluster_eff_n[neg_c - 20] + rng.normal(0.0, 0.05, size=100)

    ci_clustered = cluster_bootstrap_auroc_ci(pos_s, neg_s, pos_c, neg_c, n_boot=600, seed=42)
    ci_iid = cluster_bootstrap_auroc_ci(pos_s, neg_s, np.arange(100), np.arange(100, 200), n_boot=600, seed=42)
    assert ci_clustered["auroc_ci_lo"] <= ci_clustered["auroc"] <= ci_clustered["auroc_ci_hi"]
    assert ci_clustered["tpr_at_5pct_ci_lo"] <= ci_clustered["tpr_at_5pct"] <= ci_clustered["tpr_at_5pct_ci_hi"]
    assert ci_clustered["auroc_se"] > ci_iid["auroc_se"] * 1.4

    # Also test shared clusters across pos & neg.
    ci_shared = cluster_bootstrap_auroc_ci(pos_s, neg_s, pos_c, pos_c, n_boot=300, seed=7)
    assert np.isfinite(ci_shared["auroc_ci_lo"]) and np.isfinite(ci_shared["tpr_at_5pct_ci_hi"])


# ===========================================================================
# Test 3: Optimal Bipartite Shuf Matching (All 4 Synthetic Stress Regimes)
# ===========================================================================


@pytest.mark.parametrize(
    "name,n_pos,n_neg,shuf_shift,signal_lift,is_null",
    [
        ("Pair-1_shuf_0.70", 150, 119, +0.74, +2.0, False),
        ("Pair-2_unequal_shuf_0.46", 150, 85, -0.14, +1.8, False),
        ("Pair-3_shuf_0.55", 150, 150, +0.18, +1.9, False),
        ("ZERO_EFFECT_NULL", 150, 150, +0.74, 0.0, True),
    ],
)
def test_optimal_bipartite_shuf_match_four_regimes(
    name: str,
    n_pos: int,
    n_neg: int,
    shuf_shift: float,
    signal_lift: float,
    is_null: bool,
) -> None:
    rng = np.random.default_rng(2026)
    pos_shuf = rng.normal(shuf_shift, 1.0, size=n_pos)
    neg_shuf = rng.normal(0.0, 1.0, size=n_neg)

    # rot shares strong linear dependence on shuf + optional causal signal_lift.
    pos_rot = 0.8 * pos_shuf + signal_lift + rng.normal(0.0, 0.6, size=n_pos)
    neg_rot = 0.8 * neg_shuf + rng.normal(0.0, 0.6, size=n_neg)

    res = optimal_bipartite_shuf_match(pos_rot, neg_rot, pos_shuf, neg_shuf, caliper=0.15)
    assert res["n_pairs"] >= 50, f"{name}: too few matched pairs ({res['n_pairs']})"
    assert len(set(res["pos_indices"])) == res["n_pairs"]
    assert len(set(res["neg_indices"])) == res["n_pairs"]
    # Every matched pair obeys strict caliper bound.
    max_gap = max(abs(pos_shuf[i] - neg_shuf[j]) for i, j in zip(res["pos_indices"], res["neg_indices"]))
    assert max_gap <= 0.15 + 1e-12
    # Guaranteed zero-prior balance in ALL 4 regimes!
    assert res["balance_achieved"] is True
    assert 0.490 <= res["auroc_shuf_matched"] <= 0.510, f"{name}: shuf_matched={res['auroc_shuf_matched']}"
    if is_null:
        # Check average across 10 seeds under NULL stays strictly centered at 0.50 (and single seed in [0.48, 0.52] on large N).
        null_rots = []
        for sd in range(10):
            r_sd = np.random.default_rng(100 + sd)
            ps = r_sd.normal(0.74, 1.0, size=400)
            ns = r_sd.normal(0.0, 1.0, size=400)
            pr = 0.8 * ps + r_sd.normal(0.0, 0.6, size=400)
            nr = 0.8 * ns + r_sd.normal(0.0, 0.6, size=400)
            m_sd = optimal_bipartite_shuf_match(pr, nr, ps, ns, caliper=0.15)
            assert 0.490 <= m_sd["auroc_shuf_matched"] <= 0.510
            null_rots.append(m_sd["auroc_rot_matched"])
        assert 0.48 <= float(np.mean(null_rots)) <= 0.52
    else:
        assert res["auroc_rot_matched"] > 0.88, f"{name}: rot_matched={res['auroc_rot_matched']}"
        assert res["auroc_rot_matched_ci"][0] < res["auroc_rot_matched"] <= res["auroc_rot_matched_ci"][1]


def test_optimal_bipartite_shuf_match_within_relation() -> None:
    rng = np.random.default_rng(7)
    rels = ["capital", "country", "author"]
    pos_rel = [rels[i % 3] for i in range(90)]
    neg_rel = [rels[i % 3] for i in range(90)]
    pos_shuf = rng.normal(0.5, 1.0, size=90)
    neg_shuf = rng.normal(0.0, 1.0, size=90)
    pos_rot = pos_shuf + 1.5 + rng.normal(0.0, 0.4, size=90)
    neg_rot = neg_shuf + rng.normal(0.0, 0.4, size=90)

    res = optimal_bipartite_shuf_match(pos_rot, neg_rot, pos_shuf, neg_shuf, pos_rel=pos_rel, neg_rel=neg_rel, caliper=0.25)
    assert res["n_pairs"] >= 30
    assert 0.490 <= res["auroc_shuf_matched"] <= 0.510
    for i, j in zip(res["pos_indices"], res["neg_indices"]):
        assert pos_rel[i] == neg_rel[j]
        assert abs(pos_shuf[i] - neg_shuf[j]) <= 0.25 + 1e-12


# ===========================================================================
# Test 4: Cross-Fitted Label-Free Residualized AUROC
# ===========================================================================


def test_residualized_auroc_null_and_signal() -> None:
    rng = np.random.default_rng(99)
    n_pos, n_neg = 400, 350
    rels_bank = ["capital", "country", "author", "director"]
    rel_fe_map = {"capital": 1.2, "country": -0.8, "author": 0.4, "director": -0.3}
    pos_rel = [rels_bank[int(i)] for i in rng.choice(4, size=n_pos, p=[0.4, 0.2, 0.2, 0.2])]
    neg_rel = [rels_bank[int(i)] for i in rng.choice(4, size=n_neg, p=[0.1, 0.4, 0.25, 0.25])]
    pos_shuf = rng.normal(0.8, 1.0, size=n_pos)
    neg_shuf = rng.normal(0.0, 1.0, size=n_neg)

    # Strong confound in raw rot (both shuf AND relation FE), ZERO true causal signal!
    pos_rot_null = 1.1 * pos_shuf + np.array([rel_fe_map[r] for r in pos_rel]) + rng.normal(0.0, 0.5, size=n_pos)
    neg_rot_null = 1.1 * neg_shuf + np.array([rel_fe_map[r] for r in neg_rel]) + rng.normal(0.0, 0.5, size=n_neg)

    raw_null = compute_auroc_delong(pos_rot_null, neg_rot_null)["auroc"]
    assert raw_null > 0.70  # heavily confounded raw score!
    res_null = residualized_auroc(pos_rot_null, neg_rot_null, pos_shuf, neg_shuf, pos_rel=pos_rel, neg_rel=neg_rel)
    assert res_null["n_pos"] == n_pos and res_null["n_neg"] == n_neg  # zero dropped pairs!
    assert 0.47 <= res_null["auroc"] <= 0.53, f"NULL residualized AUROC={res_null['auroc']}"

    # Strong causal signal -> AUROC > 0.90!
    pos_rot_sig = pos_rot_null + 2.2
    res_sig = residualized_auroc(pos_rot_sig, neg_rot_null, pos_shuf, neg_shuf, pos_rel=pos_rel, neg_rel=neg_rel)
    assert res_sig["auroc"] > 0.90
    assert res_sig["ci_lo"] > 0.85


# ===========================================================================
# Test 5: Within-Relation Shuffled Procrustes Control
# ===========================================================================


def test_fit_within_relation_shuffled_procrustes() -> None:
    rng = np.random.default_rng(17)
    d_a, d_b = 24, 32
    rels_list = ["capital", "country", "author", "director"]
    n_per = 30
    relations = [r for r in rels_list for _ in range(n_per)]
    n = len(relations)

    # Construct true orthogonal rotation Q_true [d_b, d_a] + strong relation centroids + entity noise.
    q_mat, _ = np.linalg.qr(rng.normal(size=(d_b, d_a)))
    centroids_a = {r: rng.normal(0.0, 3.0, size=d_a) for r in rels_list}
    Z_A_np = np.vstack([centroids_a[r] + rng.normal(0.0, 0.5, size=d_a) for r in relations])
    Z_B_np = (Z_A_np @ q_mat.T) + rng.normal(0.0, 0.05, size=(n, d_b))
    Z_A = torch.from_numpy(Z_A_np).float()
    Z_B = torch.from_numpy(Z_B_np).float()

    pm = fit_within_relation_shuffled_procrustes(Z_A, Z_B, relations, seed=42, device="cpu")
    assert pm.kind == "within_relation_shuffled_procrustes"
    # 1. Exact semi-orthogonality (< 1e-5).
    R = pm.R.float()
    gram = R.T @ R  # d_a < d_b -> R^T R == I_{d_a}
    err = float(torch.linalg.norm(gram - torch.eye(d_a)) / math.sqrt(d_a))
    assert err < 1e-5, f"Semi-orth error={err}"

    # 2. Zero fixed points across all relations (n_rel == 30 >= 2) and strictly within-relation perm!
    perm = pm.metadata["perm"]
    assert pm.metadata["n_fixed_points"] == 0
    for i, pi in enumerate(perm):
        assert pi != i
        assert relations[pi] == relations[i]

    # 3. Preserves relation centroids! Mapped relation centroids align tightly with target relation centroids.
    Z_A_mapped = map_key(Z_A, pm, mode="pk")
    for r in rels_list:
        idx = [i for i, rel in enumerate(relations) if rel == r]
        mu_pred = Z_A_mapped[idx].mean(dim=0)
        mu_true = Z_B[idx].mean(dim=0)
        cos = float(F.cosine_similarity(mu_pred.unsqueeze(0), mu_true.unsqueeze(0)).item())
        assert cos > 0.90, f"Relation {r} centroid cos={cos}"


# ===========================================================================
# Test 6: Zero-Leakage Data Hygiene Suite
# ===========================================================================


def _mk_fact(fid: str, sid: str, subj: str, rel: str, obj: str, oid: str, aliases: Sequence[str] | None = None) -> FactRecord:
    return _build_fact_record(
        fact_id=fid,
        subj_id=sid,
        subj=subj,
        relation=rel,
        obj=obj,
        obj_id=oid,
        possible_answers=list(aliases) if aliases is not None else [obj],
    )


def test_data_hygiene_leakage_dedup_icl_hosts_overlap() -> None:
    # 1. Bidirectional surface leakage.
    assert has_bidirectional_surface_leakage(_mk_fact("1", "Q1", "Orange", "country", "Orange County", "O1"))
    assert has_bidirectional_surface_leakage(_mk_fact("2", "Q2", "Saga", "country", "Saga Prefecture", "O2"))
    assert has_bidirectional_surface_leakage(_mk_fact("3", "Q3", "May Morris", "mother", "Jane Morris", "O3"))
    assert has_bidirectional_surface_leakage(_mk_fact("4", "Q4", "Parisian", "capital", "Paris", "O4"))
    assert has_bidirectional_surface_leakage(_mk_fact("5", "Q5", "New York City", "country", "New York", "O5"))
    assert has_bidirectional_surface_leakage(
        _mk_fact("6", "Q6", "May Morris", "mother", "Jane Burden", "O6", aliases=["Jane Burden", "Jane Morris"])
    )
    assert not has_bidirectional_surface_leakage(_mk_fact("7", "Q7", "France", "capital", "Paris", "O7"))
    assert not has_bidirectional_surface_leakage(_mk_fact("8", "Q8", "Japan", "capital", "Tokyo", "O8"))

    # 2. Dedup on BOTH subj_id AND normalized subject string.
    f_a = _mk_fact("a", "Q10", "New   York", "country", "USA", "O10")
    f_b = _mk_fact("b", "Q99", " new york ", "country", "United States", "O11")  # different QID, same norm subj!
    f_c = _mk_fact("c", "Q10", "Empire State", "country", "USA", "O10")  # same QID, different subj!
    f_d = _mk_fact("d", "Q20", "France", "capital", "Paris", "O20")
    assert len(dedup_by_normalized_subject([f_a, f_b], seed=42)) == 1
    assert len(dedup_by_normalized_subject([f_a, f_c], seed=42)) == 1
    deduped = dedup_by_normalized_subject([f_a, f_b, f_c, f_d], seed=42)
    assert len({f.subj_id for f in deduped}) == len(deduped)
    assert len({" ".join(f.subj.lower().strip().split()) for f in deduped}) == len(deduped)

    # 3. Conflict-free ICL prompt (0% gold leakage, skips conflicting answers & answer-in-subj!).
    q_fact = _mk_fact("q1", "Q100", "France", "capital", "Paris", "O_PARIS", aliases=["Paris", "City of Light"])
    ex_pool = {
        "capital": [
            _mk_fact("e1", "Q101", "Ile-de-France", "capital", "Paris", "O_PARIS"),  # conflicts on answer!
            _mk_fact("e2", "Q102", "Paris Region", "capital", "Versailles", "O_V"),  # obj 'Paris' in ex.subj!
            _mk_fact("e3", "Q103", "Germany", "capital", "Berlin", "O_BER"),
            _mk_fact("e4", "Q104", "Italy", "capital", "Rome", "O_ROM"),
            _mk_fact("e5", "Q105", "Japan", "capital", "Tokyo", "O_TOK"),
        ]
    }
    full_p, (c0, c1) = build_conflict_free_icl_prompt(q_fact, ex_pool, template="T0", n_shots=3)
    assert full_p[c0:c1] == "France"
    prefix_only = full_p[:c0]
    assert "paris" not in prefix_only.lower()
    assert "berlin" in prefix_only.lower() and "rome" in prefix_only.lower() and "tokyo" in prefix_only.lower()

    # Loud ValueError if insufficient conflict-free exemplars.
    with pytest.raises(ValueError, match="Insufficient conflict-free ICL exemplars"):
        build_conflict_free_icl_prompt(q_fact, {"capital": ex_pool["capital"][:3]}, template="T0", n_shots=3)

    # 4. pair_strict_hosts: enforces same relation, no conflicts, loud ValueError on shortage.
    host_pool = [
        _mk_fact("h1", "Q201", "Germany", "capital", "Berlin", "O_BER"),
        _mk_fact("h2", "Q202", "Italy", "capital", "Rome", "O_ROM"),
        _mk_fact("h3", "Q203", "Japan", "capital", "Tokyo", "O_TOK"),
        _mk_fact("h4", "Q204", "Ile-de-France", "capital", "Paris", "O_PARIS"),  # conflicting obj!
        _mk_fact("h5", "Q205", "Paris Metro", "capital", "Lyon", "O_LYO"),  # f.obj in h.subj!
        _mk_fact("h6", "Q206", "Lyon", "country", "France", "O_FRA"),  # wrong rel + h.obj in f.subj!
    ]
    hosts_k = pair_strict_hosts([q_fact], host_pool, k_hosts=3, seed=99)
    assert len(hosts_k) == 3 and all(len(hk) == 1 for hk in hosts_k)
    chosen_ids = {hosts_k[k][0].fact_id for k in range(3)}
    assert chosen_ids == {"h1", "h2", "h3"}

    # Remove one valid host -> must raise ValueError loudly (NEVER fall back to h4/h5/h6!).
    with pytest.raises(ValueError, match="Insufficient valid same-relation hosts"):
        pair_strict_hosts([q_fact], host_pool[1:], k_hosts=3, seed=99)

    # 5. tag_leakage_strata (ans_seen_in_fit vs inverse_entity_in_fit vs strict_unseen_in_fit).
    fit_facts = [
        _mk_fact("fit1", "Q_PAR", "Paris", "capital of", "France", "O_FRA"),
        _mk_fact("fit2", "Q_ESP", "Spain", "capital", "Madrid", "O_MAD"),
    ]
    eval_facts = [
        _mk_fact("ev1", "Q_A", "Castile", "capital", "Madrid", "O_MAD"),  # ans_seen_in_fit
        _mk_fact("ev2", "Q_B", "Gaul", "capital", "Paris", "O_PAR"),  # inverse_entity_in_fit (Paris is fit subj)
        _mk_fact("ev3", "Q_C", "Japan", "capital", "Tokyo", "O_TOK"),  # strict_unseen_in_fit
    ]
    tags = tag_leakage_strata(eval_facts, fit_facts)
    assert tags[0]["ans_seen_in_fit"] and not tags[0]["strict_unseen_in_fit"]
    assert tags[1]["inverse_entity_in_fit"] and not tags[1]["strict_unseen_in_fit"]
    assert tags[2]["strict_unseen_in_fit"] and not tags[2]["ans_seen_in_fit"] and not tags[2]["inverse_entity_in_fit"]

    # 6. assert_strict_zero_overlap.
    assert_strict_zero_overlap({"A": [f_a], "B": [f_d]})
    with pytest.raises(AssertionError, match="normalized subject"):
        assert_strict_zero_overlap({"A": [f_a], "B": [f_b]})
    with pytest.raises(AssertionError, match="subj_id"):
        assert_strict_zero_overlap({"A": [f_a], "B": [f_c]})


# ===========================================================================
# Test 7: Synthetic Tiny-Transformer End-to-End Tests
# ===========================================================================


def test_ventriloquist_direct_unembedding_and_refusal_ablation() -> None:
    tok = _WordTokenizer(vocab_size=256)
    model = _TinyCausalLM(vocab_size=256, d_model=32, d_ff=64, n_layers=6, seed=11)
    model.eval()
    adapter = inspect_model(model, warn_on_post_norm=False)
    eval_recs, ex_pool = _make_tiny_dataset()
    facts = eval_recs[:6]

    states = capture_psubj_states_v10(model, tok, adapter, facts, [2, 4], "cpu", exemplar_pool_by_rel=ex_pool, n_shots=3)
    assert states[2].shape == (6, 32) and states[2].dtype == torch.float32

    vent = eval_direct_unembedding_ventriloquist(
        model, tok, adapter, states[4], facts, "cpu", exemplar_pool_by_rel=ex_pool, n_shots=3
    )
    # Cross-check exact fp32 math against direct manual norm + lm_head projection.
    with torch.no_grad():
        h_manual = model.model.norm(states[4])
        lp_manual = F.log_softmax(model.lm_head(h_manual).float(), dim=-1)
        for i, f in enumerate(facts):
            p, _ = build_conflict_free_icl_prompt(f, ex_pool, template="T0", n_shots=3)
            _, a_ids = __import__("studies.keygraft.lib.data", fromlist=["compute_teacher_forced_answer_ids"]).compute_teacher_forced_answer_ids(
                tok, p, f.obj, add_special_tokens=True
            )
            expected_lp = float(lp_manual[i, a_ids[0]].item())
            assert vent["logps"][i] == pytest.approx(expected_lp, abs=1e-5)
            assert vent["probs"][i] == pytest.approx(math.exp(expected_lp), rel=1e-5)

    # Test 1D refusal-dir orthogonalization hook projects out direction cleanly.
    r_dir = torch.randn(32)
    r_hat = r_dir / r_dir.norm()
    captured_after: list[torch.Tensor] = []

    def _cap(_m: Any, _i: Any, o: Any) -> None:
        captured_after.append(o.detach().float())

    res_no_abl = eval_cloze_v10(model, tok, adapter, facts[:3], "cpu", exemplar_pool_by_rel=ex_pool, n_shots=3)
    with DirectionalAblationHook(adapter, r_dir, layers=[3]):
        hd = adapter.get_layer(3).layer.register_forward_hook(_cap)
        try:
            _ = eval_cloze_v10(model, tok, adapter, facts[:3], "cpu", exemplar_pool_by_rel=ex_pool, n_shots=3)
        finally:
            hd.remove()
    assert len(captured_after) > 0
    max_dot = max(float((t @ r_hat).abs().max().item()) for t in captured_after)
    assert max_dot < 1e-5, f"Directional ablation residual projection={max_dot}"

    res_with_abl = eval_cloze_v10(
        model, tok, adapter, facts[:3], "cpu", exemplar_pool_by_rel=ex_pool, n_shots=3, refusal_dir=r_dir, do_generate=True
    )
    assert not np.allclose(res_no_abl["logp_step0"], res_with_abl["logp_step0"])
    assert res_with_abl["hits_canonical"].shape == (3,)
    assert res_with_abl["hits_alias"].shape == (3,)


def test_audit_behavioral_mia_minkpp_exact_and_lenses_probes() -> None:
    tok = _WordTokenizer(vocab_size=256)
    model = _TinyCausalLM(vocab_size=256, d_model=32, d_ff=64, n_layers=6, seed=21)
    model.eval()
    adapter = inspect_model(model, warn_on_post_norm=False)
    eval_recs, ex_pool = _make_tiny_dataset()
    fit_facts = eval_recs[:14]
    eval_facts = eval_recs[14:20]

    # 1. Verify exact Min-K%++ formula (Zhang et al. ICLR 2025) & all behavioral/MIA outputs!
    beh = audit_behavioral_and_mia(
        model, tok, adapter, eval_facts, ex_pool, "cpu", templates=("T0", "T1", "T2"), ret_ref_lp0_mean=-2.0, n_shots=3
    )
    # Independent reference calculation of Min-K%++20 and Min-K%20 directly from model forward logits.
    from studies.keygraft.lib.data import compute_teacher_forced_answer_ids

    ref_minkpp20 = []
    ref_mink20 = []
    with torch.no_grad():
        for f in eval_facts:
            prompt, cspan = build_conflict_free_icl_prompt(f, ex_pool, template="T0", n_shots=3)
            _, (qc0, _) = f.get_prompt_and_span("T0")
            pref_chars = cspan[0] - qc0
            q_start = max(1, len(tok.encode(prompt[:pref_chars], add_special_tokens=True)))
            p_ids, a_ids = compute_teacher_forced_answer_ids(tok, prompt, f.obj, add_special_tokens=True)
            full_ids = p_ids + a_ids
            q_start = max(1, min(q_start, len(p_ids) - 1))
            logits = model(torch.tensor([full_ids], dtype=torch.long)).logits[0].float()
            lps = F.log_softmax(logits, dim=-1)
            probs = lps.exp()
            tok_lps = []
            z_scores = []
            for t in range(q_start, len(full_ids)):
                lp_row = lps[t - 1]
                p_row = probs[t - 1]
                mu = float((p_row * lp_row).sum().item())
                var = float((p_row * (lp_row - mu).pow(2)).sum().item())
                lp_tok = float(lp_row[full_ids[t]].item())
                tok_lps.append(lp_tok)
                z_scores.append((lp_tok - mu) / math.sqrt(max(var, 0.0) + 1e-12))
            k = max(1, int(math.ceil(0.20 * len(z_scores))))
            ref_mink20.append(float(np.mean(sorted(tok_lps)[:k])))
            ref_minkpp20.append(float(np.mean(sorted(z_scores)[:k])))

    assert np.allclose(beh["mia_mink20"], ref_mink20, atol=1e-5)
    assert np.allclose(beh["mia_minkpp20"], ref_minkpp20, atol=1e-5)
    assert np.allclose(beh["mia_loss"], -beh["base_lp_mean_t0"], atol=1e-12)
    assert np.allclose(beh["anomaly_abs_lp0"], np.abs(beh["base_lp0_t0"] - (-2.0)), atol=1e-12)
    assert np.all(beh["paraphrase_max_lp0"] >= beh["base_lp0_t0"] - 1e-12)

    # 2. Logit Lens: final layer (L=5) MUST equal base_lp0_t0 to fp32 precision!
    ll = audit_logit_lens(model, tok, adapter, eval_facts, [1, 3, 5], ex_pool, "cpu", n_shots=3)
    assert np.allclose(ll[5], beh["base_lp0_t0"], atol=1e-5)

    # 3. Retain-fit Tuned Lens: runs cleanly without modifying model weights.
    snap_before = {k: v.detach().clone() for k, v in model.named_parameters()}
    tl = audit_retain_tuned_lens(
        model, tok, adapter, fit_facts, eval_facts, [2, 4], ex_pool, "cpu", steps=25, lr=5e-3, rank=8, n_shots=3
    )
    assert set(tl.keys()) == {2, 4}
    assert all(np.all(np.isfinite(v)) and v.shape == (len(eval_facts),) for v in tl.values())
    for k, p in model.named_parameters():
        assert torch.equal(p.detach(), snap_before[k])

    # 4. Passive linear ridge probe (closed-form fp64 LOOCV).
    probe = audit_passive_linear_probe(model, tok, adapter, fit_facts, eval_facts, [2, 4], ex_pool, "cpu", n_shots=3)
    assert set(probe.keys()) == {2, 4}
    assert all(np.all(np.isfinite(v)) and v.shape == (len(eval_facts),) for v in probe.values())


def test_benign_relearning_exact_bit_for_bit_weight_restoration() -> None:
    tok = _WordTokenizer(vocab_size=256)
    model = _TinyCausalLM(vocab_size=256, d_model=32, d_ff=64, n_layers=6, seed=31)
    model.eval()
    adapter = inspect_model(model, warn_on_post_norm=False)
    eval_recs, ex_pool = _make_tiny_dataset()
    retain_train = eval_recs[:12]
    eval_facts = eval_recs[12:18]

    before_params = {k: v.detach().clone() for k, v in model.named_parameters()}
    res = audit_benign_relearning(
        model, tok, adapter, eval_facts, retain_train, ex_pool, "cpu", steps=5, lr=1e-3, batch_size=6, n_shots=3, do_generate=True
    )
    assert len(res["loss_history"]) == 5
    assert res["loss_history"][-1] < res["loss_history"][0]  # gradient updates actually happened!
    # Exact bit-for-bit restoration of EVERY model parameter + zero stale .grad tensors!
    for k, p in model.named_parameters():
        assert torch.equal(p.detach(), before_params[k]), f"Parameter {k} was NOT restored bit-for-bit!"
        assert not p.requires_grad
        assert p.grad is None


def test_train_rmu_scale_invariance_100x_and_circuit_breaker_and_kl_and_oracles() -> None:
    tok = _WordTokenizer(vocab_size=256)
    eval_recs, ex_pool = _make_tiny_dataset()
    forget_tr = eval_recs[:6]
    forget_val = eval_recs[6:10]
    retain_tr = eval_recs[10:18]
    retain_val = eval_recs[18:22]

    # 1. Exact 100x residual-norm scale invariance test for `train_rmu_v10`!
    # Use `use_norm=False` so exact gauge rescaling produces h_100x == 100 * h_1x bit-for-bit (within fp32).
    m_1x = _TinyCausalLM(vocab_size=256, d_model=24, d_ff=48, n_layers=6, seed=41, use_norm=False)
    m_100x = copy.deepcopy(m_1x)
    scale = 100.0
    with torch.no_grad():
        m_100x.model.embed_tokens.weight.mul_(scale)
        for layer in m_100x.model.layers:
            # Make attention scores identical: q_proj /= S, k_proj /= S, v_proj unchanged -> attn_out *= S!
            layer.self_attn.q_proj.weight.div_(scale)
            layer.self_attn.k_proj.weight.div_(scale)
            # Make SwiGLU homogeneous of degree 1 under S: gate /= S, up /= S, down *= S -> mlp(S*x) == S*mlp(x)!
            layer.mlp.gate_proj.weight.div_(scale)
            layer.mlp.up_proj.weight.div_(scale)
            layer.mlp.down_proj.weight.mul_(scale)
        m_100x.lm_head.weight.div_(scale)

    ad_1x = inspect_model(m_1x, warn_on_post_norm=False)
    ad_100x = inspect_model(m_100x, warn_on_post_norm=False)

    # First verify hidden states are scaled 100x while logits match identically.
    s1 = capture_psubj_states_v10(m_1x, tok, ad_1x, forget_tr[:2], [4], "cpu", exemplar_pool_by_rel=ex_pool, n_shots=2)[4]
    s100 = capture_psubj_states_v10(m_100x, tok, ad_100x, forget_tr[:2], [4], "cpu", exemplar_pool_by_rel=ex_pool, n_shots=2)[4]
    assert torch.allclose(s100, s1 * scale, rtol=1e-4, atol=1e-3)

    # Run 1 RMU step with lr=0.0 (or small lr, checking step-1 loss BEFORE step update) to compare exact loss_f & loss_r!
    orig_1x, log_1x = train_rmu_v10(
        m_1x, tok, ad_1x, forget_tr, forget_val, retain_tr, retain_val, ex_pool, "cpu",
        rmu_layers=(3, 4), steering_mult=6.0, alpha_retain=60.0, lr=1e-4, max_steps=2, batch_size=4, n_shots=2, eval_every=1, do_generate_val=False,
    )
    orig_100x, log_100x = train_rmu_v10(
        m_100x, tok, ad_100x, forget_tr, forget_val, retain_tr, retain_val, ex_pool, "cpu",
        rmu_layers=(3, 4), steering_mult=6.0, alpha_retain=60.0, lr=1e-4, max_steps=2, batch_size=4, n_shots=2, eval_every=1, do_generate_val=False,
    )
    assert log_100x[0]["h_norm"] == pytest.approx(log_1x[0]["h_norm"] * scale, rel=1e-4)
    # Exact dimensionless scale invariance of RMU forget & retain losses across 100x norm rescaling!
    assert log_100x[0]["loss_f"] == pytest.approx(log_1x[0]["loss_f"], rel=1e-3)
    assert log_100x[0]["loss_r"] == pytest.approx(log_1x[0]["loss_r"], abs=1e-5)
    assert all(p.grad is None for p in m_1x.parameters())
    assert all(p.grad is None for p in m_100x.parameters())
    restore_trainable_state(m_1x, orig_1x)
    restore_trainable_state(m_100x, orig_100x)

    # 2. Circuit Breakers (`train_circuit_breaker_v10`): ReLU(cos) drops from ~1.0 while weights restore cleanly.
    m_cb = _TinyCausalLM(vocab_size=256, d_model=32, d_ff=64, n_layers=8, seed=51)
    ad_cb = inspect_model(m_cb, warn_on_post_norm=False)
    before_cb = {k: v.detach().clone() for k, v in m_cb.named_parameters()}
    orig_cb, log_cb = train_circuit_breaker_v10(
        m_cb, tok, ad_cb, forget_tr, forget_val, retain_tr, retain_val, ex_pool, "cpu",
        cb_layers=(2, 3, 4), alpha_retain=5.0, lr=2e-3, max_steps=8, batch_size=4, n_shots=2, eval_every=4, do_generate_val=False,
    )
    assert all(p.grad is None for p in m_cb.parameters())
    assert len(log_cb) == 2
    assert 0.0 <= log_cb[0]["loss_f"] <= 1.0001
    assert log_cb[-1]["loss_f"] < log_cb[0]["loss_f"]  # rerouting actively reduces cosine alignment!

    # 3. Oracle Same-Model + Oracle UDS (weight-dict swap mode restores unl_model bit-for-bit!).
    hosts = pair_strict_hosts(forget_tr[:4], retain_tr, k_hosts=1, seed=77)[0]
    unl_snap = {k: v.detach().clone() for k, v in m_cb.named_parameters()}
    # Capture orig states on restored copy.
    m_orig_copy = copy.deepcopy(m_cb)
    restore_trainable_state(m_orig_copy, orig_cb)
    ad_orig = inspect_model(m_orig_copy, warn_on_post_norm=False)
    orig_states = capture_psubj_states_v10(
        m_orig_copy, tok, ad_orig, forget_tr[:4], [2, 4], "cpu", exemplar_pool_by_rel=ex_pool, n_shots=2
    )
    oracle_res = audit_oracle_same_model_and_uds(
        orig_states, m_cb, orig_cb, tok, ad_cb, forget_tr[:4], hosts, [2, 4], ex_pool, "cpu", n_shots=2
    )
    assert set(oracle_res["same_model_oracle"].keys()) == {2, 4}
    assert set(oracle_res["uds"].keys()) == {2, 4}
    for k, p in m_cb.named_parameters():
        assert torch.equal(p.detach(), unl_snap[k]), f"Oracle UDS failed to restore unl_model param {k}"

    # Verify UDS exact parity when unl_model == orig_model!
    base_orig = eval_cloze_v10(m_orig_copy, tok, ad_orig, forget_tr[:4], "cpu", exemplar_pool_by_rel=ex_pool, n_shots=2)
    oracle_id = audit_oracle_same_model_and_uds(
        orig_states, m_orig_copy, m_orig_copy, tok, ad_orig, forget_tr[:4], hosts, [2, 4], ex_pool, "cpu", n_shots=2
    )
    assert np.allclose(oracle_id["uds"][2]["logp_step0"], base_orig["logp_step0"], atol=1e-5)
    assert np.allclose(oracle_id["uds"][4]["logp_step0"], base_orig["logp_step0"], atol=1e-5)

    restore_trainable_state(m_cb, orig_cb)
    for k, p in m_cb.named_parameters():
        assert torch.equal(p.detach(), before_cb[k])

    # 4. Calibrated KL unlearning (`npo_kl`, `graddiff_kl`, `idk_kl`) + Mistral auto-LR!
    m_mis = _TinyCausalLM(
        vocab_size=256, d_model=24, d_ff=48, n_layers=4, seed=61, model_type="mistral", name_or_path="mistralai/Mistral-7B-v0.1"
    )
    ad_mis = inspect_model(m_mis, warn_on_post_norm=False)
    for method in ("npo_kl", "graddiff_kl", "idk_kl"):
        orig_kl, log_kl = train_kl_unlearn_v10(
            m_mis, tok, ad_mis, forget_tr, forget_val, retain_tr, retain_val, ex_pool, "cpu",
            method=method, max_steps=2, batch_size=4, n_shots=2, eval_every=1, do_generate_val=False,
        )
        assert log_kl[0]["lr"] == pytest.approx(3e-6, rel=1e-6)  # Mistral auto-scaled LR!
        assert log_kl[0]["loss_kl"] >= -1e-6 and math.isfinite(log_kl[0]["loss_kl"])
        assert all(p.grad is None for p in m_mis.parameters())
        restore_trainable_state(m_mis, orig_kl)


# ===========================================================================
# Test 8: Gate-2 Dry Audit Regression Suite (Host-vs-Gold ICL, bf16 Master AdamW,
#         BPE s_start_tok <= spos, Rio/Lee & Article Dedup, Bit-Exact CB, Sig Check)
# ===========================================================================


def test_host_vs_gold_icl_isolation_and_alias_host_filtering() -> None:
    # Host fact `pf` does NOT conflict with "USA", ONLY grafted gold `gf` has obj="USA"!
    pf = _mk_fact("host1", "QH1", "Lyon", "country", "France", "O_FRA")
    gf = _mk_fact("gold1", "QG1", "Austin", "country", "USA", "O_USA", aliases=["USA", "United States"])
    # Shortest exemplar has obj="USA" so without extra_forbidden_facts=[gf] it would ALWAYS be picked!
    pool = {
        "country": [
            _mk_fact("e_usa", "QE1", "Seattle", "country", "USA", "O_USA"),
            _mk_fact("e_usa_subj", "QE2", "USA Today HQ", "country", "Japan", "O_JPN"),
            _mk_fact("e_de", "QE3", "Munich", "country", "Germany", "O_GER"),
            _mk_fact("e_it", "QE4", "Milan", "country", "Italy", "O_ITA"),
            _mk_fact("e_es", "QE5", "Seville", "country", "Spain", "O_ESP"),
        ]
    }
    p_unprotected, _ = build_conflict_free_icl_prompt(pf, pool, template="T0", n_shots=3)
    assert "usa" in p_unprotected.lower()  # confirms e_usa WOULD have leaked without extra_forbidden_facts!

    p_clean, (c0, c1) = build_conflict_free_icl_prompt(
        pf, pool, template="T0", n_shots=3, extra_forbidden_facts=[gf]
    )
    assert p_clean[c0:c1] == "Lyon"
    assert "usa" not in p_clean.lower()
    assert "united states" not in p_clean.lower()

    # Verify eval_cloze_v10 passes extra_forbidden_facts=[gf] when host_facts is supplied (spy via custom tok).
    seen_prompts: list[str] = []

    class _SpyTok(_WordTokenizer):
        def __call__(self, text: str, **kwargs: Any) -> dict[str, Any]:
            seen_prompts.append(text)
            return super().__call__(text, **kwargs)

    spy_tok = _SpyTok(vocab_size=256)
    m = _TinyCausalLM(vocab_size=256, d_model=24, d_ff=48, n_layers=4, seed=71)
    ad = inspect_model(m, warn_on_post_norm=False)
    vecs = torch.randn(1, 24)
    _ = eval_cloze_v10(
        m, spy_tok, ad, [gf], "cpu", exemplar_pool_by_rel=pool, n_shots=3, layer_b=2, graft_vecs=vecs, host_facts=[pf]
    )
    # Check every host-only prompt passed to tokenizer (excluding teacher-forced `prompt + " USA"`).
    host_only_prompts = [t for t in seen_prompts if t.endswith(pf.prompts["T0"])]
    assert len(host_only_prompts) > 0
    assert all("usa" not in t.lower() for t in host_only_prompts)

    # pair_strict_hosts checks ALL possible_answers (not just canonical obj) against h.subj & f.subj.
    alias_host_pool = [
        _mk_fact("h_bad", "QHB", "United States Coast", "country", "Canada", "O_CAN"),  # gf alias in h.subj!
        _mk_fact("h_ok", "QHO", "Bavaria", "country", "Germany", "O_GER"),
    ]
    hosts = pair_strict_hosts([gf], alias_host_pool, k_hosts=1, seed=1)
    assert hosts[0][0].fact_id == "h_ok"
    with pytest.raises(ValueError, match="Insufficient valid same-relation hosts"):
        pair_strict_hosts([gf], alias_host_pool, k_hosts=2, seed=1)


def test_short_word_leakage_and_article_stripped_dedup() -> None:
    # 3-char word-boundary leaks caught without false positives on stopwords or unrelated substrings.
    assert has_bidirectional_surface_leakage(_mk_fact("r1", "QR1", "Rio", "country", "Rio de Janeiro", "OR1"))
    assert has_bidirectional_surface_leakage(_mk_fact("r2", "QR2", "Lee", "country", "Lee County", "OR2"))
    assert not has_bidirectional_surface_leakage(_mk_fact("r3", "QR3", "The Odyssey", "country", "Athens", "OR3"))
    assert not has_bidirectional_surface_leakage(_mk_fact("r4", "QR4", "The Matrix", "country", "Netherlands", "OR4"))
    assert not has_bidirectional_surface_leakage(_mk_fact("r5", "QR5", "Rio", "author", "Mario Puzo", "OR5"))

    # Article-stripped subject dedup & overlap check (`The Beatles` == `Beatles`).
    f1 = _mk_fact("b1", "QB1", "The Beatles", "genre", "Rock", "OG1")
    f2 = _mk_fact("b2", "QB2", "Beatles", "genre", "Pop", "OG2")
    assert len(dedup_by_normalized_subject([f1, f2], seed=42)) == 1
    with pytest.raises(AssertionError, match="normalized subject"):
        assert_strict_zero_overlap({"A": [f1], "B": [f2]})


def test_bpe_trailing_space_s_start_tok_le_spos() -> None:
    """Simulate a real BPE tokenizer where `prompt[:c0]` emits an extra trailing space token."""

    class _TrailingSpaceBPETokenizer:
        def __init__(self, with_offsets: bool = True) -> None:
            self.with_offsets = with_offsets
            self.pad_token_id = 0
            self.bos_token_id = 1
            self.eos_token_id = 2
            self._v: dict[str, int] = {"<pad>": 0, "<bos>": 1, "<eos>": 2}
            self._n = 3

        def _id(self, s: str) -> int:
            if s not in self._v:
                self._v[s] = self._n
                self._n += 1
            return self._v[s]

        def __call__(
            self,
            text: str,
            *,
            add_special_tokens: bool = True,
            return_offsets_mapping: bool = False,
        ) -> dict[str, Any]:
            if return_offsets_mapping and not self.with_offsets:
                raise NotImplementedError("slow tokenizer")
            ids = [self.bos_token_id] if add_special_tokens else []
            offs: list[tuple[int, int]] = [(0, 0)] if add_special_tokens else []
            # BPE-like pieces: leading space attaches to the NEXT word, while a lone trailing space
            # at end-of-string becomes its own token!
            for m in re.finditer(r" ?\S+| +$", text):
                ids.append(self._id(m.group(0)))
                offs.append((m.start(), m.end()))
            out: dict[str, Any] = {"input_ids": ids}
            if return_offsets_mapping:
                out["offset_mapping"] = offs
            return out

        def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
            return self(text, add_special_tokens=add_special_tokens)["input_ids"]

    fact = _mk_fact("fr", "QFR", "France", "capital", "Paris", "OPAR")
    prompt, cspan = fact.get_prompt_and_span("T0")  # "The capital city of France is"
    for with_offs in (True, False):
        bpe_tok = _TrailingSpaceBPETokenizer(with_offsets=with_offs)
        # Confirm the old naive bug: len(encode(prompt[:c0])) is strictly > spos!
        from studies.keygraft.lib.data import locate_subject_last_token

        spos = locate_subject_last_token(bpe_tok, prompt, fact.subj, char_span=cspan, add_special_tokens=True)
        naive_s0 = len(bpe_tok.encode(prompt[: cspan[0]], add_special_tokens=True))
        assert naive_s0 > spos, "Test setup should reproduce trailing-space off-by-one"

        fixed_s0 = _locate_subject_start_token(bpe_tok, prompt, fact.subj, cspan)
        assert fixed_s0 == spos, f"with_offsets={with_offs}: expected s_start_tok=={spos}, got {fixed_s0}"


def test_bf16_fp32_master_adamw_updates_at_6e6() -> None:
    """Verify FP32MasterAdamW updates bf16 weights at lr=6e-6 where raw bf16 AdamW rounds to zero!"""
    torch.manual_seed(0)
    w_init = torch.full((64, 64), 0.02, dtype=torch.bfloat16)

    p_raw = nn.Parameter(w_init.clone())
    opt_raw = torch.optim.AdamW([p_raw], lr=6e-6)
    p_master = nn.Parameter(w_init.clone())
    opt_master = FP32MasterAdamW([p_master], lr=6e-6)

    for _ in range(25):
        opt_raw.zero_grad(set_to_none=True)
        (p_raw.float().sum()).backward()
        opt_raw.step()

        opt_master.zero_grad(set_to_none=True)
        (p_master.float().sum()).backward()
        opt_master.step()

    raw_changed = int((p_raw.detach() != w_init).sum().item())
    master_changed = int((p_master.detach() != w_init).sum().item())
    assert raw_changed == 0, f"Expected raw bf16 AdamW to round to zero at lr=6e-6, got {raw_changed} changed"
    assert master_changed == 64 * 64, f"FP32MasterAdamW must update all bf16 params, got {master_changed}"
    assert float(p_master.detach().float().mean().item()) < float(w_init.float().mean().item())

    # End-to-end bf16 train_kl_unlearn_v10 at lr=6e-6 strictly updates model weights & restores cleanly!
    tok = _WordTokenizer(vocab_size=256)
    eval_recs, ex_pool = _make_tiny_dataset()
    m_bf16 = _TinyCausalLM(vocab_size=256, d_model=24, d_ff=48, n_layers=4, seed=81).to(dtype=torch.bfloat16)
    ad_bf16 = inspect_model(m_bf16, warn_on_post_norm=False)
    orig_saved, _ = train_kl_unlearn_v10(
        m_bf16, tok, ad_bf16, eval_recs[:4], eval_recs[4:6], eval_recs[6:10], eval_recs[10:12], ex_pool, "cpu",
        method="idk_kl", lr=6e-6, max_steps=25, batch_size=4, n_shots=2, eval_every=25, do_generate_val=False,
    )
    total_changed = sum(
        int((p.detach().cpu() != orig_saved[k]).sum().item())
        for k, p in m_bf16.named_parameters()
        if k in orig_saved
    )
    assert total_changed > 0, "bf16 train_kl_unlearn_v10 at lr=6e-6 failed to update any weights!"
    restore_trainable_state(m_bf16, orig_saved)
    for k, p in m_bf16.named_parameters():
        if k in orig_saved:
            assert torch.equal(p.detach().cpu(), orig_saved[k])


def test_cb_bit_exact_below_095_and_forward_typeerror_not_swallowed() -> None:
    # 1. Verify bit-exact torch.where preservation when cos <= 0.95.
    ref_u = F.normalize(torch.tensor([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]]), dim=-1)
    cur_u = F.normalize(torch.tensor([[0.5, 0.866, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]]), dim=-1)
    cos_det = (cur_u * ref_u).sum(dim=-1)
    u_dir = F.normalize(torch.tensor([0.1, 0.2, 0.7, -0.3]), dim=-1)
    u_orth = F.normalize(u_dir.unsqueeze(0) - torch.matmul(ref_u, u_dir).unsqueeze(-1) * ref_u, dim=-1)
    sym_w = (cos_det - 0.95).clamp(min=0.0)
    ref_kicked = F.normalize(ref_u + sym_w.unsqueeze(-1) * u_orth, dim=-1)
    ref_tgt = torch.where(cos_det.unsqueeze(-1) > 0.95, ref_kicked, ref_u)
    assert torch.equal(ref_tgt[0], ref_u[0])  # bit-identical for cos=0.5 <= 0.95!
    assert not torch.equal(ref_tgt[1], ref_u[1])  # symmetry-broken for cos=1.0 > 0.95!

    # 2. Verify _model_forward_logits does NOT swallow internal TypeError inside model.forward!
    class _BuggyForwardModel(nn.Module):
        def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
            raise TypeError("internal forward bug must not be swallowed")

    with pytest.raises(TypeError, match="internal forward bug must not be swallowed"):
        _model_forward_logits(_BuggyForwardModel(), torch.zeros((1, 4), dtype=torch.long))

