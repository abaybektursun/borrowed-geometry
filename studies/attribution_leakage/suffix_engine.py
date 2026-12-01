"""Layer-checkpointed suffix evaluation, paired Rademacher (+dx/-dx) grading, and
micro-batched AtP / top-m Jacobian / RelP 1-bwd / IG-10 attribution engine for U1.

Wraps `PerturbedSuffixEvaluator` and `PrefixForkCache` + `run_from_layer` so layers
`0..layer_idx` run ONCE per `(layer, benchmark)`, while every counterfactual arm and
attribution backward runs strictly on suffix layers `layer_idx + 1 .. end`.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from studies.keygraft.lib.fork_engine import (
    PrefixForkCache,
    _apply_lm_head,
    _select_readout_tensor,
    run_from_layer,
)
from studies.wave3_frontier.run_plato_basis_v2 import (
    PerturbedSuffixEvaluator,
    PrecomputedPromptGrade,
    SuffixChunk,
)

from .relp_autograd import apply_softcap_relp, relp_context
from .schema import (
    compute_mean_centered_logits,
    grade_logits_u1,
    paired_odd_even,
    summarize_paired_arm,
)

VALID_OBJECTIVES: frozenset[str] = frozenset({"margin", "lp0", "z_tilde"})
VALID_QUADRATURES: frozenset[str] = frozenset({"gauss_legendre", "midpoint"})


def _slice_batch_value(val: Any, start: int, end: int, full_batch: int) -> Any:
    """Recursively slice batch-indexed tensors (`ndim >= 2, shape[0] == full_batch`).

    Broadcast tensors with `shape[0] == 1` (e.g. `[1, T, head_dim]` RoPE cos/sin) and 1D
    sequence tensors (e.g. `cache_position [T]`) are preserved untouched.
    """
    if isinstance(val, torch.Tensor):
        if val.ndim >= 2 and int(val.shape[0]) == full_batch:
            return val[start:end]
        return val
    if isinstance(val, tuple):
        return tuple(_slice_batch_value(v, start, end, full_batch) for v in val)
    if isinstance(val, list):
        return [_slice_batch_value(v, start, end, full_batch) for v in val]
    if isinstance(val, dict):
        return {
            k: (v if k == "cache_position" else _slice_batch_value(v, start, end, full_batch))
            for k, v in val.items()
        }
    return val


def _slice_prefix_cache(cache: PrefixForkCache, start: int, end: int) -> PrefixForkCache:
    """Create a zero-copy micro-batch view `[start:end]` of a cached `PrefixForkCache`."""
    full_b = int(cache.batch_size)
    if start == 0 and end == full_b:
        return cache
    new_hidden = {l: h[start:end] for l, h in cache.hidden_states_in.items()}
    new_extra = {
        l: _slice_batch_value(args, start, end, full_b)
        for l, args in cache.layer_extra_args.items()
    }
    new_kwargs = {
        l: _slice_batch_value(kw, start, end, full_b)
        for l, kw in cache.layer_kwargs.items()
    }
    ref_l = cache.checkpoint_layers[0]
    ref_kw = new_kwargs.get(ref_l, {})
    return PrefixForkCache(
        num_layers=cache.num_layers,
        checkpoint_layers=cache.checkpoint_layers,
        hidden_states_in=new_hidden,
        layer_extra_args=new_extra,
        layer_kwargs=new_kwargs,
        position_embeddings=ref_kw.get("position_embeddings", None),
        attention_mask=ref_kw.get("attention_mask", None),
        position_ids=ref_kw.get("position_ids", None),
        batch_size=int(end - start),
        seq_len=cache.seq_len,
        base_logits=cache.base_logits[start:end] if cache.base_logits is not None else None,
        metadata=dict(cache.metadata),
    )


class U1SuffixEvaluator:
    """Suffix-only U1 evaluator supporting paired Rademacher (+dx/-dx) grading and all
    pre-registered attribution methods (`AtP`, `top-m Jacobian`, `RelP 1-bwd`, `IG-10`,
    and `RelP at perturbed points`).
    """

    def __init__(
        self,
        model: nn.Module,
        tokenizer: Any,
        layer_idx: int,
        prompts: Sequence[str],
        positions: Sequence[int],
        grades: Sequence[PrecomputedPromptGrade],
        gold_tids: Sequence[int],
        corrupt_tids: Sequence[int | None],
        pool_cands_per_item: Sequence[Sequence[int]],
        batch_size: int = 32,
        grad_batch_size: int = 12,
        *,
        layer_perturb: int | None = None,
        swap_vectors: torch.Tensor | None = None,
    ) -> None:
        n_items = len(prompts)
        if not (
            len(positions) == n_items
            and len(grades) == n_items
            and len(gold_tids) == n_items
            and len(corrupt_tids) == n_items
            and len(pool_cands_per_item) == n_items
        ):
            raise ValueError(
                f"Length mismatch across inputs: prompts={n_items}, positions={len(positions)}, "
                f"grades={len(grades)}, gold_tids={len(gold_tids)}, "
                f"corrupt_tids={len(corrupt_tids)}, pool_cands_per_item={len(pool_cands_per_item)}"
            )

        self.model = model
        self.tokenizer = tokenizer
        self.layer_idx = int(layer_idx)
        self.layer_perturb = int(layer_perturb) if layer_perturb is not None else max(0, self.layer_idx - 1)
        self.prompts = list(prompts)
        self.positions = [int(p) for p in positions]
        self.grades = list(grades)
        self.gold_tids = [int(t) for t in gold_tids]
        self.corrupt_tids = [None if t is None else int(t) for t in corrupt_tids]
        self.pool_cands_per_item = [[int(c) for c in cands] for cands in pool_cands_per_item]
        self.batch_size = max(1, int(batch_size))
        self.grad_batch_size = max(1, int(grad_batch_size))
        self.n_items = n_items

        self._suffix = PerturbedSuffixEvaluator(
            model,
            tokenizer,
            prompts=self.prompts,
            subj_positions=self.positions,
            grades=self.grades,
            layer_perturb=self.layer_perturb,
            layer_basis=self.layer_idx,
            swap_vectors=swap_vectors,
            batch_size=self.batch_size,
        )
        self.adapter = self._suffix.adapter
        self.stack = self._suffix.stack
        self.in_dev = self._suffix.in_dev
        self.eos_ids = self._suffix.eos_ids
        self.start_layer = self._suffix.start_layer

        # Precompute baseline perturbed metrics (lp0, z_tilde_gold, neg_z_tilde_corrupt, acc_top1)
        self.pert_metrics: dict[str, np.ndarray] = self.eval_delta_raw(None)

    @property
    def d_model(self) -> int:
        return int(self.adapter.d_model)

    @property
    def vocab_size(self) -> int:
        return int(self.adapter.vocab_size)

    @torch.no_grad()
    def eval_delta_raw(self, dx: torch.Tensor | None = None) -> dict[str, np.ndarray]:
        """Evaluate additive residual delta `dx [N, d_model]` at `layer_idx` in `torch.no_grad()`."""
        lp0_all = np.empty(self.n_items, dtype=np.float64)
        ztg_all = np.empty(self.n_items, dtype=np.float64)
        nztc_all = np.full(self.n_items, np.nan, dtype=np.float64)
        has_c_all = np.zeros(self.n_items, dtype=bool)
        acc_all = np.empty(self.n_items, dtype=np.float64)

        dx_src = dx.detach().float() if dx is not None else None
        if dx_src is not None and tuple(dx_src.shape) != (self.n_items, self.d_model):
            raise ValueError(
                f"Expected dx shape {(self.n_items, self.d_model)}, got {tuple(dx_src.shape)}"
            )

        for ch in self._suffix.chunks:
            if dx_src is None:
                next_logits = ch.base_logits_fp32
            else:
                dx_chunk = dx_src[ch.orig_indices].to(device=self.in_dev, dtype=torch.float32)
                if ch.prefix_cache is not None:
                    pos_t = torch.tensor(ch.subj_positions, device=self.in_dev, dtype=torch.long)
                    b_idx = torch.arange(len(ch.orig_indices), device=self.in_dev, dtype=torch.long)

                    def _add_fn(
                        h_in: torch.Tensor,
                        _b: torch.Tensor = b_idx,
                        _p: torch.Tensor = pos_t,
                        _dx: torch.Tensor = dx_chunk,
                    ) -> torch.Tensor:
                        h_mod = h_in.float().clone()
                        h_mod[_b, _p] = h_mod[_b, _p] + _dx.to(device=h_in.device, dtype=torch.float32)
                        return h_mod.to(h_in.dtype)

                    logits_sel = run_from_layer(
                        self.model,
                        ch.prefix_cache,
                        self.start_layer,
                        input_fn=_add_fn,
                        readout_positions=ch.readout_positions,
                        enable_grad=False,
                        cast_logits_fp32=True,
                    )
                    next_logits = logits_sel[:, 0, :]
                else:
                    assert ch.h_last_layer_out is not None
                    h_mod = ch.h_last_layer_out.float().clone()
                    b_idx = torch.arange(len(ch.orig_indices), device=h_mod.device, dtype=torch.long)
                    pos_t = torch.tensor(ch.subj_positions, device=h_mod.device, dtype=torch.long)
                    h_mod[b_idx, pos_t] = h_mod[b_idx, pos_t] + dx_chunk.to(h_mod.device)
                    h_sel = _select_readout_tensor(
                        h_mod, logits_to_keep=None, readout_positions=ch.readout_positions
                    )
                    param_dtype = next(self.stack.lm_head.parameters()).dtype
                    next_logits = _apply_lm_head(
                        self.stack, h_sel.to(param_dtype), cast_logits_fp32=True
                    )[:, 0, :]

            ch_metrics = grade_logits_u1(
                next_logits,
                [self.gold_tids[i] for i in ch.orig_indices],
                [self.corrupt_tids[i] for i in ch.orig_indices],
                [self.grades[i] for i in ch.orig_indices],
                self.tokenizer,
                self.eos_ids,
            )
            for bi, oi in enumerate(ch.orig_indices):
                lp0_all[oi] = ch_metrics["lp0"][bi]
                ztg_all[oi] = ch_metrics["z_tilde_gold"][bi]
                nztc_all[oi] = ch_metrics["neg_z_tilde_corrupt"][bi]
                has_c_all[oi] = bool(ch_metrics["has_corrupt_tid"][bi])
                acc_all[oi] = ch_metrics["acc_top1"][bi]

        return {
            "lp0": lp0_all,
            "z_tilde_gold": ztg_all,
            "neg_z_tilde_corrupt": nztc_all,
            "has_corrupt_tid": has_c_all,
            "acc_top1": acc_all,
        }

    @torch.no_grad()
    def eval_delta_paired(
        self,
        dx: torch.Tensor,
        eval_minus: bool = True,
    ) -> dict[str, Any]:
        """Evaluate `+dx` (and `-dx` when `eval_minus=True`) and return raw + paired odd/even metrics."""
        plus = self.eval_delta_raw(dx)
        minus = self.eval_delta_raw(-dx) if eval_minus else None

        paired: dict[str, dict[str, np.ndarray]] | None = None
        if minus is not None:
            paired = {
                "lp0": paired_odd_even(plus["lp0"], minus["lp0"], self.pert_metrics["lp0"]),
                "z_tilde_gold": paired_odd_even(
                    plus["z_tilde_gold"], minus["z_tilde_gold"], self.pert_metrics["z_tilde_gold"]
                ),
                "neg_z_tilde_corrupt": paired_odd_even(
                    plus["neg_z_tilde_corrupt"],
                    minus["neg_z_tilde_corrupt"],
                    self.pert_metrics["neg_z_tilde_corrupt"],
                ),
            }

        summary = summarize_paired_arm(plus, minus, self.pert_metrics)
        return {
            "plus": plus,
            "minus": minus,
            "pert": self.pert_metrics,
            "paired": paired,
            "summary": summary,
        }

    @torch.no_grad()
    def verify_parity_against_full_forward(
        self,
        delta_x: torch.Tensor,
        *,
        max_items: int = 4,
    ) -> dict[str, float]:
        """Verify suffix-cache forward parity against full hooked forward."""
        return self._suffix.verify_parity_against_full_forward(delta_x, max_items=max_items)

    # -----------------------------------------------------------------------
    # Internal Suffix Differentiation Helpers
    # -----------------------------------------------------------------------

    def _make_suffix_leaf(
        self,
        ch: SuffixChunk,
        s0: int,
        s1: int,
        dx_mb: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, PrefixForkCache | None, list[int], list[int]]:
        """Construct leaf hidden tensor `[mb, T, d]` at `start_layer` (optionally shifted by `dx_mb`)."""
        sub_pos = ch.subj_positions[s0:s1]
        sub_readout = ch.readout_positions[s0:s1]

        if ch.prefix_cache is not None:
            sub_cache = _slice_prefix_cache(ch.prefix_cache, s0, s1)
            h_base = sub_cache.hidden_states_in[self.start_layer].detach().clone()
        else:
            assert ch.h_last_layer_out is not None
            sub_cache = None
            param_dtype = next(self.stack.lm_head.parameters()).dtype
            h_base = ch.h_last_layer_out[s0:s1].detach().to(dtype=param_dtype).clone()

        if dx_mb is not None:
            mb = int(s1 - s0)
            b_idx = torch.arange(mb, device=h_base.device, dtype=torch.long)
            pos_t = torch.tensor(sub_pos, device=h_base.device, dtype=torch.long)
            h_f = h_base.float()
            h_f[b_idx, pos_t] = h_f[b_idx, pos_t] + dx_mb.to(device=h_base.device, dtype=torch.float32)
            h_base = h_f.to(dtype=h_base.dtype)

        h_leaf = h_base.detach().requires_grad_(True)
        return h_leaf, sub_cache, sub_pos, sub_readout

    def _forward_suffix_logits_fp32(
        self,
        h_leaf: torch.Tensor,
        sub_cache: PrefixForkCache | None,
        sub_readout: list[int],
        *,
        use_relp_softcap: bool = False,
    ) -> torch.Tensor:
        """Forward `h_leaf` through suffix layers + final_norm + lm_head -> `[mb, V]` fp32."""
        softcap = self.stack.final_logit_softcapping
        has_softcap = softcap is not None and float(softcap) > 0.0

        if sub_cache is not None:
            if use_relp_softcap and has_softcap:
                h = h_leaf
                for l_idx in range(self.start_layer, sub_cache.num_layers):
                    extra_args, kw = sub_cache.get_layer_kwargs(l_idx)
                    out = self.stack.layers[l_idx](h, *extra_args, **kw)
                    h = out[0] if isinstance(out, tuple) else out
                h_sel = _select_readout_tensor(h, logits_to_keep=None, readout_positions=sub_readout)
                h_normed = self.stack.final_norm(h_sel) if self.stack.final_norm is not None else h_sel
                logits_raw = self.stack.lm_head(h_normed)
                logits_cap = apply_softcap_relp(logits_raw, float(softcap), act_rule=True)
                return logits_cap.float()[:, 0, :]
            logits_sel = run_from_layer(
                self.model,
                sub_cache,
                self.start_layer,
                hidden_override=h_leaf,
                readout_positions=sub_readout,
                enable_grad=True,
                cast_logits_fp32=True,
            )
            return logits_sel[:, 0, :]

        # Edge case: layer_idx == n_layers - 1 (head-only suffix)
        h_sel = _select_readout_tensor(h_leaf, logits_to_keep=None, readout_positions=sub_readout)
        if use_relp_softcap and has_softcap:
            h_normed = self.stack.final_norm(h_sel) if self.stack.final_norm is not None else h_sel
            logits_raw = self.stack.lm_head(h_normed)
            return apply_softcap_relp(logits_raw, float(softcap), act_rule=True).float()[:, 0, :]
        return _apply_lm_head(self.stack, h_sel, cast_logits_fp32=True)[:, 0, :]

    def _compute_objective_sum(
        self,
        logits_ans: torch.Tensor,  # [mb, V] fp32
        orig_indices: list[int],
        objective: str,
    ) -> torch.Tensor:
        """Compute scalar sum across micro-batch items (zero cross-item coupling)."""
        if objective not in VALID_OBJECTIVES:
            raise ValueError(
                f"Unsupported objective={objective!r}; expected one of {sorted(VALID_OBJECTIVES)}"
            )
        mb, vocab_size = int(logits_ans.shape[0]), int(logits_ans.shape[1])
        b_idx = torch.arange(mb, device=logits_ans.device, dtype=torch.long)
        g_idx = torch.tensor(
            [self.gold_tids[oi] for oi in orig_indices],
            device=logits_ans.device,
            dtype=torch.long,
        )

        if objective == "lp0":
            return F.log_softmax(logits_ans, dim=-1)[b_idx, g_idx].sum()

        if objective == "z_tilde":
            return compute_mean_centered_logits(logits_ans)[b_idx, g_idx].sum()

        # objective == "margin": z_gold - logsumexp_{c in C \ {gold}} z_c
        margins: list[torch.Tensor] = []
        for bi, oi in enumerate(orig_indices):
            gid = self.gold_tids[oi]
            cands = self.pool_cands_per_item[oi]
            other_ids = sorted({c for c in cands if c != gid and 0 <= c < vocab_size})
            if other_ids:
                idx_o = torch.tensor(other_ids, device=logits_ans.device, dtype=torch.long)
                m_b = logits_ans[bi, gid] - torch.logsumexp(logits_ans[bi].index_select(0, idx_o), dim=0)
            else:
                m_b = F.log_softmax(logits_ans[bi], dim=-1)[gid]
            margins.append(m_b)
        return torch.stack(margins, dim=0).sum()

    def _freeze_model_params(self) -> tuple[bool, list[tuple[nn.Parameter, bool]]]:
        was_training = self.model.training
        saved = [(p, p.requires_grad) for p in self.model.parameters()]
        for p, _ in saved:
            p.requires_grad_(False)
        self.model.eval()
        return was_training, saved

    def _restore_model_params(
        self, was_training: bool, saved: list[tuple[nn.Parameter, bool]]
    ) -> None:
        for p, req in saved:
            p.requires_grad_(req)
        if was_training:
            self.model.train()

    # -----------------------------------------------------------------------
    # Public Attribution Computations
    # -----------------------------------------------------------------------

    def compute_atp_and_topm_jacobian(
        self,
        top_m: int = 16,
        grad_batch_size: int | None = None,
    ) -> dict[str, torch.Tensor]:
        """Compute `grad_margin`, `grad_lp0`, `grad_z_tilde`, and centered unsupervised `jac_topm`
        in micro-batches on suffix `L+1..end`!
        """
        gb = max(1, int(grad_batch_size if grad_batch_size is not None else self.grad_batch_size))
        d_m = self.d_model
        m_eff = min(max(0, int(top_m)), self.vocab_size)

        grad_margin = torch.empty((self.n_items, d_m), dtype=torch.float32)
        grad_lp0 = torch.empty((self.n_items, d_m), dtype=torch.float32)
        grad_z_tilde = torch.empty((self.n_items, d_m), dtype=torch.float32)
        jac_topm = torch.empty((self.n_items, m_eff, d_m), dtype=torch.float32)

        was_training, saved_req = self._freeze_model_params()
        try:
            for ch in self._suffix.chunks:
                ch_len = len(ch.orig_indices)
                for s0 in range(0, ch_len, gb):
                    s1 = min(ch_len, s0 + gb)
                    mb = s1 - s0
                    sub_orig = ch.orig_indices[s0:s1]
                    h_leaf, sub_cache, sub_pos, sub_readout = self._make_suffix_leaf(ch, s0, s1)
                    b_idx = torch.arange(mb, device=h_leaf.device, dtype=torch.long)
                    pos_t = torch.tensor(sub_pos, device=h_leaf.device, dtype=torch.long)

                    with torch.enable_grad():
                        logits_ans = self._forward_suffix_logits_fp32(
                            h_leaf, sub_cache, sub_readout, use_relp_softcap=False
                        )
                        loss_margin = self._compute_objective_sum(logits_ans, sub_orig, "margin")
                        loss_lp0 = self._compute_objective_sum(logits_ans, sub_orig, "lp0")
                        loss_zt = self._compute_objective_sum(logits_ans, sub_orig, "z_tilde")

                        g_m = torch.autograd.grad(loss_margin, h_leaf, retain_graph=True, allow_unused=False)[0]
                        g_l = torch.autograd.grad(loss_lp0, h_leaf, retain_graph=True, allow_unused=False)[0]
                        g_z = torch.autograd.grad(
                            loss_zt, h_leaf, retain_graph=(m_eff > 0), allow_unused=False
                        )[0]

                        g_m_sub = g_m[b_idx, pos_t].detach().float().cpu()
                        g_l_sub = g_l[b_idx, pos_t].detach().float().cpu()
                        g_z_sub = g_z[b_idx, pos_t].detach().float().cpu()

                        jac_rows = torch.empty((mb, m_eff, d_m), dtype=torch.float32)
                        if m_eff > 0:
                            top_vals, _ = torch.topk(logits_ans, k=m_eff, dim=-1, largest=True)
                            for m_i in range(m_eff):
                                loss_mi = top_vals[:, m_i].sum()
                                j_all = torch.autograd.grad(
                                    loss_mi,
                                    h_leaf,
                                    retain_graph=(m_i < m_eff - 1),
                                    allow_unused=False,
                                )[0]
                                jac_rows[:, m_i, :] = j_all[b_idx, pos_t].detach().float().cpu()
                            jac_rows = jac_rows - jac_rows.mean(dim=1, keepdim=True)

                    for bi, oi in enumerate(sub_orig):
                        grad_margin[oi] = g_m_sub[bi]
                        grad_lp0[oi] = g_l_sub[bi]
                        grad_z_tilde[oi] = g_z_sub[bi]
                        if m_eff > 0:
                            jac_topm[oi] = jac_rows[bi]

                    del h_leaf, logits_ans, loss_margin, loss_lp0, loss_zt, g_m, g_l, g_z
                    if self.in_dev.type == "cuda":
                        torch.cuda.empty_cache()
        finally:
            self._restore_model_params(was_training, saved_req)

        return {
            "grad_margin": grad_margin,
            "grad_lp0": grad_lp0,
            "grad_z_tilde": grad_z_tilde,
            "jac_topm": jac_topm,
        }

    def compute_relp_at_points(
        self,
        dx_offset: torch.Tensor | None,
        attn_mode: str = "none",
        objective: str = "margin",
        grad_batch_size: int | None = None,
    ) -> torch.Tensor:
        """Compute 1-backward RelP gradient `[N, d]` (fp32) at `h_pert + dx_offset` (or `h_pert` if None)."""
        if objective not in VALID_OBJECTIVES:
            raise ValueError(
                f"Unsupported objective={objective!r}; expected one of {sorted(VALID_OBJECTIVES)}"
            )
        gb = max(1, int(grad_batch_size if grad_batch_size is not None else self.grad_batch_size))
        dx_src = dx_offset.detach().float() if dx_offset is not None else None
        if dx_src is not None and tuple(dx_src.shape) != (self.n_items, self.d_model):
            raise ValueError(
                f"Expected dx_offset shape {(self.n_items, self.d_model)}, got {tuple(dx_src.shape)}"
            )

        grad_out = torch.empty((self.n_items, self.d_model), dtype=torch.float32)
        was_training, saved_req = self._freeze_model_params()
        try:
            with relp_context(self.model, attn_mode=attn_mode, half_rule=True, norm_rule=True, act_rule=True):
                for ch in self._suffix.chunks:
                    ch_len = len(ch.orig_indices)
                    for s0 in range(0, ch_len, gb):
                        s1 = min(ch_len, s0 + gb)
                        mb = s1 - s0
                        sub_orig = ch.orig_indices[s0:s1]
                        dx_mb = dx_src[sub_orig] if dx_src is not None else None
                        h_leaf, sub_cache, sub_pos, sub_readout = self._make_suffix_leaf(
                            ch, s0, s1, dx_mb=dx_mb
                        )
                        b_idx = torch.arange(mb, device=h_leaf.device, dtype=torch.long)
                        pos_t = torch.tensor(sub_pos, device=h_leaf.device, dtype=torch.long)

                        with torch.enable_grad():
                            logits_ans = self._forward_suffix_logits_fp32(
                                h_leaf, sub_cache, sub_readout, use_relp_softcap=True
                            )
                            loss_sum = self._compute_objective_sum(logits_ans, sub_orig, objective)
                            g_all = torch.autograd.grad(
                                loss_sum, h_leaf, retain_graph=False, allow_unused=False
                            )[0]
                            g_sub = g_all[b_idx, pos_t].detach().float().cpu()

                        for bi, oi in enumerate(sub_orig):
                            grad_out[oi] = g_sub[bi]

                        del h_leaf, logits_ans, loss_sum, g_all, g_sub
                        if self.in_dev.type == "cuda":
                            torch.cuda.empty_cache()
        finally:
            self._restore_model_params(was_training, saved_req)

        return grad_out

    def compute_relp_1bwd(
        self,
        attn_mode: str = "none",
        objective: str = "margin",
        grad_batch_size: int | None = None,
    ) -> torch.Tensor:
        """Run 1-backward RelP at `h_pert` on suffix `L+1..end`, returning `[N, d]` fp32."""
        return self.compute_relp_at_points(
            dx_offset=None,
            attn_mode=attn_mode,
            objective=objective,
            grad_batch_size=grad_batch_size,
        )

    def compute_ig10(
        self,
        x_clean_minus_pert: torch.Tensor,
        n_steps: int = 10,
        quadrature: str = "gauss_legendre",
        objective: str = "margin",
        grad_batch_size: int | None = None,
    ) -> torch.Tensor:
        """Compute path-averaged Integrated Gradients `sum_q w_q * grad_h f(h_pert + alpha_q * dx)`.

        Supports `quadrature in {"gauss_legendre", "midpoint"}` mapped to `[0, 1]`, freeing the
        autograd graph after every `(micro_batch, step)` pass. Returns `[N, d]` fp32.
        """
        if objective not in VALID_OBJECTIVES:
            raise ValueError(
                f"Unsupported objective={objective!r}; expected one of {sorted(VALID_OBJECTIVES)}"
            )
        if quadrature not in VALID_QUADRATURES:
            raise ValueError(
                f"Unsupported quadrature={quadrature!r}; expected one of {sorted(VALID_QUADRATURES)}"
            )
        n_q = int(n_steps)
        if n_q < 1:
            raise ValueError(f"n_steps must be >= 1, got {n_steps}")

        dx_src = x_clean_minus_pert.detach().float()
        if tuple(dx_src.shape) != (self.n_items, self.d_model):
            raise ValueError(
                f"Expected x_clean_minus_pert shape {(self.n_items, self.d_model)}, "
                f"got {tuple(dx_src.shape)}"
            )

        if quadrature == "gauss_legendre":
            xi, wi = np.polynomial.legendre.leggauss(n_q)
            alphas = 0.5 * (xi + 1.0)
            weights = 0.5 * wi
        else:
            alphas = (np.arange(n_q, dtype=np.float64) + 0.5) / float(n_q)
            weights = np.full(n_q, 1.0 / float(n_q), dtype=np.float64)

        gb = max(1, int(grad_batch_size if grad_batch_size is not None else self.grad_batch_size))
        grad_acc = torch.zeros((self.n_items, self.d_model), dtype=torch.float32)

        was_training, saved_req = self._freeze_model_params()
        try:
            for ch in self._suffix.chunks:
                ch_len = len(ch.orig_indices)
                for s0 in range(0, ch_len, gb):
                    s1 = min(ch_len, s0 + gb)
                    mb = s1 - s0
                    sub_orig = ch.orig_indices[s0:s1]
                    dx_mb = dx_src[sub_orig]  # [mb, d]
                    acc_mb = torch.zeros((mb, self.d_model), dtype=torch.float32)

                    for alpha_q, weight_q in zip(alphas, weights):
                        dx_step = dx_mb * float(alpha_q)
                        h_leaf, sub_cache, sub_pos, sub_readout = self._make_suffix_leaf(
                            ch, s0, s1, dx_mb=dx_step
                        )
                        b_idx = torch.arange(mb, device=h_leaf.device, dtype=torch.long)
                        pos_t = torch.tensor(sub_pos, device=h_leaf.device, dtype=torch.long)

                        with torch.enable_grad():
                            logits_ans = self._forward_suffix_logits_fp32(
                                h_leaf, sub_cache, sub_readout, use_relp_softcap=False
                            )
                            loss_sum = self._compute_objective_sum(logits_ans, sub_orig, objective)
                            g_all = torch.autograd.grad(
                                loss_sum, h_leaf, retain_graph=False, allow_unused=False
                            )[0]
                            acc_mb.add_(g_all[b_idx, pos_t].detach().float().cpu(), alpha=float(weight_q))

                        del h_leaf, logits_ans, loss_sum, g_all
                        if self.in_dev.type == "cuda":
                            torch.cuda.empty_cache()

                    for bi, oi in enumerate(sub_orig):
                        grad_acc[oi] = acc_mb[bi]
        finally:
            self._restore_model_params(was_training, saved_req)

        return grad_acc


__all__ = [
    "VALID_OBJECTIVES",
    "VALID_QUADRATURES",
    "U1SuffixEvaluator",
]
