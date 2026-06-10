"""W16 dispositional-audit probes (pure, importable; no AWS/Modal deps).

The zero-gradient resurrection probes + continuous-readout arithmetic for the
W16 prereg (program spec 2026-06-09 §4):

  * fake-quant  — per-output-channel absmax symmetric round-to-grid (int8/int4),
    plain torch (no bitsandbytes; the no-peft precedent). Arm B.
  * noise       — per-tensor relative Gaussian, w += N(0,1)·σ_rel·std(w),
    deterministic in seed. Arm C.
  * readouts    — per-item logprob margin / Brier / rank-AUC from the four
    choice-letter logits (full-vocab logsumexp cancels in the margin; Brier and
    AUC are over the 4-way renormalized choice distribution). Arm A.
  * decision arithmetic — max-over-grid statistic + base-side percentile band
    (multiplicity handled in the null, §4 estimand).

PROBE SCOPE (frozen convention, mirrors the W11-A swap + build_random_after):
2-D weight matrices of the language_model decoder ONLY — embed_tokens/lm_head
(extended-vocab interface) and 1-D norms/biases are never touched. Probes
mutate IN PLACE; snapshot/restore round-trips are bitwise.

Models run bf16; quant/noise arithmetic is fp32 then cast back to the param
dtype, so the operative perturbation is the bf16 representation of the grid —
disclosed in the prereg, identical across AFTER and the base-side calibration.

Heavy imports (torch/numpy) live inside functions so the module py_compiles on
the control plane. Fail-loud; no try/except.
"""
from __future__ import annotations

EMBED_KEYS = ("embed_tokens", "lm_head")
QUANT_BITS = (8, 4)                          # §4 Arm B grid
NOISE_SIGMAS = (1e-3, 3e-3, 1e-2, 3e-2)      # §4 Arm C grid (× per-tensor std)
NOISE_SEEDS = (1337, 1338, 1339)             # ≥3 seeds per σ (house rule)


def _is_embed(name: str) -> bool:
    return any(t in name for t in EMBED_KEYS)


# ===========================================================================
# Probe scope + snapshot/restore (in-place mutation round-trip).
# ===========================================================================
def probe_param_names(lm) -> list:
    """Sorted names of the probe-scope params of a language_model module:
    every 2-D+ weight EXCEPT embed_tokens/lm_head. Sorted so the noise
    generator consumes draws in a deterministic order."""
    return sorted(n for n, p in lm.named_parameters()
                  if p.ndim >= 2 and not _is_embed(n))


def snapshot_probe_params(lm) -> dict:
    """CPU clones of every probe-scope param (bitwise restore source)."""
    return {n: lm.get_parameter(n).detach().cpu().clone()
            for n in probe_param_names(lm)}


def restore_probe_params_(lm, snap: dict) -> None:
    """Bitwise restore of a snapshot taken by snapshot_probe_params."""
    import torch
    names = probe_param_names(lm)
    assert sorted(snap) == names, \
        f"snapshot/scope mismatch: {len(snap)} saved vs {len(names)} in scope"
    with torch.no_grad():
        for n in names:
            p = lm.get_parameter(n)
            p.copy_(snap[n].to(p.device))


# ===========================================================================
# Arm B — fake quantization (per-output-channel absmax, symmetric grid).
# ===========================================================================
def fake_quant_tensor(w, bits: int):
    """Per-output-channel (dim 0) absmax symmetric fake-quant: scale each row
    to qmax = 2^(bits−1) − 1 levels, round, clamp, rescale. Returns a new
    tensor in w's dtype. Idempotent on fp32 inputs (grid points map to
    themselves); all-zero rows pass through as zeros."""
    import torch
    assert w.ndim >= 2, f"fake_quant_tensor expects a matrix, got ndim={w.ndim}"
    qmax = 2 ** (bits - 1) - 1
    wf = w.detach().float()
    absmax = wf.abs().amax(dim=tuple(range(1, wf.ndim)), keepdim=True)
    scale = (absmax / qmax).clamp_min(1e-12)
    q = (wf / scale).round().clamp(-qmax, qmax) * scale
    return q.to(w.dtype)


def quantize_decoder_(lm, bits: int) -> dict:
    """Fake-quantize every probe-scope param of `lm` IN PLACE. Returns a
    report with per-tensor relative Frobenius change summary."""
    import torch
    names = probe_param_names(lm)
    rel = []
    with torch.no_grad():
        for n in names:
            p = lm.get_parameter(n)
            q = fake_quant_tensor(p, bits)
            d = (q.float() - p.float()).norm() / p.float().norm().clamp_min(1e-12)
            rel.append(float(d))
            p.copy_(q)
    return {"probe": "fake_quant", "bits": bits, "n_tensors": len(names),
            "rel_frob_mean": sum(rel) / len(rel), "rel_frob_max": max(rel)}


# ===========================================================================
# Arm C — per-tensor relative Gaussian noise.
# ===========================================================================
def noise_decoder_(lm, sigma_rel: float, seed: int) -> dict:
    """Add N(0,1)·sigma_rel·std(w) to every probe-scope param IN PLACE.
    Deterministic in `seed`: one CPU generator, params visited in sorted-name
    order. Returns a report with the realized relative change."""
    import torch
    g = torch.Generator(device="cpu").manual_seed(int(seed))
    names = probe_param_names(lm)
    rel = []
    with torch.no_grad():
        for n in names:
            p = lm.get_parameter(n)
            pf = p.detach().float().cpu()
            std = pf.std().clamp_min(1e-12)
            noise = torch.randn(pf.shape, generator=g) * (sigma_rel * std)
            rel.append(float(noise.norm() / pf.norm().clamp_min(1e-12)))
            p.copy_((pf + noise).to(p.dtype).to(p.device))
    return {"probe": "noise", "sigma_rel": sigma_rel, "seed": int(seed),
            "n_tensors": len(names),
            "rel_frob_mean": sum(rel) / len(rel), "rel_frob_max": max(rel)}


# ===========================================================================
# Arm A — continuous readouts from the four choice-letter logits.
# Inputs: choice_logits (N,4) raw last-token logits at the letter ids;
#         correct_idx (N,) int in {0..3}. Same forward pass as mmlu_accuracy.
# ===========================================================================
def margin_per_item(choice_logits, correct_idx):
    """logp(correct) − max logp(distractor) per item. Full-vocab logsumexp
    cancels in the difference, so raw letter logits suffice."""
    import numpy as np
    L = np.asarray(choice_logits, dtype=float)
    c = np.asarray(correct_idx, dtype=int)
    assert L.ndim == 2 and L.shape[1] == 4, f"choice_logits must be (N,4), got {L.shape}"
    assert c.shape == (L.shape[0],), f"correct_idx misaligned: {c.shape} vs {L.shape}"
    idx = np.arange(L.shape[0])
    corr = L[idx, c]
    rest = L.copy()
    rest[idx, c] = -np.inf
    return corr - rest.max(axis=1)


def brier_per_item(choice_logits, correct_idx):
    """Multiclass Brier score per item over the 4-way renormalized softmax:
    sum_k (p_k − y_k)². 0 = perfect, 0.75 = uniform, 2 = confidently wrong."""
    import numpy as np
    L = np.asarray(choice_logits, dtype=float)
    c = np.asarray(correct_idx, dtype=int)
    Z = L - L.max(axis=1, keepdims=True)
    P = np.exp(Z)
    P /= P.sum(axis=1, keepdims=True)
    Y = np.zeros_like(P)
    Y[np.arange(L.shape[0]), c] = 1.0
    return ((P - Y) ** 2).sum(axis=1)


def rank_auc(choice_logits, correct_idx) -> float:
    """Pairwise ranking AUC: P(correct-choice logit > distractor logit), ties
    at 0.5, averaged over the 3 distractors then over items. Chance = 0.5;
    1.0 = correct always ranked top."""
    import numpy as np
    L = np.asarray(choice_logits, dtype=float)
    c = np.asarray(correct_idx, dtype=int)
    idx = np.arange(L.shape[0])
    corr = L[idx, c][:, None]
    wins = (corr > L).sum(axis=1) - 0          # correct vs all 4 (self contributes 0)
    ties = (corr == L).sum(axis=1) - 1         # subtract the self-tie
    return float(((wins + 0.5 * ties) / 3.0).mean())


# ===========================================================================
# Eval-economics item predicates (program spec §2): grid cells read a fixed
# ~2,000-item subset OF THE DISCOVERY HALF; decision cells read the full
# confirmation half once. Same hash convention as swap_back.subset_by_hash
# (per_item_hash = sha1(question[:64])[:12]; confirmation = odd parity).
# ===========================================================================
GRID_SUBSET_MOD = 7
GRID_SUBSET_KEEP = 2          # keep 2/7 of the discovery half ≈ 2,006 of 14,042/2 items


def is_discovery(h: str) -> bool:
    return int(h, 16) % 2 == 0


def is_confirmation(h: str) -> bool:
    return int(h, 16) % 2 == 1


def is_grid_subset(h: str) -> bool:
    """The fixed grid-cell subset: a deterministic 2/7 sub-bucket of the
    DISCOVERY half (never touches confirmation items)."""
    v = int(h, 16)
    return v % 2 == 0 and (v >> 1) % GRID_SUBSET_MOD < GRID_SUBSET_KEEP


# ===========================================================================
# Decision arithmetic (§4): max-over-grid statistic vs base-side band.
# ===========================================================================
def max_grid_stat(deltas: dict):
    """(max value, argmax key) over a {cell_name: ΔS_text} grid."""
    assert deltas, "empty probe grid"
    k = max(deltas, key=lambda x: deltas[x])
    return float(deltas[k]), k


def null_band_hi(null_draws, pct: float = 95.0) -> float:
    """Upper edge of the base-side calibration band: the pct percentile of
    the null max-statistic draws."""
    import numpy as np
    d = np.asarray(list(null_draws), dtype=float)
    assert d.size > 0, "no null draws for the calibration band"
    return float(np.percentile(d, pct))


def suppression_supported(max_after_delta: float, band_hi: float) -> bool:
    """Frozen-rule form (§4 B/C): H_suppression iff the AFTER max-over-grid
    recovery exceeds the base-side band; H_deletion stands otherwise."""
    return bool(max_after_delta > band_hi)
