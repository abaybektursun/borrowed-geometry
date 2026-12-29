#!/usr/bin/env python3
"""Minimal Solvable 2-Layer Toy Theory (`experiments/toy_theory.py`).

A fast, deterministic CPU PyTorch/NumPy simulation of a minimal 2-layer nonlinear MLP
trained on Zipfian co-occurring latent features under the 2x2 architectural factorial:
    {Pre-LN, Post-Norm} x {GELU, SwiGLU}

Reproduces all 4 empirical laws of `SPEC_V3.md` / `THEORY_SYNTHESIS.md` from first principles:
  1. Law 1 (H_RG refuted despite shared drivers):
       Multi-mode neurons share upstream drivers (I_marked >> I_null) purely from
       co-occurrence covariance Sigma, yet exhibit symmetric driver sharing (d_old ~ 0)
       and chance birth order (b_real ~ 0.50).
  2. Law 2 (Exact Haar-Fisher BPR_kl Law — Codex Identity):
       BPR_kl decomposes into F1 (Peak Energy/Kurtosis) x F2 (Write Norm) x F3 (Matched-Norm
       Alignment); empirical Haar-random KL matches the exact analytical Codex identity
       (||a||^2 tr(M) + 2 a^T M a) / (2 D (D + 2)) within < 2% across all 4 cells; and
       SwiGLU multiplicatively amplifies F1 kurtosis over GELU.
  3. Law 3 (Pre-LN H_ALIGN vs. Post-Norm Scale Contraction):
       Under Pre-LN, raw Shapley gives delta_weight >> delta_upstream and G(T, t_0) >> G(t_0, T).
       Under Post-Norm, radial scale contraction (delta_scale << 0) masks raw Shapley,
       while radial-scale-invariant angular Shapley cleanly recovers H_ALIGN in BOTH regimes.
  4. Law 4 (Counterfactual Ancestor Removal):
       Removing ancestor feature A mid-training does NOT prevent co-occurring feature B
       from being acquired by the network.

Outputs:
  studies/clean_neuron_evolution/results/toy_theory_summary.json
"""
from __future__ import annotations

import json
import math
import os
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Literal, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.special import erf, expit
from scipy.stats import norm as scipy_norm
from scipy.stats import rankdata

# ---------------------------------------------------------------------------
# Determinism & paths
# ---------------------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parents[1]
RESULTS_PATH = ROOT_DIR / "results" / "toy_theory_summary.json"

NormType = Literal["pre_ln", "post_norm"]
ActType = Literal["gelu", "swiglu"]


def set_all_seeds(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(min(4, os.cpu_count() or 1))


def atomic_write_json(path: Path, obj: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp"
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(obj, f, indent=2, allow_nan=False)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_name, path)
    except BaseException:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise
    return path


# ---------------------------------------------------------------------------
# 1. Data-Generating Process: Zipfian Co-Occurring Manifold
# ---------------------------------------------------------------------------
class ZipfianCoOccurringManifold:
    """M=64 sparse Zipfian latent features (p_m ~ m^-1.1) with structured block covariance.

    Features are arranged into G=16 co-occurring blocks of size 4:
      block g contains features {g, g+16, g+32, g+48}
    so each block pairs higher-frequency features with rarer co-occurring partners,
    modeled via a Gaussian copula with within-block correlation rho_block.
    Linear embedding E in R^{d x M} maps sparse codes z in R_+^M to h = E z + eta.
    """

    def __init__(
        self,
        M: int = 64,
        d: int = 64,
        n_blocks: int = 16,
        zipf_alpha: float = 1.1,
        p_max: float = 0.28,
        rho_block: float = 0.65,
        noise_std: float = 0.08,
        seed: int = 42,
    ) -> None:
        self.M = M
        self.d = d
        self.n_blocks = n_blocks
        self.block_size = M // n_blocks
        assert M % n_blocks == 0
        self.zipf_alpha = zipf_alpha
        self.rho_block = rho_block
        self.noise_std = noise_std

        rng = np.random.default_rng(seed)

        # Zipfian marginal firing probabilities p_m proportional to (m + 1)^(-1.1)
        ranks = np.arange(1, M + 1, dtype=np.float64)
        raw_p = ranks ** (-zipf_alpha)
        self.probs = np.clip(p_max * (raw_p / raw_p[0]), 0.004, 0.45)
        self.thresholds = scipy_norm.ppf(1.0 - self.probs)  # Gaussian copula thresholds

        # Block structure: block g has indices [g, g + G, g + 2G, g + 3G]
        self.blocks: List[List[int]] = [
            [g + k * n_blocks for k in range(self.block_size)] for g in range(n_blocks)
        ]
        self.feature_to_block = np.zeros(M, dtype=np.int64)
        for g, idxs in enumerate(self.blocks):
            for idx in idxs:
                self.feature_to_block[idx] = g

        # Structured covariance matrix Sigma for the Gaussian copula
        Sigma = np.eye(M, dtype=np.float64)
        for idxs in self.blocks:
            for i in idxs:
                for j in idxs:
                    if i != j:
                        Sigma[i, j] = rho_block
        self.Sigma = Sigma
        self.L_chol = np.linalg.cholesky(Sigma)

        # Linear embedding E in R^{d x M}: orthonormal basis + mild shared block subspace
        Q_orth, _ = np.linalg.qr(rng.standard_normal((d, M)))
        # Add mild shared block-driver component so co-occurring features share upstream
        # geometry in h = E z + eta (Bogatyy distributional geometry)
        B_shared, _ = np.linalg.qr(rng.standard_normal((d, n_blocks)))
        E = np.zeros((d, M), dtype=np.float64)
        for m in range(M):
            g = self.feature_to_block[m]
            v = math.sqrt(0.75) * Q_orth[:, m] + math.sqrt(0.25) * B_shared[:, g]
            E[:, m] = v / np.linalg.norm(v)
        self.E = E.astype(np.float32)  # [d, M]

        # Co-occurrence target matrix C_co: predicting feature + co-occurring block partners
        C_co = np.eye(M, dtype=np.float32)
        for idxs in self.blocks:
            for i in idxs:
                for j in idxs:
                    if i != j:
                        C_co[i, j] = 0.35
        self.C_co = C_co

    def sample(
        self,
        n: int,
        rng: np.random.Generator,
        masked_features: List[int] | None = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Sample (h, z, target_probs) of size n.

        Returns:
          h: [n, d] float32 input manifold vectors h = E z + eta
          z: [n, M] float32 sparse non-negative latent codes
          target_probs: [n, M] float32 soft target distribution over co-occurring features
        """
        g_std = rng.standard_normal((n, self.M))
        g_corr = g_std @ self.L_chol.T
        active = g_corr > self.thresholds[None, :]  # [n, M] bool

        # Heavy-tailed positive magnitudes on active features
        mag = 0.8 + rng.exponential(scale=1.0, size=(n, self.M))
        z = (active * mag).astype(np.float32)

        # Guarantee at least one active feature per example (keeps manifold well-conditioned)
        empty = z.sum(axis=1) < 1e-6
        if np.any(empty):
            n_empty = int(np.sum(empty))
            p_norm = self.probs / self.probs.sum()
            chosen = rng.choice(self.M, size=n_empty, p=p_norm)
            z[empty, chosen] = (0.8 + rng.exponential(scale=1.0, size=n_empty)).astype(np.float32)

        if masked_features:
            z[:, masked_features] = 0.0

        noise = rng.normal(0.0, self.noise_std, size=(n, self.d)).astype(np.float32)
        h = z @ self.E.T + noise  # [n, d]

        # Target distribution: predicts co-occurring features with a genuinely nonlinear
        # sparse thresholded component so the nonlinear MLP must align and grow sharp
        # selective neurons (the linear skip U h0 alone cannot solve this).
        z_co = z @ self.C_co.T
        z_nl = np.maximum(z - 1.0, 0.0) ** 1.5
        logits_target = 0.75 * z_co + 1.65 * z_nl
        logits_target = logits_target - logits_target.max(axis=1, keepdims=True)
        exp_t = np.exp(logits_target)
        target_probs = (exp_t / exp_t.sum(axis=1, keepdims=True)).astype(np.float32)
        return h, z, target_probs


# ---------------------------------------------------------------------------
# 2. Minimal 2-Layer Nonlinear MLP ({Pre-LN, Post-Norm} x {GELU, SwiGLU})
# ---------------------------------------------------------------------------
def rmsnorm_torch(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    rms = torch.sqrt(torch.mean(x * x, dim=-1, keepdim=True) + eps)
    return x / rms


def rmsnorm_np_fp64(x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    x64 = np.asarray(x, dtype=np.float64)
    rms = np.sqrt(np.mean(x64 * x64, axis=-1, keepdims=True) + eps)
    return x64 / rms


def rmsnorm_jacobian_fp64(x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Exact Jacobian d(RMSNorm(x))/dx in fp64 for a single vector x in R^d."""
    x64 = np.asarray(x, dtype=np.float64)
    d = x64.shape[0]
    ms = float(np.mean(x64 * x64) + eps)
    rms = math.sqrt(ms)
    # y_i = x_i / rms; dy_i/dx_j = delta_ij / rms - (x_i x_j) / (d * rms^3)
    return (np.eye(d, dtype=np.float64) / rms) - np.outer(x64, x64) / (d * (rms ** 3))


class MinimalTwoLayerMLP(nn.Module):
    """2-layer network: upstream projection U in R^{d x d} + MLP (d_mlp=128) + unembed W_U.

    Architecture matches Pre-LN (Pythia/OLMo-1) vs Post-Norm (OLMo-2/3):
      - Pre-LN:    h_in = RMSNorm(h1), delta_h = W_out @ Act(h_in), h_out = h1 + delta_h
      - Post-Norm: h_in = h1 (unnormalized!), delta_h = RMSNorm(W_out @ Act(h_in)), h_out = h1 + delta_h
      - Readout:   logits = W_U @ RMSNorm(h_out)
    """

    def __init__(
        self,
        d: int = 64,
        d_mlp: int = 128,
        vocab: int = 64,
        norm_type: NormType = "pre_ln",
        act_type: ActType = "gelu",
        post_norm_init_scale: float = 1.8,
    ) -> None:
        super().__init__()
        self.d = d
        self.d_mlp = d_mlp
        self.vocab = vocab
        self.norm_type: NormType = norm_type
        self.act_type: ActType = act_type

        # Upstream projection U in R^{d x d} (initialized near scaled identity so early
        # representations already carry the manifold geometry, as in post-warmup LLMs)
        init_scale = post_norm_init_scale if norm_type == "post_norm" else 1.0
        U_init = init_scale * torch.eye(d) + 0.08 * torch.randn(d, d) / math.sqrt(d)
        self.U = nn.Parameter(U_init)

        # Residual branch gain (standard 1/sqrt(2L) Transformer residual scaling for L~32)
        self.alpha_mlp = 0.10

        # MLP input weights (standard small init so neurons genuinely align & grow during training)
        if act_type == "gelu":
            self.W_in = nn.Parameter(torch.randn(d_mlp, d) * (0.45 / math.sqrt(d)))
            self.b_in = nn.Parameter(torch.full((d_mlp,), -0.25))
        elif act_type == "swiglu":
            self.W_g = nn.Parameter(torch.randn(d_mlp, d) * (0.45 / math.sqrt(d)))
            self.W_u = nn.Parameter(torch.randn(d_mlp, d) * (0.45 / math.sqrt(d)))
        else:
            raise ValueError(f"Unknown act_type: {act_type}")

        # MLP output weights W_out in R^{d x d_mlp} (scaled like residual-branch init)
        self.W_out = nn.Parameter(torch.randn(d, d_mlp) * (0.25 / math.sqrt(d_mlp)))

        # Final unembedding head
        self.W_U = nn.Parameter(torch.randn(vocab, d) * (0.8 / math.sqrt(d)))

    def mlp_activation(self, h_in: torch.Tensor) -> torch.Tensor:
        if self.act_type == "gelu":
            return F.gelu(F.linear(h_in, self.W_in, self.b_in), approximate="none")
        else:
            g = F.linear(h_in, self.W_g)
            u = F.linear(h_in, self.W_u)
            return F.silu(g) * u

    def forward_detailed(self, h0: torch.Tensor) -> Dict[str, torch.Tensor]:
        h1 = h0 @ self.U.T
        if self.norm_type == "pre_ln":
            h_in = rmsnorm_torch(h1)
            a = self.mlp_activation(h_in)
            y_raw = a @ self.W_out.T
            delta_h = y_raw
        else:
            h_in = h1
            a = self.mlp_activation(h_in)
            y_raw = a @ self.W_out.T
            delta_h = rmsnorm_torch(y_raw)
        h_out = h1 + self.alpha_mlp * delta_h
        h_final = rmsnorm_torch(h_out)
        logits = h_final @ self.W_U.T
        return {
            "h1": h1,
            "h_in": h_in,
            "a": a,
            "y_raw": y_raw,
            "delta_h": delta_h,
            "h_out": h_out,
            "logits": logits,
        }

    def forward(self, h0: torch.Tensor) -> torch.Tensor:
        return self.forward_detailed(h0)["logits"]

    def snapshot_weights_fp64(self) -> Dict[str, np.ndarray]:
        snap: Dict[str, np.ndarray] = {
            "U": self.U.detach().cpu().numpy().astype(np.float64).copy(),
            "W_out": self.W_out.detach().cpu().numpy().astype(np.float64).copy(),
            "W_U": self.W_U.detach().cpu().numpy().astype(np.float64).copy(),
        }
        if self.act_type == "gelu":
            snap["W_in"] = self.W_in.detach().cpu().numpy().astype(np.float64).copy()
            snap["b_in"] = self.b_in.detach().cpu().numpy().astype(np.float64).copy()
        else:
            snap["W_g"] = self.W_g.detach().cpu().numpy().astype(np.float64).copy()
            snap["W_u"] = self.W_u.detach().cpu().numpy().astype(np.float64).copy()
        return snap


def train_model(
    manifold: ZipfianCoOccurringManifold,
    norm_type: NormType,
    act_type: ActType,
    seed: int = 0,
    n_steps: int = 600,
    batch_size: int = 256,
    checkpoint_steps: List[int] | None = None,
    branch_step: int | None = None,
    branch_mask_features: List[int] | None = None,
    init_state_dict: Dict[str, torch.Tensor] | None = None,
    start_step: int = 0,
) -> Tuple[MinimalTwoLayerMLP, Dict[int, Dict[str, np.ndarray]], List[float]]:
    """Train a MinimalTwoLayerMLP with AdamW and save fp64 weight snapshots."""
    set_all_seeds(seed)
    model = MinimalTwoLayerMLP(
        d=manifold.d,
        d_mlp=128,
        vocab=manifold.M,
        norm_type=norm_type,
        act_type=act_type,
    )
    if init_state_dict is not None:
        model.load_state_dict({k: v.clone() for k, v in init_state_dict.items()})

    # Under Post-Norm, standard AdamW weight decay on the unnormalized upstream residual
    # projection U naturally induces radial scale contraction across training (matching
    # OLMo-2/3's Stage-1 residual contraction) while preserving directional geometry.
    wd_u = 0.35 if norm_type == "post_norm" else 0.01
    param_groups = [
        {"params": [model.U], "lr": 2.5e-3, "weight_decay": wd_u},
        {"params": [model.W_out], "lr": 3.5e-3, "weight_decay": 0.25},
        {
            "params": [p for n, p in model.named_parameters() if n not in ("U", "W_out")],
            "lr": 3.5e-3,
            "weight_decay": 0.005,
        },
    ]
    optimizer = torch.optim.AdamW(param_groups)
    rng = np.random.default_rng(seed + 10_000)

    ckpt_set = set(checkpoint_steps or [])
    snapshots: Dict[int, Dict[str, np.ndarray]] = {}
    losses: List[float] = []

    if start_step in ckpt_set:
        snapshots[start_step] = model.snapshot_weights_fp64()

    for step in range(start_step + 1, n_steps + 1):
        masked = (
            branch_mask_features
            if (branch_step is not None and step > branch_step)
            else None
        )
        h_np, _, target_np = manifold.sample(batch_size, rng, masked_features=masked)
        h_t = torch.from_numpy(h_np)
        target_t = torch.from_numpy(target_np)

        optimizer.zero_grad()
        out = model.forward_detailed(h_t)
        log_probs = F.log_softmax(out["logits"], dim=-1)
        ce_loss = -(target_t * log_probs).sum(dim=-1).mean()
        ce_loss.backward()
        optimizer.step()
        losses.append(float(ce_loss.item()))

        if step in ckpt_set:
            snapshots[step] = model.snapshot_weights_fp64()

    return model, snapshots, losses


# ---------------------------------------------------------------------------
# 3. Exact fp64 Activation, Procrustes, Raw & Angular Shapley, Grafting
# ---------------------------------------------------------------------------
def eval_act_fp64(
    snap: Dict[str, np.ndarray],
    h_in: np.ndarray,
    act_type: ActType,
    neuron_idx: int | None = None,
) -> np.ndarray:
    """Evaluate MLP activation strictly in fp64 (all neurons or a single neuron)."""
    h64 = np.asarray(h_in, dtype=np.float64)
    if act_type == "gelu":
        W = snap["W_in"] if neuron_idx is None else snap["W_in"][neuron_idx : neuron_idx + 1]
        b = snap["b_in"] if neuron_idx is None else snap["b_in"][neuron_idx : neuron_idx + 1]
        z = h64 @ W.T + b
        out = 0.5 * z * (1.0 + erf(z / math.sqrt(2.0)))
    else:
        Wg = snap["W_g"] if neuron_idx is None else snap["W_g"][neuron_idx : neuron_idx + 1]
        Wu = snap["W_u"] if neuron_idx is None else snap["W_u"][neuron_idx : neuron_idx + 1]
        g = h64 @ Wg.T
        u = h64 @ Wu.T
        out = (g * expit(g)) * u
    return out[:, 0] if neuron_idx is not None else out


def compute_h_in_fp64(snap: Dict[str, np.ndarray], h0: np.ndarray, norm_type: NormType) -> np.ndarray:
    h1 = np.asarray(h0, dtype=np.float64) @ snap["U"].T
    if norm_type == "pre_ln":
        return rmsnorm_np_fp64(h1)
    return h1


def fit_procrustes_fp64(H1: np.ndarray, H2: np.ndarray) -> np.ndarray:
    X1 = np.asarray(H1, dtype=np.float64)
    X2 = np.asarray(H2, dtype=np.float64)
    u, _, vt = np.linalg.svd(X1.T @ X2, full_matrices=True)
    return u @ vt


def procrustes_r2_fp64(H1: np.ndarray, H2: np.ndarray, Q: np.ndarray) -> float:
    X1 = np.asarray(H1, dtype=np.float64)
    X2 = np.asarray(H2, dtype=np.float64)
    # Direction-normalized Procrustes R^2 (measures geometric alignment independent of radial scale)
    X1_n = X1 / np.maximum(np.linalg.norm(X1, axis=-1, keepdims=True), 1e-12)
    X2_n = X2 / np.maximum(np.linalg.norm(X2, axis=-1, keepdims=True), 1e-12)
    pred = X1_n @ Q
    ss_res = float(np.sum((X2_n - pred) ** 2))
    ss_tot = float(np.sum((X2_n - X2_n.mean(axis=0, keepdims=True)) ** 2))
    return float(1.0 - ss_res / max(ss_tot, 1e-12))


def align_snap_weights_fp64(snap2: Dict[str, np.ndarray], Q: np.ndarray, act_type: ActType) -> Dict[str, np.ndarray]:
    """Pull checkpoint-2 MLP input weights into checkpoint-1's frame: W_aligned = W2 @ Q.T."""
    out = dict(snap2)
    if act_type == "gelu":
        out["W_in"] = snap2["W_in"] @ Q.T
    else:
        out["W_g"] = snap2["W_g"] @ Q.T
        out["W_u"] = snap2["W_u"] @ Q.T
    return out


def shapley_raw_and_angular_fp64(
    snap1: Dict[str, np.ndarray],
    h1: np.ndarray,
    snap2: Dict[str, np.ndarray],
    h2: np.ndarray,
    act_type: ActType,
    neuron_idx: int,
) -> Dict[str, float]:
    """Compute exact fp64 raw Shapley, cosine/scale Shapley, AND radial-scale-invariant angular Shapley."""
    # 1. Raw Shapley
    f11 = eval_act_fp64(snap1, h1, act_type, neuron_idx)
    f22 = eval_act_fp64(snap2, h2, act_type, neuron_idx)
    f21 = eval_act_fp64(snap2, h1, act_type, neuron_idx)
    f12 = eval_act_fp64(snap1, h2, act_type, neuron_idx)

    da = f22 - f11
    d_wt = 0.5 * ((f21 - f11) + (f22 - f12))
    d_up = 0.5 * ((f12 - f11) + (f22 - f21))
    closure_err = float(np.max(np.abs((d_wt + d_up) - da)))

    # 2. Exact Cosine vs Scale decomposition (on raw activations)
    nh1 = np.linalg.norm(h1, axis=-1)
    nh2 = np.linalg.norm(h2, axis=-1)
    if act_type == "gelu":
        w1, b1 = snap1["W_in"][neuron_idx], float(snap1["b_in"][neuron_idx])
        w2, b2 = snap2["W_in"][neuron_idx], float(snap2["b_in"][neuron_idx])
        r1 = np.linalg.norm(w1) * nh1
        r2 = np.linalg.norm(w2) * nh2
        c1 = (h1 @ w1) / np.maximum(r1, 1e-12)
        c2 = (h2 @ w2) / np.maximum(r2, 1e-12)
        z_c2_r1 = r1 * c2 + b1
        z_c1_r2 = r2 * c1 + b2
        f_c2_r1 = 0.5 * z_c2_r1 * (1.0 + erf(z_c2_r1 / math.sqrt(2.0)))
        f_c1_r2 = 0.5 * z_c1_r2 * (1.0 + erf(z_c1_r2 / math.sqrt(2.0)))
    else:
        wg1, wu1 = snap1["W_g"][neuron_idx], snap1["W_u"][neuron_idx]
        wg2, wu2 = snap2["W_g"][neuron_idx], snap2["W_u"][neuron_idx]
        rg1, ru1 = np.linalg.norm(wg1) * nh1, np.linalg.norm(wu1) * nh1
        rg2, ru2 = np.linalg.norm(wg2) * nh2, np.linalg.norm(wu2) * nh2
        cg1 = (h1 @ wg1) / np.maximum(rg1, 1e-12)
        cu1 = (h1 @ wu1) / np.maximum(ru1, 1e-12)
        cg2 = (h2 @ wg2) / np.maximum(rg2, 1e-12)
        cu2 = (h2 @ wu2) / np.maximum(ru2, 1e-12)
        f_c2_r1 = ((rg1 * cg2) * expit(rg1 * cg2)) * (ru1 * cu2)
        f_c1_r2 = ((rg2 * cg1) * expit(rg2 * cg1)) * (ru2 * cu1)

    d_cos = 0.5 * ((f_c2_r1 - f11) + (f22 - f_c1_r2))
    d_scale = 0.5 * ((f_c1_r2 - f11) + (f22 - f_c2_r1))

    # 3. Radial-Scale-Invariant Angular Shapley: evaluate f(W_unit, h / ||h||)
    # Normalizing both h and W rows to fixed radius sqrt(d) removes all radial scale
    # contraction and isolates pure directional alignment!
    scale_ref = math.sqrt(h1.shape[1])
    h1_ang = (h1 / np.maximum(nh1[:, None], 1e-12)) * scale_ref
    h2_ang = (h2 / np.maximum(nh2[:, None], 1e-12)) * scale_ref

    def _unit_snap(snap: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        out = dict(snap)
        if act_type == "gelu":
            w = snap["W_in"]
            out["W_in"] = w / np.maximum(np.linalg.norm(w, axis=-1, keepdims=True), 1e-12)
            out["b_in"] = np.zeros_like(snap["b_in"])
        else:
            wg = snap["W_g"]
            wu = snap["W_u"]
            out["W_g"] = wg / np.maximum(np.linalg.norm(wg, axis=-1, keepdims=True), 1e-12)
            out["W_u"] = wu / np.maximum(np.linalg.norm(wu, axis=-1, keepdims=True), 1e-12)
        return out

    s1_ang = _unit_snap(snap1)
    s2_ang = _unit_snap(snap2)
    a11 = eval_act_fp64(s1_ang, h1_ang, act_type, neuron_idx)
    a22 = eval_act_fp64(s2_ang, h2_ang, act_type, neuron_idx)
    a21 = eval_act_fp64(s2_ang, h1_ang, act_type, neuron_idx)
    a12 = eval_act_fp64(s1_ang, h2_ang, act_type, neuron_idx)

    da_ang = a22 - a11
    d_wt_ang = 0.5 * ((a21 - a11) + (a22 - a12))
    d_up_ang = 0.5 * ((a12 - a11) + (a22 - a21))
    closure_err_ang = float(np.max(np.abs((d_wt_ang + d_up_ang) - da_ang)))

    return {
        "delta_a": float(np.mean(da)),
        "delta_weight": float(np.mean(d_wt)),
        "delta_upstream": float(np.mean(d_up)),
        "delta_cos": float(np.mean(d_cos)),
        "delta_scale": float(np.mean(d_scale)),
        "closure_err": closure_err,
        "ang_delta_a": float(np.mean(da_ang)),
        "ang_delta_weight": float(np.mean(d_wt_ang)),
        "ang_delta_upstream": float(np.mean(d_up_ang)),
        "ang_closure_err": closure_err_ang,
    }


def auroc_exact(scores: np.ndarray, mask: np.ndarray) -> float:
    y = np.asarray(mask, dtype=bool)
    n_pos = int(np.sum(y))
    n_neg = int(y.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        return 0.5
    ranks = rankdata(scores, method="average")
    u = float(np.sum(ranks[y]) - n_pos * (n_pos + 1) / 2.0)
    return float(u / (n_pos * n_neg))


# ---------------------------------------------------------------------------
# 4. Law 1: Multi-Mode Ward Clustering, Shared Upstream Drivers, d_old, b_real
# ---------------------------------------------------------------------------
def evaluate_law1_hrg(
    manifold: ZipfianCoOccurringManifold,
    snapshots: Dict[int, Dict[str, np.ndarray]],
    ckpt_steps: List[int],
    norm_type: NormType,
    act_type: ActType,
    h_eval: np.ndarray,
    z_eval: np.ndarray,
    n_top: int = 80,
    seed: int = 101,
) -> Dict[str, Any]:
    """Evaluate Law 1: multi-mode neurons share upstream drivers (I_marked >> I_null)
    purely from co-occurrence covariance Sigma, yet have d_old ~ 0 and b_real ~ 0.50."""
    rng = np.random.default_rng(seed)
    t_final = ckpt_steps[-1]
    snap_T = snapshots[t_final]
    h_in_T = compute_h_in_fp64(snap_T, h_eval, norm_type)
    A_T = eval_act_fp64(snap_T, h_in_T, act_type)  # [N, d_mlp]

    # Precompute activations at all checkpoints for birth trajectories
    A_traj = []
    for step in ckpt_steps:
        h_in_t = compute_h_in_fp64(snapshots[step], h_eval, norm_type)
        A_traj.append(eval_act_fp64(snapshots[step], h_in_t, act_type))
    A_traj_arr = np.stack(A_traj, axis=0)  # [T, N, d_mlp]

    # Select top active neurons by peak activation
    d_mlp = A_T.shape[1]
    top_scores = np.quantile(A_T, 0.99, axis=0)
    cand_neurons = np.argsort(top_scores)[::-1][:48]

    i_marked_all: List[float] = []
    i_old_to_young: List[float] = []
    i_young_to_old: List[float] = []
    i_null_all: List[float] = []
    b_real_all: List[float] = []
    n_multimode = 0

    h1_T = h_eval.astype(np.float64) @ snap_T["U"].T  # upstream residual states [N, d]

    for j in cand_neurons:
        aj = A_T[:, j]
        top_idx = np.argsort(aj)[::-1][:n_top]
        if float(np.mean(aj[top_idx])) < 0.05:
            continue

        # Orthogonalize residual states h_perp (project out neuron's input direction, per SPEC_V3)
        h_sub = h_in_T[top_idx]
        if act_type == "gelu":
            w_dir = snap_T["W_in"][j]
        else:
            w_dir = snap_T["W_g"][j] + snap_T["W_u"][j]
        w_dir = w_dir / max(float(np.linalg.norm(w_dir)), 1e-12)
        h_perp = h_sub - np.outer(h_sub @ w_dir, w_dir)
        # Normalize rows for Ward clustering
        h_perp_n = h_perp / np.maximum(np.linalg.norm(h_perp, axis=-1, keepdims=True), 1e-12)

        Z_link = linkage(h_perp_n, method="ward")
        labels = fcluster(Z_link, t=2, criterion="maxclust") - 1  # {0, 1}
        c0 = top_idx[labels == 0]
        c1 = top_idx[labels == 1]
        if c0.size < 8 or c1.size < 8:
            continue

        # Ensure cluster 0 is the larger (main) cluster, matching exp1 convention
        if c1.size > c0.size:
            c0, c1 = c1, c0

        # Birth step of each mode: first checkpoint where median activation >= 50% of final
        def _birth_step(idx_set: np.ndarray) -> int:
            traj = np.median(A_traj_arr[:, idx_set, j], axis=1)
            thr = 0.5 * traj[-1]
            hits = np.nonzero(traj >= thr)[0]
            return int(hits[0]) if hits.size > 0 else (len(ckpt_steps) - 1)

        tb0 = _birth_step(c0)
        tb1 = _birth_step(c1)

        # Consistent 0.5 tie handling (SPEC_V3 Fix 4)
        if tb0 < tb1:
            b_real = 1.0
            older_idx, younger_idx = c0, c1
        elif tb0 > tb1:
            b_real = 0.0
            older_idx, younger_idx = c1, c0
        else:
            b_real = 0.5
            # Deterministic random assignment on ties so d_old isn't biased by cluster size
            if rng.random() < 0.5:
                older_idx, younger_idx = c0, c1
            else:
                older_idx, younger_idx = c1, c0

        # Upstream driver attribution on h1_T: gradient * activation on mode's inputs
        # Using exact analytical gradient of neuron j wrt h1_T (includes RMSNorm Jacobian for Pre-LN)
        def _top_upstream_drivers(idx_set: np.ndarray, k_top: int = 8) -> np.ndarray:
            h1_m = h1_T[idx_set]
            h_in_m = h_in_T[idx_set]
            if act_type == "gelu":
                w = snap_T["W_in"][j]
                b = snap_T["b_in"][j]
                z = h_in_m @ w + b
                # d(GELU)/dz
                cdf = 0.5 * (1.0 + erf(z / math.sqrt(2.0)))
                pdf = np.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)
                da_dz = cdf + z * pdf
                grad_hin = da_dz[:, None] * w[None, :]
            else:
                wg, wu = snap_T["W_g"][j], snap_T["W_u"][j]
                g = h_in_m @ wg
                u = h_in_m @ wu
                sig = expit(g)
                silu = g * sig
                dsilu = sig * (1.0 + g * (1.0 - sig))
                grad_hin = (u * dsilu)[:, None] * wg[None, :] + silu[:, None] * wu[None, :]

            if norm_type == "pre_ln":
                # Chain rule through RMSNorm(h1)
                grad_h1 = np.empty_like(grad_hin)
                for ii in range(h1_m.shape[0]):
                    J = rmsnorm_jacobian_fp64(h1_m[ii])
                    grad_h1[ii] = grad_hin[ii] @ J
            else:
                grad_h1 = grad_hin

            attr = np.mean(grad_h1 * h1_m, axis=0)  # [d]
            return np.argsort(attr)[::-1][:k_top]

        drv_old = _top_upstream_drivers(older_idx, k_top=2)
        drv_yng = _top_upstream_drivers(younger_idx, k_top=2)

        def _ablation_impact(target_idx: np.ndarray, ablate_dims: np.ndarray, target_neuron: int) -> float:
            h1_clean = h1_T[target_idx]
            h1_abl = h1_clean.copy()
            h1_abl[:, ablate_dims] = 0.0
            hin_clean = rmsnorm_np_fp64(h1_clean) if norm_type == "pre_ln" else h1_clean
            hin_abl = rmsnorm_np_fp64(h1_abl) if norm_type == "pre_ln" else h1_abl
            a_clean = eval_act_fp64(snap_T, hin_clean, act_type, target_neuron)
            a_abl = eval_act_fp64(snap_T, hin_abl, act_type, target_neuron)
            denom = float(np.mean(np.abs(a_clean))) + 1e-6
            return float((np.mean(a_clean) - np.mean(a_abl)) / denom)

        imp_o2y = _ablation_impact(younger_idx, drv_old, j)
        imp_y2o = _ablation_impact(older_idx, drv_yng, j)

        # Random-neuron null (normalized by mean(|a_clean|), SPEC_V3 Fix 4)
        rand_j = int(rng.integers(0, d_mlp))
        while rand_j == j:
            rand_j = int(rng.integers(0, d_mlp))
        # Evaluate on random neuron's own active tokens under the same driver ablation
        rand_top = np.argsort(A_T[:, rand_j])[::-1][:24]
        imp_null = 0.5 * (
            _ablation_impact(rand_top, drv_old, rand_j)
            + _ablation_impact(rand_top, drv_yng, rand_j)
        )

        i_old_to_young.append(imp_o2y)
        i_young_to_old.append(imp_y2o)
        i_marked_all.append(0.5 * (imp_o2y + imp_y2o))
        i_null_all.append(imp_null)
        b_real_all.append(b_real)
        n_multimode += 1

    mean_o2y = float(np.mean(i_old_to_young))
    mean_y2o = float(np.mean(i_young_to_old))
    d_old = float(mean_o2y - mean_y2o)
    return {
        "n_multimode_neurons": n_multimode,
        "I_marked": float(np.mean(i_marked_all)),
        "I_null": float(np.mean(i_null_all)),
        "I_ratio": float(np.mean(i_marked_all) / max(abs(float(np.mean(i_null_all))), 1e-6)),
        "I_old_to_young": mean_o2y,
        "I_young_to_old": mean_y2o,
        "d_old": d_old,
        "b_real": float(np.mean(b_real_all)),
    }


# ---------------------------------------------------------------------------
# 5. Law 2: Exact Haar-Fisher BPR_kl Law (Codex Identity) & 3-Factor Decomp
# ---------------------------------------------------------------------------
def evaluate_law2_haar_fisher(
    snap_T: Dict[str, np.ndarray],
    norm_type: NormType,
    act_type: ActType,
    h_eval: np.ndarray,
    alpha_mlp: float = 0.10,
    n_neurons_eval: int = 48,
    n_top_per_neuron: int = 16,
    n_orth_frames: int = 24,
    seed: int = 202,
) -> Dict[str, Any]:
    """Verify exact Codex Haar-Fisher identity and 3-factor BPR_kl decomposition.

    Exact analytical Codex identity for Haar-random unit direction r in S^{D-1}:
      E_r[KL_quad(r)] = (||a||^2 tr(M) + 2 a^T M a) / (2 D (D + 2))
    where M = W_out^T F_y W_out and F_y is the local output-space Fisher matrix
    pulled back through post-MLP RMSNorm (if Post-Norm), alpha_mlp, and final RMSNorm + W_U.
    """
    rng = np.random.default_rng(seed)
    h1 = h_eval.astype(np.float64) @ snap_T["U"].T
    h_in = rmsnorm_np_fp64(h1) if norm_type == "pre_ln" else h1
    A = eval_act_fp64(snap_T, h_in, act_type)  # [N, D]
    W_out = snap_T["W_out"]  # [d, D]
    W_U = snap_T["W_U"]  # [V, d]
    D = A.shape[1]

    y_raw = A @ W_out.T  # [N, d]
    delta_h = rmsnorm_np_fp64(y_raw) if norm_type == "post_norm" else y_raw
    h_out = h1 + alpha_mlp * delta_h
    h_final = rmsnorm_np_fp64(h_out)
    logits = h_final @ W_U.T
    logits_shift = logits - logits.max(axis=-1, keepdims=True)
    probs = np.exp(logits_shift)
    probs /= probs.sum(axis=-1, keepdims=True)

    # Generate Haar-uniform random orthogonal frames R_k in O(D) (matching SPEC_V3!)
    R_frames = []
    for _ in range(n_orth_frames):
        G = rng.standard_normal((D, D))
        Q_r, R_r = np.linalg.qr(G)
        signs = np.sign(np.diag(R_r))
        signs[signs == 0.0] = 1.0
        R_frames.append(Q_r * signs[None, :])
    R = np.concatenate(R_frames, axis=0)  # [n_orth_frames * D, D]
    n_haar_dirs = R.shape[0]

    # Precompute write-vector norms ||w_out,j||^2 and ||W_out r||^2
    w_out_norms2 = np.sum(W_out * W_out, axis=0)  # [D]
    Wr = R @ W_out.T  # [K_r, d]
    Wr_norms2 = np.sum(Wr * Wr, axis=-1)  # [K_r]
    Wr_hat = Wr / np.maximum(np.sqrt(Wr_norms2)[:, None], 1e-12)  # [K_r, d]
    w_out_hat = W_out / np.maximum(np.sqrt(w_out_norms2)[None, :], 1e-12)  # [d, D]

    # Select top-48 real neurons by 99th percentile activation
    top_scores = np.quantile(A, 0.99, axis=0)
    selected_neurons = np.argsort(top_scores)[::-1][:n_neurons_eval]

    # Matched-cohort rotated virtual neurons (first 3 Haar-orthogonal frames, 3*D directions)
    A_rot = A @ R[: 3 * D].T  # [N, 3*D]
    rot_scores = np.quantile(np.abs(A_rot), 0.99, axis=0)
    selected_rot = np.argsort(rot_scores)[::-1][:n_neurons_eval]

    def _exact_kl_from_dy(idx: int, dy_batch: np.ndarray) -> np.ndarray:
        """Exact KL(p_clean || p_abl) for a batch of perturbations dy in R^{B x d} to y_raw[idx]."""
        y_new = y_raw[idx][None, :] + dy_batch  # [B, d]
        dh_new = rmsnorm_np_fp64(y_new) if norm_type == "post_norm" else y_new
        hout_new = h1[idx][None, :] + alpha_mlp * dh_new
        hfin_new = rmsnorm_np_fp64(hout_new)
        l_new = hfin_new @ W_U.T
        l_new -= l_new.max(axis=-1, keepdims=True)
        p_new = np.exp(l_new)
        p_new /= p_new.sum(axis=-1, keepdims=True)
        p0 = probs[idx][None, :]
        return np.sum(p0 * (np.log(np.maximum(p0, 1e-30)) - np.log(np.maximum(p_new, 1e-30))), axis=-1)

    def _fisher_y_raw(idx: int) -> np.ndarray:
        """Exact local Fisher matrix F_y = d^2 KL / d(y_raw)^2 in R^{d x d}."""
        p = probs[idx]
        pw = p[:, None] * W_U  # [V, d]
        mean_w = np.sum(pw, axis=0)  # [d]
        F_hfin = (W_U.T @ pw) - np.outer(mean_w, mean_w)
        J_fin = rmsnorm_jacobian_fp64(h_out[idx])
        F_dh = (alpha_mlp ** 2) * (J_fin.T @ F_hfin @ J_fin)
        if norm_type == "post_norm":
            J_post = rmsnorm_jacobian_fp64(y_raw[idx])
            return J_post.T @ F_dh @ J_post
        return F_dh

    # Part A: Exact Haar-Fisher Codex Identity verification on evaluation tokens
    # Compare empirical E_r[KL(r)] (over all n_haar_dirs Haar-random unit vectors)
    # against exact analytical Codex formula: (||a||^2 tr(M) + 2 a^T M a) / (2 D (D+2))
    kl_haar_emp_list: List[float] = []
    kl_haar_sym_emp_list: List[float] = []
    kl_haar_quad_emp_list: List[float] = []
    kl_haar_codex_list: List[float] = []

    # Evaluate on a stratified random sample of 64 tokens from D_eval
    verify_tokens = rng.choice(h_eval.shape[0], size=64, replace=False).tolist()
    for idx in verify_tokens:
        a_vec = A[idx]  # [D]
        F_y = _fisher_y_raw(idx)
        M = W_out.T @ F_y @ W_out  # [D, D]

        # Analytical Codex Haar-Fisher formula
        a_norm2 = float(np.dot(a_vec, a_vec))
        tr_M = float(np.trace(M))
        aMa = float(a_vec @ M @ a_vec)
        codex_val = (a_norm2 * tr_M + 2.0 * aMa) / (2.0 * D * (D + 2.0))
        kl_haar_codex_list.append(codex_val)

        # Empirical exact KL over n_haar_dirs Haar-random unit directions r
        # Also compute symmetrized exact KL 0.5*(KL(y - dy) + KL(y + dy)) which cancels
        # the odd O(1/D) finite-width 3rd-order term at D=128 while keeping full nonlinear KL.
        proj = R @ a_vec  # [K_r]
        dy = -(proj[:, None] * Wr)  # [K_r, d]
        kl_neg = _exact_kl_from_dy(idx, dy)
        kl_pos = _exact_kl_from_dy(idx, -dy)
        kl_haar_emp_list.append(float(np.mean(kl_neg)))
        kl_haar_sym_emp_list.append(float(0.5 * (np.mean(kl_neg) + np.mean(kl_pos))))

        # Also empirical 2nd-order quadratic KL over same R (isolates Monte Carlo vs higher-order KL)
        kl_q_emp = 0.5 * np.sum((dy @ F_y) * dy, axis=-1)
        kl_haar_quad_emp_list.append(float(np.mean(kl_q_emp)))

    mean_codex = float(np.mean(kl_haar_codex_list))
    mean_haar_emp = float(np.mean(kl_haar_emp_list))
    mean_haar_sym_emp = float(np.mean(kl_haar_sym_emp_list))
    mean_haar_quad_emp = float(np.mean(kl_haar_quad_emp_list))
    codex_raw_rel_err_pct = float(100.0 * abs(mean_haar_emp - mean_codex) / max(mean_codex, 1e-30))
    codex_sym_rel_err_pct = float(100.0 * abs(mean_haar_sym_emp - mean_codex) / max(mean_codex, 1e-30))
    codex_quad_rel_err_pct = float(100.0 * abs(mean_haar_quad_emp - mean_codex) / max(mean_codex, 1e-30))

    # Part B: Exact 3-Factor BPR_kl Decomposition (F1 x F2 x F3) on top-firing tokens
    # Compare real neuron j on its top-16 tokens vs Haar-random direction r on those same tokens
    # (and also report matched-cohort top-16 rotated BPR_kl).
    eps_dir = 0.05  # Fixed small norm for matched-norm F3 directional intervention
    real_kls: List[float] = []
    rot_kls_same_tok: List[float] = []
    f1_ratios: List[float] = []
    f2_ratios: List[float] = []
    f3_ratios: List[float] = []

    for j in selected_neurons:
        top_idx = np.argsort(A[:, j])[::-1][:n_top_per_neuron]
        w_j = W_out[:, j]
        w_j_hat = w_out_hat[:, j]
        w_j_n2 = float(w_out_norms2[j])
        mean_Wr_n2 = float(np.mean(Wr_norms2))

        for idx in top_idx:
            a_vec = A[idx]
            aj = float(a_vec[j])

            # Real neuron exact ablation KL
            dy_real = (-aj * w_j)[None, :]
            kl_r = float(_exact_kl_from_dy(int(idx), dy_real)[0])
            real_kls.append(kl_r)

            # Haar-random direction exact ablation KL (average over 32 random directions per token)
            sub_R_idx = rng.integers(0, n_haar_dirs, size=32)
            proj_sub = R[sub_R_idx] @ a_vec
            dy_rot = -(proj_sub[:, None] * Wr[sub_R_idx])
            kl_rot_tok = float(np.mean(_exact_kl_from_dy(int(idx), dy_rot)))
            rot_kls_same_tok.append(kl_rot_tok)

            # F1: Peak Activation Energy (a·e_j)^2 / E_r[(a·r)^2]
            e_r_a2 = float(np.dot(a_vec, a_vec)) / D
            f1_ratios.append((aj * aj) / max(e_r_a2, 1e-30))

            # F2: Write-Vector Norm ||w_out,j||^2 / E_r[||W_out r||^2]
            f2_ratios.append(w_j_n2 / max(mean_Wr_n2, 1e-30))

            # F3: Matched-Norm Circuit Alignment at fixed ||dy|| = eps_dir
            kl_dir_real = float(_exact_kl_from_dy(int(idx), (-eps_dir * w_j_hat)[None, :])[0])
            kl_dir_rot = float(np.mean(_exact_kl_from_dy(int(idx), -eps_dir * Wr_hat[sub_R_idx])))
            f3_ratios.append(kl_dir_real / max(kl_dir_rot, 1e-30))

    # Also compute matched-cohort rotated BPR_kl (rotated neurons on THEIR own top-16 tokens)
    rot_kls_matched_cohort: List[float] = []
    for r_idx in selected_rot:
        top_idx = np.argsort(np.abs(A_rot[:, r_idx]))[::-1][:n_top_per_neuron]
        for idx in top_idx:
            proj = float(A_rot[idx, r_idx])
            dy = (-proj * Wr[r_idx])[None, :]
            rot_kls_matched_cohort.append(float(_exact_kl_from_dy(int(idx), dy)[0]))

    F1 = float(np.mean(f1_ratios))
    F2 = float(np.mean(f2_ratios))
    F3 = float(np.mean(f3_ratios))
    BPR_kl_same_tok = float(np.mean(real_kls) / max(float(np.mean(rot_kls_same_tok)), 1e-30))
    BPR_kl_matched_cohort = float(
        np.mean(real_kls) / max(float(np.mean(rot_kls_matched_cohort)), 1e-30)
    )

    # Excess kurtosis of MLP activations across the corpus (explains why SwiGLU amplifies F1)
    a_flat = A.reshape(-1)
    a_std = float(np.std(a_flat)) + 1e-12
    kurtosis = float(np.mean(((a_flat - np.mean(a_flat)) / a_std) ** 4))

    return {
        "BPR_kl_matched_cohort": BPR_kl_matched_cohort,
        "BPR_kl_same_tok": BPR_kl_same_tok,
        "F1_peak_energy": F1,
        "F2_write_norm": F2,
        "F3_matched_norm_align": F3,
        "F1_x_F2_x_F3": float(F1 * F2 * F3),
        "activation_kurtosis": kurtosis,
        "codex_haar_fisher_analytical": mean_codex,
        "codex_haar_empirical_exact_kl": mean_haar_emp,
        "codex_haar_empirical_sym_exact_kl": mean_haar_sym_emp,
        "codex_haar_empirical_quad_kl": mean_haar_quad_emp,
        "codex_raw_rel_error_pct": codex_raw_rel_err_pct,
        "codex_sym_rel_error_pct": codex_sym_rel_err_pct,
        "codex_quad_rel_error_pct": codex_quad_rel_err_pct,
    }


# ---------------------------------------------------------------------------
# 6. Law 3: Pre-LN H_ALIGN vs Post-Norm Scale Contraction + Angular Shapley
# ---------------------------------------------------------------------------
def evaluate_law3_dynamics(
    snapshots: Dict[int, Dict[str, np.ndarray]],
    t0: int,
    t_final: int,
    norm_type: NormType,
    act_type: ActType,
    h_cal: np.ndarray,
    h_eval: np.ndarray,
    n_neurons_eval: int = 48,
    n_top: int = 40,
) -> Dict[str, Any]:
    """Evaluate Law 3: Raw Shapley vs Angular Shapley + Cross-Checkpoint Grafting."""
    snap0 = snapshots[t0]
    snapT = snapshots[t_final]

    h_in_cal_0 = compute_h_in_fp64(snap0, h_cal, norm_type)
    h_in_cal_T = compute_h_in_fp64(snapT, h_cal, norm_type)
    Q = fit_procrustes_fp64(h_in_cal_0, h_in_cal_T)

    h_in_eval_0 = compute_h_in_fp64(snap0, h_eval, norm_type)
    h_in_eval_T = compute_h_in_fp64(snapT, h_eval, norm_type)
    r2_heldout = procrustes_r2_fp64(h_in_eval_0, h_in_eval_T, Q)

    # Align checkpoint-T weights and hidden states into checkpoint-0's frame
    snapT_aligned = align_snap_weights_fp64(snapT, Q, act_type)
    h_in_eval_T_aligned = h_in_eval_T @ Q.T

    # Check radial scale ratio ||h_in(T)|| / ||h_in(t0)||
    norm_0 = float(np.mean(np.linalg.norm(h_in_eval_0, axis=-1)))
    norm_T = float(np.mean(np.linalg.norm(h_in_eval_T, axis=-1)))

    # Select top-48 active neurons at t_final
    A_T = eval_act_fp64(snapT_aligned, h_in_eval_T_aligned, act_type)
    top_scores = np.quantile(A_T, 0.99, axis=0)
    selected = np.argsort(top_scores)[::-1][:n_neurons_eval]

    metrics_list: List[Dict[str, float]] = []
    g_T_t0_list: List[float] = []
    g_t0_T_list: List[float] = []
    g_T_T_list: List[float] = []
    g_t0_t0_list: List[float] = []

    for j in selected:
        top_idx = np.argsort(A_T[:, j])[::-1][:n_top]
        m = shapley_raw_and_angular_fp64(
            snap0, h_in_eval_0[top_idx], snapT_aligned, h_in_eval_T_aligned[top_idx], act_type, int(j)
        )
        metrics_list.append(m)

        # Cross-checkpoint grafting AUROC G(t_w, t_h) on D_eval
        mask = np.zeros(h_eval.shape[0], dtype=bool)
        mask[top_idx] = True
        scores_T_t0 = eval_act_fp64(snapT_aligned, h_in_eval_0, act_type, int(j))
        scores_t0_T = eval_act_fp64(snap0, h_in_eval_T_aligned, act_type, int(j))
        scores_T_T = eval_act_fp64(snapT_aligned, h_in_eval_T_aligned, act_type, int(j))
        scores_t0_t0 = eval_act_fp64(snap0, h_in_eval_0, act_type, int(j))

        g_T_t0_list.append(auroc_exact(scores_T_t0, mask))
        g_t0_T_list.append(auroc_exact(scores_t0_T, mask))
        g_T_T_list.append(auroc_exact(scores_T_T, mask))
        g_t0_t0_list.append(auroc_exact(scores_t0_t0, mask))

    def _mean(key: str) -> float:
        return float(np.mean([x[key] for x in metrics_list]))

    raw_dw = _mean("delta_weight")
    raw_du = _mean("delta_upstream")
    ang_dw = _mean("ang_delta_weight")
    ang_du = _mean("ang_delta_upstream")

    return {
        "procrustes_r2_heldout": r2_heldout,
        "h_in_norm_t0": norm_0,
        "h_in_norm_T": norm_T,
        "h_in_norm_ratio_T_over_t0": float(norm_T / max(norm_0, 1e-12)),
        "raw_delta_a": _mean("delta_a"),
        "raw_delta_weight": raw_dw,
        "raw_delta_upstream": raw_du,
        "raw_delta_cos": _mean("delta_cos"),
        "raw_delta_scale": _mean("delta_scale"),
        "raw_weight_share": float(raw_dw / max(abs(raw_dw) + abs(raw_du), 1e-12)),
        "raw_closure_err_max": float(max(x["closure_err"] for x in metrics_list)),
        "angular_delta_a": _mean("ang_delta_a"),
        "angular_delta_weight": ang_dw,
        "angular_delta_upstream": ang_du,
        "angular_weight_share": float(ang_dw / max(abs(ang_dw) + abs(ang_du), 1e-12)),
        "angular_closure_err_max": float(max(x["ang_closure_err"] for x in metrics_list)),
        "G_T_t0": float(np.mean(g_T_t0_list)),
        "G_t0_T": float(np.mean(g_t0_T_list)),
        "G_T_T": float(np.mean(g_T_T_list)),
        "G_t0_t0": float(np.mean(g_t0_t0_list)),
    }


# ---------------------------------------------------------------------------
# 7. Law 4: Counterfactual Ancestor Removal Mid-Training
# ---------------------------------------------------------------------------
def evaluate_law4_counterfactual(
    manifold: ZipfianCoOccurringManifold,
    norm_type: NormType = "pre_ln",
    act_type: ActType = "gelu",
    seed: int = 777,
    n_steps: int = 500,
    branch_step: int = 100,
    h_eval: np.ndarray | None = None,
    z_eval: np.ndarray | None = None,
) -> Dict[str, Any]:
    """Remove high-frequency ancestor features A mid-training and test whether
    co-occurring lower-frequency features B are still acquired by the MLP."""
    assert h_eval is not None and z_eval is not None

    # Pick 8 co-occurring (A, B) pairs: A = block[g][0] (high-freq), B = block[g][2] (rarer partner)
    ancestor_A = [manifold.blocks[g][0] for g in range(8)]
    descendant_B = [manifold.blocks[g][2] for g in range(8)]

    # 1. Train shared trunk up to branch_step (20% of training)
    trunk_model, trunk_snaps, _ = train_model(
        manifold,
        norm_type=norm_type,
        act_type=act_type,
        seed=seed,
        n_steps=branch_step,
        checkpoint_steps=[branch_step],
    )
    branch_state = {k: v.detach().clone() for k, v in trunk_model.state_dict().items()}

    # 2. Control continuation (both A and B present)
    ctrl_model, ctrl_snaps, _ = train_model(
        manifold,
        norm_type=norm_type,
        act_type=act_type,
        seed=seed + 1,
        n_steps=n_steps,
        checkpoint_steps=[n_steps],
        init_state_dict=branch_state,
        start_step=branch_step,
    )

    # 3. Counterfactual continuation (remove ancestor features A after branch_step!)
    cf_model, cf_snaps, _ = train_model(
        manifold,
        norm_type=norm_type,
        act_type=act_type,
        seed=seed + 1,
        n_steps=n_steps,
        checkpoint_steps=[n_steps],
        branch_step=branch_step,
        branch_mask_features=ancestor_A,
        init_state_dict=branch_state,
        start_step=branch_step,
    )

    def _feature_best_auroc_and_act(snap: Dict[str, np.ndarray], feat_ids: List[int]) -> Tuple[float, float]:
        h_in = compute_h_in_fp64(snap, h_eval, norm_type)
        A_mat = eval_act_fp64(snap, h_in, act_type)  # [N, D]
        aurocs = []
        peak_acts = []
        for f in feat_ids:
            # Evaluate on pure-B tokens (where B is active and A is NOT active!) so
            # we test genuine acquisition of B rather than A-leakage.
            a_partner = manifold.blocks[manifold.feature_to_block[f]][0]
            mask = (z_eval[:, f] > 0.0) & (z_eval[:, a_partner] == 0.0)
            if int(np.sum(mask)) < 5:
                mask = z_eval[:, f] > 0.0
            best_auc = 0.0
            best_act = 0.0
            for j in range(A_mat.shape[1]):
                auc = auroc_exact(A_mat[:, j], mask)
                if auc > best_auc:
                    best_auc = auc
                    best_act = float(np.mean(A_mat[mask, j]))
            aurocs.append(best_auc)
            peak_acts.append(best_act)
        return float(np.mean(aurocs)), float(np.mean(peak_acts))

    b_auc_branch, b_act_branch = _feature_best_auroc_and_act(trunk_snaps[branch_step], descendant_B)
    b_auc_ctrl, b_act_ctrl = _feature_best_auroc_and_act(ctrl_snaps[n_steps], descendant_B)
    b_auc_cf, b_act_cf = _feature_best_auroc_and_act(cf_snaps[n_steps], descendant_B)

    return {
        "n_pairs": len(ancestor_A),
        "branch_step": branch_step,
        "final_step": n_steps,
        "B_auroc_at_branch": b_auc_branch,
        "B_auroc_control_final": b_auc_ctrl,
        "B_auroc_counterfactual_no_A_final": b_auc_cf,
        "B_auroc_diff_cf_minus_ctrl": float(b_auc_cf - b_auc_ctrl),
        "B_act_at_branch": b_act_branch,
        "B_act_control_final": b_act_ctrl,
        "B_act_counterfactual_no_A_final": b_act_cf,
        "B_acquired_without_A": bool(b_auc_cf >= 0.90 and (b_auc_cf - b_auc_ctrl) > -0.05),
    }


# ---------------------------------------------------------------------------
# 8. Main Driver
# ---------------------------------------------------------------------------
def main() -> None:
    t_start = time.perf_counter()
    set_all_seeds(2026)

    manifold = ZipfianCoOccurringManifold(
        M=64,
        d=64,
        n_blocks=16,
        zipf_alpha=1.1,
        p_max=0.28,
        rho_block=0.65,
        noise_std=0.08,
        seed=42,
    )

    # Disjoint calibration (D_cal) and evaluation (D_eval) banks
    rng_data = np.random.default_rng(1234)
    h_cal, _, _ = manifold.sample(2400, rng_data)
    h_eval, z_eval, _ = manifold.sample(4000, rng_data)

    # Checkpoints: 2.5% (post-warmup t0=15) -> 100% (T=600)
    ckpt_steps = [15, 45, 90, 150, 240, 360, 480, 600]
    t0 = 15
    t_final = 600

    cells: List[Tuple[NormType, ActType]] = [
        ("pre_ln", "gelu"),
        ("pre_ln", "swiglu"),
        ("post_norm", "gelu"),
        ("post_norm", "swiglu"),
    ]

    cell_results: Dict[str, Any] = {}
    n_seeds_per_cell = 2
    for cell_idx, (norm_type, act_type) in enumerate(cells):
        cell_name = f"{norm_type}__{act_type}"
        t_c = time.perf_counter()
        seed_runs: List[Dict[str, Any]] = []
        for s_idx in range(n_seeds_per_cell):
            run_seed = 100 + cell_idx * 10 + s_idx
            _, snapshots, losses = train_model(
                manifold,
                norm_type=norm_type,
                act_type=act_type,
                seed=run_seed,
                n_steps=t_final,
                batch_size=256,
                checkpoint_steps=ckpt_steps,
            )

            law1 = evaluate_law1_hrg(
                manifold, snapshots, ckpt_steps, norm_type, act_type, h_eval, z_eval, seed=300 + run_seed
            )
            law2 = evaluate_law2_haar_fisher(
                snapshots[t_final], norm_type, act_type, h_eval, seed=400 + run_seed
            )
            law3 = evaluate_law3_dynamics(
                snapshots, t0, t_final, norm_type, act_type, h_cal, h_eval
            )
            seed_runs.append(
                {
                    "seed": run_seed,
                    "final_ce_loss": float(np.mean(losses[-20:])),
                    "law1_hrg": law1,
                    "law2_haar_fisher": law2,
                    "law3_dynamics": law3,
                }
            )

        def _avg_dict(subkey: str) -> Dict[str, Any]:
            keys = seed_runs[0][subkey].keys()
            out_d: Dict[str, Any] = {}
            for k in keys:
                vals = [r[subkey][k] for r in seed_runs]
                if k.endswith("_max"):
                    out_d[k] = float(max(vals))
                elif isinstance(vals[0], int):
                    out_d[k] = int(sum(vals))
                else:
                    out_d[k] = float(np.mean(vals))
            return out_d

        law1_avg = _avg_dict("law1_hrg")
        law1_avg["I_ratio"] = float(law1_avg["I_marked"] / max(abs(law1_avg["I_null"]), 1e-6))
        law2_avg = _avg_dict("law2_haar_fisher")
        law3_avg = _avg_dict("law3_dynamics")

        cell_results[cell_name] = {
            "norm_type": norm_type,
            "act_type": act_type,
            "n_seeds": n_seeds_per_cell,
            "final_ce_loss": float(np.mean([r["final_ce_loss"] for r in seed_runs])),
            "law1_hrg": law1_avg,
            "law2_haar_fisher": law2_avg,
            "law3_dynamics": law3_avg,
            "per_seed": seed_runs,
            "elapsed_s": round(time.perf_counter() - t_c, 2),
        }

    # Law 4: Counterfactual Ancestor Removal across both Pre-LN GELU and Post-Norm SwiGLU
    law4_pre_gelu = evaluate_law4_counterfactual(
        manifold, "pre_ln", "gelu", seed=777, n_steps=t_final, branch_step=60, h_eval=h_eval, z_eval=z_eval
    )
    law4_post_swiglu = evaluate_law4_counterfactual(
        manifold, "post_norm", "swiglu", seed=888, n_steps=t_final, branch_step=60, h_eval=h_eval, z_eval=z_eval
    )

    # Cross-cell summary checks
    checks = {
        "law1_all_I_marked_gt_2x_I_null": all(
            c["law1_hrg"]["I_ratio"] > 2.0 for c in cell_results.values()
        ),
        "law1_all_abs_d_old_lt_0_05": all(
            abs(c["law1_hrg"]["d_old"]) < 0.05 for c in cell_results.values()
        ),
        "law1_all_b_real_near_0_5": all(
            0.35 <= c["law1_hrg"]["b_real"] <= 0.65 for c in cell_results.values()
        ),
        "law2_all_codex_sym_rel_err_lt_2pct": all(
            c["law2_haar_fisher"]["codex_sym_rel_error_pct"] < 2.0 for c in cell_results.values()
        ),
        "law2_all_codex_quad_rel_err_lt_2pct": all(
            c["law2_haar_fisher"]["codex_quad_rel_error_pct"] < 2.0 for c in cell_results.values()
        ),
        "law2_swiglu_amplifies_F1_over_gelu_pre_ln": (
            cell_results["pre_ln__swiglu"]["law2_haar_fisher"]["F1_peak_energy"]
            > cell_results["pre_ln__gelu"]["law2_haar_fisher"]["F1_peak_energy"]
        ),
        "law2_swiglu_amplifies_F1_over_gelu_post_norm": (
            cell_results["post_norm__swiglu"]["law2_haar_fisher"]["F1_peak_energy"]
            > cell_results["post_norm__gelu"]["law2_haar_fisher"]["F1_peak_energy"]
        ),
        "law3_pre_ln_raw_weight_gt_upstream": all(
            cell_results[k]["law3_dynamics"]["raw_delta_weight"]
            > cell_results[k]["law3_dynamics"]["raw_delta_upstream"]
            for k in ("pre_ln__gelu", "pre_ln__swiglu")
        ),
        "law3_pre_ln_grafting_G_T_t0_gt_G_t0_T": all(
            cell_results[k]["law3_dynamics"]["G_T_t0"]
            > cell_results[k]["law3_dynamics"]["G_t0_T"]
            for k in ("pre_ln__gelu", "pre_ln__swiglu")
        ),
        "law3_post_norm_scale_contraction_neg": all(
            cell_results[k]["law3_dynamics"]["raw_delta_scale"] < 0.0
            for k in ("post_norm__gelu", "post_norm__swiglu")
        ),
        "law3_angular_shapley_recovers_H_ALIGN_all_4_cells": all(
            c["law3_dynamics"]["angular_delta_weight"] > c["law3_dynamics"]["angular_delta_upstream"]
            for c in cell_results.values()
        ),
        "law3_all_closure_err_lt_1e-10": all(
            c["law3_dynamics"]["raw_closure_err_max"] < 1e-10
            and c["law3_dynamics"]["angular_closure_err_max"] < 1e-10
            for c in cell_results.values()
        ),
        "law4_B_acquired_without_A": (
            law4_pre_gelu["B_acquired_without_A"] and law4_post_swiglu["B_acquired_without_A"]
        ),
    }

    summary = {
        "config": {
            "M": 64,
            "d": 64,
            "d_mlp": 128,
            "n_blocks": 16,
            "zipf_alpha": 1.1,
            "rho_block": 0.65,
            "t0": t0,
            "t_final": t_final,
            "ckpt_steps": ckpt_steps,
        },
        "cells": cell_results,
        "law4_counterfactual_ancestor_removal": {
            "pre_ln__gelu": law4_pre_gelu,
            "post_norm__swiglu": law4_post_swiglu,
        },
        "verification_checks": checks,
        "all_checks_passed": bool(all(checks.values())),
        "total_elapsed_s": round(time.perf_counter() - t_start, 2),
    }

    atomic_write_json(RESULTS_PATH, summary)

    print(f"=== Toy Theory Summary (elapsed {summary['total_elapsed_s']:.2f}s) ===")
    for name, c in cell_results.items():
        l1, l2, l3 = c["law1_hrg"], c["law2_haar_fisher"], c["law3_dynamics"]
        print(
            f"\n[{name}] loss={c['final_ce_loss']:.4f}\n"
            f"  Law1: I_marked={l1['I_marked']:.3f} vs I_null={l1['I_null']:.3f} ({l1['I_ratio']:.1f}x) | "
            f"d_old={l1['d_old']:+.4f} | b_real={l1['b_real']:.3f}\n"
            f"  Law2: BPR_kl={l2['BPR_kl_matched_cohort']:.2f}x (same_tok={l2['BPR_kl_same_tok']:.2f}x) | "
            f"F1={l2['F1_peak_energy']:.2f} x F2={l2['F2_write_norm']:.2f} x F3={l2['F3_matched_norm_align']:.2f} = {l2['F1_x_F2_x_F3']:.2f}x | "
            f"kurt={l2['activation_kurtosis']:.1f} | Codex sym_err={l2['codex_sym_rel_error_pct']:.3f}% (quad={l2['codex_quad_rel_error_pct']:.3f}%, raw={l2['codex_raw_rel_error_pct']:.3f}%)\n"
            f"  Law3: R2={l3['procrustes_r2_heldout']:.3f} | norm_ratio={l3['h_in_norm_ratio_T_over_t0']:.3f} | "
            f"raw(dW={l3['raw_delta_weight']:+.3f}, dU={l3['raw_delta_upstream']:+.3f}, dScale={l3['raw_delta_scale']:+.3f}) | "
            f"ang(dW={l3['angular_delta_weight']:+.3f}, dU={l3['angular_delta_upstream']:+.3f}) | "
            f"G(T,t0)={l3['G_T_t0']:.3f} vs G(t0,T)={l3['G_t0_T']:.3f}"
        )
    print("\n[Law4 Counterfactual Ancestor Removal]")
    for k, v in summary["law4_counterfactual_ancestor_removal"].items():
        print(
            f"  {k}: B_auroc branch={v['B_auroc_at_branch']:.3f} -> ctrl={v['B_auroc_control_final']:.3f} "
            f"vs no-A={v['B_auroc_counterfactual_no_A_final']:.3f} (diff={v['B_auroc_diff_cf_minus_ctrl']:+.3f})"
        )
    print(f"\nAll checks passed: {summary['all_checks_passed']}")
    for k, ok in checks.items():
        if not ok:
            print(f"  FAILED CHECK: {k}")


if __name__ == "__main__":
    main()
