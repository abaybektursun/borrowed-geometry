"""Orthogonal Procrustes Discrepancy between substrate features and a target.

For features X ∈ R^(N×D_X) and target Y ∈ R^(N×D_Y), measures how well X
can be linearly transformed (orthogonal rotation, up to a basis change) to
match Y. Lower discrepancy = substrate already carries the target's geometry.

Procedure
---------
1. Center X and Y.
2. PCA-reduce X to dim k = D_Y (so X̂, Y share a dim).
3. Orthogonal Procrustes: find orthogonal R ∈ R^(k×k) minimizing
       ‖X̂ R − Y‖_F².
   Closed form: USVᵀ = SVD(X̂ᵀ Y), R = UVᵀ.
4. Normalized discrepancy:
       d_proc = ‖X̂ R − Y‖_F² / ‖Y‖_F².
5. Also report unconstrained-linear R² for context (upper bound on
   prediction quality with no orthogonality constraint).

Per V18 deep research the orthogonal-Procrustes proxy correlates
moderately (r ≈ 0.43–0.44) with downstream behavior-cloning success
rate — cheap go/no-go gate before sim engineering.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch


def _center(t: torch.Tensor) -> torch.Tensor:
    return t - t.mean(dim=0, keepdim=True)


def _pca_reduce(X: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """X [N, D] → X̂ [N, k] using top-k right singular vectors of centered X."""
    Xc = _center(X)
    U, S, Vt = torch.linalg.svd(Xc, full_matrices=False)
    V_k = Vt[:k].T  # [D, k]
    return Xc @ V_k, V_k


def orthogonal_procrustes(
    X: torch.Tensor,   # [N, k] (already centered, same dim as Y)
    Y: torch.Tensor,   # [N, k] (already centered)
) -> tuple[float, torch.Tensor]:
    """Returns (normalized_discrepancy, R) with R orthogonal [k, k]."""
    M = X.T @ Y  # [k, k]
    U, S, Vt = torch.linalg.svd(M, full_matrices=False)
    R = U @ Vt
    fit = X @ R
    residual = ((fit - Y) ** 2).sum().item()
    normalizer = (Y ** 2).sum().item()
    return residual / max(normalizer, 1e-12), R


def linear_r2(X: torch.Tensor, Y: torch.Tensor) -> float:
    """Unconstrained OLS R² of Y on X (centered). Upper bound on linear fit."""
    Xc, Yc = _center(X), _center(Y)
    W = torch.linalg.lstsq(Xc, Yc).solution  # [D_X, D_Y]
    pred = Xc @ W
    ss_res = ((pred - Yc) ** 2).sum().item()
    ss_tot = (Yc ** 2).sum().item()
    return 1.0 - ss_res / max(ss_tot, 1e-12)


def run(
    cache_dir: str,
    out_path: str,
    slice_start: int,
    slice_end: int,
    target: str = "actions",
) -> dict:
    """Compute Procrustes discrepancy for one substrate.

    cache_dir must contain pooled/L{a:02d}_{b:02d}.pt and actions.pt.
    target="actions" → flat action chunk targets.
    """
    cache = Path(cache_dir)
    pooled_path = cache / "pooled" / f"L{slice_start:02d}_{slice_end:02d}.pt"
    if not pooled_path.exists():
        raise FileNotFoundError(f"missing pooled features: {pooled_path}")

    X = torch.load(pooled_path).float()  # [N, D_X]
    if target == "actions":
        Y = torch.load(cache / "actions.pt").float().flatten(start_dim=1)
    else:
        Y = torch.load(target).float()
        if Y.dim() > 2:
            Y = Y.flatten(start_dim=1)

    assert X.shape[0] == Y.shape[0], f"N mismatch: X={X.shape} Y={Y.shape}"
    N, D_X = X.shape
    D_Y = Y.shape[-1]
    k = min(D_X, D_Y)
    print(f"[procrustes] L{slice_start}-{slice_end}: "
          f"X={tuple(X.shape)} Y={tuple(Y.shape)} → reduce to k={k}")

    X_k, V_k = _pca_reduce(X, k)
    Yc = _center(Y)
    discrepancy, R = orthogonal_procrustes(X_k, Yc)
    r2 = linear_r2(X, Y)
    print(f"[procrustes] discrepancy={discrepancy:.4f}  linear_R²={r2:.4f}")

    result = {
        "slice": [slice_start, slice_end],
        "target": target,
        "n": int(N),
        "d_x": int(D_X),
        "d_y": int(D_Y),
        "k": int(k),
        "procrustes_discrepancy": discrepancy,
        "linear_r2": r2,
        "pooled_path": str(pooled_path),
    }
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(result, indent=2))
    print(f"[procrustes] wrote {out_path}")
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--slice-start", type=int, required=True)
    ap.add_argument("--slice-end", type=int, required=True)
    ap.add_argument("--target", default="actions")
    args = ap.parse_args()
    run(
        cache_dir=args.cache_dir, out_path=args.out,
        slice_start=args.slice_start, slice_end=args.slice_end,
        target=args.target,
    )


if __name__ == "__main__":
    main()
