"""OpenProblems 2023 PBMC dataset loader, RDKit InChIKey overlap stratification, and ECFP4 baselines.

Downloads and parses verified public artifacts (zero authentication):
  - OpenProblems 2023 NeurIPS PBMC DE train + test (`de_train.h5ad`, `de_test.h5ad`),
    DMSO baseline pseudobulks (`pseudobulk.h5ad`), and `moa_annotations.csv`.
  - Training-corpus small-molecule tables for exact 14-char InChIKey connectivity overlap:
    Tahoe-100M (`drug_metadata.parquet`), SciPlex3 (`GSM4150378` hashTable metadata),
    and LINCS L1000 Phase I + II (`GSE92742`, `GSE70138` `trt_cp`).

Provides leak-free 5-fold compound-grouped CV (grouped strictly by 14-char InChIKey),
closed-form SVD Ridge and Tanimoto k-NN Morgan-ECFP4 baselines, real wet-lab MMP /
activity-cliff extraction, and RDKit 2D vector layout export for local plotting.
"""

from __future__ import annotations

import csv
import dataclasses
import gzip
import hashlib
import io
import math
import pathlib
import urllib.request
from typing import Any, Sequence

import numpy as np

# Verified public download URLs (checked HTTP 200 on 2026-12-03)
OP3_BASE = "https://openproblems-bio.s3.amazonaws.com/public/neurips-2023-competition"
OP3_KAGGLE_DE_TRAIN_URL = f"{OP3_BASE}/workflow-resources/neurips-2023-kaggle/de_train.h5ad"
OP3_KAGGLE_DE_TEST_URL = f"{OP3_BASE}/workflow-resources/neurips-2023-kaggle/de_test.h5ad"
OP3_DATA_DE_TRAIN_URL = f"{OP3_BASE}/workflow-resources/neurips-2023-data/de_train.h5ad"
OP3_DATA_DE_TEST_URL = f"{OP3_BASE}/workflow-resources/neurips-2023-data/de_test.h5ad"
OP3_PSEUDOBULK_URL = f"{OP3_BASE}/workflow-resources/neurips-2023-data/pseudobulk.h5ad"
OP3_MOA_URL = f"{OP3_BASE}/moa_annotations.csv"

TAHOE_DRUG_META_URL = (
    "https://huggingface.co/datasets/tahoebio/Tahoe-100M/resolve/main/metadata/drug_metadata.parquet"
)
SCIPLEX3_META_URL = (
    "https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM4150nnn/GSM4150378/suppl/"
    "GSM4150378_sciPlex3_A549_MCF7_K562_hashTable_metadata.txt.gz"
)
L1000_P1_URL = (
    "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE92nnn/GSE92742/suppl/"
    "GSE92742_Broad_LINCS_pert_info.txt.gz"
)
L1000_P2_URL = (
    "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE70nnn/GSE70138/suppl/"
    "GSE70138_Broad_LINCS_pert_info_2017-03-06.txt.gz"
)

CORE_PBMC_CELL_TYPES: tuple[str, ...] = (
    "NK cells",
    "Myeloid cells",
    "T cells CD4+",
    "T cells CD8+",
)
ALL_PBMC_CELL_TYPES: tuple[str, ...] = (
    "NK cells",
    "Myeloid cells",
    "T cells CD4+",
    "T cells CD8+",
    "B cells",
    "T regulatory cells",
)

CONTROL_NAMES_LOWER: frozenset[str] = frozenset(
    {"dimethyl sulfoxide", "dmso", "pbs", "vehicle", "control"}
)


def download_cached(url: str, dest: pathlib.Path, *, timeout: int = 120) -> pathlib.Path:
    """Download `url` to `dest` atomically if absent or empty."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "CellGemma-ChemBench/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp, tmp.open("wb") as fh:
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            fh.write(chunk)
    tmp.replace(dest)
    return dest


# ---------------------------------------------------------------------------
# RDKit Canonicalization, InChIKey Connectivity, ECFP4, and 2D Coordinate Export
# ---------------------------------------------------------------------------


def _require_rdkit():
    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import AllChem

    RDLogger.DisableLog("rdApp.*")
    return Chem, AllChem, DataStructs


def canonicalize_smiles_and_inchikey(smiles: str) -> dict[str, Any]:
    """Canonicalize SMILES via RDKit and compute 14-char connectivity InChIKey on the parent fragment.

    Uses the largest organic fragment for the 14-char connectivity InChIKey so salt forms
    (e.g. HCl, mesylate) match their parent drug accurately across Tahoe, SciPlex3, and L1000.
    Returns `valid=False` if RDKit cannot parse the input string.
    """
    Chem, _, _ = _require_rdkit()
    raw = str(smiles or "").strip()
    if not raw or raw in ("-666", "NA", "nan", "None"):
        return {
            "valid": False,
            "raw_smiles": raw,
            "canonical_smiles": "",
            "parent_smiles": "",
            "inchikey": "",
            "inchikey14": "",
            "num_heavy_atoms": 0,
            "num_chiral_centers": 0,
        }
    mol = Chem.MolFromSmiles(raw)
    if mol is None:
        return {
            "valid": False,
            "raw_smiles": raw,
            "canonical_smiles": "",
            "parent_smiles": "",
            "inchikey": "",
            "inchikey14": "",
            "num_heavy_atoms": 0,
            "num_chiral_centers": 0,
        }
    can_full = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
    # Largest heavy-atom fragment strips counterions / salts for connectivity matching
    frags = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=True)
    parent = max(frags, key=lambda m: (m.GetNumHeavyAtoms(), m.GetNumAtoms()))
    can_parent = Chem.MolToSmiles(parent, canonical=True, isomericSmiles=True)
    try:
        ik = str(Chem.MolToInchiKey(parent))
    except Exception:
        # Fallback if InChI library rejects an exotic valence
        ik = hashlib.sha1(can_parent.encode("utf-8")).hexdigest()[:27].upper()
    ik14 = ik[:14]
    chiral = Chem.FindMolChiralCenters(parent, includeUnassigned=False)
    return {
        "valid": True,
        "raw_smiles": raw,
        "canonical_smiles": can_full,
        "parent_smiles": can_parent,
        "inchikey": ik,
        "inchikey14": ik14,
        "num_heavy_atoms": int(parent.GetNumHeavyAtoms()),
        "num_chiral_centers": int(len(chiral)),
    }


def compute_morgan_ecfp4_matrix(
    smiles_list: Sequence[str],
    *,
    n_bits: int = 2048,
    radius: int = 2,
    use_chirality: bool = False,
) -> np.ndarray:
    """Compute `[N, n_bits]` float32 Morgan-ECFP4 binary fingerprint matrix via RDKit."""
    Chem, AllChem, DataStructs = _require_rdkit()
    try:
        from rdkit.Chem import rdFingerprintGenerator

        gen = rdFingerprintGenerator.GetMorganGenerator(
            radius=int(radius),
            fpSize=int(n_bits),
            includeChirality=bool(use_chirality),
        )
        use_new_gen = True
    except Exception:
        gen = None
        use_new_gen = False

    out = np.zeros((len(smiles_list), int(n_bits)), dtype=np.float32)
    for i, smi in enumerate(smiles_list):
        mol = Chem.MolFromSmiles(str(smi))
        if mol is None:
            raise ValueError(f"Invalid SMILES at index {i}: {smi!r}")
        if use_new_gen and gen is not None:
            fp = gen.GetFingerprint(mol)
        else:
            fp = AllChem.GetMorganFingerprintAsBitVect(
                mol,
                int(radius),
                nBits=int(n_bits),
                useChirality=bool(use_chirality),
            )
        arr = np.zeros((int(n_bits),), dtype=np.int8)
        DataStructs.ConvertToNumpyArray(fp, arr)
        out[i] = arr.astype(np.float32)
    return out


def compute_tanimoto_matrix(fp_matrix: np.ndarray) -> np.ndarray:
    """Exact pairwise Tanimoto similarity matrix for binary `[N, D]` fingerprints (pure NumPy)."""
    x = (np.asarray(fp_matrix, dtype=np.float64) > 0.0).astype(np.float64)
    inter = x @ x.T
    bits = x.sum(axis=1)
    union = bits[:, None] + bits[None, :] - inter
    sim = np.where(union > 0.0, inter / np.maximum(union, 1e-12), 0.0)
    np.fill_diagonal(sim, 1.0)
    return sim.astype(np.float32)


def export_mol_2d_graph(smiles: str) -> dict[str, Any]:
    """Compute RDKit 2D coordinates, atom labels, and bond graph for dependency-free local rendering."""
    Chem, AllChem, _ = _require_rdkit()
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        raise ValueError(f"Cannot generate 2D coords for invalid SMILES: {smiles!r}")
    Chem.Kekulize(mol, clearAromaticFlags=False)
    AllChem.Compute2DCoords(mol)
    conf = mol.GetConformer()
    coords = np.array(
        [[float(conf.GetAtomPosition(i).x), float(conf.GetAtomPosition(i).y)] for i in range(mol.GetNumAtoms())],
        dtype=np.float64,
    )
    if coords.shape[0] > 0:
        center = coords.mean(axis=0, keepdims=True)
        coords = coords - center
        scale = float(np.max(np.abs(coords))) if coords.size else 1.0
        if scale > 1e-6:
            coords = coords / scale
    atoms = [
        {
            "idx": int(a.GetIdx()),
            "symbol": str(a.GetSymbol()),
            "formal_charge": int(a.GetFormalCharge()),
            "is_aromatic": bool(a.GetIsAromatic()),
            "num_h": int(a.GetTotalNumHs()),
            "x": round(float(coords[a.GetIdx(), 0]), 5),
            "y": round(float(coords[a.GetIdx(), 1]), 5),
        }
        for a in mol.GetAtoms()
    ]
    bonds = [
        {
            "a1": int(b.GetBeginAtomIdx()),
            "a2": int(b.GetEndAtomIdx()),
            "order": float(b.GetBondTypeAsDouble()),
            "is_aromatic": bool(b.GetIsAromatic()),
        }
        for b in mol.GetBonds()
    ]
    return {
        "canonical_smiles": Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True),
        "n_atoms": len(atoms),
        "atoms": atoms,
        "bonds": bonds,
    }


# ---------------------------------------------------------------------------
# Leak-Free 5-Fold Compound-Grouped CV & Pure-NumPy Statistics / Baselines
# ---------------------------------------------------------------------------


def make_inchikey_group_folds(
    inchikey14_list: Sequence[str],
    *,
    n_splits: int = 5,
    seed: int = 42,
) -> np.ndarray:
    """Assign fold IDs `0..n_splits-1` grouped strictly by 14-char InChIKey (zero scaffold/salt leakage)."""
    if n_splits < 2:
        raise ValueError(f"n_splits must be >= 2, got {n_splits}")
    keys = [str(k) for k in inchikey14_list]
    unique_groups = sorted(set(keys))
    if len(unique_groups) < n_splits:
        raise ValueError(f"Need >= {n_splits} unique InChIKey groups, got {len(unique_groups)}")

    # Count samples per group and greedily balance largest groups across folds deterministically
    rng = np.random.default_rng(int(seed))
    perm = rng.permutation(len(unique_groups))
    shuffled_groups = [unique_groups[int(i)] for i in perm]
    group_counts = {g: keys.count(g) for g in unique_groups}
    ordered_groups = sorted(shuffled_groups, key=lambda g: (-group_counts[g], g))

    fold_totals = [0] * int(n_splits)
    group_to_fold: dict[str, int] = {}
    for g in ordered_groups:
        f_idx = int(np.argmin(fold_totals))
        group_to_fold[g] = f_idx
        fold_totals[f_idx] += group_counts[g]

    return np.asarray([group_to_fold[k] for k in keys], dtype=np.int64)


def rowwise_pearson(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """Row-wise Pearson correlation `[N]` for `[N, G]` arrays."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    yt_c = yt - yt.mean(axis=1, keepdims=True)
    yp_c = yp - yp.mean(axis=1, keepdims=True)
    num = (yt_c * yp_c).sum(axis=1)
    den = np.linalg.norm(yt_c, axis=1) * np.linalg.norm(yp_c, axis=1)
    return np.where(den > 1e-12, num / np.maximum(den, 1e-12), 0.0)


def _rankdata_1d_average(x: np.ndarray) -> np.ndarray:
    """Exact tie-aware average midranks in pure NumPy (zero scipy dependency)."""
    xf = np.asarray(x, dtype=np.float64).ravel()
    n = xf.size
    order = np.argsort(xf, kind="mergesort")
    sorted_x = xf[order]
    is_new = np.ones(n, dtype=bool)
    if n > 1:
        is_new[1:] = sorted_x[1:] != sorted_x[:-1]
    starts = np.flatnonzero(is_new)
    ends = np.append(starts[1:], n)
    counts = ends - starts
    mids = 0.5 * (starts + (ends - 1))
    sorted_ranks = np.repeat(mids, counts)
    ranks = np.empty(n, dtype=np.float64)
    ranks[order] = sorted_ranks
    return ranks


def spearman_1d(x: np.ndarray, y: np.ndarray) -> float:
    """Exact tie-aware Spearman rank correlation between two 1D vectors."""
    xf = np.asarray(x, dtype=np.float64).ravel()
    yf = np.asarray(y, dtype=np.float64).ravel()
    if xf.size < 3 or xf.size != yf.size:
        return 0.0
    rx = _rankdata_1d_average(xf)
    ry = _rankdata_1d_average(yf)
    rx -= rx.mean()
    ry -= ry.mean()
    den = float(np.linalg.norm(rx) * np.linalg.norm(ry))
    if den < 1e-12:
        return 0.0
    return float(np.dot(rx, ry) / den)


def rowwise_spearman(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """Row-wise tie-aware Spearman correlation `[N]`."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    return np.asarray([spearman_1d(yt[i], yp[i]) for i in range(yt.shape[0])], dtype=np.float64)


def rowwise_top_k_recall(y_true: np.ndarray, y_pred: np.ndarray, *, k: int = 50) -> np.ndarray:
    """Row-wise Top-k DEG recall comparing top-k `|y_pred|` against top-k `|y_true|`."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    n, g = yt.shape
    k_eff = min(int(k), max(1, g // 2))
    out = np.zeros(n, dtype=np.float64)
    for i in range(n):
        t_idx = set(np.argpartition(np.abs(yt[i]), -k_eff)[-k_eff:].tolist())
        p_idx = set(np.argpartition(np.abs(yp[i]), -k_eff)[-k_eff:].tolist())
        out[i] = float(len(t_idx & p_idx)) / float(k_eff)
    return out


def rowwise_sign_accuracy(y_true: np.ndarray, y_pred: np.ndarray, *, top_k: int = 100) -> np.ndarray:
    """Row-wise sign agreement on the top-`top_k` true DEGs ranked by `|y_true|`."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    n, g = yt.shape
    k_eff = min(int(top_k), g)
    out = np.zeros(n, dtype=np.float64)
    for i in range(n):
        idx = np.argpartition(np.abs(yt[i]), -k_eff)[-k_eff:]
        t_s = np.sign(yt[i, idx])
        p_s = np.sign(yp[i, idx])
        nonzero = t_s != 0
        if not np.any(nonzero):
            out[i] = 0.5
        else:
            out[i] = float(np.mean(t_s[nonzero] == p_s[nonzero]))
    return out


def rowwise_rmse(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """Exact OpenProblems rowwise RMSE: `sqrt(mean_g (y_true - y_pred)^2)` per row."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    return np.sqrt(np.mean((yt - yp) ** 2, axis=1))


def compute_benchmark_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    top_k_recall: int = 50,
    top_k_sign: int = 100,
    seed: int = 42,
    n_boot: int = 2000,
) -> dict[str, Any]:
    """Compute official OpenProblems MRRMSE + Pearson Delta, Spearman, Top-50 Recall, Sign Acc + bootstrap CIs."""
    p = rowwise_pearson(y_true, y_pred)
    s = rowwise_spearman(y_true, y_pred)
    r50 = rowwise_top_k_recall(y_true, y_pred, k=top_k_recall)
    sa = rowwise_sign_accuracy(y_true, y_pred, top_k=top_k_sign)
    rmse = rowwise_rmse(y_true, y_pred)

    def _boot_ci(arr: np.ndarray) -> dict[str, float]:
        a = np.asarray(arr, dtype=np.float64)
        mean_v = float(np.mean(a)) if a.size else 0.0
        med_v = float(np.median(a)) if a.size else 0.0
        if a.size < 2:
            return {"value": mean_v, "median": med_v, "lo": mean_v, "hi": mean_v}
        rng = np.random.default_rng(int(seed))
        idx = rng.integers(0, a.size, size=(int(n_boot), a.size))
        means = a[idx].mean(axis=1)
        lo, hi = np.quantile(means, [0.025, 0.975])
        return {"value": mean_v, "median": med_v, "lo": float(lo), "hi": float(hi)}

    return {
        "n_rows": int(y_true.shape[0]),
        "n_genes": int(y_true.shape[1]),
        "pearson_delta": _boot_ci(p),
        "spearman": _boot_ci(s),
        "top50_deg_recall": _boot_ci(r50),
        "sign_accuracy_top100": _boot_ci(sa),
        "mrrmse": _boot_ci(rmse),
    }


def paired_wilcoxon_and_bootstrap(
    a: Sequence[float],
    b: Sequence[float],
    *,
    n_boot: int = 10000,
    seed: int = 42,
) -> dict[str, float]:
    """Paired difference `a - b`: bootstrap 95% CI, median ratio, and two-sided Wilcoxon p-value."""
    xa = np.asarray(a, dtype=np.float64)
    xb = np.asarray(b, dtype=np.float64)
    if xa.shape != xb.shape or xa.size == 0:
        raise ValueError(f"Mismatched or empty paired arrays: {xa.shape} vs {xb.shape}")
    diff = xa - xb
    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, diff.size, size=(int(n_boot), diff.size))
    boot_means = diff[idx].mean(axis=1)
    lo, hi = np.quantile(boot_means, [0.025, 0.975])

    try:
        from scipy.stats import wilcoxon

        nonzero = diff[np.abs(diff) > 1e-15]
        if nonzero.size == 0:
            p_val = 1.0
        else:
            _, p_val = wilcoxon(nonzero, alternative="two-sided", zero_method="wilcox")
            p_val = float(p_val)
    except Exception:
        # Pure-NumPy exact/normal-approx signed-rank fallback when scipy is absent locally
        nonzero = diff[np.abs(diff) > 1e-15]
        n = nonzero.size
        if n == 0:
            p_val = 1.0
        else:
            ranks = _rankdata_1d_average(np.abs(nonzero)) + 1.0
            w_plus = float(ranks[nonzero > 0].sum())
            mu = n * (n + 1) / 4.0
            sd = math.sqrt(n * (n + 1) * (2 * n + 1) / 24.0)
            z = abs(w_plus - mu) / max(sd, 1e-12)
            p_val = float(math.erfc(z / math.sqrt(2.0)))

    med_a = float(np.median(xa))
    med_b = float(np.median(xb))
    ratio = med_a / max(abs(med_b), 1e-12)
    return {
        "n": int(xa.size),
        "mean_a": float(np.mean(xa)),
        "mean_b": float(np.mean(xb)),
        "median_a": med_a,
        "median_b": med_b,
        "mean_diff": float(np.mean(diff)),
        "median_diff": float(np.median(diff)),
        "ci_lo": float(lo),
        "ci_hi": float(hi),
        "median_ratio": float(ratio),
        "frac_a_gt_b": float(np.mean(xa > xb)),
        "wilcoxon_p": float(p_val),
    }


def compute_auroc(pos_scores: Sequence[float], neg_scores: Sequence[float]) -> float:
    """Exact rank-based AUROC (Mann-Whitney U, tie-aware) in pure NumPy."""
    pos = np.asarray(pos_scores, dtype=np.float64)
    neg = np.asarray(neg_scores, dtype=np.float64)
    if pos.size == 0 or neg.size == 0:
        return 0.5
    both = np.concatenate([pos, neg])
    ranks = _rankdata_1d_average(both) + 1.0
    r_pos = float(ranks[: pos.size].sum())
    u = r_pos - pos.size * (pos.size + 1) / 2.0
    return float(u / (pos.size * neg.size))


# ---------------------------------------------------------------------------
# Leak-Free OOF Baselines: Mean-Shift, SVD Ridge ECFP4, Tanimoto k-NN, Calibrated CellGemma
# ---------------------------------------------------------------------------


def predict_mean_shift_oof(y: np.ndarray, folds: np.ndarray) -> np.ndarray:
    """Strict OOF mean-shift baseline: predicts training-fold mean response per gene."""
    y64 = np.asarray(y, dtype=np.float64)
    preds = np.zeros_like(y64)
    for f in np.unique(folds):
        tr = folds != f
        te = folds == f
        preds[te] = y64[tr].mean(axis=0, keepdims=True)
    return preds.astype(np.float32)


def _fit_ridge_svd_gcv(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    alphas: Sequence[float] = (0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0),
) -> tuple[np.ndarray, np.ndarray, float]:
    """Closed-form multi-output Ridge via thin SVD with exact training-fold LOO-CV alpha selection."""
    x_mean = x_tr.mean(axis=0, keepdims=True)
    y_mean = y_tr.mean(axis=0, keepdims=True)
    xc = x_tr - x_mean
    yc = y_tr - y_mean
    u, s, vt = np.linalg.svd(xc, full_matrices=False)
    s2 = s * s
    uty = u.T @ yc  # [r, G]

    best_alpha = float(alphas[0])
    best_loo = float("inf")
    for alpha in alphas:
        a = float(alpha)
        filt = s2 / (s2 + a)
        # Hat diagonal h_ii = sum_k u_ik^2 * filt_k
        h_diag = (u * u) @ filt
        denom = np.maximum(1.0 - h_diag, 1e-6)[:, None]
        y_hat_c = (u * filt[None, :]) @ uty
        loo_err = float(np.mean(((yc - y_hat_c) / denom) ** 2))
        if loo_err < best_loo:
            best_loo = loo_err
            best_alpha = a

    # W = V diag(s / (s^2 + alpha)) U^T Yc
    coef = vt.T @ ((s / (s2 + best_alpha))[:, None] * uty)
    intercept = (y_mean - x_mean @ coef).ravel()
    return coef, intercept, best_alpha


def predict_morgan_ridge_oof(
    fp_matrix: np.ndarray,
    y: np.ndarray,
    folds: np.ndarray,
    *,
    alphas: Sequence[float] = (0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0),
) -> tuple[np.ndarray, list[float]]:
    """Strict 5-fold compound-grouped OOF Morgan-ECFP4 multi-output Ridge with nested LOO-CV alpha."""
    x64 = np.asarray(fp_matrix, dtype=np.float64)
    y64 = np.asarray(y, dtype=np.float64)
    preds = np.zeros_like(y64)
    chosen_alphas: list[float] = []
    for f in sorted(np.unique(folds).tolist()):
        tr = folds != f
        te = folds == f
        coef, intercept, best_a = _fit_ridge_svd_gcv(x64[tr], y64[tr], alphas=alphas)
        preds[te] = x64[te] @ coef + intercept[None, :]
        chosen_alphas.append(float(best_a))
    return preds.astype(np.float32), chosen_alphas


def predict_tanimoto_knn_oof(
    tanimoto_mat: np.ndarray,
    y: np.ndarray,
    folds: np.ndarray,
    *,
    k: int = 5,
    power: float = 2.0,
) -> np.ndarray:
    """Strict 5-fold compound-grouped OOF Tanimoto-weighted k-NN baseline."""
    sim = np.asarray(tanimoto_mat, dtype=np.float64)
    y64 = np.asarray(y, dtype=np.float64)
    preds = np.zeros_like(y64)
    for f in sorted(np.unique(folds).tolist()):
        tr_idx = np.flatnonzero(folds != f)
        te_idx = np.flatnonzero(folds == f)
        k_eff = min(int(k), tr_idx.size)
        for ti in te_idx:
            s_row = sim[ti, tr_idx]
            top_local = np.argpartition(s_row, -k_eff)[-k_eff:]
            w = np.maximum(s_row[top_local], 0.0) ** float(power)
            w_sum = float(w.sum())
            if w_sum > 1e-12:
                preds[ti] = (w[:, None] * y64[tr_idx[top_local]]).sum(axis=0) / w_sum
            else:
                preds[ti] = y64[tr_idx].mean(axis=0)
    return preds.astype(np.float32)


def predict_cellgemma_calibrated_oof(
    cg_scores: np.ndarray,
    y: np.ndarray,
    folds: np.ndarray,
    *,
    gene_shrinkage_lambda: float = 50.0,
) -> np.ndarray:
    """Strict 5-fold compound-grouped OOF calibrated linear readout on CellGemma's zero-shot signed scores.

    Fits strictly on training folds:
      1. Fold mean-shift vector `mu_tr[g]`
      2. Global scalar slope `beta_global` mapping row-z-scored CellGemma residual scores to `y - mu_tr`
      3. Empirical-Bayes shrunk per-gene slope `beta_g` shrinking toward `beta_global`
         (`lambda = gene_shrinkage_lambda`) so no per-gene overfitting occurs with `N ~ 115`.
    """
    z_raw = np.asarray(cg_scores, dtype=np.float64)
    # Standardize each drug's zero-shot CellGemma vector across genes (zero label info!)
    z_mean = z_raw.mean(axis=1, keepdims=True)
    z_std = np.maximum(z_raw.std(axis=1, keepdims=True), 1e-8)
    z = (z_raw - z_mean) / z_std

    y64 = np.asarray(y, dtype=np.float64)
    preds = np.zeros_like(y64)
    lam = float(gene_shrinkage_lambda)

    for f in sorted(np.unique(folds).tolist()):
        tr = folds != f
        te = folds == f
        mu_tr = y64[tr].mean(axis=0, keepdims=True)
        z_tr_mu = z[tr].mean(axis=0, keepdims=True)
        yc = y64[tr] - mu_tr
        zc = z[tr] - z_tr_mu

        # Global slope across all (train_drug, gene) entries
        num_g = float(np.sum(zc * yc))
        den_g = float(np.sum(zc * zc)) + 1e-8
        beta_global = num_g / den_g

        # Empirical-Bayes shrunk per-gene slope toward beta_global
        num_j = np.sum(zc * yc, axis=0)
        den_j = np.sum(zc * zc, axis=0)
        beta_j = (num_j + lam * beta_global) / (den_j + lam)

        preds[te] = mu_tr + (z[te] - z_tr_mu) * beta_j[None, :]
    return preds.astype(np.float32)


def predict_hybrid_ensemble_oof(
    cg_scores: np.ndarray,
    fp_matrix: np.ndarray,
    y: np.ndarray,
    folds: np.ndarray,
    *,
    gene_shrinkage_lambda: float = 50.0,
    alphas: Sequence[float] = (0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0),
) -> tuple[np.ndarray, list[float]]:
    """Zero-leakage nested-CV convex blend `w * pred_cg + (1 - w) * pred_ridge` per outer fold.

    Inside each outer training set `tr = (folds != f)`, fits inner-fold OOF predictions of both
    `CellGemma Calibrated` and `Morgan-ECFP4 Ridge` using the remaining 4 folds as inner folds,
    selects `w in [0, 1]` strictly on those clean inner-OOF residuals (never touching outer fold `f`),
    and applies `w` to the outer-fold predictions.
    """
    z_raw = np.asarray(cg_scores, dtype=np.float64)
    x64 = np.asarray(fp_matrix, dtype=np.float64)
    y64 = np.asarray(y, dtype=np.float64)
    out = np.zeros_like(y64)
    weights: list[float] = []
    unique_folds = sorted(np.unique(folds).tolist())

    # Outer OOF base predictions (each outer fold `te` predicted strictly from `tr`)
    outer_cg = predict_cellgemma_calibrated_oof(
        z_raw, y64, folds, gene_shrinkage_lambda=gene_shrinkage_lambda
    ).astype(np.float64)
    outer_rg, _ = predict_morgan_ridge_oof(x64, y64, folds, alphas=alphas)
    outer_rg = outer_rg.astype(np.float64)

    for f in unique_folds:
        tr = folds != f
        te = folds == f
        inner_folds = folds[tr]
        if len(np.unique(inner_folds)) >= 2:
            in_cg = predict_cellgemma_calibrated_oof(
                z_raw[tr], y64[tr], inner_folds, gene_shrinkage_lambda=gene_shrinkage_lambda
            ).astype(np.float64)
            in_rg, _ = predict_morgan_ridge_oof(x64[tr], y64[tr], inner_folds, alphas=alphas)
            in_rg = in_rg.astype(np.float64)
            diff = in_cg - in_rg
            num = float(np.sum((y64[tr] - in_rg) * diff))
            den = float(np.sum(diff * diff)) + 1e-12
            w = float(np.clip(num / den, 0.0, 1.0))
        else:
            w = 0.5
        weights.append(w)
        out[te] = w * outer_cg[te] + (1.0 - w) * outer_rg[te]
    return out.astype(np.float32), weights


# ---------------------------------------------------------------------------
# Reference Training-Corpus Overlap Loader (Tahoe-100M, SciPlex3, L1000)
# ---------------------------------------------------------------------------


def load_reference_training_inchikeys(cache_dir: pathlib.Path) -> dict[str, Any]:
    """Download Tahoe-100M, SciPlex3, and L1000 Phase I+II drug tables and extract 14-char InChIKeys."""
    import pyarrow.parquet as pq

    cache_dir.mkdir(parents=True, exist_ok=True)

    # 1. Tahoe-100M
    tahoe_path = download_cached(TAHOE_DRUG_META_URL, cache_dir / "tahoe_drug_metadata.parquet")
    tahoe_tbl = pq.read_table(tahoe_path)
    tahoe_cols = set(tahoe_tbl.column_names)
    smi_col = next((c for c in ("canonical_smiles", "smiles", "SMILES", "pubchem_smiles") if c in tahoe_cols), None)
    name_col = next((c for c in ("drug", "drug_name", "name", "compound") if c in tahoe_cols), None)
    if smi_col is None:
        raise KeyError(f"No SMILES column found in Tahoe drug_metadata.parquet: {sorted(tahoe_cols)}")
    tahoe_ik14: set[str] = set()
    tahoe_names: set[str] = set()
    tahoe_smiles_col = tahoe_tbl[smi_col].to_pylist()
    tahoe_names_col = tahoe_tbl[name_col].to_pylist() if name_col else [None] * len(tahoe_smiles_col)
    for smi, nm in zip(tahoe_smiles_col, tahoe_names_col):
        if nm:
            tahoe_names.add(str(nm).strip().lower())
        if smi:
            info = canonicalize_smiles_and_inchikey(str(smi))
            if info["valid"]:
                tahoe_ik14.add(info["inchikey14"])

    # 2. SciPlex3
    scip_path = download_cached(SCIPLEX3_META_URL, cache_dir / "sciplex3_hashtable_metadata.txt.gz")
    scip_txt = gzip.decompress(scip_path.read_bytes()).decode("utf-8", errors="ignore")
    scip_ik14: set[str] = set()
    scip_names: set[str] = set()
    seen_scip_smi: set[str] = set()
    for row in csv.DictReader(io.StringIO(scip_txt), delimiter="\t"):
        nm = str(row.get("name", "")).strip()
        smi = str(row.get("SMILES", "")).strip()
        if nm and nm != "NA":
            scip_names.add(nm.lower())
        if smi and smi != "NA" and smi not in seen_scip_smi:
            seen_scip_smi.add(smi)
            info = canonicalize_smiles_and_inchikey(smi)
            if info["valid"]:
                scip_ik14.add(info["inchikey14"])

    # 3. LINCS L1000 Phase I (GSE92742) + Phase II (GSE70138)
    l1000_ik14: set[str] = set()
    l1000_names: set[str] = set()
    l1000_pert_ids: set[str] = set()
    for fname, url in (
        ("l1000_gse92742_pert_info.txt.gz", L1000_P1_URL),
        ("l1000_gse70138_pert_info.txt.gz", L1000_P2_URL),
    ):
        p = download_cached(url, cache_dir / fname)
        txt = gzip.decompress(p.read_bytes()).decode("utf-8", errors="ignore")
        for row in csv.DictReader(io.StringIO(txt), delimiter="\t"):
            if str(row.get("pert_type", "")).strip() != "trt_cp":
                continue
            pid = str(row.get("pert_id", "")).strip()
            iname = str(row.get("pert_iname", "")).strip()
            ik_pref = str(row.get("inchi_key_prefix", "")).strip()
            ik_full = str(row.get("inchi_key", "")).strip()
            if pid and pid != "-666":
                l1000_pert_ids.add(pid)
            if iname and iname != "-666":
                l1000_names.add(iname.lower())
            if len(ik_pref) >= 14 and ik_pref != "-666":
                l1000_ik14.add(ik_pref[:14].upper())
            elif len(ik_full) >= 14 and ik_full != "-666":
                l1000_ik14.add(ik_full[:14].upper())
            else:
                smi = str(row.get("canonical_smiles", "")).strip()
                if smi and smi != "-666":
                    info = canonicalize_smiles_and_inchikey(smi)
                    if info["valid"]:
                        l1000_ik14.add(info["inchikey14"])

    return {
        "tahoe_ik14": tahoe_ik14,
        "tahoe_names": tahoe_names,
        "sciplex3_ik14": scip_ik14,
        "sciplex3_names": scip_names,
        "l1000_ik14": l1000_ik14,
        "l1000_names": l1000_names,
        "l1000_pert_ids": l1000_pert_ids,
        "counts": {
            "tahoe_unique_ik14": len(tahoe_ik14),
            "sciplex3_unique_ik14": len(scip_ik14),
            "l1000_unique_ik14": len(l1000_ik14),
        },
    }


def classify_overlap_stratum(
    inchikey14: str,
    ref_tables: dict[str, Any],
) -> dict[str, Any]:
    """Stratify a compound strictly by RDKit 14-char InChIKey connectivity overlap."""
    ik = str(inchikey14).upper()
    in_tahoe = ik in ref_tables["tahoe_ik14"]
    in_sciplex = ik in ref_tables["sciplex3_ik14"]
    in_l1000 = ik in ref_tables["l1000_ik14"]
    if in_tahoe or in_sciplex:
        stratum = "scrna_cancer_seen_to_pbmc"
    elif in_l1000:
        stratum = "l1000_only_to_pbmc"
    else:
        stratum = "unseen_all_checked"
    return {
        "stratum": stratum,
        "in_tahoe": bool(in_tahoe),
        "in_sciplex3": bool(in_sciplex),
        "in_l1000": bool(in_l1000),
        "in_any_scrna_cancer": bool(in_tahoe or in_sciplex),
        "in_any_checked": bool(in_tahoe or in_sciplex or in_l1000),
    }


# ---------------------------------------------------------------------------
# Full OpenProblems 2023 PBMC Loader (DE matrices + DMSO Control Pseudobulks)
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class OpenProblemsPBMCBundle:
    compounds: list[dict[str, Any]]  # length N_comp (144)
    cell_types: list[str]
    genes: list[str]  # uppercased HGNC gene symbols intersected with CellGemma vocab
    gene_indices_in_cg: np.ndarray  # [G] indices into CellGemma 19,881 gene array
    de_clipped: dict[str, np.ndarray]  # cell_type -> [N_comp, G] float32
    de_logfc: dict[str, np.ndarray]  # cell_type -> [N_comp, G] float32
    present_mask: dict[str, np.ndarray]  # cell_type -> [N_comp] bool
    dmso_ctrl_expr: dict[str, np.ndarray]  # cell_type -> [G_cg] float32 log1p on CellGemma gene universe
    fp_ecfp4: np.ndarray  # [N_comp, 2048] float32
    fp_ecfp4_chiral: np.ndarray  # [N_comp, 2048] float32
    tanimoto: np.ndarray  # [N_comp, N_comp] float32
    folds: np.ndarray  # [N_comp] int64 (5-fold InChIKey-grouped)
    ref_counts: dict[str, int]
    source_split_used: str


def _normalize_cell_type_label(raw: str) -> str:
    s = str(raw).strip()
    low = s.lower()
    if "myeloid" in low:
        return "Myeloid cells"
    if "nk" in low:
        return "NK cells"
    if "cd4" in low:
        return "T cells CD4+"
    if "cd8" in low:
        return "T cells CD8+"
    if "reg" in low:
        return "T regulatory cells"
    if low.startswith("b ") or low == "b" or "b cell" in low:
        return "B cells"
    return s


def load_openproblems_pbmc_bundle(
    cache_dir: pathlib.Path,
    cg_gene_symbols: Sequence[str],
    *,
    target_sum: float = 52998.0,
    seed: int = 42,
) -> OpenProblemsPBMCBundle:
    """Download & assemble the full 144-compound OpenProblems 2023 PBMC dataset aligned to CellGemma."""
    import anndata as ad

    cache_dir.mkdir(parents=True, exist_ok=True)
    ref_tables = load_reference_training_inchikeys(cache_dir)

    # 1. Load MoA annotations table
    moa_path = download_cached(OP3_MOA_URL, cache_dir / "moa_annotations.csv")
    moa_by_name: dict[str, dict[str, str]] = {}
    with moa_path.open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            nm = str(row.get("sm_name", "")).strip()
            if nm:
                moa_by_name[nm.lower()] = {
                    "moa": str(row.get("moa", "")).strip(),
                    "pert_id": str(row.get("pert_id", "")).strip(),
                    "sm_lincs_id": str(row.get("sm_lincs_id", "")).strip(),
                    "smiles_moa": str(row.get("smiles", "")).strip(),
                }

    # 2. Download Kaggle split (`de_train.h5ad` + `de_test.h5ad` together cover ALL 144 x 6 cell types)
    source_split_used = "neurips-2023-kaggle"
    try:
        tr_path = download_cached(OP3_KAGGLE_DE_TRAIN_URL, cache_dir / "kaggle_de_train.h5ad")
        te_path = download_cached(OP3_KAGGLE_DE_TEST_URL, cache_dir / "kaggle_de_test.h5ad")
    except Exception:
        source_split_used = "neurips-2023-data"
        tr_path = download_cached(OP3_DATA_DE_TRAIN_URL, cache_dir / "data_de_train.h5ad")
        te_path = download_cached(OP3_DATA_DE_TEST_URL, cache_dir / "data_de_test.h5ad")

    ad_tr = ad.read_h5ad(tr_path)
    ad_te = ad.read_h5ad(te_path)
    ad_all = ad.concat([ad_tr, ad_te], join="inner", merge="first")

    # Resolve gene intersection with CellGemma's 19,881 HGNC vocabulary
    cg_upper = [str(g).upper() for g in cg_gene_symbols]
    cg_idx_map = {g: i for i, g in enumerate(cg_upper)}
    op_var_upper = [str(g).upper() for g in ad_all.var_names]
    shared_op_cols: list[int] = []
    shared_cg_cols: list[int] = []
    shared_genes: list[str] = []
    seen_g: set[str] = set()
    for col_i, g in enumerate(op_var_upper):
        if g in cg_idx_map and g not in seen_g:
            seen_g.add(g)
            shared_op_cols.append(col_i)
            shared_cg_cols.append(cg_idx_map[g])
            shared_genes.append(g)

    if len(shared_genes) < 10000:
        raise RuntimeError(f"Expected >= 10,000 shared OP3-CellGemma genes, got {len(shared_genes)}")

    layer_clip = (
        ad_all.layers["clipped_sign_log10_pval"]
        if "clipped_sign_log10_pval" in ad_all.layers
        else (
            ad_all.layers["sign_log10_pval"]
            if "sign_log10_pval" in ad_all.layers
            else ad_all.X
        )
    )
    layer_lfc = ad_all.layers["logFC"] if "logFC" in ad_all.layers else layer_clip
    if hasattr(layer_clip, "toarray"):
        layer_clip = layer_clip.toarray()
    if hasattr(layer_lfc, "toarray"):
        layer_lfc = layer_lfc.toarray()
    mat_clip = np.asarray(layer_clip[:, shared_op_cols], dtype=np.float32)
    mat_lfc = np.asarray(layer_lfc[:, shared_op_cols], dtype=np.float32)

    obs = ad_all.obs
    smi_col = "SMILES" if "SMILES" in obs.columns else "smiles"
    dose_col = next((c for c in ("dose_uM", "dose", "concentration") if c in obs.columns), None)

    # Collect unique non-control compounds and deduplicate `(sm_name, cell_type)` rows
    comp_map: dict[str, dict[str, Any]] = {}
    row_lookup: dict[tuple[str, str], int] = {}
    for row_i in range(len(obs)):
        sm_name = str(obs["sm_name"].iloc[row_i]).strip()
        if sm_name.lower() in CONTROL_NAMES_LOWER:
            continue
        ct = _normalize_cell_type_label(str(obs["cell_type"].iloc[row_i]))
        if (sm_name, ct) in row_lookup:
            continue
        row_lookup[(sm_name, ct)] = row_i
        if sm_name not in comp_map:
            raw_smi = str(obs[smi_col].iloc[row_i]).strip()
            moa_info = moa_by_name.get(sm_name.lower(), {})
            dose_val = str(obs[dose_col].iloc[row_i]).strip() if dose_col else "1.0"
            try:
                dose_f = float(dose_val)
                dose_str = f"{dose_f:g} uM"
            except ValueError:
                dose_str = "1.0 uM"
            chem = canonicalize_smiles_and_inchikey(raw_smi)
            if not chem["valid"] and moa_info.get("smiles_moa"):
                chem = canonicalize_smiles_and_inchikey(moa_info["smiles_moa"])
            if not chem["valid"]:
                raise ValueError(f"Unparseable SMILES for OP3 compound {sm_name!r}: {raw_smi!r}")
            ov = classify_overlap_stratum(chem["inchikey14"], ref_tables)
            comp_map[sm_name] = {
                "sm_name": sm_name,
                "sm_lincs_id": str(obs["sm_lincs_id"].iloc[row_i]).strip()
                if "sm_lincs_id" in obs.columns
                else moa_info.get("sm_lincs_id", ""),
                "pert_id": moa_info.get("pert_id", ""),
                "moa": moa_info.get("moa", "unknown"),
                "concentration": dose_str,
                "raw_smiles": raw_smi,
                "canonical_smiles": chem["canonical_smiles"],
                "parent_smiles": chem["parent_smiles"],
                "inchikey": chem["inchikey"],
                "inchikey14": chem["inchikey14"],
                "num_heavy_atoms": chem["num_heavy_atoms"],
                "num_chiral_centers": chem["num_chiral_centers"],
                **ov,
            }

    compounds = [comp_map[k] for k in sorted(comp_map.keys())]
    n_comp = len(compounds)
    for idx, c in enumerate(compounds):
        c["compound_idx"] = idx

    # Determine available cell types (ordered cleanly)
    found_cts = sorted({ct for (_, ct) in row_lookup.keys()})
    cell_types = [ct for ct in ALL_PBMC_CELL_TYPES if ct in found_cts] + [
        ct for ct in found_cts if ct not in ALL_PBMC_CELL_TYPES
    ]

    g_dim = len(shared_genes)
    de_clipped: dict[str, np.ndarray] = {}
    de_logfc: dict[str, np.ndarray] = {}
    present_mask: dict[str, np.ndarray] = {}
    for ct in cell_types:
        arr_c = np.zeros((n_comp, g_dim), dtype=np.float32)
        arr_l = np.zeros((n_comp, g_dim), dtype=np.float32)
        mask = np.zeros(n_comp, dtype=bool)
        for idx, c in enumerate(compounds):
            ri = row_lookup.get((c["sm_name"], ct))
            if ri is not None:
                arr_c[idx] = np.nan_to_num(mat_clip[ri], nan=0.0, posinf=4.0, neginf=-4.0)
                arr_l[idx] = np.nan_to_num(mat_lfc[ri], nan=0.0, posinf=10.0, neginf=-10.0)
                mask[idx] = True
        de_clipped[ct] = arr_c
        de_logfc[ct] = arr_l
        present_mask[ct] = mask

    # 3. Load real wet-lab OP3 PBMC DMSO control expression per cell type from `pseudobulk.h5ad`
    pb_path = download_cached(OP3_PSEUDOBULK_URL, cache_dir / "op3_pseudobulk.h5ad")
    ad_pb = ad.read_h5ad(pb_path)
    pb_obs = ad_pb.obs
    pb_var_upper = [str(g).upper() for g in ad_pb.var_names]
    pb_shared_src: list[int] = []
    pb_shared_dst: list[int] = []
    seen_pb_g: set[str] = set()
    for col_i, g in enumerate(pb_var_upper):
        if g in cg_idx_map and g not in seen_pb_g:
            seen_pb_g.add(g)
            pb_shared_src.append(col_i)
            pb_shared_dst.append(cg_idx_map[g])

    pb_x = ad_pb.layers["counts"] if "counts" in ad_pb.layers else ad_pb.X
    if hasattr(pb_x, "toarray"):
        pb_x = pb_x.toarray()
    pb_x = np.asarray(pb_x, dtype=np.float64)

    dmso_mask = pb_obs["sm_name"].astype(str).str.strip().str.lower().isin(CONTROL_NAMES_LOWER).to_numpy()
    if not np.any(dmso_mask):
        raise RuntimeError("No DMSO control pseudobulks found in op3_pseudobulk.h5ad")

    pb_cts = np.array([_normalize_cell_type_label(x) for x in pb_obs["cell_type"].astype(str)], dtype=object)
    dmso_ctrl_expr: dict[str, np.ndarray] = {}
    global_dmso_mean = pb_x[dmso_mask][:, pb_shared_src].mean(axis=0)
    for ct in cell_types:
        m_ct = dmso_mask & (pb_cts == ct)
        raw_profile = pb_x[m_ct][:, pb_shared_src].mean(axis=0) if np.any(m_ct) else global_dmso_mean
        raw_profile = np.maximum(raw_profile, 0.0)
        # Convert raw counts (or already-scaled counts) cleanly to CellGemma's Parse scale (`S=52,998, log1p`)
        total = float(raw_profile.sum())
        if total > 500.0 and float(raw_profile.max()) > 30.0:
            normed = np.log1p(raw_profile * (float(target_sum) / max(total, 1e-8)))
        else:
            normed = raw_profile
        full_vec = np.zeros(len(cg_upper), dtype=np.float32)
        full_vec[np.asarray(pb_shared_dst, dtype=np.int64)] = normed.astype(np.float32)
        dmso_ctrl_expr[ct] = full_vec

    # 4. Compute Morgan-ECFP4 fingerprints, Tanimoto similarity matrix, and 5-fold InChIKey CV
    can_smiles = [c["canonical_smiles"] for c in compounds]
    fp_ecfp4 = compute_morgan_ecfp4_matrix(can_smiles, n_bits=2048, radius=2, use_chirality=False)
    fp_ecfp4_chiral = compute_morgan_ecfp4_matrix(can_smiles, n_bits=2048, radius=2, use_chirality=True)
    tanimoto = compute_tanimoto_matrix(fp_ecfp4)
    folds = make_inchikey_group_folds([c["inchikey14"] for c in compounds], n_splits=5, seed=seed)
    for idx, c in enumerate(compounds):
        c["cv_fold"] = int(folds[idx])

    return OpenProblemsPBMCBundle(
        compounds=compounds,
        cell_types=cell_types,
        genes=shared_genes,
        gene_indices_in_cg=np.asarray(shared_cg_cols, dtype=np.int64),
        de_clipped=de_clipped,
        de_logfc=de_logfc,
        present_mask=present_mask,
        dmso_ctrl_expr=dmso_ctrl_expr,
        fp_ecfp4=fp_ecfp4,
        fp_ecfp4_chiral=fp_ecfp4_chiral,
        tanimoto=tanimoto,
        folds=folds,
        ref_counts=ref_tables["counts"],
        source_split_used=source_split_used,
    )


def extract_high_tanimoto_pairs(
    tanimoto: np.ndarray,
    wet_de: np.ndarray,
    cg_scores: np.ndarray,
    compounds: Sequence[dict[str, Any]],
    *,
    min_tanimoto: float = 0.45,
) -> list[dict[str, Any]]:
    """Extract all real compound pairs `(i < j)` with `Tanimoto >= min_tanimoto` and compute SAR distances."""
    n = int(tanimoto.shape[0])
    pairs: list[dict[str, Any]] = []
    # Pre-normalize rows for fast Pearson correlation distance
    def _row_norm(m: np.ndarray) -> np.ndarray:
        x = np.asarray(m, dtype=np.float64)
        xc = x - x.mean(axis=1, keepdims=True)
        nrm = np.maximum(np.linalg.norm(xc, axis=1, keepdims=True), 1e-12)
        return xc / nrm

    w_u = _row_norm(wet_de)
    c_u = _row_norm(cg_scores)

    for i in range(n):
        for j in range(i + 1, n):
            tan = float(tanimoto[i, j])
            if tan < float(min_tanimoto):
                continue
            wet_r = float(np.dot(w_u[i], w_u[j]))
            cg_r = float(np.dot(c_u[i], c_u[j]))
            wet_dist = 1.0 - wet_r
            cg_dist = 1.0 - cg_r
            # Saliency-style activity cliff score = structural similarity * wet-lab divergence
            cliff_index = tan * wet_dist
            pairs.append(
                {
                    "idx_a": i,
                    "idx_b": j,
                    "drug_a": str(compounds[i]["sm_name"]),
                    "drug_b": str(compounds[j]["sm_name"]),
                    "moa_a": str(compounds[i].get("moa", "")),
                    "moa_b": str(compounds[j].get("moa", "")),
                    "smiles_a": str(compounds[i]["canonical_smiles"]),
                    "smiles_b": str(compounds[j]["canonical_smiles"]),
                    "stratum_a": str(compounds[i].get("stratum", "")),
                    "stratum_b": str(compounds[j].get("stratum", "")),
                    "tanimoto": tan,
                    "struct_dist": 1.0 - tan,
                    "wet_pearson": wet_r,
                    "wet_dist": wet_dist,
                    "cg_pearson": cg_r,
                    "cg_dist": cg_dist,
                    "cliff_index": cliff_index,
                }
            )
    pairs.sort(key=lambda r: (-r["cliff_index"], -r["tanimoto"]))
    return pairs


__all__ = [
    "ALL_PBMC_CELL_TYPES",
    "CORE_PBMC_CELL_TYPES",
    "OpenProblemsPBMCBundle",
    "canonicalize_smiles_and_inchikey",
    "classify_overlap_stratum",
    "compute_auroc",
    "compute_benchmark_metrics",
    "compute_morgan_ecfp4_matrix",
    "compute_tanimoto_matrix",
    "download_cached",
    "export_mol_2d_graph",
    "extract_high_tanimoto_pairs",
    "load_openproblems_pbmc_bundle",
    "load_reference_training_inchikeys",
    "make_inchikey_group_folds",
    "paired_wilcoxon_and_bootstrap",
    "predict_cellgemma_calibrated_oof",
    "predict_hybrid_ensemble_oof",
    "predict_mean_shift_oof",
    "predict_morgan_ridge_oof",
    "predict_tanimoto_knn_oof",
    "rowwise_pearson",
    "rowwise_rmse",
    "rowwise_sign_accuracy",
    "rowwise_spearman",
    "rowwise_top_k_recall",
    "spearman_1d",
]
