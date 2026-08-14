"""M-6 — the rate-of-change checkpoint format (queue item 6).

The format follows from two measured facts, and its whole value is that it prices itself against
them rather than against intuition:

  * a global rank-32 basis captures a large share of each layer's q_proj sink, and a UNION-k basis
    captures more at a few percent overhead — so the STABLE BLOCK can be shipped ONCE per family;
  * r=8 highway coefficients already carry most of a fine-tune's task recovery — so what a
    fine-tune actually has to ship is a small MOTION FILE, not a full delta.

Three parts:
    stable block   U_union, shipped once per family, priced by the leak law
    vault          the exact action of the base weights on the stable block (darwin_ceq.vault_split)
    motion file    per-fine-tune coefficients of ΔW in the highway basis, at rank r

Every quantization/vault primitive is DARWIN's `darwin_ceq`, reused unforked — this module is the
container format, the round-trip gates, and the byte accounting.

THE ROUND-TRIP GATES ARE THE POINT. A compression format that is never checked against the tensor
it claims to reconstruct is a story about bytes. `roundtrip` returns the reconstruction error and
`assert_roundtrip` refuses a tolerance that was chosen after seeing it.

FAIL LOUD: no try/except, no synthetic fallback.
"""
from __future__ import annotations

from infra.pg import darwin_ceq as CEQ    # REUSED verbatim (§11 reuse ledger)


def union_stable_block(bases, tol: float = 1e-8):
    """The per-family stable block: an orthonormal basis of the UNION of the per-layer cores.

    Reuses darwin_ceq.union_basis so the block in the format is the same object the CEQ arms
    measured, not a re-derivation that might differ in rank or ordering.
    """
    U = CEQ.union_basis(bases, tol=tol)
    assert U.ndim == 2 and U.shape[1] >= 1, f"degenerate union block {U.shape}"
    return U


def encode(W_base, W_ft, U_block, r: int, *, bits: int = 4) -> dict:
    """One fine-tune, encoded.

    Returns the three parts plus the numbers a reader needs to price them. The BASE side (vault +
    quantized bulk) is family-level and identical across fine-tunes; it is returned here so a
    single-fine-tune round trip is self-contained, and `bytes_breakdown` charges it once.
    """
    import numpy as np
    Wb = np.asarray(W_base, dtype=np.float64)
    Wf = np.asarray(W_ft, dtype=np.float64)
    U = np.asarray(U_block, dtype=np.float64)
    assert Wb.shape == Wf.shape, f"shape mismatch {Wb.shape} vs {Wf.shape}"
    assert U.shape[0] == Wb.shape[1], f"block ambient {U.shape[0]} != input dim {Wb.shape[1]}"
    assert 1 <= r <= Wb.shape[1], f"motion rank {r} out of range"

    A_vault, Q_bulk = CEQ.vault_split(Wb, U)
    D = Wf - Wb
    # Motion file: rank-r truncated SVD of the delta. The highway basis is DATA-DERIVED per
    # fine-tune rather than fixed, because the delta's own leading directions ARE what "highway
    # motion" names; a fixed basis would price a different object.
    Um, s, Vt = np.linalg.svd(D, full_matrices=False)
    motion = {"U": Um[:, :r] * s[:r], "Vt": Vt[:r], "r": int(r)}
    return {"stable_block": U, "vault": A_vault, "bulk": Q_bulk, "motion": motion,
            "bits": int(bits), "shape": tuple(Wb.shape),
            "delta_energy_captured": float((s[:r] ** 2).sum() / (s ** 2).sum())}


def decode(enc: dict):
    """Reconstruct W_ft from the encoded parts: (vault ⊕ quantized bulk) + rank-r motion."""
    import numpy as np
    U = enc["stable_block"]
    base_hat = enc["vault"] @ U.T + enc["bulk"]
    return base_hat + enc["motion"]["U"] @ enc["motion"]["Vt"]


def roundtrip(W_base, W_ft, U_block, r: int, *, bits: int = 4) -> dict:
    """Encode → decode → error, with the two error sources separated.

    Separating them matters: the BASE error is the format's quantization of the frozen backbone and
    is paid once per family, while the DELTA error is the rank-r truncation and is paid per
    fine-tune. A single blended number would let a bad truncation hide behind a good vault.
    """
    import numpy as np
    enc = encode(W_base, W_ft, U_block, r, bits=bits)
    W_hat = decode(enc)
    Wf = np.asarray(W_ft, dtype=np.float64)
    Wb = np.asarray(W_base, dtype=np.float64)
    base_hat = enc["vault"] @ enc["stable_block"].T + enc["bulk"]
    return {"rel_error_total": float(np.linalg.norm(W_hat - Wf) / np.linalg.norm(Wf)),
            "rel_error_base": float(np.linalg.norm(base_hat - Wb) / np.linalg.norm(Wb)),
            "rel_error_delta": float(
                np.linalg.norm((W_hat - base_hat) - (Wf - Wb)) / np.linalg.norm(Wf - Wb)),
            "delta_energy_captured": enc["delta_energy_captured"],
            "core_action_error": CEQ.core_action_error(Wb, enc["stable_block"], enc["vault"],
                                                       enc["bulk"]),
            "r": int(r), "bits": int(bits)}


def assert_roundtrip(rt: dict, *, tol_total: float, tol_core: float):
    """The §4 round-trip equivalence gate. Tolerances are arguments, so they are set in the job's
    frozen config and appear in the artifact — never chosen after reading the error."""
    assert rt["rel_error_total"] <= tol_total, (
        f"round-trip relative error {rt['rel_error_total']:.4e} exceeds the frozen tolerance "
        f"{tol_total:.4e} — the format does not reconstruct what it claims to store")
    assert rt["core_action_error"] <= tol_core, (
        f"core action error {rt['core_action_error']:.4e} exceeds {tol_core:.4e} — the vault is "
        f"not exact on the stable block, which is the one property the block is for")
    return {"gate": "roundtrip", "passed": True, **rt}


def bytes_breakdown(*, m: int, n: int, k_block: int, r: int, n_finetunes: int,
                    bits: int = 4, n_matrices_sharing_block: int = 1) -> dict:
    """What the format costs, charged honestly: the family-level parts ONCE, the per-fine-tune
    motion file `n_finetunes` times.

    Per matrix the base side is DARWIN's `vault` scheme exactly (A = W_base U at fp16, the basis U
    at fp16, the dense bulk at `bits`) — reused rather than re-derived so the format's price and the
    CEQ arms' price are the same accounting.

    THE STABLE BLOCK IS THE ONE THING THIS FORMAT AMORTISES, and it is the format's whole claim, so
    it is charged explicitly: the basis costs n*k*16 bits and is divided by the number of matrices
    that share it. With `n_matrices_sharing_block=1` the format is charged the full basis per
    matrix, which is the conservative accounting and the default — a shared-cost claim has to be
    asked for, not assumed.

    The comparison incumbent (own-SVD delta compression) ships an fp16 backbone plus a rank-r SVD
    of every delta, priced with the same primitives.
    """
    assert n_matrices_sharing_block >= 1, "a block cannot be shared by fewer than one matrix"
    v = CEQ.storage_bits(m=m, n=n, k=k_block, scheme="vault", bits=bits)
    basis_bits = n * k_block * 16
    family_bits = v["total_bits"] - basis_bits + basis_bits / n_matrices_sharing_block
    motion_bits = (m * r + r * n) * 16          # fp16 factors, the house convention for deltas
    incumbent_base_bits = m * n * 16            # fp16 backbone, no vault, no quantization
    return {"family_bits": float(family_bits), "basis_bits": int(basis_bits),
            "vault_scheme_bits": float(v["total_bits"]),
            "motion_bits_per_ft": int(motion_bits),
            "total_bits": float(family_bits + n_finetunes * motion_bits),
            "incumbent_total_bits": float(incumbent_base_bits + n_finetunes * motion_bits),
            "bits_per_weight": float((family_bits + n_finetunes * motion_bits)
                                     / (m * n * max(n_finetunes, 1))),
            "n_finetunes": int(n_finetunes), "k_block": int(k_block), "r": int(r),
            "n_matrices_sharing_block": int(n_matrices_sharing_block)}


def capability_vs_bytes(rank_ladder, capability_by_rank: dict, *, m: int, n: int, k_block: int,
                        n_finetunes: int, bits: int = 4, n_matrices_sharing_block: int = 1) -> list:
    """The M-C3 deliverable curve: measured capability against shipped bytes, one row per rank.

    `capability_by_rank` is MEASURED (a task readout at each rank), never modelled here.
    """
    rows = []
    for r in rank_ladder:
        assert r in capability_by_rank, f"rank {r} has no measured capability"
        b = bytes_breakdown(m=m, n=n, k_block=k_block, r=int(r), n_finetunes=n_finetunes,
                            bits=bits, n_matrices_sharing_block=n_matrices_sharing_block)
        rows.append({"r": int(r), "capability": float(capability_by_rank[r]),
                     "total_bits": b["total_bits"],
                     "incumbent_total_bits": b["incumbent_total_bits"],
                     "bits_ratio": b["total_bits"] / b["incumbent_total_bits"]})
    return rows
