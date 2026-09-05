"""Contrastive retrieval data loader.

Reads the flat-tensor blob produced by scripts/prepare_embed_data.py:

    {"q_flat": Tensor[sum_q_tokens]   int32,
     "q_off":  Tensor[N+1]            int64,
     "p_flat": Tensor[sum_p_tokens]   int32,
     "p_off":  Tensor[N+1]            int64,
     "n_flat": Tensor[sum_n_tokens]   int32,
     "n_off":  Tensor[N*K+1]          int64,
     "K":      int,  "N": int, ...}

Per-item lookup is O(1) tensor slicing. Negatives are rotated over epochs
per-idx to see all K_stored eventually.
"""
from __future__ import annotations

import torch
from torch import Tensor
from torch.utils.data import Dataset


class EmbedDataset(Dataset):
    def __init__(
        self, path: str, hard_negs_per_query: int = 4, max_len: int | None = None,
    ):
        """Load flat-concat blob.

        If ``max_len`` is given, each sequence is truncated to that length at
        fetch-time. Use this when the trainer's student max_len is smaller
        than the tokenisation-time max_len.
        """
        blob = torch.load(path, weights_only=False)
        self.q_flat: Tensor = blob["q_flat"]
        self.q_off: Tensor = blob["q_off"]
        self.p_flat: Tensor = blob["p_flat"]
        self.p_off: Tensor = blob["p_off"]
        self.n_flat: Tensor = blob["n_flat"]
        self.n_off: Tensor = blob["n_off"]
        self.K_stored = int(blob["K"])
        self.N = int(blob["N"])
        self.K = hard_negs_per_query
        self.max_len = max_len
        assert self.K <= self.K_stored, f"asked {self.K} but stored {self.K_stored}"

    def __len__(self) -> int:
        return self.N

    def _slice(self, flat: Tensor, off: Tensor, idx: int) -> Tensor:
        lo = int(off[idx]); hi = int(off[idx + 1])
        if self.max_len is not None and hi - lo > self.max_len:
            hi = lo + self.max_len
        return flat[lo:hi].to(torch.long)

    def __getitem__(self, idx: int) -> dict:
        q = self._slice(self.q_flat, self.q_off, idx)
        p = self._slice(self.p_flat, self.p_off, idx)

        # Pick K out of K_stored for this row. Rotate by idx to amortise use.
        K_s, K = self.K_stored, self.K
        start = (idx * K) % K_s
        picks = [(start + j) % K_s for j in range(K)]
        # Row's hard negs live at indices [idx*K_s, idx*K_s + K_s).
        base = idx * K_s
        negs = [
            self._slice(self.n_flat, self.n_off, base + pk)
            for pk in picks
        ]
        # Pad within-item to local T_max → [K, T].
        T_max = max(n.shape[0] for n in negs)
        n_block = torch.zeros(K, T_max, dtype=torch.long)
        for j, n in enumerate(negs):
            n_block[j, : n.shape[0]] = n
        return {"q": q, "p": p, "n": n_block}


def _pad_batch(seqs: list[Tensor], pad_id: int = 0) -> tuple[Tensor, Tensor]:
    B = len(seqs)
    T_max = max(s.shape[0] for s in seqs)
    out = torch.full((B, T_max), pad_id, dtype=torch.long)
    mask = torch.zeros(B, T_max, dtype=torch.bool)
    for i, s in enumerate(seqs):
        T = s.shape[0]
        out[i, :T] = s
        mask[i, :T] = True
    return out, mask


def collate_embed(batch: list[dict], pad_id: int = 0) -> dict:
    """[{q, p, n:[K,T]}] → {q_ids, q_mask, p_ids, p_mask, n_ids, n_mask}."""
    qs = [b["q"] for b in batch]
    ps = [b["p"] for b in batch]
    K = batch[0]["n"].shape[0]
    ns_flat: list[Tensor] = []
    for b in batch:
        for j in range(K):
            # Strip trailing zero-pad within the item (stored to local T_max).
            seq = b["n"][j]
            valid = seq.ne(pad_id)
            last = int(valid.nonzero().max().item()) + 1 if valid.any() else 1
            ns_flat.append(seq[:last])

    q_ids, q_mask = _pad_batch(qs, pad_id)
    p_ids, p_mask = _pad_batch(ps, pad_id)
    n_ids, n_mask = _pad_batch(ns_flat, pad_id)
    return {
        "q_ids": q_ids, "q_mask": q_mask,
        "p_ids": p_ids, "p_mask": p_mask,
        "n_ids": n_ids, "n_mask": n_mask,
    }


if __name__ == "__main__":
    # Sanity with tiny synthetic data (flat format).
    torch.manual_seed(0)
    N, K = 8, 4
    q_parts = [torch.randint(1, 100, (int(5 + i),), dtype=torch.int32) for i in range(N)]
    p_parts = [torch.randint(1, 100, (int(10 + i),), dtype=torch.int32) for i in range(N)]
    n_parts = []
    for _ in range(N * K):
        n_parts.append(torch.randint(1, 100, (int(8 + torch.randint(0, 6, (1,)).item()),), dtype=torch.int32))

    def mk_flat_off(parts):
        lens = [p.shape[0] for p in parts]
        flat = torch.cat(parts)
        off = torch.tensor([0] + list(torch.cumsum(torch.tensor(lens), dim=0)), dtype=torch.int64)
        return flat, off

    q_flat, q_off = mk_flat_off(q_parts)
    p_flat, p_off = mk_flat_off(p_parts)
    n_flat, n_off = mk_flat_off(n_parts)

    blob = {"q_flat": q_flat, "q_off": q_off,
            "p_flat": p_flat, "p_off": p_off,
            "n_flat": n_flat, "n_off": n_off,
            "K": K, "N": N}
    tmp = "/tmp/_embed_flat_smoke.pt"
    torch.save(blob, tmp)

    ds = EmbedDataset(tmp, hard_negs_per_query=2)
    print(f"dataset size: {len(ds)}")
    items = [ds[i] for i in range(3)]
    for it in items:
        print(f"  q={it['q'].shape}  p={it['p'].shape}  n={it['n'].shape}")
    batch = collate_embed(items)
    for k, v in batch.items():
        print(f"  {k}: {tuple(v.shape)}  dtype={v.dtype}")
    assert batch["q_ids"].shape[0] == 3
    assert batch["n_ids"].shape[0] == 3 * 2
    print("collate OK")
