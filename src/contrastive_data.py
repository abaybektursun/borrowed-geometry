"""Contrastive retrieval data loader.

Training stream: (query, positive_passage, [K hard_negatives]) triples.

Files on disk (produced by scripts/prepare_embed_data.py):

    data/embed/train.pt  — dict with tokenised lists:
        {"queries":   List[LongTensor[T_q]],    # one per example
         "positives": List[LongTensor[T_p]],
         "hard_negs": List[LongTensor[K, T_n]]}

Training loop pulls items via ``EmbedDataset.__getitem__`` and a
pad-to-max-in-batch collate function.
"""
from __future__ import annotations

import torch
from torch import Tensor
from torch.utils.data import Dataset


class EmbedDataset(Dataset):
    """In-memory contrastive dataset (~500k examples fits easily)."""

    def __init__(self, path: str, hard_negs_per_query: int = 4):
        blob = torch.load(path, weights_only=False)
        self.queries: list[Tensor] = blob["queries"]
        self.positives: list[Tensor] = blob["positives"]
        self.hard_negs: list[Tensor] = blob["hard_negs"]  # each [K_stored, T]
        assert len(self.queries) == len(self.positives) == len(self.hard_negs), (
            f"length mismatch: q={len(self.queries)} p={len(self.positives)} "
            f"n={len(self.hard_negs)}"
        )
        self.K = hard_negs_per_query

    def __len__(self) -> int:
        return len(self.queries)

    def __getitem__(self, idx: int) -> dict:
        q = self.queries[idx]
        p = self.positives[idx]
        all_n = self.hard_negs[idx]  # [K_stored, T_n]
        # Sample K out of K_stored (drop-replace for determinism: idx-seeded).
        K_stored = all_n.shape[0]
        if K_stored >= self.K:
            # Rotate through by idx so every neg gets used across epochs.
            start = (idx * self.K) % K_stored
            picks = [(start + j) % K_stored for j in range(self.K)]
            n = all_n[picks]
        else:
            # Repeat with wrap.
            idxs = [j % K_stored for j in range(self.K)]
            n = all_n[idxs]
        return {"q": q, "p": p, "n": n}


def _pad_batch(seqs: list[Tensor], pad_id: int = 0) -> tuple[Tensor, Tensor]:
    """Pad list of [T_i] → ([B, T_max] long, [B, T_max] bool mask).

    Mask is True for valid tokens.
    """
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
    """Collate [{q, p, n:[K,T]}] → {q_ids, q_mask, p_ids, p_mask, n_ids, n_mask}.

    Shapes returned:
        q_ids  [B, T_q]        q_mask  [B, T_q]
        p_ids  [B, T_p]        p_mask  [B, T_p]
        n_ids  [B*K, T_n]      n_mask  [B*K, T_n]
    """
    qs = [b["q"] for b in batch]
    ps = [b["p"] for b in batch]
    # Flatten all hard negs; all use same padding length within the batch.
    K = batch[0]["n"].shape[0]
    ns_flat: list[Tensor] = []
    for b in batch:
        for j in range(K):
            ns_flat.append(b["n"][j])

    q_ids, q_mask = _pad_batch(qs, pad_id)
    p_ids, p_mask = _pad_batch(ps, pad_id)
    n_ids, n_mask = _pad_batch(ns_flat, pad_id)
    return {
        "q_ids": q_ids, "q_mask": q_mask,
        "p_ids": p_ids, "p_mask": p_mask,
        "n_ids": n_ids, "n_mask": n_mask,
    }


if __name__ == "__main__":
    # Sanity with tiny synthetic data.
    torch.manual_seed(0)
    queries = [torch.randint(0, 1000, (torch.randint(5, 20, (1,)).item(),)) for _ in range(8)]
    positives = [torch.randint(0, 1000, (torch.randint(20, 40, (1,)).item(),)) for _ in range(8)]
    hard_negs = [torch.randint(0, 1000, (6, torch.randint(20, 40, (1,)).item())) for _ in range(8)]
    blob = {"queries": queries, "positives": positives, "hard_negs": hard_negs}
    tmp = "/tmp/_embed_smoke.pt"
    torch.save(blob, tmp)

    ds = EmbedDataset(tmp, hard_negs_per_query=4)
    print(f"dataset size: {len(ds)}")
    items = [ds[i] for i in range(4)]
    for it in items:
        print(f"  q={it['q'].shape}  p={it['p'].shape}  n={it['n'].shape}")
    batch = collate_embed(items)
    for k, v in batch.items():
        print(f"  {k}: {tuple(v.shape)}  dtype={v.dtype}")
    assert batch["q_ids"].shape[0] == 4
    assert batch["n_ids"].shape[0] == 4 * 4
    print("collate OK")
