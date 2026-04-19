"""Download + tokenize MS-MARCO (+ NQ) with pre-mined BM25 hard negatives.

Outputs `data/embed/train.pt` with lists of variable-length int64 tensors:
    {"queries":   List[Tensor[T_q]],
     "positives": List[Tensor[T_p]],
     "hard_negs": List[Tensor[K, T_n]]}      # K stored per row, padded to row max

Source datasets (tried in order, use first that loads):

  1. sentence-transformers/msmarco-bm25-retrieval-hard-negatives (pure BM25)
  2. sentence-transformers/msmarco-hard-negatives (ensemble mined)

Tokenizer: Gemma 4 SentencePiece (256k vocab). Max-len 256 per sequence.

On the first successful dataset load, iterate rows, tokenise query + one
positive + top-K hard negs, pad negs to row-local T_max, append to lists.

Fallback: if HF fetching fails, error out with a clear message. We DO NOT
silently fall back to weaker negs — the whole pre-reg hinges on "mined
hard negs", not "random negs".
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import torch
from tqdm import tqdm


CANDIDATE_DATASETS = [
    # (name, config, kind). Order = preference (BM25 first, then ensemble-mined).
    # kind == "ms-numbered" means columns are query, positive, negative_1..N.
    # kind == "qid-pos-neg" means columns are qid, pos (list), neg (list).
    ("sentence-transformers/msmarco-bm25", "triplet-50", "ms-numbered"),
    ("sentence-transformers/msmarco-hard-negatives", None, "qid-pos-neg"),
]


def load_source_dataset():
    from datasets import load_dataset
    last_err = None
    for name, cfg, kind in CANDIDATE_DATASETS:
        try:
            print(f"trying dataset: {name} cfg={cfg}", flush=True)
            if cfg is not None:
                ds = load_dataset(name, cfg, split="train")
            else:
                ds = load_dataset(name, split="train")
            print(f"  loaded: {len(ds)} rows, columns={ds.column_names[:10]}", flush=True)
            return ds, name, kind
        except Exception as e:
            print(f"  failed: {type(e).__name__}: {str(e)[:200]}", flush=True)
            last_err = e
    raise RuntimeError(f"all candidate datasets failed; last err: {last_err}")


def _extract_texts(row: dict, kind: str) -> tuple[str, str, list[str]]:
    """Return (query, positive_text, [neg_text, ...]) from a dataset row."""
    if kind == "ms-numbered":
        q = row["query"]
        p = row["positive"]
        negs: list[str] = []
        for k in row:
            if k.startswith("negative_"):
                v = row[k]
                if v:
                    negs.append(v)
        return q, p, negs

    if kind == "qid-pos-neg":
        q = row.get("query") or row.get("anchor")
        pos_field = row.get("pos") or row.get("positive")
        neg_field = row.get("neg") or row.get("negative")
        if q is None or pos_field is None or neg_field is None:
            raise KeyError(f"missing expected cols; keys={list(row.keys())}")
        if isinstance(pos_field, list):
            pos_text = pos_field[0] if isinstance(pos_field[0], str) else (
                pos_field[0].get("text") or pos_field[0].get("passage")
            )
        else:
            pos_text = pos_field
        neg_texts: list[str] = []
        for n in neg_field:
            if isinstance(n, str):
                neg_texts.append(n)
            elif isinstance(n, dict):
                t = n.get("text") or n.get("passage")
                if t:
                    neg_texts.append(t)
        return q, pos_text, neg_texts

    raise ValueError(f"unknown row kind: {kind}")


def tokenize_row(tokenizer, text: str, max_len: int) -> torch.Tensor:
    ids = tokenizer(text, max_length=max_len, truncation=True, add_special_tokens=True)["input_ids"]
    return torch.tensor(ids, dtype=torch.long)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/embed/train.pt")
    ap.add_argument("--tokenizer-dir", default="/home/ubuntu/models/gemma-4-31B")
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--k-hard-negs", type=int, default=8,
                    help="hard negs stored per row (train samples 4 out of these)")
    ap.add_argument("--max-rows", type=int, default=0, help="0 = all rows")
    args = ap.parse_args()

    from transformers import AutoTokenizer

    print(f"loading tokenizer from {args.tokenizer_dir}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_dir)
    print(f"  vocab_size={tokenizer.vocab_size}  pad={tokenizer.pad_token_id}", flush=True)

    ds, ds_name, ds_kind = load_source_dataset()
    if args.max_rows > 0:
        ds = ds.select(range(min(args.max_rows, len(ds))))
        print(f"  truncated to {len(ds)} rows", flush=True)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    queries, positives, hard_negs = [], [], []
    skipped = 0
    t0 = time.time()
    for i, row in enumerate(tqdm(ds, desc="tokenize")):
        try:
            q_text, p_text, n_texts = _extract_texts(row, ds_kind)
        except (KeyError, ValueError) as e:
            skipped += 1
            if skipped < 5:
                print(f"  skip row {i}: {e}", flush=True)
            continue

        if len(n_texts) < args.k_hard_negs:
            skipped += 1
            continue

        q_ids = tokenize_row(tokenizer, q_text, args.max_len)
        p_ids = tokenize_row(tokenizer, p_text, args.max_len)
        n_ids_list = [
            tokenize_row(tokenizer, t, args.max_len) for t in n_texts[: args.k_hard_negs]
        ]

        # Pad to row-local T_max.
        T_max = max(n.shape[0] for n in n_ids_list)
        n_block = torch.zeros(args.k_hard_negs, T_max, dtype=torch.long)
        for j, n in enumerate(n_ids_list):
            n_block[j, : n.shape[0]] = n

        queries.append(q_ids)
        positives.append(p_ids)
        hard_negs.append(n_block)

    dt = time.time() - t0
    print(
        f"done: kept={len(queries):,}  skipped={skipped:,}  elapsed={dt:.0f}s  "
        f"src={ds_name}", flush=True,
    )

    blob = {
        "queries": queries,
        "positives": positives,
        "hard_negs": hard_negs,
        "meta": {"source": ds_name, "max_len": args.max_len,
                 "k_hard_negs": args.k_hard_negs,
                 "tokenizer_dir": args.tokenizer_dir},
    }
    torch.save(blob, out_path)
    print(f"wrote {out_path}  ({out_path.stat().st_size / 1e6:.1f} MB)", flush=True)


if __name__ == "__main__":
    main()
