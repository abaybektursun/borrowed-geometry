"""Download + tokenize MS-MARCO (+ NQ) with pre-mined BM25 hard negatives.

Outputs `data/embed/train.pt` as a flat-tensor blob (fast load/save even at
500k rows, unlike list-of-tensors which chokes pickle):

    {"q_flat":  Tensor[sum_q_tokens]     int32,
     "q_off":   Tensor[N+1]              int64,
     "p_flat":  Tensor[sum_p_tokens]     int32,
     "p_off":   Tensor[N+1]              int64,
     "n_flat":  Tensor[sum_n_tokens]     int32,
     "n_off":   Tensor[N*K+1]            int64,
     "K":       int,
     "meta":    dict}

Source (tried in order):
  1. sentence-transformers/msmarco-bm25 (config triplet-50, BM25 hard negs)
  2. sentence-transformers/msmarco-hard-negatives (ensemble mined, fallback)

Tokenizer: Gemma 4 SentencePiece (262k vocab).

After prep, re-load via EmbedDataset(path) which slices flat tensors per item.
"""
from __future__ import annotations

import argparse
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm


CANDIDATE_DATASETS = [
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/embed/train.pt")
    ap.add_argument("--tokenizer-dir", default="/home/ubuntu/models/gemma-4-31B")
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--k-hard-negs", type=int, default=8)
    ap.add_argument("--max-rows", type=int, default=0)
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

    # Accumulate into flat int32 arrays + offset arrays as we go.
    q_flat: list[np.ndarray] = []
    q_lens: list[int] = []
    p_flat: list[np.ndarray] = []
    p_lens: list[int] = []
    n_flat: list[np.ndarray] = []
    n_lens: list[int] = []  # flat list, K entries per row
    K = args.k_hard_negs
    skipped = 0
    t0 = time.time()

    def tok_np(text: str) -> np.ndarray:
        return np.asarray(
            tokenizer(text, max_length=args.max_len, truncation=True,
                      add_special_tokens=True)["input_ids"],
            dtype=np.int32,
        )

    for i, row in enumerate(tqdm(ds, desc="tokenize")):
        try:
            q_text, p_text, n_texts = _extract_texts(row, ds_kind)
        except (KeyError, ValueError) as e:
            skipped += 1
            if skipped < 5:
                print(f"  skip row {i}: {e}", flush=True)
            continue
        if len(n_texts) < K:
            skipped += 1
            continue

        q_ids = tok_np(q_text)
        p_ids = tok_np(p_text)
        neg_tokens = [tok_np(t) for t in n_texts[:K]]

        q_flat.append(q_ids); q_lens.append(q_ids.size)
        p_flat.append(p_ids); p_lens.append(p_ids.size)
        for nt in neg_tokens:
            n_flat.append(nt); n_lens.append(nt.size)

    N = len(q_lens)
    dt = time.time() - t0
    print(
        f"done tokenize: kept={N:,}  skipped={skipped:,}  elapsed={dt:.0f}s  "
        f"src={ds_name}", flush=True,
    )
    if N == 0:
        raise RuntimeError("no rows kept")

    t0 = time.time()
    # Concatenate + build offsets.
    q_tok = np.concatenate(q_flat)
    q_off = np.concatenate([[0], np.cumsum(q_lens)]).astype(np.int64)
    p_tok = np.concatenate(p_flat)
    p_off = np.concatenate([[0], np.cumsum(p_lens)]).astype(np.int64)
    n_tok = np.concatenate(n_flat)
    n_off = np.concatenate([[0], np.cumsum(n_lens)]).astype(np.int64)
    print(
        f"concat wall={time.time() - t0:.1f}s  "
        f"sizes: q={q_tok.size/1e6:.1f}M p={p_tok.size/1e6:.1f}M n={n_tok.size/1e6:.1f}M",
        flush=True,
    )

    blob = {
        "q_flat": torch.from_numpy(q_tok),
        "q_off": torch.from_numpy(q_off),
        "p_flat": torch.from_numpy(p_tok),
        "p_off": torch.from_numpy(p_off),
        "n_flat": torch.from_numpy(n_tok),
        "n_off": torch.from_numpy(n_off),
        "K": int(K),
        "N": int(N),
        "meta": {"source": ds_name, "max_len": args.max_len,
                 "tokenizer_dir": args.tokenizer_dir},
    }

    t0 = time.time()
    # torch.save handles the big flat tensors in one write — seconds, not minutes.
    torch.save(blob, out_path)
    size_mb = out_path.stat().st_size / 1e6
    print(f"wrote {out_path}  ({size_mb:.1f} MB)  save wall={time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
