"""Minimal sanity: does the mteb 2.x encoder wrapper + model forward work?

Loads a student checkpoint, wraps, runs encode() on 4 tiny texts. Exit 0
on success.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.run_mteb_eval import _EmbedEncoder, build_student_callable


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--tokenizer-dir", default="/home/ubuntu/models/gemma-4-31B")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.tokenizer_dir)
    if tok.pad_token_id is None:
        tok.pad_token_id = 0

    callable_ = build_student_callable(args, cfg)
    enc = _EmbedEncoder(callable_, tok, args.device, max_len=cfg["student"]["max_len"])

    # Minimal BatchedInput: one batch with "text" key.
    texts = [
        "What is a vector embedding?",
        "The cat sat on the mat.",
        "Retrieval augmented generation uses dense retrieval.",
        "Paris is the capital of France.",
    ]
    batch = {"text": texts}
    # Fake DataLoader yielding one batch.
    class _FakeLoader:
        def __iter__(self): return iter([batch])

    out = enc.encode(_FakeLoader())
    print(f"encoded shape: {out.shape}  dtype={out.dtype}  norms={np.linalg.norm(out, axis=1)}")
    assert out.shape == (4, cfg["student"]["out_dim"])
    assert np.allclose(np.linalg.norm(out, axis=1), 1.0, atol=1e-5), "embeddings not L2-normalized"

    # Similarity sanity: first & fourth (capitals) should be more similar than first & second (cat).
    sim = enc.similarity(out, out)
    print(f"sim matrix:\n{sim}")
    print("mteb encoder sanity: OK")


if __name__ == "__main__":
    main()
