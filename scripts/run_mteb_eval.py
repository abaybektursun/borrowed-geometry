"""MTEB evaluation adapter for Distill-Embed students.

Wraps an `EmbedStudent` checkpoint (or an A7 teacher) as a mteb-compatible
model via the SentenceTransformer-style `encode` API, then runs one of the
pre-registered task suites:

  --suite beir-core    → 5 retrieval tasks, ~20-30 min on GH200
  --suite mteb-small   → ~15 diverse tasks, ~1 h
  --suite mteb-en      → ~30 tasks, ~3 h (winner only)

Usage:
    python scripts/run_mteb_eval.py \
        --ckpt results/DistillEmbed_DS-PROC-MH_s42/42/student_step150000.pt \
        --config configs/DistillEmbed_DS-PROC-MH_s42.yaml \
        --suite mteb-small \
        --out results/DistillEmbed_DS-PROC-MH_s42/42/mteb_small_150k.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

# Ensure repo root on path.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.embed_student import EmbedStudent


BEIR_CORE = ["NFCorpus", "SciFact", "ArguAna", "FiQA2018", "QuoraRetrieval"]

MTEB_SMALL = [
    # Retrieval (BEIR subset)
    "NFCorpus", "SciFact", "ArguAna", "FiQA2018", "QuoraRetrieval", "SCIDOCS",
    # STS
    "STS12", "STS17", "STSBenchmark",
    # Classification
    "Banking77Classification", "EmotionClassification", "MTOPIntentClassification",
    # Clustering
    "TwentyNewsgroupsClustering",
    # Reranking
    "AskUbuntuDupQuestions",
    # Pair classification
    "SprintDuplicateQuestions",
]


class StudentMtebModel:
    """Thin wrapper: mteb expects a model with `.encode(sentences, **) -> ndarray`."""

    def __init__(self, student: EmbedStudent, tokenizer, device: str, max_len: int = 256):
        self.student = student.to(device).eval()
        self.tok = tokenizer
        self.device = device
        self.max_len = max_len

    @torch.no_grad()
    def encode(self, sentences: list[str], batch_size: int = 64, **kwargs) -> np.ndarray:
        out: list[np.ndarray] = []
        for i in range(0, len(sentences), batch_size):
            chunk = sentences[i : i + batch_size]
            tok = self.tok(
                chunk, padding=True, truncation=True,
                max_length=self.max_len, return_tensors="pt",
            )
            ids = tok["input_ids"].to(self.device)
            # Gemma SP tokenizer may not set attention_mask; derive from pad_token_id.
            if "attention_mask" in tok:
                mask = tok["attention_mask"].bool().to(self.device)
            else:
                pad_id = self.tok.pad_token_id or 0
                mask = (ids != pad_id)
            emb = self.student(ids, mask)
            # L2-normalise for cosine-based tasks (mteb default).
            emb = torch.nn.functional.normalize(emb, p=2, dim=-1)
            out.append(emb.float().cpu().numpy())
        return np.concatenate(out, axis=0)

    # Some mteb task types split queries/passages — both go through same encode.
    def encode_queries(self, queries, **kwargs):
        return self.encode(queries, **kwargs)

    def encode_corpus(self, corpus, **kwargs):
        if corpus and isinstance(corpus[0], dict):
            texts = [
                (d.get("title", "") + " " + d.get("text", "")).strip() or d.get("text", "")
                for d in corpus
            ]
        else:
            texts = corpus
        return self.encode(texts, **kwargs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="student_stepN.pt path")
    ap.add_argument("--config", required=True, help="training config yaml (for student spec)")
    ap.add_argument("--tokenizer-dir", default="/home/ubuntu/models/gemma-4-31B")
    ap.add_argument("--suite", choices=["beir-core", "mteb-small", "mteb-en"],
                    default="mteb-small")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch-size", type=int, default=64)
    args = ap.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    s_cfg = cfg["student"]

    print(f"building student from {args.ckpt}", flush=True)
    student = EmbedStudent(
        vocab_size=s_cfg["vocab_size"], bottleneck=s_cfg["bottleneck"],
        hidden_dim=s_cfg["hidden_dim"], n_layers=s_cfg["n_layers"],
        n_heads=s_cfg["n_heads"], mlp_dim=s_cfg["mlp_dim"],
        out_dim=s_cfg["out_dim"], max_len=s_cfg["max_len"],
    )
    state = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    student.load_state_dict(state)

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.tokenizer_dir)
    if tok.pad_token_id is None:
        tok.pad_token_id = 0  # Gemma uses 0 as pad

    model = StudentMtebModel(student, tok, args.device, max_len=s_cfg["max_len"])

    from mteb import MTEB
    if args.suite == "beir-core":
        task_names = BEIR_CORE
    elif args.suite == "mteb-small":
        task_names = MTEB_SMALL
    else:
        # Full MTEB-en via task_langs filter.
        task_names = None  # handled below

    t0 = time.time()
    if task_names is not None:
        evaluation = MTEB(tasks=task_names)
    else:
        evaluation = MTEB(task_langs=["en"])
    results = evaluation.run(
        model,
        output_folder=str(Path(args.out).parent / "mteb_raw"),
        batch_size=args.batch_size,
        verbosity=2,
    )

    # Flatten headline scores.
    flat: dict[str, dict] = {}
    scores: list[float] = []
    for task_name, res in results.items():
        # res is a dict keyed by subset/metric.
        main_score = None
        for k, v in (res.items() if isinstance(res, dict) else []):
            if isinstance(v, dict) and "main_score" in v:
                main_score = v["main_score"]
                break
            if k == "main_score":
                main_score = v
                break
        flat[task_name] = {"main_score": main_score, "raw": res}
        if main_score is not None:
            scores.append(main_score)

    summary = {
        "ckpt": args.ckpt,
        "suite": args.suite,
        "wall_s": time.time() - t0,
        "avg_main_score": (sum(scores) / len(scores)) if scores else None,
        "n_tasks": len(scores),
        "per_task": flat,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(summary, f, indent=2, default=str)
    print(
        f"MTEB suite={args.suite}  n_tasks={len(scores)}  "
        f"avg={summary['avg_main_score']:.4f}  wall={summary['wall_s']:.0f}s",
        flush=True,
    )
    print(f"wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
