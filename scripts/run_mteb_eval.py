"""MTEB 2.x evaluation adapter for Distill-Embed students (and A7 teacher).

Wraps an `EmbedStudent` checkpoint (or an A7 teacher) as an `AbsEncoder`
subclass and runs one of the pre-registered task suites:

  --suite beir-core    → 5 retrieval tasks, ~20-30 min on GH200
  --suite mteb-small   → ~15 diverse tasks, ~1 h
  --suite mteb-en      → full MTEB-en benchmark, ~3 h (winner only)

Student mode:
    python scripts/run_mteb_eval.py \
        --mode student \
        --ckpt results/DistillEmbed_DS-PROC-MH_s42/42/student_step150000.pt \
        --config configs/DistillEmbed_DS-PROC-MH_s42.yaml \
        --suite mteb-small \
        --out results/DistillEmbed_DS-PROC-MH_s42/42/mteb_small_150k.json

Teacher mode (A7-Gemma, Gemma-at-inference baseline):
    python scripts/run_mteb_eval.py \
        --mode teacher \
        --ckpt results/DistillEmbed_A7-Gemma_s42/42/teacher_step150000.pt \
        --config configs/DistillEmbed_A7-Gemma_s42.yaml \
        --suite mteb-small \
        --out results/DistillEmbed_A7-Gemma_s42/42/mteb_small_150k.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch.nn.functional as F
from src.embed_student import EmbedStudent
from src.embed_trainer import EmbedTeacher


BEIR_CORE = ["NFCorpus", "SciFact", "ArguAna", "FiQA2018", "QuoraRetrieval"]

MTEB_SMALL = [
    # Retrieval (BEIR subset, cheaper tasks)
    "NFCorpus", "SciFact", "ArguAna", "FiQA2018",
    # STS
    "STS12", "STS17", "STSBenchmark",
    # Classification
    "Banking77Classification", "EmotionClassification",
    # Clustering
    "TwentyNewsgroupsClustering",
    # Reranking
    "AskUbuntuDupQuestions",
    # Pair classification
    "SprintDuplicateQuestions",
]


def _batch_to_texts(batch) -> list[str]:
    """Extract a flat list[str] from a mteb BatchedInput dict."""
    if "text" in batch:
        return list(batch["text"])
    if "query" in batch:
        return list(batch["query"])
    if "title" in batch and "body" in batch:
        return [
            (t + " " + b).strip() if t else b
            for t, b in zip(batch["title"], batch["body"])
        ]
    if "body" in batch:
        return list(batch["body"])
    raise ValueError(f"unknown batch keys: {list(batch.keys())}")


class _EmbedEncoder:
    """Minimal encoder implementing the mteb EncoderProtocol for v2.x."""

    def __init__(self, model_callable, tokenizer, device: str, max_len: int = 256):
        self.model_callable = model_callable  # callable(ids, mask) -> [B, D]
        self.tok = tokenizer
        self.device = device
        self.max_len = max_len
        self.mteb_model_meta = None
        self.model_prompts = None

    @torch.no_grad()
    def encode(
        self, inputs, *, task_metadata=None, hf_split=None, hf_subset=None,
        prompt_type=None, **kwargs,
    ):
        all_emb: list[np.ndarray] = []
        for batch in inputs:
            texts = _batch_to_texts(batch)
            tok = self.tok(
                texts, padding=True, truncation=True,
                max_length=self.max_len, return_tensors="pt",
            )
            ids = tok["input_ids"].to(self.device)
            mask = tok.get("attention_mask")
            if mask is not None:
                mask = mask.bool().to(self.device)
            else:
                pad_id = self.tok.pad_token_id or 0
                mask = (ids != pad_id)
            emb = self.model_callable(ids, mask)
            emb = F.normalize(emb, p=2, dim=-1)
            all_emb.append(emb.float().cpu().numpy())
        return np.concatenate(all_emb, axis=0)

    def similarity(self, embeddings1, embeddings2):
        a = torch.as_tensor(embeddings1, dtype=torch.float32)
        b = torch.as_tensor(embeddings2, dtype=torch.float32)
        if a.dim() == 1:
            a = a.unsqueeze(0)
        if b.dim() == 1:
            b = b.unsqueeze(0)
        return F.normalize(a, dim=-1) @ F.normalize(b, dim=-1).T

    def similarity_pairwise(self, embeddings1, embeddings2):
        a = torch.as_tensor(embeddings1, dtype=torch.float32)
        b = torch.as_tensor(embeddings2, dtype=torch.float32)
        return (F.normalize(a, dim=-1) * F.normalize(b, dim=-1)).sum(dim=-1)


def build_student_callable(args, cfg):
    s_cfg = cfg["student"]
    student = EmbedStudent(
        vocab_size=s_cfg["vocab_size"], bottleneck=s_cfg["bottleneck"],
        hidden_dim=s_cfg["hidden_dim"], n_layers=s_cfg["n_layers"],
        n_heads=s_cfg["n_heads"], mlp_dim=s_cfg["mlp_dim"],
        out_dim=s_cfg["out_dim"], max_len=s_cfg["max_len"],
    )
    state = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    student.load_state_dict(state)
    student.to(args.device).eval()
    return student  # callable (ids, mask) -> [B, out_dim]


def build_teacher_callable(args, cfg):
    s_cfg = cfg["student"]
    t_cfg = cfg["teacher"]
    teacher = EmbedTeacher(
        vocab_size=s_cfg["vocab_size"],
        start=t_cfg["start"], end=t_cfg["end"],
        model_dir=t_cfg["model_dir"],
        stats_path=t_cfg.get("stats_path"),
        out_dim=s_cfg["out_dim"],
        max_len=s_cfg["max_len"],
    )
    # Load trainable state (input_enc + stats_matcher + out_proj).
    state = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    # Non-strict: Gemma slice params are frozen in teacher and already loaded.
    missing, unexpected = teacher.load_state_dict(state, strict=False)
    print(f"  teacher load: missing={len(missing)}  unexpected={len(unexpected)}", flush=True)
    teacher.to(args.device).eval()
    # Adapter: teacher exposes encode(ids, mask), not __call__.
    return lambda ids, mask: teacher.encode(ids, mask)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["student", "teacher"], required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--tokenizer-dir", default="/home/ubuntu/models/gemma-4-31B")
    ap.add_argument("--suite", choices=["beir-core", "mteb-small", "mteb-en"],
                    default="mteb-small")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch-size", type=int, default=64)
    args = ap.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.tokenizer_dir)
    if tok.pad_token_id is None:
        tok.pad_token_id = 0

    print(f"loading {args.mode} from {args.ckpt}", flush=True)
    if args.mode == "student":
        callable_ = build_student_callable(args, cfg)
    else:
        callable_ = build_teacher_callable(args, cfg)

    encoder = _EmbedEncoder(
        callable_, tok, args.device, max_len=cfg["student"]["max_len"],
    )

    import mteb
    if args.suite == "beir-core":
        task_names = BEIR_CORE
    elif args.suite == "mteb-small":
        task_names = MTEB_SMALL
    else:
        # MTEB-en benchmark (load a recent English leaderboard)
        task_names = None

    if task_names is not None:
        tasks = mteb.get_tasks(tasks=task_names)
    else:
        try:
            bench = mteb.get_benchmark("MTEB(eng, v1)")
            tasks = bench.tasks
        except Exception:
            # Fallback: filter by English only.
            tasks = [t for t in mteb.get_tasks() if "eng" in t.metadata.languages]

    print(f"running suite={args.suite}  n_tasks={len(tasks)}", flush=True)
    t0 = time.time()

    out_root = Path(args.out).parent
    out_root.mkdir(parents=True, exist_ok=True)

    results = mteb.evaluate(
        encoder, tasks=tasks,
        encode_kwargs={"batch_size": args.batch_size},
        cache=None,  # don't cross-contaminate with other runs
        raise_error=False,
    )

    # results is a ModelResult with task_results attribute.
    flat: dict[str, dict] = {}
    scores: list[float] = []
    task_results = getattr(results, "task_results", None) or getattr(results, "results", {})
    if hasattr(task_results, "values"):
        iterable = task_results.values()
    else:
        iterable = task_results
    for r in iterable:
        task_name = getattr(r, "task_name", None)
        if task_name is None and hasattr(r, "task") and hasattr(r.task, "metadata"):
            task_name = r.task.metadata.name
        # extract main score
        main_score = None
        if hasattr(r, "scores"):
            for subset, metrics in r.scores.items():
                if isinstance(metrics, dict) and "main_score" in metrics:
                    main_score = metrics["main_score"]
                    break
                if isinstance(metrics, list) and metrics:
                    first = metrics[0]
                    if isinstance(first, dict) and "main_score" in first:
                        main_score = first["main_score"]
                        break
        flat[task_name] = {"main_score": main_score}
        if main_score is not None:
            scores.append(main_score)

    summary = {
        "ckpt": args.ckpt,
        "mode": args.mode,
        "suite": args.suite,
        "wall_s": time.time() - t0,
        "avg_main_score": (sum(scores) / len(scores)) if scores else None,
        "n_tasks_scored": len(scores),
        "n_tasks_total": len(tasks),
        "per_task": flat,
    }
    with open(args.out, "w") as f:
        json.dump(summary, f, indent=2, default=str)
    avg = summary["avg_main_score"]
    print(
        f"done  n_tasks={len(scores)}/{len(tasks)}  avg={avg if avg is None else f'{avg:.4f}'}  "
        f"wall={summary['wall_s']:.0f}s  -> {args.out}",
        flush=True,
    )


if __name__ == "__main__":
    main()
