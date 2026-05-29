"""P0.1 — Robot-domain text probe.

Extension of paper's text probe (scripts/text_probe.py) to robot-domain English.
Question: do named heads (L26.28, L27.28, L27.2, L27.3) retain top TxtCopy ranks
on robot-domain sentences?

If yes → cross-modality named-head story extends to robotics naturally.
If no → need new mechanism for robot primitives.

Self-contained — no cross-script imports.
Reuses paper's metric definitions (TxtCopy, Induction, PrevToken).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch import Tensor


def load_sentences(path: str) -> list[str]:
    return [ln.strip() for ln in Path(path).read_text().splitlines() if ln.strip()]


def compute_head_scores(attn_weights: Tensor, token_ids: list[int]) -> dict:
    """Per-head scores from attention [num_heads, T, T]. Paper's protocol."""
    num_heads, T, _ = attn_weights.shape
    scores = {}
    for h in range(num_heads):
        W = attn_weights[h]
        # TxtCopy: attention to matching token_id
        copying, n_copy = 0.0, 0
        for i in range(1, T):
            for j in range(i):
                if token_ids[j] == token_ids[i]:
                    copying += W[i, j].item()
                    n_copy += 1
        copying_score = copying / max(n_copy, 1)
        # Entropy
        eps = 1e-10
        entropy = -(W * (W + eps).log()).sum(dim=-1).mean().item()
        # Mean attention distance
        positions = torch.arange(T, device=W.device, dtype=W.dtype)
        mean_dist = 0.0
        for i in range(1, T):
            expected_key = (W[i, : i + 1] * positions[: i + 1]).sum().item()
            mean_dist += i - expected_key
        mean_dist /= max(T - 1, 1)
        # PrevToken
        prev_attn = 0.0
        for i in range(1, T):
            prev_attn += W[i, i - 1].item()
        prev_attn /= max(T - 1, 1)
        # Induction: ...AB...A → does head attend to B?
        induction, n_ind = 0.0, 0
        for i in range(2, T):
            for j in range(1, i):
                if token_ids[j] == token_ids[i] and j + 1 < i:
                    induction += W[i, j + 1].item()
                    n_ind += 1
        induction_score = induction / max(n_ind, 1)
        scores[h] = {
            "copying": copying_score,
            "entropy": entropy,
            "mean_distance": mean_dist,
            "prev_token": prev_attn,
            "induction": induction_score,
        }
    return scores


def run(model_dir: str, start: int, end: int, sentences_file: str, out_path: str,
        device: str = "cuda") -> None:
    from src.backbone import GemmaSlice
    from src.constants import HIDDEN_DIM
    from transformers import AutoTokenizer
    from safetensors.torch import load_file
    import json as json_mod

    sentences = load_sentences(sentences_file)
    print(f"[probe] {len(sentences)} robot-domain sentences from {sentences_file}")

    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    gemma = GemmaSlice(start=start, end=end, model_dir=model_dir).to(device)

    # Tokenize
    tokenized = []
    for sent in sentences:
        ids = tokenizer.encode(sent, add_special_tokens=False)[:128]
        tokenized.append({"ids": ids, "text": sent})

    # Load embedding
    idx_path = Path(model_dir) / "model.safetensors.index.json"
    wmap = json_mod.loads(idx_path.read_text())["weight_map"]
    embed_key = "model.language_model.embed_tokens.weight"
    shard = wmap[embed_key]
    shard_data = load_file(str(Path(model_dir) / shard))
    embed_weight = shard_data[embed_key].to(device).to(torch.bfloat16)
    embed_scale = HIDDEN_DIM ** 0.5

    all_scores: dict[int, dict[int, list]] = {}
    for si, item in enumerate(tokenized):
        ids = torch.tensor([item["ids"]], device=device)
        T = ids.shape[1]
        if T < 4:
            continue
        with torch.no_grad():
            x = embed_weight[ids] * embed_scale
        attn_dict = gemma.forward_with_attention(x)
        for layer_idx, attn_w in attn_dict.items():
            W = attn_w[0]
            head_scores = compute_head_scores(W, item["ids"])
            if layer_idx not in all_scores:
                all_scores[layer_idx] = {h: [] for h in range(W.shape[0])}
            for h, sc in head_scores.items():
                all_scores[layer_idx][h].append(sc)
        if (si + 1) % 10 == 0:
            print(f"[probe] {si+1}/{len(tokenized)}")

    results = {
        "model_dir": model_dir,
        "layers": list(range(start, end + 1)),
        "num_sentences": len(sentences),
        "sentences_file": sentences_file,
        "per_layer_scores": {},
    }
    for layer_idx in sorted(all_scores.keys()):
        results["per_layer_scores"][str(layer_idx)] = {}
        for h in sorted(all_scores[layer_idx].keys()):
            score_lists = all_scores[layer_idx][h]
            avg = {k: sum(s[k] for s in score_lists) / len(score_lists)
                   for k in score_lists[0]}
            results["per_layer_scores"][str(layer_idx)][str(h)] = avg

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2))
    print(f"[probe] wrote {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--start", type=int, default=24)
    ap.add_argument("--end", type=int, default=29)
    ap.add_argument("--sentences-file", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    run(args.model_dir, args.start, args.end, args.sentences_file, args.out, args.device)


if __name__ == "__main__":
    main()
