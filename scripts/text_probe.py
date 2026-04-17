"""Text probing: analyze what frozen attention heads do on natural language.

Usage:
  python scripts/text_probe.py \
    --model-dir /home/ubuntu/models/gemma-4-31B \
    --start 24 --end 29 \
    --device cuda \
    --out results/text_probe/L24_29.json

For each attention head in the frozen Gemma slice, computes:
1. Copying score: does the head attend to the same/similar token?
2. Induction score: does it attend to tokens that follow repeated patterns?
3. Positional entropy: how spread out is attention vs focused?
4. Mean attention distance: local vs global attention pattern?

Cross-reference with head_ablation.py results to connect:
"Head X is critical for copy task AND it's a copying head in language"
"""
import argparse
import json
import time
from pathlib import Path

import torch
from torch import Tensor


# Diverse English sentences for probing. Mix of:
# - Repetitive patterns (tests copying heads)
# - Lists/sequences (tests positional heads)
# - Nested structure (tests induction heads)
PROBE_SENTENCES = [
    "The cat sat on the mat and the cat saw the cat in the mirror.",
    "Alice gave Bob a book. Bob gave Alice a pen. Alice gave Bob a card.",
    "One two three four five six seven eight nine ten one two three.",
    "The quick brown fox jumps over the lazy dog near the quick brown fox.",
    "After the rain the sun came out and after the storm the rainbow appeared.",
    "Red blue green red blue green red blue green red blue green.",
    "The man who saw the woman who knew the man who saw the woman.",
    "A B C D A B C D A B C D A B C D A B C D.",
    "She said that he said that she said that he said hello.",
    "First second third fourth fifth first second third fourth fifth.",
    "The president of the company that bought the firm that sold the product.",
    "Do re mi fa sol la ti do re mi fa sol la ti do.",
    "If the cat chases the mouse and the dog chases the cat then the dog.",
    "Monday Tuesday Wednesday Thursday Friday Monday Tuesday Wednesday.",
    "The answer to the question about the answer to the question is clear.",
    "One plus one is two. Two plus two is four. Four plus four is eight.",
]


def load_gemma_slice(model_dir, start, end, device):
    """Load frozen Gemma slice."""
    from src.backbone import GemmaSlice
    gemma = GemmaSlice(start=start, end=end, model_dir=model_dir)
    gemma = gemma.to(device)
    return gemma


def load_tokenizer(model_dir):
    """Load Gemma tokenizer."""
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(model_dir)


def tokenize_sentences(tokenizer, sentences, max_len=128):
    """Tokenize sentences, return token_ids and decoded tokens per sentence."""
    results = []
    for sent in sentences:
        ids = tokenizer.encode(sent, add_special_tokens=False)[:max_len]
        tokens = [tokenizer.decode([tid]) for tid in ids]
        results.append({"ids": ids, "tokens": tokens, "text": sent})
    return results


def compute_head_scores(attn_weights: Tensor, token_ids: list[int]):
    """Compute per-head scores from attention weights [num_heads, T, T].

    Returns dict of scores per head.
    """
    num_heads, T, _ = attn_weights.shape
    scores = {}

    for h in range(num_heads):
        W = attn_weights[h]  # [T, T]

        # 1. Copying score: attention to same token_id
        copying = 0.0
        n_copy = 0
        for i in range(1, T):
            for j in range(i):
                if token_ids[j] == token_ids[i]:
                    copying += W[i, j].item()
                    n_copy += 1
        copying_score = copying / max(n_copy, 1)

        # 2. Positional entropy: how spread out is attention?
        # High entropy = distributed attention, low = focused
        eps = 1e-10
        entropy = -(W * (W + eps).log()).sum(dim=-1).mean().item()

        # 3. Mean attention distance: how far back does the head look?
        positions = torch.arange(T, device=W.device, dtype=W.dtype)
        # For each query position i, compute expected key position
        mean_dist = 0.0
        for i in range(1, T):
            expected_key = (W[i, :i+1] * positions[:i+1]).sum().item()
            mean_dist += (i - expected_key)
        mean_dist /= max(T - 1, 1)

        # 4. Diagonal score: attention to position i-1 (previous token)
        prev_attn = 0.0
        for i in range(1, T):
            prev_attn += W[i, i-1].item()
        prev_attn /= max(T - 1, 1)

        # 5. Induction score: for pattern ...AB...A, does head attend to B?
        # Look for repeated bigrams
        induction = 0.0
        n_ind = 0
        for i in range(2, T):
            # Current token is token_ids[i]. Look for previous occurrence
            for j in range(1, i):
                if token_ids[j] == token_ids[i] and j + 1 < i:
                    # token at j matches token at i
                    # Induction head would attend to j+1 (the token AFTER the previous occurrence)
                    induction += W[i, j+1].item()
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


def run_text_probe(model_dir, start, end, device, out_path):
    print(f"Loading tokenizer from {model_dir}...")
    tokenizer = load_tokenizer(model_dir)

    print(f"Loading Gemma layers L{start}-L{end}...")
    gemma = load_gemma_slice(model_dir, start, end, device)

    print(f"Tokenizing {len(PROBE_SENTENCES)} sentences...")
    tokenized = tokenize_sentences(tokenizer, PROBE_SENTENCES)

    # Need to create input embeddings. Since we don't have the embedding layer,
    # we'll use the stats matcher approach: project through a random linear
    # (simulating the input_enc) then normalize via stats.
    # Actually, we should use the REAL embedding layer from Gemma to get
    # authentic text activations.
    print("Loading Gemma embedding layer...")
    from safetensors.torch import load_file
    import json as json_mod
    idx_path = Path(model_dir) / "model.safetensors.index.json"
    wmap = json_mod.loads(idx_path.read_text())["weight_map"]
    embed_key = "model.language_model.embed_tokens.weight"
    shard = wmap[embed_key]
    shard_data = load_file(str(Path(model_dir) / shard))
    embed_weight = shard_data[embed_key].to(device).to(torch.bfloat16)
    print(f"Embedding shape: {embed_weight.shape}")

    # Gemma applies a scaling factor to embeddings
    from src.constants import HIDDEN_DIM
    embed_scale = HIDDEN_DIM ** 0.5

    results = {
        "model_dir": model_dir,
        "layers": list(range(start, end + 1)),
        "layer_types": gemma.layer_types,
        "num_sentences": len(PROBE_SENTENCES),
        "per_layer_scores": {},
    }

    # Process each sentence
    all_scores = {}  # layer_idx -> head -> accumulated scores
    for si, item in enumerate(tokenized):
        ids = torch.tensor([item["ids"]], device=device)  # [1, T]
        T = ids.shape[1]
        if T < 4:
            continue

        # Embed tokens
        with torch.no_grad():
            x = embed_weight[ids] * embed_scale  # [1, T, hidden_dim]

        # Forward with attention capture
        attn_dict = gemma.forward_with_attention(x)

        for layer_idx, attn_w in attn_dict.items():
            # attn_w: [1, num_heads, T, T]
            W = attn_w[0]  # [num_heads, T, T]
            head_scores = compute_head_scores(W, item["ids"])

            if layer_idx not in all_scores:
                all_scores[layer_idx] = {h: [] for h in range(W.shape[0])}
            for h, sc in head_scores.items():
                all_scores[layer_idx][h].append(sc)

        if (si + 1) % 4 == 0:
            print(f"  Processed {si+1}/{len(tokenized)} sentences")

    # Average scores across sentences
    for layer_idx in sorted(all_scores.keys()):
        results["per_layer_scores"][str(layer_idx)] = {}
        for h in sorted(all_scores[layer_idx].keys()):
            score_lists = all_scores[layer_idx][h]
            avg = {}
            for key in score_lists[0]:
                avg[key] = sum(s[key] for s in score_lists) / len(score_lists)
            results["per_layer_scores"][str(layer_idx)][str(h)] = avg

            if h < 4 or h == 31:  # Print sample
                print(f"  L{layer_idx} head {h:2d}: "
                      f"copy={avg['copying']:.4f} ind={avg['induction']:.4f} "
                      f"prev={avg['prev_token']:.4f} ent={avg['entropy']:.3f} "
                      f"dist={avg['mean_distance']:.1f}")

    # Save
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nWrote {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--start", type=int, default=24)
    ap.add_argument("--end", type=int, default=29)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    run_text_probe(args.model_dir, args.start, args.end, args.device, args.out)


if __name__ == "__main__":
    main()
