"""Extended text probing: characterize frozen attention heads on natural language.

V2 extends the original text_probe.py with:
- 100 diverse probe sentences (was 16)
- 8 attention features (was 5):
  1. copying_score: attention to same token_id
  2. induction_score: attention to token following repeated pattern
  3. prev_token: attention to immediately preceding token
  4. entropy: positional entropy of attention distribution
  5. mean_distance: average attention distance (local vs global)
  6. bos_sink: attention mass on position 0 (BOS/sink)
  7. content_similarity: attention weighted by embedding cosine similarity
  8. positional_stride: max attention at fixed offsets {2,3,4,5}
  (periodicity via FFT dropped — stride score covers the same signal)

Usage:
  python scripts/text_probe_v2.py \
    --model-dir /home/ubuntu/models/gemma-4-31B \
    --start 24 --end 29 \
    --device cuda \
    --out results/text_probe/L24_29_v2.json
"""
import argparse
import json
import time
from pathlib import Path

import torch
from torch import Tensor

# 100 diverse probe sentences spanning:
# repetitive, lists, nested, code-like, math, Q&A, dialogue, narrative
PROBE_SENTENCES = [
    # === Repetitive patterns (tests copying heads) ===
    "The cat sat on the mat and the cat saw the cat in the mirror.",
    "Alice gave Bob a book. Bob gave Alice a pen. Alice gave Bob a card.",
    "Red blue green red blue green red blue green red blue green.",
    "A B C D A B C D A B C D A B C D A B C D.",
    "Do re mi fa sol la ti do re mi fa sol la ti do.",
    "The quick brown fox jumps over the lazy dog near the quick brown fox.",
    "Monday Tuesday Wednesday Thursday Friday Monday Tuesday Wednesday.",
    "First second third fourth fifth first second third fourth fifth.",
    "One two three four five six seven eight nine ten one two three.",
    "Alpha beta gamma alpha beta gamma alpha beta gamma.",
    "The sun rises and the sun sets and the sun rises again.",
    "He runs she runs they run he runs she runs they run.",
    "Left right left right left right left right left right.",
    "Up down up down up down up down up down up down.",
    "Yes no yes no yes no maybe yes no yes no maybe.",

    # === Sequential/list patterns (tests positional heads) ===
    "One plus one is two. Two plus two is four. Four plus four is eight.",
    "January February March April May June July August September October.",
    "A1 B2 C3 D4 E5 F6 G7 H8 I9 J10 K11 L12 M13.",
    "First we mix the flour. Then we add the eggs. Next we stir the batter.",
    "Step one open the box. Step two read the instructions. Step three assemble.",
    "The first item is apples. The second item is oranges. The third is bananas.",
    "Layer one is the input. Layer two transforms. Layer three outputs the result.",
    "Phase alpha begins at dawn. Phase beta at noon. Phase gamma at dusk.",
    "Verse one tells the story. Verse two adds the conflict. Verse three resolves.",
    "Round one goes to blue. Round two to red. Round three to green.",

    # === Nested/hierarchical (tests induction heads) ===
    "The man who saw the woman who knew the man who saw the woman.",
    "She said that he said that she said that he said hello.",
    "The president of the company that bought the firm that sold the product.",
    "If the cat chases the mouse and the dog chases the cat then the dog.",
    "The answer to the question about the answer to the question is clear.",
    "The book on the shelf in the room at the end of the hall was old.",
    "He knew that she believed that they thought that it was impossible.",
    "The key to the lock on the door of the house near the river was lost.",
    "A function that calls a function that returns a function that maps values.",
    "The reason for the delay in the project at the office was unclear.",

    # === Code-like patterns ===
    "def foo x return bar x end def bar x return foo x end.",
    "if x equals y then print x else if x equals z then print z.",
    "for i in range ten do something with i then increment i.",
    "let x equal five let y equal x plus three let z equal y times x.",
    "class Animal has method speak class Dog extends Animal overrides speak.",
    "import math from utils import helper call math dot sqrt of sixteen.",
    "try open file read contents catch error log error finally close file.",
    "map filter reduce map filter reduce the array of numbers.",
    "push pop push pop push pop onto the stack from the stack.",
    "select from where group by having order by limit offset.",

    # === Mathematical patterns ===
    "Two plus three equals five. Five minus two equals three.",
    "Three times four is twelve. Twelve divided by three is four.",
    "The sum of one and two and three and four is ten.",
    "X squared plus Y squared equals Z squared when X is three Y is four.",
    "If A implies B and B implies C then A implies C.",
    "The derivative of X squared is two X. The integral of two X is X squared.",
    "Pi is approximately three point one four one five nine two six five.",
    "The sequence is one one two three five eight thirteen twenty one.",
    "Log base two of eight is three. Two to the power three is eight.",
    "The mean of ten twenty thirty is twenty. The median is also twenty.",

    # === Dialogue patterns ===
    "John asked where are you going. Mary said I am going home.",
    "The teacher asked what is the answer. The student replied forty two.",
    "Mom said eat your vegetables. The child said I do not want to.",
    "The doctor asked how do you feel. The patient said much better.",
    "Can you help me asked Tom. Of course replied Sarah happily.",
    "What time is it he wondered. It is nearly midnight she answered.",
    "Why did you leave she asked. Because I had to he explained.",
    "Where is the library he asked. Down the street she pointed.",
    "How much does it cost he inquired. Ten dollars she said.",
    "Who wrote this book she asked. Shakespeare he answered confidently.",

    # === Narrative with entities ===
    "The king gave the sword to the knight and the knight gave it to the prince.",
    "Paris is the capital of France. Berlin is the capital of Germany.",
    "The river flows from the mountain to the valley through the forest.",
    "The train left the station at noon and arrived at the city by evening.",
    "The eagle soared above the cliff while the salmon swam below.",
    "In the morning the farmer feeds the chickens and in the evening the cows.",
    "The old bridge connects the two villages across the wide river.",
    "Lightning struck the tall oak tree in the middle of the empty field.",
    "The astronaut floated in space while the ground crew watched from below.",
    "The artist painted the sunset over the ocean from the rocky cliff.",

    # === Structural/pattern with clear positional cues ===
    "Item A costs ten dollars. Item B costs twenty. Item C costs thirty.",
    "The first door is red. The second door is blue. The third is green.",
    "Row one has five seats. Row two has ten. Row three has fifteen.",
    "Channel one plays news. Channel two plays sports. Channel three music.",
    "Floor one is the lobby. Floor two is offices. Floor three is storage.",
    "The left path leads north. The right path leads south. The middle east.",
    "Bag one contains apples. Bag two oranges. Bag three bananas.",
    "Team alpha scored three. Team beta scored five. Team gamma scored one.",
    "Box A weighs two kilos. Box B weighs four. Box C weighs six.",
    "Song one is slow. Song two is fast. Song three is moderate.",

    # === Long-range dependency ===
    "The musician who performed at the concert last Friday is also a teacher.",
    "Although the weather was terrible the hikers managed to reach the summit.",
    "Despite the heavy traffic they arrived at the airport just in time.",
    "The company that was founded in nineteen ninety now employs thousands.",
    "Before the invention of the telephone people relied on letters.",
    "The painting that hangs in the museum was stolen and then recovered.",
    "While the children played in the garden their parents prepared dinner.",
    "The scientist who discovered the new element received the Nobel Prize.",
    "After years of research the team finally published their findings.",
    "The bridge which was built in eighteen hundred still stands today.",
]


def load_gemma_slice(model_dir, start, end, device):
    from src.backbone import GemmaSlice
    gemma = GemmaSlice(start=start, end=end, model_dir=model_dir)
    return gemma.to(device)


def load_tokenizer(model_dir):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(model_dir)


def load_embeddings(model_dir, device):
    """Load Gemma embedding weights for content-similarity scoring."""
    from safetensors.torch import load_file
    idx_path = Path(model_dir) / "model.safetensors.index.json"
    wmap = json.loads(idx_path.read_text())["weight_map"]
    embed_key = "model.language_model.embed_tokens.weight"
    shard = wmap[embed_key]
    shard_data = load_file(str(Path(model_dir) / shard))
    return shard_data[embed_key].to(device).to(torch.bfloat16)


def tokenize_sentences(tokenizer, sentences, max_len=128):
    results = []
    for sent in sentences:
        ids = tokenizer.encode(sent, add_special_tokens=False)[:max_len]
        tokens = [tokenizer.decode([tid]) for tid in ids]
        results.append({"ids": ids, "tokens": tokens, "text": sent})
    return results


def compute_head_scores(attn_weights: Tensor, token_ids: list[int],
                        embed_weight: Tensor) -> dict:
    """Compute 8 attention features per head.

    attn_weights: [num_heads, T, T]
    token_ids: list of int, length T
    embed_weight: [vocab_size, hidden_dim] for content-similarity
    """
    num_heads, T, _ = attn_weights.shape
    scores = {}

    # Pre-compute token embeddings for content-similarity
    ids_tensor = torch.tensor(token_ids, device=embed_weight.device)
    tok_embeds = embed_weight[ids_tensor].float()  # [T, H]
    # Cosine similarity matrix [T, T]
    norms = tok_embeds.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    tok_normed = tok_embeds / norms
    cos_sim = tok_normed @ tok_normed.T  # [T, T]

    positions = torch.arange(T, device=attn_weights.device, dtype=attn_weights.dtype)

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

        # 2. Induction score: for ...AB...A, does head attend to B?
        induction = 0.0
        n_ind = 0
        for i in range(2, T):
            for j in range(1, i):
                if token_ids[j] == token_ids[i] and j + 1 < i:
                    induction += W[i, j + 1].item()
                    n_ind += 1
        induction_score = induction / max(n_ind, 1)

        # 3. Previous-token attention
        prev_attn = 0.0
        for i in range(1, T):
            prev_attn += W[i, i - 1].item()
        prev_attn /= max(T - 1, 1)

        # 4. Positional entropy
        eps = 1e-10
        entropy = -(W * (W + eps).log()).sum(dim=-1).mean().item()

        # 5. Mean attention distance
        mean_dist = 0.0
        for i in range(1, T):
            expected_key = (W[i, :i + 1] * positions[:i + 1]).sum().item()
            mean_dist += (i - expected_key)
        mean_dist /= max(T - 1, 1)

        # 6. BOS/sink score: attention mass on position 0
        bos_sink = W[:, 0].mean().item()

        # 7. Content-similarity: attention-weighted cosine similarity
        # For each query i, compute sum_j W[i,j] * cos_sim[i,j]
        content_sim = (W * cos_sim.to(W.dtype)).sum(dim=-1).mean().item()

        # 8. Positional-stride: max attention at fixed offsets {2,3,4,5}
        best_stride_score = 0.0
        for stride in [2, 3, 4, 5]:
            stride_attn = 0.0
            n_stride = 0
            for i in range(stride, T):
                stride_attn += W[i, i - stride].item()
                n_stride += 1
            if n_stride > 0:
                s = stride_attn / n_stride
                if s > best_stride_score:
                    best_stride_score = s
        stride_score = best_stride_score

        scores[h] = {
            "copying": copying_score,
            "induction": induction_score,
            "prev_token": prev_attn,
            "entropy": entropy,
            "mean_distance": mean_dist,
            "bos_sink": bos_sink,
            "content_similarity": content_sim,
            "positional_stride": stride_score,
        }

    return scores


def run_text_probe(model_dir, start, end, device, out_path):
    print(f"Loading tokenizer from {model_dir}...")
    tokenizer = load_tokenizer(model_dir)

    print(f"Loading Gemma layers L{start}-L{end}...")
    gemma = load_gemma_slice(model_dir, start, end, device)

    print(f"Loading embedding weights...")
    embed_weight = load_embeddings(model_dir, device)

    print(f"Tokenizing {len(PROBE_SENTENCES)} sentences...")
    tokenized = tokenize_sentences(tokenizer, PROBE_SENTENCES)

    from src.constants import HIDDEN_DIM
    embed_scale = HIDDEN_DIM ** 0.5

    results = {
        "model_dir": model_dir,
        "layers": list(range(start, end + 1)),
        "layer_types": gemma.layer_types,
        "num_sentences": len(PROBE_SENTENCES),
        "features": [
            "copying", "induction", "prev_token", "entropy",
            "mean_distance", "bos_sink", "content_similarity",
            "positional_stride",
        ],
        "per_layer_scores": {},
    }

    all_scores = {}  # layer_idx -> head -> [scores_per_sentence]
    t0 = time.time()

    for si, item in enumerate(tokenized):
        ids = torch.tensor([item["ids"]], device=device)
        T = ids.shape[1]
        if T < 4:
            continue

        with torch.no_grad():
            x = embed_weight[ids] * embed_scale

        attn_dict = gemma.forward_with_attention(x)

        for layer_idx, attn_w in attn_dict.items():
            W = attn_w[0]  # [num_heads, T, T]
            head_scores = compute_head_scores(W, item["ids"], embed_weight)

            if layer_idx not in all_scores:
                all_scores[layer_idx] = {h: [] for h in range(W.shape[0])}
            for h, sc in head_scores.items():
                all_scores[layer_idx][h].append(sc)

        if (si + 1) % 10 == 0:
            elapsed = time.time() - t0
            rate = (si + 1) / elapsed
            print(f"  {si+1}/{len(tokenized)} sentences  "
                  f"({elapsed:.0f}s, {rate:.1f} sent/s)")

    # Average scores across sentences
    for layer_idx in sorted(all_scores.keys()):
        results["per_layer_scores"][str(layer_idx)] = {}
        for h in sorted(all_scores[layer_idx].keys()):
            score_lists = all_scores[layer_idx][h]
            avg = {}
            for key in score_lists[0]:
                avg[key] = sum(s[key] for s in score_lists) / len(score_lists)
            results["per_layer_scores"][str(layer_idx)][str(h)] = avg

    # Print top heads per feature
    feature_names = results["features"]
    for feat in feature_names:
        ranked = []
        for li in all_scores:
            for h in all_scores[li]:
                avg = results["per_layer_scores"][str(li)][str(h)]
                ranked.append((li, h, avg[feat]))
        ranked.sort(key=lambda x: x[2], reverse=True)
        top5 = ranked[:5]
        print(f"\nTop 5 heads for {feat}:")
        for li, h, val in top5:
            print(f"  L{li}.{h}: {val:.4f}")

    # Save
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nWrote {out}  ({time.time()-t0:.0f}s total)")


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
