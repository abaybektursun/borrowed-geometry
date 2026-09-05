"""P1.1 — Layer activation response probe.

Question: which layer bands of Gemma 4 31B respond most strongly to
robot-domain inputs? Tests whether L24-L29 is the right slice for VLA,
or whether earlier/later layer bands might serve better.

Method: sweep slice positions across the model {L0, L6, L12, L18, L24,
L30, L36, L42, L48, L54}. For each slice, run robot-text inputs through
the slice (no upstream context — starts from embedding directly, same
as paper's protocol). Measure per-layer post-attention activation
statistics:
  - norm (magnitude of hidden states)
  - variance across token positions
  - variance across sentences (separability)

Cheap probe — single-layer slices at each anchor band. ~$80 budget.

Output: activation response curve across layers. Used to decide whether
to expand probe sweep or stay with L24-L29.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch


def load_sentences(path: str) -> list[str]:
    return [ln.strip() for ln in Path(path).read_text().splitlines() if ln.strip()]


def probe_single_slice(
    model_dir: str,
    start: int,
    end: int,
    sentences: list[str],
    device: str,
) -> dict:
    """Run a single slice on robot text, capture activation statistics."""
    from src.backbone import GemmaSlice
    from src.constants import HIDDEN_DIM
    from transformers import AutoTokenizer
    from safetensors.torch import load_file
    import json as json_mod

    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    gemma = GemmaSlice(start=start, end=end, model_dir=model_dir).to(device)

    # Load embedding once
    idx_path = Path(model_dir) / "model.safetensors.index.json"
    wmap = json_mod.loads(idx_path.read_text())["weight_map"]
    embed_key = "model.language_model.embed_tokens.weight"
    shard_data = load_file(str(Path(model_dir) / wmap[embed_key]))
    embed_weight = shard_data[embed_key].to(device).to(torch.bfloat16)
    embed_scale = HIDDEN_DIM ** 0.5

    # Per-sentence: capture per-layer post-block hidden states via intermediates
    all_norms = []  # [num_sentences, num_layers_in_slice]
    all_vars = []
    final_embs = []  # for separability across sentences

    for sent in sentences:
        ids = tokenizer.encode(sent, add_special_tokens=False)[:128]
        if len(ids) < 4:
            continue
        ids_t = torch.tensor([ids], device=device)
        T = ids_t.shape[1]
        with torch.no_grad():
            x = embed_weight[ids_t] * embed_scale  # [1, T, H]
            intermediates = gemma.forward(x, return_intermediates=True)
            # List of [1, T, H] per layer

        layer_norms = []
        layer_vars = []
        for h in intermediates:
            # h: [1, T, H]
            mag = h.float().norm(dim=-1).mean().item()  # mean of ||h||_2 across tokens
            var = h.float().var(dim=-1).mean().item()  # mean of per-token variance
            layer_norms.append(mag)
            layer_vars.append(var)
        all_norms.append(layer_norms)
        all_vars.append(layer_vars)
        # Final layer mean-pooled embedding for cross-sentence separability
        final = intermediates[-1].float().mean(dim=1).squeeze(0)  # [H]
        final_embs.append(final.cpu())

    # Across-sentence variance of final-layer embeddings → separability proxy
    if final_embs:
        stacked = torch.stack(final_embs, dim=0)  # [N, H]
        cross_sentence_var = stacked.var(dim=0).mean().item()
    else:
        cross_sentence_var = 0.0

    # Per-layer aggregates
    import numpy as np
    norms = np.array(all_norms)  # [N, L]
    vars_ = np.array(all_vars)
    per_layer_mean_norm = norms.mean(axis=0).tolist()
    per_layer_mean_var = vars_.mean(axis=0).tolist()

    return {
        "start": start,
        "end": end,
        "layer_idxs": list(range(start, end + 1)),
        "num_sentences": len(all_norms),
        "per_layer_mean_norm": per_layer_mean_norm,
        "per_layer_mean_var": per_layer_mean_var,
        "cross_sentence_var_final": cross_sentence_var,
    }


def run(
    model_dir: str,
    sentences_file: str,
    out_path: str,
    anchor_layers: list[int] | None = None,
    slice_width: int = 1,
    device: str = "cuda",
) -> None:
    """Run layer-response probe across multiple anchor points.

    anchor_layers: starting layers for each probe. Default sweeps every 6
                   layers across Gemma 4's 60 layers.
    slice_width: # layers per slice (1 = single layer at anchor).
    """
    if anchor_layers is None:
        anchor_layers = list(range(0, 60, 6))
    sentences = load_sentences(sentences_file)
    print(f"[p_layer_response] {len(sentences)} sentences, "
          f"{len(anchor_layers)} anchor layers, slice_width={slice_width}")

    results = {
        "model_dir": model_dir,
        "sentences_file": sentences_file,
        "num_sentences": len(sentences),
        "anchor_layers": anchor_layers,
        "slice_width": slice_width,
        "slices": [],
    }
    for anchor in anchor_layers:
        end = min(anchor + slice_width - 1, 59)
        print(f"[p_layer_response] probing L{anchor}-L{end}")
        slice_result = probe_single_slice(model_dir, anchor, end, sentences, device)
        results["slices"].append(slice_result)
        # Free memory between slices
        torch.cuda.empty_cache()

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2))
    print(f"[p_layer_response] wrote {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--sentences-file", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--anchors", type=str, default="0,6,12,18,24,30,36,42,48,54",
                    help="Comma-separated anchor layer indices")
    ap.add_argument("--slice-width", type=int, default=1)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    anchors = [int(x) for x in args.anchors.split(",")]
    run(args.model_dir, args.sentences_file, args.out, anchors, args.slice_width, args.device)


if __name__ == "__main__":
    main()
