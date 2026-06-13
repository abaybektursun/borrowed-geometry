"""Instruction text → Gemma 4 token embeddings.

Used by S4 (full + LoRA + lang) and S5 (LoRA-on-slice + lang) policies to
inject the LIBERO task language string as a prefix the substrate can attend
to.

Reuses Gemma 4's own tokenizer + input-embedding layer — the same token
geometry the LLM was trained on. No external embedding model.

`encode_instruction` returns embeds + attention_mask ready to be concatenated
with vision tokens before the slice/LoRA/full decoder forward.
"""
from __future__ import annotations

import torch


def encode_instruction(
    processor,
    full_model,
    text: str,
    device: str,
    max_length: int = 48,
) -> tuple[torch.Tensor, torch.Tensor]:
    """text → (token_embeds [1, T_lang, hidden], attention_mask [1, T_lang]).

    Uses Gemma 4's tokenizer (via the multi-modal processor) and the language
    model's input-embedding layer. full_model.language_model must still be
    present (don't call BaseGemmaPolicy.discard_language_model before this).
    """
    tokenizer = getattr(processor, "tokenizer", processor)
    inputs = tokenizer(
        text,
        return_tensors="pt",
        padding="max_length",
        truncation=True,
        max_length=max_length,
    )
    input_ids = inputs["input_ids"].to(device)
    attention_mask = inputs["attention_mask"].to(device)

    embed_layer = full_model.language_model.get_input_embeddings()
    embeds = embed_layer(input_ids).to(torch.bfloat16)  # [1, T_lang, hidden]
    return embeds, attention_mask
