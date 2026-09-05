"""Gemma 4 multimodal schema introspection + schema-correct input builders.

Per [R25] [V27]: naive `cat(lang_embeds, vision_tokens)` breaks training because
Gemma 4's pretrained position-conditional priors expect a SPECIFIC schema:
    <BOS> + role markers + text tokens + <image_soft_token> × N + text + ...

Two utilities:
    probe_gemma_schema(model_dir) -> dict
        Print + return what the processor produces for (text, image) input.
        Documents the vision-marker token id, expected input_ids layout.

    build_schema_correct_inputs(processor, model, instruction, vision_tokens, device)
        Returns (inputs_embeds, attention_mask, position_ids) ready to be fed
        to GemmaSlice. Replaces the broken cat() approach.

Designed to be called once per task instruction (cache the result) since
LIBERO has only ~10 unique instructions per suite.
"""
from __future__ import annotations

import torch
from PIL import Image


VISION_TOKEN_CANDIDATES = (
    "<image_soft_token>",
    "<image>",
    "<|image|>",
    "<image_pad>",
    "[IMG]",
)


def probe_gemma_forward_shapes(model_dir: str, slice_start: int = 30) -> dict:
    """Run full Gemma 4 fwd on a (text, image) sample. Print + return:
    - hidden_states shape per layer
    - output of layer (slice_start - 1) = the schema-correct slice input

    This tells us how to build the schema-correct pre-slice cache.
    """
    from transformers import AutoModel, AutoProcessor
    from PIL import Image
    import numpy as np

    processor = AutoProcessor.from_pretrained(model_dir)
    model = AutoModel.from_pretrained(
        model_dir, torch_dtype=torch.bfloat16, device_map="cuda",
    )
    print(f"[fwd-probe] model loaded (top-level type: {type(model).__name__})")
    if hasattr(model, "language_model"):
        print(f"[fwd-probe] has language_model with "
              f"{len(model.language_model.layers)} layers")

    dummy = Image.fromarray(np.full((224, 224, 3), 128, dtype=np.uint8))
    inputs = processor(
        text="pick up the black bowl on the cookie box",
        images=[dummy],
        return_tensors="pt",
    )
    # Rename image_position_ids → pixel_position_ids if needed
    rename = {"image_position_ids": "pixel_position_ids"}
    moved = {}
    for k, v in inputs.items():
        if not torch.is_tensor(v):
            continue
        tk = rename.get(k, k)
        moved[tk] = v.to("cuda")
        if k == "pixel_values":
            moved[tk] = moved[tk].to(torch.bfloat16)
        print(f"[fwd-probe] input {tk}: {tuple(v.shape)} dtype={v.dtype}")

    with torch.no_grad():
        # Try with output_hidden_states=True on the model
        out = model(**moved, output_hidden_states=True)

    if hasattr(out, "hidden_states") and out.hidden_states is not None:
        hs = out.hidden_states
        print(f"[fwd-probe] hidden_states tuple len={len(hs)}")
        for i, h in enumerate(hs[:3]):
            print(f"[fwd-probe]   hidden_states[{i}]: {tuple(h.shape)} dtype={h.dtype}")
        print(f"[fwd-probe]   ...")
        for i in (slice_start - 1, slice_start, slice_start + 1):
            if 0 <= i < len(hs):
                print(f"[fwd-probe]   hidden_states[{i}]: {tuple(hs[i].shape)}")
        # Mean+std of pre-slice hidden state
        target_idx = slice_start
        if 0 <= target_idx < len(hs):
            h = hs[target_idx].float()
            print(f"[fwd-probe] pre-slice hidden state stats: "
                  f"mean={h.mean().item():.4f} std={h.std().item():.4f} "
                  f"min={h.min().item():.4f} max={h.max().item():.4f}")
        return {
            "hidden_states_len": len(hs),
            "shapes": {i: list(hs[i].shape) for i in range(min(5, len(hs)))},
            "shape_at_slice_start": list(hs[slice_start].shape) if 0 <= slice_start < len(hs) else None,
        }
    else:
        print(f"[fwd-probe] no hidden_states in output (type: {type(out).__name__})")
        print(f"[fwd-probe] output attrs: {[k for k in dir(out) if not k.startswith('_')]}")
        return {"error": "no hidden_states"}


def find_vision_token_id(tokenizer) -> tuple[str, int]:
    """Locate Gemma 4's vision-marker token. Returns (token_str, id)."""
    for name in VISION_TOKEN_CANDIDATES:
        tid = tokenizer.convert_tokens_to_ids(name)
        if tid is not None and tid != tokenizer.unk_token_id:
            return name, tid
    # Look through full special tokens map
    for tok, tid in tokenizer.get_vocab().items():
        if "image" in tok.lower() or "img" in tok.lower():
            return tok, tid
    raise RuntimeError("vision marker token not found in Gemma 4 vocab")


def probe_gemma_schema(model_dir: str) -> dict:
    """Run processor on a dummy (text, image) input. Print + return what it builds."""
    from transformers import AutoProcessor
    import numpy as np

    processor = AutoProcessor.from_pretrained(model_dir)
    tokenizer = getattr(processor, "tokenizer", processor)

    name, vid = find_vision_token_id(tokenizer)
    print(f"[schema] vision marker token: {name!r} id={vid}")
    print(f"[schema] BOS={tokenizer.bos_token!r}/{tokenizer.bos_token_id} "
          f"EOS={tokenizer.eos_token!r}/{tokenizer.eos_token_id} "
          f"PAD={tokenizer.pad_token!r}/{tokenizer.pad_token_id}")

    dummy = Image.fromarray(np.full((224, 224, 3), 128, dtype=np.uint8))
    inputs = processor(text="pick up the bowl", images=[dummy], return_tensors="pt")
    print(f"[schema] processor output keys: {list(inputs.keys())}")
    for k, v in inputs.items():
        if torch.is_tensor(v):
            print(f"[schema]   {k}: shape={tuple(v.shape)} dtype={v.dtype}")

    input_ids = inputs["input_ids"][0]
    print(f"[schema] input_ids ({input_ids.shape}): {input_ids.tolist()[:60]}...")
    vision_positions = (input_ids == vid).nonzero(as_tuple=True)[0]
    print(f"[schema] vision marker positions: count={len(vision_positions)}, "
          f"range={vision_positions[0].item() if len(vision_positions) else '?'}.."
          f"{vision_positions[-1].item() if len(vision_positions) else '?'}")

    # Decode the input_ids to see the full template (replace vision IDs with [V])
    rendered = []
    for tid in input_ids.tolist():
        if tid == vid:
            rendered.append("[V]")
        else:
            rendered.append(tokenizer.decode([tid]))
    print(f"[schema] rendered template: {''.join(rendered[:40])}... "
          f"...{''.join(rendered[-20:])}")

    return {
        "vision_token_name": name,
        "vision_token_id": int(vid),
        "bos_id": tokenizer.bos_token_id,
        "eos_id": tokenizer.eos_token_id,
        "pad_id": tokenizer.pad_token_id,
        "input_ids_len": int(input_ids.numel()),
        "vision_positions_count": int(vision_positions.numel()),
        "vision_positions_range": [
            int(vision_positions[0].item()) if len(vision_positions) else None,
            int(vision_positions[-1].item()) if len(vision_positions) else None,
        ],
    }


def build_schema_correct_inputs(
    processor,
    full_model,
    instruction: str,
    cached_vision_tokens: torch.Tensor,
    device: str,
    vision_token_id: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Build proper multimodal input_embeds via the processor schema.

    Args:
        processor: AutoProcessor for Gemma 4
        full_model: Gemma 4 model (need language_model.embed_tokens)
        instruction: task language string
        cached_vision_tokens: [256, hidden_dim] bf16 — POST embed_vision projector
        device: target device
        vision_token_id: optional — found via find_vision_token_id if None

    Returns:
        inputs_embeds: [1, T, hidden_dim] — text + vision substituted at marker positions
        attention_mask: [1, T]
        position_ids: [1, T] or None (use default)
    """
    from PIL import Image
    import numpy as np

    tokenizer = getattr(processor, "tokenizer", processor)
    if vision_token_id is None:
        _, vision_token_id = find_vision_token_id(tokenizer)

    # Need to pass an image so the processor inserts vision markers in the right
    # layout. We don't actually use the image's pixel_values — we substitute
    # the cached vision tokens at the marker positions.
    dummy = Image.fromarray(np.full((224, 224, 3), 128, dtype=np.uint8))
    inputs = processor(text=instruction, images=[dummy], return_tensors="pt")
    input_ids = inputs["input_ids"].to(device)              # [1, T]
    attention_mask = inputs.get("attention_mask")
    if attention_mask is not None:
        attention_mask = attention_mask.to(device)

    # Text embeddings via Gemma's input embedding layer
    embed_layer = full_model.language_model.get_input_embeddings()
    text_embeds = embed_layer(input_ids).to(torch.bfloat16)   # [1, T, H]

    # Find vision marker positions
    vision_positions = (input_ids[0] == vision_token_id).nonzero(as_tuple=True)[0]
    n_markers = vision_positions.numel()
    n_provided = cached_vision_tokens.size(0) if cached_vision_tokens.dim() == 2 \
                 else cached_vision_tokens.size(1)
    if n_markers != n_provided:
        raise RuntimeError(
            f"vision marker count {n_markers} != provided vision tokens {n_provided}; "
            f"check Gemma vision token grid + cache shape"
        )

    # Substitute vision embeds at marker positions
    vision_2d = cached_vision_tokens
    if vision_2d.dim() == 3:
        vision_2d = vision_2d[0]                              # [256, H]
    inputs_embeds = text_embeds.clone()
    inputs_embeds[0, vision_positions, :] = vision_2d.to(inputs_embeds.dtype).to(device)

    return inputs_embeds, attention_mask, None
