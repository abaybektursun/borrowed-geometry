# GPU policy: B200 first (newest = most price-efficient), H200 fallback.
"""Modal app — W4 Delta-Crosscoder: ADJUDICATE re-weighting vs new features.

The instrument the frozen text-SAE (modal_pg_w4.py) structurally cannot be. W4's
Gemma-Scope lens runs a FROZEN text SAE on PG2-LM activations: any genuinely NEW
multimodal feature lives in its FVU≈0.39 residual, invisible as a latent, and the
"emergent" count there failed the C4 width-stability control. A crosscoder TRAINED on
BEFORE+AFTER activations (BatchTopK + delta loss, 2603.04426; sparsity-artefact caveat
2504.02922) CAN represent and detect new features. This run signs (or refutes) the
synthesis "HOW (W4) — re-weighting, not new" headline.

THE PAIRED CONTRAST (spec §1):
  AFTER  = PG2-3b-pt-224 model.language_model residual at layer L.
  BEFORE = the SAME PaliGemma forward with the decoder reset to base gemma-2-2b
           (contrast_a1._lm_swap_state_dict — the W3 leak-gated build: vision_tower +
           projector + extended-vocab embeddings KEPT; only the 26 decoder layers + final
           norm reset to base Gemma2). So BOTH process identical multimodal image-token
           inputs; only the decoder weights differ. Activations are PAIRED per token.

Pipeline (per residual layer L):
  1. HARVEST paired (before, after) LM residuals on multimodal probes (RefCOCO + TextVQA,
     real image tokens), forward-condition parity (C2). Build a (N, 2, d_model) tensor.
  2. TRAIN a BatchTopKCrossCoder (jkminder/dictionary_learning) on the paired stack, for
     >=2 seeds (N2 method-seed). Classify each latent shared/emergent/lost by the
     relative decoder-norm strength r = ||W_dec[after]|| / (||W_dec[before]||+||W_dec[after]||).
  3. N4 SHUFFLE NULL: break the before/after pairing (shuffle the after rows vs before),
     retrain, recompute the emergent fraction — the achievable null a crosscoder
     manufactures with NO genuine model difference.
  4. §2.2 DIRECT-ACTIVATION CROSS-CHECK: project each after-only latent's AFTER decoder
     direction onto BEFORE activations → confirm genuine absence (guard shrinkage). FDR.
  5. VERDICT per layer (delta_crosscoder.adjudicate): emergent ≫ null + seed-survived +
     cross-check-survived → INSTALLS NEW FEATURES; else RE-WEIGHTING.

Discipline (CLAUDE.md / spec hard rules):
  * NEVER run model compute locally — Modal B200/H200, --detach for the long harvest+train.
  * NEVER try/except to hide errors — lib/shape mismatch RAISES.
  * Delta-Crosscoder / BatchTopK, never vanilla-L1.
  * NEVER spin — emergent must survive seed + shuffle + cross-check or it is an artefact.
  * Commit nothing to git. New file only. Distinct output /vol/results/w4_crosscoder/.

Run:
    modal run -m infra.modal_pg_w4_crosscoder::smoke      # lib import + swap + paired-shape
    modal run --detach -m infra.modal_pg_w4_crosscoder::w4cc   # full harvest+train+adjudicate
"""
from __future__ import annotations

import json
import os

import modal

from infra.image_base import vla_image_base
from infra.modal_pg import HF_ENV, VOLUMES, _set_jit_cache, hf_secret

APP_NAME = "pg-w4-crosscoder"

# --- OWN image: research stack + the maintained crosscoder library --------------
# jkminder/dictionary_learning (science-of-finetuning fork) = the CrossCoder +
# BatchTopKCrossCoder + BatchTopKCrossCoderTrainer + trainSAE implementation behind
# 2504.02922 / 2603.04426. Its pyproject pins nnsight>=0.4,<0.6 which CONFLICTS with the
# shared image's nnsight==0.7.0; we install --no-deps because the crosscoder path uses
# NONE of nnsight (we harvest via our own ResidualHarvest forward hooks and train via
# trainSAE on plain tensors). einops+datasets are already installed below; we add the
# only remaining lib deps (zstandard, tqdm) explicitly. Reported per the spec.
#
# Built from vla_image_base() (NOT the shared research_image) so the crosscoder build
# step runs BEFORE add_local_dir (Modal forbids build steps after add_local_*). The pip
# layer mirrors modal_pg.research_image so heavy torch/transformers layers cache-share;
# the shared image file is NOT edited (spec hard rule 5).
CROSSCODER_REPO = "git+https://github.com/jkminder/dictionary_learning.git"
crosscoder_image = (
    vla_image_base()
    .pip_install(
        "huggingface_hub==1.16.1",
        "nnsight==0.7.0",
        "datasets==4.8.5",
        "scikit-learn==1.8.0",
        "scipy==1.17.1",
        "einops==0.8.2",
        "zstandard",
        "tqdm",
        "wandb",                               # training.py imports wandb at module top (we pass use_wandb=False)
    )
    .apt_install("git")                        # debian_slim has no git; needed for git+https
    .run_commands(f"pip install --no-deps {CROSSCODER_REPO}")
    .env(HF_ENV)
    .add_local_dir("infra", "/repo/infra")     # MUST be last (Modal restriction)
)

app = modal.App(APP_NAME, secrets=[hf_secret])

# --- frozen W4-crosscoder configuration (recorded in the result manifest) -------

# Residual layers: prioritise lower/mid LM (L5, L12) where W4/W5 place the rewrite,
# plus L20 (the W5 read-out site). Gemma 2 2B has 26 layers; all three are < 26.
LAYERS = (5, 12, 20)

# Multimodal probes (real image tokens) — VERBATIM the W4 MM_PROBES so the harvest
# regime matches the lens result it adjudicates. RefCOCO is the cleanest LM-installed
# capability (A1: base LM = FLOOR on RefCOCO), TextVQA adds OCR-VQA.
MM_PROBES = (
    {"task": "refcoco", "dataset": "lmms-lab/RefCOCO", "split": "testA",
     "prompt_fmt": "detect {expr}\n", "expr_keys": ("answer", "sentences", "sent"),
     "n_images": 384},
    {"task": "textvqa", "dataset": "lmms-lab/textvqa", "split": "validation",
     "prompt_fmt": "answer en {q}\n", "q_key": "question", "n_images": 384},
)

# Crosscoder dictionary + BatchTopK trainer config (2603.04426 regime). d_model=2304
# for Gemma-2-2B; dict_size = expansion × d_model. k = BatchTopK active latents/token
# (the canonical Gemma-Scope L0 band is ~70-100; we use k=100). num_layers=2 (before,after).
DICT_EXPANSION = 16                  # dict_size = 16 × 2304 ≈ 36864 (16× expansion, standard)
BATCHTOPK_K = 100                    # active latents per token (BatchTopK budget)
CC_LR = 1e-4                         # default crosscoder LR (paper regime)
CC_TRAIN_STEPS = 4000                # gradient steps over the harvested paired stream
CC_BATCH = 2048                      # tokens per crosscoder step
CC_SEEDS = (0, 1)                    # N2 method-seed: ≥2 crosscoder seeds
WARMUP_STEPS = 500

# Adjudication gates.
FDR_Q = 0.05
CROSSCHECK_N_PERM = 1000             # permutation reps for the direct-activation cross-check
CROSSCHECK_MAX_CANDIDATES = 256      # cap the after-only set fed to the cross-check (sorted by r)
SEED = 1337


# ===========================================================================
# Build the multimodal BEFORE (decoder-reset PG2) and AFTER (PG2) — the W3 build.
# ===========================================================================

def _build_before_after(device):
    """Return (pg_after, pg_before, proc, paths, image_token_index).

    AFTER  = PG2-3b-pt-224 as loaded.
    BEFORE = a SECOND PG2 with its decoder (26 layers + final norm) reset to base
             gemma-2-2b via contrast_a1._lm_swap_state_dict; vision_tower + projector +
             extended-vocab embed_tokens/lm_head KEPT (the leak-gated W3 build). Both run
             the SAME multimodal forward; only the decoder weights differ.

    Fail-loud gates: the swapped decoder must DIFFER from PG; vision_tower + projector +
    embed_tokens must be BITWISE-IDENTICAL to PG (no leak); a forward is finite.
    """
    import numpy as np
    import torch
    from PIL import Image
    from transformers import (
        AutoModelForCausalLM, PaliGemmaForConditionalGeneration, PaliGemmaProcessor,
    )

    from infra.pg.contrast_a1 import L0_GEMMA_REPO, _lm_swap_state_dict
    from infra.pg.entities import ENTITIES, resolve_submodule_paths

    repo = ENTITIES["PG"].repo_id
    proc = PaliGemmaProcessor.from_pretrained(repo)

    # AFTER — PG2 as released.
    pg_after = PaliGemmaForConditionalGeneration.from_pretrained(
        repo, torch_dtype=torch.bfloat16, device_map=device, attn_implementation="sdpa",
    ).eval()
    paths = resolve_submodule_paths(pg_after)
    image_token_index = getattr(pg_after.config, "image_token_index", None)
    if image_token_index is None:
        raise RuntimeError(
            f"PG2 config has no image_token_index; cannot locate image-token positions. "
            f"config keys: {sorted(vars(pg_after.config).keys())}")

    # BEFORE — a second PG2 with the decoder reset to base Gemma2 (the W3 build).
    pg_before = PaliGemmaForConditionalGeneration.from_pretrained(
        repo, torch_dtype=torch.bfloat16, device_map=device, attn_implementation="sdpa",
    ).eval()
    lm_before = pg_before.get_submodule(paths["language_model"])

    # Snapshot PG-original decoder + the non-swapped submodules for the leak gate.
    pg_lm_orig = {k: v.detach().clone().cpu() for k, v in lm_before.state_dict().items()}
    proj_orig = {k: v.detach().clone().cpu()
                 for k, v in pg_before.get_submodule(paths["multi_modal_projector"]).state_dict().items()}
    vt_orig = {k: v.detach().clone().cpu()
               for k, v in pg_before.get_submodule(paths["vision_tower"]).state_dict().items()}

    g2 = AutoModelForCausalLM.from_pretrained(
        L0_GEMMA_REPO, revision=ENTITIES["L0"].revision, torch_dtype=torch.bfloat16,
        device_map="cpu", attn_implementation="eager")
    # PG's language_model is the Gemma2 DECODER (Gemma2Model); g2.model is the matching
    # standalone decoder (g2 = Gemma2ForCausalLM carries a `model.` prefix + lm_head).
    new_lm_sd, linfo = _lm_swap_state_dict(lm_before.state_dict(), g2.model.state_dict())
    new_lm_sd = {k: v.to(device) for k, v in new_lm_sd.items()}
    missing, unexpected = lm_before.load_state_dict(new_lm_sd, strict=True)
    assert not missing and not unexpected, (
        f"BEFORE LM load_state_dict not strict-clean: missing={missing} unexpected={unexpected}")
    del g2
    torch.cuda.empty_cache()

    # --- build-time gates (fail loud) ---
    def _maxdelta(now_sd, orig):
        m = 0.0
        for k in orig:
            m = max(m, (now_sd[k].detach().cpu().float() - orig[k].float()).abs().max().item())
        return m

    def _identical(now_sd, orig):
        if set(now_sd) != set(orig):
            return False, sorted(set(now_sd) ^ set(orig))[:8]
        bad = [k for k in orig if not torch.equal(now_sd[k].detach().cpu(), orig[k])]
        return len(bad) == 0, bad[:8]

    lm_now = {k: v for k, v in lm_before.state_dict().items()}
    # decoder layers must DIFFER; embed_tokens/lm_head KEPT identical.
    dec_keys = [k for k in pg_lm_orig if "embed_tokens" not in k and "lm_head" not in k]
    dec_delta = max(
        (lm_now[k].detach().cpu().float() - pg_lm_orig[k].float()).abs().max().item()
        for k in dec_keys)
    assert dec_delta > 0.0, f"BEFORE decoder is bitwise-equal to PG (swap did nothing). max|Δ|={dec_delta}"
    emb_keys = [k for k in pg_lm_orig if "embed_tokens" in k or "lm_head" in k]
    for k in emb_keys:
        assert torch.equal(lm_now[k].detach().cpu(), pg_lm_orig[k]), (
            f"BEFORE embed/lm_head key {k} changed — must be KEPT (extended-vocab interface).")
    # vision_tower + projector must be PG-identical (no leak).
    vt_id, vt_bad = _identical(
        {k: v for k, v in pg_before.get_submodule(paths["vision_tower"]).state_dict().items()}, vt_orig)
    assert vt_id, f"LEAK: BEFORE vision_tower changed (must be PG-identical). {vt_bad}"
    proj_id, proj_bad = _identical(
        {k: v for k, v in pg_before.get_submodule(paths["multi_modal_projector"]).state_dict().items()}, proj_orig)
    assert proj_id, f"LEAK: BEFORE projector changed (must be PG-identical). {proj_bad}"

    # forward finiteness on one VQA item (both models).
    img = Image.fromarray(np.full((224, 224, 3), 128, dtype=np.uint8))
    inp = proc(text="answer en what color is this?\n", images=img, return_tensors="pt")
    moved = {k: (v.to(device).to(torch.bfloat16) if k == "pixel_values" else v.to(device))
             for k, v in inp.items() if torch.is_tensor(v)}
    with torch.inference_mode():
        oa = pg_after(**moved); ob = pg_before(**moved)
    assert torch.isfinite(oa.logits).all() and torch.isfinite(ob.logits).all(), \
        "Non-finite logits from before/after on a VQA item."

    gate = {
        "lm_swap_info": linfo,
        "decoder_max_abs_delta_vs_PG": dec_delta,
        "embed_lm_head_kept_identical": True,
        "vision_tower_PG_identical": vt_id,
        "projector_PG_identical": proj_id,
        "forward_finite_before": bool(torch.isfinite(ob.logits).all()),
        "forward_finite_after": bool(torch.isfinite(oa.logits).all()),
    }
    return pg_after, pg_before, proc, paths, image_token_index, gate


# ===========================================================================
# Multimodal probe batch (image tokens) — mirrors modal_pg_w4._build_mm_batch.
# ===========================================================================

def _mm_expr(row, probe) -> str:
    if probe["task"] == "refcoco":
        for k in probe["expr_keys"]:
            if k in row and row[k]:
                v = row[k]
                if isinstance(v, str):
                    return probe["prompt_fmt"].format(expr=v)
                if isinstance(v, list) and v:
                    expr = (v[0].get("raw") or v[0].get("sent") or next(iter(v[0].values()))) \
                        if isinstance(v[0], dict) else v[0]
                    return probe["prompt_fmt"].format(expr=expr)
        raise RuntimeError(f"refcoco row missing expr; keys={sorted(row.keys())}")
    if probe["task"] == "textvqa":
        return probe["prompt_fmt"].format(q=row[probe["q_key"]])
    raise RuntimeError(f"unknown probe task {probe['task']}")


def _build_mm_batch(proc, image_token_index, device):
    """Load probe images+prompts, run the processor (auto-prepends image tokens), build
    position masks. Returns input_ids/attn/pixel_values + is_image/is_text_keep + a
    content-hash held-out split (sha1(image_bytes) first nibble < 4 ≈ 25%)."""
    import hashlib
    import torch
    from datasets import load_dataset

    images, prompts, is_held = [], [], []
    for probe in MM_PROBES:
        ds = load_dataset(probe["dataset"], split=probe["split"], streaming=True)
        n = 0
        for row in ds:
            img = row["image"]
            if img is None:
                continue
            img = img.convert("RGB")
            prompts.append(_mm_expr(row, probe))
            images.append(img)
            h = int(hashlib.sha1(img.tobytes()).hexdigest()[0], 16)
            is_held.append(h < 4)
            n += 1
            if n >= probe["n_images"]:
                break
        if n < probe["n_images"]:
            raise RuntimeError(f"{probe['task']}: only {n}/{probe['n_images']} images.")

    enc = proc(text=prompts, images=images, return_tensors="pt", padding="longest")
    enc["pixel_values"] = enc["pixel_values"].to(torch.bfloat16)
    input_ids = enc["input_ids"]
    attn = enc["attention_mask"]
    is_image = (input_ids == image_token_index)
    is_text_keep = attn.bool() & (~is_image)
    held_ex = torch.tensor(is_held, dtype=torch.bool)
    held_tok = held_ex[:, None].expand_as(input_ids)
    return {
        "input_ids": input_ids.to(device), "attention_mask": attn.to(device),
        "pixel_values": enc["pixel_values"].to(device),
        "is_image": is_image.to(device), "is_text_keep": is_text_keep.to(device),
        "held_out": held_tok.to(device),
        "n_examples": len(prompts),
    }


# ===========================================================================
# Paired residual harvest at one layer: run BOTH models on the SAME batch, hook L,
# collect matched (n_tokens, d_model) before/after activation matrices + an image mask.
# ===========================================================================

def _harvest_paired_layer(pg_after, pg_before, layer_idx, mm_batch, device,
                          keep_image=True, keep_text=True):
    """Forward both models micro-batched, hook the LM decoder layer L residual on each,
    keep (image | text-keep) positions. Returns (acts_before, acts_after, is_image, held)
    as float32 CPU tensors, row-aligned (token i is the SAME token in both models).

    Both models share input_ids/pixel_values, so the kept-token sequence is identical →
    perfect pairing. We run AFTER and BEFORE on the SAME micro-batch back-to-back."""
    import torch
    from infra.pg.gemma_scope import ResidualHarvest, resolve_gemma2_layers

    # resolve decoder layer ModuleLists for each model.
    a_layers = resolve_gemma2_layers(pg_after.model.language_model)
    b_layers = resolve_gemma2_layers(pg_before.model.language_model)

    ii = mm_batch["input_ids"]; am = mm_batch["attention_mask"]; pv = mm_batch["pixel_values"]
    is_image = mm_batch["is_image"]; is_text_keep = mm_batch["is_text_keep"]; held = mm_batch["held_out"]

    keep_mask = torch.zeros_like(is_image, dtype=torch.bool)
    if keep_image:
        keep_mask |= is_image
    if keep_text:
        keep_mask |= is_text_keep

    MICRO = 4
    bef_chunks, aft_chunks, img_chunks, held_chunks = [], [], [], []
    with ResidualHarvest(a_layers, layer_idx) as ha, ResidualHarvest(b_layers, layer_idx) as hb:
        for s in range(0, ii.shape[0], MICRO):
            ids = ii[s:s+MICRO]; a_ = am[s:s+MICRO]; p_ = pv[s:s+MICRO]
            km = keep_mask[s:s+MICRO].reshape(-1)
            with torch.inference_mode():
                pg_after(input_ids=ids, attention_mask=a_, pixel_values=p_)
            acts_a = ha.captured.reshape(-1, ha.captured.shape[-1])[km].float().cpu()
            with torch.inference_mode():
                pg_before(input_ids=ids, attention_mask=a_, pixel_values=p_)
            acts_b = hb.captured.reshape(-1, hb.captured.shape[-1])[km].float().cpu()
            if acts_a.shape != acts_b.shape:
                raise RuntimeError(
                    f"paired shape mismatch at L{layer_idx}: after {acts_a.shape} before {acts_b.shape}")
            aft_chunks.append(acts_a); bef_chunks.append(acts_b)
            img_chunks.append(is_image[s:s+MICRO].reshape(-1)[km].cpu())
            held_chunks.append(held[s:s+MICRO].reshape(-1)[km].cpu())
    acts_before = torch.cat(bef_chunks, 0)
    acts_after = torch.cat(aft_chunks, 0)
    is_img = torch.cat(img_chunks, 0)
    held_tok = torch.cat(held_chunks, 0)
    return acts_before, acts_after, is_img, held_tok


# ===========================================================================
# Train ONE BatchTopK crosscoder on a paired (N, 2, d) stack → return the trained ae.
# ===========================================================================

def _train_crosscoder(acts_before, acts_after, layer_idx, seed, device,
                      shuffle_pairing=False, dict_size_override=None):
    """Train a BatchTopKCrossCoder on the paired activation stack.

    acts_before / acts_after: (N, d_model) row-aligned (token i paired). When
    shuffle_pairing=True (N4 null) we permute the AFTER rows against BEFORE → the
    pairing carries NO genuine before→after structure, so any "emergent" fraction the
    crosscoder reports is the manufactured null.

    dict_size_override: C4 ≥3-widths control. When None (default), the dictionary width
    is DICT_EXPANSION × d_model (the established 16× run, dict_size=36864). When set to an
    explicit int (e.g. 32768, 65536), it OVERRIDES the expansion to test whether the
    emergent=0 verdict is width-robust — a wider AE has more capacity to carve a rare
    after-only direction, the single most width-sensitive quantity in this toolkit.

    Feeds shuffled minibatches of shape (CC_BATCH, 2, d_model) to trainSAE. Returns the
    trained ae (BatchTopKCrossCoder) on CPU + the realised train config."""
    import numpy as np
    import torch
    from dictionary_learning.trainers.crosscoder import BatchTopKCrossCoderTrainer
    from dictionary_learning.training import trainSAE

    g = torch.Generator().manual_seed(seed)
    if shuffle_pairing:
        perm = torch.randperm(acts_after.shape[0], generator=g)
        acts_after = acts_after[perm]

    N, d = acts_before.shape
    stack = torch.stack([acts_before, acts_after], dim=1)        # (N, 2, d)
    if stack.shape[1] != 2:
        raise RuntimeError(f"crosscoder stack must be (N,2,d); got {stack.shape}")
    dict_size = int(dict_size_override) if dict_size_override is not None else DICT_EXPANSION * d

    # Activation-normalisation stats (the trainer's target_rms path expects per-layer
    # mean/std; the crosscoder normalises internally). Pass per-layer mean+std.
    act_mean = stack.mean(0)                                     # (2, d)
    act_std = stack.std(0).clamp_min(1e-6)                       # (2, d)

    # Minibatch iterator: deterministic shuffled (CC_BATCH, 2, d) blocks for CC_TRAIN_STEPS.
    def data_iter():
        idx_g = torch.Generator().manual_seed(seed + 1)
        for _ in range(CC_TRAIN_STEPS):
            idx = torch.randint(0, N, (CC_BATCH,), generator=idx_g)
            yield stack[idx]

    trainer_cfg = {
        "trainer": BatchTopKCrossCoderTrainer,
        "steps": CC_TRAIN_STEPS,
        "activation_dim": d,
        "dict_size": dict_size,
        "k": BATCHTOPK_K,
        "layer": layer_idx,
        "lm_name": "gemma-2-2b__paligemma2-3b-pt",
        "num_layers": 2,
        "lr": CC_LR,
        "warmup_steps": WARMUP_STEPS,
        "seed": seed,
        "device": device,
        "wandb_name": f"deltacc_L{layer_idx}_s{seed}{'_shuf' if shuffle_pairing else ''}",
        "activation_mean": act_mean.to(device),
        "activation_std": act_std.to(device),
    }
    ae = trainSAE(
        data=data_iter(),
        trainer_config=trainer_cfg,
        steps=CC_TRAIN_STEPS,
        use_wandb=False,
        dtype=torch.float32,
    )
    ae = ae.to("cpu")
    cfg = {"dict_size": dict_size, "activation_dim": d, "k": BATCHTOPK_K,
           "steps": CC_TRAIN_STEPS, "lr": CC_LR,
           "expansion": (dict_size / d),  # realised expansion (=DICT_EXPANSION when no override)
           "dict_size_overridden": dict_size_override is not None,
           "n_paired_tokens": int(N), "shuffle_pairing": shuffle_pairing}
    return ae, cfg


# ===========================================================================
# Encode a trained crosscoder over the paired stack → per-latent fire rates.
# Shared code (use_threshold) + per-model decoupled fire rate (which model drives it).
# ===========================================================================

def _code_stats(ae, acts_before, acts_after, device):
    """Run the trained crosscoder encode over the paired stack to get per-latent firing
    frequency. Returns a CodeAccumulator (shared + per-model fire rates).

    shared code = ae.encode(stack)  (the BatchTopK code shared across both layers).
    per-model fire = encode a stack where ONLY one model's half is real and the other is
    zeroed — isolates which model's activation drives the latent (a 2nd emergent signal
    independent of the decoder-norm classifier)."""
    import torch
    from infra.pg.delta_crosscoder import new_code_accumulator, update_code_accumulator

    N, d = acts_before.shape
    acc = new_code_accumulator(ae.dict_size if hasattr(ae, "dict_size") else ae.decoder.weight.shape[1])
    MICRO = 4096
    ae = ae.to(device).eval()
    zeros = None
    with torch.inference_mode():
        for s in range(0, N, MICRO):
            b = acts_before[s:s+MICRO].to(device)
            a = acts_after[s:s+MICRO].to(device)
            if zeros is None or zeros.shape[0] != b.shape[0]:
                zeros = torch.zeros_like(b)
            stack = torch.stack([b, a], dim=1)               # (n, 2, d)
            stack_b = torch.stack([b, zeros], dim=1)         # before-only
            stack_a = torch.stack([zeros, a], dim=1)         # after-only
            code_shared = ae.encode(stack).cpu().numpy()
            code_before = ae.encode(stack_b).cpu().numpy()
            code_after = ae.encode(stack_a).cpu().numpy()
            update_code_accumulator(acc, code_shared, code_before, code_after)
    ae = ae.to("cpu")
    return acc


def _fvu(ae, acts_before, acts_after, device):
    """Crosscoder reconstruction quality on a token sample (closes the critic's FVU
    blind spot): FVU = Σ‖x−recon‖² / Σ‖x−mean‖² per stream. A degenerate AE → FVU≈1;
    an emergent=0 verdict is only meaningful when FVU is well below 1."""
    import numpy as np
    import torch
    N = acts_before.shape[0]
    ntok = min(20000, N)
    sel = np.random.default_rng(SEED).choice(N, ntok, replace=False)
    b = acts_before[sel].to(device)
    a = acts_after[sel].to(device)
    stack = torch.stack([b, a], dim=1)
    ae = ae.to(device).eval()
    with torch.inference_mode():
        recon = ae.decode(ae.encode(stack))

    def _f(x, xr):
        num = ((x - xr) ** 2).sum().item()
        den = ((x - x.mean(0, keepdim=True)) ** 2).sum().item()
        return (num / den) if den > 0 else float("nan")
    return {"fvu_before": _f(stack[:, 0], recon[:, 0]),
            "fvu_after": _f(stack[:, 1], recon[:, 1]), "n_tokens": int(ntok)}


# ===========================================================================
# GPU run — full W4 Delta-Crosscoder adjudication across layers.
# ===========================================================================

@app.function(image=crosscoder_image, volumes=VOLUMES, gpu=["B200", "H200"], timeout=10 * 3600)
def run_w4cc(dict_size: int | None = None) -> dict:
    """dict_size: C4 ≥3-widths control. None → established 16× run (dict_size=36864).
    An explicit int (32768, 65536) overrides the expansion at EVERY crosscoder train
    (both real seeds + both shuffle-null seeds) so the emergent fraction, FVU, null and
    relnorm histogram are all reported at that fixed width."""
    os.chdir("/repo")
    _set_jit_cache()
    import numpy as np
    import torch

    from infra.pg import delta_crosscoder as DC

    device = "cuda"
    gpu = torch.cuda.get_device_name(0)
    print(f"[W4CC] gpu={gpu} torch={torch.__version__} dict_size_override={dict_size}")
    import dictionary_learning as _dl
    cc_ver = getattr(_dl, "__version__", "unknown")
    print(f"[W4CC] dictionary_learning version={cc_ver}")

    # --- build before/after + probe batch (once) ---
    pg_after, pg_before, proc, paths, img_tok, swap_gate = _build_before_after(device)
    print(f"[W4CC] swap_gate={json.dumps(swap_gate, default=str)}")
    mm_batch = _build_mm_batch(proc, img_tok, device)
    print(f"[W4CC] mm batch: ids={tuple(mm_batch['input_ids'].shape)} "
          f"n_image_tok={int(mm_batch['is_image'].sum())} "
          f"n_text_keep={int(mm_batch['is_text_keep'].sum())} "
          f"held={int(mm_batch['held_out'].sum())}")

    out: dict = {
        "gpu": gpu, "torch": torch.__version__, "crosscoder_lib": "jkminder/dictionary_learning",
        "crosscoder_version": cc_ver,
        "dict_size_override": dict_size,
        "config": {
            "layers": LAYERS, "mm_probes": [dict(p) for p in MM_PROBES],
            "dict_expansion": DICT_EXPANSION, "dict_size_override": dict_size,
            "batchtopk_k": BATCHTOPK_K, "cc_lr": CC_LR,
            "cc_train_steps": CC_TRAIN_STEPS, "cc_batch": CC_BATCH, "cc_seeds": CC_SEEDS,
            "warmup_steps": WARMUP_STEPS, "fdr_q": FDR_Q,
            "relnorm_emergent_min": DC.RELNORM_EMERGENT_MIN, "relnorm_lost_max": DC.RELNORM_LOST_MAX,
            "crosscheck_n_perm": CROSSCHECK_N_PERM, "crosscheck_max_candidates": CROSSCHECK_MAX_CANDIDATES,
        },
        "swap_gate": swap_gate,
        "image_token_index": int(img_tok),
        "submodule_paths": paths,
        "layers": {},
    }

    for L in LAYERS:
        print(f"\n[W4CC] ===== LAYER {L} =====")
        acts_before, acts_after, is_img, held = _harvest_paired_layer(
            pg_after, pg_before, L, mm_batch, device)
        N, d = acts_before.shape
        print(f"[W4CC][L{L}] paired tokens N={N} d={d} img_frac={float(is_img.float().mean()):.3f}")

        # ---- N2: train >=2 real crosscoders (different seeds) ----
        cls_by_seed = []
        emergent_frac_by_seed = []
        seed_details = []
        first_ae = None
        first_stats = None
        for seed in CC_SEEDS:
            ae, cc_cfg = _train_crosscoder(acts_before, acts_after, L, seed, device,
                                           dict_size_override=dict_size)
            dec_w = ae.decoder.weight.detach().cpu().numpy()       # (2, dict, d)
            nb, na = DC.decoder_norms(dec_w)
            acc = _code_stats(ae, acts_before, acts_after, device)
            stats = DC.CrosscoderFeatureStats(
                norm_before=nb, norm_after=na,
                fire_before=acc.freq_before, fire_after=acc.freq_after)
            clres = DC.classify_features(stats)
            cls_by_seed.append(clres["class"])
            emergent_frac_by_seed.append(clres["emergent_fraction"])
            seed_details.append({
                "seed": seed, "counts": clres["counts"], "n_live": clres["n_live"],
                "emergent_fraction": clres["emergent_fraction"],
                "lost_fraction": clres["lost_fraction"],
                "cc_cfg": cc_cfg,
            })
            print(f"[W4CC][L{L} s{seed}] counts={clres['counts']} "
                  f"emergent_frac={clres['emergent_fraction']:.4f}")
            if first_ae is None:
                first_ae, first_stats, first_clres = ae, stats, clres

        seed_surv = DC.method_seed_survival(cls_by_seed)
        print(f"[W4CC][L{L}] N2 seed-survival mean_jaccard={seed_surv['mean_pairwise_jaccard']:.3f} "
              f"core={seed_surv['intersection_size']}")

        # ---- N4: shuffle-pairing null (one shuffled crosscoder per seed) ----
        shuffle_fracs = []
        for seed in CC_SEEDS:
            ae_s, _ = _train_crosscoder(acts_before, acts_after, L, seed, device,
                                        shuffle_pairing=True, dict_size_override=dict_size)
            dec_w_s = ae_s.decoder.weight.detach().cpu().numpy()
            nb_s, na_s = DC.decoder_norms(dec_w_s)
            acc_s = _code_stats(ae_s, acts_before, acts_after, device)
            stats_s = DC.CrosscoderFeatureStats(
                norm_before=nb_s, norm_after=na_s,
                fire_before=acc_s.freq_before, fire_after=acc_s.freq_after)
            cl_s = DC.classify_features(stats_s)
            shuffle_fracs.append(cl_s["emergent_fraction"])
            print(f"[W4CC][L{L} s{seed} SHUFFLE] emergent_frac={cl_s['emergent_fraction']:.4f}")
            del ae_s

        # ---- §2.2 direct-activation cross-check on the first seed's after-only set ----
        r = first_stats.rel_norm
        live = first_stats.live
        emergent_idx = np.where((first_clres["class"] == "emergent"))[0]
        # sort by r descending (most after-only first), cap for the permutation cost.
        emergent_idx = emergent_idx[np.argsort(-r[emergent_idx])][:CROSSCHECK_MAX_CANDIDATES]
        if emergent_idx.size > 0:
            dec_w0 = first_ae.decoder.weight.detach().cpu().numpy()    # (2, dict, d)
            after_dirs = dec_w0[DC.AFTER, emergent_idx, :]             # (n_cand, d)
            # subsample tokens for the projection (full N is large; 20k is plenty).
            ntok = min(20000, N)
            sel = np.random.default_rng(SEED).choice(N, ntok, replace=False)
            cc = DC.direct_activation_crosscheck(
                after_dirs,
                acts_before.numpy()[sel],
                acts_after.numpy()[sel],
                n_perm=CROSSCHECK_N_PERM, seed=SEED, fdr_q=FDR_Q)
            n_survive = cc["n_survive"]
            cross_summary = {
                "n_candidates": cc["n_candidates"], "n_survive": n_survive,
                "median_absence_ratio": float(np.median(cc["absence_ratio"])),
                "rand_ratio_median": cc["rand_ratio_median"],
                "frac_candidates_surviving": float(n_survive / cc["n_candidates"]),
            }
        else:
            n_survive, cross_summary = 0, {"n_candidates": 0, "n_survive": 0}
        print(f"[W4CC][L{L}] cross-check: {cross_summary}")

        # ---- per-layer verdict ----
        real_frac = float(np.mean(emergent_frac_by_seed))
        verdict = DC.adjudicate(
            real_fraction=real_frac,
            shuffle_fractions=shuffle_fracs,
            seed_survival=seed_surv,
            n_crosscheck_survive=n_survive,
            n_crosscheck_candidates=cross_summary.get("n_candidates", 0),
            seed_fractions=emergent_frac_by_seed,
        )
        print(f"[W4CC][L{L}] VERDICT={verdict['verdict']} "
              f"excess_over_null_max={verdict['emergent_vs_null']['excess_over_null_max']:.4f}")

        # Recon-quality (closes the critic's FVU blind spot) + rel-norm histogram
        # (threshold robustness) — emergent=0 is only meaningful from a crosscoder that reconstructs.
        fvu = _fvu(first_ae, acts_before, acts_after, device)
        print(f"[W4CC][L{L}] crosscoder FVU before={fvu['fvu_before']:.3f} after={fvu['fvu_after']:.3f}")

        out["layers"][str(L)] = {
            "n_paired_tokens": int(N), "d_model": int(d),
            "image_fraction": float(is_img.float().mean()),
            "crosscoder_fvu": fvu,
            "rel_norm_hist_seed0": first_clres["rel_norm_hist"],
            "seed_details": seed_details,
            "emergent_fraction_by_seed": emergent_frac_by_seed,
            "method_seed_survival": seed_surv,
            "shuffle_null_emergent_fractions": shuffle_fracs,
            "crosscheck": cross_summary,
            "verdict": verdict,
        }
        del first_ae, acts_before, acts_after
        torch.cuda.empty_cache()

    # --- program-level verdict ---
    layer_verdicts = {L: out["layers"][L]["verdict"]["verdict"] for L in out["layers"]}
    any_new = any(v == "INSTALLS_NEW_FEATURES" for v in layer_verdicts.values())
    out["program_verdict"] = {
        "per_layer": layer_verdicts,
        "headline": ("INSTALLS_NEW_FEATURES (≥1 layer has a genuine emergent population "
                     "surviving seed+shuffle+cross-check)" if any_new
                     else "RE_WEIGHTING (no layer shows a genuine emergent population "
                          "above the achievable null after the cross-check)"),
    }
    print(f"\n[W4CC] PROGRAM VERDICT: {out['program_verdict']['headline']}")
    return out


# ===========================================================================
# Smoke — verify the lib imports + the swap builds + paired shapes match. GPU.
# ===========================================================================

@app.function(image=crosscoder_image, volumes=VOLUMES, gpu=["B200", "H200"], timeout=3600)
def smoke_remote() -> dict:
    os.chdir("/repo")
    _set_jit_cache()
    import torch

    # 1) crosscoder lib imports.
    import dictionary_learning as _dl
    from dictionary_learning.dictionary import BatchTopKCrossCoder, CrossCoder  # noqa: F401
    from dictionary_learning.trainers.crosscoder import BatchTopKCrossCoderTrainer  # noqa: F401
    from dictionary_learning.training import trainSAE  # noqa: F401
    cc_ver = getattr(_dl, "__version__", "unknown")

    # 2) construct a tiny BatchTopKCrossCoder + one forward to confirm the (B,2,d) API.
    d = 2304
    ae = BatchTopKCrossCoder(activation_dim=d, dict_size=4096, num_layers=2, k=32)
    x = torch.randn(8, 2, d)
    code = ae.encode(x)
    recon = ae.decode(code)
    dec_w = ae.decoder.weight
    assert tuple(dec_w.shape) == (2, 4096, d), dec_w.shape
    assert tuple(recon.shape) == (8, 2, d), recon.shape

    # 3) build before/after + a tiny paired harvest at L12 to confirm shapes match.
    device = "cuda"
    pg_after, pg_before, proc, paths, img_tok, swap_gate = _build_before_after(device)
    mm = _build_mm_batch(proc, img_tok, device)
    ab, aa, is_img, held = _harvest_paired_layer(pg_after, pg_before, 12, mm, device)

    return {
        "crosscoder_version": cc_ver,
        "code_shape": list(code.shape),
        "decoder_weight_shape": list(dec_w.shape),
        "swap_gate": swap_gate,
        "paired_before_shape": list(ab.shape),
        "paired_after_shape": list(aa.shape),
        "shapes_match": list(ab.shape) == list(aa.shape),
        "n_image_tokens_kept": int(is_img.sum().item()),
        "image_token_index": int(img_tok),
        "submodule_paths": paths,
    }


# ===========================================================================
# Persist + local entrypoints.
# ===========================================================================

@app.function(image=crosscoder_image, volumes=VOLUMES, timeout=600, cpu=2.0)
def _persist(result: dict, out_path: str = "/vol/results/w4_crosscoder/delta_crosscoder.json") -> str:
    os.chdir("/repo")
    from pathlib import Path
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(result, indent=2, default=str))
    VOLUMES["/vol/results"].commit()
    return str(p)


@app.local_entrypoint()
def smoke():
    """Verify the crosscoder lib + the multimodal before/after swap + paired shapes."""
    print(json.dumps(smoke_remote.remote(), indent=2, default=str))


@app.local_entrypoint()
def w4cc():
    """Full W4 Delta-Crosscoder: harvest paired acts, train BatchTopK crosscoders (≥2
    seeds), N4 shuffle null + §2.2 cross-check, per-layer + program verdict."""
    res = run_w4cc.remote()
    path = _persist.remote(res)
    res["_saved_to"] = path
    print(json.dumps({k: v for k, v in res.items() if k != "layers"}, indent=2, default=str))
    print("\n=== PER-LAYER ADJUDICATION ===")
    for L, d in res["layers"].items():
        v = d["verdict"]
        print(f"L{L}: verdict={v['verdict']} "
              f"emergent_frac(seed-mean)={v['emergent_vs_null']['real_emergent_fraction']:.4f} "
              f"shuffle_null_max={v['emergent_vs_null']['shuffle_null_max']:.4f} "
              f"excess_over_null_max={v['emergent_vs_null']['excess_over_null_max']:.4f} "
              f"seed_jaccard={d['method_seed_survival']['mean_pairwise_jaccard']:.3f} "
              f"crosscheck_survive={d['crosscheck'].get('n_survive')}/{d['crosscheck'].get('n_candidates')}")
    print(f"\nPROGRAM VERDICT: {res['program_verdict']['headline']}")
    print(f"saved → {path}")


@app.local_entrypoint()
def w4cc_width(dict_size: int = 32768):
    """C4 ≥3-widths control. Re-run the FULL Delta-Crosscoder adjudication at an explicit
    dictionary width (default 32768; pass --dict-size 65536 for the largest). The 16×
    run (dict_size=36864) is the established point; this confirms whether emergent=0 is
    width-robust. Writes to /vol/results/w4_crosscoder_widths/delta_crosscoder_d{N}.json.

        modal run -m infra.modal_pg_w4_crosscoder::w4cc_width --dict-size 32768
        modal run -m infra.modal_pg_w4_crosscoder::w4cc_width --dict-size 65536
    """
    out_path = f"/vol/results/w4_crosscoder_widths/delta_crosscoder_d{dict_size}.json"
    res = run_w4cc.remote(dict_size=dict_size)
    path = _persist.remote(res, out_path=out_path)
    res["_saved_to"] = path
    print(json.dumps({k: v for k, v in res.items() if k != "layers"}, indent=2, default=str))
    print(f"\n=== PER-LAYER ADJUDICATION (dict_size={dict_size}) ===")
    for L, d in res["layers"].items():
        v = d["verdict"]
        fvu = d["crosscoder_fvu"]
        print(f"L{L}: verdict={v['verdict']} "
              f"FVU(b/a)={fvu['fvu_before']:.4f}/{fvu['fvu_after']:.4f} "
              f"emergent_frac(seed-mean)={v['emergent_vs_null']['real_emergent_fraction']:.4f} "
              f"shuffle_null_max={v['emergent_vs_null']['shuffle_null_max']:.4f} "
              f"excess_over_null_max={v['emergent_vs_null']['excess_over_null_max']:.4f} "
              f"seed_jaccard={d['method_seed_survival']['mean_pairwise_jaccard']:.3f} "
              f"crosscheck_survive={d['crosscheck'].get('n_survive')}/{d['crosscheck'].get('n_candidates')}")
    print(f"\nPROGRAM VERDICT: {res['program_verdict']['headline']}")
    print(f"saved → {path}")
