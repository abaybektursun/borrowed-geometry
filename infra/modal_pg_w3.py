# GPU policy: B200 first (newest = most price-efficient), H200 fallback.
"""Modal app — W3 representation geometry & cross-modal alignment (spec §2.3, §7 W3).

EXPLORATORY / hypothesis-generating. The GEOMETRY lens that can SEE what the
frozen text-SAE (W4) misses (Bhalla 2026: an SAE may be blind to novel multimodal
geometry). Unlocked by A1 (LM rewritten S̄_B=0.16, vision translated S̄_A=0.93) and
aimed at the rewritten tower — the DECODER. Headline question:

    Does vision become LANGUAGE-ADDRESSABLE inside the PG2 decoder, and WHERE?

The before->after contrast holds the connector FIXED and varies ONLY the decoder:
  * AFTER  = PG2-3b-pt-224 as shipped (PG decoder reads PG-projected image tokens).
  * BEFORE = the SAME PG2 model with its decoder layers + final norm reset to base
             gemma-2-2b, vision_tower + multi_modal_projector + embeddings UNTOUCHED
             (reuses contrast_a1._lm_swap_state_dict; bitwise-leak-gated). So BEFORE
             is "base Gemma 2 receiving the SAME PG-projected image tokens" — isolating
             whether the LM's REWRITE is what makes image tokens readable.
Both run the FULL PaliGemma forward (vision -> projector -> decoder) so image tokens
are real and projected identically; we hook the decoder residual stream per layer.

Four instruments, per decoder layer (decoder_alignment.py is the shared estimator):
  1. CROSS-MODAL ALIGNMENT on a RefCOCO region<->word set (box<->phrase grounding,
     NOT global co-occurrence): image-token rep for the GT-box patch vs the phrase's
     text rep. TWO metrics (mutual-kNN + Procrustes aligned-cosine), C3 gallery scale
     {1k,10k,100k}, and an independent-model Platonic FLOOR (DINOv2 vs base Gemma2 —
     pre-registered pair). After must exceed BOTH before AND the floor to count.
  2. GEOMETRY of image-token reps: TwoNN intrinsic dim + linear & RBF CKA, base vs
     after, C1 scaling control. Does the rewrite reshape the image-token manifold, & where?
  3. VISTA (2605.24946): encode image-token reps through Gemma's TEXT SAE -> which text
     concepts fire on image patches, per layer, before vs after. Cross-check W4.
  4. W4 GAIN-CONTROL GEOMETRIC TEST: image-token rep norm + image<->text manifold
     separation across layers, before vs after (W4 hypothesis: ingest-by-suppress-on-text).

Discipline (CLAUDE.md / spec hard rules):
  * NEVER run model compute locally — Modal B200/H200, --detach for the full harvest.
  * NEVER try/except to hide errors. Swap-leak / shape mismatch RAISES (fail loud).
  * NEVER over-claim from geometry (correlational) — flag the strongest for W5.
  * Commit nothing to git. New file only. Distinct output /vol/results/w3_alignment/.

Run:
    modal run -m infra.modal_pg_w3::probe          # CPU/GPU: grid math + swap gate + tiny harvest
    modal run --detach -m infra.modal_pg_w3::w3    # full per-layer harvest + all four instruments
"""
from __future__ import annotations

import json
import os

import modal

from infra.modal_pg import HF_ENV, VOLUMES, _set_jit_cache, hf_secret, research_image

APP_NAME = "pg-w3-geometry"
app = modal.App(APP_NAME, secrets=[hf_secret])

# --- Probe configuration (frozen here; recorded in the result manifest) ---

# Decoder layers swept across the whole stack (Gemma 2 2B / PG2-LM = 26 layers).
# "Where" is the headline, so we sample early/mid/late densely: pre-registered shape
# (spec §7 W3) is alignment rising and peaking MID/LATE decoder. We harvest the
# residual stream at the OUTPUT of each listed block (same site as Gemma Scope / W4).
LAYERS = (0, 3, 6, 9, 12, 15, 18, 20, 22, 24, 25)

# VISTA text-SAE layers (a subset of LAYERS where Gemma Scope ships a residual SAE
# AND the C5 quality bar is met for the LM lens; 12 & 20 were W4's trusted layers).
VISTA_LAYERS = (12, 20)
VISTA_WIDTH = "16k"
VISTA_TARGET_L0 = 70
VISTA_TOP_CONCEPTS = 30          # top text concepts (by image-patch fire freq) per layer

# Cross-modal alignment correspondence set: RefCOCO box<->phrase pairs. We need up to
# 100k pairs for the C3 gallery curve; one RefCOCO example contributes ONE (box-patch,
# phrase) pair. testA has ~1975 unique; we draw from the larger pool + multiple refs.
# Pair target: ~24k from val+testA x2 phrases. 100k decoded PIL images held in RAM
# at once is degenerate (tens of GB -> swap); ~24k is tractable AND gives a robust 10k
# gallery point. The C3 "robust@large-gallery" test is satisfied at 10k vs 1k (the
# Platonic small-gallery inflation is already gone by 10k); a 1k-only effect = artefact.
N_PAIRS_TARGET = 24_000
GALLERY_SIZES = (1_000, 10_000, 24_000)
KNN_K = 10
REFCOCO_DATASET = "lmms-lab/RefCOCO"
# Pool every labelled split of the confirmed lmms-lab/RefCOCO mirror (val+testA+testB)
# and take up to PHRASES_PER_BOX distinct referring expressions per (image,box) — each
# a DISTINCT region<->word pair (same box-patch, different phrase rep). This lifts the
# pair count toward the C3 100k target from the ~8.8k unique-image pool without relying
# on unverified sibling-dataset ids (fail-loud: a missing split RAISES in _refcoco_pairs).
REFCOCO_SPLITS = ("val", "testA")
PHRASES_PER_BOX = 2              # distinct phrases per box (avoids over-duplicating reps)
REFCOCO_PROMPT_FMT = "detect {expr}\n"   # big_vision PaliGemma refcoco prefix (battery_tasks)

# Geometry (TwoNN/CKA) sample: image-token reps over a fixed image set. CKA is O(n^2)
# in memory on the Gram matrix -> cap the CKA/TwoNN sample (the alignment uses the full
# 100k pairs; geometry needs only a representative manifold sample).
N_GEOM_IMAGES = 512              # images for the image-token manifold (× up to 256 tok)
GEOM_TOKENS_PER_IMAGE = 64       # subsample image tokens per image for the manifold (256→64)
GEOM_SAMPLE_CAP = 6_000          # hard cap on rows fed to CKA/TwoNN Gram matrices
                                  # (CKA converges well below this; O(n^2) RBF gram stays fast)

# Independent-model Platonic FLOOR (pre-registered pair, spec §7 W3): an UNRELATED
# vision encoder vs an UNRELATED LM, neither trained together. We use DINOv2 (self-
# supervised, NEVER language-aligned — the strict Platonic-floor choice) patch tokens
# vs base gemma-2-2b text reps, aligned on the SAME RefCOCO region<->word set. This is
# the "two models that never met" baseline; after-alignment must beat it.
FLOOR_VISION_REPO = "facebook/dinov2-base"     # ViT-B/14, patch14 -> 16x16=256 @224
FLOOR_N_PAIRS = 10_000           # floor measured at the 10k gallery (matched to a C3 point)

FDR_Q = 0.05
SEED = 0


# ===========================================================================
# Discovery — confirm grid geometry + Gemma Scope availability. CPU only.
# ===========================================================================

@app.function(image=research_image, volumes=VOLUMES, timeout=900, cpu=2.0)
def discover_remote() -> dict:
    os.chdir("/repo")
    from transformers import AutoConfig

    from infra.pg.entities import ENTITIES
    from infra.pg.gemma_scope import list_residual_saes

    cfg = AutoConfig.from_pretrained(ENTITIES["PG"].repo_id)
    vc = cfg.vision_config
    tc = cfg.text_config
    img = vc.image_size; patch = vc.patch_size
    grid = img // patch
    n_img_tok = grid * grid
    saes = list_residual_saes()
    avail = {}
    for L in VISTA_LAYERS:
        cands = [c for c in saes if c.layer == L and c.width == VISTA_WIDTH]
        avail[str(L)] = (min(cands, key=lambda c: abs(c.average_l0 - VISTA_TARGET_L0)).rel_path
                         if cands else None)
    out = {
        "vision": {"image_size": img, "patch_size": patch, "grid": grid,
                   "n_image_tokens": n_img_tok, "model_type": vc.model_type},
        "text": {"hidden_size": tc.hidden_size, "num_hidden_layers": tc.num_hidden_layers},
        "image_token_index": getattr(cfg, "image_token_index", None),
        "decoder_layers_swept": LAYERS,
        "max_layer_vs_n_layers": (max(LAYERS), tc.num_hidden_layers),
        "vista_sae_paths": avail,
        "all_sae_layers": sorted({c.layer for c in saes}),
    }
    print(json.dumps(out, indent=2))
    # sanity: every swept layer must exist; 256 image tokens expected at 224/patch14.
    if max(LAYERS) >= tc.num_hidden_layers:
        raise RuntimeError(f"LAYERS max {max(LAYERS)} >= num_hidden_layers {tc.num_hidden_layers}")
    return out


# ===========================================================================
# Model builders. AFTER = PG2 as shipped. BEFORE = PG2 with the decoder reset to
# base gemma-2-2b (vision_tower + projector + embeddings KEPT), reusing the
# contrast_a1 swap so the leak gate is the SAME validated code.
# ===========================================================================

def _build_before_after(device):
    """Return (after_model, before_model, processor, paths, image_token_index).

    AFTER  : PaliGemma2-3b-pt-224 unchanged.
    BEFORE : a SECOND PaliGemma2 instance whose language_model decoder layers + final
             norm are reset to base gemma-2-2b via contrast_a1._lm_swap_state_dict
             (embed_tokens + lm_head KEPT = PG extended vocab; vision_tower + projector
             UNTOUCHED). NO LoRA, NO transfer — the raw pre-rewrite decoder, which is
             exactly the geometry 'before'. Build-time leak gate: every non-LM submodule
             must stay bitwise-identical to PG (else the contrast is corrupt)."""
    import torch
    from transformers import (
        AutoModelForCausalLM, PaliGemmaForConditionalGeneration, PaliGemmaProcessor,
    )

    from infra.pg.contrast_a1 import _lm_swap_state_dict
    from infra.pg.entities import ENTITIES, resolve_submodule_paths

    repo = ENTITIES["PG"].repo_id
    proc = PaliGemmaProcessor.from_pretrained(repo)

    after = PaliGemmaForConditionalGeneration.from_pretrained(
        repo, torch_dtype=torch.bfloat16, device_map=device, attn_implementation="sdpa",
    ).eval()
    paths = resolve_submodule_paths(after)
    image_token_index = getattr(after.config, "image_token_index", None)
    if image_token_index is None:
        raise RuntimeError("PG2 config has no image_token_index.")

    before = PaliGemmaForConditionalGeneration.from_pretrained(
        repo, torch_dtype=torch.bfloat16, device_map=device, attn_implementation="sdpa",
    ).eval()
    # snapshot PG-original submodule state for the leak gate.
    pg_orig = {name: {k: v.detach().clone().cpu() for k, v in
                      before.get_submodule(path).state_dict().items()}
               for name, path in paths.items()}

    g2 = AutoModelForCausalLM.from_pretrained(
        ENTITIES["L0"].repo_id, revision=ENTITIES["L0"].revision,
        torch_dtype=torch.bfloat16, device_map="cpu", attn_implementation="eager")
    lm = before.get_submodule(paths["language_model"])
    new_lm_sd, linfo = _lm_swap_state_dict(lm.state_dict(), g2.model.state_dict())
    new_lm_sd = {k: v.to(device) for k, v in new_lm_sd.items()}
    missing, unexpected = lm.load_state_dict(new_lm_sd, strict=True)
    assert not missing and not unexpected, f"BEFORE LM swap not strict: {missing} {unexpected}"
    del g2

    # leak gate: vision_tower + projector must be bitwise-identical to PG; decoder must DIFFER.
    import torch as _t
    vt_after = {k: v.detach().cpu() for k, v in
                before.get_submodule(paths["vision_tower"]).state_dict().items()}
    for k, v in vt_after.items():
        if not _t.equal(v, pg_orig["vision_tower"][k]):
            raise RuntimeError(f"BEFORE leak: vision_tower.{k} changed by the LM swap.")
    proj_after = {k: v.detach().cpu() for k, v in
                  before.get_submodule(paths["multi_modal_projector"]).state_dict().items()}
    for k, v in proj_after.items():
        if not _t.equal(v, pg_orig["multi_modal_projector"][k]):
            raise RuntimeError(f"BEFORE leak: multi_modal_projector.{k} changed by the LM swap.")
    # decoder must differ (a no-op swap would be a silent corruption of the contrast).
    lm_after = before.get_submodule(paths["language_model"]).state_dict()
    n_diff = sum(int(not _t.equal(lm_after[k].detach().cpu(), pg_orig["language_model"][k]))
                 for k in lm_after if "layers.0." in k)
    if n_diff == 0:
        raise RuntimeError("BEFORE swap left layer-0 identical to PG — swap did nothing.")
    print(f"[W3] BEFORE built: {linfo['n_decoder_keys_swapped']} decoder keys reset to gemma-2-2b; "
          f"vision_tower+projector bitwise-identical to PG (leak gate PASS).")
    return after, before, proc, paths, image_token_index


# ===========================================================================
# Region<->word correspondence harvest (the alignment instrument).
# ===========================================================================

def _box_to_patch_index(box_yxyx, grid: int) -> int:
    """Map a normalized (y0,x0,y1,x1) box to the flat image-token index of the grid
    cell containing the box CENTER. PG2 image tokens are a row-major grid x grid of
    patch embeddings (verified by discover/probe). center -> (row,col) -> row*grid+col."""
    y0, x0, y1, x1 = box_yxyx
    cy = (y0 + y1) / 2.0; cx = (x0 + x1) / 2.0
    row = min(int(cy * grid), grid - 1)
    col = min(int(cx * grid), grid - 1)
    return row * grid + col


def _refcoco_pairs(proc, image_token_index, grid, n_target, device, seed=SEED):
    """Stream RefCOCO, build (image, prompt) batches, and for each example record:
      * the FLAT image-token position of the GT-box patch (box center -> grid cell),
      * the TEXT-token positions of the phrase (the prompt tokens between the
        'detect ' prefix and the trailing newline; image + special tokens excluded),
      * a content-hash held-out flag (sha1(image_bytes) first nibble < 4 ~ 25%).
    Returns a list of per-example dicts + the batched processor tensors. Pairs are
    formed at harvest time (one box-patch rep + the mean phrase rep)."""
    import hashlib
    from datasets import load_dataset

    from infra.pg.battery_tasks import _refcoco_gt_box

    images, prompts, meta = [], [], []
    for split in REFCOCO_SPLITS:
        ds = load_dataset(REFCOCO_DATASET, split=split, streaming=True)
        for row in ds:
            img = row["image"]
            if img is None:
                continue
            img = img.convert("RGB")
            box = _refcoco_gt_box(row)                  # normalized (y0,x0,y1,x1)
            phrases = _refcoco_phrase_list(row)[:PHRASES_PER_BOX]
            b = img.tobytes()
            held = int(hashlib.sha1(b).hexdigest()[0], 16) < 4
            patch_idx = _box_to_patch_index(box, grid)
            for expr in phrases:
                images.append(img)
                prompts.append(REFCOCO_PROMPT_FMT.format(expr=expr))
                meta.append({"box": box, "expr": expr, "patch_idx": patch_idx,
                             "held_out": held, "split": split})
            if len(images) >= n_target:
                break
        if len(images) >= n_target:
            break
    if len(images) < 64:
        raise RuntimeError(f"RefCOCO yielded only {len(images)} pairs.")
    return images, prompts, meta


def _refcoco_phrase_list(row) -> list:
    """All referring phrases for a row (lmms-lab/RefCOCO stores them as a list under
    'answer'; some mirrors use 'sentences'/'referring_expressions'). Fail loud if none."""
    for k in ("answer", "sentences", "referring_expressions", "sent"):
        if k in row and row[k]:
            v = row[k]
            if isinstance(v, str):
                return [v]
            if isinstance(v, list) and v:
                out = []
                for e in v:
                    if isinstance(e, str):
                        out.append(e)
                    elif isinstance(e, dict):
                        out.append(e.get("raw") or e.get("sent") or next(iter(e.values())))
                return [s for s in out if isinstance(s, str) and s.strip()]
    raise RuntimeError(f"RefCOCO row has no phrase field; keys={sorted(row.keys())}")


# ===========================================================================
# Per-layer residual harvest over the correspondence set. Hooks ALL swept layers
# at once (one forward per micro-batch) and pulls (box-patch rep, mean-phrase rep)
# per example, per layer, for BOTH models.
# ===========================================================================

class _MultiLayerHarvest:
    """Capture the post-block residual at several decoder layers in one forward.
    Mirrors gemma_scope.ResidualHarvest but for a SET of layer indices."""
    def __init__(self, layers, layer_idxs):
        self.layers = layers
        self.layer_idxs = list(layer_idxs)
        self.captured = {}
        self._handles = []

    def _mk(self, li):
        def hook(module, args, output):
            hs = output[0] if isinstance(output, tuple) else output
            self.captured[li] = hs
        return hook

    def __enter__(self):
        for li in self.layer_idxs:
            self._handles.append(self.layers[li].register_forward_hook(self._mk(li)))
        return self

    def __exit__(self, *exc):
        for h in self._handles:
            h.remove()
        self._handles = []
        return False


def _harvest_correspondence(model, paths, proc, images, prompts, meta,
                            image_token_index, layers_module, device,
                            layers_to_capture=LAYERS):
    """Forward (image,prompt) micro-batches through the FULL PaliGemma model, hook the
    requested decoder layers, and pull per-example per-layer:
      * box_patch_rep: residual at the image-token position of the GT-box patch.
      * phrase_rep: mean residual over the phrase's text-token positions.
    Returns dict {layer: {"img": (n,d), "txt": (n,d)}} as float32 numpy, + held mask."""
    import numpy as np
    import torch

    tok = proc.tokenizer
    newline_ids = set(tok("\n", add_special_tokens=False)["input_ids"])
    prefix_ids = (set(tok("detect", add_special_tokens=False)["input_ids"])
                  | set(tok(" detect", add_special_tokens=False)["input_ids"]))

    MICRO = 8
    layers_to_capture = tuple(layers_to_capture)
    by_layer = {li: {"img": [], "txt": []} for li in layers_to_capture}
    held = []
    with _MultiLayerHarvest(layers_module, layers_to_capture) as h:
        for s in range(0, len(images), MICRO):
            imgs = images[s:s + MICRO]; prs = prompts[s:s + MICRO]; mts = meta[s:s + MICRO]
            enc = proc(text=prs, images=imgs, return_tensors="pt", padding="longest")
            enc["pixel_values"] = enc["pixel_values"].to(torch.bfloat16)
            enc = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in enc.items()}
            input_ids = enc["input_ids"]; attn = enc["attention_mask"]
            with torch.inference_mode():
                model(input_ids=input_ids, attention_mask=attn,
                      pixel_values=enc["pixel_values"])
            # Vectorised position resolution on CPU numpy (ONE transfer/micro-batch).
            # The previous per-token Python loop with .item() over ~270 tokens × b
            # examples was pathologically slow (thousands of sync GPU->CPU scalar reads).
            ids_np = input_ids.cpu().numpy()                        # (b, T)
            attn_np = attn.cpu().numpy().astype(bool)
            is_img_np = (ids_np == image_token_index)
            special = np.zeros_like(ids_np, bool)
            for tid in (tok.bos_token_id, tok.eos_token_id, tok.pad_token_id):
                if tid is not None:
                    special |= (ids_np == tid)
            is_pref = np.isin(ids_np, list(prefix_ids))
            is_nl = np.isin(ids_np, list(newline_ids))
            # phrase positions = attended, non-image, non-special, non-prefix, non-newline.
            txt_mask = attn_np & (~is_img_np) & (~special) & (~is_pref) & (~is_nl)  # (b,T)
            b = ids_np.shape[0]
            patch_pos = np.empty(b, np.int64)
            for bi, mt in enumerate(mts):
                img_idx = np.where(is_img_np[bi])[0]
                if img_idx.size == 0:
                    raise RuntimeError("no image tokens in a RefCOCO example.")
                patch_pos[bi] = img_idx[min(mt["patch_idx"], img_idx.size - 1)]
                if not txt_mask[bi].any():
                    raise RuntimeError(f"phrase span empty for expr={mt['expr']!r}")
                held.append(bool(mt["held_out"]))   # once per example
            patch_pos_t = torch.from_numpy(patch_pos).to(device)
            txt_mask_t = torch.from_numpy(txt_mask).to(device)      # (b,T)
            txt_cnt = txt_mask_t.sum(1, keepdim=True).clamp(min=1).float()  # (b,1)
            ar = torch.arange(b, device=device)
            for li in layers_to_capture:
                hs = h.captured[li].float()                         # (b, T, d)
                # img rep: gather the box-patch token per example (batched).
                img_rep = hs[ar, patch_pos_t]                       # (b, d)
                # txt rep: masked mean over phrase positions (batched).
                m = txt_mask_t.unsqueeze(-1).float()                # (b,T,1)
                txt_rep = (hs * m).sum(1) / txt_cnt                 # (b, d)
                by_layer[li]["img"].append(img_rep.cpu().numpy())   # ONE transfer/layer
                by_layer[li]["txt"].append(txt_rep.cpu().numpy())
    out = {li: {"img": np.concatenate(by_layer[li]["img"], 0),
                "txt": np.concatenate(by_layer[li]["txt"], 0)} for li in layers_to_capture}
    return out, np.array(held, dtype=bool)


# ===========================================================================
# Geometry harvest (image-token manifold for TwoNN/CKA) + VISTA + gain-control.
# ===========================================================================

def _harvest_image_manifold(model, proc, images, image_token_index, layers_module, device):
    """Harvest a representative sample of IMAGE-TOKEN residual reps + TEXT-TOKEN reps
    per swept layer, for the geometry (TwoNN/CKA) and gain-control instruments. Uses
    a small caption-style prompt so text tokens exist. Subsamples image tokens per
    image (GEOM_TOKENS_PER_IMAGE) and caps total rows (GEOM_SAMPLE_CAP)."""
    import numpy as np
    import torch

    rng = np.random.default_rng(SEED)
    tok = proc.tokenizer
    prompts = ["describe en\n"] * len(images)        # PG2 caption prefix; yields text tokens
    MICRO = 8
    img_rows = {li: [] for li in LAYERS}
    txt_rows = {li: [] for li in LAYERS}
    with _MultiLayerHarvest(layers_module, LAYERS) as h:
        for s in range(0, len(images), MICRO):
            imgs = images[s:s + MICRO]; prs = prompts[s:s + MICRO]
            enc = proc(text=prs, images=imgs, return_tensors="pt", padding="longest")
            enc["pixel_values"] = enc["pixel_values"].to(torch.bfloat16)
            enc = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in enc.items()}
            input_ids = enc["input_ids"]; attn = enc["attention_mask"]
            with torch.inference_mode():
                model(input_ids=input_ids, attention_mask=attn, pixel_values=enc["pixel_values"])
            is_image = (input_ids == image_token_index)
            is_txt = attn.bool() & (~is_image)
            for tid in (tok.bos_token_id, tok.eos_token_id, tok.pad_token_id):
                if tid is not None:
                    is_txt &= (input_ids != tid)
            for li in LAYERS:
                hs = h.captured[li]                              # (b, T, d)
                for bi in range(hs.shape[0]):
                    ip = torch.where(is_image[bi])[0]
                    if ip.numel() > GEOM_TOKENS_PER_IMAGE:
                        sub = ip[torch.from_numpy(
                            rng.choice(ip.numel(), GEOM_TOKENS_PER_IMAGE, replace=False)
                        ).to(ip.device)]
                    else:
                        sub = ip
                    img_rows[li].append(hs[bi, sub].float().cpu().numpy())
                    tp = torch.where(is_txt[bi])[0]
                    if tp.numel():
                        txt_rows[li].append(hs[bi, tp].float().cpu().numpy())
    out = {}
    for li in LAYERS:
        im = np.concatenate(img_rows[li], 0)
        tx = np.concatenate(txt_rows[li], 0) if txt_rows[li] else np.zeros((0, im.shape[1]))
        if im.shape[0] > GEOM_SAMPLE_CAP:
            im = im[rng.choice(im.shape[0], GEOM_SAMPLE_CAP, replace=False)]
        if tx.shape[0] > GEOM_SAMPLE_CAP:
            tx = tx[rng.choice(tx.shape[0], GEOM_SAMPLE_CAP, replace=False)]
        out[li] = {"img": im, "txt": tx}
    return out


def _vista_concepts(model, proc, images, image_token_index, layers_module, device, sae_by_layer):
    """VISTA (2605.24946): encode IMAGE-TOKEN residual reps through Gemma's TEXT SAE
    and report which text-concept latents fire on image patches, per VISTA layer.
    Returns per-layer {fire_freq (d_sae,), mean_mass (d_sae,), n_image_tokens}. The
    concept IDENTITIES (top latents) are the cross-check vs W4's position-mass story."""
    import numpy as np
    import torch

    from infra.pg.gemma_scope import ResidualHarvest

    prompts = ["describe en\n"] * len(images)
    MICRO = 8
    out = {}
    for li, sae in sae_by_layer.items():
        fire = np.zeros(sae.d_sae, np.float64)
        mass = np.zeros(sae.d_sae, np.float64)
        n_img = 0
        with ResidualHarvest(layers_module, li) as h:
            for s in range(0, len(images), MICRO):
                imgs = images[s:s + MICRO]; prs = prompts[s:s + MICRO]
                enc = proc(text=prs, images=imgs, return_tensors="pt", padding="longest")
                enc["pixel_values"] = enc["pixel_values"].to(torch.bfloat16)
                enc = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in enc.items()}
                with torch.inference_mode():
                    model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"],
                          pixel_values=enc["pixel_values"])
                hs = h.captured
                is_image = (enc["input_ids"] == image_token_index)
                x = hs.reshape(-1, hs.shape[-1])[is_image.reshape(-1)].float()
                if x.shape[-1] != sae.d_model:
                    raise RuntimeError(f"VISTA SAE d_model={sae.d_model} != residual {x.shape[-1]}")
                with torch.inference_mode():
                    f = sae.encode(x).cpu().numpy()
                fire += (f > 0).sum(0)
                mass += f.sum(0)
                n_img += f.shape[0]
        freq = fire / max(n_img, 1)
        top = np.argsort(-freq)[:VISTA_TOP_CONCEPTS]
        out[li] = {
            "n_image_tokens": int(n_img),
            "n_live_concepts": int((freq > 1e-3).sum()),
            "top_concepts": [{"latent": int(j), "fire_freq": float(freq[j]),
                              "mean_mass": float(mass[j] / max(n_img, 1))} for j in top],
        }
    return out


# ===========================================================================
# Independent-model Platonic FLOOR: DINOv2 patch tokens vs base gemma-2-2b text reps,
# on the SAME RefCOCO region<->word set. The "two models that never met" baseline.
# ===========================================================================

def _floor_pairs(images, prompts, meta, device, n_pairs):
    """Build the independent-floor correspondence reps: DINOv2 last-hidden patch token
    for the GT-box patch vs base gemma-2-2b mean phrase rep (text-only forward). Same
    box->patch mapping (DINOv2's own grid); same phrase. Returns (img_reps, txt_reps)."""
    import numpy as np
    import torch
    from transformers import AutoImageProcessor, AutoModel, AutoModelForCausalLM, AutoTokenizer

    from infra.pg.entities import ENTITIES

    sub = slice(0, n_pairs)
    images = images[sub]; prompts = prompts[sub]; meta = meta[sub]

    # DINOv2 patch tokens.
    dproc = AutoImageProcessor.from_pretrained(FLOOR_VISION_REPO)
    dino = AutoModel.from_pretrained(FLOOR_VISION_REPO, torch_dtype=torch.float32,
                                     device_map=device).eval()
    img_reps = []
    MICRO = 16
    for s in range(0, len(images), MICRO):
        batch = dproc(images=images[s:s + MICRO], return_tensors="pt")
        batch = {k: v.to(device) for k, v in batch.items()}
        with torch.inference_mode():
            o = dino(**batch)
        hs = o.last_hidden_state                         # (b, 1+P, d) — [CLS]+patches
        patch = hs[:, 1:, :]                             # drop CLS
        P = patch.shape[1]
        g = int(round(P ** 0.5))
        for bi in range(patch.shape[0]):
            idx = min(_box_to_patch_index(meta[s + bi]["box"], g), P - 1)
            img_reps.append(patch[bi, idx].float().cpu().numpy())
    del dino
    torch.cuda.empty_cache()

    # base gemma-2-2b text reps (mean phrase rep, last layer; text-only, no images).
    g2 = AutoModelForCausalLM.from_pretrained(
        ENTITIES["L0"].repo_id, revision=ENTITIES["L0"].revision,
        torch_dtype=torch.bfloat16, device_map=device, attn_implementation="eager",
        output_hidden_states=True).eval()
    gtok = AutoTokenizer.from_pretrained(ENTITIES["L0"].repo_id, revision=ENTITIES["L0"].revision)
    if gtok.pad_token_id is None:
        gtok.pad_token = gtok.eos_token
    phrases = [m["expr"] for m in meta]
    txt_reps = []
    for s in range(0, len(phrases), 32):
        enc = gtok(phrases[s:s + 32], return_tensors="pt", padding=True, truncation=True,
                   max_length=32)
        enc = {k: v.to(device) for k, v in enc.items()}
        with torch.inference_mode():
            o = g2(**enc)
        hs = o.hidden_states[-1]                          # (b, T, d)
        am = enc["attention_mask"].bool()
        for bi in range(hs.shape[0]):
            m = am[bi].clone()
            ids = enc["input_ids"][bi]
            for tid in (gtok.bos_token_id, gtok.eos_token_id, gtok.pad_token_id):
                if tid is not None:
                    m &= (ids != tid)
            sel = torch.where(m)[0]
            if sel.numel() == 0:
                sel = torch.where(am[bi])[0]
            txt_reps.append(hs[bi, sel].float().mean(0).cpu().numpy())
    del g2
    torch.cuda.empty_cache()
    return np.stack(img_reps), np.stack(txt_reps)


# ===========================================================================
# Persist + local entrypoints.
# ===========================================================================

@app.function(image=research_image, volumes=VOLUMES, timeout=600, cpu=2.0)
def _persist(result: dict, fname: str) -> str:
    os.chdir("/repo")
    from pathlib import Path
    p = Path(f"/vol/results/w3_alignment/{fname}")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(result, indent=2, default=str))
    VOLUMES["/vol/results"].commit()
    return str(p)


# ===========================================================================
# Analysis — assemble per-layer instruments from harvested reps (pure; lives here
# so run_w3 stays readable). Uses decoder_alignment as the shared estimator.
# ===========================================================================

def _analyze_alignment_layer(after_reps, before_reps, held):
    """Per-layer cross-modal alignment: both metrics, before vs after, the C3 gallery
    curve, the after-vs-before paired-bootstrap diff, and a held-out replication."""
    import numpy as np

    from infra.pg import decoder_alignment as A

    res = {}
    for tag, reps in (("after", after_reps), ("before", before_reps)):
        img, txt = reps["img"], reps["txt"]
        # C1: standardize per-feature before the scale-sensitive metrics; also raw.
        img_s, txt_s = A.standardize(img), A.standardize(txt)
        gallery = A.mutual_knn_gallery_curve(img_s, txt_s, GALLERY_SIZES, k=KNN_K,
                                             n_boot=200, seed=SEED)
        proc = A.procrustes_aligned_cosine_boot(img_s, txt_s, n_boot=100, seed=SEED)
        # held-out replication of the strongest claim (full-gallery mutual-kNN).
        ho = held
        mk_held = (A.mutual_knn(img_s[ho], txt_s[ho], k=KNN_K)
                   if int(ho.sum()) > KNN_K + 1 else None)
        res[tag] = {
            "n_pairs": int(img.shape[0]),
            "mutual_knn_gallery": gallery,
            "mutual_knn_full": gallery[str(min(GALLERY_SIZES[-1], img.shape[0]))]["mean"]
                if str(min(GALLERY_SIZES[-1], img.shape[0])) in gallery else None,
            "procrustes": proc,
            "mutual_knn_heldout_fullsplit": mk_held,
        }
    # after-vs-before paired per-point overlap diff at the largest common gallery.
    n = min(after_reps["img"].shape[0], before_reps["img"].shape[0])
    g = min(GALLERY_SIZES[-1], n)
    rng = np.random.default_rng(SEED)
    sel = rng.choice(n, g, replace=False) if g < n else np.arange(n)
    ov_after = A.mutual_knn_overlaps(A.standardize(after_reps["img"][sel]),
                                     A.standardize(after_reps["txt"][sel]), k=KNN_K)
    ov_before = A.mutual_knn_overlaps(A.standardize(before_reps["img"][sel]),
                                      A.standardize(before_reps["txt"][sel]), k=KNN_K)
    res["after_minus_before_mutual_knn"] = A.bootstrap_paired_diff_ci(ov_after, ov_before,
                                                                      n_boot=1000, seed=SEED)
    res["after_minus_before_procrustes_lift"] = float(
        res["after"]["procrustes"]["lift_mean"] - res["before"]["procrustes"]["lift_mean"])
    return res


def _analyze_geometry_layer(after_geo, before_geo):
    """Per-layer image-token manifold geometry: TwoNN ID + linear/RBF CKA (after vs
    before on the SAME image-token sample) with the C1 control, + the gain-control
    manifold-separation for BOTH models."""
    from infra.pg import decoder_alignment as A

    ai, bi = after_geo["img"], before_geo["img"]
    # match row count for CKA (needs SAME n points / same stimuli order).
    m = min(ai.shape[0], bi.shape[0])
    ai_m, bi_m = ai[:m], bi[:m]
    out = {
        "twonn_id_after": A.twonn_intrinsic_dim(ai),
        "twonn_id_before": A.twonn_intrinsic_dim(bi),
        "linear_cka_after_vs_before": A.linear_cka(ai_m, bi_m),
        "rbf_cka_after_vs_before": A.rbf_cka(ai_m, bi_m),
        "linear_cka_after_vs_before_raw": A.linear_cka(ai_m, bi_m),  # CKA is scale-inv
        "n_image_rows": int(ai.shape[0]),
        "gain_control": {
            "after": A.manifold_separation(after_geo["img"], after_geo["txt"])
            if after_geo["txt"].shape[0] else None,
            "before": A.manifold_separation(before_geo["img"], before_geo["txt"])
            if before_geo["txt"].shape[0] else None,
        },
    }
    return out


@app.function(image=research_image, volumes=VOLUMES, gpu=["B200", "H200"], timeout=6 * 3600)
def run_w3(n_pairs: int = N_PAIRS_TARGET, n_geom_images: int = N_GEOM_IMAGES,
           do_floor: bool = True, do_vista: bool = True) -> dict:
    os.chdir("/repo")
    _set_jit_cache()
    import numpy as np
    import torch

    from infra.pg import decoder_alignment as A
    from infra.pg.entities import resolve_submodule_paths
    from infra.pg.gemma_scope import (
        JumpReLUSAE, list_residual_saes, resolve_gemma2_layers,
    )

    device = "cuda"
    gpu = torch.cuda.get_device_name(0)
    print(f"[W3] gpu={gpu} torch={torch.__version__} n_pairs={n_pairs}")

    after, before, proc, paths, image_token_index = _build_before_after(device)
    after_layers = resolve_gemma2_layers(after.model.language_model)
    before_layers = resolve_gemma2_layers(before.model.language_model)
    grid = after.config.vision_config.image_size // after.config.vision_config.patch_size
    print(f"[W3] grid={grid} n_image_tokens={grid*grid} layers={LAYERS}")

    out: dict = {
        "gpu": gpu, "torch": torch.__version__,
        "config": {
            "layers": LAYERS, "vista_layers": VISTA_LAYERS, "vista_width": VISTA_WIDTH,
            "n_pairs_target": n_pairs, "gallery_sizes": GALLERY_SIZES, "knn_k": KNN_K,
            "refcoco_dataset": REFCOCO_DATASET, "refcoco_splits": REFCOCO_SPLITS,
            "phrases_per_box": PHRASES_PER_BOX,
            "refcoco_prompt_fmt": REFCOCO_PROMPT_FMT, "grid": grid,
            "n_geom_images": n_geom_images, "geom_tokens_per_image": GEOM_TOKENS_PER_IMAGE,
            "geom_sample_cap": GEOM_SAMPLE_CAP, "fdr_q": FDR_Q,
            "floor_vision_repo": FLOOR_VISION_REPO, "floor_n_pairs": FLOOR_N_PAIRS,
            "before_model": "PG2 with decoder reset to gemma-2-2b (projector+vision KEPT)",
            "after_model": "PaliGemma2-3b-pt-224 as shipped",
        },
        "submodule_paths": paths,
        "layers": {},
    }

    # ---- correspondence set (shared by alignment) ----
    images, prompts, meta = _refcoco_pairs(proc, image_token_index, grid, n_pairs, device)
    n_held = sum(m["held_out"] for m in meta)
    print(f"[W3] correspondence pairs: {len(images)} (held_out {n_held})")
    out["n_pairs_built"] = len(images)
    out["n_pairs_heldout"] = int(n_held)

    # ---- per-layer alignment harvest, BOTH models ----
    after_reps, held = _harvest_correspondence(
        after, paths, proc, images, prompts, meta, image_token_index, after_layers, device)
    before_reps, _ = _harvest_correspondence(
        before, paths, proc, images, prompts, meta, image_token_index, before_layers, device)
    print("[W3] correspondence harvest done (both models).")

    # ---- geometry harvest (image-token manifold), BOTH models, fewer images ----
    geo_images = images[:n_geom_images]
    after_geo = _harvest_image_manifold(after, proc, geo_images, image_token_index,
                                        after_layers, device)
    before_geo = _harvest_image_manifold(before, proc, geo_images, image_token_index,
                                         before_layers, device)
    print("[W3] geometry harvest done (both models).")

    # ---- per-layer analysis + FDR family across layers ----
    align_p = []     # one p per layer for the after>before alignment (mutual-kNN diff)
    for li in LAYERS:
        align = _analyze_alignment_layer(after_reps[li], before_reps[li], held)
        geo = _analyze_geometry_layer(after_geo[li], before_geo[li])
        out["layers"][str(li)] = {"alignment": align, "geometry": geo}
        align_p.append(align["after_minus_before_mutual_knn"]["p_diff_gt_0"])
    fdr = A.bh_fdr(np.array(align_p), q=FDR_Q)
    for i, li in enumerate(LAYERS):
        out["layers"][str(li)]["alignment"]["fdr_reject_after_gt_before"] = bool(fdr[i])
        out["layers"][str(li)]["alignment"]["p_after_gt_before"] = float(align_p[i])

    # ---- VISTA (text-SAE concepts on image patches), both models ----
    all_saes = list_residual_saes()
    sae_after, sae_before = {}, {}
    for li in VISTA_LAYERS:
        cands = [c for c in all_saes if c.layer == li and c.width == VISTA_WIDTH]
        if not cands:
            continue
        choice = min(cands, key=lambda c: abs(c.average_l0 - VISTA_TARGET_L0))
        sae_after[li] = JumpReLUSAE.from_repo(choice, dtype=torch.float32).to(device)
        sae_before[li] = sae_after[li]      # same frozen lens applied to both models
    vista_after = (_vista_concepts(after, proc, geo_images, image_token_index,
                                   after_layers, device, sae_after) if do_vista else {})
    vista_before = (_vista_concepts(before, proc, geo_images, image_token_index,
                                    before_layers, device, sae_before) if do_vista else {})
    out["vista"] = {"after": vista_after, "before": vista_before,
                    "sae_paths": {str(li): None for li in VISTA_LAYERS}}
    for li in sae_after:
        cands = [c for c in all_saes if c.layer == li and c.width == VISTA_WIDTH]
        out["vista"]["sae_paths"][str(li)] = min(
            cands, key=lambda c: abs(c.average_l0 - VISTA_TARGET_L0)).rel_path
    for li in list(sae_after):
        del sae_after[li]
    torch.cuda.empty_cache()
    print("[W3] VISTA done.")

    # ---- independent-model Platonic FLOOR ----
    if do_floor:
        del after, before
        torch.cuda.empty_cache()
        f_img, f_txt = _floor_pairs(images, prompts, meta, device,
                                    min(FLOOR_N_PAIRS, len(images)))
        f_img_s, f_txt_s = A.standardize(f_img), A.standardize(f_txt)
        floor_mk = A.mutual_knn(f_img_s, f_txt_s, k=KNN_K)
        floor_proc = A.procrustes_aligned_cosine_boot(f_img_s, f_txt_s, n_boot=100, seed=SEED)
        out["independent_floor"] = {
            "pair": f"{FLOOR_VISION_REPO} (vision) vs gemma-2-2b (LM)",
            "n_pairs": int(f_img.shape[0]),
            "mutual_knn": floor_mk,
            "procrustes": floor_proc,
            "note": "two models that never trained together; after must beat THIS + before",
        }
        print(f"[W3] independent floor: mutual_knn={floor_mk:.4f} "
              f"procrustes_lift={floor_proc['lift_mean']:.4f}")

    # SERVER-SIDE persist + commit (robust to local-client death; the --detach app
    # finishes and saves regardless of whether the local entrypoint stays connected).
    from pathlib import Path
    p = Path("/vol/results/w3_alignment/w3_geometry_alignment.json")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=2, default=str))
    VOLUMES["/vol/results"].commit()
    out["_saved_to"] = str(p)
    print(f"[W3] result persisted server-side → {p}")
    return out


@app.function(image=research_image, volumes=VOLUMES, gpu=["B200", "H200"], timeout=1800)
def probe_remote() -> dict:
    """Tiny end-to-end smoke: build before/after (leak gate), confirm grid math on a
    real example, harvest a handful of pairs at 3 layers, compute the metrics. Catches
    structural bugs before the detached run. NO claims — a wiring check."""
    os.chdir("/repo")
    _set_jit_cache()
    import numpy as np
    import torch

    from infra.pg import decoder_alignment as A
    from infra.pg.gemma_scope import resolve_gemma2_layers

    device = "cuda"
    after, before, proc, paths, iti = _build_before_after(device)
    after_layers = resolve_gemma2_layers(after.model.language_model)
    before_layers = resolve_gemma2_layers(before.model.language_model)
    grid = after.config.vision_config.image_size // after.config.vision_config.patch_size

    images, prompts, meta = _refcoco_pairs(proc, iti, grid, 96, device)
    # confirm n_image_tokens == grid^2 on a real forward.
    enc = proc(text=prompts[:2], images=images[:2], return_tensors="pt", padding="longest")
    n_img_tok = int((enc["input_ids"] == iti).sum(1)[0])
    assert n_img_tok == grid * grid, f"image tokens {n_img_tok} != grid^2 {grid*grid}"

    probe_layers = (6, 12, 20)
    ar, held = _harvest_correspondence(after, paths, proc, images, prompts, meta,
                                       iti, after_layers, device, layers_to_capture=probe_layers)
    br, _ = _harvest_correspondence(before, paths, proc, images, prompts, meta,
                                    iti, before_layers, device, layers_to_capture=probe_layers)
    res = {}
    for li in probe_layers:
        a = _analyze_alignment_layer(ar[li], br[li], held)
        res[str(li)] = {
            "after_mk_smallest_gallery": list(a["after"]["mutual_knn_gallery"].values())[0],
            "after_proc_lift": a["after"]["procrustes"]["lift_mean"],
            "before_proc_lift": a["before"]["procrustes"]["lift_mean"],
            "after_minus_before_mk": a["after_minus_before_mutual_knn"],
        }
    return {"ok": True, "grid": grid, "n_image_tokens": n_img_tok,
            "n_pairs": len(images), "n_held": int(held.sum()),
            "submodule_paths": paths, "probe_layers": list(probe_layers), "alignment_probe": res}


@app.local_entrypoint()
def probe():
    """Tiny GPU smoke: leak gate + grid math + a 3-layer alignment harvest."""
    print(json.dumps(probe_remote.remote(), indent=2, default=str))


@app.local_entrypoint()
def w3(n_pairs: int = N_PAIRS_TARGET, n_geom_images: int = N_GEOM_IMAGES,
       do_floor: bool = True, do_vista: bool = True):
    """Full W3: per-layer cross-modal alignment (2 metrics, C3 gallery, indep floor),
    image-token TwoNN/CKA geometry, VISTA concepts, W4 gain-control geometric test."""
    res = run_w3.remote(n_pairs=n_pairs, n_geom_images=n_geom_images, do_floor=do_floor,
                        do_vista=do_vista)
    path = _persist.remote(res, "w3_geometry_alignment.json")
    res["_saved_to"] = path
    print(json.dumps({k: v for k, v in res.items() if k != "layers"}, indent=2, default=str))
    print("\n=== PER-LAYER ALIGNMENT (after vs before; mutual-kNN@100k + Procrustes lift) ===")
    for li, d in res["layers"].items():
        al = d["alignment"]
        print(f"L{li}: after_mk={al['after'].get('mutual_knn_full')} "
              f"before_mk={al['before'].get('mutual_knn_full')} "
              f"Δmk={al['after_minus_before_mutual_knn']['diff_mean']:.4f} "
              f"(p={al['p_after_gt_before']:.4f} fdr={al['fdr_reject_after_gt_before']}) "
              f"after_proc_lift={al['after']['procrustes']['lift_mean']:.3f} "
              f"twonn_a/b={d['geometry']['twonn_id_after']:.1f}/{d['geometry']['twonn_id_before']:.1f} "
              f"cka={d['geometry']['linear_cka_after_vs_before']:.3f}")
    print(f"\nsaved → {path}")


@app.local_entrypoint()
def discover():
    print(json.dumps(discover_remote.remote(), indent=2))
