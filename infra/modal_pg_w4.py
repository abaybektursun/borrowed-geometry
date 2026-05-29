# GPU policy: B200 first (newest = most price-efficient), H200 fallback.
"""Modal app — W4 LM feature lineage (spec §2.3 exploratory arm, §7 W4).

EXPLORATORY / hypothesis-generating. Unlocked by A1 (LM rewritten S̄_B=0.16,
vision translated S̄_A=0.93) — so we aim the Gemma Scope lens at the LM (the
rewritten tower) and ask WHAT changed inside it base-Gemma2 → PG2-LM, and whether
the emergent features are about READING IMAGE TOKENS.

Pipeline (per residual layer L, per SAE width W):
  1. SAE-QUALITY GATE (reuse C5's measure): FVU + loss-recovered on BOTH models at
     L/W. Only layers passing loss-rec >= 0.85 AND FVU <= 0.40 (the frozen C5 bar)
     are TRUSTED; others are reported but flagged low-confidence.
  2. HARVEST matched residual activations at L for base Gemma2 + PG2-LM, under
     forward-condition parity (C2: identical tokenization), in two regimes:
       (a) TEXT-ONLY  — matched Pile prompts (isolates pure-LM drift).
       (b) MULTIMODAL — RefCOCO + TextVQA prompts WITH real image tokens (PG2-LM
           only; base Gemma2 has no vision tower → image-token regime is PG2-specific.
           Image-token positions tracked via input_ids == image_token_index).
  3. RUN THE LENS (the SAME frozen SAE) on both → per-latent freq + magnitude →
     5-way drift taxonomy over co-firing CLUSTERS (Bhalla 2026) on the TEXT-ONLY
     before/after pair (matched regime, the clean pure-LM contrast).
  4. IMAGE-TOKEN CONCENTRATION: on the PG2-LM MULTIMODAL harvest, split each
     latent's activation mass image vs text → do emergent/amplified clusters
     concentrate on image tokens vs the preserved within-LM baseline + chance?
  5. CONTROLS: width-stability (>=2 widths), held-out probe split for the strongest
     claims, FDR (BH q=0.05). Everything labelled exploratory.

Discipline (CLAUDE.md / spec hard rules):
  * NEVER run model compute locally — Modal B200/H200, --detach for long harvests.
  * NEVER try/except to hide errors. SAE shape/layer mismatch RAISES (gemma_scope).
  * NEVER over-claim — clusters are HYPOTHESES; flag the top 3-5 for W5.
  * Commit nothing to git. New file only. Distinct output /vol/results/w4_lm_drift/.

Run:
    modal run -m infra.modal_pg_w4::discover                  # list SAEs per layer/width
    modal run --detach -m infra.modal_pg_w4::w4               # full harvest + drift
"""
from __future__ import annotations

import json
import os

import modal

from infra.modal_pg import HF_ENV, VOLUMES, _set_jit_cache, hf_secret, research_image

APP_NAME = "pg-w4-lm-drift"
app = modal.App(APP_NAME, secrets=[hf_secret])

# --- Probe configuration (frozen here; recorded in the result manifest) ---

# Residual layers: early / mid / late (spec §7 W4 "~layers 5, 12, 20"). Layer 12 is
# the C5-validated mid SAE (FVU 0.226 g2 / 0.393 PG2-LM). 5 / 20 probe the early and
# late residual stream. Gemma 2 2B has 26 layers; all three are < 26.
LAYERS = (5, 12, 20)
# SAE widths for the width-stability control (C4 >= 2 widths). 16k is the C5-validated
# canonical width; 65k is the larger dictionary. Availability per layer is verified by
# discover() (introspected, not assumed); a width absent at a layer is skipped + logged.
WIDTHS = ("16k", "65k")
TARGET_L0 = 70                  # canonical Gemma Scope L0 band (≈70-100)

# Text-only corpus = the Pile (same as C5, so FVU lands on the published band).
TEXT_CORPUS = ("monology/pile-uncopyrighted", None)
N_TEXT_SEQS = 256
TEXT_SEQ_LEN = 512

# Multimodal probes (real image tokens). RefCOCO is the CLEANEST LM-installed
# capability (A1: base LM = FLOOR on RefCOCO, so the LM change installs ALL referring-
# expression grounding) → the sharpest test of "emergent LM features read image tokens".
# TextVQA adds OCR-VQA. Both are inline-image HF mirrors already used by the A1 battery.
MM_PROBES = (
    {"task": "refcoco", "dataset": "lmms-lab/RefCOCO",   "split": "testA",
     "prompt_fmt": "detect {expr}\n", "expr_keys": ("answer", "sentences", "sent"),
     "n_images": 192},
    {"task": "textvqa", "dataset": "lmms-lab/textvqa",   "split": "validation",
     "prompt_fmt": "answer en {q}\n", "q_key": "question", "n_images": 192},
)

# Clustering: number of co-firing clusters per (layer,width). The live-latent count
# at 16k is ~hundreds–low thousands; ~64 clusters keeps each cluster interpretable
# while pooling diluted concepts (Bhalla). Recorded in the manifest.
N_CLUSTERS = 64
FDR_Q = 0.05
SAE_QUALITY_LOSS_REC_MIN = 0.85     # frozen C5 / GF bar
SAE_QUALITY_FVU_MAX = 0.40          # frozen C5 / GF bar


# ===========================================================================
# Discovery — list the real residual SAEs per (layer, width). CPU only.
# ===========================================================================

@app.function(image=research_image, volumes=VOLUMES, timeout=900, cpu=2.0)
def discover_remote() -> dict:
    os.chdir("/repo")
    from infra.pg.gemma_scope import list_residual_saes

    all_saes = list_residual_saes()
    avail: dict = {}
    for L in LAYERS:
        avail[str(L)] = {}
        for W in WIDTHS:
            cands = [c for c in all_saes if c.layer == L and c.width == W]
            if cands:
                chosen = min(cands, key=lambda c: abs(c.average_l0 - TARGET_L0))
                avail[str(L)][W] = {
                    "rel_path": chosen.rel_path, "average_l0": chosen.average_l0,
                    "l0_buckets": sorted(c.average_l0 for c in cands),
                }
            else:
                avail[str(L)][W] = None
    print(json.dumps(avail, indent=2))
    return {"layers": LAYERS, "widths": WIDTHS, "available": avail,
            "all_layers": sorted({c.layer for c in all_saes}),
            "all_widths": sorted({c.width for c in all_saes})}


# ===========================================================================
# Activation-harvest helpers (no Modal dep): residual stream → SAE latents →
# per-latent accumulators + position-resolved mass.
# ===========================================================================

def _tokenize_text(tokenizer, n_seqs, seq_len):
    """Deterministic Pile token batch (verbatim the C5 protocol → matched FVU band)."""
    from datasets import load_dataset
    name, config = TEXT_CORPUS
    ds = load_dataset(name, config, split="train", streaming=True)
    texts = []
    for row in ds:
        t = row["text"].strip()
        if len(t) > 800:
            texts.append(t)
        if len(texts) >= n_seqs:
            break
    if len(texts) < n_seqs:
        raise RuntimeError(f"Only {len(texts)}/{n_seqs} Pile docs gathered.")
    enc = tokenizer(texts, return_tensors="pt", padding="max_length",
                    truncation=True, max_length=seq_len)
    return enc["input_ids"], enc["attention_mask"]


def _text_keep_mask(input_ids, attention_mask, tokenizer):
    """Mask pad + BOS + EOS (Gemma Scope eval protocol)."""
    import torch
    keep = attention_mask.bool().clone()
    for tid in (tokenizer.bos_token_id, tokenizer.eos_token_id, tokenizer.pad_token_id):
        if tid is not None:
            keep &= input_ids != tid
    return keep


# Cap on retained fire-matrix rows for co-firing clustering. The correlation that
# drives clustering only needs a representative token sample, not every kept token;
# a full (kept-token × 65k) float matrix is ~tens of GB. We retain a deterministic
# uint8 fire matrix capped at this many tokens (the per-latent FREQ/MAG stats use the
# FULL stream via the accumulator — only clustering uses the capped sample).
FIRE_MATRIX_TOKEN_CAP = 24000


def _harvest_text_latents(causal_lm, layers, layer_idx, sae, input_ids, attn, keep, device):
    """Forward the text batch, hook layer L residual, encode with the SAE, fold into a
    LatentStats accumulator over the FULL token stream + return a capped uint8 fire
    matrix (for co-firing clustering). Streamed in micro-batches."""
    import numpy as np
    import torch
    from infra.pg.gemma_scope import ResidualHarvest
    from infra.pg.lm_feature_drift import new_accumulator, update_accumulator

    MICRO = 8
    acc = new_accumulator(sae.d_sae)
    fire_chunks = []
    fire_rows = 0
    with ResidualHarvest(layers, layer_idx) as h:
        for s in range(0, input_ids.shape[0], MICRO):
            ids, am = input_ids[s:s+MICRO], attn[s:s+MICRO]
            with torch.inference_mode():
                causal_lm(input_ids=ids, attention_mask=am)
            acts = h.captured
            if acts.shape[-1] != sae.d_model:
                raise RuntimeError(
                    f"SAE d_model={sae.d_model} != residual width {acts.shape[-1]} "
                    f"at layer {layer_idx} — Gemma Scope SAE incompatible. CRASH.")
            k = keep[s:s+MICRO].reshape(-1)
            x = acts.reshape(-1, acts.shape[-1])[k].float()
            with torch.inference_mode():
                f = sae.encode(x)            # (n_kept, d_sae) JumpReLU latents
            f_np = f.cpu().numpy()
            update_accumulator(acc, f_np)    # FULL stream → exact freq/mag stats
            if fire_rows < FIRE_MATRIX_TOKEN_CAP:
                take = min(f_np.shape[0], FIRE_MATRIX_TOKEN_CAP - fire_rows)
                fire_chunks.append((f_np[:take] > 0).astype(np.uint8))
                fire_rows += take
    fire_matrix = (np.concatenate(fire_chunks, 0) if fire_chunks
                   else np.zeros((0, sae.d_sae), np.uint8))
    return acc, fire_matrix


# ===========================================================================
# GPU run — full W4 drift across layers × widths × regimes.
# ===========================================================================

@app.function(image=research_image, volumes=VOLUMES, gpu=["B200", "H200"], timeout=6 * 3600)
def run_w4() -> dict:
    os.chdir("/repo")
    _set_jit_cache()
    import numpy as np
    import torch
    from transformers import (
        AutoTokenizer, Gemma2ForCausalLM,
        PaliGemmaForConditionalGeneration, PaliGemmaProcessor,
    )

    from infra.modal_pg_c5 import measure as c5_measure
    from infra.pg.entities import ENTITIES, resolve_submodule_paths
    from infra.pg.gemma_scope import (
        JumpReLUSAE, list_residual_saes, resolve_gemma2_layers,
    )
    from infra.pg import lm_feature_drift as D

    device = "cuda"
    gpu = torch.cuda.get_device_name(0)
    print(f"[W4] gpu={gpu} torch={torch.__version__}")

    # --- pick the real SAE per (layer,width) ---
    all_saes = list_residual_saes()
    sae_choice: dict = {}
    for L in LAYERS:
        sae_choice[L] = {}
        for W in WIDTHS:
            cands = [c for c in all_saes if c.layer == L and c.width == W]
            if cands:
                sae_choice[L][W] = min(cands, key=lambda c: abs(c.average_l0 - TARGET_L0))
    print(f"[W4] SAE choices: { {L: {W: c.rel_path for W,c in d.items()} for L,d in sae_choice.items()} }")

    # --- tokenizer parity (C2): PG2's text tokenizer IS Gemma 2's; one tokenizer
    #     for BOTH models so text tokenization is identical (before vs after). ---
    g2_repo, g2_rev = ENTITIES["L0"].repo_id, ENTITIES["L0"].revision
    tok = AutoTokenizer.from_pretrained(g2_repo, revision=g2_rev)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    text_ids, text_attn = _tokenize_text(tok, N_TEXT_SEQS, TEXT_SEQ_LEN)
    text_ids, text_attn = text_ids.to(device), text_attn.to(device)
    text_keep = _text_keep_mask(text_ids, text_attn, tok).to(device)
    print(f"[W4] text batch {tuple(text_ids.shape)} kept_tokens={int(text_keep.sum())}")

    out: dict = {
        "gpu": gpu, "torch": torch.__version__,
        "config": {
            "layers": LAYERS, "widths": WIDTHS, "target_l0": TARGET_L0,
            "text_corpus": TEXT_CORPUS, "n_text_seqs": N_TEXT_SEQS, "text_seq_len": TEXT_SEQ_LEN,
            "mm_probes": [{k: v for k, v in p.items()} for p in MM_PROBES],
            "n_clusters": N_CLUSTERS, "fdr_q": FDR_Q,
            "sae_quality_bar": {"loss_rec_min": SAE_QUALITY_LOSS_REC_MIN, "fvu_max": SAE_QUALITY_FVU_MAX},
        },
        "sae_choice": {str(L): {W: c.rel_path for W, c in d.items()} for L, d in sae_choice.items()},
        "layers": {},
    }

    # =====================================================================
    # PHASE A — TEXT-ONLY harvest on BOTH models (the pure-LM before→after).
    # We load each model once, harvest at all layers/widths, then free it.
    # =====================================================================

    # base Gemma 2 (BEFORE) — a real CausalLM (has lm_head for the SAE-quality CE).
    g2 = Gemma2ForCausalLM.from_pretrained(
        g2_repo, revision=g2_rev, torch_dtype=torch.bfloat16,
        device_map=device, attn_implementation="eager").eval()
    g2_layers = resolve_gemma2_layers(g2)
    print(f"[W4] base gemma-2-2b layers={len(g2_layers)} hidden={g2.config.hidden_size}")

    # accumulators keyed (layer,width) for base text harvest.
    base_text: dict = {}
    quality_base: dict = {}
    for L in LAYERS:
        for W, choice in sae_choice[L].items():
            sae = JumpReLUSAE.from_repo(choice, dtype=torch.float32).to(device)
            # SAE-quality gate on base (reuse the C5 measure verbatim).
            q = c5_measure(g2, tok, sae, g2_layers, L, device)
            quality_base[(L, W)] = q
            print(f"[W4][base L{L} {W}] FVU={q['fvu']:.3f} loss_rec={q['loss_recovered']:.3f}")
            acc, _fire = _harvest_text_latents(g2, g2_layers, L, sae, text_ids, text_attn, text_keep, device)
            base_text[(L, W)] = acc
            del sae
            torch.cuda.empty_cache()
    del g2
    torch.cuda.empty_cache()

    # PG2 (AFTER) — text-only via a thin CausalLM view (decoder + PG lm_head), exactly C5.
    pg_repo = ENTITIES["PG"].repo_id
    pg = PaliGemmaForConditionalGeneration.from_pretrained(
        pg_repo, torch_dtype=torch.bfloat16, device_map=device,
        attn_implementation="eager").eval()
    paths = resolve_submodule_paths(pg)
    lm = pg.model.language_model
    pg_layers = resolve_gemma2_layers(lm)
    print(f"[W4] PG2-LM layers={len(pg_layers)} hidden={lm.config.hidden_size} submodules={paths}")

    class _PGTextCausalLM(torch.nn.Module):
        def __init__(self, decoder, lm_head):
            super().__init__(); self.decoder = decoder; self.lm_head = lm_head
        def forward(self, input_ids=None, attention_mask=None):
            from types import SimpleNamespace
            h = self.decoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
            return SimpleNamespace(logits=self.lm_head(h))
    pg_text_causal = _PGTextCausalLM(lm, pg.lm_head).eval()

    after_text: dict = {}
    after_text_fire: dict = {}
    quality_after: dict = {}
    for L in LAYERS:
        for W, choice in sae_choice[L].items():
            sae = JumpReLUSAE.from_repo(choice, dtype=torch.float32).to(device)
            q = c5_measure(pg_text_causal, tok, sae, pg_layers, L, device)
            quality_after[(L, W)] = q
            print(f"[W4][after L{L} {W}] FVU={q['fvu']:.3f} loss_rec={q['loss_recovered']:.3f}")
            acc, fire = _harvest_text_latents(pg_text_causal, pg_layers, L, sae, text_ids, text_attn, text_keep, device)
            after_text[(L, W)] = acc
            after_text_fire[(L, W)] = fire     # for co-firing clustering (after regime)
            del sae
            torch.cuda.empty_cache()

    # =====================================================================
    # PHASE B — MULTIMODAL harvest on PG2-LM (image tokens present).
    # We run the FULL PaliGemma forward (vision tower → projector → LM) so the LM
    # sees real projected image tokens, hook the LM residual at L, and split each
    # latent's mass by image vs text position (input_ids == image_token_index).
    # =====================================================================
    proc = PaliGemmaProcessor.from_pretrained(pg_repo)
    image_token_index = getattr(pg.config, "image_token_index", None)
    if image_token_index is None:
        raise RuntimeError(
            f"PG2 config has no image_token_index; cannot locate image-token positions. "
            f"config keys: {sorted(vars(pg.config).keys())}")
    print(f"[W4] image_token_index={image_token_index}")

    mm_batch = _build_mm_batch(proc, image_token_index, device)
    print(f"[W4] multimodal batch: ids={tuple(mm_batch['input_ids'].shape)} "
          f"n_image_tok={int(mm_batch['is_image'].sum())} "
          f"n_text_tok={int(mm_batch['is_text_keep'].sum())} "
          f"held_out={int(mm_batch['held_out'].sum())}")

    pos_mass_full: dict = {}
    pos_mass_heldout: dict = {}
    for L in LAYERS:
        for W, choice in sae_choice[L].items():
            sae = JumpReLUSAE.from_repo(choice, dtype=torch.float32).to(device)
            pm_full, pm_held = _harvest_mm_position_mass(
                pg, proc, lm, pg_layers, L, sae, mm_batch, device)
            pos_mass_full[(L, W)] = pm_full
            pos_mass_heldout[(L, W)] = pm_held
            del sae
            torch.cuda.empty_cache()

    # =====================================================================
    # PHASE C — drift classification + clustering + image concentration.
    # =====================================================================
    for L in LAYERS:
        out["layers"][str(L)] = {}
        for W, choice in sae_choice[L].items():
            qb, qa = quality_base[(L, W)], quality_after[(L, W)]
            gate_pass = (
                qa["loss_recovered"] >= SAE_QUALITY_LOSS_REC_MIN
                and qa["fvu"] <= SAE_QUALITY_FVU_MAX
                and qb["loss_recovered"] >= SAE_QUALITY_LOSS_REC_MIN
                and qb["fvu"] <= SAE_QUALITY_FVU_MAX)

            per_latent = D.classify_latents(base_text[(L, W)], after_text[(L, W)], fdr_q=FDR_Q)
            counts = D.class_counts(per_latent["class"])

            # co-firing clusters on the AFTER text-fire matrix (emergent visible there).
            # priority = the "interesting" (non-preserved, non-dead) latents → always
            # kept if the clustered set must be capped at large width.
            live_after = per_latent["live_after"]
            live_idx = np.where(live_after)[0]
            cls_arr = per_latent["class"]
            priority_idx = np.where(np.isin(cls_arr, ["emergent", "amplified", "suppressed", "drifted"]))[0]
            clusters = D.cofiring_clusters(
                after_text_fire[(L, W)], live_idx, n_clusters=N_CLUSTERS, priority_idx=priority_idx)

            # cluster-level + clustering-independent per-class image concentration.
            pm_full = pos_mass_full[(L, W)]
            cluster_rows = D.summarize_clusters(clusters, per_latent, pos_mass=pm_full)
            img_concentration = D.image_concentration_summary(cluster_rows, pm_full)
            latent_concentration = D.latent_class_concentration(per_latent, pm_full)
            # held-out probe-subset replication of the concentration (strongest-claim check).
            latent_concentration_heldout = D.latent_class_concentration(
                per_latent, pos_mass_heldout[(L, W)])

            # top emergent + amplified clusters (ranked for the W5 hand-off).
            top = _rank_candidate_clusters(cluster_rows, per_latent, pm_full)

            out["layers"][str(L)][W] = {
                "sae_rel_path": choice.rel_path, "average_l0": choice.average_l0,
                "d_sae": int(per_latent["class"].size),
                "sae_quality": {
                    "base": {"fvu": qb["fvu"], "loss_recovered": qb["loss_recovered"], "l0": qb["l0"]},
                    "after": {"fvu": qa["fvu"], "loss_recovered": qa["loss_recovered"], "l0": qa["l0"]},
                    "gate_pass": bool(gate_pass),
                },
                "drift_counts": counts,
                "n_live_before": int(per_latent["live_before"].sum()),
                "n_live_after": int(per_latent["live_after"].sum()),
                "n_clusters": len(clusters),
                "image_concentration_clusterlevel": img_concentration,
                "image_concentration_perclass_latentwise": latent_concentration,
                "image_concentration_heldout": latent_concentration_heldout,
                "top_candidate_clusters": top,
            }
            print(f"[W4][L{L} {W}] gate={gate_pass} counts={counts} "
                  f"emergent_imgfrac="
                  f"{latent_concentration['per_class'].get('emergent',{}).get('pooled_image_mass_fraction')}")

    out["submodule_paths"] = paths
    return out


# ---------------------------------------------------------------------------
# Multimodal batch builder + position-mass harvest (module-level so run_w4 stays
# readable; no Modal dep beyond what's imported inside run_w4's scope is needed —
# these take already-built proc/model objects).
# ---------------------------------------------------------------------------

def _mm_expr(row, probe) -> str:
    """Build the multimodal prompt text for a row per the probe's task format."""
    if probe["task"] == "refcoco":
        for k in probe["expr_keys"]:
            if k in row and row[k]:
                v = row[k]
                if isinstance(v, str):
                    expr = v; break
                if isinstance(v, list) and v:
                    expr = (v[0].get("raw") or v[0].get("sent") or next(iter(v[0].values()))) \
                        if isinstance(v[0], dict) else v[0]
                    break
        else:
            raise RuntimeError(f"refcoco row missing expr; keys={sorted(row.keys())}")
        return probe["prompt_fmt"].format(expr=expr)
    if probe["task"] == "textvqa":
        return probe["prompt_fmt"].format(q=row[probe["q_key"]])
    raise RuntimeError(f"unknown probe task {probe['task']}")


def _build_mm_batch(proc, image_token_index, device):
    """Load the multimodal probe images+prompts, run the processor (auto-prepends
    image tokens), and build position masks. A content-hash split tags each example
    DISCOVERY vs held-out (§2.0): held-out = sha1(image_bytes) hex first nibble < 4
    (~25%), deterministic + image-content-based (not index-based)."""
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
            # content-hash split on the raw image bytes (deterministic, content-based).
            b = img.tobytes()
            h = int(hashlib.sha1(b).hexdigest()[0], 16)
            is_held.append(h < 4)            # ~25% held out by image content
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
    # text-keep = real (attended) non-image, non-pad, non-bos/eos text positions.
    is_text_keep = attn.bool() & (~is_image)
    # held-out per example → broadcast to per-token.
    held_ex = torch.tensor(is_held, dtype=torch.bool)            # (n_examples,)
    held_tok = held_ex[:, None].expand_as(input_ids)
    return {
        "input_ids": input_ids.to(device), "attention_mask": attn.to(device),
        "pixel_values": enc["pixel_values"].to(device),
        "is_image": is_image.to(device), "is_text_keep": is_text_keep.to(device),
        "held_out": held_tok.to(device),
        "n_examples": len(prompts),
    }


def _harvest_mm_position_mass(pg, proc, lm, pg_layers, layer_idx, sae, mm_batch, device):
    """Full PaliGemma forward (vision→projector→LM) so the LM residual at layer L is
    computed over REAL image tokens; hook L, encode with the SAE, fold per-latent
    activation mass split by image vs text position. Returns (full, held-out) masses.

    Image positions: input_ids == image_token_index (the projected visual tokens the
    LM ingests). Text positions: attended non-image. Special tokens (bos/pad) are
    already excluded from is_text_keep; image tokens are their own class."""
    import torch
    from infra.pg.gemma_scope import ResidualHarvest
    from infra.pg.lm_feature_drift import new_position_mass, update_position_mass

    input_ids = mm_batch["input_ids"]; attn = mm_batch["attention_mask"]
    pix = mm_batch["pixel_values"]
    is_image = mm_batch["is_image"]; is_text_keep = mm_batch["is_text_keep"]
    held = mm_batch["held_out"]

    pm_full = new_position_mass(sae.d_sae)
    pm_held = new_position_mass(sae.d_sae)
    MICRO = 4
    with ResidualHarvest(pg_layers, layer_idx) as h:
        for s in range(0, input_ids.shape[0], MICRO):
            ids = input_ids[s:s+MICRO]; am = attn[s:s+MICRO]; pv = pix[s:s+MICRO]
            with torch.inference_mode():
                pg(input_ids=ids, attention_mask=am, pixel_values=pv)
            acts = h.captured                       # (b, T, d_model) LM residual at L
            if acts.shape[-1] != sae.d_model:
                raise RuntimeError(
                    f"SAE d_model={sae.d_model} != LM residual width {acts.shape[-1]} "
                    f"at layer {layer_idx} (multimodal). CRASH.")
            img_m = is_image[s:s+MICRO]; txt_m = is_text_keep[s:s+MICRO]
            held_m = held[s:s+MICRO]
            # keep image + text-keep positions only (drop pad).
            keep_m = img_m | txt_m
            flat = acts.reshape(-1, acts.shape[-1])
            kflat = keep_m.reshape(-1)
            x = flat[kflat].float()
            with torch.inference_mode():
                f = sae.encode(x).cpu().numpy()
            is_img_kept = img_m.reshape(-1)[kflat].cpu().numpy()
            update_position_mass(pm_full, f, is_img_kept)
            # held-out subset (same image-content split).
            held_kept = held_m.reshape(-1)[kflat].cpu().numpy().astype(bool)
            if held_kept.any():
                update_position_mass(pm_held, f[held_kept], is_img_kept[held_kept])
    return pm_full, pm_held


def _rank_candidate_clusters(cluster_rows, per_latent, pos_mass, top_k: int = 8):
    """Rank emergent/amplified clusters as W5 candidates. Score = a combination of
    (a) how strongly the cluster is after-only/amplified (freq log2 ratio), (b) FDR
    significance (min p), and (c) image-token concentration excess over chance.
    Returns the top_k as dicts with everything W5 needs (latent ids, layer-agnostic).
    PURELY a hand-off ranking; NOT a causal claim (spec hard rule 3)."""
    import numpy as np
    chance = (pos_mass.n_image_tokens /
              (pos_mass.n_image_tokens + pos_mass.n_text_tokens)
              if (pos_mass.n_image_tokens + pos_mass.n_text_tokens) > 0 else float("nan"))
    cands = []
    for r in cluster_rows:
        if r.dominant_class not in ("emergent", "amplified"):
            continue
        img_frac = r.image_mass_fraction if r.image_mass_fraction is not None else 0.0
        img_excess = (img_frac - chance) if not np.isnan(chance) else 0.0
        # score: drift strength (freq ratio, clamped) + FDR (−log10 p) + image excess.
        drift_strength = float(np.clip(r.mean_freq_log2_ratio, 0, 6)) / 6.0
        fdr_term = float(np.clip(-np.log10(max(r.min_fdr_p, 1e-300)) / 10.0, 0, 1))
        score = drift_strength + fdr_term + max(img_excess, 0.0)
        cands.append({
            "cluster_id": r.cluster_id,
            "dominant_class": r.dominant_class,
            "n_latents": len(r.latents),
            "latent_ids": r.latents[:32],           # cap the list in the JSON
            "class_breakdown": r.class_breakdown,
            "mean_freq_before": r.mean_freq_before,
            "mean_freq_after": r.mean_freq_after,
            "mean_freq_log2_ratio": r.mean_freq_log2_ratio,
            "mean_mag_log2_ratio": r.mean_mag_log2_ratio,
            "min_fdr_p": r.min_fdr_p,
            "n_fdr_sig": r.n_fdr_sig,
            "image_mass_fraction": r.image_mass_fraction,
            "image_mass_fraction_latentwise": r.image_mass_fraction_latentwise,
            "image_excess_over_chance": img_excess,
            "candidate_score": score,
        })
    cands.sort(key=lambda d: d["candidate_score"], reverse=True)
    return cands[:top_k]


# ---------------------------------------------------------------------------
# Persist + local entrypoints.
# ---------------------------------------------------------------------------

@app.function(image=research_image, volumes=VOLUMES, timeout=600, cpu=2.0)
def _persist(result: dict) -> str:
    os.chdir("/repo")
    from pathlib import Path
    p = Path("/vol/results/w4_lm_drift/lm_feature_drift.json")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(result, indent=2, default=str))
    VOLUMES["/vol/results"].commit()
    return str(p)


@app.local_entrypoint()
def discover():
    """List the residual SAEs available per (layer, width)."""
    print(json.dumps(discover_remote.remote(), indent=2))


@app.local_entrypoint()
def w4():
    """Full W4: text-only + multimodal harvest, drift taxonomy, image concentration."""
    res = run_w4.remote()
    path = _persist.remote(res)
    res["_saved_to"] = path
    # print a compact summary (the full per-latent arrays are NOT in `res`).
    print(json.dumps({k: v for k, v in res.items() if k != "layers"}, indent=2, default=str))
    print("\n=== PER-LAYER DRIFT + IMAGE CONCENTRATION ===")
    for L, byW in res["layers"].items():
        for W, d in byW.items():
            ic = d["image_concentration_perclass_latentwise"]["per_class"]
            print(f"L{L} {W}: gate={d['sae_quality']['gate_pass']} "
                  f"counts={d['drift_counts']} "
                  f"emergent_imgfrac={ic.get('emergent',{}).get('pooled_image_mass_fraction')} "
                  f"chance={d['image_concentration_perclass_latentwise']['chance_image_fraction']:.3f}")
    print(f"\nsaved → {path}")
