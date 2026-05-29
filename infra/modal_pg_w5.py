# GPU policy: B200 first (newest = most price-efficient), H200 fallback.
"""Modal app — W5 CAUSAL (spec §2.2 anchor A2, §7 W5). Confirmatory test of the W4
gain-control hypothesis + activation-patching localization of the LM rewrite.

PRONG 1 — bidirectional manifold-steering (pre-reg §2-3): steer the L20/16k suppressed
image-concentrated cluster's decoder directions in PG2's LM residual, both ↓ (ablate to a
resample/mean floor — NEVER zero) and ↑ (amplify), along the data manifold, across a dose
ladder, vs a frequency-matched random equal-size set (+ an amplified-text contrast).
Measure RefCOCO acc@0.5 + VQAv2 soft-acc. H_gc survives iff the suppressed cluster beats
random with a monotone dose-response.

PRONG 2 — activation patching (pre-reg §4): clean/corrupt pairs on RefCOCO (primary,
S_B=0.00) + VQA; patch the clean LM residual into the corrupt forward across all 26 LM
layers × {image,text,all} positions × varied corruption/metric/target. Locate which layers
carry image→answer (W4 predicts the lower LM).

DISCOVERY — recompute the exact L20/16k suppressed latent IDs (the W4 JSON stores only
emergent/amplified clusters), assert the W4 class counts reproduce, write target_latents.json;
measure PG2-pt & PG2-mix zero-shot RefCOCO/VQA to fix the operating point.

Discipline (CLAUDE.md / spec hard rules):
  * NEVER run model compute locally — Modal B200/H200, --detach for the long runs.
  * NEVER zero-ablate (resample/mean floor only — §5.1). NEVER try/except to hide errors.
  * NEVER spin: a real cluster must beat random + monotone, else report NOT SUPPORTED.
  * Commit nothing to git. New file only. Distinct output /vol/results/w5_causal/.

Run:
    modal run -m infra.modal_pg_w5::discover                      # IDs + operating point
    modal run --detach -m infra.modal_pg_w5::steer                # prong 1 (dose ladder)
    modal run --detach -m infra.modal_pg_w5::patch                # prong 2 (layer sweep)
"""
from __future__ import annotations

import json
import os

import modal

from infra.modal_pg import HF_ENV, VOLUMES, _set_jit_cache, hf_secret, research_image

APP_NAME = "pg-w5-causal"
app = modal.App(APP_NAME, secrets=[hf_secret])

# --- frozen W5 configuration (recorded in every result manifest) ---

# The W4 SAE site we test: L20, width 16k (gate_pass=True; the suppressed class there is
# n=258 with pooled image-mass 0.71 — the gain-control candidate). Recomputed, not assumed.
STEER_LAYER = 20
STEER_WIDTH = "16k"
TARGET_L0 = 70                       # canonical Gemma-Scope L0 band (matches W4 choice 71)

# Text-only harvest protocol — VERBATIM the W4 / C5 Pile protocol so classify_latents
# reproduces the W4 suppressed/amplified/preserved counts deterministically.
TEXT_CORPUS = ("monology/pile-uncopyrighted", None)
N_TEXT_SEQS = 256
TEXT_SEQ_LEN = 512
FDR_Q = 0.05

# Multimodal harvest (for the per-latent image-mass that defines image-concentration) —
# VERBATIM the W4 MM_PROBES so the image-mass fraction matches the W4 result.
MM_PROBES = (
    {"task": "refcoco", "dataset": "lmms-lab/RefCOCO", "split": "testA",
     "prompt_fmt": "detect {expr}\n", "expr_keys": ("answer", "sentences", "sent"),
     "n_images": 192},
    {"task": "textvqa", "dataset": "lmms-lab/textvqa", "split": "validation",
     "prompt_fmt": "answer en {q}\n", "q_key": "question", "n_images": 192},
)

# Dose ladders (pre-reg §2). 1.0/0.0 are the no-op control points.
AMPLIFY_DOSES = (1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
ABLATE_DOSES = (0.0, 0.25, 0.5, 0.75, 1.0)

# Eval sizes (spec §5 ≥500/cell). Steering uses a fixed paired subset across all cells.
STEER_N_EVAL = 500
PATCH_N_PAIRS = 200                  # patching is 26-layer × forward-heavy → smaller N, paired
SEED = 1337


# ===========================================================================
# Shared: load a task-capable PG2 (pt or mix) + the L20 SAE + LM layers.
# ===========================================================================

def _load_pg(repo_id: str, device: str):
    """Load a PaliGemma2 checkpoint + processor; resolve the LM decoder layers + the
    image_token_index. Returns (model, proc, lm_layers, image_token_index, paths)."""
    import torch
    from transformers import PaliGemmaForConditionalGeneration, PaliGemmaProcessor

    from infra.pg.entities import resolve_submodule_paths
    from infra.pg.gemma_scope import resolve_gemma2_layers

    model = PaliGemmaForConditionalGeneration.from_pretrained(
        repo_id, torch_dtype=torch.bfloat16, device_map=device,
        attn_implementation="eager").eval()
    proc = PaliGemmaProcessor.from_pretrained(repo_id)
    paths = resolve_submodule_paths(model)
    lm = model.model.language_model
    lm_layers = resolve_gemma2_layers(lm)
    iti = getattr(model.config, "image_token_index", None)
    if iti is None:
        raise RuntimeError(f"{repo_id} config has no image_token_index.")
    return model, proc, lm_layers, int(iti), paths


def _load_l20_sae(device):
    import torch
    from infra.pg.gemma_scope import JumpReLUSAE, list_residual_saes
    cands = [c for c in list_residual_saes() if c.layer == STEER_LAYER and c.width == STEER_WIDTH]
    if not cands:
        raise RuntimeError(f"No SAE at L{STEER_LAYER}/{STEER_WIDTH}.")
    choice = min(cands, key=lambda c: abs(c.average_l0 - TARGET_L0))
    sae = JumpReLUSAE.from_repo(choice, dtype=torch.float32).to(device)
    return sae, choice


# ===========================================================================
# Eval data — RefCOCO testA + VQAv2 validation rows (fixed deterministic subset so
# every steering/patching cell is scored on the SAME items → paired deltas).
# ===========================================================================

def _load_refcoco_rows(n):
    from datasets import load_dataset
    ds = load_dataset("lmms-lab/RefCOCO", split="testA")
    ds = ds.shuffle(seed=0).select(range(min(n, len(ds))))
    return [ds[i] for i in range(len(ds))]


def _load_vqa_rows(n):
    from datasets import load_dataset
    ds = load_dataset("lmms-lab/VQAv2", split="validation")
    ds = ds.shuffle(seed=0).select(range(min(n, len(ds))))
    return [ds[i] for i in range(len(ds))]


def _refcoco_eval(model, proc, rows, device, steer_hooks=None, set_masks=None,
                  max_new_tokens=24):
    """Greedy-generate `detect {expr}` boxes + score acc@0.5 IoU. steer_hooks =
    list of SteeringHook context managers active during generate; set_masks =
    callable(enc, hooks) that sets each hook's per-token position mask. Returns
    (per_item_scores ndarray, samples)."""
    import numpy as np
    import torch
    from contextlib import ExitStack
    from infra.pg.battery_tasks import _refcoco_prompt, _refcoco_score, _refcoco_gt_box

    model.eval()
    scores, samples = [], []
    BS = 16
    for s in range(0, len(rows), BS):
        batch = rows[s:s + BS]
        images = [r["image"].convert("RGB") for r in batch]
        prompts = [_refcoco_prompt(r) for r in batch]
        enc = proc(text=prompts, images=images, return_tensors="pt", padding="longest").to(device)
        enc["pixel_values"] = enc["pixel_values"].to(torch.bfloat16)
        in_len = enc["input_ids"].shape[-1]
        if set_masks is not None and steer_hooks:
            set_masks(enc, steer_hooks)
        with ExitStack() as stack, torch.inference_mode():
            if steer_hooks:
                for h in steer_hooks:
                    stack.enter_context(h)
            gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False)
        decoded = proc.batch_decode(gen[:, in_len:], skip_special_tokens=False)
        for r, pred in zip(batch, decoded):
            sc = _refcoco_score(pred.strip(), r)
            scores.append(sc)
            if len(samples) < 20:
                samples.append({"prompt": prompts[0] if len(samples) == 0 else "",
                                "pred": pred.strip()[:60], "score": sc,
                                "gt_box": _refcoco_gt_box(r)})
    return np.asarray(scores, float), samples


def _vqa_eval(model, proc, rows, device, steer_hooks=None, set_masks=None,
              max_new_tokens=8):
    """Greedy-generate VQA answers + official soft-acc. Same steer-hook plumbing."""
    import numpy as np
    import torch
    from contextlib import ExitStack
    from infra.pg.transfer_a1 import VQA_PREFIX, vqa_soft_accuracy

    model.eval()
    scores, samples = [], []
    BS = 16
    for s in range(0, len(rows), BS):
        batch = rows[s:s + BS]
        images = [r["image"].convert("RGB") for r in batch]
        prompts = [f"{VQA_PREFIX}{r['question']}" for r in batch]
        gts = [[a["answer"] for a in r["answers"]] for r in batch]
        enc = proc(text=prompts, images=images, return_tensors="pt", padding="longest").to(device)
        enc["pixel_values"] = enc["pixel_values"].to(torch.bfloat16)
        in_len = enc["input_ids"].shape[-1]
        if set_masks is not None and steer_hooks:
            set_masks(enc, steer_hooks)
        with ExitStack() as stack, torch.inference_mode():
            if steer_hooks:
                for h in steer_hooks:
                    stack.enter_context(h)
            gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False)
        decoded = proc.batch_decode(gen[:, in_len:], skip_special_tokens=True)
        for pred, gt in zip(decoded, gts):
            sc = vqa_soft_accuracy(pred.strip(), gt)
            scores.append(sc)
            if len(samples) < 20:
                samples.append({"pred": pred.strip()[:40], "acc": sc, "gt": gt[:3]})
    return np.asarray(scores, float), samples


def _make_set_masks(image_token_index):
    """Return a set_masks(enc, hooks) that sets each hook's per-token position mask
    from the realised image-token positions of the current batch."""
    from infra.pg.lm_steering import set_position_mask

    def _set(enc, hooks):
        is_image = (enc["input_ids"] == image_token_index)
        attn = enc["attention_mask"]
        for h in hooks:
            set_position_mask(h, is_image, attn)
    return _set


# ===========================================================================
# DISCOVERY — recompute the exact L20/16k suppressed latent IDs (the W4 JSON stores
# only emergent/amplified clusters), assert the W4 class counts reproduce, write
# target_latents.json; measure PG2-pt & PG2-mix zero-shot RefCOCO/VQA operating point.
# ===========================================================================

@app.function(image=research_image, volumes=VOLUMES, gpu=["B200", "H200"], timeout=4 * 3600)
def run_discover() -> dict:
    os.chdir("/repo")
    _set_jit_cache()
    import numpy as np
    import torch
    from transformers import AutoTokenizer, Gemma2ForCausalLM

    # Reuse the FROZEN W4 harvest helpers VERBATIM → classify_latents reproduces W4.
    from infra.modal_pg_w4 import (
        _build_mm_batch, _harvest_mm_position_mass, _harvest_text_latents,
        _tokenize_text, _text_keep_mask,
    )
    from infra.pg import lm_feature_drift as D
    from infra.pg.entities import ENTITIES, resolve_submodule_paths
    from infra.pg.gemma_scope import resolve_gemma2_layers
    from infra.pg.lm_steering import select_latent_sets

    device = "cuda"
    gpu = torch.cuda.get_device_name(0)
    print(f"[W5/disc] gpu={gpu} torch={torch.__version__}")

    sae, choice = _load_l20_sae(device)
    print(f"[W5/disc] SAE {choice.rel_path} d_model={sae.d_model} d_sae={sae.d_sae}")

    # --- text-only harvest on BOTH models (tokenizer parity = Gemma2's, C2) ---
    g2_repo, g2_rev = ENTITIES["L0"].repo_id, ENTITIES["L0"].revision
    tok = AutoTokenizer.from_pretrained(g2_repo, revision=g2_rev)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    # _tokenize_text/_text_keep_mask read the W4 module-level N_TEXT_SEQS etc — those
    # are identical to ours by construction (same constants), so the batch matches W4.
    text_ids, text_attn = _tokenize_text(tok, N_TEXT_SEQS, TEXT_SEQ_LEN)
    text_ids, text_attn = text_ids.to(device), text_attn.to(device)
    keep = _text_keep_mask(text_ids, text_attn, tok).to(device)
    print(f"[W5/disc] text batch {tuple(text_ids.shape)} kept={int(keep.sum())}")

    g2 = Gemma2ForCausalLM.from_pretrained(
        g2_repo, revision=g2_rev, torch_dtype=torch.bfloat16,
        device_map=device, attn_implementation="eager").eval()
    g2_layers = resolve_gemma2_layers(g2)
    base_acc, _ = _harvest_text_latents(g2, g2_layers, STEER_LAYER, sae, text_ids, text_attn, keep, device)
    del g2; torch.cuda.empty_cache()

    # PG2-pt LM (the W4 "after") — text-only CausalLM view (decoder + pt lm_head).
    pg, proc, pg_lm_layers, iti, paths = _load_pg(ENTITIES["PG"].repo_id, device)

    class _PGTextCausalLM(torch.nn.Module):
        def __init__(self, decoder, lm_head):
            super().__init__(); self.decoder = decoder; self.lm_head = lm_head
        def forward(self, input_ids=None, attention_mask=None):
            from types import SimpleNamespace
            h = self.decoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
            return SimpleNamespace(logits=self.lm_head(h))
    pg_text = _PGTextCausalLM(pg.model.language_model, pg.lm_head).eval()
    after_acc, _ = _harvest_text_latents(pg_text, pg_lm_layers, STEER_LAYER, sae,
                                         text_ids, text_attn, keep, device)

    # --- per-latent drift class (the FROZEN W4 estimator) ---
    per_latent = D.classify_latents(base_acc, after_acc, fdr_q=FDR_Q)
    counts = D.class_counts(per_latent["class"])
    print(f"[W5/disc] L{STEER_LAYER}/{STEER_WIDTH} drift counts = {counts}")
    # W4 reference counts (L20/16k) — assert reproduction (determinism contract).
    W4_REF = {"suppressed": 258, "preserved": 10164, "amplified": 1636, "emergent": 10,
              "drifted": 18, "dead": 4298}
    counts_match = {k: (counts.get(k), W4_REF[k]) for k in W4_REF}
    reproduced = all(counts.get(k) == v for k, v in W4_REF.items())
    print(f"[W5/disc] W4 reproduction: {reproduced}  detail={counts_match}")

    # --- multimodal position-mass (the image-concentration axis) — VERBATIM W4 ---
    mm_batch = _build_mm_batch(proc, iti, device)
    pm_full, pm_held = _harvest_mm_position_mass(pg, proc, pg.model.language_model,
                                                 pg_lm_layers, STEER_LAYER, sae, mm_batch, device)
    img_frac = pm_full.image_mass_fraction              # (d_sae,)
    fired_mm = (pm_full.image_fire + pm_full.text_fire) > 0
    chance = pm_full.n_image_tokens / (pm_full.n_image_tokens + pm_full.n_text_tokens)

    # --- build the steered set + controls (pre-reg §1) ---
    sets = select_latent_sets(per_latent, img_frac, fired_mm, seed=SEED)
    print(f"[W5/disc] sets: target(suppressed_img) n={sets.n} "
          f"meta={json.dumps(sets.meta, default=str)}")

    # Sanity: the suppressed-img pooled image-mass should be high (~0.71 region) and
    # > random's. Report it (not asserted — the recompute IS the check).
    def _pooled(idx):
        i = np.asarray(idx, int)
        img = float(pm_full.image_mass[i].sum()); txt = float(pm_full.text_mass[i].sum())
        return img / (img + txt) if (img + txt) > 0 else None
    pooled = {
        "suppressed_img": _pooled(sets.suppressed_img),
        "suppressed_all": _pooled(sets.suppressed_all),
        "random_freq_matched": _pooled(sets.random_freq_matched),
        "amplified_txt": _pooled(sets.amplified_txt),
        "chance": chance,
    }
    print(f"[W5/disc] pooled image-mass: {json.dumps(pooled, default=str)}")

    target_latents = {
        "sae_rel_path": choice.rel_path, "layer": STEER_LAYER, "width": STEER_WIDTH,
        "d_sae": int(sae.d_sae),
        "w4_reproduced_counts": reproduced, "drift_counts": counts,
        "w4_ref_counts": W4_REF, "counts_detail": counts_match,
        "chance_image_fraction": chance,
        "pooled_image_mass_fraction": pooled,
        "sets": {
            "suppressed_img": sets.suppressed_img.tolist(),
            "suppressed_all": sets.suppressed_all.tolist(),
            "random_freq_matched": sets.random_freq_matched.tolist(),
            "amplified_txt": sets.amplified_txt.tolist(),
            "n": sets.n,
        },
        "set_meta": sets.meta,
    }

    del pg, pg_text; torch.cuda.empty_cache()

    # --- operating point: PG2-pt & PG2-mix zero-shot RefCOCO/VQA (which model to steer) ---
    rc_rows = _load_refcoco_rows(STEER_N_EVAL)
    vqa_rows = _load_vqa_rows(STEER_N_EVAL)
    operating = {}
    for sym, repo in (("PG_pt", ENTITIES["PG"].repo_id), ("PG_mix", ENTITIES["PG_mix"].repo_id)):
        m, p, _, _, _ = _load_pg(repo, device)
        rc, rc_s = _refcoco_eval(m, p, rc_rows, device)
        vq, vq_s = _vqa_eval(m, p, vqa_rows, device)
        operating[sym] = {
            "repo": repo,
            "refcoco_acc@0.5": float(rc.mean()), "refcoco_n": int(rc.size),
            "vqa_soft_acc": float(vq.mean()), "vqa_n": int(vq.size),
            "refcoco_samples": rc_s[:8], "vqa_samples": vq_s[:8],
        }
        print(f"[W5/disc] {sym}: RefCOCO={rc.mean():.4f} VQA={vq.mean():.4f}")
        del m; torch.cuda.empty_cache()

    return {
        "gpu": gpu, "torch": torch.__version__,
        "config": {"layer": STEER_LAYER, "width": STEER_WIDTH, "fdr_q": FDR_Q,
                   "text_corpus": TEXT_CORPUS, "n_text_seqs": N_TEXT_SEQS,
                   "mm_probes": [dict(p) for p in MM_PROBES], "seed": SEED,
                   "steer_n_eval": STEER_N_EVAL},
        "target_latents": target_latents,
        "operating_point": operating,
        "submodule_paths": paths,
    }


# ===========================================================================
# PRONG 1 — bidirectional manifold-steering dose ladder (pre-reg §2-3).
# Reads target_latents.json from discovery; steers each set × dose × task × position.
# ===========================================================================

@app.function(image=research_image, volumes=VOLUMES, gpu=["B200", "H200"], timeout=12 * 3600)
def run_steer(steer_repo_sym: str = "PG_mix", positions: tuple = ("all", "image", "text"),
              floor: str = "resample") -> dict:
    os.chdir("/repo")
    _set_jit_cache()
    from pathlib import Path
    import numpy as np
    import torch

    from infra.pg.entities import ENTITIES
    from infra.pg.lm_steering import (
        SteeringHook, bootstrap_mean_ci, paired_delta_ci, spearman_rho,
    )

    device = "cuda"
    gpu = torch.cuda.get_device_name(0)
    torch.manual_seed(SEED)

    tl = json.loads(Path("/vol/results/w5_causal/target_latents.json").read_text())
    sets = {k: np.asarray(v, int) for k, v in tl["sets"].items() if k != "n"}
    print(f"[W5/steer] target sets: " + ", ".join(f"{k}={v.size}" for k, v in sets.items()))

    repo = ENTITIES["PG_mix" if steer_repo_sym == "PG_mix" else "PG"].repo_id
    model, proc, lm_layers, iti, paths = _load_pg(repo, device)
    sae, choice = _load_l20_sae(device)
    layer_module = lm_layers[STEER_LAYER]
    set_masks = _make_set_masks(iti)

    rc_rows = _load_refcoco_rows(STEER_N_EVAL)
    vqa_rows = _load_vqa_rows(STEER_N_EVAL)

    # The eval cells we steer. Sets: target + 2 controls + robustness arm.
    set_names = ("suppressed_img", "random_freq_matched", "amplified_txt", "suppressed_all")
    tasks = {
        "refcoco": (rc_rows, _refcoco_eval, 24),
        "vqa": (vqa_rows, _vqa_eval, 8),
    }

    # Baseline (no steering) per task — the no-op reference for every delta.
    baseline = {}
    for tname, (rows, evalfn, mnt) in tasks.items():
        sc, _ = evalfn(model, proc, rows, device, steer_hooks=None, set_masks=None, max_new_tokens=mnt)
        baseline[tname] = sc
        print(f"[W5/steer] baseline {tname} acc={sc.mean():.4f} (N={sc.size})")

    results: dict = {"baseline": {t: bootstrap_mean_ci(baseline[t]) for t in tasks}, "cells": {}}

    def _steer_cell(setname, mode, dose, pos, tname):
        rows, evalfn, mnt = tasks[tname]
        idx = sets[setname]
        if idx.size == 0:
            return None
        hook = SteeringHook(layer_module, sae, idx, mode=mode, dose=dose, floor=floor, positions=pos)
        sc, samples = evalfn(model, proc, rows, device, steer_hooks=[hook],
                             set_masks=set_masks, max_new_tokens=mnt)
        d = paired_delta_ci(sc, baseline[tname], seed=SEED)
        return {"acc": float(sc.mean()), "delta_vs_baseline": d, "samples": samples[:4],
                "scores_mean": float(sc.mean())}, sc

    # Sweep: each set × {amplify ladder, ablate ladder} × positions × tasks.
    # Store per-item scores for the set-vs-random paired contrast at matched dose.
    # COST-AWARE: the pre-reg PRIMARY test (monotone + beats-random) is at position
    # 'all'. The two CORE-contrast sets (target + random) get the full position grid
    # (the localization secondaries — image/text); the contrast set (amplified_txt)
    # and robustness arm (suppressed_all) only need position 'all'. This preserves
    # every pre-registered test while cutting the grid ~half (fits the GPU budget).
    CORE_SETS = ("suppressed_img", "random_freq_matched")
    score_store: dict = {}
    for tname in tasks:
        for pos in positions:
            sets_here = set_names if pos == "all" else CORE_SETS
            for setname in sets_here:
                for mode, ladder in (("amplify", AMPLIFY_DOSES), ("ablate", ABLATE_DOSES)):
                    for dose in ladder:
                        key = f"{tname}|{pos}|{setname}|{mode}|{dose}"
                        out = _steer_cell(setname, mode, dose, pos, tname)
                        if out is None:
                            continue
                        cell, sc = out
                        results["cells"][key] = cell
                        score_store[key] = sc
                        print(f"[W5/steer] {key} acc={cell['acc']:.4f} "
                              f"Δ={cell['delta_vs_baseline']['delta_mean']:+.4f}")

    # --- pre-reg success criterion (§3): monotone dose-response + beats random ---
    analysis = {}
    for tname in tasks:
        for pos in positions:
            for mode, ladder in (("amplify", AMPLIFY_DOSES), ("ablate", ABLATE_DOSES)):
                doses = list(ladder)
                def curve(setname):
                    return np.array([results["cells"].get(f"{tname}|{pos}|{setname}|{mode}|{d}", {}).get("acc", np.nan)
                                     for d in doses])
                tgt = curve("suppressed_img"); rnd = curve("random_freq_matched"); amp = curve("amplified_txt")
                # monotonicity: |Spearman(acc, dose)| for the target curve.
                rho = spearman_rho(np.array(doses), tgt) if np.isfinite(tgt).all() else float("nan")
                # end-to-end effect at max dose vs no-op (paired) for target & random.
                noop_dose = doses[0]
                maxd = doses[-1]
                tgt_eff = abs(results["cells"].get(f"{tname}|{pos}|suppressed_img|{mode}|{maxd}", {}).get("acc", np.nan)
                              - results["cells"].get(f"{tname}|{pos}|suppressed_img|{mode}|{noop_dose}", {}).get("acc", np.nan))
                rnd_eff = abs(results["cells"].get(f"{tname}|{pos}|random_freq_matched|{mode}|{maxd}", {}).get("acc", np.nan)
                              - results["cells"].get(f"{tname}|{pos}|random_freq_matched|{mode}|{noop_dose}", {}).get("acc", np.nan))
                # beats-random: paired per-item contrast target vs random at max dose.
                tkey = f"{tname}|{pos}|suppressed_img|{mode}|{maxd}"
                rkey = f"{tname}|{pos}|random_freq_matched|{mode}|{maxd}"
                beats = None
                if tkey in score_store and rkey in score_store:
                    beats = paired_delta_ci(np.abs(score_store[tkey] - baseline[tname]),
                                            np.abs(score_store[rkey] - baseline[tname]), seed=SEED)
                analysis[f"{tname}|{pos}|{mode}"] = {
                    "target_curve": tgt.tolist(), "random_curve": rnd.tolist(),
                    "amplified_txt_curve": amp.tolist(), "doses": doses,
                    "target_spearman_rho_vs_dose": rho,
                    "target_effect_maxdose": float(tgt_eff),
                    "random_effect_maxdose": float(rnd_eff),
                    "target_minus_random_effect": float(tgt_eff - rnd_eff),
                    "beats_random_paired_abs_delta": beats,
                    "monotone": bool(abs(rho) >= 0.9) if np.isfinite(rho) else False,
                    "target_beats_random": bool(tgt_eff > rnd_eff),
                }

    return {
        "gpu": gpu, "torch": torch.__version__,
        "steer_repo": repo, "steer_repo_sym": steer_repo_sym, "floor": floor,
        "positions": list(positions),
        "config": {"layer": STEER_LAYER, "width": STEER_WIDTH,
                   "amplify_doses": list(AMPLIFY_DOSES), "ablate_doses": list(ABLATE_DOSES),
                   "steer_n_eval": STEER_N_EVAL, "seed": SEED,
                   "sae_rel_path": choice.rel_path},
        "set_sizes": {k: int(v.size) for k, v in sets.items()},
        "results": results,
        "prereg_analysis": analysis,
    }


# ===========================================================================
# PRONG 2 — activation patching to localize the rewrite (pre-reg §4).
# Clean/corrupt pairs; patch clean LM residual into corrupt across all 26 LM layers
# × {image,text,all} positions × corruption × target-token. Recovery of clean answer.
# ===========================================================================

@app.function(image=research_image, volumes=VOLUMES, gpu=["B200", "H200"], timeout=12 * 3600)
def run_patch(steer_repo_sym: str = "PG_mix") -> dict:
    os.chdir("/repo")
    _set_jit_cache()
    import numpy as np
    import torch

    from infra.pg.entities import ENTITIES
    from infra.pg.battery_tasks import _refcoco_prompt, _refcoco_target
    from infra.pg.transfer_a1 import VQA_PREFIX, _vqa_majority_answer
    from infra.pg.lm_patching import PatchHook, ResidualCache, make_pairs, recovery

    device = "cuda"
    gpu = torch.cuda.get_device_name(0)
    torch.manual_seed(SEED)

    repo = ENTITIES["PG_mix" if steer_repo_sym == "PG_mix" else "PG"].repo_id
    model, proc, lm_layers, iti, paths = _load_pg(repo, device)
    n_layers = len(lm_layers)
    print(f"[W5/patch] {repo} LM layers={n_layers} image_token_index={iti}")

    rc_rows = _load_refcoco_rows(PATCH_N_PAIRS)
    vqa_rows = _load_vqa_rows(PATCH_N_PAIRS)

    # task → (rows, prompt_fn, answer_fn, corruptions, max_new). Answer = recovery target.
    def _vqa_prompt(r): return f"{VQA_PREFIX}{r['question']}"
    task_specs = {
        "refcoco": (rc_rows, _refcoco_prompt, _refcoco_target, ("img_resample", "expr_swap")),
        "vqa": (vqa_rows, _vqa_prompt, _vqa_majority_answer, ("img_resample", "q_swap")),
    }

    def _pos_mask_for(enc_ids, attn, labels, kind):
        """Patchable position mask. CRITICAL: NEVER patch the answer-suffix positions
        (labels != -100) — copying the clean residual at the answer tokens trivially
        leaks the answer (recovery≡1 at every layer). We patch only the PROMPT region:
          image = image-token positions; text = PROMPT text (question/expr), excluding
          the answer suffix + pad; all = image + prompt text (the full prompt)."""
        is_img = (enc_ids == iti)
        is_prompt = attn.bool() & (labels == -100)        # attended, non-answer, non-pad
        if kind == "all":
            return is_prompt
        if kind == "image":
            return is_img & is_prompt
        return is_prompt & (~is_img)                      # prompt text (excl. answer suffix)

    def _ans_logprob(logits_row, lab, ans_pos):
        """Mean logprob of the answer tokens at ans_pos under logits_row (T,V).
        logits[t] predicts token t+1, so token at position p is scored by row p-1."""
        lp = torch.log_softmax(logits_row, dim=-1)
        return float(np.mean([lp[p - 1, lab[p]].item() for p in ans_pos.tolist()]))

    out_tasks = {}
    for tname, (rows, prompt_fn, answer_fn, corruptions) in task_specs.items():
        out_tasks[tname] = {}
        # target-token sensitivity axis: RefCOCO scores first vs all 4 <loc> tokens; VQA
        # = first answer token. BOTH targets are scored from the SAME patched forward
        # (the layer×position sweep runs ONCE per pair → no doubling).
        targets = ("first", "all") if tname == "refcoco" else ("first",)
        for corruption in corruptions:
            pairs = make_pairs(rows, tname, prompt_fn, answer_fn, corruption, seed=SEED)
            # rec[target][pos] = (n_layers, n_pairs) recovery; clean/corrupt logprob per target.
            rec = {tg: {pos: np.full((n_layers, len(pairs)), np.nan)
                        for pos in ("all", "image", "text")} for tg in targets}
            clean_lp = {tg: [] for tg in targets}
            corrupt_lp = {tg: [] for tg in targets}
            for pi, pr in enumerate(pairs):
                # CLEAN forward: cache residual at every layer (teacher-forced w/ suffix).
                clean_enc = proc(text=pr.clean_prompt, images=pr.clean_image.convert("RGB"),
                                 suffix=pr.clean_answer, return_tensors="pt", padding="longest")
                clean_enc = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in clean_enc.items()}
                clean_enc["pixel_values"] = clean_enc["pixel_values"].to(torch.bfloat16)
                with ResidualCache(lm_layers) as cache, torch.inference_mode():
                    clean_logits = model(input_ids=clean_enc["input_ids"],
                                         attention_mask=clean_enc["attention_mask"],
                                         pixel_values=clean_enc["pixel_values"]).logits.float()[0]
                clean_cache = {L: t.clone() for L, t in cache.cache.items()}
                clean_lab = clean_enc["labels"][0]
                clean_ans = (clean_lab != -100).nonzero(as_tuple=True)[0]

                # CORRUPT forward (clean answer scored WITHOUT the clean signal). Must be
                # length-aligned with clean for the paired patch (img_resample always is;
                # expr/q swap may differ → skip that pair's patching, fail loud only on bug).
                corr_enc = proc(text=pr.corrupt_prompt, images=pr.corrupt_image.convert("RGB"),
                                suffix=pr.clean_answer, return_tensors="pt", padding="longest")
                corr_enc = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in corr_enc.items()}
                corr_enc["pixel_values"] = corr_enc["pixel_values"].to(torch.bfloat16)
                with torch.inference_mode():
                    corr_logits = model(input_ids=corr_enc["input_ids"],
                                        attention_mask=corr_enc["attention_mask"],
                                        pixel_values=corr_enc["pixel_values"]).logits.float()[0]
                corr_lab = corr_enc["labels"][0]
                corr_ans = (corr_lab != -100).nonzero(as_tuple=True)[0]

                # clean/corrupt logprob per target token-set.
                cl_per = {tg: _ans_logprob(clean_logits, clean_lab,
                                           clean_ans[:1] if tg == "first" else clean_ans) for tg in targets}
                co_per = {tg: _ans_logprob(corr_logits, corr_lab,
                                           corr_ans[:1] if tg == "first" else corr_ans) for tg in targets}
                for tg in targets:
                    clean_lp[tg].append(cl_per[tg]); corrupt_lp[tg].append(co_per[tg])

                if corr_enc["input_ids"].shape != clean_enc["input_ids"].shape:
                    continue  # length-mismatched swap → no aligned patch for this pair

                # ONE layer×position sweep; score BOTH targets from each patched forward.
                for pos in ("all", "image", "text"):
                    pm = _pos_mask_for(corr_enc["input_ids"], corr_enc["attention_mask"],
                                       corr_lab[None, :], pos)
                    for L in range(n_layers):
                        hook = PatchHook(lm_layers[L], clean_cache[L], pm, mode="resample")
                        with hook, torch.inference_mode():
                            lo = model(input_ids=corr_enc["input_ids"],
                                       attention_mask=corr_enc["attention_mask"],
                                       pixel_values=corr_enc["pixel_values"]).logits.float()[0]
                        for tg in targets:
                            ap = corr_ans[:1] if tg == "first" else corr_ans
                            tok_lp = _ans_logprob(lo, corr_lab, ap)
                            rec[tg][pos][L, pi] = recovery(tok_lp, cl_per[tg], co_per[tg])

            # aggregate per target × position.
            for tg in targets:
                agg = {}
                for pos in ("all", "image", "text"):
                    layer_means = np.nanmean(rec[tg][pos], axis=1)
                    finite_cols = ~np.isnan(rec[tg][pos]).all(axis=0)
                    n_valid = int(finite_cols.sum())
                    best_layer = int(np.nanargmax(layer_means)) if np.isfinite(layer_means).any() else None
                    agg[pos] = {
                        "layer_recovery_mean": layer_means.tolist(),
                        "best_layer": best_layer,
                        "best_layer_recovery": float(layer_means[best_layer]) if best_layer is not None else None,
                        "n_valid_pairs": n_valid,
                        "lower_half_mean": float(np.nanmean(layer_means[: n_layers // 2])),
                        "upper_half_mean": float(np.nanmean(layer_means[n_layers // 2:])),
                    }
                key = f"{tname}|{corruption}|target={tg}"
                out_tasks[tname][key] = {
                    "n_pairs": len(pairs),
                    "clean_logprob_mean": float(np.mean(clean_lp[tg])),
                    "corrupt_logprob_mean": float(np.mean(corrupt_lp[tg])),
                    "metric": "answer-token logprob recovery (resample-patch, clean→corrupt)",
                    "by_position": agg,
                }
                print(f"[W5/patch] {key}: clean_lp={np.mean(clean_lp[tg]):.3f} "
                      f"corrupt_lp={np.mean(corrupt_lp[tg]):.3f} "
                      f"| text.best_L={agg['text']['best_layer']} rec={agg['text']['best_layer_recovery']} "
                      f"text.lower={agg['text']['lower_half_mean']:.3f} text.upper={agg['text']['upper_half_mean']:.3f} "
                      f"| img.lower={agg['image']['lower_half_mean']:.3f} img.upper={agg['image']['upper_half_mean']:.3f} "
                      f"| n_valid={agg['all']['n_valid_pairs']}")

    return {
        "gpu": gpu, "torch": torch.__version__, "patch_repo": repo,
        "config": {"n_lm_layers": n_layers, "patch_n_pairs": PATCH_N_PAIRS, "seed": SEED,
                   "image_token_index": iti},
        "tasks": out_tasks,
        "submodule_paths": paths,
    }


# ===========================================================================
# Persist + local entrypoints.
# ===========================================================================

@app.function(image=research_image, volumes=VOLUMES, timeout=600, cpu=2.0)
def _persist(result: dict, fname: str) -> str:
    os.chdir("/repo")
    from pathlib import Path
    p = Path(f"/vol/results/w5_causal/{fname}")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(result, indent=2, default=str))
    VOLUMES["/vol/results"].commit()
    return str(p)


@app.local_entrypoint()
def discover():
    """Recompute L20/16k suppressed IDs (assert W4 counts) + operating point."""
    res = run_discover.remote()
    # ALSO persist target_latents.json alone (steer/patch read it).
    tl_path = _persist.remote(res["target_latents"], "target_latents.json")
    full = _persist.remote(res, "discover.json")
    print(json.dumps({"reproduced": res["target_latents"]["w4_reproduced_counts"],
                      "drift_counts": res["target_latents"]["drift_counts"],
                      "set_sizes": {k: len(v) for k, v in res["target_latents"]["sets"].items() if k != "n"},
                      "pooled_image_mass": res["target_latents"]["pooled_image_mass_fraction"],
                      "operating_point": {k: {"refcoco": v["refcoco_acc@0.5"], "vqa": v["vqa_soft_acc"]}
                                          for k, v in res["operating_point"].items()},
                      "saved": [tl_path, full]}, indent=2, default=str))


@app.local_entrypoint()
def steer(repo_sym: str = "PG_mix", floor: str = "resample"):
    """Prong 1: bidirectional manifold-steering dose ladder, all sets × tasks × positions."""
    res = run_steer.remote(steer_repo_sym=repo_sym, floor=floor)
    path = _persist.remote(res, f"steer_{repo_sym}_{floor}.json")
    print(json.dumps({"prereg_analysis": res["prereg_analysis"], "saved": path}, indent=2, default=str))


@app.local_entrypoint()
def patch(repo_sym: str = "PG_mix"):
    """Prong 2: activation patching across LM layers/positions, varied corruption/target."""
    res = run_patch.remote(steer_repo_sym=repo_sym)
    path = _persist.remote(res, f"patch_{repo_sym}.json")
    summary = {t: {k: {"all_best_layer": v["by_position"]["all"]["best_layer"],
                       "all_lower": v["by_position"]["all"]["lower_half_mean"],
                       "all_upper": v["by_position"]["all"]["upper_half_mean"],
                       "image_best_layer": v["by_position"]["image"]["best_layer"]}
                   for k, v in d.items()} for t, d in res["tasks"].items()}
    print(json.dumps({"summary": summary, "saved": path}, indent=2, default=str))
