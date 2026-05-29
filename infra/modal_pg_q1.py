# GPU policy: B200 first (newest = most price-efficient), H200 fallback.
"""Modal app — Q1: GENERALISE the W5 suppression-steering finding across the full
5-task battery (autonomous queue research/2026-05-26_autonomous_queue.md).

W5 showed: bidirectionally manifold-steering the suppressed image-concentrated LM
cluster (L20/16k — the W4 gain-control target) causally perturbs RefCOCO grounding
(beats a frequency-matched random set, monotone dose-response, FDR), but the effect
was RefCOCO-SPECIFIC (VQA showed only a generic high-dose confound). Q1: is the
mechanism GENERAL across the 5 battery tasks, or genuinely RefCOCO-specific?

This app REUSES VERBATIM:
  * the W5 steering harness `infra.pg.lm_steering` (SteeringHook, resample/mean floor —
    NEVER zero; spearman_rho, paired_delta_ci, bootstrap_mean_ci);
  * the W5 steering TARGET + frequency-matched random control from
    /vol/results/w5_causal/target_latents.json (do NOT re-pick — same n=87 suppressed
    image cluster vs n=87 freq-matched random);
  * the W5 L20/16k SAE choice + PG2 loader (verbatim copy of modal_pg_w5._load_pg /
    _load_l20_sae, same dose ladders, same SEED);
  * the 5 battery tasks' prompts + metrics from `infra.pg.battery_tasks`
    (VQAv2 soft-acc, COCO-Caption CIDEr, RefCOCO acc@0.5, TextVQA ANLS, VSR acc).

What is NEW (vs W5, which steered RefCOCO + VQA only): a single generic steered-eval
that threads EVERY battery task's (prompt_fn, score_fn, image_fn) through the SAME
SteeringHook plumbing, so all 5 tasks get the identical intervention. CIDEr is scored
PER-ITEM (CIDEr-D is per-candidate against the corpus IDF) so the paired bootstrap
contrast is well-defined for captioning too.

Pre-reg-style read (mirrors W5 §3): per task, position 'all', each mode (amplify↓/
ablate-to-floor↑) — target dose curve, Spearman ρ vs dose (monotone if |ρ|≥0.9),
target-minus-random max-dose effect, beats-random paired |Δ| bootstrap CI, and BH-FDR
across the 5 tasks. Question: do GROUNDING-heavy tasks (RefCOCO, VSR, maybe TextVQA)
move more than NON-grounding (VQAv2, captioning)? Or uniform / RefCOCO-only?

Discipline (CLAUDE.md / queue guardrails):
  * NEVER run model compute locally — Modal B200/H200; durable launch (blocking
    `modal run` OR --detach) so the session ending does not kill the run.
  * NEVER zero-ablate (resample/mean floor only). NEVER try/except to hide errors.
  * Controls: target vs frequency-matched random (same n), dose ladder, FDR across
    tasks. A claim must beat the RANDOM control, not just zero. EXPLORATORY label.
  * Commit nothing to git. New file only. Output → /vol/results/q1_steer_battery/.

Run (durable):
    modal run --detach -m infra.modal_pg_q1::steer            # the 5-task dose ladder
    modal run         -m infra.modal_pg_q1::verdict           # local-only read (no GPU)
"""
from __future__ import annotations

import json
import os

import modal

from infra.image_base import vla_image_base
from infra.modal_pg import HF_ENV, VOLUMES, _set_jit_cache, hf_secret

APP_NAME = "pg-q1-steer-battery"

# The shared research_image lacks the COCO-Caption metric stack. Q1 evaluates the
# CIDEr battery task, so we build the IDENTICAL image to modal_pg_a1_battery.battery_image
# (which produced the A1 battery CIDEr numbers): vla_image_base (the project's pinned
# torch 2.12.0 / transformers 5.x stack) + default-jre-headless (PTBTokenizer shells out
# to a bundled Stanford CoreNLP jar → needs Java) + pycocoevalcap==1.2 (canonical CIDEr-D,
# the metric PaliGemma reports). peft is dropped (Q1 trains nothing — eval-only steering).
# add_local_dir LAST (Modal restriction): editing harness code never busts the pip layers.
q1_image = (
    vla_image_base()
    .apt_install("default-jre-headless")
    .pip_install(
        "huggingface_hub==1.16.1",
        "nnsight==0.7.0",
        "datasets==4.8.5",
        "scikit-learn==1.8.0",
        "scipy==1.17.1",
        "einops==0.8.2",
        "pycocoevalcap==1.2",
    )
    .env(HF_ENV)
    .add_local_dir("infra", "/repo/infra")  # MUST be last (Modal restriction)
)

app = modal.App(APP_NAME, secrets=[hf_secret])

# --- frozen config, IDENTICAL to W5 (recorded in the manifest) ---
STEER_LAYER = 20
STEER_WIDTH = "16k"
TARGET_L0 = 70                          # canonical Gemma-Scope L0 band (W5 picked l0_71)
SEED = 1337

# Dose ladders — VERBATIM W5 (modal_pg_w5). 1.0/0.0 are the no-op control points.
AMPLIFY_DOSES = (1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
ABLATE_DOSES = (0.0, 0.25, 0.5, 0.75, 1.0)

# Eval size per cell (W5 used 500). Steering uses a fixed paired subset across cells.
STEER_N_EVAL = 500

TARGET_JSON = "/vol/results/w5_causal/target_latents.json"
OUT_DIR = "/vol/results/q1_steer_battery"


# ===========================================================================
# PG2 + SAE loaders — VERBATIM modal_pg_w5._load_pg / _load_l20_sae (same model,
# same SAE choice → the steering intervention is byte-identical to W5's).
# ===========================================================================

def _load_pg(repo_id: str, device: str):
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


def _make_set_masks(image_token_index):
    """set_masks(enc, hooks) — records the realised image-token positions on each
    SteeringHook before generate (decode-robust; VERBATIM modal_pg_w5)."""
    from infra.pg.lm_steering import set_position_mask

    def _set(enc, hooks):
        is_image = (enc["input_ids"] == image_token_index)
        attn = enc["attention_mask"]
        for h in hooks:
            set_position_mask(h, is_image, attn)
    return _set


# ===========================================================================
# Battery-task binding. RefCOCO/TextVQA/COCO come fully specified from
# battery_tasks.TASKS; VQAv2 + the spatial (VSR) task are bound here (VQAv2 is the
# A1 anchor task — its TaskSpec lives in transfer_a1, not battery_tasks; VSR is
# resolved by the battery probe). All 5 share ONE generic steered-eval.
# ===========================================================================

def _build_vqav2_taskspec():
    """A battery_tasks.TaskSpec for VQAv2 (the A1 anchor task) so it runs through the
    SAME generic steered-eval as the other four. Prompt/metric = transfer_a1's
    (VQA_PREFIX, vqa_soft_accuracy) — the EXACT estimand used for A1/W5 VQA."""
    from infra.pg.battery_tasks import TaskSpec
    from infra.pg.transfer_a1 import VQA_PREFIX, _vqa_majority_answer, vqa_soft_accuracy

    def prompt_fn(row):
        return f"{VQA_PREFIX}{row['question']}"

    def score_fn(pred, row):
        gts = [a["answer"] for a in row["answers"]]
        return vqa_soft_accuracy(pred.strip(), gts)

    return TaskSpec(
        name="vqav2",
        dataset="lmms-lab/VQAv2",
        train_split="validation",
        eval_split="validation",
        prompt_prefix=VQA_PREFIX,
        metric_name="VQAv2 soft-acc",
        metric_source="VQAv2 soft-accuracy — Goyal et al. 2017; transfer_a1.vqa_soft_accuracy",
        prompt_source="big_vision VQA prefix 'answer en '",
        target_fn=_vqa_majority_answer,
        prompt_fn=prompt_fn,
        score_fn=score_fn,
        max_new_tokens=8,
        max_label_len=8,
    )


def _build_battery_specs():
    """Return the 5 battery TaskSpecs in a fixed order. RefCOCO/TextVQA/COCO from
    battery_tasks.TASKS verbatim; VQAv2 bound here; VSR resolved via the battery
    probe + build_spatial_taskspec (real schema, no assumption)."""
    from infra.pg.battery_tasks import (
        TASKS, build_spatial_taskspec, _probe_spatial,
    )
    specs = {
        "vqav2": _build_vqav2_taskspec(),
        "coco_captions": TASKS["coco_captions"],
        "refcoco": TASKS["refcoco"],
        "textvqa": TASKS["textvqa"],
    }
    # VSR (spatial) — resolve from the real hub schema (raises if neither VSR/What'sUp
    # usable; that is a fail-loud, not a hidden skip).
    specs["vsr"] = build_spatial_taskspec(_probe_spatial())
    return specs


def _load_eval_rows(spec, n):
    """Load a deterministic shuffled eval subset for a battery task (shuffle seed 0,
    matching the W5 RefCOCO/VQA subset convention). For same_split_disjoint tasks
    (COCO-Caption) the eval slice is the first n of the shuffled labelled split —
    DISJOINT from any training slice (we do no training here, but keep the convention
    so the rows match the A1 battery eval items)."""
    from datasets import load_dataset

    def _load(split, data_files, no_checks):
        kw = {"split": split}
        if data_files:
            kw["data_files"] = data_files
        if no_checks:
            kw["verification_mode"] = "no_checks"
        return load_dataset(spec.dataset, **kw)

    if spec.same_split_disjoint:
        full = _load(spec.eval_split, spec.eval_data_files, spec.eval_no_checks).shuffle(seed=0)
        n_eval = min(n, len(full) // 2)
        ds = full.select(range(n_eval))
    else:
        ds = _load(spec.eval_split, spec.eval_data_files, spec.eval_no_checks)
        ds = ds.shuffle(seed=0).select(range(min(n, len(ds))))
    return [ds[i] for i in range(len(ds))]


# ===========================================================================
# Generic steered-eval — threads EVERY task's (prompt_fn, score_fn, image_fn) through
# the SAME SteeringHook plumbing as the W5 _refcoco_eval / _vqa_eval. Returns
# PER-ITEM scores (paired bootstrap needs them). CIDEr is scored per-item below.
# ===========================================================================

def _generate_decoded(model, proc, spec, rows, device, steer_hooks, set_masks):
    """Greedy-generate for one task over `rows`; return (decoded_list, prompts_list).
    Identical decode plumbing to W5: pixel_values→bf16, optional steer hooks + masks,
    keep_special only for RefCOCO (its <loc> tokens are special)."""
    import torch
    from contextlib import ExitStack

    model.eval()
    BS = 16
    keep_special = spec.name == "refcoco"
    decoded_all, prompts_all = [], []
    for s in range(0, len(rows), BS):
        batch = rows[s:s + BS]
        images = [spec.image_fn(r).convert("RGB") for r in batch]
        prompts = [spec.prompt_fn(r) for r in batch]
        enc = proc(text=prompts, images=images, return_tensors="pt", padding="longest").to(device)
        enc["pixel_values"] = enc["pixel_values"].to(torch.bfloat16)
        in_len = enc["input_ids"].shape[-1]
        if set_masks is not None and steer_hooks:
            set_masks(enc, steer_hooks)
        with ExitStack() as stack, torch.inference_mode():
            if steer_hooks:
                for h in steer_hooks:
                    stack.enter_context(h)
            gen = model.generate(**enc, max_new_tokens=spec.max_new_tokens, do_sample=False)
        decoded = proc.batch_decode(gen[:, in_len:], skip_special_tokens=not keep_special)
        decoded_all.extend(d.strip() for d in decoded)
        prompts_all.extend(prompts)
    return decoded_all, prompts_all


def _per_item_cider(decoded, rows):
    """PER-ITEM CIDEr-D for the steering bootstrap. CIDEr-D scores each candidate
    against its reference set using corpus document frequencies (IDF) computed over
    the WHOLE reference corpus — so we fit IDF once on the full eval corpus, then
    score each candidate individually (Cider().compute_score returns per-image scores
    as its 2nd output). This is the canonical per-item CIDEr, not a re-derivation."""
    import numpy as np
    from pycocoevalcap.cider.cider import Cider
    from pycocoevalcap.tokenizer.ptbtokenizer import PTBTokenizer
    from infra.pg.battery_tasks import _coco_caps

    def _wrap(d):
        return {k: [{"caption": c} for c in v] for k, v in d.items()}

    cand = {i: [decoded[i]] for i in range(len(rows))}
    ref = {i: _coco_caps(rows[i]) for i in range(len(rows))}
    tok = PTBTokenizer()
    gts = tok.tokenize(_wrap(ref))
    res = tok.tokenize(_wrap(cand))
    _, per_img = Cider().compute_score(gts, res)   # per_img: (N,) per-candidate CIDEr-D
    return np.asarray(per_img, dtype=float)


def _steered_eval(model, proc, spec, rows, device, steer_hooks=None, set_masks=None):
    """Per-item scores for one (task, steering-cell). CIDEr is corpus-IDF per-item;
    all other tasks are per-item score_fn (VQA soft-acc / acc@0.5 / ANLS / accuracy)."""
    import numpy as np
    decoded, prompts = _generate_decoded(model, proc, spec, rows, device, steer_hooks, set_masks)
    if spec.name == "coco_captions":
        scores = _per_item_cider(decoded, rows)
    else:
        scores = np.asarray([spec.score_fn(decoded[i], rows[i]) for i in range(len(rows))], float)
    samples = [{"prompt": prompts[i], "pred": decoded[i][:60],
                "score": float(scores[i])} for i in range(min(4, len(rows)))]
    return scores, samples


# ===========================================================================
# THE Q1 RUN — steer the W5 target + freq-matched random across the dose ladder on
# ALL 5 battery tasks, position 'all'. Reuse the W5 target_latents.json verbatim.
# ===========================================================================

@app.function(image=q1_image, volumes=VOLUMES, gpu=["B200", "H200"], timeout=12 * 3600)
def run_steer(steer_repo_sym: str = "PG_mix", floor: str = "resample") -> dict:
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

    # --- reuse the W5 target + freq-matched random control VERBATIM (do NOT re-pick) ---
    tl = json.loads(Path(TARGET_JSON).read_text())
    if not tl.get("w4_reproduced_counts", False):
        raise RuntimeError("W5 target_latents.json did not reproduce W4 counts — refuse to steer.")
    sets = {k: np.asarray(v, int) for k, v in tl["sets"].items() if k != "n"}
    # Q1 PRIMARY contrast = the SAME two W5 sets: target vs frequency-matched random.
    CORE_SETS = ("suppressed_img", "random_freq_matched")
    print(f"[Q1/steer] reusing W5 sets: " +
          ", ".join(f"{k}={sets[k].size}" for k in CORE_SETS) +
          f"  (pooled img-mass target={tl['pooled_image_mass_fraction']['suppressed_img']:.3f} "
          f"random={tl['pooled_image_mass_fraction']['random_freq_matched']:.3f})")

    repo = ENTITIES["PG_mix" if steer_repo_sym == "PG_mix" else "PG"].repo_id
    model, proc, lm_layers, iti, paths = _load_pg(repo, device)
    sae, choice = _load_l20_sae(device)
    layer_module = lm_layers[STEER_LAYER]
    set_masks = _make_set_masks(iti)
    print(f"[Q1/steer] {repo}  SAE {choice.rel_path}  iti={iti}  layer={STEER_LAYER}")

    # --- the 5 battery tasks (verbatim battery_tasks prompts/metrics) ---
    specs = _build_battery_specs()
    task_order = ("vqav2", "coco_captions", "refcoco", "textvqa", "vsr")
    grounding = {"vqav2": False, "coco_captions": False,
                 "refcoco": True, "textvqa": True, "vsr": True}
    rows = {t: _load_eval_rows(specs[t], STEER_N_EVAL) for t in task_order}
    for t in task_order:
        print(f"[Q1/steer] task={t} grounding={grounding[t]} "
              f"metric={specs[t].metric_name} n_eval={len(rows[t])} "
              f"dataset={specs[t].dataset}/{specs[t].eval_split}")

    # --- baseline (no steering) per task — the no-op reference for every delta ---
    baseline = {}
    for t in task_order:
        sc, smp = _steered_eval(model, proc, specs[t], rows[t], device)
        baseline[t] = sc
        print(f"[Q1/steer] baseline {t}={sc.mean():.4f} (N={sc.size})  sample={smp[0]['pred']!r}")

    results = {"baseline": {t: bootstrap_mean_ci(baseline[t]) for t in task_order}, "cells": {}}
    score_store: dict = {}

    def _steer_cell(setname, mode, dose, t):
        idx = sets[setname]
        if idx.size == 0:
            return None
        hook = SteeringHook(layer_module, sae, idx, mode=mode, dose=dose,
                            floor=floor, positions="all")
        sc, samples = _steered_eval(model, proc, specs[t], rows[t], device,
                                    steer_hooks=[hook], set_masks=set_masks)
        d = paired_delta_ci(sc, baseline[t], seed=SEED)
        return {"acc": float(sc.mean()), "delta_vs_baseline": d, "samples": samples}, sc

    # Sweep: each CORE set × {amplify ladder, ablate ladder} × 5 tasks, position 'all'.
    for t in task_order:
        for setname in CORE_SETS:
            for mode, ladder in (("amplify", AMPLIFY_DOSES), ("ablate", ABLATE_DOSES)):
                for dose in ladder:
                    key = f"{t}|all|{setname}|{mode}|{dose}"
                    out = _steer_cell(setname, mode, dose, t)
                    if out is None:
                        continue
                    cell, sc = out
                    results["cells"][key] = cell
                    score_store[key] = sc
                    print(f"[Q1/steer] {key} acc={cell['acc']:.4f} "
                          f"Δ={cell['delta_vs_baseline']['delta_mean']:+.4f}")

    # --- per-task pre-reg-style read (mirrors W5 §3): monotone + beats-random ---
    analysis = {}
    for t in task_order:
        for mode, ladder in (("amplify", AMPLIFY_DOSES), ("ablate", ABLATE_DOSES)):
            doses = list(ladder)

            def curve(setname):
                return np.array([results["cells"].get(f"{t}|all|{setname}|{mode}|{d}", {}).get("acc", np.nan)
                                 for d in doses])
            tgt = curve("suppressed_img"); rnd = curve("random_freq_matched")
            rho = spearman_rho(np.array(doses), tgt) if np.isfinite(tgt).all() else float("nan")
            noop_dose, maxd = doses[0], doses[-1]
            tgt_eff = abs(results["cells"].get(f"{t}|all|suppressed_img|{mode}|{maxd}", {}).get("acc", np.nan)
                          - results["cells"].get(f"{t}|all|suppressed_img|{mode}|{noop_dose}", {}).get("acc", np.nan))
            rnd_eff = abs(results["cells"].get(f"{t}|all|random_freq_matched|{mode}|{maxd}", {}).get("acc", np.nan)
                          - results["cells"].get(f"{t}|all|random_freq_matched|{mode}|{noop_dose}", {}).get("acc", np.nan))
            tkey = f"{t}|all|suppressed_img|{mode}|{maxd}"
            rkey = f"{t}|all|random_freq_matched|{mode}|{maxd}"
            beats = None
            if tkey in score_store and rkey in score_store:
                # PAIRED |Δ_target| - |Δ_random| per item at max dose (same eval items).
                beats = paired_delta_ci(np.abs(score_store[tkey] - baseline[t]),
                                        np.abs(score_store[rkey] - baseline[t]), seed=SEED)
            analysis[f"{t}|all|{mode}"] = {
                "task": t, "grounding": grounding[t], "mode": mode, "doses": doses,
                "target_curve": tgt.tolist(), "random_curve": rnd.tolist(),
                "target_spearman_rho_vs_dose": rho,
                "monotone": bool(abs(rho) >= 0.9) if np.isfinite(rho) else False,
                "target_effect_maxdose": float(tgt_eff),
                "random_effect_maxdose": float(rnd_eff),
                "target_minus_random_effect": float(tgt_eff - rnd_eff),
                "target_beats_random": bool(tgt_eff > rnd_eff),
                "beats_random_paired_abs_delta": beats,
            }

    return {
        "gpu": gpu, "torch": torch.__version__,
        "steer_repo": repo, "steer_repo_sym": steer_repo_sym, "floor": floor,
        "reused_target_json": TARGET_JSON,
        "target_provenance": {
            "layer": tl["layer"], "width": tl["width"], "sae_rel_path": tl.get("sae_rel_path"),
            "w4_reproduced_counts": tl["w4_reproduced_counts"],
            "pooled_image_mass_fraction": tl["pooled_image_mass_fraction"],
            "set_sizes": {k: int(sets[k].size) for k in CORE_SETS},
        },
        "config": {"layer": STEER_LAYER, "width": STEER_WIDTH,
                   "amplify_doses": list(AMPLIFY_DOSES), "ablate_doses": list(ABLATE_DOSES),
                   "steer_n_eval": STEER_N_EVAL, "seed": SEED,
                   "sae_rel_path": choice.rel_path, "position": "all"},
        "task_order": list(task_order), "grounding": grounding,
        "task_meta": {t: {"dataset": specs[t].dataset, "eval_split": specs[t].eval_split,
                          "metric": specs[t].metric_name} for t in task_order},
        "results": results,
        "prereg_analysis": analysis,
        "submodule_paths": paths,
    }


# ===========================================================================
# Persist + entrypoints.
# ===========================================================================

@app.function(image=q1_image, volumes=VOLUMES, timeout=600, cpu=2.0)
def _persist(result: dict, fname: str) -> str:
    os.chdir("/repo")
    from pathlib import Path
    p = Path(f"{OUT_DIR}/{fname}")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(result, indent=2, default=str))
    VOLUMES["/vol/results"].commit()
    return str(p)


@app.function(image=q1_image, volumes=VOLUMES, gpu=["B200", "H200"], timeout=2 * 3600)
def run_smoke(n: int = 12) -> dict:
    """Cheap pre-flight (tiny n): resolve all 5 battery TaskSpecs (incl. VSR via the
    probe), load n eval rows each, run baseline + ONE amplify-dose steering cell per
    task end-to-end. Confirms the prompt/metric/image wiring + the SteeringHook + the
    per-item CIDEr path BEFORE the full fan-out. Numbers are meaningless at n=12 — only
    that every path runs + the W5 target reuses cleanly. Fails loud on any wiring bug."""
    os.chdir("/repo")
    _set_jit_cache()
    from pathlib import Path
    import numpy as np
    import torch

    from infra.pg.entities import ENTITIES
    from infra.pg.lm_steering import SteeringHook

    device = "cuda"
    torch.manual_seed(SEED)
    tl = json.loads(Path(TARGET_JSON).read_text())
    sets = {k: np.asarray(v, int) for k, v in tl["sets"].items() if k != "n"}
    repo = ENTITIES["PG_mix"].repo_id
    model, proc, lm_layers, iti, paths = _load_pg(repo, device)
    sae, choice = _load_l20_sae(device)
    layer_module = lm_layers[STEER_LAYER]
    set_masks = _make_set_masks(iti)

    specs = _build_battery_specs()
    task_order = ("vqav2", "coco_captions", "refcoco", "textvqa", "vsr")
    out = {"w4_reproduced": tl.get("w4_reproduced_counts"),
           "target_n": int(sets["suppressed_img"].size),
           "random_n": int(sets["random_freq_matched"].size),
           "vsr_dataset": specs["vsr"].dataset, "tasks": {}}
    for t in task_order:
        rows = _load_eval_rows(specs[t], n)
        base, smp = _steered_eval(model, proc, specs[t], rows, device)
        hook = SteeringHook(layer_module, sae, sets["suppressed_img"], mode="amplify",
                            dose=4.0, floor="resample", positions="all")
        steered, _ = _steered_eval(model, proc, specs[t], rows, device,
                                   steer_hooks=[hook], set_masks=set_masks)
        out["tasks"][t] = {
            "dataset": specs[t].dataset, "eval_split": specs[t].eval_split,
            "metric": specs[t].metric_name, "n": len(rows),
            "baseline_mean": float(base.mean()), "steered_amp4_mean": float(steered.mean()),
            "baseline_finite": bool(np.isfinite(base).all()),
            "steered_finite": bool(np.isfinite(steered).all()),
            "example_prompt": smp[0]["prompt"], "example_pred": smp[0]["pred"],
        }
        print(f"[Q1/smoke] {t}: base={base.mean():.4f} amp4={steered.mean():.4f} "
              f"n={len(rows)} pred={smp[0]['pred']!r}")
    return out


@app.local_entrypoint()
def smoke(n: int = 12):
    """Pre-flight the 5-task wiring + VSR resolution + steering hook on tiny n."""
    print(json.dumps(run_smoke.remote(n=n), indent=2, default=str))


@app.local_entrypoint()
def steer(repo_sym: str = "PG_mix", floor: str = "resample"):
    """Q1: bidirectional manifold-steering dose ladder across all 5 battery tasks."""
    res = run_steer.remote(steer_repo_sym=repo_sym, floor=floor)
    path = _persist.remote(res, f"steer_battery_{repo_sym}_{floor}.json")
    print(json.dumps({"prereg_analysis": res["prereg_analysis"],
                      "baseline": {t: res["results"]["baseline"][t]["mean"] for t in res["task_order"]},
                      "saved": path}, indent=2, default=str))
