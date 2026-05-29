# GPU policy: B200 first (newest = most price-efficient), H200 fallback.
"""Modal app — P2: ≥3-SEED REPLICATION of the Q1/W5 causal hits.

The causal leg of the LM mechanism currently rests on ONE seed (1337). W5 + Q1 found
that bidirectionally ablate-steering the suppressed image-concentrated L20/16k cluster
(the W4 gain-control target) vs a frequency-matched random control beats random under
FDR with a monotone dose-response on exactly 2 of the 5 battery tasks — RefCOCO
(grounding) + COCO-Caption (non-grounding) — at a single seed, with modest effects.
Single-seed modest causal effects are the most fragile thing in the study. P2 re-runs
the SAME ablate-direction intervention on those 2 tasks at ≥2 ADDITIONAL seeds (≥3 total
incl. the existing 1337) and asks: is the effect (target beats freq-matched random,
monotone) consistent across all ≥3 seeds, or does it appear at only 1?

THIS APP REUSES VERBATIM (imports, no copies — a thin wrapper, commit nothing):
  * `infra.modal_pg_q1`'s loaders + generic steered-eval: _load_pg, _load_l20_sae,
    _make_set_masks, _build_battery_specs, _load_eval_rows, _steered_eval. The
    intervention is therefore byte-identical to Q1/W5.
  * `infra.pg.lm_steering`: SteeringHook (resample/mean floor — NEVER zero),
    spearman_rho, bootstrap_mean_ci, paired_delta_ci.
  * the W5 steering TARGET + frequency-matched random control from
    /vol/results/w5_causal/target_latents.json (do NOT re-pick — same n=87 suppressed
    image cluster vs n=87 freq-matched random; image-mass 0.93 vs 0.10).
  * the W5/Q1 L20/16k SAE choice, the ablate dose ladder, position 'all', n_eval=500.

WHAT IS NEW vs Q1: only (a) the SEED is a parameter (Q1 hardcoded 1337), threaded into
torch.manual_seed (→ the resample-floor permutation in SteeringHook._floor_value, the
sole model-side randomness in ablate) AND into the paired_delta_ci bootstrap; (b) the
sweep is restricted to {refcoco, coco_captions} × ablate (the 2 hits, the only
interpretable direction — amplify is a universal high-dose confound per Q1). EVERYTHING
ELSE is the Q1 intervention untouched.

The eval rows are loaded with the SAME shuffle(seed=0) as Q1 — i.e. the eval ITEMS are
held FIXED across seeds (so the per-item paired bootstrap stays valid and the cross-seed
comparison isolates intervention/CI noise, not item-resampling noise). The seed varies
ONLY the resample-floor draw + the bootstrap resamples — which is exactly the fragility
P2 exists to probe.

Discipline (CLAUDE.md / queue guardrails):
  * NEVER run model compute locally — Modal B200/H200; durable launch (blocking
    `modal run` under run_in_background, not an ephemeral detach).
  * NEVER zero-ablate (resample/mean floor only). NEVER try/except to hide errors.
  * A claim must beat the RANDOM control, not just zero. EXPLORATORY label.
  * Commit nothing to git. New file only. Output → /vol/results/p2_seed_replicate/.

Run (durable):
    modal run -m infra.modal_pg_p2::smoke --n 12               # tiny-n wiring check
    modal run -m infra.modal_pg_p2::replicate --seed 0         # one additional seed
    modal run -m infra.modal_pg_p2::replicate --seed 42        # another additional seed
    modal run -m infra.modal_pg_p2::verdict                    # local-only read (no GPU)
"""
from __future__ import annotations

import json
import os

import modal

# Reuse the Q1 app's image VERBATIM (default-jre + pycocoevalcap for CIDEr) and the
# foundation volumes/secret/jit helper. Importing modal_pg_q1 also pulls in every
# loader/eval helper below — the intervention is identical to Q1 by construction.
from infra.modal_pg import VOLUMES, _set_jit_cache, hf_secret
from infra.modal_pg_q1 import (
    ABLATE_DOSES,
    STEER_LAYER,
    STEER_N_EVAL,
    STEER_WIDTH,
    TARGET_JSON,
    _build_battery_specs,
    _load_eval_rows,
    _load_l20_sae,
    _load_pg,
    _make_set_masks,
    _steered_eval,
    q1_image,
)

APP_NAME = "pg-p2-seed-replicate"

# P2 scope: the 2 Q1 hits, ablate direction only (amplify is a high-dose confound).
P2_TASKS = ("refcoco", "coco_captions")
P2_MODE = "ablate"

OUT_DIR = "/vol/results/p2_seed_replicate"

app = modal.App(APP_NAME, secrets=[hf_secret])


# ===========================================================================
# THE P2 RUN — one seed, the 2 hits, ablate ladder, target + freq-matched random.
# Structurally identical to modal_pg_q1.run_steer restricted to {refcoco,coco}×ablate
# with the seed threaded through torch + the bootstraps.
# ===========================================================================

@app.function(image=q1_image, volumes=VOLUMES, gpu=["B200", "H200"], timeout=6 * 3600)
def run_replicate(seed: int, steer_repo_sym: str = "PG_mix", floor: str = "resample") -> dict:
    os.chdir("/repo")
    _set_jit_cache()
    import time
    from pathlib import Path

    import numpy as np
    import torch

    from infra.pg.entities import ENTITIES
    from infra.pg.lm_steering import (
        SteeringHook, bootstrap_mean_ci, paired_delta_ci, spearman_rho,
    )

    t_start = time.time()
    device = "cuda"
    gpu = torch.cuda.get_device_name(0)
    torch.manual_seed(seed)  # P2: seed → resample-floor permutation (the only model-side RNG)

    # --- reuse the W5 target + freq-matched random control VERBATIM (do NOT re-pick) ---
    tl = json.loads(Path(TARGET_JSON).read_text())
    if not tl.get("w4_reproduced_counts", False):
        raise RuntimeError("W5 target_latents.json did not reproduce W4 counts — refuse to steer.")
    sets = {k: np.asarray(v, int) for k, v in tl["sets"].items() if k != "n"}
    CORE_SETS = ("suppressed_img", "random_freq_matched")
    print(f"[P2/seed={seed}] reusing W5 sets: " +
          ", ".join(f"{k}={sets[k].size}" for k in CORE_SETS) +
          f"  (pooled img-mass target={tl['pooled_image_mass_fraction']['suppressed_img']:.3f} "
          f"random={tl['pooled_image_mass_fraction']['random_freq_matched']:.3f})")

    repo = ENTITIES["PG_mix" if steer_repo_sym == "PG_mix" else "PG"].repo_id
    model, proc, lm_layers, iti, paths = _load_pg(repo, device)
    sae, choice = _load_l20_sae(device)
    layer_module = lm_layers[STEER_LAYER]
    set_masks = _make_set_masks(iti)
    print(f"[P2/seed={seed}] {repo}  SAE {choice.rel_path}  iti={iti}  layer={STEER_LAYER}")

    # --- the 2 hit tasks (verbatim battery_tasks prompts/metrics) ---
    specs = _build_battery_specs()
    grounding = {"refcoco": True, "coco_captions": False}
    rows = {t: _load_eval_rows(specs[t], STEER_N_EVAL) for t in P2_TASKS}
    for t in P2_TASKS:
        print(f"[P2/seed={seed}] task={t} grounding={grounding[t]} "
              f"metric={specs[t].metric_name} n_eval={len(rows[t])} "
              f"dataset={specs[t].dataset}/{specs[t].eval_split}")

    # --- baseline (no steering) per task — the no-op reference for every delta ---
    baseline = {}
    for t in P2_TASKS:
        sc, smp = _steered_eval(model, proc, specs[t], rows[t], device)
        baseline[t] = sc
        print(f"[P2/seed={seed}] baseline {t}={sc.mean():.4f} (N={sc.size})  sample={smp[0]['pred']!r}")

    results = {"baseline": {t: bootstrap_mean_ci(baseline[t]) for t in P2_TASKS}, "cells": {}}
    score_store: dict = {}

    def _steer_cell(setname, dose, t):
        idx = sets[setname]
        if idx.size == 0:
            return None
        hook = SteeringHook(layer_module, sae, idx, mode=P2_MODE, dose=dose,
                            floor=floor, positions="all")
        sc, samples = _steered_eval(model, proc, specs[t], rows[t], device,
                                    steer_hooks=[hook], set_masks=set_masks)
        d = paired_delta_ci(sc, baseline[t], seed=seed)
        return {"acc": float(sc.mean()), "delta_vs_baseline": d, "samples": samples}, sc

    # Sweep: each CORE set × the ablate ladder × the 2 hit tasks, position 'all'.
    for t in P2_TASKS:
        for setname in CORE_SETS:
            for dose in ABLATE_DOSES:
                key = f"{t}|all|{setname}|{P2_MODE}|{dose}"
                out = _steer_cell(setname, dose, t)
                if out is None:
                    continue
                cell, sc = out
                results["cells"][key] = cell
                score_store[key] = sc
                print(f"[P2/seed={seed}] {key} acc={cell['acc']:.4f} "
                      f"Δ={cell['delta_vs_baseline']['delta_mean']:+.4f}")

    # --- per-task pre-reg-style read (mirrors W5/Q1 §3): monotone + beats-random ---
    # IDENTICAL structure to modal_pg_q1.run_steer's analysis block (ablate only).
    analysis = {}
    doses = list(ABLATE_DOSES)
    for t in P2_TASKS:
        def curve(setname):
            return np.array([results["cells"].get(f"{t}|all|{setname}|{P2_MODE}|{d}", {}).get("acc", np.nan)
                             for d in doses])
        tgt = curve("suppressed_img"); rnd = curve("random_freq_matched")
        rho = spearman_rho(np.array(doses), tgt) if np.isfinite(tgt).all() else float("nan")
        noop_dose, maxd = doses[0], doses[-1]
        tgt_eff = abs(results["cells"].get(f"{t}|all|suppressed_img|{P2_MODE}|{maxd}", {}).get("acc", np.nan)
                      - results["cells"].get(f"{t}|all|suppressed_img|{P2_MODE}|{noop_dose}", {}).get("acc", np.nan))
        rnd_eff = abs(results["cells"].get(f"{t}|all|random_freq_matched|{P2_MODE}|{maxd}", {}).get("acc", np.nan)
                      - results["cells"].get(f"{t}|all|random_freq_matched|{P2_MODE}|{noop_dose}", {}).get("acc", np.nan))
        tkey = f"{t}|all|suppressed_img|{P2_MODE}|{maxd}"
        rkey = f"{t}|all|random_freq_matched|{P2_MODE}|{maxd}"
        beats = None
        if tkey in score_store and rkey in score_store:
            # PAIRED |Δ_target| - |Δ_random| per item at max dose (same eval items).
            beats = paired_delta_ci(np.abs(score_store[tkey] - baseline[t]),
                                    np.abs(score_store[rkey] - baseline[t]), seed=seed)
        analysis[f"{t}|all|{P2_MODE}"] = {
            "task": t, "grounding": grounding[t], "mode": P2_MODE, "doses": doses,
            "target_curve": tgt.tolist(), "random_curve": rnd.tolist(),
            "target_spearman_rho_vs_dose": rho,
            "monotone": bool(abs(rho) >= 0.9) if np.isfinite(rho) else False,
            "target_effect_maxdose": float(tgt_eff),
            "random_effect_maxdose": float(rnd_eff),
            "target_minus_random_effect": float(tgt_eff - rnd_eff),
            "target_beats_random": bool(tgt_eff > rnd_eff),
            "beats_random_paired_abs_delta": beats,
        }

    gpu_h = (time.time() - t_start) / 3600.0
    print(f"[P2/seed={seed}] DONE in {gpu_h*60:.1f} min ({gpu_h:.3f} GPU-h on {gpu})")
    return {
        "gpu": gpu, "torch": torch.__version__, "gpu_hours": gpu_h,
        "seed": seed,
        "steer_repo": repo, "steer_repo_sym": steer_repo_sym, "floor": floor,
        "reused_target_json": TARGET_JSON,
        "target_provenance": {
            "layer": tl["layer"], "width": tl["width"], "sae_rel_path": tl.get("sae_rel_path"),
            "w4_reproduced_counts": tl["w4_reproduced_counts"],
            "pooled_image_mass_fraction": tl["pooled_image_mass_fraction"],
            "set_sizes": {k: int(sets[k].size) for k in CORE_SETS},
        },
        "config": {"layer": STEER_LAYER, "width": STEER_WIDTH,
                   "ablate_doses": list(ABLATE_DOSES),
                   "steer_n_eval": STEER_N_EVAL, "seed": seed,
                   "sae_rel_path": choice.rel_path, "position": "all",
                   "tasks": list(P2_TASKS), "mode": P2_MODE,
                   "eval_shuffle_seed": 0},
        "task_order": list(P2_TASKS), "grounding": grounding,
        "task_meta": {t: {"dataset": specs[t].dataset, "eval_split": specs[t].eval_split,
                          "metric": specs[t].metric_name} for t in P2_TASKS},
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
def run_smoke(n: int = 12, seed: int = 0) -> dict:
    """Cheap pre-flight (tiny n): load the 2 hit tasks, run baseline + ONE ablate-dose
    steering cell per task end-to-end at the given seed. Confirms the wiring + the
    SteeringHook + the per-item CIDEr path + the seed threading BEFORE the full run.
    Numbers are meaningless at n=12 — only that every path runs."""
    os.chdir("/repo")
    _set_jit_cache()
    from pathlib import Path
    import numpy as np
    import torch

    from infra.pg.entities import ENTITIES
    from infra.pg.lm_steering import SteeringHook

    device = "cuda"
    torch.manual_seed(seed)
    tl = json.loads(Path(TARGET_JSON).read_text())
    sets = {k: np.asarray(v, int) for k, v in tl["sets"].items() if k != "n"}
    repo = ENTITIES["PG_mix"].repo_id
    model, proc, lm_layers, iti, paths = _load_pg(repo, device)
    sae, choice = _load_l20_sae(device)
    layer_module = lm_layers[STEER_LAYER]
    set_masks = _make_set_masks(iti)

    specs = _build_battery_specs()
    out = {"w4_reproduced": tl.get("w4_reproduced_counts"),
           "target_n": int(sets["suppressed_img"].size),
           "random_n": int(sets["random_freq_matched"].size),
           "seed": seed, "tasks": {}}
    for t in P2_TASKS:
        rows = _load_eval_rows(specs[t], n)
        base, smp = _steered_eval(model, proc, specs[t], rows, device)
        hook = SteeringHook(layer_module, sae, sets["suppressed_img"], mode=P2_MODE,
                            dose=1.0, floor="resample", positions="all")  # full ablate
        steered, _ = _steered_eval(model, proc, specs[t], rows, device,
                                   steer_hooks=[hook], set_masks=set_masks)
        out["tasks"][t] = {
            "dataset": specs[t].dataset, "eval_split": specs[t].eval_split,
            "metric": specs[t].metric_name, "n": len(rows),
            "baseline_mean": float(base.mean()), "steered_ablate1_mean": float(steered.mean()),
            "baseline_finite": bool(np.isfinite(base).all()),
            "steered_finite": bool(np.isfinite(steered).all()),
            "example_prompt": smp[0]["prompt"], "example_pred": smp[0]["pred"],
        }
        print(f"[P2/smoke seed={seed}] {t}: base={base.mean():.4f} ablate1={steered.mean():.4f} "
              f"n={len(rows)} pred={smp[0]['pred']!r}")
    return out


@app.local_entrypoint()
def smoke(n: int = 12, seed: int = 0):
    """Pre-flight the 2-task wiring + ablate steering hook + seed threading on tiny n."""
    print(json.dumps(run_smoke.remote(n=n, seed=seed), indent=2, default=str))


@app.local_entrypoint()
def replicate(seed: int, repo_sym: str = "PG_mix", floor: str = "resample"):
    """P2: ablate-direction dose ladder on RefCOCO + COCO-Caption at ONE additional seed."""
    res = run_replicate.remote(seed=seed, steer_repo_sym=repo_sym, floor=floor)
    path = _persist.remote(res, f"p2_seed{seed}_{repo_sym}_{floor}.json")
    print(json.dumps({"seed": seed, "gpu_hours": res.get("gpu_hours"),
                      "prereg_analysis": res["prereg_analysis"],
                      "baseline": {t: res["results"]["baseline"][t]["mean"] for t in res["task_order"]},
                      "saved": path}, indent=2, default=str))
