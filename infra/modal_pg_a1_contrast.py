# GPU policy: B200 first (newest = most price-efficient per project rule),
# H200 fallback. Never H100/A100/L40S.
"""A1 CONTRAST — the one-shot unblinding (gate G3) on Modal (spec §2.1, §2.4 step 3).

This is the IRREVERSIBLE measurement. It runs the three blinded configs of anchor
A1 — PRIMARY-A (base SigLIP + PG LM), PRIMARY-B (PG vision + base Gemma2 LM), FLOOR
(base + base) — each ×3 transfer seeds, under the FROZEN transfer recipe
(transfer_a1.RECIPE; r16/α32/1500 steps/16k VQAv2). CEILING is NOT rerun — its
5-seed mean (0.7403) is reused from the pilot (/vol/results/a1_pilot/sigma_seed.json).

Builds on the validated foundation. Does NOT edit infra/modal_pg.py,
infra/modal_pg_a1.py, infra/pg/transfer_a1.py, or the frozen recipe. The image is
RECONSTRUCTED identically to modal_pg_a1.a1_image (same stack + peft 0.19.1) — we
do not import-and-reuse it only to avoid coupling to that module's app object.

Run order (verify BEFORE training — spec hard rules):
    modal run -m infra.modal_pg_a1_contrast::probe     # introspect swap structure (no swap)
    modal run -m infra.modal_pg_a1_contrast::verify    # swap gates per config (no training)
    modal run -m infra.modal_pg_a1_contrast::contrast  # the unblinding: 3 configs × 3 seeds

Design rules (CLAUDE.md): NO try/except hiding; latest-stable; most-powerful GPU;
distinct output subdir per (config, seed); commit the volume.
"""
from __future__ import annotations

import json
import os

import modal

from infra.image_base import vla_image_base
from infra.modal_pg import HF_ENV, VOLUMES, _set_jit_cache, hf_secret, vol_res

APP_NAME = "pg-a1-contrast"

# Identical stack to modal_pg_a1.a1_image (research_image + peft 0.19.1). Mounting
# infra LAST is the Modal restriction; keeps source edits from busting torch layers.
a1_image = (
    vla_image_base()
    .pip_install(
        "huggingface_hub==1.16.1",
        "nnsight==0.7.0",
        "datasets==4.8.5",
        "scikit-learn==1.8.0",
        "scipy==1.17.1",
        "einops==0.8.2",
        "peft==0.19.1",
    )
    .env(HF_ENV)
    .add_local_dir("infra", "/repo/infra")  # MUST be last (Modal restriction)
)

app = modal.App(APP_NAME, secrets=[hf_secret])

_GPU = ["B200", "H200"]
_TIMEOUT = 3600

# The three blinded configs (CEILING reused from pilot).
SWAP_CONFIGS = ("PRIMARY_A", "PRIMARY_B", "FLOOR")
DEFAULT_SEEDS = (0, 1, 2)


# ---------------------------------------------------------------------------
# probe — introspect the swap structure (load PG + both init checkpoints; report
# exact keys/shapes). Introspect, don't assume (spec §3). GPU so SiglipVisionModel
# + Gemma2 load fast; no swap, no training.
# ---------------------------------------------------------------------------

@app.function(image=a1_image, volumes=VOLUMES, gpu=_GPU, timeout=_TIMEOUT)
def probe_structure() -> dict:
    os.chdir("/repo")
    _set_jit_cache()
    from infra.pg.contrast_a1 import probe_swap_structure
    out = probe_swap_structure()
    print(json.dumps(out, indent=2, default=str))
    return out


# ---------------------------------------------------------------------------
# verify — build each swapped config, run the four build-time gates, NO training.
# This is the pre-train safety check (spec "VERIFY before trusting"). Fails loud.
# ---------------------------------------------------------------------------

@app.function(image=a1_image, volumes=VOLUMES, gpu=_GPU, timeout=_TIMEOUT)
def verify_config(config_name: str) -> dict:
    os.chdir("/repo")
    _set_jit_cache()
    from infra.pg.contrast_a1 import build_swapped_model

    # build_swapped_model runs _verify_swap internally and raises (HALT) on any
    # gate failure. We just surface the report.
    _model, _proc, report = build_swapped_model(config_name, seed=0)
    out = {
        "config": config_name,
        "vision_init": report["vision_init"],
        "lm_init": report["lm_init"],
        "swap_info": report["swap_info"],
        "swap_gate": report["swap_gate"],
        "trainable_params": report["trainable_params"],
        "trainable_pct": report["trainable_pct"],
        "lora_params": report["lora_params"],
        "connector_params": report["connector_params"],
    }
    print(json.dumps(out, indent=2, default=str))
    return out


# ---------------------------------------------------------------------------
# One (config, seed) transfer + eval (GPU). One container per pair → fan out.
# ---------------------------------------------------------------------------

@app.function(image=a1_image, volumes=VOLUMES, gpu=_GPU, timeout=_TIMEOUT)
def transfer_config_seed(args: tuple) -> dict:
    config_name, seed = args
    os.chdir("/repo")
    _set_jit_cache()
    from pathlib import Path

    from infra.pg.contrast_a1 import run_transfer_contrast

    result = run_transfer_contrast(config_name=config_name, seed=seed)

    # Distinct subdir per (config, seed) — spec hard rule 5 (no last-write-wins).
    out_dir = Path(f"/vol/results/a1_contrast/{config_name}")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"s{seed}.json").write_text(json.dumps(result, indent=2))
    vol_res.commit()
    print(f"[A1-contrast] {config_name} s{seed} → score={result['score_pct']}% written + committed")
    return result


# ---------------------------------------------------------------------------
# Entrypoints.
# ---------------------------------------------------------------------------

@app.local_entrypoint()
def probe():
    """Introspect the vision/LM swap structure (keys, shapes, pos-embed sizes)."""
    print(json.dumps(probe_structure.remote(), indent=2, default=str))


@app.local_entrypoint()
def verify(configs: str = "PRIMARY_A,PRIMARY_B,FLOOR"):
    """Run the four build-time swap gates for each config (NO training). Fails loud
    if any swap leaks into a non-target submodule or a forward is non-finite."""
    names = [c.strip() for c in configs.split(",") if c.strip()]
    # .map over the configs → one container each, in parallel.
    results = list(verify_config.map(names))
    print("\n" + "=" * 72)
    print("A1 CONTRAST — SWAP VERIFICATION GATES (pre-train, no training)")
    print("=" * 72)
    for r in results:
        gate = r["swap_gate"]
        print(f"\n[{r['config']}] vision_init={r['vision_init']} lm_init={r['lm_init']}")
        print(f"  swapped (differ from PG):      {gate.get('swapped')}")
        print(f"  non-swapped bitwise-identical: {gate.get('non_swapped_bitwise_identical')}")
        print(f"  forward finite:                {gate.get('forward_finite')}")
        print(f"  swap_info: {json.dumps(r['swap_info'], default=str)}")
    print("=" * 72)
    print(json.dumps(results, indent=2, default=str))


def _bootstrap_S_ci(config_scores, floor_scores, ceiling_scores,
                    n_boot: int = 10000, seed: int = 0) -> dict:
    """Bootstrap 95% CI for S = (config_mean - FLOOR_mean)/(CEILING_mean - FLOOR_mean),
    clamped [0,1]. Resamples each config's per-seed scores independently with
    replacement; recomputes S each draw. The frozen estimand (spec §2.1 / the rule)."""
    import numpy as np
    rng = np.random.default_rng(seed)
    c = np.asarray(config_scores, dtype=float)
    f = np.asarray(floor_scores, dtype=float)
    k = np.asarray(ceiling_scores, dtype=float)

    def _S(cm, fm, km):
        denom = km - fm
        if denom <= 0:
            return float("nan")
        return float(np.clip((cm - fm) / denom, 0.0, 1.0))

    point = _S(c.mean(), f.mean(), k.mean())
    draws = []
    for _ in range(n_boot):
        cb = rng.choice(c, size=c.size, replace=True).mean()
        fb = rng.choice(f, size=f.size, replace=True).mean()
        kb = rng.choice(k, size=k.size, replace=True).mean()
        s = _S(cb, fb, kb)
        if not np.isnan(s):
            draws.append(s)
    draws = np.asarray(draws)
    return {
        "S_point": point,
        "S_ci95_low": float(np.percentile(draws, 2.5)),
        "S_ci95_high": float(np.percentile(draws, 97.5)),
        "n_boot_valid": int(draws.size),
    }


@app.local_entrypoint()
def contrast(seeds: str = "0,1,2"):
    """THE UNBLINDING (G3). Run PRIMARY_A, PRIMARY_B, FLOOR × seeds in PARALLEL,
    reuse the pilot CEILING mean, apply the FROZEN rule, write the aggregate.

    Fans every (config, seed) pair out with .map() (one B200/H200 container each).
    """
    import numpy as np

    seed_list = [int(s) for s in seeds.split(",") if s.strip() != ""]
    assert len(seed_list) >= 3, f"A1 contrast needs ≥3 seeds/config (spec §2.1); got {seed_list}"

    pairs = [(cfg, s) for cfg in SWAP_CONFIGS for s in seed_list]
    print(f"[A1-contrast] UNBLINDING: fanning out {len(pairs)} (config, seed) runs in parallel")
    print(f"  configs={SWAP_CONFIGS} seeds={seed_list}")

    results = list(transfer_config_seed.map(pairs))

    # Group per-config scores.
    by_config: dict[str, list] = {c: [] for c in SWAP_CONFIGS}
    per_seed: dict[str, dict] = {c: {} for c in SWAP_CONFIGS}
    for r in results:
        by_config[r["config"]].append(r["score"])
        per_seed[r["config"]][str(r["seed"])] = r["score"]

    config_means = {c: float(np.mean(v)) for c, v in by_config.items()}

    # Aggregate + frozen-rule application happens in a CPU container so it lands on
    # the volume (the local entrypoint can't write it) and the CEILING pilot file is
    # read from the volume there.
    agg = finalize.remote(by_config, per_seed, config_means, seed_list)

    print("\n" + "=" * 72)
    print("A1 CONTRAST — UNBLINDED (VQAv2 soft-acc). FROZEN RULE APPLIED.")
    print("=" * 72)
    print(json.dumps(agg, indent=2, default=str))


@app.function(image=a1_image, volumes=VOLUMES, timeout=900, cpu=2.0)
def finalize(by_config: dict, per_seed: dict, config_means: dict, seed_list: list) -> dict:
    """Read the pilot CEILING (volume), apply the FROZEN A1 rule, write the aggregate.

    FROZEN RULE (spec §2.1, applied AS-IS — no post-hoc changes):
      S = (config_mean - FLOOR_mean)/(CEILING_mean - FLOOR_mean), clamped [0,1].
      S_A = PRIMARY_A (vision swap); S_B = PRIMARY_B (LM swap).
      S_A≥0.90 ∧ S_B≥0.90 → H_translate.
      S_A<0.70 ∨ S_B<0.70 → H_repurpose for that tower.
      else → indeterminate (defer to A2).
      Inclusion floor: task counts only if CEILING_mean - FLOOR_mean ≥ 0.15.
    """
    os.chdir("/repo")
    from pathlib import Path

    import numpy as np

    # Reuse the pilot CEILING×5 (spec: do NOT rerun CEILING).
    ceiling = json.loads(Path("/vol/results/a1_pilot/sigma_seed.json").read_text())
    ceiling_scores = list(ceiling["per_seed_score"].values())
    ceiling_mean = ceiling["mean"]

    floor_scores = by_config["FLOOR"]
    floor_mean = config_means["FLOOR"]
    pa_scores = by_config["PRIMARY_A"]
    pb_scores = by_config["PRIMARY_B"]

    inclusion_gap = ceiling_mean - floor_mean
    inclusion_pass = bool(inclusion_gap >= 0.15)

    def _mean_ci(scores):
        a = np.asarray(scores, dtype=float)
        # normal-approx CI (small n); bootstrap CI on S is the inferential one.
        m = float(a.mean())
        sd = float(a.std(ddof=1)) if a.size > 1 else 0.0
        half = 1.96 * sd / np.sqrt(a.size) if a.size > 1 else 0.0
        return {"mean": m, "mean_pct": round(100 * m, 3), "sd": sd,
                "ci95_low": m - half, "ci95_high": m + half,
                "per_seed": list(a), "n": int(a.size)}

    S_A = _bootstrap_S_ci(pa_scores, floor_scores, ceiling_scores)
    S_B = _bootstrap_S_ci(pb_scores, floor_scores, ceiling_scores)

    # Apply the FROZEN rule on the POINT estimate (the spec's literal rule, AS-IS).
    # The CI-lower-bound clearing the cut (SAP §C.3) is reported as a separate
    # robustness flag — it never silently overrides the literal point-rule verdict.
    def _verdict_tower(S):
        if np.isnan(S["S_point"]):
            return "undefined (CEILING<=FLOOR)"
        s = S["S_point"]
        if s >= 0.90:
            v = "H_translate (change NOT necessary)"
        elif s < 0.70:
            v = "H_repurpose (change necessary)"
        else:
            v = "indeterminate (0.70-0.90 zone; defer to A2)"
        if S["S_ci95_low"] >= 0.90:
            v += " [CI-robust: 95% CI lower bound ≥0.90]"
        elif S["S_ci95_high"] < 0.70:
            v += " [CI-robust: 95% CI upper bound <0.70]"
        return v

    verdict_A = _verdict_tower(S_A)
    verdict_B = _verdict_tower(S_B)

    # Joint A1 verdict — frozen rule on the POINT estimates (AS-IS).
    sa, sb = S_A["S_point"], S_B["S_point"]
    if not inclusion_pass:
        joint = ("INCLUSION-FLOOR FAIL: CEILING-FLOOR<0.15 → VQAv2 uninformative for A1 "
                 "(report as-is, no verdict forced).")
    elif sa >= 0.90 and sb >= 0.90:
        joint = "H_translate (both towers' before→after change NOT necessary)"
    elif sa < 0.70 or sb < 0.70:
        which = []
        if sa < 0.70:
            which.append("vision (PRIMARY-A)")
        if sb < 0.70:
            which.append("LM (PRIMARY-B)")
        joint = f"H_repurpose for: {', '.join(which)} (that tower's change IS necessary)"
    else:
        joint = "indeterminate (0.70-0.90 zone) → defer to A2 (spec §2.2)"

    agg = {
        "experiment": "A1 contrast — unblinding (G3)",
        "prereg_tag": "prereg-v10 @ 80b1167352859be2e5d91871cce238efe927556f",
        "task": "VQAv2",
        "metric": "VQAv2 soft-accuracy (official vqaEval, min(1,#match/3))",
        "seeds_per_config": seed_list,
        "frozen_recipe": "transfer_a1.RECIPE (r16/α32/1500 steps/16k train/1k eval)",
        "per_config": {
            "CEILING": {"mean": ceiling_mean, "mean_pct": round(100 * ceiling_mean, 3),
                        "per_seed": ceiling_scores, "n": len(ceiling_scores),
                        "source": "REUSED pilot a1_pilot/sigma_seed.json (CEILING×5)"},
            "PRIMARY_A": _mean_ci(pa_scores),
            "PRIMARY_B": _mean_ci(pb_scores),
            "FLOOR": _mean_ci(floor_scores),
        },
        "per_seed_raw": per_seed,
        "inclusion_floor": {
            "ceiling_minus_floor": inclusion_gap,
            "threshold": 0.15,
            "pass": inclusion_pass,
        },
        "S_A_vision": {**S_A, "tower_verdict": verdict_A,
                       "question": "is the vision before→after change necessary?"},
        "S_B_lm": {**S_B, "tower_verdict": verdict_B,
                   "question": "is the LM before→after change necessary?"},
        "frozen_rule": ("S_A≥0.90 ∧ S_B≥0.90 → H_translate; S_A<0.70 ∨ S_B<0.70 → "
                        "H_repurpose for that tower; else indeterminate (defer A2). "
                        "Verdict on the S POINT estimate (spec rule AS-IS); the bootstrap "
                        "95% CI is reported as a separate robustness flag (SAP §C.3)."),
        "VERDICT": joint,
        "blinding_note": "Unblinded once (G3). Frozen rule applied AS-IS; no post-hoc changes.",
    }

    out = Path("/vol/results/a1_contrast/aggregate.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(agg, indent=2, default=str))
    vol_res.commit()
    print(f"[A1-contrast] aggregate written to {out} and committed")
    return agg


# ---------------------------------------------------------------------------
# finish — complete a PARTIAL contrast without re-running landed configs.
# The first `contrast` driver died (agent session ended) after PRIMARY_A/B
# committed but before FLOOR + finalize. This runs ONLY the missing FLOOR seeds,
# reuses the landed PRIMARY_A/PRIMARY_B from the volume, and applies the SAME
# untouched frozen-rule `finalize`. Reuses tested functions only.
# ---------------------------------------------------------------------------

@app.function(image=a1_image, volumes=VOLUMES, timeout=600, cpu=2.0)
def read_landed(config_name: str) -> dict:
    """Read landed per-seed scores {seed: score} for a config from the volume."""
    os.chdir("/repo")
    from pathlib import Path
    d = Path(f"/vol/results/a1_contrast/{config_name}")
    files = sorted(d.glob("s*.json"))
    assert files, f"no landed results for {config_name} at {d}"
    out = {}
    for fp in files:
        r = json.loads(fp.read_text())
        out[str(r["seed"])] = r["score"]
    print(f"[finish] {config_name} landed: {out}")
    return out


@app.local_entrypoint()
def finish(seeds: str = "0,1,2"):
    """Run the missing FLOOR seeds, reuse landed PRIMARY_A/PRIMARY_B, finalize."""
    import numpy as np
    seed_list = [int(s) for s in seeds.split(",") if s.strip() != ""]

    floor_pairs = [("FLOOR", s) for s in seed_list]
    print(f"[finish] running FLOOR × {seed_list} (PRIMARY_A/B reused from volume)")
    floor_results = list(transfer_config_seed.map(floor_pairs))

    by_config, per_seed = {}, {}
    for cfg in ("PRIMARY_A", "PRIMARY_B"):
        landed = read_landed.remote(cfg)  # {seed: score}
        per_seed[cfg] = landed
        by_config[cfg] = [landed[str(s)] for s in seed_list]
    per_seed["FLOOR"] = {str(r["seed"]): r["score"] for r in floor_results}
    by_config["FLOOR"] = [per_seed["FLOOR"][str(s)] for s in seed_list]
    config_means = {c: float(np.mean(v)) for c, v in by_config.items()}

    agg = finalize.remote(by_config, per_seed, config_means, seed_list)
    print("\n" + "=" * 72)
    print("A1 CONTRAST — UNBLINDED (completed via finish). FROZEN RULE APPLIED.")
    print("=" * 72)
    print(json.dumps(agg, indent=2, default=str))
