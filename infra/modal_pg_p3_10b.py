# GPU policy: B200 first (newest = most price-efficient), H200 fallback. Never H100/A100/L40S.
"""P3 — the pre-registered 10B scaling check (spec §2.5) on Modal.

Q3: does the per-tower split measured at 3B (vision TRANSLATED S̄_A≈0.93, LM
REWRITTEN S̄_B≈0.16) HOLD at 10B, or flip? PG2's own 27B-from-scratch model behaves
unlike the distilled variants, so this is a genuine open question. VQAv2 only,
budget-bounded.

Runs the FOUR A1 configs on PaliGemma2-10b-pt-224 under the FROZEN transfer recipe
(transfer_a1.RECIPE; r16/α32/1500 steps/16k train/1k eval):
  CEILING   = PG vision + PG LM          (measured fresh — no 10B pilot to reuse)
  PRIMARY_A = base SigLIP + PG LM        ("is the vision change necessary?")
  PRIMARY_B = PG vision + base Gemma2-9B ("is the LM change necessary?")
  FLOOR     = base SigLIP + base Gemma2-9B

Adapted for 10B (vs the 3B contrast): L0 = google/gemma-2-9b (PG2-10b's LM init,
NOT 2b), V0 = the same SigLIP-So400m @224, CEILING built here. Swap LOGIC + gates +
recipe are reused VERBATIM (see infra/pg/contrast_a1_10b.py docstring).

BUDGET DISCIPLINE (spec, CRITICAL):
  * ALWAYS run all 4 CONFIGS (S needs CEILING+FLOOR+both PRIMARIES). If budget
    forces fewer runs, reduce SEEDS — NEVER drop a config.
  * Checkpoint per (config, seed) → /vol/results/a1_10b/<config>/s<seed>.json +
    vol.commit() IMMEDIATELY, so completed configs persist if credits run out and
    the rest can resume on AWS later.
  * Run a FULL 1-seed sweep of all 4 FIRST (wave by seed), THEN add seeds — so the
    earliest-complete state is already a usable directional S.
  * NEVER run locally. Most-powerful GPU. Fail loud (gemma-2-9b mismatch / OOM /
    swap-gate fail → raise). Commit nothing to git; new file only.

Run (durable):
    modal run -m infra.modal_pg_p3_10b::seed_9b    # one-time: pull gemma-2-9b into cache
    modal run -m infra.modal_pg_p3_10b::probe      # introspect + assert gemma-2-9b match (no swap)
    modal run -m infra.modal_pg_p3_10b::verify     # 4 swap gates per swap config (no training)
    modal run -m infra.modal_pg_p3_10b::run        # the sweep: 4 configs, seed-waves; finalize S
    modal run -m infra.modal_pg_p3_10b::finalize_only  # recompute S from landed checkpoints (no GPU)
"""
from __future__ import annotations

import json
import os

import modal

from infra.image_base import vla_image_base
from infra.modal_pg import HF_ENV, VOLUMES, _set_jit_cache, hf_secret, vol_hf, vol_res

APP_NAME = "pg-p3-10b"

# Identical stack to modal_pg_a1_contrast.a1_image (research stack + peft 0.19.1).
# Mounting infra LAST is the Modal restriction (keeps source edits off the torch layers).
p3_image = (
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

# 10B is ~3× the 3B cost and needs the memory → B200 (192GB) first, H200 (141GB) next.
_GPU = ["B200", "H200"]
_TIMEOUT = 4 * 3600          # 10B transfer is heavier than 3B; generous per-run cap.

ALL_CONFIGS = ("CEILING", "PRIMARY_A", "PRIMARY_B", "FLOOR")
SWAP_CONFIGS = ("PRIMARY_A", "PRIMARY_B", "FLOOR")
OUT_DIR = "/vol/results/a1_10b"
L0_GEMMA_REPO = "google/gemma-2-9b"   # the model NOT yet cached (3B used gemma-2-2b)


# ---------------------------------------------------------------------------
# seed_9b — one-time: pull gemma-2-9b into the HF cache volume. (NOT in ENTITIES,
# which is frozen for the 3B study; seeded here so the P3 harness is self-contained.)
# ---------------------------------------------------------------------------

@app.function(image=p3_image, volumes={"/cache/hf": vol_hf}, timeout=3 * 3600, cpu=4.0)
def seed_gemma9b() -> dict:
    from huggingface_hub import snapshot_download
    path = snapshot_download(repo_id=L0_GEMMA_REPO, revision="main")
    vol_hf.commit()
    print(f"[seed] {L0_GEMMA_REPO}@main → {path}")
    return {"repo": L0_GEMMA_REPO, "path": path}


# ---------------------------------------------------------------------------
# probe — introspect the 10B swap structure + ASSERT gemma-2-9b is PG2-10b's LM
# init (vocab/hidden/layers) and the SigLIP matches the vision tower. Fails loud.
# ---------------------------------------------------------------------------

@app.function(image=p3_image, volumes=VOLUMES, gpu=_GPU, timeout=_TIMEOUT)
def probe_structure() -> dict:
    os.chdir("/repo")
    _set_jit_cache()
    from infra.pg.contrast_a1_10b import probe_swap_structure_10b
    out = probe_swap_structure_10b()
    print(json.dumps(out, indent=2, default=str))
    return out


# ---------------------------------------------------------------------------
# verify — build each SWAP config, run the four build-time gates, NO training.
# CEILING is not verified here (it swaps nothing; gate==None by construction).
# ---------------------------------------------------------------------------

@app.function(image=p3_image, volumes=VOLUMES, gpu=_GPU, timeout=_TIMEOUT)
def verify_config(config_name: str) -> dict:
    os.chdir("/repo")
    _set_jit_cache()
    from infra.pg.contrast_a1_10b import build_model_10b
    _model, _proc, report = build_model_10b(config_name, seed=0)
    out = {
        "config": config_name,
        "model": report["model"],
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
# One (config, seed) transfer + eval (GPU). Checkpoints + commits IMMEDIATELY so a
# completed pair persists if credits die mid-sweep (resume on AWS later). Idempotent:
# skips a (config,seed) whose checkpoint already exists (cheap resume, no recompute).
# ---------------------------------------------------------------------------

@app.function(image=p3_image, volumes=VOLUMES, gpu=_GPU, timeout=_TIMEOUT)
def transfer_config_seed(args: tuple) -> dict:
    config_name, seed = args
    os.chdir("/repo")
    _set_jit_cache()
    from pathlib import Path

    out_path = Path(f"{OUT_DIR}/{config_name}/s{seed}.json")
    if out_path.exists():
        r = json.loads(out_path.read_text())
        print(f"[P3] {config_name} s{seed} ALREADY DONE → score={r['score_pct']}% (skip)")
        return r

    from infra.pg.contrast_a1_10b import run_transfer_10b
    result = run_transfer_10b(config_name=config_name, seed=seed)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2, default=str))
    vol_res.commit()   # PERSIST IMMEDIATELY (budget discipline)
    print(f"[P3] {config_name} s{seed} → score={result['score_pct']}% written + committed")
    return result


# ---------------------------------------------------------------------------
# The frozen-rule aggregation (IDENTICAL to modal_pg_a1_contrast.finalize, except
# CEILING is MEASURED here — no pilot reuse — and the output dir is a1_10b).
# ---------------------------------------------------------------------------

def _bootstrap_S_ci(config_scores, floor_scores, ceiling_scores,
                    n_boot: int = 10000, seed: int = 0) -> dict:
    """Bootstrap 95% CI for S = (config_mean - FLOOR_mean)/(CEILING_mean - FLOOR_mean),
    clamped [0,1]. The frozen estimand (spec §2.1 / the rule)."""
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
        "S_ci95_low": float(np.percentile(draws, 2.5)) if draws.size else float("nan"),
        "S_ci95_high": float(np.percentile(draws, 97.5)) if draws.size else float("nan"),
        "n_boot_valid": int(draws.size),
    }


@app.function(image=p3_image, volumes=VOLUMES, timeout=900, cpu=2.0)
def finalize() -> dict:
    """Read ALL landed per-(config,seed) checkpoints from the volume, apply the FROZEN
    A1 rule (CEILING measured at 10B, not pilot-reused), write the aggregate.

    FROZEN RULE (spec §2.1, applied AS-IS — no post-hoc changes):
      S = (config_mean - FLOOR_mean)/(CEILING_mean - FLOOR_mean), clamped [0,1].
      S_A = PRIMARY_A (vision swap); S_B = PRIMARY_B (LM swap).
      S_A≥0.90 ∧ S_B≥0.90 → H_translate. S_A<0.70 ∨ S_B<0.70 → H_repurpose for that tower.
      else → indeterminate. Inclusion floor: CEILING_mean - FLOOR_mean ≥ 0.15.
    """
    os.chdir("/repo")
    from pathlib import Path
    import numpy as np

    def _landed(config_name) -> dict:
        d = Path(f"{OUT_DIR}/{config_name}")
        out = {}
        for fp in sorted(d.glob("s*.json")):
            r = json.loads(fp.read_text())
            out[str(r["seed"])] = r["score"]
        return out

    per_seed = {c: _landed(c) for c in ALL_CONFIGS}
    by_config = {c: list(per_seed[c].values()) for c in ALL_CONFIGS}
    missing = [c for c in ALL_CONFIGS if not by_config[c]]
    if missing:
        # A directional S needs all 4 configs to have ≥1 seed. Report partial state
        # loudly (do NOT fabricate a verdict from <4 configs).
        return {
            "status": "PARTIAL — cannot compute S yet",
            "configs_with_results": {c: per_seed[c] for c in ALL_CONFIGS if by_config[c]},
            "configs_missing": missing,
            "note": "S requires CEILING + FLOOR + both PRIMARIES, each ≥1 seed.",
        }

    ceiling_scores = by_config["CEILING"]
    floor_scores = by_config["FLOOR"]
    pa_scores = by_config["PRIMARY_A"]
    pb_scores = by_config["PRIMARY_B"]
    config_means = {c: float(np.mean(v)) for c, v in by_config.items()}

    ceiling_mean = config_means["CEILING"]
    floor_mean = config_means["FLOOR"]
    inclusion_gap = ceiling_mean - floor_mean
    inclusion_pass = bool(inclusion_gap >= 0.15)

    def _mean_ci(scores):
        a = np.asarray(scores, dtype=float)
        m = float(a.mean())
        sd = float(a.std(ddof=1)) if a.size > 1 else 0.0
        half = 1.96 * sd / np.sqrt(a.size) if a.size > 1 else 0.0
        return {"mean": m, "mean_pct": round(100 * m, 3), "sd": sd,
                "ci95_low": m - half, "ci95_high": m + half,
                "per_seed": list(a), "n": int(a.size)}

    S_A = _bootstrap_S_ci(pa_scores, floor_scores, ceiling_scores)
    S_B = _bootstrap_S_ci(pb_scores, floor_scores, ceiling_scores)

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
        if not np.isnan(S["S_ci95_low"]) and S["S_ci95_low"] >= 0.90:
            v += " [CI-robust: 95% CI lower bound ≥0.90]"
        elif not np.isnan(S["S_ci95_high"]) and S["S_ci95_high"] < 0.70:
            v += " [CI-robust: 95% CI upper bound <0.70]"
        return v

    verdict_A = _verdict_tower(S_A)
    verdict_B = _verdict_tower(S_B)

    sa, sb = S_A["S_point"], S_B["S_point"]
    if not inclusion_pass:
        joint = ("INCLUSION-FLOOR FAIL: CEILING-FLOOR<0.15 → VQAv2 uninformative for A1 at 10B "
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
        joint = "indeterminate (0.70-0.90 zone) → defer to A2"

    n_seeds = {c: len(v) for c, v in per_seed.items()}
    agg = {
        "experiment": "P3 — A1 contrast at 10B (pre-registered scaling check, spec §2.5)",
        "model": "paligemma2-10b-pt-224",
        "base_lm_init": L0_GEMMA_REPO,
        "base_vision_init": "google/siglip-so400m-patch14-224",
        "task": "VQAv2",
        "metric": "VQAv2 soft-accuracy (official vqaEval, min(1,#match/3))",
        "n_seeds_per_config": n_seeds,
        "frozen_recipe": "transfer_a1.RECIPE (r16/α32/1500 steps/16k train/1k eval) — IDENTICAL to 3B",
        "per_config": {
            "CEILING": {**_mean_ci(ceiling_scores), "note": "MEASURED at 10B (no pilot reuse)"},
            "PRIMARY_A": _mean_ci(pa_scores),
            "PRIMARY_B": _mean_ci(pb_scores),
            "FLOOR": _mean_ci(floor_scores),
        },
        "per_seed_raw": per_seed,
        "inclusion_floor": {"ceiling_minus_floor": inclusion_gap, "threshold": 0.15, "pass": inclusion_pass},
        "S_A_vision": {**S_A, "tower_verdict": verdict_A,
                       "question": "is the vision before→after change necessary at 10B?"},
        "S_B_lm": {**S_B, "tower_verdict": verdict_B,
                   "question": "is the LM before→after change necessary at 10B?"},
        "frozen_rule": ("S_A≥0.90 ∧ S_B≥0.90 → H_translate; S_A<0.70 ∨ S_B<0.70 → "
                        "H_repurpose for that tower; else indeterminate. Verdict on the S "
                        "POINT estimate (spec rule AS-IS); bootstrap 95% CI is a separate "
                        "robustness flag."),
        "VERDICT": joint,
        "scaling_comparison_3b": {
            "S_A_3b": 0.93, "S_B_3b": 0.16,
            "verdict_3b": "vision TRANSLATED (S_A high), LM REWRITTEN (S_B low)",
            "note": "3B numbers are the spec-stated confirmed result, for the HOLD/FLIP read only; "
                    "NOT recomputed here. The 10B S_A/S_B above are the new measurement.",
        },
    }

    out = Path(f"{OUT_DIR}/aggregate.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(agg, indent=2, default=str))
    vol_res.commit()
    print(f"[P3] aggregate written to {out} and committed")
    return agg


# ---------------------------------------------------------------------------
# Entrypoints.
# ---------------------------------------------------------------------------

@app.local_entrypoint()
def seed_9b():
    """One-time: pull gemma-2-9b into the HF cache volume."""
    print(json.dumps(seed_gemma9b.remote(), indent=2, default=str))


@app.local_entrypoint()
def probe():
    """Introspect the 10B swap structure + assert the gemma-2-9b LM-init match."""
    print(json.dumps(probe_structure.remote(), indent=2, default=str))


@app.local_entrypoint()
def verify(configs: str = "PRIMARY_A,PRIMARY_B,FLOOR"):
    """Run the four build-time swap gates for each SWAP config (NO training). Fails
    loud if a swap leaks into a non-target submodule or a forward is non-finite."""
    names = [c.strip() for c in configs.split(",") if c.strip()]
    results = list(verify_config.map(names))
    print("\n" + "=" * 72)
    print("P3 (10B) — SWAP VERIFICATION GATES (pre-train, no training)")
    print("=" * 72)
    for r in results:
        gate = r["swap_gate"] or {}
        print(f"\n[{r['config']}] vision_init={r['vision_init']} lm_init={r['lm_init']}")
        print(f"  swapped (differ from PG):      {gate.get('swapped')}")
        print(f"  non-swapped bitwise-identical: {gate.get('non_swapped_bitwise_identical')}")
        print(f"  forward finite:                {gate.get('forward_finite')}")
        print(f"  swap_info: {json.dumps(r['swap_info'], default=str)}")
    print("=" * 72)
    print(json.dumps(results, indent=2, default=str))


@app.local_entrypoint()
def run(seeds: str = "0,1"):
    """THE SWEEP. Run all 4 configs over `seeds` in SEED-WAVES: wave 0 = all 4 configs
    at seed 0 (a complete, usable directional S) lands FIRST; then wave 1 adds seed 1;
    etc. Each (config, seed) checkpoints + commits IMMEDIATELY, so credits dying
    mid-sweep leaves every completed config on the volume (resume on AWS later).

    Starts at 2 seeds/config (budget). Drop to 1 (`--seeds 0`) if needed — NEVER drop
    a config. Within each wave the 4 configs fan out in parallel (.map).
    """
    import numpy as np

    seed_list = [int(s) for s in seeds.split(",") if s.strip() != ""]
    assert seed_list, "need ≥1 seed"
    print(f"[P3] 10B sweep: configs={ALL_CONFIGS} seeds={seed_list} (seed-wave order)")
    print(f"[P3] GPU={_GPU}  out={OUT_DIR}  recipe=transfer_a1.RECIPE (frozen)")

    all_results = []
    for wi, s in enumerate(seed_list):
        wave_pairs = [(cfg, s) for cfg in ALL_CONFIGS]   # all 4 configs at this seed
        print(f"\n[P3] === WAVE {wi} (seed {s}): {[c for c in ALL_CONFIGS]} in parallel ===")
        wave_results = list(transfer_config_seed.map(wave_pairs))
        all_results.extend(wave_results)
        for r in wave_results:
            print(f"[P3]   wave{wi} {r['config']} s{s}: {r['score_pct']}%")
        # Finalize after EVERY wave → the aggregate on the volume is always current
        # for the largest completed seed-balanced set (earliest usable S).
        agg = finalize.remote()
        v = agg.get("VERDICT", agg.get("status"))
        print(f"[P3]   wave{wi} interim verdict: {v}")

    print("\n" + "=" * 72)
    print("P3 (10B) — SWEEP COMPLETE. FROZEN RULE APPLIED.")
    print("=" * 72)
    final = finalize.remote()
    print(json.dumps(final, indent=2, default=str))


@app.local_entrypoint()
def finalize_only():
    """Recompute S from whatever (config,seed) checkpoints have landed (no GPU).
    Use to read the current state after a budget-truncated or AWS-resumed sweep."""
    print(json.dumps(finalize.remote(), indent=2, default=str))
