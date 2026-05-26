# GPU policy: B200 first (newest = most price-efficient per project rule),
# H200 fallback. Never H100/A100/L40S.
"""A1 G3-pre — TRANSFER-BUDGET ROBUSTNESS SWEEP (spec §2.1 "Transfer-budget sweep
(the chief threat)", gate G3-pre).

THE THREAT this experiment exists to catch: the A1 unblinding (G3) found S_B(LM)=0.18
→ H_repurpose (the LM's before→after change is necessary). The chief confound is that
S_B is low only because the FROZEN recipe (1500 steps) is too short — i.e. base Gemma 2
just needs more training budget, and given it, S_B would climb toward 0.90 (recipe
absorbing the difference → primary confounded → defers to A2 §2.2).

We test this by sweeping the TRANSFER BUDGET — primarily STEPS (the stated concern,
RECIPE["max_steps"]) — and recomputing S_A, S_B at each budget with the SAME bootstrap +
frozen rule. The output is the S_A(budget) / S_B(budget) curves.

  Decision rule (spec §2.1):
    * S_B flat-and-<0.70 across budget (S_A flat too)  → VERDICT ROBUST
        ("the LM is rewritten" holds; base Gemma does NOT just need more steps).
    * S_B climbs toward 0.90 with budget               → recipe absorbing the difference
        → PRIMARY CONFOUNDED → defer to A2. Reported honestly if it happens.

Budget points swept (each its OWN CEILING + FLOOR — never reuse the 1500-step ones to
compute S at a different budget):
    * steps_3000  — r16, max_steps 3000   (2× the frozen budget)
    * steps_6000  — r16, max_steps 6000   (4× the frozen budget)
    * rank_64     — r64/α128, max_steps 1500  (a capacity dimension of "budget", cheap)
  The FROZEN 1500-step point (r16) is the first point of every curve, READ from the
  landed A1 results on the volume (CEILING from a1_pilot/sigma_seed.json ×5, the swaps +
  FLOOR from a1_contrast/<config>/s<seed>.json ×3) — that point already has its OWN
  CEILING & FLOOR at 1500, so reading it is not the forbidden cross-budget reuse.

Design rules (CLAUDE.md + spec hard rules):
  * NEVER run model compute locally — all on Modal, gpu=["B200","H200"], fan out with .map().
  * Do NOT change the frozen recipe except the swept budget dimension — budget is passed
    ONLY via the `recipe` override dict (transfer_a1.RECIPE / the yaml are NEVER edited).
    Every other knob (lr, lora targets, data, eval, prompt, n_train, n_eval) is identical.
  * NO try/except hiding — a diverged run raises (RuntimeError) and is reported, not dropped.
  * NEVER fabricate or spin — if S_B climbs, the curve says so.
  * Commit nothing; NEW files only. Distinct output per (budget, config, seed); vol.commit().

Reuses (read, do NOT edit — frozen/post-freeze):
  * transfer_a1.run_transfer_ceiling(seed, recipe=<override>)        — CEILING engine.
  * contrast_a1.run_transfer_contrast(config, seed, recipe=<override>) — swap engine.
  * modal_pg_a1_contrast._bootstrap_S_ci                              — the frozen S + CI.
  * modal_pg.{HF_ENV, VOLUMES, _set_jit_cache, hf_secret, vol_res}    — the harness.

Run order:
    modal run -m infra.modal_pg_a1_budget::verify_recipes   # print every swept recipe (no GPU)
    modal run --detach -m infra.modal_pg_a1_budget::sweep   # the budget sweep (detached)
"""
from __future__ import annotations

import json
import os

import modal

from infra.image_base import vla_image_base
from infra.modal_pg import HF_ENV, VOLUMES, _set_jit_cache, hf_secret, vol_res
# Reuse the EXACT frozen bootstrap + S estimator from the G3 unblinding module.
from infra.modal_pg_a1_contrast import _bootstrap_S_ci

APP_NAME = "pg-a1-budget"

# Identical stack to modal_pg_a1_contrast.a1_image (research stack + peft 0.19.1).
budget_image = (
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
# 6000 steps at the frozen batch/eval can run long; give generous headroom (the 1500
# CEILING took well under an hour; 4× steps ⇒ keep margin). One container per (b,cfg,seed).
_TIMEOUT = 5 * 3600

ALL_CONFIGS = ("CEILING", "PRIMARY_A", "PRIMARY_B", "FLOOR")
SWAP_CONFIGS = ("PRIMARY_A", "PRIMARY_B", "FLOOR")
DEFAULT_SEEDS = (0, 1, 2)

# ===========================================================================
# The swept budget points. Each is a `recipe` OVERRIDE dict that updates the
# frozen transfer_a1.RECIPE. ONLY the budget dimension changes — nothing else.
# The frozen 1500-step (r16) point is NOT here: it is read from the landed A1
# results (it already has its own CEILING & FLOOR at 1500).
# ===========================================================================
BUDGET_POINTS: dict[str, dict] = {
    # STEPS sweep — the stated concern ("base Gemma needs more steps"). Same r16.
    "steps_3000": {"max_steps": 3000},
    "steps_6000": {"max_steps": 6000},
    # RANK point — a capacity axis of "budget" (cheap; 1500 steps). r64/α128 keeps
    # the frozen α=2r ratio (16→32, 64→128) so only the rank/capacity changes.
    "rank_64": {"lora_rank": 64, "lora_alpha": 128},
}

# The frozen baseline point (first point of every curve). Its results are LANDED:
#   CEILING ×5  → a1_pilot/sigma_seed.json   (per_seed_score)
#   swaps + FLOOR ×3 → a1_contrast/<config>/s<seed>.json (each has "score")
FROZEN_LABEL = "steps_1500_frozen"
FROZEN_RECIPE_DESC = "transfer_a1.RECIPE AS-IS (r16/α32/1500 steps/16k train/1k eval)"


# ===========================================================================
# One (budget, config, seed) transfer + eval (GPU). Dispatches CEILING →
# run_transfer_ceiling, swaps → run_transfer_contrast — BOTH with the recipe
# override. One container per triple → fan out with .map().
# ===========================================================================

@app.function(image=budget_image, volumes=VOLUMES, gpu=_GPU, timeout=_TIMEOUT)
def transfer_budget_config_seed(args: tuple) -> dict:
    budget_label, recipe_override, config_name, seed = args
    os.chdir("/repo")
    _set_jit_cache()
    from pathlib import Path

    assert budget_label in BUDGET_POINTS, f"unknown budget {budget_label!r}"
    assert config_name in ALL_CONFIGS, f"unknown config {config_name!r}"

    # Dispatch to the FROZEN engines, passing the budget override. CEILING and the
    # swaps share the identical recipe by construction; only the tower init and the
    # swept budget knob differ.
    if config_name == "CEILING":
        from infra.pg.transfer_a1 import run_transfer_ceiling
        result = run_transfer_ceiling(seed=seed, recipe=recipe_override)
    else:
        from infra.pg.contrast_a1 import run_transfer_contrast
        result = run_transfer_contrast(config_name=config_name, seed=seed,
                                       recipe=recipe_override)

    result["budget_label"] = budget_label
    result["budget_override"] = recipe_override

    # Distinct subdir per (budget, config, seed) — spec hard rule 5 (no last-write-wins).
    out_dir = Path(f"/vol/results/a1_budget_sweep/{budget_label}/{config_name}")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"s{seed}.json").write_text(json.dumps(result, indent=2))
    vol_res.commit()
    print(f"[budget] {budget_label}/{config_name} s{seed} "
          f"→ score={result['score_pct']}% (steps={result['recipe']['max_steps']}, "
          f"r={result['recipe']['lora_rank']}) written + committed")
    return result


# ===========================================================================
# smoke — a 2-step run through BOTH engines (CEILING + one swap) with a recipe
# override, proving the dispatch + override + swap-gates + scoring path before
# the 36-run fan-out is committed. Does NOT write to the sweep dir.
# ===========================================================================

@app.function(image=budget_image, volumes=VOLUMES, gpu=_GPU, timeout=_TIMEOUT)
def _smoke_one(args: tuple) -> dict:
    config_name, override = args
    os.chdir("/repo")
    _set_jit_cache()
    if config_name == "CEILING":
        from infra.pg.transfer_a1 import run_transfer_ceiling
        r = run_transfer_ceiling(seed=0, recipe=override)
    else:
        from infra.pg.contrast_a1 import run_transfer_contrast
        r = run_transfer_contrast(config_name=config_name, seed=0, recipe=override)
    return {"config": config_name, "score_pct": r["score_pct"],
            "max_steps": r["recipe"]["max_steps"], "lora_rank": r["recipe"]["lora_rank"],
            "n_train": r["n_train"], "n_eval": r["n_eval"]}


@app.local_entrypoint()
def smoke():
    """2-step smoke through the CEILING + LM-swap engines with a tiny budget override
    (proves dispatch + recipe override + swap gates + scoring; NOT a measurement)."""
    tiny = {"max_steps": 2, "n_eval": 16, "lora_rank": 64, "lora_alpha": 128}
    pairs = [("CEILING", {"max_steps": 2, "n_eval": 16}), ("PRIMARY_B", tiny)]
    print(f"[smoke] running {pairs} (2-step, n_eval=16) — pre-flight only")
    out = list(_smoke_one.map(pairs))
    print(json.dumps(out, indent=2))
    print("[smoke] OK — both engines accept the recipe override and produce a score.")


# ===========================================================================
# Per-budget finalize — apply the SAME frozen rule + bootstrap at ONE budget.
# Each budget uses its OWN CEILING & FLOOR (the four configs run at that budget).
# Mirrors modal_pg_a1_contrast.finalize but takes the budget's own ceiling
# scores (NOT the 1500 pilot) — that is the whole point of the sweep.
# ===========================================================================

def _mean_ci(scores):
    import numpy as np
    a = np.asarray(scores, dtype=float)
    m = float(a.mean())
    sd = float(a.std(ddof=1)) if a.size > 1 else 0.0
    half = 1.96 * sd / np.sqrt(a.size) if a.size > 1 else 0.0
    return {"mean": m, "mean_pct": round(100 * m, 3), "sd": sd,
            "ci95_low": m - half, "ci95_high": m + half,
            "per_seed": list(a), "n": int(a.size)}


def _verdict_tower(S):
    import numpy as np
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
        v += " [CI-robust: 95% CI lower bound >=0.90]"
    elif S["S_ci95_high"] < 0.70:
        v += " [CI-robust: 95% CI upper bound <0.70]"
    return v


def _finalize_one_budget(budget_label: str, recipe_desc: str,
                         ceiling_scores, floor_scores, pa_scores, pb_scores,
                         per_seed: dict) -> dict:
    """Apply the FROZEN A1 rule at a SINGLE budget, using that budget's OWN CEILING
    & FLOOR. Identical estimand to the G3 unblinding (_bootstrap_S_ci), only the
    ceiling/floor come from runs at THIS budget."""
    import numpy as np

    ceiling_mean = float(np.mean(ceiling_scores))
    floor_mean = float(np.mean(floor_scores))
    inclusion_gap = ceiling_mean - floor_mean
    inclusion_pass = bool(inclusion_gap >= 0.15)

    S_A = _bootstrap_S_ci(pa_scores, floor_scores, ceiling_scores)
    S_B = _bootstrap_S_ci(pb_scores, floor_scores, ceiling_scores)
    verdict_A = _verdict_tower(S_A)
    verdict_B = _verdict_tower(S_B)

    sa, sb = S_A["S_point"], S_B["S_point"]
    if not inclusion_pass:
        joint = ("INCLUSION-FLOOR FAIL: CEILING-FLOOR<0.15 at this budget → "
                 "VQAv2 uninformative (reported as-is, no verdict forced).")
    elif sa >= 0.90 and sb >= 0.90:
        joint = "H_translate (both towers' change NOT necessary)"
    elif sa < 0.70 or sb < 0.70:
        which = []
        if sa < 0.70:
            which.append("vision (PRIMARY-A)")
        if sb < 0.70:
            which.append("LM (PRIMARY-B)")
        joint = f"H_repurpose for: {', '.join(which)}"
    else:
        joint = "indeterminate (0.70-0.90 zone) → defer to A2"

    return {
        "budget_label": budget_label,
        "recipe": recipe_desc,
        "task": "VQAv2",
        "metric": "VQAv2 soft-accuracy (official vqaEval, min(1,#match/3))",
        "per_config": {
            "CEILING": _mean_ci(ceiling_scores),
            "PRIMARY_A": _mean_ci(pa_scores),
            "PRIMARY_B": _mean_ci(pb_scores),
            "FLOOR": _mean_ci(floor_scores),
        },
        "per_seed_raw": per_seed,
        "inclusion_floor": {"ceiling_minus_floor": inclusion_gap,
                            "threshold": 0.15, "pass": inclusion_pass},
        "S_A_vision": {**S_A, "tower_verdict": verdict_A,
                       "question": "is the vision before->after change necessary?"},
        "S_B_lm": {**S_B, "tower_verdict": verdict_B,
                   "question": "is the LM before->after change necessary?"},
        "VERDICT": joint,
    }


@app.function(image=budget_image, volumes=VOLUMES, timeout=1800, cpu=2.0)
def finalize_sweep(results: list, seed_list: list) -> dict:
    """Collect every (budget, config, seed) score, READ the landed frozen-1500
    baseline from the volume (its own CEILING & FLOOR), recompute S_A/S_B at each
    budget with the SAME bootstrap + frozen rule, and write the S(budget) curves.

    The robustness call is made HERE, comparing S_B across budget (is it flat-and-
    <0.70, or climbing toward 0.90?). No spin — the curve decides.
    """
    os.chdir("/repo")
    from pathlib import Path

    import numpy as np

    # ---- group swept results by (budget, config) ------------------------------
    by: dict = {b: {c: {} for c in ALL_CONFIGS} for b in BUDGET_POINTS}
    for r in results:
        by[r["budget_label"]][r["config"]][str(r["seed"])] = r["score"]

    # ---- READ the frozen 1500 baseline from the landed A1 artifacts ------------
    # CEILING ×5 from the pilot (its OWN ceiling at 1500).
    pilot = json.loads(Path("/vol/results/a1_pilot/sigma_seed.json").read_text())
    frozen_ceiling = list(pilot["per_seed_score"].values())
    # Swaps + FLOOR ×N from the G3 contrast (its OWN floor at 1500).
    frozen_scores: dict = {c: {} for c in SWAP_CONFIGS}
    for cfg in SWAP_CONFIGS:
        d = Path(f"/vol/results/a1_contrast/{cfg}")
        files = sorted(d.glob("s*.json"))
        assert files, f"frozen baseline: no landed A1 results for {cfg} at {d}"
        for fp in files:
            rr = json.loads(fp.read_text())
            frozen_scores[cfg][str(rr["seed"])] = rr["score"]

    # ---- finalize the frozen point + every swept budget ------------------------
    budgets_out: dict = {}

    # frozen-1500 first (the curve's anchor point).
    fa = sorted(frozen_scores["PRIMARY_A"].keys())
    budgets_out[FROZEN_LABEL] = _finalize_one_budget(
        FROZEN_LABEL, FROZEN_RECIPE_DESC,
        ceiling_scores=frozen_ceiling,
        floor_scores=[frozen_scores["FLOOR"][s] for s in fa],
        pa_scores=[frozen_scores["PRIMARY_A"][s] for s in fa],
        pb_scores=[frozen_scores["PRIMARY_B"][s] for s in fa],
        per_seed={"CEILING": pilot["per_seed_score"], **frozen_scores},
    )

    for b, override in BUDGET_POINTS.items():
        cfgs = by[b]
        ss = sorted(cfgs["CEILING"].keys())  # the seeds that landed
        # Fail loud if a budget point is incomplete — never silently average a hole.
        for c in ALL_CONFIGS:
            missing = [s for s in ss if s not in cfgs[c]]
            assert not missing, f"budget {b}: config {c} missing seeds {missing} (incomplete run)"
        recipe_desc = f"frozen recipe with override {override}"
        budgets_out[b] = _finalize_one_budget(
            b, recipe_desc,
            ceiling_scores=[cfgs["CEILING"][s] for s in ss],
            floor_scores=[cfgs["FLOOR"][s] for s in ss],
            pa_scores=[cfgs["PRIMARY_A"][s] for s in ss],
            pb_scores=[cfgs["PRIMARY_B"][s] for s in ss],
            per_seed=cfgs,
        )

    # ---- the S(budget) curves + the robustness call ----------------------------
    # Order the curve by training budget then rank (frozen first).
    curve_order = [FROZEN_LABEL, "steps_3000", "steps_6000", "rank_64"]
    curve_order = [b for b in curve_order if b in budgets_out]

    SA_curve = [(b, budgets_out[b]["S_A_vision"]["S_point"],
                 budgets_out[b]["S_A_vision"]["S_ci95_low"],
                 budgets_out[b]["S_A_vision"]["S_ci95_high"]) for b in curve_order]
    SB_curve = [(b, budgets_out[b]["S_B_lm"]["S_point"],
                 budgets_out[b]["S_B_lm"]["S_ci95_low"],
                 budgets_out[b]["S_B_lm"]["S_ci95_high"]) for b in curve_order]

    # Robustness call (spec §2.1), made on the STEPS sweep (the stated threat).
    # Compare S_B at the frozen point vs the highest STEPS budget; "climbing toward
    # 0.90" is the confound. We report flat-and-<0.70 vs climbing on the literal
    # numbers — no spin.
    steps_labels = [b for b in curve_order if b == FROZEN_LABEL or b.startswith("steps_")]
    sb_steps = [budgets_out[b]["S_B_lm"]["S_point"] for b in steps_labels]
    sa_steps = [budgets_out[b]["S_A_vision"]["S_point"] for b in steps_labels]
    sb_max_steps = float(np.nanmax(sb_steps))
    sb_min_steps = float(np.nanmin(sb_steps))
    sb_span = sb_max_steps - sb_min_steps
    # All-budget view (incl. rank) for completeness.
    sb_all = [budgets_out[b]["S_B_lm"]["S_point"] for b in curve_order]
    sb_all_max = float(np.nanmax(sb_all))

    sb_flat_below_070 = bool(sb_max_steps < 0.70)            # every steps point < 0.70
    sb_climbs_to_090 = bool(sb_max_steps >= 0.90)            # any steps point >= 0.90
    # "Climbing toward 0.90" with a margin: a material upward trend that breaches the
    # indeterminate zone (>=0.70) as budget grows.
    sb_breaches_070 = bool(sb_max_steps >= 0.70)

    if sb_flat_below_070:
        robustness = ("VERDICT ROBUST: S_B stays < 0.70 across the entire STEPS sweep "
                      f"(max S_B over steps = {sb_max_steps:.3f}, span = {sb_span:.3f}). "
                      "'The LM is rewritten' holds; base Gemma does NOT just need more steps "
                      "— H_repurpose for the LM is not a budget artefact.")
    elif sb_climbs_to_090:
        robustness = ("PRIMARY CONFOUNDED: S_B climbs to >= 0.90 with STEPS budget "
                      f"(max S_B over steps = {sb_max_steps:.3f}). The recipe is absorbing "
                      "the LM difference → A1 primary confounded → DEFER to A2 (spec §2.2).")
    elif sb_breaches_070:
        robustness = ("PARTIAL / INDETERMINATE: S_B rises out of <0.70 into the 0.70-0.90 "
                      f"zone with STEPS budget (max S_B over steps = {sb_max_steps:.3f}), but "
                      "does not reach 0.90. The clean H_repurpose call is budget-sensitive; "
                      "treat as indeterminate and consult A2 (spec §2.2). Reported as-is.")
    else:
        robustness = (f"S_B max over steps = {sb_max_steps:.3f} (unexpected branch); "
                      "inspect the curve.")

    out = {
        "experiment": "A1 G3-pre — transfer-budget robustness sweep (spec §2.1)",
        "prereg_tag": "prereg-v10 @ 80b1167352859be2e5d91871cce238efe927556f",
        "threat_tested": ("does S_B (LM) climb with transfer budget (base Gemma just needs "
                          "more steps → recipe absorbs the difference → primary confounded), "
                          "or is it flat-and-<0.70 (verdict robust)?"),
        "seeds_per_budget_point": seed_list,
        "budget_points": {FROZEN_LABEL: "r16/1500 (the frozen baseline, READ from landed A1)",
                          **{b: ov for b, ov in BUDGET_POINTS.items()}},
        "frozen_baseline_source": ("CEILING from a1_pilot/sigma_seed.json (×5); swaps+FLOOR "
                                   "from a1_contrast/<config>/s<seed>.json (×3)"),
        "per_budget": budgets_out,
        "S_A_curve": [{"budget": b, "S": s, "ci95_low": lo, "ci95_high": hi}
                      for (b, s, lo, hi) in SA_curve],
        "S_B_curve": [{"budget": b, "S": s, "ci95_low": lo, "ci95_high": hi}
                      for (b, s, lo, hi) in SB_curve],
        "S_B_over_steps": {"min": sb_min_steps, "max": sb_max_steps, "span": sb_span,
                           "labels": steps_labels},
        "S_A_over_steps": {"min": float(np.nanmin(sa_steps)),
                           "max": float(np.nanmax(sa_steps)), "labels": steps_labels},
        "S_B_max_all_budgets_incl_rank": sb_all_max,
        "ROBUSTNESS_CALL": robustness,
        "decision_rule": ("S_B flat-and-<0.70 across budget (S_A flat) → verdict ROBUST; "
                          "S_B climbs toward 0.90 → recipe absorbing → primary confounded → "
                          "defer to A2 (spec §2.1)."),
        "caveats": ("single task (VQAv2); n=3 seeds per swept budget point; CEILING at the "
                    "frozen point is n=5 (reused pilot). STEPS is the swept threat dimension; "
                    "rank_64 is a secondary capacity point."),
    }

    p = Path("/vol/results/a1_budget_sweep/sweep_curves.json")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=2, default=str))
    # Also write each per-budget aggregate next to its config dirs.
    for b, agg in budgets_out.items():
        if b == FROZEN_LABEL:
            continue
        ap = Path(f"/vol/results/a1_budget_sweep/{b}/aggregate.json")
        ap.parent.mkdir(parents=True, exist_ok=True)
        ap.write_text(json.dumps(agg, indent=2, default=str))
    vol_res.commit()
    print(f"[budget] sweep_curves.json written + committed to {p}")
    return out


# ===========================================================================
# Entrypoints.
# ===========================================================================

@app.local_entrypoint()
def verify_recipes():
    """Print the FROZEN base recipe and every swept recipe (the override applied),
    so a reviewer can confirm ONLY the budget dimension changes. No GPU, no training."""
    from infra.pg.transfer_a1 import RECIPE
    print("=" * 72)
    print("A1 G3-pre — swept recipes (ONLY the budget dimension differs)")
    print("=" * 72)
    print(f"\nFROZEN base recipe (transfer_a1.RECIPE):")
    print(json.dumps(RECIPE, indent=2))
    for b, override in BUDGET_POINTS.items():
        merged = dict(RECIPE)
        merged.update(override)
        # Show only the keys that changed vs the frozen recipe.
        changed = {k: (RECIPE.get(k), v) for k, v in merged.items() if RECIPE.get(k) != v}
        print(f"\n[{b}] override={override}")
        print(f"  changed-vs-frozen (frozen -> swept): "
              f"{ {k: f'{old} -> {new}' for k, (old, new) in changed.items()} }")
        assert set(changed.keys()) <= {"max_steps", "lora_rank", "lora_alpha"}, (
            f"budget {b} changes a non-budget knob {set(changed) - {'max_steps','lora_rank','lora_alpha'}}"
            " — the sweep must vary ONLY the budget dimension."
        )
    print("\n" + "=" * 72)
    print("OK — every swept point differs from the frozen recipe ONLY in "
          "{max_steps | lora_rank+lora_alpha}.")


@app.local_entrypoint()
def sweep(seeds: str = "0,1,2", budgets: str = "steps_3000,steps_6000,rank_64"):
    """G3-pre: fan EVERY (budget, config, seed) triple out in PARALLEL (one
    B200/H200 container each), then finalize the S(budget) curves + robustness call.

    Each swept budget runs ALL FOUR configs (CEILING, PRIMARY_A, PRIMARY_B, FLOOR)
    so it has its OWN ceiling & floor. The frozen 1500 point is READ from the landed
    A1 results in finalize (it already has its own ceiling & floor at 1500).

    Run DETACHED so a dropped shell never truncates the fan-out:
        modal run --detach -m infra.modal_pg_a1_budget::sweep
    """
    seed_list = [int(s) for s in seeds.split(",") if s.strip() != ""]
    assert len(seed_list) >= 3, f"spec §2.1 needs >=3 seeds/budget point; got {seed_list}"
    budget_list = [b.strip() for b in budgets.split(",") if b.strip()]
    for b in budget_list:
        assert b in BUDGET_POINTS, f"unknown budget {b!r}; known: {list(BUDGET_POINTS)}"

    # (budget_label, recipe_override, config, seed) for every swept point × 4 configs × seeds.
    triples = [(b, BUDGET_POINTS[b], c, s)
               for b in budget_list for c in ALL_CONFIGS for s in seed_list]
    print(f"[budget] G3-pre SWEEP: fanning out {len(triples)} (budget, config, seed) runs")
    print(f"  budgets={budget_list}  configs={ALL_CONFIGS}  seeds={seed_list}")
    for b in budget_list:
        print(f"    {b}: override={BUDGET_POINTS[b]}")

    results = list(transfer_budget_config_seed.map(triples))

    agg = finalize_sweep.remote(results, seed_list)
    print("\n" + "=" * 72)
    print("A1 G3-pre — BUDGET SWEEP DONE. S(budget) curves + robustness call:")
    print("=" * 72)
    print(json.dumps(agg, indent=2, default=str))
