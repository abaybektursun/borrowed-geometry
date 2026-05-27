# GPU policy: B200 first (newest = most price-efficient), H200 fallback.
"""Modal app — W8 simple weight + activation cross-check (spec §7 W8, amendment
2026-05-27). EXPLORATORY / DISCOVERY. ~0 GPU (CPU for weights; one TINY GPU harvest
for the activation test — a few hundred image+text tokens, B200/H200).

Interrogates the study's most surprising finding: W1 says the LM weight change is
FULL-RANK + uniform across all 26 layers (eff-rank ~1440), yet the Delta-Crosscoder says
emergent=0 (re-weighting, NO new feature directions). **How does a full-rank ΔW produce
NO new directions?** Reconciling hypothesis: a full-rank ΔW can be a rotation/rescaling
WITHIN the base weight's existing output (column) space.

Two cross-checks (pure math in infra.pg.w8_weight_activation):
  PART 1 — WEIGHT (CPU, cached weights only): per LM decoder matrix (q/k/v/o/gate/up/down,
    sampled layers) the SVD spectrum of ΔW=(L1−L0) + magnitude histogram + the
    SUBSPACE-OVERLAP between col(ΔW) and col(W0), vs an N3-style random-ΔW null. HIGH
    overlap → full-rank ΔW reuses base output directions (re-weighting), reconciling
    full-rank + emergent=0.
  PART 2 — ACTIVATION (the DIRECT test; tiny GPU harvest): do PG2-LM activations span the
    SAME PCA subspace as decoder-reset base-Gemma2 activations, at L5/L12/L20, on a shared
    paired probe set? HIGH overlap vs a random-subspace floor → re-weighting within the
    existing activation subspace → corroborates crosscoder emergent=0. Reuses the EXACT
    paired before/after build + harvest from modal_pg_w4_crosscoder (leak-gated).

Calibration anchors (from already-run, cached artifacts — NOT recomputed):
  N1 identity   max|ΔW| = 0
  N3 random-null rel-Frob ~1.86, eff-rank ~1618 (the full-rank null)
  W1 LM ΔW      eff-rank ~1440 (full-rank), rel-Frob ~0.24 uniform across depth
  Crosscoder    emergent_frac=0 at L5/L12/L20, FVU 0.02–0.13

Discipline (CLAUDE.md / spec):
  * NEVER run model compute locally — Modal only. Weight part is CPU; activation part is a
    minimal GPU harvest (justified: raw paired acts are NOT on the volume).
  * NO try/except — fail loud. Numbers FIRST; figures (separate) illustrate them.
  * New file only. Output /vol/results/w8_analysis/. Commit post-unblind; do NOT re-tag prereg.

Run:
    modal run -m infra.modal_pg_w8::smoke          # CPU weight + tiny GPU harvest shapes
    modal run --detach -m infra.modal_pg_w8::weight   # PART 1 (CPU)
    modal run --detach -m infra.modal_pg_w8::activation  # PART 2 (tiny GPU)
    modal run --detach -m infra.modal_pg_w8::all      # both, write combined manifest
"""
from __future__ import annotations

import json
import os

import modal

from infra.modal_pg import VOLUMES, _set_jit_cache, hf_secret, research_image, vol_res
# Reuse the crosscoder image (carries the same research stack) for the GPU harvest, and
# its leak-gated paired before/after build + harvest verbatim — the activation test must
# use the IDENTICAL regime the crosscoder adjudicated.
from infra.modal_pg_w4_crosscoder import (
    crosscoder_image,
    _build_before_after,
    _build_mm_batch,
    _harvest_paired_layer,
)

APP_NAME = "pg-w8"
app = modal.App(APP_NAME, secrets=[hf_secret])

# Frozen W8 config (recorded in the manifest).
# LM matrix types to spectrum-analyse, and the layer sample (early/mid/late + the
# crosscoder layers 5/12/20). All < 26 (Gemma2-2B decoder depth).
LM_MATRIX_TYPES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
WEIGHT_LAYER_SAMPLE = (0, 5, 12, 20, 25)
# Subspace-overlap rank for the weight test (top-k output directions). 64 ≪ d_model 2304,
# so the chance floor k/out is small and a real overlap is unambiguous.
WEIGHT_OVERLAP_K = 64
# Ranks for the faithful "fraction of ΔW energy inside W0's top-r output subspace" curve.
ENERGY_RANKS = (8, 32, 64, 128, 256, 512, 1024)
# Random-ΔW null draws for the WEIGHT test. The analytic floors (k/out for overlap, r/out
# for energy) are exact and reported as the primary comparator; this Monte-Carlo just
# confirms them, so a few draws suffice (each draw is a full 9216×2304 random matrix).
WEIGHT_N_RANDOM = 4
# Activation test: crosscoder layers; PCA subspace rank; same random-null reps.
ACT_LAYERS = (5, 12, 20)
ACT_OVERLAP_K = 64
ACT_MAX_TOKENS = 15000           # cap PCA tokens (≫ d=2304 → top-64 subspace well-estimated)
N_RANDOM_NULL = 8
SEED = 1337


# ===========================================================================
# PART 1 — WEIGHT cross-check (CPU). Load PG2 + base Gemma2 from cache.
# ===========================================================================

@app.function(image=research_image, volumes=VOLUMES, timeout=5400, cpu=16.0, memory=64000)
def run_weight() -> dict:
    """Per sampled LM decoder matrix: ΔW SVD spectrum + magnitude hist + col(ΔW)↔col(W0)
    subspace overlap vs random-ΔW null. CPU only (state_dict math)."""
    os.chdir("/repo")
    import numpy as np
    import torch
    from transformers import AutoModelForCausalLM, PaliGemmaForConditionalGeneration

    from infra.pg.entities import ENTITIES, resolve_submodule_paths
    from infra.pg.contrast_a1 import L0_GEMMA_REPO
    from infra.pg import w8_weight_activation as W8

    print("[W8/weight] loading PaliGemma2 (after) …")
    pg = PaliGemmaForConditionalGeneration.from_pretrained(
        ENTITIES["PG"].repo_id, torch_dtype=torch.bfloat16, device_map="cpu",
        attn_implementation="sdpa")
    paths = resolve_submodule_paths(pg)
    pg_lm_sd = {k: v.clone() for k, v in pg.get_submodule(paths["language_model"]).state_dict().items()}
    del pg

    print("[W8/weight] loading base gemma-2-2b (before) …")
    g2 = AutoModelForCausalLM.from_pretrained(
        L0_GEMMA_REPO, revision=ENTITIES["L0"].revision, torch_dtype=torch.bfloat16,
        device_map="cpu", attn_implementation="eager")
    l0_sd = {k: v.clone() for k, v in g2.model.state_dict().items()}
    del g2

    def _find_key(layer_idx, mtype):
        # Gemma2 decoder keys: layers.{i}.self_attn.{q,k,v,o}_proj.weight,
        # layers.{i}.mlp.{gate,up,down}_proj.weight.
        sub = "self_attn" if mtype in ("q_proj", "k_proj", "v_proj", "o_proj") else "mlp"
        key = f"layers.{layer_idx}.{sub}.{mtype}.weight"
        assert key in pg_lm_sd and key in l0_sd, f"missing key {key} in PG/L0 state_dict"
        return key

    results = {"config": {"lm_matrix_types": LM_MATRIX_TYPES, "layer_sample": WEIGHT_LAYER_SAMPLE,
                          "overlap_k": WEIGHT_OVERLAP_K, "n_random_null": N_RANDOM_NULL, "seed": SEED},
               "calibration": {"N1_identity_max_dW": 0.0, "N3_null_rel_frob": 1.86,
                               "N3_null_eff_rank": 1618.4, "W1_LM_eff_rank": 1440.3,
                               "W1_LM_rel_frob": 0.2379},
               "per_matrix": {}, "by_matrix_type_overlap": {}}

    overlap_by_type = {mt: [] for mt in LM_MATRIX_TYPES}
    null_by_type = {mt: [] for mt in LM_MATRIX_TYPES}
    energy_by_type = {mt: [] for mt in LM_MATRIX_TYPES}

    for L in WEIGHT_LAYER_SAMPLE:
        for mt in LM_MATRIX_TYPES:
            key = _find_key(L, mt)
            Wb = l0_sd[key].float().numpy()
            Wa = pg_lm_sd[key].float().numpy()
            spec = W8.delta_spectrum(Wb, Wa)
            ov = W8.delta_vs_base_subspace_overlap(
                Wb, Wa, k=WEIGHT_OVERLAP_K, n_random=WEIGHT_N_RANDOM, seed=SEED)
            en = W8.delta_energy_in_base_subspace(
                Wb, Wa, ranks=ENERGY_RANKS, n_random=WEIGHT_N_RANDOM, seed=SEED)
            tag = f"L{L}.{mt}"
            results["per_matrix"][tag] = {
                "layer": L, "matrix_type": mt, "shape": spec["shape"],
                "participation_ratio": spec["participation_ratio"],
                "participation_ratio_frac_of_maxrank": spec["participation_ratio_frac_of_maxrank"],
                "rel_frob": spec["rel_frob"],
                "energy_top1_frac": spec["energy_top1_frac"],
                "energy_top10_frac": spec["energy_top10_frac"],
                "energy_top50_frac": spec["energy_top50_frac"],
                # keep the full normalised spectrum + value-hist for the figure.
                "sv_normalised": spec["sv_normalised"],
                "delta_value_hist": spec["delta_value_hist"],
                # strict top-k(ΔW)↔top-k(W0) overlap (dominant-direction coincidence).
                "overlap_real": ov["overlap_real"],
                "overlap_null_random_dW_mean": ov["overlap_null_random_dW_mean"],
                "overlap_null_random_dW_std": ov["overlap_null_random_dW_std"],
                "chance_floor_k_over_out": ov["chance_floor_k_over_out"],
                "excess_over_null": ov["excess_over_null"],
                "k_sweep_overlap_real": ov["k_sweep_overlap_real"],
                "overlap_interpretation": ov["interpretation"],
                # FAITHFUL energy-in-base-subspace curve (does ΔW live in W0's output span).
                "frac_energy_in_base_topr_real": en["frac_energy_in_base_topr_real"],
                "frac_energy_in_base_topr_null_mean": en["frac_energy_in_base_topr_null_mean"],
                "chance_frac_r_over_out": en["chance_frac_r_over_out"],
                "energy_headline_rank": en["headline_rank"],
                "energy_headline_real": en["headline_real"],
                "energy_headline_chance": en["headline_chance"],
                "energy_interpretation": en["interpretation"],
            }
            overlap_by_type[mt].append(ov["overlap_real"])
            null_by_type[mt].append(ov["overlap_null_random_dW_mean"])
            energy_by_type[mt].append(en["headline_excess_over_chance"])
            print(f"[W8/weight] {tag:14s} PR={spec['participation_ratio']:7.1f} "
                  f"top1E={spec['energy_top1_frac']:.3f} relF={spec['rel_frob']:.3f} "
                  f"overlap_real={ov['overlap_real']:.3f}(null {ov['overlap_null_random_dW_mean']:.3f}) "
                  f"| E_in_base@r{en['headline_rank']}={en['headline_real']:.3f}(chance {en['headline_chance']:.3f})")

    # aggregate per matrix type (mean over sampled layers).
    for mt in LM_MATRIX_TYPES:
        ov_arr = np.asarray(overlap_by_type[mt]); nl_arr = np.asarray(null_by_type[mt])
        en_arr = np.asarray(energy_by_type[mt])
        results["by_matrix_type_overlap"][mt] = {
            "overlap_real_mean": float(ov_arr.mean()), "overlap_real_std": float(ov_arr.std()),
            "overlap_null_mean": float(nl_arr.mean()),
            "chance_floor_k_over_out": float(WEIGHT_OVERLAP_K) / 2304.0,
            "excess_over_null_mean": float((ov_arr - nl_arr).mean()),
            "energy_excess_over_chance_mean": float(en_arr.mean()),
        }

    # headline — TWO metrics:
    #  (a) strict top-k(ΔW)↔top-k(W0) coincidence (does ΔW's DOMINANT output dir = W0's);
    #  (b) faithful: fraction of ΔW energy inside W0's top-r output span vs r/out chance
    #      (does ΔW LIVE in the span W0 spans, regardless of dominant-dir coincidence).
    all_real = [r["overlap_real"] for r in results["per_matrix"].values()]
    all_null = [r["overlap_null_random_dW_mean"] for r in results["per_matrix"].values()]
    all_chance = [r["chance_floor_k_over_out"] for r in results["per_matrix"].values()]
    all_e_real = [r["energy_headline_real"] for r in results["per_matrix"].values()]
    all_e_chance = [r["energy_headline_chance"] for r in results["per_matrix"].values()]
    all_e_excess = [r["energy_headline_real"] - r["energy_headline_chance"]
                    for r in results["per_matrix"].values()]
    results["headline"] = {
        "overlap_strict": {
            "overlap_real_mean": float(np.mean(all_real)),
            "overlap_real_min": float(np.min(all_real)), "overlap_real_max": float(np.max(all_real)),
            "overlap_null_random_dW_mean": float(np.mean(all_null)),
            "chance_floor_mean": float(np.mean(all_chance)),
            "verdict": (
                "ΔW's DOMINANT output directions coincide with W0's dominant output directions"
                if float(np.mean(all_real)) > max(float(np.mean(all_null)), float(np.mean(all_chance))) * 1.5
                else "ΔW's dominant output directions DO NOT coincide with W0's (overlap ~random "
                     "floor) — ΔW re-mixes across W0's full span, not concentrated on W0's top dirs"),
        },
        "energy_in_base_span": {
            "headline_rank": ENERGY_RANKS,
            "frac_energy_real_mean": float(np.mean(all_e_real)),
            "chance_frac_mean": float(np.mean(all_e_chance)),
            "excess_over_chance_mean": float(np.mean(all_e_excess)),
            "verdict": (
                "ΔW PREFERENTIALLY writes into W0's dominant output directions (energy ≫ chance) "
                "→ re-weighting within the base output span (reconciles full-rank + emergent=0)"
                if float(np.mean(all_e_excess)) > 0.05 else
                "ΔW energy ≈ r/out chance in W0's basis → ΔW is ISOTROPIC w.r.t. W0's output span "
                "(uses all of W0's output dimensions ~uniformly, not new dirs and not concentrated)"),
        },
        "n_matrices": len(all_real),
    }
    print(f"\n[W8/weight] HEADLINE strict overlap_real_mean={float(np.mean(all_real)):.3f} "
          f"null={float(np.mean(all_null)):.3f} chance={float(np.mean(all_chance)):.3f}")
    print(f"[W8/weight] HEADLINE energy_in_base_span real_mean={float(np.mean(all_e_real)):.3f} "
          f"chance_mean={float(np.mean(all_e_chance)):.3f} excess={float(np.mean(all_e_excess)):.3f}")
    print(f"[W8/weight] strict: {results['headline']['overlap_strict']['verdict']}")
    print(f"[W8/weight] energy: {results['headline']['energy_in_base_span']['verdict']}")

    from pathlib import Path
    out_dir = Path("/vol/results/w8_analysis"); out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "w8_weight.json").write_text(json.dumps(results, indent=2))
    vol_res.commit()
    print(f"[W8/weight] written → {out_dir}/w8_weight.json")
    return results


# ===========================================================================
# PART 2 — ACTIVATION cross-check (TINY GPU harvest). Reuse the leak-gated paired
# before/after build + harvest from the crosscoder run.
# ===========================================================================

@app.function(image=crosscoder_image, volumes=VOLUMES, gpu=["B200", "H200"], timeout=3 * 3600)
def run_activation(n_images_per_probe: int = 48) -> dict:
    """Harvest paired before(decoder-reset)/after(PG2) LM residuals at L5/L12/L20 on a
    SMALL multimodal probe set; compute PCA-subspace overlap (after vs before) vs a
    random-subspace floor. n_images_per_probe small → a few hundred tokens (~0 GPU)."""
    os.chdir("/repo")
    _set_jit_cache()
    import numpy as np
    import torch

    from infra.pg import w8_weight_activation as W8
    import infra.modal_pg_w4_crosscoder as CC

    device = "cuda"
    gpu = torch.cuda.get_device_name(0)
    print(f"[W8/act] gpu={gpu} torch={torch.__version__} n_images_per_probe={n_images_per_probe}")

    # Shrink the probe set to keep the harvest tiny (the crosscoder used 384/probe; we use
    # ~48 → still hundreds of image+text tokens, plenty for a 64-dim PCA subspace).
    CC.MM_PROBES = tuple({**dict(p), "n_images": n_images_per_probe} for p in CC.MM_PROBES)

    pg_after, pg_before, proc, paths, img_tok, swap_gate = _build_before_after(device)
    print(f"[W8/act] swap_gate={json.dumps(swap_gate, default=str)}")
    mm_batch = _build_mm_batch(proc, img_tok, device)
    print(f"[W8/act] mm batch ids={tuple(mm_batch['input_ids'].shape)} "
          f"n_image_tok={int(mm_batch['is_image'].sum())} n_text_keep={int(mm_batch['is_text_keep'].sum())}")

    results = {"gpu": gpu, "torch": torch.__version__,
               "config": {"act_layers": ACT_LAYERS, "overlap_k": ACT_OVERLAP_K,
                          "n_random_null": N_RANDOM_NULL, "seed": SEED,
                          "n_images_per_probe": n_images_per_probe},
               "calibration": {"crosscoder_emergent_frac": 0.0, "crosscoder_fvu_band": [0.02, 0.13],
                               "W1_LM_eff_rank": 1440.3},
               "swap_gate": swap_gate, "image_token_index": int(img_tok), "layers": {}}

    for L in ACT_LAYERS:
        acts_before, acts_after, is_img, held = _harvest_paired_layer(
            pg_after, pg_before, L, mm_batch, device)
        Nb, d = acts_before.shape
        b_np = acts_before.numpy(); a_np = acts_after.numpy(); img_np = is_img.numpy()
        # cap tokens for the PCA (covariance-eigh is fast, but bound memory + keep it tiny);
        # 15k ≫ d=2304 so the top-64 subspace is well-estimated. row-aligned subsample.
        if Nb > ACT_MAX_TOKENS:
            sub = np.random.default_rng(SEED).choice(Nb, ACT_MAX_TOKENS, replace=False)
            b_np, a_np, img_np = b_np[sub], a_np[sub], img_np[sub]
            Nb = ACT_MAX_TOKENS
        print(f"[W8/act][L{L}] paired N={Nb} d={d} img_frac={float(img_np.mean()):.3f} "
              f"(capped at {ACT_MAX_TOKENS})")

        # overall (image+text), and image-only / text-only splits.
        ov_all = W8.activation_subspace_overlap(b_np, a_np, k=ACT_OVERLAP_K,
                                                n_random=N_RANDOM_NULL, seed=SEED)
        splits = {"all": ov_all}
        for name, mask in (("image", img_np.astype(bool)), ("text", ~img_np.astype(bool))):
            if mask.sum() > ACT_OVERLAP_K * 2:               # need enough tokens for a k-PCA
                splits[name] = W8.activation_subspace_overlap(
                    b_np[mask], a_np[mask], k=min(ACT_OVERLAP_K, int(mask.sum()) // 2 - 1),
                    n_random=N_RANDOM_NULL, seed=SEED)

        # W3-style norm-ratio shift, before vs after (renders the gain-control as a number).
        norm_before = W8.activation_norm_stats(b_np, img_np)
        norm_after = W8.activation_norm_stats(a_np, img_np)

        results["layers"][str(L)] = {
            "n_paired_tokens": int(Nb), "d_model": int(d),
            "image_fraction": float(img_np.mean()),
            "subspace_overlap": splits,
            "norm_ratio_before": norm_before, "norm_ratio_after": norm_after,
        }
        print(f"[W8/act][L{L}] overlap_real(all)={ov_all['overlap_real']:.3f} "
              f"null={ov_all['overlap_null_random_mean']:.3f} "
              f"chance={ov_all['chance_floor_k_over_d']:.4f} "
              f"-> {ov_all['interpretation'][:48]}")
        del acts_before, acts_after
        torch.cuda.empty_cache()

    all_real = [results["layers"][str(L)]["subspace_overlap"]["all"]["overlap_real"] for L in ACT_LAYERS]
    all_null = [results["layers"][str(L)]["subspace_overlap"]["all"]["overlap_null_random_mean"] for L in ACT_LAYERS]
    all_chance = [results["layers"][str(L)]["subspace_overlap"]["all"]["chance_floor_k_over_d"] for L in ACT_LAYERS]
    results["headline"] = {
        "overlap_real_mean": float(np.mean(all_real)), "overlap_real_min": float(np.min(all_real)),
        "overlap_null_random_mean": float(np.mean(all_null)), "chance_floor_mean": float(np.mean(all_chance)),
        "verdict": (
            "AFTER spans the SAME activation subspace as BEFORE (re-weighting within the "
            "existing subspace; reconciles full-rank ΔW + crosscoder emergent=0)"
            if float(np.mean(all_real)) > max(float(np.mean(all_null)), float(np.mean(all_chance))) * 1.5
            else "AFTER moves into NEW activation directions (TENSION with crosscoder emergent=0)"),
    }
    print(f"\n[W8/act] HEADLINE overlap_real_mean={results['headline']['overlap_real_mean']:.3f} "
          f"null={results['headline']['overlap_null_random_mean']:.4f}")
    print(f"[W8/act] VERDICT: {results['headline']['verdict']}")

    from pathlib import Path
    out_dir = Path("/vol/results/w8_analysis"); out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "w8_activation.json").write_text(json.dumps(results, indent=2))
    vol_res.commit()
    print(f"[W8/act] written → {out_dir}/w8_activation.json")
    return results


# ===========================================================================
# Smoke — CPU weight shapes on ONE matrix + a tiny GPU paired harvest at L12.
# ===========================================================================

@app.function(image=crosscoder_image, volumes=VOLUMES, gpu=["B200", "H200"], timeout=3600)
def smoke_remote() -> dict:
    os.chdir("/repo")
    _set_jit_cache()
    import numpy as np
    import torch
    from transformers import AutoModelForCausalLM, PaliGemmaForConditionalGeneration

    from infra.pg.entities import ENTITIES, resolve_submodule_paths
    from infra.pg.contrast_a1 import L0_GEMMA_REPO
    from infra.pg import w8_weight_activation as W8
    import infra.modal_pg_w4_crosscoder as CC

    # 1) WEIGHT: one matrix ΔW spectrum + overlap (CPU math, weights from cache).
    pg = PaliGemmaForConditionalGeneration.from_pretrained(
        ENTITIES["PG"].repo_id, torch_dtype=torch.bfloat16, device_map="cpu",
        attn_implementation="sdpa")
    paths = resolve_submodule_paths(pg)
    lm_sd = {k: v.clone() for k, v in pg.get_submodule(paths["language_model"]).state_dict().items()}
    del pg
    g2 = AutoModelForCausalLM.from_pretrained(
        L0_GEMMA_REPO, revision=ENTITIES["L0"].revision, torch_dtype=torch.bfloat16,
        device_map="cpu", attn_implementation="eager")
    l0_sd = {k: v.clone() for k, v in g2.model.state_dict().items()}
    del g2
    key = "layers.12.self_attn.q_proj.weight"
    Wb = l0_sd[key].float().numpy(); Wa = lm_sd[key].float().numpy()
    spec = W8.delta_spectrum(Wb, Wa)
    ov = W8.delta_vs_base_subspace_overlap(Wb, Wa, k=64, n_random=4, seed=0)

    # 2) ACTIVATION: a TINY paired harvest at L12 (8 images/probe) + overlap.
    CC.MM_PROBES = tuple({**dict(p), "n_images": 8} for p in CC.MM_PROBES)
    device = "cuda"
    pg_after, pg_before, proc, paths2, img_tok, swap_gate = _build_before_after(device)
    mm = _build_mm_batch(proc, img_tok, device)
    ab, aa, is_img, held = _harvest_paired_layer(pg_after, pg_before, 12, mm, device)
    ov_act = W8.activation_subspace_overlap(
        ab.numpy(), aa.numpy(), k=min(32, ab.shape[0] // 2 - 1), n_random=4, seed=0)

    return {
        "weight_key": key, "weight_dW_PR": spec["participation_ratio"],
        "weight_dW_shape": spec["shape"], "weight_overlap_real": ov["overlap_real"],
        "weight_overlap_null": ov["overlap_null_random_dW_mean"],
        "weight_chance_floor": ov["chance_floor_k_over_out"],
        "act_paired_shape": list(ab.shape), "act_shapes_match": list(ab.shape) == list(aa.shape),
        "act_n_image_tokens": int(is_img.sum()),
        "act_overlap_real": ov_act["overlap_real"], "act_overlap_null": ov_act["overlap_null_random_mean"],
        "swap_gate": swap_gate,
    }


# ===========================================================================
# Local entrypoints.
# ===========================================================================

@app.local_entrypoint()
def smoke():
    print(json.dumps(smoke_remote.remote(), indent=2, default=str))


@app.local_entrypoint()
def weight():
    res = run_weight.remote()
    print(json.dumps({"headline": res["headline"], "by_matrix_type_overlap": res["by_matrix_type_overlap"]},
                     indent=2, default=str))


@app.local_entrypoint()
def activation(n_images_per_probe: int = 48):
    res = run_activation.remote(n_images_per_probe=n_images_per_probe)
    print(json.dumps({"headline": res["headline"],
                      "per_layer_overlap": {L: d["subspace_overlap"]["all"]["overlap_real"]
                                            for L, d in res["layers"].items()}},
                     indent=2, default=str))


@app.local_entrypoint()
def all(n_images_per_probe: int = 48):
    """Run both parts; write a combined manifest."""
    w = run_weight.remote()
    a = run_activation.remote(n_images_per_probe=n_images_per_probe)
    combined = {
        "weight_headline": w["headline"],
        "activation_headline": a["headline"],
        "reconciliation": {
            "question": "How does a full-rank ΔW (W1 eff-rank ~1440) produce NO new feature "
                        "directions (crosscoder emergent=0)?",
            "weight_answer_strict_overlap": w["headline"]["overlap_strict"]["verdict"],
            "weight_answer_energy_in_base_span": w["headline"]["energy_in_base_span"]["verdict"],
            "activation_answer": a["headline"]["verdict"],
        },
    }
    _persist_combined.remote(combined)
    print(json.dumps(combined, indent=2, default=str))


@app.function(image=research_image, volumes=VOLUMES, timeout=600, cpu=2.0)
def _persist_combined(combined: dict) -> str:
    os.chdir("/repo")
    from pathlib import Path
    p = Path("/vol/results/w8_analysis/w8_combined.json")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(combined, indent=2, default=str))
    vol_res.commit()
    return str(p)


# ===========================================================================
# Figures — CPU; render from the two landed W8 JSONs (no recompute).
# Lean matplotlib image (mirrors infra/modal_pg_w8_figs.py) — no torch needed.
# ===========================================================================

_figs_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("matplotlib==3.10.8", "numpy==2.4.3")
    .add_local_dir("infra", "/repo/infra")
)


@app.function(image=_figs_image, volumes=VOLUMES, timeout=900, cpu=4.0)
def render_figures() -> dict:
    os.chdir("/repo")
    vol_res.reload()                                   # pick up freshly-committed JSONs
    from infra.pg.w8_analysis_figures import build_all
    index = build_all("/vol/results")
    vol_res.commit()
    print(json.dumps({"n_figures": len(index["figures"]),
                      "figures": [f["stem"] for f in index["figures"]]}, indent=2))
    return index


@app.local_entrypoint()
def figures():
    """Render the W8-analysis figure suite from w8_weight.json + w8_activation.json."""
    idx = render_figures.remote()
    for f in idx["figures"]:
        print(f"{f['stem']:24s} [{f['tag']}]  {f['claim']}")
    print(f"\nfigures → /vol/results/w8_analysis/figures/ (n={len(idx['figures'])})")
