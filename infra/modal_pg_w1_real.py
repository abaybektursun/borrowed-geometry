"""W1 — Real tower ΔW (post-GF unblinding) — spec §7 W1.

Computes the per-layer depth profile of:
  - LM:     L1 (PaliGemma2 language_model) vs L0 (base gemma-2-2b decoder)
  - Vision: V1 (PaliGemma2 vision_tower)  vs V0 (google/siglip-so400m-patch14-224)

Metrics per tensor: relative Frobenius norm + effective rank (SVD participation ratio).
Aggregated per decoder layer index and per matrix type (q/k/v/o/gate/up/down/norm).

Controls from the already-run W1 controls:
  N1 identity:   max|ΔW| = 0      (floor)
  N3 random-null: rel-Frob ~1.86  (null scale)
  P2 projector:  eff-rank 735     (maximal reference)

Real ΔW is calibrated against these; report fraction of N3 null scale.

Embed_tokens vocab mismatch handling (documented, not hidden):
  PG language_model embed_tokens: 257216 rows (extended multimodal vocab)
  base Gemma 2 2B (g2.model) embed_tokens: 256000 rows
  → diff ONLY the shared 256000 rows; document the extra 1216 PG-only rows explicitly.
  The norm is computed on the shared rows only; zero_base flag is False (base is nonzero).
  Missing rows (1216 PG-added tokens) are skipped with a dedicated "embed_tokens_pg_only"
  record in the output — not silently omitted.

Design rules (CLAUDE.md + spec §7):
  * No try/except — fail loud with full trace.
  * CPU only — state_dict math; no GPU needed.
  * Reuses compute_weight_diff verbatim for all matched-shape tensors.
  * Results written to /vol/results/w1_real_dw/ then vol.commit().

Run:
    modal run -m infra.modal_pg_w1_real
"""
from __future__ import annotations

import json
import os

import modal

from infra.modal_pg import VOLUMES, hf_secret, research_image, vol_res

APP_NAME = "pg-w1-real-dw"
app = modal.App(APP_NAME, secrets=[hf_secret])


# ---------------------------------------------------------------------------
# Helper: extract per-layer depth profile from per_tensor records.
# ---------------------------------------------------------------------------

def _depth_profile(per_tensor: list[dict], tower: str) -> dict:
    """Build per layer-index aggregated stats from per_tensor records.

    For the LM tower: layers 0..25 (Gemma2 has 26 decoder layers).
    For the vision tower: layers 0..26 (SigLIP-So400m has 27 ViT layers).

    Returns dict: layer_idx -> {rel_frob_mean, rel_frob_max, eff_rank_mean,
                                 n_tensors, matrix_types}.
    """
    from collections import defaultdict

    by_layer: dict[int, list] = defaultdict(list)
    for r in per_tensor:
        if r["layer_idx"] >= 0:
            by_layer[r["layer_idx"]].append(r)

    profile = {}
    for idx in sorted(by_layer.keys()):
        recs = by_layer[idx]
        rel_frobs = [r["rel_frob"] for r in recs]
        ranks = [r["eff_rank"] for r in recs if r["eff_rank"] is not None]
        mtypes = sorted({r["module_type"] for r in recs})
        n = len(recs)
        profile[idx] = {
            "n_tensors":     n,
            "rel_frob_mean": sum(rel_frobs) / n,
            "rel_frob_max":  max(rel_frobs),
            "eff_rank_mean": sum(ranks) / len(ranks) if ranks else None,
            "eff_rank_max":  max(ranks) if ranks else None,
            "matrix_types":  mtypes,
        }
    return profile


def _by_matrix_type(per_tensor: list[dict]) -> dict:
    """Fine-grained matrix-type bucketing: q/k/v/o/gate/up/down/norm/other.

    More specific than _classify_key's coarse attention/mlp buckets — used to
    answer "which matrix types changed most across layers."
    """
    import re

    def _fine_type(key: str) -> str:
        k = key.lower()
        if "q_proj" in k:        return "q_proj"
        if "k_proj" in k:        return "k_proj"
        if "v_proj" in k:        return "v_proj"
        if "o_proj" in k:        return "o_proj"
        if "gate_proj" in k:     return "gate_proj"
        if "up_proj" in k:       return "up_proj"
        if "down_proj" in k:     return "down_proj"
        if "embed_tokens" in k:  return "embed_tokens"
        if "lm_head" in k:       return "lm_head"
        if "norm" in k:          return "norm"
        return "other"

    from collections import defaultdict
    by_type: dict[str, list] = defaultdict(list)
    for r in per_tensor:
        by_type[_fine_type(r["key"])].append(r)

    result = {}
    for mtype, recs in sorted(by_type.items()):
        rel_frobs = [r["rel_frob"] for r in recs]
        ranks = [r["eff_rank"] for r in recs if r["eff_rank"] is not None]
        n = len(recs)
        result[mtype] = {
            "n_tensors":     n,
            "rel_frob_mean": sum(rel_frobs) / n,
            "rel_frob_max":  max(rel_frobs),
            "eff_rank_mean": sum(ranks) / len(ranks) if ranks else None,
            "eff_rank_max":  max(ranks) if ranks else None,
        }
    return result


def _lower_vs_upper_gradient(depth_profile: dict, split_layer: int) -> dict:
    """Compute mean rel_frob for lower layers (< split_layer) vs upper layers.

    W4/W5 claim: lower LM most rewritten. split_layer=13 splits Gemma2's 26 layers
    at the midpoint (lower: 0-12, upper: 13-25).
    """
    lower = [v for k, v in depth_profile.items() if k < split_layer]
    upper = [v for k, v in depth_profile.items() if k >= split_layer]

    def _mean_rf(recs):
        if not recs:
            return None
        return sum(r["rel_frob_mean"] for r in recs) / len(recs)

    return {
        "split_layer": split_layer,
        "lower_rel_frob_mean": _mean_rf(lower),
        "upper_rel_frob_mean": _mean_rf(upper),
        "n_lower_layers": len(lower),
        "n_upper_layers": len(upper),
        "gradient_direction": (
            "lower > upper (W4/W5 hypothesis SUPPORTED)"
            if (_mean_rf(lower) or 0) > (_mean_rf(upper) or 0)
            else "upper >= lower (W4/W5 hypothesis NOT supported)"
        ),
    }


# ---------------------------------------------------------------------------
# The single remote function — CPU-only, generous RAM for two full models.
# ---------------------------------------------------------------------------

@app.function(
    image=research_image,
    volumes=VOLUMES,
    timeout=5400,   # 90 min; SVD on 2D matrices can be slow on CPU for large layers
    cpu=16.0,
    memory=64000,   # 64 GB: two bfloat16 models (~5 GB each) + float32 diffs + SVDs
    # CPU is sufficient and cheap; no GPU requested per spec §7 W1 note.
)
def run_w1_real_dw() -> dict:
    os.chdir("/repo")

    import torch
    from pathlib import Path
    from transformers import AutoModelForCausalLM, PaliGemmaForConditionalGeneration, SiglipVisionModel

    from infra.pg.entities import ENTITIES, resolve_submodule_paths
    from infra.pg.contrast_a1 import V0_SIGLIP_REPO, L0_GEMMA_REPO
    from infra.pg.weight_diff import compute_weight_diff

    # N3 calibration numbers from the already-run W1 controls (w1_controls_summary.json).
    # These are hardcoded here solely for calibration reporting — they are the output of
    # a prior clean run, not new computation. See /vol/results/w1_controls/.
    N3_REL_FROB_MEAN = 1.86   # approximate; full value in w1_controls_summary.json
    N3_EFF_RANK_MEAN = 1618.0  # approximate
    P2_EFF_RANK_MAX  = 735.0   # projector maximal reference

    results: dict = {}

    # -----------------------------------------------------------------------
    # Load PaliGemma2 once; extract both towers.
    # -----------------------------------------------------------------------
    print("[W1/real] Loading PaliGemma2-3b-pt-224 …")
    pg = PaliGemmaForConditionalGeneration.from_pretrained(
        ENTITIES["PG"].repo_id,
        torch_dtype=torch.bfloat16,
        device_map="cpu",
        attn_implementation="sdpa",
    )
    paths = resolve_submodule_paths(pg)
    print(f"[W1/real] Submodule paths: {paths}")

    # Extract vision_tower and language_model state_dicts (CPU, bfloat16).
    pg_vt_sd   = {k: v.clone() for k, v in pg.get_submodule(paths["vision_tower"]).state_dict().items()}
    pg_lm_sd   = {k: v.clone() for k, v in pg.get_submodule(paths["language_model"]).state_dict().items()}
    del pg   # free ~5 GB

    # -----------------------------------------------------------------------
    # V0 — base SigLIP-So400m-patch14-224 (the vision "before").
    # -----------------------------------------------------------------------
    print("[W1/real] Loading SigLIP-So400m-patch14-224 (V0) …")
    siglip = SiglipVisionModel.from_pretrained(
        V0_SIGLIP_REPO, torch_dtype=torch.bfloat16, device_map="cpu",
    )
    v0_sd = {k: v.clone() for k, v in siglip.state_dict().items()}
    del siglip

    # -----------------------------------------------------------------------
    # L0 — base Gemma 2 2B decoder (the LM "before").
    # PG's language_model is the Gemma2Model decoder (g2.model), NOT g2 itself.
    # g2.model keys align with PG's language_model keys (verified in contrast_a1.py).
    # -----------------------------------------------------------------------
    print("[W1/real] Loading gemma-2-2b (L0) …")
    g2 = AutoModelForCausalLM.from_pretrained(
        L0_GEMMA_REPO,
        torch_dtype=torch.bfloat16,
        device_map="cpu",
        attn_implementation="sdpa",
    )
    l0_sd = {k: v.clone() for k, v in g2.model.state_dict().items()}
    del g2

    # -----------------------------------------------------------------------
    # VISION ΔW: V1 (pg_vt_sd) vs V0 (v0_sd).
    #
    # Key mismatch handling (documented explicitly):
    #   The standalone SiglipVisionModel includes a `head.*` module (multi-head
    #   attention pooling head for zero-shot classification) that PG2 stripped
    #   from its vision_tower — PG only uses the per-patch visual features, not
    #   the SigLIP classification head. These V0-only keys have no PG counterpart;
    #   ΔW is undefined for them (PG dropped the module, not zeroed it).
    #   Resolution: diff only the intersection (PG keys ∩ V0 keys); report
    #   V0-only keys as "vision_v0_only_stripped_by_pg" in the output.
    #   Fail loud if any PG-only vision keys exist (that would indicate PG
    #   added new keys the public SigLIP doesn't have — unexpected architecture).
    # -----------------------------------------------------------------------
    print("[W1/real] Computing vision ΔW (V1−V0) …")

    pg_vt_keys = set(pg_vt_sd)
    v0_keys    = set(v0_sd)
    pg_only_vt  = pg_vt_keys - v0_keys
    v0_only_vt  = v0_keys - pg_vt_keys

    # PG-only vision keys would be unexpected (new architecture additions) — fail loud.
    assert not pg_only_vt, (
        f"Unexpected vision keys in PG but not V0: {sorted(pg_only_vt)}. "
        f"Architecture regression — inspect before proceeding."
    )

    # V0-only keys (e.g. head.*) = SigLIP modules stripped by PG; expected, document.
    if v0_only_vt:
        print(
            f"[W1/real/vision] V0-only keys stripped by PG (head/classifier module, "
            f"not present in vision_tower): {sorted(v0_only_vt)}"
        )

    # Build matched state_dicts (intersection only).
    v0_sd_matched  = {k: v0_sd[k]   for k in pg_vt_keys}   # pg_vt_keys ⊆ v0_keys now verified
    pg_vt_matched  = pg_vt_sd  # all PG keys present in V0

    vision_diff = compute_weight_diff(v0_sd_matched, pg_vt_matched, assert_zero=False)
    vision_depth = _depth_profile(vision_diff["per_tensor"], tower="vision")
    vision_by_mtype = _by_matrix_type(vision_diff["per_tensor"])

    print(
        f"[W1/real/vision] rel_frob mean={vision_diff['summary']['rel_frob_mean']:.4f} "
        f"max={vision_diff['summary']['rel_frob_max']:.4f} | "
        f"eff_rank mean={vision_diff['summary']['eff_rank_mean']:.1f}"
    )

    results["vision"] = {
        "description": f"{V0_SIGLIP_REPO} (V0) vs PaliGemma2 vision_tower (V1)",
        "key_alignment_note": (
            f"Diffed {len(pg_vt_keys)} shared keys (all PG vision_tower keys). "
            f"V0-only keys skipped (stripped by PG): {sorted(v0_only_vt)} — "
            f"these are the SigLIP classification head (head.*), unused in PG."
        ),
        "n_keys_diffed": len(pg_vt_keys),
        "n_v0_only_skipped": len(v0_only_vt),
        "v0_only_keys": sorted(v0_only_vt),
        "summary":     vision_diff["summary"],
        "by_module_type": vision_diff["by_module_type"],
        "by_matrix_type_fine": vision_by_mtype,
        "depth_profile": vision_depth,
        "n3_calibration": {
            "n3_rel_frob_mean": N3_REL_FROB_MEAN,
            "real_as_fraction_of_n3": vision_diff["summary"]["rel_frob_mean"] / N3_REL_FROB_MEAN,
        },
    }

    # -----------------------------------------------------------------------
    # LM ΔW: L1 (pg_lm_sd) vs L0 (l0_sd).
    #
    # embed_tokens VOCAB MISMATCH — documented explicitly per spec:
    #   PG language_model embed_tokens: 257216 rows (extended multimodal vocab)
    #   base Gemma 2 2B (g2.model) embed_tokens: 256000 rows
    #
    # Resolution: diff only the shared 256000 rows; record the 1216 PG-only rows
    # as a separate "embed_tokens_pg_only" entry (these are multimodal token
    # embeddings that have NO base counterpart — ΔW is undefined for them, not 0).
    # The remaining 256000 shared rows ARE diffed normally.
    #
    # Fail loud if any other key has a shape mismatch (non-embed-tokens mismatch
    # would indicate an architecture regression → raise immediately).
    # -----------------------------------------------------------------------
    print("[W1/real] Computing LM ΔW (L1−L0) …")

    pg_lm_keys = set(pg_lm_sd)
    l0_keys    = set(l0_sd)

    # Keys only in PG (lm_head, extended vocab keys if present) — document.
    pg_only_keys = pg_lm_keys - l0_keys
    l0_only_keys = l0_keys - pg_lm_keys

    # lm_head is in g2.model? No — g2.model is the Gemma2Model (decoder); lm_head
    # lives at g2 level (Gemma2ForCausalLM). PG's language_model (Gemma2Model) also
    # has no lm_head. So keys should be identical except for embed_tokens shape.
    # If there are unexpected pg_only_keys (not embed_tokens), raise.
    unexpected_pg_only = [k for k in pg_only_keys if "embed_tokens" not in k]
    unexpected_l0_only = [k for k in l0_only_keys if "embed_tokens" not in k]
    if unexpected_pg_only or unexpected_l0_only:
        raise RuntimeError(
            f"LM key mismatch beyond embed_tokens: "
            f"pg_only={unexpected_pg_only}, l0_only={unexpected_l0_only}. "
            f"Check architecture alignment."
        )

    # Build matched state_dict pairs for compute_weight_diff.
    #
    # embed_tokens is handled SEPARATELY and excluded from compute_weight_diff:
    #   (a) It has a vocab mismatch (257216 vs 256000) → clipped to shared rows.
    #   (b) SVD of the clipped 256000×2304 matrix is prohibitively expensive on CPU.
    #       embed_tokens is a lookup table, not a projection — effective rank via
    #       SVD is less meaningful than for projection matrices. We compute only
    #       relative Frobenius norm for it (which captures how much the embeddings
    #       changed) and record eff_rank=None explicitly.
    # All other keys (decoder layers + norm) pass through compute_weight_diff normally.
    shared_keys    = pg_lm_keys & l0_keys
    pg_lm_matched  = {}
    l0_matched     = {}
    embed_mismatch_report: dict = {}
    embed_token_rel_frob: float | None = None

    for k in sorted(shared_keys):
        pg_w = pg_lm_sd[k]
        l0_w = l0_sd[k]
        if "embed_tokens" in k:
            # Handle embed_tokens separately: clipped rows, Frobenius only, no SVD.
            n_shared = min(pg_w.shape[0], l0_w.shape[0])
            n_pg_only = pg_w.shape[0] - n_shared
            pg_clip = pg_w[:n_shared].float()
            l0_clip = l0_w[:n_shared].float()
            delta_emb = pg_clip - l0_clip
            norm_delta_emb = delta_emb.norm(p="fro").item()
            norm_base_emb  = l0_clip.norm(p="fro").item()
            embed_token_rel_frob = norm_delta_emb / norm_base_emb if norm_base_emb > 0 else norm_delta_emb
            embed_mismatch_report = {
                "key": k,
                "pg_vocab_size":      pg_w.shape[0],
                "l0_vocab_size":      l0_w.shape[0],
                "shared_rows_diffed": n_shared,
                "pg_only_rows":       n_pg_only,
                "rel_frob_shared_rows": embed_token_rel_frob,
                "eff_rank":           None,
                "eff_rank_note": (
                    "SVD skipped for embed_tokens (256000×2304 matrix is prohibitively "
                    "expensive on CPU and eff_rank is less meaningful for a lookup table "
                    "than for projection matrices). Frobenius only."
                ),
                "note": (
                    f"ΔW computed on the {n_shared} shared rows. "
                    f"The {n_pg_only} PG-extended-vocab rows (multimodal tokens) have no base "
                    f"counterpart — ΔW is undefined for them, not 0. They are excluded."
                ),
            }
            print(
                f"[W1/real/lm] embed_tokens: PG={pg_w.shape[0]} L0={l0_w.shape[0]} "
                f"→ shared {n_shared} rows, rel_frob={embed_token_rel_frob:.4f}, "
                f"{n_pg_only} PG-only rows excluded. SVD skipped (too large for CPU)."
            )
            # Do NOT add to pg_lm_matched/l0_matched — handled above.
        elif pg_w.shape == l0_w.shape:
            pg_lm_matched[k] = pg_w
            l0_matched[k]    = l0_w
        else:
            raise RuntimeError(
                f"LM ΔW: shape mismatch on non-embed key {k!r}: "
                f"PG={list(pg_w.shape)} L0={list(l0_w.shape)}. Architecture regression?"
            )

    lm_diff = compute_weight_diff(l0_matched, pg_lm_matched, assert_zero=False)
    lm_depth = _depth_profile(lm_diff["per_tensor"], tower="lm")
    lm_by_mtype = _by_matrix_type(lm_diff["per_tensor"])

    # Gradient test: lower (0..12) vs upper (13..25) layers.
    gradient = _lower_vs_upper_gradient(lm_depth, split_layer=13)

    print(
        f"[W1/real/lm] rel_frob mean={lm_diff['summary']['rel_frob_mean']:.4f} "
        f"max={lm_diff['summary']['rel_frob_max']:.4f} | "
        f"eff_rank mean={lm_diff['summary']['eff_rank_mean']:.1f} "
        f"max={lm_diff['summary']['eff_rank_max']:.1f}"
    )
    print(
        f"[W1/real/lm] lower-vs-upper gradient: "
        f"lower_mean={gradient['lower_rel_frob_mean']:.4f} "
        f"upper_mean={gradient['upper_rel_frob_mean']:.4f} "
        f"→ {gradient['gradient_direction']}"
    )

    results["lm"] = {
        "description": f"{L0_GEMMA_REPO} decoder (L0, g2.model) vs PaliGemma2 language_model (L1)",
        "embed_tokens_mismatch": embed_mismatch_report,
        "summary":       lm_diff["summary"],
        "by_module_type": lm_diff["by_module_type"],
        "by_matrix_type_fine": lm_by_mtype,
        "depth_profile": lm_depth,
        "lower_vs_upper_gradient": gradient,
        "n3_calibration": {
            "n3_rel_frob_mean": N3_REL_FROB_MEAN,
            "real_as_fraction_of_n3": lm_diff["summary"]["rel_frob_mean"] / N3_REL_FROB_MEAN,
            "p2_eff_rank_max_reference": P2_EFF_RANK_MAX,
            "real_eff_rank_mean_vs_p2": (
                lm_diff["summary"]["eff_rank_mean"] / P2_EFF_RANK_MAX
                if lm_diff["summary"]["eff_rank_mean"] is not None else None
            ),
        },
    }

    # -----------------------------------------------------------------------
    # Summary calibration table (for quick human reading).
    # -----------------------------------------------------------------------
    results["calibration_table"] = {
        "N1_identity_rel_frob_max":  0.0,
        "N3_random_null_rel_frob_mean": N3_REL_FROB_MEAN,
        "P2_projector_eff_rank_max":  P2_EFF_RANK_MAX,
        "LM_real_rel_frob_mean":      lm_diff["summary"]["rel_frob_mean"],
        "LM_real_eff_rank_mean":      lm_diff["summary"]["eff_rank_mean"],
        "LM_as_fraction_of_N3":       lm_diff["summary"]["rel_frob_mean"] / N3_REL_FROB_MEAN,
        "Vision_real_rel_frob_mean":  vision_diff["summary"]["rel_frob_mean"],
        "Vision_real_eff_rank_mean":  vision_diff["summary"]["eff_rank_mean"],
        "Vision_as_fraction_of_N3":   vision_diff["summary"]["rel_frob_mean"] / N3_REL_FROB_MEAN,
    }

    # -----------------------------------------------------------------------
    # Write results + commit.
    # -----------------------------------------------------------------------
    out_dir = Path("/vol/results/w1_real_dw")
    out_dir.mkdir(parents=True, exist_ok=True)

    # Full per-tensor detail for both towers.
    (out_dir / "lm_full.json").write_text(json.dumps(lm_diff, indent=2))
    (out_dir / "vision_full.json").write_text(json.dumps(vision_diff, indent=2))

    # Summary (calibration table + depth profiles + by-matrix-type).
    summary_path = out_dir / "w1_real_dw_summary.json"
    summary_path.write_text(json.dumps(results, indent=2))

    vol_res.commit()
    print(f"[W1/real] Results written to {out_dir} and committed.")

    # Print the calibration table for the local log.
    print("\n" + "=" * 70)
    print("W1 REAL ΔW — CALIBRATION TABLE")
    print("=" * 70)
    for k, v in results["calibration_table"].items():
        val = f"{v:.4f}" if isinstance(v, float) else str(v)
        print(f"  {k:<45} {val}")
    print("=" * 70)
    print(f"Lower-vs-upper LM gradient: {gradient['gradient_direction']}")
    print("=" * 70)

    return results


# ---------------------------------------------------------------------------
# Local entrypoint.
# ---------------------------------------------------------------------------

@app.local_entrypoint()
def main():
    """Run W1 real tower ΔW (L1−L0 LM, V1−V0 vision) on Modal CPU container."""
    result = run_w1_real_dw.remote()
    print("\n" + "=" * 70)
    print("W1 REAL ΔW SUMMARY (returned to local)")
    print("=" * 70)
    # Print calibration table
    ct = result.get("calibration_table", {})
    for k, v in ct.items():
        val = f"{v:.4f}" if isinstance(v, float) else str(v)
        print(f"  {k:<45} {val}")
    print("=" * 70)
    # Print LM depth profile (layer-by-layer)
    print("\nLM DEPTH PROFILE (layer: rel_frob_mean / eff_rank_mean):")
    lm_depth = result.get("lm", {}).get("depth_profile", {})
    for idx in sorted(lm_depth.keys(), key=int):
        r = lm_depth[idx]
        rf = r["rel_frob_mean"]
        rk = r.get("eff_rank_mean")
        print(f"  L{int(idx):02d}  rel_frob={rf:.4f}  eff_rank={rk:.1f}" if rk else
              f"  L{int(idx):02d}  rel_frob={rf:.4f}  eff_rank=N/A")
    print("\nLM lower-vs-upper gradient:")
    g = result.get("lm", {}).get("lower_vs_upper_gradient", {})
    print(f"  lower mean={g.get('lower_rel_frob_mean', '?'):.4f}  "
          f"upper mean={g.get('upper_rel_frob_mean', '?'):.4f}  "
          f"→ {g.get('gradient_direction', '?')}")
    print("\nVision DEPTH PROFILE (layer: rel_frob_mean):")
    v_depth = result.get("vision", {}).get("depth_profile", {})
    for idx in sorted(v_depth.keys(), key=int):
        r = v_depth[idx]
        rf = r["rel_frob_mean"]
        rk = r.get("eff_rank_mean")
        print(f"  L{int(idx):02d}  rel_frob={rf:.4f}  eff_rank={rk:.1f}" if rk else
              f"  L{int(idx):02d}  rel_frob={rf:.4f}  eff_rank=N/A")
    print("=" * 70)
    print(f"\nResults at: /vol/results/w1_real_dw/ on volume pg-results")
