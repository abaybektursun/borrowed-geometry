"""W1 weight-space pipeline — controls only (spec §7 W1, gate G1).

Runs three controls on Modal (CPU; no GPU needed for state_dict math):

  N1  identity:      gemma-2-2b vs itself → ΔW must be exactly 0 for every tensor.
  N3  random-weight: fresh random-init Gemma 2 2B vs pretrained gemma-2-2b →
                     null ΔW scale + effective-rank distribution.
  P2  projector:     extract multi_modal_projector from PaliGemma2-3b-pt-224;
                     pipeline must report it as maximally/fully-trained change
                     (known-maximal reference — P2 positive control).

BLINDING WALL: this file does NOT load or diff the real tower ΔW
(L1 vs L0, V1 vs V0). That is deferred to post-GF unblinding per spec §6.

Design rules (CLAUDE.md + spec §5):
  * No try/except — fail loud with full trace.
  * CPU only for weights math — cheaper, sufficient.
  * Results written to /vol/results/w1_controls/ then vol.commit().
  * Fail loud asserts on N1 (||ΔW|| == 0 is non-negotiable).

Run:
    modal run -m infra.modal_pg_w1
"""
from __future__ import annotations

import json
import os

import modal

from infra.modal_pg import VOLUMES, hf_secret, research_image, vol_res

APP_NAME = "pg-w1-controls"
app = modal.App(APP_NAME, secrets=[hf_secret])

# ---------------------------------------------------------------------------
# Remote function — runs N1, N3, P2 on a single container (CPU-only).
# Keeping it one function reduces cold-start overhead; the three controls
# are sequential and each takes ~seconds on CPU with bfloat16→float32 diffs.
# ---------------------------------------------------------------------------

@app.function(
    image=research_image,
    volumes=VOLUMES,
    timeout=3600,
    cpu=8.0,
    # CPU is sufficient for state_dict math; no GPU allocation needed.
    # Uncomment if you prefer GPU for faster SVD on large matrices:
    # gpu=["B200", "H200"],
)
def run_w1_controls() -> dict:
    os.chdir("/repo")

    import torch
    from pathlib import Path
    from transformers import AutoModelForCausalLM, Gemma2Config, PaliGemmaForConditionalGeneration

    from infra.pg.entities import ENTITIES, resolve_submodule_paths
    from infra.pg.weight_diff import compute_weight_diff

    results: dict = {}

    # -----------------------------------------------------------------------
    # N1 — identity control: gemma-2-2b vs itself.
    # Must produce ||ΔW|| == 0 for every tensor.  assert_zero=True enforces it.
    # -----------------------------------------------------------------------
    print("[W1/N1] Loading gemma-2-2b for identity diff …")
    l0_repo = ENTITIES["L0"].repo_id
    model_l0 = AutoModelForCausalLM.from_pretrained(
        l0_repo,
        torch_dtype=torch.bfloat16,
        device_map="cpu",
        attn_implementation="sdpa",
    )
    sd_l0 = {k: v.clone() for k, v in model_l0.state_dict().items()}
    del model_l0  # free RAM

    # diff against itself — every delta must be 0
    n1_diff = compute_weight_diff(sd_l0, sd_l0, assert_zero=True)
    max_delta = max(r["norm_delta"] for r in n1_diff["per_tensor"])
    print(f"[W1/N1] max ||ΔW|| across all tensors = {max_delta:.6e}  (must be 0)")
    assert max_delta == 0.0, f"N1 FAIL: max ||ΔW|| = {max_delta}"

    results["N1_identity"] = {
        "description":  "gemma-2-2b vs itself (sanity floor — must be 0)",
        "max_delta":    max_delta,
        "n_tensors":    n1_diff["summary"]["n_tensors_total"],
        "pass":         True,  # assert above would have raised otherwise
    }
    print(f"[W1/N1] PASS — identity diff is exactly 0 across {results['N1_identity']['n_tensors']} tensors.")

    # -----------------------------------------------------------------------
    # N3 — random-weight null: fresh random-init Gemma 2 2B vs pretrained.
    # This calibrates "what ΔW scale / rank is meaningful."
    # -----------------------------------------------------------------------
    print("[W1/N3] Building random-init Gemma 2 2B from config …")
    config_l0 = model_l0.__class__ if False else None  # placeholder — load config below
    from transformers import AutoConfig
    cfg = AutoConfig.from_pretrained(l0_repo)

    # Instantiate fresh random weights (no pretrained load)
    # Using the exact same dtype as the pretrained model so magnitudes are comparable.
    from transformers import Gemma2ForCausalLM
    model_rand = Gemma2ForCausalLM(cfg)
    # Cast to bfloat16 to match pretrained dtype
    model_rand = model_rand.to(torch.bfloat16)
    sd_rand = {k: v.clone() for k, v in model_rand.state_dict().items()}
    del model_rand

    print("[W1/N3] Computing ΔW (pretrained vs random-init) …")
    n3_diff = compute_weight_diff(sd_l0, sd_rand, assert_zero=False)
    results["N3_random_null"] = {
        "description": "gemma-2-2b (pretrained) vs fresh random-init Gemma2ForCausalLM(config)",
        "summary":     n3_diff["summary"],
        "by_module_type": n3_diff["by_module_type"],
        "note": (
            "Calibrates the null ΔW scale+rank.  The real tower ΔW must exceed this "
            "to be meaningful (spec §4 N3, §1 H_null)."
        ),
    }
    print(
        f"[W1/N3] rel_frob mean={n3_diff['summary']['rel_frob_mean']:.4f} "
        f"max={n3_diff['summary']['rel_frob_max']:.4f} | "
        f"eff_rank mean={n3_diff['summary']['eff_rank_mean']:.1f} "
        f"max={n3_diff['summary']['eff_rank_max']:.1f}"
    )

    # -----------------------------------------------------------------------
    # P2 — projector positive control: PaliGemma2 multi_modal_projector.
    # Zero-init → trained = 100 % new by construction.  Pipeline must detect
    # it as maximally changed.
    # -----------------------------------------------------------------------
    print("[W1/P2] Loading PaliGemma2-3b-pt-224 …")
    pg_repo = ENTITIES["PG"].repo_id
    model_pg = PaliGemmaForConditionalGeneration.from_pretrained(
        pg_repo,
        torch_dtype=torch.bfloat16,
        device_map="cpu",
        attn_implementation="sdpa",
    )
    paths = resolve_submodule_paths(model_pg)
    proj_path = paths["multi_modal_projector"]

    # Extract the projector sub-state-dict
    prefix = proj_path + "."
    sd_proj = {
        k[len(prefix):]: v.clone()
        for k, v in model_pg.state_dict().items()
        if k.startswith(prefix)
    }
    del model_pg

    # Zero baseline (the "before" — projector was zero-init before training)
    sd_proj_zero = {k: torch.zeros_like(v) for k, v in sd_proj.items()}

    print("[W1/P2] Computing ΔW (trained projector vs zero-init) …")
    p2_diff = compute_weight_diff(sd_proj_zero, sd_proj, assert_zero=False)
    # P2 verdict: flag as "maximal" when every rel_frob == inf/large.
    # Since base is all zeros, rel_frob is absolute norm. We check non-zero.
    trained_norms = [r["norm_delta"] for r in p2_diff["per_tensor"]]
    all_nonzero = all(n > 0 for n in trained_norms)
    max_eff_rank = p2_diff["summary"]["eff_rank_max"]

    results["P2_projector"] = {
        "description": (
            f"PaliGemma2 multi_modal_projector ({proj_path}) "
            "vs zero-init — known-maximal reference"
        ),
        "summary":         p2_diff["summary"],
        "by_module_type":  p2_diff["by_module_type"],
        "all_weights_nonzero": all_nonzero,
        "max_eff_rank":    max_eff_rank,
        "flagged_maximal": all_nonzero,
        "note": (
            "Every projector weight is trained (zero→trained). Pipeline must "
            "flag all-nonzero with high effective rank = the maximal-change reference."
        ),
    }
    print(
        f"[W1/P2] all_nonzero={all_nonzero}  max_eff_rank={max_eff_rank:.1f}  "
        f"flagged_maximal={results['P2_projector']['flagged_maximal']}"
    )

    # -----------------------------------------------------------------------
    # Write results JSON + commit volume.
    # -----------------------------------------------------------------------
    out_dir = Path("/vol/results/w1_controls")
    out_dir.mkdir(parents=True, exist_ok=True)

    # Save full per-tensor details for N3 and P2 (large; skip for N1 which is trivial).
    (out_dir / "n3_full.json").write_text(json.dumps(n3_diff, indent=2))
    (out_dir / "p2_full.json").write_text(json.dumps(p2_diff, indent=2))

    summary_path = out_dir / "w1_controls_summary.json"
    summary_path.write_text(json.dumps(results, indent=2))

    vol_res.commit()
    print(f"[W1] Results written to {out_dir} and committed.")

    return results


# ---------------------------------------------------------------------------
# Local entrypoint.
# ---------------------------------------------------------------------------

@app.local_entrypoint()
def main():
    """Run W1 controls (N1 identity, N3 random-null, P2 projector) on Modal."""
    result = run_w1_controls.remote()
    print("\n" + "=" * 70)
    print("W1 CONTROLS SUMMARY")
    print("=" * 70)
    print(json.dumps(result, indent=2))
    print("=" * 70)
    print("\nStatement: real tower ΔW deferred to post-GF unblinding per spec §6.")
