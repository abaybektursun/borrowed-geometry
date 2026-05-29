# GPU policy: B200 first (newest = most price-efficient per project rule),
# H200 fallback. Never H100/A100/L40S.
"""A1 transfer recipe + transfer-seed null pilot on Modal (spec §2.1, §2.4 step 2).

Builds ONLY on the validated foundation (infra/modal_pg.py) — does NOT edit it.
Extends `research_image` with peft (the one new dependency the A1 build needs;
deferred from the foundation per the engineering plan §2 / §8).

BLINDING (spec §6): this app runs ONLY the CEILING config (PG vision + PG LM)
across ≥5 seeds. That is the transfer-seed null — it measures training-stochasticity
noise (σ_seed), NOT the before→after answer. PRIMARY-A, PRIMARY-B and FLOOR are the
blinded contrast and are never instantiated here.

peft: 0.19.1 (latest stable on PyPI 2026-05-26; transformers v5 requires peft>=0.18.0).
  Source: https://pypi.org/project/peft/  and  https://github.com/huggingface/peft/releases
  Verified in-image against transformers 5.x by the `verify` entrypoint below.

Run:
    modal run -m infra.modal_pg_a1::probe                 # introspect VQAv2 schema
    modal run -m infra.modal_pg_a1::verify                # peft attaches to PG LM + connector trainable
    modal run -m infra.modal_pg_a1::smoke                 # 1 seed, tiny budget (sanity)
    modal run -m infra.modal_pg_a1::pilot                 # CEILING × 5 seeds → σ_seed
    modal run -m infra.modal_pg_a1::pilot --seeds 0,1,2,3,4,5,6

Design rules (CLAUDE.md): NO try/except hiding; latest-stable; most-powerful GPU;
distinct output subdir per seed (last-write-wins gotcha).
"""
from __future__ import annotations

import json
import os

import modal

from infra.image_base import vla_image_base
from infra.modal_pg import HF_ENV, VOLUMES, _set_jit_cache, hf_secret, vol_res

APP_NAME = "pg-a1-transfer"

# Our image = the SAME stack as infra.modal_pg.research_image + peft (the one new
# A1 dependency, deferred from the foundation per engineering plan §2/§8). We do
# NOT edit infra/modal_pg.py. research_image ends with add_local_dir("infra"),
# and Modal forbids any build step after add_local_* — so we cannot pip-install
# onto it. Instead we rebuild from the shared base, fold peft into the pip layer
# (kept in sync with research_image's set), and mount infra LAST (cache discipline:
# editing harness code never reinstalls torch).
#
# peft 0.19.1 — latest stable on PyPI 2026-05-26 (transformers v5 requires >=0.18.0).
#   Source: https://pypi.org/project/peft/  +  https://github.com/huggingface/peft/releases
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

# Per-seed GPU budget. VQAv2 transfer at 300 steps + 1k eval on a 3B model is
# minutes on a B200; 1h timeout is generous headroom incl. cold-start + download.
_GPU = ["B200", "H200"]
_TIMEOUT = 3600


# ---------------------------------------------------------------------------
# probe — introspect the VQAv2 dataset (CPU). Introspect, don't assume (§3).
# ---------------------------------------------------------------------------

@app.function(image=a1_image, volumes=VOLUMES, timeout=1800, cpu=4.0)
def probe_vqa() -> dict:
    """Inspect parquet-native VQA candidates → report splits + first-row schema.

    `datasets` 4.x dropped loading-script datasets (HuggingFaceM4/VQAv2 ships a
    VQAv2.py script → unsupported). We enumerate parquet-native VQAv2 mirrors and
    report which have train+eval and their field layout, so the recipe binds to a
    real schema (introspect, don't assume; spec §3)."""
    os.chdir("/repo")
    from huggingface_hub import HfApi

    candidates = [
        "lmms-lab/VQAv2",
        "merve/vqav2-small",       # small parquet VQAv2 used in HF PaliGemma tutorials
        "HuggingFaceM4/VQAv2",     # legacy script — expected to be flagged unusable
    ]
    import re
    from collections import Counter
    api = HfApi()
    report = {}
    for repo in candidates:
        info = api.dataset_info(repo)
        files = [s.rfilename for s in info.siblings]
        has_script = any(f.endswith(".py") for f in files)
        parquet = [f for f in files if f.endswith(".parquet")]
        # distinct split prefixes from data/<split>-NNNNN-of-*.parquet
        prefixes = Counter()
        for f in parquet:
            m = re.search(r"data/([a-zA-Z0-9_]+?)-\d+-of-\d+\.parquet", f)
            if m:
                prefixes[m.group(1)] += 1
        report[repo] = {
            "has_loading_script": has_script,
            "n_parquet_files": len(parquet),
            "split_prefixes": dict(prefixes),
        }
    # Lock the schema + confirm the TRAIN load path. The registered config of
    # lmms-lab/VQAv2 exposes only validation/testdev/test even though train-*.parquet
    # shards exist → load train explicitly via data_files (the files the listing
    # above confirmed). Read one row from each of train + validation.
    from datasets import load_dataset

    def _schema(row):
        return {
            "feature_keys": sorted(row.keys()),
            "question": row.get("question"),
            "multiple_choice_answer": row.get("multiple_choice_answer"),
            "answers_type": type(row.get("answers")).__name__,
            "answers_sample": (row.get("answers")[:5] if isinstance(row.get("answers"), list)
                               else row.get("answers")),
            "image_type": type(row.get("image")).__name__,
        }

    val = load_dataset("lmms-lab/VQAv2", split="validation", streaming=True)
    report["val_row_schema"] = _schema(next(iter(val)))

    # Exercise the EXACT non-streaming subset load the recipe uses (2 shards +
    # verification_mode), to confirm it materializes without ExpectedMoreSplitsError.
    train_shards = [f"data/train-{i:05d}-of-00136.parquet" for i in range(2)]
    train = load_dataset(
        "lmms-lab/VQAv2",
        data_files={"train": train_shards},
        split="train",
        verification_mode="no_checks",
    )
    report["train_subset_load"] = {
        "n_shards": len(train_shards),
        "n_rows": len(train),
        "row_schema": _schema(train[0]),
    }
    report["train_load_ok"] = True
    print(json.dumps(report, indent=2, default=str))
    return report


# ---------------------------------------------------------------------------
# verify — peft attaches to the PG LM + connector trainable (GPU; the §3 hard-rule
# verification: "Verify peft can wrap model.language_model ... connector trainable").
# ---------------------------------------------------------------------------

@app.function(image=a1_image, volumes=VOLUMES, gpu=_GPU, timeout=_TIMEOUT)
def verify_peft() -> dict:
    os.chdir("/repo")
    _set_jit_cache()
    import peft
    import transformers

    from infra.pg.transfer_a1 import build_ceiling_model

    model, _proc, report = build_ceiling_model(seed=0)
    # Confirm LoRA landed on the language model and the connector is trainable.
    lora_on_lm = any("lora_" in n and "language_model" in n and p.requires_grad
                     for n, p in model.named_parameters())
    conn_trainable = any("multi_modal_projector" in n and p.requires_grad
                         for n, p in model.named_parameters())
    vision_frozen = all((not p.requires_grad)
                        for n, p in model.named_parameters() if "vision_tower" in n)
    # Diagnostic: any trainable param OUTSIDE {language_model, multi_modal_projector}
    # is a recipe leak (e.g. LoRA matching vision_tower q_proj by leaf name).
    leaked = sorted({n for n, p in model.named_parameters()
                     if p.requires_grad
                     and "language_model" not in n
                     and "multi_modal_projector" not in n})
    if leaked:
        print(f"[verify] LEAK — trainable params outside LM+connector: {leaked[:8]} "
              f"(+{max(0, len(leaked)-8)} more)")
    out = {
        "peft_version": peft.__version__,
        "transformers_version": transformers.__version__,
        "lora_on_language_model": lora_on_lm,
        "connector_trainable": conn_trainable,
        "vision_tower_frozen": vision_frozen,
        **report,
    }
    out.pop("submodule_paths", None)  # keep print compact; paths echoed below
    print(json.dumps(out, indent=2))
    assert lora_on_lm, "peft LoRA did not attach to language_model."
    assert conn_trainable, "connector (multi_modal_projector) not trainable."
    assert vision_frozen, "vision_tower must stay frozen in this recipe."
    return out


# ---------------------------------------------------------------------------
# Per-seed CEILING transfer + eval (GPU). One container per seed → fan out.
# ---------------------------------------------------------------------------

@app.function(image=a1_image, volumes=VOLUMES, gpu=_GPU, timeout=_TIMEOUT)
def transfer_seed(seed: int, recipe_override: dict | None = None) -> dict:
    os.chdir("/repo")
    _set_jit_cache()
    from pathlib import Path

    from infra.pg.transfer_a1 import run_transfer_ceiling

    result = run_transfer_ceiling(seed=seed, recipe=recipe_override)

    # Distinct subdir per seed (last-write-wins gotcha — engineering plan §3).
    out_dir = Path("/vol/results/a1_pilot/per_seed")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"ceiling_s{seed}.json").write_text(json.dumps(result, indent=2))
    vol_res.commit()
    print(f"[A1] seed {seed} → score={result['score_pct']}% written + committed")
    return result


# ---------------------------------------------------------------------------
# Entrypoints.
# ---------------------------------------------------------------------------

@app.local_entrypoint()
def probe():
    """Introspect the VQAv2 dataset schema (splits, field names)."""
    print(json.dumps(probe_vqa.remote(), indent=2, default=str))


@app.local_entrypoint()
def verify():
    """Verify peft wraps the PG language model + the connector is trainable."""
    print(json.dumps(verify_peft.remote(), indent=2))


@app.local_entrypoint()
def smoke():
    """One CEILING seed at a tiny budget — end-to-end sanity before the fan-out."""
    override = {"max_steps": 20, "n_train": 256, "n_eval": 128}
    r = transfer_seed.remote(seed=0, recipe_override=override)
    print(json.dumps({k: v for k, v in r.items() if k != "sample_predictions"}, indent=2))


def _aggregate(results: list[dict], seeds: list[int]) -> dict:
    """σ_seed = std of the eval metric across the CEILING seeds (+ mean)."""
    import numpy as np
    scores = [r["score"] for r in results]
    arr = np.array(scores, dtype=float)
    agg = {
        "config": "CEILING",
        "task": results[0]["task"],
        "metric": results[0]["metric"],
        "seeds": seeds,
        "n_seeds": len(seeds),
        "per_seed_score": {str(r["seed"]): r["score"] for r in results},
        "per_seed_score_pct": {str(r["seed"]): r["score_pct"] for r in results},
        "mean": float(arr.mean()),
        "mean_pct": round(100.0 * float(arr.mean()), 3),
        # σ_seed: sample std (ddof=1) — the transfer-seed noise floor (spec §2.1/§4 N2b).
        "sigma_seed": float(arr.std(ddof=1)),
        "sigma_seed_pct": round(100.0 * float(arr.std(ddof=1)), 3),
        "population_std_ddof0": float(arr.std(ddof=0)),
        "min": float(arr.min()),
        "max": float(arr.max()),
        "blinding_note": "ONLY CEILING ran. PRIMARY-A/B and FLOOR NOT run (spec §6).",
    }
    return agg


@app.local_entrypoint()
def pilot(seeds: str = "0,1,2,3,4"):
    """Transfer-seed null: CEILING × ≥5 seeds in PARALLEL → σ_seed.

    Fans the seeds out with .map() (one B200/H200 container each), aggregates the
    eval scores, computes σ_seed = std across seeds, writes the aggregate, commits.
    """
    seed_list = [int(s) for s in seeds.split(",") if s.strip() != ""]
    assert len(seed_list) >= 5, f"transfer-seed null needs ≥5 seeds (spec §4 N2b); got {seed_list}"
    print(f"[A1] fanning out CEILING × {len(seed_list)} seeds in parallel: {seed_list}")

    # .map preserves input order; each seed runs in its own container concurrently.
    results = list(transfer_seed.map(seed_list))

    agg = _aggregate(results, seed_list)

    # Persist the aggregate from a CPU container so it lands on the volume
    # alongside the per-seed files (local entrypoint can't write the volume).
    write_aggregate.remote(agg)

    print("\n" + "=" * 72)
    print("A1 TRANSFER-SEED NULL — CEILING (PaliGemma2-3b-pt-224), VQAv2 soft-acc")
    print("=" * 72)
    for s in seed_list:
        print(f"  seed {s:>3}: {agg['per_seed_score_pct'][str(s)]:.2f}%")
    print(f"  mean      : {agg['mean_pct']:.3f}%")
    print(f"  σ_seed    : {agg['sigma_seed_pct']:.3f} pts  (sample std, ddof=1)")
    print(f"  range     : [{100*agg['min']:.2f}, {100*agg['max']:.2f}] %")
    print("=" * 72)
    print("BLINDING: ONLY CEILING ran. PRIMARY-A/B + FLOOR NOT run (spec §6).")
    print(json.dumps(agg, indent=2))


@app.function(image=a1_image, volumes=VOLUMES, timeout=600, cpu=2.0)
def write_aggregate(agg: dict) -> str:
    os.chdir("/repo")
    from pathlib import Path
    out = Path("/vol/results/a1_pilot/sigma_seed.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(agg, indent=2))
    vol_res.commit()
    print(f"[A1] aggregate written to {out} and committed")
    return str(out)
