# GPU policy: B200 first (newest = most price-efficient per project rule),
# H200 fallback. Never H100/A100/L40S.
"""P1 positive control on Modal (spec §0.1 step 2 / gate G0).

Reproduce the advertised PaliGemma 2 AI2D number (74.7, 3B @ 224, mix) to prove
the eval harness is sound. Fail to reproduce → HALT (harness broken), per spec.

Thin Modal wrapper; the eval logic lives in infra/pg/eval_p1.py (importable,
testable). Builds ONLY on the validated foundation (infra/modal_pg.py); does not
edit it.

Run:
    modal run -m infra.modal_pg_p1::p1                 # default N=500
    modal run -m infra.modal_pg_p1::p1 --n-items 800   # more items

Design rules (CLAUDE.md): NO try/except hiding; latest-stable; most-powerful GPU.
"""
from __future__ import annotations

import json
import os

import modal

from infra.modal_pg import VOLUMES, _set_jit_cache, hf_secret, research_image, vol_res

APP_NAME = "pg-p1-positive-control"
app = modal.App(APP_NAME, secrets=[hf_secret])


@app.function(image=research_image, volumes=VOLUMES, timeout=1800, cpu=4.0)
def probe_ai2d() -> dict:
    """Introspect the AI2D dataset schema (CPU only) — verify field names/dtypes
    before scoring (engineering principle: introspect, don't assume)."""
    os.chdir("/repo")
    from datasets import load_dataset

    from infra.pg.eval_p1 import AI2D_DATASET, AI2D_SPLIT

    ds = load_dataset(AI2D_DATASET, split=AI2D_SPLIT)
    row = ds[0]
    info = {
        "features": {k: str(v) for k, v in ds.features.items()},
        "answer_value": row["answer"],
        "answer_pytype": type(row["answer"]).__name__,
        "options_value": row["options"],
        "options_pytype": type(row["options"]).__name__,
        "n_options": len(row["options"]),
        "question": row["question"],
    }
    print(json.dumps(info, indent=2))
    return info


@app.function(
    image=research_image,
    volumes=VOLUMES,
    gpu=["B200", "H200"],   # newest first, per project rule
    timeout=2 * 3600,
)
def run_p1(n_items: int = 500, seed: int = 0, batch_size: int = 16) -> dict:
    """Run the AI2D positive control on a B200/H200 and persist the result JSON."""
    os.chdir("/repo")
    _set_jit_cache()  # per-arch inductor cache (avoid B200↔H200 recompile)

    from pathlib import Path

    from infra.pg.eval_p1 import run_ai2d_eval

    result = run_ai2d_eval(n_items=n_items, seed=seed, batch_size=batch_size)

    # Verdict is rendered by the local entrypoint; record the raw measurement here.
    out_dir = Path("/vol/results/p1")
    out_dir.mkdir(parents=True, exist_ok=True)
    # Distinct filename per (N, seed) so parallel/repeat runs never clobber.
    out_path = out_dir / f"p1_ai2d_n{n_items}_s{seed}.json"
    out_path.write_text(json.dumps(result, indent=2))
    vol_res.commit()
    print(f"[P1] result written to {out_path} and committed")

    return result


@app.local_entrypoint()
def probe():
    """Print the AI2D dataset schema (field names + dtypes)."""
    print(json.dumps(probe_ai2d.remote(), indent=2))


@app.local_entrypoint()
def p1(n_items: int = 500, seed: int = 0, batch_size: int = 16):
    """Run P1 on Modal and render the PASS/HALT verdict against the published 74.7."""
    result = run_p1.remote(n_items=n_items, seed=seed, batch_size=batch_size)

    measured = result["acc_exact_pct"]
    published = result["published"]
    delta = measured - published

    # Tolerance (set BEFORE seeing the number; reasoning in the report):
    #   ±3.0 acc points. Sources of legitimate slack at N≈500:
    #     - subsampling noise: binomial SE at acc≈0.75, N=500 ≈ 1.9 pts (so a
    #       95% band is ≈ ±3.8 pts vs the full-3088 number) — ±3.0 covers ~1.5 SE;
    #     - bf16 vs the paper's eval dtype; HF-port vs JAX big_vision decode;
    #     - exact==string scoring is strict (can only LOSE points vs official,
    #       never inflate) → a near-miss low is expected, not alarming.
    #   A harness that is actually BROKEN (wrong prompt, wrong image tokens,
    #   wrong parse) misses by >>3 pts (typically tens), so ±3.0 cleanly
    #   separates "reproduced" from "broken".
    tolerance = 3.0
    passed = abs(delta) <= tolerance

    print("\n" + "=" * 72)
    print("P1 POSITIVE CONTROL — AI2D (google/paligemma2-3b-mix-224)")
    print("=" * 72)
    print(f"  published (model card 224-3B) : {published:.1f}")
    print(f"  measured  acc_exact           : {measured:.2f}  (N={result['n_items']})")
    print(f"  measured  acc_norm (diag)     : {result['acc_norm_pct']:.2f}")
    print(f"  delta (measured - published)  : {delta:+.2f}")
    print(f"  tolerance                     : ±{tolerance:.1f}")
    print(f"  VERDICT                       : {'PASS — harness reproduces the published number' if passed else 'HALT — harness cannot reproduce; investigate before any downstream work'}")
    print("=" * 72)
    print(json.dumps({k: v for k, v in result.items() if k != "sample_records"}, indent=2))
    if not passed:
        print("\n[P1] HALT: measured number is outside tolerance of the published value.")
        print("[P1] Per spec §8 G0, the harness is invalid until this is resolved.")
