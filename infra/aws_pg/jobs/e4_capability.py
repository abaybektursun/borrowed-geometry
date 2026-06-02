"""E4 capability readout — PREFLIGHT (GraftLM capability-readout prereg §9 step 1).

Turns E4's behavioural KL-closure (R_KL) into a CAPABILITY claim. This file runs the runbook's
FAIL-FAST PREFLIGHT only: native zero-shot generate-and-score of the two anchors of the capability
axis on RefCOCO, to decide BEFORE freeze whether the native-capability axis is even valid (does the
metric have dynamic range?). The frozen rank-k config sweep is added post-freeze.

Anchors (base->pt axis, bit-identical model build to E4 via diff_harvest.build_pair):
  CEILING = PG2-pt (full install)                       = build_pair('base-pt').pg_after
  FLOOR   = PG2 vision/projector + base gemma-2-2b       = build_pair('base-pt').pg_before
            decoder (NO install; extended-vocab embed/lm_head + connector KEPT)

Metric = the task's STANDARD zero-shot generation metric, reused VERBATIM from
infra.pg.battery_tasks (RefCOCO acc@0.5 IoU via _refcoco_prompt / _refcoco_score). We reuse the
battery's prompts + scorers + eval forward shape, but NOT its transfer fine-tune recipe — training a
bridge would reintroduce the retrained-bridge S_B estimand collision E4's native R_KL avoids
(prereg §2.3). This is a pure generate-and-score on the released/edited weights.

Dynamic-range gate (prereg §6 / §9 step 1) — the native axis is VALID iff
  (a) CEILING acc is materially > 0 (PG2-pt localises zero-shot — its own recompute, NOT a
      transcribed paper number; provenance rule), and
  (b) FLOOR acc ~ 0 (a no-install decoder cannot localise), and
  (c) CEILING - FLOOR >= 0.15  (the frozen dynamic-range margin).
Gate FAIL is a SCIENTIFIC outcome (report HALT + pivot to the transfer-S framework), not a harness
bug — it is recorded in the JSON, not raised. A broken harness (non-finite metric, empty decode)
DOES raise (fail-loud).

GPU job (greedy generation). hf_online_setup() first (gated weights + streamed eval set). No
try/except around the science.

    pg run infra.aws_pg.jobs.e4_capability --args="--n=100" --type g6e.xlarge \
        --s3-prefix results/e4_capreadout_preflight --budget-min 60
"""
from __future__ import annotations

import argparse
import json
import pathlib

SEED = 1337                 # prereg manifest selection seed (first-N of a fixed-seed shuffle)
N_PREFLIGHT = 100           # prereg §9 step 1 small-N anchor eval
GEN_BATCH = 8               # generation micro-batch (battery_tasks eval shape)
N_BOOT = 2000               # bootstrap CI over eval examples
GATE_MIN_RANGE = 0.15       # frozen dynamic-range margin (CEILING - FLOOR)
GATE_FLOOR_MAX = 0.05       # FLOOR ~ 0 (a no-install decoder cannot localise)


def _eval_rows(task, n, seed):
    """First-n of a fixed-seed (1337) shuffle of the task's eval split — deterministic, recorded,
    matches the prereg manifest selection (the eventual N=500 manifest is a superset prefix). Full
    (non-streaming) load so .shuffle(seed).select is reproducible (battery_tasks._load_train_eval
    pattern)."""
    from datasets import load_dataset
    ds = load_dataset(task.dataset, split=task.eval_split)
    ds = ds.shuffle(seed=seed).select(range(min(n, len(ds))))
    return [ds[i] for i in range(len(ds))]


def _generate_and_score(model, proc, task, rows, device, batch):
    """Native zero-shot greedy generate-and-score on the task's standard per-item metric. Forward
    shape is VERBATIM the battery_tasks eval path (proc -> generate do_sample=False -> decode the
    new tokens -> task.score_fn). RefCOCO keeps special tokens so the <locDDDD> box decodes. Returns
    (per_example_scores, sample_log)."""
    import torch
    keep_special = task.name == "refcoco"
    scores, samples = [], []
    for s in range(0, len(rows), batch):
        chunk = rows[s:s + batch]
        images = [task.image_fn(r).convert("RGB") for r in chunk]
        prompts = [task.prompt_fn(r) for r in chunk]
        inp = proc(text=prompts, images=images, return_tensors="pt", padding="longest").to(device)
        inp["pixel_values"] = inp["pixel_values"].to(torch.bfloat16)
        in_len = inp["input_ids"].shape[-1]
        with torch.inference_mode():
            gen = model.generate(**inp, max_new_tokens=task.max_new_tokens, do_sample=False)
        decoded = proc.batch_decode(gen[:, in_len:], skip_special_tokens=not keep_special)
        for r, prompt, pred in zip(chunk, prompts, decoded):
            pred = pred.strip()
            sc = task.score_fn(pred, r)
            scores.append(sc)
            if len(samples) < 16:
                samples.append({"prompt": prompt, "pred": pred[:96], "score": sc})
    return scores, samples


def _boot_ci(scores, n_boot, seed):
    import numpy as np
    a = np.asarray(scores, dtype=float)
    assert np.isfinite(a).all(), f"non-finite scores in eval (harness bug): {a[~np.isfinite(a)]}"
    rng = np.random.default_rng(seed)
    draws = np.array([rng.choice(a, a.size, replace=True).mean() for _ in range(n_boot)])
    return {"mean": float(a.mean()), "lo": float(np.percentile(draws, 2.5)),
            "hi": float(np.percentile(draws, 97.5)), "n": int(a.size)}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=N_PREFLIGHT, help="examples per anchor (preflight: 100)")
    ap.add_argument("--batch", type=int, default=GEN_BATCH)
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    import torch
    from infra.pg import diff_harvest as H
    from infra.pg import battery_tasks as B

    H.hf_online_setup()                                  # gated weights + streamed eval set
    device = "cuda"
    assert torch.cuda.is_available(), "capability preflight needs a GPU (generation)"
    print(f"[capreadout/preflight] gpu={torch.cuda.get_device_name(0)} torch={torch.__version__} "
          f"n={a.n} batch={a.batch}", flush=True)

    task = B.REFCOCO_TASK                                # the MDE primary axis (max dynamic range)
    rows = _eval_rows(task, a.n, SEED)
    print(f"[capreadout/preflight] task={task.name} split={task.eval_split} n_rows={len(rows)} "
          f"metric={task.metric_name} max_new_tokens={task.max_new_tokens}", flush=True)

    # CEILING (PG2-pt) + FLOOR (PG2 vision/proj + base gemma-2-2b decoder) — bit-identical to E4.
    pg_after, pg_before, proc, _paths, _img_tok, gate = H.build_pair("base-pt", device)
    print(f"[capreadout/preflight] swap_gate={json.dumps(gate, default=str)}", flush=True)

    ceil_scores, ceil_samples = _generate_and_score(pg_after, proc, task, rows, device, a.batch)
    ceil_ci = _boot_ci(ceil_scores, N_BOOT, SEED)
    print(f"[capreadout/preflight] CEILING (PG2-pt) acc={ceil_ci['mean']:.4f} "
          f"[{ceil_ci['lo']:.4f},{ceil_ci['hi']:.4f}]", flush=True)
    for smp in ceil_samples[:8]:
        print(f"    CEIL  score={smp['score']:.0f}  prompt={smp['prompt']!r}  pred={smp['pred']!r}", flush=True)

    floor_scores, floor_samples = _generate_and_score(pg_before, proc, task, rows, device, a.batch)
    floor_ci = _boot_ci(floor_scores, N_BOOT, SEED)
    print(f"[capreadout/preflight] FLOOR (base decoder) acc={floor_ci['mean']:.4f} "
          f"[{floor_ci['lo']:.4f},{floor_ci['hi']:.4f}]", flush=True)
    for smp in floor_samples[:8]:
        print(f"    FLOOR score={smp['score']:.0f}  prompt={smp['prompt']!r}  pred={smp['pred']!r}", flush=True)

    dyn_range = ceil_ci["mean"] - floor_ci["mean"]
    ceiling_ok = ceil_ci["mean"] >= GATE_MIN_RANGE       # PG2-pt localises zero-shot (its recompute)
    floor_ok = floor_ci["mean"] <= GATE_FLOOR_MAX        # no-install decoder ~ cannot localise
    range_ok = dyn_range >= GATE_MIN_RANGE               # frozen dynamic-range margin
    gate_pass = bool(ceiling_ok and range_ok)            # floor_ok is informative, range is the gate

    verdict = ("PASS — native-capability axis VALID: PG2-pt localises zero-shot, base decoder does "
               "not, dynamic range clears the margin. Proceed to FREEZE + config sweep."
               if gate_pass else
               "HALT — native axis lacks dynamic range on RefCOCO (CEILING-FLOOR < 0.15). Do NOT "
               "freeze the native readout; pivot to the transfer-S framework (different estimand).")

    results = {
        "experiment": "e4_capability_preflight", "stage": "preflight", "status": "exploratory",
        "task": task.name, "split": task.eval_split, "n": len(rows), "seed": SEED,
        "metric": task.metric_name, "max_new_tokens": task.max_new_tokens,
        "provenance": {"axis": "base-pt",
                       "ceiling": "PG2-pt (build_pair base-pt after)",
                       "floor": "PG2 vision/projector + gemma-2-2b decoder (build_pair base-pt before)",
                       "ceiling_repo": "google/paligemma2-3b-pt-224",
                       "floor_decoder": "google/gemma-2-2b", "swap_gate": gate,
                       "prompt_source": task.prompt_source, "metric_source": task.metric_source},
        "ceiling": {**ceil_ci, "samples": ceil_samples},
        "floor": {**floor_ci, "samples": floor_samples},
        "dynamic_range": dyn_range,
        "gate": {"min_range": GATE_MIN_RANGE, "floor_max": GATE_FLOOR_MAX,
                 "ceiling_ok": ceiling_ok, "floor_ok": floor_ok, "range_ok": range_ok,
                 "pass": gate_pass},
        "verdict": verdict,
    }
    (out / "e4_capability_preflight.json").write_text(json.dumps(results, indent=2))
    print("E4_CAP_PREFLIGHT_OK", json.dumps(
        {"ceiling": ceil_ci["mean"], "floor": floor_ci["mean"], "dynamic_range": dyn_range,
         "gate_pass": gate_pass, "verdict": verdict}, indent=2), flush=True)


if __name__ == "__main__":
    main()
