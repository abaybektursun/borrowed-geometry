# GPU policy: B200 first (newest = most price-efficient per project rule),
# H200 fallback. Never H100/A100/L40S.
"""A1 BATTERY — complete the A1 anchor's ACTUAL estimand: S̄ over the full
pre-registered task battery B (spec §2.1, §3), not just the one VQAv2 task already
done. Tests whether the per-tower split found on VQAv2 (vision change NOT necessary,
S_A=0.93; LM change necessary, S_B=0.18) is GENERAL or VQA-specific.

For EACH battery task besides VQAv2 (COCO-Captions CIDEr, RefCOCO acc@0.5 IoU via
<loc> boxes, TextVQA ANLS, spatial VSR/What'sUp acc) we run ALL FOUR configs
(CEILING, PRIMARY_A, PRIMARY_B, FLOOR) × 3 seeds under the IDENTICAL frozen transfer
recipe HYPERPARAMETERS (transfer_a1.RECIPE: r16/α32/1500 steps/lr2e-5/cosine/16k
train). Only the task's prompt/metric/data differ (spec hard rule 2). CEILING is
rebuilt per task — the σ_seed pilot CEILING was VQAv2-specific, so it is NOT reused
for other tasks.

Estimand per task (spec §2.1, identical to VQAv2):
  s = (config - FLOOR)/(CEILING - FLOOR), clamped [0,1]; S_A=PRIMARY_A, S_B=PRIMARY_B.
  Bootstrap 95% CI (reuse contrast_a1._bootstrap_S_ci). Inclusion floor: a task
  enters B only if CEILING - FLOOR >= 0.15; else uninformative, no verdict forced.
  Diverged/degenerate run scored worst-case (s=0), never dropped.
Aggregate across B (VQAv2 + new tasks): S̄_A, S̄_B (mean over informative tasks) +
S_min (worst task per tower).

Run order (verify BEFORE training — spec hard rules; NEVER local compute):
  modal run -m infra.modal_pg_a1_battery::probe                      # schemas + resolve spatial
  modal run -m infra.modal_pg_a1_battery::verify --task refcoco      # build all 4 configs, gates only
  modal run --detach -m infra.modal_pg_a1_battery::battery           # the fan-out (background)
  modal run -m infra.modal_pg_a1_battery::aggregate                  # S̄/S_min over B (reads volume)

Design rules (CLAUDE.md): NO try/except hiding; latest-stable; most-powerful GPU;
distinct output /vol/results/a1_battery/<task>/<config>/s<seed>.json; commit volume.
Commit NOTHING to git (new files only).
"""
from __future__ import annotations

import json
import os

import modal

from infra.image_base import vla_image_base
from infra.modal_pg import HF_ENV, VOLUMES, _set_jit_cache, hf_secret, vol_res

APP_NAME = "pg-a1-battery"

# Identical interp+peft stack to modal_pg_a1_contrast.a1_image, PLUS:
#   * default-jre-headless — pycocoevalcap's PTBTokenizer shells out to a bundled
#     Stanford CoreNLP jar (needs Java 1.8+). Installing the JRE keeps CIDEr the
#     CANONICAL PTB-tokenized metric PaliGemma reports (a Spacy substitute would
#     change tokenization → non-canonical). One apt line; faithful metric.
#   * pycocoevalcap — canonical COCO caption metrics (CIDEr-D). Pulls pycocotools.
# add_local_dir LAST (Modal restriction): editing harness code never busts torch.
battery_image = (
    vla_image_base()
    .apt_install("default-jre-headless")
    .pip_install(
        "huggingface_hub==1.16.1",
        "nnsight==0.7.0",
        "datasets==4.8.5",
        "scikit-learn==1.8.0",
        "scipy==1.17.1",
        "einops==0.8.2",
        "peft==0.19.1",
        "pycocoevalcap==1.2",
    )
    .env(HF_ENV)
    .add_local_dir("infra", "/repo/infra")  # MUST be last (Modal restriction)
)

app = modal.App(APP_NAME, secrets=[hf_secret])

_GPU = ["B200", "H200"]
_TIMEOUT = 5400  # captions/RefCOCO generate more tokens than VQA → roomier than 3600

ALL_CONFIGS = ("CEILING", "PRIMARY_A", "PRIMARY_B", "FLOOR")
# The fixed tasks; the spatial task is appended once the probe resolves it (its name
# becomes "spatial_vsr" or similar). The driver reads RESOLVED_TASKS from the volume.
FIXED_TASKS = ("coco_captions", "refcoco", "textvqa")
DEFAULT_SEEDS = (0, 1, 2)


# ---------------------------------------------------------------------------
# probe — introspect every battery dataset's schema + resolve VSR vs What'sUp.
# Writes the resolution to the volume so `battery` can build the spatial TaskSpec.
# CPU+net is enough (schema only); use GPU=None to save cost.
# ---------------------------------------------------------------------------

@app.function(image=battery_image, volumes=VOLUMES, timeout=2400, cpu=4.0)
def probe_datasets() -> dict:
    os.chdir("/repo")
    from pathlib import Path

    from infra.pg.battery_tasks import probe_battery_datasets

    out = probe_battery_datasets()
    p = Path("/vol/results/a1_battery/_probe.json")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=2, default=str))
    vol_res.commit()
    print(json.dumps(out, indent=2, default=str))
    return out


# ---------------------------------------------------------------------------
# verify — build all 4 configs for a task, run the build-time swap gates + a real
# train-collate + eval-generate on ONE batch (no full training). Confirms the
# task's prompt/data/metric plumb end-to-end before the expensive fan-out.
# ---------------------------------------------------------------------------

@app.function(image=battery_image, volumes=VOLUMES, gpu=_GPU, timeout=_TIMEOUT)
def verify_task(task_name: str) -> dict:
    os.chdir("/repo")
    _set_jit_cache()
    from infra.pg.battery_tasks import _build_model_for_config, verify_task_plumbing

    spec = _resolve_task_spec(task_name)
    out: dict = {"task": task_name, "dataset": spec.dataset,
                 "metric": spec.metric_name, "metric_source": spec.metric_source,
                 "prompt_source": spec.prompt_source, "configs": {}}

    # (1) build each config (the 3 swaps run their build-time gates internally;
    #     CEILING asserts its own recipe invariants) — fail loud on any gate.
    for cfg in ALL_CONFIGS:
        _m, _p, report = _build_model_for_config(cfg, seed=0)
        out["configs"][cfg] = {
            "trainable_params": report["trainable_params"],
            "trainable_pct": report["trainable_pct"],
            "swap_gate": report.get("swap_gate", "CEILING (no swap)"),
        }
        del _m, _p

    # (2) plumb the task end-to-end on an UNTRAINED CEILING (NO optimizer steps —
    #     cheap): one train-collate batch (suffix masking + finite loss) + a tiny
    #     eval-generate → decode-parse → metric. Confirms prompt/data/metric wiring
    #     before the expensive fan-out. Loss/score values are meaningless (untrained)
    #     — only that the path runs and the metric is finite.
    out["plumbing"] = verify_task_plumbing(spec)

    # Write to the volume so a --detach run (survives shell drop, hard rule 1) is
    # readable afterwards even though the local entrypoint print is lost on detach.
    from pathlib import Path
    p = Path(f"/vol/results/a1_battery/_verify/{task_name}.json")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=2, default=str))
    vol_res.commit()
    print(json.dumps(out, indent=2, default=str))
    return out


# ---------------------------------------------------------------------------
# One (task, config, seed) transfer + eval (GPU). One container per triple → fan out.
# ---------------------------------------------------------------------------

@app.function(image=battery_image, volumes=VOLUMES, gpu=_GPU, timeout=_TIMEOUT)
def transfer_task_config_seed(args: tuple) -> dict:
    task_name, config_name, seed = args
    os.chdir("/repo")
    _set_jit_cache()
    from pathlib import Path

    from infra.pg.battery_tasks import run_transfer_task

    spec = _resolve_task_spec(task_name)
    result = run_transfer_task(spec, config_name=config_name, seed=seed)

    out_dir = Path(f"/vol/results/a1_battery/{task_name}/{config_name}")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"s{seed}.json").write_text(json.dumps(result, indent=2, default=str))
    vol_res.commit()
    print(f"[battery] {task_name}/{config_name} s{seed} → {result['metric']}="
          f"{result['score']:.4f} written + committed")
    return result


# ---------------------------------------------------------------------------
# Helper: resolve a TaskSpec by name, including the volume-resolved spatial task.
# Runs INSIDE a container (reads the probe file from the volume).
# ---------------------------------------------------------------------------

def _resolve_task_spec(task_name: str):
    from pathlib import Path

    from infra.pg.battery_tasks import TASKS, build_spatial_taskspec

    if task_name in TASKS:
        return TASKS[task_name]
    if task_name.startswith("spatial"):
        probe = json.loads(Path("/vol/results/a1_battery/_probe.json").read_text())
        return build_spatial_taskspec(probe["spatial_resolution"])
    raise RuntimeError(f"unknown battery task {task_name!r}; known={sorted(TASKS)} + spatial*")


# ---------------------------------------------------------------------------
# Entrypoints.
# ---------------------------------------------------------------------------

@app.function(image=battery_image, volumes=VOLUMES, timeout=3600, cpu=8.0)
def prewarm_vsr_images(seeds: str = "0,1,2") -> dict:
    """Pre-warm the on-volume COCO image cache for VSR with a parallel thread pool.
    The per-run DataLoader fetches images serially (~1-2/s → too slow for the train
    pool within the container timeout), so we download ALL unique image_links the
    battery will touch (train pool + eval) up front with 64 threads, into the SAME
    cache dir run_transfer_task reads. Idempotent (skips cached). Fail loud on a dead
    URL (a missing image would bias the eval — never silently skip)."""
    os.chdir("/repo")
    import time
    from concurrent.futures import ThreadPoolExecutor

    from infra.pg.battery_tasks import (
        RECIPE, _fetch_image_cached, _load_train_eval, build_spatial_taskspec,
    )

    from pathlib import Path
    probe = json.loads(Path("/vol/results/a1_battery/_probe.json").read_text())
    spec = build_spatial_taskspec(probe["spatial_resolution"])
    # The exact train pool + eval the battery will use (same fixed shuffle as the runs).
    train_ds, eval_ds = _load_train_eval(spec, RECIPE["n_train"], RECIPE["n_eval"])
    urls = set()
    for ds in (train_ds, eval_ds):
        for u in ds[spec.image_url_key]:
            urls.add(u)
    urls = sorted(urls)
    print(f"[prewarm] {len(urls)} unique VSR image URLs (train pool {len(train_ds)} + "
          f"eval {len(eval_ds)})")

    t0 = time.time()
    done = {"ok": 0, "fail": 0}

    def _get(u):
        _fetch_image_cached(u)  # caches + verifies decode; raises on failure
        return True

    # 64 threads: COCO static CDN tolerates this; bounded so we don't get throttled.
    with ThreadPoolExecutor(max_workers=64) as ex:
        for i, _ in enumerate(ex.map(_get, urls), 1):
            done["ok"] += 1
            if i % 1000 == 0:
                print(f"[prewarm] {i}/{len(urls)} cached ({time.time()-t0:.0f}s)")
    out = {"unique_urls": len(urls), "cached_ok": done["ok"],
           "secs": round(time.time() - t0, 1)}
    print(f"[prewarm] DONE {out}")
    return out


@app.local_entrypoint()
def prewarm():
    """Pre-warm the VSR COCO image cache (run before the spatial battery runs)."""
    print(json.dumps(prewarm_vsr_images.remote(), indent=2, default=str))


@app.function(image=battery_image, volumes=VOLUMES, timeout=2400, cpu=4.0)
def probe_splits() -> dict:
    """Focused follow-up: split SIZES + a real row from each candidate split we may
    use, to confirm captions/boxes are present (not 'None') and the split is big
    enough for a 16k-train + ≥500-eval subset. Introspect, don't assume."""
    os.chdir("/repo")
    from datasets import load_dataset

    out: dict = {}

    def _info(ds_id, split, fields):
        ds = load_dataset(ds_id, split=split)
        r0 = ds[0]
        return {"n": len(ds), "row0": {f: str(r0.get(f))[:120] for f in fields},
                "keys": sorted(r0.keys())}

    # COCO: val carries captions ("answer"); test does NOT. Confirm val size + caps.
    out["coco_val"] = _info("lmms-lab/COCO-Caption", "val", ["answer", "question_id"])
    # RefCOCO: which splits carry real boxes + phrases (val/testA/testB)?
    for sp in ("val", "testA", "testB"):
        out[f"refcoco_{sp}"] = _info("lmms-lab/RefCOCO", sp, ["answer", "bbox"])
    # TextVQA train size; VSR train/test sizes + label dtype.
    out["textvqa_train"] = _info("lmms-lab/textvqa", "train", ["answers"])
    out["vsr_train"] = _info("cambridgeltl/vsr_random", "train", ["caption", "label", "relation"])
    out["vsr_test"] = _info("cambridgeltl/vsr_random", "test", ["caption", "label"])
    print(json.dumps(out, indent=2, default=str))
    return out


@app.local_entrypoint()
def probe():
    """Introspect every battery dataset's schema + resolve VSR vs What'sUp."""
    print(json.dumps(probe_datasets.remote(), indent=2, default=str))


@app.local_entrypoint()
def splits():
    """Confirm split sizes + caption/box presence for the chosen datasets."""
    print(json.dumps(probe_splits.remote(), indent=2, default=str))


# NOTE on detach + .map(): `modal run --detach` keeps only the LAST triggered Modal
# function alive after the client disconnects. A local entrypoint that calls .map()
# and iterates results locally abandons the fan-out if the shell drops (observed:
# app with 0 tasks). So every fan-out runs SERVER-SIDE inside an orchestrator Modal
# function; the local entrypoint just .remote()s that ONE orchestrator → detach keeps
# it (and the children it spawns) alive. This is the prior-run truncation fix (rule 1).

@app.function(image=battery_image, volumes=VOLUMES, timeout=2 * _TIMEOUT, cpu=2.0)
def _orchestrate_verify(task_names: list) -> dict:
    """Server-side: fan the per-task verify out with .map() (one container each),
    collect, return. Runs inside Modal so --detach keeps it alive."""
    results = list(verify_task.map(task_names))
    return {r["task"]: r for r in results}


@app.local_entrypoint()
def verify(tasks: str = "coco_captions,refcoco,textvqa,spatial"):
    """Build all 4 configs for EACH task + an untrained end-to-end plumbing check
    (swap gates + collate + generate + metric; NO full training). Server-side fan-out.
    Run with `modal run --detach`; read reports from the volume via `read_verify`."""
    names = [t.strip() for t in tasks.split(",") if t.strip()]
    by_task = _orchestrate_verify.remote(names)
    print("\n" + "=" * 72)
    print("A1 BATTERY — PER-TASK VERIFY (swap gates + metric plumbing, no training)")
    print("=" * 72)
    for name, r in by_task.items():
        pl = r.get("plumbing", {})
        print(f"\n[{r['task']}] dataset={r['dataset']} metric={r['metric']}")
        print(f"  configs built: {list(r['configs'])}")
        print(f"  train_has_supervised_labels={pl.get('train_has_supervised_labels')} "
              f"train_loss_finite={pl.get('train_loss_finite')} "
              f"untrained_metric_finite={pl.get('untrained_metric_finite')}")
        print(f"  example_prompt={pl.get('example_prompt')!r}")
        print(f"  example_target={pl.get('example_target')!r}")
        print(f"  example_decoded={pl.get('example_decoded')}")


@app.local_entrypoint()
def verify_one(task: str = "textvqa"):
    """Single-task verify, called directly (NO orchestrator) so its container stdout
    streams live to the shell — used to diagnose plumbing. Build 4 configs + untrained
    collate/generate/metric. Foreground (don't detach) to watch logs."""
    r = verify_task.remote(task)
    print(json.dumps(r, indent=2, default=str))


@app.function(image=battery_image, volumes=VOLUMES, timeout=600, cpu=2.0)
def _read_verify() -> dict:
    os.chdir("/repo")
    from pathlib import Path
    d = Path("/vol/results/a1_battery/_verify")
    out = {}
    if d.exists():
        for fp in sorted(d.glob("*.json")):
            out[fp.stem] = json.loads(fp.read_text())
    return out


@app.local_entrypoint()
def read_verify():
    """Read the per-task verify reports from the volume (after a --detach verify)."""
    print(json.dumps(_read_verify.remote(), indent=2, default=str))


@app.function(image=battery_image, volumes=VOLUMES, timeout=6 * 3600, cpu=2.0)
def _orchestrate_battery(resolved_tasks: list, seed_list: list) -> dict:
    """Server-side fan-out (survives --detach): map every (task,config,seed) triple
    to its own GPU container, then finalize. Each child writes its own per-seed file
    + commits, so even a partial run is resumable via `aggregate`."""
    triples = [(t, c, s) for t in resolved_tasks for c in ALL_CONFIGS for s in seed_list]
    print(f"[battery] FAN-OUT: {len(triples)} (task,config,seed) runs in parallel")
    print(f"  tasks={resolved_tasks} configs={ALL_CONFIGS} seeds={seed_list}")
    results = list(transfer_task_config_seed.map(triples))
    print(f"[battery] all {len(results)} runs landed; finalizing")
    return finalize.local(resolved_tasks, seed_list)


@app.local_entrypoint()
def battery(tasks: str = "coco_captions,refcoco,textvqa,spatial",
            seeds: str = "0,1,2"):
    """THE BATTERY FAN-OUT. Run every (task × {CEILING,PRIMARY_A,PRIMARY_B,FLOOR} ×
    seed) in PARALLEL, then per-task + overall aggregate via the frozen estimand. The
    fan-out runs SERVER-SIDE (_orchestrate_battery) so `modal run --detach` keeps it
    alive even if the shell drops (the prior-run truncation fix; hard rule 1)."""
    task_list = [t.strip() for t in tasks.split(",") if t.strip()]
    seed_list = [int(s) for s in seeds.split(",") if s.strip() != ""]
    assert len(seed_list) >= 3, f"battery needs ≥3 seeds/config (spec §2.1); got {seed_list}"

    # Resolve the spatial task name from the probe (so its subdir is the real id).
    spatial_name = _spatial_task_name.remote() if "spatial" in task_list else None
    resolved_tasks = [spatial_name if t == "spatial" else t for t in task_list]

    agg = _orchestrate_battery.remote(resolved_tasks, seed_list)
    print("\n" + "=" * 72)
    print("A1 BATTERY — S̄ OVER B (frozen estimand applied AS-IS)")
    print("=" * 72)
    print(json.dumps(agg, indent=2, default=str))


@app.function(image=battery_image, volumes=VOLUMES, timeout=600, cpu=2.0)
def _spatial_task_name() -> str:
    """Read the resolved spatial dataset → its TaskSpec.name (e.g. 'spatial_vsr')."""
    os.chdir("/repo")
    from infra.pg.battery_tasks import build_spatial_taskspec
    from pathlib import Path
    probe = json.loads(Path("/vol/results/a1_battery/_probe.json").read_text())
    return build_spatial_taskspec(probe["spatial_resolution"]).name


@app.local_entrypoint()
def aggregate(tasks: str = "", seeds: str = "0,1,2"):
    """Recompute the per-task + overall aggregate from landed per-seed files (no
    training). `tasks` empty → auto-discover landed task subdirs on the volume."""
    seed_list = [int(s) for s in seeds.split(",") if s.strip() != ""]
    task_list = [t.strip() for t in tasks.split(",") if t.strip()] or None
    agg = finalize.remote(task_list, seed_list)
    print(json.dumps(agg, indent=2, default=str))


# ---------------------------------------------------------------------------
# finalize — per-task S_A/S_B (bootstrap CI + inclusion floor + frozen rule) +
# overall S̄_A/S̄_B/S_min over B (including the already-done VQAv2 result). Runs in a
# CPU container so it lands on the volume and reads landed per-seed files.
# ---------------------------------------------------------------------------

@app.function(image=battery_image, volumes=VOLUMES, timeout=1200, cpu=2.0)
def finalize(task_list: list | None, seed_list: list) -> dict:
    os.chdir("/repo")
    from pathlib import Path

    import numpy as np

    from infra.pg.battery_tasks import bootstrap_S_ci as _bootstrap_S_ci  # frozen estimand

    base = Path("/vol/results/a1_battery")
    # auto-discover landed tasks if not given
    if task_list is None:
        task_list = sorted(d.name for d in base.iterdir()
                           if d.is_dir() and not d.name.startswith("_"))

    def _read_scores(task, cfg):
        d = base / task / cfg
        if not d.exists():
            return {}
        out = {}
        for fp in sorted(d.glob("s*.json")):
            r = json.loads(fp.read_text())
            out[int(r["seed"])] = float(r["score"])
        return out

    def _mean_ci(scores):
        a = np.asarray(scores, dtype=float)
        m = float(a.mean()) if a.size else float("nan")
        sd = float(a.std(ddof=1)) if a.size > 1 else 0.0
        half = 1.96 * sd / np.sqrt(a.size) if a.size > 1 else 0.0
        return {"mean": m, "sd": sd, "ci95_low": m - half, "ci95_high": m + half,
                "per_seed": list(a), "n": int(a.size)}

    def _verdict(S, inclusion_pass):
        if not inclusion_pass:
            return "uninformative (CEILING-FLOOR<0.15; no verdict forced)"
        if np.isnan(S["S_point"]):
            return "undefined (CEILING<=FLOOR)"
        s = S["S_point"]
        if s >= 0.90:
            v = "H_translate (change NOT necessary)"
        elif s < 0.70:
            v = "H_repurpose (change necessary)"
        else:
            v = "indeterminate (0.70-0.90)"
        if S["S_ci95_low"] >= 0.90:
            v += " [CI-robust ≥0.90]"
        elif S["S_ci95_high"] < 0.70:
            v += " [CI-robust <0.70]"
        return v

    per_task: dict = {}
    for task in task_list:
        ceil = _read_scores(task, "CEILING")
        floor = _read_scores(task, "FLOOR")
        pa = _read_scores(task, "PRIMARY_A")
        pb = _read_scores(task, "PRIMARY_B")
        # Only seeds present in all four configs are comparable.
        common = sorted(set(ceil) & set(floor) & set(pa) & set(pb))
        if not common:
            per_task[task] = {"status": "INCOMPLETE",
                              "landed": {"CEILING": sorted(ceil), "FLOOR": sorted(floor),
                                         "PRIMARY_A": sorted(pa), "PRIMARY_B": sorted(pb)}}
            continue
        ceil_s = [ceil[s] for s in common]
        floor_s = [floor[s] for s in common]
        pa_s = [pa[s] for s in common]
        pb_s = [pb[s] for s in common]
        ceil_m, floor_m = float(np.mean(ceil_s)), float(np.mean(floor_s))
        gap = ceil_m - floor_m
        inclusion_pass = bool(gap >= 0.15)
        S_A = _bootstrap_S_ci(pa_s, floor_s, ceil_s)
        S_B = _bootstrap_S_ci(pb_s, floor_s, ceil_s)
        per_task[task] = {
            "metric": json.loads((base / task / "CEILING" / f"s{common[0]}.json")
                                 .read_text()).get("metric"),
            "seeds": common,
            "CEILING": _mean_ci(ceil_s),
            "PRIMARY_A": _mean_ci(pa_s),
            "PRIMARY_B": _mean_ci(pb_s),
            "FLOOR": _mean_ci(floor_s),
            "inclusion_floor": {"ceiling_minus_floor": gap, "threshold": 0.15,
                                "pass": inclusion_pass},
            "S_A_vision": {**S_A, "verdict": _verdict(S_A, inclusion_pass)},
            "S_B_lm": {**S_B, "verdict": _verdict(S_B, inclusion_pass)},
        }

    # --- pull in the already-done VQAv2 A1 result (the first battery task) --------
    vqa_path = Path("/vol/results/a1_contrast/aggregate.json")
    vqa = json.loads(vqa_path.read_text()) if vqa_path.exists() else None
    if vqa is not None:
        per_task["vqav2"] = {
            "metric": vqa["metric"],
            "source": "a1_contrast/aggregate.json (already done)",
            "CEILING": {"mean": vqa["per_config"]["CEILING"]["mean"]},
            "PRIMARY_A": {"mean": vqa["per_config"]["PRIMARY_A"]["mean"]},
            "PRIMARY_B": {"mean": vqa["per_config"]["PRIMARY_B"]["mean"]},
            "FLOOR": {"mean": vqa["per_config"]["FLOOR"]["mean"]},
            "inclusion_floor": vqa["inclusion_floor"],
            "S_A_vision": {"S_point": vqa["S_A_vision"]["S_point"],
                           "S_ci95_low": vqa["S_A_vision"]["S_ci95_low"],
                           "S_ci95_high": vqa["S_A_vision"]["S_ci95_high"],
                           "verdict": vqa["S_A_vision"]["tower_verdict"]},
            "S_B_lm": {"S_point": vqa["S_B_lm"]["S_point"],
                       "S_ci95_low": vqa["S_B_lm"]["S_ci95_low"],
                       "S_ci95_high": vqa["S_B_lm"]["S_ci95_high"],
                       "verdict": vqa["S_B_lm"]["tower_verdict"]},
        }

    # --- aggregate over INFORMATIVE tasks (inclusion-floor pass) ------------------
    informative = [t for t, d in per_task.items()
                   if d.get("inclusion_floor", {}).get("pass")
                   and not np.isnan(d.get("S_A_vision", {}).get("S_point", float("nan")))]
    sa_vals = {t: per_task[t]["S_A_vision"]["S_point"] for t in informative}
    sb_vals = {t: per_task[t]["S_B_lm"]["S_point"] for t in informative}

    def _agg(vals: dict):
        if not vals:
            return {"mean": None, "min": None, "argmin": None, "n_tasks": 0, "per_task": {}}
        arr = np.array(list(vals.values()), dtype=float)
        argmin = min(vals, key=vals.get)
        return {"mean": float(arr.mean()), "min": float(arr.min()), "argmin": argmin,
                "n_tasks": len(vals), "per_task": vals}

    S_bar_A = _agg(sa_vals)
    S_bar_B = _agg(sb_vals)

    # Flag any task where vision is load-bearing (S_A < 0.70) — redirects mechanistic work.
    vision_load_bearing = [t for t, v in sa_vals.items() if v < 0.70]

    # Generalization verdict: does the per-tower split (LM-rewritten, vision-translated)
    # hold across B? Vision translated ⇔ S_A high on all informative tasks; LM rewritten
    # ⇔ S_B low on all. Report the spread, don't force a binary.
    generalizes = {
        "vision_translated_all": bool(sa_vals) and all(v >= 0.70 for v in sa_vals.values()),
        "lm_rewritten_all": bool(sb_vals) and all(v < 0.70 for v in sb_vals.values()),
    }

    agg = {
        "experiment": "A1 battery — S̄ over the full pre-registered battery B (spec §2.1/§3)",
        "prereg_tag": "prereg-v10 @ 80b1167352859be2e5d91871cce238efe927556f",
        "frozen_recipe": "transfer_a1.RECIPE (r16/α32/1500 steps/lr2e-5/16k train) — "
                         "identical across configs AND tasks; only prompt/metric/data vary",
        "estimand": "s=(config-FLOOR)/(CEILING-FLOOR) clamped [0,1]; S_A=PRIMARY_A, "
                    "S_B=PRIMARY_B; bootstrap 95% CI; inclusion floor CEILING-FLOOR≥0.15",
        "seeds_per_config": seed_list,
        "tasks_in_B": sorted(per_task.keys()),
        "informative_tasks": informative,
        "per_task": per_task,
        "S_bar_A_vision": S_bar_A,
        "S_bar_B_lm": S_bar_B,
        "S_min_A_vision": {"value": S_bar_A["min"], "task": S_bar_A["argmin"]},
        "S_min_B_lm": {"value": S_bar_B["min"], "task": S_bar_B["argmin"]},
        "vision_load_bearing_tasks_SA_lt_070": vision_load_bearing,
        "per_tower_split_generalizes": generalizes,
        "note": ("Per-tower split from VQAv2: LM rewritten (S_B low), vision translated "
                 "(S_A high). This aggregate tests generalization across B. Verdicts on the "
                 "S POINT estimate (spec rule AS-IS); bootstrap CI is a robustness flag."),
    }

    out = Path("/vol/results/a1_battery/aggregate.json")
    out.write_text(json.dumps(agg, indent=2, default=str))
    vol_res.commit()
    print(f"[battery] aggregate → {out} (committed)")
    return agg
