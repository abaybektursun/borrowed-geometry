#!/usr/bin/env python3
"""Compact status for one DEPTHANCHOR job prefix, read from `out/metrics.json` only.

Never touches `job.log` (multi-MB; the skill's gotcha 14). Prints one line per banked stage plus the
verdict, and exits 0 when a terminal STATUS exists, 2 while the job is still running.

  ./.pgvenv/bin/python scripts/depthanchor_watch.py results/depthanchor/preflight/7
  ./.pgvenv/bin/python scripts/depthanchor_watch.py results/depthanchor/gates/1 --wait
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time

BUCKET = "pg-lineage-769063704696"
ARGS = ["--profile", "fuelos", "--region", "us-east-1"]


def cat(key: str):
    r = subprocess.run(["aws", "s3", "cp", f"s3://{BUCKET}/{key}", "-", *ARGS],
                       capture_output=True, text=True)
    return r.stdout if r.returncode == 0 else None


SUMMARY = {
    "env": lambda v: (f"numpy={_g(v, 'install_no_pin', 'numpy')} torch={_g(v, 'install_no_pin', 'torch')} "
                      f"robosuite={_g(v, 'install_no_pin', 'robosuite')} "
                      f"assets={_g(v, 'install_no_pin', 'assets', 'source')} "
                      f"smoke={_g(v, 'smoke_no_pin', 'ok')} "
                      f"transformers={_g(v, 'after_install', 'transformers')}"),
    "cam": lambda v: f"tasks={v.get('n_tasks')} image={v.get('image_size')} {v.get('seconds', 0):.0f}s",
    "orient": lambda v: (f"convention={v.get('chosen_convention')} depth={v.get('depth_buffer_indexing')} "
                         f"G3={_g(v, 'gate_G3', 'verdict')} px={_g(v, 'gate_G3', 'detail', 'pixel_px')}"),
    "vertical": lambda v: (f"render_flip={v.get('render_flip')} ds_v={v.get('dataset_v_flip')} "
                           f"dataset_da2_vs_row={_g(v, 'median_spearman_dataset_da2_vs_row')} "
                           f"dataset_model_vs_row={_g(v, 'median_spearman_dataset_model_vs_row')} "
                           f"render_metric_vs_row={_g(v, 'median_spearman_render_metric_disparity_vs_row')} "
                           f"refs_agree={v.get('dataset_references_agree')}/"
                           f"{v.get('render_references_agree')} decisive={v.get('decisive')}"),
    # the AUTHORITATIVE conventions are the pack's own (the motion check, A14/A15); the superseded
    # row-profile probe is banked in `dataset_agreement` and is deliberately not printed here — it
    # disagrees with the motion check on the vertical axis and reading it as the answer is the mistake
    # this line exists to prevent
    "pack": lambda v: (f"frames={v.get('n_frames')} files={v.get('n_files_pulled')} "
                       f"ds_u={v.get('dataset_u_flip')} ds_v={v.get('dataset_v_flip')} "
                       f"render_hflip={v.get('render_hflip')} render_vflip={v.get('render_vflip')} "
                       f"motion={_g(v, 'motion_check', 'winner')}"
                       f"@{_g(v, 'motion_check', 'median_percentile', _g(v, 'motion_check', 'winner'))}"
                       f" margin={_g(v, 'motion_check', 'margin')} "
                       f"decisive={_g(v, 'motion_check', 'decisive')} "
                       f"target_cells={_g(v, 'n_target_cells', 'median')}"),
    "model": lambda v: (f"load={v.get('load_seconds', 0):.0f}s gate_sigmoid_median="
                        f"{_median(_g(v, 'depth_gate_weights', 'sigmoid_at_bias'))} "
                        f"recording_ok={v.get('recording_wrapper_ok')} "
                        f"clip_frac={v.get('fraction_of_normalized_entries_outside_clip')} "
                        f"mem={v.get('cuda_max_memory_gb')}GB"),
    "latency": lambda v: (f"inject_median={_g(v, 'cuda_graph=True', 'inject_seconds_median')}s(graph) / "
                          f"{_g(v, 'cuda_graph=False', 'inject_seconds_median')}s(eager) "
                          f"graph_vs_eager={v.get('graph_vs_eager_max_abs_delta_norm')} "
                          f"seed_moves={v.get('seed_change_max_abs_delta_norm')} "
                          f"chosen_graph={v.get('chosen_cuda_graph')} "
                          f"per_cell_frames={v.get('per_cell_frames_per_suite')} "
                          f"est_gate_h={v.get('projected_gate_hours')} "
                          f"est_contrast_h={v.get('projected_contrast_hours')}"),
    "g0": lambda v: (f"G0={_g(v, 'gate_G0', 'verdict')} worst={v.get('worst_max_abs_delta_norm')} "
                     f"seed_floor_median={v.get('seed_floor_median')} "
                     f"nonzero={v.get('seed_floor_is_nonzero')} tails={v.get('tail_token_counts')}"),
    "refs": lambda v: (f"G1={_g(v, 'gate_G1', 'verdict')} rho={v.get('median_spearman_decoded_vs_da2')} "
                       f"shuffle_p95={v.get('shuffled_p95')} agree={v.get('median_bin_agreement')} | "
                       f"G2={_g(v, 'gate_G2', 'verdict')} distinct={v.get('ladder_codes_distinct')}/128 "
                       f"noise={v.get('ladder_placement_noise_median')}"),
    "polarity": lambda v: (f"rho_vs_truth={v.get('median_spearman_decoded_vs_truth_m')} "
                           f"disparity={v.get('decoded_is_disparity_higher_is_nearer')} "
                           f"da2_vs_truth={v.get('median_spearman_da2_vs_truth_m')}"),
    "loop": lambda v: (f"{v.get('suite')} {v.get('successes')}/{v.get('episodes')} pass={v.get('pass')} "
                       f"vflip={v.get('render_flip')} hflip={v.get('render_hflip')} "
                       f"derived_won={v.get('winner_is_derived')} steps={v.get('steps')} "
                       f"regen_median={v.get('cells_regenerated_median')}"
                       + ("" if not v.get("by_transform") else " | sweep " + " ".join(
                           f"v{int(t['render_flip'])}h{int(t['render_hflip'])}="
                           f"{t['successes']}/{t['episodes']}" for t in v["by_transform"]))),
    "loop_partial": lambda v: f"rows={len(v.get('rows', []))}",
    "inputs": lambda v: json.dumps(v)[:200],
    "progress": lambda v: json.dumps(v)[:200],
    "instrument": lambda v: json.dumps(v)[:300],
    "summary": lambda v: json.dumps({k: (x if not isinstance(x, dict) else "…")
                                     for k, x in v.items()})[:300],
    "aggregate": lambda v: (f"m={v.get('m')} label={_g(v, 'decision', 'label')} "
                            f"frames={v.get('frames_usable')}/{v.get('frames_total')} "
                            f"not_completed={v.get('edits_not_completed')}"),
    "cross_session": lambda v: json.dumps(v)[:250],
    "figures": lambda v: json.dumps(v.get("drawn"))[:200],
}


def _g(d, *path):
    for key in path:
        if not isinstance(d, dict):
            return None
        d = d.get(key)
    return d


def _median(values):
    if not values:
        return None
    v = sorted(values)
    return round(v[len(v) // 2], 5)


def show(prefix: str) -> bool:
    body = cat(f"{prefix}/out/metrics.json")
    status = cat(f"{prefix}/STATUS")
    if body is None:
        print(f"[{prefix}] no metrics yet" + (f" · STATUS {status.strip()}" if status else ""))
        return status is not None
    d = json.loads(body)
    print(f"[{prefix}] cell={d.get('cell')} started={d.get('started_utc')} "
          f"updated={d.get('updated_utc')}")
    for name, value in (d.get("stages") or {}).items():
        fn = SUMMARY.get(name)
        try:
            line = fn(value) if fn else json.dumps(value)[:200]
        except Exception as exc:            # a summariser must never hide the stage it summarises
            line = f"<summary failed: {type(exc).__name__}: {exc}> {json.dumps(value)[:150]}"
        print(f"  {name:14s} {line}")
    if d.get("verdict"):
        print("  VERDICT      " + json.dumps(d["verdict"])[:900])
    if status:
        print(f"  STATUS       {status.strip()}")
    return status is not None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("prefixes", nargs="+")
    ap.add_argument("--wait", action="store_true", help="poll until every prefix has a STATUS")
    ap.add_argument("--interval", type=int, default=60)
    args = ap.parse_args()
    while True:
        done = [show(p) for p in args.prefixes]
        if not args.wait or all(done):
            sys.exit(0 if all(done) else 2)
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
