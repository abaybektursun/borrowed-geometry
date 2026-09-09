"""DEPTHANCHOR preflight — spec §9.1/§9.2 and everything the frozen rules will need to exist.

Nine stages, each banked into `out/metrics.json` as it finishes, each runnable alone through
`--stages`, so a failure costs one stage and not the instance-hour:

  env      the simulator installed and PROVED to work, with the numpy decision measured rather than
           assumed (robosuite 1.4.0 predates numpy 2; the pin is applied only if a smoke test needs it)
  cam      the 40 LIBERO tasks' agentview intrinsics/extrinsics, banked; the suite of every task string
  pack     the 120 frames, drawn from the master seed, read out of the seeded parquet tree, with their
           future end-effector paths projected to target cells; pushed to S3 for every later cell
  model    the checkpoint loaded, the card's own example reproduced, and the WEIGHTS-ONLY readout of
           `action_expert_depth_gate` (config init bias -4.0 -> sigmoid 0.018: how much of the depth
           prefix reaches the action expert at all is a fact about the safetensors)
  latency  per-call cost, and two instrument checks — CUDA-graph replay against the eager loop at the
           same seed, and two identical calls against each other
  g0       THE pass-through gate: replaying the model's own grid must reproduce the natural call; plus
           the seed floor, which must be non-zero or the whole design has no denominator
  refs     the released VQ-VAE and Depth-Anything: the code ladder (G2) and depth fidelity (G1)
  proj     the image orientation and the projection, decided by the rendered depth buffer (G3), the
           dataset-vs-simulator camera agreement, and G1B: the SIGN of decoded depth against metric
           ground truth, which the directional clause of §6 rule 2b depends on
  loop     five episodes of LIBERO-Object under the released deployment path; the spec requires at
           least four successes before anything else is trusted (the released card reports 100.0)

  pg run infra.aws_pg.jobs.depthanchor_preflight --type g6e.2xlarge \\
     --weights models--allenai--MolmoAct2-Think-LIBERO,models--allenai--MolmoAct-7B-D-0812 \\
     --s3-prefix results/depthanchor/preflight/1 --budget-min 180
"""
from __future__ import annotations

import argparse
import json
import pathlib
import time
import traceback
from typing import Dict, List, Sequence

import numpy as np

from infra.aws_pg.jobs import _depthanchor_shared as sh
from infra.pg import depthanchor_core as core
from infra.pg import depthanchor_frames as frames_mod

ALL_STAGES = ("env", "cam", "pack", "model", "latency", "g0", "refs", "proj", "loop")
G0_FRAMES = 20
FIDELITY_FRAMES = 20
LOOP_EPISODES = 5
LOOP_SUITE = "libero_object"
CARD_TASK = ("put the white mug on the left plate and put the yellow and white mug on the right plate")
CARD_STATE = [-0.05338004603981972, 0.007029631175100803, 0.6783280968666077, 3.1407692432403564,
              0.0017593271331861615, -0.08994418382644653, 0.03878866136074066, -0.03878721222281456]


# ------------------------------------------------------------------ env
def stage_env(bank: sh.Bank) -> Dict[str, object]:
    from infra.pg import depthanchor_libero as lib
    report: Dict[str, object] = {}
    attempt = lib.install(extra_numpy=None)
    report["install_no_pin"] = attempt
    bank.stage("env", dict(report))          # banked BEFORE the smoke, so a crash leaves the install visible
    smoke = _env_smoke(lib)
    report["smoke_no_pin"] = smoke
    bank.stage("env", dict(report))
    if not smoke["ok"]:
        # Measured, not assumed: robosuite 1.4.0 predates numpy 2. The failure is printed in full and
        # banked verbatim before the pin is applied, so the reason for the pin is in the artifact.
        print("[env] simulator smoke FAILED without the numpy pin; error banked, applying numpy<2",
              flush=True)
        report["install_pinned"] = lib.install(extra_numpy="numpy<2")
        smoke = _env_smoke(lib)
        report["smoke_pinned"] = smoke
        bank.stage("env", dict(report))
        if not smoke["ok"]:
            raise RuntimeError(f"the LIBERO simulator does not run with or without the numpy pin: "
                               f"{smoke['error']}")
    import pyarrow
    import PIL
    import torch
    report["after_install"] = {"pyarrow": pyarrow.__version__, "pillow": PIL.__version__,
                              "torch": torch.__version__, "numpy": np.__version__,
                              "cuda_available": bool(torch.cuda.is_available()),
                              "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}
    if not torch.cuda.is_available():
        raise RuntimeError("no CUDA device; this job cannot run on CPU")
    return report


def _env_smoke(lib) -> Dict[str, object]:
    try:
        env, bench, task = lib.make_env("libero_spatial", 0, camera_depths=True, image_size=lib.IMAGE_SIZE)
        try:
            obs = env.reset()
            obs, _, _, _ = env.step(lib.NOOP)
            keys = sorted(k for k in obs if "image" in k or "depth" in k or "eef" in k or "gripper" in k)
            frame = lib.obs_to_frame(obs, flip=True, task=task.language)
            depth = lib.real_depth(env, obs, flip=True)
            return {"ok": True, "obs_keys": keys, "language": str(task.language),
                    "agentview_shape": list(np.asarray(frame["agentview"]).shape),
                    "state": [float(x) for x in frame["state"]],
                    "depth_min_m": float(np.min(depth)), "depth_max_m": float(np.max(depth)),
                    "n_init_states": int(len(bench.get_task_init_states(0)))}
        finally:
            env.close()
    except Exception as exc:  # the error is the measurement here; it is printed and banked, not hidden
        traceback.print_exc()
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc()[-4000:]}


# ------------------------------------------------------------------ cam
def stage_cam(bank: sh.Bank) -> Dict[str, object]:
    from infra.pg import depthanchor_libero as lib
    t0 = time.perf_counter()
    cam = lib.camera_bank()
    path = bank.artifact("camera_bank.json", cam)
    sh.push_camera_bank(path)
    first = cam["tasks"]["libero_spatial/0"]
    return {"n_tasks": len(cam["tasks"]), "seconds": time.perf_counter() - t0,
            "image_size": cam["image_size"],
            "example": {k: first[k] for k in ("suite", "task_id", "language", "K",
                                              "cam_pos_world", "view_dir_world", "znear", "zfar",
                                              "n_init_states")},
            "suites": sorted({v["suite"] for v in cam["tasks"].values()})}


# ------------------------------------------------------------------ pack
def stage_pack(bank: sh.Bank, work: pathlib.Path) -> Dict[str, object]:
    cam = json.loads((bank.out / "camera_bank.json").read_text())
    meta_dir = sh.pull_dataset_meta(work / "lds")
    meta = frames_mod.read_meta(meta_dir)
    specs = frames_mod.select_frames(meta, cam["by_language"])
    template = str(meta["info"]["data_path"])
    ep_row = {int(e): i for i, e in enumerate(meta["episodes"]["episode_index"])}
    rels = sorted({template.format(chunk_index=int(meta["episodes"]["data/chunk_index"][ep_row[s.episode]]),
                                   file_index=int(s.file_index)) for s in specs})
    print(f"[pack] {len(specs)} frames need {len(rels)} of 378 parquet files", flush=True)
    sh.pull_dataset_files(work / "lds", rels)
    pack = frames_mod.build_pack(specs, meta, work / "lds", cam)
    payload = frames_mod.save_pack(pack, bank.out / "pack")
    sh.push_pack(bank.out / "pack")
    n_target = [int(np.asarray(f["target_cells"]).size) for f in pack["frames"]]
    return {"n_frames": pack["n_frames"], "n_files_pulled": len(rels),
            "per_suite": {s: sum(1 for f in pack["frames"] if f["spec"]["suite"] == s)
                          for s in core.SUITES},
            "n_target_cells": {"min": int(min(n_target)), "median": float(np.median(n_target)),
                               "max": int(max(n_target))},
            "bg_min_distance_counts": _counts([int(f["bg_min_distance"]) for f in pack["frames"]]),
            "first_frame_ids": [f["spec"]["frame_id"] for f in pack["frames"][:6]],
            "index_entries": len(payload["index"])}


def _counts(values: Sequence[int]) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for v in values:
        out[str(v)] = out.get(str(v), 0) + 1
    return out


# ------------------------------------------------------------------ model
def stage_model(bank: sh.Bank, state: Dict[str, object]) -> Dict[str, object]:
    from infra.pg import depthanchor_model as dam
    import torch
    t0 = time.perf_counter()
    model, processor, path = dam.load_model()
    load_seconds = time.perf_counter() - t0
    actor = dam.Actor(model, processor, enable_cuda_graph=True)
    state["model"], state["processor"], state["actor"], state["model_path"] = model, processor, actor, path
    prov = dam.provenance(model, processor, path)
    gate = dam.gate_weights_readout(model)
    bank.artifact("provenance.json", {"provenance": prov, "depth_gate_weights": gate})

    # the card's own example, verbatim, as a smoke test with a banked artifact
    from PIL import Image
    frame = {"agentview": np.asarray(Image.open(path / "assets" / "sample_agentview_rgb.png").convert("RGB")),
             "wrist": np.asarray(Image.open(path / "assets" / "sample_wrist_rgb.png").convert("RGB")),
             "task": CARD_TASK, "state": np.asarray(CARD_STATE, dtype=np.float32),
             "spec": {"frame_id": "card_example", "suite": "card", "task_key": "card/0"}}
    res = actor.natural(frame, seed=0)
    _check_action_sanity(res)
    card = {"bins": res.bins.astype(int).tolist(), "n_grid_tokens": res.n_grid_tokens,
            "n_tail_tokens": res.n_tail_tokens, "seconds": res.seconds,
            "a_robot": res.a_robot.tolist(), "a_norm": res.a_norm.tolist(),
            "gate_trained": res.meta.get("gate_trained"),
            "depth_positions": res.meta.get("depth_positions"),
            "unique_codes": int(len(set(res.bins.tolist())))}
    bank.artifact("card_example.json", card)
    # the recording wrapper must be exactly invertible: unnormalize(captured) == what was returned
    stats = model._get_robot_stats()
    reconstructed = np.asarray(stats.unnormalize_action(res.a_norm, dam.NORM_TAG), dtype=np.float64)
    recording_error = float(np.max(np.abs(reconstructed - res.a_robot)))
    return {"load_seconds": load_seconds, "snapshot": str(path), "provenance": prov,
            "depth_gate_weights": gate, "card_example": {k: card[k] for k in
                ("bins", "n_grid_tokens", "n_tail_tokens", "seconds", "unique_codes",
                 "depth_positions")},
            "card_action_first_step": res.a_robot[0].tolist(),
            "recording_wrapper_max_abs_error": recording_error,
            "recording_wrapper_ok": bool(recording_error < 1e-5),
            "cuda_max_memory_gb": float(torch.cuda.max_memory_allocated() / 1e9)}


def _check_action_sanity(res) -> None:
    if res.bins.shape != (core.N_CELLS,):
        raise RuntimeError(f"the model returned {res.bins.shape} depth bins, expected {core.N_CELLS}")
    if res.a_robot.shape != (core.CHUNK, core.ACTION_DIM):
        raise RuntimeError(f"action chunk {res.a_robot.shape}, expected ({core.CHUNK},{core.ACTION_DIM})")
    if not np.all(np.isfinite(res.a_robot)) or not np.all(np.isfinite(res.a_norm)):
        raise RuntimeError("the action chunk contains a non-finite value")
    if float(np.max(np.abs(res.a_robot))) > 5.0:
        raise RuntimeError(f"action magnitude {float(np.max(np.abs(res.a_robot))):.3f} is outside any "
                           "plausible LIBERO delta-pose range; the norm tag or the state is wrong")


# ------------------------------------------------------------------ latency and determinism
def stage_latency(bank: sh.Bank, state: Dict[str, object], pack) -> Dict[str, object]:
    from infra.pg import depthanchor_model as dam
    model, processor = state["model"], state["processor"]
    frames = pack["frames"][:3]
    out: Dict[str, object] = {}
    for graph in (True, False):
        actor = dam.Actor(model, processor, enable_cuda_graph=graph)
        nat_t, inj_t = [], []
        for f in frames:
            r = actor.natural(f, seed=0)
            nat_t.append(r.seconds)
            b = r.bins
            for _ in range(3):
                inj_t.append(actor.inject(f, b, seed=0).seconds)
        out[f"cuda_graph={graph}"] = {
            "natural_seconds": [round(x, 3) for x in nat_t],
            "inject_seconds_median": float(np.median(inj_t)),
            "inject_seconds_first": float(inj_t[0]), "inject_seconds_last": float(inj_t[-1])}
    # equivalence: the graph is a performance path, not a different computation
    f = frames[0]
    a_graph = dam.Actor(model, processor, enable_cuda_graph=True)
    a_eager = dam.Actor(model, processor, enable_cuda_graph=False)
    b = a_eager.natural(f, seed=0).bins
    g = a_graph.inject(f, b, seed=0)
    e = a_eager.inject(f, b, seed=0)
    out["graph_vs_eager_max_abs_delta_norm"] = float(np.max(np.abs(g.a_norm - e.a_norm)))
    rep = a_eager.inject(f, b, seed=0)
    out["eager_repeat_max_abs_delta_norm"] = float(np.max(np.abs(rep.a_norm - e.a_norm)))
    rep_g = a_graph.inject(f, b, seed=0)
    out["graph_repeat_max_abs_delta_norm"] = float(np.max(np.abs(rep_g.a_norm - g.a_norm)))
    # the frozen consequence: which path the contrast cells run on, and how many frames get the
    # 200-call per-cell map, decided from latency BEFORE any contrast number exists (amendment A6)
    fastest = min((out[f"cuda_graph={g_}"]["inject_seconds_median"], g_) for g_ in (True, False))
    out["chosen_cuda_graph"] = bool(fastest[1]) and out["graph_vs_eager_max_abs_delta_norm"] < 1e-4
    out["per_cell_frames_per_suite"] = 5 if fastest[0] <= 0.6 else 2
    out["projected_contrast_calls"] = int(34 * 120 + 200 * 4 * out["per_cell_frames_per_suite"])
    out["projected_contrast_hours"] = round(out["projected_contrast_calls"] * fastest[0] / 3600.0, 2)
    state["actor"] = dam.Actor(model, processor, enable_cuda_graph=out["chosen_cuda_graph"])
    return out


# ------------------------------------------------------------------ G0 and the seed floor
def stage_g0(bank: sh.Bank, state: Dict[str, object], pack) -> Dict[str, object]:
    actor = state["actor"]
    rows = []
    for f in pack["frames"][:G0_FRAMES]:
        nat = actor.natural(f, seed=0)
        ref = actor.inject(f, nat.bins, seed=0)
        seeds = [actor.inject(f, nat.bins, seed=s) for s in range(1, 4)]
        rows.append({
            "frame_id": f["spec"]["frame_id"], "suite": f["spec"]["suite"],
            "g0_max_abs_delta_norm": float(np.max(np.abs(ref.a_norm - nat.a_norm))),
            "g0_delta_norm_cont": core.delta_norm_cont(nat.a_norm, ref.a_norm),
            "seed_delta_norm_cont": [core.delta_norm_cont(ref.a_norm, s.a_norm) for s in seeds],
            "natural_n_tail": nat.n_tail_tokens, "ident_n_tail": ref.n_tail_tokens,
            "unique_codes": int(len(set(nat.bins.tolist()))),
            "gate_trained_mean": (None if ref.meta.get("gate_trained") is None
                                  else float(np.mean(ref.meta["gate_trained"]))),
        })
    worst = max(r["g0_max_abs_delta_norm"] for r in rows)
    g0 = core.gate_g0(worst, len(rows))
    seed_floor = [float(np.mean(r["seed_delta_norm_cont"])) for r in rows]
    bank.artifact("g0_rows.json", rows)
    return {"gate_G0": g0.as_dict(), "worst_max_abs_delta_norm": worst,
            "seed_floor_median": float(np.median(seed_floor)),
            "seed_floor_min": float(np.min(seed_floor)),
            "seed_floor_is_nonzero": bool(np.min(seed_floor) > 0),
            "n_frames": len(rows),
            "tail_token_counts": _counts([r["ident_n_tail"] for r in rows]),
            "natural_tail_token_counts": _counts([r["natural_n_tail"] for r in rows])}


# ------------------------------------------------------------------ the depth references
def stage_refs(bank: sh.Bank, state: Dict[str, object], pack) -> Dict[str, object]:
    from infra.pg import depthanchor_model as dam
    refs = dam.load_depth_refs()
    state["refs"] = refs
    t0 = time.perf_counter()
    ladder = refs.code_ladder()
    state["ladder"] = ladder
    ladder_path = bank.artifact("code_ladder.json", {"d_primary": ladder.d_primary.tolist(),
                                                     "d_local": ladder.d_local.tolist(),
                                                     "order": ladder.order.tolist(),
                                                     "median_code": ladder.median_code})
    sh.push_json(ladder_path, f"{sh.S3_LADDER}/code_ladder.json")
    gap = np.abs(ladder.d_primary - ladder.d_local)
    noise = float(np.median(gap))
    sorted_d = ladder.d_primary[ladder.order]
    left = np.concatenate([[np.inf], np.abs(np.diff(sorted_d))])
    right = np.concatenate([np.abs(np.diff(sorted_d)), [np.inf]])
    sep = np.minimum(left, right)
    n_distinct = int(np.sum(sep > noise))
    g2 = core.gate_g2(n_distinct, noise)

    actor = state["actor"]
    rows = []
    for f in pack["frames"][:FIDELITY_FRAMES]:
        nat = actor.natural(f, seed=0)
        ref_bins = refs.reference_bins(f["agentview"])
        decoded = refs.cell_depths(nat.bins)
        da2 = refs.depth_anything_map(f["agentview"])
        da2_cells = _cell_means(da2)
        shuffled = refs.cell_depths(core.edit_shuffle(nat.bins,
                                                      core.rng_for("g1shuffle", f["spec"]["frame_id"]),
                                                      ladder).bins)
        rows.append({
            "frame_id": f["spec"]["frame_id"], "suite": f["spec"]["suite"],
            "spearman_decoded_vs_da2": core.spearman(decoded, da2_cells),
            "spearman_shuffled": core.spearman(shuffled, da2_cells),
            "spearman_reference_vs_da2": core.spearman(refs.cell_depths(ref_bins), da2_cells),
            "bin_agreement": float(np.mean(nat.bins == ref_bins)),
            "reference_bins": ref_bins.astype(int).tolist(),
            "model_bins": nat.bins.astype(int).tolist(),
        })
    med = float(np.median([r["spearman_decoded_vs_da2"] for r in rows]))
    p95 = float(np.percentile([r["spearman_shuffled"] for r in rows], 95))
    g1 = core.gate_g1(med, p95, len(rows))
    bank.artifact("fidelity_rows.json", rows)
    return {"gate_G1": g1.as_dict(), "gate_G2": g2.as_dict(),
            "ladder_seconds": time.perf_counter() - t0,
            "ladder_range": [float(ladder.d_primary.min()), float(ladder.d_primary.max())],
            "ladder_placement_noise_median": noise, "ladder_codes_distinct": n_distinct,
            "median_spearman_decoded_vs_da2": med, "shuffled_p95": p95,
            "median_bin_agreement": float(np.median([r["bin_agreement"] for r in rows])),
            "median_spearman_reference_vs_da2": float(np.median(
                [r["spearman_reference_vs_da2"] for r in rows])),
            "n_frames": len(rows),
            "fidelity_per_frame": [{k: r[k] for k in ("frame_id", "suite",
                                                      "spearman_decoded_vs_da2", "spearman_shuffled",
                                                      "bin_agreement")} for r in rows]}


def _cell_means(image: np.ndarray) -> np.ndarray:
    """A full-resolution map reduced to the 10x10 grid the depth codes live on."""
    img = np.asarray(image, dtype=np.float64)
    h, w = img.shape[:2]
    if h % core.GRID or w % core.GRID:
        yi = (np.arange(core.GRID) * h / core.GRID).astype(int)
        xi = (np.arange(core.GRID) * w / core.GRID).astype(int)
        ys = np.append(yi, h)
        xs = np.append(xi, w)
        return np.array([[img[ys[r]:ys[r + 1], xs[c]:xs[c + 1]].mean() for c in range(core.GRID)]
                         for r in range(core.GRID)]).reshape(-1)
    return img.reshape(core.GRID, h // core.GRID, core.GRID, w // core.GRID).mean(axis=(1, 3)).reshape(-1)


# ------------------------------------------------------------------ projection, orientation, polarity
def stage_proj(bank: sh.Bank, state: Dict[str, object], pack) -> Dict[str, object]:
    from infra.pg import depthanchor_libero as lib
    cam = json.loads((bank.out / "camera_bank.json").read_text())
    probes = {}
    for key in ("libero_spatial/0", "libero_object/0"):
        entry = cam["tasks"][key]
        probes[key] = lib.probe_orientation(entry["suite"], entry["task_id"], entry, n_frames=20)
    med = {v: float(np.median([probes[k][v]["median_error_m"] for k in probes])) for v in
           ("flip", "noflip", "wrong_camera")}
    flip = med["flip"] <= med["noflip"]
    chosen = "flip" if flip else "noflip"
    g3 = core.gate_g3(med[chosen], med["wrong_camera"])
    exactly_one = (min(med["flip"], med["noflip"]) <= 0.03 < max(med["flip"], med["noflip"]))

    # dataset vs simulator: does the offline pack share the camera the bank was read from?
    agreement = []
    for key in sorted({f["spec"]["task_key"] for f in pack["frames"]})[:3]:
        entry = cam["tasks"][key]
        mine = [f for f in pack["frames"] if f["spec"]["task_key"] == key][:2]
        agreement.append(_dataset_agreement(lib, entry, mine, flip=flip))

    # G1B: the SIGN and the fidelity of decoded depth against metric ground truth
    polarity = _polarity(lib, state, cam["tasks"]["libero_object/0"], flip=flip)
    bank.artifact("projection_probes.json", {"probes": probes, "agreement": agreement,
                                             "polarity": polarity})
    # The orientation is a convention every later cell must use; bank it beside the camera bank so a
    # later session cannot pick the other one and mirror the whole grid.
    orient = bank.artifact("orientation.json", {
        "chosen_orientation": chosen, "median_error_m": med, "gate_G3": g3.as_dict(),
        "decoded_is_disparity_higher_is_nearer": polarity.get("decoded_is_disparity_higher_is_nearer"),
        "median_spearman_decoded_vs_truth_m": polarity.get("median_spearman_decoded_vs_truth_m")})
    sh.s3("cp", str(orient), f"{sh.S3_CAMERA}/orientation.json")
    return {"gate_G3": g3.as_dict(), "median_error_m": med, "chosen_orientation": chosen,
            "exactly_one_orientation_passes": bool(exactly_one),
            "dataset_agreement": [{k: v for k, v in a.items() if k != "per_init_state"}
                                  for a in agreement],
            "polarity": {k: v for k, v in polarity.items() if k != "per_frame"}}


def _dataset_agreement(lib, entry, frames, *, flip: bool) -> Dict[str, object]:
    """Render every init state of the task and find the one that matches each dataset episode's own
    first frame. A true match is a correlation near 1 for exactly one init state and one orientation;
    that is what licenses using the banked camera matrix on the offline frames."""
    env, bench, task = lib.make_env(entry["suite"], entry["task_id"], camera_depths=False,
                                    image_size=lib.IMAGE_SIZE)
    out: Dict[str, object] = {"task_key": f"{entry['suite']}/{entry['task_id']}", "episodes": []}
    try:
        init_states = bench.get_task_init_states(entry["task_id"])
        rendered = []
        for i in range(len(init_states)):
            env.reset()
            obs = env.set_init_state(init_states[i])
            obs, _, _, _ = env.step(lib.NOOP)
            rendered.append((np.asarray(obs["agentview_image"])[::-1].copy(),
                             np.asarray(obs["agentview_image"]).copy(),
                             lib.obs_to_frame(obs, flip=flip, task=task.language)["state"]))
        for f in frames:
            ds = np.asarray(f["first_agentview"], dtype=np.float64)
            corr_flip = [lib._corr(r[0], ds) for r in rendered]
            corr_noflip = [lib._corr(r[1], ds) for r in rendered]
            best = int(np.argmax(corr_flip))
            out["episodes"].append({
                "frame_id": f["spec"]["frame_id"], "episode": f["spec"]["episode"],
                "best_init_state": best, "best_corr_flip": float(corr_flip[best]),
                "best_corr_noflip": float(max(corr_noflip)),
                "second_best_corr_flip": float(sorted(corr_flip)[-2]),
                "state_max_abs_diff": float(np.max(np.abs(
                    np.asarray(rendered[best][2], dtype=np.float64)
                    - np.asarray(f["first_state"], dtype=np.float64)))),
            })
    finally:
        env.close()
    return out


def _polarity(lib, state: Dict[str, object], entry, *, flip: bool) -> Dict[str, object]:
    """G1B. On simulator frames, where the depth is known in metres: the rank correlation between the
    model's decoded per-cell depth and metric ground truth. A NEGATIVE correlation means the decoded
    scale is a disparity (higher = nearer), which is the convention the directional predictor assumes;
    a positive one means it is a distance and the predictor's sign flips. Recorded before any
    directional number exists."""
    actor, refs = state["actor"], state.get("refs")
    if refs is None:
        return {"measured": False, "why": "the depth references are not loaded (stage refs skipped)"}
    env, bench, task = lib.make_env(entry["suite"], entry["task_id"], camera_depths=True,
                                    image_size=lib.IMAGE_SIZE)
    rows = []
    try:
        init_states = bench.get_task_init_states(entry["task_id"])
        for i in range(3):
            env.reset()
            obs = env.set_init_state(init_states[i])
            for _ in range(lib.SETTLE_STEPS):
                obs, _, _, _ = env.step(lib.NOOP)
            frame = lib.obs_to_frame(obs, flip=flip, task=task.language)
            frame["spec"] = {"frame_id": f"sim:{entry['suite']}/{entry['task_id']}:{i}",
                             "suite": entry["suite"], "task_key": f"{entry['suite']}/{entry['task_id']}"}
            res = actor.natural(frame, seed=0)
            decoded = refs.cell_depths(res.bins)
            truth = _cell_means(lib.real_depth(env, obs, flip=flip))
            da2 = _cell_means(refs.depth_anything_map(frame["agentview"]))
            rows.append({"frame_id": frame["spec"]["frame_id"],
                         "spearman_decoded_vs_truth_m": core.spearman(decoded, truth),
                         "spearman_da2_vs_truth_m": core.spearman(da2, truth),
                         "truth_range_m": [float(truth.min()), float(truth.max())],
                         "decoded_range": [float(decoded.min()), float(decoded.max())]})
    finally:
        env.close()
    rho = float(np.median([r["spearman_decoded_vs_truth_m"] for r in rows]))
    return {"measured": True, "median_spearman_decoded_vs_truth_m": rho,
            "median_spearman_da2_vs_truth_m": float(np.median(
                [r["spearman_da2_vs_truth_m"] for r in rows])),
            "decoded_is_disparity_higher_is_nearer": bool(rho < 0),
            "predictor_sign_as_registered": bool(rho < 0),
            "per_frame": rows}


# ------------------------------------------------------------------ the closed-loop known number
def stage_loop(bank: sh.Bank, state: Dict[str, object]) -> Dict[str, object]:
    from infra.pg import depthanchor_libero as lib
    flip = _orientation_flip(bank, state)
    actor = _need(state, "actor", "model")
    policy = lib.ArmNormal()
    rows = []
    for ep in range(LOOP_EPISODES):
        r = lib.rollout(actor, LOOP_SUITE, task_id=ep, episode=0, policy=policy, flip=flip,
                        max_steps=lib.HORIZON[LOOP_SUITE])
        rows.append(r.as_record())
        print(f"[loop] {LOOP_SUITE} task {ep}: success={r.success} steps={r.n_steps} "
              f"{r.seconds:.0f}s", flush=True)
        bank.stage("loop_partial", {"rows": [{k: v for k, v in x.items()
                                             if k not in ("eef_path", "bins_per_call",
                                                          "gate_per_call")} for x in rows]})
    n_ok = sum(1 for r in rows if r["success"])
    bank.artifact("loop_rows.json", rows)
    return {"suite": LOOP_SUITE, "episodes": LOOP_EPISODES, "successes": n_ok,
            "required": 4, "pass": bool(n_ok >= 4),
            "published_card_rate": 100.0,
            "seconds_per_episode": [round(r["seconds"], 1) for r in rows],
            "steps": [r["n_steps"] for r in rows],
            "calls": [r["meta"]["calls"] for r in rows],
            "cells_regenerated_median": float(np.median(
                [np.median([c for c in _regen(r)]) if _regen(r) else np.nan for r in rows])),
            "done_vs_check_agree": [r["meta"].get("agree") for r in rows]}


def _need(state: Dict[str, object], key: str, stage: str):
    if key not in state:
        raise RuntimeError(f"this stage needs `{key}`, which stage `{stage}` produces; run it in the "
                           f"same invocation (--stages ...,{stage},...)")
    return state[key]


def _orientation_flip(bank: sh.Bank, state: Dict[str, object]) -> bool:
    """The image orientation is never defaulted: it comes from this job's own G3 probe, or from the
    banked artifact a previous invocation pushed. Guessing it would mirror the depth grid."""
    if "flip" in state:
        return bool(state["flip"])
    local = bank.out / "orientation.json"
    if not local.is_file():
        if not sh.s3_exists(f"{sh.S3_CAMERA}/orientation.json"):
            raise RuntimeError("no banked image orientation; run the `proj` stage first")
        sh.s3("cp", f"{sh.S3_CAMERA}/orientation.json", str(local))
    chosen = json.loads(local.read_text())["chosen_orientation"]
    state["flip"] = chosen == "flip"
    return bool(state["flip"])


def _regen(record) -> List[int]:
    bins = record.get("bins_per_call") or []
    out = []
    for a, b in zip(bins, bins[1:]):
        out.append(int(np.sum(np.asarray(a) != np.asarray(b))))
    return out


# ------------------------------------------------------------------ main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--stages", default=",".join(ALL_STAGES))
    ap.add_argument("--work", default="/work/depthanchor")
    args = ap.parse_args()
    out = pathlib.Path(args.out)
    work = pathlib.Path(args.work)
    work.mkdir(parents=True, exist_ok=True)
    stages = [s.strip() for s in args.stages.split(",") if s.strip()]
    for s in stages:
        if s not in ALL_STAGES:
            raise ValueError(f"unknown stage {s!r}; known: {ALL_STAGES}")
    bank = sh.Bank(out, "preflight")
    bank.top("stages_requested", stages)
    state: Dict[str, object] = {}
    pack = None

    if "env" in stages:
        bank.stage("env", stage_env(bank))
    if "cam" in stages:
        bank.stage("cam", stage_cam(bank))
    if not (out / "camera_bank.json").is_file() and any(s in stages for s in ("pack", "proj")):
        sh.pull_camera_bank(out)
    if "pack" in stages:
        bank.stage("pack", stage_pack(bank, work))
    if any(s in stages for s in ("latency", "g0", "refs", "proj")):
        pack_dir = out / "pack"
        if not (pack_dir / "frames_index.json").is_file():
            sh.pull_pack(pack_dir)
        pack = frames_mod.load_pack(pack_dir)
    if "model" in stages:
        bank.stage("model", stage_model(bank, state))
    if "latency" in stages:
        bank.stage("latency", stage_latency(bank, state, pack))
    if "g0" in stages:
        bank.stage("g0", stage_g0(bank, state, pack))
    if "refs" in stages:
        bank.stage("refs", stage_refs(bank, state, pack))
    if "proj" in stages:
        proj = stage_proj(bank, state, pack)
        state["flip"] = proj["chosen_orientation"] == "flip"
        bank.stage("proj", proj)
    if "loop" in stages:
        bank.stage("loop", stage_loop(bank, state))

    verdict = _verdict(bank.payload["stages"])
    bank.top("verdict", verdict)
    print(json.dumps(verdict, indent=1), flush=True)
    if not verdict["ready_for_gates"]:
        raise SystemExit(f"preflight is not ready for the gate session: {verdict['blockers']}")


def _verdict(stages: Dict[str, object]) -> Dict[str, object]:
    """The verdict reads its gates, and says which of them are missing rather than assuming they passed."""
    blockers: List[str] = []
    checks: Dict[str, object] = {}
    g0 = (stages.get("g0") or {}).get("gate_G0", {}).get("verdict")
    checks["G0"] = g0
    if g0 != "pass":
        blockers.append(f"G0 is {g0}")
    if "g0" in stages and not stages["g0"].get("seed_floor_is_nonzero"):
        blockers.append("the seed floor is zero on some frame: the flow sampler is not being reseeded")
    for name in ("G1", "G2"):
        v = (stages.get("refs") or {}).get(f"gate_{name}", {}).get("verdict")
        checks[name] = v
        if v is None:
            blockers.append(f"{name} not measured")
    proj = stages.get("proj") or {}
    g3 = proj.get("gate_G3", {}).get("verdict")
    checks["G3"] = g3
    if g3 != "pass":
        blockers.append(f"G3 is {g3}")
    checks["exactly_one_orientation_passes"] = proj.get("exactly_one_orientation_passes")
    if proj and not proj.get("exactly_one_orientation_passes"):
        blockers.append("the projection check does not separate the two image orientations, so the "
                        "depth grid's vertical convention is undetermined")
    checks["polarity_decoded_is_disparity"] = (proj.get("polarity") or {}).get(
        "decoded_is_disparity_higher_is_nearer")
    loop = stages.get("loop") or {}
    checks["loop_successes"] = loop.get("successes")
    if loop and not loop.get("pass"):
        blockers.append(f"the released deployment path scored {loop.get('successes')}/"
                        f"{loop.get('episodes')} on {loop.get('suite')}, below the required 4")
    model = stages.get("model") or {}
    checks["recording_wrapper_ok"] = model.get("recording_wrapper_ok")
    if model and not model.get("recording_wrapper_ok"):
        blockers.append("the normalized-action recording wrapper is not invertible")
    lat = stages.get("latency") or {}
    checks["graph_vs_eager_max_abs_delta_norm"] = lat.get("graph_vs_eager_max_abs_delta_norm")
    checks["chosen_cuda_graph"] = lat.get("chosen_cuda_graph")
    checks["per_cell_frames_per_suite"] = lat.get("per_cell_frames_per_suite")
    return {"ready_for_gates": not blockers, "blockers": blockers, "checks": checks}


if __name__ == "__main__":
    main()
