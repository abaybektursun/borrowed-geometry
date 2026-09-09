"""DEPTHANCHOR frame pack — the 120 offline frames, fixed by seed before any cell runs.

`allenai/MolmoAct2-LIBERO-Dataset` is a LeRobot v3 dataset: 1,693 episodes / 273,465 frames in 378
parquet files, images as encoded bytes in a `struct<bytes, path>` column, `observation.state` an 8-vector
and `action` a 7-vector (`meta/info.json`). This module turns it into one small, self-describing pack —
frames, task strings, states, the next ten recorded end-effector positions, the target and background
cells, the camera matrix each frame's projection used — so every later cell reads a 15 MB artifact
instead of 24 GB of parquet, and so the frame list is a banked object that cannot drift between cells.

WHY THE FRAME LIST IS FIXED FIRST (spec §3): the released fine-tune trained on the full LIBERO mixture,
so no frame is truly held out. What is held out is OUR CHOICES: the list is drawn from one master seed
before any Δ is computed and is never reselected. The pack records the draw so a reader can check it.

The two assumptions this module makes about the parquet layout are both CHECKED per frame, not trusted:
  * a file's global row offset is the smallest `dataset_from_index` among the episodes assigned to it
    (`meta/episodes`), so local row = global row − offset;
  * a frame's identity is `(episode_index, frame_index)`.
After reading a row, `_read_rows` asserts the row it got carries exactly the episode and frame index it
asked for. A wrong offset therefore raises instead of silently packing someone else's picture.
"""
from __future__ import annotations

import io
import json
import pathlib
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np

from infra.pg import depthanchor_core as core

N_PER_SUITE = 30
MAX_PER_EPISODE = 3
FUTURE_STEPS = 10          # "the next 10 recorded steps" (spec §2)
PACK_VERSION = "v1"
ARRAY_KEYS = ("agentview", "wrist", "state", "action", "future_eef", "future_uv", "future_depth",
              "target_cells", "bg_cells", "axis_into_scene", "first_agentview", "first_state")


@dataclass
class FrameSpec:
    frame_id: str
    suite: str
    task_key: str            # "<suite>/<task_id>" into the camera bank
    task_index: int
    language: str
    episode: int
    frame_index: int
    file_index: int
    global_row: int
    episode_length: int

    def as_dict(self) -> Dict[str, object]:
        return {k: getattr(self, k) for k in
                ("frame_id", "suite", "task_key", "task_index", "language", "episode",
                 "frame_index", "file_index", "global_row", "episode_length")}


# ------------------------------------------------------------------ metadata
def read_meta(meta_dir: pathlib.Path) -> Dict[str, object]:
    import pyarrow.parquet as pq
    meta_dir = pathlib.Path(meta_dir)
    info = json.loads((meta_dir / "info.json").read_text())
    tasks = pq.read_table(meta_dir / "tasks.parquet").to_pydict()
    ep_files = sorted((meta_dir / "episodes").rglob("*.parquet"))
    if not ep_files:
        raise FileNotFoundError(f"no episode metadata under {meta_dir / 'episodes'}")
    cols = ["episode_index", "data/chunk_index", "data/file_index", "dataset_from_index",
            "dataset_to_index", "tasks", "length"]
    eps = pq.read_table(ep_files[0], columns=cols).to_pydict()
    for extra in ep_files[1:]:
        more = pq.read_table(extra, columns=cols).to_pydict()
        for k in cols:
            eps[k].extend(more[k])
    n = len(eps["episode_index"])
    if n != int(info["total_episodes"]):
        raise RuntimeError(f"episode metadata has {n} rows, info.json says {info['total_episodes']}")
    file_offset: Dict[int, int] = {}
    for i in range(n):
        fi = int(eps["data/file_index"][i])
        g0 = int(eps["dataset_from_index"][i])
        file_offset[fi] = g0 if fi not in file_offset else min(file_offset[fi], g0)
    return {"info": info, "tasks": tasks, "episodes": eps, "file_offset": file_offset}


def data_path(data_root: pathlib.Path, chunk_index: int, file_index: int,
              template: str) -> pathlib.Path:
    return pathlib.Path(data_root) / template.format(chunk_index=int(chunk_index),
                                                     file_index=int(file_index))


# ------------------------------------------------------------------ the draw
def select_frames(meta: Dict[str, object], suite_of_language: Dict[str, str],
                  n_per_suite: int = N_PER_SUITE, max_per_episode: int = MAX_PER_EPISODE
                  ) -> List[FrameSpec]:
    """One frame list, drawn from the master seed. Per suite: shuffle that suite's episodes, take up to
    `max_per_episode` frames from each in a shuffled order until the quota is met. A frame is eligible
    only if `FUTURE_STEPS` further recorded steps exist in its episode, because the target cells are
    defined by them."""
    eps = meta["episodes"]
    by_suite: Dict[str, List[int]] = {s: [] for s in core.SUITES}
    unmatched = set()
    for i in range(len(eps["episode_index"])):
        task_list = eps["tasks"][i]
        language = str(task_list[0]) if task_list else ""
        key = _norm(language)
        if key not in suite_of_language:
            unmatched.add(language)
            continue
        suite = suite_of_language[key].split("/")[0]
        by_suite.setdefault(suite, []).append(i)
    if unmatched:
        raise RuntimeError(f"{len(unmatched)} dataset task strings matched no LIBERO task: "
                           f"{sorted(unmatched)[:3]}")
    out: List[FrameSpec] = []
    for suite in core.SUITES:
        rows = by_suite.get(suite, [])
        if not rows:
            raise RuntimeError(f"no episodes found for suite {suite}")
        rng = core.rng_for("frames", suite)
        order = rng.permutation(len(rows))
        taken = 0
        for oi in order:
            i = rows[int(oi)]
            length = int(eps["length"][i])
            eligible = length - FUTURE_STEPS
            if eligible <= 0:
                continue
            picks = rng.choice(eligible, size=min(max_per_episode, eligible, n_per_suite - taken),
                               replace=False)
            for f in sorted(int(x) for x in np.atleast_1d(picks)):
                language = str(eps["tasks"][i][0])
                task_key = suite_of_language[_norm(language)]
                out.append(FrameSpec(
                    frame_id=f"{suite}:e{int(eps['episode_index'][i])}:f{f}",
                    suite=suite, task_key=task_key,
                    task_index=int(_task_index(meta, language)), language=language,
                    episode=int(eps["episode_index"][i]), frame_index=f,
                    file_index=int(eps["data/file_index"][i]),
                    global_row=int(eps["dataset_from_index"][i]) + f,
                    episode_length=length))
                taken += 1
            if taken >= n_per_suite:
                break
        if taken != n_per_suite:
            raise RuntimeError(f"suite {suite}: drew {taken} frames, wanted {n_per_suite}")
    return out


def _norm(text: str) -> str:
    return " ".join(str(text).replace("_", " ").lower().split()).strip(" .")


def _task_index(meta: Dict[str, object], language: str) -> int:
    tasks = meta["tasks"]
    for ti, t in zip(tasks["task_index"], tasks["task"]):
        if _norm(t) == _norm(language):
            return int(ti)
    raise KeyError(f"task string not in meta/tasks.parquet: {language!r}")


# ------------------------------------------------------------------ reading rows
def _read_rows(path: pathlib.Path, wanted: Sequence[Tuple[int, int, int]]) -> Dict[Tuple[int, int], Dict[str, object]]:
    """`wanted` = (local_row, episode_index, frame_index). Only the row groups that contain a wanted
    row are materialized — the image columns are ~50 MB per row group per camera, so reading the whole
    file for three frames would cost a hundred times what it needs to."""
    import pyarrow.parquet as pq
    pf = pq.ParquetFile(str(path))
    cols = ["observation.images.image", "observation.images.wrist_image", "observation.state",
            "action", "frame_index", "episode_index", "index", "task_index"]
    by_group: Dict[int, List[Tuple[int, int, int]]] = {}
    offsets = []
    off = 0
    for rg in range(pf.num_row_groups):
        offsets.append(off)
        off += pf.metadata.row_group(rg).num_rows
    total = off
    for row, ep, fi in wanted:
        if not (0 <= row < total):
            raise IndexError(f"{path.name}: local row {row} outside 0..{total - 1}")
        rg = int(np.searchsorted(offsets, row, side="right") - 1)
        by_group.setdefault(rg, []).append((row, ep, fi))
    out: Dict[Tuple[int, int], Dict[str, object]] = {}
    for rg, items in sorted(by_group.items()):
        table = pf.read_row_group(rg, columns=cols)
        base = offsets[rg]
        for row, ep, fi in items:
            local = row - base
            rec = {c: table.column(c)[local].as_py() for c in cols}
            if int(rec["episode_index"]) != int(ep) or int(rec["frame_index"]) != int(fi):
                raise RuntimeError(
                    f"{path.name} row {row}: expected episode {ep} frame {fi}, found episode "
                    f"{rec['episode_index']} frame {rec['frame_index']} — the file offset assumption "
                    "in read_meta is wrong and no frame from this pack is trustworthy")
            out[(int(ep), int(fi))] = rec
    return out


def _decode_image(cell: Dict[str, object]) -> np.ndarray:
    from PIL import Image
    raw = cell["bytes"] if isinstance(cell, dict) else cell
    if raw is None:
        raise ValueError("image cell has no bytes")
    img = Image.open(io.BytesIO(raw)).convert("RGB")
    return np.asarray(img, dtype=np.uint8)


# ------------------------------------------------------------------ the pack, in two passes
def read_frames(specs: Sequence[FrameSpec], meta: Dict[str, object],
                data_root: pathlib.Path) -> List[Dict[str, object]]:
    """Pass one: read every selected frame, its next `FUTURE_STEPS` recorded states, and its episode's
    first frame. No projection here — the projection convention is decided by gate G3 and the
    dataset-agreement probe, and the probe needs these images, so the two passes cannot be one."""
    eps = meta["episodes"]
    ep_row = {int(e): i for i, e in enumerate(eps["episode_index"])}
    template = str(meta["info"]["data_path"])
    offset = meta["file_offset"]
    wanted: Dict[Tuple[int, int], List[Tuple[int, int, int]]] = {}
    for s in specs:
        i = ep_row[s.episode]
        key = (int(eps["data/chunk_index"][i]), s.file_index)
        local = s.global_row - int(offset[s.file_index])
        wanted.setdefault(key, []).append((local, s.episode, s.frame_index))
        for step in range(1, FUTURE_STEPS + 1):
            wanted[key].append((local + step, s.episode, s.frame_index + step))
        first_local = int(eps["dataset_from_index"][i]) - int(offset[s.file_index])
        wanted[key].append((first_local, s.episode, 0))
    rows: Dict[Tuple[int, int], Dict[str, object]] = {}
    for key, items in wanted.items():
        rows.update(_read_rows(data_path(data_root, key[0], key[1], template), sorted(set(items))))
    frames: List[Dict[str, object]] = []
    for s in specs:
        rec = rows[(s.episode, s.frame_index)]
        first = rows[(s.episode, 0)]
        future = np.stack([np.asarray(rows[(s.episode, s.frame_index + k)]["observation.state"],
                                      dtype=np.float64)[0:3] for k in range(1, FUTURE_STEPS + 1)])
        frames.append({
            "spec": s.as_dict(),
            "agentview": _decode_image(rec["observation.images.image"]),
            "wrist": _decode_image(rec["observation.images.wrist_image"]),
            "first_agentview": _decode_image(first["observation.images.image"]),
            "first_state": np.asarray(first["observation.state"], dtype=np.float32),
            "task": s.language,
            "state": np.asarray(rec["observation.state"], dtype=np.float64).astype(np.float32),
            "action": np.asarray(rec["action"], dtype=np.float32),
            "future_eef": future.astype(np.float32)})
    return frames


def attach_cells(frames: List[Dict[str, object]], camera_bank: Dict[str, object], *,
                 opengl: bool, v_flip: bool) -> Dict[str, object]:
    """Pass two: project each frame's future end-effector path with the convention gate G3 chose, derive
    the target cells and their count-matched background, and derive the viewing axis from the SAME
    convention. Two per-frame assertions, because a silent sign error here mirrors the whole study:
    every projected point must be in front of the camera, and the viewing axis must point from the camera
    towards the path it just projected."""
    image_size = int(camera_bank["image_size"])
    for f in frames:
        spec = f["spec"]
        cam = camera_bank["tasks"][spec["task_key"]]
        R = np.asarray(cam["R_world_to_cam"], dtype=np.float64)
        t = np.asarray(cam["cam_pos_world"], dtype=np.float64)
        future = np.asarray(f["future_eef"], dtype=np.float64)
        uv, z = core.camera_project(np.asarray(cam["K"]), R, t, future, opengl=opengl)
        if not np.all(np.isfinite(z)) or float(np.min(z)) <= 0:
            raise RuntimeError(f"{spec['frame_id']}: the future end-effector path projects behind the "
                               f"camera under the chosen convention (min depth {float(np.min(z)):.3f} m)")
        axis = core.axis_into_scene(R, opengl=opengl)
        towards = np.asarray(future.mean(axis=0)) - t
        if float(axis @ towards) <= 0:
            raise RuntimeError(f"{spec['frame_id']}: the viewing axis points away from the scene "
                               f"(axis·(path − camera) = {float(axis @ towards):.3f}); the sign "
                               "convention and the banked extrinsics disagree")
        hit = core.cells_from_pixels(uv, (image_size, image_size), v_flip=v_flip)
        if hit.size == 0:
            raise RuntimeError(f"{spec['frame_id']}: the whole future end-effector path projects "
                               "outside the agentview image")
        target = core.dilate_cells(hit, radius=1)
        bg, bg_distance = core.background_cells(target, int(target.size),
                                                core.rng_for("bg", spec["frame_id"]))
        f.update({"future_uv": uv.astype(np.float32), "future_depth": z.astype(np.float32),
                  "target_cells": target.astype(np.int64), "bg_cells": np.asarray(bg, dtype=np.int64),
                  "bg_min_distance": int(bg_distance),
                  "axis_into_scene": axis, "camera": cam})
    return {"version": PACK_VERSION, "n_frames": len(frames), "image_size": image_size,
            "master_seed": core.MASTER_SEED, "future_steps": FUTURE_STEPS, "frames": frames,
            "projection_opengl": bool(opengl), "projection_v_flip": bool(v_flip)}


def build_pack(specs: Sequence[FrameSpec], meta: Dict[str, object], data_root: pathlib.Path,
               camera_bank: Dict[str, object], opengl: bool = True,
               v_flip: bool = False) -> Dict[str, object]:
    """The two passes together, for callers that already know the convention (the dry run)."""
    return attach_cells(read_frames(specs, meta, data_root), camera_bank, opengl=opengl,
                        v_flip=v_flip)


def save_pack(pack: Dict[str, object], out_dir: pathlib.Path) -> Dict[str, object]:
    """One npz for the arrays, one json for everything a human should be able to read without numpy."""
    out_dir = pathlib.Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    arrays: Dict[str, np.ndarray] = {}
    index: List[Dict[str, object]] = []
    for i, f in enumerate(pack["frames"]):
        for key in ARRAY_KEYS:
            arrays[f"{i}:{key}"] = np.asarray(f[key])
        index.append({**f["spec"], "task": f["task"], "bg_min_distance": f["bg_min_distance"],
                      "n_target_cells": int(np.asarray(f["target_cells"]).size),
                      "camera": f["camera"]})
    np.savez_compressed(out_dir / "frames.npz", **arrays)
    payload = {"version": pack["version"], "n_frames": pack["n_frames"],
               "image_size": pack["image_size"], "master_seed": pack["master_seed"],
               "future_steps": pack["future_steps"],
               "projection_opengl": pack.get("projection_opengl"),
               "projection_v_flip": pack.get("projection_v_flip"), "index": index}
    (out_dir / "frames_index.json").write_text(json.dumps(payload, indent=1))
    return payload


def load_pack(pack_dir: pathlib.Path) -> Dict[str, object]:
    pack_dir = pathlib.Path(pack_dir)
    payload = json.loads((pack_dir / "frames_index.json").read_text())
    arrays = np.load(pack_dir / "frames.npz")
    frames = []
    for i, entry in enumerate(payload["index"]):
        f = {"spec": entry, "task": entry["task"], "camera": entry["camera"],
             "bg_min_distance": entry["bg_min_distance"]}
        for key in ARRAY_KEYS:
            f[key] = arrays[f"{i}:{key}"]
        frames.append(f)
    payload["frames"] = frames
    return payload
