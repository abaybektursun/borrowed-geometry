#!/usr/bin/env python3
"""DEPTHOPEN — fill the results document and the §11 prediction grid from the banked artifacts.

Nothing here recomputes science: every number is read from a `metrics.json` written by a job, and the only
computation is SPEC §6's frozen rules, which live in `infra/pg/depthopen_rules.py` and were gated on
planted numbers before any arm ran. Each row carries the artifact it came from.

    .pgvenv/bin/python scripts/depthopen_report.py --results studies/depthopen/results
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
from typing import Dict, List, Optional

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from infra.pg import depthopen_rules as rules      # noqa: E402
from infra.pg import depthopen_train as dt         # noqa: E402

ARM_ORDER = ("A0", "A1", "A2", "A3", "A4")
# §2's equal-budget comparison. A0 also has a doubled-budget diagnostic attempt (5,200 steps) that exists
# only to test G-known's failure clause; reading it as "the A0 row" would compare arms at unequal steps.
CANONICAL_STEPS = 2600


def _attempts(root: pathlib.Path) -> List[Dict[str, object]]:
    """Every attempt under `root` that carries a metrics.json, in attempt order.

    All of them, not just the last: SPEC §5 banks the released checkpoint's run-to-run flip rate from TWO
    runs of the same cell, and an earlier draft of this function kept only the newest, which made the
    noise floor unmeasurable and rule 3 unable to fire. The offline gate caught it.
    """
    out: List[Dict[str, object]] = []
    for attempt in sorted(root.glob("*"), key=lambda p: (len(p.name), p.name)):
        m = attempt / "out" / "metrics.json"
        if m.is_file():
            payload = json.loads(m.read_text())
            payload["_artifact"] = str(m.relative_to(root.parents[1]))
            out.append(payload)
    return out


def _latest(root: pathlib.Path) -> Optional[Dict[str, object]]:
    got = _attempts(root)
    return got[-1] if got else None


def load_cells(results: pathlib.Path) -> Dict[str, object]:
    """Every cell this study banks, by name, newest attempt each."""
    cells: Dict[str, object] = {}
    for name in ("data", "smoke"):
        d = results / name
        if d.is_dir():
            cells[name] = _latest(d)
    for group, key in (("arm", "arm"), ("r4", "r4")):
        base = results / group
        if base.is_dir():
            for arm_dir in sorted(base.glob("*")):
                attempts = _attempts(arm_dir)
                if not attempts:
                    continue
                if key == "arm":
                    # the equal-budget attempt with the most readouts, never the diagnostic
                    canonical = [a for a in attempts
                                 if int(((a.get("args") or {}).get("steps") or 0)) == CANONICAL_STEPS]
                    pool = canonical or attempts
                    pool = sorted(pool, key=lambda a: len((a.get("stages") or {})))
                    cells[f"{key}:{arm_dir.name}"] = pool[-1]
                    others = [a for a in attempts if a is not pool[-1]]
                    if others:
                        cells[f"{key}:{arm_dir.name}:other"] = others
                else:
                    cells[f"{key}:{arm_dir.name}"] = attempts[-1]
    base = results / "r5"
    if base.is_dir():
        for model_dir in sorted(base.glob("*")):
            for dim_dir in sorted(model_dir.glob("*")):
                got = _attempts(dim_dir)
                if got:
                    # every attempt: the released checkpoint's two camera runs are the noise floor
                    cells[f"r5:{model_dir.name}:{dim_dir.name}"] = got
    return cells


def _stage(cell, name):
    return ((cell or {}).get("stages") or {}).get(name) or {}


def arm_rows(cells: Dict[str, object]) -> Dict[str, Dict[str, object]]:
    out: Dict[str, Dict[str, object]] = {}
    for arm in ARM_ORDER:
        cell = cells.get(f"arm:{arm}")
        if isinstance(cell, list):
            cell = cell[-1]
        r4 = cells.get(f"r4:{arm}")
        if cell is None and r4 is None:
            continue
        r1, r2, r3 = _stage(cell, "r1"), _stage(cell, "r2"), _stage(cell, "r3")
        train = _stage(cell, "train")
        row: Dict[str, object] = {
            "arm": arm, "flags": dt.ARMS[arm], "artifact": (cell or {}).get("_artifact"),
            "train": {k: train.get(k) for k in
                      ("steps", "seconds_per_step", "loss_first_half_mean", "loss_second_half_mean",
                       "loss_decreasing", "peak_reserved_gb", "n_gate_trainable",
                       "gate_grad_norm_max", "device_batch_size", "global_batch_size")},
            # `postcheck_weights.summarize` nests these: bias{min,median,max} and
            # gate_at_zero_input{min,median,max}. An earlier draft read flat keys and printed dashes.
            "r1": {"present": r1.get("present"), "n_layers": r1.get("n_layers"),
                   "init_bias_declared": r1.get("init_bias_declared"),
                   "sigmoid_at_init_bias": r1.get("sigmoid_at_init_bias"),
                   "bias": r1.get("bias"), "gate_at_zero_input": r1.get("gate_at_zero_input"),
                   "bias_offset_from_init": r1.get("bias_offset_from_init"),
                   "max_abs_gate_minus_init": r1.get("max_abs_gate_minus_init"),
                   "weight_l2": r1.get("weight_l2"),
                   "max_abs_bias_deviation": (r1.get("bias_offset_from_init") or {}).get("max_abs")},
            "r1_realized": r2.get("realized_gate_on_frames"),
            "r2": {"m": r2.get("m"), "remove_mode": r2.get("remove_mode"),
                   "n_frames_usable": r2.get("n_frames_usable"), "g0_max": r2.get("g0_max"),
                   "shuffle_over_ceiling": (r2.get("shuffle_over_ceiling") or {}).get("point"),
                   "shuffle_ci95": (r2.get("shuffle_over_ceiling") or {}).get("ci95"),
                   "const_over_ceiling": ((r2.get("ratio_to_ceiling") or {}).get("const") or {}).get("point"),
                   "remove_over_ceiling": ((r2.get("ratio_to_ceiling") or {}).get("remove") or {}).get("point"),
                   "remove_over_seed_floor": ((r2.get("ratio_to_seed_floor") or {}).get("remove") or {}).get("point"),
                   "job_reads_flag": r2.get("reads_the_prefix")},
            "r3": {k: r3.get(k) for k in ("measured", "n_layers", "depth_mass", "uniform_share",
                                          "ratio_to_uniform", "probabilities_normalized")},
        }
        if r4:
            v = r4.get("verdict") or {}
            row["r4"] = {"pooled": v.get("pooled"), "by_suite": v.get("by_suite"),
                         "g_known": v.get("g_known"), "n_rollouts": v.get("n_rollouts"),
                         "artifact": r4.get("_artifact")}
        for dim in ("camera", "layout"):
            runs = cells.get(f"r5:{arm}:{dim}") or []
            if runs:
                v = runs[-1].get("verdict") or {}          # the newest run for an arm
                row[f"r5_{dim}"] = {"overall": v.get("overall"), "by_level": v.get("by_level"),
                                    "n_runs": len(runs), "artifact": runs[-1].get("_artifact")}
        out[arm] = row
    return out


def released_r5(cells: Dict[str, object]) -> Dict[str, object]:
    """Every released run per dimension, in attempt order — two camera runs are §5's noise floor."""
    out: Dict[str, object] = {}
    for key, runs in cells.items():
        if key.startswith("r5:released"):
            _, _, dim = key.split(":")
            for run in (runs or []):
                out.setdefault(dim, []).append({"verdict": run.get("verdict"),
                                                "artifact": run.get("_artifact")})
    return out


def decide(arms: Dict[str, Dict[str, object]], released: Dict[str, object]) -> Dict[str, object]:
    reads = {}
    for arm, row in arms.items():
        r2 = row.get("r2") or {}
        reads[arm] = rules.rule1_reads(shuffle_over_ceiling=r2.get("shuffle_over_ceiling"),
                                       shuffle_ci95=r2.get("shuffle_ci95"),
                                       m_arm=r2.get("m"),
                                       removal_over_seed_floor=r2.get("remove_over_seed_floor"),
                                       arm=arm)
    rule2 = rules.rule2_hypothesis({a: v["verdict"] for a, v in reads.items()}) if reads else None

    banked_flip = None
    camera_runs = released.get("camera") or []
    if len(camera_runs) >= 2:
        rates = [(r["verdict"] or {}).get("overall", {}).get("rate") for r in camera_runs[:2]]
        if all(r is not None for r in rates):
            banked_flip = abs(rates[0] - rates[1])

    rule3 = {}
    control = arms.get("A0") or {}
    for arm, row in arms.items():
        if arm == "A0" or not control:
            continue
        cam = (row.get("r5_camera") or {}).get("overall")
        cam_ctl = (control.get("r5_camera") or {}).get("overall")
        lib = (row.get("r4") or {}).get("pooled")
        lib_ctl = (control.get("r4") or {}).get("pooled")
        if not (cam and cam_ctl and lib and lib_ctl):
            continue
        rule3[arm] = rules.rule3_better(
            arm=arm, camera_arm={"k": cam["k"], "n": cam["n"]},
            camera_control={"k": cam_ctl["k"], "n": cam_ctl["n"]},
            libero_arm={"k": lib["k"], "n": lib["n"]},
            libero_control={"k": lib_ctl["k"], "n": lib_ctl["n"]},
            banked_flip_rate=banked_flip)

    grid = rules.prediction_grid(
        gate_sigmoid_median={a: ((row.get("r1") or {}).get("gate_at_zero_input") or {}).get("median")
                             for a, row in arms.items()},
        reads=reads,
        attention_share={a: ((row.get("r3") or {}).get("depth_mass") or {}).get("median")
                         for a, row in arms.items()},
        camera_difference=((rule3.get("A3") or {}).get("camera_difference") or {}).get("difference"),
        libero_gap_points=(rule3.get("A3") or {}).get("libero_gap_points"))
    return {"reads": reads, "rule2": rule2, "rule3": rule3, "banked_camera_flip_rate": banked_flip,
            "prediction_grid": grid}


def _fmt(x, nd=4):
    if x is None:
        return "—"
    if isinstance(x, bool):
        return "yes" if x else "no"
    if isinstance(x, float):
        return f"{x:.{nd}g}"
    if isinstance(x, dict) and {"rate", "lo", "hi"} <= set(x):
        return f"{100 * x['rate']:.1f}% [{100 * x['lo']:.1f}, {100 * x['hi']:.1f}] ({x['k']}/{x['n']})"
    return str(x)


def render(cells: Dict[str, object], arms: Dict[str, Dict[str, object]],
           released: Dict[str, object], decided: Dict[str, object]) -> str:
    data = cells.get("data") or {}
    dv = data.get("verdict") or {}
    smoke = (cells.get("smoke") or {}).get("verdict") or {}
    lines: List[str] = []
    lines.append("# DEPTHOPEN results — filled from the artifacts\n")
    lines.append("Every number is read from the `metrics.json` its row names; the rule columns are "
                 "computed by `infra/pg/depthopen_rules.py`, which was gated on planted numbers before "
                 "any arm ran.\n")

    lines.append("## Substrate\n")
    lines.append("| what | measured | artifact |")
    lines.append("|---|---|---|")
    subset = dv.get("subset") or {}
    comp = dv.get("companions") or {}
    p4 = dv.get("p4_recheck") or {}
    lines.append(f"| data files enumerated | {dv.get('n_data_files_enumerated', '—')} | "
                 f"{data.get('_artifact', '—')} |")
    lines.append(f"| episodes present / listed | {p4.get('episodes_present', '—')} / "
                 f"{p4.get('episodes_listed', '—')} | same |")
    lines.append(f"| rows present | {p4.get('rows_present', '—')} | same |")
    lines.append(f"| `data/file_index` off by one | {p4.get('file_index_mismatches', '—')} "
                 f"(histogram {p4.get('file_index_offset_histogram', '—')}) | same |")
    lines.append(f"| training subset | {subset.get('n_episodes', '—')} episodes / "
                 f"{subset.get('n_frames', '—')} frames in {subset.get('n_files', '—')} files, per suite "
                 f"{subset.get('per_suite', '—')} | same |")
    lines.append(f"| depth companions | {comp.get('rows', '—')} rows at "
                 f"{comp.get('frames_per_s', '—')} frames/s | same |")
    lines.append("")

    if smoke:
        gs, gg = smoke.get("g_smoke") or {}, smoke.get("g_grad") or {}
        lines.append("## Gates before the freeze\n")
        lines.append("| gate | measured | passes |")
        lines.append("|---|---|---|")
        lines.append(f"| G-smoke | peak {gs.get('peak_reserved_gb', '—')} GB against a "
                     f"{gs.get('cap_gb', '—')} GB cap, {gs.get('seconds_per_step', '—')} s/step at "
                     f"device batch {gs.get('device_batch_size', '—')}, merged checkpoint "
                     f"{_fmt(gs.get('merged_checkpoint_written'))}, reloads and acts "
                     f"{_fmt(gs.get('reloads_and_acts'))}, tensors moved "
                     f"{gs.get('n_tensors_moved', '—')} (max abs delta "
                     f"{_fmt(gs.get('max_abs_delta_overall'))}) | {_fmt(gs.get('passes'))} |")
        # the gradient clause is the realized update, per amendment A6: the hooks never fire under FSDP
        # and the base checkpoint has no gate tensors to diff against, so the number of record is the
        # trained arm's own bias against the initialization it declared (R1's max_abs_bias_deviation)
        realized = [(a, (row.get("r1") or {}).get("max_abs_bias_deviation"))
                    for a, row in (arms or {}).items() if (row.get("r1") or {}).get("present")]
        lines.append(f"| G-grad | {gg.get('n_gate_trainable', '—')} of "
                     f"{gg.get('expected_trainable', '—')} gate tensors trainable, group "
                     f"{gg.get('optimizer_groups_holding_the_gate', '—')}; hooks fired "
                     f"{gg.get('hooks_fired', gg.get('n_gate_params_with_nonzero_grad', '—'))} "
                     f"(A6: not readable under FSDP), realized bias move per arm "
                     f"{ {a: _fmt(v) for a, v in realized} or '—'} | "
                     f"{_fmt(bool(gg.get('trainable_matches_expected') and gg.get('in_action_expert_group') and any(v for _, v in realized)))} |")
        lines.append("")

    if arms:
        lines.append("## R1 — the gate after training\n")
        lines.append("| arm | init bias | trained bias (min … median … max) | gate = sigmoid(bias) |"
                     " max abs bias move from init | max abs gate move | head weight L2 (median) |"
                     " artifact |")
        lines.append("|---|---|---|---|---|---|---|---|")
        for arm in ARM_ORDER:
            row = arms.get(arm)
            if not row:
                continue
            r1 = row["r1"]
            b = r1.get("bias") or {}
            g = r1.get("gate_at_zero_input") or {}
            w = r1.get("weight_l2") or {}
            if not r1.get("present"):
                lines.append(f"| {arm} | no gate | — | — | — | — | — | {row.get('artifact', '—')} |")
                continue
            lines.append(f"| {arm} | {r1.get('init_bias_declared')} "
                         f"| {_fmt(b.get('min'))} … {_fmt(b.get('median'))} … {_fmt(b.get('max'))} "
                         f"| {_fmt(g.get('min'))} … {_fmt(g.get('max'))} "
                         f"| {_fmt(r1.get('max_abs_bias_deviation'))} "
                         f"| {_fmt(r1.get('max_abs_gate_minus_init'))} "
                         f"| {_fmt(w.get('median'))} | {row.get('artifact', '—')} |")
        lines.append("")

        lines.append("## R2 — does the arm read its grid\n")
        lines.append("| arm | m | shuffle ÷ ceiling [95 %] | const ÷ ceiling | removal ÷ floor |"
                     " identity max Δ | rule 1 |")
        lines.append("|---|---|---|---|---|---|---|")
        for arm in ARM_ORDER:
            row = arms.get(arm)
            if not row:
                continue
            r2 = row["r2"]
            ci = r2.get("shuffle_ci95") or [None, None]
            verdict = (decided["reads"].get(arm) or {}).get("verdict", "—")
            lines.append(f"| {arm} | {_fmt(r2.get('m'))} | {_fmt(r2.get('shuffle_over_ceiling'))} "
                         f"[{_fmt(ci[0])}, {_fmt(ci[1])}] | {_fmt(r2.get('const_over_ceiling'))} "
                         f"| {_fmt(r2.get('remove_over_seed_floor'))} | {_fmt(r2.get('g0_max'))} "
                         f"| **{verdict}** |")
        lines.append("")

        lines.append("## R3 — cross-attention on the depth positions\n")
        lines.append("| arm | median share | min | max | uniform | ÷ uniform |")
        lines.append("|---|---|---|---|---|---|")
        for arm in ARM_ORDER:
            row = arms.get(arm)
            if not row:
                continue
            dm = (row["r3"].get("depth_mass") or {})
            lines.append(f"| {arm} | {_fmt(dm.get('median'))} | {_fmt(dm.get('min'))} "
                         f"| {_fmt(dm.get('max'))} | {_fmt(row['r3'].get('uniform_share'))} "
                         f"| {_fmt(row['r3'].get('ratio_to_uniform'))} |")
        lines.append("")

        if any("r4" in row for row in arms.values()):
            lines.append("## R4 — standard LIBERO (collapse check, ±8 points)\n")
            lines.append("| arm | pooled | spatial | object | goal | 10 | G-known |")
            lines.append("|---|---|---|---|---|---|---|")
            for arm in ARM_ORDER:
                row = arms.get(arm)
                if not row or "r4" not in row:
                    continue
                r4 = row["r4"]
                bs = r4.get("by_suite") or {}
                gk = r4.get("g_known") or {}
                lines.append(f"| {arm} | {_fmt(r4.get('pooled'))} "
                             f"| {_fmt(bs.get('libero_spatial'))} | {_fmt(bs.get('libero_object'))} "
                             f"| {_fmt(bs.get('libero_goal'))} | {_fmt(bs.get('libero_10'))} "
                             f"| {gk.get('k', '—')}/{gk.get('n', '—')} {_fmt(gk.get('passes'))} |")
            lines.append("")

    if released or any("r5_camera" in row for row in arms.values()):
        lines.append("## R5 — LIBERO-plus\n")
        lines.append("| model | dimension | success | per level | artifact |")
        lines.append("|---|---|---|---|---|")
        for dim, runs in sorted(released.items()):
            for i, run in enumerate(runs, start=1):
                v = run.get("verdict") or {}
                lines.append(f"| released (run {i}) | {dim} | {_fmt(v.get('overall'))} | "
                             f"{json.dumps({k: round(100 * x['rate'], 1) for k, x in (v.get('by_level') or {}).items()})} "
                             f"| {run.get('artifact', '—')} |")
        for arm in ARM_ORDER:
            row = arms.get(arm)
            if not row:
                continue
            for dim in ("camera", "layout"):
                got = row.get(f"r5_{dim}")
                if got:
                    lines.append(f"| {arm} | {dim} | {_fmt(got.get('overall'))} | "
                                 f"{json.dumps({k: round(100 * x['rate'], 1) for k, x in (got.get('by_level') or {}).items()})} "
                                 f"| {got.get('artifact', '—')} |")
        if decided.get("banked_camera_flip_rate") is not None:
            lines.append("")
            lines.append(f"Banked run-to-run camera rate difference for the released checkpoint: "
                         f"**{100 * decided['banked_camera_flip_rate']:.1f} points**. Rule 3 requires an "
                         f"arm difference larger than this.")
        lines.append("")

    if decided.get("rule2"):
        lines.append("## The frozen rules\n")
        lines.append(f"**Rule 2:** {decided['rule2']['verdict']} — {decided['rule2']['why']}\n")
        for arm, r3 in sorted((decided.get("rule3") or {}).items()):
            d = r3["camera_difference"]
            lines.append(f"**Rule 3, {arm} against A0:** {r3['verdict']}. Camera difference "
                         f"{100 * d['difference']:+.1f} points, 95 % interval "
                         f"[{100 * d['lo']:+.1f}, {100 * d['hi']:+.1f}]; standard-LIBERO gap "
                         f"{r3['libero_gap_points']:.1f} points against a "
                         f"{r3['libero_band_points']:.0f}-point band.\n")

        lines.append("## §11 prediction grid, filled\n")
        lines.append("| clause | H_open predicts | H_need predicts | observed |")
        lines.append("|---|---|---|---|")
        for clause, cell in decided["prediction_grid"].items():
            obs = cell["observed"]
            obs_s = json.dumps(obs, default=str) if isinstance(obs, (dict, list)) else _fmt(obs)
            lines.append(f"| {clause} | {cell['H_open_predicts']} | {cell['H_need_predicts']} "
                         f"| {obs_s} |")
        lines.append("")
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="studies/depthopen/results")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    results = pathlib.Path(args.results)
    cells = load_cells(results)
    arms = arm_rows(cells)
    released = released_r5(cells)
    decided = decide(arms, released)
    text = render(cells, arms, released, decided)
    out = pathlib.Path(args.out) if args.out else results / "RESULTS.md"
    out.write_text(text)
    (results / "verdict.json").write_text(json.dumps(
        {"cells": sorted(cells), "arms": arms, "released_r5": released, "decided": decided},
        indent=1, default=str))
    print(f"wrote {out} ({len(text.splitlines())} lines) and {results / 'verdict.json'}")
    print(f"cells: {sorted(cells)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
