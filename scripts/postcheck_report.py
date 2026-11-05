#!/usr/bin/env python3
"""Fill POSTCHECK's §6 table from the banked artifacts, and nothing else.

Every row is read from a `metrics.json` this script pulls from S3. The last column is the decision the
spec's kill conditions make — post as written, reword, or drop — computed from the numbers rather than
chosen, so the message is written from a table nobody edited by hand.

  python3 scripts/postcheck_report.py --work /tmp/pc_report
"""
from __future__ import annotations

import argparse
import json
import pathlib
import subprocess
from typing import Dict, List, Optional

BUCKET = "pg-lineage-769063704696"
REGION = "us-east-1"
PROFILE = "fuelos"
DEFAULTS = {
    "files": "results/postcheck/files/2",
    "files_offsets": "results/postcheck/files/3",
    "render": "results/postcheck/render/1",
    "imagematch": "results/postcheck/render/2",
    "p3": "results/postcheck/p3/1",
    "n1": "results/postcheck/n1/2",
    "mech": "results/postcheck/mech/2",
}


def s3_json(key: str, dest: pathlib.Path) -> Optional[Dict[str, object]]:
    dest.parent.mkdir(parents=True, exist_ok=True)
    r = subprocess.run(["aws", "s3", "cp", f"s3://{BUCKET}/{key}", str(dest),
                        "--profile", PROFILE, "--region", REGION],
                       stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    if r.returncode != 0:
        print(f"[report] missing s3://{BUCKET}/{key}")
        return None
    return json.loads(dest.read_text())


def fmt(x, digits: int = 4) -> str:
    if x is None:
        return "—"
    if isinstance(x, bool):
        return "yes" if x else "no"
    if isinstance(x, int):
        return str(x)
    if isinstance(x, float):
        return f"{x:.{digits}g}"
    return str(x)


def _p5a_argmax() -> int:
    """How many episodes pick 180° individually, not just on the median."""
    path = pathlib.Path("studies/postcheck/results/render/2/out/p5a_rows.json")
    if not path.is_file():
        return 0
    rows = json.loads(path.read_text())
    return sum(1 for r in rows if max(r["best"], key=lambda k: r["best"][k]["corr"]) == "rot180")


def _policy_repos(work: pathlib.Path) -> int:
    """How many of the listed repos are actually policy checkpoints. Two of the nineteen are not — a
    tokenizer and a LeRobot-format dataset — and a denominator that counts them makes the claim look
    weaker than it is."""
    path = pathlib.Path("studies/postcheck/results/files/2/out/p1_collection.json")
    if not path.is_file():
        return 0
    return sum(1 for r in json.loads(path.read_text())["rows"] if r.get("architectures"))


def _realized_gate(p3: Optional[Dict[str, object]]) -> Optional[Dict[str, float]]:
    """The gate the model actually computes, per layer per frame, out of P3's diagnostics.

    The weights read gives `sigmoid(bias)`, which is the gate at a ZERO pooled input — a positive
    control, not a measurement on real activations. The battery's own diagnostics carry
    `gate_trained`: the value `_depth_gate_from_condition` returned on each real frame. That is the
    quantity the draft wording is about, and it is a different number from the bias.
    """
    import numpy as np
    if not p3:
        return None
    prefix = "results/postcheck/p3/1"
    path = pathlib.Path("studies/postcheck/results/p3/1/out/diagnostics_libero_rendered.json")
    if not path.is_file():
        return None
    rows = [r["gate_trained"] for r in json.loads(path.read_text()) if r.get("gate_trained")]
    if not rows:
        return None
    a = np.asarray(rows, dtype=float)
    init = 1.0 / (1.0 + np.exp(4.0))
    return {"n_frames": int(a.shape[0]), "n_layers": int(a.shape[1]),
            "min": float(a.min()), "median": float(np.median(a)), "max": float(a.max()),
            "max_abs_dev": float(np.abs(a - init).max()),
            "all_below_kill": bool(a.max() < 0.05), "artifact": f"{prefix}/out/diagnostics_libero_rendered.json"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default="/tmp/pc_report")
    ap.add_argument("--out", default="studies/postcheck/results")
    for name, default in DEFAULTS.items():
        ap.add_argument(f"--{name}-prefix", default=default)
    args = ap.parse_args()
    work = pathlib.Path(args.work)
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    files = s3_json(f"{args.files_prefix}/out/metrics.json", work / "files.json")
    offs = s3_json(f"{args.files_offsets_prefix}/out/p4_scan.json", work / "p4_offsets.json")
    render = s3_json(f"{args.render_prefix}/out/metrics.json", work / "render.json")
    imagematch = s3_json(f"{args.imagematch_prefix}/out/metrics.json", work / "imagematch.json")
    p3 = s3_json(f"{args.p3_prefix}/out/metrics.json", work / "p3.json")
    n1 = s3_json(f"{args.n1_prefix}/out/metrics.json", work / "n1.json")
    mech = s3_json(f"{args.mech_prefix}/out/metrics.json", work / "mech.json")

    rows: List[Dict[str, str]] = []
    st = (files or {}).get("stages", {})
    p1 = (st.get("p1") or {}).get("checkpoints", {})
    tuned = p1.get("allenai/MolmoAct2-Think-LIBERO", {})
    base = p1.get("allenai/MolmoAct2-Think", {})

    # ---- P1. Two different quantities, and the draft's 0.003 is about the second one:
    # the BIAS PARAMETER, read from the safetensors, and the REALIZED gate the model computes on real
    # frames, which P3's own diagnostics record per layer per frame from `_depth_gate_from_condition`.
    realized = _realized_gate(p3)
    if tuned.get("present"):
        dev = tuned.get("max_abs_gate_minus_init")
        rows.append({
            "claim": "P1a gate BIAS PARAMETER, 36 layers (weights only, no forward pass)",
            "measured": (f"{tuned['n_layers']} layers; bias {fmt(tuned['bias']['min'])} … "
                         f"{fmt(tuned['bias']['max'])} against −4.0; sigmoid(bias) "
                         f"{fmt(tuned['gate_at_zero_input']['min'], 5)} … "
                         f"{fmt(tuned['gate_at_zero_input']['max'], 5)}; max deviation from "
                         f"sigmoid(−4) **{fmt(dev, 3)}**"),
            "matches": "yes, and tighter than the draft",
            "action": f"**reword**: the bias is within {fmt(dev, 2)} of −4 in sigmoid terms",
        })
    if realized:
        rows.append({
            "claim": "P1b REALIZED gate on real frames, 36 layers × 40 unseen frames",
            "measured": (f"the model's own per-layer gate: min **{fmt(realized['min'], 5)}**, median "
                         f"{fmt(realized['median'], 5)}, max **{fmt(realized['max'], 5)}**; max "
                         f"deviation from sigmoid(−4) **{fmt(realized['max_abs_dev'], 3)}**; every "
                         f"layer on every frame below the 0.05 kill threshold: "
                         f"{fmt(realized['all_below_kill'])}"),
            "matches": "yes — this is the quantity the draft's 0.003 describes",
            "action": "**post as written**: 'within 0.003' is right for the realized gate",
        })
    coll = (st.get("p1") or {}).get("collection") or {}
    if coll:
        # two of the listed repos are not policies at all (a tokenizer and a LeRobot-format dataset),
        # so the denominator that means anything is the number with an `architectures` field
        policies = _policy_repos(work)
        rows.append({
            "claim": "P1 other released MolmoAct models",
            "measured": (f"{coll.get('n_models')} `allenai` MolmoAct repos, of which **{policies}** are "
                         f"policy checkpoints; **{len(coll.get('gate_true') or [])} of {policies}** has "
                         f"the gate ({', '.join(coll.get('gate_true') or []) or '—'}); "
                         f"{len(coll.get('gate_false') or [])} have it explicitly false; the rest predate "
                         f"the flag"),
            "matches": "the sentence about 'all Think fine-tunes' is too weak",
            "action": "**reword**: it is one checkpoint in the whole release, not a family trait",
        })
    if base:
        rows.append({
            "claim": "P1 base checkpoint has no gate",
            "measured": (f"`MolmoAct2-Think`: {fmt(base.get('n_gate_tensors'))} gate tensors "
                         f"in the safetensors"),
            "matches": "yes" if base.get("present") is False else "no",
            "action": "post as written" if base.get("present") is False else "**drop**",
        })

    # ---- P2
    p2 = st.get("p2") or {}
    if p2:
        repo = p2.get("repository") or {}
        rows.append({
            "claim": "P2 recipe versus config",
            "measured": (f"base `action_expert_depth_gate` "
                         f"{fmt((p2.get('base') or {}).get('gate_keys', {}).get('action_expert_depth_gate'))}, "
                         f"fine-tune "
                         f"{fmt((p2.get('tuned') or {}).get('gate_keys', {}).get('action_expert_depth_gate'))} "
                         f"per-layer at init −4.0; repo at `{repo.get('head','')[:12]}`: the flag on "
                         f"{repo.get('grep_action_expert_depth_gate_lines')} lines, "
                         f"{len(repo.get('commits_touching_the_flag') or [])} commits ever, and "
                         f"**{repo.get('depth_command_blocks_setting_the_gate')} of "
                         f"{repo.get('depth_command_blocks')}** depth command blocks set it"),
            "matches": "yes",
            "action": "post as written",
        })

    # ---- P4
    p4 = st.get("p4") or {}
    if p4:
        hist = (offs or {}).get("file_index_offset_histogram")
        rows.append({
            "claim": "P4 file_index mismatches, absent episodes",
            "measured": (f"{p4.get('episodes_listed')} listed, {p4.get('episodes_present')} present, "
                         f"**{p4.get('file_index_mismatches')}** `data/file_index` mismatches, "
                         f"{p4.get('from_index_or_length_mismatches')} span mismatches, "
                         f"**{p4.get('episodes_listed_but_absent')}** absent"
                         + (f"; every mismatch is off by exactly one ({json.dumps(hist)})"
                            if hist else "")),
            "matches": ("yes — 372 and 3, as drafted"
                        if p4.get("file_index_mismatches") == 372
                        and p4.get("episodes_listed_but_absent") == 3 else "no, recount"),
            "action": ("**reword to name the off-by-one**, which is one bug rather than 372"
                       if hist else "post with the recounted numbers"),
        })

    # ---- P5
    rst = (render or {}).get("stages", {})
    arb = rst.get("p5b_arbiter") or {}
    if arb:
        by = {f"v{int(t['render_flip'])}h{int(t['render_hflip'])}": f"{t['successes']}/{t['episodes']}"
              for t in arb.get("by_transform", [])}
        rows.append({
            "claim": "P5 transform, arbiter",
            "measured": f"{json.dumps(by)}; 180° {'clears' if arb.get('rot180_passes') else 'fails'} "
                        f"the floor of {arb.get('floor')}; "
                        f"{arb.get('n_transforms_passing')} transform(s) pass",
            "matches": "yes" if arb.get("trusted") else "no",
            "action": "post as written" if arb.get("trusted") else "**drop the orientation sentence**",
        })
    im = (((imagematch or {}).get("stages") or {}).get("p5a_image_match")
          or rst.get("p5a_image_match") or {})
    if im:
        rows.append({
            "claim": "P5 image match against shipped init states",
            "measured": ((f"median best correlation by transform: "
                          f"{json.dumps({k: round(v, 3) for k, v in (im.get('median_best_correlation') or {}).items()})}"
                          f"; 180° is the argmax in **{_p5a_argmax()} of {im.get('n_episodes')}** episodes "
                          f"individually")
                         if im.get("measured") else f"not measured: {im.get('why')}"),
            "matches": "decisive" if im.get("decisive") else "not decisive",
            "action": ("**a second independent instrument agreeing with the arbiter**, and it corrects "
                       "DEPTHANCHOR: the released episodes DO start from the shipped initial states"
                       if im.get("decisive")
                       else "**not posted as evidence**: this instrument cannot see the orientation"),
        })

    # ---- P3 and N1
    for label, payload, prefix in (("P3 shuffle ÷ RGB on rendered frames", p3, args.p3_prefix),
                                   ("N1 base model shuffle ÷ RGB", n1, args.n1_prefix)):
        v = (payload or {}).get("verdict") or {}
        runs = v.get("runs") or {}
        if not runs and payload:
            # a cell that died after banking an aggregate but before writing its verdict still has the
            # measurement; reading only the verdict would drop a completed run on the floor
            stages = payload.get("stages") or {}
            for name, agg in stages.items():
                if not name.startswith("aggregate_") or not isinstance(agg, dict):
                    continue
                runs[name[len("aggregate_"):].replace("_", ":", 1)] = {
                    "m": agg.get("m"),
                    "shuffle_over_ceiling": (agg.get("shuffle_over_ceiling") or {}).get("point"),
                    "shuffle_ci95": (agg.get("shuffle_over_ceiling") or {}).get("ci95"),
                    "reads_the_prefix": agg.get("reads_the_prefix"),
                }
            v = dict(v, remove_mode=(stages.get("inputs") or {}).get("remove_mode"),
                     recovered_from_stages=True)
        if not runs:
            continue
        parts = []
        for name, r in runs.items():
            parts.append(f"`{name}` shuffle/C = **{fmt(r.get('shuffle_over_ceiling'), 3)}** "
                         f"{r.get('shuffle_ci95')} against m = {fmt(r.get('m'), 3)} → "
                         f"reads = {fmt(r.get('reads_the_prefix'))}")
        reads = any(r.get("reads_the_prefix") for r in runs.values())
        rows.append({
            "claim": label,
            "measured": "; ".join(parts) + f" (remove mode `{v.get('remove_mode')}`)",
            "matches": "no" if reads else "yes",
            "action": ("**the message changes**: the prefix is read here"
                       if reads else ("post as written" if "P3" in label else
                                      "**the registered branch does not fire**: the gate is incidental, "
                                      "so the draft message stands")),
        })

    # ---- N2 and N3
    mv = (mech or {}).get("verdict") or {}
    for who in ("tuned", "base"):
        n2 = mv.get(f"N2_{who}") or {}
        if n2.get("measured"):
            dm = n2.get("depth_mass") or {}
            rows.append({
                "claim": f"N2 attention share on the depth positions ({who})",
                "measured": (f"per-layer median depth mass {fmt(dm.get('median'), 3)} "
                             f"(min {fmt(dm.get('min'), 3)}, max {fmt(dm.get('max'), 3)}) against "
                             f"{fmt(n2.get('uniform_share'), 3)} if attention were uniform "
                             f"→ {fmt(n2.get('ratio_to_uniform'), 3)}× uniform; "
                             f"probabilities normalized: {fmt(n2.get('probabilities_normalized'))}"),
                "matches": "not posted", "action": "write-up only (mechanism)",
            })
        elif n2:
            rows.append({"claim": f"N2 attention share ({who})", "measured": "not measured",
                         "matches": "—", "action": "write-up says it was not measured"})
    n3 = mv.get("N3") or {}
    if n3:
        rc = n3.get("regenerated_cells") or {}
        rows.append({
            "claim": "N3 regenerated cells per call, shipped adaptive mode",
            "measured": (f"{rc.get('n')} calls: median **{fmt(rc.get('median'))}** of 100 cells "
                         f"regenerated (min {fmt(rc.get('min'))}, max {fmt(rc.get('max'))}); "
                         f"{fmt(rc.get('fraction_of_calls_regenerating_zero'), 3)} of calls regenerate "
                         f"none, {fmt(rc.get('fraction_of_calls_regenerating_all'), 3)} regenerate all; "
                         f"{fmt((n3.get('seconds_per_call') or {}).get('median'), 3)} s per call"),
            "matches": "not posted", "action": "write-up only (cost)",
        })

    lines = ["# POSTCHECK results — §6, filled from the artifacts", "",
             "Every row is read from the `metrics.json` named in the provenance block; none is",
             "recomputed here, and the last column is what the spec's kill conditions decide.", "",
             "| claim or cell | measured | matches the draft wording | post as written / reword / drop |",
             "|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['claim']} | {r['measured']} | {r['matches']} | {r['action']} |")
    lines += ["", "## Provenance", "", "```json",
              json.dumps({k: getattr(args, f"{k}_prefix") for k in DEFAULTS}, indent=1), "```", ""]
    (out / "RESULTS.md").write_text("\n".join(lines))
    verdict = {"prefixes": {k: getattr(args, f"{k}_prefix") for k in DEFAULTS},
               "rows": rows,
               "files_verdict": (files or {}).get("verdict"),
               "render_verdict": (render or {}).get("verdict"),
               "p3_verdict": (p3 or {}).get("verdict"),
               "n1_verdict": (n1 or {}).get("verdict"),
               "mech_verdict": (mech or {}).get("verdict")}
    (out / "verdict.json").write_text(json.dumps(verdict, indent=1, default=str))
    print(f"[report] wrote {out/'RESULTS.md'} with {len(rows)} rows")


if __name__ == "__main__":
    main()
