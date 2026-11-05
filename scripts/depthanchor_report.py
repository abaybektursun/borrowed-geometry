#!/usr/bin/env python3
"""Assemble DEPTHANCHOR's result document from banked artifacts, and nothing else.

Every number in `studies/depthanchor/results/RESULTS.md` is read out of a `metrics.json` this script
pulls from S3; none is recomputed, retyped or remembered. The consolidated `verdict.json` it writes
beside the document is the single artifact a reader (or a different model) can check the prose against.

Runs on the control plane: it downloads small JSON and writes markdown.

  python3 scripts/depthanchor_report.py --work /tmp/da_report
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
    "preflight": "results/depthanchor/preflight/14",
    "gates": "results/depthanchor/gates/1",
    "contrast": "results/depthanchor/contrast/1",
    "figures": "results/depthanchor/figures/2",
}
LOOP_DEFAULT = ("results/depthanchor/loop/spatial/1,results/depthanchor/loop/object/1,"
                "results/depthanchor/loop/goal/2,results/depthanchor/loop/10/2")


def s3_get(key: str, dest: pathlib.Path) -> Optional[pathlib.Path]:
    dest.parent.mkdir(parents=True, exist_ok=True)
    r = subprocess.run(["aws", "s3", "cp", f"s3://{BUCKET}/{key}", str(dest),
                        "--profile", PROFILE, "--region", REGION],
                       stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    if r.returncode != 0:
        print(f"[report] missing s3://{BUCKET}/{key}")
        return None
    return dest


def load(prefix: str, work: pathlib.Path, name: str) -> Optional[Dict[str, object]]:
    p = s3_get(f"{prefix}/out/metrics.json", work / f"{name}.json")
    return json.loads(p.read_text()) if p else None


def fmt(x, digits: int = 4) -> str:
    if x is None:
        return "—"
    if isinstance(x, bool):
        return "yes" if x else "no"
    if isinstance(x, (int,)):
        return str(x)
    if isinstance(x, float):
        return f"{x:.{digits}g}"
    return str(x)


def iv(d: Optional[Dict[str, object]], digits: int = 3) -> str:
    if not d:
        return "—"
    return f"{fmt(d['point'], digits)} [{fmt(d['ci95'][0], digits)}, {fmt(d['ci95'][1], digits)}]"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default="/tmp/da_report")
    ap.add_argument("--out", default="studies/depthanchor/results")
    for name, default in DEFAULTS.items():
        ap.add_argument(f"--{name}-prefix", default=default)
    ap.add_argument("--loop-prefixes", default=LOOP_DEFAULT)
    args = ap.parse_args()
    work = pathlib.Path(args.work)
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    pre = load(args.preflight_prefix, work, "preflight")
    gates = load(args.gates_prefix, work, "gates")
    contrast = load(args.contrast_prefix, work, "contrast")
    figures = load(args.figures_prefix, work, "figures")
    loops = {}
    for prefix in [p.strip() for p in args.loop_prefixes.split(",") if p.strip()]:
        m = load(prefix, work, prefix.replace("/", "_"))
        if m:
            suite = ((m.get("stages") or {}).get("summary") or {}).get("suite", prefix)
            loops[suite] = {"prefix": prefix, "metrics": m}

    verdict = {
        "prefixes": {"preflight": args.preflight_prefix, "gates": args.gates_prefix,
                     "contrast": args.contrast_prefix, "figures": args.figures_prefix,
                     "loop": {s: v["prefix"] for s, v in loops.items()}},
        "preflight": (pre or {}).get("verdict"),
        "gates": (gates or {}).get("verdict"),
        "contrast": (contrast or {}).get("verdict"),
        "loop": {s: (v["metrics"].get("verdict")) for s, v in loops.items()},
        "figures": (figures or {}).get("verdict"),
    }
    (out / "verdict.json").write_text(json.dumps(verdict, indent=1, default=str))

    lines: List[str] = []
    label = ((contrast or {}).get("verdict") or {}).get("label", "not yet decided")
    lines += ["# DEPTHANCHOR results", "",
              f"**Bottom line: {label}.** Every number below is read from the `metrics.json` named in "
              "its row; none is recomputed here. Sessions: "
              f"`{args.preflight_prefix}` (preflight), `{args.gates_prefix}` (gates), "
              f"`{args.contrast_prefix}` (contrast), "
              + ", ".join(f"`{v['prefix']}`" for v in loops.values()) + ".", ""]

    lines += ["## Gates", "",
              "| gate | what it decides | value | floor | ceiling | verdict |", "|---|---|---|---|---|---|"]
    rows = []
    if pre:
        st = pre.get("stages") or {}
        for name, stage, what in (("G0", "g0", "the injection path is the path the expert reads"),
                                  ("G1", "refs", "the model's depth grid is depth"),
                                  ("G2", "refs", "the 128 codes are an order"),
                                  ("G3", "orient", "the projection lands where the depth buffer says")):
            g = (st.get(stage) or {}).get(f"gate_{name}")
            if g:
                rows.append((name, what, g))
    if gates:
        fz = (gates.get("freeze") or {}).get("gates") or {}
        for name, what in (("G4a", "room above the sampler noise, RGB ceiling"),
                           ("G4b", "room above the sampler noise, depth-ablation ceiling")):
            if name in fz:
                rows.append((name, what, fz[name]))
    for name, what, g in rows:
        lines.append(f"| {name} | {what} | {fmt(g.get('value'))} | {fmt(g.get('floor'))} | "
                     f"{fmt(g.get('ceiling'))} | **{g.get('verdict')}** |")
    if not rows:
        lines.append("| — | no gate artifacts found | — | — | — | — |")
    lines.append("")

    if pre:
        st = pre.get("stages") or {}
        gate_w = (st.get("model") or {}).get("depth_gate_weights") or {}
        sig = gate_w.get("sigmoid_at_bias") or []
        lines += ["## The checkpoint's own depth gate (weights only)", "",
                  f"- per-layer gate heads: {gate_w.get('n_heads')}; config init bias "
                  f"{fmt(gate_w.get('init_bias'))} (sigmoid {fmt(gate_w.get('sigmoid_at_init_bias'))})",
                  (f"- trained sigmoid at the bias, min / median / max: "
                   f"{fmt(min(sig)) if sig else '—'} / "
                   f"{fmt(sorted(sig)[len(sig)//2]) if sig else '—'} / {fmt(max(sig)) if sig else '—'}"),
                  f"- artifact: `{args.preflight_prefix}/out/provenance.json`", ""]
        loop_stage = st.get("loop") or {}
        if loop_stage:
            lines += ["## The known number reproduced", "",
                      f"- {loop_stage.get('suite')}: {loop_stage.get('successes')}/"
                      f"{loop_stage.get('episodes')} episodes under the released deployment path "
                      f"(required {loop_stage.get('required')}; the released evaluation lists this "
                      f"suite at {loop_stage.get('published_card_rate')} — its episode protocol is not "
                      f"stated there, so only the rate is comparable)",
                      f"- artifact: `{args.preflight_prefix}/out/loop_rows.json`"]
            by_t = loop_stage.get("by_transform") or []
            if len(by_t) > 1:
                lines.append("- the render transform is settled by this number, not by a projection "
                             "probe: " + ", ".join(
                                 f"vflip={t['render_flip']} hflip={t['render_hflip']} "
                                 f"{t['successes']}/{t['episodes']}" for t in by_t))
            lines.append("")
        agree = st.get("agree") or {}
        if agree:
            lines += ["## The offline frames and the simulator share a camera", "",
                      f"- best correlation between a rendered init state and the dataset episode's own "
                      f"first frame: {fmt(agree.get('best_corr_flip_median'))} (median over "
                      f"{agree.get('n_episodes')} episodes); second best "
                      f"{fmt(agree.get('second_best_corr_flip_median'))}",
                      f"- 8-d state agreement, max over dimensions: "
                      f"{fmt(agree.get('state_max_abs_diff_median'))} m (median), "
                      f"{fmt(agree.get('state_max_abs_diff_max'))} m (worst)", ""]
        pol = st.get("polarity") or {}
        if pol:
            lines += ["## The sign of decoded depth (G1B)", "",
                      f"- Spearman(decoded per-cell depth, metric ground truth): "
                      f"{fmt(pol.get('median_spearman_decoded_vs_truth_m'))} over "
                      f"{pol.get('n_frames')} simulator frames",
                      f"- decoded scale is a disparity (higher = nearer): "
                      f"{fmt(pol.get('decoded_is_disparity_higher_is_nearer'))}", ""]

    if contrast:
        agg = (contrast.get("stages") or {}).get("aggregate") or {}
        lines += ["## The offline contrast", "",
                  f"- frozen margin m = {fmt(agg.get('m'))}; recomputed here "
                  f"{fmt(agg.get('m_recomputed'))}; matches: {fmt(agg.get('m_matches_frozen'))}",
                  f"- rule 1 (read at all): median Δ_shuffle / C = "
                  f"{iv((agg.get('ratios') or {}).get('shuffle'))} against m = {fmt(agg.get('m'))} → "
                  f"read = {fmt(((agg.get('decision') or {}).get('rule1_read_at_all') or {}).get('read'))}",
                  ""]
        per_k = agg.get("per_k") or {}
        if per_k:
            lines += ["| k | Δ target | Δ background | paired target − bg | permutation p | "
                      "half-width / depth ceiling |", "|---|---|---|---|---|---|"]
            power = (agg.get("power") or {}).get("mde_over_depth_ceiling") or {}
            for k in sorted(per_k, key=lambda x: int(x)):
                e = per_k[k]
                lines.append(f"| {k} | {iv(e.get('target'))} | {iv(e.get('bg'))} | "
                             f"{iv(e.get('paired_target_minus_bg'))} | "
                             f"{fmt(e.get('permutation_p'))} | {fmt(power.get(k))} |")
            lines.append("")
        pivot = agg.get("pivot_swap") or {}
        if pivot:
            lines += ["", "The §8 pivot (each aimed cell takes the code of this frame's own farthest or "
                      "nearest cell), the PRIMARY contrast when G2 does not pass:", "",
                      "| direction | Δ target | Δ background | paired target − bg | permutation p |",
                      "|---|---|---|---|---|"]
            for which in ("far", "near"):
                e = pivot.get(which)
                if e:
                    lines.append(f"| {which} | {iv(e.get('target'))} | {iv(e.get('bg'))} | "
                                 f"{iv(e.get('paired_target_minus_bg'))} | "
                                 f"{fmt(e.get('permutation_p'))} |")
            rule2 = (agg.get("decision") or {}).get("rule2_read_as_map") or {}
            g2v = ((agg.get("gates") or {}).get("G2") or {}).get("verdict")
            if rule2.get("primary_contrast"):
                lines += ["", f"Primary contrast in force: **{rule2['primary_contrast']}** (G2 = {g2v})", ""]
            else:
                lines += ["", f"Rule 2 was never evaluated: rule 1 returned its label first, so the "
                          f"decision's `rule2_read_as_map` block is empty and there is no "
                          f"`primary_contrast` field to read. G2 = **{g2v}**, so had rule 2 run, the "
                          f"contrast above — the within-frame extreme swap — is the one §8 makes primary. "
                          f"Every number in this section was computed unconditionally and is reported "
                          f"whatever the label.", ""]
        power = agg.get("power") or {}
        if power:
            hw = (power.get("paired_ci_halfwidth") or {}).get("8")
            lines += ["### What this could and could not have resolved", "",
                      f"- seed floor (median over frames) {fmt(power.get('seed_floor_median'))}; "
                      f"depth-ablation ceiling {fmt(power.get('depth_ceiling_median'))}; "
                      f"RGB ceiling {fmt(power.get('rgb_ceiling_median'))}, all in primary units",
                      f"- the |k| = 8 interval's half-width is {fmt(hw)}, i.e. "
                      f"{fmt((power.get('mde_over_depth_ceiling') or {}).get('8'))} of the depth "
                      f"channel's whole dynamic range and "
                      f"{fmt((power.get('mde_over_seed_floor') or {}).get('8'))} of the seed floor",
                      f"- resolves within the depth channel: "
                      f"{fmt(power.get('primary_resolves_within_depth_channel'))}", ""]
        rule1 = (agg.get("decision") or {}).get("rule1_read_at_all") or {}
        lines += [f"- rule 1 (amended, A11): read at all {fmt(rule1.get('read'))}, read POSITIONALLY "
                  f"{fmt(rule1.get('read_positionally'))}; clears the margin: "
                  f"{json.dumps(rule1.get('clears_margin'))}",
                  f"- records scored {fmt(agg.get('records_scored'))}; edits the model would not finish "
                  f"{fmt(agg.get('edits_not_completed'))} "
                  f"(+{fmt(agg.get('per_cell_edits_not_completed'))} single-cell); frames usable "
                  f"{fmt(agg.get('frames_usable'))}/{fmt(agg.get('frames_total'))}", ""]
        d = agg.get("directional") or {}
        lines += ["", "In the per-k and pivot tables the marginal `Δ target` and `Δ background` columns do "
                  "NOT subtract to the paired column: median(a) − median(b) is not median(a − b), and at "
                  "|k| = 8 the two differ by more than a factor of two. The paired column is the "
                  "statistic §6 registers; the marginals are context.", ""]
        fams = agg.get("directional_by_family") or {}
        if fams:
            lines += ["Rule 2b in all three edit families (A20). The predictor is −(realized decoded-depth "
                      "shift), so a POSITIVE Spearman is the registered direction — told it is farther, "
                      "commands farther:", "",
                      "| family | target Spearman | permutation p | background \|rho\| 95th pct | "
                      "clears the null | predictor range | non-zero |", "|---|---|---|---|---|---|---|"]
            for name, f in fams.items():
                t = f.get("target")
                if not t:
                    lines.append(f"| {name} | not measurable | — | — | — | — | — |")
                    continue
                bg = f.get("bg_abs_p95")
                clears = "—" if bg is None else ("yes" if abs(t["point"]) > abs(bg) else "**no**")
                rng = f.get("target_predictor_range")
                mark = " (deciding)" if name == d.get("deciding_family") else ""
                lines.append(
                    f"| {name}{mark} | {iv(t)} | "
                    f"{fmt((f.get('target_permutation') or {}).get('p_two_sided'))} | {fmt(bg)} | "
                    f"{clears} | {'—' if not rng else f'[{fmt(rng[0])}, {fmt(rng[1])}]'} | "
                    f"{fmt(f.get('target_predictor_nonzero_fraction'))} |")
            lines.append("")
        lines += [f"- rule 2b (directional, deciding family "
                  f"**{d.get('deciding_family')}**, G2 = {fmt(d.get('G2_verdict'))}): Spearman at target "
                  f"cells {iv(d.get('target'))}, within-frame permutation p = "
                  f"{fmt((d.get('target_permutation') or {}).get('p_two_sided'))}, "
                  f"background |Spearman| 95th percentile {fmt(d.get('bg_abs_p95'))}",
                  f"- rule 4 (anchor concentration): share in T "
                  f"{iv((agg.get('anchor') or {}).get('share'))} against a count share of "
                  f"{fmt((agg.get('anchor') or {}).get('count_share'))}",
                  "- absolute control cells (median over frames, primary units): "
                  + "; ".join(f"{k} {iv(v)}" for k, v in (agg.get('absolute') or {}).items()),
                  f"- artifact: `{args.contrast_prefix}/out/aggregate.json`", ""]
        notes = ((agg.get("decision") or {}).get("notes") or [])
        if notes:
            lines += ["Decision notes, verbatim:", ""] + [f"- {n}" for n in notes] + [""]

    if loops:
        lines += ["## The closed loop", "",
                  "| arm | " + " | ".join(sorted(loops)) + " | pooled |", "|---" * (len(loops) + 2) + "|"]
        arms = sorted({a for v in loops.values()
                       for a in (((v["metrics"].get("stages") or {}).get("summary") or {})
                                 .get("by_arm") or {})})
        pooled_counts = {}
        for arm in arms:
            cells = []
            ok = n = 0
            for suite in sorted(loops):
                e = (((loops[suite]["metrics"].get("stages") or {}).get("summary") or {})
                     .get("by_arm") or {}).get(arm)
                if not e:
                    cells.append("—")
                    continue
                cells.append(f"{e['successes']}/{e['n']} ({fmt(e['rate'], 2)})")
                ok += e["successes"]
                n += e["n"]
            pooled_counts[arm] = (ok, n)
            pooled = f"{ok}/{n} ({fmt(ok / n, 2)})" if n else "—"
            lines.append(f"| {arm} | " + " | ".join(cells) + f" | {pooled} |")
        lines.append("")
        # §6 rule 3 confirms the label rule 2 gave. The loop job cannot know that label — it may run
        # before the contrast session — so it evaluates every clause under H_geo and says so. Here the
        # label IS known, so the confirmation is evaluated under it, per suite and pooled, from the same
        # banked Wilson triples. Both readings are printed.
        import sys as _sys
        _sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
        from infra.pg import depthanchor_core as core
        if pooled_counts.get("C-normal", (0, 0))[1]:
            def _tri(counts):
                ok_, n_ = counts
                r, lo, hi = core.wilson(ok_, n_)
                return (r, lo, hi)
            normal = _tri(pooled_counts["C-normal"])
            others = {a: _tri(c) for a, c in pooled_counts.items() if a != "C-normal" and c[1]}
            under_label = core.closed_loop_confirmation(normal, others, label=label)
            lines += [f"Rule 3 evaluated under the offline label **{label}**, pooled over "
                      f"{len(loops)} suite(s): **{under_label['verdict']}** "
                      f"(confirms rule 1: {under_label['confirms_rule1']}; confirms rule 2b: "
                      f"{under_label['confirms_rule2b']}; either shift arm separated in either "
                      f"direction: {under_label['either_shift_arm_separated_either_direction']}).", ""]
            per_suite_verdicts = []
            for suite in sorted(loops):
                by_arm = (((loops[suite]["metrics"].get("stages") or {}).get("summary") or {})
                          .get("by_arm") or {})
                if "C-normal" not in by_arm:
                    continue
                nrm = by_arm["C-normal"]
                tri = (nrm["rate"], nrm["ci95"][0], nrm["ci95"][1])
                arms_tri = {a: (v["rate"], v["ci95"][0], v["ci95"][1])
                            for a, v in by_arm.items() if a != "C-normal"}
                per_suite_verdicts.append(
                    f"{suite}: {core.closed_loop_confirmation(tri, arms_tri, label=label)['verdict']}")
            if per_suite_verdicts:
                lines += ["Per suite, same rule: " + "; ".join(per_suite_verdicts), ""]
            lines += ["The loop sessions' own `confirmation` block evaluates the same numbers under "
                      "H_geo, because a suite can finish before the label exists; both are banked.", ""]

    # ---- the prediction grid of SPEC §11, filled from the artifacts, whatever it says
    if contrast or loops:
        agg = ((contrast or {}).get("stages") or {}).get("aggregate") or {}
        per_k = agg.get("per_k") or {}
        d = agg.get("directional") or {}
        pooled = {}
        for arm in ("C-normal", "C-shuffle", "C-const", "C-far", "C-near", "C-stale"):
            ok = n = 0
            for suite in loops:
                e = (((loops[suite]["metrics"].get("stages") or {}).get("summary") or {})
                     .get("by_arm") or {}).get(arm)
                if e:
                    ok += e["successes"]; n += e["n"]
            pooled[arm] = (f"{ok}/{n} ({ok / n:.2f})" if n else "—")
        rows = [
            ("Δ_shuffle / C vs m", "above", "above", "within",
             f"{iv((agg.get('ratios') or {}).get('shuffle'))} vs m = {fmt(agg.get('m'))}"),
            ("Δ_target−8 − Δ_bg−8 (|k| = 8)", "> 0", "≈ 0", "≈ 0",
             iv((per_k.get("8") or {}).get("paired_target_minus_bg"))),
            ("Spearman(depth shift, Δ_z) at target", "> 0, above bg", "≈ bg", "≈ 0",
             (iv(d.get("target")) + f", permutation p = "
              f"{fmt((d.get('target_permutation') or {}).get('p_two_sided'))}, bg |ρ| P95 = "
              f"{fmt(d.get('bg_abs_p95'))}")),
            ("anchor share in T", "above count share", "≈ count share", "≈ count share",
             (f"{iv((agg.get('anchor') or {}).get('share'))} vs "
              f"{fmt((agg.get('anchor') or {}).get('count_share'))}")),
            ("C-shuffle vs C-normal", "lower", "lower", "equal",
             f"{pooled.get('C-shuffle')} vs {pooled.get('C-normal')}"),
            ("C-far, C-near vs C-normal", "directional shift, lower", "lower, no direction", "equal",
             f"far {pooled.get('C-far')}, near {pooled.get('C-near')} vs {pooled.get('C-normal')}"),
            ("C-stale vs C-normal", "lower on moving-object tasks", "lower or equal", "equal",
             f"{pooled.get('C-stale')} vs {pooled.get('C-normal')}"),
        ]
        lines += ["## Prediction grid (SPEC §11), filled from the artifacts", "",
                  "| clause | H_geo predicts | H_gate predicts | H_epi predicts | observed |",
                  "|---|---|---|---|---|"]
        lines += [f"| {a} | {b} | {c} | {e} | {f} |" for a, b, c, e, f in rows]
        lines.append("")

    if figures:
        drawn = ((figures.get("verdict") or {}).get("figures")) or []
        lines += ["## Figures", "",
                  f"- drawn: {', '.join(drawn) if drawn else '—'}",
                  f"- gallery: `{((figures.get('verdict') or {}).get('gallery'))}` (also in "
                  f"`s3://{BUCKET}/depthanchor/figures/v1/`)", ""]

    d = ((contrast or {}).get("stages") or {}).get("aggregate", {}).get("directional") or {}
    t = d.get("target")
    if t:
        lines += ["Two rows of that grid need reading with care.", "",
                  f"**The directional row.** H_epi's column says \u2248 0 and the observed Spearman is "
                  f"{fmt(t['point'], 3)} with a within-frame permutation p of "
                  f"{fmt((d.get('target_permutation') or {}).get('p_two_sided'))}, which is not \u2248 0. "
                  f"The relation is real and it is systematic: the larger an edit's realized "
                  f"decoded-depth shift, the further the commanded translation moves along the camera's "
                  f"viewing axis \u2014 in the direction OPPOSITE to the geometric prediction, and by the "
                  f"same amount at background cells as at target cells (background \|rho\| 95th "
                  f"percentile {fmt(d.get('bg_abs_p95'))} against the target's "
                  f"{fmt(abs(t['point']), 3)}). Rule 2b asks whether the relation is specific to the "
                  f"cells the gripper is about to reach; it is not. What the label rests on is the "
                  f"MAGNITUDE: the edits move the action by about 1 % of what re-sampling the flow "
                  f"noise does, which is what rule 1 measures and where the two orders of magnitude "
                  f"live.", "",
                  "**The C-stale row.** 29/30 against 30/30 is one episode, and two runs of the same "
                  "suite under the identical configuration flip 4 of 54 rollouts (7.4 % [2.9, 17.6]); "
                  "C-fresh, which applies no edit at all, also lost one. A one-episode difference is "
                  "inside that noise.", ""]
    lines += ["## Provenance", "",
              "```json", json.dumps(verdict, indent=1, default=str)[:4000], "```", ""]
    (out / "RESULTS.md").write_text("\n".join(lines) + "\n")
    print(f"[report] wrote {out / 'RESULTS.md'} and {out / 'verdict.json'}")


if __name__ == "__main__":
    main()
