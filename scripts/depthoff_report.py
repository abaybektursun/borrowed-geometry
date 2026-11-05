#!/usr/bin/env python3
"""DEPTHOFF — pool the four suites' banked rollouts and run the frozen rules once.

WHY THIS EXISTS AND THE PER-SUITE SUMMARY DOES NOT DECIDE ANYTHING. Each suite job banks 50 paired
episodes. At 50 pairs, even PERFECT agreement leaves a 7.1-point bound on the difference (the Wilson upper
bound on a 0-of-50 discordance rate), which is wider than the frozen 5-point margin. So a per-suite verdict
is `underpowered` by construction and must never be quoted. The margin is only decidable on the pooled 200.

    .pgvenv/bin/python scripts/depthoff_report.py --results studies/depthoff/results
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
from typing import Dict, List

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from infra.pg import depthoff_rules as rules      # noqa: E402

CONDITIONS = ("ON", "ON2", "ZERO", "NOGEN")
BROKEN = "BROKEN"


def load_rows(results: pathlib.Path) -> List[Dict[str, object]]:
    """Every banked rollout row, newest run per suite wins. A suite that ran twice keeps only its latest
    prefix — but both are reported, because silently dropping a repeat is how DEPTHOPEN lost a comparison."""
    per_suite: Dict[str, pathlib.Path] = {}
    seen: Dict[str, List[str]] = {}
    for path in sorted(results.glob("loop/*/*/out/rollouts.json")):
        suite = path.parts[-4]
        seen.setdefault(suite, []).append(str(path))
        per_suite[suite] = path              # sorted, so the last is the highest-numbered attempt
    rows: List[Dict[str, object]] = []
    for suite, path in sorted(per_suite.items()):
        payload = json.loads(path.read_text())
        for r in payload:
            r["_source"] = str(path)
            rows.append(r)
    if len(seen) != len(per_suite) or any(len(v) > 1 for v in seen.values()):
        print(json.dumps({"note": "suites with more than one banked attempt", "attempts": seen}, indent=1))
    return rows


def pooled_outcomes(rows: List[Dict[str, object]]) -> Dict[str, object]:
    """Pair on (suite, task, episode) across conditions, keeping only fully-populated episodes."""
    by_cond: Dict[str, Dict[str, int]] = {}
    for r in rows:
        cond = str(r.get("condition") or r.get("arm"))
        pid = str(r.get("pair_id") or f"{r['suite']}/{r['task_id']}/ep{r.get('episode', 0)}")
        by_cond.setdefault(cond, {})[pid] = int(bool(r["success"]))
    present = [c for c in CONDITIONS if c in by_cond]
    common = None
    for c in present:
        keys = set(by_cond[c])
        common = keys if common is None else (common & keys)
    pair_ids = sorted(common or [])
    outcomes = {c: [by_cond[c][p] for p in pair_ids] for c in present}
    if BROKEN in by_cond:
        outcomes[BROKEN] = [by_cond[BROKEN][p] for p in sorted(by_cond[BROKEN])]
    dropped = {c: sorted(set(by_cond[c]) - set(pair_ids)) for c in present}
    return {"outcomes": outcomes, "pair_ids": pair_ids,
            "dropped_unpaired": {c: v for c, v in dropped.items() if v}}


def per_suite_rates(rows: List[Dict[str, object]]) -> Dict[str, object]:
    """Reported for the record and for the figures. NOT a verdict — see this file's docstring."""
    out: Dict[str, object] = {}
    suites = sorted({str(r["suite"]) for r in rows})
    for suite in suites:
        mine = [r for r in rows if r["suite"] == suite]
        out[suite] = {}
        for cond in sorted({str(x.get("condition") or x.get("arm")) for x in mine}):
            hits = [r for r in mine if (r.get("condition") or r.get("arm")) == cond]
            k = sum(1 for r in hits if r["success"])
            out[suite][cond] = rules.wilson(k, len(hits))
    return out


def latency(rows: List[Dict[str, object]]) -> Dict[str, object]:
    import numpy as np
    out: Dict[str, object] = {}
    for cond in sorted({str(r.get("condition") or r.get("arm")) for r in rows}):
        mine = [r for r in rows if (r.get("condition") or r.get("arm")) == cond]
        secs = [float(r["seconds"]) for r in mine]
        calls = [int((r.get("meta") or {}).get("calls") or 0) for r in mine]
        per_call = [s / k for s, k in zip(secs, calls) if k > 0]
        steps = [int(r.get("n_steps") or 0) for r in mine]
        out[cond] = {
            "episodes": len(mine),
            "median_seconds_per_episode": round(float(np.median(secs)), 2) if secs else None,
            "median_seconds_per_call": round(float(np.median(per_call)), 4) if per_call else None,
            "median_calls": int(np.median(calls)) if calls else None,
            "median_steps": int(np.median(steps)) if steps else None,
        }
    on = out.get("ON", {}).get("median_seconds_per_call")
    on2 = out.get("ON2", {}).get("median_seconds_per_call")
    nogen = out.get("NOGEN", {}).get("median_seconds_per_call")
    if on and nogen:
        # ORDERING CONFOUND, found on the job's first two rollouts: conditions run ON, ON2, ZERO, NOGEN
        # within each episode, so ON is always first and absorbs any warm-up. The very first episode showed
        # ON at 47 s against ON2 at 26 s for BIT-IDENTICAL work (same 128 steps, same scalar). ON2 is the
        # warm-up-free depth-on reference, so the headline multiple is quoted against ON2 and both are
        # reported. If they disagree materially the ordering is contaminating the measurement and the
        # ON-based figure must not be quoted.
        cost = {"on_seconds_per_call": on, "nogen_seconds_per_call": nogen,
                "multiple_vs_on": round(on / nogen, 3),
                "saving_pct_vs_on": round(100.0 * (on - nogen) / on, 2),
                "why": "the inference cost of the depth block, measured. This lineage has quoted a 4.4x "
                       "figure with no artifact behind it; this is the artifact, and it is a per-call "
                       "wall-clock ratio on one L40S.",
                "ordering_caveat": "ON runs first in every episode and absorbs warm-up; ON2 is the "
                                   "warm-up-free depth-on reference and is what the headline quotes."}
        if on2:
            cost["on2_seconds_per_call"] = on2
            cost["multiple"] = round(on2 / nogen, 3)
            cost["saving_pct"] = round(100.0 * (on2 - nogen) / on2, 2)
            cost["on_vs_on2_ratio"] = round(on / on2, 3)
            cost["ordering_contaminated"] = bool(abs(on / on2 - 1.0) > 0.10)
        else:
            cost["multiple"] = cost["multiple_vs_on"]
            cost["saving_pct"] = cost["saving_pct_vs_on"]
        out["_depth_cost"] = cost
    return out


def steps_to_success(rows: List[Dict[str, object]]) -> Dict[str, object]:
    """SPEC §3 R5: on pairs BOTH conditions complete, does the removal arm take longer to get there?"""
    import numpy as np
    by: Dict[str, Dict[str, Dict[str, int]]] = {}
    for r in rows:
        cond = str(r.get("condition") or r.get("arm"))
        pid = str(r.get("pair_id") or f"{r['suite']}/{r['task_id']}/ep{r.get('episode', 0)}")
        by.setdefault(cond, {})[pid] = {"success": int(bool(r["success"])),
                                        "steps": int(r.get("n_steps") or 0)}
    out: Dict[str, object] = {}
    on = by.get("ON", {})
    for cond in ("ON2", "ZERO", "NOGEN"):
        arm = by.get(cond, {})
        both = [p for p in on if p in arm and on[p]["success"] and arm[p]["success"]]
        if not both:
            out[cond] = None
            continue
        d = [arm[p]["steps"] - on[p]["steps"] for p in both]
        out[cond] = {"n_both_succeed": len(both),
                     "median_step_delta": float(np.median(d)),
                     "mean_step_delta": round(float(np.mean(d)), 2),
                     "on_median_steps": float(np.median([on[p]["steps"] for p in both])),
                     "arm_median_steps": float(np.median([arm[p]["steps"] for p in both]))}
    return out


def results_md(report: Dict) -> str:
    """The results table, GENERATED from the verdict rather than typed. DEPTHOPEN's table printed dashes
    for a session because it read flat field names that were nested; nothing here is hand-entered."""
    L: List[str] = ["# DEPTHOFF — results", "",
                    "Generated by `scripts/depthoff_report.py` from `results/verdict.json`. Do not edit by "
                    "hand: rerun the script.", ""]
    n = report.get("n_paired_episodes")
    L += [f"**{n} paired episodes**, {len(report.get('suites') or [])} suites, "
          "same task / initial state / seed across every condition.", ""]

    L += ["## Pooled success per condition", "",
          "| condition | successes | rate | 95 % Wilson |", "|---|---|---|---|"]
    for c in ("ON", "ON2", "ZERO", "NOGEN", "BROKEN"):
        w = (report.get("pooled_rates") or {}).get(c)
        if not w:
            continue
        L.append(f"| {c} | {w['k']}/{w['n']} | **{w['rate'] * 100:.1f} %** | "
                 f"[{w['lo'] * 100:.1f}, {w['hi'] * 100:.1f}] |")
    L.append("")

    decided = report.get("decided") or {}
    gates = decided.get("gates") or {}
    if gates:
        L += ["## Gates", "", "| gate | verdict | reading |", "|---|---|---|"]
        gi, gc = gates.get("G-instrument"), gates.get("G-control")
        if gi:
            L.append(f"| G-instrument (ON >= {gi['floor']}) | **{gi['verdict']}** | "
                     f"ON {gi['on']['rate'] * 100:.1f} % against published "
                     f"{' / '.join(str(x) for x in gi['published_per_suite'])} |")
        if gc:
            b = gc.get("broken")
            L.append(f"| G-control (BROKEN <= {gc['ceiling']}) | **{gc['verdict']}** | "
                     + (f"BROKEN {b['k']}/{b['n']} = {b['rate'] * 100:.1f} %" if b else "not run") + " |")
        gf = gates.get("G-floor")
        if gf:
            L.append(f"| G-floor (ON vs identical re-run) | reported | "
                     f"**{gf['n_discordant']} of {gf['n_pairs']}** episodes disagree "
                     f"({gf['rate'] * 100:.1f} %); DEPTHANCHOR's cross-instance figure was 7.4 % |")
        L.append("")

    arms = decided.get("arms") or {}
    if arms:
        delta = (decided.get("frozen") or {}).get("delta_points")
        L += [f"## The paired differences, against a frozen {delta:g}-point margin", "",
              "| arm | ON − arm | 95 % interval | deciding half-width | discordant | rule 1 | rule 2 | "
              "**verdict** |", "|---|---|---|---|---|---|---|---|"]
        for name, p in arms.items():
            iv = p["rule1"]["diff_on_minus_arm"]
            d = p["rule1"]["discordance"]
            L.append(f"| {name} | {iv['point']:+.2f} pts | [{iv['lo']:+.2f}, {iv['hi']:+.2f}] | "
                     f"{p['rule1']['deciding_half_width']:.2f} | {d['n_discordant']}/{d['n_pairs']} "
                     f"(p={d['mcnemar_exact_p']:.3f}) | {p['rule1']['verdict']} | {p['rule2']['verdict']} "
                     f"| **{p['rule3']['verdict']}** |")
        L.append("")
        for name, p in arms.items():
            L.append(f"- **{name}** — {p['rule3']['why']}")
        L.append("")

    frag = report.get("verdict_fragility") or {}
    if frag:
        L += ["### How much each verdict rests on one episode", "",
              "Added after the critic pass. The critic established that ZERO's interval upper bound landing "
              "exactly on +5.00 is **not** a bootstrap-seed artefact — the exact 97.5th percentile is "
              "deterministic given the discordance counts — but that it **is** movable by a single episode. "
              "Rather than assert that, it is measured: each arm's verdict is re-run with every one of the "
              "200 episodes flipped in turn.", "",
              "| arm | verdict | single episode flips that would change it | changes to |",
              "|---|---|---|---|"]
        for name, f in frag.items():
            L.append(f"| {name} | **{f['verdict']}** | {f['n_single_episode_flips_that_change_it']} of 200 | "
                     f"{', '.join(f['changes_to']) or '—'} |")
        L.append("")
        for name, f in frag.items():
            L.append(f"- **{name}** — {f['reading']}")
        L.append("")

    br = (report.get("pooled_rates") or {}).get("BROKEN")
    on_r = (report.get("pooled_rates") or {}).get("ON")
    if br and on_r:
        L += ["### What the positive control does and does not license", "",
              f"Swapping in another task's agentview image takes the same policy on the same suite from "
              f"**{on_r['k']}/{on_r['n']}** to **{br['k']}/{br['n']}**. Two things follow, and only two.", "",
              "**It does license** reading NOGEN's result as non-vacuous. The agentview image is decisively "
              "load-bearing for these tasks, so 'removing the depth block changed nothing' cannot be "
              "explained away as 'this loop is insensitive to everything' or 'these tasks are solved from "
              "the wrist camera and proprioception alone'. The loop can see, and it still does not need the "
              "depth block built from what it sees.", "",
              "**It does not license** any claim that depth is useless to a policy in general. LIBERO is a "
              "tabletop at a fixed camera; nothing here tests a task whose solution requires 3-D geometry "
              "(occlusion, containers, reaching past an obstacle). The honest scope is: on LIBERO, with this "
              "checkpoint, the depth pathway is droppable. Whether it would matter on a task that needs "
              "geometry is untested and is a different experiment.", ""]

    cost = (report.get("latency") or {}).get("_depth_cost")
    if cost:
        ref = "ON2" if cost.get("on2_seconds_per_call") else "ON"
        refsec = cost.get("on2_seconds_per_call") or cost["on_seconds_per_call"]
        L += ["## The measured inference cost of the depth block", "",
              f"Per action call, median wall clock on one L40S: {ref} (depth on) "
              f"**{refsec:.4f} s**, NOGEN (depth off) **{cost['nogen_seconds_per_call']:.4f} s** — the "
              f"depth block costs **{cost['multiple']:.2f}×**, so switching it off saves "
              f"**{cost['saving_pct']:.1f} %**.", "",
              "This replaces the 4.4× figure quoted in DEPTHOPEN's SPEC §1, which has no artifact anywhere "
              "in this lineage.", ""]
        if cost.get("on2_seconds_per_call"):
            L += [f"Quoted against **ON2**, not ON: conditions run ON, ON2, ZERO, NOGEN within each "
                  f"episode, so ON runs first and absorbs warm-up. ON is "
                  f"{cost['on_seconds_per_call']:.4f} s/call, {cost['on_vs_on2_ratio']:.2f}× ON2 for "
                  f"bit-identical work; ordering contaminated: "
                  f"**{cost.get('ordering_contaminated')}**.", ""]

    r5 = report.get("steps_to_success") or {}
    if any(r5.values()):
        L += ["## Steps to success, on episodes both conditions complete", "",
              "| arm | pairs both succeed | median step delta | ON median | arm median |",
              "|---|---|---|---|---|"]
        for name, v in r5.items():
            if not v:
                continue
            L.append(f"| {name} | {v['n_both_succeed']} | {v['median_step_delta']:+.1f} | "
                     f"{v['on_median_steps']:.0f} | {v['arm_median_steps']:.0f} |")
        L.append("")

    per = report.get("per_suite_rates_NOT_A_VERDICT") or {}
    if per:
        conds = [c for c in ("ON", "ON2", "ZERO", "NOGEN", "BROKEN")
                 if any(c in per[s] for s in per)]
        L += ["## Per suite — for the record, NOT a verdict", "",
              "50 paired episodes leave a 7.1-point bound even at perfect agreement, wider than the frozen "
              "margin. No per-suite verdict is readable; the pooled row above is the answer.", "",
              "| suite | " + " | ".join(conds) + " |", "|---" * (len(conds) + 1) + "|"]
        for s in sorted(per):
            cells = []
            for c in conds:
                w = per[s].get(c)
                cells.append(f"{w['k']}/{w['n']}" if w else "—")
            L.append(f"| {s} | " + " | ".join(cells) + " |")
        L.append("")
    return "\n".join(L) + "\n"


def verdict_fragility(outcomes: Dict[str, List[int]]) -> Dict[str, object]:
    """How many single-episode flips would change each arm's frozen rule-1 verdict.

    Added 2026-09-11 after the critic pass. ZERO's interval upper bound landed EXACTLY on the +5.00 margin,
    and the critic established two things about it: the bound is NOT bootstrap-seed-fragile (it derived the
    exact 97.5th percentile analytically from the discordance counts — a_only=8, b_only=5, n=200 puts it
    deterministically at diff=10, i.e. 5.0 points, reproduced at 2,000,000 resamples across 500 seeds), but
    it IS fragile to a single EPISODE: one fewer ON-only win among the discordant pairs moves the exact bound
    to 4.50 and flips the verdict from `inconclusive` to `no_loss`.

    That distinction matters and was nowhere in the write-up, so it is measured here rather than asserted.
    A verdict that one episode can move is reported as such.
    """
    on = list(outcomes["ON"])
    out: Dict[str, object] = {}
    for name in ("ZERO", "NOGEN"):
        if name not in outcomes:
            continue
        arm = list(outcomes[name])
        base = rules.rule1(on, arm, arm_name=name)["verdict"]
        flips: List[Dict[str, object]] = []
        for i in range(len(arm)):
            trial = list(arm)
            trial[i] = 1 - trial[i]
            v = rules.rule1(on, trial, arm_name=name)["verdict"]
            if v != base:
                flips.append({"episode_index": i, "was": arm[i], "becomes": trial[i], "verdict": v})
        out[name] = {
            "verdict": base,
            "n_single_episode_flips_that_change_it": len(flips),
            "changes_to": sorted({str(f["verdict"]) for f in flips}),
            "examples": flips[:4],
            "reading": (f"{base} is robust to any single episode flipping" if not flips else
                        f"{base} would become {sorted({str(f['verdict']) for f in flips})} if any of "
                        f"{len(flips)} single episodes had gone the other way — the verdict rests on one "
                        f"episode, and that is a property of the data, not of the bootstrap seed"),
        }
    return out


def trajectory_effect(rows: List[Dict[str, object]], *, seed: int = 20260911,
                      n_resamples: int = 10_000) -> Dict[str, object]:
    """Registered 2026-09-11 mid-run, while SUCCESS was a complete tie (0 discordant of 18, every condition
    at 18/18), so it cannot have been shaped around an outcome. The trigger was the noise-floor control, not
    a result: ON vs ON2 matched step counts on only 6 of 19 pairs, so the loop is NOT deterministic.

    Binary success at a ceiling is a blunt instrument. |steps(arm) - steps(ON)| per episode is the same
    question asked continuously, and ON2 gives it a matched null: whatever an identical re-run does to the
    trajectory is the floor. If a removal arm moves the trajectory MORE than the re-run does, the depth
    pathway measurably affects behaviour even where it does not change the outcome — a far more defensible
    statement than "no loss" alone, and the one the early numbers point at (ON2 median 2 steps, NOGEN 4,
    ZERO 7).

    Reported, never gated: no frozen rule reads this, and it cannot change rule 1's or rule 3's verdict.
    """
    import numpy as np
    steps: Dict[str, Dict[str, int]] = {}
    for r in rows:
        cond = str(r.get("condition") or r.get("arm"))
        pid = str(r.get("pair_id") or f"{r['suite']}/{r['task_id']}/ep{r.get('episode', 0)}")
        steps.setdefault(cond, {})[pid] = int(r.get("n_steps") or 0)
    on, on2 = steps.get("ON", {}), steps.get("ON2", {})
    out: Dict[str, object] = {}
    for cond in ("ZERO", "NOGEN"):
        arm = steps.get(cond, {})
        pairs = sorted(set(on) & set(on2) & set(arm))
        if len(pairs) < 5:
            out[cond] = None
            continue
        null = np.array([abs(on2[p] - on[p]) for p in pairs], dtype=float)
        test = np.array([abs(arm[p] - on[p]) for p in pairs], dtype=float)
        point = float(np.median(test) - np.median(null))
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, len(pairs), size=(n_resamples, len(pairs)))
        draws = np.median(test[idx], axis=1) - np.median(null[idx], axis=1)
        lo, hi = (float(v) for v in np.percentile(draws, [2.5, 97.5]))
        out[cond] = {
            "n_pairs": len(pairs),
            "median_abs_step_delta_arm_vs_on": float(np.median(test)),
            "median_abs_step_delta_on2_vs_on_null": float(np.median(null)),
            "excess_over_null_steps": round(point, 2),
            "ci95": [round(lo, 2), round(hi, 2)],
            "excludes_zero": bool(lo > 0 or hi < 0),
            "reading": ("this arm moves the trajectory further than an identical re-run does, so the depth "
                        "pathway affects behaviour measurably" if lo > 0 else
                        "this arm moves the trajectory no further than an identical re-run does"),
        }
    out["_why"] = ("ON2 supplies the matched null for a continuous measure. Success at a ceiling cannot "
                   "resolve small effects; step count can. Never gated.")
    return out


def cap_mechanism(rows: List[Dict[str, object]]) -> Dict[str, object]:
    """Registered 2026-09-11 from the first episodes, BEFORE any outcome tally: the specific mechanism by
    which "more steps" would turn into "fewer successes".

    ZERO was observed taking ~12 % more steps than ON while still completing (145 vs 128, 147 vs 132). If
    that inflation is systematic, the way it becomes a real loss is an episode running out of horizon: ON
    finishes inside the cap and the removal arm does not. So for each arm count the episodes where ON
    succeeded and the arm failed AT the step cap, which separates "ran out of time" from "did the wrong
    thing". Reported, never gated — no frozen rule reads it.
    """
    by: Dict[str, Dict[str, Dict[str, object]]] = {}
    for r in rows:
        cond = str(r.get("condition") or r.get("arm"))
        pid = str(r.get("pair_id") or f"{r['suite']}/{r['task_id']}/ep{r.get('episode', 0)}")
        m = r.get("meta") or {}
        by.setdefault(cond, {})[pid] = {
            "success": bool(r["success"]), "steps": int(r.get("n_steps") or 0),
            "cap": int(m.get("steps_cap") or 0)}
    on = by.get("ON", {})
    out: Dict[str, object] = {}
    for cond in ("ON2", "ZERO", "NOGEN"):
        arm = by.get(cond, {})
        both = sorted(set(on) & set(arm))
        if not both:
            out[cond] = None
            continue
        on_win = [p for p in both if on[p]["success"] and not arm[p]["success"]]
        at_cap = [p for p in on_win if arm[p]["cap"] and arm[p]["steps"] >= arm[p]["cap"]]
        out[cond] = {"on_succeeded_arm_failed": len(on_win),
                     "of_those_arm_hit_the_step_cap": len(at_cap),
                     "not_at_cap": len(on_win) - len(at_cap),
                     "example_pair_ids_at_cap": at_cap[:5],
                     "reading": ("no episode where ON won and this arm lost" if not on_win else
                                 f"{len(at_cap)} of {len(on_win)} losses are the arm running out of horizon "
                                 f"rather than acting wrongly")}
    return out


def determinism(rows: List[Dict[str, object]]) -> Dict[str, object]:
    """How deterministic the loop is, measured on step counts rather than on success.

    Success is coarse: two rollouts can differ throughout and still both succeed. Step count is a much
    finer probe of the same question, so ON vs ON2 on `n_steps` characterises the noise floor far better
    than the success discordance alone. If every ON/ON2 pair has an identical step count the process is
    bit-deterministic in-process, and then any flip a removal arm produces is causal rather than noise —
    which is exactly what rule 2 needs to know. Reported, never gated: nothing in the frozen rules reads it.
    """
    import numpy as np
    steps: Dict[str, Dict[str, int]] = {}
    for r in rows:
        cond = str(r.get("condition") or r.get("arm"))
        pid = str(r.get("pair_id") or f"{r['suite']}/{r['task_id']}/ep{r.get('episode', 0)}")
        steps.setdefault(cond, {})[pid] = int(r.get("n_steps") or 0)
    on = steps.get("ON", {})
    out: Dict[str, object] = {}
    for cond in ("ON2", "ZERO", "NOGEN"):
        arm = steps.get(cond, {})
        both = sorted(set(on) & set(arm))
        if not both:
            out[cond] = None
            continue
        same = sum(1 for p in both if on[p] == arm[p])
        d = [abs(arm[p] - on[p]) for p in both]
        out[cond] = {"n_pairs": len(both), "identical_step_count": same,
                     "fraction_identical": round(same / len(both), 4),
                     "median_abs_step_delta": float(np.median(d)),
                     "max_abs_step_delta": int(max(d))}
    if out.get("ON2"):
        out["_reading"] = (
            "ON2 identical on every pair = the in-process loop is bit-deterministic, so a removal arm's "
            "flips are causal, not noise. ON2 differing on some pairs = a genuine noise floor, which is "
            "what rule 2 compares against."
            if out["ON2"]["fraction_identical"] == 1.0 else
            f"ON2 matches ON's step count on {out['ON2']['fraction_identical'] * 100:.1f}% of pairs, so the "
            f"loop is NOT bit-deterministic and rule 2's floor is doing real work.")
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="studies/depthoff/results")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    results = pathlib.Path(args.results)
    rows = load_rows(results)
    if not rows:
        raise SystemExit(f"no banked rollouts under {results}/loop/*/*/out/rollouts.json")

    paired = pooled_outcomes(rows)
    outcomes = paired["outcomes"]
    report: Dict[str, object] = {
        "n_rows": len(rows),
        "suites": sorted({str(r["suite"]) for r in rows}),
        "n_paired_episodes": len(paired["pair_ids"]),
        "dropped_unpaired": paired["dropped_unpaired"],
        "pooled_rates": {c: rules.wilson(sum(v), len(v)) for c, v in outcomes.items()},
        "per_suite_rates_NOT_A_VERDICT": per_suite_rates(rows),
        "latency": latency(rows),
        "steps_to_success": steps_to_success(rows),
        "determinism": determinism(rows),
        "cap_mechanism": cap_mechanism(rows),
        "trajectory_effect": trajectory_effect(rows),
    }
    if "ON" in outcomes and "ON2" in outcomes and paired["pair_ids"]:
        report["decided"] = rules.decide(outcomes)
        report["headline"] = report["decided"]["headline"]
        report["verdict_fragility"] = verdict_fragility(outcomes)
    else:
        report["decided"] = {"verdict": "not_decidable_yet",
                             "why": "pooled ON and ON2 are both needed"}

    out_path = pathlib.Path(args.out) if args.out else results / "verdict.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=1))
    (results / "RESULTS.md").write_text(results_md(report))
    # the console print stays small: the headline, the gates, and the cost
    print(json.dumps({"n_paired_episodes": report["n_paired_episodes"],
                      "pooled_rates": report["pooled_rates"],
                      "headline": report.get("headline"),
                      "gates": {k: v["verdict"] for k, v in
                                (report.get("decided", {}).get("gates") or {}).items()
                                if isinstance(v, dict) and "verdict" in v},
                      "depth_cost": report["latency"].get("_depth_cost"),
                      "written": str(out_path)}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
