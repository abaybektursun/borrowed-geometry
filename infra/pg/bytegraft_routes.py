"""BYTEGRAFT reads that decide the next step (SPEC.md §3.7, §5.4, §8, §10; RESEARCH_methods.md "First five rounds"). Pure functions on
saved numbers, so every outcome row has a test on synthetic reads. Each table row holds its lesson and its next step, so a job's LESSONS.md reads as
the plan does. Lines marked [I] are this file's readings of a phrase with no number in the spec. They are proposals, fixed at pre-registration 2.

Fail loud: no try/except, no fallback.
"""
from __future__ import annotations

import math

import numpy as np

from infra.pg import bytegraft_score as Z

GAP_LINE = 15.0             # points, §8
HALF = 0.5
RATIO_LINE = 0.75           # §3.7
SE_COST_LINE = 1.25         # §3.4: `check` rises to 250 when clustering costs more than 25% of the SE
T_LINE = 5.0                # §10: F's lower bound on gain over S, per task
T_SHORT = 6
SCALAR_LINE = 3.0           # RESEARCH_methods.md round 1
EARLY_ALPHA, LATE_ALPHA = 0.2, 0.8   # [I] "near α 0.2", "only near α 1"
DENSE_SHARE, TOP_RANK = 0.10, 5      # [I] "sparse" and "in top 5"; RL read 1.0% to 4.1% at mean rank 2.14 to 2.39
BOOT_DRAWS, BOOT_SEED = 2000, 20261105
DEFAULT_LINE = 5.0          # round 2: "beats no coherence by ≥ 5 points"
MOST_SHARE = 0.5            # [I] "most of the coherence gain"
FIT_FLAT_SE = 1.0           # [I] "flat on fresh `check`": under 1 paired SE


GAP_TABLE = {
    "generalizes": ("the skill generalizes to words it never saw", "proceed on fresh sets"),
    "rote_share": ("much of the gain is rote spelling of listed words",
                   "run two tracks: procedure on fresh words, rote through row writes on published words"),
    "listed_words": ("the measured skill is mostly listed words",
                     "add a published-word stratum to check and the held-out set by word partition, as a stated change, and begin W3's addendum early"),
    "disagree": ("the two reads disagree in a way we did not plan for",
                 "sample read of 50 items per task, review the fresh sets, write what we find, and rerun"),
}
FORCED_TABLE = {
    "rises": ("the body can use letters when it sees them",
              "patch boundary_predictor_module and head boundary classes so decode gets that parse on quoted strings, a new family"),
    "flat": ("the parse is not S's limit", "read the decoder"),
}


def gap_route(gap_p: float, gap_f: float, se_f: float) -> dict:
    """§8's gap table, read top to bottom on `decode`. `se_f` is the paired SE of gap_f."""
    if gap_f >= GAP_LINE:
        route = "generalizes"
    elif gap_f >= 2 * se_f and gap_p >= 2 * gap_f:
        route = "rote_share"
    elif gap_f < 2 * se_f and gap_p >= GAP_LINE:
        route = "listed_words"
    else:
        route = "disagree"
    lesson, step = GAP_TABLE[route]
    return {"route": route, "gap_p": gap_p, "gap_f": gap_f, "se_f": se_f, "lesson": lesson, "next": step}


def forced_route(rise: float, se: float) -> dict:
    """§8's forced parse table. `rise` is S's `ffold` under the forced parse less the plain parse, in points. A fall reads flat."""
    route = "rises" if rise > 2 * se else "flat"
    lesson, step = FORCED_TABLE[route]
    return {"route": route, "rise": rise, "se": se, "lesson": lesson, "next": step}


# ------------------------------------------------------------------------------------------------ S50
def ladder_below(rung: int, ladder: list) -> int:
    return ladder[ladder.index(rung) - 1]


def p0_at(rows: list, cap: int):
    """§3.7: at or under `cap`, largest G on `check`, then smallest N, then entry id. Returns the row, or None."""
    legal = [r for r in rows if r["N"] <= cap and r.get("G_check") is not None]
    return min(legal, key=lambda r: (-r["G_check"], r["N"], r["id"])) if legal else None


def s50_read(rows: list, gap: float, rungs: list, ladder: list, extended: bool = False) -> dict:
    """§3.7. `rows` are class N entries with a patch. A patch size's best is the best entry at or under it. `extended` says the patch sizes
    under the first were already read, so the extension runs once. A gap at or under 0 has no half to reach."""
    by_rung = {}
    for r in rungs:
        best = p0_at(rows, r)
        by_rung[r] = None if best is None else {"id": best["id"], "G": best["G_check"], "fraction": best["G_check"] / gap if gap > 0 else 0.0}
    reached = [r for r in rungs if gap > 0 and by_rung[r] is not None and by_rung[r]["G"] >= HALF * gap]
    out = {"gap": gap, "by_rung": {str(k): v for k, v in by_rung.items()}}
    if not reached:
        top = rungs[-1]
        fraction = max((v["fraction"] for v in by_rung.values() if v), default=0.0)
        return {**out, "S50": None, "ratio": None, "route": "no_rung", "cap": top, "best_fraction": fraction,
                "lesson": "no patch size reaches half the gap, so Δ does not compress in these bases yet",
                "next": "cap at 10⁸ and lead with fit-based entries, reporting the best fraction reached"}
    s50 = reached[0]
    ratio = by_rung[s50]["fraction"]
    if s50 == ladder[ladder.index(rungs[0])] and not extended and ladder.index(s50) > 0:
        return {**out, "S50": s50, "ratio": ratio, "route": "extend", "cap": s50, "lesson": "half the gap sits at the first patch size",
                "next": "extend to 316 and 100 once"}
    if ratio <= RATIO_LINE:
        return {**out, "S50": s50, "ratio": ratio, "route": "cap_at_s50", "cap": s50, "lesson": f"half the gap at N = {s50} with room above P0",
                "next": "S50 is the cap"}
    cap = ladder_below(s50, ladder)
    return {**out, "S50": s50, "ratio": ratio, "route": "step_down", "cap": cap, "lesson": f"ratio {ratio:.2f} leaves little room above P0 at {s50}",
            "next": f"step down one patch size, to {cap}, so there is room above P0"}


def stage_b_rungs(s50, ladder: list) -> list:
    """§8: the 2 patch sizes around stage A's S50, or the top two when no patch size reaches half."""
    if s50 is None:
        return ladder[-2:]
    i = ladder.index(s50)
    return ladder[max(0, i - 1):i + 1]


def best_lr(grid: dict) -> float:
    """Round 2: the LR with the best `dev`. A tie goes to the smaller step."""
    return max(grid, key=lambda lr: (grid[lr], -lr))


def caps_of(cap: int, ladder: list) -> list:
    """W1's two caps: the cap and the cap over 10, which is two patch sizes down."""
    i = ladder.index(cap)
    return [cap, ladder[i - 2]] if i >= 2 else [cap]


# ------------------------------------------------------------------------------------------------ SE, k, T
def discordance(rows_a: list, rows_b: list) -> float:
    a, b = {r["id"]: r["correct"] for r in rows_a}, {r["id"]: r["correct"] for r in rows_b}
    assert set(a) == set(b), "pairs need the same items"
    return sum(bool(a[i]) != bool(b[i]) for i in a) / len(a)


def clustered_k(rows_a: list, rows_b: list, draws: int = BOOT_DRAWS) -> dict:
    """§5.4 k: the bootstrap SE over words and sentences, over the item-level SE of the same pair. §3.4 raises `check` past 1.25.
    The item-level SE is 100·√((d − D²)/n), D the mean paired difference. §5.4's √(d/n) is the same at small D. F against S has a
    large D, and all its discordant items point one way, so √(d/n) there would read k low by up to 30% (NOTES_arms)."""
    pair = Z.bootstrap_pair(rows_a, rows_b, draws, BOOT_SEED)
    d = discordance(rows_a, rows_b)
    plain = 100.0 * math.sqrt(max(d - (pair["d"] / 100.0) ** 2, 0.0) / len(rows_a))
    k = pair["se"] / plain if plain > 0 else None
    return {"k": k, "se_clustered": pair["se"], "se_plain": plain, "discordance": d, "raise_check": k is not None and k > SE_COST_LINE}


def task_value(rows: list, task: str):
    """Percent correct, or adjusted = max(0, recall on Yes + recall on No − 100) on the two Yes/No tasks (§10 `broad`)."""
    return Z.adjusted(rows) if task in Z.YES_NO else 100.0 * sum(r["correct"] for r in rows) / len(rows)


def task_bound(rows_a: list, rows_b: list, task: str, draws: int = BOOT_DRAWS, seed: int = BOOT_SEED) -> dict:
    """Gain of a over b on one task with its 2.5% bound, resampling units. Rows of one task, on the same items."""
    a = sorted((r for r in rows_a if r["task"] == task), key=lambda r: r["id"])
    b = sorted((r for r in rows_b if r["task"] == task), key=lambda r: r["id"])
    assert [r["id"] for r in a] == [r["id"] for r in b], f"{task}: pairs need the same items"
    rng = np.random.default_rng(seed)
    n = len(a)
    gain = task_value(a, task) - task_value(b, task)
    values = []
    for _ in range(draws):
        pick = rng.integers(0, n, n)
        left, right = task_value([a[i] for i in pick], task), task_value([b[i] for i in pick], task)
        if left is not None and right is not None:
            values.append(left - right)
    return {"gain": gain, "lo": float(np.percentile(values, 2.5)), "hi": float(np.percentile(values, 97.5))}


def task_set(rows_f: list, rows_s: list, tasks: list, draws: int = BOOT_DRAWS) -> dict:
    """§10: T holds the tasks where F's lower bound on gain over S exceeds 5 points on `check`."""
    bounds = {t: task_bound(rows_f, rows_s, t, draws) for t in tasks}
    chosen = sorted(t for t, b in bounds.items() if b["lo"] > T_LINE)
    return {"T": chosen, "bounds": bounds, "short": len(chosen) < T_SHORT}


def broad_need(n_tasks: int) -> int:
    """At least 80% of T, rounded up."""
    return math.ceil(0.8 * n_tasks - 1e-9)


# ------------------------------------------------------------------------------------------------ outcome tables
def table(rows: list) -> list:
    """(id, fired, lesson, next), as dicts, in plan order."""
    return [{"id": i, "fired": bool(fired), "lesson": lesson, "next": step} for i, fired, lesson, step in rows]


def disagreement_read(rows: list) -> dict:
    """K6: `disagree` rows to the share of positions where F's top class differs, F's rank in S, and the entropy ratio."""
    positions = [p for r in rows for p in r["positions"]]
    differ = [p for p in positions if p["S"]["top"] != p["F"]["top"]]
    share = len(differ) / len(positions)
    rank = float(np.mean([p["F_rank_in_S"] for p in differ])) if differ else None
    entropy_s, entropy_f = float(np.mean([p["S"]["entropy"] for p in positions])), float(np.mean([p["F"]["entropy"] for p in positions]))
    return {"share_differ": share, "mean_F_rank_in_S": rank, "entropy_ratio": entropy_f / entropy_s if entropy_s else None}


def round1_table(r: dict) -> list:
    """RESEARCH_methods.md round 1 outcomes that §8's tables do not hold. `r`: gap_f, best_part_share, scalar, alpha (G by α on the
    all-parts line), gap, s50, values (all stored numbers of the model), nodelta_wins, disagreement. A read not taken yet is None and fires nothing."""
    gap = r["gap"]
    part = r.get("best_part_share")
    d = r.get("disagreement") or {}
    alpha = r.get("alpha") or {}
    share, rank = d.get("share_differ"), d.get("mean_F_rank_in_S")
    return table([
        ("part_holds_half", part is not None and r["gap_f"] >= GAP_LINE and part >= HALF, "the skill lives in that part", "round 2 on that part, CH6"),
        ("parts_together", part is not None and r["gap_f"] >= GAP_LINE and part < HALF, "parts work together, and Stage 2's joint fit matters",
         "round 2 on joint supports, include neighbour gains"),
        ("format_route", r.get("scalar") is not None and r["scalar"] > SCALAR_LINE, "an answer-format shortcut exists", "that reference's gain prints beside every entry"),
        ("line_early", EARLY_ALPHA in alpha and alpha[EARLY_ALPHA] >= HALF * gap, "a small norm already holds much", "curve work unneeded; go straight to masks on small α"),
        ("line_late", LATE_ALPHA in alpha and alpha[LATE_ALPHA] < HALF * gap, "the skill needs late parts of Δ, or tight interaction", "add CH12 and neighbour fits to round 2"),
        ("s50_large", r.get("s50") is not None and r["s50"] > 0.5 * r["values"], "Δ does not compress in these bases", "lead with masked fit and A6 in place of Δ selection, and report it as adds"),
        ("no_delta_wins", r.get("nodelta_wins"), "gradient on CUTE data is the best comparison, per critic T3",
         "the scoreboard gets two columns, carries and adds; round 2 tests whether Δ helps as a prior"),
        ("sparse_rerank", share is not None and share <= DENSE_SHARE and rank is not None and rank <= TOP_RANK, "the skill is a reranking, as with RL", "rank-8 o_proj becomes the lead, CH4"),
        ("dense_change", share is not None and share > DENSE_SHARE and rank is not None and rank > TOP_RANK, "the skill is a larger change", "budget moves to local parts and higher rank"),
    ])


def round2_table(r: dict) -> list:
    """RESEARCH_methods.md round 2 outcomes at one cap. `r` holds paired reads {d, se} against `none` per arm on `check`, and dev gains."""
    arms = r["arms"]
    default, kl_ce, closed = arms["masked_kl_anchor"], r["kl_vs_ce"], r.get("closed_vs_default")
    near = lambda pair: abs(pair["d"]) <= 2 * pair["se"]     # noqa: E731
    gains = [arms[a]["d"] for a in ("gain_repair", "gain_fit") if a in arms]
    fits = [a for a in ("masked_ce", "masked_kl", "masked_kl_anchor") if a in arms]
    return table([
        ("default_helps", default["d"] >= DEFAULT_LINE, "merging then fitting works at this size", "the default step becomes the final step of every entry"),
        ("kl_beats_ce", kl_ce["d"] > 2 * kl_ce["se"], "the teacher distribution carries more than labels", "KL becomes default; the donor link is stronger than a data-only fit"),
        ("ce_matches_kl", near(kl_ce), "the donor adds little over data here", "ask if the patch needs F at all; the adds column leads; try A14"),
        ("closed_matches", closed is not None and near(closed), "an editor can work with solve alone", "keep fit for polish, which saves GPU time"),
        ("gains_most", bool(gains) and default["d"] > 2 * default["se"] and max(gains) >= MOST_SHARE * default["d"], "interfaces were a scale problem", "gain repair goes first in all chains"),
        ("fit_listed", any(r["dev_gain"][a] >= 2 * arms[a]["se"] and arms[a]["d"] < FIT_FLAT_SE * arms[a]["se"] for a in fits),
         "the fit is learning listed words", "shorter fit, more fresh words, larger anchor; then re-run the two best arms"),
        ("retained_falls", r.get("retained_drop") is not None and r["retained_drop"] > 3.0, "the support is too strong, or the anchor too weak",
         "raise the anchor, try null-space projection K10, move the support away from high-Fisher entries"),
        ("all_equal_none", all(near(p) for a, p in arms.items() if a != "none"), "the support is the limit, not coherence", "rounds 3 and 4 move budget to selection: gates and LLM picks"),
        ("twin_matches", near(r["default_vs_twin"]), "the mask adds nothing, and capacity alone is enough", "mask choice is open; push smaller sizes until the shuffled patch and the real one part"),
    ])


def lessons_md(title: str, sections: list) -> str:
    """LESSONS.md: one table per read, in plan order. A row that fired leads with `yes`."""
    lines = [f"# {title}\n"]
    for name, rows in sections:
        lines += [f"\n## {name}\n", "| fired | read | lesson | next |", "|---|---|---|---|"]
        lines += [f"| {'yes' if r['fired'] else ''} | {r['id']} | {r['lesson']} | {r['next']} |" for r in rows]
    return "\n".join(lines) + "\n"
