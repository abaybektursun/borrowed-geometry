#!/usr/bin/env python3
"""Every banked gate that compares the CORE against a structured control, in one table.

WHY THIS IS A SCRIPT AND NOT A PARAGRAPH. I asserted "five arms where a structured control takes
the result away from the core, against M-E2 alone" four times in the closeout, from memory, and it
was wrong: M-A3 releases the core by 27.7x against a battery that sits between 0.83 and 2.18 — the
largest effect in the program, pointing the other way, and I had simply not looked at it. The
failure was not about a fact, it was about a SUMMARY, which feels already-verified because it was
verified once, before the evidence moved.

So the tally is computed from the artifacts on every run and never written down in prose. A
structured control is one that is BIG somewhere by construction (`topenergy32`, `topsigma32`,
`anti32`), as opposed to a Haar twin, which is big nowhere; the distinction is the whole reason the
house rule requires one.

Run:  PYTHONPATH=. python3 scripts/mercator_core_vs_control.py --research-dir studies/.../research
"""
import argparse
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

# POLARITY IS NOT GUESSABLE FROM A NUMBER. M-E2's statistic is student PERPLEXITY, where lower is
# better: sink32=182,000 against topenergy32=196,001 is the sink WINNING, and a bare magnitude
# comparison calls it a loss. This is the same defect M-D40 fixed inside `capability_vs_bytes`, and
# I reintroduced it in the very tool written to stop bad tallies. A gate whose polarity is not
# declared here is REPORTED AND NOT CLASSIFIED — refusing to take a side is the only honest default,
# because a wrong side is worse than no side.
LOWER_IS_BETTER = {
    "e2_sink_beats_the_top_energy_control",          # student perplexity
    "e2_sink_projection_matches_dense_hidden",       # signal WIDTH, not a score at all
}
UNCLASSIFIABLE = {
    "e2_sink_projection_matches_dense_hidden": "compares signal widths (32 vs 32), not values",
}

CORE_KEYS = ("core", "core32", "sink32")
CONTROL_KEYS = ("topenergy32", "topsigma32", "anti32", "topenergy", "bottomsigma32")
TWIN_KEYS = ("haar32_s0", "haar32_s1", "haar32_s2", "complement32")


def numbers_under(node, keys):
    """Every numeric value stored under one of `keys`, at any depth. Gates nest their payloads
    differently (`twin_change`, `controls`, `by_frame`, flat), so the search is structural."""
    out = {}

    def walk(x):
        if isinstance(x, dict):
            for k, v in x.items():
                if k in keys and isinstance(v, (int, float)):
                    out.setdefault(k, float(v))
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)

    walk(node)
    return out


def main():
    ap = argparse.ArgumentParser(description="core vs structured control, from banked gates")
    ap.add_argument("--research-dir", required=True)
    a = ap.parse_args()
    rd = pathlib.Path(a.research_dir)
    cache = rd / ".mercator_report_cache"
    rep = json.loads((rd / "2026-08-15_mercator_completion_report.json").read_text())
    decided = {r["arm"]: r.get("decided_by") for r in rep["arms"] if r.get("decided_by")}

    rows = []
    for arm, pfx in sorted(decided.items()):
        for g in sorted((cache / pfx).rglob("gates.json")):
            for name, v in (json.loads(g.read_text()) or {}).items():
                if not isinstance(v, dict):
                    continue
                core = numbers_under(v, CORE_KEYS)
                ctrl = numbers_under(v, CONTROL_KEYS)
                if not (core and ctrl):
                    continue
                cval = max(core.values())
                best_ctrl = max(ctrl, key=lambda k: ctrl[k])
                lower = name in LOWER_IS_BETTER
                # with lower-is-better the "best" control is the SMALLEST, not the largest
                best_ctrl = min(ctrl, key=lambda k: ctrl[k]) if lower else best_ctrl
                cval = min(core.values()) if lower else cval
                if name in UNCLASSIFIABLE:
                    wins = None
                else:
                    wins = bool(cval < ctrl[best_ctrl]) if lower else bool(cval > ctrl[best_ctrl])
                rows.append({"arm": arm, "gate": name, "core": cval,
                             "core_keys": core, "controls": ctrl,
                             "best_control": best_ctrl, "best_control_value": ctrl[best_ctrl],
                             "twins": numbers_under(v, TWIN_KEYS),
                             "lower_is_better": lower,
                             "why_unclassified": UNCLASSIFIABLE.get(name),
                             "core_exceeds_control": wins, "prefix": pfx})

    print(f"{'arm':7s} {'gate':44s} {'core':>10s} {'best control':>22s}  core>ctrl")
    for r in rows:
        bc = f"{r['best_control']}={r['best_control_value']:.4g}"
        w = r["core_exceeds_control"]
        mark = "n/a" if w is None else ("YES" if w else "no")
        pol = " (lower better)" if r["lower_is_better"] else ""
        print(f"{r['arm']:7s} {r['gate'][:44]:44s} {r['core']:10.4g} {bc:>22s}  {mark}{pol}")
    for_core = sorted({r["arm"] for r in rows if r["core_exceeds_control"] is True})
    against = sorted({r["arm"] for r in rows if r["core_exceeds_control"] is False} - set(for_core))
    unclassified = sorted({r["arm"] for r in rows if r["core_exceeds_control"] is None})
    print(f"\ncore EXCEEDS its best structured control in: {for_core or '—'}")
    print(f"control matches or beats the core in:        {against or '—'}")
    if unclassified:
        print(f"not classified (polarity undeclared or not a score): {unclassified}")
    print("\nNote: a gate appearing in both lists means different statistics inside one arm "
          "disagree; read the arm, not the tally.")
    (rd / "mercator_core_vs_control.json").write_text(
        json.dumps({"rows": rows, "core_exceeds": for_core, "control_wins": against}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
