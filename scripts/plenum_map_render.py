#!/usr/bin/env python3
"""PLENUM map renderer — emits studies/lineage/MAP.md and computes `pending` (spec §1.1, §10).

The program's deliverable is `pending == 0`. That is decided HERE, mechanically, over
`infra.pg.plenum_map.all_cells()` and a records registry — never in prose.

Two hard rules enforced by this script rather than by discipline:
  * a MAP cell is `verdict + scope + pointer`, **never a number** (§10, the no-snapshot rule).
    A verdict containing a digit RAISES — that is the mechanical form of "never numbers".
  * a `VOID` record must name the gate that fired (§1.1) — a VOID without a gate is `pending`.

  python scripts/plenum_map_render.py --records <cells.json> --out studies/lineage/MAP.md
  python scripts/plenum_map_render.py --freeze-impossible studies/.../map_impossible.json
  python scripts/plenum_map_render.py --records <cells.json> --require-complete   # exits 1 if pending
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from infra.pg import plenum_map as PM

STATE_MARK = {"measured": "●", "impossible": "▪", "VOID": "○", "rule_selected_out": "◇",
              "pending": "·"}


def check_records(records):
    """Every record is well-formed BEFORE anything is rendered (fail loud, no partial MAP)."""
    for cid, r in records.items():
        assert isinstance(r, dict), f"{cid}: record is not an object"
        if r.get("state") == "VOID":
            assert r.get("gate"), f"{cid}: VOID with no named gate"
            continue
        v = str(r.get("verdict", ""))
        assert v, f"{cid}: record with no verdict"
        assert not any(ch.isdigit() for ch in v), (
            f"{cid}: verdict {v!r} contains a digit — MAP cells are verdict+scope+pointer, never "
            f"numbers (§10 no-snapshot rule). Put the number in the result doc and point at it.")
        assert r.get("pointer"), f"{cid}: record with no artifact pointer"


def render(frozen, records):
    counts, pending = PM.render_counts(frozen, records)
    by_unit = {}
    for fz in frozen:
        by_unit.setdefault(fz["unit"], []).append(fz)
    probe_ids = [p["id"] for p in PM.probes()]
    units = PM.units()

    L = []
    L.append("# MAP — the PLENUM lineage map (UNITS × PROBES)")
    L.append("")
    L.append("> Rendered by `scripts/plenum_map_render.py`. Cells carry a **verdict, a scope and an")
    L.append("> artifact pointer — never a number** (the no-snapshot rule). Recompute every number")
    L.append("> from the artifact the cell points at.")
    L.append("")
    L.append("Terminal states: `●` measured · `▪` impossible (structural) · `○` VOID (a named gate")
    L.append("fired) · `◇` rule-selected-out (§3.4) · `·` **pending — the run is not done**.")
    L.append("")
    L.append(f"**pending = {counts.get('pending', 0)}** "
             + " · ".join(f"{k}={v}" for k, v in sorted(counts.items()) if k != "pending"))
    L.append("")
    L.append("## The §3.4 selection rule (the one place the map completes BY RULE)")
    L.append("")
    L.append("> Relearnability cells exist for the SAV-18; the rule adds none. The film (§2.3)")
    L.append("> supplies this program's dynamics layer for U1/U3/U3c; further per-fine-tune relearn")
    L.append("> sweeps are not funded and are recorded as rule-selected-out, which is a terminal")
    L.append("> state, not a gap.")
    L.append("")
    L.append("## Role partition (§1.1, amendment 2026-07-28-b/-c)")
    L.append("")
    L.append("| role | units | use |")
    L.append("|---|---|---|")
    roles = {}
    for u in units:
        roles.setdefault(u["role"], []).append(u["id"])
    use = {"fit": "the law is fit on these 26 PG1-hop children ONLY",
           "reference": "ceiling / pre-install reference; never a fit row",
           "heldout": "predicted from the fitted law, scores it out-of-population",
           "control": "floors and pre-points; U4 has no PG1 recipe so it is not a law target"}
    for r in ("fit", "reference", "heldout", "control"):
        ids = roles.get(r, [])
        shown = ", ".join(f"`{i}`" for i in ids[:6]) + (f" … (+{len(ids)-6})" if len(ids) > 6 else "")
        L.append(f"| {r} ({len(ids)}) | {shown} | {use[r]} |")
    L.append("")
    L.append("## The map")
    L.append("")
    for u in units:
        cells = {c["probe"]: c for c in by_unit[u["id"]]}
        L.append(f"### `{u['id']}` — {u['kind']} ({u['role']})")
        L.append("")
        L.append("| probe | state | verdict | scope | artifact |")
        L.append("|---|---|---|---|---|")
        for pid in probe_ids:
            fz = cells[pid]
            rec = records.get(fz["cell"])
            st = PM.state_of(fz, rec)
            mark = STATE_MARK[st]
            if st == "measured":
                L.append(f"| `{pid}` | {mark} | {rec['verdict']} | {rec.get('scope','')} | "
                         f"{rec['pointer']} |")
            elif st == "VOID":
                L.append(f"| `{pid}` | {mark} | VOID — gate `{rec['gate']}` | "
                         f"{rec.get('scope','')} | {rec.get('pointer','')} |")
            elif st in ("impossible", "rule_selected_out"):
                L.append(f"| `{pid}` | {mark} | {st} | {fz['reason']} | — |")
            else:
                L.append(f"| `{pid}` | {mark} | **pending** | — | — |")
        L.append("")
    return "\n".join(L) + "\n", counts, pending


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", default=None, help="cells registry JSON {cell_id: record}")
    ap.add_argument("--out", default=None)
    ap.add_argument("--freeze-impossible", default=None,
                    help="write the frozen impossible/rule-selected-out enumeration and exit")
    ap.add_argument("--require-complete", action="store_true", help="exit 1 if pending > 0")
    a = ap.parse_args()

    frozen = PM.all_cells()
    if a.freeze_impossible:
        p = pathlib.Path(a.freeze_impossible)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "object": "plenum_map_impossible_v1",
            "note": ("Frozen BEFORE measurement (§1.1): a cell may not be declared impossible "
                     "after measurement begins."),
            "n_cells_total": len(frozen),
            "impossible": [{"cell": c["cell"], "reason": c["reason"]}
                           for c in frozen if c["frozen_state"] == "impossible"],
            "rule_selected_out": [{"cell": c["cell"], "reason": c["reason"]}
                                  for c in frozen if c["frozen_state"] == "rule_selected_out"],
            "expected": [c["cell"] for c in frozen if c["frozen_state"] == "expected"],
        }
        p.write_text(json.dumps(payload, indent=2))
        print(f"frozen: {len(payload['impossible'])} impossible, "
              f"{len(payload['rule_selected_out'])} rule-selected-out, "
              f"{len(payload['expected'])} expected, {len(frozen)} total -> {p}")
        return

    records = json.loads(pathlib.Path(a.records).read_text()) if a.records else {}
    check_records(records)
    md, counts, pending = render(frozen, records)
    if a.out:
        p = pathlib.Path(a.out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(md)
        print(f"wrote {p}")
    print(json.dumps(counts, indent=2))
    if pending:
        print(f"PENDING {len(pending)}: {pending[:12]}{' …' if len(pending) > 12 else ''}")
    if a.require_complete and pending:
        print("MAP INCOMPLETE — the run is not done")
        sys.exit(1)


if __name__ == "__main__":
    main()
