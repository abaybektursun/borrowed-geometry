#!/usr/bin/env python3
"""MERCATOR §8 step 8 — per-wave figures and the filled coverage table.

Every sweep is drawn COMPLETELY: all points, and one curve per control in the battery, on one
axis. The house rule exists because a figure showing only the core bank's curve is a figure that
cannot show the reader what this program kept finding — that a structured control sits above the
core (M-A4's top-energy traffic at 3x, M-D2's `anti32` above `core32`, M-G's reader losses). A
core-only plot of any of those arms would have looked like a clean positive result.

Reads the BANKED atlas rows, never a summary: `atlas.jsonl` per prefix from S3, and the arm ->
deciding-prefix map from the completion report, so a figure cannot be drawn from a run that a
later re-run superseded.

Run:  PYTHONPATH=. python3 scripts/mercator_assemble_wave.py --research-dir studies/.../research
"""
import argparse
import collections
import json
import pathlib
import subprocess
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from infra.pg import mercator_core as M                                    # noqa: E402
from infra.pg import mercator_program as P                                 # noqa: E402

# A dose sweep needs at least this many distinct doses to be worth a curve; below it the figure is
# a scatter of the cells instead, which is still every point.
MIN_DOSES_FOR_CURVE = 3


def pull_atlas(prefix, dest):
    """`atlas.jsonl` for one prefix. The report's own cache excludes it — its filter is `*.json`,
    which does not match `atlas.jsonl` — so the figures pull their own copy."""
    dest.mkdir(parents=True, exist_ok=True)
    subprocess.run(["aws", "s3", "sync", f"s3://{M.BUCKET}/results/{prefix}", str(dest),
                    "--profile", "fuelos", "--region", "us-east-1",
                    # `--include atlas.jsonl` anchors at the top of the prefix and misses
                    # `out/<step>/atlas.jsonl`, which is where every PIPELINE run puts it — 43 of
                    # 46 arms came back with "no atlas rows" on the first pass.
                    "--exclude", "*", "--include", "*atlas.jsonl"],
                   check=False, capture_output=True)
    return sorted(dest.rglob("atlas.jsonl"))


def series_key(row):
    """What distinguishes one curve from another on the same axis.

    THE LAYER IS PART OF THE SERIES. Without it, an arm sweeping a dose at three layers draws all
    three into ONE line per bank, and the line zig-zags between layers at every dose — M-A4's
    traffic figure looked like an unstable measurement when it is three clean monotone curves. A
    figure that manufactures oscillation is worse than no figure.
    """
    parts = []
    for k in ("bank_id", "incumbent_id", "type"):
        v = row.get(k)
        if v:
            parts.append(f"{k}={v}")
            break
    lay = row.get("layer")
    if lay is not None:
        parts.append(f"L{lay}")
    if parts:
        return " ".join(parts)
    # `flags` is written as a dict but round-trips through JSONL as a STRING in some arms, so it
    # arrives either way and both are read. Guessing wrong here silently drops every series label
    # an arm carries in its flags.
    f = row.get("flags") or {}
    if isinstance(f, str):
        try:
            f = json.loads(f)
        except json.JSONDecodeError:
            f = {}
    if not isinstance(f, dict):
        f = {}
    for k in ("objective", "scheme", "regime", "arm", "bank"):
        if f.get(k):
            return f"{k}={f[k]}"
    return None


def draw(arm, statistic, rows, out_dir):
    """One figure: value against dose, one curve per series, every point drawn."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    by = collections.defaultdict(list)
    for r in rows:
        by[series_key(r) or "(unlabelled)"].append(r)
    doses = {r.get("dose") for r in rows if r.get("dose") is not None}
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    names = sorted(by)
    # AN ARM WITHOUT A DOSE IS NOT A SWEEP, and plotting its cells all at x=0 hides exactly what
    # the reader needs — the ORDERING of the battery. M-D2's whole content is that anti32 sits
    # above core32 and both sit above the twins; on a single x=0 column that is a smear. One
    # column per series makes the ordering the figure's subject.
    if not doses:
        # COLOUR BY MODEL, NOT BY SERIES. With no dose the x-axis IS the series (one column per
        # bank), so colouring by series repeats the x-axis in the legend and throws away the only
        # dimension left — which model each point came from. That mattered: M-C4's figure showed
        # two of four points pinned at 1.0 in every column without saying WHICH two, and those two
        # (Qwen, Llama) are exactly the degenerate profiles that void the arm. A reader has to be
        # able to see that from the figure, not only from the journal.
        models = sorted({r.get("model_id") for r in rows if r.get("model_id")})
        for i, name in enumerate(names):
            pts = [r for r in by[name] if r.get("value") is not None]
            if models:
                # Deterministic x-jitter per model. Two models with the same value land on the same
                # pixel and one silently disappears — in M-C4 that hid Llama behind Qwen at 1.0,
                # showing ONE degenerate profile where there are TWO, which is precisely the fact
                # the figure exists to convey.
                span = 0.34
                off = {m: (span * (2 * k / max(1, len(models) - 1) - 1)) if len(models) > 1 else 0.0
                       for k, m in enumerate(models)}
                for r in pts:
                    mi = models.index(r["model_id"]) if r.get("model_id") in models else 0
                    ax.scatter([i + off.get(r.get("model_id"), 0.0)], [r["value"]], s=30, zorder=3,
                               color=f"C{mi % 10}",
                               label=models[mi] if i == 0 else None)
            else:
                ax.scatter([i] * len(pts), [r["value"] for r in pts], s=26, color="C0")
            vals = [r["value"] for r in pts]
            if vals:
                ax.hlines(sum(vals) / len(vals), i - 0.3, i + 0.3, lw=1.4, alpha=0.7,
                          color="0.35")
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels([n.split("=", 1)[-1] for n in names], rotation=30, ha="right",
                           fontsize=8)
        ax.set_xlabel("series (bar = mean over models)")
    else:
        for name in names:
            pts = [(r["dose"], r["value"]) for r in by[name]
                   if r.get("dose") is not None and r.get("value") is not None]
            if len(pts) >= MIN_DOSES_FOR_CURVE:
                pts.sort()
                ax.plot([q[0] for q in pts], [q[1] for q in pts], marker="o", ms=3.5, lw=1.3,
                        label=name)
            elif pts:
                ax.scatter([q[0] for q in pts], [q[1] for q in pts], s=18, label=name)
        if len(doses) >= MIN_DOSES_FOR_CURVE and min(d for d in doses if d) > 0:
            ax.set_xscale("log")
        ax.set_xlabel("dose")
    ax.set_ylabel(statistic)
    ax.set_title(f"{arm} — {statistic}  (n={len(rows)} rows, {len(by)} series)", fontsize=10)
    ax.grid(alpha=0.25, lw=0.6)
    if len(by) <= 12:
        ax.legend(fontsize=7, ncol=2, framealpha=0.9)
    fig.tight_layout()
    p = out_dir / f"{arm.replace('/', '_')}__{statistic}.png"
    fig.savefig(p, dpi=140)
    plt.close(fig)
    return p


def main():
    ap = argparse.ArgumentParser(description="MERCATOR per-wave figures + coverage table")
    ap.add_argument("--research-dir", required=True)
    ap.add_argument("--wave", default="", help="one of K,W0,W1,W2,WP; blank = every wave")
    ap.add_argument("--out-dir", default="")
    a = ap.parse_args()
    rd = pathlib.Path(a.research_dir)
    out = pathlib.Path(a.out_dir) if a.out_dir else rd / "figures"
    out.mkdir(parents=True, exist_ok=True)
    cache = rd / ".mercator_report_cache"

    rep_path = rd / "2026-08-15_mercator_completion_report.json"
    assert rep_path.exists(), (
        f"{rep_path} is missing — run scripts/mercator_report.py first. The figures take their "
        f"arm -> deciding-prefix map from it, so a superseded run cannot be plotted as a result")
    rep = json.loads(rep_path.read_text())
    decided_by = {r["arm"]: r.get("decided_by") for r in rep["arms"] if r.get("decided_by")}
    # A FIGURE OF A HARNESS ARTIFACT IS WORSE THAN NO FIGURE, because a plot reads as data. M-7,
    # M-9b and M-C4 each banked an atlas whose only row was `banks_available = 0.0` for every base
    # — the value a stale producer prefix produces (M-D99), not a measurement. Those three drew
    # cleanly and would have sat in the figure set looking like a foreign-base null result.
    superseded = {r["arm"]: r["evidence"].get("superseded_reason", "superseded")
                  for r in rep["arms"] if r["verdict"] == "SUPERSEDED-RERUNNING"}

    made, skipped, per_wave = [], [], collections.Counter()
    for arm, prefix in sorted(decided_by.items()):
        wave = P.ARMS.get(arm, {}).get("wave", "?")
        if a.wave and wave != a.wave:
            continue
        if arm in superseded:
            skipped.append((arm, prefix, f"SUPERSEDED-RERUNNING ({superseded[arm]}) — its rows are "
                                         f"the artifact of a defect, not a measurement"))
            continue
        rows = []
        for f in pull_atlas(prefix, cache / prefix):
            for ln in f.read_text().splitlines():
                if ln.strip():
                    rows.append(json.loads(ln))
        if not rows:
            skipped.append((arm, prefix, "no atlas rows"))
            continue
        by_stat = collections.defaultdict(list)
        for r in rows:
            if r.get("arm") in (None, arm):
                by_stat[r.get("statistic", "?")].append(r)
        for stat, rs in sorted(by_stat.items()):
            if len(rs) < 2:
                continue
            made.append(str(draw(arm, stat, rs, out)))
            per_wave[wave] += 1

    index = [
        "# MERCATOR figures",
        "",
        f"Generated by `scripts/mercator_assemble_wave.py` at {M.utc_now()}.",
        "",
        "Every sweep is drawn completely: all points, one curve per control in the battery. A "
        "core-only plot of M-A4, M-D2 or M-G would have looked like a clean positive result; each "
        "of those arms has a structured control sitting above the core.",
        "",
        f"**{len(made)} figures** from {len(decided_by)} decided arms.",
        "",
        "| wave | figures |",
        "|---|---|",
    ]
    for w in sorted(per_wave):
        index.append(f"| {w} | {per_wave[w]} |")
    if skipped:
        # NOT "arms with no atlas rows": a superseded arm HAS rows and they plot cleanly, which is
        # exactly the problem. The heading has to cover both reasons or it misdescribes half of them.
        index += ["", "## Arms not plotted, and why", ""]
        for arm, pfx, why in skipped:
            index.append(f"- `{arm}` ({pfx}) — {why}")
    index += ["", "## Figures", ""]
    for p in sorted(made):
        index.append(f"- `{pathlib.Path(p).name}`")
    (out / "README.md").write_text("\n".join(index) + "\n")

    print(json.dumps({"figures": len(made), "arms": len(decided_by),
                      "by_wave": dict(per_wave), "skipped": len(skipped),
                      "index": str(out / "README.md")}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
