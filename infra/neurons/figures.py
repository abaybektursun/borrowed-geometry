"""Figures: one panel per claim, drawn from the verdict, with its null on the panel and its title taken from the verdict's reading.

Replaces the panel code repeated in the 21 figure scripts (studies/reuse/scripts/figures*.py, studies/instruments/scripts/figures_e*.py,
studies/mechanics/scripts/figures_mechanics.py): the point with its 95% interval, the null's interval and 95th percentile, the rule's lines.
A claim is a dict: {"name", "reading" (the verdict's reading, verbatim: the panel title), "value", "lo", "hi", "unit" (the axis label: the
measure and its units), "null": {"value", "lo", "hi", "p95"} or None with "no_null" (the reason), "lines": {label: x}}. A claim with no null
and no reason is refused: a number drawn without its null is not a figure of this program.
Drawing: the claim in dark ink (marker 8 px, 2 px interval), the null as a gray band with its median tick and a dotted 95th percentile, each
line dashed and labelled in muted ink; one horizontal axis per panel; white surface. matplotlib is imported inside the functions, so the
library imports without it (run figures with: uv run --no-project --with matplotlib --with numpy python ...).
Fail loud: no try/except, no fallback; asserts carry their reason.
"""
from __future__ import annotations

import pathlib

INK, MUTED, NULL, SURFACE = "#1f2328", "#6e7781", "#c9ced6", "#ffffff"
KEYS = ("name", "reading", "value", "lo", "hi", "unit", "null", "lines")


def problems(claim: dict) -> list:
    """What makes a claim undrawable: a missing key, an empty reading, or no null and no reason why."""
    out = [f"no {k}" for k in KEYS if k not in claim]
    if not out and not (isinstance(claim["reading"], str) and claim["reading"]):
        out.append("the panel title is the verdict's reading, and it is empty")
    if not out and claim["null"] is None and not claim.get("no_null"):
        out.append("no null and no reason why")
    return out


def check(claim: dict):
    assert not problems(claim), (claim.get("name"), problems(claim))


def panel(ax, claim: dict):
    """One claim on one axis: the null band and its p95, the rule's lines, then the claim's point and interval on top."""
    check(claim)
    n = claim["null"]
    if n is not None:
        ax.axvspan(n["lo"], n["hi"], color=NULL, alpha=0.6, lw=0, label="null, 95% interval")
        ax.plot([n["value"]] * 2, [-0.25, 0.25], color=MUTED, lw=2)
        ax.axvline(n["p95"], color=MUTED, lw=1.5, ls=":", label=f"null 95th percentile {n['p95']:.3f}")
    for lab, x in claim["lines"].items():
        ax.axvline(x, color=MUTED, lw=1, ls="--")
        ax.annotate(f"{lab} {x:g}", (x, 0.9), xycoords=("data", "axes fraction"), color=MUTED, fontsize=8, ha="left", xytext=(3, 0), textcoords="offset points")
    ax.plot([claim["lo"], claim["hi"]], [0, 0], color=INK, lw=2, solid_capstyle="round")
    ax.plot([claim["value"]], [0], "o", color=INK, ms=8, mec=SURFACE, mew=2, label=f"{claim['name']} {claim['value']:.3f} [{claim['lo']:.3f}, {claim['hi']:.3f}]")
    ax.set_ylim(-1, 1)
    ax.set_yticks([])
    ax.set_xlabel(claim["unit"], color=MUTED, fontsize=9)
    ax.set_title(f"{claim['name']}: {claim['reading']}", color=INK, fontsize=10, loc="left", wrap=True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.legend(loc="best", fontsize=7, frameon=False)
    if n is None:
        ax.annotate(f"no null: {claim['no_null']}", (0.0, 0.05), xycoords="axes fraction", color=MUTED, fontsize=7)


def figure(claims: list, out, cols: int = 2) -> list:
    """Every claim a panel, saved as <out>.png and <out>.svg; returns the two paths."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    assert claims, "no claim to draw"
    rows = (len(claims) + cols - 1) // cols
    fig, axs = plt.subplots(rows, cols, figsize=(6.4 * cols, 2.4 * rows), squeeze=False, facecolor=SURFACE)
    for ax, c in zip(axs.ravel(), claims):
        panel(ax, c)
    for ax in axs.ravel()[len(claims):]:
        ax.set_visible(False)
    fig.tight_layout()
    out = pathlib.Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    paths = [str(out.with_suffix(s)) for s in (".png", ".svg")]
    for p in paths:
        fig.savefig(p, dpi=150, facecolor=SURFACE)
    plt.close(fig)
    return paths


def claim_from(rule: dict, name: str, unit: str, null=None, lines=None, no_null=None, reading_key="reading") -> dict:
    """A claim from a verdict's rule record: its value (or point), interval and reading, verbatim."""
    v = rule["value"] if "value" in rule else rule["point"]
    return {"name": name, "reading": rule[reading_key], "value": v, "lo": rule["lo"], "hi": rule["hi"], "unit": unit, "null": null,
            "lines": lines or {}, **({"no_null": no_null} if no_null else {})}


def selfcheck() -> dict:
    import tempfile
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    c = {"name": "R1c", "reading": "not refuted: no overlap and real I' is higher", "value": 0.207, "lo": 0.156, "hi": 0.291,
         "unit": "dependence ratio I' (fall on own cluster = 1)", "null": {"value": 0.012, "lo": 0.002, "hi": 0.024, "p95": 0.172}, "lines": {"room": 0.2}}
    fig, ax = plt.subplots()
    panel(ax, c)
    assert ax.get_title(loc="left") == "R1c: " + c["reading"] and any(abs(l.get_xdata()[0] - 0.172) < 1e-12 for l in ax.lines if l.get_linestyle() == ":")
    plt.close(fig)
    assert problems({**c, "null": None}) == ["no null and no reason why"] and problems({**c, "reading": ""}) and not problems(c)
    paths = figure([c, {**c, "name": "R1c15", "null": None, "no_null": "the rule reads a count"}], pathlib.Path(tempfile.mkdtemp()) / "fig")
    assert all(pathlib.Path(p).stat().st_size > 0 for p in paths)
    return {"panel": "title is the reading; the null's p95 is drawn dotted; a claim without a null needs its reason", "files": [pathlib.Path(p).name for p in paths]}
