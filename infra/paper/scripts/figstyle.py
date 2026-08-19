"""House matplotlib style for paper figures.

tueplots principles without the dependency: figure width equals the paper's
text width, fonts sized to read like the surrounding text, colorblind-safe
palette (Okabe-Ito), quiet axes, and a provenance footer on every figure.

Usage in a paper's make_figures.py:

    import sys, pathlib
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "infra/paper/scripts"))
    import figstyle
    figstyle.apply()
    fig, ax = ...
    figstyle.provenance(fig, "amundsen_am1_verdict.json @ <sha>")
"""

import subprocess
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Okabe-Ito, ordered for our common roles: object, twin/null, control, extra.
OI = {
    "blue": "#0072B2",
    "orange": "#E69F00",
    "green": "#009E73",
    "vermillion": "#D55E00",
    "sky": "#56B4E9",
    "purple": "#CC79A7",
    "yellow": "#F0E442",
    "grey": "#7F7F7F",
}

# Draft template: letterpaper, 1in margins -> 6.5in text width.
TEXTWIDTH_IN = 6.5


def apply(fontsize: float = 9.0) -> None:
    plt.rcParams.update({
        "figure.dpi": 200,
        "savefig.bbox": "tight",
        "font.size": fontsize,
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
        "axes.titlesize": fontsize,
        "axes.labelsize": fontsize - 0.5,
        "xtick.labelsize": fontsize - 1,
        "ytick.labelsize": fontsize - 1,
        "legend.fontsize": fontsize - 1,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": "0.92",
        "grid.linewidth": 0.6,
        "axes.axisbelow": True,
        "lines.linewidth": 1.6,
        "errorbar.capsize": 2.5,
        "legend.frameon": False,
    })


def git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], text=True
        ).strip()
    except Exception:
        return "unknown"


def provenance(fig, artifacts: str) -> None:
    """Stamp the provenance footer: artifact paths + repo SHA."""
    fig.text(0.005, 0.004, f"{artifacts} · {git_sha()}",
             fontsize=5.0, color="0.55", family="monospace")
