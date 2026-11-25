"""INSTRUMENTS E1b figure: fig_e1 panel d (studies/instruments/SPEC_instruments.md §16), drawn from the verdict JSONs only; figures_e1.py (panels
a to c) is not touched.

    uv run --no-project --with matplotlib --with numpy python studies/instruments/scripts/figures_e1b.py
        [--verdict studies/instruments/results/e1b/verdict_e1b.json] [--olmo studies/instruments/results/e1/verdict_e1.json]
        [--out studies/instruments/results/e1/figures]

Panel d: per model the two-neuron null N(v, e) (side J, 56 pairs, SPEC4's construction) under the four written values, unexcluded and 1%-excluded,
with bootstrap intervals over pairs; Olmo-3 at T_15 beside them when results/e1/verdict_e1.json exists (else omitted, and the caption says so).
Each model's sub-panel title gives G(mean) and its R5 (R1 for Olmo) reading; a cancelled model is drawn grey and stamped. A verdict whose items
are not the committed e1b_items.json is stamped DRY RUN.
"""
import argparse
import hashlib
import json
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO = pathlib.Path(__file__).resolve().parents[3]
ITEMS = REPO / "studies/instruments/inputs/e1b_items.json"
INK, INK2, GRID, GREY = "#0b0b0b", "#52514e", "#d9d8d4", "#b4b2ad"
COLOR = {"u": "#2a78d6", "e": "#eb6834"}
VALS = (("mean", "mean ā"), ("zero", "zero"), ("median", "median"), ("res_mean", "resample\n(4 draws)"))
NAMES = {"olmo": "Olmo-3-1025-7B (T_15)", "g4": "gemma-3-4b-pt", "q4b": "Qwen3-4B-Base"}


def style(x):
    x.spines[["top", "right"]].set_visible(False)
    x.tick_params(colors=INK2, labelsize=9)
    x.yaxis.grid(True, color=GRID, lw=0.6)
    x.set_axisbelow(True)


def draw(x, A1: dict, title: str, cancelled: str | None):
    for i, (v, _) in enumerate(VALS):
        for j, e in enumerate(("u", "e")):
            d = A1[f"{v}__{e}"]
            xp = i + (j - 0.5) * 0.28
            c = GREY if cancelled else COLOR[e]
            x.errorbar(xp, d["value"], yerr=[[d["value"] - d["lo"]], [d["hi"] - d["value"]]], fmt="o", ms=7, color=c, ecolor=c, elinewidth=2, capsize=0,
                       label=("unexcluded" if e == "u" else "1% excluded (B_t)") if i == 0 else None)
            x.annotate(f"{d['value']:.3f}", (xp, d["hi"]), textcoords="offset points", xytext=(0, 4), ha="center", fontsize=7.5, color=INK2)
    x.set_xticks(range(len(VALS)), [lab for _, lab in VALS], color=INK)
    x.set_title(title, loc="left", fontsize=9.5, color=INK)
    if cancelled:
        x.text(0.5, 0.03, "CANCELLED: " + cancelled, transform=x.transAxes, ha="center", va="bottom", fontsize=9, color=INK, wrap=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verdict", default=str(REPO / "studies/instruments/results/e1b/verdict_e1b.json"))
    ap.add_argument("--olmo", default=str(REPO / "studies/instruments/results/e1/verdict_e1.json"))
    ap.add_argument("--out", default=str(REPO / "studies/instruments/results/e1/figures"))
    a = ap.parse_args()
    vp, op = pathlib.Path(a.verdict), pathlib.Path(a.olmo)
    V = json.loads(vp.read_text())
    dry = V["inputs"]["items_sha256"] != hashlib.sha256(ITEMS.read_bytes()).hexdigest()
    panels = []
    if op.exists():
        O = json.loads(op.read_text())
        g, r = O["reported"]["G"]["mean"], O["rules"]["R1"]
        panels.append(("olmo", O["reported"]["A1"], f"{NAMES['olmo']}\nG(mean) {g['value']:.3f} [{g['lo']:.3f}, {g['hi']:.3f}]\n"
                       f"R1 D1 {r['value']:.3f} [{r['lo']:.3f}, {r['hi']:.3f}], line 0.049\n-> {r['reading']}", None))
    for mk, M in V["models"].items():
        g, r = M["reported"]["G"]["mean"], M["rules"]["R5"]
        bad = [k for k, x in M["gates"].items() if not x["pass"] or x["failing_input_failed"] is False]
        panels.append((mk, M["reported"]["A1"], f"{NAMES[mk]}\nG(mean) {g['value']:.3f} [{g['lo']:.3f}, {g['hi']:.3f}]\nR5 D1 {r['value']:.3f} "
                       f"[{r['lo']:.3f}, {r['hi']:.3f}], line {r['line']:.3f}\n-> {r['reading'] if not M['cancelled'] else 'cancelled'}",
                       ("gates " + ", ".join(bad)) if (M["cancelled"] and bad) else ("failing-input run" if M["cancelled"] else None)))
    fig, axs = plt.subplots(1, len(panels), figsize=(5.6 * len(panels), 6.0), sharey=True)
    axs = [axs] if len(panels) == 1 else list(axs)
    for x, (mk, A1, title, canc) in zip(axs, panels):
        style(x)
        draw(x, A1, title, canc)
    axs[0].set_ylabel("two-neuron null N: median cross / own fall (side J)", color=INK, fontsize=9)
    axs[-1].legend(*axs[0].get_legend_handles_labels(), frameon=False, fontsize=8.5, loc="upper right")
    heads = [f"{NAMES[mk]} {M['rules']['R5']['reading'] if not M['cancelled'] else 'cancelled'}" for mk, M in V["models"].items()]
    fig.suptitle(("DRY RUN (not model data): " if dry else "") + "d. the null under each written value on two more models (R5)\n" + "; ".join(heads),
                 x=0.01, ha="left", fontsize=11, color=INK)
    olmo_note = "Olmo-3 at T_15 from results/e1/verdict_e1.json." if op.exists() else "Olmo-3 omitted: results/e1/verdict_e1.json is not on disk."
    fig.text(0.01, 0.035, "56 two-neuron planted pairs per model (a_plant = a_A + λ a_B; on gemma-3-4b-pt and Qwen3-4B-Base the sides are each neuron's own top-50 contexts from separate documents, on Olmo SPEC4's split at layers 5, 15 and 26; "
             "12 each), read on side J; m 50 direct-attribution sets through the model adapter; the value written into down_proj's input at every window "
             f"position (Olmo's and Gemma's BOS left unwritten; Qwen writes position 0); resample = the mean over 4 seeded draws; intervals: 2,000 bootstrap draws over pairs, seed 0. {olmo_note} "
             f"Exit {V['exit']} ({V['exit_reason']}).", fontsize=7.5, color=INK2, wrap=True)
    short = lambda q: str(pathlib.Path(q).relative_to(REPO)) if pathlib.Path(q).is_relative_to(REPO) else "/".join(pathlib.Path(q).parts[-4:])
    fig.text(0.01, 0.008, f"{short(V['inputs']['run'])} -> {short(vp)}; commit {V['inputs']['git']}", fontsize=7, color=INK2)
    fig.tight_layout(rect=(0, 0.09, 1, 0.92))
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "svg"):
        fig.savefig(out / f"fig_e1_panel_d.{ext}", dpi=160)
    print("FIG_E1_PANEL_D", out / "fig_e1_panel_d.png", out / "fig_e1_panel_d.svg")


if __name__ == "__main__":
    main()
