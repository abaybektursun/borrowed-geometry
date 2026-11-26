"""Episode 3 of SCALEREGIME: Depth Compounding & The 60-Layer Subspace Flip."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
from manim import (
    BOLD,
    DOWN,
    LEFT,
    ORIGIN,
    RIGHT,
    UP,
    WHITE,
    ApplyMatrix,
    Arrow,
    Axes,
    Brace,
    Circle,
    Create,
    DashedLine,
    Dot,
    FadeIn,
    FadeOut,
    Indicate,
    LaggedStart,
    Line,
    NumberPlane,
    Rectangle,
    ReplacementTransform,
    RoundedRectangle,
    VGroup,
    ValueTracker,
    always_redraw,
)

VIDEOS_DIR = Path(__file__).resolve().parent
if str(VIDEOS_DIR) not in sys.path:
    sys.path.insert(0, str(VIDEOS_DIR))

from engine import (  # noqa: E402
    BLUE_3B,
    DARK_CARD,
    DIM_3B,
    GOLD_3B,
    GREEN_3B,
    GRID_COLOR,
    HAIRLINE,
    MUTED_3B,
    PURPLE_3B,
    RED_3B,
    YELLOW_3B,
    BeatSpec,
    ScaleregimeScene,
    cspan,
    fit_width,
    glow_mobject,
    math_text,
    render_manim_episode,
    ui_text,
)

EP_TAG = "EP 03"
EP_TITLE = "Depth Compounding & The 60-Layer Subspace Flip"
OUT_MP4 = VIDEOS_DIR / "ep03_subspace_flip.mp4"
OUT_CONTACT = VIDEOS_DIR / "contact_ep03.png"

BEATS: list[BeatSpec] = [
    BeatSpec(
        id="ep03_b1_rebound",
        spoken=(
            "Last time left a mystery in our dense baseline. As dense models scale up, "
            "ninety percent pruning loss drops smoothly from forty-three percent at zero-point-six-B "
            "to thirteen-point-seven percent at fourteen-B—predicting eleven percent at thirty-two-B. "
            "Instead, at sixty-four layers, loss slams upward to twenty-nine-point-one percent. "
            "And sealed Gemma four hits the exact same shock at sixty layers."
        ),
        subtitle="Dense scaling breaks at 60–64 layers: Qwen3-32B rebounds to 29.1% (+2.1×) &amp; Gemma-4-31B to 43.4%",
        breath=1.1,
    ),
    BeatSpec(
        id="ep03_b2_depth_compounding",
        spoken=(
            "Why did thirty-two-B break? Compare fourteen-B and thirty-two-B side by side. Both share "
            "the exact same width: five thousand one hundred twenty. Thirty-two-B simply stacked "
            "sixty-four layers instead of forty. Stacking layers without widening the highway makes "
            "every tiny per-layer mistake compound multiplicatively. Adding the width-to-depth ratio—"
            "which drops from one-twenty-eight to eighty—lifts the share of variance our scaling law "
            "explains, R-squared, from seventy-nine percent to ninety-two percent."
        ),
        subtitle="Same width (5,120), deeper stack (40L → 64L): error compounds as (1 + ε)<sup><i>L</i></sup>  ·  ln(<i>d</i>/<i>L</i>) lifts <i>R</i>²: 79% → 92%",
        breath=1.1,
    ),
    BeatSpec(
        id="ep03_b3_svd_intuition",
        spoken=(
            "Now compare two ways to cut ninety percent of a layer. Take a unit circle of possible "
            "neuron inputs and pass it through W-down—the output weight matrix that translates neurons "
            "back into the model's main stream. Watch W-down squash that circle into a thin green "
            "ellipse pointing mainly along one favorite output direction, v-one. Finding those stretched "
            "principal directions is called singular value decomposition, or S-V-D. On the left, "
            "dynamic native neurons pick fresh axes on every token. On the right, fixed S-V-D locks "
            "every token onto v-one."
        ),
        subtitle="Dynamic Native Neurons (switches axes per token)   vs.   Fixed SVD Subspace (locks all tokens to dominant axis <i>v</i><sub>1</sub>)",
        breath=1.0,
    ),
    BeatSpec(
        id="ep03_b4_flip_ponder",
        spoken=(
            "Intuition says adapting on every token should always win. Pause and think: could one "
            "frozen subspace ever beat dynamic neurons on a sixty-four-layer dense model—and what "
            "about a mixture-of-experts?"
        ),
        subtitle="Pause &amp; predict: 64-layer Dense vs. Mixture-of-Experts — Dynamic Neurons or Fixed SVD?",
        breath=0.7,
    ),
    BeatSpec(
        id="ep03_b5_flip_reveal",
        spoken=(
            "Here is the answer: a sixteen-fold architectural flip. Below one-x, fixed S-V-D wins; "
            "above one-x, native neurons win. On deep dense thirty-two-B, frozen S-V-D beats "
            "neurons nine to one at zero-point-one-one-x. On Gemma four thirty-one-B, it even goes "
            "negative at minus zero-point-two-nine-x—cutting ninety percent of W-down actually improves "
            "loss by denoising! On mixtures-of-experts, native neurons crush S-V-D at "
            "one-point-seven-seven to three-point-five-two-x."
        ),
        subtitle="16× Architectural Flip (SVD / Native): 0.11× &amp; −0.29× on 60L+ Dense (denoising!)  vs.  1.77–3.52× on MoEs",
        breath=1.2,
    ),
    BeatSpec(
        id="ep03_b6_effective_rank_hook",
        spoken=(
            "Why this sharp divide? Collect all the vectors a layer writes into the residual stream "
            "across thousands of tokens, and sort its output directions from most-used to least-used. "
            "Effective rank simply counts what fraction of the highway's width those outputs actually "
            "spread across. On Gemma four thirty-one-B, the spectrum collapses into a razor spike at "
            "zero-point-zero-zero-three: a tiny static corridor that fixed S-V-D captures effortlessly. "
            "Routing forces mixtures-of-experts to write across over twice the effective rank. "
            "That explains depth across the network—but zoom inside a single layer, especially in the "
            "middle third, and an even cleaner geometric law appears."
        ),
        subtitle="Effective rank <i>r</i><sub>eff</sub>/<i>d</i> (fraction of highway width used): 0.003–0.24 Dense  vs.  0.30–0.37 MoE (2.2–2.7× wider)",
        breath=1.4,
    ),
]


def _calibrated_spectrum(target_ratio: float, n: int = 160) -> tuple[np.ndarray, np.ndarray]:
    x = np.linspace(0.0, 1.0, n)
    if target_ratio < 0.02:
        lam = np.exp(-x * 340.0) + 0.0005 * np.exp(-x * 10.0)
        return x, lam / lam[0]
    lo, hi = 0.1, 40.0
    for _ in range(45):
        mid = 0.5 * (lo + hi)
        lam = np.exp(-mid * x)
        p = lam / lam.sum()
        r_norm = math.exp(float(-np.sum(p * np.log(p + 1e-18)))) / n
        if r_norm > target_ratio:
            lo = mid
        else:
            hi = mid
    lam = np.exp(-0.5 * (lo + hi) * x)
    return x, lam / lam[0]


def _make_pill(
    text: str,
    color: str,
    size: int = 15,
    fill_color: str = DARK_CARD,
    max_w: float | None = None,
    bold: bool = True,
) -> VGroup:
    lbl = ui_text(text, size=size, color=color, weight=BOLD if bold else "NORMAL")
    if max_w is not None:
        fit_width(lbl, max_w - 0.34)
    bg = RoundedRectangle(
        width=lbl.width + 0.36,
        height=lbl.height + 0.20,
        corner_radius=0.10,
        fill_color=fill_color,
        fill_opacity=0.92,
        stroke_color=color,
        stroke_width=1.3,
    )
    lbl.move_to(bg)
    return VGroup(bg, lbl)


class Episode03(ScaleregimeScene):
    ep_tag = EP_TAG
    ep_title = EP_TITLE
    beats = BEATS

    def construct(self) -> None:
        # ==================================================================
        # BEAT 1: Non-Monotonic Rebound at 60–64 Layers (+ Sealed Gemma 4)
        # ==================================================================
        with self.narrate("ep03_b1_rebound", breath=1.1):
            title = ui_text("The 60-Layer Subspace Flip", size=42, color=WHITE, weight=BOLD).move_to(UP * 0.42)
            sub = ui_text(
                "Episode 03  ·  Why Deep Dense Models Rebound — and Flip",
                size=20,
                color=PURPLE_3B,
            ).next_to(title, DOWN, buff=0.26)
            self.play(FadeIn(title, shift=UP * 0.12), FadeIn(sub, shift=UP * 0.08), run_time=0.8)
            self.wait(0.7)
            self.play(FadeOut(title), FadeOut(sub), run_time=0.5)

            # Left panel: Qwen3 Dense Ladder (x in [-5.6, 1.3], y in [-2.2, 1.85])
            ax_q = Axes(
                x_range=[-0.45, 5.55, 1],
                y_range=[0, 50, 10],
                x_length=6.7,
                y_length=4.0,
                axis_config={"stroke_color": HAIRLINE, "include_tip": False, "stroke_width": 1.6},
            ).move_to(LEFT * 2.10 + DOWN * 0.18)

            q_grid = VGroup(*[
                Line(
                    ax_q.c2p(-0.45, yv),
                    ax_q.c2p(5.55, yv),
                    stroke_color=GRID_COLOR,
                    stroke_width=0.9,
                    stroke_opacity=0.55,
                )
                for yv in (10, 20, 30, 40, 50)
            ])
            q_yticks = VGroup(*[
                ui_text(f"{yv}%", size=12, color=DIM_3B).next_to(ax_q.c2p(-0.45, yv), LEFT, buff=0.10)
                for yv in (0, 20, 40)
            ])
            q_hdr = ui_text("Qwen3 Dense Ladder (28L → 64L)", size=20, color=BLUE_3B, weight=BOLD).move_to(
                [ax_q.get_center()[0], 2.52, 0]
            )
            q_ylbl = ui_text("90% Pruning Loss (ΔNLL %)", size=13, color=MUTED_3B).move_to(
                [ax_q.c2p(0.85, 50)[0], 2.12, 0]
            )

            qy = [43.0, 33.4, 28.0, 23.4, 13.7, 29.1]
            q_lbls = ["0.6B\n28L", "1.7B\n28L", "4B\n36L", "8B\n36L", "14B\n40L", "32B\n64L"]
            q_naive = [42.8, 35.0, 28.5, 22.6, 16.4, 11.2]

            q_xticks = VGroup(*[
                ui_text(lb, size=13, color=MUTED_3B, weight=BOLD if i == 5 else "NORMAL").next_to(
                    ax_q.c2p(i, 0), DOWN, buff=0.12
                )
                for i, lb in enumerate(q_lbls)
            ])

            pts_q = [ax_q.c2p(i, qy[i]) for i in range(6)]
            drop_segs = [Line(pts_q[i], pts_q[i + 1], color=BLUE_3B, stroke_width=3.8) for i in range(4)]
            drop_dots = [Dot(pts_q[i], color=BLUE_3B, radius=0.072) for i in range(5)]
            val_offsets = [
                UP * 0.24 + RIGHT * 0.16,
                UP * 0.24 + RIGHT * 0.24,
                UP * 0.24 + RIGHT * 0.22,
                UP * 0.24 + RIGHT * 0.26,
                DOWN * 0.28 + LEFT * 0.38,
            ]
            drop_vals = [
                ui_text(f"{qy[i]:.1f}%", size=14, color=BLUE_3B, weight=BOLD).move_to(pts_q[i] + val_offsets[i])
                for i in range(5)
            ]

            naive_segs = VGroup(*[
                DashedLine(
                    ax_q.c2p(i, q_naive[i]),
                    ax_q.c2p(i + 1, q_naive[i + 1]),
                    color=DIM_3B,
                    stroke_width=2.0,
                    dash_length=0.10,
                )
                for i in range(5)
            ])
            pred_pt = ax_q.c2p(5, q_naive[5])
            pred_ring = Circle(radius=0.095, color=MUTED_3B, stroke_width=2.2).move_to(pred_pt)
            pred_lbl = ui_text("Trend: ~11%?", size=13, color=MUTED_3B, weight=BOLD).next_to(
                pred_pt, DOWN, buff=0.16
            ).shift(LEFT * 0.12)

            reb_line = Line(pts_q[4], pts_q[5], color=RED_3B, stroke_width=4.4)
            reb_glow = glow_mobject(reb_line, color=RED_3B)
            reb_dot = Dot(pts_q[5], color=RED_3B, radius=0.095)
            shock_arrow = Arrow(
                pred_pt + UP * 0.12,
                pts_q[5] + DOWN * 0.12,
                buff=0,
                color=RED_3B,
                stroke_width=2.4,
                max_tip_length_to_length_ratio=0.16,
            )
            reb_val = ui_text("29.1%", size=18, color=RED_3B, weight=BOLD).next_to(pts_q[5], UP, buff=0.16)
            reb_tag = ui_text("+2.1× rebound!", size=14, color=RED_3B, weight=BOLD).next_to(reb_val, UP, buff=0.08)

            # Right panel: Sealed Gemma 4 Replication
            div_1 = DashedLine([1.85, -2.25, 0], [1.85, 2.55, 0], color=HAIRLINE, stroke_width=1.2)
            ax_g = Axes(
                x_range=[-0.4, 1.5, 1],
                y_range=[0, 50, 10],
                x_length=3.3,
                y_length=4.0,
                axis_config={"stroke_color": HAIRLINE, "include_tip": False, "stroke_width": 1.6},
            ).move_to(RIGHT * 4.15 + DOWN * 0.18)
            g_grid = VGroup(*[
                Line(
                    ax_g.c2p(-0.4, yv),
                    ax_g.c2p(1.5, yv),
                    stroke_color=GRID_COLOR,
                    stroke_width=0.9,
                    stroke_opacity=0.55,
                )
                for yv in (10, 20, 30, 40, 50)
            ])
            g_hdr = ui_text("Gemma 4 (Sealed Check)", size=20, color=PURPLE_3B, weight=BOLD).move_to(
                [ax_g.get_center()[0], 2.52, 0]
            )
            g_sub = ui_text("42L → 60L rebound", size=13, color=MUTED_3B).move_to(
                [ax_g.get_center()[0], 2.12, 0]
            )
            g_xticks = VGroup(
                ui_text("E4B\n42L", size=13, color=MUTED_3B).next_to(ax_g.c2p(0.15, 0), DOWN, buff=0.12),
                ui_text("31B\n60L", size=13, color=RED_3B, weight=BOLD).next_to(ax_g.c2p(1.05, 0), DOWN, buff=0.12),
            )
            g_p0 = ax_g.c2p(0.15, 11.8)
            g_p1 = ax_g.c2p(1.05, 43.4)
            g_line = Line(g_p0, g_p1, color=PURPLE_3B, stroke_width=4.4)
            g_glow = glow_mobject(g_line, color=PURPLE_3B)
            g_dots = VGroup(Dot(g_p0, color=PURPLE_3B, radius=0.08), Dot(g_p1, color=RED_3B, radius=0.095))
            g_v0 = ui_text("11.8%", size=15, color=PURPLE_3B, weight=BOLD).next_to(g_p0, DOWN, buff=0.14)
            # Cleanly left of the red dot in wide-open sky, well clear of the purple line
            g_v1 = ui_text("43.4%", size=18, color=RED_3B, weight=BOLD).next_to(g_p1, LEFT, buff=0.42).shift(UP * 0.14)
            g_vtag = ui_text("+3.7× shock!", size=13, color=RED_3B, weight=BOLD).next_to(g_v1, DOWN, buff=0.08)

            # Choreography paced across ~24s to sync tightly with voiceover
            self.play(
                Create(ax_q),
                FadeIn(q_grid),
                FadeIn(q_yticks),
                FadeIn(q_hdr),
                FadeIn(q_ylbl),
                FadeIn(q_xticks),
                run_time=1.8,
            )
            self.play(FadeIn(drop_dots[0]), FadeIn(drop_vals[0]), run_time=0.9)
            for idx_seg in range(4):
                self.play(
                    Create(drop_segs[idx_seg]),
                    FadeIn(drop_dots[idx_seg + 1]),
                    FadeIn(drop_vals[idx_seg + 1]),
                    run_time=1.35,
                )
            # Dashed power-law prediction + dramatic pause
            self.play(Create(naive_segs), Create(pred_ring), FadeIn(pred_lbl), run_time=1.8)
            self.wait(1.2)
            # SLAM upward to 29.1%!
            self.play(
                Create(reb_glow),
                Create(shock_arrow),
                FadeIn(reb_dot, scale=1.5),
                FadeIn(reb_val, shift=UP * 0.14),
                FadeIn(reb_tag, shift=UP * 0.10),
                q_xticks[5].animate.set_color(RED_3B),
                run_time=2.0,
            )
            self.wait(1.6)
            # Sealed Gemma 4 replication on right
            self.play(
                Create(div_1),
                Create(ax_g),
                FadeIn(g_grid),
                FadeIn(g_hdr),
                FadeIn(g_sub),
                FadeIn(g_xticks),
                run_time=1.4,
            )
            self.play(
                Create(g_glow),
                FadeIn(g_dots),
                FadeIn(g_v0),
                FadeIn(g_v1, shift=UP * 0.10),
                FadeIn(g_vtag),
                run_time=2.2,
            )

        self.clear_stage()

        # ==================================================================
        # BEAT 2: Depth Compounding (14B vs 32B Same Width, (1+ε)^L, d/L)
        # ==================================================================
        with self.narrate("ep03_b2_depth_compounding", breath=1.1):
            # Top-left architecture comparison strip (builds intuition BEFORE formulas)
            card_14 = _make_pill("14B:  40 layers  ·  width 5,120", BLUE_3B, size=14, max_w=3.20)
            card_32 = _make_pill("32B:  64 layers  ·  SAME width 5,120", RED_3B, size=14, max_w=3.55)
            arch_arrow = Arrow(LEFT * 0.22, RIGHT * 0.22, buff=0, color=MUTED_3B, stroke_width=2.4)
            arch_row = VGroup(card_14, arch_arrow, card_32).arrange(RIGHT, buff=0.14)
            arch_row.move_to(LEFT * 2.55 + UP * 2.58)

            # Left: 28-layer vs 64-layer compounding error wave (clean separation, zero title collision)
            ax_28 = Axes(
                x_range=[0, 66, 16],
                y_range=[-1.45, 1.45, 1],
                x_length=6.05,
                y_length=1.48,
                axis_config={"stroke_color": HAIRLINE, "include_tip": False, "stroke_width": 1.5},
            ).move_to(LEFT * 2.75 + UP * 0.92)
            t28 = ui_text("28-Layer Stack  (small error stays tame)", size=16, color=BLUE_3B, weight=BOLD).move_to(
                [-2.75, 1.92, 0]
            )
            stop_28 = DashedLine(ax_28.c2p(28, -1.25), ax_28.c2p(28, 1.25), color=BLUE_3B, stroke_width=1.4, stroke_opacity=0.65)
            # Placed cleanly to the right of the stop line inside ax_28 (zero collision below!)
            stop_28_lbl = ui_text("L = 28", size=12, color=BLUE_3B, weight=BOLD).next_to(
                ax_28.c2p(28, 0.85), RIGHT, buff=0.12
            )

            ax_64 = Axes(
                x_range=[0, 66, 16],
                y_range=[-1.45, 1.45, 1],
                x_length=6.05,
                y_length=1.74,
                axis_config={"stroke_color": HAIRLINE, "include_tip": False, "stroke_width": 1.5},
            ).move_to(LEFT * 2.75 + DOWN * 1.44)
            t64 = math_text(
                f"{cspan('64-Layer Stack', RED_3B)}  —  tiny error {cspan('ε', GOLD_3B)} compounds as {cspan('(1 + ε)', RED_3B)}<sup>{cspan('L', RED_3B)}</sup>",
                size=16,
                color=WHITE,
            ).move_to([-2.75, -0.22, 0])
            fit_width(t64, 6.1)

            x64_ticks = VGroup(
                ui_text("Layer 0", size=12, color=MUTED_3B).next_to(ax_64.c2p(0, -1.45), DOWN, buff=0.10),
                ui_text("Layer 28", size=12, color=MUTED_3B).next_to(ax_64.c2p(28, -1.45), DOWN, buff=0.10),
                ui_text("Layer 64", size=12, color=RED_3B, weight=BOLD).next_to(ax_64.c2p(64, -1.45), DOWN, buff=0.10),
            )
            eps_lbl_28 = math_text("<i>ε</i>", size=16, color=GOLD_3B).next_to(ax_28.c2p(0, 0.20), LEFT, buff=0.12)
            eps_lbl_64 = math_text("<i>ε</i>", size=16, color=GOLD_3B).next_to(ax_64.c2p(0, 0.20), LEFT, buff=0.12)

            # Calibrated envelope so L=64 peaks cleanly at ~1.18 (strictly inside y_range [-1.45, 1.45]!)
            eps = 0.032
            base_28 = (1.0 + eps) ** 28 - 1.0

            def env_fn(ell: float) -> float:
                return 0.13 + 0.23 * (((1.0 + eps) ** ell - 1.0) / base_28)

            prog = ValueTracker(0.03)
            self.add(prog)

            wave_28 = always_redraw(lambda: ax_28.plot(
                lambda x: env_fn(x) * math.sin(0.55 * x),
                x_range=[0, min(28.0, 64.0 * prog.get_value())],
                color=BLUE_3B,
                stroke_width=3.0,
            ))
            wave_64 = always_redraw(lambda: ax_64.plot(
                lambda x: env_fn(x) * math.sin(0.55 * x),
                x_range=[0, 64.0 * prog.get_value()],
                color=RED_3B,
                stroke_width=3.2,
            ))
            env_top_64 = always_redraw(lambda: ax_64.plot(
                lambda x: env_fn(x),
                x_range=[0, 64.0 * prog.get_value()],
                color=RED_3B,
                stroke_width=1.4,
                stroke_opacity=0.60,
            ))
            env_bot_64 = always_redraw(lambda: ax_64.plot(
                lambda x: -env_fn(x),
                x_range=[0, 64.0 * prog.get_value()],
                color=RED_3B,
                stroke_width=1.4,
                stroke_opacity=0.60,
            ))

            # Right panel: Width-to-depth ratio d/L & Scaling Fit R^2
            div_2 = DashedLine([1.00, -2.45, 0], [1.00, 2.70, 0], color=HAIRLINE, stroke_width=1.2)
            r_cx = 3.65

            r_title1 = math_text(f"Width-to-Depth  {cspan('d / L', GOLD_3B)}", size=21, color=WHITE).move_to([r_cx, 2.38, 0])
            bar_x0 = 2.88

            lbl_dl14 = ui_text("14B (40L)", size=15, color=BLUE_3B, weight=BOLD).move_to([2.08, 1.66, 0]).align_to([2.74, 0, 0], RIGHT)
            bar_dl14 = Rectangle(width=2.30, height=0.34, fill_color=BLUE_3B, fill_opacity=0.90, stroke_width=0).move_to([bar_x0 + 1.15, 1.66, 0])
            val_dl14 = ui_text("128", size=16, color=BLUE_3B, weight=BOLD).next_to(bar_dl14, RIGHT, buff=0.14)
            row_dl14 = VGroup(lbl_dl14, bar_dl14, val_dl14)

            lbl_dl32 = ui_text("32B (64L)", size=15, color=RED_3B, weight=BOLD).move_to([2.08, 1.06, 0]).align_to([2.74, 0, 0], RIGHT)
            bar_dl32 = Rectangle(width=1.44, height=0.34, fill_color=RED_3B, fill_opacity=0.92, stroke_width=0).move_to([bar_x0 + 0.72, 1.06, 0])
            val_dl32 = ui_text("80  (−38%)", size=15, color=RED_3B, weight=BOLD).next_to(bar_dl32, RIGHT, buff=0.14)
            row_dl32 = VGroup(lbl_dl32, bar_dl32, val_dl32)

            dl_note = ui_text("5,120 / 40 = 128   →   5,120 / 64 = 80", size=13, color=MUTED_3B).move_to([r_cx, 0.48, 0])

            r_sep = Line([1.35, 0.08, 0], [5.95, 0.08, 0], stroke_color=HAIRLINE, stroke_width=1.0)
            r_title2 = math_text(f"Variance Explained  {cspan('R²', GREEN_3B)}", size=21, color=WHITE).move_to([r_cx, -0.36, 0])

            lbl_r1 = ui_text("Width only", size=15, color=GOLD_3B, weight=BOLD).move_to([2.08, -1.06, 0]).align_to([2.74, 0, 0], RIGHT)
            bar_r1 = Rectangle(width=1.88, height=0.34, fill_color=GOLD_3B, fill_opacity=0.86, stroke_width=0).move_to([bar_x0 + 0.94, -1.06, 0])
            val_r1 = ui_text("0.79", size=16, color=GOLD_3B, weight=BOLD).next_to(bar_r1, RIGHT, buff=0.14)
            row_r1 = VGroup(lbl_r1, bar_r1, val_r1)

            lbl_r2 = ui_text("+ ln(d/L)", size=15, color=GREEN_3B, weight=BOLD).move_to([2.08, -1.68, 0]).align_to([2.74, 0, 0], RIGHT)
            bar_r2 = Rectangle(width=2.19, height=0.34, fill_color=GREEN_3B, fill_opacity=0.94, stroke_width=0).move_to([bar_x0 + 1.095, -1.68, 0])
            val_r2 = ui_text("0.92", size=16, color=GREEN_3B, weight=BOLD).next_to(bar_r2, RIGHT, buff=0.14)
            row_r2 = VGroup(lbl_r2, bar_r2, val_r2)

            r2_note = ui_text("Depth-to-width ratio explains the rebound", size=13, color=GREEN_3B).move_to([r_cx, -2.26, 0])

            # Choreography paced across ~23s to match narration
            self.play(FadeIn(card_14, shift=DOWN * 0.10), run_time=1.3)
            self.wait(1.0)
            self.play(Create(arch_arrow), FadeIn(card_32, shift=DOWN * 0.10), run_time=1.5)
            self.play(Indicate(card_32, color=RED_3B, scale_factor=1.04), run_time=1.1)

            self.play(
                Create(ax_28),
                FadeIn(t28),
                Create(stop_28),
                FadeIn(stop_28_lbl),
                FadeIn(eps_lbl_28),
                Create(ax_64),
                FadeIn(t64),
                FadeIn(x64_ticks),
                FadeIn(eps_lbl_64),
                run_time=1.8,
            )
            self.add(wave_28, wave_64, env_top_64, env_bot_64)
            self.play(prog.animate.set_value(1.0), run_time=7.0)

            self.play(Create(div_2), FadeIn(r_title1), FadeIn(row_dl14), FadeIn(row_dl32), FadeIn(dl_note), run_time=2.6)
            self.wait(1.2)
            self.play(Create(r_sep), FadeIn(r_title2), FadeIn(row_r1), FadeIn(row_r2), FadeIn(r2_note), run_time=2.8)
            self.play(Indicate(row_r2, color=GREEN_3B, scale_factor=1.05), run_time=1.0)

        self.clear_stage()

        # ==================================================================
        # BEAT 3: Pure 2D Geometry of SVD vs Dynamic Native Neurons
        # (Planes at y in [-2.20, 1.50], status tags OUTSIDE at y = 1.74,
        #  headers at y = 2.12 — clear of Beat 4's ponder badge at y >= 2.60!)
        # ==================================================================
        with self.narrate("ep03_b3_svd_intuition", breath=1.0):
            plane_l = NumberPlane(
                x_range=[-1.6, 1.6, 0.5],
                y_range=[-1.6, 1.6, 0.5],
                x_length=3.70,
                y_length=3.70,
                background_line_style={"stroke_color": GRID_COLOR, "stroke_width": 1.0, "stroke_opacity": 0.55},
                axis_config={"stroke_color": HAIRLINE, "stroke_width": 1.8},
            ).move_to(LEFT * 3.35 + DOWN * 0.35)
            l_hdr = ui_text("Dynamic Native Neurons", size=20, color=BLUE_3B, weight=BOLD).move_to([-3.35, 2.14, 0])
            l_foot = ui_text("Adapts axes on every token (e₁ ↔ e₂)", size=13, color=MUTED_3B).move_to([-3.35, -2.52, 0])

            plane_r = NumberPlane(
                x_range=[-1.6, 1.6, 0.5],
                y_range=[-1.6, 1.6, 0.5],
                x_length=3.70,
                y_length=3.70,
                background_line_style={"stroke_color": GRID_COLOR, "stroke_width": 1.0, "stroke_opacity": 0.55},
                axis_config={"stroke_color": HAIRLINE, "stroke_width": 1.8},
            ).move_to(RIGHT * 3.35 + DOWN * 0.35)
            r_hdr = ui_text("Fixed SVD Subspace", size=20, color=GREEN_3B, weight=BOLD).move_to([3.35, 2.14, 0])
            r_foot = ui_text("Frozen dominant axis v₁ — zero adaptation", size=13, color=MUTED_3B).move_to([3.35, -2.52, 0])

            vs_badge = _make_pill("vs", GOLD_3B, size=16)
            vs_badge.move_to([0.0, -0.35, 0])

            # Step 1: Build SVD geometrically from a unit circle of inputs h -> ApplyMatrix(W_down)
            th = math.radians(25.0)
            rot = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
            stretch = np.diag([1.30, 0.22])
            svd_mat = rot @ stretch @ rot.T

            unit_r = plane_r.x_length / 3.2 * 1.0
            unit_c = Circle(
                radius=unit_r,
                color=GREEN_3B,
                stroke_width=2.6,
                fill_color=GREEN_3B,
                fill_opacity=0.14,
            ).move_to(plane_r.get_origin())
            sample_angles = np.linspace(0, 2 * math.pi, 10, endpoint=False)
            circle_dots = VGroup(*[
                Dot(plane_r.c2p(math.cos(a), math.sin(a)), radius=0.046, color=GREEN_3B)
                for a in sample_angles
            ])
            shape_group = VGroup(unit_c, circle_dots)

            # Status tags sit cleanly ABOVE the planes at y = 1.74 (ZERO overlap with axes/arrows!)
            r_status = ui_text("Unit circle of inputs h", size=14, color=GREEN_3B, weight=BOLD).move_to([3.35, 1.74, 0])
            r_status_svd = math_text(
                f"Squashed by {cspan('W', GREEN_3B)}<sub>down</sub> → dominant axis {cspan('v', GREEN_3B)}<sub>1</sub>",
                size=15,
                color=WHITE,
            ).move_to([3.35, 1.74, 0])
            fit_width(r_status_svd, 4.1)

            v1_dir = np.array([math.cos(th), math.sin(th)])
            v1_line = Line(
                plane_r.c2p(*(-1.38 * v1_dir)),
                plane_r.c2p(*(1.38 * v1_dir)),
                color=GREEN_3B,
                stroke_width=3.2,
            )
            v1_glow = glow_mobject(v1_line, color=GREEN_3B)
            v1_lbl = math_text("<i>v</i><sub>1</sub>", size=21, color=GREEN_3B).move_to(
                plane_r.c2p(*(1.18 * v1_dir)) + UP * 0.28 + LEFT * 0.04
            )

            self.play(Create(plane_r), FadeIn(r_hdr), run_time=1.5)
            self.play(Create(unit_c), FadeIn(circle_dots), FadeIn(r_status), run_time=2.2)
            self.wait(3.2)
            # Watch W_down squash the circle into a thin green ellipse!
            self.play(
                ApplyMatrix(svd_mat, shape_group, about_point=plane_r.get_origin()),
                ReplacementTransform(r_status, r_status_svd),
                run_time=3.2,
            )
            self.play(Create(v1_glow), FadeIn(v1_lbl), FadeIn(r_foot), run_time=1.8)
            self.wait(3.0)

            # Now bring in Left panel (Dynamic Native Neurons) & compare 2 tokens side-by-side
            self.play(Create(plane_l), FadeIn(l_hdr), FadeIn(l_foot), FadeIn(vs_badge), run_time=1.6)

            tokens = [
                (
                    "Token 1: keeps e₁",
                    "Token 1: locked to v₁",
                    np.array([1.15, 0.38]),
                    np.array([1.15, 0.0]),
                    Line(plane_l.c2p(-1.42, 0), plane_l.c2p(1.42, 0), color=BLUE_3B, stroke_width=3.4),
                    math_text("<i>e</i><sub>1</sub>", size=20, color=BLUE_3B).move_to(plane_l.c2p(1.30, -0.28)),
                ),
                (
                    "Token 2: flips to e₂",
                    "Token 2: still locked to v₁",
                    np.array([0.36, 1.12]),
                    np.array([0.0, 1.12]),
                    Line(plane_l.c2p(0, -1.42), plane_l.c2p(0, 1.42), color=BLUE_3B, stroke_width=3.4),
                    math_text("<i>e</i><sub>2</sub>", size=20, color=BLUE_3B).move_to(plane_l.c2p(-0.28, 1.28)),
                ),
            ]

            active_l_items: VGroup | None = None
            active_r_items: VGroup | None = None
            r_tok_tag: Mobject | None = None
            for idx_t, (l_str, r_str, vec_h, kept_h, ax_hi, ax_lbl) in enumerate(tokens):
                v_l = Arrow(plane_l.c2p(0, 0), plane_l.c2p(*vec_h), buff=0, color=WHITE, stroke_width=3.6, max_tip_length_to_length_ratio=0.14)
                k_l = Arrow(plane_l.c2p(0, 0), plane_l.c2p(*kept_h), buff=0, color=BLUE_3B, stroke_width=4.2, max_tip_length_to_length_ratio=0.14)
                e_l = DashedLine(plane_l.c2p(*vec_h), plane_l.c2p(*kept_h), color=RED_3B, stroke_width=2.6)
                t_pill_l = ui_text(l_str, size=14, color=BLUE_3B, weight=BOLD).move_to([-3.35, 1.74, 0])

                w_pt = svd_mat @ vec_h
                w_proj = float(np.dot(w_pt, v1_dir)) * v1_dir
                v_r = Arrow(plane_r.c2p(0, 0), plane_r.c2p(*w_pt), buff=0, color=WHITE, stroke_width=3.6, max_tip_length_to_length_ratio=0.16)
                k_r = Arrow(plane_r.c2p(0, 0), plane_r.c2p(*w_proj), buff=0, color=GREEN_3B, stroke_width=4.2, max_tip_length_to_length_ratio=0.16)
                e_r = Line(plane_r.c2p(*w_pt), plane_r.c2p(*w_proj), color=RED_3B, stroke_width=2.8)
                t_pill_r = ui_text(r_str, size=14, color=GREEN_3B, weight=BOLD).move_to([3.35, 1.74, 0])

                new_l = VGroup(ax_hi, ax_lbl, v_l, k_l, e_l, t_pill_l)
                new_r = VGroup(v_r, k_r, e_r)

                if idx_t == 0:
                    self.play(
                        Create(ax_hi), FadeIn(ax_lbl), Create(v_l), Create(k_l), Create(e_l), FadeIn(t_pill_l),
                        ReplacementTransform(r_status_svd, t_pill_r),
                        Create(v_r), Create(k_r), Create(e_r),
                        run_time=2.6,
                    )
                    self.wait(3.2)
                else:
                    self.play(FadeOut(active_l_items), FadeOut(active_r_items), run_time=0.6)
                    self.play(
                        Create(ax_hi), FadeIn(ax_lbl), Create(v_l), Create(k_l), Create(e_l), FadeIn(t_pill_l),
                        ReplacementTransform(r_tok_tag, t_pill_r),
                        Create(v_r), Create(k_r), Create(e_r),
                        run_time=2.6,
                    )
                active_l_items = new_l
                active_r_items = new_r
                r_tok_tag = t_pill_r

        # NOTE: Keep BOTH planes & geometry live directly into Beat 4!

        # ==================================================================
        # BEAT 4: Pause & Predict! (3B1B Ponder Moment)
        # ==================================================================
        with self.narrate("ep03_b4_flip_ponder", breath=0.7):
            # Clean question pills in the generous 2.9-unit center column between planes
            q_dense = _make_pill("64L Dense:  ?", RED_3B, size=14)
            q_moe = _make_pill("MoE:  ?", GOLD_3B, size=14)
            q_stack = VGroup(q_dense, q_moe).arrange(DOWN, buff=0.22).move_to([0.0, -1.48, 0])

            self.play(Indicate(l_hdr, color=BLUE_3B, scale_factor=1.06), run_time=1.1)
            self.wait(1.3)
            self.play(Indicate(r_hdr, color=GREEN_3B, scale_factor=1.06), run_time=1.1)
            self.play(FadeIn(q_dense, shift=UP * 0.10), run_time=0.9)
            self.wait(1.8)
            self.play(FadeIn(q_moe, shift=UP * 0.10), run_time=0.9)
            self.wait(1.8)
            # Trigger the genuine 3B1B Pause & Predict beat!
            self.ponder(
                "Pause & predict: which loses less at 60+ layers — dynamic neurons, or fixed SVD?",
                hold=2.8,
                highlight=[plane_l, plane_r],
            )

        self.clear_stage()

        # ==================================================================
        # BEAT 5: The 16× Architectural Flip (SVD Loss / Native Loss)
        # ==================================================================
        with self.narrate("ep03_b5_flip_reveal", breath=1.2):
            ax = Axes(
                x_range=[-0.6, 8.2, 1],
                y_range=[-0.75, 4.35, 1],
                x_length=10.9,
                y_length=4.25,
                axis_config={"stroke_color": HAIRLINE, "include_tip": False, "stroke_width": 1.6},
            ).move_to(RIGHT * 0.25 + DOWN * 0.12)

            x_left_px = ax.c2p(-0.55, 0)[0]
            x_right_px = ax.c2p(8.05, 0)[0]
            zero_y = ax.c2p(0, 0)[1]
            one_y = ax.c2p(0, 1.0)[1]
            top_y = ax.c2p(0, 4.15)[1]

            zone_svd = Rectangle(
                width=x_right_px - x_left_px,
                height=one_y - zero_y,
                fill_color=GREEN_3B,
                fill_opacity=0.055,
                stroke_width=0,
            ).move_to([(x_left_px + x_right_px) / 2, (zero_y + one_y) / 2, 0])
            zone_nat = Rectangle(
                width=x_right_px - x_left_px,
                height=top_y - one_y,
                fill_color=GOLD_3B,
                fill_opacity=0.04,
                stroke_width=0,
            ).move_to([(x_left_px + x_right_px) / 2, (one_y + top_y) / 2, 0])

            y_ticks = VGroup(*[
                ui_text(f"{yv}×", size=12, color=DIM_3B).next_to(ax.c2p(-0.6, yv), LEFT, buff=0.10)
                for yv in (0, 1, 2, 3, 4)
            ])
            y_title = ui_text("SVD / Native Loss", size=13, color=MUTED_3B).move_to([ax.c2p(-0.55, 4.35)[0] + 0.55, 2.25, 0])

            zero_line = Line([x_left_px, zero_y, 0], [x_right_px, zero_y, 0], color=HAIRLINE, stroke_width=1.6)
            one_line = DashedLine([x_left_px, one_y, 0], [x_right_px, one_y, 0], color=WHITE, stroke_width=1.8, dash_length=0.12)
            one_lbl = ui_text("1.0× Parity", size=14, color=WHITE, weight=BOLD).move_to(ax.c2p(1.05, 1.24))

            data = [
                (0.0, 0.93, BLUE_3B, "Q3\n0.6B"),
                (1.0, 0.49, BLUE_3B, "Q3\n4B"),
                (2.0, 0.68, BLUE_3B, "Q3\n14B"),
                (3.0, 0.11, GREEN_3B, "Q3\n32B"),
                (4.0, -0.29, GREEN_3B, "G4\n31B"),
                (5.4, 1.77, GOLD_3B, "Q3\n30B-A3B"),
                (6.4, 2.01, GOLD_3B, "OLMoE\n1B-7B"),
                (7.4, 3.52, RED_3B, "G4\n26B-A4B"),
            ]

            hdr_d = ui_text("DENSE — Fixed SVD Wins (< 1.0×)", size=18, color=GREEN_3B, weight=BOLD).move_to(
                [ax.c2p(2.0, 0)[0], 2.58, 0]
            )
            hdr_m = ui_text("MoE — Native Neurons Win (> 1.0×)", size=18, color=GOLD_3B, weight=BOLD).move_to(
                [ax.c2p(6.4, 0)[0], 2.58, 0]
            )
            div_x = ax.c2p(4.7, 0)[0]
            div_line = DashedLine([div_x, ax.c2p(0, -0.72)[1], 0], [div_x, 2.68, 0], color=DIM_3B, stroke_width=1.5)

            bars = VGroup()
            lbls = VGroup()
            vals = VGroup()
            for idx_d, (x_i, v_i, col, name) in enumerate(data):
                p0 = ax.c2p(x_i, 0)
                p1 = ax.c2p(x_i, v_i)
                bh = max(0.06, abs(p1[1] - p0[1]))
                bar = Rectangle(
                    width=0.60,
                    height=bh,
                    fill_color=col,
                    fill_opacity=0.90,
                    stroke_color=WHITE,
                    stroke_width=0.7,
                )
                bar.move_to([p0[0], p0[1] + (bh / 2 if v_i >= 0 else -bh / 2), 0])
                bars.add(bar)

                lbl = ui_text(name, size=13, color=MUTED_3B, weight=BOLD).move_to([p0[0], -2.53, 0])
                lbls.add(lbl)

                if idx_d == 0:
                    v_txt = ui_text(f"{v_i:.2f}×", size=13, color="#0A0E17", weight=BOLD).move_to(
                        bar.get_top() + DOWN * 0.22
                    )
                elif v_i < 0:
                    v_txt = ui_text(f"−{abs(v_i):.2f}×", size=14, color=col, weight=BOLD).next_to(
                        bar, DOWN, buff=0.07
                    )
                else:
                    v_txt = ui_text(f"{v_i:.2f}×", size=15, color=col, weight=BOLD).next_to(
                        bar, UP, buff=0.08
                    )
                vals.add(v_txt)

            # Denoising callout angled cleanly into G4 31B, well clear of 0.11x
            denoise_pill = _make_pill("Negative = denoising! (loss drops)", GREEN_3B, size=13)
            denoise_pill.move_to(ax.c2p(1.90, 2.18))
            denoise_arrow = Arrow(
                denoise_pill.get_right() + DOWN * 0.08,
                bars[4].get_top() + UP * 0.08 + RIGHT * 0.04,
                buff=0.08,
                color=GREEN_3B,
                stroke_width=2.2,
                max_tip_length_to_length_ratio=0.12,
            )

            # Yellow brace highlighting 16x Architectural Flip (0.11x vs 1.77x)
            brace_y = ax.c2p(0, 2.76)[1]
            brace_anchor = VGroup(
                Dot([bars[3].get_center()[0], brace_y, 0], radius=0.001, fill_opacity=0),
                Dot([bars[5].get_center()[0], brace_y, 0], radius=0.001, fill_opacity=0),
            )
            flip_brace = Brace(brace_anchor, UP, color=YELLOW_3B)
            flip_txt = ui_text("16× Architectural Flip (0.11× vs 1.77×)", size=16, color=YELLOW_3B, weight=BOLD).next_to(
                flip_brace, UP, buff=0.08
            )

            # Choreography paced across ~26s to sync with narration
            self.play(
                FadeIn(zone_svd),
                FadeIn(zone_nat),
                Create(ax),
                FadeIn(y_ticks),
                FadeIn(y_title),
                Create(zero_line),
                Create(one_line),
                FadeIn(one_lbl),
                Create(div_line),
                FadeIn(hdr_d),
                FadeIn(hdr_m),
                FadeIn(lbls),
                run_time=2.6,
            )
            self.wait(1.8)
            # Reveal Dense bars (0.6B -> 32B)
            self.play(
                LaggedStart(*[FadeIn(b, shift=UP * 0.14) for b in bars[:4]], lag_ratio=0.28),
                LaggedStart(*[FadeIn(v) for v in vals[:4]], lag_ratio=0.28),
                run_time=4.0,
            )
            self.play(Indicate(bars[3], color=GREEN_3B, scale_factor=1.10), run_time=1.0)
            self.wait(1.5)
            # Gemma 4 31B negative denoising bar!
            self.play(
                FadeIn(bars[4], shift=DOWN * 0.14),
                FadeIn(vals[4]),
                FadeIn(denoise_pill, shift=UP * 0.10),
                Create(denoise_arrow),
                run_time=2.6,
            )
            self.wait(4.0)
            # Reveal MoE bars — complete reversal!
            self.play(
                LaggedStart(*[FadeIn(b, shift=UP * 0.22) for b in bars[5:]], lag_ratio=0.30),
                LaggedStart(*[FadeIn(v) for v in vals[5:]], lag_ratio=0.30),
                run_time=3.6,
            )
            self.play(Create(flip_brace), FadeIn(flip_txt, shift=UP * 0.08), run_time=1.8)

        self.clear_stage()

        # ==================================================================
        # BEAT 6: Write-Space Effective Rank (r_eff / d) + Hook to Episode 4
        # ==================================================================
        with self.narrate("ep03_b6_effective_rank_hook", breath=1.4):
            # Left: Calibrated Output Covariance Spectra (explained intuitively first!)
            ax_s = Axes(
                x_range=[0, 1.05, 0.25],
                y_range=[0, 1.10, 0.25],
                x_length=5.85,
                y_length=3.85,
                axis_config={"stroke_color": HAIRLINE, "include_tip": False, "stroke_width": 1.6},
            ).move_to(LEFT * 2.55 + DOWN * 0.25)

            s_hdr = ui_text("Energy per Write Direction", size=20, color=WHITE, weight=BOLD).move_to(
                [ax_s.get_center()[0], 2.48, 0]
            )
            s_sub = ui_text("Sorted output directions (most-used → least-used)", size=14, color=MUTED_3B).move_to(
                [ax_s.get_center()[0], 2.08, 0]
            )
            x_s_lbl = ui_text("Sorted directions (fraction of width)", size=14, color=MUTED_3B).next_to(
                ax_s.x_axis, DOWN, buff=0.20
            )
            y_s_lbl = math_text("<i>λ</i><sub><i>i</i></sub> / <i>λ</i><sub>1</sub>", size=18, color=MUTED_3B).next_to(
                ax_s.y_axis, LEFT, buff=0.14
            )

            sx, sy_g = _calibrated_spectrum(0.003)
            _, sy_q32 = _calibrated_spectrum(0.182)
            _, sy_moe = _calibrated_spectrum(0.372)

            c_g = ax_s.plot_line_graph(sx, sy_g, add_vertex_dots=False, line_color=PURPLE_3B, stroke_width=3.6)
            c_q32 = ax_s.plot_line_graph(sx, sy_q32, add_vertex_dots=False, line_color=BLUE_3B, stroke_width=3.3)
            c_moe = ax_s.plot_line_graph(sx, sy_moe, add_vertex_dots=False, line_color=GOLD_3B, stroke_width=3.8)

            # Compute exact curve anchor points so zero arrows cross another curve!
            idx_q = int(0.15 * (len(sx) - 1))
            idx_m = int(0.22 * (len(sx) - 1))

            lbl_cg = ui_text("Gemma-4-31B (razor spike)", size=13, color=PURPLE_3B, weight=BOLD).move_to(ax_s.c2p(0.47, 0.94))
            arr_cg = Arrow(lbl_cg.get_left(), ax_s.c2p(0.015, 0.86), buff=0.06, color=PURPLE_3B, stroke_width=1.8, max_tip_length_to_length_ratio=0.14)

            lbl_cm = ui_text("OLMoE MoE (wide write space)", size=13, color=GOLD_3B, weight=BOLD).move_to(ax_s.c2p(0.62, 0.62))
            arr_cm = Arrow(lbl_cm.get_left() + DOWN * 0.04, ax_s.c2p(sx[idx_m], sy_moe[idx_m]), buff=0.06, color=GOLD_3B, stroke_width=1.8, max_tip_length_to_length_ratio=0.14)

            lbl_cq = ui_text("Qwen3-32B (narrow)", size=13, color=BLUE_3B, weight=BOLD).move_to(ax_s.c2p(0.48, 0.16))
            arr_cq = Arrow(lbl_cq.get_left(), ax_s.c2p(sx[idx_q], sy_q32[idx_q]), buff=0.06, color=BLUE_3B, stroke_width=1.8, max_tip_length_to_length_ratio=0.16)

            # Right: Effective Rank r_eff / d Horizontal Bars
            div_6 = DashedLine([0.75, -2.45, 0], [0.75, 2.65, 0], color=HAIRLINE, stroke_width=1.2)
            rank_cx = 3.55
            rank_hdr = math_text("Effective Rank  <i>r</i><sub>eff</sub> / <i>d</i>", size=20, color=WHITE).move_to([rank_cx, 2.48, 0])
            rank_sub = ui_text("Fraction of highway width used", size=14, color=MUTED_3B).move_to([rank_cx, 2.08, 0])

            rank_rows = [
                ("Gemma-4-31B", 0.003, PURPLE_3B, 1.45),
                ("Qwen3-14B", 0.136, BLUE_3B, 0.90),
                ("Qwen3-32B", 0.182, BLUE_3B, 0.35),
                ("Qwen3-0.6B", 0.239, BLUE_3B, -0.20),
                ("30B-A3B MoE", 0.300, GOLD_3B, -0.85),
                ("OLMoE MoE", 0.372, GOLD_3B, -1.40),
            ]
            row_sep = Line([1.10, -0.52, 0], [5.95, -0.52, 0], stroke_color=HAIRLINE, stroke_width=1.0)

            r_bars = VGroup()
            bar_start_x = 3.12
            for nm, rv, col, yy in rank_rows:
                lbl = ui_text(nm, size=14, color=col, weight=BOLD).move_to([2.0, yy, 0]).align_to([2.96, 0, 0], RIGHT)
                bw = max(0.06, rv * 5.4)
                bar = Rectangle(width=bw, height=0.30, fill_color=col, fill_opacity=0.92, stroke_width=0).move_to(
                    [bar_start_x + bw / 2, yy, 0]
                )
                vt = ui_text(f"{rv:.3f}", size=14, color=col, weight=BOLD).next_to(bar, RIGHT, buff=0.10)
                r_bars.add(VGroup(lbl, bar, vt))

            moe_callout = _make_pill("MoEs: 2.2–2.7× higher effective rank", GOLD_3B, size=13, max_w=4.7)
            moe_callout.move_to([rank_cx, -1.96, 0])

            ep4_hook = _make_pill("Next in Ep. 04  →  Zoom inside a single layer", PURPLE_3B, size=13, max_w=4.9)
            ep4_hook.move_to([rank_cx, -2.52, 0])

            # Choreography paced across ~35s to match plain-English buildup + narration
            self.play(
                Create(ax_s),
                FadeIn(s_hdr),
                FadeIn(s_sub),
                FadeIn(x_s_lbl),
                FadeIn(y_s_lbl),
                Create(div_6),
                FadeIn(rank_hdr),
                FadeIn(rank_sub),
                run_time=2.8,
            )
            self.wait(6.8)
            # First reveal collapsed deep dense spectra
            self.play(
                Create(c_g),
                FadeIn(lbl_cg),
                Create(arr_cg),
                FadeIn(r_bars[0], shift=RIGHT * 0.12),
                run_time=3.4,
            )
            self.wait(2.4)
            self.play(
                Create(c_q32),
                FadeIn(lbl_cq),
                Create(arr_cq),
                LaggedStart(*[FadeIn(r, shift=RIGHT * 0.12) for r in r_bars[1:4]], lag_ratio=0.28),
                run_time=3.4,
            )
            self.wait(2.8)
            # Then reveal MoE wide write space (2.2-2.7x higher rank)
            self.play(
                Create(row_sep),
                Create(glow_mobject(c_moe, color=GOLD_3B)),
                FadeIn(lbl_cm),
                Create(arr_cm),
                LaggedStart(*[FadeIn(r, shift=RIGHT * 0.14) for r in r_bars[4:]], lag_ratio=0.30),
                run_time=3.6,
            )
            self.play(FadeIn(moe_callout, shift=UP * 0.08), run_time=1.2)
            self.wait(6.5)
            # Clean Episode 4 teaser hook right on cue!
            self.play(FadeIn(ep4_hook, shift=UP * 0.10), run_time=1.4)


if __name__ == "__main__":
    meta = render_manim_episode(
        script_path=Path(__file__).resolve(),
        scene_name="Episode03",
        beats=BEATS,
        out_mp4=OUT_MP4,
        contact_png=OUT_CONTACT,
    )
    print(meta)
