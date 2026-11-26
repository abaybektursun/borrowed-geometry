"""Episode 5 of SCALEREGIME: Sparsity Is Not Modularity — Residual Geometry & Causal Spillover."""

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
    Arrow,
    Axes,
    Circle,
    Create,
    CubicBezier,
    DashedLine,
    DashedVMobject,
    Dot,
    FadeIn,
    FadeOut,
    Indicate,
    LaggedStart,
    Line,
    Polygon,
    Rectangle,
    RoundedRectangle,
    ShowPassingFlash,
    VGroup,
    ValueTracker,
    always_redraw,
    smooth,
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
    BeatSpec,
    ScaleregimeScene,
    cspan,
    fit_width,
    math_text,
    render_manim_episode,
    rspan,
    ui_text,
)

EP_TAG = "EP 05"
EP_TITLE = "Sparsity Is Not Modularity: Residual Geometry & Causal Spillover"
OUT_MP4 = VIDEOS_DIR / "ep05_causal_spillover.mp4"
OUT_CONTACT = VIDEOS_DIR / "contact_ep05.png"

SCATTER_DATA = [
    ("Q3-0.6B", 3.60, 0.0132, BLUE_3B),
    ("Q3-1.7B", 5.88, 0.0168, BLUE_3B),
    ("Q3-4B", 5.05, 0.0131, BLUE_3B),
    ("Q3-4B-Base", 4.50, 0.0041, BLUE_3B),
    ("Q3-8B", 6.45, 0.0045, BLUE_3B),
    ("Q3-14B", 8.22, 0.0057, BLUE_3B),
    ("Q3-32B", 3.78, 0.0023, BLUE_3B),
    ("30B-A3B", 1.96, 0.0056, GOLD_3B),
    ("OLMoE", 2.15, 0.0148, GOLD_3B),
    ("G4-E2B", 4.54, 0.0127, GREEN_3B),
    ("G4-E4B", 7.15, 0.0264, GREEN_3B),
    ("G4-31B", 2.72, 0.0316, GREEN_3B),
    ("G4-26B D", 1.25, 0.1120, RED_3B),
    ("G4-26B M", -0.81, 0.0391, PURPLE_3B),
]

BEATS: list[BeatSpec] = [
    BeatSpec(
        id="ep05_b1_sparsity_ponder",
        spoken=(
            "We proved neuron axes are privileged, and ninety percent of neurons sit silent on any token. "
            "When Circuit A lights up blue neurons and Circuit B lights up disjoint purple ones, they look cleanly separated. "
            "Yet every layer reads from and writes onto one shared whiteboard — the residual stream, "
            "a single vector of width d-model, repeatedly rescaled by R M S norm. "
            "Pause and predict: are A and B really causally isolated?"
        ),
        subtitle="90% silent neurons look separate — yet every layer writes onto one shared residual whiteboard",
        breath=0.7,
    ),
    BeatSpec(
        id="ep05_b2_protocol",
        spoken=(
            "Let us test it directly on two unrelated targets, A and B. "
            "First, trace backward using gradient times activation — measuring both how loudly each earlier neuron fires "
            "and how sensitive Target A is to it — to find A's top thirty-two causal drivers. "
            "Second, silence those drivers by freezing them at their dataset average. "
            "Third, measure how much Target A drops, F-own, alongside any unintended shift in unrelated Target B, F-cross. "
            "To be fair, we judge their spillover ratio S-off against random neurons that fire just as loudly "
            "and write just as strongly into the stream — matched within ten percent on activation energy and write norm."
        ),
        subtitle="Spillover <i>S</i><sub>off</sub> = <i>F</i><sub>cross</sub> / <i>F</i><sub>own</sub>  vs.  ±10% energy &amp; write-norm matched random control",
        breath=0.9,
    ),
    BeatSpec(
        id="ep05_b3_decoupling",
        spoken=(
            "Plot causal spillover against static basis privilege across all fourteen models. "
            "If static privilege meant modular circuits, points should slide down this dashed expectation curve. "
            "Instead, the real models scatter everywhere. "
            "Rank correlation — Spearman rho, where one means lockstep and zero means no link — "
            "stays flat from minus zero point one one to plus zero point three seven. "
            "Static firing sparsity does not buy causal modularity."
        ),
        subtitle="Static privilege decouples from causal isolation: Spearman ρ = −0.11 to +0.37 (no coupling)",
        breath=1.0,
    ),
    BeatSpec(
        id="ep05_b4_factor1_width",
        spoken=(
            "Then what keeps circuits from leaking? "
            "Factor one is residual stream width, d-model. "
            "In a cramped low-dimensional room, two random arrows almost always overlap. "
            "In a five-thousand-dimensional room, two random arrows sit nearly perpendicular, "
            "with typical overlap shrinking as one over the square root of d. "
            "Widening d-model from two thousand forty-eight to five thousand one hundred twenty cuts dense spillover "
            "seven point five times, from one point six eight to zero point two three percent. "
            "That is why narrow thirty-B A-three-B leaks two point five times more than thirty-two-B, "
            "despite three point five times lower pruning loss."
        ),
        subtitle="Factor 1 — Residual width <i>d</i><sub>model</sub>: overlap ~ 1/√<i>d</i> cuts dense spillover 7.5× (1.68% → 0.23%)",
        breath=1.0,
    ),
    BeatSpec(
        id="ep05_b5_factor2_routing",
        spoken=(
            "What if we freeze width and only turn on conditional routing? "
            "Gemma four twenty-six-B gives a built-in natural experiment. "
            "At the exact same width of two thousand eight hundred sixteen, every layer runs a parallel dense branch "
            "beside a parallel mixture-of-experts branch. "
            "Dense leaks eleven point two zero percent, while routing drops spillover to three point nine one percent: "
            "two point eight six times cleaner at identical width."
        ),
        subtitle="Factor 2 — Conditional routing at fixed <i>d</i> = 2,816 cuts spillover 2.86× (11.20% → 3.91%)",
        breath=1.0,
    ),
    BeatSpec(
        id="ep05_b6_grand_synthesis",
        spoken=(
            "Zoom out, and the entire series condenses into four laws. "
            "One: native neuron axes are privileged on fourteen of fifteen models and twelve of twelve linear probes. "
            "Two: MoEs gain sparsity through coarse router skew while experts stay dense inside. "
            "Three: past sixty layers, dense writes collapse into low-rank subspaces while MoEs stay wide. "
            "Four: causal isolation comes from stream width times routing, not static sparsity."
        ),
        subtitle="SCALEREGIME · Four geometric laws explain how scale organizes transformer computation",
        breath=1.8,
    ),
]


def _make_target_node(letter: str, fill_color: str, radius: float = 0.34) -> VGroup:
    circ = Circle(
        radius=radius,
        fill_color=fill_color,
        fill_opacity=0.95,
        stroke_color=WHITE,
        stroke_width=1.6,
    )
    txt = ui_text(letter, size=24, color="#0A0E17", weight=BOLD).move_to(circ)
    return VGroup(circ, txt)


def _make_pill_badge(label: str, color: str, font_size: int = 15, fill: str = DARK_CARD) -> VGroup:
    txt = ui_text(label, size=font_size, color=color, weight=BOLD)
    bg = RoundedRectangle(
        width=txt.width + 0.36,
        height=txt.height + 0.20,
        corner_radius=0.10,
        fill_color=fill,
        fill_opacity=0.95,
        stroke_color=color,
        stroke_width=1.4,
    )
    txt.move_to(bg)
    return VGroup(bg, txt)


class Episode05(ScaleregimeScene):
    ep_tag = EP_TAG
    ep_title = EP_TITLE
    beats = BEATS

    def construct(self) -> None:
        # ==================================================================
        # BEAT 1: Sparsity Illusion + Shared Residual Highway + Ponder Pause
        # ==================================================================
        with self.narrate("ep05_b1_sparsity_ponder", breath=0.7):
            # Brief, crisp episode title card
            ep_title = ui_text("Sparsity Is Not Modularity", size=44, color=WHITE, weight=BOLD).move_to(UP * 0.42)
            ep_sub = ui_text(
                "Episode 05 · Residual Geometry & Causal Spillover",
                size=21,
                color=RED_3B,
                weight=BOLD,
            ).next_to(ep_title, DOWN, buff=0.28)
            self.play(FadeIn(ep_title, shift=UP * 0.14), FadeIn(ep_sub, shift=UP * 0.10), run_time=0.80)
            self.wait(0.90)
            self.play(FadeOut(ep_title, shift=UP * 0.08), FadeOut(ep_sub, shift=UP * 0.08), run_time=0.50)

            # Left: 6x6 neuron grid (centered at x=-4.22, y=-0.18; stays well below y=2.30)
            grid_nodes = VGroup()
            active_a = {(1, 1), (2, 3), (4, 1), (5, 2)}
            active_b = {(1, 4), (3, 5), (4, 4)}

            for r in range(6):
                for c in range(6):
                    pos = np.array([-5.38 + c * 0.46, 0.96 - r * 0.46, 0.0])
                    if (r, c) in active_a:
                        halo = Circle(
                            radius=0.16,
                            stroke_color=BLUE_3B,
                            stroke_width=1.4,
                            stroke_opacity=0.45,
                            fill_color=BLUE_3B,
                            fill_opacity=0.18,
                        ).move_to(pos)
                        core = Dot(pos, color=BLUE_3B, radius=0.095)
                        grid_nodes.add(VGroup(halo, core))
                    elif (r, c) in active_b:
                        halo = Circle(
                            radius=0.16,
                            stroke_color=PURPLE_3B,
                            stroke_width=1.4,
                            stroke_opacity=0.45,
                            fill_color=PURPLE_3B,
                            fill_opacity=0.18,
                        ).move_to(pos)
                        core = Dot(pos, color=PURPLE_3B, radius=0.095)
                        grid_nodes.add(VGroup(halo, core))
                    else:
                        silent = Circle(
                            radius=0.072,
                            stroke_color=DIM_3B,
                            stroke_width=1.25,
                            fill_opacity=0.0,
                        ).move_to(pos)
                        grid_nodes.add(silent)

            grid_frame = RoundedRectangle(
                width=2.92,
                height=2.92,
                corner_radius=0.14,
                fill_color=DARK_CARD,
                fill_opacity=0.55,
                stroke_color=HAIRLINE,
                stroke_width=1.2,
            ).move_to(grid_nodes.get_center())

            grid_hdr = ui_text("90% Silent Neurons", size=20, color=WHITE, weight=BOLD).next_to(
                grid_frame, UP, buff=0.22
            )
            grid_leg = math_text(
                f"{cspan('● Circuit A', BLUE_3B)}   ·   {cspan('● Circuit B', PURPLE_3B)}",
                size=16,
                color=MUTED_3B,
            ).next_to(grid_frame, DOWN, buff=0.20)

            # Right: Target A and Target B (kept across transition to Beat 2!)
            targ_a = _make_target_node("A", BLUE_3B, radius=0.36).move_to([3.55, 0.88, 0.0])
            targ_b = _make_target_node("B", PURPLE_3B, radius=0.36).move_to([3.55, -1.12, 0.0])
            lbl_a_top = ui_text("Target Circuit A", size=19, color=BLUE_3B, weight=BOLD).next_to(
                targ_a, RIGHT, buff=0.22
            )
            lbl_a_sub = ui_text("Active blue pathway", size=14, color=MUTED_3B).next_to(
                lbl_a_top, DOWN, buff=0.08, aligned_edge=LEFT
            )
            lbl_b_top = ui_text("Target Circuit B", size=19, color=PURPLE_3B, weight=BOLD).next_to(
                targ_b, RIGHT, buff=0.22
            )
            lbl_b_sub = ui_text("Disjoint purple neurons", size=14, color=MUTED_3B).next_to(
                lbl_b_top, DOWN, buff=0.08, aligned_edge=LEFT
            )

            # Center: Shared Residual Highway + RMSNorm (kept across transition to Beat 2!)
            stream_box = RoundedRectangle(
                width=1.56,
                height=3.30,
                corner_radius=0.14,
                fill_color=DARK_CARD,
                fill_opacity=0.96,
                stroke_color=GOLD_3B,
                stroke_width=2.3,
            ).move_to([-0.38, -0.18, 0.0])
            lane_lines = VGroup(
                *[
                    Line(
                        stream_box.get_top() + DOWN * 0.16 + RIGHT * dx,
                        stream_box.get_bottom() + UP * 0.16 + RIGHT * dx,
                        stroke_color=GOLD_3B,
                        stroke_width=1.0,
                        stroke_opacity=0.18,
                    )
                    for dx in (-0.45, -0.15, 0.15, 0.45)
                ]
            )
            rmsnorm_box = RoundedRectangle(
                width=1.36,
                height=0.52,
                corner_radius=0.09,
                fill_color="#0D221D",
                fill_opacity=0.98,
                stroke_color=GREEN_3B,
                stroke_width=1.7,
            ).move_to(stream_box.get_center())
            rmsnorm_lbl = ui_text("RMSNorm", size=16, color=GREEN_3B, weight=BOLD).move_to(rmsnorm_box)
            stream_core = VGroup(stream_box, lane_lines, rmsnorm_box, rmsnorm_lbl)

            stream_hdr = ui_text("Shared Residual Highway", size=19, color=GOLD_3B, weight=BOLD).next_to(
                stream_box, UP, buff=0.44
            )
            stream_sub = math_text(
                f"<i>x</i> ∈ ℝ<sup><i>d</i></sup>  (width <i>d</i><sub>model</sub>)",
                size=16,
                color=MUTED_3B,
            ).next_to(stream_box, UP, buff=0.14)

            # Arrows into & out of the shared stream
            arr_in_a = Arrow(
                grid_frame.get_right() + UP * 0.72,
                stream_box.get_left() + UP * 0.72,
                buff=0.12,
                color=BLUE_3B,
                stroke_width=3.2,
            )
            arr_in_b = Arrow(
                grid_frame.get_right() + DOWN * 0.78,
                stream_box.get_left() + DOWN * 0.78,
                buff=0.12,
                color=PURPLE_3B,
                stroke_width=3.2,
            )
            arr_out_a = Arrow(
                stream_box.get_right() + UP * 0.96,
                targ_a.get_left(),
                buff=0.12,
                color=BLUE_3B,
                stroke_width=3.4,
            )
            arr_out_b = Arrow(
                stream_box.get_right() + DOWN * 0.88,
                targ_b.get_left(),
                buff=0.12,
                color=PURPLE_3B,
                stroke_width=3.4,
            )

            # Subtle cross-talk leak path from Circuit A through RMSNorm toward Circuit B
            leak_curve = CubicBezier(
                stream_box.get_left() + UP * 0.72,
                stream_box.get_center() + UP * 0.45 + RIGHT * 0.15,
                stream_box.get_center() + DOWN * 0.55 + RIGHT * 0.30,
                targ_b.get_left() + LEFT * 0.10,
                stroke_color=RED_3B,
                stroke_width=5.2,
            )
            leak_dashed = DashedVMobject(
                CubicBezier(
                    stream_box.get_left() + UP * 0.72,
                    stream_box.get_center() + UP * 0.45 + RIGHT * 0.15,
                    stream_box.get_center() + DOWN * 0.55 + RIGHT * 0.30,
                    targ_b.get_left() + LEFT * 0.10,
                    stroke_color=RED_3B,
                    stroke_width=2.2,
                    stroke_opacity=0.72,
                ),
                num_dashes=16,
            )
            q_tag = _make_pill_badge("Shared channel → leak?", RED_3B, font_size=14, fill="#221015").move_to(
                [1.82, -0.05, 0.0]
            )

            # Choreograph Beat 1 synced to ~26s speech + 3.6s ponder pause
            self.play(
                FadeIn(grid_frame),
                FadeIn(grid_hdr),
                LaggedStart(*[FadeIn(n, scale=0.85) for n in grid_nodes], lag_ratio=0.02),
                FadeIn(grid_leg),
                run_time=3.5,
            )
            self.play(
                FadeIn(targ_a, scale=0.9),
                FadeIn(lbl_a_top),
                FadeIn(lbl_a_sub),
                FadeIn(targ_b, scale=0.9),
                FadeIn(lbl_b_top),
                FadeIn(lbl_b_sub),
                run_time=2.8,
            )
            self.wait(1.8)
            self.play(
                FadeIn(stream_core, scale=0.96),
                FadeIn(stream_hdr, shift=UP * 0.08),
                FadeIn(stream_sub, shift=UP * 0.06),
                Create(arr_in_a),
                Create(arr_in_b),
                Create(arr_out_a),
                Create(arr_out_b),
                run_time=3.6,
            )
            self.wait(1.6)
            self.play(
                Create(leak_dashed),
                FadeIn(q_tag, scale=0.94),
                ShowPassingFlash(leak_curve, time_width=0.45),
                run_time=2.6,
            )
            self.play(ShowPassingFlash(leak_curve.copy(), time_width=0.42), run_time=1.8)

            # Pause & Ponder pedagogy right when narrator asks the question!
            self.ponder(
                "Pause & predict: if A and B use different neurons, are they causally isolated?",
                hold=2.8,
                highlight=stream_core,
            )

        # Continuity transition to Beat 2: keep the residual highway & Target A / B!
        self.clear_stage(stream_core, targ_a, targ_b, run_time=0.55)

        # ==================================================================
        # BEAT 2: Plain-English Causal Ablation Protocol + Matched Control
        # ==================================================================
        with self.narrate("ep05_b2_protocol", breath=0.9):
            col_x = [-5.30, -2.85, -0.35, 2.20]
            col_titles = ["Layer 0", "Layers 1..ℓ−1", "Residual Stream", "Target Layer ℓ"]
            col_headers = VGroup(
                *[
                    ui_text(t, size=18, color=MUTED_3B, weight=BOLD).move_to([cx, 2.70, 0.0])
                    for cx, t in zip(col_x, col_titles)
                ]
            )

            # Smoothly glide the kept stream & targets into their Beat 2 columns
            target_stream = RoundedRectangle(
                width=1.08,
                height=3.45,
                corner_radius=0.12,
                fill_color=DARK_CARD,
                fill_opacity=0.96,
                stroke_color=GOLD_3B,
                stroke_width=2.1,
            ).move_to([col_x[2], -0.08, 0.0])
            target_lanes = VGroup(
                *[
                    Line(
                        target_stream.get_top() + DOWN * 0.16 + RIGHT * dx,
                        target_stream.get_bottom() + UP * 0.16 + RIGHT * dx,
                        stroke_color=GOLD_3B,
                        stroke_width=1.0,
                        stroke_opacity=0.18,
                    )
                    for dx in (-0.28, 0.0, 0.28)
                ]
            )
            target_rms_box = RoundedRectangle(
                width=0.94,
                height=0.50,
                corner_radius=0.08,
                fill_color="#0D221D",
                fill_opacity=0.98,
                stroke_color=GREEN_3B,
                stroke_width=1.6,
            ).move_to(target_stream.get_center())
            target_rms_lbl = ui_text("RMSNorm", size=13, color=GREEN_3B, weight=BOLD).move_to(target_rms_box)
            new_stream_core = VGroup(target_stream, target_lanes, target_rms_box, target_rms_lbl)

            self.play(
                stream_core.animate.become(new_stream_core),
                targ_a.animate.move_to([col_x[3], 0.94, 0.0]).scale(0.92),
                targ_b.animate.move_to([col_x[3], -1.08, 0.0]).scale(0.92),
                FadeIn(col_headers),
                run_time=1.6,
            )

            # Upstream neurons in Layer 0 and Layers 1..l-1
            l0_y = [1.42, 0.70, -0.04, -0.80, -1.50]
            l1_y = [1.50, 0.88, 0.24, -0.40, -1.02, -1.58]
            drv_0, drv_1 = {0, 1}, {0, 1, 2}
            ctl_0, ctl_1 = {3}, {4, 5}

            l0_nodes = VGroup()
            for idx, yy in enumerate(l0_y):
                col = BLUE_3B if idx in drv_0 else (GREEN_3B if idx in ctl_0 else DIM_3B)
                rad = 0.135 if idx in (drv_0 | ctl_0) else 0.075
                l0_nodes.add(Dot([col_x[0], yy, 0.0], color=col, radius=rad))

            l1_nodes = VGroup()
            for idx, yy in enumerate(l1_y):
                col = BLUE_3B if idx in drv_1 else (GREEN_3B if idx in ctl_1 else DIM_3B)
                rad = 0.145 if idx in (drv_1 | ctl_1) else 0.075
                l1_nodes.add(Dot([col_x[1], yy, 0.0], color=col, radius=rad))

            self.play(
                LaggedStart(*[FadeIn(n, scale=0.8) for n in l0_nodes], lag_ratio=0.06),
                LaggedStart(*[FadeIn(n, scale=0.8) for n in l1_nodes], lag_ratio=0.06),
                run_time=1.6,
            )

            # Step 1: Backward traces (gradient x activation -> top-32 causal drivers)
            traces = VGroup()
            for i1 in drv_1:
                traces.add(
                    DashedLine(
                        targ_a.get_left() + LEFT * 0.04,
                        l1_nodes[i1].get_center(),
                        color=BLUE_3B,
                        stroke_width=2.2,
                        dash_length=0.14,
                    )
                )
            for i0 in drv_0:
                for i1 in (i0, i0 + 1):
                    traces.add(
                        DashedLine(
                            l1_nodes[i1].get_center(),
                            l0_nodes[i0].get_center(),
                            color=BLUE_3B,
                            stroke_width=1.8,
                            stroke_opacity=0.80,
                            dash_length=0.14,
                        )
                    )

            step1_pill = _make_pill_badge(
                "1 · Trace top-32 drivers (gradient × activation)",
                BLUE_3B,
                font_size=15,
            ).move_to([-2.05, 2.08, 0.0])

            self.play(Create(traces), FadeIn(step1_pill, shift=DOWN * 0.08), run_time=3.8)
            self.wait(4.6)

            # Step 2: Silence (mean-ablate) top-32 drivers with crisp red X's
            x_marks = VGroup()
            silenced_dots = []
            for node_grp, drv_set in ((l0_nodes, drv_0), (l1_nodes, drv_1)):
                for idx in drv_set:
                    silenced_dots.append(node_grp[idx])
                    p = node_grp[idx].get_center()
                    x_marks.add(
                        VGroup(
                            Line(p + [-0.18, -0.18, 0], p + [0.18, 0.18, 0], color=RED_3B, stroke_width=4.4),
                            Line(p + [-0.18, 0.18, 0], p + [0.18, -0.18, 0], color=RED_3B, stroke_width=4.4),
                        )
                    )
            step2_pill = _make_pill_badge(
                "2 · Silence drivers (mean-ablate)",
                RED_3B,
                font_size=15,
            ).move_to([3.35, 2.08, 0.0])

            self.play(
                *[d.animate.set_opacity(0.40) for d in silenced_dots],
                Create(x_marks),
                FadeIn(step2_pill, shift=DOWN * 0.08),
                run_time=2.4,
            )
            self.wait(2.8)

            # Step 3: Forward propagation -> F_own on A, F_cross spillover on B
            fwd_a = Arrow(
                target_stream.get_right() + UP * 0.94,
                targ_a.get_left(),
                buff=0.08,
                color=BLUE_3B,
                stroke_width=3.8,
            )
            fwd_b = Arrow(
                target_stream.get_right() + DOWN * 0.94,
                targ_b.get_left(),
                buff=0.08,
                color=RED_3B,
                stroke_width=3.8,
            )
            ring_b = Circle(radius=0.52, color=RED_3B, stroke_width=3.0).move_to(targ_b.get_center())

            a_card_bg = RoundedRectangle(
                width=2.90,
                height=0.92,
                corner_radius=0.10,
                fill_color=DARK_CARD,
                fill_opacity=0.94,
                stroke_color=BLUE_3B,
                stroke_width=1.4,
            ).move_to([4.55, 0.94, 0.0])
            a_t1 = ui_text("Intended drop", size=16, color=BLUE_3B, weight=BOLD).move_to(
                a_card_bg.get_center() + UP * 0.20
            )
            a_t2 = math_text("<i>F</i><sub>own</sub>  (on Target A)", size=16, color=WHITE).move_to(
                a_card_bg.get_center() + DOWN * 0.19
            )
            a_card = VGroup(a_card_bg, a_t1, a_t2)

            b_card_bg = RoundedRectangle(
                width=2.90,
                height=0.92,
                corner_radius=0.10,
                fill_color=DARK_CARD,
                fill_opacity=0.94,
                stroke_color=RED_3B,
                stroke_width=1.4,
            ).move_to([4.55, -1.08, 0.0])
            b_t1 = ui_text("Unintended spillover", size=16, color=RED_3B, weight=BOLD).move_to(
                b_card_bg.get_center() + UP * 0.20
            )
            b_t2 = math_text("<i>F</i><sub>cross</sub>  (leaks into B)", size=16, color=WHITE).move_to(
                b_card_bg.get_center() + DOWN * 0.19
            )
            b_card = VGroup(b_card_bg, b_t1, b_t2)

            self.play(Create(fwd_a), FadeIn(a_card, shift=RIGHT * 0.12), run_time=2.2)
            self.play(Create(fwd_b), Create(ring_b), FadeIn(b_card, shift=RIGHT * 0.12), run_time=2.2)
            self.wait(1.0)

            # Step 4: Bottom cards — Matched Green Random Control (left) & Spillover Ratio Formula (right)
            ctrl_bg = RoundedRectangle(
                width=6.05,
                height=0.72,
                corner_radius=0.10,
                fill_color="#0D1E19",
                fill_opacity=0.95,
                stroke_color=GREEN_3B,
                stroke_width=1.5,
            ).move_to([-2.95, -2.32, 0.0])
            ctrl_txt = math_text(
                f"{cspan('● Matched Random Control:', GREEN_3B)}  ±10% activation energy &amp; write norm",
                size=16,
                color=WHITE,
            ).move_to(ctrl_bg)
            fit_width(ctrl_txt, ctrl_bg.width - 0.34)
            ctrl_card = VGroup(ctrl_bg, ctrl_txt)

            ctl_rings = VGroup(
                *[
                    Circle(radius=0.22, color=GREEN_3B, stroke_width=1.8, stroke_opacity=0.85).move_to(
                        node_grp[idx].get_center()
                    )
                    for node_grp, ctl_set in ((l0_nodes, ctl_0), (l1_nodes, ctl_1))
                    for idx in ctl_set
                ]
            )

            ratio_bg = RoundedRectangle(
                width=5.35,
                height=0.72,
                corner_radius=0.10,
                fill_color="#18121B",
                fill_opacity=0.96,
                stroke_color=GOLD_3B,
                stroke_width=1.6,
            ).move_to([3.32, -2.32, 0.0])
            ratio_txt = math_text(
                f"Spillover Ratio:   {rspan('<i>S</i><sub>off</sub>', GOLD_3B)} = "
                f"{rspan('<i>F</i><sub>cross</sub>', RED_3B)} / {rspan('<i>F</i><sub>own</sub>', BLUE_3B)}",
                size=19,
                color=WHITE,
            ).move_to(ratio_bg)
            fit_width(ratio_txt, ratio_bg.width - 0.34)
            ratio_card = VGroup(ratio_bg, ratio_txt)

            self.play(
                FadeIn(ratio_card, shift=UP * 0.10),
                FadeIn(ctrl_card, shift=UP * 0.10),
                Create(ctl_rings),
                run_time=2.5,
            )

        self.clear_stage(run_time=0.55)

        # ==================================================================
        # BEAT 3: Static Privilege Decouples from Causal Isolation (14 Models)
        # ==================================================================
        with self.narrate("ep05_b3_decoupling", breath=1.0):
            def y_map(soff: float) -> float:
                return math.log10(1.0 + soff / 0.008) * 2.5

            ax = Axes(
                x_range=[-1.5, 9.2, 2],
                y_range=[0.0, 3.25, 1.0],
                x_length=7.45,
                y_length=4.25,
                axis_config={"stroke_color": HAIRLINE, "stroke_width": 1.8, "include_tip": False},
            ).move_to(LEFT * 1.48 + UP * 0.08)

            y_ticks_vals = (0.0, 0.005, 0.015, 0.04, 0.11)
            h_grid = VGroup(
                *[
                    Line(
                        ax.c2p(-1.5, y_map(sv)),
                        ax.c2p(9.2, y_map(sv)),
                        stroke_color=GRID_COLOR,
                        stroke_width=1.0,
                        stroke_opacity=0.65,
                    )
                    for sv in y_ticks_vals[1:]
                ]
            )

            x_ticks = VGroup(
                *[
                    ui_text(str(xv), size=14, color=MUTED_3B).next_to(ax.c2p(xv, 0), DOWN, buff=0.14)
                    for xv in (0, 2, 4, 6, 8)
                ]
            )
            y_ticks = VGroup(
                *[
                    ui_text(f"{sv * 100:.1f}%", size=14, color=MUTED_3B).next_to(
                        ax.c2p(-1.5, y_map(sv)), LEFT, buff=0.12
                    )
                    for sv in y_ticks_vals
                ]
            )
            x_lbl = math_text(
                "Static Basis Privilege   BPR<sub>bulk</sub>(0.90; 16)",
                size=18,
                color=MUTED_3B,
            ).next_to(ax.x_axis, DOWN, buff=0.44)
            y_lbl = math_text(
                "Causal Spillover  <i>S</i><sub>off</sub>  (lower = cleaner)",
                size=18,
                color=WHITE,
            ).next_to(ax.y_axis, UP, buff=0.22).align_to(ax.y_axis, LEFT).shift(LEFT * 0.10)

            naive_raw = ax.plot(
                lambda x: y_map(0.085 * math.exp(-0.34 * max(0.0, x))),
                x_range=[0.2, 8.6],
                color=MUTED_3B,
                stroke_width=2.3,
            )
            naive_curve = DashedVMobject(naive_raw, num_dashes=28)
            naive_lbl = ui_text("Naive expectation (higher BPR → less leak)", size=14, color=MUTED_3B).move_to(
                ax.c2p(5.85, y_map(0.072))
            )

            # Hand-verified zero-overlap label placements for all 6 featured models
            label_offsets: dict[str, tuple[np.ndarray, float]] = {
                "Q3-1.7B": (UP, 0.14),
                "Q3-32B": (LEFT, 0.14),
                "30B-A3B": (LEFT, 0.14),
                "G4-E4B": (UP + RIGHT * 0.4, 0.12),
                "G4-26B D": (RIGHT, 0.14),
                "G4-26B M": (UP + RIGHT * 0.5, 0.12),
            }

            pts = VGroup()
            lbls = VGroup()
            for nm, bpr, soff, col in SCATTER_DATA:
                pt = ax.c2p(bpr, y_map(soff))
                is_featured = nm in label_offsets
                dot = Dot(pt, color=col, radius=0.105 if is_featured else 0.088)
                ring = Circle(
                    radius=0.16 if is_featured else 0.13,
                    stroke_color=col,
                    stroke_width=1.4,
                    stroke_opacity=0.45 if is_featured else 0.25,
                    fill_opacity=0.0,
                ).move_to(pt)
                pts.add(VGroup(ring, dot))
                if is_featured:
                    direction, bff = label_offsets[nm]
                    lbls.add(ui_text(nm, size=14, color=col, weight=BOLD).next_to(pt, direction, buff=bff))

            # Right Panel: Spearman Coupling Card + Family Legend Card
            rho_box = RoundedRectangle(
                width=3.40,
                height=2.45,
                corner_radius=0.13,
                fill_color=DARK_CARD,
                fill_opacity=0.96,
                stroke_color=RED_3B,
                stroke_width=1.7,
            ).move_to([4.35, 1.00, 0.0])
            r_hdr = ui_text("Rank Correlation", size=19, color=WHITE, weight=BOLD).move_to(
                rho_box.get_top() + DOWN * 0.34
            )
            r_sub = ui_text("Spearman ρ (1 = lockstep, 0 = none)", size=13, color=MUTED_3B).next_to(
                r_hdr, DOWN, buff=0.06
            )
            fit_width(r_sub, rho_box.width - 0.32)
            r_rows = VGroup(
                math_text("Qwen3 (7):        ρ = −0.11", size=16, color=WHITE),
                math_text("11 Validated:   ρ = +0.30", size=16, color=WHITE),
                math_text("All 14 Models: ρ = +0.37", size=16, color=WHITE),
            ).arrange(DOWN, buff=0.12, aligned_edge=LEFT).move_to(rho_box.get_center() + DOWN * 0.05)

            verdict_bg = RoundedRectangle(
                width=2.92,
                height=0.42,
                corner_radius=0.08,
                fill_color="#2A1216",
                fill_opacity=0.95,
                stroke_color=RED_3B,
                stroke_width=1.3,
            ).move_to(rho_box.get_bottom() + UP * 0.35)
            verdict_txt = ui_text("NO COUPLING", size=16, color=RED_3B, weight=BOLD).move_to(verdict_bg)
            rho_card = VGroup(rho_box, r_hdr, r_sub, r_rows, verdict_bg, verdict_txt)

            leg_box = RoundedRectangle(
                width=3.40,
                height=1.72,
                corner_radius=0.12,
                fill_color=DARK_CARD,
                fill_opacity=0.92,
                stroke_color=HAIRLINE,
                stroke_width=1.3,
            ).move_to([4.35, -1.32, 0.0])
            leg_entries = [
                (BLUE_3B, "Qwen3 Dense (7)"),
                (GOLD_3B, "MoE: 30B-A3B & OLMoE"),
                (GREEN_3B, "Gemma-4 Dense (3)"),
                (PURPLE_3B, "Gemma-4-26B (D / M)"),
            ]
            leg_rows = VGroup()
            for col, text_str in leg_entries:
                d_ico = Dot(ORIGIN, color=col, radius=0.075)
                if "D / M" in text_str:
                    d_ico = VGroup(
                        Dot(LEFT * 0.09, color=RED_3B, radius=0.068),
                        Dot(RIGHT * 0.09, color=PURPLE_3B, radius=0.068),
                    )
                t_ico = ui_text(text_str, size=14, color=MUTED_3B)
                leg_rows.add(VGroup(d_ico, t_ico).arrange(RIGHT, buff=0.14))
            leg_rows.arrange(DOWN, buff=0.14, aligned_edge=LEFT).move_to(leg_box.get_center())
            leg_card = VGroup(leg_box, leg_rows)

            # Choreography paced to ~23s speech
            self.play(
                Create(ax),
                FadeIn(h_grid),
                FadeIn(x_ticks),
                FadeIn(y_ticks),
                FadeIn(x_lbl),
                FadeIn(y_lbl),
                run_time=2.2,
            )
            self.play(Create(naive_curve), FadeIn(naive_lbl, shift=UP * 0.06), run_time=2.4)
            self.wait(1.6)
            self.play(
                LaggedStart(*[FadeIn(p, scale=1.35) for p in pts], lag_ratio=0.10),
                FadeIn(lbls),
                FadeIn(leg_card, shift=UP * 0.08),
                run_time=4.2,
            )
            self.wait(1.4)
            self.play(FadeIn(rho_card, shift=LEFT * 0.14), run_time=1.8)
            self.play(
                ShowPassingFlash(
                    verdict_bg.copy().set_fill(opacity=0).set_stroke(RED_3B, width=3.5),
                    time_width=0.6,
                ),
                run_time=1.4,
            )

        self.clear_stage(run_time=0.55)

        # ==================================================================
        # BEAT 4: Factor 1 — Residual Width d_model & 1/sqrt(d) Orthogonality
        # ==================================================================
        with self.narrate("ep05_b4_factor1_width", breath=1.0):
            d_t = ValueTracker(2048.0)
            self.add(d_t)

            # Top-Left: Widening Residual Highway (x in [-6.0, -0.35], tube strictly within y in [0.16, 1.94])
            left_cx = -3.18
            highway_cy = 1.05

            f1_hdr = ui_text("Factor 1 · Residual Stream Width", size=20, color=WHITE, weight=BOLD).move_to(
                [left_cx, 2.70, 0.0]
            )

            def _prog() -> float:
                return (d_t.get_value() - 2048.0) / 3072.0

            def _state_col() -> str:
                v = d_t.get_value()
                return GREEN_3B if v > 3800 else (GOLD_3B if v > 2900 else RED_3B)

            def _tube_h() -> float:
                return 0.62 + 1.12 * _prog()

            d_readout = always_redraw(
                lambda: math_text(
                    f"<i>d</i><sub>model</sub> = {int(round(d_t.get_value())):,}   ·   "
                    f"overlap ~ 1/√<i>d</i> = {1.0 / math.sqrt(d_t.get_value()):.4f}",
                    size=19,
                    color=_state_col(),
                ).move_to([left_cx, 2.26, 0.0])
            )

            tube = always_redraw(
                lambda: RoundedRectangle(
                    width=5.35,
                    height=_tube_h(),
                    corner_radius=0.12,
                    fill_color=DARK_CARD,
                    fill_opacity=0.95,
                    stroke_color=_state_col(),
                    stroke_width=2.4,
                ).move_to([left_cx, highway_cy, 0.0])
            )

            # Lanes strictly contained within +-0.37 * tube_h (never poking out of tube!)
            lanes = always_redraw(
                lambda: VGroup(
                    *[
                        Line(
                            [left_cx - 2.42, highway_cy + ((k - 2.5) / 2.5) * (0.37 * _tube_h()), 0.0],
                            [left_cx + 2.42, highway_cy + ((k - 2.5) / 2.5) * (0.37 * _tube_h()), 0.0],
                            stroke_color=BLUE_3B if k in (0, 1) else (PURPLE_3B if k in (4, 5) else DIM_3B),
                            stroke_width=2.5 if k in (0, 1, 4, 5) else 1.2,
                            stroke_opacity=0.92 if k in (0, 1, 4, 5) else 0.40,
                        )
                        for k in range(6)
                    ]
                )
            )
            highway_sub = always_redraw(
                lambda: ui_text(
                    "Cramped lanes → circuits collide"
                    if d_t.get_value() < 3200
                    else "Spacious lanes → near-orthogonal",
                    size=15,
                    color=_state_col(),
                    weight=BOLD,
                ).move_to([left_cx, -0.18, 0.0])
            )

            # Top-Right: Live High-Dimensional Orthogonality Cone (x in [0.75, 5.95])
            cone_c = np.array([3.35, 1.12, 0.0])
            cone_r = 1.02
            geo_hdr = ui_text("High-Dimensional Orthogonality", size=20, color=WHITE, weight=BOLD).move_to(
                [cone_c[0], 2.70, 0.0]
            )
            ring_cone = Circle(radius=cone_r, color=HAIRLINE, stroke_width=1.7).move_to(cone_c)
            ref_90 = DashedLine(
                cone_c,
                cone_c + UP * (cone_r + 0.08),
                color=MUTED_3B,
                stroke_width=1.4,
                dash_length=0.08,
            )
            sq_90 = VGroup(
                Line(cone_c + UP * 0.16, cone_c + UP * 0.16 + RIGHT * 0.16, color=MUTED_3B, stroke_width=1.3),
                Line(cone_c + RIGHT * 0.16, cone_c + UP * 0.16 + RIGHT * 0.16, color=MUTED_3B, stroke_width=1.3),
            )
            w_a_vec = Arrow(cone_c, cone_c + RIGHT * cone_r, buff=0, color=BLUE_3B, stroke_width=3.6)
            w_a_lbl = math_text("<b>w</b><sub>A</sub>", size=17, color=BLUE_3B).next_to(
                cone_c + RIGHT * cone_r, RIGHT, buff=0.10
            )
            # Place 90° clearly to the top-left of the vertical axis so it never collides with r_B!
            deg_lbl = ui_text("90°", size=14, color=MUTED_3B).move_to(
                cone_c + UP * (cone_r + 0.18) + LEFT * 0.28
            )

            def _half_angle() -> float:
                return 0.54 - 0.28 * _prog()

            cone_wedge = always_redraw(
                lambda: Polygon(
                    cone_c,
                    cone_c + cone_r * np.array([math.sin(-_half_angle()), math.cos(-_half_angle()), 0.0]),
                    cone_c + cone_r * np.array([0.0, 1.0, 0.0]),
                    cone_c + cone_r * np.array([math.sin(_half_angle()), math.cos(_half_angle()), 0.0]),
                    fill_color=_state_col(),
                    fill_opacity=0.32,
                    stroke_color=_state_col(),
                    stroke_width=1.3,
                    stroke_opacity=0.70,
                )
            )
            r_b_vec = always_redraw(
                lambda: Arrow(
                    cone_c,
                    cone_c + cone_r * np.array([math.sin(_half_angle() * 0.82), math.cos(_half_angle() * 0.82), 0.0]),
                    buff=0,
                    color=PURPLE_3B,
                    stroke_width=3.6,
                )
            )
            r_b_lbl = always_redraw(
                lambda: math_text("<b>r</b><sub>B</sub>", size=17, color=PURPLE_3B).move_to(
                    cone_c
                    + (cone_r + 0.22)
                    * np.array([math.sin(_half_angle() * 0.90), math.cos(_half_angle() * 0.90), 0.0])
                    + RIGHT * 0.14
                )
            )
            cone_cap = math_text(
                "Random directions concentrate near 90° as  1 / √<i>d</i>",
                size=15,
                color=MUTED_3B,
            ).move_to([cone_c[0], -0.18, 0.0])

            # Bottom 3-Model Proof Cards (y in [-2.56, -0.64])
            card_specs = [
                (
                    "Qwen3-1.7B",
                    "Dense  ·  d = 2,048",
                    "<i>S</i><sub>off</sub> = 1.68%",
                    "Narrow stream baseline",
                    "Prune loss: 33.4%",
                    RED_3B,
                ),
                (
                    "Qwen3-30B-A3B",
                    "MoE  ·  d = 2,048",
                    "<i>S</i><sub>off</sub> = 0.56%",
                    "2.5× MORE spillover than 32B!",
                    "Prune loss: 8.3% (3.5× lower)",
                    GOLD_3B,
                ),
                (
                    "Qwen3-32B",
                    "Dense  ·  d = 5,120",
                    "<i>S</i><sub>off</sub> = 0.23%",
                    "7.5× cleaner than 1.7B!",
                    "Prune loss: 29.1%",
                    GREEN_3B,
                ),
            ]
            cards = VGroup()
            for nm, arch, soff_m, note, prune, col in card_specs:
                bg = RoundedRectangle(
                    width=3.88,
                    height=1.92,
                    corner_radius=0.13,
                    fill_color=DARK_CARD,
                    fill_opacity=0.96,
                    stroke_color=col,
                    stroke_width=1.7,
                )
                t_nm = ui_text(nm, size=20, color=col, weight=BOLD).move_to(bg.get_top() + DOWN * 0.30)
                t_arch = ui_text(arch, size=14, color=MUTED_3B).next_to(t_nm, DOWN, buff=0.07)
                t_soff = math_text(soff_m, size=22, color=col).next_to(t_arch, DOWN, buff=0.14)
                t_note = ui_text(note, size=14, color=WHITE, weight=BOLD).next_to(t_soff, DOWN, buff=0.08)
                t_pr = ui_text(prune, size=13, color=MUTED_3B).next_to(t_note, DOWN, buff=0.08)
                fit_width(t_note, bg.width - 0.30)
                fit_width(t_pr, bg.width - 0.30)
                cards.add(VGroup(bg, t_nm, t_arch, t_soff, t_note, t_pr))
            cards.arrange(RIGHT, buff=0.28).move_to([0.0, -1.60, 0.0])

            # Choreography paced across ~37s speech
            self.play(
                FadeIn(f1_hdr),
                FadeIn(geo_hdr),
                FadeIn(ring_cone),
                Create(ref_90),
                Create(sq_90),
                Create(w_a_vec),
                FadeIn(w_a_lbl),
                FadeIn(deg_lbl),
                FadeIn(cone_cap),
                run_time=2.2,
            )
            self.add(tube, lanes, d_readout, highway_sub, cone_wedge, r_b_vec, r_b_lbl)
            self.wait(6.8)  # Hold cleanly at d=2,048 during cramped low-dim room intuition
            self.play(d_t.animate.set_value(5120.0), run_time=5.4, rate_func=smooth)
            self.wait(2.2)
            self.play(FadeIn(cards[0], shift=UP * 0.14), run_time=1.4)
            self.play(FadeIn(cards[2], shift=UP * 0.14), run_time=1.5)
            self.wait(2.4)
            self.play(FadeIn(cards[1], shift=UP * 0.14), run_time=1.6)
            self.play(
                ShowPassingFlash(cards[1][0].copy().set_fill(opacity=0).set_stroke(GOLD_3B, width=3.8), time_width=0.6),
                ShowPassingFlash(cards[2][0].copy().set_fill(opacity=0).set_stroke(GREEN_3B, width=3.8), time_width=0.6),
                run_time=1.6,
            )

        self.clear_stage(run_time=0.55)

        # ==================================================================
        # BEAT 5: Factor 2 — Conditional Routing at Fixed Width (Gemma-4-26B)
        # ==================================================================
        with self.narrate("ep05_b5_factor2_routing", breath=1.0):
            top_title = ui_text(
                "Factor 2 · Conditional Routing Inside Gemma-4-26B-A4B",
                size=24,
                color=WHITE,
                weight=BOLD,
            ).move_to([0.0, 2.66, 0.0])
            fixed_pill = _make_pill_badge(
                "Fixed Residual Width  d = 2,816  (Natural Experiment)",
                PURPLE_3B,
                font_size=15,
            ).next_to(top_title, DOWN, buff=0.14)

            # Left Half: Parallel Branch Architecture Diagram
            diag_bg = RoundedRectangle(
                width=5.65,
                height=3.85,
                corner_radius=0.14,
                fill_color="#0D1320",
                fill_opacity=0.88,
                stroke_color=HAIRLINE,
                stroke_width=1.4,
            ).move_to([-3.18, -0.28, 0.0])
            diag_lbl = ui_text(
                "Every Transformer Layer Runs Both in Parallel",
                size=15,
                color=MUTED_3B,
                weight=BOLD,
            ).move_to(diag_bg.get_top() + DOWN * 0.30)

            in_pill = RoundedRectangle(
                width=1.02,
                height=1.10,
                corner_radius=0.10,
                fill_color=DARK_CARD,
                fill_opacity=0.96,
                stroke_color=PURPLE_3B,
                stroke_width=1.8,
            ).move_to([-5.34, -0.40, 0.0])
            in_txt = math_text("<b>x</b>\n<i>d</i>=2816", size=14, color=PURPLE_3B).move_to(in_pill)
            in_grp = VGroup(in_pill, in_txt)

            dense_box = RoundedRectangle(
                width=2.82,
                height=1.24,
                corner_radius=0.12,
                fill_color="#231217",
                fill_opacity=0.95,
                stroke_color=RED_3B,
                stroke_width=1.9,
            ).move_to([-2.74, 0.48, 0.0])
            dense_t1 = ui_text("Parallel Dense Branch", size=16, color=RED_3B, weight=BOLD).move_to(
                dense_box.get_top() + DOWN * 0.28
            )
            dense_bars = VGroup(
                *[
                    Rectangle(
                        width=0.22,
                        height=0.24,
                        fill_color=RED_3B,
                        fill_opacity=0.85,
                        stroke_width=0,
                    )
                    for _ in range(7)
                ]
            ).arrange(RIGHT, buff=0.09).move_to(dense_box.get_center() + DOWN * 0.08)
            dense_t2 = ui_text("Always on · shared traffic", size=13, color=MUTED_3B).move_to(
                dense_box.get_bottom() + UP * 0.20
            )
            dense_branch = VGroup(dense_box, dense_t1, dense_bars, dense_t2)

            moe_box = RoundedRectangle(
                width=2.82,
                height=1.24,
                corner_radius=0.12,
                fill_color="#10221C",
                fill_opacity=0.95,
                stroke_color=GREEN_3B,
                stroke_width=1.9,
            ).move_to([-2.74, -1.26, 0.0])
            moe_t1 = ui_text("Parallel MoE Branch", size=16, color=GREEN_3B, weight=BOLD).move_to(
                moe_box.get_top() + DOWN * 0.28
            )
            moe_slots = VGroup(
                *[
                    Rectangle(
                        width=0.22,
                        height=0.24,
                        fill_color=GREEN_3B if i in (2, 5) else DIM_3B,
                        fill_opacity=0.95 if i in (2, 5) else 0.25,
                        stroke_color=GREEN_3B if i in (2, 5) else HAIRLINE,
                        stroke_width=1.0,
                    )
                    for i in range(7)
                ]
            ).arrange(RIGHT, buff=0.09).move_to(moe_box.get_center() + DOWN * 0.08)
            moe_t2 = ui_text("Router picks sparse experts", size=13, color=MUTED_3B).move_to(
                moe_box.get_bottom() + UP * 0.20
            )
            moe_branch = VGroup(moe_box, moe_t1, moe_slots, moe_t2)

            out_circ = Circle(
                radius=0.26,
                fill_color=DARK_CARD,
                fill_opacity=0.96,
                stroke_color=GOLD_3B,
                stroke_width=1.9,
            ).move_to([-0.76, -0.40, 0.0])
            out_plus = ui_text("+", size=22, color=GOLD_3B, weight=BOLD).move_to(out_circ)
            out_grp = VGroup(out_circ, out_plus)

            arr_in_d = Arrow(in_pill.get_right(), dense_box.get_left(), buff=0.06, color=RED_3B, stroke_width=2.6)
            arr_in_m = Arrow(in_pill.get_right(), moe_box.get_left(), buff=0.06, color=GREEN_3B, stroke_width=2.6)
            arr_d_out = Arrow(
                dense_box.get_right(), out_circ.get_left() + UP * 0.08, buff=0.06, color=RED_3B, stroke_width=2.6
            )
            arr_m_out = Arrow(
                moe_box.get_right(), out_circ.get_left() + DOWN * 0.08, buff=0.06, color=GREEN_3B, stroke_width=2.6
            )

            # Right Half: Side-by-Side Spillover Bar Chart
            ax_cmp = Axes(
                x_range=[0, 3, 1],
                y_range=[0, 13.5, 3],
                x_length=4.65,
                y_length=3.35,
                axis_config={"stroke_color": HAIRLINE, "stroke_width": 1.8, "include_tip": False},
            ).move_to([3.35, -0.35, 0.0])

            bar_grid = VGroup(
                *[
                    Line(
                        ax_cmp.c2p(0, yv),
                        ax_cmp.c2p(3, yv),
                        stroke_color=GRID_COLOR,
                        stroke_width=1.0,
                        stroke_opacity=0.65,
                    )
                    for yv in (3, 6, 9, 12)
                ]
            )
            bar_yticks = VGroup(
                *[
                    ui_text(f"{yv}%", size=14, color=MUTED_3B).next_to(ax_cmp.c2p(0, yv), LEFT, buff=0.12)
                    for yv in (0, 3, 6, 9, 12)
                ]
            )
            bar_ylbl = math_text("Spillover  <i>S</i><sub>off</sub>", size=17, color=WHITE).next_to(
                ax_cmp.y_axis, UP, buff=0.18
            ).align_to(ax_cmp.y_axis, LEFT)

            h_dense = ax_cmp.c2p(0, 11.20)[1] - ax_cmp.c2p(0, 0)[1]
            h_moe = ax_cmp.c2p(0, 3.91)[1] - ax_cmp.c2p(0, 0)[1]

            b_dense = RoundedRectangle(
                width=1.08,
                height=h_dense,
                corner_radius=0.08,
                fill_color=RED_3B,
                fill_opacity=0.90,
                stroke_color=RED_3B,
                stroke_width=1.2,
            ).move_to([ax_cmp.c2p(0.90, 0)[0], ax_cmp.c2p(0, 0)[1] + h_dense / 2.0, 0.0])

            b_moe = RoundedRectangle(
                width=1.08,
                height=h_moe,
                corner_radius=0.08,
                fill_color=GREEN_3B,
                fill_opacity=0.92,
                stroke_color=GREEN_3B,
                stroke_width=1.2,
            ).move_to([ax_cmp.c2p(2.15, 0)[0], ax_cmp.c2p(0, 0)[1] + h_moe / 2.0, 0.0])

            val_dense = ui_text("11.20%", size=20, color=RED_3B, weight=BOLD).next_to(b_dense, UP, buff=0.12)
            val_moe = ui_text("3.91%", size=20, color=GREEN_3B, weight=BOLD).next_to(b_moe, UP, buff=0.12)

            x_lbl_d = ui_text("Parallel\nDense", size=15, color=RED_3B, weight=BOLD).next_to(
                ax_cmp.c2p(0.90, 0), DOWN, buff=0.16
            )
            x_lbl_m = ui_text("Parallel\nMoE", size=15, color=GREEN_3B, weight=BOLD).next_to(
                ax_cmp.c2p(2.15, 0), DOWN, buff=0.16
            )

            drop_arrow = Arrow(
                [b_dense.get_right()[0] + 0.08, b_dense.get_top()[1] - 0.10, 0.0],
                [b_moe.get_center()[0], val_moe.get_top()[1] + 0.14, 0.0],
                buff=0.08,
                color=GREEN_3B,
                stroke_width=2.8,
            )
            clean_pill = _make_pill_badge("2.86× cleaner!", GREEN_3B, font_size=16, fill="#0F261F").move_to(
                [ax_cmp.c2p(2.22, 9.6)[0], ax_cmp.c2p(0, 9.6)[1], 0.0]
            )

            # Choreography paced across ~25s speech
            self.play(FadeIn(top_title, shift=UP * 0.10), FadeIn(fixed_pill, shift=UP * 0.08), run_time=1.8)
            self.play(
                FadeIn(diag_bg),
                FadeIn(diag_lbl),
                FadeIn(in_grp),
                FadeIn(out_grp),
                Create(arr_in_d),
                Create(arr_in_m),
                FadeIn(dense_branch, shift=RIGHT * 0.10),
                FadeIn(moe_branch, shift=RIGHT * 0.10),
                Create(arr_d_out),
                Create(arr_m_out),
                run_time=3.6,
            )
            self.wait(1.8)
            self.play(
                Create(ax_cmp),
                FadeIn(bar_grid),
                FadeIn(bar_yticks),
                FadeIn(bar_ylbl),
                FadeIn(x_lbl_d),
                FadeIn(x_lbl_m),
                run_time=1.8,
            )
            self.play(FadeIn(b_dense, shift=UP * 0.35), FadeIn(val_dense), run_time=2.2)
            self.play(FadeIn(b_moe, shift=UP * 0.35), FadeIn(val_moe), run_time=2.2)
            self.play(Create(drop_arrow), FadeIn(clean_pill, scale=0.92), run_time=1.6)
            self.play(
                ShowPassingFlash(
                    clean_pill[0].copy().set_fill(opacity=0).set_stroke(GREEN_3B, width=3.6),
                    time_width=0.6,
                ),
                run_time=1.4,
            )

        self.clear_stage(run_time=0.55)

        # ==================================================================
        # BEAT 6: Grand Synthesis — 4-Law Series Finale (Spacious 2x2 Grid)
        # ==================================================================
        with self.narrate("ep05_b6_grand_synthesis", breath=1.8):
            synth_hdr = math_text(
                f"{cspan('SCALEREGIME', GOLD_3B)}   ·   Four Laws of How Scale Organizes Computation",
                size=26,
                color=WHITE,
            ).move_to([0.0, 2.60, 0.0])
            fit_width(synth_hdr, 11.8)

            laws = [
                (
                    "01",
                    "Privileged Axes",
                    "EP 01 & 04",
                    "Native neuron axes carry real structure,\nnot arbitrary random rotations.",
                    "BPR<sub>bulk</sub> &gt; 1.5× on 14/15 models   ·   12/12 linear probes",
                    BLUE_3B,
                ),
                (
                    "02",
                    "Coarse MoE Routing",
                    "EP 02",
                    "MoEs win sparsity via router skew across\nexperts, while experts stay dense inside.",
                    "BPR<sub>inter</sub>: 1.0 → 4.09×   ·   intra-expert ≈ dense",
                    GOLD_3B,
                ),
                (
                    "03",
                    "Deep Subspace Flip",
                    "EP 03",
                    "At 60+ layers, dense writes collapse into\nlow-rank subspaces; MoEs stay wide.",
                    "Dense SVD wins: 0.11× / −0.29×   ·   MoEs: 1.77–3.52×",
                    GREEN_3B,
                ),
                (
                    "04",
                    "Width × Routing Law",
                    "EP 05",
                    "Causal isolation comes from stream width\nand routing — not static firing sparsity.",
                    "Width 1/√<i>d</i> (7.5×)   ×   Conditional routing (2.86×)",
                    PURPLE_3B,
                ),
            ]

            card_w, card_h = 5.78, 2.08
            law_cards = VGroup()
            for num, title, ep_ref, body, metric, col in laws:
                bg = RoundedRectangle(
                    width=card_w,
                    height=card_h,
                    corner_radius=0.14,
                    fill_color=DARK_CARD,
                    fill_opacity=0.96,
                    stroke_color=col,
                    stroke_width=1.8,
                )
                accent = RoundedRectangle(
                    width=0.10,
                    height=card_h - 0.34,
                    corner_radius=0.05,
                    fill_color=col,
                    fill_opacity=0.95,
                    stroke_width=0,
                ).move_to(bg.get_left() + RIGHT * 0.22)

                num_pill = RoundedRectangle(
                    width=0.52,
                    height=0.34,
                    corner_radius=0.08,
                    fill_color=col,
                    fill_opacity=0.20,
                    stroke_color=col,
                    stroke_width=1.2,
                )
                num_txt = ui_text(num, size=15, color=col, weight=BOLD).move_to(num_pill)
                num_badge = VGroup(num_pill, num_txt).move_to(
                    bg.get_top() + DOWN * 0.38 + LEFT * (card_w / 2.0 - 0.68)
                )

                t_title = ui_text(title, size=21, color=col, weight=BOLD).next_to(num_badge, RIGHT, buff=0.18)
                t_ep = ui_text(ep_ref, size=13, color=MUTED_3B, weight=BOLD).move_to(
                    bg.get_top() + DOWN * 0.38 + RIGHT * (card_w / 2.0 - 0.62)
                )

                t_body = ui_text(body, size=15, color=WHITE).next_to(num_badge, DOWN, buff=0.20).align_to(
                    num_badge, LEFT
                )
                fit_width(t_body, card_w - 0.80)

                metric_bg = RoundedRectangle(
                    width=card_w - 0.68,
                    height=0.44,
                    corner_radius=0.08,
                    fill_color="#0A101D",
                    fill_opacity=0.95,
                    stroke_color=HAIRLINE,
                    stroke_width=1.1,
                ).move_to(bg.get_bottom() + UP * 0.35 + RIGHT * 0.10)
                t_metric = math_text(metric, size=15, color=col).move_to(metric_bg)
                fit_width(t_metric, metric_bg.width - 0.24)

                law_cards.add(VGroup(bg, accent, num_badge, t_title, t_ep, t_body, metric_bg, t_metric))

            row_top = VGroup(law_cards[0], law_cards[1]).arrange(RIGHT, buff=0.40)
            row_bot = VGroup(law_cards[2], law_cards[3]).arrange(RIGHT, buff=0.40)
            VGroup(row_top, row_bot).arrange(DOWN, buff=0.32).move_to([0.0, -0.14, 0.0])

            # Pace card reveals across the ~26s finale narration
            self.play(FadeIn(synth_hdr, shift=UP * 0.10), run_time=1.4)
            self.wait(1.0)
            for idx, card in enumerate(law_cards):
                self.play(FadeIn(card, shift=UP * 0.16), run_time=1.5)
                if idx < 3:
                    self.wait(3.2)
            self.wait(1.2)
            # Clean perimeter glow sweep (stroke-only copies — NEVER alters card background z-order!)
            glow_strokes = [
                c[0].copy().set_fill(opacity=0.0).set_stroke(GOLD_3B, width=3.8)
                for c in law_cards
            ]
            self.play(
                LaggedStart(
                    *[ShowPassingFlash(gs, time_width=0.55) for gs in glow_strokes],
                    lag_ratio=0.22,
                ),
                run_time=2.6,
            )


if __name__ == "__main__":
    meta = render_manim_episode(
        script_path=Path(__file__).resolve(),
        scene_name="Episode05",
        beats=BEATS,
        out_mp4=OUT_MP4,
        contact_png=OUT_CONTACT,
    )
    print(meta)
