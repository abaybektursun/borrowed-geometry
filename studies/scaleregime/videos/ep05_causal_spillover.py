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
    DashedLine,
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
    Write,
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
    HAIRLINE,
    MUTED_3B,
    PURPLE_3B,
    RED_3B,
    BeatSpec,
    ScaleregimeScene,
    cspan,
    fit_width,
    glow_mobject,
    math_text,
    render_manim_episode,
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
        id="b1_illusion",
        spoken=(
            "When ninety percent of neurons sit silent on a single token, circuits look cleanly separated. "
            "Yet every layer reads from and writes back into one shared residual stream of width d-model. "
            "Does static basis privilege guarantee causal modularity?"
        ),
        subtitle="Static firing sparsity (~10% active) ≠ causal modularity across a shared residual stream",
        breath=1.2,
    ),
    BeatSpec(
        id="b2_protocol",
        spoken=(
            "To test causal isolation, pick two unrelated target neurons A and B. Trace gradient times activation "
            "backward to A's top thirty-two upstream drivers, mean-ablate them, and compare the unintended drop "
            "in B against a random control matched within ten percent on both activation energy and write norm."
        ),
        subtitle="<i>S</i><sub>off</sub> = <i>F</i><sub>cross</sub> / max(<i>F</i><sub>own</sub>, 0.05)  vs.  ±10% energy &amp; write-norm matched random control",
        breath=1.3,
    ),
    BeatSpec(
        id="b3_decoupling",
        spoken=(
            "Across fourteen models in all three families, static basis privilege completely decouples from "
            "causal isolation. Spearman correlation stays flat between minus zero-point-one-one and plus "
            "zero-point-three-seven. High static privilege does not prevent circuits from leaking."
        ),
        subtitle="Static BPR<sub>bulk</sub> decouples from causal isolation (Spearman ρ = −0.11 to +0.37, null)",
        breath=1.3,
    ),
    BeatSpec(
        id="b4_width",
        spoken=(
            "What actually governs causal isolation? A two-factor geometric law. First, widening the residual "
            "stream d-model concentrates random directions toward orthogonality as one over root-d, cutting dense "
            "spillover seven-point-five-fold from one-point-six-eight to zero-point-two-three percent, so narrow "
            "thirty-B A-three-B leaks two-point-five times more than wide thirty-two-B."
        ),
        subtitle="Factor 1 — Residual width <i>d</i><sub>model</sub>: dense spillover drops 7.5× (1.68% → 0.23%)",
        breath=1.4,
    ),
    BeatSpec(
        id="b5_routing_synth",
        spoken=(
            "Second, at fixed residual width inside Gemma four twenty-six-B, parallel mixture-of-experts routing "
            "cuts spillover nearly three-fold, from eleven-point-two to three-point-nine-one percent. Taken together, "
            "native neuron axes, expert routing, deep subspace collapse, and stream geometry explain how scale "
            "organizes transformer computation."
        ),
        subtitle="Factor 2 — Conditional routing at fixed <i>d</i> = 2,816 cuts spillover 2.86× (11.20% → 3.91%)",
        breath=1.8,
    ),
]


class Episode05(ScaleregimeScene):
    ep_tag = EP_TAG
    ep_title = EP_TITLE
    beats = BEATS

    def construct(self) -> None:
        # ------------------------------------------------------------------
        # Beat 1: Sparsity Illusion vs Shared Residual Highway
        # ------------------------------------------------------------------
        with self.narrate("b1_illusion", breath=1.2):
            title = ui_text("Sparsity Is Not Modularity", size=44, color=WHITE, weight=BOLD).move_to(UP * 0.45)
            sub = ui_text("Series Ep. 05 · Residual Geometry & Causal Spillover", size=22, color=RED_3B).next_to(title, DOWN, buff=0.28)
            self.play(FadeIn(title, shift=UP * 0.12), FadeIn(sub, shift=UP * 0.08), run_time=0.9)
            self.wait(0.8)
            self.play(FadeOut(title), FadeOut(sub), run_time=0.6)

            # Left: sparse firing neuron grid
            dots = VGroup()
            active_a = {(1, 2), (2, 4), (4, 1), (5, 3)}
            active_b = {(2, 1), (4, 5), (5, 4)}
            for r in range(6):
                for c in range(6):
                    pos = LEFT * 4.5 + RIGHT * (c * 0.45) + UP * (1.3 - r * 0.48)
                    if (r, c) in active_a:
                        d = Dot(pos, color=BLUE_3B, radius=0.11)
                    elif (r, c) in active_b:
                        d = Dot(pos, color=PURPLE_3B, radius=0.11)
                    else:
                        d = Circle(radius=0.075, stroke_color=DIM_3B, stroke_width=1.3, fill_opacity=0.0).move_to(pos)
                    dots.add(d)
            l_lbl = ui_text("~10% Active Neurons", size=20, color=BLUE_3B, weight=BOLD).next_to(dots, UP, buff=0.28)

            # Center: Shared residual highway + RMSNorm
            stream = RoundedRectangle(width=1.45, height=3.8, corner_radius=0.12, fill_color=DARK_CARD, fill_opacity=0.95, stroke_color=GOLD_3B, stroke_width=2.2).move_to(ORIGIN + DOWN * 0.1)
            s_lbl = math_text(f"Shared Stream\n<i>x</i> ∈ ℝ<sup><i>d</i></sup>", size=20, color=GOLD_3B).next_to(stream, UP, buff=0.20)
            rmsnorm = RoundedRectangle(width=1.30, height=0.52, corner_radius=0.08, fill_color="#0D221D", fill_opacity=0.95, stroke_color=GREEN_3B, stroke_width=1.6).move_to(stream.get_center())
            rms_lbl = ui_text("RMSNorm", size=16, color=GREEN_3B, weight=BOLD).move_to(rmsnorm)

            # Right: Target A and B
            node_a = VGroup(Circle(radius=0.38, fill_color=BLUE_3B, fill_opacity=0.92, stroke_color=WHITE, stroke_width=1.5), ui_text("A", size=26, color="#0A0E17", weight=BOLD)).move_to(RIGHT * 3.8 + UP * 0.95)
            node_b = VGroup(Circle(radius=0.38, fill_color=PURPLE_3B, fill_opacity=0.92, stroke_color=WHITE, stroke_width=1.5), ui_text("B", size=26, color="#0A0E17", weight=BOLD)).move_to(RIGHT * 3.8 + DOWN * 1.15)
            lbl_a = ui_text("Target Circuit A", size=18, color=BLUE_3B, weight=BOLD).next_to(node_a, RIGHT, buff=0.22)
            lbl_b = ui_text("Unrelated Circuit B?", size=18, color=RED_3B, weight=BOLD).next_to(node_b, RIGHT, buff=0.22)

            arr_in = VGroup(
                Arrow(dots.get_right(), stream.get_left() + UP * 0.8, buff=0.12, color=BLUE_3B, stroke_width=3),
                Arrow(dots.get_right(), stream.get_left() + DOWN * 0.8, buff=0.12, color=PURPLE_3B, stroke_width=3),
            )
            arr_a = Arrow(stream.get_right() + UP * 0.9, node_a.get_left(), buff=0.12, color=BLUE_3B, stroke_width=3.5)
            arr_b = Arrow(stream.get_right() + DOWN * 0.9, node_b.get_left(), buff=0.12, color=RED_3B, stroke_width=3.5)

            self.play(FadeIn(l_lbl), LaggedStart(*[FadeIn(d) for d in dots], lag_ratio=0.015), run_time=1.8)
            self.play(Create(arr_in), FadeIn(stream), FadeIn(s_lbl), FadeIn(rmsnorm), FadeIn(rms_lbl), run_time=1.8)
            self.play(FadeIn(node_a), FadeIn(lbl_a), FadeIn(node_b), FadeIn(lbl_b), Create(arr_a), Create(arr_b), run_time=1.8)
            self.play(ShowPassingFlash(Line(stream.get_center() + UP * 0.9, node_b.get_left(), color=RED_3B, stroke_width=6), time_width=0.5), run_time=1.4)

        self.clear_stage()

        # ------------------------------------------------------------------
        # Beat 2: Measuring Off-Target Causal Spillover (grad x act + Matched Control)
        # ------------------------------------------------------------------
        with self.narrate("b2_protocol", breath=1.3):
            col_x = [-5.15, -2.75, -0.05, 2.75]
            col_titles = ["Layer 0", "Layers 1..ℓ−1", "Residual Stream", "Target Layer ℓ"]
            headers = VGroup(*[ui_text(t, size=18, color=MUTED_3B, weight=BOLD).move_to([cx, 2.55, 0]) for cx, t in zip(col_x, col_titles)])

            l0_y = [1.4, 0.5, -0.4, -1.3, -2.1]
            l1_y = [1.5, 0.7, -0.1, -0.9, -1.7, -2.3]
            drv_0, drv_1 = {0, 1}, {0, 1, 2}
            ctl_0, ctl_1 = {3}, {4, 5}

            l0_nodes = VGroup()
            for idx, yy in enumerate(l0_y):
                c = BLUE_3B if idx in drv_0 else (GREEN_3B if idx in ctl_0 else DIM_3B)
                l0_nodes.add(Dot([col_x[0], yy, 0], color=c, radius=0.14 if idx in drv_0 | ctl_0 else 0.08))

            l1_nodes = VGroup()
            for idx, yy in enumerate(l1_y):
                c = BLUE_3B if idx in drv_1 else (GREEN_3B if idx in ctl_1 else DIM_3B)
                l1_nodes.add(Dot([col_x[1], yy, 0], color=c, radius=0.15 if idx in drv_1 | ctl_1 else 0.08))

            res_bar = RoundedRectangle(width=0.95, height=3.8, corner_radius=0.10, fill_color=DARK_CARD, fill_opacity=0.95, stroke_color=GOLD_3B, stroke_width=2.0).move_to([col_x[2], -0.35, 0])
            res_txt = ui_text("RMS\nNorm", size=15, color=GREEN_3B, weight=BOLD).move_to(res_bar)

            targ_a = VGroup(Circle(radius=0.34, fill_color=BLUE_3B, fill_opacity=0.95, stroke_color=WHITE, stroke_width=1.4), ui_text("A", size=24, color="#0A0E17", weight=BOLD)).move_to([col_x[3], 1.15, 0])
            targ_b = VGroup(Circle(radius=0.34, fill_color=PURPLE_3B, fill_opacity=0.95, stroke_color=WHITE, stroke_width=1.4), ui_text("B", size=24, color="#0A0E17", weight=BOLD)).move_to([col_x[3], -1.35, 0])
            ring_b = Circle(radius=0.56, color=RED_3B, stroke_width=3.0).move_to(targ_b.get_center())
            lbl_ta = ui_text("F_own (drop)", size=16, color=BLUE_3B, weight=BOLD).next_to(targ_a, RIGHT, buff=0.28)
            lbl_tb = ui_text("F_cross (spillover)", size=16, color=RED_3B, weight=BOLD).next_to(ring_b, RIGHT, buff=0.16)

            # Backward grad x act traces from A -> L1 -> L0
            traces = VGroup()
            for i1 in drv_1:
                traces.add(DashedLine(targ_a.get_left(), l1_nodes[i1].get_center(), color=BLUE_3B, stroke_width=2.2))
            for i0 in drv_0:
                traces.add(DashedLine(l1_nodes[i0].get_center(), l0_nodes[i0].get_center(), color=BLUE_3B, stroke_width=2.0))
            trace_lbl = ui_text("grad × act → top-32 drivers", size=17, color=BLUE_3B, weight=BOLD).move_to([-0.2, 2.05, 0])

            # Red X ablation marks on L1 drivers
            x_marks = VGroup()
            for i1 in drv_1:
                p = l1_nodes[i1].get_center()
                x_marks.add(VGroup(Line(p + [-0.15, -0.15, 0], p + [0.15, 0.15, 0], color=RED_3B, stroke_width=3.5), Line(p + [-0.15, 0.15, 0], p + [0.15, -0.15, 0], color=RED_3B, stroke_width=3.5)))

            ctrl_lbl = ui_text("Green: ±10% Energy & Write-Norm Random Control", size=16, color=GREEN_3B, weight=BOLD).move_to([-2.8, -2.75, 0])

            fwd_a = Arrow(res_bar.get_right() + UP * 1.1, targ_a.get_left(), buff=0.08, color=BLUE_3B, stroke_width=4.0)
            fwd_b = Arrow(res_bar.get_right() + DOWN * 0.9, targ_b.get_left(), buff=0.08, color=RED_3B, stroke_width=4.0)

            self.play(FadeIn(headers), FadeIn(l0_nodes), FadeIn(l1_nodes), FadeIn(res_bar), FadeIn(res_txt), FadeIn(targ_a), FadeIn(targ_b), run_time=1.8)
            self.play(Create(traces), FadeIn(trace_lbl), FadeIn(ctrl_lbl), run_time=2.2)
            self.wait(0.8)
            self.play(Create(x_marks), run_time=1.0)
            self.play(Create(fwd_a), Create(fwd_b), FadeIn(lbl_ta), FadeIn(lbl_tb), Create(ring_b), run_time=2.0)

        self.clear_stage()

        # ------------------------------------------------------------------
        # Beat 3: Decoupling Scatter Across 14 Models
        # ------------------------------------------------------------------
        with self.narrate("b3_decoupling", breath=1.3):
            # Map symlog(S_off) cleanly onto y in [0, 3.5]
            def y_map(soff: float) -> float:
                return math.log10(1.0 + soff / 0.008) * 2.5

            ax = Axes(
                x_range=[-1.5, 9.2, 2], y_range=[0, 3.2, 1],
                x_length=8.8, y_length=4.5,
                axis_config={"stroke_color": HAIRLINE, "include_tip": False},
            ).move_to(LEFT * 1.1 + DOWN * 0.20)

            xt = VGroup(*[ui_text(str(xv), size=14, color=MUTED_3B).next_to(ax.c2p(xv, 0), DOWN, buff=0.14) for xv in (0, 2, 4, 6, 8)])
            yt = VGroup(*[ui_text(f"{sv*100:.1f}%", size=14, color=MUTED_3B).next_to(ax.c2p(-1.5, y_map(sv)), LEFT, buff=0.12) for sv in (0.0, 0.005, 0.015, 0.04, 0.11)])
            x_lbl = math_text("BPR<sub>bulk</sub>(0.90; 16)", size=20, color=MUTED_3B).next_to(ax.x_axis, DOWN, buff=0.45)
            y_lbl = math_text("Spillover  <i>S</i><sub>off</sub>", size=20, color=MUTED_3B).next_to(ax.y_axis, UP, buff=0.16).shift(RIGHT * 0.4)

            naive_curve = ax.plot(lambda x: y_map(0.08 * math.exp(-0.35 * max(0.0, x))), x_range=[0.4, 8.6], color=DIM_3B, stroke_width=2.2)
            naive_txt = ui_text("Naive expectation", size=14, color=DIM_3B).move_to(ax.c2p(5.2, y_map(0.052)))

            pts = VGroup()
            lbls = VGroup()
            for nm, bpr, soff, col in SCATTER_DATA:
                pt = ax.c2p(bpr, y_map(soff))
                pts.add(Dot(pt, color=col, radius=0.095))
                if nm in {"Q3-1.7B", "Q3-32B", "30B-A3B", "G4-E4B", "G4-26B D", "G4-26B M"}:
                    direction = RIGHT if nm == "G4-26B D" else (UP + RIGHT)
                    lbls.add(ui_text(nm, size=13, color=col, weight=BOLD).next_to(pt, direction, buff=0.08))

            rho_box = RoundedRectangle(width=3.6, height=2.25, corner_radius=0.12, fill_color=DARK_CARD, fill_opacity=0.95, stroke_color=RED_3B, stroke_width=1.5).move_to(RIGHT * 4.8 + UP * 0.55)
            r_t1 = ui_text("Spearman Coupling", size=19, color=WHITE, weight=BOLD).move_to(rho_box.get_center() + UP * 0.70)
            r_t2 = ui_text("Qwen3: ρ = −0.11\n11 Validated: ρ = +0.30\nAll 14: ρ = +0.37", size=16, color=WHITE).move_to(rho_box.get_center() + UP * 0.02)
            r_t3 = ui_text("NO COUPLING (ρ ≪ 0.70)", size=17, color=RED_3B, weight=BOLD).move_to(rho_box.get_center() + DOWN * 0.74)

            self.play(Create(ax), FadeIn(xt), FadeIn(yt), FadeIn(x_lbl), FadeIn(y_lbl), Create(naive_curve), FadeIn(naive_txt), run_time=1.4)
            self.play(FadeIn(rho_box), FadeIn(r_t1), FadeIn(r_t2), FadeIn(r_t3), run_time=1.0)
            self.play(LaggedStart(*[FadeIn(d, scale=1.3) for d in pts], lag_ratio=0.08), FadeIn(lbls), run_time=3.2)

        self.clear_stage()

        # ------------------------------------------------------------------
        # Beat 4: Factor 1 — Expanding Residual Width d_model (2048 -> 5120)
        # ------------------------------------------------------------------
        with self.narrate("b4_width", breath=2.2):
            d_t = ValueTracker(2048.0)
            self.add(d_t)

            tube = always_redraw(lambda: RoundedRectangle(
                width=5.4,
                height=0.58 + 1.15 * ((d_t.get_value() - 2048.0) / 3072.0),
                corner_radius=0.10,
                fill_color=DARK_CARD, fill_opacity=0.95,
                stroke_color=GREEN_3B if d_t.get_value() > 3800 else RED_3B,
                stroke_width=2.4,
            ).move_to(LEFT * 3.1 + UP * 1.15))

            lanes = always_redraw(lambda: VGroup(*[
                Line(
                    LEFT * 5.55 + UP * (1.15 + ((k - 3) / 3.5) * (0.24 + 0.52 * ((d_t.get_value() - 2048.0) / 3072.0))),
                    LEFT * 0.65 + UP * (1.15 + ((k - 3) / 3.5) * (0.24 + 0.52 * ((d_t.get_value() - 2048.0) / 3072.0))),
                    stroke_color=BLUE_3B if k in (1, 2) else (PURPLE_3B if k in (4, 5) else DIM_3B),
                    stroke_width=2.4 if k in (1, 2, 4, 5) else 1.2,
                    stroke_opacity=0.90 if k in (1, 2, 4, 5) else 0.45,
                )
                for k in range(7)
            ]))

            d_readout = always_redraw(lambda: math_text(
                f"<i>d</i><sub>model</sub> = {int(round(d_t.get_value())):,}   ·   overlap ~ 1/√<i>d</i> = {1.0/math.sqrt(d_t.get_value()):.4f}",
                size=22,
                color=GREEN_3B if d_t.get_value() > 3800 else RED_3B,
            ).move_to(LEFT * 3.1 + UP * 2.45))

            # Cone of overlap on right
            cone_c = RIGHT * 3.3 + UP * 1.15
            ring_cone = Circle(radius=1.15, color=HAIRLINE, stroke_width=1.6).move_to(cone_c)
            w_a_vec = Arrow(cone_c, cone_c + RIGHT * 1.05, buff=0, color=BLUE_3B, stroke_width=3.6)
            r_b_vec = Arrow(cone_c, cone_c + UP * 1.05, buff=0, color=PURPLE_3B, stroke_width=3.6)
            cone = always_redraw(lambda: Polygon(
                cone_c,
                cone_c + UP * 1.02 + LEFT * (0.48 - 0.34 * ((d_t.get_value() - 2048.0) / 3072.0)),
                cone_c + UP * 1.02 + RIGHT * (0.48 - 0.34 * ((d_t.get_value() - 2048.0) / 3072.0)),
                fill_color=GREEN_3B if d_t.get_value() > 3800 else RED_3B,
                fill_opacity=0.35, stroke_width=0,
            ))

            # Bottom 3-model comparison: 1.7B vs 30B-A3B vs 32B
            cards = VGroup()
            specs = [
                ("Qwen3-1.7B", "Dense · d = 2,048", "S_off = 1.68%", "Prune loss = 33.4%", RED_3B),
                ("Qwen3-30B-A3B", "MoE · d = 2,048", "S_off = 0.56% (2.5× > 32B!)", "Prune loss = 8.3% (3.5× lower)", GOLD_3B),
                ("Qwen3-32B", "Dense · d = 5,120", "S_off = 0.23% (7.5× drop!)", "Prune loss = 29.1%", GREEN_3B),
            ]
            for nm, ds, sf, pr, col in specs:
                bg = RoundedRectangle(width=3.75, height=1.75, corner_radius=0.12, fill_color=DARK_CARD, fill_opacity=0.95, stroke_color=col, stroke_width=1.6)
                t1 = ui_text(nm, size=20, color=col, weight=BOLD).move_to(bg.get_top() + DOWN * 0.32)
                t2 = ui_text(ds, size=15, color=MUTED_3B).next_to(t1, DOWN, buff=0.10)
                t3 = ui_text(sf, size=16, color=col, weight=BOLD).next_to(t2, DOWN, buff=0.18)
                t4 = ui_text(pr, size=14, color=MUTED_3B).next_to(t3, DOWN, buff=0.08)
                cards.add(VGroup(bg, t1, t2, t3, t4))
            cards.arrange(RIGHT, buff=0.35).move_to(DOWN * 1.55)

            self.play(FadeIn(ring_cone), Create(w_a_vec), Create(r_b_vec), run_time=1.0)
            self.add(tube, lanes, d_readout, cone)
            self.play(d_t.animate.set_value(5120.0), run_time=3.0)
            self.play(LaggedStart(*[FadeIn(c, shift=UP * 0.15) for c in cards], lag_ratio=0.18), run_time=2.2)
            self.play(Indicate(cards[1], color=GOLD_3B), Indicate(cards[2], color=GREEN_3B), run_time=1.4)

        self.clear_stage()

        # ------------------------------------------------------------------
        # Beat 5: Factor 2 (Routing at Fixed Width) & Series Synthesis
        # ------------------------------------------------------------------
        with self.narrate("b5_routing_synth", breath=1.8):
            g_hdr = ui_text("Gemma-4-26B-A4B · Fixed Width d = 2,816", size=24, color=PURPLE_3B, weight=BOLD).move_to(UP * 2.55)

            ax_cmp = Axes(
                x_range=[0, 3, 1], y_range=[0, 13, 3],
                x_length=5.6, y_length=2.8,
                axis_config={"stroke_color": HAIRLINE, "include_tip": False},
            ).move_to(UP * 0.75)

            b_dense = Rectangle(width=1.0, height=ax_cmp.c2p(0, 11.20)[1] - ax_cmp.c2p(0, 0)[1], fill_color=RED_3B, fill_opacity=0.90, stroke_width=0)
            b_dense.move_to([ax_cmp.c2p(0.9, 0)[0], ax_cmp.c2p(0, 0)[1] + b_dense.height / 2, 0])
            b_moe = Rectangle(width=1.0, height=ax_cmp.c2p(0, 3.91)[1] - ax_cmp.c2p(0, 0)[1], fill_color=GREEN_3B, fill_opacity=0.92, stroke_width=0)
            b_moe.move_to([ax_cmp.c2p(2.1, 0)[0], ax_cmp.c2p(0, 0)[1] + b_moe.height / 2, 0])

            lbl_d = ui_text("Parallel Dense\n11.20%", size=17, color=RED_3B, weight=BOLD).next_to(b_dense, UP, buff=0.12)
            lbl_m = ui_text("Parallel MoE\n3.91% (2.86× cleaner)", size=17, color=GREEN_3B, weight=BOLD).next_to(b_moe, UP, buff=0.12)

            # Bottom 4-law series synthesis strip
            laws = [
                ("01 · NATIVE AXES", "BPR_bulk > 1.5× (14/15)\n12/12 linear probes", BLUE_3B),
                ("02 · EXPERT ROUTING", "BPR_inter 1.0 → 4.09×\nDense experts inside", GOLD_3B),
                ("03 · DEEP SVD FLIP", "0.11× 32B / −0.29× 31B\nvs 1.77–3.52× MoEs", GREEN_3B),
                ("04 · WIDTH × ROUTING", "Width d cuts S_off 7.5×\nRouting cuts 2.86×", PURPLE_3B),
            ]
            law_cards = VGroup()
            for hd, bd, col in laws:
                c = RoundedRectangle(width=2.85, height=1.55, corner_radius=0.10, fill_color=DARK_CARD, fill_opacity=0.95, stroke_color=col, stroke_width=1.5)
                th = ui_text(hd, size=14, color=col, weight=BOLD).move_to(c.get_top() + DOWN * 0.30)
                tb = ui_text(bd, size=13, color=WHITE).move_to(c.get_center() + DOWN * 0.20)
                law_cards.add(VGroup(c, th, tb))
            law_cards.arrange(RIGHT, buff=0.22).move_to(DOWN * 1.75)

            self.play(FadeIn(g_hdr), Create(ax_cmp), run_time=1.2)
            self.play(FadeIn(b_dense, shift=UP * 0.3), FadeIn(lbl_d), run_time=1.8)
            self.play(FadeIn(b_moe, shift=UP * 0.3), FadeIn(lbl_m), run_time=1.8)
            self.wait(0.8)
            self.play(LaggedStart(*[FadeIn(lc, shift=UP * 0.15) for lc in law_cards], lag_ratio=0.22), run_time=3.4)


if __name__ == "__main__":
    meta = render_manim_episode(
        script_path=Path(__file__).resolve(),
        scene_name="Episode05",
        beats=BEATS,
        out_mp4=OUT_MP4,
        contact_png=OUT_CONTACT,
    )
    print(meta)
