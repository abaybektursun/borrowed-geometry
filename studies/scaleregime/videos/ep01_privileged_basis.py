"""Episode 1 of SCALEREGIME: Why Neuron Axes Matter (Privileged Basis).

3Blue1Brown-style Manim Community scene with Kokoro-82M (`af_heart`, speed=0.96)
narration matching the FuelOS pitch-deck voice.
"""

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
    Arc,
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
    Transform,
    VGroup,
    Write,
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
    GREY_3B,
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
    rspan,
    ui_text,
)

EP_TAG = "EP 01"
EP_TITLE = "Why Neuron Axes Matter"
OUT_MP4 = VIDEOS_DIR / "ep01_privileged_basis.mp4"
OUT_CONTACT = VIDEOS_DIR / "contact_ep01.png"

# Verified BPR_bulk(0.90; 16) values from RESULTS.md
BPR_BULK_DATA: list[tuple[str, float, str]] = [
    ("Q3-0.6B", 3.60, BLUE_3B),
    ("1.7B", 5.88, BLUE_3B),
    ("4B", 5.05, BLUE_3B),
    ("8B", 6.45, BLUE_3B),
    ("14B", 8.22, BLUE_3B),
    ("32B", 3.78, BLUE_3B),
    ("OLMoE", 2.15, GOLD_3B),
    ("30B-A3B", 1.96, GOLD_3B),
    ("35B-A3B", 1.78, GOLD_3B),
    ("G4-E2B", 4.54, PURPLE_3B),
    ("E4B", 7.15, PURPLE_3B),
    ("31B", 2.72, PURPLE_3B),
]

BEATS: list[BeatSpec] = [
    BeatSpec(
        id="b1_paradox",
        spoken=(
            "Zero out ninety percent of an M L P's neurons, and next-token prediction "
            "barely flinches. Why does a network survive losing almost all its hidden units? "
            "There are two very different explanations."
        ),
        subtitle="Zeroing the smallest 90% of MLP neurons leaves prediction nearly intact — why?",
        breath=1.2,
    ),
    BeatSpec(
        id="b2_hypotheses",
        spoken=(
            "First, individual neuron axes might encode discrete, sparse features, meaning "
            "the basis itself is special. Or second, activations might simply be heavy-tailed, "
            "so any coordinate system concentrates most of the vector's length into its largest ten percent."
        ),
        subtitle="Privileged neuron axes  vs.  arbitrary heavy-tailed norm concentration",
        breath=1.2,
    ),
    BeatSpec(
        id="b3_swiglu",
        spoken=(
            "Inside a modern Swi-glue block, gated and up projections multiply elementwise "
            "to form the hidden vector h, before W-down writes back to the residual stream. "
            "Sorting neurons by magnitude, ninety percent collapse while the top ten percent carry the signal."
        ),
        subtitle="<i>h</i> = act(<i>W</i><sub>gate</sub><i>x</i>) ⊙ (<i>W</i><sub>up</sub><i>x</i>)   →   <i>Δx</i> = <i>W</i><sub>down</sub><i>h</i>",
        breath=1.2,
    ),
    BeatSpec(
        id="b4_rotation",
        spoken=(
            "How do we tell those two hypotheses apart? Rotate the hidden coordinates by an exact "
            "orthogonal matrix Q, preserving every vector length and pairwise angle. Zeroing the "
            "smaller coordinate in the native basis barely nudges h. In the rotated frame, "
            "projecting onto one axis creates massive directional error."
        ),
        subtitle="Exact orthogonal <i>Q</i> (<i>Q</i><sup>⊤</sup><i>Q</i> = <i>I</i>) preserves ‖<i>h</i>‖₂ yet breaks coordinate pruning",
        breath=1.3,
    ),
    BeatSpec(
        id="b5_bpr_outliers",
        spoken=(
            "The ratio of rotated loss to native loss is the Basis Privilege Ratio, or B P R. "
            "To rule out massive outlier sink neurons that appear on every token, we lock the top "
            "sixteen static outliers untouched in both arms, isolating B P R bulk on the remaining coordinates."
        ),
        subtitle="BPR<sub>bulk</sub>(0.90; 16) = ΔNLL<sub>rot,bulk</sub> / ΔNLL<sub>nat,bulk</sub>   (top-16 outliers locked)",
        breath=1.2,
    ),
    BeatSpec(
        id="b6_evidence",
        spoken=(
            "Across fifteen models and three architecture families, outlier-protected B P R bulk "
            "clears one-x on fourteen of fifteen runs, peaking at eight-point-two on Qwen three "
            "fourteen-B and seven-point-two on Gemma four E-four-B. Top native neurons also win "
            "twelve of twelve linear probes. Yet notice something puzzling: mixture-of-experts models "
            "score much lower here, even though they tolerate pruning best."
        ),
        subtitle="14/15 models clear BPR<sub>bulk</sub> &gt; 1.0× (1.78–8.22×)  ·  12/12 linear probes won (+0.047 to +0.093 AUROC)",
        breath=1.6,
    ),
]


class Episode01(ScaleregimeScene):
    ep_tag = EP_TAG
    ep_title = EP_TITLE
    beats = BEATS

    def construct(self) -> None:
        # ------------------------------------------------------------------
        # Beat 1: The 90% Pruning Paradox
        # ------------------------------------------------------------------
        with self.narrate("b1_paradox", breath=1.2):
            title = ui_text("Why Neuron Axes Matter", size=44, color=WHITE, weight=BOLD).move_to(UP * 0.45)
            sub_t = ui_text("Series Ep. 01 · The 90% Pruning Paradox", size=22, color=BLUE_3B).next_to(title, DOWN, buff=0.28)
            self.play(FadeIn(title, shift=UP * 0.15), FadeIn(sub_t, shift=UP * 0.10), run_time=0.9)
            self.wait(0.8)
            self.play(FadeOut(title), FadeOut(sub_t), run_time=0.6)

            # Build clean 40-neuron impulse skyline
            rng = np.random.default_rng(7)
            n_bars = 40
            vals = rng.uniform(-0.22, 0.22, size=n_bars)
            spikes = {4: 1.85, 14: -1.55, 25: 1.48, 34: 1.72}
            for k, v in spikes.items():
                vals[k] = v

            baseline = Line(LEFT * 5.6, RIGHT * 5.6, stroke_color=HAIRLINE, stroke_width=1.5).shift(UP * 0.20)
            lbl_vec = math_text(f"MLP Hidden Vector  {cspan('h', BLUE_3B)} ∈ ℝ<sup><i>d</i></sup>", size=28).move_to(UP * 2.55)

            bars = VGroup()
            top_bars = VGroup()
            bulk_bars = VGroup()
            bar_w = 0.21
            for i, val in enumerate(vals):
                x = -5.3 + i * (10.6 / (n_bars - 1))
                h_abs = abs(val)
                is_top = i in spikes
                col = BLUE_3B if is_top else MUTED_3B
                rect = Rectangle(
                    width=bar_w,
                    height=max(0.06, h_abs),
                    fill_color=col,
                    fill_opacity=0.92 if is_top else 0.55,
                    stroke_width=0,
                )
                if val >= 0:
                    rect.move_to([x, baseline.get_y() + rect.height / 2, 0])
                else:
                    rect.move_to([x, baseline.get_y() - rect.height / 2, 0])
                bars.add(rect)
                (top_bars if is_top else bulk_bars).add(rect)

            self.play(
                Create(baseline),
                Write(lbl_vec),
                LaggedStart(*[FadeIn(b, shift=UP * 0.08) for b in bars], lag_ratio=0.025),
                run_time=2.2,
            )
            self.wait(0.7)

            # Pruning threshold band + collapse bottom 90%
            band = Rectangle(
                width=11.4, height=0.52,
                fill_color=RED_3B, fill_opacity=0.14,
                stroke_color=RED_3B, stroke_width=1.2, stroke_opacity=0.65,
            ).move_to(baseline.get_center())
            tag_keep = ui_text("Top 10% kept", size=20, color=BLUE_3B, weight=BOLD).move_to(RIGHT * 4.2 + UP * 1.95)
            tag_zero = ui_text("Bottom 90% → 0", size=20, color=RED_3B, weight=BOLD).move_to(LEFT * 3.8 + DOWN * 1.10)

            self.play(FadeIn(band), FadeIn(tag_zero), run_time=0.8)
            self.play(
                *[b.animate.stretch(0.04, 1, about_point=[b.get_x(), baseline.get_y(), 0]).set_opacity(0.18) for b in bulk_bars],
                FadeIn(tag_keep),
                *[Indicate(tb, color=YELLOW_3B, scale_factor=1.08) for tb in top_bars],
                run_time=1.8,
            )

            # Minimal loss meter underneath
            meter_bg = RoundedRectangle(width=6.0, height=0.34, corner_radius=0.08, fill_color=DARK_CARD, fill_opacity=0.9, stroke_color=HAIRLINE, stroke_width=1.2)
            meter_bg.move_to(DOWN * 2.05)
            meter_fill = RoundedRectangle(width=0.62, height=0.22, corner_radius=0.05, fill_color=GREEN_3B, fill_opacity=0.95, stroke_width=0)
            meter_fill.align_to(meter_bg, LEFT).shift(RIGHT * 0.08)
            meter_lbl = ui_text("Next-token loss barely moves (+small ΔNLL)", size=20, color=GREEN_3B, weight=BOLD).next_to(meter_bg, UP, buff=0.14)
            self.play(FadeIn(meter_bg), FadeIn(meter_fill), FadeIn(meter_lbl), run_time=0.9)

        self.clear_stage()

        # ------------------------------------------------------------------
        # Beat 2: Two Geometric Hypotheses Side-by-Side
        # ------------------------------------------------------------------
        with self.narrate("b2_hypotheses", breath=1.2):
            # Left: Privileged Axis-Aligned Geometry
            plane_l = NumberPlane(
                x_range=[-2, 2, 1], y_range=[-2, 2, 1],
                x_length=4.0, y_length=4.0,
                background_line_style={"stroke_color": GRID_COLOR, "stroke_width": 1.0, "stroke_opacity": 0.6},
                axis_config={"stroke_color": BLUE_3B, "stroke_width": 2.2},
            ).move_to(LEFT * 3.2 + DOWN * 0.15)
            vec_l = Arrow(plane_l.c2p(0, 0), plane_l.c2p(1.65, 0.25), buff=0, color=WHITE, stroke_width=5)
            lbl_l = ui_text("1 · Privileged Neuron Axes", size=24, color=BLUE_3B, weight=BOLD).next_to(plane_l, UP, buff=0.30)
            cap_l = math_text("Coordinates <i>e</i><sub><i>j</i></sub> encode discrete features", size=20, color=GREY_3B).next_to(plane_l, DOWN, buff=0.25)

            # Right: Arbitrary Rotated Frame, Same Vector
            plane_r = NumberPlane(
                x_range=[-2, 2, 1], y_range=[-2, 2, 1],
                x_length=4.0, y_length=4.0,
                background_line_style={"stroke_color": GRID_COLOR, "stroke_width": 1.0, "stroke_opacity": 0.6},
                axis_config={"stroke_color": GOLD_3B, "stroke_width": 2.2},
            ).move_to(RIGHT * 3.2 + DOWN * 0.15)
            rot_r = plane_r.copy().rotate(38 * math.pi / 180)
            vec_r = Arrow(plane_r.c2p(0, 0), plane_r.c2p(1.65, 0.25), buff=0, color=WHITE, stroke_width=5)
            lbl_r = ui_text("2 · Arbitrary Heavy-Tailed Norm", size=24, color=GOLD_3B, weight=BOLD).next_to(plane_r, UP, buff=0.30)
            cap_r = math_text("Any basis with heavy tails looks sparse?", size=20, color=GREY_3B).next_to(plane_r, DOWN, buff=0.25)

            vs_txt = ui_text("vs", size=28, color=MUTED_3B, weight=BOLD).move_to(DOWN * 0.15)

            self.play(Create(plane_l), FadeIn(lbl_l), Create(vec_l), FadeIn(cap_l), run_time=1.8)
            self.wait(0.8)
            self.play(FadeIn(vs_txt), Create(rot_r), FadeIn(lbl_r), Create(vec_r), FadeIn(cap_r), run_time=1.8)
            self.wait(0.8)
            self.play(Indicate(plane_l, color=BLUE_3B), run_time=1.0)
            self.play(Indicate(rot_r, color=GOLD_3B), run_time=1.0)

        self.clear_stage()

        # ------------------------------------------------------------------
        # Beat 3: Inside a SwiGLU MLP + 48-Neuron Spectrum
        # ------------------------------------------------------------------
        with self.narrate("b3_swiglu", breath=1.2):
            # Clean uncluttered SwiGLU circuit across upper canvas
            def node(label_markup: str, col: str, pos: np.ndarray, w: float = 1.9, h: float = 0.72) -> VGroup:
                box = RoundedRectangle(width=w, height=h, corner_radius=0.12, fill_color=DARK_CARD, fill_opacity=0.95, stroke_color=col, stroke_width=2.0)
                txt = math_text(label_markup, size=24, color=WHITE)
                fit_width(txt, w - 0.22)
                grp = VGroup(box, txt).move_to(pos)
                txt.move_to(box)
                return grp

            n_x = node("<i>x</i>", MUTED_3B, LEFT * 5.2 + UP * 1.45, w=1.0)
            n_gate = node(f"act({cspan('W', PURPLE_3B)}<sub>gate</sub><i>x</i>)", PURPLE_3B, LEFT * 2.5 + UP * 2.05, w=2.2)
            n_up = node(f"{cspan('W', BLUE_3B)}<sub>up</sub><i>x</i>", BLUE_3B, LEFT * 2.5 + UP * 0.85, w=2.2)
            n_had = node("⊙", WHITE, LEFT * 0.25 + UP * 1.45, w=0.72, h=0.72)
            n_h = node(f"{cspan('h', BLUE_3B)}  (neurons)", BLUE_3B, RIGHT * 1.85 + UP * 1.45, w=1.95, h=0.82)
            n_down = node(f"{cspan('W', GREEN_3B)}<sub>down</sub>", GREEN_3B, RIGHT * 4.05 + UP * 1.45, w=1.25)
            n_dx = node(f"{cspan('Δx', GREEN_3B)}", GREEN_3B, RIGHT * 5.65 + UP * 1.45, w=0.95)

            arrows = VGroup(
                Arrow(n_x.get_right(), n_gate.get_left(), buff=0.08, color=PURPLE_3B, stroke_width=3),
                Arrow(n_x.get_right(), n_up.get_left(), buff=0.08, color=BLUE_3B, stroke_width=3),
                Arrow(n_gate.get_right(), n_had.get_left(), buff=0.08, color=PURPLE_3B, stroke_width=3),
                Arrow(n_up.get_right(), n_had.get_left(), buff=0.08, color=BLUE_3B, stroke_width=3),
                Arrow(n_had.get_right(), n_h.get_left(), buff=0.08, color=BLUE_3B, stroke_width=3.5),
                Arrow(n_h.get_right(), n_down.get_left(), buff=0.08, color=GREEN_3B, stroke_width=3),
                Arrow(n_down.get_right(), n_dx.get_left(), buff=0.08, color=GREEN_3B, stroke_width=3),
            )
            flow_grp = VGroup(n_x, n_gate, n_up, n_had, n_h, n_down, n_dx, arrows)
            self.play(LaggedStart(*[FadeIn(m) for m in [n_x, n_gate, n_up, n_had, n_h, n_down, n_dx]], lag_ratio=0.10), Create(arrows), run_time=2.2)

            # Luminous signal pulse
            p_top = Dot(color=PURPLE_3B, radius=0.09).move_to(n_x.get_center())
            p_bot = Dot(color=BLUE_3B, radius=0.09).move_to(n_x.get_center())
            self.play(
                p_top.animate.move_to(n_gate.get_center()),
                p_bot.animate.move_to(n_up.get_center()),
                run_time=0.75,
            )
            self.play(
                p_top.animate.move_to(n_had.get_center()),
                p_bot.animate.move_to(n_had.get_center()),
                run_time=0.65,
            )
            self.remove(p_top)
            self.play(p_bot.animate.move_to(n_h.get_center()), run_time=0.55)
            self.play(p_bot.animate.set_color(GREEN_3B).move_to(n_dx.get_center()), run_time=0.85)
            self.play(FadeOut(p_bot), run_time=0.3)

            # Bottom 48-neuron sorted spectrum
            spec_axes = Axes(
                x_range=[0, 49, 12], y_range=[0, 1.15, 0.5],
                x_length=10.6, y_length=2.3,
                axis_config={"stroke_color": HAIRLINE, "include_tip": False},
            ).move_to(DOWN * 1.40)
            y_lbl = math_text("|<i>h</i><sub><i>j</i></sub>|", size=22, color=MUTED_3B).next_to(spec_axes.y_axis, LEFT, buff=0.15)
            x_lbl = math_text("48 Neurons Sorted Descending by |<i>h</i><sub><i>j</i></sub>|", size=19, color=MUTED_3B).next_to(spec_axes.x_axis, DOWN, buff=0.16)

            n_spec = 48
            k_keep = 5
            ranks = np.arange(1, n_spec + 1)
            mags = ranks.astype(float) ** -0.82
            mags /= mags[0]

            spec_bars = VGroup()
            tail_bars = VGroup()
            for r, m in zip(ranks, mags):
                col = BLUE_3B if r <= k_keep else MUTED_3B
                p_bot_pt = spec_axes.c2p(r, 0)
                p_top_pt = spec_axes.c2p(r, float(m))
                h_px = max(0.03, p_top_pt[1] - p_bot_pt[1])
                rect = Rectangle(width=0.14, height=h_px, fill_color=col, fill_opacity=0.92 if r <= k_keep else 0.55, stroke_width=0)
                rect.move_to([p_bot_pt[0], p_bot_pt[1] + h_px / 2, 0])
                spec_bars.add(rect)
                if r > k_keep:
                    tail_bars.add(rect)

            cut_x = spec_axes.c2p(5.5, 0)[0]
            cut_line = DashedLine([cut_x, spec_axes.c2p(0, 0)[1], 0], [cut_x, spec_axes.c2p(0, 1.1)[1], 0], color=BLUE_3B, stroke_width=2.0)

            self.play(Create(spec_axes), FadeIn(y_lbl), FadeIn(x_lbl), LaggedStart(*[FadeIn(b, shift=UP * 0.05) for b in spec_bars], lag_ratio=0.018), run_time=2.2)
            self.play(Create(cut_line), run_time=0.6)
            self.play(
                *[tb.animate.stretch(0.04, 1, about_point=tb.get_bottom()).set_color(RED_3B).set_opacity(0.22) for tb in tail_bars],
                run_time=1.8,
            )

        self.clear_stage()

        # ------------------------------------------------------------------
        # Beat 4: Signature 3B1B Orthogonal Rotation Test (NumberPlane + ApplyMatrix)
        # ------------------------------------------------------------------
        with self.narrate("b4_rotation", breath=1.3):
            plane = NumberPlane(
                x_range=[-1.6, 1.6, 0.5], y_range=[-1.6, 1.6, 0.5],
                x_length=5.0, y_length=5.0,
                background_line_style={"stroke_color": GRID_COLOR, "stroke_width": 1.0, "stroke_opacity": 0.65},
                axis_config={"stroke_color": BLUE_3B, "stroke_width": 2.2, "stroke_opacity": 0.75},
            ).move_to(LEFT * 3.05 + DOWN * 0.05)

            unit_circle = Circle(radius=plane.x_length / 3.2, color=GREEN_3B, stroke_width=1.4, stroke_opacity=0.45).move_to(plane.get_origin())
            e1_lbl = math_text("<i>e</i><sub>1</sub>", size=24, color=BLUE_3B).move_to(plane.c2p(1.42, -0.18))
            e2_lbl = math_text("<i>e</i><sub>2</sub>", size=24, color=BLUE_3B).move_to(plane.c2p(-0.18, 1.42))

            hx, hy = 0.985, 0.172
            h_vec = Arrow(plane.c2p(0, 0), plane.c2p(hx, hy), buff=0, color=WHITE, stroke_width=5.5)
            h_lbl = math_text("<i>h</i>", size=28, color=WHITE).next_to(h_vec.get_end(), UP + RIGHT, buff=0.08)

            self.play(Create(plane), Create(unit_circle), FadeIn(e1_lbl), FadeIn(e2_lbl), run_time=1.4)
            self.play(Create(h_vec), Write(h_lbl), run_time=1.0)
            self.wait(0.8)

            # Native projection onto e1
            h_nat = Arrow(plane.c2p(0, 0), plane.c2p(hx, 0.0), buff=0, color=GREEN_3B, stroke_width=4.5)
            err_nat = DashedLine(plane.c2p(hx, hy), plane.c2p(hx, 0.0), color=GREEN_3B, stroke_width=3.0)
            nat_lbl = math_text(f"{cspan('ĥ', GREEN_3B)}<sub>nat</sub> (tiny error)", size=20, color=GREEN_3B).move_to(plane.c2p(0.82, -0.30))

            # Right side live error bar comparison
            comp_title = ui_text("Coordinate Pruning Error", size=24, color=WHITE, weight=BOLD).move_to(RIGHT * 3.25 + UP * 1.95)
            q_eq = math_text(f"{cspan('Q', GOLD_3B)}<sup>⊤</sup>{cspan('Q', GOLD_3B)} = <i>I</i>   ·   ‖<i>Qh</i>‖₂ = ‖<i>h</i>‖₂", size=21, color=GREY_3B).move_to(RIGHT * 3.25 + UP * 1.28)
            fit_width(q_eq, 5.4)

            bar_x0 = 2.25
            bar_nat_lbl = ui_text("Native basis", size=18, color=GREEN_3B, weight=BOLD).move_to([1.20, 0.25, 0])
            bar_nat = Rectangle(width=0.80, height=0.38, fill_color=GREEN_3B, fill_opacity=0.9, stroke_width=0)
            bar_nat.move_to([bar_x0 + 0.80 / 2, 0.25, 0])
            val_nat = ui_text("0.17", size=18, color=GREEN_3B, weight=BOLD).next_to(bar_nat, RIGHT, buff=0.14)

            self.play(Create(err_nat), Create(h_nat), FadeIn(nat_lbl), FadeIn(comp_title), Write(q_eq), run_time=1.5)
            self.play(FadeIn(bar_nat_lbl), FadeIn(bar_nat), FadeIn(val_nat), run_time=0.9)
            self.wait(0.9)

            # Apply continuous 42 deg orthogonal rotation Q to a golden frame overlay
            theta_deg = 42.0
            theta = math.radians(theta_deg)
            rot_mat = np.array([[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]])
            q_plane = NumberPlane(
                x_range=[-1.6, 1.6, 0.5], y_range=[-1.6, 1.6, 0.5],
                x_length=5.0, y_length=5.0,
                background_line_style={"stroke_color": GOLD_3B, "stroke_width": 0.9, "stroke_opacity": 0.25},
                axis_config={"stroke_color": GOLD_3B, "stroke_width": 2.6, "stroke_opacity": 0.95},
            ).move_to(plane.get_center())

            self.play(Create(q_plane), run_time=0.7)
            self.play(ApplyMatrix(rot_mat, q_plane, about_point=plane.get_origin()), run_time=2.0)

            q1_dir = np.array([math.cos(theta), math.sin(theta)])
            q2_dir = np.array([-math.sin(theta), math.cos(theta)])
            q1_lbl = math_text("<i>q</i><sub>1</sub>", size=24, color=GOLD_3B).move_to(plane.c2p(*(1.42 * q1_dir)))
            q2_lbl = math_text("<i>q</i><sub>2</sub>", size=24, color=GOLD_3B).move_to(plane.c2p(*(1.42 * q2_dir)))

            # Project h onto q1
            h_vec_np = np.array([hx, hy])
            c1 = float(np.dot(h_vec_np, q1_dir))
            proj_pt = c1 * q1_dir
            h_rot = Arrow(plane.c2p(0, 0), plane.c2p(*proj_pt), buff=0, color=GOLD_3B, stroke_width=4.5)
            err_rot = Line(plane.c2p(*h_vec_np), plane.c2p(*proj_pt), color=RED_3B, stroke_width=4.5)
            err_rot_glow = glow_mobject(err_rot, color=RED_3B, width_mult=2.8, opacity=0.28)
            rot_lbl = ui_text("3.1× larger error!", size=18, color=RED_3B, weight=BOLD).next_to(err_rot.get_center(), UP + RIGHT, buff=0.10)

            bar_rot_lbl = ui_text("Rotated basis", size=18, color=RED_3B, weight=BOLD).move_to([1.20, -0.55, 0])
            bar_rot = Rectangle(width=2.48, height=0.38, fill_color=RED_3B, fill_opacity=0.92, stroke_width=0)
            bar_rot.move_to([bar_x0 + 2.48 / 2, -0.55, 0])
            val_rot = ui_text("0.53 (3.1×)", size=18, color=RED_3B, weight=BOLD).next_to(bar_rot, RIGHT, buff=0.14)

            self.play(FadeIn(q1_lbl), FadeIn(q2_lbl), Create(h_rot), Create(err_rot_glow), FadeIn(rot_lbl), run_time=1.8)
            self.play(FadeIn(bar_rot_lbl), Create(bar_rot), FadeIn(val_rot), run_time=1.1)

        self.clear_stage()

        # ------------------------------------------------------------------
        # Beat 5: BPR Formula & Locking Top-16 Static Outliers
        # ------------------------------------------------------------------
        with self.narrate("b5_bpr_outliers", breath=1.2):
            bpr_eq = math_text(
                f"{cspan('BPR', BLUE_3B)}(<i>p</i>)  =  "
                f"{rspan('ΔNLL<sub>rot</sub>(<i>p</i>)', GOLD_3B)} / "
                f"{rspan('ΔNLL<sub>nat</sub>(<i>p</i>)', GREEN_3B)}",
                size=38,
            ).move_to(UP * 1.15)
            bpr_note = math_text(
                f"BPR = 1.0 : Basis-Invariant     |     {cspan('BPR &gt; 1.0 : Privileged Neuron Axes', BLUE_3B)}",
                size=22,
                color=GREY_3B,
            ).next_to(bpr_eq, DOWN, buff=0.32)

            self.play(Write(bpr_eq), FadeIn(bpr_note), run_time=1.8)
            self.wait(1.0)
            self.play(
                bpr_eq.animate.scale(0.82).move_to(UP * 2.55),
                FadeOut(bpr_note),
                run_time=0.9,
            )

            # 56-neuron static energy spectrum: Top-16 outliers locked vs Bulk (d-16)
            out_axes = Axes(
                x_range=[0, 57, 16], y_range=[0, 1.15, 0.5],
                x_length=11.0, y_length=3.3,
                axis_config={"stroke_color": HAIRLINE, "include_tip": False},
            ).move_to(DOWN * 0.65)
            n_tot, n_out = 56, 16
            h_out = 0.98 * (np.linspace(1.0, 0.72, n_out) ** 1.15)
            h_blk = 0.25 * (np.linspace(1.0, 0.18, n_tot - n_out) ** 1.25)
            heights = np.concatenate([h_out, h_blk])

            out_bars = VGroup()
            blk_bars = VGroup()
            for idx, hv in enumerate(heights):
                r = idx + 1
                p0 = out_axes.c2p(r, 0)
                p1 = out_axes.c2p(r, float(hv))
                bh = max(0.03, p1[1] - p0[1])
                is_out = r <= n_out
                rect = Rectangle(width=0.13, height=bh, fill_color=GOLD_3B if is_out else BLUE_3B, fill_opacity=0.92, stroke_width=0)
                rect.move_to([p0[0], p0[1] + bh / 2, 0])
                (out_bars if is_out else blk_bars).add(rect)

            split_x = out_axes.c2p(16.6, 0)[0]
            split_line = DashedLine([split_x, out_axes.c2p(0, 0)[1], 0], [split_x, out_axes.c2p(0, 1.12)[1], 0], color=GREEN_3B, stroke_width=2.2)
            lock_box = RoundedRectangle(
                width=3.25, height=3.15, corner_radius=0.12,
                fill_color=GREEN_3B, fill_opacity=0.07,
                stroke_color=GREEN_3B, stroke_width=1.8,
            ).move_to(out_bars.get_center() + DOWN * 0.02)
            lock_lbl = ui_text("Top-16 Outliers\nLocked & Unrotated", size=19, color=GREEN_3B, weight=BOLD).next_to(lock_box, UP, buff=0.12)
            bulk_lbl = math_text(f"Remaining Bulk (<i>d</i> − 16): tested by {rspan('<i>Q</i><sub>bulk</sub>', GOLD_3B)} &amp; 90% mask", size=22, color=BLUE_3B).move_to(out_axes.c2p(36.5, 0.80))
            fit_width(bulk_lbl, 6.2)

            self.play(
                Create(out_axes),
                LaggedStart(*[FadeIn(b, shift=UP * 0.05) for b in out_bars], lag_ratio=0.02),
                LaggedStart(*[FadeIn(b, shift=UP * 0.05) for b in blk_bars], lag_ratio=0.015),
                run_time=2.2,
            )
            self.play(
                out_bars.animate.set_color(GREEN_3B),
                FadeIn(lock_box), Create(split_line), FadeIn(lock_lbl),
                run_time=1.3,
            )
            self.play(
                FadeIn(bulk_lbl),
                *[b.animate.stretch(0.12, 1, about_point=b.get_bottom()).set_opacity(0.28) for idx_b, b in enumerate(blk_bars) if idx_b >= 4],
                run_time=1.8,
            )

        self.clear_stage()

        # ------------------------------------------------------------------
        # Beat 6: Empirical Proof Across 15 Models + 12/12 Linear Probes
        # ------------------------------------------------------------------
        with self.narrate("b6_evidence", breath=1.6):
            ax = Axes(
                x_range=[0, 12.5, 1], y_range=[0, 9.5, 2],
                x_length=8.2, y_length=4.4,
                axis_config={"stroke_color": HAIRLINE, "include_tip": False},
            ).move_to(LEFT * 2.0 + DOWN * 0.25)

            null_y = ax.c2p(0, 1.0)[1]
            null_line = DashedLine([ax.c2p(0, 1.0)[0], null_y, 0], [ax.c2p(12.2, 1.0)[0], null_y, 0], color=RED_3B, stroke_width=2.2)
            null_lbl = ui_text("1.0× null", size=14, color=RED_3B, weight=BOLD).next_to(null_line, LEFT, buff=0.10)

            y_title = math_text("BPR<sub>bulk</sub>(0.90; 16)", size=20, color=GREY_3B).next_to(ax.y_axis, UP, buff=0.14).shift(RIGHT * 0.5)

            bars_grp = VGroup()
            lbls_grp = VGroup()
            vals_grp = VGroup()
            for i, (mname, val, col) in enumerate(BPR_BULK_DATA):
                xp = i + 0.7
                p0 = ax.c2p(xp, 0)
                p1 = ax.c2p(xp, val)
                bh = max(0.05, p1[1] - p0[1])
                bar = Rectangle(width=0.40, height=bh, fill_color=col, fill_opacity=0.90, stroke_color=WHITE, stroke_width=0.5)
                bar.move_to([p0[0], p0[1] + bh / 2, 0])
                bars_grp.add(bar)

                mlbl = ui_text(mname, size=12, color=GREY_3B).rotate(0.45).next_to(p0, DOWN, buff=0.10)
                lbls_grp.add(mlbl)
                vlbl = ui_text(f"{val:.2f}", size=13, color=col, weight=BOLD).next_to(bar, UP, buff=0.06)
                vals_grp.add(vlbl)

            fam_q = ui_text("Qwen3 Dense", size=16, color=BLUE_3B, weight=BOLD).move_to(ax.c2p(3.2, 9.2))
            fam_m = ui_text("MoE", size=16, color=GOLD_3B, weight=BOLD).move_to(ax.c2p(7.7, 9.2))
            fam_g = ui_text("Gemma 4", size=16, color=PURPLE_3B, weight=BOLD).move_to(ax.c2p(10.7, 9.2))

            self.play(Create(ax), FadeIn(y_title), Create(null_line), FadeIn(null_lbl), FadeIn(fam_q), FadeIn(fam_m), FadeIn(fam_g), run_time=1.4)
            self.play(
                LaggedStart(*[FadeIn(b, shift=UP * 0.25) for b in bars_grp], lag_ratio=0.10),
                LaggedStart(*[FadeIn(l) for l in lbls_grp], lag_ratio=0.08),
                LaggedStart(*[FadeIn(v) for v in vals_grp], lag_ratio=0.10),
                run_time=3.6,
            )

            # Right column callouts cleanly outside the bar chart
            probe_badge = RoundedRectangle(width=3.85, height=1.45, corner_radius=0.12, fill_color=DARK_CARD, fill_opacity=0.95, stroke_color=BLUE_3B, stroke_width=1.6)
            probe_badge.move_to(RIGHT * 4.45 + UP * 1.25)
            p_t1 = ui_text("12 / 12 Linear Probes Won", size=18, color=WHITE, weight=BOLD).move_to(probe_badge.get_center() + UP * 0.28)
            p_t2 = ui_text("+0.047 to +0.093 ΔAUROC", size=16, color=GREEN_3B, weight=BOLD).move_to(probe_badge.get_center() + DOWN * 0.20)
            self.play(FadeIn(probe_badge), Write(p_t1), Write(p_t2), Indicate(bars_grp[4], color=YELLOW_3B), run_time=1.8)
            self.wait(1.0)

            moe_card = RoundedRectangle(width=3.85, height=1.45, corner_radius=0.12, fill_color=DARK_CARD, fill_opacity=0.95, stroke_color=GOLD_3B, stroke_width=1.5)
            moe_card.move_to(RIGHT * 4.45 + DOWN * 0.85)
            moe_t1 = ui_text("Next Mystery: MoEs", size=18, color=GOLD_3B, weight=BOLD).move_to(moe_card.get_center() + UP * 0.28)
            moe_t2 = ui_text("Lower BPR (1.78–2.15×)\nyet least pruning loss — why?", size=15, color=WHITE).move_to(moe_card.get_center() + DOWN * 0.22)
            moe_ptr = Arrow(moe_card.get_left(), bars_grp[7].get_top() + UP * 0.45, buff=0.15, color=GOLD_3B, stroke_width=2.6)
            self.play(FadeIn(moe_card), FadeIn(moe_t1), FadeIn(moe_t2), Create(moe_ptr), run_time=1.5)


if __name__ == "__main__":
    meta = render_manim_episode(
        script_path=Path(__file__).resolve(),
        scene_name="Episode01",
        beats=BEATS,
        out_mp4=OUT_MP4,
        contact_png=OUT_CONTACT,
    )
    print(meta)
