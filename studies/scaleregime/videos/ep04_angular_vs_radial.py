"""Episode 4 of SCALEREGIME: Direction vs. Length — Angular Distortion & Post-FFN Norm Invariance."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
from manim import (
    BOLD,
    DEGREES,
    DOWN,
    LEFT,
    ORIGIN,
    RIGHT,
    UP,
    WHITE,
    Arc,
    Arrow,
    Arrow3D,
    Axes,
    Circle,
    Create,
    DashedLine,
    Dot,
    Dot3D,
    FadeIn,
    FadeOut,
    Indicate,
    LaggedStart,
    Line,
    NumberPlane,
    Rectangle,
    ReplacementTransform,
    RoundedRectangle,
    Sphere,
    Square,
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
    GRID_COLOR,
    HAIRLINE,
    MUTED_3B,
    PURPLE_3B,
    RED_3B,
    BeatSpec,
    Scaleregime3DScene,
    cspan,
    fit_width,
    glow_mobject,
    math_text,
    render_manim_episode,
    rspan,
    ui_text,
)

EP_TAG = "EP 04"
EP_TITLE = "Direction vs. Length: Angular Distortion & RMSNorm Invariance"
OUT_MP4 = VIDEOS_DIR / "ep04_angular_vs_radial.mp4"
OUT_CONTACT = VIDEOS_DIR / "contact_ep04.png"

DENSE_DEPTH_CURVES = [
    ("0.6B", 4.16, 2.11, 13.36),
    ("4B", 9.10, 1.38, 48.66),
    ("8B", 8.01, 1.24, 16.58),
    ("14B", 9.51, 1.52, 11.77),
    ("32B", 14.01, 1.32, 7.72),
]

MOE_DEPTH_CURVES = [
    ("OLMoE", 3.10, 1.46, 4.63),
    ("30B-A3B", 9.79, 1.07, 5.42),
    ("30B-Base", 6.59, 1.00, 7.54),
    ("35B-A3B", 3.36, 1.18, 3.34),
]

W4_DISSECTION = [
    ("Q3-0.6B", "dense", 1.0393, 0.4206),
    ("Q3-1.7B", "dense", 1.0252, 0.2987),
    ("Q3-4B", "dense", 0.9220, 0.7396),
    ("Q3-8B", "dense", 0.9672, 0.5601),
    ("Q3-14B", "dense", 0.8890, 0.6867),
    ("Q3-32B", "dense", 0.9402, 0.2709),
    ("OLMoE", "moe", 0.9119, 0.8177),
    ("30B-A3B", "moe", 1.0034, 0.5692),
    ("G4-E4B", "gemma", 1.0290, -0.0058),
    ("G4-26B D", "gemma", 0.9956, -0.0186),
    ("G4-26B M", "gemma", 0.9719, -0.0042),
    ("G4-31B", "gemma", 1.0071, -0.0054),
]

GEMMA4_BLIND_ISO = [
    ("gemma-4-E2B-it", "-0.0005×"),
    ("gemma-4-E4B-it", "-0.0007×"),
    ("gemma-4-31B-it", "-0.0010×"),
    ("gemma-4-26B-A4B (comb.)", "-0.0079×"),
]

BEATS: list[BeatSpec] = [
    BeatSpec(
        id="b1_u_trough",
        spoken=(
            "Across all eleven Qwen three and O L M O E models, basis privilege forms a universal U-shape "
            "across depth: strong in early and late layers, yet plunging near one-x in the middle third. "
            "When ninety percent of middle-layer neurons are zeroed, what geometry actually drives the loss?"
        ),
        subtitle="Universal middle-layer U-trough (11/11 Qwen3 &amp; OLMoE models): what drives loss there?",
        breath=1.2,
    ),
    BeatSpec(
        id="b2_polar",
        spoken=(
            "Take one middle-layer output vector y. Zeroing ninety percent of small neurons produces a pruned "
            "vector that is both shorter and rotated away. In polar coordinates, that error splits cleanly "
            "into two orthogonal parts: radial norm shrinkage, and angular tilt theta."
        ),
        subtitle="Polar decomposition: radial norm shrinkage (‖<b>y</b><sub>pruned</sub>‖ &lt; ‖<b>y</b>‖)  ⊥  angular tilt θ",
        breath=1.3,
    ),
    BeatSpec(
        id="b3_counterfactuals",
        spoken=(
            "Two surgical counterfactuals separate them. Rescaled Native stretches the pruned vector radially "
            "back to y's exact length, leaving pure angular tilt. Isotropic Shrink contracts y straight along "
            "its own ray to the pruned length, leaving pure radial shrinkage."
        ),
        subtitle="Rescaled Native (100% angular, 0% radial)   vs.   Isotropic Shrink (100% radial, θ = 0°)",
        breath=1.3,
    ),
    BeatSpec(
        id="b4_dissection",
        spoken=(
            "Across all fourteen tested models, Rescaled Native preserves eighty-nine to one hundred seven percent "
            "of middle-band pruning loss. Pure radial shrinkage explains roughly a quarter to four-fifths on "
            "Qwen three and O L M O E, and vanishes to zero across every Gemma four model."
        ),
        subtitle="Angular distortion drives 89–107% of middle-band loss (14/14); radial shrinkage vanishes on Gemma 4",
        breath=1.3,
    ),
    BeatSpec(
        id="b5_sphere_3d",
        spoken=(
            "Gemma four places a post-feedforward R M S norm directly after W-down, projecting every write onto "
            "a hypersphere. Any pure radial shrinkage maps straight back onto the exact same point on the sphere, "
            "leaving only angular distortion, a blind zero-parameter prediction confirmed four for four."
        ),
        subtitle="Post-FFN RMSNorm projects <i>c</i>·<b>y</b> onto the exact same sphere point — confirmed blind 4/4",
        breath=1.6,
    ),
]


def _u_curve(e: float, m: float, l: float) -> tuple[np.ndarray, np.ndarray]:
    s1 = np.linspace(0.0, 1.0, 25)
    y1 = np.exp(math.log(e) + (math.log(m) - math.log(e)) * (1.0 - (1.0 - s1) ** 2))
    s2 = np.linspace(0.0, 1.0, 25)[1:]
    y2 = np.exp(math.log(m) + (math.log(l) - math.log(m)) * (s2 ** 2))
    return np.concatenate([s1, 1.0 + s2]), np.concatenate([y1, y2])


class Episode04(Scaleregime3DScene):
    ep_tag = EP_TAG
    ep_title = EP_TITLE
    beats = BEATS

    def construct(self) -> None:
        # ------------------------------------------------------------------
        # Beat 1: Universal U-Shaped Depth Profile
        # ------------------------------------------------------------------
        with self.narrate("b1_u_trough", breath=1.2):
            title = ui_text("Direction vs. Length", size=44, color=WHITE, weight=BOLD).move_to(UP * 0.45)
            sub = ui_text("Series Ep. 04 · Angular Distortion & Post-FFN Norm Invariance", size=21, color=PURPLE_3B).next_to(title, DOWN, buff=0.28)
            self.play(FadeIn(title, shift=UP * 0.12), FadeIn(sub, shift=UP * 0.08), run_time=0.9)
            self.wait(0.8)
            self.play(FadeOut(title), FadeOut(sub), run_time=0.6)

            ax = Axes(
                x_range=[-0.2, 2.2, 1], y_range=[-0.2, 1.85, 0.5],  # log10(BPR)
                x_length=8.8, y_length=4.3,
                axis_config={"stroke_color": HAIRLINE, "include_tip": False},
            ).move_to(LEFT * 0.8 + DOWN * 0.25)

            xt = VGroup(
                ui_text("Early (0–33%)", size=16, color=WHITE, weight=BOLD).next_to(ax.c2p(0, -0.2), DOWN, buff=0.14),
                ui_text("Middle (33–67%)", size=16, color=RED_3B, weight=BOLD).next_to(ax.c2p(1, -0.2), DOWN, buff=0.14),
                ui_text("Late (67–100%)", size=16, color=WHITE, weight=BOLD).next_to(ax.c2p(2, -0.2), DOWN, buff=0.14),
            )
            yt = VGroup(*[
                ui_text(f"{v}×", size=15, color=MUTED_3B).next_to(ax.c2p(-0.2, math.log10(v)), LEFT, buff=0.12)
                for v in (1, 2, 5, 10, 25, 50)
            ])
            y_title = ui_text("Within-Layer BPR (log)", size=18, color=MUTED_3B).next_to(ax.y_axis, UP, buff=0.16).shift(RIGHT * 0.5)

            trough_band = Rectangle(
                width=ax.c2p(1.25, 0)[0] - ax.c2p(0.75, 0)[0],
                height=ax.y_length,
                fill_color=RED_3B, fill_opacity=0.09, stroke_width=0,
            ).move_to([ax.c2p(1.0, 0)[0], ax.get_center()[1], 0])
            null_line = DashedLine(ax.c2p(-0.15, 0), ax.c2p(2.15, 0), color=DIM_3B, stroke_width=1.8)

            d_curves = VGroup()
            for _, e, m, l in DENSE_DEPTH_CURVES:
                xs, ys = _u_curve(e, m, l)
                d_curves.add(ax.plot_line_graph(xs, np.log10(ys), add_vertex_dots=False, line_color=BLUE_3B, stroke_width=2.6))

            m_curves = VGroup()
            for _, e, m, l in MOE_DEPTH_CURVES:
                xs, ys = _u_curve(e, m, l)
                m_curves.add(ax.plot_line_graph(xs, np.log10(ys), add_vertex_dots=False, line_color=GOLD_3B, stroke_width=3.0))

            leg = VGroup(
                VGroup(Line(ORIGIN, RIGHT * 0.45, color=BLUE_3B, stroke_width=3.5), ui_text("Qwen3 Dense", size=17, color=BLUE_3B, weight=BOLD)).arrange(RIGHT, buff=0.14),
                VGroup(Line(ORIGIN, RIGHT * 0.45, color=GOLD_3B, stroke_width=3.5), ui_text("MoE (OLMoE, 30B, 35B)", size=17, color=GOLD_3B, weight=BOLD)).arrange(RIGHT, buff=0.14),
                ui_text("Mid trough: 1.00–2.11×", size=17, color=RED_3B, weight=BOLD),
            ).arrange(DOWN, aligned_edge=LEFT, buff=0.22).move_to(RIGHT * 4.9 + UP * 1.1)

            self.play(Create(ax), FadeIn(xt), FadeIn(yt), FadeIn(y_title), FadeIn(trough_band), Create(null_line), FadeIn(leg), run_time=1.5)
            self.play(LaggedStart(*[Create(c) for c in d_curves], lag_ratio=0.18), run_time=3.0)
            self.play(LaggedStart(*[Create(c) for c in m_curves], lag_ratio=0.18), run_time=2.5)

        self.clear_stage()

        # ------------------------------------------------------------------
        # Beat 2: Polar Geometry of Pruning Error (Radial Shrink vs Angular Tilt)
        # ------------------------------------------------------------------
        with self.narrate("b2_polar", breath=1.3):
            plane = NumberPlane(
                x_range=[-0.4, 2.2, 0.5], y_range=[-0.3, 1.9, 0.5],
                x_length=6.4, y_length=5.0,
                background_line_style={"stroke_color": GRID_COLOR, "stroke_width": 1.0, "stroke_opacity": 0.55},
                axis_config={"stroke_color": HAIRLINE, "stroke_width": 1.8},
            ).move_to(LEFT * 1.6 + DOWN * 0.15)

            r_y, deg_y = 1.85, 22.0
            r_p, deg_p = 1.15, 58.0
            rad_y, rad_p = math.radians(deg_y), math.radians(deg_p)

            c_outer = Arc(radius=(plane.c2p(r_y, 0)[0] - plane.c2p(0, 0)[0]), start_angle=0, angle=85 * DEGREES, arc_center=plane.c2p(0, 0), color=BLUE_3B, stroke_width=1.4, stroke_opacity=0.40)
            c_inner = Arc(radius=(plane.c2p(r_p, 0)[0] - plane.c2p(0, 0)[0]), start_angle=0, angle=85 * DEGREES, arc_center=plane.c2p(0, 0), color=GOLD_3B, stroke_width=1.4, stroke_opacity=0.40)

            y_pt = plane.c2p(r_y * math.cos(rad_y), r_y * math.sin(rad_y))
            p_pt = plane.c2p(r_p * math.cos(rad_p), r_p * math.sin(rad_p))
            r_pt = plane.c2p(r_p * math.cos(rad_y), r_p * math.sin(rad_y))

            y_vec = Arrow(plane.c2p(0, 0), y_pt, buff=0, color=BLUE_3B, stroke_width=5.5)
            y_lbl = math_text("<b>y</b> = <i>W</i><sub>down</sub><b>h</b>", size=26, color=BLUE_3B).next_to(y_pt, RIGHT, buff=0.12)

            p_vec = Arrow(plane.c2p(0, 0), p_pt, buff=0, color=RED_3B, stroke_width=5.5)
            p_lbl = math_text("<b>y</b><sub>pruned</sub>", size=26, color=RED_3B).next_to(p_pt, UP + LEFT, buff=0.10)

            self.play(Create(plane), Create(c_outer), Create(c_inner), Create(y_vec), FadeIn(y_lbl), run_time=1.8)
            self.wait(0.7)
            y_copy = y_vec.copy()
            self.play(ReplacementTransform(y_copy, p_vec), FadeIn(p_lbl), run_time=1.7)
            self.wait(0.7)

            # Decompose: radial shrink segment + angular arc theta
            rad_seg = Line(y_pt, r_pt, color=GOLD_3B, stroke_width=5.5)
            rad_glow = glow_mobject(rad_seg, color=GOLD_3B, width_mult=2.5, opacity=0.30)
            rad_lbl = ui_text("1 · Radial norm shrink", size=20, color=GOLD_3B, weight=BOLD).move_to(RIGHT * 4.1 + UP * 1.1)

            arc_theta = Arc(
                radius=(plane.c2p(r_p, 0)[0] - plane.c2p(0, 0)[0]),
                start_angle=rad_y, angle=(rad_p - rad_y),
                arc_center=plane.c2p(0, 0), color=PURPLE_3B, stroke_width=5.0,
            )
            arc_glow = glow_mobject(arc_theta, color=PURPLE_3B, width_mult=2.5, opacity=0.30)
            theta_sym = math_text("θ", size=28, color=PURPLE_3B).move_to(plane.c2p(0.88 * math.cos(0.5 * (rad_y + rad_p)), 0.88 * math.sin(0.5 * (rad_y + rad_p))))
            ang_lbl = math_text(f"2 · {cspan('Angular tilt θ', PURPLE_3B)} (<i>r</i> ⊥ θ)", size=22, color=PURPLE_3B).move_to(RIGHT * 4.1 + UP * 0.25)

            self.play(Create(rad_glow), FadeIn(rad_lbl), run_time=1.6)
            self.play(Create(arc_glow), FadeIn(theta_sym), FadeIn(ang_lbl), run_time=1.8)

        self.clear_stage()

        # ------------------------------------------------------------------
        # Beat 3: Two Surgical Counterfactual Interventions
        # ------------------------------------------------------------------
        with self.narrate("b3_counterfactuals", breath=1.3):
            def make_polar_panel(title_str: str, sub_str: str, col: str, center_x: float) -> tuple[NumberPlane, VGroup]:
                pl = NumberPlane(
                    x_range=[-0.2, 2.0, 0.5], y_range=[-0.2, 1.8, 0.5],
                    x_length=4.8, y_length=4.2,
                    background_line_style={"stroke_color": GRID_COLOR, "stroke_width": 0.9, "stroke_opacity": 0.5},
                    axis_config={"stroke_color": HAIRLINE, "stroke_width": 1.6},
                ).move_to([center_x, -0.30, 0])
                hdr = ui_text(title_str, size=24, color=col, weight=BOLD).next_to(pl, UP, buff=0.45)
                sub_t = ui_text(sub_str, size=17, color=MUTED_3B).next_to(hdr, DOWN, buff=0.08)
                return pl, VGroup(hdr, sub_t)

            pl_l, h_l = make_polar_panel("Rescaled Native", "Pure angular tilt (‖y‖ restored)", RED_3B, -3.3)
            pl_r, h_r = make_polar_panel("Isotropic Shrink", "Pure radial shrink (θ = 0°)", GOLD_3B, 3.3)

            r_y, r_p = 1.72, 1.05
            rad_y, rad_p = math.radians(22), math.radians(58)

            # Left: stretch y_pruned radially back to r_y
            y_ghost_l = Arrow(pl_l.c2p(0, 0), pl_l.c2p(r_y * math.cos(rad_y), r_y * math.sin(rad_y)), buff=0, color=BLUE_3B, stroke_width=2.5, stroke_opacity=0.45)
            arc_l = Arc(radius=(pl_l.c2p(r_y, 0)[0] - pl_l.c2p(0, 0)[0]), start_angle=0, angle=85 * DEGREES, arc_center=pl_l.c2p(0, 0), color=BLUE_3B, stroke_width=1.4, stroke_opacity=0.4)
            t_stretch = ValueTracker(r_p)
            self.add(t_stretch)
            vec_l = always_redraw(lambda: Arrow(
                pl_l.c2p(0, 0),
                pl_l.c2p(t_stretch.get_value() * math.cos(rad_p), t_stretch.get_value() * math.sin(rad_p)),
                buff=0, color=RED_3B, stroke_width=5.2,
            ))

            # Right: shrink y radially along ray deg_y to r_p
            y_ghost_r = Arrow(pl_r.c2p(0, 0), pl_r.c2p(r_y * math.cos(rad_y), r_y * math.sin(rad_y)), buff=0, color=BLUE_3B, stroke_width=2.5, stroke_opacity=0.45)
            arc_r = Arc(radius=(pl_r.c2p(r_p, 0)[0] - pl_r.c2p(0, 0)[0]), start_angle=0, angle=85 * DEGREES, arc_center=pl_r.c2p(0, 0), color=GOLD_3B, stroke_width=1.4, stroke_opacity=0.45)
            t_shrink = ValueTracker(r_y)
            self.add(t_shrink)
            vec_r = always_redraw(lambda: Arrow(
                pl_r.c2p(0, 0),
                pl_r.c2p(t_shrink.get_value() * math.cos(rad_y), t_shrink.get_value() * math.sin(rad_y)),
                buff=0, color=GOLD_3B, stroke_width=5.2,
            ))

            self.play(Create(pl_l), FadeIn(h_l), Create(y_ghost_l), Create(arc_l), Create(pl_r), FadeIn(h_r), Create(y_ghost_r), Create(arc_r), run_time=1.6)
            self.add(vec_l, vec_r)
            self.play(t_stretch.animate.set_value(r_y), run_time=2.5)
            lbl_res = math_text("<b>y</b><sub>rescaled</sub> (0% radial)", size=20, color=RED_3B).next_to(pl_l.c2p(r_y * math.cos(rad_p), r_y * math.sin(rad_p)), RIGHT, buff=0.10)
            self.play(FadeIn(lbl_res), run_time=0.6)
            self.play(t_shrink.animate.set_value(r_p), run_time=2.5)
            lbl_iso = math_text("<i>c</i>·<b>y</b> (0° tilt)", size=20, color=GOLD_3B).next_to(pl_r.c2p(r_p * math.cos(rad_y), r_p * math.sin(rad_y)), UP, buff=0.16)
            self.play(FadeIn(lbl_iso), run_time=0.6)

        self.clear_stage()

        # ------------------------------------------------------------------
        # Beat 4: 14-Model Middle-Band Dissection Chart
        # ------------------------------------------------------------------
        with self.narrate("b4_dissection", breath=1.3):
            ax = Axes(
                x_range=[-0.6, 12.0, 1], y_range=[-0.15, 1.38, 0.25],
                x_length=11.4, y_length=4.5,
                axis_config={"stroke_color": HAIRLINE, "include_tip": False},
            ).move_to(DOWN * 0.30)

            one_y = ax.c2p(0, 1.0)[1]
            one_line = DashedLine([ax.c2p(-0.5, 1.0)[0], one_y, 0], [ax.c2p(11.8, 1.0)[0], one_y, 0], color=WHITE, stroke_width=1.6)
            zero_y = ax.c2p(0, 0.0)[1]
            zero_line = Line([ax.c2p(-0.5, 0.0)[0], zero_y, 0], [ax.c2p(11.8, 0.0)[0], zero_y, 0], color=HAIRLINE, stroke_width=1.4)

            band_89_107 = Rectangle(
                width=ax.c2p(11.8, 0)[0] - ax.c2p(-0.5, 0)[0],
                height=ax.c2p(0, 1.07)[1] - ax.c2p(0, 0.89)[1],
                fill_color=RED_3B, fill_opacity=0.10, stroke_width=0,
            ).move_to([ax.get_center()[0], 0.5 * (ax.c2p(0, 0.89)[1] + ax.c2p(0, 1.07)[1]), 0])

            resc_bars, iso_bars, x_lbls = VGroup(), VGroup(), VGroup()
            for i, (nm, fam, rv, iv) in enumerate(W4_DISSECTION):
                p0_r = ax.c2p(i - 0.17, 0)
                p1_r = ax.c2p(i - 0.17, rv)
                bh_r = max(0.04, p1_r[1] - p0_r[1])
                br = Rectangle(width=0.28, height=bh_r, fill_color=RED_3B, fill_opacity=0.90, stroke_width=0).move_to([p0_r[0], p0_r[1] + bh_r / 2, 0])
                resc_bars.add(br)

                p0_i = ax.c2p(i + 0.17, 0)
                p1_i = ax.c2p(i + 0.17, iv)
                bh_i = max(0.04, abs(p1_i[1] - p0_i[1]))
                icol = GREEN_3B if fam == "gemma" else GOLD_3B
                bi = Rectangle(width=0.28, height=bh_i, fill_color=icol, fill_opacity=0.92, stroke_width=0)
                bi.move_to([p0_i[0], p0_i[1] + (bh_i / 2 if iv >= 0 else -bh_i / 2), 0])
                iso_bars.add(bi)

                x_lbls.add(ui_text(nm, size=13, color=MUTED_3B).rotate(0.42).next_to(ax.c2p(i, -0.05), DOWN, buff=0.12))

            leg = VGroup(
                VGroup(Square(0.2, fill_color=RED_3B, fill_opacity=0.9, stroke_width=0), ui_text("Rescaled Native (89–107%)", size=17, color=RED_3B, weight=BOLD)).arrange(RIGHT, buff=0.12),
                VGroup(Square(0.2, fill_color=GOLD_3B, fill_opacity=0.9, stroke_width=0), ui_text("Isotropic Shrink (Qwen/OLMoE)", size=17, color=GOLD_3B, weight=BOLD)).arrange(RIGHT, buff=0.12),
                VGroup(Square(0.2, fill_color=GREEN_3B, fill_opacity=0.9, stroke_width=0), ui_text("Gemma 4 Iso ≈ 0", size=17, color=GREEN_3B, weight=BOLD)).arrange(RIGHT, buff=0.12),
            ).arrange(RIGHT, buff=0.45).move_to(UP * 2.82)

            g4_br = VGroup(
                Line(ax.c2p(7.7, 1.14), ax.c2p(11.3, 1.14), color=GREEN_3B, stroke_width=2.0),
                Line(ax.c2p(7.7, 1.09), ax.c2p(7.7, 1.14), color=GREEN_3B, stroke_width=2.0),
                Line(ax.c2p(11.3, 1.09), ax.c2p(11.3, 1.14), color=GREEN_3B, stroke_width=2.0),
            )
            g4_note = ui_text("Gemma 4: Iso / Nat ≈ 0.00", size=17, color=GREEN_3B, weight=BOLD).next_to(g4_br, UP, buff=0.10)

            self.play(Create(ax), FadeIn(band_89_107), Create(one_line), Create(zero_line), FadeIn(leg), FadeIn(x_lbls), run_time=1.4)
            self.play(LaggedStart(*[FadeIn(b, shift=UP * 0.2) for b in resc_bars], lag_ratio=0.06), run_time=2.8)
            self.wait(0.7)
            self.play(LaggedStart(*[FadeIn(b, shift=UP * 0.2) for b in iso_bars], lag_ratio=0.07), Create(g4_br), FadeIn(g4_note), run_time=3.0)

        self.clear_stage()

        # ------------------------------------------------------------------
        # Beat 5: True 3D RMSNorm Sphere + Blind 4/4 Confirmation
        # ------------------------------------------------------------------
        with self.narrate("b5_sphere_3d", breath=1.6):
            r_s = 1.65
            sphere = Sphere(radius=r_s, resolution=(18, 12))
            sphere.set_color(GREEN_3B)
            sphere.set_opacity(0.18)
            wire = Sphere(radius=r_s, resolution=(14, 9))
            wire.set_fill(opacity=0.0).set_stroke(color=GREEN_3B, width=0.8, opacity=0.35)

            u_dir = np.array([0.84, 0.44, 0.32])
            u_dir /= np.linalg.norm(u_dir)
            v_tilt = np.array([-0.22, 0.78, 0.58])
            v_tilt /= np.linalg.norm(v_tilt)

            y_3d = Arrow3D(start=ORIGIN, end=2.55 * u_dir, color=BLUE_3B)
            cy_3d = Arrow3D(start=ORIGIN, end=1.05 * u_dir, color=GOLD_3B)
            z_star = Dot3D(point=r_s * u_dir, color=GREEN_3B, radius=0.11)

            yt_3d = Arrow3D(start=ORIGIN, end=2.25 * v_tilt, color=RED_3B)
            z_tilt = Dot3D(point=r_s * v_tilt, color=RED_3B, radius=0.11)

            norm_lbl = math_text(f"RMSNorm({rspan('<i>c</i>·<b>y</b>', GOLD_3B)}) = RMSNorm({rspan('<b>y</b>', BLUE_3B)})", size=24, color=GREEN_3B).to_corner(UP + LEFT, buff=0.35).shift(DOWN * 0.80)
            tilt_lbl = math_text(f"{rspan('<b>y</b><sub>tilt</sub>', RED_3B)} lands on a different point!", size=22, color=RED_3B).next_to(norm_lbl, DOWN, aligned_edge=LEFT, buff=0.16)
            self.add_fixed_in_frame_mobjects(norm_lbl, tilt_lbl)

            self.move_camera(phi=68 * DEGREES, theta=-48 * DEGREES, run_time=1.0)
            self.begin_ambient_camera_rotation(rate=0.14)
            self.play(Create(wire), FadeIn(sphere), FadeIn(norm_lbl), run_time=1.5)
            self.play(Create(y_3d), Create(cy_3d), run_time=1.5)
            self.play(FadeIn(z_star, scale=1.5), run_time=1.0)
            self.play(Create(yt_3d), FadeIn(z_tilt, scale=1.4), FadeIn(tilt_lbl), run_time=1.6)
            self.wait(1.8)

            # Smoothly reset camera and show Blind 4/4 Confirmation Table
            self.stop_ambient_camera_rotation()
            self.play(FadeOut(wire), FadeOut(sphere), FadeOut(y_3d), FadeOut(cy_3d), FadeOut(z_star), FadeOut(yt_3d), FadeOut(z_tilt), FadeOut(norm_lbl), FadeOut(tilt_lbl), run_time=0.8)
            self.move_camera(phi=0 * DEGREES, theta=-90 * DEGREES, run_time=0.8)

            conf_hdr = ui_text("Blind Prediction Confirmed: 4 / 4 Models (Iso / Nat ≈ 0)", size=28, color=GREEN_3B, weight=BOLD).move_to(UP * 1.9)
            rows_g = VGroup()
            for mname, val_s in GEMMA4_BLIND_ISO:
                card = RoundedRectangle(width=8.6, height=0.66, corner_radius=0.10, fill_color=DARK_CARD, fill_opacity=0.95, stroke_color=HAIRLINE, stroke_width=1.2)
                t_m = ui_text(mname, size=20, color=WHITE, weight=BOLD).move_to(card.get_left() + RIGHT * 2.1)
                t_v = ui_text(val_s, size=22, color=GREEN_3B, weight=BOLD).move_to(card.get_right() + LEFT * 1.3)
                rows_g.add(VGroup(card, t_m, t_v))
            rows_g.arrange(DOWN, buff=0.22).move_to(DOWN * 0.25)
            self.play(FadeIn(conf_hdr), LaggedStart(*[FadeIn(r, shift=UP * 0.12) for r in rows_g], lag_ratio=0.18), run_time=2.5)


if __name__ == "__main__":
    meta = render_manim_episode(
        script_path=Path(__file__).resolve(),
        scene_name="Episode04",
        beats=BEATS,
        out_mp4=OUT_MP4,
        contact_png=OUT_CONTACT,
    )
    print(meta)
