"""Episode 4 of SCALEREGIME: Direction vs. Length — Angular Distortion & Post-FFN Norm Invariance.

Six-beat 3Blue1Brown visual story:
  1. ep04_b1_u_trough            — Bridge from Ep 3; universal U-shaped within-layer BPR trough (11/11 Qwen3 & OLMoE)
  2. ep04_b2_polar_split         — Zoom into one middle-layer output vector y: length (how strongly it shouts) vs direction (what it says)
  3. ep04_b3_counterfactuals     — Two surgical experiments: Rescaled Native (pure direction) vs Isotropic Shrink (pure length)
  4. ep04_b4_3d_rmsnorm_ponder   — Blind prediction on a 3D RMSNorm sphere + silent pause-and-ponder + geometric reveal
  5. ep04_b5_14model_dissection  — 14-model middle-band dissection proving angular tilt drives 89–107% & Gemma 4 Iso collapses to 0
  6. ep04_b6_blind_confirm_hook  — Blind Prediction Confirmed 4/4 readout + bridge to Episode 5 (modularity & causal spillover)
"""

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
    Line3D,
    NumberPlane,
    ParametricFunction,
    Rectangle,
    ReplacementTransform,
    RoundedRectangle,
    Sphere,
    Square,
    ValueTracker,
    VGroup,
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

# Exact verified depth-profile curves (Early, Middle, Late within-layer BPR)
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

# Exact verified middle-band counterfactual dissection (model, family, Rescaled Native / Nat, Isotropic Shrink / Nat)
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

# Exact verified blind-prediction confirmation on all 4 Gemma 4 models
GEMMA4_BLIND_ISO = [
    ("gemma-4-E2B-it", "-0.0005×"),
    ("gemma-4-E4B-it", "-0.0007×"),
    ("gemma-4-31B-it", "-0.0010×"),
    ("gemma-4-26B-A4B (comb.)", "-0.0079×"),
]

BEATS: list[BeatSpec] = [
    BeatSpec(
        id="ep04_b1_u_trough",
        spoken=(
            "Last time we zoomed across full depth. Now let's look inside layers, from early to middle to late. "
            "Basis Privilege Ratio asks how much worse pruning hurts in rotated axes versus native neurons, where one-x means no native advantage. "
            "Across all eleven Qwen three and O L M O E models, a universal U-shape appears: strong early and late, plunging near one-x in the middle. "
            "Zeroing ninety percent still hurts here, yet rotating axes barely worsens it. What geometry is driving the loss?"
        ),
        subtitle="Universal middle-layer U-trough (11/11 Qwen3 &amp; OLMoE): rotating axes barely adds loss — what hurts here?",
        breath=1.0,
    ),
    BeatSpec(
        id="ep04_b2_polar_split",
        spoken=(
            "Zoom into a single middle layer and watch one M L P output arrow, y. "
            "When we zero ninety percent of its smallest neurons, the pruned arrow changes in two clear ways: it becomes noticeably shorter, and it tilts to a new angle. "
            "Any change to a vector splits cleanly into just two independent pieces: changing its length — how strongly it shouts — and changing its direction — what it says. "
            "Radial shrinkage along the ray, and angular tilt theta."
        ),
        subtitle="Polar split: length shrinkage (‖<b>y</b><sub>pruned</sub>‖ &lt; ‖<b>y</b>‖)  ⊥  direction tilt (θ)",
        breath=1.1,
    ),
    BeatSpec(
        id="ep04_b3_counterfactuals",
        spoken=(
            "To learn which piece drives the damage, we split them into two surgical experiments. "
            "On the left, Rescaled Native: we stretch the pruned arrow straight outward back onto y's exact circle — zero length error, one hundred percent direction tilt. "
            "On the right, Isotropic Shrink: we contract the original arrow y straight inward along its own ray to the pruned length — zero angle error, one hundred percent length shrink."
        ),
        subtitle="Rescaled Native (0% length error, 100% angle θ)   vs.   Isotropic Shrink (100% length shrink, θ = 0°)",
        breath=1.1,
    ),
    BeatSpec(
        id="ep04_b4_3d_rmsnorm_ponder",
        spoken=(
            "Before we check any results, let's make a blind geometric prediction. "
            "Gemma four adds one clean architectural step: right after every M L P outputs y, it applies a Post-F F N R M S Norm, which simply divides every vector by its own length, projecting it onto a fixed-radius sphere. "
            "Look at the blue vector y and the shorter gold vector c times y along the exact same ray. Where do both vectors land on that sphere?"
        ),
        subtitle="Gemma 4 adds Post-FFN RMSNorm (<b>y</b> ↦ <b>y</b> / RMS(<b>y</b>)): predict where <b>y</b> and <i>c</i>·<b>y</b> land!",
        breath=0.35,
    ),
    BeatSpec(
        id="ep04_b4_3d_rmsnorm_reveal",
        spoken=(
            "They snap onto the exact same glowing point on the sphere! "
            "Because dividing by length erases radial scaling completely, pure length shrinkage must have zero effect on Gemma four. "
            "Only an angularly tilted vector lands somewhere else on the sphere — so direction error survives intact."
        ),
        subtitle="RMSNorm(<i>c</i>·<b>y</b>) = RMSNorm(<b>y</b>) → pure length shrink vanishes; angular tilt θ survives on the sphere",
        breath=1.1,
    ),
    BeatSpec(
        id="ep04_b5_14model_dissection",
        spoken=(
            "Now let's test that prediction across fourteen models. "
            "Watch the red bars: Rescaled Native — pure direction error — lands inside eighty-nine to one hundred seven percent of pruning loss on every model. "
            "Next, the gold bars: pure length shrink still explains twenty-seven to eighty-two percent on Qwen three and O L M O E, which lack post-F F N norm. "
            "And on Gemma four? Every green bar collapses to zero."
        ),
        subtitle="14/14 models: pure direction drives 89–107% of loss; pure length hits 27–82% (no norm) vs. 0.00× (Gemma 4)",
        breath=1.1,
    ),
    BeatSpec(
        id="ep04_b6_blind_confirm_hook",
        spoken=(
            "Four out of four Gemma four models nail our blind, zero-parameter geometric prediction to within a fraction of one percent. "
            "We now have a complete geometric map of static sparsity inside layers. "
            "That leads to our final, biggest question: if ninety percent of neurons sit silent on any token, does that mean circuits inside a transformer are truly modular?"
        ),
        subtitle="Blind prediction confirmed 4/4 (|Iso / Nat| &lt; 0.008×)   ·   Next: Ep 05 — Sparsity vs. Circuit Modularity",
        breath=1.4,
    ),
]


def _u_curve(e: float, m: float, l: float) -> tuple[np.ndarray, np.ndarray]:
    s1 = np.linspace(0.0, 1.0, 25)
    y1 = np.exp(math.log(e) + (math.log(m) - math.log(e)) * (1.0 - (1.0 - s1) ** 2))
    s2 = np.linspace(0.0, 1.0, 25)[1:]
    y2 = np.exp(math.log(m) + (math.log(l) - math.log(m)) * (s2 ** 2))
    return np.concatenate([s1, 1.0 + s2]), np.concatenate([y1, y2])


def _slerp_arc(u: np.ndarray, v: np.ndarray, radius: float, color: str, stroke_width: float = 5.0) -> ParametricFunction:
    u_n = u / np.linalg.norm(u)
    v_n = v / np.linalg.norm(v)
    omega = math.acos(float(np.clip(np.dot(u_n, v_n), -1.0, 1.0)))
    sin_om = max(1e-6, math.sin(omega))
    return ParametricFunction(
        lambda t: radius * (math.sin((1.0 - t) * omega) * u_n + math.sin(t * omega) * v_n) / sin_om,
        t_range=[0.0, 1.0],
        color=color,
        stroke_width=stroke_width,
    )


def _make_card(
    width: float,
    height: float,
    stroke_color: str = HAIRLINE,
    stroke_width: float = 1.4,
    fill_opacity: float = 0.94,
) -> RoundedRectangle:
    return RoundedRectangle(
        width=width,
        height=height,
        corner_radius=0.12,
        fill_color=DARK_CARD,
        fill_opacity=fill_opacity,
        stroke_color=stroke_color,
        stroke_width=stroke_width,
    )


class Episode04(Scaleregime3DScene):
    ep_tag = EP_TAG
    ep_title = EP_TITLE
    beats = BEATS

    def construct(self) -> None:
        # ------------------------------------------------------------------
        # Beat 1: Bridge from Ep 3 + Universal U-Shaped Depth Profile
        # ------------------------------------------------------------------
        focus_dot: Dot | None = None
        with self.narrate("ep04_b1_u_trough", breath=0.55):
            title = ui_text("Direction vs. Length", size=44, color=WHITE, weight=BOLD).move_to(UP * 0.42)
            sub = ui_text(
                "Episode 04 · What Actually Hurts When You Prune Middle Layers?",
                size=21,
                color=PURPLE_3B,
            ).next_to(title, DOWN, buff=0.28)
            self.play(FadeIn(title, shift=UP * 0.12), FadeIn(sub, shift=UP * 0.08), run_time=0.85)
            self.wait(0.85)
            self.play(FadeOut(title), FadeOut(sub), run_time=0.55)

            # Axes positioned cleanly inside x in [-5.8, +2.6], y in [-2.15, +2.05]
            ax = Axes(
                x_range=[-0.22, 2.22, 1],
                y_range=[-0.18, 1.82, 0.5],  # log10(BPR)
                x_length=7.7,
                y_length=4.1,
                axis_config={"stroke_color": HAIRLINE, "include_tip": False, "stroke_width": 1.8},
            ).move_to([-1.25, -0.02, 0.0])

            y_title = ui_text("Within-Layer BPR (log scale)", size=18, color=WHITE, weight=BOLD)
            y_def = ui_text("rotated loss ÷ native loss", size=14, color=MUTED_3B)
            y_hdr = VGroup(y_title, y_def).arrange(RIGHT, buff=0.20, aligned_edge=DOWN)
            y_hdr.next_to(ax.y_axis.get_top(), UP, buff=0.22).align_to(ax.y_axis, LEFT).shift(RIGHT * 0.05)

            yt = VGroup(*[
                ui_text(f"{v}×", size=14, color=MUTED_3B).next_to(ax.c2p(-0.22, math.log10(v)), LEFT, buff=0.12)
                for v in (1, 2, 5, 10, 25, 50)
            ])

            # Subtle horizontal guide lines
            y_guides = VGroup(*[
                Line(
                    ax.c2p(-0.20, math.log10(v)),
                    ax.c2p(2.20, math.log10(v)),
                    stroke_color=GRID_COLOR,
                    stroke_width=0.9,
                    stroke_opacity=0.65,
                )
                for v in (2, 5, 10, 25, 50)
            ])

            xt_main = VGroup(
                ui_text("Early (0–33%)", size=15, color=WHITE, weight=BOLD).next_to(ax.c2p(0.0, -0.18), DOWN, buff=0.14),
                ui_text("Middle (33–67%)", size=15, color=RED_3B, weight=BOLD).next_to(ax.c2p(1.0, -0.18), DOWN, buff=0.14),
                ui_text("Late (67–100%)", size=15, color=WHITE, weight=BOLD).next_to(ax.c2p(2.0, -0.18), DOWN, buff=0.14),
            )
            xt_roles = VGroup(
                ui_text("reads input tokens", size=13, color=MUTED_3B).next_to(xt_main[0], DOWN, buff=0.07),
                ui_text("trough: 1.00–2.11×", size=13, color=RED_3B).next_to(xt_main[1], DOWN, buff=0.07),
                ui_text("writes output vocab", size=13, color=MUTED_3B).next_to(xt_main[2], DOWN, buff=0.07),
            )

            trough_band = Rectangle(
                width=ax.c2p(1.26, 0)[0] - ax.c2p(0.74, 0)[0],
                height=ax.y_length,
                fill_color=RED_3B,
                fill_opacity=0.10,
                stroke_width=0,
            ).move_to([ax.c2p(1.0, 0)[0], ax.get_center()[1], 0.0])

            null_line = DashedLine(
                ax.c2p(-0.20, 0.0),
                ax.c2p(2.20, 0.0),
                color=DIM_3B,
                stroke_width=1.8,
                dash_length=0.12,
            )

            d_curves = VGroup()
            mid_dots = VGroup()
            for _, e, m, l in DENSE_DEPTH_CURVES:
                xs, ys = _u_curve(e, m, l)
                d_curves.add(ax.plot_line_graph(xs, np.log10(ys), add_vertex_dots=False, line_color=BLUE_3B, stroke_width=2.6))
                mid_dots.add(Dot(ax.c2p(1.0, math.log10(m)), radius=0.045, color=BLUE_3B))

            m_curves = VGroup()
            for _, e, m, l in MOE_DEPTH_CURVES:
                xs, ys = _u_curve(e, m, l)
                m_curves.add(ax.plot_line_graph(xs, np.log10(ys), add_vertex_dots=False, line_color=GOLD_3B, stroke_width=2.9))
                mid_dots.add(Dot(ax.c2p(1.0, math.log10(m)), radius=0.045, color=GOLD_3B))

            # Right-hand legend card (x in [2.95, 6.05], y in [0.15, 2.25])
            leg_card = _make_card(width=3.15, height=2.05, stroke_color=HAIRLINE).move_to([4.50, 1.15, 0.0])
            leg_rows = VGroup(
                VGroup(
                    Line(ORIGIN, RIGHT * 0.36, color=BLUE_3B, stroke_width=3.5),
                    ui_text("Qwen3 Dense", size=15, color=BLUE_3B, weight=BOLD),
                ).arrange(RIGHT, buff=0.12),
                VGroup(
                    Line(ORIGIN, RIGHT * 0.36, color=GOLD_3B, stroke_width=3.5),
                    ui_text("MoE (OLMoE, 30B, 35B)", size=14, color=GOLD_3B, weight=BOLD),
                ).arrange(RIGHT, buff=0.12),
                VGroup(
                    DashedLine(ORIGIN, RIGHT * 0.36, color=DIM_3B, stroke_width=2.0, dash_length=0.08),
                    ui_text("1.0× = no axis edge", size=14, color=MUTED_3B),
                ).arrange(RIGHT, buff=0.12),
                ui_text("Middle: 1.00–2.11×", size=15, color=RED_3B, weight=BOLD),
            ).arrange(DOWN, aligned_edge=LEFT, buff=0.18).move_to(leg_card)
            fit_width(leg_rows, 2.85)
            leg_group = VGroup(leg_card, leg_rows)

            # Bottom-right puzzle callout card (x in [2.95, 6.05], y in [-2.05, -0.25])
            puz_card = _make_card(width=3.15, height=1.72, stroke_color=RED_3B, stroke_width=1.5).move_to([4.50, -1.15, 0.0])
            puz_hdr = ui_text("THE MIDDLE-LAYER PUZZLE", size=13, color=RED_3B, weight=BOLD)
            puz_body = VGroup(
                ui_text("Zeroing 90% still hurts,", size=14, color=WHITE),
                ui_text("yet rotating axes barely", size=14, color=WHITE),
                ui_text("makes it worse. Why?", size=14, color=GOLD_3B, weight=BOLD),
            ).arrange(DOWN, aligned_edge=LEFT, buff=0.08)
            puz_txt = VGroup(puz_hdr, puz_body).arrange(DOWN, aligned_edge=LEFT, buff=0.14).move_to(puz_card)
            fit_width(puz_txt, 2.85)
            puz_group = VGroup(puz_card, puz_txt)

            self.play(
                Create(ax),
                FadeIn(y_guides),
                FadeIn(y_hdr),
                FadeIn(yt),
                FadeIn(xt_main),
                FadeIn(trough_band),
                Create(null_line),
                FadeIn(leg_group),
                run_time=1.6,
            )
            self.play(LaggedStart(*[Create(c) for c in d_curves], lag_ratio=0.16), run_time=3.2)
            self.play(
                LaggedStart(*[Create(c) for c in m_curves], lag_ratio=0.16),
                FadeIn(xt_roles),
                FadeIn(mid_dots),
                run_time=2.8,
            )

            # Focus spotlight on one middle-layer point for visual continuity into Beat 2
            focus_dot = Dot(ax.c2p(1.0, math.log10(1.38)), radius=0.09, color=BLUE_3B)
            focus_ring = Circle(radius=0.22, color=BLUE_3B, stroke_width=2.5).move_to(focus_dot)
            self.play(
                FadeIn(puz_group, shift=UP * 0.12),
                FadeIn(focus_dot, scale=1.4),
                Create(focus_ring),
                run_time=1.3,
            )
            self.play(Indicate(trough_band, color=RED_3B, scale_factor=1.02), run_time=1.0)
            self.play(FadeOut(focus_ring), run_time=0.4)

        self.clear_stage(focus_dot, run_time=0.6)

        # ------------------------------------------------------------------
        # Beat 2: Zoom into ONE Middle-Layer Output Vector y (Polar Split)
        # ------------------------------------------------------------------
        # Exact 1:1 isotropic scale: x_unit == y_unit == 2.35
        b2_unit = 2.35
        plane = NumberPlane(
            x_range=[-0.3, 2.2, 0.5],
            y_range=[-0.2, 1.9, 0.5],
            x_length=2.5 * b2_unit,
            y_length=2.1 * b2_unit,
            background_line_style={"stroke_color": GRID_COLOR, "stroke_width": 1.0, "stroke_opacity": 0.60},
            axis_config={"stroke_color": HAIRLINE, "stroke_width": 1.8},
        ).move_to([-2.40, 0.10, 0.0])

        origin_pt = plane.c2p(0.0, 0.0)
        r_y, deg_y = 1.82, 20.0
        r_p, deg_p = 1.12, 59.0
        rad_y, rad_p = math.radians(deg_y), math.radians(deg_p)

        y_pt = plane.c2p(r_y * math.cos(rad_y), r_y * math.sin(rad_y))
        p_pt = plane.c2p(r_p * math.cos(rad_p), r_p * math.sin(rad_p))
        r_pt = plane.c2p(r_p * math.cos(rad_y), r_p * math.sin(rad_y))

        with self.narrate("ep04_b2_polar_split", breath=0.65):
            # Continuity: glide the middle-layer dot directly to the polar origin
            self.play(focus_dot.animate.move_to(origin_pt).scale(0.85), Create(plane), run_time=1.1)

            c_outer = Arc(
                radius=r_y * b2_unit,
                start_angle=0.0,
                angle=84 * DEGREES,
                arc_center=origin_pt,
                color=BLUE_3B,
                stroke_width=1.5,
                stroke_opacity=0.42,
            )
            c_inner = Arc(
                radius=r_p * b2_unit,
                start_angle=0.0,
                angle=84 * DEGREES,
                arc_center=origin_pt,
                color=GOLD_3B,
                stroke_width=1.5,
                stroke_opacity=0.45,
            )

            y_vec = Arrow(origin_pt, y_pt, buff=0, color=BLUE_3B, stroke_width=5.5, max_tip_length_to_length_ratio=0.14)
            y_lbl = math_text("<b>y</b> = <i>W</i><sub>down</sub><b>h</b>", size=24, color=BLUE_3B)
            y_lbl.next_to(y_pt, DOWN + RIGHT, buff=0.10).shift(LEFT * 0.25)

            self.play(Create(c_outer), Create(y_vec), FadeIn(y_lbl), run_time=1.5)
            self.wait(0.6)

            # Prune 90% of neurons -> morph copy of y into y_pruned (shorter + tilted)
            prune_tag = ui_text("zero 90% smallest neurons", size=15, color=RED_3B, weight=BOLD)
            prune_pill = RoundedRectangle(
                width=prune_tag.width + 0.36,
                height=0.38,
                corner_radius=0.09,
                fill_color=DARK_CARD,
                fill_opacity=0.92,
                stroke_color=RED_3B,
                stroke_width=1.2,
            )
            prune_tag.move_to(prune_pill)
            prune_badge = VGroup(prune_pill, prune_tag).move_to([plane.get_center()[0] + 0.2, 2.74, 0.0])

            p_vec = Arrow(origin_pt, p_pt, buff=0, color=RED_3B, stroke_width=5.5, max_tip_length_to_length_ratio=0.18)
            p_lbl = math_text("<b>y</b><sub>pruned</sub>", size=24, color=RED_3B).next_to(p_pt, UP, buff=0.16).shift(LEFT * 0.14)

            y_copy = y_vec.copy()
            self.play(FadeIn(prune_badge, shift=DOWN * 0.08), Create(c_inner), run_time=0.7)
            self.play(ReplacementTransform(y_copy, p_vec), FadeIn(p_lbl), run_time=1.8)
            self.wait(0.8)

            # Piece 1: Radial shrink along y's ray (Gold)
            rad_seg = Line(y_pt, r_pt, color=GOLD_3B, stroke_width=6.0)
            rad_glow = glow_mobject(rad_seg, color=GOLD_3B, width_mult=2.5, opacity=0.32)
            mid_dot = Dot(r_pt, radius=0.075, color=GOLD_3B)
            rad_inline = ui_text("shorter", size=14, color=GOLD_3B, weight=BOLD).next_to(rad_seg, DOWN, buff=0.14).shift(RIGHT * 0.10)

            card1 = _make_card(width=4.65, height=1.78, stroke_color=GOLD_3B, stroke_width=1.6).move_to([3.65, 1.12, 0.0])
            c1_t = ui_text("1 · Length (Radial Shrink)", size=19, color=GOLD_3B, weight=BOLD)
            c1_p = ui_text("“How strongly it shouts”", size=18, color=WHITE)
            c1_m = math_text("‖<b>y</b><sub>pruned</sub>‖ &lt; ‖<b>y</b>‖", size=20, color=MUTED_3B)
            c1_col = VGroup(c1_t, c1_p, c1_m).arrange(DOWN, aligned_edge=LEFT, buff=0.14).move_to(card1)
            fit_width(c1_col, 4.25)
            card1_g = VGroup(card1, c1_col)

            self.play(Create(rad_glow), FadeIn(mid_dot, scale=1.3), FadeIn(rad_inline), FadeIn(card1_g, shift=LEFT * 0.15), run_time=1.8)
            self.wait(0.8)

            # Piece 2: Angular tilt theta (Purple)
            arc_theta = Arc(
                radius=r_p * b2_unit,
                start_angle=rad_y,
                angle=(rad_p - rad_y),
                arc_center=origin_pt,
                color=PURPLE_3B,
                stroke_width=5.5,
            )
            arc_glow = glow_mobject(arc_theta, color=PURPLE_3B, width_mult=2.5, opacity=0.34)
            theta_sym = math_text("θ", size=28, color=PURPLE_3B).move_to(
                plane.c2p(0.80 * math.cos(0.5 * (rad_y + rad_p)), 0.80 * math.sin(0.5 * (rad_y + rad_p)))
            )

            card2 = _make_card(width=4.65, height=1.78, stroke_color=PURPLE_3B, stroke_width=1.6).move_to([3.65, -0.98, 0.0])
            c2_t = ui_text("2 · Direction (Angular Tilt θ)", size=19, color=PURPLE_3B, weight=BOLD)
            c2_p = ui_text("“What it says”", size=18, color=WHITE)
            c2_m = math_text("direction tilt θ  (independent of length)", size=17, color=MUTED_3B)
            c2_col = VGroup(c2_t, c2_p, c2_m).arrange(DOWN, aligned_edge=LEFT, buff=0.14).move_to(card2)
            fit_width(c2_col, 4.25)
            card2_g = VGroup(card2, c2_col)

            self.play(Create(arc_glow), FadeIn(theta_sym), FadeIn(card2_g, shift=LEFT * 0.15), run_time=1.9)

        self.clear_stage(run_time=0.55)

        # ------------------------------------------------------------------
        # Beat 3: Two Surgical Side-by-Side Counterfactual Experiments
        # ------------------------------------------------------------------
        with self.narrate("ep04_b3_counterfactuals", breath=0.65):
            b3_unit = 1.95

            def make_polar_panel(title_str: str, sub_str: str, col: str, center_x: float) -> tuple[NumberPlane, VGroup]:
                pl = NumberPlane(
                    x_range=[-0.2, 2.0, 0.5],
                    y_range=[-0.2, 1.75, 0.5],
                    x_length=2.2 * b3_unit,
                    y_length=1.95 * b3_unit,
                    background_line_style={"stroke_color": GRID_COLOR, "stroke_width": 0.9, "stroke_opacity": 0.55},
                    axis_config={"stroke_color": HAIRLINE, "stroke_width": 1.6},
                ).move_to([center_x, -0.04, 0.0])
                hdr = ui_text(title_str, size=23, color=col, weight=BOLD).move_to([center_x, 2.58, 0.0])
                sub_t = ui_text(sub_str, size=16, color=WHITE).move_to([center_x, 2.18, 0.0])
                return pl, VGroup(hdr, sub_t)

            pl_l, h_l = make_polar_panel("Rescaled Native", "Pure Direction Error", RED_3B, -3.22)
            pl_r, h_r = make_polar_panel("Isotropic Shrink", "Pure Length Error", GOLD_3B, 3.22)
            divider = Line([0.0, -2.55, 0.0], [0.0, 2.68, 0.0], stroke_color=HAIRLINE, stroke_width=1.2, stroke_opacity=0.65)

            r_y3, r_p3 = 1.66, 1.00
            rad_y3, rad_p3 = math.radians(22.0), math.radians(58.0)

            o_l = pl_l.c2p(0.0, 0.0)
            o_r = pl_r.c2p(0.0, 0.0)

            # Left panel: Rescaled Native (stretch y_pruned outward onto y's exact outer circle)
            y_ghost_l = Arrow(
                o_l, pl_l.c2p(r_y3 * math.cos(rad_y3), r_y3 * math.sin(rad_y3)),
                buff=0, color=BLUE_3B, stroke_width=2.8, stroke_opacity=0.55,
            )
            y_ghost_l_lbl = math_text("<b>y</b>", size=20, color=BLUE_3B).next_to(
                pl_l.c2p(r_y3 * math.cos(rad_y3), r_y3 * math.sin(rad_y3)), DOWN + RIGHT, buff=0.06
            )
            arc_l_outer = Arc(radius=r_y3 * b3_unit, start_angle=0, angle=84 * DEGREES, arc_center=o_l, color=BLUE_3B, stroke_width=1.6, stroke_opacity=0.48)
            arc_l_inner = Arc(radius=r_p3 * b3_unit, start_angle=0, angle=84 * DEGREES, arc_center=o_l, color=DIM_3B, stroke_width=1.2, stroke_opacity=0.40)
            theta_l = Arc(radius=0.68 * b3_unit, start_angle=rad_y3, angle=(rad_p3 - rad_y3), arc_center=o_l, color=PURPLE_3B, stroke_width=3.5)
            theta_l_lbl = math_text("θ", size=22, color=PURPLE_3B).move_to(
                pl_l.c2p(0.47 * math.cos(0.5 * (rad_y3 + rad_p3)), 0.47 * math.sin(0.5 * (rad_y3 + rad_p3)))
            )

            t_stretch = ValueTracker(r_p3)
            self.add(t_stretch)
            vec_l = always_redraw(lambda: Arrow(
                o_l,
                pl_l.c2p(t_stretch.get_value() * math.cos(rad_p3), t_stretch.get_value() * math.sin(rad_p3)),
                buff=0, color=RED_3B, stroke_width=5.2,
            ))

            # Right panel: Isotropic Shrink (contract y inward along its own ray to r_p3)
            y_ghost_r = Arrow(
                o_r, pl_r.c2p(r_y3 * math.cos(rad_y3), r_y3 * math.sin(rad_y3)),
                buff=0, color=BLUE_3B, stroke_width=2.8, stroke_opacity=0.55,
            )
            y_ghost_r_lbl = math_text("<b>y</b>", size=20, color=BLUE_3B).next_to(
                pl_r.c2p(r_y3 * math.cos(rad_y3), r_y3 * math.sin(rad_y3)), RIGHT, buff=0.08
            )
            arc_r_outer = Arc(radius=r_y3 * b3_unit, start_angle=0, angle=84 * DEGREES, arc_center=o_r, color=BLUE_3B, stroke_width=1.3, stroke_opacity=0.38)
            arc_r_inner = Arc(radius=r_p3 * b3_unit, start_angle=0, angle=84 * DEGREES, arc_center=o_r, color=GOLD_3B, stroke_width=1.6, stroke_opacity=0.55)

            t_shrink = ValueTracker(r_y3)
            self.add(t_shrink)
            vec_r = always_redraw(lambda: Arrow(
                o_r,
                pl_r.c2p(t_shrink.get_value() * math.cos(rad_y3), t_shrink.get_value() * math.sin(rad_y3)),
                buff=0, color=GOLD_3B, stroke_width=5.2,
            ))

            # Bottom status pills (y = -2.38, bottom edge >= -2.60)
            def make_pill(markup: str, col: str, cx: float) -> VGroup:
                t = math_text(markup, size=16, color=WHITE)
                bg = RoundedRectangle(
                    width=max(4.7, t.width + 0.44),
                    height=0.44,
                    corner_radius=0.10,
                    fill_color=DARK_CARD,
                    fill_opacity=0.95,
                    stroke_color=col,
                    stroke_width=1.4,
                )
                t.move_to(bg)
                return VGroup(bg, t).move_to([cx, -2.38, 0.0])

            pill_l = make_pill(f"{cspan('0% length error', BLUE_3B)}  ·  {cspan('100% angle tilt θ', RED_3B)}", RED_3B, -3.22)
            pill_r = make_pill(f"{cspan('100% length shrink', GOLD_3B)}  ·  {cspan('θ = 0° angle error', GREEN_3B)}", GOLD_3B, 3.22)

            self.play(
                Create(pl_l), FadeIn(h_l), Create(y_ghost_l), FadeIn(y_ghost_l_lbl),
                Create(arc_l_outer), Create(arc_l_inner), Create(theta_l), FadeIn(theta_l_lbl),
                Create(divider),
                Create(pl_r), FadeIn(h_r), Create(y_ghost_r), FadeIn(y_ghost_r_lbl),
                Create(arc_r_outer), Create(arc_r_inner),
                run_time=1.8,
            )
            self.add(vec_l, vec_r)
            self.wait(0.6)

            # Animate Left stretch first
            self.play(t_stretch.animate.set_value(r_y3), run_time=2.6)
            hit_l = Dot(pl_l.c2p(r_y3 * math.cos(rad_p3), r_y3 * math.sin(rad_p3)), radius=0.075, color=RED_3B)
            lbl_res = math_text("<b>y</b><sub>rescaled</sub>", size=20, color=RED_3B).next_to(hit_l, RIGHT, buff=0.12)
            self.play(FadeIn(hit_l, scale=1.5), FadeIn(lbl_res), FadeIn(pill_l, shift=UP * 0.08), run_time=0.9)

            # Animate Right shrink next
            self.play(t_shrink.animate.set_value(r_p3), run_time=2.6)
            hit_r = Dot(pl_r.c2p(r_p3 * math.cos(rad_y3), r_p3 * math.sin(rad_y3)), radius=0.075, color=GOLD_3B)
            lbl_iso = math_text("<i>c</i> · <b>y</b>", size=21, color=GOLD_3B).next_to(hit_r, UP + LEFT, buff=0.10)
            self.play(FadeIn(hit_r, scale=1.5), FadeIn(lbl_iso), FadeIn(pill_r, shift=UP * 0.08), run_time=0.9)

        self.clear_stage(run_time=0.55)

        # ------------------------------------------------------------------
        # Beat 4: 3D RMSNorm Hypersphere — Blind Prediction + Pause-and-Ponder
        # ------------------------------------------------------------------
        r_s = 1.45
        sphere = Sphere(radius=r_s, resolution=(12, 8))
        sphere.set_color(GREEN_3B)
        sphere.set_opacity(0.16)

        # Clean glowing equator & meridian great-circle rings (crisp 3D silhouette + fast Cairo render)
        eq_ring = Circle(radius=r_s, color=GREEN_3B, stroke_width=1.6, stroke_opacity=0.48)
        mer_x = Circle(radius=r_s, color=GREEN_3B, stroke_width=1.3, stroke_opacity=0.34).rotate(90 * DEGREES, axis=RIGHT)
        mer_y = Circle(radius=r_s, color=GREEN_3B, stroke_width=1.3, stroke_opacity=0.34).rotate(90 * DEGREES, axis=UP)
        sphere_rings = VGroup(eq_ring, mer_x, mer_y)
        origin_3d = Dot3D(point=ORIGIN, color=WHITE, radius=0.06, resolution=(8, 6))

        # Side-profile 3D unit vectors that stay cleanly visible (never foreshortened!) across theta in [-48°, -105°]
        u_dir = np.array([0.74, 0.36, 0.56], dtype=float)
        u_dir /= np.linalg.norm(u_dir)
        v_tilt = np.array([-0.42, 0.14, 0.897], dtype=float)
        v_tilt /= np.linalg.norm(v_tilt)

        y_tip = 2.25 * u_dir
        cy_tip = 0.88 * u_dir
        z_star_pt = r_s * u_dir
        yt_tip = 2.10 * v_tilt
        z_tilt_pt = r_s * v_tilt

        ray_guide = Line3D(start=ORIGIN, end=2.40 * u_dir, color=WHITE, thickness=0.008, resolution=6)
        ray_guide.set_opacity(0.38)
        y_3d = Arrow3D(start=ORIGIN, end=y_tip, color=BLUE_3B, thickness=0.024, height=0.22, base_radius=0.075, resolution=8)
        cy_3d = Arrow3D(start=ORIGIN, end=cy_tip, color=GOLD_3B, thickness=0.032, height=0.20, base_radius=0.082, resolution=8)

        # 2D intro schematic shown flat BEFORE tilting into 3D (explains Gemma 4 Post-FFN RMSNorm clearly!)
        arch_hdr = ui_text("Before Seeing Any Results: A Blind Prediction on Gemma 4", size=24, color=GOLD_3B, weight=BOLD).move_to([0.0, 2.25, 0.0])
        mlp_box = _make_card(width=2.55, height=1.20, stroke_color=BLUE_3B, stroke_width=1.6).move_to([-4.15, 0.35, 0.0])
        mlp_txt = VGroup(
            ui_text("MLP Layer", size=18, color=BLUE_3B, weight=BOLD),
            math_text("<b>y</b> = <i>W</i><sub>down</sub><b>h</b>", size=19, color=WHITE),
        ).arrange(DOWN, buff=0.14).move_to(mlp_box)
        arr_1 = Arrow([-2.78, 0.35, 0.0], [-1.72, 0.35, 0.0], buff=0, color=BLUE_3B, stroke_width=4.0)
        arr_1_lbl = math_text("<b>y</b>", size=20, color=BLUE_3B).next_to(arr_1, UP, buff=0.10)

        norm_box = _make_card(width=3.55, height=1.42, stroke_color=GREEN_3B, stroke_width=2.0).move_to([0.12, 0.35, 0.0])
        norm_txt = VGroup(
            ui_text("Post-FFN RMSNorm", size=19, color=GREEN_3B, weight=BOLD),
            math_text("<b>y</b>  ↦  <b>y</b> / RMS(<b>y</b>)", size=20, color=WHITE),
            ui_text("divides by vector length", size=14, color=MUTED_3B),
        ).arrange(DOWN, buff=0.10).move_to(norm_box)

        arr_2 = Arrow([1.98, 0.35, 0.0], [3.04, 0.35, 0.0], buff=0, color=GREEN_3B, stroke_width=4.0)
        sph_box = _make_card(width=2.75, height=1.20, stroke_color=GREEN_3B, stroke_width=1.6).move_to([4.50, 0.35, 0.0])
        sph_txt = VGroup(
            ui_text("Fixed Sphere", size=18, color=GREEN_3B, weight=BOLD),
            ui_text("constant radius", size=15, color=WHITE),
        ).arrange(DOWN, buff=0.12).move_to(sph_box)
        arch_note = ui_text("Qwen3 & OLMoE have NO Post-FFN RMSNorm — Gemma 4 adds it after every MLP.", size=17, color=MUTED_3B).move_to([0.0, -1.25, 0.0])
        arch_group = VGroup(arch_hdr, mlp_box, mlp_txt, arr_1, arr_1_lbl, norm_box, norm_txt, arr_2, sph_box, sph_txt, arch_note)

        # Fixed-in-frame wing cards tucked to |x| in [2.90, 6.14] — guaranteed >0.64 margin from all 3D arrows, and y <= 2.28 below ponder badge
        g4_card = _make_card(width=3.24, height=1.74, stroke_color=GREEN_3B, stroke_width=1.5).move_to([-4.52, 1.38, 0.0])
        g4_t = ui_text("Gemma 4: Post-FFN RMSNorm", size=15, color=GREEN_3B, weight=BOLD)
        g4_p1 = ui_text("Divides every MLP output", size=14, color=WHITE)
        g4_p2 = ui_text("by its own length → sphere", size=14, color=WHITE)
        g4_eq = math_text("<b>y</b>  ↦  <b>y</b> / RMS(<b>y</b>)", size=17, color=GREEN_3B)
        g4_col = VGroup(g4_t, g4_p1, g4_p2, g4_eq).arrange(DOWN, aligned_edge=LEFT, buff=0.11).move_to(g4_card)
        fit_width(g4_col, 2.96)
        g4_box = VGroup(g4_card, g4_col)

        vec_card = _make_card(width=3.24, height=1.32, stroke_color=HAIRLINE, stroke_width=1.3).move_to([-4.52, -1.02, 0.0])
        vc_r1 = VGroup(Dot(radius=0.065, color=BLUE_3B), math_text("<b>y</b>  (outside sphere)", size=15, color=BLUE_3B)).arrange(RIGHT, buff=0.12)
        vc_r2 = VGroup(Dot(radius=0.065, color=GOLD_3B), math_text("<i>c</i>·<b>y</b>  (shrunk, same ray)", size=15, color=GOLD_3B)).arrange(RIGHT, buff=0.12)
        vc_col = VGroup(vc_r1, vc_r2).arrange(DOWN, aligned_edge=LEFT, buff=0.18).move_to(vec_card)
        fit_width(vc_col, 2.96)
        vec_box = VGroup(vec_card, vc_col)

        fixed_b4: list = []

        with self.narrate("ep04_b4_3d_rmsnorm_ponder", breath=0.25):
            # Part 1 (flat 2D, fast): introduce Gemma 4's Post-FFN RMSNorm cleanly
            self.play(FadeIn(arch_hdr, shift=UP * 0.10), FadeIn(mlp_box), FadeIn(mlp_txt), run_time=1.3)
            self.play(Create(arr_1), FadeIn(arr_1_lbl), FadeIn(norm_box), FadeIn(norm_txt), run_time=1.8)
            self.play(Create(arr_2), FadeIn(sph_box), FadeIn(sph_txt), FadeIn(arch_note), run_time=1.7)
            self.wait(8.8)
            self.play(FadeOut(arch_group), run_time=0.7)

            # Part 2: tilt into true 3D sphere & draw collinear y and c·y in crisp side profile
            self.move_camera(phi=68 * DEGREES, theta=-48 * DEGREES, run_time=1.2)
            self.add_fixed_in_frame_mobjects(g4_box)
            fixed_b4.append(g4_box)
            self.play(
                FadeIn(sphere),
                Create(sphere_rings),
                FadeIn(origin_3d),
                FadeIn(g4_box, shift=RIGHT * 0.15),
                run_time=1.7,
            )
            self.add_fixed_in_frame_mobjects(vec_box)
            fixed_b4.append(vec_box)
            self.play(
                Create(ray_guide),
                Create(y_3d),
                Create(cy_3d),
                FadeIn(vec_box, shift=RIGHT * 0.15),
                run_time=2.0,
            )
            # Gentle negative orbit keeps y, c·y, and y_tilt in wide non-foreshortened side profile!
            self.begin_ambient_camera_rotation(rate=-0.045)

        # True quiet 3Blue1Brown pause-and-ponder while 3D sphere gently orbits!
        self.ponder("Pause & predict: where do y and c·y land on the RMSNorm sphere?", hold=2.8)

        # Reveal on the 3D sphere: BOTH y and c·y snap to the exact same green point; y_tilt misses!
        proj_blue = Dot3D(point=y_tip, color=BLUE_3B, radius=0.10, resolution=(8, 6))
        proj_gold = Dot3D(point=cy_tip, color=GOLD_3B, radius=0.10, resolution=(8, 6))
        z_star = Dot3D(point=z_star_pt, color=GREEN_3B, radius=0.14, resolution=(8, 6))

        yt_3d = Arrow3D(start=ORIGIN, end=yt_tip, color=RED_3B, thickness=0.024, height=0.22, base_radius=0.075, resolution=8)
        proj_red = Dot3D(point=yt_tip, color=RED_3B, radius=0.10, resolution=(8, 6))
        z_tilt = Dot3D(point=z_tilt_pt, color=RED_3B, radius=0.13, resolution=(8, 6))
        geo_arc = _slerp_arc(u_dir, v_tilt, r_s + 0.03, PURPLE_3B, stroke_width=5.5)

        # Right-wing fixed-in-frame reveal cards (x in [2.90, 6.14], y <= 2.25)
        pred_card = _make_card(width=3.24, height=1.78, stroke_color=GREEN_3B, stroke_width=1.7).move_to([4.52, 1.32, 0.0])
        pr_eq = math_text(f"RMSNorm({rspan('<i>c</i>·<b>y</b>', GOLD_3B)}) = RMSNorm({rspan('<b>y</b>', BLUE_3B)})", size=16, color=GREEN_3B)
        pr_t1 = ui_text("Exact same sphere point!", size=14, color=WHITE, weight=BOLD)
        pr_t2 = ui_text("Blind prediction for Gemma 4:", size=13, color=MUTED_3B)
        pr_t3 = ui_text("Isotropic Shrink → 0.00×", size=15, color=GREEN_3B, weight=BOLD)
        pr_col = VGroup(pr_eq, pr_t1, pr_t2, pr_t3).arrange(DOWN, aligned_edge=LEFT, buff=0.11).move_to(pred_card)
        fit_width(pr_col, 2.96)
        pred_box = VGroup(pred_card, pr_col)

        tilt_card = _make_card(width=3.24, height=1.38, stroke_color=RED_3B, stroke_width=1.5).move_to([4.52, -1.02, 0.0])
        tl_t1 = math_text(f"{rspan('<b>y</b><sub>tilt</sub>', RED_3B)} lands elsewhere!", size=16, color=RED_3B)
        tl_t2 = ui_text("Purple geodesic arc θ", size=14, color=PURPLE_3B, weight=BOLD)
        tl_t3 = ui_text("survives RMSNorm intact", size=13, color=WHITE)
        tl_col = VGroup(tl_t1, tl_t2, tl_t3).arrange(DOWN, aligned_edge=LEFT, buff=0.11).move_to(tilt_card)
        fit_width(tl_col, 2.96)
        tilt_box = VGroup(tilt_card, tl_col)

        with self.narrate("ep04_b4_3d_rmsnorm_reveal", breath=0.65):
            self.play(FadeIn(proj_blue, scale=1.3), FadeIn(proj_gold, scale=1.3), run_time=0.55)
            # Both points glide along the ray and collide onto the exact same sphere point!
            self.play(
                proj_blue.animate.move_to(z_star_pt),
                proj_gold.animate.move_to(z_star_pt),
                run_time=1.6,
            )
            self.add_fixed_in_frame_mobjects(pred_box)
            fixed_b4.append(pred_box)
            self.play(
                FadeOut(proj_blue),
                FadeOut(proj_gold),
                FadeIn(z_star, scale=1.8),
                FadeIn(pred_box, shift=LEFT * 0.15),
                run_time=1.1,
            )
            self.wait(1.0)

            # Now contrast with angularly tilted red vector + purple geodesic arc on the sphere!
            self.play(Create(yt_3d), FadeIn(proj_red, scale=1.2), run_time=1.2)
            self.play(proj_red.animate.move_to(z_tilt_pt), run_time=1.1)
            self.add_fixed_in_frame_mobjects(tilt_box)
            fixed_b4.append(tilt_box)
            self.play(
                FadeOut(proj_red),
                FadeIn(z_tilt, scale=1.5),
                Create(geo_arc),
                FadeIn(tilt_box, shift=LEFT * 0.15),
                run_time=1.4,
            )

        # Clean 3D teardown & smooth camera reset to flat 2D for Beat 5
        self.stop_ambient_camera_rotation()
        self.clear_stage(run_time=0.65)
        self.remove_fixed_in_frame_mobjects(*fixed_b4)
        self.move_camera(phi=0 * DEGREES, theta=-90 * DEGREES, run_time=0.85)

        # ------------------------------------------------------------------
        # Beat 5: 14-Model Middle-Band Dissection Chart
        # ------------------------------------------------------------------
        g4_carry_note: VGroup | None = None
        with self.narrate("ep04_b5_14model_dissection", breath=0.65):
            # Top legend inside y <= 2.85, width <= 12.0
            leg = VGroup(
                VGroup(
                    Square(0.18, fill_color=RED_3B, fill_opacity=0.92, stroke_width=0),
                    ui_text("Rescaled Native (pure direction · 89–107%)", size=15, color=RED_3B, weight=BOLD),
                ).arrange(RIGHT, buff=0.10),
                VGroup(
                    Square(0.18, fill_color=GOLD_3B, fill_opacity=0.92, stroke_width=0),
                    ui_text("Isotropic Shrink (Qwen3/OLMoE · 27–82%)", size=15, color=GOLD_3B, weight=BOLD),
                ).arrange(RIGHT, buff=0.10),
                VGroup(
                    Square(0.18, fill_color=GREEN_3B, fill_opacity=0.95, stroke_width=0),
                    ui_text("Gemma 4 Shrink (≈ 0%)", size=15, color=GREEN_3B, weight=BOLD),
                ).arrange(RIGHT, buff=0.10),
            ).arrange(RIGHT, buff=0.34).move_to([0.0, 2.74, 0.0])
            fit_width(leg, 12.0)

            ax5 = Axes(
                x_range=[-0.6, 11.7, 1],
                y_range=[-0.10, 1.30, 0.25],
                x_length=10.5,
                y_length=4.05,
                axis_config={"stroke_color": HAIRLINE, "include_tip": False, "stroke_width": 1.6},
            ).move_to([0.32, -0.10, 0.0])

            y5_title = ui_text("Share of Native Pruning Loss", size=15, color=MUTED_3B, weight=BOLD)
            y5_title.next_to(ax5.y_axis.get_top(), UP, buff=0.16).align_to(ax5.y_axis, LEFT)

            y5_ticks = VGroup(*[
                ui_text(f"{int(round(v * 100))}%", size=13, color=MUTED_3B).next_to(ax5.c2p(-0.6, v), LEFT, buff=0.10)
                for v in (0.0, 0.25, 0.50, 0.75, 1.00, 1.25)
            ])
            y5_grids = VGroup(*[
                Line(ax5.c2p(-0.55, v), ax5.c2p(11.6, v), stroke_color=GRID_COLOR, stroke_width=0.9, stroke_opacity=0.55)
                for v in (0.25, 0.50, 0.75, 1.25)
            ])

            one_line = DashedLine(
                ax5.c2p(-0.55, 1.0),
                ax5.c2p(11.6, 1.0),
                color=WHITE,
                stroke_width=1.5,
                stroke_opacity=0.75,
                dash_length=0.12,
            )
            zero_line = Line(ax5.c2p(-0.55, 0.0), ax5.c2p(11.6, 0.0), color=HAIRLINE, stroke_width=1.5)

            band_89_107 = Rectangle(
                width=ax5.c2p(11.6, 0)[0] - ax5.c2p(-0.55, 0)[0],
                height=ax5.c2p(0, 1.07)[1] - ax5.c2p(0, 0.89)[1],
                fill_color=RED_3B,
                fill_opacity=0.11,
                stroke_width=0,
            ).move_to([0.5 * (ax5.c2p(-0.55, 0)[0] + ax5.c2p(11.6, 0)[0]), 0.5 * (ax5.c2p(0, 0.89)[1] + ax5.c2p(0, 1.07)[1]), 0.0])
            band_tag = ui_text("89–107%", size=12, color=RED_3B, weight=BOLD).next_to(band_89_107, RIGHT, buff=0.08)

            # Vertical divider separating models without vs with Post-FFN RMSNorm
            fam_div = DashedLine(
                ax5.c2p(7.50, -0.08),
                ax5.c2p(7.50, 1.25),
                color=GREEN_3B,
                stroke_width=1.4,
                stroke_opacity=0.55,
                dash_length=0.10,
            )

            resc_bars = VGroup()
            iso_qwen_bars = VGroup()
            iso_gemma_bars = VGroup()
            gemma_zero_tags = VGroup()
            x5_lbls = VGroup()

            bar_w = 0.27
            for i, (nm, fam, rv, iv) in enumerate(W4_DISSECTION):
                p0_r = ax5.c2p(i - 0.17, 0.0)
                p1_r = ax5.c2p(i - 0.17, rv)
                bh_r = max(0.04, p1_r[1] - p0_r[1])
                br = Rectangle(
                    width=bar_w, height=bh_r,
                    fill_color=RED_3B, fill_opacity=0.90, stroke_width=0,
                ).move_to([p0_r[0], p0_r[1] + bh_r / 2.0, 0.0])
                resc_bars.add(br)

                p0_i = ax5.c2p(i + 0.17, 0.0)
                p1_i = ax5.c2p(i + 0.17, iv)
                if fam == "gemma":
                    bh_i = max(0.07, abs(p1_i[1] - p0_i[1]))
                    bi = Rectangle(
                        width=bar_w, height=bh_i,
                        fill_color=GREEN_3B, fill_opacity=0.96, stroke_width=0,
                    ).move_to([p0_i[0], p0_i[1] - bh_i / 2.0 + 0.02, 0.0])
                    iso_gemma_bars.add(bi)
                    ztag = ui_text("0%", size=11, color=GREEN_3B, weight=BOLD).move_to([p0_i[0], p0_i[1] + 0.18, 0.0])
                    gemma_zero_tags.add(ztag)
                else:
                    bh_i = max(0.04, p1_i[1] - p0_i[1])
                    bi = Rectangle(
                        width=bar_w, height=bh_i,
                        fill_color=GOLD_3B, fill_opacity=0.92, stroke_width=0,
                    ).move_to([p0_i[0], p0_i[1] + bh_i / 2.0, 0.0])
                    iso_qwen_bars.add(bi)

                lbl_col = GREEN_3B if fam == "gemma" else MUTED_3B
                xl = ui_text(nm, size=12, color=lbl_col, weight=BOLD if fam == "gemma" else "NORMAL")
                xl.rotate(0.45).next_to(ax5.c2p(i, -0.10), DOWN, buff=0.06)
                x5_lbls.add(xl)

            # Gemma 4 green highlight bracket above bars 8..11
            g4_br = VGroup(
                Line(ax5.c2p(7.65, 1.14), ax5.c2p(11.35, 1.14), color=GREEN_3B, stroke_width=2.2),
                Line(ax5.c2p(7.65, 1.09), ax5.c2p(7.65, 1.14), color=GREEN_3B, stroke_width=2.2),
                Line(ax5.c2p(11.35, 1.09), ax5.c2p(11.35, 1.14), color=GREEN_3B, stroke_width=2.2),
            )
            g4_note = ui_text("Gemma 4 (Post-FFN RMSNorm): Iso ≈ 0.00×", size=15, color=GREEN_3B, weight=BOLD)
            g4_note.next_to(g4_br, UP, buff=0.10)
            g4_carry_note = VGroup(g4_note)

            no_norm_lbl = ui_text("No Post-FFN Norm (Qwen3 & OLMoE)", size=14, color=GOLD_3B).move_to(
                [0.5 * (ax5.c2p(0, 0)[0] + ax5.c2p(7, 0)[0]), ax5.c2p(0, 1.21)[1], 0.0]
            )

            self.play(
                Create(ax5), FadeIn(y5_grids), FadeIn(y5_ticks), FadeIn(y5_title),
                FadeIn(band_89_107), FadeIn(band_tag), Create(one_line), Create(zero_line),
                FadeIn(leg), FadeIn(x5_lbls),
                run_time=1.6,
            )
            self.play(LaggedStart(*[FadeIn(b, shift=UP * 0.22) for b in resc_bars], lag_ratio=0.06), run_time=2.8)
            self.wait(0.8)
            self.play(
                FadeIn(no_norm_lbl),
                LaggedStart(*[FadeIn(b, shift=UP * 0.20) for b in iso_qwen_bars], lag_ratio=0.08),
                run_time=2.5,
            )
            self.wait(0.8)
            self.play(
                Create(fam_div),
                Create(g4_br),
                FadeIn(g4_carry_note),
                LaggedStart(*[FadeIn(b, scale=1.3) for b in iso_gemma_bars], lag_ratio=0.10),
                LaggedStart(*[FadeIn(t, shift=UP * 0.06) for t in gemma_zero_tags], lag_ratio=0.10),
                run_time=2.4,
            )
            self.play(Indicate(g4_carry_note, color=GREEN_3B, scale_factor=1.05), run_time=0.9)

        # Continuity: keep Gemma 4 green highlight note while clearing the bar chart!
        self.clear_stage(g4_carry_note, run_time=0.55)

        # ------------------------------------------------------------------
        # Beat 6: Blind Prediction Confirmed (4 / 4) + Episode 5 Bridge
        # ------------------------------------------------------------------
        with self.narrate("ep04_b6_blind_confirm_hook", breath=0.85):
            conf_hdr = ui_text("Blind Prediction Confirmed: 4 / 4 Models", size=30, color=GREEN_3B, weight=BOLD).move_to([0.0, 2.38, 0.0])
            conf_sub = ui_text(
                "Zero-parameter prediction from Post-FFN RMSNorm geometry  ·  Predicted: 0.00×",
                size=16,
                color=MUTED_3B,
            ).move_to([0.0, 1.90, 0.0])

            self.play(ReplacementTransform(g4_carry_note, conf_hdr), FadeIn(conf_sub, shift=UP * 0.08), run_time=0.9)

            rows_g = VGroup()
            for mname, val_s in GEMMA4_BLIND_ISO:
                card = _make_card(width=9.8, height=0.66, stroke_color=HAIRLINE, stroke_width=1.3)
                t_m = ui_text(mname, size=19, color=WHITE, weight=BOLD).move_to([card.get_left()[0] + 2.35, 0.0, 0.0])

                # Micro zero-centered gauge visually proving near-0.00× readout
                gauge_track = Line([-0.55, 0.0, 0.0], [1.65, 0.0, 0.0], stroke_color=GRID_COLOR, stroke_width=3.0)
                zero_mark = Line([0.55, -0.14, 0.0], [0.55, 0.14, 0.0], stroke_color=MUTED_3B, stroke_width=1.6)
                zero_dot = Dot([0.54, 0.0, 0.0], radius=0.075, color=GREEN_3B)
                gauge_lbl = ui_text("0.00×", size=12, color=MUTED_3B).next_to(zero_mark, UP, buff=0.04)
                gauge = VGroup(gauge_track, zero_mark, zero_dot, gauge_lbl).move_to([0.85, 0.0, 0.0])

                t_v = ui_text(val_s, size=21, color=GREEN_3B, weight=BOLD).move_to([card.get_right()[0] - 1.55, 0.0, 0.0])
                chk = ui_text("✓", size=22, color=GREEN_3B, weight=BOLD).move_to([card.get_right()[0] - 0.48, 0.0, 0.0])
                rows_g.add(VGroup(card, t_m, gauge, t_v, chk))

            rows_g.arrange(DOWN, buff=0.20).move_to([0.0, -0.02, 0.0])

            summary_pill_txt = ui_text(
                "Predicted: 0.00×   ·   Observed across all 4 Gemma 4 models: |Iso / Nat| < 0.008×",
                size=16,
                color=GREEN_3B,
                weight=BOLD,
            )
            summary_pill_bg = RoundedRectangle(
                width=min(10.8, summary_pill_txt.width + 0.56),
                height=0.46,
                corner_radius=0.10,
                fill_color="#0E1E1A",
                fill_opacity=0.94,
                stroke_color=GREEN_3B,
                stroke_width=1.4,
            )
            summary_pill_txt.move_to(summary_pill_bg)
            summary_pill = VGroup(summary_pill_bg, summary_pill_txt).move_to([0.0, -2.28, 0.0])

            self.play(LaggedStart(*[FadeIn(r, shift=UP * 0.12) for r in rows_g], lag_ratio=0.16), run_time=2.4)
            self.play(FadeIn(summary_pill, shift=UP * 0.08), run_time=0.8)
            self.wait(8.5)

            # Pivot cleanly to the Episode 5 bridge question
            self.play(
                FadeOut(conf_hdr),
                FadeOut(conf_sub),
                FadeOut(rows_g),
                FadeOut(summary_pill),
                run_time=0.75,
            )

            next_badge_txt = ui_text("NEXT · EPISODE 05", size=15, color=PURPLE_3B, weight=BOLD)
            next_badge_bg = RoundedRectangle(
                width=next_badge_txt.width + 0.44,
                height=0.40,
                corner_radius=0.10,
                fill_color=DARK_CARD,
                fill_opacity=0.95,
                stroke_color=PURPLE_3B,
                stroke_width=1.4,
            )
            next_badge_txt.move_to(next_badge_bg)
            next_badge = VGroup(next_badge_bg, next_badge_txt).move_to([0.0, 1.85, 0.0])

            q_title = ui_text("Does 90% Sparsity Mean Modular Circuits?", size=34, color=WHITE, weight=BOLD).move_to([0.0, 0.92, 0.0])
            fit_width(q_title, 11.6)
            q_sub = ui_text(
                "Static sparsity tells us which neurons fire — not whether their causal effects stay local.",
                size=19,
                color=GOLD_3B,
            ).move_to([0.0, 0.22, 0.0])
            fit_width(q_sub, 11.6)

            # Subtle teaser visual: 1 active neuron amidst 9 silent neurons, radiating causal spillover edges
            nodes = VGroup()
            xs_n = np.linspace(-4.2, 4.2, 10)
            active_idx = 3
            for idx, xn in enumerate(xs_n):
                if idx == active_idx:
                    d = Dot([xn, -1.25, 0.0], radius=0.16, color=BLUE_3B)
                    ring = Circle(radius=0.28, color=BLUE_3B, stroke_width=2.0, stroke_opacity=0.75).move_to(d)
                    nodes.add(VGroup(ring, d))
                else:
                    nodes.add(Dot([xn, -1.25, 0.0], radius=0.11, color=DIM_3B, fill_opacity=0.65))

            spills = VGroup()
            src = nodes[active_idx].get_center()
            for target_idx in (0, 1, 5, 7, 9):
                dst = nodes[target_idx].get_center()
                mid = 0.5 * (src + dst) + UP * (0.45 + 0.08 * abs(target_idx - active_idx))
                curve = ParametricFunction(
                    lambda t, p0=src, p1=mid, p2=dst: ((1 - t) ** 2) * p0 + 2 * (1 - t) * t * p1 + (t ** 2) * p2,
                    t_range=[0.0, 1.0],
                    color=RED_3B,
                    stroke_width=2.0,
                    stroke_opacity=0.65,
                )
                spills.add(curve)

            teaser_cap = ui_text("10% active neurons  →  local circuit or network-wide causal spillover?", size=16, color=MUTED_3B).move_to([0.0, -2.18, 0.0])

            self.play(FadeIn(next_badge, shift=UP * 0.08), FadeIn(q_title, shift=UP * 0.12), FadeIn(q_sub), run_time=1.2)
            self.play(LaggedStart(*[FadeIn(n, scale=1.2) for n in nodes], lag_ratio=0.06), run_time=1.0)
            self.play(LaggedStart(*[Create(s) for s in spills], lag_ratio=0.10), FadeIn(teaser_cap), run_time=1.6)


if __name__ == "__main__":
    meta = render_manim_episode(
        script_path=Path(__file__).resolve(),
        scene_name="Episode04",
        beats=BEATS,
        out_mp4=OUT_MP4,
        contact_png=OUT_CONTACT,
    )
    print(meta)
