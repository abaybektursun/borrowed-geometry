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
    RoundedRectangle,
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
        id="b1_rebound",
        spoken=(
            "Dense pruning loss drops steadily with scale, falling from forty-three percent at zero-point-six-B "
            "down to thirteen-point-seven percent at fourteen-B. Then, at sixty-four layers in thirty-two-B, "
            "loss rebounds sharply to twenty-nine-point-one percent. Gemma four reproduces this exact rebound "
            "at sixty layers."
        ),
        subtitle="Non-monotonic rebound at 60–64 layers: Qwen3-32B (29.1%) &amp; Gemma-4-31B (43.4%)",
        breath=1.2,
    ),
    BeatSpec(
        id="b2_depth",
        spoken=(
            "Why does depth break naive scaling? Even when width stays fixed at five thousand one hundred twenty, "
            "doubling depth forces small per-layer errors to compound multiplicatively across sixty-four sequential blocks. "
            "As width-to-depth ratio drops from one-twenty-eight to eighty, scaling fit R-squared jumps "
            "from zero-point-seven-nine to zero-point-nine-two."
        ),
        subtitle="Multiplicative compounding (1 + ε)<sup><i>L</i></sup>  ·  <i>d</i>/<i>L</i>: 128 → 80 lifts fit <i>R</i>² from 0.79 to 0.92",
        breath=1.2,
    ),
    BeatSpec(
        id="b3_geometry",
        spoken=(
            "That compounding points to a deeper geometric split. Native neuron pruning chooses a fresh sparse "
            "subset of axes on every token. By contrast, truncating W-down via singular value decomposition locks "
            "every token onto one static low-rank subspace, the elongated ellipse of W-down's top singular directions."
        ),
        subtitle="Per-token sparse neuron axes   vs.   static <i>W</i><sub>down</sub> = <i>U</i>Σ<i>V</i><sup>⊤</sup> singular ellipse",
        breath=1.3,
    ),
    BeatSpec(
        id="b4_flip",
        spoken=(
            "Measuring ninety percent pruning loss gives a sixteen-fold architectural flip. On deep dense "
            "thirty-two-B, fixed S V D beats native neurons nine-to-one at zero-point-one-one-x, and even lowers "
            "raw loss on Gemma four thirty-one-B at minus zero-point-two-nine-x. Yet on mixtures-of-experts, "
            "native neurons win handily at one-point-seven-seven to three-point-five-two-x."
        ),
        subtitle="16× flip: SVD/Nat = 0.11× (32B) &amp; −0.29× (31B)  vs.  1.77–3.52× on MoEs",
        breath=1.4,
    ),
    BeatSpec(
        id="b5_rank",
        spoken=(
            "Output covariance spectra explain why. Deep dense layers collapse their writes into a tiny static "
            "subspace: effective rank ratio falls to zero-point-zero-zero-three on Gemma four thirty-one-B. "
            "Conditional routing forces mixtures-of-experts to spread writes across more than twice the effective rank."
        ),
        subtitle="Write-space rank <i>r</i><sub>eff</sub>/<i>d</i>: 0.003–0.24 dense  vs.  0.30–0.37 on MoEs (2.2–2.7× higher)",
        breath=1.6,
    ),
]


def _calibrated_spectrum(target_ratio: float, n: int = 160) -> tuple[np.ndarray, np.ndarray]:
    x = np.linspace(0.0, 1.0, n)
    if target_ratio < 0.02:
        lam = np.exp(-x * 360.0) + 0.0005 * np.exp(-x * 10.0)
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


class Episode03(ScaleregimeScene):
    ep_tag = EP_TAG
    ep_title = EP_TITLE
    beats = BEATS

    def construct(self) -> None:
        # ------------------------------------------------------------------
        # Beat 1: Non-Monotonic Rebound at 60-64 Layers
        # ------------------------------------------------------------------
        with self.narrate("b1_rebound", breath=1.2):
            title = ui_text("The 60-Layer Subspace Flip", size=42, color=WHITE, weight=BOLD).move_to(UP * 0.45)
            sub = ui_text("Series Ep. 03 · Depth Compounding & SVD vs. Neurons", size=22, color=PURPLE_3B).next_to(title, DOWN, buff=0.28)
            self.play(FadeIn(title, shift=UP * 0.12), FadeIn(sub, shift=UP * 0.08), run_time=0.9)
            self.wait(0.8)
            self.play(FadeOut(title), FadeOut(sub), run_time=0.6)

            ax_q = Axes(
                x_range=[-0.4, 5.5, 1], y_range=[0, 50, 10],
                x_length=6.8, y_length=4.1,
                axis_config={"stroke_color": HAIRLINE, "include_tip": False},
            ).move_to(LEFT * 2.1 + DOWN * 0.25)
            q_hdr = ui_text("Qwen3 Dense Ladder (28L → 64L)", size=20, color=BLUE_3B, weight=BOLD).next_to(ax_q, UP, buff=0.25)
            qy = [43.0, 33.4, 28.0, 23.4, 13.7, 29.1]
            q_lbls = ["0.6B\n28L", "1.7B\n28L", "4B\n36L", "8B\n36L", "14B\n40L", "32B\n64L"]
            q_naive = [42.6, 35.2, 28.6, 22.8, 16.5, 11.4]

            q_xticks = VGroup(*[ui_text(lb, size=14, color=MUTED_3B).next_to(ax_q.c2p(i, 0), DOWN, buff=0.14) for i, lb in enumerate(q_lbls)])
            naive_segs = VGroup(*[
                DashedLine(ax_q.c2p(i, q_naive[i]), ax_q.c2p(i + 1, q_naive[i + 1]), color=DIM_3B, stroke_width=2.0)
                for i in range(5)
            ])
            naive_lbl = ui_text("Naive power law (~11%)", size=14, color=DIM_3B).next_to(ax_q.c2p(4.4, 11.0), DOWN, buff=0.15)

            pts_q = [ax_q.c2p(i, qy[i]) for i in range(6)]
            drop_lines = VGroup(*[Line(pts_q[i], pts_q[i + 1], color=BLUE_3B, stroke_width=3.8) for i in range(4)])
            drop_dots = VGroup(*[Dot(pts_q[i], color=BLUE_3B, radius=0.07) for i in range(5)])
            drop_vals = VGroup(*[
                ui_text(f"{qy[i]:.1f}%", size=14, color=BLUE_3B, weight=BOLD).next_to(
                    pts_q[i], (UP + RIGHT * 0.35) if 0 < i < 4 else (UP if i == 0 else DOWN), buff=0.12
                )
                for i in range(5)
            ])

            reb_line = Line(pts_q[4], pts_q[5], color=RED_3B, stroke_width=4.4)
            reb_dot = Dot(pts_q[5], color=RED_3B, radius=0.095)
            reb_val = ui_text("29.1%\n+2.1× rebound!", size=16, color=RED_3B, weight=BOLD).next_to(pts_q[5], UP, buff=0.14)

            # Gemma 4 replication on right
            ax_g = Axes(
                x_range=[-0.4, 1.6, 1], y_range=[0, 50, 10],
                x_length=3.3, y_length=4.1,
                axis_config={"stroke_color": HAIRLINE, "include_tip": False},
            ).move_to(RIGHT * 4.2 + DOWN * 0.25)
            g_hdr = ui_text("Gemma 4 (42L → 60L)", size=20, color=PURPLE_3B, weight=BOLD).next_to(ax_g, UP, buff=0.25)
            g_xticks = VGroup(
                ui_text("E4B\n42L", size=14, color=MUTED_3B).next_to(ax_g.c2p(0.1, 0), DOWN, buff=0.14),
                ui_text("31B\n60L", size=14, color=MUTED_3B).next_to(ax_g.c2p(1.1, 0), DOWN, buff=0.14),
            )
            g_p0 = ax_g.c2p(0.1, 11.8)
            g_p1 = ax_g.c2p(1.1, 43.4)
            g_line = Line(g_p0, g_p1, color=PURPLE_3B, stroke_width=4.4)
            g_dots = VGroup(Dot(g_p0, color=PURPLE_3B, radius=0.08), Dot(g_p1, color=RED_3B, radius=0.095))
            g_vals = VGroup(
                ui_text("11.8%", size=16, color=PURPLE_3B, weight=BOLD).next_to(g_p0, DOWN, buff=0.14),
                ui_text("43.4%", size=18, color=RED_3B, weight=BOLD).next_to(g_p1, UP, buff=0.12),
            )

            self.play(Create(ax_q), FadeIn(q_hdr), FadeIn(q_xticks), Create(naive_segs), FadeIn(naive_lbl), run_time=1.5)
            self.play(Create(drop_lines), FadeIn(drop_dots), FadeIn(drop_vals), run_time=2.5)
            self.wait(0.7)
            self.play(Create(glow_mobject(reb_line, color=RED_3B)), FadeIn(reb_dot), FadeIn(reb_val), run_time=1.6)
            self.play(Create(ax_g), FadeIn(g_hdr), FadeIn(g_xticks), run_time=0.9)
            self.play(Create(glow_mobject(g_line, color=PURPLE_3B)), FadeIn(g_dots), FadeIn(g_vals), run_time=1.6)

        self.clear_stage()

        # ------------------------------------------------------------------
        # Beat 2: Depth Compounding (L=28 vs L=64) & d/L
        # ------------------------------------------------------------------
        with self.narrate("b2_depth", breath=1.2):
            ax_28 = Axes(
                x_range=[0, 66, 16], y_range=[-1.4, 1.4, 1],
                x_length=6.8, y_length=1.95,
                axis_config={"stroke_color": HAIRLINE, "include_tip": False},
            ).move_to(LEFT * 2.4 + UP * 1.45)
            t28 = ui_text("28-Layer Stack (L = 28)", size=18, color=BLUE_3B, weight=BOLD).next_to(ax_28, UP, buff=0.12)

            ax_64 = Axes(
                x_range=[0, 66, 16], y_range=[-1.4, 1.4, 1],
                x_length=6.8, y_length=2.15,
                axis_config={"stroke_color": HAIRLINE, "include_tip": False},
            ).move_to(LEFT * 2.4 + DOWN * 1.15)
            t64 = ui_text("64-Layer Stack (L = 64)", size=18, color=RED_3B, weight=BOLD).next_to(ax_64, UP, buff=0.12)

            eps = 0.034
            base_28 = (1.0 + eps) ** 28 - 1.0

            def env_fn(ell: float) -> float:
                return 0.14 + 0.36 * (((1.0 + eps) ** ell - 1.0) / base_28)

            prog = ValueTracker(0.02)
            self.add(prog)

            wave_28 = always_redraw(lambda: ax_28.plot(
                lambda x: env_fn(x) * math.sin(0.55 * x),
                x_range=[0, min(28.0, 64.0 * prog.get_value())],
                color=BLUE_3B, stroke_width=3.0,
            ))
            wave_64 = always_redraw(lambda: ax_64.plot(
                lambda x: env_fn(x) * math.sin(0.55 * x),
                x_range=[0, 64.0 * prog.get_value()],
                color=RED_3B, stroke_width=3.2,
            ))
            env_top_64 = always_redraw(lambda: ax_64.plot(
                lambda x: env_fn(x),
                x_range=[0, 64.0 * prog.get_value()],
                color=RED_3B, stroke_width=1.4, stroke_opacity=0.55,
            ))
            env_bot_64 = always_redraw(lambda: ax_64.plot(
                lambda x: -env_fn(x),
                x_range=[0, 64.0 * prog.get_value()],
                color=RED_3B, stroke_width=1.4, stroke_opacity=0.55,
            ))

            # Right side: d/L and R^2 bars
            r_title1 = math_text(f"Width-to-Depth  {cspan('d / L', GOLD_3B)}", size=24, color=GOLD_3B).move_to(RIGHT * 3.8 + UP * 2.15)
            dl_14 = VGroup(
                ui_text("14B (40L)", size=17, color=BLUE_3B, weight=BOLD),
                Rectangle(width=3.2, height=0.34, fill_color=BLUE_3B, fill_opacity=0.9, stroke_width=0),
                ui_text("128", size=18, color=BLUE_3B, weight=BOLD),
            ).arrange(RIGHT, buff=0.16).move_to(RIGHT * 3.7 + UP * 1.40)
            dl_32 = VGroup(
                ui_text("32B (64L)", size=17, color=RED_3B, weight=BOLD),
                Rectangle(width=2.0, height=0.34, fill_color=RED_3B, fill_opacity=0.9, stroke_width=0),
                ui_text("80", size=18, color=RED_3B, weight=BOLD),
            ).arrange(RIGHT, buff=0.16).align_to(dl_14, LEFT).shift(DOWN * 0.55)

            r_title2 = math_text(f"Scaling Fit  {cspan('R²', GREEN_3B)}", size=24, color=GREEN_3B).move_to(RIGHT * 3.8 + DOWN * 0.35)
            r2_old = VGroup(
                ui_text("No d/L", size=17, color=GOLD_3B, weight=BOLD),
                Rectangle(width=2.37, height=0.34, fill_color=GOLD_3B, fill_opacity=0.85, stroke_width=0),
                ui_text("0.79", size=18, color=GOLD_3B, weight=BOLD),
            ).arrange(RIGHT, buff=0.16).move_to(RIGHT * 3.7 + DOWN * 1.05)
            r2_new = VGroup(
                ui_text("+ ln(d/L)", size=17, color=GREEN_3B, weight=BOLD),
                Rectangle(width=2.76, height=0.34, fill_color=GREEN_3B, fill_opacity=0.92, stroke_width=0),
                ui_text("0.92", size=18, color=GREEN_3B, weight=BOLD),
            ).arrange(RIGHT, buff=0.16).align_to(r2_old, LEFT).shift(DOWN * 0.55)

            self.play(Create(ax_28), FadeIn(t28), Create(ax_64), FadeIn(t64), run_time=1.3)
            self.add(wave_28, wave_64, env_top_64, env_bot_64)
            self.play(prog.animate.set_value(1.0), run_time=4.2)
            self.play(FadeIn(r_title1), FadeIn(dl_14), FadeIn(dl_32), run_time=1.8)
            self.play(FadeIn(r_title2), FadeIn(r2_old), FadeIn(r2_new), run_time=1.8)

        self.clear_stage()

        # ------------------------------------------------------------------
        # Beat 3: Dynamic Sparse Neuron Axes vs Static SVD Singular Ellipse
        # ------------------------------------------------------------------
        with self.narrate("b3_geometry", breath=1.3):
            plane_l = NumberPlane(
                x_range=[-1.6, 1.6, 0.5], y_range=[-1.6, 1.6, 0.5],
                x_length=4.7, y_length=4.7,
                background_line_style={"stroke_color": GRID_COLOR, "stroke_width": 1.0, "stroke_opacity": 0.55},
                axis_config={"stroke_color": HAIRLINE, "stroke_width": 1.8},
            ).move_to(LEFT * 3.25 + DOWN * 0.15)
            l_hdr = ui_text("Dynamic Native Neurons", size=22, color=BLUE_3B, weight=BOLD).next_to(plane_l, UP, buff=0.25)

            plane_r = NumberPlane(
                x_range=[-1.6, 1.6, 0.5], y_range=[-1.6, 1.6, 0.5],
                x_length=4.7, y_length=4.7,
                background_line_style={"stroke_color": GRID_COLOR, "stroke_width": 1.0, "stroke_opacity": 0.55},
                axis_config={"stroke_color": HAIRLINE, "stroke_width": 1.8},
            ).move_to(RIGHT * 3.25 + DOWN * 0.15)
            r_hdr = ui_text("Fixed SVD Subspace", size=22, color=GREEN_3B, weight=BOLD).next_to(plane_r, UP, buff=0.25)

            # Right side: morph unit circle into thin skewed SVD singular ellipse via ApplyMatrix
            th = math.radians(24.0)
            rot = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
            stretch = np.diag([1.32, 0.24])
            svd_mat = rot @ stretch @ rot.T

            unit_c = Circle(radius=plane_r.x_length / 3.2 * 1.0, color=GREEN_3B, stroke_width=2.6, fill_color=GREEN_3B, fill_opacity=0.14).move_to(plane_r.get_origin())
            v1_dir = np.array([math.cos(th), math.sin(th)])
            v1_line = Line(plane_r.c2p(*(-1.35 * v1_dir)), plane_r.c2p(*(1.35 * v1_dir)), color=GREEN_3B, stroke_width=3.2)
            v1_lbl = math_text("<i>v</i><sub>1</sub> (kept)", size=22, color=GREEN_3B).move_to(plane_r.c2p(*(1.42 * v1_dir)) + UP * 0.25)

            self.play(Create(plane_l), FadeIn(l_hdr), Create(plane_r), FadeIn(r_hdr), run_time=1.5)
            self.play(Create(unit_c), run_time=0.9)
            self.play(ApplyMatrix(svd_mat, unit_c, about_point=plane_r.get_origin()), Create(v1_line), FadeIn(v1_lbl), run_time=2.3)

            # Animate 2 contrasting tokens switching axis on Left vs fixed v1 on Right
            tokens = [
                ("Token 1: keeps e₁", np.array([1.12, 0.38]), np.array([1.12, 0.0]), Line(plane_l.c2p(-1.4, 0), plane_l.c2p(1.4, 0), color=BLUE_3B, stroke_width=3.4)),
                ("Token 2: flips to e₂", np.array([0.36, 1.05]), np.array([0.0, 1.05]), Line(plane_l.c2p(0, -1.4), plane_l.c2p(0, 1.4), color=BLUE_3B, stroke_width=3.4)),
            ]
            for idx_t, (t_str, vec_h, kept_h, ax_hi) in enumerate(tokens):
                v_l = Arrow(plane_l.c2p(0, 0), plane_l.c2p(*vec_h), buff=0, color=WHITE, stroke_width=4.0)
                k_l = Arrow(plane_l.c2p(0, 0), plane_l.c2p(*kept_h), buff=0, color=BLUE_3B, stroke_width=4.5)
                e_l = DashedLine(plane_l.c2p(*vec_h), plane_l.c2p(*kept_h), color=RED_3B, stroke_width=2.8)
                pill = ui_text(t_str, size=17, color=BLUE_3B, weight=BOLD).next_to(plane_l, DOWN, buff=0.18)

                w_pt = svd_mat @ vec_h
                w_proj = float(np.dot(w_pt, v1_dir)) * v1_dir
                v_r = Arrow(plane_r.c2p(0, 0), plane_r.c2p(*w_pt), buff=0, color=WHITE, stroke_width=4.0)
                k_r = Arrow(plane_r.c2p(0, 0), plane_r.c2p(*w_proj), buff=0, color=GREEN_3B, stroke_width=4.5)
                e_r = Line(plane_r.c2p(*w_pt), plane_r.c2p(*w_proj), color=RED_3B, stroke_width=2.8)

                self.play(Create(ax_hi), Create(v_l), Create(k_l), Create(e_l), FadeIn(pill), Create(v_r), Create(k_r), Create(e_r), run_time=1.8)
                self.wait(0.8)
                if idx_t == 0:
                    self.play(FadeOut(ax_hi), FadeOut(v_l), FadeOut(k_l), FadeOut(e_l), FadeOut(pill), FadeOut(v_r), FadeOut(k_r), FadeOut(e_r), run_time=0.6)

        self.clear_stage()

        # ------------------------------------------------------------------
        # Beat 4: The 16x Architectural Flip (Real SVD/Native Ratios)
        # ------------------------------------------------------------------
        with self.narrate("b4_flip", breath=1.4):
            ax = Axes(
                x_range=[-0.6, 8.2, 1], y_range=[-0.9, 4.55, 1],
                x_length=11.4, y_length=4.75,
                axis_config={"stroke_color": HAIRLINE, "include_tip": False},
            ).move_to(DOWN * 0.25)

            zero_y = ax.c2p(0, 0)[1]
            zero_line = Line([ax.c2p(-0.5, 0)[0], zero_y, 0], [ax.c2p(8.0, 0)[0], zero_y, 0], color=HAIRLINE, stroke_width=1.6)
            one_y = ax.c2p(0, 1.0)[1]
            one_line = DashedLine([ax.c2p(-0.5, 1.0)[0], one_y, 0], [ax.c2p(8.0, 1.0)[0], one_y, 0], color=WHITE, stroke_width=1.8)
            one_lbl = ui_text("1.0× Parity", size=15, color=WHITE, weight=BOLD).move_to(ax.c2p(1.5, 1.24))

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
            hdr_d = ui_text("DENSE — Fixed SVD Wins (< 1.0×)", size=18, color=GREEN_3B, weight=BOLD).move_to(ax.c2p(2.0, 4.42))
            hdr_m = ui_text("MoE — Native Neurons Win (> 1.0×)", size=18, color=GOLD_3B, weight=BOLD).move_to(ax.c2p(6.4, 4.42))
            div_x = ax.c2p(4.7, 0)[0]
            div_line = DashedLine([div_x, ax.c2p(0, -0.7)[1], 0], [div_x, ax.c2p(0, 4.25)[1], 0], color=DIM_3B, stroke_width=1.5)

            bars = VGroup()
            lbls = VGroup()
            vals = VGroup()
            for idx_d, (x_i, v_i, col, name) in enumerate(data):
                p0 = ax.c2p(x_i, 0)
                p1 = ax.c2p(x_i, v_i)
                bh = max(0.05, abs(p1[1] - p0[1]))
                bar = Rectangle(width=0.62, height=bh, fill_color=col, fill_opacity=0.90, stroke_color=WHITE, stroke_width=0.7)
                bar.move_to([p0[0], p0[1] + (bh / 2 if v_i >= 0 else -bh / 2), 0])
                bars.add(bar)
                lbls.add(ui_text(name, size=14, color=MUTED_3B, weight=BOLD).next_to([p0[0], ax.c2p(0, -0.58)[1], 0], DOWN, buff=0.08))
                if idx_d == 0:
                    v_txt = ui_text(f"{v_i:.2f}×", size=14, color="#0A0E17", weight=BOLD).move_to(bar.get_top() + DOWN * 0.24)
                else:
                    v_txt = ui_text(f"{v_i:+.2f}×" if v_i < 0 else f"{v_i:.2f}×", size=16, color=col, weight=BOLD)
                    v_txt.next_to(bar, UP if v_i >= 0 else DOWN, buff=0.08)
                vals.add(v_txt)

            flip_brace = Brace(VGroup(bars[3], bars[5]), UP, color=YELLOW_3B).shift(UP * 0.52)
            flip_txt = ui_text("16× Architectural Flip (0.11× vs 1.77×)", size=17, color=YELLOW_3B, weight=BOLD).next_to(flip_brace, UP, buff=0.08)

            self.play(Create(ax), Create(zero_line), Create(one_line), FadeIn(one_lbl), Create(div_line), FadeIn(hdr_d), FadeIn(hdr_m), FadeIn(lbls), run_time=1.6)
            self.play(LaggedStart(*[FadeIn(b, shift=UP * 0.15) for b in bars[:5]], lag_ratio=0.18), LaggedStart(*[FadeIn(v) for v in vals[:5]], lag_ratio=0.18), run_time=3.2)
            self.wait(0.8)
            self.play(LaggedStart(*[FadeIn(b, shift=UP * 0.20) for b in bars[5:]], lag_ratio=0.22), LaggedStart(*[FadeIn(v) for v in vals[5:]], lag_ratio=0.22), run_time=2.5)
            self.play(Create(flip_brace), FadeIn(flip_txt), run_time=1.4)

        self.clear_stage()

        # ------------------------------------------------------------------
        # Beat 5: Write-Space Effective Rank (r_eff / d)
        # ------------------------------------------------------------------
        with self.narrate("b5_rank", breath=1.6):
            ax_s = Axes(
                x_range=[0, 1.05, 0.25], y_range=[0, 1.12, 0.25],
                x_length=6.6, y_length=4.2,
                axis_config={"stroke_color": HAIRLINE, "include_tip": False},
            ).move_to(LEFT * 2.3 + DOWN * 0.25)
            s_hdr = math_text("Output Covariance Spectrum  <i>C</i> = 𝔼[<i>Δx</i><sup>⊤</sup><i>Δx</i>]", size=22, color=WHITE).next_to(ax_s, UP, buff=0.25)
            x_s_lbl = math_text("Mode index (<i>i</i> / <i>d</i>)", size=18, color=MUTED_3B).next_to(ax_s.x_axis, DOWN, buff=0.18)
            y_s_lbl = math_text("<i>λ</i><sub><i>i</i></sub> / <i>λ</i><sub>1</sub>", size=20, color=MUTED_3B).next_to(ax_s.y_axis, LEFT, buff=0.14)

            sx, sy_g = _calibrated_spectrum(0.003)
            _, sy_q32 = _calibrated_spectrum(0.182)
            _, sy_moe = _calibrated_spectrum(0.372)

            c_g = ax_s.plot_line_graph(sx, sy_g, add_vertex_dots=False, line_color=PURPLE_3B, stroke_width=3.6)
            c_q32 = ax_s.plot_line_graph(sx, sy_q32, add_vertex_dots=False, line_color=BLUE_3B, stroke_width=3.4)
            c_moe = ax_s.plot_line_graph(sx, sy_moe, add_vertex_dots=False, line_color=GOLD_3B, stroke_width=3.8)

            # Right side r_eff / d clean horizontal bars
            rank_hdr = math_text("Effective Rank  <i>r</i><sub>eff</sub> / <i>d</i>", size=22, color=WHITE).move_to(RIGHT * 4.1 + UP * 1.95)
            rank_rows = [
                ("Gemma-4-31B", 0.003, PURPLE_3B),
                ("Qwen3-14B", 0.136, BLUE_3B),
                ("Qwen3-32B", 0.182, BLUE_3B),
                ("Qwen3-0.6B", 0.239, BLUE_3B),
                ("30B-A3B MoE", 0.300, GOLD_3B),
                ("OLMoE MoE", 0.372, GOLD_3B),
            ]
            r_bars = VGroup()
            for idx_r, (nm, rv, col) in enumerate(rank_rows):
                yy = 1.25 - idx_r * 0.62
                lbl = ui_text(nm, size=16, color=col, weight=BOLD).move_to([2.4, yy, 0]).align_to([1.5, 0, 0], LEFT)
                bw = max(0.08, rv * 6.4)
                bar = Rectangle(width=bw, height=0.30, fill_color=col, fill_opacity=0.90, stroke_width=0).move_to([3.65 + bw / 2, yy, 0])
                vt = ui_text(f"{rv:.3f}", size=16, color=col, weight=BOLD).next_to(bar, RIGHT, buff=0.12)
                r_bars.add(VGroup(lbl, bar, vt))

            self.play(Create(ax_s), FadeIn(s_hdr), FadeIn(x_s_lbl), FadeIn(y_s_lbl), FadeIn(rank_hdr), run_time=1.3)
            self.play(Create(c_g), Create(c_q32), LaggedStart(*[FadeIn(r) for r in r_bars[:4]], lag_ratio=0.18), run_time=3.2)
            self.wait(0.8)
            self.play(Create(glow_mobject(c_moe, color=GOLD_3B)), LaggedStart(*[FadeIn(r) for r in r_bars[4:]], lag_ratio=0.22), run_time=2.5)


if __name__ == "__main__":
    meta = render_manim_episode(
        script_path=Path(__file__).resolve(),
        scene_name="Episode03",
        beats=BEATS,
        out_mp4=OUT_MP4,
        contact_png=OUT_CONTACT,
    )
    print(meta)
