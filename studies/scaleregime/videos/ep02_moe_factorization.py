"""Episode 2 of SCALEREGIME: Scale vs. Routing — Inside the MoE Factorization."""

from __future__ import annotations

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
    Create,
    DashedLine,
    Dot,
    FadeIn,
    FadeOut,
    Indicate,
    LaggedStart,
    Line,
    Rectangle,
    ReplacementTransform,
    RoundedRectangle,
    Square,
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
    rspan,
    ui_text,
)

EP_TAG = "EP 02"
EP_TITLE = "Scale vs. Routing: Inside the MoE Factorization"
OUT_MP4 = VIDEOS_DIR / "ep02_moe_factorization.mp4"
OUT_CONTACT = VIDEOS_DIR / "contact_ep02.png"

BEATS: list[BeatSpec] = [
    BeatSpec(
        id="b1_mystery",
        spoken=(
            "At ninety percent pruning, Qwen three thirty-B A-three-B loses just eight-point-three percent: "
            "roughly seventy-five percent less loss than active-matched one-point-seven-B or total-matched "
            "thirty-two-B dense. Why does routing protect a mixture-of-experts layer so dramatically?"
        ),
        subtitle="Matched at 90% pruning: Qwen3-30B-A3B loses 72–75% less NLL than dense controls",
        breath=1.2,
    ),
    BeatSpec(
        id="b2_hypotheses",
        spoken=(
            "Two mechanisms compete across the eight active experts. Hypothesis A: conditional routing makes "
            "individual neurons inside each expert sharper and cleaner. Or Hypothesis B: router weights "
            "concentrate energy onto a few favored experts, while neurons inside each expert remain dense."
        ),
        subtitle="Hypothesis A: Within-expert cleanliness   vs.   Hypothesis B: Inter-expert router skew",
        breath=1.2,
    ),
    BeatSpec(
        id="b3_factorization",
        spoken=(
            "We separate them algebraically with two orthogonal rotations. A block-diagonal rotation, Q within, "
            "scrambles neurons inside each expert while preserving the router's energy skew across experts. "
            "A global rotation, Q across, mixes coordinates across all eight blocks simultaneously."
        ),
        subtitle="<i>Q</i><sub>within</sub> = diag(<i>Q</i><sub>1</sub>,…,<i>Q</i><sub>8</sub>) preserves block norms  ·  <i>Q</i><sub>across</sub> smears across blocks",
        breath=1.2,
    ),
    BeatSpec(
        id="b4_algebra",
        spoken=(
            "Because orthogonal losses compose as a ratio, total privilege factors cleanly into an exact product: "
            "B P R across equals B P R within, measuring individual neuron cleanliness, times B P R inter, "
            "measuring router energy skew."
        ),
        subtitle="BPR<sub>across</sub> = BPR<sub>within</sub> × BPR<sub>inter</sub>",
        breath=1.4,
    ),
    BeatSpec(
        id="b5_surprise",
        spoken=(
            "The measurements overturn intuition. Within-expert privilege on mixtures-of-experts sits at "
            "two-point-seven to three-point-two, two to four times lower than dense models at six-point-six "
            "and ten-point-seven. Meanwhile, inter-expert privilege climbs strictly with the routing ratio: "
            "one-point-zero, one-point-six-five, two-point-two-eight, four-point-zero-nine."
        ),
        subtitle="BPR<sub>within</sub> is 2–4× lower on MoEs  ·  BPR<sub>inter</sub> scales monotonically with <i>E</i>/<i>K</i>",
        breath=1.3,
    ),
    BeatSpec(
        id="b6_shared",
        spoken=(
            "Qwen three-point-six confirms this with a built-in control. Adding its single shared dense expert "
            "doubles pruning loss from three-point-six to seven-point-four percent at ninety percent sparsity, "
            "and four-point-seven to nine-point-eight at ninety-two-point-two. Mixtures-of-experts gain sparsity "
            "through coarse routing, while experts stay dense inside."
        ),
        subtitle="MoEs achieve extreme sparsity via coarse inter-expert routing — while experts stay dense inside",
        breath=1.6,
    ),
]


class Episode02(ScaleregimeScene):
    ep_tag = EP_TAG
    ep_title = EP_TITLE
    beats = BEATS

    def construct(self) -> None:
        # ------------------------------------------------------------------
        # Beat 1: The Matched Control Mystery
        # ------------------------------------------------------------------
        with self.narrate("b1_mystery", breath=1.2):
            title = ui_text("Scale vs. Routing", size=44, color=WHITE, weight=BOLD).move_to(UP * 0.45)
            sub = ui_text("Series Ep. 02 · Inside the MoE Factorization", size=22, color=GOLD_3B).next_to(title, DOWN, buff=0.28)
            self.play(FadeIn(title, shift=UP * 0.12), FadeIn(sub, shift=UP * 0.08), run_time=0.9)
            self.wait(0.8)
            self.play(FadeOut(title), FadeOut(sub), run_time=0.6)

            ax = Axes(
                x_range=[0, 4, 1], y_range=[0, 42, 10],
                x_length=8.8, y_length=4.1,
                axis_config={"stroke_color": HAIRLINE, "include_tip": False},
            ).move_to(DOWN * 0.15)
            y_lbl = ui_text("90% Pruning Loss (Rel ΔNLL %)", size=19, color=MUTED_3B).next_to(ax.y_axis, UP, buff=0.18).shift(RIGHT * 1.2)

            specs = [
                (1.0, 33.4, BLUE_3B, "Qwen3-1.7B", "Active-matched dense\nd = 2,048 · 6,144 active"),
                (2.0, 8.3, GOLD_3B, "Qwen3-30B-A3B", "16× MoE (Top-8 / 128)\nd = 2,048 · 6,144 active"),
                (3.0, 29.1, BLUE_3B, "Qwen3-32B", "Total-matched dense\nd = 5,120 · 25,600 active"),
            ]
            bars = VGroup()
            lbls = VGroup()
            vals = VGroup()
            for x_pos, val, col, name, desc in specs:
                p0 = ax.c2p(x_pos, 0)
                p1 = ax.c2p(x_pos, val)
                bh = p1[1] - p0[1]
                bar = Rectangle(width=1.15, height=bh, fill_color=col, fill_opacity=0.88, stroke_color=WHITE, stroke_width=0.8)
                bar.move_to([p0[0], p0[1] + bh / 2, 0])
                bars.add(bar)
                t_name = ui_text(name, size=20, color=col, weight=BOLD).next_to(p0, DOWN, buff=0.18)
                t_desc = ui_text(desc, size=14, color=MUTED_3B).next_to(t_name, DOWN, buff=0.08)
                lbls.add(VGroup(t_name, t_desc))
                v_txt = ui_text(f"+{val:.1f}%", size=26, color=GREEN_3B if val < 15 else RED_3B, weight=BOLD).next_to(bar, UP, buff=0.14)
                vals.add(v_txt)

            self.play(Create(ax), FadeIn(y_lbl), run_time=1.0)
            self.play(
                LaggedStart(*[FadeIn(b, shift=UP * 0.3) for b in bars], lag_ratio=0.25),
                LaggedStart(*[FadeIn(l) for l in lbls], lag_ratio=0.25),
                LaggedStart(*[FadeIn(v) for v in vals], lag_ratio=0.25),
                run_time=3.2,
            )
            self.play(Indicate(bars[1], color=GOLD_3B, scale_factor=1.06), Indicate(vals[1], color=GREEN_3B), run_time=1.5)

        self.clear_stage()

        # ------------------------------------------------------------------
        # Beat 2: Two Competing Hypotheses Across K = 8 Active Experts
        # ------------------------------------------------------------------
        with self.narrate("b2_hypotheses", breath=1.2):
            def make_expert_panel(title_str: str, accent: str, gates: list[float], sparse: bool) -> VGroup:
                hdr = ui_text(title_str, size=24, color=accent, weight=BOLD)
                rows = VGroup()
                rng = np.random.default_rng(11 if sparse else 23)
                for k, g in enumerate(gates):
                    elbl = math_text(f"<i>e</i><sub>{k+1}</sub>", size=18, color=MUTED_3B)
                    g_bg = Rectangle(width=1.05, height=0.22, fill_color=DARK_CARD, fill_opacity=1.0, stroke_color=HAIRLINE, stroke_width=0.8)
                    g_fill = Rectangle(width=max(0.05, 1.0 * g), height=0.18, fill_color=accent, fill_opacity=0.92, stroke_width=0)
                    g_fill.align_to(g_bg, LEFT).shift(RIGHT * 0.025)
                    gate_grp = VGroup(g_bg, g_fill)

                    box = Rectangle(width=2.8, height=0.26, fill_color=DARK_CARD, fill_opacity=0.95, stroke_color=accent if (not sparse and k < 2) else HAIRLINE, stroke_width=1.0)
                    spikes = VGroup()
                    n_s = 14
                    for s_i in range(n_s):
                        if sparse:
                            is_hi = s_i == ((k * 3 + 2) % n_s)
                            sh = 0.21 if is_hi else 0.03
                            sc = GREEN_3B if is_hi else DIM_3B
                        else:
                            sh = float(rng.uniform(0.08, 0.20)) * (0.35 + 0.65 * g)
                            sc = GOLD_3B if k < 2 else (BLUE_3B if k < 5 else DIM_3B)
                        sp = Rectangle(width=0.12, height=sh, fill_color=sc, fill_opacity=0.90, stroke_width=0)
                        sp.move_to([box.get_left()[0] + 0.14 + s_i * 0.19, box.get_bottom()[1] + 0.02 + sh / 2, 0])
                        spikes.add(sp)
                    row = VGroup(elbl, gate_grp, VGroup(box, spikes)).arrange(RIGHT, buff=0.16)
                    rows.add(row)
                rows.arrange(DOWN, buff=0.14)
                hdr.next_to(rows, UP, buff=0.26)
                return VGroup(hdr, rows)

            left_panel = make_expert_panel("A · Within-Expert Cleanliness", BLUE_3B, [0.62, 0.58, 0.64, 0.56, 0.60, 0.55, 0.59, 0.57], sparse=True)
            left_panel.move_to(LEFT * 3.15 + DOWN * 0.05)
            right_panel = make_expert_panel("B · Inter-Expert Router Skew", GOLD_3B, [0.96, 0.70, 0.44, 0.28, 0.18, 0.12, 0.08, 0.05], sparse=False)
            right_panel.move_to(RIGHT * 3.15 + DOWN * 0.05)

            self.play(FadeIn(left_panel[0]), LaggedStart(*[FadeIn(r, shift=RIGHT * 0.12) for r in left_panel[1]], lag_ratio=0.08), run_time=2.5)
            self.wait(0.9)
            self.play(FadeIn(right_panel[0]), LaggedStart(*[FadeIn(r, shift=LEFT * 0.12) for r in right_panel[1]], lag_ratio=0.08), run_time=2.5)
            self.wait(0.8)

        self.clear_stage()

        # ------------------------------------------------------------------
        # Beat 3: Block-Diagonal Q_within vs Global Q_across
        # ------------------------------------------------------------------
        with self.narrate("b3_factorization", breath=1.2):
            def make_8x8_matrix(mode: str, pos: np.ndarray) -> VGroup:
                frame = Square(side_length=2.3, fill_color=DARK_CARD, fill_opacity=0.95, stroke_color=HAIRLINE, stroke_width=1.4).move_to(pos)
                cells = VGroup()
                cell_s = 2.10 / 8.0
                rng = np.random.default_rng(19)
                for r in range(8):
                    for c in range(8):
                        cx = pos[0] - 1.05 + (c + 0.5) * cell_s
                        cy = pos[1] + 1.05 - (r + 0.5) * cell_s
                        if mode == "I":
                            if r == c:
                                ln = Line([cx - cell_s * 0.35, cy + cell_s * 0.35, 0], [cx + cell_s * 0.35, cy - cell_s * 0.35, 0], color=BLUE_3B, stroke_width=2.6)
                                cells.add(ln)
                        elif mode == "within":
                            if r == c:
                                sq = Square(side_length=cell_s * 0.88, fill_color=GREEN_3B, fill_opacity=0.72, stroke_color=WHITE, stroke_width=0.6).move_to([cx, cy, 0])
                                cells.add(sq)
                            else:
                                sq = Square(side_length=cell_s * 0.86, fill_color="#111A2C", fill_opacity=0.6, stroke_width=0).move_to([cx, cy, 0])
                                cells.add(sq)
                        else:
                            col_m = GOLD_3B if (r + c) % 2 == 0 else RED_3B
                            sq = Square(side_length=cell_s * 0.88, fill_color=col_m, fill_opacity=float(rng.uniform(0.35, 0.88)), stroke_width=0).move_to([cx, cy, 0])
                            cells.add(sq)
                return VGroup(frame, cells)

            def make_block_profile(energies: list[float], color: str, pos: np.ndarray) -> VGroup:
                base = Line(LEFT * 1.4, RIGHT * 1.4, stroke_color=HAIRLINE, stroke_width=1.3).move_to(pos + DOWN * 0.65)
                blocks = VGroup()
                for k, e in enumerate(energies):
                    bh = 1.25 * e
                    b = Rectangle(width=0.26, height=bh, fill_color=color, fill_opacity=0.88, stroke_color=WHITE, stroke_width=0.6)
                    b.move_to([pos[0] - 1.15 + k * 0.33, base.get_y() + bh / 2, 0])
                    blocks.add(b)
                return VGroup(base, blocks)

            skewed = [0.98, 0.72, 0.52, 0.36, 0.25, 0.18, 0.14, 0.11]
            uniform = [0.41] * 8

            m_nat = make_8x8_matrix("I", LEFT * 4.2 + UP * 0.75)
            p_nat = make_block_profile(skewed, BLUE_3B, LEFT * 4.2 + DOWN * 1.25)
            l_nat = math_text(f"1. Native ({cspan('I', BLUE_3B)})", size=22, color=BLUE_3B).next_to(m_nat, UP, buff=0.22)

            m_wit = make_8x8_matrix("within", ORIGIN + UP * 0.75)
            p_wit = make_block_profile(skewed, GREEN_3B, DOWN * 1.25)
            l_wit = math_text(f"2. {cspan('Q', GREEN_3B)}<sub>within</sub> (Block-diag)", size=22, color=GREEN_3B).next_to(m_wit, UP, buff=0.22)

            m_acr = make_8x8_matrix("across", RIGHT * 4.2 + UP * 0.75)
            p_acr = make_block_profile(uniform, RED_3B, RIGHT * 4.2 + DOWN * 1.25)
            l_acr = math_text(f"3. {cspan('Q', RED_3B)}<sub>across</sub> (Global mix)", size=22, color=RED_3B).next_to(m_acr, UP, buff=0.22)

            a12 = Arrow(m_nat.get_right(), m_wit.get_left(), buff=0.18, color=GREEN_3B, stroke_width=3.5)
            a23 = Arrow(m_wit.get_right(), m_acr.get_left(), buff=0.18, color=RED_3B, stroke_width=3.5)

            self.play(FadeIn(l_nat), FadeIn(m_nat), FadeIn(p_nat), run_time=1.8)
            self.wait(0.7)
            self.play(Create(a12), FadeIn(l_wit), FadeIn(m_wit), FadeIn(p_wit), run_time=2.2)
            self.wait(0.8)
            self.play(Create(a23), FadeIn(l_acr), FadeIn(m_acr), FadeIn(p_acr), run_time=2.2)

        self.clear_stage()

        # ------------------------------------------------------------------
        # Beat 4: Exact Algebraic Factorization Transform
        # ------------------------------------------------------------------
        with self.narrate("b4_algebra", breath=1.4):
            eq1 = math_text(
                f"{cspan('BPR', WHITE)}<sub>across</sub>  =  "
                f"{rspan('ΔNLL<sub>across</sub>', RED_3B)} / {rspan('ΔNLL<sub>nat</sub>', BLUE_3B)}",
                size=40,
            ).move_to(UP * 0.85)
            eq2 = math_text(
                f"{cspan('BPR', WHITE)}<sub>across</sub>  =  "
                f"({rspan('ΔNLL<sub>within</sub>', GREEN_3B)} / {rspan('ΔNLL<sub>nat</sub>', BLUE_3B)})"
                f"  ×  "
                f"({rspan('ΔNLL<sub>across</sub>', RED_3B)} / {rspan('ΔNLL<sub>within</sub>', GREEN_3B)})",
                size=34,
            ).move_to(UP * 0.25)
            eq3 = math_text(
                f"{cspan('BPR', WHITE)}<sub>across</sub>  =  "
                f"{rspan('BPR<sub>within</sub>', BLUE_3B)}  ×  {rspan('BPR<sub>inter</sub>', GOLD_3B)}",
                size=44,
            ).move_to(UP * 0.40)
            note = math_text(
                f"{rspan('BPR<sub>within</sub>', BLUE_3B)}: internal neuron axes     ·     "
                f"{rspan('BPR<sub>inter</sub>', GOLD_3B)}: inter-expert router skew",
                size=23, color=MUTED_3B,
            ).next_to(eq3, DOWN, buff=0.55)

            self.play(Write(eq1), run_time=1.6)
            self.wait(0.8)
            self.play(ReplacementTransform(eq1, eq2), run_time=1.8)
            self.wait(0.9)
            self.play(ReplacementTransform(eq2, eq3), FadeIn(note, shift=UP * 0.1), run_time=1.8)
            self.play(Indicate(eq3, color=GOLD_3B, scale_factor=1.04), run_time=1.2)

        self.clear_stage()

        # ------------------------------------------------------------------
        # Beat 5: The Empirical Surprise Across the E/K Ladder
        # ------------------------------------------------------------------
        with self.narrate("b5_surprise", breath=1.3):
            ax = Axes(
                x_range=[-0.6, 3.6, 1], y_range=[0, 12.5, 3],
                x_length=9.6, y_length=4.5,
                axis_config={"stroke_color": HAIRLINE, "include_tip": False},
            ).move_to(LEFT * 0.8 + DOWN * 0.20)
            y_lbl = ui_text("BPR (p = 0.90)", size=18, color=MUTED_3B).next_to(ax.y_axis, UP, buff=0.14).shift(RIGHT * 0.5)

            models = ["Qwen3-1.7B\n(1× Dense)", "OLMoE\n(8× MoE)", "30B-A3B\n(16× MoE)", "35B-A3B\n(32× MoE)"]
            within_v = [6.61, 3.06, 3.22, 2.71]
            inter_v = [1.00, 1.65, 2.28, 4.09]
            across_v = [6.61, 5.05, 7.35, 11.07]

            ref_y = ax.c2p(0, 10.74)[1]
            ref_line = DashedLine([ax.c2p(-0.5, 10.74)[0], ref_y, 0], [ax.c2p(3.5, 10.74)[0], ref_y, 0], color=RED_3B, stroke_width=1.8)
            ref_lbl = ui_text("Dense 14B within = 10.74", size=15, color=RED_3B, weight=BOLD).next_to(ref_line, UP, buff=0.06).shift(RIGHT * 2.2)

            bw = 0.34
            w_bars, i_bars, a_bars = VGroup(), VGroup(), VGroup()
            w_lbls, i_lbls, a_lbls = VGroup(), VGroup(), VGroup()
            x_lbls = VGroup()
            inter_pts = []

            for idx, (m, wv, iv, av) in enumerate(zip(models, within_v, inter_v, across_v)):
                xl = ui_text(m, size=15, color=WHITE, weight=BOLD).next_to(ax.c2p(idx, 0), DOWN, buff=0.16)
                x_lbls.add(xl)

                for grp_b, grp_t, dx, val, col, fmt in [
                    (w_bars, w_lbls, -0.27, wv, BLUE_3B, f"{wv:.2f}"),
                    (i_bars, i_lbls, 0.0, iv, GOLD_3B, f"{iv:.2f}×"),
                    (a_bars, a_lbls, 0.27, av, PURPLE_3B, f"{av:.2f}"),
                ]:
                    p0 = ax.c2p(idx + dx, 0)
                    p1 = ax.c2p(idx + dx, val)
                    bh = max(0.05, p1[1] - p0[1])
                    bar = Rectangle(width=bw, height=bh, fill_color=col, fill_opacity=0.90, stroke_color=WHITE, stroke_width=0.5)
                    bar.move_to([p0[0], p0[1] + bh / 2, 0])
                    grp_b.add(bar)
                    t = ui_text(fmt, size=13, color=col, weight=BOLD).next_to(bar, UP, buff=0.08)
                    grp_t.add(t)
                    if dx == 0.0:
                        inter_pts.append(p1)

            trend = VGroup(*[Line(inter_pts[k], inter_pts[k + 1], color=GOLD_3B, stroke_width=3.2) for k in range(3)])
            trend_glow = glow_mobject(trend, color=GOLD_3B, width_mult=2.5, opacity=0.25)
            dots = VGroup(*[Dot(pt, color=WHITE, radius=0.065) for pt in inter_pts])

            # Minimal legend on right
            leg = VGroup(
                VGroup(Square(0.22, fill_color=BLUE_3B, fill_opacity=0.9, stroke_width=0), math_text("BPR<sub>within</sub>", size=20, color=BLUE_3B)).arrange(RIGHT, buff=0.14),
                VGroup(Square(0.22, fill_color=GOLD_3B, fill_opacity=0.9, stroke_width=0), math_text("BPR<sub>inter</sub>", size=20, color=GOLD_3B)).arrange(RIGHT, buff=0.14),
                VGroup(Square(0.22, fill_color=PURPLE_3B, fill_opacity=0.9, stroke_width=0), math_text("BPR<sub>across</sub>", size=20, color=PURPLE_3B)).arrange(RIGHT, buff=0.14),
            ).arrange(DOWN, aligned_edge=LEFT, buff=0.22).move_to(RIGHT * 5.1 + UP * 1.1)

            self.play(Create(ax), FadeIn(y_lbl), FadeIn(x_lbls), FadeIn(leg), Create(ref_line), FadeIn(ref_lbl), run_time=1.5)
            self.play(
                LaggedStart(*[FadeIn(b, shift=UP * 0.2) for b in w_bars], lag_ratio=0.12),
                LaggedStart(*[FadeIn(t) for t in w_lbls], lag_ratio=0.12),
                run_time=2.2,
            )
            self.wait(0.8)
            self.play(
                LaggedStart(*[FadeIn(b, shift=UP * 0.2) for b in i_bars], lag_ratio=0.14),
                LaggedStart(*[FadeIn(t) for t in i_lbls], lag_ratio=0.14),
                Create(trend_glow), Create(dots),
                run_time=2.4,
            )
            self.play(
                LaggedStart(*[FadeIn(b, shift=UP * 0.2) for b in a_bars], lag_ratio=0.12),
                LaggedStart(*[FadeIn(t) for t in a_lbls], lag_ratio=0.12),
                run_time=1.8,
            )

        self.clear_stage()

        # ------------------------------------------------------------------
        # Beat 6: Shared-Expert Control on Qwen3.6-35B-A3B
        # ------------------------------------------------------------------
        with self.narrate("b6_shared", breath=1.6):
            ax_l = Axes(
                x_range=[0, 3, 1], y_range=[0, 12, 3],
                x_length=4.5, y_length=3.9,
                axis_config={"stroke_color": HAIRLINE, "include_tip": False},
            ).move_to(LEFT * 3.1 + DOWN * 0.25)
            t_l = ui_text("Qwen3.6-35B-A3B Pruning Loss (%)", size=20, color=WHITE, weight=BOLD).next_to(ax_l, UP, buff=0.35)

            # Pair 1: 90%, Pair 2: 92.2%
            loss_bars = VGroup()
            loss_lbls = VGroup()
            for x_g, lbl_s, r_v, rs_v in [(1.0, "90% pruned", 3.64, 7.39), (2.2, "92.2% pruned", 4.72, 9.77)]:
                xl = ui_text(lbl_s, size=16, color=WHITE, weight=BOLD).next_to(ax_l.c2p(x_g, 0), DOWN, buff=0.16)
                loss_lbls.add(xl)
                for dx, val, col in [(-0.24, r_v, GREEN_3B), (0.24, rs_v, RED_3B)]:
                    p0 = ax_l.c2p(x_g + dx, 0)
                    p1 = ax_l.c2p(x_g + dx, val)
                    bh = p1[1] - p0[1]
                    b = Rectangle(width=0.42, height=bh, fill_color=col, fill_opacity=0.90, stroke_width=0).move_to([p0[0], p0[1] + bh / 2, 0])
                    loss_bars.add(b)
                    loss_lbls.add(ui_text(f"{val:.1f}%", size=16, color=col, weight=BOLD).next_to(b, UP, buff=0.08))

            ax_r = Axes(
                x_range=[0, 3, 1], y_range=[0, 10.5, 3],
                x_length=3.8, y_length=3.9,
                axis_config={"stroke_color": HAIRLINE, "include_tip": False},
            ).move_to(RIGHT * 3.1 + DOWN * 0.25)
            t_r = math_text("BPR<sub>within</sub> (90%)", size=22, color=WHITE).next_to(ax_r, UP, buff=0.35)

            bpr_bars = VGroup()
            bpr_lbls = VGroup()
            for xp, lbl_s, val, col in [(1.0, "Routed\nOnly (R)", 2.71, BLUE_3B), (2.1, "Full MLP\n(R + Shared)", 8.89, RED_3B)]:
                p0 = ax_r.c2p(xp, 0)
                p1 = ax_r.c2p(xp, val)
                bh = p1[1] - p0[1]
                b = Rectangle(width=0.68, height=bh, fill_color=col, fill_opacity=0.90, stroke_width=0).move_to([p0[0], p0[1] + bh / 2, 0])
                bpr_bars.add(b)
                bpr_lbls.add(ui_text(lbl_s, size=15, color=col, weight=BOLD).next_to(p0, DOWN, buff=0.14))
                bpr_lbls.add(ui_text(f"{val:.2f}", size=19, color=col, weight=BOLD).next_to(b, UP, buff=0.08))

            leg_r = VGroup(
                VGroup(Square(0.2, fill_color=GREEN_3B, fill_opacity=0.9, stroke_width=0), ui_text("Routed Only (R)", size=16, color=GREEN_3B, weight=BOLD)).arrange(RIGHT, buff=0.12),
                VGroup(Square(0.2, fill_color=RED_3B, fill_opacity=0.9, stroke_width=0), ui_text("+ 512d Shared Dense Expert (R+S)", size=16, color=RED_3B, weight=BOLD)).arrange(RIGHT, buff=0.12),
            ).arrange(RIGHT, buff=0.45).move_to(UP * 2.75)

            self.play(FadeIn(leg_r), Create(ax_l), FadeIn(t_l), Create(ax_r), FadeIn(t_r), run_time=1.4)
            self.play(
                LaggedStart(*[FadeIn(b, shift=UP * 0.2) for b in loss_bars], lag_ratio=0.18),
                FadeIn(loss_lbls),
                run_time=2.6,
            )
            self.wait(0.8)
            self.play(
                LaggedStart(*[FadeIn(b, shift=UP * 0.2) for b in bpr_bars], lag_ratio=0.25),
                FadeIn(bpr_lbls),
                run_time=2.2,
            )


if __name__ == "__main__":
    meta = render_manim_episode(
        script_path=Path(__file__).resolve(),
        scene_name="Episode02",
        beats=BEATS,
        out_mp4=OUT_MP4,
        contact_png=OUT_CONTACT,
    )
    print(meta)
