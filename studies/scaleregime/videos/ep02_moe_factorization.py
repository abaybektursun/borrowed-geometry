"""Episode 2 of SCALEREGIME: Scale vs. Routing — Inside the MoE Factorization.

3Blue1Brown-style Manim Community scene with Kokoro-82M (`af_heart`, speed=0.96)
narration, pause-and-ponder pedagogy, visual continuity across linked beats,
and surgical rotation-based factorization of Mixture-of-Experts sparsity.
"""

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
    Brace,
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
    HAIRLINE,
    MUTED_3B,
    PURPLE_3B,
    RED_3B,
    BeatSpec,
    ScaleregimeScene,
    cspan,
    fit_width,
    glow_mobject,
    make_progress_bar,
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
        id="ep02_b1_bridge_mystery",
        spoken=(
            "Episode One left a puzzle: mixture-of-experts models scored lower on neuron privilege, "
            "yet survived pruning best. To compare fairly at ninety percent pruning, measuring "
            "percentage rise in next-token prediction loss, we match thirty-B A-three-B against "
            "two dense models: Qwen three one-point-seven-B, running the exact same active neurons "
            "per word, jumps thirty-three-point-four percent; and thirty-two-B, with the same "
            "total parameter budget, jumps twenty-nine-point-one. Yet thirty-B A-three-B loses "
            "just eight-point-three percent — seventy-two to seventy-five percent less damage."
        ),
        subtitle="90% pruning loss (Rel ΔNLL %): Qwen3-30B-A3B suffers 72–75% less damage than matched dense controls",
        breath=1.0,
    ),
    BeatSpec(
        id="ep02_b2_moe_anatomy",
        spoken=(
            "Let's open a mixture-of-experts layer. It holds a bank of one hundred twenty-eight "
            "small expert networks. When token vector x enters, a learned router picks just eight "
            "active experts, a sixteen-to-one routing ratio, assigns each a router weight, runs "
            "its mini-M L P of neurons, and sums their outputs."
        ),
        subtitle="Router activates <i>K</i> = 8 of <i>E</i> = 128 experts (ratio <i>E</i>/<i>K</i> = 16×) and sums weighted mini-MLPs",
        breath=1.0,
    ),
    BeatSpec(
        id="ep02_b3_hypotheses_ponder",
        spoken=(
            "That splits our puzzle into two competing stories. Hypothesis A: sharper neurons inside, "
            "with even router weights and ultra-sparse neurons in each expert. Or Hypothesis B: "
            "uneven router skew, where one or two favored experts get most energy while neurons "
            "inside stay dense and messy. Pause and guess which one wins."
        ),
        subtitle="Hypothesis A: Sharper neurons inside   vs.   Hypothesis B: Uneven router weights across experts",
        breath=2.6,
    ),
    BeatSpec(
        id="ep02_b4_two_rotations",
        spoken=(
            "We test them with two surgical rotations on those eight active experts. Native pruning "
            "keeps original neurons and skewed expert energies. First, imagine sealing each of the "
            "eight experts inside its own private room, and spinning the coordinate grid separately "
            "inside each room. Because nothing crosses the walls, every expert keeps its exact total "
            "energy — mathematically, that is a block-diagonal rotation, Q within. Second, tear down "
            "the walls and spin all eight experts together as one giant space — a global rotation, "
            "Q across — smearing the router's skewed energy flat."
        ),
        subtitle="<i>Q</i><sub>within</sub> spins inside each private room (energies intact)  ·  <i>Q</i><sub>across</sub> mixes across all 8",
        breath=1.0,
    ),
    BeatSpec(
        id="ep02_b5_exact_product",
        spoken=(
            "Now watch the exact algebra. Total Basis Privilege Ratio divides globally rotated "
            "pruning loss by native loss. Multiply by one, inserting within-rotated loss over "
            "itself, and it splits cleanly into two factors: blue B P R within for neuron "
            "cleanliness inside experts, times gold B P R inter for router skew across experts."
        ),
        subtitle="Exact product:  BPR<sub>across</sub> = BPR<sub>within</sub> (inside experts) × BPR<sub>inter</sub> (router skew)",
        breath=1.0,
    ),
    BeatSpec(
        id="ep02_b6_empirical_twist",
        spoken=(
            "Reveal the measurements across the routing ladder, from dense one-x up to thirty-two-x. "
            "Hypothesis A loses! Individual experts sit at two-point-seven to three-point-two, "
            "two to four times denser inside than dense models at six-point-six and ten-point-seven. "
            "Meanwhile, router skew climbs monotonically: one-x, one-point-six-five, "
            "two-point-two-eight, four-point-zero-nine."
        ),
        subtitle="Twist: MoE experts are 2–4× denser inside (BPR<sub>within</sub> ≈ 3) while router skew climbs 1.00× → 4.09×",
        breath=1.1,
    ),
    BeatSpec(
        id="ep02_b7_shared_control_hook",
        spoken=(
            "Qwen three-point-six thirty-five-B confirms this with a built-in control: every layer "
            "pairs routed experts with one always-on, five-hundred-twelve-neuron shared dense expert. "
            "Including that tiny unrouted block doubles pruning loss, three-point-six to seven-point-four "
            "percent at ninety, four-point-seven to nine-point-eight at ninety-two-point-two, and triples "
            "B P R within to eight-point-eight-nine. Wait: why did massive dense Qwen three thirty-two-B "
            "lose almost as much as tiny one-point-seven-B?"
        ),
        subtitle="Next in Ep. 03: Why did massive Qwen3-32B (+29.1%) lose almost as much as tiny 1.7B (+33.4%)?",
        breath=1.4,
    ),
]


def _make_expert_stack(
    gates: list[float],
    accent: str,
    mode: str,
    bar_w: float = 1.08,
    box_w: float = 2.45,
    row_buff: float = 0.12,
    seed: int = 11,
) -> VGroup:
    """Build 8 expert rows using engine.make_progress_bar + internal neuron spike strips."""
    rng = np.random.default_rng(seed)
    rows = VGroup()
    for k, g in enumerate(gates):
        elbl = math_text(f"<i>e</i><sub>{k + 1}</sub>", size=17, color=accent if (mode == "skew" and k < 2) else MUTED_3B)
        elbl.set_width(min(elbl.width, 0.28))

        gate_bar = make_progress_bar(
            width=bar_w,
            height=0.22,
            fill_frac=g,
            fill_color=accent if (mode != "skew" or k < 3) else MUTED_3B,
            bg_color=DARK_CARD,
            stroke_color=accent if (mode == "skew" and k < 2) else HAIRLINE,
        )

        box = RoundedRectangle(
            width=box_w,
            height=0.24,
            corner_radius=0.05,
            fill_color=DARK_CARD,
            fill_opacity=0.95,
            stroke_color=accent if (mode == "skew" and k < 2) else HAIRLINE,
            stroke_width=1.1 if (mode == "skew" and k < 2) else 0.85,
        )
        spikes = VGroup()
        n_s = 13
        x_start = box.get_left()[0] + 0.13
        x_step = (box_w - 0.26) / max(1, n_s - 1)
        for s_i in range(n_s):
            if mode == "sparse":
                is_hi = s_i == ((k * 3 + 2) % n_s)
                sh = 0.19 if is_hi else 0.03
                sc = GREEN_3B if is_hi else DIM_3B
                op = 0.96 if is_hi else 0.45
            elif mode == "skew":
                sh = float(rng.uniform(0.08, 0.185)) * (0.42 + 0.58 * g)
                sc = GOLD_3B if k < 2 else (BLUE_3B if k < 5 else DIM_3B)
                op = 0.92 if k < 2 else 0.72
            else:
                sh = float(rng.uniform(0.05, 0.18))
                sc = BLUE_3B if sh > 0.13 else MUTED_3B
                op = 0.90 if sh > 0.13 else 0.58
            sp = Rectangle(width=0.10, height=sh, fill_color=sc, fill_opacity=op, stroke_width=0)
            sp.move_to([x_start + s_i * x_step, box.get_bottom()[1] + 0.02 + sh / 2.0, 0.0])
            spikes.add(sp)

        row = VGroup(elbl, gate_bar, VGroup(box, spikes)).arrange(RIGHT, buff=0.14, aligned_edge=ORIGIN)
        rows.add(row)

    rows.arrange(DOWN, buff=row_buff, aligned_edge=LEFT)
    return rows


def _make_8x8_matrix(mode: str, center: np.ndarray, side: float = 2.12) -> VGroup:
    """Build 8x8 block matrix illustrating Native (I), Q_within (block-diag), or Q_across (dense)."""
    frame = RoundedRectangle(
        width=side,
        height=side,
        corner_radius=0.10,
        fill_color=DARK_CARD,
        fill_opacity=0.96,
        stroke_color=BLUE_3B if mode == "I" else (GREEN_3B if mode == "within" else RED_3B),
        stroke_width=1.5,
    ).move_to(center)
    cells = VGroup()
    inner = side - 0.18
    cell_s = inner / 8.0
    rng = np.random.default_rng(19)
    for r in range(8):
        for c in range(8):
            cx = center[0] - inner / 2.0 + (c + 0.5) * cell_s
            cy = center[1] + inner / 2.0 - (r + 0.5) * cell_s
            if mode == "I":
                bg_sq = Square(
                    side_length=cell_s * 0.84,
                    fill_color="#111A2C",
                    fill_opacity=0.55,
                    stroke_width=0,
                ).move_to([cx, cy, 0.0])
                cells.add(bg_sq)
                if r == c:
                    ln = Line(
                        [cx - cell_s * 0.34, cy + cell_s * 0.34, 0.0],
                        [cx + cell_s * 0.34, cy - cell_s * 0.34, 0.0],
                        color=BLUE_3B,
                        stroke_width=2.8,
                    )
                    cells.add(ln)
            elif mode == "within":
                if r == c:
                    sq = Square(
                        side_length=cell_s * 0.86,
                        fill_color=GREEN_3B,
                        fill_opacity=0.82,
                        stroke_color=WHITE,
                        stroke_width=0.6,
                    ).move_to([cx, cy, 0.0])
                else:
                    sq = Square(
                        side_length=cell_s * 0.82,
                        fill_color="#111A2C",
                        fill_opacity=0.55,
                        stroke_width=0,
                    ).move_to([cx, cy, 0.0])
                cells.add(sq)
            else:
                col_m = GOLD_3B if (r + c) % 2 == 0 else RED_3B
                sq = Square(
                    side_length=cell_s * 0.86,
                    fill_color=col_m,
                    fill_opacity=float(rng.uniform(0.38, 0.88)),
                    stroke_width=0,
                ).move_to([cx, cy, 0.0])
                cells.add(sq)
    return VGroup(frame, cells)


def _make_energy_profile(energies: list[float], color: str, base_center: np.ndarray, max_h: float = 1.18) -> VGroup:
    """Build an 8-bar expert energy profile sitting cleanly on a baseline."""
    base = Line(LEFT * 1.32, RIGHT * 1.32, stroke_color=HAIRLINE, stroke_width=1.4).move_to(base_center)
    bars = VGroup()
    for k, e in enumerate(energies):
        bh = max(0.06, max_h * e)
        b = Rectangle(
            width=0.23,
            height=bh,
            fill_color=color,
            fill_opacity=0.90,
            stroke_color=WHITE,
            stroke_width=0.55,
        )
        b.move_to([base_center[0] - 1.05 + k * 0.30, base.get_y() + bh / 2.0, 0.0])
        bars.add(b)
    return VGroup(base, bars)


class Episode02(ScaleregimeScene):
    ep_tag = EP_TAG
    ep_title = EP_TITLE
    beats = BEATS

    def _sync_wait(self, beat_t0: float, beat_id: str, frac: float) -> None:
        """Wait smoothly until `frac` of the beat's narration clip has elapsed."""
        dur = float(self.audio_map[beat_id]["duration"])
        target_t = beat_t0 + frac * dur
        rem = target_t - float(self.time)
        if rem > 0.05:
            self.wait(rem)

    def construct(self) -> None:
        # ------------------------------------------------------------------
        # Beat 1: Bridge from Ep. 1 & Matched 90% Pruning Mystery
        # ------------------------------------------------------------------
        with self.narrate("ep02_b1_bridge_mystery", breath=1.0):
            b1_t0 = float(self.time)
            title = ui_text("Scale vs. Routing", size=44, color=WHITE, weight=BOLD).move_to(UP * 0.40)
            sub = ui_text("Episode 02 · Inside the MoE Factorization", size=22, color=GOLD_3B).next_to(
                title, DOWN, buff=0.26
            )
            self.play(FadeIn(title, shift=UP * 0.14), FadeIn(sub, shift=UP * 0.08), run_time=0.80)
            self.wait(0.85)
            self.play(FadeOut(title), FadeOut(sub), run_time=0.50)

            ep1_pill_bg = RoundedRectangle(
                width=9.6,
                height=0.50,
                corner_radius=0.12,
                fill_color="#121A2B",
                fill_opacity=0.92,
                stroke_color=GOLD_3B,
                stroke_width=1.2,
                stroke_opacity=0.80,
            ).move_to(UP * 2.58)
            ep1_pill_txt = ui_text(
                "From Ep. 01: MoEs scored lower on neuron privilege — yet survive 90% pruning best!",
                size=18,
                color=GOLD_3B,
                weight=BOLD,
            ).move_to(ep1_pill_bg)
            fit_width(ep1_pill_txt, 9.2)
            ep1_banner = VGroup(ep1_pill_bg, ep1_pill_txt)

            ax = Axes(
                x_range=[0, 4, 1],
                y_range=[0, 40, 10],
                x_length=9.6,
                y_length=3.55,
                axis_config={"stroke_color": HAIRLINE, "include_tip": False},
            ).move_to(DOWN * 0.12)

            y_lbl_plain = ui_text(
                "90% Pruning Damage (% increase in next-token prediction loss)",
                size=17,
                color=GREY_3B,
                weight=BOLD,
            ).move_to(UP * 1.98)
            y_lbl_sym = math_text(
                f"90% Pruning Loss  ·  {cspan('% increase in prediction loss', GREY_3B)}  ({cspan('Rel ΔNLL %', WHITE)})",
                size=18,
                color=GREY_3B,
            ).move_to(UP * 1.98)

            y_ticks = VGroup(
                *[
                    ui_text(f"{yv}%", size=13, color=MUTED_3B).next_to(ax.c2p(0, yv), LEFT, buff=0.14)
                    for yv in (0, 10, 20, 30, 40)
                ]
            )

            specs = [
                (0.85, 33.4, BLUE_3B, "Qwen3-1.7B", "Dense · Same active neurons\n6,144 active per word"),
                (2.00, 8.3, GOLD_3B, "Qwen3-30B-A3B", "MoE · 8 of 128 experts\n6,144 active per word"),
                (3.15, 29.1, BLUE_3B, "Qwen3-32B", "Dense · Same total params\n25,600 active per word"),
            ]
            bars, lbls, vals = VGroup(), VGroup(), VGroup()
            for x_pos, val, col, name, desc in specs:
                p0 = ax.c2p(x_pos, 0)
                p1 = ax.c2p(x_pos, val)
                bh = max(0.08, p1[1] - p0[1])
                bar = RoundedRectangle(
                    width=1.18,
                    height=bh,
                    corner_radius=0.06,
                    fill_color=col,
                    fill_opacity=0.88,
                    stroke_color=WHITE,
                    stroke_width=0.9,
                )
                bar.move_to([p0[0], p0[1] + bh / 2.0, 0.0])
                bars.add(bar)

                t_name = ui_text(name, size=19, color=col, weight=BOLD).next_to(p0, DOWN, buff=0.14)
                t_desc = ui_text(desc, size=13, color=MUTED_3B).next_to(t_name, DOWN, buff=0.06)
                fit_width(t_desc, 2.45)
                lbls.add(VGroup(t_name, t_desc))

                v_txt = ui_text(
                    f"+{val:.1f}%",
                    size=24,
                    color=GREEN_3B if val < 15 else RED_3B,
                    weight=BOLD,
                ).next_to(bar, UP, buff=0.12)
                vals.add(v_txt)

            self.play(FadeIn(ep1_banner, shift=DOWN * 0.10), run_time=0.85)
            self.play(Create(ax), FadeIn(y_ticks), FadeIn(y_lbl_plain), run_time=0.95)
            self._sync_wait(b1_t0, "ep02_b1_bridge_mystery", 0.28)
            self.play(ReplacementTransform(y_lbl_plain, y_lbl_sym), run_time=0.75)

            self._sync_wait(b1_t0, "ep02_b1_bridge_mystery", 0.48)
            self.play(FadeIn(bars[0], shift=UP * 0.25), FadeIn(lbls[0]), FadeIn(vals[0]), run_time=1.0)

            self._sync_wait(b1_t0, "ep02_b1_bridge_mystery", 0.66)
            self.play(FadeIn(bars[2], shift=UP * 0.25), FadeIn(lbls[2]), FadeIn(vals[2]), run_time=1.0)

            self._sync_wait(b1_t0, "ep02_b1_bridge_mystery", 0.78)
            self.play(FadeIn(bars[1], shift=UP * 0.25), FadeIn(lbls[1]), FadeIn(vals[1]), run_time=1.1)

            ref_y = ax.c2p(2.0, 31.2)[1]
            ref_dash = DashedLine(
                [ax.c2p(1.22, 31.2)[0], ref_y, 0.0],
                [ax.c2p(2.78, 31.2)[0], ref_y, 0.0],
                color=MUTED_3B,
                stroke_width=1.4,
            )
            drop_arr = Arrow(
                [ax.c2p(2.0, 30.8)[0], ref_y, 0.0],
                vals[1].get_top() + UP * 0.10,
                buff=0.06,
                color=GREEN_3B,
                stroke_width=3.2,
                max_tip_length_to_length_ratio=0.18,
            )
            win_bg = RoundedRectangle(
                width=2.55,
                height=0.46,
                corner_radius=0.10,
                fill_color="#0D1F1A",
                fill_opacity=0.95,
                stroke_color=GREEN_3B,
                stroke_width=1.4,
            ).move_to(ax.c2p(2.0, 22.8))
            win_txt = ui_text("72–75% less damage!", size=16, color=GREEN_3B, weight=BOLD).move_to(win_bg)
            win_badge = VGroup(win_bg, win_txt)

            self._sync_wait(b1_t0, "ep02_b1_bridge_mystery", 0.86)
            self.play(Create(ref_dash), Create(drop_arr), FadeIn(win_badge), run_time=1.1)
            self.play(
                Indicate(bars[1], color=GOLD_3B, scale_factor=1.06),
                Indicate(win_badge, color=GREEN_3B, scale_factor=1.05),
                run_time=1.1,
            )

        moe_anchor = VGroup(bars[1], lbls[1][0])
        self.clear_stage(moe_anchor, run_time=0.50)

        # ------------------------------------------------------------------
        # Beat 2: Visual Anatomy of a Mixture-of-Experts Layer
        # ------------------------------------------------------------------
        with self.narrate("ep02_b2_moe_anatomy", breath=1.0):
            b2_t0 = float(self.time)
            layer_title = ui_text(
                "Inside One Mixture-of-Experts Layer  (Qwen3-30B-A3B)",
                size=22,
                color=GOLD_3B,
                weight=BOLD,
            ).move_to(UP * 2.62)
            self.play(ReplacementTransform(moe_anchor, layer_title), run_time=0.85)

            tok_box = RoundedRectangle(
                width=1.25,
                height=0.86,
                corner_radius=0.12,
                fill_color=DARK_CARD,
                fill_opacity=0.96,
                stroke_color=BLUE_3B,
                stroke_width=1.8,
            ).move_to(LEFT * 5.45 + UP * 0.45)
            tok_txt = VGroup(
                ui_text("Token", size=14, color=MUTED_3B),
                math_text(f"vector {cspan('x', BLUE_3B)}", size=20, color=WHITE),
            ).arrange(DOWN, buff=0.05).move_to(tok_box)
            tok_node = VGroup(tok_box, tok_txt)

            rtr_box = RoundedRectangle(
                width=1.45,
                height=0.96,
                corner_radius=0.14,
                fill_color="#1A1610",
                fill_opacity=0.96,
                stroke_color=GOLD_3B,
                stroke_width=2.0,
            ).move_to(LEFT * 3.55 + UP * 0.45)
            rtr_txt = VGroup(
                ui_text("Router", size=20, color=GOLD_3B, weight=BOLD),
                ui_text("Top-8 gate", size=13, color=MUTED_3B),
            ).arrange(DOWN, buff=0.05).move_to(rtr_box)
            rtr_node = VGroup(rtr_box, rtr_txt)

            arr_x_rtr = Arrow(
                tok_node.get_right(),
                rtr_node.get_left(),
                buff=0.08,
                color=BLUE_3B,
                stroke_width=3.0,
            )

            bank_frame = RoundedRectangle(
                width=3.20,
                height=1.55,
                corner_radius=0.10,
                fill_color=DARK_CARD,
                fill_opacity=0.92,
                stroke_color=HAIRLINE,
                stroke_width=1.2,
            ).move_to(LEFT * 4.35 + DOWN * 1.45)
            bank_dots = VGroup()
            active_indices = {7, 21, 38, 52, 69, 86, 103, 119}
            active_tiles = VGroup()
            for idx_e in range(128):
                rr, cc = divmod(idx_e, 16)
                tx = bank_frame.get_left()[0] + 0.22 + cc * 0.184
                ty = bank_frame.get_top()[1] - 0.19 - rr * 0.168
                tile = RoundedRectangle(
                    width=0.13,
                    height=0.11,
                    corner_radius=0.02,
                    fill_color=DIM_3B,
                    fill_opacity=0.55,
                    stroke_width=0,
                ).move_to([tx, ty, 0.0])
                bank_dots.add(tile)
                if idx_e in active_indices:
                    active_tiles.add(tile)

            bank_lbl_plain = ui_text("128 small expert networks", size=14, color=MUTED_3B, weight=BOLD).next_to(
                bank_frame, DOWN, buff=0.10
            )
            ratio_badge_bg = RoundedRectangle(
                width=3.20,
                height=0.40,
                corner_radius=0.08,
                fill_color="#1A1610",
                fill_opacity=0.94,
                stroke_color=GOLD_3B,
                stroke_width=1.2,
            ).next_to(bank_frame, DOWN, buff=0.08)
            ratio_badge_txt = math_text(
                f"{cspan('K = 8', GOLD_3B)} of {cspan('E = 128', WHITE)}  ·  {cspan('E/K = 16×', GOLD_3B)}",
                size=16,
                color=WHITE,
            ).move_to(ratio_badge_bg)
            ratio_badge = VGroup(ratio_badge_bg, ratio_badge_txt)

            anat_gates = [0.78, 0.64, 0.52, 0.44, 0.36, 0.30, 0.24, 0.19]
            expert_rows = _make_expert_stack(
                gates=anat_gates,
                accent=GOLD_3B,
                mode="anatomy",
                bar_w=1.12,
                box_w=2.45,
                row_buff=0.14,
                seed=7,
            )
            expert_rows.move_to(RIGHT * 1.05 + DOWN * 0.12)

            # Cleanly separated column headers (zero overlap!)
            hdr_gate = math_text(f"Weight {cspan('g', GOLD_3B)}<sub>k</sub>", size=14, color=GOLD_3B)
            hdr_gate.move_to([expert_rows[0][1].get_center()[0], expert_rows.get_top()[1] + 0.26, 0.0])
            hdr_mlp = ui_text("Mini-MLP neurons", size=14, color=BLUE_3B, weight=BOLD)
            hdr_mlp.move_to([expert_rows[0][2].get_center()[0], expert_rows.get_top()[1] + 0.26, 0.0])

            fan_lines = VGroup(
                *[
                    Line(
                        rtr_node.get_right() + RIGHT * 0.04,
                        row.get_left() + LEFT * 0.08,
                        color=GOLD_3B,
                        stroke_width=1.8 if r_i < 3 else 1.2,
                        stroke_opacity=0.80 if r_i < 3 else 0.48,
                    )
                    for r_i, row in enumerate(expert_rows)
                ]
            )

            sum_box = RoundedRectangle(
                width=1.15,
                height=1.05,
                corner_radius=0.14,
                fill_color="#0F1C18",
                fill_opacity=0.96,
                stroke_color=GREEN_3B,
                stroke_width=2.0,
            ).move_to(RIGHT * 5.25 + DOWN * 0.12)
            sum_txt = VGroup(
                math_text(f"{cspan('Σ', GREEN_3B)}", size=34, color=GREEN_3B),
                ui_text("Sum", size=14, color=GREY_3B, weight=BOLD),
            ).arrange(DOWN, buff=0.02).move_to(sum_box)
            sum_node = VGroup(sum_box, sum_txt)

            sum_lines = VGroup(
                *[
                    Line(
                        row.get_right() + RIGHT * 0.06,
                        sum_node.get_left() + LEFT * 0.04,
                        color=GREEN_3B,
                        stroke_width=1.3,
                        stroke_opacity=0.55,
                    )
                    for row in expert_rows
                ]
            )

            out_eq = math_text(
                f"Σ {cspan('g', GOLD_3B)}<sub>k</sub> · Expert<sub>k</sub>({cspan('x', BLUE_3B)})",
                size=16,
                color=GREEN_3B,
            ).next_to(sum_node, DOWN, buff=0.20)
            fit_width(out_eq, 1.85)

            self.play(FadeIn(bank_frame), FadeIn(bank_dots), FadeIn(bank_lbl_plain), run_time=1.3)
            self._sync_wait(b2_t0, "ep02_b2_moe_anatomy", 0.24)
            self.play(FadeIn(tok_node, shift=RIGHT * 0.15), Create(arr_x_rtr), FadeIn(rtr_node), run_time=1.2)

            self._sync_wait(b2_t0, "ep02_b2_moe_anatomy", 0.38)
            self.play(
                *[t.animate.set_fill(GOLD_3B, opacity=0.98) for t in active_tiles],
                ReplacementTransform(bank_lbl_plain, ratio_badge),
                run_time=1.3,
            )

            self._sync_wait(b2_t0, "ep02_b2_moe_anatomy", 0.54)
            self.play(
                Create(fan_lines),
                FadeIn(hdr_gate),
                FadeIn(hdr_mlp),
                LaggedStart(*[FadeIn(r, shift=RIGHT * 0.12) for r in expert_rows], lag_ratio=0.07),
                run_time=2.0,
            )

            self._sync_wait(b2_t0, "ep02_b2_moe_anatomy", 0.72)
            pulse_in = Dot(tok_node.get_center(), color=BLUE_3B, radius=0.09)
            self.play(FadeIn(pulse_in), run_time=0.2)
            self.play(pulse_in.animate.move_to(rtr_node.get_center()).set_color(GOLD_3B), run_time=0.5)
            self.remove(pulse_in)

            pulses = VGroup(*[Dot(rtr_node.get_right(), color=GOLD_3B, radius=0.065) for _ in range(8)])
            self.play(
                *[pulses[i].animate.move_to(expert_rows[i][2].get_center()) for i in range(8)],
                run_time=0.8,
            )
            self.play(
                Create(sum_lines),
                FadeIn(sum_node),
                FadeIn(out_eq),
                *[pulses[i].animate.set_color(GREEN_3B).move_to(sum_node.get_center()) for i in range(8)],
                run_time=1.0,
            )
            self.play(FadeOut(pulses), Indicate(sum_node, color=GREEN_3B, scale_factor=1.06), run_time=0.75)

        self.clear_stage(expert_rows, run_time=0.50)

        # ------------------------------------------------------------------
        # Beat 3: Two Competing Hypotheses + Pause & Ponder
        # ------------------------------------------------------------------
        with self.narrate("ep02_b3_hypotheses_ponder", breath=2.6):
            b3_t0 = float(self.time)

            def make_hyp_panel(
                title_str: str,
                sub_str: str,
                accent: str,
                gates: list[float],
                mode: str,
                x_center: float,
                seed: int,
            ) -> VGroup:
                stack = _make_expert_stack(
                    gates=gates,
                    accent=accent,
                    mode=mode,
                    bar_w=1.08,
                    box_w=2.45,
                    row_buff=0.11,
                    seed=seed,
                )
                col_g = math_text(f"Weight {cspan('g', accent)}<sub>k</sub>", size=14, color=accent)
                col_n = ui_text("Neurons inside", size=14, color=GREY_3B, weight=BOLD)
                col_g.move_to([stack[0][1].get_center()[0], stack.get_top()[1] + 0.22, 0.0])
                col_n.move_to([stack[0][2].get_center()[0], stack.get_top()[1] + 0.22, 0.0])

                sub_t = ui_text(sub_str, size=14, color=MUTED_3B).next_to(VGroup(col_g, col_n), UP, buff=0.14)
                hdr_t = ui_text(title_str, size=21, color=accent, weight=BOLD).next_to(sub_t, UP, buff=0.08)

                inner = VGroup(hdr_t, sub_t, col_g, col_n, stack)
                card = RoundedRectangle(
                    width=5.45,
                    height=4.42,
                    corner_radius=0.14,
                    fill_color="#0D1422",
                    fill_opacity=0.82,
                    stroke_color=accent,
                    stroke_width=1.4,
                    stroke_opacity=0.75,
                )
                inner.move_to(card.get_center())
                grp = VGroup(card, hdr_t, sub_t, col_g, col_n, stack)
                grp.move_to([x_center, -0.35, 0.0])
                return grp

            left_panel = make_hyp_panel(
                "Hypothesis A · Sharper Neurons",
                "Even router weights · ultra-sparse neurons inside",
                BLUE_3B,
                [0.60, 0.57, 0.62, 0.55, 0.59, 0.54, 0.58, 0.56],
                mode="sparse",
                x_center=-3.12,
                seed=11,
            )
            right_panel = make_hyp_panel(
                "Hypothesis B · Uneven Router Skew",
                "1–2 favored experts dominate · dense neurons inside",
                GOLD_3B,
                [0.96, 0.72, 0.44, 0.26, 0.16, 0.10, 0.07, 0.04],
                mode="skew",
                x_center=3.12,
                seed=23,
            )
            vs_badge = ui_text("vs", size=24, color=MUTED_3B, weight=BOLD).move_to([0.0, -0.35, 0.0])

            expert_rows_copy = expert_rows.copy()
            self.add(expert_rows_copy)

            self._sync_wait(b3_t0, "ep02_b3_hypotheses_ponder", 0.12)
            self.play(
                ReplacementTransform(expert_rows, left_panel[5]),
                FadeIn(left_panel[0]),
                FadeIn(left_panel[1]),
                FadeIn(left_panel[2]),
                FadeIn(left_panel[3]),
                FadeIn(left_panel[4]),
                run_time=1.7,
            )

            self._sync_wait(b3_t0, "ep02_b3_hypotheses_ponder", 0.44)
            self.play(
                FadeIn(vs_badge),
                ReplacementTransform(expert_rows_copy, right_panel[5]),
                FadeIn(right_panel[0]),
                FadeIn(right_panel[1]),
                FadeIn(right_panel[2]),
                FadeIn(right_panel[3]),
                FadeIn(right_panel[4]),
                run_time=1.8,
            )

            # Time the Pause & Ponder badge right when narration says "Pause and guess which one wins."
            self._sync_wait(b3_t0, "ep02_b3_hypotheses_ponder", 0.84)
            self.ponder(
                "Pause & predict: cleaner neurons inside, or router skew across experts?",
                hold=2.8,
                highlight=[left_panel, right_panel],
            )

        skew_anchor = right_panel[5]
        self.clear_stage(skew_anchor, run_time=0.50)

        # ------------------------------------------------------------------
        # Beat 4: Surgical Experiment — Native vs. Q_within vs. Q_across
        # ------------------------------------------------------------------
        with self.narrate("ep02_b4_two_rotations", breath=1.0):
            b4_t0 = float(self.time)
            skewed = [0.98, 0.72, 0.50, 0.35, 0.24, 0.17, 0.13, 0.10]
            uniform = [0.40] * 8

            cx_1, cx_2, cx_3 = -4.15, 0.0, 4.15
            mat_y = 0.62
            bar_base_y = -1.78

            m_nat = _make_8x8_matrix("I", np.array([cx_1, mat_y, 0.0]), side=2.12)
            p_nat = _make_energy_profile(skewed, BLUE_3B, np.array([cx_1, bar_base_y, 0.0]), max_h=1.18)
            t1_main = math_text(f"1. Native  ({cspan('I', BLUE_3B)})", size=21, color=BLUE_3B).move_to([cx_1, 2.38, 0.0])
            t1_sub = ui_text("Original neurons & energies", size=14, color=MUTED_3B).move_to([cx_1, 2.02, 0.0])
            c1_bot = ui_text("Skewed expert energies", size=14, color=BLUE_3B, weight=BOLD).move_to([cx_1, -2.06, 0.0])
            loss_nat_tag = math_text(
                f"Native loss: {rspan('ΔNLL<sub>nat</sub>', BLUE_3B)}",
                size=16,
                color=GREY_3B,
            ).move_to([cx_1, -2.46, 0.0])

            m_wit = _make_8x8_matrix("within", np.array([cx_2, mat_y, 0.0]), side=2.12)
            p_wit = _make_energy_profile(skewed, GREEN_3B, np.array([cx_2, bar_base_y, 0.0]), max_h=1.18)
            t2_plain = ui_text("2. Spin inside each room", size=19, color=GREEN_3B, weight=BOLD).move_to([cx_2, 2.38, 0.0])
            t2_sym = math_text(f"2. {rspan('<i>Q</i><sub>within</sub>', GREEN_3B)}  (Block-diagonal)", size=21, color=GREEN_3B).move_to([cx_2, 2.38, 0.0])
            t2_sub = ui_text("Sealed rooms · spin separately", size=14, color=MUTED_3B).move_to([cx_2, 2.02, 0.0])
            c2_bot = ui_text("Block energies UNCHANGED!", size=14, color=GREEN_3B, weight=BOLD).move_to([cx_2, -2.06, 0.0])
            loss_wit_tag = math_text(
                f"Within loss: {rspan('ΔNLL<sub>within</sub>', GREEN_3B)}",
                size=16,
                color=GREY_3B,
            ).move_to([cx_2, -2.46, 0.0])

            m_acr = _make_8x8_matrix("across", np.array([cx_3, mat_y, 0.0]), side=2.12)
            p_acr_start = _make_energy_profile(skewed, GOLD_3B, np.array([cx_3, bar_base_y, 0.0]), max_h=1.18)
            p_acr_flat = _make_energy_profile(uniform, RED_3B, np.array([cx_3, bar_base_y, 0.0]), max_h=1.18)
            t3_plain = ui_text("3. Tear down the walls", size=19, color=RED_3B, weight=BOLD).move_to([cx_3, 2.38, 0.0])
            t3_sym = math_text(f"3. {rspan('<i>Q</i><sub>across</sub>', RED_3B)}  (Mix across all 8)", size=21, color=RED_3B).move_to([cx_3, 2.38, 0.0])
            t3_sub = ui_text("Spin all 8 experts together", size=14, color=MUTED_3B).move_to([cx_3, 2.02, 0.0])
            c3_bot = ui_text("Router skew DESTROYED!", size=14, color=RED_3B, weight=BOLD).move_to([cx_3, -2.06, 0.0])
            loss_acr_tag = math_text(
                f"Global loss: {rspan('ΔNLL<sub>across</sub>', RED_3B)}",
                size=16,
                color=GREY_3B,
            ).move_to([cx_3, -2.46, 0.0])

            a12 = Arrow(m_nat.get_right(), m_wit.get_left(), buff=0.16, color=GREEN_3B, stroke_width=3.2)
            a23 = Arrow(m_wit.get_right(), m_acr.get_left(), buff=0.16, color=RED_3B, stroke_width=3.2)

            self.play(
                ReplacementTransform(skew_anchor, p_nat),
                FadeIn(t1_main),
                FadeIn(t1_sub),
                FadeIn(m_nat),
                FadeIn(c1_bot),
                FadeIn(loss_nat_tag),
                run_time=1.7,
            )

            self._sync_wait(b4_t0, "ep02_b4_two_rotations", 0.24)
            p_nat_copy = p_nat.copy()
            self.add(p_nat_copy)
            self.play(Create(a12), FadeIn(t2_plain), FadeIn(t2_sub), FadeIn(m_wit), run_time=1.2)
            self._sync_wait(b4_t0, "ep02_b4_two_rotations", 0.45)
            self.play(
                ReplacementTransform(t2_plain, t2_sym),
                ReplacementTransform(p_nat_copy, p_wit),
                FadeIn(c2_bot),
                FadeIn(loss_wit_tag),
                run_time=1.4,
            )
            self.play(Indicate(p_wit[1], color=GREEN_3B, scale_factor=1.06), run_time=0.95)

            self._sync_wait(b4_t0, "ep02_b4_two_rotations", 0.66)
            p_wit_copy = p_wit.copy()
            self.add(p_wit_copy)
            self.play(
                Create(a23),
                FadeIn(t3_plain),
                FadeIn(t3_sub),
                FadeIn(m_acr),
                ReplacementTransform(p_wit_copy, p_acr_start),
                run_time=1.2,
            )
            self._sync_wait(b4_t0, "ep02_b4_two_rotations", 0.78)
            self.play(
                ReplacementTransform(t3_plain, t3_sym),
                Transform(p_acr_start, p_acr_flat),
                FadeIn(c3_bot),
                FadeIn(loss_acr_tag),
                run_time=1.6,
            )
            self.play(Indicate(p_acr_start[1], color=RED_3B, scale_factor=1.05), run_time=0.85)

        loss_anchors = VGroup(loss_nat_tag, loss_wit_tag, loss_acr_tag)
        self.clear_stage(loss_anchors, run_time=0.50)

        # ------------------------------------------------------------------
        # Beat 5: Exact Algebraic Factorization (ReplacementTransform)
        # ------------------------------------------------------------------
        with self.narrate("ep02_b5_exact_product", breath=1.0):
            b5_t0 = float(self.time)
            legend_target = VGroup(
                loss_nat_tag.copy().scale(0.95),
                loss_wit_tag.copy().scale(0.95),
                loss_acr_tag.copy().scale(0.95),
            ).arrange(RIGHT, buff=0.75).move_to(UP * 2.48)

            self.play(
                Transform(loss_nat_tag, legend_target[0]),
                Transform(loss_wit_tag, legend_target[1]),
                Transform(loss_acr_tag, legend_target[2]),
                run_time=0.85,
            )

            eq1 = math_text(
                f"{cspan('BPR', WHITE)}<sub>across</sub>  =  "
                f"{rspan('ΔNLL<sub>across</sub>', RED_3B)} / {rspan('ΔNLL<sub>nat</sub>', BLUE_3B)}",
                size=40,
            ).move_to(UP * 0.85)
            eq1_note = ui_text(
                "Total Basis Privilege Ratio: globally rotated loss ÷ native loss",
                size=18,
                color=MUTED_3B,
            ).next_to(eq1, DOWN, buff=0.35)

            self.play(Write(eq1), FadeIn(eq1_note, shift=UP * 0.08), run_time=1.4)

            self._sync_wait(b5_t0, "ep02_b5_exact_product", 0.30)
            one_pill_bg = RoundedRectangle(
                width=4.35,
                height=0.58,
                corner_radius=0.10,
                fill_color="#0F1F16",
                fill_opacity=0.95,
                stroke_color=GREEN_3B,
                stroke_width=1.4,
            ).move_to(DOWN * 0.45)
            one_pill_txt = math_text(
                f"Insert  ×  ({rspan('ΔNLL<sub>within</sub>', GREEN_3B)} / {rspan('ΔNLL<sub>within</sub>', GREEN_3B)})  =  {cspan('1', GREEN_3B)}",
                size=21,
                color=WHITE,
            ).move_to(one_pill_bg)
            one_pill = VGroup(one_pill_bg, one_pill_txt)

            self.play(FadeOut(eq1_note), FadeIn(one_pill, shift=UP * 0.12), run_time=0.95)
            self.wait(0.65)

            eq2 = math_text(
                f"{cspan('BPR', WHITE)}<sub>across</sub>  =  "
                f"({rspan('ΔNLL<sub>within</sub>', GREEN_3B)} / {rspan('ΔNLL<sub>nat</sub>', BLUE_3B)})"
                f"  ×  "
                f"({rspan('ΔNLL<sub>across</sub>', RED_3B)} / {rspan('ΔNLL<sub>within</sub>', GREEN_3B)})",
                size=32,
            ).move_to(UP * 0.85)
            fit_width(eq2, 11.6)

            self.play(ReplacementTransform(eq1, eq2), FadeOut(one_pill, shift=UP * 0.25), run_time=1.35)

            b_left = Brace(
                Line(
                    [eq2.get_center()[0] - 2.65, eq2.get_bottom()[1] - 0.05, 0],
                    [eq2.get_center()[0] + 0.95, eq2.get_bottom()[1] - 0.05, 0],
                ),
                DOWN,
                color=BLUE_3B,
            )
            b_right = Brace(
                Line(
                    [eq2.get_center()[0] + 1.55, eq2.get_bottom()[1] - 0.05, 0],
                    [eq2.get_right()[0] - 0.05, eq2.get_bottom()[1] - 0.05, 0],
                ),
                DOWN,
                color=GOLD_3B,
            )
            bl_txt = ui_text("Scrambling neurons inside", size=16, color=BLUE_3B, weight=BOLD).next_to(b_left, DOWN, buff=0.10)
            br_txt = ui_text("Erasing router skew across", size=16, color=GOLD_3B, weight=BOLD).next_to(b_right, DOWN, buff=0.10)
            self.play(FadeIn(b_left), FadeIn(bl_txt), FadeIn(b_right), FadeIn(br_txt), run_time=0.95)

            self._sync_wait(b5_t0, "ep02_b5_exact_product", 0.64)
            eq3 = math_text(
                f"{cspan('BPR', WHITE)}<sub>across</sub>  =  "
                f"{rspan('BPR<sub>within</sub>', BLUE_3B)}  ×  {rspan('BPR<sub>inter</sub>', GOLD_3B)}",
                size=44,
            ).move_to(UP * 0.72)

            def make_factor_card(sym_markup: str, title_s: str, sub_s: str, col: str, x_pos: float) -> VGroup:
                card = RoundedRectangle(
                    width=5.15,
                    height=1.62,
                    corner_radius=0.14,
                    fill_color=DARK_CARD,
                    fill_opacity=0.95,
                    stroke_color=col,
                    stroke_width=1.7,
                ).move_to([x_pos, -1.18, 0.0])
                sym = math_text(sym_markup, size=28, color=col).move_to(card.get_center() + UP * 0.36)
                t_m = ui_text(title_s, size=18, color=WHITE, weight=BOLD).move_to(card.get_center() + DOWN * 0.08)
                t_s = ui_text(sub_s, size=14, color=MUTED_3B).move_to(card.get_center() + DOWN * 0.44)
                return VGroup(card, sym, t_m, t_s)

            card_w = make_factor_card(
                "BPR<sub>within</sub>",
                "Neuron cleanliness inside experts",
                "Tests Hypothesis A  (internal neuron axes)",
                BLUE_3B,
                -2.90,
            )
            card_i = make_factor_card(
                "BPR<sub>inter</sub>",
                "Router energy skew across experts",
                "Tests Hypothesis B  (coarse expert routing)",
                GOLD_3B,
                2.90,
            )

            self.play(
                FadeOut(b_left),
                FadeOut(bl_txt),
                FadeOut(b_right),
                FadeOut(br_txt),
                ReplacementTransform(eq2, eq3),
                run_time=1.3,
            )
            self.play(FadeIn(card_w, shift=UP * 0.14), FadeIn(card_i, shift=UP * 0.14), run_time=1.0)
            self.play(Indicate(eq3, color=GOLD_3B, scale_factor=1.04), run_time=0.95)

        self.clear_stage(eq3, run_time=0.50)

        # ------------------------------------------------------------------
        # Beat 6: Empirical Twist Across the Routing Sparsity Ladder (E/K)
        # ------------------------------------------------------------------
        with self.narrate("ep02_b6_empirical_twist", breath=1.1):
            b6_t0 = float(self.time)
            self.play(eq3.animate.scale(0.62).move_to(UP * 2.66), run_time=0.70)

            ax = Axes(
                x_range=[-0.55, 3.65, 1],
                y_range=[0, 13.0, 3],
                x_length=8.2,
                y_length=3.85,
                axis_config={"stroke_color": HAIRLINE, "include_tip": False},
            ).move_to(LEFT * 1.48 + DOWN * 0.12)

            y_lbl = ui_text("Basis Privilege Ratio (90% pruned)", size=16, color=MUTED_3B, weight=BOLD).next_to(
                ax.y_axis, UP, buff=0.14
            ).shift(RIGHT * 1.35)

            y_ticks = VGroup(
                *[
                    ui_text(str(yv), size=13, color=MUTED_3B).next_to(ax.c2p(-0.55, yv), LEFT, buff=0.12)
                    for yv in (0, 3, 6, 9, 12)
                ]
            )

            models = [
                "Qwen3-1.7B\n(1× Dense)",
                "OLMoE\n(8× MoE)",
                "30B-A3B\n(16× MoE)",
                "35B-A3B\n(32× MoE)",
            ]
            within_v = [6.61, 3.06, 3.22, 2.71]
            inter_v = [1.00, 1.65, 2.28, 4.09]
            across_v = [6.61, 5.05, 7.35, 11.07]

            ref_y = ax.c2p(0, 10.74)[1]
            ref_line = DashedLine(
                [ax.c2p(-0.48, 10.74)[0], ref_y, 0.0],
                [ax.c2p(3.55, 10.74)[0], ref_y, 0.0],
                color=RED_3B,
                stroke_width=1.8,
            )
            ref_lbl = ui_text("Dense 14B within = 10.74", size=14, color=RED_3B, weight=BOLD).move_to(
                [ax.c2p(1.10, 10.74)[0], ref_y + 0.22, 0.0]
            )

            bw = 0.34
            w_bars, i_bars, a_bars = VGroup(), VGroup(), VGroup()
            w_lbls, i_lbls, a_lbls = VGroup(), VGroup(), VGroup()
            x_lbls = VGroup()
            inter_pts: list[np.ndarray] = []

            for idx, (m, wv, iv, av) in enumerate(zip(models, within_v, inter_v, across_v)):
                xl = ui_text(m, size=14, color=WHITE, weight=BOLD).next_to(ax.c2p(idx, 0), DOWN, buff=0.14)
                x_lbls.add(xl)

                for grp_b, grp_t, dx, val, col, fmt in [
                    (w_bars, w_lbls, -0.27, wv, BLUE_3B, f"{wv:.2f}"),
                    (i_bars, i_lbls, 0.0, iv, GOLD_3B, f"{iv:.2f}×"),
                    (a_bars, a_lbls, 0.27, av, PURPLE_3B, f"{av:.2f}"),
                ]:
                    p0 = ax.c2p(idx + dx, 0)
                    p1 = ax.c2p(idx + dx, val)
                    bh = max(0.06, p1[1] - p0[1])
                    bar = Rectangle(
                        width=bw,
                        height=bh,
                        fill_color=col,
                        fill_opacity=0.90,
                        stroke_color=WHITE,
                        stroke_width=0.5,
                    )
                    bar.move_to([p0[0], p0[1] + bh / 2.0, 0.0])
                    grp_b.add(bar)

                    if dx == 0.0:
                        inter_pts.append(p1)
                        t_raw = ui_text(fmt, size=12, color=GOLD_3B, weight=BOLD)
                        pill = RoundedRectangle(
                            width=t_raw.width + 0.14,
                            height=t_raw.height + 0.08,
                            corner_radius=0.05,
                            fill_color="#0A0E17",
                            fill_opacity=0.92,
                            stroke_width=0,
                        )
                        t_grp = VGroup(pill, t_raw).move_to(p1 + UP * 0.25)
                        grp_t.add(t_grp)
                    else:
                        t = ui_text(fmt, size=13, color=col, weight=BOLD).next_to(bar, UP, buff=0.07)
                        grp_t.add(t)

            trend = VGroup(*[Line(inter_pts[k], inter_pts[k + 1], color=GOLD_3B, stroke_width=3.0) for k in range(3)])
            trend_glow = glow_mobject(trend, color=GOLD_3B, width_mult=2.4, opacity=0.25)
            dots = VGroup(*[Dot(pt, color=WHITE, radius=0.055) for pt in inter_pts])

            leg = VGroup(
                VGroup(
                    Square(0.18, fill_color=BLUE_3B, fill_opacity=0.92, stroke_width=0),
                    math_text("BPR<sub>within</sub>  (inside)", size=16, color=BLUE_3B),
                ).arrange(RIGHT, buff=0.12),
                VGroup(
                    Square(0.18, fill_color=GOLD_3B, fill_opacity=0.92, stroke_width=0),
                    math_text("BPR<sub>inter</sub>   (router)", size=16, color=GOLD_3B),
                ).arrange(RIGHT, buff=0.12),
                VGroup(
                    Square(0.18, fill_color=PURPLE_3B, fill_opacity=0.92, stroke_width=0),
                    math_text("BPR<sub>across</sub> (total)", size=16, color=PURPLE_3B),
                ).arrange(RIGHT, buff=0.12),
            ).arrange(DOWN, aligned_edge=LEFT, buff=0.16).move_to([4.62, 1.32, 0.0])

            def make_twist_card(title_s: str, body_s: str, col: str, y_pos: float) -> VGroup:
                bg = RoundedRectangle(
                    width=2.95,
                    height=1.18,
                    corner_radius=0.12,
                    fill_color=DARK_CARD,
                    fill_opacity=0.95,
                    stroke_color=col,
                    stroke_width=1.5,
                ).move_to([4.62, y_pos, 0.0])
                t1 = ui_text(title_s, size=15, color=col, weight=BOLD).move_to(bg.get_center() + UP * 0.28)
                t2 = ui_text(body_s, size=13, color=WHITE).move_to(bg.get_center() + DOWN * 0.18)
                fit_width(t1, 2.70)
                fit_width(t2, 2.70)
                return VGroup(bg, t1, t2)

            card_lose = make_twist_card(
                "Hypothesis A LOSES!",
                "MoE experts are 2–4×\nDENSER inside (2.7–3.2)",
                RED_3B,
                -0.12,
            )
            card_win = make_twist_card(
                "Hypothesis B WINS!",
                "Router skew climbs\n1.00× → 1.65 → 2.28 → 4.09×",
                GOLD_3B,
                -1.52,
            )

            self.play(
                Create(ax),
                FadeIn(y_ticks),
                FadeIn(y_lbl),
                FadeIn(x_lbls),
                FadeIn(leg),
                Create(ref_line),
                FadeIn(ref_lbl),
                run_time=1.3,
            )

            self._sync_wait(b6_t0, "ep02_b6_empirical_twist", 0.22)
            self.play(
                LaggedStart(*[FadeIn(b, shift=UP * 0.18) for b in w_bars], lag_ratio=0.12),
                LaggedStart(*[FadeIn(t) for t in w_lbls], lag_ratio=0.12),
                run_time=1.8,
            )
            self.play(FadeIn(card_lose, shift=LEFT * 0.12), run_time=0.85)

            self._sync_wait(b6_t0, "ep02_b6_empirical_twist", 0.56)
            self.play(
                LaggedStart(*[FadeIn(b, shift=UP * 0.18) for b in i_bars], lag_ratio=0.14),
                Create(trend_glow),
                Create(dots),
                LaggedStart(*[FadeIn(t) for t in i_lbls], lag_ratio=0.14),
                run_time=2.1,
            )
            # Play FadeIn FIRST, then Indicate in a separate play so card_win stays visible!
            self.play(FadeIn(card_win, shift=LEFT * 0.12), run_time=0.80)
            self.play(Indicate(card_win, color=GOLD_3B, scale_factor=1.04), run_time=0.85)

            self._sync_wait(b6_t0, "ep02_b6_empirical_twist", 0.82)
            self.play(
                LaggedStart(*[FadeIn(b, shift=UP * 0.18) for b in a_bars], lag_ratio=0.12),
                LaggedStart(*[FadeIn(t) for t in a_lbls], lag_ratio=0.12),
                run_time=1.5,
            )

        anchor_35b = VGroup(w_bars[3], w_lbls[3], x_lbls[3])
        self.clear_stage(anchor_35b, run_time=0.50)

        # ------------------------------------------------------------------
        # Beat 7: Built-In Shared-Expert Control + Episode 3 Cliffhanger Hook
        # ------------------------------------------------------------------
        with self.narrate("ep02_b7_shared_control_hook", breath=1.4):
            b7_t0 = float(self.time)

            r_box = RoundedRectangle(
                width=4.35,
                height=0.72,
                corner_radius=0.12,
                fill_color="#0D1F18",
                fill_opacity=0.95,
                stroke_color=GREEN_3B,
                stroke_width=1.6,
            )
            r_txt = VGroup(
                ui_text("Routed Experts (R)", size=16, color=GREEN_3B, weight=BOLD),
                ui_text("8 of 256 active · gated by router", size=12, color=MUTED_3B),
            ).arrange(DOWN, buff=0.04).move_to(r_box)

            plus_t = ui_text("+", size=28, color=WHITE, weight=BOLD)

            s_box = RoundedRectangle(
                width=4.85,
                height=0.72,
                corner_radius=0.12,
                fill_color="#221114",
                fill_opacity=0.95,
                stroke_color=RED_3B,
                stroke_width=1.6,
            )
            s_txt = VGroup(
                ui_text("1 Always-On Shared Dense Expert (S)", size=16, color=RED_3B, weight=BOLD),
                ui_text("512 neurons · never routed!", size=12, color=MUTED_3B),
            ).arrange(DOWN, buff=0.04).move_to(s_box)

            top_arch = VGroup(VGroup(r_box, r_txt), plus_t, VGroup(s_box, s_txt)).arrange(RIGHT, buff=0.32)
            top_arch.move_to(UP * 2.28)
            arch_cap = ui_text("Qwen3.6-35B-A3B Built-In Control", size=15, color=GOLD_3B, weight=BOLD).next_to(
                top_arch, UP, buff=0.06
            )

            self.play(ReplacementTransform(anchor_35b, top_arch), FadeIn(arch_cap), run_time=1.0)

            ax_l = Axes(
                x_range=[0.2, 3.0, 1],
                y_range=[0, 11.5, 3],
                x_length=4.8,
                y_length=2.95,
                axis_config={"stroke_color": HAIRLINE, "include_tip": False},
            ).move_to(LEFT * 3.05 + DOWN * 0.50)
            t_l = ui_text("Pruning Loss (%)", size=18, color=WHITE, weight=BOLD).next_to(ax_l, UP, buff=0.22)

            loss_bars = VGroup()
            loss_lbls = VGroup()
            loss_jumps = VGroup()
            for x_g, lbl_s, r_v, rs_v, mult_s in [
                (1.0, "90% pruned", 3.6, 7.4, "2.0×"),
                (2.2, "92.2% pruned", 4.7, 9.8, "2.1×"),
            ]:
                xl = ui_text(lbl_s, size=15, color=WHITE, weight=BOLD).next_to(ax_l.c2p(x_g, 0), DOWN, buff=0.14)
                loss_lbls.add(xl)
                b_pair = []
                for dx, val, col in [(-0.24, r_v, GREEN_3B), (0.24, rs_v, RED_3B)]:
                    p0 = ax_l.c2p(x_g + dx, 0)
                    p1 = ax_l.c2p(x_g + dx, val)
                    bh = max(0.06, p1[1] - p0[1])
                    b = Rectangle(width=0.42, height=bh, fill_color=col, fill_opacity=0.90, stroke_width=0)
                    b.move_to([p0[0], p0[1] + bh / 2.0, 0.0])
                    loss_bars.add(b)
                    b_pair.append(b)
                    loss_lbls.add(ui_text(f"{val:.1f}%", size=15, color=col, weight=BOLD).next_to(b, UP, buff=0.07))
                j_txt = ui_text(f"↑ {mult_s}", size=14, color=GOLD_3B, weight=BOLD).move_to(
                    [ax_l.c2p(x_g - 0.22, rs_v)[0], b_pair[1].get_top()[1] + 0.04, 0.0]
                )
                loss_jumps.add(j_txt)

            ax_r = Axes(
                x_range=[0.2, 2.9, 1],
                y_range=[0, 10.5, 3],
                x_length=4.1,
                y_length=2.95,
                axis_config={"stroke_color": HAIRLINE, "include_tip": False},
            ).move_to(RIGHT * 3.15 + DOWN * 0.50)
            t_r = math_text("Neuron Cleanliness  (BPR<sub>within</sub>)", size=18, color=WHITE).next_to(ax_r, UP, buff=0.22)

            bpr_bars = VGroup()
            bpr_lbls = VGroup()
            for xp, lbl_s, val, col in [
                (1.0, "Routed\nOnly (R)", 2.71, BLUE_3B),
                (2.1, "+ Shared\nDense (R+S)", 8.89, RED_3B),
            ]:
                p0 = ax_r.c2p(xp, 0)
                p1 = ax_r.c2p(xp, val)
                bh = max(0.06, p1[1] - p0[1])
                b = Rectangle(width=0.68, height=bh, fill_color=col, fill_opacity=0.90, stroke_width=0)
                b.move_to([p0[0], p0[1] + bh / 2.0, 0.0])
                bpr_bars.add(b)
                bpr_lbls.add(ui_text(lbl_s, size=14, color=col, weight=BOLD).next_to(p0, DOWN, buff=0.14))
                bpr_lbls.add(ui_text(f"{val:.2f}", size=18, color=col, weight=BOLD).next_to(b, UP, buff=0.07))

            bpr_jump = ui_text("↑ 3.3×", size=15, color=GOLD_3B, weight=BOLD).move_to(
                ax_r.c2p(1.22, 7.6)
            )

            self.play(Create(ax_l), FadeIn(t_l), Create(ax_r), FadeIn(t_r), run_time=0.95)

            self._sync_wait(b7_t0, "ep02_b7_shared_control_hook", 0.24)
            self.play(
                LaggedStart(*[FadeIn(b, shift=UP * 0.18) for b in loss_bars], lag_ratio=0.14),
                FadeIn(loss_lbls),
                FadeIn(loss_jumps),
                run_time=1.8,
            )

            self._sync_wait(b7_t0, "ep02_b7_shared_control_hook", 0.42)
            self.play(
                LaggedStart(*[FadeIn(b, shift=UP * 0.18) for b in bpr_bars], lag_ratio=0.22),
                FadeIn(bpr_lbls),
                FadeIn(bpr_jump),
                run_time=1.5,
            )

            # Hold both shared-expert charts cleanly through Beat 7's middle (~50-75%),
            # then transition right as narration says "Wait: why did massive dense Qwen3-32B..."
            self._sync_wait(b7_t0, "ep02_b7_shared_control_hook", 0.76)

            charts_grp = VGroup(
                top_arch, arch_cap, ax_l, t_l, loss_bars, loss_lbls, loss_jumps,
                ax_r, t_r, bpr_bars, bpr_lbls, bpr_jump,
            )

            hook_card = RoundedRectangle(
                width=10.6,
                height=3.65,
                corner_radius=0.18,
                fill_color="#111626",
                fill_opacity=0.96,
                stroke_color=PURPLE_3B,
                stroke_width=1.8,
            ).move_to(UP * 0.05)

            hook_kicker = ui_text("NEXT IN EPISODE 03 · THE SCALE PARADOX", size=16, color=GOLD_3B, weight=BOLD).move_to(
                hook_card.get_top() + DOWN * 0.48
            )

            mini_17 = VGroup(
                ui_text("Qwen3-1.7B (Tiny Dense)", size=15, color=BLUE_3B, weight=BOLD),
                make_progress_bar(width=3.6, height=0.28, fill_frac=0.88, fill_color=RED_3B),
                ui_text("+33.4% loss", size=17, color=RED_3B, weight=BOLD),
            ).arrange(RIGHT, buff=0.22)
            mini_32 = VGroup(
                ui_text("Qwen3-32B (19× Bigger!)", size=15, color=PURPLE_3B, weight=BOLD),
                make_progress_bar(width=3.6, height=0.28, fill_frac=0.77, fill_color=RED_3B),
                ui_text("+29.1% loss", size=17, color=RED_3B, weight=BOLD),
            ).arrange(RIGHT, buff=0.22)
            mini_rows = VGroup(mini_17, mini_32).arrange(DOWN, aligned_edge=RIGHT, buff=0.22).move_to(
                hook_card.get_center() + UP * 0.16
            )

            hook_q = ui_text(
                "Why did a massive 32B dense model lose almost as much as tiny 1.7B?",
                size=21,
                color=WHITE,
                weight=BOLD,
            ).move_to(hook_card.get_bottom() + UP * 0.56)
            fit_width(hook_q, 9.8)

            hook_grp = VGroup(hook_card, hook_kicker, mini_rows, hook_q)

            self.play(FadeOut(charts_grp), run_time=0.55)
            self.play(FadeIn(hook_grp, shift=UP * 0.16), run_time=1.1)
            self.play(Indicate(mini_32, color=PURPLE_3B, scale_factor=1.03), run_time=1.0)


if __name__ == "__main__":
    meta = render_manim_episode(
        script_path=Path(__file__).resolve(),
        scene_name="Episode02",
        beats=BEATS,
        out_mp4=OUT_MP4,
        contact_png=OUT_CONTACT,
    )
    print(meta)
