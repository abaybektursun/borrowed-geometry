"""Episode 1 of SCALEREGIME: Why Neuron Axes Matter (Privileged Basis).

3Blue1Brown-style Manim Community scene with Kokoro-82M (`af_heart`, speed=0.96)
narration, continuous geometric morphisms, zero-jargon concrete-first pedagogy,
and an interactive pause-and-ponder reveal.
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
    DashedVMobject,
    FadeIn,
    FadeOut,
    Indicate,
    LaggedStart,
    Line,
    NumberPlane,
    Rectangle,
    ReplacementTransform,
    Rotate,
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
    make_progress_bar,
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
        id="ep01_b1_concrete_hook",
        spoken=(
            "Ask a language model to finish, The capital of France is, and it predicts "
            "Paris with ninety-two percent confidence. Now zoom inside one M L P layer: "
            "only a few tall neurons fire strongly while ninety percent barely whisper. "
            "Zero out all ninety percent, and Paris barely budges, from ninety-two to "
            "eighty-nine percent. We call that tiny drop in confidence the change in "
            "next-token loss, or delta N L L."
        ),
        subtitle='Zeroing 90% of MLP neurons: "Paris" stays 92% → 89%   (ΔNLL = +0.03)',
        breath=0.85,
    ),
    BeatSpec(
        id="ep01_b2_bars_to_vector",
        spoken=(
            "To see why, keep just two neighboring neurons from that layer: one tall spike "
            "at zero-point-nine-eight, and one tiny neighbor at zero-point-one-seven. "
            "Those two bar heights are literally the horizontal and vertical coordinates "
            "of a single arrow, h, in neuron space. Zeroing the small neuron drops a "
            "perpendicular straight onto the first axis, leaving a tiny green error "
            "only because h already hugs that axis."
        ),
        subtitle="Two neuron bars (<i>h</i><sub>1</sub> = 0.98, <i>h</i><sub>2</sub> = 0.17)  →  one arrow <i>h</i> hugging axis <i>e</i><sub>1</sub>",
        breath=0.85,
    ),
    BeatSpec(
        id="ep01_b3a_aligned_neurons",
        spoken=(
            "Inside a neural network, concepts — like French city, past tense, or closing "
            "quote — are represented as directions, arrows in this space. That gives us "
            "explanation one: Aligned Neuron Axes. Maybe training assigns each concept "
            "directly to an individual neuron — so Neuron one means French city, and "
            "Neuron two means past tense. Zeroing small coordinates barely hurts because "
            "the active concept points straight along a neuron axis."
        ),
        subtitle="Story 1 (Aligned Neuron Axes): Concepts point directly along individual neurons <i>e</i><sub>1</sub>, <i>e</i><sub>2</sub>",
        breath=0.85,
    ),
    BeatSpec(
        id="ep01_b3b_heavy_tailed",
        spoken=(
            "Now consider rival explanation two: The Heavy-Tailed Illusion. What if "
            "concepts don't care about neuron axes at all — pointing in arbitrary diagonal "
            "directions around the space — and the only reason a few bars looked huge is "
            "a heavy-tailed distribution, where a few giant numbers tower over lots of "
            "tiny ones? In high dimensions, extreme spikes can make almost any grid look "
            "sparse at a glance. So how do we tell which story is true? We spin the grid!"
        ),
        subtitle="Story 2 (Heavy-Tailed Illusion): Arbitrary diagonal concepts + a few giant spikes — any grid looks sparse?",
        breath=0.85,
    ),
    BeatSpec(
        id="ep01_b4_rotation_ponder",
        spoken=(
            "Here is the decisive test. Keep the arrow h fixed on the unit circle, where "
            "pruning in the native blue grid causes a tiny error of zero-point-one-seven. "
            "Now overlay a golden coordinate frame and turn it by forty-two degrees. "
            "An orthogonal rotation Q turns the grid rigidly without stretching any vector "
            "or changing any angle. Pause for a moment and predict: what happens to the "
            "error in the rotated grid?"
        ),
        subtitle="Orthogonal rotation <i>Q</i> (<i>Q</i><sup>⊤</sup><i>Q</i> = <i>I</i>) preserves every length and angle",
        breath=0.40,
    ),
    BeatSpec(
        id="ep01_b5_rotation_reveal",
        spoken=(
            "Drop the perpendicular from h onto the rotated axis q-one, and the error "
            "jumps to zero-point-five-three — over three times larger, even though the "
            "vector never moved. That ratio — rotated loss divided by native loss — is "
            "the Basis Privilege Ratio, or B P R. One-point-zero means the axes don't "
            "matter; above one means native neuron axes are genuinely privileged."
        ),
        subtitle="BPR = Rotated Loss / Native Loss   (1.0 = arbitrary axes,  &gt; 1.0 = privileged neuron basis)",
        breath=0.85,
    ),
    BeatSpec(
        id="ep01_b6_outlier_control",
        spoken=(
            "Wait — ask the skeptic's question. On almost every word, about sixteen giant, "
            "always-on utility neurons fire massively, like background bias channels. Even "
            "if the rest of the layer had no special axes, those sixteen giants alone "
            "could inflate our ratio. So we lock those top sixteen outliers inside a green "
            "vault — untouched and unrotated — and run the orthogonal rotation test only "
            "on the remaining bulk neurons, giving us B P R bulk."
        ),
        subtitle="BPR<sub>bulk</sub>(0.90; 16) = ΔNLL<sub>rot,bulk</sub> / ΔNLL<sub>nat,bulk</sub>   (top-16 utility outliers locked)",
        breath=0.85,
    ),
    BeatSpec(
        id="ep01_b7_verdict_and_hook",
        spoken=(
            "Across fifteen models and three architecture families, fourteen of fifteen "
            "clear the one-x line, peaking at eight-point-two on Qwen three fourteen-B "
            "and seven-point-two on Gemma four E-four-B. We also trained simple linear "
            "classifiers — called linear probes — to read factual and grammatical concepts "
            "straight from just the top ten percent of coordinates. Native neurons beat "
            "rotated coordinates twelve times out of twelve, boosting classification "
            "accuracy by five to nine percentage points. Yet look at those three golden "
            "Mixture-of-Experts bars: they have the lowest neuron privilege here, yet "
            "when you prune ninety percent of their neurons, they survive better than "
            "any dense model. Why?"
        ),
        subtitle="14/15 models &gt; 1.0× (1.78–8.22×)  ·  12/12 concept classifiers won (+4.7–9.3% AUROC)  ·  Next: Why MoEs?",
        breath=1.30,
    ),
]


class Episode01(ScaleregimeScene):
    ep_tag = EP_TAG
    ep_title = EP_TITLE
    beats = BEATS

    def _sync_to(self, beat_t0: float, target_offset: float) -> None:
        """Hold gently until narration reaches target_offset seconds into the current beat."""
        rem = (beat_t0 + target_offset) - float(self.time)
        if rem > 0.08:
            self.wait(rem)

    def construct(self) -> None:
        # ------------------------------------------------------------------
        # Beat 1: Concrete Prediction Hook -> 24-Neuron MLP -> ΔNLL Defined
        # ------------------------------------------------------------------
        b1_t0 = float(self.time)
        with self.narrate("ep01_b1_concrete_hook", breath=0.85):
            prompt_box = RoundedRectangle(
                width=4.05, height=0.76, corner_radius=0.12,
                fill_color=DARK_CARD, fill_opacity=0.95,
                stroke_color=HAIRLINE, stroke_width=1.6,
            ).move_to([-4.05, 2.35, 0])
            prompt_txt = math_text(
                f'"The capital of France is {cspan("___", BLUE_3B)}"',
                size=18, color=WHITE,
            )
            fit_width(prompt_txt, 3.75)
            prompt_txt.move_to(prompt_box)
            prompt_grp = VGroup(prompt_box, prompt_txt)

            mlp_box = RoundedRectangle(
                width=1.80, height=0.76, corner_radius=0.12,
                fill_color=DARK_CARD, fill_opacity=0.96,
                stroke_color=BLUE_3B, stroke_width=2.0,
            ).move_to([-0.55, 2.35, 0])
            mlp_txt = ui_text("MLP Layer", size=18, color=BLUE_3B, weight=BOLD).move_to(mlp_box)
            mlp_grp = VGroup(mlp_box, mlp_txt)

            arr_1 = Arrow(
                prompt_box.get_right(), mlp_box.get_left(),
                buff=0.08, color=MUTED_3B, stroke_width=2.6, max_tip_length_to_length_ratio=0.22,
            )

            paris_lbl = ui_text('"Paris"', size=19, color=GREEN_3B, weight=BOLD).move_to([1.60, 2.35, 0])
            conf_bar = make_progress_bar(
                width=2.70, height=0.36, fill_frac=0.92,
                fill_color=GREEN_3B, bg_color=DARK_CARD, stroke_color=HAIRLINE,
            ).move_to([3.58, 2.35, 0])
            conf_pct = ui_text("92%", size=20, color=GREEN_3B, weight=BOLD).move_to([5.45, 2.35, 0])
            arr_2 = Arrow(
                mlp_box.get_right(), paris_lbl.get_left() + LEFT * 0.06,
                buff=0.08, color=GREEN_3B, stroke_width=2.6, max_tip_length_to_length_ratio=0.22,
            )

            self.play(FadeIn(prompt_grp, shift=RIGHT * 0.12), run_time=1.0)
            self.play(Create(arr_1), FadeIn(mlp_grp), run_time=0.9)
            self.play(Create(arr_2), FadeIn(paris_lbl), FadeIn(conf_bar), FadeIn(conf_pct), run_time=1.2)
            self._sync_to(b1_t0, 6.2)

            base_y = -0.45
            baseline = Line([-5.35, base_y, 0], [5.35, base_y, 0], stroke_color=HAIRLINE, stroke_width=1.6)
            zoom_l = DashedLine(
                mlp_box.get_bottom() + LEFT * 0.45, [-5.15, 0.88, 0],
                color=BLUE_3B, stroke_width=1.2, stroke_opacity=0.45,
            )
            zoom_r = DashedLine(
                mlp_box.get_bottom() + RIGHT * 0.45, [5.15, 0.88, 0],
                color=BLUE_3B, stroke_width=1.2, stroke_opacity=0.45,
            )

            rng = np.random.default_rng(11)
            n_bars = 24
            bar_vals = rng.uniform(0.08, 0.22, size=n_bars)
            spike_map = {4: 1.24, 11: 1.42, 19: 1.18}
            for idx_k, h_val in spike_map.items():
                bar_vals[idx_k] = h_val
            bar_vals[12] = 1.42 * (0.17 / 0.98)

            bars = VGroup()
            top_bars = VGroup()
            small_bars = VGroup()
            xs = np.linspace(-5.05, 5.05, n_bars)
            bar_w = 0.27
            for i, (xv, hv) in enumerate(zip(xs, bar_vals)):
                is_top = i in spike_map
                col = BLUE_3B if is_top else MUTED_3B
                rect = Rectangle(
                    width=bar_w,
                    height=float(hv),
                    fill_color=col,
                    fill_opacity=0.94 if is_top else 0.60,
                    stroke_width=0,
                )
                rect.move_to([xv, base_y + hv / 2.0, 0])
                bars.add(rect)
                (top_bars if is_top else small_bars).add(rect)

            hero_tall = bars[11]
            hero_small = bars[12]

            lbl_top = ui_text("Top 10% tall spikes", size=19, color=BLUE_3B, weight=BOLD).move_to([-0.55, 1.38, 0])
            self.play(
                Create(zoom_l), Create(zoom_r), Create(baseline),
                LaggedStart(*[FadeIn(b, shift=UP * 0.08) for b in bars], lag_ratio=0.03),
                run_time=2.5,
            )
            self.play(FadeIn(lbl_top), *[Indicate(tb, color=YELLOW_3B, scale_factor=1.05) for tb in top_bars], run_time=1.2)
            self._sync_to(b1_t0, 13.3)

            prune_band = Rectangle(
                width=10.7, height=0.34,
                fill_color=RED_3B, fill_opacity=0.14,
                stroke_color=RED_3B, stroke_width=1.2, stroke_opacity=0.65,
            ).move_to([0.0, base_y + 0.17, 0])
            lbl_zero = ui_text("Bottom 90% → 0", size=19, color=RED_3B, weight=BOLD).move_to([-2.95, -0.92, 0])

            self.play(FadeIn(prune_band), FadeIn(lbl_zero), run_time=0.9)

            conf_bar_89 = make_progress_bar(
                width=2.70, height=0.36, fill_frac=0.89,
                fill_color=GREEN_3B, bg_color=DARK_CARD, stroke_color=HAIRLINE,
            ).move_to(conf_bar.get_center())
            conf_pct_89 = ui_text("89%", size=20, color=GREEN_3B, weight=BOLD).move_to(conf_pct.get_center())

            self.play(
                *[
                    b.animate.stretch(0.05, 1, about_point=[b.get_x(), base_y, 0]).set_opacity(0.16)
                    for b in small_bars
                ],
                *[Indicate(tb, color=YELLOW_3B, scale_factor=1.05) for tb in top_bars],
                Transform(conf_bar, conf_bar_89),
                Transform(conf_pct, conf_pct_89),
                run_time=2.2,
            )
            self._sync_to(b1_t0, 19.6)

            meter_lbl = ui_text(
                "Prediction error increase (ΔNLL): +0.03 — barely moves",
                size=19, color=GREEN_3B, weight=BOLD,
            ).move_to([0.0, -1.76, 0])
            fit_width(meter_lbl, 11.4)
            meter_bar = make_progress_bar(
                width=6.2, height=0.34, fill_frac=0.07,
                fill_color=GREEN_3B, bg_color=DARK_CARD, stroke_color=HAIRLINE,
            ).move_to([0.0, -2.26, 0])
            self.play(FadeIn(meter_lbl, shift=UP * 0.08), FadeIn(meter_bar), run_time=1.3)

        # ------------------------------------------------------------------
        # Beat 2: Continuous Bridge — Two Bars Morph Into a 2D Arrow h
        # ------------------------------------------------------------------
        self.clear_stage(hero_tall, hero_small, run_time=0.60)

        b2_t0 = float(self.time)
        with self.narrate("ep01_b2_bars_to_vector", breath=0.85):
            pair_base_y = -0.95
            tall_target = Rectangle(
                width=0.46, height=2.25,
                fill_color=BLUE_3B, fill_opacity=0.95, stroke_width=0,
            ).move_to([-4.55, pair_base_y + 2.25 / 2.0, 0])
            small_target = Rectangle(
                width=0.46, height=2.25 * (0.17 / 0.98),
                fill_color=BLUE_3B, fill_opacity=0.72, stroke_width=0,
            ).move_to([-3.45, pair_base_y + (2.25 * 0.17 / 0.98) / 2.0, 0])
            pair_base = Line([-5.25, pair_base_y, 0], [-2.75, pair_base_y, 0], stroke_color=HAIRLINE, stroke_width=1.6)

            lbl_h1_bar = math_text(f"{cspan('h', BLUE_3B)}<sub>1</sub> = 0.98", size=20, color=BLUE_3B).next_to(
                [tall_target.get_x(), pair_base_y, 0], DOWN, buff=0.22
            )
            lbl_h2_bar = math_text("<i>h</i><sub>2</sub> = 0.17", size=20, color=GREY_3B).next_to(
                [small_target.get_x(), pair_base_y, 0], DOWN, buff=0.22
            )
            pair_title = ui_text("Two Neighboring Neurons", size=21, color=WHITE, weight=BOLD).move_to([-4.00, 1.85, 0])

            self.play(
                Transform(hero_tall, tall_target),
                Transform(hero_small, small_target),
                Create(pair_base),
                FadeIn(lbl_h1_bar), FadeIn(lbl_h2_bar), FadeIn(pair_title),
                run_time=1.8,
            )
            self._sync_to(b2_t0, 7.6)

            plane_b2 = NumberPlane(
                x_range=[-1.5, 1.5, 0.5], y_range=[-1.5, 1.5, 0.5],
                x_length=4.6, y_length=4.6,
                background_line_style={"stroke_color": GRID_COLOR, "stroke_width": 1.0, "stroke_opacity": 0.62},
                axis_config={"stroke_color": BLUE_3B, "stroke_width": 2.2, "stroke_opacity": 0.85},
            ).move_to([1.65, -0.05, 0])

            e1_b2 = math_text(f"{cspan('e', BLUE_3B)}<sub>1</sub> (Neuron 1)", size=18, color=BLUE_3B).move_to(
                plane_b2.c2p(0.95, -0.24)
            )
            e2_b2 = math_text(f"{cspan('e', BLUE_3B)}<sub>2</sub> (Neuron 2)", size=18, color=BLUE_3B).move_to(
                plane_b2.c2p(-0.56, 1.32)
            )

            self.play(Create(plane_b2), FadeIn(e1_b2), FadeIn(e2_b2), run_time=1.5)

            hx, hy = 0.985, 0.172
            seg_x = Line(
                plane_b2.c2p(0, 0), plane_b2.c2p(hx, 0),
                color=BLUE_3B, stroke_width=6.0,
            )
            seg_y = Line(
                plane_b2.c2p(hx, 0), plane_b2.c2p(hx, hy),
                color=BLUE_3B, stroke_width=5.5, stroke_opacity=0.85,
            )

            self.play(
                ReplacementTransform(hero_tall, seg_x),
                ReplacementTransform(hero_small, seg_y),
                FadeOut(pair_base), FadeOut(lbl_h1_bar), FadeOut(lbl_h2_bar), FadeOut(pair_title),
                run_time=2.0,
            )

            h_vec_b2 = Arrow(
                plane_b2.c2p(0, 0), plane_b2.c2p(hx, hy),
                buff=0, color=WHITE, stroke_width=5.5,
            )
            h_lbl_b2 = math_text("<i>h</i> = (0.98, 0.17)", size=22, color=WHITE).move_to(
                plane_b2.c2p(0.88, 0.44)
            )
            self.play(Create(h_vec_b2), Write(h_lbl_b2), run_time=1.4)
            self._sync_to(b2_t0, 16.0)

            h_nat_b2 = Arrow(
                plane_b2.c2p(0, 0), plane_b2.c2p(hx, 0.0),
                buff=0, color=GREEN_3B, stroke_width=4.5,
            )
            err_nat_b2 = DashedLine(
                plane_b2.c2p(hx, hy), plane_b2.c2p(hx, 0.0),
                color=GREEN_3B, stroke_width=3.5,
            )

            callout_bg = RoundedRectangle(
                width=4.25, height=2.25, corner_radius=0.14,
                fill_color=DARK_CARD, fill_opacity=0.94,
                stroke_color=GREEN_3B, stroke_width=1.6,
            ).move_to([-3.65, -0.05, 0])
            c_line1 = math_text("Zeroing <i>h</i><sub>2</sub> → 0", size=22, color=WHITE).move_to([-3.65, 0.56, 0])
            c_line2 = ui_text("Tiny error = 0.17", size=22, color=GREEN_3B, weight=BOLD).move_to([-3.65, -0.02, 0])
            c_line3 = math_text(
                f"because <i>h</i> hugs {cspan('e', BLUE_3B)}<sub>1</sub>",
                size=19, color=GREY_3B,
            ).move_to([-3.65, -0.58, 0])
            callout_grp = VGroup(callout_bg, c_line1, c_line2, c_line3)

            self.play(
                ReplacementTransform(seg_y, err_nat_b2),
                ReplacementTransform(seg_x, h_nat_b2),
                FadeIn(callout_grp, shift=RIGHT * 0.15),
                run_time=1.8,
            )

        # ------------------------------------------------------------------
        # Beat 3a: Concepts as Directions -> Story 1 (Aligned Neuron Axes)
        # ------------------------------------------------------------------
        self.clear_stage(plane_b2, h_vec_b2, run_time=0.55)

        b3a_t0 = float(self.time)
        with self.narrate("ep01_b3a_aligned_neurons", breath=0.85):
            # Slide Beat 2's plane cleanly to the left
            plane_l = NumberPlane(
                x_range=[-1.5, 1.5, 0.5], y_range=[-1.5, 1.5, 0.5],
                x_length=3.85, y_length=3.85,
                background_line_style={"stroke_color": GRID_COLOR, "stroke_width": 1.0, "stroke_opacity": 0.55},
                axis_config={"stroke_color": BLUE_3B, "stroke_width": 2.2, "stroke_opacity": 0.85},
            ).move_to([-3.25, -0.15, 0])
            vec_l = Arrow(
                plane_l.c2p(0, 0), plane_l.c2p(hx, hy),
                buff=0, color=WHITE, stroke_width=4.8,
            )

            e1_l = math_text("<i>e</i><sub>1</sub>", size=19, color=BLUE_3B).move_to(plane_l.c2p(1.42, -0.22))
            e2_l = math_text("<i>e</i><sub>2</sub>", size=19, color=BLUE_3B).move_to(plane_l.c2p(-0.22, 1.40))

            self.play(
                ReplacementTransform(plane_b2, plane_l),
                ReplacementTransform(h_vec_b2, vec_l),
                FadeIn(e1_l), FadeIn(e2_l),
                run_time=1.3,
            )

            # Right-hand plain-English intro card explaining "Concept = Direction (Arrow)"
            intro_card = RoundedRectangle(
                width=4.95, height=2.55, corner_radius=0.14,
                fill_color=DARK_CARD, fill_opacity=0.95,
                stroke_color=BLUE_3B, stroke_width=1.6,
            ).move_to([3.15, -0.05, 0])
            ic_t1 = ui_text("Concept = Direction (Arrow)", size=20, color=WHITE, weight=BOLD).move_to([3.15, 0.72, 0])
            ic_t2 = ui_text(
                'Each concept ("French city", "past tense",\n"closing quote") points in a direction.',
                size=15, color=GREY_3B,
            ).move_to([3.15, 0.04, 0])
            ic_t3 = ui_text(
                "Story 1: Each neuron axis carries\na specific concept directly.",
                size=16, color=BLUE_3B, weight=BOLD,
            ).move_to([3.15, -0.78, 0])
            intro_grp = VGroup(intro_card, ic_t1, ic_t2, ic_t3)

            self.play(FadeIn(intro_card), Write(ic_t1), FadeIn(ic_t2), run_time=1.6)
            self._sync_to(b3a_t0, 8.0)

            # Story 1: 4 concrete concept arrows hugging the blue neuron axes e1, e2
            lbl_l = ui_text("1 · Aligned Neuron Axes", size=22, color=BLUE_3B, weight=BOLD).move_to([-3.25, 2.26, 0])
            cap_l = math_text("Concepts point directly along neurons <i>e</i><sub>1</sub>, <i>e</i><sub>2</sub>", size=16, color=GREY_3B).move_to([-3.25, -2.42, 0])

            arr_fr = Arrow(plane_l.c2p(0, 0), plane_l.c2p(1.16, 0.08), buff=0, color=BLUE_3B, stroke_width=4.0, max_tip_length_to_length_ratio=0.18)
            lbl_fr = ui_text('"French city"', size=13, color=BLUE_3B, weight=BOLD).move_to(plane_l.c2p(0.84, 0.34))

            arr_pt = Arrow(plane_l.c2p(0, 0), plane_l.c2p(0.06, 1.14), buff=0, color=GREEN_3B, stroke_width=4.0, max_tip_length_to_length_ratio=0.18)
            lbl_pt = ui_text('"past tense"', size=13, color=GREEN_3B, weight=BOLD).move_to(plane_l.c2p(0.64, 1.06))

            arr_cq = Arrow(plane_l.c2p(0, 0), plane_l.c2p(-1.12, 0.06), buff=0, color=PURPLE_3B, stroke_width=4.0, max_tip_length_to_length_ratio=0.18)
            lbl_cq = ui_text('"closing quote"', size=13, color=PURPLE_3B, weight=BOLD).move_to(plane_l.c2p(-0.88, 0.36))

            arr_pl = Arrow(plane_l.c2p(0, 0), plane_l.c2p(-0.06, -1.08), buff=0, color=BLUE_3B, stroke_width=3.6, max_tip_length_to_length_ratio=0.18)
            lbl_pl = ui_text('"plural"', size=13, color=GREY_3B, weight=BOLD).move_to(plane_l.c2p(-0.56, -0.96))

            self.play(
                FadeIn(lbl_l), FadeIn(ic_t3),
                Create(arr_fr), FadeIn(lbl_fr),
                Create(arr_pt), FadeIn(lbl_pt),
                run_time=1.8,
            )
            self.play(
                Create(arr_cq), FadeIn(lbl_cq),
                Create(arr_pl), FadeIn(lbl_pl),
                FadeIn(cap_l),
                run_time=1.5,
            )
            self._sync_to(b3a_t0, 17.0)
            self.play(Indicate(arr_fr, color=YELLOW_3B, scale_factor=1.06), Indicate(plane_l, color=BLUE_3B, scale_factor=1.02), run_time=1.2)

        # ------------------------------------------------------------------
        # Beat 3b: Story 2 (Heavy-Tailed Illusion) Side-by-Side -> Spin Test!
        # ------------------------------------------------------------------
        # Keep ALL of Story 1 on stage; only replace the temporary right intro card!
        b3b_t0 = float(self.time)
        with self.narrate("ep01_b3b_heavy_tailed", breath=0.85):
            plane_r_base = NumberPlane(
                x_range=[-1.5, 1.5, 0.5], y_range=[-1.5, 1.5, 0.5],
                x_length=3.85, y_length=3.85,
                background_line_style={"stroke_color": GRID_COLOR, "stroke_width": 1.0, "stroke_opacity": 0.52},
                axis_config={"stroke_color": GOLD_3B, "stroke_width": 2.2, "stroke_opacity": 0.88},
            ).move_to([3.25, -0.15, 0])
            rot_r = plane_r_base.copy().rotate(math.radians(42.0))
            vec_r = Arrow(
                plane_r_base.c2p(0, 0), plane_r_base.c2p(hx, hy),
                buff=0, color=WHITE, stroke_width=4.8,
            )

            lbl_r = ui_text("2 · Heavy-Tailed Illusion", size=22, color=GOLD_3B, weight=BOLD).move_to([3.25, 2.26, 0])
            vs_txt = ui_text("vs", size=25, color=MUTED_3B, weight=BOLD).move_to([0.0, -0.15, 0])

            # Off-axis diagonal concept arrows + extreme length disparity (3 large + 5 tiny stubs)
            # Positioned cleanly in open wedges between the 42-deg rotated axes (42, 132, 222, 312 deg)
            diag_specs = [
                (82.0, 1.20, GOLD_3B, '"French city"', (0.58, 1.24)),
                (172.0, 1.16, GOLD_3B, '"past tense"', (-1.02, 0.44)),
                (268.0, 1.02, GOLD_3B, '"closing quote"', (0.00, -1.28)),
            ]
            diag_arrows = VGroup()
            diag_labels = VGroup()
            for deg, rad, col, txt, lpos in diag_specs:
                ang = math.radians(deg)
                a = Arrow(
                    plane_r_base.c2p(0, 0),
                    plane_r_base.c2p(rad * math.cos(ang), rad * math.sin(ang)),
                    buff=0, color=col, stroke_width=3.8, max_tip_length_to_length_ratio=0.18,
                )
                diag_arrows.add(a)
                diag_labels.add(ui_text(txt, size=12, color=col, weight=BOLD).move_to(plane_r_base.c2p(*lpos)))

            # 5 tiny short stubs at arbitrary angles to depict the "many tiny numbers" tail
            stub_angles = [30.0, 118.0, 202.0, 240.0, 336.0]
            tiny_stubs = VGroup(*[
                Arrow(
                    plane_r_base.c2p(0, 0),
                    plane_r_base.c2p(0.32 * math.cos(math.radians(a)), 0.32 * math.sin(math.radians(a))),
                    buff=0, color=MUTED_3B, stroke_width=2.4, max_tip_length_to_length_ratio=0.32,
                )
                for a in stub_angles
            ])

            cap_r = ui_text(
                "Heavy-tailed = a few giant spikes + many tiny values",
                size=15, color=GOLD_3B,
            ).move_to([3.25, -2.42, 0])

            self.play(
                FadeOut(intro_grp),
                FadeIn(vs_txt), FadeIn(lbl_r),
                Create(rot_r), Create(vec_r),
                run_time=1.6,
            )
            self._sync_to(b3b_t0, 6.0)
            self.play(
                LaggedStart(*[Create(a) for a in diag_arrows], lag_ratio=0.18),
                LaggedStart(*[FadeIn(l) for l in diag_labels], lag_ratio=0.18),
                run_time=2.2,
            )
            self._sync_to(b3b_t0, 11.8)
            self.play(
                LaggedStart(*[Create(s) for s in tiny_stubs], lag_ratio=0.10),
                FadeIn(cap_r, shift=UP * 0.06),
                run_time=1.8,
            )
            self._sync_to(b3b_t0, 21.8)
            # Visual teaser for Beat 4: "We spin the grid!"
            self.play(Rotate(rot_r, angle=math.radians(16), about_point=plane_r_base.get_origin()), run_time=0.8)
            self.play(Rotate(rot_r, angle=math.radians(-16), about_point=plane_r_base.get_origin()), run_time=0.8)

        # ------------------------------------------------------------------
        # Beat 4: Orthogonal Rotation Test + Pause & Ponder
        # ------------------------------------------------------------------
        self.clear_stage(plane_l, vec_l, run_time=0.55)

        b4_t0 = float(self.time)
        b4_clip_dur = float(self.audio_map["ep01_b4_rotation_ponder"]["duration"])

        with self.narrate("ep01_b4_rotation_ponder", breath=0.40):
            plane = NumberPlane(
                x_range=[-1.5, 1.5, 0.5], y_range=[-1.5, 1.5, 0.5],
                x_length=4.70, y_length=4.70,
                background_line_style={"stroke_color": GRID_COLOR, "stroke_width": 1.0, "stroke_opacity": 0.62},
                axis_config={"stroke_color": BLUE_3B, "stroke_width": 2.2, "stroke_opacity": 0.80},
            ).move_to([-3.10, -0.05, 0])

            unit_circle = Circle(
                radius=plane.x_length / 3.0,
                color=GREEN_3B, stroke_width=1.5, stroke_opacity=0.45,
            ).move_to(plane.get_origin())

            e1_lbl = math_text("<i>e</i><sub>1</sub>", size=22, color=BLUE_3B).move_to(plane.c2p(1.38, -0.18))
            e2_lbl = math_text("<i>e</i><sub>2</sub>", size=22, color=BLUE_3B).move_to(plane.c2p(-0.20, 1.38))

            h_vec = Arrow(plane.c2p(0, 0), plane.c2p(hx, hy), buff=0, color=WHITE, stroke_width=5.5)
            h_lbl = math_text("<i>h</i>", size=26, color=WHITE).move_to(plane.c2p(1.13, 0.24))

            self.play(
                ReplacementTransform(plane_l, plane),
                ReplacementTransform(vec_l, h_vec),
                run_time=1.1,
            )
            self.play(Create(unit_circle), FadeIn(e1_lbl), FadeIn(e2_lbl), Write(h_lbl), run_time=1.2)

            h_nat = Arrow(plane.c2p(0, 0), plane.c2p(hx, 0.0), buff=0, color=GREEN_3B, stroke_width=4.4)
            err_nat = DashedLine(plane.c2p(hx, hy), plane.c2p(hx, 0.0), color=GREEN_3B, stroke_width=3.2)

            exp_title = ui_text("Orthogonal Rotation Test", size=23, color=WHITE, weight=BOLD).move_to([3.20, 1.55, 0])
            q_eq = math_text(
                f"{cspan('Q', GOLD_3B)}<sup>⊤</sup>{cspan('Q', GOLD_3B)} = <i>I</i>   ·   ‖<i>Qh</i>‖₂ = ‖<i>h</i>‖₂",
                size=19, color=GREY_3B,
            ).move_to([3.20, 0.96, 0])

            nat_bar = make_progress_bar(
                width=2.75, height=0.34, fill_frac=0.30,
                fill_color=GREEN_3B, bg_color=DARK_CARD, stroke_color=HAIRLINE,
            ).move_to([3.52, 0.05, 0])
            nat_bar_lbl = ui_text("Native grid", size=18, color=GREEN_3B, weight=BOLD).next_to(nat_bar, LEFT, buff=0.22)
            nat_val = ui_text("0.17", size=18, color=GREEN_3B, weight=BOLD).next_to(nat_bar, RIGHT, buff=0.16)

            self.play(
                Create(err_nat), Create(h_nat),
                FadeIn(exp_title),
                FadeIn(nat_bar_lbl), FadeIn(nat_bar), FadeIn(nat_val),
                run_time=1.6,
            )
            self._sync_to(b4_t0, 9.6)

            theta_deg = 42.0
            theta = math.radians(theta_deg)
            rot_mat = np.array([
                [math.cos(theta), -math.sin(theta)],
                [math.sin(theta), math.cos(theta)],
            ])
            q_plane = NumberPlane(
                x_range=[-1.5, 1.5, 0.5], y_range=[-1.5, 1.5, 0.5],
                x_length=4.70, y_length=4.70,
                background_line_style={"stroke_color": GOLD_3B, "stroke_width": 0.9, "stroke_opacity": 0.24},
                axis_config={"stroke_color": GOLD_3B, "stroke_width": 2.5, "stroke_opacity": 0.95},
            ).move_to(plane.get_center())

            self.play(Create(q_plane), run_time=1.0)
            self.play(
                ApplyMatrix(rot_mat, q_plane, about_point=plane.get_origin()),
                Write(q_eq),
                run_time=2.5,
            )

            q1_dir = np.array([math.cos(theta), math.sin(theta)])
            q2_dir = np.array([-math.sin(theta), math.cos(theta)])
            q1_lbl = math_text("<i>q</i><sub>1</sub>", size=22, color=GOLD_3B).move_to(
                plane.c2p(*(1.36 * q1_dir + 0.16 * q2_dir))
            )
            q2_lbl = math_text("<i>q</i><sub>2</sub>", size=22, color=GOLD_3B).move_to(
                plane.c2p(*(1.36 * q2_dir - 0.17 * q1_dir))
            )

            mystery_box = DashedVMobject(
                RoundedRectangle(
                    width=2.75, height=0.34, corner_radius=0.08,
                    stroke_color=GOLD_3B, stroke_width=1.6, fill_opacity=0.0,
                ).move_to([3.52, -0.75, 0]),
                num_dashes=26,
            )
            mystery_q = ui_text("?", size=19, color=GOLD_3B, weight=BOLD).move_to(mystery_box)
            mystery_grp = VGroup(mystery_box, mystery_q)
            rot_bar_lbl = ui_text("Rotated grid", size=18, color=GOLD_3B, weight=BOLD).next_to(mystery_box, LEFT, buff=0.22)

            self.play(
                FadeIn(q1_lbl), FadeIn(q2_lbl),
                FadeIn(rot_bar_lbl), FadeIn(mystery_grp),
                run_time=1.3,
            )

            self._sync_to(b4_t0, b4_clip_dur)
            self.ponder(
                "Pause & predict: what happens to the error in the rotated grid?",
                hold=2.8,
                highlight=q_plane,
            )

        # ------------------------------------------------------------------
        # Beat 5: Seamless Reveal — 3.1x Error Explosion -> BPR Formula
        # ------------------------------------------------------------------
        b5_t0 = float(self.time)
        with self.narrate("ep01_b5_rotation_reveal", breath=0.85):
            h_vec_np = np.array([hx, hy])
            c1 = float(np.dot(h_vec_np, q1_dir))
            proj_pt = c1 * q1_dir

            h_rot = Arrow(plane.c2p(0, 0), plane.c2p(*proj_pt), buff=0, color=GOLD_3B, stroke_width=4.5)
            err_rot_line = Line(plane.c2p(*h_vec_np), plane.c2p(*proj_pt), color=RED_3B, stroke_width=4.5)
            err_rot_glow = glow_mobject(err_rot_line, color=RED_3B, width_mult=2.8, opacity=0.30)

            u_along = -q1_dir * 0.10
            u_perp = h_vec_np - proj_pt
            u_perp = (u_perp / np.linalg.norm(u_perp)) * 0.10
            ra_pts = [
                plane.c2p(*(proj_pt + u_along)),
                plane.c2p(*(proj_pt + u_along + u_perp)),
                plane.c2p(*(proj_pt + u_perp)),
            ]
            right_angle = VGroup(
                Line(ra_pts[0], ra_pts[1], color=RED_3B, stroke_width=2.0),
                Line(ra_pts[1], ra_pts[2], color=RED_3B, stroke_width=2.0),
            )

            err_tag = ui_text("0.53!", size=19, color=RED_3B, weight=BOLD).move_to(plane.c2p(1.16, 0.62))

            rot_bar = make_progress_bar(
                width=2.75, height=0.34, fill_frac=0.93,
                fill_color=RED_3B, bg_color=DARK_CARD, stroke_color=HAIRLINE,
            ).move_to([3.52, -0.75, 0])
            rot_val = ui_text("0.53 (3.1×)", size=18, color=RED_3B, weight=BOLD).next_to(rot_bar, RIGHT, buff=0.14)

            self.play(
                Create(h_rot), Create(err_rot_glow), Create(right_angle), FadeIn(err_tag),
                run_time=1.8,
            )
            self.play(
                rot_bar_lbl.animate.set_color(RED_3B),
                ReplacementTransform(mystery_grp, rot_bar),
                FadeIn(rot_val),
                run_time=1.4,
            )
            self._sync_to(b5_t0, 10.6)

            bpr_card = RoundedRectangle(
                width=5.45, height=1.24, corner_radius=0.14,
                fill_color=DARK_CARD, fill_opacity=0.95,
                stroke_color=BLUE_3B, stroke_width=1.6,
            ).move_to([3.20, -2.05, 0])
            bpr_eq = math_text(
                f"{cspan('BPR', BLUE_3B)}  =  "
                f"{cspan('Rotated Loss', RED_3B)} / {cspan('Native Loss', GREEN_3B)}",
                size=22,
            ).move_to([3.20, -1.78, 0])
            fit_width(bpr_eq, 5.10)
            bpr_note = math_text(
                f"= 1.0 : axes don't matter   ·   {cspan('> 1.0 : privileged basis', BLUE_3B)}",
                size=16, color=GREY_3B,
            ).move_to([3.20, -2.30, 0])
            fit_width(bpr_note, 5.10)

            self.play(FadeIn(bpr_card), Write(bpr_eq), run_time=1.6)
            self._sync_to(b5_t0, 17.5)
            self.play(FadeIn(bpr_note, shift=UP * 0.06), Indicate(bpr_card, color=BLUE_3B, scale_factor=1.02), run_time=1.2)

        # ------------------------------------------------------------------
        # Beat 6: Skeptic's Outlier Control — Demystify Utility Neurons + Vault
        # ------------------------------------------------------------------
        self.clear_stage(bpr_eq, run_time=0.55)

        b6_t0 = float(self.time)
        with self.narrate("ep01_b6_outlier_control", breath=0.85):
            self.play(bpr_eq.animate.scale(1.18).move_to([0.0, 2.55, 0]), run_time=0.9)

            out_axes = Axes(
                x_range=[0, 57, 16], y_range=[0, 1.15, 0.5],
                x_length=10.8, y_length=3.05,
                axis_config={"stroke_color": HAIRLINE, "include_tip": False},
            ).move_to([0.0, -0.68, 0])
            out_y_lbl = math_text("|<i>h</i><sub><i>j</i></sub>|", size=20, color=MUTED_3B).next_to(
                out_axes.y_axis, LEFT, buff=0.14
            )
            out_x_lbl = ui_text(
                "56 Neurons Sorted by Average Activation Magnitude",
                size=17, color=GREY_3B,
            ).next_to(out_axes.x_axis, DOWN, buff=0.18)

            n_tot, n_out = 56, 16
            h_out = 0.96 * (np.linspace(1.0, 0.72, n_out) ** 1.12)
            h_blk = 0.27 * (np.linspace(1.0, 0.20, n_tot - n_out) ** 1.25)
            heights = np.concatenate([h_out, h_blk])

            out_bars = VGroup()
            blk_bars = VGroup()
            for idx, hv in enumerate(heights):
                r = idx + 1
                p0 = out_axes.c2p(r, 0)
                p1 = out_axes.c2p(r, float(hv))
                bh = max(0.04, p1[1] - p0[1])
                is_out = r <= n_out
                rect = Rectangle(
                    width=0.13, height=bh,
                    fill_color=GOLD_3B if is_out else BLUE_3B,
                    fill_opacity=0.92, stroke_width=0,
                )
                rect.move_to([p0[0], p0[1] + bh / 2.0, 0])
                (out_bars if is_out else blk_bars).add(rect)

            split_x = out_axes.c2p(16.6, 0)[0]
            axis_y0 = out_axes.c2p(0, 0)[1]
            vault_h = out_bars.height + 0.24
            vault_box = RoundedRectangle(
                width=out_bars.width + 0.34,
                height=vault_h,
                corner_radius=0.12,
                fill_color=GREEN_3B, fill_opacity=0.08,
                stroke_color=GREEN_3B, stroke_width=1.9,
            ).move_to([out_bars.get_center()[0], axis_y0 + vault_h / 2.0 - 0.04, 0])

            # Explain what the 16 giant bars are FIRST before locking them
            util_lbl = ui_text(
                "~16 Always-On Utility Neurons (bias channels)",
                size=17, color=GOLD_3B, weight=BOLD,
            ).next_to(vault_box, UP, buff=0.18).shift(RIGHT * 0.90)

            self.play(
                Create(out_axes), FadeIn(out_y_lbl), FadeIn(out_x_lbl),
                LaggedStart(*[FadeIn(b, shift=UP * 0.05) for b in out_bars], lag_ratio=0.025),
                LaggedStart(*[FadeIn(b, shift=UP * 0.05) for b in blk_bars], lag_ratio=0.02),
                run_time=2.5,
            )
            self.play(FadeIn(util_lbl), Indicate(out_bars, color=YELLOW_3B, scale_factor=1.03), run_time=1.2)
            self._sync_to(b6_t0, 12.8)

            # Lock top-16 outliers inside the exact-fit green vault
            split_line = DashedLine(
                [split_x, axis_y0, 0],
                [split_x, out_axes.c2p(0, 1.12)[1], 0],
                color=GREEN_3B, stroke_width=2.2,
            )
            vault_lbl = ui_text(
                "Top-16 Outliers Locked & Unrotated",
                size=18, color=GREEN_3B, weight=BOLD,
            ).next_to(vault_box, UP, buff=0.18).shift(RIGHT * 0.30)

            self.play(
                out_bars.animate.set_color(GREEN_3B),
                FadeIn(vault_box), Create(split_line),
                ReplacementTransform(util_lbl, vault_lbl),
                run_time=1.5,
            )
            self._sync_to(b6_t0, 19.2)

            bulk_title = math_text(
                "Remaining Bulk (<i>d</i> − 16)",
                size=21, color=BLUE_3B,
            ).move_to([2.05, 0.55, 0])
            bulk_sub = math_text(
                f"Tested with {rspan('<i>Q</i><sub>bulk</sub>', GOLD_3B)} &amp; 90% pruning",
                size=19, color=GOLD_3B,
            ).next_to(bulk_title, DOWN, buff=0.16)

            bpr_bulk_eq = math_text(
                f"{rspan('BPR<sub>bulk</sub>(0.90; 16)', BLUE_3B)}  =  "
                f"{rspan('ΔNLL<sub>rot,bulk</sub>', RED_3B)} / {rspan('ΔNLL<sub>nat,bulk</sub>', GREEN_3B)}",
                size=28,
            ).move_to([0.0, 2.55, 0])

            self.play(
                FadeIn(bulk_title), FadeIn(bulk_sub),
                ReplacementTransform(bpr_eq, bpr_bulk_eq),
                run_time=1.3,
            )
            self.play(
                *[
                    b.animate.stretch(0.10, 1, about_point=b.get_bottom()).set_color(RED_3B).set_opacity(0.28)
                    for idx_b, b in enumerate(blk_bars)
                    if idx_b >= 4
                ],
                run_time=2.0,
            )

        # ------------------------------------------------------------------
        # Beat 7: Verified Verdict Across 15 Models + Plain-English Probes + MoEs
        # ------------------------------------------------------------------
        self.clear_stage(bpr_bulk_eq, run_time=0.55)

        b7_t0 = float(self.time)
        with self.narrate("ep01_b7_verdict_and_hook", breath=1.30):
            ax = Axes(
                x_range=[0, 12.6, 1], y_range=[0, 9.6, 2],
                x_length=7.40, y_length=4.20,
                axis_config={"stroke_color": HAIRLINE, "include_tip": False},
            ).move_to([-1.85, -0.10, 0])

            chart_title = math_text(
                f"{rspan('BPR<sub>bulk</sub>(0.90; 16)', WHITE)}   ·   {cspan('14 / 15 models > 1.0×', GREEN_3B)}",
                size=21,
            ).move_to([-1.85, 2.74, 0])

            null_y = ax.c2p(0, 1.0)[1]
            null_line = DashedLine(
                [ax.c2p(0, 1.0)[0], null_y, 0],
                [ax.c2p(12.3, 1.0)[0], null_y, 0],
                color=RED_3B, stroke_width=2.2,
            )
            null_lbl = ui_text("1.0×", size=14, color=RED_3B, weight=BOLD).next_to(null_line, LEFT, buff=0.10)

            bars_grp = VGroup()
            lbls_grp = VGroup()
            vals_grp = VGroup()
            for i, (mname, val, col) in enumerate(BPR_BULK_DATA):
                xp = i + 0.72
                p0 = ax.c2p(xp, 0)
                p1 = ax.c2p(xp, val)
                bh = max(0.05, p1[1] - p0[1])
                bar = Rectangle(
                    width=0.38, height=bh,
                    fill_color=col, fill_opacity=0.92,
                    stroke_color=WHITE, stroke_width=0.45,
                )
                bar.move_to([p0[0], p0[1] + bh / 2.0, 0])
                bars_grp.add(bar)

                mlbl = ui_text(mname, size=11, color=GREY_3B).rotate(0.42).next_to(p0, DOWN, buff=0.08)
                lbls_grp.add(mlbl)
                vlbl = ui_text(f"{val:.2f}", size=12, color=col, weight=BOLD).next_to(bar, UP, buff=0.06)
                vals_grp.add(vlbl)

            fam_q = ui_text("Qwen3 Dense", size=15, color=BLUE_3B, weight=BOLD).move_to([ax.c2p(3.22, 0)[0], 2.22, 0])
            fam_m = ui_text("MoE", size=15, color=GOLD_3B, weight=BOLD).move_to([ax.c2p(7.72, 0)[0], 2.22, 0])
            fam_g = ui_text("Gemma 4", size=15, color=PURPLE_3B, weight=BOLD).move_to([ax.c2p(10.72, 0)[0], 2.22, 0])

            self.play(
                ReplacementTransform(bpr_bulk_eq, chart_title),
                Create(ax), Create(null_line), FadeIn(null_lbl),
                FadeIn(fam_q), FadeIn(fam_m), FadeIn(fam_g),
                run_time=1.6,
            )
            self.play(
                LaggedStart(*[FadeIn(b, shift=UP * 0.22) for b in bars_grp], lag_ratio=0.10),
                LaggedStart(*[FadeIn(l) for l in lbls_grp], lag_ratio=0.08),
                LaggedStart(*[FadeIn(v) for v in vals_grp], lag_ratio=0.10),
                run_time=3.8,
            )
            self._sync_to(b7_t0, 7.6)
            self.play(
                Indicate(bars_grp[4], color=YELLOW_3B, scale_factor=1.04),
                Indicate(bars_grp[10], color=YELLOW_3B, scale_factor=1.04),
                run_time=1.2,
            )
            self._sync_to(b7_t0, 12.2)

            # Plain-English Linear Probes Card (top-right)
            probe_card = RoundedRectangle(
                width=3.88, height=1.92, corner_radius=0.14,
                fill_color=DARK_CARD, fill_opacity=0.95,
                stroke_color=BLUE_3B, stroke_width=1.6,
            ).move_to([4.18, 1.15, 0])
            p_t1 = ui_text("12 / 12 Linear Probes Won", size=17, color=WHITE, weight=BOLD).move_to([4.18, 1.74, 0])
            p_t2 = ui_text("Simple concept classifiers on top 10%", size=13, color=BLUE_3B, weight=BOLD).move_to([4.18, 1.32, 0])
            p_t3 = ui_text("+4.7 to +9.3% AUROC", size=16, color=GREEN_3B, weight=BOLD).move_to([4.18, 0.88, 0])
            p_t4 = ui_text("(+0.047 to +0.093 accuracy gain)", size=12, color=GREY_3B).move_to([4.18, 0.48, 0])
            self.play(FadeIn(probe_card), Write(p_t1), FadeIn(p_t2), Write(p_t3), FadeIn(p_t4), run_time=2.2)
            self._sync_to(b7_t0, 26.8)

            # Golden brace + arrow pointing cleanly DOWN onto the 3 MoE bars
            moe_bars_slice = VGroup(bars_grp[6], bars_grp[7], bars_grp[8])
            moe_vals_slice = VGroup(vals_grp[6], vals_grp[7], vals_grp[8])
            moe_brace = Brace(VGroup(moe_bars_slice, moe_vals_slice), UP, buff=0.08, color=GOLD_3B)
            moe_tag = ui_text("1.78–2.15×\nlowest here", size=14, color=GOLD_3B, weight=BOLD).move_to(
                [moe_brace.get_center()[0], 0.72, 0]
            )
            moe_arrow = Arrow(
                moe_tag.get_bottom() + DOWN * 0.04,
                moe_brace.get_top() + UP * 0.04,
                buff=0.04, color=GOLD_3B, stroke_width=3.2,
                max_tip_length_to_length_ratio=0.25,
            )

            moe_card = RoundedRectangle(
                width=3.88, height=1.95, corner_radius=0.14,
                fill_color=DARK_CARD, fill_opacity=0.95,
                stroke_color=GOLD_3B, stroke_width=1.8,
            ).move_to([4.18, -1.15, 0])
            m_t1 = ui_text("Episode 2 Mystery: MoEs", size=17, color=GOLD_3B, weight=BOLD).move_to([4.18, -0.52, 0])
            m_t2 = ui_text(
                "Lowest neuron privilege here,\nyet survive 90% pruning\nbetter than any dense model.\nWhy?",
                size=14, color=WHITE,
            ).move_to([4.18, -1.35, 0])

            self.play(
                FadeIn(moe_brace), FadeIn(moe_tag), Create(moe_arrow),
                run_time=1.4,
            )
            self.play(
                FadeIn(moe_card), FadeIn(m_t1), FadeIn(m_t2),
                run_time=1.5,
            )
            self.play(
                Indicate(moe_bars_slice, color=YELLOW_3B, scale_factor=1.05),
                Indicate(moe_card, color=GOLD_3B, scale_factor=1.02),
                run_time=1.2,
            )


if __name__ == "__main__":
    meta = render_manim_episode(
        script_path=Path(__file__).resolve(),
        scene_name="Episode01",
        beats=BEATS,
        out_mp4=OUT_MP4,
        contact_png=OUT_CONTACT,
    )
    print(meta)
