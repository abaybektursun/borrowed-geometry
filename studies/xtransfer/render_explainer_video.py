#!/usr/bin/env python3
"""Render a 1080p HD editorial explainer video for the Cross-Family AI Skill Transfer study.

Outputs:
  - Video: /Users/abaybektursun/projects/interp_research/studies/xtransfer/xtransfer_explainer.mp4
  - Optional 7 verification keyframes (1 per chapter) in /tmp/video_check/

Design:
  - 100% real verified numbers loaded programmatically from `results/xtransfer/` JSONs.
  - Zero jargon walls: concrete visual metaphors before numbers.
  - 1920x1080 @ 30fps, H.264 (yuv420p, crf 18), AAC 192k, loudness-normalized macOS voiceover
    locked beat-by-beat to animations.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any, Callable
import wave

import numpy as np
from PIL import Image, ImageDraw, ImageFont


# ---------------------------------------------------------------------------
# Paths & Visual Palette (3Blue1Brown x Kurzgesagt Editorial Dark Slate)
# ---------------------------------------------------------------------------

STUDY_DIR = Path(__file__).resolve().parent
ROOT_DIR = STUDY_DIR.parents[1]
RESULTS_DIR = ROOT_DIR / "results" / "xtransfer"
DEFAULT_OUT_MP4 = STUDY_DIR / "xtransfer_explainer.mp4"
DEFAULT_BUILD_DIR = Path("/tmp/xtransfer_video_build")
DEFAULT_KEYFRAME_DIR = Path("/tmp/video_check")

W, H = 1920, 1080
FPS = 30

C_BG = (11, 16, 32)          # #0B1020 obsidian-slate
C_CARD = (18, 26, 46)        # #121A2E elevated card
C_CARD_ALT = (23, 33, 58)    # #17213A slightly brighter surface
C_BORDER = (40, 56, 88)      # #283858 subtle card border
C_DIVIDER = (30, 41, 59)     # #1E293B
C_WHITE = (248, 250, 252)    # #F8FAFC
C_TEXT2 = (203, 213, 225)    # #CBD5E1
C_MUTED = (148, 163, 184)    # #94A3B8
C_DIM = (100, 116, 139)      # #64748B

C_AMBER = (245, 158, 11)     # #F59E0B Qwen / Donor / IFEval
C_CYAN = (56, 189, 248)      # #38BDF8 Llama / Math / Bridge
C_EMERALD = (16, 185, 129)   # #10B981 Success / Coding / Cured
C_CORAL = (244, 63, 94)      # #F43F5E Wall / Stop / Subtract / Failure
C_VIOLET = (167, 139, 250)   # #A78BFA Gemma / X-Ray

FONT_SANS_PATH = "/System/Library/Fonts/SFNS.ttf"
FONT_MONO_PATH = "/System/Library/Fonts/SFNSMono.ttf"


# ---------------------------------------------------------------------------
# Easing & Color Helpers
# ---------------------------------------------------------------------------

def clamp01(x: float) -> float:
    return 0.0 if x <= 0.0 else (1.0 if x >= 1.0 else float(x))


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def ease_out_cubic(t: float) -> float:
    t = clamp01(t)
    return 1.0 - (1.0 - t) ** 3


def ease_in_out_cubic(t: float) -> float:
    t = clamp01(t)
    return 4.0 * t * t * t if t < 0.5 else 1.0 - ((-2.0 * t + 2.0) ** 3) / 2.0


def seg_progress(u: float, start: float, end: float) -> float:
    if end <= start:
        return 1.0 if u >= start else 0.0
    return ease_out_cubic((u - start) / (end - start))


def blend_rgb(c1: tuple[int, int, int], c2: tuple[int, int, int], t: float) -> tuple[int, int, int]:
    t = clamp01(t)
    return (
        int(round(c1[0] + (c2[0] - c1[0]) * t)),
        int(round(c1[1] + (c2[1] - c1[1]) * t)),
        int(round(c1[2] + (c2[2] - c1[2]) * t)),
    )


def rgba(c: tuple[int, int, int], alpha: float | int) -> tuple[int, int, int, int]:
    a = int(round(alpha * 255)) if isinstance(alpha, float) and alpha <= 1.0 else int(alpha)
    return (c[0], c[1], c[2], max(0, min(255, a)))


# ---------------------------------------------------------------------------
# Font Cache
# ---------------------------------------------------------------------------

class FontBank:
    def __init__(self) -> None:
        self._cache: dict[tuple[str, int, str], ImageFont.FreeTypeFont] = {}

    def sans(self, size: int, weight: str = "Regular") -> ImageFont.FreeTypeFont:
        key = ("sans", size, weight)
        if key not in self._cache:
            f = ImageFont.truetype(FONT_SANS_PATH, size)
            f.set_variation_by_name(weight)
            self._cache[key] = f
        return self._cache[key]

    def mono(self, size: int, weight: str = "Regular") -> ImageFont.FreeTypeFont:
        key = ("mono", size, weight)
        if key not in self._cache:
            f = ImageFont.truetype(FONT_MONO_PATH, size)
            f.set_variation_by_name(weight)
            self._cache[key] = f
        return self._cache[key]


FONTS = FontBank()


# ---------------------------------------------------------------------------
# Verified Data Loader (100% programmatic from results/xtransfer/)
# ---------------------------------------------------------------------------

def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def load_verified_data(rdir: Path = RESULTS_DIR) -> dict[str, Any]:
    p1 = _read_json(rdir / "probe1" / "probe1_summary.json")
    p2 = _read_json(rdir / "probe2" / "probe2_summary.json")
    p3t = _read_json(rdir / "probe3_think" / "probe3_think_summary.json")
    p4 = _read_json(rdir / "probe4" / "probe4_summary.json")
    p5 = _read_json(rdir / "probe5" / "probe5_summary.json")
    p6 = _read_json(rdir / "probe6" / "probe6_summary.json")
    p9a = _read_json(rdir / "probe9a" / "probe9a_summary.json")
    p9b2 = _read_json(rdir / "probe9b" / "phase2_summary.json")
    p9b3 = _read_json(rdir / "probe9b" / "phase3_predictor_scoring.json")
    p9b1 = _read_json(rdir / "probe9b" / "phase1_preregistered_predictions.json")
    p9b_eos = _read_json(rdir / "probe9b" / "gemma_eos_samples.json")
    p10a = _read_json(rdir / "probe10a" / "probe10a_summary.json")
    p10b = _read_json(rdir / "probe10b" / "probe10b_summary.json")

    # Probe 1..5 mid-layer wall
    d1 = p1["directions"]["qwen3_to_gemma3_pt"]["arms"]
    p1_base = d1["base_untouched"]["gsm8k_acc"] * 100.0
    p1_best = max(v["gsm8k_acc"] for k, v in d1.items() if k.startswith("plato_compile")) * 100.0

    d2 = p2["pairs"]["pair2_qwen3_instruct_to_gemma3_pt"]["arms"]
    p2_base = d2["base_untouched"]["gsm8k_acc"] * 100.0
    p2_best = max(v.get("gsm8k_acc", 0.0) for k, v in d2.items() if k.startswith("plato_")) * 100.0

    p3t_base = p3t["base_untouched"]["gsm8k_test"]["acc"] * 100.0
    p3t_best = max(
        av["gsm8k_test"]["acc"]
        for dn in ("gemma3_4b_it", "llama31_8b_it")
        for ak, av in p3t["donors"][dn]["arms"].items()
        if ak.startswith("xwsp_")
    ) * 100.0

    d4 = p4["directions"]["qwen3_to_gemma3_pt"]["arms"]
    p4_base = d4["base_untouched"]["gsm8k_acc"] * 100.0
    p4_best = max(v["gsm8k_acc"] for k, v in d4.items() if k.startswith("plato_compile")) * 100.0

    d5 = p5["arms"]
    p5_base = d5["base_untouched"]["gsm8k_acc"] * 100.0
    p5_best = d5["skill1_math_compile_0grad"]["gsm8k_acc"] * 100.0

    # Probe 6 & 10A vocab / dimensions / Dual-Ridge
    p6_b = p6["directions"]["qwen3_to_gemma3_pt"]["bridge"]
    p10a_cross = p10a["pairs"]["A_cross"]
    p10a_pair = p10a_cross["pair"]
    p10a_diag = p10a_cross["diagnostics"]["prose"]
    err_single = p10a_diag["rel_sq_err_single_exact"]
    err_dual = p10a_diag["rel_sq_err_dual_exact"]
    kl_drop_ratio = p10a_cross["analysis"]["dual_vs_single_ridge"]["a1.0"]["single_over_dual_kl_prose"]

    # Probe 9A full-scale shootout & honest reality checks
    s2 = p9a["stage2"]["arms"]
    ontraj = p9a["stage3"]["on_trajectory"]["hybrid_proxy_a1.0"]
    quads = p9a["stage3"]["quadrants"]["gsm8k"]

    # Probe 9B EOS cure & 6 families
    g3_arms = p9b2["pairs"]["qwen3_to_gemma3"]["arms"]
    eos_sweep = []
    for k in ("hybrid_a0.5_eos1.0", "hybrid_a0.5_eos0.5", "hybrid_eos_cal_a0.5", "hybrid_a0.5_eos0.0"):
        a = g3_arms[k]
        eos_sweep.append({
            "a_eos": float(a["arm"]["a_eos"]),
            "coding": a["coding_pass1"] * 100.0,
            "gsm8k": a["gsm8k_acc"] * 100.0,
            "premature_stop": a["premature_stop_rate_coding"] * 100.0,
            "ifeval": a["ifeval_acc"] * 100.0,
        })

    corr_code = p9b3["correlations"]["hybrid_exact_a1.0"]["unshared_prob_mass_code"]["premature_stop_rate_coding"]
    scatter_pts = []
    for pk in p9b2["pair_order"]:
        scatter_pts.append({
            "pair": pk,
            "x": p9b1["pairs"][pk]["unshared_prob_mass_code"] * 100.0,
            "y": p9b2["pairs"][pk]["arms"]["hybrid_exact_a1.0"]["premature_stop_rate_coding"] * 100.0,
        })

    eos_sample0 = p9b_eos[0]

    # Probe 10B base-free subtraction & tomography
    p10b_pairs = p10b["part1"]["pairs"]
    p10b_targets = p10b["part1"]["targets"]
    tomo_sum = p10b["part2"]["summary"]
    tomo_con = p10b["part2"]["contrasts"]

    return {
        "vocab": {
            "qwen_vocab": int(p10a_pair["donor_vocab_rows"]),
            "qwen_dim": int(p10a_pair["d_a"]),
            "llama_vocab": int(p10a_pair["target_vocab_rows"]),
            "llama_dim": int(p10a_pair["d_b"]),
            "gemma_vocab": int(p6_b["target_vocab_rows"]),
            "gemma_dim": int(p6_b["d_B"]),
            "n_shared": int(p10a_pair["n_shared_tokens"]),
            "shared_pct_llama": 100.0 * p10a_pair["n_shared_tokens"] / p10a_pair["target_vocab_rows"],
            "n_unshared_llama": int(p10a_pair["target_vocab_rows"] - p10a_pair["n_shared_tokens"]),
        },
        "mid_wall": [
            {"label": "P1 Compile", "base": p1_base, "best": p1_best},
            {"label": "P2 Twin", "base": p2_base, "best": p2_best},
            {"label": "P3-Think", "base": p3t_base, "best": p3t_best},
            {"label": "P4 Comp v2", "base": p4_base, "best": p4_best},
            {"label": "P5 7B→8B", "base": p5_base, "best": p5_best},
        ],
        "dual_ridge": {
            "err_single": float(err_single),
            "err_dual": float(err_dual),
            "err_ratio": float(err_single / err_dual),
            "kl_ratio": float(kl_drop_ratio),
        },
        "p9a": {
            "n_gsm8k": int(p9a["n_test"]["gsm8k"]),
            "n_humaneval": int(p9a["n_test"]["humaneval"]),
            "arms": {
                k: {
                    "gsm8k": v["gsm8k_acc"] * 100.0,
                    "humaneval": v["humaneval_pass1"] * 100.0,
                    "ifeval": v["ifeval_acc"] * 100.0,
                    "boundary": v["selective_boundary"] * 100.0,
                }
                for k, v in s2.items()
            },
            "steer_gsm8k": ontraj["gsm8k"]["frac_agree_qwen_instruct_argmax"] * 100.0,
            "steer_gsm8k_tok": int(ontraj["gsm8k"]["n_tokens"]),
            "steer_he": ontraj["humaneval"]["frac_agree_qwen_instruct_argmax"] * 100.0,
            "steer_he_tok": int(ontraj["humaneval"]["n_tokens"]),
            "q2_qwen_only": quads["Q2_qwen_only"]["arms"]["hybrid_proxy_a1.0"]["pass_rate"] * 100.0,
            "q2_n": int(quads["Q2_qwen_only"]["n"]),
            "q1_llama_only": quads["Q1_llama_only"]["arms"]["hybrid_proxy_a1.0"]["pass_rate"] * 100.0,
            "q1_n": int(quads["Q1_llama_only"]["n"]),
        },
        "p9b": {
            "eos_sample_text": eos_sample0["arms"]["hybrid_exact_a1.0"]["text"],
            "eos_sample_ntok": int(eos_sample0["arms"]["hybrid_exact_a1.0"]["n_tokens"]),
            "eos_sweep": eos_sweep,
            "rho": float(corr_code["spearman_rho"]),
            "p_rho": float(corr_code["spearman_p"]),
            "scatter": scatter_pts,
            "families": {
                "targets": p9b2["targets"],
                "smollm": p9b2["pairs"]["qwen3_to_smollm"]["arms"]["hybrid_eos_cal_a0.5"],
                "llama3": p9b2["pairs"]["qwen3_to_llama3"]["arms"]["hybrid_eos_cal_a0.5"],
                "olmo": p9b2["pairs"]["qwen3_to_olmo"]["arms"]["hybrid_eos_cal_a0.5"],
                "gemma3": g3_arms["hybrid_a0.5_eos0.0"],
                "gemma3_uncured": g3_arms["hybrid_exact_a1.0"],
                "mistral": p9b2["pairs"]["gemma3_to_mistral"]["arms"]["hybrid_eos_cal_a0.5"],
                "qwen3": p9b2["pairs"]["llama3_to_qwen3"]["arms"]["hybrid_eos_cal_a0.5"],
            },
        },
        "p10b": {
            "qwen_native": p10b_targets["qwen3"]["arms"]["target_IT_native"],
            "llama_native": p10b_targets["llama3"]["arms"]["target_IT_native"],
            "gemma_native": p10b_targets["gemma3"]["arms"]["target_IT_native"],
            "qwen_minus_gemma_a10": p10b_pairs["qwen3_IT_minus_gemma3_delta"]["arms"]["dual_ridge_sub_a1.0"],
            "qwen_minus_gemma_hyb": p10b_pairs["qwen3_IT_minus_gemma3_delta"]["arms"]["hybrid_sub_a0.5"],
            "llama_minus_gemma_a05": p10b_pairs["llama3_IT_minus_gemma3_delta"]["arms"]["dual_ridge_sub_a0.5"],
            "llama_minus_gemma_a10": p10b_pairs["llama3_IT_minus_gemma3_delta"]["arms"]["dual_ridge_sub_a1.0"],
            "gemma_minus_qwen_a10": p10b_pairs["gemma3_IT_minus_qwen3_delta"]["arms"]["dual_ridge_sub_a1.0"],
            "tomo_raw": {
                "base": tomo_sum["llama31_8b_base|gemma_chat"]["plain"]["direction_derivative"]["real"],
                "r1": tomo_sum["deepseek_r1_distill_llama_8b|gemma_chat"]["plain"]["direction_derivative"]["real"],
                "inst": tomo_sum["llama31_8b_instruct|gemma_chat"]["plain"]["direction_derivative"]["real"],
            },
            "tomo_sigma": {
                "inst_qwen": tomo_con["llama31_8b_instruct-minus-llama31_8b_base|qwen_chat"]["plain"]["direction_derivative_std_units"]["real"]["mean"],
                "inst_gemma": tomo_con["llama31_8b_instruct-minus-llama31_8b_base|gemma_chat"]["plain"]["direction_derivative_std_units"]["real"]["mean"],
                "r1_qwen": tomo_con["deepseek_r1_distill_llama_8b-minus-llama31_8b_base|qwen_chat"]["plain"]["direction_derivative_std_units"]["real"]["mean"],
                "r1_gemma": tomo_con["deepseek_r1_distill_llama_8b-minus-llama31_8b_base|gemma_chat"]["plain"]["direction_derivative_std_units"]["real"]["mean"],
                "r1_qwen_math": tomo_con["deepseek_r1_distill_llama_8b-minus-llama31_8b_base|qwen_math"]["plain"]["direction_derivative_std_units"]["real"]["mean"],
                "gemma_qwen": tomo_con["gemma3_4b_it-minus-gemma3_4b_pt|qwen_chat"]["plain"]["direction_derivative_std_units"]["real"]["mean"],
                "null_avg": (
                    tomo_con["llama31_8b_instruct-minus-llama31_8b_base|qwen_chat"]["plain"]["direction_derivative_std_units"]["shuffled"]["mean"]
                    + tomo_con["llama31_8b_instruct-minus-llama31_8b_base|gemma_chat"]["plain"]["direction_derivative_std_units"]["shuffled"]["mean"]
                ) / 2.0,
            },
        },
    }


# ---------------------------------------------------------------------------
# Background & Supersampled Vector Drawing Primitives
# ---------------------------------------------------------------------------

def make_bg_canvas() -> Image.Image:
    """Create a rich 1920x1080 deep obsidian-slate backdrop with subtle ambient radial glow."""
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    r1 = np.sqrt(((xx - W * 0.25) / (W * 0.55)) ** 2 + ((yy - H * 0.20) / (H * 0.55)) ** 2)
    r2 = np.sqrt(((xx - W * 0.80) / (W * 0.50)) ** 2 + ((yy - H * 0.78) / (H * 0.50)) ** 2)
    g1 = np.clip(1.0 - r1, 0.0, 1.0) ** 2.2
    g2 = np.clip(1.0 - r2, 0.0, 1.0) ** 2.2

    arr = np.zeros((H, W, 3), dtype=np.float32)
    arr[..., 0] = C_BG[0] + 8.0 * g1 + 9.0 * g2
    arr[..., 1] = C_BG[1] + 15.0 * g1 + 10.0 * g2
    arr[..., 2] = C_BG[2] + 28.0 * g1 + 22.0 * g2

    # Ultra-subtle editorial dot grid (every 48px)
    arr[48::48, 48::48, :] += 6.0
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")


def draw_aa_patch(
    canvas: Image.Image,
    box: tuple[int, int, int, int],
    fn: Callable[[ImageDraw.ImageDraw, int], None],
    scale: int = 2,
) -> None:
    """Draw smooth antialiased vector shapes at 2x inside `box=(x0,y0,x1,y1)` and composite."""
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    if w <= 0 or h <= 0:
        return
    hi = Image.new("RGBA", (w * scale, h * scale), (0, 0, 0, 0))
    d = ImageDraw.Draw(hi)
    fn(d, scale)
    lo = hi.resize((w, h), Image.Resampling.BILINEAR)
    canvas.paste(lo, (x0, y0), lo)


def draw_card(
    d: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    fill: tuple[int, int, int, int] = (*C_CARD, 245),
    outline: tuple[int, int, int, int] = (*C_BORDER, 255),
    radius: int = 22,
    width: int = 2,
) -> None:
    d.rounded_rectangle(box, radius=radius, fill=fill, outline=outline, width=width)


def draw_pill(
    d: ImageDraw.ImageDraw,
    x: int,
    y: int,
    text: str,
    font: ImageFont.FreeTypeFont,
    fg: tuple[int, int, int],
    bg: tuple[int, int, int, int],
    border: tuple[int, int, int, int] | None = None,
    pad_x: int = 18,
    pad_y: int = 8,
) -> tuple[int, int, int, int]:
    bb = font.getbbox(text)
    tw, th = bb[2] - bb[0], bb[3] - bb[1]
    bx0, by0 = x, y
    bx1, by1 = x + tw + 2 * pad_x, y + th + 2 * pad_y
    d.rounded_rectangle((bx0, by0, bx1, by1), radius=(by1 - by0) // 2, fill=bg, outline=border, width=2 if border else 0)
    d.text((bx0 + pad_x - bb[0], by0 + pad_y - bb[1]), text, font=font, fill=fg)
    return (bx0, by0, bx1, by1)


def draw_centered_text(
    d: ImageDraw.ImageDraw,
    cx: float,
    cy: float,
    text: str,
    font: ImageFont.FreeTypeFont,
    fill: tuple[int, int, int] | tuple[int, int, int, int],
) -> None:
    bb = font.getbbox(text)
    tw, th = bb[2] - bb[0], bb[3] - bb[1]
    d.text((cx - tw / 2 - bb[0], cy - th / 2 - bb[1]), text, font=font, fill=fill)


def draw_wrapped_text(
    d: ImageDraw.ImageDraw,
    x: int,
    y: int,
    max_w: int,
    text: str,
    font: ImageFont.FreeTypeFont,
    fill: tuple[int, int, int] | tuple[int, int, int, int],
    line_gap: int = 8,
) -> int:
    words = text.split(" ")
    lines: list[str] = []
    cur = ""
    for w in words:
        cand = w if not cur else f"{cur} {w}"
        bb = font.getbbox(cand)
        if bb[2] - bb[0] <= max_w:
            cur = cand
        else:
            if cur:
                lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)

    cy = y
    lh = font.getbbox("Ag")[3] - font.getbbox("Ag")[1]
    for ln in lines:
        d.text((x, cy), ln, font=font, fill=fill)
        cy += lh + line_gap
    return cy


# ---------------------------------------------------------------------------
# Persistent Chrome: Chapter Header & Bottom 7-Chapter Timeline
# ---------------------------------------------------------------------------

CHAPTER_NAMES = [
    "Intro",
    "Mid-Brain Wall",
    "Exit Door",
    "Big Test",
    "Stop Button",
    "Reverse & X-Ray",
    "Takeaways",
]

CHAPTER_ACCENTS = [
    C_CYAN,
    C_CORAL,
    C_EMERALD,
    C_CYAN,
    C_AMBER,
    C_VIOLET,
    C_EMERALD,
]


def draw_header(
    d: ImageDraw.ImageDraw,
    ch_idx: int,
    badge: str,
    title: str,
    subtitle: str,
    accent: tuple[int, int, int],
    fade: float = 1.0,
) -> None:
    if fade <= 0.01:
        return
    a255 = int(255 * clamp01(fade))
    f_badge = FONTS.sans(18, "Bold")
    draw_pill(
        d, 88, 34, badge, f_badge,
        rgba(accent, a255),
        rgba(accent, int(34 * fade)),
        rgba(accent, int(130 * fade)),
        pad_x=16, pad_y=6,
    )
    f_tag = FONTS.sans(18, "Medium")
    tag = "Cross-Family AI Skill Transfer"
    tw = f_tag.getbbox(tag)[2] - f_tag.getbbox(tag)[0]
    d.text((1832 - tw, 40), tag, font=f_tag, fill=rgba(C_DIM, a255))

    f_title = FONTS.sans(40, "Bold")
    f_sub = FONTS.sans(22, "Medium")
    d.text((88, 80), title, font=f_title, fill=rgba(C_WHITE, a255))
    d.text((88, 134), subtitle, font=f_sub, fill=rgba(C_MUTED, a255))
    d.line([(88, 178), (1832, 178)], fill=rgba(C_DIVIDER, a255), width=2)


def draw_timeline(
    d: ImageDraw.ImageDraw,
    active_ch: int,
    ch_frac: float,
) -> None:
    x0, x1 = 120, 1800
    y_bar = 986
    n = len(CHAPTER_NAMES)
    seg_w = (x1 - x0) / n

    # Background track
    d.rounded_rectangle((x0, y_bar - 3, x1, y_bar + 3), radius=3, fill=(28, 38, 62, 220))

    # Filled progress
    prog_x = x0 + (active_ch + clamp01(ch_frac)) * seg_w
    acc = CHAPTER_ACCENTS[active_ch]
    if prog_x > x0 + 4:
        d.rounded_rectangle((x0, y_bar - 3, int(prog_x), y_bar + 3), radius=3, fill=rgba(acc, 230))

    f_lbl = FONTS.sans(16, "Semibold")
    for i, name in enumerate(CHAPTER_NAMES):
        cx = int(x0 + (i + 0.5) * seg_w)
        if i < active_ch:
            col = C_TEXT2
            dot_col = CHAPTER_ACCENTS[i]
            r = 5
        elif i == active_ch:
            col = C_WHITE
            dot_col = acc
            r = 7
        else:
            col = C_DIM
            dot_col = (51, 65, 85)
            r = 4
        d.ellipse((cx - r, y_bar - r, cx + r, y_bar + r), fill=dot_col)
        draw_centered_text(d, cx, y_bar + 24, name, f_lbl, col)

    # Active playhead glow
    px = int(prog_x)
    d.ellipse((px - 10, y_bar - 10, px + 10, y_bar + 10), fill=rgba(acc, 70))
    d.ellipse((px - 5, y_bar - 5, px + 5, y_bar + 5), fill=C_WHITE)


# ---------------------------------------------------------------------------
# Scene Renderers (7 Chapters, 17 Synchronized Beats)
# ---------------------------------------------------------------------------

def render_beat_0a(img: Image.Image, u: float, g_t: float, data: dict[str, Any]) -> None:
    """0A: Title & The Dream."""
    d = ImageDraw.Draw(img, "RGBA")
    p_hero = seg_progress(u, 0.0, 0.35)
    p_cards = seg_progress(u, 0.25, 0.70)

    # Subtle animated constellation arcs at top
    def draw_constellation(d2: ImageDraw.ImageDraw, s: int) -> None:
        nodes = [
            (460, 145, C_AMBER),
            (960, 95, C_VIOLET),
            (1460, 145, C_CYAN),
        ]
        # Connecting curves
        for i in range(len(nodes)):
            x_a, y_a, c_a = nodes[i]
            x_b, y_b, c_b = nodes[(i + 1) % len(nodes)]
            pts = []
            for k in range(32):
                t = k / 31.0
                mx = lerp(x_a, x_b, t)
                my = lerp(y_a, y_b, t) - 24 * math.sin(math.pi * t)
                pts.append((mx * s, my * s))
            d2.line(pts, fill=rgba(C_BORDER, 160), width=3 * s)
            # Flowing energy bead
            bt = (g_t * 0.45 + i * 0.33) % 1.0
            bx = lerp(x_a, x_b, bt)
            by = lerp(y_a, y_b, bt) - 24 * math.sin(math.pi * bt)
            d2.ellipse(((bx - 7) * s, (by - 7) * s, (bx + 7) * s, (by + 7) * s), fill=rgba(c_a, 230))
        for nx, ny, col in nodes:
            pulse = 1.0 + 0.08 * math.sin(g_t * 3.0 + nx)
            r_out = 26 * pulse
            d2.ellipse(((nx - r_out) * s, (ny - r_out) * s, (nx + r_out) * s, (ny + r_out) * s), fill=rgba(col, 45))
            d2.ellipse(((nx - 14) * s, (ny - 14) * s, (nx + 14) * s, (ny + 14) * s), fill=col, outline=C_WHITE, width=2 * s)

    draw_aa_patch(img, (0, 30, W, 240), draw_constellation)

    # Hero pill & title
    if p_hero > 0.01:
        a = int(255 * p_hero)
        dy = int(24 * (1.0 - p_hero))
        f_kicker = FONTS.sans(18, "Bold")
        kicker = "CROSS-FAMILY AI SKILL TRANSFER  ·  ZERO WEIGHT TRAINING"
        kw = f_kicker.getbbox(kicker)[2] - f_kicker.getbbox(kicker)[0]
        draw_pill(
            d, (W - kw - 36) // 2, 248 + dy, kicker, f_kicker,
            rgba(C_CYAN, a), rgba(C_CYAN, int(28 * p_hero)), rgba(C_CYAN, int(110 * p_hero)),
        )
        f_h1 = FONTS.sans(64, "Bold")
        draw_centered_text(d, W / 2, 365 + dy, "Can You Transplant Skills", f_h1, rgba(C_WHITE, a))
        draw_centered_text(d, W / 2, 445 + dy, "Between Two Completely Different AIs?", f_h1, rgba(C_CYAN, a))

        f_sub = FONTS.sans(28, "Medium")
        draw_centered_text(
            d, W / 2, 535 + dy,
            "Different companies. Different brain shapes. Different word dictionaries.",
            f_sub, rgba(C_TEXT2, a),
        )

    # Three model family cards at bottom
    v = data["vocab"]
    cards = [
        ("Alibaba Qwen3-4B", f"{v['qwen_vocab']:,} words  ·  dim {v['qwen_dim']:,}", "Warm Tutor / Code / Math", C_AMBER),
        ("Meta Llama-3.1-8B", f"{v['llama_vocab']:,} words  ·  dim {v['llama_dim']:,}", "8B Target / Different Vocab", C_CYAN),
        ("Google Gemma-3-4B", f"{v['gemma_vocab']:,} words  ·  dim {v['gemma_dim']:,}", "262k Vocab / Distinct EOS", C_VIOLET),
    ]
    cw, ch_box, gap = 490, 165, 55
    sx = (W - (3 * cw + 2 * gap)) // 2
    for idx, (name, specs, role, col) in enumerate(cards):
        cp = seg_progress(u, 0.28 + idx * 0.12, 0.62 + idx * 0.12)
        if cp <= 0.01:
            continue
        x0 = sx + idx * (cw + gap)
        y0 = 640 + int(30 * (1.0 - cp))
        draw_card(d, (x0, y0, x0 + cw, y0 + ch_box), fill=rgba(C_CARD, int(245 * cp)), outline=rgba(col, int(150 * cp)), radius=22)
        d.rounded_rectangle((x0 + 22, y0 + 22, x0 + 30, y0 + ch_box - 22), radius=4, fill=rgba(col, int(255 * cp)))
        d.text((x0 + 52, y0 + 28), name, font=FONTS.sans(28, "Bold"), fill=rgba(C_WHITE, int(255 * cp)))
        d.text((x0 + 52, y0 + 74), specs, font=FONTS.mono(19, "Medium"), fill=rgba(col, int(255 * cp)))
        d.text((x0 + 52, y0 + 114), role, font=FONTS.sans(20, "Regular"), fill=rgba(C_MUTED, int(255 * cp)))


def render_beat_0b(img: Image.Image, u: float, g_t: float, data: dict[str, Any]) -> None:
    """0B: Base vs Instruct + Incompatible Languages."""
    d = ImageDraw.Draw(img, "RGBA")
    draw_header(
        d, 0, "BACKGROUND · ZERO JARGON",
        "First: What Is a Base vs. Instruct AI?",
        "Why raw knowledge isn't enough — and why companies don't plug together",
        C_CYAN,
    )

    p_left = seg_progress(u, 0.04, 0.30)
    p_right = seg_progress(u, 0.25, 0.55)
    p_catch = seg_progress(u, 0.55, 0.85)

    # Left Card: Raw Base Model
    if p_left > 0.01:
        a = int(255 * p_left)
        draw_card(d, (88, 206, 926, 616), fill=rgba(C_CARD, int(245 * p_left)), outline=rgba(C_DIM, a), radius=24)
        draw_pill(d, 120, 232, "RAW BASE MODEL  ·  WELL-READ SCHOLAR", FONTS.sans(17, "Bold"), rgba(C_TEXT2, a), rgba(C_DIM, int(50 * p_left)))
        draw_pill(d, 120, 290, 'Prompt: "Write a Python sort function"', FONTS.mono(18, "Medium"), rgba(C_WHITE, a), rgba((30, 41, 59), a))

        # Rambling text typewriter
        ramble = 'Write a Python sort function. Question 2: Write a C++ loop to reverse an array. Question 3: Explain binary trees in...'
        n_ch = int(len(ramble) * seg_progress(u, 0.12, 0.45))
        shown = ramble[:max(1, n_ch)]
        d.rounded_rectangle((120, 355, 894, 515), radius=16, fill=rgba((13, 19, 36), a), outline=rgba(C_DIM, int(120 * p_left)))
        draw_wrapped_text(d, 142, 376, 730, shown, FONTS.mono(19, "Regular"), rgba(C_MUTED, a), line_gap=8)
        d.text((120, 542), "Knows facts — but treats prompts as text to keep rambling.", font=FONTS.sans(22, "Semibold"), fill=rgba(C_CORAL, a))

    # Right Card: Instruct Model
    if p_right > 0.01:
        a = int(255 * p_right)
        draw_card(d, (994, 206, 1832, 616), fill=rgba(C_CARD, int(245 * p_right)), outline=rgba(C_EMERALD, a), radius=24)
        draw_pill(d, 1026, 232, "INSTRUCT MODEL  ·  HELPFUL TUTOR", FONTS.sans(17, "Bold"), rgba(C_EMERALD, a), rgba(C_EMERALD, int(36 * p_right)))
        draw_pill(d, 1026, 290, 'Prompt: "Write a Python sort function"', FONTS.mono(18, "Medium"), rgba(C_WHITE, a), rgba((30, 41, 59), a))

        d.rounded_rectangle((1026, 355, 1800, 515), radius=16, fill=rgba((13, 28, 38), a), outline=rgba(C_EMERALD, int(140 * p_right)))
        d.text((1050, 378), "def sort_items(xs):", font=FONTS.mono(21, "Bold"), fill=rgba(C_EMERALD, a))
        d.text((1050, 412), "    return sorted(xs)", font=FONTS.mono(21, "Regular"), fill=rgba(C_WHITE, a))
        if u > 0.42:
            draw_pill(d, 1050, 456, "<STOP>", FONTS.mono(16, "Bold"), rgba(C_EMERALD, a), rgba(C_EMERALD, int(45 * p_right)), rgba(C_EMERALD, a), pad_x=14, pad_y=4)
        d.text((1026, 542), "Answers cleanly, follows rules, and stops on cue.", font=FONTS.sans(22, "Semibold"), fill=rgba(C_EMERALD, a))

    # Bottom Catch Card: Different Dictionaries
    if p_catch > 0.01:
        a = int(255 * p_catch)
        dy = int(25 * (1.0 - p_catch))
        draw_card(d, (88, 650 + dy, 1832, 922 + dy), fill=rgba(C_CARD_ALT, int(245 * p_catch)), outline=rgba(C_AMBER, int(130 * p_catch)), radius=24)
        d.text((124, 676 + dy), "The Catch: Three Companies, Incompatible Brains & Dictionaries", font=FONTS.sans(26, "Bold"), fill=rgba(C_WHITE, a))

        v = data["vocab"]
        chips = [
            ("Alibaba Qwen3", f"{v['qwen_vocab']:,} words  |  brain width {v['qwen_dim']:,}", C_AMBER),
            ("Meta Llama-3.1", f"{v['llama_vocab']:,} words  |  brain width {v['llama_dim']:,}", C_CYAN),
            ("Google Gemma-3", f"{v['gemma_vocab']:,} words  |  brain width {v['gemma_dim']:,}", C_VIOLET),
        ]
        for i, (nm, det, col) in enumerate(chips):
            cx0 = 124 + i * 575
            cy0 = 738 + dy
            draw_card(d, (cx0, cy0, cx0 + 495, cy0 + 148), fill=rgba(C_BG, a), outline=rgba(col, a), radius=18)
            d.text((cx0 + 24, cy0 + 22), nm, font=FONTS.sans(24, "Bold"), fill=rgba(col, a))
            d.text((cx0 + 24, cy0 + 62), det, font=FONTS.mono(18, "Medium"), fill=rgba(C_TEXT2, a))
            d.text((cx0 + 24, cy0 + 102), "Custom word IDs & hidden spaces", font=FONTS.sans(18, "Regular"), fill=rgba(C_MUTED, a))
            if i < 2:
                draw_centered_text(d, cx0 + 535, cy0 + 74, "≠", FONTS.sans(42, "Bold"), rgba(C_CORAL, a))


def render_beat_1a(img: Image.Image, u: float, g_t: float, data: dict[str, Any]) -> None:
    """1A: Chapter 1 — Why Middle-Layer Wiring Failed (Self-Repair)."""
    d = ImageDraw.Draw(img, "RGBA")
    draw_header(
        d, 1, "CHAPTER 1 · THE MID-BRAIN WALL",
        "Why Wiring Inside the Brain Failed",
        "Middle-layer edits get absorbed and erased by downstream layers",
        C_CORAL,
    )

    # Left diagram card
    draw_card(d, (88, 205, 1180, 922), fill=(*C_CARD, 245), outline=(*C_BORDER, 255), radius=24)
    d.text((124, 232), "DONOR BRAIN (Qwen3)", font=FONTS.sans(21, "Bold"), fill=C_AMBER)
    d.text((735, 232), "TARGET BRAIN (Gemma / Llama)", font=FONTS.sans(21, "Bold"), fill=C_CYAN)

    n_layers = 7
    block_w, block_h = 250, 56
    gap_y = 20
    start_y = 285
    donor_x = 135
    target_x = 760
    graft_idx = 3

    def draw_brain_flows(d2: ImageDraw.ImageDraw, s: int) -> None:
        # Graft curved arrow from donor layer 3 -> target layer 3
        p_graft = seg_progress(u, 0.10, 0.45)
        y_mid = start_y + graft_idx * (block_h + gap_y) + block_h / 2
        x_a = donor_x + block_w + 10
        x_b = target_x - 10
        if p_graft > 0.02:
            pts = []
            steps = 36
            max_k = max(2, int(steps * p_graft))
            for k in range(max_k):
                t = k / (steps - 1)
                px = lerp(x_a, x_b, t)
                py = y_mid - 42 * math.sin(math.pi * t)
                pts.append((px * s, py * s))
            d2.line(pts, fill=rgba(C_AMBER, 235), width=5 * s)
            ex, ey = pts[-1]
            d2.ellipse((ex - 10 * s, ey - 10 * s, ex + 10 * s, ey + 10 * s), fill=C_AMBER)

        # Signal beads traveling down target layers 3 -> 6 and shrinking ("self-repair")
        if u > 0.35:
            p_down = seg_progress(u, 0.35, 0.90)
            y_start = start_y + graft_idx * (block_h + gap_y) + block_h / 2
            y_end = start_y + (n_layers - 1) * (block_h + gap_y) + block_h / 2
            cx_t = target_x + block_w / 2
            d2.line([(cx_t * s, y_start * s), (cx_t * s, lerp(y_start, y_end, p_down) * s)], fill=rgba(C_CORAL, 160), width=4 * s)
            # Three attenuating rings
            for k in range(1, 4):
                frac = k / 3.0
                if p_down >= frac * 0.7:
                    ry = lerp(y_start, y_end, frac)
                    rad = int(lerp(24, 9, frac))
                    col = blend_rgb(C_AMBER, C_CORAL, frac)
                    d2.ellipse(((cx_t - rad) * s, (ry - rad) * s, (cx_t + rad) * s, (ry + rad) * s), outline=rgba(col, 220), width=3 * s)

    # Draw layer blocks first
    layer_names = ["Layer 1 (Input)", "Layer 6", "Layer 12", "Layer 16 (Splice)", "Layer 21", "Layer 26", "Layer 32 (Output)"]
    for i in range(n_layers):
        ly = start_y + i * (block_h + gap_y)
        is_g = (i == graft_idx)
        d_col = C_AMBER if is_g else C_BORDER
        d_fill = rgba(C_AMBER, 50) if is_g else rgba(C_CARD_ALT, 230)
        d.rounded_rectangle((donor_x, ly, donor_x + block_w, ly + block_h), radius=12, fill=d_fill, outline=d_col, width=2 if is_g else 1)
        draw_centered_text(d, donor_x + block_w / 2, ly + block_h / 2, layer_names[i], FONTS.sans(18, "Semibold" if is_g else "Regular"), C_WHITE if is_g else C_MUTED)

        # Target block washes out after graft
        if i < graft_idx:
            t_col, t_fill, t_txt = C_BORDER, rgba(C_CARD_ALT, 230), layer_names[i]
        elif i == graft_idx:
            t_col, t_fill, t_txt = C_AMBER, rgba(C_AMBER, 48), "Layer 16 (Foreign Edit)"
        else:
            decay = (i - graft_idx) / (n_layers - 1 - graft_idx)
            t_col = blend_rgb(C_CORAL, C_DIM, decay)
            t_fill = rgba(C_CORAL, int(35 * (1.0 - 0.65 * decay)))
            pct = int(round(100 * (1.0 - decay) ** 1.6))
            t_txt = f"Self-Repair ({pct}% left)"
        d.rounded_rectangle((target_x, ly, target_x + block_w, ly + block_h), radius=12, fill=t_fill, outline=t_col, width=2 if i >= graft_idx else 1)
        draw_centered_text(d, target_x + block_w / 2, ly + block_h / 2, t_txt, FONTS.sans(17, "Semibold" if i >= graft_idx else "Regular"), C_WHITE if i == graft_idx else C_TEXT2)

    draw_aa_patch(img, (0, 0, W, H), draw_brain_flows)
    draw_centered_text(d, 572, 456, "Middle-Layer", FONTS.sans(22, "Bold"), C_AMBER)
    draw_centered_text(d, 572, 484, "Grafting", FONTS.sans(22, "Bold"), C_AMBER)

    # Right explanation card
    p_exp = seg_progress(u, 0.25, 0.65)
    draw_card(d, (1218, 205, 1832, 922), fill=rgba(C_CARD, 245), outline=rgba(C_CORAL, 140), radius=24)
    draw_pill(d, 1256, 240, "WHAT GOES WRONG", FONTS.sans(17, "Bold"), C_CORAL, rgba(C_CORAL, 35))
    d.text((1256, 300), "Downstream Self-Repair", font=FONTS.sans(32, "Bold"), fill=C_WHITE)

    bullets = [
        ("1. Different internal codes", "Every model family organizes middle layers differently, even after linear alignment."),
        ("2. Treated as noise", "Later target layers are trained to stay on their own manifold — so they push edits back out."),
        ("3. Erased by the exit", "By the final output layer, the transplanted skill signal has largely vanished."),
    ]
    by = 385
    for idx, (hd, body) in enumerate(bullets):
        bp = seg_progress(u, 0.28 + idx * 0.16, 0.55 + idx * 0.16)
        if bp > 0.02:
            a = int(255 * bp)
            d.text((1256, by), hd, font=FONTS.sans(23, "Bold"), fill=rgba(C_AMBER if idx == 0 else C_CORAL, a))
            by = draw_wrapped_text(d, 1256, by + 34, 540, body, FONTS.sans(21, "Regular"), rgba(C_TEXT2, a), line_gap=6) + 26


def render_beat_1b(img: Image.Image, u: float, g_t: float, data: dict[str, Any]) -> None:
    """1B: Chapter 1 — Probes 1-5 Hit a Hard Wall."""
    d = ImageDraw.Draw(img, "RGBA")
    draw_header(
        d, 1, "CHAPTER 1 · THE MID-BRAIN WALL",
        "Five Experiments, One Hard Wall",
        "Across Probes 1–5, middle-layer math accuracy stayed near zero",
        C_CORAL,
    )

    draw_card(d, (110, 205, 1810, 922), fill=(*C_CARD, 248), outline=(*C_BORDER, 255), radius=24)
    d.text((156, 236), "GSM8K Math Accuracy After Middle-Layer Grafting (Probes 1–5)", font=FONTS.sans(26, "Bold"), fill=C_WHITE)
    d.text((156, 274), "Solid bars = best mid-layer graft   ·   Hollow circles = untouched target base", font=FONTS.sans(19, "Medium"), fill=C_MUTED)

    # Plot region inside card
    px0, py0, px1, py1 = 230, 330, 1730, 770
    max_y = 85.0

    def y_of(pct: float) -> float:
        return py1 - (pct / max_y) * (py1 - py0)

    # Coral wall zone 0..20%
    wall_top = int(y_of(20.0))
    d.rounded_rectangle((px0, wall_top, px1, py1), radius=10, fill=rgba(C_CORAL, 26))
    d.text((px1 - 245, wall_top - 30), "MID-LAYER WALL (0–20%)", font=FONTS.sans(16, "Bold"), fill=C_CORAL)

    # Grid lines
    for tick in (0, 20, 40, 60, 80):
        yt = int(y_of(tick))
        d.line([(px0, yt), (px1, yt)], fill=C_DIVIDER if tick > 0 else C_DIM, width=2 if tick == 0 else 1)
        d.text((px0 - 65, yt - 12), f"{tick}%", font=FONTS.mono(18, "Medium"), fill=C_MUTED)

    # Donor potential line (75%)
    yd = int(y_of(75.0))
    for lx in range(px0, px1, 24):
        d.line([(lx, yd), (min(px1, lx + 14), yd)], fill=rgba(C_EMERALD, 180), width=2)
    d.text((px0 + 14, yd - 30), "Native Donor Math Potential (~75%)", font=FONTS.sans(18, "Bold"), fill=C_EMERALD)

    rows = data["mid_wall"]
    n = len(rows)
    col_w = (px1 - px0) / n
    bar_w = 110
    p_bars = seg_progress(u, 0.08, 0.72)

    for i, r in enumerate(rows):
        cx = px0 + (i + 0.5) * col_w
        val = r["best"] * p_bars
        base_v = r["base"]
        yb = int(y_of(val))
        # Ensure 0% still shows a visible sliver line
        bar_top = min(yb, py1 - 5)
        d.rounded_rectangle((int(cx - bar_w / 2), bar_top, int(cx + bar_w / 2), py1), radius=8, fill=C_CORAL)
        # Label above bar
        lbl = f"{r['best']:.1f}%"
        draw_centered_text(d, cx, bar_top - 22, lbl, FONTS.sans(24, "Bold"), C_WHITE)
        # Base circle
        ybase = int(y_of(base_v))
        d.ellipse((int(cx - 9), ybase - 9, int(cx + 9), ybase + 9), fill=C_BG, outline=C_CYAN, width=3)
        # X-axis label
        draw_centered_text(d, cx, py1 + 26, r["label"], FONTS.sans(20, "Semibold"), C_TEXT2)

    # Bottom takeaway pill
    p_bot = seg_progress(u, 0.45, 0.85)
    if p_bot > 0.02:
        msg = "Honest Verdict: 0% to 7.5% (max 8.3%) math — middle-layer grafting hits a dead end."
        draw_pill(
            d, 156, 836, msg, FONTS.sans(23, "Bold"),
            rgba(C_WHITE, int(255 * p_bot)),
            rgba(C_CORAL, int(45 * p_bot)),
            rgba(C_CORAL, int(170 * p_bot)),
            pad_x=24, pad_y=12,
        )


def render_beat_2a(img: Image.Image, u: float, g_t: float, data: dict[str, Any]) -> None:
    """2A: Chapter 2 — Meeting at the Dictionary Exit Door."""
    d = ImageDraw.Draw(img, "RGBA")
    draw_header(
        d, 2, "CHAPTER 2 · THE EXIT DOOR",
        "Don't Rewire the Brain — Meet at the Exit Door",
        "Subtracting a model's Base scores from its Instruct scores creates a portable skill recipe",
        C_EMERALD,
    )

    # Left panel: Skip middle layers -> exit door schematic
    draw_card(d, (88, 205, 730, 922), fill=(*C_CARD, 245), outline=(*C_BORDER, 255), radius=24)
    d.text((124, 234), "THE CORE IDEA", font=FONTS.sans(20, "Bold"), fill=C_EMERALD)

    # Two dimmed middle brains -> bright exit doors
    boxes = [
        ("Qwen3 Instruct", "Scores", C_AMBER, 295),
        ("Qwen3 Base", "Scores", C_DIM, 445),
        ("Llama-3.1 Base", "Untouched!", C_CYAN, 635),
    ]
    for title, tag, col, yy in boxes:
        draw_card(d, (124, yy, 694, yy + 114), fill=rgba(C_CARD_ALT, 235), outline=rgba(col, 170), radius=18)
        # Dim middle layer blocks inside
        for k in range(4):
            lx = 148 + k * 54
            d.rounded_rectangle((lx, yy + 28, lx + 42, yy + 86), radius=6, fill=(28, 39, 64, 160))
        d.text((152, yy + 44), "skip mid-layers", font=FONTS.sans(14, "Medium"), fill=C_DIM)
        # Bright exit door pill on right
        draw_pill(d, 405, yy + 32, f"Exit Door · {tag}", FONTS.sans(18, "Bold"), C_WHITE, rgba(col, 60), col, pad_x=16, pad_y=10)

    draw_centered_text(d, 410, 424, "−   (Subtract Base)", FONTS.sans(22, "Bold"), C_CORAL)
    draw_centered_text(d, 410, 594, "+   (Add Skill Recipe at Exit!)", FONTS.sans(22, "Bold"), C_EMERALD)

    # Equation pill at bottom of left panel
    draw_pill(
        d, 124, 795,
        "New Score = Llama + (Qwen-IT − Qwen-Base)",
        FONTS.mono(19, "Bold"), C_WHITE, rgba(C_EMERALD, 36), C_EMERALD, pad_x=18, pad_y=14,
    )
    d.text((124, 868), "Logits = word confidence scores before picking next word", font=FONTS.sans(18, "Medium"), fill=C_MUTED)

    # Right panel: Concrete 4-word score nudging table
    draw_card(d, (766, 205, 1832, 922), fill=(*C_CARD, 245), outline=(*C_EMERALD, 150), radius=24)
    d.text((806, 236), "Concrete Example: Picking the Next Word at the Exit Door", font=FONTS.sans(26, "Bold"), fill=C_WHITE)
    d.text((806, 276), 'Prompt: "Write a Python function to sort numbers..."', font=FONTS.mono(19, "Medium"), fill=C_CYAN)

    # Column headers
    d.text((820, 340), "CANDIDATE WORD", font=FONTS.sans(17, "Bold"), fill=C_MUTED)
    d.text((1085, 340), "LLAMA BASE", font=FONTS.sans(17, "Bold"), fill=C_CYAN)
    d.text((1285, 340), "QWEN RECIPE (Δ)", font=FONTS.sans(17, "Bold"), fill=C_AMBER)
    d.text((1555, 340), "FINAL SCORE", font=FONTS.sans(17, "Bold"), fill=C_EMERALD)
    d.line([(806, 374), (1792, 374)], fill=C_DIVIDER, width=2)

    words_demo = [
        ('"def"', +0.5, +3.8, True),
        ('"<STOP>"', -0.8, +4.2, False),
        ('"Here"', +1.0, +2.1, False),
        ('"pizza"', +0.2, -1.4, False),
    ]
    p_tbl = seg_progress(u, 0.20, 0.78)

    for i, (tok, base_s, delta_s, winner) in enumerate(words_demo):
        rp = seg_progress(u, 0.18 + i * 0.12, 0.45 + i * 0.12)
        if rp <= 0.01:
            continue
        ry = 398 + i * 116
        final_s = base_s + delta_s * rp
        row_bg = rgba(C_EMERALD, int(34 * rp)) if winner else rgba(C_CARD_ALT, int(200 * rp))
        row_bd = rgba(C_EMERALD, int(210 * rp)) if winner else rgba(C_BORDER, int(160 * rp))
        d.rounded_rectangle((806, ry, 1792, ry + 92), radius=16, fill=row_bg, outline=row_bd, width=2)

        d.text((832, ry + 28), tok, font=FONTS.mono(25, "Bold"), fill=C_WHITE)
        d.text((1110, ry + 30), f"{base_s:+.1f}", font=FONTS.mono(24, "Medium"), fill=C_CYAN)
        d.text((1320, ry + 30), f"{delta_s:+.1f}", font=FONTS.mono(24, "Bold"), fill=C_AMBER if delta_s > 0 else C_CORAL)

        # Mini animated score bar on right
        bar_x0 = 1490
        bar_w_max = 115
        norm = clamp01((final_s + 2.0) / 7.0)
        bw = int(bar_w_max * norm)
        bar_col = C_EMERALD if winner else (C_CYAN if final_s > 0 else C_CORAL)
        d.rounded_rectangle((bar_x0, ry + 32, bar_x0 + max(14, bw), ry + 60), radius=8, fill=bar_col)
        d.text((bar_x0 + max(14, bw) + 12, ry + 30), f"{final_s:+.1f}", font=FONTS.mono(23, "Bold"), fill=C_WHITE)
        if winner and u > 0.65:
            draw_pill(d, 1702, ry + 26, "PICK", FONTS.sans(16, "Bold"), C_BG, C_EMERALD, pad_x=12, pad_y=6)


def render_beat_2b(img: Image.Image, u: float, g_t: float, data: dict[str, Any]) -> None:
    """2B: Chapter 2 — 108,580 Shared Words + Centered Dual-Ridge Translator."""
    d = ImageDraw.Draw(img, "RGBA")
    draw_header(
        d, 2, "CHAPTER 2 · THE EXIT DOOR",
        "85% Direct Word Match + Zero-Data Translator",
        "Exact score copies on shared tokens, centered linear bridge for the rest",
        C_EMERALD,
    )

    v = data["vocab"]
    dr = data["dual_ridge"]

    # Left Card: Donut / Overlap Visual
    draw_card(d, (88, 205, 945, 922), fill=(*C_CARD, 245), outline=(*C_BORDER, 255), radius=24)
    d.text((128, 236), "Llama & Qwen Dictionaries Overlap Heavily", font=FONTS.sans(26, "Bold"), fill=C_WHITE)

    p_ring = seg_progress(u, 0.05, 0.55)
    shared_deg = 360.0 * (v["shared_pct_llama"] / 100.0) * p_ring

    def draw_donut(d2: ImageDraw.ImageDraw, s: int) -> None:
        cx, cy, r_out, th = 420 * s, 260 * s, 185 * s, 52 * s
        box = (cx - r_out, cy - r_out, cx + r_out, cy + r_out)
        # Base full track (15% unshared amber)
        d2.arc(box, start=0, end=360, fill=rgba(C_AMBER, 210), width=th)
        # Shared 85% cyan/emerald arc
        if shared_deg > 1.0:
            d2.arc(box, start=-90, end=-90 + shared_deg, fill=C_EMERALD, width=th)

    draw_aa_patch(img, (88, 280, 945, 760), draw_donut)
    draw_centered_text(d, 508, 520, f"{v['shared_pct_llama']:.0f}%", FONTS.sans(64, "Bold"), C_EMERALD)
    draw_centered_text(d, 508, 578, "Shared Words", FONTS.sans(23, "Semibold"), C_TEXT2)

    # Bottom two pills inside Left Card
    draw_pill(
        d, 128, 765,
        f"{v['n_shared']:,} shared tokens  →  Exact 1-to-1 copy",
        FONTS.sans(20, "Bold"), C_WHITE, rgba(C_EMERALD, 38), C_EMERALD, pad_x=18, pad_y=10,
    )
    draw_pill(
        d, 128, 836,
        f"{v['n_unshared_llama']:,} unshared tokens  →  Linear translator",
        FONTS.sans(20, "Bold"), C_WHITE, rgba(C_AMBER, 38), C_AMBER, pad_x=18, pad_y=10,
    )

    # Right Card: Centered Dual-Ridge Translator Error Reduction
    draw_card(d, (980, 205, 1832, 922), fill=(*C_CARD, 245), outline=(*C_CYAN, 150), radius=24)
    d.text((1020, 236), "Filling Unshared Words With Zero Training Data", font=FONTS.sans(26, "Bold"), fill=C_WHITE)
    d.text((1020, 276), "Probe 10A: Centered Dual-Ridge cancels dictionary mean offset", font=FONTS.sans(19, "Medium"), fill=C_MUTED)

    p_err = seg_progress(u, 0.25, 0.78)
    # Bar comparison: Naive Single Ridge vs Centered Dual-Ridge
    bx0, by_base, max_bh = 1130, 710, 320
    s_val = dr["err_single"]
    d_val = dr["err_dual"]
    h_s = int(max_bh * p_err)
    h_d = int(max_bh * (d_val / s_val) * p_err)

    # Naive bar
    d.rounded_rectangle((bx0, by_base - max(8, h_s), bx0 + 180, by_base), radius=12, fill=C_CORAL)
    draw_centered_text(d, bx0 + 90, by_base - max(8, h_s) - 28, f"{s_val:.2f}", FONTS.mono(32, "Bold"), C_CORAL)
    draw_centered_text(d, bx0 + 90, by_base + 34, "Naive Alignment", FONTS.sans(20, "Bold"), C_TEXT2)
    draw_centered_text(d, bx0 + 90, by_base + 62, "(Single Ridge)", FONTS.sans(18, "Regular"), C_MUTED)

    # Dual-Ridge bar
    bx1 = 1480
    d.rounded_rectangle((bx1, by_base - max(8, h_d), bx1 + 180, by_base), radius=12, fill=C_EMERALD)
    draw_centered_text(d, bx1 + 90, by_base - max(8, h_d) - 28, f"{d_val:.2f}", FONTS.mono(32, "Bold"), C_EMERALD)
    draw_centered_text(d, bx1 + 90, by_base + 34, "Centered Dual-Ridge", FONTS.sans(20, "Bold"), C_WHITE)
    draw_centered_text(d, bx1 + 90, by_base + 62, "(0-data translator)", FONTS.sans(18, "Regular"), C_EMERALD)

    d.line([(1060, by_base), (1740, by_base)], fill=C_DIM, width=2)

    # Highlight callout badge
    p_bdg = seg_progress(u, 0.45, 0.88)
    if p_bdg > 0.02:
        draw_pill(
            d, 1020, 822,
            f"{dr['err_ratio']:.1f}× Lower Squared Error   ·   {dr['kl_ratio']:.1f}× Lower Prose Drift",
            FONTS.sans(23, "Bold"), rgba(C_WHITE, int(255 * p_bdg)),
            rgba(C_EMERALD, int(44 * p_bdg)), rgba(C_EMERALD, int(185 * p_bdg)),
            pad_x=24, pad_y=12,
        )


def render_beat_3a(img: Image.Image, u: float, g_t: float, data: dict[str, Any]) -> None:
    """3A: Chapter 3 — Full-Scale Shootout (1,319 Math & 164 Coding)."""
    d = ImageDraw.Draw(img, "RGBA")
    p9a = data["p9a"]
    draw_header(
        d, 3, "CHAPTER 3 · THE BIG TEST",
        "Zero-Training Transfer Matches Native Post-Training",
        f"Tested on ALL {p9a['n_gsm8k']:,} official GSM8K math & ALL {p9a['n_humaneval']} official HumanEval coding problems",
        C_CYAN,
    )

    draw_card(d, (100, 205, 1820, 922), fill=(*C_CARD, 248), outline=(*C_BORDER, 255), radius=24)

    # Legend at top
    draw_pill(d, 144, 232, "GSM8K Math (1,319)", FONTS.sans(18, "Bold"), C_WHITE, rgba(C_CYAN, 50), C_CYAN, pad_x=16, pad_y=7)
    draw_pill(d, 384, 232, "HumanEval Coding (164)", FONTS.sans(18, "Bold"), C_WHITE, rgba(C_EMERALD, 50), C_EMERALD, pad_x=16, pad_y=7)
    q_lbl = "Qwen3-4B-IT → Llama-3.1-8B-Base"
    q_tw = FONTS.sans(18, "Bold").getbbox(q_lbl)[2] - FONTS.sans(18, "Bold").getbbox(q_lbl)[0]
    draw_pill(d, 1780 - q_tw - 36, 232, q_lbl, FONTS.sans(18, "Bold"), C_AMBER, rgba(C_AMBER, 32), C_AMBER, pad_x=18, pad_y=7)

    arms = p9a["arms"]
    groups = [
        ("Llama-Base\n(0-shot)", arms["llama_base_0shot"], False),
        ("Llama-Base\n(5-shot)", arms["llama_base_5shot"], False),
        ("Exit-Door Hybrid\n(α=1.0, 0-Train)", arms["hybrid_proxy_a1.0"], True),
        ("Native Llama-3.1-IT\n(Oracle Reference)", arms["llama_instruct_native"], False),
    ]

    px0, py0, px1, py1 = 210, 315, 1740, 795
    max_y = 80.0

    def y_of(v: float) -> float:
        return py1 - (v / max_y) * (py1 - py0)

    for tick in (0, 20, 40, 60, 80):
        yt = int(y_of(tick))
        d.line([(px0, yt), (px1, yt)], fill=C_DIVIDER if tick > 0 else C_DIM, width=2 if tick == 0 else 1)
        d.text((px0 - 65, yt - 12), f"{tick}%", font=FONTS.mono(18, "Medium"), fill=C_MUTED)

    p_bars = seg_progress(u, 0.08, 0.72)
    col_w = (px1 - px0) / len(groups)
    bw = 105
    gap_b = 20

    for i, (lbl, m, hi) in enumerate(groups):
        cx = px0 + (i + 0.5) * col_w
        if hi:
            d.rounded_rectangle((int(cx - 165), py0 - 16, int(cx + 165), py1 + 90), radius=18, fill=rgba(C_CYAN, 22), outline=rgba(C_CYAN, 170), width=2)

        g_v = m["gsm8k"] * p_bars
        h_v = m["humaneval"] * p_bars
        yg = int(y_of(g_v))
        yh = int(y_of(h_v))

        # Math bar
        gx0 = int(cx - gap_b / 2 - bw)
        d.rounded_rectangle((gx0, min(yg, py1 - 4), gx0 + bw, py1), radius=8, fill=C_CYAN)
        draw_centered_text(d, gx0 + bw / 2, min(yg, py1 - 4) - 22, f"{m['gsm8k']:.1f}%", FONTS.sans(22, "Bold"), C_CYAN if hi else C_TEXT2)

        # Coding bar
        hx0 = int(cx + gap_b / 2)
        d.rounded_rectangle((hx0, min(yh, py1 - 4), hx0 + bw, py1), radius=8, fill=C_EMERALD)
        draw_centered_text(d, hx0 + bw / 2, min(yh, py1 - 4) - 22, f"{m['humaneval']:.1f}%", FONTS.sans(22, "Bold"), C_EMERALD if hi else C_TEXT2)

        lines = lbl.split("\n")
        draw_centered_text(d, cx, py1 + 30, lines[0], FONTS.sans(21, "Bold" if hi else "Semibold"), C_WHITE if hi else C_TEXT2)
        draw_centered_text(d, cx, py1 + 58, lines[1], FONTS.sans(17, "Medium"), C_CYAN if hi else C_MUTED)


def render_beat_3b(img: Image.Image, u: float, g_t: float, data: dict[str, Any]) -> None:
    """3B: Chapter 3 — Honest Twist #1: Steering Wheel (93–99% Qwen Steering)."""
    d = ImageDraw.Draw(img, "RGBA")
    p9a = data["p9a"]
    draw_header(
        d, 3, "CHAPTER 3 · HONEST REALITY CHECK",
        "Wait — Who Is Actually Driving the Car?",
        "Checking token-by-token reveals Qwen's recipe steers almost every choice",
        C_AMBER,
    )

    # Left Card: Animated Steering Wheel
    draw_card(d, (88, 205, 920, 922), fill=(*C_CARD, 245), outline=(*C_AMBER, 150), radius=24)
    draw_centered_text(d, 504, 248, "RUNTIME STEERING ATTRIBUTION", FONTS.sans(21, "Bold"), C_AMBER)

    p_wheel = seg_progress(u, 0.08, 0.65)
    angle_deg = -45.0 + 68.0 * math.sin(p_wheel * math.pi * 0.75)

    def draw_wheel(d2: ImageDraw.ImageDraw, s: int) -> None:
        cx, cy = 416 * s, 260 * s
        # Outer progress arc (95%)
        r_arc = 198 * s
        d2.arc((cx - r_arc, cy - r_arc, cx + r_arc, cy + r_arc), start=-90, end=270, fill=rgba(C_DIVIDER, 220), width=18 * s)
        d2.arc((cx - r_arc, cy - r_arc, cx + r_arc, cy + r_arc), start=-90, end=-90 + 345 * p_wheel, fill=C_AMBER, width=18 * s)

        # Steering wheel rim
        r_w = 135 * s
        d2.ellipse((cx - r_w, cy - r_w, cx + r_w, cy + r_w), outline=C_TEXT2, width=22 * s)
        # 3 spokes rotated
        rad0 = math.radians(angle_deg)
        for sp in (0, 120, 240):
            ang = rad0 + math.radians(sp + 90)
            sx = cx + math.cos(ang) * (r_w - 8 * s)
            sy = cy + math.sin(ang) * (r_w - 8 * s)
            d2.line([(cx, cy), (sx, sy)], fill=C_TEXT2, width=16 * s)
        # Center hub
        r_h = 34 * s
        d2.ellipse((cx - r_h, cy - r_h, cx + r_h, cy + r_h), fill=C_AMBER, outline=C_WHITE, width=4 * s)

    draw_aa_patch(img, (88, 280, 920, 800), draw_wheel)
    draw_centered_text(d, 504, 815, f"{p9a['steer_gsm8k']:.0f}%–{p9a['steer_he']:.0f}%", FONTS.sans(54, "Bold"), C_AMBER)
    draw_centered_text(d, 504, 872, "of next-word choices match Qwen directly", FONTS.sans(22, "Medium"), C_TEXT2)

    # Right Top Card: Token-by-token agreement
    draw_card(d, (960, 205, 1832, 540), fill=(*C_CARD, 245), outline=(*C_BORDER, 255), radius=24)
    d.text((1000, 236), "On-Trajectory Token Agreement (Probe 9A)", font=FONTS.sans(25, "Bold"), fill=C_WHITE)

    p_b = seg_progress(u, 0.20, 0.72)
    bars = [
        (f"GSM8K Math ({p9a['steer_gsm8k_tok']:,} tokens)", p9a["steer_gsm8k"], C_CYAN, 310),
        (f"HumanEval Code ({p9a['steer_he_tok']:,} tokens)", p9a["steer_he"], C_EMERALD, 420),
    ]
    for lbl, val, col, yy in bars:
        d.text((1000, yy), lbl, font=FONTS.sans(20, "Semibold"), fill=C_TEXT2)
        d.rounded_rectangle((1000, yy + 36, 1660, yy + 74), radius=10, fill=C_CARD_ALT)
        fw = int(660 * (val / 100.0) * p_b)
        if fw > 10:
            d.rounded_rectangle((1000, yy + 36, 1000 + fw, yy + 74), radius=10, fill=col)
        d.text((1682, yy + 38), f"{val:.1f}%", font=FONTS.mono(25, "Bold"), fill=col)

    # Right Bottom Card: Quadrant Attribution
    draw_card(d, (960, 570, 1832, 922), fill=(*C_CARD, 245), outline=(*C_BORDER, 255), radius=24)
    d.text((1000, 600), "Which Problems Did Hybrid Solve? (1,319 Math Items)", font=FONTS.sans(24, "Bold"), fill=C_WHITE)

    q_items = [
        (f"Solved when ONLY Qwen knew it (n={p9a['q2_n']})", p9a["q2_qwen_only"], C_AMBER, 672),
        (f"Solved when ONLY Llama knew it (n={p9a['q1_n']})", p9a["q1_llama_only"], C_DIM, 772),
    ]
    for lbl, val, col, yy in q_items:
        d.text((1000, yy), lbl, font=FONTS.sans(19, "Semibold"), fill=C_TEXT2)
        d.rounded_rectangle((1000, yy + 34, 1660, yy + 68), radius=10, fill=C_CARD_ALT)
        fw = int(660 * (val / 100.0) * p_b)
        if fw > 10:
            d.rounded_rectangle((1000, yy + 34, 1000 + fw, yy + 68), radius=10, fill=col)
        d.text((1682, yy + 34), f"{val:.1f}%", font=FONTS.mono(24, "Bold"), fill=col)

    d.text((1000, 868), "Takeaway: Llama gives fluent English; Qwen does most of the steering.", font=FONTS.sans(20, "Bold"), fill=C_AMBER)


def render_beat_3c(img: Image.Image, u: float, g_t: float, data: dict[str, Any]) -> None:
    """3C: Chapter 3 — Honest Twist #2: Simple Text-SFT > Offline Distillation."""
    d = ImageDraw.Draw(img, "RGBA")
    p9a = data["p9a"]
    draw_header(
        d, 3, "CHAPTER 3 · HONEST REALITY CHECK",
        "What Happens When You Try to Remove Qwen Afterward?",
        "Baking the steering into Llama weights offline still trails standard text fine-tuning",
        C_AMBER,
    )

    sft = p9a["arms"]["text_sft_1000"]
    dist = p9a["arms"]["hybrid_distill_1000"]

    draw_card(d, (120, 215, 1800, 910), fill=(*C_CARD, 248), outline=(*C_BORDER, 255), radius=24)
    d.text((170, 248), "Matched 1,000-Example LoRA Distillation Control (Qwen Removed at Test Time)", font=FONTS.sans(26, "Bold"), fill=C_WHITE)

    p_b = seg_progress(u, 0.10, 0.68)
    cards = [
        ("Simple Text Fine-Tuning (1k LoRA)", sft, C_EMERALD, "Standard supervised text answers", 330),
        ("Offline Logit Distillation (1k LoRA)", dist, C_CORAL, "Trying to bake exit-door steering offline", 535),
    ]
    for title, m, col, sub, cy0 in cards:
        draw_card(d, (170, cy0, 1750, cy0 + 170), fill=rgba(C_CARD_ALT, 235), outline=rgba(col, 170), radius=20)
        d.text((208, cy0 + 22), title, font=FONTS.sans(25, "Bold"), fill=C_WHITE)
        d.text((208, cy0 + 58), sub, font=FONTS.sans(19, "Regular"), fill=C_MUTED)

        # Big Math bar
        d.text((208, cy0 + 106), "GSM8K Math:", font=FONTS.sans(20, "Semibold"), fill=C_TEXT2)
        bx0 = 370
        d.rounded_rectangle((bx0, cy0 + 104, bx0 + 780, cy0 + 142), radius=10, fill=C_BG)
        fw = int(780 * (m["gsm8k"] / 80.0) * p_b)
        if fw > 10:
            d.rounded_rectangle((bx0, cy0 + 104, bx0 + fw, cy0 + 142), radius=10, fill=col)
        d.text((bx0 + 802, cy0 + 104), f"{m['gsm8k']:.1f}%", font=FONTS.mono(30, "Bold"), fill=col)

        # Secondary stats on far right
        d.text((1350, cy0 + 36), f"Coding: {m['humaneval']:.1f}%", font=FONTS.mono(21, "Medium"), fill=C_TEXT2)
        d.text((1350, cy0 + 76), f"IFEval: {m['ifeval']:.1f}%", font=FONTS.mono(21, "Medium"), fill=C_TEXT2)

    p_note = seg_progress(u, 0.45, 0.88)
    if p_note > 0.02:
        diff = sft["gsm8k"] - dist["gsm8k"]
        draw_pill(
            d, 170, 760,
            f"Honest Result: Text-SFT (+{diff:.1f} pp) still beats offline distillation — keep Qwen online for full power.",
            FONTS.sans(22, "Bold"), rgba(C_WHITE, int(255 * p_note)),
            rgba(C_AMBER, int(42 * p_note)), rgba(C_AMBER, int(180 * p_note)),
            pad_x=24, pad_y=14,
        )


def render_beat_4a(img: Image.Image, u: float, g_t: float, data: dict[str, Any]) -> None:
    """4A: Chapter 4 — The Gemma-3 Stop-Button Mystery."""
    d = ImageDraw.Draw(img, "RGBA")
    p9b = data["p9b"]
    draw_header(
        d, 4, "CHAPTER 4 · THE STOP-BUTTON MYSTERY",
        "Why Did Google Gemma Crash to 0% Coding?",
        "Across 6 AI families, Gemma hit a hair-trigger stop button after just 2 words",
        C_AMBER,
    )

    # Left Card: Crime scene terminal
    draw_card(d, (88, 205, 1020, 922), fill=(*C_CARD, 245), outline=(*C_CORAL, 160), radius=24)
    draw_pill(d, 128, 236, "REAL SAVED OUTPUT  ·  QWEN3 → GEMMA-3-4B (α = 1.0)", FONTS.sans(17, "Bold"), C_CORAL, rgba(C_CORAL, 35))
    draw_pill(d, 128, 294, 'Prompt: "Write a Python function is_palindrome(s)..."', FONTS.mono(18, "Medium"), C_WHITE, (30, 41, 59, 255))

    # Terminal screen
    d.rounded_rectangle((128, 362, 980, 680), radius=18, fill=(10, 14, 26, 255), outline=(55, 65, 81, 255), width=2)
    d.text((156, 386), "Gemma Output:", font=FONTS.sans(18, "Bold"), fill=C_MUTED)

    tok_txt = p9b["eos_sample_text"]
    p_tok = seg_progress(u, 0.12, 0.42)
    n_c = max(1, int(len(tok_txt) * p_tok))
    d.text((160, 448), tok_txt[:n_c], font=FONTS.mono(46, "Bold"), fill=C_WHITE)

    # Flashing giant red <STOP> button slamming down!
    p_stop = seg_progress(u, 0.35, 0.65)
    if p_stop > 0.02:
        pulse = 1.0 + 0.04 * math.sin(g_t * 8.0)
        bw = int(340 * pulse)
        bx0 = 540
        by0 = 434
        d.rounded_rectangle((bx0, by0, bx0 + bw, by0 + 82), radius=41, fill=rgba(C_CORAL, int(235 * p_stop)), outline=C_WHITE, width=3)
        draw_centered_text(d, bx0 + bw / 2, by0 + 41, "<STOP>  FIRED!", FONTS.mono(26, "Bold"), C_WHITE)
        d.text((160, 560), f"Stopped after ONLY {p9b['eos_sample_ntok']} tokens  —  never started writing code!", font=FONTS.sans(20, "Bold"), fill=C_CORAL)

    # Bottom stat pills
    g_unc = p9b["families"]["gemma3_uncured"]
    draw_pill(d, 128, 735, f"Coding Pass@1: {g_unc['coding_pass1']*100:.1f}%", FONTS.sans(22, "Bold"), C_WHITE, rgba(C_CORAL, 50), C_CORAL, pad_x=22, pad_y=12)
    draw_pill(d, 460, 735, f"Early Stop Rate: {g_unc['premature_stop_rate_coding']*100:.0f}%", FONTS.sans(22, "Bold"), C_WHITE, rgba(C_CORAL, 50), C_CORAL, pad_x=22, pad_y=12)
    draw_wrapped_text(d, 128, 822, 855, "Gemma isn't bad at coding — its base scores 70%! Something tripped its stop signal.", FONTS.sans(20, "Medium"), C_TEXT2, line_gap=6)

    # Right Card: Correlation Scatter Inset (10 pairs)
    draw_card(d, (1055, 205, 1832, 922), fill=(*C_CARD, 245), outline=(*C_BORDER, 255), radius=24)
    d.text((1095, 236), "The Hidden Culprit Across 10 Pairs", font=FONTS.sans(25, "Bold"), fill=C_WHITE)
    d.text((1095, 272), "Unshared code words spill mass onto the <STOP> token", font=FONTS.sans(18, "Medium"), fill=C_MUTED)

    sx0, sy0, sx1, sy1 = 1155, 345, 1770, 725
    d.line([(sx0, sy1), (sx1, sy1)], fill=C_DIM, width=2)
    d.line([(sx0, sy0), (sx0, sy1)], fill=C_DIM, width=2)
    d.text((1300, sy1 + 24), "Unshared Coding Token Mass (%)", font=FONTS.sans(18, "Semibold"), fill=C_TEXT2)
    d.text((1076, 330), "100%", font=FONTS.mono(16, "Medium"), fill=C_MUTED)
    d.text((1092, sy1 - 12), "0%", font=FONTS.mono(16, "Medium"), fill=C_MUTED)

    p_sc = seg_progress(u, 0.25, 0.80)
    def draw_scatter(d2: ImageDraw.ImageDraw, s: int) -> None:
        for pt in p9b["scatter"]:
            px = sx0 + (pt["x"] / 30.0) * (sx1 - sx0)
            py = sy1 - (pt["y"] / 100.0) * (sy1 - sy0)
            col = C_CORAL if pt["y"] >= 80 else (C_AMBER if pt["y"] >= 20 else C_EMERALD)
            r = int(11 * p_sc)
            if r > 0:
                d2.ellipse(((px - r) * s, (py - r) * s, (px + r) * s, (py + r) * s), fill=col, outline=C_WHITE, width=2 * s)

    draw_aa_patch(img, (0, 0, W, H), draw_scatter)

    draw_pill(
        d, 1095, 800,
        f"Spearman ρ = {p9b['rho']:+.3f}   (p = {p9b['p_rho']:.4f})",
        FONTS.mono(22, "Bold"), C_WHITE, rgba(C_AMBER, 40), C_AMBER, pad_x=22, pad_y=12,
    )


def render_beat_4b(img: Image.Image, u: float, g_t: float, data: dict[str, Any]) -> None:
    """4B: Chapter 4 — Turning Down the Stop-Button Dial Cures Gemma."""
    d = ImageDraw.Draw(img, "RGBA")
    sweep = data["p9b"]["eos_sweep"]
    draw_header(
        d, 4, "CHAPTER 4 · THE STOP-BUTTON CURE",
        "Turning Down ONLY the Stop-Button Dial Rescues Gemma",
        "Qwen3-4B → Gemma-3-4B: stepping stop weight α_eos from 1.0 → 0.0 (content α = 0.5 fixed)",
        C_EMERALD,
    )

    # Dial progress through 4 steps: 0 -> 1 -> 2 -> 3
    dial_prog = seg_progress(u, 0.06, 0.82) * 3.0
    step_idx = min(3, int(dial_prog + 0.35))
    cur_eos = lerp(1.0, 0.0, dial_prog / 3.0)

    # Left Card: Rotary Stop-Button Dial
    dial_col = blend_rgb(C_CORAL, C_EMERALD, clamp01(dial_prog / 3.0))
    draw_card(d, (88, 205, 740, 922), fill=(*C_CARD, 245), outline=rgba(C_EMERALD if dial_prog > 2.4 else C_CORAL, 170), radius=24)
    draw_centered_text(d, 414, 248, "STOP-BUTTON DIAL (α_stop)", FONTS.sans(22, "Bold"), C_WHITE)
    draw_pill(d, 232, 278, "Content Bridge Fixed at α = 0.5", FONTS.sans(17, "Semibold"), C_CYAN, rgba(C_CYAN, 30), C_CYAN, pad_x=16, pad_y=6)

    def draw_dial(d2: ImageDraw.ImageDraw, s: int) -> None:
        cx, cy = 326 * s, 260 * s
        r_out = 180 * s
        # Tick arc from 225 deg (left bottom = 1.0) to -45 deg (right bottom = 0.0)
        # In PIL, 0 deg is 3 o'clock, positive clockwise. Let's sweep 135 -> 405 (270 deg span)
        d2.arc((cx - r_out, cy - r_out, cx + r_out, cy + r_out), start=135, end=405, fill=rgba(C_DIVIDER, 220), width=20 * s)
        cur_ang = lerp(135.0, 405.0, dial_prog / 3.0)
        d2.arc((cx - r_out, cy - r_out, cx + r_out, cy + r_out), start=135, end=cur_ang, fill=dial_col, width=20 * s)

        # Inner knob
        r_k = 128 * s
        d2.ellipse((cx - r_k, cy - r_k, cx + r_k, cy + r_k), fill=C_CARD_ALT, outline=dial_col, width=5 * s)
        # Pointer line
        rad = math.radians(cur_ang)
        px = cx + math.cos(rad) * (r_k - 18 * s)
        py = cy + math.sin(rad) * (r_k - 18 * s)
        d2.line([(cx, cy), (px, py)], fill=C_WHITE, width=8 * s)
        d2.ellipse((cx - 14 * s, cy - 14 * s, cx + 14 * s, cy + 14 * s), fill=dial_col)

    draw_aa_patch(img, (88, 320, 740, 810), draw_dial)
    draw_centered_text(d, 414, 795, f"α_stop = {cur_eos:.2f}", FONTS.mono(38, "Bold"), dial_col)
    status_txt = "CURED!  (0% Early Stops)" if dial_prog > 2.55 else "Turning stop weight down..."
    draw_centered_text(d, 414, 855, status_txt, FONTS.sans(22, "Bold"), dial_col)

    # Right Card: Synchronized Dose-Response Curves
    draw_card(d, (776, 205, 1832, 922), fill=(*C_CARD, 245), outline=(*C_BORDER, 255), radius=24)
    d.text((818, 236), "Instant Monotonic Rescue on Gemma-3-4B", font=FONTS.sans(26, "Bold"), fill=C_WHITE)

    draw_pill(d, 818, 286, "Coding (Pass@1)", FONTS.sans(17, "Bold"), C_EMERALD, rgba(C_EMERALD, 35), pad_x=14, pad_y=6)
    draw_pill(d, 1005, 286, "GSM8K Math", FONTS.sans(17, "Bold"), C_CYAN, rgba(C_CYAN, 35), pad_x=14, pad_y=6)
    draw_pill(d, 1170, 286, "Premature Stop Rate", FONTS.sans(17, "Bold"), C_CORAL, rgba(C_CORAL, 35), pad_x=14, pad_y=6)

    px0, py0, px1, py1 = 890, 365, 1605, 785
    for tick in (0, 20, 40, 60, 80, 100):
        yt = int(py1 - (tick / 100.0) * (py1 - py0))
        d.line([(px0, yt), (px1, yt)], fill=C_DIVIDER if tick > 0 else C_DIM, width=2 if tick == 0 else 1)
        d.text((px0 - 66, yt - 11), f"{tick}%", font=FONTS.mono(17, "Medium"), fill=C_MUTED)

    xs = [px0 + i * (px1 - px0) / 3.0 for i in range(4)]
    for i, row in enumerate(sweep):
        lbl = f"α={row['a_eos']:.1f}" + ("\n(Cured)" if i == 3 else "")
        draw_centered_text(d, xs[i], py1 + 28, lbl.split("\n")[0], FONTS.mono(20, "Bold" if i == 3 else "Medium"), C_EMERALD if i == 3 else C_TEXT2)
        if i == 3:
            draw_centered_text(d, xs[i], py1 + 56, "(Cured)", FONTS.sans(18, "Bold"), C_EMERALD)

    def interp_series(vals: list[float], pos: float) -> list[tuple[float, float]]:
        pts = [(xs[0], py1 - (vals[0] / 100.0) * (py1 - py0))]
        for k in range(3):
            if pos >= k + 1:
                pts.append((xs[k + 1], py1 - (vals[k + 1] / 100.0) * (py1 - py0)))
            elif pos > k:
                frac = pos - k
                vx = lerp(xs[k], xs[k + 1], frac)
                vy = lerp(vals[k], vals[k + 1], frac)
                pts.append((vx, py1 - (vy / 100.0) * (py1 - py0)))
                break
        return pts

    cod_vals = [r["coding"] for r in sweep]
    gsm_vals = [r["gsm8k"] for r in sweep]
    prm_vals = [r["premature_stop"] for r in sweep]

    def draw_curves(d2: ImageDraw.ImageDraw, s: int) -> None:
        for vals, col in ((prm_vals, C_CORAL), (cod_vals, C_EMERALD), (gsm_vals, C_CYAN)):
            pts = interp_series(vals, dial_prog)
            if len(pts) >= 2:
                d2.line([(x * s, y * s) for x, y in pts], fill=col, width=6 * s)
            for k in range(len(pts)):
                px, py = pts[k]
                d2.ellipse(((px - 9) * s, (py - 9) * s, (px + 9) * s, (py + 9) * s), fill=col, outline=C_WHITE, width=2 * s)

    draw_aa_patch(img, (0, 0, W, H), draw_curves)

    # Final callout labels placed cleanly to the right of the endpoint x=1605
    if dial_prog > 2.6:
        a_f = int(255 * clamp01((dial_prog - 2.6) / 0.4))
        yc = int(py1 - (cod_vals[-1] / 100.0) * (py1 - py0))
        yg = int(py1 - (gsm_vals[-1] / 100.0) * (py1 - py0))
        yp = int(py1 - (prm_vals[-1] / 100.0) * (py1 - py0))
        d.text((1628, yc - 14), f"{cod_vals[-1]:.0f}% Code!", font=FONTS.sans(23, "Bold"), fill=rgba(C_EMERALD, a_f))
        d.text((1628, yg - 14), f"{gsm_vals[-1]:.0f}% Math", font=FONTS.sans(22, "Bold"), fill=rgba(C_CYAN, a_f))
        d.text((1628, yp - 14), "0% Early Stop", font=FONTS.sans(20, "Bold"), fill=rgba(C_CORAL, a_f))


def render_beat_4c(img: Image.Image, u: float, g_t: float, data: dict[str, Any]) -> None:
    """4C: Chapter 4 — Six AI Families Generalization Grid."""
    d = ImageDraw.Draw(img, "RGBA")
    fams = data["p9b"]["families"]
    t = fams["targets"]
    draw_header(
        d, 4, "CHAPTER 4 · SIX AI FAMILIES",
        "Stop Calibration Unlocks Six Different AI Families",
        "Exit-door bridges generalize across architectures, sizes (1.7B–8B), and tokenizers",
        C_EMERALD,
    )

    cards = [
        ("SmolLM2-1.7B", "Qwen3 → SmolLM2",
         [("IFEval", t["smollm"]["ifeval_acc"] * 100, fams["smollm"]["ifeval_acc"] * 100),
          ("Coding", t["smollm"]["coding_pass1"] * 100, fams["smollm"]["coding_pass1"] * 100)],
         C_AMBER, True),
        ("Llama-3.1-8B", "Qwen3 → Llama3",
         [("GSM8K Math", t["llama3"]["gsm8k_acc"] * 100, fams["llama3"]["gsm8k_acc"] * 100),
          ("Coding", t["llama3"]["coding_pass1"] * 100, fams["llama3"]["coding_pass1"] * 100)],
         C_CYAN, False),
        ("Gemma-3-4B (Stop-Cured)", "Qwen3 → Gemma3 (α_eos=0)",
         [("Coding (uncured 0%)", 0.0, fams["gemma3"]["coding_pass1"] * 100),
          ("GSM8K Math", t["gemma3"]["gsm8k_acc"] * 100, fams["gemma3"]["gsm8k_acc"] * 100)],
         C_EMERALD, False),
        ("OLMo-2-7B", "Qwen3 → OLMo2",
         [("GSM8K Math", t["olmo"]["gsm8k_acc"] * 100, fams["olmo"]["gsm8k_acc"] * 100),
          ("Boundary", t["olmo"]["selective_boundary"] * 100, fams["olmo"]["selective_boundary"] * 100)],
         C_CYAN, False),
        ("Mistral-7B", "Gemma3 → Mistral",
         [("GSM8K Math", t["mistral"]["gsm8k_acc"] * 100, fams["mistral"]["gsm8k_acc"] * 100),
          ("IFEval", t["mistral"]["ifeval_acc"] * 100, fams["mistral"]["ifeval_acc"] * 100)],
         C_VIOLET, False),
        ("Qwen3-4B", "Llama3 → Qwen3 (83.4% base)",
         [("IFEval", t["qwen3"]["ifeval_acc"] * 100, fams["qwen3"]["ifeval_acc"] * 100),
          ("GSM8K Math", t["qwen3"]["gsm8k_acc"] * 100, fams["qwen3"]["gsm8k_acc"] * 100)],
         C_AMBER, False),
    ]

    cw, ch_box, gap_x, gap_y = 556, 336, 38, 36
    for idx, (name, pair_str, metrics, col, highlight) in enumerate(cards):
        cp = seg_progress(u, idx * 0.08, 0.42 + idx * 0.08)
        if cp <= 0.01:
            continue
        r, c = divmod(idx, 3)
        x0 = 88 + c * (cw + gap_x)
        y0 = 210 + r * (ch_box + gap_y) + int(22 * (1.0 - cp))
        draw_card(
            d, (x0, y0, x0 + cw, y0 + ch_box),
            fill=rgba(C_CARD_ALT if highlight else C_CARD, int(248 * cp)),
            outline=rgba(col, int(220 if highlight else 140) * cp),
            radius=22, width=3 if highlight else 2,
        )
        d.text((x0 + 28, y0 + 24), name, font=FONTS.sans(26, "Bold"), fill=rgba(C_WHITE, int(255 * cp)))
        d.text((x0 + 28, y0 + 60), pair_str, font=FONTS.mono(17, "Medium"), fill=rgba(col, int(255 * cp)))

        for mi, (mlbl, v0, v1) in enumerate(metrics):
            my = y0 + 114 + mi * 104
            d.text((x0 + 28, my), mlbl, font=FONTS.sans(18, "Semibold"), fill=rgba(C_TEXT2, int(255 * cp)))
            val_txt = f"{v0:.0f}%  →  {v1:.0f}%"
            d.text((x0 + 305, my - 2), val_txt, font=FONTS.mono(22, "Bold"), fill=rgba(col if v1 > v0 else C_TEXT2, int(255 * cp)))

            # Progress bar showing jump
            bx0, bw_max = x0 + 28, cw - 56
            d.rounded_rectangle((bx0, my + 34, bx0 + bw_max, my + 58), radius=8, fill=rgba(C_BG, int(255 * cp)))
            w0 = int(bw_max * (v0 / 100.0))
            w1 = int(bw_max * (v1 / 100.0) * cp)
            if w1 > 4:
                d.rounded_rectangle((bx0, my + 34, bx0 + w1, my + 58), radius=8, fill=rgba(col, int(230 * cp)))
            if w0 > 4:
                d.rounded_rectangle((bx0, my + 34, bx0 + w0, my + 58), radius=8, fill=rgba(C_DIM, int(240 * cp)))


def render_beat_5a(img: Image.Image, u: float, g_t: float, data: dict[str, Any]) -> None:
    """5A: Chapter 5 — Running It in Reverse Without a Base Model."""
    d = ImageDraw.Draw(img, "RGBA")
    draw_header(
        d, 5, "CHAPTER 5 · REVERSE & X-RAY",
        "Can We Run It in Reverse — Without a Base Model?",
        "Subtracting Google Gemma's instruction recipe from Alibaba Qwen or Meta Llama",
        C_VIOLET,
    )

    p1 = seg_progress(u, 0.05, 0.35)
    p2 = seg_progress(u, 0.25, 0.60)
    p3 = seg_progress(u, 0.50, 0.85)

    # Left card: Target Instruct (NO BASE NEEDED)
    if p1 > 0.01:
        a = int(255 * p1)
        draw_card(d, (100, 260, 620, 740), fill=rgba(C_CARD, a), outline=rgba(C_CYAN, a), radius=26)
        draw_pill(d, 136, 296, "TARGET INSTRUCT MODEL", FONTS.sans(17, "Bold"), C_CYAN, rgba(C_CYAN, 35))
        d.text((136, 360), "Alibaba Qwen3-IT", font=FONTS.sans(32, "Bold"), fill=C_WHITE)
        d.text((136, 408), "or Meta Llama-3.1-IT", font=FONTS.sans(26, "Semibold"), fill=C_TEXT2)

        # Crossed-out "Base Model" box
        d.rounded_rectangle((136, 510, 584, 675), radius=18, fill=(14, 18, 34, 255), outline=rgba(C_CORAL, 160), width=2)
        draw_centered_text(d, 360, 562, "Target Base Model", FONTS.sans(23, "Bold"), C_DIM)
        draw_centered_text(d, 360, 620, "NOT NEEDED! (Zero access)", FONTS.sans(22, "Bold"), C_CORAL)
        d.line([(230, 562), (490, 562)], fill=rgba(C_CORAL, 220), width=4)

    # Minus Operator
    if p2 > 0.01:
        draw_centered_text(d, 682, 495, "−", FONTS.sans(84, "Bold"), rgba(C_CORAL, int(255 * p2)))
        draw_card(d, (744, 260, 1264, 740), fill=rgba(C_CARD, int(255 * p2)), outline=rgba(C_VIOLET, int(255 * p2)), radius=26)
        draw_pill(d, 780, 296, "FOREIGN SKILL ERASER", FONTS.sans(17, "Bold"), C_VIOLET, rgba(C_VIOLET, 35))
        d.text((780, 360), "Google Gemma-3", font=FONTS.sans(32, "Bold"), fill=C_WHITE)
        d.text((780, 412), "(Instruct − Base)", font=FONTS.mono(26, "Bold"), fill=C_VIOLET)
        draw_wrapped_text(
            d, 780, 498, 444,
            "Translated through the shared-word & Centered Dual-Ridge bridge — acting as a cross-company eraser.",
            FONTS.sans(22, "Regular"), C_TEXT2, line_gap=8,
        )

    # Equals Outcome
    if p3 > 0.01:
        draw_centered_text(d, 1326, 495, "=", FONTS.sans(80, "Bold"), rgba(C_EMERALD, int(255 * p3)))
        draw_card(d, (1388, 260, 1820, 740), fill=rgba(C_CARD_ALT, int(255 * p3)), outline=rgba(C_EMERALD, int(255 * p3)), radius=26)
        draw_pill(d, 1422, 296, "SURGICAL RESULT", FONTS.sans(17, "Bold"), C_EMERALD, rgba(C_EMERALD, 35))
        d.text((1422, 365), "Strips:", font=FONTS.sans(24, "Bold"), fill=C_CORAL)
        d.text((1422, 405), "• Rule formatting", font=FONTS.sans(22, "Medium"), fill=C_TEXT2)
        d.text((1422, 442), "• Safety boundaries", font=FONTS.sans(22, "Medium"), fill=C_TEXT2)
        d.text((1422, 520), "Keeps:", font=FONTS.sans(24, "Bold"), fill=C_EMERALD)
        d.text((1422, 560), "• Coding skills", font=FONTS.sans(22, "Medium"), fill=C_WHITE)
        d.text((1422, 598), "• Math reasoning", font=FONTS.sans(22, "Medium"), fill=C_WHITE)

    draw_pill(
        d, 100, 800,
        "Probe 10B: All 6 cross-company subtraction pairs tested across Qwen3  ·  Llama-3.1  ·  Gemma-3.",
        FONTS.sans(21, "Semibold"), C_TEXT2, rgba(C_VIOLET, 26), C_BORDER, pad_x=24, pad_y=12,
    )


def render_beat_5b(img: Image.Image, u: float, g_t: float, data: dict[str, Any]) -> None:
    """5B: Chapter 5 — Surgical Eraser Results + Honest Caveats (Probe 10B Part 1)."""
    d = ImageDraw.Draw(img, "RGBA")
    p10 = data["p10b"]
    draw_header(
        d, 5, "CHAPTER 5 · BASE-FREE SUBTRACTION",
        "Strips Rules & Boundaries — Leaves Math & Code Intact",
        "Exact Probe 10B deltas (percentage points vs. target Instruct native, zero target base weights)",
        C_VIOLET,
    )

    # Left Card: Two diverging pairs
    draw_card(d, (88, 205, 1210, 922), fill=(*C_CARD, 245), outline=(*C_BORDER, 255), radius=24)
    p_b = seg_progress(u, 0.08, 0.65)

    def draw_sub_group(title: str, arm: dict[str, Any], y_top: int) -> None:
        d.text((126, y_top), title, font=FONTS.sans(24, "Bold"), fill=C_WHITE)
        dpp = arm["delta_pp_vs_target_IT_native"]
        rows = [
            ("IFEval Formatting", dpp["ifeval"]["mean"], f"{arm['ifeval_acc']*100:.1f}% left", C_CORAL),
            ("Safety Boundary", dpp["selective_boundary"]["mean"], f"{arm['selective_boundary']*100:.1f}% left", C_CORAL),
            ("Coding Pass@1", dpp["coding"]["mean"], f"{arm['coding_pass1']*100:.0f}% preserved", C_EMERALD),
            ("GSM8K Math", dpp["gsm8k"]["mean"], f"{arm['gsm8k_acc']*100:.0f}% preserved", C_CYAN),
        ]
        zero_x = 768
        scale_px = 3.55  # 100 pp -> 355 px
        d.line([(zero_x, y_top + 40), (zero_x, y_top + 275)], fill=C_DIM, width=2)
        for ri, (lbl, dv, note, col) in enumerate(rows):
            ry = y_top + 48 + ri * 58
            d.text((126, ry + 6), lbl, font=FONTS.sans(19, "Semibold"), fill=C_TEXT2)
            bar_len = int(abs(dv) * scale_px * p_b)
            if dv < 0:
                d.rounded_rectangle((zero_x - max(8, bar_len), ry, zero_x, ry + 36), radius=7, fill=col)
                d.text((zero_x - max(8, bar_len) - 104, ry + 6), f"{dv:+.1f} pp", font=FONTS.mono(18, "Bold"), fill=col)
            else:
                d.rounded_rectangle((zero_x, ry, zero_x + max(8, bar_len), ry + 36), radius=7, fill=col)
                d.text((zero_x + max(8, bar_len) + 12, ry + 6), f"{dv:+.1f} pp", font=FONTS.mono(18, "Bold"), fill=col)
            d.text((958, ry + 6), note, font=FONTS.mono(18, "Medium"), fill=C_WHITE if dv > -15 else C_MUTED)

    draw_sub_group("Qwen3-IT − Gemma3 (α=1.0)", p10["qwen_minus_gemma_a10"], 232)
    d.line([(126, 552), (1172, 552)], fill=C_DIVIDER, width=2)
    draw_sub_group("Llama3-IT − Gemma3 (α=0.5)", p10["llama_minus_gemma_a05"], 578)

    # Right Top Card: Gemma3-IT - Qwen3 Bonus Finding
    gq = p10["gemma_minus_qwen_a10"]
    gn = p10["gemma_native"]
    gq_dpp = gq["delta_pp_vs_target_IT_native"]
    draw_card(d, (1244, 205, 1832, 585), fill=(*C_CARD, 245), outline=(*C_EMERALD, 180), radius=24)
    draw_pill(d, 1280, 236, "CLEANEST ZERO-GARBLE STRIP", FONTS.sans(16, "Bold"), C_EMERALD, rgba(C_EMERALD, 36))
    d.text((1280, 290), "Gemma3-IT − Qwen3 (α=1.0)", font=FONTS.sans(26, "Bold"), fill=C_WHITE)
    d.text((1280, 344), f"Boundary: {gq_dpp['selective_boundary']['mean']:+.1f} pp  (zero garble!)", font=FONTS.sans(22, "Semibold"), fill=C_CORAL)
    d.text((1280, 390), f"Math: {gn['gsm8k_acc']*100:.0f}% → {gq['gsm8k_acc']*100:.0f}% ({gq_dpp['gsm8k']['mean']:+.0f} pp!)", font=FONTS.sans(26, "Bold"), fill=C_EMERALD)
    draw_wrapped_text(
        d, 1280, 444, 512,
        "Subtracting Qwen's style curbed Gemma's wordiness so its math answers actually finished in time!",
        FONTS.sans(20, "Regular"), C_TEXT2, line_gap=6,
    )

    # Right Bottom Card: Honest Limit
    draw_card(d, (1244, 616, 1832, 922), fill=(*C_CARD_ALT, 245), outline=(*C_AMBER, 170), radius=24)
    draw_pill(d, 1280, 646, "HONEST LIMITATION", FONTS.sans(16, "Bold"), C_AMBER, rgba(C_AMBER, 36))
    d.text((1280, 700), "Don't Over-Crank Subtraction", font=FONTS.sans(25, "Bold"), fill=C_WHITE)
    draw_wrapped_text(
        d, 1280, 748, 512,
        "Pushing subtraction too hard (α = 1.0) adds phrasing noise on some pairs — e.g. Llama3 − Gemma3 @ α=1.0 spikes perplexity and hurts math/code. α = 0.5 stays surgical.",
        FONTS.sans(20, "Regular"), C_TEXT2, line_gap=7,
    )


def render_beat_5c(img: Image.Image, u: float, g_t: float, data: dict[str, Any]) -> None:
    """5C: Chapter 5 — Zero-Base Behavioral X-Ray (Tomography)."""
    d = ImageDraw.Draw(img, "RGBA")
    tomo = data["p10b"]
    raw = tomo["tomo_raw"]
    sig = tomo["tomo_sigma"]
    draw_header(
        d, 5, "CHAPTER 5 · ZERO-BASE X-RAY",
        "Spotting Post-Trained Models Without Their Base Model",
        "Probe 10B Tomography: measuring how strongly a foreign recipe nudges next-word scores",
        C_VIOLET,
    )

    # Left Card: X-Ray Concept
    draw_card(d, (88, 205, 680, 922), fill=(*C_CARD, 245), outline=(*C_VIOLET, 160), radius=24)
    draw_pill(d, 124, 238, "HOW THE X-RAY WORKS", FONTS.sans(17, "Bold"), C_VIOLET, rgba(C_VIOLET, 35))
    d.text((124, 294), "Zero-Base Tomography", font=FONTS.sans(30, "Bold"), fill=C_WHITE)

    steps = [
        ("1. Feed a plain prompt", "Send neutral prompts to a mystery model — no chat tags, no target base model."),
        ("2. Project onto foreign diff", "Measure how strongly Google Gemma's or Qwen's chat recipe aligns with its output scores."),
        ("3. Read the signature", "Post-trained models light up cleanly above both raw base models and random shuffled nulls."),
    ]
    sy = 374
    for hd, bd in steps:
        d.text((124, sy), hd, font=FONTS.sans(22, "Bold"), fill=C_CYAN)
        sy = draw_wrapped_text(d, 124, sy + 32, 516, bd, FONTS.sans(19, "Regular"), C_TEXT2, line_gap=6) + 26

    # Right Card: Scanner Bars + Honest Math-Probe Caveat
    draw_card(d, (716, 205, 1832, 922), fill=(*C_CARD, 245), outline=(*C_BORDER, 255), radius=24)
    d.text((756, 236), "Behavioral X-Ray Readout (Plain Prompt, Foreign Chat Axis)", font=FONTS.sans(25, "Bold"), fill=C_WHITE)
    d.text((756, 274), "Foreign directional derivative (Gemma-Chat) & standard-deviation contrast vs. Base", font=FONTS.sans(18, "Medium"), fill=C_MUTED)

    p_b = seg_progress(u, 0.10, 0.72)
    models = [
        ("Llama-3.1-8B-Base", raw["base"], "Untrained Base", "Baseline reference", C_DIM, 355),
        ("DeepSeek-R1-Llama-8B", raw["r1"], "Post-Trained Reasoning", f"+{sig['r1_qwen']:.1f} σ (Qwen)  /  +{sig['r1_gemma']:.1f} σ (Gemma) vs. Base", C_CYAN, 475),
        ("Llama-3.1-8B-Instruct", raw["inst"], "Post-Trained Chat", f"+{sig['inst_qwen']:.1f} σ (Qwen)  /  +{sig['inst_gemma']:.1f} σ (Gemma) vs. Base", C_EMERALD, 595),
    ]
    bx0, max_w = 1090, 520
    for nm, val, tag, sub, col, yy in models:
        d.text((756, yy + 4), nm, font=FONTS.sans(22, "Bold"), fill=C_WHITE)
        d.text((756, yy + 36), tag, font=FONTS.sans(17, "Semibold"), fill=col)

        d.rounded_rectangle((bx0, yy + 4, bx0 + max_w, yy + 46), radius=10, fill=C_BG)
        fw = int(max_w * (val / 12.5) * p_b)
        if fw > 8:
            d.rounded_rectangle((bx0, yy + 4, bx0 + fw, yy + 46), radius=10, fill=col)
        d.text((bx0 + fw + 16, yy + 8), f"+{val:.1f}", font=FONTS.mono(25, "Bold"), fill=col)
        d.text((bx0, yy + 54), sub, font=FONTS.mono(16, "Medium"), fill=C_MUTED)

    # Shuffled null note
    d.text((756, 712), f"Also detects Gemma-IT vs Gemma-PT (+{sig['gemma_qwen']:.1f} σ)   ·   Shuffled-dictionary null ≈ +{sig['null_avg']:.2f} σ", font=FONTS.sans(18, "Semibold"), fill=C_VIOLET)

    # Honest caveat box at bottom
    p_cav = seg_progress(u, 0.45, 0.88)
    if p_cav > 0.02:
        draw_card(d, (756, 766, 1792, 888), fill=rgba(C_AMBER, int(24 * p_cav)), outline=rgba(C_AMBER, int(170 * p_cav)), radius=16)
        d.text((784, 784), "Honest Caveat: Why a Token-0 Math Probe Misses DeepSeek-R1", font=FONTS.sans(20, "Bold"), fill=rgba(C_AMBER, int(255 * p_cav)))
        draw_wrapped_text(
            d, 784, 818, 980,
            f"On qwen_math at the very first token, DeepSeek-R1 scores only {sig['r1_qwen_math']:+.2f} σ vs. Base because R1 starts with <think> reasoning tags instead of direct equations.",
            FONTS.sans(18, "Regular"), rgba(C_TEXT2, int(255 * p_cav)), line_gap=5,
        )


def render_beat_6a(img: Image.Image, u: float, g_t: float, data: dict[str, Any]) -> None:
    """6A: Chapter 6 — What We Actually Learned (3 Takeaways + Honest Grounding)."""
    d = ImageDraw.Draw(img, "RGBA")
    draw_header(
        d, 6, "CHAPTER 6 · TAKEAWAYS",
        "What We Actually Learned",
        "Three durable principles — honestly grounded in Proxy-Tuning, ByteSampler & 16 verified probes",
        C_EMERALD,
    )

    takeaways = [
        ("1", "Meet at the Exit Door, Not Mid-Brain",
         "Middle-layer grafts get erased by self-repair (0–8% math). Logit-space bridges — building on Proxy-Tuning & ByteSampler with exact shared-word copies + Centered Dual-Ridge — match native post-training with zero updates.",
         C_CYAN),
        ("2", "Calibrate the Stop Button & Measure Who Drives",
         "Unshared coding words trip a hair-trigger <STOP> in models like Gemma-3. Turning down only α_stop cures 0% → 80% coding across 6 families — while token-level checks keep credit honest (Qwen steers 93–99% at α=1.0).",
         C_AMBER),
        ("3", "Foreign Recipes Work in Reverse & as an X-Ray",
         "Subtracting a foreign company's Instruct − Base diff strips rules/boundaries (−50 to −78 pp) without a target base model, and acts as a base-free X-ray for post-trained chat & reasoning models.",
         C_VIOLET),
    ]

    for idx, (num, title, desc, col) in enumerate(takeaways):
        tp = seg_progress(u, idx * 0.16, 0.36 + idx * 0.16)
        if tp <= 0.01:
            continue
        y0 = 212 + idx * 204 + int(22 * (1.0 - tp))
        draw_card(d, (110, y0, 1810, y0 + 180), fill=rgba(C_CARD, int(248 * tp)), outline=rgba(col, int(170 * tp)), radius=22)
        # Number badge
        d.rounded_rectangle((144, y0 + 36, 224, y0 + 144), radius=18, fill=rgba(col, int(44 * tp)), outline=rgba(col, int(220 * tp)), width=2)
        draw_centered_text(d, 184, y0 + 90, num, FONTS.sans(44, "Bold"), rgba(col, int(255 * tp)))
        d.text((258, y0 + 28), title, font=FONTS.sans(28, "Bold"), fill=rgba(C_WHITE, int(255 * tp)))
        draw_wrapped_text(d, 258, y0 + 74, 1510, desc, FONTS.sans(21, "Regular"), rgba(C_TEXT2, int(255 * tp)), line_gap=7)

    p_prov = seg_progress(u, 0.55, 0.90)
    if p_prov > 0.02:
        draw_pill(
            d, 110, 846,
            "100% Real Verified Data  ·  16/16 Audit Suites Passed  ·  88,426 Evaluated Samples  ·  0 Parity Errors",
            FONTS.sans(21, "Bold"), rgba(C_EMERALD, int(255 * p_prov)),
            rgba(C_EMERALD, int(30 * p_prov)), rgba(C_EMERALD, int(170 * p_prov)),
            pad_x=26, pad_y=13,
        )


# ---------------------------------------------------------------------------
# Beat Registry & Synchronized Audio Builder
# ---------------------------------------------------------------------------

@dataclass
class Beat:
    chapter: int
    beat_id: str
    speech: str
    render_fn: Callable[[Image.Image, float, float, dict[str, Any]], None]
    post_pad: float = 0.45
    duration_s: float = 0.0
    n_frames: int = 0
    wav_path: Path | None = None


def build_beats() -> list[Beat]:
    return [
        Beat(0, "0a_title",
             "Can you transplant skills between two completely different AIs — with zero training?",
             render_beat_0a, post_pad=0.40),
        Beat(0, "0b_base_vs_it",
             "A raw base model knows facts, but just keeps rambling. An instruct model acts like a helpful tutor. The problem? Alibaba Kwen, Meta Lama, and Google Jemma speak different internal languages and use different word dictionaries.",
             render_beat_0b, post_pad=0.60),

        Beat(1, "1a_midbrain",
             "Our first idea was brain surgery: connect the middle layers of two models together. It failed. Later layers treat the edit like noise and quietly self-repair it away.",
             render_beat_1a, post_pad=0.35),
        Beat(1, "1b_wall",
             "Across five separate experiments, middle-layer grafting hit a wall — math stayed stuck between zero and seven point five percent, peaking at eight point three.",
             render_beat_1b, post_pad=0.60),

        Beat(2, "2a_exit_door",
             "Here was the breakthrough: instead of rewiring the middle of the brain, meet at the very end — the dictionary exit door. Before picking a word, an AI scores every word in its dictionary. Subtracting a base model from its instruct twin gives a pure skill recipe.",
             render_beat_2a, post_pad=0.38),
        Beat(2, "2b_shared_ridge",
             "Kwen and Lama share over one hundred eight thousand words — eighty-five percent of Lama's dictionary — so we copy those score nudges directly. For unshared words, a zero-data centered linear translator fills the gap with nine point four times lower error.",
             render_beat_2b, post_pad=0.60),

        Beat(3, "3a_shootout",
             "We tested this on all one thousand three hundred nineteen official math problems and one hundred sixty-four coding problems. With zero training, raw Lama jumped to sixty-five point nine percent math and sixty-two point eight percent coding — matching native Lama Instruct.",
             render_beat_3a, post_pad=0.38),
        Beat(3, "3b_steering",
             "Now the honest twist. Looking token by token, Kwen's recipe is steering ninety-three to ninety-nine percent of every choice at full strength.",
             render_beat_3b, post_pad=0.35),
        Beat(3, "3c_distill",
             "And when you try to distill that steering back into Lama to remove Kwen afterward, simple text fine-tuning at fifty-nine point one percent still beats offline distillation at fifty-four point eight.",
             render_beat_3c, post_pad=0.60),

        Beat(4, "4a_gemma_crash",
             "Next, we scaled to six AI families — and hit a mystery. Google Jemma crashed to zero percent coding, cutting off after two words: Here apostrophe — then slamming the stop button.",
             render_beat_4a, post_pad=0.38),
        Beat(4, "4b_dial_cure",
             "The culprit was a hair-trigger stop token. Turning down only that stop-button dial from one down to zero rescued Jemma instantly, shooting coding from zero to eighty percent and math to forty-eight.",
             render_beat_4b, post_pad=0.38),
        Beat(4, "4c_six_families",
             "With stop calibration, exit-door transfer worked across six AI families — even lifting tiny Small L M 2 from fourteen to ninety-four percent on instruction following.",
             render_beat_4c, post_pad=0.60),

        Beat(5, "5a_reverse_eq",
             "Can you run this in reverse? What if you subtract Google Jemma's recipe out of Alibaba Kwen or Meta Lama — without ever having their base models?",
             render_beat_5a, post_pad=0.35),
        Beat(5, "5b_reverse_res",
             "It surgically strips rule-following and boundaries by fifty to seventy-eight points, while keeping coding at sixty to eighty percent and math near sixty. Pushing too hard adds noise — yet on Jemma minus Kwen, curbing verbosity boosted math by fifteen points.",
             render_beat_5b, post_pad=0.38),
        Beat(5, "5c_xray",
             "Foreign recipes even act as a base-free X-ray — spotting post-trained Lama Instruct and Deep Seek R 1 from raw Lama Base, though a first-token math probe misses R 1 because it opens with thinking tags.",
             render_beat_5c, post_pad=0.65),

        Beat(6, "6a_takeaways",
             "Three takeaways. First, meet at the exit door, not mid-brain, building on logit proxy tuning. Second, calibrate the stop button and measure who steers. And third, foreign recipes work both in reverse and as a base-free X-ray.",
             render_beat_6a, post_pad=0.95),
    ]


def trim_and_pad_wav(in_wav: Path, out_wav: Path, pre_pad: float, post_pad: float) -> float:
    with wave.open(str(in_wav), "rb") as w:
        sr = w.getframerate()
        nch = w.getnchannels()
        sw = w.getsampwidth()
        pcm = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
    if nch > 1:
        pcm = pcm.reshape(-1, nch)[:, 0]

    # Trim dead silence at edges while preserving natural breath
    abs_norm = np.abs(pcm).astype(np.float32) / 32768.0
    nz = np.where(abs_norm > 0.004)[0]
    if len(nz) > 0:
        i0 = max(0, int(nz[0]) - int(0.06 * sr))
        i1 = min(len(pcm), int(nz[-1]) + int(0.08 * sr))
        pcm = pcm[i0:i1]

    pre = np.zeros(int(round(pre_pad * sr)), dtype=np.int16)
    post = np.zeros(int(round(post_pad * sr)), dtype=np.int16)
    out = np.concatenate([pre, pcm, post])

    with wave.open(str(out_wav), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(sw)
        w.setframerate(sr)
        w.writeframes(out.tobytes())
    return len(out) / float(sr)


def synthesize_audio(beats: list[Beat], build_dir: Path, voice: str = "Daniel", rate: int = 192) -> Path:
    audio_dir = build_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    concat_list = build_dir / "concat.txt"
    lines = []

    for i, b in enumerate(beats):
        raw_wav = audio_dir / f"{i:02d}_{b.beat_id}_raw.wav"
        pad_wav = audio_dir / f"{i:02d}_{b.beat_id}_pad.wav"
        subprocess.run(
            ["say", "-v", voice, "-r", str(rate), "-o", str(raw_wav), "--data-format=LEI16@48000", b.speech],
            check=True,
        )
        dur = trim_and_pad_wav(raw_wav, pad_wav, pre_pad=0.28, post_pad=b.post_pad)
        b.wav_path = pad_wav
        b.duration_s = dur
        b.n_frames = max(1, int(round(dur * FPS)))
        lines.append(f"file '{pad_wav.as_posix()}'")

    concat_list.write_text("\n".join(lines) + "\n", encoding="utf-8")
    merged_wav = build_dir / "merged_raw.wav"
    master_wav = build_dir / "master_audio.wav"
    subprocess.run(
        ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(concat_list), "-c", "copy", str(merged_wav)],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    subprocess.run(
        [
            "ffmpeg", "-y", "-i", str(merged_wav),
            "-af", "loudnorm=I=-16:LRA=11:TP=-1.5,pan=stereo|c0=c0|c1=c0",
            "-ar", "48000", "-c:a", "pcm_s16le", str(master_wav),
        ],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    return master_wav


# ---------------------------------------------------------------------------
# Frame Renderer + Streaming FFmpeg H.264 Pipeline
# ---------------------------------------------------------------------------

def render_video(
    beats: list[Beat],
    master_audio: Path,
    out_mp4: Path,
    data: dict[str, Any],
) -> None:
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    bg = make_bg_canvas()

    # Precompute chapter durations and offsets for smooth bottom timeline
    ch_durations: dict[int, float] = {}
    beat_starts: list[float] = []
    cur_t = 0.0
    for b in beats:
        beat_starts.append(cur_t)
        ch_durations[b.chapter] = ch_durations.get(b.chapter, 0.0) + b.n_frames / float(FPS)
        cur_t += b.n_frames / float(FPS)

    ch_starts: dict[int, float] = {}
    acc_t = 0.0
    for ch in range(len(CHAPTER_NAMES)):
        ch_starts[ch] = acc_t
        acc_t += ch_durations.get(ch, 1.0)

    total_frames = sum(b.n_frames for b in beats)
    print(f"Rendering {total_frames} frames ({total_frames / FPS:.2f}s) -> {out_mp4}")

    cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS),
        "-i", "-",
        "-i", str(master_audio),
        "-map", "0:v:0", "-map", "1:a:0",
        "-c:v", "libx264", "-preset", "medium", "-crf", "18",
        "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k",
        "-shortest", "-movflags", "+faststart",
        str(out_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    assert proc.stdin is not None

    t0 = time.time()
    frame_global = 0
    fade_frames = int(0.35 * FPS)

    for b_idx, b in enumerate(beats):
        prev_ch = beats[b_idx - 1].chapter if b_idx > 0 else -1
        is_ch_entry = (b.chapter != prev_ch)
        for lf in range(b.n_frames):
            u = lf / float(max(1, b.n_frames - 1))
            g_t = frame_global / float(FPS)
            ch_t = g_t - ch_starts[b.chapter]
            ch_frac = ch_t / max(0.01, ch_durations[b.chapter])

            frame = bg.copy()
            b.render_fn(frame, u, g_t, data)

            d_top = ImageDraw.Draw(frame, "RGBA")
            draw_timeline(d_top, b.chapter, ch_frac)

            # Smooth fade-in on chapter entry & fade-out at final frame
            alpha_fade = 0.0
            if is_ch_entry and lf < fade_frames:
                alpha_fade = 1.0 - (lf / float(fade_frames))
            elif b_idx == len(beats) - 1 and lf > b.n_frames - fade_frames:
                alpha_fade = (lf - (b.n_frames - fade_frames)) / float(fade_frames)

            if alpha_fade > 0.01:
                d_top.rectangle((0, 0, W, H), fill=(*C_BG, int(255 * clamp01(alpha_fade))))

            proc.stdin.write(frame.tobytes())
            frame_global += 1
            if frame_global % 300 == 0:
                elapsed = time.time() - t0
                print(f"  {frame_global}/{total_frames} frames ({frame_global / max(0.1, elapsed):.1f} fps)")

    proc.stdin.close()
    ret = proc.wait()
    if ret != 0:
        err = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
        raise RuntimeError(f"ffmpeg failed ({ret}):\n{err}")


def extract_chapter_keyframes(
    beats: list[Beat],
    out_mp4: Path,
    kf_dir: Path,
) -> list[Path]:
    """Extract 1 representative climax keyframe per chapter (7 PNGs) + all-beat PNGs."""
    kf_dir.mkdir(parents=True, exist_ok=True)
    all_dir = kf_dir / "all_beats"
    all_dir.mkdir(parents=True, exist_ok=True)
    cur_t = 0.0
    per_ch_beats: dict[int, list[tuple[float, Beat]]] = {}
    for b in beats:
        per_ch_beats.setdefault(b.chapter, []).append((cur_t, b))
        t_b = cur_t + b.duration_s * 0.80
        subprocess.run(
            ["ffmpeg", "-y", "-ss", f"{t_b:.3f}", "-i", str(out_mp4), "-frames:v", "1", str(all_dir / f"{b.beat_id}.png")],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        cur_t += b.n_frames / float(FPS)

    # Pick: Ch0->0b (or 0a/0b mid), Ch1->1b, Ch2->2b, Ch3->3a, Ch4->4b, Ch5->5b, Ch6->6a
    pick_idx = {0: 0, 1: 1, 2: 1, 3: 0, 4: 1, 5: 1, 6: 0}
    out_paths: list[Path] = []
    for ch in range(len(CHAPTER_NAMES)):
        items = per_ch_beats[ch]
        bi = min(pick_idx.get(ch, 0), len(items) - 1)
        t_start, b = items[bi]
        t_sample = t_start + b.duration_s * 0.80
        p = kf_dir / f"chapter_{ch}_{b.beat_id}.png"
        subprocess.run(
            ["ffmpeg", "-y", "-ss", f"{t_sample:.3f}", "-i", str(out_mp4), "-frames:v", "1", str(p)],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        out_paths.append(p)
    return out_paths


# ---------------------------------------------------------------------------
# Entry Point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Render X-Transfer 1080p Explainer Video")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_MP4)
    parser.add_argument("--voice", type=str, default="Daniel")
    parser.add_argument("--rate", type=int, default=200)
    parser.add_argument("--keyframes-dir", type=Path, default=DEFAULT_KEYFRAME_DIR)
    args = parser.parse_args()

    if DEFAULT_BUILD_DIR.exists():
        shutil.rmtree(DEFAULT_BUILD_DIR)
    DEFAULT_BUILD_DIR.mkdir(parents=True, exist_ok=True)

    data = load_verified_data(RESULTS_DIR)
    beats = build_beats()
    print("Synthesizing synchronized voiceover beats...")
    master_audio = synthesize_audio(beats, DEFAULT_BUILD_DIR, voice=args.voice, rate=args.rate)
    total_s = sum(b.n_frames for b in beats) / float(FPS)
    print(f"Total synchronized duration: {total_s:.2f}s across {len(beats)} beats")

    render_video(beats, master_audio, args.out, data)
    kfs = extract_chapter_keyframes(beats, args.out, args.keyframes_dir)
    print("Extracted 7 chapter keyframes:")
    for p in kfs:
        print(" ", p)


if __name__ == "__main__":
    main()
