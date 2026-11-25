"""Shared 1080p motion-graphics & beat-synced narration engine for SCALEREGIME explainer videos.

Visual design:
  - 1920x1080 @ 30fps, H.264 (CRF 18, yuv420p) + AAC 192k narration via ffmpeg.
  - Deep midnight canvas (#080C14) with subtle structural grid, glowing vector accents,
    smooth quintic easing, clean typography, chapter progress hairline, and bottom caption bar.
  - Narration clips are synthesized first via macOS `say` (Daniel en_GB by default), measured
    exactly with `ffprobe`, and concatenated into a single beat-aligned audio track so every
    visual animation cue matches the spoken explanation to the exact frame.
"""

from __future__ import annotations

import math
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np

# ---------------------------------------------------------------------------
# Color Palette & Typography
# ---------------------------------------------------------------------------

BG = "#080C14"
BG_PANEL = "#0E1523"
BG_CARD = "#131C2E"
GRID = "#1A253A"
BORDER = "#24324A"

TEXT = "#F1F5F9"
MUTED = "#94A3B8"
DIM = "#64748B"

CYAN = "#38BDF8"      # Native neurons / dense models
AMBER = "#F59E0B"     # Rotated basis / MoE routing
ROSE = "#FB7185"      # Loss / distortion / spillover
MINT = "#34D399"      # SVD / clean signal / RMSNorm sphere
VIOLET = "#A78BFA"    # Gemma 4 / parallel branches / post-FFN norm
WHITE = "#FFFFFF"

WIDTH = 1920
HEIGHT = 1080
DPI = 120             # 16 x 9 inches at 120 DPI = exact 1920x1080
FPS = 30
POLLY_PROFILE = "fuelos"
POLLY_REGION = "us-east-1"
POLLY_ENGINE = "generative"
POLLY_VOICE = "Matthew"


# ---------------------------------------------------------------------------
# Smooth Easing & Geometry Helpers
# ---------------------------------------------------------------------------

def clamp01(x: float) -> float:
    return 0.0 if x <= 0.0 else (1.0 if x >= 1.0 else float(x))


def ease(t: float) -> float:
    """Quintic smootherstep easing in [0, 1]."""
    t = clamp01(t)
    return t * t * t * (t * (6.0 * t - 15.0) + 10.0)


def ease_out(t: float) -> float:
    t = clamp01(t)
    return 1.0 - (1.0 - t) ** 3


def subprogress(t: float, t0: float, t1: float) -> float:
    if t1 <= t0:
        return 1.0 if t >= t1 else 0.0
    return ease((t - t0) / (t1 - t0))


def lerp(a: float, b: float, u: float) -> float:
    return a + (b - a) * u


def draw_glow_line(ax, x, y, color: str, lw: float = 2.6, alpha: float = 1.0, zorder: int = 5, **kw):
    """Draw a crisp line with subtle 3Blue1Brown-style outer bloom."""
    for mult, a_mult in ((4.0, 0.08), (2.2, 0.18)):
        ax.plot(x, y, color=color, lw=lw * mult, alpha=alpha * a_mult,
                solid_capstyle="round", zorder=zorder - 1, **kw)
    ax.plot(x, y, color=color, lw=lw, alpha=alpha, solid_capstyle="round", zorder=zorder, **kw)


def draw_glow_arrow(ax, x0: float, y0: float, x1: float, y1: float, color: str,
                    lw: float = 2.8, head_scale: float = 16.0, alpha: float = 1.0, zorder: int = 6):
    """Draw an anti-aliased glowing vector arrow."""
    if alpha <= 0.01:
        return
    if math.hypot(x1 - x0, y1 - y0) < 1e-4:
        return
    ax.annotate(
        "",
        xy=(x1, y1),
        xytext=(x0, y0),
        arrowprops=dict(
            arrowstyle=f"-|>,head_length={0.75 * head_scale / 16.0},head_width={0.42 * head_scale / 16.0}",
            color=color,
            lw=lw * 3.0,
            alpha=alpha * 0.14,
            shrinkA=0,
            shrinkB=0,
        ),
        zorder=zorder - 1,
    )
    ax.annotate(
        "",
        xy=(x1, y1),
        xytext=(x0, y0),
        arrowprops=dict(
            arrowstyle=f"-|>,head_length={0.75 * head_scale / 16.0},head_width={0.42 * head_scale / 16.0}",
            color=color,
            lw=lw,
            alpha=alpha,
            shrinkA=0,
            shrinkB=0,
        ),
        zorder=zorder,
    )


def draw_card(ax, x: float, y: float, w: float, h: float, fc: str = BG_CARD,
              ec: str = BORDER, lw: float = 1.3, alpha: float = 0.94, radius: float = 0.016, zorder: int = 2):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.0,rounding_size={radius}",
        facecolor=fc, edgecolor=ec, linewidth=lw, alpha=alpha,
        transform=ax.transAxes, zorder=zorder,
    )
    ax.add_patch(patch)
    return patch


# ---------------------------------------------------------------------------
# Scene & Beat-Synced Narration Pipeline
# ---------------------------------------------------------------------------

@dataclass
class Scene:
    """One narrated visual beat inside an episode."""
    name: str
    narration: str
    caption: str
    render_fn: Callable[[plt.Figure, float, float], None]  # (fig, u in [0,1], global_progress)
    pad_after: float = 0.65
    min_duration: float = 3.5


def _probe_duration(path: Path) -> float:
    out = subprocess.check_output(
        [
            "ffprobe", "-v", "error",
            "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1",
            str(path),
        ],
        text=True,
    ).strip()
    return float(out)


def synthesize_audio_track(
    scenes: Sequence[Scene],
    tmp_dir: Path,
    voice: str = POLLY_VOICE,
    engine: str = POLLY_ENGINE,
    aws_profile: str = POLLY_PROFILE,
    aws_region: str = POLLY_REGION,
) -> tuple[Path, list[float]]:
    """Synthesize per-scene narration via AWS Polly Generative (24kHz), pad cleanly, and stitch into one WAV."""
    wav_parts: list[Path] = []
    durations: list[float] = []

    for idx, sc in enumerate(scenes):
        mp3_path = tmp_dir / f"s{idx:02d}.mp3"
        wav_path = tmp_dir / f"s{idx:02d}.wav"
        if sc.narration.strip():
            subprocess.run(
                [
                    "aws",
                    "--profile", aws_profile,
                    "--region", aws_region,
                    "polly", "synthesize-speech",
                    "--engine", engine,
                    "--voice-id", voice,
                    "--output-format", "mp3",
                    "--sample-rate", "24000",
                    "--text", sc.narration,
                    str(mp3_path),
                ],
                check=True,
                stdout=subprocess.DEVNULL,
            )
            speech_dur = _probe_duration(mp3_path)
            total_dur = max(sc.min_duration, speech_dur + sc.pad_after)
            # Clean broadcast mastering: gentle highpass, soft 2:1 vocal compression, exact pad
            subprocess.run(
                [
                    "ffmpeg", "-y", "-v", "error",
                    "-i", str(mp3_path),
                    "-af", (
                        "aresample=48000,"
                        "highpass=f=65,"
                        "acompressor=threshold=-18dB:ratio=2:attack=10:release=120:makeup=2,"
                        "alimiter=limit=-1.5dB,"
                        f"apad=whole_dur={total_dur:.3f}"
                    ),
                    "-ac", "2", "-ar", "48000", "-t", f"{total_dur:.3f}",
                    str(wav_path),
                ],
                check=True,
            )
        else:
            total_dur = max(sc.min_duration, sc.pad_after)
            subprocess.run(
                [
                    "ffmpeg", "-y", "-v", "error",
                    "-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo",
                    "-t", f"{total_dur:.3f}",
                    str(wav_path),
                ],
                check=True,
            )
        wav_parts.append(wav_path)
        durations.append(total_dur)

    concat_list = tmp_dir / "concat.txt"
    concat_list.write_text(
        "\n".join(f"file '{p.as_posix()}'" for p in wav_parts) + "\n",
        encoding="utf-8",
    )
    full_wav = tmp_dir / "full_audio.wav"
    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error",
            "-f", "concat", "-safe", "0", "-i", str(concat_list),
            "-c", "copy", str(full_wav),
        ],
        check=True,
    )
    return full_wav, durations


def setup_frame(
    fig: plt.Figure,
    ep_tag: str,
    ep_title: str,
    caption: str,
    global_u: float,
    scene_label: str = "",
) -> plt.Axes:
    """Clear figure and paint the persistent studio chrome (header, caption bar, progress hairline)."""
    fig.clear()
    fig.patch.set_facecolor(BG)

    # Full-bleed chrome overlay axes
    chrome = fig.add_axes([0.0, 0.0, 1.0, 1.0], facecolor="none")
    chrome.set_xlim(0, 1)
    chrome.set_ylim(0, 1)
    chrome.axis("off")

    # Top header bar
    chrome.text(0.035, 0.952, ep_tag, color=CYAN, fontsize=11.5, fontweight="bold",
                family="sans-serif", va="center", ha="left")
    chrome.text(0.145, 0.952, ep_title, color=TEXT, fontsize=13.0, fontweight="bold",
                family="sans-serif", va="center", ha="left")
    if scene_label:
        chrome.text(0.965, 0.952, scene_label, color=MUTED, fontsize=10.5,
                    family="sans-serif", va="center", ha="right")
    chrome.plot([0.035, 0.965], [0.922, 0.922], color=BORDER, lw=1.0, alpha=0.85)

    # Bottom caption pill
    if caption:
        draw_card(chrome, 0.055, 0.028, 0.890, 0.068, fc="#0D1422", ec="#1E2D45", lw=1.1, alpha=0.95, radius=0.012, zorder=10)
        chrome.text(0.50, 0.062, caption, color=TEXT, fontsize=12.8,
                    family="sans-serif", va="center", ha="center", zorder=11)

    # Bottom progress hairline
    chrome.plot([0.0, 1.0], [0.005, 0.005], color="#141D2E", lw=4.0, solid_capstyle="butt", zorder=12)
    chrome.plot([0.0, clamp01(global_u)], [0.005, 0.005], color=CYAN, lw=4.0, solid_capstyle="butt", zorder=13)
    return chrome


def render_episode(
    out_mp4: Path,
    ep_tag: str,
    ep_title: str,
    scenes: Sequence[Scene],
    contact_sheet_png: Path | None = None,
) -> dict:
    """Synthesize narration, render all frames to ffmpeg H.264/AAC, and optionally save a 6-frame contact sheet."""
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica Neue", "Arial", "DejaVu Sans"],
        "mathtext.fontset": "dejavusans",
        "axes.edgecolor": BORDER,
        "axes.facecolor": BG_PANEL,
        "text.color": TEXT,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
    })

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path(tempfile.mkdtemp(prefix="sr_vid_"))
    try:
        full_wav, durations = synthesize_audio_track(scenes, tmp_dir)
        total_dur = sum(durations)
        frame_counts = [max(1, int(round(d * FPS))) for d in durations]
        total_frames = sum(frame_counts)

        # Pick 6 representative frames across the episode for visual QA contact sheet
        sample_indices = set(
            int(round(total_frames * frac))
            for frac in (0.06, 0.24, 0.42, 0.60, 0.78, 0.93)
        )
        captured: list[np.ndarray] = []

        fig = plt.figure(figsize=(WIDTH / DPI, HEIGHT / DPI), dpi=DPI, facecolor=BG)

        ffmpeg_cmd = [
            "ffmpeg", "-y", "-v", "error",
            "-f", "rawvideo",
            "-vcodec", "rawvideo",
            "-pix_fmt", "rgb24",
            "-s", f"{WIDTH}x{HEIGHT}",
            "-r", str(FPS),
            "-i", "-",
            "-i", str(full_wav),
            "-c:v", "libx264",
            "-crf", "18",
            "-preset", "fast",
            "-pix_fmt", "yuv420p",
            "-c:a", "aac",
            "-b:a", "192k",
            "-shortest",
            "-movflags", "+faststart",
            str(out_mp4),
        ]
        proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE)
        assert proc.stdin is not None

        global_idx = 0
        for sc_idx, (sc, n_frames) in enumerate(zip(scenes, frame_counts)):
            for f_i in range(n_frames):
                u = f_i / float(max(1, n_frames - 1))
                gu = global_idx / float(max(1, total_frames - 1))
                setup_frame(
                    fig,
                    ep_tag=ep_tag,
                    ep_title=ep_title,
                    caption=sc.caption,
                    global_u=gu,
                    scene_label=f"{sc_idx + 1}/{len(scenes)} · {sc.name}",
                )
                sc.render_fn(fig, u, gu)
                fig.canvas.draw()
                buf = np.asarray(fig.canvas.buffer_rgba(), dtype=np.uint8)[:, :, :3]
                if buf.shape[0] != HEIGHT or buf.shape[1] != WIDTH:
                    raise RuntimeError(f"Frame shape mismatch: {buf.shape} vs {(HEIGHT, WIDTH)}")
                proc.stdin.write(buf.tobytes())
                if global_idx in sample_indices:
                    captured.append(buf.copy())
                global_idx += 1

        proc.stdin.close()
        rc = proc.wait()
        plt.close(fig)
        if rc != 0:
            raise RuntimeError(f"ffmpeg exited with code {rc} for {out_mp4}")

        if contact_sheet_png is not None and captured:
            from PIL import Image
            cols, rows = 3, 2
            tw, th = 640, 360
            sheet = Image.new("RGB", (cols * tw, rows * th), (8, 12, 20))
            for idx_img, arr in enumerate(captured[: cols * rows]):
                im = Image.fromarray(arr).resize((tw, th), Image.Resampling.LANCZOS)
                r, c = divmod(idx_img, cols)
                sheet.paste(im, (c * tw, r * th))
            contact_sheet_png.parent.mkdir(parents=True, exist_ok=True)
            sheet.save(contact_sheet_png)

        return {
            "mp4": str(out_mp4),
            "duration_sec": round(total_dur, 2),
            "total_frames": total_frames,
            "n_scenes": len(scenes),
            "size_mb": round(out_mp4.stat().st_size / (1024 * 1024), 2),
            "contact_sheet": str(contact_sheet_png) if contact_sheet_png else None,
        }
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
