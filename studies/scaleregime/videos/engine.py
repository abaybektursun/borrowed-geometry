"""Shared 3Blue1Brown-style Manim + Kokoro-82M narration engine for SCALEREGIME.

Voice: Kokoro-82M (`af_heart`, `speed=0.96`, `lang_code="a"`), matching the FuelOS
pitch-deck narration voice and mastering chain.
Visuals: Manim Community v0.22+ on a deep #0A0E17 canvas with signature 3B1B colors,
STIX Two math typography, Avenir Next UI typography, continuous geometric morphisms,
and unhurried beat-synchronized pacing (~90-130s per episode).
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence
from xml.sax.saxutils import escape as xml_escape

import numpy as np
from manim import (
    BLACK,
    BOLD,
    DOWN,
    LEFT,
    NORMAL,
    ORIGIN,
    RIGHT,
    UP,
    WHITE,
    Create,
    FadeIn,
    FadeOut,
    Line,
    MarkupText,
    Mobject,
    RoundedRectangle,
    Scene,
    Text,
    ThreeDScene,
    ValueTracker,
    VGroup,
    config,
)

# ---------------------------------------------------------------------------
# 3Blue1Brown Color Palette & Global Manim Defaults
# ---------------------------------------------------------------------------

BG = "#0A0E17"
DARK_CARD = "#101726"
GRID_COLOR = "#1E293B"
HAIRLINE = "#24324A"

BLUE_3B = "#58C4DD"      # 3B1B BLUE_C — native neurons, dense models
BLUE_D_3B = "#29ABCA"
YELLOW_3B = "#FFFF00"    # 3B1B YELLOW
GOLD_3B = "#F0AC5F"      # 3B1B GOLD — rotated basis Q, MoE routing
GREEN_3B = "#83C167"     # 3B1B GREEN_C — SVD, clean signal, RMSNorm sphere
RED_3B = "#FC6255"       # 3B1B RED_C — error, loss rebound, spillover
PURPLE_3B = "#B189C6"    # 3B1B PURPLE_B — Gemma 4, angular tilt
GREY_3B = "#BBBBBB"      # 3B1B GREY_B
MUTED_3B = "#8B9BB4"
DIM_3B = "#475569"

UI_FONT = "Avenir Next"
MATH_FONT = "STIX Two Text"
MONO_FONT = "Menlo"

# Exact FuelOS pitch-deck neural voice specification
KOKORO_REPO = "hexgrad/Kokoro-82M"
KOKORO_LANG = "a"
KOKORO_VOICE = "af_heart"
KOKORO_SPEED = 0.96
TTS_SR = 24_000
MASTER_SR = 48_000
TARGET_LUFS = -16.0
FILTER_VERSION = "v1_af_heart_0.96_lufs16"

# Safe stage boundaries inside Manim's 14.222 x 8.0 frame
STAGE_TOP_Y = 3.00
STAGE_BOT_Y = -3.15
SAFE_WIDTH = 12.6

VIDEOS_DIR = Path(__file__).resolve().parent
TTS_CACHE_DIR = VIDEOS_DIR / ".tts_cache"
VENV_PYTHON = VIDEOS_DIR.parent.parent.parent / ".manim_venv" / "bin" / "python"
VENV_MANIM = VIDEOS_DIR.parent.parent.parent / ".manim_venv" / "bin" / "manim"

config.background_color = BG


# ---------------------------------------------------------------------------
# Beat Specification & Kokoro-82M Audio Pipeline
# ---------------------------------------------------------------------------

@dataclass
class BeatSpec:
    id: str
    spoken: str
    subtitle: str = ""
    breath: float = 1.05


def _run(cmd: Sequence[str]) -> str:
    return subprocess.run(cmd, check=True, capture_output=True, text=True).stderr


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


def _probe_streams(path: Path) -> dict[str, float]:
    out = subprocess.check_output(
        [
            "ffprobe", "-v", "error",
            "-show_entries", "stream=codec_type,duration",
            "-of", "json",
            str(path),
        ],
        text=True,
    )
    data = json.loads(out)
    res: dict[str, float] = {}
    for st in data.get("streams", []):
        ctype = st.get("codec_type")
        if ctype and "duration" in st:
            res[ctype] = float(st["duration"])
    return res


def _trim_silence(x: np.ndarray, sr: int = TTS_SR, threshold_db: float = -45.0, pad_sec: float = 0.045) -> np.ndarray:
    win = max(1, int(0.010 * sr))
    n = len(x) // win
    if n == 0:
        return x
    rms = np.sqrt(np.mean(x[: n * win].reshape(n, win) ** 2, axis=1) + 1e-20)
    db_vals = 20.0 * np.log10(rms)
    loud = np.flatnonzero(db_vals > threshold_db)
    if loud.size == 0:
        return x
    pad = int(pad_sec * sr)
    a = max(0, int(loud[0]) * win - pad)
    b = min(len(x), (int(loud[-1]) + 1) * win + pad)
    return x[a:b]


def _measure_lufs(path: Path) -> float:
    err = _run([
        "ffmpeg", "-v", "info", "-nostats", "-i", str(path),
        "-af", "ebur128=peak=true:framelog=quiet", "-f", "null", "-",
    ])
    summary = err[err.rindex("Summary:") :]
    m = re.search(r"I:\s+(-?[\d.]+)\s+LUFS", summary)
    if not m:
        raise RuntimeError(f"Could not parse LUFS from ebur128 output for {path}")
    return float(m.group(1))


def synthesize_beats(beats: Sequence[BeatSpec], cache_dir: Path = TTS_CACHE_DIR) -> dict[str, dict]:
    """Synthesize and master all beats via Kokoro-82M (af_heart, speed=0.96) with SHA-256 caching."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    audio_map: dict[str, dict] = {}
    pending: list[tuple[BeatSpec, Path]] = []

    for b in beats:
        key = hashlib.sha256(
            f"{FILTER_VERSION}|{KOKORO_VOICE}|{KOKORO_SPEED}|{b.spoken}".encode("utf-8")
        ).hexdigest()[:20]
        wav_path = cache_dir / f"{b.id}_{key}.wav"
        if wav_path.exists() and wav_path.stat().st_size > 1000:
            audio_map[b.id] = {
                "path": str(wav_path),
                "duration": _probe_duration(wav_path),
                "subtitle": b.subtitle,
                "breath": b.breath,
            }
        else:
            pending.append((b, wav_path))

    if pending:
        import soundfile as sf
        from kokoro import KPipeline

        warnings.filterwarnings("ignore", category=UserWarning)
        warnings.filterwarnings("ignore", category=FutureWarning)
        pipe = KPipeline(lang_code=KOKORO_LANG, repo_id=KOKORO_REPO)

        with tempfile.TemporaryDirectory(prefix="kokoro_tmp_") as tmp_s:
            tmp_dir = Path(tmp_s)
            for b, final_wav in pending:
                chunks = []
                for res in pipe(b.spoken, voice=KOKORO_VOICE, speed=KOKORO_SPEED):
                    arr = res.audio.numpy() if hasattr(res.audio, "numpy") else np.asarray(res.audio)
                    chunks.append(arr.astype(np.float32))
                if not chunks:
                    raise RuntimeError(f"Kokoro returned no audio for beat {b.id}")
                raw = _trim_silence(np.concatenate(chunks), sr=TTS_SR)

                raw_wav = tmp_dir / f"{b.id}_raw.wav"
                eq_wav = tmp_dir / f"{b.id}_eq.wav"
                sf.write(raw_wav, raw, TTS_SR)

                # Gentle Kokoro broadcast chain (warmth preserved, -16 LUFS mastered, 48kHz stereo)
                _run([
                    "ffmpeg", "-y", "-v", "error",
                    "-i", str(raw_wav),
                    "-af", (
                        "highpass=f=80,"
                        "acompressor=threshold=-18dB:ratio=2.0:attack=10:release=120:makeup=1.5"
                    ),
                    "-ar", str(MASTER_SR), "-ac", "1", "-c:a", "pcm_f32le",
                    str(eq_wav),
                ])
                cur_lufs = _measure_lufs(eq_wav)
                gain_db = TARGET_LUFS - cur_lufs
                gain_lin = 10.0 ** (gain_db / 20.0)
                _run([
                    "ffmpeg", "-y", "-v", "error",
                    "-i", str(eq_wav),
                    "-af", (
                        f"volume={gain_lin:.6f},"
                        "alimiter=limit=0.8414:attack=5:release=60:level=false:latency=true"
                    ),
                    "-ar", str(MASTER_SR), "-ac", "2", "-c:a", "pcm_s16le",
                    str(final_wav),
                ])

                dur = _probe_duration(final_wav)
                words = max(1, len(b.spoken.split()))
                wpm = words / (dur / 60.0)
                print(f"[TTS] {b.id}: {dur:.2f}s ({words} words, {wpm:.0f} wpm) -> {final_wav.name}", flush=True)
                audio_map[b.id] = {
                    "path": str(final_wav),
                    "duration": dur,
                    "subtitle": b.subtitle,
                    "breath": b.breath,
                }

    return audio_map


def load_audio_manifest(beats: Sequence[BeatSpec]) -> dict[str, dict]:
    """Load pre-synthesized audio manifest from env or synthesize on demand."""
    manifest_env = os.environ.get("SCALEREGIME_AUDIO_JSON")
    if manifest_env and Path(manifest_env).exists():
        return json.loads(Path(manifest_env).read_text(encoding="utf-8"))
    return synthesize_beats(beats)


# ---------------------------------------------------------------------------
# Typography & Visual Helpers
# ---------------------------------------------------------------------------

def ui_text(
    text: str,
    size: int = 24,
    color: str = WHITE,
    weight: str = NORMAL,
    font: str = UI_FONT,
) -> Text:
    return Text(text, font=font, font_size=size, color=color, weight=weight)


def math_text(markup: str, size: int = 30, color: str = WHITE) -> MarkupText:
    """Render clean Pango math markup using STIX Two Text."""
    return MarkupText(markup, font=MATH_FONT, font_size=size, color=color)


def cspan(text: str, color: str) -> str:
    return f'<span foreground="{color}">{xml_escape(text)}</span>'


def rspan(markup: str, color: str) -> str:
    return f'<span foreground="{color}">{markup}</span>'


def fit_width(mob: Mobject, max_w: float) -> Mobject:
    if mob.width > max_w:
        mob.scale_to_fit_width(max_w)
    return mob


def fit_box(mob: Mobject, max_w: float, max_h: float) -> Mobject:
    if mob.width > max_w:
        mob.scale_to_fit_width(max_w)
    if mob.height > max_h:
        mob.scale_to_fit_height(max_h)
    return mob


def make_header(ep_tag: str, title: str) -> VGroup:
    """Subtle top-left 3B1B episode ribbon that leaves the canvas wide open."""
    pill_bg = RoundedRectangle(
        width=0.92, height=0.34, corner_radius=0.08,
        fill_color=DARK_CARD, fill_opacity=0.95,
        stroke_color=BLUE_3B, stroke_width=1.4,
    )
    pill_txt = ui_text(ep_tag, size=14, color=BLUE_3B, weight=BOLD).move_to(pill_bg)
    pill = VGroup(pill_bg, pill_txt)
    title_txt = ui_text(title, size=20, color=GREY_3B, weight=BOLD)
    row = VGroup(pill, title_txt).arrange(RIGHT, buff=0.22, aligned_edge=ORIGIN)
    row.to_corner(UP + LEFT, buff=0.32).shift(DOWN * 0.02)
    rule = Line(
        LEFT * 6.75, RIGHT * 6.75,
        stroke_color=HAIRLINE, stroke_width=1.1, stroke_opacity=0.65,
    ).move_to(UP * 3.30)
    return VGroup(row, rule)


def make_subtitle_ribbon(markup: str) -> VGroup:
    """Clean, unobtrusive 1-line bottom formula/takeaway ribbon."""
    txt = math_text(markup, size=21, color=WHITE)
    fit_width(txt, 11.8)
    pad_w = min(12.6, txt.width + 0.65)
    pad_h = max(0.46, txt.height + 0.22)
    bg = RoundedRectangle(
        width=pad_w, height=pad_h, corner_radius=0.10,
        fill_color="#0D1422", fill_opacity=0.88,
        stroke_color=HAIRLINE, stroke_width=1.0, stroke_opacity=0.85,
    )
    txt.move_to(bg)
    grp = VGroup(bg, txt)
    grp.to_edge(DOWN, buff=0.20)
    return grp


def glow_mobject(mob: Mobject, color: str | None = None, width_mult: float = 2.6, opacity: float = 0.22) -> VGroup:
    """Wrap a vector/curve with a subtle 3Blue1Brown outer bloom copy underneath."""
    glow = mob.copy()
    if color is not None:
        glow.set_stroke(color=color)
    sw = getattr(mob, "stroke_width", 3.0) or 3.0
    glow.set_stroke(width=sw * width_mult, opacity=opacity)
    glow.set_fill(opacity=0.0)
    return VGroup(glow, mob)


# ---------------------------------------------------------------------------
# Unhurried Beat-Synchronized Scene Mixin (Scene & ThreeDScene)
# ---------------------------------------------------------------------------

class ScaleregimeMixin:
    """Provides beat-synced Kokoro narration & subtle header/caption chrome."""

    ep_tag: str = "EP"
    ep_title: str = ""
    beats: list[BeatSpec] = []

    def init_scaleregime(self) -> None:
        self.audio_map = load_audio_manifest(self.beats)
        self.header = make_header(self.ep_tag, self.ep_title)
        self._active_subtitle: VGroup | None = None
        if isinstance(self, ThreeDScene):
            self.add_fixed_in_frame_mobjects(self.header)
        self.add(self.header)

    @contextlib.contextmanager
    def narrate(
        self,
        beat_id: str,
        subtitle: str | None = None,
        breath: float | None = None,
        show_subtitle: bool = True,
    ):
        """Play a narration clip over a choreography block and guarantee unhurried breathing room."""
        info = self.audio_map[beat_id]
        clip_path = info["path"]
        clip_dur = float(info["duration"])
        pad = float(info["breath"] if breath is None else breath)
        sub_txt = info["subtitle"] if subtitle is None else subtitle

        t0 = float(self.time)
        self.add_sound(clip_path)

        prev_sub = self._active_subtitle
        new_sub = None
        if show_subtitle and sub_txt:
            new_sub = make_subtitle_ribbon(sub_txt)
            if isinstance(self, ThreeDScene):
                self.add_fixed_in_frame_mobjects(new_sub)
            if prev_sub is not None:
                self.play(FadeOut(prev_sub, run_time=0.20), FadeIn(new_sub, run_time=0.30))
            else:
                self.play(FadeIn(new_sub, run_time=0.30))
            self._active_subtitle = new_sub
        elif prev_sub is not None:
            self.play(FadeOut(prev_sub, run_time=0.25))
            self._active_subtitle = None

        try:
            yield
        finally:
            used = float(self.time) - t0
            target = clip_dur + pad
            if used < target - 0.02:
                self.wait(target - used)
            else:
                self.wait(0.35)

    def clear_stage(self, *keep: Mobject, run_time: float = 0.65) -> None:
        """Fade out everything on stage except the header (and optionally specified mobjects)."""
        keep_set = {self.header, *keep}
        trackers = [m for m in self.mobjects if isinstance(m, ValueTracker) and m not in keep_set]
        if trackers:
            self.remove(*trackers)
        to_fade = [m for m in self.mobjects if m not in keep_set and not isinstance(m, ValueTracker)]
        if to_fade:
            self.play(*[FadeOut(m) for m in to_fade], run_time=run_time)
        self._active_subtitle = None


class ScaleregimeScene(ScaleregimeMixin, Scene):
    def setup(self) -> None:
        self.init_scaleregime()


class Scaleregime3DScene(ScaleregimeMixin, ThreeDScene):
    def setup(self) -> None:
        self.init_scaleregime()


# ---------------------------------------------------------------------------
# High-Quality Render, Audio-Pad Post-Pass, and 6-Frame QA Contact Sheet
# ---------------------------------------------------------------------------

def render_manim_episode(
    script_path: Path,
    scene_name: str,
    beats: Sequence[BeatSpec],
    out_mp4: Path,
    contact_png: Path,
    fps: int = 60,
    width: int = 1920,
    height: int = 1080,
) -> dict:
    """Synthesize Kokoro beats, render Manim scene at 1080p, pad audio exact, and build 3x2 QA sheet."""
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    audio_map = synthesize_beats(beats)

    tmp_dir = Path(tempfile.mkdtemp(prefix=f"manim_{scene_name}_"))
    try:
        manifest_path = tmp_dir / "audio_manifest.json"
        manifest_path.write_text(json.dumps(audio_map, indent=2), encoding="utf-8")

        media_dir = tmp_dir / "media"
        raw_out_name = f"{scene_name}_raw.mp4"
        env = os.environ.copy()
        env["SCALEREGIME_AUDIO_JSON"] = str(manifest_path)

        cmd = [
            str(VENV_MANIM),
            "render",
            str(script_path),
            scene_name,
            "-r", f"{width},{height}",
            "--fps", str(fps),
            "--media_dir", str(media_dir),
            "-o", raw_out_name,
            "--disable_caching",
        ]
        print(f"[MANIM] Rendering {scene_name} at {width}x{height}@{fps}fps...", flush=True)
        subprocess.run(cmd, check=True, env=env)

        candidates = list(media_dir.rglob(raw_out_name))
        if not candidates:
            raise RuntimeError(f"Manim output {raw_out_name} not found under {media_dir}")
        raw_mp4 = candidates[0]

        streams = _probe_streams(raw_mp4)
        v_dur = streams["video"]
        # Pad audio with silence so audio_duration == video_duration (clean concat!)
        subprocess.run(
            [
                "ffmpeg", "-y", "-v", "error",
                "-i", str(raw_mp4),
                "-c:v", "copy",
                "-af", f"apad=whole_dur={v_dur:.6f}",
                "-c:a", "aac", "-b:a", "192k", "-ar", str(MASTER_SR), "-ac", "2",
                "-t", f"{v_dur:.6f}",
                "-movflags", "+faststart",
                str(out_mp4),
            ],
            check=True,
        )

        # Build 6-frame QA contact sheet (3x2 grid of 640x360)
        from PIL import Image

        fracs = (0.07, 0.24, 0.42, 0.60, 0.78, 0.92)
        tiles = []
        for idx, frac in enumerate(fracs):
            ts = max(0.2, min(v_dur - 0.2, v_dur * frac))
            tile_png = tmp_dir / f"tile_{idx}.png"
            subprocess.run(
                [
                    "ffmpeg", "-y", "-v", "error",
                    "-ss", f"{ts:.3f}",
                    "-i", str(out_mp4),
                    "-frames:v", "1",
                    "-vf", "scale=640:360",
                    str(tile_png),
                ],
                check=True,
            )
            tiles.append(Image.open(tile_png).convert("RGB"))

        sheet = Image.new("RGB", (3 * 640, 2 * 360), (10, 14, 23))
        for idx, im in enumerate(tiles):
            r, c = divmod(idx, 3)
            sheet.paste(im, (c * 640, r * 360))
        contact_png.parent.mkdir(parents=True, exist_ok=True)
        sheet.save(contact_png)

        final_streams = _probe_streams(out_mp4)
        return {
            "mp4": str(out_mp4),
            "duration_sec": round(final_streams["video"], 2),
            "audio_sec": round(final_streams.get("audio", 0.0), 2),
            "size_mb": round(out_mp4.stat().st_size / (1024 * 1024), 2),
            "contact_sheet": str(contact_png),
        }
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
