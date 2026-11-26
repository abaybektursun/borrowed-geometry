"""Shared 3Blue1Brown-style Manim + Gemini 3.8 Flash TTS narration engine for SCALEREGIME.

Voice: Google Gemini 3.8 Flash TTS (`gemini-3.8-flash-tts` via Vertex AI `project=fuelos`,
`location=global`, voice `Sulafat` by default, directorial style via `speechMetadata.style`,
mastered to `-16.0 LUFS` at 48 kHz stereo).
Visuals: Manim Community v0.22+ on a deep #0A0E17 canvas with signature 3B1B colors,
STIX Two math typography, Avenir Next UI typography, continuous geometric morphisms,
pause-and-ponder pedagogy, and unhurried beat-synchronized pacing.
"""

from __future__ import annotations

import base64
import contextlib
import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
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

# Latest Gemini 3.8 Flash TTS (Vertex AI global endpoint) specification
GEMINI_TTS_PROJECT = os.environ.get("SCALEREGIME_GCP_PROJECT", "fuelos")
GEMINI_TTS_LOCATION = os.environ.get("SCALEREGIME_GCP_LOCATION", "global")
GEMINI_TTS_MODEL = os.environ.get("SCALEREGIME_TTS_MODEL", "gemini-3.8-flash-tts")
GEMINI_TTS_VOICE = os.environ.get("SCALEREGIME_TTS_VOICE", "Sulafat")
GEMINI_TTS_STYLE = os.environ.get(
    "SCALEREGIME_TTS_STYLE",
    (
        "Warm, intelligent, calm science documentary narrator in the style of 3Blue1Brown. "
        "Natural conversational cadence, steady moderate pace, clear enunciation, "
        "subtle thoughtful pauses between ideas."
    ),
)
TTS_SR = 24_000
MASTER_SR = 48_000
TARGET_LUFS = -16.0
FILTER_VERSION = "v2_gemini38_flash_tts_lufs16"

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


def _gcloud_access_token() -> str:
    env_tok = os.environ.get("SCALEREGIME_GCP_TOKEN")
    if env_tok:
        return env_tok.strip()
    return subprocess.check_output(["gcloud", "auth", "print-access-token"], text=True).strip()


def _call_gemini_tts(text: str, token: str, voice: str = GEMINI_TTS_VOICE, style: str = GEMINI_TTS_STYLE) -> bytes:
    """Call Vertex AI Gemini 3.8 Flash TTS and return raw 24 kHz WAV bytes."""
    host = (
        "aiplatform.googleapis.com"
        if GEMINI_TTS_LOCATION == "global"
        else f"{GEMINI_TTS_LOCATION}-aiplatform.googleapis.com"
    )
    url = (
        f"https://{host}/v1/projects/{GEMINI_TTS_PROJECT}/locations/{GEMINI_TTS_LOCATION}"
        f"/publishers/google/models/{GEMINI_TTS_MODEL}:generateContent"
    )
    body = {
        "contents": [
            {
                "role": "user",
                "parts": [
                    {
                        "text": text,
                        "speechMetadata": {"style": style},
                    }
                ],
            }
        ],
        "generationConfig": {
            "responseModalities": ["AUDIO"],
            "speechConfig": {
                "voiceConfig": {
                    "prebuiltVoiceConfig": {"voiceName": voice}
                }
            },
        },
    }
    payload = json.dumps(body).encode("utf-8")
    headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
        "x-goog-user-project": GEMINI_TTS_PROJECT,
    }
    last_err: Exception | None = None
    for attempt in range(5):
        req = urllib.request.Request(url, data=payload, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=90) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            parts = data["candidates"][0]["content"]["parts"]
            for part in parts:
                inline = part.get("inlineData")
                if inline and inline.get("data"):
                    return base64.b64decode(inline["data"])
            raise RuntimeError(f"Gemini TTS response contained no inlineData audio: {data.keys()}")
        except urllib.error.HTTPError as e:
            err_body = e.read().decode("utf-8", "ignore")[:300]
            last_err = RuntimeError(f"Gemini TTS HTTP {e.code}: {err_body}")
            if e.code in (429, 500, 502, 503, 504) and attempt < 4:
                time.sleep(2.0 * (attempt + 1))
                continue
            raise last_err from e
        except Exception as e:
            last_err = e
            if attempt < 4:
                time.sleep(2.0 * (attempt + 1))
                continue
            raise
    assert last_err is not None
    raise last_err


def synthesize_beats(beats: Sequence[BeatSpec], cache_dir: Path = TTS_CACHE_DIR) -> dict[str, dict]:
    """Synthesize and master all beats via Gemini 3.8 Flash TTS with SHA-256 caching."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    audio_map: dict[str, dict] = {}
    pending: list[tuple[BeatSpec, Path]] = []

    for b in beats:
        key = hashlib.sha256(
            f"{FILTER_VERSION}|{GEMINI_TTS_MODEL}|{GEMINI_TTS_VOICE}|{GEMINI_TTS_STYLE}|{b.spoken}".encode("utf-8")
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

        warnings.filterwarnings("ignore", category=UserWarning)
        warnings.filterwarnings("ignore", category=FutureWarning)
        token = _gcloud_access_token()

        with tempfile.TemporaryDirectory(prefix="gemini_tts_tmp_") as tmp_s:
            tmp_dir = Path(tmp_s)
            for b, final_wav in pending:
                wav_bytes = _call_gemini_tts(b.spoken, token=token)
                api_wav = tmp_dir / f"{b.id}_api.wav"
                api_wav.write_bytes(wav_bytes)

                samples, sr = sf.read(api_wav, dtype="float32")
                if samples.ndim > 1:
                    samples = samples.mean(axis=1)
                trimmed = _trim_silence(samples, sr=int(sr), threshold_db=-48.0, pad_sec=0.055)

                raw_wav = tmp_dir / f"{b.id}_raw.wav"
                eq_wav = tmp_dir / f"{b.id}_eq.wav"
                sf.write(raw_wav, trimmed, int(sr))

                # Transparent studio mastering chain (-16 LUFS, 48kHz stereo)
                _run([
                    "ffmpeg", "-y", "-v", "error",
                    "-i", str(raw_wav),
                    "-af", (
                        "highpass=f=70,"
                        "acompressor=threshold=-20dB:ratio=1.6:attack=12:release=140:makeup=1.0"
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
                print(
                    f"[GEMINI-TTS:{GEMINI_TTS_VOICE}] {b.id}: {dur:.2f}s ({words} words, {wpm:.0f} wpm) -> {final_wav.name}",
                    flush=True,
                )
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


def make_progress_bar(
    width: float = 5.4,
    height: float = 0.34,
    fill_frac: float = 0.12,
    fill_color: str = GREEN_3B,
    bg_color: str = DARK_CARD,
    stroke_color: str = HAIRLINE,
) -> VGroup:
    """Build a self-contained progress/meter bar whose fill can never detach from its frame."""
    bg = RoundedRectangle(
        width=width,
        height=height,
        corner_radius=min(0.09, height * 0.28),
        fill_color=bg_color,
        fill_opacity=0.92,
        stroke_color=stroke_color,
        stroke_width=1.2,
    )
    pad = max(0.05, height * 0.16)
    inner_max = max(0.08, width - 2 * pad)
    fill_w = max(0.10, min(inner_max, inner_max * float(fill_frac)))
    fill_h = max(0.08, height - 2 * pad)
    fill = RoundedRectangle(
        width=fill_w,
        height=fill_h,
        corner_radius=min(0.06, fill_h * 0.25),
        fill_color=fill_color,
        fill_opacity=0.95,
        stroke_width=0,
    )
    fill.move_to([bg.get_left()[0] + pad + fill_w / 2.0, bg.get_center()[1], 0.0])
    return VGroup(bg, fill)


def make_ponder_badge(prompt: str = "Pause & predict before we reveal") -> VGroup:
    """Subtle 3Blue1Brown-style thinking prompt pill shown during pedagogical pauses."""
    icon = ui_text("?", size=18, color="#0A0E17", weight=BOLD)
    dot_bg = RoundedRectangle(
        width=0.34, height=0.34, corner_radius=0.17,
        fill_color=GOLD_3B, fill_opacity=0.98, stroke_width=0,
    )
    icon.move_to(dot_bg)
    txt = ui_text(prompt, size=18, color=GOLD_3B, weight=BOLD)
    row = VGroup(VGroup(dot_bg, icon), txt).arrange(RIGHT, buff=0.18, aligned_edge=ORIGIN)
    pad_w = min(10.8, row.width + 0.56)
    pad_h = max(0.50, row.height + 0.24)
    card = RoundedRectangle(
        width=pad_w, height=pad_h, corner_radius=0.14,
        fill_color="#17141F", fill_opacity=0.94,
        stroke_color=GOLD_3B, stroke_width=1.6, stroke_opacity=0.90,
    )
    row.move_to(card)
    grp = VGroup(card, row)
    grp.to_corner(UP + RIGHT, buff=0.30).shift(DOWN * 0.58)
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
    """Provides beat-synced Kokoro narration, pause-and-ponder pedagogy, & subtle header/caption chrome."""

    ep_tag: str = "EP"
    ep_title: str = ""
    beats: list[BeatSpec] = []

    def init_scaleregime(self) -> None:
        self.audio_map = load_audio_manifest(self.beats)
        self.header = make_header(self.ep_tag, self.ep_title)
        self._active_subtitle: VGroup | None = None
        self._beat_timeline: list[dict] = []
        if isinstance(self, ThreeDScene):
            self.add_fixed_in_frame_mobjects(self.header)
        self.add(self.header)

    def _save_timeline(self) -> None:
        tl_env = os.environ.get("SCALEREGIME_TIMELINE_JSON")
        if tl_env:
            Path(tl_env).write_text(json.dumps(self._beat_timeline, indent=2), encoding="utf-8")

    def ponder(
        self,
        prompt: str = "Pause & predict before we reveal",
        hold: float = 2.6,
        highlight: Mobject | Sequence[Mobject] | None = None,
    ) -> None:
        """Hold quietly on a 3Blue1Brown pause-and-ponder badge so the viewer thinks first."""
        from manim import Indicate

        badge = make_ponder_badge(prompt)
        if isinstance(self, ThreeDScene):
            self.add_fixed_in_frame_mobjects(badge)
        self.play(FadeIn(badge, shift=DOWN * 0.12), run_time=0.45)
        if highlight is not None:
            targets = [highlight] if isinstance(highlight, Mobject) else list(highlight)
            self.play(*[Indicate(m, color=GOLD_3B, scale_factor=1.04) for m in targets], run_time=1.05)
            rem = max(0.35, hold - 1.05)
            self.wait(rem)
        else:
            self.wait(max(0.5, hold))
        self.play(FadeOut(badge, shift=UP * 0.08), run_time=0.40)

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
            t1 = float(self.time)
            self._beat_timeline.append({"id": beat_id, "t0": round(t0, 3), "t1": round(t1, 3)})
            self._save_timeline()

    def clear_stage(self, *keep: Mobject, run_time: float = 0.60) -> None:
        """Fade out everything on stage except the header (and optionally specified continuity anchors)."""
        keep_set = {self.header, *keep}
        # Collect all descendants of kept mobjects so nested parts aren't accidentally removed
        trackers = [m for m in self.mobjects if isinstance(m, ValueTracker) and m not in keep_set]
        if trackers:
            self.remove(*trackers)
        to_fade = [m for m in self.mobjects if m not in keep_set and not isinstance(m, ValueTracker)]
        if to_fade:
            self.play(*[FadeOut(m) for m in to_fade], run_time=run_time)
        if self._active_subtitle not in keep_set:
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
        timeline_path = tmp_dir / "beat_timeline.json"

        media_dir = tmp_dir / "media"
        raw_out_name = f"{scene_name}_raw.mp4"
        env = os.environ.copy()
        env["SCALEREGIME_AUDIO_JSON"] = str(manifest_path)
        env["SCALEREGIME_TIMELINE_JSON"] = str(timeline_path)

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

        # Build dense per-beat QA contact sheet (2 frames per beat: ~50% build & ~90% resting state)
        from PIL import Image, ImageDraw

        sample_specs: list[tuple[str, float]] = []
        if timeline_path.exists():
            tl = json.loads(timeline_path.read_text(encoding="utf-8"))
            for item in tl:
                bid = item["id"]
                t0, t1 = float(item["t0"]), float(item["t1"])
                span = max(0.4, t1 - t0)
                sample_specs.append((f"{bid} [mid]", max(0.2, min(v_dur - 0.2, t0 + 0.50 * span))))
                sample_specs.append((f"{bid} [end]", max(0.2, min(v_dur - 0.2, t0 + 0.90 * span))))
        if not sample_specs:
            for frac in (0.07, 0.24, 0.42, 0.60, 0.78, 0.92):
                sample_specs.append((f"{int(frac * 100)}%", max(0.2, min(v_dur - 0.2, v_dur * frac))))

        tiles = []
        for idx, (tag, ts) in enumerate(sample_specs):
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
            im = Image.open(tile_png).convert("RGB")
            draw = ImageDraw.Draw(im)
            label = f"{tag} ({ts:.1f}s)"
            draw.rectangle([420, 4, 636, 22], fill=(10, 14, 23))
            draw.text((426, 6), label, fill=(240, 172, 95))
            tiles.append(im)

        cols = 3
        rows = (len(tiles) + cols - 1) // cols
        sheet = Image.new("RGB", (cols * 640, rows * 360), (10, 14, 23))
        for idx, im in enumerate(tiles):
            r, c = divmod(idx, cols)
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
