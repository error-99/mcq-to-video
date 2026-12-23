#!/usr/bin/env python3
"""
MCQ Reel Generator — 100% Free Automated Vertical Video Pipeline
Converts a JSON file of Multiple Choice Questions (MCQs) into a 1080x1920 (9:16)
Facebook Reels video with Microsoft Edge neural voiceover (edge-tts), glowing
card animations, animated countdown timer, built-in synthesized WAV sound
effects, and smooth horizontal slide transitions.

Compatible with both MoviePy 1.x and MoviePy 2.x.
Usage:
    pip install -r requirements.txt
    python main.py
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import wave
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

try:
    import edge_tts
except ImportError as exc:
    raise SystemExit(
        "Missing dependency 'edge-tts'. Install dependencies with: "
        "pip install -r requirements.txt"
    ) from exc

# ---------------------------------------------------------------------------
# MoviePy 1.x & 2.x Compatibility Layer
# ---------------------------------------------------------------------------
try:
    # MoviePy 2.x top-level imports
    from moviepy import (
        AudioFileClip,
        CompositeAudioClip,
        ImageClip,
        VideoClip,
        concatenate_videoclips,
    )

    MOVIEPY_V2 = True
except ImportError:
    try:
        # MoviePy 1.x legacy editor imports
        from moviepy.editor import (
            AudioFileClip,
            CompositeAudioClip,
            ImageClip,
            VideoClip,
            concatenate_videoclips,
        )

        MOVIEPY_V2 = False
    except ImportError as exc:
        raise SystemExit(
            "Missing dependency 'moviepy'. Install dependencies with: "
            "pip install -r requirements.txt"
        ) from exc


def mp_with_start(clip: Any, start: float) -> Any:
    """Set clip start time across MoviePy 1.x and 2.x."""
    return clip.with_start(start) if hasattr(clip, "with_start") else clip.set_start(start)


def mp_with_duration(clip: Any, duration: float) -> Any:
    """Set clip duration across MoviePy 1.x and 2.x."""
    return (
        clip.with_duration(duration)
        if hasattr(clip, "with_duration")
        else clip.set_duration(duration)
    )


def mp_with_audio(clip: Any, audio: Any) -> Any:
    """Attach audio track to a video clip across MoviePy 1.x and 2.x."""
    return clip.with_audio(audio) if hasattr(clip, "with_audio") else clip.set_audio(audio)


def mp_with_fps(clip: Any, fps: int) -> Any:
    """Set clip FPS across MoviePy 1.x and 2.x."""
    return clip.with_fps(fps) if hasattr(clip, "with_fps") else clip.set_fps(fps)


def mp_with_volume(clip: Any, factor: float) -> Any:
    """Scale audio clip volume across MoviePy 1.x and 2.x."""
    if hasattr(clip, "with_volume_scaled"):
        return clip.with_volume_scaled(factor)
    if hasattr(clip, "volumex"):
        return clip.volumex(factor)
    return clip


def mp_close(clip: Any) -> None:
    """Safely close a MoviePy clip to release file handles."""
    try:
        if clip is not None and hasattr(clip, "close"):
            clip.close()
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Color & Geometry Helpers
# ---------------------------------------------------------------------------
BENGALI_LABELS = ["ক", "খ", "গ", "ঘ", "ঙ", "চ"]
ENGLISH_LABELS = ["A", "B", "C", "D", "E", "F"]


def hex_to_rgb(hex_color: str, fallback: Tuple[int, int, int] = (255, 255, 255)) -> Tuple[int, int, int]:
    """Convert a #RRGGBB or #RGB hex string to an (R, G, B) tuple."""
    if not isinstance(hex_color, str):
        return fallback
    value = hex_color.strip().lstrip("#")
    if len(value) == 3:
        value = "".join(ch * 2 for ch in value)
    if len(value) != 6:
        return fallback
    try:
        return (int(value[0:2], 16), int(value[2:4], 16), int(value[4:6], 16))
    except ValueError:
        return fallback


def hex_to_rgba(hex_color: str, alpha: int = 255) -> Tuple[int, int, int, int]:
    """Convert a hex color string to an (R, G, B, A) tuple."""
    r, g, b = hex_to_rgb(hex_color)
    return (r, g, b, max(0, min(255, alpha)))


def adjust_brightness(rgb: Tuple[int, int, int], factor: float) -> Tuple[int, int, int]:
    """Scale RGB brightness smoothly, clamped to [0, 255]."""
    return tuple(max(0, min(255, int(round(c * factor)))) for c in rgb)  # type: ignore[return-value]


def ease_in_out_cubic(t: float) -> float:
    """Smooth cubic ease-in-out curve for t in [0, 1]."""
    t = max(0.0, min(1.0, t))
    if t < 0.5:
        return 4.0 * t * t * t
    return 1.0 - pow(-2.0 * t + 2.0, 3) / 2.0


def contains_bengali(text: str) -> bool:
    """Return True if text contains any Unicode Bengali character (U+0980..U+09FF)."""
    return any("\u0980" <= ch <= "\u09ff" for ch in text)


def get_option_labels(is_bengali: bool, count: int) -> List[str]:
    """Return option badge letters matching the content script."""
    base = BENGALI_LABELS if is_bengali else ENGLISH_LABELS
    if count <= len(base):
        return base[:count]
    return [base[i] if i < len(base) else str(i + 1) for i in range(count)]


# ---------------------------------------------------------------------------
# Sound Effect Synthesis (stdlib wave + struct + math)
# ---------------------------------------------------------------------------
SAMPLE_RATE = 44100


def _write_wav(path: Path, samples: List[float]) -> None:
    """Write normalized mono float samples [-1, 1] to a 16-bit PCM WAV file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        frames = bytearray()
        for sample in samples:
            clamped = max(-1.0, min(1.0, sample))
            frames.extend(struct.pack("<h", int(clamped * 32767.0)))
        wf.writeframes(bytes(frames))


def _synthesize_switch_wav(path: Path) -> None:
    """Soft modern pop/whoosh when focus switches to the next option card."""
    duration = 0.14
    num_samples = int(SAMPLE_RATE * duration)
    samples: List[float] = []
    phase = 0.0
    for i in range(num_samples):
        t = i / SAMPLE_RATE
        progress = i / max(1, num_samples - 1)
        freq = 360.0 + (780.0 - 360.0) * math.pow(progress, 0.55)
        phase += 2.0 * math.pi * freq / SAMPLE_RATE
        attack = min(1.0, t / 0.008)
        decay = math.exp(-progress * 8.5)
        env = attack * decay
        value = (0.78 * math.sin(phase) + 0.22 * math.sin(phase * 2.0)) * env * 0.45
        samples.append(value)
    _write_wav(path, samples)


def _synthesize_tick_wav(path: Path) -> None:
    """Crisp short percussive tick for every second of the countdown timer."""
    duration = 0.075
    num_samples = int(SAMPLE_RATE * duration)
    samples: List[float] = []
    for i in range(num_samples):
        t = i / SAMPLE_RATE
        attack = min(1.0, t / 0.002)
        decay_main = math.exp(-t * 58.0)
        decay_click = math.exp(-t * 210.0)
        tone = math.sin(2.0 * math.pi * 1120.0 * t) * decay_main
        click = math.sin(2.0 * math.pi * 2450.0 * t) * decay_click * 0.45
        samples.append((tone + click) * attack * 0.52)
    _write_wav(path, samples)


def _synthesize_correct_wav(path: Path) -> None:
    """Pleasant rising dual-tone chime when revealing the correct answer."""
    duration = 0.62
    num_samples = int(SAMPLE_RATE * duration)
    samples: List[float] = []
    note1_freq = 587.33  # D5
    note2_freq = 880.00  # A5
    note2_start = 0.11
    for i in range(num_samples):
        t = i / SAMPLE_RATE
        val = 0.0
        # First warm bell note
        env1 = min(1.0, t / 0.01) * math.exp(-t * 6.5)
        val += (
            0.70 * math.sin(2.0 * math.pi * note1_freq * t)
            + 0.20 * math.sin(2.0 * math.pi * note1_freq * 2.0 * t)
            + 0.10 * math.sin(2.0 * math.pi * note1_freq * 3.0 * t)
        ) * env1
        # Second bright resolving note
        if t >= note2_start:
            dt = t - note2_start
            env2 = min(1.0, dt / 0.01) * math.exp(-dt * 4.8)
            val += (
                0.72 * math.sin(2.0 * math.pi * note2_freq * dt)
                + 0.18 * math.sin(2.0 * math.pi * note2_freq * 2.0 * dt)
                + 0.10 * math.sin(2.0 * math.pi * note2_freq * 3.0 * dt)
            ) * env2
        samples.append(val * 0.38)
    _write_wav(path, samples)


def ensure_sfx_files(sfx_dir: Path) -> Dict[str, Path]:
    """
    Return paths to switch.wav, tick.wav, and correct.wav.
    Auto-synthesizes any missing WAV file; keeps custom user-supplied files intact.
    """
    sfx_dir.mkdir(parents=True, exist_ok=True)
    builders = {
        "switch": _synthesize_switch_wav,
        "tick": _synthesize_tick_wav,
        "correct": _synthesize_correct_wav,
    }
    paths: Dict[str, Path] = {}
    for name, builder in builders.items():
        wav_path = sfx_dir / f"{name}.wav"
        if not wav_path.exists() or wav_path.stat().st_size == 0:
            print(f"[SFX] Synthesizing default {wav_path} ...")
            builder(wav_path)
        else:
            print(f"[SFX] Using existing {wav_path}")
        paths[name] = wav_path
    return paths


# ---------------------------------------------------------------------------
# Font Auto-Detection & Text Wrapping
# ---------------------------------------------------------------------------
_BUNDLED_FONTS_DIR = Path(__file__).resolve().parent / "fonts"
FONT_CANDIDATES = [
    # Bundled Bengali fonts shipped with MCQ Reel Studio (backend/fonts/)
    str(_BUNDLED_FONTS_DIR / "HindSiliguri-Bold.ttf"),
    str(_BUNDLED_FONTS_DIR / "NotoSansBengali-Bold.ttf"),
    str(_BUNDLED_FONTS_DIR / "Kalpurush.ttf"),
    str(_BUNDLED_FONTS_DIR / "SolaimanLipi.ttf"),
    str(_BUNDLED_FONTS_DIR / "HindSiliguri-Regular.ttf"),
    str(_BUNDLED_FONTS_DIR / "NotoSansBengali-Regular.ttf"),
    # Linux / Ubuntu / Debian / Arch Bengali & Unicode fonts
    "/usr/share/fonts/truetype/noto/NotoSansBengali-Bold.ttf",
    "/usr/share/fonts/truetype/noto/NotoSansBengali-SemiBold.ttf",
    "/usr/share/fonts/truetype/noto/NotoSansBengali-Regular.ttf",
    "/usr/share/fonts/opentype/noto/NotoSansBengali-Bold.ttf",
    "/usr/share/fonts/opentype/noto/NotoSansBengali-Regular.ttf",
    "/usr/share/fonts/truetype/lohit-bengali/Lohit-Bengali.ttf",
    "/usr/share/fonts/truetype/fonts-beng-extra/Kalpurush.ttf",
    "/usr/share/fonts/truetype/bengali/Kalpurush.ttf",
    "/usr/share/fonts/truetype/bengali/SolaimanLipi.ttf",
    "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    # Windows Bengali & system fonts
    "C:/Windows/Fonts/NirmalaB.ttf",
    "C:/Windows/Fonts/Nirmala.ttf",
    "C:/Windows/Fonts/vrindab.ttf",
    "C:/Windows/Fonts/vrinda.ttf",
    "C:/Windows/Fonts/seguiemj.ttf",
    # macOS Bengali & system fonts
    "/System/Library/Fonts/Supplemental/Bangla Sangam MN.ttc",
    "/System/Library/Fonts/Supplemental/Kohinoor Bangla.ttc",
    "/Library/Fonts/NotoSansBengali-Bold.ttf",
    "/Library/Fonts/Kalpurush.ttf",
    "/System/Library/Fonts/Helvetica.ttc",
]


def _fc_match_font(query: str) -> Optional[str]:
    """Query fontconfig (Linux/macOS) for the best matching font path."""
    if shutil.which("fc-match") is None:
        return None
    try:
        result = subprocess.run(
            ["fc-match", "-f", "%{file}", query],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
        candidate = result.stdout.strip()
        if candidate and Path(candidate).is_file():
            return candidate
    except Exception:
        pass
    return None


def resolve_font_path(custom_path: str, prefer_bengali: bool) -> Optional[str]:
    """Find the best available font file path."""
    if custom_path:
        expanded = Path(custom_path).expanduser()
        # Selected font from a render ZIP is relative, e.g. fonts/Kalpurush.ttf;
        # also check next to this script and in backend/fonts/.
        candidates = [
            expanded,
            Path(__file__).resolve().parent / expanded,
            _BUNDLED_FONTS_DIR / expanded.name,
        ]
        for candidate in candidates:
            if candidate.is_file():
                print(f"[Font] Using custom font: {candidate}")
                return str(candidate)
        print(f"[Font] Warning: custom font '{custom_path}' not found. Falling back to auto-detection.")

    if prefer_bengali:
        for query in ["Noto Sans Bengali:style=Bold", "Noto Sans Bengali", "Hind Siliguri:style=Bold", "lang=bn"]:
            matched = _fc_match_font(query)
            if matched and ("beng" in matched.lower() or "bangla" in matched.lower() or "kalpurush" in matched.lower() or "solaiman" in matched.lower() or "siliguri" in matched.lower() or "lohit" in matched.lower() or "nirmala" in matched.lower()):
                print(f"[Font] Detected Bengali font via fontconfig: {matched}")
                return matched

    for candidate in FONT_CANDIDATES:
        if Path(candidate).is_file():
            print(f"[Font] Detected font: {candidate}")
            return candidate

    fallback = _fc_match_font("sans:style=Bold")
    if fallback:
        print(f"[Font] Detected fallback sans font: {fallback}")
        return fallback

    print("[Font] Warning: no TrueType font detected; using Pillow default bitmap font.")
    return None


def load_font(font_path: Optional[str], size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Load a TrueType/OpenType font at the given size with graceful fallback."""
    if font_path:
        try:
            # Prefer raqm layout engine when Pillow was built with HarfBuzz for Bengali conjuncts
            if hasattr(ImageFont, "Layout") and hasattr(ImageFont.Layout, "RAQM"):
                try:
                    return ImageFont.truetype(font_path, size=size, layout_engine=ImageFont.Layout.RAQM)
                except Exception:
                    pass
            return ImageFont.truetype(font_path, size=size)
        except Exception as exc:
            print(f"[Font] Failed to load '{font_path}' at size {size}: {exc}")
    return ImageFont.load_default()


def measure_text_width(draw: ImageDraw.ImageDraw, text: str, font: Any) -> float:
    """Accurately measure single-line rendered text width."""
    if not text:
        return 0.0
    bbox = draw.textbbox((0, 0), text, font=font)
    return float(bbox[2] - bbox[0])


def wrap_text_to_width(draw: ImageDraw.ImageDraw, text: str, font: Any, max_width: float) -> List[str]:
    """
    Wrap text cleanly by words to fit within max_width pixels.
    Splits single overlong tokens character-by-character so text never overflows.
    """
    cleaned_lines: List[str] = []
    for paragraph in str(text).splitlines() or [""]:
        words = paragraph.split()
        if not words:
            cleaned_lines.append("")
            continue
        current = words[0]
        if measure_text_width(draw, current, font) > max_width:
            # Break single very long word safely
            chunk = ""
            for ch in current:
                if chunk and measure_text_width(draw, chunk + ch, font) > max_width:
                    cleaned_lines.append(chunk)
                    chunk = ch
                else:
                    chunk += ch
            current = chunk

        for word in words[1:]:
            candidate = f"{current} {word}"
            if measure_text_width(draw, candidate, font) <= max_width:
                current = candidate
            else:
                cleaned_lines.append(current)
                if measure_text_width(draw, word, font) > max_width:
                    chunk = ""
                    for ch in word:
                        if chunk and measure_text_width(draw, chunk + ch, font) > max_width:
                            cleaned_lines.append(chunk)
                            chunk = ch
                        else:
                            chunk += ch
                    current = chunk
                else:
                    current = word
        cleaned_lines.append(current)
    return cleaned_lines or [""]


def get_line_height(font: Any, extra_ratio: float = 1.32) -> int:
    """Compute a comfortable line height suitable for Bengali matras and descenders."""
    size = getattr(font, "size", 32)
    return max(int(round(size * extra_ratio)), size + 8)


# ---------------------------------------------------------------------------
# Frame Renderer (Pillow + Gaussian Blur Glows)
# ---------------------------------------------------------------------------
class ReelFrameRenderer:
    """Renders crisp 1080x1920 frames with layered glow effects and dynamic card sizing."""

    def __init__(self, config: Dict[str, Any], font_path: Optional[str]) -> None:
        self.config = config
        self.video = config["video"]
        self.colors = config["colors"]
        self.fonts_cfg = config["font"]

        self.width = int(self.video.get("width", 1080))
        self.height = int(self.video.get("height", 1920))
        self.is_landscape = self.width > self.height
        self.is_square = abs(self.width - self.height) <= int(max(self.width, self.height) * 0.08)

        # Scale typography smoothly relative to the 1080x1920 baseline
        self.scale = max(0.55, min(1.35, min(self.width, self.height) / 1080.0))
        if self.is_landscape:
            self.scale *= 0.90
        elif self.is_square:
            self.scale *= 0.80

        def _fs(key: str, default: int, floor: int = 20) -> int:
            return max(floor, int(round(float(self.fonts_cfg.get(key, default)) * self.scale)))

        self.headline_font = load_font(font_path, _fs("headline_size", 46, 22))
        self.question_font = load_font(font_path, _fs("question_size", 44, 22))
        self.option_font = load_font(font_path, _fs("option_size", 36, 18))
        opt_scaled = _fs("option_size", 36, 18)
        self.badge_font = load_font(font_path, max(16, int(round(opt_scaled * 0.88))))
        self.label_font = load_font(font_path, max(16, int(round(opt_scaled * 0.82))))
        self.timer_font = load_font(font_path, _fs("timer_size", 76, 30))
        self.reveal_font = load_font(font_path, max(18, int(round(opt_scaled * 0.92))))
        self.layout = dict(config.get("layout") or {})

        self.base_bg = self._build_background()

    def _build_background(self) -> Image.Image:
        """Create a subtle vertical gradient background with soft top radial lighting."""
        bg_rgb = hex_to_rgb(self.colors.get("background", "#0B1120"))
        top_rgb = adjust_brightness(bg_rgb, 1.35)
        bottom_rgb = adjust_brightness(bg_rgb, 0.72)

        y_grid = np.linspace(0.0, 1.0, self.height, dtype=np.float32)[:, None]
        gradient = np.zeros((self.height, self.width, 3), dtype=np.float32)
        for c in range(3):
            gradient[:, :, c] = top_rgb[c] * (1.0 - y_grid) + bottom_rgb[c] * y_grid

        # Subtle center-top vignette glow for depth
        x_coords = np.linspace(-1.0, 1.0, self.width, dtype=np.float32)[None, :]
        y_coords = np.linspace(-0.55, 1.45, self.height, dtype=np.float32)[:, None]
        dist_sq = x_coords * x_coords + (y_coords * 0.75) ** 2
        glow_mask = np.clip(1.0 - dist_sq * 0.65, 0.0, 1.0) * 0.14
        accent_rgb = hex_to_rgb(self.colors.get("question_glow", "#38BDF8"))
        for c in range(3):
            gradient[:, :, c] = np.clip(
                gradient[:, :, c] + accent_rgb[c] * glow_mask, 0, 255
            )

        return Image.fromarray(gradient.astype(np.uint8), mode="RGB").convert("RGBA")

    def _draw_glow_rounded_rect(
        self,
        canvas: Image.Image,
        bbox: Tuple[int, int, int, int],
        radius: int,
        glow_color_hex: str,
        border_width: int = 8,
        blur_radius: int = 24,
        intensity: float = 0.92,
    ) -> None:
        """Render a crisp Gaussian-blurred halo glow around a rounded rectangle card."""
        x0, y0, x1, y1 = bbox
        pad = blur_radius * 2 + 16
        lx0 = max(0, x0 - pad)
        ly0 = max(0, y0 - pad)
        lx1 = min(self.width, x1 + pad)
        ly1 = min(self.height, y1 + pad)
        layer_w, layer_h = lx1 - lx0, ly1 - ly0
        if layer_w <= 0 or layer_h <= 0:
            return

        glow_layer = Image.new("RGBA", (layer_w, layer_h), (0, 0, 0, 0))
        gdraw = ImageDraw.Draw(glow_layer)
        rel_box = (x0 - lx0, y0 - ly0, x1 - lx0, y1 - ly0)

        outer_alpha = int(235 * max(0.0, min(1.0, intensity)))
        gdraw.rounded_rectangle(
            rel_box,
            radius=radius,
            outline=hex_to_rgba(glow_color_hex, outer_alpha),
            width=border_width + 6,
        )
        soft = glow_layer.filter(ImageFilter.GaussianBlur(radius=blur_radius))
        tight = glow_layer.filter(ImageFilter.GaussianBlur(radius=max(4, blur_radius // 3)))

        canvas.alpha_composite(soft, dest=(lx0, ly0))
        canvas.alpha_composite(tight, dest=(lx0, ly0))

    def _draw_checkmark(
        self,
        draw: ImageDraw.ImageDraw,
        cx: int,
        cy: int,
        radius: int,
        circle_hex: str,
        stroke_rgb: Tuple[int, int, int] = (255, 255, 255),
    ) -> None:
        """Draw a crisp circular checkmark icon."""
        draw.ellipse(
            (cx - radius, cy - radius, cx + radius, cy + radius),
            fill=hex_to_rgba(circle_hex, 255),
        )
        p1 = (cx - radius * 0.42, cy + radius * 0.02)
        p2 = (cx - radius * 0.10, cy + radius * 0.36)
        p3 = (cx + radius * 0.46, cy - radius * 0.30)
        draw.line([p1, p2, p3], fill=stroke_rgb + (255,), width=max(4, radius // 4), joint="curve")

    def render_frame(
        self,
        headline: str,
        question_data: Dict[str, Any],
        question_index: int,
        total_questions: int,
        active_element: str,
        active_option_index: int = -1,
        timer_value: Optional[int] = None,
        timer_total: int = 5,
        timer_fraction: float = 1.0,
        show_reveal: bool = False,
        glow_pulse: float = 1.0,
    ) -> np.ndarray:
        """
        Render a single frame as an RGB uint8 NumPy array (H, W, 3).

        active_element: "question" | "option" | "countdown" | "reveal" | "idle"
        """
        canvas = self.base_bg.copy()
        draw = ImageDraw.Draw(canvas, "RGBA")

        s = self.scale
        lay = dict(self.layout)
        q_layout_override = question_data.get("layout")
        if isinstance(q_layout_override, dict):
            lay.update(q_layout_override)
        margin_x = max(18, min(int(self.width * 0.22), int(round(float(lay.get("mcq_margin_x", 76)) * s))))
        card_w = self.width - margin_x * 2
        card_radius = int(round(28 * s))
        options = list(question_data.get("options", []))
        col_mode = str(lay.get("option_columns", "auto")).lower()
        if col_mode == "2":
            use_two_cols = len(options) >= 2
        elif col_mode == "1":
            use_two_cols = False
        else:
            use_two_cols = self.is_landscape and len(options) >= 3

        # Determine script for option labels
        is_bengali = contains_bengali(question_data.get("question", "")) or any(
            contains_bengali(opt) for opt in options
        )
        option_labels = get_option_labels(is_bengali, len(options))
        correct_idx = int(question_data.get("correct_index", 0))
        correct_idx = max(0, min(len(options) - 1, correct_idx)) if options else 0
        correct_answer_text = str(
            question_data.get("correct_answer")
            or (options[correct_idx] if options else "")
        )

        # 1. Headline Banner
        headline_top = int(round(self.height * (max(1.0, min(40.0, float(lay.get("headline_y", 6.0)))) / 100.0)))
        header_bottom_y = headline_top
        if bool(lay.get("headline_show", True)):
            headline_pad_x = int(round(36 * s))
            headline_pad_y = int(round((18 if self.is_landscape or self.is_square else 26) * s))
            headline_lines = wrap_text_to_width(
                draw, headline, self.headline_font, card_w - headline_pad_x * 2
            )
            hl_line_h = get_line_height(self.headline_font, 1.28)
            headline_h = headline_pad_y * 2 + len(headline_lines) * hl_line_h
            headline_box = (margin_x, headline_top, margin_x + card_w, headline_top + headline_h)

            draw.rounded_rectangle(
                headline_box,
                radius=int(round(24 * s)),
                fill=hex_to_rgba(self.colors.get("headline_bg", "#1E293B"), 240),
                outline=hex_to_rgba(self.colors.get("card_border", "#334155"), 210),
                width=max(1, int(round(2 * s))),
            )
            hl_align = str(lay.get("headline_align", "center")).lower()
            hl_y = headline_top + headline_pad_y
            for line in headline_lines:
                lw = measure_text_width(draw, line, self.headline_font)
                if hl_align == "left":
                    lx = margin_x + headline_pad_x
                elif hl_align == "right":
                    lx = margin_x + card_w - headline_pad_x - lw
                else:
                    lx = self.width / 2 - lw / 2
                draw.text(
                    (lx, hl_y),
                    line,
                    font=self.headline_font,
                    fill=hex_to_rgba(self.colors.get("headline_text", "#F8FAFC"), 255),
                )
                hl_y += hl_line_h
            header_bottom_y = headline_box[3]

        # Subtle question counter caption directly beneath headline
        content_top_min = header_bottom_y + int(round(20 * s))
        if bool(lay.get("counter_show", True)):
            q_counter_text = (
                f"প্রশ্ন {question_index + 1} / {total_questions}"
                if is_bengali
                else f"Question {question_index + 1} / {total_questions}"
            )
            qc_offset = max(12.0, float(lay.get("counter_offset", 36.0)))
            qc_y = header_bottom_y + int(round(qc_offset * 0.55 * s))
            qc_w = measure_text_width(draw, q_counter_text, self.label_font)
            draw.text(
                (self.width / 2 - qc_w / 2, qc_y),
                q_counter_text,
                font=self.label_font,
                fill=hex_to_rgba(self.colors.get("option_text", "#E2E8F0"), 175),
            )
            content_top_min = qc_y + get_line_height(self.label_font, 1.2) + int(round(16 * s))

        # 2. Pre-measure Question Card & Option Cards (1-col portrait/square, 2-col landscape)
        q_pad_x = int(round(44 * s))
        q_pad_y = int(round((28 if self.is_landscape or self.is_square else 40) * s))
        q_lines = wrap_text_to_width(
            draw, question_data.get("question", ""), self.question_font, card_w - q_pad_x * 2
        )
        q_line_h = get_line_height(self.question_font, 1.36)
        q_height = max(int(round(120 * s)), q_pad_y * 2 + len(q_lines) * q_line_h)

        col_gap = int(round(26 * s))
        opt_card_w = (card_w - col_gap) // 2 if use_two_cols else card_w
        opt_pad_x = int(round(28 * s))
        opt_pad_y = int(round((20 if self.is_landscape or self.is_square else 26) * s))
        badge_size = int(round((54 if self.is_landscape else 64) * s))
        badge_gap = int(round(20 * s))
        right_check_reserve = int(round(68 * s))
        opt_text_max_w = max(80, opt_card_w - opt_pad_x * 2 - badge_size - badge_gap - right_check_reserve)
        opt_line_h = get_line_height(self.option_font, 1.32)

        opt_layouts: List[Tuple[List[str], int]] = []
        for opt_text in options:
            lines = wrap_text_to_width(draw, opt_text, self.option_font, opt_text_max_w)
            oh = max(int(round((88 if self.is_landscape or self.is_square else 106) * s)), opt_pad_y * 2 + len(lines) * opt_line_h)
            opt_layouts.append((lines, oh))

        # Balance row heights when in 2-column grid
        num_rows = (len(opt_layouts) + 1) // 2 if use_two_cols else len(opt_layouts)
        row_heights: List[int] = []
        for r in range(num_rows):
            if use_two_cols:
                pair = opt_layouts[r * 2 : r * 2 + 2]
                row_heights.append(max(oh for _, oh in pair))
            else:
                row_heights.append(opt_layouts[r][1])

        gap_q_to_opts = int(round(max(8.0, float(lay.get("mcq_gap", 40.0))) * s))
        gap_between_rows = int(round(max(6.0, float(lay.get("option_gap", 24.0))) * s))

        timer_scale = max(0.6, min(1.4, float(lay.get("timer_scale", 1.0))))
        timer_center_y = int(round(self.height * (max(52.0, min(95.0, float(lay.get("timer_y", 86.0)))) / 100.0)))
        reveal_center_y = int(round(self.height * (max(52.0, min(95.0, float(lay.get("reveal_y", 87.0)))) / 100.0)))
        timer_radius_est = max(30, int(round((72 if self.is_landscape else (82 if self.is_square else 104)) * s * timer_scale))) + int(round(28 * s))
        bottom_zone_top = min(self.height - int(round(48 * s)), timer_center_y - timer_radius_est)

        total_cards_h = q_height + gap_q_to_opts + sum(row_heights) + gap_between_rows * max(0, len(row_heights) - 1)
        available_h = max(1, bottom_zone_top - content_top_min)
        pos_frac = max(0.0, min(1.0, float(lay.get("mcq_position_y", 36.0)) / 100.0))
        if total_cards_h < available_h:
            y_cursor = content_top_min + int((available_h - total_cards_h) * pos_frac)
        else:
            gap_q_to_opts = max(10, int(round(gap_q_to_opts * 0.65)))
            gap_between_rows = max(8, int(round(gap_between_rows * 0.65)))
            y_cursor = content_top_min

        # 3. Question Card
        q_box = (margin_x, y_cursor, margin_x + card_w, y_cursor + q_height)
        is_q_glow = active_element == "question"
        if is_q_glow:
            self._draw_glow_rounded_rect(
                canvas,
                q_box,
                radius=card_radius,
                glow_color_hex=self.colors.get("question_glow", "#38BDF8"),
                border_width=max(4, int(round(8 * s))),
                blur_radius=max(10, int(round(26 * s))),
                intensity=0.88 + 0.12 * glow_pulse,
            )
            draw = ImageDraw.Draw(canvas, "RGBA")

        q_outline = (
            hex_to_rgba(self.colors.get("question_glow", "#38BDF8"), 255)
            if is_q_glow
            else hex_to_rgba(self.colors.get("card_border", "#334155"), 230)
        )
        draw.rounded_rectangle(
            q_box,
            radius=card_radius,
            fill=hex_to_rgba(self.colors.get("card_bg", "#111827"), 248),
            outline=q_outline,
            width=max(2, int(round((5 if is_q_glow else 2) * s))),
        )

        q_text_total_h = len(q_lines) * q_line_h
        qy = q_box[1] + (q_height - q_text_total_h) // 2
        for line in q_lines:
            lw = measure_text_width(draw, line, self.question_font)
            draw.text(
                (self.width / 2 - lw / 2, qy),
                line,
                font=self.question_font,
                fill=hex_to_rgba(self.colors.get("question_text", "#F8FAFC"), 255),
            )
            qy += q_line_h

        # 4. Option Cards
        opts_start_y = q_box[3] + gap_q_to_opts
        row_tops: List[int] = []
        ry = opts_start_y
        for rh in row_heights:
            row_tops.append(ry)
            ry += rh + gap_between_rows

        for idx, (opt_lines, _raw_h) in enumerate(opt_layouts):
            if use_two_cols:
                r = idx // 2
                c = idx % 2
                ox = margin_x + c * (opt_card_w + col_gap)
                oy = row_tops[r]
                oh = row_heights[r]
            else:
                ox = margin_x
                oy = row_tops[idx]
                oh = row_heights[idx]
            opt_box = (ox, oy, ox + opt_card_w, oy + oh)

            is_opt_active = active_element == "option" and idx == active_option_index
            is_opt_correct = show_reveal and idx == correct_idx

            if is_opt_correct:
                glow_hex = self.colors.get("correct_glow", "#22C55E")
                self._draw_glow_rounded_rect(
                    canvas,
                    opt_box,
                    radius=int(round(22 * s)),
                    glow_color_hex=glow_hex,
                    border_width=max(4, int(round(9 * s))),
                    blur_radius=max(10, int(round(28 * s))),
                    intensity=0.95,
                )
                draw = ImageDraw.Draw(canvas, "RGBA")
                card_fill = hex_to_rgba(self.colors.get("correct_bg", "#14532D"), 250)
                card_outline = hex_to_rgba(glow_hex, 255)
                outline_w = max(3, int(round(5 * s)))
            elif is_opt_active:
                glow_hex = self.colors.get("option_glow", "#F59E0B")
                self._draw_glow_rounded_rect(
                    canvas,
                    opt_box,
                    radius=int(round(22 * s)),
                    glow_color_hex=glow_hex,
                    border_width=max(4, int(round(8 * s))),
                    blur_radius=max(10, int(round(24 * s))),
                    intensity=0.88 + 0.12 * glow_pulse,
                )
                draw = ImageDraw.Draw(canvas, "RGBA")
                card_fill = hex_to_rgba(self.colors.get("card_bg", "#111827"), 252)
                card_outline = hex_to_rgba(glow_hex, 255)
                outline_w = max(3, int(round(5 * s)))
            else:
                card_fill = hex_to_rgba(self.colors.get("card_bg", "#111827"), 238)
                card_outline = hex_to_rgba(self.colors.get("card_border", "#334155"), 210)
                outline_w = max(1, int(round(2 * s)))

            draw.rounded_rectangle(
                opt_box,
                radius=int(round(22 * s)),
                fill=card_fill,
                outline=card_outline,
                width=outline_w,
            )

            bx0 = opt_box[0] + opt_pad_x
            by0 = opt_box[1] + (oh - badge_size) // 2
            bx1 = bx0 + badge_size
            by1 = by0 + badge_size
            if is_opt_correct:
                badge_fill = hex_to_rgba(self.colors.get("correct_glow", "#22C55E"), 255)
                badge_text_col = (10, 20, 14, 255)
            elif is_opt_active:
                badge_fill = hex_to_rgba(self.colors.get("option_glow", "#F59E0B"), 255)
                badge_text_col = (17, 24, 39, 255)
            else:
                badge_fill = hex_to_rgba(self.colors.get("headline_bg", "#1E293B"), 255)
                badge_text_col = hex_to_rgba(self.colors.get("option_text", "#E2E8F0"), 255)

            draw.ellipse((bx0, by0, bx1, by1), fill=badge_fill)
            lbl = option_labels[idx]
            lbl_bbox = draw.textbbox((0, 0), lbl, font=self.badge_font)
            lw = lbl_bbox[2] - lbl_bbox[0]
            lh = lbl_bbox[3] - lbl_bbox[1]
            draw.text(
                (bx0 + (badge_size - lw) / 2 - lbl_bbox[0], by0 + (badge_size - lh) / 2 - lbl_bbox[1]),
                lbl,
                font=self.badge_font,
                fill=badge_text_col,
            )

            text_x = bx1 + badge_gap
            text_total_h = len(opt_lines) * opt_line_h
            ty = opt_box[1] + (oh - text_total_h) // 2
            opt_text_color = (
                (255, 255, 255, 255)
                if (is_opt_correct or is_opt_active)
                else hex_to_rgba(self.colors.get("option_text", "#E2E8F0"), 245)
            )
            for line in opt_lines:
                draw.text((text_x, ty), line, font=self.option_font, fill=opt_text_color)
                ty += opt_line_h

            if is_opt_correct:
                self._draw_checkmark(
                    draw,
                    cx=opt_box[2] - int(round(42 * s)),
                    cy=opt_box[1] + oh // 2,
                    radius=max(12, int(round(22 * s))),
                    circle_hex=self.colors.get("correct_glow", "#22C55E"),
                )

        # 5. Bottom Zone: Countdown Timer Circle OR Correct Answer Badge
        if show_reveal:
            if bool(lay.get("reveal_show_badge", True)):
                prefix = "সঠিক উত্তর:" if is_bengali else "Correct Answer:"
                badge_text = f"{prefix} {option_labels[correct_idx]} • {correct_answer_text}"
                badge_pad_x = int(round(40 * s))
                badge_pad_y = int(round((18 if self.is_landscape else 24) * s))
                badge_lines = wrap_text_to_width(
                    draw, badge_text, self.reveal_font, card_w - badge_pad_x * 2 - int(round(40 * s))
                )
                bl_h = get_line_height(self.reveal_font, 1.3)
                bh = max(int(round(84 * s)), badge_pad_y * 2 + len(badge_lines) * bl_h)
                by_top = max(16, min(self.height - bh - 16, reveal_center_y - bh // 2))
                bbox = (margin_x, by_top, margin_x + card_w, by_top + bh)
                self._draw_glow_rounded_rect(
                    canvas,
                    bbox,
                    radius=int(round(24 * s)),
                    glow_color_hex=self.colors.get("correct_glow", "#22C55E"),
                    border_width=max(4, int(round(7 * s))),
                    blur_radius=max(10, int(round(24 * s))),
                    intensity=0.88,
                )
                draw = ImageDraw.Draw(canvas, "RGBA")
                draw.rounded_rectangle(
                    bbox,
                    radius=int(round(24 * s)),
                    fill=hex_to_rgba(self.colors.get("correct_bg", "#14532D"), 252),
                    outline=hex_to_rgba(self.colors.get("correct_glow", "#22C55E"), 255),
                    width=max(2, int(round(4 * s))),
                )
                by_text = bbox[1] + (bh - len(badge_lines) * bl_h) // 2
                for line in badge_lines:
                    lw = measure_text_width(draw, line, self.reveal_font)
                    draw.text(
                        (self.width / 2 - lw / 2, by_text),
                        line,
                        font=self.reveal_font,
                        fill=(255, 255, 255, 255),
                    )
                    by_text += bl_h
        elif timer_value is not None:
            radius = max(30, int(round((72 if self.is_landscape else (82 if self.is_square else 104)) * s * timer_scale)))
            cx = self.width // 2
            cy = max(radius + 16, min(self.height - radius - 16, timer_center_y))
            ring_box = (cx - radius, cy - radius, cx + radius, cy + radius)

            pad = max(36, int(round(60 * s)))
            glow_layer = Image.new("RGBA", (radius * 2 + pad * 2, radius * 2 + pad * 2), (0, 0, 0, 0))
            gdraw = ImageDraw.Draw(glow_layer)
            g_origin = radius + pad
            gdraw.ellipse(
                (g_origin - radius, g_origin - radius, g_origin + radius, g_origin + radius),
                outline=hex_to_rgba(self.colors.get("timer_color", "#38BDF8"), 190),
                width=max(6, int(round(16 * s))),
            )
            glow_layer = glow_layer.filter(ImageFilter.GaussianBlur(radius=max(8, int(round(18 * s)))))
            canvas.alpha_composite(glow_layer, dest=(cx - g_origin, cy - g_origin))
            draw = ImageDraw.Draw(canvas, "RGBA")

            draw.ellipse(
                ring_box,
                fill=hex_to_rgba(self.colors.get("timer_bg", "#1E293B"), 248),
                outline=hex_to_rgba(self.colors.get("card_border", "#334155"), 230),
                width=max(3, int(round(6 * s))),
            )

            sweep = max(0.0, min(1.0, timer_fraction)) * 360.0
            if sweep > 1.0:
                draw.arc(
                    ring_box,
                    start=-90,
                    end=-90 + sweep,
                    fill=hex_to_rgba(self.colors.get("timer_color", "#38BDF8"), 255),
                    width=max(5, int(round(12 * s))),
                )

            num_str = str(max(1, int(timer_value)))
            nbbox = draw.textbbox((0, 0), num_str, font=self.timer_font)
            nw = nbbox[2] - nbbox[0]
            nh = nbbox[3] - nbbox[1]
            draw.text(
                (cx - nw / 2 - nbbox[0], cy - nh / 2 - nbbox[1]),
                num_str,
                font=self.timer_font,
                fill=hex_to_rgba(self.colors.get("timer_color", "#38BDF8"), 255),
            )

            if not self.is_landscape:
                caption = "ভাবুন..." if is_bengali else "Think..."
                cw = measure_text_width(draw, caption, self.label_font)
                draw.text(
                    (cx - cw / 2, cy + radius + int(round(20 * s))),
                    caption,
                    font=self.label_font,
                    fill=hex_to_rgba(self.colors.get("option_text", "#E2E8F0"), 190),
                )

        return np.array(canvas.convert("RGB"), dtype=np.uint8)


# ---------------------------------------------------------------------------
# Neural Voiceover Generation (edge-tts)
# ---------------------------------------------------------------------------
VOICE_FALLBACKS: Dict[str, List[str]] = {
    "bn-BD-PradeepNeural": ["bn-IN-BashkarNeural"],
    "bn-BD-NabanitaNeural": ["bn-IN-TanishaaNeural"],
}


async def _synthesize_tts_clip(text: str, voice: str, rate: str, pitch: str, out_path: Path) -> str:
    """Generate a single neural TTS audio file using Microsoft Edge TTS with graceful fallback."""
    candidates = [voice] + VOICE_FALLBACKS.get(voice, [])
    last_exc: Optional[Exception] = None
    for candidate in candidates:
        try:
            communicate = edge_tts.Communicate(text=text, voice=candidate, rate=rate, pitch=pitch)
            await communicate.save(str(out_path))
            if out_path.exists() and out_path.stat().st_size > 128:
                return candidate
        except Exception as exc:
            last_exc = exc
            print(f"[TTS] Warning: '{candidate}' failed ({exc}), trying fallback...")
    raise RuntimeError(f"All TTS voice candidates failed for '{voice}': {last_exc}")


def _find_custom_voice_clip(custom_dir: Path, stem: str) -> Optional[Path]:
    """Return an uploaded/edited voice clip in assets/custom_voice/ if present."""
    for ext in (".wav", ".mp3", ".m4a", ".ogg"):
        candidate = custom_dir / f"{stem}{ext}"
        if candidate.is_file() and candidate.stat().st_size > 128:
            return candidate
    return None


def generate_question_audio(
    question_data: Dict[str, Any],
    q_idx: int,
    temp_dir: Path,
    voice_cfg: Dict[str, Any],
    custom_voice_dir: Optional[Path] = None,
) -> Tuple[Path, List[Path], Path]:
    """Use uploaded clips in assets/custom_voice/ if available, else synthesize via Edge TTS."""
    effective_voice = dict(voice_cfg or {})
    q_voice_override = question_data.get("voice")
    if isinstance(q_voice_override, dict):
        for k in ("provider", "name", "rate", "pitch"):
            if q_voice_override.get(k):
                effective_voice[k] = q_voice_override[k]

    voice_name = str(effective_voice.get("name", "bn-BD-PradeepNeural"))
    rate = str(effective_voice.get("rate", "+0%"))
    pitch = str(effective_voice.get("pitch", "+0Hz"))

    is_bengali = contains_bengali(question_data.get("question", "")) or voice_name.lower().startswith("bn-")
    options = list(question_data.get("options", []))
    labels = get_option_labels(is_bengali, len(options))
    correct_idx = max(0, min(len(options) - 1, int(question_data.get("correct_index", 0))))
    correct_answer = str(question_data.get("correct_answer", "")).strip() or options[correct_idx]
    answer_spoken = (
        f"সঠিক উত্তর, {labels[correct_idx]}, {correct_answer}"
        if is_bengali
        else f"The correct answer is {labels[correct_idx]}, {correct_answer}"
    )

    q_path = temp_dir / f"q_{q_idx}_question.mp3"
    ans_path = temp_dir / f"q_{q_idx}_answer.mp3"
    opt_paths: List[Path] = [temp_dir / f"q_{q_idx}_opt_{oi}.mp3" for oi in range(len(options))]

    planned: List[Tuple[str, str, Path]] = [(f"q_{q_idx}_question", str(question_data["question"]), q_path)]
    for oi, opt_text in enumerate(options):
        planned.append((f"q_{q_idx}_opt_{oi}", f"{labels[oi]}, {opt_text}", opt_paths[oi]))
    planned.append((f"q_{q_idx}_answer", answer_spoken, ans_path))

    # Substitute any uploaded custom audio slices placed in assets/custom_voice/
    missing_tts: List[Tuple[str, Path]] = []
    final_paths: Dict[str, Path] = {}
    for stem, text, target in planned:
        custom_clip = _find_custom_voice_clip(custom_voice_dir, stem) if custom_voice_dir else None
        if custom_clip is not None:
            print(f"[Voice] Using uploaded clip for {stem}: {custom_clip.name}")
            final_paths[stem] = custom_clip
        else:
            final_paths[stem] = target
            missing_tts.append((text, target))

    if missing_tts:
        async def _run_missing_edge() -> None:
            print(f"[TTS] Generating voiceover for Q{q_idx + 1} ({voice_name}, rate={rate}, pitch={pitch}) ...")
            used = await _synthesize_tts_clip(missing_tts[0][0], voice_name, rate, pitch, missing_tts[0][1])
            if used != voice_name:
                print(f"[TTS] Using fallback voice: {used}")
            for text, out_path in missing_tts[1:]:
                await _synthesize_tts_clip(text, used, rate, pitch, out_path)

        asyncio.run(_run_missing_edge())

    resolved_opts = [final_paths[f"q_{q_idx}_opt_{oi}"] for oi in range(len(options))]
    return final_paths[f"q_{q_idx}_question"], resolved_opts, final_paths[f"q_{q_idx}_answer"]


# ---------------------------------------------------------------------------
# Slide Transition Builder
# ---------------------------------------------------------------------------
def build_slide_transition_clip(
    from_frame: np.ndarray,
    to_frame: np.ndarray,
    duration: float,
    fps: int,
) -> VideoClip:
    """Create a silky horizontal slide clip with parallax dim and soft edge shadow."""
    height, width = from_frame.shape[:2]
    shadow_w = max(18, int(round(width * 0.055)))
    # Precompute 0..1 horizontal shadow ramp once for fast per-frame compositing
    shadow_ramp = np.linspace(1.0, 0.58, shadow_w, dtype=np.float32).reshape(1, shadow_w, 1)

    def make_frame(t: float) -> np.ndarray:
        raw_p = max(0.0, min(1.0, t / max(duration, 1e-6)))
        # Smooth ease-in-out quartic curve
        if raw_p < 0.5:
            eased = 8.0 * (raw_p ** 4)
        else:
            eased = 1.0 - ((-2.0 * raw_p + 2.0) ** 4) / 2.0
        shift = int(round(eased * width))
        if shift <= 0:
            return from_frame
        if shift >= width:
            return to_frame

        in_x = width - shift
        out_offset = int(round(shift * 0.35))
        dim_factor = float(1.0 - 0.34 * eased)

        combined = np.empty_like(from_frame)
        # Outgoing frame glides left with gentle parallax and dim
        bg_visible = from_frame[:, out_offset : out_offset + in_x, :]
        if bg_visible.shape[1] < in_x:
            combined[:, : bg_visible.shape[1], :] = np.clip(
                bg_visible.astype(np.float32) * dim_factor, 0, 255
            ).astype(np.uint8)
            combined[:, bg_visible.shape[1] : in_x, :] = (9, 13, 24)
        else:
            combined[:, :in_x, :] = np.clip(
                bg_visible.astype(np.float32) * dim_factor, 0, 255
            ).astype(np.uint8)

        # Fast soft edge shadow right before the incoming slide
        s_len = min(shadow_w, in_x)
        if s_len > 0:
            strength = math.sin(raw_p * math.pi)
            ramp = 1.0 - (1.0 - shadow_ramp[:, -s_len:, :]) * strength
            combined[:, in_x - s_len : in_x, :] = np.clip(
                combined[:, in_x - s_len : in_x, :].astype(np.float32) * ramp, 0, 255
            ).astype(np.uint8)

        # Incoming frame glides smoothly in from the right edge
        combined[:, in_x:, :] = to_frame[:, : width - in_x, :]
        return combined

    clip = VideoClip(make_frame, duration=duration)
    return mp_with_fps(clip, fps)


# ---------------------------------------------------------------------------
# Timeline & Video Assembly
# ---------------------------------------------------------------------------
def build_question_segment(
    renderer: ReelFrameRenderer,
    headline: str,
    question_data: Dict[str, Any],
    q_idx: int,
    total_questions: int,
    q_audio_path: Path,
    opt_audio_paths: List[Path],
    ans_audio_path: Path,
    sfx_paths: Dict[str, Path],
    timing_cfg: Dict[str, Any],
    fps: int,
) -> Tuple[VideoClip, np.ndarray, np.ndarray, List[AudioFileClip]]:
    """
    Build one complete animated question segment with tightly synced audio.
    Returns (video_clip, first_frame, last_frame, opened_audio_clips).
    """
    pause_after_q = max(0.0, float(timing_cfg.get("pause_after_question", 0.45)))
    pause_between_opts = max(0.0, float(timing_cfg.get("pause_between_options", 0.28)))
    timer_seconds = max(1, int(timing_cfg.get("timer_seconds", 5)))
    reveal_duration = max(0.5, float(timing_cfg.get("reveal_duration", 2.2)))

    opened_clips: List[AudioFileClip] = []
    audio_tracks: List[Any] = []
    video_segments: List[VideoClip] = []

    cursor = 0.0

    # --- Phase 1: Question Reading (Question Card Glows) ---
    q_audio = AudioFileClip(str(q_audio_path))
    opened_clips.append(q_audio)
    q_dur = max(0.5, float(q_audio.duration))
    q_total_dur = q_dur + pause_after_q

    q_frame = renderer.render_frame(
        headline=headline,
        question_data=question_data,
        question_index=q_idx,
        total_questions=total_questions,
        active_element="question",
    )
    first_frame = q_frame
    q_clip = mp_with_fps(mp_with_duration(ImageClip(q_frame), q_total_dur), fps)
    video_segments.append(q_clip)
    audio_tracks.append(mp_with_start(q_audio, cursor))
    cursor += q_total_dur

    # --- Phase 2: Option Reading (Glow Moves Strictly to Active Option) ---
    for opt_idx, opt_path in enumerate(opt_audio_paths):
        # Play soft switch pop when moving to each option
        switch_sfx = mp_with_volume(AudioFileClip(str(sfx_paths["switch"])), 0.55)
        opened_clips.append(switch_sfx)
        audio_tracks.append(mp_with_start(switch_sfx, cursor))

        opt_audio = AudioFileClip(str(opt_path))
        opened_clips.append(opt_audio)
        opt_dur = max(0.35, float(opt_audio.duration))
        opt_total_dur = opt_dur + pause_between_opts

        opt_frame = renderer.render_frame(
            headline=headline,
            question_data=question_data,
            question_index=q_idx,
            total_questions=total_questions,
            active_element="option",
            active_option_index=opt_idx,
        )
        opt_clip = mp_with_fps(mp_with_duration(ImageClip(opt_frame), opt_total_dur), fps)
        video_segments.append(opt_clip)
        audio_tracks.append(mp_with_start(opt_audio, cursor))
        cursor += opt_total_dur

    # --- Phase 3: Countdown Timer (No Card Glow, Smooth Progress Arc + Tick SFX) ---
    def make_countdown_frame(t: float) -> np.ndarray:
        remaining = max(0.0, timer_seconds - t)
        display_num = max(1, min(timer_seconds, int(math.ceil(remaining))))
        fraction = remaining / float(timer_seconds)
        return renderer.render_frame(
            headline=headline,
            question_data=question_data,
            question_index=q_idx,
            total_questions=total_questions,
            active_element="countdown",
            timer_value=display_num,
            timer_total=timer_seconds,
            timer_fraction=fraction,
        )

    countdown_clip = mp_with_fps(VideoClip(make_countdown_frame, duration=float(timer_seconds)), fps)
    video_segments.append(countdown_clip)

    for sec in range(timer_seconds):
        tick_sfx = mp_with_volume(AudioFileClip(str(sfx_paths["tick"])), 0.65)
        opened_clips.append(tick_sfx)
        audio_tracks.append(mp_with_start(tick_sfx, cursor + sec))
    cursor += float(timer_seconds)

    # --- Phase 4: Answer Reveal (Correct Option Card Glows + Chime + Spoken Answer + Badge) ---
    correct_sfx = mp_with_volume(AudioFileClip(str(sfx_paths["correct"])), 0.80)
    opened_clips.append(correct_sfx)
    audio_tracks.append(mp_with_start(correct_sfx, cursor))

    ans_audio = AudioFileClip(str(ans_audio_path))
    opened_clips.append(ans_audio)
    ans_lead_in = 0.25
    ans_dur = max(0.5, float(ans_audio.duration))
    audio_tracks.append(mp_with_start(ans_audio, cursor + ans_lead_in))
    reveal_total_dur = max(reveal_duration, ans_lead_in + ans_dur + 0.45)

    reveal_frame = renderer.render_frame(
        headline=headline,
        question_data=question_data,
        question_index=q_idx,
        total_questions=total_questions,
        active_element="reveal",
        show_reveal=True,
    )
    last_frame = reveal_frame
    reveal_clip = mp_with_fps(mp_with_duration(ImageClip(reveal_frame), reveal_total_dur), fps)
    video_segments.append(reveal_clip)
    cursor += reveal_total_dur

    seg_video = concatenate_videoclips(video_segments, method="compose")
    seg_audio = CompositeAudioClip(audio_tracks)
    seg_video = mp_with_audio(seg_video, seg_audio)
    seg_video = mp_with_duration(seg_video, cursor)

    return seg_video, first_frame, last_frame, opened_clips


# ---------------------------------------------------------------------------
# Config & Questions Loading
# ---------------------------------------------------------------------------
def load_json_file(path: Path, label: str) -> Dict[str, Any]:
    """Load and parse a UTF-8 JSON file with helpful error output."""
    if not path.is_file():
        raise SystemExit(f"Error: {label} file not found at '{path}'.")
    try:
        with path.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
        if not isinstance(data, dict):
            raise ValueError(f"{label} root must be a JSON object.")
        return data
    except Exception as exc:
        raise SystemExit(f"Error reading {label} ('{path}'): {exc}") from exc


def validate_questions(questions_data: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Validate MCQ entries before starting TTS generation."""
    questions = questions_data.get("questions")
    if not isinstance(questions, list) or not questions:
        raise SystemExit("Error: 'questions.json' must contain a non-empty 'questions' array.")

    cleaned: List[Dict[str, Any]] = []
    for idx, item in enumerate(questions):
        if not isinstance(item, dict):
            raise SystemExit(f"Error: question #{idx + 1} must be an object.")
        q_text = str(item.get("question", "")).strip()
        options = item.get("options")
        if not q_text:
            raise SystemExit(f"Error: question #{idx + 1} is missing 'question' text.")
        if not isinstance(options, list) or len(options) < 2:
            raise SystemExit(f"Error: question #{idx + 1} must have at least 2 options.")
        options_str = [str(opt).strip() for opt in options]
        correct_idx = int(item.get("correct_index", 0))
        if correct_idx < 0 or correct_idx >= len(options_str):
            raise SystemExit(
                f"Error: question #{idx + 1} has invalid correct_index={correct_idx} "
                f"(valid range: 0..{len(options_str) - 1})."
            )
        correct_answer = str(item.get("correct_answer", "")).strip() or options_str[correct_idx]
        cleaned_item: Dict[str, Any] = {
            "question": q_text,
            "options": options_str,
            "correct_index": correct_idx,
            "correct_answer": correct_answer,
        }
        if isinstance(item.get("layout"), dict):
            cleaned_item["layout"] = dict(item["layout"])
        if isinstance(item.get("voice"), dict):
            cleaned_item["voice"] = dict(item["voice"])
        cleaned.append(cleaned_item)
    return cleaned


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert an MCQ JSON file into a 1080x1920 vertical Facebook Reels MP4."
    )
    parser.add_argument("--config", default="config.json", help="Path to config.json")
    parser.add_argument("--questions", default="questions.json", help="Path to questions.json")
    parser.add_argument("--output", default="", help="Optional override for output MP4 path")
    parser.add_argument("--sfx-dir", default="assets/sfx", help="Directory for SFX WAV files")
    parser.add_argument(
        "--generate-sfx-only",
        action="store_true",
        help="Synthesize default SFX WAV files in assets/sfx/ and exit",
    )
    parser.add_argument(
        "--keep-temp",
        action="store_true",
        help="Keep temporary TTS audio files instead of deleting them",
    )
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Entry Point
# ---------------------------------------------------------------------------
def main() -> None:
    args = parse_args()
    sfx_paths = ensure_sfx_files(Path(args.sfx_dir))
    if args.generate_sfx_only:
        print("[Done] Sound effects are ready in:", args.sfx_dir)
        return

    config = load_json_file(Path(args.config), "config.json")
    questions_payload = load_json_file(Path(args.questions), "questions.json")
    questions = validate_questions(questions_payload)

    video_cfg = config.get("video", {})
    voice_cfg = config.get("voice", {})
    timing_cfg = config.get("timing", {})
    font_cfg = config.get("font", {})

    fps = max(1, int(video_cfg.get("fps", 30)))
    slide_duration = max(0.0, float(timing_cfg.get("slide_duration", 0.48)))
    headline = (
        str(questions_payload.get("headline", "")).strip()
        or str(config.get("headline", "")).strip()
        or "MCQ Quiz"
    )
    output_path = Path(args.output or video_cfg.get("output_file", "output/mcq_reel.mp4"))
    output_path.parent.mkdir(parents=True, exist_ok=True)

    prefer_bengali = contains_bengali(headline) or any(
        contains_bengali(q["question"]) for q in questions
    ) or str(voice_cfg.get("name", "")).lower().startswith("bn-")

    font_path = resolve_font_path(str(font_cfg.get("path", "")).strip(), prefer_bengali)
    renderer = ReelFrameRenderer(config=config, font_path=font_path)

    temp_root = Path(tempfile.mkdtemp(prefix="mcq_reel_tts_"))
    all_opened_audio: List[AudioFileClip] = []
    final_clips: List[VideoClip] = []
    final_video: Optional[VideoClip] = None

    print(f"[Pipeline] MoviePy {'2.x' if MOVIEPY_V2 else '1.x'} detected")
    print(f"[Pipeline] Rendering {len(questions)} question(s) at {renderer.width}x{renderer.height} @ {fps} FPS")

    custom_voice_dir = Path("assets/custom_voice")
    if custom_voice_dir.is_dir():
        print(f"[Voice] Checking uploaded clips in {custom_voice_dir} ...")

    try:
        segments_meta: List[Tuple[VideoClip, np.ndarray, np.ndarray]] = []
        for idx, q_data in enumerate(questions):
            q_audio, opt_audios, ans_audio = generate_question_audio(
                q_data, idx, temp_root, voice_cfg, custom_voice_dir=custom_voice_dir
            )
            seg_clip, first_frame, last_frame, opened = build_question_segment(
                renderer=renderer,
                headline=headline,
                question_data=q_data,
                q_idx=idx,
                total_questions=len(questions),
                q_audio_path=q_audio,
                opt_audio_paths=opt_audios,
                ans_audio_path=ans_audio,
                sfx_paths=sfx_paths,
                timing_cfg=timing_cfg,
                fps=fps,
            )
            all_opened_audio.extend(opened)
            segments_meta.append((seg_clip, first_frame, last_frame))

        # Stitch segments together with smooth horizontal slide transitions
        for idx, (seg_clip, first_frame, last_frame) in enumerate(segments_meta):
            final_clips.append(seg_clip)
            if idx < len(segments_meta) - 1 and slide_duration > 0.0:
                next_first_frame = segments_meta[idx + 1][1]
                slide_clip = build_slide_transition_clip(
                    from_frame=last_frame,
                    to_frame=next_first_frame,
                    duration=slide_duration,
                    fps=fps,
                )
                # Play soft switch whoosh on slide transition
                slide_sfx = mp_with_volume(AudioFileClip(str(sfx_paths["switch"])), 0.45)
                all_opened_audio.append(slide_sfx)
                slide_clip = mp_with_audio(slide_clip, mp_with_start(slide_sfx, 0.0))
                final_clips.append(slide_clip)

        final_video = concatenate_videoclips(final_clips, method="compose")

        print(f"[Encode] Exporting MP4 to '{output_path}' (libx264 + aac) ...")
        final_video.write_videofile(
            str(output_path),
            fps=fps,
            codec="libx264",
            audio_codec="aac",
            pixel_format="yuv420p",
            preset="medium",
            ffmpeg_params=["-movflags", "+faststart"],
        )
        print(f"[Done] Video saved successfully: {output_path.resolve()}")
    finally:
        mp_close(final_video)
        for clip in final_clips:
            mp_close(clip)
        for aclip in all_opened_audio:
            mp_close(aclip)
        if not args.keep_temp and temp_root.exists():
            shutil.rmtree(temp_root, ignore_errors=True)
        elif args.keep_temp:
            print(f"[Temp] Kept temporary TTS files in: {temp_root}")


if __name__ == "__main__":
    main()
