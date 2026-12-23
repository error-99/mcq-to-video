#!/usr/bin/env python3
"""
MCQ Reel Studio — Standalone Backend Render Worker (FastAPI)

Features:
- Accepts project ZIP bundles up to 2 GB (streamed directly to disk) via:
  1. HTTP Upload: POST /api/render/upload-zip
  2. Folder Drop Inbox: drop any .zip into backend/inbox/
  3. Telegram Bot Inbox: send/share any .zip to your bot (ENABLE_TELEGRAM_INBOX=true)
- Safely extracts ZIP bundles with strict zip-slip and entry limits.
- Renders smooth H.264/AAC MP4 videos via FFmpeg (with xfade slide transitions,
  synthesized SFX, uploaded voice slices, and Edge TTS synthesis fallback).
- Permanently saves every rendered MP4 in backend/output/ (listed at GET /api/render/saved).
- Sends finished MP4s to Telegram Bot using either the standard Bot API or a
  self-hosted Local Telegram Bot API Server (TELEGRAM_LOCAL_API_URL) for up to 2 GB videos!
- Posts completion events to an optional callback webhook URL.
"""

from __future__ import annotations

import asyncio
import html
import ipaddress
import json
import math
import os
import pathlib
import re
import secrets
import shutil
import struct
import subprocess
import tempfile
import threading
import time
import wave
import zipfile
from collections import deque
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

import requests
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse

# ---------------------------------------------------------------------------
# App & Runtime Configuration (All Secrets Strictly Server-Side Env Vars)
# ---------------------------------------------------------------------------
BASE_DIR = pathlib.Path(__file__).resolve().parent


def _load_dotenv_files() -> List[str]:
    """Load backend/.env (and project-root .env) without extra dependencies.

    Real environment variables always win. This matters for the Local Bot
    API: putting TELEGRAM_LOCAL_API_URL in backend/.env previously did
    nothing, so the bot silently stayed on the cloud API (20 MB download /
    50 MB upload limits) even after a local telegram-bot-api was added.
    """
    loaded: List[str] = []
    for env_path in (BASE_DIR / ".env", BASE_DIR.parent / ".env", pathlib.Path.cwd() / ".env"):
        try:
            resolved = env_path.resolve()
        except Exception:
            continue
        if str(resolved) in loaded or not resolved.is_file():
            continue
        try:
            lines = resolved.read_text(encoding="utf-8").splitlines()
        except Exception:
            continue
        loaded.append(str(resolved))
        for raw_line in lines:
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("export "):
                line = line[len("export ") :].lstrip()
            if "=" not in line:
                continue
            key, _, value = line.partition("=")
            key = key.strip()
            value = value.strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
                value = value[1:-1]
            if key and key not in os.environ:
                os.environ[key] = value
    return loaded


ENV_FILES_LOADED = _load_dotenv_files()


def _env_first(*names: str) -> str:
    for name in names:
        value = os.getenv(name, "").strip()
        if value:
            return value
    return ""


def _normalize_local_api_url(raw: str) -> str:
    """Accept 127.0.0.1:8081, http://127.0.0.1:8081, .../bot, trailing /."""
    text = str(raw or "").strip().strip('"').strip("'").rstrip("/")
    if not text:
        return ""
    if "://" not in text:
        text = f"http://{text}"
    parsed = urlparse(text)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        return ""
    path = parsed.path.rstrip("/")
    # Users sometimes paste the full bot endpoint; keep only the server base.
    for suffix in ("/bot",):
        if path.endswith(suffix):
            path = path[: -len(suffix)]
    if "/bot" in path:
        path = path.split("/bot")[0]
    return f"{parsed.scheme}://{parsed.netloc}{path}".rstrip("/")


OUTPUT_DIR = pathlib.Path(os.getenv("OUTPUT_DIR") or (BASE_DIR / "output")).resolve()
INBOX_DIR = pathlib.Path(os.getenv("INBOX_DIR") or (BASE_DIR / "inbox")).resolve()
PROCESSED_DIR = pathlib.Path(os.getenv("PROCESSED_DIR") or (BASE_DIR / "processed")).resolve()
WORK_ROOT = pathlib.Path(tempfile.gettempdir()) / "mcq-reel-backend-worker"

for _d in (OUTPUT_DIR, INBOX_DIR, PROCESSED_DIR, WORK_ROOT):
    _d.mkdir(parents=True, exist_ok=True)

START_TIME = time.time()
MAX_UPLOAD_MB = max(50, int(os.getenv("MAX_UPLOAD_MB", "2048") or "2048"))
MAX_ZIP_BYTES = MAX_UPLOAD_MB * 1024 * 1024
MAX_EXTRACTED_BYTES = max(MAX_ZIP_BYTES * 2, 250 * 1024 * 1024)
MAX_ZIP_ENTRIES = 1200
MAX_JOB_HISTORY = 100

TELEGRAM_BOT_TOKEN = _env_first("TELEGRAM_BOT_TOKEN", "TELEGRAM_TOKEN", "BOT_TOKEN")
TELEGRAM_DEFAULT_CHAT_ID = _env_first("TELEGRAM_CHAT_ID", "TELEGRAM_DEFAULT_CHAT_ID")
TELEGRAM_LOCAL_API_URL = _normalize_local_api_url(
    _env_first(
        "TELEGRAM_LOCAL_API_URL",
        "TELEGRAM_LOCAL_BOT_API_URL",
        "LOCAL_BOT_API_URL",
        "TELEGRAM_API_URL",
        "TELEGRAM_BOT_API_URL",
    )
)
# Shared folder where a Local Bot API server (e.g. in Docker) stores files,
# if it is not the same filesystem path this backend sees.
TELEGRAM_LOCAL_FILES_DIR = _env_first(
    "TELEGRAM_LOCAL_FILES_DIR", "TELEGRAM_BOT_API_FILES_DIR", "LOCAL_BOT_API_FILES_DIR"
)
ENABLE_TELEGRAM_INBOX = _env_first("ENABLE_TELEGRAM_INBOX", "TELEGRAM_INBOX").lower() in (
    "1",
    "true",
    "yes",
    "on",
)

app = FastAPI(title="MCQ Reel Studio Backend", version="2.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# In-Memory Queue & Job State
# ---------------------------------------------------------------------------
_state_lock = threading.Lock()
_jobs: Dict[str, Dict[str, Any]] = {}
_job_payloads: Dict[str, Dict[str, Any]] = {}
_queue: deque[str] = deque()
_recent_callbacks: deque[Dict[str, Any]] = deque(maxlen=20)
_active_job_id: Optional[str] = None
_threads_started = False


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _get_telegram_api_base() -> str:
    """Local Bot API base URL if configured (env or backend/.env), else cloud."""
    return TELEGRAM_LOCAL_API_URL or "https://api.telegram.org"


def _telegram_is_local_api() -> bool:
    return bool(TELEGRAM_LOCAL_API_URL)


def _telegram_limits_mb() -> Dict[str, int]:
    """Cloud Bot API: 20 MB download / 50 MB upload. Local Bot API: 2 GB."""
    if _telegram_is_local_api():
        return {"download": 2000, "upload": 2000}
    return {"download": 20, "upload": 50}


_telegram_status_cache: Dict[str, Any] = {"at": 0.0, "value": None}


def _telegram_api_status() -> Dict[str, Any]:
    """Cached getMe check so the frontend can show if the local API works."""
    now = time.time()
    cached = _telegram_status_cache.get("value")
    if cached is not None and now - float(_telegram_status_cache.get("at") or 0) < 30:
        return cached
    api_base = _get_telegram_api_base()
    parsed = urlparse(api_base)
    status: Dict[str, Any] = {
        "apiBase": f"{parsed.scheme}://{parsed.netloc}",
        "localApi": _telegram_is_local_api(),
        "reachable": None,
        "botUsername": None,
        "error": None,
        "maxDownloadMb": _telegram_limits_mb()["download"],
        "maxUploadMb": _telegram_limits_mb()["upload"],
        "envFilesLoaded": [pathlib.Path(p).name for p in ENV_FILES_LOADED],
    }
    if TELEGRAM_BOT_TOKEN:
        try:
            resp = requests.get(
                f"{api_base}/bot{TELEGRAM_BOT_TOKEN}/getMe", timeout=4
            )
            body = (
                resp.json()
                if resp.headers.get("content-type", "").startswith("application/json")
                else {}
            )
            if resp.ok and body.get("ok"):
                status["reachable"] = True
                status["botUsername"] = (body.get("result") or {}).get("username")
            else:
                status["reachable"] = False
                status["error"] = str(
                    body.get("description") or f"Telegram HTTP {resp.status_code}"
                )[:300]
        except Exception as exc:
            status["reachable"] = False
            status["error"] = str(exc)[:300]
    _telegram_status_cache["at"] = now
    _telegram_status_cache["value"] = status
    return status


def _is_safe_callback_url(raw: Any) -> Optional[str]:
    """Allow http/https callback URLs while blocking cloud metadata link-local addresses."""
    text = str(raw or "").strip()
    if not text:
        return None
    try:
        parsed = urlparse(text)
        if parsed.scheme not in ("http", "https") or not parsed.netloc or not parsed.hostname:
            return None
        host = parsed.hostname.lower()
        if host in ("169.254.169.254", "metadata.google.internal"):
            return None
        try:
            ip = ipaddress.ip_address(host)
            if ip.is_link_local or ip.is_multicast:
                return None
        except ValueError:
            pass
        return text
    except Exception:
        return None


def _sanitize_voice(raw: Any) -> str:
    val = str(raw or "bn-BD-PradeepNeural").strip()
    return (
        val
        if re.fullmatch(r"[a-zA-Z]{2,3}-[a-zA-Z]{2,4}-[a-zA-Z0-9]+", val)
        else "bn-BD-PradeepNeural"
    )


def _sanitize_rate(raw: Any) -> str:
    val = str(raw or "+0%").strip()
    return val if re.fullmatch(r"[+-]?\d{1,3}%", val) else "+0%"


def _sanitize_pitch(raw: Any) -> str:
    val = str(raw or "+0Hz").strip()
    return val if re.fullmatch(r"[+-]?\d{1,3}Hz", val, flags=re.IGNORECASE) else "+0Hz"


def _safe_download_name(title: str, width: int, height: int) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")[:36] or "mcq-reel"
    return f"{slug}-{width}x{height}.mp4"


def _ffmpeg_available() -> bool:
    return shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None


def _run_cmd(args: List[str]) -> str:
    proc = subprocess.run(args, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout or "")[-600:].strip()
        raise RuntimeError(f"{args[0]} exited with code {proc.returncode}: {tail}")
    return proc.stdout


def _probe_duration(file_path: pathlib.Path) -> float:
    try:
        out = _run_cmd(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                str(file_path),
            ]
        )
        val = float(out.strip())
        return val if math.isfinite(val) and val > 0 else 0.0
    except Exception:
        return 0.0


def _read_memory_mb() -> tuple[int, int]:
    try:
        info: Dict[str, int] = {}
        with open("/proc/meminfo", "r", encoding="utf-8") as fh:
            for line in fh:
                parts = line.split()
                if len(parts) >= 2:
                    info[parts[0].rstrip(":")] = int(parts[1])
        total_mb = info.get("MemTotal", 0) // 1024
        avail_mb = info.get("MemAvailable", info.get("MemFree", 0)) // 1024
        return max(0, total_mb - avail_mb), total_mb
    except Exception:
        return 0, 0


# ---------------------------------------------------------------------------
# Safe ZIP Extraction (Zip-Slip & Bomb Protection)
# ---------------------------------------------------------------------------
def safe_extract_zip(zip_path: pathlib.Path, dest_dir: pathlib.Path) -> None:
    dest = dest_dir.resolve()
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        members = zf.infolist()
        if len(members) > MAX_ZIP_ENTRIES:
            raise ValueError("Too many files inside ZIP bundle.")
        total_size = 0
        for info in members:
            total_size += info.file_size
            if total_size > MAX_EXTRACTED_BYTES:
                raise ValueError("Extracted ZIP size exceeds server limit.")
            target = (dest / info.filename).resolve()
            if not str(target).startswith(str(dest) + os.sep) and target != dest:
                raise ValueError(f"Blocked unsafe ZIP entry path: {info.filename}")
            if info.is_dir():
                target.mkdir(parents=True, exist_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(info, "r") as src, open(target, "wb") as out:
                    shutil.copyfileobj(src, out)


def resolve_bundle_file(base_dir: pathlib.Path, rel_path: str) -> Optional[pathlib.Path]:
    clean = str(rel_path or "").lstrip("/\\")
    if not clean or ".." in pathlib.PurePath(clean).parts:
        return None
    base = base_dir.resolve()
    full = (base / clean).resolve()
    if not str(full).startswith(str(base) + os.sep):
        return None
    return full if full.is_file() else None


# ---------------------------------------------------------------------------
# Built-in SFX Synthesis (switch.wav, tick.wav, correct.wav)
# ---------------------------------------------------------------------------
def _write_wav(path: pathlib.Path, samples: List[float], sr: int = 44100) -> None:
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        frames = bytearray()
        for s in samples:
            c = max(-1.0, min(1.0, s))
            frames.extend(struct.pack("<h", int(c * 32767.0)))
        wf.writeframes(bytes(frames))


def generate_sfx_files(work_dir: pathlib.Path) -> Dict[str, pathlib.Path]:
    sr = 44100
    sw_samples = [
        math.sin(2 * math.pi * (520 + 260 * math.exp(-(i / sr) * 28)) * (i / sr))
        * math.sin(min(1.0, (i / sr) / 0.01) * (math.pi / 2))
        * math.exp(-(i / sr) * 26)
        * 0.36
        for i in range(int(sr * 0.12))
    ]
    sw_path = work_dir / "sfx_switch.wav"
    _write_wav(sw_path, sw_samples, sr)

    tk_samples = [
        (
            math.sin(2 * math.pi * 1050 * (i / sr))
            + 0.45 * math.sin(2 * math.pi * 2100 * (i / sr))
        )
        * math.exp(-(i / sr) * 60)
        * 0.35
        for i in range(int(sr * 0.09))
    ]
    tk_path = work_dir / "sfx_tick.wav"
    _write_wav(tk_path, tk_samples, sr)

    cr_samples: List[float] = []
    for i in range(int(sr * 0.65)):
        t = i / sr
        val = (
            math.sin(2 * math.pi * 587.33 * t)
            + 0.25 * math.sin(2 * math.pi * 1174.66 * t)
        ) * math.exp(-t * 5.2)
        if t >= 0.14:
            dt = t - 0.14
            val += (
                math.sin(2 * math.pi * 880 * dt)
                + 0.2 * math.sin(2 * math.pi * 1760 * dt)
            ) * math.exp(-dt * 4.5)
        cr_samples.append(val * 0.32)
    cr_path = work_dir / "sfx_correct.wav"
    _write_wav(cr_path, cr_samples, sr)

    return {"switch": sw_path, "tick": tk_path, "correct": cr_path}


# ---------------------------------------------------------------------------
# Optional Edge TTS Synthesis
# ---------------------------------------------------------------------------
def _synthesize_edge_tts_sync(
    text: str, voice: str, rate: str, pitch: str, out_path: pathlib.Path
) -> bool:
    try:
        import edge_tts  # type: ignore
    except ImportError:
        return False

    fallbacks = {
        "bn-BD-PradeepNeural": ["bn-IN-BashkarNeural"],
        "bn-BD-NabanitaNeural": ["bn-IN-TanishaaNeural"],
    }
    candidates = [voice] + fallbacks.get(voice, [])

    async def _run() -> bool:
        for cand in candidates:
            try:
                comm = edge_tts.Communicate(text=text, voice=cand, rate=rate, pitch=pitch)
                await comm.save(str(out_path))
                if out_path.is_file() and out_path.stat().st_size > 128:
                    return True
            except Exception:
                continue
        return False

    try:
        return asyncio.run(_run())
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Telegram Bot Delivery & 2 GB Local Bot API Support
# ---------------------------------------------------------------------------
def send_mp4_to_telegram(
    mp4_path: pathlib.Path,
    job: Dict[str, Any],
    chat_id_override: Optional[str] = None,
) -> tuple[str, str]:
    token = TELEGRAM_BOT_TOKEN
    chat_id = (chat_id_override or TELEGRAM_DEFAULT_CHAT_ID).strip()
    if not token:
        return "skipped", "TELEGRAM_BOT_TOKEN not set on server environment."
    if not chat_id:
        return "skipped", "No Telegram Chat ID provided."

    api_base = _get_telegram_api_base()
    url = f"{api_base}/bot{token}/sendVideo"
    caption = (
        f"🎬 {job['title']}\n"
        f"❓ {job['questionCount']} questions · {job['width']}×{job['height']} · "
        f"{job['fps']}fps · {job['durationSec']:.1f}s"
        + (f"\n🔤 Font: {job['fontName']}" if job.get("fontName") else "")
        + f"\n💾 Saved on backend · Job {job['id']}"
    )

    file_size_mb = mp4_path.stat().st_size / (1024 * 1024)
    if api_base == "https://api.telegram.org" and file_size_mb > 49.5:
        return (
            "failed",
            f"Video is {file_size_mb:.1f} MB (exceeds 50 MB cloud limit). Set TELEGRAM_LOCAL_API_URL to your local Bot API server for up to 2 GB.",
        )

    try:
        with open(mp4_path, "rb") as fh:
            resp = requests.post(
                url,
                data={
                    "chat_id": chat_id,
                    "caption": caption,
                    "supports_streaming": "true",
                },
                files={"video": (job["downloadName"], fh, "video/mp4")},
                timeout=600,
            )
        body = (
            resp.json()
            if resp.headers.get("content-type", "").startswith("application/json")
            else {}
        )
        if not resp.ok or not body.get("ok"):
            return "failed", str(body.get("description") or f"Telegram HTTP {resp.status_code}")
        via = "local 2GB API" if api_base != "https://api.telegram.org" else "Telegram API"
        return "sent", f"Sent to chat {chat_id} via {via}"
    except Exception as exc:
        return "failed", str(exc)


def _tg_escape(value: Any) -> str:
    return html.escape(str(value or ""), quote=False)


def _format_bytes(size: Any) -> str:
    try:
        n = float(size or 0)
    except (TypeError, ValueError):
        n = 0
    if n <= 0:
        return "0 KB"
    if n < 1024 * 1024:
        return f"{n / 1024:.0f} KB"
    if n < 1024 * 1024 * 1024:
        return f"{n / (1024 * 1024):.2f} MB"
    return f"{n / (1024 * 1024 * 1024):.2f} GB"


def _progress_bar(pct: Any) -> str:
    filled = max(0, min(10, int(round(float(pct or 0) / 10))))
    return "▓" * filled + "░" * (10 - filled)


def _queue_position_of(job: Dict[str, Any]) -> int:
    with _state_lock:
        if job.get("status") == "queued":
            try:
                return list(_queue).index(job["id"]) + 1
            except ValueError:
                return int(job.get("_queuePosHint") or 1)
    return 0


def _job_telegram_text(job: Dict[str, Any], headline: str, note: str = "") -> str:
    """One nice, self-updating Telegram status card per render job."""
    source_label = {
        "telegram": "Telegram ZIP",
        "zip": "Frontend ZIP upload",
        "inbox": "Inbox ZIP",
        "json": "Render job",
    }.get(str(job.get("source") or ""), "Render job")
    lines = [
        headline,
        f"<b>{_tg_escape(job.get('title') or 'MCQ Reel')}</b>",
        f"❓ {job.get('questionCount') or 0} questions · "
        f"{job.get('width')}×{job.get('height')} · {job.get('fps')}fps",
    ]
    if job.get("fontName"):
        font_line = f"🔤 Font: <b>{_tg_escape(job['fontName'])}</b>"
        if job.get("fontFile"):
            font_line += f" (<code>{_tg_escape(job['fontFile'])}</code>)"
        lines.append(font_line)
    if job.get("zipSizeBytes"):
        lines.append(f"📦 ZIP: {_format_bytes(job['zipSizeBytes'])} · {source_label}")

    status = str(job.get("status") or "queued")
    if status == "queued":
        pos = _queue_position_of(job)
        ahead = pos - 1
        wait = "next up" if ahead == 0 else f"{ahead} job{'s' if ahead != 1 else ''} ahead"
        lines.append(f"⏳ <b>In queue — position #{pos}</b> ({wait})")
        lines.append("I will update this message when rendering starts.")
    elif status == "rendering":
        pct = int(job.get("progress") or 0)
        lines.append(f"🎬 <b>Rendering… {pct}%</b>")
        lines.append(f"{_progress_bar(pct)} {pct}%")
        if job.get("stage"):
            lines.append(_tg_escape(job["stage"]))
    elif status == "completed":
        lines.append("✅ <b>Render complete</b>")
        detail = f"⏱ {float(job.get('durationSec') or 0):.1f}s"
        if job.get("fileSizeBytes"):
            detail += f" · {_format_bytes(job['fileSizeBytes'])}"
        lines.append(detail)
        if job.get("telegramStatus") == "sent":
            lines.append("📤 Video sent above · 💾 saved on backend")
        elif job.get("telegramStatus") in ("failed", "skipped"):
            lines.append(
                f"⚠️ Saved on backend, Telegram delivery: "
                f"{_tg_escape(job.get('telegramNote') or job['telegramStatus'])}"
            )
        else:
            lines.append("💾 Saved on backend")
    elif status == "failed":
        lines.append("❌ <b>Render failed</b>")
        if job.get("error"):
            lines.append(_tg_escape(str(job["error"])[:500]))
        lines.append("Fix the ZIP and send it again, or check the backend logs.")
    if note:
        lines.append(_tg_escape(note))
    lines.append(f"🆔 <code>{_tg_escape(job.get('id'))}</code> · Send /queue to see the queue")
    return "\n".join(lines)


def _send_telegram_message(chat_id: str, text: str) -> Optional[int]:
    """Send an HTML Telegram message; return its message_id (or None)."""
    if not TELEGRAM_BOT_TOKEN or not chat_id:
        return None
    api_base = _get_telegram_api_base()
    try:
        resp = requests.post(
            f"{api_base}/bot{TELEGRAM_BOT_TOKEN}/sendMessage",
            json={
                "chat_id": chat_id,
                "text": text,
                "parse_mode": "HTML",
                "disable_web_page_preview": True,
            },
            timeout=15,
        )
        body = resp.json() if resp.headers.get("content-type", "").startswith("application/json") else {}
        if resp.ok and body.get("ok"):
            return int((body.get("result") or {}).get("message_id") or 0) or None
    except Exception:
        pass
    return None


def _edit_telegram_message(chat_id: str, message_id: int, text: str) -> bool:
    if not TELEGRAM_BOT_TOKEN or not chat_id or not message_id:
        return False
    api_base = _get_telegram_api_base()
    try:
        resp = requests.post(
            f"{api_base}/bot{TELEGRAM_BOT_TOKEN}/editMessageText",
            json={
                "chat_id": chat_id,
                "message_id": message_id,
                "text": text,
                "parse_mode": "HTML",
                "disable_web_page_preview": True,
            },
            timeout=15,
        )
        return bool(resp.ok)
    except Exception:
        return False


def _notify_job_telegram(job: Dict[str, Any], headline: str, note: str = "") -> None:
    """Send/edit this job's single Telegram status message (queue→render→done)."""
    chat_id = str(job.get("telegramChatId") or "").strip()
    if not TELEGRAM_BOT_TOKEN or not chat_id:
        return
    text = _job_telegram_text(job, headline, note)
    if job.get("_tgLastText") == text:
        return
    message_id = job.get("telegramMessageId")
    if message_id and _edit_telegram_message(chat_id, int(message_id), text):
        job["_tgLastText"] = text
        return
    sent_id = _send_telegram_message(chat_id, text)
    if sent_id:
        job["telegramMessageId"] = sent_id
        job["_tgLastText"] = text


def _notify_queue_positions() -> None:
    """Refresh waiting jobs' Telegram cards after the queue moves."""
    with _state_lock:
        queued = [_jobs[jid] for jid in list(_queue) if jid in _jobs]
    for waiting in queued:
        _notify_job_telegram(waiting, "⏳ <b>Waiting in render queue</b>")


def post_callback(callback_url: Optional[str], job_view: Dict[str, Any]) -> Optional[str]:
    safe_url = _is_safe_callback_url(callback_url)
    if not safe_url:
        return None
    try:
        resp = requests.post(
            safe_url,
            json={"event": "render.completed", "job": job_view},
            timeout=15,
        )
        return f"Delivered ({resp.status_code})" if resp.ok else f"HTTP {resp.status_code}"
    except Exception as exc:
        return f"Failed: {exc}"


# ---------------------------------------------------------------------------
# Queue Management & Shared Enqueue Helper
# ---------------------------------------------------------------------------
def _public_job_view(job: Dict[str, Any]) -> Dict[str, Any]:
    with _state_lock:
        try:
            q_pos = list(_queue).index(job["id"]) + 1 if job["status"] == "queued" else 0
        except ValueError:
            q_pos = 0
    return {
        "id": job["id"],
        "title": job["title"],
        "source": job["source"],
        "status": job["status"],
        "progress": job["progress"],
        "stage": job["stage"],
        "queuePosition": q_pos,
        "width": job["width"],
        "height": job["height"],
        "fps": job["fps"],
        "quality": job["quality"],
        "questionCount": job["questionCount"],
        "durationSec": job["durationSec"],
        "fileSizeBytes": job["fileSizeBytes"],
        "zipSizeBytes": job["zipSizeBytes"],
        "fontFile": job.get("fontFile"),
        "fontName": job.get("fontName"),
        "createdAt": job["createdAt"],
        "startedAt": job.get("startedAt"),
        "completedAt": job.get("completedAt"),
        "error": job.get("error"),
        "downloadName": job["downloadName"],
        "downloadUrl": f"/api/render/jobs/{job['id']}/download"
        if job["status"] == "completed"
        else None,
        "savedPath": job.get("savedFileName"),
        "telegramStatus": job["telegramStatus"],
        "telegramNote": job.get("telegramNote"),
        "callbackStatus": job.get("callbackStatus"),
    }


def _enqueue_from_zip_path(
    zip_path: pathlib.Path,
    source: str,
    zip_size: int,
    chat_id_override: Optional[str] = None,
    force_telegram: bool = False,
    telegram_message_id: Optional[int] = None,
) -> Dict[str, Any]:
    temp_id = secrets.token_hex(6)
    extract_dir = WORK_ROOT / f"bundle_{temp_id}"
    try:
        safe_extract_zip(zip_path, extract_dir)
        manifest_path = extract_dir / "manifest.json"
        if not manifest_path.is_file():
            raise ValueError("ZIP bundle is missing manifest.json.")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        phases = manifest.get("phases")
        if not isinstance(phases, list) or not phases:
            raise ValueError("manifest.json must include a non-empty phases array.")

        width = max(360, min(2160, int(manifest.get("width") or 1080)))
        height = max(360, min(2160, int(manifest.get("height") or 1920)))
        raw_fps = int(manifest.get("fps") or 30)
        fps = 60 if raw_fps >= 50 else (24 if raw_fps <= 25 else 30)
        quality = "high" if manifest.get("quality") == "high" else "balanced"
        title = str(manifest.get("title") or "MCQ Reel").strip()[:80] or "MCQ Reel"
        q_count = len({int(p["questionIndex"]) for p in phases})

        # Selected font packed in the ZIP (fonts/<file>), if present.
        font_file = str(manifest.get("fontFile") or "").strip()[:200] or None
        font_name = str(manifest.get("fontName") or "").strip()[:120] or None
        if font_file and resolve_bundle_file(extract_dir, font_file) is None:
            font_name = f"{font_name or pathlib.PurePath(font_file).name} (missing in ZIP)"
            font_file = None
        elif font_file and not font_name:
            font_name = pathlib.PurePath(font_file).name

        send_to_telegram = bool(force_telegram or manifest.get("sendToTelegram"))
        notify_chat_id = (
            str(chat_id_override or "").strip()
            or (str(manifest.get("telegramChatId") or "").strip() if send_to_telegram else "")
            or (TELEGRAM_DEFAULT_CHAT_ID if send_to_telegram else "")
        ) or None

        job_id = f"job_{secrets.token_hex(6)}"
        download_name = _safe_download_name(title, width, height)
        record: Dict[str, Any] = {
            "id": job_id,
            "title": title,
            "source": source,
            "status": "queued",
            "progress": 0,
            "stage": f"{source.upper()} extracted · Queued",
            "width": int(round(width / 2) * 2),
            "height": int(round(height / 2) * 2),
            "fps": fps,
            "quality": quality,
            "questionCount": q_count,
            "durationSec": 0.0,
            "fileSizeBytes": 0,
            "zipSizeBytes": zip_size,
            "fontFile": font_file,
            "fontName": font_name,
            "telegramChatId": notify_chat_id,
            "telegramMessageId": telegram_message_id,
            "createdAt": _now_iso(),
            "downloadName": download_name,
            "telegramStatus": "none",
        }
        payload: Dict[str, Any] = {
            **manifest,
            "width": width,
            "height": height,
            "fps": fps,
            "quality": quality,
            "extractedDir": str(extract_dir),
            "sendToTelegram": send_to_telegram,
            "telegramChatId": chat_id_override or manifest.get("telegramChatId"),
            "callbackUrl": _is_safe_callback_url(manifest.get("callbackUrl")),
        }

        # Telegram "ZIP received / in queue" card first (edits the inbox
        # message when the ZIP came from Telegram), then join the queue so
        # the worker cannot overtake this first status update.
        with _state_lock:
            record["_queuePosHint"] = len(_queue) + 1
            _jobs[job_id] = record
            _job_payloads[job_id] = payload
        _notify_job_telegram(
            record, "📥 <b>ZIP received — added to render queue</b>"
        )
        with _state_lock:
            _queue.append(job_id)

        return record
    except Exception:
        shutil.rmtree(extract_dir, ignore_errors=True)
        raise


def _prune_job_history() -> None:
    """Prune only old in-memory metadata; keep saved MP4 files in backend/output/."""
    with _state_lock:
        if len(_jobs) <= MAX_JOB_HISTORY:
            return
        removable = sorted(
            [j for j in _jobs.values() if j["status"] in ("completed", "failed")],
            key=lambda x: x["createdAt"],
        )
        while len(_jobs) > MAX_JOB_HISTORY and removable:
            old = removable.pop(0)
            _jobs.pop(old["id"], None)
            _job_payloads.pop(old["id"], None)


# ---------------------------------------------------------------------------
# Background Render Pipeline (FFmpeg H.264/AAC + xfade)
# ---------------------------------------------------------------------------
def _process_job(job: Dict[str, Any], payload: Dict[str, Any]) -> None:
    job_id = job["id"]
    work_dir = WORK_ROOT / f"work-{job_id}"
    work_dir.mkdir(parents=True, exist_ok=True)
    extracted_dir = (
        pathlib.Path(payload["extractedDir"]) if payload.get("extractedDir") else None
    )
    saved_filename = f"{job_id}_{job['downloadName']}"
    final_mp4 = OUTPUT_DIR / saved_filename

    def set_progress(pct: float, stage: str) -> None:
        with _state_lock:
            job["progress"] = max(0, min(99, int(round(pct))))
            job["stage"] = stage
            bucket = int(job["progress"]) // 10
            notify = bucket != job.get("_tgBucket") or "Telegram" in stage
            job["_tgBucket"] = bucket
        if notify:
            headline = (
                "📤 <b>Render done — sending video to Telegram…</b>"
                if "Telegram" in stage
                else "🎬 <b>Rendering your reel…</b>"
            )
            _notify_job_telegram(job, headline)

    try:
        if not _ffmpeg_available():
            raise RuntimeError("FFmpeg / FFprobe not found on this server.")

        set_progress(6, "Synthesizing sound effects...")
        sfx = generate_sfx_files(work_dir)

        phases: List[Dict[str, Any]] = payload["phases"]
        q_indices = sorted({int(p["questionIndex"]) for p in phases})
        even_w = max(360, int(round(int(payload["width"]) / 2) * 2))
        even_h = max(360, int(round(int(payload["height"]) / 2) * 2))
        fps = int(payload["fps"])
        slide_dur = max(0.0, min(1.5, float(payload.get("slideDuration", 0.48))))
        crf = "18" if payload.get("quality") == "high" else "21"
        preset = "medium" if payload.get("quality") == "high" else "veryfast"
        base_voice = payload.get("voice") or {}

        q_clips: List[tuple[pathlib.Path, float]] = []
        audio_events: List[tuple[pathlib.Path, float, float]] = []
        global_cursor = 0.0

        for qi_pos, qi in enumerate(q_indices):
            q_phases = [p for p in phases if int(p["questionIndex"]) == qi]
            base_pct = 10 + (qi_pos / max(1, len(q_indices))) * 52
            set_progress(base_pct, f"Preparing question {qi_pos + 1} of {len(q_indices)}...")

            seg_entries: List[tuple[pathlib.Path, float]] = []
            q_cursor = 0.0

            for pi, phase in enumerate(q_phases):
                if extracted_dir is None or not phase.get("imageFile"):
                    raise RuntimeError(f"Phase {phase.get('id')} is missing imageFile.")
                img_path = resolve_bundle_file(extracted_dir, str(phase["imageFile"]))
                if img_path is None:
                    raise RuntimeError(f"Missing image in ZIP bundle: {phase['imageFile']}")

                audio_path: Optional[pathlib.Path] = None
                audio_dur = 0.0
                if phase.get("audioFile"):
                    found_audio = resolve_bundle_file(extracted_dir, str(phase["audioFile"]))
                    if found_audio:
                        audio_path = found_audio
                        audio_dur = _probe_duration(audio_path)

                spoken = str(phase.get("spokenText") or "").strip()
                if audio_path is None and spoken:
                    pv = phase.get("voice") or {}
                    v_name = _sanitize_voice(pv.get("name") or base_voice.get("name"))
                    v_rate = _sanitize_rate(pv.get("rate") or base_voice.get("rate"))
                    v_pitch = _sanitize_pitch(pv.get("pitch") or base_voice.get("pitch"))
                    tts_out = work_dir / f"q{qi_pos}_p{pi}.mp3"
                    if _synthesize_edge_tts_sync(spoken, v_name, v_rate, v_pitch, tts_out):
                        audio_path = tts_out
                        audio_dur = _probe_duration(tts_out)
                    else:
                        audio_dur = max(1.2, len(spoken) * 0.06)

                pause_after = max(0.0, float(phase.get("pauseAfterSec") or 0.0))
                min_dur = max(0.25, float(phase.get("minDurationSec") or 0.25))
                kind = str(phase.get("kind") or "question")

                if kind == "countdown":
                    dur = max(0.5, min_dur)
                    audio_events.append((sfx["tick"], global_cursor + q_cursor, 0.65))
                elif kind == "option":
                    audio_events.append((sfx["switch"], global_cursor + q_cursor, 0.55))
                    dur = max(min_dur, audio_dur + pause_after)
                    if audio_path:
                        audio_events.append((audio_path, global_cursor + q_cursor, 1.0))
                elif kind == "reveal":
                    lead = 0.22
                    audio_events.append((sfx["correct"], global_cursor + q_cursor, 0.78))
                    dur = max(min_dur, lead + audio_dur + 0.55)
                    if audio_path:
                        audio_events.append(
                            (audio_path, global_cursor + q_cursor + lead, 1.0)
                        )
                else:
                    dur = max(min_dur, audio_dur + pause_after)
                    if audio_path:
                        audio_events.append((audio_path, global_cursor + q_cursor, 1.0))

                seg_entries.append((img_path, round(dur, 3)))
                q_cursor += dur

            concat_txt = work_dir / f"q{qi_pos}_concat.txt"
            lines: List[str] = []
            for path_obj, d in seg_entries:
                escaped = str(path_obj).replace("'", "'\\''")
                lines.append(f"file '{escaped}'")
                lines.append(f"duration {d:.3f}")
            if seg_entries:
                escaped_last = str(seg_entries[-1][0]).replace("'", "'\\''")
                lines.append(f"file '{escaped_last}'")
            concat_txt.write_text("\n".join(lines), encoding="utf-8")

            q_clip = work_dir / f"q{qi_pos}_video.mp4"
            _run_cmd(
                [
                    "ffmpeg",
                    "-y",
                    "-f",
                    "concat",
                    "-safe",
                    "0",
                    "-i",
                    str(concat_txt),
                    "-vf",
                    f"scale={even_w}:{even_h}:force_original_aspect_ratio=decrease,pad={even_w}:{even_h}:(ow-iw)/2:(oh-ih)/2,fps={fps},format=yuv420p",
                    "-t",
                    f"{q_cursor:.3f}",
                    "-c:v",
                    "libx264",
                    "-preset",
                    "ultrafast",
                    "-crf",
                    "14",
                    "-an",
                    str(q_clip),
                ]
            )
            q_clips.append((q_clip, q_cursor))

            if qi_pos < len(q_indices) - 1 and slide_dur > 0.05:
                eff_slide = min(slide_dur, q_cursor * 0.4)
                audio_events.append(
                    (sfx["switch"], max(0.0, global_cursor + q_cursor - eff_slide), 0.42)
                )
                global_cursor += q_cursor - eff_slide
            else:
                global_cursor += q_cursor

        total_dur = max(0.5, global_cursor)
        with _state_lock:
            job["durationSec"] = round(total_dur, 2)

        silent_video = q_clips[0][0]
        if len(q_clips) > 1:
            set_progress(68, f"Applying smooth slide transitions ({fps}fps)...")
            silent_video = work_dir / "video_merged.mp4"
            if slide_dur > 0.05:
                v_args = ["ffmpeg", "-y"]
                for cp, _ in q_clips:
                    v_args.extend(["-i", str(cp)])
                filters: List[str] = []
                last_lbl = "[0:v]"
                offset_acc = q_clips[0][1]
                for i in range(1, len(q_clips)):
                    eff_slide = min(
                        slide_dur, q_clips[i - 1][1] * 0.4, q_clips[i][1] * 0.4
                    )
                    x_off = max(0.0, offset_acc - eff_slide)
                    out_lbl = "[vout]" if i == len(q_clips) - 1 else f"[v{i}]"
                    filters.append(
                        f"{last_lbl}[{i}:v]xfade=transition=slideleft:duration={eff_slide:.3f}:offset={x_off:.3f}{out_lbl}"
                    )
                    last_lbl = out_lbl
                    offset_acc = x_off + q_clips[i][1]
                v_args.extend(
                    [
                        "-filter_complex",
                        ";".join(filters),
                        "-map",
                        "[vout]",
                        "-r",
                        str(fps),
                        "-pix_fmt",
                        "yuv420p",
                        "-c:v",
                        "libx264",
                        "-preset",
                        preset,
                        "-crf",
                        crf,
                        "-an",
                        str(silent_video),
                    ]
                )
                _run_cmd(v_args)
            else:
                all_txt = work_dir / "all_q.txt"
                all_txt.write_text(
                    "\n".join(
                        f"file '{str(cp).replace(chr(39), chr(39) + chr(92) + chr(39) + chr(39))}'"
                        for cp, _ in q_clips
                    ),
                    encoding="utf-8",
                )
                _run_cmd(
                    [
                        "ffmpeg",
                        "-y",
                        "-f",
                        "concat",
                        "-safe",
                        "0",
                        "-i",
                        str(all_txt),
                        "-c:v",
                        "libx264",
                        "-preset",
                        preset,
                        "-crf",
                        crf,
                        "-pix_fmt",
                        "yuv420p",
                        "-an",
                        str(silent_video),
                    ]
                )

        set_progress(84, "Mixing audio & encoding final H.264 MP4...")
        if audio_events:
            m_args = ["ffmpeg", "-y", "-i", str(silent_video)]
            f_parts: List[str] = []
            mix_labels: List[str] = []
            for idx, (ev_path, start_s, vol) in enumerate(audio_events):
                m_args.extend(["-i", str(ev_path)])
                delay_ms = max(0, int(round(start_s * 1000)))
                inp = idx + 1
                f_parts.append(
                    f"[{inp}:a]aformat=sample_rates=48000:channel_layouts=stereo,volume={vol:.2f},adelay={delay_ms}|{delay_ms}[a{idx}]"
                )
                mix_labels.append(f"[a{idx}]")
            f_parts.append(
                f"{''.join(mix_labels)}amix=inputs={len(audio_events)}:duration=longest:dropout_transition=0:normalize=0,alimiter=limit=0.95[aout]"
            )
            m_args.extend(
                [
                    "-filter_complex",
                    ";".join(f_parts),
                    "-map",
                    "0:v",
                    "-map",
                    "[aout]",
                    "-c:v",
                    "libx264",
                    "-preset",
                    preset,
                    "-crf",
                    crf,
                    "-pix_fmt",
                    "yuv420p",
                    "-c:a",
                    "aac",
                    "-b:a",
                    "192k",
                    "-ar",
                    "48000",
                    "-movflags",
                    "+faststart",
                    "-t",
                    f"{total_dur:.3f}",
                    str(final_mp4),
                ]
            )
            _run_cmd(m_args)
        else:
            _run_cmd(
                [
                    "ffmpeg",
                    "-y",
                    "-i",
                    str(silent_video),
                    "-f",
                    "lavfi",
                    "-i",
                    "anullsrc=r=48000:cl=stereo",
                    "-c:v",
                    "copy",
                    "-c:a",
                    "aac",
                    "-b:a",
                    "128k",
                    "-shortest",
                    "-movflags",
                    "+faststart",
                    str(final_mp4),
                ]
            )

        with _state_lock:
            job["outputPath"] = str(final_mp4)
            job["savedFileName"] = saved_filename
            job["fileSizeBytes"] = final_mp4.stat().st_size

        if payload.get("sendToTelegram"):
            set_progress(95, "Sending MP4 to Telegram Bot...")
            tg_status, tg_note = send_mp4_to_telegram(
                final_mp4, job, payload.get("telegramChatId")
            )
            with _state_lock:
                job["telegramStatus"] = tg_status
                job["telegramNote"] = tg_note

        with _state_lock:
            job["status"] = "completed"
            job["progress"] = 100
            job["stage"] = (
                "Saved & sent to Telegram"
                if job["telegramStatus"] == "sent"
                else "Saved in backend/output/"
            )
            job["completedAt"] = _now_iso()

        _notify_job_telegram(job, "✅ <b>Your reel is ready!</b>")
        cb_status = post_callback(payload.get("callbackUrl"), _public_job_view(job))
        if cb_status:
            with _state_lock:
                job["callbackStatus"] = cb_status
    except Exception as exc:
        final_mp4.unlink(missing_ok=True)
        with _state_lock:
            job["status"] = "failed"
            job["error"] = str(exc)
            job["stage"] = "Failed"
            job["completedAt"] = _now_iso()
        _notify_job_telegram(job, "❌ <b>Render failed</b>")
        cb_status = post_callback(payload.get("callbackUrl"), _public_job_view(job))
        if cb_status:
            with _state_lock:
                job["callbackStatus"] = cb_status
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)
        if extracted_dir and extracted_dir.exists():
            shutil.rmtree(extracted_dir, ignore_errors=True)
        with _state_lock:
            _job_payloads.pop(job_id, None)
        _prune_job_history()


# ---------------------------------------------------------------------------
# Background Threads: Render Worker, Folder Drop Inbox, Telegram Bot Inbox
# ---------------------------------------------------------------------------
def _worker_loop() -> None:
    global _active_job_id
    while True:
        job_id: Optional[str] = None
        with _state_lock:
            if _queue:
                job_id = _queue.popleft()
                _active_job_id = job_id
        if not job_id:
            time.sleep(0.25)
            continue

        with _state_lock:
            job = _jobs.get(job_id)
            payload = _job_payloads.get(job_id)
            if not job or not payload or job["status"] != "queued":
                _active_job_id = None
                continue
            job["status"] = "rendering"
            job["startedAt"] = _now_iso()
            job["stage"] = "Starting render..."
            job["progress"] = 2
            job["_tgBucket"] = -1

        _notify_job_telegram(job, "🎬 <b>Rendering started</b>")
        _notify_queue_positions()
        try:
            _process_job(job, payload)
        finally:
            with _state_lock:
                _active_job_id = None
            _notify_queue_positions()


def _inbox_watcher_loop() -> None:
    """Watches backend/inbox/ for .zip files dropped/shared from any tool."""
    while True:
        try:
            for entry in sorted(INBOX_DIR.glob("*.zip")):
                if not entry.is_file():
                    continue
                size_1 = entry.stat().st_size
                time.sleep(0.6)
                if not entry.exists():
                    continue
                size_2 = entry.stat().st_size
                if size_2 != size_1 or size_2 < 100:
                    continue
                try:
                    _enqueue_from_zip_path(entry, source="inbox", zip_size=size_2)
                    dest = PROCESSED_DIR / f"{int(time.time())}_{entry.name}"
                    shutil.move(str(entry), str(dest))
                except Exception:
                    bad_dest = PROCESSED_DIR / f"failed_{int(time.time())}_{entry.name}"
                    try:
                        shutil.move(str(entry), str(bad_dest))
                    except Exception:
                        pass
        except Exception:
            pass
        time.sleep(2.5)


def _telegram_queue_text() -> str:
    with _state_lock:
        active = _jobs.get(_active_job_id) if _active_job_id else None
        queued = [_jobs[jid] for jid in list(_queue) if jid in _jobs]
        recent = sorted(_jobs.values(), key=lambda j: j["createdAt"], reverse=True)[:5]
    lines = ["🎬 <b>MCQ Reel render queue</b>"]
    if active:
        lines.append(
            f"▶️ Rendering: <b>{_tg_escape(active['title'])}</b> · "
            f"{int(active.get('progress') or 0)}% · {_tg_escape(active.get('stage') or '')}"
        )
    else:
        lines.append("▶️ Rendering: nothing right now")
    if queued:
        lines.append(f"⏳ Waiting: {len(queued)}")
        for i, waiting in enumerate(queued[:10], start=1):
            font = f" · 🔤 {_tg_escape(waiting['fontName'])}" if waiting.get("fontName") else ""
            lines.append(
                f"  #{i} <b>{_tg_escape(waiting['title'])}</b> "
                f"({waiting.get('questionCount') or 0}Q{font})"
            )
    else:
        lines.append("⏳ Waiting: 0 — queue is empty")
    done = [j for j in recent if j["status"] in ("completed", "failed")]
    if done:
        lines.append("🕘 Recent:")
        for job in done[:3]:
            icon = "✅" if job["status"] == "completed" else "❌"
            lines.append(f"  {icon} {_tg_escape(job['title'])}")
    lines.append("📦 Send a render <b>.zip</b> here to add it to the queue.")
    return "\n".join(lines)


def _telegram_help_text() -> str:
    return (
        "👋 <b>MCQ Reel Studio Bot</b>\n"
        "Send me a render <b>.zip</b> from the studio and I will:\n"
        "📥 confirm the ZIP and its font\n"
        "⏳ show your queue position\n"
        "🎬 update rendering progress in the same message\n"
        "📤 send the finished MP4 back here\n\n"
        "Commands:\n"
        "/queue — see queue + rendering progress\n"
        "/status — same as /queue\n"
        "/help — this message"
    )



def _fetch_telegram_zip(
    file_id: str, file_size: Any = 0
) -> tuple[Optional[pathlib.Path], str]:
    """Download a ZIP sent to the bot. Returns (path, "") or (None, error_html).

    Cloud Bot API can only download files up to 20 MB. A Local Bot API
    server (TELEGRAM_LOCAL_API_URL in backend/.env or server env, then
    restart this backend) raises that to 2 GB.
    """
    api_base = _get_telegram_api_base()
    local_api = _telegram_is_local_api()
    try:
        size = int(file_size or 0)
    except (TypeError, ValueError):
        size = 0
    if size > 20 * 1024 * 1024 and not local_api:
        return None, (
            "❌ <b>ZIP is over the 20 MB cloud Bot API limit</b>\n"
            f"📦 {_format_bytes(size)} — this backend is still using the "
            "<b>cloud</b> Bot API (api.telegram.org), so Telegram will not "
            "let it download this file.\n"
            "Fix: run telegram-bot-api with <code>--local</code>, set "
            "<code>TELEGRAM_LOCAL_API_URL=http://127.0.0.1:8081</code> in "
            "<code>backend/.env</code>, then <b>restart this backend</b>. "
            "Check Export page → Telegram card shows “Local API · 2 GB”.\n"
            "Or use frontend <b>Import ZIP → Send to Backend</b> (no 20 MB limit)."
        )
    try:
        info_resp = requests.get(
            f"{api_base}/bot{TELEGRAM_BOT_TOKEN}/getFile",
            params={"file_id": file_id},
            timeout=60,
        )
        info = (
            info_resp.json()
            if info_resp.headers.get("content-type", "").startswith("application/json")
            else {}
        )
    except Exception as exc:
        return None, (
            "❌ <b>Could not reach the Telegram Bot API</b>\n"
            f"{_tg_escape(str(exc)[:400])}\n"
            + (
                f"Local API base: <code>{_tg_escape(api_base)}</code> — is "
                "telegram-bot-api running there with the same bot token?"
                if local_api
                else "Check the backend internet connection and bot token."
            )
        )
    file_path = str(((info.get("result") or {}).get("file_path")) or "")
    if not info_resp.ok or not info.get("ok") or not file_path:
        description = str(info.get("description") or f"HTTP {info_resp.status_code}")
        hint = (
            "Local API is configured but rejected getFile. Check: "
            "telegram-bot-api runs with <code>--local</code>, uses the same "
            "bot token, and the bot was logged out from the cloud Bot API "
            "(logOut) before local use."
            if local_api
            else "If this ZIP is over 20 MB, the cloud Bot API cannot fetch "
            "it — set up the Local Bot API (see above) or use frontend "
            "Import ZIP → Send to Backend."
        )
        return None, (
            "❌ <b>Could not download that ZIP from Telegram</b>\n"
            f"Telegram said: {_tg_escape(description[:400])}\n{hint}"
        )

    tmp_zip = WORK_ROOT / f"tg_{secrets.token_hex(6)}.zip"
    try:
        # Local Bot API (--local) returns an absolute path on its filesystem.
        candidates: List[pathlib.Path] = []
        raw_path = pathlib.Path(file_path)
        if raw_path.is_absolute():
            candidates.append(raw_path)
        if TELEGRAM_LOCAL_FILES_DIR:
            files_root = pathlib.Path(TELEGRAM_LOCAL_FILES_DIR)
            candidates.append(files_root / raw_path.name)
            candidates.append(files_root / file_path.lstrip("/"))
        for candidate in candidates:
            if candidate.is_file():
                shutil.copyfile(candidate, tmp_zip)
                return tmp_zip, ""
        if raw_path.is_absolute() and local_api:
            # Different machine/container than telegram-bot-api: try HTTP,
            # and if that fails explain the shared-folder fix below.
            pass
        dl_url = f"{api_base}/file/bot{TELEGRAM_BOT_TOKEN}/{file_path.lstrip('/')}"
        written = 0
        with requests.get(dl_url, stream=True, timeout=1200) as dl:
            dl.raise_for_status()
            with open(tmp_zip, "wb") as out:
                for chunk in dl.iter_content(chunk_size=1024 * 1024):
                    if not chunk:
                        continue
                    written += len(chunk)
                    if written > MAX_ZIP_BYTES:
                        raise ValueError(
                            f"ZIP exceeds backend limit ({MAX_UPLOAD_MB} MB)."
                        )
                    out.write(chunk)
        if written < 100:
            raise ValueError("Downloaded ZIP is empty or incomplete.")
        return tmp_zip, ""
    except Exception as exc:
        tmp_zip.unlink(missing_ok=True)
        shared_hint = (
            "\nLocal API returned a file path this backend cannot see "
            f"(<code>{_tg_escape(file_path[:200])}</code>). Run both on the "
            "same machine/volume, or set "
            "<code>TELEGRAM_LOCAL_FILES_DIR</code> in backend/.env to the "
            "shared telegram-bot-api files folder and restart."
            if local_api and pathlib.Path(file_path).is_absolute()
            else ""
        )
        return None, (
            "❌ <b>Could not download that ZIP from Telegram</b>\n"
            f"{_tg_escape(str(exc)[:400])}{shared_hint}"
        )


def _telegram_inbox_loop() -> None:
    """Polls Telegram Bot for shared/uploaded .zip bundles (supports up to 2 GB via local API)."""
    if not (ENABLE_TELEGRAM_INBOX and TELEGRAM_BOT_TOKEN):
        return
    api_base = _get_telegram_api_base()
    offset = 0
    while True:
        try:
            resp = requests.get(
                f"{api_base}/bot{TELEGRAM_BOT_TOKEN}/getUpdates",
                params={"timeout": 25, "offset": offset},
                timeout=35,
            )
            if not resp.ok:
                time.sleep(4)
                continue
            data = resp.json()
            for update in data.get("result", []):
                offset = max(offset, int(update.get("update_id", 0)) + 1)
                msg = update.get("message") or update.get("channel_post") or {}
                doc = msg.get("document")
                chat_id = str((msg.get("chat") or {}).get("id") or "")
                if not chat_id:
                    continue

                # Commands: /start /help /queue /status
                text = str(msg.get("text") or "").strip()
                if text.startswith("/"):
                    command = text.split()[0].split("@")[0].lower()
                    if command in ("/start", "/help"):
                        _send_telegram_message(chat_id, _telegram_help_text())
                    elif command in ("/queue", "/status"):
                        _send_telegram_message(chat_id, _telegram_queue_text())
                    else:
                        _send_telegram_message(
                            chat_id,
                            "🤔 Unknown command.\n" + _telegram_help_text(),
                        )
                    continue
                if not doc:
                    continue

                file_name_raw = str(doc.get("file_name") or "bundle.zip")
                if not file_name_raw.lower().endswith(".zip"):
                    _send_telegram_message(
                        chat_id,
                        "⚠️ <b>Please send a .zip file</b>\n"
                        f"I received <code>{_tg_escape(file_name_raw)}</code>. "
                        "Export the ZIP from MCQ Reel Studio (Download ZIP, or "
                        "send it to the backend) and share that .zip here.\n"
                        "Send /queue to see the render queue.",
                    )
                    continue
                file_id = str(doc.get("file_id") or "")
                if not file_id:
                    continue

                status_message_id = _send_telegram_message(
                    chat_id,
                    "📥 <b>ZIP received — downloading…</b>\n"
                    f"📦 <code>{_tg_escape(file_name_raw)}</code> · "
                    f"{_format_bytes(doc.get('file_size'))}\n"
                    "Checking the bundle and adding it to the render queue…",
                )
                tmp_zip, fetch_error = _fetch_telegram_zip(
                    file_id, doc.get("file_size")
                )
                if tmp_zip is None:
                    if status_message_id:
                        _edit_telegram_message(chat_id, status_message_id, fetch_error)
                    else:
                        _send_telegram_message(chat_id, fetch_error)
                    continue
                try:
                    # Enqueue edits the "ZIP received" message into the live
                    # queue/render status card for this job.
                    _enqueue_from_zip_path(
                        tmp_zip,
                        source="telegram",
                        zip_size=tmp_zip.stat().st_size,
                        chat_id_override=chat_id,
                        force_telegram=True,
                        telegram_message_id=status_message_id,
                    )
                except Exception as exc:
                    error_text = (
                        "❌ <b>Could not process that ZIP</b>\n"
                        f"{_tg_escape(str(exc)[:500])}\n"
                        "Make sure it is a render ZIP exported from MCQ Reel "
                        "Studio (it must contain manifest.json), then send it again."
                    )
                    if status_message_id:
                        _edit_telegram_message(chat_id, status_message_id, error_text)
                    else:
                        _send_telegram_message(chat_id, error_text)
                finally:
                    tmp_zip.unlink(missing_ok=True)
        except Exception:
            time.sleep(4)


def _ensure_threads_started() -> None:
    global _threads_started
    with _state_lock:
        if not _threads_started:
            limits = _telegram_limits_mb()
            print(
                "[Telegram] API base: "
                f"{_get_telegram_api_base()} "
                f"({'Local Bot API, 2 GB' if _telegram_is_local_api() else 'CLOUD Bot API, 20 MB download / 50 MB upload'})"
                f" · inbox={'on' if ENABLE_TELEGRAM_INBOX else 'off'}"
                f" · env files={ENV_FILES_LOADED or 'none'}"
                f" · limits download={limits['download']}MB upload={limits['upload']}MB",
                flush=True,
            )
            if not _telegram_is_local_api():
                print(
                    "[Telegram] To use a Local Bot API server, set "
                    "TELEGRAM_LOCAL_API_URL=http://127.0.0.1:8081 in backend/.env "
                    "(or server env) and RESTART this backend.",
                    flush=True,
                )
            threading.Thread(target=_worker_loop, daemon=True).start()
            threading.Thread(target=_inbox_watcher_loop, daemon=True).start()
            if ENABLE_TELEGRAM_INBOX and TELEGRAM_BOT_TOKEN:
                threading.Thread(target=_telegram_inbox_loop, daemon=True).start()
            _threads_started = True


# ---------------------------------------------------------------------------
# HTTP Routes
# ---------------------------------------------------------------------------
@app.on_event("startup")
def _on_startup() -> None:
    _ensure_threads_started()


@app.get("/api/render/health")
def get_health() -> Dict[str, Any]:
    _ensure_threads_started()
    ffmpeg_ok = _ffmpeg_available()
    mem_used, mem_total = _read_memory_mb()
    try:
        load_avg = round(os.getloadavg()[0], 2)
    except Exception:
        load_avg = 0.0
    saved_files = list(OUTPUT_DIR.glob("*.mp4"))
    with _state_lock:
        all_jobs = list(_jobs.values())
        callbacks = list(_recent_callbacks)
        q_len = len(_queue)
        active = _active_job_id
    return {
        "ok": ffmpeg_ok,
        "encoder": "libx264" if ffmpeg_ok else "missing",
        "format": "mp4",
        "ffmpeg": ffmpeg_ok,
        "uptimeSec": int(round(time.time() - START_TIME)),
        "cpuCount": os.cpu_count() or 1,
        "loadAvg": load_avg,
        "memoryUsedMb": mem_used,
        "memoryTotalMb": mem_total,
        "queueLength": q_len,
        "activeJobId": active,
        "completedCount": sum(1 for j in all_jobs if j["status"] == "completed"),
        "failedCount": sum(1 for j in all_jobs if j["status"] == "failed"),
        "savedCount": len(saved_files),
        "maxUploadMb": MAX_UPLOAD_MB,
        "telegramConfigured": bool(TELEGRAM_BOT_TOKEN),
        "defaultTelegramChatConfigured": bool(TELEGRAM_DEFAULT_CHAT_ID),
        "telegramLocalApiConfigured": bool(TELEGRAM_LOCAL_API_URL),
        "telegramInboxEnabled": bool(ENABLE_TELEGRAM_INBOX and TELEGRAM_BOT_TOKEN),
        # Local Bot API diagnostics: if localApi is false the cloud limits
        # apply (20 MB ZIP download from Telegram / 50 MB video upload),
        # no matter what telegram-bot-api is running elsewhere.
        "telegramApi": _telegram_api_status(),
        "inboxWatching": True,
        "recentCallbacks": callbacks[:8],
    }


@app.get("/api/render/saved")
def list_saved_videos() -> Dict[str, Any]:
    items = []
    for mp4 in sorted(OUTPUT_DIR.glob("*.mp4"), key=lambda p: p.stat().st_mtime, reverse=True):
        st = mp4.stat()
        items.append(
            {
                "fileName": mp4.name,
                "sizeBytes": st.st_size,
                "modifiedAt": datetime.fromtimestamp(st.st_mtime, tz=timezone.utc).isoformat(),
                "downloadUrl": f"/api/render/saved/{mp4.name}",
            }
        )
    return {"videos": items}


@app.get("/api/render/saved/{file_name}")
def download_saved_video(file_name: str) -> FileResponse:
    if "/" in file_name or "\\" in file_name or ".." in file_name or not file_name.endswith(".mp4"):
        raise HTTPException(status_code=400, detail="Invalid filename.")
    target = (OUTPUT_DIR / file_name).resolve()
    if not str(target).startswith(str(OUTPUT_DIR) + os.sep) or not target.is_file():
        raise HTTPException(status_code=404, detail="Saved video not found.")
    return FileResponse(path=str(target), media_type="video/mp4", filename=file_name)


@app.get("/api/render/jobs")
def list_jobs() -> Dict[str, Any]:
    with _state_lock:
        ordered = sorted(_jobs.values(), key=lambda j: j["createdAt"], reverse=True)
        q_len = len(_queue)
        active = _active_job_id
    return {
        "jobs": [_public_job_view(j) for j in ordered],
        "activeJobId": active,
        "queueLength": q_len,
    }


@app.get("/api/render/jobs/{job_id}")
def get_job(job_id: str) -> Dict[str, Any]:
    with _state_lock:
        job = _jobs.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Render job not found.")
    return {"job": _public_job_view(job)}


@app.post("/api/render/upload-zip", status_code=202)
async def upload_zip(request: Request) -> JSONResponse:
    """Streams incoming ZIP directly to disk to safely handle uploads up to 2 GB."""
    _ensure_threads_started()
    temp_id = secrets.token_hex(6)
    zip_path = WORK_ROOT / f"upload_{temp_id}.zip"
    total_written = 0

    try:
        with open(zip_path, "wb") as out:
            async for chunk in request.stream():
                if not chunk:
                    continue
                total_written += len(chunk)
                if total_written > MAX_ZIP_BYTES:
                    raise HTTPException(
                        status_code=413,
                        detail=f"ZIP exceeds max server limit ({MAX_UPLOAD_MB} MB).",
                    )
                out.write(chunk)
        if total_written < 100:
            raise HTTPException(status_code=400, detail="Expected a valid ZIP bundle.")

        record = _enqueue_from_zip_path(zip_path, source="zip", zip_size=total_written)
        view = _public_job_view(record)
        message = (
            f"ZIP received ({_format_bytes(total_written)}) · "
            f"Queue #{view['queuePosition'] or 1}"
            + (f" · Font: {record['fontName']}" if record.get("fontName") else "")
        )
        return JSONResponse(
            status_code=202, content={"job": view, "message": message}
        )
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    finally:
        zip_path.unlink(missing_ok=True)


@app.post("/api/render/callback")
async def receive_callback(request: Request) -> Dict[str, Any]:
    data = await request.json()
    job = data.get("job") if isinstance(data, dict) else {}
    if not isinstance(job, dict):
        job = {}
    with _state_lock:
        _recent_callbacks.appendleft(
            {
                "receivedAt": _now_iso(),
                "jobId": str(job.get("id") or data.get("jobId") or "unknown"),
                "status": str(job.get("status") or data.get("status") or "unknown"),
                "title": str(job.get("title") or "MCQ Reel"),
                "durationSec": float(job.get("durationSec") or 0),
                "telegramStatus": str(job.get("telegramStatus"))
                if job.get("telegramStatus")
                else None,
            }
        )
    return {"ok": True}


@app.get("/api/render/jobs/{job_id}/download")
def download_job(job_id: str) -> FileResponse:
    with _state_lock:
        job = _jobs.get(job_id)
    if not job or job["status"] != "completed" or not job.get("outputPath"):
        raise HTTPException(status_code=404, detail="Rendered MP4 file not found.")
    mp4_path = pathlib.Path(job["outputPath"])
    if not mp4_path.is_file():
        raise HTTPException(status_code=404, detail="MP4 file missing on disk.")
    return FileResponse(path=str(mp4_path), media_type="video/mp4", filename=job["downloadName"])


@app.delete("/api/render/jobs/{job_id}")
def delete_job(job_id: str) -> Dict[str, Any]:
    with _state_lock:
        job = _jobs.pop(job_id, None)
        if not job:
            raise HTTPException(status_code=404, detail="Render job not found.")
        payload = _job_payloads.pop(job_id, None)
        try:
            _queue.remove(job_id)
        except ValueError:
            pass
    if job.get("outputPath"):
        pathlib.Path(job["outputPath"]).unlink(missing_ok=True)
    if payload and payload.get("extractedDir"):
        shutil.rmtree(payload["extractedDir"], ignore_errors=True)
    return {"ok": True}


if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("PORT", "8000"))
    uvicorn.run("render_server:app", host="0.0.0.0", port=port, reload=False)
