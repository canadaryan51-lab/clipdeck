import asyncio
import os
import shutil
import subprocess
import tempfile
import uuid
from pathlib import Path
from typing import Any, List, Optional

from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel

load_dotenv()

try:
    import static_ffmpeg

    static_ffmpeg.add_paths()
except Exception:
    pass


BASE_DIR = Path(__file__).resolve().parent
MEDIA_DIR = Path(os.getenv("MEDIA_DIR", str(BASE_DIR / "media")))
CLIPS_DIR = MEDIA_DIR / "clips"
try:
    MEDIA_DIR.mkdir(parents=True, exist_ok=True)
    CLIPS_DIR.mkdir(parents=True, exist_ok=True)
except OSError:
    MEDIA_DIR = Path("/tmp") / "clipdeck_media"
    CLIPS_DIR = MEDIA_DIR / "clips"
    MEDIA_DIR.mkdir(parents=True, exist_ok=True)
    CLIPS_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="Clipdeck backend")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _error_response(exc):
    if isinstance(exc, HTTPException):
        detail = exc.detail
        status = exc.status_code
    else:
        detail = exc
        status = 500
    if isinstance(detail, dict) and "error" in detail:
        content = detail
    else:
        content = {"error": str(detail)}
    return status, content


@app.exception_handler(HTTPException)
async def _http_error_handler(request, exc):
    status, content = _error_response(exc)
    return JSONResponse(status_code=status, content=content)


@app.exception_handler(Exception)
async def _error_handler(request, exc):
    status, content = _error_response(exc)
    return JSONResponse(status_code=status, content=content)


# --- optional heavy deps -----------------------------------------------------
try:
    import yt_dlp

    YT_DLP_AVAILABLE = True
    _YT_DLP_ERR = None
except Exception as e:  # pragma: no cover
    YT_DLP_AVAILABLE = False
    _YT_DLP_ERR = str(e)

try:
    from clipsai.transcribe.transcriber import Transcriber
    from clipsai.clip.clipfinder import ClipFinder
    from clipsai.media.editor import MediaEditor

    CLIPS_AVAILABLE = True
    _CLIPS_ERR = None
except Exception as e:  # pragma: no cover
    CLIPS_AVAILABLE = False
    _CLIPS_ERR = str(e)

TRANSCRIPT_CACHE: dict = {}
_TRANSCRIBER = None


def _get_transcriber():
    global _TRANSCRIBER
    if _TRANSCRIBER is None:
        _TRANSCRIBER = Transcriber()
    return _TRANSCRIBER


# --- models ------------------------------------------------------------------
class DownloadReq(BaseModel):
    url: str
    quality: Optional[str] = "best"
    format: Optional[str] = "mp4"


class ClipsReq(BaseModel):
    id: str
    min: Optional[int] = 15
    max: Optional[int] = 90
    count: Optional[int] = 5
    type: Optional[str] = "Podcast"
    ratio: Optional[str] = "9:16"
    layout: Optional[str] = "auto"
    subtitles: Optional[bool] = False
    language: Optional[str] = "Original"
    duration: Optional[float] = None


class RenderReq(BaseModel):
    videoId: Optional[str] = None
    id: Optional[str] = None
    clip: Optional[dict] = None
    clips: Optional[List[dict]] = None
    crop916: Optional[bool] = False


class PublishPost(BaseModel):
    clip: Any = None
    platforms: List[str] = []
    caption: Optional[str] = ""
    at: str


class PublishReq(BaseModel):
    videoId: str
    posts: List[PublishPost] = []


class CaptionReq(BaseModel):
    videoId: Optional[str] = None
    clips: List[dict] = []


# --- helpers -----------------------------------------------------------------
def _quality_selector(quality: Optional[str], fmt: Optional[str]) -> str:
    fmt = (fmt or "mp4").lower()
    q = (quality or "best").lower().replace("p", "")
    if fmt in ("mp3", "m4a", "wav", "aac", "flac", "ogg"):
        return "bestaudio/best"
    if q == "best" or not q.isdigit():
        h = ""
    else:
        h = f"[height<={q}]"
    return f"bestvideo{h}+bestaudio/best{h}/best"


def _cookies_file() -> Optional[str]:
    raw = os.getenv("YTDLP_COOKIES_B64") or os.getenv("YTDLP_COOKIES")
    if not raw or not raw.strip():
        return None
    data = raw.strip()
    if os.getenv("YTDLP_COOKIES_B64") or not data.startswith("#"):
        try:
            import base64

            decoded = base64.b64decode(data).decode("utf-8", "ignore")
            if "youtube.com" in decoded or "\t" in decoded or "Netscape" in decoded:
                data = decoded
        except Exception:
            pass
    path = Path(tempfile.gettempdir()) / "clipdeck_cookies.txt"
    path.write_text(data, encoding="utf-8")
    return str(path)


def _download_opts(quality: Optional[str], fmt: Optional[str]) -> dict:
    opts = {
        "format": _quality_selector(quality, fmt),
        "outtmpl": str(MEDIA_DIR / "%(id)s.%(ext)s"),
        "quiet": True,
        "no_warnings": True,
        "noplaylist": True,
        "socket_timeout": 30,
    }
    fmt_l = (fmt or "mp4").lower()
    if fmt_l in ("mp4", "mkv", "webm", "mov"):
        opts["merge_output_format"] = fmt_l
    cookies = _cookies_file()
    if cookies:
        opts["cookiefile"] = cookies
    proxy = (
        os.getenv("YTDLP_PROXY")
        or os.getenv("HTTPS_PROXY")
        or os.getenv("HTTP_PROXY")
    )
    if proxy:
        opts["proxy"] = proxy
    return opts


def _is_bot_block(msg: str) -> bool:
    m = (msg or "").lower()
    return (
        "sign in to confirm" in m
        or "not a bot" in m
        or "login_required" in m
        or "confirm your identity" in m
    )


_BOT_BLOCK_MESSAGE = (
    "YouTube blocked this server's address: Sign in to confirm you're not a bot. "
    "YouTube does not trust data-center addresses like Vercel's for videos without login. "
    "Fixes: (1) Set YTDLP_COOKIES_B64 in the Vercel project environment variables to the "
    "base64 text of a cookies.txt file from a signed-in YouTube browser session (Netscape "
    "format; cookies expire, and use a throwaway account because YouTube can block the "
    "account). Or (2) set YTDLP_PROXY to a residential proxy URL. Or (3) run this backend "
    "on your own computer or a server with a home IP, and put that address in the "
    "dashboard's API address field."
)


def _download(url: str, quality: Optional[str], fmt: Optional[str]) -> dict:
    if not YT_DLP_AVAILABLE:
        raise RuntimeError(f"yt-dlp not available: {_YT_DLP_ERR}")
    attempts: list = [None, {"youtube": {"player_client": ["android_vr", "ios", "tv", "web_safari", "mweb"]}}]
    last_err: Optional[str] = None
    for extractor_args in attempts:
        opts = _download_opts(quality, fmt)
        if extractor_args:
            opts["extractor_args"] = extractor_args
        try:
            with yt_dlp.YoutubeDL(opts) as ydl:
                info = ydl.extract_info(url, download=True)
                if info and "entries" in info and info.get("entries"):
                    info = info["entries"][0]
                vid = info.get("id")
                title = info.get("title")
                duration = info.get("duration")
            return {"id": vid, "title": title, "duration": duration}
        except Exception as e:
            last_err = str(e)
            if _is_bot_block(last_err):
                continue
            raise
    if _is_bot_block(last_err):
        raise RuntimeError(_BOT_BLOCK_MESSAGE)
    raise RuntimeError(last_err or "download failed")


def _find_media(vid: str) -> Path:
    matches = sorted(MEDIA_DIR.glob(f"{vid}.*"))
    if not matches:
        raise FileNotFoundError(f"media file for {vid} not found")
    return matches[0]


def _probe_duration(path: str) -> float:
    try:
        r = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                str(path),
            ],
            capture_output=True,
            text=True,
        )
        return float((r.stdout or "").strip())
    except Exception:
        return 0.0


def _find_clips(
    path: str,
    vid: str,
    min_sec: int,
    max_sec: int,
    count: int,
    type: Optional[str] = "Podcast",
    ratio: Optional[str] = "9:16",
    layout: Optional[str] = "auto",
    subtitles: Optional[bool] = False,
    language: Optional[str] = "Original",
) -> list:
    if not CLIPS_AVAILABLE:
        raise RuntimeError(f"ClipsAI not available: {_CLIPS_ERR}")
    transcriber = _get_transcriber()
    if vid in TRANSCRIPT_CACHE:
        transcription = TRANSCRIPT_CACHE[vid]
    else:
        transcription = transcriber.transcribe(path)
        TRANSCRIPT_CACHE[vid] = transcription

    clipfinder = ClipFinder(min_clip_duration=min_sec, max_clip_duration=max_sec)
    found = clipfinder.find_clips(transcription)

    out = []
    for c in found:
        dur = c.end_time - c.start_time
        if min_sec and dur < min_sec:
            continue
        if max_sec and dur > max_sec:
            continue
        text = ""
        try:
            text = transcription.text[c.start_char:c.end_char]
        except Exception:
            text = ""
        text = (text or "").strip()
        first = text.split(".")[0].strip() if text else ""
        if first and not first.endswith((".", "!", "?")):
            first = first + "."
        title = first if first else (text[:60] if text else f"Clip {len(out)+1}")
        score = round(min(1.0, dur / max(1, max_sec or 1)), 3)
        out.append(
            {
                "start": c.start_time,
                "end": c.end_time,
                "title": title,
                "text": text,
                "score": score,
                "speakers": 1,
            }
        )
        if len(out) >= count:
            break
    return out


def _title_from_text(text: str, idx: int = 0) -> str:
    first = text.split(".")[0].strip() if text else ""
    if first and not first.endswith((".", "!", "?")):
        first = first + "."
    return first[:70] if first else f"Clip {idx + 1}"


def _extract_audio(path: str) -> str:
    out = str(Path(tempfile.gettempdir()) / f"clipdeck_audio_{uuid.uuid4().hex[:8]}.mp3")
    r = subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(path),
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-b:a",
            "48k",
            out,
        ],
        capture_output=True,
        text=True,
    )
    if r.returncode != 0:
        raise RuntimeError(f"ffmpeg audio extract failed: {r.stderr[-400:]}")
    return out


def _transcribe_env():
    api_url = (
        os.getenv("TRANSCRIBE_API_URL")
        or os.getenv("LLM_API_URL")
        or "https://api.openai.com/v1"
    )
    api_key = (
        os.getenv("TRANSCRIBE_API_KEY")
        or os.getenv("OPENAI_API_KEY")
        or os.getenv("LLM_API_KEY")
    )
    model = os.getenv("TRANSCRIBE_MODEL", "whisper-1")
    return api_url.rstrip("/"), api_key, model


async def _transcribe_hosted(path: str) -> list:
    api_url, api_key, model = _transcribe_env()
    if not api_key:
        raise RuntimeError(
            "Hosted transcription is not configured. Set TRANSCRIBE_API_KEY "
            "(or OPENAI_API_KEY / LLM_API_KEY) to enable /api/clips on this deployment."
        )
    import httpx

    audio = await asyncio.to_thread(_extract_audio, path)
    try:
        with open(audio, "rb") as f:
            files = {"file": (Path(audio).name, f, "audio/mpeg")}
            data = {
                "model": model,
                "response_format": "verbose_json",
                "timestamp_granularities[]": "segment",
            }
            async with httpx.AsyncClient(timeout=300) as client:
                r = await client.post(
                    f"{api_url}/audio/transcriptions",
                    headers={"Authorization": f"Bearer {api_key}"},
                    files=files,
                    data=data,
                )
        r.raise_for_status()
        payload = r.json()
    finally:
        try:
            os.remove(audio)
        except Exception:
            pass

    segs = payload.get("segments") or []
    out = []
    for s in segs:
        try:
            out.append(
                {
                    "start": float(s.get("start", 0) or 0),
                    "end": float(s.get("end", 0) or 0),
                    "text": (s.get("text") or "").strip(),
                }
            )
        except Exception:
            continue
    if not out and payload.get("text"):
        text = str(payload["text"]).strip()
        dur = _probe_duration(str(path)) or max(1.0, len(text) / 15.0)
        out = [{"start": 0.0, "end": dur, "text": text}]
    return out


def _segments_text(segments: list, start: float, end: float) -> str:
    parts = [
        s.get("text", "")
        for s in segments
        if s.get("end", 0) > start and s.get("start", 0) < end and s.get("text")
    ]
    return " ".join(parts).strip()


def _heuristic_clips(segments: list, min_sec: int, max_sec: int, count: int) -> list:
    if not segments:
        return []
    min_sec = max(5, int(min_sec or 15))
    max_sec = max(min_sec, int(max_sec or 90))
    windows = []
    i = 0
    n = len(segments)
    while i < n:
        start = float(segments[i].get("start", 0) or 0)
        end = start
        parts = []
        j = i
        while j < n:
            s = segments[j]
            cand_end = float(s.get("end", end) or end)
            if parts and (cand_end - start) > max_sec:
                break
            parts.append(s.get("text", ""))
            end = cand_end
            j += 1
            if (end - start) >= min_sec:
                break
        text = " ".join(p for p in parts if p).strip()
        if text and (end - start) >= 1:
            windows.append(
                {"start": round(start, 2), "end": round(start + min(end - start, max_sec), 2), "text": text}
            )
        i = j if j > i else i + 1
    if len(windows) > count and count > 0:
        step = len(windows) / count
        windows = [windows[int(k * step)] for k in range(count)]
    out = []
    for idx, w in enumerate(windows):
        dur = w["end"] - w["start"]
        out.append(
            {
                "start": w["start"],
                "end": w["end"],
                "title": _title_from_text(w["text"], idx),
                "text": w["text"],
                "score": round(min(1.0, max(0.1, dur / max(1, max_sec))), 3),
                "speakers": 1,
            }
        )
    return out


async def _llm_clips(segments: list, min_sec: int, max_sec: int, count: int, kind: str):
    api_key = os.getenv("LLM_API_KEY")
    if not api_key:
        return None
    api_url = os.getenv("LLM_API_URL", "https://api.openai.com/v1").rstrip("/")
    model = os.getenv("LLM_MODEL", "gpt-4o-mini")
    transcript = "\n".join(
        f"[{float(s.get('start', 0) or 0):.1f}-{float(s.get('end', 0) or 0):.1f}] {s.get('text', '')}"
        for s in segments
    )[:12000]
    prompt = (
        f"You pick the best short video clips from a transcript of a {kind or 'Podcast'}. "
        "Return JSON: {\"clips\":[{\"start\":seconds,\"end\":seconds,\"title\":short catchy title,\"text\":exact transcript text}]}. "
        f"Pick up to {count} clips. Each clip must be between {min_sec} and {max_sec} seconds. "
        "Use timestamps from the transcript. Return only JSON.\n\nTranscript:\n" + transcript
    )
    import httpx, json

    try:
        async with httpx.AsyncClient(timeout=120) as client:
            r = await client.post(
                f"{api_url}/chat/completions",
                headers={"Authorization": f"Bearer {api_key}"},
                json={
                    "model": model,
                    "messages": [{"role": "user", "content": prompt}],
                    "response_format": {"type": "json_object"},
                },
            )
        r.raise_for_status()
        data = json.loads(r.json()["choices"][0]["message"]["content"])
        items = data.get("clips") or []
        total_end = max((float(s.get("end", 0) or 0) for s in segments), default=0.0)
        out = []
        for it in items:
            try:
                st = float(it.get("start", 0))
                en = float(it.get("end", 0))
            except Exception:
                continue
            if en <= st:
                continue
            st = max(0.0, st)
            en = min(en, total_end) if total_end else en
            if en - st < 3:
                continue
            txt = str(it.get("text") or _segments_text(segments, st, en) or "").strip()
            title = str(it.get("title") or "").strip() or _title_from_text(txt, len(out))
            out.append(
                {
                    "start": round(st, 2),
                    "end": round(en, 2),
                    "title": title[:80],
                    "text": txt,
                    "score": round(min(1.0, max(0.1, (en - st) / max(1, max_sec))), 3),
                    "speakers": 1,
                }
            )
            if len(out) >= count:
                break
        return out or None
    except Exception:
        return None


async def _find_clips_hosted(
    path: str,
    vid: str,
    min_sec: int,
    max_sec: int,
    count: int,
    kind: Optional[str] = "Podcast",
) -> list:
    if vid in TRANSCRIPT_CACHE and isinstance(TRANSCRIPT_CACHE[vid], list):
        segments = TRANSCRIPT_CACHE[vid]
    else:
        segments = await _transcribe_hosted(path)
        TRANSCRIPT_CACHE[vid] = segments
    if not segments:
        return []
    llm = await _llm_clips(segments, min_sec, max_sec, count, kind or "Podcast")
    if llm:
        return llm
    return _heuristic_clips(segments, min_sec, max_sec, count)


def _ratio_tuple(ratio: Optional[str]):
    mapping = {"9:16": (9, 16), "1:1": (1, 1), "16:9": (16, 9)}
    return mapping.get(ratio or "9:16", (9, 16))


_TARGET_DIMS = {
    "9:16": (720, 1280),
    "1:1": (1080, 1080),
    "16:9": (1280, 720),
}


def _translate_text(text: str, language: str) -> str:
    if not text or language in (None, "Original"):
        return text
    # Best-effort: no translation backend bundled; keep original text.
    return text


def _srt_time(t: float) -> str:
    if t < 0:
        t = 0.0
    h = int(t // 3600)
    m = int((t % 3600) // 60)
    s = int(t % 60)
    ms = int(round((t - int(t)) * 1000))
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def _build_srt(transcription, start: float, end: float, language: str) -> str:
    words = []
    try:
        words = transcription.get_word_info(start, end)
    except Exception:
        words = []
    cues = []
    group = []
    group_start = None
    for w in words:
        ws = w.get("start_time")
        we = w.get("end_time")
        if ws is None or we is None:
            continue
        word_text = (w.get("word") or "").strip()
        if not word_text:
            continue
        if group_start is None:
            group_start = ws
        group.append((ws, we, word_text))
        dur = we - group_start
        if len(group) >= 6 or dur >= 2.0:
            cues.append(group)
            group = []
            group_start = None
    if group:
        cues.append(group)

    lines = []
    idx = 1
    for cue in cues:
        if not cue:
            continue
        cs = max(0.0, cue[0][0] - start)
        ce = max(cs + 0.5, cue[-1][1] - start)
        text = " ".join(t for (_, _, t) in cue)
        text = _translate_text(text, language)
        lines.append(str(idx))
        lines.append(f"{_srt_time(cs)} --> {_srt_time(ce)}")
        lines.append(text)
        lines.append("")
        idx += 1
    return "\n".join(lines)


def _resolve_layout(layout: str, speakers: int) -> str:
    layout = (layout or "auto").lower()
    if layout == "auto":
        return "split" if speakers == 2 else "speaker"
    return layout


def _render(video_id: str, clip: dict) -> Any:
    path = _find_media(video_id)
    start = float((clip or {}).get("start", 0))
    end = float((clip or {}).get("end", 0))
    if end <= start:
        end = start + 5.0
    ratio = (clip or {}).get("ratio", "9:16")
    layout = (clip or {}).get("layout", "auto")
    subtitles = bool((clip or {}).get("subtitles", False))
    language = (clip or {}).get("language", "Original")
    speakers = int((clip or {}).get("speakers", 1) or 1)
    layout = _resolve_layout(layout, speakers)

    ar_w, ar_h = _ratio_tuple(ratio)
    tw, th = _TARGET_DIMS.get(ratio, (720, 1280))

    transcription = TRANSCRIPT_CACHE.get(video_id)

    try:
        r = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=width,height",
                "-of",
                "csv=p=0:s=x",
                str(path),
            ],
            capture_output=True,
            text=True,
        )
        parts = (r.stdout or "").strip().split("x")
        W, H = int(parts[0]), int(parts[1])
    except Exception:
        W, H = 1920, 1080

    # Try ClipsAI resize when a Pyannote token is available
    crops = None
    token = os.getenv("PYANNOTE_AUTH_TOKEN")
    if token and layout != "fit":
        try:
            from clipsai.resize.resize import resize as _clipsai_resize

            crops = _clipsai_resize(str(path), token, aspect_ratio=(ar_w, ar_h))
        except Exception:
            crops = None

    dur = end - start
    filters = []
    if layout == "fit":
        filters.append(f"scale={tw}:{th}:force_original_aspect_ratio=decrease")
        filters.append(f"pad={tw}:{th}:(ow-iw)/2:(oh-ih)/2:black")
    else:
        if crops is not None:
            seg = None
            for s in crops.segments:
                if s.start_time <= start <= s.end_time or s.start_time <= end <= s.end_time:
                    seg = s
                    break
            if seg is None and crops.segments:
                seg = min(crops.segments, key=lambda s: abs(s.start_time - start))
            crop_w = crops.crop_width
            crop_h = crops.crop_height
            if seg is not None:
                crop_x = int(seg.x)
                crop_y = int(seg.y)
            else:
                crop_x = max(0, (W - crop_w) // 2)
                crop_y = max(0, (H - crop_h) // 2)
            crop_x = max(0, min(crop_x, W - crop_w))
            crop_y = max(0, min(crop_y, H - crop_h))
        else:
            desired = ar_w / ar_h
            original = W / H
            if original > desired:
                crop_h = H
                crop_w = int(H * desired)
            else:
                crop_w = W
                crop_h = int(W / desired)
            crop_x = max(0, (W - crop_w) // 2)
            crop_y = max(0, (H - crop_h) // 2)
        filters.append(f"crop={crop_w}:{crop_h}:{crop_x}:{crop_y}")
        filters.append(f"scale={tw}:{th}")

    srt_path = None
    if subtitles and transcription is not None:
        srt_content = _build_srt(transcription, start, end, language)
        fd, srt_path = tempfile.mkstemp(suffix=".srt")
        with os.fdopen(fd, "w") as f:
            f.write(srt_content)
        esc = srt_path.replace("\\", "/").replace(":", "\\:")
        filters.append(f"subtitles={esc}")

    vf = ",".join(filters)

    out_path = CLIPS_DIR / f"{video_id}_{int(start*10)}_{int(end*10)}.mp4"
    cmd = [
        "ffmpeg",
        "-y",
        "-ss",
        f"{start}",
        "-t",
        f"{dur}",
        "-i",
        str(path),
        "-vf",
        vf,
        "-c:v",
        "libx264",
        "-c:a",
        "aac",
        "-preset",
        "medium",
        "-crf",
        "23",
        str(out_path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if srt_path:
        try:
            os.remove(srt_path)
        except Exception:
            pass
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {result.stderr[-500:]}")
    return str(out_path)


def _extract_rendered_path(result: Any, video_id: str) -> str:
    if isinstance(result, str):
        if Path(result).exists():
            return result
        for base in (CLIPS_DIR, MEDIA_DIR):
            for m in base.glob(f"{result}*"):
                if m.is_file():
                    return str(m)
        return result
    if isinstance(result, dict):
        if result.get("path"):
            return _extract_rendered_path(result["path"], video_id)
        if result.get("rendered"):
            return _extract_rendered_path(result["rendered"], video_id)
    if isinstance(result, list) and result:
        return _extract_rendered_path(result[0], video_id)
    try:
        return _resolve_clip(result, video_id)
    except Exception:
        cands = sorted(CLIPS_DIR.glob(f"{video_id}*"))
        if cands:
            return str(cands[-1])
        raise


def _resolve_clip(clip: Any, video_id: str) -> str:
    if isinstance(clip, dict):
        if clip.get("path") and Path(clip["path"]).exists():
            return str(clip["path"])
        for key in ("renderId", "id", "file", "rendered", "clipId"):
            if clip.get(key) is not None:
                val = str(clip[key])
                for base in (CLIPS_DIR, MEDIA_DIR):
                    for m in base.glob(f"{val}*"):
                        if m.is_file():
                            return str(m)
        if clip.get("index") is not None:
            idx = clip["index"]
            cands = sorted(CLIPS_DIR.glob(f"{video_id}_{idx}*"))
            if cands:
                return str(cands[0])
    if isinstance(clip, str):
        if Path(clip).exists():
            return clip
        for base in (CLIPS_DIR, MEDIA_DIR):
            for m in base.glob(f"{clip}*"):
                if m.is_file():
                    return str(m)
    cands = sorted(CLIPS_DIR.glob(f"{video_id}*"))
    if cands:
        return str(cands[0])
    cands = sorted(CLIPS_DIR.glob("*"))
    if cands:
        return str(cands[0])
    raise FileNotFoundError("rendered clip not found")


async def _publish(req: PublishReq, postiz_url: str, api_key: str) -> int:
    import httpx

    base = postiz_url.rstrip("/")
    headers = {"Authorization": f"Bearer {api_key}"}
    scheduled = 0
    async with httpx.AsyncClient(timeout=300) as client:
        for p in req.posts:
            try:
                rendered = _render(req.videoId, p.clip)
            except Exception:
                rendered = None
            if rendered is None:
                file_path = _resolve_clip(p.clip, req.videoId)
            else:
                try:
                    file_path = _extract_rendered_path(rendered, req.videoId)
                except Exception:
                    file_path = _resolve_clip(p.clip, req.videoId)

            with open(file_path, "rb") as f:
                files = {"file": (Path(file_path).name, f, "video/mp4")}
                r = await client.post(f"{base}/public/v1/upload", headers=headers, files=files)
            r.raise_for_status()
            media = r.json()
            media_id = media.get("id")
            media_path = media.get("path")
            if not media_id or not media_path:
                raise RuntimeError(f"unexpected upload response: {media}")

            posts = []
            for platform in p.platforms or []:
                posts.append(
                    {
                        "integration": {"id": platform},
                        "value": [
                            {
                                "content": p.caption or "",
                                "image": [{"id": media_id, "path": media_path}],
                            }
                        ],
                    }
                )
            date = p.at
            if "T" in date and not date.endswith("Z"):
                if "+" not in date[-6:] and "-" not in date[-6:]:
                    date = date + "Z"
            body = {
                "type": "schedule",
                "date": date,
                "shortLink": False,
                "tags": [],
                "posts": posts,
            }
            r2 = await client.post(f"{base}/public/v1/posts", headers=headers, json=body)
            r2.raise_for_status()
            scheduled += 1
    return scheduled


# --- caption helpers ---------------------------------------------------------
def _clip_text(clip: dict, video_id: Optional[str]) -> str:
    text = (clip or {}).get("text")
    if text:
        return str(text)
    start = (clip or {}).get("start")
    end = (clip or {}).get("end")
    if video_id and video_id in TRANSCRIPT_CACHE:
        tr = TRANSCRIPT_CACHE[video_id]
        try:
            if start is not None and end is not None:
                return tr.text[int(start):] if False else tr.text
        except Exception:
            pass
        try:
            if start is not None and end is not None:
                info = tr.get_word_info(float(start), float(end))
                return " ".join(w.get("word", "") for w in info).strip()
        except Exception:
            pass
        return tr.text or ""
    return ""


def _heuristic_caption(text: str) -> dict:
    text = (text or "").strip()
    first = text.split(".")[0].strip() if text else ""
    if first and not first.endswith((".", "!", "?")):
        first = first + "."
    title = first[:70] if first else "Clip"
    desc = text[:220]
    if desc and not desc.endswith((".", "!", "?")):
        desc = desc + "."
    if not desc:
        desc = "Watch the full video for more."
    elif "watch the full" not in desc.lower():
        desc = desc + " Watch the full video for more."
    return {"title": title, "description": desc}


async def _llm_caption(text: str) -> Optional[dict]:
    api_key = os.getenv("LLM_API_KEY")
    if not api_key:
        return None
    api_url = os.getenv("LLM_API_URL", "https://api.openai.com/v1").rstrip("/")
    model = os.getenv("LLM_MODEL", "gpt-4o-mini")
    import httpx, json

    prompt = (
        "You write social media captions for short video clips. "
        "Given the transcript of a clip, return a JSON object with "
        "'title' (catchy, under 60 chars) and 'description' (1-2 sentences, "
        "under 220 chars). Return only JSON.\n\nTranscript:\n" + text
    )
    try:
        async with httpx.AsyncClient(timeout=60) as client:
            r = await client.post(
                f"{api_url}/chat/completions",
                headers={"Authorization": f"Bearer {api_key}"},
                json={
                    "model": model,
                    "messages": [{"role": "user", "content": prompt}],
                    "response_format": {"type": "json_object"},
                },
            )
        r.raise_for_status()
        content = r.json()["choices"][0]["message"]["content"]
        data = json.loads(content)
        title = str(data.get("title") or "").strip()
        description = str(data.get("description") or "").strip()
        if not title:
            return None
        return {"title": title[:80], "description": description[:260]}
    except Exception:
        return None


async def _generate_caption(clip: dict, video_id: Optional[str]) -> dict:
    text = _clip_text(clip, video_id)
    llm = await _llm_caption(text)
    if llm:
        return llm
    return _heuristic_caption(text)


# --- routes ------------------------------------------------------------------
@app.get("/", response_class=HTMLResponse)
async def root():
    html_path = BASE_DIR / "clipdeck.html"
    if html_path.exists():
        return HTMLResponse(html_path.read_text())
    return HTMLResponse("<h1>Clipdeck backend running</h1><p>API docs: <a href='/docs'>/docs</a></p>")


@app.get("/health")
async def health():
    return {"ok": True}


@app.post("/api/upload")
async def upload(file: UploadFile = File(...)):
    try:
        ext = Path(file.filename or "").suffix or ".mp4"
        uid = uuid.uuid4().hex[:12]
        dest = MEDIA_DIR / f"{uid}{ext}"
        with open(dest, "wb") as out:
            shutil.copyfileobj(file.file, out)
        duration = _probe_duration(str(dest))
        return {"id": uid, "title": file.filename or uid, "duration": duration}
    except Exception as e:
        raise HTTPException(status_code=400, detail={"error": str(e)})


@app.post("/api/download")
async def download(req: DownloadReq):
    try:
        return await asyncio.to_thread(_download, req.url, req.quality, req.format)
    except Exception as e:
        raise HTTPException(status_code=400, detail={"error": str(e)})


@app.post("/api/clips")
async def clips(req: ClipsReq):
    try:
        path = _find_media(req.id)
        if CLIPS_AVAILABLE:
            result = await asyncio.to_thread(
                _find_clips,
                str(path),
                req.id,
                req.min or 15,
                req.max or 90,
                req.count or 5,
                req.type,
                req.ratio,
                req.layout,
                bool(req.subtitles),
                req.language,
            )
        else:
            result = await _find_clips_hosted(
                str(path),
                req.id,
                req.min or 15,
                req.max or 90,
                req.count or 5,
                req.type,
            )
        return {"clips": result}
    except Exception as e:
        raise HTTPException(status_code=400, detail={"error": str(e)})


@app.post("/api/render")
async def render(req: RenderReq):
    try:
        vid = req.videoId or req.id
        if not vid:
            raise ValueError("videoId is required")
        if req.clip is not None:
            result = await asyncio.to_thread(_render, vid, req.clip or {})
            rendered = result if isinstance(result, list) else [result]
            return {"rendered": rendered}
        if req.clips:
            rendered = []
            for c in req.clips:
                r = await asyncio.to_thread(_render, vid, c)
                rendered.append(r)
            return {"rendered": rendered}
        if req.crop916:
            out = await asyncio.to_thread(
                _render,
                vid,
                {
                    "start": 0,
                    "end": 0,
                    "ratio": "9:16",
                    "layout": "speaker",
                    "subtitles": False,
                    "language": "Original",
                },
            )
            return {"rendered": [out]}
        raise ValueError("clip is required")
    except Exception as e:
        raise HTTPException(status_code=400, detail={"error": str(e)})


@app.post("/api/caption")
async def caption(req: CaptionReq):
    try:
        out = []
        for c in req.clips or []:
            out.append(await _generate_caption(c, req.videoId))
        return {"captions": out}
    except Exception as e:
        raise HTTPException(status_code=400, detail={"error": str(e)})


@app.post("/api/publish")
async def publish(req: PublishReq):
    postiz_url = os.getenv("POSTIZ_URL")
    api_key = os.getenv("POSTIZ_API_KEY")
    if not postiz_url or not api_key:
        raise HTTPException(
            status_code=400,
            detail={"error": "POSTIZ_URL and POSTIZ_API_KEY must be set in .env"},
        )
    try:
        scheduled = await _publish(req, postiz_url, api_key)
        return {"scheduled": scheduled}
    except Exception as e:
        raise HTTPException(status_code=400, detail={"error": str(e)})
