import asyncio
import os
from pathlib import Path
from typing import Any, List, Optional

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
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
MEDIA_DIR = BASE_DIR / "media"
CLIPS_DIR = MEDIA_DIR / "clips"
MEDIA_DIR.mkdir(exist_ok=True)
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


class RenderReq(BaseModel):
    id: str
    clips: List[dict] = []
    crop916: Optional[bool] = False


class PublishPost(BaseModel):
    clip: Any = None
    platforms: List[str] = []
    caption: Optional[str] = ""
    at: str


class PublishReq(BaseModel):
    videoId: str
    posts: List[PublishPost] = []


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


def _download(url: str, quality: Optional[str], fmt: Optional[str]) -> dict:
    if not YT_DLP_AVAILABLE:
        raise RuntimeError(f"yt-dlp not available: {_YT_DLP_ERR}")
    opts = {
        "format": _quality_selector(quality, fmt),
        "outtmpl": str(MEDIA_DIR / "%(id)s.%(ext)s"),
        "quiet": True,
        "no_warnings": True,
        "noplaylist": True,
    }
    fmt_l = (fmt or "mp4").lower()
    if fmt_l in ("mp4", "mkv", "webm", "mov"):
        opts["merge_output_format"] = fmt_l
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(url, download=True)
        if info and "entries" in info and info.get("entries"):
            info = info["entries"][0]
        vid = info.get("id")
        title = info.get("title")
        duration = info.get("duration")
    return {"id": vid, "title": title, "duration": duration}


def _find_media(vid: str) -> Path:
    matches = sorted(MEDIA_DIR.glob(f"{vid}.*"))
    if not matches:
        raise FileNotFoundError(f"media file for {vid} not found")
    return matches[0]


def _find_clips(path: str, vid: str, min_sec: int, max_sec: int, count: int) -> list:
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
            }
        )
        if len(out) >= count:
            break
    return out


def _render(path: str, vid: str, clips: list, crop916: bool) -> list:
    if not CLIPS_AVAILABLE:
        raise RuntimeError(f"ClipsAI not available: {_CLIPS_ERR}")
    editor = MediaEditor()
    media = editor.instantiate_as_temporal_media_file(path)
    try:
        w = int(media.get_stream_info("v", "width"))
        h = int(media.get_stream_info("v", "height"))
    except Exception:
        w, h = 1920, 1080
    if crop916:
        crop_h = h
        crop_w = int(h * 9 / 16)
        if crop_w > w:
            crop_w = w
            crop_h = int(w * 16 / 9)
        crop_x = max(0, (w - crop_w) // 2)
    else:
        crop_w = crop_h = crop_x = None

    rendered = []
    for i, clip in enumerate(clips or []):
        start = float(clip.get("start", 0))
        end = float(clip.get("end", 0))
        out_path = CLIPS_DIR / f"{vid}_{i}.mp4"
        if crop916:
            trimmed = editor.trim(
                media,
                start,
                end,
                str(out_path),
                video_codec="libx264",
                crop_width=crop_w,
                crop_height=crop_h,
                crop_x=crop_x,
            )
        else:
            trimmed = editor.trim(media, start, end, str(out_path))
        if trimmed is None:
            raise RuntimeError(f"ffmpeg failed to render clip {i}")
        rendered.append(
            {"index": i, "clip": clip, "path": str(out_path), "id": f"{vid}_{i}"}
        )
    return rendered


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
        result = await asyncio.to_thread(
            _find_clips, str(path), req.id, req.min or 15, req.max or 90, req.count or 5
        )
        return {"clips": result}
    except Exception as e:
        raise HTTPException(status_code=400, detail={"error": str(e)})


@app.post("/api/render")
async def render(req: RenderReq):
    try:
        path = _find_media(req.id)
        result = await asyncio.to_thread(_render, str(path), req.id, req.clips, bool(req.crop916))
        return {"rendered": result}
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
