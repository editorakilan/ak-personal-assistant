"""Hardened video downloader service using yt-dlp (no shell, SSRF-guarded, <=49 MB)."""

from __future__ import annotations

import asyncio
import ipaddress
import logging
import os
import re
import shutil
import socket
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Awaitable, Callable
from urllib.parse import urlsplit

logger = logging.getLogger(__name__)

MAX_TELEGRAM_BYTES = 49 * 1024 * 1024  # Safely below Telegram Bot API's 50 MB limit
DOWNLOAD_TIMEOUT_SECONDS = 120.0
MIN_DOWNLOAD_INTERVAL_SECONDS = 4.0
MAX_URL_LENGTH = 2048

ALLOWED_VIDEO_EXTS = {".mp4", ".mkv", ".webm", ".mov", ".m4v", ".avi", ".flv"}

KNOWN_VIDEO_DOMAINS = (
    "youtube.com",
    "youtu.be",
    "music.youtube.com",
    "x.com",
    "twitter.com",
    "mobile.twitter.com",
    "fxtwitter.com",
    "vxtwitter.com",
    "instagram.com",
    "facebook.com",
    "fb.watch",
    "fb.com",
    "reddit.com",
    "v.redd.it",
    "vimeo.com",
    "tiktok.com",
    "vm.tiktok.com",
    "dailymotion.com",
    "dai.ly",
    "streamable.com",
    "threads.net",
    "threads.com",
    "twitch.tv",
    "clips.twitch.tv",
    "bilibili.com",
    "b23.tv",
    "pin.it",
    "pinterest.com",
)

_BLOCKED_HOSTNAMES = (
    "localhost",
    "metadata.google.internal",
    "metadata.goog",
)

_URL_ONLY_RE = re.compile(r"^\s*<?(https?://[^\s<>]+)>?\s*$", re.IGNORECASE)


class VideoDownloadError(Exception):
    """User-facing error raised when validation or video download fails."""


@dataclass(frozen=True)
class DownloadedVideo:
    file_path: Path
    file_size: int
    title: str
    extractor: str
    webpage_url: str
    width: int | None = None
    height: int | None = None
    duration: int | None = None


def _is_blocked_ip(ip_str: str) -> bool:
    try:
        addr = ipaddress.ip_address(ip_str)
    except ValueError:
        return True
    return (
        addr.is_private
        or addr.is_loopback
        or addr.is_link_local
        or addr.is_multicast
        or addr.is_reserved
        or addr.is_unspecified
    )


def _is_blocked_hostname(host: str) -> bool:
    h = (host or "").strip().lower().rstrip(".")
    if not h:
        return True
    if h in _BLOCKED_HOSTNAMES:
        return True
    if h.endswith(".localhost") or h.endswith(".local") or h.endswith(".internal"):
        return True
    return False


def validate_video_url(raw_url: str, *, resolve_dns: bool = True) -> str:
    """Validate URL scheme, hostname, and DNS resolution to block SSRF targets."""
    cleaned = (raw_url or "").strip().strip("<>").strip()
    if not cleaned:
        raise VideoDownloadError("Please provide a video URL.")
    if len(cleaned) > MAX_URL_LENGTH:
        raise VideoDownloadError("URL is too long.")
    if any(ch.isspace() or ord(ch) < 32 for ch in cleaned):
        raise VideoDownloadError("URL contains invalid characters.")

    parts = urlsplit(cleaned)
    scheme = (parts.scheme or "").lower()
    if scheme not in ("http", "https"):
        raise VideoDownloadError("Only http:// and https:// video links are allowed.")

    host = (parts.hostname or "").strip().lower().rstrip(".")
    if _is_blocked_hostname(host):
        raise VideoDownloadError("That URL hostname is not allowed for security reasons.")

    # Reject literal private/loopback/metadata IPs immediately
    try:
        ipaddress.ip_address(host)
        if _is_blocked_ip(host):
            raise VideoDownloadError("Private or internal IP addresses are blocked.")
    except ValueError:
        pass

    if resolve_dns:
        port = parts.port or (443 if scheme == "https" else 80)
        try:
            infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
        except socket.gaierror as exc:
            raise VideoDownloadError("Could not resolve that URL's domain name.") from exc
        if not infos:
            raise VideoDownloadError("Could not resolve that URL's domain name.")
        for info in infos:
            sockaddr = info[4]
            if sockaddr and _is_blocked_ip(str(sockaddr[0])):
                raise VideoDownloadError("That link resolves to a blocked internal IP address.")

    return cleaned


def is_known_video_domain(url: str) -> bool:
    """Return True if URL hostname matches a known public video platform."""
    try:
        host = (urlsplit(url).hostname or "").strip().lower().rstrip(".")
    except Exception:
        return False
    if not host:
        return False
    return any(host == d or host.endswith(f".{d}") for d in KNOWN_VIDEO_DOMAINS)


def extract_standalone_video_url(text: str) -> str | None:
    """Extract URL ONLY if the entire message is a single known video link."""
    if not text:
        return None
    m = _URL_ONLY_RE.match(text)
    if not m:
        return None
    candidate = m.group(1).rstrip(".,);]")
    if not is_known_video_domain(candidate):
        return None
    return candidate


def get_ffmpeg_path() -> str | None:
    """Return system ffmpeg path or bundled imageio-ffmpeg executable if installed."""
    system_ffmpeg = shutil.which("ffmpeg")
    if system_ffmpeg:
        return system_ffmpeg
    try:
        import imageio_ffmpeg  # type: ignore[import-untyped]

        exe = imageio_ffmpeg.get_ffmpeg_exe()
        if exe and Path(exe).exists():
            return str(exe)
    except Exception:
        pass
    return None


def _friendly_download_error(exc: Exception) -> str:
    msg = str(exc or "").strip()
    low = msg.lower()
    if "larger than max-filesize" in low or "max-filesize" in low or "exceeds" in low:
        return (
            "📦 This video is larger than Telegram's 50 MB bot upload limit.\n"
            "Try a shorter clip or download it on your PC."
        )
    if "drm" in low:
        return "🔒 DRM-protected videos cannot be downloaded."
    if any(k in low for k in ("sign in to confirm", "not a bot", "cookies", "login required")):
        return (
            "🔒 This platform blocked the cloud server or requires login/cookies for this video.\n"
            "Public X/Twitter, Reddit, and shorter direct links usually work best on Render."
        )
    if any(k in low for k in ("private video", "unavailable", "content isn't available", "been removed")):
        return "⚠️ This video is private, unavailable, or removed."
    if "unsupported url" in low:
        return "⚠️ That link is not a supported video page."
    if isinstance(exc, VideoDownloadError):
        return str(exc)
    short = msg.splitlines()[0][:200] if msg else type(exc).__name__
    return f"⚠️ Could not download this video: {short}"


def is_youtube_url(url: str) -> bool:
    """Return True if URL hostname belongs to YouTube."""
    try:
        host = (urlsplit(url).hostname or "").strip().lower().rstrip(".")
    except Exception:
        return False
    return any(host == d or host.endswith(f".{d}") for d in ("youtube.com", "youtu.be", "music.youtube.com"))


_YOUTUBE_CLIENT_FALLBACKS: tuple[list[str] | None, ...] = (
    None,  # yt-dlp default first
    ["android_vr", "android"],
    ["tv_simply", "tv"],
    ["ios", "mweb", "web_safari"],
)


def _is_retryable_client_error(exc: Exception) -> bool:
    """Return True if switching YouTube player client may succeed without cookies."""
    low = str(exc or "").lower()
    permanent_markers = (
        "max-filesize",
        "larger than",
        "drm",
        "unsupported url",
        "private video",
        "has been removed",
        "video is no longer available",
        "members-only",
    )
    if any(m in low for m in permanent_markers):
        return False
    retry_markers = (
        "sign in to confirm",
        "not a bot",
        "http error 403",
        "403: forbidden",
        "requested format is not available",
        "failed to extract",
        "player response",
        "bot",
        "unable to download webpage",
        "consent",
    )
    return any(m in low for m in retry_markers)


def _cleanup_dir_contents(tmpdir: Path) -> None:
    for item in tmpdir.iterdir():
        try:
            if item.is_file() or item.is_symlink():
                item.unlink()
            elif item.is_dir():
                shutil.rmtree(item, ignore_errors=True)
        except Exception:
            pass


def _build_ydl_opts(
    tmpdir: Path,
    ffmpeg_path: str | None,
    youtube_clients: list[str] | None = None,
) -> dict[str, Any]:
    if ffmpeg_path:
        fmt = (
            "bestvideo[filesize<46M][ext=mp4]+bestaudio[filesize<5M][ext=m4a]/"
            "bestvideo[filesize_approx<46M]+bestaudio/"
            "best[filesize<48M][ext=mp4]/"
            "best[filesize<48M]/"
            "best[ext=mp4]/best"
        )
    else:
        fmt = "best[filesize<48M][ext=mp4]/best[filesize<48M]/best[ext=mp4]/best"

    def _ssrf_filter(info: dict[str, Any], *, incomplete: bool = False) -> str | None:
        for field in ("webpage_url", "original_url"):
            val = info.get(field)
            if isinstance(val, str) and val.startswith(("http://", "https://")):
                try:
                    validate_video_url(val, resolve_dns=False)
                except VideoDownloadError as exc:
                    return str(exc)
        return None

    opts: dict[str, Any] = {
        "format": fmt,
        "outtmpl": str(tmpdir / "video.%(ext)s"),
        "noplaylist": True,
        "playlist_items": "1",
        "max_filesize": MAX_TELEGRAM_BYTES,
        "socket_timeout": 15,
        "retries": 1,
        "fragment_retries": 1,
        "concurrent_fragment_downloads": 1,
        "quiet": True,
        "no_warnings": True,
        "noprogress": True,
        "restrictfilenames": True,
        "windowsfilenames": True,
        "allow_multiple_video_streams": False,
        "allow_multiple_audio_streams": False,
        "enable_file_urls": False,
        "match_filter": _ssrf_filter,
        "http_headers": {
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
            )
        },
    }
    if ffmpeg_path:
        opts["ffmpeg_location"] = ffmpeg_path
        opts["merge_output_format"] = "mp4"
    if youtube_clients:
        opts["extractor_args"] = {"youtube": {"player_client": list(youtube_clients)}}
    return opts


def _find_downloaded_file(tmpdir: Path) -> Path | None:
    candidates = [
        p
        for p in tmpdir.iterdir()
        if p.is_file()
        and not p.is_symlink()
        and p.suffix.lower() in ALLOWED_VIDEO_EXTS
        and not p.name.endswith(".part")
    ]
    if not candidates:
        return None
    # Ensure path strictly resides inside tmpdir
    root_resolved = tmpdir.resolve()
    safe_candidates = [p for p in candidates if root_resolved in p.resolve().parents]
    if not safe_candidates:
        return None
    safe_candidates.sort(key=lambda p: p.stat().st_size, reverse=True)
    return safe_candidates[0]


def _extract_with_ytdlp(url: str, opts: dict[str, Any]) -> Any:
    import yt_dlp  # type: ignore[import-untyped]

    with yt_dlp.YoutubeDL(opts) as ydl:
        return ydl.extract_info(url, download=True)


def _download_sync(url: str, tmpdir: Path) -> DownloadedVideo:
    ffmpeg_path = get_ffmpeg_path()
    attempts: tuple[list[str] | None, ...] = _YOUTUBE_CLIENT_FALLBACKS if is_youtube_url(url) else (None,)

    info: Any = None
    last_exc: Exception | None = None
    for idx, clients in enumerate(attempts):
        if idx > 0:
            _cleanup_dir_contents(tmpdir)
        opts = _build_ydl_opts(tmpdir, ffmpeg_path, youtube_clients=clients)
        try:
            info = _extract_with_ytdlp(url, opts)
            last_exc = None
            break
        except Exception as exc:
            last_exc = exc
            has_more = idx < len(attempts) - 1
            if has_more and _is_retryable_client_error(exc):
                logger.info(
                    "YouTube client %s blocked/failed (%s); trying fallback %s",
                    clients or "default",
                    str(exc).splitlines()[0][:120],
                    attempts[idx + 1],
                )
                continue
            raise

    if last_exc is not None:
        raise last_exc

    if not isinstance(info, dict):
        raise VideoDownloadError("⚠️ Could not extract video info from that link.")
    if "entries" in info and isinstance(info["entries"], list):
        info = next((e for e in info["entries"] if isinstance(e, dict)), {})

    file_path = _find_downloaded_file(tmpdir)
    if file_path is None:
        approx = info.get("filesize") or info.get("filesize_approx") or 0
        if approx and approx > MAX_TELEGRAM_BYTES:
            mb = approx / (1024 * 1024)
            raise VideoDownloadError(
                f"📦 This video (~{mb:.1f} MB) exceeds Telegram's 50 MB bot upload limit."
            )
        raise VideoDownloadError(
            "📦 Could not find a playable video under 49 MB at that link."
        )

    size = os.path.getsize(file_path)
    if size <= 0:
        raise VideoDownloadError("⚠️ Downloaded video file was empty.")
    if size > MAX_TELEGRAM_BYTES:
        mb = size / (1024 * 1024)
        raise VideoDownloadError(
            f"📦 Downloaded file ({mb:.1f} MB) exceeds Telegram's 50 MB bot upload limit."
        )

    title = str(info.get("title") or "Video").strip()[:300]
    extractor = str(info.get("extractor_key") or info.get("extractor") or "").strip()[:60]
    webpage_url = str(info.get("webpage_url") or url).strip()[:500]
    width = int(info["width"]) if info.get("width") else None
    height = int(info["height"]) if info.get("height") else None
    duration = int(float(info["duration"])) if info.get("duration") else None

    return DownloadedVideo(
        file_path=file_path,
        file_size=size,
        title=title,
        extractor=extractor,
        webpage_url=webpage_url,
        width=width,
        height=height,
        duration=duration,
    )


class VideoDownloader:
    """Rate-limited, single-concurrency, SSRF-safe yt-dlp downloader with auto cleanup."""

    def __init__(
        self,
        *,
        timeout_seconds: float = DOWNLOAD_TIMEOUT_SECONDS,
        min_interval_seconds: float = MIN_DOWNLOAD_INTERVAL_SECONDS,
        max_bytes: int = MAX_TELEGRAM_BYTES,
        downloader_fn: Callable[[str, Path], DownloadedVideo] | None = None,
    ) -> None:
        self.timeout_seconds = timeout_seconds
        self.min_interval_seconds = min_interval_seconds
        self.max_bytes = max_bytes
        self._downloader_fn = downloader_fn or _download_sync
        self._semaphore = asyncio.Semaphore(1)
        self._last_download_at: float = 0.0

    async def download_and_send(
        self,
        raw_url: str,
        on_ready: Callable[[DownloadedVideo], Awaitable[None]],
    ) -> None:
        """Validate, download into a temp dir, call on_ready(video), and always wipe temp files."""
        url = await asyncio.to_thread(validate_video_url, raw_url, resolve_dns=True)

        if self._semaphore.locked():
            raise VideoDownloadError("⏳ Another video download is already running. Please wait a moment.")

        now = time.monotonic()
        elapsed = now - self._last_download_at
        if self._last_download_at > 0 and elapsed < self.min_interval_seconds:
            wait_s = int(self.min_interval_seconds - elapsed) + 1
            raise VideoDownloadError(f"⏳ Please wait {wait_s}s before downloading another video.")

        async with self._semaphore:
            self._last_download_at = time.monotonic()
            with tempfile.TemporaryDirectory(prefix="ak_vid_") as tmpdir_str:
                tmpdir = Path(tmpdir_str)
                try:
                    video = await asyncio.wait_for(
                        asyncio.to_thread(self._downloader_fn, url, tmpdir),
                        timeout=self.timeout_seconds,
                    )
                except asyncio.TimeoutError as exc:
                    raise VideoDownloadError(
                        "⏱️ Video download timed out. Try a shorter clip."
                    ) from exc
                except VideoDownloadError:
                    raise
                except Exception as exc:
                    logger.warning("Video download failed for %s: %s", url, exc)
                    raise VideoDownloadError(_friendly_download_error(exc)) from exc

                if video.file_size > self.max_bytes:
                    mb = video.file_size / (1024 * 1024)
                    raise VideoDownloadError(
                        f"📦 Downloaded file ({mb:.1f} MB) exceeds Telegram's 50 MB bot upload limit."
                    )

                await on_ready(video)
