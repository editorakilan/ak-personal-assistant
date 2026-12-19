"""Hardened video downloader service using yt-dlp (no shell, SSRF-guarded, <=49 MB)."""

from __future__ import annotations

import asyncio
import base64
import binascii
import importlib.util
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


def _is_instagram_url(url: str) -> bool:
    """Return True if URL hostname belongs to Instagram."""
    try:
        host = (urlsplit(url).hostname or "").strip().lower().rstrip(".")
    except Exception:
        return False
    return any(host == d or host.endswith(f".{d}") for d in ("instagram.com",))


def is_youtube_url(url: str) -> bool:
    """Return True if URL hostname belongs to YouTube."""
    try:
        host = (urlsplit(url).hostname or "").strip().lower().rstrip(".")
    except Exception:
        return False
    return any(host == d or host.endswith(f".{d}") for d in ("youtube.com", "youtu.be", "music.youtube.com"))


def _strip_ytdlp_noise(msg: str) -> str:
    """Remove raw yt-dlp bug-report/upgrade boilerplate before showing errors to users."""
    cleaned = msg.strip()
    cleaned = re.sub(r";?\s*please report this issue.*$", "", cleaned, flags=re.IGNORECASE | re.DOTALL)
    cleaned = re.sub(r"\s*See\s+https://github\.com/yt-dlp/\S+.*$", "", cleaned, flags=re.IGNORECASE | re.DOTALL)
    cleaned = re.sub(r"\s*Confirm you are on the latest version using\s+yt-dlp.*$", "", cleaned, flags=re.IGNORECASE | re.DOTALL)
    cleaned = re.sub(r"^ERROR:\s*(\[[^\]]+\]\s*[^:]+:\s*)?", "", cleaned, flags=re.IGNORECASE)
    cleaned = cleaned.strip().rstrip(";")
    return cleaned.splitlines()[0][:200] if cleaned else ""


def _friendly_download_error(
    exc: Exception,
    *,
    url: str = "",
    used_cookies: bool = False,
) -> str:
    msg = str(exc or "").strip()
    low = msg.lower()
    if "larger than max-filesize" in low or "max-filesize" in low or "exceeds" in low:
        return (
            "📦 This video is larger than Telegram's 50 MB bot upload limit.\n"
            "Try a shorter clip or download it on your PC."
        )
    if any(k in low for k in ("there is no video in this post", "no video could be found")):
        return "⚠️ No video was found in that post (it may be an image-only post)."
    if any(k in low for k in ("private video", "has been removed", "video is no longer available", "members-only")):
        return "⚠️ This video is private, members-only, or removed."
    if any(k in low for k in ("http error 429", "too many requests", "rate-limit reached", "rate limit")):
        if _is_instagram_url(url) and not used_cookies:
            return (
                "⏳ Instagram rate-limited the server (login/cookies required).\n"
                "Set INSTAGRAM_COOKIES_TXT (from a secondary account) in Render, or try again later."
            )
        return "⏳ This platform rate-limited the server. Please try again in a few minutes."
    if any(
        k in low
        for k in (
            "sign in to confirm",
            "not a bot",
            "login required",
            "empty media response",
            "requested content is not available",
            "checkpoint_required",
            "use --cookies",
            "cookies-from-browser",
            "age-restricted",
            "confirm your age",
        )
    ):
        if _is_instagram_url(url):
            if used_cookies:
                return (
                    "🔒 Instagram blocked this request even with cookies (cookies may have expired "
                    "or Instagram flagged the cloud IP). Refresh INSTAGRAM_COOKIES_TXT and try again."
                )
            return (
                "🔒 Instagram requires login/cookies for this video from a cloud server.\n"
                "Set INSTAGRAM_COOKIES_TXT (ideally from a secondary account) in Render env vars."
            )
        if is_youtube_url(url):
            if used_cookies:
                return (
                    "🔒 YouTube blocked this request even with cookies (cookies may have expired "
                    "or YouTube flagged the cloud IP). Refresh YOUTUBE_COOKIES_TXT and try again."
                )
            return (
                "🔒 YouTube blocked the cloud server IP (bot check).\n"
                "Set YOUTUBE_COOKIES_TXT in Render env vars (or run the bot locally) to enable YouTube downloads."
            )
        return (
            "🔒 This platform blocked the cloud server or requires login/cookies for this video.\n"
            "Public Facebook, X/Twitter, and Reddit links usually work best without cookies."
        )
    if any(
        k in low
        for k in (
            "no video formats found",
            "requested format is not available",
            "n challenge solving failed",
            "javascript runtime",
            "js runtime",
            "po token",
            "sabr",
        )
    ):
        if is_youtube_url(url):
            if used_cookies:
                return (
                    "⚠️ YouTube did not return any downloadable video formats for this link.\n"
                    "Try refreshing YOUTUBE_COOKIES_TXT or downloading a different quality/clip."
                )
            return (
                "⚠️ YouTube blocked downloadable formats on this server.\n"
                "Set YOUTUBE_COOKIES_TXT in Render env vars (and ensure Node.js/Deno is available) and redeploy."
            )
        return "⚠️ No downloadable video format was found at that link."
    if "drm" in low:
        return "🔒 DRM-protected videos cannot be downloaded."
    if any(k in low for k in ("video unavailable", "content isn't available", "unavailable")):
        return "⚠️ This video is private, unavailable, or removed."
    if "unsupported url" in low:
        return "⚠️ That link is not a supported video page."
    if isinstance(exc, VideoDownloadError):
        return str(exc)
    short = _strip_ytdlp_noise(msg) or type(exc).__name__
    return f"⚠️ Could not download this video: {short}"


_YOUTUBE_CLIENT_FALLBACKS_NO_COOKIES: tuple[list[str] | None, ...] = (
    None,  # yt-dlp default first (uses visionos / tv_samsung / etc.)
    ["android_vr", "android"],
    ["ios"],
    ["mweb", "web_safari"],
    ["tv_simply", "tv"],  # last: tv client can spuriously report DRM
)

_YOUTUBE_CLIENT_FALLBACKS_WITH_COOKIES: tuple[list[str] | None, ...] = (
    None,
    ["web_safari", "mweb"],
    ["tv_simply", "tv"],
)

# Backwards-compatible alias
_YOUTUBE_CLIENT_FALLBACKS = _YOUTUBE_CLIENT_FALLBACKS_NO_COOKIES


def detect_js_runtimes() -> dict[str, dict[str, str]]:
    """Detect installed JS runtimes supported by yt-dlp for YouTube EJS challenge solving."""
    runtimes: dict[str, dict[str, str]] = {}
    for name in ("deno", "node", "bun", "qjs", "quickjs"):
        path = shutil.which(name)
        if path:
            key = "quickjs" if name == "qjs" else name
            if key not in runtimes:
                runtimes[key] = {"path": path}
    return runtimes


def _has_ytdlp_ejs() -> bool:
    return importlib.util.find_spec("yt_dlp_ejs") is not None


def _decode_cookies_content(raw: str) -> str:
    """Decode raw Netscape cookies.txt text, literal-\\n escaped text, or base64-encoded text."""
    text = (raw or "").strip()
    if not text:
        return ""
    # Handle single-line env vars with escaped newlines
    if "\\n" in text and "\n" not in text:
        candidate = text.replace("\\r\\n", "\n").replace("\\n", "\n").strip()
        if "\t" in candidate or candidate.startswith("# Netscape"):
            return candidate + "\n"
    if "\t" in text or text.startswith("# Netscape") or text.startswith("# HTTP Cookie File"):
        return text + "\n"
    # Try base64 (common for pasting cookies.txt into Render env vars)
    compact = re.sub(r"\s+", "", text)
    try:
        decoded = base64.b64decode(compact, validate=True).decode("utf-8", errors="ignore").strip()
    except (binascii.Error, ValueError):
        return ""
    if "\t" in decoded or decoded.startswith("# Netscape") or decoded.startswith("# HTTP Cookie File"):
        return decoded + "\n"
    return ""


def _resolve_cookie_source(
    url: str,
    *,
    youtube_cookies_txt: str = "",
    instagram_cookies_txt: str = "",
    ytdlp_cookies_txt: str = "",
    ytdlp_cookies_file: str = "",
) -> tuple[str, str]:
    """Return (env_name_label, decoded_cookies_content) for the target URL, or ('', '')."""
    candidates: list[tuple[str, str]] = []
    if is_youtube_url(url) and youtube_cookies_txt:
        candidates.append(("YOUTUBE_COOKIES_TXT", youtube_cookies_txt))
    elif _is_instagram_url(url) and instagram_cookies_txt:
        candidates.append(("INSTAGRAM_COOKIES_TXT", instagram_cookies_txt))
    if ytdlp_cookies_txt:
        candidates.append(("YTDLP_COOKIES_TXT", ytdlp_cookies_txt))

    for label, raw in candidates:
        decoded = _decode_cookies_content(raw)
        if decoded:
            return label, decoded
        logger.warning("Ignoring invalid %s content (expected Netscape cookies.txt or base64).", label)

    if ytdlp_cookies_file:
        path = Path(ytdlp_cookies_file)
        if path.is_file():
            try:
                content = path.read_text(encoding="utf-8", errors="ignore")
                if content.strip():
                    return "YTDLP_COOKIES_FILE", content
            except Exception as exc:
                logger.warning("Could not read YTDLP_COOKIES_FILE (%s).", type(exc).__name__)
    return "", ""


def _is_retryable_client_error(exc: Exception, *, is_youtube: bool = False) -> bool:
    """Return True if switching YouTube player client may succeed without aborting early."""
    low = str(exc or "").lower()
    permanent_markers = (
        "max-filesize",
        "larger than",
        "unsupported url",
        "private video",
        "has been removed",
        "video is no longer available",
        "members-only",
    )
    if any(m in low for m in permanent_markers):
        return False
    # Only treat DRM as immediately permanent outside YouTube multi-client fallbacks
    # (YouTube's `tv` client can spuriously report "This video is DRM protected").
    if "drm" in low:
        return is_youtube
    retry_markers = (
        "sign in to confirm",
        "not a bot",
        "http error 403",
        "403: forbidden",
        "requested format is not available",
        "no video formats found",
        "failed to extract",
        "player response",
        "bot",
        "unable to download webpage",
        "consent",
        "challenge solving",
        "po token",
        "sabr",
        "empty media response",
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
    *,
    cookiefile: Path | None = None,
    force_ipv4: bool = True,
    js_runtimes: dict[str, dict[str, str]] | None = None,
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
    }
    if force_ipv4:
        opts["source_address"] = "0.0.0.0"
    if ffmpeg_path:
        opts["ffmpeg_location"] = ffmpeg_path
        opts["merge_output_format"] = "mp4"
    if cookiefile is not None:
        opts["cookiefile"] = str(cookiefile)
    runtimes = js_runtimes if js_runtimes is not None else detect_js_runtimes()
    if runtimes:
        opts["js_runtimes"] = runtimes
        if not _has_ytdlp_ejs():
            opts["remote_components"] = ["ejs:github"]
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


def _download_sync(
    url: str,
    tmpdir: Path,
    *,
    youtube_cookies_txt: str = "",
    instagram_cookies_txt: str = "",
    ytdlp_cookies_txt: str = "",
    ytdlp_cookies_file: str = "",
    force_ipv4: bool = True,
) -> DownloadedVideo:
    ffmpeg_path = get_ffmpeg_path()
    js_runtimes = detect_js_runtimes()
    cookie_label, cookie_content = _resolve_cookie_source(
        url,
        youtube_cookies_txt=youtube_cookies_txt,
        instagram_cookies_txt=instagram_cookies_txt,
        ytdlp_cookies_txt=ytdlp_cookies_txt,
        ytdlp_cookies_file=ytdlp_cookies_file,
    )
    used_cookies = bool(cookie_content)
    if is_youtube_url(url):
        attempts: tuple[list[str] | None, ...] = (
            _YOUTUBE_CLIENT_FALLBACKS_WITH_COOKIES if used_cookies else _YOUTUBE_CLIENT_FALLBACKS_NO_COOKIES
        )
    else:
        attempts = (None,)

    info: Any = None
    last_exc: Exception | None = None
    non_drm_exc: Exception | None = None
    with tempfile.TemporaryDirectory(prefix="ak_ck_") as cookie_tmpdir:
        cookiefile: Path | None = None
        if used_cookies:
            cookiefile = Path(cookie_tmpdir) / "cookies.txt"
            cookiefile.write_text(cookie_content, encoding="utf-8")
            try:
                os.chmod(cookiefile, 0o600)
            except OSError:
                pass
            logger.info("Using %s cookies for %s download.", cookie_label, urlsplit(url).hostname or "video")

        for idx, clients in enumerate(attempts):
            if idx > 0:
                _cleanup_dir_contents(tmpdir)
            opts = _build_ydl_opts(
                tmpdir,
                ffmpeg_path,
                youtube_clients=clients,
                cookiefile=cookiefile,
                force_ipv4=force_ipv4,
                js_runtimes=js_runtimes,
            )
            try:
                info = _extract_with_ytdlp(url, opts)
                last_exc = None
                non_drm_exc = None
                break
            except Exception as exc:
                last_exc = exc
                if "drm" not in str(exc or "").lower():
                    non_drm_exc = exc
                has_more = idx < len(attempts) - 1
                if has_more and _is_retryable_client_error(exc, is_youtube=is_youtube_url(url)):
                    logger.info(
                        "YouTube client %s blocked/failed (%s); trying fallback %s",
                        clients or "default",
                        _strip_ytdlp_noise(str(exc))[:120] or type(exc).__name__,
                        attempts[idx + 1],
                    )
                    continue
                raise

    if last_exc is not None:
        # Prefer reporting a non-DRM error (e.g. bot block / no formats) over a spurious tv-client DRM error
        raise non_drm_exc or last_exc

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
        youtube_cookies_txt: str = "",
        instagram_cookies_txt: str = "",
        ytdlp_cookies_txt: str = "",
        ytdlp_cookies_file: str = "",
        force_ipv4: bool = True,
    ) -> None:
        self.timeout_seconds = timeout_seconds
        self.min_interval_seconds = min_interval_seconds
        self.max_bytes = max_bytes
        self.youtube_cookies_txt = youtube_cookies_txt
        self.instagram_cookies_txt = instagram_cookies_txt
        self.ytdlp_cookies_txt = ytdlp_cookies_txt
        self.ytdlp_cookies_file = ytdlp_cookies_file
        self.force_ipv4 = force_ipv4
        self._custom_downloader_fn = downloader_fn
        self._semaphore = asyncio.Semaphore(1)
        self._last_download_at: float = 0.0

    def _has_cookies_for(self, url: str) -> bool:
        label, _ = _resolve_cookie_source(
            url,
            youtube_cookies_txt=self.youtube_cookies_txt,
            instagram_cookies_txt=self.instagram_cookies_txt,
            ytdlp_cookies_txt=self.ytdlp_cookies_txt,
            ytdlp_cookies_file=self.ytdlp_cookies_file,
        )
        return bool(label)

    def _run_download(self, url: str, tmpdir: Path) -> DownloadedVideo:
        if self._custom_downloader_fn is not None:
            return self._custom_downloader_fn(url, tmpdir)
        return _download_sync(
            url,
            tmpdir,
            youtube_cookies_txt=self.youtube_cookies_txt,
            instagram_cookies_txt=self.instagram_cookies_txt,
            ytdlp_cookies_txt=self.ytdlp_cookies_txt,
            ytdlp_cookies_file=self.ytdlp_cookies_file,
            force_ipv4=self.force_ipv4,
        )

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
                        asyncio.to_thread(self._run_download, url, tmpdir),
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
                    used_cookies = self._has_cookies_for(url)
                    raise VideoDownloadError(
                        _friendly_download_error(exc, url=url, used_cookies=used_cookies)
                    ) from exc

                if video.file_size > self.max_bytes:
                    mb = video.file_size / (1024 * 1024)
                    raise VideoDownloadError(
                        f"📦 Downloaded file ({mb:.1f} MB) exceeds Telegram's 50 MB bot upload limit."
                    )

                await on_ready(video)
