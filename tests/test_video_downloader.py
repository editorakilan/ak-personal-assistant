"""Security and handler tests for the hardened yt-dlp video downloader."""

from __future__ import annotations

import asyncio
import socket
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from bot.db import Database
from bot.gemini_service import GeminiService
from bot.handlers import AssistantHandlers
from bot.scheduler import ReminderScheduler
from bot.tools import ToolContext, ToolRegistry
from bot.video_service import (
    DownloadedVideo,
    VideoDownloader,
    VideoDownloadError,
    _build_ydl_opts,
    _decode_cookies_content,
    _download_sync,
    _friendly_download_error,
    _resolve_cookie_source,
    extract_standalone_video_url,
    is_youtube_url,
    validate_video_url,
)
from tests.test_voice_and_reminders import FakeGeminiClient, make_settings


@pytest.mark.parametrize(
    "bad_url",
    [
        "",
        "file:///etc/passwd",
        "ftp://example.com/video.mp4",
        "javascript:alert(1)",
        "http://localhost/video.mp4",
        "http://127.0.0.1/video.mp4",
        "http://169.254.169.254/latest/meta-data/",
        "http://10.0.0.5/internal.mp4",
        "http://192.168.1.10/cam.mp4",
        "http://172.16.0.2/a.mp4",
        "http://[::1]/loopback.mp4",
        "http://metadata.google.internal/computeMetadata/v1/",
        "https://evil.internal/video",
        "https://example.com/bad url with spaces",
    ],
)
def test_validate_video_url_blocks_ssrf_and_bad_schemes(bad_url: str):
    with pytest.raises(VideoDownloadError):
        validate_video_url(bad_url, resolve_dns=False)


def test_validate_video_url_blocks_dns_rebinding_to_private_ip():
    fake_addr = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("169.254.169.254", 443))]
    with patch("bot.video_service.socket.getaddrinfo", return_value=fake_addr):
        with pytest.raises(VideoDownloadError, match="blocked internal IP"):
            validate_video_url("https://tricky.example.com/video.mp4", resolve_dns=True)


def test_validate_video_url_allows_public_ip():
    fake_addr = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("142.250.190.78", 443))]
    with patch("bot.video_service.socket.getaddrinfo", return_value=fake_addr):
        assert validate_video_url("https://youtu.be/dQw4w9WgXcQ", resolve_dns=True) == "https://youtu.be/dQw4w9WgXcQ"


@pytest.mark.parametrize(
    "text,expected",
    [
        ("https://youtu.be/dQw4w9WgXcQ", "https://youtu.be/dQw4w9WgXcQ"),
        ("  https://www.youtube.com/watch?v=abc123  ", "https://www.youtube.com/watch?v=abc123"),
        ("https://x.com/user/status/123456", "https://x.com/user/status/123456"),
        ("https://www.instagram.com/reel/CxYz123/", "https://www.instagram.com/reel/CxYz123/"),
        ("https://www.facebook.com/watch/?v=999", "https://www.facebook.com/watch/?v=999"),
        ("https://fb.watch/abc123/", "https://fb.watch/abc123/"),
        ("https://www.reddit.com/r/videos/comments/abc/title/", "https://www.reddit.com/r/videos/comments/abc/title/"),
        ("summarize this https://youtu.be/dQw4w9WgXcQ", None),
        ("https://example.com/article", None),
        ("hello bot", None),
    ],
)
def test_extract_standalone_video_url(text: str, expected: str | None):
    assert extract_standalone_video_url(text) == expected


@pytest.mark.asyncio
async def test_video_downloader_cleans_up_temp_dir_and_rejects_oversize():
    created_dirs: list[Path] = []

    def fake_ok_dl(url: str, tmpdir: Path) -> DownloadedVideo:
        created_dirs.append(tmpdir)
        f = tmpdir / "video.mp4"
        f.write_bytes(b"0" * 1024)
        return DownloadedVideo(
            file_path=f,
            file_size=1024,
            title="Test Video",
            extractor="Youtube",
            webpage_url=url,
            height=1080,
            duration=12,
        )

    fake_addr = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443))]
    seen_file = False

    async def on_ready(v: DownloadedVideo) -> None:
        nonlocal seen_file
        assert v.file_path.exists()
        seen_file = True

    with patch("bot.video_service.socket.getaddrinfo", return_value=fake_addr):
        downloader = VideoDownloader(min_interval_seconds=0.0, downloader_fn=fake_ok_dl)
        await downloader.download_and_send("https://youtu.be/abc", on_ready)
        assert seen_file is True
        assert created_dirs and not created_dirs[0].exists()

        # Oversize rejection + cleanup
        oversize_dirs: list[Path] = []

        def fake_big_dl(url: str, tmpdir: Path) -> DownloadedVideo:
            oversize_dirs.append(tmpdir)
            f = tmpdir / "video.mp4"
            f.write_bytes(b"x" * 2048)
            return DownloadedVideo(
                file_path=f,
                file_size=2048,
                title="Huge Video",
                extractor="Youtube",
                webpage_url=url,
            )

        big_downloader = VideoDownloader(min_interval_seconds=0.0, max_bytes=1024, downloader_fn=fake_big_dl)
        with pytest.raises(VideoDownloadError, match="50 MB"):
            await big_downloader.download_and_send("https://youtu.be/big", on_ready)
        assert oversize_dirs and not oversize_dirs[0].exists()


@pytest.mark.asyncio
async def test_video_downloader_enforces_rate_limit_and_friendly_errors():
    def fake_dl(url: str, tmpdir: Path) -> DownloadedVideo:
        f = tmpdir / "video.mp4"
        f.write_bytes(b"ok")
        return DownloadedVideo(f, 2, "T", "X", url)

    fake_addr = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443))]
    with patch("bot.video_service.socket.getaddrinfo", return_value=fake_addr):
        dl = VideoDownloader(min_interval_seconds=10.0, downloader_fn=fake_dl)
        await dl.download_and_send("https://x.com/u/status/1", AsyncMock())
        with pytest.raises(VideoDownloadError, match="Please wait"):
            await dl.download_and_send("https://x.com/u/status/2", AsyncMock())

    assert "50 MB" in _friendly_download_error(Exception("File is larger than max-filesize"))
    assert "DRM" in _friendly_download_error(Exception("This video is DRM protected"))
    assert "login/cookies" in _friendly_download_error(Exception("Sign in to confirm you're not a bot"))
    assert "not a supported" in _friendly_download_error(Exception("Unsupported URL: https://foo.bar"))


@pytest.mark.asyncio
async def test_handlers_dl_and_auto_detect_video_link(tmp_path: Path):
    settings = make_settings(tmp_path)
    db = Database(settings.database_path, tz=settings.tz)
    scheduler = ReminderScheduler(settings.scheduler_db_path, db=db, tz=settings.tz)
    fake_client = FakeGeminiClient([SimpleNamespace(text="Gemini replied to question!", function_calls=[])])
    gemini = GeminiService(settings=settings, db=db, client=fake_client)
    ctx = ToolContext(db=db, scheduler=scheduler, tz=settings.tz, chat_id=settings.telegram_chat_id)
    tools = ToolRegistry(ctx)

    mock_dl = SimpleNamespace(download_and_send=AsyncMock())
    handlers = AssistantHandlers(
        settings=settings,
        db=db,
        scheduler=scheduler,
        gemini=gemini,
        tools=tools,
        tool_ctx=ctx,
        video_downloader=mock_dl,
    )

    # Unauthorized user blocked on /dl
    unauth_msg = SimpleNamespace(reply_text=AsyncMock())
    await handlers.dl_cmd(
        SimpleNamespace(effective_chat=SimpleNamespace(id=999999), message=unauth_msg),
        SimpleNamespace(args=["https://youtu.be/abc"]),
    )
    unauth_msg.reply_text.assert_not_called()
    mock_dl.download_and_send.assert_not_called()

    # /dl with no args shows usage
    usage_msg = SimpleNamespace(reply_text=AsyncMock())
    await handlers.dl_cmd(
        SimpleNamespace(effective_chat=SimpleNamespace(id=settings.telegram_chat_id), message=usage_msg),
        SimpleNamespace(args=[]),
    )
    assert "Usage:" in usage_msg.reply_text.call_args[0][0]

    # Standalone video link auto-triggers download instead of Gemini
    status_msg = SimpleNamespace(edit_text=AsyncMock(), delete=AsyncMock())
    link_msg = SimpleNamespace(
        text="https://www.instagram.com/reel/CxYz123/",
        reply_text=AsyncMock(return_value=status_msg),
        reply_video=AsyncMock(),
        forward_origin=None,
        forward_date=None,
    )
    await handlers.text_handler(
        SimpleNamespace(effective_chat=SimpleNamespace(id=settings.telegram_chat_id), message=link_msg),
        SimpleNamespace(),
    )
    mock_dl.download_and_send.assert_awaited_once()
    assert mock_dl.download_and_send.call_args[0][0] == "https://www.instagram.com/reel/CxYz123/"

    # Question containing a link still goes to Gemini
    mock_dl.download_and_send.reset_mock()
    q_msg = SimpleNamespace(
        text="summarize this https://youtu.be/abc",
        reply_text=AsyncMock(),
        forward_origin=None,
        forward_date=None,
    )
    await handlers.text_handler(
        SimpleNamespace(effective_chat=SimpleNamespace(id=settings.telegram_chat_id), message=q_msg),
        SimpleNamespace(),
    )
    mock_dl.download_and_send.assert_not_called()
    assert "Gemini replied to question!" in q_msg.reply_text.call_args[0][0]


def test_youtube_client_fallback_retries_and_succeeds(tmp_path: Path):
    assert is_youtube_url("https://youtu.be/abc") is True
    assert is_youtube_url("https://www.youtube.com/watch?v=abc") is True
    assert is_youtube_url("https://www.instagram.com/reel/abc/") is False

    seen_clients: list[list[str] | None] = []

    def fake_extract(url: str, opts: dict):
        clients = opts.get("extractor_args", {}).get("youtube", {}).get("player_client")
        seen_clients.append(clients)
        if len(seen_clients) == 1:
            # Drop a partial file that should be cleaned up before retry
            (tmp_path / "video.mp4.part").write_bytes(b"partial")
            raise Exception("Sign in to confirm you're not a bot")
        assert not (tmp_path / "video.mp4.part").exists()
        (tmp_path / "video.mp4").write_bytes(b"okvideo")
        return {"title": "Clip", "extractor_key": "Youtube", "webpage_url": url, "height": 720, "duration": 5}

    with patch("bot.video_service._extract_with_ytdlp", side_effect=fake_extract):
        with patch("bot.video_service.get_ffmpeg_path", return_value=None):
            vid = _download_sync("https://youtu.be/abc", tmp_path)

    assert vid.title == "Clip"
    assert vid.height == 720
    assert seen_clients == [None, ["android_vr", "android"]]


def test_youtube_permanent_error_does_not_retry(tmp_path: Path):
    calls = 0

    def fake_extract(url: str, opts: dict):
        nonlocal calls
        calls += 1
        raise Exception("File is larger than max-filesize")

    with patch("bot.video_service._extract_with_ytdlp", side_effect=fake_extract):
        with patch("bot.video_service.get_ffmpeg_path", return_value=None):
            with pytest.raises(Exception, match="max-filesize"):
                _download_sync("https://youtu.be/big", tmp_path)

    assert calls == 1


def test_non_youtube_url_uses_single_attempt(tmp_path: Path):
    calls = 0

    def fake_extract(url: str, opts: dict):
        nonlocal calls
        calls += 1
        assert "extractor_args" not in opts
        raise Exception("Sign in to confirm you're not a bot")

    with patch("bot.video_service._extract_with_ytdlp", side_effect=fake_extract):
        with patch("bot.video_service.get_ffmpeg_path", return_value=None):
            with pytest.raises(Exception, match="Sign in"):
                _download_sync("https://www.instagram.com/reel/abc/", tmp_path)

    assert calls == 1


def test_youtube_spurious_drm_error_retries_and_succeeds(tmp_path: Path):
    seen_clients: list[list[str] | None] = []

    def fake_extract(url: str, opts: dict):
        clients = opts.get("extractor_args", {}).get("youtube", {}).get("player_client")
        seen_clients.append(clients)
        if len(seen_clients) == 1:
            raise Exception("ERROR: [youtube] abc: This video is DRM protected")
        (tmp_path / "video.mp4").write_bytes(b"okvideo")
        return {"title": "Clip", "extractor_key": "Youtube", "webpage_url": url, "height": 720, "duration": 5}

    with patch("bot.video_service._extract_with_ytdlp", side_effect=fake_extract):
        with patch("bot.video_service.get_ffmpeg_path", return_value=None):
            vid = _download_sync("https://youtu.be/abc", tmp_path)

    assert vid.title == "Clip"
    assert seen_clients == [None, ["android_vr", "android"]]


def test_friendly_errors_strip_ytdlp_and_guide_cookies():
    yt_raw = Exception(
        "ERROR: [youtube] jNQXAC9IVRw: No video formats found!; please report this issue on "
        "https://github.com/yt-dlp/yt-dlp/issues?q= , filling out the appropriate issue template. "
        "Confirm you are on the latest version using yt-dlp -U"
    )
    msg = _friendly_download_error(yt_raw, url="https://youtu.be/jNQXAC9IVRw", used_cookies=False)
    assert "yt-dlp" not in msg.lower()
    assert "YOUTUBE_COOKIES_TXT" in msg

    ig_raw = Exception(
        "ERROR: [Instagram] C8x: Instagram sent an empty media response. "
        "See https://github.com/yt-dlp/yt-dlp/wiki/FAQ"
    )
    ig_msg = _friendly_download_error(ig_raw, url="https://www.instagram.com/reel/C8x/", used_cookies=False)
    assert "yt-dlp" not in ig_msg.lower()
    assert "INSTAGRAM_COOKIES_TXT" in ig_msg

    ig_expired = _friendly_download_error(ig_raw, url="https://www.instagram.com/reel/C8x/", used_cookies=True)
    assert "expired" in ig_expired.lower()

    unknown_raw = Exception(
        "ERROR: [youtube] xyz: Weird failure; please report this issue on https://github.com/yt-dlp/yt-dlp/issues"
    )
    unknown_msg = _friendly_download_error(unknown_raw, url="https://youtu.be/xyz")
    assert "yt-dlp" not in unknown_msg.lower()
    assert "Weird failure" in unknown_msg


def test_cookie_decoding_and_resolution_survives_retry(tmp_path: Path):
    import base64

    netscape = "# Netscape HTTP Cookie File\n.youtube.com\tTRUE\t/\tTRUE\t9999999999\tSID\tabc\n"
    escaped = netscape.replace("\n", "\\n")
    b64 = base64.b64encode(netscape.encode("utf-8")).decode("ascii")

    assert "\tSID\t" in _decode_cookies_content(netscape)
    assert "\tSID\t" in _decode_cookies_content(escaped)
    assert "\tSID\t" in _decode_cookies_content(b64)
    assert _decode_cookies_content("not valid cookies") == ""

    label, content = _resolve_cookie_source(
        "https://www.instagram.com/reel/abc/",
        youtube_cookies_txt=netscape,
        instagram_cookies_txt=b64,
    )
    assert label == "INSTAGRAM_COOKIES_TXT"
    assert "\tSID\t" in content

    # Verify cookiefile is preserved across retries and deleted afterward
    cookie_paths: list[Path] = []

    def fake_extract(url: str, opts: dict):
        cf = Path(opts["cookiefile"])
        assert cf.exists()
        assert tmp_path not in cf.parents
        cookie_paths.append(cf)
        if len(cookie_paths) == 1:
            (tmp_path / "video.mp4.part").write_bytes(b"partial")
            raise Exception("HTTP Error 403: Forbidden")
        (tmp_path / "video.mp4").write_bytes(b"okvideo")
        return {"title": "AuthClip", "extractor_key": "Youtube", "webpage_url": url}

    with patch("bot.video_service._extract_with_ytdlp", side_effect=fake_extract):
        with patch("bot.video_service.get_ffmpeg_path", return_value=None):
            vid = _download_sync(
                "https://youtu.be/abc",
                tmp_path,
                youtube_cookies_txt=b64,
            )

    assert vid.title == "AuthClip"
    assert len(cookie_paths) == 2
    assert not cookie_paths[0].exists()


def test_build_ydl_opts_js_runtime_ipv4_and_no_forced_ua(tmp_path: Path):
    opts = _build_ydl_opts(
        tmp_path,
        None,
        force_ipv4=True,
        js_runtimes={"node": {"path": "node"}},
    )
    assert opts["source_address"] == "0.0.0.0"
    assert opts["js_runtimes"] == {"node": {"path": "node"}}
    assert "http_headers" not in opts
