"""Tests for voice transcription, reminders, APScheduler SQLite persistence, and security."""

from __future__ import annotations

import logging
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from bot.config import SecretRedactingFilter, Settings, load_vocab
from bot.db import Database
from bot.gemini_service import GeminiRateLimitError, GeminiService
from bot.handlers import AssistantHandlers
from bot.scheduler import ReminderScheduler, fire_reminder_job, set_scheduler_runtime, SchedulerRuntime
from bot.tools import ToolContext, ToolRegistry


def make_settings(tmp_path: Path, **overrides) -> Settings:
    vocab_file = tmp_path / "vocab.txt"
    vocab_file.write_text("# comment\nTanglish\nAPScheduler\n", encoding="utf-8")
    defaults = dict(
        telegram_bot_token="123456:SECRET_TELEGRAM_TOKEN",
        telegram_chat_id=999888777,
        gemini_api_key="AIzaSECRET_GEMINI_KEY",
        gemini_model="gemini-2.5-flash-lite",
        timezone_name="Asia/Kolkata",
        max_voice_seconds=180,
        default_mode="tamil",
        daily_usage_limit=10,
        database_path=tmp_path / "assistant.db",
        scheduler_db_path=tmp_path / "scheduler.db",
        vocab_file=vocab_file,
        contacts_file=tmp_path / "contacts.json",
        google_credentials_file=tmp_path / "credentials.json",
        google_token_file=tmp_path / "token.json",
    )
    defaults.update(overrides)
    return Settings(**defaults)


class FakeGeminiClient:
    """Minimal async stub for google.genai.Client."""

    def __init__(self, responses: list[object]) -> None:
        self._responses = list(responses)
        self.calls: list[dict] = []
        self.aio = SimpleNamespace(models=SimpleNamespace(generate_content=self._generate_content))

    async def _generate_content(self, **kwargs):
        self.calls.append(kwargs)
        nxt = self._responses.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return nxt


def test_secret_redacting_filter():
    flt = SecretRedactingFilter(["123456:SECRET_TELEGRAM_TOKEN", "AIzaSECRET_GEMINI_KEY"])
    record = logging.LogRecord(
        name="test",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg="Calling https://api.telegram.org/bot123456:SECRET_TELEGRAM_TOKEN/getMe with %s",
        args=("AIzaSECRET_GEMINI_KEY",),
        exc_info=None,
    )
    flt.filter(record)
    assert "SECRET_TELEGRAM_TOKEN" not in record.msg
    assert "SECRET_GEMINI_KEY" not in record.args[0]
    assert "[REDACTED]" in record.msg


def test_load_vocab(tmp_path: Path):
    vocab = tmp_path / "vocab.txt"
    vocab.write_text("# header\n\nAkilan\nFastAPI\n", encoding="utf-8")
    assert load_vocab(vocab) == ["Akilan", "FastAPI"]


@pytest.mark.asyncio
async def test_voice_transcription_modes_and_vocab(tmp_path: Path):
    settings = make_settings(tmp_path)
    db = Database(settings.database_path, tz=settings.tz)
    fake_client = FakeGeminiClient(
        [
            SimpleNamespace(text="நாளைக்கு 6 மணிக்கு meeting இருக்கு", function_calls=[]),
            SimpleNamespace(text="naalaiku 6 mani ku meeting iruku", function_calls=[]),
            SimpleNamespace(text="There is a meeting tomorrow at 6 o'clock.", function_calls=[]),
        ]
    )
    gemini = GeminiService(settings=settings, db=db, client=fake_client)

    t1, warn1 = await gemini.transcribe_voice(b"fake-ogg-bytes", mode="tamil")
    assert "நாளைக்கு" in t1
    assert warn1 is None
    assert fake_client.calls[0]["contents"][0].inline_data.mime_type == "audio/ogg"
    assert "APScheduler" in fake_client.calls[0]["contents"][1]

    t2, _ = await gemini.transcribe_voice(b"fake-ogg-bytes", mode="tanglish")
    assert "naalaiku" in t2
    assert "Roman/Latin" in fake_client.calls[1]["contents"][1]

    t3, _ = await gemini.transcribe_voice(b"fake-ogg-bytes", mode="english")
    assert "meeting tomorrow" in t3
    assert "translation" in fake_client.calls[2]["contents"][1].lower()
    assert fake_client.calls[0]["model"] == "gemini-3.5-flash"
    assert fake_client.calls[0]["config"].temperature == 0.0

    # Fallback to gemini_model when gemini_transcribe_model errors
    fb_client = FakeGeminiClient(
        [
            RuntimeError("429 RESOURCE_EXHAUSTED"),
            SimpleNamespace(text="fallback ok", function_calls=[]),
        ]
    )
    fb_gemini = GeminiService(settings=settings, db=db, client=fb_client)
    fb_txt, _ = await fb_gemini.transcribe_voice(b"fake-ogg-bytes", mode="tanglish")
    assert fb_txt == "fallback ok"
    assert fb_client.calls[0]["model"] == "gemini-3.5-flash"
    assert fb_client.calls[1]["model"] == "gemini-2.5-flash-lite"


@pytest.mark.asyncio
async def test_voice_handler_too_long_and_unauthorized(tmp_path: Path):
    settings = make_settings(tmp_path, max_voice_seconds=120)
    db = Database(settings.database_path, tz=settings.tz)
    scheduler = ReminderScheduler(settings.scheduler_db_path, db=db, tz=settings.tz)
    fake_client = FakeGeminiClient([])
    gemini = GeminiService(settings=settings, db=db, client=fake_client)
    tools = ToolRegistry(ToolContext(db=db, scheduler=scheduler, tz=settings.tz, chat_id=settings.telegram_chat_id))
    handlers = AssistantHandlers(settings=settings, db=db, scheduler=scheduler, gemini=gemini, tools=tools)

    # Unauthorized chat ID must be ignored
    unauth_update = SimpleNamespace(
        effective_chat=SimpleNamespace(id=111111),
        message=SimpleNamespace(reply_text=AsyncMock(), voice=SimpleNamespace(duration=10, file_size=100)),
    )
    await handlers.voice_handler(unauth_update, SimpleNamespace(args=[]))
    unauth_update.message.reply_text.assert_not_called()

    # Too long voice note must tell user without calling Gemini
    long_update = SimpleNamespace(
        effective_chat=SimpleNamespace(id=settings.telegram_chat_id),
        message=SimpleNamespace(
            reply_text=AsyncMock(),
            voice=SimpleNamespace(duration=250, file_size=1000),
        ),
    )
    await handlers.voice_handler(long_update, SimpleNamespace(args=[]))
    long_update.message.reply_text.assert_called_once()
    assert "exceeds" in long_update.message.reply_text.call_args[0][0]
    assert len(fake_client.calls) == 0


@pytest.mark.asyncio
async def test_voice_triggers_reminder_tool_and_usage_warning(tmp_path: Path):
    settings = make_settings(tmp_path, daily_usage_limit=5)  # 80% = 4
    db = Database(settings.database_path, tz=settings.tz)
    scheduler = ReminderScheduler(settings.scheduler_db_path, db=db, tz=settings.tz)
    bot = SimpleNamespace(send_message=AsyncMock())
    scheduler.start(bot=bot, chat_id=settings.telegram_chat_id)

    # Voice triggers reminder creation (with autoconfirm on for immediate scheduling)
    db.set_autoconfirm(True)
    try:
        future_iso = (datetime.now(settings.tz) + timedelta(days=1)).replace(hour=6, minute=0, second=0, microsecond=0).isoformat()
        fc = SimpleNamespace(
            name="add_reminder",
            args={"text": "Wake up & prep", "datetime_iso": future_iso, "category": "personal", "recurrence": "none"},
        )
        fake_client = FakeGeminiClient(
            [
                # 1. transcribe_voice
                SimpleNamespace(text="naalaiku 6 mani ku wake up", function_calls=[]),
                # 2. process_message -> tool call
                SimpleNamespace(
                    text="",
                    function_calls=[fc],
                    candidates=[SimpleNamespace(content=None)],
                ),
                # 3. process_message -> final text
                SimpleNamespace(text="Reminder #1 set for tomorrow 06:00.", function_calls=[]),
                # 4. extra call to hit 4/5 = 80% warning
                SimpleNamespace(text="Got it!", function_calls=[]),
            ]
        )
        gemini = GeminiService(settings=settings, db=db, client=fake_client)
        tools = ToolRegistry(
            ToolContext(
                db=db,
                scheduler=scheduler,
                tz=settings.tz,
                chat_id=settings.telegram_chat_id,
                pending_ui_actions=[],
            )
        )
        handlers = AssistantHandlers(settings=settings, db=db, scheduler=scheduler, gemini=gemini, tools=tools)

        async def fake_download(buf: bytearray):
            buf.extend(b"oggdata")

        tg_file = SimpleNamespace(download_as_bytearray=fake_download)
        voice_obj = SimpleNamespace(duration=15, file_size=500, get_file=AsyncMock(return_value=tg_file))
        update = SimpleNamespace(
            effective_chat=SimpleNamespace(id=settings.telegram_chat_id),
            message=SimpleNamespace(reply_text=AsyncMock(), voice=voice_obj),
        )
        await handlers.voice_handler(update, SimpleNamespace(args=[]))

        replies = [call.args[0] for call in update.message.reply_text.call_args_list]
        assert any("Transcript (tamil)" in r for r in replies)
        assert any("Reminder #1 set" in r for r in replies)

        reminders = db.list_reminders()
        assert len(reminders) == 1
        assert reminders[0].text == "Wake up & prep"
        assert scheduler.scheduler.get_job(f"reminder_{reminders[0].id}") is not None

        # 4th API call triggers 80% warning
        text_update = SimpleNamespace(
            effective_chat=SimpleNamespace(id=settings.telegram_chat_id),
            message=SimpleNamespace(reply_text=AsyncMock(), text="Thanks"),
        )
        await handlers.text_handler(text_update, SimpleNamespace(args=[]))
        text_replies = [call.args[0] for call in text_update.message.reply_text.call_args_list]
        assert any("80%" in r for r in text_replies)
    finally:
        scheduler.shutdown()


@pytest.mark.asyncio
async def test_reminder_persists_across_restart_and_fires_buttons(tmp_path: Path):
    settings = make_settings(tmp_path)
    db = Database(settings.database_path, tz=settings.tz)
    bot = SimpleNamespace(send_message=AsyncMock())

    # Scheduler 1 creates reminder and shuts down
    sched1 = ReminderScheduler(settings.scheduler_db_path, db=db, tz=settings.tz)
    sched1.start(bot=bot, chat_id=settings.telegram_chat_id)
    run_at = (datetime.now(settings.tz) + timedelta(hours=2)).isoformat()
    rem = sched1.schedule_reminder(text="Submit application", datetime_iso=run_at, category="job", recurrence="weekdays")
    sched1.shutdown()

    # Scheduler 2 boots from same SQLite job store
    sched2 = ReminderScheduler(settings.scheduler_db_path, db=db, tz=settings.tz)
    sched2.start(bot=bot, chat_id=settings.telegram_chat_id)
    # Voice triggers reminder creation (with autoconfirm on for immediate scheduling)
    db.set_autoconfirm(True)
    try:
        persisted_job = sched2.scheduler.get_job(f"reminder_{rem.id}")
        assert persisted_job is not None

        # Simulate firing job
        set_scheduler_runtime(SchedulerRuntime(db=db, bot=bot, chat_id=settings.telegram_chat_id, tz=settings.tz))
        await fire_reminder_job(rem.id)
        bot.send_message.assert_awaited_once()
        kwargs = bot.send_message.call_args.kwargs
        assert "Submit application" in kwargs["text"]
        buttons = [btn.text for row in kwargs["reply_markup"].inline_keyboard for btn in row]
        assert buttons == ["✅ Done", "⏰ Snooze 10m", "🕐 Snooze 1h", "📅 Tomorrow"]

        # Snooze & delete
        snooze_dt = sched2.snooze_reminder(rem.id, "snz10m")
        assert snooze_dt is not None
        assert sched2.scheduler.get_job(f"snooze_{rem.id}") is not None

        deleted = sched2.delete_reminder(rem.id)
        assert deleted is not None
        assert sched2.scheduler.get_job(f"reminder_{rem.id}") is None
        assert sched2.scheduler.get_job(f"snooze_{rem.id}") is None
    finally:
        sched2.shutdown()


@pytest.mark.asyncio
async def test_mode_list_delete_memory_and_429(tmp_path: Path):
    settings = make_settings(tmp_path)
    db = Database(settings.database_path, tz=settings.tz)
    scheduler = ReminderScheduler(settings.scheduler_db_path, db=db, tz=settings.tz)
    bot = SimpleNamespace(send_message=AsyncMock())
    scheduler.start(bot=bot, chat_id=settings.telegram_chat_id)

    # Voice triggers reminder creation (with autoconfirm on for immediate scheduling)
    db.set_autoconfirm(True)
    try:
        fake_client = FakeGeminiClient([RuntimeError("429 RESOURCE_EXHAUSTED")])
        gemini = GeminiService(settings=settings, db=db, client=fake_client)
        tools = ToolRegistry(ToolContext(db=db, scheduler=scheduler, tz=settings.tz, chat_id=settings.telegram_chat_id))
        handlers = AssistantHandlers(settings=settings, db=db, scheduler=scheduler, gemini=gemini, tools=tools)

        # /mode tanglish
        msg = SimpleNamespace(reply_text=AsyncMock())
        upd = SimpleNamespace(effective_chat=SimpleNamespace(id=settings.telegram_chat_id), message=msg)
        await handlers.mode_cmd(upd, SimpleNamespace(args=["tanglish"]))
        assert db.get_voice_mode() == "tanglish"

        # /list filtered
        t = (datetime.now(settings.tz) + timedelta(hours=1)).isoformat()
        r1 = scheduler.schedule_reminder("Job task", t, category="job")
        scheduler.schedule_reminder("Work task", t, category="work")

        list_msg = SimpleNamespace(reply_text=AsyncMock())
        list_upd = SimpleNamespace(effective_chat=SimpleNamespace(id=settings.telegram_chat_id), message=list_msg)
        await handlers.list_cmd(list_upd, SimpleNamespace(args=["job"]))
        list_out = list_msg.reply_text.call_args[0][0]
        assert "Job task" in list_out
        assert "Work task" not in list_out

        # /delete
        del_msg = SimpleNamespace(reply_text=AsyncMock())
        del_upd = SimpleNamespace(effective_chat=SimpleNamespace(id=settings.telegram_chat_id), message=del_msg)
        await handlers.delete_cmd(del_upd, SimpleNamespace(args=[str(r1.id)]))
        assert db.get_reminder(r1.id) is None

        # Short memory cap at 10
        for i in range(12):
            db.append_chat_message(settings.telegram_chat_id, "user", f"msg-{i}", max_messages=10)
        hist = db.get_chat_history(settings.telegram_chat_id, limit=10)
        assert len(hist) == 10
        assert hist[0][1] == "msg-2"

        # 429 friendly handling
        rate_msg = SimpleNamespace(reply_text=AsyncMock(), text="hello")
        rate_upd = SimpleNamespace(effective_chat=SimpleNamespace(id=settings.telegram_chat_id), message=rate_msg)
        await handlers.text_handler(rate_upd, SimpleNamespace(args=[]))
        assert "429" in rate_msg.reply_text.call_args[0][0]
    finally:
        scheduler.shutdown()
