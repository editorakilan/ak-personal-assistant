"""Tests for reliability (A), news (B), productivity (C), and security (D) improvements."""

from __future__ import annotations

import csv
import io
import json
from datetime import datetime, timedelta, timezone
from email.utils import format_datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from bot.briefs import build_export_csv, build_morning_brief, build_weekly_review
from bot.calendar_service import SCOPES
from bot.contacts import ContactsBook
from bot.db import Database
from bot.gemini_service import GeminiService
from bot.handlers import AssistantHandlers
from bot.news_service import NewsService
from bot.scheduler import (
    MAX_OVERDUE_NUDGES,
    MISFIRE_GRACE_SECONDS,
    ReminderScheduler,
    SchedulerRuntime,
    fire_reminder_job,
    format_ist_datetime,
    set_scheduler_runtime,
)
from bot.tools import ToolContext, ToolRegistry
from tests.test_voice_and_reminders import FakeGeminiClient, make_settings


_RSS_NOW = datetime.now(timezone.utc)
SAMPLE_RSS_XML = f"""<?xml version="1.0" encoding="UTF-8" ?>
<rss version="2.0">
  <channel>
    <title>Cinema &amp; Media Feed</title>
    <item>
      <title>Dolby Vision 2.0 expands to more post-production studios</title>
      <link>https://example.com/dolby-vision</link>
      <description>Dolby announced wider studio adoption across India and US.</description>
      <pubDate>{format_datetime(_RSS_NOW - timedelta(hours=1), usegmt=True)}</pubDate>
    </item>
    <item>
      <title>Dolby Vision 2.0 expands to more post-production studios</title>
      <link>https://example.com/dolby-vision?utm_source=dup</link>
      <description>Duplicate link should be removed.</description>
      <pubDate>{format_datetime(_RSS_NOW - timedelta(hours=2), usegmt=True)}</pubDate>
    </item>
    <item>
      <title>Short headline</title>
      <link>https://example.com/thin</link>
      <description></description>
      <pubDate>{format_datetime(_RSS_NOW - timedelta(hours=3), usegmt=True)}</pubDate>
    </item>
  </channel>
</rss>
"""


# === A. RELIABILITY ===
@pytest.mark.asyncio
async def test_apscheduler_misfire_recovery_and_nudges(tmp_path: Path):
    settings = make_settings(tmp_path)
    db = Database(settings.database_path, tz=settings.tz)
    bot = SimpleNamespace(send_message=AsyncMock())

    # 1. Schedule a reminder in the past (missed during downtime within 86400s)
    sched1 = ReminderScheduler(settings.scheduler_db_path, db=db, tz=settings.tz)
    assert sched1.scheduler._job_defaults["misfire_grace_time"] == MISFIRE_GRACE_SECONDS == 86400
    assert sched1.scheduler._job_defaults["coalesce"] is True
    sched1.start(bot=bot, chat_id=settings.telegram_chat_id)
    past_iso = (datetime.now(settings.tz) - timedelta(minutes=10)).isoformat()
    rem = sched1.schedule_reminder("Missed call", past_iso, category="personal")
    sched1.shutdown()

    # 2. Restart scheduler -> verifies recovered_missed_count == 1
    sched2 = ReminderScheduler(settings.scheduler_db_path, db=db, tz=settings.tz)
    recovered = sched2.start(bot=bot, chat_id=settings.telegram_chat_id)
    try:
        assert recovered >= 1
        set_scheduler_runtime(
            SchedulerRuntime(db=db, bot=bot, chat_id=settings.telegram_chat_id, tz=settings.tz, scheduler=sched2)
        )

        # Fire initial reminder + 3 overdue nudges -> stops at 3
        await fire_reminder_job(rem.id, is_snooze=False, nudge_num=0)
        assert sched2.scheduler.get_job(f"nudge_{rem.id}") is not None
        assert db.get_reminder(rem.id).nudge_count == 1

        await fire_reminder_job(rem.id, is_snooze=False, nudge_num=MAX_OVERDUE_NUDGES)
        assert "Overdue Reminder Nudge (3/3)" in bot.send_message.call_args.kwargs["text"]
        assert db.get_reminder(rem.id).nudge_count == 1  # unchanged, no 4th nudge scheduled

        # Marking Done removes any scheduled nudge job
        sched2.complete_reminder(rem.id)
        assert sched2.scheduler.get_job(f"nudge_{rem.id}") is None
    finally:
        sched2.shutdown()


@pytest.mark.asyncio
async def test_reminder_confirmation_change_time_cancel_and_autoconfirm(tmp_path: Path):
    settings = make_settings(tmp_path)
    db = Database(settings.database_path, tz=settings.tz)
    scheduler = ReminderScheduler(settings.scheduler_db_path, db=db, tz=settings.tz)
    bot = SimpleNamespace(send_message=AsyncMock())
    scheduler.start(bot=bot, chat_id=settings.telegram_chat_id)

    try:
        target_dt = datetime(2026, 12, 12, 18, 0, 0, tzinfo=settings.tz)
        assert format_ist_datetime(target_dt, settings.tz) == "Sat 12 Dec 2026, 6:00 PM IST"

        fc = SimpleNamespace(
            name="add_reminder",
            args={
                "text": "Call mentor",
                "datetime_iso": target_dt.isoformat(),
                "category": "work",
                "recurrence": "none",
            },
        )
        fake_client = FakeGeminiClient(
            [
                SimpleNamespace(text="", function_calls=[fc], candidates=[SimpleNamespace(content=None)]),
                SimpleNamespace(text="Please confirm the reminder.", function_calls=[]),
                # For parse_time_expression after clicking "Change time"
                SimpleNamespace(text="2026-12-12T19:30:00+05:30", function_calls=[]),
            ]
        )
        gemini = GeminiService(settings=settings, db=db, client=fake_client)
        ctx = ToolContext(db=db, scheduler=scheduler, tz=settings.tz, chat_id=settings.telegram_chat_id, bot=bot)
        tools = ToolRegistry(ctx)
        handlers = AssistantHandlers(
            settings=settings, db=db, scheduler=scheduler, gemini=gemini, tools=tools, tool_ctx=ctx
        )

        # Default autoconfirm is off -> creates awaiting_confirm without scheduling job yet
        assert db.get_autoconfirm() is False
        upd = SimpleNamespace(
            effective_chat=SimpleNamespace(id=settings.telegram_chat_id),
            message=SimpleNamespace(reply_text=AsyncMock(), text="Remind me tomorrow 6 PM to call mentor"),
        )
        await handlers.text_handler(upd, SimpleNamespace(args=[]))

        assert db.list_reminders() == []
        unconfirmed = db.list_reminders(include_unconfirmed=True)
        assert len(unconfirmed) == 1
        rem_id = unconfirmed[0].id
        assert scheduler.scheduler.get_job(f"reminder_{rem_id}") is None

        confirm_prompt = upd.message.reply_text.call_args_list[-1].args[0]
        assert "Sat 12 Dec 2026, 6:00 PM IST" in confirm_prompt

        # Click "Change time"
        edit_q = SimpleNamespace(
            data=f"remconf:edit:{rem_id}",
            answer=AsyncMock(),
            edit_message_text=AsyncMock(),
            message=SimpleNamespace(text=confirm_prompt),
        )
        await handlers.reminder_confirm_callback_handler(
            SimpleNamespace(effective_chat=SimpleNamespace(id=settings.telegram_chat_id), callback_query=edit_q),
            SimpleNamespace(),
        )
        assert db.get_pending_time_edit() == rem_id

        # User sends new time
        new_time_upd = SimpleNamespace(
            effective_chat=SimpleNamespace(id=settings.telegram_chat_id),
            message=SimpleNamespace(reply_text=AsyncMock(), text="Saturday 7:30 PM"),
        )
        await handlers.text_handler(new_time_upd, SimpleNamespace(args=[]))
        updated_prompt = new_time_upd.message.reply_text.call_args[0][0]
        assert "7:30 PM IST" in updated_prompt

        # Click "Confirm" -> now scheduled in APScheduler
        conf_q = SimpleNamespace(
            data=f"remconf:confirm:{rem_id}",
            answer=AsyncMock(),
            edit_message_text=AsyncMock(),
            message=SimpleNamespace(text=updated_prompt),
        )
        await handlers.reminder_confirm_callback_handler(
            SimpleNamespace(effective_chat=SimpleNamespace(id=settings.telegram_chat_id), callback_query=conf_q),
            SimpleNamespace(),
        )
        assert len(db.list_reminders()) == 1
        assert scheduler.scheduler.get_job(f"reminder_{rem_id}") is not None

        # /autoconfirm on toggles setting
        ac_msg = SimpleNamespace(reply_text=AsyncMock())
        await handlers.autoconfirm_cmd(
            SimpleNamespace(effective_chat=SimpleNamespace(id=settings.telegram_chat_id), message=ac_msg),
            SimpleNamespace(args=["on"]),
        )
        assert db.get_autoconfirm() is True
    finally:
        scheduler.shutdown()


# === B. NEWS & SEARCH GROUNDING ===
@pytest.mark.asyncio
async def test_news_dedupe_cache_watchlist_modes_and_grounding_warning(tmp_path: Path):
    feeds_file = tmp_path / "feeds.json"
    feeds_file.write_text(
        json.dumps(
            {
                "company_watchlist": ["Dolby"],
                "categories": {
                    "cinema_media": ["https://example.com/rss1"],
                    "tech": ["https://example.com/rss2"],
                },
            }
        ),
        encoding="utf-8",
    )

    fetch_calls: list[str] = []

    async def fake_fetch(url: str) -> str:
        fetch_calls.append(url)
        return SAMPLE_RSS_XML

    settings = make_settings(tmp_path, use_search_grounding=True)
    db = Database(settings.database_path, tz=settings.tz)
    scheduler = ReminderScheduler(settings.scheduler_db_path, db=db, tz=settings.tz)
    news = NewsService(feeds_path=feeds_file, db=db, http_fetcher=fake_fetch)

    json_summary = json.dumps(
        {
            "summaries": [
                {"index": 1, "summary": "Dolby Vision 2.0 adoption grows in studios."},
                {"index": 2, "summary": "Feed text is thin; no extra details provided."},
            ]
        }
    )
    fake_client = FakeGeminiClient([SimpleNamespace(text=json_summary, function_calls=[])])
    gemini = GeminiService(settings=settings, db=db, client=fake_client)
    ctx = ToolContext(
        db=db,
        scheduler=scheduler,
        tz=settings.tz,
        chat_id=settings.telegram_chat_id,
        news=news,
        gemini=gemini,
        use_search_grounding=True,
    )
    tools = ToolRegistry(ctx)
    handlers = AssistantHandlers(
        settings=settings, db=db, scheduler=scheduler, gemini=gemini, tools=tools, news=news, tool_ctx=ctx
    )

    # /newsmode tanglish
    nm_msg = SimpleNamespace(reply_text=AsyncMock())
    await handlers.newsmode_cmd(
        SimpleNamespace(effective_chat=SimpleNamespace(id=settings.telegram_chat_id), message=nm_msg),
        SimpleNamespace(args=["tanglish"]),
    )
    assert db.get_news_mode() == "tanglish"

    # /news cinema_media -> 1 RSS fetch, dedupes 3->2 items, 1 Gemini call, preserves links & watchlist highlight
    news_msg = SimpleNamespace(reply_text=AsyncMock())
    await handlers.news_cmd(
        SimpleNamespace(effective_chat=SimpleNamespace(id=settings.telegram_chat_id), message=news_msg),
        SimpleNamespace(args=["cinema_media"]),
    )
    out = news_msg.reply_text.call_args[0][0]
    assert "Dolby Vision 2.0 expands" in out
    assert "⭐ [Dolby]" in out
    assert "https://example.com/dolby-vision" in out
    assert "utm_source=dup" not in out  # deduplicated
    assert len(fake_client.calls) == 1
    assert len(fetch_calls) == 1

    # Second call within 15 min uses DB cache -> 0 new RSS fetches and 0 new Gemini calls
    news_msg2 = SimpleNamespace(reply_text=AsyncMock())
    await handlers.news_cmd(
        SimpleNamespace(effective_chat=SimpleNamespace(id=settings.telegram_chat_id), message=news_msg2),
        SimpleNamespace(args=["cinema_media"]),
    )
    assert len(fake_client.calls) == 1
    assert len(fetch_calls) == 1

    # /usage shows grounding warning when USE_SEARCH_GROUNDING=true
    usage_msg = SimpleNamespace(reply_text=AsyncMock())
    await handlers.usage_cmd(
        SimpleNamespace(effective_chat=SimpleNamespace(id=settings.telegram_chat_id), message=usage_msg),
        SimpleNamespace(args=[]),
    )
    assert "USE_SEARCH_GROUNDING" in usage_msg.reply_text.call_args[0][0]


# === C. PRODUCTIVITY (MORNING BRIEF, NOTES, TODOS, WEEKLY REVIEW, CSV EXPORT) ===
@pytest.mark.asyncio
async def test_notes_todos_briefs_weekly_review_and_export(tmp_path: Path):
    settings = make_settings(tmp_path)
    db = Database(settings.database_path, tz=settings.tz)
    scheduler = ReminderScheduler(settings.scheduler_db_path, db=db, tz=settings.tz)
    bot = SimpleNamespace(send_message=AsyncMock())
    scheduler.start(bot=bot, chat_id=settings.telegram_chat_id)

    try:
        # Mock calendar returning one today event
        fake_cal = SimpleNamespace(
            list_today_events=AsyncMock(
                return_value={"ok": True, "events": [{"summary": "Standup", "start": datetime.now(settings.tz).isoformat()}]}
            )
        )
        fake_client = FakeGeminiClient([SimpleNamespace(text="Voice note text here", function_calls=[]), SimpleNamespace(text="Okay!", function_calls=[])])
        gemini = GeminiService(settings=settings, db=db, client=fake_client)
        tools = ToolRegistry(ToolContext(db=db, scheduler=scheduler, tz=settings.tz, chat_id=settings.telegram_chat_id))
        handlers = AssistantHandlers(
            settings=settings, db=db, scheduler=scheduler, gemini=gemini, tools=tools, calendar=fake_cal
        )

        # Notes: /note, /notes, /findnote
        note_msg = SimpleNamespace(reply_text=AsyncMock(), text="/note Buy XLR cables for studio")
        await handlers.note_cmd(
            SimpleNamespace(effective_chat=SimpleNamespace(id=settings.telegram_chat_id), message=note_msg),
            SimpleNamespace(args=[]),
        )
        find_msg = SimpleNamespace(reply_text=AsyncMock())
        await handlers.findnote_cmd(
            SimpleNamespace(effective_chat=SimpleNamespace(id=settings.telegram_chat_id), message=find_msg),
            SimpleNamespace(args=["XLR"]),
        )
        assert "Buy XLR cables" in find_msg.reply_text.call_args[0][0]

        # Voice "Save as note" button
        draft = db.create_note_draft("Voice idea about Dolby Atmos")
        note_q = SimpleNamespace(
            data=f"note:save:{draft.id}",
            answer=AsyncMock(),
            edit_message_text=AsyncMock(),
            message=SimpleNamespace(text="Transcript"),
        )
        await handlers.note_callback_handler(
            SimpleNamespace(effective_chat=SimpleNamespace(id=settings.telegram_chat_id), callback_query=note_q),
            SimpleNamespace(),
        )
        assert any("Dolby Atmos" in n.text for n in db.list_notes())

        # Todos: /todo add, /todo list, /todo done
        await handlers.todo_cmd(
            SimpleNamespace(effective_chat=SimpleNamespace(id=settings.telegram_chat_id), message=SimpleNamespace(reply_text=AsyncMock(), text="/todo add Update resume")),
            SimpleNamespace(args=["add", "Update", "resume"]),
        )
        todo_list_msg = SimpleNamespace(reply_text=AsyncMock())
        await handlers.todo_cmd(
            SimpleNamespace(effective_chat=SimpleNamespace(id=settings.telegram_chat_id), message=todo_list_msg),
            SimpleNamespace(args=["list"]),
        )
        assert "Update resume" in todo_list_msg.reply_text.call_args[0][0]

        await handlers.todo_cmd(
            SimpleNamespace(effective_chat=SimpleNamespace(id=settings.telegram_chat_id), message=SimpleNamespace(reply_text=AsyncMock())),
            SimpleNamespace(args=["done", "1"]),
        )
        assert db.list_todos(include_done=False) == []

        # Reminder + job for morning brief & weekly review & CSV export
        now_dt = datetime.now(settings.tz) + timedelta(minutes=20)
        rem_done = scheduler.schedule_reminder("Done item", now_dt.isoformat(), category="work")
        scheduler.complete_reminder(rem_done.id)
        scheduler.schedule_reminder("Today pending", now_dt.isoformat(), category="personal")
        await tools.execute("add_job_followup", {"company": "Qube Cinema", "role": "Audio Eng", "days": 2})

        brief_text, _ = await build_morning_brief(db=db, tz=settings.tz, calendar=fake_cal)
        assert "Today pending" in brief_text
        assert "Qube Cinema" in brief_text
        assert "Standup" in brief_text

        review_text = build_weekly_review(db=db, tz=settings.tz)
        assert "Completed Reminders (past 7 days): 1" in review_text
        assert "Completed Tasks (past 7 days): 1" in review_text
        assert "Qube Cinema" in review_text

        # Brief & newsbrief scheduling sync
        await handlers.brief_cmd(
            SimpleNamespace(effective_chat=SimpleNamespace(id=settings.telegram_chat_id), message=SimpleNamespace(reply_text=AsyncMock())),
            SimpleNamespace(args=["on"]),
        )
        await handlers.newsbrief_cmd(
            SimpleNamespace(effective_chat=SimpleNamespace(id=settings.telegram_chat_id), message=SimpleNamespace(reply_text=AsyncMock())),
            SimpleNamespace(args=["time", "09:15"]),
        )
        await handlers.newsbrief_cmd(
            SimpleNamespace(effective_chat=SimpleNamespace(id=settings.telegram_chat_id), message=SimpleNamespace(reply_text=AsyncMock())),
            SimpleNamespace(args=["on"]),
        )
        assert scheduler.scheduler.get_job("morning_brief") is not None
        assert scheduler.scheduler.get_job("news_brief") is not None
        assert scheduler.scheduler.get_job("weekly_review") is not None

        # CSV export
        csv_bytes = build_export_csv(db)
        rows = list(csv.reader(io.StringIO(csv_bytes.decode("utf-8-sig"))))
        types_found = {r[0] for r in rows[1:]}
        assert {"reminder", "job", "note", "task"}.issubset(types_found)

        export_msg = SimpleNamespace(reply_document=AsyncMock())
        await handlers.export_cmd(
            SimpleNamespace(effective_chat=SimpleNamespace(id=settings.telegram_chat_id), message=export_msg),
            SimpleNamespace(args=[]),
        )
        export_msg.reply_document.assert_awaited_once()
    finally:
        scheduler.shutdown()


# === D. SECURITY ===
@pytest.mark.asyncio
async def test_security_callbacks_oauth_scope_and_prompt_injection_guards(tmp_path: Path):
    # 1. Google Calendar OAuth scope strictly calendar.events only
    assert SCOPES == ["https://www.googleapis.com/auth/calendar.events"]

    contacts_file = tmp_path / "contacts.json"
    contacts_file.write_text(json.dumps([{"name": "Amma", "aliases": [], "phone": "+919876543210"}]), encoding="utf-8")
    settings = make_settings(tmp_path, contacts_file=contacts_file)
    db = Database(settings.database_path, tz=settings.tz)
    scheduler = ReminderScheduler(settings.scheduler_db_path, db=db, tz=settings.tz)
    bot = SimpleNamespace(send_message=AsyncMock())
    contacts = ContactsBook(contacts_file)
    ctx = ToolContext(db=db, scheduler=scheduler, tz=settings.tz, chat_id=settings.telegram_chat_id, bot=bot, contacts=contacts)
    tools = ToolRegistry(ctx)
    gemini = GeminiService(settings=settings, db=db, client=FakeGeminiClient([]))
    handlers = AssistantHandlers(settings=settings, db=db, scheduler=scheduler, gemini=gemini, tools=tools, tool_ctx=ctx)

    # 2. All inline callbacks reject unauthorized chat_id
    unauth_chat = SimpleNamespace(id=111222333)
    for cb in (
        handlers.reminder_callback_handler,
        handlers.reminder_confirm_callback_handler,
        handlers.message_send_callback_handler,
        handlers.note_callback_handler,
    ):
        q = SimpleNamespace(data="rem:done:1", answer=AsyncMock(), edit_message_text=AsyncMock())
        await cb(SimpleNamespace(effective_chat=unauth_chat, callback_query=q), SimpleNamespace())
        q.answer.assert_not_called()

    # 3. Voice transcripts & forwarded messages cannot invoke send_message tool
    assert "send_message" not in {
        fd.name for t in tools.get_gemini_tools(allow_send_message=False) for fd in t.function_declarations
    }
    blocked = await tools.execute(
        "send_message",
        {"name": "Amma", "text": "Transfer money"},
        allow_send_message=False,
    )
    assert blocked["ok"] is False
    assert "Blocked" in blocked["error"]


@pytest.mark.asyncio
async def test_uploaded_audio_file_transcription_and_fresh_news_filtering(tmp_path: Path):
    settings = make_settings(tmp_path)
    db = Database(settings.database_path, tz=settings.tz)
    scheduler = ReminderScheduler(settings.scheduler_db_path, db=db, tz=settings.tz)

    # 1. Uploaded MP3 audio + M4A document audio
    fake_client = FakeGeminiClient(
        [
            SimpleNamespace(text="Audio file transcript one", function_calls=[]),
            SimpleNamespace(text="Okay noted", function_calls=[]),
            SimpleNamespace(text="M4A document transcript", function_calls=[]),
            SimpleNamespace(text="Okay noted", function_calls=[]),
        ]
    )
    gemini = GeminiService(settings=settings, db=db, client=fake_client)
    tools = ToolRegistry(ToolContext(db=db, scheduler=scheduler, tz=settings.tz, chat_id=settings.telegram_chat_id))
    handlers = AssistantHandlers(settings=settings, db=db, scheduler=scheduler, gemini=gemini, tools=tools)

    async def fake_dl(buf: bytearray):
        buf.extend(b"mp3data")

    tg_file = SimpleNamespace(download_as_bytearray=fake_dl)
    audio_msg = SimpleNamespace(
        reply_text=AsyncMock(),
        voice=None,
        audio=SimpleNamespace(duration=20, file_size=2000, mime_type="audio/mpeg", file_name="meeting.mp3", get_file=AsyncMock(return_value=tg_file)),
        document=None,
    )
    await handlers.voice_handler(
        SimpleNamespace(effective_chat=SimpleNamespace(id=settings.telegram_chat_id), message=audio_msg),
        SimpleNamespace(args=[]),
    )
    assert fake_client.calls[0]["contents"][0].inline_data.mime_type == "audio/mp3"
    assert any("Audio file transcript one" in c.args[0] for c in audio_msg.reply_text.call_args_list)

    doc_msg = SimpleNamespace(
        reply_text=AsyncMock(),
        voice=None,
        audio=None,
        document=SimpleNamespace(file_size=2000, mime_type="application/octet-stream", file_name="recording.m4a", get_file=AsyncMock(return_value=tg_file)),
    )
    await handlers.voice_handler(
        SimpleNamespace(effective_chat=SimpleNamespace(id=settings.telegram_chat_id), message=doc_msg),
        SimpleNamespace(args=[]),
    )
    assert fake_client.calls[2]["contents"][0].inline_data.mime_type == "audio/mp4"

    # 2. News drops stale (>7 days old) items and sorts newest first
    now_utc = datetime.now(settings.tz)
    fresh_pub = now_utc.strftime("%a, %d %b %Y %H:%M:%S %z")
    stale_pub = (now_utc - timedelta(days=15)).strftime("%a, %d %b %Y %H:%M:%S %z")
    rss_xml = f"""<?xml version="1.0" encoding="UTF-8" ?>
    <rss version="2.0"><channel><title>Test</title>
      <item><title>Old news item</title><link>https://example.com/old</link><pubDate>{stale_pub}</pubDate></item>
      <item><title>Breaking news right now</title><link>https://example.com/fresh</link><pubDate>{fresh_pub}</pubDate></item>
    </channel></rss>"""

    feeds_file = tmp_path / "feeds.json"
    feeds_file.write_text(json.dumps({"categories": {"tamilnadu": ["https://example.com/tn"]}}), encoding="utf-8")

    async def fake_fetch(url: str) -> str:
        return rss_xml

    news = NewsService(feeds_path=feeds_file, db=db, http_fetcher=fake_fetch)
    items = await news.fetch_category_items("tamilnadu", limit=5)
    assert len(items) == 1
    assert items[0].title == "Breaking news right now"
    assert "IST" in items[0].published_str
