"""Tests for job tracker, contacts, Google Calendar, and booking links."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from bot.calendar_service import CalendarService, build_booking_links
from bot.contacts import ContactsBook, build_whatsapp_link
from bot.db import Database
from bot.gemini_service import GeminiService
from bot.handlers import AssistantHandlers
from bot.scheduler import ReminderScheduler
from bot.tools import ToolContext, ToolRegistry
from tests.test_voice_and_reminders import FakeGeminiClient, make_settings


@pytest.mark.asyncio
async def test_job_tracker_and_jobs_command(tmp_path: Path):
    settings = make_settings(tmp_path)
    db = Database(settings.database_path, tz=settings.tz)
    scheduler = ReminderScheduler(settings.scheduler_db_path, db=db, tz=settings.tz)
    bot = SimpleNamespace(send_message=AsyncMock())
    scheduler.start(bot=bot, chat_id=settings.telegram_chat_id)

    try:
        tools = ToolRegistry(
            ToolContext(db=db, scheduler=scheduler, tz=settings.tz, chat_id=settings.telegram_chat_id, bot=bot)
        )
        res = await tools.execute("add_job_followup", {"company": "Zoho", "role": "Backend Engineer", "days": 5})
        assert res["ok"] is True
        assert res["company"] == "Zoho"
        assert res["status"] == "applied"
        assert res["reminder_id"] is not None

        # Reminder should be scheduled under category 'job'
        rems = db.list_reminders(category="job")
        assert len(rems) == 1
        assert "Zoho" in rems[0].text

        # /jobs command lists the job
        gemini = GeminiService(settings=settings, db=db, client=FakeGeminiClient([]))
        handlers = AssistantHandlers(settings=settings, db=db, scheduler=scheduler, gemini=gemini, tools=tools)
        msg = SimpleNamespace(reply_text=AsyncMock())
        upd = SimpleNamespace(effective_chat=SimpleNamespace(id=settings.telegram_chat_id), message=msg)
        await handlers.jobs_cmd(upd, SimpleNamespace(args=[]))
        out = msg.reply_text.call_args[0][0]
        assert "Zoho" in out
        assert "Backend Engineer" in out
        assert "[applied]" in out
    finally:
        scheduler.shutdown()


@pytest.mark.asyncio
async def test_contacts_call_and_send_message(tmp_path: Path):
    contacts_file = tmp_path / "contacts.json"
    contacts_file.write_text(
        json.dumps(
            [
                {
                    "name": "Amma",
                    "aliases": ["Mom", "அம்மா"],
                    "phone": "+91 98765 43210",
                    "telegram_id": None,
                },
                {
                    "name": "Karthik",
                    "aliases": ["கார்த்திக்", "Bro"],
                    "phone": "+919123456780",
                    "telegram_id": 555666777,
                },
            ],
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    settings = make_settings(tmp_path, contacts_file=contacts_file)
    db = Database(settings.database_path, tz=settings.tz)
    scheduler = ReminderScheduler(settings.scheduler_db_path, db=db, tz=settings.tz)
    bot = SimpleNamespace(send_message=AsyncMock())
    contacts = ContactsBook(contacts_file)
    ctx = ToolContext(
        db=db,
        scheduler=scheduler,
        tz=settings.tz,
        chat_id=settings.telegram_chat_id,
        bot=bot,
        contacts=contacts,
    )
    tools = ToolRegistry(ctx)
    gemini = GeminiService(settings=settings, db=db, client=FakeGeminiClient([]))
    handlers = AssistantHandlers(settings=settings, db=db, scheduler=scheduler, gemini=gemini, tools=tools, tool_ctx=ctx)

    # Tamil alias lookup for call_contact
    call_res = await tools.execute("call_contact", {"name": "அம்மா"})
    assert call_res["ok"] is True
    assert call_res["phone"] == "+919876543210"
    assert "+919876543210" in call_res["display"]

    # send_message without telegram_id prepares pending confirmation (does NOT send yet)
    wa_res = await tools.execute("send_message", {"name": "Mom", "text": "Reached home!"})
    assert wa_res["ok"] is True
    assert wa_res["awaiting_confirmation"] is True
    wa_query = SimpleNamespace(
        data=f"msgsend:send:{wa_res['pending_message_id']}",
        answer=AsyncMock(),
        edit_message_text=AsyncMock(),
        message=SimpleNamespace(text="Confirm"),
    )
    await handlers.message_send_callback_handler(
        SimpleNamespace(effective_chat=SimpleNamespace(id=settings.telegram_chat_id), callback_query=wa_query),
        SimpleNamespace(bot=bot),
    )
    assert "https://wa.me/919876543210?text=Reached%20home%21" in wa_query.edit_message_text.call_args[0][0]

    # send_message with telegram_id waits for Send button before calling bot.send_message
    tg_res = await tools.execute("send_message", {"name": "கார்த்திக்", "text": "Call me when free"})
    assert tg_res["ok"] is True
    assert tg_res["awaiting_confirmation"] is True
    bot.send_message.assert_not_awaited()

    tg_query = SimpleNamespace(
        data=f"msgsend:send:{tg_res['pending_message_id']}",
        answer=AsyncMock(),
        edit_message_text=AsyncMock(),
        message=SimpleNamespace(text="Confirm"),
    )
    await handlers.message_send_callback_handler(
        SimpleNamespace(effective_chat=SimpleNamespace(id=settings.telegram_chat_id), callback_query=tg_query),
        SimpleNamespace(bot=bot),
    )
    bot.send_message.assert_awaited_once_with(chat_id=555666777, text="Call me when free")


@pytest.mark.asyncio
async def test_calendar_event_and_booking_links(tmp_path: Path):
    settings = make_settings(tmp_path)
    db = Database(settings.database_path, tz=settings.tz)
    scheduler = ReminderScheduler(settings.scheduler_db_path, db=db, tz=settings.tz)

    cal = CalendarService(
        credentials_file=settings.google_credentials_file,
        token_file=settings.google_token_file,
        tz=settings.tz,
        timezone_name=settings.timezone_name,
    )
    tools = ToolRegistry(
        ToolContext(
            db=db,
            scheduler=scheduler,
            tz=settings.tz,
            chat_id=settings.telegram_chat_id,
            calendar=cal,
        )
    )

    # Graceful error when credentials.json / token.json are missing
    missing_res = await tools.execute(
        "add_calendar_event",
        {"summary": "Team Sync", "start_datetime_iso": "2026-12-11T15:00:00+05:30"},
    )
    assert missing_res["ok"] is False
    assert "not configured" in missing_res["error"]

    # Mocked Google Calendar API insert when token exists
    settings.google_credentials_file.write_text("{}", encoding="utf-8")
    settings.google_token_file.write_text("{}", encoding="utf-8")

    fake_creds = MagicMock(valid=True)
    fake_insert = MagicMock()
    fake_insert.execute.return_value = {
        "id": "evt_123",
        "summary": "Team Sync",
        "start": {"dateTime": "2026-12-11T15:00:00+05:30"},
        "end": {"dateTime": "2026-12-11T16:00:00+05:30"},
        "htmlLink": "https://calendar.google.com/event?eid=123",
    }
    fake_service = MagicMock()
    fake_service.events.return_value.insert.return_value = fake_insert

    with patch("bot.calendar_service.Credentials.from_authorized_user_file", return_value=fake_creds), patch(
        "bot.calendar_service.build", return_value=fake_service
    ):
        ok_res = await tools.execute(
            "add_calendar_event",
            {"summary": "Team Sync", "start_datetime_iso": "2026-12-11T15:00:00+05:30"},
        )
    assert ok_res["ok"] is True
    assert ok_res["event_id"] == "evt_123"
    assert ok_res["html_link"].startswith("https://calendar.google.com")

    # Booking links returns search URLs only
    bl = await tools.execute("booking_links", {"query": "Chennai to Bangalore train tomorrow"})
    assert bl["ok"] is True
    assert "no payments" in bl["note"].lower()
    labels = [item["label"] for item in bl["links"]]
    assert "Google Search" in labels
    assert "ixigo Trains" in labels
    assert "IRCTC" in labels


def test_whatsapp_link_helper():
    assert build_whatsapp_link("+91 98765-43210", "Vanakkam da!") == "https://wa.me/919876543210?text=Vanakkam%20da%21"


@pytest.mark.asyncio
async def test_extra_menu_commands(tmp_path: Path):
    from datetime import datetime, timedelta
    from bot.handlers import BOT_COMMANDS

    contacts_file = tmp_path / "contacts.json"
    contacts_file.write_text(
        json.dumps([{"name": "Amma", "aliases": ["Mom"], "phone": "+919876543210", "telegram_id": None}]),
        encoding="utf-8",
    )
    settings = make_settings(tmp_path, contacts_file=contacts_file)
    db = Database(settings.database_path, tz=settings.tz)
    scheduler = ReminderScheduler(settings.scheduler_db_path, db=db, tz=settings.tz)
    bot = SimpleNamespace(send_message=AsyncMock())
    scheduler.start(bot=bot, chat_id=settings.telegram_chat_id)

    try:
        contacts = ContactsBook(contacts_file)
        ctx = ToolContext(
            db=db,
            scheduler=scheduler,
            tz=settings.tz,
            chat_id=settings.telegram_chat_id,
            bot=bot,
            contacts=contacts,
        )
        tools = ToolRegistry(ctx)
        gemini = GeminiService(settings=settings, db=db, client=FakeGeminiClient([]))
        handlers = AssistantHandlers(settings=settings, db=db, scheduler=scheduler, gemini=gemini, tools=tools, tool_ctx=ctx)

        # Verify BOT_COMMANDS includes all menu commands
        cmd_names = {c.command for c in BOT_COMMANDS}
        assert {"today", "jobstatus", "call", "msg", "book"}.issubset(cmd_names)

        # /today lists today's reminders only
        now = datetime.now(settings.tz)
        today_dt = now + timedelta(minutes=30) if now.hour < 23 else now
        tomorrow_dt = now + timedelta(days=1)
        scheduler.schedule_reminder("Today task", today_dt.isoformat(), category="work")
        scheduler.schedule_reminder("Tomorrow task", tomorrow_dt.isoformat(), category="personal")

        today_msg = SimpleNamespace(reply_text=AsyncMock())
        today_upd = SimpleNamespace(effective_chat=SimpleNamespace(id=settings.telegram_chat_id), message=today_msg)
        await handlers.today_cmd(today_upd, SimpleNamespace(args=[]))
        today_out = today_msg.reply_text.call_args[0][0]
        assert "Today task" in today_out
        assert "Tomorrow task" not in today_out

        # /jobstatus updates job status
        job_res = await tools.execute("add_job_followup", {"company": "Freshworks", "role": "SWE", "days": 3})
        js_msg = SimpleNamespace(reply_text=AsyncMock())
        js_upd = SimpleNamespace(effective_chat=SimpleNamespace(id=settings.telegram_chat_id), message=js_msg)
        await handlers.jobstatus_cmd(js_upd, SimpleNamespace(args=[str(job_res["job_id"]), "interview"]))
        assert db.list_jobs()[0].status == "interview"

        # /call returns tappable phone
        call_msg = SimpleNamespace(reply_text=AsyncMock())
        call_upd = SimpleNamespace(effective_chat=SimpleNamespace(id=settings.telegram_chat_id), message=call_msg)
        await handlers.call_cmd(call_upd, SimpleNamespace(args=["Mom"]))
        assert "+919876543210" in call_msg.reply_text.call_args[0][0]

        # /msg shows confirmation buttons first, then Send reveals wa.me link
        msg_obj = SimpleNamespace(reply_text=AsyncMock(), text="/msg Amma | On the way")
        msg_upd = SimpleNamespace(effective_chat=SimpleNamespace(id=settings.telegram_chat_id), message=msg_obj)
        await handlers.msg_cmd(msg_upd, SimpleNamespace(args=["Amma", "|", "On", "the", "way"]))
        confirm_text = msg_obj.reply_text.call_args[0][0]
        assert "Confirm Message" in confirm_text
        assert "On the way" in confirm_text
        pm_id = db.get_pending_message(1).id
        send_q = SimpleNamespace(
            data=f"msgsend:send:{pm_id}",
            answer=AsyncMock(),
            edit_message_text=AsyncMock(),
            message=SimpleNamespace(text=confirm_text),
        )
        await handlers.message_send_callback_handler(
            SimpleNamespace(effective_chat=SimpleNamespace(id=settings.telegram_chat_id), callback_query=send_q),
            SimpleNamespace(bot=bot),
        )
        assert "https://wa.me/919876543210?text=On%20the%20way" in send_q.edit_message_text.call_args[0][0]

        # /book returns search links
        book_msg = SimpleNamespace(reply_text=AsyncMock())
        book_upd = SimpleNamespace(effective_chat=SimpleNamespace(id=settings.telegram_chat_id), message=book_msg)
        await handlers.book_cmd(book_upd, SimpleNamespace(args=["Chennai", "flight"]))
        assert "Google Flights" in book_msg.reply_text.call_args[0][0]
    finally:
        scheduler.shutdown()
