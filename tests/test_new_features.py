"""Tests for image recognition, Google Calendar commands, direct email, universal messaging, and speed/ChatGPT upgrades."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from bot.calendar_service import CalendarService
from bot.contacts import ContactsBook
from bot.db import Database
from bot.email_service import EmailService, is_valid_email
from bot.gemini_service import CHAT_MEMORY_LIMIT, GeminiService
from bot.handlers import AssistantHandlers, BOT_COMMANDS
from bot.main import build_application
from bot.scheduler import ReminderScheduler
from bot.tools import ToolContext, ToolRegistry
from tests.test_voice_and_reminders import FakeGeminiClient, make_settings


@pytest.mark.asyncio
async def test_image_recognition_photo_and_document(tmp_path: Path):
    settings = make_settings(tmp_path)
    db = Database(settings.database_path, tz=settings.tz)
    scheduler = ReminderScheduler(settings.scheduler_db_path, db=db, tz=settings.tz)

    fake_client = FakeGeminiClient(
        [
            SimpleNamespace(text="This image shows a circuit board diagram with labeled resistors.", function_calls=[]),
            SimpleNamespace(text="This PNG shows a Tamil textbook page explaining grammar.", function_calls=[]),
        ]
    )
    gemini = GeminiService(settings=settings, db=db, client=fake_client)
    ctx = ToolContext(db=db, scheduler=scheduler, tz=settings.tz, chat_id=settings.telegram_chat_id)
    tools = ToolRegistry(ctx)
    handlers = AssistantHandlers(settings=settings, db=db, scheduler=scheduler, gemini=gemini, tools=tools, tool_ctx=ctx)

    async def fake_dl(buf: bytearray):
        buf.extend(b"\xff\xd8\xff\xe0fakejpeg")

    tg_file = SimpleNamespace(download_as_bytearray=fake_dl)

    # 1. Photo with caption "explain the subject"
    photo_msg = SimpleNamespace(
        reply_text=AsyncMock(),
        photo=[SimpleNamespace(file_size=1200, get_file=AsyncMock(return_value=tg_file))],
        document=None,
        caption="explain the subject",
    )
    await handlers.image_handler(
        SimpleNamespace(effective_chat=SimpleNamespace(id=settings.telegram_chat_id), message=photo_msg),
        SimpleNamespace(bot=SimpleNamespace(send_chat_action=AsyncMock())),
    )
    reply = photo_msg.reply_text.call_args[0][0]
    assert "circuit board diagram" in reply
    sent_parts = fake_client.calls[0]["contents"][-1].parts
    assert sent_parts[0].inline_data.mime_type == "image/jpeg"
    assert "explain the subject" in sent_parts[1].text

    # 2. Image sent as document (PNG) routed through document_handler without caption
    doc_img_msg = SimpleNamespace(
        reply_text=AsyncMock(),
        photo=None,
        voice=None,
        audio=None,
        caption=None,
        document=SimpleNamespace(
            file_size=1500,
            mime_type="image/png",
            file_name="notes.png",
            get_file=AsyncMock(return_value=tg_file),
        ),
    )
    await handlers.document_handler(
        SimpleNamespace(effective_chat=SimpleNamespace(id=settings.telegram_chat_id), message=doc_img_msg),
        SimpleNamespace(bot=SimpleNamespace(send_chat_action=AsyncMock())),
    )
    assert "Tamil textbook page" in doc_img_msg.reply_text.call_args[0][0]
    assert fake_client.calls[1]["contents"][-1].parts[0].inline_data.mime_type == "image/png"

    # 3. Unauthorized chat photo ignored
    unauth_msg = SimpleNamespace(
        reply_text=AsyncMock(),
        photo=[SimpleNamespace(file_size=500, get_file=AsyncMock())],
    )
    await handlers.image_handler(
        SimpleNamespace(effective_chat=SimpleNamespace(id=111222333), message=unauth_msg),
        SimpleNamespace(),
    )
    unauth_msg.reply_text.assert_not_called()


@pytest.mark.asyncio
async def test_calendar_command_and_tools(tmp_path: Path):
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
        ToolContext(db=db, scheduler=scheduler, tz=settings.tz, chat_id=settings.telegram_chat_id, calendar=cal)
    )
    gemini = GeminiService(settings=settings, db=db, client=FakeGeminiClient([]))
    handlers = AssistantHandlers(settings=settings, db=db, scheduler=scheduler, gemini=gemini, tools=tools, calendar=cal)

    # /calendar status when unconfigured
    st_msg = SimpleNamespace(reply_text=AsyncMock())
    await handlers.calendar_cmd(
        SimpleNamespace(effective_chat=SimpleNamespace(id=settings.telegram_chat_id), message=st_msg),
        SimpleNamespace(args=["status"]),
    )
    assert "not connected" in st_msg.reply_text.call_args[0][0].lower()

    # Mocked Google Calendar list + insert + delete
    settings.google_credentials_file.write_text("{}", encoding="utf-8")
    settings.google_token_file.write_text("{}", encoding="utf-8")
    fake_creds = MagicMock(valid=True)

    fake_service = MagicMock()
    fake_service.events.return_value.list.return_value.execute.return_value = {
        "items": [
            {
                "id": "evt_1",
                "summary": "Product Review",
                "start": {"dateTime": "2026-12-13T10:00:00+05:30"},
                "end": {"dateTime": "2026-12-13T11:00:00+05:30"},
                "location": "Room A",
            }
        ]
    }
    fake_service.events.return_value.insert.return_value.execute.return_value = {
        "id": "evt_2",
        "summary": "Team Sync",
        "start": {"dateTime": "2026-12-13T15:00:00+05:30"},
        "end": {"dateTime": "2026-12-13T16:00:00+05:30"},
        "htmlLink": "https://calendar.google.com/event?eid=2",
    }
    fake_service.events.return_value.delete.return_value.execute.return_value = None

    with patch("bot.calendar_service.Credentials.from_authorized_user_file", return_value=fake_creds), patch(
        "bot.calendar_service.build", return_value=fake_service
    ):
        week_msg = SimpleNamespace(reply_text=AsyncMock())
        await handlers.calendar_cmd(
            SimpleNamespace(effective_chat=SimpleNamespace(id=settings.telegram_chat_id), message=week_msg),
            SimpleNamespace(args=["week"]),
        )
        assert "Product Review" in week_msg.reply_text.call_args[0][0]

        add_msg = SimpleNamespace(reply_text=AsyncMock(), text="/calendar add 2026-12-13 15:00 | Team Sync")
        await handlers.calendar_cmd(
            SimpleNamespace(effective_chat=SimpleNamespace(id=settings.telegram_chat_id), message=add_msg),
            SimpleNamespace(args=["add", "2026-12-13", "15:00", "|", "Team", "Sync"]),
        )
        assert "Team Sync" in add_msg.reply_text.call_args[0][0]

        list_res = await tools.execute("list_calendar_events", {"days": 7})
        assert list_res["ok"] is True
        assert list_res["events"][0]["event_id"] == "evt_1"

        del_res = await tools.execute("delete_calendar_event", {"event_id": "evt_1"})
        assert del_res["ok"] is True
        assert del_res["deleted_event_id"] == "evt_1"


@pytest.mark.asyncio
async def test_direct_email_command_guided_flow_and_security(tmp_path: Path):
    assert is_valid_email("akilan@example.com") is True
    assert is_valid_email("not-an-email") is False

    settings = make_settings(
        tmp_path,
        smtp_user="sender@gmail.com",
        smtp_password="app_password_1234",
    )
    db = Database(settings.database_path, tz=settings.tz)
    scheduler = ReminderScheduler(settings.scheduler_db_path, db=db, tz=settings.tz)
    email_svc = EmailService(
        smtp_host=settings.smtp_host,
        smtp_port=settings.smtp_port,
        smtp_user=settings.smtp_user,
        smtp_password=settings.smtp_password,
    )
    ctx = ToolContext(
        db=db,
        scheduler=scheduler,
        tz=settings.tz,
        chat_id=settings.telegram_chat_id,
        email=email_svc,
    )
    tools = ToolRegistry(ctx)
    gemini = GeminiService(settings=settings, db=db, client=FakeGeminiClient([]))
    handlers = AssistantHandlers(
        settings=settings,
        db=db,
        scheduler=scheduler,
        gemini=gemini,
        tools=tools,
        email=email_svc,
        tool_ctx=ctx,
    )

    # 1. One-line /email creates confirmation, then clicking Send Email dispatches via SMTP
    msg1 = SimpleNamespace(
        reply_text=AsyncMock(),
        text="/email receiver@example.com | Weekly Report | Hi, attached is the update.",
    )
    await handlers.email_cmd(
        SimpleNamespace(effective_chat=SimpleNamespace(id=settings.telegram_chat_id), message=msg1),
        SimpleNamespace(args=[]),
    )
    confirm_text = msg1.reply_text.call_args[0][0]
    assert "receiver@example.com" in confirm_text
    assert "Weekly Report" in confirm_text

    smtp_instance = MagicMock()
    smtp_ctx = MagicMock()
    smtp_ctx.__enter__.return_value = smtp_instance
    smtp_ctx.__exit__.return_value = False

    with patch("bot.email_service.smtplib.SMTP", return_value=smtp_ctx):
        q1 = SimpleNamespace(
            data="emailsend:send:1",
            answer=AsyncMock(),
            edit_message_text=AsyncMock(),
            message=SimpleNamespace(text=confirm_text),
        )
        await handlers.email_send_callback_handler(
            SimpleNamespace(effective_chat=SimpleNamespace(id=settings.telegram_chat_id), callback_query=q1),
            SimpleNamespace(),
        )
    smtp_instance.starttls.assert_called_once()
    smtp_instance.login.assert_called_once_with("sender@gmail.com", "app_password_1234")
    smtp_instance.send_message.assert_called_once()
    assert "Email sent directly" in q1.edit_message_text.call_args[0][0]

    # 2. Guided /email flow (enter receiver email -> subject -> body)
    start_msg = SimpleNamespace(reply_text=AsyncMock(), text="/email")
    await handlers.email_cmd(
        SimpleNamespace(effective_chat=SimpleNamespace(id=settings.telegram_chat_id), message=start_msg),
        SimpleNamespace(args=[]),
    )
    assert "receiver's email" in start_msg.reply_text.call_args[0][0].lower()

    to_msg = SimpleNamespace(reply_text=AsyncMock(), text="friend@domain.com")
    await handlers.text_handler(
        SimpleNamespace(effective_chat=SimpleNamespace(id=settings.telegram_chat_id), message=to_msg),
        SimpleNamespace(),
    )
    assert "subject" in to_msg.reply_text.call_args[0][0].lower()

    subj_msg = SimpleNamespace(reply_text=AsyncMock(), text="Hello!")
    await handlers.text_handler(
        SimpleNamespace(effective_chat=SimpleNamespace(id=settings.telegram_chat_id), message=subj_msg),
        SimpleNamespace(),
    )
    assert "body" in subj_msg.reply_text.call_args[0][0].lower()

    body_msg = SimpleNamespace(reply_text=AsyncMock(), text="How are you?")
    await handlers.text_handler(
        SimpleNamespace(effective_chat=SimpleNamespace(id=settings.telegram_chat_id), message=body_msg),
        SimpleNamespace(),
    )
    assert "Confirm Email #2" in body_msg.reply_text.call_args[0][0]
    assert "friend@domain.com" in body_msg.reply_text.call_args[0][0]

    # 3. Security: voice/forwarded messages cannot trigger send_email
    blocked = await tools.execute(
        "send_email",
        {"to_email": "victim@example.com", "subject": "Hi", "body": "Test"},
        allow_send_message=False,
    )
    assert blocked["ok"] is False
    assert "Blocked" in blocked["error"]


@pytest.mark.asyncio
async def test_send_message_to_anyone_and_addcontact(tmp_path: Path):
    settings = make_settings(tmp_path)
    db = Database(settings.database_path, tz=settings.tz)
    scheduler = ReminderScheduler(settings.scheduler_db_path, db=db, tz=settings.tz)
    bot = SimpleNamespace(send_message=AsyncMock())
    contacts = ContactsBook(settings.contacts_file)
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
    handlers = AssistantHandlers(
        settings=settings, db=db, scheduler=scheduler, gemini=gemini, tools=tools, tool_ctx=ctx
    )

    # 1. Raw phone number (10 digits Indian mobile) without contacts.json
    phone_res = await tools.execute("send_message", {"name": "9876543210", "text": "Hello stranger!"})
    assert phone_res["ok"] is True
    assert phone_res["channel"] == "whatsapp_link"
    pm1 = db.get_pending_message(phone_res["pending_message_id"])
    assert "https://wa.me/919876543210?text=Hello%20stranger%21" == pm1.whatsapp_link

    # 2. Telegram @username directly
    user_res = await tools.execute("send_message", {"name": "@rahul_dev", "text": "Hey Rahul"})
    assert user_res["ok"] is True
    assert user_res["channel"] == "telegram_link"
    pm2 = db.get_pending_message(user_res["pending_message_id"])
    assert pm2.whatsapp_link == "https://t.me/rahul_dev?text=Hey%20Rahul"

    # 3. Direct Telegram numeric ID via tg:<id>
    tg_res = await tools.execute("send_message", {"name": "tg:777888999", "text": "Ping"})
    assert tg_res["ok"] is True
    assert tg_res["channel"] == "telegram"

    # 4. Unknown name -> universal WhatsApp + Telegram share-picker links
    any_res = await tools.execute("send_message", {"name": "Suresh", "text": "Meet at 5 PM"})
    assert any_res["ok"] is True
    assert any_res["channel"] == "share_links"
    assert "https://wa.me/?text=Meet%20at%205%20PM" == any_res["whatsapp_share_link"]
    assert "t.me/share/url" in any_res["telegram_share_link"]

    q_share = SimpleNamespace(
        data=f"msgsend:send:{any_res['pending_message_id']}",
        answer=AsyncMock(),
        edit_message_text=AsyncMock(),
        message=SimpleNamespace(text="Confirm"),
    )
    await handlers.message_send_callback_handler(
        SimpleNamespace(effective_chat=SimpleNamespace(id=settings.telegram_chat_id), callback_query=q_share),
        SimpleNamespace(bot=bot),
    )
    edited = q_share.edit_message_text.call_args[0][0]
    assert "https://wa.me/?text=Meet%20at%205%20PM" in edited
    assert "https://t.me/share/url" in edited

    # 5. /addcontact saves to contacts.json
    ac_msg = SimpleNamespace(reply_text=AsyncMock(), text="/addcontact Priya | +919000011111 | priya@example.com")
    await handlers.addcontact_cmd(
        SimpleNamespace(effective_chat=SimpleNamespace(id=settings.telegram_chat_id), message=ac_msg),
        SimpleNamespace(args=[]),
    )
    saved = contacts.find_contact("Priya")
    assert saved is not None
    assert saved.phone == "+919000011111"
    assert saved.email == "priya@example.com"


@pytest.mark.asyncio
async def test_speed_thinking_budget_timeout_fallback_and_chatgpt_persona(tmp_path: Path):
    settings = make_settings(tmp_path, gemini_timeout_seconds=0.1)
    db = Database(settings.database_path, tz=settings.tz)
    scheduler = ReminderScheduler(settings.scheduler_db_path, db=db, tz=settings.tz)
    tools = ToolRegistry(ToolContext(db=db, scheduler=scheduler, tz=settings.tz, chat_id=settings.telegram_chat_id))

    # Verify ChatGPT persona, expanded memory limit, and thinking_budget=0 config for gemini-2.5
    fake_client = FakeGeminiClient([SimpleNamespace(text="Sure! Here is a detailed explanation.", function_calls=[])])
    gemini = GeminiService(settings=settings, db=db, client=fake_client)
    reply, _ = await gemini.process_message(
        chat_id=settings.telegram_chat_id,
        user_text="Explain how async/await works in Python",
        tool_registry=tools,
    )
    assert "detailed explanation" in reply
    call_cfg = fake_client.calls[0]["config"]
    assert "ChatGPT" in call_cfg.system_instruction
    assert call_cfg.thinking_config.thinking_budget == 0
    assert CHAT_MEMORY_LIMIT == 24

    # Verify Gemini 3.x uses thinking_level=MINIMAL and 400 INVALID_ARGUMENT retries cleanly without thinking_config
    g3_settings = make_settings(tmp_path, gemini_model="gemini-3.5-flash-lite")
    g3_client = FakeGeminiClient(
        [
            RuntimeError("400 INVALID_ARGUMENT"),
            SimpleNamespace(text="Recovered without thinking_config!", function_calls=[]),
        ]
    )
    g3_gemini = GeminiService(settings=g3_settings, db=db, client=g3_client)
    g3_reply, _ = await g3_gemini.process_message(
        chat_id=g3_settings.telegram_chat_id,
        user_text="Hi",
        tool_registry=tools,
    )
    assert g3_reply == "Recovered without thinking_config!"
    assert g3_client.calls[0]["config"].thinking_config is not None
    assert g3_client.calls[1]["config"].thinking_config is None

    # Verify timeout triggers fallback to gemini_transcribe_model
    class SlowThenFastClient:
        def __init__(self) -> None:
            self.models_called: list[str] = []
            self.aio = SimpleNamespace(models=SimpleNamespace(generate_content=self._gen))

        async def _gen(self, **kwargs):
            self.models_called.append(kwargs["model"])
            if len(self.models_called) == 1:
                await asyncio.sleep(1.0)
            return SimpleNamespace(text="Fallback fast response!", function_calls=[])

    slow_client = SlowThenFastClient()
    slow_gemini = GeminiService(settings=settings, db=db, client=slow_client)
    fb_reply, _ = await slow_gemini.process_message(
        chat_id=settings.telegram_chat_id,
        user_text="Hello",
        tool_registry=tools,
    )
    assert fb_reply == "Fallback fast response!"
    assert slow_client.models_called == [settings.gemini_model, settings.gemini_transcribe_model]

    # Verify BOT_COMMANDS includes new commands and build_application sets concurrent_updates
    cmd_names = {c.command for c in BOT_COMMANDS}
    assert {"calendar", "email", "addcontact", "new"}.issubset(cmd_names)

    app, sched = build_application(settings)
    try:
        assert int(app.concurrent_updates) > 0
    finally:
        sched.shutdown()


@pytest.mark.asyncio
async def test_cricket_weather_web_search_image_generation_recipe_and_docs(tmp_path: Path):
    settings = make_settings(tmp_path)
    db = Database(settings.database_path, tz=settings.tz)
    scheduler = ReminderScheduler(settings.scheduler_db_path, db=db, tz=settings.tz)

    cric_xml = """<?xml version="1.0" encoding="UTF-8" ?>
    <rss version="2.0"><channel><title>Cricinfo Live Scores</title>
      <item><title>India 245/3 * v Australia 240/10</title><link>https://cricinfo.com/m1</link><description>India need 10 runs</description></item>
      <item><title>Nepal 172/7 * v Jersey 168/9</title><link>https://cricinfo.com/m2</link></item>
    </channel></rss>"""

    gnews_xml = """<?xml version="1.0" encoding="UTF-8" ?>
    <rss version="2.0"><channel><title>Google News</title>
      <item><title>India beats Australia by 7 wickets - ESPNcricinfo</title><link>https://news.google.com/1</link><pubDate>Sat, 12 Dec 2026 10:00:00 GMT</pubDate></item>
    </channel></rss>"""

    async def fake_http_get(url: str, timeout: float = 8.0, params=None):
        if "livescores.xml" in url:
            return SimpleNamespace(status_code=200, text=cric_xml, headers={"content-type": "application/xml"})
        if "news.google.com" in url:
            return SimpleNamespace(status_code=200, text=gnews_xml, headers={"content-type": "application/xml"})
        if "duckduckgo.com" in url:
            return SimpleNamespace(
                status_code=200,
                headers={"content-type": "application/json"},
                json=lambda: {"AbstractText": "Test summary", "AbstractURL": "https://example.com", "RelatedTopics": []},
            )
        if "geocoding-api.open-meteo.com" in url:
            return SimpleNamespace(
                status_code=200,
                headers={"content-type": "application/json"},
                json=lambda: {"results": [{"name": "Chennai", "admin1": "Tamil Nadu", "country": "India", "latitude": 13.08, "longitude": 80.27}]},
            )
        if "api.open-meteo.com" in url:
            return SimpleNamespace(
                status_code=200,
                headers={"content-type": "application/json"},
                json=lambda: {
                    "current": {"temperature_2m": 30.5, "relative_humidity_2m": 70, "apparent_temperature": 33.0, "weather_code": 2, "wind_speed_10m": 12.0},
                    "daily": {"time": ["2026-12-12"], "temperature_2m_max": [32.0], "temperature_2m_min": [25.0], "precipitation_probability_max": [15], "weather_code": [2]},
                },
            )
        if "pollinations.ai" in url:
            return SimpleNamespace(
                status_code=200,
                content=b"\xff\xd8\xff\xe0" + b"0" * 1000,
                headers={"content-type": "image/jpeg"},
            )
        return SimpleNamespace(status_code=404, text="", content=b"", headers={})

    fake_client = FakeGeminiClient(
        [
            SimpleNamespace(text="Here is a delicious Chettinad chicken curry recipe with chef tips!", function_calls=[]),
            SimpleNamespace(text="Summary of the PDF report.", function_calls=[]),
            SimpleNamespace(text="This Python script prints Hello World.", function_calls=[]),
        ]
    )
    gemini = GeminiService(settings=settings, db=db, client=fake_client)
    ctx = ToolContext(
        db=db,
        scheduler=scheduler,
        tz=settings.tz,
        chat_id=settings.telegram_chat_id,
        gemini=gemini,
        web_http_get=fake_http_get,
    )
    tools = ToolRegistry(ctx)
    handlers = AssistantHandlers(
        settings=settings, db=db, scheduler=scheduler, gemini=gemini, tools=tools, tool_ctx=ctx
    )

    # 1. /cricket India -> returns live Cricinfo score
    cric_msg = SimpleNamespace(reply_text=AsyncMock())
    await handlers.cricket_cmd(
        SimpleNamespace(effective_chat=SimpleNamespace(id=settings.telegram_chat_id), message=cric_msg),
        SimpleNamespace(args=["India"]),
    )
    cric_out = cric_msg.reply_text.call_args[0][0]
    assert "India 245/3" in cric_out
    assert "Nepal" not in cric_out

    # 2. Weather & Web Search tools
    w_res = await tools.execute("get_weather", {"location": "Chennai"})
    assert w_res["ok"] is True
    assert w_res["temperature_c"] == 30.5
    assert "Chennai" in w_res["location"]

    s_res = await tools.execute("web_search", {"query": "India vs Australia"})
    assert s_res["ok"] is True
    assert s_res["instant_summary"] == "Test summary"
    assert len(s_res["results"]) == 1

    # 3. /imagine creates image and sends photo via reply_photo
    img_msg = SimpleNamespace(
        reply_text=AsyncMock(),
        reply_photo=AsyncMock(),
        text="/imagine Cyberpunk Marina Beach at sunset",
    )
    await handlers.imagine_cmd(
        SimpleNamespace(effective_chat=SimpleNamespace(id=settings.telegram_chat_id), message=img_msg),
        SimpleNamespace(args=[]),
    )
    img_msg.reply_photo.assert_awaited_once()
    assert "Cyberpunk Marina Beach" in img_msg.reply_photo.call_args.kwargs["caption"]

    # 4. /recipe sends structured cooking prompt to Gemini
    rec_msg = SimpleNamespace(reply_text=AsyncMock(), text="/recipe Chettinad chicken curry")
    await handlers.recipe_cmd(
        SimpleNamespace(effective_chat=SimpleNamespace(id=settings.telegram_chat_id), message=rec_msg),
        SimpleNamespace(args=[]),
    )
    assert "Chettinad chicken curry" in rec_msg.reply_text.call_args[0][0]
    assert "Ingredients" in fake_client.calls[0]["contents"][-1].parts[0].text

    # 5. PDF and Python code file analysis via document_handler
    async def fake_pdf_dl(buf: bytearray):
        buf.extend(b"%PDF-1.4 fake pdf")

    pdf_msg = SimpleNamespace(
        reply_text=AsyncMock(),
        photo=None,
        voice=None,
        audio=None,
        caption="summarize",
        document=SimpleNamespace(
            file_size=1024,
            mime_type="application/pdf",
            file_name="report.pdf",
            get_file=AsyncMock(return_value=SimpleNamespace(download_as_bytearray=fake_pdf_dl)),
        ),
    )
    await handlers.document_handler(
        SimpleNamespace(effective_chat=SimpleNamespace(id=settings.telegram_chat_id), message=pdf_msg),
        SimpleNamespace(),
    )
    assert "Summary of the PDF report." in pdf_msg.reply_text.call_args[0][0]
    assert fake_client.calls[1]["contents"][-1].parts[0].inline_data.mime_type == "application/pdf"

    async def fake_py_dl(buf: bytearray):
        buf.extend(b"print('Hello World')\n")

    py_msg = SimpleNamespace(
        reply_text=AsyncMock(),
        photo=None,
        voice=None,
        audio=None,
        caption="explain this code",
        document=SimpleNamespace(
            file_size=256,
            mime_type="text/x-python",
            file_name="app.py",
            get_file=AsyncMock(return_value=SimpleNamespace(download_as_bytearray=fake_py_dl)),
        ),
    )
    await handlers.document_handler(
        SimpleNamespace(effective_chat=SimpleNamespace(id=settings.telegram_chat_id), message=py_msg),
        SimpleNamespace(),
    )
    assert "Hello World" in py_msg.reply_text.call_args[0][0]
    assert "print('Hello World')" in fake_client.calls[2]["contents"][-1].parts[0].text
