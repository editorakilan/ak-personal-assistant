"""Tool implementations and Gemini function-calling registry."""

from __future__ import annotations

import inspect
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Awaitable, Callable
from zoneinfo import ZoneInfo

from google.genai import types

from bot.calendar_service import CalendarService, build_booking_links
from bot.contacts import (
    ContactsBook,
    build_telegram_share_link,
    build_telegram_username_link,
    build_whatsapp_link,
    build_whatsapp_share_link,
    format_tappable_phone,
    is_phone_input,
)
from bot.db import Database
from bot.email_service import EmailService, is_valid_email
from bot.news_service import NewsService
from bot.scheduler import ReminderScheduler, format_ist_datetime
from bot.web_tools import (
    fetch_cricket_scores,
    fetch_weather,
    generate_image as generate_ai_image,
    web_search as run_web_search,
)


@dataclass
class ToolContext:
    """Shared dependencies available to Gemini-callable tools."""

    db: Database
    scheduler: ReminderScheduler
    tz: ZoneInfo
    chat_id: int
    bot: Any = None
    contacts: ContactsBook | None = None
    calendar: CalendarService | None = None
    email: EmailService | None = None
    news: NewsService | None = None
    gemini: Any = None
    use_search_grounding: bool = False
    web_http_get: Any = None
    pending_ui_actions: list[tuple[str, int]] = field(default_factory=list)
    pending_warnings: list[str] = field(default_factory=list)
    pending_images: list[tuple[bytes, str, str]] = field(default_factory=list)


ToolHandler = Callable[..., dict[str, Any] | Awaitable[dict[str, Any]]]


class ToolRegistry:
    """Executes named tools requested by Gemini function calling."""

    def __init__(self, ctx: ToolContext) -> None:
        self.ctx = ctx
        self._handlers: dict[str, ToolHandler] = {}
        self._declarations: dict[str, types.FunctionDeclaration] = {}
        self._register_all_tools()

    def register(
        self,
        name: str,
        declaration: types.FunctionDeclaration,
        handler: ToolHandler,
    ) -> None:
        self._declarations[name] = declaration
        self._handlers[name] = handler

    @property
    def tool_names(self) -> list[str]:
        return list(self._handlers.keys())

    def get_gemini_tools(self, allow_send_message: bool = True) -> list[types.Tool]:
        blocked = {"send_message", "send_email"} if not allow_send_message else set()
        decls = [
            decl
            for name, decl in self._declarations.items()
            if name not in blocked
        ]
        if not decls:
            return []
        return [types.Tool(function_declarations=decls)]

    async def execute(
        self,
        name: str,
        args: dict[str, Any],
        allow_send_message: bool = True,
    ) -> dict[str, Any]:
        if name in ("send_message", "send_email") and not allow_send_message:
            return {
                "ok": False,
                "error": f"Blocked by security policy: voice transcripts and forwarded messages cannot trigger {name}.",
            }
        handler = self._handlers.get(name)
        if handler is None:
            return {"ok": False, "error": f"Unknown tool: {name}"}
        try:
            result = handler(**args)
            if inspect.isawaitable(result):
                return await result
            return result
        except TypeError as exc:
            return {"ok": False, "error": f"Invalid arguments for {name}: {exc}"}
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    def _register_all_tools(self) -> None:
        self.register(
            name="add_reminder",
            declaration=types.FunctionDeclaration(
                name="add_reminder",
                description=(
                    "Create a reminder in Asia/Kolkata timezone. Understands Tamil, Tanglish, "
                    "and English requests (e.g., 'naalaiku 6 mani ku...')."
                ),
                parameters=types.Schema(
                    type=types.Type.OBJECT,
                    properties={
                        "text": types.Schema(
                            type=types.Type.STRING,
                            description="What to remind the user about.",
                        ),
                        "datetime_iso": types.Schema(
                            type=types.Type.STRING,
                            description=(
                                "Target reminder date and time in ISO-8601 format with Asia/Kolkata offset, "
                                "e.g. '2026-12-11T18:00:00+05:30'."
                            ),
                        ),
                        "category": types.Schema(
                            type=types.Type.STRING,
                            description="Reminder category: 'job', 'work', or 'personal'.",
                            enum=["job", "work", "personal"],
                        ),
                        "recurrence": types.Schema(
                            type=types.Type.STRING,
                            description="Optional recurrence schedule: 'none', 'daily', 'weekly', or 'weekdays'.",
                            enum=["none", "daily", "weekly", "weekdays"],
                        ),
                    },
                    required=["text", "datetime_iso", "category"],
                ),
            ),
            handler=self._add_reminder,
        )

        self.register(
            name="add_job_followup",
            declaration=types.FunctionDeclaration(
                name="add_job_followup",
                description=(
                    "Track a job application in SQLite/Postgres and schedule a follow-up reminder in N days."
                ),
                parameters=types.Schema(
                    type=types.Type.OBJECT,
                    properties={
                        "company": types.Schema(type=types.Type.STRING, description="Company name."),
                        "role": types.Schema(type=types.Type.STRING, description="Job role or title."),
                        "days": types.Schema(
                            type=types.Type.INTEGER,
                            description="Number of days from today to schedule the follow-up reminder.",
                        ),
                    },
                    required=["company", "role", "days"],
                ),
            ),
            handler=self._add_job_followup,
        )

        self.register(
            name="call_contact",
            declaration=types.FunctionDeclaration(
                name="call_contact",
                description=(
                    "Look up a contact from contacts.json by name or Tamil/English alias "
                    "and return their phone number as tappable text."
                ),
                parameters=types.Schema(
                    type=types.Type.OBJECT,
                    properties={
                        "name": types.Schema(
                            type=types.Type.STRING,
                            description="Contact name or alias in Tamil or English.",
                        ),
                    },
                    required=["name"],
                ),
            ),
            handler=self._call_contact,
        )

        self.register(
            name="send_message",
            declaration=types.FunctionDeclaration(
                name="send_message",
                description=(
                    "Prepare a message to anyone: a saved contact, a phone number (e.g. +919876543210), "
                    "a Telegram numeric user/chat ID, a Telegram @username, or any recipient name "
                    "(shows Send / Cancel confirmation buttons before sending or sharing links)."
                ),
                parameters=types.Schema(
                    type=types.Type.OBJECT,
                    properties={
                        "name": types.Schema(
                            type=types.Type.STRING,
                            description=(
                                "Recipient name/alias, phone number (+91...), Telegram numeric ID, "
                                "or @username."
                            ),
                        ),
                        "text": types.Schema(
                            type=types.Type.STRING,
                            description="Message text to send.",
                        ),
                        "channel": types.Schema(
                            type=types.Type.STRING,
                            description="Optional preferred channel: 'auto', 'telegram', or 'whatsapp'.",
                            enum=["auto", "telegram", "whatsapp"],
                        ),
                    },
                    required=["name", "text"],
                ),
            ),
            handler=self._send_message,
        )

        self.register(
            name="send_email",
            declaration=types.FunctionDeclaration(
                name="send_email",
                description=(
                    "Prepare an email to send directly from the bot to any receiver email address "
                    "(or saved contact with an email). Shows Send Email / Cancel confirmation buttons."
                ),
                parameters=types.Schema(
                    type=types.Type.OBJECT,
                    properties={
                        "to_email": types.Schema(
                            type=types.Type.STRING,
                            description="Receiver email address (e.g. 'alex@example.com') or contact name with saved email.",
                        ),
                        "subject": types.Schema(
                            type=types.Type.STRING,
                            description="Email subject line.",
                        ),
                        "body": types.Schema(
                            type=types.Type.STRING,
                            description="Full email message body.",
                        ),
                    },
                    required=["to_email", "subject", "body"],
                ),
            ),
            handler=self._send_email,
        )

        self.register(
            name="add_contact",
            declaration=types.FunctionDeclaration(
                name="add_contact",
                description="Save or update a person in contacts.json with phone, Telegram ID, email, or aliases.",
                parameters=types.Schema(
                    type=types.Type.OBJECT,
                    properties={
                        "name": types.Schema(type=types.Type.STRING, description="Contact's display name."),
                        "phone": types.Schema(type=types.Type.STRING, description="Optional phone number with country code."),
                        "telegram_id": types.Schema(type=types.Type.INTEGER, description="Optional numeric Telegram user ID."),
                        "email": types.Schema(type=types.Type.STRING, description="Optional email address."),
                    },
                    required=["name"],
                ),
            ),
            handler=self._add_contact,
        )

        self.register(
            name="add_calendar_event",
            declaration=types.FunctionDeclaration(
                name="add_calendar_event",
                description="Add an event to Google Calendar using Asia/Kolkata timezone.",
                parameters=types.Schema(
                    type=types.Type.OBJECT,
                    properties={
                        "summary": types.Schema(type=types.Type.STRING, description="Event title."),
                        "start_datetime_iso": types.Schema(
                            type=types.Type.STRING,
                            description="Start date/time in ISO-8601 format, e.g. '2026-12-11T15:00:00+05:30'.",
                        ),
                        "end_datetime_iso": types.Schema(
                            type=types.Type.STRING,
                            description="Optional end date/time in ISO-8601 format (defaults to +1 hour).",
                        ),
                        "description": types.Schema(type=types.Type.STRING, description="Optional event notes."),
                        "location": types.Schema(type=types.Type.STRING, description="Optional event location."),
                    },
                    required=["summary", "start_datetime_iso"],
                ),
            ),
            handler=self._add_calendar_event,
        )

        self.register(
            name="list_calendar_events",
            declaration=types.FunctionDeclaration(
                name="list_calendar_events",
                description="List events from Google Calendar for today, a specific date, or the next N days (1-30).",
                parameters=types.Schema(
                    type=types.Type.OBJECT,
                    properties={
                        "days": types.Schema(
                            type=types.Type.INTEGER,
                            description="Number of days to list starting from start_date_iso or today (default 1).",
                        ),
                        "start_date_iso": types.Schema(
                            type=types.Type.STRING,
                            description="Optional start date in ISO-8601 format (e.g. '2026-12-13T00:00:00+05:30').",
                        ),
                    },
                ),
            ),
            handler=self._list_calendar_events,
        )

        self.register(
            name="delete_calendar_event",
            declaration=types.FunctionDeclaration(
                name="delete_calendar_event",
                description="Delete an event from Google Calendar by its event_id.",
                parameters=types.Schema(
                    type=types.Type.OBJECT,
                    properties={
                        "event_id": types.Schema(type=types.Type.STRING, description="Google Calendar event ID."),
                    },
                    required=["event_id"],
                ),
            ),
            handler=self._delete_calendar_event,
        )

        self.register(
            name="booking_links",
            declaration=types.FunctionDeclaration(
                name="booking_links",
                description=(
                    "Generate search links for travel, tickets, hotels, or events (search links only, no payments)."
                ),
                parameters=types.Schema(
                    type=types.Type.OBJECT,
                    properties={
                        "query": types.Schema(
                            type=types.Type.STRING,
                            description="What the user wants to search or book (e.g. 'Chennai to Bangalore train').",
                        ),
                    },
                    required=["query"],
                ),
            ),
            handler=self._booking_links,
        )

        self.register(
            name="get_news",
            declaration=types.FunctionDeclaration(
                name="get_news",
                description=(
                    "Fetch latest news headlines and summaries from configured RSS feeds "
                    "(tamilnadu, india, sports, world, business, tech, cinema_media) or search by keyword."
                ),
                parameters=types.Schema(
                    type=types.Type.OBJECT,
                    properties={
                        "category": types.Schema(
                            type=types.Type.STRING,
                            description="Optional category: tamilnadu, india, sports, world, business, tech, cinema_media.",
                        ),
                        "keyword": types.Schema(
                            type=types.Type.STRING,
                            description="Optional keyword or company name (e.g. 'Dolby') to filter headlines.",
                        ),
                    },
                ),
            ),
            handler=self._get_news,
        )

        self.register(
            name="save_note",
            declaration=types.FunctionDeclaration(
                name="save_note",
                description="Save a personal note.",
                parameters=types.Schema(
                    type=types.Type.OBJECT,
                    properties={
                        "text": types.Schema(type=types.Type.STRING, description="Note text to save."),
                    },
                    required=["text"],
                ),
            ),
            handler=self._save_note,
        )

        self.register(
            name="add_todo",
            declaration=types.FunctionDeclaration(
                name="add_todo",
                description="Add an untimed task/to-do item (separate from timed reminders).",
                parameters=types.Schema(
                    type=types.Type.OBJECT,
                    properties={
                        "text": types.Schema(type=types.Type.STRING, description="Task description."),
                    },
                    required=["text"],
                ),
            ),
            handler=self._add_todo,
        )

        self.register(
            name="get_cricket_scores",
            declaration=types.FunctionDeclaration(
                name="get_cricket_scores",
                description=(
                    "Get live cricket match scores (ESPNcricinfo) and recent cricket match results/updates "
                    "(e.g. India, IPL, CSK, Australia, Test, ODI, T20)."
                ),
                parameters=types.Schema(
                    type=types.Type.OBJECT,
                    properties={
                        "query": types.Schema(
                            type=types.Type.STRING,
                            description="Optional team, tournament, or match filter (e.g. 'India', 'IPL', 'CSK').",
                        ),
                    },
                ),
            ),
            handler=self._get_cricket_scores,
        )

        self.register(
            name="get_weather",
            declaration=types.FunctionDeclaration(
                name="get_weather",
                description="Get current weather and 3-day forecast for any city or location.",
                parameters=types.Schema(
                    type=types.Type.OBJECT,
                    properties={
                        "location": types.Schema(type=types.Type.STRING, description="City or place name (e.g. 'Chennai')."),
                    },
                    required=["location"],
                ),
            ),
            handler=self._get_weather,
        )

        self.register(
            name="web_search",
            declaration=types.FunctionDeclaration(
                name="web_search",
                description=(
                    "Search the web for live or recent information (sports results, current events, facts, "
                    "prices, releases, general web lookup)."
                ),
                parameters=types.Schema(
                    type=types.Type.OBJECT,
                    properties={
                        "query": types.Schema(type=types.Type.STRING, description="Search query."),
                    },
                    required=["query"],
                ),
            ),
            handler=self._web_search,
        )

        self.register(
            name="generate_image",
            declaration=types.FunctionDeclaration(
                name="generate_image",
                description=(
                    "Create/generate a new AI image from the user's idea or description and send it directly in chat. "
                    "Always write a detailed, vivid English visual prompt."
                ),
                parameters=types.Schema(
                    type=types.Type.OBJECT,
                    properties={
                        "prompt": types.Schema(
                            type=types.Type.STRING,
                            description="Detailed English visual description of the image to generate.",
                        ),
                        "aspect": types.Schema(
                            type=types.Type.STRING,
                            description="Optional aspect ratio: 'square', 'landscape', or 'portrait'.",
                            enum=["square", "landscape", "portrait"],
                        ),
                    },
                    required=["prompt"],
                ),
            ),
            handler=self._generate_image,
        )

        if self.ctx.use_search_grounding:
            self.register(
                name="search_current_events",
                declaration=types.FunctionDeclaration(
                    name="search_current_events",
                    description="Use Gemini Google Search grounding to answer 'what happened with X' questions.",
                    parameters=types.Schema(
                        type=types.Type.OBJECT,
                        properties={
                            "query": types.Schema(type=types.Type.STRING, description="Question or topic to search."),
                        },
                        required=["query"],
                    ),
                ),
                handler=self._search_current_events,
            )

    def _add_reminder(
        self,
        text: str,
        datetime_iso: str,
        category: str = "personal",
        recurrence: str = "none",
    ) -> dict[str, Any]:
        autoconfirm = self.ctx.db.get_autoconfirm()
        if autoconfirm:
            reminder = self.ctx.scheduler.schedule_reminder(
                text=text,
                datetime_iso=datetime_iso,
                category=category,
                recurrence=recurrence,
            )
            dt = self.ctx.scheduler.parse_datetime(reminder.trigger_at)
            return {
                "ok": True,
                "scheduled": True,
                "id": reminder.id,
                "text": reminder.text,
                "category": reminder.category,
                "trigger_at": reminder.trigger_at,
                "formatted_time": format_ist_datetime(dt, self.ctx.tz),
                "recurrence": reminder.recurrence,
            }

        reminder = self.ctx.scheduler.create_unconfirmed_reminder(
            text=text,
            datetime_iso=datetime_iso,
            category=category,
            recurrence=recurrence,
        )
        dt = self.ctx.scheduler.parse_datetime(reminder.trigger_at)
        self.ctx.pending_ui_actions.append(("confirm_reminder", reminder.id))
        return {
            "ok": True,
            "scheduled": False,
            "awaiting_confirmation": True,
            "id": reminder.id,
            "text": reminder.text,
            "category": reminder.category,
            "trigger_at": reminder.trigger_at,
            "formatted_time": format_ist_datetime(dt, self.ctx.tz),
            "recurrence": reminder.recurrence,
            "note": "Do NOT claim it is scheduled yet; a Confirm/Change time/Cancel prompt will be shown.",
        }

    def _add_job_followup(self, company: str, role: str, days: int) -> dict[str, Any]:
        safe_days = max(0, int(days))
        now = datetime.now(self.ctx.tz)
        if safe_days == 0:
            followup_dt = now + timedelta(hours=2)
        else:
            followup_dt = (now + timedelta(days=safe_days)).replace(
                hour=9, minute=0, second=0, microsecond=0
            )

        reminder_text = f"Follow up with {company.strip()} for {role.strip()}"
        reminder = self.ctx.scheduler.schedule_reminder(
            text=reminder_text,
            datetime_iso=followup_dt.isoformat(),
            category="job",
            recurrence="none",
        )
        job = self.ctx.db.create_job(
            company=company.strip(),
            role=role.strip(),
            followup_at=reminder.trigger_at,
            reminder_id=reminder.id,
            status="applied",
        )
        return {
            "ok": True,
            "job_id": job.id,
            "reminder_id": reminder.id,
            "company": job.company,
            "role": job.role,
            "status": job.status,
            "followup_at": job.followup_at,
        }

    def _call_contact(self, name: str) -> dict[str, Any]:
        if self.ctx.contacts is None:
            return {"ok": False, "error": "Contacts module is not initialized."}
        if not self.ctx.contacts.is_configured:
            return {
                "ok": False,
                "error": (
                    f"{self.ctx.contacts.contacts_path.name} not found (and CONTACTS_JSON is not set). "
                    "Copy contacts.example.json to contacts.json first."
                ),
            }
        contact = self.ctx.contacts.find_contact(name)
        if contact is None:
            return {"ok": False, "error": f"No contact found matching '{name}'."}
        if not contact.phone:
            return {"ok": False, "error": f"Contact '{contact.name}' has no phone number saved."}
        tappable = format_tappable_phone(contact.phone)
        return {
            "ok": True,
            "name": contact.name,
            "phone": tappable,
            "display": f"📞 {contact.name}\n{tappable}",
        }

    async def _send_message(self, name: str, text: str, channel: str = "auto") -> dict[str, Any]:
        target_raw = (name or "").strip()
        clean_text = (text or "").strip()
        if not target_raw:
            return {"ok": False, "error": "Recipient cannot be empty."}
        if not clean_text:
            return {"ok": False, "error": "Message text cannot be empty."}

        preferred = (channel or "auto").strip().lower()

        # 1. If recipient is an email address, prepare an email draft directly
        if is_valid_email(target_raw):
            return await self._send_email(
                to_email=target_raw,
                subject="Message from AK Assistant",
                body=clean_text,
            )

        # 2. Check saved contacts first
        contact = None
        if self.ctx.contacts is not None and self.ctx.contacts.is_configured:
            contact = self.ctx.contacts.find_contact(target_raw)

        if contact is not None:
            recipient_name = contact.name
            tg_id = contact.telegram_id
            phone = contact.phone
            if preferred == "whatsapp" and phone:
                resolved_channel = "whatsapp_link"
                wa_link = build_whatsapp_link(phone, clean_text)
            elif tg_id is not None:
                resolved_channel = "telegram"
                wa_link = build_whatsapp_link(phone, clean_text) if phone else None
            elif phone:
                resolved_channel = "whatsapp_link"
                wa_link = build_whatsapp_link(phone, clean_text)
            elif contact.email:
                return await self._send_email(
                    to_email=contact.email,
                    subject="Message from AK Assistant",
                    body=clean_text,
                )
            else:
                resolved_channel = "share_links"
                wa_link = build_whatsapp_share_link(clean_text)
                tg_id = None
        # 3. Direct Telegram ID (e.g. 'tg:123456' or explicit telegram channel with numeric ID)
        elif target_raw.lower().startswith("tg:") and target_raw[3:].strip().lstrip("-").isdigit():
            tg_id = int(target_raw[3:].strip())
            recipient_name = f"Telegram User {tg_id}"
            phone = None
            resolved_channel = "telegram"
            wa_link = None
        elif (
            preferred == "telegram" and target_raw.lstrip("-").isdigit()
        ) or (target_raw.startswith("-100") and target_raw[1:].isdigit()):
            tg_id = int(target_raw)
            recipient_name = f"Telegram Chat {tg_id}"
            phone = None
            resolved_channel = "telegram"
            wa_link = None
        # 4. Direct @username on Telegram
        elif target_raw.startswith("@") and len(target_raw) > 2:
            recipient_name = target_raw
            tg_id = None
            phone = None
            resolved_channel = "telegram_link"
            wa_link = build_telegram_username_link(target_raw, clean_text)
        # 5. Direct phone number (e.g. +919876543210 or 9876543210)
        elif is_phone_input(target_raw):
            recipient_name = format_tappable_phone(target_raw)
            tg_id = None
            phone = recipient_name
            resolved_channel = "whatsapp_link"
            wa_link = build_whatsapp_link(phone, clean_text)
        # 6. Anyone else by name -> generate universal WhatsApp + Telegram share links
        else:
            recipient_name = target_raw
            tg_id = None
            phone = None
            resolved_channel = "share_links"
            wa_link = build_whatsapp_share_link(clean_text)

        pending = self.ctx.db.create_pending_message(
            contact_name=recipient_name,
            channel=resolved_channel,
            text=clean_text,
            telegram_id=tg_id,
            phone=phone,
            whatsapp_link=wa_link,
        )
        self.ctx.pending_ui_actions.append(("confirm_send", pending.id))
        res: dict[str, Any] = {
            "ok": True,
            "awaiting_confirmation": True,
            "pending_message_id": pending.id,
            "recipient": recipient_name,
            "channel": resolved_channel,
            "text": clean_text,
            "note": "Do NOT claim the message was sent yet; Send / Cancel buttons will be shown.",
        }
        if resolved_channel == "share_links":
            res["telegram_share_link"] = build_telegram_share_link(clean_text)
            res["whatsapp_share_link"] = wa_link
            res["hint"] = (
                "Recipient is not in contacts; universal WhatsApp and Telegram share-picker links "
                "were prepared so the user can send to anyone."
            )
        return res

    async def _send_email(self, to_email: str, subject: str, body: str) -> dict[str, Any]:
        target = (to_email or "").strip()
        if not is_valid_email(target) and self.ctx.contacts is not None and self.ctx.contacts.is_configured:
            contact = self.ctx.contacts.find_contact(target)
            if contact is not None and contact.email:
                target = contact.email.strip()

        if not is_valid_email(target):
            return {
                "ok": False,
                "error": f"Please provide a valid receiver email address (got '{to_email}').",
            }

        clean_subject = (subject or "").strip() or "Message from AK Assistant"
        clean_body = (body or "").strip()
        if not clean_body:
            return {"ok": False, "error": "Email body cannot be empty."}

        if self.ctx.email is not None and not self.ctx.email.is_configured:
            return {
                "ok": False,
                "error": (
                    "Email (SMTP) is not configured yet. Set SMTP_USER and SMTP_PASSWORD "
                    "(e.g. Gmail + 16-char Google App Password) in .env first."
                ),
            }

        pending = self.ctx.db.create_pending_email(
            to_email=target,
            subject=clean_subject,
            body=clean_body,
        )
        self.ctx.pending_ui_actions.append(("confirm_email", pending.id))
        return {
            "ok": True,
            "awaiting_confirmation": True,
            "pending_email_id": pending.id,
            "to_email": target,
            "subject": clean_subject,
            "body": clean_body,
            "note": "Do NOT claim the email was sent yet; Send Email / Cancel buttons will be shown.",
        }

    def _add_contact(
        self,
        name: str,
        phone: str = "",
        telegram_id: int | None = None,
        email: str = "",
    ) -> dict[str, Any]:
        if self.ctx.contacts is None:
            return {"ok": False, "error": "Contacts module is not initialized."}
        saved = self.ctx.contacts.save_contact(
            name=name,
            phone=phone or None,
            telegram_id=telegram_id,
            email=email or None,
        )
        return {
            "ok": True,
            "name": saved.name,
            "phone": saved.phone,
            "telegram_id": saved.telegram_id,
            "email": saved.email,
        }

    async def _add_calendar_event(
        self,
        summary: str,
        start_datetime_iso: str,
        end_datetime_iso: str | None = None,
        description: str = "",
        location: str = "",
    ) -> dict[str, Any]:
        if self.ctx.calendar is None:
            return {"ok": False, "error": "Calendar service is not initialized."}
        return await self.ctx.calendar.add_calendar_event(
            summary=summary,
            start_datetime_iso=start_datetime_iso,
            end_datetime_iso=end_datetime_iso,
            description=description,
            location=location,
        )

    async def _list_calendar_events(
        self,
        days: int = 1,
        start_date_iso: str | None = None,
    ) -> dict[str, Any]:
        if self.ctx.calendar is None:
            return {"ok": False, "error": "Calendar service is not initialized."}
        return await self.ctx.calendar.list_events(days=days, start_date_iso=start_date_iso)

    async def _delete_calendar_event(self, event_id: str) -> dict[str, Any]:
        if self.ctx.calendar is None:
            return {"ok": False, "error": "Calendar service is not initialized."}
        return await self.ctx.calendar.delete_event(event_id=event_id)

    def _booking_links(self, query: str) -> dict[str, Any]:
        return build_booking_links(query)

    async def _get_news(self, category: str = "", keyword: str = "") -> dict[str, Any]:
        if self.ctx.news is None or self.ctx.gemini is None:
            return {"ok": False, "error": "News service is not initialized."}
        query = (keyword or category or "").strip()
        mode = self.ctx.db.get_news_mode("tamil")
        report, warnings = await self.ctx.news.get_formatted_news(
            gemini=self.ctx.gemini,
            mode=mode,
            query=query,
            per_category=5,
        )
        self.ctx.pending_warnings.extend(warnings)
        return {
            "ok": True,
            "mode": mode,
            "query": query or "all",
            "report": report,
        }

    def _save_note(self, text: str) -> dict[str, Any]:
        note = self.ctx.db.create_note(text=text, source="text")
        return {"ok": True, "id": note.id, "text": note.text}

    def _add_todo(self, text: str) -> dict[str, Any]:
        todo = self.ctx.db.create_todo(text=text)
        return {"ok": True, "id": todo.id, "text": todo.text}

    async def _get_cricket_scores(self, query: str = "") -> dict[str, Any]:
        return await fetch_cricket_scores(query=query, http_get=self.ctx.web_http_get)

    async def _get_weather(self, location: str) -> dict[str, Any]:
        return await fetch_weather(location=location, http_get=self.ctx.web_http_get)

    async def _web_search(self, query: str) -> dict[str, Any]:
        return await run_web_search(query=query, http_get=self.ctx.web_http_get)

    async def _generate_image(self, prompt: str, aspect: str = "square") -> dict[str, Any]:
        dims = {
            "square": (1024, 1024),
            "landscape": (1280, 720),
            "portrait": (720, 1280),
        }.get((aspect or "square").strip().lower(), (1024, 1024))
        gemini_client = getattr(self.ctx.gemini, "client", None) if self.ctx.gemini is not None else None
        gemini_img_model = (
            getattr(getattr(self.ctx.gemini, "settings", None), "gemini_image_model", "")
            if self.ctx.gemini is not None
            else ""
        )
        res = await generate_ai_image(
            prompt=prompt,
            width=dims[0],
            height=dims[1],
            gemini_client=gemini_client,
            gemini_image_model=gemini_img_model,
            http_get=self.ctx.web_http_get,
        )
        if not res.get("ok"):
            return res
        img_idx = len(self.ctx.pending_images)
        self.ctx.pending_images.append((res["image_bytes"], res["mime_type"], res["prompt"]))
        self.ctx.pending_ui_actions.append(("send_image", img_idx))
        return {
            "ok": True,
            "queued_for_telegram": True,
            "prompt": res["prompt"],
            "provider": res.get("provider", "ai"),
            "note": "The generated image will be sent automatically right after your reply.",
        }

    async def _search_current_events(self, query: str) -> dict[str, Any]:
        if self.ctx.gemini is None:
            return {"ok": False, "error": "Gemini service not initialized."}
        answer, warn = await self.ctx.gemini.answer_with_search_grounding(query)
        if warn:
            self.ctx.pending_warnings.append(warn)
        return {"ok": True, "answer": answer}
