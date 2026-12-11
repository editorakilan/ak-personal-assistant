"""Tool implementations and Gemini function-calling registry."""

from __future__ import annotations

import inspect
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Awaitable, Callable
from zoneinfo import ZoneInfo

from google.genai import types

from bot.calendar_service import CalendarService, build_booking_links
from bot.contacts import ContactsBook, build_whatsapp_link, format_tappable_phone
from bot.db import Database
from bot.news_service import NewsService
from bot.scheduler import ReminderScheduler, format_ist_datetime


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
    news: NewsService | None = None
    gemini: Any = None
    use_search_grounding: bool = False
    pending_ui_actions: list[tuple[str, int]] = field(default_factory=list)
    pending_warnings: list[str] = field(default_factory=list)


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
        decls = [
            decl
            for name, decl in self._declarations.items()
            if allow_send_message or name != "send_message"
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
        if name == "send_message" and not allow_send_message:
            return {
                "ok": False,
                "error": "Blocked by security policy: voice transcripts and forwarded messages cannot trigger send_message.",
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
                    "Prepare a message to a contact (shows Send / Cancel confirmation buttons before sending "
                    "on Telegram or generating a WhatsApp wa.me link)."
                ),
                parameters=types.Schema(
                    type=types.Type.OBJECT,
                    properties={
                        "name": types.Schema(
                            type=types.Type.STRING,
                            description="Contact name or alias in Tamil or English.",
                        ),
                        "text": types.Schema(
                            type=types.Type.STRING,
                            description="Message text to send.",
                        ),
                    },
                    required=["name", "text"],
                ),
            ),
            handler=self._send_message,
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

    async def _send_message(self, name: str, text: str) -> dict[str, Any]:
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

        clean_text = text.strip()
        if not clean_text:
            return {"ok": False, "error": "Message text cannot be empty."}

        if contact.telegram_id is not None:
            channel = "telegram"
            wa_link = build_whatsapp_link(contact.phone, clean_text) if contact.phone else None
        elif contact.phone:
            channel = "whatsapp_link"
            wa_link = build_whatsapp_link(contact.phone, clean_text)
        else:
            return {"ok": False, "error": f"Contact '{contact.name}' has neither telegram_id nor phone."}

        pending = self.ctx.db.create_pending_message(
            contact_name=contact.name,
            channel=channel,
            text=clean_text,
            telegram_id=contact.telegram_id,
            phone=contact.phone,
            whatsapp_link=wa_link,
        )
        self.ctx.pending_ui_actions.append(("confirm_send", pending.id))
        return {
            "ok": True,
            "awaiting_confirmation": True,
            "pending_message_id": pending.id,
            "recipient": contact.name,
            "channel": channel,
            "text": clean_text,
            "note": "Do NOT claim the message was sent yet; Send / Cancel buttons will be shown.",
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

    async def _search_current_events(self, query: str) -> dict[str, Any]:
        if self.ctx.gemini is None:
            return {"ok": False, "error": "Gemini service not initialized."}
        answer, warn = await self.ctx.gemini.answer_with_search_grounding(query)
        if warn:
            self.ctx.pending_warnings.append(warn)
        return {"ok": True, "answer": answer}
