"""Tool implementations and Gemini function-calling registry."""

from __future__ import annotations

import inspect
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, Awaitable, Callable
from zoneinfo import ZoneInfo

from google.genai import types

from bot.calendar_service import CalendarService, build_booking_links
from bot.contacts import ContactsBook, format_tappable_phone, send_contact_message
from bot.db import Database
from bot.scheduler import ReminderScheduler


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

    def get_gemini_tools(self) -> list[types.Tool]:
        if not self._declarations:
            return []
        return [types.Tool(function_declarations=list(self._declarations.values()))]

    async def execute(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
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
                    "Schedule a reminder in Asia/Kolkata timezone. Understands Tamil, Tanglish, "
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
                    "Track a job application in SQLite and schedule a follow-up reminder in N days."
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
                    "Send a message to a contact. Sends directly on Telegram if telegram_id exists, "
                    "otherwise returns a pre-filled WhatsApp wa.me link."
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

    def _add_reminder(
        self,
        text: str,
        datetime_iso: str,
        category: str = "personal",
        recurrence: str = "none",
    ) -> dict[str, Any]:
        reminder = self.ctx.scheduler.schedule_reminder(
            text=text,
            datetime_iso=datetime_iso,
            category=category,
            recurrence=recurrence,
        )
        return {
            "ok": True,
            "id": reminder.id,
            "text": reminder.text,
            "category": reminder.category,
            "trigger_at": reminder.trigger_at,
            "recurrence": reminder.recurrence,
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
        return await send_contact_message(
            book=self.ctx.contacts,
            name=name,
            text=text,
            bot=self.ctx.bot,
        )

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
