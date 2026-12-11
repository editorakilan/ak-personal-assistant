"""Telegram Bot handlers for voice notes, text chat, reminders, and commands."""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Any

from telegram import BotCommand, Update
from telegram.ext import (
    Application,
    CallbackQueryHandler,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

from bot.config import Settings, VALID_MODES, VALID_REMINDER_CATEGORIES
from bot.db import Database
from bot.gemini_service import GeminiRateLimitError, GeminiService
from bot.scheduler import CATEGORY_LABELS, ReminderScheduler
from bot.tools import ToolRegistry

logger = logging.getLogger(__name__)


class AssistantHandlers:
    """Collection of authorized Telegram bot handlers."""

    def __init__(
        self,
        settings: Settings,
        db: Database,
        scheduler: ReminderScheduler,
        gemini: GeminiService,
        tools: ToolRegistry,
    ) -> None:
        self.settings = settings
        self.db = db
        self.scheduler = scheduler
        self.gemini = gemini
        self.tools = tools

    def is_authorized(self, update: Update) -> bool:
        chat = update.effective_chat
        if chat is None:
            return False
        if chat.id != self.settings.telegram_chat_id:
            logger.warning("Ignored unauthorized access attempt from chat_id=%s", chat.id)
            return False
        return True

    async def start_cmd(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self.is_authorized(update) or not update.message:
            return
        mode = self.db.get_voice_mode(self.settings.default_mode)
        await update.message.reply_text(
            "👋 Personal AI Assistant ready!\n\n"
            "Send a voice note (Tamil / Tanglish / English) or type a message.\n\n"
            "Commands:\n"
            f"• /mode [tamil|tanglish|english] (current: {mode})\n"
            "• /list [job|work|personal] — list active reminders\n"
            "• /today — list today's reminders\n"
            "• /delete <id> — delete a reminder\n"
            "• /jobs — list tracked job applications\n"
            "• /jobstatus <id> <status> — update job status\n"
            "• /call <name> — get contact's tappable phone number\n"
            "• /msg <name> <text> — message contact via TG or wa.me\n"
            "• /book <query> — search links (flights, trains, tickets)\n"
            "• /usage — today's Gemini API usage\n"
            "• /clear — clear short-term chat memory"
        )

    async def mode_cmd(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self.is_authorized(update) or not update.message:
            return
        if not context.args:
            current = self.db.get_voice_mode(self.settings.default_mode)
            await update.message.reply_text(
                f"🎙️ Current voice mode: *{current}*\n"
                "Usage: `/mode tamil` | `/mode tanglish` | `/mode english`",
                parse_mode="Markdown",
            )
            return

        requested = context.args[0].strip().lower()
        if requested not in VALID_MODES:
            await update.message.reply_text(
                f"Invalid mode `{requested}`. Choose one of: tamil, tanglish, english.",
                parse_mode="Markdown",
            )
            return

        self.db.set_voice_mode(requested)
        descriptions = {
            "tamil": "Tamil script for Tamil words, English words stay English",
            "tanglish": "Everything in Roman letters",
            "english": "Translate speech to English",
        }
        await update.message.reply_text(
            f"✅ Voice mode set to `{requested}` ({descriptions[requested]}).",
            parse_mode="Markdown",
        )

    def _format_reminder_lines(self, reminders: list[Any]) -> list[str]:
        lines: list[str] = []
        for r in reminders:
            badge = CATEGORY_LABELS.get(r.category, r.category.upper())
            try:
                dt = datetime.fromisoformat(r.trigger_at).astimezone(self.settings.tz)
                when_str = dt.strftime("%Y-%m-%d %H:%M")
            except ValueError:
                when_str = r.trigger_at
            rec = f" [{r.recurrence}]" if r.recurrence != "none" else ""
            lines.append(f"• #{r.id} [{badge}] {when_str}{rec} — {r.text}")
        return lines

    async def list_cmd(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self.is_authorized(update) or not update.message:
            return
        category: str | None = None
        if context.args:
            arg = context.args[0].strip().lower()
            if arg not in VALID_REMINDER_CATEGORIES:
                await update.message.reply_text(
                    "Invalid category. Use `/list`, `/list job`, `/list work`, or `/list personal`.",
                    parse_mode="Markdown",
                )
                return
            category = arg

        reminders = self.db.list_reminders(category=category, include_done=False)
        if not reminders:
            scope = f" in category '{category}'" if category else ""
            await update.message.reply_text(f"📭 No pending reminders{scope}.")
            return

        header = f"📋 Pending Reminders{f' ({category})' if category else ''}:"
        await update.message.reply_text("\n".join([header, *self._format_reminder_lines(reminders)]))

    async def today_cmd(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self.is_authorized(update) or not update.message:
            return
        today_date = datetime.now(self.settings.tz).date()
        today_reminders = []
        for r in self.db.list_reminders(include_done=False):
            try:
                dt = datetime.fromisoformat(r.trigger_at).astimezone(self.settings.tz)
            except ValueError:
                continue
            if dt.date() == today_date:
                today_reminders.append(r)

        if not today_reminders:
            await update.message.reply_text(f"📭 No pending reminders for today ({today_date.isoformat()}).")
            return

        header = f"📅 Today's Reminders ({today_date.isoformat()}):"
        await update.message.reply_text("\n".join([header, *self._format_reminder_lines(today_reminders)]))

    async def delete_cmd(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self.is_authorized(update) or not update.message:
            return
        if not context.args:
            await update.message.reply_text("Usage: `/delete <id>`", parse_mode="Markdown")
            return
        try:
            reminder_id = int(context.args[0].lstrip("#"))
        except ValueError:
            await update.message.reply_text("Reminder ID must be a number, e.g. `/delete 3`.", parse_mode="Markdown")
            return

        deleted = self.scheduler.delete_reminder(reminder_id)
        if deleted is None:
            await update.message.reply_text(f"❌ Reminder #{reminder_id} not found.")
            return
        await update.message.reply_text(f"🗑️ Deleted reminder #{deleted.id}: {deleted.text}")

    async def usage_cmd(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self.is_authorized(update) or not update.message:
            return
        today, req_count, voice_count = self.db.get_today_usage()
        limit = self.settings.daily_usage_limit
        pct = int(round((req_count / limit) * 100)) if limit else 0
        await update.message.reply_text(
            f"📊 Gemini Usage ({today}):\n"
            f"• Total API requests: {req_count}/{limit} ({pct}%)\n"
            f"• Voice transcriptions: {voice_count}"
        )

    async def clear_cmd(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self.is_authorized(update) or not update.message:
            return
        self.db.clear_chat_history(update.effective_chat.id)
        await update.message.reply_text("🧹 Short-term chat memory cleared.")

    async def jobs_cmd(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self.is_authorized(update) or not update.message:
            return
        jobs = self.db.list_jobs()
        if not jobs:
            await update.message.reply_text("💼 No tracked job applications yet.")
            return
        lines = ["💼 Tracked Job Applications:"]
        for j in jobs:
            try:
                dt = datetime.fromisoformat(j.followup_at).astimezone(self.settings.tz)
                when_str = dt.strftime("%Y-%m-%d %H:%M")
            except ValueError:
                when_str = j.followup_at
            rem_info = f" (reminder #{j.reminder_id})" if j.reminder_id else ""
            lines.append(f"• #{j.id} {j.company} — {j.role} [{j.status}] • Follow-up: {when_str}{rem_info}")
        await update.message.reply_text("\n".join(lines))

    async def jobstatus_cmd(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self.is_authorized(update) or not update.message:
            return
        if len(context.args) < 2:
            await update.message.reply_text("Usage: `/jobstatus <id> <status>` (e.g. `/jobstatus 1 interview`)", parse_mode="Markdown")
            return
        try:
            job_id = int(context.args[0].lstrip("#"))
        except ValueError:
            await update.message.reply_text("Job ID must be a number, e.g. `/jobstatus 1 interview`.", parse_mode="Markdown")
            return

        new_status = " ".join(context.args[1:]).strip()
        if not self.db.update_job_status(job_id, new_status):
            await update.message.reply_text(f"❌ Job #{job_id} not found.")
            return
        await update.message.reply_text(f"✅ Updated job #{job_id} status to `{new_status}`.", parse_mode="Markdown")

    async def call_cmd(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self.is_authorized(update) or not update.message:
            return
        if not context.args:
            await update.message.reply_text("Usage: `/call <name>` (e.g. `/call Amma`)", parse_mode="Markdown")
            return
        name = " ".join(context.args).strip()
        res = await self.tools.execute("call_contact", {"name": name})
        if not res.get("ok"):
            await update.message.reply_text(f"❌ {res.get('error', 'Contact lookup failed.')}")
            return
        await update.message.reply_text(res["display"])

    async def msg_cmd(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self.is_authorized(update) or not update.message:
            return
        raw = (update.message.text or "").partition(" ")[2].strip()
        if not raw:
            await update.message.reply_text(
                "Usage: `/msg <name> <text>` or `/msg <name> | <text>`",
                parse_mode="Markdown",
            )
            return

        if "|" in raw:
            name, text = [part.strip() for part in raw.split("|", 1)]
        else:
            parts = raw.split(None, 1)
            if len(parts) < 2:
                await update.message.reply_text(
                    "Please include both contact name and message, e.g. `/msg Amma Reached home`.",
                    parse_mode="Markdown",
                )
                return
            name, text = parts[0].strip(), parts[1].strip()

        if not name or not text:
            await update.message.reply_text("Usage: `/msg <name> <text>`", parse_mode="Markdown")
            return

        res = await self.tools.execute("send_message", {"name": name, "text": text})
        if not res.get("ok"):
            await update.message.reply_text(f"❌ {res.get('error', 'Could not send message.')}")
            return

        if res.get("channel") == "telegram":
            await update.message.reply_text(f"✅ Sent on Telegram to {res['contact']}: {res['message']}")
        else:
            await update.message.reply_text(
                f"💬 WhatsApp link for {res['contact']}:\n{res['whatsapp_link']}",
                disable_web_page_preview=True,
            )

    async def book_cmd(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self.is_authorized(update) or not update.message:
            return
        if not context.args:
            await update.message.reply_text("Usage: `/book <query>` (e.g. `/book Chennai to Bangalore train`)", parse_mode="Markdown")
            return
        query = " ".join(context.args).strip()
        res = await self.tools.execute("booking_links", {"query": query})
        if not res.get("ok"):
            await update.message.reply_text(f"❌ {res.get('error', 'Could not generate links.')}")
            return
        lines = [f"🔗 Search links for \"{res['query']}\" ({res['note']}):"]
        for link in res["links"]:
            lines.append(f"• {link['label']}: {link['url']}")
        await update.message.reply_text("\n".join(lines), disable_web_page_preview=True)

    async def _run_text_pipeline(self, update: Update, text: str) -> None:
        if not update.message or not update.effective_chat:
            return
        try:
            reply_text, warnings = await self.gemini.process_message(
                chat_id=update.effective_chat.id,
                user_text=text,
                tool_registry=self.tools,
            )
        except GeminiRateLimitError as exc:
            await update.message.reply_text(str(exc))
            return
        except Exception:
            logger.exception("Error processing text message with Gemini")
            await update.message.reply_text("⚠️ Sorry, something went wrong while talking to Gemini.")
            return

        await update.message.reply_text(reply_text, disable_web_page_preview=True)
        for w in warnings:
            await update.message.reply_text(w)

    async def text_handler(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self.is_authorized(update) or not update.message or not update.message.text:
            return
        await self._run_text_pipeline(update, update.message.text.strip())

    async def voice_handler(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self.is_authorized(update) or not update.message or not update.message.voice:
            return

        voice = update.message.voice
        if voice.duration > self.settings.max_voice_seconds:
            mins = self.settings.max_voice_seconds // 60
            await update.message.reply_text(
                f"⏱️ That voice note is {voice.duration}s long, which exceeds the {mins}-minute "
                f"({self.settings.max_voice_seconds}s) limit. Please send a shorter voice note."
            )
            return

        if voice.file_size and voice.file_size > 19 * 1024 * 1024:
            await update.message.reply_text("📦 Voice note file is too large (>19 MB). Please send a shorter one.")
            return

        tg_file = await voice.get_file()
        buf = bytearray()
        await tg_file.download_as_bytearray(buf)
        audio_bytes = bytes(buf)

        mode = self.db.get_voice_mode(self.settings.default_mode)
        try:
            transcript, warn = await self.gemini.transcribe_voice(audio_bytes, mode=mode)
        except GeminiRateLimitError as exc:
            await update.message.reply_text(str(exc))
            return
        except Exception:
            logger.exception("Voice transcription failed")
            await update.message.reply_text("⚠️ Could not transcribe that voice note. Please try again.")
            return

        if not transcript:
            await update.message.reply_text("🤷 I couldn't hear any speech in that voice note.")
            if warn:
                await update.message.reply_text(warn)
            return

        await update.message.reply_text(f"🎙️ Transcript ({mode}):\n{transcript}")
        if warn:
            await update.message.reply_text(warn)

        # Treat transcript like a typed message
        await self._run_text_pipeline(update, transcript)

    async def reminder_callback_handler(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self.is_authorized(update) or not update.callback_query:
            return

        query = update.callback_query
        await query.answer()

        data = query.data or ""
        parts = data.split(":")
        if len(parts) != 3 or parts[0] != "rem":
            return

        action = parts[1]
        try:
            reminder_id = int(parts[2])
        except ValueError:
            return

        original_text = query.message.text if query.message else f"Reminder #{reminder_id}"

        if action == "done":
            reminder = self.scheduler.complete_reminder(reminder_id)
            suffix = "✅ Marked done." if reminder else "✅ Completed."
            await query.edit_message_text(f"{original_text}\n\n{suffix}", reply_markup=None)
            return

        if action in ("snz10m", "snz1h", "tmrw"):
            run_dt = self.scheduler.snooze_reminder(reminder_id, action)
            if run_dt is None:
                await query.edit_message_text(f"{original_text}\n\n❌ Reminder no longer exists.", reply_markup=None)
                return
            labels = {
                "snz10m": f"⏰ Snoozed 10m (until {run_dt.strftime('%H:%M')})",
                "snz1h": f"🕐 Snoozed 1h (until {run_dt.strftime('%H:%M')})",
                "tmrw": f"📅 Snoozed until tomorrow ({run_dt.strftime('%Y-%m-%d %H:%M')})",
            }
            await query.edit_message_text(f"{original_text}\n\n{labels[action]}", reply_markup=None)


BOT_COMMANDS: list[BotCommand] = [
    BotCommand("start", "Show help and available commands"),
    BotCommand("mode", "Voice mode: tamil, tanglish, or english"),
    BotCommand("list", "List reminders (optional: job/work/personal)"),
    BotCommand("today", "List today's pending reminders"),
    BotCommand("delete", "Delete a reminder by ID"),
    BotCommand("jobs", "List tracked job applications"),
    BotCommand("jobstatus", "Update a job status (/jobstatus <id> <status>)"),
    BotCommand("call", "Get a contact's tappable phone number"),
    BotCommand("msg", "Message a contact via Telegram or WhatsApp link"),
    BotCommand("book", "Get search-only booking links"),
    BotCommand("usage", "Show today's Gemini API usage"),
    BotCommand("clear", "Clear short-term chat memory"),
]


def register_handlers(app: Application, h: AssistantHandlers) -> None:
    """Attach all command, message, and callback handlers to the Telegram Application."""
    app.add_handler(CommandHandler("start", h.start_cmd))
    app.add_handler(CommandHandler("help", h.start_cmd))
    app.add_handler(CommandHandler("mode", h.mode_cmd))
    app.add_handler(CommandHandler("list", h.list_cmd))
    app.add_handler(CommandHandler("today", h.today_cmd))
    app.add_handler(CommandHandler("delete", h.delete_cmd))
    app.add_handler(CommandHandler("jobs", h.jobs_cmd))
    app.add_handler(CommandHandler("jobstatus", h.jobstatus_cmd))
    app.add_handler(CommandHandler("call", h.call_cmd))
    app.add_handler(CommandHandler("msg", h.msg_cmd))
    app.add_handler(CommandHandler("book", h.book_cmd))
    app.add_handler(CommandHandler("usage", h.usage_cmd))
    app.add_handler(CommandHandler("clear", h.clear_cmd))
    app.add_handler(CallbackQueryHandler(h.reminder_callback_handler, pattern=r"^rem:"))
    app.add_handler(MessageHandler(filters.VOICE, h.voice_handler))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, h.text_handler))
