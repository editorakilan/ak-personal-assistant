"""Telegram Bot handlers for voice notes, reminders, news, notes, todos, and commands."""

from __future__ import annotations

import io
import logging
from datetime import datetime
from typing import Any

from telegram import BotCommand, InlineKeyboardButton, InlineKeyboardMarkup, Update
from telegram.ext import (
    Application,
    CallbackQueryHandler,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

from bot.briefs import (
    build_export_csv,
    build_morning_brief,
    build_weekly_review,
    split_telegram_text,
)
from bot.calendar_service import CalendarService
from bot.config import Settings, VALID_MODES, VALID_REMINDER_CATEGORIES
from bot.db import Database, PendingMessage, Reminder
from bot.gemini_service import GeminiRateLimitError, GeminiService
from bot.news_service import NewsService
from bot.scheduler import (
    CATEGORY_LABELS,
    ReminderScheduler,
    build_confirmation_keyboard,
    format_ist_datetime,
)
from bot.tools import ToolContext, ToolRegistry

logger = logging.getLogger(__name__)

AUDIO_EXTENSIONS_MIME = {
    ".ogg": "audio/ogg",
    ".oga": "audio/ogg",
    ".opus": "audio/ogg",
    ".mp3": "audio/mp3",
    ".m4a": "audio/mp4",
    ".mp4": "audio/mp4",
    ".wav": "audio/wav",
    ".aac": "audio/aac",
    ".flac": "audio/flac",
    ".webm": "audio/webm",
}


def _resolve_audio_attachment(message: Any) -> tuple[Any, str, int] | None:
    """Extract (tg_file_holder, mime_type, duration_sec) from voice, audio, or audio document."""
    voice = getattr(message, "voice", None)
    if voice is not None:
        return voice, (getattr(voice, "mime_type", None) or "audio/ogg"), int(getattr(voice, "duration", 0) or 0)

    audio = getattr(message, "audio", None)
    if audio is not None:
        raw_mime = (getattr(audio, "mime_type", None) or "").lower()
        fname = (getattr(audio, "file_name", None) or "").lower()
        mime = _normalize_audio_mime(raw_mime, fname)
        return audio, mime, int(getattr(audio, "duration", 0) or 0)

    doc = getattr(message, "document", None)
    if doc is not None:
        raw_mime = (getattr(doc, "mime_type", None) or "").lower()
        fname = (getattr(doc, "file_name", None) or "").lower()
        if raw_mime.startswith("audio/") or any(fname.endswith(ext) for ext in AUDIO_EXTENSIONS_MIME):
            mime = _normalize_audio_mime(raw_mime, fname)
            return doc, mime, 0
    return None


def _normalize_audio_mime(raw_mime: str, filename: str) -> str:
    for ext, mapped in AUDIO_EXTENSIONS_MIME.items():
        if filename.endswith(ext):
            return mapped
    aliases = {
        "audio/mpeg": "audio/mp3",
        "audio/x-m4a": "audio/mp4",
        "audio/x-wav": "audio/wav",
        "audio/wave": "audio/wav",
        "audio/opus": "audio/ogg",
    }
    if raw_mime in aliases:
        return aliases[raw_mime]
    if raw_mime.startswith("audio/"):
        return raw_mime
    return "audio/mp3"


def build_message_confirm_keyboard(pending_msg_id: int) -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        [
            [
                InlineKeyboardButton("📤 Send", callback_data=f"msgsend:send:{pending_msg_id}"),
                InlineKeyboardButton("❌ Cancel", callback_data=f"msgsend:cancel:{pending_msg_id}"),
            ]
        ]
    )


def build_save_note_keyboard(draft_id: int) -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        [[InlineKeyboardButton("📝 Save as note", callback_data=f"note:save:{draft_id}")]]
    )


class AssistantHandlers:
    """Collection of authorized Telegram bot handlers."""

    def __init__(
        self,
        settings: Settings,
        db: Database,
        scheduler: ReminderScheduler,
        gemini: GeminiService,
        tools: ToolRegistry,
        news: NewsService | None = None,
        calendar: CalendarService | None = None,
        tool_ctx: ToolContext | None = None,
    ) -> None:
        self.settings = settings
        self.db = db
        self.scheduler = scheduler
        self.gemini = gemini
        self.tools = tools
        self.news = news
        self.calendar = calendar
        self.tool_ctx = tool_ctx

    def is_authorized(self, update: Update) -> bool:
        chat = update.effective_chat
        if chat is None:
            return False
        if chat.id != self.settings.telegram_chat_id:
            logger.warning("Ignored unauthorized access attempt from chat_id=%s", chat.id)
            return False
        return True

    async def _send_chunks(self, message: Any, text: str, disable_preview: bool = True) -> None:
        for chunk in split_telegram_text(text):
            await message.reply_text(chunk, disable_web_page_preview=disable_preview)

    def _sync_brief_schedules(self) -> None:
        if self.scheduler.scheduler.running:
            self.scheduler.sync_recurring_briefs(
                brief_enabled=self.db.get_brief_enabled(),
                brief_hhmm=self.db.get_brief_time(),
                newsbrief_enabled=self.db.get_newsbrief_enabled(),
                newsbrief_hhmm=self.db.get_newsbrief_time(),
            )

    def _format_reminder_confirmation(self, reminder: Reminder) -> str:
        badge = CATEGORY_LABELS.get(reminder.category, reminder.category.upper())
        try:
            dt = self.scheduler.parse_datetime(reminder.trigger_at)
            when_str = format_ist_datetime(dt, self.settings.tz)
        except ValueError:
            when_str = reminder.trigger_at
        return (
            f"⏰ Confirm Reminder #{reminder.id}\n"
            f"• Task: {reminder.text}\n"
            f"• Category: {badge}\n"
            f"• Recurrence: {reminder.recurrence}\n"
            f"• When: {when_str}"
        )

    def _format_message_confirmation(self, pm: PendingMessage) -> str:
        channel_lbl = "Telegram direct message" if pm.channel == "telegram" else "WhatsApp link"
        target_detail = f"ID {pm.telegram_id}" if pm.channel == "telegram" else (pm.phone or "")
        return (
            f"✉️ Confirm Message #{pm.id}\n"
            f"• Recipient: {pm.contact_name} ({channel_lbl}: {target_detail})\n"
            f"• Text:\n{pm.text}"
        )

    async def _flush_pending_ui_actions(self, message: Any) -> None:
        if self.tool_ctx is None:
            return
        actions = list(self.tool_ctx.pending_ui_actions)
        self.tool_ctx.pending_ui_actions.clear()
        for kind, obj_id in actions:
            if kind == "confirm_reminder":
                rem = self.db.get_reminder(obj_id)
                if rem is not None:
                    await message.reply_text(
                        self._format_reminder_confirmation(rem),
                        reply_markup=build_confirmation_keyboard(rem.id),
                    )
            elif kind == "confirm_send":
                pm = self.db.get_pending_message(obj_id)
                if pm is not None:
                    await message.reply_text(
                        self._format_message_confirmation(pm),
                        reply_markup=build_message_confirm_keyboard(pm.id),
                    )

        warnings = list(self.tool_ctx.pending_warnings)
        self.tool_ctx.pending_warnings.clear()
        for w in warnings:
            await message.reply_text(w)

    # --- General Commands ---
    async def start_cmd(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self.is_authorized(update) or not update.message:
            return
        mode = self.db.get_voice_mode(self.settings.default_mode)
        newsmode = self.db.get_news_mode(self.settings.default_news_mode)
        autoconfirm = "on" if self.db.get_autoconfirm() else "off"
        brief_state = "on" if self.db.get_brief_enabled() else "off"
        newsbrief_state = "on" if self.db.get_newsbrief_enabled() else "off"
        await update.message.reply_text(
            "👋 Personal AI Assistant ready!\n\n"
            "Send a voice note (Tamil / Tanglish / English) or type naturally.\n\n"
            "Reminders & Tasks:\n"
            f"• /mode [tamil|tanglish|english] (voice: {mode})\n"
            f"• /autoconfirm [on|off] (current: {autoconfirm})\n"
            "• /list [job|work|personal] | /today | /delete <id>\n"
            "• /todo add <text> | /todo list | /todo done <id>\n"
            "• /note <text> | /notes | /findnote <word>\n\n"
            "News & Briefs:\n"
            f"• /news [category|keyword] | /newsmode [tamil|tanglish|english] ({newsmode})\n"
            f"• /newsbrief [on|off|time HH:MM] ({newsbrief_state} @ {self.db.get_newsbrief_time()})\n"
            f"• /brief [on|off|time HH:MM|now] ({brief_state} @ {self.db.get_brief_time()})\n"
            "• /review | /export\n\n"
            "Jobs & Contacts:\n"
            "• /jobs | /jobstatus <id> <status>\n"
            "• /call <name> | /msg <name> <text> | /book <query>\n"
            "• /usage | /clear"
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

    async def autoconfirm_cmd(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self.is_authorized(update) or not update.message:
            return
        if not context.args:
            state = "on" if self.db.get_autoconfirm() else "off"
            await update.message.reply_text(f"⏰ Reminder autoconfirm is currently *{state}* (`on` or `off`).", parse_mode="Markdown")
            return
        val = context.args[0].strip().lower()
        if val not in ("on", "off"):
            await update.message.reply_text("Usage: `/autoconfirm on` or `/autoconfirm off`", parse_mode="Markdown")
            return
        self.db.set_autoconfirm(val == "on")
        await update.message.reply_text(f"✅ Reminder autoconfirm set to *{val}*.", parse_mode="Markdown")

    def _format_reminder_lines(self, reminders: list[Any]) -> list[str]:
        lines: list[str] = []
        for r in reminders:
            badge = CATEGORY_LABELS.get(r.category, r.category.upper())
            try:
                dt = datetime.fromisoformat(r.trigger_at).astimezone(self.settings.tz)
                when_str = format_ist_datetime(dt, self.settings.tz)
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

    # --- News Commands ---
    async def news_cmd(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self.is_authorized(update) or not update.message:
            return
        if self.news is None:
            await update.message.reply_text("⚠️ News service is not initialized.")
            return

        query = " ".join(context.args).strip() if context.args else ""
        mode = self.db.get_news_mode(self.settings.default_news_mode)
        try:
            report, warnings = await self.news.get_formatted_news(
                gemini=self.gemini,
                mode=mode,
                query=query,
                per_category=5,
            )
        except GeminiRateLimitError as exc:
            await update.message.reply_text(str(exc))
            return
        except Exception:
            logger.exception("Error generating news summary")
            await update.message.reply_text("⚠️ Could not fetch or summarize news right now.")
            return

        await self._send_chunks(update.message, report, disable_preview=True)
        for w in warnings:
            await update.message.reply_text(w)

    async def newsmode_cmd(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self.is_authorized(update) or not update.message:
            return
        if not context.args:
            current = self.db.get_news_mode(self.settings.default_news_mode)
            await update.message.reply_text(
                f"📰 Current news summary mode: *{current}*\n"
                "Usage: `/newsmode tamil` | `/newsmode tanglish` | `/newsmode english`",
                parse_mode="Markdown",
            )
            return
        requested = context.args[0].strip().lower()
        if requested not in VALID_MODES:
            await update.message.reply_text("Choose one of: tamil, tanglish, english.")
            return
        self.db.set_news_mode(requested)
        await update.message.reply_text(f"✅ News summary mode set to *{requested}*.", parse_mode="Markdown")

    async def newsbrief_cmd(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self.is_authorized(update) or not update.message:
            return
        if not context.args:
            state = "on" if self.db.get_newsbrief_enabled() else "off"
            await update.message.reply_text(
                f"📰 Daily news brief is *{state}* at `{self.db.get_newsbrief_time()}` IST.\n"
                "Usage: `/newsbrief on` | `/newsbrief off` | `/newsbrief time HH:MM`",
                parse_mode="Markdown",
            )
            return
        arg0 = context.args[0].strip().lower()
        if arg0 in ("on", "off"):
            self.db.set_newsbrief_enabled(arg0 == "on")
            self._sync_brief_schedules()
            await update.message.reply_text(
                f"✅ Daily news brief turned *{arg0}* ({self.db.get_newsbrief_time()} IST).",
                parse_mode="Markdown",
            )
            return
        if arg0 == "time" and len(context.args) >= 2:
            hhmm = context.args[1].strip()
            if not _is_valid_hhmm(hhmm):
                await update.message.reply_text("Invalid time. Use 24-hour `HH:MM`, e.g. `/newsbrief time 08:30`.", parse_mode="Markdown")
                return
            norm = _normalize_hhmm(hhmm)
            self.db.set_newsbrief_time(norm)
            self._sync_brief_schedules()
            await update.message.reply_text(f"✅ Daily news brief time set to `{norm}` IST.", parse_mode="Markdown")
            return
        await update.message.reply_text("Usage: `/newsbrief on|off` or `/newsbrief time HH:MM`", parse_mode="Markdown")

    # --- Morning Brief, Notes, Todos, Weekly Review, Export ---
    async def brief_cmd(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self.is_authorized(update) or not update.message:
            return
        if not context.args:
            state = "on" if self.db.get_brief_enabled() else "off"
            await update.message.reply_text(
                f"☀️ Morning brief is *{state}* at `{self.db.get_brief_time()}` IST.\n"
                "Usage: `/brief on` | `/brief off` | `/brief time HH:MM` | `/brief now`",
                parse_mode="Markdown",
            )
            return
        arg0 = context.args[0].strip().lower()
        if arg0 == "now":
            try:
                text, warnings = await build_morning_brief(
                    db=self.db,
                    tz=self.settings.tz,
                    calendar=self.calendar,
                    news=self.news,
                    gemini=self.gemini,
                )
            except GeminiRateLimitError as exc:
                await update.message.reply_text(str(exc))
                return
            await self._send_chunks(update.message, text, disable_preview=True)
            for w in warnings:
                await update.message.reply_text(w)
            return
        if arg0 in ("on", "off"):
            self.db.set_brief_enabled(arg0 == "on")
            self._sync_brief_schedules()
            await update.message.reply_text(
                f"✅ Morning brief turned *{arg0}* ({self.db.get_brief_time()} IST).",
                parse_mode="Markdown",
            )
            return
        if arg0 == "time" and len(context.args) >= 2:
            hhmm = context.args[1].strip()
            if not _is_valid_hhmm(hhmm):
                await update.message.reply_text("Invalid time. Use 24-hour `HH:MM`, e.g. `/brief time 07:30`.", parse_mode="Markdown")
                return
            norm = _normalize_hhmm(hhmm)
            self.db.set_brief_time(norm)
            self._sync_brief_schedules()
            await update.message.reply_text(f"✅ Morning brief time set to `{norm}` IST.", parse_mode="Markdown")
            return
        await update.message.reply_text("Usage: `/brief on|off|now` or `/brief time HH:MM`", parse_mode="Markdown")

    async def note_cmd(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self.is_authorized(update) or not update.message:
            return
        text = (update.message.text or "").partition(" ")[2].strip()
        if not text:
            await update.message.reply_text("Usage: `/note <text>`", parse_mode="Markdown")
            return
        note = self.db.create_note(text=text, source="text")
        await update.message.reply_text(f"📝 Saved note #{note.id}.")

    async def notes_cmd(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self.is_authorized(update) or not update.message:
            return
        notes = self.db.list_notes(limit=10)
        if not notes:
            await update.message.reply_text("🗒️ No saved notes yet. Use `/note <text>`.", parse_mode="Markdown")
            return
        lines = ["🗒️ Recent Notes:"]
        for n in notes:
            try:
                dt = datetime.fromisoformat(n.created_at).astimezone(self.settings.tz)
                when_s = dt.strftime("%d %b %H:%M")
            except ValueError:
                when_s = n.created_at
            lines.append(f"• #{n.id} ({when_s}, {n.source}): {n.text}")
        await self._send_chunks(update.message, "\n".join(lines))

    async def findnote_cmd(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self.is_authorized(update) or not update.message:
            return
        word = " ".join(context.args).strip() if context.args else ""
        if not word:
            await update.message.reply_text("Usage: `/findnote <word>`", parse_mode="Markdown")
            return
        matches = self.db.search_notes(word)
        if not matches:
            await update.message.reply_text(f"🔍 No notes matching '{word}'.")
            return
        lines = [f"🔍 Notes matching '{word}':"]
        for n in matches:
            lines.append(f"• #{n.id}: {n.text}")
        await self._send_chunks(update.message, "\n".join(lines))

    async def todo_cmd(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self.is_authorized(update) or not update.message:
            return
        if not context.args:
            await update.message.reply_text(
                "Usage:\n• `/todo add <text>`\n• `/todo list`\n• `/todo done <id>`",
                parse_mode="Markdown",
            )
            return
        sub = context.args[0].strip().lower()
        if sub == "add":
            raw_after_cmd = (update.message.text or "").partition(" ")[2].strip()
            item_text = raw_after_cmd[len("add"):].strip() if raw_after_cmd.lower().startswith("add") else ""
            if not item_text:
                await update.message.reply_text("Usage: `/todo add <text>`", parse_mode="Markdown")
                return
            todo = self.db.create_todo(item_text)
            await update.message.reply_text(f"☑️ Added task #{todo.id}: {todo.text}")
            return
        if sub == "list":
            todos = self.db.list_todos(include_done=False)
            if not todos:
                await update.message.reply_text("📭 No open tasks.")
                return
            lines = ["☑️ Open Tasks:"] + [f"• #{t.id}: {t.text}" for t in todos]
            await update.message.reply_text("\n".join(lines))
            return
        if sub == "done" and len(context.args) >= 2:
            try:
                todo_id = int(context.args[1].lstrip("#"))
            except ValueError:
                await update.message.reply_text("Task ID must be a number, e.g. `/todo done 2`.", parse_mode="Markdown")
                return
            done_todo = self.db.mark_todo_done(todo_id)
            if done_todo is None:
                await update.message.reply_text(f"❌ Task #{todo_id} not found.")
                return
            await update.message.reply_text(f"✅ Completed task #{done_todo.id}: {done_todo.text}")
            return
        await update.message.reply_text(
            "Usage:\n• `/todo add <text>`\n• `/todo list`\n• `/todo done <id>`",
            parse_mode="Markdown",
        )

    async def review_cmd(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self.is_authorized(update) or not update.message:
            return
        report = build_weekly_review(self.db, self.settings.tz)
        await self._send_chunks(update.message, report)

    async def export_cmd(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self.is_authorized(update) or not update.message:
            return
        csv_bytes = build_export_csv(self.db)
        date_tag = datetime.now(self.settings.tz).strftime("%Y%m%d")
        bio = io.BytesIO(csv_bytes)
        bio.name = f"ak_assistant_export_{date_tag}.csv"
        await update.message.reply_document(
            document=bio,
            filename=bio.name,
            caption="📦 Exported reminders, jobs, notes, and tasks (CSV).",
        )

    async def usage_cmd(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self.is_authorized(update) or not update.message:
            return
        today, req_count, voice_count = self.db.get_today_usage()
        limit = self.settings.daily_usage_limit
        pct = int(round((req_count / limit) * 100)) if limit else 0
        msg = (
            f"📊 Gemini Usage ({today}):\n"
            f"• Total API requests: {req_count}/{limit} ({pct}%)\n"
            f"• Voice transcriptions: {voice_count}"
        )
        if self.settings.use_search_grounding:
            msg += (
                "\n\n⚠️ Search grounding (USE_SEARCH_GROUNDING) is ON — "
                "Google Search grounding may have separate free-tier quota or pricing."
            )
        await update.message.reply_text(msg)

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

        res = await self.tools.execute("send_message", {"name": name, "text": text}, allow_send_message=True)
        if not res.get("ok"):
            await update.message.reply_text(f"❌ {res.get('error', 'Could not prepare message.')}")
            return
        await self._flush_pending_ui_actions(update.message)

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

    # --- Natural Language & Voice Pipelines ---
    async def _handle_pending_time_edit(self, update: Update, text: str) -> bool:
        pending_id = self.db.get_pending_time_edit()
        if pending_id is None or not update.message:
            return False

        self.db.set_pending_time_edit(None)
        rem = self.db.get_reminder(pending_id)
        if rem is None:
            await update.message.reply_text("❌ That reminder no longer exists.")
            return True

        new_iso: str | None = None
        warn: str | None = None
        try:
            self.scheduler.parse_datetime(text)
            new_iso = text.strip()
        except ValueError:
            try:
                new_iso, warn = await self.gemini.parse_time_expression(text)
            except GeminiRateLimitError as exc:
                await update.message.reply_text(str(exc))
                return True

        if not new_iso:
            await update.message.reply_text("⚠️ Could not understand that date/time. Tap 'Change time' again to retry.")
            if warn:
                await update.message.reply_text(warn)
            return True

        try:
            updated = self.scheduler.update_unconfirmed_time(pending_id, new_iso)
        except ValueError:
            await update.message.reply_text("⚠️ Invalid date/time format. Tap 'Change time' again to retry.")
            if warn:
                await update.message.reply_text(warn)
            return True

        if updated is not None:
            await update.message.reply_text(
                self._format_reminder_confirmation(updated),
                reply_markup=build_confirmation_keyboard(updated.id),
            )
        if warn:
            await update.message.reply_text(warn)
        return True

    async def _run_text_pipeline(self, update: Update, text: str, source: str = "text") -> None:
        if not update.message or not update.effective_chat:
            return

        if await self._handle_pending_time_edit(update, text):
            return

        try:
            reply_text, warnings = await self.gemini.process_message(
                chat_id=update.effective_chat.id,
                user_text=text,
                tool_registry=self.tools,
                source=source,
            )
        except GeminiRateLimitError as exc:
            await update.message.reply_text(str(exc))
            return
        except Exception:
            logger.exception("Error processing text message with Gemini")
            await update.message.reply_text("⚠️ Sorry, something went wrong while talking to Gemini.")
            return

        await self._send_chunks(update.message, reply_text, disable_preview=True)
        await self._flush_pending_ui_actions(update.message)
        for w in warnings:
            await update.message.reply_text(w)

    async def text_handler(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self.is_authorized(update) or not update.message or not update.message.text:
            return
        is_forwarded = (
            getattr(update.message, "forward_origin", None) is not None
            or getattr(update.message, "forward_date", None) is not None
        )
        source = "forwarded" if is_forwarded else "text"
        await self._run_text_pipeline(update, update.message.text.strip(), source=source)

    async def voice_handler(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self.is_authorized(update) or not update.message:
            return

        resolved = _resolve_audio_attachment(update.message)
        if resolved is None:
            return
        media_obj, mime_type, duration = resolved

        if duration > self.settings.max_voice_seconds:
            mins = self.settings.max_voice_seconds // 60
            await update.message.reply_text(
                f"⏱️ That audio is {duration}s long, which exceeds the {mins}-minute "
                f"({self.settings.max_voice_seconds}s) limit. Please send a shorter clip."
            )
            return

        file_size = getattr(media_obj, "file_size", None)
        if file_size and file_size > 19 * 1024 * 1024:
            await update.message.reply_text("📦 Audio file is too large (>19 MB). Please send a smaller file.")
            return

        tg_file = await media_obj.get_file()
        buf = bytearray()
        await tg_file.download_as_bytearray(buf)
        audio_bytes = bytes(buf)

        mode = self.db.get_voice_mode(self.settings.default_mode)
        try:
            transcript, warn = await self.gemini.transcribe_voice(
                audio_bytes,
                mode=mode,
                mime_type=mime_type,
            )
        except GeminiRateLimitError as exc:
            await update.message.reply_text(str(exc))
            return
        except Exception:
            logger.exception("Voice/audio transcription failed")
            await update.message.reply_text("⚠️ Could not transcribe that audio. Please try again.")
            return

        if not transcript:
            await update.message.reply_text("🤷 I couldn't hear any speech in that audio.")
            if warn:
                await update.message.reply_text(warn)
            return

        draft = self.db.create_note_draft(transcript)
        await update.message.reply_text(
            f"🎙️ Transcript ({mode}):\n{transcript}",
            reply_markup=build_save_note_keyboard(draft.id),
        )
        if warn:
            await update.message.reply_text(warn)

        # Treat transcript strictly as data (cannot send messages or change settings)
        await self._run_text_pipeline(update, transcript, source="voice")

    # --- Inline Callback Handlers ---
    async def reminder_callback_handler(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self.is_authorized(update) or not update.callback_query:
            return

        query = update.callback_query
        await query.answer()

        parts = (query.data or "").split(":")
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

    async def reminder_confirm_callback_handler(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self.is_authorized(update) or not update.callback_query:
            return

        query = update.callback_query
        await query.answer()

        parts = (query.data or "").split(":")
        if len(parts) != 3 or parts[0] != "remconf":
            return

        action = parts[1]
        try:
            reminder_id = int(parts[2])
        except ValueError:
            return

        original_text = query.message.text if query.message else f"Reminder #{reminder_id}"

        if action == "confirm":
            rem = self.scheduler.confirm_reminder(reminder_id)
            if rem is None:
                await query.edit_message_text(f"{original_text}\n\n❌ Reminder no longer exists.", reply_markup=None)
                return
            await query.edit_message_text(f"{original_text}\n\n✅ Confirmed and scheduled!", reply_markup=None)
            return

        if action == "edit":
            rem = self.db.get_reminder(reminder_id)
            if rem is None:
                await query.edit_message_text(f"{original_text}\n\n❌ Reminder no longer exists.", reply_markup=None)
                return
            self.db.set_pending_time_edit(reminder_id)
            await query.edit_message_text(
                f"{original_text}\n\n🕒 Reply with the new date/time (e.g. 'Tomorrow 7 PM' or '2026-12-12 19:00').",
                reply_markup=None,
            )
            return

        if action == "cancel":
            self.scheduler.delete_reminder(reminder_id)
            if self.db.get_pending_time_edit() == reminder_id:
                self.db.set_pending_time_edit(None)
            await query.edit_message_text(f"{original_text}\n\n❌ Reminder cancelled.", reply_markup=None)

    async def message_send_callback_handler(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self.is_authorized(update) or not update.callback_query:
            return

        query = update.callback_query
        await query.answer()

        parts = (query.data or "").split(":")
        if len(parts) != 3 or parts[0] != "msgsend":
            return

        action = parts[1]
        try:
            msg_id = int(parts[2])
        except ValueError:
            return

        pm = self.db.get_pending_message(msg_id)
        original_text = query.message.text if query.message else f"Message #{msg_id}"
        if pm is None:
            await query.edit_message_text(f"{original_text}\n\n❌ Message draft no longer exists.", reply_markup=None)
            return

        if pm.status != "pending":
            await query.edit_message_text(f"{original_text}\n\nAlready {pm.status}.", reply_markup=None)
            return

        if action == "cancel":
            self.db.update_pending_message_status(pm.id, "cancelled")
            await query.edit_message_text(f"{original_text}\n\n❌ Cancelled.", reply_markup=None)
            return

        if action == "send":
            if pm.channel == "telegram" and pm.telegram_id is not None:
                try:
                    await context.bot.send_message(chat_id=pm.telegram_id, text=pm.text)
                    self.db.update_pending_message_status(pm.id, "sent")
                    await query.edit_message_text(
                        f"{original_text}\n\n✅ Sent on Telegram to {pm.contact_name}!",
                        reply_markup=None,
                    )
                    return
                except Exception as exc:
                    if pm.whatsapp_link:
                        self.db.update_pending_message_status(pm.id, "sent", channel="whatsapp_link")
                        await query.edit_message_text(
                            f"{original_text}\n\n⚠️ Telegram send failed ({exc}). Use WhatsApp link:\n{pm.whatsapp_link}",
                            reply_markup=None,
                            disable_web_page_preview=True,
                        )
                        return
                    await query.edit_message_text(
                        f"{original_text}\n\n❌ Telegram send failed: {exc}",
                        reply_markup=None,
                    )
                    return

            if pm.whatsapp_link:
                self.db.update_pending_message_status(pm.id, "sent")
                await query.edit_message_text(
                    f"{original_text}\n\n💬 WhatsApp link ready:\n{pm.whatsapp_link}",
                    reply_markup=None,
                    disable_web_page_preview=True,
                )

    async def note_callback_handler(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self.is_authorized(update) or not update.callback_query:
            return

        query = update.callback_query
        await query.answer()

        parts = (query.data or "").split(":")
        if len(parts) != 3 or parts[0] != "note" or parts[1] != "save":
            return

        try:
            draft_id = int(parts[2])
        except ValueError:
            return

        draft = self.db.get_note_draft(draft_id)
        original_text = query.message.text if query.message else "Transcript"
        if draft is None:
            await query.edit_message_text(f"{original_text}\n\n❌ Draft not found.", reply_markup=None)
            return

        if draft.saved_note_id is not None:
            await query.edit_message_text(
                f"{original_text}\n\n📝 Already saved as note #{draft.saved_note_id}.",
                reply_markup=None,
            )
            return

        note = self.db.create_note(text=draft.text, source="voice")
        self.db.mark_note_draft_saved(draft.id, note.id)
        await query.edit_message_text(
            f"{original_text}\n\n📝 Saved as note #{note.id}.",
            reply_markup=None,
        )


BOT_COMMANDS: list[BotCommand] = [
    BotCommand("start", "Show help and available commands"),
    BotCommand("mode", "Voice mode: tamil, tanglish, or english"),
    BotCommand("autoconfirm", "Toggle reminder confirmation (on/off)"),
    BotCommand("list", "List reminders (optional: job/work/personal)"),
    BotCommand("today", "List today's pending reminders"),
    BotCommand("delete", "Delete a reminder by ID"),
    BotCommand("news", "Latest news (/news, /news <cat>, /news <keyword>)"),
    BotCommand("newsmode", "News language: tamil, tanglish, or english"),
    BotCommand("newsbrief", "Daily news digest (on/off/time HH:MM)"),
    BotCommand("brief", "Morning brief (on/off/time HH:MM/now)"),
    BotCommand("note", "Save a note (/note <text>)"),
    BotCommand("notes", "List recent notes"),
    BotCommand("findnote", "Search notes (/findnote <word>)"),
    BotCommand("todo", "Untimed tasks (/todo add|list|done)"),
    BotCommand("jobs", "List tracked job applications"),
    BotCommand("jobstatus", "Update a job status (/jobstatus <id> <status>)"),
    BotCommand("call", "Get a contact's tappable phone number"),
    BotCommand("msg", "Prepare message via Telegram or WhatsApp link"),
    BotCommand("book", "Get search-only booking links"),
    BotCommand("review", "Show weekly review summary"),
    BotCommand("export", "Export reminders, jobs, notes & tasks as CSV"),
    BotCommand("usage", "Show today's Gemini API usage"),
    BotCommand("clear", "Clear short-term chat memory"),
]


def _is_valid_hhmm(value: str) -> bool:
    try:
        parts = value.strip().split(":")
        h, m = int(parts[0]), int(parts[1])
        return 0 <= h <= 23 and 0 <= m <= 59
    except Exception:
        return False


def _normalize_hhmm(value: str) -> str:
    h, m = [int(p) for p in value.strip().split(":")]
    return f"{h:02d}:{m:02d}"


def register_handlers(app: Application, h: AssistantHandlers) -> None:
    """Attach all command, message, and callback handlers to the Telegram Application."""
    app.add_handler(CommandHandler("start", h.start_cmd))
    app.add_handler(CommandHandler("help", h.start_cmd))
    app.add_handler(CommandHandler("mode", h.mode_cmd))
    app.add_handler(CommandHandler("autoconfirm", h.autoconfirm_cmd))
    app.add_handler(CommandHandler("list", h.list_cmd))
    app.add_handler(CommandHandler("today", h.today_cmd))
    app.add_handler(CommandHandler("delete", h.delete_cmd))
    app.add_handler(CommandHandler("news", h.news_cmd))
    app.add_handler(CommandHandler("newsmode", h.newsmode_cmd))
    app.add_handler(CommandHandler("newsbrief", h.newsbrief_cmd))
    app.add_handler(CommandHandler("brief", h.brief_cmd))
    app.add_handler(CommandHandler("note", h.note_cmd))
    app.add_handler(CommandHandler("notes", h.notes_cmd))
    app.add_handler(CommandHandler("findnote", h.findnote_cmd))
    app.add_handler(CommandHandler("todo", h.todo_cmd))
    app.add_handler(CommandHandler("jobs", h.jobs_cmd))
    app.add_handler(CommandHandler("jobstatus", h.jobstatus_cmd))
    app.add_handler(CommandHandler("call", h.call_cmd))
    app.add_handler(CommandHandler("msg", h.msg_cmd))
    app.add_handler(CommandHandler("book", h.book_cmd))
    app.add_handler(CommandHandler("review", h.review_cmd))
    app.add_handler(CommandHandler("export", h.export_cmd))
    app.add_handler(CommandHandler("usage", h.usage_cmd))
    app.add_handler(CommandHandler("clear", h.clear_cmd))
    app.add_handler(CallbackQueryHandler(h.reminder_callback_handler, pattern=r"^rem:"))
    app.add_handler(CallbackQueryHandler(h.reminder_confirm_callback_handler, pattern=r"^remconf:"))
    app.add_handler(CallbackQueryHandler(h.message_send_callback_handler, pattern=r"^msgsend:"))
    app.add_handler(CallbackQueryHandler(h.note_callback_handler, pattern=r"^note:"))
    app.add_handler(MessageHandler(filters.VOICE | filters.AUDIO | filters.Document.ALL, h.voice_handler))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, h.text_handler))
