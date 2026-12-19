"""Telegram Bot handlers for voice notes, reminders, news, notes, todos, and commands."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import io
import logging
from datetime import datetime
from typing import Any, AsyncIterator

from telegram import BotCommand, InlineKeyboardButton, InlineKeyboardMarkup, Update
from telegram.constants import ChatAction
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
from bot.contacts import build_telegram_share_link
from bot.db import Database, PendingEmail, PendingMessage, Reminder
from bot.email_service import EmailService, is_valid_email
from bot.gemini_service import GeminiRateLimitError, GeminiService
from bot.news_service import NewsService
from bot.video_service import (
    DownloadedVideo,
    VideoDownloader,
    VideoDownloadError,
    extract_standalone_video_url,
)
from bot.scheduler import (
    CATEGORY_LABELS,
    ReminderScheduler,
    build_confirmation_keyboard,
    format_ist_datetime,
)
from bot.tools import ToolContext, ToolRegistry
from bot.web_tools import format_cricket_report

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


IMAGE_EXTENSIONS_MIME = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".webp": "image/webp",
    ".gif": "image/gif",
    ".bmp": "image/bmp",
    ".heic": "image/heic",
    ".heif": "image/heif",
}


def _resolve_image_attachment(message: Any) -> tuple[Any, str] | None:
    """Extract (tg_file_holder, mime_type) from a Telegram photo or image document."""
    photos = getattr(message, "photo", None)
    if photos:
        return photos[-1], "image/jpeg"

    doc = getattr(message, "document", None)
    if doc is not None:
        raw_mime = (getattr(doc, "mime_type", None) or "").lower()
        fname = (getattr(doc, "file_name", None) or "").lower()
        if raw_mime.startswith("image/"):
            return doc, raw_mime
        for ext, mapped in IMAGE_EXTENSIONS_MIME.items():
            if fname.endswith(ext):
                return doc, mapped
    return None


def build_message_confirm_keyboard(pending_msg_id: int) -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        [
            [
                InlineKeyboardButton("📤 Send", callback_data=f"msgsend:send:{pending_msg_id}"),
                InlineKeyboardButton("❌ Cancel", callback_data=f"msgsend:cancel:{pending_msg_id}"),
            ]
        ]
    )


def build_email_confirm_keyboard(pending_email_id: int) -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        [
            [
                InlineKeyboardButton("📤 Send Email", callback_data=f"emailsend:send:{pending_email_id}"),
                InlineKeyboardButton("❌ Cancel", callback_data=f"emailsend:cancel:{pending_email_id}"),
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
        email: EmailService | None = None,
        tool_ctx: ToolContext | None = None,
        video_downloader: VideoDownloader | None = None,
    ) -> None:
        self.settings = settings
        self.db = db
        self.scheduler = scheduler
        self.gemini = gemini
        self.tools = tools
        self.news = news
        self.calendar = calendar
        self.email = email
        self.tool_ctx = tool_ctx
        self.video_downloader = video_downloader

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

    @asynccontextmanager
    async def _typing_indicator(self, update: Update, context: Any) -> AsyncIterator[None]:
        """Keep Telegram's 'typing...' indicator active while Gemini works."""
        bot = getattr(context, "bot", None)
        chat = getattr(update, "effective_chat", None)
        if bot is None or chat is None or not hasattr(bot, "send_chat_action"):
            yield
            return

        stop_event = asyncio.Event()

        async def _pulse() -> None:
            while not stop_event.is_set():
                try:
                    await bot.send_chat_action(chat_id=chat.id, action=ChatAction.TYPING)
                except Exception:
                    return
                try:
                    await asyncio.wait_for(stop_event.wait(), timeout=4.0)
                except asyncio.TimeoutError:
                    continue

        task = asyncio.create_task(_pulse())
        try:
            yield
        finally:
            stop_event.set()
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
            except Exception:
                pass

    def _format_message_confirmation(self, pm: PendingMessage) -> str:
        if pm.channel == "telegram":
            channel_lbl = f"Telegram direct message: ID {pm.telegram_id}"
        elif pm.channel == "telegram_link":
            channel_lbl = f"Telegram link: {pm.contact_name}"
        elif pm.channel == "share_links":
            channel_lbl = "Universal Share (WhatsApp & Telegram — pick anyone)"
        else:
            channel_lbl = f"WhatsApp link: {pm.phone or ''}"
        return (
            f"✉️ Confirm Message #{pm.id}\n"
            f"• Recipient: {pm.contact_name} ({channel_lbl})\n"
            f"• Text:\n{pm.text}"
        )

    def _format_email_confirmation(self, pe: PendingEmail) -> str:
        return (
            f"📧 Confirm Email #{pe.id}\n"
            f"• To: {pe.to_email}\n"
            f"• Subject: {pe.subject}\n"
            f"• Body:\n{pe.body}"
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
            elif kind == "confirm_email":
                pe = self.db.get_pending_email(obj_id)
                if pe is not None:
                    await message.reply_text(
                        self._format_email_confirmation(pe),
                        reply_markup=build_email_confirm_keyboard(pe.id),
                    )
            elif kind == "send_image" and 0 <= obj_id < len(self.tool_ctx.pending_images):
                img_bytes, mime_type, prompt_txt = self.tool_ctx.pending_images[obj_id]
                ext = "png" if "png" in mime_type else ("webp" if "webp" in mime_type else "jpg")
                bio = io.BytesIO(img_bytes)
                bio.name = f"generated_{obj_id + 1}.{ext}"
                await message.reply_photo(photo=bio, caption=f"🎨 {prompt_txt[:950]}")

        self.tool_ctx.pending_images.clear()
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
            "Chat naturally (like ChatGPT), share photos/images to explain, or send voice notes (Tamil / Tanglish / English).\n\n"
            "Reminders & Tasks:\n"
            f"• /mode [tamil|tanglish|english] (voice: {mode})\n"
            f"• /autoconfirm [on|off] (current: {autoconfirm})\n"
            "• /list [job|work|personal] | /today | /delete <id>\n"
            "• /todo add <text> | /todo list | /todo done <id>\n"
            "• /note <text> | /notes | /findnote <word>\n\n"
            "ChatGPT, Vision, Image Creation & Live Info:\n"
            "• Ask anything, send a photo/PDF/code file, or ask for weather/web lookup\n"
            "• /imagine <idea> | /cricket [team] | /recipe <dish or ingredients>\n"
            "• /dl <video link> (or just paste a YouTube/X/IG/FB link, up to 49 MB)\n\n"
            "Google Calendar, Email & Messaging:\n"
            "• /calendar [today|week|status|add <YYYY-MM-DD HH:MM> | <title>]\n"
            "• /email [to@example.com | subject | body]\n"
            "• /msg <name|phone|@user> <text> | /call <name> | /addcontact <name> <phone/email>\n"
            "• /book <query>\n\n"
            "News, Briefs & Jobs:\n"
            f"• /news [category|keyword] | /newsmode [tamil|tanglish|english] ({newsmode})\n"
            f"• /newsbrief [on|off|time HH:MM] ({newsbrief_state} @ {self.db.get_newsbrief_time()})\n"
            f"• /brief [on|off|time HH:MM|now] ({brief_state} @ {self.db.get_brief_time()})\n"
            "• /jobs | /jobstatus <id> <status> | /review | /export\n"
            "• /usage | /new (or /clear)"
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
            async with self._typing_indicator(update, context):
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
                async with self._typing_indicator(update, context):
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
        self.db.set_pending_email_flow(None)
        self.db.set_pending_time_edit(None)
        await update.message.reply_text("🧹 Started a fresh chat (short-term memory cleared).")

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
                "Usage: `/msg <name|phone|@username> <text>` or `/msg <recipient> | <text>`",
                parse_mode="Markdown",
            )
            return

        if "|" in raw:
            name, text = [part.strip() for part in raw.split("|", 1)]
        else:
            parts = raw.split(None, 1)
            if len(parts) < 2:
                await update.message.reply_text(
                    "Please include both recipient and message, e.g. `/msg +919876543210 Reached home` or `/msg Amma Hi`.",
                    parse_mode="Markdown",
                )
                return
            name, text = parts[0].strip(), parts[1].strip()

        if not name or not text:
            await update.message.reply_text("Usage: `/msg <name|phone|@username> <text>`", parse_mode="Markdown")
            return

        res = await self.tools.execute("send_message", {"name": name, "text": text}, allow_send_message=True)
        if not res.get("ok"):
            await update.message.reply_text(f"❌ {res.get('error', 'Could not prepare message.')}")
            return
        await self._flush_pending_ui_actions(update.message)

    async def addcontact_cmd(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self.is_authorized(update) or not update.message:
            return
        raw = (update.message.text or "").partition(" ")[2].strip()
        if not raw:
            await update.message.reply_text(
                "Usage:\n"
                "• `/addcontact <name> | <phone_or_email>`\n"
                "• `/addcontact <name> | <phone> | <email> | <telegram_id>`",
                parse_mode="Markdown",
            )
            return

        if "|" in raw:
            parts = [p.strip() for p in raw.split("|")]
            name = parts[0] if len(parts) >= 1 else ""
            phone = ""
            email = ""
            tg_id: int | None = None
            for part in parts[1:]:
                if not part:
                    continue
                if is_valid_email(part):
                    email = part
                elif part.lstrip("-").isdigit() and not part.startswith("+") and len(part) <= 12 and not phone:
                    tg_id = int(part)
                elif not phone:
                    phone = part
        else:
            tokens = raw.split(None, 1)
            if len(tokens) < 2:
                await update.message.reply_text("Provide name and phone/email, e.g. `/addcontact Priya +919876543210`", parse_mode="Markdown")
                return
            name, val = tokens[0].strip(), tokens[1].strip()
            phone = "" if is_valid_email(val) else val
            email = val if is_valid_email(val) else ""
            tg_id = None

        if not name:
            await update.message.reply_text("Contact name is required.")
            return
        res = await self.tools.execute(
            "add_contact",
            {"name": name, "phone": phone, "telegram_id": tg_id, "email": email},
        )
        if not res.get("ok"):
            await update.message.reply_text(f"❌ {res.get('error', 'Could not save contact.')}")
            return
        details = [x for x in (res.get("phone"), res.get("email"), f"TG:{res['telegram_id']}" if res.get("telegram_id") else None) if x]
        await update.message.reply_text(f"✅ Saved contact *{res['name']}*" + (f" ({', '.join(details)})" if details else ""), parse_mode="Markdown")

    async def calendar_cmd(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self.is_authorized(update) or not update.message:
            return
        if self.calendar is None:
            await update.message.reply_text("⚠️ Google Calendar service is not initialized.")
            return

        args = list(context.args or [])
        sub = args[0].strip().lower() if args else "today"

        if sub == "status":
            st = self.calendar.get_status()
            if st["connected"]:
                await update.message.reply_text("✅ Google Calendar is connected and ready!")
            else:
                await update.message.reply_text(
                    f"⚠️ Google Calendar is not connected: {st['reason']}\n\n"
                    "Quick setup:\n"
                    "1. Enable Google Calendar API in Google Cloud Console & download Desktop OAuth JSON as `credentials.json`.\n"
                    "2. Run `.\\.venv\\Scripts\\python.exe -m bot.calendar_service` once to sign in and generate `token.json`."
                )
            return

        if sub == "add":
            raw_add = (update.message.text or "").partition(" ")[2].strip()
            payload = raw_add[len("add"):].strip() if raw_add.lower().startswith("add") else ""
            if not payload:
                await update.message.reply_text(
                    "Usage:\n"
                    "• `/calendar add 2026-12-13 15:00 | Team Sync`\n"
                    "• Or just type naturally: `Add Dentist appointment tomorrow at 5 PM to Google Calendar`",
                    parse_mode="Markdown",
                )
                return
            if "|" in payload:
                dt_part, title_part = [p.strip() for p in payload.split("|", 1)]
                iso_val: str | None = None
                for fmt in ("%Y-%m-%d %H:%M", "%Y-%m-%dT%H:%M", "%d-%m-%Y %H:%M"):
                    try:
                        parsed = datetime.strptime(dt_part, fmt).replace(tzinfo=self.settings.tz)
                        iso_val = parsed.isoformat()
                        break
                    except ValueError:
                        continue
                if iso_val and title_part:
                    res = await self.calendar.add_calendar_event(summary=title_part, start_datetime_iso=iso_val)
                    if res.get("ok"):
                        await update.message.reply_text(
                            f"📆 Added to Google Calendar: {res.get('summary')}\n🕒 {res.get('start')}\n🔗 {res.get('html_link') or ''}",
                            disable_web_page_preview=True,
                        )
                    else:
                        await update.message.reply_text(f"❌ {res.get('error', 'Failed to add calendar event.')}")
                    return
            await self._run_text_pipeline(update, f"Add Google Calendar event: {payload}", source="text", context=context)
            return

        days = 7 if sub in ("week", "upcoming", "7") else 1
        res = await self.calendar.list_events(days=days)
        if not res.get("ok"):
            await update.message.reply_text(
                f"⚠️ {res.get('error', 'Google Calendar not connected.')}\n"
                "Run `/calendar status` for setup instructions.",
                parse_mode="Markdown",
            )
            return

        events = res.get("events") or []
        heading = "📆 Upcoming Google Calendar Events (7 days):" if days > 1 else "📆 Today's Google Calendar Events:"
        if not events:
            await update.message.reply_text(f"{heading}\n• No events scheduled.")
            return

        lines = [heading]
        for ev in events:
            start_raw = ev.get("start", "")
            try:
                edt = datetime.fromisoformat(start_raw.replace("Z", "+00:00")).astimezone(self.settings.tz)
                when_lbl = format_ist_datetime(edt, self.settings.tz)
            except ValueError:
                when_lbl = start_raw or "All day"
            loc = f" @ {ev['location']}" if ev.get("location") else ""
            lines.append(f"• {when_lbl} — {ev.get('summary', '(No title)')}{loc}")
        await self._send_chunks(update.message, "\n".join(lines), disable_preview=True)

    async def email_cmd(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self.is_authorized(update) or not update.message:
            return
        raw = (update.message.text or "").partition(" ")[2].strip()

        if raw.lower() == "cancel":
            self.db.set_pending_email_flow(None)
            await update.message.reply_text("❌ Email draft cancelled.")
            return

        if self.email is not None and not self.email.is_configured:
            await update.message.reply_text(
                "⚠️ Email (SMTP) is not configured yet.\n"
                "Add `SMTP_USER=your_email@gmail.com` and `SMTP_PASSWORD=your_16_char_app_password` to `.env` and restart the bot.",
                parse_mode="Markdown",
            )
            return

        if not raw:
            self.db.set_pending_email_flow({"step": "to"})
            await update.message.reply_text(
                "📧 Let's send an email!\n"
                "Enter the receiver's email address (e.g. `friend@gmail.com`) or `/email cancel` to abort:",
                parse_mode="Markdown",
            )
            return

        if "|" in raw:
            parts = [p.strip() for p in raw.split("|", 2)]
            if len(parts) == 3 and all(parts):
                res = await self.tools.execute(
                    "send_email",
                    {"to_email": parts[0], "subject": parts[1], "body": parts[2]},
                    allow_send_message=True,
                )
                if not res.get("ok"):
                    await update.message.reply_text(f"❌ {res.get('error', 'Could not prepare email.')}")
                    return
                await self._flush_pending_ui_actions(update.message)
                return

        # Single receiver email entered: /email friend@gmail.com
        candidate = raw.split()[0].strip()
        if is_valid_email(candidate):
            self.db.set_pending_email_flow({"step": "subject", "to_email": candidate})
            await update.message.reply_text(
                f"📧 To: `{candidate}`\nNow enter the email subject (or send `cancel`):",
                parse_mode="Markdown",
            )
            return

        await update.message.reply_text(
            "Usage:\n"
            "• `/email` (guided step-by-step)\n"
            "• `/email friend@gmail.com` (guided subject & body)\n"
            "• `/email friend@gmail.com | Subject | Message body`",
            parse_mode="Markdown",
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

    async def _handle_pending_email_flow(self, update: Update, text: str) -> bool:
        flow = self.db.get_pending_email_flow()
        if flow is None or not update.message:
            return False

        cleaned = text.strip()
        if cleaned.lower() in ("cancel", "/cancel", "stop"):
            self.db.set_pending_email_flow(None)
            await update.message.reply_text("❌ Email draft cancelled.")
            return True

        step = flow.get("step")
        if step == "to":
            target = cleaned
            if not is_valid_email(target) and self.tool_ctx and self.tool_ctx.contacts and self.tool_ctx.contacts.is_configured:
                contact = self.tool_ctx.contacts.find_contact(target)
                if contact and contact.email:
                    target = contact.email.strip()
            if not is_valid_email(target):
                await update.message.reply_text(
                    "⚠️ That doesn't look like a valid email address. Please enter a valid receiver email (e.g. `alex@gmail.com`) or type `cancel`:",
                    parse_mode="Markdown",
                )
                return True
            self.db.set_pending_email_flow({"step": "subject", "to_email": target})
            await update.message.reply_text(
                f"📧 To: `{target}`\nNow enter the email subject:",
                parse_mode="Markdown",
            )
            return True

        if step == "subject":
            self.db.set_pending_email_flow(
                {"step": "body", "to_email": flow.get("to_email", ""), "subject": cleaned}
            )
            await update.message.reply_text("📝 Great! Now enter the email message body:")
            return True

        if step == "body":
            to_email = flow.get("to_email", "")
            subject = flow.get("subject", "Message from AK Assistant")
            self.db.set_pending_email_flow(None)
            res = await self.tools.execute(
                "send_email",
                {"to_email": to_email, "subject": subject, "body": cleaned},
                allow_send_message=True,
            )
            if not res.get("ok"):
                await update.message.reply_text(f"❌ {res.get('error', 'Could not prepare email.')}")
                return True
            await self._flush_pending_ui_actions(update.message)
            return True

        self.db.set_pending_email_flow(None)
        return False

    async def _run_text_pipeline(
        self,
        update: Update,
        text: str,
        source: str = "text",
        context: Any = None,
    ) -> None:
        if not update.message or not update.effective_chat:
            return

        if await self._handle_pending_time_edit(update, text):
            return
        if source == "text" and await self._handle_pending_email_flow(update, text):
            return

        if source == "text" and self.video_downloader is not None:
            video_url = extract_standalone_video_url(text)
            if video_url:
                await self._handle_video_download(update, video_url, context=context)
                return

        try:
            async with self._typing_indicator(update, context):
                reply_text, warnings = await self.gemini.process_message(
                    chat_id=update.effective_chat.id,
                    user_text=text,
                    tool_registry=self.tools,
                    source=source,
                )
        except GeminiRateLimitError as exc:
            await update.message.reply_text(str(exc))
            return
        except TimeoutError:
            await update.message.reply_text("⏱️ Gemini took too long to respond. Please try again.")
            return
        except Exception:
            logger.exception("Error processing text message with Gemini")
            await update.message.reply_text("⚠️ Sorry, something went wrong while talking to Gemini.")
            return

        await self._send_chunks(update.message, reply_text, disable_preview=True)
        await self._flush_pending_ui_actions(update.message)
        for w in warnings:
            await update.message.reply_text(w)

    async def _handle_video_download(
        self,
        update: Update,
        url: str,
        context: Any = None,
    ) -> None:
        if not update.message:
            return
        if self.video_downloader is None:
            await update.message.reply_text("⚠️ Video downloader is not configured.")
            return

        status_msg = await update.message.reply_text("⬇️ Downloading highest quality (up to 49 MB)...")

        async def _send_video(video: DownloadedVideo) -> None:
            size_mb = video.file_size / (1024 * 1024)
            res_tag = f"{video.height}p" if video.height else ""
            meta = " • ".join(p for p in (video.extractor, res_tag, f"{size_mb:.1f} MB") if p)
            caption = f"🎬 {video.title}"
            if meta:
                caption = f"{caption}\n{meta}"
            caption = caption[:1000]

            with open(video.file_path, "rb") as fh:
                await update.message.reply_video(
                    video=fh,
                    caption=caption,
                    supports_streaming=True,
                    width=video.width,
                    height=video.height,
                    duration=video.duration,
                    read_timeout=120.0,
                    write_timeout=120.0,
                    connect_timeout=20.0,
                )

        try:
            async with self._typing_indicator(update, context):
                await self.video_downloader.download_and_send(url, on_ready=_send_video)
        except VideoDownloadError as exc:
            try:
                await status_msg.edit_text(str(exc))
            except Exception:
                await update.message.reply_text(str(exc))
            return
        except Exception:
            logger.exception("Unexpected error during video download")
            msg = "⚠️ Could not download or upload that video right now. Please try again."
            try:
                await status_msg.edit_text(msg)
            except Exception:
                await update.message.reply_text(msg)
            return

        try:
            await status_msg.delete()
        except Exception:
            pass

    async def dl_cmd(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self.is_authorized(update) or not update.message:
            return
        raw_url = " ".join(context.args).strip() if context.args else ""
        if not raw_url:
            await update.message.reply_text(
                "Usage: `/dl <video url>`\n"
                "Or just paste a YouTube, X/Twitter, Instagram, Facebook, or Reddit video link in chat.\n"
                "Max upload size: 49 MB (Telegram Bot API limit).",
                parse_mode="Markdown",
            )
            return
        await self._handle_video_download(update, raw_url, context=context)

    async def text_handler(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self.is_authorized(update) or not update.message or not update.message.text:
            return
        is_forwarded = (
            getattr(update.message, "forward_origin", None) is not None
            or getattr(update.message, "forward_date", None) is not None
        )
        source = "forwarded" if is_forwarded else "text"
        await self._run_text_pipeline(update, update.message.text.strip(), source=source, context=context)

    async def image_handler(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self.is_authorized(update) or not update.message:
            return

        resolved = _resolve_image_attachment(update.message)
        if resolved is None:
            return
        media_obj, mime_type = resolved

        file_size = getattr(media_obj, "file_size", None)
        if file_size and file_size > 19 * 1024 * 1024:
            await update.message.reply_text("📦 Image is too large (>19 MB). Please send a smaller image.")
            return

        is_forwarded = (
            getattr(update.message, "forward_origin", None) is not None
            or getattr(update.message, "forward_date", None) is not None
        )
        source = "forwarded" if is_forwarded else "image"
        caption = (getattr(update.message, "caption", None) or "").strip()

        try:
            async with self._typing_indicator(update, context):
                tg_file = await media_obj.get_file()
                buf = bytearray()
                await tg_file.download_as_bytearray(buf)
                image_bytes = bytes(buf)

                reply_text, warnings = await self.gemini.process_image(
                    chat_id=update.effective_chat.id,
                    image_bytes=image_bytes,
                    mime_type=mime_type,
                    caption=caption,
                    tool_registry=self.tools,
                    source=source,
                )
        except GeminiRateLimitError as exc:
            await update.message.reply_text(str(exc))
            return
        except TimeoutError:
            await update.message.reply_text("⏱️ Image analysis timed out. Please try again.")
            return
        except Exception:
            logger.exception("Image analysis failed")
            await update.message.reply_text("⚠️ Could not analyze that image right now. Please try again.")
            return

        await self._send_chunks(update.message, reply_text, disable_preview=True)
        await self._flush_pending_ui_actions(update.message)
        for w in warnings:
            await update.message.reply_text(w)

    async def document_handler(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self.is_authorized(update) or not update.message:
            return
        if _resolve_image_attachment(update.message) is not None:
            await self.image_handler(update, context)
            return
        if _resolve_audio_attachment(update.message) is not None:
            await self.voice_handler(update, context)
            return

        doc = getattr(update.message, "document", None)
        if doc is None:
            return
        fname = (getattr(doc, "file_name", None) or "document").strip()
        lower_name = fname.lower()
        raw_mime = (getattr(doc, "mime_type", None) or "").lower()
        text_exts = (
            ".txt", ".md", ".csv", ".json", ".py", ".js", ".ts", ".tsx", ".jsx",
            ".html", ".css", ".xml", ".yaml", ".yml", ".log", ".sql", ".java",
            ".c", ".cpp", ".h", ".go", ".rs", ".sh", ".ps1", ".env", ".ini", ".toml",
        )
        is_pdf = raw_mime == "application/pdf" or lower_name.endswith(".pdf")
        is_text = raw_mime.startswith("text/") or raw_mime in ("application/json", "application/xml") or any(
            lower_name.endswith(ext) for ext in text_exts
        )
        if not is_pdf and not is_text:
            await update.message.reply_text(
                "📄 I can analyze images, audio files, PDFs, and text/code/CSV/JSON files. "
                f"File `{fname}` is not a supported format yet.",
                parse_mode="Markdown",
            )
            return

        file_size = getattr(doc, "file_size", None)
        if file_size and file_size > 15 * 1024 * 1024:
            await update.message.reply_text("📦 File is too large (>15 MB). Please send a smaller file.")
            return

        caption = (getattr(update.message, "caption", None) or "").strip()
        mime_to_use = "application/pdf" if is_pdf else (raw_mime or "text/plain")
        try:
            async with self._typing_indicator(update, context):
                tg_file = await doc.get_file()
                buf = bytearray()
                await tg_file.download_as_bytearray(buf)
                reply_text, warnings = await self.gemini.process_document(
                    chat_id=update.effective_chat.id,
                    doc_bytes=bytes(buf),
                    mime_type=mime_to_use,
                    filename=fname,
                    caption=caption,
                    tool_registry=self.tools,
                    source="forwarded",
                )
        except GeminiRateLimitError as exc:
            await update.message.reply_text(str(exc))
            return
        except TimeoutError:
            await update.message.reply_text("⏱️ File analysis timed out. Please try again.")
            return
        except Exception:
            logger.exception("Document analysis failed")
            await update.message.reply_text("⚠️ Could not read that document right now. Please try again.")
            return

        await self._send_chunks(update.message, reply_text, disable_preview=True)
        await self._flush_pending_ui_actions(update.message)
        for w in warnings:
            await update.message.reply_text(w)

    async def cricket_cmd(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self.is_authorized(update) or not update.message:
            return
        query = " ".join(context.args).strip() if context.args else ""
        async with self._typing_indicator(update, context):
            res = await self.tools.execute("get_cricket_scores", {"query": query})
        report = format_cricket_report(res)
        await self._send_chunks(update.message, report, disable_preview=True)

    async def imagine_cmd(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self.is_authorized(update) or not update.message:
            return
        prompt = (update.message.text or "").partition(" ")[2].strip()
        if not prompt:
            await update.message.reply_text(
                "Usage: `/imagine <your idea>`\n"
                "Example: `/imagine Futuristic Chennai Marina beach at sunset, cyberpunk neon style`",
                parse_mode="Markdown",
            )
            return

        try:
            async with self._typing_indicator(update, context):
                res = await self.tools.execute("generate_image", {"prompt": prompt, "aspect": "square"})
        except Exception:
            logger.exception("Image generation failed")
            await update.message.reply_text("⚠️ Could not generate that image right now.")
            return

        if not res.get("ok"):
            await update.message.reply_text(f"❌ {res.get('error', 'Image generation failed.')}")
            return
        await self._flush_pending_ui_actions(update.message)

    async def recipe_cmd(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self.is_authorized(update) or not update.message:
            return
        query = (update.message.text or "").partition(" ")[2].strip()
        if not query:
            await update.message.reply_text(
                "Usage: `/recipe <dish name or ingredients>`\n"
                "Examples:\n"
                "• `/recipe Chettinad chicken curry`\n"
                "• `/recipe quick dinner with eggs, tomato, and rice`\n"
                "Or send a photo of your ingredients!",
                parse_mode="Markdown",
            )
            return
        prompt = (
            f"Give me a delicious, practical recipe and chef tips for: {query}\n"
            "Include: Prep & Cook Time, Ingredients with measurements, Step-by-Step Instructions, "
            "Pro Chef Tips, and Easy Substitutes."
        )
        await self._run_text_pipeline(update, prompt, source="text", context=context)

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
            async with self._typing_indicator(update, context):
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
        await self._run_text_pipeline(update, transcript, source="voice", context=context)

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

            if pm.channel == "share_links":
                self.db.update_pending_message_status(pm.id, "sent")
                tg_share = build_telegram_share_link(pm.text)
                await query.edit_message_text(
                    f"{original_text}\n\n"
                    f"💬 WhatsApp (pick any contact):\n{pm.whatsapp_link}\n\n"
                    f"✈️ Telegram (pick any chat):\n{tg_share}",
                    reply_markup=None,
                    disable_web_page_preview=True,
                )
                return

            if pm.channel == "telegram_link" and pm.whatsapp_link:
                self.db.update_pending_message_status(pm.id, "sent")
                await query.edit_message_text(
                    f"{original_text}\n\n✈️ Telegram link ready:\n{pm.whatsapp_link}",
                    reply_markup=None,
                    disable_web_page_preview=True,
                )
                return

            if pm.whatsapp_link:
                self.db.update_pending_message_status(pm.id, "sent")
                await query.edit_message_text(
                    f"{original_text}\n\n💬 WhatsApp link ready:\n{pm.whatsapp_link}",
                    reply_markup=None,
                    disable_web_page_preview=True,
                )

    async def email_send_callback_handler(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self.is_authorized(update) or not update.callback_query:
            return

        query = update.callback_query
        await query.answer()

        parts = (query.data or "").split(":")
        if len(parts) != 3 or parts[0] != "emailsend":
            return

        action = parts[1]
        try:
            email_id = int(parts[2])
        except ValueError:
            return

        pe = self.db.get_pending_email(email_id)
        original_text = query.message.text if query.message else f"Email #{email_id}"
        if pe is None:
            await query.edit_message_text(f"{original_text}\n\n❌ Email draft no longer exists.", reply_markup=None)
            return

        if pe.status != "pending":
            await query.edit_message_text(f"{original_text}\n\nAlready {pe.status}.", reply_markup=None)
            return

        if action == "cancel":
            self.db.update_pending_email_status(pe.id, "cancelled")
            await query.edit_message_text(f"{original_text}\n\n❌ Email cancelled.", reply_markup=None)
            return

        if action == "send":
            if self.email is None:
                await query.edit_message_text(
                    f"{original_text}\n\n❌ Email service is not initialized.",
                    reply_markup=None,
                )
                return
            res = await self.email.send_email(pe.to_email, pe.subject, pe.body)
            if res.get("ok"):
                self.db.update_pending_email_status(pe.id, "sent")
                await query.edit_message_text(
                    f"{original_text}\n\n✅ Email sent directly to {pe.to_email}!",
                    reply_markup=None,
                )
            else:
                await query.edit_message_text(
                    f"{original_text}\n\n❌ {res.get('error', 'Failed to send email.')}",
                    reply_markup=None,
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
    BotCommand("msg", "Send message to anyone (contact, phone, @user)"),
    BotCommand("email", "Send an email directly to any email address"),
    BotCommand("addcontact", "Save a contact (/addcontact Name | phone/email)"),
    BotCommand("cricket", "Live cricket scores (/cricket or /cricket India)"),
    BotCommand("dl", "Download video from link (YouTube, X, IG, FB, etc.)"),
    BotCommand("imagine", "Create an AI image from your idea (/imagine <prompt>)"),
    BotCommand("recipe", "Get food recipes & cooking tips (/recipe <dish>)"),
    BotCommand("calendar", "Google Calendar (/calendar, week, add, status)"),
    BotCommand("book", "Get search-only booking links"),
    BotCommand("review", "Show weekly review summary"),
    BotCommand("export", "Export reminders, jobs, notes & tasks as CSV"),
    BotCommand("usage", "Show today's Gemini API usage"),
    BotCommand("new", "Start a fresh chat (clears short-term memory)"),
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
    app.add_handler(CommandHandler("email", h.email_cmd))
    app.add_handler(CommandHandler("addcontact", h.addcontact_cmd))
    app.add_handler(CommandHandler("calendar", h.calendar_cmd))
    app.add_handler(CommandHandler("cricket", h.cricket_cmd))
    app.add_handler(CommandHandler("dl", h.dl_cmd))
    app.add_handler(CommandHandler("imagine", h.imagine_cmd))
    app.add_handler(CommandHandler("recipe", h.recipe_cmd))
    app.add_handler(CommandHandler("book", h.book_cmd))
    app.add_handler(CommandHandler("review", h.review_cmd))
    app.add_handler(CommandHandler("export", h.export_cmd))
    app.add_handler(CommandHandler("usage", h.usage_cmd))
    app.add_handler(CommandHandler("new", h.clear_cmd))
    app.add_handler(CommandHandler("clear", h.clear_cmd))
    app.add_handler(CallbackQueryHandler(h.reminder_callback_handler, pattern=r"^rem:"))
    app.add_handler(CallbackQueryHandler(h.reminder_confirm_callback_handler, pattern=r"^remconf:"))
    app.add_handler(CallbackQueryHandler(h.message_send_callback_handler, pattern=r"^msgsend:"))
    app.add_handler(CallbackQueryHandler(h.email_send_callback_handler, pattern=r"^emailsend:"))
    app.add_handler(CallbackQueryHandler(h.note_callback_handler, pattern=r"^note:"))
    app.add_handler(MessageHandler(filters.PHOTO, h.image_handler))
    app.add_handler(MessageHandler(filters.VOICE | filters.AUDIO, h.voice_handler))
    app.add_handler(MessageHandler(filters.Document.ALL, h.document_handler))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, h.text_handler))
