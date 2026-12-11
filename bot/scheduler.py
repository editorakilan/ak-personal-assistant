"""APScheduler integration with SQLite job store for persistent reminders."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from apscheduler.jobstores.sqlalchemy import SQLAlchemyJobStore
from apscheduler.schedulers.asyncio import AsyncIOScheduler
from apscheduler.triggers.cron import CronTrigger
from apscheduler.triggers.date import DateTrigger
from sqlalchemy import create_engine
from telegram import Bot, InlineKeyboardButton, InlineKeyboardMarkup

from bot.db import Database, Reminder, build_sqlalchemy_engine_args

logger = logging.getLogger(__name__)

CATEGORY_LABELS = {
    "job": "💼 JOB",
    "work": "🛠️ WORK",
    "personal": "🏠 PERSONAL",
}


@dataclass
class SchedulerRuntime:
    db: Database
    bot: Bot
    chat_id: int
    tz: ZoneInfo


_runtime: SchedulerRuntime | None = None


def set_scheduler_runtime(runtime: SchedulerRuntime | None) -> None:
    """Register the active runtime dependencies for APScheduler job callbacks."""
    global _runtime
    _runtime = runtime


def build_reminder_keyboard(reminder_id: int) -> InlineKeyboardMarkup:
    """Build inline action buttons for a fired reminder."""
    return InlineKeyboardMarkup(
        [
            [
                InlineKeyboardButton("✅ Done", callback_data=f"rem:done:{reminder_id}"),
                InlineKeyboardButton("⏰ Snooze 10m", callback_data=f"rem:snz10m:{reminder_id}"),
            ],
            [
                InlineKeyboardButton("🕐 Snooze 1h", callback_data=f"rem:snz1h:{reminder_id}"),
                InlineKeyboardButton("📅 Tomorrow", callback_data=f"rem:tmrw:{reminder_id}"),
            ],
        ]
    )


def format_reminder_alert(reminder: Reminder, is_snooze: bool = False) -> str:
    """Format the Telegram notification message when a reminder fires."""
    badge = CATEGORY_LABELS.get(reminder.category, reminder.category.upper())
    prefix = "🔁 Snoozed Reminder" if is_snooze else "🔔 Reminder"
    rec = f" ({reminder.recurrence})" if reminder.recurrence != "none" else ""
    return f"{prefix} [{badge}]{rec}\n\n#{reminder.id}: {reminder.text}"


async def fire_reminder_job(reminder_id: int, is_snooze: bool = False) -> None:
    """Top-level picklable job function executed by APScheduler."""
    if _runtime is None:
        logger.warning("Scheduler runtime not initialized; skipping reminder %s", reminder_id)
        return

    reminder = _runtime.db.get_reminder(reminder_id)
    if reminder is None:
        logger.info("Reminder %s no longer exists in DB; skipping", reminder_id)
        return

    if reminder.status == "done" and reminder.recurrence == "none" and not is_snooze:
        logger.info("Reminder %s already marked done; skipping", reminder_id)
        return

    text = format_reminder_alert(reminder, is_snooze=is_snooze)
    keyboard = build_reminder_keyboard(reminder.id)
    await _runtime.bot.send_message(
        chat_id=_runtime.chat_id,
        text=text,
        reply_markup=keyboard,
    )


class ReminderScheduler:
    """Manages APScheduler with SQLAlchemy SQLite job store."""

    def __init__(self, scheduler_db_path: Path, db: Database, tz: ZoneInfo, database_url: str = "") -> None:
        self.scheduler_db_path = Path(scheduler_db_path)
        self.db = db
        self.tz = tz

        store_url, engine_kwargs = build_sqlalchemy_engine_args(database_url, self.scheduler_db_path)
        engine = create_engine(store_url, **engine_kwargs)
        jobstores = {"default": SQLAlchemyJobStore(engine=engine)}
        job_defaults = {
            "coalesce": True,
            "max_instances": 1,
            "misfire_grace_time": None,
        }
        self.scheduler = AsyncIOScheduler(
            jobstores=jobstores,
            job_defaults=job_defaults,
            timezone=self.tz,
        )

    def start(self, bot: Bot, chat_id: int) -> None:
        set_scheduler_runtime(SchedulerRuntime(db=self.db, bot=bot, chat_id=chat_id, tz=self.tz))
        if not self.scheduler.running:
            self.scheduler.start()
            logger.info("APScheduler started with SQLite store at %s", self.scheduler_db_path)

    def shutdown(self) -> None:
        if self.scheduler.running:
            self.scheduler.shutdown(wait=False)
        set_scheduler_runtime(None)

    def parse_datetime(self, datetime_iso: str) -> datetime:
        """Parse an ISO-8601 datetime string and normalize to configured timezone."""
        cleaned = datetime_iso.strip()
        if cleaned.endswith("Z"):
            cleaned = cleaned[:-1] + "+00:00"
        dt = datetime.fromisoformat(cleaned)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=self.tz)
        else:
            dt = dt.astimezone(self.tz)
        return dt

    def _build_trigger(self, dt: datetime, recurrence: str) -> Any:
        if recurrence == "daily":
            return CronTrigger(hour=dt.hour, minute=dt.minute, second=dt.second, timezone=self.tz)
        if recurrence == "weekly":
            # Python weekday: Mon=0 .. Sun=6, CronTrigger day_of_week accepts 0-6 (mon-sun)
            return CronTrigger(
                day_of_week=dt.weekday(),
                hour=dt.hour,
                minute=dt.minute,
                second=dt.second,
                timezone=self.tz,
            )
        if recurrence == "weekdays":
            return CronTrigger(
                day_of_week="mon-fri",
                hour=dt.hour,
                minute=dt.minute,
                second=dt.second,
                timezone=self.tz,
            )
        return DateTrigger(run_date=dt, timezone=self.tz)

    def schedule_reminder(
        self,
        text: str,
        datetime_iso: str,
        category: str = "personal",
        recurrence: str = "none",
    ) -> Reminder:
        """Persist reminder in SQLite and schedule it in APScheduler."""
        category_norm = category.strip().lower()
        if category_norm not in CATEGORY_LABELS:
            category_norm = "personal"

        rec_norm = (recurrence or "none").strip().lower()
        if rec_norm not in ("none", "daily", "weekly", "weekdays"):
            rec_norm = "none"

        dt = self.parse_datetime(datetime_iso)
        reminder = self.db.create_reminder(
            text=text.strip(),
            category=category_norm,
            trigger_at=dt.isoformat(),
            recurrence=rec_norm,
        )

        job_id = f"reminder_{reminder.id}"
        trigger = self._build_trigger(dt, rec_norm)
        self.scheduler.add_job(
            fire_reminder_job,
            trigger=trigger,
            args=[reminder.id, False],
            id=job_id,
            replace_existing=True,
        )
        self.db.update_reminder_job(reminder.id, job_id=job_id)
        reminder.job_id = job_id
        return reminder

    def snooze_reminder(self, reminder_id: int, action: str) -> datetime | None:
        """Schedule a snoozed occurrence for an existing reminder."""
        reminder = self.db.get_reminder(reminder_id)
        if reminder is None:
            return None

        now = datetime.now(self.tz)
        if action == "snz10m":
            run_dt = now + timedelta(minutes=10)
        elif action == "snz1h":
            run_dt = now + timedelta(hours=1)
        elif action == "tmrw":
            orig_dt = self.parse_datetime(reminder.trigger_at)
            tomorrow_date = now.date() + timedelta(days=1)
            run_dt = datetime(
                tomorrow_date.year,
                tomorrow_date.month,
                tomorrow_date.day,
                orig_dt.hour,
                orig_dt.minute,
                orig_dt.second,
                tzinfo=self.tz,
            )
        else:
            return None

        snooze_job_id = f"snooze_{reminder.id}"
        self.scheduler.add_job(
            fire_reminder_job,
            trigger=DateTrigger(run_date=run_dt, timezone=self.tz),
            args=[reminder.id, True],
            id=snooze_job_id,
            replace_existing=True,
        )
        if reminder.recurrence == "none":
            self.db.update_reminder_job(reminder.id, job_id=snooze_job_id, trigger_at=run_dt.isoformat())
        return run_dt

    def complete_reminder(self, reminder_id: int) -> Reminder | None:
        """Mark a reminder done (cancels main job if one-shot, or cancels any snooze)."""
        reminder = self.db.get_reminder(reminder_id)
        if reminder is None:
            return None

        self._remove_job_safe(f"snooze_{reminder_id}")
        if reminder.recurrence == "none":
            self.db.mark_reminder_done(reminder_id)
            self._remove_job_safe(f"reminder_{reminder_id}")
            if reminder.job_id:
                self._remove_job_safe(reminder.job_id)
        return self.db.get_reminder(reminder_id)

    def delete_reminder(self, reminder_id: int) -> Reminder | None:
        """Delete a reminder from SQLite and remove any scheduled APScheduler jobs."""
        deleted = self.db.delete_reminder(reminder_id)
        if deleted is None:
            return None
        self._remove_job_safe(f"reminder_{reminder_id}")
        self._remove_job_safe(f"snooze_{reminder_id}")
        if deleted.job_id:
            self._remove_job_safe(deleted.job_id)
        return deleted

    def _remove_job_safe(self, job_id: str) -> None:
        try:
            if self.scheduler.get_job(job_id) is not None:
                self.scheduler.remove_job(job_id)
        except Exception:
            logger.debug("Ignoring error removing job %s", job_id, exc_info=True)
