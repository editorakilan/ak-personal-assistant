"""APScheduler integration with SQLite/PostgreSQL job store for persistent reminders."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Awaitable, Callable
from zoneinfo import ZoneInfo

from apscheduler.jobstores.sqlalchemy import SQLAlchemyJobStore
from apscheduler.schedulers.asyncio import AsyncIOScheduler
from apscheduler.triggers.cron import CronTrigger
from apscheduler.triggers.date import DateTrigger
from sqlalchemy import create_engine
from telegram import Bot, InlineKeyboardButton, InlineKeyboardMarkup

from bot.db import Database, Reminder, build_sqlalchemy_engine_args

logger = logging.getLogger(__name__)

MISFIRE_GRACE_SECONDS = 86400
MAX_OVERDUE_NUDGES = 3
NUDGE_INTERVAL_MINUTES = 30

CATEGORY_LABELS = {
    "job": "💼 JOB",
    "work": "🛠️ WORK",
    "personal": "🏠 PERSONAL",
}


def format_ist_datetime(dt: datetime, tz: ZoneInfo | None = None) -> str:
    """Format a datetime cleanly as e.g. 'Sat 12 Dec 2026, 6:00 PM IST'."""
    local_dt = dt.astimezone(tz) if tz else dt
    hour_min = local_dt.strftime("%I:%M %p").lstrip("0")
    return f"{local_dt.strftime('%a')} {local_dt.day} {local_dt.strftime('%b %Y')}, {hour_min} IST"


@dataclass
class SchedulerRuntime:
    db: Database
    bot: Bot
    chat_id: int
    tz: ZoneInfo
    scheduler: ReminderScheduler | None = None
    morning_brief_cb: Callable[[], Awaitable[None]] | None = None
    news_brief_cb: Callable[[], Awaitable[None]] | None = None
    weekly_review_cb: Callable[[], Awaitable[None]] | None = None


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


def build_confirmation_keyboard(reminder_id: int) -> InlineKeyboardMarkup:
    """Build inline confirmation buttons for a newly parsed reminder."""
    return InlineKeyboardMarkup(
        [
            [
                InlineKeyboardButton("✅ Confirm", callback_data=f"remconf:confirm:{reminder_id}"),
                InlineKeyboardButton("🕒 Change time", callback_data=f"remconf:edit:{reminder_id}"),
                InlineKeyboardButton("❌ Cancel", callback_data=f"remconf:cancel:{reminder_id}"),
            ]
        ]
    )


def format_reminder_alert(reminder: Reminder, is_snooze: bool = False, nudge_num: int = 0) -> str:
    """Format the Telegram notification message when a reminder fires."""
    badge = CATEGORY_LABELS.get(reminder.category, reminder.category.upper())
    if nudge_num > 0:
        prefix = f"⏰ Overdue Reminder Nudge ({nudge_num}/{MAX_OVERDUE_NUDGES})"
    elif is_snooze:
        prefix = "🔁 Snoozed Reminder"
    else:
        prefix = "🔔 Reminder"
    rec = f" ({reminder.recurrence})" if reminder.recurrence != "none" else ""
    return f"{prefix} [{badge}]{rec}\n\n#{reminder.id}: {reminder.text}"


async def fire_reminder_job(reminder_id: int, is_snooze: bool = False, nudge_num: int = 0) -> None:
    """Top-level picklable job function executed by APScheduler."""
    if _runtime is None:
        logger.warning("Scheduler runtime not initialized; skipping reminder %s", reminder_id)
        return

    reminder = _runtime.db.get_reminder(reminder_id)
    if reminder is None:
        logger.info("Reminder %s no longer exists in DB; skipping", reminder_id)
        return

    if reminder.status in ("done", "cancelled", "awaiting_confirm") and (
        reminder.recurrence == "none" or reminder.status in ("cancelled", "awaiting_confirm")
    ):
        if not is_snooze:
            logger.info("Reminder %s has status=%s; skipping", reminder_id, reminder.status)
            return

    text = format_reminder_alert(reminder, is_snooze=is_snooze, nudge_num=nudge_num)
    keyboard = build_reminder_keyboard(reminder.id)
    await _runtime.bot.send_message(
        chat_id=_runtime.chat_id,
        text=text,
        reply_markup=keyboard,
    )

    # Schedule overdue nudge (+30m, up to 3 times) if still not marked Done
    if _runtime.scheduler is not None and nudge_num < MAX_OVERDUE_NUDGES:
        _runtime.scheduler.schedule_overdue_nudge(reminder.id, next_nudge_num=nudge_num + 1)


async def fire_morning_brief_job() -> None:
    """Top-level picklable job for the daily morning brief."""
    if _runtime and _runtime.morning_brief_cb is not None:
        await _runtime.morning_brief_cb()


async def fire_news_brief_job() -> None:
    """Top-level picklable job for the daily news brief."""
    if _runtime and _runtime.news_brief_cb is not None:
        await _runtime.news_brief_cb()


async def fire_weekly_review_job() -> None:
    """Top-level picklable job for the Sunday 7 PM IST weekly review."""
    if _runtime and _runtime.weekly_review_cb is not None:
        await _runtime.weekly_review_cb()


class ReminderScheduler:
    """Manages APScheduler with SQLAlchemy SQLite/PostgreSQL job store."""

    def __init__(self, scheduler_db_path: Path, db: Database, tz: ZoneInfo, database_url: str = "") -> None:
        self.scheduler_db_path = Path(scheduler_db_path)
        self.db = db
        self.tz = tz
        self.recovered_missed_count = 0

        store_url, engine_kwargs = build_sqlalchemy_engine_args(database_url, self.scheduler_db_path)
        engine = create_engine(store_url, **engine_kwargs)
        self._jobstore = SQLAlchemyJobStore(engine=engine)
        job_defaults = {
            "coalesce": True,
            "max_instances": 1,
            "misfire_grace_time": MISFIRE_GRACE_SECONDS,
        }
        self.scheduler = AsyncIOScheduler(
            jobstores={"default": self._jobstore},
            job_defaults=job_defaults,
            timezone=self.tz,
        )

    def start(
        self,
        bot: Bot,
        chat_id: int,
        morning_brief_cb: Callable[[], Awaitable[None]] | None = None,
        news_brief_cb: Callable[[], Awaitable[None]] | None = None,
        weekly_review_cb: Callable[[], Awaitable[None]] | None = None,
    ) -> int:
        now = datetime.now(self.tz)
        recovered = 0
        try:
            due_jobs = self._jobstore.get_due_jobs(now)
            for job in due_jobs:
                if job.id.startswith(("reminder_", "snooze_", "nudge_")) and job.next_run_time is not None:
                    age_sec = (now - job.next_run_time.astimezone(self.tz)).total_seconds()
                    if 0 <= age_sec <= MISFIRE_GRACE_SECONDS:
                        recovered += 1
        except Exception:
            logger.warning("Could not inspect due jobs on startup", exc_info=True)

        self.recovered_missed_count = recovered
        set_scheduler_runtime(
            SchedulerRuntime(
                db=self.db,
                bot=bot,
                chat_id=chat_id,
                tz=self.tz,
                scheduler=self,
                morning_brief_cb=morning_brief_cb,
                news_brief_cb=news_brief_cb,
                weekly_review_cb=weekly_review_cb,
            )
        )
        if not self.scheduler.running:
            self.scheduler.start()
            logger.info(
                "APScheduler started (misfire_grace_time=%ss, coalesce=True). Recovered %d missed reminder(s) on startup.",
                MISFIRE_GRACE_SECONDS,
                recovered,
            )
        return recovered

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

    def _normalize_category_and_recurrence(self, category: str, recurrence: str) -> tuple[str, str]:
        category_norm = category.strip().lower()
        if category_norm not in CATEGORY_LABELS:
            category_norm = "personal"
        rec_norm = (recurrence or "none").strip().lower()
        if rec_norm not in ("none", "daily", "weekly", "weekdays"):
            rec_norm = "none"
        return category_norm, rec_norm

    def _schedule_existing_reminder(self, reminder: Reminder, dt: datetime) -> Reminder:
        job_id = f"reminder_{reminder.id}"
        trigger = self._build_trigger(dt, reminder.recurrence)
        self.scheduler.add_job(
            fire_reminder_job,
            trigger=trigger,
            args=[reminder.id, False, 0],
            id=job_id,
            replace_existing=True,
            misfire_grace_time=MISFIRE_GRACE_SECONDS,
            coalesce=True,
        )
        self.db.update_reminder_job(reminder.id, job_id=job_id, trigger_at=dt.isoformat(), status="pending")
        reminder.job_id = job_id
        reminder.status = "pending"
        reminder.trigger_at = dt.isoformat()
        return reminder

    def schedule_reminder(
        self,
        text: str,
        datetime_iso: str,
        category: str = "personal",
        recurrence: str = "none",
    ) -> Reminder:
        """Persist reminder in SQLite/Postgres and schedule it immediately in APScheduler."""
        category_norm, rec_norm = self._normalize_category_and_recurrence(category, recurrence)
        dt = self.parse_datetime(datetime_iso)
        reminder = self.db.create_reminder(
            text=text.strip(),
            category=category_norm,
            trigger_at=dt.isoformat(),
            recurrence=rec_norm,
            status="pending",
        )
        return self._schedule_existing_reminder(reminder, dt)

    def create_unconfirmed_reminder(
        self,
        text: str,
        datetime_iso: str,
        category: str = "personal",
        recurrence: str = "none",
    ) -> Reminder:
        """Persist a reminder awaiting user confirmation without scheduling it yet."""
        category_norm, rec_norm = self._normalize_category_and_recurrence(category, recurrence)
        dt = self.parse_datetime(datetime_iso)
        return self.db.create_reminder(
            text=text.strip(),
            category=category_norm,
            trigger_at=dt.isoformat(),
            recurrence=rec_norm,
            status="awaiting_confirm",
        )

    def confirm_reminder(self, reminder_id: int) -> Reminder | None:
        """Schedule a previously unconfirmed reminder."""
        reminder = self.db.get_reminder(reminder_id)
        if reminder is None:
            return None
        dt = self.parse_datetime(reminder.trigger_at)
        return self._schedule_existing_reminder(reminder, dt)

    def update_unconfirmed_time(self, reminder_id: int, datetime_iso: str) -> Reminder | None:
        """Update trigger_at on an unconfirmed reminder before confirmation."""
        reminder = self.db.get_reminder(reminder_id)
        if reminder is None:
            return None
        dt = self.parse_datetime(datetime_iso)
        self.db.update_reminder_job(
            reminder_id,
            job_id=None,
            trigger_at=dt.isoformat(),
            status="awaiting_confirm",
        )
        return self.db.get_reminder(reminder_id)

    def schedule_overdue_nudge(self, reminder_id: int, next_nudge_num: int) -> datetime | None:
        """Schedule a 30-minute overdue repeat nudge if within max nudges."""
        if next_nudge_num > MAX_OVERDUE_NUDGES:
            return None
        run_dt = datetime.now(self.tz) + timedelta(minutes=NUDGE_INTERVAL_MINUTES)
        self.db.set_reminder_nudge_count(reminder_id, next_nudge_num)
        self.scheduler.add_job(
            fire_reminder_job,
            trigger=DateTrigger(run_date=run_dt, timezone=self.tz),
            args=[reminder_id, False, next_nudge_num],
            id=f"nudge_{reminder_id}",
            replace_existing=True,
            misfire_grace_time=MISFIRE_GRACE_SECONDS,
            coalesce=True,
        )
        return run_dt

    def snooze_reminder(self, reminder_id: int, action: str) -> datetime | None:
        """Schedule a snoozed occurrence and cancel any pending overdue nudges."""
        reminder = self.db.get_reminder(reminder_id)
        if reminder is None:
            return None

        self._remove_job_safe(f"nudge_{reminder_id}")
        self.db.set_reminder_nudge_count(reminder_id, 0)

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
            args=[reminder.id, True, 0],
            id=snooze_job_id,
            replace_existing=True,
            misfire_grace_time=MISFIRE_GRACE_SECONDS,
            coalesce=True,
        )
        if reminder.recurrence == "none":
            self.db.update_reminder_job(reminder.id, job_id=snooze_job_id, trigger_at=run_dt.isoformat())
        return run_dt

    def complete_reminder(self, reminder_id: int) -> Reminder | None:
        """Mark a reminder done and cancel any snooze or overdue nudge jobs."""
        reminder = self.db.get_reminder(reminder_id)
        if reminder is None:
            return None

        self._remove_job_safe(f"snooze_{reminder_id}")
        self._remove_job_safe(f"nudge_{reminder_id}")
        self.db.set_reminder_nudge_count(reminder_id, 0)

        if reminder.recurrence == "none":
            self.db.mark_reminder_done(reminder_id)
            self._remove_job_safe(f"reminder_{reminder_id}")
            if reminder.job_id:
                self._remove_job_safe(reminder.job_id)
        return self.db.get_reminder(reminder_id)

    def delete_reminder(self, reminder_id: int) -> Reminder | None:
        """Delete a reminder from DB and remove all scheduled APScheduler jobs."""
        deleted = self.db.delete_reminder(reminder_id)
        if deleted is None:
            return None
        self._remove_job_safe(f"reminder_{reminder_id}")
        self._remove_job_safe(f"snooze_{reminder_id}")
        self._remove_job_safe(f"nudge_{reminder_id}")
        if deleted.job_id:
            self._remove_job_safe(deleted.job_id)
        return deleted

    def sync_recurring_briefs(
        self,
        brief_enabled: bool,
        brief_hhmm: str,
        newsbrief_enabled: bool,
        newsbrief_hhmm: str,
    ) -> None:
        """Ensure morning brief, news brief, and Sunday 7 PM weekly review jobs are synced."""
        if brief_enabled:
            h, m = _parse_hhmm(brief_hhmm, default=(8, 0))
            self.scheduler.add_job(
                fire_morning_brief_job,
                trigger=CronTrigger(hour=h, minute=m, timezone=self.tz),
                id="morning_brief",
                replace_existing=True,
                misfire_grace_time=MISFIRE_GRACE_SECONDS,
                coalesce=True,
            )
        else:
            self._remove_job_safe("morning_brief")

        if newsbrief_enabled and not (brief_enabled and brief_hhmm == newsbrief_hhmm):
            nh, nm = _parse_hhmm(newsbrief_hhmm, default=(8, 0))
            self.scheduler.add_job(
                fire_news_brief_job,
                trigger=CronTrigger(hour=nh, minute=nm, timezone=self.tz),
                id="news_brief",
                replace_existing=True,
                misfire_grace_time=MISFIRE_GRACE_SECONDS,
                coalesce=True,
            )
        else:
            self._remove_job_safe("news_brief")

        # Weekly review every Sunday at 7:00 PM IST
        self.scheduler.add_job(
            fire_weekly_review_job,
            trigger=CronTrigger(day_of_week="sun", hour=19, minute=0, timezone=self.tz),
            id="weekly_review",
            replace_existing=True,
            misfire_grace_time=MISFIRE_GRACE_SECONDS,
            coalesce=True,
        )

    def _remove_job_safe(self, job_id: str) -> None:
        try:
            if self.scheduler.get_job(job_id) is not None:
                self.scheduler.remove_job(job_id)
        except Exception:
            logger.debug("Ignoring error removing job %s", job_id, exc_info=True)


def _parse_hhmm(value: str, default: tuple[int, int] = (8, 0)) -> tuple[int, int]:
    try:
        parts = value.strip().split(":")
        h, m = int(parts[0]), int(parts[1])
        if 0 <= h <= 23 and 0 <= m <= 59:
            return h, m
    except Exception:
        pass
    return default
