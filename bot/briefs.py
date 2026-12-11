"""Morning brief, daily news digest, weekly review, and CSV export builders."""

from __future__ import annotations

import csv
import io
from datetime import datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo

from bot.calendar_service import CalendarService
from bot.db import Database
from bot.news_service import NewsService
from bot.scheduler import CATEGORY_LABELS, format_ist_datetime


def split_telegram_text(text: str, max_len: int = 3900) -> list[str]:
    """Split long messages on line boundaries so Telegram never hits the 4096-char limit."""
    if len(text) <= max_len:
        return [text]
    chunks: list[str] = []
    current: list[str] = []
    current_len = 0
    for line in text.splitlines():
        add_len = len(line) + (1 if current else 0)
        if current and current_len + add_len > max_len:
            chunks.append("\n".join(current))
            current = [line]
            current_len = len(line)
        else:
            current.append(line)
            current_len += add_len
    if current:
        chunks.append("\n".join(current))
    return chunks


async def build_news_brief(
    db: Database,
    news: NewsService,
    gemini: Any,
) -> tuple[str, list[str]]:
    """Build the daily news digest (3 items per category)."""
    mode = db.get_news_mode("tamil")
    return await news.get_formatted_news(
        gemini=gemini,
        mode=mode,
        query="",
        per_category=3,
        max_total_items=18,
    )


async def build_morning_brief(
    db: Database,
    tz: ZoneInfo,
    calendar: CalendarService | None = None,
    news: NewsService | None = None,
    gemini: Any | None = None,
) -> tuple[str, list[str]]:
    """Build the daily 8:00 AM IST morning brief."""
    now = datetime.now(tz)
    today_date = now.date()
    lines = [f"☀️ Morning Brief — {now.strftime('%a %d %b %Y')}", ""]

    # 1. Today's reminders
    today_rems = []
    for r in db.list_reminders(include_done=False):
        try:
            dt = datetime.fromisoformat(r.trigger_at).astimezone(tz)
            if dt.date() == today_date or r.recurrence == "daily" or (
                r.recurrence == "weekdays" and now.weekday() < 5
            ):
                today_rems.append((dt, r))
        except ValueError:
            continue

    lines.append("🔔 Today's Reminders:")
    if today_rems:
        for dt, r in today_rems:
            badge = CATEGORY_LABELS.get(r.category, r.category.upper())
            lines.append(f"• #{r.id} [{badge}] {dt.strftime('%I:%M %p').lstrip('0')} — {r.text}")
    else:
        lines.append("• None scheduled for today.")
    lines.append("")

    # 2. Pending tasks (untimed todos)
    todos = db.list_todos(include_done=False)
    lines.append("✅ Open Tasks:")
    if todos:
        for t in todos[:8]:
            lines.append(f"• #{t.id}: {t.text}")
    else:
        lines.append("• No open tasks.")
    lines.append("")

    # 3. Pending job follow-ups
    pending_jobs = db.list_pending_jobs()
    lines.append("💼 Pending Job Follow-ups:")
    if pending_jobs:
        for j in pending_jobs[:8]:
            try:
                jdt = datetime.fromisoformat(j.followup_at).astimezone(tz)
                when_s = format_ist_datetime(jdt, tz)
            except ValueError:
                when_s = j.followup_at
            lines.append(f"• #{j.id} {j.company} — {j.role} [{j.status}] ({when_s})")
    else:
        lines.append("• No pending job follow-ups.")
    lines.append("")

    # 4. Today's Google Calendar events
    lines.append("📆 Google Calendar Today:")
    if calendar is not None:
        cal_res = await calendar.list_today_events()
        if cal_res.get("ok"):
            events = cal_res.get("events") or []
            if events:
                for ev in events:
                    start_s = ev.get("start", "")
                    try:
                        edt = datetime.fromisoformat(start_s.replace("Z", "+00:00")).astimezone(tz)
                        time_lbl = edt.strftime("%I:%M %p").lstrip("0")
                    except ValueError:
                        time_lbl = start_s or "All day"
                    lines.append(f"• {time_lbl} — {ev.get('summary', '(No title)')}")
            else:
                lines.append("• No calendar events today.")
        else:
            lines.append("• Calendar not connected (run OAuth setup if needed).")
    else:
        lines.append("• Calendar not configured.")

    warnings: list[str] = []
    # 5. Include news digest if /newsbrief is on
    if db.get_newsbrief_enabled() and news is not None and gemini is not None:
        lines.append("")
        digest_text, warnings = await build_news_brief(db=db, news=news, gemini=gemini)
        lines.append(digest_text)

    return "\n".join(lines), warnings


def build_weekly_review(db: Database, tz: ZoneInfo) -> str:
    """Build the Sunday 7 PM IST weekly review message."""
    now = datetime.now(tz)
    week_ago = now - timedelta(days=7)
    next_week = now + timedelta(days=7)

    completed_rems = db.list_completed_reminders_since(week_ago)
    completed_todos = db.list_completed_todos_since(week_ago)
    pending_rems = db.list_reminders(include_done=False)
    pending_todos = db.list_todos(include_done=False)
    jobs_due = db.list_jobs_due_between(now, next_week)

    lines = [f"📊 Weekly Review — {now.strftime('%a %d %b %Y, %I:%M %p').lstrip('0')} IST", ""]

    lines.append(f"✅ Completed Reminders (past 7 days): {len(completed_rems)}")
    for r in completed_rems[:10]:
        lines.append(f"• #{r.id} [{r.category}] {r.text}")

    lines.append("")
    lines.append(f"☑️ Completed Tasks (past 7 days): {len(completed_todos)}")
    for t in completed_todos[:10]:
        lines.append(f"• #{t.id} {t.text}")

    lines.append("")
    lines.append(f"⏳ Pending Reminders: {len(pending_rems)}")
    for r in pending_rems[:10]:
        try:
            dt = datetime.fromisoformat(r.trigger_at).astimezone(tz)
            when_s = format_ist_datetime(dt, tz)
        except ValueError:
            when_s = r.trigger_at
        lines.append(f"• #{r.id} {r.text} ({when_s})")

    lines.append("")
    lines.append(f"📝 Pending Tasks: {len(pending_todos)}")
    for t in pending_todos[:10]:
        lines.append(f"• #{t.id} {t.text}")

    lines.append("")
    lines.append(f"💼 Job Follow-ups Due Next Week: {len(jobs_due)}")
    if jobs_due:
        for j in jobs_due:
            try:
                dt = datetime.fromisoformat(j.followup_at).astimezone(tz)
                when_s = format_ist_datetime(dt, tz)
            except ValueError:
                when_s = j.followup_at
            lines.append(f"• #{j.id} {j.company} — {j.role} [{j.status}] ({when_s})")
    else:
        lines.append("• None due in the next 7 days.")

    return "\n".join(lines)


def build_export_csv(db: Database) -> bytes:
    """Export reminders, jobs, notes, and tasks (todos) as a UTF-8 CSV file."""
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(
        [
            "type",
            "id",
            "text_or_company",
            "role_or_category",
            "status",
            "scheduled_or_followup_at",
            "recurrence_or_source",
            "created_at",
            "completed_at",
        ]
    )

    for r in db.list_reminders(include_done=True, include_unconfirmed=True):
        writer.writerow(
            ["reminder", r.id, r.text, r.category, r.status, r.trigger_at, r.recurrence, r.created_at, r.completed_at or ""]
        )

    for j in db.list_jobs():
        writer.writerow(
            ["job", j.id, j.company, j.role, j.status, j.followup_at, f"reminder_id={j.reminder_id or ''}", j.created_at, ""]
        )

    for n in db.list_all_notes():
        writer.writerow(
            ["note", n.id, n.text, "", "saved", "", n.source, n.created_at, ""]
        )

    for t in db.list_todos(include_done=True):
        writer.writerow(
            ["task", t.id, t.text, "", t.status, "", "", t.created_at, t.completed_at or ""]
        )

    # UTF-8 with BOM so Excel renders Tamil script cleanly
    return buf.getvalue().encode("utf-8-sig")
