"""SQLite persistence for reminders, jobs, short-term memory, settings, and daily usage."""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterator
from zoneinfo import ZoneInfo


@dataclass
class Reminder:
    id: int
    text: str
    category: str
    trigger_at: str
    recurrence: str
    status: str
    job_id: str | None
    created_at: str


@dataclass
class JobApplication:
    id: int
    company: str
    role: str
    status: str
    followup_at: str
    reminder_id: int | None
    created_at: str


class Database:
    """Lightweight SQLite data access layer."""

    def __init__(self, db_path: Path, tz: ZoneInfo) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.tz = tz
        self._init_schema()

    @contextmanager
    def _conn(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def _now_iso(self) -> str:
        return datetime.now(self.tz).isoformat()

    def _today_str(self) -> str:
        return datetime.now(self.tz).strftime("%Y-%m-%d")

    def _init_schema(self) -> None:
        with self._conn() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS settings (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS reminders (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    text TEXT NOT NULL,
                    category TEXT NOT NULL CHECK (category IN ('job', 'work', 'personal')),
                    trigger_at TEXT NOT NULL,
                    recurrence TEXT NOT NULL DEFAULT 'none',
                    status TEXT NOT NULL DEFAULT 'pending',
                    job_id TEXT,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS jobs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    company TEXT NOT NULL,
                    role TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'applied',
                    followup_at TEXT NOT NULL,
                    reminder_id INTEGER,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS chat_memory (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    chat_id INTEGER NOT NULL,
                    role TEXT NOT NULL CHECK (role IN ('user', 'model')),
                    content TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS daily_usage (
                    usage_date TEXT PRIMARY KEY,
                    request_count INTEGER NOT NULL DEFAULT 0,
                    voice_count INTEGER NOT NULL DEFAULT 0,
                    warned_80 INTEGER NOT NULL DEFAULT 0
                );
                """
            )

    # --- Settings / Voice Mode ---
    def get_setting(self, key: str, default: str) -> str:
        with self._conn() as conn:
            row = conn.execute("SELECT value FROM settings WHERE key = ?", (key,)).fetchone()
            return str(row["value"]) if row else default

    def set_setting(self, key: str, value: str) -> None:
        with self._conn() as conn:
            conn.execute(
                """
                INSERT INTO settings (key, value) VALUES (?, ?)
                ON CONFLICT(key) DO UPDATE SET value = excluded.value
                """,
                (key, value),
            )

    def get_voice_mode(self, default: str = "tamil") -> str:
        return self.get_setting("voice_mode", default)

    def set_voice_mode(self, mode: str) -> None:
        self.set_setting("voice_mode", mode)

    # --- Reminders ---
    def create_reminder(
        self,
        text: str,
        category: str,
        trigger_at: str,
        recurrence: str = "none",
        job_id: str | None = None,
    ) -> Reminder:
        created_at = self._now_iso()
        with self._conn() as conn:
            cur = conn.execute(
                """
                INSERT INTO reminders (text, category, trigger_at, recurrence, status, job_id, created_at)
                VALUES (?, ?, ?, ?, 'pending', ?, ?)
                """,
                (text, category, trigger_at, recurrence, job_id, created_at),
            )
            reminder_id = int(cur.lastrowid)
            row = conn.execute("SELECT * FROM reminders WHERE id = ?", (reminder_id,)).fetchone()
        return self._row_to_reminder(row)

    def update_reminder_job(self, reminder_id: int, job_id: str, trigger_at: str | None = None) -> None:
        with self._conn() as conn:
            if trigger_at is not None:
                conn.execute(
                    "UPDATE reminders SET job_id = ?, trigger_at = ?, status = 'pending' WHERE id = ?",
                    (job_id, trigger_at, reminder_id),
                )
            else:
                conn.execute(
                    "UPDATE reminders SET job_id = ? WHERE id = ?",
                    (job_id, reminder_id),
                )

    def get_reminder(self, reminder_id: int) -> Reminder | None:
        with self._conn() as conn:
            row = conn.execute("SELECT * FROM reminders WHERE id = ?", (reminder_id,)).fetchone()
        return self._row_to_reminder(row) if row else None

    def list_reminders(self, category: str | None = None, include_done: bool = False) -> list[Reminder]:
        query = "SELECT * FROM reminders WHERE 1=1"
        params: list[object] = []
        if not include_done:
            query += " AND status = 'pending'"
        if category:
            query += " AND category = ?"
            params.append(category)
        query += " ORDER BY trigger_at ASC, id ASC"
        with self._conn() as conn:
            rows = conn.execute(query, params).fetchall()
        return [self._row_to_reminder(r) for r in rows]

    def mark_reminder_done(self, reminder_id: int) -> bool:
        with self._conn() as conn:
            cur = conn.execute(
                "UPDATE reminders SET status = 'done' WHERE id = ?",
                (reminder_id,),
            )
            return cur.rowcount > 0

    def delete_reminder(self, reminder_id: int) -> Reminder | None:
        existing = self.get_reminder(reminder_id)
        if not existing:
            return None
        with self._conn() as conn:
            conn.execute("DELETE FROM reminders WHERE id = ?", (reminder_id,))
        return existing

    @staticmethod
    def _row_to_reminder(row: sqlite3.Row) -> Reminder:
        return Reminder(
            id=int(row["id"]),
            text=str(row["text"]),
            category=str(row["category"]),
            trigger_at=str(row["trigger_at"]),
            recurrence=str(row["recurrence"]),
            status=str(row["status"]),
            job_id=row["job_id"],
            created_at=str(row["created_at"]),
        )

    # --- Job Tracker ---
    def create_job(
        self,
        company: str,
        role: str,
        followup_at: str,
        reminder_id: int | None,
        status: str = "applied",
    ) -> JobApplication:
        created_at = self._now_iso()
        with self._conn() as conn:
            cur = conn.execute(
                """
                INSERT INTO jobs (company, role, status, followup_at, reminder_id, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (company, role, status, followup_at, reminder_id, created_at),
            )
            job_row_id = int(cur.lastrowid)
            row = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_row_id,)).fetchone()
        return self._row_to_job(row)

    def list_jobs(self) -> list[JobApplication]:
        with self._conn() as conn:
            rows = conn.execute("SELECT * FROM jobs ORDER BY followup_at ASC, id ASC").fetchall()
        return [self._row_to_job(r) for r in rows]

    def update_job_status(self, job_id: int, status: str) -> bool:
        with self._conn() as conn:
            cur = conn.execute("UPDATE jobs SET status = ? WHERE id = ?", (status, job_id))
            return cur.rowcount > 0

    @staticmethod
    def _row_to_job(row: sqlite3.Row) -> JobApplication:
        return JobApplication(
            id=int(row["id"]),
            company=str(row["company"]),
            role=str(row["role"]),
            status=str(row["status"]),
            followup_at=str(row["followup_at"]),
            reminder_id=int(row["reminder_id"]) if row["reminder_id"] is not None else None,
            created_at=str(row["created_at"]),
        )

    # --- Short Per-Chat Memory (Last 10 messages) ---
    def append_chat_message(self, chat_id: int, role: str, content: str, max_messages: int = 10) -> None:
        created_at = self._now_iso()
        with self._conn() as conn:
            conn.execute(
                "INSERT INTO chat_memory (chat_id, role, content, created_at) VALUES (?, ?, ?, ?)",
                (chat_id, role, content, created_at),
            )
            conn.execute(
                """
                DELETE FROM chat_memory
                WHERE chat_id = ?
                  AND id NOT IN (
                      SELECT id FROM chat_memory
                      WHERE chat_id = ?
                      ORDER BY id DESC
                      LIMIT ?
                  )
                """,
                (chat_id, chat_id, max_messages),
            )

    def get_chat_history(self, chat_id: int, limit: int = 10) -> list[tuple[str, str]]:
        with self._conn() as conn:
            rows = conn.execute(
                """
                SELECT role, content FROM (
                    SELECT id, role, content
                    FROM chat_memory
                    WHERE chat_id = ?
                    ORDER BY id DESC
                    LIMIT ?
                ) ORDER BY id ASC
                """,
                (chat_id, limit),
            ).fetchall()
        return [(str(r["role"]), str(r["content"])) for r in rows]

    def clear_chat_history(self, chat_id: int) -> None:
        with self._conn() as conn:
            conn.execute("DELETE FROM chat_memory WHERE chat_id = ?", (chat_id,))

    # --- Daily Gemini Usage Counter ---
    def record_gemini_usage(self, limit: int, is_voice: bool = False) -> tuple[int, int, bool]:
        """Increment daily request count and return (request_count, voice_count, should_warn_80)."""
        today = self._today_str()
        threshold = max(1, int(limit * 0.8))
        with self._conn() as conn:
            conn.execute(
                """
                INSERT INTO daily_usage (usage_date, request_count, voice_count, warned_80)
                VALUES (?, 0, 0, 0)
                ON CONFLICT(usage_date) DO NOTHING
                """,
                (today,),
            )
            conn.execute(
                """
                UPDATE daily_usage
                SET request_count = request_count + 1,
                    voice_count = voice_count + ?
                WHERE usage_date = ?
                """,
                (1 if is_voice else 0, today),
            )
            row = conn.execute(
                "SELECT request_count, voice_count, warned_80 FROM daily_usage WHERE usage_date = ?",
                (today,),
            ).fetchone()
            req_count = int(row["request_count"])
            voice_count = int(row["voice_count"])
            already_warned = bool(row["warned_80"])
            should_warn = False
            if req_count >= threshold and not already_warned:
                should_warn = True
                conn.execute("UPDATE daily_usage SET warned_80 = 1 WHERE usage_date = ?", (today,))
        return req_count, voice_count, should_warn

    def get_today_usage(self) -> tuple[str, int, int]:
        today = self._today_str()
        with self._conn() as conn:
            row = conn.execute(
                "SELECT request_count, voice_count FROM daily_usage WHERE usage_date = ?",
                (today,),
            ).fetchone()
        if not row:
            return today, 0, 0
        return today, int(row["request_count"]), int(row["voice_count"])
