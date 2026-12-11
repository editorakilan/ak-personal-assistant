"""Database persistence (SQLite locally or PostgreSQL via DATABASE_URL)."""

from __future__ import annotations

import re
import ssl
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import parse_qsl, quote, unquote, urlencode, urlsplit, urlunsplit
from zoneinfo import ZoneInfo

from sqlalchemy import (
    BigInteger,
    CheckConstraint,
    Column,
    Integer,
    MetaData,
    String,
    Table,
    Text,
    create_engine,
    delete,
    select,
    text,
    update,
)
from sqlalchemy.engine import Engine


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


def build_sqlalchemy_engine_args(database_url: str | None, fallback_sqlite_path: Path) -> tuple[str, dict[str, Any]]:
    """Normalize SQLite or PostgreSQL URLs and return (url, engine_kwargs)."""
    raw = (database_url or "").strip()
    if not raw:
        path = Path(fallback_sqlite_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        return f"sqlite:///{path.resolve().as_posix()}", {}

    if raw.startswith("postgres://"):
        raw = "postgresql+pg8000://" + raw[len("postgres://"):]
    elif raw.startswith("postgresql://"):
        raw = "postgresql+pg8000://" + raw[len("postgresql://"):]

    if raw.startswith("sqlite"):
        return raw, {}

    # Handle unescaped special chars (like '@', '#', '/', '?') inside DB passwords
    # by matching the host[:port] right after the '@' separator.
    scheme_sep = "://"
    if scheme_sep in raw:
        scheme, rest = raw.split(scheme_sep, 1)
        m = re.match(r"^(.+)@([A-Za-z0-9.\-]+(?::\d+)?)(/.*|\?.*)?$", rest)
        if m:
            userinfo, hostinfo, suffix = m.group(1), m.group(2), m.group(3) or ""
            if ":" in userinfo:
                user, password = userinfo.split(":", 1)
                safe_user = quote(unquote(user), safe="")
                safe_pass = quote(unquote(password), safe="")
                userinfo_clean = f"{safe_user}:{safe_pass}"
            else:
                userinfo_clean = quote(unquote(userinfo), safe="")
            raw = f"{scheme}://{userinfo_clean}@{hostinfo}{suffix}"

    parsed = urlsplit(raw)
    query_pairs = parse_qsl(parsed.query, keep_blank_values=True)
    sslmode = None
    kept_pairs: list[tuple[str, str]] = []
    for k, v in query_pairs:
        if k.lower() == "sslmode":
            sslmode = v.lower()
        else:
            kept_pairs.append((k, v))

    clean_url = urlunsplit(
        (parsed.scheme, parsed.netloc, parsed.path, urlencode(kept_pairs), parsed.fragment)
    )
    engine_kwargs: dict[str, Any] = {"pool_pre_ping": True}
    host = (parsed.hostname or "").lower()
    is_local = host in ("localhost", "127.0.0.1", "::1")
    if "pg8000" in parsed.scheme:
        if sslmode in ("verify-full", "verify-ca"):
            ctx = ssl.create_default_context()
            if sslmode == "verify-ca":
                ctx.check_hostname = False
            engine_kwargs["connect_args"] = {"ssl_context": ctx}
        elif sslmode in ("require", "prefer") or (sslmode is None and not is_local):
            # Matches PostgreSQL libpq sslmode=require: encrypt traffic without
            # failing on cloud poolers (e.g. Supabase) that use self-signed CA chains.
            ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
            ctx.check_hostname = False
            ctx.verify_mode = ssl.CERT_NONE
            engine_kwargs["connect_args"] = {"ssl_context": ctx}
    return clean_url, engine_kwargs


class Database:
    """Dialect-agnostic SQLAlchemy Core persistence (SQLite & PostgreSQL)."""

    def __init__(self, db_path: Path, tz: ZoneInfo, database_url: str = "") -> None:
        self.db_path = Path(db_path)
        self.tz = tz
        url, engine_kwargs = build_sqlalchemy_engine_args(database_url, self.db_path)
        self.engine: Engine = create_engine(url, **engine_kwargs)

        self.metadata = MetaData()
        self.settings_tbl = Table(
            "settings",
            self.metadata,
            Column("key", String(128), primary_key=True),
            Column("value", Text, nullable=False),
        )
        self.reminders_tbl = Table(
            "reminders",
            self.metadata,
            Column("id", Integer, primary_key=True, autoincrement=True),
            Column("text", Text, nullable=False),
            Column("category", String(32), nullable=False),
            Column("trigger_at", String(64), nullable=False),
            Column("recurrence", String(32), nullable=False, default="none"),
            Column("status", String(32), nullable=False, default="pending"),
            Column("job_id", String(128), nullable=True),
            Column("created_at", String(64), nullable=False),
            CheckConstraint("category IN ('job', 'work', 'personal')", name="ck_reminders_category"),
        )
        self.jobs_tbl = Table(
            "jobs",
            self.metadata,
            Column("id", Integer, primary_key=True, autoincrement=True),
            Column("company", Text, nullable=False),
            Column("role", Text, nullable=False),
            Column("status", String(64), nullable=False, default="applied"),
            Column("followup_at", String(64), nullable=False),
            Column("reminder_id", Integer, nullable=True),
            Column("created_at", String(64), nullable=False),
        )
        self.chat_memory_tbl = Table(
            "chat_memory",
            self.metadata,
            Column("id", Integer, primary_key=True, autoincrement=True),
            Column("chat_id", BigInteger, nullable=False),
            Column("role", String(16), nullable=False),
            Column("content", Text, nullable=False),
            Column("created_at", String(64), nullable=False),
            CheckConstraint("role IN ('user', 'model')", name="ck_chat_memory_role"),
        )
        self.daily_usage_tbl = Table(
            "daily_usage",
            self.metadata,
            Column("usage_date", String(16), primary_key=True),
            Column("request_count", Integer, nullable=False, default=0),
            Column("voice_count", Integer, nullable=False, default=0),
            Column("warned_80", Integer, nullable=False, default=0),
        )
        self.metadata.create_all(self.engine)

    def _now_iso(self) -> str:
        return datetime.now(self.tz).isoformat()

    def _today_str(self) -> str:
        return datetime.now(self.tz).strftime("%Y-%m-%d")

    def ping(self) -> None:
        """Lightweight DB connectivity check (also keeps free-tier cloud DB active)."""
        with self.engine.connect() as conn:
            conn.execute(text("SELECT 1"))

    # --- Settings / Voice Mode ---
    def get_setting(self, key: str, default: str) -> str:
        with self.engine.connect() as conn:
            row = conn.execute(
                select(self.settings_tbl.c.value).where(self.settings_tbl.c.key == key)
            ).fetchone()
            return str(row.value) if row else default

    def set_setting(self, key: str, value: str) -> None:
        with self.engine.begin() as conn:
            existing = conn.execute(
                select(self.settings_tbl.c.key).where(self.settings_tbl.c.key == key)
            ).fetchone()
            if existing:
                conn.execute(
                    update(self.settings_tbl)
                    .where(self.settings_tbl.c.key == key)
                    .values(value=value)
                )
            else:
                conn.execute(self.settings_tbl.insert().values(key=key, value=value))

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
        with self.engine.begin() as conn:
            res = conn.execute(
                self.reminders_tbl.insert().values(
                    text=text,
                    category=category,
                    trigger_at=trigger_at,
                    recurrence=recurrence,
                    status="pending",
                    job_id=job_id,
                    created_at=created_at,
                )
            )
            reminder_id = int(res.inserted_primary_key[0])
            row = conn.execute(
                select(self.reminders_tbl).where(self.reminders_tbl.c.id == reminder_id)
            ).fetchone()
        return self._row_to_reminder(row)

    def update_reminder_job(self, reminder_id: int, job_id: str, trigger_at: str | None = None) -> None:
        values: dict[str, Any] = {"job_id": job_id}
        if trigger_at is not None:
            values["trigger_at"] = trigger_at
            values["status"] = "pending"
        with self.engine.begin() as conn:
            conn.execute(
                update(self.reminders_tbl)
                .where(self.reminders_tbl.c.id == reminder_id)
                .values(**values)
            )

    def get_reminder(self, reminder_id: int) -> Reminder | None:
        with self.engine.connect() as conn:
            row = conn.execute(
                select(self.reminders_tbl).where(self.reminders_tbl.c.id == reminder_id)
            ).fetchone()
        return self._row_to_reminder(row) if row else None

    def list_reminders(self, category: str | None = None, include_done: bool = False) -> list[Reminder]:
        stmt = select(self.reminders_tbl)
        if not include_done:
            stmt = stmt.where(self.reminders_tbl.c.status == "pending")
        if category:
            stmt = stmt.where(self.reminders_tbl.c.category == category)
        stmt = stmt.order_by(self.reminders_tbl.c.trigger_at.asc(), self.reminders_tbl.c.id.asc())
        with self.engine.connect() as conn:
            rows = conn.execute(stmt).fetchall()
        return [self._row_to_reminder(r) for r in rows]

    def mark_reminder_done(self, reminder_id: int) -> bool:
        with self.engine.begin() as conn:
            res = conn.execute(
                update(self.reminders_tbl)
                .where(self.reminders_tbl.c.id == reminder_id)
                .values(status="done")
            )
            return res.rowcount > 0

    def delete_reminder(self, reminder_id: int) -> Reminder | None:
        existing = self.get_reminder(reminder_id)
        if not existing:
            return None
        with self.engine.begin() as conn:
            conn.execute(delete(self.reminders_tbl).where(self.reminders_tbl.c.id == reminder_id))
        return existing

    @staticmethod
    def _row_to_reminder(row: Any) -> Reminder:
        return Reminder(
            id=int(row.id),
            text=str(row.text),
            category=str(row.category),
            trigger_at=str(row.trigger_at),
            recurrence=str(row.recurrence),
            status=str(row.status),
            job_id=row.job_id,
            created_at=str(row.created_at),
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
        with self.engine.begin() as conn:
            res = conn.execute(
                self.jobs_tbl.insert().values(
                    company=company,
                    role=role,
                    status=status,
                    followup_at=followup_at,
                    reminder_id=reminder_id,
                    created_at=created_at,
                )
            )
            job_row_id = int(res.inserted_primary_key[0])
            row = conn.execute(select(self.jobs_tbl).where(self.jobs_tbl.c.id == job_row_id)).fetchone()
        return self._row_to_job(row)

    def list_jobs(self) -> list[JobApplication]:
        stmt = select(self.jobs_tbl).order_by(self.jobs_tbl.c.followup_at.asc(), self.jobs_tbl.c.id.asc())
        with self.engine.connect() as conn:
            rows = conn.execute(stmt).fetchall()
        return [self._row_to_job(r) for r in rows]

    def update_job_status(self, job_id: int, status: str) -> bool:
        with self.engine.begin() as conn:
            res = conn.execute(
                update(self.jobs_tbl).where(self.jobs_tbl.c.id == job_id).values(status=status)
            )
            return res.rowcount > 0

    @staticmethod
    def _row_to_job(row: Any) -> JobApplication:
        return JobApplication(
            id=int(row.id),
            company=str(row.company),
            role=str(row.role),
            status=str(row.status),
            followup_at=str(row.followup_at),
            reminder_id=int(row.reminder_id) if row.reminder_id is not None else None,
            created_at=str(row.created_at),
        )

    # --- Short Per-Chat Memory (Last 10 messages) ---
    def append_chat_message(self, chat_id: int, role: str, content: str, max_messages: int = 10) -> None:
        created_at = self._now_iso()
        with self.engine.begin() as conn:
            conn.execute(
                self.chat_memory_tbl.insert().values(
                    chat_id=chat_id,
                    role=role,
                    content=content,
                    created_at=created_at,
                )
            )
            keep_ids = (
                select(self.chat_memory_tbl.c.id)
                .where(self.chat_memory_tbl.c.chat_id == chat_id)
                .order_by(self.chat_memory_tbl.c.id.desc())
                .limit(max_messages)
            )
            conn.execute(
                delete(self.chat_memory_tbl)
                .where(self.chat_memory_tbl.c.chat_id == chat_id)
                .where(self.chat_memory_tbl.c.id.notin_(keep_ids))
            )

    def get_chat_history(self, chat_id: int, limit: int = 10) -> list[tuple[str, str]]:
        with self.engine.connect() as conn:
            rows = conn.execute(
                select(self.chat_memory_tbl.c.id, self.chat_memory_tbl.c.role, self.chat_memory_tbl.c.content)
                .where(self.chat_memory_tbl.c.chat_id == chat_id)
                .order_by(self.chat_memory_tbl.c.id.desc())
                .limit(limit)
            ).fetchall()
        return [(str(r.role), str(r.content)) for r in reversed(rows)]

    def clear_chat_history(self, chat_id: int) -> None:
        with self.engine.begin() as conn:
            conn.execute(delete(self.chat_memory_tbl).where(self.chat_memory_tbl.c.chat_id == chat_id))

    # --- Daily Gemini Usage Counter ---
    def record_gemini_usage(self, limit: int, is_voice: bool = False) -> tuple[int, int, bool]:
        """Increment daily request count and return (request_count, voice_count, should_warn_80)."""
        today = self._today_str()
        threshold = max(1, int(limit * 0.8))
        with self.engine.begin() as conn:
            row = conn.execute(
                select(self.daily_usage_tbl).where(self.daily_usage_tbl.c.usage_date == today)
            ).fetchone()
            if row is None:
                req_count = 1
                voice_count = 1 if is_voice else 0
                should_warn = req_count >= threshold
                conn.execute(
                    self.daily_usage_tbl.insert().values(
                        usage_date=today,
                        request_count=req_count,
                        voice_count=voice_count,
                        warned_80=1 if should_warn else 0,
                    )
                )
            else:
                req_count = int(row.request_count) + 1
                voice_count = int(row.voice_count) + (1 if is_voice else 0)
                already_warned = bool(row.warned_80)
                should_warn = req_count >= threshold and not already_warned
                conn.execute(
                    update(self.daily_usage_tbl)
                    .where(self.daily_usage_tbl.c.usage_date == today)
                    .values(
                        request_count=req_count,
                        voice_count=voice_count,
                        warned_80=1 if (already_warned or should_warn) else 0,
                    )
                )
        return req_count, voice_count, should_warn

    def get_today_usage(self) -> tuple[str, int, int]:
        today = self._today_str()
        with self.engine.connect() as conn:
            row = conn.execute(
                select(self.daily_usage_tbl.c.request_count, self.daily_usage_tbl.c.voice_count)
                .where(self.daily_usage_tbl.c.usage_date == today)
            ).fetchone()
        if not row:
            return today, 0, 0
        return today, int(row.request_count), int(row.voice_count)
