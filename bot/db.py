"""Database persistence (SQLite locally or PostgreSQL via DATABASE_URL)."""

from __future__ import annotations

import json
import re
import ssl
from dataclasses import dataclass
from datetime import datetime, timedelta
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
    inspect,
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
    nudge_count: int = 0
    completed_at: str | None = None


@dataclass
class JobApplication:
    id: int
    company: str
    role: str
    status: str
    followup_at: str
    reminder_id: int | None
    created_at: str


@dataclass
class PendingMessage:
    id: int
    contact_name: str
    channel: str
    telegram_id: int | None
    phone: str | None
    text: str
    whatsapp_link: str | None
    status: str
    created_at: str


@dataclass
class PendingEmail:
    id: int
    to_email: str
    subject: str
    body: str
    status: str
    created_at: str


@dataclass
class Note:
    id: int
    text: str
    source: str
    created_at: str


@dataclass
class NoteDraft:
    id: int
    text: str
    saved_note_id: int | None
    created_at: str


@dataclass
class Todo:
    id: int
    text: str
    status: str
    created_at: str
    completed_at: str | None = None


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
            Column("nudge_count", Integer, nullable=False, default=0),
            Column("completed_at", String(64), nullable=True),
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
        self.pending_messages_tbl = Table(
            "pending_messages",
            self.metadata,
            Column("id", Integer, primary_key=True, autoincrement=True),
            Column("contact_name", Text, nullable=False),
            Column("channel", String(32), nullable=False),
            Column("telegram_id", BigInteger, nullable=True),
            Column("phone", String(64), nullable=True),
            Column("text", Text, nullable=False),
            Column("whatsapp_link", Text, nullable=True),
            Column("status", String(32), nullable=False, default="pending"),
            Column("created_at", String(64), nullable=False),
        )
        self.pending_emails_tbl = Table(
            "pending_emails",
            self.metadata,
            Column("id", Integer, primary_key=True, autoincrement=True),
            Column("to_email", String(320), nullable=False),
            Column("subject", Text, nullable=False),
            Column("body", Text, nullable=False),
            Column("status", String(32), nullable=False, default="pending"),
            Column("created_at", String(64), nullable=False),
        )
        self.notes_tbl = Table(
            "notes",
            self.metadata,
            Column("id", Integer, primary_key=True, autoincrement=True),
            Column("text", Text, nullable=False),
            Column("source", String(32), nullable=False, default="text"),
            Column("created_at", String(64), nullable=False),
        )
        self.note_drafts_tbl = Table(
            "note_drafts",
            self.metadata,
            Column("id", Integer, primary_key=True, autoincrement=True),
            Column("text", Text, nullable=False),
            Column("saved_note_id", Integer, nullable=True),
            Column("created_at", String(64), nullable=False),
        )
        self.todos_tbl = Table(
            "todos",
            self.metadata,
            Column("id", Integer, primary_key=True, autoincrement=True),
            Column("text", Text, nullable=False),
            Column("status", String(32), nullable=False, default="pending"),
            Column("created_at", String(64), nullable=False),
            Column("completed_at", String(64), nullable=True),
        )
        self.news_cache_tbl = Table(
            "news_cache",
            self.metadata,
            Column("cache_key", String(256), primary_key=True),
            Column("fetched_at", String(64), nullable=False),
            Column("payload_json", Text, nullable=False),
        )
        self.metadata.create_all(self.engine)
        self._run_migrations()

    def _run_migrations(self) -> None:
        """Add new columns safely to existing databases."""
        insp = inspect(self.engine)
        existing_cols = {c["name"] for c in insp.get_columns("reminders")}
        with self.engine.begin() as conn:
            if "nudge_count" not in existing_cols:
                conn.execute(text("ALTER TABLE reminders ADD COLUMN nudge_count INTEGER NOT NULL DEFAULT 0"))
            if "completed_at" not in existing_cols:
                conn.execute(text("ALTER TABLE reminders ADD COLUMN completed_at VARCHAR(64)"))

    def _now_iso(self) -> str:
        return datetime.now(self.tz).isoformat()

    def _today_str(self) -> str:
        return datetime.now(self.tz).strftime("%Y-%m-%d")

    def ping(self) -> None:
        """Lightweight DB connectivity check (also keeps free-tier cloud DB active)."""
        with self.engine.connect() as conn:
            conn.execute(text("SELECT 1"))

    # --- Settings ---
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

    def get_autoconfirm(self) -> bool:
        return self.get_setting("autoconfirm", "off").lower() == "on"

    def set_autoconfirm(self, enabled: bool) -> None:
        self.set_setting("autoconfirm", "on" if enabled else "off")

    def get_news_mode(self, default: str = "tamil") -> str:
        return self.get_setting("news_mode", default)

    def set_news_mode(self, mode: str) -> None:
        self.set_setting("news_mode", mode)

    def get_brief_enabled(self) -> bool:
        return self.get_setting("morning_brief_enabled", "on").lower() == "on"

    def set_brief_enabled(self, enabled: bool) -> None:
        self.set_setting("morning_brief_enabled", "on" if enabled else "off")

    def get_brief_time(self) -> str:
        return self.get_setting("morning_brief_time", "08:00")

    def set_brief_time(self, hhmm: str) -> None:
        self.set_setting("morning_brief_time", hhmm)

    def get_newsbrief_enabled(self) -> bool:
        return self.get_setting("news_brief_enabled", "off").lower() == "on"

    def set_newsbrief_enabled(self, enabled: bool) -> None:
        self.set_setting("news_brief_enabled", "on" if enabled else "off")

    def get_newsbrief_time(self) -> str:
        return self.get_setting("news_brief_time", "08:00")

    def set_newsbrief_time(self, hhmm: str) -> None:
        self.set_setting("news_brief_time", hhmm)

    def get_pending_time_edit(self) -> int | None:
        raw = self.get_setting("pending_reminder_time_edit", "").strip()
        if not raw:
            return None
        try:
            return int(raw)
        except ValueError:
            return None

    def set_pending_time_edit(self, reminder_id: int | None) -> None:
        self.set_setting("pending_reminder_time_edit", str(reminder_id) if reminder_id is not None else "")

    def get_pending_email_flow(self) -> dict[str, Any] | None:
        raw = self.get_setting("pending_email_flow", "").strip()
        if not raw:
            return None
        try:
            data = json.loads(raw)
            return data if isinstance(data, dict) else None
        except Exception:
            return None

    def set_pending_email_flow(self, flow: dict[str, Any] | None) -> None:
        self.set_setting("pending_email_flow", json.dumps(flow, ensure_ascii=False) if flow else "")

    # --- Reminders ---
    def create_reminder(
        self,
        text: str,
        category: str,
        trigger_at: str,
        recurrence: str = "none",
        job_id: str | None = None,
        status: str = "pending",
    ) -> Reminder:
        created_at = self._now_iso()
        with self.engine.begin() as conn:
            res = conn.execute(
                self.reminders_tbl.insert().values(
                    text=text,
                    category=category,
                    trigger_at=trigger_at,
                    recurrence=recurrence,
                    status=status,
                    job_id=job_id,
                    created_at=created_at,
                    nudge_count=0,
                    completed_at=None,
                )
            )
            reminder_id = int(res.inserted_primary_key[0])
            row = conn.execute(
                select(self.reminders_tbl).where(self.reminders_tbl.c.id == reminder_id)
            ).fetchone()
        return self._row_to_reminder(row)

    def update_reminder_job(
        self,
        reminder_id: int,
        job_id: str | None,
        trigger_at: str | None = None,
        status: str = "pending",
    ) -> None:
        values: dict[str, Any] = {"job_id": job_id, "status": status}
        if trigger_at is not None:
            values["trigger_at"] = trigger_at
        with self.engine.begin() as conn:
            conn.execute(
                update(self.reminders_tbl)
                .where(self.reminders_tbl.c.id == reminder_id)
                .values(**values)
            )

    def set_reminder_nudge_count(self, reminder_id: int, nudge_count: int) -> None:
        with self.engine.begin() as conn:
            conn.execute(
                update(self.reminders_tbl)
                .where(self.reminders_tbl.c.id == reminder_id)
                .values(nudge_count=nudge_count)
            )

    def get_reminder(self, reminder_id: int) -> Reminder | None:
        with self.engine.connect() as conn:
            row = conn.execute(
                select(self.reminders_tbl).where(self.reminders_tbl.c.id == reminder_id)
            ).fetchone()
        return self._row_to_reminder(row) if row else None

    def list_reminders(
        self,
        category: str | None = None,
        include_done: bool = False,
        include_unconfirmed: bool = False,
    ) -> list[Reminder]:
        stmt = select(self.reminders_tbl)
        if not include_done:
            if include_unconfirmed:
                stmt = stmt.where(self.reminders_tbl.c.status.in_(["pending", "awaiting_confirm"]))
            else:
                stmt = stmt.where(self.reminders_tbl.c.status == "pending")
        elif not include_unconfirmed:
            stmt = stmt.where(self.reminders_tbl.c.status != "awaiting_confirm")

        if category:
            stmt = stmt.where(self.reminders_tbl.c.category == category)
        stmt = stmt.order_by(self.reminders_tbl.c.trigger_at.asc(), self.reminders_tbl.c.id.asc())
        with self.engine.connect() as conn:
            rows = conn.execute(stmt).fetchall()
        return [self._row_to_reminder(r) for r in rows]

    def list_completed_reminders_since(self, since_dt: datetime) -> list[Reminder]:
        stmt = (
            select(self.reminders_tbl)
            .where(self.reminders_tbl.c.status == "done")
            .order_by(self.reminders_tbl.c.completed_at.desc(), self.reminders_tbl.c.id.desc())
        )
        with self.engine.connect() as conn:
            rows = conn.execute(stmt).fetchall()
        out: list[Reminder] = []
        for r in rows:
            rem = self._row_to_reminder(r)
            ts = rem.completed_at or rem.created_at
            try:
                dt = datetime.fromisoformat(ts).astimezone(self.tz)
            except ValueError:
                continue
            if dt >= since_dt:
                out.append(rem)
        return out

    def mark_reminder_done(self, reminder_id: int) -> bool:
        now_iso = self._now_iso()
        with self.engine.begin() as conn:
            res = conn.execute(
                update(self.reminders_tbl)
                .where(self.reminders_tbl.c.id == reminder_id)
                .values(status="done", nudge_count=0, completed_at=now_iso)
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
            nudge_count=int(getattr(row, "nudge_count", 0) or 0),
            completed_at=getattr(row, "completed_at", None),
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

    def list_pending_jobs(self) -> list[JobApplication]:
        closed_statuses = {"rejected", "withdrawn", "closed", "done", "accepted", "declined"}
        return [j for j in self.list_jobs() if j.status.strip().lower() not in closed_statuses]

    def list_jobs_due_between(self, start_dt: datetime, end_dt: datetime) -> list[JobApplication]:
        out: list[JobApplication] = []
        for job in self.list_pending_jobs():
            try:
                dt = datetime.fromisoformat(job.followup_at).astimezone(self.tz)
            except ValueError:
                continue
            if start_dt <= dt <= end_dt:
                out.append(job)
        return out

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

    # --- Pending Outbound Contact Messages ---
    def create_pending_message(
        self,
        contact_name: str,
        channel: str,
        text: str,
        telegram_id: int | None = None,
        phone: str | None = None,
        whatsapp_link: str | None = None,
    ) -> PendingMessage:
        created_at = self._now_iso()
        with self.engine.begin() as conn:
            res = conn.execute(
                self.pending_messages_tbl.insert().values(
                    contact_name=contact_name,
                    channel=channel,
                    telegram_id=telegram_id,
                    phone=phone,
                    text=text,
                    whatsapp_link=whatsapp_link,
                    status="pending",
                    created_at=created_at,
                )
            )
            msg_id = int(res.inserted_primary_key[0])
            row = conn.execute(
                select(self.pending_messages_tbl).where(self.pending_messages_tbl.c.id == msg_id)
            ).fetchone()
        return self._row_to_pending_message(row)

    def get_pending_message(self, msg_id: int) -> PendingMessage | None:
        with self.engine.connect() as conn:
            row = conn.execute(
                select(self.pending_messages_tbl).where(self.pending_messages_tbl.c.id == msg_id)
            ).fetchone()
        return self._row_to_pending_message(row) if row else None

    def update_pending_message_status(self, msg_id: int, status: str, channel: str | None = None) -> None:
        values: dict[str, Any] = {"status": status}
        if channel is not None:
            values["channel"] = channel
        with self.engine.begin() as conn:
            conn.execute(
                update(self.pending_messages_tbl)
                .where(self.pending_messages_tbl.c.id == msg_id)
                .values(**values)
            )

    @staticmethod
    def _row_to_pending_message(row: Any) -> PendingMessage:
        return PendingMessage(
            id=int(row.id),
            contact_name=str(row.contact_name),
            channel=str(row.channel),
            telegram_id=int(row.telegram_id) if row.telegram_id is not None else None,
            phone=row.phone,
            text=str(row.text),
            whatsapp_link=row.whatsapp_link,
            status=str(row.status),
            created_at=str(row.created_at),
        )

    # --- Pending Outbound Emails ---
    def create_pending_email(self, to_email: str, subject: str, body: str) -> PendingEmail:
        created_at = self._now_iso()
        with self.engine.begin() as conn:
            res = conn.execute(
                self.pending_emails_tbl.insert().values(
                    to_email=to_email.strip(),
                    subject=subject.strip(),
                    body=body.strip(),
                    status="pending",
                    created_at=created_at,
                )
            )
            email_id = int(res.inserted_primary_key[0])
            row = conn.execute(
                select(self.pending_emails_tbl).where(self.pending_emails_tbl.c.id == email_id)
            ).fetchone()
        return self._row_to_pending_email(row)

    def get_pending_email(self, email_id: int) -> PendingEmail | None:
        with self.engine.connect() as conn:
            row = conn.execute(
                select(self.pending_emails_tbl).where(self.pending_emails_tbl.c.id == email_id)
            ).fetchone()
        return self._row_to_pending_email(row) if row else None

    def update_pending_email_status(self, email_id: int, status: str) -> None:
        with self.engine.begin() as conn:
            conn.execute(
                update(self.pending_emails_tbl)
                .where(self.pending_emails_tbl.c.id == email_id)
                .values(status=status)
            )

    @staticmethod
    def _row_to_pending_email(row: Any) -> PendingEmail:
        return PendingEmail(
            id=int(row.id),
            to_email=str(row.to_email),
            subject=str(row.subject),
            body=str(row.body),
            status=str(row.status),
            created_at=str(row.created_at),
        )

    # --- Notes & Voice Note Drafts ---
    def create_note(self, text: str, source: str = "text") -> Note:
        created_at = self._now_iso()
        with self.engine.begin() as conn:
            res = conn.execute(
                self.notes_tbl.insert().values(text=text.strip(), source=source, created_at=created_at)
            )
            note_id = int(res.inserted_primary_key[0])
            row = conn.execute(select(self.notes_tbl).where(self.notes_tbl.c.id == note_id)).fetchone()
        return self._row_to_note(row)

    def list_notes(self, limit: int = 10) -> list[Note]:
        stmt = select(self.notes_tbl).order_by(self.notes_tbl.c.id.desc()).limit(limit)
        with self.engine.connect() as conn:
            rows = conn.execute(stmt).fetchall()
        return [self._row_to_note(r) for r in rows]

    def list_all_notes(self) -> list[Note]:
        stmt = select(self.notes_tbl).order_by(self.notes_tbl.c.id.asc())
        with self.engine.connect() as conn:
            rows = conn.execute(stmt).fetchall()
        return [self._row_to_note(r) for r in rows]

    def search_notes(self, keyword: str, limit: int = 15) -> list[Note]:
        q = keyword.strip().casefold()
        if not q:
            return []
        stmt = select(self.notes_tbl).order_by(self.notes_tbl.c.id.desc())
        with self.engine.connect() as conn:
            rows = conn.execute(stmt).fetchall()
        matches = [self._row_to_note(r) for r in rows if q in str(r.text).casefold()]
        return matches[:limit]

    def create_note_draft(self, text: str) -> NoteDraft:
        created_at = self._now_iso()
        with self.engine.begin() as conn:
            res = conn.execute(
                self.note_drafts_tbl.insert().values(text=text.strip(), saved_note_id=None, created_at=created_at)
            )
            draft_id = int(res.inserted_primary_key[0])
            row = conn.execute(
                select(self.note_drafts_tbl).where(self.note_drafts_tbl.c.id == draft_id)
            ).fetchone()
        return NoteDraft(
            id=int(row.id),
            text=str(row.text),
            saved_note_id=int(row.saved_note_id) if row.saved_note_id is not None else None,
            created_at=str(row.created_at),
        )

    def get_note_draft(self, draft_id: int) -> NoteDraft | None:
        with self.engine.connect() as conn:
            row = conn.execute(
                select(self.note_drafts_tbl).where(self.note_drafts_tbl.c.id == draft_id)
            ).fetchone()
        if not row:
            return None
        return NoteDraft(
            id=int(row.id),
            text=str(row.text),
            saved_note_id=int(row.saved_note_id) if row.saved_note_id is not None else None,
            created_at=str(row.created_at),
        )

    def mark_note_draft_saved(self, draft_id: int, note_id: int) -> None:
        with self.engine.begin() as conn:
            conn.execute(
                update(self.note_drafts_tbl)
                .where(self.note_drafts_tbl.c.id == draft_id)
                .values(saved_note_id=note_id)
            )

    @staticmethod
    def _row_to_note(row: Any) -> Note:
        return Note(
            id=int(row.id),
            text=str(row.text),
            source=str(row.source),
            created_at=str(row.created_at),
        )

    # --- Untimed Tasks (Todos) ---
    def create_todo(self, text: str) -> Todo:
        created_at = self._now_iso()
        with self.engine.begin() as conn:
            res = conn.execute(
                self.todos_tbl.insert().values(
                    text=text.strip(),
                    status="pending",
                    created_at=created_at,
                    completed_at=None,
                )
            )
            todo_id = int(res.inserted_primary_key[0])
            row = conn.execute(select(self.todos_tbl).where(self.todos_tbl.c.id == todo_id)).fetchone()
        return self._row_to_todo(row)

    def list_todos(self, include_done: bool = False) -> list[Todo]:
        stmt = select(self.todos_tbl)
        if not include_done:
            stmt = stmt.where(self.todos_tbl.c.status == "pending")
        stmt = stmt.order_by(self.todos_tbl.c.id.asc())
        with self.engine.connect() as conn:
            rows = conn.execute(stmt).fetchall()
        return [self._row_to_todo(r) for r in rows]

    def mark_todo_done(self, todo_id: int) -> Todo | None:
        now_iso = self._now_iso()
        with self.engine.begin() as conn:
            res = conn.execute(
                update(self.todos_tbl)
                .where(self.todos_tbl.c.id == todo_id)
                .values(status="done", completed_at=now_iso)
            )
            if res.rowcount == 0:
                return None
            row = conn.execute(select(self.todos_tbl).where(self.todos_tbl.c.id == todo_id)).fetchone()
        return self._row_to_todo(row)

    def list_completed_todos_since(self, since_dt: datetime) -> list[Todo]:
        stmt = (
            select(self.todos_tbl)
            .where(self.todos_tbl.c.status == "done")
            .order_by(self.todos_tbl.c.completed_at.desc(), self.todos_tbl.c.id.desc())
        )
        with self.engine.connect() as conn:
            rows = conn.execute(stmt).fetchall()
        out: list[Todo] = []
        for r in rows:
            td = self._row_to_todo(r)
            ts = td.completed_at or td.created_at
            try:
                dt = datetime.fromisoformat(ts).astimezone(self.tz)
            except ValueError:
                continue
            if dt >= since_dt:
                out.append(td)
        return out

    @staticmethod
    def _row_to_todo(row: Any) -> Todo:
        return Todo(
            id=int(row.id),
            text=str(row.text),
            status=str(row.status),
            created_at=str(row.created_at),
            completed_at=row.completed_at,
        )

    # --- 15-Minute News Cache ---
    def get_news_cache(self, cache_key: str, max_age_seconds: int = 900) -> Any | None:
        with self.engine.connect() as conn:
            row = conn.execute(
                select(self.news_cache_tbl).where(self.news_cache_tbl.c.cache_key == cache_key)
            ).fetchone()
        if not row:
            return None
        try:
            fetched_dt = datetime.fromisoformat(str(row.fetched_at)).astimezone(self.tz)
        except ValueError:
            return None
        age = (datetime.now(self.tz) - fetched_dt).total_seconds()
        if age > max_age_seconds:
            return None
        return json.loads(str(row.payload_json))

    def set_news_cache(self, cache_key: str, payload: Any) -> None:
        fetched_at = self._now_iso()
        encoded = json.dumps(payload, ensure_ascii=False)
        with self.engine.begin() as conn:
            existing = conn.execute(
                select(self.news_cache_tbl.c.cache_key).where(self.news_cache_tbl.c.cache_key == cache_key)
            ).fetchone()
            if existing:
                conn.execute(
                    update(self.news_cache_tbl)
                    .where(self.news_cache_tbl.c.cache_key == cache_key)
                    .values(fetched_at=fetched_at, payload_json=encoded)
                )
            else:
                conn.execute(
                    self.news_cache_tbl.insert().values(
                        cache_key=cache_key,
                        fetched_at=fetched_at,
                        payload_json=encoded,
                    )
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
