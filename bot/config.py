"""Application configuration and secure logging setup."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path
from zoneinfo import ZoneInfo

from dotenv import load_dotenv

VALID_MODES = ("tamil", "tanglish", "english")
VALID_REMINDER_CATEGORIES = ("job", "work", "personal")
VALID_RECURRENCES = ("none", "daily", "weekly", "weekdays")


class SecretRedactingFilter(logging.Filter):
    """Redacts configured secret tokens from all log messages and arguments."""

    def __init__(self, secrets: list[str]) -> None:
        super().__init__()
        self._secrets = [s for s in secrets if s and len(s) >= 6]

    def _redact(self, text: str) -> str:
        for secret in self._secrets:
            if secret in text:
                text = text.replace(secret, "[REDACTED]")
        return text

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, str):
            record.msg = self._redact(record.msg)
        if record.args:
            if isinstance(record.args, tuple):
                record.args = tuple(
                    self._redact(a) if isinstance(a, str) else a
                    for a in record.args
                )
            elif isinstance(record.args, dict):
                record.args = {
                    k: self._redact(v) if isinstance(v, str) else v
                    for k, v in record.args.items()
                }
        return True


@dataclass(frozen=True)
class Settings:
    """Runtime settings loaded from environment variables."""

    telegram_bot_token: str
    telegram_chat_id: int
    gemini_api_key: str
    gemini_model: str
    timezone_name: str
    max_voice_seconds: int
    default_mode: str
    daily_usage_limit: int
    database_path: Path
    scheduler_db_path: Path
    vocab_file: Path
    contacts_file: Path
    google_credentials_file: Path
    google_token_file: Path
    database_url: str = ""
    port: int | None = None
    contacts_json_env: str = ""
    google_credentials_json_env: str = ""
    google_token_json_env: str = ""
    feeds_file: Path = Path("feeds.json")
    company_watchlist_env: str = ""
    use_search_grounding: bool = False
    default_news_mode: str = "tamil"
    gemini_transcribe_model: str = "gemini-3.5-flash"
    gemini_image_model: str = ""
    gemini_timeout_seconds: float = 35.0
    smtp_host: str = "smtp.gmail.com"
    smtp_port: int = 587
    smtp_user: str = ""
    smtp_password: str = ""
    smtp_from_email: str = ""
    smtp_from_name: str = "AK Assistant"
    youtube_cookies_txt: str = ""
    instagram_cookies_txt: str = ""
    ytdlp_cookies_txt: str = ""
    ytdlp_cookies_file: str = ""
    ytdlp_force_ipv4: bool = True

    @property
    def tz(self) -> ZoneInfo:
        return ZoneInfo(self.timezone_name)


def load_settings(env_path: str | Path | None = None, require_secrets: bool = True) -> Settings:
    """Load settings from .env and environment variables."""
    load_dotenv(dotenv_path=env_path, override=False)

    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id_raw = os.getenv("TELEGRAM_CHAT_ID", "").strip()
    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()

    if require_secrets:
        missing = []
        if not token:
            missing.append("TELEGRAM_BOT_TOKEN")
        if not chat_id_raw:
            missing.append("TELEGRAM_CHAT_ID")
        if not gemini_key:
            missing.append("GEMINI_API_KEY")
        if missing:
            raise ValueError(f"Missing required environment variables: {', '.join(missing)}")

    try:
        chat_id = int(chat_id_raw) if chat_id_raw else 0
    except ValueError as exc:
        raise ValueError("TELEGRAM_CHAT_ID must be an integer") from exc

    default_mode = os.getenv("DEFAULT_TRANSCRIPTION_MODE", "tamil").strip().lower()
    if default_mode not in VALID_MODES:
        default_mode = "tamil"

    port_raw = os.getenv("PORT", "").strip()
    port = int(port_raw) if port_raw else None

    default_news_mode = os.getenv("DEFAULT_NEWS_MODE", "tamil").strip().lower()
    if default_news_mode not in VALID_MODES:
        default_news_mode = "tamil"

    grounding_raw = os.getenv("USE_SEARCH_GROUNDING", "false").strip().lower()
    use_search_grounding = grounding_raw in ("1", "true", "yes", "on")

    force_ipv4_raw = os.getenv("YTDLP_FORCE_IPV4", "true").strip().lower()
    ytdlp_force_ipv4 = force_ipv4_raw not in ("0", "false", "no", "off")

    return Settings(
        telegram_bot_token=token,
        telegram_chat_id=chat_id,
        gemini_api_key=gemini_key,
        gemini_model=os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip() or "gemini-3.5-flash-lite",
        timezone_name=os.getenv("TIMEZONE", "Asia/Kolkata").strip() or "Asia/Kolkata",
        max_voice_seconds=int(os.getenv("MAX_VOICE_SECONDS", "300")),
        default_mode=default_mode,
        daily_usage_limit=max(1, int(os.getenv("DAILY_USAGE_LIMIT", "250"))),
        database_path=Path(os.getenv("DATABASE_PATH", "data/assistant.db")),
        scheduler_db_path=Path(os.getenv("SCHEDULER_DB_PATH", "data/scheduler.db")),
        vocab_file=Path(os.getenv("VOCAB_FILE", "vocab.txt")),
        contacts_file=Path(os.getenv("CONTACTS_FILE", "contacts.json")),
        google_credentials_file=Path(os.getenv("GOOGLE_CREDENTIALS_FILE", "credentials.json")),
        google_token_file=Path(os.getenv("GOOGLE_TOKEN_FILE", "token.json")),
        database_url=os.getenv("DATABASE_URL", "").strip(),
        port=port,
        contacts_json_env=os.getenv("CONTACTS_JSON", "").strip(),
        google_credentials_json_env=os.getenv("GOOGLE_CREDENTIALS_JSON", "").strip(),
        google_token_json_env=os.getenv("GOOGLE_TOKEN_JSON", "").strip(),
        feeds_file=Path(os.getenv("FEEDS_FILE", "feeds.json")),
        company_watchlist_env=os.getenv("COMPANY_WATCHLIST", "").strip(),
        use_search_grounding=use_search_grounding,
        default_news_mode=default_news_mode,
        gemini_transcribe_model=(
            os.getenv("GEMINI_TRANSCRIBE_MODEL", "gemini-3.5-flash").strip() or "gemini-3.5-flash"
        ),
        gemini_image_model=os.getenv("GEMINI_IMAGE_MODEL", "").strip(),
        gemini_timeout_seconds=max(5.0, float(os.getenv("GEMINI_TIMEOUT_SECONDS", "35"))),
        smtp_host=os.getenv("SMTP_HOST", "smtp.gmail.com").strip() or "smtp.gmail.com",
        smtp_port=int(os.getenv("SMTP_PORT", "587").strip() or "587"),
        smtp_user=os.getenv("SMTP_USER", "").strip(),
        smtp_password=os.getenv("SMTP_PASSWORD", "").strip(),
        smtp_from_email=os.getenv("SMTP_FROM_EMAIL", "").strip(),
        smtp_from_name=os.getenv("SMTP_FROM_NAME", "AK Assistant").strip() or "AK Assistant",
        youtube_cookies_txt=os.getenv("YOUTUBE_COOKIES_TXT", "").strip(),
        instagram_cookies_txt=os.getenv("INSTAGRAM_COOKIES_TXT", "").strip(),
        ytdlp_cookies_txt=os.getenv("YTDLP_COOKIES_TXT", "").strip(),
        ytdlp_cookies_file=os.getenv("YTDLP_COOKIES_FILE", "").strip(),
        ytdlp_force_ipv4=ytdlp_force_ipv4,
    )


def configure_logging(secrets: list[str] | None = None, level: int = logging.INFO) -> None:
    """Configure root logging with secret redaction and quiet HTTP client logs."""
    logging.basicConfig(
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        level=level,
    )
    # Prevent httpx/httpcore from logging Telegram API URLs containing bot tokens
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    logging.getLogger("httpx2").setLevel(logging.WARNING)
    logging.getLogger("httpcore2").setLevel(logging.WARNING)
    logging.getLogger("apscheduler").setLevel(logging.INFO)

    redactor = SecretRedactingFilter(secrets or [])
    root = logging.getLogger()
    for handler in root.handlers:
        handler.addFilter(redactor)


_VOCAB_CACHE: dict[str, tuple[int, int, list[str]]] = {}


def load_vocab(vocab_path: Path) -> list[str]:
    """Read custom vocabulary terms from vocab.txt, cached by mtime and size."""
    if not vocab_path.exists():
        return []
    stat = vocab_path.stat()
    key = str(vocab_path.resolve())
    cached = _VOCAB_CACHE.get(key)
    if cached is not None and cached[0] == stat.st_mtime_ns and cached[1] == stat.st_size:
        return cached[2]
    terms: list[str] = []
    for line in vocab_path.read_text(encoding="utf-8").splitlines():
        cleaned = line.strip()
        if cleaned and not cleaned.startswith("#"):
            terms.append(cleaned)
    _VOCAB_CACHE[key] = (stat.st_mtime_ns, stat.st_size, terms)
    return terms
