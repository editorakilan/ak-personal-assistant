"""Contacts loader, Tamil/English alias lookup, and universal call/message helpers."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import quote


@dataclass(frozen=True)
class Contact:
    name: str
    aliases: list[str]
    phone: str | None = None
    telegram_id: int | None = None
    email: str | None = None


def normalize_phone_digits(phone: str) -> str:
    """Extract digits only for wa.me links."""
    return re.sub(r"\D", "", phone or "")


def format_tappable_phone(phone: str) -> str:
    """Format phone cleanly so Telegram renders it as a tappable phone number."""
    cleaned = re.sub(r"[^\d+]", "", (phone or "").strip())
    return cleaned or phone.strip()


def is_phone_input(value: str) -> bool:
    """Return True if value looks like a phone number (e.g. +919876543210 or 9876543210)."""
    cleaned = (value or "").strip()
    if not cleaned or "@" in cleaned:
        return False
    if not re.match(r"^[\+\d\s\-\(\)]+$", cleaned):
        return False
    digits = normalize_phone_digits(cleaned)
    return 7 <= len(digits) <= 15


def normalize_phone_for_whatsapp(phone: str, default_country_code: str = "91") -> str:
    """Normalize a phone string into international digits for wa.me."""
    stripped = (phone or "").strip()
    digits = normalize_phone_digits(stripped)
    if stripped.startswith("00") and len(digits) > 2:
        digits = digits[2:]
    elif not stripped.startswith("+") and len(digits) == 10 and default_country_code and digits[0] in "6789":
        digits = f"{default_country_code}{digits}"
    return digits


def build_whatsapp_link(phone: str, text: str) -> str:
    """Create a wa.me URL with pre-filled URL-encoded message text."""
    digits = normalize_phone_for_whatsapp(phone)
    encoded = quote(text, safe="")
    return f"https://wa.me/{digits}?text={encoded}"


def build_whatsapp_share_link(text: str) -> str:
    """Create a wa.me share URL where the user can pick any WhatsApp recipient."""
    encoded = quote(text, safe="")
    return f"https://wa.me/?text={encoded}"


def build_telegram_username_link(username: str, text: str = "") -> str:
    """Create a t.me link for a Telegram @username."""
    handle = username.strip().lstrip("@")
    if text:
        return f"https://t.me/{handle}?text={quote(text, safe='')}"
    return f"https://t.me/{handle}"


def build_telegram_share_link(text: str) -> str:
    """Create a Telegram share picker URL so the user can forward to any chat."""
    encoded = quote(text, safe="")
    return f"https://t.me/share/url?url=%20&text={encoded}"


class ContactsBook:
    """Loads contacts from contacts.json (or CONTACTS_JSON env var) and resolves aliases."""

    def __init__(self, contacts_path: Path, contacts_json_env: str = "") -> None:
        self.contacts_path = Path(contacts_path)
        self.contacts_json_env = contacts_json_env.strip()
        self._cache_key: tuple[int, int] | None = None
        self._cached_contacts: list[Contact] | None = None

    @property
    def is_configured(self) -> bool:
        return self.contacts_path.exists() or bool(self.contacts_json_env)

    def load_contacts(self) -> list[Contact]:
        if self.contacts_path.exists():
            stat = self.contacts_path.stat()
            cache_key = (stat.st_mtime_ns, stat.st_size)
            if self._cached_contacts is not None and self._cache_key == cache_key:
                return self._cached_contacts
            raw = json.loads(self.contacts_path.read_text(encoding="utf-8"))
        elif self.contacts_json_env:
            if self._cached_contacts is not None and self._cache_key == (-1, len(self.contacts_json_env)):
                return self._cached_contacts
            raw = json.loads(self.contacts_json_env)
            cache_key = (-1, len(self.contacts_json_env))
        else:
            return []

        contacts: list[Contact] = []
        for item in raw:
            if not isinstance(item, dict) or not item.get("name"):
                continue
            tg_raw = item.get("telegram_id")
            tg_id = int(tg_raw) if tg_raw not in (None, "") else None
            aliases = [str(a).strip() for a in (item.get("aliases") or []) if str(a).strip()]
            phone = str(item["phone"]).strip() if item.get("phone") else None
            email = str(item["email"]).strip() if item.get("email") else None
            contacts.append(
                Contact(
                    name=str(item["name"]).strip(),
                    aliases=aliases,
                    phone=phone,
                    telegram_id=tg_id,
                    email=email,
                )
            )
        self._cache_key = cache_key
        self._cached_contacts = contacts
        return contacts

    def save_contact(
        self,
        name: str,
        phone: str | None = None,
        telegram_id: int | None = None,
        email: str | None = None,
        aliases: list[str] | None = None,
    ) -> Contact:
        """Add or update a contact in contacts.json."""
        clean_name = name.strip()
        existing_raw: list[dict[str, Any]] = []
        if self.contacts_path.exists():
            try:
                loaded = json.loads(self.contacts_path.read_text(encoding="utf-8"))
                if isinstance(loaded, list):
                    existing_raw = loaded
            except Exception:
                existing_raw = []

        target_cf = clean_name.casefold()
        updated_entry: dict[str, Any] | None = None
        for entry in existing_raw:
            if not isinstance(entry, dict):
                continue
            if str(entry.get("name", "")).strip().casefold() == target_cf:
                if phone:
                    entry["phone"] = phone.strip()
                if telegram_id is not None:
                    entry["telegram_id"] = int(telegram_id)
                if email:
                    entry["email"] = email.strip()
                if aliases:
                    cur_aliases = list(entry.get("aliases") or [])
                    for al in aliases:
                        if al.strip() and al.strip() not in cur_aliases:
                            cur_aliases.append(al.strip())
                    entry["aliases"] = cur_aliases
                updated_entry = entry
                break

        if updated_entry is None:
            updated_entry = {
                "name": clean_name,
                "aliases": [a.strip() for a in (aliases or []) if a.strip()],
                "phone": phone.strip() if phone else None,
                "telegram_id": int(telegram_id) if telegram_id is not None else None,
                "email": email.strip() if email else None,
            }
            existing_raw.append(updated_entry)

        self.contacts_path.parent.mkdir(parents=True, exist_ok=True)
        self.contacts_path.write_text(
            json.dumps(existing_raw, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        self._cache_key = None
        self._cached_contacts = None
        return Contact(
            name=str(updated_entry["name"]),
            aliases=list(updated_entry.get("aliases") or []),
            phone=updated_entry.get("phone"),
            telegram_id=updated_entry.get("telegram_id"),
            email=updated_entry.get("email"),
        )

    def find_contact(self, query: str) -> Contact | None:
        q = query.strip().casefold()
        if not q:
            return None
        contacts = self.load_contacts()

        # Pass 1: exact match on name or any alias
        for c in contacts:
            candidates = [c.name, *c.aliases]
            if any(cand.casefold() == q for cand in candidates):
                return c

        # Pass 2: substring match on name or any alias
        for c in contacts:
            candidates = [c.name, *c.aliases]
            if any(q in cand.casefold() or cand.casefold() in q for cand in candidates):
                return c
        return None


async def send_contact_message(
    book: ContactsBook,
    name: str,
    text: str,
    bot: Any | None = None,
) -> dict[str, Any]:
    """Send directly on Telegram if telegram_id exists, otherwise return wa.me link."""
    if not book.is_configured:
        return {
            "ok": False,
            "error": (
                f"{book.contacts_path.name} not found (and CONTACTS_JSON is not set). "
                f"Copy contacts.example.json to {book.contacts_path.name} first."
            ),
        }

    contact = book.find_contact(name)
    if contact is None:
        return {"ok": False, "error": f"No contact found matching '{name}'."}

    if contact.telegram_id is not None and bot is not None:
        try:
            await bot.send_message(chat_id=contact.telegram_id, text=text)
            return {
                "ok": True,
                "channel": "telegram",
                "contact": contact.name,
                "telegram_id": contact.telegram_id,
                "message": text,
            }
        except Exception as exc:
            if contact.phone:
                link = build_whatsapp_link(contact.phone, text)
                return {
                    "ok": True,
                    "channel": "whatsapp_fallback",
                    "contact": contact.name,
                    "telegram_error": str(exc),
                    "whatsapp_link": link,
                }
            return {"ok": False, "error": f"Telegram send failed: {exc}"}

    if contact.phone:
        link = build_whatsapp_link(contact.phone, text)
        return {
            "ok": True,
            "channel": "whatsapp_link",
            "contact": contact.name,
            "whatsapp_link": link,
        }

    return {"ok": False, "error": f"Contact '{contact.name}' has neither telegram_id nor phone."}
