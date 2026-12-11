"""Contacts loader, Tamil/English alias lookup, and call/message helpers."""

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


def normalize_phone_digits(phone: str) -> str:
    """Extract digits only for wa.me links."""
    return re.sub(r"\D", "", phone or "")


def format_tappable_phone(phone: str) -> str:
    """Format phone cleanly so Telegram renders it as a tappable phone number."""
    cleaned = re.sub(r"[^\d+]", "", (phone or "").strip())
    return cleaned or phone.strip()


def build_whatsapp_link(phone: str, text: str) -> str:
    """Create a wa.me URL with pre-filled URL-encoded message text."""
    digits = normalize_phone_digits(phone)
    encoded = quote(text, safe="")
    return f"https://wa.me/{digits}?text={encoded}"


class ContactsBook:
    """Loads contacts from contacts.json (or CONTACTS_JSON env var) and resolves aliases."""

    def __init__(self, contacts_path: Path, contacts_json_env: str = "") -> None:
        self.contacts_path = Path(contacts_path)
        self.contacts_json_env = contacts_json_env.strip()

    @property
    def is_configured(self) -> bool:
        return self.contacts_path.exists() or bool(self.contacts_json_env)

    def load_contacts(self) -> list[Contact]:
        if self.contacts_path.exists():
            raw = json.loads(self.contacts_path.read_text(encoding="utf-8"))
        elif self.contacts_json_env:
            raw = json.loads(self.contacts_json_env)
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
            contacts.append(
                Contact(
                    name=str(item["name"]).strip(),
                    aliases=aliases,
                    phone=phone,
                    telegram_id=tg_id,
                )
            )
        return contacts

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
