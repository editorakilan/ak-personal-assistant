"""Direct SMTP email sending service (Gmail App Password or any standard SMTP)."""

from __future__ import annotations

import asyncio
import re
import smtplib
from email.message import EmailMessage
from email.utils import formataddr
from typing import Any

EMAIL_RE = re.compile(r"^[A-Za-z0-9.!#$%&'*+/=?^_`{|}~-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+$")


def is_valid_email(value: str) -> bool:
    """Return True if value looks like a valid email address."""
    return bool(EMAIL_RE.match((value or "").strip()))


class EmailService:
    """Sends plain UTF-8 emails via SMTP (STARTTLS on 587 or SSL on 465)."""

    def __init__(
        self,
        smtp_host: str = "smtp.gmail.com",
        smtp_port: int = 587,
        smtp_user: str = "",
        smtp_password: str = "",
        from_email: str = "",
        from_name: str = "AK Assistant",
    ) -> None:
        self.smtp_host = (smtp_host or "smtp.gmail.com").strip()
        self.smtp_port = int(smtp_port or 587)
        self.smtp_user = (smtp_user or "").strip()
        self.smtp_password = (smtp_password or "").strip()
        self.from_email = (from_email or self.smtp_user).strip()
        self.from_name = (from_name or "AK Assistant").strip()

    @property
    def is_configured(self) -> bool:
        return bool(self.smtp_host and self.smtp_user and self.smtp_password)

    def _send_sync(self, to_email: str, subject: str, body: str) -> dict[str, Any]:
        recipient = (to_email or "").strip()
        if not is_valid_email(recipient):
            return {"ok": False, "error": f"Invalid recipient email address: '{to_email}'."}

        if not self.is_configured:
            return {
                "ok": False,
                "error": (
                    "Email (SMTP) is not configured yet. Set SMTP_USER and SMTP_PASSWORD "
                    "(e.g. Gmail address + 16-char Google App Password) in .env and restart the bot."
                ),
            }

        clean_subject = (subject or "").strip() or "Message from AK Assistant"
        clean_body = (body or "").strip()
        if not clean_body:
            return {"ok": False, "error": "Email body cannot be empty."}

        msg = EmailMessage()
        sender = self.from_email or self.smtp_user
        msg["From"] = formataddr((self.from_name, sender)) if self.from_name else sender
        msg["To"] = recipient
        msg["Subject"] = clean_subject
        msg.set_content(clean_body, charset="utf-8")

        try:
            if self.smtp_port == 465:
                with smtplib.SMTP_SSL(self.smtp_host, self.smtp_port, timeout=20) as server:
                    server.login(self.smtp_user, self.smtp_password)
                    server.send_message(msg)
            else:
                with smtplib.SMTP(self.smtp_host, self.smtp_port, timeout=20) as server:
                    server.ehlo()
                    server.starttls()
                    server.ehlo()
                    server.login(self.smtp_user, self.smtp_password)
                    server.send_message(msg)
        except smtplib.SMTPAuthenticationError:
            return {
                "ok": False,
                "error": (
                    "SMTP authentication failed. For Gmail, enable 2-Step Verification and use a "
                    "16-character Google App Password as SMTP_PASSWORD."
                ),
            }
        except Exception as exc:
            return {"ok": False, "error": f"Failed to send email: {exc}"}

        return {
            "ok": True,
            "to_email": recipient,
            "subject": clean_subject,
            "from_email": sender,
        }

    async def send_email(self, to_email: str, subject: str, body: str) -> dict[str, Any]:
        """Send an email asynchronously off the event loop."""
        return await asyncio.to_thread(self._send_sync, to_email, subject, body)
