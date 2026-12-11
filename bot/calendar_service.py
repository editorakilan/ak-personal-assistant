"""Google Calendar API (free OAuth) and zero-cost booking search links."""

from __future__ import annotations

import asyncio
import json
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any
from urllib.parse import quote_plus
from zoneinfo import ZoneInfo

from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build

SCOPES = ["https://www.googleapis.com/auth/calendar.events"]


def run_calendar_oauth_flow(credentials_file: Path, token_file: Path) -> Credentials:
    """Interactive local OAuth flow to generate token.json for Google Calendar."""
    if not credentials_file.exists():
        raise FileNotFoundError(
            f"Google OAuth credentials file not found at {credentials_file}. "
            "Download OAuth Desktop Client JSON from Google Cloud Console."
        )
    flow = InstalledAppFlow.from_client_secrets_file(str(credentials_file), SCOPES)
    creds = flow.run_local_server(port=0)
    token_file.write_text(creds.to_json(), encoding="utf-8")
    return creds


class CalendarService:
    """Creates events in Google Calendar using stored OAuth credentials."""

    def __init__(
        self,
        credentials_file: Path,
        token_file: Path,
        tz: ZoneInfo,
        timezone_name: str = "Asia/Kolkata",
        credentials_json_env: str = "",
        token_json_env: str = "",
    ) -> None:
        self.credentials_file = Path(credentials_file)
        self.token_file = Path(token_file)
        self.tz = tz
        self.timezone_name = timezone_name
        self.credentials_json_env = credentials_json_env.strip()
        self.token_json_env = token_json_env.strip()
        self._cached_creds: Credentials | None = None

    def _load_credentials(self) -> Credentials | None:
        creds: Credentials | None = self._cached_creds
        if creds is None:
            if self.token_file.exists():
                creds = Credentials.from_authorized_user_file(str(self.token_file), SCOPES)
            elif self.token_json_env:
                creds = Credentials.from_authorized_user_info(json.loads(self.token_json_env), SCOPES)

        if creds and creds.valid:
            self._cached_creds = creds
            return creds
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
            self._cached_creds = creds
            if self.token_file.exists():
                self.token_file.write_text(creds.to_json(), encoding="utf-8")
            return creds
        return None

    def _parse_iso(self, dt_iso: str) -> datetime:
        cleaned = dt_iso.strip()
        if cleaned.endswith("Z"):
            cleaned = cleaned[:-1] + "+00:00"
        dt = datetime.fromisoformat(cleaned)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=self.tz)
        else:
            dt = dt.astimezone(self.tz)
        return dt

    def _create_event_sync(
        self,
        summary: str,
        start_datetime_iso: str,
        end_datetime_iso: str | None = None,
        description: str = "",
        location: str = "",
    ) -> dict[str, Any]:
        has_creds_source = (
            self.credentials_file.exists()
            or self.token_file.exists()
            or bool(self.credentials_json_env)
            or bool(self.token_json_env)
        )
        if not has_creds_source:
            return {
                "ok": False,
                "error": (
                    f"Google Calendar is not configured ({self.credentials_file.name} missing). "
                    "Follow the README Google Calendar setup steps first."
                ),
            }

        creds = self._load_credentials()
        if creds is None:
            return {
                "ok": False,
                "error": (
                    f"Google Calendar OAuth token ({self.token_file.name}) is missing or invalid. "
                    "Run `python -m bot.calendar_service` once in your terminal to sign in."
                ),
            }

        start_dt = self._parse_iso(start_datetime_iso)
        end_dt = self._parse_iso(end_datetime_iso) if end_datetime_iso else start_dt + timedelta(hours=1)

        event_body: dict[str, Any] = {
            "summary": summary.strip(),
            "start": {"dateTime": start_dt.isoformat(), "timeZone": self.timezone_name},
            "end": {"dateTime": end_dt.isoformat(), "timeZone": self.timezone_name},
        }
        if description:
            event_body["description"] = description.strip()
        if location:
            event_body["location"] = location.strip()

        service = build("calendar", "v3", credentials=creds, cache_discovery=False)
        created = service.events().insert(calendarId="primary", body=event_body).execute()
        return {
            "ok": True,
            "event_id": created.get("id"),
            "summary": created.get("summary"),
            "start": created.get("start", {}).get("dateTime"),
            "end": created.get("end", {}).get("dateTime"),
            "html_link": created.get("htmlLink"),
        }

    async def add_calendar_event(
        self,
        summary: str,
        start_datetime_iso: str,
        end_datetime_iso: str | None = None,
        description: str = "",
        location: str = "",
    ) -> dict[str, Any]:
        return await asyncio.to_thread(
            self._create_event_sync,
            summary,
            start_datetime_iso,
            end_datetime_iso,
            description,
            location,
        )

    def _list_today_events_sync(self) -> dict[str, Any]:
        creds = self._load_credentials()
        if creds is None:
            return {"ok": False, "events": [], "error": "Google Calendar not connected."}

        now = datetime.now(self.tz)
        day_start = now.replace(hour=0, minute=0, second=0, microsecond=0)
        day_end = day_start + timedelta(days=1)

        service = build("calendar", "v3", credentials=creds, cache_discovery=False)
        resp = (
            service.events()
            .list(
                calendarId="primary",
                timeMin=day_start.isoformat(),
                timeMax=day_end.isoformat(),
                singleEvents=True,
                orderBy="startTime",
            )
            .execute()
        )
        events = []
        for item in resp.get("items", []):
            start_raw = item.get("start", {}).get("dateTime") or item.get("start", {}).get("date") or ""
            events.append({"summary": item.get("summary", "(No title)"), "start": start_raw})
        return {"ok": True, "events": events}

    async def list_today_events(self) -> dict[str, Any]:
        return await asyncio.to_thread(self._list_today_events_sync)


def build_booking_links(query: str) -> dict[str, Any]:
    """Return informational search links only (no payments or checkout)."""
    cleaned = query.strip()
    if not cleaned:
        return {"ok": False, "error": "Query cannot be empty."}

    q = quote_plus(cleaned)
    lower = cleaned.lower()
    links: list[dict[str, str]] = [
        {"label": "Google Search", "url": f"https://www.google.com/search?q={q}"},
    ]

    if any(k in lower for k in ("flight", "fly", "airport", "plane")):
        links.append({"label": "Google Flights", "url": f"https://www.google.com/travel/flights?q={q}"})
    if any(k in lower for k in ("train", "rail", "irctc", "express")):
        links.append({"label": "ixigo Trains", "url": f"https://www.ixigo.com/search/result/train?q={q}"})
        links.append({"label": "IRCTC", "url": "https://www.irctc.co.in/nget/train-search"})
    if any(k in lower for k in ("bus", "sleeper", "redbus")):
        links.append({"label": "redBus Search", "url": f"https://www.google.com/search?q=site:redbus.in+{q}"})
    if any(k in lower for k in ("hotel", "stay", "room", "resort")):
        links.append({"label": "Google Hotels", "url": f"https://www.google.com/travel/hotels?q={q}"})
    if any(k in lower for k in ("movie", "cinema", "ticket", "show", "theatre", "theater")):
        links.append({"label": "BookMyShow Search", "url": f"https://www.google.com/search?q=site:bookmyshow.com+{q}"})
    if any(k in lower for k in ("restaurant", "dinner", "lunch", "table", "food")):
        links.append({"label": "Google Maps", "url": f"https://www.google.com/maps/search/{q}"})

    return {
        "ok": True,
        "query": cleaned,
        "note": "Search links only (no payments).",
        "links": links,
    }


if __name__ == "__main__":
    from bot.config import load_settings

    settings = load_settings(require_secrets=False)
    run_calendar_oauth_flow(settings.google_credentials_file, settings.google_token_file)
    print(f"Google Calendar OAuth complete! Saved token to {settings.google_token_file}")
