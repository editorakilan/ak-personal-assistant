"""Tests for cloud PostgreSQL URL handling, HTTP health server, and env-var secrets."""

from __future__ import annotations

import asyncio
import json
import ssl
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from bot.calendar_service import CalendarService
from bot.contacts import ContactsBook
from bot.db import Database, build_sqlalchemy_engine_args
from bot.health import HealthServer
from tests.test_voice_and_reminders import make_settings


def test_postgres_url_normalization_and_sslmode(tmp_path: Path):
    # Empty -> SQLite fallback
    url_sqlite, kwargs_sqlite = build_sqlalchemy_engine_args("", tmp_path / "a.db")
    assert url_sqlite.startswith("sqlite:///")
    assert kwargs_sqlite == {}

    # postgres:// with sslmode=require -> pg8000 + encrypted TLS (CERT_NONE like libpq require)
    url_pg, kwargs_pg = build_sqlalchemy_engine_args(
        "postgres://user:pass@db.example.com:5432/postgres?sslmode=require",
        tmp_path / "a.db",
    )
    assert url_pg == "postgresql+pg8000://user:pass@db.example.com:5432/postgres"
    assert kwargs_pg["connect_args"]["ssl_context"].verify_mode == ssl.CERT_NONE
    assert kwargs_pg["pool_pre_ping"] is True

    # verify-full enforces full certificate verification
    _, kwargs_vf = build_sqlalchemy_engine_args(
        "postgresql://user:pass@db.example.com:5432/postgres?sslmode=verify-full",
        tmp_path / "a.db",
    )
    assert kwargs_vf["connect_args"]["ssl_context"].verify_mode == ssl.CERT_REQUIRED

    # postgresql:// on remote host without sslmode -> pg8000 + default SSL + pool_pre_ping
    url_pg2, kwargs_pg2 = build_sqlalchemy_engine_args(
        "postgresql://user:pass@db.example.com:5432/postgres",
        tmp_path / "a.db",
    )
    assert url_pg2 == "postgresql+pg8000://user:pass@db.example.com:5432/postgres"
    assert "ssl_context" in kwargs_pg2["connect_args"]
    assert kwargs_pg2["pool_pre_ping"] is True

    # postgresql:// on localhost without sslmode -> no SSL required
    url_pg3, kwargs_pg3 = build_sqlalchemy_engine_args(
        "postgresql://user:pass@localhost:5432/postgres",
        tmp_path / "a.db",
    )
    assert url_pg3 == "postgresql+pg8000://user:pass@localhost:5432/postgres"
    assert "connect_args" not in kwargs_pg3

    # Unescaped '@' or '#' in password (e.g. Supabase password ending/containing '@')
    url_pg4, _ = build_sqlalchemy_engine_args(
        "postgresql://postgres.proj:my@pass#1@aws-1-ap-south-1.pooler.supabase.com:5432/postgres",
        tmp_path / "a.db",
    )
    assert url_pg4 == "postgresql+pg8000://postgres.proj:my%40pass%231@aws-1-ap-south-1.pooler.supabase.com:5432/postgres"


def test_contacts_and_calendar_env_fallbacks(tmp_path: Path):
    # Contacts loaded from CONTACTS_JSON env when file does not exist
    missing_contacts = tmp_path / "missing_contacts.json"
    env_json = json.dumps([{"name": "Amma", "aliases": ["அம்மா"], "phone": "+919876543210"}])
    book = ContactsBook(missing_contacts, contacts_json_env=env_json)
    assert book.is_configured is True
    found = book.find_contact("அம்மா")
    assert found is not None
    assert found.phone == "+919876543210"

    # Calendar token loaded from GOOGLE_TOKEN_JSON env when files do not exist
    cal = CalendarService(
        credentials_file=tmp_path / "missing_cred.json",
        token_file=tmp_path / "missing_tok.json",
        tz=make_settings(tmp_path).tz,
        token_json_env=json.dumps({"token": "abc", "refresh_token": "ref", "client_id": "cid", "client_secret": "sec"}),
    )
    fake_creds = MagicMock(valid=True)
    with patch("bot.calendar_service.Credentials.from_authorized_user_info", return_value=fake_creds) as mock_from_info:
        creds = cal._load_credentials()
    assert creds is fake_creds
    mock_from_info.assert_called_once()


@pytest.mark.asyncio
async def test_health_server_returns_200_and_pings_db(tmp_path: Path):
    db = Database(tmp_path / "health.db", tz=make_settings(tmp_path).tz)
    server = HealthServer(port=0, ping_fn=db.ping)
    await server.start()
    try:
        sock = server._server.sockets[0]
        port = sock.getsockname()[1]
        reader, writer = await asyncio.open_connection("127.0.0.1", port)
        writer.write(b"GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n")
        await writer.drain()
        raw = await asyncio.wait_for(reader.read(4096), timeout=5.0)
        writer.close()
        await writer.wait_closed()
        text_resp = raw.decode("utf-8")
        assert "200 OK" in text_resp
        assert '{"status":"ok"}' in text_resp
    finally:
        await server.stop()
