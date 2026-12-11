"""Application entrypoint for the personal AI assistant Telegram bot."""

from __future__ import annotations

import logging
from telegram.ext import Application

from bot.calendar_service import CalendarService
from bot.config import Settings, configure_logging, load_settings
from bot.contacts import ContactsBook
from bot.db import Database
from bot.gemini_service import GeminiService
from bot.handlers import AssistantHandlers, BOT_COMMANDS, register_handlers
from bot.health import HealthServer
from bot.scheduler import ReminderScheduler
from bot.tools import ToolContext, ToolRegistry

logger = logging.getLogger(__name__)


def build_application(settings: Settings) -> tuple[Application, ReminderScheduler]:
    """Wire database, scheduler, Gemini service, contacts, calendar, tools, and Telegram handlers."""
    db = Database(settings.database_path, tz=settings.tz, database_url=settings.database_url)
    scheduler = ReminderScheduler(
        settings.scheduler_db_path,
        db=db,
        tz=settings.tz,
        database_url=settings.database_url,
    )
    gemini = GeminiService(settings=settings, db=db)
    contacts = ContactsBook(settings.contacts_file, contacts_json_env=settings.contacts_json_env)
    calendar = CalendarService(
        credentials_file=settings.google_credentials_file,
        token_file=settings.google_token_file,
        tz=settings.tz,
        timezone_name=settings.timezone_name,
        credentials_json_env=settings.google_credentials_json_env,
        token_json_env=settings.google_token_json_env,
    )

    tool_ctx = ToolContext(
        db=db,
        scheduler=scheduler,
        tz=settings.tz,
        chat_id=settings.telegram_chat_id,
        contacts=contacts,
        calendar=calendar,
    )
    tools = ToolRegistry(tool_ctx)
    health_server = HealthServer(port=settings.port, ping_fn=db.ping) if settings.port else None

    async def post_init(application: Application) -> None:
        tool_ctx.bot = application.bot
        scheduler.start(bot=application.bot, chat_id=settings.telegram_chat_id)
        await application.bot.set_my_commands(BOT_COMMANDS)
        if health_server is not None:
            await health_server.start()
        logger.info("Bot initialized, menu commands synced, and scheduler started.")

    async def post_shutdown(application: Application) -> None:
        if health_server is not None:
            await health_server.stop()
        scheduler.shutdown()
        logger.info("Scheduler shut down cleanly.")

    app = (
        Application.builder()
        .token(settings.telegram_bot_token)
        .post_init(post_init)
        .post_shutdown(post_shutdown)
        .build()
    )

    handlers = AssistantHandlers(
        settings=settings,
        db=db,
        scheduler=scheduler,
        gemini=gemini,
        tools=tools,
    )
    register_handlers(app, handlers)
    return app, scheduler


def main() -> None:
    settings = load_settings(require_secrets=True)
    configure_logging(
        secrets=[
            settings.telegram_bot_token,
            settings.gemini_api_key,
            settings.database_url,
        ]
    )
    mode_label = "PostgreSQL" if settings.database_url else "SQLite"
    logger.info(
        "Starting Personal AI Assistant bot (model=%s, tz=%s, db=%s)",
        settings.gemini_model,
        settings.timezone_name,
        mode_label,
    )
    app, _scheduler = build_application(settings)
    app.run_polling(drop_pending_updates=False)


if __name__ == "__main__":
    main()
