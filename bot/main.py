"""Application entrypoint for the personal AI assistant Telegram bot."""

from __future__ import annotations

import logging
from telegram.ext import Application

from bot.briefs import (
    build_morning_brief,
    build_news_brief,
    build_weekly_review,
    split_telegram_text,
)
from bot.calendar_service import CalendarService
from bot.config import Settings, configure_logging, load_settings
from bot.contacts import ContactsBook
from bot.db import Database
from bot.email_service import EmailService
from bot.gemini_service import GeminiService
from bot.handlers import AssistantHandlers, BOT_COMMANDS, register_handlers
from bot.health import HealthServer
from bot.news_service import NewsService
from bot.scheduler import ReminderScheduler
from bot.tools import ToolContext, ToolRegistry
from bot.video_service import VideoDownloader

logger = logging.getLogger(__name__)


def build_application(settings: Settings) -> tuple[Application, ReminderScheduler]:
    """Wire database, scheduler, Gemini, news, contacts, calendar, tools, and handlers."""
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
    email = EmailService(
        smtp_host=settings.smtp_host,
        smtp_port=settings.smtp_port,
        smtp_user=settings.smtp_user,
        smtp_password=settings.smtp_password,
        from_email=settings.smtp_from_email,
        from_name=settings.smtp_from_name,
    )
    news = NewsService(
        feeds_path=settings.feeds_file,
        db=db,
        watchlist_override_env=settings.company_watchlist_env,
    )

    tool_ctx = ToolContext(
        db=db,
        scheduler=scheduler,
        tz=settings.tz,
        chat_id=settings.telegram_chat_id,
        contacts=contacts,
        calendar=calendar,
        email=email,
        news=news,
        gemini=gemini,
        use_search_grounding=settings.use_search_grounding,
    )
    tools = ToolRegistry(tool_ctx)
    video_downloader = VideoDownloader(
        youtube_cookies_txt=settings.youtube_cookies_txt,
        instagram_cookies_txt=settings.instagram_cookies_txt,
        ytdlp_cookies_txt=settings.ytdlp_cookies_txt,
        ytdlp_cookies_file=settings.ytdlp_cookies_file,
        force_ipv4=settings.ytdlp_force_ipv4,
    )
    health_server = HealthServer(port=settings.port, ping_fn=db.ping) if settings.port else None

    async def send_scheduled_text(bot: object, text: str) -> None:
        for chunk in split_telegram_text(text):
            await bot.send_message(
                chat_id=settings.telegram_chat_id,
                text=chunk,
                disable_web_page_preview=True,
            )

    async def morning_brief_job_cb() -> None:
        text, warnings = await build_morning_brief(
            db=db,
            tz=settings.tz,
            calendar=calendar,
            news=news,
            gemini=gemini,
        )
        await send_scheduled_text(tool_ctx.bot, text)
        for w in warnings:
            await send_scheduled_text(tool_ctx.bot, w)

    async def news_brief_job_cb() -> None:
        text, warnings = await build_news_brief(db=db, news=news, gemini=gemini)
        await send_scheduled_text(tool_ctx.bot, text)
        for w in warnings:
            await send_scheduled_text(tool_ctx.bot, w)

    async def weekly_review_job_cb() -> None:
        text = build_weekly_review(db=db, tz=settings.tz)
        await send_scheduled_text(tool_ctx.bot, text)

    async def post_init(application: Application) -> None:
        tool_ctx.bot = application.bot
        recovered = scheduler.start(
            bot=application.bot,
            chat_id=settings.telegram_chat_id,
            morning_brief_cb=morning_brief_job_cb,
            news_brief_cb=news_brief_job_cb,
            weekly_review_cb=weekly_review_job_cb,
        )
        scheduler.sync_recurring_briefs(
            brief_enabled=db.get_brief_enabled(),
            brief_hhmm=db.get_brief_time(),
            newsbrief_enabled=db.get_newsbrief_enabled(),
            newsbrief_hhmm=db.get_newsbrief_time(),
        )
        await application.bot.set_my_commands(BOT_COMMANDS)
        if health_server is not None:
            await health_server.start()
        logger.info(
            "Bot initialized, menu commands synced, scheduler started (recovered_missed=%d).",
            recovered,
        )

    async def post_shutdown(application: Application) -> None:
        if health_server is not None:
            await health_server.stop()
        scheduler.shutdown()
        logger.info("Scheduler shut down cleanly.")

    app = (
        Application.builder()
        .token(settings.telegram_bot_token)
        .concurrent_updates(True)
        .connect_timeout(10.0)
        .read_timeout(20.0)
        .write_timeout(20.0)
        .pool_timeout(10.0)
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
        news=news,
        calendar=calendar,
        email=email,
        tool_ctx=tool_ctx,
        video_downloader=video_downloader,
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
            settings.smtp_password,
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
