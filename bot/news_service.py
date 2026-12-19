"""RSS news aggregation, 15-minute DB caching, watchlist highlighting, and Gemini summarization."""

from __future__ import annotations

import asyncio
import calendar
import html
import json
import logging
import re
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit
from zoneinfo import ZoneInfo

import feedparser
import httpx

from bot.db import Database

logger = logging.getLogger(__name__)

CACHE_TTL_SECONDS = 900  # 15 minutes
MAX_SUMMARY_CHARS = 500
MAX_ITEM_AGE_SECONDS = 7 * 86400  # Ignore stale items older than 7 days


@dataclass
class NewsItem:
    category: str
    title: str
    summary: str
    link: str
    published_ts: float
    watchlist_hits: list[str]
    published_str: str = ""


@dataclass
class FeedsConfig:
    categories: dict[str, list[str]]
    company_watchlist: list[str]


def _clean_html(raw: str) -> str:
    no_tags = re.sub(r"<[^>]+>", " ", html.unescape(raw or ""))
    return re.sub(r"\s+", " ", no_tags).strip()


def _normalize_url(url: str) -> str:
    cleaned = (url or "").strip()
    if not cleaned:
        return ""
    parts = urlsplit(cleaned)
    return urlunsplit((parts.scheme.lower(), parts.netloc.lower(), parts.path.rstrip("/"), "", ""))


def _normalize_title(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (title or "").lower()).strip()


def _entry_timestamp(entry: Any) -> float:
    parsed = getattr(entry, "published_parsed", None) or getattr(entry, "updated_parsed", None)
    if parsed:
        try:
            return float(calendar.timegm(parsed))
        except Exception:
            pass
    return 0.0


def _format_published_ist(ts: float) -> str:
    if ts <= 0:
        return ""
    try:
        dt = datetime.fromtimestamp(ts, tz=timezone.utc).astimezone(ZoneInfo("Asia/Kolkata"))
        return f"{dt.day} {dt.strftime('%b')}, {dt.strftime('%I:%M %p').lstrip('0')} IST"
    except Exception:
        return ""


def load_feeds_config(feeds_path: Path, watchlist_override_env: str = "") -> FeedsConfig:
    """Load feeds.json categories and company_watchlist."""
    if not feeds_path.exists():
        return FeedsConfig(categories={}, company_watchlist=[])

    raw = json.loads(feeds_path.read_text(encoding="utf-8"))
    categories_raw = raw.get("categories") or {}
    categories: dict[str, list[str]] = {}
    for cat, urls in categories_raw.items():
        if isinstance(urls, list):
            clean_urls = [str(u).strip() for u in urls if str(u).strip()]
            if clean_urls:
                categories[str(cat).strip().lower()] = clean_urls

    watchlist = [str(w).strip() for w in (raw.get("company_watchlist") or []) if str(w).strip()]
    if watchlist_override_env.strip():
        watchlist = [w.strip() for w in watchlist_override_env.split(",") if w.strip()]

    return FeedsConfig(categories=categories, company_watchlist=watchlist)


class NewsService:
    """Fetches, deduplicates, caches (15m), and formats RSS headlines."""

    def __init__(
        self,
        feeds_path: Path,
        db: Database,
        watchlist_override_env: str = "",
        http_fetcher: Any | None = None,
    ) -> None:
        self.feeds_path = Path(feeds_path)
        self.db = db
        self.watchlist_override_env = watchlist_override_env
        self._http_fetcher = http_fetcher

    def get_config(self) -> FeedsConfig:
        return load_feeds_config(self.feeds_path, self.watchlist_override_env)

    async def _fetch_feed_xml(self, client: httpx.AsyncClient, url: str) -> str | None:
        if self._http_fetcher is not None:
            return await self._http_fetcher(url)
        try:
            resp = await client.get(url)
            if resp.status_code == 200:
                return resp.text
            logger.warning("RSS feed returned HTTP %s for %s", resp.status_code, url)
        except Exception as exc:
            logger.warning("Failed to fetch RSS feed %s: %s", url, exc)
        return None

    def _match_watchlist(self, text: str, watchlist: list[str]) -> list[str]:
        lowered = text.casefold()
        return [name for name in watchlist if name.casefold() in lowered]

    async def fetch_category_items(
        self,
        category: str,
        limit: int = 5,
    ) -> list[NewsItem]:
        """Fetch and deduplicate newest items for one category (uses 15-min DB cache)."""
        cfg = self.get_config()
        cat_norm = category.strip().lower()
        urls = cfg.categories.get(cat_norm, [])
        if not urls:
            return []

        cache_key = f"rss_cat_v2:{cat_norm}"
        cached = self.db.get_news_cache(cache_key, max_age_seconds=CACHE_TTL_SECONDS)
        if cached is not None:
            items = [NewsItem(**item) for item in cached]
            return items[:limit]

        headers = {"User-Agent": "Mozilla/5.0 (compatible; AK-Agent-NewsBot/1.0)"}
        async with httpx.AsyncClient(timeout=10.0, follow_redirects=True, headers=headers) as client:
            xml_results = await asyncio.gather(
                *(self._fetch_feed_xml(client, url) for url in urls),
                return_exceptions=False,
            )

        deduped: list[NewsItem] = []
        seen_urls: set[str] = set()
        seen_titles: set[str] = set()
        now_ts = datetime.now(timezone.utc).timestamp()

        for xml_text in xml_results:
            if not xml_text:
                continue
            parsed = feedparser.parse(xml_text)
            for entry in getattr(parsed, "entries", []) or []:
                title = _clean_html(getattr(entry, "title", "") or "")
                link = (getattr(entry, "link", "") or "").strip()
                raw_summary = getattr(entry, "summary", "") or getattr(entry, "description", "") or ""
                summary = _clean_html(raw_summary)[:MAX_SUMMARY_CHARS]

                if not title or not link:
                    continue

                pub_ts = _entry_timestamp(entry)
                if pub_ts > 0 and (now_ts - pub_ts) > MAX_ITEM_AGE_SECONDS:
                    continue

                norm_url = _normalize_url(link)
                norm_title = _normalize_title(title)
                if norm_url in seen_urls or norm_title in seen_titles:
                    continue

                seen_urls.add(norm_url)
                seen_titles.add(norm_title)
                hits = self._match_watchlist(f"{title} {summary}", cfg.company_watchlist)
                deduped.append(
                    NewsItem(
                        category=cat_norm,
                        title=title,
                        summary=summary,
                        link=link,
                        published_ts=pub_ts,
                        watchlist_hits=hits,
                        published_str=_format_published_ist(pub_ts),
                    )
                )

        # Sort newest first, keeping 5 newest per category
        deduped.sort(key=lambda item: item.published_ts, reverse=True)
        top_items = deduped[: max(limit, 5)]
        # Don't cache empty results caused by transient network/feed failures
        if top_items:
            self.db.set_news_cache(cache_key, [asdict(i) for i in top_items])
        return top_items[:limit]

    async def collect_news(
        self,
        query: str = "",
        per_category: int = 5,
    ) -> tuple[list[NewsItem], str]:
        """Collect headlines for /news, /news <category>, or /news <keyword>.

        Returns (items, scope_description).
        """
        cfg = self.get_config()
        q = query.strip()
        q_lower = q.lower()

        if q_lower and q_lower in cfg.categories:
            items = await self.fetch_category_items(q_lower, limit=per_category)
            return items, f"category:{q_lower}"

        # Fetch all configured categories concurrently (uses 15-min cache)
        cat_names = list(cfg.categories.keys())
        batches = await asyncio.gather(
            *(self.fetch_category_items(cat, limit=per_category) for cat in cat_names)
        )
        all_items: list[NewsItem] = []
        seen_urls: set[str] = set()
        for batch in batches:
            for item in batch:
                norm_url = _normalize_url(item.link)
                if norm_url not in seen_urls:
                    seen_urls.add(norm_url)
                    all_items.append(item)

        if q:
            q_cf = q.casefold()
            matched = [
                it
                for it in all_items
                if q_cf in it.title.casefold() or q_cf in it.summary.casefold()
            ]
            matched.sort(key=lambda item: (bool(item.watchlist_hits), item.published_ts), reverse=True)
            return matched[:per_category], f"keyword:{q}"

        # Default /news: sort strictly newest first across all categories
        all_items.sort(key=lambda item: item.published_ts, reverse=True)
        return all_items, "all"

    async def get_formatted_news(
        self,
        gemini: Any,
        mode: str,
        query: str = "",
        per_category: int = 5,
        max_total_items: int = 12,
    ) -> tuple[str, list[str]]:
        """Fetch RSS (cached 15m), summarize in ONE Gemini call, and return formatted text + warnings."""
        items, scope = await self.collect_news(query=query, per_category=per_category)
        if not items:
            if scope.startswith("keyword:"):
                kw = scope.split(":", 1)[1]
                return f"📰 No recent RSS headlines matched '{kw}'.", []
            if scope.startswith("category:"):
                cat = scope.split(":", 1)[1]
                return f"📰 No recent RSS items available right now for category '{cat}'.", []
            return "📰 No recent RSS headlines available right now.", []

        # Keep the newest items overall (with watchlist matches still highlighted by ⭐)
        if len(items) > max_total_items:
            items.sort(key=lambda item: item.published_ts, reverse=True)
            items = items[:max_total_items]

        summary_cache_key = f"news_summary_v2:{mode}:{scope}:{per_category}:{max_total_items}"
        cached_summary = self.db.get_news_cache(summary_cache_key, max_age_seconds=CACHE_TTL_SECONDS)
        if isinstance(cached_summary, dict) and cached_summary.get("text"):
            return str(cached_summary["text"]), []

        formatted, warn = await gemini.summarize_news_items(items=items, mode=mode, scope=scope)
        self.db.set_news_cache(summary_cache_key, {"text": formatted})
        warnings = [warn] if warn else []
        return formatted, warnings
