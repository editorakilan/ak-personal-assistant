"""Zero-cost live web tools: cricket scores, weather, web search, and AI image generation."""

from __future__ import annotations

import asyncio
import html
import random
import re
from typing import Any
from urllib.parse import quote, quote_plus

import feedparser
import httpx

CRICINFO_LIVESCORES_URL = "https://static.cricinfo.com/rss/livescores.xml"
GOOGLE_NEWS_RSS_TMPL = "https://news.google.com/rss/search?q={q}&hl=en-IN&gl=IN&ceid=IN:en"
DDG_INSTANT_URL = "https://api.duckduckgo.com/?q={q}&format=json&no_html=1&skip_disambig=1"
OPEN_METEO_GEOCODE_URL = "https://geocoding-api.open-meteo.com/v1/search"
OPEN_METEO_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
POLLINATIONS_IMAGE_TMPL = (
    "https://image.pollinations.ai/prompt/{prompt}?width={width}&height={height}&nologo=true&seed={seed}"
)

WMO_WEATHER_CODES = {
    0: "Clear sky",
    1: "Mainly clear",
    2: "Partly cloudy",
    3: "Overcast",
    45: "Fog",
    48: "Depositing rime fog",
    51: "Light drizzle",
    53: "Moderate drizzle",
    55: "Dense drizzle",
    61: "Slight rain",
    63: "Moderate rain",
    65: "Heavy rain",
    71: "Slight snow",
    73: "Moderate snow",
    75: "Heavy snow",
    80: "Slight rain showers",
    81: "Moderate rain showers",
    82: "Violent rain showers",
    95: "Thunderstorm",
    96: "Thunderstorm with hail",
    99: "Thunderstorm with heavy hail",
}

DEFAULT_HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; AK-Agent/1.0)"}


def _clean_text(raw: str) -> str:
    no_tags = re.sub(r"<[^>]+>", " ", html.unescape(raw or ""))
    return re.sub(r"\s+", " ", no_tags).strip()


async def _default_http_get(url: str, timeout: float = 8.0, params: dict[str, Any] | None = None) -> httpx.Response:
    async with httpx.AsyncClient(timeout=timeout, follow_redirects=True, headers=DEFAULT_HEADERS) as client:
        return await client.get(url, params=params)


async def fetch_cricket_scores(
    query: str = "",
    http_get: Any | None = None,
) -> dict[str, Any]:
    """Fetch live cricket scores from ESPNcricinfo RSS + recent cricket results via Google News RSS."""
    getter = http_get or _default_http_get
    q = (query or "").strip()
    q_cf = q.casefold()

    live_matches: list[dict[str, str]] = []
    live_error: str | None = None

    try:
        resp = await getter(CRICINFO_LIVESCORES_URL, timeout=6.0)
        if resp.status_code == 200:
            parsed = feedparser.parse(resp.text)
            for entry in getattr(parsed, "entries", []) or []:
                title = _clean_text(getattr(entry, "title", "") or "")
                desc = _clean_text(getattr(entry, "description", "") or "")
                link = (getattr(entry, "link", "") or "").strip()
                if not title:
                    continue
                if q_cf and q_cf not in title.casefold() and q_cf not in desc.casefold():
                    continue
                live_matches.append(
                    {
                        "score": title,
                        "detail": desc if desc and desc != title else "",
                        "link": link,
                    }
                )
        else:
            live_error = f"Cricinfo RSS returned HTTP {resp.status_code}"
    except Exception as exc:
        live_error = str(exc)

    recent_news: list[dict[str, str]] = []
    # Fetch recent match results/news if user asked for a specific team/match with no live match, or always top 3 for context
    if not live_matches or q:
        search_q = f"{q} cricket match score result when:3d" if q else "cricket match score result today when:2d"
        gnews_url = GOOGLE_NEWS_RSS_TMPL.format(q=quote_plus(search_q))
        try:
            g_resp = await getter(gnews_url, timeout=6.0)
            if g_resp.status_code == 200:
                g_parsed = feedparser.parse(g_resp.text)
                for entry in (getattr(g_parsed, "entries", []) or [])[:5]:
                    title = _clean_text(getattr(entry, "title", "") or "")
                    link = (getattr(entry, "link", "") or "").strip()
                    pub = _clean_text(getattr(entry, "published", "") or "")
                    if title:
                        recent_news.append({"title": title, "published": pub, "link": link})
        except Exception:
            pass

    if not live_matches and not recent_news:
        return {
            "ok": False,
            "error": live_error or "Could not fetch live cricket scores right now.",
        }

    return {
        "ok": True,
        "query": q or "all",
        "live_matches": live_matches[:10],
        "recent_updates": recent_news[:5],
    }


def format_cricket_report(data: dict[str, Any]) -> str:
    """Format fetch_cricket_scores output cleanly for Telegram."""
    if not data.get("ok"):
        return f"🏏 Could not fetch cricket scores: {data.get('error', 'Unknown error')}"

    q = data.get("query", "all")
    lines = [f"🏏 Cricket Scores{f' ({q})' if q != 'all' else ''}:"]
    live = data.get("live_matches") or []
    if live:
        lines.append("\n🔴 Live / Current Matches:")
        for m in live:
            lines.append(f"• {m['score']}")
            if m.get("detail"):
                lines.append(f"  {m['detail']}")
    else:
        lines.append("\n• No live matches matched right now.")

    recent = data.get("recent_updates") or []
    if recent:
        lines.append("\n📰 Recent Match Updates:")
        for item in recent[:4]:
            pub = f" ({item['published']})" if item.get("published") else ""
            lines.append(f"• {item['title']}{pub}")
    return "\n".join(lines)


async def fetch_weather(
    location: str,
    http_get: Any | None = None,
) -> dict[str, Any]:
    """Fetch current weather and 3-day forecast using Open-Meteo (zero API key)."""
    loc = (location or "").strip()
    if not loc:
        return {"ok": False, "error": "Location cannot be empty."}

    getter = http_get or _default_http_get
    try:
        geo_resp = await getter(
            OPEN_METEO_GEOCODE_URL,
            timeout=6.0,
            params={"name": loc, "count": 1, "language": "en", "format": "json"},
        )
        if geo_resp.status_code != 200:
            return {"ok": False, "error": f"Geocoding failed with HTTP {geo_resp.status_code}."}
        geo_data = geo_resp.json()
        results = geo_data.get("results") or []
        if not results:
            return {"ok": False, "error": f"Location '{loc}' not found."}
        place = results[0]
        lat = place["latitude"]
        lon = place["longitude"]
        resolved_name = ", ".join(
            p for p in (place.get("name"), place.get("admin1"), place.get("country")) if p
        )

        fc_resp = await getter(
            OPEN_METEO_FORECAST_URL,
            timeout=6.0,
            params={
                "latitude": lat,
                "longitude": lon,
                "current": "temperature_2m,relative_humidity_2m,apparent_temperature,weather_code,wind_speed_10m",
                "daily": "temperature_2m_max,temperature_2m_min,precipitation_probability_max,weather_code",
                "timezone": "auto",
                "forecast_days": 3,
            },
        )
        if fc_resp.status_code != 200:
            return {"ok": False, "error": f"Weather API returned HTTP {fc_resp.status_code}."}
        fc_data = fc_resp.json()
    except Exception as exc:
        return {"ok": False, "error": f"Weather lookup failed: {exc}"}

    cur = fc_data.get("current") or {}
    daily = fc_data.get("daily") or {}
    code = int(cur.get("weather_code", 0) or 0)
    forecast_days: list[dict[str, Any]] = []
    dates = daily.get("time") or []
    t_max = daily.get("temperature_2m_max") or []
    t_min = daily.get("temperature_2m_min") or []
    rain_prob = daily.get("precipitation_probability_max") or []
    d_codes = daily.get("weather_code") or []
    for i, d_str in enumerate(dates):
        dc = int(d_codes[i]) if i < len(d_codes) and d_codes[i] is not None else 0
        forecast_days.append(
            {
                "date": d_str,
                "condition": WMO_WEATHER_CODES.get(dc, "Unknown"),
                "temp_min_c": t_min[i] if i < len(t_min) else None,
                "temp_max_c": t_max[i] if i < len(t_max) else None,
                "rain_chance_pct": rain_prob[i] if i < len(rain_prob) else None,
            }
        )

    return {
        "ok": True,
        "location": resolved_name or loc,
        "condition": WMO_WEATHER_CODES.get(code, "Unknown"),
        "temperature_c": cur.get("temperature_2m"),
        "feels_like_c": cur.get("apparent_temperature"),
        "humidity_pct": cur.get("relative_humidity_2m"),
        "wind_kmh": cur.get("wind_speed_10m"),
        "forecast": forecast_days,
    }


async def web_search(
    query: str,
    http_get: Any | None = None,
) -> dict[str, Any]:
    """Search DuckDuckGo Instant Answer + Google News RSS (zero API key)."""
    q = (query or "").strip()
    if not q:
        return {"ok": False, "error": "Search query cannot be empty."}

    getter = http_get or _default_http_get
    ddg_url = DDG_INSTANT_URL.format(q=quote_plus(q))
    gnews_url = GOOGLE_NEWS_RSS_TMPL.format(q=quote_plus(q))

    ddg_res, gnews_res = await asyncio.gather(
        getter(ddg_url, timeout=6.0),
        getter(gnews_url, timeout=6.0),
        return_exceptions=True,
    )

    instant_summary = ""
    instant_url = ""
    related: list[str] = []
    if not isinstance(ddg_res, Exception) and getattr(ddg_res, "status_code", 0) == 200:
        try:
            data = ddg_res.json()
            instant_summary = (data.get("AbstractText") or data.get("Answer") or "").strip()
            instant_url = (data.get("AbstractURL") or "").strip()
            for item in (data.get("RelatedTopics") or [])[:4]:
                if isinstance(item, dict) and item.get("Text"):
                    related.append(str(item["Text"]).strip())
        except Exception:
            pass

    articles: list[dict[str, str]] = []
    if not isinstance(gnews_res, Exception) and getattr(gnews_res, "status_code", 0) == 200:
        parsed = feedparser.parse(gnews_res.text)
        for entry in (getattr(parsed, "entries", []) or [])[:6]:
            title = _clean_text(getattr(entry, "title", "") or "")
            link = (getattr(entry, "link", "") or "").strip()
            pub = _clean_text(getattr(entry, "published", "") or "")
            if title:
                articles.append({"title": title, "published": pub, "link": link})

    if not instant_summary and not related and not articles:
        return {"ok": False, "error": f"No web results found right now for '{q}'."}

    return {
        "ok": True,
        "query": q,
        "instant_summary": instant_summary,
        "instant_url": instant_url,
        "related": related,
        "results": articles,
    }


async def generate_image(
    prompt: str,
    width: int = 1024,
    height: int = 1024,
    gemini_client: Any | None = None,
    gemini_image_model: str = "",
    http_get: Any | None = None,
) -> dict[str, Any]:
    """Generate an image from a text prompt (Gemini image model if configured/available, else Pollinations AI)."""
    clean_prompt = (prompt or "").strip()
    if not clean_prompt:
        return {"ok": False, "error": "Please describe the image you want to create."}

    # 1. Optional Gemini image model (used if explicitly configured and quota allows)
    if gemini_client is not None and gemini_image_model:
        try:
            from google.genai import types

            resp = await asyncio.wait_for(
                gemini_client.aio.models.generate_content(
                    model=gemini_image_model,
                    contents=clean_prompt,
                    config=types.GenerateContentConfig(response_modalities=["IMAGE"]),
                ),
                timeout=35.0,
            )
            candidates = getattr(resp, "candidates", None) or []
            parts = getattr(candidates[0].content, "parts", []) if candidates and candidates[0].content else []
            for p in parts:
                inline = getattr(p, "inline_data", None)
                if inline and getattr(inline, "data", None):
                    return {
                        "ok": True,
                        "image_bytes": bytes(inline.data),
                        "mime_type": getattr(inline, "mime_type", None) or "image/png",
                        "prompt": clean_prompt,
                        "provider": gemini_image_model,
                    }
        except Exception:
            # Fall back seamlessly to free zero-key image generator
            pass

    # 2. Free zero-key Pollinations AI image generator
    safe_w = max(256, min(1280, int(width)))
    safe_h = max(256, min(1280, int(height)))
    seed = random.randint(1, 9999999)
    url = POLLINATIONS_IMAGE_TMPL.format(
        prompt=quote(clean_prompt, safe=""),
        width=safe_w,
        height=safe_h,
        seed=seed,
    )
    getter = http_get or _default_http_get
    last_err = ""
    for attempt in range(2):
        try:
            resp = await getter(url, timeout=35.0)
            ctype = (resp.headers.get("content-type") or "").lower()
            if resp.status_code == 200 and ctype.startswith("image/") and len(resp.content) > 500:
                return {
                    "ok": True,
                    "image_bytes": resp.content,
                    "mime_type": ctype.split(";", 1)[0].strip() or "image/jpeg",
                    "prompt": clean_prompt,
                    "provider": "pollinations",
                }
            last_err = f"HTTP {resp.status_code} ({ctype})"
        except Exception as exc:
            last_err = str(exc)
        if attempt == 0:
            await asyncio.sleep(0.8)

    return {"ok": False, "error": f"Image generation failed: {last_err or 'unknown error'}"}
