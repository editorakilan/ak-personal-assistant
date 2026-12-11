"""Gemini API wrapper for voice transcription, chat memory, and tool calling."""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Any

from google import genai
from google.genai import errors, types

from bot.config import Settings, load_vocab
from bot.db import Database
from bot.tools import ToolRegistry

logger = logging.getLogger(__name__)

MODE_INSTRUCTIONS = {
    "tamil": (
        "Transcribe the audio accurately. Speech may be Tamil, English, or Tanglish (Tamil mixed with English). "
        "Write Tamil words in Tamil script (தமிழ்) and keep English words in English (Latin script). "
        "Do NOT translate Tamil into English or romanize Tamil words."
    ),
    "tanglish": (
        "Transcribe the audio accurately in Tanglish. Speech may be Tamil, English, or Tanglish. "
        "Write EVERYTHING in Roman/Latin letters as spoken (for example: 'naalaiku 6 mani ku meeting iruku'). "
        "Do NOT use Tamil script."
    ),
    "english": (
        "Transcribe the audio and translate the full spoken message into clear, natural English. "
        "Preserve all names, times, dates, numbers, and technical terms accurately."
    ),
}


class GeminiRateLimitError(Exception):
    """Raised when Gemini returns HTTP 429 / RESOURCE_EXHAUSTED."""


def is_rate_limit_error(exc: Exception) -> bool:
    if isinstance(exc, errors.APIError) and getattr(exc, "code", None) == 429:
        return True
    msg = str(exc).upper()
    return "429" in msg or "RESOURCE_EXHAUSTED" in msg


class GeminiService:
    """Handles audio transcription and function-calling chat via google-genai."""

    def __init__(self, settings: Settings, db: Database, client: Any | None = None) -> None:
        self.settings = settings
        self.db = db
        self.client = client or genai.Client(api_key=settings.gemini_api_key)

    def _record_usage_and_warning(self, is_voice: bool = False) -> str | None:
        req_count, _voice_count, should_warn = self.db.record_gemini_usage(
            limit=self.settings.daily_usage_limit,
            is_voice=is_voice,
        )
        if should_warn:
            pct = int(round((req_count / self.settings.daily_usage_limit) * 100))
            return (
                f"⚠️ Daily Gemini usage alert: {req_count}/{self.settings.daily_usage_limit} "
                f"requests used today ({pct}%)."
            )
        return None

    def _vocab_block(self) -> str:
        terms = load_vocab(self.settings.vocab_file)
        if not terms:
            return ""
        return "\nCustom vocabulary (prefer exact spelling for these names/terms):\n- " + "\n- ".join(terms)

    async def transcribe_voice(self, audio_bytes: bytes, mode: str) -> tuple[str, str | None]:
        """Transcribe OGG voice bytes using Gemini in the specified mode."""
        mode_norm = mode if mode in MODE_INSTRUCTIONS else "tamil"
        prompt = (
            f"{MODE_INSTRUCTIONS[mode_norm]}"
            f"{self._vocab_block()}\n\n"
            "Return ONLY the transcribed text with no extra commentary or markdown."
        )
        audio_part = types.Part.from_bytes(data=audio_bytes, mime_type="audio/ogg")

        try:
            response = await self.client.aio.models.generate_content(
                model=self.settings.gemini_model,
                contents=[audio_part, prompt],
                config=types.GenerateContentConfig(temperature=0.1),
            )
        except Exception as exc:
            if is_rate_limit_error(exc):
                raise GeminiRateLimitError(
                    "⏳ Gemini free-tier rate limit reached (429). Please wait a minute and try again."
                ) from exc
            raise

        warning = self._record_usage_and_warning(is_voice=True)
        transcript = (response.text or "").strip()
        return transcript, warning

    def _build_system_instruction(self) -> str:
        now = datetime.now(self.settings.tz)
        now_str = now.strftime("%Y-%m-%d %H:%M:%S %Z (%A)")
        return (
            "You are a concise, helpful personal AI assistant on Telegram.\n"
            f"Current local date and time: {now_str} (Timezone: {self.settings.timezone_name}).\n"
            "The user may write in English, Tamil, or Tanglish (Tamil written in Roman letters or mixed).\n"
            "Understand time expressions naturally: e.g. 'naalaiku 6 mani ku' means tomorrow at 06:00 or 18:00 "
            "depending on context (default morning 06:00 if unspecified or evening if appropriate for the task), "
            "'inniku' means today, 'indha vaaram' means this week.\n"
            "When the user asks to set a reminder, follow-up, contact lookup/message, calendar event, or booking links, "
            "use the appropriate tool call with accurate ISO-8601 timestamps in +05:30.\n"
            "When returning a phone number from call_contact, output the phone number as plain text (not inside backticks) so Telegram makes it tappable.\n"
            "For general questions or conversation, respond concisely and clearly."
            f"{self._vocab_block()}"
        )

    async def process_message(
        self,
        chat_id: int,
        user_text: str,
        tool_registry: ToolRegistry,
    ) -> tuple[str, list[str]]:
        """Process a user text message with short memory and Gemini tool calling.

        Returns (reply_text, usage_warnings).
        """
        history = self.db.get_chat_history(chat_id, limit=10)
        contents: list[types.Content] = []
        for role, content in history:
            contents.append(
                types.Content(
                    role=role,
                    parts=[types.Part.from_text(text=content)],
                )
            )
        contents.append(
            types.Content(
                role="user",
                parts=[types.Part.from_text(text=user_text)],
            )
        )

        config = types.GenerateContentConfig(
            system_instruction=self._build_system_instruction(),
            tools=tool_registry.get_gemini_tools() or None,
            temperature=0.3,
        )

        warnings: list[str] = []
        final_text = ""

        for _ in range(5):
            try:
                response = await self.client.aio.models.generate_content(
                    model=self.settings.gemini_model,
                    contents=contents,
                    config=config,
                )
            except Exception as exc:
                if is_rate_limit_error(exc):
                    raise GeminiRateLimitError(
                        "⏳ Gemini free-tier rate limit reached (429). Please wait a minute and try again."
                    ) from exc
                raise

            warn = self._record_usage_and_warning(is_voice=False)
            if warn:
                warnings.append(warn)

            function_calls = getattr(response, "function_calls", None) or []
            if not function_calls:
                final_text = (response.text or "").strip()
                break

            candidates = getattr(response, "candidates", None) or []
            if candidates and candidates[0].content:
                contents.append(candidates[0].content)

            fn_response_parts: list[types.Part] = []
            for fc in function_calls:
                fn_name = fc.name
                fn_args = dict(fc.args or {})
                logger.info("Executing Gemini tool %s", fn_name)
                result = await tool_registry.execute(fn_name, fn_args)
                fn_response_parts.append(
                    types.Part.from_function_response(name=fn_name, response=result)
                )

            contents.append(types.Content(role="user", parts=fn_response_parts))
        else:
            final_text = "Done processing your request."

        if not final_text:
            final_text = "Done."

        self.db.append_chat_message(chat_id, "user", user_text, max_messages=10)
        self.db.append_chat_message(chat_id, "model", final_text, max_messages=10)
        return final_text, warnings
