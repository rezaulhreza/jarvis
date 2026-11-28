"""Speech with the ElevenLabs API.

Text to speech: https://elevenlabs.io/docs/api-reference/text-to-speech/stream

``runtime/media.py`` calls this when the route is ``elevenlabs/<model id>``.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any
from urllib.parse import quote

import httpx

from ..llm.elevenlabs import ElevenLabsProvider
from ..llm.openai_compat import _error_message

OUTPUT_FORMAT = "mp3_44100_128"  # MP3, like a speech server; this one needs no particular plan

class ElevenLabsError(Exception):
    pass


def _headers(provider: ElevenLabsProvider) -> dict[str, str]:
    if not provider.api_key:
        raise ElevenLabsError(f"{provider.spec.label} needs an API key. Set {provider.spec.key_env[0]}.")
    return {"xi-api-key": provider.api_key}


def _fail(what: str, response: httpx.Response) -> ElevenLabsError:
    """The API puts the reason under ``detail``: text, an object, or a list of field errors."""
    try:
        detail = response.json()["detail"]
        if isinstance(detail, list):
            message = "; ".join(str(item["msg"]) for item in detail)
        elif isinstance(detail, dict):
            message = str(detail["message"])
        else:
            message = str(detail)
    except (ValueError, KeyError, TypeError):
        message = _error_message(response.text)
    return ElevenLabsError(f"{what} failed ({response.status_code}): {message[:600]}")


def _unreachable(provider: ElevenLabsProvider, what: str) -> ElevenLabsError:
    return ElevenLabsError(f"Cannot reach {provider.spec.label} for {what}. Check the network connection, or run "
                           "`jarvis voice setup` to use the built-in voice.")


async def speak(provider: ElevenLabsProvider, model: str, text: str, voice: Any) -> AsyncIterator[bytes]:
    """MP3 audio for ``text``, streamed. ``voice`` is an ElevenLabs voice id."""
    voice_id = str(voice or "").strip()
    if not voice_id:
        raise ElevenLabsError(f"No voice is set for {provider.spec.label}. "
                              "Set `voice.voice` to an ElevenLabs voice id.")
    headers = _headers(provider)
    url = f"{provider.base_url}/text-to-speech/{quote(voice_id, safe='')}/stream"
    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(60, connect=10)) as client:
            async with client.stream("POST", url, headers=headers, params={"output_format": OUTPUT_FORMAT},
                                     json={"text": text, "model_id": model}) as response:
                if response.status_code >= 400:
                    await response.aread()
                    raise _fail("Text-to-speech", response)
                async for chunk in response.aiter_bytes():
                    yield chunk
    except httpx.HTTPError as exc:
        raise _unreachable(provider, "text-to-speech") from exc
