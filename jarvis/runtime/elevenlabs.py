"""Speech with the ElevenLabs API.

Text to speech: https://elevenlabs.io/docs/api-reference/text-to-speech/stream
Speech to text: https://elevenlabs.io/docs/api-reference/speech-to-text/convert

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

# The limits of the key terms option. A term outside them would make the whole request fail.
_MAX_TERMS = 1000
_MAX_TERM_CHARS = 50
_MAX_TERM_WORDS = 5
_BAD_TERM_CHARS = frozenset("<>{}[]\\")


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


def key_terms(vocabulary: Any) -> list[str]:
    """The ``voice.vocabulary`` words the API accepts."""
    if not isinstance(vocabulary, list):
        return []
    terms = (str(item).strip() for item in vocabulary)
    return [term for term in terms
            if term and len(term) <= _MAX_TERM_CHARS and len(term.split()) <= _MAX_TERM_WORDS
            and not _BAD_TERM_CHARS & set(term)][:_MAX_TERMS]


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


async def transcribe(provider: ElevenLabsProvider, model: str, audio: bytes, filename: str, mime: str,
                     language: str | None = None, vocabulary: Any = None) -> str:
    """The text of one recording, in one request."""
    headers = _headers(provider)
    # Without tag_audio_events off, the text can hold sound labels such as "(laughter)".
    data: dict[str, Any] = {"model_id": model, "tag_audio_events": "false"}
    if language:
        data["language_code"] = language
    terms = key_terms(vocabulary)
    if terms:
        data["keyterms"] = terms  # one form field for each term, as in the official SDK
    try:
        async with httpx.AsyncClient(timeout=60) as client:
            response = await client.post(f"{provider.base_url}/speech-to-text", headers=headers, data=data,
                                         files={"file": (filename, audio, mime)})
    except httpx.HTTPError as exc:
        raise _unreachable(provider, "speech-to-text") from exc
    if response.status_code >= 400:
        raise _fail("Speech-to-text", response)
    try:
        text = response.json()["text"]
    except (ValueError, KeyError, TypeError) as exc:
        raise ElevenLabsError(f"{provider.spec.label} sent no transcript.") from exc
    return str(text).strip()
