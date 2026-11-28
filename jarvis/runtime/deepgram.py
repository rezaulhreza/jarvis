"""Deepgram speech-to-text and text-to-speech. Deepgram has its own API, not the OpenAI one.

Routes are ``deepgram/<model>``, or ``deepgram`` alone for the default models. For
text-to-speech the model is the voice: ``flux-*`` voices are served on ``/v2/speak``
and ``aura-*`` voices on ``/v1/speak``. Speech-to-text uses ``/v1/listen``; the Flux
speech-to-text models take streaming audio only, so they cannot be used here.

https://developers.deepgram.com/reference/speech-to-text/listen-pre-recorded
https://developers.deepgram.com/reference/speech-to-text/listen-flux
https://developers.deepgram.com/reference/speak/v-2/audio/generate
https://developers.deepgram.com/reference/text-to-speech/speak-request
https://developers.deepgram.com/docs/keyterm
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Iterator
from typing import Any

import httpx

from ..llm.base import Provider

STT_MODEL = "nova-3"
TTS_MODEL = "flux-haley-en"
MAX_TEXT = 2000  # characters in one speak request: the documented limit of the Aura voices
MAX_KEY_TERMS = 100
_VOICE_PREFIXES = ("flux-", "aura-")


class DeepgramError(Exception):
    pass


def _headers(provider: Provider, content_type: str) -> dict[str, str]:
    if not provider.api_key:
        raise DeepgramError("Deepgram has no API key. Set DEEPGRAM_API_KEY, or add the key in settings.")
    return {"Authorization": f"Token {provider.api_key}", "Content-Type": content_type}


def _base_url(provider: Any) -> str:
    return str(provider.base_url).rstrip("/")


def _failed(what: str, response: httpx.Response) -> DeepgramError:
    """Deepgram writes the reason as ``err_msg``, ``message`` or ``reason``, depending on the endpoint."""
    try:
        body = response.json()
    except ValueError:
        body = None
    message = None
    if isinstance(body, dict):
        message = body.get("err_msg") or body.get("message") or body.get("reason")
    return DeepgramError(f"{what} failed ({response.status_code}): {str(message or response.text.strip())[:400]}")


def _key_terms(vocabulary: Any) -> list[str]:
    if not isinstance(vocabulary, list):
        return []
    terms = [term.strip() for term in vocabulary if isinstance(term, str) and term.strip()]
    return terms[:MAX_KEY_TERMS]


async def transcribe(provider: Provider, model: str | None, audio: bytes, mime: str, language: str | None = None,
                     vocabulary: Any = None) -> str:
    model = model or STT_MODEL
    if model.startswith("flux-"):
        raise DeepgramError(f"Deepgram's {model} is streaming only, so it cannot transcribe a recording. "
                            f"Set `voice.stt` to deepgram/{STT_MODEL}.")
    params: dict[str, Any] = {"model": model, "smart_format": "true"}
    if language:
        params["language"] = language
    if model.startswith("nova-3"):  # older models take `keywords`, which works differently
        terms = _key_terms(vocabulary)
        if terms:
            params["keyterm"] = terms
    headers = _headers(provider, mime)
    try:
        async with httpx.AsyncClient(timeout=60) as client:
            response = await client.post(f"{_base_url(provider)}/v1/listen", params=params, headers=headers,
                                         content=audio)
    except httpx.HTTPError as exc:
        raise DeepgramError("Cannot reach Deepgram for speech-to-text. Check the network, or set `voice.stt` "
                            "to local to use the built-in voice.") from exc
    if response.status_code >= 400:
        raise _failed("Speech-to-text", response)
    try:
        return str(response.json()["results"]["channels"][0]["alternatives"][0]["transcript"]).strip()
    except (ValueError, KeyError, IndexError, TypeError) as exc:
        raise DeepgramError("Deepgram sent a transcript that Jarvis cannot read.") from exc


def _voice_model(route_model: str | None, *voices: Any) -> str:
    """The first of ``voices`` that is a Deepgram voice, else the route's model. Other voice names,
    such as a built-in voice left in settings, are not Deepgram's."""
    for voice in voices:
        if isinstance(voice, str) and voice.startswith(_VOICE_PREFIXES):
            return voice
    return route_model or TTS_MODEL


def _parts(text: str) -> Iterator[str]:
    """``text`` in pieces of at most MAX_TEXT characters, cut after a sentence when possible."""
    while len(text) > MAX_TEXT:
        head = text[:MAX_TEXT + 1]
        sentence = max(head.rfind(mark) for mark in (". ", "! ", "? ", "\n"))
        cut = sentence + 1 if sentence > 0 else head.rfind(" ")
        if cut <= 0:
            cut = MAX_TEXT
        yield text[:cut].strip()
        text = text[cut:].strip()
    if text:
        yield text


async def speak(provider: Provider, route_model: str | None, text: str, *voices: Any) -> AsyncIterator[bytes]:
    """MP3 audio for ``text``, streamed. MP3 parts can be joined, so long text needs no other format."""
    model = _voice_model(route_model, *voices)
    version = "v2" if model.startswith("flux-") else "v1"
    url = f"{_base_url(provider)}/{version}/speak"
    headers = _headers(provider, "application/json")
    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(60, connect=10)) as client:
            for part in _parts(text):
                async with client.stream("POST", url, params={"model": model, "encoding": "mp3"}, headers=headers,
                                         json={"text": part}) as response:
                    if response.status_code >= 400:
                        await response.aread()
                        raise _failed("Text-to-speech", response)
                    async for chunk in response.aiter_bytes():
                        yield chunk
    except httpx.HTTPError as exc:
        raise DeepgramError("Cannot reach Deepgram for text-to-speech. Check the network, or set `voice.tts` "
                            "to local to use the built-in voice.") from exc
