"""Speech and image generation through any OpenAI-compatible server, or the built-in voice.

Settings hold routes of the form ``provider/model``: ``voice.stt``, ``voice.tts`` and
``media.image``. The provider can be a cloud API or a local server that exposes the
same endpoints. ``voice.stt: local`` and ``voice.tts: local`` pick the built-in voice
(``runtime/local_voice.py``), which is also the default once it is installed.
"""

from __future__ import annotations

import base64
import time
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import httpx

from ..llm import ProviderError, Registry
from ..llm.openai_compat import OpenAICompatProvider, _error_message
from ..llm.speech import SpeechProvider
from . import deepgram, elevenlabs, local_voice, transcript
from .config import data_dir

NO_STT = ("Speech-to-text is not set up. Run `jarvis voice setup` to install the built-in voice, "
          "or set `voice.stt` to a speech server.")
NO_TTS = ("Text-to-speech is not set up. Run `jarvis voice setup` to install the built-in voice, "
          "or set `voice.tts` to a speech server.")


class MediaError(Exception):
    pass


def voice_engine(registry: Registry, what: str) -> str | None:
    """Who does ``stt`` or ``tts``: "local", "server" (a provider/model route) or None (nothing set up).

    ``local`` in settings always means the built-in voice. An empty setting means the built-in
    voice when it is installed.
    """
    value = registry.settings.section("voice").get(what)
    if isinstance(value, str) and value.strip():
        return "local" if value.strip() == "local" else "server"
    return "local" if local_voice.ready(what) else None


def _nothing_set_up(what: str, otherwise: str) -> str:
    """Why nothing does ``stt`` or ``tts``. The built-in voice may be off, or still downloading."""
    if local_voice.is_disabled() or local_voice.background.active() or local_voice.locked():
        return local_voice.not_ready_message(what)
    return otherwise


def speech_type(registry: Registry) -> str:
    """The content type of what ``speak`` yields."""
    return "audio/wav" if voice_engine(registry, "tts") == "local" else "audio/mpeg"


def _elevenlabs(registry: Registry, what: str) -> tuple[SpeechProvider, str] | None:
    """The provider and model when the ``stt`` or ``tts`` route is ElevenLabs."""
    parsed = registry.split_route(registry.settings.section("voice").get(what))
    if parsed is None:
        return None
    provider = registry.get(parsed[0])
    if not isinstance(provider, SpeechProvider) or provider.spec.id != "elevenlabs":
        return None
    if not parsed[1]:
        raise MediaError(f"No {provider.spec.label} model is set. Set `voice.{what}` to provider/model in settings.")
    return provider, parsed[1]


def _endpoint(registry: Registry, route: Any, what: str, setting: str) -> tuple[OpenAICompatProvider, str]:
    parsed = registry.split_route(route if isinstance(route, str) else None)
    if parsed is None or not parsed[1]:
        raise MediaError(f"No {what} model is set. Set `{setting}` to provider/model in settings.")
    provider = registry.get(parsed[0])
    if not isinstance(provider, OpenAICompatProvider):
        raise MediaError(f"{provider.spec.label} cannot be used for {what}. Pick an OpenAI-compatible provider.")
    return provider, parsed[1]


def _deepgram(registry: Registry, route: Any) -> tuple[str, str | None] | None:
    """The route split, when it names Deepgram, which has its own API (``runtime/deepgram.py``)."""
    parsed = registry.split_route(route if isinstance(route, str) else None)
    return parsed if parsed and parsed[0] == "deepgram" else None


def _fail(what: str, response: httpx.Response) -> MediaError:
    return MediaError(f"{what} failed ({response.status_code}): {_error_message(response.text)}")


async def transcribe(registry: Registry, audio: bytes, filename: str, mime: str, language: str | None = None) -> str:
    """What was said, cleaned up as the user's voice settings ask."""
    text = await _heard(registry, audio, filename, mime, language)
    return transcript.clean(text, registry.settings.section("voice"))


async def _heard(registry: Registry, audio: bytes, filename: str, mime: str, language: str | None) -> str:
    engine = voice_engine(registry, "stt")
    if engine is None:
        raise MediaError(_nothing_set_up("stt", NO_STT))
    if engine == "local":
        if not local_voice.ready("stt"):
            raise MediaError(local_voice.not_ready_message("stt"))
        try:
            return await local_voice.transcribe(audio, filename, mime)
        except local_voice.VoiceError as exc:
            raise MediaError(str(exc)) from exc
    settings = registry.settings.section("voice")
    if route := _deepgram(registry, settings.get("stt")):
        try:
            return await deepgram.transcribe(registry.get(route[0]), route[1], audio, mime, language,
                                             settings.get("vocabulary"))
        except deepgram.DeepgramError as exc:
            raise MediaError(str(exc)) from exc
    if eleven := _elevenlabs(registry, "stt"):
        try:
            return await elevenlabs.transcribe(*eleven, audio, filename, mime, language, settings.get("vocabulary"))
        except elevenlabs.ElevenLabsError as exc:
            raise MediaError(str(exc)) from exc
    provider, model = _endpoint(registry, settings.get("stt"), "speech-to-text", "voice.stt")
    headers = {"Authorization": f"Bearer {provider.api_key}"} if provider.api_key else {}
    data = {"model": model, "response_format": "json"}
    if language:
        data["language"] = language
    if words := transcript.vocabulary(registry.settings.section("voice")):
        data["prompt"] = ", ".join(words)
    try:
        async with httpx.AsyncClient(timeout=60) as client:
            response = await client.post(f"{provider.base_url}/audio/transcriptions", headers=headers, data=data,
                                         files={"file": (filename, audio, mime)})
    except httpx.HTTPError as exc:
        raise MediaError(f"Cannot reach {provider.spec.label} for speech-to-text. Start it, or run "
                         "`jarvis voice setup` and set `voice.stt` to local to use the built-in voice.") from exc
    if response.status_code >= 400:
        raise _fail("Speech-to-text", response)
    try:
        return str(response.json().get("text", "")).strip()
    except ValueError:
        return response.text.strip()


async def speak(registry: Registry, text: str, voice: str | None = None) -> AsyncIterator[bytes]:
    """Audio for ``text``, streamed, so playback can start before synthesis ends.

    MP3 from a speech server or ElevenLabs, WAV from the built-in voice. ``speech_type()`` says which.
    """
    settings = registry.settings.section("voice")
    engine = voice_engine(registry, "tts")
    if engine is None:
        raise MediaError(_nothing_set_up("tts", NO_TTS))
    if engine == "local":
        if not local_voice.ready("tts"):
            raise MediaError(local_voice.not_ready_message("tts"))
        try:
            async for chunk in local_voice.speak(text, local_voice.pick_voice(voice or settings.get("voice"))):
                yield chunk
        except local_voice.VoiceError as exc:
            raise MediaError(str(exc)) from exc
        return
    if route := _deepgram(registry, settings.get("tts")):
        try:
            async for chunk in deepgram.speak(registry.get(route[0]), route[1], text, voice, settings.get("voice")):
                yield chunk
        except deepgram.DeepgramError as exc:
            raise MediaError(str(exc)) from exc
        return
    if eleven := _elevenlabs(registry, "tts"):
        try:
            async for chunk in elevenlabs.speak(*eleven, text, voice or settings.get("voice")):
                yield chunk
        except elevenlabs.ElevenLabsError as exc:
            raise MediaError(str(exc)) from exc
        return
    provider, model = _endpoint(registry, settings.get("tts"), "text-to-speech", "voice.tts")
    headers = {"Content-Type": "application/json"}
    if provider.api_key:
        headers["Authorization"] = f"Bearer {provider.api_key}"
    payload = {"model": model, "input": text, "voice": voice or settings.get("voice") or "alloy", "response_format": "mp3"}
    client = httpx.AsyncClient(timeout=httpx.Timeout(60, connect=10))
    try:
        async with client.stream("POST", f"{provider.base_url}/audio/speech", headers=headers, json=payload) as response:
            if response.status_code >= 400:
                await response.aread()
                raise _fail("Text-to-speech", response)
            async for chunk in response.aiter_bytes():
                yield chunk
    except httpx.HTTPError as exc:
        raise MediaError(f"Cannot reach {provider.spec.label} for text-to-speech. Start it, or run "
                         "`jarvis voice setup` and set `voice.tts` to local to use the built-in voice.") from exc
    finally:
        await client.aclose()


async def generate_image(registry: Registry, prompt: str, size: str | None = None) -> Path:
    provider, model = _endpoint(registry, registry.settings.section("media").get("image"), "image", "media.image")
    headers = {"Content-Type": "application/json"}
    if provider.api_key:
        headers["Authorization"] = f"Bearer {provider.api_key}"
    payload: dict[str, Any] = {"model": model, "prompt": prompt, "n": 1}
    if size:
        payload["size"] = size
    try:
        async with httpx.AsyncClient(timeout=180) as client:
            response = await client.post(f"{provider.base_url}/images/generations", headers=headers, json=payload)
            if response.status_code >= 400:
                raise _fail("Image generation", response)
            rows = response.json().get("data") or []
            if not rows:
                raise MediaError("The server sent no image.")
            if rows[0].get("b64_json"):
                data = base64.b64decode(rows[0]["b64_json"])
            elif rows[0].get("url"):
                download = await client.get(rows[0]["url"])
                download.raise_for_status()
                data = download.content
            else:
                raise MediaError("The server sent no image.")
    except (httpx.HTTPError, ValueError) as exc:
        raise MediaError(f"Image generation with {provider.spec.label} failed: {exc.__class__.__name__}") from exc
    folder = data_dir() / "generated"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"image-{int(time.time() * 1000)}.png"
    path.write_bytes(data)
    return path


def capabilities(registry: Registry) -> dict[str, Any]:
    """Which optional features can run. The UIs use this to show or hide controls.

    ``stt``, ``tts`` and ``image`` are true when the feature works now. ``stt_engine`` and
    ``tts_engine`` say who does it ("local", "server" or None), ``speech_type`` is the content
    type of ``/api/voice/speak``, and ``voices`` lists the built-in voices when they are in use.
    """
    def ready(route: Any) -> bool:
        parsed = registry.split_route(route if isinstance(route, str) else None)
        return bool(parsed and (parsed[1] or parsed[0] == "deepgram"))  # Deepgram has default models
    voice = registry.settings.section("voice")
    works: dict[str, bool] = {}
    engines: dict[str, str | None] = {}
    for what in ("stt", "tts"):
        engines[what] = voice_engine(registry, what)
        works[what] = local_voice.ready(what) if engines[what] == "local" else ready(voice.get(what))
    local_tts = engines["tts"] == "local" and works["tts"]
    return {"stt": works["stt"], "tts": works["tts"], "image": ready(registry.settings.section("media").get("image")),
            "stt_engine": engines["stt"], "tts_engine": engines["tts"],
            "speech_type": speech_type(registry) if works["tts"] else None,
            "voices": local_voice.voices() if local_tts else [],
            "voice": local_voice.pick_voice(voice.get("voice")) if local_tts else voice.get("voice")}


__all__ = ["MediaError", "ProviderError", "capabilities", "generate_image", "speak", "speech_type", "transcribe",
           "voice_engine"]
