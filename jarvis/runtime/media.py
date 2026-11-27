"""Speech and image generation through any OpenAI-compatible server.

Nothing here names a model. Settings hold routes of the form ``provider/model``:
``voice.stt``, ``voice.tts`` and ``media.image``. The provider can be a cloud
API or a local server that exposes the same endpoints.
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
from .config import data_dir


class MediaError(Exception):
    pass


def _endpoint(registry: Registry, route: Any, what: str, setting: str) -> tuple[OpenAICompatProvider, str]:
    parsed = registry.split_route(route if isinstance(route, str) else None)
    if parsed is None or not parsed[1]:
        raise MediaError(f"No {what} model is set. Set `{setting}` to provider/model in settings.")
    provider = registry.get(parsed[0])
    if not isinstance(provider, OpenAICompatProvider):
        raise MediaError(f"{provider.spec.label} cannot be used for {what}. Pick an OpenAI-compatible provider.")
    return provider, parsed[1]


def _fail(what: str, response: httpx.Response) -> MediaError:
    return MediaError(f"{what} failed ({response.status_code}): {_error_message(response.text)}")


async def transcribe(registry: Registry, audio: bytes, filename: str, mime: str, language: str | None = None) -> str:
    provider, model = _endpoint(registry, registry.settings.section("voice").get("stt"), "speech-to-text", "voice.stt")
    headers = {"Authorization": f"Bearer {provider.api_key}"} if provider.api_key else {}
    data = {"model": model, "response_format": "json"}
    if language:
        data["language"] = language
    try:
        async with httpx.AsyncClient(timeout=60) as client:
            response = await client.post(f"{provider.base_url}/audio/transcriptions", headers=headers, data=data,
                                         files={"file": (filename, audio, mime)})
    except httpx.HTTPError as exc:
        raise MediaError(f"Cannot reach {provider.spec.label} for speech-to-text.") from exc
    if response.status_code >= 400:
        raise _fail("Speech-to-text", response)
    try:
        return str(response.json().get("text", "")).strip()
    except ValueError:
        return response.text.strip()


async def speak(registry: Registry, text: str, voice: str | None = None) -> AsyncIterator[bytes]:
    """MP3 audio for ``text``, streamed, so playback can start before synthesis ends."""
    settings = registry.settings.section("voice")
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
        raise MediaError(f"Cannot reach {provider.spec.label} for text-to-speech.") from exc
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


def capabilities(registry: Registry) -> dict[str, bool]:
    """Which optional features have a model set. The UIs use this to show or hide controls."""
    def ready(route: Any) -> bool:
        parsed = registry.split_route(route if isinstance(route, str) else None)
        return bool(parsed and parsed[1])
    voice = registry.settings.section("voice")
    return {"stt": ready(voice.get("stt")), "tts": ready(voice.get("tts")),
            "image": ready(registry.settings.section("media").get("image"))}


__all__ = ["MediaError", "ProviderError", "capabilities", "generate_image", "speak", "transcribe"]
