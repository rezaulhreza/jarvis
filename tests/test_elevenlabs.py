"""ElevenLabs speech: the requests sent, the answers read, and the errors. No network."""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest

from jarvis.llm import ProviderError
from jarvis.runtime import media


@pytest.fixture
def eleven(services, monkeypatch):
    """Returns serve(handler) -> (registry, requests). ElevenLabs is the route for both directions."""
    monkeypatch.setenv("ELEVENLABS_API_KEY", "test-key")
    services.settings.set_section("voice", {"tts": "elevenlabs/eleven_flash_v2_5", "voice": "voice123"})
    real_client = httpx.AsyncClient

    def serve(handler):
        requests: list[httpx.Request] = []

        def record(request: httpx.Request) -> httpx.Response:
            requests.append(request)
            return handler(request)

        monkeypatch.setattr(httpx, "AsyncClient",
                            lambda **kwargs: real_client(transport=httpx.MockTransport(record), **kwargs))
        return services.registry, requests

    return serve


def _speak(registry, text="Hello", voice=None) -> bytes:
    async def run() -> bytes:
        return b"".join([chunk async for chunk in media.speak(registry, text, voice)])

    return asyncio.run(run())


def _audio(request):
    return httpx.Response(200, content=b"mp3-bytes")


def test_speak_sends_the_voice_in_the_url_and_the_key_in_its_header(eleven):
    registry, requests = eleven(_audio)
    assert _speak(registry) == b"mp3-bytes"
    request = requests[0]
    assert request.method == "POST"
    assert str(request.url) == ("https://api.elevenlabs.io/v1/text-to-speech/voice123/stream"
                                "?output_format=mp3_44100_128")
    assert request.headers["xi-api-key"] == "test-key"
    assert "authorization" not in request.headers
    assert json.loads(request.read()) == {"text": "Hello", "model_id": "eleven_flash_v2_5"}
    assert media.speech_type(registry) == "audio/mpeg"


def test_a_voice_asked_for_wins_and_cannot_change_the_url_path(eleven):
    registry, requests = eleven(_audio)
    _speak(registry, voice="a/b?c")
    assert requests[0].url.raw_path.startswith(b"/v1/text-to-speech/a%2Fb%3Fc/stream?")


@pytest.mark.parametrize("value", ["", "  "])
def test_speak_without_a_voice_says_what_to_set(eleven, services, value):
    registry, requests = eleven(_audio)
    services.settings.set_section("voice", {"tts": "elevenlabs/eleven_flash_v2_5", "voice": value})
    with pytest.raises(media.MediaError, match="Set `voice.voice` to an ElevenLabs voice id"):
        _speak(registry)
    assert not requests


def test_a_route_without_a_model_names_the_setting(eleven, services):
    registry, _ = eleven(_audio)
    services.settings.set_section("voice", {"tts": "elevenlabs", "voice": "voice123"})
    with pytest.raises(media.MediaError, match="voice.tts"):
        _speak(registry)


def test_no_key_says_which_one_to_set(eleven, monkeypatch):
    registry, requests = eleven(_audio)
    monkeypatch.delenv("ELEVENLABS_API_KEY")
    with pytest.raises(media.MediaError, match="ELEVENLABS_API_KEY"):
        _speak(registry)
    assert not requests


def test_a_saved_key_and_server_address_are_used(eleven, services, monkeypatch):
    registry, requests = eleven(_audio)
    monkeypatch.delenv("ELEVENLABS_API_KEY")
    services.settings.set_provider("elevenlabs", api_key="saved-key", base_url="https://eu.example/v1/")
    _speak(registry)
    assert requests[0].headers["xi-api-key"] == "saved-key"
    assert str(requests[0].url).startswith("https://eu.example/v1/text-to-speech/")


@pytest.mark.parametrize(("body", "shown"), [
    ({"detail": {"status": "quota_exceeded", "message": "Not enough credits."}}, "Not enough credits."),
    ({"detail": [{"loc": ["body", "text"], "msg": "Field required", "type": "missing"}]}, "Field required"),
    ({"detail": "Voice not found."}, "Voice not found."),
])
def test_an_error_answer_shows_its_message(eleven, body, shown):
    registry, _ = eleven(lambda request: httpx.Response(422, json=body))
    with pytest.raises(media.MediaError) as caught:
        _speak(registry)
    assert str(caught.value) == f"Text-to-speech failed (422): {shown}"


def test_an_error_answer_that_is_not_json_is_shown_as_text(eleven):
    registry, _ = eleven(lambda request: httpx.Response(502, text="Bad gateway"))
    with pytest.raises(media.MediaError, match=r"failed \(502\): Bad gateway"):
        _speak(registry)


def test_no_connection_is_reported(eleven):
    def down(request):
        raise httpx.ConnectError("down", request=request)

    registry, _ = eleven(down)
    with pytest.raises(media.MediaError, match="Cannot reach ElevenLabs"):
        _speak(registry)


def test_elevenlabs_is_for_speech_only(services, monkeypatch):
    """It must never be offered or picked as a chat provider, with or without a key."""
    monkeypatch.setenv("ELEVENLABS_API_KEY", "test-key")
    provider = services.registry.get("elevenlabs")
    assert provider.spec.key_env == ("ELEVENLABS_API_KEY",) and provider.key_source == "env:ELEVENLABS_API_KEY"
    status = asyncio.run(provider.status())
    assert not status.ready and "speech only" in status.detail.lower() and "voice.tts" in status.hint
    assert asyncio.run(provider.list_models()) == []

    async def chat():
        async for _ in provider.stream(None):
            pass

    with pytest.raises(ProviderError, match="speech only"):
        asyncio.run(chat())


def test_elevenlabs_cannot_make_images(eleven, services):
    registry, _ = eleven(_audio)
    services.settings.set_section("media", {"image": "elevenlabs/anything"})
    with pytest.raises(media.MediaError, match="cannot be used for image"):
        asyncio.run(media.generate_image(registry, "a cat"))
