"""Deepgram for speech-to-text and text-to-speech. A mock transport stands in for the API."""

import asyncio
import json

import httpx
import pytest

from jarvis.runtime import media

LISTEN = {"results": {"channels": [{"alternatives": [{"transcript": " Hello there. "}]}]}}


class FakeAPI:
    """Records each request and answers with ``reply``."""

    def __init__(self):
        self.requests: list[httpx.Request] = []
        self.reply = lambda request: httpx.Response(200, json=LISTEN) if request.url.path.endswith("listen") \
            else httpx.Response(200, content=b"mp3-bytes")

    def __call__(self, request: httpx.Request) -> httpx.Response:
        request.read()
        self.requests.append(request)
        return self.reply(request)


@pytest.fixture
def api(monkeypatch):
    fake = FakeAPI()
    real = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient",
                        lambda *args, **kwargs: real(*args, **kwargs, transport=httpx.MockTransport(fake)))
    monkeypatch.setenv("DEEPGRAM_API_KEY", "test-key")
    return fake


def use(services, **voice):
    services.settings.set_section("voice", voice)
    return services.registry


def hear(registry, language=None):
    return asyncio.run(media.transcribe(registry, b"audio-bytes", "a.webm", "audio/webm", language))


def say(registry, text="Hello.", voice=None):
    async def collect():
        return b"".join([chunk async for chunk in media.speak(registry, text, voice)])
    return asyncio.run(collect())


@pytest.mark.parametrize(("model", "path"), [
    ("flux-haley-en", "/v2/speak"),
    ("aura-2-thalia-en", "/v1/speak"),
    ("aura-asteria-en", "/v1/speak"),
])
def test_the_voice_name_picks_the_speak_endpoint(services, api, model, path):
    registry = use(services, tts=f"deepgram/{model}")
    assert say(registry) == b"mp3-bytes"
    request = api.requests[0]
    assert request.method == "POST"
    assert str(request.url) == f"https://api.deepgram.com{path}?model={model}&encoding=mp3"
    assert request.headers["authorization"] == "Token test-key"
    assert json.loads(request.content) == {"text": "Hello."}
    assert media.speech_type(registry) == "audio/mpeg"


def test_a_deepgram_voice_replaces_the_route_model(services, api):
    registry = use(services, tts="deepgram/aura-2-thalia-en")
    say(registry, voice="flux-kit-en")
    assert api.requests[0].url.path == "/v2/speak" and api.requests[0].url.params["model"] == "flux-kit-en"
    use(services, tts="deepgram/aura-2-thalia-en", voice="aura-2-draco-en")
    say(registry)
    assert api.requests[1].url.params["model"] == "aura-2-draco-en"


@pytest.mark.parametrize("voice", ["alloy", "george"])
def test_another_providers_voice_name_is_ignored(services, api, voice):
    say(use(services, tts="deepgram/aura-2-thalia-en", voice=voice))
    assert api.requests[0].url.params["model"] == "aura-2-thalia-en"


def test_the_provider_alone_uses_the_default_models(services, api):
    registry = use(services, stt="deepgram", tts="deepgram")
    hear(registry)
    say(registry)
    assert [r.url.params["model"] for r in api.requests] == ["nova-3", "flux-haley-en"]
    caps = media.capabilities(registry)
    assert caps["stt"] and caps["tts"] and caps["speech_type"] == "audio/mpeg"


def test_long_text_is_sent_in_parts_that_fit(services, api):
    text = " ".join(["A sentence of words."] * 250)  # about 5,000 characters
    api.reply = lambda request: httpx.Response(200, content=b"part;")
    audio = say(use(services, tts="deepgram/aura-2-thalia-en"), text)
    parts = [json.loads(r.content)["text"] for r in api.requests]
    assert len(parts) == 3 and all(len(part) <= 2000 for part in parts)
    assert " ".join(parts) == text and all(part.endswith(".") for part in parts)
    assert audio == b"part;part;part;"


def test_text_without_spaces_is_still_cut_to_fit(services, api):
    say(use(services, tts="deepgram/aura-2-thalia-en"), "x" * 4100)
    assert [len(json.loads(r.content)["text"]) for r in api.requests] == [2000, 2000, 100]


def test_transcribe_sends_the_audio_and_returns_plain_text(services, api):
    assert hear(use(services, stt="deepgram/nova-3")) == "Hello there."
    request = api.requests[0]
    assert request.url.path == "/v1/listen"
    assert dict(request.url.params) == {"model": "nova-3", "smart_format": "true"}
    assert request.headers["authorization"] == "Token test-key"
    assert request.headers["content-type"] == "audio/webm"
    assert request.content == b"audio-bytes"


def test_transcribe_passes_the_language(services, api):
    hear(use(services, stt="deepgram/nova-3"), "fr")
    assert api.requests[0].url.params["language"] == "fr"


def test_vocabulary_is_sent_as_key_terms(services, api):
    hear(use(services, stt="deepgram/nova-3", vocabulary=["Jarvis", " customer service ", "", 7]))
    assert api.requests[0].url.params.get_list("keyterm") == ["Jarvis", "customer service"]


@pytest.mark.parametrize("vocabulary", [None, [], "Jarvis"])
def test_no_key_terms_without_a_vocabulary_list(services, api, vocabulary):
    extra = {} if vocabulary is None else {"vocabulary": vocabulary}
    hear(use(services, stt="deepgram/nova-3", **extra))
    assert "keyterm" not in api.requests[0].url.params


def test_key_terms_stop_at_one_hundred(services, api):
    hear(use(services, stt="deepgram/nova-3", vocabulary=[f"term{n}" for n in range(130)]))
    assert len(api.requests[0].url.params.get_list("keyterm")) == 100


def test_older_models_get_no_key_terms(services, api):
    hear(use(services, stt="deepgram/nova-2", vocabulary=["Jarvis"]))
    assert "keyterm" not in api.requests[0].url.params


def test_flux_speech_to_text_is_refused_with_advice(services, api):
    with pytest.raises(media.MediaError, match="streaming only.*deepgram/nova-3"):
        hear(use(services, stt="deepgram/flux-general-en"))
    assert api.requests == []


def test_silence_gives_empty_text(services, api):
    api.reply = lambda request: httpx.Response(
        200, json={"results": {"channels": [{"alternatives": [{"transcript": ""}]}]}})
    assert hear(use(services, stt="deepgram/nova-3")) == ""


@pytest.mark.parametrize("reply", [
    httpx.Response(200, text="not json"),
    httpx.Response(200, json={"results": {"channels": []}}),
    httpx.Response(200, json=["unexpected"]),
])
def test_an_unreadable_answer_is_a_media_error(services, api, reply):
    api.reply = lambda request: reply
    with pytest.raises(media.MediaError, match="cannot read"):
        hear(use(services, stt="deepgram/nova-3"))


@pytest.mark.parametrize(("body", "message"), [
    ({"err_code": "INVALID_AUTH", "err_msg": "Invalid credentials."}, "Invalid credentials."),
    ({"category": "x", "message": "Bad model.", "details": "y"}, "Bad model."),
    ({"error": "Bad Request", "reason": "No such voice."}, "No such voice."),
])
def test_an_api_error_shows_the_status_and_message(services, api, body, message):
    api.reply = lambda request: httpx.Response(401, json=body)
    registry = use(services, stt="deepgram/nova-3", tts="deepgram/flux-haley-en")
    with pytest.raises(media.MediaError) as heard:
        hear(registry)
    with pytest.raises(media.MediaError) as said:
        say(registry)
    assert str(heard.value) == f"Speech-to-text failed (401): {message}"
    assert str(said.value) == f"Text-to-speech failed (401): {message}"


def test_an_unreachable_server_is_a_media_error(services, api):
    def refuse(request):
        raise httpx.ConnectError("refused", request=request)
    api.reply = refuse
    registry = use(services, stt="deepgram/nova-3", tts="deepgram/flux-haley-en")
    with pytest.raises(media.MediaError, match="Cannot reach Deepgram for speech-to-text"):
        hear(registry)
    with pytest.raises(media.MediaError, match="Cannot reach Deepgram for text-to-speech"):
        say(registry)


def test_a_missing_key_is_reported_before_any_request(services, api, monkeypatch):
    monkeypatch.delenv("DEEPGRAM_API_KEY")
    with pytest.raises(media.MediaError, match="DEEPGRAM_API_KEY"):
        hear(use(services, stt="deepgram/nova-3"))
    assert api.requests == []


def test_a_base_url_in_settings_is_used(services, api):
    services.settings.set_provider("deepgram", base_url="https://api.eu.deepgram.com")
    hear(use(services, stt="deepgram/nova-3"))
    assert api.requests[0].url.host == "api.eu.deepgram.com" and api.requests[0].url.path == "/v1/listen"


def test_deepgram_is_never_offered_for_chat(services, monkeypatch):
    monkeypatch.setenv("DEEPGRAM_API_KEY", "test-key")
    provider = services.registry.get("deepgram")
    status = asyncio.run(provider.status())
    assert not status.ready and "speech only" in status.detail.lower() and "voice.stt" in status.hint
    assert asyncio.run(provider.list_models()) == []


def test_a_deepgram_transcript_gets_the_word_clean_up(services, api):
    api.reply = lambda request: httpx.Response(200, json={"results": {"channels": [{"alternatives": [
        {"transcript": "um the deploy uses open code"}]}]}})
    registry = use(services, stt="deepgram/nova-3", replace={"open code": "OpenCode"})
    assert hear(registry) == "the deploy uses OpenCode"
