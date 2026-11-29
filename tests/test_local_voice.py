"""The built-in voice, with fake engines, a fake microphone and fake downloads. Nothing here downloads a model."""

import asyncio
import hashlib
import io
import tarfile
import wave

import httpx
import pytest
from click.testing import CliRunner
from fastapi.testclient import TestClient

from jarvis.runtime import local_voice, media
from jarvis.server.app import create_app
from jarvis.tui.app import JarvisApp, Note

from .conftest import FakeProvider, say


class FakeEngine:
    """Hears one fixed sentence and speaks two short pieces of audio for any text."""

    def __init__(self, heard: str = "hello there") -> None:
        self.heard = heard
        self.transcribed: list[tuple[int, int, int]] = []
        self.spoken: list[tuple[str, str]] = []

    def transcribe_pcm(self, pcm: bytes, rate: int, channels: int = 1) -> str:
        self.transcribed.append((len(pcm), rate, channels))
        return self.heard

    def speak_pcm(self, text, voice, emit):
        self.spoken.append((text, voice))
        emit(b"\x01\x00" * 240)
        emit(b"\x02\x00" * 240)


def install_fake_models() -> None:
    """Put empty model files where the real ones go, so Jarvis sees the built-in voice as installed."""
    for item in (local_voice.STT, local_voice.TTS):
        folder = local_voice.root() / item.target
        folder.mkdir(parents=True, exist_ok=True)
        for name in item.keep:
            (folder / name).write_bytes(b"model")


@pytest.fixture
def engine(services, monkeypatch):
    """The built-in voice as installed, with a fake engine in place of sherpa-onnx."""
    install_fake_models()
    monkeypatch.setattr(local_voice, "engine_installed", lambda: True)
    fake = FakeEngine()
    local_voice.set_engine(fake)
    yield fake
    local_voice.set_engine(None)


@pytest.fixture
def client(services, tmp_path):
    work = tmp_path / "work"
    work.mkdir()
    services.settings.set_provider("fake", base_url="http://fake")
    services.settings.set_chat(provider="fake", model="fake-model")
    with TestClient(create_app(services, cwd=str(work))) as test_client:
        yield test_client


# --- settings and capabilities --------------------------------------------------------


def test_nothing_is_ready_before_set_up(services):
    caps = media.capabilities(services.registry)
    assert caps["stt"] is False and caps["tts"] is False
    assert caps["stt_engine"] is None and caps["tts_engine"] is None and caps["speech_type"] is None


def test_installed_voice_is_the_default(services, engine):
    caps = media.capabilities(services.registry)
    assert caps["stt"] and caps["tts"] and caps["stt_engine"] == caps["tts_engine"] == "local"
    assert caps["speech_type"] == "audio/wav" and caps["voice"] == local_voice.DEFAULT_VOICE
    assert set(caps["voices"]) == set(local_voice.VOICES)


def test_a_server_route_wins_over_the_installed_voice(services, engine):
    services.settings.set_section("voice", {"stt": "ollama/whisper", "tts": "local", "voice": "bm_george"})
    caps = media.capabilities(services.registry)
    assert caps["stt_engine"] == "server" and caps["tts_engine"] == "local" and caps["voice"] == "bm_george"


def test_local_before_set_up_says_what_to_do(services):
    services.settings.set_section("voice", {"stt": "local", "tts": "local"})
    caps = media.capabilities(services.registry)
    assert caps["stt_engine"] == "local" and caps["stt"] is False
    with pytest.raises(media.MediaError, match="jarvis voice setup"):
        asyncio.run(media.transcribe(services.registry, b"RIFF", "a.wav", "audio/wav"))


def test_pick_voice_takes_a_full_or_short_name_and_falls_back_to_the_default(engine):
    assert local_voice.pick_voice("BM_George ") == "bm_george"
    assert local_voice.pick_voice("adam") == "am_adam"
    assert local_voice.pick_voice("alba") == local_voice.DEFAULT_VOICE == "bf_emma"  # a voice of the old model
    assert local_voice.pick_voice(None) == local_voice.DEFAULT_VOICE


# --- the HTTP routes ---------------------------------------------------------------------


def test_routes_without_a_speech_service_answer_one_plain_sentence(client):
    response = client.post("/api/voice/transcribe", files={"file": ("a.webm", b"x", "audio/webm")})
    assert response.status_code == 400 and "jarvis voice setup" in response.json()["detail"]
    response = client.post("/api/voice/speak", json={"text": "hello"})
    assert response.status_code == 400 and "jarvis voice setup" in response.json()["detail"]


def test_speak_streams_wav_from_the_built_in_voice(client, engine):
    response = client.post("/api/voice/speak", json={"text": "Hello there.", "voice": "af_heart"})
    assert response.status_code == 200 and response.headers["content-type"] == "audio/wav"
    body = response.content
    assert body[:4] == b"RIFF" and body[8:12] == b"WAVE" and len(body) == 44 + 960
    assert engine.spoken == [("Hello there.", "af_heart")]


def test_transcribe_reads_wav_with_the_built_in_voice(client, engine):
    audio = local_voice.wav_bytes(b"\x00\x01" * 1600, 16000)
    response = client.post("/api/voice/transcribe", files={"file": ("speech.wav", audio, "audio/wav")})
    assert response.status_code == 200 and response.json() == {"text": "hello there"}
    assert engine.transcribed == [(3200, 16000, 1)]


def test_voice_settings_accept_local_and_show_the_wake_word(client, services):
    services.settings.set_section("voice", {"wake_word": "computer", "wake_word_enabled": True, "elevenlabs_key": "secret"})
    assert client.put("/api/settings/voice", json={"stt": "local", "tts": "local"}).status_code == 200
    voice = client.get("/api/state").json()["sections"]["voice"]
    assert voice["stt"] == "local" and voice["wake_word"] == "computer"
    assert "elevenlabs_key" not in voice and "wake_word_enabled" not in voice


# --- audio --------------------------------------------------------------------------------


def test_wav_round_trip_and_finish():
    pcm = bytes(range(200))
    assert local_voice.decode(local_voice.wav_bytes(pcm, 16000)) == (pcm, 16000, 1)
    streamed = local_voice.wav_header(24000) + pcm
    with wave.open(io.BytesIO(local_voice.finish_wav(streamed))) as reader:
        assert reader.getnframes() == 100 and reader.getframerate() == 24000
    assert local_voice.to_pcm(local_voice.wav_bytes(pcm, 24000)) == pcm


def test_speak_fails_before_any_audio_when_the_engine_makes_none(engine):
    class Silent(FakeEngine):
        def speak_pcm(self, text, voice, emit):
            pass

    local_voice.set_engine(Silent())

    async def first():
        return await local_voice.speak("Hello").__anext__()

    with pytest.raises(local_voice.VoiceError, match="no sound"):
        asyncio.run(first())


# --- sentences for spoken answers ---------------------------------------------------------


def test_sentences_come_out_as_soon_as_they_end():
    cut = local_voice.Sentences()
    assert cut.feed("Hello **there**. How") == ["Hello there."]
    assert cut.feed(" are you?") == []
    assert cut.feed(" Fine.\n- a [link](http://x) item\n") == ["How are you?", "Fine.", "a link item"]
    assert cut.feed("```python\nprint('not this')\n```\nDone") == []
    assert cut.flush() == ["Done"]


def test_spoken_answers_play_each_sentence_in_order():
    played: list[bytes] = []

    class Player:
        playing = False

        def play(self, pcm):
            played.append(pcm)

        def clear(self):
            played.append(b"cleared")

        def close(self):
            pass

    async def synthesize(text):
        return text.encode()

    async def run():
        spoken = local_voice.SpokenAnswers(synthesize, Player())
        spoken.feed("One. Tw")
        spoken.feed("o. Three")
        spoken.finish()
        for _ in range(20):
            await asyncio.sleep(0)
        return spoken

    spoken = asyncio.run(run())
    assert played == [b"One.", b"Two.", b"Three"]
    spoken.stop()
    assert played[-1] == b"cleared"


# --- downloads -----------------------------------------------------------------------------


def archive_bytes(files: dict[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:bz2") as tar:
        for name, data in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return buffer.getvalue()


def fake_items(data: bytes, wav: bytes, bad: bool = False):
    sha = hashlib.sha256(data).hexdigest()
    model = local_voice.Download("Model", "https://example.test/model.tar.bz2", "0" * 64 if bad else sha, len(data),
                                 "model", ("a.onnx", "tokens.txt"))
    voice = local_voice.Download("Voice", "https://example.test/voice.wav", hashlib.sha256(wav).hexdigest(), len(wav),
                                 "voices/one.wav")
    return model, voice


def mock_transport(routes: dict[str, bytes]) -> httpx.MockTransport:
    def handle(request):
        return httpx.Response(200, content=routes[str(request.url)]) if str(request.url) in routes else httpx.Response(404)
    return httpx.MockTransport(handle)


def mock_client(routes: dict[str, bytes]) -> httpx.Client:
    return httpx.Client(transport=mock_transport(routes))


def test_download_checks_and_unpacks_only_the_named_files(services):
    data = archive_bytes({"top/a.onnx": b"weights", "top/tokens.txt": b"t", "top/test_wavs/x.wav": b"no",
                          "../evil.txt": b"no", "top/extra.bin": b"no"})
    wav = local_voice.wav_bytes(b"\x00\x00", 24000)
    model, voice = fake_items(data, wav)
    seen = []
    local_voice.download([model, voice], lambda item, done: seen.append((item.label, done)),
                         client=mock_client({model.url: data, voice.url: wav}))
    folder = local_voice.root()
    assert sorted(path.name for path in (folder / "model").iterdir()) == ["a.onnx", "tokens.txt"]
    assert (folder / "voices" / "one.wav").read_bytes() == wav
    assert not (folder.parent / "evil.txt").exists() and seen[-1] == ("Voice", len(wav))
    assert not [path for path in folder.iterdir() if path.name.startswith(".")]  # no temporary files left


def test_a_download_deletes_the_models_of_the_old_voice(services):
    data = archive_bytes({"top/a.onnx": b"weights", "top/tokens.txt": b"t"})
    model, _ = fake_items(data, b"")
    for name in ("moonshine-base-en-2026-02-27", "pocket-tts-int8-2026-01-26", "voices"):
        (local_voice.root() / name).mkdir(parents=True)
        (local_voice.root() / name / "file").write_bytes(b"old")
    local_voice.download([model], client=mock_client({model.url: data}))
    assert sorted(path.name for path in local_voice.root().iterdir()) == ["installed.json", "model"]


def test_a_checksum_mismatch_deletes_the_download(services):
    data = archive_bytes({"top/a.onnx": b"weights", "top/tokens.txt": b"t"})
    model, _ = fake_items(data, b"", bad=True)
    with pytest.raises(local_voice.VoiceError, match="checksum"):
        local_voice.download([model], client=mock_client({model.url: data}))
    folder = local_voice.root()
    assert not (folder / "model").exists() and not [p for p in folder.iterdir() if p.name.startswith(".")]


def test_setup_command_asks_downloads_and_tests(services, monkeypatch):
    from jarvis import cli

    data = archive_bytes({"top/a.onnx": b"weights", "top/tokens.txt": b"t"})
    wav = local_voice.wav_bytes(b"\x00\x00", 24000)
    model, voice = fake_items(data, wav)
    monkeypatch.setattr(local_voice, "catalog", lambda: [model, voice])
    monkeypatch.setattr(local_voice, "engine_installed", lambda: True)
    real_client = httpx.Client
    monkeypatch.setattr(httpx, "Client", lambda **_: real_client(transport=mock_transport({model.url: data, voice.url: wav})))
    local_voice.set_engine(FakeEngine(heard="Jarvis can hear you, and it can speak to you."))
    try:
        runner = CliRunner()
        refused = runner.invoke(cli.main, ["voice", "setup"], input="n\n")
        assert "Nothing was downloaded" in refused.output and not (local_voice.root() / "model").exists()
        result = runner.invoke(cli.main, ["voice", "setup"], input="y\n")
    finally:
        local_voice.set_engine(None)
    assert result.exit_code == 0, result.output
    assert "MB in all" in result.output and "The built-in voice works." in result.output
    assert (local_voice.root() / "model" / "a.onnx").read_bytes() == b"weights"
    again = CliRunner().invoke(cli.main, ["voice", "setup"], input="")
    assert "already installed" in again.output


def test_setup_without_the_extra_says_how_to_install_it(services, monkeypatch):
    from jarvis import cli

    monkeypatch.setattr(local_voice, "engine_installed", lambda: False)
    result = CliRunner().invoke(cli.main, ["voice", "setup"])
    assert result.exit_code != 0 and "jarvis-ai-assistant[voice]" in result.output


def test_recorder_ends_after_a_pause_in_speech():
    from array import array

    recorder = local_voice.Recorder(rate=1000, quiet_after=0.5)
    listen = recorder._listen()
    next(listen)
    blocks = [array("h", [value] * 100) for value in [10, 10, 10] + [8000] * 5 + [10] * 4]
    for block in blocks:
        listen.send(block)
    assert recorder.heard and not recorder._done.is_set()
    with pytest.raises(StopIteration):  # the listener ends once the speaker has paused long enough
        listen.send(array("h", [10] * 100))
    assert recorder._done.is_set() and len(recorder._pcm) == 13 * 200


def test_recorder_hears_speech_from_the_first_moment():
    from array import array

    recorder = local_voice.Recorder(rate=1000)
    listen = recorder._listen()
    next(listen)
    for _ in range(4):
        listen.send(array("h", [6000] * 100))
    assert recorder.heard


# --- the terminal -----------------------------------------------------------------------------


class FakeRecorder:
    rate = 16000

    def __init__(self) -> None:
        self.stopped = False

    async def record(self) -> bytes:
        return b"\x10\x00" * 3200

    def stop(self) -> None:
        self.stopped = True


def tui(services, tmp_path, steps=()):
    work = tmp_path / "work"
    work.mkdir(exist_ok=True)
    provider = FakeProvider(list(steps))
    services.settings.set_provider("fake", base_url="http://fake")
    services.registry._cache["fake"] = (services.settings.provider("fake"), provider)
    services.settings.set_chat(provider="fake", model="fake-model")
    app = JarvisApp(services, cwd=str(work))
    app.recorder_factory = FakeRecorder
    return app


async def wait_for(pilot, check):
    for _ in range(100):
        await pilot.pause(0.02)
        if check():
            return


async def test_dictation_puts_the_words_in_the_message_box(services, tmp_path, engine):
    app = tui(services, tmp_path)
    async with app.run_test(size=(100, 30)) as pilot:
        app.composer.load_text("Note:")
        await pilot.press("ctrl+t")
        await wait_for(pilot, lambda: "hello there" in app.composer.text)
        assert app.composer.text == "Note: hello there" and app._dictation == ""
        assert engine.transcribed == [(6400, 16000, 1)] and app.turn is None  # the user sends it, not Jarvis


async def test_dictation_without_a_speech_model_says_how_to_get_one(services, tmp_path):
    app = tui(services, tmp_path)
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.press("ctrl+t")
        await wait_for(pilot, lambda: list(app.query(Note)))
        assert "jarvis voice setup" in str(app.query(Note).last().render())


async def test_voice_command_speaks_the_answer_sentence_by_sentence(services, tmp_path, engine):
    played: list[bytes] = []

    class Player:
        playing = False

        def play(self, pcm):
            played.append(pcm)

        def clear(self):
            pass

        def close(self):
            pass

    app = tui(services, tmp_path, [say("First sentence. Second one.")])
    app.player_factory = Player
    async with app.run_test(size=(100, 30)) as pilot:
        app.composer.load_text("/voice")
        await pilot.press("enter")
        await wait_for(pilot, lambda: app._spoken is not None)
        app.composer.load_text("talk to me")
        await pilot.press("enter")
        await wait_for(pilot, lambda: len(played) == 2)
        assert [text for text, _ in engine.spoken] == ["First sentence.", "Second one."]
        assert played[0] == b"\x01\x00" * 240 + b"\x02\x00" * 240
        app.composer.load_text("/voice")
        await pilot.press("enter")
        await wait_for(pilot, lambda: app._spoken is None)
        assert app._spoken is None
