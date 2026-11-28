"""Downloading the built-in voice in the background, and unloading, disabling and re-installing it.

A fake downloader or a mock transport stands in for the network. Nothing here downloads a model.
"""

import asyncio
import threading
import time

import httpx
import pytest
from click.testing import CliRunner

from jarvis.runtime import local_voice, media

from . import test_local_voice as base
from .test_local_voice import archive_bytes, fake_items, install_fake_models, mock_client

client, engine = base.client, base.engine  # the same fixtures


@pytest.fixture(autouse=True)
def quiet_background():
    yield
    local_voice.background.cancel()
    assert local_voice.background.wait(5)
    local_voice.background.reset()


class FakeDownloader:
    """Stands in for ``local_voice.download``: installs empty models, fails, or waits until cancelled."""

    def __init__(self, error: str = "", hold: bool = False) -> None:
        self.error, self.hold = error, hold
        self.calls = 0
        self.started = threading.Event()

    def __call__(self, items=None, progress=None, client=None, cancel=None):
        self.calls += 1
        items = list(items if items is not None else local_voice.missing())
        if progress and items:
            progress(items[0], 100)
        self.started.set()
        while self.hold:
            if cancel is not None and cancel.is_set():
                raise local_voice.Cancelled()
            time.sleep(0.01)
        if self.error:
            raise local_voice.VoiceError(self.error)
        install_fake_models()
        return []


@pytest.fixture
def fresh(services, monkeypatch):
    """The voice extra is there, the models are not, and automatic download is allowed."""
    monkeypatch.setattr(local_voice, "engine_installed", lambda: True)
    monkeypatch.delenv("JARVIS_NO_VOICE_DOWNLOAD", raising=False)
    fake = FakeDownloader()
    monkeypatch.setattr(local_voice, "download", fake)
    return fake


# --- the automatic download ----------------------------------------------------------


def test_first_run_downloads_in_the_background_and_reports_the_result(fresh):
    events = []
    assert local_voice.autostart({}, events.append) is True
    assert local_voice.background.wait(5)
    assert fresh.calls == 1 and not local_voice.missing()
    assert events[0]["download"]["done"] >= 100 and events[-1]["state"] == "installed"
    assert local_voice.autostart({}) is False  # nothing left to do


@pytest.mark.parametrize("section", [{"auto_download": False}, {"auto_download": "false"},
                                     {"stt": "groq/whisper", "tts": "openai/tts"}])
def test_the_automatic_download_can_be_skipped(fresh, section):
    assert local_voice.autostart(section) is False and fresh.calls == 0


def test_the_environment_the_missing_extra_and_disable_also_skip_it(fresh, monkeypatch):
    monkeypatch.setenv("JARVIS_NO_VOICE_DOWNLOAD", "1")
    assert local_voice.autostart({}) is False
    monkeypatch.delenv("JARVIS_NO_VOICE_DOWNLOAD")
    local_voice.disable()
    assert local_voice.autostart({}) is False
    local_voice.enable()
    monkeypatch.setattr(local_voice, "engine_installed", lambda: False)
    assert local_voice.autostart({}) is False and fresh.calls == 0


def test_the_download_does_not_block_and_shows_progress(fresh):
    fresh.hold = True
    assert local_voice.autostart({}) is True  # returns while the download still runs
    assert fresh.started.wait(5)
    info = local_voice.status({})
    assert info["state"] == "downloading" and info["download"]["done"] == 100
    assert info["download"]["total"] == local_voice.download_size(local_voice.catalog())
    assert "downloading" in local_voice.not_ready_message("stt")
    assert local_voice.background.start() is False  # one download at a time


def test_a_failed_download_is_reported_and_can_be_started_again(fresh):
    fresh.error = "The download of Model failed. Check your connection."
    local_voice.background.start()
    assert local_voice.background.wait(5)
    info = local_voice.status({})
    assert info["state"] == "failed" and "Check your connection" in info["error"]
    fresh.error = ""
    assert local_voice.background.start() is True and local_voice.background.wait(5)
    assert local_voice.status({})["state"] == "installed" and local_voice.status({})["error"] == ""


def test_only_one_process_downloads_at_a_time(services):
    with local_voice.download_lock():
        assert local_voice.locked()
        with pytest.raises(local_voice.VoiceError, match="already"):
            local_voice.download([], client=mock_client({}))
    assert not local_voice.locked()


def test_a_second_jarvis_leaves_a_running_download_alone(fresh):
    with local_voice.download_lock():  # another process downloads
        assert local_voice.autostart({}) is False
    assert fresh.calls == 0


# --- resume --------------------------------------------------------------------------


class Broken(httpx.SyncByteStream):
    def __init__(self, data: bytes) -> None:
        self.data = data

    def __iter__(self):
        yield self.data
        raise httpx.ReadError("the connection dropped")


@pytest.mark.parametrize("honours_range", [True, False])
def test_a_download_that_breaks_continues_where_it_stopped(services, honours_range):
    wav = local_voice.wav_bytes(bytes(range(256)) * 20, 24000)
    _, item = fake_items(b"", wav)
    asked = []

    def handle(request):
        asked.append(request.headers.get("range"))
        if len(asked) == 1:
            return httpx.Response(200, stream=Broken(wav[:1000]))
        if honours_range:
            return httpx.Response(206, content=wav[1000:], headers={"content-range": f"bytes 1000-{len(wav) - 1}/{len(wav)}"})
        return httpx.Response(200, content=wav)

    web = httpx.Client(transport=httpx.MockTransport(handle))
    with pytest.raises(local_voice.VoiceError, match="connection"):
        local_voice.download([item], client=web)
    assert local_voice.partial_size(item) == 1000
    seen = []
    local_voice.download([item], lambda _, done: seen.append(done), client=web)
    assert asked == [None, "bytes=1000-"] and seen[-1] == len(wav)
    assert (local_voice.root() / item.target).read_bytes() == wav and local_voice.partial_size(item) == 0


def test_a_complete_partial_file_is_not_downloaded_again(services):
    wav = local_voice.wav_bytes(b"\x00\x01" * 100, 24000)
    _, item = fake_items(b"", wav)
    local_voice.root().mkdir(parents=True)
    local_voice.partial_path(item).write_bytes(wav)
    local_voice.download([item], client=mock_client({}))
    assert (local_voice.root() / item.target).read_bytes() == wav


def test_a_partial_file_that_the_server_cannot_continue_starts_again(services):
    wav = local_voice.wav_bytes(b"\x00\x01" * 100, 24000)
    _, item = fake_items(b"", wav)
    local_voice.root().mkdir(parents=True)
    local_voice.partial_path(item).write_bytes(wav[:50])

    def handle(request):
        return httpx.Response(416) if request.headers.get("range") else httpx.Response(200, content=wav)

    local_voice.download([item], client=httpx.Client(transport=httpx.MockTransport(handle)))
    assert (local_voice.root() / item.target).read_bytes() == wav


def test_cancel_keeps_the_partial_file(services):
    data = archive_bytes({"top/a.onnx": b"weights", "top/tokens.txt": b"t"})
    model, _ = fake_items(data, b"")
    stop = threading.Event()
    stop.set()
    with pytest.raises(local_voice.Cancelled):
        local_voice.download([model], client=mock_client({model.url: data}), cancel=stop)
    assert not (local_voice.root() / "model").exists()


# --- unload, disable, re-install ------------------------------------------------------


class FakeSherpa(local_voice.SherpaEngine):
    def load_stt(self):
        with self._lock:
            if self._stt is None:
                self._stt = object()
                self._watch()
            return self._stt


def wait_until(check, seconds=5):
    end = time.monotonic() + seconds
    while not check() and time.monotonic() < end:
        time.sleep(0.01)
    return check()


def test_unload_frees_the_models_and_the_next_use_loads_them_again(services):
    voice = FakeSherpa()
    local_voice.set_engine(voice)
    try:
        first = voice.load_stt()
        assert local_voice.loaded() == ["stt"]
        assert local_voice.unload() is True and local_voice.loaded() == []
        assert local_voice.unload() is False
        assert voice.load_stt() is not first
    finally:
        local_voice.set_engine(None)


def test_another_process_can_ask_for_an_unload(services, monkeypatch):
    monkeypatch.setattr(local_voice, "WATCH_SECONDS", 0.02)
    voice = FakeSherpa()
    voice.load_stt()
    time.sleep(0.1)
    assert voice.loaded() == ["stt"]  # nobody asked yet
    local_voice.request_unload()  # what `jarvis voice unload` does from its own process
    assert wait_until(lambda: voice.loaded() == [])


def test_disable_turns_the_voice_off_until_enable(services, engine):
    local_voice.disable()
    assert local_voice.installed("stt") and not local_voice.ready("stt")
    assert media.voice_engine(services.registry, "stt") is None
    assert local_voice.status({})["state"] == "off"
    with pytest.raises(media.MediaError, match="jarvis voice enable"):
        asyncio.run(media.transcribe(services.registry, b"x", "a.wav", "audio/wav"))
    services.settings.set_section("voice", {"tts": "local"})
    assert "jarvis voice enable" in local_voice.not_ready_message("tts")
    local_voice.enable()
    assert local_voice.ready("stt") and local_voice.status({})["state"] == "installed"


def test_the_real_engine_loads_nothing_while_disabled(services):
    install_fake_models()
    local_voice.disable()
    with pytest.raises(local_voice.VoiceError, match="jarvis voice enable"):
        local_voice.SherpaEngine().load_stt()


def test_remove_models_deletes_the_files_and_stops_a_running_download(fresh):
    install_fake_models()
    assert local_voice.disk_size() > 0
    local_voice.remove_models()
    assert local_voice.disk_size() == 0 and not local_voice.root().exists()
    fresh.hold = True
    local_voice.background.start()
    assert fresh.started.wait(5)
    local_voice.remove_models()
    assert not local_voice.background.active()


def test_remove_models_refuses_while_another_process_downloads(services):
    install_fake_models()
    with local_voice.download_lock():
        with pytest.raises(local_voice.VoiceError, match="already"):
            local_voice.remove_models()
    assert local_voice.installed("stt")


# --- the command line ------------------------------------------------------------------


def invoke(*args, **kwargs):
    from jarvis import cli

    return CliRunner().invoke(cli.main, ["voice", *args], **kwargs)


def test_voice_commands_unload_disable_and_enable(services, engine):
    assert "free the voice" in invoke("unload").output
    assert invoke("disable").exit_code == 0 and local_voice.is_disabled()
    status = invoke("status").output
    assert "off" in status and "jarvis voice enable" in status and "MB" in status
    assert invoke("enable").exit_code == 0 and not local_voice.is_disabled()
    assert "installed" in invoke("status").output


def test_voice_reinstall_asks_then_deletes_and_downloads(fresh, monkeypatch):
    install_fake_models()
    monkeypatch.setattr(local_voice, "selftest", lambda: {
        "said": "a", "heard": "a", "load_seconds": 0, "first_audio_seconds": 0, "audio_seconds": 0,
        "speak_seconds": 0, "transcribe_seconds": 0, "match": True})
    refused = invoke("reinstall", input="n\n")
    assert "Nothing was deleted" in refused.output and fresh.calls == 0 and local_voice.installed("stt")
    result = invoke("reinstall", "--yes")
    assert result.exit_code == 0, result.output
    assert fresh.calls == 1 and local_voice.installed("stt")


def test_voice_reinstall_without_the_extra_deletes_nothing(services, monkeypatch):
    install_fake_models()
    monkeypatch.setattr(local_voice, "engine_installed", lambda: False)
    result = invoke("reinstall", "--yes")
    assert result.exit_code != 0 and local_voice.installed("stt")


def test_the_install_step_downloads_unless_the_user_skipped_it(fresh, services, monkeypatch):
    monkeypatch.setattr(local_voice, "selftest", lambda: {
        "said": "a", "heard": "a", "load_seconds": 0, "first_audio_seconds": 0, "audio_seconds": 0,
        "speak_seconds": 0, "transcribe_seconds": 0, "match": True})
    local_voice.disable()
    skipped = invoke("setup", "--auto")
    assert skipped.exit_code == 0 and "Skipped" in skipped.output and fresh.calls == 0
    assert local_voice.is_disabled()  # installing again must not turn the voice back on
    local_voice.enable()
    result = invoke("setup", "--auto", input="")  # it never asks
    assert result.exit_code == 0, result.output
    assert fresh.calls == 1 and local_voice.installed("stt")


# --- the HTTP routes ---------------------------------------------------------------------


def test_the_local_voice_routes(client, fresh):
    info = client.get("/api/voice/local").json()
    assert info["state"] == "not_installed" and info["disk_bytes"] == 0 and info["download_bytes"] > 0
    assert client.post("/api/voice/local/download").status_code == 200
    assert local_voice.background.wait(5)
    info = client.get("/api/voice/local").json()
    assert info["state"] == "installed" and info["disk_bytes"] > 0
    assert client.post("/api/voice/local/unload").json()["state"] == "installed"
    assert client.post("/api/voice/local/disable").json()["state"] == "off"
    assert client.get("/api/state").json()["capabilities"]["stt"] is False
    assert client.post("/api/voice/local/enable").json()["state"] == "installed"
    assert client.post("/api/voice/local/reinstall").status_code == 200
    assert local_voice.background.wait(5) and fresh.calls == 2
    assert client.post("/api/voice/local/explode").status_code == 404


def test_local_voice_routes_refuse_other_sites_and_a_missing_extra(client, services, monkeypatch):
    install_fake_models()
    blocked = client.post("/api/voice/local/reinstall", headers={"origin": "https://evil.example"})
    assert blocked.status_code == 403 and local_voice.installed("stt")
    monkeypatch.setattr(local_voice, "engine_installed", lambda: False)
    response = client.post("/api/voice/local/reinstall")
    assert response.status_code == 400 and "voice extra" in response.json()["detail"]
    assert local_voice.installed("stt")
