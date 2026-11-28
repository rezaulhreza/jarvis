"""Transcript clean-up and vocabulary. No test reaches a speech engine or the network."""

import asyncio

import httpx
import pytest
from fastapi.testclient import TestClient

from jarvis.runtime import media, transcript
from jarvis.server.app import create_app


@pytest.mark.parametrize(("heard", "settings", "expected"), [
    ("push it to git hub", {"replace": {"git hub": "GitHub"}}, "push it to GitHub"),
    ("Git Hub is down", {"replace": {"git hub": "GitHub"}}, "GitHub is down"),
    ("git   hub", {"replace": {"git hub": "GitHub"}}, "GitHub"),
    ("the category of a cat", {"replace": {"cat": "dog"}}, "the category of a dog"),
    ("concat the bobcat", {"replace": {"cat": "dog"}}, "concat the bobcat"),
    ("I can't, but I can", {"replace": {"can": "may"}}, "I can't, but I may"),
    ("jon's e-mail and mail", {"replace": {"jon": "John", "mail": "post"}}, "John's e-mail and post"),
    ("new york city and new york", {"replace": {"new york": "NY", "new york city": "NYC"}}, "NYC and NY"),
    ("one two", {"replace": {"one": "two", "two": "three"}}, "two three"),
    ("use see plus plus now", {"replace": {"see plus plus": r"C++ \1"}}, r"use C++ \1 now"),
    ("scratch that please", {"replace": {"scratch that": ""}}, "please"),
])
def test_replacements(heard, settings, expected):
    assert transcript.clean(heard, settings) == expected


@pytest.mark.parametrize(("heard", "expected"), [
    ("I um think so", "I think so"),
    ("Um, open the file.", "Open the file."),
    ("So, uh, open it", "So, open it"),
    ("Erm... maybe later", "Maybe later"),
    ("I think so, umm.", "I think so."),
    ("Is it done, uhh?", "Is it done?"),
    ("I think so, er", "I think so"),
    ("Done. Um. Next one.", "Done. Next one."),
    ("Um.", ""),
    ("um, iPhone settings", "iPhone settings"),
    ("Um, iPhone settings", "iPhone settings"),
    ("use um .NET here", "use .NET here"),
    ("the umbrella and her error", "the umbrella and her error"),
    ("uh-huh, uh-oh", "uh-huh, uh-oh"),
    ("go to the ER now", "go to the ER now"),
])
def test_fillers(heard, expected):
    assert transcript.clean(heard, {}) == expected


@pytest.mark.parametrize(("heard", "expected"), [
    ("open the the file", "open the file"),
    ("The the the file", "The file"),
    ("I um I think", "I think"),
    ("no, no, stop", "no, no, stop"),
    ("it is. Is it?", "it is. Is it?"),
    ("the theory", "the theory"),
    ("she had had enough of that that day", "she had had enough of that that day"),
    ("call five five five 1 1", "call five five five 1 1"),
])
def test_doubled_words(heard, expected):
    assert transcript.clean(heard, {}) == expected


def test_a_written_form_keeps_its_doubled_words():
    assert transcript.clean("we love bora bora", {"replace": {"bora bora": "Bora Bora"}}) == "we love Bora Bora"


def test_text_that_looks_like_a_marker_is_harmless():
    assert transcript.clean("a \ue0009\ue001 b", {}) == "a 9\ue001 b"


def test_the_filler_switch_also_keeps_doubled_words():
    assert transcript.clean("um the the end", {"remove_fillers": False}) == "um the the end"


def test_a_replacement_matches_after_the_fillers_are_gone():
    assert transcript.clean("super um base", {"replace": {"super base": "Supabase"}}) == "Supabase"


@pytest.mark.parametrize("settings", [
    {}, {"replace": {}, "vocabulary": []}, {"replace": None, "vocabulary": None, "remove_fillers": None},
    {"replace": ["not", "a", "map"], "vocabulary": "not a list"}, {"replace": {"": "x", "  ": "y", "file": None}},
])
def test_empty_or_broken_settings_leave_plain_text_alone(settings):
    assert transcript.clean("  Open the file.\nThen close it.  ", settings) == "Open the file.\nThen close it."
    assert transcript.vocabulary(settings) == []


def test_settings_are_read_in_one_shape():
    assert transcript.settings_of({}) == {"replace": {}, "vocabulary": [], "remove_fillers": True}
    stored = {"replace": {" git  hub ": "GitHub", "four": 4}, "vocabulary": [" Ada ", "", "Ada", 7], "remove_fillers": False}
    assert transcript.settings_of(stored) == {
        "replace": {"git hub": "GitHub", "four": "4"}, "vocabulary": ["Ada", "7"], "remove_fillers": False}


# --- through media.transcribe ----------------------------------------------------------


@pytest.fixture
def server(services, monkeypatch):
    """A speech server that always hears the same sentence. Keeps the requests it gets."""
    requests: list[httpx.Request] = []

    def handle(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json={"text": "Um, open git hub"})

    real_client = httpx.AsyncClient
    monkeypatch.setattr(media.httpx, "AsyncClient",
                        lambda **kwargs: real_client(transport=httpx.MockTransport(handle), **kwargs))
    services.settings.set_provider("speech", base_url="http://speech/v1")
    return requests


def hear(services) -> str:
    return asyncio.run(media.transcribe(services.registry, b"x", "a.wav", "audio/wav"))


def test_the_server_transcript_is_cleaned_and_gets_the_vocabulary(services, server):
    services.settings.set_section("voice", {"stt": "speech/whisper", "replace": {"git hub": "GitHub"},
                                            "vocabulary": ["Jarvis", "Ollama"]})
    assert hear(services) == "Open GitHub"
    body = server[0].content
    assert b'name="prompt"\r\n\r\nJarvis, Ollama\r\n' in body


def test_no_prompt_is_sent_without_a_vocabulary(services, server):
    services.settings.set_section("voice", {"stt": "speech/whisper", "vocabulary": []})
    assert hear(services) == "Open git hub"
    assert b'name="prompt"' not in server[0].content


# --- the web settings ------------------------------------------------------------------


@pytest.fixture
def client(services, tmp_path):
    with TestClient(create_app(services, cwd=str(tmp_path))) as test_client:
        yield test_client


def test_the_web_ui_saves_and_reads_the_words(client, services):
    words = {"replace": {" git hub ": "GitHub"}, "vocabulary": ["Ada", " Ada ", ""], "remove_fillers": False}
    response = client.put("/api/settings/voice", json=words)
    assert response.status_code == 200
    saved = {"replace": {"git hub": "GitHub"}, "vocabulary": ["Ada"], "remove_fillers": False}
    assert {key: response.json()[key] for key in saved} == saved
    assert services.settings.section("voice") == saved


def test_the_state_has_the_defaults_before_anything_is_saved(client):
    voice = client.get("/api/state").json()["sections"]["voice"]
    assert voice["replace"] == {} and voice["vocabulary"] == [] and voice["remove_fillers"] is True


def test_empty_values_go_back_to_the_defaults_and_other_voice_settings_stay(client, services):
    services.settings.set_section("voice", {"wake_word": "jarvis", "replace": {"a": "b"}, "vocabulary": ["x"],
                                            "remove_fillers": False})
    response = client.put("/api/settings/voice", json={"replace": {}, "vocabulary": [], "remove_fillers": True})
    assert response.status_code == 200
    assert services.settings.section("voice") == {"wake_word": "jarvis"}


@pytest.mark.parametrize("body", [
    {"replace": ["a"]}, {"replace": {"a": 1}}, {"replace": {" ": "b"}}, {"vocabulary": "Ada"},
    {"vocabulary": [1]}, {"remove_fillers": "no"},
])
def test_wrong_values_are_refused_and_nothing_is_saved(client, services, body):
    response = client.put("/api/settings/voice", json={"wake_word": "hello", **body})
    assert response.status_code == 400
    assert services.settings.section("voice") == {}


def test_the_try_box_uses_the_saved_settings(client, services):
    services.settings.set_section("voice", {"replace": {"git hub": "GitHub"}})
    response = client.post("/api/voice/clean", json={"text": "Um, open the the git hub page."})
    assert response.status_code == 200 and response.json() == {"text": "Open the GitHub page."}
