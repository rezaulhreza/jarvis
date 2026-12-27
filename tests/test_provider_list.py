"""The list of AIs that can be added, and what happens when one is."""

import re
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from jarvis.llm.catalog import BY_ID, KNOWN, LISTED, SPECS
from jarvis.llm.openai_compat import OpenAICompatProvider
from jarvis.server.app import create_app

ICONS = Path(__file__).parent.parent / "web" / "public" / "ai-icons"


@pytest.fixture
def client(services, tmp_path):
    with TestClient(create_app(services, cwd=str(tmp_path))) as test_client:
        test_client.services = services
        yield test_client


@pytest.fixture
def answers(monkeypatch):
    """Every OpenAI-compatible request goes to ``answers.handler``; the requests are kept."""
    class Answers:
        handler = staticmethod(lambda request: httpx.Response(200, json={"data": [{"id": "small"}]}))
        seen: list[httpx.Request] = []
    Answers.seen = []

    def handle(request):
        Answers.seen.append(request)
        return Answers.handler(request)
    monkeypatch.setattr(OpenAICompatProvider, "_http", lambda self: httpx.AsyncClient(transport=httpx.MockTransport(handle)))
    return Answers


def row(client, provider_id):
    return next((item for item in client.get("/api/state").json()["providers"] if item["id"] == provider_id), None)


def test_the_list_is_whole():
    ids = [item["id"] for item in LISTED]
    assert len(ids) == len(set(ids)) > 250
    for item in LISTED:
        assert re.fullmatch(r"[a-z0-9_-]+", item["id"]) and item["name"]
        if item["group"] not in ("own", "local") and item["id"] != "anthropic":
            assert item["url"].startswith("https://"), item["id"]
        if "logo" in item:
            assert (ICONS / f"{item['logo']}.svg").is_file(), item["id"]
    # The two places that name an address agree, and only speech services are not in the list.
    addresses = {item["id"]: item.get("url", "") for item in LISTED}
    assert {spec.id for spec in SPECS if spec.id not in addresses} == {"deepgram", "elevenlabs"}
    assert all(addresses[spec.id] == spec.base_url for spec in SPECS if spec.id in addresses)


def test_logos_hold_no_code():
    for file in ICONS.rglob("*.svg"):
        assert not re.search(r"<script|foreignObject|\son\w+\s*=|href", file.read_text(encoding="utf-8")), file.name


def test_a_listed_provider_takes_no_key_from_the_environment():
    assert all(not spec.key_env for spec in KNOWN.values())


def test_adding_needs_only_a_key_and_removing_takes_it_away(client):
    assert row(client, "novita") is None and "novita" not in BY_ID
    added = client.put("/api/providers/novita", json={"api_key": "k-1"}).json()
    assert added["ready"] and added["saved"] and added["base_url"] == KNOWN["novita"].base_url
    client.put("/api/chat", json={"provider": "novita", "model": "small"})
    client.delete("/api/providers/novita")
    assert row(client, "novita") is None
    chat = client.get("/api/state").json()["chat"]
    assert chat["provider"] is None and chat["model"] is None


def test_a_local_program_is_added_without_a_key_and_keeps_its_kind_at_another_address(client, answers):
    assert client.put("/api/providers/jan", json={}).json()["kind"] == "local"
    moved = client.put("/api/providers/jan", json={"base_url": "http://localhost:4242/v1"}).json()
    assert moved["kind"] == "local" and moved["base_url"] == "http://localhost:4242/v1"


def test_an_unknown_id_still_needs_an_address(client):
    assert client.put("/api/providers/nobody", json={"api_key": "k"}).status_code == 400


def test_a_key_is_checked_before_it_is_saved(client, answers):
    good = client.post("/api/providers/check", json={"id": "novita", "api_key": "k-1"}).json()
    assert good["ok"] and [model["id"] for model in good["models"]] == ["small"]
    assert answers.seen[0].headers["authorization"] == "Bearer k-1"
    answers.handler = staticmethod(lambda request: httpx.Response(401, json={"error": {"message": "bad key"}}))
    bad = client.post("/api/providers/check", json={"id": "novita", "api_key": "k-2"}).json()
    assert not bad["ok"] and bad["error"] and "k-2" not in str(bad)
    assert row(client, "novita") is None  # nothing was saved


def test_a_wrong_key_is_refused_where_the_list_of_models_is_open(client, answers):
    answers.handler = staticmethod(lambda request: httpx.Response(200, json={"data": [{"id": "small"}]}) if request.method == "GET"
                                   else httpx.Response(401, json={"error": {"message": "bad key"}}))
    assert client.post("/api/providers/check", json={"id": "novita", "api_key": "k-2"}).json()["kind"] == "auth"
    answers.handler = staticmethod(lambda request: httpx.Response(200, json={"data": [{"id": "small"}]}) if request.method == "GET"
                                   else httpx.Response(404, json={"error": {"message": "no such model"}}))
    assert client.post("/api/providers/check", json={"id": "novita", "api_key": "k-1"}).json()["ok"]


def test_a_saved_key_never_goes_to_a_typed_address(client, answers):
    client.put("/api/providers/openai", json={"api_key": "sk-saved"})
    client.post("/api/providers/check", json={"id": "openai", "base_url": "https://elsewhere.example/v1"})
    assert answers.seen[-1].url.host == "elsewhere.example" and "authorization" not in answers.seen[-1].headers
    assert client.post("/api/providers/check", json={"base_url": "file:///etc/hosts"}).status_code == 400


def test_one_short_answer_shows_that_the_key_works(client, answers):
    client.put("/api/providers/novita", json={"api_key": "k-1"})
    answers.handler = staticmethod(lambda request: httpx.Response(
        200, text='data: {"choices":[{"delta":{"content":"OK"},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n',
        headers={"content-type": "text/event-stream"}))
    assert client.post("/api/providers/novita/try", json={"model": "small"}).json()["ok"]
    answers.handler = staticmethod(lambda request: httpx.Response(401, json={"error": {"message": "bad key"}}))
    refused = client.post("/api/providers/novita/try", json={"model": "small"}).json()
    assert not refused["ok"] and refused["error"]
