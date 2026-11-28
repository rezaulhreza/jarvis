"""Model lists and model names, with fake agent output."""

from __future__ import annotations

import json
import sys
import textwrap

import httpx
import pytest

from jarvis.llm import Registry
from jarvis.llm import types as ev
from jarvis.llm.acp import AcpProvider
from jarvis.llm.catalog import BY_ID, acp_spec
from jarvis.llm.claude_code import ClaudeCodeProvider
from jarvis.llm.names import display_name, model_name
from jarvis.llm.openai_compat import OpenAICompatProvider
from jarvis.llm.types import ModelInfo, Request
from jarvis.runtime.config import Settings

from .conftest import FakeProvider

# --- names -------------------------------------------------------------------


@pytest.mark.parametrize(("model", "name"), [
    ("claude-sonnet-5-5", "Sonnet 5.5"),
    ("claude-opus-5", "Opus 5"),
    ("claude-haiku-4-5-20251001", "Haiku 4.5"),
    ("claude-3-5-sonnet-20241022", "Sonnet 3.5"),
    ("claude-opus-5-5[1m]", "Opus 5.5 (1M)"),
    ("claude-opus-5-5-fast", "Opus 5.5 Fast"),
    ("anthropic/claude-sonnet-5.5", "Sonnet 5.5"),
    ("sonnet", "Sonnet"),
    ("gpt-5.1-codex", "GPT-5.1 Codex"),
    ("gpt-6-luna", "GPT-6 Luna"),
    ("gpt-4o-mini", "GPT-4o Mini"),
    ("gpt-4o-2024-08-06", "GPT-4o"),
    ("gpt-oss:20b", "GPT-OSS 20B"),
    ("o3-mini", "o3 Mini"),
    ("gemini-2.5-flash", "Gemini 2.5 Flash"),
    ("models/gemini-2.5-pro", "Gemini 2.5 Pro"),
    ("qwen3:8b", "Qwen3 8B"),
    ("llama3.2:latest", "Llama3.2"),
    ("glm-5.3-flash", "GLM 5.3 Flash"),
    ("/some/folder/Meta-Llama-3.1-8B-Instruct.gguf", "Meta Llama 3.1 8B Instruct"),
    ("default", "Default"),
    ("", ""),
])
def test_a_model_id_becomes_a_display_name(model, name):
    assert display_name(model) == name


def test_a_reported_name_wins_when_it_says_more_than_the_id():
    assert model_name("sonnet", "Sonnet 5.5") == "Sonnet 5.5"
    assert model_name("gpt-6-luna", "GPT-6-Luna") == "GPT-6 Luna"  # the id again, in another spelling
    assert model_name("gpt-5.1-codex", "gpt-5.1-codex") == "GPT-5.1 Codex"
    assert model_name("up/claude-fable-5", "up/Claude Fable 5") == "Fable 5"
    # The id shows the upstream already.
    assert model_name("up/claude-fable-5", "up/Claude Fable 5 (latest)") == "Fable 5 (latest)"
    # Every Claude name is written the same way, with the family first.
    assert model_name("up/claude-fable-5-1", "up/Claude Fable 5.1") == "Fable 5.1"
    assert model_name("up/claude-ish", "up/Claude Ish 2") == "Claude Ish 2"
    assert model_name("claude-opus-5-5", "") == "Opus 5.5"


def test_model_info_carries_the_name():
    assert ModelInfo("claude-sonnet-5-5").to_dict()["name"] == "Sonnet 5.5"


# --- ACP agents ----------------------------------------------------------------

# SHAPE picks how the fake agent reports its models: "config" (configOptions), "models" (the older
# field), "none" (no models) or "auth" (it needs a sign-in).
FAKE_AGENT = textwrap.dedent('''
    import json, os, sys
    LOG, SHAPE = os.environ["FAKE_ACP_LOG"], os.environ.get("FAKE_ACP_SHAPE", "config")
    current = "up/claude-fable-5"

    def send(message):
        sys.stdout.write(json.dumps({"jsonrpc": "2.0", **message}) + "\\n")
        sys.stdout.flush()

    def options():
        return [{"id": "mode", "category": "mode", "type": "select", "currentValue": "build", "options": []},
                {"id": "model", "category": "model", "type": "select", "currentValue": current, "options": [
                    {"value": "up/claude-fable-5", "name": "up/Claude Fable 5"},
                    {"group": "other", "name": "Other", "options": [{"value": "up/gpt-5.1-codex", "name": "up/gpt-5.1-codex"}]}]}]

    def models():
        return {"currentModelId": current, "availableModels": [
            {"modelId": "up/claude-fable-5", "name": "Claude Fable 5"}, {"modelId": "gemini-2.5-pro", "name": ""}]}

    while True:
        line = sys.stdin.readline()
        if not line:
            sys.exit(0)
        message = json.loads(line)
        with open(LOG, "a") as handle:
            handle.write(line)
        method, params, mid = message.get("method"), message.get("params") or {}, message.get("id")
        if method == "initialize":
            send({"id": mid, "result": {"protocolVersion": 1, "agentCapabilities": {
                "loadSession": True, "sessionCapabilities": {"delete": {}}}}})
        elif method == "session/new":
            if SHAPE == "auth":
                send({"id": mid, "error": {"code": -32000, "message": "Authentication required"}})
                continue
            extra = {"config": {"configOptions": options()}, "models": {"models": models()}}.get(SHAPE, {})
            send({"id": mid, "result": {"sessionId": "s1", **extra}})
        elif method == "session/load":
            send({"id": mid, "result": {}})
        elif method == "session/set_config_option":
            current = params["value"]
            send({"id": mid, "result": {"configOptions": options()}})
        elif method == "session/set_model":
            current = params["modelId"]
            send({"id": mid, "result": {}})
        elif method == "session/delete":
            send({"id": mid, "result": {}})
        elif method == "session/prompt":
            send({"id": mid, "result": {"stopReason": "end_turn"}})
''')


@pytest.fixture
def agent_provider(tmp_path, monkeypatch):
    script = tmp_path / "agent.py"
    script.write_text(FAKE_AGENT)
    log = tmp_path / "log.jsonl"
    monkeypatch.setenv("FAKE_ACP_LOG", str(log))

    def make(shape: str = "config") -> AcpProvider:
        monkeypatch.setenv("FAKE_ACP_SHAPE", shape)
        command = [sys.executable, str(script)]
        return AcpProvider(acp_spec("fake", {"acp": command}), {"acp": command})

    def received(method: str) -> list[dict]:
        lines = log.read_text().splitlines() if log.exists() else []
        return [m["params"] for m in map(json.loads, lines) if m.get("method") == method]

    return make, received, tmp_path


async def test_an_agent_lists_the_models_of_its_config_options(agent_provider):
    make, received, _ = agent_provider
    models = await make("config").list_models()
    assert [m.id for m in models] == ["default", "up/claude-fable-5", "up/gpt-5.1-codex"]
    assert [m.to_dict()["name"] for m in models[1:]] == ["Fable 5", "GPT-5.1 Codex"]
    assert models[0].default and models[0].current == "Fable 5"
    assert received("session/delete") == [{"sessionId": "s1"}]  # listing leaves no empty chat behind
    assert received("session/prompt") == []


async def test_an_agent_lists_the_models_field(agent_provider):
    make, _, _ = agent_provider
    models = await make("models").list_models()
    assert [m.id for m in models] == ["default", "up/claude-fable-5", "gemini-2.5-pro"]
    assert models[2].to_dict()["name"] == "Gemini 2.5 Pro"


@pytest.mark.parametrize("shape", ["none", "auth"])
async def test_an_agent_that_reports_no_models_keeps_its_own_choice(agent_provider, shape):
    make, _, _ = agent_provider
    assert [m.id for m in await make(shape).list_models()] == ["default"]


async def test_an_agent_that_is_not_installed_keeps_its_own_choice():
    command = ["jarvis-no-such-agent", "acp"]
    provider = AcpProvider(acp_spec("gone", {"acp": command}), {"acp": command})
    assert [m.id for m in await provider.list_models()] == ["default"]


async def test_the_models_command_is_used_when_the_session_reports_none(agent_provider):
    from dataclasses import replace

    make, _, _ = agent_provider
    provider = make("none")
    listing = "import sys; print('up/claude-sonnet-5-5'); print('Some warning text'); print('up/gpt-6-luna')"
    provider.spec = replace(provider.spec, command=tuple(provider.command),
                            models_command=(sys.executable, "-c", listing))
    models = await provider.list_models()
    assert [m.id for m in models] == ["default", "up/claude-sonnet-5-5", "up/gpt-6-luna"]
    assert models[1].to_dict()["name"] == "Sonnet 5.5"


async def test_the_default_model_of_an_agent_starts_no_process():
    command = ["jarvis-no-such-agent"]
    assert await AcpProvider(acp_spec("gone", {"acp": command}), {"acp": command}).default_model() == "default"


def _request(model: str, tmp_path, state: dict | None = None) -> Request:
    return Request(model=model, messages=[{"role": "user", "content": [{"type": "text", "text": "hi"}]}],
                   cwd=str(tmp_path), state=state or {})


@pytest.mark.parametrize(("shape", "method", "param"), [
    ("config", "session/set_config_option", "value"), ("models", "session/set_model", "modelId")])
async def test_a_picked_model_is_set_on_the_session_and_reported(agent_provider, shape, method, param):
    make, received, tmp_path = agent_provider
    picked = "up/gpt-5.1-codex" if shape == "config" else "gemini-2.5-pro"
    events = [e async for e in make(shape).stream(_request(picked, tmp_path))]
    assert [p[param] for p in received(method)] == [picked]
    reported = [e for e in events if e.type == "model"]
    assert reported[-1]["id"] == picked


async def test_the_agents_own_choice_sets_nothing_and_reports_its_current_model(agent_provider):
    make, received, tmp_path = agent_provider
    events = [e async for e in make("config").stream(_request("default", tmp_path))]
    assert received("session/set_config_option") == []
    assert [(e["id"], e["name"]) for e in events if e.type == "model"] == [("up/claude-fable-5", "up/Claude Fable 5")]


async def test_a_model_the_agent_does_not_offer_gets_a_warning(agent_provider):
    make, received, tmp_path = agent_provider
    events = [e async for e in make("config").stream(_request("nope", tmp_path))]
    assert received("session/set_config_option") == []
    assert any(e.type == "notice" and "nope" in e["text"] for e in events)


async def test_another_model_starts_a_new_session(agent_provider):
    make, received, tmp_path = agent_provider
    state = {"session_id": "old", "seen": 0, "model": "up/gpt-5.1-codex"}
    [e async for e in make("config").stream(_request("default", tmp_path, state))]
    assert received("session/load") == [] and len(received("session/new")) == 1


# --- Claude, the Gemini API and the registry -----------------------------------


async def test_claude_lists_the_names_claude_code_reports(monkeypatch):
    provider = ClaudeCodeProvider(BY_ID["claude"], {})

    async def info():
        return [{"value": "default", "resolvedModel": "claude-opus-5-5", "displayName": "Default (recommended)"},
                {"value": "opus", "resolvedModel": "claude-opus-5-5", "displayName": "Opus 5.5",
                 "supportedEffortLevels": ["low", "high"]},
                {"value": "sonnet", "resolvedModel": "claude-sonnet-5-5", "displayName": "Sonnet 5.5"}]

    monkeypatch.setattr(provider, "_server_models", info)
    models = await provider.list_models()
    assert [(m.id, m.to_dict()["name"]) for m in models] == [("opus", "Opus 5.5"), ("sonnet", "Sonnet 5.5")]
    assert models[0].default and models[0].efforts == ["low", "high"]


async def test_claude_falls_back_to_the_aliases(monkeypatch):
    provider = ClaudeCodeProvider(BY_ID["claude"], {})

    async def broken():
        raise OSError("no Claude Code")

    monkeypatch.setattr(provider, "_server_models", broken)
    assert [m.id for m in await provider.list_models()] == ["opus", "fable", "sonnet", "haiku"]


async def test_the_gemini_api_lists_plain_model_ids():
    provider = OpenAICompatProvider(BY_ID["gemini"], {"api_key": "test"})
    provider._client = httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(
        200, json={"data": [{"id": "models/gemini-2.5-pro", "display_name": "Gemini 2.5 Pro"}]})))
    assert [(m.id, m.to_dict()["name"]) for m in await provider.list_models()] == [("gemini-2.5-pro", "Gemini 2.5 Pro")]


class _Counting(FakeProvider):
    calls = 0

    async def list_models(self) -> list[ModelInfo]:
        self.calls += 1
        return [ModelInfo("opus", "Opus 5.5")]


def _registry(tmp_path, monkeypatch) -> tuple[Registry, _Counting]:
    monkeypatch.setenv("JARVIS_DATA_DIR", str(tmp_path))
    registry = Registry(Settings(tmp_path / "settings.yaml"))
    provider = _Counting([])
    registry.settings.set_provider("fake", base_url="http://fake")
    registry._cache["fake"] = (registry.settings.provider("fake"), provider)
    return registry, provider


async def test_the_registry_keeps_a_model_list_for_a_short_time(tmp_path, monkeypatch):
    registry, provider = _registry(tmp_path, monkeypatch)
    assert registry.known_name("fake", "opus") == "Opus"  # nothing listed yet
    await registry.models("fake")
    await registry.models("fake")
    assert provider.calls == 1 and registry.known_name("fake", "opus") == "Opus 5.5"
    assert await registry.model_name("fake", "opus") == "Opus 5.5"
    registry._models["fake"] = (0.0, registry._models["fake"][1], registry._models["fake"][2])  # too old
    await registry.models("fake")
    assert provider.calls == 2


async def test_a_name_that_stays_unknown_reads_the_list_only_once(tmp_path, monkeypatch):
    registry, provider = _registry(tmp_path, monkeypatch)
    assert await registry.model_name("fake", "gpt-6-luna") == "GPT-6 Luna"
    registry._models.clear()  # as after the short time the list is kept
    assert await registry.model_name("fake", "gpt-6-luna") == "GPT-6 Luna"
    assert provider.calls == 1


async def test_an_agent_without_a_known_model_is_named_after_the_agent(tmp_path, monkeypatch):
    monkeypatch.setenv("JARVIS_DATA_DIR", str(tmp_path))
    registry = Registry(Settings(tmp_path / "settings.yaml"))
    assert registry.known_name("opencode", "default") == "OpenCode"
    assert registry.known_name("opencode", "up/claude-fable-5") == "Fable 5"
    assert registry.known_name("gone", "gpt-6-luna") == "GPT-6 Luna"


# --- turns ---------------------------------------------------------------------


async def test_a_turn_saves_and_sends_the_model_the_provider_reports(harness):
    agent, _, session = harness([[ev.model("claude-sonnet-5-5"), ev.text_delta("ok"), ev.stop("end")]], runs_tools=True)
    turn = agent.start_turn(session["id"], [{"type": "text", "text": "hi"}])
    events = [event async for event in turn.events()]
    assert events[0]["model_name"] == "Fake Model"
    reported = next(e for e in events if e["type"] == "turn.model")
    assert (reported["model"], reported["model_name"]) == ("claude-sonnet-5-5", "Sonnet 5.5")
    meta = agent.services.store.messages(session["id"])[-1]["meta"]
    assert meta["model"] == "fake-model" and meta["model_name"] == "Sonnet 5.5"
    assert agent.services.store.session(session["id"])["model"] == "fake-model"  # the route stays as picked


def test_the_server_names_the_models_of_a_chat(services):
    from fastapi.testclient import TestClient

    from jarvis.server.app import create_app

    session = services.store.create_session(provider="claude", model="claude-sonnet-5-5")
    services.store.add_message(session["id"], "assistant", [{"type": "text", "text": "a"}],
                               {"provider": "claude", "model": "claude-opus-5-5"})
    with TestClient(create_app(services)) as client:
        body = client.get(f"/api/sessions/{session['id']}").json()
    assert body["session"]["model_name"] == "Sonnet 5.5"
    assert body["messages"][-1]["meta"]["model_name"] == "Opus 5.5"
