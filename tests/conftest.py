"""Shared fixtures: an isolated data folder and a scripted model provider."""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any

import pytest

from jarvis.llm import types as ev
from jarvis.llm.base import Provider
from jarvis.llm.catalog import custom_spec
from jarvis.llm.types import Event, ModelInfo, Request, Status
from jarvis.runtime.agent import Agent
from jarvis.runtime.services import Services


class FakeProvider(Provider):
    """Plays back scripted steps. A step is a list of events, or an exception to raise."""

    def __init__(self, steps: list[Any], runs_tools: bool = False):
        super().__init__(custom_spec("fake", {"base_url": "http://fake"}), {})
        self.steps = list(steps)
        self.requests: list[Request] = []
        self.runs_tools = runs_tools

    async def status(self) -> Status:
        return Status(True, "ready")

    async def list_models(self) -> list[ModelInfo]:
        return [ModelInfo("fake-model", default=True)]

    async def stream(self, request: Request) -> AsyncIterator[Event]:
        self.requests.append(request)
        step = self.steps.pop(0)
        if isinstance(step, Exception):
            raise step
        for item in step:
            if isinstance(item, Exception):
                raise item
            if callable(item):
                item = await item(request)
                if item is None:
                    continue
            yield item


def say(text: str) -> list[Event]:
    return [ev.text_delta(text), ev.block({"type": "text", "text": text}), ev.usage(10, 5), ev.stop("end")]


def call(tool_id: str, name: str, arguments: dict[str, Any]) -> list[Event]:
    return [ev.tool_start(tool_id, name), ev.tool_call(tool_id, name, arguments), ev.stop("tool_use")]


@pytest.fixture(autouse=True)
def no_voice_download(monkeypatch):
    """No test may download the voice models by starting the web UI, the window or the terminal UI."""
    monkeypatch.setenv("JARVIS_NO_VOICE_DOWNLOAD", "1")


@pytest.fixture
def services(tmp_path, monkeypatch):
    monkeypatch.setenv("JARVIS_DATA_DIR", str(tmp_path / "data"))
    for name in ("SEARXNG_URL", "TAVILY_API_KEY", "FIRECRAWL_API_KEY", "FIRECRAWL_URL"):
        monkeypatch.delenv(name, raising=False)
    from jarvis.runtime.config import ensure_dirs
    instance = Services(ensure_dirs())
    instance.settings.set_chat(auto_title=False)  # a chat title is a model call of its own; its tests turn it on
    yield instance
    instance.store.close()


@pytest.fixture
def harness(services, tmp_path):
    """Returns make(steps) -> (agent, provider, session). The session works in an empty folder."""
    work = tmp_path / "work"
    work.mkdir()

    def make(steps: list[Any], runs_tools: bool = False, mode: str = "auto"):
        provider = FakeProvider(steps, runs_tools)
        services.settings.set_provider("fake", base_url="http://fake")
        services.registry._cache["fake"] = (services.settings.provider("fake"), provider)
        services.settings.set_chat(provider="fake", model="fake-model", permission_mode=mode)
        # The memory review is a model call of its own; tests that are about memory turn it on.
        services.settings.set_section("memory", {"auto": False})
        session = services.store.create_session(cwd=str(work))
        return Agent(services), provider, session

    return make


async def run(agent: Agent, session: dict[str, Any], text: str, approve: str | None = None, **overrides: Any):
    """Run one turn to the end. Answers every approval request with ``approve``."""
    turn = agent.start_turn(session["id"], [{"type": "text", "text": text}], **overrides)
    events = []
    async for event in turn.events():
        events.append(event)
        if event["type"] == "approval.request" and approve:
            turn.approve(event["id"], approve)
    return events
