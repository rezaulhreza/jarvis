"""Chat titles: a short name the model makes in the background, once per chat."""

from __future__ import annotations

import asyncio
from dataclasses import replace

import pytest
from fastapi.testclient import TestClient

from jarvis.llm.types import ProviderError
from jarvis.runtime import titles
from jarvis.runtime.config import Settings
from jarvis.server.app import create_app

from .conftest import FakeProvider, run, say

FIRST = "Start two side sessions and get me the latest information about the project"
CUT = "Start two side sessions and get me the latest information…"


class TitleProvider(FakeProvider):
    """Answers title requests from their own list, so chat turns and titles never take each other's step."""

    def __init__(self, steps, title_steps):
        super().__init__(steps)
        self.title_steps = list(title_steps)
        self.title_requests = []

    async def stream(self, request):
        if request.system != titles.SYSTEM:
            async for item in super().stream(request):
                yield item
            return
        self.title_requests.append(request)
        step = self.title_steps.pop(0)
        if isinstance(step, Exception):
            raise step
        for item in step:
            if callable(item):
                item = await item(request)
                if item is None:
                    continue
            yield item


@pytest.fixture
def titled(harness, services):
    """Returns make(steps, title_steps) -> (agent, provider, session) with titles turned on."""

    def make(steps, title_steps):
        agent, _, session = harness([])
        provider = TitleProvider(steps, title_steps)
        services.registry._cache["fake"] = (services.settings.provider("fake"), provider)
        services.settings.set_chat(auto_title=True)
        return agent, provider, session

    return make


async def named(agent):
    """Wait for the title tasks that are running."""
    while agent.titles.tasks:
        await asyncio.gather(*list(agent.titles.tasks), return_exceptions=True)


def stored(services, session):
    return services.store.session(session["id"])


async def test_the_first_message_gets_one_title_and_later_messages_none(titled, services):
    agent, provider, session = titled([say("ok"), say("ok")], [say('"Project News Sessions."')])
    await run(agent, session, FIRST)
    await named(agent)
    assert stored(services, session)["title"] == "Project News Sessions"
    assert stored(services, session)["state"]["titled"] == "auto"
    await run(agent, session, "And now something else")
    await named(agent)
    assert stored(services, session)["title"] == "Project News Sessions"
    assert len(provider.title_requests) == 1
    request = provider.title_requests[0]
    assert FIRST in request.messages[-1]["content"][-1]["text"]
    assert request.plain and not request.tools


async def test_the_cut_off_message_is_the_title_until_the_made_one_arrives(titled, services):
    release = asyncio.Event()

    async def wait(request):
        await release.wait()

    agent, _, session = titled([say("ok")], [[wait, *say("Project News")]])
    await asyncio.wait_for(run(agent, session, FIRST), 5)  # the turn ends while the title is still being made
    assert stored(services, session)["title"] == CUT
    release.set()
    await named(agent)
    assert stored(services, session)["title"] == "Project News"


async def test_the_session_change_is_pushed(titled, services):
    agent, _, session = titled([say("ok")], [say("Project News")])
    pushed = []
    agent.on_session_change = lambda row: pushed.append((row["title"], row["state"].get("titled")))
    await run(agent, session, FIRST)
    await named(agent)
    assert pushed[-1] == ("Project News", "auto")


async def test_a_made_title_does_not_move_the_chat_in_the_list(titled, services):
    release = asyncio.Event()

    async def wait(request):
        await release.wait()

    agent, _, session = titled([say("ok")], [[wait, *say("Project News")]])
    await run(agent, session, FIRST)
    before = stored(services, session)["updated_at"]
    release.set()
    await named(agent)
    assert stored(services, session)["updated_at"] == before


async def test_a_rename_while_the_title_is_made_wins(titled, services):
    release = asyncio.Event()

    async def wait(request):
        await release.wait()

    agent, _, session = titled([say("ok")], [[wait, *say("Project News")]])
    await run(agent, session, FIRST)
    agent.titles.renamed(session["id"], "My name")
    release.set()
    await named(agent)
    assert stored(services, session)["title"] == "My name"
    assert stored(services, session)["state"]["titled"] == "user"


async def test_a_chat_renamed_before_its_first_message_keeps_the_name(titled, services):
    agent, provider, session = titled([say("ok")], [])
    agent.titles.renamed(session["id"], "My name")
    await run(agent, session, FIRST)
    await named(agent)
    assert stored(services, session)["title"] == "My name"
    assert provider.title_requests == []


def test_a_rename_in_the_web_ui_is_marked(services):
    client = TestClient(create_app(services))
    session = services.store.create_session()
    assert client.patch(f"/api/sessions/{session['id']}", json={"title": "Plan", "goal": "ship"}).status_code == 200
    state = services.store.session(session["id"])["state"]
    assert state["titled"] == "user" and state["goal"] == "ship"
    other = services.store.create_session()
    client.patch(f"/api/sessions/{other['id']}", json={"pinned": True})
    assert "titled" not in services.store.session(other["id"])["state"]


async def test_sending_the_first_message_again_after_a_rewind_keeps_the_title(titled, services):
    agent, provider, session = titled([say("ok"), say("ok")], [say("Project News")])
    await run(agent, session, FIRST)
    await named(agent)
    agent.rewind(session["id"], services.store.messages(session["id"])[0]["id"])
    await run(agent, session, "A different first message")
    await named(agent)
    assert stored(services, session)["title"] == "Project News"
    assert len(provider.title_requests) == 1


@pytest.mark.parametrize("answer", [
    ProviderError("network", "down"),
    RuntimeError("broken"),
    say(""),
    say("Sure! I can start those two sessions and then collect the latest information for you."),
])
async def test_a_failure_keeps_the_old_title(titled, services, caplog, answer):
    agent, _, session = titled([say("ok")], [answer])
    events = await run(agent, session, FIRST)
    await named(agent)
    assert events[-1]["reason"] == "end"
    assert stored(services, session)["title"] == CUT
    assert "titled" not in stored(services, session)["state"]
    assert "title" in caplog.text


@pytest.mark.parametrize("off", [False, "false"])
async def test_the_setting_turns_it_off(titled, services, off):
    agent, provider, session = titled([say("ok")], [])
    services.settings.set_chat(auto_title=off)
    await run(agent, session, FIRST)
    await named(agent)
    assert stored(services, session)["title"] == CUT
    assert provider.title_requests == []


def test_it_is_on_by_default(tmp_path):
    assert Settings(tmp_path / "settings.yaml").chat["auto_title"] is True


async def test_a_title_made_during_a_goal_check_stays_marked(titled, services):
    agent, _, session = titled([say("ok"), [lambda request: named(agent), *say("MET\nshipped")]],
                               [say("Project News")])
    services.store.update_session(session["id"], state={"goal": "ship it"})
    await run(agent, session, FIRST)
    assert stored(services, session)["state"]["titled"] == "auto"
    assert stored(services, session)["state"]["goal"] is None


async def test_a_given_title_is_kept(titled, services):
    agent, provider, session = titled([say("ok")], [])
    await run(agent, session, FIRST, title="Given by start_session")
    await named(agent)
    assert stored(services, session)["title"] == "Given by start_session"
    assert provider.title_requests == []


async def test_side_chats_and_forks_keep_their_titles(titled, services):
    agent, provider, session = titled([say("ok"), say("ok"), say("ok")], [say("Project News")])
    await run(agent, session, FIRST)
    await named(agent)
    side = agent.side_chat(session["id"])
    fork = services.store.fork_session(session["id"], title="Project News (fork)")
    for copy in (side, fork):
        await run(agent, copy, "A side question")
    await named(agent)
    assert stored(services, side)["title"] == "Side: Project News"
    assert stored(services, fork)["title"] == "Project News (fork)"
    assert len(provider.title_requests) == 1


async def test_chats_that_exist_keep_their_titles(titled, services):
    agent, provider, session = titled([say("ok")], [])
    services.store.add_message(session["id"], "user", [{"type": "text", "text": "old"}])
    services.store.update_session(session["id"], title="Old chat")
    await run(agent, session, "A new message")
    await named(agent)
    assert stored(services, session)["title"] == "Old chat"
    assert provider.title_requests == []


async def test_a_local_model_is_asked_after_the_turn(titled, services):
    """A local server often runs one request at a time, so the title must not queue before the answer."""
    order = []

    async def answer(request):
        await asyncio.sleep(0.05)
        order.append("answer")

    async def title(request):
        order.append("title")

    agent, provider, session = titled([[answer, *say("ok")]], [[title, *say("Project News")]])
    provider.spec = replace(provider.spec, kind="local")
    await run(agent, session, FIRST)
    await named(agent)
    assert order == ["answer", "title"]
    assert stored(services, session)["title"] == "Project News"


@pytest.mark.parametrize(("answer", "title"), [
    ("Fix the Login Bug", "Fix the Login Bug"),
    ('**"Fix the Login Bug."**', "Fix the Login Bug"),
    ("Title: Fix the Login Bug\n\nThat is my suggestion.", "Fix the Login Bug"),
    ("<think>\nThe user wants...\n</think>\n\n# Fix the Login Bug", "Fix the Login Bug"),
    ("“修复登录错误。”", "修复登录错误"),
    ("<think>still thinking", ""),
    ("", ""),
    ("one two three four five six seven eight nine", ""),
    ("x" * 61, ""),
])
def test_clean_title(answer, title):
    assert titles.clean_title(answer) == title


@pytest.mark.parametrize(("provider", "model", "route"), [
    ("claude", "opus", ("claude", "haiku")),
    ("anthropic", "claude-opus-5-5", ("anthropic", "claude-haiku-5-5")),
    ("ollama", "llama3.2", ("ollama", "llama3.2")),
])
def test_a_cheaper_model_of_the_same_provider_when_one_is_known(services, provider, model, route):
    assert titles.title_route(services, provider, model) == route


def test_the_fast_route_wins(services):
    services.settings.set_chat(fast="ollama/small")
    assert titles.title_route(services, "claude", "opus") == ("ollama", "small")


def test_claude_code_makes_a_title_with_no_tools_and_no_user_setup():
    from jarvis.llm.claude_code import option_fields
    from jarvis.llm.types import Request

    fields = option_fields(Request(model="haiku", messages=[], system="name it", plain=True), False, {})
    assert fields["tools"] == [] and fields["setting_sources"] == [] and fields["strict_mcp_config"]
    assert fields["system_prompt"] == "name it" and fields["max_turns"] == 1
