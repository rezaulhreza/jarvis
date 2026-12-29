"""Jarvis's shared tools, served to an agent that runs its own tools. Everything stays on 127.0.0.1."""

from __future__ import annotations

import asyncio
import json
import os
import sys

import httpx
import pytest

from jarvis.llm import codex, tool_host
from jarvis.llm.acp import AcpProvider
from jarvis.llm.catalog import BY_ID, acp_spec
from jarvis.llm.tool_host import ToolHost
from jarvis.llm.types import Event, ProviderError, Request
from jarvis.runtime.tools import Tool, ToolResult, schema

SSE = {"Accept": "application/json, text/event-stream"}


def make(name="note", risk="safe", run=None):
    async def echo(arguments, context):
        return ToolResult(f"{name}: {arguments.get('text')}", images=[{"media_type": "image/png", "data": "AAAA"}])
    return Tool(name, f"The {name} tool.", schema({"text": {"type": "string"}}, ["text"]), risk, run or echo, hosted=True)


async def yes(call):
    return True


@pytest.fixture
async def host():
    started = []

    async def start(tools, approve=yes):
        item = ToolHost(tools, "/work", approve)
        await item.start()
        started.append(item)
        return item

    yield start
    for item in started:
        await item.close()


async def post(host, method, params=None, headers=None, **extra):
    async with httpx.AsyncClient(timeout=10) as client:
        body = {"jsonrpc": "2.0", "id": 1, "method": method, "params": params or {}, **extra}
        return await client.post(host.url, json=body, headers={**host.headers, **(headers or {})})


async def call(host, name="note", arguments=None, headers=None):
    answer = await post(host, "tools/call", {"name": name, "arguments": {"text": "hi"} if arguments is None else arguments}, headers)
    return answer.json()["result"]


async def shown(host):
    """The events that the host adds to the agent's stream before the agent's next message."""
    async def read():
        return {}

    events = []
    while isinstance(event := await host.next(read), Event):
        events.append(event)
    return events


async def test_only_the_agent_of_this_turn_gets_in(host):
    served = await host([make()])
    assert served.url.startswith("http://127.0.0.1:")
    assert (await post(served, "tools/list", headers={"Authorization": "Bearer wrong"})).status_code == 401
    assert (await post(served, "tools/list", headers={"Authorization": ""})).status_code == 401
    assert (await post(served, "tools/list", headers={"Origin": "https://example.com"})).status_code == 403
    async with httpx.AsyncClient() as client:
        assert (await client.get(served.url, headers=served.headers)).status_code == 405
    await served.close()
    with pytest.raises(httpx.ConnectError):
        await post(served, "ping")


async def test_the_handshake_the_list_and_a_call(host):
    served = await host([make(), make("ring", "exec")])
    hello = (await post(served, "initialize", {"protocolVersion": "2025-06-18"})).json()["result"]
    assert hello["protocolVersion"] == "2025-06-18" and hello["serverInfo"]["name"] == "jarvis"
    newer = (await post(served, "initialize", {"protocolVersion": "2099-01-01"})).json()["result"]
    assert newer["protocolVersion"] == tool_host._VERSIONS[0]
    listed = (await post(served, "tools/list")).json()["result"]["tools"]
    assert [(t["name"], t["annotations"]["readOnlyHint"]) for t in listed] == [("note", True), ("ring", False)]
    assert listed[0]["inputSchema"]["required"] == ["text"]
    assert await call(served) == {"isError": False, "content": [
        {"type": "text", "text": "note: hi"}, {"type": "image", "data": "AAAA", "mimeType": "image/png"}]}
    # An unknown method is refused, so a client that tries a newer handshake first falls back to this one.
    assert (await post(served, "server/discover")).json()["error"]["code"] == -32601


async def test_the_official_mcp_client_understands_the_host(host):
    pytest.importorskip("mcp")
    httpx2 = pytest.importorskip("httpx2")
    from mcp import ClientSession
    from mcp.client.streamable_http import streamable_http_client
    served = await host([make()])
    async with httpx2.AsyncClient(headers=served.headers) as client, \
            streamable_http_client(served.url, http_client=client) as streams, ClientSession(streams[0], streams[1]) as session:
        await session.initialize()
        assert [tool.name for tool in (await session.list_tools()).tools] == ["note"]
        assert (await session.call_tool("note", {"text": "hi"})).content[0].text == "note: hi"


async def test_bad_calls_are_errors_for_the_model(host):
    async def broken(arguments, context):
        raise RuntimeError("no disk")

    served = await host([make(), make("broken", run=broken)])
    for name, arguments, expected in (("nothing", {}, "There is no tool called nothing."),
                                      ("note", {}, "Missing required argument: text"),
                                      ("note", [1], "The arguments must be an object."),
                                      ("broken", {"text": "x"}, "broken failed: no disk")):
        result = await call(served, name, arguments)
        assert result["isError"] and result["content"][0]["text"] == expected


async def test_a_declined_call_does_not_run(host):
    ran = []

    async def run(arguments, context):
        ran.append(arguments)
        return ToolResult("ran")

    async def no(request):
        return False

    for approve in (no, None):  # None: no one is here to say yes
        served = await host([make("ring", "exec", run)], approve)
        result = await call(served, "ring")
        assert result["isError"] and "declined" in result["content"][0]["text"]
    assert ran == []


async def test_the_approval_goes_to_the_card_the_agent_showed(host):
    asked = []

    async def approve(request):
        asked.append((request.id, request.input["text"]))
        return True

    served = await host([make("ring", "exec")], approve)
    served.announce("ring", {"text": "a"}, "card-a")
    served.announce("ring", {"text": "b"}, "card-b")
    await call(served, "ring", {"text": "b"})
    await call(served, "ring", {"text": "a"})
    assert asked == [("card-b", "b"), ("card-a", "a")] and await shown(served) == []

    await call(served, "ring", {"text": "c"})  # never shown by the agent: the host shows it
    events = await shown(served)
    assert [event.type for event in events] == ["tool.start", "tool.call", "tool.result"]
    assert {event["id"] for event in events} == {asked[-1][0]} and events[-1]["output"] == "ring: c"


async def test_a_card_never_waits_for_the_wrong_call(host):
    asked = []

    async def approve(request):
        asked.append(request.id)
        return True

    served = await host([make("ring", "exec")], approve)
    served.announce("ring", {}, "card-bad")
    assert (await call(served, "ring", {}))["isError"]  # refused before the approval
    served.announce("ring", {}, "card-unsent")
    served.forget("card-unsent")  # the agent ended the call before it came here
    await call(served, "ring", {"text": "a"})
    served.announce("ring", {"text": "a"}, "card-late")  # later than the call, which has a card of its own by now
    await call(served, "ring", {"text": "b"})
    assert len(set(asked)) == 2 and not any(card.startswith("card") for card in asked)
    served.announce("ring", {"text": "c"}, "card-c")  # another call than the late ones
    await call(served, "ring", {"text": "c"})
    assert asked[-1] == "card-c"


async def test_a_call_shows_while_the_agent_is_silent(host):
    messages, release = asyncio.Queue(), asyncio.Event()

    async def wait(arguments, context):
        await release.wait()
        return ToolResult("answered")

    served = await host([make("ask", run=wait)])
    running = asyncio.create_task(call(served, "ask"))
    events = [await asyncio.wait_for(served.next(messages.get), 5) for _ in range(2)]
    assert [event.type for event in events] == ["tool.start", "tool.call"]
    messages.put_nowait({"method": "x"})  # the read that waited all the time still gets the agent's message
    assert await asyncio.wait_for(served.next(messages.get), 5) == {"method": "x"}
    release.set()
    assert (await asyncio.wait_for(served.next(messages.get), 5))["output"] == "answered"
    await running


async def test_a_call_the_agent_gave_up_on_never_runs(host):
    ran, asked, answer = [], asyncio.Event(), asyncio.Event()

    async def run(arguments, context):
        ran.append(arguments)
        return ToolResult("ran")

    async def approve(request):
        asked.set()
        await answer.wait()
        return True

    async def give_up(session):
        async with httpx.AsyncClient() as client:
            body = {"jsonrpc": "2.0", "method": "notifications/cancelled", "params": {"requestId": 1}}
            answered = await client.post(served.url, json=body, headers={**served.headers, "Mcp-Session-Id": session})
            assert answered.status_code == 202

    served = await host([make("ring", "exec", run)], approve)
    waiting = asyncio.create_task(post(served, "tools/call", {"name": "ring", "arguments": {"text": "x"}},
                                       {**SSE, "Mcp-Session-Id": "mine"}))
    await asyncio.wait_for(asked.wait(), 5)
    await give_up("another client")  # its request has the same id
    await asyncio.sleep(0.1)
    assert not waiting.done()
    await give_up("mine")
    await asyncio.wait_for(waiting, 5)
    answer.set()  # a late yes
    await asyncio.sleep(0.05)
    assert ran == [] and (await shown(served))[-1]["is_error"]


@pytest.mark.parametrize(("given", "expected"), [("", "127.0.0.1"), ("localhost, .example.com", "localhost,.example.com,127.0.0.1"),
                                                 ("127.0.0.1", "127.0.0.1"), ("*", "*")])
def test_agents_never_reach_the_host_through_a_proxy(monkeypatch, given, expected):
    monkeypatch.delenv("no_proxy", raising=False)
    monkeypatch.setenv("NO_PROXY", given)
    assert set(tool_host.no_proxy().values()) == {expected}


async def test_both_kinds_of_agent_start_with_that_environment(monkeypatch):
    started = []

    async def spawn(*args, env, **kwargs):
        started.append(env["NO_PROXY"])
        raise OSError("not here")

    monkeypatch.delenv("NO_PROXY", raising=False)
    monkeypatch.delenv("no_proxy", raising=False)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
    for provider in (codex.CodexProvider(BY_ID["chatgpt"], {}), AcpProvider(acp_spec("fake", {"acp": ["fake"]}), {"acp": ["fake"]})):
        monkeypatch.setattr(codex, "find_program", lambda *args: "codex")
        with pytest.raises(ProviderError):
            async for _ in provider.stream(Request(model="m", messages=[])):
                pass
    assert started == ["127.0.0.1", "127.0.0.1"]


async def test_a_slow_call_sends_progress_and_ends_when_the_agent_hangs_up(host, monkeypatch):
    monkeypatch.setattr(tool_host, "_TICK", 0.05)
    started, release, ended = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def wait(arguments, context):
        started.set()
        try:
            await release.wait()
        finally:
            ended.set()
        return ToolResult("answered")

    served = await host([make("ask", run=wait)])
    body = {"jsonrpc": "2.0", "id": 7, "method": "tools/call",
            "params": {"name": "ask", "arguments": {"text": "?"}, "_meta": {"progressToken": "p1"}}}
    async with httpx.AsyncClient(timeout=10) as client:
        async with client.stream("POST", served.url, json=body, headers={**served.headers, **SSE}) as response:
            messages = []
            async for line in response.aiter_lines():
                if line.startswith("data:"):
                    messages.append(json.loads(line[5:]))
                    release.set()
        assert messages[0]["method"] == "notifications/progress" and messages[0]["params"]["progressToken"] == "p1"
        assert messages[-1]["id"] == 7 and messages[-1]["result"]["content"][0]["text"] == "answered"

        for event in (started, release, ended):
            event.clear()
        async with client.stream("POST", served.url, json=body, headers={**served.headers, **SSE}):
            await asyncio.wait_for(started.wait(), 5)
    await asyncio.wait_for(ended.wait(), 5)


async def test_the_end_of_the_turn_stops_a_running_call(host):
    started, ended = asyncio.Event(), asyncio.Event()

    async def wait(arguments, context):
        started.set()
        try:
            await asyncio.sleep(60)
        finally:
            ended.set()

    served = await host([make("ask", run=wait)])
    running = asyncio.create_task(post(served, "tools/call", {"name": "ask", "arguments": {"text": "?"}}, SSE))
    await asyncio.wait_for(started.wait(), 5)
    await asyncio.wait_for(served.close(), 5)
    assert ended.is_set()
    await asyncio.gather(running, return_exceptions=True)


async def test_the_stdio_bridge_answers_out_of_order_and_reports_a_lost_host(host):
    release = asyncio.Event()

    async def wait(arguments, context):
        await release.wait()
        return ToolResult("slow")

    served = await host([make(), make("ask", run=wait)])
    entry = served.acp_server(http=False)
    environment = {**os.environ, **{item["name"]: item["value"] for item in entry["env"]}, "http_proxy": "http://127.0.0.1:9"}
    assert not any(served.headers["Authorization"][7:] in part for part in entry["args"])  # no token in the process list
    bridge = await asyncio.create_subprocess_exec(entry["command"], *entry["args"], env=environment,
                                                  stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE)

    async def send(number, method, **params):
        message = {"jsonrpc": "2.0", "method": method, "params": params, **({"id": number} if number else {})}
        bridge.stdin.write(json.dumps(message).encode() + b"\n")
        await bridge.stdin.drain()

    async def read():
        return json.loads(await asyncio.wait_for(bridge.stdout.readline(), 10))

    try:
        await send(0, "notifications/initialized")  # no answer
        await send(1, "tools/call", name="ask", arguments={"text": "?"})
        await send(2, "tools/list")
        assert (await read())["id"] == 2
        release.set()
        slow = await read()
        assert slow["id"] == 1 and slow["result"]["content"][0]["text"] == "slow"
        await served.close()
        await send(3, "tools/list")
        lost = await read()
        assert lost["id"] == 3 and "Jarvis did not answer" in lost["error"]["message"]
    finally:
        bridge.stdin.close()
        assert await asyncio.wait_for(bridge.wait(), 5) == 0


def test_the_packaged_app_is_its_own_bridge(monkeypatch):
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    entry = ToolHost([], "", None).acp_server(http=False)
    assert entry["command"] == sys.executable and entry["args"] == ["--tool-bridge"]


def test_the_names_agents_give_a_shared_tool():
    served = ToolHost([make("search_history")], "", None)
    for name in ("jarvis_search_history", "mcp__jarvis__search_history", "jarvis.search_history", "jarvis/search_history"):
        assert served.own_name(name) == "search_history"
    for name in ("search_history", "jarvis_other", "myjarvis_search_history", "jarvis_search_history x", "jarvis"):
        assert served.own_name(name) is None


# --- Codex --------------------------------------------------------------------


async def codex_turn(monkeypatch, items=(), **fields):
    """One turn against a scripted app server. Returns the events and the calls Codex got."""
    calls = []
    end = {"method": "turn/completed", "params": {"threadId": "t", "turn": {"status": "completed"}}}
    waiting = [*items, end]

    class Server:
        async def call(self, method, params):
            calls.append((method, params))
            return {"thread": {"id": "t"}}

        async def request(self, method, params):
            return 1

        async def send(self, message):
            calls.append(("send", message))

        async def read(self):
            step = waiting.pop(0)
            return await step(calls) if callable(step) else step

        async def close(self):
            pass

    provider = codex.CodexProvider(BY_ID["chatgpt"], {})

    async def server(*args, **kwargs):
        return Server()

    monkeypatch.setattr(provider, "_server", server)
    request = Request(model="m", messages=[{"role": "user", "content": [{"type": "text", "text": "go"}]}], **fields)
    return [event async for event in provider.stream(request)], calls


async def test_codex_gets_the_shared_tools_on_a_new_and_a_resumed_thread(monkeypatch):
    for state, method in (({}, "thread/start"), ({"thread_id": "t", "seen": 0}, "thread/resume")):
        _, calls = await codex_turn(monkeypatch, extra_tools=[make()], approve=yes, state=state)
        assert calls[0][0] == method
        server = calls[0][1]["config"]["mcp_servers.jarvis"]
        assert server["url"].startswith("http://127.0.0.1:") and server["http_headers"]["Authorization"].startswith("Bearer ")
        assert server["default_tools_approval_mode"] == "approve"  # Jarvis asks, so Codex must not


async def test_codex_gets_no_server_without_tools_or_for_a_plain_answer(monkeypatch):
    for fields in ({}, {"extra_tools": [make()], "plain": True}):
        _, calls = await codex_turn(monkeypatch, **fields)
        assert "config" not in calls[0][1]


async def test_a_shared_call_of_codex_asks_on_its_own_card_and_shows_its_text(monkeypatch):
    asked = []
    item = {"type": "mcpToolCall", "id": "item-1", "server": "jarvis", "tool": "ring", "arguments": {"text": "x"}}

    async def approve(request):
        asked.append(request.id)
        return True

    async def run_it(calls):
        server = calls[0][1]["config"]["mcp_servers.jarvis"]
        async with httpx.AsyncClient() as client:
            answer = await client.post(server["url"], headers=server["http_headers"], json={
                "jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "ring", "arguments": {"text": "x"}}})
        return {"method": "item/completed", "params": {"threadId": "t", "item": {**item, "result": answer.json()["result"]}}}

    events, _ = await codex_turn(monkeypatch, [{"method": "item/started", "params": {"threadId": "t", "item": item}}, run_it],
                                 extra_tools=[make("ring", "exec")], approve=approve)
    assert asked == ["item-1"]
    assert next(e for e in events if e.type == "tool.call")["name"] == "ring"
    result = next(e for e in events if e.type == "tool.result")
    assert result["output"] == "ring: x" and not result["is_error"] and result["images"]


def test_another_server_of_codex_keeps_its_full_name():
    item = {"type": "mcpToolCall", "id": "i", "server": "github", "tool": "search", "arguments": {}, "result": {"isError": True}}
    assert codex._describe(item)[0] == "github.search"
    assert codex._item_completed(item)[0]["is_error"]
