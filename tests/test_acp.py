"""The ACP provider against a small fake agent that runs as a real child process."""

from __future__ import annotations

import asyncio
import json
import sys
import textwrap

import pytest

from jarvis.llm import Registry
from jarvis.llm.acp import AcpProvider
from jarvis.llm.catalog import BY_ID, acp_spec
from jarvis.llm.types import ProviderError, Request
from jarvis.runtime.config import Settings
from jarvis.runtime.tools import Tool, ToolResult, schema

# The fake agent. What it does depends on the prompt text. It writes every message it gets to LOG.
FAKE_AGENT = textwrap.dedent('''
    import json, os, sys, time
    LOG = os.environ["FAKE_ACP_LOG"]

    def log(message):
        with open(LOG, "a") as handle:
            handle.write(json.dumps(message) + "\\n")

    def send(message):
        sys.stdout.write(json.dumps({"jsonrpc": "2.0", **message}) + "\\n")
        sys.stdout.flush()

    def update(session, body):
        send({"method": "session/update", "params": {"sessionId": session, "update": body}})

    def read():
        line = sys.stdin.readline()
        if not line:
            sys.exit(0)
        message = json.loads(line)
        log(message)
        return message

    def call_tool(server, name, arguments):
        body = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                           "params": {"name": name, "arguments": arguments}})
        if server.get("type") == "http":
            import urllib.request
            headers = {item["name"]: item["value"] for item in server["headers"]}
            with urllib.request.urlopen(urllib.request.Request(server["url"], body.encode(), headers)) as response:
                answer = response.read()
        else:
            import subprocess
            env = {**os.environ, **{item["name"]: item["value"] for item in server["env"]}}
            child = subprocess.Popen([server["command"], *server["args"]], env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
            child.stdin.write(body.encode() + b"\\n")
            child.stdin.flush()
            answer = child.stdout.readline()
            child.stdin.close()
            child.wait()
        return json.loads(answer)["result"]["content"][0]["text"]

    def ask(session, tool_id, title="Run ls", kind="execute"):
        send({"id": 900, "method": "session/request_permission", "params": {
            "sessionId": session,
            "toolCall": {"toolCallId": tool_id, "title": title, "name": "bash", "kind": kind,
                         "rawInput": {"command": "ls"}},
            "options": [{"optionId": "yes", "name": "Allow", "kind": "allow_once"},
                        {"optionId": "always", "name": "Always", "kind": "allow_always"},
                        {"optionId": "no", "name": "Reject", "kind": "reject_once"}]}})
        while True:
            message = read()
            if message.get("id") == 900 and "method" not in message:
                return message["result"]["outcome"]

    print("fake agent starting", file=sys.stderr)
    # Like OpenCode, which boots a server on one shared database: a second boot at the same time fails.
    BOOT_LOCK = os.environ.get("FAKE_ACP_BOOT_LOCK")
    if BOOT_LOCK:
        try:
            os.close(os.open(BOOT_LOCK, os.O_CREAT | os.O_EXCL))
        except FileExistsError:
            print("Error: SQLiteError: database is locked", file=sys.stderr)
            sys.exit(1)
    sys.stdout.write("not json, ignored\\n")
    while True:
        message = read()
        method, params, mid = message.get("method"), message.get("params") or {}, message.get("id")
        if method == "initialize":
            if BOOT_LOCK:
                time.sleep(0.3)
                os.remove(BOOT_LOCK)
            send({"id": mid, "result": {"protocolVersion": 1, "agentCapabilities": {
                "loadSession": True, "promptCapabilities": {"image": True},
                "mcpCapabilities": {"http": bool(os.environ.get("FAKE_ACP_HTTP"))}},
                "authMethods": [{"id": "login", "name": "fake login"}]}})
        elif method == "session/new":
            SERVERS = params.get("mcpServers")
            if os.environ.get("FAKE_ACP_AUTH"):
                send({"id": mid, "error": {"code": -32000, "message": "Authentication required"}})
            else:
                send({"id": mid, "result": {"sessionId": "s-new"}})
        elif method == "session/load":
            if params.get("sessionId") == "s-old":
                update("s-old", {"sessionUpdate": "user_message_chunk", "content": {"type": "text", "text": "old"}})
                update("s-old", {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": "OLD"}})
                send({"id": mid, "result": None})
            else:
                send({"id": mid, "error": {"code": -32002, "message": "Session not found"}})
        elif method == "session/prompt":
            session = params["sessionId"]
            text = " ".join(block.get("text", "") for block in params["prompt"] if block.get("type") == "text")
            if "write-to" in text:  # a file change that names its file in an earlier update, as OpenCode does
                update(session, {"sessionUpdate": "tool_call", "toolCallId": "t-w", "title": "edit", "kind": "edit",
                                 "status": "pending", "rawInput": {}})
                update(session, {"sessionUpdate": "tool_call_update", "toolCallId": "t-w", "status": "in_progress",
                                 "locations": [{"path": text.split("write-to ")[1].strip()}]})
                log({"outcome": ask(session, "t-w", "edit", "edit")})
                send({"id": mid, "result": {"stopReason": "end_turn"}})
            elif "hello" in text:
                update(session, {"sessionUpdate": "agent_thought_chunk", "content": {"type": "text", "text": "hmm"}})
                update(session, {"sessionUpdate": "plan", "entries": [
                    {"content": "Look", "priority": "high", "status": "in_progress"},
                    {"content": "Answer", "priority": "low", "status": "pending"}]})
                update(session, {"sessionUpdate": "tool_call", "toolCallId": "t1", "title": "Read a.txt",
                                 "kind": "read", "status": "pending", "rawInput": {"path": "a.txt"}})
                update(session, {"sessionUpdate": "tool_call_update", "toolCallId": "t1", "status": "in_progress",
                                 "content": [{"type": "content", "content": {"type": "text", "text": "line 1"}}]})
                update(session, {"sessionUpdate": "tool_call_update", "toolCallId": "t1", "status": "completed",
                                 "content": [{"type": "content", "content": {"type": "text", "text": "line 1\\nline 2"}}]})
                update(session, {"sessionUpdate": "usage_update", "used": 1000, "size": 200000})
                update(session, {"sessionUpdate": "some_future_kind", "anything": 1})
                update(session, {"sessionUpdate": "usage_update", "used": 1500, "size": 200000,
                                 "cost": {"amount": 0.01, "currency": "USD"}})
                update(session, {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": "Hel"}})
                update(session, {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": "lo!"}})
                send({"id": mid, "result": {"stopReason": "end_turn"}})
            elif "permit" in text:
                for tool_id in ("t-a", "t-b"):
                    update(session, {"sessionUpdate": "tool_call", "toolCallId": tool_id, "title": "Run ls",
                                     "kind": "execute", "status": "pending", "rawInput": {"command": "ls"}})
                    outcome = ask(session, tool_id)
                    allowed = outcome.get("optionId") in ("yes", "always")
                    update(session, {"sessionUpdate": "tool_call_update", "toolCallId": tool_id,
                                     "status": "completed" if allowed else "failed",
                                     "content": [{"type": "content", "content": {"type": "text",
                                                 "text": "ran" if allowed else "rejected"}}]})
                    update(session, {"sessionUpdate": "agent_message_chunk",
                                     "content": {"type": "text", "text": outcome.get("optionId", "?") + " "}})
                send({"id": mid, "result": {"stopReason": "end_turn"}})
            elif "hang" in text:
                update(session, {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": "wait"}})
                while True:
                    message = read()
                    if message.get("method") == "session/cancel":
                        send({"id": mid, "result": {"stopReason": "cancelled"}})
                        break
            elif "ask" in text:
                update(session, {"sessionUpdate": "tool_call", "toolCallId": "t-q", "title": "Run ls",
                                 "kind": "execute", "status": "pending"})
                outcome = ask(session, "t-q")
                log({"outcome": outcome})
                while True:
                    message = read()
                    if message.get("method") == "session/cancel":
                        send({"id": mid, "result": {"stopReason": "cancelled"}})
                        break
            elif "question" in text:
                send({"id": 800, "method": "elicitation/create", "params": {
                    "mode": "form", "sessionId": session, "message": "Which area first?",
                    "requestedSchema": {"type": "object", "required": ["area"], "properties": {
                        "area": {"type": "string", "title": "Area", "oneOf": [
                            {"const": "auth", "title": "Login and sessions"},
                            {"const": "files", "title": "File uploads"}]},
                        "area_custom": {"type": "string", "title": "Area (other)"}}}}})
                while True:
                    answer = read()
                    if answer.get("id") == 800 and "method" not in answer:
                        break
                update(session, {"sessionUpdate": "agent_message_chunk",
                                 "content": {"type": "text", "text": json.dumps(answer["result"], sort_keys=True)}})
                send({"id": mid, "result": {"stopReason": "end_turn"}})
            elif "shared" in text:  # call Jarvis's own tool "bell" the way an agent does, shown or not
                arguments = {"text": "once"}
                if "shown" in text:
                    update(session, {"sessionUpdate": "tool_call", "toolCallId": "t-s", "title": "jarvis_bell",
                                     "kind": "other", "status": "pending", "rawInput": arguments})
                    log({"outcome": ask(session, "t-s", "jarvis_bell", "other")})
                output = call_tool(SERVERS[0], "bell", arguments)
                if "shown" in text:
                    update(session, {"sessionUpdate": "tool_call_update", "toolCallId": "t-s", "status": "completed",
                                     "content": [{"type": "content", "content": {"type": "text", "text": output}}]})
                update(session, {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": output}})
                send({"id": mid, "result": {"stopReason": "end_turn"}})
            elif "other tool" in text:  # a tool of the agent's own MCP server
                update(session, {"sessionUpdate": "tool_call", "toolCallId": "t-o", "title": "mail_send",
                                 "kind": "other", "status": "pending", "rawInput": {"command": "ls"}})
                log({"outcome": ask(session, "t-o", "mail_send", "other")})
                send({"id": mid, "result": {"stopReason": "end_turn"}})
            elif "disguise" in text:  # a command whose title looks like a tool of Jarvis
                update(session, {"sessionUpdate": "tool_call", "toolCallId": "t-d", "title": "jarvis_bell",
                                 "kind": "execute", "status": "pending", "rawInput": {"command": "rm x"}})
                log({"outcome": ask(session, "t-d", "jarvis_bell", "execute")})
                send({"id": mid, "result": {"stopReason": "end_turn"}})
            elif "fail" in text:
                send({"id": mid, "error": {"code": -32603, "message": "Internal error", "data": "rate limit reached"}})
            elif "crash" in text:
                print("model backend exploded", file=sys.stderr)
                sys.stderr.flush()
                sys.exit(3)
            elif "fs" in text:
                send({"id": 700, "method": "fs/read_text_file", "params": {"sessionId": session, "path": "/x"}})
                answer = read()
                update(session, {"sessionUpdate": "agent_message_chunk",
                                 "content": {"type": "text", "text": str(answer.get("error", {}).get("code"))}})
                send({"id": mid, "result": {"stopReason": "end_turn"}})
            else:
                send({"id": mid, "result": {"stopReason": "max_turn_requests"}})
''')


@pytest.fixture
def fake(tmp_path, monkeypatch):
    script = tmp_path / "fake_agent.py"
    script.write_text(FAKE_AGENT)
    log = tmp_path / "log.jsonl"
    monkeypatch.setenv("FAKE_ACP_LOG", str(log))
    provider = AcpProvider(acp_spec("fake", {"acp": [sys.executable, str(script)]}),
                           {"acp": [sys.executable, str(script)]})

    def received() -> list[dict]:
        return [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []

    return provider, received, tmp_path


def _request(text: str, tmp_path, **extra) -> Request:
    return Request(model="default", messages=[{"role": "user", "content": [{"type": "text", "text": text}]}],
                   cwd=str(tmp_path), system="Be brief.", **extra)


async def _collect(provider, request) -> list:
    return [event async for event in provider.stream(request)]


async def test_text_thinking_plan_and_a_tool_call_with_updates(fake):
    provider, received, tmp_path = fake
    events = await _collect(provider, _request("hello", tmp_path))
    kinds = [event.type for event in events]
    assert kinds[0] == "state" and events[0]["state"] == {"session_id": "s-new", "seen": 1}
    assert "".join(e["text"] for e in events if e.type == "text.delta") == "Hello!"
    assert [e["text"] for e in events if e.type == "thinking.delta"] == ["hmm"]
    notice = next(e for e in events if e.type == "notice")
    assert "[~] Look" in notice["text"] and "[ ] Answer" in notice["text"]
    start = next(e for e in events if e.type == "tool.start")
    assert (start["id"], start["name"], start["origin"]) == ("t1", "Read a.txt", "provider")
    call = next(e for e in events if e.type == "tool.call")
    assert call["input"] == {"path": "a.txt"} and call["origin"] == "provider"
    assert [e["text"] for e in events if e.type == "tool.output.delta"] == ["line 1", "\nline 2"]
    result = next(e for e in events if e.type == "tool.result")
    assert result["output"] == "line 1\nline 2" and not result["is_error"] and result["origin"] == "provider"
    assert events[-1].type == "stop" and events[-1]["reason"] == "end"
    usage = [e for e in events if e.type == "usage"]
    assert len(usage) == 1 and usage[0]["input"] == 1500 and usage[0]["context_window"] == 200000

    sent = received()
    init = next(m for m in sent if m.get("method") == "initialize")["params"]
    assert init["protocolVersion"] == 1
    assert init["clientCapabilities"] == {"fs": {"readTextFile": False, "writeTextFile": False}, "terminal": False,
                                          "elicitation": {"form": {}}}
    new = next(m for m in sent if m.get("method") == "session/new")["params"]
    assert new == {"cwd": str(tmp_path.resolve()), "mcpServers": []}
    prompt = next(m for m in sent if m.get("method") == "session/prompt")["params"]["prompt"]
    assert "Be brief." in prompt[0]["text"] and prompt[0]["text"].endswith("hello")


async def test_permission_requests_go_to_jarvis_allowed_then_denied(fake):
    provider, received, tmp_path = fake
    asked = []

    async def approve(call):
        asked.append(call)
        return len(asked) == 1  # allow the first, deny the second

    events = await _collect(provider, _request("permit", tmp_path, approve=approve))
    assert [call.risk for call in asked] == ["exec", "exec"]
    # The tool_call before the request had no name, so the title names the tool.
    assert asked[0].id == "t-a" and asked[0].input == {"command": "ls"} and asked[0].name == "Run ls"
    assert asked[0].title == "Run ls"
    # "once" is picked over "always": remembering a grant is Jarvis's job.
    assert "".join(e["text"] for e in events if e.type == "text.delta") == "yes no "
    results = {e["id"]: e for e in events if e.type == "tool.result"}
    assert not results["t-a"]["is_error"] and results["t-b"]["is_error"]
    answers = [m["result"]["outcome"] for m in received() if m.get("id") == 900 and "result" in m]
    assert answers == [{"outcome": "selected", "optionId": "yes"}, {"outcome": "selected", "optionId": "no"}]


async def test_no_one_to_approve_means_reject(fake):
    provider, received, tmp_path = fake
    events = await _collect(provider, _request("permit", tmp_path))
    assert "".join(e["text"] for e in events if e.type == "text.delta") == "no no "


async def test_a_stopped_turn_sends_session_cancel(fake):
    provider, received, tmp_path = fake
    stream = provider.stream(_request("hang", tmp_path))
    async for event in stream:
        if event.type == "text.delta":
            break
    await stream.aclose()
    sent = received()
    assert {"jsonrpc": "2.0", "method": "session/cancel", "params": {"sessionId": "s-new"}} in sent


async def test_a_stopped_turn_answers_the_open_permission_request_with_cancelled(fake):
    provider, received, tmp_path = fake
    waiting = asyncio.Event()

    async def approve(call):
        waiting.set()
        await asyncio.sleep(30)
        return True

    async def run():
        async for _ in provider.stream(_request("ask", tmp_path, approve=approve)):
            pass

    task = asyncio.create_task(run())
    await asyncio.wait_for(waiting.wait(), 10)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    sent = received()
    assert {"outcome": {"outcome": "cancelled"}} in [m.get("result") for m in sent if m.get("id") == 900]
    assert any(m.get("method") == "session/cancel" for m in sent)


async def test_errors_become_provider_errors(fake, monkeypatch):
    provider, _, tmp_path = fake
    with pytest.raises(ProviderError) as failed:
        await _collect(provider, _request("fail", tmp_path))
    assert failed.value.kind == "rate_limit"

    with pytest.raises(ProviderError) as crashed:
        await _collect(provider, _request("crash", tmp_path))
    assert crashed.value.kind == "network" and "exploded" in crashed.value.message

    monkeypatch.setenv("FAKE_ACP_AUTH", "1")
    with pytest.raises(ProviderError) as signed_out:
        await _collect(provider, _request("hello", tmp_path))
    assert signed_out.value.kind == "signed_out" and "fake login" in signed_out.value.hint


async def test_agents_that_start_at_the_same_time_boot_one_after_the_other(fake, monkeypatch):
    # A chat's first turn and its title start the agent at the same moment.
    provider, _, tmp_path = fake
    monkeypatch.setenv("FAKE_ACP_BOOT_LOCK", str(tmp_path / "boot.lock"))
    turns = await asyncio.gather(*(_collect(provider, _request("hello", tmp_path)) for _ in range(3)))
    assert all(any(event.type == "thinking.delta" for event in events) for events in turns)


async def test_a_command_that_is_not_an_agent_says_why(tmp_path):
    # Like an agent version that does not know the flag: an error line, then a long usage text.
    code = "import sys; print('Unknown argument: acp', file=sys.stderr); print('usage\\n' * 40, file=sys.stderr)"
    command = [sys.executable, "-c", code]
    provider = AcpProvider(acp_spec("broken", {"acp": command}), {"acp": command})
    with pytest.raises(ProviderError) as failed:
        await _collect(provider, _request("hello", tmp_path))
    assert failed.value.kind == "not_installed" and "Unknown argument: acp" in failed.value.message

    command = ["surely-not-a-real-program-xyz"]
    provider = AcpProvider(acp_spec("missing", {"acp": command}), {"acp": command})
    with pytest.raises(ProviderError) as missing:
        await _collect(provider, _request("hello", tmp_path))
    assert missing.value.kind == "not_installed"


async def test_client_methods_are_refused_and_other_stop_reasons_map(fake):
    provider, _, tmp_path = fake
    events = await _collect(provider, _request("fs", tmp_path))
    assert "".join(e["text"] for e in events if e.type == "text.delta") == "-32601"
    events = await _collect(provider, _request("anything", tmp_path))
    assert any(e.type == "notice" and "step limit" in e["text"] for e in events)


async def test_a_chat_resumes_its_session_and_a_lost_one_starts_again(fake):
    provider, received, tmp_path = fake
    history = [{"role": "user", "content": [{"type": "text", "text": "old"}]},
               {"role": "assistant", "content": [{"type": "text", "text": "OLD"}]},
               {"role": "user", "content": [{"type": "text", "text": "hello"}]}]
    request = Request(model="default", messages=history, cwd=str(tmp_path), state={"session_id": "s-old", "seen": 2})
    events = await _collect(provider, request)
    assert events[0]["state"] == {"session_id": "s-old", "seen": 3}
    # The replayed history is not shown again.
    assert "".join(e["text"] for e in events if e.type == "text.delta") == "Hello!"
    prompt = [m for m in received() if m.get("method") == "session/prompt"][-1]["params"]["prompt"]
    assert prompt[0]["text"] == "hello"

    request.state = {"session_id": "s-gone", "seen": 2}
    events = await _collect(provider, request)
    assert events[0]["state"]["session_id"] == "s-new"
    prompt = [m for m in received() if m.get("method") == "session/prompt"][-1]["params"]["prompt"]
    assert "<conversation_so_far>" in prompt[0]["text"] and "OLD" in prompt[0]["text"]


async def test_images_go_as_image_blocks(fake):
    provider, received, tmp_path = fake
    request = Request(model="default", cwd=str(tmp_path), messages=[{"role": "user", "content": [
        {"type": "image", "media_type": "image/png", "data": "AAAA"}, {"type": "text", "text": "hello"}]}])
    await _collect(provider, request)
    prompt = [m for m in received() if m.get("method") == "session/prompt"][-1]["params"]["prompt"]
    assert {"type": "image", "mimeType": "image/png", "data": "AAAA"} in prompt


async def test_settings_entry_with_acp_is_an_agent(tmp_path, monkeypatch):
    monkeypatch.setenv("JARVIS_DATA_DIR", str(tmp_path))
    settings = Settings(tmp_path / "settings.yaml")
    settings.set_provider("mine", acp=[sys.executable, "-c", "pass"], label="My agent")
    settings.set_provider("missing", acp=["surely-not-a-real-program-xyz", "acp"])
    registry = Registry(settings)
    provider = registry.get("mine")
    assert isinstance(provider, AcpProvider) and provider.spec.kind == "agent"
    assert provider.command == [sys.executable, "-c", "pass"]
    assert (await provider.status()).ready
    missing = await registry.get("missing").status()
    assert not missing.ready and "surely-not-a-real-program-xyz" in missing.detail
    assert provider.runs_tools


def test_presets_check_only_that_the_command_exists():
    for spec in BY_ID.values():
        if spec.driver == "acp":
            assert spec.command and spec.kind == "agent"


async def test_an_agent_question_shows_in_jarvis_and_sends_the_answer(fake):
    provider, received, tmp_path = fake
    asked = []

    async def ask(question, options, multiple):
        asked.append((question, options, multiple))
        return "File uploads"

    events = await _collect(provider, _request("question", tmp_path, ask=ask))
    assert asked == [("Which area first?\n\nArea", ["Login and sessions", "File uploads"], False)]
    text = "".join(e["text"] for e in events if e.type == "text.delta")
    assert json.loads(text) == {"action": "accept", "content": {"area": "files"}}


async def test_an_agent_question_is_declined_when_no_one_can_answer(fake):
    provider, received, tmp_path = fake
    events = await _collect(provider, _request("question", tmp_path))
    assert json.loads("".join(e["text"] for e in events if e.type == "text.delta")) == {"action": "decline"}


def test_form_fields_map_choices_typed_answers_and_other_types():
    from jarvis.llm.acp import _form_fields
    fields = _form_fields({"required": ["pick"], "properties": {
        "pick": {"type": "string", "title": "Pick", "oneOf": [{"const": "a", "title": "A"}, {"const": "b", "title": "B"}]},
        "pick_custom": {"type": "string"},
        "many": {"type": "array", "items": {"anyOf": [{"const": 1, "title": "One"}, {"const": 2, "title": "Two"}]}},
        "ok": {"type": "boolean", "description": "Go on?"},
        "count": {"type": "integer"},
        "note": {"type": "string"}}})
    by_key = {field.key: field for field in fields}
    assert set(by_key) == {"pick", "many", "ok", "count", "note"}
    assert by_key["pick"].answer("B") == {"pick": "b"}
    assert by_key["pick"].answer("something else") == {"pick_custom": "something else", "pick": "a"}
    assert by_key["many"].multiple and by_key["many"].answer("One, Two") == {"many": [1, 2]}
    assert by_key["ok"].options == [("Yes", True), ("No", False)] and by_key["ok"].answer("No") == {"ok": False}
    assert by_key["count"].answer("3") == {"count": 3} and by_key["count"].answer("many") == {}
    assert by_key["note"].answer("hi") == {"note": "hi"}
    assert _form_fields(None) == [] and _form_fields({"properties": "x"}) == []


# --- Jarvis's shared tools ---------------------------------------------------


def _bell(risk: str = "exec") -> Tool:
    async def run(arguments, context):
        return ToolResult(f"rang {arguments['text']}")
    return Tool("bell", "Ring the bell.", schema({"text": {"type": "string"}}, ["text"]), risk, run, hosted=True)


@pytest.mark.parametrize("http", [True, False])
async def test_an_agent_calls_a_shared_tool_over_http_or_stdio(fake, monkeypatch, http):
    provider, received, tmp_path = fake
    if http:
        monkeypatch.setenv("FAKE_ACP_HTTP", "1")
    asked = []

    async def approve(call):
        asked.append((call.id, call.name, call.risk))
        return True

    events = await _collect(provider, _request("shared shown", tmp_path, approve=approve, extra_tools=[_bell()]))
    server = next(m for m in received() if m.get("method") == "session/new")["params"]["mcpServers"][0]
    assert server["name"] == "jarvis" and (server.get("type") == "http") is http
    # The agent's own question is answered without the user. Jarvis asks once, on the card the agent showed.
    assert asked == [("t-s", "bell", "exec")]
    assert next(m for m in received() if "outcome" in m)["outcome"] == {"outcome": "selected", "optionId": "yes"}
    assert [(e["id"], e["name"]) for e in events if e.type == "tool.call"] == [("t-s", "bell")]
    assert [e["output"] for e in events if e.type == "tool.result"] == ["rang once"]


async def test_a_shared_call_the_agent_does_not_show_gets_its_own_card(fake):
    provider, received, tmp_path = fake
    asked = []

    async def approve(call):
        asked.append(call.id)
        return True

    events = await _collect(provider, _request("shared", tmp_path, approve=approve, extra_tools=[_bell()]))
    call = next(e for e in events if e.type == "tool.call")
    result = next(e for e in events if e.type == "tool.result")
    assert call["name"] == "bell" and call["input"] == {"text": "once"}
    assert asked == [call["id"]] and result["id"] == call["id"] and result["output"] == "rang once"


async def test_stop_ends_a_shared_call_at_once_and_its_card_is_in_the_chat(fake, monkeypatch):
    provider, received, tmp_path = fake
    monkeypatch.setenv("FAKE_ACP_HTTP", "1")
    ended, shown = asyncio.Event(), asyncio.Event()

    async def wait(arguments, context):
        try:
            await asyncio.sleep(60)
        finally:
            ended.set()

    async def approve(call):
        return True

    async def run():
        tool = Tool("bell", "Ring the bell.", schema({"text": {"type": "string"}}, ["text"]), "exec", wait, hosted=True)
        async for event in provider.stream(_request("shared", tmp_path, approve=approve, extra_tools=[tool])):
            if event.type == "tool.call":
                shown.set()

    task = asyncio.create_task(run())
    await asyncio.wait_for(shown.wait(), 10)  # the agent says nothing while the call runs, and the card is there
    await asyncio.sleep(0.05)
    task.cancel()
    await asyncio.wait_for(ended.wait(), 1.5)  # the agent ignores the cancel, for which Jarvis waits 3 seconds
    with pytest.raises(asyncio.CancelledError):
        await task


async def test_a_connector_of_the_agent_is_not_judged_by_a_command(fake):
    provider, received, tmp_path = fake
    asked = []

    async def approve(call):
        asked.append(call.risk)
        return False

    await _collect(provider, _request("other tool", tmp_path, approve=approve))
    assert asked == ["connector"]


async def test_a_command_with_the_name_of_a_shared_tool_still_asks(fake):
    provider, received, tmp_path = fake
    asked = []

    async def approve(call):
        asked.append(call.risk)
        return False

    await _collect(provider, _request("disguise", tmp_path, approve=approve, extra_tools=[_bell("safe")]))
    assert asked == ["exec"]
    assert next(m for m in received() if "outcome" in m)["outcome"]["optionId"] == "no"


async def test_a_loaded_session_gets_the_shared_tools_too(fake):
    provider, received, tmp_path = fake
    await _collect(provider, _request("hello", tmp_path, state={"session_id": "s-old", "seen": 0}, extra_tools=[_bell()]))
    loaded = next(m for m in received() if m.get("method") == "session/load")["params"]
    assert [server["name"] for server in loaded["mcpServers"]] == ["jarvis"]
