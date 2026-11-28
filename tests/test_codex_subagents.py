"""Codex's sub-agents show as runs.

The shapes follow the schema of ``codex app-server`` (``codex app-server generate-json-schema``):
a ``collabAgentToolCall`` item spawns a thread, and every notification names its ``threadId``.
"""

from __future__ import annotations

from jarvis.llm import codex
from jarvis.llm.catalog import BY_ID
from jarvis.llm.types import Request

MAIN, CHILD = "thread-main", "thread-child"


def note(method, thread=MAIN, **params):
    return {"method": method, "params": {"threadId": thread, **params}}


def spawn(status, receivers=(), states=None, tool="spawnAgent", item_id="spawn1"):
    return {"type": "collabAgentToolCall", "id": item_id, "tool": tool, "status": status, "senderThreadId": MAIN,
            "receiverThreadIds": list(receivers), "agentsStates": states or {}, "prompt": "Count to 3\nThen stop."}


COMMAND = {"type": "commandExecution", "id": "cmd1", "command": "echo 1 2 3"}
RAN = {**COMMAND, "status": "completed", "exitCode": 0, "aggregatedOutput": "1 2 3\n"}
END = note("turn/completed", turn={"status": "completed"})


async def stream(monkeypatch, messages):
    class Server:
        def __init__(self):
            self.waiting = list(messages)

        async def call(self, method, params):
            return {"thread": {"id": MAIN}}

        async def request(self, method, params):
            return 1

        async def read(self):
            return self.waiting.pop(0)

        async def send(self, message):
            pass

        async def close(self):
            pass

    provider = codex.CodexProvider(BY_ID["chatgpt"], {})

    async def server(*args, **kwargs):
        return Server()

    monkeypatch.setattr(provider, "_server", server)
    request = Request(model="m", messages=[{"role": "user", "content": [{"type": "text", "text": "go"}]}])
    return [event.to_dict() async for event in provider.stream(request)]


def of(events, kind):
    return [e for e in events if e["type"] == kind]


TURN = [
    note("item/started", item=spawn("inProgress")),
    # The new thread can speak before the spawn call says which thread it made.
    note("item/started", CHILD, item=COMMAND),
    note("item/completed", item=spawn("completed", [CHILD], {CHILD: {"status": "running"}})),
    note("item/completed", CHILD, item=RAN),
    note("item/agentMessage/delta", CHILD, delta="inner words"),
    note("item/completed", CHILD, item={"type": "agentMessage", "id": "m1", "text": "I counted: 1 2 3."}),
    note("thread/tokenUsage/updated", CHILD, tokenUsage={"last": {"inputTokens": 9}}),
    note("turn/completed", CHILD, turn={"status": "completed"}),
    note("item/agentMessage/delta", delta="Done."),
    END,
]


async def test_a_spawned_agent_is_a_run_with_its_steps_and_report(monkeypatch):
    events = await stream(monkeypatch, TURN)

    [call] = of(events, "tool.call")
    assert (call["id"], call["name"], call["input"]["description"]) == ("spawn1", "Agent", "Count to 3")
    [start] = of(events, "run.start")
    assert (start["id"], start["run"], start["label"]) == ("spawn1", 1, "Count to 3")
    [step] = of(events, "run.step")
    assert (step["step"], step["name"], step["summary"]) == ("cmd1", "shell", "echo 1 2 3")
    [result] = of(events, "run.step.result")
    assert (result["output"], result["is_error"]) == ("1 2 3\n", False)
    [end] = of(events, "run.end")
    assert (end["status"], end["report"]) == ("ok", "I counted: 1 2 3.")


async def test_another_thread_never_reaches_the_answer_or_ends_the_turn(monkeypatch):
    events = await stream(monkeypatch, TURN)

    assert [e["text"] for e in of(events, "text.delta")] == ["Done."]
    assert not of(events, "block") and not of(events, "usage")
    assert events[-1]["type"] == "stop"


async def test_a_thread_that_no_spawn_call_names_is_left_out(monkeypatch):
    events = await stream(monkeypatch, [
        note("item/agentMessage/delta", "someone-else", delta="not for this chat"),
        note("turn/completed", "someone-else", turn={"status": "completed"}),
        note("item/agentMessage/delta", delta="Hello."), END])

    assert [e["text"] for e in of(events, "text.delta")] == ["Hello."]


async def test_a_wait_call_that_reports_the_agents_state_ends_the_run(monkeypatch):
    events = await stream(monkeypatch, [
        note("item/started", item=spawn("inProgress")),
        note("item/completed", item=spawn("completed", [CHILD])),
        note("item/completed", item=spawn("completed", [CHILD], {CHILD: {"status": "errored", "message": "It broke."}},
                                          tool="wait", item_id="wait1")),
        END])

    [end] = of(events, "run.end")
    assert (end["id"], end["status"], end["report"]) == ("spawn1", "error", "It broke.")


async def test_a_run_still_open_when_the_turn_ends_is_an_error(monkeypatch):
    events = await stream(monkeypatch, [
        note("item/started", item=spawn("inProgress")),
        note("item/completed", item=spawn("completed", [CHILD])), END])

    [end] = of(events, "run.end")
    assert end["status"] == "error" and "turn ended" in end["report"].lower()
