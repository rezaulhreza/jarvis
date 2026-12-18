"""A provider's own sub-agents (Claude Code's Agent tool) show as runs, like ``delegate`` does.

The message shapes are the ones the Claude Agent SDK sent in a recorded turn with two sub-agents.
"""

from __future__ import annotations

import pytest

from jarvis.llm import claude_code
from jarvis.llm import types as ev
from jarvis.llm.catalog import BY_ID
from jarvis.llm.types import Request

from .conftest import run

sdk = pytest.importorskip("claude_agent_sdk")

COUNT, FRUIT = "toolu_count", "toolu_fruit"


def assistant(*content, parent=None):
    return sdk.AssistantMessage(content=list(content), model="claude-test", parent_tool_use_id=parent)


def user(content, parent=None, record=None):
    return sdk.UserMessage(content=content, parent_tool_use_id=parent, tool_use_result=record)


def agent_call(tool_id, description, **extra):
    return sdk.ToolUseBlock(tool_id, "Agent", {"description": description, "prompt": f"Please: {description}", **extra})


def returned(tool_id, report, is_error=False):
    """The Agent tool's result: Claude Code puts its own notes around the sub-agent's report."""
    wrapped = [{"type": "text", "text": f"  [Subagent hand-back] a note from Claude Code\n  {report}"}]
    record = {"status": "completed", "content": [
        {"type": "text", "text": "<tools-used-before-summary>Bash</tools-used-before-summary>\n"},
        {"type": "text", "text": report}]}
    return user([sdk.ToolResultBlock(tool_id, wrapped, is_error)], record=record)


def notification(tool_id, status, summary):
    return sdk.TaskNotificationMessage(
        subtype="task_notification", data={}, task_id=f"task_{tool_id}", status=status, output_file="",
        summary=summary, uuid="u", session_id="s", tool_use_id=tool_id)


def done():
    return sdk.ResultMessage(subtype="success", duration_ms=1, duration_api_ms=1, is_error=False, num_turns=1,
                             session_id="s", stop_reason="end_turn")


PARALLEL = [
    assistant(sdk.TextBlock("Starting two sub-agents.")),
    assistant(agent_call(COUNT, "Count to 3")),
    assistant(agent_call(FRUIT, "Say apple")),
    user([sdk.TextBlock("Please: Count to 3")], parent=COUNT),
    user([sdk.TextBlock("Please: Say apple")], parent=FRUIT),
    assistant(sdk.ToolUseBlock("in1", "Bash", {"command": "echo 1 2 3", "description": "Print"}), parent=COUNT),
    assistant(sdk.ToolUseBlock("in2", "Read", {"file_path": "/w/fruit.txt"}), parent=FRUIT),
    user([sdk.ToolResultBlock("in2", "apple", None)], parent=FRUIT),
    assistant(sdk.TextBlock("inner words of the fruit agent"), parent=FRUIT),
    user([sdk.ToolResultBlock("in1", "1 2 3", False)], parent=COUNT),
    notification(FRUIT, "completed", "apple"),
    returned(FRUIT, "The word is apple."),
    notification(COUNT, "completed", "1 2 3"),
    returned(COUNT, "I counted: 1 2 3."),
    assistant(sdk.TextBlock("Both are done.")),
    done(),
]


def play(monkeypatch, messages):
    """Make the SDK client answer with ``messages``."""

    class Client:
        def __init__(self, options):
            pass

        async def connect(self):
            pass

        async def query(self, prompt):
            pass

        async def receive_messages(self):
            for message in messages:
                yield message

        async def interrupt(self):
            pass

        async def disconnect(self):
            pass

    monkeypatch.setattr(sdk, "ClaudeSDKClient", Client)


async def stream(monkeypatch, messages):
    play(monkeypatch, messages)
    provider = claude_code.ClaudeCodeProvider(BY_ID["claude"], {})
    request = Request(model="opus", messages=[{"role": "user", "content": [{"type": "text", "text": "go"}]}])
    return [event.to_dict() async for event in provider.stream(request)]


def of(events, kind, tool_id=None):
    return [e for e in events if e["type"] == kind and (tool_id is None or e["id"] == tool_id)]


async def test_each_agent_call_is_a_run_with_its_steps_and_report(monkeypatch):
    events = await stream(monkeypatch, PARALLEL)

    assert [(e["id"], e["run"], e["label"]) for e in of(events, "run.start")] == [
        (COUNT, 1, "Count to 3"), (FRUIT, 1, "Say apple")]
    [step] = of(events, "run.step", COUNT)
    assert (step["step"], step["name"], step["summary"]) == ("in1", "Bash", "echo 1 2 3")
    [step] = of(events, "run.step", FRUIT)
    assert (step["name"], step["summary"]) == ("Read", "/w/fruit.txt")
    [result] = of(events, "run.step.result", COUNT)
    assert (result["step"], result["output"], result["is_error"]) == ("in1", "1 2 3", False)
    [end] = of(events, "run.end", COUNT)
    assert (end["status"], end["report"]) == ("ok", "I counted: 1 2 3.")


async def test_inner_messages_stay_out_of_the_answer(monkeypatch):
    events = await stream(monkeypatch, PARALLEL)

    texts = [e["block"]["text"] for e in of(events, "block") if e["block"]["type"] == "text"]
    assert texts == ["Starting two sub-agents.", "Both are done."]
    assert [e["id"] for e in of(events, "tool.call")] == [COUNT, FRUIT]
    assert [e["id"] for e in of(events, "tool.result")] == [FRUIT, COUNT]


async def test_a_run_starts_after_its_tool_call_and_ends_before_its_result(monkeypatch):
    events = await stream(monkeypatch, PARALLEL)

    order = [e["type"] for e in events if e.get("id") == COUNT]
    assert order == ["tool.start", "tool.call", "run.start", "run.step", "run.step.result", "run.end", "tool.result"]


async def test_the_agent_tools_output_is_the_report_without_claude_codes_notes(monkeypatch):
    events = await stream(monkeypatch, PARALLEL)

    [result] = of(events, "tool.result", COUNT)
    assert result["output"] == "I counted: 1 2 3."


async def test_a_failed_agent_call_ends_its_run_as_an_error(monkeypatch):
    events = await stream(monkeypatch, [
        assistant(agent_call(COUNT, "Count to 3")),
        user([sdk.ToolResultBlock(COUNT, "The user declined this tool call.", True)]), done()])

    [end] = of(events, "run.end")
    assert (end["status"], end["report"]) == ("error", "The user declined this tool call.")


async def test_a_background_agent_ends_when_its_notification_arrives(monkeypatch):
    launched = user([sdk.ToolResultBlock(COUNT, "Async agent launched.", None)],
                    record={"status": "async_launched", "isAsync": True})
    events = await stream(monkeypatch, [
        assistant(agent_call(COUNT, "Count to 3", run_in_background=True)),
        launched,
        assistant(sdk.ToolUseBlock("in1", "Bash", {"command": "echo 1"}), parent=COUNT),
        user([sdk.ToolResultBlock("in1", "1", False)], parent=COUNT),
        notification(COUNT, "completed", "I counted to 1."),
        done()])

    kinds = [e["type"] for e in events if e.get("id") == COUNT]
    assert kinds.index("tool.result") < kinds.index("run.step") < kinds.index("run.end")
    [end] = of(events, "run.end")
    assert (end["status"], end["report"]) == ("ok", "I counted to 1.")


async def test_the_turn_waits_for_a_background_agent_that_outlives_the_first_result(monkeypatch):
    """Claude Code ends the turn, keeps the sub-agent running, then answers again when it reports."""
    launched = user([sdk.ToolResultBlock(COUNT, "Async agent launched.", None)], record={"status": "async_launched"})
    events = await stream(monkeypatch, [
        assistant(agent_call(COUNT, "Count to 3", run_in_background=True)),
        launched,
        assistant(sdk.TextBlock("It is running.")),
        done(),
        assistant(sdk.ToolUseBlock("in1", "Bash", {"command": "echo 1"}), parent=COUNT),
        user([sdk.ToolResultBlock("in1", "1", False)], parent=COUNT),
        notification(COUNT, "completed", "I counted to 1."),
        assistant(sdk.TextBlock("The count is done.")),
        done(),
        assistant(sdk.TextBlock("never read")),
    ])

    [end] = of(events, "run.end")
    assert (end["status"], end["report"]) == ("ok", "I counted to 1.")
    texts = [e["block"]["text"] for e in of(events, "block") if e["block"]["type"] == "text"]
    assert texts == ["It is running.", "The count is done."]
    assert [e["type"] for e in events].count("stop") == 1 and events[-1]["type"] == "stop"


async def test_a_background_agent_that_never_reports_ends_as_an_error(monkeypatch):
    launched = user([sdk.ToolResultBlock(COUNT, "Async agent launched.", None)], record={"status": "async_launched"})
    events = await stream(monkeypatch, [assistant(agent_call(COUNT, "Count to 3")), launched, done()])

    [end] = of(events, "run.end")
    assert end["status"] == "error" and "turn ended" in end["report"].lower()
    assert events[-1]["type"] == "stop"


async def test_the_calls_of_a_nested_sub_agent_are_steps_of_the_outer_run(monkeypatch):
    events = await stream(monkeypatch, [
        assistant(agent_call(COUNT, "Count to 3")),
        assistant(agent_call("inner", "Count deeper"), parent=COUNT),
        assistant(sdk.ToolUseBlock("deep", "Bash", {"command": "echo 3"}), parent="inner"),
        user([sdk.ToolResultBlock("deep", "3", False)], parent="inner"),
        user([sdk.ToolResultBlock("inner", "3", False)], parent=COUNT),
        returned(COUNT, "3"), done()])

    assert [(e["id"], e["step"], e["name"]) for e in of(events, "run.step")] == [
        (COUNT, "inner", "Agent"), (COUNT, "deep", "Bash")]
    assert [e["step"] for e in of(events, "run.step.result")] == ["deep", "inner"]
    assert len(of(events, "run.start")) == 1


# --- the agent keeps the runs --------------------------------------------------------


def provider_agent_turn(*between, result=True):
    """A scripted turn of a provider that runs its own tools, with one sub-agent."""
    events = [ev.tool_start("a", "Agent", "provider"),
              ev.tool_call("a", "Agent", {"description": "Count to 3"}, origin="provider"),
              ev.run_start("a", 1, "Count to 3"),
              ev.run_step("a", 1, "in1", "Bash", "echo 1 2 3"),
              *between]
    if result:
        events.append(ev.tool_result("a", "I counted.", origin="provider"))
    return [*events, ev.stop("end")]


def saved_runs(services, session):
    stored = services.store.messages(session["id"])[-1]["content"]
    result = next(b for b in stored if b["type"] == "tool_result" and b["tool_use_id"] == "a")
    return result["meta"]["runs"]


async def test_a_providers_runs_are_saved_with_the_message(harness, services):
    agent, _, session = harness([provider_agent_turn(
        ev.run_step_result("a", 1, "in1", "x" * 5000, False), ev.run_end("a", 1, "ok", "I counted."))],
        runs_tools=True)
    events = await run(agent, session, "go")

    assert [e["type"] for e in events if e["type"].startswith("run.")] == [
        "run.start", "run.step", "run.step.result", "run.end"]
    [record] = saved_runs(services, session)
    assert (record["run"], record["label"], record["status"], record["report"]) == (1, "Count to 3", "ok", "I counted.")
    [step] = record["steps"]
    assert (step["id"], step["name"], step["summary"], step["status"]) == ("in1", "Bash", "echo 1 2 3", "ok")
    assert len(step["output"]) < 2200  # long output is cut, as a delegate run's is
    shown = next(e for e in events if e["type"] == "tool.result")
    assert shown["meta"]["runs"][0]["label"] == "Count to 3"


async def test_a_run_that_ends_after_its_tool_result_is_saved_as_ended(harness, services):
    turn = provider_agent_turn()
    turn[-1:-1] = [ev.run_step_result("a", 1, "in1", "1 2 3", False), ev.run_end("a", 1, "ok", "late report")]
    agent, _, session = harness([turn], runs_tools=True)
    events = await run(agent, session, "go")

    [record] = saved_runs(services, session)
    assert record["status"] == "ok" and record["report"] == "late report"
    # The tool.result event is a snapshot: a replay must not hold the steps that came after it.
    assert next(e for e in events if e["type"] == "tool.result")["meta"]["runs"][0]["status"] == "running"


async def test_a_run_that_never_ends_is_saved_as_failed(harness, services):
    agent, _, session = harness([provider_agent_turn(result=False)], runs_tools=True)
    await run(agent, session, "go")

    [record] = saved_runs(services, session)
    assert record["status"] == "error" and record["steps"][0]["status"] == "error"


async def test_an_approved_call_inside_a_run_does_not_leave_its_card_running(harness, services):
    from jarvis.llm.types import Approval

    async def ask(request):
        await request.approve(Approval("in1", "Bash", {"command": "rm x"}, "exec"))
        return ev.run_step_result("a", 1, "in1", "removed", False)

    agent, _, session = harness([provider_agent_turn(ask, ev.run_end("a", 1, "ok", "done"))], runs_tools=True)
    events = await run(agent, session, "go", approve="once")

    card = next(e for e in events if e["type"] == "tool.result" and e["id"] == "in1")
    assert card["output"] == "removed" and not card["is_error"]


# --- the terminal UI -------------------------------------------------------------------


async def test_the_terminal_shows_a_short_line_for_each_run_live_and_when_reopened(services, tmp_path):
    from jarvis.tui.app import ToolCard

    from .test_tui import app_with, settle, type_and_send

    turn = [ev.tool_start("a", "Agent", "provider"),
            ev.tool_call("a", "Agent", {"description": "Count to 3"}, origin="provider"),
            ev.run_start("a", 1, "Count to 3"), ev.run_step("a", 1, "in1", "Bash", "echo 1 2 3"),
            ev.run_step_result("a", 1, "in1", "1 2 3", False), ev.run_end("a", 1, "ok", "I counted."),
            ev.tool_result("a", "I counted.", origin="provider"), ev.stop("end")]
    app = app_with(services, tmp_path, [turn])
    services.registry.get("fake").runs_tools = True
    async with app.run_test(size=(100, 30)) as pilot:
        await type_and_send(pilot, "go")
        await settle(pilot)
        card = app.query_one(ToolCard)
        assert [line.plain.strip() for line in card.run_lines()] == ["✓ Count to 3 · 1 step"]

        reopened = ToolCard("a", "Agent", "provider")
        reopened.meta = card.meta
        assert [line.plain.strip() for line in reopened.run_lines()] == ["✓ Count to 3 · 1 step"]
