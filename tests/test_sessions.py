"""Sessions that a chat starts (start_session) and the run view of sub-agents (delegate)."""

import asyncio

import pytest

from jarvis.llm import types as ev

from .conftest import FakeProvider, call, run, say


class RoutedProvider(FakeProvider):
    """Answers by who asks: a started session, or the chat, step by step. Turns run at the same time,
    so a fixed list of steps would depend on the order the event loop picks."""

    def __init__(self, child_steps, parent_steps):
        super().__init__([])
        self.child_steps, self.parent_steps = list(child_steps), list(parent_steps)

    async def stream(self, request):
        self.requests.append(request)
        first = request.messages[0]["content"][0].get("text", "")
        step = (self.child_steps if first.startswith("CHILD") else self.parent_steps).pop(0)
        for item in step:
            if callable(item):
                item = await item(request)
                if item is None:
                    continue
            yield item


def install(harness, services, provider):
    agent, _, session = harness([])
    services.registry._cache["fake"] = (services.settings.provider("fake"), provider)
    return agent, session


@pytest.fixture(autouse=True)
def quick_reports(monkeypatch):
    monkeypatch.setattr("jarvis.runtime.agent.REPORT_GATHER", 0.01)


async def settle(agent):
    """Wait until no turn runs and no report waits, in any chat."""
    for _ in range(400):
        running = [turn for turn in agent.turns.values() if not turn.done]
        if not running and not agent.gathering:
            return
        if running:
            await asyncio.gather(*(turn.wait() for turn in running))
        else:
            await asyncio.sleep(0.01)
    raise AssertionError("turns kept starting")


async def test_a_started_session_runs_on_its_own_and_reports_back(harness, services):
    provider = RoutedProvider(
        child_steps=[say("The answer is 42.")],
        parent_steps=[call("s1", "start_session", {"title": "Find the answer", "prompt": "CHILD: find the answer"}),
                      say("I started a session."), say("The session says 42.")])
    agent, session = install(harness, services, provider)
    events = await run(agent, session, "start a session")
    started = next(e for e in events if e["type"] == "tool.result" and e["id"] == "s1")
    assert not started["is_error"]
    child_id = started["meta"]["session_id"]
    await settle(agent)

    child = services.store.session(child_id)
    parent = services.store.session(session["id"])
    assert child["title"] == "Find the answer" and child["cwd"] == session["cwd"]
    assert child["state"]["parent"] == session["id"] and child["state"]["run"] == "done"
    assert parent["state"]["children"] == [child_id]
    assert agent.run_state(child) == "done" and agent.run_state(parent) is None

    # The report came back as a message from Jarvis (in the running turn or a new one), and the chat answered it.
    messages = services.store.messages(session["id"])
    report = next(m for m in messages if m["meta"].get("origin") == "session")
    assert "The answer is 42." in report["content"][0]["text"] and "<session_report" in report["content"][0]["text"]
    assert messages[-1]["role"] == "assistant" and messages[-1]["id"] > report["id"]


async def test_a_started_session_cannot_start_more(harness, services):
    provider = RoutedProvider(child_steps=[say("done")],
                              parent_steps=[call("s1", "start_session", {"title": "t", "prompt": "CHILD: work"}),
                                            say("ok"), say("noted")])
    agent, session = install(harness, services, provider)
    await run(agent, session, "go")
    await settle(agent)
    child_request = next(r for r in provider.requests if r.messages[0]["content"][0]["text"].startswith("CHILD"))
    parent_request = provider.requests[0]
    assert "start_session" not in [tool.name for tool in child_request.tools]
    assert "start_session" in [tool.name for tool in parent_request.tools]


async def test_the_report_steers_a_chat_that_is_still_working(harness, services):
    gate = asyncio.Event()

    async def wait_for_child(request):
        await gate.wait()  # the chat is still busy when the session ends
        return None

    async def child_done(request):
        gate.set()
        return None

    provider = RoutedProvider(
        child_steps=[say("Child result.") + [child_done]],
        parent_steps=[call("s1", "start_session", {"title": "t", "prompt": "CHILD: work"}),
                      [wait_for_child, *call("b1", "list_dir", {"path": "."})],
                      say("Read the report."), say("unused")])
    agent, session = install(harness, services, provider)
    task = asyncio.ensure_future(run(agent, session, "go"))
    await asyncio.wait_for(task, 10)
    await settle(agent)
    events = task.result()
    steer = [e for e in events if e["type"] == "turn.steer"]
    assert steer and steer[0]["origin"] == "session" and "Child result." in steer[0]["content"][0]["text"]
    assert len(provider.parent_steps) == 1  # the report went into the running turn: no extra turn


async def test_a_stopped_session_says_so_and_does_not_restart_the_chat(harness, services):
    started = asyncio.Event()

    async def hang(request):
        started.set()
        await asyncio.sleep(30)

    provider = RoutedProvider(child_steps=[[hang]],
                              parent_steps=[call("s1", "start_session", {"title": "t", "prompt": "CHILD: slow"}),
                                            say("started"), say("It was stopped.")])
    agent, session = install(harness, services, provider)
    events = await run(agent, session, "go")
    child_id = next(e for e in events if e["type"] == "tool.result")["meta"]["session_id"]
    await asyncio.wait_for(started.wait(), 5)
    assert agent.run_state(services.store.session(child_id)) == "running"
    agent.active(child_id).cancel()
    await settle(agent)
    assert services.store.session(child_id)["state"]["run"] == "stopped"
    report = [m for m in services.store.messages(session["id"]) if m["meta"].get("origin") == "session"]
    assert report and "was stopped by the user" in report[0]["content"][0]["text"]


async def test_a_session_that_waits_for_approval_shows_waiting(harness, services):
    services.settings.set_chat(permission_mode="auto")
    asked = asyncio.Event()

    provider = RoutedProvider(child_steps=[call("x1", "bash", {"command": "touch made.txt"}), say("made it")],
                              parent_steps=[call("s1", "start_session", {"title": "t", "prompt": "CHILD: make"}),
                                            say("started"), say("ok")])
    agent, session = install(harness, services, provider)
    seen = []
    agent.on_session_change = lambda row: seen.append(agent.run_state(row)) or (
        asked.set() if agent.run_state(row) == "waiting" else None)
    events = await run(agent, session, "go")
    child_id = next(e for e in events if e["type"] == "tool.result")["meta"]["session_id"]
    await asyncio.wait_for(asked.wait(), 5)
    turn = agent.active(child_id)
    request = next(e for e in turn.buffer if e["type"] == "approval.request")
    turn.approve(request["id"], "deny")
    await settle(agent)
    assert "waiting" in seen and seen[-1] in ("done", None)


async def test_too_many_running_sessions_are_refused(harness, services, monkeypatch):
    monkeypatch.setattr("jarvis.runtime.agent.MAX_CHILDREN", 1)

    async def hang(request):
        await asyncio.sleep(30)

    provider = RoutedProvider(child_steps=[[hang]],
                              parent_steps=[call("s1", "start_session", {"title": "a", "prompt": "CHILD: a"}),
                                            call("s2", "start_session", {"title": "b", "prompt": "CHILD: b"}),
                                            say("done")])
    agent, session = install(harness, services, provider)
    events = await run(agent, session, "go")
    second = next(e for e in events if e["type"] == "tool.result" and e["id"] == "s2")
    assert second["is_error"] and "already has 1 sessions running" in second["output"]
    for turn in list(agent.turns.values()):
        turn.cancel()
    await settle(agent)


async def test_delegate_emits_a_run_view_and_saves_it(harness, services, tmp_path):
    (tmp_path / "work" / "a.txt").write_text("needle\n")
    steps = [[ev.tool_start("d", "delegate"), ev.tool_call("d", "delegate", {"tasks": ["Find needle\nmore detail"]}),
              ev.stop("tool_use")],
             call("g1", "grep", {"pattern": "needle"}), say("needle is in a.txt"), say("Found it.")]
    agent, provider, session = harness(steps)
    events = await run(agent, session, "find it")
    runs = [e for e in events if e["type"].startswith("run.")]
    assert [e["type"] for e in runs] == ["run.start", "run.step", "run.step.result", "run.end"]
    assert runs[0] == {"type": "run.start", "session_id": session["id"], "id": "d", "run": 1, "label": "Find needle"}
    assert runs[1]["name"] == "grep" and runs[1]["summary"] == "needle"
    assert "a.txt" in runs[2]["output"] and not runs[2]["is_error"]
    assert runs[3]["status"] == "ok" and runs[3]["report"] == "needle is in a.txt"

    stored = services.store.messages(session["id"])[-1]["content"]
    result = next(b for b in stored if b["type"] == "tool_result" and b["tool_use_id"] == "d")
    [record] = result["meta"]["runs"]
    assert record["label"] == "Find needle" and record["status"] == "ok"
    assert record["steps"][0]["name"] == "grep" and record["steps"][0]["status"] == "ok"


async def test_talking_to_a_finished_session_does_not_report_again(harness, services):
    provider = RoutedProvider(child_steps=[say("first"), say("second")],
                              parent_steps=[call("s1", "start_session", {"title": "t", "prompt": "CHILD: work"}),
                                            say("ok"), say("noted"), say("unused")])
    agent, session = install(harness, services, provider)
    events = await run(agent, session, "go")
    child_id = next(e for e in events if e["type"] == "tool.result")["meta"]["session_id"]
    await settle(agent)
    states = []
    agent.on_session_change = lambda row: states.append(agent.run_state(row))
    await run(agent, services.store.session(child_id), "more?")
    await settle(agent)
    assert states[0] == "running" and states[-1] == "done"
    reports = [m for m in services.store.messages(session["id"]) if m["meta"].get("origin") == "session"]
    assert len(reports) == 1


async def test_a_finished_session_puts_a_report_event_into_its_chat(harness, services):
    provider = RoutedProvider(child_steps=[say("All 12 tests pass.")],
                              parent_steps=[call("s1", "start_session", {"title": "Run the tests", "prompt": "CHILD: test"}),
                                            say("started"), say("good")])
    agent, session = install(harness, services, provider)
    events = await run(agent, session, "go")
    child_id = next(e for e in events if e["type"] == "tool.result")["meta"]["session_id"]
    await settle(agent)
    parent_turn = agent.turns[session["id"]]
    seen = {id(event) for event in events}
    events = [*events, *(e for e in parent_turn.buffer if id(e) not in seen)]  # the running turn took it, or a new one
    [report] = [e for e in events if e["type"] == "child_report"]
    assert report["session_id"] == session["id"] and report["child_id"] == child_id
    assert report["title"] == "Run the tests" and report["status"] == "done" and report["report"] == "All 12 tests pass."
    stored = next(m for m in services.store.messages(session["id"]) if m["meta"].get("origin") == "session")
    assert stored["meta"]["reports"] == [{"child_id": child_id, "title": "Run the tests", "status": "done"}]


async def test_a_running_session_says_what_it_does(harness, services):
    from jarvis.runtime.agent import activity

    gate = asyncio.Event()

    async def hold(request):
        await gate.wait()

    provider = RoutedProvider(child_steps=[[*call("r1", "read_file", {"path": "jarvis/tui/app.py"})[:2], hold, ev.stop("tool_use")],
                                           say("read it")],
                              parent_steps=[call("s1", "start_session", {"title": "t", "prompt": "CHILD: read"}),
                                            say("started"), say("ok")])
    agent, session = install(harness, services, provider)
    rows = []
    agent.on_session_change = lambda row: rows.append(row)
    events = await run(agent, session, "go")
    child_id = next(e for e in events if e["type"] == "tool.result")["meta"]["session_id"]
    for _ in range(50):
        if agent.active(child_id) and agent.active(child_id).activity:
            break
        await asyncio.sleep(0)
    assert agent.active(child_id).activity == "Reading jarvis/tui/app.py"
    gate.set()
    await settle(agent)
    assert activity("bash", {"command": "grep -rn foo ."}) == "Running grep -rn foo ."
    assert activity("my_tool", {}) == "Using my_tool"


async def test_a_turn_says_when_it_started(harness):
    agent, provider, session = harness([say("hi")])
    events = await run(agent, session, "hello")
    assert isinstance(events[0]["started_at"], float) and events[0]["started_at"] > 0


async def test_reports_that_arrive_together_share_one_turn(harness, services, monkeypatch):
    monkeypatch.setattr("jarvis.runtime.agent.REPORT_GATHER", 0.2)
    gate = asyncio.Event()

    async def hold(request):
        await gate.wait()  # both sessions finish after the chat's turn ended

    provider = RoutedProvider(
        child_steps=[[hold, *say("A is fine.")], [hold, *say("B is fine.")]],
        parent_steps=[[*call("s1", "start_session", {"title": "A", "prompt": "CHILD: a"})[:2],
                       *call("s2", "start_session", {"title": "B", "prompt": "CHILD: b"})],
                      say("started both"), say("Both are fine."), say("unused")])
    agent, session = install(harness, services, provider)
    await run(agent, session, "go")
    assert not agent.active(session["id"])
    gate.set()
    await settle(agent)
    reports = [m for m in services.store.messages(session["id"]) if m["meta"].get("origin") == "session"]
    assert len(reports) == 1 and len(reports[0]["content"]) == 2
    assert {ref["title"] for ref in reports[0]["meta"]["reports"]} == {"A", "B"}
    assert len(provider.parent_steps) == 1  # one turn answered both


async def test_one_shot_mode_waits_for_started_sessions_and_prints_the_follow_up(harness, services, monkeypatch,
                                                                                    capsys, tmp_path):
    """jarvis -p used to close the store while a started session still ran, so its report was lost."""
    from jarvis import cli

    async def slowly(request):  # the session reports after the chat's first turn has ended
        await asyncio.sleep(0.3)

    provider = RoutedProvider(
        child_steps=[[slowly, *say("The answer is 42.")]],
        parent_steps=[call("s1", "start_session", {"title": "Find the answer", "prompt": "CHILD: find the answer"}),
                      say("I started a session."), say("The session says 42.")])
    install(harness, services, provider)
    monkeypatch.setattr(cli, "_services", lambda: services)
    monkeypatch.chdir(tmp_path)

    async def keep_open():  # the test reads the store afterwards
        return None

    monkeypatch.setattr(services, "aclose", keep_open)
    code = await cli._once("Start a session to find the answer.", None, None, None)

    captured = capsys.readouterr()
    out = captured.out
    assert code == 0
    assert "I started a session." in out and "The session says 42." in out
    parent = next(s for s in services.store.sessions() if s["title"].startswith("Start a session"))
    report = services.store.messages(parent["id"])[-2]
    assert report["role"] == "user" and "The answer is 42." in report["content"][0]["text"]


async def test_a_started_session_has_its_title_at_once(harness, services):
    """The tool's answer names the session, and the chat's card shows that name before the session's turn runs."""
    provider = RoutedProvider(child_steps=[say("Done.")], parent_steps=[say("Hi.")])
    agent, session = install(harness, services, provider)
    child = agent.start_child(session["id"], "Find the answer", "CHILD: find it")
    assert child["title"] == "Find the answer"
    await settle(agent)
