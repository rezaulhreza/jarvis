import asyncio

import pytest
from fastapi.testclient import TestClient

from jarvis.server.app import create_app
from jarvis.tui.app import JarvisApp, Picker

from .conftest import FakeProvider, call, run, say


def user_ids(services, session):
    return [m["id"] for m in services.store.messages(session["id"]) if m["role"] == "user"]


async def three_turns(agent, session):
    for text in ("first question", "second zebra question", "third question"):
        await run(agent, session, text)


async def test_rewind_in_the_middle_of_a_chat(harness, services):
    agent, _, session = harness([say("One."), say("Two."), say("Three.")])
    await three_turns(agent, session)
    second = user_ids(services, session)[1]
    result = agent.rewind(session["id"], second)
    assert result["text"] == "second zebra question" and result["removed"] == 4 and result["files"] is not None
    assert result["content"] == [{"type": "text", "text": "second zebra question"}]
    assert "4 messages" in result["message"]
    kept = services.store.messages(session["id"])
    assert [m["role"] for m in kept] == ["user", "assistant"]
    assert [m["role"] for m in agent.history(session["id"])] == ["user", "assistant"]
    assert services.store.search("zebra") == []
    listed = next(s for s in services.store.sessions() if s["id"] == session["id"])
    assert listed["message_count"] == 2
    assert services.store.usage_totals()[0]["turns"] == 3  # the tokens were spent, so they still count


async def test_rewind_keeps_the_removed_messages_in_the_database(harness, services):
    agent, _, session = harness([say("One."), say("Two.")])
    await run(agent, session, "first")
    await run(agent, session, "second")
    agent.rewind(session["id"], user_ids(services, session)[1])
    rows = services.store._db.execute("SELECT meta FROM messages WHERE session_id = ?", (session["id"],)).fetchall()
    assert len(rows) == 4 and sum('"rewound"' in row["meta"] for row in rows) == 2


async def test_rewind_puts_the_files_of_the_removed_turns_back(harness, services, tmp_path):
    target = tmp_path / "work" / "f.txt"
    target.write_text("original")
    agent, _, session = harness([
        call("r1", "read_file", {"path": "f.txt"}),  # a change needs a read first
        call("t1", "write_file", {"path": "f.txt", "content": "turn one"}), say("Done."),
        call("t2", "write_file", {"path": "f.txt", "content": "turn two"}), say("Done."),
        call("t3", "write_file", {"path": "new.txt", "content": "made"}), say("Done."),
    ])
    for text in ("one", "two", "three"):
        await run(agent, session, text)
    assert len(services.checkpoints.records(session["id"])) == 3
    assert agent.rewind_has_files(session["id"], user_ids(services, session)[1])
    result = agent.rewind(session["id"], user_ids(services, session)[1])
    assert target.read_text() == "turn one" and not (tmp_path / "work" / "new.txt").exists()
    assert result["files"]["restored"] == [str(target.resolve())]
    assert result["files"]["deleted"] == [str((tmp_path / "work" / "new.txt").resolve())]
    assert "does not cover" in result["files"]["message"] and "back as they were" in result["message"]
    assert len(services.checkpoints.records(session["id"])) == 1  # the first turn can still be undone
    agent.undo(session["id"])
    assert target.read_text() == "original"


async def test_rewind_without_files_leaves_them_and_drops_their_checkpoints(harness, services, tmp_path):
    agent, _, session = harness([say("Hi."), call("t1", "write_file", {"path": "g.txt", "content": "kept"}), say("Done.")])
    await run(agent, session, "hello")
    await run(agent, session, "write")
    result = agent.rewind(session["id"], user_ids(services, session)[1], restore_files=False)
    assert result["files"] is None and (tmp_path / "work" / "g.txt").read_text() == "kept"
    assert services.checkpoints.records(session["id"]) == []


async def test_rewind_drops_remote_provider_state_and_a_compaction_past_the_point(harness, services):
    agent, _, session = harness([say("One."), say("Two."), say("Three.")])
    await three_turns(agent, session)
    ids = user_ids(services, session)
    state = services.store.session(session["id"])["state"]
    services.store.update_session(session["id"], state={**state, "provider:claude": {"session_id": "abc", "seen": 4},
                                                        "provider:chatgpt": {"thread_id": "t", "seen": 4},
                                                        "compact": {"upto": ids[2] - 1, "summary": "Earlier work."},
                                                        "goal": "keep me"})
    agent.rewind(session["id"], ids[1])
    state = services.store.session(session["id"])["state"]
    assert not any(key.startswith("provider:") for key in state)
    assert "compact" not in state and "context" not in state and state["goal"] == "keep me"
    assert agent.history(session["id"])[0]["content"][0]["text"] == "first question"


async def test_a_compaction_before_the_point_is_kept(harness, services):
    agent, _, session = harness([say("One."), say("Two."), say("Three.")])
    await three_turns(agent, session)
    ids = user_ids(services, session)
    state = services.store.session(session["id"])["state"]
    services.store.update_session(session["id"], state={**state, "compact": {"upto": ids[1] - 1, "summary": "Earlier."}})
    agent.rewind(session["id"], ids[2])
    history = agent.history(session["id"])
    assert "Earlier." in history[0]["content"][0]["text"] and history[1]["content"][0]["text"] == "second zebra question"


async def test_rewind_is_refused_during_a_turn_and_for_messages_that_are_not_the_users(harness, services):
    gate = asyncio.Event()

    async def hold(_request):
        await gate.wait()

    agent, _, session = harness([say("One."), [hold, *say("Two.")]])
    await run(agent, session, "first")
    first = user_ids(services, session)[0]
    answer = next(m["id"] for m in services.store.messages(session["id"]) if m["role"] == "assistant")
    with pytest.raises(LookupError):
        agent.rewind(session["id"], answer)
    with pytest.raises(LookupError):
        agent.rewind(session["id"], 999_999)
    turn = agent.start_turn(session["id"], [{"type": "text", "text": "second"}])
    await asyncio.sleep(0.05)
    with pytest.raises(RuntimeError):
        agent.rewind(session["id"], first)
    gate.set()
    await turn.wait()


async def test_a_goal_message_is_not_a_rewind_point(harness, services):
    agent, _, session = harness([say("Did it."), say("NOT MET\nNo tests."), say("Tests."), say("MET\nDone.")])
    services.store.update_session(session["id"], state={"goal": "tests"})
    await run(agent, session, "do it")
    goal = next(m["id"] for m in services.store.messages(session["id"]) if m["meta"].get("origin") == "goal")
    with pytest.raises(LookupError):
        agent.rewind(session["id"], goal)


def test_rewind_route(services, tmp_path):
    work = tmp_path / "work"
    work.mkdir()
    services.settings.set_provider("fake", base_url="http://fake")
    services.settings.set_chat(provider="fake", model="fake-model")
    with TestClient(create_app(services, cwd=str(work))) as client:
        services.registry._cache["fake"] = (services.settings.provider("fake"), FakeProvider([say("One."), say("Two.")]))
        with client.websocket_connect("/ws") as socket:
            socket.send_json({"type": "send", "content": [{"type": "text", "text": "first"}]})
            session_id = socket.receive_json()["session"]["id"]
            while socket.receive_json()["type"] != "turn.end":
                pass
            socket.send_json({"type": "send", "session_id": session_id, "content": [{"type": "text", "text": "second"}]})
            while socket.receive_json()["type"] != "turn.end":
                pass
        ids = [m["id"] for m in services.store.messages(session_id) if m["role"] == "user"]
        assert client.post("/api/sessions/nope/rewind", json={"message_id": ids[1]}).status_code == 404
        assert client.post(f"/api/sessions/{session_id}/rewind", json={"message_id": 999_999}).status_code == 404
        assert client.post(f"/api/sessions/{session_id}/rewind", json={"message_id": "x"}).status_code == 400
        assert client.post(f"/api/sessions/{session_id}/rewind",
                           json={"message_id": ids[1], "restore_files": "yes"}).status_code == 400
        result = client.post(f"/api/sessions/{session_id}/rewind", json={"message_id": ids[1]}).json()
        assert set(result) == {"text", "content", "removed", "files", "message"}
        assert result["text"] == "second" and result["removed"] == 2
        assert len(client.get(f"/api/sessions/{session_id}").json()["messages"]) == 2


def tui_app(services, tmp_path, steps):
    (tmp_path / "work").mkdir(exist_ok=True)
    services.settings.set_provider("fake", base_url="http://fake")
    services.registry._cache["fake"] = (services.settings.provider("fake"), FakeProvider(steps))
    services.settings.set_chat(provider="fake", model="fake-model")
    return JarvisApp(services, cwd=str(tmp_path / "work"))


async def settle(pilot):
    for _ in range(50):
        await pilot.pause(0.02)
        if pilot.app.turn is None:
            return


async def send(pilot, text):
    pilot.app.composer.load_text(text)
    await pilot.press("enter")
    await settle(pilot)


async def test_rewind_picker_in_the_terminal_puts_the_text_back(services, tmp_path):
    app = tui_app(services, tmp_path, [say("One."), say("Two.")])
    async with app.run_test(size=(100, 30)) as pilot:
        await send(pilot, "first")
        await send(pilot, "second thing")
        await send(pilot, "/rewind")
        await pilot.pause(0.1)
        assert isinstance(app.screen, Picker) and [row[0] for row in app.screen.rows] == ["second thing", "first"]
        await pilot.press("enter")
        await pilot.pause(0.2)
        assert app.composer.text == "second thing"
        assert [m["role"] for m in services.store.messages(app.session_id)] == ["user", "assistant"]


async def test_escape_twice_on_an_empty_box_opens_the_rewind_picker(services, tmp_path):
    app = tui_app(services, tmp_path, [say("One.")])
    async with app.run_test(size=(100, 30)) as pilot:
        await send(pilot, "first")
        await pilot.press("escape", "escape")
        await pilot.pause(0.1)
        assert isinstance(app.screen, Picker)


async def test_terminal_rewind_asks_about_files_when_a_turn_changed_them(services, tmp_path):
    app = tui_app(services, tmp_path, [call("t1", "write_file", {"path": "h.txt", "content": "x"}), say("Done.")])
    async with app.run_test(size=(100, 30)) as pilot:
        await send(pilot, "write it")
        await send(pilot, "/rewind")
        await pilot.pause(0.1)
        await pilot.press("enter")
        await pilot.pause(0.1)
        assert isinstance(app.screen, Picker) and app.screen.rows[0][1] is True
        await pilot.press("enter")
        await pilot.pause(0.2)
        assert not (tmp_path / "work" / "h.txt").exists() and app.composer.text == "write it"
