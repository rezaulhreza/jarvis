import asyncio

import pytest

from jarvis.runtime import checkpoints

from .conftest import call, run, say


async def test_undo_puts_back_an_edited_file(harness, services, tmp_path):
    target = tmp_path / "work" / "notes.txt"
    target.write_text("old line\n")
    agent, _, session = harness([call("t0", "read_file", {"path": "notes.txt"}),
                                 call("t1", "edit_file", {"path": "notes.txt", "old_string": "old", "new_string": "new"}),
                                 say("Edited.")])
    await run(agent, session, "change it")
    assert target.read_text() == "new line\n"
    result = agent.undo(session["id"])
    assert target.read_text() == "old line\n"
    assert result["restored"] == [str(target.resolve())] and result["deleted"] == [] and result["skipped"] == []
    assert "restored 1 file" in result["message"] and "commands" in result["message"]
    assert services.checkpoints.records(session["id"]) == []


async def test_undo_deletes_a_file_the_turn_created(harness, tmp_path):
    agent, _, session = harness([call("t1", "write_file", {"path": "new/made.txt", "content": "hello"}), say("Made.")])
    await run(agent, session, "make it")
    made = tmp_path / "work" / "new" / "made.txt"
    assert made.exists()
    result = agent.undo(session["id"])
    assert not made.exists() and result["deleted"] == [str(made.resolve())] and result["restored"] == []


async def test_two_undos_go_back_two_turns_and_a_third_has_nothing_left(harness, tmp_path):
    target = tmp_path / "work" / "a.txt"
    target.write_text("one")
    agent, _, session = harness([
        call("t0", "read_file", {"path": "a.txt"}), call("t1", "write_file", {"path": "a.txt", "content": "two"}), say("Done."),
        call("t2", "write_file", {"path": "a.txt", "content": "three"}),
        call("t3", "write_file", {"path": "a.txt", "content": "four"}), say("Done."),
    ])
    await run(agent, session, "first")
    await run(agent, session, "second")
    assert target.read_text() == "four"
    agent.undo(session["id"])
    assert target.read_text() == "two"  # the state before the second turn, not before its last call
    agent.undo(session["id"])
    assert target.read_text() == "one"
    result = agent.undo(session["id"])
    assert result["restored"] == [] and result["message"].startswith("There is no file change to undo")


async def test_undo_is_refused_while_a_turn_runs(harness):
    gate = asyncio.Event()

    async def hang(_request):
        await gate.wait()

    agent, _, session = harness([[hang], say("Done.")])
    turn = agent.start_turn(session["id"], [{"type": "text", "text": "hi"}])
    await asyncio.sleep(0.05)
    with pytest.raises(RuntimeError):
        agent.undo(session["id"])
    gate.set()
    await turn.wait()
    assert agent.undo(session["id"])["restored"] == []


async def test_a_file_changed_again_after_jarvis_wrote_it_is_restored_and_named(harness, tmp_path):
    target = tmp_path / "work" / "b.txt"
    target.write_text("before")
    agent, _, session = harness([call("t0", "read_file", {"path": "b.txt"}),
                                 call("t1", "write_file", {"path": "b.txt", "content": "jarvis"}), say("Done.")])
    await run(agent, session, "write")
    target.write_text("the user changed it")
    result = agent.undo(session["id"])
    assert target.read_text() == "before" and "b.txt" in result["message"] and "changed again" in result["message"]


async def test_a_failed_edit_leaves_no_checkpoint(harness, services, tmp_path):
    (tmp_path / "work" / "c.txt").write_text("text")
    agent, _, session = harness([call("t0", "read_file", {"path": "c.txt"}),
                                 call("t1", "edit_file", {"path": "c.txt", "old_string": "missing", "new_string": "x"}),
                                 say("It failed.")])
    await run(agent, session, "edit")
    assert services.checkpoints.records(session["id"]) == []


async def test_large_files_are_skipped_and_said_so(harness, tmp_path, monkeypatch):
    monkeypatch.setattr(checkpoints, "MAX_BYTES", 10)
    target = tmp_path / "work" / "big.txt"
    target.write_text("x" * 50)
    agent, _, session = harness([call("t0", "read_file", {"path": "big.txt"}),
                                 call("t1", "write_file", {"path": "big.txt", "content": "small"}), say("Done.")])
    await run(agent, session, "write")
    result = agent.undo(session["id"])
    assert target.read_text() == "small"
    assert result["skipped"][0]["path"] == str(target.resolve()) and "too large" in result["skipped"][0]["reason"]


async def test_a_chat_keeps_at_most_50_checkpoints(harness, services):
    steps = []
    for number in range(checkpoints.KEEP + 3):
        steps += [call(f"t{number}", "write_file", {"path": "n.txt", "content": str(number)}), say("Done.")]
    agent, _, session = harness(steps)
    for number in range(checkpoints.KEEP + 3):
        await run(agent, session, f"write {number}")
    assert len(services.checkpoints.records(session["id"])) == checkpoints.KEEP


async def test_deleting_a_chat_removes_its_checkpoints(harness, services):
    agent, _, session = harness([call("t1", "write_file", {"path": "d.txt", "content": "x"}), say("Done.")])
    await run(agent, session, "write")
    assert services.checkpoints.records(session["id"])
    agent.forget(session["id"])
    assert not services.checkpoints.folder(session["id"]).exists()


async def test_the_turn_with_a_checkpoint_is_marked_until_it_is_undone(harness, services):
    agent, _, session = harness([call("t1", "write_file", {"path": "m.txt", "content": "x"}), say("Done."), say("Hi.")])
    events = await run(agent, session, "write")
    assert events[-1]["checkpoint"] is True
    events = await run(agent, session, "hello")
    assert events[-1]["checkpoint"] is False
    flagged = [m["meta"].get("checkpoint") for m in services.store.messages(session["id"]) if m["role"] == "assistant"]
    assert flagged == [True, None]
    agent.undo(session["id"])
    assert not any(m["meta"].get("checkpoint") for m in services.store.messages(session["id"]))


async def test_a_checkpoint_dropped_by_the_limit_loses_its_mark(harness, services, monkeypatch):
    monkeypatch.setattr(checkpoints, "KEEP", 2)
    steps = []
    for number in range(3):
        steps += [call(f"t{number}", "write_file", {"path": "k.txt", "content": str(number)}), say("Done.")]
    agent, _, session = harness(steps)
    for number in range(3):
        await run(agent, session, f"write {number}")
    flagged = [bool(m["meta"].get("checkpoint")) for m in services.store.messages(session["id"]) if m["role"] == "assistant"]
    assert flagged == [False, True, True]
