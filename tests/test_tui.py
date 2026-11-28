from jarvis.llm import types as ev
from jarvis.tui.app import ErrorCard, JarvisApp, Note, ToolCard, UserMessage, partial_summary, summarise

from .conftest import FakeProvider, call, say


def app_with(services, tmp_path, steps):
    work = tmp_path / "work"
    work.mkdir(exist_ok=True)
    provider = FakeProvider(steps)
    services.settings.set_provider("fake", base_url="http://fake")
    services.registry._cache["fake"] = (services.settings.provider("fake"), provider)
    services.settings.set_chat(provider="fake", model="fake-model")
    return JarvisApp(services, cwd=str(work))


async def type_and_send(pilot, text):
    pilot.app.composer.load_text(text)
    await pilot.press("enter")
    await pilot.pause()


async def settle(pilot):
    for _ in range(50):
        await pilot.pause(0.02)
        if pilot.app.turn is None:
            return


async def test_answer_streams_into_the_transcript(services, tmp_path):
    app = app_with(services, tmp_path, [say("**Hello** from Jarvis.")])
    async with app.run_test(size=(100, 30)) as pilot:
        await type_and_send(pilot, "hi")
        await settle(pilot)
        assert app._last_answer == "**Hello** from Jarvis."
        assert app.session_id and services.store.session(app.session_id)["title"] == "hi"


async def test_approval_is_answered_from_the_keyboard(services, tmp_path):
    app = app_with(services, tmp_path, [call("t1", "bash", {"command": "echo x> made.txt"}), say("Written.")])
    async with app.run_test(size=(100, 30)) as pilot:
        await type_and_send(pilot, "write it")
        for _ in range(50):
            await pilot.pause(0.02)
            if app.tools.get("t1") and app.tools["t1"].state == "waiting":
                break
        card = app.tools["t1"]
        assert card.state == "waiting" and app.focused is card
        await pilot.press("y")
        await settle(pilot)
        assert card.state == "ok" and (tmp_path / "work" / "made.txt").read_text().strip() == "x"
        assert app.focused is app.composer


async def test_escape_stops_a_turn_and_keeps_partial_text(services, tmp_path):
    import asyncio
    gate = asyncio.Event()

    async def hang(request):
        await gate.wait()

    app = app_with(services, tmp_path, [[ev.text_delta("Half"), hang]])
    async with app.run_test(size=(100, 30)) as pilot:
        await type_and_send(pilot, "go")
        await pilot.pause(0.1)
        await pilot.press("escape")
        await settle(pilot)
        saved = services.store.messages(app.session_id)[-1]
        assert saved["content"] == [{"type": "text", "text": "Half"}] and saved["meta"]["stop"] == "cancelled"


async def test_provider_error_shows_an_error_card(services, tmp_path):
    from jarvis.llm.types import ProviderError
    app = app_with(services, tmp_path, [ProviderError("auth", "Key rejected.", "Check the key.")])
    async with app.run_test(size=(100, 30)) as pilot:
        await type_and_send(pilot, "hi")
        await settle(pilot)
        assert app.query(ErrorCard)


async def test_resume_renders_a_stored_chat(services, tmp_path):
    app = app_with(services, tmp_path, [call("t1", "list_dir", {"path": "."}), say("Empty folder.")])
    async with app.run_test(size=(100, 30)) as pilot:
        await type_and_send(pilot, "list")
        await settle(pilot)
        session_id = app.session_id
    again = JarvisApp(services, session_id=session_id)
    async with again.run_test(size=(100, 30)) as pilot:
        await pilot.pause(0.1)
        assert len(again.query(ToolCard)) == 1 and again._last_answer == "Empty folder."


def test_tool_summaries():
    assert summarise({"command": "git   status"}) == "git status"
    assert summarise({"path": "a.py", "content": "x"}) == "a.py"
    assert summarise({"file_path": "/work/proj/src/a.py"}, "/work/proj") == "src/a.py"
    assert summarise({"path": "/work/project/a.py"}, "/work/proj") == "/work/project/a.py"  # another folder
    assert summarise({"path": "/Work/proj/a.py"}, "/work/proj") == "/Work/proj/a.py"  # POSIX paths keep their case
    assert summarise({"file_path": r"C:\work\proj\src\a.py"}, r"C:\work\proj") == r"src\a.py"
    assert summarise({"file_path": r"c:\Work\Proj\a.py"}, "C:\\work\\proj\\") == "a.py"  # Windows ignores case
    assert summarise({"path": "C:/work/proj/a.py"}, r"C:\work\proj") == "C:/work/proj/a.py"  # no guess across styles
    assert partial_summary('{"command": "git sta') == "git sta"
    assert partial_summary("") == ""


async def test_message_typed_during_a_turn_steers_it_and_shows_as_a_user_message(services, tmp_path):
    (tmp_path / "work").mkdir(exist_ok=True)
    (tmp_path / "work" / "a.txt").write_text("x")
    app = app_with(services, tmp_path, [call("t1", "bash", {"command": "mkdir b"}), say("Done, with tabs.")])
    async with app.run_test(size=(100, 30)) as pilot:
        await type_and_send(pilot, "format it")
        for _ in range(50):
            await pilot.pause(0.02)
            if app.tools.get("t1") and app.tools["t1"].state == "waiting":
                break
        app.submit("use tabs")
        assert app.steering == ["use tabs"] and app.queued == []
        await pilot.press("y")
        await settle(pilot)
        assert app.steering == [] and len(services.store.messages(app.session_id)) == 4


async def test_question_card_returns_the_picked_option(services, tmp_path):
    app = app_with(services, tmp_path, [call("q", "ask_user", {"question": "Which port?", "options": ["3000", "8080"]}),
                                        say("Using 8080.")])
    async with app.run_test(size=(100, 30)) as pilot:
        await type_and_send(pilot, "start it")
        for _ in range(50):
            await pilot.pause(0.02)
            if len(app.screen_stack) > 1:
                break
        await pilot.press("down", "enter")
        await settle(pilot)
        result = [b for b in services.store.messages(app.session_id)[-1]["content"] if b["type"] == "tool_result"][0]
        assert result["output"] == "The user answered: 8080"


async def test_goal_message_shows_as_a_note_live_and_when_reopened(services, tmp_path):
    app = app_with(services, tmp_path, [say("Wrote it."), say("NOT MET\nNo tests."), say("Tests added."),
                                        say("MET\nTests pass.")])
    async with app.run_test(size=(100, 30)) as pilot:
        session = services.store.create_session(cwd=str(tmp_path / "work"))
        services.store.update_session(session["id"], state={"goal": "tests pass"})
        await app.open_session(session["id"])
        await type_and_send(pilot, "write it")
        await settle(pilot)
        notes = [str(note.render()) for note in app.query(Note)]
        assert len(app.query(UserMessage)) == 1 and any("Still missing: No tests." in text for text in notes)
    again = JarvisApp(services, session_id=session["id"])
    async with again.run_test(size=(100, 30)) as pilot:
        await pilot.pause(0.1)
        notes = [str(note.render()) for note in again.query(Note)]
        assert len(again.query(UserMessage)) == 1 and any("Back to work on the goal" in text for text in notes)


async def test_undo_command_puts_the_file_back(services, tmp_path):
    (tmp_path / "work").mkdir(exist_ok=True)
    target = tmp_path / "work" / "u.txt"
    target.write_text("before")
    app = app_with(services, tmp_path, [call("t0", "read_file", {"path": "u.txt"}),
                                        call("t1", "write_file", {"path": "u.txt", "content": "after"}), say("Done.")])
    async with app.run_test(size=(100, 30)) as pilot:
        await type_and_send(pilot, "write")
        await settle(pilot)
        assert target.read_text() == "after"
        await type_and_send(pilot, "/undo")
        await pilot.pause(0.1)
        assert target.read_text() == "before"
        assert any("restored 1 file" in str(note.render()) for note in app.query(Note))


async def test_side_command_opens_one_side_chat_and_goes_back(services, tmp_path):
    app = app_with(services, tmp_path, [say("Hello.")])
    async with app.run_test(size=(100, 30)) as pilot:
        await type_and_send(pilot, "hi")
        await settle(pilot)
        main = app.session_id
        await type_and_send(pilot, "/side")
        await pilot.pause(0.1)
        side = app.session_id
        assert side != main and services.store.session(side)["state"]["side_of"] == main
        await type_and_send(pilot, "/side")
        await pilot.pause(0.1)
        assert app.session_id == main
        await type_and_send(pilot, "/side")
        await pilot.pause(0.1)
        assert app.session_id == side
