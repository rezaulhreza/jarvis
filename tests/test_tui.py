import asyncio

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


async def test_a_question_closes_when_the_agent_stops_waiting(services, tmp_path):
    open_screens = []

    async def give_up(request):
        waiting = asyncio.create_task(request.ask("Which port?", ["3000"], False))
        await asyncio.sleep(0.3)
        open_screens.append(len(app.screen_stack))
        waiting.cancel()
        await asyncio.gather(waiting, return_exceptions=True)
        return ev.notice("gave up")

    app = app_with(services, tmp_path, [[give_up, *say("Sorry.")]])
    async with app.run_test(size=(100, 30)) as pilot:
        await type_and_send(pilot, "start it")
        await settle(pilot)
        assert open_screens == [2] and len(app.screen_stack) == 1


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


async def waiting_for(pilot, condition):
    for _ in range(100):
        await pilot.pause(0.02)
        if condition():
            return True
    return False


async def test_typing_a_slash_shows_the_commands_and_tab_completes_the_highlighted_one(services, tmp_path):
    app = app_with(services, tmp_path, [])
    async with app.run_test(size=(100, 30)) as pilot:
        menu = app.query_one("#commands")
        assert not menu.display
        await pilot.press("slash", "c", "o")
        assert menu.display and [option.id for option in menu.options] == ["/compact", "/context", "/copy"]
        await pilot.press("down", "down", "tab")
        assert app.composer.text == "/copy " and not menu.display and app.focused is app.composer


async def test_enter_completes_a_partial_command_and_escape_closes_the_list(services, tmp_path):
    app = app_with(services, tmp_path, [])
    async with app.run_test(size=(100, 30)) as pilot:
        menu = app.query_one("#commands")
        await pilot.press("slash", "t", "h")
        await pilot.press("enter")
        assert app.composer.text == "/theme "
        await pilot.press("enter")
        await pilot.pause()
        assert app.theme == "jarvis-light" and app.composer.text == ""
        await pilot.press("slash")
        await pilot.press("escape")
        assert not menu.display and app.composer.text == "/"


async def test_recalling_a_command_from_history_keeps_up_and_down_for_history(services, tmp_path):
    app = app_with(services, tmp_path, [])
    async with app.run_test(size=(100, 30)) as pilot:
        app.composer.sent[:] = ["first", "/theme"]
        app.composer._cursor = 2
        await pilot.press("up")
        await pilot.pause()
        assert app.composer.text == "/theme" and not app.query_one("#commands").display
        await pilot.press("up")
        assert app.composer.text == "first"


async def test_copy_command_puts_the_selection_on_both_clipboards(services, tmp_path):
    app = app_with(services, tmp_path, [say("Run:\n\n```sh\nls\n```")])
    copied = []
    app.system_copy = lambda text: copied.append(text) or True
    async with app.run_test(size=(100, 30)) as pilot:
        await type_and_send(pilot, "how")
        await settle(pilot)
        app.submit("/copy code")
        assert await waiting_for(pilot, lambda: copied == ["ls"])
        assert app.clipboard == "ls"
        app.submit("/copy 1")
        assert await waiting_for(pilot, lambda: copied[-1] == "how")
        app.submit("/copy 9")
        assert await waiting_for(pilot, lambda: any("1 to 2" in str(n.render()) for n in app.query(Note)))
        assert len(copied) == 2


async def test_copy_during_a_turn_takes_the_reply_as_far_as_it_has_arrived(services, tmp_path):
    import asyncio
    gate = asyncio.Event()

    async def hang(request):
        await gate.wait()

    app = app_with(services, tmp_path, [[ev.text_delta("Half a reply"), hang]])
    copied = []
    app.system_copy = lambda text: copied.append(text) or True
    async with app.run_test(size=(100, 30)) as pilot:
        await type_and_send(pilot, "go")
        assert await waiting_for(pilot, lambda: app._last_answer == "Half a reply")
        app.submit("/copy")
        assert await waiting_for(pilot, lambda: copied == ["Half a reply"])
        gate.set()
        await settle(pilot)


LONG = "".join(f"line {number}\n\n" for number in range(80))


async def test_the_transcript_scrolls_from_the_keyboard_and_holds_while_a_reply_streams(services, tmp_path):
    import asyncio
    gate = asyncio.Event()

    async def hang(request):
        await gate.wait()

    async def hang_again(request):
        await again.wait()

    again = asyncio.Event()
    app = app_with(services, tmp_path, [[ev.text_delta(LONG), hang, ev.text_delta(LONG), hang_again,
                                         ev.text_delta(LONG)]])
    async with app.run_test(size=(100, 30)) as pilot:
        view = app.transcript
        at_bottom = lambda: view.max_scroll_y > 0 and view.scroll_y >= view.max_scroll_y  # noqa: E731
        await type_and_send(pilot, "talk")
        assert await waiting_for(pilot, at_bottom)
        await pilot.press("pageup")
        await pilot.pause(0.1)
        held, length = view.scroll_y, view.max_scroll_y
        assert held < length
        await pilot.press("shift+up")
        await pilot.pause(0.1)
        assert view.scroll_y == held - 1
        await pilot.press("shift+down")
        await pilot.pause(0.1)
        gate.set()  # more of the reply arrives: the view stays where the user left it
        assert await waiting_for(pilot, lambda: view.max_scroll_y > length)
        await pilot.pause(0.1)
        assert view.scroll_y == held
        await pilot.press("home")
        await pilot.pause(0.1)
        assert view.scroll_y == 0
        await pilot.press("end")
        await pilot.pause(0.1)
        length = view.max_scroll_y
        assert at_bottom()
        again.set()  # back at the bottom: the view follows the reply again
        await settle(pilot)
        assert await waiting_for(pilot, lambda: view.max_scroll_y > length and at_bottom())


async def test_home_and_end_edit_a_draft_and_do_not_scroll(services, tmp_path):
    app = app_with(services, tmp_path, [say(LONG)])
    async with app.run_test(size=(100, 30)) as pilot:
        await type_and_send(pilot, "talk")
        await settle(pilot)
        await pilot.pause(0.1)
        bottom = app.transcript.scroll_y
        app.composer.load_text("draft")
        app.composer.move_cursor(app.composer.document.end)
        await pilot.press("home")
        assert app.composer.cursor_location == (0, 0) and app.transcript.scroll_y == bottom


async def test_an_approval_does_not_pull_a_scrolled_up_view_down(services, tmp_path):
    import asyncio
    gate = asyncio.Event()

    async def hang(request):
        await gate.wait()

    app = app_with(services, tmp_path, [[ev.text_delta(LONG), hang, *call("t1", "bash", {"command": "mkdir x"})],
                                        say("Made.")])
    async with app.run_test(size=(100, 30)) as pilot:
        await type_and_send(pilot, "go")
        assert await waiting_for(pilot, lambda: app.transcript.max_scroll_y > 40)
        await pilot.press("home")
        await pilot.pause(0.1)
        gate.set()
        assert await waiting_for(pilot, lambda: app.tools.get("t1") and app.tools["t1"].state == "waiting")
        await pilot.pause(0.4)
        assert app.transcript.scroll_y == 0 and app.focused is app.composer  # no blind y or n
        await pilot.press("end")
        assert await waiting_for(pilot, lambda: app.focused is app.tools["t1"])
        await pilot.press("y")
        await settle(pilot)
        assert app.tools["t1"].state == "ok"
