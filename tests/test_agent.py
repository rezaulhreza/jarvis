import asyncio
import os
import sys
from types import SimpleNamespace

import pytest

from jarvis.llm import types as ev
from jarvis.llm.types import Approval, ProviderError
from jarvis.runtime.agent import decide, grant_key, is_read_only_command
from jarvis.runtime.tools import kill_tree

from .conftest import call, run, say

# On Windows only commands built into cmd.exe count as read-only. These tests name POSIX programs.
posix_only = pytest.mark.skipif(os.name == "nt", reason="checks the POSIX command list")


def kinds(events):
    return [event["type"] for event in events]


def last(events, kind):
    return next(event for event in reversed(events) if event["type"] == kind)


async def test_plain_answer_is_streamed_and_saved(harness, services):
    agent, provider, session = harness([say("Hello there.")])
    events = await run(agent, session, "hi")
    assert kinds(events)[0] == "turn.start" and kinds(events)[-1] == "turn.end"
    assert "".join(e["text"] for e in events if e["type"] == "text.delta") == "Hello there."
    assert last(events, "turn.end")["reason"] == "end"
    messages = services.store.messages(session["id"])
    assert [m["role"] for m in messages] == ["user", "assistant"]
    assert messages[1]["content"] == [{"type": "text", "text": "Hello there."}]
    assert services.store.session(session["id"])["title"] == "hi"


async def test_safe_tool_runs_without_approval_and_result_goes_back(harness, tmp_path):
    (tmp_path / "work" / "note.txt").write_text("alpha\nbeta\n")
    agent, provider, session = harness([call("t1", "read_file", {"path": "note.txt"}), say("It says alpha and beta.")])
    events = await run(agent, session, "read note.txt")
    assert "approval.request" not in kinds(events)
    result = last(events, "tool.result")
    assert not result["is_error"] and "alpha" in result["output"]
    # The second model call saw the tool call and its result.
    blocks = provider.requests[1].messages[-1]["content"]
    assert [b["type"] for b in blocks] == ["tool_use", "tool_result"]


async def test_command_needs_approval_and_denial_is_reported_to_the_model(harness, tmp_path):
    agent, provider, session = harness([call("t1", "bash", {"command": "touch a.txt"}), say("Okay, I did not run it.")])
    events = await run(agent, session, "make a file", approve="deny")
    assert "approval.request" in kinds(events)
    assert last(events, "tool.result")["is_error"]
    assert not (tmp_path / "work" / "a.txt").exists()


async def test_edit_in_the_working_folder_runs_in_auto_mode_with_a_diff(harness, tmp_path):
    agent, provider, session = harness([call("t1", "write_file", {"path": "a.txt", "content": "x\n"}), say("Written.")])
    events = await run(agent, session, "write a file")
    assert "approval.request" not in kinds(events)
    assert (tmp_path / "work" / "a.txt").read_text() == "x\n"
    assert "+x" in last(events, "tool.result")["meta"]["diff"]


async def test_always_allow_covers_the_same_program_only(harness):
    agent, provider, session = harness([call("t1", "bash", {"command": "mkdir one"}), call("t2", "bash", {"command": "mkdir two"}),
                                        call("t3", "bash", {"command": "rmdir one"}), say("Done.")])
    events = await run(agent, session, "run things", approve="always")
    asked = [e["input"]["command"] for e in events if e["type"] == "approval.request"]
    assert asked == ["mkdir one", "rmdir one"]


async def test_read_only_commands_run_without_asking_in_auto_mode(harness):
    agent, provider, session = harness([call("t1", "bash", {"command": "echo hello"}), say("Listed.")])
    events = await run(agent, session, "list")
    assert "approval.request" not in kinds(events) and not last(events, "tool.result")["is_error"]


async def test_bypass_mode_never_asks(harness, tmp_path):
    agent, provider, session = harness([call("t1", "bash", {"command": "mkdir made"}), say("Made.")], mode="bypass")
    events = await run(agent, session, "make it")
    assert "approval.request" not in kinds(events) and (tmp_path / "work" / "made").is_dir()


async def test_write_outside_the_working_folder_asks_in_auto_mode(harness, tmp_path):
    outside = tmp_path / "elsewhere.txt"
    agent, provider, session = harness([call("t1", "write_file", {"path": str(outside), "content": "x"}), say("ok")])
    events = await run(agent, session, "write outside", approve="deny")
    assert "approval.request" in kinds(events) and not outside.exists()


async def test_invalid_arguments_are_returned_as_a_tool_error(harness):
    agent, provider, session = harness([call("t1", "read_file", {"nope": 1}), say("I will fix that.")])
    events = await run(agent, session, "read")
    assert "Missing required argument" in last(events, "tool.result")["output"]


async def test_unknown_tool_is_a_tool_error_not_a_crash(harness):
    agent, provider, session = harness([call("t1", "teleport", {}), say("No such tool.")])
    events = await run(agent, session, "go")
    assert last(events, "tool.result")["is_error"] and last(events, "turn.end")["reason"] == "end"


async def test_retryable_error_is_retried_with_a_notice(harness, monkeypatch):
    monkeypatch.setattr(asyncio, "sleep", _no_sleep(asyncio.sleep))
    agent, provider, session = harness([ProviderError("rate_limit", "Rate limit reached."), say("Back.")])
    events = await run(agent, session, "hi")
    assert any(e["type"] == "notice" and "Trying again" in e["text"] for e in events)
    assert last(events, "turn.end")["reason"] == "end"


async def test_error_after_output_keeps_the_partial_answer(harness, services):
    agent, provider, session = harness([[ev.text_delta("Half an ans"), ProviderError("network", "Connection lost.")]])
    events = await run(agent, session, "hi")
    end = last(events, "turn.end")
    assert end["reason"] == "error" and end["error"]["kind"] == "network"
    saved = services.store.messages(session["id"])[-1]
    assert saved["content"] == [{"type": "text", "text": "Half an ans"}] and saved["meta"]["stop"] == "error"


async def test_auth_error_ends_the_turn_with_a_hint(harness):
    agent, provider, session = harness([ProviderError("auth", "Key rejected.", "Check the key.")])
    events = await run(agent, session, "hi")
    assert last(events, "turn.end")["error"] == {"kind": "auth", "message": "Key rejected.", "hint": "Check the key.", "status": None}


async def test_fallback_route_takes_over_when_the_provider_is_out_of_quota(harness, services):
    agent, provider, session = harness([ProviderError("quota", "Out of quota."), say("From the fallback.")])
    services.settings.set_chat(fallbacks=["fake/other-model"])
    events = await run(agent, session, "hi")
    assert last(events, "turn.route")["model"] == "other-model"
    assert provider.requests[1].model == "other-model"
    assert last(events, "turn.end")["reason"] == "end"


async def test_cancel_saves_partial_text_and_closes_open_tool_calls(harness, services):
    gate = asyncio.Event()

    async def hang(request):
        await gate.wait()

    agent, provider, session = harness([[ev.text_delta("Working"), ev.tool_start("t1", "bash"),
                                         ev.tool_call("t1", "bash", {"command": "mkdir late"}), hang]])
    turn = agent.start_turn(session["id"], [{"type": "text", "text": "go"}])
    events = []
    async for event in turn.events():
        events.append(event)
        if event["type"] == "tool.call":
            turn.cancel()
    assert last(events, "turn.end")["reason"] == "cancelled"
    content = services.store.messages(session["id"])[-1]["content"]
    assert [b["type"] for b in content] == ["text", "tool_use", "tool_result"]
    assert content[2]["is_error"]


async def test_provider_that_runs_its_own_tools_gets_approvals_through_jarvis(harness):
    async def ask(request):
        allowed = await request.approve(Approval("p1", "Bash", {"command": "rm x"}, "exec"))
        return ev.tool_result("p1", "done" if allowed else "declined", not allowed, origin="provider")

    steps = [[ev.tool_start("p1", "Bash", "provider"), ev.tool_call("p1", "Bash", {"command": "rm x"}, origin="provider"),
              ask, *say("Finished.")]]
    agent, provider, session = harness(steps, runs_tools=True)
    events = await run(agent, session, "delete x", approve="once")
    assert "approval.request" in kinds(events)
    assert last(events, "tool.result")["output"] == "done"
    assert provider.requests[0].tools == [] and len(provider.requests) == 1


async def test_an_approval_the_agent_gave_up_on_is_closed(harness):
    async def give_up(request):
        waiting = asyncio.create_task(request.approve(Approval("p1", "send", {}, "connector")))
        await asyncio.sleep(0.05)
        waiting.cancel()
        await asyncio.gather(waiting, return_exceptions=True)
        return ev.tool_result("p1", "gave up", True, origin="provider")

    agent, provider, session = harness([[ev.tool_start("p1", "send", "provider"), ev.tool_call("p1", "send", {}, origin="provider"),
                                         give_up, *say("Sorry.")]], runs_tools=True)
    events = await run(agent, session, "send it")
    assert last(events, "approval.resolved")["decision"] == "cancelled" and last(events, "turn.end")["reason"] == "end"


async def test_late_subscriber_gets_the_whole_turn(harness):
    agent, provider, session = harness([say("Replayed.")])
    turn = agent.start_turn(session["id"], [{"type": "text", "text": "hi"}])
    await turn.wait()
    replay = [event async for event in turn.events()]
    assert kinds(replay)[0] == "turn.start" and kinds(replay)[-1] == "turn.end"


async def test_provider_state_is_kept_between_turns(harness, services):
    agent, provider, session = harness([[ev.state({"session_id": "abc"}), *say("one")], say("two")])
    await run(agent, session, "first")
    await run(agent, session, "second")
    assert provider.requests[1].state == {"session_id": "abc"}


async def test_compaction_replaces_old_messages_with_a_summary(harness, services):
    agent, provider, session = harness([say("a1"), say("a2"), say("a3"), say("SUMMARY TEXT"), say("a4")])
    for text in ("q1", "q2", "q3"):
        await run(agent, session, text)
    assert "Compacted" in await agent.compact(session["id"])
    await run(agent, session, "q4")
    sent = provider.requests[-1].messages
    assert "SUMMARY TEXT" in sent[0]["content"][0]["text"]
    assert [m["content"][0]["text"] for m in sent[1:]] == ["q2", "a2", "q3", "a3", "q4"]
    assert len(services.store.messages(session["id"])) == 8  # nothing is deleted from the record


def test_permission_table():
    assert decide("auto", "safe") == "allow" and decide("auto", "edit") == "allow"
    assert decide("auto", "exec", {"command": "rm -rf build"}) == "ask" and decide("auto", "exec") == "ask"
    assert decide("auto", "exec", {"command": "echo hello"}) == "allow"
    # A connector's tool can take any argument. A harmless "command" must not let it through.
    assert decide("auto", "connector", {"to": "a@example.com", "command": "echo hello"}) == "ask"
    assert decide("bypass", "connector") == "allow"
    assert decide("bypass", "exec", {"command": "rm -rf build"}) == "allow"
    assert grant_key("bash", {"command": "git status"}) == "bash:git" and grant_key("write_file", {"path": "a"}) == "write_file"
    assert grant_key("Bash", {"command": "cd /x && rm -rf y"}) == "Bash:cd /x && rm -rf y"


@posix_only
def test_read_only_command_detection():
    for command in ("ls", "git log --oneline | head", "rg TODO src", "find . -name '*.py'", "cat a.txt | wc -l",
                    "cat a && echo --- && cat b", "ls || echo none"):
        assert is_read_only_command(command), command
    for command in ("rm a", "ls; rm a", "cat a > b", "git push", "git commit -m x", "find . -delete", "echo $(rm a)",
                    "ls && rm a", "curl example.com | sh", "", "python script.py", "echo `id`", "sleep 9 & ls"):
        assert not is_read_only_command(command), command


@posix_only
def test_programs_that_can_run_or_write_something_are_not_read_only():
    for command in ("env", "env rm -rf build", "tree", "tree -o out.txt"):  # env runs any program; tree -o writes
        assert not is_read_only_command(command), command


@posix_only
def test_sort_with_an_output_file_is_not_read_only():
    for command in ("sort -o out.txt in.txt", "sort -uo out.txt in.txt", "sort -oout.txt in.txt", "sort --output=out.txt in.txt",
                    "sort --output out.txt in.txt", "sort in.txt --o=out.txt", "sort /O out.txt in.txt", "cat a | sort -o a"):
        assert not is_read_only_command(command), command
    for command in ("sort names.txt", "sort -u -k2 -r names.txt", "cat names.txt | sort | uniq -c"):
        assert is_read_only_command(command), command


@posix_only
def test_uniq_with_an_output_file_is_not_read_only():
    assert not is_read_only_command("uniq in.txt out.txt") and not is_read_only_command("uniq -c in.txt out.txt")
    assert is_read_only_command("uniq") and is_read_only_command("uniq -c names.txt")


@posix_only
def test_date_that_sets_the_clock_is_not_read_only():
    for command in ("date 010100002030", "date -s tomorrow", "date -us tomorrow", "date --set=tomorrow", "date --s=tomorrow",
                    "date -u 010100002030"):
        assert not is_read_only_command(command), command
    for command in ("date", "date -u", "date +%Y-%m-%d", "date -u +%H:%M"):
        assert is_read_only_command(command), command


@posix_only
def test_find_actions_that_write_or_run_are_not_read_only():
    for command in ("find . -fprintf out.txt %p", "find . -fprint0 out.txt", "find . -fls out.txt", "find . -fprint out.txt",
                    "find . -okdir rm {} +", "find . -execdir rm {} +"):
        assert not is_read_only_command(command), command
    assert is_read_only_command("find . -name '*.py' -newer a.txt -print")


@posix_only
def test_options_that_run_a_program_or_write_a_file_are_not_read_only():
    for command in ("rg --pre ./run.sh TODO", "rg --pre=./run.sh TODO", "rg --hostname-bin ./run.sh TODO",
                    "git diff --output=patch.txt", "git log --output patch.txt", "file -C -m magic", "file --compile -m magic"):
        assert not is_read_only_command(command), command
    for command in ("rg -n TODO src", "git diff --stat", "git log -3 --oneline", "file notes.txt"):
        assert is_read_only_command(command), command


def test_only_commands_built_into_cmd_are_read_only_on_windows():
    expected = {"echo hello": True, "ECHO hello": True, "dir /s": True, "type notes.txt": True, "ver": True,
                "type notes.txt | echo done": True,
                # other programs: a POSIX name can be another program, and cmd.exe runs program files from the working folder
                "ls": False, "cat notes.txt": False, "git status": False, "sort names.txt": False, "date": False,
                "whoami": False, "findstr TODO notes.txt": False, "where git": False, "dir | sort": False,
                # a quoted name is a program file, and these characters expand, escape or group in cmd.exe
                '"echo" hello': False, "echo %PATH%": False, "echo a ^& del b": False, "dir (x)": False, "echo !x!": False,
                "type notes.txt > copy.txt": False, "echo a & del b": False, "": False}
    with pytest.MonkeyPatch.context() as patch:  # os.name goes back before pytest reports a failure
        patch.setattr(os, "name", "nt")
        found = {command: is_read_only_command(command) for command in expected}
    assert found == expected


def _no_sleep(real):
    async def sleep(delay, *args):
        await real(0)
    return sleep


async def test_sub_agents_run_in_their_own_context_and_report_back(harness, tmp_path):
    (tmp_path / "work" / "a.txt").write_text("needle here\n")
    steps = [
        [ev.tool_start("d1", "delegate"), ev.tool_call("d1", "delegate", {"task": "Find which file holds the word needle."}),
         ev.stop("tool_use")],
        call("s1", "grep", {"pattern": "needle"}),       # the sub-agent's first step
        say("needle is in a.txt"),                        # the sub-agent's report
        say("The word is in a.txt."),                     # the main agent's answer
    ]
    agent, provider, session = harness(steps)
    events = await run(agent, session, "where is needle?")
    result = next(e for e in events if e["type"] == "tool.result" and e["id"] == "d1")
    assert result["output"] == "needle is in a.txt" and not result["is_error"]
    sub_request = provider.requests[1]
    assert sub_request.messages[0]["content"][0]["text"].startswith("Find which file")
    assert len(sub_request.messages) == 1 and "sub-agent" in sub_request.system
    assert "delegate" not in [tool.name for tool in sub_request.tools]
    assert any(e["type"] == "tool.output.delta" and "grep" in e["text"] for e in events)


async def test_fork_copies_a_chat_and_leaves_the_original_alone(harness, services):
    agent, provider, session = harness([say("one"), say("side answer")])
    await run(agent, session, "first")
    copy = services.store.fork_session(session["id"])
    await run(agent, copy, "side question")
    assert len(services.store.messages(session["id"])) == 2
    assert len(services.store.messages(copy["id"])) == 4
    assert [m["content"][0]["text"] for m in provider.requests[1].messages] == ["first", "one", "side question"]


async def test_steering_reaches_the_model_before_its_next_step(harness, services, tmp_path):
    (tmp_path / "work" / "a.txt").write_text("x")
    agent, provider, session = harness([call("t1", "read_file", {"path": "a.txt"}), say("Using tabs as you asked.")])
    turn = agent.start_turn(session["id"], [{"type": "text", "text": "format the file"}])
    events = []
    async for event in turn.events():
        events.append(event)
        if event["type"] == "tool.call":
            assert turn.steer([{"type": "text", "text": "use tabs, not spaces"}])
    assert "turn.steer" in kinds(events)
    roles = [m["role"] for m in services.store.messages(session["id"])]
    assert roles == ["user", "assistant", "user", "assistant"]
    sent = provider.requests[1].messages
    assert sent[-1]["content"][0]["text"] == "use tabs, not spaces"
    assert [b["type"] for b in sent[-2]["content"]] == ["tool_use", "tool_result"]


async def test_steering_sent_during_the_last_step_still_gets_an_answer(harness):
    async def steer_now(request):
        agent.turns[session["id"]].steer([{"type": "text", "text": "also say bye"}])

    agent, provider, session = harness([[steer_now, *say("Hello.")], say("Bye.")])
    events = await run(agent, session, "say hello")
    assert len(provider.requests) == 2 and last(events, "turn.end")["reason"] == "end"


async def test_steering_is_refused_when_the_provider_runs_its_own_loop(harness):
    refused = []

    async def try_steer(request):
        refused.append(agent.turns[session["id"]].steer([{"type": "text", "text": "x"}]))

    agent, provider, session = harness([[try_steer, *say("ok")]], runs_tools=True)
    await run(agent, session, "go")
    assert refused == [False]


async def test_ask_user_waits_for_the_answer(harness):
    agent, provider, session = harness([call("q", "ask_user", {"question": "Which port?", "options": ["3000", "8080"]}),
                                        say("Using 8080.")])
    turn = agent.start_turn(session["id"], [{"type": "text", "text": "start the server"}])
    events = []
    async for event in turn.events():
        events.append(event)
        if event["type"] == "question.request":
            assert event["options"] == ["3000", "8080"]
            turn.answer(event["id"], "8080")
    assert next(e for e in events if e["type"] == "tool.result" and e["id"] == "q")["output"] == "The user answered: 8080"


async def test_swarm_runs_tasks_in_parallel_and_joins_the_reports(harness):
    steps = [[ev.tool_start("d", "delegate"), ev.tool_call("d", "delegate", {"tasks": ["check A", "check B"]}), ev.stop("tool_use")],
             say("A is fine"), say("B is fine"), say("Both fine.")]
    agent, provider, session = harness(steps)
    events = await run(agent, session, "check both")
    report = next(e for e in events if e["type"] == "tool.result" and e["id"] == "d")["output"]
    assert "## Agent 1" in report and "## Agent 2" in report and "is fine" in report
    assert {r.messages[0]["content"][0]["text"] for r in provider.requests[1:3]} == {"check A", "check B"}


async def test_global_and_project_instructions_are_in_the_system_prompt(harness, services, tmp_path):
    (services.root / "JARVIS.md").write_text("Always answer in British English.")
    (tmp_path / "work" / "AGENTS.md").write_text("Run make test before you finish.")
    agent, provider, session = harness([say("ok")])
    await run(agent, session, "hi")
    system = provider.requests[0].system
    assert "Always answer in British English." in system and "Run make test before you finish." in system
    assert "AGENTS.md" in system


async def test_background_command_returns_at_once(harness):
    command = f'"{sys.executable}" -c "import time; time.sleep(30)"'  # runs in sh and in cmd.exe
    agent, provider, session = harness([call("t", "bash", {"command": command, "background": True}), say("Started.")], mode="bypass")
    events = await run(agent, session, "start it")
    result = next(e for e in events if e["type"] == "tool.result")
    assert "job" in result["output"] and result["meta"]["duration_ms"] < 5000
    kill_tree(SimpleNamespace(pid=result["meta"]["pid"], kill=lambda: None))


async def test_blocks_sent_at_the_end_replace_the_streamed_text_and_are_not_shown_twice(harness, services):
    # A local model streams thinking, then text, and the driver sends the finished blocks last.
    step = [ev.thinking_delta("plan"), ev.text_delta("Hello "), ev.text_delta("there."),
            ev.block({"type": "thinking", "text": "plan"}), ev.block({"type": "text", "text": "Hello there."}),
            ev.usage(5, 5), ev.stop("end")]
    agent, provider, session = harness([step])
    events = await run(agent, session, "hi")
    assert "".join(e["text"] for e in events if e["type"] == "text.delta") == "Hello there."
    assert "".join(e["text"] for e in events if e["type"] == "thinking.delta") == "plan"
    content = services.store.messages(session["id"])[-1]["content"]
    assert content == [{"type": "thinking", "text": "plan"}, {"type": "text", "text": "Hello there."}]


async def test_signed_blocks_at_the_end_keep_their_order_with_tool_calls(harness, services, tmp_path):
    (tmp_path / "work" / "a.txt").write_text("x")
    raw_thinking = {"type": "thinking", "text": "t", "raw": {"type": "thinking", "thinking": "t", "signature": "s"}, "src": "anthropic"}
    raw_text = {"type": "text", "text": "Reading.", "raw": {"type": "text", "text": "Reading."}, "src": "anthropic"}
    step = [ev.thinking_delta("t"), ev.text_delta("Reading."), ev.tool_start("c1", "read_file"),
            ev.block(raw_thinking), ev.block(raw_text), ev.tool_call("c1", "read_file", {"path": "a.txt"}), ev.stop("tool_use")]
    agent, provider, session = harness([step, say("Done.")])
    await run(agent, session, "read")
    content = services.store.messages(session["id"])[-1]["content"]
    assert [b["type"] for b in content] == ["thinking", "text", "tool_use", "tool_result", "text"]
    assert content[0] == raw_thinking and content[1] == raw_text


async def test_subscription_limits_are_recorded_and_token_totals_are_summed(harness, services):
    step = [ev.limits([{"name": "5 hours", "used": 0.4, "resets_at": 1900000000}], "plus"), *say("ok")]
    agent, provider, session = harness([step, say("again")])
    events = await run(agent, session, "hi")
    await run(agent, session, "more")
    assert next(e for e in events if e["type"] == "limits")["windows"][0]["used"] == 0.4
    report = await agent.usage()
    assert report["limits"][0]["provider"] == "fake" and report["limits"][0]["plan"] == "plus"
    assert report["totals"][0]["turns"] == 2 and report["totals"][0]["input"] == 20 and report["totals"][0]["output"] == 10


async def test_old_tool_output_is_cut_and_recent_output_is_kept(harness, services, tmp_path):
    (tmp_path / "work" / "big.txt").write_text("line of text\n" * 600)
    steps = [call("t1", "read_file", {"path": "big.txt"}), say("read")] + [say(f"a{n}") for n in range(4)]
    agent, provider, session = harness(steps)
    await run(agent, session, "read the big file")
    for n in range(4):
        await run(agent, session, f"q{n}")
    first_turn = provider.requests[-1].messages[1]["content"]
    result = next(b for b in first_turn if b["type"] == "tool_result")
    assert "left out to save context" in result["output"] and len(result["output"]) < 700
    recent = provider.requests[2].messages[1]["content"]  # two turns later it was still sent in full
    assert len(next(b for b in recent if b["type"] == "tool_result")["output"]) > 5000
    stored = services.store.messages(session["id"])[1]["content"]
    assert len(next(b for b in stored if b["type"] == "tool_result")["output"]) > 5000  # the record is untouched


async def test_todo_list_is_kept_with_the_chat(harness, services):
    items = [{"content": "Read the code", "status": "done"}, {"content": "Write the fix", "status": "in_progress"}]
    agent, provider, session = harness([call("t", "todo", {"items": items}), say("On it.")])
    events = await run(agent, session, "fix the bug")
    assert next(e for e in events if e["type"] == "todos")["items"] == items
    assert next(e for e in events if e["type"] == "tool.result")["output"] == "[x] Read the code\n[~] Write the fix"
    assert services.store.session(session["id"])["state"]["todos"] == items


async def test_goal_sends_the_model_back_until_the_check_passes(harness, services):
    steps = [say("I wrote the function."), say("NOT MET\nThere are no tests yet."),
             say("I added tests and they pass."), say("MET\nThe tests pass.")]
    agent, provider, session = harness(steps)
    services.store.update_session(session["id"], state={"goal": "The function has passing tests"})
    events = await run(agent, session, "write the function")
    notices = [e["text"] for e in events if e["type"] == "notice"]
    assert any("Goal not met yet" in n and "no tests" in n for n in notices) and any(n.startswith("Goal met") for n in notices)
    assert "Still missing: There are no tests yet." in provider.requests[2].messages[-1]["content"][0]["text"]
    assert services.store.session(session["id"])["state"]["goal"] is None
    assert [m["role"] for m in services.store.messages(session["id"])] == ["user", "assistant", "user", "assistant"]
    stored = services.store.messages(session["id"])
    assert stored[2]["meta"] == {"origin": "goal"} and stored[0]["meta"] == {}
    assert [e["origin"] for e in events if e["type"] == "turn.steer"] == ["goal"]


async def test_steering_from_the_user_is_marked_as_the_user(harness, services):
    import asyncio
    gate = asyncio.Event()

    async def hold(_request):
        await gate.wait()

    agent, _, session = harness([[hold, *say("First.")], say("Second.")])
    turn = agent.start_turn(session["id"], [{"type": "text", "text": "go"}])
    await asyncio.sleep(0.05)
    assert turn.steer([{"type": "text", "text": "also this"}])
    gate.set()
    events = [e async for e in turn.events()]
    assert [e["origin"] for e in events if e["type"] == "turn.steer"] == ["user"]
    assert services.store.messages(session["id"])[2]["meta"] == {}


async def test_side_chat_is_one_per_chat_and_marked(harness, services):
    agent, _, session = harness([say("Hello.")])
    await run(agent, session, "hi")
    side = agent.side_chat(session["id"])
    assert side["state"]["side_of"] == session["id"]
    assert agent.side_chat(session["id"])["id"] == side["id"]  # asking again opens the same one
    assert agent.side_chat(side["id"])["id"] == side["id"]  # a side chat has no side chat of its own
    assert services.store.session(session["id"])["state"]["side"] == side["id"]


def test_workflows_expand_arguments(services):
    services.workflows.save("release", "Cut a release", "Prepare release $ARGUMENTS: update the changelog, then tag it.")
    assert services.workflows.expand("release", "1.2") == "Prepare release 1.2: update the changelog, then tag it."
    assert services.workflows.list()[0]["description"] == "Cut a release"
    assert services.workflows.expand("nope", "") is None and services.workflows.delete("release")
