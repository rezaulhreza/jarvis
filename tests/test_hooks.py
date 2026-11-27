import json
import sys

from jarvis.runtime.hooks import Hooks

from .conftest import call, run, say


def hook(tmp_path, name, body):
    """A hook command that runs a small Python script, so the tests do not depend on the shell's tools."""
    script = tmp_path / f"{name}.py"
    script.write_text("import json, sys\n" + body)
    return f'"{sys.executable}" "{script}"'


def results(events):
    return [e for e in events if e["type"] == "tool.result"]


async def test_pre_tool_hook_blocks_a_matching_call(harness, services, tmp_path):
    command = hook(tmp_path, "deny", "data = json.load(sys.stdin)\n"
                   "sys.stderr.write('no writes to ' + data['input']['path'] + '\\n')\nsys.exit(2)\n")
    services.settings.set_section("hooks", {"pre_tool": [{"match": "write_*", "command": command}]})
    agent, _, session = harness([call("t1", "write_file", {"path": "x.txt", "content": "x"}), say("Blocked.")])
    events = await run(agent, session, "write")
    result = results(events)[0]
    assert result["is_error"] and result["output"] == "Blocked by a hook: no writes to x.txt"
    assert not (tmp_path / "work" / "x.txt").exists()


async def test_pre_tool_hook_that_does_not_match_lets_the_call_run(harness, services, tmp_path):
    services.settings.set_section("hooks", {"pre_tool": [{"match": "bash", "command": hook(tmp_path, "no", "sys.exit(1)\n")}]})
    agent, _, session = harness([call("t1", "write_file", {"path": "y.txt", "content": "y"}), say("Done.")])
    await run(agent, session, "write")
    assert (tmp_path / "work" / "y.txt").read_text() == "y"


async def test_post_tool_hook_output_is_added_to_the_result(harness, services, tmp_path):
    command = hook(tmp_path, "lint", "data = json.load(sys.stdin)\n"
                   "print(data['event'], data['tool'], data['is_error'], data['session_id'] != '', data['cwd'] != '')\n"
                   "sys.exit(1)\n")
    services.settings.set_section("hooks", {"post_tool": [{"command": command}]})
    agent, provider, session = harness([call("t1", "write_file", {"path": "z.txt", "content": "z"}), say("Done.")])
    events = await run(agent, session, "write")
    result = results(events)[0]
    assert not result["is_error"]  # the hook's exit code changes nothing
    assert result["output"].endswith("\n\n[hook]\npost_tool write_file False True True")
    assert "[hook]" in provider.requests[1].messages[-1]["content"][-1]["output"]


async def test_hook_runs_in_the_chat_folder(harness, services, tmp_path):
    command = hook(tmp_path, "where", "import os\nprint(os.getcwd() == json.load(sys.stdin)['cwd'])\n")
    services.settings.set_section("hooks", {"post_tool": [{"command": command}]})
    agent, _, session = harness([call("t1", "list_dir", {}), say("Done.")])
    events = await run(agent, session, "list")
    assert results(events)[0]["output"].endswith("[hook]\nTrue")


async def test_a_hook_that_times_out_is_a_warning_and_the_tool_still_runs(harness, services, tmp_path):
    command = hook(tmp_path, "slow", "import time\ntime.sleep(30)\n")
    services.settings.set_section("hooks", {"pre_tool": [{"command": command, "timeout": 1}]})
    agent, _, session = harness([call("t1", "write_file", {"path": "w.txt", "content": "w"}), say("Done.")])
    events = await run(agent, session, "write")
    warnings = [e["text"] for e in events if e["type"] == "notice" and e["level"] == "warning"]
    assert any("timed out" in text for text in warnings)
    assert (tmp_path / "work" / "w.txt").read_text() == "w" and events[-1]["reason"] == "end"


async def test_a_hook_that_cannot_start_is_a_warning(harness, services, tmp_path):
    services.settings.set_section("hooks", {"pre_tool": [{"command": "true"}]})
    agent, _, session = harness([call("t1", "list_dir", {}), say("Done.")])
    services.store.update_session(session["id"], cwd=str(tmp_path / "gone"))
    events = await run(agent, session, "list")
    assert any(e["type"] == "notice" and "could not start" in e["text"] for e in events)
    assert events[-1]["reason"] == "end"


async def test_on_stop_hook_output_is_a_notice(harness, services, tmp_path):
    command = hook(tmp_path, "stop", "data = json.load(sys.stdin)\nprint('turn ended:', data['reason'])\n")
    services.settings.set_section("hooks", {"on_stop": [{"command": command}]})
    agent, _, session = harness([say("Hi.")])
    events = await run(agent, session, "hi")
    assert events[-2] == {"type": "notice", "session_id": session["id"], "level": "info", "text": "turn ended: end"}
    assert events[-1]["type"] == "turn.end"


def test_hook_settings_are_cleaned():
    hooks = Hooks({"pre_tool": [{"command": "a", "timeout": 9999}, {"command": ""}, "junk", {"match": "bash", "command": "b"}],
                   "post_tool": "not a list"})
    assert [row["command"] for row in hooks.matching("pre_tool", "bash")] == ["a", "b"]
    assert [row["command"] for row in hooks.matching("pre_tool", "read_file")] == ["a"]
    assert hooks.matching("pre_tool", "bash")[0]["timeout"] == 300 and hooks.matching("post_tool", "bash") == []
    assert json.dumps(hooks.rules)  # plain data
