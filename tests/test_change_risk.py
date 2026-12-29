"""Which file changes run in auto mode, for Jarvis's own tools and for every agent that runs its own."""

import os

import pytest

from jarvis.llm import acp, claude_code
from jarvis.llm.catalog import BY_ID
from jarvis.llm.types import Request
from jarvis.runtime.agent import decide, grant_key
from jarvis.runtime.tools import ToolContext, change_risk

from .conftest import call, say
from .test_acp import _collect, _request, fake  # noqa: F401 - fake is a fixture
from .test_agent import run
from .test_tool_host import codex_turn


@pytest.fixture
def home(tmp_path, monkeypatch):
    """A home folder of its own, with a project in it."""
    folder = tmp_path / "home"
    (folder / "work").mkdir(parents=True)
    monkeypatch.setenv("HOME", str(folder))
    monkeypatch.setenv("USERPROFILE", str(folder))
    for name in ("JARVIS_DATA_DIR", "CLAUDE_CONFIG_DIR", "CODEX_HOME"):
        monkeypatch.delenv(name, raising=False)
    return folder


def risk(path, cwd) -> str:
    return change_risk({"path": str(path)}, ToolContext(cwd=str(cwd)))


def test_a_change_inside_the_working_folder_is_an_edit(home):
    work = home / "work"
    for path in ("a.txt", "src/new/b.py", work / "c.txt", ".github/workflows/ci.yml", ".gitignore", "~/work/d.txt", "src/head/e.js"):
        assert risk(path, work) == "edit", path


def test_a_change_outside_the_working_folder_asks(home):
    work = home / "work"
    for path in (home / "notes.txt", "../notes.txt", "~/notes.txt", "src/../../notes.txt", home.parent / "x", "~no-such-user/x"):
        assert risk(path, work) == "outside", path
    assert risk(home / "work-2" / "a.txt", work) == "outside"
    assert change_risk({}, ToolContext(cwd=str(work))) == "outside"  # no file named
    assert change_risk({"path": "a.txt", "file_path": str(home / "b.txt")}, ToolContext(cwd=str(work))) == "outside"


def test_a_file_that_decides_what_runs_asks_also_inside_the_working_folder(home):
    work = home / "work"
    for path in (".claude/settings.local.json", ".claude/settings.json", ".mcp.json", ".git/config", ".git/hooks/pre-commit",
                 "sub/.git/config", ".codex/config.toml", "opencode.json", ".CLAUDE/settings.json", ".claude./settings.json", "HEAD",
                 home / ".claude" / "settings.json", home / ".jarvis" / "config" / "settings.yaml", home / ".zshrc"):
        assert risk(path, work) == "guarded", path


def test_a_git_folder_with_another_name_is_guarded(home):
    work, bare = home / "work", home / "bare"
    for folder in (work / ".bare", bare):
        (folder / "objects").mkdir(parents=True)
        (folder / "HEAD").write_text("ref: refs/heads/main\n")
    for path in (".bare/config", ".bare/hooks/pre-commit", ".bare/worktrees/fix/config.worktree"):
        assert risk(path, work) == "guarded", path
    assert risk("config", bare) == "guarded" and risk("hooks/pre-commit", bare) == "guarded"
    assert risk("config", work) == "edit" and risk("src/a.py", work) == "edit"


def test_the_home_folder_as_working_folder_does_not_open_the_settings_in_it(home):
    for path in (".claude/settings.json", ".claude.json", ".jarvis/config/settings.yaml", ".zshrc", ".ssh/authorized_keys",
                 ".config/opencode/opencode.json", "Library/LaunchAgents/x.plist"):
        assert risk(path, home) == "guarded", path
    assert risk("notes.txt", home) == "edit" and risk("work/a.txt", home) == "edit"


def test_a_folder_that_the_user_opened_is_a_working_folder_wherever_it_is(home):
    dotfiles, worktree = home / ".config" / "nvim", home / "work" / ".claude" / "worktrees" / "fix"
    for folder in (dotfiles, worktree):
        folder.mkdir(parents=True)
        assert risk("init.lua", folder) == "edit"
    assert risk(".claude/settings.json", worktree) == "guarded"
    assert risk("settings.json", home / "work" / ".claude") == "guarded"
    assert risk("settings.yaml", home / ".jarvis" / "config") == "guarded"


def test_the_worktree_of_a_claude_sub_agent_is_part_of_the_project(home):
    work = home / "work"
    assert risk(".claude/worktrees/agent-1/src/new.py", work) == "edit"
    for path in (".claude/worktrees/agent-1/.claude/settings.json", ".claude/worktrees/agent-1/.git", ".claude/worktrees/x",
                 ".git/.claude/worktrees/x/config"):
        assert risk(path, work) == "guarded", path
    assert risk(work / ".claude" / "worktrees" / "agent-1" / "a.py", home / "work" / "src") == "outside"


def test_the_working_folder_in_another_letter_case(home):
    work, typed = home / "work", home / "WORK"
    same = typed.exists()  # macOS and Windows, but not Linux
    assert risk(work / "a.txt", typed) == ("edit" if same else "outside")
    assert risk(work / "new" / "a.txt", typed) == ("edit" if same else "outside")
    assert risk(home / "notes.txt", typed) == "outside" and risk(work / ".git" / "config", typed) == "guarded"


def test_settings_folders_in_another_place_are_found(home, monkeypatch):
    for name in ("JARVIS_DATA_DIR", "CLAUDE_CONFIG_DIR", "CODEX_HOME"):
        monkeypatch.setenv(name, str(home / "work" / name.lower()))
        assert risk(f"{name.lower()}/settings", home / "work") == "guarded"


@pytest.mark.skipif(os.name == "nt", reason="links need extra rights on Windows")
def test_a_link_does_not_hide_the_real_file(home):
    work = home / "work"
    (home / ".claude").mkdir()
    (work / "plain").symlink_to(home / ".claude")
    (work / "out").symlink_to(home)
    (work / "own").mkdir()
    (work / ".claude").symlink_to(work / "own")
    assert risk("plain/settings.json", work) == "guarded" and risk("out/notes.txt", work) == "outside"
    assert risk(".claude/settings.json", work) == "guarded"


def test_only_an_edit_runs_and_always_covers_one_guarded_file():
    for name in ("outside", "guarded"):
        assert decide("auto", name) == "ask" and decide("bypass", name) == "allow"
        assert decide("auto", name, {"command": "ls"}) == "ask"  # an extra argument does not make it a read-only command
    assert grant_key("Write", {"file_path": "/x/.git/config"}, "guarded") == "Write:/x/.git/config"
    assert grant_key("Write", {"file_path": "/x/a"}, "outside") == "Write"


async def test_always_allow_for_a_tool_does_not_cover_the_settings(harness, home):
    work = home / "work"
    outside, settings = home / "notes.txt", work / ".claude" / "settings.json"
    agent, _, session = harness([call("w1", "write_file", {"path": str(outside), "content": "a"}),
                                 call("w2", "write_file", {"path": str(home / "more.txt"), "content": "b"}),
                                 call("w3", "write_file", {"path": str(settings), "content": "{}"}), say("Done.")])
    events = await run(agent, session, "go", approve="always")
    asked = [(e["id"], e["risk"], e["always"]) for e in events if e["type"] == "approval.request"]
    assert asked == [("w1", "outside", "write_file"), ("w3", "guarded", f"write_file:{settings}")]


def test_saving_or_deleting_a_skill_asks(services):
    tool = next(tool for tool in services.tools("s1") if tool.name == "skill_manage")
    assert decide("auto", tool.risk_of({"action": "save", "name": "x", "command": "ls"}, ToolContext())) == "ask"


# --- agents that run their own tools ---------------------------------------------------


@pytest.mark.parametrize("lean", [False, True])
async def test_claude_changes_are_judged_by_their_path(home, monkeypatch, lean):
    sdk = pytest.importorskip("claude_agent_sdk")
    work, asked = home / "work", []
    calls = [("Write", {"file_path": str(work / "a.txt")}), ("Edit", {"file_path": str(home / "notes.txt")}),
             ("NotebookEdit", {"notebook_path": str(home / "n.ipynb")}), ("Write", {}),
             ("Edit", {"file_path": str(home / ".claude" / "settings.json")}),
             ("Write", {"file_path": str(work / ".claude" / "settings.local.json"), "command": "ls"})]

    class Context:
        tool_use_id = "t1"

    class Client:
        def __init__(self, options):
            self.options = options

        async def connect(self):
            for name, arguments in calls:
                await self.options.can_use_tool(name, arguments, Context())
            raise sdk.CLIConnectionError("stop here")

        async def disconnect(self):
            pass

        interrupt = disconnect

    async def approve(item):
        asked.append(item.risk)
        return False

    monkeypatch.setattr(sdk, "ClaudeSDKClient", Client)
    provider = claude_code.ClaudeCodeProvider(BY_ID["claude"], {"lean": lean})
    request = Request(model="opus", messages=[{"role": "user", "content": [{"type": "text", "text": "go"}]}],
                      cwd=str(work), approve=approve)
    with pytest.raises(Exception):
        async for _ in provider.stream(request):
            pass
    assert asked == ["edit", "outside", "outside", "outside", "guarded", "guarded"]


async def codex_risk(monkeypatch, work, changes=None, update=None, **payload) -> tuple[str, dict]:
    asked = []

    async def approve(item):
        asked.append(item)
        return False

    async def request_approval(calls):
        return {"id": 7, "method": "item/fileChange/requestApproval",
                "params": {"threadId": "t", "turnId": "u", "itemId": "c1", "startedAtMs": 1, **payload}}

    items = [{"method": "item/started", "params": {"threadId": "t", "item": {
        "type": "fileChange", "id": "c1", "status": "inProgress", "changes": changes}}}] if changes else []
    if update:
        items.append({"method": "item/fileChange/patchUpdated", "params": {"threadId": "t", "itemId": "c1", "changes": update}})
    await codex_turn(monkeypatch, [*items, request_approval], cwd=str(work), approve=approve)
    return asked[0].risk, asked[0].input


async def test_codex_changes_are_judged_by_their_paths(home, monkeypatch):
    work = home / "work"

    def change(path, move=None):
        return {"path": str(path), "diff": "", "kind": {"type": "update", "move_path": move and str(move)}}

    assert (await codex_risk(monkeypatch, work, [change(work / "a.txt")]))[0] == "edit"
    found, shown = await codex_risk(monkeypatch, work, [change(work / "a.txt"), change(home / "notes.txt")], reason="why")
    assert found == "outside" and shown == {"reason": "why", "paths": [str(work / "a.txt"), str(home / "notes.txt")]}
    assert (await codex_risk(monkeypatch, work, [change(work / "a.txt", home / "b.txt")]))[0] == "outside"
    assert (await codex_risk(monkeypatch, work, [change(work / "a.txt")], [change(work / ".git" / "config")]))[0] == "guarded"
    assert (await codex_risk(monkeypatch, work, [change(work / "a.txt")], grantRoot=str(home)))[0] == "outside"
    assert (await codex_risk(monkeypatch, work))[0] == "outside"  # Codex did not say which files
    assert (await codex_risk(monkeypatch, work, grantRoot=str(work)))[0] == "outside"


async def test_acp_changes_are_judged_by_their_paths(fake, home):  # noqa: F811
    provider, _, folder = fake
    asked = []

    async def approve(item):
        asked.append((item.risk, item.input["paths"]))
        return False

    inside, settings = folder / "a.txt", folder / ".claude" / "settings.json"
    for path in (inside, folder.parent / "b.txt", settings):
        await _collect(provider, _request(f"write-to {path}", folder, approve=approve))
    assert [found for found, _ in asked] == ["edit", "outside", "guarded"]
    assert asked[0][1] == [str(inside)]


def test_an_acp_change_that_does_not_name_its_files_asks(home):
    work = str(home / "work")
    diff = {"content": [{"type": "diff", "path": str(home / "b.txt"), "newText": "x"}], "locations": [{"path": f"{work}/a.txt"}]}
    assert acp._named_files(diff) == [f"{work}/a.txt", str(home / "b.txt")]
    assert acp._change({"path": "a.txt"}, [], "edit", work)[1] == "outside"  # only the model's own words
    assert acp._change({}, ["a.txt"], "edit", work)[1] == "edit"
    assert acp._change({"filePath": str(home / "b.txt")}, ["a.txt"], "edit", work)[1] == "outside"
    assert acp._change({}, ["a.txt"], "move", work)[1] == "outside" and acp._change({}, ["a.txt", "b.txt"], "move", work)[1] == "edit"
