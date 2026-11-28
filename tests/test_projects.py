import os

import pytest
from click.testing import CliRunner
from fastapi.testclient import TestClient

from jarvis.desktop import WindowApi, _folder_dialog
from jarvis.runtime.projects import ProjectError, describe, git_branch, normal
from jarvis.server.app import create_app
from jarvis.tui.app import JarvisApp, Note, Picker

from .conftest import FakeProvider


def folder(tmp_path, name):
    path = tmp_path / name
    path.mkdir(parents=True)
    return path


@pytest.fixture
def client(services, tmp_path):
    with TestClient(create_app(services, cwd=str(folder(tmp_path, "start")))) as test_client:
        test_client.services = services
        yield test_client


# --- the list of projects ------------------------------------------------------

def test_opened_folders_come_most_recently_used_first(services, tmp_path):
    first, second = folder(tmp_path, "first"), folder(tmp_path, "second")
    services.projects.open(str(first))
    services.projects.open(str(second))
    assert [row["name"] for row in services.projects.list()] == ["second", "first"]
    services.projects.open(str(first))  # opening again moves it to the top
    rows = services.projects.list()
    assert [row["name"] for row in rows] == ["first", "second"]
    assert rows[0] == {"path": normal(first), "name": "first", "chats": 0, "last_used": rows[0]["last_used"],
                       "exists": True, "git_branch": None, "instructions": None, "recent": True}
    assert (services.root / "projects.json").is_file()


def test_the_newest_open_comes_first_when_the_clock_does_not_move(services, tmp_path, monkeypatch):
    first, second = folder(tmp_path, "first"), folder(tmp_path, "second")
    monkeypatch.setattr("jarvis.runtime.projects.time.time", lambda: 1000.0)  # a coarse clock, as on Windows
    services.projects.open(str(first))
    services.projects.open(str(second))
    assert [row["name"] for row in services.projects.list()] == ["second", "first"]
    services.projects.open(str(first))
    assert [row["name"] for row in services.projects.list()] == ["first", "second"]


def test_opening_something_that_is_not_a_folder_fails(services, tmp_path):
    (tmp_path / "file.txt").write_text("x")
    for path in ("", str(tmp_path / "missing"), str(tmp_path / "file.txt")):
        with pytest.raises(ProjectError, match="does not exist"):
            services.projects.open(path)
    assert services.projects.list() == []


def test_a_folder_with_chats_is_a_project_and_side_chats_do_not_count(services, tmp_path):
    work = folder(tmp_path, "work")
    chat = services.store.create_session(cwd=normal(work))
    services.store.create_session(cwd=normal(work))
    side = services.store.fork_session(chat["id"])
    services.store.update_session(side["id"], state={**side["state"], "side_of": chat["id"]})
    rows = services.projects.list()
    assert [(row["name"], row["chats"]) for row in rows] == [("work", 2)]
    assert rows[0]["last_used"] is not None


def test_removing_a_project_keeps_its_chats_and_folder_until_it_is_opened_again(services, tmp_path):
    work = folder(tmp_path, "work")
    services.projects.open(str(work))
    services.store.create_session(cwd=normal(work))
    assert services.projects.remove(str(work)) is True
    assert services.projects.list() == []
    assert work.is_dir() and len(services.store.sessions(cwd=normal(work))) == 1
    services.projects.open(str(work))
    assert [row["chats"] for row in services.projects.list()] == [1]
    assert services.projects.remove(str(tmp_path / "never-opened")) is False


def test_a_folder_that_is_gone_is_listed_as_missing(services, tmp_path):
    work = folder(tmp_path, "work")
    (work / ".git").mkdir()
    (work / ".git" / "HEAD").write_text("ref: refs/heads/main\n")
    services.projects.open(str(work))
    (work / ".git" / "HEAD").unlink()
    (work / ".git").rmdir()
    work.rmdir()
    row = services.projects.list()[0]
    assert row["exists"] is False and row["git_branch"] is None and row["instructions"] is None
    services.projects.touch(str(work))  # a folder that is gone is not marked as used
    assert services.projects.list()[0]["last_used"] == row["last_used"]


def test_a_broken_list_file_is_read_as_empty(services, tmp_path):
    (services.root / "projects.json").write_text("not json")
    assert services.projects.list() == []
    services.projects.open(str(folder(tmp_path, "work")))
    assert [row["name"] for row in services.projects.list()] == ["work"]


def test_git_branch_is_read_from_the_head_file(tmp_path):
    repo = folder(tmp_path, "repo")
    (repo / ".git").mkdir()
    (repo / ".git" / "HEAD").write_text("ref: refs/heads/feature/projects\n")
    assert git_branch(repo) == "feature/projects"
    assert git_branch(folder(tmp_path, "repo/src/deep")) == "feature/projects"  # a folder inside the repository
    (repo / ".git" / "HEAD").write_text("0123456789abcdef0123456789abcdef01234567\n")
    assert git_branch(repo) == "0123456"  # a detached HEAD gives the commit
    worktree = folder(tmp_path, "worktree")
    real = folder(tmp_path, "gitdirs/worktree")
    (real / "HEAD").write_text("ref: refs/heads/side\n")
    (worktree / ".git").write_text("gitdir: ../gitdirs/worktree\n")
    assert git_branch(worktree) == "side"
    assert git_branch(folder(tmp_path, "plain")) is None


def test_the_instruction_file_follows_the_order_jarvis_reads_them_in(tmp_path):
    work = folder(tmp_path, "work")
    assert describe(str(work))["instructions"] is None
    (work / "CLAUDE.md").write_text("x")
    assert describe(str(work))["instructions"] == "CLAUDE.md"
    (work / "AGENTS.md").write_text("x")
    assert describe(str(work))["instructions"] == "AGENTS.md"
    (work / "JARVIS.md").write_text("x")
    assert describe(str(work))["instructions"] == "JARVIS.md"


# --- the web API ---------------------------------------------------------------

def test_projects_api_opens_lists_and_removes(client, tmp_path):
    work = folder(tmp_path, "work")
    (work / "JARVIS.md").write_text("Be brief.")
    opened = client.post("/api/projects", json={"path": str(work)})
    assert opened.status_code == 200
    assert opened.json()["name"] == "work" and opened.json()["instructions"] == "JARVIS.md"
    listed = client.get("/api/projects").json()["projects"]
    assert [row["path"] for row in listed] == [normal(work)]
    assert set(listed[0]) == {"path", "name", "chats", "last_used", "exists", "git_branch", "instructions", "recent"}
    assert client.delete("/api/projects", params={"path": str(work)}).json() == {"ok": True}
    assert client.get("/api/projects").json() == {"projects": []}
    assert work.is_dir()


def test_opening_a_missing_folder_is_a_plain_400(client, tmp_path):
    for body in ({"path": str(tmp_path / "missing")}, {}):
        response = client.post("/api/projects", json=body)
        assert response.status_code == 400 and response.json()["detail"] == "That folder does not exist."


def test_a_chat_started_in_a_project_marks_it_used_and_the_list_filters_by_project(client, tmp_path):
    one, two = folder(tmp_path, "one"), folder(tmp_path, "two")
    client.post("/api/projects", json={"path": str(one)})
    first = client.post("/api/sessions", json={"cwd": str(one)}).json()
    client.post("/api/sessions", json={"cwd": str(two)})
    client.post("/api/sessions", json={"cwd": str(two)})
    assert [(row["name"], row["chats"]) for row in client.get("/api/projects").json()["projects"]] == [("two", 2), ("one", 1)]
    only_one = client.get("/api/sessions", params={"project": str(one)}).json()["sessions"]
    assert [session["id"] for session in only_one] == [first["id"]]
    assert len(client.get("/api/sessions", params={"project": str(two)}).json()["sessions"]) == 2
    assert len(client.get("/api/sessions").json()["sessions"]) == 3


def test_folder_browser_lists_visible_folders_only(client, tmp_path):
    browse = folder(tmp_path, "browse")
    for name in ("b", "A", "c", ".hidden"):
        (browse / name).mkdir()
    (browse / "notes.txt").write_text("secret words")
    body = client.get("/api/fs/dirs", params={"path": str(browse)}).json()
    assert body["path"] == normal(browse) and body["parent"] == normal(tmp_path)
    assert body["dirs"] == [{"name": name, "path": str(browse.resolve() / name)} for name in ("A", "b", "c")]
    assert "notes.txt" not in str(body) and "secret words" not in str(body)


def test_folder_browser_starts_at_home(client, tmp_path, monkeypatch):
    home = folder(tmp_path, "home")
    (home / "Code").mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    body = client.get("/api/fs/dirs").json()
    assert body["path"] == normal(home) and body["home"] == str(home)
    assert [entry["name"] for entry in body["dirs"]] == ["Code"]


def test_folder_browser_refuses_what_is_not_a_folder(client, tmp_path):
    (tmp_path / "file.txt").write_text("x")
    for path in (tmp_path / "missing", tmp_path / "file.txt"):
        assert client.get("/api/fs/dirs", params={"path": str(path)}).status_code == 400


@pytest.mark.skipif(os.name == "nt" or (hasattr(os, "geteuid") and os.geteuid() == 0),
                    reason="needs POSIX permissions and a user that is not root")
def test_folder_browser_reports_a_folder_the_user_may_not_read(client, tmp_path):
    locked = folder(tmp_path, "locked")
    locked.chmod(0)
    try:
        response = client.get("/api/fs/dirs", params={"path": str(locked)})
    finally:
        locked.chmod(0o755)
    assert response.status_code == 403 and "permission" in response.json()["detail"]


def test_other_sites_may_not_read_folders_or_projects(client, tmp_path):
    evil = {"origin": "https://evil.example"}
    assert client.get("/api/fs/dirs", params={"path": str(tmp_path)}, headers=evil).status_code == 403
    assert client.get("/api/projects", headers=evil).status_code == 403
    assert client.post("/api/projects", json={"path": str(tmp_path)}, headers=evil).status_code == 403
    assert client.get("/api/fs/dirs", params={"path": str(tmp_path)},
                      headers={"origin": "http://localhost:5173"}).status_code == 200
    assert client.get("/api/fs/dirs", params={"path": str(tmp_path)}).status_code == 200


# --- the terminal UI -----------------------------------------------------------

def tui(services, cwd):
    """The terminal UI with the scripted provider, so nothing looks for a real model."""
    services.settings.set_provider("fake", base_url="http://fake")
    services.registry._cache["fake"] = (services.settings.provider("fake"), FakeProvider([]))
    services.settings.set_chat(provider="fake", model="fake-model")
    return JarvisApp(services, cwd=str(cwd))


async def test_starting_the_terminal_ui_marks_the_folder_and_shows_its_branch(services, tmp_path):
    work = folder(tmp_path, "work")
    (work / ".git").mkdir()
    (work / ".git" / "HEAD").write_text("ref: refs/heads/main\n")
    app = tui(services, work)
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        welcome = str(app.transcript.children[0].render())
        assert "work" in welcome and "on main" in welcome
    assert [row["name"] for row in services.projects.list()] == ["work"]


async def test_project_command_with_a_path_starts_a_new_chat_there(services, tmp_path):
    start, other = folder(tmp_path, "start"), folder(tmp_path, "other")
    app = tui(services, start)
    async with app.run_test(size=(100, 30)) as pilot:
        app.session_id = "old"
        await app.command(f"/project {other}")
        await pilot.pause()
        assert app.cwd == normal(other) and app.session_id is None
        assert "other" in str(app.transcript.children[0].render())
        await app.command(f"/project {tmp_path / 'missing'}")
        await pilot.pause()
        assert app.cwd == normal(other) and isinstance(app.transcript.children[-1], Note)
    assert services.projects.list()[0]["name"] == "other"


async def test_project_picker_lists_projects_and_opens_the_chosen_one(services, tmp_path):
    start, other = folder(tmp_path, "start"), folder(tmp_path, "other")
    services.projects.open(str(other))
    app = tui(services, start)
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        await app.command("/project")
        await pilot.pause()
        assert isinstance(app.screen, Picker)
        assert [row[0] for row in app.screen.rows] == ["start", "other"]
        assert "0 chats" in app.screen.rows[1][2]
        await pilot.press("down", "enter")
        await pilot.pause(0.1)
        assert app.cwd == normal(other)


# --- the command line ----------------------------------------------------------

def test_projects_command_lists_the_projects(services, tmp_path):
    from jarvis.cli import main
    assert "There are no projects yet" in CliRunner().invoke(main, ["projects"]).output
    work = folder(tmp_path, "work")
    services.projects.open(str(work))
    services.store.create_session(cwd=normal(work))
    output = CliRunner().invoke(main, ["projects"]).output
    assert "work" in output and "1 chat " in output and normal(work) in output


def test_cwd_option_runs_a_prompt_in_that_folder(services, tmp_path, monkeypatch):
    import jarvis.cli as cli
    monkeypatch.chdir(tmp_path)  # puts the current folder back after the test
    work = folder(tmp_path, "work")
    seen = []

    async def once(text, model, mode, effort):
        seen.append((text, os.getcwd()))
        return 0

    monkeypatch.setattr(cli, "_once", once)
    result = CliRunner().invoke(cli.main, ["-C", str(work), "-p", "hello"])
    assert result.exit_code == 0 and seen == [("hello", normal(work))]
    assert CliRunner().invoke(cli.main, ["--cwd", str(tmp_path / "missing"), "-p", "x"]).exit_code == 2


# --- the desktop window --------------------------------------------------------

class FakeWindow:
    def __init__(self, answer):
        self.answer, self.asked = answer, []

    def create_file_dialog(self, dialog_type):
        self.asked.append(dialog_type)
        return self.answer


def test_pick_folder_returns_the_chosen_folder_or_none():
    api = WindowApi(20)
    assert api.pick_folder() is None  # before the window exists
    api._window = FakeWindow(("/chosen/folder",))
    assert api.pick_folder() == "/chosen/folder" and api._window.asked == [20]
    api._window = FakeWindow(None)
    assert api.pick_folder() is None
    api._window = FakeWindow("/as/text")
    assert api.pick_folder() == "/as/text"
    # pywebview gives the page every public method, so these must be the only ones (open_page takes local pages only).
    assert [name for name in dir(api) if not name.startswith("_")] == [
        "browser_go", "browser_hide", "browser_info", "browser_open", "browser_place", "browser_state",
        "cookie_clear", "cookie_import", "cookie_sites", "cookie_sources", "open_in_browser", "open_page",
        "pick_folder", "save_file"]


def test_folder_dialog_constant_matches_the_installed_pywebview():
    webview = pytest.importorskip("webview")
    assert _folder_dialog(webview) == int(webview.FileDialog.FOLDER)

    class Old:
        FOLDER_DIALOG = 20

    assert _folder_dialog(Old) == 20
