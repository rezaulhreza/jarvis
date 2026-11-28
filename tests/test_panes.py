"""The server parts of the right-hand panes (Files, Terminal) and of sessions a chat starts."""

import os

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from jarvis.desktop import WindowApi, local_page
from jarvis.server.app import create_app

from .conftest import FakeProvider

posix_only = pytest.mark.skipif(os.name == "nt", reason="the terminal needs a POSIX pseudo-terminal")


@pytest.fixture
def work(tmp_path):
    folder = tmp_path / "work"
    (folder / "src").mkdir(parents=True)
    (folder / "src" / "main.py").write_bytes(b"print('hi')\n")  # exact bytes: write_text writes \r\n on Windows
    (folder / "README.md").write_text("# Demo\n")
    (folder / ".git").mkdir()
    (folder / "logo.bin").write_bytes(b"\x89PNG\x00\x00data")
    (tmp_path / "secret.txt").write_text("not for the pane")
    return folder


def make_client(services, work, client=("127.0.0.1", 50000)):
    services.settings.set_provider("fake", base_url="http://fake")
    services.settings.set_chat(provider="fake", model="fake-model")
    services.registry._cache["fake"] = (services.settings.provider("fake"), FakeProvider([]))
    return TestClient(create_app(services, cwd=str(work)), client=client)


def test_the_file_tree_lists_a_known_folder_with_folders_first(services, work):
    with make_client(services, work) as client:
        body = client.get("/api/fs/tree", params={"root": str(work)}).json()
        assert [entry["name"] for entry in body["entries"]] == ["src", "logo.bin", "README.md"]  # no .git
        assert body["entries"][0]["dir"] and body["root"] == str(work.resolve())
        inner = client.get("/api/fs/tree", params={"root": str(work), "path": "src"}).json()
        assert inner["path"] == "src" and inner["entries"][0]["path"] == os.path.join("src", "main.py")


def test_the_file_viewer_reads_text_and_reports_binary_files(services, work):
    with make_client(services, work) as client:
        text = client.get("/api/fs/read", params={"root": str(work), "path": "src/main.py"}).json()
        assert text["text"] == "print('hi')\n" and not text["binary"] and not text["truncated"]
        binary = client.get("/api/fs/read", params={"root": str(work), "path": "logo.bin"}).json()
        assert binary["binary"] and binary["text"] == ""


def test_the_files_pane_stays_inside_known_folders(services, work):
    with make_client(services, work) as client:
        assert client.get("/api/fs/read", params={"root": str(work), "path": "../secret.txt"}).status_code == 404
        assert client.get("/api/fs/tree", params={"root": str(work.parent)}).status_code == 404  # not a known folder
        assert client.get("/api/fs/read", params={"root": str(work.parent), "path": "secret.txt"}).status_code == 404
        (work / "out").symlink_to(work.parent)
        assert client.get("/api/fs/read", params={"root": str(work), "path": "out/secret.txt"}).status_code == 404
        refused = client.get("/api/fs/tree", params={"root": str(work)}, headers={"origin": "https://evil.example"})
        assert refused.status_code == 403


def test_a_project_folder_is_a_known_folder(services, work, tmp_path):
    other = tmp_path / "other"
    other.mkdir()
    (other / "notes.txt").write_text("hello")
    with make_client(services, work) as client:
        assert client.get("/api/fs/tree", params={"root": str(other)}).status_code == 404
        client.post("/api/projects", json={"path": str(other)})
        assert client.get("/api/fs/read", params={"root": str(other), "path": "notes.txt"}).json()["text"] == "hello"


def _read_until(socket, text, limit=200):
    seen = ""
    for _ in range(limit):
        message = socket.receive_json()
        if message["type"] == "exit":
            break
        seen += message.get("data", "")
        if text in seen:
            return seen
    raise AssertionError(f"{text!r} not in terminal output: {seen!r}")


@posix_only
def test_the_terminal_runs_a_shell_in_the_folder(services, work, monkeypatch):
    monkeypatch.setenv("SHELL", "/bin/sh")
    with make_client(services, work) as client, client.websocket_connect(f"/ws/terminal?cwd={work}") as socket:
        socket.send_json({"type": "resize", "cols": 100, "rows": 30})
        socket.send_json({"type": "input", "data": "pwd; echo done-$((40+2))\n"})
        output = _read_until(socket, "done-42")
        assert str(work.resolve()) in output or work.name in output
        socket.send_json({"type": "input", "data": "exit\n"})


@posix_only
def test_the_terminal_refuses_other_machines_and_other_sites(services, work):
    with make_client(services, work, client=("192.168.1.20", 50000)) as client:
        with pytest.raises(WebSocketDisconnect) as refused, client.websocket_connect("/ws/terminal") as socket:
            socket.receive_json()
        assert refused.value.code == 1008
    with make_client(services, work) as client:
        with pytest.raises(WebSocketDisconnect) as refused, client.websocket_connect(
                "/ws/terminal", headers={"origin": "https://evil.example"}) as socket:
            socket.receive_json()
        assert refused.value.code == 1008


def test_started_sessions_show_under_their_chat_and_go_with_it(services, work):
    store = services.store
    with make_client(services, work) as client:
        parent = client.post("/api/sessions", json={}).json()
        child = store.create_session(cwd=str(work))
        store.update_session(child["id"], title="Review", state={"parent": parent["id"], "run": "done"})
        store.update_session(parent["id"], state={"children": [child["id"]]})
        listed = client.get("/api/sessions").json()["sessions"]
        assert [row["id"] for row in listed] == [parent["id"]]  # the started session is not a row of its own
        assert listed[0]["children"] == [child["id"]]
        row = client.get(f"/api/sessions/{child['id']}").json()["session"]
        assert row["parent"] == parent["id"] and row["run"] == "done"
        assert client.post(f"/api/sessions/{child['id']}/stop").json() == {"ok": False}  # nothing runs
        client.delete(f"/api/sessions/{parent['id']}")
        assert store.session(child["id"]) is None


def test_deleting_a_started_session_takes_it_off_its_chat(services, work):
    store = services.store
    with make_client(services, work) as client:
        parent = client.post("/api/sessions", json={}).json()
        child = store.create_session(cwd=str(work))
        store.update_session(child["id"], state={"parent": parent["id"]})
        store.update_session(parent["id"], state={"children": [child["id"]]})
        client.delete(f"/api/sessions/{child['id']}")
        assert store.session(parent["id"])["state"]["children"] == []


def test_the_desktop_window_opens_web_pages_only():
    opened = []
    api = WindowApi(0, type("Webview", (), {"create_window": staticmethod(lambda *a, **k: opened.append(a[1]))}))
    assert local_page("http://localhost:3000/a") and local_page("https://127.0.0.1:8443") and local_page("http://[::1]:80")
    assert not local_page("https://example.com") and not local_page("file:///etc/passwd")
    assert not local_page("http://localhost.example.com") and not local_page("javascript:alert(1)")
    assert api.open_page("http://localhost:5173/") and api.open_page("https://example.com/a")
    assert not api.open_page("file:///etc/passwd") and not api.open_page("javascript:alert(1)")
    assert opened == ["http://localhost:5173/", "https://example.com/a"]


def test_the_desktop_window_saves_artifacts_and_opens_local_pages_outside(tmp_path, monkeypatch):
    opened = []
    monkeypatch.setattr("webbrowser.open", lambda url: opened.append(url) or True)
    target = tmp_path / "chosen.html"
    window = type("Window", (), {"create_file_dialog": lambda self, kind, save_filename="": (str(target),)})()
    api = WindowApi(0, None, save_dialog=30)
    assert api.save_file("page.html", "<p>hi</p>") is None  # no window yet
    api._window = window
    assert api.save_file("../page.html", "<p>hi</p>") == str(target) and target.read_text() == "<p>hi</p>"
    assert api.open_in_browser("http://127.0.0.1:7777/api/sessions/a/artifacts/page/1")
    assert not api.open_in_browser("https://example.com") and opened == ["http://127.0.0.1:7777/api/sessions/a/artifacts/page/1"]


def test_the_info_panel_shows_folder_context_and_connectors(services, work):
    with make_client(services, work) as client:
        chat = client.post("/api/sessions", json={}).json()
        services.store.update_session(chat["id"], state={"context": {"used": 9000, "window": 32000}})
        body = client.get("/api/info", params={"session": chat["id"]}).json()
        assert body["folder"] == chat["cwd"] and body["context"]["window"] == 32000 and body["context"]["measured"]
        parts = body["context"]["parts"]
        assert parts["system"] > 0 and parts["tools"] > 0
        assert sum(parts.values()) == 9000 or parts["messages"] == 0
        assert body["connectors"] == []
        assert client.get("/api/info", headers={"origin": "https://evil.example"}).status_code == 403
