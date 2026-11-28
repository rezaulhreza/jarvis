import pytest
from fastapi.testclient import TestClient

from jarvis import __version__
from jarvis.server.app import _origin_allowed, create_app

from .conftest import FakeProvider, call, say


@pytest.fixture
def client(services, tmp_path):
    work = tmp_path / "work"
    work.mkdir()
    services.settings.set_provider("fake", base_url="http://fake")
    services.settings.set_chat(provider="fake", model="fake-model")
    with TestClient(create_app(services, cwd=str(work))) as test_client:
        test_client.services = services
        yield test_client


def script(client, steps):
    provider = FakeProvider(steps)
    client.services.registry._cache["fake"] = (client.services.settings.provider("fake"), provider)
    return provider


def collect(socket, until="turn.end"):
    events = []
    while True:
        event = socket.receive_json()
        events.append(event)
        if event["type"] == until:
            return events


def test_state_lists_local_providers_first_and_hides_keys(client):
    client.put("/api/providers/openai", json={"api_key": "sk-secret-value"})
    state = client.get("/api/state").json()
    assert state["version"] == __version__
    assert [p["id"] for p in state["providers"]][:3] == ["ollama", "lmstudio", "llamacpp"]
    openai = next(p for p in state["providers"] if p["id"] == "openai")
    assert openai["key_source"] == "settings" and "sk-secret-value" not in str(state)


def test_chat_over_websocket_creates_a_session_and_streams(client):
    script(client, [say("Hello.")])
    with client.websocket_connect("/ws") as socket:
        socket.send_json({"type": "send", "content": [{"type": "text", "text": "hi there"}]})
        events = collect(socket)
    kinds = [e["type"] for e in events]
    assert kinds[0] == "session" and "text.delta" in kinds and events[-1]["reason"] == "end"
    session_id = events[0]["session"]["id"]
    saved = client.get(f"/api/sessions/{session_id}").json()
    assert saved["session"]["title"] == "hi there"
    assert [m["role"] for m in saved["messages"]] == ["user", "assistant"]
    assert client.get("/api/sessions", params={"q": "hello"}).json()["sessions"][0]["id"] == session_id


def test_approval_round_trip_over_websocket(client, tmp_path):
    script(client, [call("t1", "bash", {"command": "echo x> made.txt"}), say("Written.")])
    with client.websocket_connect("/ws") as socket:
        socket.send_json({"type": "send", "content": [{"type": "text", "text": "write it"}]})
        events = collect(socket, until="approval.request")
        socket.send_json({"type": "approve", "session_id": events[-1]["session_id"], "id": events[-1]["id"], "decision": "once"})
        collect(socket)
    assert (tmp_path / "work" / "made.txt").read_text().strip() == "x"


def test_empty_message_is_refused(client):
    with client.websocket_connect("/ws") as socket:
        socket.send_json({"type": "send", "content": [{"type": "text", "text": "   "}]})
        assert socket.receive_json()["type"] == "error"


def test_requests_from_other_sites_are_refused(client):
    assert client.put("/api/chat", json={"effort": "low"}, headers={"Origin": "https://evil.example"}).status_code == 403
    assert client.put("/api/chat", json={"effort": "low"}, headers={"Origin": "http://localhost:3000"}).status_code == 200
    with pytest.raises(Exception):
        with client.websocket_connect("/ws", headers={"Origin": "https://evil.example"}):
            pass
    assert _origin_allowed(None, "127.0.0.1:7777") and not _origin_allowed("https://evil.example", "127.0.0.1:7777")


def test_settings_validation_and_memory(client):
    assert client.put("/api/chat", json={"permission_mode": "yolo"}).status_code == 400
    assert client.put("/api/chat", json={"permission_mode": "bypass"}).json()["permission_mode"] == "bypass"
    assert client.put("/api/memory", json={"user": "- Likes tea"}).json()["user"] == "- Likes tea"
    assert client.put("/api/memory", json={"user": "x" * 5000}).status_code == 400


def test_attachment_becomes_a_document_block_and_binary_is_refused(client):
    ok = client.post("/api/attachments", files={"file": ("notes.md", b"# Title\n\nBody text", "text/markdown")})
    assert ok.json()["type"] == "document" and "Body text" in ok.json()["text"]
    refused = client.post("/api/attachments", files={"file": ("a.zip", b"PK\x03\x04\x00\x00", "application/zip")})
    assert refused.status_code == 400 and "in a chat" in refused.json()["detail"]
    assert "indexed" not in refused.json()["detail"] and "add the folder" not in refused.json()["detail"]
    binary = client.post("/api/attachments", files={"file": ("blob", b"\x00\x01\x02", "application/octet-stream")})
    assert binary.status_code == 400 and "in a chat" in binary.json()["detail"]


def test_generated_files_cannot_escape_their_folder(client):
    assert client.get("/api/files", params={"path": "/etc/hosts"}).status_code == 404


def test_voice_without_a_model_gives_a_clear_error(client):
    response = client.post("/api/voice/speak", json={"text": "hello"})
    assert response.status_code == 400 and "voice.tts" in response.json()["detail"]


def test_skills_can_be_saved_listed_and_deleted(client):
    assert client.put("/api/skills/Bad Name", json={"description": "x", "body": "y"}).status_code == 400
    saved = client.put("/api/skills/deploy-site", json={"description": "Deploy the site", "body": "1. Build\n2. Upload"}).json()
    own = [skill for skill in saved["skills"] if skill["own"]]  # bundled skills are listed too
    assert own == [{"name": "deploy-site", "description": "Deploy the site", "body": "1. Build\n2. Upload", "own": True}]
    assert client.delete("/api/skills/deploy-site").json()["ok"]
    assert not [skill for skill in client.get("/api/skills").json()["skills"] if skill["own"]]


def test_connector_settings_never_return_secret_values(client):
    body = {"url": "http://127.0.0.1:9/mcp", "headers": {"Authorization": "Bearer secret-value"}, "enabled": False}
    listed = client.put("/api/connectors/remote", json=body).json()
    assert listed["connectors"][0]["headers"] == ["Authorization"] and "secret-value" not in str(listed)
    kept = client.put("/api/connectors/remote", json={"url": "http://127.0.0.1:9/mcp", "enabled": False}).json()
    assert kept["connectors"][0]["headers"] == ["Authorization"]
    assert client.delete("/api/connectors/remote").json()["connectors"] == []


def test_fork_endpoint(client):
    script(client, [say("Hello.")])
    with client.websocket_connect("/ws") as socket:
        socket.send_json({"type": "send", "content": [{"type": "text", "text": "hi"}]})
        session_id = collect(socket)[0]["session"]["id"]
    copy = client.post(f"/api/sessions/{session_id}/fork").json()
    assert copy["id"] != session_id and copy["title"].startswith("Side:") and copy["side_of"] == session_id
    assert client.get(f"/api/sessions/{copy['id']}").json()["messages"] == []  # the copy itself is not shown
    assert client.post("/api/sessions/nope/fork").status_code == 404
    assert client.post(f"/api/sessions/{session_id}/fork").json()["id"] == copy["id"]  # one side chat per chat
    listed = [row["id"] for row in client.get("/api/sessions").json()["sessions"]]
    assert session_id in listed and copy["id"] not in listed
    assert client.delete(f"/api/sessions/{session_id}").json()["ok"]
    assert client.get(f"/api/sessions/{copy['id']}").status_code == 404  # the side chat goes with its chat


def test_side_chat_shows_only_its_own_messages_and_the_model_gets_the_copy(client):
    script(client, [say("Main answer.")])
    with client.websocket_connect("/ws") as socket:
        socket.send_json({"type": "send", "content": [{"type": "text", "text": "main question"}]})
        session_id = collect(socket)[0]["session"]["id"]
    side = client.post(f"/api/sessions/{session_id}/fork").json()
    copied = client.services.store.messages(side["id"])
    assert client.services.store.session(side["id"])["state"]["fork_after"] == copied[-1]["id"]
    # Only the copy: the side chat is not shown under its chat yet.
    parent = next(row for row in client.get("/api/sessions").json()["sessions"] if row["id"] == session_id)
    assert parent["side"] is None
    assert client.get(f"/api/sessions/{session_id}").json()["session"]["side"] is None

    provider = script(client, [say("Side answer.")])
    with client.websocket_connect("/ws") as socket:
        socket.send_json({"type": "send", "session_id": side["id"], "content": [{"type": "text", "text": "side question"}]})
        collect(socket)
    sent = [block["text"] for message in provider.requests[0].messages for block in message["content"] if block.get("text")]
    assert "main question" in sent and "Main answer." in sent and "side question" in sent  # the model has the context
    shown = client.get(f"/api/sessions/{side['id']}").json()["messages"]
    assert [m["role"] for m in shown] == ["user", "assistant"] and shown[0]["content"][0]["text"] == "side question"
    parent = next(row for row in client.get("/api/sessions").json()["sessions"] if row["id"] == session_id)
    assert parent["side"] == side["id"]
    assert client.post(f"/api/sessions/{session_id}/fork").json()["id"] == side["id"]  # reopening finds the same one
    main = client.get(f"/api/sessions/{session_id}").json()["messages"]
    assert [m["content"][0]["text"] for m in main if m["role"] == "user"] == ["main question"]


def test_seen_state_is_kept_on_the_server(client):
    script(client, [say("Done.")])
    with client.websocket_connect("/ws") as socket:
        socket.send_json({"type": "send", "content": [{"type": "text", "text": "hi"}]})
        events = collect(socket)
        session_id = events[0]["session"]["id"]
    row = client.get(f"/api/sessions/{session_id}").json()["session"]
    assert row["ended"] == "end" and row["finished_at"] > row["seen_at"] == 0  # news the user has not seen
    assert client.patch(f"/api/sessions/{session_id}", json={"unread": True}).json()["unread"] is True
    seen = client.post(f"/api/sessions/{session_id}/seen").json()
    assert seen["seen_at"] >= seen["finished_at"] and seen["unread"] is False
    listed = next(r for r in client.get("/api/sessions").json()["sessions"] if r["id"] == session_id)
    assert listed["seen_at"] == seen["seen_at"] and listed["updated_at"] == row["updated_at"]  # seeing does not move it
    assert client.post("/api/sessions/nope/seen").status_code == 404

    script(client, [RuntimeError("boom")])
    with client.websocket_connect("/ws") as socket:
        socket.send_json({"type": "send", "session_id": session_id, "content": [{"type": "text", "text": "again"}]})
        collect(socket)
    row = client.get(f"/api/sessions/{session_id}").json()["session"]
    assert row["ended"] == "error" and row["finished_at"] > row["seen_at"]


def test_seen_columns_are_added_to_an_old_database(tmp_path):
    import sqlite3

    from jarvis.runtime.store import Store
    path = tmp_path / "old.db"
    db = sqlite3.connect(path)
    db.execute("CREATE TABLE sessions (id TEXT PRIMARY KEY, title TEXT NOT NULL DEFAULT '', created_at REAL NOT NULL, "
               "updated_at REAL NOT NULL, provider TEXT, model TEXT, cwd TEXT NOT NULL DEFAULT '', state TEXT NOT NULL DEFAULT '{}')")
    db.execute("INSERT INTO sessions (id, created_at, updated_at) VALUES ('old', 1, 1)")
    db.commit()
    db.close()
    session = Store(path).session("old")
    assert session["finished_at"] == 0 and session["seen_at"] == 0 and session["ended"] is None  # no dot for old chats


def test_undo_endpoint_restores_files_and_refuses_during_a_turn(client, tmp_path):
    import threading
    target = tmp_path / "work" / "u.txt"
    target.write_text("before")
    script(client, [call("t0", "read_file", {"path": "u.txt"}), call("t1", "write_file", {"path": "u.txt", "content": "after"}),
                    say("Done.")])
    with client.websocket_connect("/ws") as socket:
        socket.send_json({"type": "send", "content": [{"type": "text", "text": "write"}]})
        session_id = collect(socket)[0]["session"]["id"]
    assert target.read_text() == "after"
    result = client.post(f"/api/sessions/{session_id}/undo").json()
    assert target.read_text() == "before" and result["restored"] == [str(target.resolve())]
    assert set(result) == {"restored", "deleted", "skipped", "message"}
    assert client.post("/api/sessions/nope/undo").status_code == 404

    gate = threading.Event()

    async def hold(_request):
        import asyncio
        while not gate.is_set():
            await asyncio.sleep(0.01)

    script(client, [[hold, *say("Late.")]])
    with client.websocket_connect("/ws") as socket:
        socket.send_json({"type": "send", "session_id": session_id, "content": [{"type": "text", "text": "wait"}]})
        socket.receive_json()
        assert client.post(f"/api/sessions/{session_id}/undo").status_code == 409
        gate.set()
        collect(socket)


def test_route_settings_must_name_a_known_provider(client):
    assert client.put("/api/chat", json={"vision": "nope/model"}).status_code == 400
    assert "no provider called nope" in client.put("/api/chat", json={"fast": "nope"}).json()["detail"]
    assert client.put("/api/chat", json={"fallbacks": ["ollama/qwen3", "bad/x"]}).status_code == 400
    assert client.put("/api/chat", json={"fallbacks": "ollama/qwen3"}).status_code == 400
    saved = client.put("/api/chat", json={"vision": "ollama/llava", "fast": "", "fallbacks": ["openai"]}).json()
    assert saved["vision"] == "ollama/llava" and saved["fallbacks"] == ["openai"]
    assert client.put("/api/settings/voice", json={"stt": "nope/whisper"}).status_code == 400
    assert client.put("/api/settings/media", json={"image": 5}).status_code == 400
    assert client.put("/api/settings/knowledge", json={"embeddings": "ollama/nomic-embed-text"}).status_code == 200
    assert client.put("/api/settings/voice", json={"tts": "", "voice": "any name"}).status_code == 200


def test_provider_rows_carry_lean_and_acp(client):
    client.services.settings.set_provider("claude", lean=False)
    client.services.settings.set_provider("myagent", acp=["my-agent", "acp"])
    rows = {row["id"]: row for row in client.get("/api/state").json()["providers"]}
    assert rows["claude"]["lean"] is False and rows["chatgpt"]["lean"] is None
    assert rows["myagent"]["acp"] is True and rows["ollama"]["acp"] is False


def test_send_can_start_a_chat_in_another_folder(client, tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    script(client, [say("Hi.")])
    with client.websocket_connect("/ws") as socket:
        socket.send_json({"type": "send", "cwd": str(tmp_path / "missing"), "content": [{"type": "text", "text": "hi"}]})
        assert socket.receive_json() == {"type": "error", "message": "That folder does not exist.", "request_id": None}
        socket.send_json({"type": "send", "cwd": str(project), "content": [{"type": "text", "text": "hi"}]})
        session = collect(socket)[0]["session"]
    assert session["cwd"] == str(project.resolve())
    assert str(project.resolve()) in [row["path"] for row in client.services.projects.list()]


def test_computer_settings_keep_their_types_and_reach_the_next_turn(client):
    sections = client.get("/api/state").json()["sections"]
    assert sections["computer"] == {"enabled": False, "pointer": True, "max_actions": 60}
    saved = client.put("/api/settings/computer", json={"enabled": True, "pointer": False, "max_actions": 120}).json()
    assert saved == {"enabled": True, "pointer": False, "max_actions": 120}
    assert client.services.settings.section("computer") == {"enabled": True, "pointer": False, "max_actions": 120}
    assert "computer" in [tool.name for tool in client.services.tools()]  # read again for every turn
    assert client.put("/api/settings/computer", json={"enabled": "yes"}).status_code == 400
    assert client.put("/api/settings/computer", json={"max_actions": 0}).status_code == 400
    assert client.put("/api/settings/computer", json={"max_actions": 501}).status_code == 400
    assert "whole number" in client.put("/api/settings/computer", json={"max_actions": "10"}).json()["detail"]
    assert client.put("/api/settings/computer", json={"max_actions": True}).status_code == 400
    assert client.put("/api/settings/computer", json={"enabled": False, "max_actions": None}).json()["max_actions"] == 60
    assert "computer" not in [tool.name for tool in client.services.tools()]


def test_builtin_connectors_show_telegram_and_google_without_secrets(client, monkeypatch):
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    monkeypatch.setattr("jarvis.integrations.google.shutil.which", lambda name: None)
    rows = {row["id"]: row for row in client.get("/api/connectors/builtin").json()["connectors"]}
    assert rows["telegram"]["state"] == "off" and rows["telegram"]["command"] == "jarvis telegram setup"
    assert list(rows) == ["telegram", "google_workspace"]
    google = rows["google_workspace"]
    assert google["state"] == "off" and "not installed" in google["message"]
    assert google["label"] == "Google Workspace" and google["services"] == []
    assert google["command"] == "jarvis google setup" and google["guide"].endswith("docs/google.md")

    client.services.settings.set_section("telegram", {"token": "123:secret-token", "allowed_users": [42]})
    response = client.get("/api/connectors/builtin")
    telegram = {row["id"]: row for row in response.json()["connectors"]}["telegram"]
    assert telegram["state"] == "ready" and telegram["command"] == "jarvis telegram run"
    assert "secret-token" not in response.text


@pytest.mark.parametrize(("found", "state", "command"), [
    ("ready", "ready", "jarvis google status"), ("expired", "attention", "jarvis google setup"),
    ("not_signed_in", "attention", "jarvis google setup")])
def test_the_google_workspace_row_follows_the_sign_in(client, monkeypatch, found, state, command):
    from jarvis.integrations.google import GoogleState
    monkeypatch.setattr("jarvis.integrations.google.google_state",
                        lambda timeout=60: GoogleState(found, "A message.", "gws", ("Gmail", "Drive"), "private output"))
    response = client.get("/api/connectors/builtin")
    row = {row["id"]: row for row in response.json()["connectors"]}["google_workspace"]
    assert (row["state"], row["command"], row["services"]) == (state, command, ["Gmail", "Drive"])
    assert "private output" not in response.text
