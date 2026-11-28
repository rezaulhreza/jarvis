"""The chat list: pins, unread marks, sections, archive, forks, pull request links and the schema upgrade."""

from __future__ import annotations

import json
import sqlite3

import pytest

from jarvis.runtime.projects import normal
from jarvis.runtime.store import Store, pull_requests_in

from .test_server import client  # noqa: F401  (the web API fixture)


def text(value: str) -> list[dict]:
    return [{"type": "text", "text": value}]


def test_an_old_database_is_upgraded_and_keeps_its_data(tmp_path):
    path = tmp_path / "old.db"
    old = sqlite3.connect(path)
    old.executescript("""
        CREATE TABLE sessions (
            id TEXT PRIMARY KEY, title TEXT NOT NULL DEFAULT '', created_at REAL NOT NULL, updated_at REAL NOT NULL,
            provider TEXT, model TEXT, cwd TEXT NOT NULL DEFAULT '', state TEXT NOT NULL DEFAULT '{}'
        );
        CREATE TABLE messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
            role TEXT NOT NULL, content TEXT NOT NULL, meta TEXT NOT NULL DEFAULT '{}', created_at REAL NOT NULL
        );
    """)
    old.execute("INSERT INTO sessions (id, title, created_at, updated_at) VALUES ('abc', 'Old chat', 1, 2)")
    old.execute("INSERT INTO messages (session_id, role, content, created_at) VALUES ('abc', 'assistant', ?, 2)",
                (json.dumps(text("Opened https://github.com/acme/app/pull/7.")),))
    old.commit()
    old.close()

    for _ in range(2):  # the second start finds nothing left to do
        store = Store(path)
        chat = store.session("abc")
        assert chat is not None and chat["title"] == "Old chat" and chat["updated_at"] == 2
        assert (chat["pinned"], chat["unread"], chat["archived"], chat["section_id"]) == (False, False, False, None)
        assert chat["pull_requests"] == ["https://github.com/acme/app/pull/7"]
        assert len(store.messages("abc")) == 1
        store.close()


def test_marks_do_not_move_a_chat_in_the_list(services):
    store = services.store
    chat = store.create_session()
    section = store.create_section("Later")
    store.mark_session(chat["id"], pinned=True, unread=True, section_id=section["id"])
    marked = store.session(chat["id"])
    assert (marked["pinned"], marked["unread"], marked["section_id"]) == (True, True, section["id"])
    assert marked["updated_at"] == chat["updated_at"]
    with pytest.raises(ValueError):
        store.mark_session(chat["id"], title="x")
    with pytest.raises(ValueError):
        store.mark_session(chat["id"], section_id="missing")


def test_deleting_a_section_keeps_its_chats(services):
    store = services.store
    section = store.create_section("  Client work ")
    assert section["name"] == "Client work"
    with pytest.raises(ValueError):
        store.create_section("   ")
    chat = store.create_session()
    store.mark_session(chat["id"], section_id=section["id"])
    assert store.delete_section(section["id"]) is True
    assert store.sections() == [] and store.session(chat["id"])["section_id"] is None
    assert store.delete_section(section["id"]) is False


def test_archived_chats_leave_the_list_and_old_pinned_chats_stay(services):
    store = services.store
    pinned, archived = store.create_session(), store.create_session()
    newer = [store.create_session() for _ in range(3)]
    store.mark_session(pinned["id"], pinned=True)
    store.mark_session(archived["id"], archived=True)
    listed = [row["id"] for row in store.sessions(limit=2)]
    assert listed == [newer[2]["id"], newer[1]["id"], pinned["id"]]  # the pinned chat is past the limit
    assert [row["id"] for row in store.sessions(archived=True)] == [archived["id"]]
    assert archived["id"] in [row["id"] for row in store.sessions(archived=None)]


def test_a_copy_has_the_messages_but_not_their_cost_or_undo(services):
    store = services.store
    chat = store.create_session(cwd="/work", provider="fake", model="m")
    store.add_message(chat["id"], "user", text("See https://github.com/acme/app/pull/1"))
    store.add_message(chat["id"], "assistant", text("Fine."),
                      {"provider": "fake", "model": "m", "usage": {"input": 10, "output": 5}, "checkpoint": True})
    section = store.create_section("Work")
    store.mark_session(chat["id"], pinned=True, section_id=section["id"])
    before = store.usage_totals()

    copy = store.fork_session(chat["id"], title="Copy")
    messages = store.messages(copy["id"])
    assert [m["content"] for m in messages] == [m["content"] for m in store.messages(chat["id"])]
    assert "checkpoint" not in messages[1]["meta"] and messages[1]["meta"]["provider"] == "fake"
    assert store.usage_totals() == before and store.session_totals(copy["id"])["input"] == 0
    assert copy["cwd"] == "/work" and copy["pull_requests"] == ["https://github.com/acme/app/pull/1"]
    assert copy["section_id"] == section["id"] and copy["pinned"] is False


def test_pull_request_links_are_found_once_each():
    content = [
        {"type": "text", "text": "Opened https://github.com/acme/app/pull/12, see github.com/acme/app/pull/12/files"},
        {"type": "tool_result", "tool_use_id": "t", "output": "https://www.github.com/a-b/c.d/pull/3\n"},
        {"type": "thinking", "text": "https://github.com/acme/app/pull/99"},
        {"type": "text", "text": "https://notgithub.com/x/y/pull/1 https://github.com/x/y/pulls https://github.com/x/y/issues/4"},
        {"type": "image", "media_type": "image/png", "data": "github.com/x/y/pull/5"},
    ]
    assert pull_requests_in(content) == ["https://github.com/acme/app/pull/12", "https://github.com/a-b/c.d/pull/3"]


def test_pull_requests_are_stored_as_messages_arrive_and_change(services):
    store = services.store
    chat = store.create_session()
    message = store.add_message(chat["id"], "assistant", text("working"))
    assert store.session(chat["id"])["pull_requests"] == []
    store.update_message(message, [{"type": "tool_result", "tool_use_id": "t",
                                    "output": "https://github.com/acme/app/pull/2"}])
    store.add_message(chat["id"], "user", text("also https://github.com/acme/app/pull/4 and .../acme/app/pull/2"))
    assert store.session(chat["id"])["pull_requests"] == [
        "https://github.com/acme/app/pull/2", "https://github.com/acme/app/pull/4"]


# --- the web API ---------------------------------------------------------------

def test_chat_marks_over_the_api(client):  # noqa: F811
    chat = client.post("/api/sessions", json={}).json()
    assert (chat["pinned"], chat["unread"], chat["archived"], chat["section_id"], chat["pull_requests"]) == (
        False, False, False, None, [])
    url = f"/api/sessions/{chat['id']}"
    marked = client.patch(url, json={"pinned": True, "unread": True}).json()
    assert marked["pinned"] and marked["unread"] and marked["updated_at"] == chat["updated_at"]
    assert client.patch(url, json={"pinned": "yes"}).status_code == 400
    assert client.patch(url, json={"section_id": "missing"}).status_code == 400
    assert client.patch(url, json={"archived": True}).json()["archived"] is True
    listed = client.get("/api/sessions").json()["sessions"]
    assert [row["id"] for row in listed if row["archived"]] == [chat["id"]]  # the web UI shows them in their own group
    assert client.patch("/api/sessions/nope", json={"pinned": True}).status_code == 404


def test_sections_over_the_api(client):  # noqa: F811
    assert client.post("/api/sections", json={"name": " "}).status_code == 400
    section = client.post("/api/sections", json={"name": "Reviews"}).json()
    assert client.get("/api/sections").json() == {"sections": [section]}
    chat = client.post("/api/sessions", json={}).json()
    assert client.patch(f"/api/sessions/{chat['id']}", json={"section_id": section["id"]}).json()["section_id"] == section["id"]
    assert client.patch(f"/api/sessions/{chat['id']}", json={"section_id": None}).json()["section_id"] is None
    assert client.delete(f"/api/sections/{section['id']}").json() == {"ok": True}
    assert client.get("/api/sections").json() == {"sections": []}


def test_duplicate_over_the_api(client):  # noqa: F811
    chat = client.post("/api/sessions", json={}).json()
    client.services.store.add_message(chat["id"], "user", text("hi"))
    client.services.store.update_session(chat["id"], title="Plan")
    copy = client.post(f"/api/sessions/{chat['id']}/duplicate").json()
    assert copy["id"] != chat["id"] and copy["title"] == "Plan (fork)" and copy["side_of"] is None
    assert len(client.get(f"/api/sessions/{copy['id']}").json()["messages"]) == 1
    assert copy["id"] in [row["id"] for row in client.get("/api/sessions").json()["sessions"]]
    assert client.post("/api/sessions/nope/duplicate").status_code == 404


def test_hiding_a_recent_project_keeps_it_in_the_project_list(client, tmp_path):  # noqa: F811
    work = tmp_path / "keep"
    work.mkdir()
    client.post("/api/projects", json={"path": str(work)})
    assert client.delete("/api/projects/recent", params={"path": str(work)}).json() == {"ok": True}
    rows = client.get("/api/projects").json()["projects"]
    assert [(row["path"], row["recent"]) for row in rows] == [(normal(work), False)]
    assert client.post("/api/projects", json={"path": str(work)}).json()["recent"] is True  # opening it brings it back
    assert client.delete("/api/projects/recent", params={"path": str(tmp_path / "unknown")}).json() == {"ok": False}
    assert client.delete("/api/projects/recent", params={"path": str(work)},
                         headers={"Origin": "https://evil.example"}).status_code == 403
