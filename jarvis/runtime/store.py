"""Sessions and messages in SQLite, with full-text search over past conversations."""

from __future__ import annotations

import json
import re
import sqlite3
import threading
import time
import uuid
from pathlib import Path
from typing import Any

from ..llm.pricing import totals

_SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    id TEXT PRIMARY KEY, title TEXT NOT NULL DEFAULT '', created_at REAL NOT NULL, updated_at REAL NOT NULL,
    provider TEXT, model TEXT, cwd TEXT NOT NULL DEFAULT '', state TEXT NOT NULL DEFAULT '{}'
);
CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    role TEXT NOT NULL, content TEXT NOT NULL, meta TEXT NOT NULL DEFAULT '{}', created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS messages_session ON messages(session_id, id);
CREATE TABLE IF NOT EXISTS sections (id TEXT PRIMARY KEY, name TEXT NOT NULL, created_at REAL NOT NULL);
CREATE VIRTUAL TABLE IF NOT EXISTS messages_fts USING fts5(body, session_id UNINDEXED, tokenize='porter unicode61');
"""


# A rewound message stays in the table with this flag, so a mistaken rewind can be undone by hand.
# Readers of the conversation leave such messages out; usage totals still count them, because the tokens were spent.
_KEPT = "json_extract(meta, '$.rewound') IS NULL"


# Columns added after 1.0. A database from an earlier version gets them when it is opened.
_ADDED_COLUMNS = {
    "pinned": "INTEGER NOT NULL DEFAULT 0",
    "unread": "INTEGER NOT NULL DEFAULT 0",
    "archived": "INTEGER NOT NULL DEFAULT 0",
    "section_id": "TEXT",
    "pull_requests": "TEXT NOT NULL DEFAULT '[]'",
    # When the latest turn ended and how ("end", "error" or "cancelled"), and when the user last looked at the chat.
    # A chat whose turn ended after it was last seen has news. Kept here, so every UI shows the same.
    "finished_at": "REAL NOT NULL DEFAULT 0",
    "ended": "TEXT",
    "seen_at": "REAL NOT NULL DEFAULT 0",
}
_MARKS = ("pinned", "unread", "archived", "section_id")

_PULL_REQUEST = re.compile(r"(?<![\w.-])(?:www\.)?github\.com/([A-Za-z0-9-]+)/([\w.-]+)/pull/(\d+)")
_MAX_PULL_REQUESTS = 50  # a long listing in a tool result must not fill the row


def pull_requests_in(content: list[dict[str, Any]]) -> list[str]:
    """The GitHub pull requests that the text and the tool output of a message link to, in order, once each."""
    found: dict[str, None] = {}
    for item in content:
        value = item.get("text") if item.get("type") == "text" else \
            item.get("output") if item.get("type") == "tool_result" else None
        if isinstance(value, str) and "github.com/" in value:
            for owner, repo, number in _PULL_REQUEST.findall(value):
                found[f"https://github.com/{owner}/{repo}/pull/{number}"] = None
    return list(found)


def _plain_text(content: list[dict[str, Any]]) -> str:
    return "\n".join(item["text"] for item in content if item.get("type") == "text" and item.get("text"))


class Store:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(path, check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._lock = threading.RLock()
        with self._lock:
            self._db.execute("PRAGMA journal_mode=WAL")
            self._db.execute("PRAGMA foreign_keys=ON")
            self._db.executescript(_SCHEMA)
            self._migrate()
            self._db.commit()

    def _migrate(self) -> None:
        present = {row["name"] for row in self._db.execute("PRAGMA table_info(sessions)")}
        for name, kind in _ADDED_COLUMNS.items():
            if name not in present:
                self._db.execute(f"ALTER TABLE sessions ADD COLUMN {name} {kind}")
        if "pull_requests" not in present:  # the chats saved so far may already link to pull requests
            rows = self._db.execute(f"SELECT session_id, content FROM messages WHERE content LIKE '%github.com/%' "
                                    f"AND {_KEPT} ORDER BY id").fetchall()
            for row in rows:
                self._add_pull_requests(row["session_id"], json.loads(row["content"]))

    def close(self) -> None:
        with self._lock:
            self._db.close()

    # --- sessions ------------------------------------------------------

    def create_session(self, cwd: str = "", provider: str | None = None, model: str | None = None) -> dict[str, Any]:
        now = time.time()
        session_id = uuid.uuid4().hex[:12]
        with self._lock:
            self._db.execute("INSERT INTO sessions (id, created_at, updated_at, provider, model, cwd) VALUES (?,?,?,?,?,?)",
                             (session_id, now, now, provider, model, cwd))
            self._db.commit()
        return self.session(session_id)  # type: ignore[return-value]

    def session(self, session_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._db.execute("SELECT * FROM sessions WHERE id = ?", (session_id,)).fetchone()
        return self._session(row) if row else None

    def sessions(self, query: str = "", limit: int = 100, cwd: str | None = None,
                 archived: bool | None = False) -> list[dict[str, Any]]:
        """The chats, newest first. ``cwd`` keeps only the chats that work in that folder.

        ``archived`` picks the archived chats (True), the others (False) or all of them (None). Without a search,
        pinned chats and chats in a section are listed even when they are older than the limit allows.
        """
        sql = ("SELECT s.*, (SELECT COUNT(*) FROM messages m WHERE m.session_id = s.id AND "
               "json_extract(m.meta, '$.rewound') IS NULL) AS message_count "
               "FROM sessions s WHERE {where} ORDER BY s.updated_at DESC LIMIT ?")
        where: list[str] = ["1"]
        values: list[Any] = []
        if cwd is not None:
            where.append("s.cwd = ?")
            values.append(cwd)
        if archived is not None:
            where.append("s.archived = ?")
            values.append(int(archived))
        if query.strip():
            where.append("(s.title LIKE ? OR s.id IN (SELECT session_id FROM messages_fts WHERE messages_fts MATCH ?))")
            values += [f"%{query.strip()}%", _fts_query(query)]
        with self._lock:
            rows = self._db.execute(sql.format(where=" AND ".join(where)), (*values, limit)).fetchall()
            if not query.strip() and len(rows) == limit:
                kept = " AND ".join([*where, "(s.pinned OR s.section_id IS NOT NULL)"])
                seen = {row["id"] for row in rows}
                rows += [row for row in self._db.execute(sql.format(where=kept), (*values, -1)) if row["id"] not in seen]
                rows.sort(key=lambda row: -row["updated_at"])
        return [self._session(row) for row in rows if row["message_count"] or not query]

    def chat_folders(self) -> dict[str, tuple[int, float]]:
        """Each folder that chats work in: how many chats (side chats left out) and when one was last used."""
        with self._lock:
            rows = self._db.execute("SELECT cwd, COUNT(*) AS chats, MAX(updated_at) AS last FROM sessions "
                                    "WHERE cwd != '' AND json_extract(state, '$.side_of') IS NULL GROUP BY cwd").fetchall()
        return {row["cwd"]: (row["chats"], row["last"]) for row in rows}

    def update_session(self, session_id: str, **fields: Any) -> None:
        allowed = {"title", "provider", "model", "cwd", "state"}
        columns, values = ["updated_at = ?"], [time.time()]
        for key, value in fields.items():
            if key not in allowed:
                raise ValueError(f"Unknown session field: {key}")
            columns.append(f"{key} = ?")
            values.append(json.dumps(value) if key == "state" else value)
        with self._lock:
            self._db.execute(f"UPDATE sessions SET {', '.join(columns)} WHERE id = ?", (*values, session_id))
            self._db.commit()

    def set_made_title(self, session_id: str, title: str, state: dict[str, Any]) -> None:
        """Save a title Jarvis made. This is not a use of the chat, so its place in the list stays."""
        with self._lock:
            self._db.execute("UPDATE sessions SET title = ?, state = ? WHERE id = ?",
                             (title, json.dumps(state), session_id))
            self._db.commit()

    def mark_session(self, session_id: str, **marks: Any) -> None:
        """Pin, mark as unread, archive or file a chat. This is not a use of the chat, so its place in the list stays."""
        for key in marks:
            if key not in _MARKS:
                raise ValueError(f"Unknown session mark: {key}")
        if not marks:
            return
        with self._lock:
            section = marks.get("section_id")
            if section is not None and not self._db.execute("SELECT 1 FROM sections WHERE id = ?", (section,)).fetchone():
                raise ValueError("No such section.")
            values = [value if key == "section_id" else int(bool(value)) for key, value in marks.items()]
            self._db.execute(f"UPDATE sessions SET {', '.join(f'{key} = ?' for key in marks)} WHERE id = ?",
                             (*values, session_id))
            self._db.commit()

    def turn_finished(self, session_id: str, reason: str) -> None:
        """Record that a turn of the chat ended. Like a mark, this does not move the chat in the list."""
        with self._lock:
            self._db.execute("UPDATE sessions SET finished_at = ?, ended = ? WHERE id = ?", (time.time(), reason, session_id))
            self._db.commit()

    def mark_seen(self, session_id: str) -> None:
        """The user opened the chat: what it did so far is seen, and it is no longer marked as unread."""
        with self._lock:
            self._db.execute("UPDATE sessions SET seen_at = ?, unread = 0 WHERE id = ?", (time.time(), session_id))
            self._db.commit()

    def last_message_id(self, session_id: str) -> int:
        """The id of the chat's newest message, rewound ones too. 0 for a chat without messages."""
        with self._lock:
            row = self._db.execute("SELECT MAX(id) AS last FROM messages WHERE session_id = ?", (session_id,)).fetchone()
        return int(row["last"] or 0)

    def count_messages(self, session_id: str, after: int = 0) -> int:
        """How many messages the chat has after the message ``after``, rewound ones left out."""
        with self._lock:
            row = self._db.execute(f"SELECT COUNT(*) AS n FROM messages WHERE session_id = ? AND id > ? AND {_KEPT}",
                                   (session_id, after)).fetchone()
        return int(row["n"])

    def fork_session(self, session_id: str, title: str | None = None) -> dict[str, Any] | None:
        """A new chat that starts as a copy of this one. It stays in the same section."""
        source = self.session(session_id)
        if source is None:
            return None
        copy = self.create_session(cwd=source["cwd"], provider=source["provider"], model=source["model"])
        for message in self.messages(session_id):
            # The tokens were spent once, in the original, and so was the record that undoes its file changes.
            meta = {key: value for key, value in message["meta"].items() if key not in ("usage", "checkpoint")}
            if message["role"] == "assistant":
                meta["copied"] = True
            self.add_message(copy["id"], message["role"], message["content"], meta)
        self.mark_session(copy["id"], section_id=source["section_id"])
        # Remote provider sessions and the compaction marker point at the original, so the copy starts without them.
        self.update_session(copy["id"], title=title or f"Side: {source['title'] or 'chat'}")
        return self.session(copy["id"])

    # --- sections ------------------------------------------------------

    def sections(self) -> list[dict[str, Any]]:
        """The sections the user made for the chat list, oldest first."""
        with self._lock:
            rows = self._db.execute("SELECT id, name FROM sections ORDER BY created_at, rowid").fetchall()
        return [dict(row) for row in rows]

    def create_section(self, name: str) -> dict[str, Any]:
        name = " ".join(name.split())[:60]
        if not name:
            raise ValueError("A section needs a name.")
        section_id = uuid.uuid4().hex[:12]
        with self._lock:
            self._db.execute("INSERT INTO sections (id, name, created_at) VALUES (?,?,?)", (section_id, name, time.time()))
            self._db.commit()
        return {"id": section_id, "name": name}

    def delete_section(self, section_id: str) -> bool:
        """Remove a section. Its chats stay and go back to their usual place in the list."""
        with self._lock:
            self._db.execute("UPDATE sessions SET section_id = NULL WHERE section_id = ?", (section_id,))
            deleted = self._db.execute("DELETE FROM sections WHERE id = ?", (section_id,)).rowcount
            self._db.commit()
        return bool(deleted)

    def delete_session(self, session_id: str) -> bool:
        with self._lock:
            self._db.execute("DELETE FROM messages_fts WHERE session_id = ?", (session_id,))
            deleted = self._db.execute("DELETE FROM sessions WHERE id = ?", (session_id,)).rowcount
            self._db.commit()
        return bool(deleted)

    # --- messages ------------------------------------------------------

    def add_message(self, session_id: str, role: str, content: list[dict[str, Any]],
                    meta: dict[str, Any] | None = None) -> int:
        now = time.time()
        with self._lock:
            cursor = self._db.execute("INSERT INTO messages (session_id, role, content, meta, created_at) VALUES (?,?,?,?,?)",
                                      (session_id, role, json.dumps(content), json.dumps(meta or {}), now))
            text = _plain_text(content)
            if text:
                self._db.execute("INSERT INTO messages_fts (rowid, body, session_id) VALUES (?,?,?)",
                                 (cursor.lastrowid, text, session_id))
            self._add_pull_requests(session_id, content)
            self._db.execute("UPDATE sessions SET updated_at = ? WHERE id = ?", (now, session_id))
            self._db.commit()
            return int(cursor.lastrowid or 0)

    def update_message(self, message_id: int, content: list[dict[str, Any]], meta: dict[str, Any] | None = None) -> None:
        with self._lock:
            if meta is None:
                self._db.execute("UPDATE messages SET content = ? WHERE id = ?", (json.dumps(content), message_id))
            else:
                self._db.execute("UPDATE messages SET content = ?, meta = ? WHERE id = ?",
                                 (json.dumps(content), json.dumps(meta), message_id))
            row = self._db.execute("SELECT session_id FROM messages WHERE id = ?", (message_id,)).fetchone()
            self._db.execute("DELETE FROM messages_fts WHERE rowid = ?", (message_id,))
            text = _plain_text(content)
            if row and text:
                self._db.execute("INSERT INTO messages_fts (rowid, body, session_id) VALUES (?,?,?)",
                                 (message_id, text, row["session_id"]))
            if row:
                self._add_pull_requests(row["session_id"], content)
            self._db.commit()

    def _add_pull_requests(self, session_id: str, content: list[dict[str, Any]]) -> None:
        """Remember the pull requests a message links to. The caller holds the lock and commits."""
        found = pull_requests_in(content)
        if not found:
            return
        row = self._db.execute("SELECT pull_requests FROM sessions WHERE id = ?", (session_id,)).fetchone()
        if row is None:
            return
        known = json.loads(row["pull_requests"])
        merged = list(dict.fromkeys(known + found))[:_MAX_PULL_REQUESTS]
        if merged != known:
            self._db.execute("UPDATE sessions SET pull_requests = ? WHERE id = ?", (json.dumps(merged), session_id))

    def messages(self, session_id: str) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._db.execute(f"SELECT * FROM messages WHERE session_id = ? AND {_KEPT} ORDER BY id",
                                    (session_id,)).fetchall()
        return [{"id": row["id"], "role": row["role"], "content": json.loads(row["content"]),
                 "meta": json.loads(row["meta"]), "created_at": row["created_at"]} for row in rows]

    def rewind(self, session_id: str, from_id: int) -> int:
        """Take this message and every later one out of the conversation. Returns how many left it.

        The rows stay, marked ``rewound`` in their meta. Their search entries are removed.
        """
        with self._lock:
            ids = [row["id"] for row in self._db.execute(
                f"SELECT id FROM messages WHERE session_id = ? AND id >= ? AND {_KEPT}", (session_id, from_id)).fetchall()]
            for message_id in ids:
                self._db.execute("UPDATE messages SET meta = json_set(meta, '$.rewound', ?) WHERE id = ?",
                                 (time.time(), message_id))
                self._db.execute("DELETE FROM messages_fts WHERE rowid = ?", (message_id,))
            self._db.execute("UPDATE sessions SET updated_at = ? WHERE id = ?", (time.time(), session_id))
            self._db.commit()
        return len(ids)

    def search(self, query: str, limit: int = 8, exclude_session: str | None = None) -> list[dict[str, Any]]:
        """Past messages that match, newest sessions first, with a short excerpt."""
        match = _fts_query(query)
        if not match:
            return []
        with self._lock:
            rows = self._db.execute(
                "SELECT f.session_id, s.title, s.updated_at, m.role, "
                "snippet(messages_fts, 0, '', '', ' … ', 40) AS excerpt "
                "FROM messages_fts f JOIN messages m ON m.id = f.rowid JOIN sessions s ON s.id = f.session_id "
                "WHERE messages_fts MATCH ? AND f.session_id IS NOT ? ORDER BY bm25(messages_fts) LIMIT ?",
                (match, exclude_session, limit)).fetchall()
        return [dict(row) for row in rows]

    def usage_totals(self) -> list[dict[str, Any]]:
        """Tokens used through Jarvis, per provider and model, from the saved turns."""
        with self._lock:
            rows = self._db.execute("SELECT meta FROM messages WHERE role = 'assistant'").fetchall()
        groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
        for row in rows:
            meta = json.loads(row["meta"] or "{}")
            if meta.get("provider") and not meta.get("copied"):
                groups.setdefault((meta["provider"], meta.get("model") or ""), []).append(meta.get("usage") or {})
        found = [{"provider": provider, "model": model, "turns": len(usages), **totals(usages)}
                 for (provider, model), usages in groups.items()]
        return sorted(found, key=lambda entry: -(entry["input"] + entry["output"]))

    def usage_rows(self) -> list[dict[str, Any]]:
        """Every saved answer that says which AI gave it, oldest first: its time, chat, model and tokens."""
        with self._lock:
            rows = self._db.execute(
                "SELECT m.meta, m.created_at, m.session_id, s.title FROM messages m JOIN sessions s ON s.id = m.session_id "
                "WHERE m.role = 'assistant' ORDER BY m.created_at, m.id").fetchall()
        found = []
        for row in rows:
            meta = json.loads(row["meta"] or "{}")
            if meta.get("provider") and not meta.get("copied"):
                found.append({"at": row["created_at"], "session_id": row["session_id"], "title": row["title"],
                              "provider": meta["provider"], "model": meta.get("model") or "",
                              "model_name": meta.get("model_name") or "", "usage": meta.get("usage") or {}})
        return found

    def session_totals(self, session_id: str) -> dict[str, Any]:
        """Tokens and cost of one chat so far, from its saved turns."""
        with self._lock:
            rows = self._db.execute("SELECT meta FROM messages WHERE session_id = ? AND role = 'assistant'",
                                    (session_id,)).fetchall()
        usages = [(json.loads(row["meta"] or "{}").get("usage") or {}) for row in rows]
        return totals([usage for usage in usages if usage])

    @staticmethod
    def _session(row: sqlite3.Row) -> dict[str, Any]:
        data = dict(row)
        data["state"] = json.loads(data.get("state") or "{}")
        data["pull_requests"] = json.loads(data.get("pull_requests") or "[]")
        for key in ("pinned", "unread", "archived"):
            data[key] = bool(data[key])
        return data


def _fts_query(text: str) -> str:
    """Plain words joined with OR, each quoted, so user text can never be FTS5 syntax."""
    words = [word for word in "".join(c if c.isalnum() else " " for c in text).split() if len(word) > 1][:24]
    return " OR ".join(f'"{word}"' for word in words)
