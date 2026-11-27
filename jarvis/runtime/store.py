"""Sessions and messages in SQLite, with full-text search over past conversations."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
import uuid
from pathlib import Path
from typing import Any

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
CREATE VIRTUAL TABLE IF NOT EXISTS messages_fts USING fts5(body, session_id UNINDEXED, tokenize='porter unicode61');
"""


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
            self._db.commit()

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

    def sessions(self, query: str = "", limit: int = 100, cwd: str | None = None) -> list[dict[str, Any]]:
        """The chats, newest first. ``cwd`` keeps only the chats that work in that folder."""
        sql = ("SELECT s.*, (SELECT COUNT(*) FROM messages m WHERE m.session_id = s.id) AS message_count "
               "FROM sessions s WHERE {where} ORDER BY s.updated_at DESC LIMIT ?")
        where: list[str] = ["1"]
        values: list[Any] = []
        if cwd is not None:
            where.append("s.cwd = ?")
            values.append(cwd)
        if query.strip():
            where.append("(s.title LIKE ? OR s.id IN (SELECT session_id FROM messages_fts WHERE messages_fts MATCH ?))")
            values += [f"%{query.strip()}%", _fts_query(query)]
        with self._lock:
            rows = self._db.execute(sql.format(where=" AND ".join(where)), (*values, limit)).fetchall()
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

    def fork_session(self, session_id: str, title: str | None = None) -> dict[str, Any] | None:
        """A new chat that starts as a copy of this one, for a side question that must not touch the original."""
        source = self.session(session_id)
        if source is None:
            return None
        copy = self.create_session(cwd=source["cwd"], provider=source["provider"], model=source["model"])
        for message in self.messages(session_id):
            self.add_message(copy["id"], message["role"], message["content"], message["meta"])
        # Remote provider sessions and the compaction marker point at the original, so the copy starts without them.
        self.update_session(copy["id"], title=title or f"Side: {source['title'] or 'chat'}")
        return self.session(copy["id"])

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
            self._db.commit()

    def messages(self, session_id: str) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._db.execute("SELECT * FROM messages WHERE session_id = ? ORDER BY id", (session_id,)).fetchall()
        return [{"id": row["id"], "role": row["role"], "content": json.loads(row["content"]),
                 "meta": json.loads(row["meta"]), "created_at": row["created_at"]} for row in rows]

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
        totals: dict[tuple[str, str], dict[str, Any]] = {}
        for row in rows:
            meta = json.loads(row["meta"] or "{}")
            usage = meta.get("usage") or {}
            if not meta.get("provider"):
                continue
            entry = totals.setdefault((meta["provider"], meta.get("model") or ""), {
                "provider": meta["provider"], "model": meta.get("model") or "", "turns": 0, "input": 0, "output": 0,
                "cache_read": 0, "cache_write": 0, "cost_usd": 0.0})
            entry["turns"] += 1
            for key in ("input", "output", "cache_read", "cache_write"):
                entry[key] += usage.get(key) or 0
            entry["cost_usd"] += usage.get("cost_usd") or 0
        return sorted(totals.values(), key=lambda entry: -(entry["input"] + entry["output"]))

    @staticmethod
    def _session(row: sqlite3.Row) -> dict[str, Any]:
        data = dict(row)
        data["state"] = json.loads(data.get("state") or "{}")
        return data


def _fts_query(text: str) -> str:
    """Plain words joined with OR, each quoted, so user text can never be FTS5 syntax."""
    words = [word for word in "".join(c if c.isalnum() else " " for c in text).split() if len(word) > 1][:24]
    return " OR ".join(f'"{word}"' for word in words)
