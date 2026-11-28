"""Undo for the file changes Jarvis's own tools make.

Before ``write_file`` or ``edit_file`` runs, the file's old content (or the fact
that it did not exist) is saved. Each turn that changed files leaves one JSON
record under ``<data dir>/checkpoints/<session id>/``. Undo restores the newest
record and removes it, so the next undo goes one turn further back.

Only these two tools are tracked. Shell commands, scripts run with ``run_code``
and the tools of providers that run their own loop change files without Jarvis
seeing it.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import time
from pathlib import Path
from typing import Any

TRACKED = ("write_file", "edit_file")
MAX_BYTES = 2 * 1024 * 1024
KEEP = 50  # records kept for one chat
LIMIT = ("Undo does not cover changes made by commands, by scripts that Jarvis ran, or by the Claude and "
         "ChatGPT subscriptions' own tools.")


def _digest(path: Path) -> str | None:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except FileNotFoundError:
        return None


class Checkpoint:
    """The record of one turn. It is written to disk at the first change and after every change."""

    def __init__(self, folder: Path):
        self.folder = folder
        self.path: Path | None = None
        self.files: dict[str, dict[str, Any]] = {}
        self.message_id: int | None = None  # the assistant message that the UIs mark as undoable
        self.dropped: list[int] = []  # messages of older records removed to keep the limit

    def before(self, path: Path) -> None:
        """Save what the file holds now, once per turn: the first state is the one undo goes back to."""
        key = str(path)
        if key in self.files:
            return
        entry: dict[str, Any] = {"path": key, "existed": path.exists(), "at": time.time()}
        if entry["existed"]:
            try:
                if path.stat().st_size > MAX_BYTES:
                    entry["skipped"] = "The file is too large for undo, so Jarvis kept no copy of it."
                else:
                    entry["old"] = path.read_bytes().decode("utf-8")  # not read_text: the line endings must stay
            except (OSError, UnicodeDecodeError) as exc:
                entry["skipped"] = f"The old content could not be read: {exc}"
        self.files[key] = entry

    def after(self, path: Path, changed: bool) -> None:
        """Record what Jarvis wrote, so undo can tell when the file was changed again later."""
        entry = self.files.get(str(path))
        if entry is None:
            return
        if not changed:
            if not entry.get("changed"):
                del self.files[str(path)]  # the tool failed and the file is as it was
            return
        entry["changed"] = True
        if not entry.get("skipped"):
            entry["written"] = _digest(path)
        self._save()

    def attach(self, message_id: int) -> None:
        """Link the record to the assistant message of its turn."""
        self.message_id = message_id
        if self.path is not None:
            self._write()

    def _write(self) -> None:
        assert self.path is not None
        self.path.write_text(json.dumps({"at": time.time(), "message_id": self.message_id,
                                         "files": list(self.files.values())}), encoding="utf-8")

    def _save(self) -> None:
        self.folder.mkdir(parents=True, exist_ok=True)
        if self.path is None:
            self.path = self.folder / f"{time.time_ns()}.json"
        self._write()
        records = sorted(self.folder.glob("*.json"))
        for old in records[:-KEEP]:
            if (message_id := message_of(old)) is not None:
                self.dropped.append(message_id)
            old.unlink(missing_ok=True)


def message_of(record: Path) -> int | None:
    try:
        value = json.loads(record.read_text(encoding="utf-8")).get("message_id")
    except (OSError, ValueError):
        return None
    return value if isinstance(value, int) else None


class Checkpoints:
    def __init__(self, root: Path):
        self.root = root

    def folder(self, session_id: str) -> Path:
        return self.root / session_id

    def start(self, session_id: str) -> Checkpoint:
        return Checkpoint(self.folder(session_id))

    def records(self, session_id: str) -> list[Path]:
        folder = self.folder(session_id)
        return sorted(folder.glob("*.json")) if folder.is_dir() else []

    def newest_message(self, session_id: str) -> int | None:
        """The assistant message of the record that undo would restore next."""
        records = self.records(session_id)
        return message_of(records[-1]) if records else None

    def drop(self, session_id: str) -> None:
        shutil.rmtree(self.folder(session_id), ignore_errors=True)

    def since(self, session_id: str, moment: float) -> list[Path]:
        """The records saved at or after ``moment``, newest first: the turns that a rewind removes."""
        return [record for record in reversed(self.records(session_id)) if _saved_at(record) >= moment]

    def undo(self, session_id: str) -> dict[str, Any]:
        """Restore the files of the newest record, then remove the record."""
        records = self.records(session_id)
        if not records:
            return {"restored": [], "deleted": [], "skipped": [],
                    "message": f"There is no file change to undo in this chat. {LIMIT}"}
        return self._undo([records[-1]])

    def undo_since(self, session_id: str, moment: float) -> dict[str, Any]:
        """Restore the files of every record saved at or after ``moment``, newest first, and remove the records."""
        records = self.since(session_id, moment)
        if not records:
            return {"restored": [], "deleted": [], "skipped": [],
                    "message": f"Those messages changed no files that Jarvis tracks. {LIMIT}"}
        return self._undo(records)

    def discard_since(self, session_id: str, moment: float) -> None:
        """Remove the records of turns that a rewind removed while the files stay as they are."""
        for record in self.since(session_id, moment):
            record.unlink(missing_ok=True)

    def _undo(self, records: list[Path]) -> dict[str, Any]:
        outcome: dict[str, tuple[str, str]] = {}  # path -> (restored | deleted | skipped, reason); the oldest state wins
        changed_since: list[str] = []
        for record in records:
            try:
                files = json.loads(record.read_text(encoding="utf-8")).get("files") or []
            except (OSError, ValueError):
                files = []
            for entry in files:
                path = Path(entry["path"])
                if entry.get("skipped"):
                    outcome[str(path)] = ("skipped", entry["skipped"])
                    continue
                if "written" in entry and _digest(path) != entry["written"] and path.name not in changed_since:
                    changed_since.append(path.name)
                try:
                    if not entry.get("existed"):
                        if path.exists():
                            path.unlink()
                            outcome[str(path)] = ("deleted", "")
                    else:
                        path.parent.mkdir(parents=True, exist_ok=True)
                        path.write_text(entry.get("old", ""), encoding="utf-8", newline="")
                        outcome[str(path)] = ("restored", "")
                except OSError as exc:
                    outcome[str(path)] = ("skipped", f"Could not restore it: {exc}")
            record.unlink(missing_ok=True)
        result: dict[str, Any] = {
            "restored": [path for path, (kind, _) in outcome.items() if kind == "restored"],
            "deleted": [path for path, (kind, _) in outcome.items() if kind == "deleted"],
            "skipped": [{"path": path, "reason": reason} for path, (kind, reason) in outcome.items() if kind == "skipped"],
        }
        result["message"] = _message(result, changed_since)
        return result


def _saved_at(record: Path) -> float:
    try:
        return int(record.stem) / 1e9  # records are named by the time they were first saved
    except ValueError:
        return record.stat().st_mtime


def _count(number: int, word: str) -> str:
    return f"{number} {word}" if number == 1 else f"{number} {word}s"


def _message(result: dict[str, Any], changed_since: list[str]) -> str:
    done = []
    if result["restored"]:
        done.append(f"restored {_count(len(result['restored']), 'file')}")
    if result["deleted"]:
        done.append(f"deleted {_count(len(result['deleted']), 'new file')}")
    if result["skipped"]:
        done.append(f"skipped {_count(len(result['skipped']), 'file')}")
    text = ("Undo " + ", ".join(done) + "." if done
            else "The last file change had nothing left to undo.")
    if changed_since:
        text += f" These files had changed again since Jarvis wrote them: {', '.join(changed_since)}."
    return f"{text} {LIMIT}"
