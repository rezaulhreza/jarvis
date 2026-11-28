"""Projects: the folders the user opened.

A project is only a folder. Jarvis keeps a short list of the folders the user
opened, with the time each was last used, in ``projects.json`` in the data
folder. A folder that a stored chat works in counts as a project too, so chats
belong to a project through their working folder and nothing else is stored.
"""

from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from typing import Any

from .store import Store


class ProjectError(Exception):
    """A folder that cannot be opened as a project. The message is for the user."""


def normal(path: str | os.PathLike[str]) -> str:
    """The form in which chats store their folder, so the two can be compared."""
    return str(Path(path).expanduser().resolve())


def git_branch(folder: Path) -> str | None:
    """The current branch of the repository that holds the folder, read from ``.git/HEAD``.

    A detached HEAD gives the first seven characters of the commit. None when the folder is not in a repository.
    """
    for candidate in (folder, *folder.parents):
        marker = candidate / ".git"
        try:
            if marker.is_file():  # a worktree or a submodule: the file names the real git folder
                text = marker.read_text(errors="replace").strip()
                if not text.startswith("gitdir:"):
                    return None
                git_dir = Path(text.removeprefix("gitdir:").strip())
                marker = git_dir if git_dir.is_absolute() else candidate / git_dir
            elif not marker.is_dir():
                continue
            head = (marker / "HEAD").read_text(errors="replace").strip()
        except OSError:
            return None
        if head.startswith("ref:"):
            return head.removeprefix("ref:").strip().removeprefix("refs/heads/") or None
        return head[:7] or None
    return None


def instruction_file(folder: Path) -> str | None:
    """The name of the instruction file Jarvis reads in this folder, or None."""
    from .prompts import _PROJECT_FILES  # imported here: prompts imports the services, which import this module
    for name in _PROJECT_FILES:
        if (folder / name).is_file():
            return name
    return None


def describe(path: str, chats: int = 0, last_used: float | None = None) -> dict[str, Any]:
    """One project as the interfaces show it."""
    folder = Path(path)
    exists = folder.is_dir()
    return {"path": path, "name": folder.name or path, "chats": chats, "last_used": last_used, "exists": exists,
            "git_branch": git_branch(folder) if exists else None,
            "instructions": instruction_file(folder) if exists else None}


class Projects:
    def __init__(self, path: Path, store: Store):
        self.path, self.store = path, store
        self._lock = threading.Lock()

    def list(self) -> list[dict[str, Any]]:
        """Every project, most recently used first."""
        data = self._load()
        opened = {entry["path"]: entry["last_used"] for entry in data["projects"]}
        hidden = set(data["hidden"])
        folders = self.store.chat_folders()
        paths = set(opened) | {path for path in folders if path not in hidden}
        rows = []
        for path in paths:
            chats, chat_used = folders.get(path, (0, None))
            last_used = max(opened.get(path) or 0, chat_used or 0) or None
            rows.append({**describe(path, chats, last_used), "recent": path not in data["dismissed"]})
        return sorted(rows, key=lambda row: (-(row["last_used"] or 0), row["path"]))

    def get(self, path: str) -> dict[str, Any]:
        path = normal(path)
        found = next((row for row in self.list() if row["path"] == path), None)
        return found or {**describe(path), "recent": True}

    def open(self, path: str) -> dict[str, Any]:
        """Add the folder to the list, or move it to the top. Raises ProjectError when it is not a folder."""
        target = Path(path).expanduser()
        if not str(path).strip() or not target.is_dir():
            raise ProjectError("That folder does not exist.")
        self.touch(str(target))
        return self.get(str(target))

    def touch(self, path: str) -> None:
        """Mark the folder as used now. A folder that is gone is left alone."""
        if not path or not Path(path).expanduser().is_dir():
            return
        path = normal(path)
        with self._lock:
            data = self._load()
            # The clock on Windows can give two quick opens the same time. The newest open must still sort first.
            newest = max((entry["last_used"] for entry in data["projects"]), default=0.0)
            data["projects"] = [{"path": path, "last_used": max(time.time(), newest + 1e-6)}] + [
                entry for entry in data["projects"] if entry["path"] != path]
            data["hidden"] = [item for item in data["hidden"] if item != path]
            data["dismissed"] = [item for item in data["dismissed"] if item != path]
            self._save(data)

    def remove(self, path: str) -> bool:
        """Take the project off the list. Its chats and the folder itself stay as they are."""
        path = normal(path)
        with self._lock:
            data = self._load()
            known = any(entry["path"] == path for entry in data["projects"]) or path in self.store.chat_folders()
            data["projects"] = [entry for entry in data["projects"] if entry["path"] != path]
            if path not in data["hidden"]:
                data["hidden"].append(path)  # its chats would put it back on the list otherwise
            self._save(data)
        return known

    def dismiss(self, path: str) -> bool:
        """Take the project off the recent list only. It stays a project until it is removed, and using it
        again brings it back to the recent list."""
        path = normal(path)
        with self._lock:
            data = self._load()
            if not (any(entry["path"] == path for entry in data["projects"]) or path in self.store.chat_folders()):
                return False
            if path not in data["dismissed"]:
                data["dismissed"].append(path)
                self._save(data)
        return True

    def _load(self) -> dict[str, Any]:
        try:
            raw = json.loads(self.path.read_text())
        except (OSError, ValueError):
            raw = {}
        raw = raw if isinstance(raw, dict) else {}
        projects = [{"path": str(entry["path"]), "last_used": float(entry.get("last_used") or 0)}
                    for entry in raw.get("projects") or [] if isinstance(entry, dict) and entry.get("path")]
        hidden = [str(item) for item in raw.get("hidden") or [] if isinstance(item, str)]
        dismissed = [str(item) for item in raw.get("dismissed") or [] if isinstance(item, str)]
        return {"projects": projects, "hidden": hidden, "dismissed": dismissed}

    def _save(self, data: dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(".tmp")
        temporary.write_text(json.dumps(data, indent=2))
        os.replace(temporary, self.path)  # never a half-written list
