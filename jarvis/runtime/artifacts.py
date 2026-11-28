"""Artifacts: named documents the model makes for the user (a page, a diagram, a table, code).

No provider returns artifacts of its own, so Jarvis keeps them: one folder per chat, one folder per
artifact, one file per version, and a ``meta.json`` with the title, the kind and the versions.
"""

from __future__ import annotations

import json
import re
import shutil
import time
from pathlib import Path
from typing import Any

from .tools import Tool, ToolContext, ToolResult, schema

KINDS = {"html": ".html", "svg": ".svg", "markdown": ".md", "mermaid": ".mmd", "csv": ".csv", "code": ".txt"}
MAX_CONTENT = 1024 * 1024  # characters of one version
MAX_VERSIONS = 50
_CODE_EXT = {"python": ".py", "javascript": ".js", "typescript": ".ts", "tsx": ".tsx", "jsx": ".jsx", "json": ".json",
             "rust": ".rs", "go": ".go", "java": ".java", "ruby": ".rb", "php": ".php", "swift": ".swift",
             "kotlin": ".kt", "c": ".c", "cpp": ".cpp", "css": ".css", "sql": ".sql", "bash": ".sh", "shell": ".sh",
             "yaml": ".yaml", "toml": ".toml"}
_ID = re.compile(r"[^a-z0-9]+")


class ArtifactError(Exception):
    pass


def slug(name: str) -> str:
    """The artifact's id: its name in lowercase with hyphens. The same name always gives the same id."""
    return _ID.sub("-", name.lower()).strip("-")[:60]


class Artifacts:
    def __init__(self, root: Path):
        self.root = root

    def _chat(self, session_id: str) -> Path:
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", session_id or ""):
            raise ArtifactError("No such chat.")
        return self.root / session_id

    def _folder(self, session_id: str, artifact_id: str) -> Path:
        if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,59}", artifact_id or ""):
            raise ArtifactError("No such artifact.")
        return self._chat(session_id) / artifact_id

    def _meta(self, folder: Path) -> dict[str, Any] | None:
        try:
            return json.loads((folder / "meta.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None

    def save(self, session_id: str, name: str, kind: str, content: str, title: str = "",
             language: str = "") -> dict[str, Any]:
        """Save a new version. Returns the artifact's record with the new version last."""
        if kind not in KINDS:
            raise ArtifactError(f"kind must be one of: {', '.join(KINDS)}.")
        artifact_id = slug(name)
        if not artifact_id:
            raise ArtifactError("name must have at least one letter or digit.")
        if not content.strip():
            raise ArtifactError("content is empty.")
        if len(content) > MAX_CONTENT:
            raise ArtifactError(f"content is longer than {MAX_CONTENT} characters.")
        folder = self._folder(session_id, artifact_id)
        meta = self._meta(folder) or {"id": artifact_id, "versions": []}
        if len(meta["versions"]) >= MAX_VERSIONS:
            raise ArtifactError(f"This artifact has {MAX_VERSIONS} versions. Save it under a new name.")
        version = len(meta["versions"]) + 1
        ext = _CODE_EXT.get(language.lower(), ".txt") if kind == "code" else KINDS[kind]
        folder.mkdir(parents=True, exist_ok=True)
        file = f"v{version}{ext}"
        (folder / file).write_text(content, encoding="utf-8")
        meta.update({"title": title.strip() or meta.get("title") or name.strip(), "kind": kind, "language": language})
        meta["versions"].append({"version": version, "file": file, "created_at": time.time(), "size": len(content)})
        (folder / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
        return meta

    def list(self, session_id: str) -> list[dict[str, Any]]:
        """The chat's artifacts, the newest change first."""
        chat = self._chat(session_id)
        found = [meta for folder in chat.iterdir() if folder.is_dir() and (meta := self._meta(folder))] if chat.is_dir() else []
        return sorted(found, key=lambda meta: meta["versions"][-1]["created_at"] if meta["versions"] else 0, reverse=True)

    def file(self, session_id: str, artifact_id: str, version: int) -> tuple[Path, dict[str, Any]]:
        """The file of one version and the artifact's record."""
        folder = self._folder(session_id, artifact_id)
        meta = self._meta(folder)
        row = next((row for row in (meta or {}).get("versions", []) if row["version"] == version), None)
        if meta is None or row is None or not (folder / row["file"]).is_file():
            raise ArtifactError("No such artifact.")
        return folder / row["file"], meta

    def forget(self, session_id: str) -> None:
        """Delete a chat's artifacts, when the chat is deleted."""
        try:
            shutil.rmtree(self._chat(session_id), ignore_errors=True)
        except ArtifactError:
            pass


DESCRIPTION = ("Show the user a document of its own in the Artifacts pane beside the chat: a web page or app (html), "
               "a picture (svg), a document (markdown), a diagram (mermaid), a table (csv) or a program (code). "
               "Call it again with the same name to save a new version; send the whole content each time.")


def artifact_tool(store: Artifacts, session_id: str | None) -> Tool:
    string = {"type": "string"}

    async def run(arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        if not session_id:
            return ToolResult("Artifacts need a saved chat.", True)
        try:
            meta = store.save(session_id, arguments["name"], arguments["kind"], arguments["content"],
                              arguments.get("title", ""), arguments.get("language", ""))
        except ArtifactError as exc:
            return ToolResult(str(exc), True)
        version = meta["versions"][-1]["version"]
        return ToolResult(f"Saved artifact {meta['id']} (version {version}). The user sees it in the Artifacts pane.",
                          meta={"artifact": {"id": meta["id"], "version": version, "title": meta["title"],
                                             "kind": meta["kind"]}})

    parameters = schema({
        "name": {**string, "description": "A short name. The same name updates the same artifact"},
        "kind": {**string, "enum": list(KINDS)},
        "content": {**string, "description": "The full content: HTML, SVG, Markdown, Mermaid, CSV or code"},
        "title": {**string, "description": "The title the user sees"},
        "language": {**string, "description": "For kind code: the language, for example python"},
    }, ["name", "kind", "content"])
    return Tool("artifact", DESCRIPTION, parameters, "safe", run, hosted=True)
