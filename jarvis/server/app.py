"""The web server: a small REST API, one WebSocket for live turns, and the built web UI.

It listens on this machine only by default. The agent can run commands, so
requests from other web origins are refused.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac
import json
import mimetypes
import os
import secrets
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from fastapi import FastAPI, File, HTTPException, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse

from .. import __version__
from ..llm import ProviderError, complete
from ..llm.catalog import BY_ID, KNOWN, LISTED, flag
from ..runtime import computer, local_voice, media, transcript
from ..runtime.agent import Agent, Turn
from ..runtime.artifacts import ArtifactError
from ..runtime.config import EFFORTS, PERMISSION_MODES, ConfigError
from ..runtime.memory import MemoryError_
from ..runtime.projects import ProjectError, git_branch
from ..runtime.projects import normal as normal_path
from ..runtime.prompts import system_prompt
from ..runtime.services import Services
from . import previews
from . import terminal as pty_terminal

_LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}
_LOOPBACK = {"127.0.0.1", "::1", "::ffff:127.0.0.1"}  # the terminal accepts connections from these only
_TREE_SKIP = {".git", ".DS_Store", "node_modules", "__pycache__", ".venv"}
_READ_MAX = 512 * 1024  # the file viewer shows this much of a file
_RAW_MAX = 200 * 1024 * 1024  # the largest file the previews serve as it is (a video, say)
_TREE_MAX = 2000  # entries of one folder the file tree lists
_PRIVATE_READS = ("/api/fs/", "/api/projects", "/api/info")
_IMAGE_TYPES = {"image/png", "image/jpeg", "image/gif", "image/webp"}
_MAX_UPLOAD = 25 * 1024 * 1024
_SECTIONS = {"voice": ("stt", "tts", "voice", "wake_word"), "media": ("image",), "knowledge": ("embeddings",),
             "web": ("searxng_url", "tavily_api_key", "firecrawl_url", "firecrawl_api_key")}
_SECRET_FIELDS = {"tavily_api_key", "firecrawl_api_key"}
_ROUTE_FIELDS = {"stt", "tts", "image", "embeddings"}  # section fields that name a provider/model route


def web_dist() -> Path | None:
    package = Path(__file__).resolve().parent.parent
    for candidate in (package / "web_dist", package.parent / "web" / "dist"):
        if (candidate / "index.html").exists():
            return candidate
    return None


_PREVIEW_MAX = 15 * 1024 * 1024
_PREVIEW_TYPES = _IMAGE_TYPES | {"application/pdf", "image/svg+xml"}
# Served as they are too: the browser plays them, or the preview reads them (GET /api/sessions/{id}/preview).
_PREVIEW_PREFIXES = ("video/", "audio/")
_PREVIEW_SUFFIXES = (".xlsx", ".xls", ".docx")


def _preview(session: dict[str, Any] | None, path: str, messages: list[dict[str, Any]]) -> tuple[Path, str] | None:
    """The file and its content type when a chat may show it, else None.

    The file must be inside the chat's folder, or the chat must name the exact path in a message, a tool call
    or a tool result. It must be an image, a PDF or text (served as plain text, so it never runs as a page).
    """
    if session is None or not path or "\0" in path:
        return None
    folder = session.get("cwd") or ""
    given = Path(path).expanduser()
    if not given.is_absolute():
        if not folder:
            return None
        given = Path(folder) / given
    try:
        target = given.resolve(strict=True)  # follows links, so a link cannot lead out of the folder
        inside = bool(folder) and target.is_relative_to(Path(folder).resolve())
        if not inside and not (Path(path).expanduser().is_absolute() and _mentioned(path, messages)):
            return None
        if not target.is_file() or target.stat().st_size > _PREVIEW_MAX:
            return None
        media_type = mimetypes.guess_type(target.name)[0] or ""
        if media_type in _PREVIEW_TYPES:
            return target, media_type
        if media_type.startswith(_PREVIEW_PREFIXES) or target.suffix.lower() in _PREVIEW_SUFFIXES:
            return target, previews.content_type(target, b"\0")
        with target.open("rb") as handle:
            head = handle.read(8192)
    except (OSError, ValueError, RuntimeError):
        return None
    if b"\0" in head:
        return None  # a binary file
    try:
        head.decode("utf-8")
    except UnicodeDecodeError as exc:
        if exc.start < len(head) - 4:  # only a character cut at the end of the sample is allowed
            return None
    return target, "text/plain; charset=utf-8"


def _mentioned(path: str, messages: list[dict[str, Any]]) -> bool:
    """True when the exact path appears in a stored message: its text, a tool call's input or a tool result."""
    def strings(value: Any):
        if isinstance(value, str):
            yield value
        elif isinstance(value, dict):
            for item in value.values():
                yield from strings(item)
        elif isinstance(value, list):
            for item in value:
                yield from strings(item)

    for message in messages:
        for block in message.get("content") or []:
            if not isinstance(block, dict):
                continue
            fields = [block.get("text"), block.get("input"), block.get("output")]
            if any(path in text for text in strings(fields)):
                return True
    return False


def _same_site(request: Request) -> bool:
    """True for a request from Jarvis's own pages. A browser marks a request from another site ``cross-site``."""
    return _origin_allowed(request.headers.get("origin"), request.headers.get("host")) \
        and request.headers.get("sec-fetch-site") != "cross-site"


def _origin_allowed(origin: str | None, host: str | None) -> bool:
    """True for no origin (not a browser), this server's own origin, or a page on this machine."""
    if not origin:
        return True
    parsed = urlparse(origin)
    if parsed.hostname in _LOCAL_HOSTS:
        return True
    return bool(host) and parsed.netloc == host


def create_app(services: Services | None = None, cwd: str | None = None) -> FastAPI:
    services = services or Services()
    agent = Agent(services)
    default_cwd = cwd or os.getcwd()
    sockets: set[WebSocket] = set()
    raw_secret = secrets.token_bytes(32)  # names folders in raw-file addresses; new each time the server starts

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        yield
        for turn in list(agent.turns.values()):
            turn.cancel()
        await agent.titles.stop()
        await services.aclose()

    app = FastAPI(title="Jarvis", version=__version__, lifespan=lifespan, docs_url=None, redoc_url=None)
    app.state.services, app.state.agent = services, agent

    def broadcast(payload: dict[str, Any]) -> None:
        for socket in list(sockets):
            asyncio.ensure_future(_send(socket, payload))

    agent.on_session_change = lambda session: broadcast({"type": "session", "session": _public_session(session, agent, services)})

    @app.middleware("http")
    async def guard(request: Request, call_next):
        # Folder names are private, so another site may not even read them.
        private = request.url.path.startswith(_PRIVATE_READS)
        if (private or request.method not in ("GET", "HEAD", "OPTIONS")) and not _origin_allowed(
                request.headers.get("origin"), request.headers.get("host")):
            return JSONResponse({"detail": "Requests from other sites are not allowed."}, status_code=403)
        return await call_next(request)

    @app.exception_handler(ProviderError)
    async def provider_error(request: Request, exc: ProviderError):
        return JSONResponse({"detail": exc.message, "hint": exc.hint, "kind": exc.kind}, status_code=502)

    @app.exception_handler(media.MediaError)
    async def media_error(request: Request, exc: media.MediaError):
        return JSONResponse({"detail": str(exc)}, status_code=400)

    # --- state and settings ----------------------------------------------------

    async def chat_settings() -> dict[str, Any]:
        """The saved chat defaults, with the name of the chosen model."""
        chat = services.settings.chat
        return {**chat, "model_name": await services.registry.model_name(chat["provider"], chat["model"])}

    @app.get("/api/state")
    async def state():
        return {
            "version": __version__, "cwd": default_cwd, "chat": await chat_settings(),
            "providers": await services.registry.overview(), "personas": services.personas(),
            "modes": list(PERMISSION_MODES), "efforts": list(EFFORTS),
            "capabilities": media.capabilities(services.registry), "sections": _sections(services),
        }

    @app.get("/api/usage")
    async def usage(refresh: bool = False):
        return await agent.usage(refresh)

    @app.get("/api/usage/report")
    async def usage_report(days: int = 30, provider: str | None = None):
        return await agent.usage_report(min(max(days, 1), 366), provider or None)

    @app.put("/api/chat")
    async def set_chat(body: dict[str, Any]):
        if body.get("permission_mode") not in (None, *PERMISSION_MODES):
            raise HTTPException(400, "Unknown permission mode.")
        if body.get("effort") not in (None, *EFFORTS):
            raise HTTPException(400, "Unknown effort.")
        for key in ("vision", "fast"):
            if key in body:
                _check_route(services, key, body[key])
        if "fallbacks" in body:
            if not isinstance(body["fallbacks"], list):
                raise HTTPException(400, "fallbacks must be a list of provider/model routes.")
            for route in body["fallbacks"]:
                _check_route(services, "Each fallback", route)
        try:
            services.settings.set_chat(**body)
        except ConfigError as exc:
            raise HTTPException(400, str(exc)) from exc
        return await chat_settings()

    @app.put("/api/settings/{section}")
    async def set_section(section: str, body: dict[str, Any]):
        if section == "computer":
            services.settings.set_section(section, _computer_update(services.settings.section(section), body))
            return _sections(services)[section]  # the tool reads the section each turn, so the next turn uses it
        if section not in _SECTIONS:
            raise HTTPException(404, "Unknown settings section.")
        current = services.settings.section(section)
        if section == "voice":
            current = _words_update(current, body)  # these are not text, so the loop below does not take them
        for key in _SECTIONS[section]:
            if key in body and key in _ROUTE_FIELDS and not (section == "voice" and body[key] == "local"):
                _check_route(services, key, body[key])  # voice.stt and voice.tts may also be "local", the built-in voice
        for key in _SECTIONS[section]:
            if key in body:
                if body[key] in (None, ""):
                    current.pop(key, None)
                else:
                    current[key] = str(body[key])
        services.settings.set_section(section, current)
        if section == "knowledge":
            services._knowledge = None  # reopen with the new embedding model
        return _sections(services)[section]

    @app.get("/api/catalog")
    async def catalog():
        """Every AI that can be added: name, address, logo and the page where a key comes from."""
        return {"providers": LISTED}

    @app.post("/api/providers/check")
    async def check_provider(body: dict[str, Any]):
        """Try a key and an address before they are saved. A refusal is an answer here, not an error."""
        def text(key: str) -> str | None:
            return str(body.get(key) or "").strip() or None
        base_url = text("base_url")
        if base_url and urlparse(base_url).scheme not in ("http", "https"):
            raise HTTPException(400, "The address must start with http:// or https://.")
        started = time.monotonic()
        try:
            found = await services.registry.check(text("id") or "server", text("api_key"), base_url, text("label"))
        except ProviderError as exc:
            return {"ok": False, "kind": exc.kind, "error": exc.message, "hint": exc.hint}
        return {"ok": True, "seconds": round(time.monotonic() - started, 2), "models": [model.to_dict() for model in found]}

    @app.post("/api/providers/{provider_id}/try")
    async def try_model(provider_id: str, body: dict[str, Any]):
        """One very short answer from a model: some servers list their models with any key."""
        model = str(body.get("model") or "")
        if not model:
            raise HTTPException(400, "Name a model.")
        started = time.monotonic()
        try:
            await asyncio.wait_for(complete(services.registry.get(provider_id), model, "Reply with the word OK.", plain=True), 45)
        except ProviderError as exc:
            return {"ok": False, "kind": exc.kind, "error": exc.message, "hint": exc.hint}
        except asyncio.TimeoutError:
            return {"ok": False, "kind": "network", "error": "The model did not answer in 45 seconds.", "hint": ""}
        return {"ok": True, "seconds": round(time.monotonic() - started, 2)}

    @app.get("/api/providers/{provider_id}/models")
    async def models(provider_id: str):
        provider = services.registry.get(provider_id)
        found = await services.registry.models(provider_id)
        return {"models": [model.to_dict() for model in found], "default": await provider.default_model()}

    @app.put("/api/providers/{provider_id}")
    async def set_provider(provider_id: str, body: dict[str, Any]):
        saved = services.settings.provider(provider_id)
        if provider_id not in BY_ID and provider_id not in KNOWN and not any(body.get(key) or saved.get(key) for key in ("base_url", "acp")):
            raise HTTPException(400, "A custom provider needs a base_url, or an acp command for an ACP agent.")
        if not provider_id.replace("-", "").replace("_", "").isalnum():
            raise HTTPException(400, "A provider id is letters, digits, hyphens and underscores.")
        fields: dict[str, Any] = {key: (str(body[key]).strip() or None) if body[key] is not None else None
                                  for key in ("api_key", "base_url", "label", "model") if key in body}
        if "lean" in body:  # Claude and ChatGPT: true keeps the small fixed tool set
            fields["lean"] = None if body["lean"] is None else flag(body["lean"])
        if "acp" in body:  # an ACP agent: the command and its arguments
            command = body["acp"]
            if command is not None and (not isinstance(command, list) or not command
                                        or not all(isinstance(part, str) and part for part in command)):
                raise HTTPException(400, "acp must be a list of strings that holds the command and its arguments.")
            fields["acp"] = command
        services.settings.set_provider(provider_id, **fields)
        return next(row for row in await services.registry.overview() if row["id"] == provider_id)

    @app.delete("/api/providers/{provider_id}")
    async def delete_provider(provider_id: str):
        services.settings.remove_provider(provider_id)
        if services.settings.chat["provider"] == provider_id and services.registry.spec(provider_id) is None:
            services.settings.set_chat(provider=None, model=None)  # new chats go back to the first AI that is ready
        return {"ok": True}

    # --- sessions --------------------------------------------------------------

    @app.get("/api/sessions")
    async def sessions(q: str = "", project: str | None = None):
        # A side chat and a session another chat started belong to that chat and show under it, not in the list.
        cwd = normal_path(project) if project else None
        # Archived chats come too, with their own limit: the web UI shows them in a group of their own.
        # A side chat and a session another chat started show under that chat, not in the list.
        found = services.store.sessions(q, cwd=cwd) + services.store.sessions(q, cwd=cwd, archived=True)
        return {"sessions": [_public_session(s, agent, services) for s in found
                             if not s["state"].get("side_of") and not s["state"].get("parent")]}

    @app.post("/api/sessions")
    async def create_session(body: dict[str, Any] | None = None):
        folder = (body or {}).get("cwd") or default_cwd
        if not Path(folder).expanduser().is_dir():
            raise HTTPException(400, "That folder does not exist.")
        if (body or {}).get("cwd"):
            services.projects.touch(folder)  # a chat started in a project is a use of it
        return _public_session(services.store.create_session(cwd=normal_path(folder)), agent, services)

    @app.get("/api/sessions/{session_id}")
    async def session(session_id: str):
        found = services.store.session(session_id)
        if found is None:
            raise HTTPException(404, "No such chat.")
        messages = services.store.messages(session_id)
        # A side chat starts as a copy of its chat. The model gets the copy; the pane shows only the side chat's own messages.
        after = found["state"].get("fork_after") or 0
        return {"session": _public_session(found, agent, services),
                "messages": _named(services, [m for m in messages if m["id"] > after])}

    @app.post("/api/sessions/{session_id}/seen")
    async def seen(session_id: str):
        """The user looked at the chat: its news is read, and a mark as unread goes. Every UI shows the change."""
        if services.store.session(session_id) is None:
            raise HTTPException(404, "No such chat.")
        services.store.mark_seen(session_id)
        agent.changed(session_id)
        return _public_session(services.store.session(session_id), agent, services)

    @app.get("/api/sessions/{session_id}/file")
    async def session_file(session_id: str, path: str, request: Request):
        """Preview a file the chat works with: an image, a PDF or plain text. Every refusal is the same 404."""
        if not _origin_allowed(request.headers.get("origin"), request.headers.get("host")) \
                or request.headers.get("sec-fetch-site") == "cross-site":
            return JSONResponse({"detail": "Requests from other sites are not allowed."}, status_code=403)
        found = services.store.session(session_id)
        served = _preview(found, path, services.store.messages(session_id) if found else [])
        if served is None:
            raise HTTPException(404, "No such file.")
        target, media_type = served
        policy = previews.SANDBOX if media_type == "image/svg+xml" else "default-src 'none'; style-src 'unsafe-inline'"
        return FileResponse(target, media_type=media_type,
                            headers={"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff",
                                     "Content-Security-Policy": policy})

    @app.get("/api/sessions/{session_id}/preview")
    async def session_preview(session_id: str, path: str, request: Request):
        """A spreadsheet or Word file the chat works with, as data for the preview. The same rules as /file."""
        if not _same_site(request):
            return JSONResponse({"detail": "Requests from other sites are not allowed."}, status_code=403)
        found = services.store.session(session_id)
        served = _preview(found, path, services.store.messages(session_id) if found else [])
        if served is None:
            raise HTTPException(404, "No such file.")
        return await structured_preview(served[0])

    # --- artifacts -------------------------------------------------------------

    @app.get("/api/sessions/{session_id}/artifacts")
    async def artifacts(session_id: str, request: Request):
        """The chat's artifacts, newest change first, each with its versions."""
        if not _same_site(request):
            return JSONResponse({"detail": "Requests from other sites are not allowed."}, status_code=403)
        try:
            return {"artifacts": services.artifacts.list(session_id)}
        except ArtifactError as exc:
            raise HTTPException(404, str(exc)) from exc

    @app.get("/api/sessions/{session_id}/artifacts/{artifact_id}/{version}")
    async def artifact_file(session_id: str, artifact_id: str, version: int, request: Request):
        """One version of an artifact, as its own type. A page runs in a sandbox of its own."""
        if not _same_site(request):
            return JSONResponse({"detail": "Requests from other sites are not allowed."}, status_code=403)
        try:
            target, meta = services.artifacts.file(session_id, artifact_id, version)
        except ArtifactError as exc:
            raise HTTPException(404, str(exc)) from exc
        media_type = previews.content_type(target, b"")
        name = f"{artifact_id}{target.suffix}"
        return FileResponse(target, media_type=media_type,
                            headers={**previews.headers(media_type), "X-Artifact-Name": name})

    @app.patch("/api/sessions/{session_id}")
    async def rename_session(session_id: str, body: dict[str, Any]):
        if services.store.session(session_id) is None:
            raise HTTPException(404, "No such chat.")
        fields = {key: str(body[key]) for key in ("title", "cwd") if body.get(key)}
        marks = {key: body[key] for key in ("pinned", "unread", "archived") if key in body}
        if not all(isinstance(value, bool) for value in marks.values()):
            raise HTTPException(400, "pinned, unread and archived must be true or false.")
        if "section_id" in body:  # null takes the chat out of its section
            if body["section_id"] is not None and not isinstance(body["section_id"], str):
                raise HTTPException(400, "section_id must be the id of a section, or null.")
            marks["section_id"] = body["section_id"]
        if "cwd" in fields and not Path(fields["cwd"]).expanduser().is_dir():
            raise HTTPException(400, "That folder does not exist.")
        if "goal" in body:  # a goal keeps Jarvis working until it is met; null clears it
            current = services.store.session(session_id)
            fields["state"] = {**current["state"], "goal": str(body["goal"]).strip() or None if body["goal"] else None}
        try:
            services.store.mark_session(session_id, **marks)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        if fields:  # a mark alone must not move the chat in the list
            services.store.update_session(session_id, **fields)
        if "title" in fields:
            agent.titles.renamed(session_id, fields["title"])
        return _public_session(services.store.session(session_id), agent, services)

    @app.delete("/api/sessions/{session_id}")
    async def delete_session(session_id: str):
        session = services.store.session(session_id)
        state = session["state"] if session else {}
        parent = services.store.session(state["side_of"]) if state.get("side_of") else None
        if parent and parent["state"].get("side") == session_id:
            services.store.update_session(parent["id"], state={k: v for k, v in parent["state"].items() if k != "side"})
        starter = services.store.session(state["parent"]) if state.get("parent") else None
        if starter:
            children = [child for child in starter["state"].get("children") or [] if child != session_id]
            services.store.update_session(starter["id"], state={**starter["state"], "children": children})
            agent.changed(starter["id"])
        ok = False
        # The side chat and the sessions this chat started go with it.
        for target in [session_id, state.get("side"), *(state.get("children") or [])]:
            if not target:
                continue
            turn = agent.active(target)
            if turn:
                turn.cancel()
                await turn.wait()
            agent.forget(target)
            services.artifacts.forget(target)
            ok = services.store.delete_session(target) or ok
        return {"ok": ok}

    @app.post("/api/sessions/{session_id}/fork")
    async def fork_session(session_id: str):
        """The chat's side chat: a copy for a side question that leaves the original as it is. One per chat."""
        copy = agent.side_chat(session_id)
        if copy is None:
            raise HTTPException(404, "No such chat.")
        return _public_session(copy, agent, services)

    @app.post("/api/sessions/{session_id}/duplicate")
    async def duplicate_session(session_id: str):
        """Fork: a new chat in the list that starts with a copy of this chat's messages."""
        source = services.store.session(session_id)
        if source is None:
            raise HTTPException(404, "No such chat.")
        copy = services.store.fork_session(session_id, title=f"{source['title'] or 'New chat'} (fork)")
        return _public_session(copy, agent, services)

    @app.post("/api/sessions/{session_id}/stop")
    async def stop_session(session_id: str):
        """Stop the running turn of a chat, for example a session another chat started."""
        turn = agent.active(session_id)
        if turn:
            turn.cancel()
            await turn.wait()
        return {"ok": bool(turn)}

    @app.post("/api/sessions/{session_id}/undo")
    async def undo(session_id: str):
        """Put back the files Jarvis's own tools changed in the most recent turn that changed files."""
        if services.store.session(session_id) is None:
            raise HTTPException(404, "No such chat.")
        try:
            return agent.undo(session_id)
        except RuntimeError as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.post("/api/sessions/{session_id}/rewind")
    async def rewind(session_id: str, body: dict[str, Any]):
        """Go back to just before one of the user's messages. "Try again" is a rewind followed by a send."""
        if services.store.session(session_id) is None:
            raise HTTPException(404, "No such chat.")
        message_id = body.get("message_id")
        if not isinstance(message_id, int) or isinstance(message_id, bool):
            raise HTTPException(400, "message_id must be the id of one of your messages.")
        restore = body.get("restore_files", True)
        if not isinstance(restore, bool):
            raise HTTPException(400, "restore_files must be true or false.")
        try:
            return agent.rewind(session_id, message_id, restore)
        except RuntimeError as exc:
            raise HTTPException(409, str(exc)) from exc
        except LookupError as exc:
            raise HTTPException(404, str(exc)) from exc

    @app.post("/api/sessions/{session_id}/compact")
    async def compact(session_id: str):
        if agent.active(session_id):
            raise HTTPException(409, "Wait for the current turn to finish.")
        return {"message": await agent.compact(session_id)}

    # --- sections of the chat list --------------------------------------------

    @app.get("/api/sections")
    async def sections():
        return {"sections": services.store.sections()}

    @app.post("/api/sections")
    async def create_section(body: dict[str, Any]):
        try:
            return services.store.create_section(str(body.get("name") or ""))
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.delete("/api/sections/{section_id}")
    async def delete_section(section_id: str):
        return {"ok": services.store.delete_section(section_id)}

    # --- projects and folders --------------------------------------------------

    @app.get("/api/projects")
    async def projects():
        return {"projects": services.projects.list()}

    @app.post("/api/projects")
    async def open_project(body: dict[str, Any]):
        try:
            return services.projects.open(str(body.get("path") or ""))
        except ProjectError as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.delete("/api/projects")
    async def remove_project(path: str):
        """Take a project off the list. Its chats and the folder itself stay as they are."""
        return {"ok": services.projects.remove(path)}

    @app.delete("/api/projects/recent")
    async def dismiss_project(path: str):
        """Take a project off the recent list on the home screen. It stays in the chat list."""
        return {"ok": services.projects.dismiss(path)}
    def roots() -> list[Path]:
        """The folders the Files pane may show: the start folder, the projects and the folders chats work in."""
        paths = {default_cwd, *(row["path"] for row in services.projects.list()), *services.store.chat_folders()}
        found = []
        for path in paths:
            try:
                found.append(Path(path).expanduser().resolve())
            except (OSError, RuntimeError):
                continue
        return found

    def inside_root(root: str, path: str = "") -> tuple[Path, Path]:
        """(root, target) when the root is a known folder and the target is in it. Else 404, the same for all."""
        if not root or "\0" in root or "\0" in path:
            raise HTTPException(404, "No such file.")
        try:
            base = Path(root).expanduser().resolve()
            target = (base / path).resolve() if path else base
        except (OSError, RuntimeError) as exc:
            raise HTTPException(404, "No such file.") from exc
        if base not in roots() or not target.is_relative_to(base):
            raise HTTPException(404, "No such file.")
        return base, target

    async def structured_preview(target: Path) -> dict[str, Any]:
        try:
            if target.stat().st_size > _RAW_MAX:
                raise HTTPException(413, "This file is too large to preview.")
            return await asyncio.to_thread(previews.structured, target)
        except previews.PreviewError as exc:
            raise HTTPException(415, str(exc)) from exc
        except OSError as exc:
            raise HTTPException(403, "That file cannot be read.") from exc

    @app.get("/api/fs/raw/{key}/{path:path}")
    async def raw_file(key: str, path: str, request: Request):
        """A file of a known folder as it is, for the previews: pictures, video, audio, PDF, pages.

        ``key`` names the folder (GET /api/fs/key): a secret of this server, so another site cannot guess an
        address, and a page's relative links still resolve to the files beside it. A page in a sandboxed frame
        has no origin, so its requests count as cross-site and carry no referrer: the key is what lets them in.
        A page or SVG runs in a sandbox of its own, and unknown binary data is a download.
        """
        if not _origin_allowed(request.headers.get("origin"), request.headers.get("host")):
            return JSONResponse({"detail": "Requests from other sites are not allowed."}, status_code=403)
        base = next((root for root in roots() if hmac.compare_digest(raw_key(root), key)), None)
        if base is None:
            raise HTTPException(404, "No such file.")
        _, target = inside_root(str(base), path)
        if not target.is_file():
            raise HTTPException(404, "No such file.")
        try:
            if target.stat().st_size > _RAW_MAX:
                raise HTTPException(413, f"The file is larger than {_RAW_MAX // (1024 * 1024)} MB.")
            with target.open("rb") as handle:
                head = handle.read(8192)
        except OSError as exc:
            raise HTTPException(403, "That file cannot be read.") from exc
        media_type = previews.content_type(target, head)
        return FileResponse(target, media_type=media_type, headers=previews.headers(media_type))

    @app.get("/api/fs/preview")
    async def file_preview(root: str, path: str):
        """A spreadsheet (its sheets' first rows) or a Word file (as Markdown), for the preview."""
        _, target = inside_root(root, path)
        if not target.is_file():
            raise HTTPException(404, "No such file.")
        return await structured_preview(target)

    def raw_key(root: Path) -> str:
        return hmac.new(raw_secret, str(root).encode(), hashlib.sha256).hexdigest()[:32]

    @app.get("/api/fs/key")
    async def file_key(root: str):
        """The key that names a known folder in raw-file addresses (GET /api/fs/raw/{key}/{path})."""
        base, _ = inside_root(root)
        return {"key": raw_key(base)}

    @app.get("/api/fs/tree")
    async def file_tree(root: str, path: str = ""):
        """One folder of a project, for the Files pane: folders first, then files, sorted by name."""
        base, folder = inside_root(root, path)
        if not folder.is_dir():
            raise HTTPException(404, "No such folder.")
        entries = []
        try:
            with os.scandir(folder) as found:
                for entry in found:
                    if entry.name in _TREE_SKIP:
                        continue
                    try:
                        is_dir = entry.is_dir()
                        size = None if is_dir else entry.stat().st_size
                    except OSError:
                        continue
                    entries.append({"name": entry.name, "path": str((folder / entry.name).relative_to(base)),
                                    "dir": is_dir, "size": size})
        except PermissionError as exc:
            raise HTTPException(403, "Your account has no permission to read that folder.") from exc
        entries.sort(key=lambda item: (not item["dir"], item["name"].casefold()))
        return {"root": str(base), "path": "" if folder == base else str(folder.relative_to(base)),
                "entries": entries[:_TREE_MAX], "more": max(0, len(entries) - _TREE_MAX)}

    @app.get("/api/fs/read")
    async def read_file(root: str, path: str):
        """The text of a file in a project, for the file viewer. A binary file is reported, not sent."""
        _, target = inside_root(root, path)
        if not target.is_file():
            raise HTTPException(404, "No such file.")
        try:
            size = target.stat().st_size
            with target.open("rb") as handle:
                data = handle.read(_READ_MAX)
        except OSError as exc:
            raise HTTPException(403, "That file cannot be read.") from exc
        if b"\0" in data[:8192]:
            return {"path": path, "size": size, "binary": True, "text": "", "truncated": False}
        return {"path": path, "size": size, "binary": False, "text": data.decode("utf-8", errors="replace"),
                "truncated": size > _READ_MAX}

    @app.get("/api/info")
    async def info(session: str = "", folder: str = ""):
        """The info panel: where the chat works, how full its context is, and the connectors.

        The context breakdown is an estimate (about 4 characters to a token) except ``used`` and ``window``,
        which the provider reported after the last turn.
        """
        found = services.store.session(session) if session else None
        cwd = (found or {}).get("cwd") or folder or default_cwd
        context = ((found or {}).get("state") or {}).get("context") or {}
        tokens = lambda text: len(text) // 4  # noqa: E731
        memory = tokens((services.memory.prompt() or "") + (services.skills.prompt() or ""))
        system = max(0, tokens(system_prompt(services, services.settings.chat["persona"], cwd)) - memory)
        tool_rows = [{"name": tool.name, "description": tool.description, "parameters": tool.parameters}
                     for tool in services.tools(session or None)]
        tool_tokens = tokens(json.dumps(tool_rows))
        used = context.get("used")
        fixed = system + tool_tokens + memory
        if used and used >= fixed:
            messages = used - fixed
        else:  # no total yet, or one that left parts out: estimate the conversation from its text
            messages = tokens(json.dumps([m["content"] for m in services.store.messages(session)])) if found else 0
        window = context.get("window")
        if not window and found and found.get("provider"):
            setting = services.settings.provider(found["provider"]).get("context_window")
            window = setting if isinstance(setting, int) else None
        folder_path = Path(cwd)
        project = next((row for row in services.projects.list() if row["path"] == cwd), None)
        return {
            "folder": cwd, "project": project["name"] if project else None,
            "branch": git_branch(folder_path) if folder_path.is_dir() else None,
            "provider": (found or {}).get("provider"), "model": (found or {}).get("model"),
            "context": {"used": used, "window": window, "measured": bool(used),
                        "parts": {"messages": messages, "system": system, "tools": tool_tokens, "memory": memory}},
            "connectors": [{"name": row["name"], "ready": row["ready"], "tools": row["tools"], "error": row["error"]}
                           for row in services.connectors.status()],
        }

    @app.get("/api/fs/dirs")
    async def folders(path: str | None = None):
        """The sub-folders of a folder, for the folder browser. Names of folders only: no files, no contents."""
        return _list_folders(path)

    # --- memory, skills, knowledge ---------------------------------------------

    @app.get("/api/memory")
    async def memory():
        return {"user": services.memory.read("user"), "memory": services.memory.read("memory"),
                "skills": [{"name": s.name, "description": s.description} for s in services.skills.list()]}

    @app.put("/api/memory")
    async def set_memory(body: dict[str, Any]):
        try:
            for target in ("user", "memory"):
                if target in body:
                    services.memory.write(target, str(body[target]))
        except MemoryError_ as exc:
            raise HTTPException(400, str(exc)) from exc
        return await memory()

    @app.get("/api/memory/changes")
    async def memory_changes(limit: int = 50):
        """The newest memory changes first, with where each came from: chat, review or user."""
        return {"changes": services.memory.changes(max(1, min(limit, 300)))}

    @app.post("/api/memory/changes/{change_id}/undo")
    async def undo_memory_change(change_id: str):
        try:
            return {"change": services.memory.undo(change_id)}
        except MemoryError_ as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.get("/api/skills")
    async def skills():
        own = services.root / "skills"
        return {"skills": [{"name": s.name, "description": s.description, "body": s.body(),
                            "own": own in s.path.parents} for s in services.skills.list()]}

    @app.put("/api/skills/{name}")
    async def save_skill(name: str, body: dict[str, Any]):
        try:
            services.skills.save(name, str(body.get("description") or ""), str(body.get("body") or ""))
        except MemoryError_ as exc:
            raise HTTPException(400, str(exc)) from exc
        return await skills()

    @app.delete("/api/skills/{name}")
    async def delete_skill(name: str):
        return {"ok": services.skills.delete(name)}

    @app.get("/api/skills/search")
    async def search_skills(q: str):
        """Skill repositories from the public registry (GitHub topics)."""
        from ..runtime.memory import search_registry
        try:
            return {"results": await asyncio.to_thread(search_registry, q)}
        except MemoryError_ as exc:
            raise HTTPException(502, str(exc)) from exc

    @app.post("/api/skills/install")
    async def install_skill(body: dict[str, Any]):
        """Clone a skill repository into the user's skills folder. A skill is instructions: the user must read it."""
        url = str(body.get("url") or "")
        if not url.startswith("https://") or not url.endswith(".git"):
            raise HTTPException(400, "Give the https clone URL of a git repository.")
        target = services.root / "skills" / url.rstrip("/").split("/")[-1].removesuffix(".git")
        if target.exists():
            raise HTTPException(409, "A skill folder with that name already exists.")
        process = await asyncio.create_subprocess_exec("git", "clone", "--depth", "1", url, str(target),
                                                       stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.PIPE)
        _, error = await process.communicate()
        if process.returncode != 0:
            raise HTTPException(502, f"git clone failed: {error.decode(errors='replace').strip()[-200:]}")
        return await skills()

    @app.get("/api/workflows")
    async def workflows():
        return {"workflows": services.workflows.list()}

    @app.put("/api/workflows/{name}")
    async def save_workflow(name: str, body: dict[str, Any]):
        try:
            services.workflows.save(name, str(body.get("description") or ""), str(body.get("body") or ""))
        except MemoryError_ as exc:
            raise HTTPException(400, str(exc)) from exc
        return await workflows()

    @app.delete("/api/workflows/{name}")
    async def delete_workflow(name: str):
        return {"ok": services.workflows.delete(name)}

    @app.get("/api/connectors/presets")
    async def connector_presets():
        """Known servers the UI can offer with one click, for example Browser Pilot."""
        from ..runtime.connectors import PRESETS
        return {"presets": PRESETS}

    @app.get("/api/connectors")
    async def connectors():
        """MCP servers from settings with their live state. Header and environment values are never sent."""
        await services.connectors.ensure_started()
        live = {row["name"]: row for row in services.connectors.status()}
        rows = []
        for name, entry in services.settings.section("connectors").items():
            if not isinstance(entry, dict):
                continue
            state = live.get(name, {})
            rows.append({"name": name, "command": entry.get("command"), "args": entry.get("args") or [],
                         "url": entry.get("url"), "enabled": entry.get("enabled", True),
                         "env": sorted((entry.get("env") or {}).keys()), "headers": sorted((entry.get("headers") or {}).keys()),
                         "ready": bool(state.get("ready")), "tools": state.get("tools", 0), "error": state.get("error", "")})
        return {"connectors": rows, "tool_names": [tool.name for tool in services.connectors.tools()]}

    @app.get("/api/connectors/builtin")
    async def builtin_connectors():
        """Connectors that ship with Jarvis and are set up from the command line. No token is ever sent."""
        from ..integrations import google as workspace
        from ..integrations import telegram as bot

        has_token = bool(bot.bot_token(services.settings))
        users = len(bot.allowed_users(services.settings.section("telegram")))
        if not has_token:
            telegram = ("off", "Connect a bot that you make with @BotFather.", "jarvis telegram setup")
        elif not users:
            telegram = ("attention", "A bot token is set, but nobody is on the allow list.", "jarvis telegram setup")
        else:
            telegram = ("ready", f"Set up for {users} {'person' if users == 1 else 'people'}. Start the bot to use it.",
                        "jarvis telegram run")
        found = await asyncio.to_thread(workspace.google_state, 10)
        state = "ready" if found.state == "ready" else "off" if found.state == "missing" else "attention"
        guide = "https://github.com/rezaulhreza/jarvis/blob/main/docs/"
        return {"connectors": [
            {"id": "telegram", "label": "Telegram", "description": "Talk to Jarvis from Telegram.",
             "state": telegram[0], "message": telegram[1], "command": telegram[2], "services": [],
             "guide": guide + "telegram.md"},
            {"id": "google_workspace", "label": "Google Workspace",
             "description": "Use Gmail, Calendar, Drive, Docs, Sheets and more.",
             "state": state, "message": found.message, "services": list(found.services),
             "command": "jarvis google status" if state == "ready" else "jarvis google setup",
             "guide": workspace.GOOGLE_GUIDE},
        ]}

    @app.put("/api/connectors/{name}")
    async def save_connector(name: str, body: dict[str, Any]):
        if not name.replace("-", "").replace("_", "").isalnum():
            raise HTTPException(400, "A connector name is letters, digits, hyphens and underscores.")
        if not body.get("command") and not body.get("url"):
            raise HTTPException(400, "A connector needs a command or a URL.")
        section = services.settings.section("connectors")
        previous = section.get(name) if isinstance(section.get(name), dict) else {}
        entry: dict[str, Any] = {"enabled": bool(body.get("enabled", True))}
        if body.get("url"):
            entry["url"] = str(body["url"])
        else:
            entry["command"] = str(body["command"])
            entry["args"] = [str(a) for a in body.get("args") or []]
        for key in ("env", "headers"):
            # A value left out keeps what is stored, because the UI never receives stored values.
            given = body.get(key) if isinstance(body.get(key), dict) else None
            merged = {str(k): str(v) for k, v in (given if given is not None else previous.get(key) or {}).items() if v != ""}
            if merged:
                entry[key] = merged
        section[name] = entry
        services.settings.set_section("connectors", section)
        await services.reload_connectors()
        return await connectors()

    @app.delete("/api/connectors/{name}")
    async def delete_connector(name: str):
        section = services.settings.section("connectors")
        section.pop(name, None)
        services.settings.set_section("connectors", section)
        await services.reload_connectors()
        return await connectors()

    @app.get("/api/knowledge")
    async def knowledge():
        base = services.knowledge()
        sources, stats = await asyncio.gather(asyncio.to_thread(base.list_sources), asyncio.to_thread(base.stats))
        return {"stats": stats, "sources": [vars(source) if hasattr(source, "__dict__") else
                                            {k: getattr(source, k) for k in ("source", "title", "kind", "chunks", "updated_at")}
                                            for source in sources]}

    @app.post("/api/knowledge")
    async def add_knowledge(file: UploadFile = File(...)):
        from ..knowledge import KnowledgeError, extract_bytes
        data = await _read_upload(file)
        try:
            document = extract_bytes(data, file.filename or "document")
            result = await asyncio.to_thread(services.knowledge().add_text, document.text,
                                             file.filename or "document", document.title)
        except KnowledgeError as exc:
            raise HTTPException(400, str(exc)) from exc
        return {"source": result.source, "chunks": result.chunks, "status": result.status,
                "warning": services.knowledge().last_warning}

    @app.delete("/api/knowledge")
    async def remove_knowledge(source: str):
        return {"ok": await asyncio.to_thread(services.knowledge().remove, source)}

    # --- attachments, files, voice ---------------------------------------------

    @app.post("/api/attachments")
    async def attachment(file: UploadFile = File(...)):
        """Turn an uploaded file into a message block: an image as it is, a document as its text."""
        data = await _read_upload(file)
        name = file.filename or "file"
        kind = file.content_type or mimetypes.guess_type(name)[0] or ""
        if kind in _IMAGE_TYPES:
            return {"type": "image", "name": name, "media_type": kind, "data": base64.b64encode(data).decode()}
        from ..knowledge import KnowledgeError, extract_bytes
        from ..knowledge.extract import UnsupportedDocument
        try:
            document = extract_bytes(data, name)
        except UnsupportedDocument as exc:
            if exc.by_type:  # the knowledge-base wording ("cannot be indexed") reads wrong in a chat
                raise HTTPException(400, f"Jarvis cannot read {name} in a chat. Attach an image, a PDF, "
                                         "a DOCX file or a text file instead.") from exc
            raise HTTPException(400, str(exc)) from exc
        except KnowledgeError as exc:
            raise HTTPException(400, str(exc)) from exc
        return {"type": "document", "name": name, "text": document.text, "kind": document.kind}

    @app.get("/api/files")
    async def generated_file(path: str):
        """Serve a file Jarvis made (generated images). Nothing outside the generated folder."""
        root = (services.root / "generated").resolve()
        target = Path(path).resolve()
        if not target.is_relative_to(root) or not target.is_file():
            raise HTTPException(404, "No such file.")
        return FileResponse(target)

    @app.post("/api/voice/transcribe")
    async def transcribe(file: UploadFile = File(...), language: str | None = None):
        data = await _read_upload(file)
        text = await media.transcribe(services.registry, data, file.filename or "speech.webm",
                                      file.content_type or "audio/webm", language)
        return {"text": text}

    @app.post("/api/voice/clean")
    async def clean_transcript(body: dict[str, Any]):
        """The Try box in settings: what the saved voice settings make of a sentence."""
        text = str(body.get("text") or "")[:4000]
        return {"text": transcript.clean(text, services.settings.section("voice"))}

    @app.get("/api/voice/local")
    async def local_voice_status():
        """The built-in voice: its state, its size on disk and the download in progress."""
        return await asyncio.to_thread(local_voice.status, services.settings.section("voice"))

    @app.post("/api/voice/local/{action}")
    async def local_voice_action(action: str):
        if action not in _VOICE_ACTIONS:
            raise HTTPException(404, "Unknown voice action.")
        try:
            await asyncio.to_thread(_voice_action, action, services.settings.section("voice"))
        except local_voice.VoiceError as exc:
            raise HTTPException(400, str(exc)) from exc
        return await local_voice_status()

    @app.post("/api/voice/speak")
    async def speak(body: dict[str, Any]):
        text = str(body.get("text") or "").strip()
        if not text:
            raise HTTPException(400, "There is no text to speak.")
        stream = media.speak(services.registry, text[:4000], body.get("voice"))
        try:
            first = await stream.__anext__()  # fail here, with a JSON error, not in the middle of the audio
        except StopAsyncIteration:
            raise HTTPException(502, "The speech server sent no audio.") from None

        async def audio():
            yield first
            async for chunk in stream:
                yield chunk

        return StreamingResponse(audio(), media_type=media.speech_type(services.registry))

    # --- live turns ------------------------------------------------------------

    @app.websocket("/ws")
    async def live(socket: WebSocket):
        if not _origin_allowed(socket.headers.get("origin"), socket.headers.get("host")):
            await socket.close(code=1008)
            return
        await socket.accept()
        sockets.add(socket)
        followers: dict[str, asyncio.Task] = {}

        def follow(turn: Turn) -> None:
            previous = followers.get(turn.session_id)
            if previous and not previous.done():
                previous.cancel()

            async def pump() -> None:
                async for event in turn.events():
                    if not await _send(socket, event):
                        return

            followers[turn.session_id] = asyncio.create_task(pump())

        try:
            while True:
                message = await socket.receive_json()
                kind = message.get("type")
                session_id = message.get("session_id")
                if kind == "send":
                    content = _clean_content(message.get("content"))
                    if not content:
                        await _send(socket, {"type": "error", "message": "The message is empty."})
                        continue
                    if not session_id or services.store.session(session_id) is None:
                        folder = message.get("cwd")
                        if folder and (not isinstance(folder, str) or not Path(folder).expanduser().is_dir()):
                            await _send(socket, {"type": "error", "message": "That folder does not exist.",
                                                 "request_id": message.get("request_id")})
                            continue
                        if folder:
                            services.projects.touch(folder)  # a chat started in a project is a use of it
                        created = services.store.create_session(cwd=normal_path(folder) if folder else default_cwd)
                        session_id = created["id"]
                        await _send(socket, {"type": "session", "session": _public_session(created, agent, services),
                                             "request_id": message.get("request_id")})
                    overrides = {key: message[key] for key in ("provider", "model", "effort", "permission_mode", "persona")
                                 if message.get(key)}
                    try:
                        follow(agent.start_turn(session_id, content, **overrides))
                    except RuntimeError as exc:
                        await _send(socket, {"type": "error", "session_id": session_id, "message": str(exc)})
                elif kind == "subscribe":
                    turn = agent.active(session_id) if session_id else None
                    if turn:
                        follow(turn)
                elif kind == "approve":
                    turn = agent.active(session_id) if session_id else None
                    if turn:
                        turn.approve(str(message.get("id")), str(message.get("decision")))
                elif kind == "steer":
                    turn = agent.active(session_id) if session_id else None
                    content = _clean_content(message.get("content"))
                    accepted = bool(turn and content and turn.steer(content))
                    await _send(socket, {"type": "steer.result", "session_id": session_id, "accepted": accepted,
                                         "request_id": message.get("request_id")})
                elif kind == "answer":
                    turn = agent.active(session_id) if session_id else None
                    if turn:
                        turn.answer(str(message.get("id")), str(message.get("answer") or ""))
                elif kind == "cancel":
                    turn = agent.active(session_id) if session_id else None
                    if turn:
                        turn.cancel()
        except (WebSocketDisconnect, RuntimeError):
            pass  # the tab closed; turns keep running and are saved
        finally:
            sockets.discard(socket)
            for task in followers.values():
                task.cancel()

    @app.websocket("/ws/terminal")
    async def terminal(socket: WebSocket, cwd: str = "", cols: int = 80, rows: int = 24):
        """The user's shell in a pseudo-terminal. Only for a page on this machine, from this machine."""
        if not _origin_allowed(socket.headers.get("origin"), socket.headers.get("host")) \
                or not socket.client or socket.client.host not in _LOOPBACK:
            await socket.close(code=1008)
            return
        await socket.accept()
        if not pty_terminal.SUPPORTED:
            await _send(socket, {"type": "exit", "message": "The terminal needs macOS or Linux."})
            await socket.close()
            return
        folder = default_cwd
        if cwd:
            try:
                folder = str(inside_root(cwd)[1])
            except HTTPException:
                pass  # not a known folder: the start folder
        try:
            shell = pty_terminal.Terminal(folder, cols=cols, rows=rows)
        except (OSError, RuntimeError) as exc:
            await _send(socket, {"type": "exit", "message": f"The terminal could not start: {exc}"})
            await socket.close()
            return

        async def pump() -> None:
            async for text in shell.output():
                if not await _send(socket, {"type": "output", "data": text}):
                    return
            await _send(socket, {"type": "exit", "message": "The shell exited."})

        reader = asyncio.create_task(pump())
        try:
            while True:
                kind, message = pty_terminal.parse(await socket.receive_json())
                if kind == "input" and isinstance(message.get("data"), str):
                    shell.write(message["data"])
                elif kind == "resize":
                    try:
                        shell.resize(int(message.get("cols") or 80), int(message.get("rows") or 24))
                    except (TypeError, ValueError):
                        pass
        except (WebSocketDisconnect, RuntimeError, ValueError):
            pass
        finally:
            reader.cancel()
            shell.close()

    # --- the web UI ------------------------------------------------------------

    dist = web_dist()

    @app.get("/{path:path}", include_in_schema=False)
    async def ui(path: str):
        if path.startswith("api/"):
            raise HTTPException(404, "Not found.")
        if dist is None:
            return JSONResponse({"detail": "The web UI is not built. Run: cd web && npm install && npm run build"},
                                status_code=503)
        target = (dist / path).resolve()
        if path and target.is_relative_to(dist) and target.is_file():
            return FileResponse(target)
        return FileResponse(dist / "index.html", headers={"Cache-Control": "no-cache"})

    return app


async def _send(socket: WebSocket, payload: dict[str, Any]) -> bool:
    try:
        await socket.send_json(payload)
        return True
    except (WebSocketDisconnect, RuntimeError):
        return False


async def _read_upload(file: UploadFile) -> bytes:
    data = await file.read(_MAX_UPLOAD + 1)
    if len(data) > _MAX_UPLOAD:
        raise HTTPException(413, "The file is larger than 25 MB.")
    if not data:
        raise HTTPException(400, "The file is empty.")
    return data


def _clean_content(content: Any) -> list[dict[str, Any]]:
    """Keep only the block types a user message may hold, with the fields each one needs."""
    cleaned: list[dict[str, Any]] = []
    for item in content if isinstance(content, list) else []:
        if not isinstance(item, dict):
            continue
        if item.get("type") == "text" and isinstance(item.get("text"), str) and item["text"].strip():
            cleaned.append({"type": "text", "text": item["text"]})
        elif item.get("type") == "image" and item.get("media_type") in _IMAGE_TYPES and isinstance(item.get("data"), str):
            cleaned.append({"type": "image", "media_type": item["media_type"], "data": item["data"],
                            "name": str(item.get("name") or "image")})
        elif item.get("type") == "document" and isinstance(item.get("text"), str):
            cleaned.append({"type": "document", "name": str(item.get("name") or "file"), "text": item["text"]})
    return cleaned


def _list_folders(path: str | None) -> dict[str, Any]:
    """A folder's visible sub-folders, sorted by name. The home folder when no path is given."""
    home = Path.home()
    folder = Path(path).expanduser() if path else home
    if not folder.is_dir():
        raise HTTPException(400, "That folder does not exist.")
    folder = folder.resolve()
    try:
        with os.scandir(folder) as entries:
            names = []
            for entry in entries:
                try:
                    if not entry.name.startswith(".") and entry.is_dir():
                        names.append(entry.name)
                except OSError:  # a broken link or an entry that went away
                    continue
    except PermissionError as exc:
        raise HTTPException(403, "Your account has no permission to read that folder.") from exc
    except OSError as exc:
        raise HTTPException(400, f"That folder cannot be read: {exc.strerror or exc}") from exc
    names.sort(key=lambda name: (name.casefold(), name))
    return {"path": str(folder), "parent": str(folder.parent) if folder.parent != folder else None, "home": str(home),
            "dirs": [{"name": name, "path": str(folder / name)} for name in names]}


def _public_session(session: dict[str, Any] | None, agent: Agent | None = None,
                    services: Services | None = None) -> dict[str, Any]:
    session = session or {}
    state = session.get("state") or {}
    return {"id": session.get("id"), "title": session.get("title") or "New chat", "cwd": session.get("cwd"),
            "provider": session.get("provider"), "model": session.get("model"),
            **({"model_name": services.registry.known_name(session.get("provider"), session.get("model"))}
               if services else {}),
            "created_at": session.get("created_at"), "updated_at": session.get("updated_at"),
            "context": state.get("context"), "compacted": bool(state.get("compact")), "todos": state.get("todos") or [],
            "goal": state.get("goal"), "side_of": state.get("side_of"), "side": _side(state, services),
            # A session another chat started: that chat's id and the session's state; on a chat, the ones it started.
            "parent": state.get("parent"), "children": state.get("children") or [],
            "run": agent.run_state(session) if agent and session.get("id") else state.get("run"),
            "activity": _activity(session, agent),
            # Tokens and cost so far (llm/pricing.py totals), saved after each turn. None before the first one.
            "totals": state.get("totals"),
            "pinned": bool(session.get("pinned")), "unread": bool(session.get("unread")),
            "archived": bool(session.get("archived")), "section_id": session.get("section_id"),
            "pull_requests": session.get("pull_requests") or [],
            "busy": bool(agent and session.get("id") and agent.active(session["id"])),
            # The turn waits for the user: an approval or a question.
            "waiting": bool(agent and session.get("id") and (turn := agent.active(session["id"])) and turn.waiting),
            # When the latest turn ended and how, and when the user last opened the chat (the state dots).
            "finished_at": session.get("finished_at") or 0, "ended": session.get("ended"),
            "seen_at": session.get("seen_at") or 0}


def _side(state: dict[str, Any], services: Services | None) -> str | None:
    """The chat's side chat, once it has a message of its own. A side chat that is only the copy is not shown."""
    side = state.get("side")
    if not side or services is None:
        return side
    found = services.store.session(side)
    if found is None or not services.store.count_messages(side, found["state"].get("fork_after") or 0):
        return None
    return side


def _named(services: Services, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Each answer with the name of its model. Chats saved before 1.1 have only the id."""
    for message in messages:
        meta = message.get("meta") or {}
        if meta.get("model") and not meta.get("model_name"):
            meta["model_name"] = services.registry.known_name(meta.get("provider"), meta["model"])
    return messages
def _activity(session: dict[str, Any], agent: Agent | None) -> str | None:
    """What a running session another chat started does now, from its latest tool call."""
    turn = agent.active(session["id"]) if agent and session.get("id") else None
    return (turn.activity or None) if turn and session.get("state", {}).get("parent") else None


def _check_route(services: Services, name: str, value: Any) -> None:
    """A route setting is empty, a provider, or provider/model with a provider Jarvis knows. Else answer 400."""
    if value in (None, ""):
        return
    if not isinstance(value, str) or not value.strip():
        raise HTTPException(400, f"{name} must be a provider or provider/model, written as text.")
    if services.registry.split_route(value.strip()) is None:
        provider = value.strip().partition("/")[0]
        raise HTTPException(400, f"{name} must be a provider or provider/model. Jarvis has no provider called {provider}.")


_VOICE_ACTIONS = ("download", "unload", "disable", "enable", "reinstall")


def _voice_action(action: str, section: dict[str, Any]) -> None:
    """One change to the built-in voice. Downloads run in the background; ``status`` shows their progress."""
    if action == "unload":
        local_voice.unload()
    elif action == "disable":
        local_voice.disable()
    elif action == "enable":
        local_voice.enable()
        local_voice.autostart(section)
    else:
        local_voice.require_engine()  # before re-install deletes anything
        if action == "reinstall":
            local_voice.remove_models()
            local_voice.enable()
        elif local_voice.is_disabled():
            raise local_voice.VoiceError(local_voice.OFF_MESSAGE)
        local_voice.background.start()


def _sections(services: Services) -> dict[str, dict[str, Any]]:
    """Feature settings for the UI. Secrets are reported as set or not set, never sent."""
    out: dict[str, dict[str, Any]] = {}
    for name, keys in _SECTIONS.items():
        stored = services.settings.section(name)
        out[name] = {key: (bool(stored.get(key)) if key in _SECRET_FIELDS else stored.get(key)) for key in keys
                     if isinstance(stored.get(key), (str, type(None)))}
    out["voice"].update(transcript.settings_of(services.settings.section("voice")))
    merged = computer.settings_of(services.settings.section("computer"))
    out["computer"] = {key: merged[key] for key in _COMPUTER_FIELDS}
    return out


def _words_update(current: dict[str, Any], body: dict[str, Any]) -> dict[str, Any]:
    """The voice section with the word settings from ``body``. A default value is not written to the file."""
    updated = dict(current)
    for key, check, expected in (
        ("replace", lambda value: isinstance(value, dict) and all(
            heard.strip() and isinstance(written, str) for heard, written in value.items()),
         "a map of heard phrase to written form"),
        ("vocabulary", lambda value: isinstance(value, list) and all(isinstance(word, str) for word in value),
         "a list of words"),
        ("remove_fillers", lambda value: isinstance(value, bool), "true or false"),
    ):
        if key not in body:
            continue
        if body[key] is not None and not check(body[key]):
            raise HTTPException(400, f"{key} must be {expected}.")
        value = transcript.settings_of({key: body[key]})[key]
        if value == transcript.settings_of({})[key]:
            updated.pop(key, None)
        else:
            updated[key] = value
    return updated


_COMPUTER_FIELDS = ("enabled", "pointer", "max_actions")
MAX_COMPUTER_ACTIONS = 500


def _computer_update(current: dict[str, Any], body: dict[str, Any]) -> dict[str, Any]:
    """The computer section with the typed values from ``body``. None puts a value back to its default."""
    updated = dict(current)
    for key in ("enabled", "pointer"):
        if key not in body:
            continue
        if body[key] is None:
            updated.pop(key, None)
        elif isinstance(body[key], bool):
            updated[key] = body[key]
        else:
            raise HTTPException(400, f"{key} must be true or false.")
    if "max_actions" in body:
        value = body["max_actions"]
        if value is None:
            updated.pop("max_actions", None)
        elif isinstance(value, int) and not isinstance(value, bool) and 1 <= value <= MAX_COMPUTER_ACTIONS:
            updated["max_actions"] = value
        else:
            raise HTTPException(400, f"max_actions must be a whole number from 1 to {MAX_COMPUTER_ACTIONS}.")
    return updated


def serve(host: str = "127.0.0.1", port: int = 7777, cwd: str | None = None) -> None:
    import uvicorn

    uvicorn.run(create_app(cwd=cwd), host=host, port=port, log_level="warning")
