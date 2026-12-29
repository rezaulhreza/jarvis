"""Connectors: tools from MCP servers.

Settings name the servers under ``connectors``. Each one is either a local
command (stdio) or a URL (streamable HTTP). Their tools join Jarvis's own, so
every provider can use them.
"""

from __future__ import annotations

import asyncio
import logging
import os
import re
from pathlib import Path
from typing import Any

from .tools import Tool, ToolContext, ToolResult, child_env, clip

log = logging.getLogger("jarvis.connectors")
_START_TIMEOUT = 30
_CALL_TIMEOUT = 300


class Connectors:
    def __init__(self, config: dict[str, Any]):
        self.config = {name: entry for name, entry in config.items()
                       if isinstance(entry, dict) and entry.get("enabled", True)}
        self._sessions: dict[str, Any] = {}
        self._listed: dict[str, list[Any]] = {}
        self._errors: dict[str, str] = {}
        self._tasks: list[asyncio.Task] = []
        self._stop: asyncio.Event | None = None
        self._started = False

    async def ensure_started(self) -> None:
        """Connect to every server once. A server that fails is reported, and the rest still work."""
        if self._started:
            return
        self._started = True
        if not self.config:
            return
        try:
            import mcp  # noqa: F401
        except ImportError:
            self._errors = {name: "Connectors need the mcp package: pip install 'jarvis-ai-assistant[connectors]'"
                            for name in self.config}
            return
        self._stop = asyncio.Event()
        ready = []
        for name, entry in self.config.items():
            event = asyncio.Event()
            ready.append(event)
            # Each connection lives in its own task: an MCP transport must be opened and closed by the same task.
            self._tasks.append(asyncio.create_task(self._serve(name, entry, event)))
        await asyncio.gather(*(self._wait(name, event) for name, event in zip(self.config, ready, strict=True)))

    async def _wait(self, name: str, event: asyncio.Event) -> None:
        try:
            await asyncio.wait_for(event.wait(), _START_TIMEOUT)
        except asyncio.TimeoutError:
            self._errors.setdefault(name, f"The server did not answer in {_START_TIMEOUT} seconds.")

    async def _serve(self, name: str, entry: dict[str, Any], ready: asyncio.Event) -> None:
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client
        assert self._stop is not None
        try:
            if entry.get("url"):
                import httpx2
                from mcp.client.streamable_http import streamable_http_client
                headers = {str(k): str(v) for k, v in (entry.get("headers") or {}).items()}
                client = httpx2.AsyncClient(headers=headers, timeout=httpx2.Timeout(30, read=_CALL_TIMEOUT))
                transport = streamable_http_client(str(entry["url"]), http_client=client)
            elif entry.get("command"):
                environment = child_env({str(k): str(v) for k, v in (entry.get("env") or {}).items()})
                parameters = StdioServerParameters(command=str(entry["command"]),
                                                   args=[str(a) for a in entry.get("args") or []], env=environment)
                transport = stdio_client(parameters, errlog=open(os.devnull, "w", encoding="utf-8"))  # noqa: SIM115
            else:
                raise ValueError("A connector needs `command` or `url`.")
            async with transport as streams:
                async with ClientSession(streams[0], streams[1]) as session:
                    await session.initialize()
                    self._listed[name] = list((await session.list_tools()).tools)
                    self._sessions[name] = session
                    ready.set()
                    await self._stop.wait()
        except asyncio.CancelledError:
            raise
        except BaseException as exc:  # a connector must never take the app down
            self._errors[name] = start_error(exc, entry)
            log.warning("connector %s failed: %s", name, exc)
        finally:
            self._sessions.pop(name, None)
            self._listed.pop(name, None)
            ready.set()

    def tools(self) -> list[Tool]:
        return [self._wrap(server, item) for server, listed in self._listed.items() for item in listed]

    def _wrap(self, server: str, item: Any) -> Tool:
        async def run(arguments: dict[str, Any], context: ToolContext) -> ToolResult:
            session = self._sessions.get(server)
            if session is None:
                return ToolResult(f"The connector {server} is not connected.", True)
            try:
                result = await session.call_tool(item.name, arguments, read_timeout_seconds=_CALL_TIMEOUT)
            except Exception as exc:  # the server or the transport failed
                return ToolResult(f"{server} failed: {_first_line(exc)}", True)
            parts: list[str] = []
            pictures: list[dict[str, Any]] = []
            for part in getattr(result, "content", None) or []:
                kind = getattr(part, "type", "content")
                if kind == "image" and getattr(part, "data", None):
                    # The model sees the picture itself, so it passes through instead of a placeholder.
                    media_type = getattr(part, "mime_type", None) or getattr(part, "mimeType", None) or "image/png"
                    pictures.append({"media_type": media_type, "data": part.data})
                    continue
                parts.append(getattr(part, "text", None) or f"[{kind}]")
            text = clip("\n".join(parts)) or ("(image)" if pictures else "(no output)")
            failed = getattr(result, "is_error", None) or getattr(result, "isError", None)  # mcp 2 uses snake case
            return ToolResult(text, bool(failed), images=pictures)

        parameters = dict(getattr(item, "inputSchema", None) or getattr(item, "input_schema", None) or {})
        parameters.setdefault("type", "object")
        parameters.setdefault("properties", {})
        annotations = getattr(item, "annotations", None)
        read_only = bool(getattr(annotations, "readOnlyHint", False) or getattr(annotations, "read_only_hint", False))
        name = re.sub(r"[^a-zA-Z0-9_-]", "_", f"{server}__{item.name}")[:64]
        # A tool that is not marked read-only can do anything, so it needs a yes. Not "exec": a `command`
        # argument means nothing here, so it must not make the call look like a harmless shell command.
        return Tool(name, f"[{server}] {item.description or item.name}", parameters,
                    "safe" if read_only else "connector", run, hosted=True)

    def status(self) -> list[dict[str, Any]]:
        return [{"name": name, "ready": name in self._sessions, "tools": len(self._listed.get(name, [])),
                 "error": self._errors.get(name, ""), "target": entry.get("url") or entry.get("command")}
                for name, entry in self.config.items()]

    async def close(self) -> None:
        if self._stop is not None:
            self._stop.set()
        if self._tasks:
            _, pending = await asyncio.wait(self._tasks, timeout=5)
            for task in pending:
                task.cancel()
        self._tasks.clear()
        self._started = False


NAME = re.compile(r"^[A-Za-z0-9_-]+$")


def connector_entry(command: str | None = None, args: list[str] | None = None, env: dict[str, str] | None = None,
                    url: str | None = None, headers: dict[str, str] | None = None) -> dict[str, Any]:
    """A settings entry for one MCP server: ``{command, args, env}`` or ``{url, headers}``."""
    if bool(command) == bool(url):
        raise ValueError("A connector needs either a command or a URL, not both.")
    if url:
        if not url.startswith(("http://", "https://")):
            raise ValueError("The URL must start with http:// or https://.")
        entry: dict[str, Any] = {"url": url}
        if headers:
            entry["headers"] = dict(headers)
        return entry
    entry = {"command": command, "args": list(args or [])}
    if env:
        entry["env"] = dict(env)
    return entry


async def probe(name: str, entry: dict[str, Any], call: str | None = None) -> dict[str, Any]:
    """Connect to one server, list its tools and optionally call one read-only tool. Then disconnect."""
    connectors = Connectors({name: entry})
    try:
        await connectors.ensure_started()
        row = connectors.status()[0] if connectors.status() else {"ready": False, "error": "Not started.", "tools": 0}
        names = [item.name for item in connectors._listed.get(name, [])]
        output = None
        if call and call in names:
            tool = next(t for t in connectors.tools() if t.name.endswith(f"__{call}"))
            output = (await tool.run({}, ToolContext())).output
        return {"ready": row["ready"], "error": row["error"], "tools": names, "output": output}
    finally:
        await connectors.close()


# Browser Pilot: an MCP bridge and a Chrome extension. Jarvis only connects to its bridge.
BROWSER_PILOT_PORT = 8790
# The public repository, as Browser Pilot's own README names it. Its README names none yet, so
# `jarvis browser-use` asks the user to install it by hand. Set this only from that README.
BROWSER_PILOT_REPOSITORY: str | None = None


def browser_pilot_url(port: int = BROWSER_PILOT_PORT) -> str:
    return f"http://127.0.0.1:{port}/mcp"


def browser_pilot_bridge() -> Path:
    """Where the Browser Pilot installer puts its bridge on macOS and Linux."""
    base = os.environ.get("XDG_DATA_HOME") or str(Path.home() / ".local" / "share")
    return Path(base) / "browser-pilot" / "bridge.py"


PRESETS: dict[str, dict[str, Any]] = {
    "browser": {"label": "Browser Pilot", "url": browser_pilot_url(),
                "description": "See and use web pages in a tab group of its own in your Chrome."},
}


def _cause(exc: BaseException) -> BaseException:
    inner = getattr(exc, "exceptions", None)
    return _cause(inner[0]) if inner else exc  # an exception group from the transport: the first cause is the useful one


def start_error(exc: BaseException, entry: dict[str, Any]) -> str:
    """Why a connector did not start, as a plain sentence for the user. Unknown faults keep their own first line."""
    cause = _cause(exc)
    command, url = str(entry.get("command") or ""), str(entry.get("url") or "")
    names = {kind.__name__ for kind in type(cause).__mro__}
    if isinstance(cause, FileNotFoundError) and command:
        return f"The command {command} was not found. Install it, or put its full path in the connector settings."
    if isinstance(cause, PermissionError):
        return (f"Permission to run {command} was refused. Check that the file can be run." if command
                else "Permission was refused. Check the connector's headers or key.")
    if isinstance(cause, TimeoutError) or names & {"TimeoutException", "ConnectTimeout", "ReadTimeout"}:
        return "The server did not answer in time."
    if url and (isinstance(cause, ConnectionError) or names & {"ConnectError", "NetworkError", "TransportError"}):
        return f"Jarvis could not reach {url}. Check that the server is running and that the URL is right."
    return _first_line(cause)


def _first_line(exc: BaseException) -> str:
    inner = getattr(exc, "exceptions", None)
    if inner:  # an exception group from the transport: the first cause is the useful one
        return _first_line(inner[0])
    text = str(exc).strip().splitlines()
    return (text[0] if text else exc.__class__.__name__)[:300]
