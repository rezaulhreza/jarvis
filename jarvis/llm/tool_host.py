"""Jarvis's shared tools (memory, knowledge, connectors), served to an agent that runs its own tools.

Codex and ACP agents are separate programs, so they reach these tools over the Model Context Protocol.
A host lives for one turn. It listens on 127.0.0.1 only, and every request needs the turn's own token.
An agent that knows no HTTP servers gets the same host through ``tool_bridge.py``, over stdio.

The host asks Jarvis before a call that needs approval, so the agent must not ask a second time.
"""

from __future__ import annotations

import asyncio
import hmac
import json
import logging
import os
import re
import secrets
import socket
import sys
from collections.abc import AsyncIterator, Awaitable, Callable
from pathlib import Path
from typing import Any

from ..runtime.tools import Tool, ToolContext, ToolResult, clip, validate
from . import types as ev
from .types import Approval, ApproveFn, Event

log = logging.getLogger("jarvis.tool_host")

MCP_SERVER = "jarvis"  # the name the agent sees
_VERSIONS = ("2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05")  # newest first
_TICK = 10  # seconds between signs of life while a call runs: a question to the user can take minutes
_CLAIM_SECONDS = 0.3  # how long a call waits for the message that shows it
_LATE_SECONDS = 2  # a message that comes later than that is about another call
_PREFIX = re.compile(rf"(?:mcp[\W_]+)?{MCP_SERVER}[\W_]+(?=\w)")


def content_of(result: ToolResult) -> list[dict[str, Any]]:
    """A tool result as MCP content blocks."""
    return [{"type": "text", "text": result.output},
            *({"type": "image", "data": p["data"], "mimeType": p["media_type"]} for p in result.images)]


def no_proxy() -> dict[str, str]:
    """Environment for an agent, so that it reaches the host directly and never sends the token to a proxy."""
    names = ("NO_PROXY",) if os.name == "nt" else ("NO_PROXY", "no_proxy")
    environment = {}
    for name in names:
        given = os.environ.get(name) or next((os.environ[other] for other in names if os.environ.get(other)), "")
        hosts = [host.strip() for host in given.split(",") if host.strip()]
        environment[name] = ",".join(hosts if {"*", "127.0.0.1"} & set(hosts) else [*hosts, "127.0.0.1"])
    return environment


class ToolHost:
    def __init__(self, tools: list[Tool], cwd: str, approve: ApproveFn | None):
        self._tools = {tool.name: tool for tool in tools}
        self._cwd = cwd
        self._approve = approve
        self._token = secrets.token_urlsafe(32)
        self._server: Any = None
        self._calls: dict[asyncio.Task, tuple[str, Any]] = {}  # a running call -> the client's session and request id
        self._announced: list[tuple[str, dict[str, Any], str]] = []  # (tool, arguments, the agent's id for the call)
        self._prefix = f"{MCP_SERVER}_{secrets.token_hex(4)}"  # chat-wide unique ids; never part of the token
        self._numbers = 0
        self._events: list[Event] = []
        self._changed = asyncio.Event()  # an event waits
        self._late: list[tuple[str, dict[str, Any], float]] = []  # calls that got a card of their own, and when
        self._reading: asyncio.Future | None = None  # the read of the agent's next message
        self.url = ""

    async def start(self) -> None:
        import uvicorn

        listener = socket.socket()
        listener.bind(("127.0.0.1", 0))
        self.url = f"http://127.0.0.1:{listener.getsockname()[1]}/mcp"
        config = uvicorn.Config(self._app, interface="asgi3", lifespan="off", ws="none", log_config=None,
                                timeout_graceful_shutdown=1)
        config.load()
        self._server = uvicorn.Server(config)
        self._server.lifespan = config.lifespan_class(config)
        # Not serve(): it takes over the process's signal handlers, which belong to the UI.
        await self._server.startup(sockets=[listener])

    async def close(self) -> None:
        for call in list(self._calls):
            call.cancel()
        reading, self._reading = self._reading, None
        if reading is not None:
            reading.cancel()  # the provider reads the last messages itself
            await asyncio.gather(reading, return_exceptions=True)
        if self._calls:
            await asyncio.wait(list(self._calls), timeout=1)
        if self._server is not None:
            server, self._server = self._server, None
            await server.shutdown()

    # --- how an agent finds the host -------------------------------------------

    @property
    def headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self._token}"}

    def acp_server(self, http: bool) -> dict[str, Any]:
        """The host as an entry of ACP's ``mcpServers``. Every ACP agent takes stdio; HTTP is optional."""
        if http:
            return {"type": "http", "name": MCP_SERVER, "url": self.url,
                    "headers": [{"name": name, "value": value} for name, value in self.headers.items()]}
        # The packaged app is its own interpreter, and packaging/desktop_main.py knows this argument.
        arguments = ["--tool-bridge"] if getattr(sys, "frozen", False) else [
            "-I", str(Path(__file__).with_name("tool_bridge.py"))]
        return {"name": MCP_SERVER, "command": sys.executable, "args": arguments,
                "env": [{"name": "JARVIS_TOOLS_URL", "value": self.url},
                        {"name": "JARVIS_TOOLS_TOKEN", "value": self._token}]}

    # --- the agent's own view of a call ------------------------------------------

    def own_name(self, name: str) -> str | None:
        """The tool that an agent's name for it means, such as ``jarvis_memory`` or ``mcp__jarvis__memory``."""
        match = _PREFIX.match(name)
        rest = name[match.end():] if match else ""
        return rest if rest in self._tools else None

    def announce(self, name: str, arguments: dict[str, Any], call_id: str) -> None:
        """The agent showed a call under this id. The approval of the call then belongs to the same card."""
        if name not in self._tools:
            return
        now = asyncio.get_running_loop().time()
        self._late = [entry for entry in self._late if now - entry[2] < _LATE_SECONDS]
        # Some agents show a call before they know its arguments, so an empty message fits any call.
        late = next((entry for entry in self._late if entry[0] == name and (not arguments or entry[1] == arguments)), None)
        if late:  # the call came first and has its card: kept, this message would wait for the wrong call
            self._late.remove(late)
        else:
            self._announced.append((name, arguments, call_id))

    def forget(self, call_id: str) -> None:
        """The agent ended a call. When it never reached the host, no later call may take its card."""
        self._announced = [entry for entry in self._announced if entry[2] != call_id]

    async def next(self, read: Callable[[], Awaitable[dict[str, Any]]]) -> dict[str, Any] | Event:
        """The agent's next message from ``read``, or an event of the host when one comes first.

        The events are the calls the agent did not show itself, such as those a script of OpenCode makes.
        The provider adds them to its stream at once, so each has its card and its place in the chat.
        """
        if not self._events:
            if self._reading is None:
                self._reading = asyncio.ensure_future(read())
            self._changed.clear()
            changed = asyncio.ensure_future(self._changed.wait())
            try:
                await asyncio.wait({self._reading, changed}, return_when=asyncio.FIRST_COMPLETED)
            finally:
                changed.cancel()
        if self._events:
            return self._events.pop(0)
        reading, self._reading = self._reading, None
        assert reading is not None
        return reading.result()

    def _show(self, *events: Event) -> None:
        self._events += events
        self._changed.set()

    async def _claim(self, name: str, arguments: dict[str, Any]) -> str | None:
        """The agent's id for a call, or None when it shows none. Call and message can arrive in either order."""
        deadline = asyncio.get_running_loop().time() + _CLAIM_SECONDS
        while True:
            same = [entry for entry in self._announced if entry[0] == name]
            if same:
                entry = next((entry for entry in same if entry[1] == arguments), same[0])
                self._announced.remove(entry)
                return entry[2]
            if asyncio.get_running_loop().time() >= deadline:
                return None
            await asyncio.sleep(0.03)

    # --- MCP over HTTP -----------------------------------------------------------

    async def _app(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        from fastapi import Request
        response = await self._respond(Request(scope, receive))
        await response(scope, receive, send)

    async def _respond(self, request: Any) -> Any:
        from fastapi.responses import JSONResponse, Response, StreamingResponse

        given = request.headers.get("authorization", "")
        if "origin" in request.headers:  # a web page, never an agent
            return Response(status_code=403)
        if not hmac.compare_digest(given.encode(), self.headers["Authorization"].encode()):
            return Response(status_code=401)
        if request.method != "POST":  # the host starts no messages of its own, so there is no stream to open
            return Response(status_code=405, headers={"Allow": "POST"})
        try:
            message = json.loads(await request.body())
        except ValueError:
            message = None
        if not isinstance(message, dict):
            return JSONResponse(_error(None, -32700, "The request is not a JSON-RPC message."), 400)
        session = request.headers.get("mcp-session-id", "")  # two clients of one agent can use the same request ids
        if "id" not in message or "method" not in message:
            if message.get("method") == "notifications/cancelled":
                gone = (session, (message.get("params") or {}).get("requestId"))
                for call in [call for call, key in self._calls.items() if key == gone]:
                    call.cancel()  # the agent gave up: a late yes must not run the tool
            return Response(status_code=202)
        given_params = message.get("params")
        params: dict[str, Any] = given_params if isinstance(given_params, dict) else {}
        if message["method"] == "tools/call" and "text/event-stream" in request.headers.get("accept", ""):
            return StreamingResponse(self._stream(message["id"], params, session), media_type="text/event-stream")
        headers = {"Mcp-Session-Id": secrets.token_hex(8)} if message["method"] == "initialize" else None
        return JSONResponse(await self._answer(message["id"], message["method"], params, session), headers=headers)

    async def _answer(self, request_id: Any, method: str, params: dict[str, Any], session: str) -> dict[str, Any]:
        if method == "initialize":
            wanted = params.get("protocolVersion")
            result: dict[str, Any] = {"protocolVersion": wanted if wanted in _VERSIONS else _VERSIONS[0],
                                      "capabilities": {"tools": {}},
                                      "serverInfo": {"name": MCP_SERVER, "title": "Jarvis", "version": "1.0.0"}}
        elif method == "ping":
            result = {}
        elif method == "tools/list":
            result = {"tools": [{"name": tool.name, "description": tool.description, "inputSchema": tool.parameters,
                                 "annotations": {"readOnlyHint": tool.risk == "safe"}} for tool in self._tools.values()]}
        elif method == "tools/call":
            result = await self._run(params, (session, request_id))
        else:
            return _error(request_id, -32601, f"Jarvis does not support {method}")
        return {"jsonrpc": "2.0", "id": request_id, "result": result}

    async def _stream(self, request_id: Any, params: dict[str, Any], session: str) -> AsyncIterator[str]:
        """A tool call as server-sent events. Progress keeps a client that asks for it from giving up on a slow one."""
        token = (params.get("_meta") or {}).get("progressToken")
        call = asyncio.create_task(self._answer(request_id, "tools/call", params, session))
        ticks = 0
        try:
            while not (await asyncio.wait({call}, timeout=_TICK))[0]:
                ticks += 1
                yield ": still running\n\n" if token is None else _event(
                    {"jsonrpc": "2.0", "method": "notifications/progress", "params": {"progressToken": token, "progress": ticks}})
            if not call.cancelled():
                yield _event(call.result())
        finally:
            call.cancel()  # the agent hung up: nobody reads the answer

    async def _run(self, params: dict[str, Any], key: tuple[str, Any]) -> dict[str, Any]:
        task = asyncio.current_task()
        assert task is not None
        self._calls[task] = key
        try:
            result = await self._call(str(params.get("name") or ""), params.get("arguments") or {})
        finally:
            del self._calls[task]
        return {"content": content_of(result), "isError": result.is_error}

    async def _call(self, name: str, arguments: Any) -> ToolResult:
        tool = self._tools.get(name)
        if tool is None:
            return ToolResult(f"There is no tool called {name}.", True)
        if not isinstance(arguments, dict):
            return ToolResult("The arguments must be an object.", True)
        shown = await self._claim(name, arguments)  # before any check, so a bad call leaves no card behind for the next one
        if shown:
            return await self._allowed(tool, arguments, shown)
        self._late.append((name, arguments, asyncio.get_running_loop().time()))
        self._numbers += 1
        call_id = f"{self._prefix}_{self._numbers}"
        self._show(ev.tool_start(call_id, name, "provider"), ev.tool_call(call_id, name, arguments, origin="provider"))
        try:
            result = await self._allowed(tool, arguments, call_id)
        except asyncio.CancelledError:
            self._show(ev.tool_result(call_id, "The agent stopped waiting for this call.", True, origin="provider"))
            raise
        self._show(ev.tool_result(call_id, result.output, result.is_error, origin="provider", meta=result.meta,
                                  images=result.images))
        return result

    async def _allowed(self, tool: Tool, arguments: dict[str, Any], call_id: str) -> ToolResult:
        """Check a call and run it, after a yes when it needs one."""
        problem = validate(tool, arguments)
        if problem:
            return ToolResult(problem, True)
        context = ToolContext(cwd=self._cwd, call_id=call_id)
        call = Approval(call_id, tool.name, arguments, tool.risk_of(arguments, context))
        if self._approve is None or not await self._approve(call):
            return ToolResult("The user declined this tool call.", True)
        try:
            result = await tool.run(arguments, context)
        except Exception as exc:  # a tool bug is a tool error for the model, not a crash
            log.exception("tool %s failed", tool.name)
            return ToolResult(f"{tool.name} failed: {exc}", True)
        result.output = clip(result.output)
        return result


def _event(message: dict[str, Any]) -> str:
    return f"event: message\ndata: {json.dumps(message)}\n\n"


def _error(request_id: Any, code: int, text: str) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": request_id, "error": {"code": code, "message": text}}
