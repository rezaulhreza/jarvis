"""ChatGPT subscription, through Codex.

Jarvis talks to ``codex app-server`` (JSON-RPC lines on stdin and stdout). Codex
holds the ChatGPT sign-in and runs its own tools in its sandbox; commands and
file changes that need permission come back through ``request.approve``. Jarvis's
shared tools reach it through ``tool_host.py``.
"""

from __future__ import annotations

import asyncio
import json
import os
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

from ..runtime.tools import ToolContext, change_risk, child_env, find_program, kill_tree, own_group
from . import types as ev
from .base import Provider
from .catalog import flag
from .convert import images, one_line, picture_from_file, transcript, user_text
from .convert import picture as as_picture
from .tool_host import MCP_SERVER, ToolHost, no_proxy
from .types import Approval, Event, ModelInfo, ProviderError, Request, Status

_VERSION = "1.0.0"
_FOLDERS = ("~/.local/bin", "/opt/homebrew/bin", "/usr/local/bin")
_APP_CLI = "/Applications/Codex.app/Contents/Resources/codex-cli"
_READ_LIMIT = 16 * 1024 * 1024  # one JSON line can carry a whole file diff


def _folders() -> tuple[str, ...]:
    if os.name == "nt":  # npm puts the codex.cmd shim of a global install straight into %APPDATA%\npm
        return (os.path.join(os.environ["APPDATA"], "npm"),) if os.environ.get("APPDATA") else ()
    return _FOLDERS


def find_codex() -> str | None:
    found = find_program("codex", _folders())
    if found or os.name == "nt":
        return found
    # On macOS the ChatGPT desktop app carries Codex and names its entry point in a manifest.
    manifest = Path(_APP_CLI) / "codex-package.json"
    try:
        entry = json.loads(manifest.read_text(encoding="utf-8")).get("entrypoint")
        candidate = (Path(_APP_CLI) / entry).resolve()
        if candidate.is_relative_to(Path(_APP_CLI)) and os.access(candidate, os.X_OK):
            return str(candidate)
    except (OSError, ValueError, TypeError):
        pass
    return None


def codex_home() -> Path:
    return Path(os.environ.get("CODEX_HOME") or Path.home() / ".codex")


def app_server_args(lean: bool) -> list[str]:
    """The ``codex app-server`` arguments. Full (the default) keeps the user's plugins, apps and
    computer use. Their calls do not all come back as approval requests, so lean turns them off."""
    if lean:
        return ["app-server", "--disable", "plugins", "--disable", "apps", "--disable", "computer_use"]
    return ["app-server"]


class _AppServer:
    """One ``codex app-server`` process."""

    def __init__(self, executable: str, cwd: str | None, arguments: list[str]):
        self._executable = executable
        self._cwd = cwd
        self._arguments = arguments
        self._process: asyncio.subprocess.Process | None = None
        self._next_id = 0

    async def start(self) -> None:
        arguments = self._arguments
        # On Windows no console window appears. The executable may be npm's codex.cmd, which Windows runs
        # through cmd.exe. That is safe here because every argument is a fixed word.
        options = own_group() if os.name == "nt" else {}
        try:
            self._process = await asyncio.create_subprocess_exec(
                self._executable, *arguments, cwd=self._cwd, limit=_READ_LIMIT, stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL, env=child_env(no_proxy()), **options)
        except (OSError, NotImplementedError) as exc:
            raise ProviderError("not_installed", f"Codex could not start: {exc}", "Install Codex: npm i -g @openai/codex") from exc

    async def send(self, message: dict[str, Any]) -> None:
        assert self._process and self._process.stdin
        try:
            self._process.stdin.write((json.dumps(message) + "\n").encode())
            await self._process.stdin.drain()
        except (BrokenPipeError, ConnectionResetError) as exc:
            raise ProviderError("network", "Codex stopped.", "Try again.") from exc

    async def request(self, method: str, params: dict[str, Any]) -> int:
        self._next_id += 1
        await self.send({"id": self._next_id, "method": method, "params": params})
        return self._next_id

    async def read(self) -> dict[str, Any]:
        assert self._process and self._process.stdout
        while True:
            line = await self._process.stdout.readline()
            if not line:
                raise ProviderError("network", "Codex stopped.", "Try again.")
            try:
                message = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(message, dict):
                return message

    async def call(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        """Send a request and wait for its answer. Notifications in between are dropped."""
        request_id = await self.request(method, params)
        while True:
            message = await self.read()
            if message.get("id") == request_id and "method" not in message:
                if "error" in message:
                    raise _rpc_error(message["error"])
                return message.get("result") or {}

    async def close(self) -> None:
        process = self._process
        if process is None or process.returncode is not None:
            return
        if os.name == "nt":
            # terminate() would stop only the cmd.exe of the codex.cmd shim and leave Codex running.
            await asyncio.to_thread(kill_tree, process)
            return
        try:
            process.terminate()
            await asyncio.wait_for(process.wait(), 3)
        except (ProcessLookupError, asyncio.TimeoutError):
            _kill(process)
        except asyncio.CancelledError:
            _kill(process)  # a cancelled request must not leave Codex running
            raise


def _kill(process: asyncio.subprocess.Process) -> None:
    try:
        process.kill()
    except ProcessLookupError:
        pass


class CodexProvider(Provider):
    runs_tools = True

    async def status(self) -> Status:
        if find_codex() is None:
            return Status(False, "Codex not found", "Install Codex (npm i -g @openai/codex) or the ChatGPT app")
        if not (codex_home() / "auth.json").exists():
            return Status(False, "Not signed in", "Run: jarvis login chatgpt")
        return Status(True, "Signed in")

    async def _server(self, cwd: str | None, lean: bool = True) -> _AppServer:
        """A started app server. Model lists and limits need no plugins, so only a turn starts the full set."""
        executable = find_codex()
        if executable is None:
            raise ProviderError("not_installed", "Codex was not found.",
                                "Install Codex (npm i -g @openai/codex) or the ChatGPT app")
        server = _AppServer(executable, cwd, app_server_args(lean))
        await server.start()
        try:
            await server.call("initialize", {"clientInfo": {"name": "jarvis", "title": "Jarvis", "version": _VERSION}})
            await server.send({"method": "initialized"})
        except BaseException:
            await server.close()
            raise
        return server

    async def list_models(self) -> list[ModelInfo]:
        server = await self._server(None)
        try:
            result = await asyncio.wait_for(server.call("model/list", {}), 20)
        except asyncio.TimeoutError as exc:
            raise ProviderError("network", "Codex did not answer in time.", "Try again.") from exc
        finally:
            await server.close()
        models = []
        for row in result.get("data") or []:
            if row.get("hidden"):
                continue
            efforts = [e.get("reasoningEffort") for e in row.get("supportedReasoningEfforts") or [] if e.get("reasoningEffort")]
            models.append(ModelInfo(str(row.get("model") or row.get("id")), str(row.get("displayName") or ""),
                                    efforts=efforts, default=bool(row.get("isDefault"))))
        return models

    async def read_limits(self) -> dict[str, Any]:
        """The account's usage limits right now, without running a turn."""
        server = await self._server(None)
        try:
            result = await asyncio.wait_for(server.call("account/rateLimits/read", {}), 20)
        except asyncio.TimeoutError as exc:
            raise ProviderError("network", "Codex did not answer in time.", "Try again.") from exc
        finally:
            await server.close()
        snapshot = result.get("rateLimits") or {}
        return {"windows": _limit_windows(snapshot), "plan": snapshot.get("planType")}

    async def stream(self, request: Request) -> AsyncIterator[Event]:
        server = await self._server(request.cwd or None, request.plain or flag(self.config.get("lean")))
        host = ToolHost(request.extra_tools, request.cwd, request.approve) if request.extra_tools and not request.plain else None
        thread_id: str | None = None
        turn_id: str | None = None
        done = False
        try:
            # auto: Codex works inside its workspace sandbox and asks Jarvis before it leaves it.
            # bypass: the user turned approvals off, so Codex runs without its sandbox.
            bypass = request.permission_mode == "bypass"
            sandbox = "danger-full-access" if bypass else "workspace-write"
            policy = "never" if bypass else "on-request"
            if request.plain:
                sandbox, policy = "read-only", "never"
            common = {"model": request.model, "cwd": request.cwd or None, "sandbox": sandbox,
                      "approvalPolicy": policy, "developerInstructions": request.system or None}
            if host:
                await host.start()
                common["config"] = tool_config(host)
            previous = request.state.get("thread_id")
            seen = int(request.state.get("seen", 0)) if previous else 0
            if previous:
                try:
                    result = await server.call("thread/resume", {**common, "threadId": previous})
                    thread_id = result["thread"]["id"]
                except ProviderError:
                    seen = 0  # the thread is gone; start again and replay the history as text
            if thread_id is None:
                result = await server.call("thread/start", common)
                thread_id = result["thread"]["id"]
            yield ev.state({"thread_id": thread_id, "seen": len(request.messages)})
            if result.get("model"):
                yield ev.model(str(result["model"]))

            params: dict[str, Any] = {"threadId": thread_id, "input": _input(request, seen)}
            if request.effort:
                params["effort"] = request.effort
            start_id = await server.request("turn/start", params)

            failure: dict[str, Any] | None = None
            subagents = _SubAgents()
            changes: dict[str, list[str]] = {}  # file-change item -> its files, which the approval request leaves out
            while True:
                message = await (host.next(server.read) if host else server.read())
                if isinstance(message, Event):
                    yield message
                    continue
                method = message.get("method")
                if method is None:
                    if message.get("id") == start_id and "error" in message:
                        raise _rpc_error(message["error"])
                    continue
                payload = message.get("params") or {}
                if "id" in message:
                    await server.send({"id": message["id"], **(await _answer(method, payload, request, changes))})
                    continue
                _note_changes(changes, method, payload)  # also a sub-agent's
                if host and method in ("item/started", "item/completed"):  # also a sub-agent's: its approval needs the same id
                    item = payload.get("item") or {}
                    if item.get("type") == "mcpToolCall" and item.get("server") == MCP_SERVER:
                        if method == "item/started":
                            host.announce(str(item.get("tool")), item.get("arguments") or {}, item["id"])
                        else:
                            host.forget(item["id"])
                other = payload.get("threadId")
                if other and other != thread_id:  # a sub-agent's thread: never part of the answer
                    for event in subagents.heard(other, method, payload):
                        yield event
                    continue
                if method == "model/rerouted" and payload.get("toModel"):
                    yield ev.model(str(payload["toModel"]))
                elif method == "turn/started":
                    turn_id = (payload.get("turn") or {}).get("id")
                elif method == "item/agentMessage/delta":
                    yield ev.text_delta(payload.get("delta", ""))
                elif method in ("item/reasoning/summaryTextDelta", "item/reasoning/textDelta"):
                    yield ev.thinking_delta(payload.get("delta", ""))
                elif method == "item/reasoning/summaryPartAdded":
                    yield ev.thinking_delta("\n\n")
                elif method == "item/commandExecution/outputDelta":
                    yield ev.tool_output_delta(payload.get("itemId", ""), payload.get("delta", ""))
                elif method == "item/started":
                    for event in _item_started(payload.get("item") or {}):
                        yield event
                elif method == "item/completed":
                    item = payload.get("item") or {}
                    for event in [*subagents.collab(item), *_item_completed(item)]:
                        yield event
                elif method == "thread/tokenUsage/updated":
                    last = (payload.get("tokenUsage") or {}).get("last") or {}
                    cached = last.get("cachedInputTokens", 0)
                    yield ev.usage(max(last.get("inputTokens", 0) - cached, 0), last.get("outputTokens", 0),
                                   cache_read=cached,
                                   context_window=(payload.get("tokenUsage") or {}).get("modelContextWindow"))
                elif method == "account/rateLimits/updated":
                    windows = _limit_windows(payload.get("rateLimits") or {})
                    if windows:
                        yield ev.limits(windows, (payload.get("rateLimits") or {}).get("planType"))
                elif method == "error":
                    if payload.get("willRetry"):
                        yield ev.notice("Codex lost the connection and is trying again.", "warning")
                    else:
                        failure = payload.get("error") or {}
                elif method == "turn/completed":
                    done = True
                    turn = payload.get("turn") or {}
                    for event in subagents.unfinished():
                        yield event
                    yield ev.state({"thread_id": thread_id, "seen": len(request.messages) + 1})
                    if turn.get("status") == "failed":
                        raise _turn_error(turn.get("error") or failure or {})
                    yield ev.stop("end")
                    return
        finally:
            running = {"threadId": thread_id, "turnId": turn_id} if not done and thread_id and turn_id else None
            await asyncio.shield(_close(server, host, running))


async def _close(server: _AppServer, host: ToolHost | None, running: dict[str, Any] | None) -> None:
    """End the turn. The host goes first: after Stop, no shared tool may work on while Codex ends."""
    try:
        if host:
            await host.close()
        if running:
            await asyncio.wait_for(server.request("turn/interrupt", running), 2)
    except Exception:  # best effort: the process may be gone
        pass
    finally:
        await server.close()


def tool_config(host: ToolHost) -> dict[str, Any]:
    """Jarvis's shared tools as one more MCP server of the thread, next to the user's own servers.

    The host asks Jarvis about a call that needs approval, so Codex does not. A question to the user
    can take a while, so a call may run for a day.
    """
    return {f"mcp_servers.{MCP_SERVER}": {"url": host.url, "http_headers": host.headers,
                                          "default_tools_approval_mode": "approve", "tool_timeout_sec": 86_400}}


_ENDED = ("completed", "errored", "interrupted", "shutdown", "notFound")  # a sub-agent that will say no more
_EARLY_LIMIT = 500  # notifications kept for a thread before its spawn call names it


class _SubAgents:
    """Codex's sub-agents as the run events that ``delegate`` makes.

    A ``spawnAgent`` call starts one thread for each agent: that is one run. The thread's own
    notifications give the run's steps, its report and its end.
    """

    def __init__(self) -> None:
        self._open: dict[str, dict[str, Any]] = {}  # thread id -> {"call", "run", "report"}
        self._ended: set[str] = set()
        self._early: dict[str, list[tuple[str, dict[str, Any]]]] = {}

    def collab(self, item: dict[str, Any]) -> list[Event]:
        """A finished collaboration call of the chat's own thread."""
        if item.get("type") != "collabAgentToolCall":
            return []
        events: list[Event] = []
        if item.get("tool") == "spawnAgent":
            for number, thread in enumerate(item.get("receiverThreadIds") or [], 1):
                self._open[thread] = {"call": item["id"], "run": number, "report": ""}
                events.append(ev.run_start(item["id"], number, _agent_label(item)))
                for method, payload in self._early.pop(thread, []):
                    events += self.heard(thread, method, payload)
        for thread, state in (item.get("agentsStates") or {}).items():
            status = (state or {}).get("status")
            if thread in self._open and status in _ENDED:
                report = self._open[thread]["report"] or str(state.get("message") or "")
                ok = status == "completed" or (status == "shutdown" and bool(report))
                events.append(self._end(thread, "ok" if ok else "error", report))
        return events

    def heard(self, thread: str, method: str, payload: dict[str, Any]) -> list[Event]:
        run = self._open.get(thread)
        if run is None:
            early = self._early.setdefault(thread, [])
            if thread not in self._ended and len(early) < _EARLY_LIMIT and method in (
                    "item/started", "item/completed", "turn/completed"):
                early.append((method, payload))
            return []
        item = payload.get("item") or {}
        if method == "item/started" and (described := _describe(item)):
            return [ev.run_step(run["call"], run["run"], item["id"], described[0], one_line(described[1]))]
        if method == "item/completed":
            if item.get("type") == "agentMessage":
                run["report"] = str(item.get("text") or "") or run["report"]
                return []
            return [ev.run_step_result(run["call"], run["run"], e["id"], e["output"], e["is_error"])
                    for e in _item_completed(item) if e.type == "tool.result"]
        if method == "turn/completed":
            turn = payload.get("turn") or {}
            ok = turn.get("status") == "completed"
            report = run["report"] if ok else str((turn.get("error") or {}).get("message") or run["report"])
            return [self._end(thread, "ok" if ok else "error", report)]
        return []

    def unfinished(self) -> list[Event]:
        """Jarvis stops Codex when the turn ends, so a run that is still open will not report."""
        return [self._end(thread, "error", "The turn ended before this sub-agent reported.") for thread in list(self._open)]

    def _end(self, thread: str, status: str, report: str) -> Event:
        run = self._open.pop(thread)
        self._ended.add(thread)
        return ev.run_end(run["call"], run["run"], status, report)


def _agent_label(item: dict[str, Any]) -> str:
    lines = str(item.get("prompt") or "").strip().splitlines()
    line = " ".join(lines[0].split()) if lines else "Sub-agent"
    return line if len(line) <= 60 else line[:57].rstrip() + "…"


def _limit_windows(snapshot: dict[str, Any]) -> list[dict[str, Any]]:
    windows = []
    for key in ("primary", "secondary"):
        window = snapshot.get(key)
        if not isinstance(window, dict) or window.get("usedPercent") is None:
            continue
        minutes = window.get("windowDurationMins") or 0
        name = f"{minutes // 1440} days" if minutes >= 1440 else f"{minutes // 60} hours" if minutes >= 60 else key
        windows.append({"name": name, "used": window["usedPercent"] / 100, "resets_at": window.get("resetsAt")})
    return windows


def _input(request: Request, seen: int) -> list[dict[str, Any]]:
    last = request.messages[-1]
    earlier = request.messages[seen:-1]
    text = user_text(last)
    if earlier:
        text = (f"<conversation_so_far>\n{transcript(earlier)}\n</conversation_so_far>\n\n"
                f"Continue this conversation. The new message:\n\n{text}")
    items: list[dict[str, Any]] = [{"type": "text", "text": text or "(no text)", "text_elements": []}]
    for picture in images(last):
        items.append({"type": "image", "url": f"data:{picture['media_type']};base64,{picture['data']}"})
    return items


def _note_changes(changes: dict[str, list[str]], method: str | None, payload: dict[str, Any]) -> None:
    """Remember which files a file change is for."""
    item = payload.get("item") or {}
    if method == "item/started" and item.get("type") == "fileChange":
        item_id, listed = item.get("id"), item.get("changes")
    elif method == "item/fileChange/patchUpdated":
        item_id, listed = payload.get("itemId"), payload.get("changes")
    else:
        return
    paths = []
    for change in listed or []:
        kind = change.get("kind")
        paths += [change.get("path"), kind.get("move_path") if isinstance(kind, dict) else None]
    changes[str(item_id)] = [path for path in paths if path]


async def _answer(method: str, payload: dict[str, Any], request: Request,
                  changes: dict[str, list[str]]) -> dict[str, Any]:
    """Answer a request from Codex. Only command and file-change approvals are supported."""
    if method == "item/commandExecution/requestApproval":
        call = Approval(payload.get("itemId", "command"), "shell",
                        {"command": payload.get("command") or "", "reason": payload.get("reason") or ""}, "exec")
    elif method == "item/fileChange/requestApproval":
        # Codex asks when a change leaves its sandbox, so this is seldom an edit inside the working folder.
        item_id, root = payload.get("itemId", "change"), payload.get("grantRoot")
        arguments = {"reason": payload.get("reason") or "", "paths": [*changes.get(item_id, []), *([root] if root else [])]}
        risk = change_risk(arguments, ToolContext(cwd=request.cwd)) if changes.get(item_id) else "outside"
        call = Approval(item_id, "apply_patch", arguments, risk)
    else:
        return {"error": {"code": -32601, "message": f"Jarvis does not support {method}"}}
    allowed = request.approve is not None and await request.approve(call)
    return {"result": {"decision": "accept" if allowed else "decline"}}


def _item_started(item: dict[str, Any]) -> list[Event]:
    described = _describe(item)
    if described is None:
        return []
    name, arguments = described
    return [ev.tool_start(item["id"], name, "provider"), ev.tool_call(item["id"], name, arguments, origin="provider")]


def _item_completed(item: dict[str, Any]) -> list[Event]:
    kind = item.get("type")
    if kind == "agentMessage":
        return [ev.block({"type": "text", "text": item.get("text", "")})] if item.get("text") else []
    if kind == "reasoning":
        text = "\n\n".join(part for part in (item.get("summary") or []) if isinstance(part, str))
        return [ev.block({"type": "thinking", "text": text})] if text else []
    if _describe(item) is None:
        return []
    item_id = item["id"]
    if kind == "commandExecution":
        code = item.get("exitCode")
        failed = item.get("status") in ("failed", "declined") or (code is not None and code != 0)
        output = item.get("aggregatedOutput") or ("Declined." if item.get("status") == "declined" else "")
        return [ev.tool_result(item_id, output, failed, origin="provider",
                               meta={"exit_code": code, "duration_ms": item.get("durationMs")})]
    if kind == "fileChange":
        status = item.get("status")
        paths = ", ".join(str(change.get("path", "")) for change in item.get("changes") or [])
        return [ev.tool_result(item_id, f"{status}: {paths}" if paths else str(status),
                               status in ("failed", "declined"), origin="provider")]
    if kind == "mcpToolCall":
        error = item.get("error")
        result = item.get("result") if isinstance(item.get("result"), dict) else {}
        pictures = [found for part in result.get("content") or [] if isinstance(part, dict) and part.get("type") == "image"
                    for found in [as_picture(part.get("mimeType"), part.get("data"))] if found]
        if pictures:  # the pictures travel as images, not as base64 inside the text
            result = {**result, "content": [p for p in result.get("content") or [] if not (isinstance(p, dict) and p.get("type") == "image")]}
        failed = bool(error or result.get("isError"))
        if item.get("server") == MCP_SERVER and not error:  # Jarvis's own tool: the text it gave, as with any provider
            text = "\n".join(str(p.get("text") or "") for p in result.get("content") or [] if isinstance(p, dict))
        else:
            text = json.dumps(error or result or {}, ensure_ascii=False)[:8000]
        return [ev.tool_result(item_id, text, failed, origin="provider", images=pictures)]
    if kind == "webSearch":
        return [ev.tool_result(item_id, "", False, origin="provider")]
    if kind == "imageGeneration":
        path = item.get("savedPath")
        found = picture_from_file(path) if path else None
        return [ev.tool_result(item_id, path or "No image", not path, origin="provider",
                               meta={"image_path": path} if path else {}, images=[found] if found else [])]
    if kind == "imageView":
        found = picture_from_file(item.get("path"))
        return [ev.tool_result(item_id, str(item.get("path") or ""), found is None, origin="provider",
                               images=[found] if found else [])]
    failed = kind == "collabAgentToolCall" and item.get("status") in ("failed", "interrupted")
    return [ev.tool_result(item_id, str(item.get("status") or "done"), failed, origin="provider")]


def _describe(item: dict[str, Any]) -> tuple[str, dict[str, Any]] | None:
    """Name and arguments for the items that are tool calls. None for everything else."""
    kind = item.get("type")
    if not item.get("id"):
        return None
    if kind == "commandExecution":
        return "shell", {"command": item.get("command", "")}
    if kind == "fileChange":
        return "apply_patch", {"changes": [{"path": c.get("path"), "kind": (c.get("kind") or {}).get("type")
                                            if isinstance(c.get("kind"), dict) else c.get("kind")}
                                           for c in item.get("changes") or []]}
    if kind == "mcpToolCall":
        arguments = item.get("arguments")
        tool = str(item.get("tool", "tool"))
        name = tool if item.get("server") == MCP_SERVER else f"{item.get('server', 'mcp')}.{tool}"
        return name, arguments if isinstance(arguments, dict) else {}
    if kind == "webSearch":
        return "web_search", {"query": item.get("query", "")}
    if kind == "imageGeneration":
        return "image_generation", {"prompt": item.get("revisedPrompt") or ""}
    if kind == "imageView":
        return "view_image", {"path": item.get("path") or ""}
    if kind == "collabAgentToolCall" and item.get("tool") == "spawnAgent":
        # The name Claude Code's sub-agent tool has, so every UI shows it as a helper.
        return "Agent", {"description": _agent_label(item), "prompt": item.get("prompt") or ""}
    if kind in ("dynamicToolCall", "collabAgentToolCall"):
        arguments = item.get("arguments")
        return str(item.get("tool") or kind), arguments if isinstance(arguments, dict) else {}
    return None


def _rpc_error(error: Any) -> ProviderError:
    message = error.get("message") if isinstance(error, dict) else str(error)
    return _turn_error({"message": message})


def _turn_error(error: dict[str, Any]) -> ProviderError:
    message = str(error.get("message") or "Codex failed.")
    info = error.get("codexErrorInfo")
    code = info if isinstance(info, str) else (next(iter(info), "") if isinstance(info, dict) else "")
    lowered = message.lower()
    if code == "usageLimitExceeded" or "usage limit" in lowered:
        return ProviderError("quota", message, "Wait for the limit to reset, or switch provider with /model.")
    if code == "unauthorized" or "not signed in" in lowered or "login" in lowered:
        return ProviderError("signed_out", "Codex is not signed in.", "Run: jarvis login chatgpt")
    if code == "contextWindowExceeded":
        return ProviderError("context", "The conversation is too long for this model.", "Start a new chat.")
    if code in ("serverOverloaded", "internalServerError"):
        return ProviderError("overloaded", message, "Try again shortly.")
    if code in ("httpConnectionFailed", "responseStreamConnectionFailed", "responseStreamDisconnected"):
        return ProviderError("network", message, "Check the network connection.")
    return ProviderError("unknown", f"Codex: {message}")
