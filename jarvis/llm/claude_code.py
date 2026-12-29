"""Claude subscription, through the Claude Agent SDK.

The SDK drives Claude Code, which holds the claude.ai sign-in. Jarvis never sees
a token. Claude Code runs its own tools (Read, Edit, Bash, WebSearch); every call
that needs permission comes back to Jarvis through ``request.approve``.
"""

from __future__ import annotations

import asyncio
import importlib.util
import json
import os
import time
from collections.abc import AsyncIterator
from typing import Any

from ..runtime.tools import ToolContext, change_risk, child_env, find_program
from . import types as ev
from .base import Provider
from .catalog import flag
from .convert import images, one_line, picture, transcript, user_text
from .names import model_name
from .tool_host import MCP_SERVER, content_of
from .types import Approval, Event, ModelInfo, ProviderError, Request, Status

_TOOLS = ["Read", "Glob", "Grep", "Bash", "Edit", "Write", "WebSearch", "WebFetch", "Agent"]
# Any tool not named here (Bash, a plugin's tool) is "exec" and asks in auto mode. A tool of the user's MCP servers is
# "connector": it asks too, whatever its arguments say. The path of an "edit" decides whether it asks: see change_risk.
_RISK = {"Read": "safe", "Glob": "safe", "Grep": "safe", "WebSearch": "safe", "WebFetch": "safe", "Agent": "safe",
         "Task": "safe", "TodoWrite": "safe", "Skill": "safe", "ToolSearch": "safe", "LSP": "safe",
         "TaskOutput": "safe", "BashOutput": "safe", "ListMcpResourcesTool": "safe", "ReadMcpResourceTool": "safe",
         "Edit": "edit", "Write": "edit", "NotebookEdit": "edit"}
_AGENT_TOOLS = ("Agent", "Task")  # Claude Code's sub-agent tool: "Task" is its older name
# Jarvis asks its questions with its own ask_user tool, which every UI shows. Claude Code's own
# question tool needs answers put into the permission reply, which Jarvis does not do.
_FULL_DISALLOWED = ["AskUserQuestion"]
_ALIASES = ("opus", "fable", "sonnet", "haiku")  # Claude Code takes these for the newest model of each family
_EFFORTS = ["low", "medium", "high", "xhigh", "max"]
# A key in the environment would make Claude Code bill the API instead of the subscription.
_SCRUB = ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_BASE_URL")


# Where Claude Code finds Git Bash on Windows: the user's setting, not a leak from an outer session.
_KEEP = ("CLAUDE_CODE_GIT_BASH_PATH",)


def _child_env() -> dict[str, str]:
    scrub = {name: "" for name in _SCRUB if name in os.environ}
    # Variables of an outer Claude Code session must not leak into this one.
    scrub.update({name: "" for name in os.environ if name.startswith("CLAUDE_CODE_") and name not in _KEEP})
    # A packaged Linux app: Claude Code and the commands it runs get the user's library path, not the app's.
    library_path = child_env().get("LD_LIBRARY_PATH", "")
    if library_path != os.environ.get("LD_LIBRARY_PATH", ""):
        scrub["LD_LIBRARY_PATH"] = library_path
    return scrub


def _cli_path() -> str | None:
    """The user's own Claude Code when present, else the copy bundled with the SDK.

    A desktop app does not get the shell's PATH, so the usual install folders are checked too.
    On Windows only a native claude.exe counts: the SDK refuses to run npm's claude.cmd shim.
    """
    # The native installer puts claude.exe in %USERPROFILE%\.local\bin, which expanduser gives for "~".
    folders = ("~/.local/bin",) if os.name == "nt" else ("~/.local/bin", "~/.claude/local", "/opt/homebrew/bin", "/usr/local/bin")
    found = find_program("claude", folders, (".exe",))
    if found:
        return found
    try:
        package = importlib.util.find_spec("claude_agent_sdk")
    except (ImportError, ValueError):
        return None
    if package is None or not package.origin:
        return None
    bundled = os.path.join(os.path.dirname(package.origin), "_bundled", "claude.exe" if os.name == "nt" else "claude")
    return bundled if os.path.isfile(bundled) else None


class ClaudeCodeProvider(Provider):
    runs_tools = True

    def __init__(self, spec, config=None):
        super().__init__(spec, config)
        self._status: tuple[float, Status] | None = None

    async def status(self) -> Status:
        if self._status and time.monotonic() - self._status[0] < 30:
            return self._status[1]
        result = await self._check()
        self._status = (time.monotonic(), result)
        return result

    async def _check(self) -> Status:
        try:
            import claude_agent_sdk  # noqa: F401
        except ImportError:
            return Status(False, "Package not installed", "pip install 'jarvis-ai-assistant[claude]'")
        cli = _cli_path()
        if cli is None:
            return Status(False, "Claude Code not found", "Install it from claude.com/code")
        try:
            process = await asyncio.create_subprocess_exec(
                cli, "auth", "status", stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL,
                env={**os.environ, **_child_env()})
            output, _ = await asyncio.wait_for(process.communicate(), 15)
            info = json.loads(output.decode() or "{}")
        except (OSError, asyncio.TimeoutError, ValueError):
            return Status(False, "Could not check the sign-in", "Run: jarvis login claude")
        if not info.get("loggedIn"):
            return Status(False, "Not signed in", "Run: jarvis login claude")
        return Status(True, "Signed in")

    async def list_models(self) -> list[ModelInfo]:
        """The models and names Claude Code reports. When it reports none, the aliases it always takes."""
        default = self.config.get("model") or self.spec.default_model
        try:
            rows = await asyncio.wait_for(self._server_models(), 20)
        except Exception:  # not installed, an old Claude Code or no answer: the aliases still work
            rows = []
        models = []
        for row in rows:
            value = str(row.get("value") or "")
            if not value or value == "default":  # "default" repeats one of the others
                continue
            name = str(row.get("displayName") or "")
            efforts = row.get("supportedEffortLevels") or []
            models.append(ModelInfo(value, model_name(str(row.get("resolvedModel") or value), name),
                                    context_window=1_000_000 if value in _ALIASES else None,
                                    efforts=[str(e) for e in efforts], default=value == default))
        return models or [ModelInfo(alias, context_window=1_000_000, efforts=_EFFORTS, default=alias == default)
                          for alias in _ALIASES]

    async def _server_models(self) -> list[dict[str, Any]]:
        """The model list of Claude Code's start-up answer. No prompt is sent, so no model runs."""
        from claude_agent_sdk import ClaudeAgentOptions, ClaudeSDKClient

        cli = _cli_path()
        if cli is None:
            return []
        client = ClaudeSDKClient(ClaudeAgentOptions(cli_path=cli, env=_child_env(), setting_sources=[]))
        try:
            await client.connect()
            info = await client.get_server_info()
        finally:
            await client.disconnect()
        return [row for row in (info or {}).get("models") or [] if isinstance(row, dict)]

    async def stream(self, request: Request) -> AsyncIterator[Event]:
        try:
            from claude_agent_sdk import (
                AssistantMessage,
                ClaudeAgentOptions,
                ClaudeSDKClient,
                ClaudeSDKError,
                CLIConnectionError,
                CLINotFoundError,
                PermissionResultAllow,
                PermissionResultDeny,
                ProcessError,
                RateLimitEvent,
                ResultMessage,
                StreamEvent,
                SystemMessage,
                TextBlock,
                ThinkingBlock,
                ToolResultBlock,
                ToolUseBlock,
                UserMessage,
            )
        except ImportError as exc:
            raise ProviderError("not_installed", "The Claude subscription needs an extra package.",
                                "pip install 'jarvis-ai-assistant[claude]'") from exc

        async def can_use(name: str, arguments: dict[str, Any], context: Any):
            if request.approve is None:
                return PermissionResultDeny(message="No one is here to approve this.")
            risk = hosted_risk.get(name) or _RISK.get(name, "connector" if name.startswith("mcp__") else "exec")
            if risk == "edit" and name in _RISK:
                risk = change_risk(arguments, ToolContext(cwd=request.cwd))
            call = Approval(context.tool_use_id or f"claude_{name}", _display_name(name), arguments, risk)
            if await request.approve(call):
                return PermissionResultAllow()
            return PermissionResultDeny(message="The user declined this tool call.")

        hosted_risk = {f"mcp__{MCP_SERVER}__{tool.name}": tool.risk for tool in request.extra_tools}
        mcp_servers: dict[str, Any] = {}
        if request.extra_tools:
            mcp_servers[MCP_SERVER] = _host_tools(request.extra_tools, request.cwd)

        session_id = request.state.get("session_id")
        seen = int(request.state.get("seen", 0)) if session_id else 0
        options = ClaudeAgentOptions(**option_fields(request, flag(self.config.get("lean")), mcp_servers),
                                     cli_path=_cli_path(), can_use_tool=can_use, env=_child_env())

        prompt = _prompt(request, seen)
        streamed_tools: set[str] = set()
        open_tools: dict[int, str] = {}  # block index -> tool id, for the message being streamed
        subagents = _SubAgents()
        finished = False
        waited = False  # a turn ended while a background sub-agent was still running
        answering = ""  # the model id Claude Code reported last
        client = ClaudeSDKClient(options)
        try:
            await client.connect()
            await client.query(_as_stream(prompt))
            # Not receive_response: a background sub-agent outlives the first result. Claude Code keeps
            # it running and answers again when it reports, so the turn ends at a later result.
            async for message in client.receive_messages():
                if isinstance(message, StreamEvent):
                    if message.parent_tool_use_id:
                        continue  # a subagent's stream; its result arrives as a tool result
                    for event in _partial(message.event, streamed_tools, open_tools):
                        yield event
                elif isinstance(message, AssistantMessage):
                    if message.parent_tool_use_id:
                        for event in subagents.said(message.parent_tool_use_id, message.content):
                            yield event
                        continue
                    if message.error:
                        raise _assistant_error(str(message.error))
                    used_model = str(getattr(message, "model", "") or "")
                    if used_model and used_model != answering and not used_model.startswith("<"):
                        answering = used_model
                        yield ev.model(answering)
                    for item in message.content:
                        if isinstance(item, TextBlock):
                            yield ev.block({"type": "text", "text": item.text})
                        elif isinstance(item, ThinkingBlock):
                            yield ev.block({"type": "thinking", "text": item.thinking})
                        elif isinstance(item, ToolUseBlock):
                            if item.id not in streamed_tools:
                                yield ev.tool_start(item.id, _display_name(item.name), "provider")
                            yield ev.tool_call(item.id, _display_name(item.name), item.input or {}, origin="provider")
                            if item.name in _AGENT_TOOLS:
                                yield subagents.start(item.id, item.input or {})
                    used = message.usage or {}
                    if used:
                        yield ev.usage(used.get("input_tokens", 0), used.get("output_tokens", 0),
                                       cache_read=used.get("cache_read_input_tokens", 0),
                                       cache_write=used.get("cache_creation_input_tokens", 0),
                                       context_window=1_000_000)
                elif isinstance(message, UserMessage):
                    if not isinstance(message.content, list):
                        continue
                    if message.parent_tool_use_id:
                        for event in subagents.heard(message.parent_tool_use_id, message.content):
                            yield event
                        continue
                    results = [item for item in message.content if isinstance(item, ToolResultBlock)]
                    for item in results:
                        text, pictures = _result_parts(item.content)
                        if not pictures and len(results) == 1:
                            pictures = _pictures_from_tool_result(message.tool_use_result)
                        text, ended = subagents.returned(item.tool_use_id, text, bool(item.is_error),
                                                         message.tool_use_result if len(results) == 1 else None)
                        for event in ended:
                            yield event
                        yield ev.tool_result(item.tool_use_id, text, bool(item.is_error), origin="provider",
                                             images=pictures)
                elif isinstance(message, SystemMessage):
                    if message.subtype == "task_notification":  # how a background sub-agent reports
                        for event in subagents.notified(message.data, message):
                            yield event
                    started = str(message.data.get("model") or "") if message.subtype == "init" else ""
                    if started and started != answering:
                        answering = started
                        yield ev.model(answering)
                    if message.subtype == "init" and message.data.get("session_id"):
                        # Saved at once, so a stopped turn can still be resumed.
                        yield ev.state({"session_id": message.data["session_id"], "seen": len(request.messages)})
                elif isinstance(message, RateLimitEvent):
                    info = message.rate_limit_info
                    windows = _limit_windows(getattr(info, "raw", None) or {})
                    if windows:
                        yield ev.limits(windows)
                    if info.status == "allowed_warning":
                        yield ev.notice("The Claude subscription is close to its usage limit.", "warning")
                elif isinstance(message, ResultMessage):
                    yield ev.state({"session_id": message.session_id, "seen": len(request.messages) + 1})
                    if subagents.waiting() and not message.is_error:
                        waited = True
                        continue
                    finished = True
                    for event in subagents.unfinished():
                        yield event
                    if message.is_error:
                        raise _result_error(message)
                    yield ev.stop("refusal" if message.stop_reason == "refusal" else "end")
                    break
            if waited and not finished:  # Claude Code stopped before the sub-agent reported
                finished = True
                for event in subagents.unfinished():
                    yield event
                yield ev.stop("end")
        except CLINotFoundError as exc:
            raise ProviderError("not_installed", "Claude Code was not found.", "Install it from claude.com/code") from exc
        except (CLIConnectionError, ProcessError) as exc:
            raise ProviderError("network", f"Claude Code stopped: {exc}", "Run: jarvis login claude") from exc
        except ClaudeSDKError as exc:
            raise ProviderError("unknown", f"Claude Code: {exc}") from exc
        finally:
            if not finished:
                try:
                    await asyncio.shield(asyncio.wait_for(client.interrupt(), 3))
                except (Exception, asyncio.CancelledError):  # best effort: the process may be gone
                    pass
            try:
                await asyncio.shield(client.disconnect())
            except (Exception, asyncio.CancelledError):
                pass


class _SubAgents:
    """The turn's Agent calls, as the run events that ``delegate`` makes: one run for each call.

    A sub-agent's messages carry ``parent_tool_use_id``. Its tool calls are the run's steps. Its text
    is not part of the answer; the last of it is the report when Claude Code sends no other.
    """

    def __init__(self) -> None:
        self._said: dict[str, str] = {}  # an open run (the Agent call's id) -> the sub-agent's latest text
        self._owner: dict[str, str] = {}  # an Agent call made inside a run -> that run
        self._background: set[str] = set()  # runs whose tool result came before their report

    def start(self, tool_id: str, arguments: dict[str, Any]) -> Event:
        self._said[tool_id] = ""
        label = " ".join(str(arguments.get("description") or arguments.get("prompt") or "Task").split())
        return ev.run_start(tool_id, 1, label if len(label) <= 60 else label[:57].rstrip() + "…")

    def _run_of(self, parent: str) -> str | None:
        run = self._owner.get(parent, parent)
        return run if run in self._said else None

    def said(self, parent: str, content: list[Any]) -> list[Event]:
        """A sub-agent's own message: its tool calls and its text."""
        run = self._run_of(parent)
        if run is None:
            return []
        events = []
        for item in content:
            if hasattr(item, "name") and hasattr(item, "input"):
                if item.name in _AGENT_TOOLS:
                    self._owner[item.id] = run  # a sub-agent of a sub-agent shows in the same run
                events.append(ev.run_step(run, 1, item.id, _display_name(item.name), one_line(item.input or {})))
            elif getattr(item, "text", None) and parent == run:
                self._said[run] = item.text
        return events

    def heard(self, parent: str, content: list[Any]) -> list[Event]:
        """What goes back to a sub-agent: the results of its tool calls. Its task text is left out."""
        run = self._run_of(parent)
        if run is None:
            return []
        return [ev.run_step_result(run, 1, item.tool_use_id, _result_parts(item.content)[0], bool(item.is_error))
                for item in content if hasattr(item, "tool_use_id")]

    def returned(self, tool_id: str, text: str, is_error: bool, record: Any) -> tuple[str, list[Event]]:
        """The Agent call's own result: the text to keep for it, and the end of its run."""
        if tool_id not in self._said:
            return text, []
        record = record if isinstance(record, dict) else {}
        if record.get("status") == "async_launched":
            self._background.add(tool_id)
            return text, []
        report = _agent_report(record) or text or self._said[tool_id]
        return report, [self._end(tool_id, "error" if is_error else "ok", report)]

    def notified(self, data: dict[str, Any], message: Any) -> list[Event]:
        """Claude Code's note that a task ended. It ends a background run; the others end with their result."""
        tool_id = getattr(message, "tool_use_id", None) or data.get("tool_use_id")
        if tool_id not in self._background or tool_id not in self._said:
            return []
        status = getattr(message, "status", None) or data.get("status")
        report = getattr(message, "summary", None) or data.get("summary") or self._said[tool_id]
        return [self._end(tool_id, "ok" if status == "completed" else "error", str(report))]

    def waiting(self) -> bool:
        """Whether a background run is still open: Claude Code answers again when it reports."""
        return any(tool_id in self._said for tool_id in self._background)

    def unfinished(self) -> list[Event]:
        """Claude Code stops when the turn does, so a run that is still open will not report."""
        return [self._end(tool_id, "error", "The turn ended before this sub-agent reported.")
                for tool_id in list(self._said)]

    def _end(self, tool_id: str, status: str, report: str) -> Event:
        del self._said[tool_id]
        return ev.run_end(tool_id, 1, status, report)


def _agent_report(record: dict[str, Any]) -> str:
    """The sub-agent's own report in Claude Code's record of an Agent call, without Claude Code's notes."""
    content = record.get("content")
    if not isinstance(content, list):
        return ""
    texts = [str(item.get("text") or "") for item in content if isinstance(item, dict) and item.get("type") == "text"]
    return "\n".join(text for text in texts if not text.startswith("<tools-used-before-summary>")).strip()


def option_fields(request: Request, lean: bool, mcp_servers: dict[str, Any]) -> dict[str, Any]:
    """The ``ClaudeAgentOptions`` fields of a turn, without the callbacks and the process settings.

    Full (the default): Claude Code's own tools, system prompt, settings, plugins, skills and MCP
    servers, with Jarvis's prompt appended. Lean: a fixed tool list, Jarvis's prompt only and no
    user configuration. Jarvis's hosted tools (``mcp_servers``) are there in both modes.
    """
    fields: dict[str, Any] = {
        "model": request.model,
        "cwd": request.cwd or None,
        "mcp_servers": mcp_servers,
        "permission_mode": "default",  # every call that is not allowed already comes to can_use_tool
        "include_partial_messages": True,
        "resume": request.state.get("session_id"),
        "effort": request.effort,
    }
    if request.plain:
        fields.update(system_prompt=request.system or None, setting_sources=[], strict_mcp_config=True,
                      tools=[], max_turns=1)
        return fields
    if lean:
        hosted = [f"mcp__{MCP_SERVER}__{tool.name}" for tool in request.extra_tools]
        fields.update(system_prompt=request.system or None,
                      setting_sources=[],  # no user hooks, plugins or CLAUDE.md: Jarvis sets the context
                      strict_mcp_config=True, tools=_TOOLS + hosted)
        return fields
    prompt: dict[str, Any] = {"type": "preset", "preset": "claude_code"}
    if request.system:
        prompt["append"] = request.system
    # tools=None leaves Claude Code's default tool set. The user's settings files can hold
    # permission rules: an "allow" rule there approves a call before Jarvis is asked.
    fields.update(system_prompt=prompt, setting_sources=["user", "project", "local"], tools=None,
                  disallowed_tools=list(_FULL_DISALLOWED))
    return fields


def _limit_windows(raw: dict[str, Any]) -> list[dict[str, Any]]:
    names ={"five_hour": "5 hours", "seven_day": "7 days", "seven_day_opus": "7 days, Opus"}
    windows = []
    for key, window in (raw.get("unifiedWindows") or {}).items():
        if isinstance(window, dict) and isinstance(window.get("utilization"), (int, float)):
            windows.append({"name": names.get(key, key.replace("_", " ")), "used": float(window["utilization"]),
                            "resets_at": window.get("resetsAt")})
    return windows


def _display_name(name: str) -> str:
    prefix = f"mcp__{MCP_SERVER}__"
    return name[len(prefix):] if name.startswith(prefix) else name


def _partial(event: dict[str, Any], streamed_tools: set[str], open_tools: dict[int, str]) -> list[Event]:
    kind = event.get("type")
    index = event.get("index", 0)
    if kind == "message_start":
        open_tools.clear()
    elif kind == "content_block_start":
        started = event.get("content_block") or {}
        if started.get("type") in ("tool_use", "server_tool_use") and started.get("id"):
            streamed_tools.add(started["id"])
            open_tools[index] = started["id"]
            return [ev.tool_start(started["id"], _display_name(started.get("name", "")), "provider")]
    elif kind == "content_block_delta":
        delta = event.get("delta") or {}
        if delta.get("type") == "text_delta" and delta.get("text"):
            return [ev.text_delta(delta["text"])]
        if delta.get("type") == "thinking_delta" and delta.get("thinking"):
            return [ev.thinking_delta(delta["thinking"])]
        if delta.get("type") == "input_json_delta" and delta.get("partial_json") and index in open_tools:
            return [ev.tool_input_delta(open_tools[index], delta["partial_json"])]
    return []


def _prompt(request: Request, seen: int) -> list[dict[str, Any]]:
    """Content for the new user message, with any history this Claude session has not seen."""
    last = request.messages[-1]
    earlier = request.messages[seen:-1]
    text = user_text(last)
    if earlier:
        text = (f"<conversation_so_far>\n{transcript(earlier)}\n</conversation_so_far>\n\n"
                f"Continue this conversation. The new message:\n\n{text}")
    content: list[dict[str, Any]] = [
        {"type": "image", "source": {"type": "base64", "media_type": p["media_type"], "data": p["data"]}}
        for p in images(last)
    ]
    content.append({"type": "text", "text": text or "(no text)"})
    return content


async def _as_stream(content: list[dict[str, Any]]):
    yield {"type": "user", "message": {"role": "user", "content": content}, "parent_tool_use_id": None}


def _result_parts(content: Any) -> tuple[str, list[dict[str, str]]]:
    """The text and the pictures of a tool result. Claude Code sends the Messages API form:
    ``{"type": "image", "source": {"type": "base64", "media_type", "data"}}``."""
    if content is None:
        return "", []
    if isinstance(content, str):
        return content, []
    parts: list[str] = []
    pictures: list[dict[str, str]] = []
    for item in content:
        if not isinstance(item, dict):
            continue
        source = item.get("source") if isinstance(item.get("source"), dict) else {}
        found = picture(source.get("media_type"), source.get("data")) if item.get("type") == "image" else None
        if found:
            pictures.append(found)
        elif item.get("type") == "text":
            parts.append(item.get("text") or "")
        else:
            parts.append(f"[{item.get('type', 'content')}]")
    return "\n".join(p for p in parts if p), pictures


def _pictures_from_tool_result(value: Any) -> list[dict[str, str]]:
    """Claude Code's own record of a Read of an image: ``{"type": "image", "file": {"base64", "type"}}``."""
    if not isinstance(value, dict) or value.get("type") != "image" or not isinstance(value.get("file"), dict):
        return []
    found = picture(value["file"].get("type"), value["file"].get("base64"))
    return [found] if found else []


def _host_tools(tools: list[Any], cwd: str) -> Any:
    """Serve Jarvis's own tools (memory, knowledge, images) to Claude Code in-process."""
    from claude_agent_sdk import create_sdk_mcp_server
    from claude_agent_sdk import tool as sdk_tool

    from ..runtime.tools import ToolContext

    def wrap(item: Any) -> Any:
        @sdk_tool(item.name, item.description, item.parameters)
        async def handler(arguments: dict[str, Any]) -> dict[str, Any]:
            result = await item.run(arguments or {}, ToolContext(cwd=cwd))
            return {"content": content_of(result), "is_error": result.is_error}
        return handler

    return create_sdk_mcp_server(MCP_SERVER, "1.0.0", [wrap(item) for item in tools])


def _assistant_error(code: str) -> ProviderError:
    if code == "authentication_failed":
        return ProviderError("signed_out", "Claude Code is not signed in.", "Run: jarvis login claude")
    if code == "billing_error":
        return ProviderError("quota", "The Claude subscription cannot be used for this request.",
                             "Check the plan on claude.ai.")
    if code == "rate_limit":
        return ProviderError("quota", "The Claude subscription reached its usage limit.",
                             "Wait for the limit to reset, or switch model with /model.")
    if code == "server_error":
        return ProviderError("overloaded", "Claude is not available right now.", "Try again shortly.")
    return ProviderError("unknown", f"Claude Code reported: {code}")


def _result_error(message: Any) -> ProviderError:
    status = getattr(message, "api_error_status", None)
    text = (message.result or "; ".join(message.errors or []) or message.subtype or "The turn failed.").strip()
    lowered = text.lower()
    if status == 401 or "login" in lowered or "authenticat" in lowered:
        return ProviderError("signed_out", "Claude Code is not signed in.", "Run: jarvis login claude", status)
    if status == 429 or "usage limit" in lowered or "limit reached" in lowered:
        return ProviderError("quota", f"Claude subscription: {text}", "Wait for the limit to reset, or switch model.", status)
    if status and status >= 500:
        return ProviderError("overloaded", "Claude is not available right now.", "Try again shortly.", status)
    if message.subtype == "error_max_turns":
        return ProviderError("unknown", "Claude Code reached its step limit for one turn.", "Send 'continue'.")
    return ProviderError("unknown", f"Claude Code: {text}", status=status)
