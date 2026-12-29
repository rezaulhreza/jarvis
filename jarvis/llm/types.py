"""Provider-neutral types: content blocks, stream events, requests and errors.

A conversation is a list of messages. A message is ``{"role", "content"}`` where
content is a list of blocks (plain dicts, so they go to SQLite and over the wire
unchanged). One assistant message holds a whole turn in order: text, thinking,
tool calls and their results.

Block types:
  text         {"type": "text", "text"}
  thinking     {"type": "thinking", "text"}
  image        {"type": "image", "media_type", "data"}            (base64)
  document     {"type": "document", "name", "text"}               (extracted text)
  tool_use     {"type": "tool_use", "id", "name", "input", "origin"}
  tool_result  {"type": "tool_result", "tool_use_id", "output", "is_error", "origin", "meta", "images"?}
               ``images`` is present only when the tool returned pictures: a list of
               {"media_type", "data"} (base64), for example a screenshot.
  opaque       {"type": "opaque"}                                  (provider-private)

``origin`` is "client" when Jarvis runs the tool and "provider" when the provider
ran it (Claude Code's own tools, Codex commands, server-side web search).
A block may carry ``raw`` and ``src``: the provider's own form of the block, sent
back unchanged to the same provider so signed thinking stays valid.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

from .names import model_name

Block = dict[str, Any]
Message = dict[str, Any]


@dataclass(slots=True)
class Event:
    """One step of a streamed turn. ``to_dict`` is the wire format for both UIs."""

    type: str
    data: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {"type": self.type, **self.data}

    def __getitem__(self, key: str) -> Any:
        return self.data[key]

    def get(self, key: str, default: Any = None) -> Any:
        return self.data.get(key, default)


# --- events a provider yields ------------------------------------------------

def text_delta(text: str) -> Event:
    return Event("text.delta", {"text": text})


def thinking_delta(text: str) -> Event:
    return Event("thinking.delta", {"text": text})


def tool_start(tool_id: str, name: str, origin: str = "client") -> Event:
    return Event("tool.start", {"id": tool_id, "name": name, "origin": origin})


def tool_input_delta(tool_id: str, delta: str) -> Event:
    return Event("tool.input.delta", {"id": tool_id, "delta": delta})


def tool_call(tool_id: str, name: str, input: dict[str, Any], origin: str = "client",
              invalid: str | None = None, **extra: Any) -> Event:
    data = {"id": tool_id, "name": name, "input": input, "origin": origin, **extra}
    if invalid:
        data["invalid"] = invalid
    return Event("tool.call", data)


def tool_output_delta(tool_id: str, text: str) -> Event:
    return Event("tool.output.delta", {"id": tool_id, "text": text})


def tool_result(tool_id: str, output: str, is_error: bool = False, origin: str = "client",
                meta: dict[str, Any] | None = None, images: list[dict[str, Any]] | None = None, **extra: Any) -> Event:
    data = {"id": tool_id, "output": output, "is_error": is_error, "origin": origin, "meta": meta or {}, **extra}
    if images:
        data["images"] = images
    return Event("tool.result", data)


def block(value: Block) -> Event:
    """A finished block to store. Replaces the text or thinking streamed before it."""
    return Event("block", {"block": value})


def usage(input_tokens: int = 0, output_tokens: int = 0, cache_read: int = 0, cache_write: int = 0,
          context_window: int | None = None, cost_usd: float | None = None) -> Event:
    return Event("usage", {"input": input_tokens, "output": output_tokens, "cache_read": cache_read,
                           "cache_write": cache_write, "context_window": context_window,
                           "cost_usd": cost_usd})


def model(model_id: str, name: str = "") -> Event:
    """The model that answers, as the provider reports it. ``name`` is the provider's own name for it, if any."""
    return Event("model", {"id": model_id, "name": name})


def notice(text: str, level: str = "info") -> Event:
    return Event("notice", {"level": level, "text": text})


def limits(windows: list[dict[str, Any]], plan: str | None = None) -> Event:
    """Usage limits of a subscription. A window is {"name", "used" (0 to 1), "resets_at" (epoch seconds)}."""
    return Event("limits", {"windows": windows, "plan": plan})


def state(data: dict[str, Any]) -> Event:
    """Provider-private state to keep with the session (for example a remote session id)."""
    return Event("state", {"state": data})


# --- events the agent adds ---------------------------------------------------
# A sub-agent run inside a tool call (``delegate``): ``id`` is the tool call, ``run`` the run's number in it.

def run_start(tool_id: str, run: int, label: str) -> Event:
    return Event("run.start", {"id": tool_id, "run": run, "label": label})


def run_step(tool_id: str, run: int, step_id: str, name: str, summary: str) -> Event:
    """A tool call the run makes."""
    return Event("run.step", {"id": tool_id, "run": run, "step": step_id, "name": name, "summary": summary})


def run_step_result(tool_id: str, run: int, step_id: str, output: str, is_error: bool) -> Event:
    return Event("run.step.result", {"id": tool_id, "run": run, "step": step_id, "output": output, "is_error": is_error})


def run_end(tool_id: str, run: int, status: str, report: str) -> Event:
    """status: ok | error"""
    return Event("run.end", {"id": tool_id, "run": run, "status": status, "report": report})


def stop(reason: str) -> Event:
    """reason: end | tool_use | max_tokens | refusal | pause"""
    return Event("stop", {"reason": reason})


# --- requests ----------------------------------------------------------------

@dataclass(slots=True)
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, Any]


@dataclass(slots=True)
class Approval:
    """A tool call the provider wants to run and Jarvis must allow or deny."""

    id: str
    name: str
    input: dict[str, Any]
    risk: str  # safe | edit | outside | guarded | exec | connector
    title: str = ""


ApproveFn = Callable[[Approval], Awaitable[bool]]
# Ask the user one question: (question, options, multiple) -> the answer, "" for none.
AskFn = Callable[[str, list[str], bool], Awaitable[str]]


@dataclass(slots=True)
class Request:
    model: str
    messages: list[Message]
    system: str = ""
    tools: list[ToolSpec] = field(default_factory=list)
    effort: str | None = None
    max_tokens: int | None = None
    cwd: str = ""
    permission_mode: str = "auto"
    state: dict[str, Any] = field(default_factory=dict)
    approve: ApproveFn | None = None
    ask: AskFn | None = None  # for a provider whose agent asks its own questions
    extra_tools: list[Any] = field(default_factory=list)  # Tool objects a provider may host
    plain: bool = False  # only an answer in text: no tools, and none of the user's agent set-up


@dataclass(slots=True)
class ModelInfo:
    id: str
    label: str = ""
    context_window: int | None = None
    max_output: int | None = None
    efforts: list[str] = field(default_factory=list)
    default: bool = False
    current: str = ""  # for an entry that means "the provider's own choice": the name of that choice, when known

    @property
    def name(self) -> str:
        """The name to show. The agent's own choice keeps its label."""
        return self.label if self.id == "default" and self.label else model_name(self.id, self.label)

    def to_dict(self) -> dict[str, Any]:
        return {"id": self.id, "label": self.label or self.id, "name": self.name, "current": self.current,
                "context_window": self.context_window,
                "max_output": self.max_output, "efforts": self.efforts, "default": self.default}


@dataclass(slots=True)
class Status:
    ready: bool
    detail: str = ""
    hint: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {"ready": self.ready, "detail": self.detail, "hint": self.hint}


# --- errors ------------------------------------------------------------------

class ProviderError(Exception):
    """A failure the user can act on. ``kind`` picks the wording and whether to retry.

    kinds: auth, signed_out, not_installed, quota, rate_limit, overloaded, network,
    not_found, context, bad_request, bad_output, refusal, unknown
    """

    RETRYABLE = {"rate_limit", "overloaded", "network", "bad_output"}

    def __init__(self, kind: str, message: str, hint: str = "", status: int | None = None,
                 retry_after: float | None = None):
        super().__init__(message)
        self.kind = kind
        self.message = message
        self.hint = hint
        self.status = status
        self.retry_after = retry_after

    @property
    def retryable(self) -> bool:
        return self.kind in self.RETRYABLE

    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "message": self.message, "hint": self.hint, "status": self.status}
