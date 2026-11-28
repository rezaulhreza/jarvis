"""Anthropic Messages API through the official SDK, streamed.

Finished blocks are stored in the API's own form (``raw``) and sent back
unchanged on later requests, so signed thinking blocks stay valid.
"""

from __future__ import annotations

import os
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import anthropic

from . import types as ev
from .base import Provider
from .convert import foreign_note, images, limit_tool_images, safe_tool_id, split_steps, user_text
from .types import Event, Message, ModelInfo, ProviderError, Request, Status

SRC = "anthropic"
_FALLBACK_BETA = "server-side-fallback-2026-07-01"
# Models released before adaptive thinking. They get no thinking or effort field.
_LEGACY = ("claude-3", "claude-haiku-4", "claude-sonnet-4-5", "claude-opus-4-5", "claude-opus-4-1",
           "claude-sonnet-4-0", "claude-opus-4-0", "claude-sonnet-4-2", "claude-opus-4-2")
# Models where a safety decline can be re-run on another model by the server.
_FALLBACK_MODELS = ("claude-fable-5", "claude-opus-5", "claude-sonnet-5-5")
_SERVER_TOOLS = (
    {"type": "web_search_20260209", "name": "web_search"},
    {"type": "web_fetch_20260209", "name": "web_fetch"},
)
SERVER_TOOL_NAMES = frozenset(tool["name"] for tool in _SERVER_TOOLS)


def is_legacy(model: str) -> bool:
    return model.startswith(_LEGACY)


class AnthropicProvider(Provider):
    def __init__(self, spec, config=None):
        super().__init__(spec, config)
        self._client: anthropic.AsyncAnthropic | None = None
        self._models: dict[str, ModelInfo] = {}

    def _sdk(self) -> anthropic.AsyncAnthropic:
        if self._client is None:
            kwargs: dict[str, Any] = {"max_retries": 2}
            if self.config.get("api_key"):
                kwargs["api_key"] = str(self.config["api_key"])
            if self.config.get("base_url"):
                kwargs["base_url"] = str(self.config["base_url"])
            # With no key in settings the SDK resolves ANTHROPIC_API_KEY, ANTHROPIC_AUTH_TOKEN
            # or an `ant auth login` profile by itself.
            self._client = anthropic.AsyncAnthropic(**kwargs)
        return self._client

    async def aclose(self) -> None:
        if self._client is not None:
            await self._client.close()

    def uses_server_tools(self, model: str) -> bool:
        return self.config.get("server_tools", True) is not False and not is_legacy(model)

    async def status(self) -> Status:
        if self.api_key or os.environ.get("ANTHROPIC_AUTH_TOKEN"):
            return Status(True, "API key set")
        if any((Path.home() / ".config" / "anthropic" / "credentials").glob("*.json")):
            return Status(True, "Signed in with ant")
        return Status(False, "No API key", "Set ANTHROPIC_API_KEY in your environment, or add the key in settings")

    async def list_models(self) -> list[ModelInfo]:
        try:
            models = [
                ModelInfo(m.id, getattr(m, "display_name", "") or "",
                          context_window=getattr(m, "max_input_tokens", None),
                          max_output=getattr(m, "max_tokens", None),
                          efforts=[] if is_legacy(m.id) else ["low", "medium", "high", "xhigh", "max"],
                          default=m.id == self.spec.default_model)
                async for m in self._sdk().models.list(limit=100)
            ]
        except anthropic.AnthropicError as exc:
            raise _map_error(exc) from exc
        self._models = {m.id: m for m in models}
        return models

    async def stream(self, request: Request) -> AsyncIterator[Event]:
        model = request.model
        legacy = is_legacy(model)
        known = self._models.get(model)
        ceiling = known.max_output if known and known.max_output else (8192 if model.startswith("claude-3") else 64000)
        kwargs: dict[str, Any] = {
            "model": model,
            "max_tokens": min(request.max_tokens or 64000, ceiling),
            "messages": to_wire(request.messages),
            "cache_control": {"type": "ephemeral"},
        }
        if request.system:
            kwargs["system"] = request.system
        tools: list[dict[str, Any]] = []
        server_tools = self.uses_server_tools(model)
        for tool in request.tools:
            if server_tools and tool.name in SERVER_TOOL_NAMES:
                continue  # the server-side tool replaces Jarvis's own
            tools.append({"name": tool.name, "description": tool.description,
                          "input_schema": tool.parameters, "eager_input_streaming": True})
        if server_tools and request.tools:
            tools.extend(dict(tool) for tool in _SERVER_TOOLS)
        if tools:
            kwargs["tools"] = tools
        if not legacy:
            kwargs["thinking"] = {"type": "adaptive", "display": "summarized"}
            if request.effort:
                kwargs["output_config"] = {"effort": request.effort}

        client = self._sdk()
        if model.startswith(_FALLBACK_MODELS) and self.config.get("refusal_fallback", True) is not False:
            manager = client.beta.messages.stream(betas=[_FALLBACK_BETA], fallbacks="default", **kwargs)
        else:
            manager = client.messages.stream(**kwargs)

        ids: dict[int, str] = {}
        try:
            async with manager as stream:
                async for event in stream:
                    kind = event.type
                    if kind == "content_block_start":
                        started = event.content_block
                        if started.type in ("tool_use", "server_tool_use"):
                            ids[event.index] = started.id
                            yield ev.tool_start(started.id, started.name,
                                                "client" if started.type == "tool_use" else "provider")
                    elif kind == "content_block_delta":
                        delta = event.delta
                        if delta.type == "text_delta":
                            yield ev.text_delta(delta.text)
                        elif delta.type == "thinking_delta":
                            yield ev.thinking_delta(delta.thinking)
                        elif delta.type == "input_json_delta" and event.index in ids and delta.partial_json:
                            yield ev.tool_input_delta(ids[event.index], delta.partial_json)
                final = await stream.get_final_message()
        except anthropic.AnthropicError as exc:
            raise _map_error(exc) from exc
        except ValueError as exc:
            # The SDK could not parse streamed tool arguments at all. Nothing ran; ask again.
            raise ProviderError("bad_output", "Claude sent tool arguments that could not be read.") from exc

        truncated = final.stop_reason == "max_tokens"
        for raw in final.to_dict().get("content", []):
            for event in _finished_block(raw, truncated):
                yield event

        used = final.usage
        yield ev.usage(used.input_tokens or 0, used.output_tokens or 0,
                       cache_read=getattr(used, "cache_read_input_tokens", 0) or 0,
                       cache_write=getattr(used, "cache_creation_input_tokens", 0) or 0,
                       context_window=known.context_window if known else None)
        if final.model and final.model != model:
            yield ev.notice(f"{model} declined this request. {final.model} answered instead.", "warning")

        reason = final.stop_reason
        if reason == "refusal":
            details = getattr(final, "stop_details", None)
            explanation = getattr(details, "explanation", None) or "Claude declined this request."
            yield ev.notice(explanation, "warning")
            yield ev.stop("refusal")
        elif reason == "pause_turn":
            yield ev.stop("pause")
        elif reason == "max_tokens":
            yield ev.stop("max_tokens")
        elif reason == "tool_use":
            yield ev.stop("tool_use")
        else:
            yield ev.stop("end")


def _finished_block(raw: dict[str, Any], truncated: bool) -> list[Event]:
    kind = raw.get("type")
    if kind == "text":
        return [ev.block({"type": "text", "text": raw.get("text", ""), "raw": raw, "src": SRC})]
    if kind in ("thinking", "redacted_thinking"):
        return [ev.block({"type": "thinking", "text": raw.get("thinking", ""), "raw": raw, "src": SRC})]
    if kind == "tool_use":
        problem = "The reply hit the output limit before the tool arguments were complete." if truncated else None
        arguments = raw.get("input") if isinstance(raw.get("input"), dict) else {}
        return [ev.tool_call(raw["id"], raw["name"], arguments, invalid=problem, raw=raw, src=SRC)]
    if kind == "server_tool_use":
        arguments = raw.get("input") if isinstance(raw.get("input"), dict) else {}
        return [ev.tool_call(raw["id"], raw["name"], arguments, origin="provider", raw=raw, src=SRC)]
    if isinstance(kind, str) and kind.endswith("_tool_result") and raw.get("tool_use_id"):
        output, failed = _server_result_text(raw.get("content"))
        return [ev.tool_result(raw["tool_use_id"], output, failed, origin="provider", raw=raw, src=SRC)]
    return [ev.block({"type": "opaque", "raw": raw, "src": SRC})]


def _server_result_text(content: Any) -> tuple[str, bool]:
    """A short readable form of a server tool result. The full result stays in ``raw``."""
    if isinstance(content, dict):
        if content.get("error_code"):
            return f"Failed: {content['error_code']}", True
        if content.get("type") == "web_fetch_result":
            return f"Fetched {content.get('url', '')}", False
        return str(content.get("type", "done")), False
    if isinstance(content, list):
        lines = [f"{row.get('title', '')}\n{row.get('url', '')}".strip()
                 for row in content if isinstance(row, dict) and row.get("url")]
        return "\n\n".join(lines) or "No results", False
    return "", False


def to_wire(messages: list[Message]) -> list[dict[str, Any]]:
    wire: list[dict[str, Any]] = []
    for message in limit_tool_images(messages):
        if message["role"] == "user":
            content: list[dict[str, Any]] = [
                {"type": "image", "source": {"type": "base64", "media_type": p["media_type"], "data": p["data"]}}
                for p in images(message)
            ]
            text = user_text(message)
            if text:
                content.append({"type": "text", "text": text})
            if content:
                wire.append({"role": "user", "content": content})
            continue
        for assistant, results in split_steps(message.get("content", [])):
            content = []
            for item in assistant:
                if item.get("src") == SRC and "raw" in item:
                    content.append(item["raw"])
                elif item["type"] == "text" and item["text"].strip():
                    content.append({"type": "text", "text": item["text"]})
                elif item["type"] == "tool_use" and item.get("origin", "client") == "client":
                    content.append({"type": "tool_use", "id": safe_tool_id(item["id"]), "name": item["name"],
                                    "input": item.get("input", {})})
                elif item["type"] in ("tool_use", "tool_result"):
                    content.append({"type": "text", "text": foreign_note(item)})
            if content:
                wire.append({"role": "assistant", "content": content})
            if results:
                wire.append({"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": safe_tool_id(r["tool_use_id"]),
                     "content": _result_content(r), "is_error": bool(r.get("is_error"))}
                    for r in results
                ]})
    return wire


def _result_content(result: dict[str, Any]) -> str | list[dict[str, Any]]:
    """A tool result as the API takes it: the text, and the pictures as image blocks after it."""
    text = str(result.get("output", "")) or "(no output)"
    pictures = result.get("images") or []
    if not pictures:
        return text
    return [{"type": "text", "text": text}] + [
        {"type": "image", "source": {"type": "base64", "media_type": p["media_type"], "data": p["data"]}}
        for p in pictures]


def _map_error(exc: Exception) -> ProviderError:
    message = getattr(exc, "message", None) or str(exc)
    status = getattr(exc, "status_code", None)
    lowered = message.lower()
    if isinstance(exc, getattr(anthropic, "CredentialsError", ())):
        return ProviderError("auth", "There are no Anthropic credentials.",
                             "Set ANTHROPIC_API_KEY, or add the key in settings.")
    if isinstance(exc, anthropic.AuthenticationError):
        return ProviderError("auth", "Anthropic rejected the API key.", "Check ANTHROPIC_API_KEY.", status)
    if isinstance(exc, anthropic.PermissionDeniedError):
        return ProviderError("auth", f"Anthropic: {message}", "This key has no access to that model or feature.", status)
    if isinstance(exc, anthropic.NotFoundError):
        return ProviderError("not_found", f"Anthropic: {message}", "Pick another model with /model.", status)
    if isinstance(exc, anthropic.RateLimitError):
        retry_after = None
        try:
            retry_after = float(exc.response.headers.get("retry-after", ""))
        except (TypeError, ValueError, AttributeError):
            pass
        return ProviderError("rate_limit", "Anthropic rate limit reached.", "Jarvis tries again shortly.", status, retry_after)
    if isinstance(exc, anthropic.BadRequestError):
        if "prompt is too long" in lowered or "context" in lowered and "exceed" in lowered:
            return ProviderError("context", "The conversation is too long for this model.",
                                 "Run /compact, or start a new chat.", status)
        if "credit balance" in lowered or "billing" in lowered:
            return ProviderError("quota", f"Anthropic: {message}", "Check the billing of this account.", status)
        return ProviderError("bad_request", f"Anthropic: {message}", "", status)
    if isinstance(exc, anthropic.APIStatusError):
        if status and status >= 500:
            return ProviderError("overloaded", f"Anthropic is not available ({status}).", "Jarvis tries again shortly.", status)
        if status == 402:
            return ProviderError("quota", f"Anthropic: {message}", "Check the billing of this account.", status)
        return ProviderError("bad_request", f"Anthropic: {message}", "", status)
    if isinstance(exc, anthropic.APITimeoutError):
        return ProviderError("network", "Anthropic did not answer in time.", "Try again.")
    if isinstance(exc, anthropic.APIConnectionError):
        return ProviderError("network", "Cannot reach the Anthropic API.", "Check the network connection.")
    return ProviderError("unknown", f"Anthropic: {message}")
