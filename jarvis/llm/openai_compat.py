"""OpenAI-compatible Chat Completions, streamed.

One driver covers OpenAI, OpenRouter, Groq, Gemini, DeepSeek, xAI, Mistral and
every local runtime (Ollama, LM Studio, llama.cpp, vLLM), because they all speak
this protocol. Servers differ in which optional fields they accept, so a field a
server rejects is dropped and the request is sent once more.
"""

from __future__ import annotations

import json
import os
from collections.abc import AsyncIterator
from typing import Any

import httpx

from . import types as ev
from .base import Provider
from .convert import (
    IMAGE_CAPTION,
    ThinkSplitter,
    foreign_note,
    images,
    limit_tool_images,
    parse_tool_arguments,
    safe_tool_id,
    split_steps,
    user_text,
)
from .types import Event, Message, ModelInfo, ProviderError, Request, Status

_TIMEOUT = httpx.Timeout(connect=10.0, read=300.0, write=30.0, pool=10.0)
# Optional request fields, in the order they are dropped when a server rejects the request.
_OPTIONAL = ("reasoning_effort", "stream_options", "tools")


class OpenAICompatProvider(Provider):
    def __init__(self, spec, config=None):
        super().__init__(spec, config)
        self._client: httpx.AsyncClient | None = None

    @property
    def base_url(self) -> str:
        url = self.config.get("base_url") or (os.environ.get(self.spec.url_env) if self.spec.url_env else None)
        url = str(url or self.spec.base_url).rstrip("/")
        if self.spec.url_env and not url.endswith("/v1"):
            # OLLAMA_HOST style values name the server, not the API root.
            url = (url if "://" in url else f"http://{url}") + "/v1"
        return url

    def _http(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(timeout=_TIMEOUT)
        return self._client

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json", "User-Agent": "jarvis"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    async def aclose(self) -> None:
        if self._client is not None:
            await self._client.aclose()

    # --- status and models ---------------------------------------------------

    async def status(self) -> Status:
        if self.spec.needs_key and not self.api_key:
            hint = f"Set {self.spec.key_env[0]} in your environment, or add the key in settings" if self.spec.key_env \
                else "Add the key in settings"
            return Status(False, "No API key", hint)
        if self.spec.kind != "local":
            return Status(True, "API key set" if self.api_key else "Ready")  # a custom server may need no key
        try:
            models = await self.list_models()
        except ProviderError as exc:
            return Status(False, "Not running" if exc.kind == "network" else exc.message, self.spec.help)
        if not models:
            return Status(False, "Running, no model loaded", self.spec.help)
        return Status(True, f"{len(models)} model{'s' if len(models) != 1 else ''}")

    async def check_key(self) -> None:
        """Refuse a wrong key: many servers list their models with any key.

        The question goes to a model that does not exist, so it costs nothing. Only a clear 401 counts:
        servers check the key first, and each has its own answer for an unknown model."""
        body = {"model": "jarvis-key-check", "messages": [{"role": "user", "content": "Hi"}], "max_tokens": 1}
        try:
            response = await self._http().post(f"{self.base_url}/chat/completions", headers=self._headers(), json=body, timeout=8.0)
        except httpx.HTTPError:
            return  # the list of models did load; the first real answer shows any other problem
        if response.status_code == 401:
            raise _http_error(self, 401, response.text, response.headers)

    async def list_models(self) -> list[ModelInfo]:
        try:
            response = await self._http().get(f"{self.base_url}/models", headers=self._headers(), timeout=8.0)
        except httpx.HTTPError as exc:
            raise _network_error(self, exc) from exc
        if response.status_code >= 400:
            raise _http_error(self, response.status_code, response.text, response.headers)
        try:
            payload = response.json()
        except ValueError as exc:
            raise ProviderError("unknown", f"{self.spec.label} sent a model list that Jarvis cannot read.") from exc
        rows = payload.get("data") if isinstance(payload, dict) else payload
        models = []
        for row in rows or []:
            if not isinstance(row, dict) or not row.get("id"):
                continue
            window = row.get("context_length") or row.get("context_window") or row.get("max_context_length")
            # Gemini's list writes "models/<id>"; its chat endpoint takes the plain id.
            model_id = str(row["id"]).removeprefix("models/") if self.spec.id == "gemini" else str(row["id"])
            models.append(ModelInfo(model_id, str(row.get("name") or row.get("display_name") or ""),
                                    context_window=window if isinstance(window, int) else None))
        models.sort(key=lambda m: m.id)
        return models

    # --- chat ----------------------------------------------------------------

    async def stream(self, request: Request) -> AsyncIterator[Event]:
        payload: dict[str, Any] = {
            "model": request.model,
            "messages": to_wire(request.messages, request.system),
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if request.tools:
            payload["tools"] = [
                {"type": "function", "function": {"name": t.name, "description": t.description, "parameters": t.parameters}}
                for t in request.tools
            ]
        if request.effort and self.spec.id in ("openai", "openrouter", "groq", "xai"):
            payload["reasoning_effort"] = "high" if request.effort in ("xhigh", "max") else request.effort
        if request.max_tokens:
            payload["max_tokens"] = request.max_tokens

        while True:
            started = False
            try:
                async for event in self._once(payload):
                    started = True
                    yield event
                return
            except ProviderError as exc:
                dropped = None if started else _drop_rejected_field(payload, exc)
                if dropped is None:
                    raise
                if dropped == "tools":
                    yield ev.notice(f"{request.model} does not accept tools. Answering without them.", "warning")

    async def _once(self, payload: dict[str, Any]) -> AsyncIterator[Event]:
        url = f"{self.base_url}/chat/completions"
        try:
            async with self._http().stream("POST", url, headers=self._headers(), json=payload) as response:
                if response.status_code >= 400:
                    body = (await response.aread()).decode("utf-8", "replace")
                    raise _http_error(self, response.status_code, body, response.headers)
                async for event in _parse(self, response):
                    yield event
        except httpx.HTTPError as exc:
            raise _network_error(self, exc) from exc


_TICKS_PER_USD = 10_000_000_000


def returned_cost(provider_id: str, usage: dict[str, Any]) -> float | None:
    """The cost of the request in USD, when the provider documents one in ``usage``. Else None.

    OpenRouter: ``usage.cost`` in credits, and one credit is one US dollar
    (openrouter.ai/docs/use-cases/usage-accounting, openrouter.ai/docs/faq).
    xAI: ``usage.cost_in_usd_ticks``, 10,000,000,000 ticks per dollar (docs.x.ai chat completions reference).
    """
    if provider_id == "openrouter":
        value = usage.get("cost")
        return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None
    if provider_id == "xai":
        ticks = usage.get("cost_in_usd_ticks")
        return ticks / _TICKS_PER_USD if isinstance(ticks, int) and not isinstance(ticks, bool) else None
    return None


async def _parse(provider: OpenAICompatProvider, response: httpx.Response) -> AsyncIterator[Event]:
    text_parts: list[str] = []
    thinking_parts: list[str] = []
    calls: dict[int, dict[str, str]] = {}
    splitter = ThinkSplitter()
    finish: str | None = None
    usage: dict[str, Any] | None = None

    def route(pieces: list[tuple[str, str]]) -> list[Event]:
        events = []
        for kind, piece in pieces:
            if kind == "thinking":
                thinking_parts.append(piece)
                events.append(ev.thinking_delta(piece))
            else:
                text_parts.append(piece)
                events.append(ev.text_delta(piece))
        return events

    async for line in response.aiter_lines():
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if not data or data == "[DONE]":
            continue
        try:
            chunk = json.loads(data)
        except json.JSONDecodeError:
            continue
        if isinstance(chunk.get("error"), (dict, str)):
            error = chunk["error"]
            message = error.get("message") if isinstance(error, dict) else error
            raise _http_error(provider, int(error.get("code", 500)) if isinstance(error, dict) and str(error.get("code", "")).isdigit() else 500,
                              json.dumps({"error": {"message": message}}), {})
        if isinstance(chunk.get("usage"), dict):
            usage = chunk["usage"]
        for choice in chunk.get("choices") or []:
            delta = choice.get("delta") or {}
            reasoning = delta.get("reasoning_content") or delta.get("reasoning")
            if isinstance(reasoning, str) and reasoning:
                thinking_parts.append(reasoning)
                yield ev.thinking_delta(reasoning)
            content = delta.get("content")
            if isinstance(content, str) and content:
                for event in route(splitter.feed(content)):
                    yield event
            for part in delta.get("tool_calls") or []:
                index = part.get("index", 0)
                function = part.get("function") or {}
                call = calls.get(index)
                if call is None:
                    call = calls[index] = {"id": safe_tool_id(part.get("id") or f"call_{index}_{len(calls)}"),
                                           "name": function.get("name") or "", "arguments": ""}
                    yield ev.tool_start(call["id"], call["name"])
                elif function.get("name") and not call["name"]:
                    call["name"] = function["name"]
                fragment = function.get("arguments")
                if isinstance(fragment, str) and fragment:
                    call["arguments"] += fragment
                    yield ev.tool_input_delta(call["id"], fragment)
            if choice.get("finish_reason"):
                finish = choice["finish_reason"]

    for event in route(splitter.flush()):
        yield event
    if thinking_parts:
        yield ev.block({"type": "thinking", "text": "".join(thinking_parts)})
    if text_parts:
        yield ev.block({"type": "text", "text": "".join(text_parts)})
    for index in sorted(calls):
        call = calls[index]
        arguments, problem = parse_tool_arguments(call["arguments"])
        if finish == "length" and problem:
            problem = "The reply hit the output limit before the tool arguments were complete."
        yield ev.tool_call(call["id"], call["name"], arguments, invalid=problem)
    if usage:
        details = usage.get("prompt_tokens_details") or {}
        cached = details.get("cached_tokens") or 0
        prompt = usage.get("prompt_tokens") or 0
        yield ev.usage(max(prompt - cached, 0), usage.get("completion_tokens") or 0, cache_read=cached,
                       cost_usd=returned_cost(provider.spec.id, usage))
    if calls:
        yield ev.stop("tool_use")
    elif finish == "length":
        yield ev.stop("max_tokens")
    elif finish == "content_filter":
        yield ev.stop("refusal")
    else:
        yield ev.stop("end")


def to_wire(messages: list[Message], system: str) -> list[dict[str, Any]]:
    wire: list[dict[str, Any]] = []
    if system:
        wire.append({"role": "system", "content": system})
    for message in limit_tool_images(messages):
        if message["role"] == "user":
            text = user_text(message)
            pictures = images(message)
            if not pictures:
                wire.append({"role": "user", "content": text})
                continue
            parts: list[dict[str, Any]] = [{"type": "text", "text": text}] if text else []
            for picture in pictures:
                parts.append({"type": "image_url",
                              "image_url": {"url": f"data:{picture['media_type']};base64,{picture['data']}"}})
            wire.append({"role": "user", "content": parts})
            continue
        for assistant, results in split_steps(message.get("content", [])):
            text_parts: list[str] = []
            calls: list[dict[str, Any]] = []
            for item in assistant:
                if item["type"] == "text":
                    text_parts.append(item["text"])
                elif item["type"] == "tool_use" and item.get("origin", "client") == "client":
                    calls.append({"id": item["id"], "type": "function",
                                  "function": {"name": item["name"],
                                               "arguments": json.dumps(item.get("input", {}), ensure_ascii=False)}})
                elif item["type"] in ("tool_use", "tool_result"):
                    text_parts.append(foreign_note(item))
            text = "\n".join(p for p in text_parts if p)
            if not text and not calls:
                continue
            entry: dict[str, Any] = {"role": "assistant", "content": text or None}
            if calls:
                entry["tool_calls"] = calls
            wire.append(entry)
            for result in results:
                wire.append({"role": "tool", "tool_call_id": result["tool_use_id"],
                             "content": str(result.get("output", "")) or "(no output)"})
            # A tool message holds text only, so the pictures follow the step's tool messages as one user message.
            pictures = [picture for result in results for picture in result.get("images") or []]
            if pictures:
                wire.append({"role": "user", "content": [{"type": "text", "text": IMAGE_CAPTION}] + [
                    {"type": "image_url", "image_url": {"url": f"data:{p['media_type']};base64,{p['data']}"}}
                    for p in pictures]})
    return wire


def _drop_rejected_field(payload: dict[str, Any], error: ProviderError) -> str | None:
    """Remove one optional field the server named in a 400, so the request can be sent again."""
    if error.kind != "bad_request":
        return None
    message = error.message.lower()
    for name in _OPTIONAL:
        if name not in payload:
            continue
        aliases = {"tools": ("tool", "function call"), "stream_options": ("stream_options", "include_usage"),
                   "reasoning_effort": ("reasoning_effort", "reasoning")}[name]
        if any(alias in message for alias in aliases):
            del payload[name]
            return name
    return None


def _error_message(body: str) -> str:
    try:
        parsed = json.loads(body)
    except ValueError:
        return body.strip()[:400]
    if isinstance(parsed, list) and parsed:
        parsed = parsed[0]
    if isinstance(parsed, dict):
        error = parsed.get("error", parsed)
        if isinstance(error, dict):
            return str(error.get("message") or error.get("detail") or error)[:600]
        return str(error)[:600]
    return str(parsed)[:400]


def _http_error(provider: Provider, status: int, body: str, headers: Any) -> ProviderError:
    message = _error_message(body) or f"HTTP {status}"
    label = provider.spec.label
    lowered = message.lower()
    retry_after = None
    try:
        retry_after = float(headers.get("retry-after")) if headers and headers.get("retry-after") else None
    except (TypeError, ValueError):
        retry_after = None
    if status in (401, 403):
        hint = f"Check {provider.spec.key_env[0]}." if provider.spec.key_env else "Copy the key again."
        return ProviderError("auth", f"{label} rejected the API key.", hint, status)
    if status == 402 or "insufficient_quota" in lowered or "billing" in lowered or "credit" in lowered:
        return ProviderError("quota", f"{label}: {message}", "Check the plan and billing of this account.", status)
    if status == 404:
        return ProviderError("not_found", f"{label}: {message}", "Pick another model with /model.", status)
    if status == 413 or "context length" in lowered or "context_length" in lowered or "maximum context" in lowered \
            or "too many tokens" in lowered or "prompt is too long" in lowered:
        return ProviderError("context", f"{label}: the conversation is too long for this model.",
                             "Run /compact, or start a new chat.", status)
    if status == 429:
        return ProviderError("rate_limit", f"{label} rate limit reached.", "Jarvis tries again shortly.", status, retry_after)
    if status >= 500:
        return ProviderError("overloaded", f"{label} is not available ({status}).", "Jarvis tries again shortly.", status, retry_after)
    return ProviderError("bad_request", f"{label}: {message}", "", status)


def _network_error(provider: Provider, exc: Exception) -> ProviderError:
    label = provider.spec.label
    if isinstance(exc, httpx.ConnectError):
        hint = provider.spec.help if provider.spec.kind == "local" else "Check the network connection."
        return ProviderError("network", f"Cannot reach {label} at {getattr(provider, 'base_url', '')}.", hint)
    if isinstance(exc, httpx.TimeoutException):
        return ProviderError("network", f"{label} did not answer in time.", "Try again.")
    return ProviderError("network", f"The connection to {label} failed: {exc.__class__.__name__}.", "Try again.")
