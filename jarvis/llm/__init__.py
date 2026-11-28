"""Model providers behind one streaming interface."""

from __future__ import annotations

import asyncio
import time
from typing import Any

from ..runtime.config import Settings
from .base import Provider
from .catalog import BY_ID, PREFERENCE, SPECS, Spec, acp_spec, custom_spec, flag
from .pricing import Meter
from .types import Event, ModelInfo, ProviderError, Request, Status

__all__ = ["Registry", "Provider", "ProviderError", "Request", "Event", "ModelInfo", "Status", "complete"]


class _Missing(Provider):
    """Stands in for a provider whose optional package is not installed."""

    def __init__(self, spec: Spec, config: dict[str, Any], extra: str):
        super().__init__(spec, config)
        self._hint = f"pip install 'jarvis-ai-assistant[{extra}]'"

    def _error(self) -> ProviderError:
        return ProviderError("not_installed", f"{self.spec.label} needs an extra package.", self._hint)

    async def status(self) -> Status:
        return Status(False, "Package not installed", self._hint)

    async def list_models(self) -> list[ModelInfo]:
        raise self._error()

    async def stream(self, request: Request):
        raise self._error()
        yield  # pragma: no cover


def _build(spec: Spec, config: dict[str, Any]) -> Provider:
    if spec.driver == "anthropic":
        try:
            from .anthropic_api import AnthropicProvider
        except ImportError:
            return _Missing(spec, config, "anthropic")
        return AnthropicProvider(spec, config)
    if spec.driver == "claude_code":
        from .claude_code import ClaudeCodeProvider
        return ClaudeCodeProvider(spec, config)
    if spec.driver == "codex":
        from .codex import CodexProvider
        return CodexProvider(spec, config)
    if spec.driver == "acp":
        from .acp import AcpProvider
        return AcpProvider(spec, config)
    from .openai_compat import OpenAICompatProvider
    return OpenAICompatProvider(spec, config)


class Registry:
    """Builds providers from settings and keeps one instance of each."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self._cache: dict[str, tuple[dict[str, Any], Provider]] = {}
        self._overview: tuple[float, Any, list[dict[str, Any]]] | None = None

    def specs(self) -> list[Spec]:
        specs = list(SPECS)
        for provider_id, entry in self.settings.providers().items():
            if provider_id in BY_ID:
                continue
            if entry.get("acp"):  # an ACP agent; it wins over a base_url in the same entry
                specs.append(acp_spec(provider_id, entry))
            elif entry.get("base_url"):
                specs.append(custom_spec(provider_id, entry))
        return specs

    def spec(self, provider_id: str) -> Spec | None:
        return next((spec for spec in self.specs() if spec.id == provider_id), None)

    def get(self, provider_id: str) -> Provider:
        spec = self.spec(provider_id)
        if spec is None:
            raise ProviderError("not_found", f"There is no provider called {provider_id}.",
                                "See the list with: jarvis providers")
        config = self.settings.provider(provider_id)
        cached = self._cache.get(provider_id)
        if cached and cached[0] == config:
            return cached[1]
        provider = _build(spec, config)
        self._cache[provider_id] = (config, provider)
        return provider

    def split_route(self, route: str | None) -> tuple[str, str | None] | None:
        """``provider/model`` or ``provider``. Model ids can hold slashes, so only the first one splits."""
        if not route:
            return None
        head, _, tail = route.partition("/")
        if self.spec(head) is None:
            return None
        return head, tail or None

    async def overview(self) -> list[dict[str, Any]]:
        """Every provider with its readiness. Kept for a few seconds, because the checks start processes."""
        fingerprint = repr(self.settings.providers())
        if self._overview and time.monotonic() - self._overview[0] < 8 and self._overview[1] == fingerprint:
            return [dict(row) for row in self._overview[2]]
        rows = await self._check_all()
        self._overview = (time.monotonic(), fingerprint, rows)
        return [dict(row) for row in rows]

    async def _check_all(self) -> list[dict[str, Any]]:
        specs = self.specs()

        async def one(spec: Spec) -> dict[str, Any]:
            provider = self.get(spec.id)
            try:
                status = await asyncio.wait_for(provider.status(), 12)
            except asyncio.TimeoutError:
                status = Status(False, "No answer")
            except Exception as exc:  # a status check must never break the list
                status = Status(False, str(exc)[:120])
            return {"id": spec.id, "label": spec.label, "kind": spec.kind, "custom": spec.id not in BY_ID,
                    "needs_key": spec.needs_key, "key_env": spec.key_env[0] if spec.key_env else None,
                    "key_source": provider.key_source, "base_url": getattr(provider, "base_url", None),
                    "model": self.settings.provider(spec.id).get("model"), "lean": _lean(self.settings.provider(spec.id)),
                    "acp": spec.driver == "acp", **status.to_dict()}

        return list(await asyncio.gather(*(one(spec) for spec in specs)))

    async def resolve(self, provider_id: str | None = None, model: str | None = None) -> tuple[str, str]:
        """The provider and model to use: what was asked, else settings, else the first one ready."""
        chat = self.settings.chat
        provider_id = provider_id or chat["provider"]
        if provider_id is None:
            order = {name: index for index, name in enumerate(PREFERENCE)}
            ready = [row for row in await self.overview() if row["ready"] and row["kind"] != "agent"]
            ready.sort(key=lambda row: order.get(row["id"], len(order)))
            if not ready:
                raise ProviderError("not_found", "No model provider is ready.",
                                    "Start a local runtime (Ollama, LM Studio), sign in with `jarvis login`, "
                                    "or set an API key. Check with: jarvis providers")
            provider_id = ready[0]["id"]
        provider = self.get(provider_id)
        if model is None and provider_id == chat["provider"]:
            model = chat["model"]
        model = model or await provider.default_model()
        if not model:
            raise ProviderError("not_found", f"{provider.spec.label} has no model to use.", provider.spec.help)
        return provider_id, model

    def meter(self, provider_id: str) -> Meter:
        """How a turn on this provider is billed (see pricing.py)."""
        return Meter(self.get(provider_id).spec.kind)

    async def aclose(self) -> None:
        for _, provider in self._cache.values():
            try:
                await provider.aclose()
            except Exception:  # closing is best effort
                pass
        self._cache.clear()


async def complete(provider: Provider, model: str, prompt: str, system: str = "",
                   images: list[dict[str, Any]] | None = None, max_tokens: int | None = None) -> str:
    """One answer with no tools, for titles, summaries and image descriptions."""
    content: list[dict[str, Any]] = list(images or [])
    content.append({"type": "text", "text": prompt})
    request = Request(model=model, messages=[{"role": "user", "content": content}], system=system,
                      max_tokens=max_tokens)
    parts: list[str] = []
    final: str | None = None
    async for event in provider.stream(request):
        if event.type == "text.delta":
            parts.append(event["text"])
        elif event.type == "block" and event["block"]["type"] == "text":
            final = event["block"]["text"]
    return (final if final is not None else "".join(parts)).strip()


def _lean(entry: dict[str, Any]) -> bool | None:
    """The saved lean switch: true, false, or None when it was never set."""
    value = entry.get("lean")
    return None if value is None else flag(value)
