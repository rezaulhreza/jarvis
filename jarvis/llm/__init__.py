"""Model providers behind one streaming interface."""

from __future__ import annotations

import asyncio
import time
from typing import Any

from ..runtime.config import Settings
from .base import Provider
from .catalog import BY_ID, KNOWN, PREFERENCE, SPECS, Spec, acp_spec, custom_spec, flag
from .names import display_name
from .pricing import Meter
from .types import Event, ModelInfo, ProviderError, Request, Status

_MODELS_SECONDS = 60  # a model list starts a process or calls a server, so it is kept for a short time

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
    if spec.driver == "speech":
        from .speech import SpeechProvider
        return SpeechProvider(spec, config)
    from .openai_compat import OpenAICompatProvider
    return OpenAICompatProvider(spec, config)


class Registry:
    """Builds providers from settings and keeps one instance of each."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self._cache: dict[str, tuple[dict[str, Any], Provider]] = {}
        self._overview: tuple[float, Any, list[dict[str, Any]]] | None = None
        self._models: dict[str, tuple[float, str, list[ModelInfo]]] = {}
        self._names: dict[tuple[str, str], str] = {}  # (provider, model) -> the name the provider gave
        self._asked: set[tuple[str, str]] = set()  # routes whose list was read for a name
        self._listing: set[asyncio.Task] = set()  # lists still read in the background

    def specs(self) -> list[Spec]:
        specs = list(SPECS)
        for provider_id, entry in self.settings.providers().items():
            if provider_id in BY_ID:
                continue
            if entry.get("acp"):  # an ACP agent; it wins over a base_url in the same entry
                specs.append(acp_spec(provider_id, entry))
            elif provider_id in KNOWN and (KNOWN[provider_id].kind == "local" or not entry.get("base_url")):
                specs.append(KNOWN[provider_id])  # added from the list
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

    async def models(self, provider_id: str) -> list[ModelInfo]:
        """The models of a provider. Kept for a short time, and read again when its settings change."""
        provider = self.get(provider_id)
        fingerprint = repr(self.settings.provider(provider_id))
        hit = self._models.get(provider_id)
        if hit and hit[1] == fingerprint and time.monotonic() - hit[0] < _MODELS_SECONDS:
            return hit[2]
        found = await provider.list_models()
        self._models[provider_id] = (time.monotonic(), fingerprint, found)
        for item in found:
            if item.id != "default":
                self._names[(provider_id, item.id)] = item.name
            elif item.current:
                self._names[(provider_id, item.id)] = item.current
        return found

    def known_name(self, provider_id: str | None, model: str | None) -> str:
        """The name of a model, from what is known now. It starts no process and calls no server."""
        if not model:
            return ""
        found = self._names.get((provider_id or "", model))
        if found:
            return found
        if model == "default":
            spec = self.spec(provider_id or "")
            if spec and spec.kind == "agent":
                return spec.label
        return display_name(model)

    async def model_name(self, provider_id: str | None, model: str | None, timeout: float = 3.0) -> str:
        """Like ``known_name``, but reads the provider's list first when the name is not known yet.
        It does so once for a route, so a name that stays unknown delays no later call.
        A slow list goes on in the background, so a later call has the name."""
        route = (provider_id or "", model or "")
        if provider_id and model and route not in self._names and route not in self._asked and self.spec(provider_id):
            self._asked.add(route)
            task = asyncio.ensure_future(self.models(provider_id))
            self._listing.add(task)
            task.add_done_callback(self._listed)
            await asyncio.wait({task}, timeout=timeout)
        return self.known_name(provider_id, model)

    def _listed(self, task: asyncio.Task) -> None:
        self._listing.discard(task)
        if not task.cancelled():
            task.exception()  # a failed list only means the name stays the one made from the id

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
                    "saved": spec.id in self.settings.providers(),  # the user added or changed it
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

    async def check(self, provider_id: str, api_key: str | None = None, base_url: str | None = None,
                    label: str | None = None) -> list[ModelInfo]:
        """The models a provider offers with this key and address, before anything is saved."""
        if base_url:
            # An address that is being typed gets only the key typed with it, never a saved one.
            spec, config = custom_spec(provider_id, {"base_url": base_url, "label": label}), {"base_url": base_url, "api_key": api_key}
        else:
            spec = self.spec(provider_id) or KNOWN.get(provider_id)
            if spec is None:
                raise ProviderError("not_found", f"There is no provider called {provider_id}.")
            config = dict(self.settings.provider(provider_id))
            if api_key:
                config["api_key"] = api_key
        provider = _build(spec, config)
        try:
            found = await provider.list_models()
            check_key = getattr(provider, "check_key", None)  # only the OpenAI-compatible driver needs it
            if api_key and check_key:
                await check_key()
            return found
        finally:
            await provider.aclose()

    def meter(self, provider_id: str) -> Meter:
        """How a turn on this provider is billed (see pricing.py)."""
        return Meter(self.get(provider_id).spec.kind)

    async def aclose(self) -> None:
        for task in list(self._listing):
            task.cancel()  # cancelling stops the processes the list started
        await asyncio.gather(*self._listing, return_exceptions=True)
        for _, provider in self._cache.values():
            try:
                await provider.aclose()
            except Exception:  # closing is best effort
                pass
        self._cache.clear()


async def complete(provider: Provider, model: str, prompt: str, system: str = "",
                   images: list[dict[str, Any]] | None = None, max_tokens: int | None = None,
                   plain: bool = False) -> str:
    """One answer with no tools, for titles, summaries and image descriptions."""
    content: list[dict[str, Any]] = list(images or [])
    content.append({"type": "text", "text": prompt})
    request = Request(model=model, messages=[{"role": "user", "content": content}], system=system,
                      max_tokens=max_tokens, plain=plain)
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
