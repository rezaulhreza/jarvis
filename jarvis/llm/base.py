"""The provider interface."""

from __future__ import annotations

import os
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from typing import Any

from .catalog import Spec
from .types import Event, ModelInfo, Request, Status


class Provider(ABC):
    """One model backend. ``stream`` yields events for a single model step.

    When ``runs_tools`` is True the provider runs its own tool loop (Claude Code,
    Codex) and one ``stream`` call is a whole turn.
    """

    runs_tools = False

    def __init__(self, spec: Spec, config: dict[str, Any] | None = None):
        self.spec = spec
        self.config = config or {}

    @property
    def id(self) -> str:
        return self.spec.id

    @property
    def api_key(self) -> str | None:
        for name in self.spec.key_env:
            if os.environ.get(name):
                return os.environ[name]
        key = self.config.get("api_key")
        return str(key) if key else None

    @property
    def key_source(self) -> str | None:
        """Where the key comes from, for the UI. Never the key itself."""
        for name in self.spec.key_env:
            if os.environ.get(name):
                return f"env:{name}"
        return "settings" if self.config.get("api_key") else None

    @abstractmethod
    async def status(self) -> Status: ...

    @abstractmethod
    async def list_models(self) -> list[ModelInfo]: ...

    @abstractmethod
    def stream(self, request: Request) -> AsyncIterator[Event]: ...

    async def default_model(self) -> str | None:
        configured = self.config.get("model") or self.spec.default_model
        if configured:
            return str(configured)
        models = await self.list_models()
        for model in models:
            if model.default:
                return model.id
        return models[0].id if models else None

    async def aclose(self) -> None:
        return None
