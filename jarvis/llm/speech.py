"""A provider entry for a speech-only API (Deepgram, ElevenLabs). It never offers chat.

The requests are in ``runtime/deepgram.py`` and ``runtime/elevenlabs.py``.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any

from .base import Provider
from .catalog import Spec
from .types import Event, ModelInfo, ProviderError, Request, Status


class SpeechProvider(Provider):
    def __init__(self, spec: Spec, config: dict[str, Any] | None = None):
        super().__init__(spec, config)
        self.base_url = str(self.config.get("base_url") or spec.base_url).rstrip("/")

    async def status(self) -> Status:
        # Never "ready": that word offers a provider as a chat model.
        key = "Key found. " if self.api_key else ""
        return Status(False, f"{key}For speech only, not chat", self.spec.help)

    async def list_models(self) -> list[ModelInfo]:
        return []

    async def stream(self, request: Request) -> AsyncIterator[Event]:
        raise ProviderError("bad_request", f"{self.spec.label} is for speech only.", self.spec.help)
        yield  # pragma: no cover
