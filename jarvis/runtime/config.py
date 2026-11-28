"""Settings and data paths.

One YAML file holds everything: ``<data dir>/config/settings.yaml``. Environment
variables win over the file for API keys, so a key never has to be written to disk.
"""

from __future__ import annotations

import os
import threading
from pathlib import Path
from typing import Any

import yaml

PERMISSION_MODES = ("auto", "bypass")
EFFORTS = ("low", "medium", "high", "xhigh", "max")

_CHAT_DEFAULTS: dict[str, Any] = {
    "provider": None,
    "model": None,
    "effort": None,
    "permission_mode": "auto",
    "persona": "default",
    "fallbacks": [],
    "fast": None,
    "vision": None,
    "max_steps": 60,
    "compact_at": 0.8,
    "auto_title": True,  # the model names a new chat in the background, once
}


_MEMORY_DEFAULTS: dict[str, Any] = {
    "auto": True,  # the agent saves on its own and a review proposes changes from the chat
    "review_every": 10,  # user messages between two reviews; 0 turns the review off
}


def data_dir() -> Path:
    custom = os.environ.get("JARVIS_DATA_DIR")
    return Path(custom).expanduser() if custom else Path.home() / ".jarvis"


def ensure_dirs() -> Path:
    root = data_dir()
    for sub in ("config/personas", "memory", "skills", "workflows", "generated", "knowledge", "logs"):
        (root / sub).mkdir(parents=True, exist_ok=True)
    return root


def package_config_dir() -> Path:
    """Templates shipped with the package (personas, default settings)."""
    return Path(__file__).resolve().parent.parent.parent / "config"


class Settings:
    """Read and write the settings file. Unknown keys are kept as they are."""

    def __init__(self, path: Path | None = None):
        self.path = path or data_dir() / "config" / "settings.yaml"
        self._lock = threading.RLock()
        self._data: dict[str, Any] = {}
        self.reload()

    def reload(self) -> None:
        with self._lock:
            try:
                loaded = yaml.safe_load(self.path.read_text(encoding="utf-8")) if self.path.exists() else None
            except (OSError, UnicodeDecodeError, yaml.YAMLError) as exc:
                raise ConfigError(f"Cannot read {self.path}: {exc}") from exc
            self._data = loaded if isinstance(loaded, dict) else {}

    def save(self) -> None:
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".yaml.tmp")
            tmp.write_text(yaml.safe_dump(self._data, sort_keys=False, allow_unicode=True), encoding="utf-8")
            os.chmod(tmp, 0o600)  # the file can hold API keys
            tmp.replace(self.path)

    # --- chat settings -------------------------------------------------

    @property
    def chat(self) -> dict[str, Any]:
        stored = self._data.get("chat")
        merged = dict(_CHAT_DEFAULTS)
        if isinstance(stored, dict):
            merged.update(stored)
        if merged["permission_mode"] not in PERMISSION_MODES:
            merged["permission_mode"] = "auto"
        if merged["effort"] not in EFFORTS:
            merged["effort"] = None
        return merged

    def set_chat(self, **fields: Any) -> None:
        with self._lock:
            chat = self._data.setdefault("chat", {})
            if not isinstance(chat, dict):
                chat = self._data["chat"] = {}
            for key, value in fields.items():
                if key not in _CHAT_DEFAULTS:
                    raise ConfigError(f"Unknown chat setting: {key}")
                chat[key] = value
            self.save()

    @property
    def memory(self) -> dict[str, Any]:
        merged = {**_MEMORY_DEFAULTS, **self.section("memory")}
        merged["auto"] = merged["auto"] is not False
        try:
            merged["review_every"] = max(0, int(merged["review_every"]))
        except (TypeError, ValueError):
            merged["review_every"] = _MEMORY_DEFAULTS["review_every"]
        return merged

    def section(self, name: str) -> dict[str, Any]:
        value = self._data.get(name)
        return dict(value) if isinstance(value, dict) else {}

    def set_section(self, name: str, value: dict[str, Any]) -> None:
        with self._lock:
            self._data[name] = value
            self.save()

    # --- providers -----------------------------------------------------

    def providers(self) -> dict[str, dict[str, Any]]:
        value = self._data.get("providers")
        if not isinstance(value, dict):
            return {}
        return {str(k): dict(v) for k, v in value.items() if isinstance(v, dict)}

    def provider(self, provider_id: str) -> dict[str, Any]:
        return self.providers().get(provider_id, {})

    def set_provider(self, provider_id: str, **fields: Any) -> None:
        """Merge fields into a provider entry. A value of None removes the field."""
        with self._lock:
            providers = self._data.setdefault("providers", {})
            if not isinstance(providers, dict):
                providers = self._data["providers"] = {}
            entry = providers.get(provider_id)
            if not isinstance(entry, dict):
                entry = providers[provider_id] = {}
            for key, value in fields.items():
                if value is None:
                    entry.pop(key, None)
                else:
                    entry[key] = value
            self.save()

    def remove_provider(self, provider_id: str) -> bool:
        with self._lock:
            providers = self._data.get("providers")
            if isinstance(providers, dict) and provider_id in providers:
                del providers[provider_id]
                self.save()
                return True
            return False


class ConfigError(Exception):
    pass
