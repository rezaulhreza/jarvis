"""What tokens cost at the list prices of the APIs, for the Usage page. Always an estimate: the bill is the provider's.

Jarvis ships no price list, because prices change. It reads the public one of models.dev when the Usage page
opens, at most once a day, and keeps a copy for the times there is no network. Nothing about the user is sent.
A cost that a provider returned itself (pricing.py) always counts before this one.
"""

from __future__ import annotations

import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

from .catalog import LISTED
from .names import display_name

SOURCE = "https://models.dev/api.json"
_DAY = 86_400
_RETRY = 600  # after a failure, so a page without a network does not wait each time
_KINDS = ("input", "output", "cache_read", "cache_write")
_ALIASES = ("fable", "opus", "sonnet", "haiku")  # Claude Code's short names: each means the newest of its family

# Where each provider of Jarvis is in the public list.
_LISTS = {row["id"]: row.get("prices") or row["id"] for row in LISTED}


class Prices:
    def __init__(self, path: Path):
        self.path = path
        self.at = 0.0  # when the list was read
        self._tried = 0.0
        self._table: dict[str, dict[str, dict[str, Any]]] = {}
        try:
            saved = json.loads(path.read_text(encoding="utf-8"))
            self.at, self._table = float(saved["at"]), saved["table"]
        except (OSError, ValueError, KeyError, TypeError):
            pass

    async def refresh(self, client: httpx.AsyncClient | None = None) -> None:
        """Read the public list again when the copy is a day old. A failure keeps the copy."""
        now = time.time()
        if now - self.at < _DAY or now - self._tried < _RETRY:
            return
        self._tried = now
        own = client or httpx.AsyncClient(timeout=httpx.Timeout(12.0, connect=4.0))
        try:
            response = await own.get(SOURCE, headers={"User-Agent": "jarvis"})
            response.raise_for_status()
            table = reduced(response.json())
        except (httpx.HTTPError, ValueError):
            return
        finally:
            if client is None:
                await own.aclose()
        if not table:
            return
        self.at, self._table = now, table
        try:
            self.path.write_text(json.dumps({"at": now, "table": table}), encoding="utf-8")
        except OSError:
            pass  # it is read again next time

    def find(self, provider_id: str, model: str, name: str = "", at: float | None = None) -> dict[str, Any] | None:
        """The price of a model for a million tokens of each kind. None when the list has none."""
        upstream, _, rest = model.partition("/")
        models = self._table.get(_LISTS.get(provider_id, provider_id)) or {}
        if provider_id not in _LISTS or not models:
            models, model = (self._table.get(upstream) or {}, rest) if rest else (models, model)  # an agent's "upstream/model"
        plain = re.sub(r"\[\w+\]$", "", model)
        for key in (plain, re.sub(r"[-_@](\d{8}|\d{4}-\d{2}-\d{2})$", "", plain)):
            if key in models:
                return models[key]
        if name:
            for key, price in models.items():
                if display_name(key) == name:
                    return price
        if plain in _ALIASES:
            day = datetime.fromtimestamp(at or time.time(), timezone.utc).strftime("%Y-%m-%d")
            family = [price for key, price in models.items() if f"-{plain}-" in key and "" < price["released"] <= day]
            return max(family, key=lambda price: price["released"], default=None)
        return None

    def parts(self, price: dict[str, Any], usage: dict[str, Any]) -> dict[str, float]:
        """The cost of each kind of token, in US dollars."""
        return {kind: (usage.get(kind) or 0) * price[kind] / 1_000_000 for kind in _KINDS}


def reduced(data: Any) -> dict[str, dict[str, dict[str, Any]]]:
    """The public list with only what the Usage page needs. An entry that is not as expected is left out."""
    wanted = set(_LISTS.values())
    table: dict[str, dict[str, dict[str, Any]]] = {}
    for provider_id, provider in (data.items() if isinstance(data, dict) else ()):
        models = provider.get("models") if isinstance(provider, dict) else None
        if provider_id not in wanted or not isinstance(models, dict):
            continue
        for model_id, model in models.items():
            cost = model.get("cost") if isinstance(model, dict) else None
            if not isinstance(cost, dict) or not _amount(cost.get("input")) or not _amount(cost.get("output")):
                continue
            if not cost["input"] and not cost["output"]:
                continue  # part of a monthly plan, or not known
            price = {kind: float(cost[kind]) if _amount(cost.get(kind)) else float(cost["input"]) for kind in _KINDS}
            table.setdefault(provider_id, {})[model_id] = {**price, "released": str(model.get("release_date") or "")}
    return table


def _amount(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and 0 <= value < 1_000_000
