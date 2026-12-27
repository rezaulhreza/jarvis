"""The numbers of the Usage page: tokens and cost over some days, by AI, model, chat and day.

A cost the provider returned is used as it is. The rest is worked out from list prices and marked as an estimate.
What a subscription used is counted at API prices, as "covered": the user does not pay it.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime, timedelta
from typing import Any

from ..llm.prices import Prices

KINDS = ("input", "cache_read", "cache_write", "output")
_HOW = {"local": "local", "subscription": "plan", "agent": "agent"}


def _amount() -> dict[str, Any]:
    # partly: some of the tokens have no known price, so the cost is at least this much.
    return {"tokens": 0, "cost": None, "partly": False, "answers": 0}


def _add(amount: dict[str, Any], tokens: int, cost: float | None) -> None:
    amount["tokens"] += tokens
    amount["answers"] += 1
    if cost is not None:
        amount["cost"] = (amount["cost"] or 0.0) + cost
    elif tokens:
        amount["partly"] = True


def _priced(row: dict[str, Any], how: str, prices: Prices) -> tuple[float | None, dict[str, float], bool]:
    """The cost of one answer, its parts by kind of token, and whether it is an estimate."""
    usage = row["usage"]
    if how == "local" or usage.get("billing") == "free":
        return 0.0, {}, False
    price = prices.find(row["provider"], row["model"], row["model_name"], row["at"])
    parts = prices.parts(price, usage) if price else {}
    listed = sum(parts.values())
    returned = usage.get("cost_usd")
    if usage.get("billing") == "metered" and isinstance(returned, (int, float)):
        scale = returned / listed if listed else 0
        return float(returned), {kind: value * scale for kind, value in parts.items()}, False
    return (listed if price else None), parts, price is not None and listed > 0


def report(rows: list[dict[str, Any]], prices: Prices, days: int, only: str | None,
           known: dict[str, tuple[str, str]], name: Callable[[str, str], str],
           now: datetime | None = None) -> dict[str, Any]:
    """``rows`` are Store.usage_rows(). ``known`` maps a provider to its label and kind. Days are local days."""
    today = (now or datetime.now()).date()
    dates = [(today - timedelta(days=back)).isoformat() for back in reversed(range(days))]
    # A colour belongs to an AI for good: its place is the order in which the AIs were first used.
    slots: dict[str, int] = {}
    for row in rows:
        slots.setdefault(row["provider"], len(slots))

    ais: dict[str, dict[str, Any]] = {}
    bars = {day: {"day": day, **_amount(), "parts": {}} for day in dates}
    models: dict[str, dict[str, Any]] = {}
    chats: dict[str, dict[str, Any]] = {}
    total = _amount()
    kinds = {kind: {"tokens": 0, "cost": 0.0} for kind in KINDS}
    money = {"key": None, "plan": None, "agent": None}
    estimated = False

    for row in rows:
        day = datetime.fromtimestamp(row["at"]).date().isoformat()
        if day not in bars:
            continue
        provider, usage = row["provider"], row["usage"]
        label, kind = known.get(provider, (provider, "local" if usage.get("billing") == "free" else "api"))
        how = _HOW.get(kind, "key")
        tokens = sum(usage.get(part) or 0 for part in KINDS)
        cost, parts, guess = _priced(row, how, prices)
        ai = ais.setdefault(provider, {"id": provider, "label": label, "how": how, "slot": slots[provider], **_amount()})
        _add(ai, tokens, cost)
        if only and provider != only:
            continue
        estimated = estimated or guess
        bar = bars[day]
        shown = row["model_name"] or name(provider, row["model"]) or label
        model = models.setdefault(f"{provider}/{shown}", {"id": f"{provider}/{shown}", "title": shown, "provider": provider, **_amount()})
        chat = chats.setdefault(row["session_id"], {"id": row["session_id"], "title": row["title"] or "New chat",
                                                    "provider": provider, **_amount()})
        chat["provider"] = provider  # the last AI that answered in it
        for amount in (total, bar, bar["parts"].setdefault(provider, _amount()), model, chat):
            _add(amount, tokens, cost)
        for part in KINDS:
            kinds[part]["tokens"] += usage.get(part) or 0
            kinds[part]["cost"] += parts.get(part, 0.0)
        if how in money and (cost is not None):
            money[how] = (money[how] or 0.0) + cost

    def by_use(found: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
        return sorted(found.values(), key=lambda item: (-(item["cost"] or 0), -item["tokens"], item["id"]))

    return {"days": days, "ais": by_use(ais), "total": total, "bars": list(bars.values()), "kinds": kinds,
            "models": by_use(models), "chats": by_use(chats)[:50], "paid": money["key"], "covered": money["plan"],
            "agents": money["agent"], "estimated": estimated, "prices_at": prices.at or None}
