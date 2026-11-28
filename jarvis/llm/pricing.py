"""What a turn costs. Only the figure the provider returns with the response counts: prices change,
so Jarvis keeps no price list and never works a cost out from token counts.

``billing`` says how a turn is paid for:
  free          a local runtime: the cost is 0
  subscription  a subscription covers it: no cost per turn
  metered       an API returned the cost of the turn
  unknown       nothing says what it costs (an ACP agent, or an API that returned no cost)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

# Least certain last: combining two steps keeps the less certain one.
_ORDER = ("free", "subscription", "metered", "unknown")


def combine(first: str | None, second: str | None) -> str | None:
    """The billing of two steps together. None means no step has been counted yet."""
    if first is None:
        return second
    if second is None:
        return first
    return max(first, second, key=_ORDER.index)


def shown_cost(billing: str | None, cost: float) -> float | None:
    """The cost to show: a number only when every step had a known cost."""
    if billing == "free":
        return 0.0
    if billing == "metered":
        return round(cost, 6)
    return None


@dataclass(frozen=True, slots=True)
class Meter:
    """Bills the usage events of one provider. ``kind`` is the provider kind: local, subscription, api or agent."""

    kind: str

    @property
    def billing(self) -> str | None:
        """The billing known before any usage arrives. None for an API: it depends on the response."""
        return {"local": "free", "subscription": "subscription", "agent": "unknown"}.get(self.kind)

    def charge(self, usage: dict[str, Any]) -> tuple[float | None, str]:
        """The cost of one usage event and its billing."""
        known = self.billing
        if known == "free":
            return 0.0, "free"
        if known is not None:
            return None, known  # a subscription's own figure is not money the user owes
        reported = usage.get("cost_usd")
        if isinstance(reported, (int, float)) and not isinstance(reported, bool) and reported >= 0:
            return float(reported), "metered"
        return None, "unknown"


def totals(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Token totals of saved usage records, with one billing and the cost when it is known."""
    sums = {"input": 0, "output": 0, "cache_read": 0, "cache_write": 0}
    billing: str | None = None
    cost = 0.0
    for usage in rows:
        for key in sums:
            sums[key] += usage.get(key) or 0
        # A record saved before billing existed says nothing about its cost.
        billing = combine(billing, usage.get("billing") or "unknown")
        if isinstance(usage.get("cost_usd"), (int, float)):
            cost += usage["cost_usd"]
    billing = billing or "unknown"
    return {**sums, "cost_usd": shown_cost(billing, cost), "billing": billing}
