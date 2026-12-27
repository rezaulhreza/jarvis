"""List prices and the numbers of the Usage page."""

from datetime import datetime, timedelta

import httpx
import pytest

from jarvis.llm.prices import Prices, reduced
from jarvis.runtime.usage_report import report

NOW = datetime(2026, 12, 20, 15, 0)
PUBLIC = {
    "anthropic": {"models": {
        "claude-sonnet-5": {"release_date": "2026-03-01", "cost": {"input": 3, "output": 15, "cache_read": 0.3, "cache_write": 3.75}},
        "claude-sonnet-5-5": {"release_date": "2026-09-01", "cost": {"input": 2, "output": 10, "cache_read": 0.1, "cache_write": 2.5}},
        "odd": {"cost": {"input": "free", "output": 1}},
        "plan": {"cost": {"input": 0, "output": 0}},
    }},
    "togetherai": {"models": {"maker/open-1": {"release_date": "2026-01-01", "cost": {"input": 1, "output": 2}}}},
    "nobody-lists-this": {"models": {"x": {"cost": {"input": 1, "output": 1}}}},
}
KNOWN = {"claude": ("Claude subscription", "subscription"), "together": ("Together AI", "api"), "ollama": ("Ollama", "local"),
         "openrouter": ("OpenRouter", "api"), "opencode": ("OpenCode", "agent")}


@pytest.fixture
def prices(tmp_path):
    found = Prices(tmp_path / "prices.json")
    found._table, found.at = reduced(PUBLIC), 1.0
    return found


def row(provider, model, back=0, chat="a", name="", at=None, **usage):
    return {"at": (at or NOW - timedelta(days=back)).timestamp(), "session_id": chat, "title": f"Chat {chat}", "provider": provider,
            "model": model, "model_name": name, "usage": {"input": 0, "output": 0, "cache_read": 0, "cache_write": 0, **usage}}


def made(rows, prices, days=7, only=None):
    return report(rows, prices, days, only, KNOWN, lambda provider, model: model, NOW)


def test_only_sound_prices_of_listed_providers_are_kept(prices):
    assert set(prices._table) == {"anthropic", "togetherai"}
    assert set(prices._table["anthropic"]) == {"claude-sonnet-5", "claude-sonnet-5-5"}
    assert prices._table["togetherai"]["maker/open-1"]["cache_read"] == 1  # no price of its own: the input price
    assert reduced(["not", "a", "list"]) == {}


def test_a_model_is_found_by_id_date_name_and_family(prices):
    find = prices.find
    assert find("anthropic", "claude-sonnet-5-5")["input"] == 2
    assert find("anthropic", "claude-sonnet-5-20260301")["input"] == 3
    assert find("claude", "sonnet[1m]", "Sonnet 5.5")["input"] == 2
    assert find("claude", "sonnet", at=datetime(2026, 5, 1).timestamp())["input"] == 3  # the newest one on that day
    assert find("claude", "sonnet", at=NOW.timestamp())["input"] == 2
    assert find("together", "maker/open-1")["output"] == 2
    assert find("opencode", "anthropic/claude-sonnet-5-5")["input"] == 2
    assert find("together", "unknown") is None and find("my-server", "claude-sonnet-5-5") is None


async def test_the_list_is_read_once_a_day_and_a_failure_keeps_the_copy(tmp_path):
    calls = []

    def answer(request):
        calls.append(request)
        return httpx.Response(200, json=PUBLIC) if len(calls) == 1 else httpx.Response(500)
    async with httpx.AsyncClient(transport=httpx.MockTransport(answer)) as web:
        prices = Prices(tmp_path / "prices.json")
        await prices.refresh(web)
        await prices.refresh(web)
        assert len(calls) == 1
        again = Prices(tmp_path / "prices.json")
        assert again.find("claude", "claude-sonnet-5-5")
        again.at -= 90_000
        await again.refresh(web)
        await again.refresh(web)  # not again so soon after a failure
        assert len(calls) == 2 and again.find("claude", "claude-sonnet-5-5")


def test_money_is_split_by_who_pays(prices):
    page = made([
        row("claude", "claude-sonnet-5-5", input=1_000_000, output=100_000, billing="subscription"),
        row("together", "maker/open-1", input=500_000, billing="unknown"),
        row("openrouter", "x/y", input=1000, billing="metered", cost_usd=0.25),
        row("ollama", "tiny", input=9000, output=1000, billing="free", cost_usd=0),
    ], prices)
    assert page["covered"] == pytest.approx(3.0) and page["paid"] == pytest.approx(0.75) and page["agents"] is None
    assert page["total"]["cost"] == pytest.approx(3.75) and page["estimated"] and not page["total"]["partly"]
    assert {ai["id"]: ai["how"] for ai in page["ais"]} == {"claude": "plan", "together": "key", "openrouter": "key", "ollama": "local"}
    assert page["kinds"]["output"]["cost"] == pytest.approx(1.0)


def test_a_cost_the_provider_returned_wins_over_the_list(prices):
    page = made([row("together", "maker/open-1", input=1_000_000, billing="metered", cost_usd=0.5)], prices)
    assert page["total"]["cost"] == 0.5 and page["kinds"]["input"]["cost"] == pytest.approx(0.5) and not page["estimated"]


def test_tokens_with_no_price_are_counted_and_said(prices):
    page = made([row("together", "new", input=10, billing="unknown")], prices)
    assert page["total"] == {"tokens": 10, "cost": None, "partly": True, "answers": 1} and page["paid"] is None
    page = made([row("together", "new", input=10), row("together", "maker/open-1", input=1_000_000)], prices)
    assert page["total"]["cost"] == 1 and page["total"]["partly"]


def test_days_filter_and_colours(prices):
    rows = [row("ollama", "tiny", back=40, input=5), row("claude", "sonnet", back=3, chat="b", name="Sonnet 5.5", input=100),
            row("together", "maker/open-1", chat="c", input=200)]
    page = made(rows, prices)
    assert len(page["bars"]) == 7 and page["bars"][-1]["day"] == "2026-12-20"
    assert [bar["tokens"] for bar in page["bars"]] == [0, 0, 0, 100, 0, 0, 200]
    assert {ai["id"]: ai["slot"] for ai in page["ais"]} == {"claude": 1, "together": 2}  # the old one keeps its own
    one = made(rows, prices, only="claude")
    assert one["total"]["tokens"] == 100 and len(one["ais"]) == 2 and [chat["title"] for chat in one["chats"]] == ["Chat b"]
    assert one["models"][0]["title"] == "Sonnet 5.5"


async def test_the_report_reads_the_saved_chats(harness, monkeypatch):
    from .conftest import run, say
    agent, _, session = harness([say("Hello.")])

    async def nothing(client=None):
        return None
    monkeypatch.setattr(agent.prices, "refresh", nothing)
    await run(agent, session, "hi")
    page = await agent.usage_report(1)
    assert page["total"]["tokens"] == 15 and page["ais"][0]["id"] == "fake" and page["chats"][0]["id"] == session["id"]
