"""What a turn costs: only the cost a provider returns, per provider kind, and "unknown" otherwise."""

from __future__ import annotations

import dataclasses

from jarvis.llm import types as ev
from jarvis.llm.pricing import Meter, combine, totals
from tests.conftest import run

USAGE = {"input": 1_000_000, "output": 500_000, "cache_read": 2_000_000, "cache_write": 0}


def test_local_is_free_and_says_so():
    assert Meter("local").charge(USAGE) == (0.0, "free")
    assert Meter("local").billing == "free"


def test_a_subscription_figure_is_not_money_owed():
    assert Meter("subscription").charge({**USAGE, "cost_usd": 0.42}) == (None, "subscription")


def test_an_acp_agent_is_unknown():
    assert Meter("agent").charge({**USAGE, "cost_usd": 0.42}) == (None, "unknown")


def test_an_api_cost_comes_only_from_the_response():
    assert Meter("api").charge({**USAGE, "cost_usd": 0.25}) == (0.25, "metered")
    assert Meter("api").charge({**USAGE, "cost_usd": 0}) == (0.0, "metered")
    assert Meter("api").charge(USAGE) == (None, "unknown")  # tokens alone give no cost
    assert Meter("api").charge({**USAGE, "cost_usd": None}) == (None, "unknown")
    assert Meter("api").charge({**USAGE, "cost_usd": True}) == (None, "unknown")
    assert Meter("api").billing is None  # decided by the response


def test_the_least_certain_billing_wins_when_steps_are_combined():
    assert combine(None, "free") == "free"
    assert combine("free", "metered") == "metered"
    assert combine("metered", "unknown") == "unknown"
    assert combine("subscription", "free") == "subscription"


def test_totals_show_a_cost_only_when_every_turn_had_one():
    metered = {"input": 10, "output": 5, "cost_usd": 0.5, "billing": "metered"}
    assert totals([metered, metered]) == {"input": 20, "output": 10, "cache_read": 0, "cache_write": 0,
                                          "cost_usd": 1.0, "billing": "metered"}
    assert totals([metered, {"input": 1, "billing": "unknown", "cost_usd": None}])["cost_usd"] is None
    assert totals([{"input": 1, "cost_usd": 0.0}])["billing"] == "unknown"  # saved before billing existed
    assert totals([{"input": 1, "billing": "free", "cost_usd": 0.0}])["cost_usd"] == 0.0
    assert totals([])["billing"] == "unknown"


def test_registry_meter_follows_the_provider_kind(services):
    registry = services.registry
    assert registry.meter("ollama").billing == "free"
    assert registry.meter("claude").billing == "subscription"
    assert registry.meter("opencode").billing == "unknown"
    assert registry.meter("openai").billing is None


# --- a whole turn --------------------------------------------------------------

def _usage_step(text: str, **usage):
    return [ev.text_delta(text), ev.block({"type": "text", "text": text}), ev.usage(**usage), ev.stop("end")]


async def test_an_api_turn_carries_the_returned_cost_everywhere(harness, services):
    steps = [_usage_step("hi", input_tokens=1000, output_tokens=100, cost_usd=0.002),
             _usage_step("more", input_tokens=10, output_tokens=1, cost_usd=0.001)]
    agent, _, session = harness(steps)
    events = await run(agent, session, "hello")
    end = next(e for e in events if e["type"] == "turn.end")
    assert end["usage"]["billing"] == "metered" and end["usage"]["cost_usd"] == 0.002
    assert [e for e in events if e["type"] == "usage"][-1]["usage"]["cost_usd"] == 0.002
    stored = services.store.messages(session["id"])[-1]["meta"]["usage"]
    assert stored["billing"] == "metered" and stored["cost_usd"] == 0.002
    events = await run(agent, session, "again")
    saved = services.store.session(session["id"])["state"]["totals"]
    assert saved == {"input": 1010, "output": 101, "cache_read": 0, "cache_write": 0,
                     "cost_usd": 0.003, "billing": "metered"}
    row = next(r for r in services.store.usage_totals() if r["provider"] == "fake")
    assert row["billing"] == "metered" and row["cost_usd"] == 0.003 and row["turns"] == 2


async def test_an_api_turn_without_a_returned_cost_is_unknown(harness):
    agent, _, session = harness([_usage_step("hi", input_tokens=1000, output_tokens=100)])
    end = next(e for e in await run(agent, session, "hello") if e["type"] == "turn.end")
    assert end["usage"]["billing"] == "unknown" and end["usage"]["cost_usd"] is None


async def test_an_api_turn_with_no_usage_at_all_is_unknown(harness):
    agent, _, session = harness([[ev.text_delta("hi"), ev.stop("end")]])
    end = next(e for e in await run(agent, session, "hello") if e["type"] == "turn.end")
    assert end["usage"]["billing"] == "unknown" and end["usage"]["cost_usd"] is None


async def test_a_local_turn_is_free_even_without_usage(harness):
    agent, provider, session = harness([[ev.text_delta("hi"), ev.stop("end")]])
    provider.spec = dataclasses.replace(provider.spec, kind="local")
    end = next(e for e in await run(agent, session, "hello") if e["type"] == "turn.end")
    assert end["usage"]["billing"] == "free" and end["usage"]["cost_usd"] == 0.0


async def test_a_subscription_turn_hides_the_providers_own_figure(harness):
    agent, provider, session = harness([_usage_step("hi", input_tokens=10, output_tokens=5, cost_usd=0.9)])
    provider.spec = dataclasses.replace(provider.spec, kind="subscription")
    end = next(e for e in await run(agent, session, "hello") if e["type"] == "turn.end")
    assert end["usage"]["billing"] == "subscription" and end["usage"]["cost_usd"] is None


# --- the cost in the response -------------------------------------------------

def _openai_stream(usage: dict) -> str:
    import json
    chunks = [{"choices": [{"delta": {"content": "hi"}}]},
              {"choices": [{"delta": {}, "finish_reason": "stop"}], "usage": usage}]
    return "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks) + "data: [DONE]\n\n"


async def _usage_from(provider_id: str, usage: dict) -> dict:
    import httpx

    from jarvis.llm.catalog import BY_ID
    from jarvis.llm.openai_compat import OpenAICompatProvider
    from jarvis.llm.types import Request

    provider = OpenAICompatProvider(BY_ID[provider_id], {"api_key": "test-key"})
    body = _openai_stream(usage)
    provider._client = httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(200, text=body)))
    request = Request(model="m", messages=[{"role": "user", "content": [{"type": "text", "text": "hi"}]}])
    events = [event async for event in provider.stream(request)]
    return next(event for event in events if event.type == "usage").data


async def test_openrouter_returns_its_cost_in_usage():
    used = await _usage_from("openrouter", {"prompt_tokens": 10, "completion_tokens": 4, "cost": 0.0123})
    assert used["cost_usd"] == 0.0123


async def test_xai_returns_its_cost_in_ticks():
    used = await _usage_from("xai", {"prompt_tokens": 10, "completion_tokens": 4, "cost_in_usd_ticks": 25_760_000})
    assert used["cost_usd"] == 0.002576


async def test_other_providers_and_missing_fields_give_no_cost():
    assert (await _usage_from("openai", {"prompt_tokens": 10, "completion_tokens": 4, "cost": 1.0}))["cost_usd"] is None
    assert (await _usage_from("xai", {"prompt_tokens": 10, "completion_tokens": 4}))["cost_usd"] is None
    assert (await _usage_from("openrouter", {"prompt_tokens": 1, "cost": "0.5"}))["cost_usd"] is None
