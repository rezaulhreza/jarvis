"""Web search through Tavily and the built-in search. No request leaves the test."""

from __future__ import annotations

import json
import sys
from types import SimpleNamespace

import httpx
import pytest

from jarvis.runtime import tools
from jarvis.runtime.tools import ToolContext, WebConfig, core_tools

FOUND = {"results": [{"title": "Gate", "url": "https://example.com/gate", "content": "The gate opens at nine.", "score": 0.9}]}
FIRECRAWL = {"data": [{"title": "Other", "url": "https://example.com/other", "description": "From Firecrawl."}]}


@pytest.fixture
def web(monkeypatch):
    """Answer every request with ``replies`` by host. Returns (search, replies, the requests made)."""
    for name in ("SEARXNG_URL", "TAVILY_API_KEY", "FIRECRAWL_API_KEY", "FIRECRAWL_URL"):
        monkeypatch.delenv(name, raising=False)
    replies: dict[str, httpx.Response | Exception] = {}
    sent: list[httpx.Request] = []
    real = httpx.AsyncClient

    def answer(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        reply = replies[request.url.host]
        if isinstance(reply, Exception):
            raise reply
        return reply

    monkeypatch.setattr(tools.httpx, "AsyncClient", lambda **kwargs: real(transport=httpx.MockTransport(answer), **kwargs))

    async def search(section, **arguments):
        tool = next(tool for tool in core_tools(WebConfig.load(section)) if tool.name == "web_search")
        return await tool.run({"query": "gate times", **arguments}, ToolContext())

    return search, replies, sent


async def test_a_search_with_a_tavily_key(web):
    search, replies, sent = web
    replies["api.tavily.com"] = httpx.Response(200, json=FOUND)
    result = await search({"tavily_api_key": "tvly-test"}, max_results=3)
    assert result.output == "1. Gate\n   https://example.com/gate\n   The gate opens at nine."
    assert result.meta == {"via": "tavily"} and not result.is_error
    assert str(sent[0].url) == "https://api.tavily.com/search" and sent[0].headers["authorization"] == "Bearer tvly-test"
    assert json.loads(sent[0].content) == {"query": "gate times", "max_results": 3, "search_depth": "basic"}


async def test_the_environment_key_wins_and_no_results_is_not_an_error(web, monkeypatch):
    search, replies, sent = web
    monkeypatch.setenv("TAVILY_API_KEY", "tvly-env")
    replies["api.tavily.com"] = httpx.Response(200, json={"results": []})
    result = await search({"tavily_api_key": "tvly-saved"})
    assert result.output == "No results." and not result.is_error
    assert sent[0].headers["authorization"] == "Bearer tvly-env"


async def test_your_own_searxng_comes_before_tavily(web):
    search, replies, sent = web
    replies["localhost"] = httpx.Response(200, json=FOUND)
    result = await search({"searxng_url": "http://localhost:8888", "tavily_api_key": "tvly-test"})
    assert result.meta == {"via": "searxng"} and [request.url.host for request in sent] == ["localhost"]


@pytest.mark.parametrize(("reply", "reason"), [
    (httpx.Response(401, json={"detail": {"error": "Unauthorized"}}), "Tavily refused the API key."),
    (httpx.Response(432), "The Tavily key or plan reached its limit."),
    (httpx.Response(500), "Tavily answered 500."),
    (httpx.ConnectError("down"), "Tavily could not be reached."),
    (httpx.Response(200, text="<html>"), "Tavily sent an answer that Jarvis cannot read."),
    (httpx.Response(200, json=["odd"]), "Tavily sent an answer that Jarvis cannot read."),
])
async def test_when_tavily_fails_another_search_answers_and_says_why(web, reply, reason):
    search, replies, _ = web
    replies.update({"api.tavily.com": reply, "firecrawl.test": httpx.Response(200, json=FIRECRAWL)})
    result = await search({"tavily_api_key": "tvly-test", "firecrawl_url": "https://firecrawl.test"})
    assert result.output.startswith(f"{reason} Jarvis used another search instead.\n\n1. Other")
    assert "tvly-test" not in result.output and not result.is_error and result.meta == {"via": "firecrawl"}


@pytest.mark.parametrize(("empty", "tries", "error"), [(0, 1, False), (2, 3, False), (9, 3, True)])
async def test_the_built_in_search_tries_again_when_the_engines_send_nothing(web, monkeypatch, empty, tries, error):
    asked = []

    class DDGS:
        def text(self, query, max_results):
            asked.append(query)
            if len(asked) <= empty:
                raise RuntimeError("No results found.")
            return [{"title": "Gate", "href": "https://example.com", "body": "Open."}]

    monkeypatch.setitem(sys.modules, "ddgs", SimpleNamespace(DDGS=DDGS))
    result = await web[0]({})
    assert len(asked) == tries and result.is_error is error
    assert result.output == ("The search failed: No results found." if error else "1. Gate\n   https://example.com\n   Open.")


async def test_a_slow_built_in_search_ends_with_its_own_error(web, monkeypatch):
    asked = []

    class DDGS:
        def text(self, query, max_results):
            asked.append(query)
            raise RuntimeError("the engines are slow")

    monkeypatch.setitem(sys.modules, "ddgs", SimpleNamespace(DDGS=DDGS))
    monkeypatch.setattr(tools, "_SEARCH_RETRY_SECONDS", -1)  # the first try took all the time there is
    result = await web[0]({})
    assert len(asked) == 1 and result.is_error and result.output == "The search failed: the engines are slow"


def test_the_settings_page_never_gets_a_saved_key_back(services, tmp_path):
    from fastapi.testclient import TestClient

    from jarvis.server.app import create_app
    client = TestClient(create_app(services=services, cwd=str(tmp_path)), base_url="http://127.0.0.1")
    saved = client.put("/api/settings/web", json={"tavily_api_key": "tvly-test"})
    assert saved.json()["tavily_api_key"] is True and "tvly-test" not in saved.text
    assert services.settings.section("web")["tavily_api_key"] == "tvly-test"
    assert client.put("/api/settings/web", json={"tavily_api_key": None}).json()["tavily_api_key"] in (None, False)
