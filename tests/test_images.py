"""Tool results that carry pictures: the stored record, the events and every wire format."""

from __future__ import annotations

import copy
from typing import Any

import pytest

from jarvis.llm import openai_compat
from jarvis.llm.convert import IMAGE_CAPTION, IMAGE_LEFT_OUT, limit_tool_images
from jarvis.runtime.connectors import Connectors
from jarvis.runtime.tools import Tool, ToolContext, ToolResult, schema

from .conftest import call, run, say

PNG = {"media_type": "image/png", "data": "iVBORw0KGgo="}


def _turn(count: int) -> list[dict[str, Any]]:
    """An assistant turn with ``count`` tool calls, each with a result that has a picture."""
    blocks: list[dict[str, Any]] = []
    for index in range(count):
        blocks.append({"type": "tool_use", "id": f"t{index}", "name": "computer", "input": {"action": "screenshot"},
                       "origin": "client"})
        blocks.append({"type": "tool_result", "tool_use_id": f"t{index}", "output": f"shot {index}", "is_error": False,
                       "origin": "client", "images": [dict(PNG)]})
    blocks.append({"type": "text", "text": "Done."})
    return blocks


def _history(count: int) -> list[dict[str, Any]]:
    return [{"role": "user", "content": [{"type": "text", "text": "look"}]},
            {"role": "assistant", "content": _turn(count)}]


def test_only_the_last_three_tool_images_are_kept_and_the_record_is_untouched():
    history = _history(5)
    before = copy.deepcopy(history)
    sent = limit_tool_images(history)
    results = [b for b in sent[1]["content"] if b["type"] == "tool_result"]
    assert [bool(r.get("images")) for r in results] == [False, False, True, True, True]
    assert results[0]["output"] == f"shot 0\n{IMAGE_LEFT_OUT}"
    assert results[4]["output"] == "shot 4"
    assert history == before  # the stored messages are not changed
    assert limit_tool_images(_history(2)) is not None and limit_tool_images(_history(3))[1]["content"] == _turn(3)


def test_anthropic_sends_tool_images_as_image_blocks_in_the_result():
    anthropic_api = pytest.importorskip("jarvis.llm.anthropic_api")
    wire = anthropic_api.to_wire(_history(4))
    results = [m for m in wire if m["role"] == "user" and isinstance(m["content"], list)
               and m["content"][0].get("type") == "tool_result"]
    assert len(results) == 4
    first, last = results[0]["content"][0], results[-1]["content"][0]
    assert first["content"] == f"shot 0\n{IMAGE_LEFT_OUT}"  # the oldest picture is left out
    assert last["content"] == [
        {"type": "text", "text": "shot 3"},
        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": PNG["data"]}},
    ]


def test_openai_sends_tool_images_in_a_user_message_after_the_tool_messages():
    turn = [{"type": "tool_use", "id": "a", "name": "computer", "input": {}, "origin": "client"},
            {"type": "tool_use", "id": "b", "name": "read_file", "input": {}, "origin": "client"},
            {"type": "tool_result", "tool_use_id": "a", "output": "clicked", "is_error": False, "origin": "client",
             "images": [dict(PNG)]},
            {"type": "tool_result", "tool_use_id": "b", "output": "text", "is_error": False, "origin": "client"},
            {"type": "text", "text": "Done."}]
    wire = openai_compat.to_wire([{"role": "user", "content": [{"type": "text", "text": "go"}]},
                                  {"role": "assistant", "content": turn}], "sys")
    assert [m["role"] for m in wire] == ["system", "user", "assistant", "tool", "tool", "user", "assistant"]
    assert wire[3]["content"] == "clicked" and wire[4]["content"] == "text"
    pictures = wire[5]["content"]
    assert pictures[0] == {"type": "text", "text": IMAGE_CAPTION}
    assert pictures[1] == {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{PNG['data']}"}}
    assert len(pictures) == 2


def test_openai_leaves_old_tool_images_out():
    wire = openai_compat.to_wire(_history(5), "")
    picture_messages = [m for m in wire if m["role"] == "user" and isinstance(m["content"], list)]
    assert len(picture_messages) == 3
    assert [m["content"] for m in wire if m["role"] == "tool"][0] == f"shot 0\n{IMAGE_LEFT_OUT}"


class _Part:
    def __init__(self, **fields: Any):
        self.__dict__.update(fields)


class _Session:
    def __init__(self, result: Any):
        self.result = result

    async def call_tool(self, name: str, arguments: dict[str, Any], read_timeout_seconds: int = 0) -> Any:
        return self.result


async def test_connector_image_parts_pass_through():
    result = _Part(content=[_Part(type="text", text="the page"), _Part(type="image", data="abc", mime_type="image/jpeg")],
                   is_error=False)
    connectors = Connectors({})
    connectors._sessions["shots"] = _Session(result)
    tool = connectors._wrap("shots", _Part(name="screenshot", description="", inputSchema={}, annotations=None))
    out = await tool.run({}, ToolContext())
    assert out.output == "the page" and not out.is_error
    assert out.images == [{"media_type": "image/jpeg", "data": "abc"}]


async def test_connector_errors_are_flagged_with_mcp_field_names():
    connectors = Connectors({})
    connectors._sessions["s"] = _Session(_Part(content=[_Part(type="text", text="nope")], is_error=True))
    tool = connectors._wrap("s", _Part(name="x", description="", inputSchema={}, annotations=None))
    assert (await tool.run({}, ToolContext())).is_error


async def test_a_tool_image_is_stored_and_sent_in_the_event(harness, services, monkeypatch):
    async def look(arguments, context):
        return ToolResult("Screenshot 10x10 pixels.", images=[dict(PNG)])

    extra = Tool("look", "Take a picture.", schema({}), "safe", look)
    original = services.tools
    monkeypatch.setattr(services, "tools", lambda session_id=None: original(session_id) + [extra])
    agent, provider, session = harness([call("t1", "look", {}), say("I see it.")])
    events = await run(agent, session, "look")
    result = next(e for e in events if e["type"] == "tool.result")
    assert result["images"] == [PNG]
    stored = services.store.messages(session["id"])[-1]["content"]
    block = next(b for b in stored if b["type"] == "tool_result")
    assert block["images"] == [PNG]
    # The second model step got the picture in its history.
    sent = provider.requests[1].messages[-1]["content"]
    assert next(b for b in sent if b["type"] == "tool_result")["images"] == [PNG]


async def test_a_result_without_images_has_no_images_key(harness, services):
    agent, provider, session = harness([call("t1", "read_file", {"path": "missing.txt"}), say("ok")])
    events = await run(agent, session, "read")
    result = next(e for e in events if e["type"] == "tool.result")
    assert "images" not in result
