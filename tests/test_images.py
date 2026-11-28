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


# --- pictures from tools that the provider runs ------------------------------------

def _png(path, size=(8, 8)):
    from PIL import Image
    Image.new("RGB", size, "red").save(path)
    return path


def test_claude_code_read_of_an_image_passes_the_picture_through():
    claude_code = pytest.importorskip("jarvis.llm.claude_code")
    # The shape Claude Code sends for a Read of a PNG (checked with a real Read).
    content = [{"type": "image", "source": {"type": "base64", "data": "AAAA", "media_type": "image/png"}},
               {"type": "text", "text": "an 8x8 image"}]
    text, pictures = claude_code._result_parts(content)
    assert text == "an 8x8 image" and pictures == [{"media_type": "image/png", "data": "AAAA"}]
    assert claude_code._result_parts("plain") == ("plain", [])
    record = {"type": "image", "file": {"base64": "BBBB", "type": "image/png", "originalSize": 75}}
    assert claude_code._pictures_from_tool_result(record) == [{"media_type": "image/png", "data": "BBBB"}]
    assert claude_code._pictures_from_tool_result({"type": "text"}) == []


def test_codex_image_items_read_the_file(tmp_path):
    from jarvis.llm import codex
    shown = _png(tmp_path / "shot.png")
    view = codex._item_completed({"type": "imageView", "id": "v1", "path": str(shown)})[0]
    assert view["images"][0]["media_type"] == "image/png" and not view["is_error"]
    made = codex._item_completed({"type": "imageGeneration", "id": "g1", "status": "completed", "savedPath": str(shown)})[0]
    assert made["images"] and made["meta"]["image_path"] == str(shown)
    missing = codex._item_completed({"type": "imageView", "id": "v2", "path": str(tmp_path / "gone.png")})[0]
    assert missing["is_error"] and "images" not in missing.data
    assert codex._describe({"type": "imageView", "id": "v1", "path": "a.png"}) == ("view_image", {"path": "a.png"})


def test_codex_mcp_images_are_pictures_not_text():
    from jarvis.llm import codex
    item = {"type": "mcpToolCall", "id": "m1", "server": "s", "tool": "t", "status": "completed", "arguments": {},
            "result": {"content": [{"type": "text", "text": "done"}, {"type": "image", "data": "CCCC", "mimeType": "image/png"}]}}
    event = codex._item_completed(item)[0]
    assert event["images"] == [{"media_type": "image/png", "data": "CCCC"}] and "CCCC" not in event["output"]


def test_acp_image_content_blocks_reach_the_result():
    from jarvis.llm import acp
    from jarvis.llm.types import Request
    turn = acp._Turn(None, Request(model="m", messages=[]))
    turn._tool({"toolCallId": "c1", "title": "Read", "kind": "read", "status": "in_progress"})
    events = turn._tool({"toolCallId": "c1", "status": "completed", "content": [
        {"type": "content", "content": {"type": "image", "data": "DDDD", "mimeType": "image/jpeg"}},
        {"type": "content", "content": {"type": "text", "text": "a photo"}}]})
    result = next(e for e in events if e.type == "tool.result")
    assert result["images"] == [{"media_type": "image/jpeg", "data": "DDDD"}] and result["output"] == "a photo"


# --- the size rule -------------------------------------------------------------------

def test_large_images_are_scaled_down_or_left_out(monkeypatch):
    import base64
    import io

    from PIL import Image

    from jarvis.llm import convert
    buffer = io.BytesIO()
    Image.effect_noise((900, 900), 80).convert("RGB").save(buffer, "PNG")
    big = {"media_type": "image/png", "data": base64.b64encode(buffer.getvalue()).decode()}
    monkeypatch.setattr(convert, "MAX_IMAGE", len(big["data"]) - 1)
    kept, note = convert.fit_images([big, dict(PNG), {"media_type": "text/html", "data": "x"}])
    assert note == "" and kept[0]["media_type"] == "image/jpeg" and len(kept[0]["data"]) < len(big["data"])
    assert kept[1] == PNG and len(kept) == 2  # a non-image is dropped without a note
    monkeypatch.setattr(convert, "MAX_IMAGE", 10)
    kept, note = convert.fit_images([big, dict(PNG)])
    assert kept == [] and note == "[2 images were left out because they are too large.]"


async def test_the_size_rule_applies_before_storing(harness, services, monkeypatch):
    from jarvis.llm import convert

    async def look(arguments, context):
        return ToolResult("A huge picture.", images=[{"media_type": "image/png", "data": "x" * 64}])

    monkeypatch.setattr(convert, "MAX_IMAGE", 10)
    monkeypatch.setattr(convert, "_scaled", lambda item: None)
    original = services.tools
    monkeypatch.setattr(services, "tools", lambda session_id=None: original(session_id) + [
        Tool("look", "Look.", schema({}), "safe", look)])
    agent, provider, session = harness([call("t1", "look", {}), say("ok")])
    events = await run(agent, session, "look")
    result = next(e for e in events if e["type"] == "tool.result")
    assert "images" not in result and result["output"].endswith("left out because it is too large.]")
    stored = next(b for b in services.store.messages(session["id"])[-1]["content"] if b["type"] == "tool_result")
    assert "images" not in stored and "too large" in stored["output"]


# --- the file preview route ----------------------------------------------------------

@pytest.fixture
def preview(services, tmp_path):
    from fastapi.testclient import TestClient

    from jarvis.server.app import create_app
    folder = tmp_path / "project"
    folder.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    session = services.store.create_session(cwd=str(folder))
    with TestClient(create_app(services, cwd=str(folder))) as client:
        yield client, session, folder, outside


def _get(client, session, path, **headers):
    return client.get(f"/api/sessions/{session['id']}/file", params={"path": str(path)}, headers=headers)


def test_preview_serves_images_pdfs_and_text_inside_the_folder(preview):
    client, session, folder, _ = preview
    _png(folder / "dot.png")
    (folder / "notes.md").write_bytes(b"# Notes\n")  # bytes, so Windows does not change the line ending
    (folder / "page.html").write_text("<script>alert(1)</script>")
    (folder / "doc.pdf").write_bytes(b"%PDF-1.4\n%%EOF\n")
    image = _get(client, session, folder / "dot.png")
    assert image.status_code == 200 and image.headers["content-type"] == "image/png"
    assert image.headers["x-content-type-options"] == "nosniff"
    assert _get(client, session, "notes.md").text == "# Notes\n"  # relative to the chat's folder
    page = _get(client, session, folder / "page.html")
    assert page.status_code == 200 and page.headers["content-type"].startswith("text/plain")  # never run as a page
    assert _get(client, session, folder / "doc.pdf").headers["content-type"] == "application/pdf"


def test_preview_outside_the_folder_needs_a_mention(preview, services):
    client, session, folder, outside = preview
    picture = _png(outside / "preview.png")
    assert _get(client, session, picture).status_code == 404
    services.store.add_message(session["id"], "assistant", [
        {"type": "tool_use", "id": "r1", "name": "Read", "input": {"file_path": str(picture)}, "origin": "provider"}])
    assert _get(client, session, picture).status_code == 200
    other = services.store.create_session(cwd=str(folder))
    assert _get(client, other, picture).status_code == 404  # the mention belongs to the other chat


def test_preview_refuses_traversal_links_binaries_and_strangers(preview, services):
    client, session, folder, outside = preview
    (outside / "secret.txt").write_text("secret")
    assert _get(client, session, f"{folder}/../outside/secret.txt").status_code == 404
    assert _get(client, session, "../outside/secret.txt").status_code == 404
    (folder / "link.txt").symlink_to(outside / "secret.txt")
    assert _get(client, session, folder / "link.txt").status_code == 404
    (folder / "data.bin").write_bytes(b"\x00\x01\x02binary")
    assert _get(client, session, folder / "data.bin").status_code == 404
    big = folder / "big.txt"
    with big.open("wb") as handle:
        handle.truncate(15 * 1024 * 1024 + 1)
    assert _get(client, session, big).status_code == 404
    assert _get(client, session, folder / "missing.png").status_code == 404
    assert client.get("/api/sessions/nope/file", params={"path": str(folder / "x")}).status_code == 404
    refused = _get(client, session, folder / "missing.png")
    assert refused.json() == _get(client, session, outside / "secret.txt").json()  # every refusal looks the same


def test_preview_refuses_other_sites(preview):
    client, session, folder, _ = preview
    _png(folder / "dot.png")
    assert _get(client, session, folder / "dot.png", origin="https://evil.example").status_code == 403
    assert _get(client, session, folder / "dot.png", **{"sec-fetch-site": "cross-site"}).status_code == 403
    assert _get(client, session, folder / "dot.png", **{"sec-fetch-site": "same-origin"}).status_code == 200
