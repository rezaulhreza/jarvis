"""Provider drivers, tested against canned server answers. No network."""

import json

import httpx
import pytest

from jarvis.llm import Registry
from jarvis.llm import codex as codex_driver
from jarvis.llm.catalog import BY_ID, custom_spec
from jarvis.llm.convert import ThinkSplitter, parse_tool_arguments, split_steps, transcript
from jarvis.llm.openai_compat import OpenAICompatProvider, to_wire
from jarvis.llm.types import ProviderError, Request, ToolSpec
from jarvis.runtime.config import Settings


def sse(*chunks):
    return "".join(f"data: {json.dumps(c) if not isinstance(c, str) else c}\n\n" for c in chunks) + "data: [DONE]\n\n"


def provider_with(handler, spec=None):
    provider = OpenAICompatProvider(spec or custom_spec("test", {"base_url": "http://test/v1"}), {})
    provider._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return provider


def request(**overrides):
    base = {"model": "m", "messages": [{"role": "user", "content": [{"type": "text", "text": "hi"}]}]}
    return Request(**{**base, **overrides})


async def collect(provider, req):
    return [event async for event in provider.stream(req)]


def delta(**fields):
    return {"choices": [{"delta": fields}]}


async def test_openai_stream_text_usage_and_stop():
    body = sse(delta(content="Hel"), delta(content="lo"), {"choices": [{"delta": {}, "finish_reason": "stop"}]},
               {"choices": [], "usage": {"prompt_tokens": 12, "completion_tokens": 3, "prompt_tokens_details": {"cached_tokens": 4}}})
    events = await collect(provider_with(lambda r: httpx.Response(200, text=body)), request())
    assert [e["text"] for e in events if e.type == "text.delta"] == ["Hel", "lo"]
    assert next(e for e in events if e.type == "block")["block"] == {"type": "text", "text": "Hello"}
    used = next(e for e in events if e.type == "usage")
    assert (used["input"], used["output"], used["cache_read"]) == (8, 3, 4)
    assert events[-1]["reason"] == "end"


async def test_openai_tool_call_arguments_arrive_in_pieces():
    def call(index=0, **function):
        return delta(tool_calls=[{"index": index, **({"id": "call_1"} if "name" in function else {}), "function": function}])

    body = sse(call(name="read_file", arguments=""), call(arguments='{"pa'), call(arguments='th": "a.txt"}'),
               {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]})
    events = await collect(provider_with(lambda r: httpx.Response(200, text=body)),
                           request(tools=[ToolSpec("read_file", "Read", {"type": "object", "properties": {}})]))
    assert [e.type for e in events] == ["tool.start", "tool.input.delta", "tool.input.delta", "tool.call", "stop"]
    final = events[3]
    assert final["name"] == "read_file" and final["input"] == {"path": "a.txt"} and final.get("invalid") is None
    assert events[-1]["reason"] == "tool_use"


async def test_openai_broken_tool_arguments_are_flagged_not_run():
    body = sse(delta(tool_calls=[{"index": 0, "id": "c1", "function": {"name": "bash", "arguments": '{"command": "ls'}}]),
               {"choices": [{"delta": {}, "finish_reason": "length"}]})
    events = await collect(provider_with(lambda r: httpx.Response(200, text=body)), request())
    assert "output limit" in next(e for e in events if e.type == "tool.call")["invalid"]


async def test_inline_think_tags_become_thinking_even_when_split_across_chunks():
    body = sse(delta(content="<thi"), delta(content="nk>plan it</th"), delta(content="ink>Answer"))
    events = await collect(provider_with(lambda r: httpx.Response(200, text=body)), request())
    assert "".join(e["text"] for e in events if e.type == "thinking.delta") == "plan it"
    assert "".join(e["text"] for e in events if e.type == "text.delta") == "Answer"


async def test_reasoning_field_is_thinking():
    body = sse(delta(reasoning_content="hmm"), delta(content="ok"))
    events = await collect(provider_with(lambda r: httpx.Response(200, text=body)), request())
    assert [e.type for e in events[:2]] == ["thinking.delta", "text.delta"]


@pytest.mark.parametrize("status,body,kind", [
    (401, {"error": {"message": "bad key"}}, "auth"),
    (404, {"error": {"message": "model not found"}}, "not_found"),
    (429, {"error": {"message": "slow down"}}, "rate_limit"),
    (503, "upstream down", "overloaded"),
    (400, {"error": {"message": "This model's maximum context length is 8192 tokens"}}, "context"),
    (402, {"error": {"message": "insufficient_quota"}}, "quota"),
])
async def test_http_errors_map_to_kinds(status, body, kind):
    provider = provider_with(lambda r: httpx.Response(status, json=body) if isinstance(body, dict) else httpx.Response(status, text=body))
    with pytest.raises(ProviderError) as caught:
        await collect(provider, request())
    assert caught.value.kind == kind


async def test_connection_refused_on_a_local_runtime_says_how_to_start_it():
    def refuse(r):
        raise httpx.ConnectError("refused")

    with pytest.raises(ProviderError) as caught:
        await collect(provider_with(refuse, BY_ID["ollama"]), request())
    assert caught.value.kind == "network" and "Ollama" in caught.value.hint


async def test_a_model_without_tool_support_is_retried_without_tools():
    seen = []

    def handler(r):
        payload = json.loads(r.content)
        seen.append(payload)
        if "tools" in payload:
            return httpx.Response(400, json={"error": {"message": "this model does not support tools"}})
        return httpx.Response(200, text=sse(delta(content="plain answer")))

    events = await collect(provider_with(handler), request(tools=[ToolSpec("t", "d", {"type": "object", "properties": {}})]))
    assert "tools" in seen[0] and "tools" not in seen[1]
    assert events[0].type == "notice" and "without them" in events[0]["text"]


async def test_error_inside_the_stream_is_raised():
    body = sse(delta(content="par"), {"error": {"message": "overloaded", "code": 503}})
    with pytest.raises(ProviderError) as caught:
        await collect(provider_with(lambda r: httpx.Response(200, text=body)), request())
    assert caught.value.kind == "overloaded"


async def test_model_list_and_local_status():
    provider = provider_with(lambda r: httpx.Response(200, json={"data": [{"id": "b"}, {"id": "a", "context_length": 4096}]}),
                             BY_ID["lmstudio"])
    models = await provider.list_models()
    assert [m.id for m in models] == ["a", "b"] and models[0].context_window == 4096
    assert (await provider.status()).ready
    empty = provider_with(lambda r: httpx.Response(200, json={"data": []}), BY_ID["lmstudio"])
    assert not (await empty.status()).ready


def test_wire_format_pairs_every_tool_call_with_a_result():
    turn = [{"type": "thinking", "text": "t"}, {"type": "text", "text": "Reading."},
            {"type": "tool_use", "id": "c1", "name": "read_file", "input": {"path": "a"}, "origin": "client"},
            {"type": "tool_use", "id": "c2", "name": "bash", "input": {"command": "ls"}, "origin": "client"},
            {"type": "tool_result", "tool_use_id": "c1", "output": "data", "is_error": False, "origin": "client"},
            {"type": "text", "text": "Done."}]
    wire = to_wire([{"role": "user", "content": [{"type": "text", "text": "go"}]}, {"role": "assistant", "content": turn}], "sys")
    assert [m["role"] for m in wire] == ["system", "user", "assistant", "tool", "tool", "assistant"]
    assert [c["id"] for c in wire[2]["tool_calls"]] == ["c1", "c2"]
    assert wire[4]["tool_call_id"] == "c2" and "did not finish" in wire[4]["content"]  # the stopped call gets a result
    assert wire[5]["content"] == "Done."


def test_wire_format_images_documents_and_foreign_tools():
    user = {"role": "user", "content": [{"type": "text", "text": "look"}, {"type": "document", "name": "n.md", "text": "body"},
                                        {"type": "image", "media_type": "image/png", "data": "AAAA"}]}
    assistant = {"role": "assistant", "content": [
        {"type": "tool_use", "id": "p1", "name": "Bash", "input": {"command": "ls"}, "origin": "provider"},
        {"type": "tool_result", "tool_use_id": "p1", "output": "a.txt", "is_error": False, "origin": "provider"},
        {"type": "text", "text": "One file."}]}
    wire = to_wire([user, assistant], "")
    assert wire[0]["content"][0]["text"].endswith('<document name="n.md">\nbody\n</document>')
    assert wire[0]["content"][1]["image_url"]["url"] == "data:image/png;base64,AAAA"
    assert "tool_calls" not in wire[1] and "[Ran Bash" in wire[1]["content"] and "a.txt" in wire[1]["content"]


def test_split_steps_and_helpers():
    blocks = [{"type": "text", "text": "a"}, {"type": "tool_use", "id": "1", "name": "x", "input": {}},
              {"type": "tool_result", "tool_use_id": "1", "output": "r"}, {"type": "text", "text": "b"}]
    steps = split_steps(blocks)
    assert len(steps) == 2 and len(steps[0][1]) == 1 and steps[1][1] == []
    assert parse_tool_arguments("") == ({}, None) and parse_tool_arguments("[1]")[1] and parse_tool_arguments("{")[1]
    assert "User: hi" in transcript([{"role": "user", "content": [{"type": "text", "text": "hi"}]}])


def test_think_splitter_handles_every_split_point():
    text = "before<think>inside</think>after"
    for cut in range(len(text) + 1):
        splitter = ThinkSplitter()
        pieces = splitter.feed(text[:cut]) + splitter.feed(text[cut:]) + splitter.flush()
        assert "".join(p for kind, p in pieces if kind == "text") == "beforeafter", cut
        assert "".join(p for kind, p in pieces if kind == "thinking") == "inside", cut


def test_anthropic_wire_keeps_signed_blocks_unchanged():
    anthropic_api = pytest.importorskip("jarvis.llm.anthropic_api")
    signed = {"type": "thinking", "thinking": "t", "signature": "sig"}
    turn = [{"type": "thinking", "text": "t", "raw": signed, "src": "anthropic"},
            {"type": "tool_use", "id": "toolu_1", "name": "read_file", "input": {"path": "a"}, "origin": "client",
             "raw": {"type": "tool_use", "id": "toolu_1", "name": "read_file", "input": {"path": "a"}}, "src": "anthropic"},
            {"type": "tool_result", "tool_use_id": "toolu_1", "output": "data", "is_error": False, "origin": "client"},
            {"type": "thinking", "text": "from another model"}, {"type": "text", "text": "Done."}]
    wire = anthropic_api.to_wire([{"role": "user", "content": [{"type": "text", "text": "go"}]},
                                  {"role": "assistant", "content": turn}])
    assert [m["role"] for m in wire] == ["user", "assistant", "user", "assistant"]
    assert wire[1]["content"][0] is signed
    assert wire[2]["content"][0] == {"type": "tool_result", "tool_use_id": "toolu_1", "content": "data", "is_error": False}
    assert wire[3]["content"] == [{"type": "text", "text": "Done."}]  # unsigned thinking is not sent back
    assert anthropic_api.is_legacy("claude-3-5-sonnet") and not anthropic_api.is_legacy("claude-opus-5-5")


def test_codex_items_map_to_tool_events():
    started = codex_driver._item_started({"type": "commandExecution", "id": "i1", "command": "ls"})
    assert [e.type for e in started] == ["tool.start", "tool.call"] and started[1]["input"] == {"command": "ls"}
    done = codex_driver._item_completed({"type": "commandExecution", "id": "i1", "command": "ls", "exitCode": 2,
                                         "aggregatedOutput": "boom", "status": "failed"})
    assert done[0]["is_error"] and done[0]["output"] == "boom" and done[0]["origin"] == "provider"
    assert codex_driver._item_completed({"type": "agentMessage", "id": "m", "text": "hi"})[0]["block"]["text"] == "hi"
    assert codex_driver._item_started({"type": "userMessage", "id": "u"}) == []
    assert codex_driver._turn_error({"message": "You hit your usage limit", "codexErrorInfo": "usageLimitExceeded"}).kind == "quota"
    assert codex_driver._turn_error({"message": "x", "codexErrorInfo": {"httpConnectionFailed": {}}}).kind == "network"


async def test_registry_prefers_local_then_sign_ins_and_reports_missing_setup(tmp_path, monkeypatch):
    for name in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    registry = Registry(Settings(tmp_path / "settings.yaml"))
    assert [spec.kind for spec in registry.specs()][:3] == ["local", "local", "local"]
    assert registry.split_route("ollama/qwen3:4b") == ("ollama", "qwen3:4b")
    assert registry.split_route("openrouter/meta/llama-3") == ("openrouter", "meta/llama-3")
    assert registry.split_route("nope/x") is None
    status = await registry.get("openai").status()
    assert not status.ready and "OPENAI_API_KEY" in status.hint
    registry.settings.set_provider("mine", base_url="http://localhost:9/v1")
    assert registry.spec("mine").driver == "openai"
    mine = await registry.get("mine").status()
    assert mine.ready and mine.detail == "Ready"  # no key is needed and none is set
    await registry.aclose()
