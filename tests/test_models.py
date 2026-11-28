"""Model lists and model names, with fake agent output."""

from __future__ import annotations

import pytest

from jarvis.llm.names import display_name, model_name
from jarvis.llm.types import ModelInfo

# --- names -------------------------------------------------------------------


@pytest.mark.parametrize(("model", "name"), [
    ("claude-sonnet-5-5", "Sonnet 5.5"),
    ("claude-opus-5", "Opus 5"),
    ("claude-haiku-4-5-20251001", "Haiku 4.5"),
    ("claude-3-5-sonnet-20241022", "Sonnet 3.5"),
    ("claude-opus-5-5[1m]", "Opus 5.5 (1M)"),
    ("claude-opus-5-5-fast", "Opus 5.5 Fast"),
    ("anthropic/claude-sonnet-5.5", "Sonnet 5.5"),
    ("sonnet", "Sonnet"),
    ("gpt-5.1-codex", "GPT-5.1 Codex"),
    ("gpt-6-luna", "GPT-6 Luna"),
    ("gpt-4o-mini", "GPT-4o Mini"),
    ("gpt-4o-2024-08-06", "GPT-4o"),
    ("gpt-oss:20b", "GPT-OSS 20B"),
    ("o3-mini", "o3 Mini"),
    ("gemini-2.5-flash", "Gemini 2.5 Flash"),
    ("models/gemini-2.5-pro", "Gemini 2.5 Pro"),
    ("qwen3:8b", "Qwen3 8B"),
    ("llama3.2:latest", "Llama3.2"),
    ("glm-5.3-flash", "GLM 5.3 Flash"),
    ("/some/folder/Meta-Llama-3.1-8B-Instruct.gguf", "Meta Llama 3.1 8B Instruct"),
    ("default", "Default"),
    ("", ""),
])
def test_a_model_id_becomes_a_display_name(model, name):
    assert display_name(model) == name


def test_a_reported_name_wins_when_it_says_more_than_the_id():
    assert model_name("sonnet", "Sonnet 5.5") == "Sonnet 5.5"
    assert model_name("gpt-6-luna", "GPT-6-Luna") == "GPT-6 Luna"  # the id again, in another spelling
    assert model_name("gpt-5.1-codex", "gpt-5.1-codex") == "GPT-5.1 Codex"
    assert model_name("up/claude-fable-5", "up/Claude Fable 5") == "Fable 5"
    # The id shows the upstream already.
    assert model_name("up/claude-fable-5", "up/Claude Fable 5 (latest)") == "Fable 5 (latest)"
    # Every Claude name is written the same way, with the family first.
    assert model_name("up/claude-fable-5-1", "up/Claude Fable 5.1") == "Fable 5.1"
    assert model_name("up/claude-ish", "up/Claude Ish 2") == "Claude Ish 2"
    assert model_name("claude-opus-5-5", "") == "Opus 5.5"


def test_model_info_carries_the_name():
    assert ModelInfo("claude-sonnet-5-5").to_dict()["name"] == "Sonnet 5.5"
