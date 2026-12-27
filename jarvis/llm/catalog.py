"""The providers Jarvis knows. ``SPECS`` are always there. ``providers.json`` lists many more, and one of
those is a provider once the user adds it. Any other entry in settings with a ``base_url`` is treated as
an OpenAI-compatible server, so a new one needs no code."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True, slots=True)
class Spec:
    id: str
    label: str
    kind: str  # local | subscription | api | agent
    driver: str  # openai | anthropic | claude_code | codex | acp | speech (no chat)
    base_url: str = ""
    key_env: tuple[str, ...] = ()
    needs_key: bool = True
    default_model: str = ""
    url_env: str = ""
    help: str = ""
    command: tuple[str, ...] = ()  # an ACP agent's start command
    models_command: tuple[str, ...] = ()  # lists "upstream/model" lines, for an agent whose session reports no models


SPECS: tuple[Spec, ...] = (
    # Local AI: any OpenAI-compatible runtime on this machine.
    Spec("ollama", "Ollama", "local", "openai", "http://localhost:11434/v1", needs_key=False,
         url_env="OLLAMA_HOST", help="Start Ollama, then pull a model: ollama pull <model>"),
    Spec("lmstudio", "LM Studio", "local", "openai", "http://localhost:1234/v1", needs_key=False,
         url_env="LMSTUDIO_HOST", help="Open LM Studio, load a model and start the local server"),
    Spec("llamacpp", "llama.cpp", "local", "openai", "http://localhost:8080/v1", needs_key=False,
         url_env="LLAMACPP_HOST", help="Run llama-server -m <model.gguf>"),
    # Subscriptions: the official apps hold the sign-in, Jarvis holds no token.
    Spec("claude", "Claude subscription", "subscription", "claude_code", needs_key=False,
         default_model="opus", help="Sign in once with: jarvis login claude"),
    Spec("chatgpt", "ChatGPT / Codex", "subscription", "codex", needs_key=False,
         help="Install Codex and sign in once with: jarvis login chatgpt"),
    # APIs.
    Spec("anthropic", "Anthropic API", "api", "anthropic", key_env=("ANTHROPIC_API_KEY",),
         default_model="claude-opus-5-5"),
    Spec("openai", "OpenAI API", "api", "openai", "https://api.openai.com/v1", ("OPENAI_API_KEY",)),
    Spec("openrouter", "OpenRouter", "api", "openai", "https://openrouter.ai/api/v1", ("OPENROUTER_API_KEY",)),
    Spec("gemini", "Google Gemini", "api", "openai",
         "https://generativelanguage.googleapis.com/v1beta/openai", ("GEMINI_API_KEY", "GOOGLE_API_KEY")),
    Spec("groq", "Groq", "api", "openai", "https://api.groq.com/openai/v1", ("GROQ_API_KEY",)),
    Spec("deepseek", "DeepSeek", "api", "openai", "https://api.deepseek.com/v1", ("DEEPSEEK_API_KEY",)),
    Spec("xai", "xAI", "api", "openai", "https://api.x.ai/v1", ("XAI_API_KEY",)),
    Spec("mistral", "Mistral", "api", "openai", "https://api.mistral.ai/v1", ("MISTRAL_API_KEY",)),
    Spec("together", "Together AI", "api", "openai", "https://api.together.xyz/v1", ("TOGETHER_API_KEY",)),
    Spec("fireworks", "Fireworks", "api", "openai", "https://api.fireworks.ai/inference/v1", ("FIREWORKS_API_KEY",)),
    Spec("cerebras", "Cerebras", "api", "openai", "https://api.cerebras.ai/v1", ("CEREBRAS_API_KEY",)),
    Spec("ollama_cloud", "Ollama Cloud", "api", "openai", "https://ollama.com/v1", ("OLLAMA_API_KEY",)),
    # Speech only: no chat models. Their requests are in runtime/deepgram.py and runtime/elevenlabs.py.
    Spec("deepgram", "Deepgram", "api", "speech", "https://api.deepgram.com", ("DEEPGRAM_API_KEY",),
         help="Speech only: set voice.tts or voice.stt to deepgram/<model>"),
    Spec("elevenlabs", "ElevenLabs", "api", "speech", "https://api.elevenlabs.io/v1", ("ELEVENLABS_API_KEY",),
         help="Speech only: set voice.tts or voice.stt to elevenlabs/<model id>"),
    # ACP agents: each holds its own sign-in and runs its own tools. Commands are from each agent's own docs.
    Spec("opencode", "OpenCode", "agent", "acp", needs_key=False, command=("opencode", "acp"),
         # --standalone: a private server that ends with the command, not a shared one that stays running.
         models_command=("opencode", "models", "--standalone"),
         help="Install OpenCode (opencode.ai), then sign in with: opencode acp --login"),
    Spec("gemini_cli", "Gemini CLI", "agent", "acp", needs_key=False, command=("gemini", "--acp"),
         help="Install Gemini CLI and run gemini once to sign in"),
    Spec("antigravity", "Google Antigravity", "agent", "acp", needs_key=False, command=("agy", "acp"),
         help="Install the Antigravity CLI, then sign in with: agy acp --login"),
)

BY_ID = {spec.id: spec for spec in SPECS}

# What the "Add an AI" list shows: name, address, logo and the page where a key comes from.
LISTED: list[dict[str, Any]] = json.loads((Path(__file__).parent / "providers.json").read_text(encoding="utf-8"))

# The listed providers that are not in SPECS. Their keys come from settings only, never from the environment:
# a variable such as OPENAI_API_KEY must not go to another company's server.
KNOWN = {
    row["id"]: Spec(row["id"], row["name"], "local" if row["group"] == "local" else "api", "openai", row["url"],
                    needs_key=row["group"] != "local",
                    help=f"Start {row['name']} and load a model" if row["group"] == "local" else "")
    for row in LISTED if row["id"] not in BY_ID
}

# Order used to pick a provider on first run: local first, then sign-ins, then keys.
# An ACP agent is never picked by itself: an installed agent may still need its own setup.
PREFERENCE = tuple(spec.id for spec in SPECS if spec.kind != "agent")


def flag(value: object) -> bool:
    """A yes/no setting. Settings written by hand may hold "true", "yes" or "1" as text."""
    if isinstance(value, str):
        return value.strip().lower() in ("true", "yes", "on", "1")
    return bool(value)


def custom_spec(provider_id: str, entry: dict) -> Spec:
    """An OpenAI-compatible server the user added in settings."""
    return Spec(provider_id, str(entry.get("label") or provider_id), str(entry.get("kind") or "api"),
                "openai", str(entry["base_url"]), needs_key=False)


def acp_spec(provider_id: str, entry: dict) -> Spec:
    """An agent the user added in settings with ``acp: [command, arg, ...]``."""
    command = entry.get("acp")
    parts = tuple(str(part) for part in command) if isinstance(command, list) else tuple(str(command or "").split())
    return Spec(provider_id, str(entry.get("label") or provider_id), "agent", "acp", needs_key=False,
                command=parts, help=f"Check the acp command: jarvis config set {provider_id} acp \"<command>\"")
