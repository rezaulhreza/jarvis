"""The two subscription providers in full mode (the default) and in lean mode. No process is started."""

from __future__ import annotations

from dataclasses import dataclass

import pytest

from jarvis.llm import claude_code, codex
from jarvis.llm.catalog import flag
from jarvis.llm.types import Request


@dataclass
class _Hosted:
    name: str
    risk: str = "safe"


def _request(**extra) -> Request:
    fields = {"system": "You are Jarvis.", "cwd": "/work", "extra_tools": [_Hosted("memory"), _Hosted("ask_user")],
              **extra}
    return Request(model="opus", messages=[{"role": "user", "content": [{"type": "text", "text": "hi"}]}], **fields)


def test_claude_full_mode_keeps_claude_codes_own_setup_and_appends_the_jarvis_prompt():
    fields = claude_code.option_fields(_request(), lean=False, mcp_servers={"jarvis": object()})
    assert fields["system_prompt"] == {"type": "preset", "preset": "claude_code", "append": "You are Jarvis."}
    assert fields["setting_sources"] == ["user", "project", "local"]
    assert fields["tools"] is None  # Claude Code's default tool set
    assert "strict_mcp_config" not in fields
    assert "jarvis" in fields["mcp_servers"]  # Jarvis's hosted tools are still served
    assert fields["permission_mode"] == "default"
    assert "AskUserQuestion" in fields["disallowed_tools"]


def test_claude_full_mode_without_a_jarvis_prompt_uses_the_plain_preset():
    fields = claude_code.option_fields(_request(system=""), lean=False, mcp_servers={})
    assert fields["system_prompt"] == {"type": "preset", "preset": "claude_code"}


def test_claude_lean_mode_is_the_small_fixed_setup():
    fields = claude_code.option_fields(_request(state={"session_id": "s1"}), lean=True, mcp_servers={"jarvis": 1})
    assert fields["system_prompt"] == "You are Jarvis."
    assert fields["setting_sources"] == []
    assert fields["strict_mcp_config"] is True
    assert fields["tools"] == [*claude_code._TOOLS, "mcp__jarvis__memory", "mcp__jarvis__ask_user"]
    assert fields["resume"] == "s1"
    assert "disallowed_tools" not in fields


def test_claude_options_are_accepted_by_the_sdk_in_both_modes():
    sdk = pytest.importorskip("claude_agent_sdk")
    for lean in (True, False):
        options = sdk.ClaudeAgentOptions(**claude_code.option_fields(_request(), lean, {}))
        assert options.model == "opus"


def test_claude_risk_defaults_to_exec_for_unknown_tools():
    assert claude_code._RISK.get("mcp__someones_server__do_it", "exec") == "exec"
    assert claude_code._RISK.get("Bash", "exec") == "exec"
    for name in ("Read", "Glob", "Grep", "WebSearch", "Skill", "TodoWrite"):
        assert claude_code._RISK[name] == "safe"
    assert claude_code._RISK["Edit"] == "edit"


async def test_claude_permission_callback_asks_jarvis_with_the_risk(monkeypatch):
    """The callback built in stream() goes to request.approve in both modes."""
    sdk = pytest.importorskip("claude_agent_sdk")
    seen: dict = {}

    class Client:
        def __init__(self, options):
            seen["options"] = options

        async def connect(self):
            seen["allowed"] = await seen["options"].can_use_tool("mcp__plugin_x__run", {"a": 1}, _Context())
            raise sdk.CLIConnectionError("stop here")

        async def interrupt(self):
            pass

        async def disconnect(self):
            pass

    class _Context:
        tool_use_id = "t1"

    asked = []

    async def approve(call):
        asked.append(call)
        return False

    monkeypatch.setattr(sdk, "ClaudeSDKClient", Client)
    for lean in (False, True):
        provider = claude_code.ClaudeCodeProvider(claude_code_spec(), {"lean": lean})
        with pytest.raises(Exception):
            async for _ in provider.stream(_request(approve=approve, extra_tools=[])):
                pass
        assert isinstance(seen["allowed"], sdk.PermissionResultDeny)
        assert seen["options"].setting_sources == ([] if lean else ["user", "project", "local"])
    assert [call.risk for call in asked] == ["connector", "connector"]


def claude_code_spec():
    from jarvis.llm.catalog import BY_ID
    return BY_ID["claude"]


def test_codex_full_mode_keeps_plugins_and_lean_turns_them_off():
    assert codex.app_server_args(lean=False) == ["app-server"]
    lean = codex.app_server_args(lean=True)
    assert lean[0] == "app-server"
    for feature in ("plugins", "apps", "computer_use"):
        assert lean[lean.index(feature) - 1] == "--disable"


async def test_codex_turn_uses_the_lean_setting(monkeypatch):
    started = []

    class Server:
        def __init__(self, executable, cwd, arguments):
            started.append(arguments)

        async def start(self):
            raise RuntimeError("stop here")

        async def close(self):
            pass

    monkeypatch.setattr(codex, "_AppServer", Server)
    monkeypatch.setattr(codex, "find_codex", lambda: "codex")
    from jarvis.llm.catalog import BY_ID
    for setting, expected in ((None, ["app-server"]), ("true", codex.app_server_args(True))):
        provider = codex.CodexProvider(BY_ID["chatgpt"], {"lean": setting} if setting else {})
        with pytest.raises(RuntimeError):
            async for _ in provider.stream(_request()):
                pass
        assert started[-1] == expected


@pytest.mark.parametrize("value, expected", [(True, True), ("true", True), ("Yes", True), ("1", True),
                                             (False, False), ("false", False), ("no", False), (None, False)])
def test_flag_reads_hand_written_settings(value, expected):
    assert flag(value) is expected


def test_lean_is_settable_from_the_command_line(services, monkeypatch):
    from click.testing import CliRunner

    from jarvis import cli

    monkeypatch.setattr(cli, "_services", lambda: services)
    result = CliRunner().invoke(cli.main, ["config", "set", "claude", "lean", "true"])
    assert result.exit_code == 0, result.output
    assert services.settings.provider("claude")["lean"] is True
    result = CliRunner().invoke(cli.main, ["config", "set", "opencode2", "acp", "opencode acp --port 0"])
    assert result.exit_code == 0, result.output
    assert services.settings.provider("opencode2")["acp"] == ["opencode", "acp", "--port", "0"]
