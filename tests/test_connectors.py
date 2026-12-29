import sys
import textwrap

import pytest

from jarvis.runtime.connectors import Connectors

pytest.importorskip("mcp")

SERVER = textwrap.dedent('''
    from mcp.server.mcpserver import MCPServer
    from mcp.types import ToolAnnotations

    server = MCPServer("demo")

    @server.tool(annotations=ToolAnnotations(readOnlyHint=True))
    def add(a: int, b: int) -> str:
        """Add two numbers."""
        return str(a + b)

    @server.tool()
    def wipe(path: str) -> str:
        """Pretend to delete something."""
        return "wiped " + path

    server.run()
''')


async def test_stdio_connector_lists_and_calls_tools(tmp_path):
    script = tmp_path / "server.py"
    script.write_text(SERVER)
    connectors = Connectors({"demo": {"command": sys.executable, "args": [str(script)]},
                             "broken": {"command": "definitely-not-a-real-command"},
                             "off": {"command": "x", "enabled": False}})
    try:
        await connectors.ensure_started()
        status = {row["name"]: row for row in connectors.status()}
        assert status["demo"]["ready"] and status["demo"]["tools"] == 2
        assert not status["broken"]["ready"]
        assert status["broken"]["error"].startswith("The command definitely-not-a-real-command was not found.")
        assert "off" not in status
        tools = {tool.name: tool for tool in connectors.tools()}
        assert tools["demo__add"].risk == "safe" and tools["demo__wipe"].risk == "connector"
        result = await tools["demo__add"].run({"a": 2, "b": 3}, None)
        assert result.output == "5" and not result.is_error
    finally:
        await connectors.close()


async def test_no_connectors_is_a_no_op():
    connectors = Connectors({})
    await connectors.ensure_started()
    assert connectors.tools() == [] and connectors.status() == []
    await connectors.close()


def test_start_errors_are_plain_sentences():
    from jarvis.runtime.connectors import start_error

    class ConnectError(Exception):  # stands in for the HTTP client's error of the same name
        pass

    assert "permission to run tool was refused" in start_error(PermissionError(13, "denied"), {"command": "tool"}).lower()
    assert start_error(TimeoutError(), {"command": "tool"}) == "The server did not answer in time."
    grouped = Exception("transport")
    grouped.exceptions = [ConnectError("[Errno 61] Connection refused")]  # the shape of an exception group
    assert start_error(grouped, {"url": "http://127.0.0.1:9/mcp"}).startswith("Jarvis could not reach http://127.0.0.1:9/mcp.")
    assert start_error(ValueError("bad config"), {"command": "tool"}) == "bad config"
