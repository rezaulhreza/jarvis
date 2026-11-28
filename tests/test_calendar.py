import os
import sys

import pytest
from click.testing import CliRunner

from jarvis.cli import main
from jarvis.runtime.agent import is_read_only_command
from jarvis.runtime.services import Services

# What a fake gwscli prints for `auth status`, and its exit code. The real format is not documented,
# so Jarvis only checks the exit code and whether the calendar appears in the granted scopes.
SIGNED_IN = ("Granted scopes:\n  https://www.googleapis.com/auth/calendar\n", 0)
NO_CALENDAR = ("Granted scopes:\n  https://www.googleapis.com/auth/drive.readonly\n", 0)
SIGNED_OUT = ("Not signed in. Run gwscli auth login.\n", 1)

FAKE_GWSCLI = """
import os, sys
with open(os.environ["FAKE_GWSCLI_CALLS"], "a") as calls:
    calls.write(" ".join(sys.argv[1:]) + "\\n")
if sys.argv[1:3] == ["auth", "status"]:
    print(os.environ["FAKE_GWSCLI_STATUS"])
    sys.exit(int(os.environ["FAKE_GWSCLI_CODE"]))
"""


@pytest.fixture
def gwscli(tmp_path, monkeypatch):
    """Put a fake gwscli on PATH. Set its `auth status` answer with gwscli(answer); read its calls with .calls()."""
    folder = tmp_path / "bin"
    folder.mkdir()
    script = folder / "fake_gwscli.py"
    script.write_text(FAKE_GWSCLI)
    if os.name == "nt":
        (folder / "gwscli.cmd").write_text(f'@"{sys.executable}" "{script}" %*\n')
    else:
        program = folder / "gwscli"
        program.write_text(f"#!{sys.executable}\n" + FAKE_GWSCLI)
        program.chmod(0o755)
    calls = tmp_path / "calls.txt"
    monkeypatch.setenv("PATH", str(folder))
    monkeypatch.setenv("FAKE_GWSCLI_CALLS", str(calls))

    class FakeGwscli:
        def __call__(self, answer):
            monkeypatch.setenv("FAKE_GWSCLI_STATUS", answer[0])
            monkeypatch.setenv("FAKE_GWSCLI_CODE", str(answer[1]))

        def calls(self):
            return calls.read_text().splitlines() if calls.exists() else []
    return FakeGwscli()


def test_the_bundled_calendar_skill_is_listed(tmp_path):
    skill = Services(tmp_path).skills.get("google-calendar")
    assert skill is not None
    assert "gwscli" in skill.description


def test_status_without_gwscli_says_what_to_do(tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", str(tmp_path))
    result = CliRunner().invoke(main, ["calendar", "status"])
    assert result.exit_code == 1
    assert "not installed" in result.output and "jarvis calendar setup" in result.output


def test_setup_without_gwscli_shows_the_install_steps(tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", str(tmp_path))
    result = CliRunner().invoke(main, ["calendar", "setup"])
    assert result.exit_code == 0 and "dl.google.com/workspace-cli/install.sh" in result.output


def test_status_signed_out(gwscli):
    gwscli(SIGNED_OUT)
    result = CliRunner().invoke(main, ["calendar", "status"])
    assert result.exit_code == 1 and "not signed in" in result.output
    assert "Run gwscli auth login" in result.output  # gwscli's own words are shown too
    assert gwscli.calls() == ["auth status"]


def test_status_signed_in(gwscli):
    gwscli(SIGNED_IN)
    result = CliRunner().invoke(main, ["calendar", "status"])
    assert result.exit_code == 0 and "with access to the calendar" in result.output


def test_status_signed_in_without_calendar_access(gwscli):
    gwscli(NO_CALENDAR)
    result = CliRunner().invoke(main, ["calendar", "status"])
    assert result.exit_code == 1 and "without access to the calendar" in result.output


def test_setup_runs_nothing_without_a_yes(gwscli):
    gwscli(SIGNED_OUT)
    result = CliRunner().invoke(main, ["calendar", "setup"], input="n\nn\n")
    assert "Create Client" in result.output and "gwscli auth login calendar" in result.output
    assert gwscli.calls() == ["auth status"]


def test_setup_registers_the_client_and_signs_in_after_a_yes(gwscli):
    gwscli(SIGNED_OUT)
    CliRunner().invoke(main, ["calendar", "setup"], input="y\ny\n")
    assert gwscli.calls()[:3] == ["auth status", "auth setup", "auth login calendar"]


def test_setup_without_calendar_access_only_signs_in(gwscli):
    gwscli(NO_CALENDAR)
    CliRunner().invoke(main, ["calendar", "setup"], input="y\n")
    assert gwscli.calls()[:2] == ["auth status", "auth login calendar"]


@pytest.mark.skipif(os.name == "nt", reason="on Windows only cmd.exe built-ins count as read-only")
def test_gwscli_calendar_reads_run_without_a_question():
    for command in ("gwscli calendar list_calendars",
                    "gwscli calendar list_events --timeMin=2026-03-02T00:00:00+00:00",
                    "gwscli calendar get_event --eventId=abc",
                    "gwscli calendar search_events",
                    "gwscli calendar suggest_time",
                    "gwscli calendar --help",
                    "gwscli calendar create_event --help",
                    "gwscli calendar delete_event --schema"):
        assert is_read_only_command(command), command


def test_gwscli_writes_and_other_services_ask():
    for command in ("gwscli calendar create_event --summary=a",
                    "gwscli calendar update_event --eventId=abc",
                    "gwscli calendar respond_to_event --eventId=abc",
                    "gwscli calendar delete_event --eventId=abc",
                    "gwscli calendar delete_event --eventId=abc --help",
                    "echo ALLOW_ONCE | gwscli calendar delete_event --eventId=abc",
                    "gwscli calendar list_events --destinationPath=out.json",
                    "gwscli calendar",
                    "gwscli gmail search_threads",
                    "gwscli auth logout",
                    "gws calendar +agenda"):
        assert not is_read_only_command(command), command
