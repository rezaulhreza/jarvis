import json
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


def _fake_program(name, source, prefix, tmp_path, monkeypatch):
    folder = tmp_path / "bin"
    folder.mkdir()
    script = folder / f"fake_{name}.py"
    script.write_text(source)
    if os.name == "nt":
        (folder / f"{name}.cmd").write_text(f'@"{sys.executable}" "{script}" %*\n')
    else:
        program = folder / name
        program.write_text(f"#!{sys.executable}\n" + source)
        program.chmod(0o755)
    calls = tmp_path / "calls.txt"
    monkeypatch.setenv("PATH", str(folder))
    monkeypatch.setenv(f"{prefix}_CALLS", str(calls))

    class Fake:
        def __call__(self, answer):
            monkeypatch.setenv(f"{prefix}_STATUS", answer[0])
            monkeypatch.setenv(f"{prefix}_CODE", str(answer[1]))

        def calls(self):
            return calls.read_text().splitlines() if calls.exists() else []
    return Fake()


@pytest.fixture
def gwscli(tmp_path, monkeypatch):
    """Put a fake gwscli on PATH. Set its `auth status` answer with gwscli(answer); read its calls with .calls()."""
    return _fake_program("gwscli", FAKE_GWSCLI, "FAKE_GWSCLI", tmp_path, monkeypatch)


def status_json(**values):
    """What `gws auth status` prints (gws 0.22.5). It exits 0 when signed out too."""
    return (json.dumps({"auth_method": "oauth2", "client_config_exists": True, **values}, indent=2), 0)


SCOPE = "https://www.googleapis.com/auth/"
GWS_READY = status_json(has_refresh_token=True, token_valid=True, user="someone@example.com", scopes=[
    "openid", SCOPE + "gmail.modify", SCOPE + "calendar", SCOPE + "drive", SCOPE + "documents",
    SCOPE + "spreadsheets.readonly", SCOPE + "tasks", SCOPE + "contacts.readonly", SCOPE + "cloud-platform"])
GWS_DRIVE_ONLY = status_json(has_refresh_token=True, token_valid=True, scopes=[SCOPE + "drive"])
GWS_NO_SCOPES = status_json(has_refresh_token=True)  # offline: gws cannot ask Google
GWS_EXPIRED = status_json(has_refresh_token=True, token_valid=False, token_error="Token has been expired or revoked.")
GWS_SIGNED_OUT = status_json(auth_method="none")
GWS_NEW = status_json(auth_method="none", client_config_exists=False)

FAKE_GWS = FAKE_GWSCLI.replace("FAKE_GWSCLI", "FAKE_GWS")


@pytest.fixture
def gws(tmp_path, monkeypatch):
    """Put a fake gws on PATH. Set its `auth status` answer with gws(answer); read its calls with .calls()."""
    return _fake_program("gws", FAKE_GWS, "FAKE_GWS", tmp_path, monkeypatch)


def test_the_bundled_google_workspace_skill_is_listed(tmp_path):
    skills = Services(tmp_path).skills
    skill = skills.get("google-workspace")
    assert skill is not None and "gws" in skill.description
    assert skills.get("google-calendar") is None
    body = skill.body()
    for service in ("gmail", "calendar", "drive", "docs", "sheets", "tasks", "people"):
        assert f"gws {service} " in body, service
    assert "gwscli calendar create_event" in body  # the guidance for gwscli users stays


@pytest.mark.skipif(os.name == "nt", reason="on Windows only cmd.exe built-ins count as read-only")
def test_the_skill_examples_marked_read_only_run_without_a_question(tmp_path):
    body = Services(tmp_path).skills.get("google-workspace").body()
    block = body.split("## One example for each service")[1].split("```bash\n")[1].split("```")[0]
    commands = [line for line in block.splitlines() if line and not line.startswith("#")]
    assert len(commands) == 7
    for command in commands:
        assert is_read_only_command(command), command


@pytest.mark.parametrize("group", ["google", "calendar"])
def test_status_without_a_tool_says_what_to_do(group, tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", str(tmp_path))
    result = CliRunner().invoke(main, [group, "status"])
    assert result.exit_code == 1
    assert "not installed" in result.output and "jarvis google setup" in result.output


def test_setup_without_a_tool_shows_the_install_steps(tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", str(tmp_path))
    result = CliRunner().invoke(main, ["google", "setup"])
    assert result.exit_code == 0
    assert "brew install googleworkspace-cli" in result.output and "docs/google.md" in result.output


def test_gws_ready_lists_the_services(gws):
    gws(GWS_READY)
    result = CliRunner().invoke(main, ["google", "status"])
    assert result.exit_code == 0 and "gws is signed in" in result.output
    assert "Gmail, Calendar, Drive, Docs, Sheets, Tasks, Contacts" in result.output
    assert "someone@example.com" not in result.output  # what gws prints holds account details
    assert gws.calls() == ["auth status"]


def test_gws_signed_in_without_a_scope_list_is_ready(gws):
    gws(GWS_NO_SCOPES)
    result = CliRunner().invoke(main, ["google", "status"])
    assert result.exit_code == 0 and "gws is signed in" in result.output


def test_gws_signed_out_even_though_it_exits_zero(gws):
    gws(GWS_SIGNED_OUT)
    result = CliRunner().invoke(main, ["google", "status"])
    assert result.exit_code == 1 and "not signed in" in result.output


def test_gws_with_a_sign_in_that_google_refuses(gws):
    gws(GWS_EXPIRED)
    result = CliRunner().invoke(main, ["google", "status"])
    assert result.exit_code == 1 and "Token has been expired or revoked." in result.output


def test_gws_with_an_answer_jarvis_cannot_read(gws):
    gws(("something else", 0))
    result = CliRunner().invoke(main, ["google", "status"])
    assert result.exit_code == 1 and "could not read" in result.output


def test_gws_is_used_before_gwscli(gws, tmp_path):
    other = tmp_path / "bin" / ("gwscli.cmd" if os.name == "nt" else "gwscli")
    other.write_text("")
    other.chmod(0o755)
    gws(GWS_READY)
    assert "gws is signed in" in CliRunner().invoke(main, ["google", "status"]).output


def test_calendar_status_needs_the_calendar(gws):
    gws(GWS_DRIVE_ONLY)
    result = CliRunner().invoke(main, ["calendar", "status"])
    assert result.exit_code == 1 and "without access to the calendar" in result.output
    assert CliRunner().invoke(main, ["google", "status"]).exit_code == 0


def test_gws_setup_runs_nothing_without_a_yes(gws):
    gws(GWS_NEW)
    result = CliRunner().invoke(main, ["google", "setup"], input="\n\n")
    assert "gws auth setup" in result.output and "gws auth login" in result.output
    assert gws.calls() == ["auth status"]


def test_gws_setup_runs_both_steps_after_a_yes(gws):
    gws(GWS_NEW)
    CliRunner().invoke(main, ["google", "setup"], input="y\ny\n")
    assert gws.calls()[:3] == ["auth status", "auth setup", "auth login"]


@pytest.mark.parametrize("answer", [GWS_SIGNED_OUT, GWS_EXPIRED])
def test_gws_setup_with_a_client_only_offers_the_sign_in(gws, answer):
    gws(answer)
    CliRunner().invoke(main, ["google", "setup"], input="y\n")
    assert gws.calls()[:2] == ["auth status", "auth login"]


def test_gws_setup_when_ready_runs_nothing(gws):
    gws(GWS_READY)
    result = CliRunner().invoke(main, ["google", "setup"])
    assert result.exit_code == 0 and "ready" in result.output
    assert gws.calls() == ["auth status"]


def test_gwscli_signed_in_to_another_service_is_ready_for_google(gwscli):
    gwscli(NO_CALENDAR)
    result = CliRunner().invoke(main, ["google", "status"])
    assert result.exit_code == 0 and "gwscli is signed in" in result.output and "Drive" in result.output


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
                    "gwscli auth logout"):
        assert not is_read_only_command(command), command


@pytest.mark.skipif(os.name == "nt", reason="on Windows only cmd.exe built-ins count as read-only")
def test_gws_reads_run_without_a_question():
    for command in ("gws drive files list",
                    """gws drive files list --params '{"pageSize": 10}' --page-all --page-limit 3""",
                    """gws drive files get --params '{"fileId": "abc"}' --format=table""",
                    """gws gmail users messages list --params '{"userId": "me", "q": "is:unread"}'""",
                    """gws sheets spreadsheets values get --params '{"spreadsheetId": "a", "range": "A1:B2"}'""",
                    """gws calendar freebusy query --json '{"items": [{"id": "primary"}]}'""",
                    "gws calendar +agenda",
                    "gws calendar +agenda --week --format table",
                    "gws calendar +agenda --days 3 --calendar Work --timezone Europe/London",
                    "gws schema drive.files.delete",
                    "gws schema drive.files.list --resolve-refs",
                    "gws --help",
                    "gws --version",
                    "gws drive --help",
                    "gws drive files delete --help",
                    "gws gmail +send -h",
                    "gws auth login --help",
                    "gws auth status",
                    """gws drive files delete --params '{"fileId": "abc"}' --dry-run""",
                    """gws calendar events insert --params '{"calendarId": "primary"}' --json '{}' --dry-run""",
                    "gws calendar +insert --summary a --start b --end c --dry-run",
                    "gws gmail +send --to a@example.com --subject a --body b --dry-run",
                    """gws drive files list --params '{"q": "name contains \\"a*b?\\""}'""",
                    "gws drive files list | head -5"):
        assert is_read_only_command(command), command


@pytest.mark.parametrize("command", [
    # every method that is not list or get
    "gws calendar events insert", "gws calendar events update", "gws calendar events patch",
    "gws calendar events delete", "gws calendar events import", "gws calendar events move",
    "gws calendar events quickAdd", "gws calendar events watch", "gws gmail users messages send",
    "gws gmail users messages trash", "gws drive files copy", "gws drive files export",
    "gws drive files download", "gws drive files query",
    # helpers other than +agenda
    "gws calendar +insert --summary a", "gws gmail +send --to a@example.com", "gws gmail +triage",
    "gws gmail +watch", "gws workflow +standup-report", "gws drive +upload a.txt",
    # auth
    "gws auth login", "gws auth logout", "gws auth export", "gws auth export --unmasked", "gws auth setup",
    "gws auth setup --dry-run", "gws auth status extra",
    # local files
    "gws drive files list --output out.json", "gws drive files get -o out.bin", "gws drive files get -oout.bin",
    "gws drive files get --output=out.bin", "gws drive files list --upload a.txt",
    "gws drive files delete --upload a.txt --dry-run", "gws drive files delete -o x --help",
    # a get with alt=media saves a file, even without --output
    """gws drive files get --params '{"fileId": "a", "alt": "media"}'""",
    """gws drive files get --params='{"fileId": "a", "alt": "media"}'""",
    "gws drive files get --params not-json",
    # words that only look like a read
    "gws drive files delete --format list", "gws drive files delete --params get",
    "gws drive files delete --params '{}' list", "gws list", "gws drive list",
    "gws workflow x list", "gws generate-skills a list", "gws drive files list delete",
    # --help or --dry-run that gws would read as something else, or ignore
    "gws drive files delete --params --help", "gws drive files delete -- --dry-run",
    "gws drive files delete --api-version --dry-run", "gws drive files delete --api-version --help",
    "gws gmail +watch --dry-run", "gws workflow +file-announce --dry-run", "gws wf +email-to-task --dry-run",
    "gws generate-skills --dry-run", "gws events +subscribe --dry-run",
    # options Jarvis does not know, and words the shell can change
    "gws drive files list --sanitize projects/a/locations/b/templates/c", "gws drive files list --new-flag",
    "gws drive files list --format $FORMAT", "gws drive files list $EXTRA",
    # an unquoted brace or wildcard: the shell can expand it into more options
    "gws drive files list --format {json,--output=a}", "gws drive files list --page-limit {1,--upload=a}",
    "gws gmail +send --to {a,--api-version} --dry-run", "gws drive files list --format *",
    "gws drive files list --format ?", "gws drive files list --format [a]", "gws calendar +agenda --calendar *",
    "gws schema", "gws", "GWS_X=1 gws drive files list", "gws drive files list > out.json",
])
def test_gws_writes_files_and_unknown_forms_ask(command):
    assert not is_read_only_command(command)
