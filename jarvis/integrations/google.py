"""Google Workspace through a command-line tool: `gws`, or Google's own `gwscli`. Jarvis keeps no Google tokens."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from dataclasses import dataclass

GWS_REPO = "https://github.com/googleworkspace/cli"
GWS_LOGIN = ["auth", "login"]
GWSCLI_LOGIN = ["auth", "login", "calendar"]  # the gwscli sign-in, with access to Google Calendar only
GWSCLI_GUIDE = "https://developers.google.com/workspace/guides/workspace-cli"
GWSCLI_PERSONAL = ("https://console.cloud.google.com/auth/overview/personal"
                   "?apis=ws,wsmcp,tasksmcp&clientType=desktop&isAgent=true")
GOOGLE_GUIDE = "https://github.com/rezaulhreza/jarvis/blob/main/docs/google.md"

# The start of an OAuth scope name, and the service it gives access to.
_SERVICES = {"gmail": "Gmail", "calendar": "Calendar", "drive": "Drive", "documents": "Docs", "spreadsheets": "Sheets",
             "presentations": "Slides", "tasks": "Tasks", "contacts": "Contacts", "directory": "Contacts",
             "chat": "Chat", "forms": "Forms", "classroom": "Classroom", "keep": "Keep", "meetings": "Meet",
             "script": "Apps Script", "admin": "Admin"}


@dataclass(slots=True)
class GoogleState:
    state: str  # missing | not_signed_in | expired | no_calendar | unknown | ready
    message: str
    tool: str = ""  # "gws", "gwscli", or "" when neither is installed
    services: tuple[str, ...] = ()  # empty when the tool does not say
    output: str = ""  # what gwscli printed. What gws prints holds account details, so it is not kept.
    has_client: bool = False  # gws has a Google sign-in client, so `gws auth login` can run
    has_calendar: bool | None = None  # None when the tool does not say


def services_in(scopes: list[str]) -> tuple[str, ...]:
    """The Workspace services these OAuth scopes reach, in a fixed order."""
    found = set()
    for scope in scopes:
        if scope.rstrip("/") == "https://mail.google.com":
            found.add("Gmail")
        elif "/auth/" in scope:
            found.add(_SERVICES.get(scope.split("/auth/", 1)[1].split(".")[0]))
    return tuple(label for label in dict.fromkeys(_SERVICES.values()) if label in found)


def google_state(timeout: float = 60) -> GoogleState:
    """Where Google Workspace stands. `gws` is used when it is installed, else `gwscli`. Changes nothing."""
    for tool, read in (("gws", _gws_state), ("gwscli", _gwscli_state)):
        executable = shutil.which(tool)
        if executable is None:
            continue
        try:
            result = subprocess.run([executable, "auth", "status"], capture_output=True, text=True, encoding="utf-8",
                                    errors="replace", stdin=subprocess.DEVNULL, timeout=timeout)
        except (OSError, subprocess.TimeoutExpired) as exc:
            return GoogleState("unknown", f"{tool} did not answer ({exc}).", tool)
        return read(result)
    return GoogleState("missing", "gws, the Google Workspace command-line tool, is not installed.")


def _gws_state(result: subprocess.CompletedProcess) -> GoogleState:
    # `gws auth status` prints JSON and exits 0 when signed out too, so the exit code says nothing.
    try:
        data = json.loads(result.stdout[result.stdout.index("{"):])
    except ValueError:
        data = None
    if result.returncode != 0 or not isinstance(data, dict):
        return GoogleState("unknown", "Jarvis could not read the answer of `gws auth status`.", "gws")
    has_client = bool(data.get("client_config_exists"))
    if not (data.get("has_refresh_token") or data.get("token_env_var")):
        return GoogleState("not_signed_in", "gws is installed, but it is not signed in to Google.", "gws",
                           has_client=has_client)
    if data.get("token_valid") is False and data.get("token_error"):  # gws asked Google, and Google said no
        return GoogleState("expired", f"gws has a sign-in, but Google refused it: {data['token_error']} Sign in again.",
                           "gws", has_client=has_client)
    scopes = [item for item in data.get("scopes") or [] if isinstance(item, str)]
    services = services_in(scopes)
    return GoogleState("ready", "gws is signed in to Google.", "gws", services, has_client=has_client,
                       has_calendar="Calendar" in services if scopes else None)


def _gwscli_state(result: subprocess.CompletedProcess) -> GoogleState:
    # The format of `gwscli auth status` is not documented. It shows the scopes the user granted.
    output = (result.stdout + "\n" + result.stderr).strip()
    if result.returncode != 0:
        return GoogleState("not_signed_in", "gwscli is installed, but it is not signed in to Google.", "gwscli",
                           output=output)
    return GoogleState("ready", "gwscli is signed in to Google.", "gwscli",
                       services_in(re.findall(r"https://[^\s\"',]+", output)), output,
                       has_calendar="calendar" in output.lower())


def calendar_state(timeout: float = 60) -> GoogleState:
    """The same, for `jarvis calendar`: a sign-in that cannot reach the calendar is not ready."""
    found = google_state(timeout)
    if found.state != "ready" or found.has_calendar is None:
        return found
    if found.has_calendar:
        found.message = f"{found.tool} is signed in with access to the calendar."
    else:
        found.state = "no_calendar"
        found.message = f"{found.tool} is signed in, but without access to the calendar."
    return found
