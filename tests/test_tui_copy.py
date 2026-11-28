import subprocess

import pytest

from jarvis.tui import copying
from jarvis.tui.copying import CopyError, Entry, conversation, last_code_block, listing, select


def message(role, *content, **meta):
    return {"role": role, "content": list(content), "meta": meta}


def text(value):
    return {"type": "text", "text": value}


CHAT = [Entry("user", "How do I list files?"), Entry("assistant", "Run this:\n\n```sh\nls -a\n```"),
        Entry("user", "And sizes?"), Entry("assistant", "Use `ls -l`.")]


def test_conversation_keeps_only_what_was_said():
    stored = [
        message("user", text("hi"), {"type": "image", "name": "shot.png"}),
        message("assistant", {"type": "thinking", "text": "hmm"}, text("First."),
                {"type": "tool_use", "id": "t", "name": "bash", "input": {}},
                {"type": "tool_result", "tool_use_id": "t", "output": "secret output"}, text("Second.")),
        message("user", text("Keep working until the goal is met."), origin="goal"),
        message("assistant", text("Third.")),
        message("user", {"type": "document", "name": "a.pdf"}),
        message("assistant", {"type": "tool_use", "id": "u", "name": "bash", "input": {}}),
    ]
    assert conversation(stored) == [Entry("user", "hi\n\n[shot.png]"),
                                    Entry("assistant", "First.\n\nSecond.\n\nThird."),
                                    Entry("user", "[a.pdf]")]


def test_plain_copy_takes_the_last_reply():
    assert select(CHAT, "").text == "Use `ls -l`."
    assert select([*CHAT, Entry("user", "thanks")], "").text == "Use `ls -l`."


def test_all_is_the_conversation_as_markdown():
    assert select(CHAT[:2], "all").text == ("## You\n\nHow do I list files?\n\n"
                                            "## Jarvis\n\nRun this:\n\n```sh\nls -a\n```\n")


def test_a_number_takes_that_message():
    assert select(CHAT, "3").text == "And sizes?"
    assert select(CHAT, " 1 ").label == "message 1"


def test_code_takes_the_last_block_without_its_fences():
    assert select(CHAT, "code").text == "ls -a"
    assert select(CHAT, "CODE").text == "ls -a"


def test_code_block_parsing():
    assert last_code_block("```\na\n```\ntext\n```py\nb = 1\n\nc = 2\n```") == "b = 1\n\nc = 2"
    assert last_code_block("1. Step:\n\n   ```sh\n   make\n     now\n   ```") == "make\n  now"  # inside a list
    assert last_code_block("````md\n```\ninner\n```\n````") == "```\ninner\n```"  # a longer fence holds a shorter one
    assert last_code_block("~~~\ntilde\n~~~") == "tilde"
    assert last_code_block("```\nstill streaming") == "still streaming"
    assert last_code_block("no code, only `inline`") is None


@pytest.mark.parametrize("entries, argument, words", [
    ([], "", "no reply"), ([], "all", "nothing to copy"), (CHAT, "0", "1 to 4"), (CHAT, "5", "1 to 4"),
    ([Entry("user", "hi")], "code", "no code block"), (CHAT, "banana", "/copy code"),
])
def test_a_request_that_cannot_be_met_says_why(entries, argument, words):
    with pytest.raises(CopyError, match=words):
        select(entries, argument)


def test_the_list_numbers_each_message_with_a_short_preview():
    assert listing(CHAT) == [(1, "You", "How do I list files?"), (2, "Jarvis", "Run this: ```sh ls -a ```"),
                             (3, "You", "And sizes?"), (4, "Jarvis", "Use `ls -l`.")]
    assert len(listing([Entry("user", "word " * 100)])[0][2]) <= 60


@pytest.mark.parametrize("platform, environ, found, expected", [
    ("darwin", {}, {"pbcopy"}, ["pbcopy"]),
    ("win32", {}, {"clip"}, ["clip"]),
    ("linux", {"WAYLAND_DISPLAY": "w"}, {"wl-copy", "xclip"}, ["wl-copy"]),
    ("linux", {"DISPLAY": ":0"}, {"wl-copy", "xclip"}, ["xclip", "-selection", "clipboard"]),
    ("linux", {}, {"wl-copy", "xclip"}, None),  # no display, for example over SSH
    ("darwin", {}, set(), None),
])
def test_the_system_clipboard_program_fits_the_platform(platform, environ, found, expected):
    assert copying.clipboard_command(platform, environ, lambda name: name if name in found else None) == expected


def test_system_copy_reports_whether_the_program_worked(monkeypatch):
    seen = []

    def run(command, **kwargs):
        seen.append((command, kwargs["input"]))
        return subprocess.CompletedProcess(command, 0 if command == ["pbcopy"] else 1)

    monkeypatch.setattr(copying.subprocess, "run", run)
    assert copying.system_copy("héllo", ["pbcopy"]) is True
    assert copying.system_copy("x", ["xclip"]) is False
    assert seen[0] == (["pbcopy"], "héllo".encode())
    copying.system_copy("hé", ["clip"])
    assert seen[-1][1] == "hé".encode("utf-16")  # clip.exe reads UTF-16, not UTF-8


def test_system_copy_survives_a_missing_or_stuck_program(monkeypatch):
    def run(command, **kwargs):
        raise subprocess.TimeoutExpired(command, 5)

    monkeypatch.setattr(copying.subprocess, "run", run)
    assert copying.system_copy("x", ["pbcopy"]) is False
