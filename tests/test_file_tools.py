"""The file tools, the job tool and the working practice in the system prompt."""

from __future__ import annotations

import asyncio
import base64
import os
import sys
import time

import pytest

from jarvis.runtime import file_tools, search_tools
from jarvis.runtime.prompts import git_practice, project_commands
from jarvis.runtime.tools import ToolContext, WebConfig, core_tools, validate

from .conftest import call, run, say

TOOLS = {tool.name: tool for tool in core_tools(WebConfig())}
HAS_RIPGREP = search_tools.ripgrep() is not None


def chat(folder) -> ToolContext:
    """A context with read tracking on, as the agent gives it for one chat."""
    return ToolContext(cwd=str(folder), reads={})


async def use(name: str, tool_context: ToolContext, **arguments):
    tool = TOOLS[name]
    assert validate(tool, arguments) is None
    return await tool.run(arguments, tool_context)


def later(path) -> None:
    """Move a file's modification time forward, as a later change on disk would."""
    stamp = time.time() + 5
    os.utime(path, (stamp, stamp))


# --- reading -------------------------------------------------------------------

async def test_read_numbers_lines_and_says_how_to_read_the_rest(tmp_path):
    (tmp_path / "a.txt").write_text("".join(f"line {n}\n" for n in range(1, 11)))
    context = chat(tmp_path)
    result = await use("read_file", context, path="a.txt", offset=3, limit=4)
    assert result.output.splitlines()[:4] == ["     3\tline 3", "     4\tline 4", "     5\tline 5", "     6\tline 6"]
    assert "[Lines 3-6 of 10. Read on with offset=7.]" in result.output
    assert "Read on" not in (await use("read_file", context, path="a.txt")).output


async def test_read_stops_at_whole_lines_when_the_answer_gets_too_long(tmp_path, monkeypatch):
    monkeypatch.setattr(file_tools, "READ_BUDGET", 100)
    (tmp_path / "a.txt").write_text("x" * 30 + "\n" + "y" * 30 + "\n" + "z" * 30 + "\n" + "w" * 30 + "\n")
    result = await use("read_file", chat(tmp_path), path="a.txt")
    assert "zzz" not in result.output and "[Lines 1-2 of 4. Read on with offset=3.]" in result.output


async def test_a_very_long_line_is_cut(tmp_path, monkeypatch):
    monkeypatch.setattr(file_tools, "MAX_LINE", 10)
    (tmp_path / "min.js").write_text("a" * 25)
    result = await use("read_file", chat(tmp_path), path="min.js")
    assert "aaaaaaaaaa [... 15 more characters on this line]" in result.output


async def test_read_explains_missing_files_folders_empty_and_binary_files(tmp_path):
    (tmp_path / "settings.yaml").write_text("a: 1\n")
    (tmp_path / "empty.txt").write_text("")
    (tmp_path / "blob.bin").write_bytes(b"\x00\x01\x02" * 10)
    (tmp_path / "sub").mkdir()
    context = chat(tmp_path)
    missing = await use("read_file", context, path="setings.yaml")
    assert missing.is_error and missing.output == "There is no file at setings.yaml. Similar names in that folder: settings.yaml."
    no_folder = await use("read_file", context, path="nope/a.txt")
    assert no_folder.is_error and "The folder" in no_folder.output and "does not exist" in no_folder.output
    folder = await use("read_file", context, path="sub")
    assert folder.is_error and "is a folder" in folder.output and "list_dir" in folder.output
    empty = await use("read_file", context, path="empty.txt")
    assert not empty.is_error and empty.output == "empty.txt is empty."
    binary = await use("read_file", context, path="blob.bin")
    assert binary.is_error and "binary file (30 bytes)" in binary.output
    past = await use("read_file", context, path="settings.yaml", offset=9)
    assert past.is_error and "has 1 lines, so offset 9 is past the end" in past.output


async def test_a_file_in_another_encoding_is_read_and_named(tmp_path):
    (tmp_path / "old.txt").write_bytes("café\n".encode("cp1252"))
    result = await use("read_file", chat(tmp_path), path="old.txt")
    assert "café" in result.output and "The file is cp1252" in result.output


async def test_an_image_comes_back_as_a_picture(tmp_path):
    png = base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg==")
    (tmp_path / "dot.png").write_bytes(png)
    result = await use("read_file", chat(tmp_path), path="dot.png")
    assert not result.is_error and result.images == [{"media_type": "image/png", "data": base64.b64encode(png).decode()}]


# --- read before change --------------------------------------------------------

async def test_edit_and_overwrite_need_a_read_first_but_a_new_file_does_not(tmp_path):
    (tmp_path / "a.txt").write_text("one\n")
    context = chat(tmp_path)
    edit = await use("edit_file", context, path="a.txt", old_string="one", new_string="two")
    assert edit.is_error and edit.output == "a.txt has not been read in this chat. Read it with read_file first, then edit it."
    write = await use("write_file", context, path="a.txt", content="two\n")
    assert write.is_error and "Read it with read_file first, then overwrite it" in write.output
    assert (tmp_path / "a.txt").read_text() == "one\n"
    assert not (await use("write_file", context, path="new.txt", content="fresh\n")).is_error
    # A file Jarvis wrote counts as read: it can be edited straight away.
    assert not (await use("edit_file", context, path="new.txt", old_string="fresh", new_string="edited")).is_error
    await use("read_file", context, path="a.txt")
    assert not (await use("edit_file", context, path="a.txt", old_string="one", new_string="two")).is_error


async def test_a_file_changed_on_disk_after_the_read_must_be_read_again(tmp_path):
    target = tmp_path / "a.txt"
    target.write_text("one\n")
    context = chat(tmp_path)
    await use("read_file", context, path="a.txt")
    target.write_text("one, changed by the user\n")
    later(target)
    result = await use("edit_file", context, path="a.txt", old_string="one", new_string="two")
    assert result.is_error and "has changed on disk since you read it" in result.output and "Read it again" in result.output
    await use("read_file", context, path="a.txt")
    assert not (await use("edit_file", context, path="a.txt", old_string="one", new_string="two")).is_error


async def test_a_touched_file_with_the_same_content_needs_no_new_read(tmp_path):
    target = tmp_path / "a.txt"
    target.write_text("one\n")
    context = chat(tmp_path)
    await use("read_file", context, path="a.txt")
    later(target)
    assert not (await use("edit_file", context, path="a.txt", old_string="one", new_string="two")).is_error


async def test_without_read_tracking_the_rule_is_off(tmp_path):
    (tmp_path / "a.txt").write_text("one\n")
    result = await use("edit_file", ToolContext(cwd=str(tmp_path)), path="a.txt", old_string="one", new_string="two")
    assert not result.is_error


async def test_reads_count_across_turns_of_one_chat_but_not_in_another_chat(harness, services, tmp_path):
    target = tmp_path / "work" / "a.txt"
    target.write_text("one\n")
    agent, _, session = harness([call("t1", "read_file", {"path": "a.txt"}), say("Read."),
                                 call("t2", "edit_file", {"path": "a.txt", "old_string": "one", "new_string": "two"}),
                                 say("Edited.")])
    await run(agent, session, "read it")
    events = await run(agent, session, "now change it")
    assert not next(e for e in events if e["type"] == "tool.result")["is_error"] and target.read_text() == "two\n"
    # A second chat in the same folder has read nothing.
    other = services.store.create_session(cwd=str(tmp_path / "work"))
    services.registry._cache["fake"][1].steps = [
        call("t3", "edit_file", {"path": "a.txt", "old_string": "two", "new_string": "three"}), say("Refused.")]
    events = await run(agent, other, "change it")
    result = next(e for e in events if e["type"] == "tool.result")
    assert result["is_error"] and "has not been read in this chat" in result["output"] and target.read_text() == "two\n"


async def test_undo_still_works_after_an_edit(harness, tmp_path):
    target = tmp_path / "work" / "a.txt"
    target.write_bytes(b"one\r\ntwo\r\n")
    agent, _, session = harness([call("t1", "read_file", {"path": "a.txt"}),
                                 call("t2", "edit_file", {"path": "a.txt", "old_string": "two", "new_string": "2"}),
                                 say("Edited.")])
    await run(agent, session, "edit")
    assert target.read_bytes() == b"one\r\n2\r\n"
    agent.undo(session["id"])
    assert target.read_bytes() == b"one\r\ntwo\r\n"


# --- editing -------------------------------------------------------------------

async def read_then(tmp_path, name: str, content: str | bytes) -> ToolContext:
    path = tmp_path / name
    path.write_bytes(content.encode() if isinstance(content, str) else content)
    context = chat(tmp_path)
    await use("read_file", context, path=name)
    return context


async def test_several_matches_are_counted_with_their_lines(tmp_path):
    context = await read_then(tmp_path, "a.py", "x = 1\ny = 2\nx = 1\n\nx = 1\n")
    result = await use("edit_file", context, path="a.py", old_string="x = 1", new_string="x = 3")
    assert result.is_error and "matches 3 places in a.py (lines 1, 3, 5)" in result.output and "replace_all" in result.output
    result = await use("edit_file", context, path="a.py", old_string="x = 1", new_string="x = 3", replace_all=True)
    assert not result.is_error and "3 replacements" in result.output and result.meta["replacements"] == 3
    assert (tmp_path / "a.py").read_text() == "x = 3\ny = 2\nx = 3\n\nx = 3\n"


async def test_a_match_with_other_indentation_is_shown_so_the_model_can_copy_it(tmp_path):
    context = await read_then(tmp_path, "a.py", "def f():\n\tif x:  \n\t\treturn 1\n")
    result = await use("edit_file", context, path="a.py", old_string="    if x:\n        return 1", new_string="pass")
    assert result.is_error and result.output.startswith("old_string was not found in a.py.")
    assert "Lines 2-3 match when spaces at the start and end of each line are ignored" in result.output
    assert "The file indents with tabs." in result.output and "     2\t\tif x:  \n     3\t\t\treturn 1" in result.output


async def test_line_numbers_copied_from_read_file_are_named(tmp_path):
    context = await read_then(tmp_path, "a.py", "alpha\nbeta\n")
    result = await use("edit_file", context, path="a.py", old_string="     1\talpha\n     2\tbeta", new_string="gamma")
    assert result.is_error and "line numbers that read_file shows" in result.output


async def test_the_closest_line_is_shown_when_nothing_matches(tmp_path):
    context = await read_then(tmp_path, "a.py", "first line\nresult = compute(value, other)\nlast\n")
    result = await use("edit_file", context, path="a.py", old_string="result = compute(values, other)", new_string="x")
    assert result.is_error and "closest line to its first line is line 2" in result.output
    nothing = await use("edit_file", context, path="a.py", old_string="zzz qqq", new_string="x")
    assert nothing.is_error and "copy the text exactly" in nothing.output


async def test_an_edit_that_changes_nothing_is_refused(tmp_path):
    context = await read_then(tmp_path, "a.py", "same\n")
    result = await use("edit_file", context, path="a.py", old_string="same", new_string="same")
    assert result.is_error and "would change nothing" in result.output


async def test_line_endings_and_the_final_newline_are_kept(tmp_path):
    context = await read_then(tmp_path, "w.txt", b"one\r\ntwo\r\nthree\r\n")
    result = await use("edit_file", context, path="w.txt", old_string="two\nthree\n", new_string="2\n3")
    assert not result.is_error and (tmp_path / "w.txt").read_bytes() == b"one\r\n2\r\n3\r\n"
    context = await read_then(tmp_path, "u.txt", b"one\ntwo")
    await use("edit_file", context, path="u.txt", old_string="two", new_string="2\n3")
    assert (tmp_path / "u.txt").read_bytes() == b"one\n2\n3"  # no final newline before, none after
    written = await use("write_file", context, path="w.txt", content="new\ntext\n")
    assert written.is_error  # this chat has not read w.txt
    context = await read_then(tmp_path, "w.txt", b"one\r\ntwo\r\n")
    await use("write_file", context, path="w.txt", content="new\ntext\n")
    assert (tmp_path / "w.txt").read_bytes() == b"new\r\ntext\r\n"


async def test_a_byte_order_mark_and_an_old_encoding_are_kept(tmp_path):
    context = await read_then(tmp_path, "bom.txt", "\ufeffhello\n".encode())
    await use("edit_file", context, path="bom.txt", old_string="hello", new_string="héllo")
    assert (tmp_path / "bom.txt").read_bytes() == "\ufeffhéllo\n".encode()
    context = await read_then(tmp_path, "old.txt", "café\n".encode("cp1252"))
    await use("edit_file", context, path="old.txt", old_string="café", new_string="thé")
    assert (tmp_path / "old.txt").read_bytes() == "thé\n".encode("cp1252")
    refused = await use("edit_file", context, path="old.txt", old_string="thé", new_string="日本")
    assert refused.is_error and "cp1252" in refused.output and (tmp_path / "old.txt").read_bytes() == "thé\n".encode("cp1252")


async def test_a_good_edit_returns_the_lines_around_it_and_a_diff(tmp_path):
    context = await read_then(tmp_path, "a.py", "".join(f"line {n}\n" for n in range(1, 21)))
    result = await use("edit_file", context, path="a.py", old_string="line 10\n", new_string="ten\nTEN\n")
    assert result.output.startswith("Edited a.py: 1 replacement. The file now reads:")
    shown = result.output.splitlines()[1:]
    assert shown[0] == "     7\tline 7" and "    10\tten" in shown and "    11\tTEN" in shown and shown[-1] == "    14\tline 13"
    assert "-line 10" in result.meta["diff"] and "+ten" in result.meta["diff"]


async def test_edit_with_an_empty_old_string_creates_a_missing_file(tmp_path):
    context = chat(tmp_path)
    result = await use("edit_file", context, path="made.txt", old_string="", new_string="hello\n")
    assert not result.is_error and (tmp_path / "made.txt").read_text() == "hello\n"
    missing = await use("edit_file", context, path="other.txt", old_string="x", new_string="y")
    assert missing.is_error and missing.output.startswith("There is no file at other.txt.")


# --- finding files -------------------------------------------------------------

async def test_glob_lists_newest_first_and_matches_names_at_any_depth(tmp_path):
    for index, name in enumerate(["old.py", "src/mid.py", "src/deep/new.py", "src/app.ts", "node_modules/x.py"]):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("x")
        os.utime(path, (1_000_000 + index, 1_000_000 + index))
    context = chat(tmp_path)
    assert (await use("glob", context, pattern="*.py")).output.splitlines() == ["src/deep/new.py", "src/mid.py", "old.py"]
    assert (await use("glob", context, pattern="src/**/*.py")).output.splitlines() == ["src/deep/new.py", "src/mid.py"]
    assert (await use("glob", context, pattern="*.{ts,py}", path="src")).output.splitlines() == [
        "src/app.ts", "src/deep/new.py", "src/mid.py"]
    assert "No files match" in (await use("glob", context, pattern="*.rs")).output


async def test_glob_says_when_it_stopped_at_the_limit(tmp_path, monkeypatch):
    monkeypatch.setattr(search_tools, "DEFAULT_RESULTS", 2)
    for name in ("a.md", "b.md", "c.md"):
        (tmp_path / name).write_text("x")
    result = await use("glob", chat(tmp_path), pattern="*.md")
    assert "[Showing the 2 newest of 3 matches." in result.output


def tree(root) -> None:
    files = {
        "src/app.py": "import os\nNEEDLE = 1\n\n\n\nvalue = needle\nend\n",
        "src/util.py": "a\nb\nNeedle in util\nc\n",
        "src/web/page.ts": "const needle = 2;\n",
        ".hidden/config.py": "needle hidden\n",
        "ignored/skip.py": "needle ignored\n",
        "notes.log": "needle log\n",
        "node_modules/lib/x.py": "needle in deps\n",
        ".gitignore": "ignored/\n*.log\n",
    }
    for name, text in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    (root / "blob.bin").write_bytes(b"needle\x00\x01")


BACKENDS = [pytest.param("ripgrep", marks=pytest.mark.skipif(not HAS_RIPGREP, reason="ripgrep is not installed")), "python"]


async def search(backend: str, monkeypatch, tool_context: ToolContext, **arguments) -> str:
    if backend == "python":
        monkeypatch.setattr(search_tools, "ripgrep", lambda: None)
    else:
        monkeypatch.setattr(search_tools, "ripgrep", lambda: search_tools.find_program("rg"))
    result = await use("grep", tool_context, **arguments)
    return result.output


CASES = [
    {"pattern": "needle"},
    {"pattern": "needle", "ignore_case": True},
    {"pattern": "needle", "ignore_case": True, "output": "files"},
    {"pattern": "needle", "ignore_case": True, "output": "count"},
    {"pattern": "needle", "ignore_case": True, "context": 1},
    {"pattern": "needle", "glob": "*.py", "ignore_case": True},
    {"pattern": "needle", "path": "src/app.py", "ignore_case": True},
    {"pattern": "needle", "ignore_case": True, "limit": 2, "context": 2},
    {"pattern": "[a-z]+", "path": "src", "limit": 3},
    {"pattern": "nothing here"},
]


@pytest.mark.parametrize("backend", BACKENDS)
async def test_grep_finds_lines_and_skips_ignored_and_heavy_folders(backend, tmp_path, monkeypatch):
    tree(tmp_path)
    context = chat(tmp_path)
    found = await search(backend, monkeypatch, context, pattern="needle", ignore_case=True)
    assert found.splitlines() == [".hidden/config.py:1: needle hidden", "src/app.py:2: NEEDLE = 1",
                                  "src/app.py:6: value = needle", "src/util.py:3: Needle in util",
                                  "src/web/page.ts:1: const needle = 2;"]
    with_context = await search(backend, monkeypatch, context, pattern="NEEDLE", context=1)
    assert with_context.splitlines() == ["src/app.py-1- import os", "src/app.py:2: NEEDLE = 1", "src/app.py-3- "]
    capped = await search(backend, monkeypatch, context, pattern="needle", ignore_case=True, limit=2)
    assert "[Stopped at 2 results." in capped
    count = await search(backend, monkeypatch, context, pattern="needle", ignore_case=True, output="count")
    assert "src/app.py: 2" in count and "5 matching lines in 4 files." in count


@pytest.mark.skipif(not HAS_RIPGREP, reason="ripgrep is not installed")
@pytest.mark.parametrize("arguments", CASES)
async def test_ripgrep_and_the_python_search_give_the_same_answer(arguments, tmp_path, monkeypatch):
    tree(tmp_path)
    context = chat(tmp_path)
    assert await search("ripgrep", monkeypatch, context, **arguments) == await search("python", monkeypatch, context, **arguments)


@pytest.mark.parametrize("backend", BACKENDS)
async def test_a_pattern_only_python_understands_still_works(backend, tmp_path, monkeypatch):
    (tmp_path / "a.txt").write_text("price 10\ncost 20\n")
    found = await search(backend, monkeypatch, chat(tmp_path), pattern=r"(?<=price )\d+")
    assert found == "a.txt:1: price 10"
    bad = await use("grep", chat(tmp_path), pattern="(unclosed")
    assert bad.is_error and "not a valid regular expression" in bad.output


# --- commands ------------------------------------------------------------------

def test_bash_takes_a_description_for_the_user():
    assert validate(TOOLS["bash"], {"command": "ls", "description": "List the files"}) is None


async def test_a_background_job_can_be_read_and_stopped_by_its_id(tmp_path):
    script = tmp_path / "talk.py"
    script.write_text("import time\nprint('ready', flush=True)\ntime.sleep(30)\n")
    context = ToolContext(cwd=str(tmp_path))
    started = await TOOLS["bash"].run({"command": f'"{sys.executable}" "{script}"', "background": True}, context)
    job = started.meta["pid"]
    assert f"job {job}" in started.output and "job tool" in started.output
    first = await TOOLS["job"].run({"id": job}, context)
    for _ in range(50):
        if "ready" in first.output:
            break
        await asyncio.sleep(0.1)
        first = await TOOLS["job"].run({"id": job}, context)
    assert "is still running" in first.output and "ready" in first.output
    assert "(no new output)" in (await TOOLS["job"].run({"id": job}, context)).output
    stopped = await TOOLS["job"].run({"id": job, "stop": True}, context)
    assert "was stopped" in stopped.output and stopped.meta["exit_code"] is not None
    unknown = await TOOLS["job"].run({"id": 1}, context)
    assert unknown.is_error and "There is no background job 1" in unknown.output


def test_stopping_a_job_runs_without_a_question_but_not_in_parallel():
    job = TOOLS["job"]
    assert job.risk_of({"id": 1}, ToolContext()) == "safe" and job.risk_of({"id": 1, "stop": True}, ToolContext()) == "edit"


# --- working practice in the system prompt -------------------------------------

def test_the_git_practice_appears_only_in_a_repository(tmp_path):
    assert git_practice(str(tmp_path)) == ""
    (tmp_path / ".git").mkdir()
    (tmp_path / "pyproject.toml").write_text("[tool.ruff]\nline-length = 100\n[tool.pytest.ini_options]\n")
    text = git_practice(str(tmp_path))
    assert "Read a file before you change it." in text and "`gh pr create`" in text and "`gh pr edit`" in text
    assert "The tests run with `pytest`. The linter runs with `ruff check .`." in text
    (tmp_path / "pyproject.toml").unlink()
    assert "No test or lint command was found." in git_practice(str(tmp_path))


def test_the_system_prompt_carries_the_practice_in_a_repository(services, tmp_path):
    from jarvis.runtime.prompts import system_prompt
    (tmp_path / "repo" / ".git").mkdir(parents=True)
    (tmp_path / "plain").mkdir()
    assert "## Working in this repository" in system_prompt(services, "default", str(tmp_path / "repo"))
    assert "## Working in this repository" not in system_prompt(services, "default", str(tmp_path / "plain"))


@pytest.mark.parametrize(("files", "tests", "lint"), [
    ({"package.json": '{"scripts": {"test": "vitest", "lint": "eslint .", "typecheck": "tsc"}}', "pnpm-lock.yaml": ""},
     ["pnpm run test"], ["pnpm run lint", "pnpm run typecheck"]),
    ({"package.json": '{"scripts": {"test": "echo \\"Error: no test specified\\" && exit 1"}}'}, [], []),
    ({"composer.json": '{"require-dev": {"pestphp/pest": "^3", "laravel/pint": "^1"}}'},
     ["vendor/bin/pest"], ["vendor/bin/pint --test"]),
    ({"Cargo.toml": "[package]\n"}, ["cargo test"], ["cargo clippy"]),
    ({"go.mod": "module x\n"}, ["go test ./..."], ["go vet ./..."]),
    ({"Makefile": "test:\n\tpytest\nlint:\n\truff check .\n"}, ["make test"], ["make lint"]),
    ({"pyproject.toml": "[tool.ruff]\n", "uv.lock": ""}, [], ["uv run ruff check ."]),
])
def test_project_commands_come_from_the_project_files(tmp_path, files, tests, lint):
    for name, text in files.items():
        (tmp_path / name).write_text(text)
    assert project_commands(tmp_path) == (tests, lint)
