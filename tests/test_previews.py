"""File previews (the raw-file and preview endpoints) and artifacts (the tool, its store and its endpoints)."""

import base64
import io
import zipfile

import pytest
from fastapi.testclient import TestClient

from jarvis.runtime import prompts
from jarvis.runtime.artifacts import ArtifactError, Artifacts, artifact_tool
from jarvis.runtime.tools import ToolContext
from jarvis.server import app as server
from jarvis.server.app import create_app

from .conftest import FakeProvider
from .test_knowledge import make_docx


@pytest.fixture
def work(tmp_path):
    folder = tmp_path / "work"
    (folder / "site").mkdir(parents=True)
    (folder / "logo.png").write_bytes(b"\x89PNG\r\n\x1a\n" + b"\0" * 64)
    (folder / "clip.mp4").write_bytes(b"\0\0\0\x18ftypmp42" + bytes(range(256)) * 8)
    (folder / "clip.mov").write_bytes(b"\0\0\0\x14ftypqt  " + b"\0" * 32)
    (folder / "song.mp3").write_bytes(b"ID3" + b"\0" * 64)
    (folder / "site" / "index.html").write_text("<h1>Hi</h1><script>1</script>")
    (folder / "site" / "style.css").write_text("h1 { color: red }")
    (folder / "icon.svg").write_text("<svg xmlns='http://www.w3.org/2000/svg'/>")
    (folder / "notes.toml").write_text("a = 1\n")
    (folder / "blob.bin").write_bytes(b"\x00\x01\x02binary")
    (folder / "people.csv").write_text("name,age\n" + "".join(f"p{i},{i}\n" for i in range(800)))
    (folder / "book.xlsx").write_bytes(make_xlsx())
    (folder / "old.xls").write_bytes(b"\xd0\xcf\x11\xe0" + b"\0" * 64)
    (folder / "letter.docx").write_bytes(make_docx([("Heading1", "Offer"), ("", "Dear Sam.")]))
    (tmp_path / "secret.txt").write_text("not for the preview")
    return folder


def make_client(services, work):
    services.settings.set_provider("fake", base_url="http://fake")
    services.settings.set_chat(provider="fake", model="fake-model")
    services.registry._cache["fake"] = (services.settings.provider("fake"), FakeProvider([]))
    return TestClient(create_app(services, cwd=str(work)))


def key(client, folder) -> str:
    return client.get("/api/fs/key", params={"root": str(folder)}).json()["key"]


def raw(client, folder, path, **kwargs):
    return client.get(f"/api/fs/raw/{key(client, folder)}/{path}", **kwargs)


def make_xlsx() -> bytes:
    """A workbook with two sheets: shared strings, an inline string, numbers, a boolean and a gap."""
    main = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    rel = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("xl/workbook.xml", f'<workbook xmlns="{main}" xmlns:r="{rel}"><sheets>'
                         '<sheet name="Sales" sheetId="1" r:id="rId1"/><sheet name="Notes" sheetId="2" r:id="rId2"/>'
                         '</sheets></workbook>')
        archive.writestr("xl/_rels/workbook.xml.rels",
                         '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                         '<Relationship Id="rId1" Target="worksheets/sheet1.xml"/>'
                         '<Relationship Id="rId2" Target="/xl/worksheets/sheet2.xml"/></Relationships>')
        archive.writestr("xl/styles.xml", f'<styleSheet xmlns="{main}"><numFmts>'
                         '<numFmt numFmtId="164" formatCode="dd/mm/yyyy\\ hh:mm"/><numFmt numFmtId="165" formatCode="&quot;day&quot;0"/>'
                         '</numFmts><cellXfs><xf numFmtId="0"/><xf numFmtId="14"/><xf numFmtId="164"/><xf numFmtId="165"/>'
                         '</cellXfs></styleSheet>')
        archive.writestr("xl/sharedStrings.xml", f'<sst xmlns="{main}"><si><t>Item</t></si><si><t>Total</t></si>'
                         '<si><r><t>Te</t></r><r><t>a</t></r></si></sst>')
        archive.writestr("xl/worksheets/sheet1.xml", f'<worksheet xmlns="{main}"><sheetData>'
                         '<row r="1"><c r="A1" t="s"><v>0</v></c><c r="C1" t="s"><v>1</v></c></row>'
                         '<row r="2"><c r="A2" t="s"><v>2</v></c><c r="B2" t="b"><v>1</v></c><c r="C2"><v>4.5</v></c>'
                         '<c r="D2"><f>C2*2</f><v></v></c><c r="E2" s="1"><v>46327</v></c>'
                         '<c r="F2" s="2"><v>46327.5</v></c><c r="G2" s="0"><v>46327</v></c></row>'
                         '</sheetData></worksheet>')
        archive.writestr("xl/worksheets/sheet2.xml", f'<worksheet xmlns="{main}"><sheetData>'
                         '<row r="1"><c r="A1" t="inlineStr"><is><t>Checked</t></is></c></row></sheetData></worksheet>')
    return buffer.getvalue()


# --- the raw-file endpoint ---------------------------------------------------------

def test_raw_files_have_the_type_the_browser_needs(services, work):
    with make_client(services, work) as client:
        assert raw(client, work, "logo.png").headers["content-type"] == "image/png"
        assert raw(client, work, "clip.mp4").headers["content-type"] == "video/mp4"
        assert raw(client, work, "clip.mov").headers["content-type"] == "video/quicktime"
        assert raw(client, work, "song.mp3").headers["content-type"] == "audio/mpeg"
        assert raw(client, work, "notes.toml").headers["content-type"] == "text/plain; charset=utf-8"
        blob = raw(client, work, "blob.bin")
        assert blob.headers["content-type"] == "application/octet-stream" and blob.headers["content-disposition"] == "attachment"
        assert raw(client, work, "logo.png").headers["x-content-type-options"] == "nosniff"


def test_a_page_or_svg_runs_in_a_sandbox_of_its_own(services, work):
    with make_client(services, work) as client:
        page = raw(client, work, "site/index.html")
        assert page.headers["content-type"].startswith("text/html") and page.text.startswith("<h1>")
        assert page.headers["content-security-policy"] == "sandbox allow-scripts"
        assert raw(client, work, "icon.svg").headers["content-security-policy"] == "sandbox allow-scripts"
        assert "content-security-policy" not in raw(client, work, "logo.png").headers
        # A relative link in the page resolves beside it.
        assert raw(client, work, "site/style.css").headers["content-type"].startswith("text/css")


def test_video_can_be_read_in_ranges(services, work):
    with make_client(services, work) as client:
        part = raw(client, work, "clip.mp4", headers={"range": "bytes=0-15"})
        assert part.status_code == 206 and len(part.content) == 16


def test_raw_files_stay_inside_known_folders(services, work):
    with make_client(services, work) as client:
        assert raw(client, work, "../secret.txt").status_code == 404
        assert client.get(f"/api/fs/raw/{key(client, work)}/%2E%2E/secret.txt").status_code == 404
        assert client.get("/api/fs/key", params={"root": str(work.parent)}).status_code == 404  # not a known folder
        plain = base64.urlsafe_b64encode(str(work).encode()).decode().rstrip("=")
        assert client.get(f"/api/fs/raw/{plain}/logo.png").status_code == 404  # only the server's own key works
        (work / "out").symlink_to(work.parent)
        assert raw(client, work, "out/secret.txt").status_code == 404
        assert raw(client, work, "site").status_code == 404  # a folder


def test_raw_files_have_a_size_limit(services, work, monkeypatch):
    monkeypatch.setattr(server, "_RAW_MAX", 100)
    with make_client(services, work) as client:
        assert raw(client, work, "logo.png").status_code == 200
        assert raw(client, work, "clip.mp4").status_code == 413


def test_other_sites_cannot_read_raw_files_or_their_keys(services, work):
    with make_client(services, work) as client:
        assert raw(client, work, "logo.png", headers={"origin": "https://evil.example"}).status_code == 403
        assert client.get("/api/fs/key", params={"root": str(work)}, headers={"origin": "https://evil.example"}).status_code == 403
        # A sandboxed preview frame has no origin and sends no referrer: its requests count as cross-site.
        # The key in the address is a secret of this server, so those requests are let in.
        assert raw(client, work, "site/style.css", headers={"sec-fetch-site": "cross-site"}).status_code == 200
        assert client.get("/api/fs/raw/0123456789abcdef0123456789abcdef/logo.png").status_code == 404


def test_raw_file_keys_change_when_the_server_starts_again(services, work):
    first, second = make_client(services, work), make_client(services, work)  # no lifespan: the store stays open
    assert key(first, work) != key(second, work)


# --- spreadsheets and Word files -----------------------------------------------------

def preview(client, work, path):
    return client.get("/api/fs/preview", params={"root": str(work), "path": path})


def test_an_excel_file_shows_each_sheet(services, work):
    with make_client(services, work) as client:
        body = preview(client, work, "book.xlsx").json()
    assert body["kind"] == "table"
    assert [sheet["name"] for sheet in body["sheets"]] == ["Sales", "Notes"]
    assert body["sheets"][0]["rows"] == [["Item", "", "Total"], ["Tea", "TRUE", "4.5", "=C2*2", "2026-11-01", "2026-11-01 12:00", "46327"]]
    assert body["sheets"][1]["rows"] == [["Checked"]] and not body["sheets"][0]["more"]


def test_a_large_csv_shows_its_first_rows_and_says_so(services, work):
    with make_client(services, work) as client:
        sheet = preview(client, work, "people.csv").json()["sheets"][0]
    assert sheet["rows"][0] == ["name", "age"] and len(sheet["rows"]) == 500 and sheet["more"]


def test_a_word_file_reads_as_markdown_and_old_excel_says_why_not(services, work):
    with make_client(services, work) as client:
        assert preview(client, work, "letter.docx").json() == {"kind": "document", "markdown": "# Offer\n\nDear Sam."}
        old = preview(client, work, "old.xls")
        assert old.status_code == 415 and ".xlsx" in old.json()["detail"]
        assert preview(client, work, "../secret.txt").status_code == 404
        assert client.get("/api/fs/preview", params={"root": str(work), "path": "book.xlsx"},
                          headers={"origin": "https://evil.example"}).status_code == 403


def test_a_chat_previews_video_audio_and_office_files_in_its_folder(services, work):
    with make_client(services, work) as client:
        chat = client.post("/api/sessions", json={"cwd": str(work)}).json()
        file = lambda path: client.get(f"/api/sessions/{chat['id']}/file", params={"path": path})  # noqa: E731
        assert file("clip.mp4").headers["content-type"] == "video/mp4"
        assert file("song.mp3").headers["content-type"] == "audio/mpeg"
        assert file("icon.svg").headers["content-security-policy"] == "sandbox allow-scripts"
        sheet = client.get(f"/api/sessions/{chat['id']}/preview", params={"path": "book.xlsx"}).json()
        assert sheet["sheets"][1]["name"] == "Notes"
        assert client.get(f"/api/sessions/{chat['id']}/preview", params={"path": "../secret.txt"}).status_code == 404


# --- artifacts -------------------------------------------------------------------

async def test_the_artifact_tool_saves_versions_under_one_name(services):
    tool = artifact_tool(services.artifacts, "chat1")
    assert tool.risk == "safe" and tool.hosted
    first = await tool.run({"name": "Sales chart", "kind": "svg", "content": "<svg/>", "title": "Sales"}, ToolContext())
    second = await tool.run({"name": "sales chart", "kind": "svg", "content": "<svg><g/></svg>"}, ToolContext())
    assert not first.is_error and "version 1" in first.output
    assert second.meta["artifact"] == {"id": "sales-chart", "version": 2, "title": "Sales", "kind": "svg"}
    [row] = services.artifacts.list("chat1")
    assert [version["version"] for version in row["versions"]] == [1, 2]
    path, _ = services.artifacts.file("chat1", "sales-chart", 1)
    assert path.read_text() == "<svg/>" and path.parent.parent == services.root / "artifacts" / "chat1"


async def test_the_artifact_tool_refuses_bad_input(services):
    tool = artifact_tool(services.artifacts, "chat1")
    assert (await tool.run({"name": "x", "kind": "pdf", "content": "a"}, ToolContext())).is_error
    assert (await tool.run({"name": "!!", "kind": "html", "content": "a"}, ToolContext())).is_error
    assert (await tool.run({"name": "x", "kind": "html", "content": "  "}, ToolContext())).is_error
    assert (await artifact_tool(services.artifacts, None).run({"name": "x", "kind": "html", "content": "a"},
                                                               ToolContext())).is_error


async def test_code_artifacts_keep_their_language_and_paths_cannot_escape(tmp_path):
    store = Artifacts(tmp_path)
    store.save("chat1", "fib", "code", "print(1)", language="python")
    assert store.file("chat1", "fib", 1)[0].name == "v1.py"
    for chat, name in (("../x", "fib"), ("chat1", "../fib"), ("chat1", "fib/..")):
        with pytest.raises(ArtifactError):
            store.file(chat, name, 1)
    with pytest.raises(ArtifactError):
        store.file("chat1", "fib", 2)


def test_every_provider_gets_the_artifact_tool_and_the_prompt_says_when(services):
    tool = next(tool for tool in services.tools("chat1") if tool.name == "artifact")
    assert tool.hosted  # offered to Claude Code and other providers that run their own tools
    assert "artifact tool" in prompts.system_prompt(services, "default", "")


async def test_artifacts_are_served_listed_and_deleted_with_the_chat(services, work):
    with make_client(services, work) as client:
        chat = client.post("/api/sessions", json={"cwd": str(work)}).json()["id"]
        tool = artifact_tool(services.artifacts, chat)
        await tool.run({"name": "page", "kind": "html", "content": "<p>v1</p>"}, ToolContext())
        await tool.run({"name": "page", "kind": "html", "content": "<p>v2</p>"}, ToolContext())
        await tool.run({"name": "plan", "kind": "markdown", "content": "# Plan"}, ToolContext())
        listed = client.get(f"/api/sessions/{chat}/artifacts").json()["artifacts"]
        assert {row["id"] for row in listed} == {"page", "plan"}
        page = client.get(f"/api/sessions/{chat}/artifacts/page/1")
        assert page.text == "<p>v1</p>" and page.headers["content-security-policy"] == "sandbox allow-scripts"
        assert page.headers["x-artifact-name"] == "page.html"
        assert client.get(f"/api/sessions/{chat}/artifacts/plan/1").headers["content-type"].startswith("text/plain")
        assert client.get(f"/api/sessions/{chat}/artifacts/page/9").status_code == 404
        assert client.get(f"/api/sessions/{chat}/artifacts", headers={"origin": "https://evil.example"}).status_code == 403
        assert client.get(f"/api/sessions/{chat}/artifacts/page/1", headers={"sec-fetch-site": "cross-site"}).status_code == 403
        client.delete(f"/api/sessions/{chat}")
        assert not (services.root / "artifacts" / chat).exists()
