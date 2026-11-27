"""Tests for the knowledge base: extraction, chunking, indexing and search. No network."""

from __future__ import annotations

import io
import itertools
import json
import sys
import threading
import zipfile
from pathlib import Path

import httpx
import pytest

from jarvis.knowledge import (
    ExtractedDoc,
    KnowledgeBase,
    KnowledgeError,
    OpenAICompatEmbedder,
    UnsupportedDocument,
    chunk_document,
    extract_bytes,
    extract_text,
)

CONCEPTS = [("car", "automobile", "vehicle", "engine"), ("banana", "fruit", "apple"), ("python", "code")]


class FakeEmbedder:
    """Deterministic embedder: one dimension per concept, so synonyms share a direction."""

    def __init__(self, model: str = "fake-1") -> None:
        self.model = model
        self.fail = False
        self.calls = 0

    def embed(self, texts: list[str]) -> list[list[float]]:
        self.calls += 1
        if self.fail:
            raise RuntimeError("embedding server is down")
        return [[float(sum(text.lower().count(word) for word in words)) + 0.01 for words in CONCEPTS] for text in texts]


def make_docx(paragraphs: list[tuple[str, str]], title: str | None = None) -> bytes:
    """A minimal DOCX. Each paragraph is (style, text); style may be empty."""
    ns = 'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"'
    body = ""
    for style, text in paragraphs:
        props = f'<w:pPr><w:pStyle w:val="{style}"/></w:pPr>' if style else ""
        body += f"<w:p>{props}<w:r><w:t>{text}</w:t></w:r></w:p>"
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("word/document.xml", f"<w:document {ns}><w:body>{body}</w:body></w:document>")
        if title:
            core = (
                '<cp:coreProperties xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties" '
                f'xmlns:dc="http://purl.org/dc/elements/1.1/"><dc:title>{title}</dc:title></cp:coreProperties>'
            )
            archive.writestr("docProps/core.xml", core)
    return buffer.getvalue()


def make_pdf(text: str) -> bytes:
    """A minimal one-page PDF with a text layer."""
    stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode()
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        (
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R "
            b"/Resources << /Font << /F1 5 0 R >> >> >>"
        ),
        b"<< /Length %d >>\nstream\n%s\nendstream" % (len(stream), stream),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for number, obj in enumerate(objects, start=1):
        offsets.append(len(out))
        out += b"%d 0 obj\n%s\nendobj\n" % (number, obj)
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
    out += b"".join(b"%010d 00000 n \n" % offset for offset in offsets)
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objects) + 1, xref)
    return bytes(out)


# ---- extraction


def test_extract_markdown_and_text(tmp_path):
    md = tmp_path / "guide.md"
    md.write_text("# Deploy Guide\n\nUse the script.\n")
    doc = extract_text(md)
    assert (doc.title, doc.kind, doc.pages) == ("Deploy Guide", "markdown", None)

    txt = tmp_path / "notes.txt"
    txt.write_bytes("café notes\r\nline two".encode("utf-8-sig"))
    doc = extract_text(txt)
    assert (doc.title, doc.kind, doc.text) == ("notes", "text", "café notes\nline two")

    assert extract_bytes(b"def f():\n    return 1\n", "tool.py").kind == "code"
    assert extract_bytes(b"a,b\n1,2\n", "table.csv").kind == "data"
    assert extract_bytes(b"plain words", "README").kind == "text"


def test_extract_html_drops_scripts_and_keeps_structure():
    html = (
        "<html><head><title>Docs &amp; Notes</title><style>p{color:red}</style></head><body>"
        "<script>alert('x')</script><h1>Setup</h1><p>Install   the\n tool.</p>"
        "<ul><li>One</li><li>Two</li></ul><pre>line 1\n  line 2</pre></body></html>"
    )
    doc = extract_bytes(html.encode(), "page.html")
    assert doc.kind == "html"
    assert doc.title == "Docs & Notes"
    assert "alert" not in doc.text and "color:red" not in doc.text
    assert "# Setup" in doc.text
    assert "Install the tool." in doc.text
    assert "- One\n- Two" in doc.text
    assert "```\nline 1\n  line 2\n```" in doc.text


def test_extract_docx_headings_and_title():
    data = make_docx([("Heading1", "Policy"), ("", "Refunds take 5 days."), ("Heading2", "Scope")], title="Handbook")
    doc = extract_bytes(data, "handbook.docx")
    assert (doc.kind, doc.title) == ("docx", "Handbook")
    assert doc.text == "# Policy\n\nRefunds take 5 days.\n\n## Scope"
    assert extract_bytes(make_docx([("Title", "Plan")]), "plan.docx").title == "Plan"
    with pytest.raises(KnowledgeError, match="not a valid DOCX"):
        extract_bytes(b"not a zip", "broken.docx")


def test_extract_rejects_unsupported_and_oversized(tmp_path):
    with pytest.raises(UnsupportedDocument, match="Images"):
        extract_bytes(b"\x89PNG", "photo.png")
    with pytest.raises(UnsupportedDocument, match="Archives"):
        extract_bytes(b"PK", "bundle.zip")
    with pytest.raises(UnsupportedDocument, match="binary"):
        extract_bytes(b"\x7fELF\x00\x00\x01", "program")
    with pytest.raises(KnowledgeError, match="limit"):
        extract_bytes(b"x" * 11, "big.txt", max_bytes=10)
    big = tmp_path / "big.md"
    big.write_text("x" * 50)
    with pytest.raises(KnowledgeError, match="limit"):
        extract_text(big, max_bytes=10)


def test_extract_pdf_missing_dependency_gives_install_hint(monkeypatch):
    monkeypatch.setitem(sys.modules, "pypdf", None)
    with pytest.raises(UnsupportedDocument, match="pip install pypdf"):
        extract_bytes(b"%PDF-1.4", "paper.pdf")


def test_extract_pdf_text():
    pytest.importorskip("pypdf")
    doc = extract_bytes(make_pdf("Quarterly revenue report"), "report.pdf")
    assert (doc.kind, doc.pages, doc.title) == ("pdf", 1, "report")
    assert "Quarterly revenue report" in doc.text
    with pytest.raises(KnowledgeError, match="Cannot read"):
        extract_bytes(b"%PDF-1.4 broken", "broken.pdf")


# ---- chunking

MARKDOWN = """# Jarvis

Intro text.

## Install

General steps.

### macOS

Use brew.

```bash
# not a heading
brew install jarvis

jarvis setup
```

## Usage

Run it.
"""


def test_chunks_keep_heading_paths_and_fences():
    chunks = chunk_document(ExtractedDoc(MARKDOWN, "Jarvis", "markdown"))
    assert [c.heading for c in chunks] == ["Jarvis", "Jarvis > Install", "Jarvis > Install > macOS", "Jarvis > Usage"]
    assert [c.index for c in chunks] == [0, 1, 2, 3]
    mac = chunks[2].text
    assert mac.startswith("Use brew.") and "# not a heading" in mac
    assert mac.count("```") == 2 and "brew install jarvis\n\njarvis setup" in mac


def test_fenced_block_is_not_split_when_it_fits():
    fence = "```python\n" + "\n\n".join(f"x{i} = {i}" for i in range(20)) + "\n```"
    text = "# Code\n\n" + ("Sentence one is here. " * 12) + "\n\n" + fence + "\n\nAfter."
    chunks = chunk_document(ExtractedDoc(text, "Code", "markdown"), target_chars=300, overlap=50)
    assert len(chunks) > 1
    assert sum(fence in c.text for c in chunks) == 1
    assert all(c.text.count("```") % 2 == 0 for c in chunks)


def test_long_text_splits_with_overlap_and_oversized_fence_stays_valid():
    sentences = [f"Sentence number {i} talks about topic {i}." for i in range(60)]
    chunks = chunk_document(ExtractedDoc(" ".join(sentences), "t", "text"), target_chars=300, overlap=60)
    assert len(chunks) > 3
    assert all(len(c.text) <= 300 + 60 + 2 for c in chunks)
    for before, after in itertools.pairwise(chunks):
        assert after.text.split("\n\n")[0] in before.text  # the next chunk starts with the end of this one
    assert all(sentence in " ".join(c.text for c in chunks) for sentence in sentences)

    fence = "```\n" + "\n".join(f"line {i}" for i in range(100)) + "\n```"
    pieces = chunk_document(ExtractedDoc(fence, "t", "markdown"), target_chars=200, overlap=40)
    assert len(pieces) > 1
    assert all(p.text.startswith("```\n") and p.text.endswith("\n```") for p in pieces)


def test_code_splits_on_blank_lines():
    code = "\n\n".join(f"def f{i}():\n    return {i}" for i in range(30))
    chunks = chunk_document(ExtractedDoc(code, "m", "code"), target_chars=200, overlap=0)
    assert len(chunks) > 1 and all(c.heading == "" for c in chunks)
    assert all(c.text.startswith("def f") and c.text.rstrip().endswith(tuple("0123456789")) for c in chunks)
    assert chunk_document(ExtractedDoc("   \n\n", "empty", "text")) == []


# ---- store


@pytest.fixture
def kb(tmp_path):
    return KnowledgeBase(tmp_path / "db" / "knowledge.db")


def test_add_update_unchanged_remove(kb, tmp_path):
    doc = tmp_path / "deploy.md"
    doc.write_text("# Deploy\n\nRun the release script on Friday.\n")
    first = kb.add_file(doc)
    assert (first.status, first.chunks, first.source) == ("added", 1, str(doc.resolve()))
    assert kb.add_file(doc).status == "unchanged"

    doc.write_text("# Deploy\n\nRun the release script on Monday.\n\n## Rollback\n\nRevert the tag.\n")
    second = kb.add_file(doc)
    assert (second.status, second.chunks) == ("updated", 2)
    assert not kb.search("Friday")
    assert kb.search("Monday")[0].heading == "Deploy"

    [info] = kb.list_sources()
    assert (info.source, info.title, info.kind, info.chunks) == (str(doc.resolve()), "Deploy", "markdown", 2)
    assert kb.stats() == {
        "sources": 1,
        "chunks": 2,
        "embedded_chunks": 0,
        "embedding_model": None,
        "needs_embedding": 0,
    }
    assert kb.remove(str(doc)) is True
    assert kb.remove(str(doc)) is False
    assert kb.list_sources() == [] and kb.search("Monday") == []


def test_add_file_skips_with_a_reason(kb, tmp_path):
    image = tmp_path / "photo.png"
    image.write_bytes(b"\x89PNG\x00")
    assert (kb.add_file(image).status, "Images" in kb.add_file(image).reason) == ("skipped", True)
    assert kb.add_file(tmp_path / "missing.md").reason == "not a file"
    empty = tmp_path / "empty.md"
    empty.write_text("\n\n")
    assert kb.add_file(empty).reason == "no text to index"

    small = KnowledgeBase(tmp_path / "small.db", max_bytes=10)
    big = tmp_path / "big.txt"
    big.write_text("x" * 100)
    result = small.add_file(big)
    assert result.status == "skipped" and "limit" in result.reason


def test_add_dir_skips_hidden_and_build_folders(kb, tmp_path):
    root = tmp_path / "project"
    for rel in ("README.md", "docs/guide.md", "node_modules/pkg/index.md", ".git/config.md", ".secret.md"):
        file = root / rel
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(f"# {rel}\n\nContent of {rel}.\n")
    (root / "logo.png").write_bytes(b"\x89PNG")

    results = kb.add_dir(root)
    by_name = {Path(r.source).relative_to(root.resolve()).as_posix(): r.status for r in results}
    assert by_name == {"README.md": "added", "logo.png": "skipped", "docs/guide.md": "added"}

    flat = KnowledgeBase(tmp_path / "flat.db").add_dir(root, recursive=False)
    assert sorted(r.status for r in flat) == ["added", "skipped"]
    with pytest.raises(KnowledgeError, match="not a folder"):
        kb.add_dir(root / "README.md")


def test_bm25_ranks_the_right_chunk_first(kb):
    kb.add_text("# Pets\n\nCats sleep most of the day.\n\n## Dogs\n\nDogs need a walk every morning.", "pets")
    kb.add_text("# Cooking\n\nBoil pasta in salted water for ten minutes.", "cooking", title="Cooking notes")
    kb.add_text("# Travel\n\nThe morning train to Leeds leaves at seven.", "travel")

    hits = kb.search("how long to boil the pasta")
    assert (hits[0].source, hits[0].title, hits[0].heading) == ("cooking", "Cooking notes", "Cooking")
    assert "pasta" in hits[0].text and hits[0].score > 0
    assert kb.search("walking dogs")[0].heading == "Pets > Dogs"  # stemming: walking -> walk
    assert len(kb.search("morning", k=1)) == 1
    assert kb.search("morning", k=0) == [] and kb.search("   ") == [] and kb.search("zzzqqq") == []
    assert kb.add_text("# Travel\n\nThe morning train to Leeds leaves at seven.", "travel").status == "unchanged"
    assert kb.clear() == 3 and kb.search("pasta") == []


def test_query_with_fts5_syntax_does_not_raise(kb):
    kb.add_text("The foo service talks to the bar queue.", "arch")
    for query in ('"foo" AND (bar*', "foo:bar NEAR/2 -baz", "^^ ** ((", "it's a 'quote\"", "NOT OR AND"):
        hits = kb.search(query)
        assert isinstance(hits, list) and kb.last_warning is None
    assert kb.search('"foo" AND (bar*')[0].source == "arch"


def test_hybrid_search_finds_meaning_without_shared_words(tmp_path):
    embedder = FakeEmbedder()
    kb = KnowledgeBase(tmp_path / "kb.db", embedder)
    kb.add_text("My car needs a new engine.", "garage")
    kb.add_text("A banana is a yellow fruit.", "kitchen")

    hits = kb.search("automobile")  # no keyword overlap: only the vectors can find it
    assert hits[0].source == "garage" and kb.last_warning is None
    assert kb.stats()["embedded_chunks"] == 2 and kb.stats()["embedding_model"] == "fake-1"
    assert KnowledgeBase(tmp_path / "kb.db").search("automobile") == []  # keyword only without an embedder
    both = kb.search("banana")
    assert both[0].source == "kitchen" and both[0].score > both[-1].score


def test_embedder_failure_falls_back_to_keywords(tmp_path):
    embedder = FakeEmbedder()
    kb = KnowledgeBase(tmp_path / "kb.db", embedder)
    kb.add_text("My car needs a new engine.", "garage")

    embedder.fail = True
    hits = kb.search("engine")
    assert hits[0].source == "garage"
    assert "embedding server is down" in kb.last_warning

    result = kb.add_text("Python code is easy to read.", "notes")  # indexing still works
    assert result.status == "added" and "keyword search only" in kb.last_warning
    assert kb.stats()["needs_embedding"] == 1
    with pytest.raises(KnowledgeError, match="embedding server is down"):
        kb.reembed()

    embedder.fail = False
    assert kb.search("engine")[0].source == "garage" and kb.last_warning is None
    assert kb.reembed() == 1 and kb.stats()["needs_embedding"] == 0


def test_model_change_is_reported_and_reembed_fixes_it(tmp_path):
    path = tmp_path / "kb.db"
    kb = KnowledgeBase(path, FakeEmbedder("fake-1"))
    kb.add_text("My car needs a new engine.", "garage")
    kb.add_text("A banana is a yellow fruit.", "kitchen")

    new = FakeEmbedder("fake-2")
    kb2 = KnowledgeBase(path, new)
    stats = kb2.stats()
    assert (stats["embedding_model"], stats["embedded_chunks"], stats["needs_embedding"]) == ("fake-2", 0, 2)
    assert kb2.search("automobile") == [] and new.calls == 0  # old vectors are ignored, the query is not embedded

    assert kb2.reembed() == 2 and kb2.reembed() == 0
    assert kb2.stats()["needs_embedding"] == 0
    assert kb2.search("automobile")[0].source == "garage"
    with pytest.raises(KnowledgeError, match="No embedding model"):
        KnowledgeBase(path).reembed()


def test_openai_compat_embedder_batches_and_reports_errors(monkeypatch):
    requests = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        requests.append((str(request.url), request.headers.get("authorization"), body["model"], len(body["input"])))
        if body["model"] == "missing":
            return httpx.Response(404, json={"error": {"message": "model not found"}})
        rows = [{"index": i, "embedding": [float(len(text)), 1.0]} for i, text in enumerate(body["input"])]
        return httpx.Response(200, json={"data": list(reversed(rows))})

    real_client = httpx.Client
    monkeypatch.setattr(
        "jarvis.knowledge.store.httpx.Client",
        lambda **kwargs: real_client(transport=httpx.MockTransport(handler), **kwargs),
    )
    embedder = OpenAICompatEmbedder("http://localhost:11434/v1/", "key-123", model="embed-small")
    vectors = embedder.embed(["a" * n for n in range(1, 131)])
    assert [v[0] for v in vectors] == [float(n) for n in range(1, 131)]  # order restored from `index`
    assert [r[3] for r in requests] == [64, 64, 2]
    assert requests[0][:3] == ("http://localhost:11434/v1/embeddings", "Bearer key-123", "embed-small")

    with pytest.raises(KnowledgeError, match=r"\(404\).*model not found"):
        OpenAICompatEmbedder("http://localhost:1234/v1", model="missing").embed(["x"])


def test_concurrent_adds_and_searches(kb):
    errors: list[Exception] = []

    def work(n: int) -> None:
        try:
            for i in range(10):
                kb.add_text(f"Note {n}-{i} about topic{n} and shared words.", f"note-{n}-{i}")
                kb.search(f"topic{n} shared")
        except Exception as exc:  # noqa: BLE001 - the test reports any failure from a worker thread
            errors.append(exc)

    threads = [threading.Thread(target=work, args=(n,)) for n in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert errors == []
    assert kb.stats()["sources"] == 80 and kb.search("topic3")[0].source.startswith("note-3-")
