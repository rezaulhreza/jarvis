"""SQLite knowledge base: BM25 over FTS5, plus optional embeddings fused by rank.

Vector search is a full scan in Python. That is fast enough for a personal
knowledge base (tens of thousands of chunks) and needs no vector database.
"""

from __future__ import annotations

import hashlib
import heapq
import math
import os
import re
import sqlite3
import threading
import time
from array import array
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from operator import mul
from pathlib import Path
from typing import Protocol

import httpx

from .chunk import Chunk, chunk_document
from .extract import (
    DEFAULT_MAX_BYTES,
    ExtractedDoc,
    KnowledgeError,
    UnsupportedDocument,
    detect_kind,
    extract_bytes,
)

_SKIP_DIRS = {".git", "node_modules", ".venv", "venv", "dist", "build", "__pycache__"}
_CANDIDATES = 30  # results taken from each ranker before fusion
_RRF_K = 60
_MAX_QUERY_TERMS = 32
_SCHEMA = """
CREATE TABLE IF NOT EXISTS sources(
    id INTEGER PRIMARY KEY, source TEXT UNIQUE NOT NULL, title TEXT NOT NULL, kind TEXT NOT NULL,
    hash TEXT NOT NULL, chunks INTEGER NOT NULL, updated_at REAL NOT NULL);
CREATE TABLE IF NOT EXISTS chunks(
    id INTEGER PRIMARY KEY, source_id INTEGER NOT NULL REFERENCES sources(id) ON DELETE CASCADE,
    idx INTEGER NOT NULL, heading TEXT NOT NULL, text TEXT NOT NULL, embedding BLOB, embed_model TEXT);
CREATE INDEX IF NOT EXISTS chunks_source ON chunks(source_id);
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(title, heading, text, tokenize='porter unicode61');
"""


class Embedder(Protocol):
    model: str

    def embed(self, texts: list[str]) -> list[list[float]]: ...


@dataclass
class AddResult:
    source: str
    chunks: int
    status: str  # "added" | "updated" | "unchanged" | "skipped"
    reason: str = ""


@dataclass
class SourceInfo:
    source: str
    title: str
    kind: str
    chunks: int
    updated_at: float


@dataclass
class Hit:
    source: str
    title: str
    heading: str
    text: str
    score: float


class OpenAICompatEmbedder:
    """Embeddings from any server with an OpenAI-style `/embeddings` endpoint.

    Works with OpenAI, Ollama (`http://localhost:11434/v1`), LM Studio and
    other compatible servers.
    """

    _BATCH = 64

    def __init__(self, base_url: str, api_key: str | None = None, *, model: str, timeout: float = 60) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.timeout = timeout

    def embed(self, texts: list[str]) -> list[list[float]]:
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        vectors: list[list[float]] = []
        with httpx.Client(timeout=self.timeout, headers=headers) as client:
            for start in range(0, len(texts), self._BATCH):
                batch = texts[start : start + self._BATCH]
                try:
                    response = client.post(f"{self.base_url}/embeddings", json={"model": self.model, "input": batch})
                except httpx.HTTPError as exc:
                    raise KnowledgeError(f"Embedding request to {self.base_url} failed: {exc}") from exc
                if response.status_code >= 400:
                    raise KnowledgeError(f"Embedding request failed ({response.status_code}): {response.text[:200]}")
                try:
                    rows = sorted(response.json()["data"], key=lambda row: row.get("index", 0))
                    vectors.extend([float(x) for x in row["embedding"]] for row in rows)
                except (ValueError, KeyError, TypeError) as exc:
                    raise KnowledgeError(f"Embedding response was not understood: {response.text[:200]}") from exc
                if len(vectors) != start + len(batch):
                    raise KnowledgeError("Embedding server returned the wrong number of vectors.")
        return vectors


class KnowledgeBase:
    """Documents split into chunks, searchable by keyword and, with an embedder, by meaning."""

    def __init__(
        self, db_path: Path, embedder: Embedder | None = None, *, max_bytes: int = DEFAULT_MAX_BYTES
    ) -> None:
        self.db_path = Path(db_path)
        self.embedder = embedder
        self.max_bytes = max_bytes
        self.last_warning: str | None = None  # why the last call degraded, if it did
        self._write_lock = threading.Lock()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._db(write=True) as conn:
            conn.executescript(_SCHEMA)
            conn.execute("PRAGMA journal_mode=WAL")

    @contextmanager
    def _db(self, write: bool = False) -> Iterator[sqlite3.Connection]:
        """One connection per call, so any thread can use the knowledge base."""
        conn = sqlite3.connect(self.db_path, timeout=30)
        conn.execute("PRAGMA foreign_keys=ON")
        try:
            if write:
                with self._write_lock, conn:
                    yield conn
            else:
                yield conn
        finally:
            conn.close()

    # ---- adding

    def add_file(self, path: Path | str) -> AddResult:
        """Index one file. An unchanged file is not read again by the chunker."""
        path = Path(path).expanduser().resolve()
        source = str(path)
        if not path.is_file():
            return AddResult(source, 0, "skipped", "not a file")
        try:
            detect_kind(path.name)
            size = path.stat().st_size
            if size > self.max_bytes:
                reason = f"file is {size / 1e6:.1f} MB; the limit is {self.max_bytes / 1e6:.0f} MB"
                return AddResult(source, 0, "skipped", reason)
            data = path.read_bytes()
        except UnsupportedDocument as exc:
            return AddResult(source, 0, "skipped", str(exc))
        except OSError as exc:
            return AddResult(source, 0, "skipped", f"cannot read file: {exc.strerror or exc}")
        digest = hashlib.sha256(data).hexdigest()
        if unchanged := self._unchanged(source, digest):
            return unchanged
        try:
            doc = extract_bytes(data, path.name, self.max_bytes)
        except KnowledgeError as exc:
            return AddResult(source, 0, "skipped", str(exc))
        return self._index(source, doc, digest)

    def add_dir(self, path: Path | str, recursive: bool = True) -> list[AddResult]:
        """Index the files in a folder. Hidden files, links and build folders are left out."""
        root = Path(path).expanduser().resolve()
        if not root.is_dir():
            raise KnowledgeError(f"{root} is not a folder.")
        results: list[AddResult] = []
        for folder, dirs, files in os.walk(root):
            dirs[:] = sorted(d for d in dirs if recursive and d not in _SKIP_DIRS and not d.startswith("."))
            for name in sorted(files):
                file = Path(folder) / name
                if not name.startswith(".") and not file.is_symlink():
                    results.append(self.add_file(file))
        return results

    def add_text(self, text: str, source: str, title: str | None = None) -> AddResult:
        """Index text that does not come from a file, such as a note or a web page."""
        digest = hashlib.sha256(text.encode()).hexdigest()
        if unchanged := self._unchanged(source, digest):
            return unchanged
        return self._index(source, ExtractedDoc(text, title or source, "markdown"), digest)

    def _unchanged(self, source: str, digest: str) -> AddResult | None:
        with self._db() as conn:
            row = conn.execute("SELECT hash, chunks FROM sources WHERE source=?", (source,)).fetchone()
        return AddResult(source, row[1], "unchanged") if row and row[0] == digest else None

    def _index(self, source: str, doc: ExtractedDoc, digest: str) -> AddResult:
        chunks = chunk_document(doc)
        if not chunks:
            self.remove(source)
            return AddResult(source, 0, "skipped", "no text to index")
        vectors = self._embed_chunks(chunks)  # network call: done before the write transaction
        model = self.embedder.model if self.embedder and vectors else None
        with self._db(write=True) as conn:
            row = conn.execute("SELECT id FROM sources WHERE source=?", (source,)).fetchone()
            values = (doc.title, doc.kind, digest, len(chunks), time.time())
            if row:
                source_id = row[0]
                self._delete_chunks(conn, source_id)
                conn.execute(
                    "UPDATE sources SET title=?, kind=?, hash=?, chunks=?, updated_at=? WHERE id=?",
                    (*values, source_id),
                )
            else:
                source_id = conn.execute(
                    "INSERT INTO sources(source, title, kind, hash, chunks, updated_at) VALUES (?,?,?,?,?,?)",
                    (source, *values),
                ).lastrowid
            for i, chunk in enumerate(chunks):
                chunk_id = conn.execute(
                    "INSERT INTO chunks(source_id, idx, heading, text, embedding, embed_model) VALUES (?,?,?,?,?,?)",
                    (source_id, chunk.index, chunk.heading, chunk.text, vectors[i] if vectors else None, model),
                ).lastrowid
                conn.execute(
                    "INSERT INTO chunks_fts(rowid, title, heading, text) VALUES (?,?,?,?)",
                    (chunk_id, doc.title, chunk.heading, chunk.text),
                )
        return AddResult(source, len(chunks), "updated" if row else "added")

    def _embed_chunks(self, chunks: list[Chunk]) -> list[bytes] | None:
        """Vectors for new chunks. On failure the chunks are still indexed for keyword search."""
        if not self.embedder:
            return None
        try:
            return self._embed([_embed_text(c.heading, c.text) for c in chunks])
        except Exception as exc:  # noqa: BLE001 - any embedder may be plugged in; indexing must not depend on it
            self.last_warning = f"Embeddings failed, so this was indexed for keyword search only: {exc}"
            return None

    def _embed(self, texts: list[str]) -> list[bytes]:
        vectors = self.embedder.embed(texts)
        if len(vectors) != len(texts):
            raise KnowledgeError("The embedder returned the wrong number of vectors.")
        return [_pack(vector) for vector in vectors]

    # ---- managing

    def list_sources(self) -> list[SourceInfo]:
        with self._db() as conn:
            rows = conn.execute("SELECT source, title, kind, chunks, updated_at FROM sources ORDER BY source")
            return [SourceInfo(*row) for row in rows]

    def remove(self, source: str) -> bool:
        """Remove a source by its stored name, or by a path that resolves to it."""
        with self._db(write=True) as conn:
            for name in (source, str(Path(source).expanduser().resolve())):
                row = conn.execute("SELECT id FROM sources WHERE source=?", (name,)).fetchone()
                if row:
                    self._delete_chunks(conn, row[0])
                    conn.execute("DELETE FROM sources WHERE id=?", (row[0],))
                    return True
        return False

    def clear(self) -> int:
        """Remove every source. Returns how many there were."""
        with self._db(write=True) as conn:
            count = conn.execute("SELECT COUNT(*) FROM sources").fetchone()[0]
            for table in ("chunks_fts", "chunks", "sources"):
                conn.execute(f"DELETE FROM {table}")
        return count

    @staticmethod
    def _delete_chunks(conn: sqlite3.Connection, source_id: int) -> None:
        conn.execute("DELETE FROM chunks_fts WHERE rowid IN (SELECT id FROM chunks WHERE source_id=?)", (source_id,))
        conn.execute("DELETE FROM chunks WHERE source_id=?", (source_id,))

    def stats(self) -> dict:
        """Counts for the status display. `needs_embedding` is what `reembed()` would do."""
        model = self.embedder.model if self.embedder else None
        with self._db() as conn:
            sources = conn.execute("SELECT COUNT(*) FROM sources").fetchone()[0]
            chunks = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
            if model:
                embedded = conn.execute("SELECT COUNT(*) FROM chunks WHERE embed_model=?", (model,)).fetchone()[0]
            else:
                embedded = conn.execute("SELECT COUNT(*) FROM chunks WHERE embedding IS NOT NULL").fetchone()[0]
        return {
            "sources": sources,
            "chunks": chunks,
            "embedded_chunks": embedded,
            "embedding_model": model,
            "needs_embedding": chunks - embedded if model else 0,
        }

    def reembed(self, batch: int = 128) -> int:
        """Embed every chunk that has no vector from the current model. Returns the count."""
        if not self.embedder:
            raise KnowledgeError("No embedding model is set.")
        model = self.embedder.model
        done = 0
        while True:
            with self._db() as conn:
                rows = conn.execute(
                    "SELECT id, heading, text FROM chunks WHERE embed_model IS NOT ? LIMIT ?", (model, batch)
                ).fetchall()
            if not rows:
                return done
            try:
                vectors = self._embed([_embed_text(heading, text) for _, heading, text in rows])
            except KnowledgeError:
                raise
            except Exception as exc:
                raise KnowledgeError(f"Embedding failed: {exc}") from exc
            with self._db(write=True) as conn:
                conn.executemany(
                    "UPDATE chunks SET embedding=?, embed_model=? WHERE id=?",
                    [(vector, model, row[0]) for vector, row in zip(vectors, rows, strict=True)],
                )
            done += len(rows)

    # ---- searching

    def search(self, query: str, k: int = 6) -> list[Hit]:
        """Best chunks for a query. Never raises for a bad query or a failed embedder."""
        self.last_warning = None
        if k <= 0 or not query.strip():
            return []
        with self._db() as conn:
            rankings = [self._keyword_ranking(conn, query)]
            if self.embedder and self._has_vectors(conn, self.embedder.model):
                try:
                    query_vector = _normalise(self.embedder.embed([query])[0])
                    rankings.append(self._vector_ranking(conn, query_vector, self.embedder.model))
                except Exception as exc:  # noqa: BLE001 - keyword results are still useful without it
                    self.last_warning = f"Semantic search failed, so only keyword results are shown: {exc}"
            scores: dict[int, float] = {}
            for ranking in rankings:
                for rank, chunk_id in enumerate(ranking):
                    scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (_RRF_K + rank + 1)
            top = sorted(scores, key=scores.__getitem__, reverse=True)[:k]
            if not top:
                return []
            rows = conn.execute(
                "SELECT c.id, s.source, s.title, c.heading, c.text FROM chunks c "
                f"JOIN sources s ON s.id = c.source_id WHERE c.id IN ({','.join('?' * len(top))})",
                top,
            ).fetchall()
        by_id = {row[0]: row[1:] for row in rows}
        return [Hit(*by_id[chunk_id], score=scores[chunk_id]) for chunk_id in top if chunk_id in by_id]

    @staticmethod
    def _keyword_ranking(conn: sqlite3.Connection, query: str) -> list[int]:
        # Quote every word so FTS5 operators in the user's text cannot raise.
        terms = re.findall(r"\w+", query)[:_MAX_QUERY_TERMS]
        if not terms:
            return []
        match = " OR ".join(f'"{term}"' for term in terms)
        rows = conn.execute(
            "SELECT rowid FROM chunks_fts WHERE chunks_fts MATCH ? ORDER BY bm25(chunks_fts, 1.5, 2.0, 1.0) LIMIT ?",
            (match, _CANDIDATES),
        )
        return [row[0] for row in rows]

    @staticmethod
    def _has_vectors(conn: sqlite3.Connection, model: str) -> bool:
        return conn.execute("SELECT 1 FROM chunks WHERE embed_model=? LIMIT 1", (model,)).fetchone() is not None

    @staticmethod
    def _vector_ranking(conn: sqlite3.Connection, query: array, model: str) -> list[int]:
        scored = []
        for chunk_id, blob in conn.execute("SELECT id, embedding FROM chunks WHERE embed_model=?", (model,)):
            vector = array("f")
            vector.frombytes(blob)
            if len(vector) == len(query):
                scored.append((sum(map(mul, query, vector)), chunk_id))
        return [chunk_id for _, chunk_id in heapq.nlargest(_CANDIDATES, scored)]


def _embed_text(heading: str, text: str) -> str:
    return f"{heading}\n{text}" if heading else text


def _normalise(vector: list[float]) -> array:
    """Unit length, so cosine similarity is a plain dot product at search time."""
    norm = math.sqrt(sum(x * x for x in vector)) or 1.0
    return array("f", (x / norm for x in vector))


def _pack(vector: list[float]) -> bytes:
    return _normalise(vector).tobytes()
