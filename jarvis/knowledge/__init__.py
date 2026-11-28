"""Knowledge base: local documents, searchable by keyword and by meaning."""

from .chunk import Chunk, chunk_document
from .extract import (
    DEFAULT_MAX_BYTES,
    ExtractedDoc,
    KnowledgeError,
    UnsupportedDocument,
    detect_kind,
    extract_bytes,
    extract_text,
)
from .store import (
    AddResult,
    Embedder,
    Hit,
    KnowledgeBase,
    OpenAICompatEmbedder,
    SourceInfo,
)

__all__ = [
    "DEFAULT_MAX_BYTES",
    "AddResult",
    "Chunk",
    "Embedder",
    "ExtractedDoc",
    "Hit",
    "KnowledgeBase",
    "KnowledgeError",
    "OpenAICompatEmbedder",
    "SourceInfo",
    "UnsupportedDocument",
    "chunk_document",
    "detect_kind",
    "extract_bytes",
    "extract_text",
]
