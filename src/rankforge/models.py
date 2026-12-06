"""Core data models for rankforge."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

SearchMode = Literal["bm25", "vector-hnsw", "hybrid-rrf", "hybrid-rerank"]


@dataclass(frozen=True)
class Document:
    """A searchable document with metadata."""

    doc_id: str
    title: str
    body: str
    tags: tuple[str, ...] = field(default_factory=tuple)

    @property
    def full_text(self) -> str:
        tag_str = " ".join(self.tags)
        return f"{self.title} {self.body} {tag_str}".strip()


@dataclass(frozen=True)
class SearchHit:
    """A ranked search result with per-stage score breakdown."""

    doc_id: str
    title: str
    score: float
    bm25_score: float = 0.0
    vector_score: float = 0.0
    rrf_score: float = 0.0
    snippet: str = ""
