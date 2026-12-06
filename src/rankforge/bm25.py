"""Okapi BM25 inverted index implemented from scratch."""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict

from rankforge.models import Document

_TOKEN_RE = re.compile(r"[a-z0-9]+")

_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "has",
        "have",
        "how",
        "in",
        "into",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "that",
        "the",
        "their",
        "this",
        "to",
        "was",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "with",
    }
)


def _light_stem(token: str) -> str:
    """Lightweight suffix normalization so plural/gerund forms match reliably."""
    if len(token) <= 4:
        return token
    for suffix in ("ing", "ies", "ed", "es", "s"):
        if token.endswith(suffix) and len(token) - len(suffix) >= 3:
            if suffix == "ies":
                return token[:-3] + "y"
            return token[: -len(suffix)]
    return token


def tokenize(text: str) -> list[str]:
    """Tokenize, lowercase, drop stopwords, and stem text."""
    raw = _TOKEN_RE.findall(text.lower())
    return [_light_stem(tok) for tok in raw if tok not in _STOPWORDS and len(tok) > 1]


class BM25Index:
    """Inverted index with Okapi BM25 scoring (k1=1.5, b=0.75)."""

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.postings: dict[str, dict[str, int]] = defaultdict(dict)
        self.doc_lengths: dict[str, int] = {}
        self.avg_doc_len: float = 0.0
        self.num_docs: int = 0

    def add_documents(self, documents: list[Document]) -> None:
        """Index a batch of documents into the inverted posting lists."""
        for doc in documents:
            # Weight title tokens slightly higher by including title twice
            tokens = tokenize(f"{doc.title} {doc.full_text}")
            self.doc_lengths[doc.doc_id] = len(tokens)
            counts = Counter(tokens)
            for term, tf in counts.items():
                self.postings[term][doc.doc_id] = tf

        self.num_docs = len(self.doc_lengths)
        total_len = sum(self.doc_lengths.values())
        self.avg_doc_len = total_len / max(self.num_docs, 1)

    def idf(self, term: str) -> float:
        df = len(self.postings.get(term, ()))
        if df == 0:
            return 0.0
        return math.log(1.0 + (self.num_docs - df + 0.5) / (df + 0.5))

    def search(self, query: str, top_k: int = 10) -> list[tuple[str, float]]:
        """Return top_k (doc_id, bm25_score) pairs sorted descending."""
        query_terms = tokenize(query)
        if not query_terms or self.num_docs == 0:
            return []

        scores: dict[str, float] = defaultdict(float)
        for term in query_terms:
            posting = self.postings.get(term)
            if not posting:
                continue
            term_idf = self.idf(term)
            for doc_id, tf in posting.items():
                dl = self.doc_lengths[doc_id]
                denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / max(self.avg_doc_len, 1e-9)))
                scores[doc_id] += term_idf * (tf * (self.k1 + 1.0)) / max(denom, 1e-9)

        ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
        return ranked[:top_k]

    @property
    def vocab_size(self) -> int:
        return len(self.postings)
