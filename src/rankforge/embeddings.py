"""Offline SVD/LSA + domain-aware dense semantic embedder in pure NumPy."""

from __future__ import annotations

import math
from collections import Counter

import numpy as np
from numpy.typing import NDArray

from rankforge.bm25 import tokenize
from rankforge.models import Document

FloatArray = NDArray[np.float32]

# Lightweight CS/AI synonym clusters so dense embeddings bridge vocabulary mismatches
# (e.g., "memory footprint" <-> "quantization", "fast decoding" <-> "kv cache")
_CONCEPT_CLUSTERS: tuple[tuple[str, ...], ...] = (
    ("transformer", "attention", "decoder", "llm", "autoregressive", "token"),
    ("kv", "cache", "prefill", "decode", "latency", "throughput", "memory", "speedup"),
    ("quantization", "int8", "int4", "fp16", "nf4", "compress", "footprint", "vram", "bit"),
    ("lora", "qlora", "adapter", "finetun", "rank", "frozen", "parameter", "peft"),
    ("hnsw", "ann", "graph", "vector", "nearest", "neighbor", "embedding", "cosine", "semantic"),
    ("bm25", "lexical", "inverted", "posting", "tf", "idf", "keyword", "sparse"),
    ("rrf", "fusion", "hybrid", "rerank", "retrieval", "recall", "precision", "ndcg", "mrr"),
    ("raft", "paxos", "consensus", "leader", "quorum", "replication", "distributed", "fault"),
    ("btree", "lsm", "wal", "compaction", "sstabl", "storage", "database", "disk", "index"),
    ("cuda", "gpu", "kernel", "flash", "sram", "hbm", "tiling", "warp", "simd"),
    ("sql", "sqlite", "join", "aggregate", "schema", "query", "relational"),
    ("ast", "static", "parser", "traceback", "debug", "patch", "diff", "git"),
)


def _expand_tokens(tokens: list[str]) -> list[str]:
    expanded = list(tokens)
    for idx, cluster in enumerate(_CONCEPT_CLUSTERS):
        if any(any(tok.startswith(stem) for stem in cluster) for tok in tokens):
            expanded.append(f"__concept_{idx}")
    return expanded


class SemanticEmbedder:
    """Corpus-fitted Truncated SVD (LSA) dense embedder producing L2-normalized vectors."""

    def __init__(self, dim: int = 64) -> None:
        self.target_dim = dim
        self.vocab: dict[str, int] = {}
        self.idf: FloatArray = np.zeros(0, dtype=np.float32)
        self.proj: FloatArray = np.zeros((0, 0), dtype=np.float32)
        self.dim: int = 0

    def fit(self, documents: list[Document]) -> SemanticEmbedder:
        """Fit TF-IDF vocabulary and Truncated SVD projection matrix on `documents`."""
        doc_tokens = [_expand_tokens(tokenize(doc.full_text)) for doc in documents]
        df: Counter[str] = Counter()
        for toks in doc_tokens:
            for term in set(toks):
                df[term] += 1

        terms = sorted(df.keys())
        self.vocab = {term: i for i, term in enumerate(terms)}
        n_docs = len(documents)
        n_terms = len(terms)

        self.idf = np.array(
            [math.log((1.0 + n_docs) / (1.0 + df[t])) + 1.0 for t in terms],
            dtype=np.float32,
        )

        # Build TF-IDF matrix (n_docs, n_terms)
        tfidf: FloatArray = np.zeros((n_docs, n_terms), dtype=np.float32)
        for row_idx, toks in enumerate(doc_tokens):
            counts = Counter(toks)
            for term, tf in counts.items():
                col = self.vocab[term]
                tfidf[row_idx, col] = (1.0 + math.log(tf)) * float(self.idf[col])

        # Row-normalize TF-IDF before SVD
        norms = np.linalg.norm(tfidf, axis=1, keepdims=True)
        tfidf = np.where(norms > 1e-12, tfidf / np.maximum(norms, 1e-12), 0.0).astype(np.float32)

        # Truncated SVD: tfidf ≈ U @ diag(S) @ Vt
        _, _, vt = np.linalg.svd(tfidf, full_matrices=False)
        k = min(self.target_dim, vt.shape[0])
        self.dim = k
        self.proj = np.ascontiguousarray(vt[:k].T, dtype=np.float32)  # (n_terms, k)
        return self

    def encode(self, text: str) -> FloatArray:
        """Encode text into a dense L2-normalized embedding vector of shape (dim,)."""
        if self.dim == 0:
            raise RuntimeError("SemanticEmbedder must be fitted before calling encode().")
        toks = _expand_tokens(tokenize(text))
        vec = np.zeros(len(self.vocab), dtype=np.float32)
        counts = Counter(toks)
        for term, tf in counts.items():
            col = self.vocab.get(term)
            if col is not None:
                vec[col] = (1.0 + math.log(tf)) * float(self.idf[col])

        dense = np.asarray(vec @ self.proj, dtype=np.float32)
        norm = float(np.linalg.norm(dense))
        if norm > 1e-12:
            dense /= np.float32(norm)
        return dense
