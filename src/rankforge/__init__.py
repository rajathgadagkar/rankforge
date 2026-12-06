"""rankforge: From-scratch hybrid search engine (BM25 + HNSW + RRF + Reranker)."""

from rankforge.bm25 import BM25Index
from rankforge.embeddings import SemanticEmbedder
from rankforge.engine import HybridSearchEngine
from rankforge.hnsw import BruteForceIndex, HNSWIndex
from rankforge.models import Document, SearchHit, SearchMode

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "BM25Index",
    "BruteForceIndex",
    "Document",
    "HNSWIndex",
    "HybridSearchEngine",
    "SearchHit",
    "SearchMode",
    "SemanticEmbedder",
]
