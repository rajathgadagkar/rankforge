"""Hybrid Search Engine combining BM25, HNSW vector search, RRF, and cross-signal reranking."""

from __future__ import annotations

from rankforge.bm25 import BM25Index, tokenize
from rankforge.embeddings import SemanticEmbedder
from rankforge.hnsw import BruteForceIndex, HNSWIndex
from rankforge.models import Document, SearchHit, SearchMode


def reciprocal_rank_fusion(
    ranked_lists: list[tuple[list[tuple[str, float]], float]],
    rrf_k: int = 60,
) -> dict[str, float]:
    """Combine multiple ranked lists via weighted Reciprocal Rank Fusion (RRF)."""
    fused: dict[str, float] = {}
    for results, weight in ranked_lists:
        for rank_idx, (doc_id, _) in enumerate(results, start=1):
            fused[doc_id] = fused.get(doc_id, 0.0) + weight / (rrf_k + rank_idx)
    return fused


class HybridSearchEngine:
    """Two-stage hybrid retrieval engine: BM25 + HNSW -> RRF -> Cross-Signal Reranker."""

    def __init__(
        self,
        embedding_dim: int = 48,
        hnsw_m: int = 12,
        hnsw_ef_construction: int = 64,
        hnsw_ef_search: int = 48,
        rrf_k: int = 60,
        seed: int = 42,
    ) -> None:
        self.bm25 = BM25Index()
        self.embedder = SemanticEmbedder(dim=embedding_dim)
        self.hnsw = HNSWIndex(
            m=hnsw_m,
            ef_construction=hnsw_ef_construction,
            ef_search=hnsw_ef_search,
            seed=seed,
        )
        self.brute_force = BruteForceIndex()
        self.rrf_k = rrf_k
        self.documents: dict[str, Document] = {}

    def index(self, documents: list[Document]) -> None:
        """Build BM25 inverted index, fit dense embedder, and populate HNSW + exact baseline."""
        self.documents = {doc.doc_id: doc for doc in documents}
        self.bm25.add_documents(documents)
        self.embedder.fit(documents)

        for doc in documents:
            vec = self.embedder.encode(doc.full_text)
            self.hnsw.add(doc.doc_id, vec)
            self.brute_force.add(doc.doc_id, vec)

    def _rerank_score(
        self,
        query: str,
        doc: Document,
        bm25_norm: float,
        vec_sim: float,
        rrf_norm: float,
    ) -> float:
        """Second-stage cross-signal reranker combining lexical, dense, title, and phrase signals."""
        q_terms = set(tokenize(query))
        title_terms = set(tokenize(doc.title))
        body_terms = set(tokenize(doc.full_text))

        title_cov = len(q_terms & title_terms) / max(len(q_terms), 1)
        body_cov = len(q_terms & body_terms) / max(len(q_terms), 1)

        q_lower = query.lower().strip()
        phrase_bonus = 1.0 if (len(q_lower) >= 5 and q_lower in doc.full_text.lower()) else 0.0

        return (
            0.40 * rrf_norm
            + 0.30 * max(0.0, vec_sim)
            + 0.15 * bm25_norm
            + 0.10 * title_cov
            + 0.02 * body_cov
            + 0.03 * phrase_bonus
        )

    def search(
        self,
        query: str,
        top_k: int = 5,
        mode: SearchMode = "hybrid-rerank",
        candidate_pool: int = 20,
    ) -> list[SearchHit]:
        """Execute search under the requested retrieval mode."""
        pool = max(candidate_pool, top_k * 2)
        bm25_hits = self.bm25.search(query, top_k=pool)
        q_vec = self.embedder.encode(query)
        vec_hits = self.hnsw.search(q_vec, top_k=pool)

        bm25_map = dict(bm25_hits)
        vec_map = dict(vec_hits)

        if mode == "bm25":
            return [
                SearchHit(
                    doc_id=doc_id,
                    title=self.documents[doc_id].title,
                    score=round(score, 5),
                    bm25_score=round(score, 5),
                    vector_score=round(vec_map.get(doc_id, 0.0), 5),
                    snippet=self.documents[doc_id].body[:140],
                )
                for doc_id, score in bm25_hits[:top_k]
            ]

        if mode == "vector-hnsw":
            return [
                SearchHit(
                    doc_id=doc_id,
                    title=self.documents[doc_id].title,
                    score=round(score, 5),
                    bm25_score=round(bm25_map.get(doc_id, 0.0), 5),
                    vector_score=round(score, 5),
                    snippet=self.documents[doc_id].body[:140],
                )
                for doc_id, score in vec_hits[:top_k]
            ]

        rrf_scores = reciprocal_rank_fusion(
            [(bm25_hits, 1.0), (vec_hits, 1.0)],
            rrf_k=self.rrf_k,
        )

        if mode == "hybrid-rrf":
            ranked = sorted(rrf_scores.items(), key=lambda kv: (-kv[1], kv[0]))[:top_k]
            return [
                SearchHit(
                    doc_id=doc_id,
                    title=self.documents[doc_id].title,
                    score=round(score, 5),
                    bm25_score=round(bm25_map.get(doc_id, 0.0), 5),
                    vector_score=round(vec_map.get(doc_id, 0.0), 5),
                    rrf_score=round(score, 5),
                    snippet=self.documents[doc_id].body[:140],
                )
                for doc_id, score in ranked
            ]

        # mode == "hybrid-rerank"
        max_bm25 = max(bm25_map.values(), default=1.0) or 1.0
        max_rrf = max(rrf_scores.values(), default=1.0) or 1.0
        reranked: list[SearchHit] = []
        for doc_id, rrf_val in rrf_scores.items():
            doc = self.documents[doc_id]
            b_raw = bm25_map.get(doc_id, 0.0)
            v_raw = vec_map.get(doc_id, 0.0)
            final_score = self._rerank_score(
                query=query,
                doc=doc,
                bm25_norm=b_raw / max_bm25,
                vec_sim=v_raw,
                rrf_norm=rrf_val / max_rrf,
            )
            reranked.append(
                SearchHit(
                    doc_id=doc_id,
                    title=doc.title,
                    score=round(final_score, 5),
                    bm25_score=round(b_raw, 5),
                    vector_score=round(v_raw, 5),
                    rrf_score=round(rrf_val, 5),
                    snippet=doc.body[:140],
                )
            )

        reranked.sort(key=lambda h: (-h.score, h.doc_id))
        return reranked[:top_k]
