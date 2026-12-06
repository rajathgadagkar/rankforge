"""Unit tests for the BM25 inverted index and HNSW vector graph."""

from __future__ import annotations

import numpy as np

from rankforge.bm25 import BM25Index
from rankforge.hnsw import BruteForceIndex, HNSWIndex
from rankforge.models import Document


def test_bm25_ranks_exact_keyword_match_first() -> None:
    docs = [
        Document("d1", "Okapi BM25", "Inverted index with term frequency saturation and IDF."),
        Document("d2", "Raft Consensus", "Distributed leader election and quorum log replication."),
        Document("d3", "FlashAttention", "GPU SRAM tiling avoids materializing attention in HBM."),
    ]
    index = BM25Index()
    index.add_documents(docs)

    hits = index.search("inverted index term frequency", top_k=3)
    assert hits[0][0] == "d1"
    assert hits[0][1] > 0.0


def test_hnsw_achieves_high_recall_vs_brute_force() -> None:
    rng = np.random.default_rng(7)
    n_docs, dim = 120, 32
    vectors = rng.normal(size=(n_docs, dim)).astype(np.float32)

    hnsw = HNSWIndex(m=12, ef_construction=64, ef_search=64, seed=7)
    exact = BruteForceIndex()
    for i in range(n_docs):
        doc_id = f"v{i}"
        hnsw.add(doc_id, vectors[i])
        exact.add(doc_id, vectors[i])

    assert hnsw.num_nodes == n_docs
    assert hnsw.num_layers >= 2

    recalls: list[float] = []
    for _ in range(15):
        q = rng.normal(size=(dim,)).astype(np.float32)
        exact_top10 = {doc_id for doc_id, _ in exact.search(q, top_k=10)}
        approx_top10 = {doc_id for doc_id, _ in hnsw.search(q, top_k=10)}
        recalls.append(len(exact_top10 & approx_top10) / 10.0)

    assert float(np.mean(recalls)) >= 0.90
