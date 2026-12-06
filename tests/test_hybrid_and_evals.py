"""Integration tests for hybrid RRF, reranking, IR evaluation, and CLI."""

from __future__ import annotations

import json

from rankforge.cli import main
from rankforge.corpus import CORPUS
from rankforge.engine import HybridSearchEngine, reciprocal_rank_fusion
from rankforge.evals import evaluate_engine


def test_reciprocal_rank_fusion_promotes_consensus_document() -> None:
    bm25_list = [("a", 5.0), ("b", 4.0), ("c", 3.0)]
    vec_list = [("b", 0.95), ("d", 0.85), ("a", 0.80)]
    fused = reciprocal_rank_fusion([(bm25_list, 1.0), (vec_list, 1.0)], rrf_k=60)
    top_doc = max(fused.items(), key=lambda kv: kv[1])[0]
    assert top_doc in {"a", "b"}
    assert fused["b"] > fused["c"]
    assert fused["b"] > fused["d"]


def test_eval_harness_all_modes_and_high_ndcg() -> None:
    report = evaluate_engine()
    assert report.corpus_size == len(CORPUS)
    assert report.hnsw_vs_exact_recall_at_5 >= 0.95

    by_mode = {m.mode: m for m in report.modes}
    assert by_mode["hybrid-rrf"].recall_at_5 >= 0.90
    assert by_mode["hybrid-rerank"].recall_at_5 >= 0.85
    assert by_mode["hybrid-rerank"].ndcg_at_5 >= 0.90
    assert by_mode["hybrid-rerank"].mrr_at_10 >= 0.95


def test_cli_search_and_eval(capsys: object) -> None:
    engine = HybridSearchEngine()
    engine.index(CORPUS)
    hits = engine.search("reduce kv cache memory footprint", top_k=3, mode="hybrid-rerank")
    assert hits[0].doc_id in {"doc_gqa", "doc_kv_cache", "doc_int4_quant"}

    assert main(["search", "HNSW approximate nearest neighbor graph", "--format", "json"]) == 0
    captured = capsys.readouterr()  # type: ignore[attr-defined]
    rows = json.loads(captured.out)
    assert rows[0]["doc_id"] == "doc_hnsw"

    assert main(["eval", "--format", "json"]) == 0
    captured = capsys.readouterr()  # type: ignore[attr-defined]
    payload = json.loads(captured.out)
    assert payload["hnsw_vs_exact_recall_at_5"] >= 0.95
