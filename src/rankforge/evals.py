"""Information Retrieval (IR) evaluation harness: Recall@K, Precision@K, MRR, NDCG, and HNSW Recall."""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass

import numpy as np

from rankforge.corpus import CORPUS, EVAL_QUERIES, RelevanceQuery
from rankforge.engine import HybridSearchEngine
from rankforge.models import SearchMode


@dataclass(frozen=True)
class ModeEvalMetrics:
    mode: SearchMode
    recall_at_5: float
    precision_at_5: float
    mrr_at_10: float
    ndcg_at_5: float
    p50_latency_ms: float


@dataclass(frozen=True)
class FullEvalReport:
    corpus_size: int
    num_queries: int
    hnsw_vs_exact_recall_at_5: float
    modes: list[ModeEvalMetrics]


def _dcg(grades: list[int]) -> float:
    return float(sum((2**g - 1) / math.log2(idx + 2) for idx, g in enumerate(grades)))


def _ndcg_at_k(ranked_ids: list[str], rel: dict[str, int], k: int) -> float:
    actual = [rel.get(doc_id, 0) for doc_id in ranked_ids[:k]]
    ideal = sorted(rel.values(), reverse=True)[:k]
    idcg = _dcg(ideal)
    if idcg <= 0.0:
        return 0.0
    return _dcg(actual) / idcg


def evaluate_engine(
    engine: HybridSearchEngine | None = None,
    queries: list[RelevanceQuery] | None = None,
) -> FullEvalReport:
    """Evaluate all 4 retrieval modes plus HNSW recall vs exact brute-force cosine search."""
    eng = engine or HybridSearchEngine()
    if not eng.documents:
        eng.index(CORPUS)
    eval_qs = queries or EVAL_QUERIES

    # Measure HNSW Recall@5 against exact brute-force search
    hnsw_recalls: list[float] = []
    for q in eval_qs:
        q_vec = eng.embedder.encode(q.query)
        exact_ids = {doc_id for doc_id, _ in eng.brute_force.search(q_vec, top_k=5)}
        approx_ids = {doc_id for doc_id, _ in eng.hnsw.search(q_vec, top_k=5)}
        hnsw_recalls.append(len(exact_ids & approx_ids) / max(len(exact_ids), 1))
    avg_hnsw_recall = float(np.mean(hnsw_recalls)) if hnsw_recalls else 1.0

    modes: tuple[SearchMode, ...] = ("bm25", "vector-hnsw", "hybrid-rrf", "hybrid-rerank")
    mode_results: list[ModeEvalMetrics] = []

    for mode in modes:
        recalls: list[float] = []
        precisions: list[float] = []
        mrrs: list[float] = []
        ndcgs: list[float] = []
        latencies: list[float] = []

        for q in eval_qs:
            t0 = time.perf_counter()
            hits = eng.search(q.query, top_k=10, mode=mode)
            latencies.append((time.perf_counter() - t0) * 1000.0)

            ids_5 = [h.doc_id for h in hits[:5]]
            ids_10 = [h.doc_id for h in hits[:10]]
            relevant_set = {doc_id for doc_id, grade in q.relevance.items() if grade > 0}

            found_5 = len(set(ids_5) & relevant_set)
            recalls.append(found_5 / max(len(relevant_set), 1))
            precisions.append(found_5 / 5.0)
            ndcgs.append(_ndcg_at_k(ids_5, q.relevance, k=5))

            rr = 0.0
            for rank_idx, doc_id in enumerate(ids_10, start=1):
                if doc_id in relevant_set:
                    rr = 1.0 / rank_idx
                    break
            mrrs.append(rr)

        mode_results.append(
            ModeEvalMetrics(
                mode=mode,
                recall_at_5=round(float(np.mean(recalls)), 4),
                precision_at_5=round(float(np.mean(precisions)), 4),
                mrr_at_10=round(float(np.mean(mrrs)), 4),
                ndcg_at_5=round(float(np.mean(ndcgs)), 4),
                p50_latency_ms=round(float(np.percentile(latencies, 50)), 3),
            )
        )

    return FullEvalReport(
        corpus_size=len(eng.documents),
        num_queries=len(eval_qs),
        hnsw_vs_exact_recall_at_5=round(avg_hnsw_recall, 4),
        modes=mode_results,
    )


def format_eval_report(report: FullEvalReport, output_format: str = "markdown") -> str:
    if output_format == "json":
        return json.dumps(asdict(report), indent=2)

    lines = [
        "| Retrieval Mode | Recall@5 | Precision@5 | MRR@10 | NDCG@5 | p50 Latency |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for m in report.modes:
        lines.append(
            f"| `{m.mode}` | {m.recall_at_5:.1%} | {m.precision_at_5:.1%} | "
            f"**{m.mrr_at_10:.4f}** | **{m.ndcg_at_5:.4f}** | {m.p50_latency_ms:.3f} ms |"
        )
    lines.extend(
        [
            "",
            f"**HNSW vs. Exact Brute-Force Recall@5:** `{report.hnsw_vs_exact_recall_at_5:.1%}` "
            f"across `{report.num_queries}` queries over `{report.corpus_size}` documents.",
        ]
    )
    return "\n".join(lines)
