"""Command-line interface for rankforge."""

from __future__ import annotations

import argparse
import json

from rich.console import Console
from rich.table import Table

from rankforge import __version__
from rankforge.corpus import CORPUS
from rankforge.engine import HybridSearchEngine
from rankforge.evals import evaluate_engine, format_eval_report
from rankforge.models import SearchMode


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rankforge",
        description="From-scratch hybrid search engine (BM25 + HNSW + RRF + Reranker).",
    )
    parser.add_argument("--version", action="version", version=f"rankforge {__version__}")

    subparsers = parser.add_subparsers(dest="subcommand", required=True)

    # `rankforge search`
    sr = subparsers.add_parser("search", help="Query the built-in CS/AI technical corpus.")
    sr.add_argument("query", type=str, help="Natural-language or keyword search query.")
    sr.add_argument(
        "--mode",
        choices=["bm25", "vector-hnsw", "hybrid-rrf", "hybrid-rerank"],
        default="hybrid-rerank",
        help="Retrieval pipeline mode (default: hybrid-rerank).",
    )
    sr.add_argument("--top-k", type=int, default=5, help="Number of results to return.")
    sr.add_argument(
        "--format", dest="output_format", choices=["terminal", "json"], default="terminal"
    )

    # `rankforge eval`
    ev = subparsers.add_parser(
        "eval", help="Run IR benchmarks (Recall@5, MRR@10, NDCG@5, HNSW Recall)."
    )
    ev.add_argument(
        "--format", dest="output_format", choices=["markdown", "json"], default="markdown"
    )

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    console = Console()

    if args.subcommand == "search":
        engine = HybridSearchEngine()
        engine.index(CORPUS)
        mode: SearchMode = args.mode
        hits = engine.search(args.query, top_k=args.top_k, mode=mode)

        if args.output_format == "json":
            print(json.dumps([h.__dict__ for h in hits], indent=2))
            return 0

        table = Table(title=f"rankforge ({mode}) — '{args.query}'")
        table.add_column("#", justify="right", style="bold")
        table.add_column("Doc ID", style="cyan")
        table.add_column("Title", style="green")
        table.add_column("Score", justify="right")
        table.add_column("BM25", justify="right")
        table.add_column("Vector", justify="right")
        for idx, h in enumerate(hits, start=1):
            table.add_row(
                str(idx),
                h.doc_id,
                h.title,
                f"{h.score:.4f}",
                f"{h.bm25_score:.3f}",
                f"{h.vector_score:.3f}",
            )
        console.print(table)
        return 0

    if args.subcommand == "eval":
        report = evaluate_engine()
        print(format_eval_report(report, output_format=args.output_format))
        return 0

    return 1
