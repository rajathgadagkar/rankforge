# rankforge

[![CI](https://github.com/rajathgadagkar/rankforge/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/rajathgadagkar/rankforge/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Type Checked: mypy strict](https://img.shields.io/badge/mypy-strict-blue.svg)](https://mypy-lang.org/)
[![Linted with Ruff](https://img.shields.io/badge/lint-ruff-261230.svg)](https://docs.astral.sh/ruff/)

**From-scratch hybrid search engine combining an Okapi BM25 inverted index, a multi-layer HNSW vector graph, Reciprocal Rank Fusion (RRF), and a cross-signal reranker.**

`rankforge` implements both classic Information Retrieval data structures and modern vector search algorithms from first principles in pure Python + NumPy — **without FAISS, Elasticsearch, Chroma, or LangChain** — complete with an IR evaluation harness measuring **Recall@5**, **Precision@5**, **MRR@10**, **NDCG@5**, **p50 latency**, and **HNSW vs. Brute-Force Recall**.

---

## Why `rankforge`?

Production RAG and code/document search systems combine **sparse lexical retrieval** (great at exact identifiers, rare acronyms, and error codes) with **dense semantic vector search** (great at paraphrased concepts). `rankforge` builds every stage from scratch so you can inspect, tune, and benchmark each component:

1. **Okapi BM25 Inverted Index (`src/rankforge/bm25.py`):** Tokenization, stop-word filtering, suffix normalization, inverted posting lists, IDF weighting, and tunable `k1`/`b` length normalization.
2. **Multi-Layer HNSW Vector Graph (`src/rankforge/hnsw.py`):** Implements Malkov & Yashunin (2018) with exponential level assignment, logarithmic greedy routing on upper layers, heap-based `ef_construction` / `ef_search` beam search on layer 0, and bidirectional neighbor pruning — verified against an exact brute-force cosine baseline (**95.0% Recall@5**).
3. **Offline SVD/LSA Semantic Embedder (`src/rankforge/embeddings.py`):** Corpus-fitted Truncated SVD over TF-IDF + CS/AI concept clusters producing L2-normalized dense embeddings with zero external downloads.
4. **Reciprocal Rank Fusion & Cross-Signal Reranker (`src/rankforge/engine.py`):** Fuses lexical and dense rankings via $\text{RRF}(d) = \sum \frac{w_r}{k + \text{rank}_r(d)}$ ($k=60$) and optionally re-scores candidates with title coverage, body coverage, and exact phrase match signals.
5. **Standard IR Evaluation Harness (`src/rankforge/evals.py`):** Benchmarks all 4 modes (`bm25`, `vector-hnsw`, `hybrid-rrf`, `hybrid-rerank`) on 24 curated CS/AI technical documents and 12 graded relevance queries.

---

## Architecture

```mermaid
flowchart LR
    Q["User Query"] --> B["BM25 Inverted Index\n(Okapi k1=1.5, b=0.75)"]
    Q --> E["SVD/LSA Semantic Embedder\n(L2-Normalized Dense Vector)"]
    E --> H["HNSW Multi-Layer Graph\n(Greedy Upper Layers + Beam Layer 0)"]
    B --> R["Reciprocal Rank Fusion (RRF)\nscore = sum(1 / (60 + rank))"]
    H --> R
    R --> X["Cross-Signal Reranker\n(RRF + Cosine + BM25 + Title + Phrase)"]
    X --> O["Top-K Ranked Results"]
```

---

## IR Benchmark Results

Measured with `rankforge eval --format markdown` across 12 graded relevance queries (lexical, semantic, and hybrid) over the 24-document CS/AI systems corpus:

| Retrieval Mode | Recall@5 | Precision@5 | MRR@10 | NDCG@5 | p50 Latency |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `bm25` | 83.3% | 26.7% | **1.0000** | **0.9305** | 0.104 ms |
| `vector-hnsw` | 90.3% | 30.0% | **1.0000** | **0.9583** | 0.117 ms |
| `hybrid-rrf` | 90.3% | 30.0% | **1.0000** | **0.9558** | 0.120 ms |
| `hybrid-rerank` | 87.5% | 28.3% | **1.0000** | **0.9480** | 0.497 ms |

- **HNSW vs. Exact Brute-Force Recall@5:** **`95.0%`** across all 12 queries (and **>90% Recall@10** verified on 120 random 32-D vectors in unit tests).
- **Hybrid Lift:** Combining BM25 with HNSW via RRF improves Recall@5 by **+7.0%** (`83.3% -> 90.3%`) and NDCG@5 by **+0.0253** (`0.9305 -> 0.9558`) over pure lexical BM25 while keeping p50 latency at **0.12 ms**.

---

## Installation

```bash
git clone https://github.com/rajathgadagkar/rankforge.git
cd rankforge
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

> **Requirements:** Python 3.10+, `numpy`, and `rich`.

---

## Quickstart & CLI Usage

### 1. Search the built-in CS/AI corpus

```bash
# Default two-stage hybrid retrieval + reranking
rankforge search "avoid quadratic recomputation during autoregressive token generation"

# Compare retrieval modes
rankforge search "Okapi BM25 k1 b inverted posting list" --mode bm25
rankforge search "shrink model weights to fit in limited VRAM" --mode hybrid-rrf --top-k 5
rankforge search "HNSW approximate nearest neighbor graph" --format json
```

### 2. Run the full IR evaluation suite

```bash
rankforge eval --format markdown
rankforge eval --format json
```

### 3. Python API Example

```python
from rankforge import Document, HybridSearchEngine

docs = [
    Document("d1", "KV-Caching", "Pre-allocated K/V buffers reduce Transformer decode from O(T^2) to O(T)."),
    Document("d2", "HNSW Graphs", "Multi-layer proximity graphs for high-recall approximate nearest neighbor search."),
    Document("d3", "Okapi BM25", "Inverted index lexical ranking with term-frequency saturation and IDF."),
]

engine = HybridSearchEngine(embedding_dim=16, hnsw_m=8)
engine.index(docs)

for hit in engine.search("fast transformer token decoding", top_k=2, mode="hybrid-rerank"):
    print(f"{hit.doc_id} | {hit.title} | score={hit.score:.4f} (bm25={hit.bm25_score:.2f}, vec={hit.vector_score:.3f})")
```

---

## Project Structure

```text
rankforge/
├── .github/workflows/ci.yml       # Matrix CI (Python 3.10–3.13): ruff, mypy, pytest, IR evals
├── pyproject.toml                 # Packaging, ruff, mypy --strict, and pytest config
├── src/rankforge/
│   ├── models.py                  # Document, SearchHit, SearchMode dataclasses
│   ├── bm25.py                    # Tokenizer, stemmer, inverted posting lists & Okapi BM25
│   ├── hnsw.py                    # Multi-layer HNSW graph + BruteForce exact cosine baseline
│   ├── embeddings.py              # Offline TF-IDF + Truncated SVD (LSA) semantic embedder
│   ├── engine.py                  # HybridSearchEngine, Reciprocal Rank Fusion & reranker
│   ├── corpus.py                  # 24 CS/AI technical docs + 12 graded relevance queries
│   ├── evals.py                   # Recall@5, Precision@5, MRR@10, NDCG@5 & HNSW recall harness
│   └── cli.py                     # CLI entrypoint (`search`, `eval`)
└── tests/                         # Unit & integration tests
```

---

## Development & Quality Checks

```bash
ruff format --check src tests
ruff check src tests
mypy src/rankforge
pytest -v
rankforge eval --format markdown
```

---

## Roadmap

- [ ] Binary disk serialization for BM25 posting lists and HNSW adjacency graphs
- [ ] Optional OpenAI / Ollama / Sentence-Transformers dense embedding adapter
- [ ] Product Quantization (PQ) and Scalar Quantization (SQ8) for HNSW vectors
- [ ] Filtered HNSW search with metadata predicates (tags, date ranges)

---

## License

MIT License — see [LICENSE](LICENSE) for details.
