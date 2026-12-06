"""Built-in CS & AI technical corpus (24 documents) and graded relevance queries (12 queries)."""

from __future__ import annotations

from dataclasses import dataclass

from rankforge.models import Document


@dataclass(frozen=True)
class RelevanceQuery:
    """A benchmark query with graded relevance labels (doc_id -> grade 1 or 2)."""

    query_id: str
    query: str
    query_type: str  # "lexical" | "semantic" | "hybrid"
    relevance: dict[str, int]


CORPUS: list[Document] = [
    Document(
        doc_id="doc_kv_cache",
        title="KV-Caching for Autoregressive Transformer Decoding",
        body=(
            "Storing previously computed Key and Value projections in a pre-allocated buffer avoids "
            "quadratic recomputation during token-by-token generation, cutting decode latency from O(T^2) to O(T)."
        ),
        tags=("transformer", "kv-cache", "inference", "latency"),
    ),
    Document(
        doc_id="doc_gqa",
        title="Grouped-Query Attention (GQA) Memory Bandwidth Optimization",
        body=(
            "Grouped-Query Attention shares Key and Value heads across multiple Query heads, reducing "
            "KV-cache memory footprint while retaining quality close to Multi-Head Attention."
        ),
        tags=("attention", "gqa", "kv-cache", "memory"),
    ),
    Document(
        doc_id="doc_rope",
        title="Rotary Positional Embeddings (RoPE)",
        body=(
            "RoPE encodes relative token positions by rotating Query and Key vector pairs with "
            "sinusoidal frequencies, enabling smooth context-length extrapolation."
        ),
        tags=("rope", "transformer", "positional-encoding"),
    ),
    Document(
        doc_id="doc_flash_attn",
        title="FlashAttention IO-Aware Tiled GPU Attention",
        body=(
            "FlashAttention tiles Q, K, V blocks inside fast on-chip GPU SRAM to avoid materializing "
            "the quadratic N x N attention matrix in slower HBM memory."
        ),
        tags=("cuda", "gpu", "flashattention", "sram", "hbm"),
    ),
    Document(
        doc_id="doc_int4_quant",
        title="Group-Wise INT4 Weight Quantization and Nibble Packing",
        body=(
            "Packing two 4-bit signed weights per uint8 byte with per-group scaling factors shrinks "
            "LLM linear weights by over 6x, fitting larger models into limited VRAM."
        ),
        tags=("quantization", "int4", "memory", "vram"),
    ),
    Document(
        doc_id="doc_int8_quant",
        title="Per-Channel Symmetric INT8 Linear Quantization",
        body=(
            "Symmetric INT8 quantization maps each output channel to [-127, 127] using an FP32 scale, "
            "delivering nearly 4x weight compression with minimal logit cosine drift."
        ),
        tags=("quantization", "int8", "compression"),
    ),
    Document(
        doc_id="doc_lora",
        title="LoRA: Low-Rank Adaptation of Frozen Pretrained Weights",
        body=(
            "LoRA freezes pretrained weight matrix W0 and injects trainable low-rank matrices A and B "
            "such that W_eff = W0 + (alpha / r) * B @ A, updating fewer than 10% of parameters."
        ),
        tags=("lora", "fine-tuning", "adapters", "peft"),
    ),
    Document(
        doc_id="doc_qlora",
        title="QLoRA: 4-Bit NormalFloat Fine-Tuning on Single GPUs",
        body=(
            "QLoRA backpropagates gradients through a frozen 4-bit NF4 quantized base model into "
            "bfloat16 LoRA adapters using double quantization and paged optimizers."
        ),
        tags=("qlora", "nf4", "fine-tuning", "gpu"),
    ),
    Document(
        doc_id="doc_hnsw",
        title="HNSW: Hierarchical Navigable Small World Graphs",
        body=(
            "HNSW builds a multi-layer proximity graph where upper layers perform logarithmic greedy "
            "routing and layer 0 executes beam search for high-recall approximate nearest neighbor search."
        ),
        tags=("hnsw", "ann", "vector-search", "graph"),
    ),
    Document(
        doc_id="doc_bm25",
        title="Okapi BM25 Inverted Index Ranking",
        body=(
            "BM25 scores documents via term frequency saturation (k1) and document length normalization (b) "
            "over an inverted posting list, excelling on exact identifiers and rare keywords."
        ),
        tags=("bm25", "inverted-index", "lexical", "search"),
    ),
    Document(
        doc_id="doc_rrf",
        title="Reciprocal Rank Fusion (RRF) for Hybrid Retrieval",
        body=(
            "Reciprocal Rank Fusion merges heterogeneous lexical and dense rankings using 1 / (k + rank), "
            "requiring no score calibration while improving top-k recall."
        ),
        tags=("rrf", "hybrid-search", "fusion", "rag"),
    ),
    Document(
        doc_id="doc_reranker",
        title="Two-Stage Retrieval and Cross-Signal Reranking",
        body=(
            "First-stage retrieval gathers a broad candidate pool while a second-stage reranker scores "
            "fine-grained query-document interactions, title overlap, and exact phrase matches."
        ),
        tags=("reranker", "hybrid-search", "precision", "ndcg"),
    ),
    Document(
        doc_id="doc_raft",
        title="Raft Distributed Consensus Protocol",
        body=(
            "Raft achieves fault-tolerant replicated state machines via leader election, randomized "
            "election timeouts, log replication, and majority quorum commits."
        ),
        tags=("raft", "consensus", "distributed-systems"),
    ),
    Document(
        doc_id="doc_lsm",
        title="LSM-Tree Write-Optimized Storage Engines",
        body=(
            "Log-Structured Merge-Trees buffer writes in an in-memory memtable backed by a write-ahead log, "
            "flushing immutable SSTables to disk and merging them via background compaction."
        ),
        tags=("lsm", "storage", "wal", "sstables", "database"),
    ),
    Document(
        doc_id="doc_btree",
        title="B+Tree Page-Indexed Relational Storage",
        body=(
            "B+Trees maintain balanced high-fanout internal nodes and linked leaf pages on disk for "
            "predictable O(log N) point lookups and efficient range scans in SQL databases."
        ),
        tags=("btree", "database", "index", "sql"),
    ),
    Document(
        doc_id="doc_ast_slicing",
        title="AST Context Slicing for Automated Debugging",
        body=(
            "Parsing Python files into an Abstract Syntax Tree extracts only enclosing functions and "
            "1-hop callees for failing stack frames, slashing LLM prompt token usage."
        ),
        tags=("ast", "debugging", "static-analysis", "python"),
    ),
    Document(
        doc_id="doc_text2sql_eval",
        title="Execution-Verified SQLite Text-to-SQL Evaluation",
        body=(
            "Executing generated SQL queries against seeded SQLite databases verifies semantic correctness "
            "beyond string matching and exposes schema hallucinations and wrong aggregations."
        ),
        tags=("sql", "sqlite", "evaluation", "llm-evals"),
    ),
    Document(
        doc_id="doc_bpe",
        title="Byte-Level Byte-Pair Encoding (BPE) Tokenization",
        body=(
            "Byte-level BPE starts from 256 raw UTF-8 bytes and iteratively merges the most frequent "
            "adjacent token pairs, guaranteeing zero out-of-vocabulary failures."
        ),
        tags=("bpe", "tokenizer", "nlp", "utf8"),
    ),
    Document(
        doc_id="doc_speculative",
        title="Speculative Decoding with Draft and Target Models",
        body=(
            "Speculative decoding uses a tiny draft model to propose multiple tokens that a larger "
            "target model verifies in one parallel forward pass, accelerating exact lossless sampling."
        ),
        tags=("speculative-decoding", "inference", "latency"),
    ),
    Document(
        doc_id="doc_swiglu",
        title="SwiGLU Gated Feed-Forward Networks",
        body=(
            "SwiGLU replaces standard ReLU MLPs with SiLU(x W_gate) * (x W_up) W_down, consistently "
            "improving perplexity in modern Llama and Qwen Transformer architectures."
        ),
        tags=("swiglu", "transformer", "ffn"),
    ),
    Document(
        doc_id="doc_safetensors",
        title="Safetensors Zero-Copy Binary Weight Format",
        body=(
            "Safetensors stores a length-prefixed JSON header of tensor shapes and byte offsets followed "
            "by raw contiguous buffers, eliminating pickle arbitrary code execution risks."
        ),
        tags=("safetensors", "serialization", "weights"),
    ),
    Document(
        doc_id="doc_nucleus",
        title="Top-k and Top-p (Nucleus) Sampling",
        body=(
            "Nucleus sampling truncates the next-token probability distribution to the smallest prefix "
            "whose cumulative probability exceeds p, balancing fluency and diversity."
        ),
        tags=("sampling", "top-p", "top-k", "generation"),
    ),
    Document(
        doc_id="doc_mapreduce",
        title="MapReduce Parallel Batch Data Processing",
        body=(
            "MapReduce partitions large datasets across commodity clusters using user-defined Map and "
            "Reduce functions with automatic shuffle, fault tolerance, and straggler backup tasks."
        ),
        tags=("mapreduce", "distributed-systems", "batch"),
    ),
    Document(
        doc_id="doc_git_diff",
        title="Git Diff Correlation for Regression Triage",
        body=(
            "Mapping failing test stack frames against uncommitted git diff hunks pinpoints recent "
            "code edits responsible for regressions before running expensive LLM synthesis."
        ),
        tags=("git", "diff", "debugging", "triage"),
    ),
]


EVAL_QUERIES: list[RelevanceQuery] = [
    RelevanceQuery(
        query_id="q01",
        query="avoid quadratic recomputation during autoregressive token generation",
        query_type="semantic",
        relevance={"doc_kv_cache": 2, "doc_gqa": 1, "doc_speculative": 1},
    ),
    RelevanceQuery(
        query_id="q02",
        query="Okapi BM25 k1 b inverted posting list",
        query_type="lexical",
        relevance={"doc_bm25": 2, "doc_rrf": 1},
    ),
    RelevanceQuery(
        query_id="q03",
        query="shrink model weights to fit in limited VRAM with 4-bit packing",
        query_type="hybrid",
        relevance={"doc_int4_quant": 2, "doc_qlora": 1, "doc_int8_quant": 1},
    ),
    RelevanceQuery(
        query_id="q04",
        query="multi-layer proximity graph approximate nearest neighbor beam search",
        query_type="hybrid",
        relevance={"doc_hnsw": 2},
    ),
    RelevanceQuery(
        query_id="q05",
        query="freeze pretrained W0 and train low-rank adapters A and B",
        query_type="lexical",
        relevance={"doc_lora": 2, "doc_qlora": 1},
    ),
    RelevanceQuery(
        query_id="q06",
        query="combine lexical and dense rankings without score calibration",
        query_type="semantic",
        relevance={"doc_rrf": 2, "doc_reranker": 1},
    ),
    RelevanceQuery(
        query_id="q07",
        query="GPU SRAM tiling to avoid materializing attention matrix in HBM",
        query_type="hybrid",
        relevance={"doc_flash_attn": 2},
    ),
    RelevanceQuery(
        query_id="q08",
        query="leader election quorum replicated state machine consensus",
        query_type="lexical",
        relevance={"doc_raft": 2},
    ),
    RelevanceQuery(
        query_id="q09",
        query="write-ahead log memtable immutable SSTables background compaction",
        query_type="lexical",
        relevance={"doc_lsm": 2, "doc_btree": 1},
    ),
    RelevanceQuery(
        query_id="q10",
        query="verify generated SQL queries against SQLite databases",
        query_type="hybrid",
        relevance={"doc_text2sql_eval": 2},
    ),
    RelevanceQuery(
        query_id="q11",
        query="slice enclosing Python functions from stack frames using AST",
        query_type="hybrid",
        relevance={"doc_ast_slicing": 2, "doc_git_diff": 1},
    ),
    RelevanceQuery(
        query_id="q12",
        query="safe binary tensor format without pickle execution risk",
        query_type="semantic",
        relevance={"doc_safetensors": 2},
    ),
]
