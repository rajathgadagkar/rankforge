"""Hierarchical Navigable Small World (HNSW) vector index implemented from scratch."""

from __future__ import annotations

import heapq
import math

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float32]


def _l2_normalize(vec: FloatArray) -> FloatArray:
    norm = float(np.linalg.norm(vec))
    if norm <= 1e-12:
        return vec.astype(np.float32, copy=True)
    return np.asarray(vec / np.float32(norm), dtype=np.float32)


class BruteForceIndex:
    """Exact cosine-similarity brute-force baseline for HNSW recall verification."""

    def __init__(self) -> None:
        self.doc_ids: list[str] = []
        self._vectors: list[FloatArray] = []
        self._matrix: FloatArray | None = None

    def add(self, doc_id: str, vector: FloatArray) -> None:
        self.doc_ids.append(doc_id)
        self._vectors.append(_l2_normalize(vector))
        self._matrix = None

    def search(self, query_vec: FloatArray, top_k: int = 10) -> list[tuple[str, float]]:
        if not self.doc_ids:
            return []
        if self._matrix is None:
            self._matrix = np.vstack(self._vectors).astype(np.float32)
        q = _l2_normalize(query_vec)
        sims = self._matrix @ q
        k = min(top_k, len(self.doc_ids))
        idx = np.argsort(-sims)[:k]
        return [(self.doc_ids[int(i)], float(sims[int(i)])) for i in idx]


class HNSWIndex:
    """Multi-layer HNSW graph for approximate nearest neighbor cosine search.

    Based on Malkov & Yashunin (2018):
    - Upper layers provide logarithmic-hop greedy navigation.
    - Layer 0 maintains denser bidirectional neighborhoods (`m_max0 = 2 * m`).
    - Search uses a bounded priority-queue beam (`ef_search`).
    """

    def __init__(
        self,
        m: int = 12,
        ef_construction: int = 64,
        ef_search: int = 48,
        seed: int = 42,
    ) -> None:
        if m < 2:
            raise ValueError("m must be at least 2.")
        self.m = m
        self.m_max = m
        self.m_max0 = 2 * m
        self.ef_construction = ef_construction
        self.ef_search = ef_search
        self._ml = 1.0 / math.log(m)
        self._rng = np.random.default_rng(seed)

        self.doc_ids: list[str] = []
        self.vectors: list[FloatArray] = []
        # layers[level][node_id] = list of neighbor node_ids
        self.layers: list[dict[int, list[int]]] = []
        self.entry_point: int | None = None
        self.max_level: int = -1

    def _distance(self, a: FloatArray, b: FloatArray) -> float:
        # Cosine distance in [0, 2] for unit-normalized vectors
        return float(1.0 - float(np.dot(a, b)))

    def _sample_level(self) -> int:
        u = max(float(self._rng.random()), 1e-12)
        return int(math.floor(-math.log(u) * self._ml))

    def _search_layer_greedy(self, query: FloatArray, entry: int, level: int) -> int:
        """Greedy descent on upper layer `level` to find the local minimum."""
        curr = entry
        curr_dist = self._distance(query, self.vectors[curr])
        while True:
            improved = False
            for nb in self.layers[level].get(curr, ()):
                d = self._distance(query, self.vectors[nb])
                if d < curr_dist:
                    curr = nb
                    curr_dist = d
                    improved = True
            if not improved:
                break
        return curr

    def _search_layer_beam(
        self,
        query: FloatArray,
        entry: int,
        ef: int,
        level: int,
    ) -> list[tuple[float, int]]:
        """Beam search on `level` returning up to `ef` closest (distance, node_id) pairs."""
        entry_dist = self._distance(query, self.vectors[entry])
        visited: set[int] = {entry}
        # Min-heap of candidates to explore: (dist, node_id)
        candidates: list[tuple[float, int]] = [(entry_dist, entry)]
        # Max-heap of best results found so far: (-dist, node_id)
        best: list[tuple[float, int]] = [(-entry_dist, entry)]

        while candidates:
            c_dist, c_node = heapq.heappop(candidates)
            worst_best_dist = -best[0][0]
            if c_dist > worst_best_dist and len(best) >= ef:
                break

            for nb in self.layers[level].get(c_node, ()):
                if nb in visited:
                    continue
                visited.add(nb)
                d = self._distance(query, self.vectors[nb])
                if len(best) < ef or d < -best[0][0]:
                    heapq.heappush(candidates, (d, nb))
                    heapq.heappush(best, (-d, nb))
                    if len(best) > ef:
                        heapq.heappop(best)

        result = [(-neg_d, node_id) for neg_d, node_id in best]
        result.sort(key=lambda pair: pair[0])
        return result

    def add(self, doc_id: str, vector: FloatArray) -> None:
        """Insert a document vector into the multi-layer HNSW graph."""
        vec = _l2_normalize(vector)
        node_id = len(self.doc_ids)
        self.doc_ids.append(doc_id)
        self.vectors.append(vec)

        level = self._sample_level()
        while len(self.layers) <= level:
            self.layers.append({})
        for lv in range(level + 1):
            self.layers[lv][node_id] = []

        if self.entry_point is None:
            self.entry_point = node_id
            self.max_level = level
            return

        curr = self.entry_point
        # 1. Greedy descent from top layer down to level + 1
        for lv in range(self.max_level, level, -1):
            curr = self._search_layer_greedy(vec, curr, lv)

        # 2. Beam search and bidirectional linking from min(level, max_level) down to 0
        top_insert = min(level, self.max_level)
        for lv in range(top_insert, -1, -1):
            candidates = self._search_layer_beam(vec, curr, self.ef_construction, lv)
            max_conn = self.m_max0 if lv == 0 else self.m_max
            neighbors = [nid for _, nid in candidates[:max_conn] if nid != node_id]
            self.layers[lv][node_id] = neighbors

            for nb in neighbors:
                nb_conns = self.layers[lv].setdefault(nb, [])
                if node_id not in nb_conns:
                    nb_conns.append(node_id)
                if len(nb_conns) > max_conn:
                    nb_vec = self.vectors[nb]
                    nb_conns.sort(key=lambda other: self._distance(nb_vec, self.vectors[other]))
                    del nb_conns[max_conn:]

            if candidates:
                curr = candidates[0][1]

        if level > self.max_level:
            self.max_level = level
            self.entry_point = node_id

    def search(
        self,
        query_vec: FloatArray,
        top_k: int = 10,
        ef_search: int | None = None,
    ) -> list[tuple[str, float]]:
        """Search the HNSW graph and return top_k (doc_id, cosine_similarity) pairs."""
        if self.entry_point is None:
            return []

        q = _l2_normalize(query_vec)
        curr = self.entry_point
        for lv in range(self.max_level, 0, -1):
            curr = self._search_layer_greedy(q, curr, lv)

        ef = max(ef_search or self.ef_search, top_k)
        results = self._search_layer_beam(q, curr, ef, level=0)
        return [(self.doc_ids[nid], float(1.0 - dist)) for dist, nid in results[:top_k]]

    @property
    def num_nodes(self) -> int:
        return len(self.doc_ids)

    @property
    def num_layers(self) -> int:
        return len(self.layers)
