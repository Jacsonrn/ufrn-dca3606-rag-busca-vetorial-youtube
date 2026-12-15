"""Indices vetoriais FAISS (FLAT, IVF, HNSW), BM25, RRF, MMR e diversidade de arquetipos."""

from __future__ import annotations

import re
import time
from typing import Any

import faiss
import numpy as np
from rank_bm25 import BM25Okapi

TOKEN_RE = re.compile(r"\w+", flags=re.UNICODE)


def tokenize_bm25(text: str) -> list[str]:
    return TOKEN_RE.findall(str(text).lower())


class FaissVectorIndex:
    """Wrapper unificado para IndexFlatIP, IndexIVFFlat e IndexHNSWFlat (Produto Interno)."""

    def __init__(
        self,
        index_type: str,
        dim: int,
        nlist: int = 16,
        nprobe: int = 8,
        hnsw_m: int = 16,
        ef_construction: int = 100,
        ef_search: int = 32,
    ) -> None:
        self.index_type = index_type.upper()
        self.dim = int(dim)
        self.nlist = int(nlist)
        self.nprobe = int(nprobe)
        self.hnsw_m = int(hnsw_m)
        self.ef_construction = int(ef_construction)
        self.ef_search = int(ef_search)
        self.index: faiss.Index | None = None
        self.build_time_ms: float = 0.0
        self.memory_bytes: int = 0

    def build(self, vectors: np.ndarray) -> None:
        vecs = np.ascontiguousarray(vectors, dtype=np.float32)
        t0 = time.perf_counter()

        if self.index_type == "FLAT":
            idx = faiss.IndexFlatIP(self.dim)
            idx.add(vecs)
        elif self.index_type == "IVF":
            quantizer = faiss.IndexFlatIP(self.dim)
            nlist_eff = min(self.nlist, max(1, len(vecs) // 10))
            idx = faiss.IndexIVFFlat(quantizer, self.dim, nlist_eff, faiss.METRIC_INNER_PRODUCT)
            idx.train(vecs)
            idx.add(vecs)
            idx.nprobe = min(self.nprobe, nlist_eff)
        elif self.index_type == "HNSW":
            idx = faiss.IndexHNSWFlat(self.dim, self.hnsw_m, faiss.METRIC_INNER_PRODUCT)
            idx.hnsw.efConstruction = self.ef_construction
            idx.hnsw.efSearch = self.ef_search
            idx.add(vecs)
        else:
            raise ValueError(f"Tipo de indice FAISS desconhecido: {self.index_type}")

        self.build_time_ms = (time.perf_counter() - t0) * 1000.0
        self.index = idx
        self.memory_bytes = int(faiss.serialize_index(idx).nbytes)

    def search_single(self, query_vec: np.ndarray, top_k: int) -> tuple[np.ndarray, np.ndarray]:
        if self.index is None:
            raise RuntimeError("Indice FAISS nao construido.")
        q = np.ascontiguousarray(query_vec.reshape(1, -1), dtype=np.float32)
        scores, indices = self.index.search(q, int(top_k))
        return indices[0], scores[0]

    def search_batch(self, query_vecs: np.ndarray, top_k: int) -> tuple[np.ndarray, np.ndarray]:
        if self.index is None:
            raise RuntimeError("Indice FAISS nao construido.")
        q = np.ascontiguousarray(query_vecs, dtype=np.float32)
        scores, indices = self.index.search(q, int(top_k))
        return indices, scores

    def benchmark_latency(
        self, query_vecs: np.ndarray, top_k: int, repeats: int = 20
    ) -> dict[str, float]:
        if self.index is None:
            raise RuntimeError("Indice FAISS nao construido.")
        q_arr = np.ascontiguousarray(query_vecs, dtype=np.float32)
        for i in range(min(10, len(q_arr))):
            self.index.search(q_arr[i : i + 1], int(top_k))

        latencies_ms: list[float] = []
        for _ in range(repeats):
            for i in range(len(q_arr)):
                t0 = time.perf_counter()
                self.index.search(q_arr[i : i + 1], int(top_k))
                latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        arr = np.array(latencies_ms, dtype=np.float64)
        mean_ms = float(arr.mean())
        return {
            "latency_p50_ms": round(float(np.percentile(arr, 50)), 4),
            "latency_p95_ms": round(float(np.percentile(arr, 95)), 4),
            "latency_mean_ms": round(mean_ms, 4),
            "qps": round(1000.0 / max(mean_ms, 1e-9), 1),
        }


class BM25LexicalIndex:
    """Indice lexico BM25Okapi para busca hibrida com RRF."""

    def __init__(self, texts: list[str]) -> None:
        self.tokenized = [tokenize_bm25(t) for t in texts]
        self.bm25 = BM25Okapi(self.tokenized)

    def search(self, query_text: str, top_k: int) -> tuple[list[int], list[float]]:
        tokens = tokenize_bm25(query_text)
        scores = self.bm25.get_scores(tokens)
        top_idx = np.argsort(scores)[::-1][:top_k]
        return [int(i) for i in top_idx], [float(scores[i]) for i in top_idx]


def reciprocal_rank_fusion(
    dense_ids: list[int], lexical_ids: list[int], rrf_k: int = 60
) -> list[tuple[int, float]]:
    scores: dict[int, float] = {}
    for rank, doc_id in enumerate(dense_ids, start=1):
        if doc_id < 0:
            continue
        scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (rrf_k + rank)
    for rank, doc_id in enumerate(lexical_ids, start=1):
        if doc_id < 0:
            continue
        scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (rrf_k + rank)
    return sorted(scores.items(), key=lambda x: x[1], reverse=True)


def aggregate_to_parent_videos(
    doc_indices: list[int],
    doc_scores: list[float],
    doc_video_ids: list[str],
) -> list[tuple[str, float]]:
    best_by_video: dict[str, float] = {}
    for idx, score in zip(doc_indices, doc_scores):
        if idx < 0 or idx >= len(doc_video_ids):
            continue
        vid = doc_video_ids[idx]
        if vid not in best_by_video or score > best_by_video[vid]:
            best_by_video[vid] = float(score)
    return sorted(best_by_video.items(), key=lambda x: x[1], reverse=True)


def mmr_rerank(
    query_vec: np.ndarray,
    candidate_ids: list[Any],
    candidate_vecs: np.ndarray,
    top_k: int = 5,
    lambda_mult: float = 0.7,
) -> list[Any]:
    if len(candidate_ids) <= top_k:
        return list(candidate_ids)

    q_sims = candidate_vecs @ query_vec.astype(np.float32)
    doc_sims = candidate_vecs @ candidate_vecs.T

    selected_pos: list[int] = [int(np.argmax(q_sims))]
    remaining = set(range(len(candidate_ids))) - set(selected_pos)

    while len(selected_pos) < top_k and remaining:
        best_pos = -1
        best_score = -1e9
        for pos in remaining:
            rel = float(q_sims[pos])
            red = max(float(doc_sims[pos, s]) for s in selected_pos)
            mmr_score = lambda_mult * rel - (1.0 - lambda_mult) * red
            if mmr_score > best_score:
                best_score = mmr_score
                best_pos = pos
        selected_pos.append(best_pos)
        remaining.remove(best_pos)

    return [candidate_ids[p] for p in selected_pos]


def archetype_diverse_select(
    candidate_video_ids: list[str],
    video_to_archetype: dict[str, str],
    top_k: int = 5,
) -> list[str]:
    selected: list[str] = []
    seen_arch: set[str] = set()
    for vid in candidate_video_ids:
        arch = video_to_archetype.get(vid, "unknown")
        if arch not in seen_arch:
            selected.append(vid)
            seen_arch.add(arch)
            if len(selected) == top_k:
                return selected
    for vid in candidate_video_ids:
        if vid not in selected:
            selected.append(vid)
            if len(selected) == top_k:
                break
    return selected
