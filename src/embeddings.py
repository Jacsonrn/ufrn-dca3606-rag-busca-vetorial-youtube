"""Wrapper local para extracao de embeddings L2-normalizados via FastEmbed ONNX."""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from fastembed import TextEmbedding
from tqdm import tqdm

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


class LocalEmbeddingEngine:
    def __init__(self, cfg: dict[str, Any], repo_root: Path, threads: int = 4) -> None:
        emb_cfg = cfg["embeddings"]
        self.model_name: str = emb_cfg["model_name"]
        self.dimension: int = int(emb_cfg["dimension"])
        self.batch_size: int = int(emb_cfg["batch_size"])
        self.normalize_l2: bool = bool(emb_cfg["normalize_l2"])

        env_cache = os.environ.get("FASTEMBED_CACHE_DIR", "").strip()
        if env_cache and Path(env_cache).is_dir():
            self.cache_dir = Path(env_cache)
            self.local_files_only = True
        else:
            self.cache_dir = repo_root / emb_cfg["fallback_cache_dir"]
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            self.local_files_only = False

        t0 = time.perf_counter()
        self.model = TextEmbedding(
            model_name=self.model_name,
            cache_dir=str(self.cache_dir),
            threads=threads,
            local_files_only=self.local_files_only,
        )
        self.load_time_sec = time.perf_counter() - t0

    def encode(self, texts: Sequence[str], desc: str = "Encoding") -> tuple[np.ndarray, dict[str, float]]:
        items = [str(t) for t in texts]
        if not items:
            return np.zeros((0, self.dimension), dtype=np.float32), {"count": 0, "elapsed_sec": 0.0, "docs_per_sec": 0.0}

        t0 = time.perf_counter()
        vectors: list[np.ndarray] = []
        for start in tqdm(range(0, len(items), self.batch_size), desc=desc, unit="batch"):
            batch = items[start : start + self.batch_size]
            batch_vecs = list(self.model.embed(batch, batch_size=self.batch_size))
            vectors.extend(batch_vecs)

        mat = np.asarray(vectors, dtype=np.float32)
        if mat.ndim != 2 or mat.shape[1] != self.dimension:
            raise ValueError(f"Shape inesperado de embeddings: {mat.shape} (esperado N x {self.dimension})")

        if self.normalize_l2:
            norms = np.linalg.norm(mat, axis=1, keepdims=True)
            mat = mat / np.maximum(norms, 1e-12)

        elapsed = time.perf_counter() - t0
        stats = {
            "count": int(len(items)),
            "elapsed_sec": round(elapsed, 3),
            "docs_per_sec": round(len(items) / max(elapsed, 1e-9), 3),
        }
        return mat.astype(np.float32), stats
