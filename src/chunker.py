"""Chunking com janela deslizante e rotulagem de arquetipos (ANCHORS de producao)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.embeddings import LocalEmbeddingEngine


def classify_archetypes(
    title_embeddings: np.ndarray,
    embedder: LocalEmbeddingEngine,
    archetype_anchors: dict[str, str],
) -> tuple[list[str], list[float]]:
    names = list(archetype_anchors.keys())
    anchor_texts = [archetype_anchors[k] for k in names]
    anchor_vecs, _ = embedder.encode(anchor_texts, desc="Encoding archetype anchors")

    # Produto escalar de vetores L2-normalizados = similaridade de cosseno
    sims = title_embeddings @ anchor_vecs.T
    best_idx = np.argmax(sims, axis=1)
    best_scores = sims[np.arange(len(title_embeddings)), best_idx]

    labels = [names[int(i)] for i in best_idx]
    scores = [float(s) for s in best_scores]
    return labels, scores


def build_sliding_window_chunks(
    corpus_df: pd.DataFrame,
    chunk_size_words: int,
    overlap_words: int,
    max_chunks_per_video: int,
    encoder_max_tokens: int = 128,
) -> pd.DataFrame:
    if overlap_words >= chunk_size_words:
        raise ValueError("overlap_words deve ser menor que chunk_size_words.")

    step = chunk_size_words - overlap_words
    records: list[dict[str, Any]] = []

    for row in corpus_df.itertuples(index=False):
        words = str(row.text_clean).split()
        if not words:
            continue
        chunk_idx = 0
        for start in range(0, len(words), step):
            if chunk_idx >= max_chunks_per_video:
                break
            window = words[start : start + chunk_size_words]
            if chunk_idx > 0 and len(window) < max(16, overlap_words):
                break
            chunk_text = " ".join(window)
            # Estimativa conservadora: ~1.35 subword tokens por palavra em XLM-RoBERTa (PT/EN)
            est_tokens = int(round(len(window) * 1.35))
            records.append(
                {
                    "chunk_id": f"{row.video_id}_c{chunk_size_words}_{chunk_idx}",
                    "video_id": row.video_id,
                    "title_clean": row.title_clean,
                    "channel_id": row.channel_id,
                    "channel": row.channel,
                    "language": row.language,
                    "archetype": row.archetype,
                    "chunk_idx": chunk_idx,
                    "chunk_word_count": len(window),
                    "est_subword_tokens": est_tokens,
                    "likely_truncated": bool(est_tokens > encoder_max_tokens),
                    "chunk_text": chunk_text,
                }
            )
            chunk_idx += 1
            if start + chunk_size_words >= len(words):
                break

    return pd.DataFrame(records)
