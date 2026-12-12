"""Fase 2: download, filtragem anti-leakage, rotulagem ANCHORS, chunking e embeddings."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.chunker import build_sliding_window_chunks, classify_archetypes
from src.data_loader import build_disjoint_splits, download_pleias_shard, load_and_filter_videos, save_json
from src.embeddings import LocalEmbeddingEngine


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepara dataset, chunks e embeddings da Fase 2.")
    parser.add_argument("--force", action="store_true", help="Recomputa artefatos ja existentes em disco.")
    args = parser.parse_args()

    load_dotenv(REPO_ROOT / ".env")
    with open(REPO_ROOT / "config" / "experiment_config.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    proc_dir = REPO_ROOT / cfg["dataset"]["processed_dir"]
    res_dir = REPO_ROOT / cfg["dataset"]["results_dir"]
    proc_dir.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)

    print("=== [1/4] Download & Filtragem Anti-Leakage (PleIAs/YouTube-Commons) ===")
    parquet_path = download_pleias_shard(cfg, REPO_ROOT)
    print(f"Shard local: {parquet_path}")
    filtered_df, filter_stats = load_and_filter_videos(parquet_path, cfg)
    corpus_df, test_ret_df, test_gen_df, split_stats = build_disjoint_splits(filtered_df, cfg)
    print(f"Split concluido | Corpus: {len(corpus_df)} | Test-Ret: {len(test_ret_df)} | Test-Gen: {len(test_gen_df)}")
    print(f"Idiomas Corpus: {split_stats['corpus_language_counts']} | Test-Ret: {split_stats['test_retrieval_language_counts']}")

    print("\n=== [2/4] Carregando FastEmbed ONNX & Codificando Titulos (Title-Only + ANCHORS) ===")
    embedder = LocalEmbeddingEngine(cfg, REPO_ROOT)
    print(f"Embedder carregado em {embedder.load_time_sec:.2f}s (local_files_only={embedder.local_files_only})")

    title_emb_path = proc_dir / "embeddings_title_only.npy"
    if title_emb_path.exists() and not args.force:
        title_embs = np.load(title_emb_path)
        title_stats = {"count": int(len(title_embs)), "elapsed_sec": 0.0, "docs_per_sec": 0.0, "cached": True}
    else:
        title_embs, title_stats = embedder.encode(corpus_df["title_clean"].tolist(), desc="Corpus Titles")
        np.save(title_emb_path, title_embs)

    archetypes, arch_scores = classify_archetypes(title_embs, embedder, cfg["archetype_anchors"])
    corpus_df["archetype"] = archetypes
    corpus_df["archetype_score"] = arch_scores

    corpus_df.to_parquet(proc_dir / "corpus_videos.parquet", index=False)
    test_ret_df.to_parquet(proc_dir / "test_retrieval_videos.parquet", index=False)
    test_gen_df.to_parquet(proc_dir / "test_generation_videos.parquet", index=False)
    print(f"Arquetipos no corpus: {corpus_df['archetype'].value_counts().to_dict()}")

    print("\n=== [3/4] Codificando Queries de Teste (Transcricao[:1000] e Titulo Real) ===")
    q_max_chars = int(cfg["chunking"]["query_max_chars"])
    q_trans_texts = [t[:q_max_chars].strip() for t in test_ret_df["text_clean"].tolist()]
    q_title_texts = test_ret_df["title_clean"].tolist()

    q_trans_path = proc_dir / "embeddings_queries_transcript.npy"
    q_title_path = proc_dir / "embeddings_queries_title.npy"
    if q_trans_path.exists() and q_title_path.exists() and not args.force:
        q_trans_stats = {"cached": True}
        q_title_stats = {"cached": True}
    else:
        q_trans_embs, q_trans_stats = embedder.encode(q_trans_texts, desc="Query Transcripts")
        q_title_embs, q_title_stats = embedder.encode(q_title_texts, desc="Query Ground-Truth Titles")
        np.save(q_trans_path, q_trans_embs)
        np.save(q_title_path, q_title_embs)

    print("\n=== [4/4] Chunking Deslizante (64w vs 160w) & Embeddings de Chunks ===")
    chunk_metrics: dict[str, dict] = {}
    for csize in cfg["chunking"]["chunk_sizes_words"]:
        csize = int(csize)
        overlap = int(cfg["chunking"]["overlap_words_by_size"][csize])
        max_c = int(cfg["chunking"]["max_chunks_by_size"][csize])
        chunks_df = build_sliding_window_chunks(
            corpus_df,
            chunk_size_words=csize,
            overlap_words=overlap,
            max_chunks_per_video=max_c,
            encoder_max_tokens=int(cfg["chunking"]["encoder_max_tokens"]),
        )
        chunks_path = proc_dir / f"chunks_{csize}.parquet"
        chunks_df.to_parquet(chunks_path, index=False)

        emb_path = proc_dir / f"embeddings_chunks_{csize}.npy"
        if emb_path.exists() and not args.force:
            c_stats = {"count": int(len(chunks_df)), "cached": True}
        else:
            c_embs, c_stats = embedder.encode(chunks_df["chunk_text"].tolist(), desc=f"Chunks {csize}w")
            np.save(emb_path, c_embs)

        trunc_rate = float(chunks_df["likely_truncated"].mean()) * 100.0
        chunk_metrics[f"chunks_{csize}"] = {
            "chunk_size_words": csize,
            "overlap_words": overlap,
            "max_chunks_per_video": max_c,
            "total_chunks": int(len(chunks_df)),
            "avg_chunks_per_video": round(len(chunks_df) / max(len(corpus_df), 1), 2),
            "likely_truncated_pct": round(trunc_rate, 2),
            "encoding_stats": c_stats,
        }
        print(f"Chunks-{csize}: {len(chunks_df)} chunks | Truncamento estimado (>128 tok): {trunc_rate:.1f}% | {c_stats}")

    summary = {
        "filter_stats": filter_stats,
        "split_stats": split_stats,
        "archetype_counts": {k: int(v) for k, v in corpus_df["archetype"].value_counts().to_dict().items()},
        "title_encoding_stats": title_stats,
        "query_transcript_encoding_stats": q_trans_stats,
        "query_title_encoding_stats": q_title_stats,
        "chunk_metrics": chunk_metrics,
    }
    save_json(summary, res_dir / "phase2_preparation_metrics.json")
    print(f"\nFase 2 concluida! Metricas salvas em: {res_dir / 'phase2_preparation_metrics.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
