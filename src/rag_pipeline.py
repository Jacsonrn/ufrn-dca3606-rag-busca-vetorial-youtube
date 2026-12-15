"""Pipeline RAG com 4 ablacoes controladas: Zero-Shot, Dense RAG, Hybrid+MMR e Full 5-Archetypes."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.vector_index import (
    BM25LexicalIndex,
    FaissVectorIndex,
    aggregate_to_parent_videos,
    archetype_diverse_select,
    mmr_rerank,
    reciprocal_rank_fusion,
)

ARCHETYPE_KEYS = [
    "curiosidade_revelacao",
    "aviso_consequencia",
    "validacao_dor",
    "gancho_social",
    "curto_cortante",
]

SYSTEM_BASE = (
    "You are an expert YouTube title copywriter. Generate high-CTR, faithful titles "
    "based strictly on the provided video transcript. Always return ONLY valid JSON "
    "without any extra text or markdown."
)


class TitleRAGPipeline:
    """Constroi recuperadores e prompts para as 4 ablacoes do Experimento 3."""

    def __init__(self, cfg: dict[str, Any], repo_root: Path) -> None:
        self.cfg = cfg
        proc_dir = repo_root / cfg["dataset"]["processed_dir"]
        self.corpus_df = pd.read_parquet(proc_dir / "corpus_videos.parquet")
        self.chunks_64_df = pd.read_parquet(proc_dir / "chunks_64.parquet")
        self.title_embs = np.load(proc_dir / "embeddings_title_only.npy")
        self.chunks_64_embs = np.load(proc_dir / "embeddings_chunks_64.npy")

        dim = int(cfg["embeddings"]["dimension"])
        self.top_k = int(cfg["retrieval"]["top_k"])
        self.pool_k = int(cfg["retrieval"]["candidate_pool_k"])
        self.rrf_k = int(cfg["retrieval"]["rrf_k"])
        self.mmr_lambda = float(cfg["retrieval"]["mmr_lambda"])

        self.vid_to_row = {v: i for i, v in enumerate(self.corpus_df["video_id"].tolist())}
        self.vid_to_title = dict(zip(self.corpus_df["video_id"], self.corpus_df["title_clean"]))
        self.vid_to_arch = dict(zip(self.corpus_df["video_id"], self.corpus_df["archetype"]))

        self.idx_title = FaissVectorIndex("FLAT", dim=dim)
        self.idx_title.build(self.title_embs)

        self.idx_c64 = FaissVectorIndex("FLAT", dim=dim)
        self.idx_c64.build(self.chunks_64_embs)
        self.bm25_c64 = BM25LexicalIndex(self.chunks_64_df["chunk_text"].tolist())
        self.c64_vids = self.chunks_64_df["video_id"].tolist()
        self.title_vids = self.corpus_df["video_id"].tolist()

    def retrieve_references(
        self, ablation: str, query_vec: np.ndarray, query_text_short: str
    ) -> list[dict[str, str]]:
        if ablation == "zero_shot":
            return []

        if ablation == "dense_rag":
            d_i, d_s = self.idx_title.search_single(query_vec, self.pool_k)
            agg = aggregate_to_parent_videos(d_i.tolist(), d_s.tolist(), self.title_vids)
            vids = [v for v, _ in agg[: self.top_k]]
        elif ablation in {"hybrid_mmr", "full_5arch"}:
            d_i, _ = self.idx_c64.search_single(query_vec, self.pool_k)
            lex_i, _ = self.bm25_c64.search(query_text_short, top_k=self.pool_k)
            rrf = reciprocal_rank_fusion(d_i.tolist(), lex_i, rrf_k=self.rrf_k)
            agg = aggregate_to_parent_videos([i for i, _ in rrf], [s for _, s in rrf], self.c64_vids)
            cand_vids = [v for v, _ in agg[:15]]
            cand_vecs = np.array([self.title_embs[self.vid_to_row[v]] for v in cand_vids], dtype=np.float32)
            if ablation == "hybrid_mmr":
                vids = mmr_rerank(query_vec, cand_vids, cand_vecs, top_k=self.top_k, lambda_mult=self.mmr_lambda)
            else:
                mmr_pool = mmr_rerank(
                    query_vec, cand_vids, cand_vecs, top_k=min(12, len(cand_vids)), lambda_mult=self.mmr_lambda
                )
                vids = archetype_diverse_select(mmr_pool, self.vid_to_arch, top_k=self.top_k)
        else:
            raise ValueError(f"Ablacao desconhecida: {ablation}")

        return [
            {"video_id": v, "title": self.vid_to_title[v], "archetype": self.vid_to_arch[v]}
            for v in vids
            if v in self.vid_to_title
        ]

    def build_prompts(
        self, ablation: str, transcript_excerpt: str, refs: list[dict[str, str]]
    ) -> tuple[str, str]:
        if ablation == "full_5arch":
            ref_block = "\n".join(
                f"- [{r['archetype']}] {r['title']}" for r in refs
            )
            user_prompt = (
                f"VIDEO TRANSCRIPT EXCERPT:\n{transcript_excerpt}\n\n"
                f"REFERENCE YOUTUBE TITLES (by copywriting archetype):\n{ref_block}\n\n"
                "TASK: Generate 5 distinct YouTube titles in English faithful to the transcript, "
                "one per archetype below. Keep titles <= 60 characters (and 'curto_cortante' <= 40 characters).\n"
                "Return ONLY a valid JSON object with this exact schema:\n"
                "{\n"
                '  "curiosidade_revelacao": "...",\n'
                '  "aviso_consequencia": "...",\n'
                '  "validacao_dor": "...",\n'
                '  "gancho_social": "...",\n'
                '  "curto_cortante": "..."\n'
                "}"
            )
        else:
            ref_section = ""
            if refs:
                ref_lines = "\n".join(f"- {r['title']}" for r in refs)
                ref_section = f"\nREFERENCE YOUTUBE TITLES FOR STYLE INSPIRATION:\n{ref_lines}\n"
            user_prompt = (
                f"VIDEO TRANSCRIPT EXCERPT:\n{transcript_excerpt}\n"
                f"{ref_section}\n"
                "TASK: Generate 5 distinct, high-CTR YouTube titles in English faithful to the transcript "
                "(each <= 60 characters).\n"
                'Return ONLY a valid JSON object: {"titles": ["title 1", "title 2", "title 3", "title 4", "title 5"]}'
            )
        return SYSTEM_BASE, user_prompt
