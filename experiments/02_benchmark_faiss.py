"""Fase 3 (Parte A): Benchmark FAISS (FLAT vs IVF vs HNSW) e Ablacao de Granularidade + Hibrido/MMR."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.vector_index import (
    BM25LexicalIndex,
    FaissVectorIndex,
    aggregate_to_parent_videos,
    archetype_diverse_select,
    mmr_rerank,
    reciprocal_rank_fusion,
)


def compute_ndcg_at_k(retrieved_rels: list[float], ideal_rels: np.ndarray, k: int) -> float:
    rels = np.array(retrieved_rels[:k], dtype=np.float64)
    ideal = np.sort(ideal_rels)[::-1][:k]
    discounts = np.log2(np.arange(2, len(rels) + 2))
    dcg = float(np.sum(rels / discounts))
    idcg = float(np.sum(ideal / np.log2(np.arange(2, len(ideal) + 2))))
    return dcg / idcg if idcg > 1e-12 else 0.0


def compute_ild(vecs: np.ndarray) -> float:
    n = len(vecs)
    if n < 2:
        return 0.0
    sim_mat = vecs @ vecs.T
    upper = sim_mat[np.triu_indices(n, k=1)]
    return float(1.0 - np.mean(upper))


def evaluate_video_rankings(
    per_query_video_ids: list[list[str]],
    test_ret_df: pd.DataFrame,
    q_title_embs: np.ndarray,
    corpus_df: pd.DataFrame,
    corpus_title_embs: np.ndarray,
    top_k: int = 5,
) -> tuple[dict[str, float], dict[str, list[float]]]:
    vid_to_row = {vid: i for i, vid in enumerate(corpus_df["video_id"].tolist())}
    vid_to_ch = dict(zip(corpus_df["video_id"], corpus_df["channel_id"]))
    vid_to_arch = dict(zip(corpus_df["video_id"], corpus_df["archetype"]))
    corpus_channels = set(corpus_df["channel_id"].tolist())

    all_title_sims = q_title_embs @ corpus_title_embs.T

    mean_sims, max_sims, ndcgs, ilds, arch_counts, ch_hits = [], [], [], [], [], []
    for qi, ret_vids in enumerate(per_query_video_ids):
        ret_vids = ret_vids[:top_k]
        rows = [vid_to_row[v] for v in ret_vids if v in vid_to_row]
        if not rows:
            continue
        q_sims = all_title_sims[qi, rows]
        mean_sims.append(float(np.mean(q_sims)))
        max_sims.append(float(np.max(q_sims)))

        ideal_rels = np.clip(all_title_sims[qi], 0.0, None)
        ret_rels = [max(0.0, float(s)) for s in q_sims]
        ndcgs.append(compute_ndcg_at_k(ret_rels, ideal_rels, top_k))
        ilds.append(compute_ild(corpus_title_embs[rows]))
        arch_counts.append(float(len({vid_to_arch[v] for v in ret_vids if v in vid_to_arch})))

        q_ch = str(test_ret_df.iloc[qi]["channel_id"])
        if q_ch in corpus_channels:
            hit = 1.0 if any(vid_to_ch.get(v) == q_ch for v in ret_vids) else 0.0
            ch_hits.append(hit)

    summary = {
        "mean_title_cossim_at_5": round(float(np.mean(mean_sims)), 4),
        "max_title_cossim_at_5": round(float(np.mean(max_sims)), 4),
        "ndcg_at_5": round(float(np.mean(ndcgs)), 4),
        "same_channel_hit_at_5": round(float(np.mean(ch_hits)), 4) if ch_hits else 0.0,
        "ild_at_5": round(float(np.mean(ilds)), 4),
        "unique_archetypes_at_5": round(float(np.mean(arch_counts)), 4),
    }
    per_query = {
        "mean_title_cossim_at_5": [round(x, 6) for x in mean_sims],
        "max_title_cossim_at_5": [round(x, 6) for x in max_sims],
        "ndcg_at_5": [round(x, 6) for x in ndcgs],
        "ild_at_5": [round(x, 6) for x in ilds],
        "unique_archetypes_at_5": [round(x, 6) for x in arch_counts],
    }
    return summary, per_query


def compute_ann_fidelity(
    ann_indices: np.ndarray, flat_indices: np.ndarray, top_k: int
) -> tuple[float, float]:
    recalls, mrrs = [], []
    for ann_row, flat_row in zip(ann_indices, flat_indices):
        flat_set = set(int(x) for x in flat_row[:top_k] if x >= 0)
        ann_list = [int(x) for x in ann_row[:top_k] if x >= 0]
        recalls.append(len(flat_set.intersection(ann_list)) / max(len(flat_set), 1))
        top1_flat = int(flat_row[0])
        if top1_flat in ann_list:
            mrrs.append(1.0 / (ann_list.index(top1_flat) + 1))
        else:
            mrrs.append(0.0)
    return round(float(np.mean(recalls)), 4), round(float(np.mean(mrrs)), 4)


def main() -> int:
    with open(REPO_ROOT / "config" / "experiment_config.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    proc_dir = REPO_ROOT / cfg["dataset"]["processed_dir"]
    res_dir = REPO_ROOT / cfg["dataset"]["results_dir"]
    res_dir.mkdir(parents=True, exist_ok=True)

    corpus_df = pd.read_parquet(proc_dir / "corpus_videos.parquet")
    chunks_64_df = pd.read_parquet(proc_dir / "chunks_64.parquet")
    chunks_160_df = pd.read_parquet(proc_dir / "chunks_160.parquet")
    test_ret_df = pd.read_parquet(proc_dir / "test_retrieval_videos.parquet")

    title_embs = np.load(proc_dir / "embeddings_title_only.npy")
    chunks_64_embs = np.load(proc_dir / "embeddings_chunks_64.npy")
    chunks_160_embs = np.load(proc_dir / "embeddings_chunks_160.npy")
    q_trans_embs = np.load(proc_dir / "embeddings_queries_transcript.npy")
    q_title_embs = np.load(proc_dir / "embeddings_queries_title.npy")

    top_k = int(cfg["retrieval"]["top_k"])
    pool_k = int(cfg["retrieval"]["candidate_pool_k"])
    rrf_k = int(cfg["retrieval"]["rrf_k"])
    mmr_lambda = float(cfg["retrieval"]["mmr_lambda"])
    dim = int(cfg["embeddings"]["dimension"])

    corpora: dict[str, dict[str, Any]] = {
        "title_only": {
            "vecs": title_embs,
            "video_ids": corpus_df["video_id"].tolist(),
            "texts": corpus_df["title_clean"].tolist(),
        },
        "chunks_64": {
            "vecs": chunks_64_embs,
            "video_ids": chunks_64_df["video_id"].tolist(),
            "texts": chunks_64_df["chunk_text"].tolist(),
        },
        "chunks_160": {
            "vecs": chunks_160_embs,
            "video_ids": chunks_160_df["video_id"].tolist(),
            "texts": chunks_160_df["chunk_text"].tolist(),
        },
    }

    print("=== [Experimento 1] Benchmark FAISS: FLAT vs IVF vs HNSW ===")
    exp1_rows: list[dict[str, Any]] = []
    flat_caches: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    for cname, cdata in corpora.items():
        vecs = cdata["vecs"]
        vids = cdata["video_ids"]

        flat_idx = FaissVectorIndex("FLAT", dim=dim)
        flat_idx.build(vecs)
        flat_pool_i, flat_pool_s = flat_idx.search_batch(q_trans_embs, pool_k)
        flat_caches[cname] = (flat_pool_i, flat_pool_s)

        configs: list[dict[str, Any]] = [{"index_type": "FLAT", "label": "FLAT"}]
        for nlist in cfg["retrieval"]["faiss_indices"]["ivf"]["nlist_grid"]:
            for nprobe in cfg["retrieval"]["faiss_indices"]["ivf"]["nprobe_grid"]:
                configs.append(
                    {
                        "index_type": "IVF",
                        "nlist": int(nlist),
                        "nprobe": int(nprobe),
                        "label": f"IVF(nlist={nlist},nprobe={nprobe})",
                    }
                )
        ef_c = int(cfg["retrieval"]["faiss_indices"]["hnsw"]["ef_construction"])
        for m in cfg["retrieval"]["faiss_indices"]["hnsw"]["m_grid"]:
            for ef_s in cfg["retrieval"]["faiss_indices"]["hnsw"]["ef_search_grid"]:
                configs.append(
                    {
                        "index_type": "HNSW",
                        "hnsw_m": int(m),
                        "ef_construction": ef_c,
                        "ef_search": int(ef_s),
                        "label": f"HNSW(M={m},efS={ef_s})",
                    }
                )

        for c in configs:
            idx = FaissVectorIndex(
                index_type=c["index_type"],
                dim=dim,
                nlist=c.get("nlist", 16),
                nprobe=c.get("nprobe", 8),
                hnsw_m=c.get("hnsw_m", 16),
                ef_construction=c.get("ef_construction", 100),
                ef_search=c.get("ef_search", 32),
            )
            idx.build(vecs)
            lat = idx.benchmark_latency(q_trans_embs, top_k=pool_k, repeats=20)
            ann_i, ann_s = idx.search_batch(q_trans_embs, pool_k)
            ann_rec, ann_mrr = compute_ann_fidelity(ann_i, flat_pool_i, top_k=top_k)

            per_q_vids = [
                [v for v, _ in aggregate_to_parent_videos(ann_i[q].tolist(), ann_s[q].tolist(), vids)[:top_k]]
                for q in range(len(q_trans_embs))
            ]
            ret_metrics, _ = evaluate_video_rankings(
                per_q_vids, test_ret_df, q_title_embs, corpus_df, title_embs, top_k=top_k
            )
            exp1_rows.append(
                {
                    "corpus": cname,
                    "num_vectors": int(len(vecs)),
                    "index_config": c["label"],
                    "index_type": c["index_type"],
                    "ann_recall_at_5": ann_rec,
                    "ann_mrr_at_5": ann_mrr,
                    "build_time_ms": round(idx.build_time_ms, 3),
                    "memory_kb": round(idx.memory_bytes / 1024.0, 2),
                    **lat,
                    **ret_metrics,
                }
            )

    exp1_df = pd.DataFrame(exp1_rows)
    exp1_df.to_csv(res_dir / "exp1_faiss_benchmark.csv", index=False)
    print(exp1_df[["corpus", "index_config", "ann_recall_at_5", "latency_p50_ms", "memory_kb", "ndcg_at_5"]].to_string(index=False))

    print("\n=== [Experimento 2] Ablacao: Granularidade + Hibrido (BM25 RRF) + MMR + 5 Arquetipos ===")
    q_max_chars = int(cfg["chunking"]["query_max_chars"])
    q_texts = [t[:q_max_chars].strip() for t in test_ret_df["text_clean"].tolist()]

    bm25_title = BM25LexicalIndex(corpora["title_only"]["texts"])
    bm25_c64 = BM25LexicalIndex(corpora["chunks_64"]["texts"])

    vid_to_row = {vid: i for i, vid in enumerate(corpus_df["video_id"].tolist())}
    vid_to_arch = dict(zip(corpus_df["video_id"], corpus_df["archetype"]))

    pipelines: dict[str, list[list[str]]] = {
        "1_title_only_dense": [],
        "2_chunks_64_dense": [],
        "3_chunks_160_dense": [],
        "4_title_only_hybrid_rrf": [],
        "5_chunks_64_hybrid_rrf": [],
        "6_chunks_64_hybrid_rrf_mmr": [],
        "7_chunks_64_hybrid_rrf_mmr_5arch": [],
    }

    for qi in range(len(q_trans_embs)):
        for key, cname in [
            ("1_title_only_dense", "title_only"),
            ("2_chunks_64_dense", "chunks_64"),
            ("3_chunks_160_dense", "chunks_160"),
        ]:
            d_i, d_s = flat_caches[cname]
            agg = aggregate_to_parent_videos(d_i[qi].tolist(), d_s[qi].tolist(), corpora[cname]["video_ids"])
            pipelines[key].append([v for v, _ in agg[:top_k]])

        d_t_i, _ = flat_caches["title_only"]
        lex_t_i, _ = bm25_title.search(q_texts[qi], top_k=pool_k)
        rrf_t = reciprocal_rank_fusion(d_t_i[qi].tolist(), lex_t_i, rrf_k=rrf_k)
        agg_t = aggregate_to_parent_videos(
            [i for i, _ in rrf_t], [s for _, s in rrf_t], corpora["title_only"]["video_ids"]
        )
        pipelines["4_title_only_hybrid_rrf"].append([v for v, _ in agg_t[:top_k]])

        d_c_i, _ = flat_caches["chunks_64"]
        lex_c_i, _ = bm25_c64.search(q_texts[qi], top_k=pool_k)
        rrf_c = reciprocal_rank_fusion(d_c_i[qi].tolist(), lex_c_i, rrf_k=rrf_k)
        agg_c = aggregate_to_parent_videos(
            [i for i, _ in rrf_c], [s for _, s in rrf_c], corpora["chunks_64"]["video_ids"]
        )
        cand_vids = [v for v, _ in agg_c[:15]]
        pipelines["5_chunks_64_hybrid_rrf"].append(cand_vids[:top_k])

        cand_vecs = np.array([title_embs[vid_to_row[v]] for v in cand_vids], dtype=np.float32)
        mmr_vids = mmr_rerank(q_trans_embs[qi], cand_vids, cand_vecs, top_k=top_k, lambda_mult=mmr_lambda)
        pipelines["6_chunks_64_hybrid_rrf_mmr"].append(mmr_vids)

        mmr_pool = mmr_rerank(q_trans_embs[qi], cand_vids, cand_vecs, top_k=min(12, len(cand_vids)), lambda_mult=mmr_lambda)
        arch_vids = archetype_diverse_select(mmr_pool, vid_to_arch, top_k=top_k)
        pipelines["7_chunks_64_hybrid_rrf_mmr_5arch"].append(arch_vids)

    exp2_rows: list[dict[str, Any]] = []
    per_query_dump: dict[str, dict[str, list[float]]] = {}
    for pname, rankings in pipelines.items():
        summary, pq = evaluate_video_rankings(
            rankings, test_ret_df, q_title_embs, corpus_df, title_embs, top_k=top_k
        )
        exp2_rows.append({"pipeline": pname, **summary})
        per_query_dump[pname] = pq

    exp2_df = pd.DataFrame(exp2_rows)
    exp2_df.to_csv(res_dir / "exp2_retrieval_ablation.csv", index=False)
    with open(res_dir / "exp2_per_query_metrics.json", "w", encoding="utf-8") as f:
        json.dump(per_query_dump, f, indent=2)

    print(exp2_df.to_string(index=False))
    print(f"\nExperimentos 1 e 2 salvos em: {res_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
