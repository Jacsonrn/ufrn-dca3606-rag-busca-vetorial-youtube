"""Ingestão, limpeza e particionamento anti-leakage do dataset PleIAs/YouTube-Commons."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download


def clean_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip()


def clean_title_text(title: str) -> str:
    cleaned = clean_whitespace(title)
    cleaned = re.sub(r"\b(?:EP\.?\s*\d+|EPISÓDIO\s*\d+|EPISODE\s*\d+)\b", "", cleaned, flags=re.I)
    return clean_whitespace(cleaned)


def download_pleias_shard(cfg: dict[str, Any], repo_root: Path) -> Path:
    raw_dir = repo_root / cfg["dataset"]["raw_dir"]
    raw_dir.mkdir(parents=True, exist_ok=True)
    local_path = Path(
        hf_hub_download(
            repo_id=cfg["dataset"]["hf_repo"],
            filename=cfg["dataset"]["parquet_file"],
            repo_type="dataset",
            local_dir=str(raw_dir),
        )
    )
    return local_path


def load_and_filter_videos(parquet_path: Path, cfg: dict[str, Any]) -> tuple[pd.DataFrame, dict[str, Any]]:
    ds_cfg = cfg["dataset"]
    cols = [
        "video_id",
        "video_link",
        "title",
        "text",
        "channel",
        "channel_id",
        "date",
        "license",
        "original_language",
        "transcription_language",
        "word_count",
        "character_count",
    ]
    df = pd.read_parquet(parquet_path, columns=cols)
    raw_rows = len(df)

    # 1. Mantem apenas transcricoes nativas (elimina traducoes automaticas e vazamento interlingua)
    df = df.dropna(subset=["video_id", "title", "text", "original_language", "transcription_language"])
    df["original_language"] = df["original_language"].astype(str).str.lower().str.strip()
    df["transcription_language"] = df["transcription_language"].astype(str).str.lower().str.strip()
    df = df[df["original_language"] == df["transcription_language"]]
    df = df[df["original_language"].isin(ds_cfg["languages"])].copy()
    native_lang_rows = len(df)

    # 2. Higienizacao de texto e filtros de qualidade
    df["title_clean"] = df["title"].map(clean_title_text)
    df["text_clean"] = df["text"].map(clean_whitespace)
    df["title_len"] = df["title_clean"].str.len()
    df["word_count_clean"] = df["text_clean"].str.split().str.len()
    df["channel_id"] = df["channel_id"].fillna("unknown").astype(str)
    df["channel"] = df["channel"].fillna("unknown").astype(str)

    df = df[
        (df["title_len"] >= ds_cfg["min_title_chars"])
        & (df["title_len"] <= ds_cfg["max_title_chars"])
        & (df["word_count_clean"] >= ds_cfg["min_word_count"])
        & (df["word_count_clean"] <= ds_cfg["max_word_count"])
    ].copy()

    # 3. Deduplicacao estrita por video_id e por titulo normalizado
    df["title_norm"] = df["title_clean"].str.lower()
    df = df.drop_duplicates(subset=["video_id"], keep="first")
    df = df.drop_duplicates(subset=["title_norm"], keep="first")
    df = df.rename(columns={"original_language": "language"})
    df = df.reset_index(drop=True)

    filter_stats = {
        "raw_shard_rows": int(raw_rows),
        "native_target_lang_rows": int(native_lang_rows),
        "after_quality_and_dedup_rows": int(len(df)),
        "language_counts_filtered": {k: int(v) for k, v in df["language"].value_counts().to_dict().items()},
    }
    return df, filter_stats


def _stratified_sample(df: pd.DataFrame, total_n: int, seed: int) -> pd.DataFrame:
    if len(df) <= total_n:
        return df.sample(frac=1.0, random_state=seed).reset_index(drop=True)

    langs = sorted(df["language"].unique().tolist())
    per_lang_target = total_n // len(langs)
    parts: list[pd.DataFrame] = []
    remaining_indices: list[int] = []

    for i, lang in enumerate(langs):
        sub = df[df["language"] == lang]
        take = min(len(sub), per_lang_target)
        sampled = sub.sample(n=take, random_state=seed + i)
        parts.append(sampled)
        leftover = sub.drop(index=sampled.index)
        remaining_indices.extend(leftover.index.tolist())

    selected = pd.concat(parts, axis=0)
    deficit = total_n - len(selected)
    if deficit > 0 and remaining_indices:
        extra = df.loc[remaining_indices].sample(n=min(deficit, len(remaining_indices)), random_state=seed + 99)
        selected = pd.concat([selected, extra], axis=0)

    return selected.sample(frac=1.0, random_state=seed).reset_index(drop=True)


def build_disjoint_splits(
    df: pd.DataFrame, cfg: dict[str, Any]
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    ds_cfg = cfg["dataset"]
    seed = int(cfg["project"]["random_seed"])
    n_corpus = int(ds_cfg["corpus_videos"])
    n_ret = int(ds_cfg["retrieval_test_videos"])
    n_gen = int(ds_cfg["generation_test_videos"])

    total_needed = n_corpus + n_ret
    if len(df) < total_needed:
        raise ValueError(f"Videos filtrados insuficientes ({len(df)} < {total_needed}).")

    # Seleciona pool estratificado por idioma e separa estritamente por video_id
    pool = _stratified_sample(df, total_needed, seed=seed)

    # Garante representacao de canais com >=2 videos no pool para viabilizar Same-Channel Hit@5 sem vazar video_id
    ch_counts = pool["channel_id"].value_counts()
    multi_ch_ids = set(ch_counts[ch_counts >= 2].index)

    test_candidates = pool[pool["channel_id"].isin(multi_ch_ids)].groupby("channel_id", group_keys=False).head(1)
    if len(test_candidates) >= n_ret:
        test_ret = _stratified_sample(test_candidates, n_ret, seed=seed + 10)
    else:
        rem_pool = pool[~pool["video_id"].isin(set(test_candidates["video_id"]))]
        extra = _stratified_sample(rem_pool, n_ret - len(test_candidates), seed=seed + 11)
        test_ret = pd.concat([test_candidates, extra], axis=0).sample(frac=1.0, random_state=seed + 12).reset_index(drop=True)

    test_vid_set = set(test_ret["video_id"])
    corpus = pool[~pool["video_id"].isin(test_vid_set)].reset_index(drop=True)
    test_gen = _stratified_sample(test_ret, min(n_gen, len(test_ret)), seed=seed + 20)

    # Barreira explicita anti-leakage
    assert set(corpus["video_id"]).isdisjoint(set(test_ret["video_id"])), "DATA LEAKAGE detectado em video_id!"
    assert set(test_gen["video_id"]).issubset(set(test_ret["video_id"])), "test_gen deve ser subconjunto de test_ret!"

    corpus_channels = set(corpus["channel_id"])
    same_channel_queries = int(test_ret["channel_id"].isin(corpus_channels).sum())

    split_stats = {
        "corpus_videos": int(len(corpus)),
        "retrieval_test_videos": int(len(test_ret)),
        "generation_test_videos": int(len(test_gen)),
        "video_id_overlap_corpus_vs_test": 0,
        "corpus_language_counts": {k: int(v) for k, v in corpus["language"].value_counts().to_dict().items()},
        "test_retrieval_language_counts": {k: int(v) for k, v in test_ret["language"].value_counts().to_dict().items()},
        "test_generation_language_counts": {k: int(v) for k, v in test_gen["language"].value_counts().to_dict().items()},
        "test_queries_with_sibling_channel_in_corpus": same_channel_queries,
        "corpus_word_count_median": float(np.median(corpus["word_count_clean"])),
        "corpus_title_len_median": float(np.median(corpus["title_len"])),
    }
    return corpus, test_ret, test_gen, split_stats


def save_json(data: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
