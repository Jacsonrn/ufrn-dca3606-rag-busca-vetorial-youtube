"""Fase 3 (Parte B): Experimento 3 - Geracao Hibrida (Gemini 3.x vs Qwen2.5-1.5B) em 4 ablacoes."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.llm_client import GeminiCloudClient, LocalSLMClient, extract_json_payload
from src.rag_pipeline import ARCHETYPE_KEYS, TitleRAGPipeline

ABLATIONS = ["zero_shot", "dense_rag", "hybrid_mmr", "full_5arch"]


def parse_generated_titles(ablation: str, raw_text: str) -> tuple[bool, list[str], bool]:
    ok, obj = extract_json_payload(raw_text)
    if not ok or not obj:
        return False, [], False

    if ablation == "full_5arch":
        titles = [str(obj.get(k, "")).strip() for k in ARCHETYPE_KEYS if str(obj.get(k, "")).strip()]
        schema_ok = all(k in obj and bool(str(obj[k]).strip()) for k in ARCHETYPE_KEYS)
        curto_ok = len(str(obj.get("curto_cortante", "")).strip()) <= 40 if schema_ok else False
        len_ok = schema_ok and all(len(t) <= 60 for t in titles) and curto_ok
        return schema_ok, titles, len_ok

    raw_list = obj.get("titles", [])
    if not isinstance(raw_list, list):
        return False, [], False
    titles = [str(t).strip() for t in raw_list if str(t).strip()][:5]
    schema_ok = len(titles) == 5
    len_ok = schema_ok and all(len(t) <= 60 for t in titles)
    return schema_ok, titles, len_ok


def load_done_keys(jsonl_path: Path) -> set[tuple[str, str]]:
    done: set[tuple[str, str]] = set()
    if not jsonl_path.exists():
        return done
    for line in jsonl_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        if not rec.get("error"):
            done.add((str(rec["video_id"]), str(rec["ablation"])))
    return done


def run_backend(
    backend_name: str,
    client: Any,
    pipeline: TitleRAGPipeline,
    test_gen_df: pd.DataFrame,
    vid_to_qvec: dict[str, np.ndarray],
    cfg: dict[str, Any],
    out_path: Path,
    limit: int,
    max_tokens: int,
) -> None:
    done = load_done_keys(out_path)
    sub_df = test_gen_df.iloc[:limit].reset_index(drop=True)
    q_max_chars = int(cfg["chunking"]["query_max_chars"])
    p_max_chars = int(cfg["chunking"]["prompt_transcript_max_chars"])
    temp = float(cfg["generation"]["temperature"])

    total_calls = len(sub_df) * len(ABLATIONS)
    pbar = tqdm(total=total_calls, desc=f"Gen[{backend_name}]")
    with open(out_path, "a", encoding="utf-8") as fout:
        for row in sub_df.itertuples(index=False):
            vid = str(row.video_id)
            q_short = str(row.text_clean)[:q_max_chars].strip()
            p_excerpt = str(row.text_clean)[:p_max_chars].strip()
            q_vec = vid_to_qvec[vid]

            for abl in ABLATIONS:
                if (vid, abl) in done:
                    pbar.update(1)
                    continue
                refs = pipeline.retrieve_references(abl, q_vec, q_short)
                sys_p, usr_p = pipeline.build_prompts(abl, p_excerpt, refs)
                res = client.generate(
                    system_prompt=sys_p,
                    user_prompt=usr_p,
                    temperature=temp,
                    max_output_tokens=max_tokens,
                    json_mode=True,
                )
                json_ok, titles, len_ok = parse_generated_titles(abl, res["text"])
                record = {
                    "backend": backend_name,
                    "video_id": vid,
                    "ground_truth_title": str(row.title_clean),
                    "ablation": abl,
                    "retrieved_refs": refs,
                    "raw_output": res["text"],
                    "generated_titles": titles,
                    "json_valid": json_ok,
                    "length_compliant": len_ok,
                    "latency_ms": res["latency_ms"],
                    "input_tokens": res["input_tokens"],
                    "output_tokens": res["output_tokens"],
                    "model_used": res["model_used"],
                    "error": res["error"],
                }
                fout.write(json.dumps(record, ensure_ascii=False) + "\n")
                fout.flush()
                pbar.update(1)
    pbar.close()


def summarize_jsonl(paths: list[Path], out_csv: Path) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for p in paths:
        if not p.exists():
            continue
        recs = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
        latest: dict[tuple[str, str], dict[str, Any]] = {}
        for r in recs:
            latest[(r["video_id"], r["ablation"])] = r
        df = pd.DataFrame(list(latest.values()))
        if df.empty:
            continue
        for (backend, abl), g in df.groupby(["backend", "ablation"]):
            rows.append(
                {
                    "backend": backend,
                    "ablation": abl,
                    "n_videos": int(len(g)),
                    "json_valid_pct": round(float(g["json_valid"].mean()) * 100.0, 2),
                    "length_compliant_pct": round(float(g["length_compliant"].mean()) * 100.0, 2),
                    "latency_p50_ms": round(float(np.percentile(g["latency_ms"], 50)), 1),
                    "latency_p95_ms": round(float(np.percentile(g["latency_ms"], 95)), 1),
                    "mean_in_tokens": round(float(g["input_tokens"].mean()), 1),
                    "mean_out_tokens": round(float(g["output_tokens"].mean()), 1),
                    "models_used": ",".join(sorted(set(g["model_used"].tolist()))),
                }
            )
    out_df = pd.DataFrame(rows)
    out_df.to_csv(out_csv, index=False)
    return out_df


def main() -> int:
    parser = argparse.ArgumentParser(description="Experimento 3: Geracao Hibrida (Cloud Gemini + Local SLM).")
    parser.add_argument("--cloud-limit", type=int, default=40)
    parser.add_argument("--slm-limit", type=int, default=15)
    parser.add_argument("--skip-cloud", action="store_true")
    parser.add_argument("--skip-slm", action="store_true")
    args = parser.parse_args()

    with open(REPO_ROOT / "config" / "experiment_config.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    proc_dir = REPO_ROOT / cfg["dataset"]["processed_dir"]
    res_dir = REPO_ROOT / cfg["dataset"]["results_dir"]
    res_dir.mkdir(parents=True, exist_ok=True)

    test_ret_df = pd.read_parquet(proc_dir / "test_retrieval_videos.parquet")
    test_gen_df = pd.read_parquet(proc_dir / "test_generation_videos.parquet")
    q_trans_embs = np.load(proc_dir / "embeddings_queries_transcript.npy")
    vid_to_qvec = {str(v): q_trans_embs[i] for i, v in enumerate(test_ret_df["video_id"].tolist())}

    pipeline = TitleRAGPipeline(cfg, REPO_ROOT)
    cloud_out = res_dir / "exp3_generations_cloud.jsonl"
    slm_out = res_dir / "exp3_generations_slm.jsonl"

    if not args.skip_cloud:
        print("=== [1/2] Geracao Cloud LLM (Gemini 3.x + Anti-Thought) ===")
        cloud_client = GeminiCloudClient(cfg, REPO_ROOT, cascade_key="cloud_llm")
        run_backend(
            "cloud_gemini",
            cloud_client,
            pipeline,
            test_gen_df,
            vid_to_qvec,
            cfg,
            cloud_out,
            limit=args.cloud_limit,
            max_tokens=int(cfg["generation"]["max_output_tokens"]),
        )

    if not args.skip_slm:
        print("\n=== [2/2] Geracao Local SLM (Qwen2.5-1.5B-Instruct GGUF Q4_K_M) ===")
        slm_client = LocalSLMClient(cfg, REPO_ROOT)
        print(f"SLM carregado em {slm_client.load_time_sec}s ({slm_client.model_name})")
        run_backend(
            "local_slm_qwen1.5b",
            slm_client,
            pipeline,
            test_gen_df,
            vid_to_qvec,
            cfg,
            slm_out,
            limit=args.slm_limit,
            max_tokens=280,
        )

    summary_df = summarize_jsonl([cloud_out, slm_out], res_dir / "exp3_generation_summary.csv")
    print("\n=== Resumo Experimento 3 ===")
    print(summary_df.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
