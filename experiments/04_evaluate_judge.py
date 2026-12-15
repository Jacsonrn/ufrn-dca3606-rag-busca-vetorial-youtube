"""Experimento 4: Avaliacao automatica, testes de Wilcoxon/Bootstrap, Pareto e LLM-as-a-Judge."""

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

from src.evaluator import LLMJudge, evaluate_generations_automatic
from src.stats_analysis import bootstrap_ci, mark_pareto_frontier, paired_wilcoxon


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description="Experimento 4: Avaliacao & LLM-as-a-Judge.")
    parser.add_argument("--judge-limit", type=int, default=10, help="Numero de pares para LLM-as-a-Judge (x2 chamadas).")
    parser.add_argument("--skip-judge", action="store_true", help="Pula chamadas de API do LLM-as-a-Judge.")
    args = parser.parse_args()

    cfg = yaml.safe_load((REPO_ROOT / "config" / "experiment_config.yaml").read_text(encoding="utf-8"))
    results_dir = REPO_ROOT / "data" / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    cloud_records = _load_jsonl(results_dir / "exp3_generations_cloud.jsonl")
    slm_records = _load_jsonl(results_dir / "exp3_generations_slm.jsonl")
    all_records = cloud_records + slm_records
    if not all_records:
        raise RuntimeError("Nenhum registro encontrado em exp3_generations_*.jsonl")

    print(f"=== [1/3] Metricas Automaticas ({len(all_records)} geracoes) ===")
    metrics_df = evaluate_generations_automatic(all_records, cfg, REPO_ROOT)
    metrics_df.to_csv(results_dir / "exp4_generation_metrics.csv", index=False)

    print("=== [2/3] Resumo Bootstrap IC 95%, Pareto & Wilcoxon (0 chamadas API) ===")
    summary_rows: list[dict[str, Any]] = []
    metric_cols = ["mean_cossim_gt", "ild", "unique_archetypes", "length_compliant", "composite_quality"]
    for (backend, ablation), grp in metrics_df.groupby(["backend", "ablation"]):
        row: dict[str, Any] = {
            "backend": backend,
            "ablation": ablation,
            "n_videos": int(len(grp)),
            "json_valid_pct": round(100.0 * float(grp["json_valid"].mean()), 2),
            "latency_p50_ms": round(float(np.percentile(grp["latency_ms"], 50)), 2),
            "latency_p95_ms": round(float(np.percentile(grp["latency_ms"], 95)), 2),
            "mean_in_tokens": round(float(grp["input_tokens"].mean()), 1),
            "mean_out_tokens": round(float(grp["output_tokens"].mean()), 1),
        }
        for col in metric_cols:
            ci = bootstrap_ci(grp[col].astype(float).tolist())
            row[f"{col}_mean"] = ci["mean"]
            row[f"{col}_ci_low"] = ci["ci_low"]
            row[f"{col}_ci_high"] = ci["ci_high"]
        summary_rows.append(row)

    summary_df = pd.DataFrame(summary_rows)
    pareto_df = mark_pareto_frontier(summary_df, quality_col="composite_quality_mean", latency_col="latency_p50_ms")
    summary_df.to_csv(results_dir / "exp4_summary_ci.csv", index=False)
    pareto_df.to_csv(results_dir / "exp4_pareto_frontier.csv", index=False)

    comparisons = [
        ("cloud_full_5arch_vs_zero_shot", ("cloud_gemini", "full_5arch"), ("cloud_gemini", "zero_shot")),
        ("cloud_hybrid_mmr_vs_zero_shot", ("cloud_gemini", "hybrid_mmr"), ("cloud_gemini", "zero_shot")),
        ("slm_hybrid_mmr_vs_zero_shot", ("local_slm_qwen1.5b", "hybrid_mmr"), ("local_slm_qwen1.5b", "zero_shot")),
        ("cloud_vs_slm_full_5arch", ("cloud_gemini", "full_5arch"), ("local_slm_qwen1.5b", "full_5arch")),
        ("cloud_vs_slm_hybrid_mmr", ("cloud_gemini", "hybrid_mmr"), ("local_slm_qwen1.5b", "hybrid_mmr")),
    ]
    wilcoxon_rows: list[dict[str, Any]] = []
    for label, (b1, a1), (b2, a2) in comparisons:
        g1 = metrics_df[(metrics_df["backend"] == b1) & (metrics_df["ablation"] == a1)].set_index("video_id")
        g2 = metrics_df[(metrics_df["backend"] == b2) & (metrics_df["ablation"] == a2)].set_index("video_id")
        common = g1.index.intersection(g2.index)
        if len(common) == 0:
            continue
        for m in ["composite_quality", "ild", "unique_archetypes", "mean_cossim_gt", "length_compliant"]:
            w = paired_wilcoxon(g1.loc[common, m].astype(float).tolist(), g2.loc[common, m].astype(float).tolist())
            wilcoxon_rows.append({"comparison": label, "metric": m, **w})

    wilcoxon_df = pd.DataFrame(wilcoxon_rows)
    wilcoxon_df.to_csv(results_dir / "exp4_wilcoxon_tests.csv", index=False)
    print(summary_df[["backend", "ablation", "composite_quality_mean", "ild_mean", "unique_archetypes_mean", "latency_p50_ms"]].to_string(index=False))

    if not args.skip_judge and args.judge_limit > 0:
        print(f"\n=== [3/3] LLM-as-a-Judge Position-Swap (zero_shot vs full_5arch, limit={args.judge_limit}) ===")
        judge_path = results_dir / "exp4_judge_results.jsonl"
        existing = _load_jsonl(judge_path)
        done_ids = {str(r["video_id"]) for r in existing}

        cloud_by_key = {(str(r["video_id"]), r["ablation"]): r for r in cloud_records}
        cand_ids = [
            str(r["video_id"])
            for r in cloud_records
            if r["ablation"] == "zero_shot" and (str(r["video_id"]), "full_5arch") in cloud_by_key
        ][: args.judge_limit]

        judge = LLMJudge(cfg, REPO_ROOT)
        with judge_path.open("a", encoding="utf-8") as f_out:
            for vid in tqdm(cand_ids, desc="Judge[Position-Swap]"):
                if vid in done_ids:
                    continue
                r_zs = cloud_by_key[(vid, "zero_shot")]
                r_full = cloud_by_key[(vid, "full_5arch")]
                res = judge.evaluate_with_position_swap(
                    ground_truth_title=r_zs["ground_truth_title"],
                    list_a=r_zs["generated_titles"],
                    list_b=r_full["generated_titles"],
                )
                row = {"video_id": vid, "ground_truth_title": r_zs["ground_truth_title"], **res}
                f_out.write(json.dumps(row, ensure_ascii=False) + "\n")
                f_out.flush()
                existing.append(row)

        if existing:
            n_j = len(existing)
            zs_wins = sum(1 for r in existing if r["consensus_winner"] == "A")
            full_wins = sum(1 for r in existing if r["consensus_winner"] == "B")
            ties = sum(1 for r in existing if r["consensus_winner"] == "tie")
            consistent = sum(1 for r in existing if r["position_consistent"])
            judge_summary = {
                "n_pairs": n_j,
                "list_a": "cloud_zero_shot",
                "list_b": "cloud_full_5arch",
                "zero_shot_wins": zs_wins,
                "full_5arch_wins": full_wins,
                "ties": ties,
                "position_consistency_pct": round(100.0 * consistent / n_j, 2),
                "mean_score_zero_shot": round(float(np.mean([r["mean_score_a"] for r in existing])), 2),
                "mean_score_full_5arch": round(float(np.mean([r["mean_score_b"] for r in existing])), 2),
            }
            (results_dir / "exp4_judge_summary.json").write_text(
                json.dumps(judge_summary, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            print("Judge Summary:", json.dumps(judge_summary, ensure_ascii=False))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
