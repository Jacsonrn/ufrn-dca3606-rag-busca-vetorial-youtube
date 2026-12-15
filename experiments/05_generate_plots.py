"""Experimento 5: Geracao de 5 figuras academicas (300 DPI) em report/figures/."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO_ROOT / "data" / "results"
FIG_DIR = REPO_ROOT / "report" / "figures"


def main() -> int:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.1)

    # 1. FAISS Pareto (Recall@5 vs Latency P50) - corpus principal chunks_64
    exp1 = pd.read_csv(RESULTS_DIR / "exp1_faiss_benchmark.csv")
    exp1 = exp1[exp1["corpus"] == "chunks_64"].copy()
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    palette = {"FLAT": "#1f77b4", "HNSW": "#2ca02c", "IVF": "#ff7f0e"}
    offsets_fig1 = {
        "FLAT": (-18, -22),
        "IVF(nlist=16,nprobe=16)": (-75, -24),
        "IVF(nlist=32,nprobe=16)": (12, -18),
        "IVF(nlist=16,nprobe=8)": (12, -16),
        "IVF(nlist=32,nprobe=8)": (12, -6),
        "IVF(nlist=16,nprobe=4)": (12, -6),
        "IVF(nlist=32,nprobe=4)": (12, -6),
        "HNSW(M=16,efS=32)": (-42, -24),
        "HNSW(M=32,efS=32)": (10, 12),
        "HNSW(M=16,efS=64)": (-15, 14),
        "HNSW(M=32,efS=64)": (10, 14),
    }
    for idx_type, grp in exp1.groupby("index_type"):
        ax.scatter(
            grp["latency_p50_ms"],
            grp["ann_recall_at_5"],
            label=idx_type,
            s=90,
            color=palette.get(idx_type, "#333333"),
            alpha=0.9,
            edgecolors="black",
            zorder=3,
        )
        for _, r in grp.iterrows():
            cfg_name = str(r["index_config"])
            short_lbl = cfg_name.replace("nlist=", "").replace("nprobe=", "").replace("M=", "").replace("efS=", "")
            dx, dy = offsets_fig1.get(cfg_name, (8, 8))
            ax.annotate(
                short_lbl,
                (r["latency_p50_ms"], r["ann_recall_at_5"]),
                fontsize=8,
                xytext=(dx, dy),
                textcoords="offset points",
                arrowprops=dict(arrowstyle="-", color="#666666", lw=0.8),
            )
    ax.set_xlabel("Latencia P50 (ms)")
    ax.set_ylabel("ANN Recall@5")
    ax.set_title("Benchmark FAISS (chunks_64, 1.350 vetores): Recall@5 vs. Latencia P50")
    ax.set_xlim(0.08, 0.88)
    ax.set_ylim(0.81, 1.045)
    ax.legend(title="Indice", loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_faiss_pareto.png", dpi=300)
    plt.close(fig)

    # 2. Retrieval Ablation (7 pipelines)
    exp2 = pd.read_csv(RESULTS_DIR / "exp2_retrieval_ablation.csv")
    exp2["arch_norm"] = exp2["unique_archetypes_at_5"] / 5.0
    melted = exp2.melt(
        id_vars="pipeline",
        value_vars=["ndcg_at_5", "same_channel_hit_at_5", "ild_at_5", "arch_norm"],
        var_name="Metrica",
        value_name="Valor",
    )
    fig, ax = plt.subplots(figsize=(9.0, 4.6))
    sns.barplot(data=melted, x="pipeline", y="Valor", hue="Metrica", ax=ax)
    ax.tick_params(axis="x", labelrotation=22, labelsize=8.5)
    ax.set_ylabel("Score (0 - 1)")
    ax.set_xlabel("Estrategia de Recuperacao")
    ax.set_title("Ablacao de 7 Estrategias de Recuperacao (100 Queries)")
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_retrieval_ablation.png", dpi=300)
    plt.close(fig)

    # 3. Cloud vs SLM Pareto Trade-off (log latency)
    pareto = pd.read_csv(RESULTS_DIR / "exp4_pareto_frontier.csv")
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    offsets_fig3 = {
        ("cloud_gemini", "full_5arch"): (14, 10),
        ("cloud_gemini", "dense_rag"): (-58, 12),
        ("cloud_gemini", "hybrid_mmr"): (-62, -18),
        ("cloud_gemini", "zero_shot"): (14, -18),
        ("local_slm_qwen1.5b", "hybrid_mmr"): (-65, 14),
        ("local_slm_qwen1.5b", "dense_rag"): (14, -14),
        ("local_slm_qwen1.5b", "zero_shot"): (-52, 16),
        ("local_slm_qwen1.5b", "full_5arch"): (-65, 10),
    }
    for backend, grp in pareto.groupby("backend"):
        marker = "o" if "cloud" in backend else "s"
        ax.scatter(
            grp["latency_p50_ms"],
            grp["composite_quality_mean"],
            label=backend,
            marker=marker,
            s=95,
            edgecolors="black",
            zorder=3,
        )
        for _, r in grp.iterrows():
            dx, dy = offsets_fig3.get((str(r["backend"]), str(r["ablation"])), (8, 8))
            ax.annotate(
                r["ablation"],
                (r["latency_p50_ms"], r["composite_quality_mean"]),
                fontsize=8.2,
                xytext=(dx, dy),
                textcoords="offset points",
                arrowprops=dict(arrowstyle="-", color="#666666", lw=0.8),
            )
    p_opt = pareto[pareto["is_pareto_optimal"]].sort_values("latency_p50_ms")
    ax.plot(p_opt["latency_p50_ms"], p_opt["composite_quality_mean"], "r--", linewidth=1.5, label="Fronteira de Pareto")
    ax.set_xscale("log")
    ax.set_xlim(1100, 80000)
    ax.set_ylim(0.415, 0.615)
    ax.set_xlabel("Latencia P50 (ms, escala log)")
    ax.set_ylabel("Qualidade Composta Media (0 - 1)")
    ax.set_title("Trade-off Cloud LLM vs. Local SLM (Fronteira de Pareto)")
    ax.legend(fontsize=8.5, loc="lower left")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_cloud_vs_slm_tradeoff.png", dpi=300)
    plt.close(fig)

    # 4. Generation Metrics with 95% Bootstrap CI
    sci = pd.read_csv(RESULTS_DIR / "exp4_summary_ci.csv")
    fig, axes = plt.subplots(2, 2, figsize=(9.5, 6.8))
    panels = [
        ("composite_quality", "Qualidade Composta"),
        ("ild", "Diversidade Intra-Lista (ILD)"),
        ("unique_archetypes", "Arquetipos Unicos (1-5)"),
        ("length_compliant", "Conformidade <= 70 chars"),
    ]
    ablations = ["zero_shot", "dense_rag", "hybrid_mmr", "full_5arch"]
    x = np.arange(len(ablations))
    width = 0.36
    for ax, (col, title) in zip(axes.flat, panels):
        for offset, backend, color in [(-width / 2, "cloud_gemini", "#1f77b4"), (width / 2, "local_slm_qwen1.5b", "#ff7f0e")]:
            sub = sci[sci["backend"] == backend].set_index("ablation").reindex(ablations)
            means = sub[f"{col}_mean"].values
            yerr = np.vstack([means - sub[f"{col}_ci_low"].values, sub[f"{col}_ci_high"].values - means])
            ax.bar(x + offset, means, width, yerr=yerr, capsize=3, label=backend, color=color, alpha=0.9)
        ax.set_xticks(x)
        ax.set_xticklabels(ablations, fontsize=8.5)
        ax.set_title(title)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("Ablacao de Geracao: Cloud LLM vs. Local SLM (IC 95% Bootstrap)", fontsize=12)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_generation_metrics_ci.png", dpi=300)
    plt.close(fig)

    # 5. Judge Winrate
    judge_sum_path = RESULTS_DIR / "exp4_judge_summary.json"
    if judge_sum_path.exists():
        js = json.loads(judge_sum_path.read_text(encoding="utf-8"))
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.2, 3.8))
        labels = ["Full 5-Arch\n(RAG)", "Zero-Shot\n(Baseline)", "Empate\n(Tie)"]
        counts = [js["full_5arch_wins"], js["zero_shot_wins"], js["ties"]]
        ax1.bar(labels, counts, color=["#2ca02c", "#1f77b4", "#7f7f7f"])
        ax1.set_ylabel("Vitorias (Consenso Position-Swap)")
        ax1.set_title(f"LLM-as-a-Judge (Consistencia: {js['position_consistency_pct']}%)")

        ax2.bar(["Zero-Shot", "Full 5-Arch"], [js["mean_score_zero_shot"], js["mean_score_full_5arch"]], color=["#1f77b4", "#2ca02c"])
        ax2.set_ylim(0, 10)
        ax2.set_ylabel("Nota Media (1-10)")
        ax2.set_title("Nota Media Pareada (Position-Swap)")
        fig.tight_layout()
        fig.savefig(FIG_DIR / "fig5_judge_winrate.png", dpi=300)
        plt.close(fig)

    print("Figuras geradas em:", FIG_DIR)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
