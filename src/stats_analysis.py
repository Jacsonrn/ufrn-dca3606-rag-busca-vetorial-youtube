"""Analise estatistica: Bootstrap IC 95%, Wilcoxon pareado e Fronteira de Pareto."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon


def bootstrap_ci(
    values: Sequence[float],
    n_resamples: int = 2000,
    ci: float = 0.95,
    seed: int = 42,
) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return {"mean": 0.0, "std": 0.0, "ci_low": 0.0, "ci_high": 0.0}
    mean_val = float(np.mean(arr))
    std_val = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
    if arr.size == 1 or np.allclose(arr, arr[0]):
        return {
            "mean": round(mean_val, 4),
            "std": round(std_val, 4),
            "ci_low": round(mean_val, 4),
            "ci_high": round(mean_val, 4),
        }

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_resamples, arr.size))
    boot_means = np.mean(arr[idx], axis=1)
    alpha = (1.0 - ci) / 2.0
    ci_low = float(np.quantile(boot_means, alpha))
    ci_high = float(np.quantile(boot_means, 1.0 - alpha))
    return {
        "mean": round(mean_val, 4),
        "std": round(std_val, 4),
        "ci_low": round(ci_low, 4),
        "ci_high": round(ci_high, 4),
    }


def paired_wilcoxon(
    x: Sequence[float],
    y: Sequence[float],
    alpha: float = 0.05,
) -> dict[str, Any]:
    ax = np.asarray(x, dtype=np.float64)
    ay = np.asarray(y, dtype=np.float64)
    if ax.size != ay.size or ax.size == 0:
        return {"n": 0, "statistic": 0.0, "p_value": 1.0, "significant": False, "mean_diff": 0.0}

    diff = ax - ay
    mean_diff = float(np.mean(diff))
    if np.allclose(diff, 0.0):
        return {
            "n": int(ax.size),
            "statistic": 0.0,
            "p_value": 1.0,
            "significant": False,
            "mean_diff": 0.0,
        }

    stat, p_val = wilcoxon(ax, ay, zero_method="wilcox")
    return {
        "n": int(ax.size),
        "statistic": round(float(stat), 4),
        "p_value": round(float(p_val), 6),
        "significant": bool(float(p_val) < alpha),
        "mean_diff": round(mean_diff, 4),
    }


def mark_pareto_frontier(
    df: pd.DataFrame,
    quality_col: str = "composite_quality_mean",
    latency_col: str = "latency_p50_ms",
) -> pd.DataFrame:
    """Marca pontos Pareto-otimos (maximizar qualidade, minimizar latencia)."""
    out = df.copy()
    is_pareto: list[bool] = []
    for i, row_i in out.iterrows():
        q_i = float(row_i[quality_col])
        l_i = float(row_i[latency_col])
        dominated = False
        for j, row_j in out.iterrows():
            if i == j:
                continue
            q_j = float(row_j[quality_col])
            l_j = float(row_j[latency_col])
            if (q_j >= q_i and l_j <= l_i) and (q_j > q_i or l_j < l_i):
                dominated = True
                break
        is_pareto.append(not dominated)
    out["is_pareto_optimal"] = is_pareto
    return out
