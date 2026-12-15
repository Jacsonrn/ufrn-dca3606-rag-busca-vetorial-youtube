"""Avaliacao automatica (similaridade, ILD, arquetipos) e LLM-as-a-Judge com Position-Swap."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.embeddings import LocalEmbeddingEngine
from src.llm_client import GeminiCloudClient


def _extract_json_object(text: str) -> tuple[bool, dict[str, Any] | None]:
    cleaned = re.sub(r"```(?:json)?\s*|\s*```", "", text).strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        try:
            obj = json.loads(cleaned[start : end + 1])
            if isinstance(obj, dict):
                return True, obj
        except json.JSONDecodeError:
            return False, None
    return False, None


def evaluate_generations_automatic(
    records: list[dict[str, Any]],
    cfg: dict[str, Any],
    repo_root: Path,
) -> pd.DataFrame:
    """Calcula metricas automaticas de qualidade e diversidade para todas as geracoes."""
    embedder = LocalEmbeddingEngine(cfg, repo_root)
    anchors: dict[str, str] = cfg["archetype_anchors"]
    anchor_names = list(anchors.keys())
    anchor_vecs, _ = embedder.encode(
        [anchors[k] for k in anchor_names],
        desc="Encoding archetype anchors",
    )

    unique_texts: list[str] = []
    seen: set[str] = set()
    for r in records:
        gt = str(r.get("ground_truth_title", "")).strip()
        if gt and gt not in seen:
            seen.add(gt)
            unique_texts.append(gt)
        for t in r.get("generated_titles") or []:
            ts = str(t).strip()
            if ts and ts not in seen:
                seen.add(ts)
                unique_texts.append(ts)

    text_vecs, _ = embedder.encode(unique_texts, desc="Encoding generated titles")
    vec_map: dict[str, np.ndarray] = {t: text_vecs[i] for i, t in enumerate(unique_texts)}

    rows: list[dict[str, Any]] = []
    for r in records:
        gt = str(r.get("ground_truth_title", "")).strip()
        titles = [str(t).strip() for t in (r.get("generated_titles") or []) if str(t).strip()]
        gt_vec = vec_map.get(gt)

        if titles and gt_vec is not None:
            t_mat = np.stack([vec_map[t] for t in titles], axis=0)
            cossims = t_mat @ gt_vec
            mean_cossim_gt = float(np.mean(cossims))
            max_cossim_gt = float(np.max(cossims))

            if len(titles) >= 2:
                pair_sim = t_mat @ t_mat.T
                triu_idx = np.triu_indices(len(titles), k=1)
                ild = float(1.0 - np.mean(pair_sim[triu_idx]))
            else:
                ild = 0.0

            arch_sims = t_mat @ anchor_vecs.T
            arch_idx = np.argmax(arch_sims, axis=1)
            unique_arch = int(len(set(int(i) for i in arch_idx)))
            mean_char_len = float(np.mean([len(t) for t in titles]))
        else:
            mean_cossim_gt = 0.0
            max_cossim_gt = 0.0
            ild = 0.0
            unique_arch = 0
            mean_char_len = 0.0

        length_compliant = bool(r.get("length_compliant", False))
        composite_quality = (
            0.35 * max(0.0, mean_cossim_gt)
            + 0.25 * max(0.0, ild)
            + 0.20 * (unique_arch / 5.0)
            + 0.20 * float(length_compliant)
        )

        rows.append(
            {
                "backend": r["backend"],
                "video_id": str(r["video_id"]),
                "ablation": r["ablation"],
                "ground_truth_title": gt,
                "n_titles": len(titles),
                "mean_cossim_gt": round(mean_cossim_gt, 4),
                "max_cossim_gt": round(max_cossim_gt, 4),
                "ild": round(ild, 4),
                "unique_archetypes": unique_arch,
                "mean_char_len": round(mean_char_len, 2),
                "json_valid": bool(r.get("json_valid", False)),
                "length_compliant": length_compliant,
                "composite_quality": round(composite_quality, 4),
                "latency_ms": float(r.get("latency_ms", 0.0)),
                "input_tokens": int(r.get("input_tokens", 0)),
                "output_tokens": int(r.get("output_tokens", 0)),
            }
        )

    return pd.DataFrame(rows)


JUDGE_SYSTEM_PROMPT = (
    "You are an impartial YouTube title quality evaluator. "
    "Compare two candidate sets of 5 YouTube titles (List A and List B) for the same video topic. "
    "Evaluate hook strength, clarity, diversity across the 5 options, and length <= 70 chars. "
    'Respond ONLY with valid JSON: {"winner": "A"|"B"|"tie", "score_a": <1-10>, "score_b": <1-10>, "reason": "<short reason>"}.'
)


class LLMJudge:
    """Juiz LLM com Position-Swap (A/B e B/A) para mitigar vies de ordem."""

    def __init__(self, cfg: dict[str, Any], repo_root: Path) -> None:
        self.client = GeminiCloudClient(cfg, repo_root, cascade_key="judge")
        self.temperature = float(cfg["generation"]["judge"].get("temperature", 0.0))

    def evaluate_pair(
        self,
        ground_truth_title: str,
        list_a: list[str],
        list_b: list[str],
    ) -> dict[str, Any]:
        user_prompt = (
            f"Original reference title: {ground_truth_title}\n\n"
            f"List A:\n" + "\n".join(f"- {t}" for t in list_a) + "\n\n"
            f"List B:\n" + "\n".join(f"- {t}" for t in list_b)
        )
        res = self.client.generate(
            system_prompt=JUDGE_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            temperature=self.temperature,
            max_output_tokens=2048,
            json_mode=True,
        )
        ok, obj = _extract_json_object(res["text"])
        if ok and obj is not None:
            winner = str(obj.get("winner", "tie")).strip().upper()
            if winner not in {"A", "B", "TIE"}:
                winner = "TIE"
            return {
                "valid": True,
                "winner": "tie" if winner == "TIE" else winner,
                "score_a": float(obj.get("score_a", 5.0)),
                "score_b": float(obj.get("score_b", 5.0)),
                "reason": str(obj.get("reason", ""))[:200],
                "model_used": res["model_used"],
                "latency_ms": res["latency_ms"],
            }
        return {
            "valid": False,
            "winner": "tie",
            "score_a": 5.0,
            "score_b": 5.0,
            "reason": f"invalid_json: {res['error'] or res['text'][:100]}",
            "model_used": res["model_used"],
            "latency_ms": res["latency_ms"],
        }

    def evaluate_with_position_swap(
        self,
        ground_truth_title: str,
        list_a: list[str],
        list_b: list[str],
    ) -> dict[str, Any]:
        fwd = self.evaluate_pair(ground_truth_title, list_a, list_b)
        rev = self.evaluate_pair(ground_truth_title, list_b, list_a)

        rev_winner_aligned = {"A": "B", "B": "A", "tie": "tie"}[rev["winner"]]
        position_consistent = fwd["valid"] and rev["valid"] and (fwd["winner"] == rev_winner_aligned)

        if fwd["winner"] == rev_winner_aligned:
            consensus = fwd["winner"]
        else:
            consensus = "tie"

        mean_score_a = round((fwd["score_a"] + rev["score_b"]) / 2.0, 2)
        mean_score_b = round((fwd["score_b"] + rev["score_a"]) / 2.0, 2)

        return {
            "fwd_winner": fwd["winner"],
            "rev_winner_aligned": rev_winner_aligned,
            "consensus_winner": consensus,
            "position_consistent": bool(position_consistent),
            "mean_score_a": mean_score_a,
            "mean_score_b": mean_score_b,
            "valid": bool(fwd["valid"] and rev["valid"]),
            "model_used": fwd["model_used"],
            "total_latency_ms": round(fwd["latency_ms"] + rev["latency_ms"], 2),
        }
