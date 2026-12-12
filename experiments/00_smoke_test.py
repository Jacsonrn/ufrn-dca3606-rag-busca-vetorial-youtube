"""Smoke test da Fase 1: valida Python, hardware, FastEmbed ONNX, FAISS, google-genai e SLM local."""

from __future__ import annotations

import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import psutil
import yaml
from dotenv import load_dotenv

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def main() -> int:
    repo_root = Path(__file__).resolve().parents[1]
    load_dotenv(repo_root / ".env")
    with open(repo_root / "config" / "experiment_config.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    print("=== [1/5] Ambiente & Hardware ===")
    ram_gb = psutil.virtual_memory().total / (1024**3)
    print(f"Python: {sys.version.split()[0]} | OS: {platform.platform()}")
    print(f"CPU: {platform.processor()} | Logical Cores: {psutil.cpu_count(logical=True)} | RAM: {ram_gb:.2f} GB")

    print("\n=== [2/5] FastEmbed ONNX (Cache Local) ===")
    from fastembed import TextEmbedding

    env_cache = os.environ.get("FASTEMBED_CACHE_DIR", "").strip()
    cache_dir = Path(env_cache) if env_cache and Path(env_cache).is_dir() else (repo_root / cfg["embeddings"]["fallback_cache_dir"])
    local_only = env_cache != "" and Path(env_cache).is_dir()
    t0 = time.perf_counter()
    embedder = TextEmbedding(
        model_name=cfg["embeddings"]["model_name"],
        cache_dir=str(cache_dir),
        local_files_only=local_only,
    )
    vecs = list(embedder.embed(["Teste de busca vetorial para titulos de YouTube", "Vector search smoke test"]))
    mat = np.asarray(vecs, dtype=np.float32)
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    mat = mat / np.maximum(norms, 1e-12)
    cos = float(np.dot(mat[0], mat[1]))
    print(f"OK | Cache: {cache_dir} (local_only={local_only}) | Shape: {mat.shape} | Cos(PT,EN)={cos:.4f} | {time.perf_counter()-t0:.2f}s")

    print("\n=== [3/5] FAISS (FLAT vs IVF vs HNSW) ===")
    import faiss

    rng = np.random.default_rng(cfg["project"]["random_seed"])
    d = cfg["embeddings"]["dimension"]
    xb = rng.standard_normal((512, d), dtype=np.float32)
    faiss.normalize_L2(xb)
    xq = xb[:5].copy()

    idx_flat = faiss.IndexFlatIP(d)
    idx_flat.add(xb)
    _, i_flat = idx_flat.search(xq, 5)

    quantizer = faiss.IndexFlatIP(d)
    idx_ivf = faiss.IndexIVFFlat(quantizer, d, 16, faiss.METRIC_INNER_PRODUCT)
    idx_ivf.train(xb)
    idx_ivf.add(xb)
    idx_ivf.nprobe = 4
    _, i_ivf = idx_ivf.search(xq, 5)

    idx_hnsw = faiss.IndexHNSWFlat(d, 16, faiss.METRIC_INNER_PRODUCT)
    idx_hnsw.add(xb)
    _, i_hnsw = idx_hnsw.search(xq, 5)

    print(
        f"OK | Top-1 self-match -> FLAT: {int(np.mean(i_flat[:, 0] == np.arange(5))*100)}%, "
        f"IVF: {int(np.mean(i_ivf[:, 0] == np.arange(5))*100)}%, "
        f"HNSW: {int(np.mean(i_hnsw[:, 0] == np.arange(5))*100)}%"
    )

    print("\n=== [4/5] Google GenAI SDK (Gemini 3.x) ===")
    from google import genai

    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if api_key:
        client = genai.Client(api_key=api_key)
        live_models = [m.name.replace("models/", "") for m in client.models.list() if "gemini" in m.name.lower()]
        print(f"OK | SDK ativo e autenticado | {len(live_models)} modelos Gemini visiveis (ex.: {live_models[:5]})")
    else:
        print("OK (Import) | GEMINI_API_KEY nao definida no .env ainda (teste de rede pulado).")

    print("\n=== [5/5] Backend SLM Local (CPU AVX1 check) ===")
    try:
        import llama_cpp  # type: ignore

        print(f"OK | llama-cpp-python importado com sucesso (versao: {getattr(llama_cpp, '__version__', 'n/a')})")
    except Exception as exc:
        print(f"AVISO | llama-cpp-python indisponivel ({exc}). Fallback previsto: llama.cpp win-avx-x64 ou transformers.")

    print("\nSmoke test da Fase 1 concluido!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
