# LLMs, SLMs, RAG e Busca Vetorial Aplicados à Geração de Títulos para YouTube

Trabalho da 3ª Unidade — **DCA3606 (Inteligência Artificial / UFRN)**  
**Professor:** Prof. Marcelo A. C. Fernandes  
**Autor:** Jacson Arruda Ribeiro (Tema 3 — LLMs, SLMs, RAG e Busca Vetorial)

## Visão Geral
Este repositório implementa um ambiente experimental isolado e reprodutível que avalia:
1. **Busca Vetorial (FAISS):** Comparação de `IndexFlatIP` (exato), `IndexIVFFlat` (particionado) e `IndexHNSWFlat` (grafo hierárquico) em *Recall@k*, *MRR@k*, *nDCG@k*, latência e memória.
2. **Granularidade & Reranking:** Indexação assimétrica (*Title-Only*, baseline de produção) vs. simétrica (*Chunks de Transcrição* 256/512 palavras $\to$ Título Pai) + Busca Híbrida (*FAISS + BM25 RRF*) + *MMR*.
3. **Geração Híbrida (Com RAG vs. Sem RAG):** Comparação entre **LLM em Nuvem** (família **Gemini 3.x** via `google-genai`) e **SLM Local Quantizado** (`Qwen2.5-1.5B-Instruct` GGUF `Q4_K_M` em CPU), com avaliação automática (*ILD*, aderência a JSON/limites), *LLM-as-a-Judge* com mitigação de viés posicional (*Position-Swap*) e teste estatístico de **Wilcoxon Signed-Rank**.

## Reprodutibilidade (Python 3.11)
```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
# Preencha GEMINI_API_KEY no arquivo .env (ignorado pelo Git)
python experiments/00_smoke_test.py
```

## Dataset Público
- **`PleIAs/YouTube-Commons`** (CC-BY-4.0, Hugging Face) — split estritamente disjunto por `video_id` para evitar *data leakage*.
