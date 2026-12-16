# UFRN — DCA3606 (Inteligência Artificial): LLMs, SLMs, RAG e Busca Vetorial Aplicados à Geração e Ranqueamento de Títulos Virais para YouTube

**Autor:** Jacson Arruda Ribeiro (100% contribuição individual)  
**Disciplina:** DCA3606 — Inteligência Artificial (UFRN) | **Docente:** Prof. Marcelo A. C. Fernandes  
**Relatório Final:** [`report/main.pdf`](report/main.pdf) | **Fundamentação Teórica (45 Questões):** [`Fundamentacao_Teorica.md`](Fundamentacao_Teorica.md) | **Roteiro de Vídeo (4–5 min):** [`video/roteiro_apresentacao.md`](video/roteiro_apresentacao.md)

---

## Resumo dos Resultados Principais

| Experimento | Achado Principal |
| :--- | :--- |
| **Exp 1 — FAISS (`chunks_64`, 1.350 vecs)** | `HNSW(M=16,efS=32)` atinge **0,996 Recall@5** com **0,253 ms** P50 (**3,0x speedup** vs. `FLAT`); `IVF(nlist=32,nprobe=4)` atinge **0,155 ms** (**4,9x speedup**, `0,838` Recall@5). |
| **Exp 2 — Recuperação (100 queries)** | `1_title_only_dense` lidera `nDCG@5` (**0,7120**); `5_chunks_64_hybrid_rrf` lidera `same_channel` (**0,5625**) e `ILD` (**0,8374**); `7_chunks_64_hybrid_rrf_mmr_5arch` cobre **4,26/5** arquétipos. |
| **Exp 3 & 4 — Cloud vs. SLM ($N=15$)** | **100% JSON válido** em ambos. Fronteira de Pareto: `cloud_gemini` `dense_rag` (**0,5779** / `1,86 s`) e `full_5arch` (**0,5926** / `2,25 s`). Wilcoxon ($\alpha=0{,}05$): `full_5arch` eleva `ILD` em **+0,1641** ($p=0{,}000427$). |
| **LLM-as-a-Judge (`Position-Swap`)** | **100% consistência posicional** ($N=10$ pares): `zero_shot` vence `full_5arch` por **9–1** (`8,12` vs `6,05`) devido a ruído *cross-domain* no corpus pequeno (450 vídeos). |

---

## Como Reproduzir

```powershell
# 1. Criar ambiente Python 3.11 e instalar dependências
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 2. Configurar chave Gemini (em key.env, ignorado pelo Git) e cache curto ONNX
$env:FASTEMBED_CACHE_DIR = "C:\fastembed_cache"

# 3. Executar pipeline completo
python experiments/00_smoke_test.py
python experiments/01_prepare_data.py
python experiments/02_benchmark_faiss.py
python experiments/03_run_generation.py
python experiments/04_evaluate_judge.py --judge-limit 10
python experiments/05_generate_plots.py
```

> **Nota de Hardware (CPU Legada `AMD A8-5500B` sem `AVX2`):** O cliente local `src/llm_client.py` utiliza o binário oficial `llama-server.exe` (`build b13350`, seguro para `AVX1`) em `127.0.0.1:8089` para evitar `STATUS_ILLEGAL_INSTRUCTION (0xc000001d)`.
